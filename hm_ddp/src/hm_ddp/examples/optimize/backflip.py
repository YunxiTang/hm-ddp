"""Unitree G1 does a backflip: one trajectory optimization over the whole motion.

    uv run python -m hm_ddp.examples.optimize.backflip --video videos/hm_ilqr/g1_backflip.mp4

The start is a sketch: a crouch, a push-off, a ballistic flight in a tuck and a landing, with
poses from inverse kinematics. It breaks the laws of motion, above all at take-off and landing,
so a direct solve from it gets stuck. Three stages lead from there to a valid flip:

``assisted`` adds helper forces on the pelvis and looser torque limits, which make the sketch
nearly consistent, and takes both away while it solves. ``converge`` solves without them, keeps
the contact pattern, and lowers the cost while all limits hold. Up to here the force of the floor
builds up from almost zero over 2 cm. ``stiffen`` changes to the floor of the other G1 examples:
MPC follows the flip on it, and that run, which has no gaps, starts another solve.

``--perform`` lets a robot on a stiff floor follow the solution with MPC.
"""

import argparse
import copy
import time
from dataclasses import replace

import mujoco
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from hm_ddp import HMDDP, MPC, MujocoCPU, Options, Problem
from hm_ddp.examples.optimize.humanoid import FEET, SOLE, g1, g1_spec, limb_limits
from hm_ddp.examples.optimize.mpc_trot import simulate
from hm_ddp.examples.optimize.systems import ContactPattern, bounds
from hm_ddp.examples.video import save_video
from hm_ddp.statespace import StateSpace

GRADUAL = (0.001, 0.95, 0.02)  # solimp of the feet: hardly any force at first touch, full force at 2 cm
# From Unitree's G1 description, in the order of the motors: a leg twice, waist, an arm twice.
# The ankles and the lower waist are weaker than in the model file.
WEAKER = {**{f"{s}_ankle_{a}_joint": 35.0 for s in ("left", "right") for a in ("pitch", "roll")},
          "waist_roll_joint": 35.0, "waist_pitch_joint": 35.0}
SPEED = np.array([32, 20, 32, 20, 30, 30] * 2 + [32, 30, 30] + ([37] * 5 + [22] * 2) * 2, float)  # rad/s
HELP = np.array([100.0] * 3 + [20.0] * 3)  # N and N m on the pelvis for one unit of the helper controls
RISE = 2.8  # m/s, upward speed of the centre of mass at take-off
MARGIN = 0.1  # kept from every limit, since the solver only meets them up to a small rest


def planning_model(helpers=False, gradual=False):
    """The planning model of G1 with Unitree's torque limits. ``helpers`` adds 6 motors on the pelvis,
    and ``gradual`` lets the force of the floor build up more slowly."""
    spec = g1_spec()
    if helpers:
        free = next(j for j in spec.joints if j.type == mujoco.mjtJoint.mjJNT_FREE)
        for i in range(6):
            a = spec.add_actuator(name=f"help{i}", trntype=mujoco.mjtTrn.mjTRN_JOINT, target=free.name,
                                  gear=list(HELP * (np.arange(6) == i)))
            a.set_to_motor()
            a.ctrllimited = False
    m = spec.compile()
    if gradual:
        m.geom_solimp[soles(m), :3] = GRADUAL
    for name, limit in WEAKER.items():
        m.actuator_forcerange[m.joint(name).id - 1] = -limit, limit
    if helpers:  # the solver looks after the limits, which are looser at first
        m.actuator_forcelimited[:] = False
    return m


def soles(m):
    """The balls under the feet, the only parts that touch the floor."""
    return [g for g in range(m.ngeom) if m.geom_contype[g] and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_SPHERE]


def turned(xs):
    """Total rotation about the y axis in degrees. The final pose alone cannot tell 0 from 360."""
    q = Rotation.from_quat(xs[:, 3:7], scalar_first=True)
    return np.degrees((q[1:] * q[:-1].inv()).as_rotvec()[:, 1].sum())


# ---- sketch -------------------------------------------------------------
def smooth(s):
    s = np.clip(s, 0, 1)
    return s * s * (3 - 2 * s)


def hermite(a, va, b, vb, T, t):
    """Cubic from ``a`` to ``b`` in the time ``T`` with speeds ``va`` and ``vb``."""
    s = t / T
    return ((2 * s**3 - 3 * s**2 + 1) * a + (s**3 - 2 * s**2 + s) * T * va
            + (3 * s**2 - 2 * s**3) * b + (s**3 - s**2) * T * vb)


def pitch(angle):
    return np.array([np.cos(angle / 2), 0, np.sin(angle / 2), 0])


class Sketch:
    """Poses ``qs`` (N + 1, nq) of a flip and whether the feet are on the floor (``on``)."""

    drift = -0.35  # m/s, backward speed in the air
    heights = (0.68, 0.47, 0.72, 0.64, 0.50)  # of the centre of mass: stand, crouch, takeoff, touchdown, land

    def __init__(self, m, rise=RISE):
        self.m, self.d, self.dt = m, mujoco.MjData(m), m.opt.timestep
        self.sites, self.balls = [m.site(n).id for n in FEET], soles(m)
        z, g = dict(zip(("stand", "crouch", "takeoff", "touchdown", "land"), self.heights)), 9.81
        flight = (rise + np.sqrt(rise**2 + 2 * g * (z["takeoff"] - z["touchdown"]))) / g
        # Ends of: stand, crouch, push, flight, landing, stand up, stand
        T = self.times = np.cumsum([0.2, 0.5, 0.27, flight, 0.25, 0.6, 0.3])
        t = np.arange(round(T[-1] / self.dt) + 1) * self.dt
        self.on = (t <= T[2] + 1e-9) | (t >= T[3] - 1e-9)

        q = m.key_qpos[0].copy()
        self.d.qpos[:] = q
        mujoco.mj_kinematics(m, self.d)
        self.ankle = self.d.site_xpos[self.sites[0], 2] - self.lowest()
        knots = [0, T[0], T[1], T[2] - 0.03, T[2] + 0.2, T[3] - 0.15, T[3], T[5]]
        arms = ([0.2, 0.2, 1.0, -2.4, -1.0, -1.0, -0.8, 0.2], [0.25] * 2 + [0.35] * 5 + [0.25],
                [0.9, 0.9, 0.6, 0.4, 0.2, 0.3, 0.6, 0.9])  # shoulder pitch and roll, elbow
        back, fall = -0.03, rise - g * flight
        landing = back + self.drift * flight  # x of the feet after the flip
        qs, guess = [], np.array([-0.6, 1.0])
        for ti, on in zip(t, self.on):
            self._arms(q, [np.interp(ti, knots, a) for a in arms])
            if not on:
                qs.append(None)
                continue
            foot = 0.0 if ti <= T[2] + 1e-9 else landing
            if ti < T[0]:
                lean, x, h = 0, 0, z["stand"]
            elif ti < T[1]:
                s = smooth((ti - T[0]) / 0.5)
                lean, x, h = 0.55 * s, 0, z["stand"] + (z["crouch"] - z["stand"]) * s
            elif ti <= T[2] + 1e-9:
                u = ti - T[1]
                lean = hermite(0.55, 0, -0.30, -4.5, 0.27, u)
                x, h = hermite(0, 0, back, self.drift, 0.27, u), hermite(z["crouch"], 0, z["takeoff"], rise, 0.27, u)
            elif ti < T[4]:
                u = ti - T[3]
                if u < self.dt:
                    guess = np.array([-0.9, 0.8])
                lean = hermite(0.35, -2, 0.45, 0, 0.25, u)
                x, h = hermite(0, 0.5 * self.drift, 0, 0, 0.25, u), hermite(z["touchdown"], fall, z["land"], 0, 0.25, u)
            else:
                s = smooth((ti - T[4]) / 0.6)
                lean, x, h = 0.45 * (1 - s), 0, z["land"] + (z["stand"] - z["land"]) * s
            pose, guess = self._stance(q, lean, SOLE + foot + x, h, foot, guess)
            qs.append(pose)
        self._fly(qs, back, rise, g)
        self.qs = np.array(qs)
        for q, on in zip(self.qs, self.on):  # the soles just touch the floor, or stay above it
            self.d.qpos[:] = q
            mujoco.mj_kinematics(m, self.d)
            low = self.lowest()
            q[2] += -low if on else max(0.002 - low, 0)
        for a, b in zip(self.qs, self.qs[1:]):  # q and -q are the same rotation
            b[3:7] *= np.sign(b[3:7] @ a[3:7]) or 1

    def lowest(self):
        return (self.d.geom_xpos[self.balls, 2] - self.m.geom_size[self.balls, 0]).min()

    def _set(self, q, joint, values):
        for side, v in zip(("left", "right"), np.broadcast_to(values, 2)):
            q[self.m.joint(f"{side}_{joint}_joint").qposadr[0]] = v

    def _arms(self, q, pose):
        self._set(q, "shoulder_pitch", pose[0])
        self._set(q, "shoulder_roll", (pose[1], -pose[1]))
        self._set(q, "elbow", pose[2])

    def _stance(self, q, lean, x, z, foot, guess):
        """``q`` with flat feet at ``foot`` and the centre of mass at (x, z), and its hip and knee angle."""
        q[3:7] = pitch(lean)

        def miss(v):
            self._set(q, "hip_pitch", v[0])
            self._set(q, "knee", v[1])
            self._set(q, "ankle_pitch", np.clip(-(lean + v.sum()), -0.85, 0.5))
            q[:3] = 0
            self._place(q)
            q[:3] = np.array([foot, 0, self.ankle]) - self.d.site_xpos[self.sites].mean(0)
            com = self.d.subtree_com[1] + q[:3]
            return np.array([com[0] - x, com[2] - z])

        v = least_squares(miss, guess, bounds=([-2.5, 0.1], [0.6, 2.7]), xtol=1e-10).x
        miss(v)
        return q.copy(), v

    def _place(self, q):
        self.d.qpos[:] = q
        mujoco.mj_kinematics(self.m, self.d)
        mujoco.mj_comPos(self.m, self.d)

    def _fly(self, qs, back, rise, g):
        """Fill in the flight: a tuck, turning faster the smaller the moment of inertia is."""
        a = next(i for i, q in enumerate(qs) if q is None) - 1
        b = next(i for i in range(a + 1, len(qs)) if qs[i] is not None)
        tuck = qs[a].copy()
        self._arms(tuck, (-1.0, 0.35, 0.2))
        for joint, angle in (("hip_pitch", -2.15), ("knee", 2.35), ("ankle_pitch", -0.2)):
            self._set(tuck, joint, angle)
        s = np.linspace(0, 1, b - a + 1)
        poses = [qs[a] + (tuck - qs[a]) * smooth(v / 0.36) for v in s]
        poses = [q + (qs[b] - q) * smooth((v - 0.6) / 0.4) for q, v in zip(poses, s)]
        rate = 1 / np.array([self._inertia(q) for q in poses])
        angle = np.r_[0, np.cumsum((rate[1:] + rate[:-1]) / 2)]
        angle = -0.30 + (0.35 - 2 * np.pi + 0.30) * angle / angle[-1]
        for i in range(1, b - a):
            q, t = poses[i], i * self.dt
            q[:7] = np.r_[0, 0, 0, pitch(angle[i])]
            self._place(q)
            com = SOLE + back + self.drift * t, 0, self.heights[2] + rise * t - g * t**2 / 2
            q[:3] = np.array(com) - self.d.subtree_com[1]
            qs[a + i] = q

    def _inertia(self, q):
        """Moment of inertia about the y axis through the centre of mass."""
        self._place(np.r_[q[:3], 1, 0, 0, 0, q[7:]])
        total = 0.0
        for b in range(1, self.m.nbody):
            R, r = self.d.ximat[b].reshape(3, 3), self.d.xipos[b] - self.d.subtree_com[1]
            total += (R * self.m.body_inertia[b] @ R.T)[1, 1] + self.m.body_mass[b] * (r[0] ** 2 + r[2] ** 2)
        return total


def press(m, sketch):
    """States and forces (N, nv) that follow the sketch, with feet as deep as their load asks for.

    A floor with elastic contacts carries nothing unless the feet are inside it, and MuJoCo's
    inverse dynamics then tells which joint torques and which forces on the pelvis are missing.
    """
    d, space, dt, nq = mujoco.MjData(m), StateSpace(m), m.opt.timestep, m.nq
    on, N = sketch.on, len(sketch.qs) - 1

    def states(depth):
        xs = np.c_[sketch.qs, np.zeros((N + 1, m.nv))]
        xs[:, 2] -= depth
        xs[1:, nq:] = space.diff(xs[1:], xs[:-1])[:, : m.nv] / dt
        return xs

    def inverse(x, acc):
        d.qpos[:], d.qvel[:], d.qacc[:] = x[:nq], x[nq:], acc
        mujoco.mj_inverse(m, d)
        return d.qfrc_inverse.copy()

    flags = m.opt.enableflags
    m.opt.enableflags |= int(mujoco.mjtEnableBit.mjENBL_INVDISCRETE)
    acc = np.diff(states(np.zeros(N + 1))[:, nq:], axis=0) / dt
    depth = np.where(on, 0.0003, 0.0)
    for _ in range(4):  # the depth changes the speeds, and these the force
        xs, new = states(depth), depth.copy()
        for t in np.flatnonzero(on[:-1]):
            lo, hi, x = -0.0002, 0.0244, xs[t].copy()
            for _ in range(22):
                new[t] = (lo + hi) / 2
                x[2] = sketch.qs[t, 2] - new[t]
                lo, hi = (new[t], hi) if inverse(x, acc[t])[2] > 0 else (lo, new[t])
        new[-1] = new[-2]
        depth = np.where(on, np.convolve(np.pad(new, 2, mode="edge"), [0.1, 0.2, 0.4, 0.2, 0.1], "valid"), 0)
    xs = states(depth)
    forces = np.array([inverse(x, a) for x, a in zip(xs, np.diff(xs[:, nq:], axis=0) / dt)])
    m.opt.enableflags = flags
    return xs, forces


# ---- solve --------------------------------------------------------------
def problem(m, xs):
    """Stay near ``xs`` within the limits of torque, joint angle and speed and between the limbs.

    The units of the constraints are N m, 0.1 rad, rad/s and cm.
    """
    limit, (lo, hi), nu, nv = m.actuator_forcerange[:, 1], m.jnt_range[1:].T, m.nu, m.nv
    limbs, I, Z = limb_limits(m, hips=True), np.eye(nu), np.zeros((nu, 6))
    A = np.block([[Z, 10 * I, Z, 0 * I], [Z, -10 * I, Z, 0 * I], [Z, 0 * I, Z, I], [Z, 0 * I, Z, -I]])

    def extra(x):
        q, v = x[..., 7 : m.nq], x[..., m.nq + 6 :]
        return np.concatenate([10 * (q - hi), 10 * (lo - q), v - SPEED, -v - SPEED, limbs["extra"](x)], -1)

    def extra_jac(x):
        return np.concatenate([np.broadcast_to(A, (*x.shape[:-1], *A.shape)), limbs["extra_jac"](x)], -2)

    path, path_jac = bounds(limit, 2 * nv, extra=extra, extra_jac=extra_jac)
    return Problem(xs[0], xs, len(xs) - 1, Q=np.diag(np.r_[[50.0] * 6, [2.0] * nu, [0.02] * nv]),
                   R=np.diag(1e-5 * (88 / limit) ** 2), Qf=np.diag(np.r_[[50.0] * 6, [5.0] * nu, [1.0] * nv]),
                   path=path, path_jac=path_jac, uref=0.0)


def assisted(threads=None, rounds=25, closed=0.3, rise=RISE, verbose=False, sketch=Sketch):
    """A flip near the sketch, from helper forces that fade out: states, controls, last force [N].

    The help only shrinks after a round that leaves no gap above ``closed``.
    """
    m = planning_model(gradual=True)
    helped, nu = planning_model(helpers=True, gradual=True), m.nu
    limit = m.actuator_forcerange[:, 1]
    xs, forces = press(helped, sketch(m, rise))
    p = problem(m, xs)
    us = np.c_[np.clip(forces[:, 6:], -1.5 * limit, 1.5 * limit), np.clip(forces[:, :6] / HELP, -15, 15)]
    slack = 1.05 * np.maximum(np.abs(us[:, :nu]) - limit, 0).max(0) + 1  # N m beyond the limits
    price = 1e-3

    def path(x, u):
        c = p.path(x, u[..., :nu]).copy()
        c[..., : 2 * nu] -= np.tile(slack, 2)
        return c

    def path_jac(x, u):
        cx, cu = p.path_jac(x, u[..., :nu])
        return cx, np.concatenate([cu, np.zeros((*cu.shape[:-1], 6))], -1)

    dyn = MujocoCPU(helped, nthread=threads, eps=1e-7, skip_jumps=True)
    options = Options(phases=p.N, max_outer=1, max_inner=15, damping=True, restarts=0)
    for i in range(rounds):
        R = np.diag(np.r_[np.diag(p.R), [price] * 6])
        r = HMDDP(dyn, replace(p, path=path, path_jac=path_jac, R=R), options).solve(xs, us)
        xs, us = r.xs, r.us
        force = np.abs(us[:, nu : nu + 3]).max() * HELP[0]
        if verbose:
            print(f"  helper force {force:7.1f} N, torques up to {slack.max():4.1f} N m beyond the limit, "
                  f"gap {r.max_gap:.0e}", flush=True)
        if force < 2 and r.max_gap < 0.01:
            break
        if r.max_gap < closed and r.history:
            slack = 0.7 * slack if slack.max() > 0.5 else 0 * slack
            price *= 3
    dyn.close()
    return xs, us[:, :nu], force


class Settling(HMDDP):
    """Also tells whether the last inner solve reached its tolerance."""

    settled = False

    def _minimize(self, *args):
        out = super()._minimize(*args)
        self.settled = out[5]
        return out


def converge(m, xs, us, reference, threads=None, rounds=12, tau0=0.1, verbose=False):
    """The best valid motion from ``xs, us`` with its contact pattern: (result, worst limit) or None.

    Each round is one inner solve. A round that breaks the motion is undone, and the barrier is
    then tightened less. With contacts the strict stopping test of the solver is rarely met, so
    this returns the cheapest motion without gaps that meets every limit.
    """
    p = replace(problem(m, reference), x0=xs[0])
    keep = ContactPattern.of(m, soles(m), xs)

    def path(x, u):
        return np.concatenate([p.path(x, u) + MARGIN, keep(x)], -1)

    def path_jac(x, u):
        (cx, cu), k = p.path_jac(x, u), keep.jac(x)
        return np.concatenate([cx, k], -2), np.concatenate([cu, np.zeros((*k.shape[:-1], m.nu))], -2)

    kept = replace(p, path=path, path_jac=path_jac, inside=keep.inside)
    dyn = MujocoCPU(m, nthread=threads, eps=1e-8, skip_jumps=True)
    options = Options(phases=p.N, max_outer=1, max_inner=60, tau0=tau0, tau_scale=1.0, damping=True, restarts=0)
    best, worst, penalty, tau, scale, failed = None, 0.0, None, options.tau0, 0.5, 0
    for i in range(rounds):
        solver, start = Settling(dyn, kept, options), copy.deepcopy(penalty)
        if start is not None:
            start.tau = tau
        try:
            r = solver.solve(xs, us, start)
        except ValueError:  # the simulation diverges
            r = None
        limit = np.inf if r is None else float(p.path(r.xs[:-1], r.us).max())
        good = r is not None and r.max_gap < 0.05 and limit < 2
        if verbose:
            print(f"  round {i}: " + (f"cost {r.cost:.4f}, worst limit {limit:+.3f}, gap {r.max_gap:.0e}" if r else
                                      "diverged") + ("" if good else ", undone"), flush=True)
        if good:
            xs, us, penalty, failed = r.xs, r.us, r.penalty, 0
            if limit <= 0 and r.max_gap < 1e-8 and (best is None or r.cost < best.cost):
                gain, best, worst = np.inf if best is None else 1 - r.cost / best.cost, r, limit
                if gain < 1e-3:
                    break
            if solver.settled:
                tau = max(1e-3, tau * scale)
        else:
            failed += 1
            if penalty is None:  # nothing to go back to: start closer to the limits instead
                options = replace(options, tau0=0.1 * options.tau0)
                tau = options.tau0
            else:
                scale **= 0.5
                tau = min(options.tau0, tau / scale)
            if failed > 3:
                break
    dyn.close()
    return (best, worst) if best else None


def following(m, xs, us):
    """The problem of an MPC that follows a flip."""
    p = problem(m, xs)
    p.Q[range(m.nv, m.nv + 6), range(m.nv, m.nv + 6)] = 2.0  # speed of the pelvis
    return replace(p, uref=us, Qf=p.Q.copy())


def track(m, xs, us, horizon, tau, threads=None):
    """MPC follows a flip on the planning model ``m`` itself: states and controls, or None if G1 falls."""
    p, limit = following(m, xs, us), m.actuator_forcerange[:, 1]
    dyn = MujocoCPU(m, nthread=threads, central=False)
    mpc = MPC(dyn, p, horizon=horizon, tau=tau)
    xs, us = [p.x0], []
    try:
        for t in range(p.N):
            us.append(np.clip(mpc.plan(t, xs[-1])[1][0], -limit, limit))
            xs.append(dyn.step(xs[-1][None], us[-1][None])[0])
            if not xs[-1][2] > 0.2:
                return None
    except ValueError:  # the simulation diverges
        return None
    finally:
        dyn.close()
    return np.array(xs), np.array(us)


def stiffen(m, flip, threads=None, verbose=False):
    """``flip``, a valid motion on the gradual floor, solved on the floor of ``m``: like ``converge``.

    The solver keeps the contact pattern of the MPC run it starts from. MPC therefore follows the
    first solution once more, and a second solve starts from there. Not every setting of MPC
    works, so others are tried after a failure.
    """
    best, worst = None, 0.0
    for settings in (((30, 0.1), (30, 0.01), (50, 0.01)), ((30, 0.01), (30, 0.1))):
        for horizon, tau in settings:
            source = best or flip
            run = track(m, source.xs, source.us, horizon, tau, threads)
            if verbose:
                print(f" MPC with {horizon} steps, tau {tau}: {'fell' if run is None else 'followed'}", flush=True)
            # A loose barrier would first push this start far away from the limits, and get stuck
            found = run and converge(m, *run, flip.xs, threads, tau0=0.01, verbose=verbose)
            if found and (best is None or found[0].cost < best.cost):
                best, worst = found
                break
        if best is None:
            return None
    return best, worst


def solve(threads=None, rise=RISE, verbose=False, sketch=Sketch, stiff=True):
    """The flip from a ``sketch``: (model, result, worst limit). A limit is met if it is <= 0."""
    if verbose:
        print("with helper forces:", flush=True)
    xs, us, force = assisted(threads, rise=rise, verbose=verbose, sketch=sketch)
    if verbose:
        print("without:", flush=True)
    gradual = planning_model(gradual=True)
    found = converge(gradual, xs, us, xs, threads, verbose=verbose)
    if found is None:
        raise RuntimeError(f"no valid flip; the last helper force was {force:.0f} N")
    if not stiff:
        return gradual, *found
    if verbose:
        print("on the usual floor:", flush=True)
    m = planning_model()
    found = stiffen(m, found[0], threads, verbose)
    if found is None:
        raise RuntimeError("no valid flip on the usual floor")
    return m, *found


def perform(m, xs, us, threads=None, latency=0.02):
    """A robot on a stiff floor follows the solution with MPC. Same as ``simulate``.

    The simulation waits ``latency`` seconds for each plan, whatever it takes to compute: the
    planner looks 0.5 s ahead and does not run in real time.
    """
    p = following(m, xs, us)
    mpc = MPC(MujocoCPU(m, nthread=threads, central=False), p, horizon=50, tau=0.1, feedback=0.5)
    return simulate(mpc, g1(soft=False, timestep=0.002), p, extra_steps=60, latency=latency,
                    limit=m.actuator_forcerange[:, 1], fallen=0.2)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--perform", action="store_true", help="also follow the solution on a stiff floor with MPC")
    ap.add_argument("--threads", type=int)
    ap.add_argument("--rise", type=float, default=RISE, help="upward speed at take-off in the sketch [m/s]")
    ap.add_argument("--save", metavar="NPZ", help="the states, torques and feedback gains of the solution")
    ap.add_argument("--load", metavar="NPZ", help="a saved solution, instead of solving")
    ap.add_argument("--video", metavar="MP4", help="of the solution, or of the robot with --perform")
    args = ap.parse_args()
    if args.load:
        m, data = planning_model(), np.load(args.load)
        xs, us = data["xs"], data["us"]
    else:
        start = time.perf_counter()
        m, r, worst = solve(args.threads, args.rise, verbose=True)
        xs, us = r.xs, r.us
        print(f"solved in {time.perf_counter() - start:.0f} s: cost={r.cost:.4f} worst limit={worst:+.3f} "
              f"gap={r.max_gap:.0e} turned {abs(turned(xs)):.0f} deg")
        if args.save:
            np.savez_compressed(args.save, xs=xs, us=us, K=r.K)
    if args.perform:
        xs, _, times, up = perform(m, xs, us, args.threads)
        print(f"{'landed' if up else 'FELL'}: turned {abs(turned(xs)):.0f} deg, pelvis at {xs[-1, 2]:.2f} m, "
              f"planning {1e3 * np.median(times):.0f} ms for every 20 ms")
    if args.video:
        save_video(m, xs, args.video, (xs[:, 0].mean(), 0, 0.75), 3.2, 90, -8)


if __name__ == "__main__":
    main()
