"""The Sharpa Wave hand repeats a recorded human hand: it lifts a cup, tilts it to pour and sets it down.

    uv run python -m hm_ddp.examples.contact.retarget_hand --video videos/search_hm_ilqr/sharpa_pour.mp4

The recording is the example demo of DexRetargetBench (https://dexretargetbench.github.io/), a sequence
of TACO: the pose of the cup and of the right hand at 30 Hz, see ``assets/taco/SOURCE.md``. The robot is
the benchmark's: the hand on a free wrist that a soft servo pulls to a target pose, simulated at 1/300 s.
Only joint targets and that wrist target are sent.

Three stages. ``fit`` maps the human hand to the robot's frame by frame and ignores all forces: the
fingertips follow the human's as far as possible while no part of the hand enters the cup, the table or
the hand itself. ``guess`` turns that sketch into controls: the wrist target leads the sketch by what
the servo lags, and the fingers close a little further where they hold the cup. ``Tracker`` follows the
demo in closed loop: every 50 ms it tries random corrections of the next half second in simulation,
checks the best under other friction, and lets HM-iLQR improve the winner.
"""

import argparse
import copy
import time
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation, Slerp

from hm_ddp import HMDDP, MujocoCPU, Options, Problem
from hm_ddp.dynamics import central_difference
from hm_ddp.examples.contact.inhand import HAND
from hm_ddp.examples.video import add_geom, save_video
from hm_ddp.statespace import StateSpace

DEMO = Path(__file__).parents[1] / "assets" / "taco" / "seq_20230930_121"
DT = 0.01  # s, one control
SUB = 3  # simulation steps for each control: at 10 ms this hand and cup can blow up, the benchmark uses 1/300 s
WRIST = np.array([[0, -1, 0], [0, 0, 1], [-1, 0, 0]], float)  # columns: the human wrist's axes in the robot wrist's frame
FINGERS = ("thumb", "index", "middle", "ring", "pinky")
PADS = dict(thumb=[0.001396, 0.0, 0.000319], index=[0.003567, 0.0, -0.001245], middle=[0.003567, 0.0, -0.001245],
            ring=[0.003567, 0.0, -0.001245], pinky=[0.003567, 0.0, -0.001245])  # the pad in the frame of the fingertip site
NH = 28  # wrist 6 and fingers 22
CLEAR = 0.001  # m that the sketch keeps between the hand and everything else
SQUEEZE = 0.15  # rad that a finger's flexion targets go past the sketch while it holds the cup
# the benchmark's rule for success: the cup this close to the demo's at every frame, and on average
EVERY_FRAME, ON_AVERAGE = (0.05, 30.0), (0.025, 15.0)  # m and degrees
# a correction of the tracker: wrist position (m), wrist rotation (rad), how much further each finger closes (rad)
SIGMA = np.r_[[0.003] * 3, [0.02] * 3, [0.05] * 5]
LOW, HIGH = np.r_[[-0.02] * 3, [-0.15] * 3, [-0.2] * 5], np.r_[[0.02] * 3, [0.15] * 3, [0.5] * 5]
KNOT = 10  # control steps between the knots of a correction
# weights of the tracking cost: cup position and rotation, then hand joints and all velocities, far lighter
WEIGHTS = np.r_[[1e5] * 3, [2e3] * 3, [20] * 3, [5] * 3, [0.5] * 22, [0.1] * 6, [0.01] * 28]
CONTROL = 10 * np.r_[[1.0] * 22, [100.0] * 3, [1.0] * 3]  # a wrist target in meters counts like ten times as many radians


@dataclass
class Demo:
    t: np.ndarray  # (n,) s
    cup: np.ndarray  # (n, 7) position and quaternion
    wrist_pos: np.ndarray  # (n, 3)
    wrist_rot: Rotation  # n rotations of the robot's wrist frame
    tips: np.ndarray  # (n, 5, 3) the human's fingertips


def demo(dt=DT):
    """The recording at the time step ``dt``."""
    d = np.load(DEMO / "reference.npz")
    t = d["time_s"]
    new = np.arange(0, t[-1] + 1e-9, dt)
    lin = lambda a: np.stack([np.interp(new, t, c) for c in a.reshape(len(t), -1).T], 1).reshape(len(new), *a.shape[1:])
    turn = lambda q: Slerp(t, Rotation.from_quat(q, scalar_first=True))(new)
    cup = np.c_[lin(d["cup_pos_m"]), turn(d["cup_quat_wxyz"]).as_quat(scalar_first=True)]
    return Demo(new, cup, lin(d["wrist_pos_m"]), turn(d["wrist_quat_wxyz"]) * Rotation.from_matrix(WRIST.T), lin(d["fingertips_m"]))


def scene(timestep=DT / SUB, friction=1.0, mass=1.0, rec=None):
    """The cup on the table and the hand on its wrist servo, at the demo's first wrist pose.

    qpos: cup (7), wrist (3 slides, 3 hinges), fingers (22). ctrl: finger targets (22), wrist targets (6).
    """
    rec = rec or demo()
    spec = mujoco.MjSpec.from_file(str(DEMO / "scene.xml"))
    spec.option.timestep = timestep
    spec.attach(mujoco.MjSpec.from_file(str(HAND)), frame=spec.worldbody.add_frame(), prefix="")
    base = spec.body("right_hand_C_MC")
    base.pos, base.quat = rec.wrist_pos[0], rec.wrist_rot[0].as_quat(scalar_first=True)
    for b in spec.bodies:
        if b.name.startswith("right_"):
            b.gravcomp = 1
    # the benchmark's wrist: a carriage of 2 kg and 0.2 kg m^2 on a critically damped servo of 300 N/m and 20 N m/rad
    wrist = (("p", mujoco.mjtJoint.mjJNT_SLIDE, 2.0, 1.0, 300.0, 3.3), ("r", mujoco.mjtJoint.mjJNT_HINGE, 0.2, 3.0, 20.0, 0.21))
    for kind, joint, armature, limit, _, _ in wrist:
        for i, axis in enumerate(np.eye(3)):
            base.add_joint(name=f"wrist_{kind}{i}", type=joint, axis=axis, armature=armature, range=[-limit, limit])
    for kind, _, _, limit, kp, inertia in wrist:  # inertia: of the carriage and the hand
        for i in range(3):
            a = spec.add_actuator(name=f"wrist_{kind}{i}", target=f"wrist_{kind}{i}", trntype=mujoco.mjtTrn.mjTRN_JOINT)
            a.gaintype, a.biastype = mujoco.mjtGain.mjGAIN_FIXED, mujoco.mjtBias.mjBIAS_AFFINE
            a.gainprm[0], a.biasprm[:3] = kp, [0, -kp, -2 * np.sqrt(kp * inertia)]
            a.ctrlrange, a.ctrllimited = [-limit, limit], True
    spec.worldbody.add_light(pos=[0, -0.5, 2], dir=[0, 0.3, -1], diffuse=[0.6] * 3)
    model = spec.compile()
    cup = model.body("object_tool").id
    model.geom_friction[:, 0] *= friction
    model.body_mass[cup] *= mass
    model.body_inertia[cup] *= mass
    return model


# ---- fit: a sketch without forces ---------------------------------------------------------------
def step_qp(H, g, A, b, sweeps=60):
    """argmin 1/2 x'Hx - g'x subject to A x >= b, by projected Gauss-Seidel on the dual."""
    x0 = np.linalg.solve(H, g)
    if not len(A):
        return x0
    HA = np.linalg.solve(H, A.T)
    D, c = A @ HA, A @ x0 - b
    lam, diag = np.zeros(len(b)), np.maximum(np.diag(D), 1e-12)
    for _ in range(sweeps):
        for i in range(len(b)):
            lam[i] = max(0.0, lam[i] - (D[i] @ lam + c[i]) / diag[i])
    return x0 + HA @ lam


class Fitter:
    """Moves the hand so that no pair of geoms is closer than ``CLEAR``."""

    METRIC = np.r_[[100.0] * 3, [1.0] * 25]  # a millimeter of the wrist counts like 0.01 rad of a joint

    def __init__(self, model, margin=0.012, inset=0.03):
        self.m = m = copy.copy(model)
        self.hand = np.array([m.body(i).name.startswith("right_") for i in range(m.nbody)])
        m.geom_margin[self.hand[m.geom_bodyid]] = margin  # so that pairs are reported before they touch
        self.margin, self.d = margin, mujoco.MjData(m)
        # The fingers stay ``inset`` inside their joint ranges: at a limit the simulated step has a kink, and
        # a motion that rests on it has no useful derivatives.
        self.lo, self.hi = m.jnt_range[1:].T.copy()
        self.lo[6:] += inset
        self.hi[6:] -= inset
        self.cup = m.body("object_tool").id

    def place(self, pose, q):
        self.d.qpos[:7], self.d.qpos[7:] = pose, q
        mujoco.mj_fwdPosition(self.m, self.d)

    def near(self, q):
        """Rows A, b of the conditions A dq >= b: every close pair stays ``CLEAR`` apart, every joint in its range."""
        m, d = self.m, self.d
        A, b = [], []
        J1, J2 = np.zeros((3, m.nv)), np.zeros((3, m.nv))
        for c in d.contact[: d.ncon]:
            b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
            if not (self.hand[b1] or self.hand[b2]):
                continue
            mujoco.mj_jac(m, d, J1, None, c.pos, b1)
            mujoco.mj_jac(m, d, J2, None, c.pos, b2)
            A.append(c.frame[:3] @ (J2 - J1)[:, 6:])  # the normal points from geom1 to geom2
            b.append(CLEAR - c.dist)
        A, b = np.array(A).reshape(-1, NH), np.array(b)
        worst = b.max(initial=-np.inf)
        b = np.minimum(b, 0.004)  # leave a deep penetration in several steps
        return np.r_[A, np.eye(NH), -np.eye(NH)], np.r_[b, self.lo - q, q - self.hi], worst

    def project(self, pose, q, iters=30, tol=2e-5):
        """The closest configuration to ``q`` that is clear."""
        q = q.copy()
        for _ in range(iters):
            self.place(pose, q)
            A, b, worst = self.near(q)
            if worst < tol:
                break
            q = np.clip(q + step_qp(np.diag(self.METRIC), np.zeros(NH), A, b), self.lo, self.hi)
        return q

    def distances(self, pose, q):
        """How far each finger is from the cup, at most the margin."""
        m, d = self.m, self.d
        self.place(pose, q)
        gap = dict.fromkeys(FINGERS, self.margin)
        for c in d.contact[: d.ncon]:
            b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
            if self.cup in (b1, b2):
                name = m.body(b2 if b1 == self.cup else b1).name
                for f in FINGERS:
                    if f"_{f}_" in name:
                        gap[f] = min(gap[f], c.dist)
        return [gap[f] for f in FINGERS]


def fit(rec=None, frames=None, iters=8, first=400, limit=0.08, sigma=2.0,
        w_tip=1.0, w_wrist=0.1, w_rot=0.02, w_smooth=0.05, w_rest=2e-3):
    """The hand's configuration (n, 28) at every frame of the demo, clear of the cup, the table and itself,
    and the distance of each finger to the cup (n, 5).

    Each frame starts from the one before and takes small steps. Every step solves a least-squares problem,
    the fingertips and the wrist at the human's, under the linearized conditions of ``Fitter.near``. The
    result is smoothed over ``sigma`` frames and cleared once more.
    """
    rec = rec or demo()
    n = frames or len(rec.t)
    fitter = Fitter(scene(DT, rec=rec))
    m, d = fitter.m, fitter.d
    base = m.body("right_hand_C_MC").id
    sites = [m.site(f"right_{f}_fingertip").id for f in FINGERS]
    q, out = np.zeros(NH), []
    Jp, Jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
    rest = np.zeros((22, NH))
    rest[:, 6:] = np.eye(22)
    for t in range(n):
        prev = q.copy()
        for _ in range(iters if t else first):
            fitter.place(rec.cup[t], q)
            rows, res = [], []
            for k, (f, s) in enumerate(zip(FINGERS, sites)):
                p = d.site_xpos[s] + d.site_xmat[s].reshape(3, 3) @ PADS[f]
                mujoco.mj_jac(m, d, Jp, None, p, m.site_bodyid[s])
                rows.append(w_tip * Jp[:, 6:])
                res.append(w_tip * (rec.tips[t, k] - p))
            mujoco.mj_jac(m, d, Jp, Jr, d.xpos[base], base)
            rows.append(w_wrist * Jp[:, 6:])
            res.append(w_wrist * (rec.wrist_pos[t] - d.xpos[base]))
            now = Rotation.from_matrix(d.xmat[base].reshape(3, 3))
            rows.append(w_rot * Jr[:, 6:])
            res.append(w_rot * (rec.wrist_rot[t] * now.inv()).as_rotvec())
            if t:  # the first frame has no frame before it
                rows.append(w_smooth * np.eye(NH))
                res.append(w_smooth * (prev - q))
            rows.append(w_rest * rest)
            res.append(w_rest * (0.3 - q[6:]))
            J, r = np.concatenate(rows), np.concatenate(res)
            A, b, _ = fitter.near(q)
            damp = 1e-4 if t else 1e-2  # the first frame has nothing else that keeps its steps small
            dq = step_qp(J.T @ J + damp * np.eye(NH), J.T @ r, A, b)
            q = np.clip(q + min(1.0, limit / max(np.abs(dq).max(), 1e-12)) * dq, fitter.lo, fitter.hi)
        q = fitter.project(rec.cup[t], q)
        out.append(q.copy())
    smooth = gaussian_filter1d(np.array(out), sigma, axis=0, mode="nearest")
    smooth[0] = out[0]
    qs = np.array([fitter.project(rec.cup[t], smooth[t]) for t in range(n)])
    return qs, np.array([fitter.distances(rec.cup[t], qs[t]) for t in range(n)]), smooth


def flexion():
    """(5, 22): the joints that close each finger."""
    flex = np.zeros((5, 22))
    flex[0, [2, 4]] = 1  # thumb: MCP_FE and IP
    for k in range(1, 5):
        a = 5 + 4 * (k - 1) + (k == 4)  # the little finger has one more joint before these
        flex[k, [a, a + 2, a + 3]] = 1  # MCP_FE, PIP, DIP
    return flex


@dataclass
class Sketch:
    ref: np.ndarray  # (n, nx) the demo's cup and the fitted hand, with velocities
    guess: np.ndarray  # (n - 1, 28) controls
    grip: np.ndarray  # (n, 5) how much each finger holds the cup, 0 to 1
    low: np.ndarray
    high: np.ndarray

    def save(self, filename):
        np.savez(filename, ref=self.ref, guess=self.guess, grip=self.grip, low=self.low, high=self.high)

    @classmethod
    def load(cls, filename):
        d = np.load(filename)
        return cls(*(d[k] for k in ("ref", "guess", "grip", "low", "high")))


def guess(rec=None, frames=None):
    """The sketch as a reference trajectory and controls that roughly follow it."""
    rec = rec or demo()
    qs, dist, smooth = fit(rec, frames)
    n = len(qs)
    m = scene(DT, rec=rec)
    space, d = StateSpace(m), mujoco.MjData(m)
    ref = np.c_[rec.cup[:n], qs, np.zeros((n, m.nv))]
    ref[1:-1, m.nq:] = space.diff(ref[2:], ref[:-2])[:, : m.nv] / (2 * DT)
    # The wrist servo: M a = kp (u - q) - kv v, so the target that makes it follow is u = q + (kv v + M a) / kp
    vel = np.gradient(smooth, DT, axis=0)
    acc = np.gradient(vel, DT, axis=0)
    kp, kv = -m.actuator_biasprm[22:28, 1], -m.actuator_biasprm[22:28, 2]
    lead, M = np.zeros((n, 6)), np.zeros((m.nv, m.nv))
    for i in range(n):
        d.qpos[:7], d.qpos[7:] = rec.cup[i], qs[i]
        mujoco.mj_forward(m, d)
        for k in range(6, 12):
            unit, res = np.zeros(m.nv), np.zeros(m.nv)
            unit[k] = 1
            mujoco.mj_mulM(m, d, res, unit)
            M[:, k] = res
        lead[i] = (kv * vel[i, :6] + M[6:12, 6:12] @ acc[i, :6]) / kp
    # a finger holds the cup while it is within 2.5 mm of it and the cup is off the table
    hold = np.flatnonzero(rec.cup[:n, 2] > rec.cup[0, 2] + 0.001)
    grip = np.zeros((n, 5))
    if len(hold):
        span = slice(max(hold[0] - 25, 0), hold[-1] + 10)
        grip[span] = dist[span] < 0.0025
    grip = gaussian_filter1d(grip, 5, axis=0, mode="nearest")
    low, high = m.actuator_ctrlrange.T.copy()
    us = np.c_[qs[1:, 6:] + SQUEEZE * grip[1:] @ flexion(), qs[1:, :6] + lead[1:]]
    return Sketch(ref, np.clip(us, low, high), grip, low, high)


# ---- track: closed loop -------------------------------------------------------------------------
class Fine:
    """A control step made of ``SUB`` steps of the simulation."""

    def __init__(self, model, eps=1e-4, threads=None):
        self.inner, self.eps = MujocoCPU(model, nthread=threads, eps=eps), eps
        self.dt = SUB * self.inner.dt

    def __getattr__(self, name):
        return getattr(self.inner, name)

    def step(self, x, u):
        for _ in range(SUB):
            x = self.inner.step(x, u)
        return x

    def linearize(self, x, u):
        # a contact that is just being made is left out, see central_difference
        return central_difference(self.step, self.inner.space, x, u, self.eps, skip_jumps=True)


def errors(sketch, xs):
    """The cup's distance (m) and angle (degrees) from the demo's at every step."""
    ref = sketch.ref[: len(xs)]
    turn = Rotation.from_quat(xs[:, 3:7], scalar_first=True) * Rotation.from_quat(ref[:, 3:7], scalar_first=True).inv()
    return np.linalg.norm(xs[:, :3] - ref[:, :3], axis=1), np.rad2deg(turn.magnitude())


def surface(n=2000, seed=0):
    """Points (n, 3) spread evenly over the cup's surface, in the frame of its body."""
    m = scene()
    g = m.geom("tool_visual").id
    k = m.geom_dataid[g]
    v = m.mesh_vert[m.mesh_vertadr[k] :][: m.mesh_vertnum[k]].astype(float)
    v = Rotation.from_quat(m.geom_quat[g], scalar_first=True).apply(v) + m.geom_pos[g]
    a, b, c = np.moveaxis(v[m.mesh_face[m.mesh_faceadr[k] :][: m.mesh_facenum[k]]], 1, 0)
    area = np.linalg.norm(np.cross(b - a, c - a), axis=1)
    rng = np.random.default_rng(seed)
    f = rng.choice(len(area), n, p=area / area.sum())
    r, t = np.sqrt(rng.random((n, 1))), rng.random((n, 1))
    return (1 - r) * a[f] + r * (1 - t) * b[f] + r * t * c[f]


def surface_error(sketch, xs):
    """The benchmark's position error: the mean distance (m) of the cup's surface points from the demo's, at every step."""
    points = surface()
    at = lambda x: x[:, None, :3] + np.einsum("tij,nj->tni", Rotation.from_quat(x[:, 3:7], scalar_first=True).as_matrix(), points)
    return np.linalg.norm(at(xs) - at(sketch.ref[: len(xs)]), axis=-1).mean(1)


def success(sketch, xs):
    """The benchmark's two rules for the object: at every frame, and on average."""
    if not np.isfinite(xs).all():
        return False, False
    pos, ang = surface_error(sketch, xs), errors(sketch, xs)[1]
    return (bool(pos.max() <= EVERY_FRAME[0] and ang.max() <= EVERY_FRAME[1]),
            bool(pos.mean() <= ON_AVERAGE[0] and ang.mean() <= ON_AVERAGE[1]))


class Tracker:
    """Follows the demo by trying corrections of the sketch's controls in simulation.

    A correction moves the wrist target and closes or opens each finger, piecewise linear in time with a
    knot every 0.1 s. Every ``every`` controls, ``samples`` corrections of the next ``horizon`` are
    simulated from the current state and scored with the tracking cost, twice, the second time closer to
    the best. The best ``finalists`` are simulated again with less and more friction, and the one with
    the lowest total cost wins. HM-iLQR then takes ``polish`` steps from the winner over the same window,
    and its plan replaces the winner if the three frictions together find it better.
    """

    def __init__(self, sketch, horizon=50, every=5, samples=256, finalists=32, polish=4, seed=0, threads=None):
        self.s, self.H, self.every, self.samples, self.finalists, self.polish = sketch, horizon, every, samples, finalists, polish
        self.N = len(sketch.guess)
        self.model = scene()
        self.dyn = Fine(self.model, threads=threads)
        self.space = self.dyn.space
        self.frictions = [scene(friction=f) for f in (0.8, 1.25)]
        self.rng = np.random.default_rng(seed)
        self.knots = horizon // KNOT + 1
        at = np.arange(horizon) / KNOT  # where each step lies among the knots
        self.lower = np.minimum(at.astype(int), self.knots - 2)
        self.frac = at - self.lower
        self.spread = np.zeros((11, NH))  # from a correction to the controls
        self.spread[:6, 22:] = np.eye(6)
        self.spread[6:, :22] = flexion()
        self.delta = np.zeros((self.knots, 11))
        self.improved = []  # for each plan, the cost before and after HM-iLQR

    def controls(self, delta, i):
        """(B, H, nu) controls of the corrections (B, knots, 11) from step i."""
        d = delta[:, self.lower] * (1 - self.frac)[:, None] + delta[:, self.lower + 1] * self.frac[:, None]
        return np.clip(self.s.guess[np.minimum(i + np.arange(self.H), self.N - 1)] + d @ self.spread, self.s.low, self.s.high)

    def cost(self, X, U, i):
        """The tracking cost of the states (B, H, nx) that follow the controls (B, H, nu) from step i."""
        e = self.space.diff(X, self.s.ref[np.minimum(i + 1 + np.arange(self.H), self.N)])
        v = U - self.s.guess[np.minimum(i + np.arange(self.H), self.N - 1)]
        with np.errstate(all="ignore"):
            c = 0.5 * DT * ((WEIGHTS * e**2).sum(-1) + (CONTROL * v**2).sum(-1)).sum(-1)
        return np.where(np.isfinite(c), c, np.inf)

    def rollout(self, x, U, model=None):
        return self.dyn.inner.rollout(x, U, models=None if model is None else [model] * len(U), substeps=SUB)

    def robust(self, x, U, i):
        """The cost summed over the planner's friction and the two others."""
        return sum(self.cost(self.rollout(x, U, model), U, i) for model in (None, *self.frictions))

    def refine(self, x, us, i):
        """A few HM-iLQR steps on the plan, one phase over the window."""
        nodes = np.minimum(i + np.arange(self.H + 1), self.N)
        ndx, nu = self.space.ndx, NH
        p = Problem(x, self.s.ref[nodes], self.H, Q=np.diag(WEIGHTS), R=np.diag(CONTROL), Qf=DT * np.diag(WEIGHTS),
                    uref=self.s.guess[np.minimum(nodes[:-1], self.N - 1)],
                    # the simulator clamps the controls to their ranges itself, so there is nothing to constrain
                    path=lambda x, u: np.full((*u.shape[:-1], 1), -1.0),
                    path_jac=lambda x, u: (np.zeros((*u.shape[:-1], 1, ndx)), np.zeros((*u.shape[:-1], 1, nu))))
        options = Options(phases=1, max_outer=1, max_inner=self.polish, tau0=1e-4, restarts=0, merge=False, n_alphas=6)
        r = HMDDP(self.dyn, p, options).solve(np.r_[x[None], self.rollout(x, us[None])[0]], us)
        return np.clip(r.us, self.s.low, self.s.high)

    def plan(self, i, x):
        """The controls of the next ``horizon`` steps from state ``x`` at step ``i``."""
        if i:  # the last plan, moved on in time
            at = np.arange(self.knots) * KNOT
            self.delta = np.array([np.interp(at + self.every, at, c) for c in self.delta.T]).T
        for r in range(2):
            cand = self.delta + self.rng.normal(size=(self.samples, self.knots, 11)) * SIGMA * 0.5**r
            cand[0], cand[1] = self.delta, 0.0
            cand = np.clip(cand, LOW, HIGH)
            U = self.controls(cand, i)
            c = self.cost(self.rollout(x, U), U, i)
            top = np.argsort(c)[: self.finalists]
            others = sum(self.cost(self.rollout(x, U[top], model), U[top], i) for model in self.frictions)
            self.delta = cand[top[int(np.argmin(c[top] + others))]]
        us = self.controls(self.delta[None], i)[0]
        if self.polish:
            both = np.stack([us, self.refine(x, us, i)])
            c = self.robust(x, both, i)
            self.improved.append(tuple(c))
            if c[1] < c[0]:
                us = both[1]
        return us


def track(sketch, world=None, seed=0, **settings):
    """States (n, nx) and controls of the tracker in the simulated ``world``, which may differ from its model."""
    world = world or scene()
    sub = round(DT / world.opt.timestep)
    tracker = Tracker(sketch, seed=seed, **settings)
    d = mujoco.MjData(world)
    d.qpos[:], d.qvel[:] = sketch.ref[0, : world.nq], sketch.ref[0, world.nq:]
    xs, sent = [sketch.ref[0]], []
    for i in range(tracker.N):
        if i % tracker.every == 0:
            us = tracker.plan(i, np.r_[d.qpos, d.qvel])
        d.ctrl[:] = us[i % tracker.every]
        sent.append(d.ctrl.copy())
        for _ in range(sub):
            mujoco.mj_step(world, d)
        xs.append(np.r_[d.qpos, d.qvel])
    tracker.dyn.close()
    return np.array(xs), np.array(sent), tracker


def describe(sketch, xs):
    if not np.isfinite(xs).all():
        return "the simulation blew up"
    pos, ang = errors(sketch, xs)
    every, mean = success(sketch, xs)
    surf = surface_error(sketch, xs)
    return (f"cup {1000 * pos.mean():.1f} mm and {ang.mean():.1f} deg from the demo's on average ({'ok' if mean else 'FAILED'}), "
            f"at most {1000 * pos.max():.0f} mm and {ang.max():.0f} deg ({'ok' if every else 'FAILED'}), "
            f"at the end {1000 * pos[-1]:.0f} mm and {ang[-1]:.0f} deg; "
            f"its surface {1000 * surf.mean():.1f} mm on average, at most {1000 * surf.max():.0f} mm")


def save(xs, filename, rec=None):
    """The demo's cup in translucent green and the human's fingertips as yellow dots."""
    rec = rec or demo()
    m = scene(DT, rec=rec)
    table = m.geom("table").id
    m.geom_group[table], m.geom_rgba[table] = 0, [0.75, 0.68, 0.58, 1]
    shape = m.geom("tool_visual").id

    def decorate(scn, i):
        i = min(i, len(rec.t) - 1)
        for p in rec.tips[i]:
            add_geom(scn, mujoco.mjtGeom.mjGEOM_SPHERE, [0.006] * 3, p, rgba=(1, 0.75, 0.1, 1))
        turn = Rotation.from_quat(rec.cup[i, 3:7], scalar_first=True)
        offset = Rotation.from_quat(m.geom_quat[shape], scalar_first=True)
        add_geom(scn, m.geom_type[shape], m.geom_size[shape], rec.cup[i, :3] + turn.apply(m.geom_pos[shape]),
                 (turn * offset).as_matrix(), (0.1, 0.8, 0.2, 0.35))
        scn.geoms[scn.ngeom - 1].dataid = 2 * m.geom_dataid[shape]

    save_video(m, xs, filename, (0.12, -0.14, 0.82), 0.55, 35, -30, decorate=decorate, hold=0.5)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--friction", type=float, default=1.0, help="of the simulated world, times the planner's")
    parser.add_argument("--mass", type=float, default=1.0, help="of the simulated cup, times the planner's")
    parser.add_argument("--polish", type=int, default=4, help="HM-iLQR steps on each plan; 0 for the search alone")
    parser.add_argument("--sketch", help="keep the fitted sketch in this file, and use it if it is there")
    parser.add_argument("--threads", type=int)
    parser.add_argument("--video")
    args = parser.parse_args()
    t0 = time.perf_counter()
    if args.sketch and Path(args.sketch).exists():
        sketch = Sketch.load(args.sketch)
    else:
        sketch = guess()
        print(f"fitted {len(sketch.ref)} frames in {time.perf_counter() - t0:.0f} s")
        if args.sketch:
            sketch.save(args.sketch)
    t0 = time.perf_counter()
    xs, _, tracker = track(sketch, scene(friction=args.friction, mass=args.mass), args.seed, polish=args.polish, threads=args.threads)
    print(f"{describe(sketch, xs)}; {time.perf_counter() - t0:.0f} s for {len(sketch.guess) * DT:.1f} s of motion")
    if tracker.improved:
        c = np.array(tracker.improved)
        print(f"HM-iLQR improved {int((c[:, 1] < c[:, 0]).sum())} of {len(c)} plans")
    if args.video:
        save(xs, args.video)
        print(f"saved {args.video}")


if __name__ == "__main__":
    main()
