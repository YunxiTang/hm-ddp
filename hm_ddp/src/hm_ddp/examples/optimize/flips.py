"""Unitree G1 does a forward and a side flip, solved like the one in ``backflip.py``.

    uv run python -m hm_ddp.examples.optimize.flips frontflip --video videos/hm_ilqr/g1_frontflip.mp4
    uv run python -m hm_ddp.examples.optimize.flips sideflip --video videos/hm_ilqr/g1_sideflip.mp4

Only the sketches differ. A forward flip is a backflip played backward. The side flip repeats a
person in the CMU motion capture database (recording 90_08), who pushes off with one leg.
"""

import argparse
import time
from itertools import pairwise

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from hm_ddp.examples.optimize import backflip
from hm_ddp.examples.optimize.backflip import Sketch, hermite, smooth, soles
from hm_ddp.examples.optimize.humanoid import FEET, SOLE, limb_distances
from hm_ddp.examples.optimize.retarget import ARMS, DATA, SIDES, Bvh, cmu_file, draw_skeleton
from hm_ddp.examples.video import save_video
from hm_ddp.statespace import quat_log

# (body, its parent, joint, its parent), like ``ARMS``
LEGS = [link for s, S in SIDES for link in (
    (f"{s}_knee_link", f"{s}_hip_roll_link", f"{S}Leg", f"{S}UpLeg"),
    (f"{s}_ankle_roll_link", f"{s}_knee_link", f"{S}Foot", f"{S}Leg"))]


def turned(xs):
    """Total rotation about horizontal axes in degrees, for a flip in any direction."""
    q = Rotation.from_quat(xs[:, 3:7], scalar_first=True)
    return np.degrees(np.hypot(*(q[1:] * q[:-1].inv()).as_rotvec().sum(0)[:2]))


class Front(Sketch):
    """The backflip of ``Sketch`` played backward."""

    def __init__(self, m, rise=3.0):
        super().__init__(m, rise)
        self.qs, self.on = self.qs[::-1].copy(), self.on[::-1].copy()
        self.qs[:, 0] -= self.qs[0, 0]


class Side:
    """Poses ``qs`` (N + 1, nq) of the recorded side flip and whether a foot is on the floor (``on``).

    The directions of the trunk, arms and legs come from the recording, the feet stay in place
    while they stand, and the centre of mass follows a path that is ballistic in the air. G1 jumps
    higher than the person and stays in the air for longer. The small hop before the flip is left out.
    """

    file = "90_08"
    standing, end = 1.25, 2.45  # s, times in the recording
    crouch, right_off, left_off, right_down, left_down, landed = 1.575, 1.615, 1.715, 1.965, 2.035, 2.09
    heights = (0.68, 0.50, 0.70, 0.60, 0.48)  # of the centre of mass: stand, crouch, takeoff, touchdown, land
    scale, apart, push = 0.77, 0.12, 0.27  # size of G1 relative to the person, feet from the middle [m], push-off [s]

    def __init__(self, m, rise=2.4):
        self.m, self.d, dt = m, mujoco.MjData(m), m.opt.timestep
        self.sites, self.balls = [m.site(n).id for n in FEET], soles(m)
        zoff, zon, g = self.heights[2], self.heights[3], 9.81
        self.flight = (rise + np.sqrt(rise**2 + 2 * g * (zoff - zon))) / g
        # Ends of: stand, crouch, push, flight, landing, stand up, stand
        T = self.times = np.cumsum([0.2, 0.5, self.push, self.flight, 0.25, 0.6, 0.3])
        self.t = t = np.arange(round(T[-1] / dt) + 1) * dt

        poses = [self.crouch, self.left_off, self.right_down, self.landed]
        self._record(np.interp(t, T[1:5], poses))
        left_down, right_off = np.interp([self.left_down, self.right_off], poses, T[1:5])
        self.feet_on = np.stack([(t <= T[2] + 1e-9) | (t >= left_down - 1e-9),
                                 (t <= right_off + 1e-9) | (t >= T[3] - 1e-9)], 1)
        self.on = self.feet_on.any(1)
        self._places(rise, g)
        self.qs = self._seat(self._fit())

    lowest = Sketch.lowest

    def _record(self, times):
        """Joint positions and rotations at these times, turned so that the person first faces along x."""
        b = Bvh(cmu_file(self.file, DATA))
        self.joint = b.names.index
        _, R = self._sample(b, [self.standing])
        x, y = R[0, self.joint("Hips"), :2, 0]
        c, s = np.array([x, y]) / np.hypot(x, y)
        Z = np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])
        P, R = self._sample(b, times)
        self.P, self.R = P @ Z.T, Z @ R
        # For the video: with the steps before and after, which the sketch leaves out
        T = self.times
        shown = np.interp(self.t, [T[0], *T[1:5], T[5]], [self.standing, self.crouch, self.left_off, self.right_down,
                                                      self.landed, self.end])
        shown = self._sample(b, shown)[0] @ Z.T
        shown[..., 2] -= np.percentile(b.pos[:, :, 2].min(1), 5)
        self.person = {n: shown[:, i] for i, n in enumerate(b.names)}

    @staticmethod
    def _sample(b, times, width=0.012):
        t = np.arange(len(b.pos)) * b.dt
        W = np.exp(-0.5 * ((np.asarray(times)[:, None] - t) / width) ** 2)
        W /= W.sum(1, keepdims=True)
        P, R = np.einsum("tn,nji->tji", W, b.pos), np.einsum("tn,njik->tjik", W, b.rot)
        U, _, V = np.linalg.svd(R)  # back to rotations
        return P, U @ V

    def _places(self, rise, g):
        """Where the feet stand before and after the flip, and the path of the centre of mass."""
        m, d, T, dt = self.m, self.d, self.times, self.m.opt.timestep
        d.qpos[:] = m.key_qpos[0]
        mujoco.mj_forward(m, d)
        self.size = {a: np.linalg.norm(d.xpos[m.body(a).id] - d.xpos[m.body(b).id]) for a, b, *_ in ARMS + LEGS}
        ankle, a = d.site_xpos[self.sites[0], 2] - self.lowest(), self.apart
        feet = [self.P[:, self.joint(f"{S}Foot")] * self.scale for _, S in SIDES]
        before, after = round(T[1] / dt), round(T[4] / dt)
        middle = ((feet[0] + feet[1])[after] / 2 - feet[0][before]) * [1, 1, 0] + [0, a, ankle]
        x, y = self.R[-1, self.joint("Hips"), :2, 0]
        way = np.arctan2(y, x)  # the person turns a little
        ahead, left = np.array([np.cos(way), np.sin(way), 0]), np.array([-np.sin(way), np.cos(way), 0])
        self.start = np.array([[0, a, ankle], [0, -a, ankle]])
        self.goal = np.array([middle + a * left, middle - a * left])
        self.late = self.t >= T[2] + self.flight / 2
        self.yaw = np.where(self.late, way, 0)

        stand, crouch, off, down, land = self.heights
        c0, c1, c2 = np.array([SOLE, 0, stand]), np.array([SOLE, 0.06, crouch]), np.array([SOLE, a + 0.1, off])
        goal = self.goal.mean(0) * [1, 1, 0] + SOLE * ahead
        c4, c5 = goal + [0, 0, land], goal + [0, 0, stand]
        c3 = goal + (c2 - c4) * [1, 1, 0] * 0.12 + [0, 0, down]  # still on the way at touchdown
        v = (c3 - c2) / self.flight * [1, 1, 0]
        up, fall, com = v + [0, 0, rise], v * 0.5 + [0, 0, rise - g * self.flight], []
        for t in self.t:
            if t < T[1]:
                com.append(c0 + (c1 - c0) * smooth((t - T[0]) / 0.5))
            elif t <= T[2] + 1e-9:
                com.append(hermite(c1, 0 * c1, c2, up, self.push, t - T[1]))
            elif t < T[3]:
                com.append(c2 + up * (t - T[2]) - [0, 0, g * (t - T[2]) ** 2 / 2])
            elif t < T[4]:
                com.append(hermite(c3, fall, c4, 0 * c4, 0.25, t - T[3]))
            else:
                com.append(c4 + (c5 - c4) * smooth((t - T[4]) / 0.6))
        self.com = np.array(com)

    def _fit(self):
        """Damped Gauss-Newton for each pose, in two passes: near the recorded pose, which
        jitters a little, and then near the smoothed poses of the first pass."""
        m, d, t, T, nv, on = self.m, self.d, self.t, self.times, self.m.nv, self.feet_on
        rest = m.key_qpos[0].copy()
        for name, angle in (("elbow", (0.9, 0.9)), ("shoulder_roll", (0.3, -0.3))):
            for s, v in zip(("left", "right"), angle):
                rest[m.joint(f"{s}_{name}_joint").qposadr[0]] = v
        # 1 where G1 just stands, 0 where it copies the person
        calm = np.where(t < T[1], 1 - smooth((t - T[0]) / 0.5), np.where(t > T[4], smooth((t - T[4]) / 0.6), 0))
        lo, hi = m.jnt_range[1:].T + np.array([[0.05], [-0.05]])
        limbs = limb_distances(m, hips=True)
        balls = [[g for g in self.balls if m.geom_bodyid[g] == m.site_bodyid[s]] for s in self.sites]
        Jp, Jr, Js, I = np.zeros((3, nv)), np.zeros((3, nv)), np.zeros((3, nv)), np.eye(nv)[6:]
        pelvis, torso, joint = m.body("pelvis").id, m.body("torso_link").id, self.joint

        def turn(R, target):
            quat = np.zeros(4)
            mujoco.mju_mat2Quat(quat, (target @ R.T).ravel())
            return quat_log(quat)

        guide = None
        for width in (0.03, 0.012):  # s, for smoothing
            qs, q = [], m.key_qpos[0].copy()
            for k in range(len(t)):
                c, s = np.cos(self.yaw[k]), np.sin(self.yaw[k])
                upright = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
                places, copy = (self.goal if self.late[k] else self.start), 1 - calm[k]
                for _ in range(100 if k == 0 else 40):
                    d.qpos[:] = q
                    mujoco.mj_kinematics(m, d)
                    mujoco.mj_comPos(m, d)
                    res, jac = [], []

                    def add(weight, e, J, res=res, jac=jac):
                        res.append(weight * np.atleast_1d(e))
                        jac.append(weight * np.atleast_2d(J))

                    for j, site in enumerate(self.sites):
                        if on[k, j]:
                            mujoco.mj_jacSite(m, d, Jp, Jr, site)
                            add(100, places[j] - d.site_xpos[site], Jp)
                            add(20, turn(d.site_xmat[site].reshape(3, 3), upright), Jr)
                    mujoco.mj_jacSubtreeCom(m, d, Jp, 0)
                    add(40, self.com[k] - d.subtree_com[1], Jp)
                    if guide is None:
                        for body, name in ((pelvis, "Hips"), (torso, "Spine1")):
                            mujoco.mj_jacBody(m, d, None, Jr, body)
                            R = d.xmat[body].reshape(3, 3)
                            add(3, copy * turn(R, self.R[k, joint(name)]) + (1 - copy) * turn(R, upright), Jr)
                        for links, weight in ((ARMS, 3), (LEGS, 4)):
                            for body, parent, name, above in links:
                                if links is LEGS and on[k, 0 if body.startswith("left") else 1]:
                                    continue
                                a, b = m.body(body).id, m.body(parent).id
                                mujoco.mj_jacBody(m, d, Jp, None, a)
                                mujoco.mj_jacBody(m, d, Js, None, b)
                                way = self.P[k, joint(name)] - self.P[k, joint(above)]
                                add(weight * copy + 1e-6, way / np.linalg.norm(way) * self.size[body]
                                    - (d.xpos[a] - d.xpos[b]), Jp - Js)
                        add(0.1 + 0.6 * calm[k], rest[7:] - q[7:], I)
                        if qs:
                            add(0.7, qs[-1][7:] - q[7:], I)
                    else:
                        mujoco.mj_jacBody(m, d, None, Jr, pelvis)
                        R = np.zeros(9)
                        mujoco.mju_quat2Mat(R, guide[k, 3:7])
                        add(5, turn(d.xmat[pelvis].reshape(3, 3), R.reshape(3, 3)), Jr)
                        add(3, guide[k, 7:] - q[7:], I)
                    for j, site in enumerate(self.sites):  # a foot in the air
                        if on[k, j]:
                            continue
                        away = np.abs(t[k] - t[on[:, j]]).min()
                        if away < 0.1:  # leaves and reaches its place without skimming the floor
                            mujoco.mj_jacSite(m, d, Jp, Jr, site)
                            spot, near = places[j] + [0, 0, 0.012 + 9 * away**2], 1 - away / 0.1
                            add(60 * near, spot - d.site_xpos[site], Jp)
                            add(10 * near, turn(d.site_xmat[site].reshape(3, 3), upright), Jr)
                        for g in balls[j]:
                            low = min(0.008 + 0.8 * (away - m.opt.timestep), 0.05) - d.geom_xpos[g, 2] + m.geom_size[g, 0]
                            if low > 0:
                                mujoco.mj_jacGeom(m, d, Jp, None, g)
                                add(100, low, Jp[2])
                    x = np.r_[q, np.zeros(nv)]
                    missing = (0.03 if guide is None else 0.025) - limbs(x)
                    if (missing > 0).any():
                        add(60, missing[missing > 0], limbs.jac(x)[missing > 0][:, :nv])
                    e, J, free = np.concatenate(res), np.concatenate(jac), np.ones(nv, bool)
                    for _ in range(5):  # joints at a limit stay there
                        step, A = np.zeros(nv), J[:, free]
                        step[free] = np.linalg.solve(A.T @ A + 1e-3 * np.eye(free.sum()), A.T @ e)
                        stuck = np.r_[np.zeros(6, bool), ((q[7:] <= lo) & (step[6:] < 0)) | ((q[7:] >= hi) & (step[6:] > 0))]
                        if not stuck.any():
                            break
                        free &= ~stuck
                    step *= min(1, 0.3 / np.abs(step).max())
                    mujoco.mj_integratePos(m, q, step, 1)
                    q[7:] = np.clip(q[7:], lo, hi)
                    if np.abs(step).max() < 1e-5:
                        break
                qs.append(q.copy())
            qs = np.array(qs)
            for a, b in pairwise(qs):  # q and -q are the same rotation
                b[3:7] *= np.sign(b[3:7] @ a[3:7]) or 1
            guide = self._smooth(qs, width)
            guide[:, 3:7] /= np.linalg.norm(guide[:, 3:7], axis=1, keepdims=True)
        return qs

    def _smooth(self, v, width, mask=1.0):
        W = np.exp(-0.5 * ((self.t[:, None] - self.t) / width) ** 2) * mask
        return W / W.sum(1, keepdims=True) @ v

    def _seat(self, qs):
        """The soles just touch the floor, or stay above it."""
        shift = []
        for q, on in zip(qs, self.on):
            self.d.qpos[:] = q
            mujoco.mj_kinematics(self.m, self.d)
            low = self.lowest()
            shift.append(-low if on else max(0.002 - low, 0))
        qs[:, 2] += self._smooth(np.array(shift), 0.02, self.on[:, None] == self.on)
        return qs


# The sketch and its upward speed at take-off [m/s]
FLIPS = {"backflip": (Sketch, backflip.RISE), "frontflip": (Front, 3.0), "sideflip": (Side, 2.4)}


def solve(name, threads=None, rise=None, verbose=False):
    """(model, result, worst limit) of a flip in ``FLIPS``. A limit is met if it is <= 0."""
    sketch, usual = FLIPS[name]
    return backflip.solve(threads, rise or usual, verbose, sketch, stiff=name != "frontflip")


def view(name, xs, person=False):
    """Camera for ``save_video``: target, distance, azimuth and elevation."""
    if name == "sideflip":
        return ((0.2, 1.05, 0.75), 4.4, 180, -8) if person else ((0.2, 0.5, 0.75), 3.4, 180, -8)
    return (xs[:, 0].mean(), 0, 0.75), 3.2, 90, -8


def person(m, rise=None):
    """A ``decorate`` function with the recorded person of the side flip next to the robot."""
    return draw_skeleton(Side(m, rise or FLIPS["sideflip"][1]).person)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("name", choices=FLIPS)
    ap.add_argument("--rise", type=float, help="upward speed at take-off in the sketch [m/s]")
    ap.add_argument("--threads", type=int)
    ap.add_argument("--save", metavar="NPZ", help="the states, torques and feedback gains of the solution")
    ap.add_argument("--video", metavar="MP4")
    args = ap.parse_args()
    start = time.perf_counter()
    m, r, worst = solve(args.name, args.threads, args.rise, verbose=True)
    print(f"solved in {time.perf_counter() - start:.0f} s: cost={r.cost:.4f} worst limit={worst:+.3f} "
          f"gap={r.max_gap:.0e} turned {turned(r.xs):.0f} deg")
    if args.save:
        np.savez_compressed(args.save, xs=r.xs, us=r.us, K=r.K)
    if args.video:
        side = args.name == "sideflip"
        save_video(m, r.xs, args.video, *view(args.name, r.xs, side), decorate=person(m, args.rise) if side else None)


if __name__ == "__main__":
    main()
