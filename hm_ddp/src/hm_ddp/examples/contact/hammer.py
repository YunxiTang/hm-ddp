"""A Sharpa Wave hand holds a hammer by the end of its handle and moves its grip towards the head.

    uv run python -m hm_ddp.examples.contact.hammer --video hammer.mp4

The hand itself stays where it is, so the fingers have to pass the handle through the fist
without dropping the hammer. Only the target pose of the hammer is given. The methods are those of
``inhand.py``: a search over random finger motions until the hammer is near the target, then
HM-iLQR for the exact pose.

The hammer is object 139 of the TACO dataset (``assets/taco``), the tool of one of the tasks of
DexRetargetBench, with the nominal mass of that benchmark.
"""

import argparse
import functools
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from hm_ddp.examples.contact.inhand import DT, FINE, JOINTS, Goal, Hand, Settings, finish, move, palm_up, solve
from hm_ddp.examples.video import add_geom, save_video

MESH = Path(__file__).parents[1] / "assets" / "taco" / "139_cm.obj"  # x from the end of the handle to the head
MASS, CENTER = 0.4, (0.0275754, -5.7e-05, -0.001085)  # kg and m, of DexRetargetBench
INERTIA = (2.645e-4, 4.9462e-3, 5.1474e-3, -5.435e-5, -2.37e-6, 3.5e-7)  # xx, yy, zz, xy, xz, yz, kg m^2
CUTS = (-0.17, -0.13, -0.07, -0.01, 0.05, 0.095, 0.17)  # m; the hammer collides as the convex hull of each piece
HOLD = 0.05  # m from the end of the handle to the middle of the palm at the start
PALM = (0.09, 0, 0.04)  # where the handle crosses the palm: m along the fingers, to the left and above the wrist
FINGER = [0.9, 0, 1.6, 0.8]
GRASP = np.array([1.7, -0.3, 1.0, -0.2, 1.0, *FINGER, *FINGER, *FINGER, 0, *FINGER])  # joint targets
# The pose of the hammer weighs 10 times as much as that of the cube, and the search goes on until 6 mm
# from the target: the placement keeps the grip, and so cannot move the handle far through the fist
SETTINGS = Settings(reach=0.03, handover=(10.0, 0.006), weights=(50.0, 2e4, 0.05, 5e-4, 0.01))


@functools.cache
def vertices():
    """Vertices (n, 3) of the hammer in m."""
    with open(MESH) as f:
        return 0.01 * np.array([line.split()[1:4] for line in f if line.startswith("v ")], float)


def hand(timestep=DT, friction=1.0, mass=1.0):
    """The hand with its palm up and the hammer across it, the head on the side of the thumb.

    ``friction`` and ``mass`` scale the friction of all contacts and the mass of the hammer.
    """
    spec, lean, _ = palm_up(timestep)
    v = vertices()
    rot = lean * Rotation.from_euler("xz", [90, -90], degrees=True)  # the handle along -y, the head upright
    pos = spec.body("right_hand_C_MC").pos + lean.apply(PALM) - rot.apply([v[:, 0].min() + HOLD, 0, 0])
    hammer = spec.worldbody.add_body(name="hammer", pos=pos, quat=rot.as_quat(scalar_first=True))
    hammer.add_freejoint(name="hammer")
    hammer.mass, hammer.ipos, hammer.fullinertia = MASS * mass, CENTER, np.array(INERTIA) * mass
    hammer.explicitinertial = True
    mesh = mujoco.mjtGeom.mjGEOM_MESH
    spec.add_mesh(name="hammer", file=str(MESH), scale=[0.01] * 3)
    hammer.add_geom(name="hammer", type=mesh, meshname="hammer", mass=0, contype=0, conaffinity=0,
                    rgba=[.39, .42, .45, 1])
    for i, (start, end) in enumerate(zip(CUTS[:-1], CUTS[1:])):
        piece = v[(v[:, 0] >= start - 0.004) & (v[:, 0] <= end + 0.004)]
        spec.add_mesh(name=f"piece{i}", uservert=piece.ravel())
        hammer.add_geom(name=f"piece{i}", type=mesh, meshname=f"piece{i}", mass=0, group=3)
    return finish(spec, friction)


def grasp(model, close=0.6, settle=1.0):
    """The state after closing the fingers around the hammer, which is held in place, and letting it go."""
    d = mujoco.MjData(model)
    q = np.clip(GRASP, *model.actuator_ctrlrange.T)
    held = d.qpos[JOINTS:].copy()
    d.qpos[:3] = q[0], q[1], -0.5  # the thumb starts stretched, between the handle and the wrist
    steps = round(close / model.opt.timestep)
    for i in range(steps):
        late = np.clip(2 * i / steps - 0.8, 0, 1)  # the thumb closes after the fingers
        d.ctrl[:] = q * min(1, 2 * i / steps)
        d.ctrl[:2], d.ctrl[2:5] = q[:2], [-0.5 + (q[2] + 0.5) * late, q[3] * late, q[4] * late]
        mujoco.mj_step(model, d)
        d.qpos[JOINTS:], d.qvel[JOINTS:] = held, 0
    d.ctrl[:] = q
    mujoco.mj_step(model, d, round(settle / model.opt.timestep))
    return np.r_[d.qpos, d.qvel]


def shift(distance=0.06, seed=0, robot=None, settings=None, seconds=12.0, placement=2.0, threads=None):
    """Move the grip by ``distance`` m towards the head, then place the hammer for ``placement`` s.

    ``robot`` is the simulated hand, by default the same model at the fine step.
    """
    robot = robot or hand(DT / FINE)
    x = grasp(robot)
    now = Rotation.from_quat(x[25:29], scalar_first=True)
    goal = Goal(x[22:25] - distance * now.apply([1, 0, 0]), now)  # the handle moves out of the fist
    return move(Hand(goal, settings or SETTINGS, seed, threads, hand, GRASP), robot, x, seconds, placement)


def save(runs, filename):
    """A video of the runs one after another, with the hammer in the target pose in translucent green."""
    model, pause = hand(), 50
    xs = np.concatenate([np.r_[np.tile(r.xs[0], (pause, 1)), r.xs, np.tile(r.xs[-1], (pause, 1))] for r in runs])
    which = np.repeat(np.arange(len(runs)), [len(r.xs) + 2 * pause for r in runs])
    shape = model.geom("hammer")
    offset = Rotation.from_quat(shape.quat, scalar_first=True)  # of the mesh as MuJoCo stores it

    def target(scene, t):
        goal = runs[which[t]].goal
        add_geom(scene, shape.type[0], shape.size, goal.pos + goal.rot.apply(shape.pos),
                 (goal.rot * offset).as_matrix(), (0.1, 0.8, 0.2, 0.35))
        scene.geoms[scene.ngeom - 1].dataid = 2 * shape.dataid[0]

    save_video(model, xs, filename, (-0.03, -0.1, 0.05), 0.5, 180, -38, decorate=target, hold=0)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--distance", type=float, default=0.06, help="m by which the grip moves towards the head")
    ap.add_argument("--seed", type=int, default=0, help="of the first try")
    ap.add_argument("--tries", type=int, default=6, help="with a new seed each")
    ap.add_argument("--threads", type=int)
    ap.add_argument("--video", metavar="MP4", help="save a video of the last try")
    args = ap.parse_args()
    r, _ = solve(args.distance, args.tries, args.seed, attempt=shift, threads=args.threads)
    if args.video:
        save([r], args.video)


if __name__ == "__main__":
    main()
