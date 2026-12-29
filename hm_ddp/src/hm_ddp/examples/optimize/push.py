"""A ball has to push a box 20 cm, and starts 3 cm away from it.

    uv run python -m hm_ddp.examples.optimize.push           # exact Jacobians: nothing moves
    uv run python -m hm_ddp.examples.optimize.push --smooth  # the ball pushes the box to the goal

Before they touch, the force on the ball has no effect on the box, so the exact Jacobians give the
solver no reason to move. Jacobians that are averaged over random changes of the state
(``hm_ddp.smoothing``) see the contact that is 3 cm away.
"""

import argparse

import mujoco
import numpy as np

from hm_ddp import HMDDP, MujocoCPU, Options, Problem, Smoothed
from hm_ddp.examples.optimize.systems import bounds
from hm_ddp.smoothing import METHODS

GAP, GOAL, FORCE = 0.03, 0.2, 5.0  # m, m, N
SIGMA = (0.05, 0.1, 0.5)  # of positions (m), velocities (m/s) and the force (N)
XML = f"""<mujoco><option timestep="0.01"/><worldbody>
  <light pos="0.2 -0.5 1" dir="0 0.4 -1"/><geom type="plane" size="1 1 0.1" rgba=".9 .9 .9 1"/>
  <body pos="0 0 0.05"><joint name="ball" type="slide" axis="1 0 0" damping="1"/>
    <geom type="sphere" size="0.05" mass="0.5" rgba=".2 .4 .9 1" contype="2" conaffinity="2"/></body>
  <body pos="{0.1 + GAP} 0 0.05"><joint name="box" type="slide" axis="1 0 0" damping="5"/>
    <geom type="box" size="0.05 0.05 0.05" mass="0.5" rgba=".9 .5 .1 1" contype="2" conaffinity="2"/></body>
</worldbody><actuator><motor joint="ball"/></actuator></mujoco>"""


def push(N=100):
    """Model, problem and the guess in which nothing moves. The state is the two positions and speeds."""
    model = mujoco.MjModel.from_xml_string(XML)
    path, jac = bounds([FORCE], 4)
    p = Problem(np.zeros(4), np.array([0, GOAL, 0, 0.0]), N, Q=np.diag([0, 10, 0, 0.0]), R=0.01 * np.eye(1),
                Qf=np.diag([0, 1000, 0.1, 1.0]), path=path, path_jac=jac)
    return model, p, np.zeros((N + 1, 4)), np.zeros((N, 1))


def solve(smooth, method="difference", threads=None):
    """The result with exact or smoothed Jacobians. The latter is then solved again with exact ones."""
    model, p, xs, us = push()
    dyn, options = MujocoCPU(model, nthread=threads), Options(phases=1, restarts=0)
    if not smooth:
        return model, HMDDP(dyn, p, options).solve(xs, us)
    r = HMDDP(Smoothed(dyn, SIGMA, method, decay=0.9), p, options).solve(xs, us)
    return model, HMDDP(dyn, p, options).solve(r.xs, r.us)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--smooth", action="store_true", help="average the Jacobians over random changes")
    ap.add_argument("--method", choices=METHODS, default="difference", help="see hm_ddp.smoothing.Smoothed")
    ap.add_argument("--video", metavar="MP4")
    args = ap.parse_args()
    model, r = solve(args.smooth, args.method)
    print(f"{r.status}: cost={r.cost:.4f}, the box ends at {100 * r.xs[-1, 1]:.1f} of {100 * GOAL:.0f} cm")
    if args.video:
        from hm_ddp.examples.video import save_video
        save_video(model, r.xs, args.video, (0.2, 0, 0.05), 0.9, 90, -20)


if __name__ == "__main__":
    main()
