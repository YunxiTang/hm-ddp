"""Export iterates of one solve of the planar quadrotor, for the figure of how multiple shooting closes the gaps.

    cd hm_ddp && uv run python tools/blender/export_iterates.py OUTDIR

Each phase of an iterate is simulated from its own start, so the pieces are what the solver works on.
Writes OUTDIR/iterates.npz in the format of export_videos.py, with one iterate in each frame, and
OUTDIR/iterates.json with the number of the iterate and its largest gap in metres.
"""

import json
import sys
from pathlib import Path

import mujoco
import numpy as np

from export_videos import PLANAR_VIEW, capture, course
from hm_ddp import HMDDP, MujocoCPU, Options
from hm_ddp.examples.optimize import planar_quadrotor
from hm_ddp.examples.video import add_geom

PHASES, EVERY = 8, 5  # EVERY steps, a bend in the drawn lines
SHOWN = 0, 1, 2, 3, 4, 6, 9, 14, 20, 21, 22, 24, 28, 34, 42, -1
COLORS = (0.16, 0.47, 0.84, 1), (0.95, 0.42, 0.12, 1)  # blue and orange of the paper's plots


class Recorder(HMDDP):
    """Keeps every iterate: the solver expands the objective around each of them."""

    seen = ()

    def _expand(self, xs, us, pen):
        if not self.seen or not np.array_equal(self.seen[-1][0], xs):
            self.seen = [*self.seen, (xs.copy(), us.copy(), self.starts.copy())]
        return super()._expand(xs, us, pen)


def main():
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    model, p = planar_quadrotor.make_model(), planar_quadrotor.make_problem()
    dyn = MujocoCPU(model, nthread=4)
    solver = Recorder(dyn, p, Options(phases=PHASES))
    r = solver.solve(*planar_quadrotor.initial_guess(p))
    shown = [i % len(solver.seen) for i in SHOWN]
    drawn, gaps = [], []
    for i in shown:
        xs, us, starts = solver.seen[i]
        ends = np.r_[starts[1:], len(us)]
        last = dyn.step(xs[ends - 1], us[ends - 1])
        gaps.append(float(np.linalg.norm(last[:-1, :2] - xs[starts[1:], :2], axis=1).max()))
        drawn.append([np.r_[xs[a:b:EVERY], last[j : j + 1]][:, :2] for j, (a, b) in enumerate(zip(starts, ends))])
    around = course()

    def pieces(scn, frame):
        around(scn, frame)
        for j, points in enumerate(drawn[frame]):
            q = np.c_[points[:, 0], np.zeros(len(points)), points[:, 1]]
            for a, b in zip(q, q[1:]):
                add_geom(scn, mujoco.mjtGeom.mjGEOM_CYLINDER, [0.02] * 3, a, rgba=COLORS[j % 2])
                mujoco.mjv_connector(scn.geoms[scn.ngeom - 1], mujoco.mjtGeom.mjGEOM_CYLINDER, 0.02, a, b)
            for a in q:
                add_geom(scn, mujoco.mjtGeom.mjGEOM_SPHERE, [0.02] * 3, a, rgba=COLORS[j % 2])
            add_geom(scn, mujoco.mjtGeom.mjGEOM_SPHERE, [0.042] * 3, q[0], rgba=COLORS[j % 2])

    capture(model, [(i, [r.xs[-1, : model.nq]]) for i in range(len(shown))], PLANAR_VIEW, out / "iterates.npz", pieces)
    print(r.status, "in", len(solver.seen) - 1, "steps", [f"{i}: {g:.1e}" for i, g in zip(shown, gaps)])
    (out / "iterates.json").write_text(json.dumps([dict(step=i, gap=g) for i, g in zip(shown, gaps)]))


if __name__ == "__main__":
    main()
