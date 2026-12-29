"""Run the hammer and the human's cup motion with the Sharpa hand for the paper's figures.

    cd hm_ddp && uv run python tools/paper/objects_data.py OUTDIR [hammer] [cup]

hammer.npz: the grip moved 60 mm towards the head (new seeds after failures), with its errors.
cup.npz: the sketch fitted to the recording, and the simulated motion under the feedback
tracker, once with the search alone and once with HM-iLQR improving its plans (seed 0).
"""

import sys
from pathlib import Path

import numpy as np

from hm_ddp.examples.contact import hammer as H
from hm_ddp.examples.contact import retarget_hand as R
from hm_ddp.examples.contact.inhand import DT, solve


def hammer(out):
    r, seed = solve(0.06, 6, 0, attempt=H.shift)
    angle, mm = r.errors
    print(f"hammer: seed {seed}, {'reached' if r.success else 'NOT reached'}, {mm[-1]:.1f} mm {angle[-1]:.1f} deg")
    np.savez_compressed(out / "hammer.npz", xs=r.xs, angle=angle, mm=mm, pos=r.goal.pos,
                        quat=r.goal.rot.as_quat(scalar_first=True),
                        info=np.array([seed, -1 if r.start is None else r.start, r.success, r.seconds, DT]))


def cup(out):
    sketch = R.guess()
    data = {}
    for name, polish in (("search", 0), ("hmddp", 4)):
        xs = R.track(sketch, R.scene(), polish=polish)[0]
        print(f"cup, {name}: {R.describe(sketch, xs)}", flush=True)
        data[f"{name}/xs"], data[f"{name}/mm"] = xs, 1000 * R.surface_error(sketch, xs)
        data[f"{name}/angle"] = R.errors(sketch, xs)[1]
    np.savez_compressed(out / "cup.npz", dt=R.DT, **data)


if __name__ == "__main__":
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    for name in sys.argv[2:] or ("hammer", "cup"):
        {"hammer": hammer, "cup": cup}[name](out)
