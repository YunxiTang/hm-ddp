"""Export the hammer and the human's cup motion of the Sharpa hand for rendering in Blender.

    cd hm_ddp && uv run python tools/paper/objects_data.py DATADIR
    uv run python tools/blender/export_objects.py DATADIR OUTDIR [hammer] [cup] [teaser]

DATADIR holds hammer.npz and cup.npz. Writes one scene per picture, OUTDIR/hand_hammer_<i>.json and
OUTDIR/hand_cup_<i>.json with their meshes, in the format of export_scenes.py. The target pose of the
hammer and the recorded cup are see-through green "ghosts"; yellow dots are the human's fingertips.
"""

import json
import sys
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from export_scenes import pose
from hm_ddp.examples.contact import hammer as H
from hm_ddp.examples.contact import retarget_hand as R

GREEN, YELLOW = [0.1, 0.8, 0.2], [0.95, 0.92, 0.05, 1]

HAMMER_VIEW = (-0.03, -0.1, 0.05), 0.5, 180, -38  # lookat, distance, azimuth, elevation
CUP_VIEW = (0.12, -0.14, 0.82), 0.55, 35, -30


def quat(q):
    return Rotation.from_quat(q, scalar_first=True)


def ghost(model, name, pos, rot, alpha=0.35):
    """A see-through green copy of a mesh geom whose body is at pos, rot."""
    g = model.geom(name)
    return dict(type=int(g.type[0]), size=g.size.tolist(), pos=(pos + rot.apply(g.pos)).tolist(),
                mat=(rot * quat(g.quat)).as_matrix().ravel().tolist(), rgba=[*GREEN, alpha],
                mesh=int(g.dataid[0]), alpha=1.0, kind="ghost", static=False)


def write(out, name, model, geoms, view):
    meshes = {}
    for m in {g["mesh"] for g in geoms if g["type"] == mujoco.mjtGeom.mjGEOM_MESH}:
        v0, nv = model.mesh_vertadr[m], model.mesh_vertnum[m]
        f0, nf = model.mesh_faceadr[m], model.mesh_facenum[m]
        meshes[f"v{m}"], meshes[f"f{m}"] = model.mesh_vert[v0 : v0 + nv], model.mesh_face[f0 : f0 + nf]
    np.savez(out / f"{name}_meshes.npz", **meshes)
    lookat, distance, azimuth, elevation = view
    (out / f"{name}.json").write_text(json.dumps(dict(geoms=geoms, path=[], camera=dict(
        lookat=list(lookat), distance=distance, azimuth=azimuth, elevation=elevation))))


def teaser(data, out):
    """Two poses of each object for the teaser: the earlier one lightened, without targets."""
    r, m = np.load(data / "hammer.npz"), H.hand()
    for i, (x, alpha) in enumerate(((r["xs"][0], 0.25), (r["xs"][-1], 1.0))):
        write(out, f"teaser_hammer_{i}", m, pose(m, mujoco.MjData(m), x[: m.nq], alpha, "robot"), HAMMER_VIEW)
    r, rec = np.load(data / "cup.npz"), R.demo()
    m, at = R.scene(R.DT, rec=rec), cup_frames(rec)
    for i, (a, alpha) in enumerate(((at[1], 0.25), (at[2], 1.0))):  # lifting, pouring
        write(out, f"teaser_cup_{i}", m, pose(m, mujoco.MjData(m), r["hmddp/xs"][a, : m.nq], alpha, "robot"), CUP_VIEW)


def cup_frames(rec):
    """Steps of the recording: reaching, lifting, pouring, end."""
    up = (quat(rec.cup[:, 3:7]) * quat(rec.cup[0, 3:7]).inv()).apply([0, 0, 1])[:, 2]
    lifted = int(np.argmax(rec.cup[:, 2] > rec.cup[0, 2] + 0.03))
    return [lifted // 2, lifted, int(np.argmin(up)), len(up) - 1]


def hammer(data, out):
    r, m = np.load(data / "hammer.npz"), H.hand()
    mm, d = r["mm"], mujoco.MjData(m)
    at = [0, *(int(np.argmax(mm <= mm[0] * f)) for f in (0.67, 0.33)), len(mm) - 1]
    print("hammer at", [f"{a * r['info'][4]:.2f} s: {mm[a]:.1f} mm {r['angle'][a]:.1f} deg" for a in at])
    for i, a in enumerate(at):
        geoms = pose(m, d, r["xs"][a, : m.nq], 1.0, "robot") + [ghost(m, "hammer", r["pos"], quat(r["quat"]))]
        write(out, f"hand_hammer_{i}", m, geoms, HAMMER_VIEW)


def cup(data, out):
    r, rec = np.load(data / "cup.npz"), R.demo()
    m = R.scene(R.DT, rec=rec)
    d = mujoco.MjData(m)
    at = cup_frames(rec)
    print("cup at", [f"{a * float(r['dt']):.2f} s" for a in at])
    eye = np.eye(3).ravel().tolist()
    for i, a in enumerate(at):
        geoms = pose(m, d, r["hmddp/xs"][a, : m.nq], 1.0, "robot")
        geoms.append(ghost(m, "tool_visual", rec.cup[a, :3], quat(rec.cup[a, 3:7]), alpha=0.7))
        geoms += [dict(type=int(mujoco.mjtGeom.mjGEOM_SPHERE), size=[0.006] * 3, pos=p.tolist(), mat=eye,
                       rgba=YELLOW, mesh=-1, alpha=1.0, kind="marker", static=False) for p in rec.tips[a]]
        write(out, f"hand_cup_{i}", m, geoms, CUP_VIEW)


if __name__ == "__main__":
    data, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    for name in sys.argv[3:] or ("hammer", "cup"):
        {"hammer": hammer, "cup": cup, "teaser": teaser}[name](data, out)
