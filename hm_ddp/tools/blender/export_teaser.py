"""Export all 36 solved Unitree G1 motions into one wide crowd scene for Blender.

    cd hm_ddp && env -u PYTHONPATH uv run python tools/blender/export_teaser.py OUT.npz

Produces a 6-second (180 frames @ 30 fps) scene with all 36 G1 robots arranged in a
staggered 9x4 formation. The three flips peak simultaneously at frame 45 (t = 1.50 s),
which serves as the hero still frame.
"""

import argparse
import functools
from pathlib import Path

import mujoco
import numpy as np

from export_scenes import geom_color
from hm_ddp.examples.optimize import humanoid, retarget

ROOT = Path(__file__).parents[2]
FPS = 30
DURATION = 6.0
N_FRAMES = int(round(DURATION * FPS))
HERO_TIME = 1.50
MESH = int(mujoco.mjtGeom.mjGEOM_MESH)

# 4 rows (front -> back) x 9 columns (left -> right from camera view, i.e. +Y -> -Y).
# Front row features the 3 flips framed by expressive dance & martial motions.
LAYOUT = [
    # Row 0 (front)
    ["g1_lambada", "g1_boxing", "g1_backflip", "g1_salsa", "g1_sideflip", "g1_charleston", "g1_frontflip", "g1_chicken", "g1_salsa2"],
    # Row 1
    ["g1_taichi", "g1_archery", "g1_frisbee", "g1_violin", "g1_drums", "g1_balance", "g1_flex", "g1_weights", "g1_swat"],
    # Row 2
    ["g1_bird", "g1_signals", "g1_traffic", "g1_fishing", "g1_chop", "g1_dig", "g1_rake", "g1_broom", "g1_mop"],
    # Row 3 (back)
    ["g1_walk", "g1_steps", "g1_sweep", "g1_wash", "g1_stretch", "g1_squat", "g1_reach_down", "g1_twist", "g1_scoop"],
]

# Slight yaw for front/back flips so their tucked somersault silhouette reads clearly from the front camera.
YAW_DEG = {
    "g1_backflip": 48.0,
    "g1_frontflip": -48.0,
}

ROW_X = [3.15, 1.05, -1.05, -3.15]
COL_STEP_Y = 1.56
ROW_STAGGER_Y = [-0.39, 0.39, -0.39, 0.39]


def quat_mul(q1, q2):
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return np.array([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ])


def rotate_xy_and_quat(q, yaw_deg):
    """Rotate a free-joint trajectory around its own (x, y) center by yaw_deg."""
    if yaw_deg == 0.0:
        return q
    q = q.copy()
    rad = np.deg2rad(yaw_deg)
    c, s = np.cos(rad), np.sin(rad)
    qz = np.array([np.cos(rad / 2), 0.0, 0.0, np.sin(rad / 2)])
    x, y = q[:, 0].copy(), q[:, 1].copy()
    q[:, 0] = c * x - s * y
    q[:, 1] = s * x + c * y
    for i in range(len(q)):
        q[i, 3:7] = quat_mul(qz, q[i, 3:7])
    return q


def sample_trajectory(name, nq):
    """Load *_opt.npz and resample to N_FRAMES (DURATION s @ FPS) centered at (0, 0)."""
    saved = np.load(ROOT / "results" / "hm_ilqr" / f"{name}_opt.npz")
    q = saved["xs"][:, :nq].copy()
    dt = float(saved["dt"])
    dur = (len(q) - 1) * dt

    # Center horizontal trajectory around its bounding-box midpoint
    q[:, 0] -= 0.5 * (q[:, 0].min() + q[:, 0].max())
    q[:, 1] -= 0.5 * (q[:, 1].min() + q[:, 1].max())
    if name in YAW_DEG:
        q = rotate_xy_and_quat(q, YAW_DEG[name])

    ts = np.arange(N_FRAMES) / FPS

    if name in ("g1_backflip", "g1_frontflip", "g1_sideflip"):
        # Play twice in 6s so both halves have a flip, with peak aligned to HERO_TIME (1.50s) and 4.50s
        t_peak = int(np.argmax(q[:, 2])) * dt
        out = np.empty((N_FRAMES, nq), dtype=np.float64)
        for i, t in enumerate(ts):
            local_t = (t % 3.0) - (HERO_TIME - t_peak)
            idx = int(np.clip(round(local_t / dt), 0, len(q) - 1))
            out[i] = q[idx]
        return out

    if dur >= DURATION:
        # Take the middle DURATION seconds where the motion is active
        t0 = 0.5 * (dur - DURATION)
        idx = np.clip(np.rint((t0 + ts) / dt).astype(int), 0, len(q) - 1)
        return q[idx]

    if dur >= DURATION - 0.5:
        # Nearly 6s (e.g., walk 5.70s): pad gently at start/end
        pad = 0.5 * (DURATION - dur)
        idx = np.clip(np.rint((ts - pad) / dt).astype(int), 0, len(q) - 1)
        return q[idx]

    # Shorter non-flip motions (3.3s .. 5.5s): play forward, smooth 0.35s blend back to start, and continue
    blend = 0.35
    period = dur + blend
    out = np.empty((N_FRAMES, nq), dtype=np.float64)
    for i, t in enumerate(ts):
        tm = t % period
        if tm <= dur:
            idx = int(np.clip(round(tm / dt), 0, len(q) - 1))
            out[i] = q[idx]
        else:
            alpha = 0.5 * (1.0 - np.cos(np.pi * (tm - dur) / blend))
            out[i] = (1.0 - alpha) * q[-1] + alpha * q[0]
            # Renormalize root quaternion
            qn = np.linalg.norm(out[i, 3:7])
            if qn > 0:
                out[i, 3:7] /= qn
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)

    # Sanity-check we have all 36 unique G1 tasks
    flat = [n for row in LAYOUT for n in row]
    expected = {"g1_backflip", "g1_frontflip", "g1_sideflip", "g1_steps", *(f"g1_{k}" for k in retarget.CLIPS)}
    assert len(flat) == 36 and set(flat) == expected, f"Mismatch: missing={expected - set(flat)}, extra={set(flat) - expected}"

    model = humanoid.g1()
    n_robots = len(flat)

    # Precompute placed trajectories: shape (n_robots, N_FRAMES, nq)
    trajs = []
    for r, row in enumerate(LAYOUT):
        x0 = ROW_X[r]
        stagger = ROW_STAGGER_Y[r]
        for c, name in enumerate(row):
            # Left-to-right in camera (+X looking toward -X) is +Y to -Y
            y0 = (4 - c) * COL_STEP_Y + stagger
            q = sample_trajectory(name, model.nq)
            q[:, 0] += x0
            q[:, 1] += y0
            trajs.append(q)

    datas = [mujoco.MjData(model) for _ in range(n_robots)]
    scn = mujoco.MjvScene(model, 5000)
    option, perturb, cam = mujoco.MjvOption(), mujoco.MjvPerturb(), mujoco.MjvCamera()
    dynamic = mujoco.mjtCatBit.mjCAT_DYNAMIC
    color = functools.cache(lambda g: geom_color(model, g))

    pos, mat, size, looks, floor = [], [], [], None, None
    for f in range(N_FRAMES):
        for d, tr in zip(datas, trajs):
            d.qpos[:] = tr[f]
            mujoco.mj_forward(model, d)
        mujoco.mjv_updateScene(model, datas[0], option, perturb, cam, mujoco.mjtCatBit.mjCAT_ALL, scn)
        for d in datas[1:]:
            mujoco.mjv_addGeoms(model, d, option, perturb, dynamic, scn)

        P, M, S, L = [], [], [], []
        for g in scn.geoms[: scn.ngeom]:
            if g.type == mujoco.mjtGeom.mjGEOM_PLANE:
                floor = float(g.pos[2])
                continue
            if g.type >= 100 or g.rgba[3] == 0:
                continue
            own = g.objtype == mujoco.mjtObj.mjOBJ_GEOM and 0 <= g.objid < model.ngeom
            rgba = color(g.objid) if own else g.rgba.tolist()
            mesh = g.dataid // 2 if g.type == MESH else -1
            P.append(g.pos.copy())
            M.append(g.mat.copy())
            S.append(g.size.copy())
            L.append((int(g.type), mesh, -1, *map(float, rgba)))

        if looks is None:
            looks = L
        pos.append(P)
        mat.append(M)
        size.append(S)

    meshes = {}
    for mesh, j in {(a[1], a[2]) for a in looks if a[1] >= 0}:
        v0, nv, f0, nf = (
            int(a[mesh])
            for a in (model.mesh_vertadr, model.mesh_vertnum, model.mesh_faceadr, model.mesh_facenum)
        )
        meshes[f"v{mesh}_{j}"] = model.mesh_vert[v0 : v0 + nv]
        meshes[f"f{mesh}_{j}"] = model.mesh_face[f0 : f0 + nf]

    # Camera: lookat, distance, azimuth, elevation, fovy
    camera = [0.0, 0.0, 0.52, 17.8, 180.0, -24.5, 21.5]
    np.savez_compressed(
        args.out,
        pos=np.array(pos, np.float32),
        mat=np.array(mat, np.float32).reshape(N_FRAMES, -1, 9),
        size=np.array(size, np.float32),
        looks=np.array(looks),
        fps=FPS,
        floor=0.0 if floor is None else floor,
        camera=camera,
        **meshes,
    )
    print(f"Exported {args.out}: {N_FRAMES} frames, {len(looks)} geoms, {len(meshes)//2} unique meshes", flush=True)


if __name__ == "__main__":
    main()
