"""Export the original 36 G1 motions plus all 12 website LAFAN motions.
The six-second scene staggers active motions around the hero frame, t=1.50 s.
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

# Five staggered rows, front to back; the shorter back row is centered.
LAYOUT = [
    ["g1_lafan_jump", "g1_lambada", "g1_backflip", "g1_lafan_dance1", "g1_sideflip", "g1_boxing", "g1_frontflip", "g1_lafan_sports", "g1_lafan_fight", "g1_charleston"],
    ["g1_bird", "g1_lafan_aiming", "g1_lafan_walk", "g1_violin", "g1_fishing", "g1_twist", "g1_lafan_obstacle", "g1_lafan_multi", "g1_salsa", "g1_salsa2"],
    ["g1_taichi", "g1_archery", "g1_frisbee", "g1_lafan_run", "g1_drums", "g1_balance", "g1_flex", "g1_weights", "g1_swat", "g1_chicken"],
    ["g1_lafan_dance2", "g1_signals", "g1_traffic", "g1_lafan_stumble", "g1_chop", "g1_dig", "g1_rake", "g1_broom", "g1_mop", "g1_steps"],
    ["g1_walk", "g1_sweep", "g1_wash", "g1_stretch", "g1_squat", "g1_reach_down", "g1_lafan_push", "g1_scoop"],
]

# Slight yaw for front/back flips so their tucked somersault silhouette reads clearly from the front camera.
YAW_DEG = {
    "g1_backflip": 48.0,
    "g1_frontflip": -48.0,
}

ROW_X = [4.0, 2.0, 0.0, -2.0, -4.0]
COL_STEP_Y = 1.56
ROW_STAGGER_Y = [-0.39, 0.39, -0.39, 0.39, -0.39]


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


def sample_trajectory(name, nq, motions):
    """Load *_opt.npz and resample to N_FRAMES (DURATION s @ FPS) centered at (0, 0)."""
    file = motions / f"{name}_opt.npz"
    saved = np.load(file if file.exists() else ROOT / "results" / "hm_ilqr" / file.name)
    q = saved["xs"][:, :nq].copy()
    dt = float(saved["dt"])
    dur = (len(q) - 1) * dt

    # Center horizontal trajectory around its bounding-box midpoint
    q[:, 0] -= 0.5 * (q[:, 0].min() + q[:, 0].max())
    q[:, 1] -= 0.5 * (q[:, 1].min() + q[:, 1].max())
    if name in YAW_DEG:
        q = rotate_xy_and_quat(q, YAW_DEG[name])

    ts = np.arange(N_FRAMES) / FPS

    if name in ("g1_backflip", "g1_frontflip", "g1_sideflip", "g1_lafan_jump"):
        # Two staggered waves of aerial motions, centered around the hero frame.
        peak = HERO_TIME + {"g1_backflip": -.12, "g1_frontflip": .12}.get(name, 0.)
        t_peak = int(np.argmax(q[:, 2])) * dt
        out = np.empty((N_FRAMES, nq), dtype=np.float64)
        for i, t in enumerate(ts):
            local_t = (t % 3.0) - (peak - t_peak)
            idx = int(np.clip(round(local_t / dt), 0, len(q) - 1))
            out[i] = q[idx]
        return out

    if dur >= DURATION:
        # Choose the most active six seconds instead of a possibly quiet middle.
        count = int(round(DURATION / dt))
        energy = np.linalg.norm(np.diff(q[:, 7:], axis=0), axis=1)
        start = int(np.argmax(np.convolve(energy, np.ones(count), mode='valid')))
        q = q[start:start + count + 1]
        dur = (len(q) - 1) * dt

    # Shorter non-flip motions (3.3s .. 5.5s): play forward, smooth 0.35s blend back to start, and continue
    blend = 0.35
    period = dur + blend
    expressive = np.linalg.norm(q[:, 7:] - q[0, 7:], axis=1)
    peak = int(np.argmax(expressive)) * dt
    stagger = ((sum(name.encode()) % 11) - 5) * .07
    phase = peak - HERO_TIME + stagger
    first = q[0].copy()
    if np.dot(first[3:7], q[-1, 3:7]) < 0:
        first[3:7] *= -1
    out = np.empty((N_FRAMES, nq), dtype=np.float64)
    for i, t in enumerate(ts):
        tm = (t + phase) % period
        if tm <= dur:
            idx = int(np.clip(round(tm / dt), 0, len(q) - 1))
            out[i] = q[idx]
        else:
            alpha = 0.5 * (1.0 - np.cos(np.pi * (tm - dur) / blend))
            out[i] = (1.0 - alpha) * q[-1] + alpha * first
            # Renormalize root quaternion
            qn = np.linalg.norm(out[i, 3:7])
            if qn > 0:
                out[i, 3:7] /= qn
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--motions", type=Path, default=ROOT / 'results/hm_ilqr',
                   help="Folder containing authorized LAFAN g1_lafan_*_opt.npz inputs (not bundled)")
    args = p.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)

    # Retain the original 32 CMU clips; whirl was not in the original teaser.
    flat = [n for row in LAYOUT for n in row]
    expected = {"g1_backflip", "g1_frontflip", "g1_sideflip", "g1_steps", *(f"g1_{k}" for k in retarget.CLIPS if k != 'whirl')}
    lafan = {f'g1_lafan_{k}' for k in ('jump', 'dance1', 'dance2', 'aiming', 'sports', 'fight', 'multi', 'walk', 'push', 'stumble', 'obstacle', 'run')}
    expected |= lafan
    assert len(flat) == len(set(flat)) == 48 and set(flat) == expected, f"Mismatch: missing={expected - set(flat)}, extra={set(flat) - expected}"
    missing = [f"{name}_opt.npz" for name in flat
               if not any((folder / f"{name}_opt.npz").exists()
                          for folder in (args.motions, ROOT / 'results/hm_ilqr'))]
    if missing:
        p.error("Missing motion inputs: " + ", ".join(missing)
                + ". Supply --motions with your authorized trajectory folder; see THIRD_PARTY_NOTICES.md.")

    model = humanoid.g1()
    n_robots = len(flat)

    # Precompute placed trajectories: shape (n_robots, N_FRAMES, nq)
    trajs = []
    for r, row in enumerate(LAYOUT):
        x0 = ROW_X[r]
        stagger = ROW_STAGGER_Y[r]
        for c, name in enumerate(row):
            # Left-to-right in camera (+X looking toward -X) is +Y to -Y
            y0 = ((len(row) - 1) / 2 - c) * COL_STEP_Y + stagger
            q = sample_trajectory(name, model.nq, args.motions)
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
    camera = [0.0, 0.0, 0.62, 23.5, 180.0, -27.0, 21.5]
    np.savez_compressed(
        args.out,
        pos=np.array(pos, np.float32),
        mat=np.array(mat, np.float32).reshape(N_FRAMES, -1, 9),
        size=np.array(size, np.float32),
        looks=np.array(looks),
        fps=FPS,
        floor=0.0 if floor is None else floor,
        camera=camera,
        names=flat,
        **meshes,
    )
    print(f"Exported {args.out}: {N_FRAMES} frames, {len(looks)} geoms, {len(meshes)//2} unique meshes", flush=True)


if __name__ == "__main__":
    main()
