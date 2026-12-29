"""Export the saved runs of `examples/both.py` frame by frame, for rendering videos in Blender.

    cd hm_ddp && uv run python tools/blender/export_videos.py OUTDIR [NAME ...]

NAME is a file in the folders of results/ without its ending, such as g1_squat_mpc, or hero_<flip>: a row of G1s that
play one solved flip, each a little ahead of the one on its left, so that every frame shows the whole
motion, from light (early) to full colour (late).
Nothing is solved again. Writes OUTDIR/<name>.npz with the drawn geoms of each frame, their meshes and
the camera. Render it with render_video.py.
"""

import argparse
import functools
import re
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from export_scenes import geom_color, x2_parts
from hm_ddp.examples.contact import hammer, hand_tasks, inhand, push_t, retarget_hand
from hm_ddp.examples.optimize import backflip, flips, humanoid, planar_quadrotor, push, retarget, systems
from hm_ddp.examples.video import add_geom

ROOT = Path(__file__).parents[2]
FPS = 30
MESH = int(mujoco.mjtGeom.mjGEOM_MESH)
PAUSE = 0.4  # s that Push-T and the short hand motions rest at both ends
COUNT, LAG = 7, 0.14  # hero: robots, and seconds between two of them
# Azimuth and distance of the camera, metres between two robots
HERO = {"frontflip": (90, 9.8, 1.17), "backflip": (90, 9.8, 1.17), "sideflip": (180, 11.2, 1.35)}


def middle(xs):
    """Centre of the path on the floor, or 0 where the robot stays in place, and its length."""
    (x0, y0), (x1, y1) = xs[:, :2].min(0), xs[:, :2].max(0)
    ahead, side = (v if abs(v) > 0.3 else 0 for v in ((x0 + x1) / 2, (y0 + y1) / 2))
    return ahead, side, x1 - x0


PLANAR_VIEW = (3, 0, 1.55), 4.4, 88, -3


def course(path=()):
    """The obstacles of the planar quadrotor as discs just behind its path, its start and goal, and dots along its path."""
    p, side = planar_quadrotor.make_problem(), np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]])

    def decorate(scn, _):
        for x, z, r in planar_quadrotor.OBSTACLES:
            add_geom(scn, mujoco.mjtGeom.mjGEOM_CYLINDER, [r, 0.05, 0], [x, 0.1, z], side)
        for x, rgba in ((p.x0, (0.2, 0.2, 0.2, 1)), (p.xf, (0.1, 0.7, 0.2, 1))):
            add_geom(scn, mujoco.mjtGeom.mjGEOM_SPHERE, [0.05] * 3, [x[0], 0, x[1]], rgba=rgba)
        for x in path:
            add_geom(scn, mujoco.mjtGeom.mjGEOM_SPHERE, [0.012] * 3, [x[0], 0, x[1]], rgba=(0.85, 0.2, 0.15, 1))

    return decorate


def scene(name, kind, xs):
    """(model, camera, decorate) of a run, as in the videos of `both.py` and of the hand examples."""
    if name == "planar_quadrotor":
        return planar_quadrotor.make_model(), PLANAR_VIEW, course(xs[::8])
    if name in systems.SYSTEMS:
        return systems.SYSTEMS[name]()[0], systems.VIEWS[name], None
    if name == "quadruped_walk":
        return systems.anymal(), ((0.5, 0, 0.3), 2.6, 110, -12), None
    if name == "push":
        return push.push()[0], ((0.2, 0, 0.05), 0.62, 90, -20), None
    if name == "g1_steps":
        far = xs[-1, 0]
        return humanoid.g1(), ((0.6 * far, 0, 0.65), 2 + 0.55 * far, 125, -10), None
    if name.removeprefix("g1_") in flips.FLIPS:
        flip = name.removeprefix("g1_")
        m, person = backflip.planning_model(), flip == "sideflip" and kind == "opt"
        return m, flips.view(flip, xs, person), flips.person(m) if person else None
    if name.startswith("g1_"):
        m, (ahead, side, far) = humanoid.g1(), middle(xs)
        if kind == "mpc":
            return m, ((ahead, side, 0.62), 2.6 + far / 2, 180, -8), None
        person = retarget.draw_skeleton(retarget.recording(name.removeprefix("g1_"), m.opt.timestep)[0])
        return m, ((ahead, side + 0.55, 0.62), 3.0 + far / 2, 180, -8), person
    if name == "push_t":
        turn = Rotation.from_euler("z", push_t.GOAL[2])

        def mark(scn, _):  # the target on the table
            for (a, b), y in ((push_t.BAR, push_t.BAR_Y), (push_t.STEM, push_t.STEM_Y)):
                add_geom(scn, mujoco.mjtGeom.mjGEOM_BOX, [a, b, 0.0005], [*push_t.GOAL[:2], 0.001] + turn.apply([0, y, 0]),
                         turn.as_matrix(), (0.2, 0.75, 0.35, 1))

        return push_t.make_model(), ((0, 0.05, 0), 0.68, 90, -60), mark
    if (hand := name.removeprefix("sharpa_")) in hand_tasks.TASKS and hand not in ("cube", "hammer"):  # these are below
        task = hand_tasks.TASKS[hand]()
        m = task.model()
        task.begin(xs[0])
        bodies = m.jnt_bodyid[m.jnt_type == mujoco.mjtJoint.mjJNT_FREE]

        def goal(scn, _):
            for body, (at, rot) in zip(bodies, task.targets()):
                for g in np.flatnonzero((m.geom_bodyid == body) & (m.geom_contype > 0)):
                    turn = rot * Rotation.from_quat(m.geom_quat[g], scalar_first=True)
                    add_geom(scn, m.geom_type[g], 1.03 * m.geom_size[g], at + rot.apply(m.geom_pos[g]), turn.as_matrix(),
                             (0.1, 0.8, 0.2, 0.25))

        return m, ((-0.02, 0, 0.055), 0.31, 15, -52), goal
    if name == "sharpa_cube":
        m = inhand.hand(stickers=True)
        rot = Rotation.from_rotvec(inhand.TARGETS["left"], degrees=True) * Rotation.from_quat(xs[0, 25:29], scalar_first=True)

        def small(scn, _):  # a small cube in the target pose beside the hand
            for g in np.flatnonzero(m.geom_bodyid == m.body("cube").id):
                add_geom(scn, m.geom_type[g], 0.7 * m.geom_size[g], [0, 0.12, 0.07] + rot.apply(0.7 * m.geom_pos[g]),
                         rot.as_matrix(), m.geom_rgba[g])

        return m, ((-0.005, 0.035, 0.05), 0.33, 15, -52), small
    if name == "sharpa_hammer":
        m, now = hammer.hand(), Rotation.from_quat(xs[0, 25:29], scalar_first=True)
        g, at = m.geom("hammer"), xs[0, 22:25] - 0.06 * now.apply([1, 0, 0])

        def target(scn, _):
            add_geom(scn, g.type[0], g.size, at + now.apply(g.pos),
                     (now * Rotation.from_quat(g.quat, scalar_first=True)).as_matrix(), (0.1, 0.8, 0.2, 0.35))
            scn.geoms[scn.ngeom - 1].dataid = 2 * g.dataid[0]

        return m, ((-0.03, -0.1, 0.05), 0.5, 180, -38), target
    if name == "sharpa_pour":
        rec = retarget_hand.demo()
        m = retarget_hand.scene(retarget_hand.DT, rec=rec)
        shape = m.geom("tool_visual").id

        def human(scn, i):
            i = min(i, len(rec.t) - 1)
            for p in rec.tips[i]:
                add_geom(scn, mujoco.mjtGeom.mjGEOM_SPHERE, [0.006] * 3, p, rgba=(1, 0.75, 0.1, 1))
            turn = Rotation.from_quat(rec.cup[i, 3:7], scalar_first=True)
            offset = Rotation.from_quat(m.geom_quat[shape], scalar_first=True)
            add_geom(scn, m.geom_type[shape], m.geom_size[shape], rec.cup[i, :3] + turn.apply(m.geom_pos[shape]),
                     (turn * offset).as_matrix(), (0.1, 0.8, 0.2, 0.35))
            scn.geoms[scn.ngeom - 1].dataid = 2 * m.geom_dataid[shape]

        return m, ((0.12, -0.14, 0.82), 0.55, 35, -30), human
    raise SystemExit(f"unknown run: {name}_{kind}")


def capture(model, frames, camera, out, decorate=None, fovy=45.0, colour=(1.0,)):
    """``frames`` lists (step, [qpos, ...]); every qpos adds one more robot to the frame.
    ``colour`` is how much of its colour each robot keeps, like the earlier poses in render_scene.py."""
    n = max(len(q) for _, q in frames)
    data, scn = [mujoco.MjData(model) for _ in range(n)], mujoco.MjvScene(model, 10000)
    option, perturb, cam = mujoco.MjvOption(), mujoco.MjvPerturb(), mujoco.MjvCamera()
    dynamic, parts = mujoco.mjtCatBit.mjCAT_DYNAMIC, x2_parts(model) if b"X2" in model.names else {}
    pos, mat, size, looks, floor = [], [], [], None, None
    color = functools.cache(lambda g: geom_color(model, g))  # averages textures
    for step, qs in frames:
        for d, q in zip(data, qs):
            d.qpos[:] = q
            mujoco.mj_forward(model, d)
        mujoco.mjv_updateScene(model, data[0], option, perturb, cam, mujoco.mjtCatBit.mjCAT_ALL, scn)
        ends = [scn.ngeom]
        for d in data[1:]:
            mujoco.mjv_addGeoms(model, d, option, perturb, dynamic, scn)
            ends.append(scn.ngeom)
        if decorate:
            decorate(scn, step)
        P, M, S, L = [], [], [], []
        for i, g in enumerate(scn.geoms[: scn.ngeom]):
            if g.type == mujoco.mjtGeom.mjGEOM_PLANE:
                floor = float(g.pos[2])
                continue
            if g.type >= 100 or g.rgba[3] == 0:  # sites' frames, labels
                continue
            own = i < ends[-1] and g.objtype == mujoco.mjtObj.mjOBJ_GEOM and 0 <= g.objid < model.ngeom
            rgba = color(g.objid) if own else g.rgba.tolist()
            keep = next((c for c, end in zip(colour, ends) if i < end), 1.0)
            rgba = [keep * c + (1 - keep) * 0.85 for c in rgba[:3]] + [rgba[3]]
            mesh = g.dataid // 2 if g.type == MESH else -1
            for j, look in enumerate(r for _, r in parts[mesh]) if mesh in parts else [(-1, rgba)]:
                P.append(g.pos.copy())
                M.append(g.mat.copy())
                S.append(g.size.copy())
                L.append((int(g.type), mesh, j, *map(float, look)))
        if looks is None:
            looks = L
        elif [a[:3] for a in L] != [a[:3] for a in looks]:
            raise RuntimeError("the drawn geoms change during the run")
        pos.append(P)
        mat.append(M)
        size.append(S)
    meshes = {}
    for mesh, j in {(a[1], a[2]) for a in looks if a[1] >= 0}:
        v0, nv, f0, nf = (int(a[mesh]) for a in (model.mesh_vertadr, model.mesh_vertnum, model.mesh_faceadr, model.mesh_facenum))
        meshes[f"v{mesh}_{j}"] = model.mesh_vert[v0 : v0 + nv]
        meshes[f"f{mesh}_{j}"] = model.mesh_face[f0 : f0 + nf][slice(None) if j < 0 else parts[mesh][j][0]]
    lookat, distance, azimuth, elevation = camera
    np.savez_compressed(out, pos=np.array(pos, np.float32), mat=np.array(mat, np.float32).reshape(len(pos), -1, 9),
                        size=np.array(size, np.float32), looks=np.array(looks), fps=FPS,
                        floor=np.nan if floor is None else floor,
                        camera=[*lookat, distance, azimuth, elevation, fovy], **meshes)
    print(f"{out.stem}: {len(pos)} frames, {len(looks)} geoms", flush=True)


def load(name):
    """The saved run ``name``, from the folder of its method."""
    return np.load(next((ROOT / "results").glob(f"*/{name}.npz")))


def run(name, out):
    task, kind = name.rsplit("_", 1)
    saved = load(name)
    xs, dt = saved["xs"], float(saved["dt"])
    model, camera, decorate = scene(task, kind, xs)
    steps = np.rint(np.arange(0, (len(xs) - 1) * dt + 1e-9, 1 / FPS) / dt).astype(int)
    if task == "push_t" or task.removeprefix("sharpa_") in hand_tasks.TASKS:
        steps = np.pad(steps, round(PAUSE * FPS), mode="edge")
    capture(model, [(int(t), [xs[t, : model.nq]]) for t in steps], camera, out / f"{name}.npz", decorate)


def hero(flip, out):
    m = backflip.planning_model()
    saved = load(f"g1_{flip}_opt")
    q, dt, (azimuth, distance, gap) = saved["xs"][:, : m.nq].copy(), float(saved["dt"]), HERO[flip]
    along = 0 if azimuth == 90 else 1
    q[:, along] -= (q[0, along] + q[-1, along]) / 2
    # Without most of the standing at both ends
    q = q[max(np.flatnonzero(np.abs(q - q[0]).max(1) > 0.03)[0] - 5, 0) : np.flatnonzero(np.abs(q - q[-1]).max(1) > 0.03)[-1] + 5]
    frames = []
    for t in np.arange(0, (len(q) - 1) * dt + (COUNT - 1) * LAG + 0.3, 1 / FPS):
        row = q[np.clip(np.rint((t - LAG * np.arange(COUNT)[::-1]) / dt), 0, len(q) - 1).astype(int)]
        row[:, along] += gap * (np.arange(COUNT) - (COUNT - 1) / 2)
        frames.append((0, list(row)))
    capture(m, frames, ((0, 0.25 * along, 0.85), distance, azimuth, -8), out / f"hero_{flip}.npz", fovy=17.5,
            colour=[*np.linspace(0.4, 0.8, COUNT - 1), 1.0])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("out", type=Path)
    p.add_argument("names", nargs="*", help="all by default")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    runs = [f.stem for f in sorted((ROOT / "results").glob("*/*.npz")) if re.search("^(?!dexbench).*_(opt|mpc)$", f.stem)]
    for name in args.names or [*(f"hero_{f}" for f in HERO), *runs]:
        hero(name.removeprefix("hero_"), args.out) if name.startswith("hero_") else run(name, args.out)


if __name__ == "__main__":
    main()
