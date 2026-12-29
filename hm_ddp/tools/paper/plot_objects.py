"""Figures of the hammer, the cup and the walk without a step schedule for the paper.

    cd hm_ddp && uv run python -m hm_ddp.examples.contact.quadruped_walk --seeds 60 --save DATADIR/walk.npz
    cd hm_ddp/tools/paper && MUJOCO_GL=egl uv run --project ../.. python plot_objects.py DATADIR OUTDIR [hammer] [cup] [walk]

DATADIR holds hammer.npz and cup.npz of objects_data.py, and walk.npz of the first command.
The pictures are rendered with MuJoCo on white; the plots share the style of the others.
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

from hm_ddp.examples.contact import hammer as H
from hm_ddp.examples.contact import quadruped_walk as W
from hm_ddp.examples.contact import retarget_hand as R
from hm_ddp.examples.video import add_geom
from style import COLORS, column, label

GREEN, YELLOW = (0.1, 0.8, 0.2, 0.35), (1, 0.75, 0.1, 1)
SUPER = 3  # rendered this many times larger, then reduced
HAND_SIZE, WALK_SIZE = (2160, 2880), (1500, 4500)


def quat(q):
    return Rotation.from_quat(q, scalar_first=True)


def render(model, x, view, size, decorate=None, hide=()):
    """RGB on white, and the mask of what is not background; view: lookat, distance, azimuth, elevation."""
    h, w = size
    model.vis.global_.offheight, model.vis.global_.offwidth = h, w
    model.vis.headlight.ambient[:], model.vis.headlight.diffuse[:] = 0.4, 0.55
    model.vis.quality.offsamples = 0  # a clean mask; reducing the picture smooths the edges
    cam = mujoco.MjvCamera()
    cam.lookat[:], cam.distance, cam.azimuth, cam.elevation = view
    d = mujoco.MjData(model)
    d.qpos[:] = x[: model.nq]
    mujoco.mj_forward(model, d)
    with mujoco.Renderer(model, h, w, max_geom=5000) as r:
        r.update_scene(d, camera=cam)
        if decorate:
            decorate(r.scene)
        r.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 0
        rgb = r.render().astype(float)
        r.enable_segmentation_rendering()
        r.update_scene(d, camera=cam)
        if decorate:
            n = r.scene.ngeom
            decorate(r.scene)
            for i in range(n, r.scene.ngeom):  # mjv_initGeom leaves these unset
                g = r.scene.geoms[i]
                g.objid, g.objtype, g.segid = 0, 0, i
        seg = r.render()
    mask = seg[..., 0] >= 0
    for g in hide:
        mask &= ~((seg[..., 1] == mujoco.mjtObj.mjOBJ_GEOM) & (seg[..., 0] == g))
    rgb[~mask] = 255
    return rgb, mask


def reduce(rgb):
    im = Image.fromarray(rgb.astype(np.uint8))
    return im.resize((im.width // SUPER, im.height // SUPER), Image.LANCZOS)


def crop(images, pad=6):
    """Cut the same box, around everything that is not white, out of all images."""
    m = np.any([(np.asarray(i) < 250).any(-1) for i in images], 0)
    y, x = np.flatnonzero(m.any(1)), np.flatnonzero(m.any(0))
    box = (max(x[0] - pad, 0), max(y[0] - pad, 0), min(x[-1] + pad, m.shape[1]), min(y[-1] + pad, m.shape[0]))
    return [i.crop(box) for i in images]


def ghost(scene, model, geom, pos, rot):
    """A see-through green copy of a mesh geom whose body is at pos, rot."""
    add_geom(scene, model.geom_type[geom], model.geom_size[geom], pos + rot.apply(model.geom_pos[geom]),
             (rot * quat(model.geom_quat[geom])).as_matrix(), GREEN)
    scene.geoms[scene.ngeom - 1].dataid = 2 * model.geom_dataid[geom]


def hammer(data, out):
    r, m = np.load(data / "hammer.npz"), H.hand()
    mm, goal = r["mm"], quat(r["quat"])
    at = [0, *(int(np.argmax(mm <= mm[0] * f)) for f in (0.67, 0.33)), len(mm) - 1]
    print("hammer at", [f"{a * r['info'][4]:.2f} s: {mm[a]:.1f} mm {r['angle'][a]:.1f} deg" for a in at])
    view = (-0.03, -0.1, 0.05), 0.5, 180, -38
    ims = [reduce(render(m, r["xs"][a], view, HAND_SIZE,
                         lambda s: ghost(s, m, m.geom("hammer").id, r["pos"], goal))[0]) for a in at]
    for i, im in enumerate(crop(ims)):
        im.save(out / f"hand_hammer_{i}.png", optimize=True)


def cup(data, out):
    r, rec = np.load(data / "cup.npz"), R.demo()
    m = R.scene(R.DT, rec=rec)
    table = m.geom("table").id
    m.geom_group[table], m.geom_rgba[table] = 4, [0.85, 0.82, 0.78, 1]  # group 4 is not drawn

    def recorded(i):
        def decorate(scene):
            for p in rec.tips[i]:
                add_geom(scene, mujoco.mjtGeom.mjGEOM_SPHERE, [0.006] * 3, p, rgba=YELLOW)
            ghost(scene, m, m.geom("tool_visual").id, rec.cup[i, :3], quat(rec.cup[i, 3:7]))
        return decorate

    up = (quat(rec.cup[:, 3:7]) * quat(rec.cup[0, 3:7]).inv()).apply([0, 0, 1])[:, 2]
    lifted = int(np.argmax(rec.cup[:, 2] > rec.cup[0, 2] + 0.03))
    at = [lifted // 2, lifted, int(np.argmin(up)), len(up) - 1]  # reaching, lifting, pouring, end
    print("cup at", [f"{a * float(r['dt']):.2f} s" for a in at])
    view = (0.12, -0.14, 0.82), 0.55, 35, -30
    ims = [reduce(render(m, r["hmddp/xs"][a], view, HAND_SIZE, recorded(a))[0]) for a in at]
    for i, im in enumerate(crop(ims)):
        im.save(out / f"hand_cup_{i}.png", optimize=True)

    fig, axes = plt.subplots(1, 2, figsize=column(1.45))
    for name, text, c in (("search", "Search", COLORS[1]), ("hmddp", "Search and HM-iLQR", COLORS[0])):
        for ax, key in zip(axes, ("mm", "angle")):
            v = r[f"{name}/{key}"]
            ax.plot(np.arange(len(v)) * r["dt"], v, color=c, lw=1, label=text)
            print(f"{text}, {key}: mean {v.mean():.1f}, max {v.max():.1f}")
    for ax, tag, unit in zip(axes, ("(a) Cup surface distance", "(b) Cup rotation error"), ("mm", "deg")):
        label(ax, tag)
        ax.set(ylabel=unit, xlabel="Time [s]", ylim=(0, None))
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=2, frameon=False,
               bbox_to_anchor=(0.5, 1.03))
    fig.tight_layout(rect=(0, 0, 1, 0.9), w_pad=0.8)
    fig.savefig(out / "cup_errors.pdf")


def walk(data, out):
    xs, m, dt = np.load(data / "walk.npz")["xs"], W.anymal(), 0.01
    print(f"walk: {xs[-1, 0] - xs[0, 0]:.2f} m, feet slide {100 * W.sliding(m, xs).sum():.0f} cm in total")
    ground = np.flatnonzero(m.geom_type == mujoco.mjtGeom.mjGEOM_PLANE)
    picture = np.full((*WALK_SIZE, 3), 255.0)
    for k, a in enumerate(np.linspace(0, len(xs) - 1, 4).astype(int)):
        x = xs[a].copy()
        x[0] += 1.0 * k - 0.3 * a / len(xs)  # poses drawn further apart than they are
        rgb, mask = render(m, x, ((1.75, 0, 0.3), 3.1, 90, -10), WALK_SIZE, hide=ground)
        picture[mask] = rgb[mask]
    crop([reduce(picture)])[0].save(out / "walk_free.png", optimize=True)

    standing = W.foot_positions(m, xs)[..., 2] <= W.RADIUS + 1e-3
    fig, ax = plt.subplots(figsize=column(1.0))
    for i, c in zip(range(4), COLORS):
        edges = np.flatnonzero(np.diff(np.r_[0, standing[:, i], 0]))
        ax.broken_barh([(a * dt, (b - a) * dt) for a, b in zip(edges[::2], edges[1::2])],
                       (3 - i - 0.35, 0.7), color=c, lw=0)
    ax.set_yticks([3, 2, 1, 0], [str(f) for f in W.FEET])
    ax.set_xlabel("Time [s]")
    ax.set_xlim(0, (len(xs) - 1) * dt)
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(out / "walk_feet.pdf")


if __name__ == "__main__":
    data, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    for name in sys.argv[3:] or ("hammer", "cup", "walk"):
        {"hammer": hammer, "cup": cup, "walk": walk}[name](data, out)
