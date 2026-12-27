"""Render the motions of export_videos.py with Cycles into videos with a picture of each.

    blender -b -P tools/blender/render_videos.py -- SCENES OUTDIR [NAME ...] [options]
    python tools/blender/render_videos.py SCENES OUTDIR [NAME ...] [options]    # with the bpy package

In the style of the paper's figures (render_scene.py): the same studio lights, on white, with contact shadows.
A finished video is skipped, so a stopped batch can go on.
"""

import argparse
import math
import subprocess
import sys
import tempfile
from pathlib import Path

import bpy  # before bmesh, which the bpy package provides
import bmesh  # isort: skip
import numpy as np
from mathutils import Matrix, Vector

WIDE = "g1_balance_opt", "g1_steps_opt", "g1_steps_mpc"  # need the whole width
PLANE, HFIELD, SPHERE, CAPSULE, ELLIPSOID, CYLINDER, BOX, MESH = range(8)


def linear(c):
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def material(rgba, floor=False):
    key = "floor" if floor else "m" + "_".join(f"{c:.3f}" for c in rgba)
    if key in bpy.data.materials:
        return bpy.data.materials[key]
    m = bpy.data.materials.new(key)
    m.use_nodes = True
    bsdf = m.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (*(linear(min(c, 1)) for c in rgba[:3]), 1)
    bsdf.inputs["Roughness"].default_value = 0.9 if floor else 0.45
    bsdf.inputs["Alpha"].default_value = rgba[3]
    if rgba[3] < 1:  # only front faces, so that the far side does not add a layer
        nodes, links = m.node_tree.nodes, m.node_tree.links
        geo, mul = nodes.new("ShaderNodeNewGeometry"), nodes.new("ShaderNodeMath")
        mul.operation = "MULTIPLY_ADD"
        mul.inputs[1].default_value, mul.inputs[2].default_value = -rgba[3], rgba[3]
        links.new(geo.outputs["Backfacing"], mul.inputs[0])
        links.new(mul.outputs["Value"], bsdf.inputs["Alpha"])
    return m


def shape(kind, size):
    """A mesh of unit size, or a capsule of this size, since its ends must stay round."""
    bm = bmesh.new()
    if kind in (SPHERE, ELLIPSOID):
        bmesh.ops.create_uvsphere(bm, u_segments=40, v_segments=20, radius=1)
    elif kind == CAPSULE:
        r, h = size[0], size[2] or size[1]
        bmesh.ops.create_cone(bm, cap_ends=False, segments=32, radius1=r, radius2=r, depth=2 * h)
        for z in (-h, h):
            bmesh.ops.create_uvsphere(bm, u_segments=32, v_segments=16, radius=r, matrix=Matrix.Translation((0, 0, z)))
    elif kind == CYLINDER:
        bmesh.ops.create_cone(bm, cap_ends=True, segments=64, radius1=1, radius2=1, depth=2)
    elif kind == BOX:
        bmesh.ops.create_cube(bm, size=2)
    else:
        raise ValueError(f"geom type {kind}")
    me = bpy.data.meshes.new("shape")
    bm.to_mesh(me)
    bm.free()
    if kind != BOX:
        me.shade_smooth()
    if kind == CYLINDER:
        me.set_sharp_from_angle(angle=math.radians(40))
    return me


def link(me, name="geom"):
    o = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(o)
    return o


def build(spec):
    """One object for each geom, and how much the size of the geom scales it in each frame (frames, geoms, 3)."""
    objects, scale, meshes = [], np.ones_like(spec["size"]), {}
    for i, (kind, mesh, part, *rgba) in enumerate(spec["looks"]):
        kind, size = int(kind), spec["size"][:, i]
        if kind == MESH:
            key = f"{int(mesh)}_{int(part)}"
            if key not in meshes:
                me = bpy.data.meshes.new(key)
                me.from_pydata(spec["v" + key].tolist(), [], spec["f" + key].tolist())
                me.validate()
                me.shade_smooth()
                me.set_sharp_from_angle(angle=math.radians(35))
                meshes[key] = me
            me = meshes[key]
        else:
            me = shape(kind, size[0])
            if kind == CAPSULE:
                scale[:, i] = size / np.where(size[0] > 0, size[0], 1)
            else:
                scale[:, i] = np.where(size > 0, size, 1) if kind != SPHERE else size[:, :1]
        o = link(me)
        # On the object, not on the mesh, which several geoms share
        if not me.materials:
            me.materials.append(None)
        o.material_slots[0].link = "OBJECT"
        o.material_slots[0].material = material(rgba)
        if rgba[3] < 1:
            o.visible_shadow = o.visible_diffuse = o.visible_glossy = False
        objects.append(o)
    scale[scale == 0] = 1
    if not np.isnan(spec["floor"]):
        me = bpy.data.meshes.new("floor")
        s = 60
        me.from_pydata([(-s, -s, 0), (s, -s, 0), (s, s, 0), (-s, s, 0)], [], [(0, 1, 2, 3)])
        me.materials.append(material((0.8, 0.8, 0.8, 1), True))
        o = link(me, "floor")
        o.location.z = float(spec["floor"])
        o.is_shadow_catcher = True
    return objects, scale


def light(name, target, azimuth, elevation, dist, power, size, shadow=True, color=(1, 1, 1)):
    a, e = math.radians(azimuth), math.radians(elevation)
    data = bpy.data.lights.new(name, "AREA")
    data.shape, data.size, data.energy, data.use_shadow, data.color = "DISK", size, power, shadow, color
    o = link(data, name)
    o.location = target - dist * Vector((math.cos(e) * math.cos(a), math.cos(e) * math.sin(a), -math.sin(e)))
    o.rotation_euler = (target - o.location).to_track_quat("-Z", "Y").to_euler()


def stage(camera):
    """Camera (conventions of MuJoCo's free camera) and studio lights placed around it."""
    *lookat, d, azimuth, elevation, fovy = map(float, camera)
    lookat, az, el = Vector(lookat), math.radians(azimuth), math.radians(elevation)
    forward = Vector((math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)))
    data = bpy.data.cameras.new("cam")
    data.sensor_fit, data.angle_y, data.clip_start, data.clip_end = "VERTICAL", math.radians(fovy), 0.01, 200
    cam = link(data, "cam")
    cam.location, cam.rotation_euler = lookat - d * forward, forward.to_track_quat("-Z", "Y").to_euler()
    bpy.context.scene.camera = cam

    world = bpy.data.worlds.new("world")
    bpy.context.scene.world = world
    world.use_nodes = True
    world.node_tree.nodes["Background"].inputs["Color"].default_value = (1, 1, 1, 1)
    world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.08
    r, down = 1.3 * d, elevation < -80
    light("key", lookat, azimuth - 45, 70 if down else 55, r, 35 * r * r, 0.3 * d)
    light("fill", lookat, azimuth + 60, 60 if down else 20, r, 5 * r * r, 1.2 * d, False, (0.95, 0.97, 1))
    light("rim", lookat, azimuth + 160, 45, r, 25 * r * r, 0.6 * d, False, (1, 0.98, 0.95))


def engine(samples, width, height):
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"
    prefs = bpy.context.preferences.addons["cycles"].preferences
    for kind in ("METAL", "OPTIX", "CUDA"):
        try:
            prefs.compute_device_type = kind
        except TypeError:
            continue
        prefs.get_devices()
        if any(d.type == kind for d in prefs.devices):
            for d in prefs.devices:
                d.use = d.type == kind
            sc.cycles.device = "GPU"
            sc.cycles.denoiser = "OPTIX" if kind == "OPTIX" else "OPENIMAGEDENOISE"
            break
    sc.cycles.samples, sc.cycles.use_denoising = samples, True
    sc.cycles.use_adaptive_sampling = True
    sc.cycles.max_bounces, sc.cycles.transparent_max_bounces = 4, 16
    sc.render.use_persistent_data = True
    sc.view_settings.view_transform, sc.view_settings.look = "AgX", "AgX - Medium High Contrast"
    sc.view_settings.exposure = -1
    sc.render.resolution_x, sc.render.resolution_y, sc.render.resolution_percentage = width, height, 100
    sc.render.film_transparent = True
    image = sc.render.image_settings
    image.file_format, image.color_mode, image.compression = "PNG", "RGBA", 15


def render(file, out, args):
    spec, name = dict(np.load(file)), file.stem
    wide = name.startswith("hero_")
    width, height = (1920, 640) if wide else (1200, 750) if name == "iterates" else (720, 540)
    if args.scale != 1:
        width, height = (round(v * args.scale / 2) * 2 for v in (width, height))
    bpy.ops.wm.read_factory_settings(use_empty=True)
    if name.startswith(("g1_", "quadruped")) and name not in WIDE:  # small in the picture otherwise
        spec["camera"][6] = 38
    objects, scale = build(spec)
    stage(spec["camera"])
    engine(args.samples, width, height)
    n = len(spec["pos"])
    middle = int((0.5 if wide else 0.4) * n)
    fps = str(int(spec["fps"]))
    behind = f"color=white:s={width}x{height}:r={fps}"
    # RGB of the PNGs is not multiplied by alpha
    mix = "[1:v]format=rgba[a];[0:v]format=gbrp[b];[b][a]overlay=shortest=1:format=gbrp"
    with tempfile.TemporaryDirectory(dir=args.tmp) as tmp:
        for t in [middle] if args.still else range(n):
            R = spec["mat"][t].reshape(-1, 3, 3) * scale[t][:, None]
            for o, r, p in zip(objects, R, spec["pos"][t]):
                o.matrix_world = Matrix([(*map(float, a), float(b)) for a, b in zip(r, p)] + [(0, 0, 0, 1)])
            bpy.context.scene.render.filepath = f"{tmp}/{t:05d}.png"
            bpy.ops.render.render(write_still=True)
        picture = ["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i", behind]
        subprocess.run([*picture, "-i", f"{tmp}/{middle:05d}.png", "-filter_complex", mix, "-frames:v", "1", "-q:v", "3",
                        str(out / f"{name}.jpg")], check=True)
        if args.still:
            return
        if name == "iterates":  # the website shows them one by one
            subprocess.run([*picture, "-framerate", fps, "-i", f"{tmp}/%05d.png", "-filter_complex", mix, "-q:v", "3",
                            str(out / "iterate_%02d.jpg")], check=True)
        part = out / f"{name}.part.mp4"
        subprocess.run([*picture, "-framerate", fps, "-i", f"{tmp}/%05d.png", "-filter_complex",
                        mix + ",scale=out_color_matrix=bt709:out_range=tv,format=yuv420p", "-c:v", "libx264", "-preset", "slow",
                        "-crf", "23", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
                        "-movflags", "+faststart", str(part)], check=True)
        part.rename(out / f"{name}.mp4")


def main():
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else sys.argv[1:]
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("scenes", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("names", nargs="*", help="all by default")
    p.add_argument("--samples", type=int, default=32)
    p.add_argument("--scale", type=float, default=1, help="of the size of the picture")
    p.add_argument("--still", action="store_true", help="only the picture")
    p.add_argument("--again", action="store_true", help="also the videos that exist")
    p.add_argument("--tmp", help="folder for the frames")
    args = p.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    for file in [args.scenes / f"{n}.npz" for n in args.names] or sorted(args.scenes.glob("*.npz")):
        if args.still or args.again or not (args.out / f"{file.stem}.mp4").exists():
            render(file, args.out, args)
            print("rendered", file.stem, flush=True)


if __name__ == "__main__":
    main()
