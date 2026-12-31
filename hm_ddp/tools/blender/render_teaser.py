"""Render the 36-G1 crowd teaser scene with Blender Cycles (still PNG and/or MP4 video).

    blender -b -P tools/blender/render_teaser.py -- SCENE.npz --still OUT.png --frame 45 --width 3840 --height 1536 --samples 128
    blender -b -P tools/blender/render_teaser.py -- SCENE.npz --video OUT.mp4 --poster OUT.jpg --width 1920 --height 768 --samples 32
"""

import argparse
import math
import subprocess
import sys
import tempfile
from pathlib import Path

import bpy
import bmesh
import numpy as np
from mathutils import Matrix, Vector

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
    lin = tuple(linear(min(c, 1)) for c in rgba[:3])
    if floor:
        bsdf.inputs["Base Color"].default_value = (*lin, 1)
        bsdf.inputs["Roughness"].default_value = 0.9
    else:
        lum = 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]
        if lum > 0.15:
            # Satin anodized aluminum: balanced diffuse scattering + soft metallic sheen
            bsdf.inputs["Base Color"].default_value = (*(0.72 * c for c in lin), 1)
            bsdf.inputs["Metallic"].default_value = 0.42
            bsdf.inputs["Roughness"].default_value = 0.38
        else:
            # Bead-blasted dark anodized titanium for joints, head & feet
            bsdf.inputs["Base Color"].default_value = (*lin, 1)
            bsdf.inputs["Metallic"].default_value = 0.55
            bsdf.inputs["Roughness"].default_value = 0.36
        if "Coat Weight" in bsdf.inputs:
            bsdf.inputs["Coat Weight"].default_value = 0.12
            bsdf.inputs["Coat Roughness"].default_value = 0.24
    bsdf.inputs["Alpha"].default_value = rgba[3]
    return m


def shape(kind, size):
    bm = bmesh.new()
    if kind in (SPHERE, ELLIPSOID):
        bmesh.ops.create_uvsphere(bm, u_segments=32, v_segments=16, radius=1)
    elif kind == CAPSULE:
        r, h = size[0], size[2] or size[1]
        bmesh.ops.create_cone(bm, cap_ends=False, segments=24, radius1=r, radius2=r, depth=2 * h)
        for z in (-h, h):
            bmesh.ops.create_uvsphere(bm, u_segments=24, v_segments=12, radius=r, matrix=Matrix.Translation((0, 0, z)))
    elif kind == CYLINDER:
        bmesh.ops.create_cone(bm, cap_ends=True, segments=48, radius1=1, radius2=1, depth=2)
    elif kind == BOX:
        bmesh.ops.create_cube(bm, size=2)
    else:
        raise ValueError(f"geom type {kind}")
    me = bpy.data.meshes.new("shape")
    bm.to_mesh(me)
    bm.free()
    if kind != BOX:
        me.shade_smooth()
    return me


def link(me, name="geom"):
    o = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(o)
    return o


def build(spec):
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
        if not me.materials:
            me.materials.append(None)
        o.material_slots[0].link = "OBJECT"
        o.material_slots[0].material = material(rgba)
        objects.append(o)
    scale[scale == 0] = 1
    if not np.isnan(spec["floor"]):
        me = bpy.data.meshes.new("floor")
        s = 120
        me.from_pydata([(-s, -s, 0), (s, -s, 0), (s, s, 0), (-s, s, 0)], [], [(0, 1, 2, 3)])
        me.materials.append(material((0.82, 0.82, 0.84, 1), True))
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
    *lookat, d, azimuth, elevation, fovy = map(float, camera)
    lookat, az, el = Vector(lookat), math.radians(azimuth), math.radians(elevation)
    forward = Vector((math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)))
    data = bpy.data.cameras.new("cam")
    data.sensor_fit, data.angle_y, data.clip_start, data.clip_end = "VERTICAL", math.radians(fovy), 0.05, 300
    cam = link(data, "cam")
    cam.location, cam.rotation_euler = lookat - d * forward, forward.to_track_quat("-Z", "Y").to_euler()
    bpy.context.scene.camera = cam

    world = bpy.data.worlds.new("world")
    bpy.context.scene.world = world
    world.use_nodes = True
    nodes, links = world.node_tree.nodes, world.node_tree.links
    bg_diff = nodes["Background"]
    bg_diff.inputs["Color"].default_value = (1, 1, 1, 1)
    bg_diff.inputs["Strength"].default_value = 0.10
    # Brighter studio reflection environment for glossy/metallic highlights while keeping crisp shadows
    bg_gloss = nodes.new("ShaderNodeBackground")
    bg_gloss.inputs["Color"].default_value = (0.94, 0.97, 1.0, 1.0)
    bg_gloss.inputs["Strength"].default_value = 0.22
    lp = nodes.new("ShaderNodeLightPath")
    mix_sh = nodes.new("ShaderNodeMixShader")
    links.new(lp.outputs["Is Glossy Ray"], mix_sh.inputs["Fac"])
    links.new(bg_diff.outputs["Background"], mix_sh.inputs[1])
    links.new(bg_gloss.outputs["Background"], mix_sh.inputs[2])
    links.new(mix_sh.outputs["Shader"], nodes["World Output"].inputs["Surface"])

    r = 1.3 * d
    light("key", lookat, azimuth - 42, 55, r, 32 * r * r, 0.45 * d)
    light("fill", lookat, azimuth + 60, 24, r, 6 * r * r, 1.2 * d, False, (0.94, 0.97, 1.0))
    light("rim", lookat, azimuth + 160, 42, r, 24 * r * r, 0.75 * d, False, (1.0, 0.98, 0.95))
    # Gentle overhead studio softbox strip for soft satin highlights
    strip = bpy.data.lights.new("overhead", "AREA")
    strip.shape = "RECTANGLE"
    strip.size = 16.0
    strip.size_y = 4.0
    strip.energy = 2.5 * r * r
    strip.use_shadow = False
    strip.color = (0.98, 0.99, 1.0)
    so = link(strip, "overhead")
    so.location = lookat + Vector((1.5, 0.0, 10.0))
    so.rotation_euler = (lookat - so.location).to_track_quat("-Z", "Y").to_euler()


def engine(samples, width, height):
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"
    prefs = bpy.context.preferences.addons["cycles"].preferences
    for kind in ("OPTIX", "CUDA", "METAL"):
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
    sc.cycles.max_bounces, sc.cycles.transparent_max_bounces = 4, 8
    sc.render.use_persistent_data = True
    sc.view_settings.view_transform, sc.view_settings.look = "AgX", "AgX - Medium High Contrast"
    sc.view_settings.exposure = -1.25
    sc.render.resolution_x, sc.render.resolution_y, sc.render.resolution_percentage = width, height, 100
    sc.render.film_transparent = True
    image = sc.render.image_settings
    image.file_format, image.color_mode, image.compression = "PNG", "RGBA", 15


def place(objects, pos, mat, scl):
    for o, p, m, s in zip(objects, pos, mat, scl):
        M = Matrix((
            (m[0] * s[0], m[1] * s[1], m[2] * s[2], p[0]),
            (m[3] * s[0], m[4] * s[1], m[5] * s[2], p[1]),
            (m[6] * s[0], m[7] * s[1], m[8] * s[2], p[2]),
            (0.0, 0.0, 0.0, 1.0),
        ))
        o.matrix_world = M


def flatten_white(rgba_png, out_file, width, height):
    behind = f"color=white:s={width}x{height}"
    mix = "[1:v]format=rgba[a];[0:v]format=gbrp[b];[b][a]overlay=shortest=1:format=gbrp"
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i", behind, "-i", str(rgba_png), "-filter_complex", mix, "-frames:v", "1"]
    if str(out_file).lower().endswith((".jpg", ".jpeg")):
        cmd += ["-q:v", "3"]
    cmd.append(str(out_file))
    subprocess.run(cmd, check=True)


def main():
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else sys.argv[1:]
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("scene", type=Path)
    p.add_argument("--still", type=Path)
    p.add_argument("--video", type=Path)
    p.add_argument("--poster", type=Path)
    p.add_argument("--frame", type=int, default=45)
    p.add_argument("--width", type=int, default=1920)
    p.add_argument("--height", type=int, default=768)
    p.add_argument("--samples", type=int, default=32)
    p.add_argument("--distance", type=float, default=None)
    p.add_argument("--elevation", type=float, default=None)
    p.add_argument("--fovy", type=float, default=None)
    p.add_argument("--lookat-z", type=float, default=None)
    args = p.parse_args(argv)

    spec = dict(np.load(args.scene))
    cam = list(map(float, spec["camera"]))
    if args.lookat_z is not None:
        cam[2] = args.lookat_z
    if args.distance is not None:
        cam[3] = args.distance
    if args.elevation is not None:
        cam[5] = args.elevation
    if args.fovy is not None:
        cam[6] = args.fovy

    bpy.ops.wm.read_factory_settings(use_empty=True)
    objects, scale = build(spec)
    stage(cam)
    engine(args.samples, args.width, args.height)
    sc = bpy.context.scene

    if args.still:
        args.still.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory() as tmp:
            raw = Path(tmp) / "raw.png"
            place(objects, spec["pos"][args.frame], spec["mat"][args.frame], scale[args.frame])
            sc.render.filepath = str(raw)
            bpy.ops.render.render(write_still=True)
            flatten_white(raw, args.still, args.width, args.height)
        print(f"Rendered still: {args.still}", flush=True)

    if args.video:
        args.video.parent.mkdir(parents=True, exist_ok=True)
        fps = str(int(spec["fps"]))
        n = len(spec["pos"])
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            for f in range(n):
                place(objects, spec["pos"][f], spec["mat"][f], scale[f])
                sc.render.filepath = str(tmp_dir / f"{f:04d}.png")
                bpy.ops.render.render(write_still=True)
            behind = f"color=white:s={args.width}x{args.height}:r={fps}"
            mix = "[1:v]format=rgba[a];[0:v]format=gbrp[b];[b][a]overlay=shortest=1:format=gbrp"
            subprocess.run(
                [
                    "ffmpeg", "-y", "-loglevel", "error",
                    "-f", "lavfi", "-i", behind,
                    "-framerate", fps, "-i", str(tmp_dir / "%04d.png"),
                    "-filter_complex", mix,
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-movflags", "+faststart",
                    str(args.video),
                ],
                check=True,
            )
            if args.poster:
                args.poster.parent.mkdir(parents=True, exist_ok=True)
                flatten_white(tmp_dir / f"{args.frame:04d}.png", args.poster, args.width, args.height)
        print(f"Rendered video: {args.video} ({n} frames)", flush=True)


if __name__ == "__main__":
    main()
