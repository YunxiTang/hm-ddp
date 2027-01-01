# Blender renders of the examples

Snapshot figures of the example motions, rendered with Cycles: white background,
three-point studio lighting, contact shadows, earlier poses lightened and the final
pose in full colour. Used for Figs. 1 and 2 of the paper.

Needs Blender (tested with 5.3; set `BLENDER` if it is not on the `PATH`).

```sh
cd hm_ddp
sh tools/blender/render_figures.sh /tmp/figs          # all systems, 128 samples
sh tools/blender/render_figures.sh /tmp/figs 32 ur5e  # quick preview of one system
```

| Step | Script | Runs in |
| --- | --- | --- |
| Solve each example and export the posed geoms, meshes and camera | `export_scenes.py` | `uv run python` |
| Build the scene and render a transparent PNG | `render_scene.py` | `blender -b -P` |
| Flatten onto white and crop | `finish.py` | `uv run python` |

Notes:

- Colours are MuJoCo's material colours; textured materials (ANYmal) use the mean
  colour of their texture. They are converted from sRGB to Blender's linear space.
- The camera is the one of the example's video (`VIEWS` in `examples/optimize/systems.py`); the
  retargeted motions are seen from the front.
- The G1 walk ignores planning times, so the figure does not depend on how busy the
  machine is. With measured planning times on a busy machine, the walk can fall.
- `quadruped` (stand up and twist) stays in place, so its poses are spread sideways.
  `mpc_trot` (not rendered by default) trots ANYmal 1.2 m under MPC with a 40 N s push
  sideways, also ignoring planning times.
- `anymal_push` and `g1_push` (not rendered by default) show the `mpc_trot` and `g1_mpc`
  runs around their pushes: poses at the times in `PUSHED`, each push as a red arrow at the
  trunk, and for G1 the path of the pelvis on the floor in the orange of the paper's plots.
  ANYmal is seen from high on the side, since seen from the front its poses hide each other.
- `g1_squat`, `g1_reach_down`, `g1_twist`, `g1_scoop`, `g1_wash`, `g1_lambada` and `g1_charleston` plan a retargeted human motion
  (`examples/optimize/retarget.py`) and let the robot perform it under MPC, also ignoring planning
  times. `key_frames` picks the poses: the start, each pose farthest from the start, the
  closest one between two of those, and the end (one farthest pose also gets the poses
  halfway to it and halfway back; with more than five poses, five are picked as far apart as
  possible instead, as for `g1_wash`; for the dances, always so and at least a sixth of
  the clip apart). The poses are spread sideways (`SPREAD`) because the
  robot stays in place.
- Strobe frames per system are set in `STROBE` in `export_scenes.py`.

## Videos for the website

`sh tools/site_media.sh SCENES` renders the media of `../docs` in the same style, from the files in `results/`,
without solving again. It needs Blender or, with `BPY=/path/to/python`, the `bpy` package (tested with 5.0).

| Script | Purpose |
| --- | --- |
| `export_videos.py` | Every drawn geom in each frame of a run, with the recorded person, targets and camera; `hero_<flip>` is a row of G1s that play one flip, 0.14 s apart |
| `export_iterates.py` | Iterates of one solve of the planar quadrotor with 8 phases, for the figure of the closing gaps |
| `render_videos.py` | Renders the frames and writes an mp4 and a picture for each run |

If the iterates change, copy the numbers of `iterates.json` to `STEPS` in `docs/index.html`.

## Crowd teaser

`export_teaser.py` keeps the original 36 actors and adds all 12 website LAFAN1 clips.
The 48 actors use five staggered rows, active windows and different playback phases;
the aerial motions form two waves during the six-second animation. Each trajectory
was solved separately; the display includes loop blends between repetitions.

From `hm_ddp`, export using a folder containing the LAFAN `g1_lafan_*_opt.npz` inputs
(ordinary motions fall back to `results/hm_ilqr`):

```sh
uv run python tools/blender/export_teaser.py scenes/teaser.npz \
  --motions /path/to/authorized/lafan_trajectories
blender -b -P tools/blender/render_teaser.py -- scenes/teaser.npz \
  --still renders/teaser.png --width 3840 --height 1536 --samples 128
blender -b -P tools/blender/render_teaser.py -- scenes/teaser.npz \
  --video renders/teaser.mp4 --poster renders/teaser.jpg
```

LAFAN input trajectories are not bundled. Supply one `g1_lafan_<name>_opt.npz`
per LAFAN actor, with `xs` containing G1 states and `dt` its timestep. The exporter
reports missing inputs before exporting. Obtain any recordings and retargeted
trajectories under terms that permit your intended use; see the
[third-party notices](../../../THIRD_PARTY_NOTICES.md).
The teaser and standalone videos can use different windows from the same recording;
the teaser's jump reaches about 18 cm clearance, rather than the older standalone
jump's 29 cm. Matching the original frames requires the corresponding input trajectories.
