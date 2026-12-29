`139_cm.obj` is the unmodified model of object 139, a claw hammer, from the TACO dataset:
`object_models_released/139_cm.obj` in `Object_Models.zip` of
https://huggingface.co/datasets/leolyliu/TACO at revision
`fa8ed8b4cf5d46949b90ef852128811a2854066a`. Its SHA-256 is
`4d95882190ed8a3056d79b34b3c61c9f0b7f018421905e0e1f70fa89a3bb5bee`. The unit is the centimetre.

TACO is licensed under CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/), as stated in
https://github.com/leolyliu/TACO-Instructions#license. Attribution: Yun Liu et al., "TACO:
Benchmarking Generalizable Bimanual Tool-ACtion-Object Understanding", CVPR 2024.

The hammer is the tool of TACO's sequence `(hit, hammer, helmet)/20231002_063`, one of the tasks of
DexRetargetBench (https://dexretargetbench.github.io/). Its mass (0.4 kg), centre of mass and
inertia in `examples/contact/hammer.py` are the nominal values of that benchmark
(https://github.com/DexRetargetBench/h2r-bench, `suites/v0.2/preprocess/taco/objects/tool_139.yaml`,
Apache 2.0), not measurements.

## `seq_20230930_121`

A recording of a right hand that lifts a cup, tilts it to pour and sets it down, from TACO's
sequence `20230930_121`, as prepared by DexRetargetBench: `examples/demos/taco/seq_20230930_121/`
of https://github.com/DexRetargetBench/h2r-bench at commit
`72df8500c49dcc11894efea858d17bdb5dc9ba52` (Apache 2.0; the TACO data in it stays CC BY 4.0, see
above). Used by `examples/contact/retarget_hand.py`. The files here are cut down from that directory:

- `meshes/tool_visual.obj` and `meshes/tool_collision_000.obj` to `_023.obj`: unmodified. The cup
  and its 24 convex pieces.
- `scene.xml`: the benchmark's `scene.xml` (SHA-256
  `655add20d9201c19d16622f9487423bcc59c726854fcb81bcf24ba79801a8dea`) read by MuJoCo and written
  again without the second object (the bowl), its meshes and the keyframe. The table, the cup with
  its nominal mass of 0.15 kg and inertia, and the simulation options are the benchmark's.
- `reference.npz`: from the benchmark's `reference.npz` (SHA-256
  `c318257f867af269a9a14d0a145d83514cf11daf1d61530820c75cf8351b45a5`), 198 frames at 30 Hz. Only
  the time, the pose of the cup (`part 0`), and of the right hand the wrist position (joint 0), the
  wrist orientation (`right_mano_quat[:, 0]`) and five fingertip points (vertices 766, 327, 442,
  578 and 694 of the hand mesh: thumb to little finger) are kept. The left hand, the bowl and the
  rest of the hand mesh are left out.

The hand poses of TACO are parameters of the MANO hand model (https://mano.is.tue.mpg.de/), which
has its own licence. No part of that model is stored here, only the six points per frame above.
