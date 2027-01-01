# Third-party materials

The Apache-2.0 license covers original project source code. It does not replace
the licenses of the following materials. Keep their notices when redistributing
the corresponding files. The research paper at `docs/paper.pdf` is not relicensed
by the software license.

## Robot models

Bundled models come from [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie).
Each model's `SOURCE.md` records its upstream revision and imported files.

| Model | Terms | Bundled notice |
| --- | --- | --- |
| Unitree G1 | BSD-3-Clause | [License](hm_ddp/src/hm_ddp/examples/assets/unitree_g1/LICENSE) |
| ANYmal C | BSD-3-Clause | [License](hm_ddp/src/hm_ddp/examples/assets/anymal_c/LICENSE) |
| Universal Robots UR5e | BSD-3-Clause | [License](hm_ddp/src/hm_ddp/examples/assets/universal_robots_ur5e/LICENSE) |
| Skydio X2 | Apache-2.0 | [License](hm_ddp/src/hm_ddp/examples/assets/skydio_x2/LICENSE) |
| Stanford TidyBot base | MIT | [License](hm_ddp/src/hm_ddp/examples/assets/stanford_tidybot/LICENSE) |
| TidyBot Kinova arm | BSD-3-Clause | [License](hm_ddp/src/hm_ddp/examples/assets/stanford_tidybot/LICENSE.kinova_gen3) |
| TidyBot Robotiq gripper | BSD-2-Clause | [License](hm_ddp/src/hm_ddp/examples/assets/stanford_tidybot/LICENSE.robotiq_2f85) |

## Motion recordings and demonstrations

**CMU.** Original recordings are not bundled. The tracking examples use separately
obtained files from Bruce Hahne's conversion of the CMU Graphics Lab Motion Capture
Database. Their source and usage statement are recorded in
[SOURCE.md](hm_ddp/src/hm_ddp/examples/assets/cmu_mocap/SOURCE.md).
The data used in this project was obtained from mocap.cs.cmu.edu. The database was
created with funding from NSF EIA-0196217. These recordings are not relicensed as
Apache-2.0.

**LAFAN1.** [Ubisoft La Forge Animation Dataset](https://github.com/ubisoft/ubisoft-laforge-animation-dataset)
identifies its dataset license as CC BY-NC-ND 4.0; see the
[upstream license](https://github.com/ubisoft/ubisoft-laforge-animation-dataset/blob/master/license.txt).
Copyright 2018 Ubisoft Entertainment. All Rights Reserved.
Original LAFAN1 recordings and the local LAFAN teaser input trajectories are not
distributed with this repository. Demonstration media retain their dataset
attribution and are separate from the Apache-2.0 project source code license.

## Website fonts

The Libertinus Sans WOFF2 files in `docs/fonts` are from the
[Libertinus project](https://github.com/alerque/libertinus) and are distributed
under the SIL Open Font License 1.1. The original copyright, reserved font names
and complete terms are included in [OFL.txt](docs/fonts/OFL.txt).

## Python dependencies

Dependencies listed in `hm_ddp/pyproject.toml` and pinned in `hm_ddp/uv.lock`
retain their respective licenses. They are installed separately; their source
is not relicensed by this repository.
