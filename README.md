# Revisiting Trajectory Optimization for Humanoid Motion Tracking

**Fit recorded motion, optimize a feasible trajectory, and execute it with MPC—without policy training.**

Yunxi Tang · Xiangyu Chu · K. W. Samuel Au — The Chinese University of Hong Kong

[Website & videos](https://yunxitang.github.io/hm-ddp/) · [Paper](docs/paper.pdf) · [User guide](docs/guide.md) · [Citation](CITATION.cff)

![48 G1 motions, including all 12 LAFAN1 demonstrations](hm_ddp/docs/teaser_48.png)

HM-DDP implements constrained hybrid multiple-shooting iLQR and MPC in Python on
MuJoCo. The humanoid workflow has three stages:

1. **Fit:** map the human recording to the robot with inverse kinematics.
2. **Plan:** optimize the full motion under dynamics, torque, joint and collision constraints.
3. **Perform:** track the trajectory with feedback and online MPC.

The examples include **33 CMU tracking clips**, **12 supplementary LAFAN1
demonstrations**, flips, walking recovery, quadrupeds and manipulation. All results
are in simulation. Per-clip measurements, experimental conditions and limitations
are in the [guide](docs/guide.md#motion-tracking-unitree-g1) and paper.

## Quick start

Requires Python 3.11+, [uv](https://docs.astral.sh/uv/) and `ffmpeg` for videos.

```sh
git clone https://github.com/YunxiTang/hm-ddp
cd hm-ddp/hm_ddp
uv sync --frozen
uv run python -m hm_ddp.examples.both --list
uv run python -m hm_ddp.examples.both acrobot
```

This example needs no motion dataset. It saves the optimized plan and MPC
execution under `results/hm_ilqr/`, with videos under `videos/hm_ilqr/`.
On headless Linux, set `MUJOCO_GL=egl`; leave it unset on macOS.

## G1 motion tracking

Original CMU and LAFAN1 recordings are **not bundled**. Obtain the CMU BVH files
separately, then point the program to your local directory:

```sh
export HM_DDP_CMU_DIR="/path/to/cmu_bvh"
uv run python -m hm_ddp.examples.both g1_lambada
```

See [data setup](docs/guide.md#external-motion-data) for the file list, default
location and custom BVH inputs. Fresh optimization and tracking results can vary
with simulator versions, threading and contact numerics.

## Documentation

| Resource | Contents |
| --- | --- |
| [User guide](docs/guide.md) | Setup, motion galleries, full results and task commands |
| [Algorithm](hm_ddp/docs/algorithm.md) | Numerical method and implementation |
| [Blender rendering](hm_ddp/tools/blender/README.md) | Figures, videos and the crowd teaser |
| [Contributing](CONTRIBUTING.md) | Development setup and tests |

## License and citation

Original project code is licensed under [Apache-2.0](LICENSE). Models, motion
sources and fonts retain their own terms; see [third-party notices](THIRD_PARTY_NOTICES.md).

For citation, use [CITATION.cff](CITATION.cff) and the [paper](docs/paper.pdf).
The original HM-iLQR framework is described in
[Tang et al. (2021)](https://arxiv.org/abs/2109.07131).
