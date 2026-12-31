# Revisiting Trajectory Optimization for Humanoid Motion Tracking

**Complex humanoid motion tracking through fitting, constrained planning and online MPC, without policy training.**

Yunxi Tang · Xiangyu Chu · K. W. Samuel Au — The Chinese University of Hong Kong

[Website](https://yunxitang.github.io/hm-ddp/) · [Paper](docs/paper.pdf) · [Quick start](#quick-start) · [Detailed results and documentation](hm_ddp/README.md)

![A montage of simulated G1 motions](hm_ddp/docs/teaser_36.png)

The montage combines 32 recorded motions, walking and three flips. The quantitative tracking study evaluates **33 CMU clips**, including whirl, which is absent from this montage.

## Why revisit optimization?

Motion tracking is often approached by training a policy. This project asks how much of a humanoid's dancing, stepping, boxing and gesturing repertoire can instead be obtained by directly optimizing a supplied motion and replanning during execution.

We build on the [HM-iLQR framework introduced in 2021](https://arxiv.org/abs/2109.07131). The focus of this study is the practical tracking pipeline and the behavior it supports: how to initialize a motion, reconcile it with physical limits and execute it under contact-model differences and planning deadlines. The implementation is in Python on MuJoCo.

## Fit → plan → perform

![G1 tracking pipeline with robot poses, foot heights, torque use, contact timing and joint tracking curves](docs/media/tracking_pipeline.png)

1. **Fit the recording.** Inverse kinematics maps the person to G1 and supplies reference footholds and support timing. The fit need not obey the robot's dynamics.
2. **Plan the whole motion.** Constrained multiple-shooting optimization adapts the fit to the dynamics, torque, joint and selected self-collision limits, closing the dynamic defects between phases.
3. **Perform with MPC.** Local feedback and online replanning execute the motion on a simulated robot with stiffer contacts and dry joint friction. The 0.4 s horizon is updated every 20 ms.

The figure follows CMU walk `41_02` using actual saved trajectories. The shaded MPC window and phase connections illustrate the formulation. See the [paper](docs/paper.pdf) and [implementation details](hm_ddp/README.md#motion-tracking-unitree-g1) for the contact models and settings.

## Main results

All experiments are in simulation, on a 29-motor Unitree G1 unless otherwise stated.

| Evaluation | Result and conditions |
| --- | --- |
| CMU reference motions | 33 feasible plans: 28 at full speed, five at 60 or 80% speed |
| Offline planning | About 5–357 s per CMU clip on a shared Linux CPU machine |
| CMU execution | MPC completes all 33 without pushes at zero or 20 ms fixed planning delay |
| Tracking accuracy | 0.9–3.9° joint RMS error to the kinematic fit at zero added delay; individual joint errors reach 51° |
| G1 MPC runtime | About 14 ms per update on an 18-core Mac, measured separately from the Linux planning sweep |
| LAFAN1 | 12 supplementary plan/MPC demonstrations, including flight without helper forces; reported separately from the quantitative CMU set |

Planning feasibility, tracking accuracy and disturbance recovery are different measurements. At 30 ms planning delay, three CMU clips fall and boxing ends away from its plan. The CMU tracking sweep has no external pushes; adaptive walking is a separate recovery experiment.

The [full results table](hm_ddp/README.md#motion-tracking-unitree-g1) and Appendix A of the [paper](docs/paper.pdf) report the per-motion values and conditions.

### Recorded humanoid motions

<table>
  <tr>
    <td align="center"><img src="hm_ddp/docs/gifs/g1_lambada.gif" width="260" alt="G1 follows a recorded lambada"><br><sub>Lambada</sub></td>
    <td align="center"><img src="hm_ddp/docs/gifs/g1_charleston.gif" width="260" alt="G1 follows a recorded Charleston"><br><sub>Charleston</sub></td>
    <td align="center"><img src="hm_ddp/docs/gifs/g1_boxing.gif" width="260" alt="G1 follows recorded boxing"><br><sub>Boxing</sub></td>
  </tr>
  <tr>
    <td align="center"><img src="hm_ddp/docs/gifs/g1_walk.gif" width="260" alt="G1 walks forward and sideways"><br><sub>Walking with steps</sub></td>
    <td align="center"><img src="hm_ddp/docs/gifs/g1_balance.gif" width="260" alt="G1 balances on one leg"><br><sub>Balance, at 80% speed</sub></td>
    <td align="center"><img src="hm_ddp/docs/gifs/g1_whirl.gif" width="260" alt="G1 follows a recorded whirl"><br><sub>Whirl</sub></td>
  </tr>
</table>

The skeleton is the reference person, with blue on the left and orange on the right. The website offers the optimized plan and MPC execution side by side for all 33 CMU clips and all 12 LAFAN1 demonstrations. LAFAN1 uses the softer planning floor and includes recorded jumps, strikes and recovery motions; its push and stumble clips are imitation examples rather than newly applied disturbances.

## Recovery and further applications

Separate walking tests examine recovery using adaptive footholds and extra steps supplied by a capture-point rule. ANYmal tracking tests reuse the optimizer on a second body. Flips, underactuated systems, flight and manipulation provide supporting examples of the same optimization tools.

<table>
  <tr>
    <td align="center"><img src="hm_ddp/docs/gifs/g1_mpc.gif" width="260" alt="G1 walking responds to a push"><br><sub>G1 walking with adaptive footholds</sub></td>
    <td align="center"><img src="hm_ddp/docs/gifs/mpc_trot.gif" width="260" alt="ANYmal tracks a trot under a push"><br><sub>ANYmal tracking</sub></td>
    <td align="center"><img src="hm_ddp/docs/gifs/g1_backflip.gif" width="260" alt="G1 performs a planned backflip"><br><sub>Backflip</sub></td>
  </tr>
</table>

[G1 walking](hm_ddp/README.md#humanoid-walking-unitree-g1) · [ANYmal](hm_ddp/README.md#quadruped-anymal-c) · [Flips](hm_ddp/README.md#backflip-unitree-g1) · [Other planning tasks](hm_ddp/README.md#supporting-planning-tasks)

## Quick start

The runnable implementation is in `hm_ddp/`. It needs Python 3.11+, [uv](https://docs.astral.sh/uv/) and `ffmpeg` for video output.

```sh
git clone https://github.com/YunxiTang/hm-ddp
cd hm-ddp/hm_ddp
uv sync
uv run python -m hm_ddp.examples.both --list
uv run python -m hm_ddp.examples.both g1_lambada
```

The final command saves the optimized plan and simulated MPC execution to `results/hm_ilqr/g1_lambada_{opt,mpc}.npz` and the corresponding videos to `videos/hm_ilqr/`. On a headless Linux machine, set `MUJOCO_GL=egl` for rendering; leave it unset on a Mac. See [setup](hm_ddp/README.md#setup) for platform details and the [task runner](hm_ddp/README.md#solution-and-mpc-run-of-each-task) for more examples.

## Conditions and limits

- A useful reference and contact sketch are required. The optimizer does not discover contact sequences. Recorded tracking clips keep their footholds; walking recovery uses a separate foothold rule.
- Softer planning contacts and selected collision constraints approximate execution. Flat stance feet exclude heel pivots; feasibility under the stated tolerances does not establish an optimal solution.
- MPC depends on state estimation and meeting its update deadline. Most tests assume exact state measurements; only the walking uncertainty tests add synthetic estimator errors.
- The three flips use temporary pelvis helper forces during initialization, faded to zero before the final solve. The forward flip retains the softer planning floor. Recorded CMU and LAFAN1 tracking uses no helper forces.
- Hardware transfer and unseen-motion generalization have not been evaluated. There is no matched benchmark against learned trackers. Recent work also reduces policy training costs, so the choice depends on the motion set, model, execution requirements and compute budget.

## Learning and optimization

The paper discusses recent learned tracking systems including [HOVER](https://arxiv.org/abs/2410.21229), [ASAP](https://arxiv.org/abs/2502.01143), [BeyondMimic](https://arxiv.org/abs/2508.08241), [SONIC](https://arxiv.org/abs/2511.07820) and [BlinkMimic](https://arxiv.org/abs/2611.16422). Our results motivate including direct optimization alongside learning when a useful reference and model are available.

## Repository and references

| Path | Contents |
| --- | --- |
| [`docs/`](docs/index.html) | Project website, interactive plan/MPC galleries and current paper |
| [`hm_ddp/`](hm_ddp/README.md) | Solver, MPC, task examples, setup and detailed results |
| [`hm_ddp/docs/algorithm.md`](hm_ddp/docs/algorithm.md) | Numerical method and implementation details |

The [current paper](docs/paper.pdf) studies motion tracking. For the original HM-iLQR framework, see:

> Yunxi Tang, Xiangyu Chu, Wanxin Jin and K. W. Samuel Au. 2021. *Inequality Constrained Trajectory Optimization with A Hybrid Multiple-shooting iLQR*. [arXiv:2109.07131](https://arxiv.org/abs/2109.07131).

Recorded motions use the [CMU Graphics Lab Motion Capture Database](https://mocap.cs.cmu.edu) (created with funding from NSF EIA-0196217) and [Ubisoft LAFAN1](https://github.com/ubisoft/ubisoft-laforge-animation-dataset) (CC BY-NC-ND 4.0). See the [recording list and data acknowledgments](hm_ddp/README.md#where-the-reference-motions-come-from).
