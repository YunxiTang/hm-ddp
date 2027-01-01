# Revisiting Trajectory Optimization for Humanoid Motion Tracking

**Complex humanoid motion tracking through fitting, constrained planning and online MPC, without policy training.**

Yunxi Tang · Xiangyu Chu · K. W. Samuel Au — The Chinese University of Hong Kong

[Website](https://yunxitang.github.io/hm-ddp/) · [Paper](docs/paper.pdf) · [Quick start](#quick-start) · [Detailed results and documentation](#detailed-guide)

![48 G1 motions, including all 12 LAFAN1 demonstrations](hm_ddp/docs/teaser_48.png)

The montage combines **48 motions**: 32 CMU clips, all 12 LAFAN1 demonstrations, walking and three flips. The quantitative CMU study additionally evaluates whirl.

## Why revisit optimization?

Motion tracking is often approached by training a policy. This project asks how much of a humanoid's dancing, stepping, boxing and gesturing repertoire can instead be obtained by directly optimizing a supplied motion and replanning during execution.

We build on the [HM-iLQR framework introduced in 2021](https://arxiv.org/abs/2109.07131). The focus of this study is the practical tracking pipeline and the behavior it supports: how to initialize a motion, reconcile it with physical limits and execute it under contact-model differences and planning deadlines. The implementation is in Python on MuJoCo.

## Fit → plan → perform

<table>
  <tr>
    <td align="center"><img src="hm_ddp/docs/gifs/g1_walk.gif" width="360" alt="Blender render of the optimized walk beside its recorded reference"><br><sub>Whole-motion plan and recorded reference</sub></td>
    <td align="center"><img src="hm_ddp/docs/gifs/g1_walk_mpc.gif" width="360" alt="Blender render of MPC executing the same walk"><br><sub>MPC execution</sub></td>
  </tr>
</table>

1. **Fit the recording.** Inverse kinematics maps the person to G1 and supplies reference footholds and support timing. The fit need not obey the robot's dynamics.
2. **Plan the whole motion.** Constrained multiple-shooting optimization adapts the fit to the dynamics, torque, joint and selected self-collision limits, closing the dynamic defects between phases.
3. **Perform with MPC.** Local feedback and online replanning execute the motion on a simulated robot with stiffer contacts and dry joint friction. The 0.4 s horizon is updated every 20 ms.

The previews follow CMU walk `41_02`, rendered in Blender from the saved trajectories. See the [paper](docs/paper.pdf) for the full pipeline diagram and measured curves, and the [tracking details](#motion-tracking-unitree-g1) for contact models and settings.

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

The [full results table](#motion-tracking-unitree-g1) and Appendix A of the [paper](docs/paper.pdf) report the per-motion values and conditions.

## Quick start

The runnable implementation is in `hm_ddp/`. It needs Python 3.11+, [uv](https://docs.astral.sh/uv/) and `ffmpeg` for video output.

```sh
git clone https://github.com/YunxiTang/hm-ddp
cd hm-ddp/hm_ddp
uv sync
uv run python -m hm_ddp.examples.both --list
uv run python -m hm_ddp.examples.both g1_lambada
```

The final command saves the optimized plan and simulated MPC execution to `results/hm_ilqr/g1_lambada_{opt,mpc}.npz` and the corresponding videos to `videos/hm_ilqr/`. On a headless Linux machine, set `MUJOCO_GL=egl` for rendering; leave it unset on a Mac. See [setup](#setup) for platform details and the [task runner](#solution-and-mpc-run-of-each-task) for more examples.

## Conditions and limits

- A useful reference and contact sketch are required. The optimizer does not discover contact sequences. Recorded tracking clips keep their footholds; walking recovery uses a separate foothold rule.
- Softer planning contacts and selected collision constraints approximate execution. Flat stance feet exclude heel pivots; feasibility under the stated tolerances does not establish an optimal solution.
- MPC depends on state estimation and meeting its update deadline. Most tests assume exact state measurements; only the walking uncertainty tests add synthetic estimator errors.
- The three flips use temporary pelvis helper forces during initialization, faded to zero before the final solve. The forward flip retains the softer planning floor. Recorded CMU and LAFAN1 tracking uses no helper forces.
- Hardware transfer and unseen-motion generalization have not been evaluated. There is no matched benchmark against learned trackers. Recent work also reduces policy training costs, so the choice depends on the motion set, model, execution requirements and compute budget.

## Detailed guide

[Setup](#setup) · [CMU tracking and full results](#motion-tracking-unitree-g1) · [LAFAN1](#additional-lafan1-demonstrations) · [G1 walking](#humanoid-walking-unitree-g1) · [ANYmal](#quadruped-anymal-c) · [Flips](#backflip-unitree-g1) · [Method](#method) · [MPC](#model-predictive-control) · [Task runner](#solution-and-mpc-run-of-each-task)

The commands and implementation paths in the detailed guide refer to `hm_ddp/` unless stated otherwise. All inline motion previews use the Blender studio renders. The original disturbance recordings remain available as links beside their results.

## Setup

```sh
cd hm_ddp
uv sync
uv run python -m hm_ddp.examples.optimize.planar_quadrotor --plot quad.png
uv run python -m hm_ddp.examples.optimize.systems quadruped --film quadruped.png
uv run python -m hm_ddp.examples.optimize.systems quadruped --video videos/hm_ilqr/quadruped.mp4  # needs ffmpeg
uv run pytest
```

If the shell sets `PYTHONPATH` (ROS does), run `env -u PYTHONPATH uv run pytest`, or pytest loads
plugins of the other Python and stops. On Linux without a display, set `MUJOCO_GL=egl` for the videos.

**On a Mac**, `brew install uv ffmpeg` first. It needs an M-series chip and macOS 12 or later: some locked packages
have no version for Intel Macs. Leave `MUJOCO_GL` unset. Only the CPU backend is useful there, since Warp needs an
NVIDIA GPU. The random searches can find other motions than on Linux, even with the same seed.


<details>
<summary><b>MuJoCo Warp backend (GPU)</b></summary>

With the MuJoCo Warp backend (NVIDIA GPU, or CPU for development):

```sh
uv sync --extra warp
uv run python -m hm_ddp.examples.optimize.planar_quadrotor --backend warp --device cuda:0 --polish
```

Warp simulates in float32, so the solver relaxes its tolerances to about 1e-4 (they
follow `dyn.precision`). `--polish` continues from that solution, including its
multipliers, with float64 CPU MuJoCo and reaches 1e-6.

`uv run --extra warp python tools/benchmark_gpu.py` times the simulation, the copies between
CPU and GPU, and the backward pass, and saves the results to `benchmark_gpu.json`.

</details>

## Motion tracking: Unitree G1

The tracking route is `retarget.fit` → `retarget.plan` → `retarget.perform`: fit a recorded motion, make it dynamically feasible, and execute it with feedback and MPC. It uses no policy training or helper forces.

The Blender previews above show the optimized plan and MPC execution. The [paper](docs/paper.pdf) includes the full pipeline diagram and measured tracking curves.

G1 repeats recorded human motions. The animations show the solution of HM-iLQR for the whole motion, next to
the recorded person. The MPC runs that follow it are in `videos/hm_ilqr`.

<table>
  <tr>
    <td align="center"><img src="hm_ddp/docs/gifs/g1_squat.gif" width="260" alt="Squat"><br><sub>Squat</sub></td>
    <td align="center"><img src="hm_ddp/docs/gifs/g1_reach_down.gif" width="260" alt="Reach to the foot"><br><sub>Reach to the foot</sub></td>
    <td align="center"><img src="hm_ddp/docs/gifs/g1_twist.gif" width="260" alt="Trunk twists"><br><sub>Trunk twists</sub></td>
  </tr>
  <tr>
    <td align="center"><img src="hm_ddp/docs/gifs/g1_scoop.gif" width="260" alt="Scoop and lift"><br><sub>Scoop and lift</sub></td>
    <td align="center"><img src="hm_ddp/docs/gifs/g1_wash.gif" width="260" alt="Window washing"><br><sub>Window washing</sub></td>
    <td align="center"><img src="hm_ddp/docs/gifs/g1_lambada.gif" width="260" alt="Lambada"><br><sub>Lambada</sub></td>
  </tr>
  <tr>
    <td align="center"><img src="hm_ddp/docs/gifs/g1_charleston.gif" width="260" alt="Charleston"><br><sub>Charleston</sub></td>
    <td align="center"><img src="hm_ddp/docs/gifs/g1_walk.gif" width="260" alt="Walk, forward and sideways"><br><sub>Walk, forward and sideways</sub></td>
    <td align="center"><img src="hm_ddp/docs/gifs/g1_boxing.gif" width="260" alt="Boxing"><br><sub>Boxing</sub></td>
  </tr>
  <tr>
    <td align="center"><img src="hm_ddp/docs/gifs/g1_balance.gif" width="260" alt="Balance on one leg"><br><sub>Balance on one leg, at 80 % speed</sub></td>
    <td align="center"><img src="hm_ddp/docs/gifs/g1_sweep.gif" width="260" alt="Sweep the floor"><br><sub>Sweep the floor</sub></td>
    <td align="center"><img src="hm_ddp/docs/gifs/g1_signals.gif" width="260" alt="Basketball signals"><br><sub>Basketball signals</sub></td>
  </tr>
  <tr>
    <td align="center"><img src="hm_ddp/docs/gifs/g1_chicken.gif" width="260" alt="Chicken dance"><br><sub>Chicken dance</sub></td>
    <td align="center"><img src="hm_ddp/docs/gifs/g1_mop.gif" width="260" alt="Mop the floor"><br><sub>Mop the floor</sub></td>
    <td align="center"><img src="hm_ddp/docs/gifs/g1_broom.gif" width="260" alt="Push a broom"><br><sub>Push a broom</sub></td>
  </tr>
  <tr>
    <td align="center"><img src="hm_ddp/docs/gifs/g1_traffic.gif" width="260" alt="Direct traffic"><br><sub>Direct traffic</sub></td>
    <td align="center"><img src="hm_ddp/docs/gifs/g1_salsa.gif" width="260" alt="Salsa"><br><sub>Salsa, at 80 % speed</sub></td>
    <td align="center"><img src="hm_ddp/docs/gifs/g1_taichi.gif" width="260" alt="Tai chi"><br><sub>Tai chi</sub></td>
  </tr>
  <tr>
    <td align="center"><img src="hm_ddp/docs/gifs/g1_stretch.gif" width="260" alt="Stretching"><br><sub>Stretching, at 80 % speed</sub></td>
    <td align="center"><img src="hm_ddp/docs/gifs/g1_archery.gif" width="260" alt="Bow and arrow"><br><sub>Bow and arrow</sub></td>
    <td align="center"><img src="hm_ddp/docs/gifs/g1_frisbee.gif" width="260" alt="Throw a frisbee"><br><sub>Throw a frisbee, at 80 % speed</sub></td>
  </tr>
  <tr>
    <td align="center"><img src="hm_ddp/docs/gifs/g1_violin.gif" width="260" alt="Play the violin"><br><sub>Play the violin</sub></td>
    <td align="center"><img src="hm_ddp/docs/gifs/g1_drums.gif" width="260" alt="Play the drums"><br><sub>Play the drums</sub></td>
    <td align="center"><img src="hm_ddp/docs/gifs/g1_bird.gif" width="260" alt="Bird"><br><sub>Bird</sub></td>
  </tr>
  <tr>
    <td align="center"><img src="hm_ddp/docs/gifs/g1_rake.gif" width="260" alt="Rake"><br><sub>Rake, at 60 % speed</sub></td>
    <td align="center"><img src="hm_ddp/docs/gifs/g1_fishing.gif" width="260" alt="Fishing"><br><sub>Fishing</sub></td>
    <td align="center"><img src="hm_ddp/docs/gifs/g1_weights.gif" width="260" alt="Lift weights"><br><sub>Lift weights</sub></td>
  </tr>
  <tr>
    <td align="center"><img src="hm_ddp/docs/gifs/g1_flex.gif" width="260" alt="Flex the muscles"><br><sub>Flex the muscles</sub></td>
    <td align="center"><img src="hm_ddp/docs/gifs/g1_dig.gif" width="260" alt="Dig"><br><sub>Dig</sub></td>
    <td align="center"><img src="hm_ddp/docs/gifs/g1_chop.gif" width="260" alt="Chopping wood"><br><sub>Chopping wood</sub></td>
  </tr>
  <tr>
    <td align="center"><img src="hm_ddp/docs/gifs/g1_salsa2.gif" width="260" alt="Salsa, second motion"><br><sub>Salsa, second motion</sub></td>
    <td align="center"><img src="hm_ddp/docs/gifs/g1_swat.gif" width="260" alt="Swatting at a bug"><br><sub>Swatting at a bug</sub></td>
    <td align="center"><img src="hm_ddp/docs/gifs/g1_whirl.gif" width="260" alt="Whirl"><br><sub>Whirl</sub></td>
  </tr>
</table>

```sh
uv run python -m hm_ddp.examples.optimize.retarget twist --video twist.mp4
uv run python -m hm_ddp.examples.optimize.retarget lambada --video lambada.mp4
uv run python -m hm_ddp.examples.optimize.retarget reach_down --push 0 20
uv run python -m hm_ddp.examples.optimize.retarget --bvh other.bvh --from 2 --to 5  # and --steps if the feet move
```

The 33 evaluated clips come from the CMU motion capture database
(`examples/assets/cmu_mocap`, free to use). The code is in `examples/optimize/retarget.py`:

1. **Fit.** Inverse kinematics matches G1 to the person frame by frame: the directions of the
   trunk, pelvis and arms, the height of the hips scaled to G1, both feet in place, the
   centre of mass over the feet, and arms and legs that do
   not touch. It ignores forces. Clips are eased in and out of rest.
   For the clips with steps, it first reads from the recording when and where each foot stands. The feet
   stay flat in these places, and the centre of mass moves over the standing foot in time.
2. **Plan.** One solve of the whole motion, started from the fit itself, turns it into one that the dynamics
   allow, within the torque, joint and self-collision limits. It relies on 80 % of the friction. The fit
   breaks the dynamics, so the solver starts with one phase per 5 time steps (50 ms) and joins the phases as
   it closes the gaps between them. All clips use the same settings.
3. **Perform.** The simulated robot, with stiffer contacts and dry joint friction, follows the
   plan with MPC using a 0.4 s horizon renewed every 20 ms. An update takes about 14 ms on an 18-core Mac; this is separate from the shared-Linux planning sweep below.

| Clip | Length | Speed | Cost | Planning | Solution (RMS) | Solution (largest) | MPC (RMS) | MPC (largest) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `squat` | 3.9 s | 100 % | 0.222 | 18 s | 0.5 deg | 5 deg | 1.0 deg | 6 deg |
| `reach_down` | 3.4 s | 100 % | 0.402 | 119 s | 0.9 deg | 15 deg | 1.7 deg | 19 deg |
| `twist` | 4.3 s | 100 % | 0.147 | 117 s | 0.6 deg | 3 deg | 0.9 deg | 7 deg |
| `scoop` | 3.3 s | 100 % | 0.271 | 100 s | 1.0 deg | 7 deg | 1.7 deg | 10 deg |
| `wash` | 4.5 s | 100 % | 0.175 | 43 s | 0.6 deg | 5 deg | 3.9 deg | 51 deg |
| `lambada` | 7.6 s | 100 % | 0.345 | 223 s | 0.7 deg | 11 deg | 1.4 deg | 29 deg |
| `charleston` | 4.0 s | 100 % | 0.932 | 253 s | 2.1 deg | 13 deg | 2.5 deg | 17 deg |
| `walk` | 5.7 s | 100 % | 0.263 | 62 s | 0.8 deg | 7 deg | 1.3 deg | 9 deg |
| `boxing` | 4.0 s | 100 % | 0.662 | 71 s | 1.5 deg | 13 deg | 2.3 deg | 19 deg |
| `balance` | 11.2 s | 80 % | 1.818 | 313 s | 1.0 deg | 6 deg | 1.4 deg | 9 deg |
| `sweep` | 5.5 s | 100 % | 0.254 | 71 s | 0.7 deg | 6 deg | 1.3 deg | 9 deg |
| `signals` | 5.5 s | 100 % | 0.270 | 5 s | 0.5 deg | 2 deg | 1.2 deg | 9 deg |
| `chicken` | 5.9 s | 100 % | 0.199 | 95 s | 0.5 deg | 4 deg | 1.5 deg | 13 deg |
| `mop` | 5.5 s | 100 % | 0.269 | 56 s | 0.8 deg | 4 deg | 2.8 deg | 40 deg |
| `broom` | 7.0 s | 100 % | 0.251 | 88 s | 0.6 deg | 5 deg | 1.4 deg | 15 deg |
| `traffic` | 6.5 s | 100 % | 0.821 | 246 s | 1.1 deg | 12 deg | 3.3 deg | 36 deg |
| `salsa` | 4.9 s | 80 % | 0.379 | 37 s | 1.0 deg | 8 deg | 1.6 deg | 14 deg |
| `taichi` | 10.5 s | 100 % | 0.419 | 146 s | 0.5 deg | 3 deg | 1.0 deg | 7 deg |
| `stretch` | 11.1 s | 80 % | 0.927 | 111 s | 0.8 deg | 8 deg | 2.5 deg | 32 deg |
| `archery` | 5.2 s | 100 % | 0.267 | 80 s | 0.7 deg | 8 deg | 1.5 deg | 16 deg |
| `frisbee` | 5.9 s | 80 % | 0.371 | 174 s | 0.8 deg | 8 deg | 2.2 deg | 24 deg |
| `violin` | 6.0 s | 100 % | 0.239 | 28 s | 0.5 deg | 3 deg | 1.3 deg | 9 deg |
| `drums` | 6.2 s | 100 % | 0.360 | 191 s | 0.6 deg | 6 deg | 2.0 deg | 20 deg |
| `bird` | 6.5 s | 100 % | 0.811 | 82 s | 1.2 deg | 11 deg | 1.5 deg | 16 deg |
| `rake` | 9.7 s | 60 % | 0.910 | 357 s | 0.9 deg | 7 deg | 1.5 deg | 8 deg |
| `fishing` | 5.7 s | 100 % | 0.342 | 66 s | 0.6 deg | 6 deg | 1.5 deg | 21 deg |
| `weights` | 9.0 s | 100 % | 0.299 | 59 s | 0.4 deg | 6 deg | 2.4 deg | 26 deg |
| `flex` | 7.2 s | 100 % | 0.347 | 118 s | 0.8 deg | 9 deg | 1.7 deg | 15 deg |
| `dig` | 7.0 s | 100 % | 1.399 | 48 s | 1.2 deg | 9 deg | 1.9 deg | 28 deg |
| `chop` | 5.0 s | 100 % | 0.731 | 68 s | 1.4 deg | 20 deg | 2.1 deg | 26 deg |
| `salsa2` | 4.5 s | 100 % | 0.616 | 182 s | 1.8 deg | 10 deg | 2.7 deg | 42 deg |
| `swat` | 6.5 s | 100 % | 1.053 | 190 s | 1.4 deg | 9 deg | 2.5 deg | 21 deg |
| `whirl` | 4.5 s | 100 % | 0.414 | 157 s | 1.2 deg | 8 deg | 1.7 deg | 10 deg |

All 33 clips have a solution, 28 of them at full speed (`chop`, `salsa2` and `whirl` use the softer `gradual` planning
floor, the same 2 cm floor used for the forward flip). The errors are joint errors to the fit. Without added planning
delay (and also at a 20 ms delay, within the 20 ms replanning cycle), MPC completes all 33 clips without pushes. With
a 30 ms delay (which misses the next 20 ms cycle), it falls in `twist`, `charleston` and `dig`, and `boxing` ends 35 cm
from the plan. Each clip was tried at 100, 80 and 60 % speed, and the table shows the highest speed with a solution.
This was on a Linux PC that other programs also used, so the times are approximate.

One more clip has no solution at any of these speeds: a golf swing (`64_01`), where the person pivots on the right heel
while the fit keeps both feet flat.

<details>
<summary><b>Notes and limits</b></summary>

- The skeleton in the videos shows the recorded joints, scaled to the size of the robot: blue is
  the person's left side and orange the right.
- The reported CMU fits keep stance feet flat and retain support. Flight is demonstrated separately with LAFAN1 below. In the solutions they slide
  by 1.6 cm at most. The robot has no tools: `wash` has no window and `mop` no mop.
- `scoop` starts with the left wrist pressed up to 5 mm into the hip.
- G1's ankles roll by only 15 degrees, so steps to the side shrink where they are too wide: in
  `lambada`, to 40 % of the person's (scaled to G1). Steps forward keep their length. G1 also holds
  its arms further from the body than the dancers do.
- Contact trajectories and delayed MPC can be sensitive to numerical changes; the reported delay conditions are part of the result.
- `balance` is played forward and then backward, because the recording ends on one leg.
- The footholds of a clip are fixed: unlike in walking under MPC, G1 takes no extra steps after a push.
- The fit matches directions, not places, so hands do not reach the same points as the person's:
  in `reach_down`, G1's hand stops 16 cm above the floor.
- With contacts the solver rarely meets its strict stopping test. The tracking planner accepts a refinement round when path violation and dynamic defects are below 1e-6 and uses the configured cost-improvement rule to stop refinement; feasibility is not a proof of optimality.

</details>

### Where the reference motions come from

The CMU tracking clips and the side-flip reference are from the [CMU Graphics Lab Motion Capture Database](https://mocap.cs.cmu.edu),
in [Bruce Hahne's BVH conversion](https://github.com/una-dinosauria/cmu-mocap). The files are in
`examples/assets/cmu_mocap`, unmodified. "CMU's description" is that of the whole recording.

| Clip | Recording (subject_trial) | CMU's description | Part used |
| --- | --- | --- | --- |
| `squat` | [13_29](https://mocap.cs.cmu.edu/search.php?subjectnumber=13) | jumping jacks, side twists, bend over, squats | 31.4–34.8 s |
| `reach_down` | [13_29](https://mocap.cs.cmu.edu/search.php?subjectnumber=13) | jumping jacks, side twists, bend over, squats | 15.2–18.1 s |
| `twist` | [13_29](https://mocap.cs.cmu.edu/search.php?subjectnumber=13) | jumping jacks, side twists, bend over, squats | 4.0–7.8 s |
| `scoop` | [02_06](https://mocap.cs.cmu.edu/search.php?subjectnumber=2) | bend over, scoop up, rise, lift arm | 8.4–11.2 s |
| `wash` | [14_10](https://mocap.cs.cmu.edu/search.php?subjectnumber=14) | wash windows | 17.0–21.0 s |
| `lambada` | [55_02](https://mocap.cs.cmu.edu/search.php?subjectnumber=55) | lambada dance | 9.85–17.0 s |
| `charleston` | [93_03](https://mocap.cs.cmu.edu/search.php?subjectnumber=93) | charleston_01 | 0.1–3.65 s |
| `signals` | [29_02](https://mocap.cs.cmu.edu/search.php?subjectnumber=29) | basketball signals | 0.8–5.8 s |
| `balance` | [49_19](https://mocap.cs.cmu.edu/search.php?subjectnumber=49) | balance on one leg, outstretched arms | 0.9–5.0 s |
| `boxing` | [13_18](https://mocap.cs.cmu.edu/search.php?subjectnumber=13) | boxing | 1.3–4.8 s |
| `walk` | [41_02](https://mocap.cs.cmu.edu/search.php?subjectnumber=41) | navigate - walk forward, backward, sideways, on a diagonal | 0.3–5.5 s |
| `sweep` | [13_23](https://mocap.cs.cmu.edu/search.php?subjectnumber=13) | sweep floor | 9.0–14.0 s |
| `chicken` | [18_15](https://mocap.cs.cmu.edu/search.php?subjectnumber=18) | chicken dance (2 subjects - subject A) | 0.8–6.2 s |
| `dig` | [79_04](https://mocap.cs.cmu.edu/search.php?subjectnumber=79) | digging | 0.5–7.0 s |
| `mop` | [14_13](https://mocap.cs.cmu.edu/search.php?subjectnumber=14) | mop floor | 4.0–9.0 s |
| `broom` | [80_19](https://mocap.cs.cmu.edu/search.php?subjectnumber=80) | pushing broom | 0.5–7.0 s |
| `traffic` | [13_26](https://mocap.cs.cmu.edu/search.php?subjectnumber=13) | direct traffic, wave | 10.0–16.0 s |
| `salsa` | [60_01](https://mocap.cs.cmu.edu/search.php?subjectnumber=60) | salsa dance | 0.5–4.0 s |
| `salsa2` | [61_05](https://mocap.cs.cmu.edu/search.php?subjectnumber=61) | salsa dance | 0.5–4.5 s |
| `chop` | [79_01](https://mocap.cs.cmu.edu/search.php?subjectnumber=79) | chopping wood | 0.2–4.7 s |
| `swat` | [76_05](https://mocap.cs.cmu.edu/search.php?subjectnumber=76) | swatting at pesky bug | 0.5–6.5 s |
| `taichi` | [12_04](https://mocap.cs.cmu.edu/search.php?subjectnumber=12) | tai chi | 20.0–30.0 s |
| `stretch` | [42_01](https://mocap.cs.cmu.edu/search.php?subjectnumber=42) | stretch - rotate head, shoulders, arms, legs | 0.5–9.0 s |
| `archery` | [79_86](https://mocap.cs.cmu.edu/search.php?subjectnumber=79) | shooting bow and arrow | 0.5–5.2 s |
| `frisbee` | [79_92](https://mocap.cs.cmu.edu/search.php?subjectnumber=79) | frisbee | 0.5–4.8 s |
| `violin` | [79_17](https://mocap.cs.cmu.edu/search.php?subjectnumber=79) | playing violin | 0.5–6.0 s |
| `drums` | [79_18](https://mocap.cs.cmu.edu/search.php?subjectnumber=79) | playing drums | 0.5–6.2 s |
| `bird` | [79_58](https://mocap.cs.cmu.edu/search.php?subjectnumber=79) | bird | 0.5–6.5 s |
| `rake` | [79_87](https://mocap.cs.cmu.edu/search.php?subjectnumber=79) | raking | 0.5–6.0 s |
| `fishing` | [79_34](https://mocap.cs.cmu.edu/search.php?subjectnumber=79) | fishing | 0.5–5.7 s |
| `weights` | [79_93](https://mocap.cs.cmu.edu/search.php?subjectnumber=79) | weight lifting | 0.5–9.0 s |
| `flex` | [79_94](https://mocap.cs.cmu.edu/search.php?subjectnumber=79) | flexing | 0.5–7.2 s |
| `whirl` | [55_01](https://mocap.cs.cmu.edu/search.php?subjectnumber=55) | whirl | 0.5–4.5 s |
| `sideflip` | [90_08](https://mocap.cs.cmu.edu/search.php?subjectnumber=90) | side flip | 1.25–2.45 s |

CMU allows any use of the data and asks for this note: the data used in this project was obtained from
mocap.cs.cmu.edu. The database was created with funding from NSF EIA-0196217.

The backflip and forward flip start from sketches in `backflip.py`. The additional LAFAN1 references are listed below.

## Additional LAFAN1 demonstrations

Twelve clips from [Ubisoft LAFAN1](https://github.com/ubisoft/ubisoft-laforge-animation-dataset) extend the examples to a second skeleton convention and genuine flight. The BVH reader maps centimetres, local joint axes and joint names to the fitting convention. These demonstrations use the softer planning floor and no helper forces; the forward jump reaches about 29 cm foot clearance.

The [website](https://yunxitang.github.io/hm-ddp/#lafan1) shows both optimized plans and MPC execution. These are supplementary demonstrations, without the per-clip timing, joint-error statistics, repeated trials or latency sweep reported for CMU. Push and stumble reproduce recorded reactions; obstacle reproduces a recorded step-over. They do not test newly applied disturbances or newly placed obstacles.

| Motion | Recording | Speed |
| --- | --- | --- |
| Forward jump | `jumps1_subject1` | 100% |
| Sports kick and turn | `fightAndSports1_subject1` | 100% |
| Fighting stance and strike | `fight1_subject5` | 100% |
| High leg lift | `multipleActions1_subject1` | 100% |
| Dance 1 | `dance1_subject1` | 100% |
| Dance 2 | `dance2_subject1` | 100% |
| Aiming | `aiming1_subject1` | 100% |
| Walk and turn | `walk3_subject1` | 100% |
| Push and step recovery | `push1_subject2` | 100% |
| Stumble recovery | `pushAndStumble1_subject2` | 90% |
| Step over an obstacle | `obstacles1_subject1` | 80% |
| Jog and stop | `sprint1_subject2` | 80% |

LAFAN1 is distributed under CC BY-NC-ND 4.0; consult its terms before using the recordings.

## Supporting planning tasks

These examples exercise the same optimization machinery beyond recorded humanoid tracking. Contact sketches and task constraints are supplied as described below.

## Classic control

<table>
  <tr>
    <td align="center"><img src="hm_ddp/docs/gifs/acrobot.gif" width="260" alt="Acrobot swing-up"><br><sub>Acrobot swing-up</sub></td>
    <td align="center"><img src="hm_ddp/docs/gifs/cart_double_pendulum.gif" width="260" alt="Double pendulum on a cart"><br><sub>Double pendulum on a cart</sub></td>
  </tr>
</table>

| System | States, inputs, steps | Task | Cost | Iterations |
| --- | --- | --- | --- | --- |
| `acrobot` | 4, 1, 500 | swing up, torque limit | 1.0137 | 201 |
| `cart_double_pendulum` | 6, 1, 300 | swing up on a short track | 0.7396 | 178 |

## Flight

<table>
  <tr>
    <td align="center"><img src="hm_ddp/docs/gifs/planar_quadrotor.gif" width="260" alt="Planar quadrotor"><br><sub>Planar quadrotor</sub></td>
    <td align="center"><img src="hm_ddp/docs/gifs/quadrotor3d.gif" width="260" alt="3D quadrotor through pillars and balls"><br><sub>3D quadrotor through pillars and balls</sub></td>
  </tr>
</table>

| System | States, inputs, steps | Task | Cost | Iterations |
| --- | --- | --- | --- | --- |
| `quadrotor3d` | 12, 4, 300 | fly through pillars and floating balls, turn 180 degrees | 2.1054 | 208 |

The planar quadrotor is a separate example: `uv run python -m hm_ddp.examples.optimize.planar_quadrotor`.

## Manipulation

<table>
  <tr>
    <td align="center"><img src="hm_ddp/docs/gifs/ur5e.gif" width="260" alt="UR5e reaches around a ball"><br><sub>UR5e reaches around a ball</sub></td>
    <td align="center"><img src="hm_ddp/docs/gifs/mobile_manipulator.gif" width="260" alt="TidyBot carries a cup to a table"><br><sub>TidyBot carries a cup to a table</sub></td>
  </tr>
</table>

| System | States, inputs, steps | Task | Cost | Iterations |
| --- | --- | --- | --- | --- |
| `ur5e` | 12, 6, 200 | UR5e reaches a point around a ball, tool down at the end | 0.1993 | 51 |
| `mobile_manipulator` | 20, 10, 300 | TidyBot carries a cup to another table | 0.3316 | 240 |

The arm is Universal Robots' UR5e from MuJoCo Menagerie
(`examples/assets/universal_robots_ur5e`; BSD-3-Clause), with its real masses, joint limits,
torque limits (150 N m, and 28 N m at the wrist) and speed limit (180 degrees per second).
It is driven by joint torques, not by Menagerie's position controllers. The direct path
would go through the ball; the solver finds one that clears it by about 1 cm in 2 s. The
solver only checks points on the forearm and wrist against the ball. A test checks the real
shapes against the ball, the floor and each other.

The mobile manipulator is Stanford's TidyBot from MuJoCo Menagerie
(`examples/assets/stanford_tidybot`; MIT, with BSD-licensed arm and gripper): a base that
drives in any direction and a 7-joint arm. It takes a cup from one table, passes between two
posts and holds the cup 1 cm above the middle of a higher and wider table, all in 6 s. The
cup stays within 3 degrees of upright. Only the final position of the cup is given, so the
solver chooses where the base stops and how the arm lifts and reaches.

<details>
<summary><b>What the TidyBot example leaves out</b></summary>

- The solver sees the base as a circle and the arm as a few points. A test checks the real
  meshes and the cup against the tables and posts; the closest they get is about 2 mm, at
  the table's edge. The solver does not check the robot
  against itself, but in this motion the forearm and wrist stay 24 cm from the base and shoulder.
- The cup is fixed to the hand: there is no grasping, and no contact or friction at all.
- The model has no torque limits for the base and no speed limits. The limits used
  for the base (150 N, 60 N m, 1 m/s) are assumptions.
- The base and arm are driven by forces and torques, not by Menagerie's position controllers.

</details>

## Quadruped: ANYmal C

<table>
  <tr>
    <td align="center"><img src="hm_ddp/docs/gifs/quadruped.gif" width="260" alt="Stand up and twist"><br><sub>Stand up and twist</sub></td>
    <td align="center"><img src="hm_ddp/docs/gifs/quadruped_trot.gif" width="260" alt="Trot, one long plan"><br><sub>Trot, one long plan</sub></td>
    <td align="center"><img src="hm_ddp/docs/gifs/quadruped_trot_mpc.gif" width="260" alt="Blender render of ANYmal tracking a trot under MPC"><br><sub>Trot under MPC, without an added push</sub></td>
  </tr>
</table>

| System | States, inputs, steps | Task | Cost | Iterations |
| --- | --- | --- | --- | --- |
| `quadruped` | 36, 12, 100 | ANYmal C stands up and twists, all feet on the ground | 0.1494 | 42 |
| `quadruped_trot` | 36, 12, 256 | ANYmal C trots 1.2 m, from standing to standing | 0.2423 | 83 |

The four-legged robot is ANYmal C from MuJoCo Menagerie (`examples/assets/anymal_c`, BSD-3-Clause),
with torque motors, contacts only at the feet and simplified friction, see `anymal()`.

For the trot, the gait timing, footholds and trunk speed are given as a kinematic sketch
(`trot_sketch`). It serves as the guess and as the reference in the cost, passed as a
trajectory in `Problem.xf`. The torques, contact forces and actual motion are optimized.

Loaded feet creep about 15 cm in total, because MuJoCo's friction is soft. `--impratio 30 100`
solves again with stiffer friction, starting from the solution: the feet then creep 6 to 10 cm,
and the cost falls to 0.2345. This takes about five times as long as the first solve, but starting with
the stiff friction takes longer still.

### Trot under MPC

[Original 40 N s push recording](hm_ddp/docs/gifs/mpc_trot.gif). The Blender preview above shows ordinary plan tracking; the push-recovery results below are a separate evaluation.

```sh
uv run python -m hm_ddp.examples.optimize.mpc_trot --push 0 40 --video videos/hm_ilqr/mpc_trot.mp4
```

This trots ANYmal C with a 0.4 s window, replanning every 20 ms. The robot is simulated
at a 2 ms step instead of the 10 ms of the plans, and each plan takes effect one period
after its measurement. On an 18-core Mac a plan takes about 5 ms (8 ms at most) with nothing
else running.
In simulation, over a 1.2 m trot with pushes in 4 directions at 2 times:

| Push on the trunk [N s] | 40 | 60 | 80 | 100 |
| --- | --- | --- | --- | --- |
| Recovered | 8 / 8 | 7 / 8 | 2 / 8 | 0 / 8 |

It also reached the goal with 10 kg of extra trunk mass, or a friction coefficient of
0.35 instead of 0.8, neither known to the planner. The state is assumed to be measured
perfectly, and the step schedule stays fixed.

## Humanoid walking: Unitree G1

<p align="center"><img src="hm_ddp/docs/gifs/g1_steps_mpc.gif" width="480" alt="Blender render of G1 executing an eight-step walking plan under MPC"><br><sub>Eight-step walking plan executed with MPC, without added pushes</sub></p>

Original simulation recordings: [40 N s push recovery](hm_ddp/docs/gifs/g1_mpc.gif) and [noise, payload, reduced friction and motor strength with a 20 N s push](hm_ddp/docs/gifs/g1_errors.gif). These disturbance tests are separate from the Blender preview above.

```sh
uv run python -m hm_ddp.examples.optimize.humanoid --push 0 40 --video videos/hm_ilqr/g1_mpc.mp4
```

G1 has 29 motors, 70 state dimensions and four contact points per foot. It walks 1.75 m
in 8 steps under MPC, with a 0.4 s window and a new plan every 20 ms. On an 18-core Mac a
plan takes about 14 ms. The simulation uses the measured planning times: the robot follows
the old plan until the new one is ready. With nothing else running, 9 of 8401 plans were
late in the 32 walks with pushes below. A busy computer makes plans late, and that matters:
in a test before self-collision was added, with 40 N s pushes, 10 of 16 walks stayed up
when every plan took 30 ms, and 5 of 16 at 40 ms.

<details>
<summary><b>How the walking works, and results with pushes</b></summary>

- **Footholds.** At every plan, the linear inverted pendulum predicts where the capture
  point will be when the swing foot lands, and the foothold moves to match it. If the
  robot ends up off balance or away from the goal, it adds steps. Step times are fixed.
  `--fixed` keeps the planned footholds instead. The code is in `examples/optimize/stepping.py`.
- **Self-collision.** On the simulated robot, the legs and forearms collide with each other.
  The planner keeps 2 cm between the two legs, and between each forearm or hand and the
  thigh on its side, using capsules (`examples/optimize/limbs.py`). The constraint has no effect
  beyond 6 cm. In the walks below, limbs still pressed into each other by more than 3 mm
  in 4 of 32, by up to 11 mm; without the constraint it was 8 of 32 and 28 mm. Contacts between the arms and the trunk are not modelled.
- **Sketch.** The first timing and footholds are given. The sway of the centre of mass comes
  from a linear inverted pendulum, and inverse kinematics gives the legs. The optimizer
  finds the torques, contact forces and the motion of the whole body.
- **Two models.** The planner uses softened contacts and joint damping. The simulated
  robot keeps Menagerie's contact stiffness and dry joint friction, at a 2 ms step.
- **Pushes.** Over a 4-step walk, with 8 directions and 4 times, 16 pushes per size:

  | Push | Fixed footholds | Adaptive footholds |
  | --- | --- | --- |
  | 40 N s | 4 of 16 stay up | 14 of 16 stay up |
  | 55 N s | 0 of 16 | 11 of 16 |

  The fixed footholds were tested without self-collision and without late plans.
  55 N s is about the limit: small numerical changes gave 9 to 13 of 16. Of the 25
  recovered walks, 22 stopped within 2 cm of the goal; the other 3 were still stepping
  when the test ended at 8 s.

</details>

### Errors the planner does not know about

```sh
uv run python -m hm_ddp.examples.optimize.humanoid --push 0 20 --noise 1 --payload 3 --floor 0.6 \
    --strength 0.9 --video videos/hm_ilqr/g1_errors.mp4
```

The controller can get a noisy state estimate that drifts, and the simulated robot can
have a payload, less floor friction and weaker motors (`examples/optimize/uncertainty.py`; the
noise sizes are estimates, not measured on a G1). Of these, only friction matters much:
with pushes of 40 N s, twice the usual noise, 10 kg of payload or 15 % weaker motors
changed little. The planner therefore relies on only 60 % of the friction (`--grip`) and
takes shorter catching steps, since a far foot pushes at a flat angle and slips. For 16
pushes of 40 N s that were not used for tuning, with planning times ignored:

| | Full grip assumed | 60 % assumed |
| --- | --- | --- |
| Normal floor | 14 of 16 stay up | 15 of 16 stay up |
| 60 % of the friction | 6 of 16 | 11 of 16 |
| Noise, 3 kg, 60 % friction, 90 % torque | 5 of 16 | 10 of 16 |

With the measured planning times it was 15 of 16 on the normal floor, but only 7 of 16 with
all the errors, where 100 of 4084 plans were late. With all the errors and weaker pushes,
again with planning times ignored, 14 of 16 walks stay up at 10 N s, 15 at 20 N s and 11
at 30 N s.

<details>
<summary><b>More results and limits</b></summary>

The price is a slower return to the goal, and noise causes extra steps. A hard push can
also turn into a run: one of the 15 walks was still 1.4 m from its goal after 38 steps.
With 40 to 45 % of the friction, no 40 N s push was survived in the first tests.

Robustness also depends on the settings. With the very soft contacts tried first, or the full
feedback gains, the robot often fell even without a push.

`--plan` solves the whole motion at once instead. The solution has no gaps, keeps all limits and ends
with the pelvis within 1e-6 of its goal pose. It is slow: one run took over 9 minutes. `both g1_steps`
saves it and lets MPC follow it.

The robot is from MuJoCo Menagerie (`examples/assets/unitree_g1`, BSD-3-Clause).

</details>

## Backflip: Unitree G1

<p align="center"><img src="hm_ddp/docs/gifs/g1_backflip.gif" width="360" alt="G1 does a backflip"></p>

```sh
uv run python -m hm_ddp.examples.optimize.backflip --video backflip.mp4
uv run python -m hm_ddp.examples.optimize.backflip --rise 3.0  # a faster take-off
uv run python -m hm_ddp.examples.both g1_backflip  # the solution and an MPC run that follows it
```

A trajectory optimization over 2.7 s. It starts from a sketch: poses from inverse kinematics for a
crouch, a push-off, a tuck in ballistic flight and a landing. The sketch breaks the laws of motion, and
the final procedure uses three continuation stages:

1. The solver gets temporary helper forces on the pelvis and looser torque limits, and both fade out over 13
   short solves. The force of the floor builds up over 2 cm from almost nothing (`gradual` floor).
   **Only the three G1 flips use these temporary helper forces**; no other task in this repository uses helper forces,
   and the final solved flip has none (only G1's 29 joint motors).
2. It solves without help, with the contact pattern kept as in the ANYmal walk above.
3. MPC follows this flip on the planning floor of the other G1 examples (3 mm). That run has no gaps, and a
   solve of the whole motion starts from it. Both are repeated once, which lowers the cost.

- G1 turns 360 degrees, is in the air for 0.6 s, lands on its feet and stands still. There are no gaps,
  and torques (35 N m at the ankles and the lower waist, as Unitree gives them), joint angles, joint
  speeds and the distances between the limbs keep their limits. It takes about 4 minutes with 10 threads.
- As with the motion tracking clips, the strict stopping test is not met: the flip is valid, but a
  cheaper one may exist. Its cost is 0.33, and 0.11 on the more gradual floor.
- The feet sink in by 1 mm in the median and by 35 mm for a moment at the landing.
- The torques alone repeat the motion exactly only in the solver's own simulation. Plain `mj_step`
  starts its contact solver differently, and the tiny differences grow during the flip. With the
  feedback gains of the solution it stays within 2e-4.
- As an extra, MPC follows the solution on the stiff floor of the simulated robot and lands, with
  assumed planning times of 20 and of 30 ms. Its joints are up to 0.84 rad off on the way.
  It was not tested with pushes or model errors.

## Forward and side flip: Unitree G1

<table>
  <tr>
    <td align="center"><img src="hm_ddp/docs/gifs/g1_frontflip.gif" width="360" alt="G1 does a forward flip"><br><sub>Forward flip</sub></td>
    <td align="center"><img src="hm_ddp/docs/gifs/g1_sideflip.gif" width="360" alt="G1 does a side flip next to the recorded person"><br><sub>Side flip, next to the recorded person</sub></td>
  </tr>
</table>

```sh
uv run python -m hm_ddp.examples.optimize.flips frontflip --video frontflip.mp4
uv run python -m hm_ddp.examples.optimize.flips sideflip --video sideflip.mp4
uv run python -m hm_ddp.examples.both g1_frontflip g1_sideflip  # the solutions and the MPC runs
```

Both go through the three stages of the backflip. Only the sketches differ (`examples/optimize/flips.py`):

- **Forward flip.** The sketch of the backflip, played backward. We found no free forward flip among the
  acrobatic recordings of the CMU database: the forward ones use the hands or roll on the floor.
- **Side flip.** Recording 90_08: the person pushes off with one leg, does not touch the floor with the hands, and
  lands on both feet. The trunk, arms and legs of the sketch point in the recorded directions. The hop before the
  flip is left out, and G1 stays in the air for about 0.5 s, twice as long as the person.

Both solutions have no gaps, keep the same limits as the backflip and end standing. They take 5 to 9 minutes
with about 10 threads. MPC lands both in simulation with an assumed planning time of 30 ms.

The final sketches use 3.0 m/s for the forward flip and 2.4 m/s for the side flip. Like the backflip, the feasible results do not meet the strict stopping test.

The forward flip stays on the softer (`gradual`) planning floor, where it converges cleanly without the final
MPC-based stiffening stage. The backflip and the side flip are solved on the usual planning floor.
Like the backflip, both use temporary pelvis helper forces only in stage 1 (faded out to zero before the final solve).

Tasks that need a random search or RL to find contacts (Sharpa hand, Push-T, DexRetargetBench, and walking without a step schedule) are kept on the `manipulation` branch.

## Implementation reference

## Solution and MPC run of each task

```sh
uv run python -m hm_ddp.examples.both --list
uv run python -m hm_ddp.examples.both acrobot g1_squat
```

`both` solves a task, lets MPC execute the solution in a finer simulation, and saves both:
`results/hm_ilqr/TASK_opt.npz` and `videos/hm_ilqr/TASK_opt.mp4` for the solved trajectory, and the same with `_mpc`
for the execution. The files hold the states, the controls, the time step and, where the solver returns
them, the feedback gains.

- The solutions have been checked apart from the solver: every step follows from the one before
  (within 8e-9), and all limits hold (within 7e-7).
- MPC completes all 45 tasks (without added planning delay; the four motion tracking clips `twist`, `charleston`,
  `dig` and `boxing` also pass at 20 ms, within the 20 ms replanning cycle).
- The small systems and ANYmal go on for 1 s after the end, to show that they stay there.
- The solutions of the motion tracking clips start from the fitted recording, see `plan` in `retarget.py`.
  Their `_opt` videos, and that of the side flip, show the recorded person (CMU) next to G1.

## Method

Each outer iteration minimizes the cost plus an *augmented barrier* penalty with
multiple-shooting iLQR, updates the multipliers, and shrinks `tau`. The penalty is
a relaxed log barrier shifted and scaled by the multipliers, so it is also an
augmented Lagrangian. See `src/hm_ddp/penalty.py` for the formula, and
[docs/algorithm.md](hm_ddp/docs/algorithm.md) for a full description of the algorithm.

Each inner iteration:

1. linearizes all time steps in one batch (central differences),
2. runs the backward pass, including the gaps between phases,
3. gets every phase start from a linear rollout, so gaps shrink by `1 - alpha`,
4. simulates all phases in one batch, trying the full step first and the smaller
   steps together only if it fails, and
5. picks a step by cost, penalty and the predicted cost of closing the remaining
   gaps, `p . g + 5 g' Vxx g`, from the value function of the backward pass.

If the steps stall, the phases are merged: the solution is simulated from `x0` with
its feedback gains, which closes all gaps, and the solve continues with one phase.
If the motion strays too far in that simulation, the phases are only joined in pairs, and
the motion is optimized before the next try.
This mostly happens with contacts, whose kinks (touching, sticking and slipping) can
make multiple shooting zigzag forever. Merging is off for float32 backends unless
`Options.merge` is set, because it gives up batching over the phases.

`Options(damping=True)` is another way to deal with those kinks. It keeps a damping weight on the
control step and adapts it to how the last step went, instead of cutting an overlong step down in
every iteration, and it accepts a minimum that lies on a kink (`Result.kinks`). The walk
without a step schedule uses it, together with `Problem(inside=)`, which refuses any step that
leaves a given set, there the contact pattern. See sections 6.7 and 11 of
[docs/algorithm.md](hm_ddp/docs/algorithm.md).

This implementation builds on the existing HM-iLQR framework; it is the computational starting point for the tracking study. Differences from the MATLAB solvers: phases do not wait for each other, gaps are
closed gradually and are part of the line search, input limits are handled by the
penalty instead of clamping, and terminal equalities are enforced.

## Model predictive control

`MPC` (`mpc.py`) follows the reference of a long problem by solving a short window from
the measured state, again and again. Each plan takes one iLQR iteration from the previous
plan, with one phase per time step; the difference between the measured and the planned
state is just a gap that the step closes.

For large systems use `MujocoCPU(model, central=False)`: forward differences halve the
time for the derivatives. `MPC(..., feedback=0.5)` scales the feedback gains between
plans, which helps when the real contacts differ from the planned ones.

Keep one phase per time step (the default). With 10 phases and a plan every 40 ms the
robot fell even without a push.

## Smoothed Jacobians (optional)

At a contact, the exact Jacobians only describe the side that the state is on: before a finger
touches, it has no effect on the object, so the solver has no reason to move it there.
`Smoothed` (`smoothing.py`) wraps any backend and averages its Jacobians over changes of
the state and the control, which also sees the contacts nearby. This is the bundled gradient of
Suh, Pang and Tedrake, [Bundled Gradients through Contact via Randomized
Smoothing](https://arxiv.org/abs/2109.05143) (RA-L 2022).

```python
from hm_ddp import HMDDP, MujocoCPU, Smoothed

dyn = MujocoCPU(model)
smooth = Smoothed(dyn, sigma=(0.05, 0.1, 0.5), decay=0.9)  # positions, velocities, controls
r = HMDDP(smooth, problem).solve(xs, us)
r = HMDDP(dyn, problem).solve(r.xs, r.us)  # then with the exact Jacobians
```

- `method="difference"` (default) takes central differences with the step `sigma`. It costs as
  much as the exact Jacobians and uses no random numbers, but only sees a contact that is closer
  than `sigma` along one direction of the state.
- `method="fit"` fits the Jacobians by least squares to simulated steps from random changes, four
  per direction, at twice that cost. `method="average"` averages the backend's Jacobians at 8
  random changes, at 8 times that cost. These two are the paper's.
- Each linearization multiplies the changes by `decay`; below 0.1 % of `sigma` the Jacobians are
  exact again.
- Only the Jacobians change: the simulation is the backend's, so the result is a motion of the
  simulator. But the solver's step is then not exact for its cost, and it may not converge until
  the changes have decayed. Solve again with the backend itself, as above.

```sh
uv run python -m hm_ddp.examples.optimize.push           # exact: nothing moves
uv run python -m hm_ddp.examples.optimize.push --smooth  # the ball pushes the box to the goal
```

In `examples/optimize/push.py` a ball has to push a box 20 cm and starts 3 cm away from it, with a guess in
which nothing moves. With the exact Jacobians the solver stops at once at a cost of 20.2. With
smoothed ones the box ends at the goal, at a cost of 0.069.

Besides this example it has been tried on the walk without a step schedule, where it gave no clear
gain and is no longer used. It has not been tried on the cube or the other tasks.

## Layout

| File | Contents |
| --- | --- |
| `dynamics.py` | Batched `step` / `linearize` interface and the CPU MuJoCo backend |
| `warp_dynamics.py` | MuJoCo Warp backend, one world per batch row |
| `smoothing.py` | `Smoothed`: Jacobians averaged over random changes of the state (optional) |
| `penalty.py` | The augmented barrier |
| `statespace.py` | State differences for free and ball joints (rotations) |
| `problem.py` | Cost and constraints |
| `riccati.py` | Backward pass and linear rollout, compiled with Numba |
| `solver.py` | `HMDDP`, `Options`, `Result`, and restarts after getting stuck |
| `mpc.py` | `MPC` |
| `examples/optimize/` | Example systems, ANYmal and G1 walking, motion retargeting, the flips of G1, a mobile manipulator, a ball that pushes a box, sensor noise and model errors |
| `examples/both.py` | Saves the solution and the MPC run of each task |
| `examples/video.py` | Video output |
| `tools/blender/` | Blender (Cycles) snapshot renders of the examples ([README](hm_ddp/tools/blender/README.md)) |
| `tools/benchmark_gpu.py` | Times the parts of the solver on a GPU |
| `tools/paper/` | Data and plots for the paper: each `*_data.py` runs examples and saves them, the matching `plot_*.py` draws the figures |
| `docs/algorithm.md` | Description of the algorithm |

## Limitations

- `Result.status == "infeasible"` means that the solver got stuck at an infeasible point from
  the guess and from 12 random changes of it (`Options.restarts`), not that no solution exists.
  `quadrotor3d` no longer needs them. An earlier version of the solver got through a planar case that
  needs a long detour only about half of the time, even with restarts. They also make a hopeless problem take up to 13 times as long.
- The first run takes about 2 s longer while Numba compiles; the result is cached.
- Solutions are local: a restart only follows an infeasible result, not a poor one.
- Models with plugin states or delays are rejected.
- On CUDA, the Warp backend has only run its tests and `tools/benchmark_gpu.py`, on one RTX 4060.
  There, 2,048 worlds of `quadruped` step 5 times as fast as on 32 CPU threads, but the hand with
  the cube steps half as fast.
- With Warp, only the simulation runs on the GPU. States are copied to and from the
  host at every step, and the backward pass runs on the CPU. In the benchmark both cost less
  than the simulation.
- With contacts, solutions depend on the options more than usual: different phase counts
  end in slightly different local optima.
- The solver does not find by itself how to let go and grip again, or which feet step and when;
  tasks that use a random search or RL for that live on the `manipulation` branch. For G1, a
  separate rule moves the footholds, and the step times stay fixed.
- A single plan is not a controller: with only the feedback gains of `quadruped_trot`, a
  5 N s push makes the robot fall or stray. Use `MPC` for that.
- Loaded feet creep because MuJoCo's friction is soft, still by 6 to 10 cm over the 1.2 m trot
  after refining it with `--impratio 30 100`.
- On Warp, contact models need a smaller finite-difference step for positions
  (`eps=(5e-5, 3e-3, 2e-2)`). On Warp's CPU device, `quadruped` gets to the same cost as
  the CPU backend but does not meet the stop test, and `quadruped_trot` did not converge
  within 85 s. `mobile_manipulator`, which has no contacts, converged in about 100 s.
- Solver warm starts are not carried between steps.
- Constraint Jacobians that are not supplied come from finite differences, which is slow for
  constraints that loop over the states, such as those with `SiteKinematics`.

## Learning and optimization

The paper discusses recent learned tracking systems including [HOVER](https://arxiv.org/abs/2410.21229), [ASAP](https://arxiv.org/abs/2502.01143), [BeyondMimic](https://arxiv.org/abs/2508.08241), [SONIC](https://arxiv.org/abs/2511.07820) and [BlinkMimic](https://arxiv.org/abs/2611.16422). Our results motivate including direct optimization alongside learning when a useful reference and model are available.

## Repository and references

| Path | Contents |
| --- | --- |
| [`docs/`](docs/index.html) | Project website, interactive plan/MPC galleries and current paper |
| [`hm_ddp/`](hm_ddp/) | Solver, MPC, task examples, setup and detailed results |
| [`hm_ddp/docs/algorithm.md`](hm_ddp/docs/algorithm.md) | Numerical method and implementation details |

The [current paper](docs/paper.pdf) studies motion tracking. For the original HM-iLQR framework, see:

> Yunxi Tang, Xiangyu Chu, Wanxin Jin and K. W. Samuel Au. 2021. *Inequality Constrained Trajectory Optimization with A Hybrid Multiple-shooting iLQR*. [arXiv:2109.07131](https://arxiv.org/abs/2109.07131).

Recorded motions use the [CMU Graphics Lab Motion Capture Database](https://mocap.cs.cmu.edu) (created with funding from NSF EIA-0196217) and [Ubisoft LAFAN1](https://github.com/ubisoft/ubisoft-laforge-animation-dataset) (CC BY-NC-ND 4.0). See the [recording list and data acknowledgments](#where-the-reference-motions-come-from).
