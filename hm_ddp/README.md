# HM-iLQR

**Constrained multiple-shooting iLQR and MPC on MuJoCo dynamics.** A Python rewrite of the MATLAB
solvers that used to be in `ddp/` (see the git history), with one penalty and one outer loop in
place of their augmented Lagrangian (AL) and relaxed-barrier stages.

| [Part 1: HM-iLQR is enough](#part-1-hm-ilqr-is-enough) | [Part 2: HM-iLQR is not enough](#part-2-hm-ilqr-is-not-enough) | Reference |
| --- | --- | --- |
| [Classic control](#classic-control) | [Turning a cube in the hand](#turning-a-cube-in-the-hand) | [Setup](#setup) |
| [Flight](#flight) | [Moving the grip along a hammer](#moving-the-grip-along-a-hammer) | [Method](#method) |
| [Manipulation](#manipulation) | [Seven objects in the hand](#seven-objects-solved-as-one-motion) | [Model predictive control](#model-predictive-control) |
| [Quadruped: ANYmal C](#quadruped-anymal-c) | [Push-T](#push-t) | [Random search](#random-search) |
| [Humanoid walking: Unitree G1](#humanoid-walking-unitree-g1) | [Repeating a human hand](#repeating-a-human-hand) | [Layout](#layout) |
| [Motion tracking: Unitree G1](#motion-tracking-unitree-g1) | [DexRetargetBench](#dexretargetbench) | [Limitations](#limitations) |
| [Backflip: Unitree G1](#backflip-unitree-g1) | [Walk without a step schedule](#walk-without-a-step-schedule-experimental) | [Solution and MPC run of each task](#solution-and-mpc-run-of-each-task) |
| [Forward and side flip: Unitree G1](#forward-and-side-flip-unitree-g1) | | [Algorithm in detail](docs/algorithm.md), [sources of the motions](#where-the-reference-motions-come-from) |

In the videos, green is the goal, red arrows are pushes, and the skeleton is the recorded person
(blue: left side, orange: right side).
[`both`](#solution-and-mpc-run-of-each-task) makes two videos for each task: `TASK_opt.mp4`, the solved trajectory, and
`TASK_mpc.mp4`, the MPC run. All full videos are in `videos/` and the motions in `results/`, both sorted by method:

| Folder | Method | Content |
|---|---|---|
| `hm_ilqr/` | HM-iLQR alone | All tasks of [part 1](#part-1-hm-ilqr-is-enough) |
| `search_hm_ilqr/` | A search, then HM-iLQR | Push-T, the walk without a step schedule, the Sharpa hand with its cup, and four TACO tasks (pouring, teapot, two bowls, spatula and bowl) |
| `search/` | A search alone | The other six TACO tasks and the ten in-hand motions |
| `hm_ilqr_rl/` | Commands from HM-iLQR, corrected by a learned policy | In-hand motions, `TASK_rl` |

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

# Tasks

On the CPU backend, all systems with a cost in the tables below converge to a violation, terminal
error and complementarity below 1e-6, and `mj_step` with the feedback gains reproduces each
trajectory to 1e-5. Run them with `uv run python -m hm_ddp.examples.optimize.systems NAME --video NAME.mp4`.

# Part 1: HM-iLQR is enough

Here the solver finds the whole motion itself, from a simple guess, a sketch or a recording. The contacts are absent,
given with the sketch, or follow from the recording. The code is in `examples/optimize/`.

## Classic control

<table>
  <tr>
    <td align="center"><img src="docs/gifs/acrobot.gif" width="260" alt="Acrobot swing-up"><br><sub>Acrobot swing-up</sub></td>
    <td align="center"><img src="docs/gifs/cart_double_pendulum.gif" width="260" alt="Double pendulum on a cart"><br><sub>Double pendulum on a cart</sub></td>
  </tr>
</table>

| System | States, inputs, steps | Task | Cost | Iterations |
| --- | --- | --- | --- | --- |
| `acrobot` | 4, 1, 500 | swing up, torque limit | 1.0137 | 201 |
| `cart_double_pendulum` | 6, 1, 300 | swing up on a short track | 0.7396 | 178 |

## Flight

<table>
  <tr>
    <td align="center"><img src="docs/gifs/planar_quadrotor.gif" width="260" alt="Planar quadrotor"><br><sub>Planar quadrotor</sub></td>
    <td align="center"><img src="docs/gifs/quadrotor3d.gif" width="260" alt="3D quadrotor through pillars and balls"><br><sub>3D quadrotor through pillars and balls</sub></td>
  </tr>
</table>

| System | States, inputs, steps | Task | Cost | Iterations |
| --- | --- | --- | --- | --- |
| `quadrotor3d` | 12, 4, 300 | fly through pillars and floating balls, turn 180 degrees | 2.1054 | 208 |

The planar quadrotor is a separate example: `uv run python -m hm_ddp.examples.optimize.planar_quadrotor`.

## Manipulation

<table>
  <tr>
    <td align="center"><img src="docs/gifs/ur5e.gif" width="260" alt="UR5e reaches around a ball"><br><sub>UR5e reaches around a ball</sub></td>
    <td align="center"><img src="docs/gifs/mobile_manipulator.gif" width="260" alt="TidyBot carries a cup to a table"><br><sub>TidyBot carries a cup to a table</sub></td>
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
    <td align="center"><img src="docs/gifs/quadruped.gif" width="260" alt="Stand up and twist"><br><sub>Stand up and twist</sub></td>
    <td align="center"><img src="docs/gifs/quadruped_trot.gif" width="260" alt="Trot, one long plan"><br><sub>Trot, one long plan</sub></td>
    <td align="center"><img src="docs/gifs/mpc_trot.gif" width="260" alt="Trot under MPC, 40 N s push"><br><sub>Trot under MPC, 40 N s push</sub></td>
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

<table>
  <tr>
    <td align="center"><img src="docs/gifs/g1_mpc.gif" width="260" alt="Walk under MPC, 40 N s push"><br><sub>Walk under MPC, 40 N s push</sub></td>
    <td align="center"><img src="docs/gifs/g1_errors.gif" width="260" alt="Noise, payload, slippery floor, weak motors, 20 N s push"><br><sub>Noise, payload, slippery floor, weak motors, 20 N s push</sub></td>
  </tr>
</table>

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

## Motion tracking: Unitree G1

G1 repeats recorded human motions. The animations show the solution of HM-iLQR for the whole motion, next to
the recorded person. The MPC runs that follow it are in `videos/hm_ilqr`.

<table>
  <tr>
    <td align="center"><img src="docs/gifs/g1_squat.gif" width="260" alt="Squat"><br><sub>Squat</sub></td>
    <td align="center"><img src="docs/gifs/g1_reach_down.gif" width="260" alt="Reach to the foot"><br><sub>Reach to the foot</sub></td>
    <td align="center"><img src="docs/gifs/g1_twist.gif" width="260" alt="Trunk twists"><br><sub>Trunk twists</sub></td>
  </tr>
  <tr>
    <td align="center"><img src="docs/gifs/g1_scoop.gif" width="260" alt="Scoop and lift"><br><sub>Scoop and lift</sub></td>
    <td align="center"><img src="docs/gifs/g1_wash.gif" width="260" alt="Window washing"><br><sub>Window washing</sub></td>
    <td align="center"><img src="docs/gifs/g1_lambada.gif" width="260" alt="Lambada"><br><sub>Lambada</sub></td>
  </tr>
  <tr>
    <td align="center"><img src="docs/gifs/g1_charleston.gif" width="260" alt="Charleston"><br><sub>Charleston</sub></td>
    <td align="center"><img src="docs/gifs/g1_walk.gif" width="260" alt="Walk, forward and sideways"><br><sub>Walk, forward and sideways</sub></td>
    <td align="center"><img src="docs/gifs/g1_boxing.gif" width="260" alt="Boxing"><br><sub>Boxing</sub></td>
  </tr>
  <tr>
    <td align="center"><img src="docs/gifs/g1_balance.gif" width="260" alt="Balance on one leg"><br><sub>Balance on one leg, at 80 % speed</sub></td>
    <td align="center"><img src="docs/gifs/g1_sweep.gif" width="260" alt="Sweep the floor"><br><sub>Sweep the floor</sub></td>
    <td align="center"><img src="docs/gifs/g1_signals.gif" width="260" alt="Basketball signals"><br><sub>Basketball signals</sub></td>
  </tr>
  <tr>
    <td align="center"><img src="docs/gifs/g1_chicken.gif" width="260" alt="Chicken dance"><br><sub>Chicken dance</sub></td>
    <td align="center"><img src="docs/gifs/g1_mop.gif" width="260" alt="Mop the floor"><br><sub>Mop the floor</sub></td>
    <td align="center"><img src="docs/gifs/g1_broom.gif" width="260" alt="Push a broom"><br><sub>Push a broom</sub></td>
  </tr>
  <tr>
    <td align="center"><img src="docs/gifs/g1_traffic.gif" width="260" alt="Direct traffic"><br><sub>Direct traffic</sub></td>
    <td align="center"><img src="docs/gifs/g1_salsa.gif" width="260" alt="Salsa"><br><sub>Salsa, at 80 % speed</sub></td>
    <td align="center"><img src="docs/gifs/g1_taichi.gif" width="260" alt="Tai chi"><br><sub>Tai chi</sub></td>
  </tr>
  <tr>
    <td align="center"><img src="docs/gifs/g1_stretch.gif" width="260" alt="Stretching"><br><sub>Stretching, at 80 % speed</sub></td>
    <td align="center"><img src="docs/gifs/g1_archery.gif" width="260" alt="Bow and arrow"><br><sub>Bow and arrow</sub></td>
    <td align="center"><img src="docs/gifs/g1_frisbee.gif" width="260" alt="Throw a frisbee"><br><sub>Throw a frisbee, at 80 % speed</sub></td>
  </tr>
  <tr>
    <td align="center"><img src="docs/gifs/g1_violin.gif" width="260" alt="Play the violin"><br><sub>Play the violin</sub></td>
    <td align="center"><img src="docs/gifs/g1_drums.gif" width="260" alt="Play the drums"><br><sub>Play the drums</sub></td>
    <td align="center"><img src="docs/gifs/g1_bird.gif" width="260" alt="Bird"><br><sub>Bird</sub></td>
  </tr>
  <tr>
    <td align="center"><img src="docs/gifs/g1_rake.gif" width="260" alt="Rake"><br><sub>Rake, at 60 % speed</sub></td>
    <td align="center"><img src="docs/gifs/g1_fishing.gif" width="260" alt="Fishing"><br><sub>Fishing</sub></td>
    <td align="center"><img src="docs/gifs/g1_weights.gif" width="260" alt="Lift weights"><br><sub>Lift weights</sub></td>
  </tr>
  <tr>
    <td align="center"><img src="docs/gifs/g1_flex.gif" width="260" alt="Flex the muscles"><br><sub>Flex the muscles</sub></td>
    <td align="center"><img src="docs/gifs/g1_dig.gif" width="260" alt="Dig"><br><sub>Dig</sub></td>
  </tr>
</table>

```sh
uv run python -m hm_ddp.examples.optimize.retarget twist --video twist.mp4
uv run python -m hm_ddp.examples.optimize.retarget lambada --video lambada.mp4
uv run python -m hm_ddp.examples.optimize.retarget reach_down --push 0 20
uv run python -m hm_ddp.examples.optimize.retarget --bvh other.bvh --from 2 --to 5  # and --steps if the feet move
```

The 29 clips come from 27 recordings of the CMU motion capture database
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
   plan with MPC in real time. A plan takes about 14 ms and is renewed every 20 ms.

| Clip | Length | Speed | Cost | Planning | Solution (RMS) | Solution (largest) | MPC (RMS) | MPC (largest) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `squat` | 3.9 s | 100 % | 0.222 | 18 s | 0.5 deg | 5 deg | 1.0 deg | 6 deg |
| `reach_down` | 3.4 s | 100 % | 0.402 | 119 s | 0.9 deg | 15 deg | 1.7 deg | 19 deg |
| `twist` | 4.3 s | 100 % | 0.147 | 117 s | 0.6 deg | 3 deg | falls |  |
| `scoop` | 3.3 s | 100 % | 0.271 | 100 s | 1.0 deg | 7 deg | 1.7 deg | 10 deg |
| `wash` | 4.5 s | 100 % | 0.175 | 43 s | 0.6 deg | 5 deg | 3.9 deg | 51 deg |
| `lambada` | 7.6 s | 100 % | 0.345 | 223 s | 0.7 deg | 11 deg | 1.4 deg | 29 deg |
| `charleston` | 4.0 s | 100 % | 0.932 | 253 s | 2.1 deg | 13 deg | falls |  |
| `walk` | 5.7 s | 100 % | 0.263 | 62 s | 0.8 deg | 7 deg | 1.3 deg | 9 deg |
| `boxing` | 4.0 s | 100 % | 0.662 | 71 s | 1.5 deg | 13 deg | 2.2 deg | 16 deg, ends 35 cm off |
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
| `dig` | 7.0 s | 100 % | 1.399 | 48 s | 1.2 deg | 9 deg | falls |  |

All 29 clips have a solution, 24 of them at full speed. The errors are joint errors to the fit. MPC runs without pushes, with a
fixed planning delay of 30 ms, and completes 25 clips: it falls in `twist`, `charleston` and `dig`, and `boxing` stays
up but ends too far from the plan. Each clip was tried at 100, 80 and 60 % speed, and the table shows the highest speed
with a solution. This was on a Linux PC that other programs also used, so the times are approximate.

Four more clips have no solution at any of these speeds: a golf swing (`64_01`), chopping wood (`79_01`), a second
salsa (`61_05`) and whirling (`55_01`). The fit of the whirl jumps, because it assumes that the person keeps facing
one way. An earlier setup, which started from an MPC run along the fit, solved the first three, and `rake` at
full speed, but not `dig`, and seven of the clips above only at lower speeds.

<details>
<summary><b>Notes and limits</b></summary>

- The skeleton in the videos shows the recorded joints, scaled to the size of the robot: blue is
  the person's left side and orange the right.
- Standing feet stay flat on the floor, and one foot must always stand: no jumps. In the solutions they slide
  by 1.6 cm at most. The robot has no tools: `wash` has no window and `mop` no mop.
- `scoop` starts with the left wrist pressed up to 5 mm into the hip.
- G1's ankles roll by only 15 degrees, so steps to the side shrink where they are too wide: in
  `lambada`, to 40 % of the person's (scaled to G1). Steps forward keep their length. G1 also holds
  its arms further from the body than the dancers do.
- The outcome of a hard clip can depend on tiny changes. With a delay of 32 instead of 30 ms, MPC completes `twist`,
  `charleston` and `dig` and falls in `archery`. `boxing` has a solution at full speed, but none was found at 80 and
  60 %. The fits of `archery` and `charleston` change with the number of threads of NumPy.
- `balance` is played forward and then backward, because the recording ends on one leg.
- The footholds of a clip are fixed: unlike in walking under MPC, G1 takes no extra steps after a push.
- The fit matches directions, not places, so hands do not reach the same points as the person's:
  in `reach_down`, G1's hand stops 16 cm above the floor.
- With contacts the solver rarely meets its strict stopping test. Planning stops once the motion
  is valid and a round lowers the cost by less than 1 %, so the plan is not a proven optimum.

</details>

### Where the reference motions come from

All recorded motions are from the [CMU Graphics Lab Motion Capture Database](https://mocap.cs.cmu.edu),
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
| `sideflip` | [90_08](https://mocap.cs.cmu.edu/search.php?subjectnumber=90) | side flip | 1.25–2.45 s |

CMU allows any use of the data and asks for this note: the data used in this project was obtained from
mocap.cs.cmu.edu. The database was created with funding from NSF EIA-0196217.

The other motions have no recording: the backflip and the forward flip start from a sketch made in
`backflip.py`, and the pouring hand follows a human hand from TACO (see [above](#repeating-a-human-hand)).

## Backflip: Unitree G1

<p align="center"><img src="docs/gifs/g1_backflip.gif" width="360" alt="G1 does a backflip"></p>

```sh
uv run python -m hm_ddp.examples.optimize.backflip --video backflip.mp4
uv run python -m hm_ddp.examples.optimize.backflip --rise 3.0  # a faster take-off
uv run python -m hm_ddp.examples.both g1_backflip  # the solution and an MPC run that follows it
```

A trajectory optimization over 2.7 s. It starts from a sketch: poses from inverse kinematics for a
crouch, a push-off, a tuck in ballistic flight and a landing. The sketch breaks the laws of motion, and
a direct solve from it gets stuck, so there are three stages:

1. The solver gets helper forces on the pelvis and looser torque limits, and both fade out over 13
   short solves. The force of the floor builds up over 2 cm from almost nothing.
2. It solves without help, with the contact pattern kept as in the ANYmal walk above.
3. MPC follows this flip on the planning floor of the other G1 examples (3 mm). That run has no gaps, and a
   solve of the whole motion starts from it. Both are repeated once, which lowers the cost.

- G1 turns 360 degrees, is in the air for 0.6 s, lands on its feet and stands still. There are no gaps,
  and torques (35 N m at the ankles and the lower waist, as Unitree gives them), joint angles, joint
  speeds and the distances between the limbs keep their limits. It takes about 4 minutes with 10 threads.
- Sketches with a take-off at 2.7, 2.8 (the default), 2.9 and 3.0 m/s all lead to a valid flip. With 2.6 m/s
  it fails: the helper forces do not fade out.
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
    <td align="center"><img src="docs/gifs/g1_frontflip.gif" width="360" alt="G1 does a forward flip"><br><sub>Forward flip</sub></td>
    <td align="center"><img src="docs/gifs/g1_sideflip.gif" width="360" alt="G1 does a side flip next to the recorded person"><br><sub>Side flip, next to the recorded person</sub></td>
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

They depend on the take-off speed more than the backflip does. The forward flip works at 3.0 m/s (the default)
and fails at 2.7 and 2.8 m/s; the side flip works at 2.0 and 2.4 m/s (the default) and fails at 2.8 m/s.
Like the backflip, they do not meet the strict stopping test.

**The current solver does not find the forward flip.** The result and the video come from an earlier version, in
commit `885536b`, and so do the forward flip's take-off speeds above. The last stage starts from an MPC run on the
usual floor, and MPC often falls there. Starting it from the flip of the stage before does not work either.
The current solver does find the side flip at its default speed.

# Part 2: HM-iLQR is not enough

Here contacts have to be made and given up along the way: a finger lets go and grips again, a foot steps, a pusher
changes sides. The solver follows gradients, which do not show it such a change. A [random search](#random-search) finds
the contacts, and in most tasks HM-iLQR then improves the motion. That HM-iLQR alone fails has only been tried and
written down for the [cup](#repeating-a-human-hand). The code is in `examples/contact/`.
The search for DexRetargetBench is only in the git history.

<table>
  <tr>
    <td align="center"><img src="docs/gifs/sharpa_cube.gif" width="260" alt="Sharpa hand turns a magic cube"><br><sub>Sharpa hand turns a magic cube</sub></td>
    <td align="center"><img src="docs/gifs/sharpa_hammer.gif" width="260" alt="Sharpa hand moves its grip along a hammer"><br><sub>Sharpa hand moves its grip along a hammer</sub></td>
    <td align="center"><img src="docs/gifs/sharpa_pour.gif" width="260" alt="Sharpa hand repeats a human who pours from a cup"><br><sub>Sharpa hand repeats a human who pours from a cup</sub></td>
  </tr>
  <tr>
    <td align="center"><img src="docs/gifs/sharpa_phone.gif" width="260" alt="Sharpa hand turns a phone over"><br><sub>Sharpa hand turns a phone over</sub></td>
    <td align="center"><img src="docs/gifs/sharpa_balls.gif" width="260" alt="Sharpa hand lets two balls trade places"><br><sub>Sharpa hand lets two balls trade places</sub></td>
    <td align="center"><img src="docs/gifs/sharpa_marker.gif" width="260" alt="Sharpa hand turns a marker"><br><sub>Sharpa hand turns a marker</sub></td>
  </tr>
  <tr>
    <td align="center"><img src="docs/gifs/sharpa_egg.gif" width="260" alt="Sharpa hand turns an egg"><br><sub>Sharpa hand turns an egg</sub></td>
    <td align="center"><img src="docs/gifs/sharpa_ball.gif" width="260" alt="Sharpa hand turns a ball"><br><sub>Sharpa hand turns a ball</sub></td>
    <td align="center"><img src="docs/gifs/push_t.gif" width="260" alt="Push-T: a pusher slides a T onto its target"><br><sub>Push-T: a pusher slides a T onto its target</sub></td>
  </tr>
</table>

## Turning a cube in the hand

```sh
uv run python -m hm_ddp.examples.contact.inhand left right forward back roll --video videos/search_hm_ilqr/sharpa_cube.mp4
```

A Sharpa Wave hand (22 joints, from MuJoCo Menagerie, `examples/assets/sharpa_wave`, Apache 2.0)
turns a 57 mm, 90 g magic cube by 90 degrees and holds it in the target pose, shown by the small
cube. Only the target is given, not which finger touches the cube when. The controls are joint
targets for the model's own position controllers. The code is in `examples/contact/inhand.py`.

iLQR alone gets stuck after about 10 degrees: the fingers have to let go and grip again, and each
such step first looks worse. So the work is shared:

1. **Search.** Every 50 ms, 512 random finger motions are simulated for 0.5 s from the current
   state, and the best one is carried out.
2. **Placement.** Within 10 degrees and 15 mm of the target, HM-iLQR plans how the fingers move the
   held cube to the exact pose, every 0.1 s for 2 s.

Before a motion is carried out, the best candidates are simulated at a finer time step with less,
normal and more friction. In the placement, HM-iLQR's plans compete with a searched motion there.
From the same 9 states near the target:

| Placement by | Average error at the end | At the target (5 degrees, 10 mm) |
| --- | --- | --- |
| HM-iLQR and search | 2.3 degrees, 4.1 mm | 9 of 9 |
| HM-iLQR | 3.3 degrees, 4.1 mm | 7 of 9 |
| search | 4.3 degrees, 6.4 mm | 8 of 9 |
| fingers kept still | 7.1 degrees, 9.7 mm | 1 of 9 |

<details>
<summary><b>How reliable it is, and what it leaves out</b></summary>

- 11 of 20 tries end at the target: `forward` 4 of 4, `roll` 3 of 4, `left` and `right` 2 of 4, and
  `back` 0 of 4 (its fifth try works). In the others the search gets stuck with the cube off
  center. The program then starts again with another seed.
- When the simulated robot differs from the planning model, 6 of 9 tries work with a cube that is 30 %
  heavier, but only 1 of 9 with 30 % less friction.
- It is not real time: a search takes about 60 ms on an 18-core Mac and a placement plan about
  0.7 s, and the simulation waits for them.
- The pose of the cube is known exactly. A real hand would have to measure it.
- Following a found motion with `MPC` does not work: small differences in the timing of a contact
  grow until the cube slips.

</details>

## Moving the grip along a hammer

```sh
uv run python -m hm_ddp.examples.contact.hammer --video videos/search_hm_ilqr/sharpa_hammer.mp4
```

The same hand holds a 34 cm, 0.4 kg claw hammer in a fist around the end of its handle, and passes
the handle 6 cm through the fist, so that it holds the hammer nearer to the head. The hand as a
whole stays where it is. Only the target pose of the hammer is given, shown in green. The code is
in `examples/contact/hammer.py`.

The hammer is object 139 of the TACO dataset (`examples/assets/taco`, CC BY 4.0), the tool of the
task "hit a helmet with a hammer" of [DexRetargetBench](https://dexretargetbench.github.io/), with
the nominal mass and inertia of that benchmark. It collides as the convex hulls of six pieces along
its length.

Search and placement are those of the cube, with two changes. The pose of the hammer weighs 10 times
as much in the search. And the search goes on until 6 mm from the target instead of 15 mm, because
the placement keeps the grip and so cannot move the handle far through the fist. At the start, the
fingers close around the hammer while it is held in place: on the open palm, the head tips it over
before they have closed.

<details>
<summary><b>How reliable it is, and what it leaves out</b></summary>

- 5 of 8 seeds end at the target (5 degrees, 10 mm), 3.7 to 11.8 s after the start and 1.7 to 6.1 mm
  from it. With the other three, the hammer stays in the hand but 6 to 9 mm from the target until
  the 12 s are over. The program then starts again with another seed.
- With the placement taking over at 10 mm instead, 2 of the first 4 seeds end at the target, as
  with 6 mm, but one of them only 9.8 mm from it.
- Only 6 cm was tried, and 3 cm in the test. The simulated hand always had the friction and the mass
  of the planning model. The grasp alone holds a hammer that is 30 % heavier, and one with 20 % less
  friction.
- It is not real time: 1 to 3 minutes of planning on 32 threads for 4 to 12 s of motion.
- The pose of the hammer is known exactly, and its mass and inertia are nominal values, not
  measurements.

</details>

## Seven objects, solved as one motion

```sh
uv run python -m hm_ddp.examples.both sharpa_phone sharpa_balls sharpa_marker sharpa_egg sharpa_ball sharpa_cube sharpa_hammer
uv run python -m hm_ddp.examples.contact.hand_tasks egg --video videos/search_hm_ilqr/egg.mp4   # one task, only the solution
```

The same hand turns a phone-sized box over, lets two balls trade places in the palm, and turns a
marker, an egg and a ball by 90 degrees about the vertical. Only the goal is given, shown in green. For
the marker and the egg, only the direction of the axis counts. The egg lies tilted in the hand, so its
axis moves by 75 degrees. The cube (turned to the `left`) and the hammer are those from above. The code is in
`examples/contact/hand_tasks.py`.

Unlike the programs above, this one solves for the whole motion:

1. **Search.** As for the cube, but in the planning model itself, so that the motion has no gaps.
2. **Solve.** HM-iLQR optimizes the last 0.5 s of it, then the last 1 s, and so on up to the whole motion, and
   starts over until the cost settles. Each solve starts at a state of the motion and has one phase, so the
   result is always one simulation from start to end. Solving the whole motion at once hardly helped: a small
   change early on makes the fingers miss a grip later.
3. **Follow.** A finer simulation of the hand carries out the solution, and a search over small finger
   corrections brings the object back to it every 50 ms. This is the `_mpc` result. It is not HM-iLQR's `MPC`.
   If the cube or the hammer does not end at the target, the search and placement of the programs above go on
   from there.

The planning model takes two simulation steps of 5 ms for each step of 10 ms, with contacts twice as quick as
MuJoCo's default. At 10 ms the contacts have to be softer, and the fingers sank up to 11 to 19 mm into the phone,
the marker, the cube and the hammer; now it is 3 to 5 mm. The balls keep the soft contacts, since one slips out of their
grasp with quicker ones.

| Task | Length | Cost, searched and solved | End of the solution, from the target | Follow runs at the target |
| --- | --- | --- | --- | --- |
| `sharpa_phone`, 180 degrees | 7.4 s | 49.43 → 47.80 (-3 %) | 2.5 degrees, 4.5 mm | 5 of 5 |
| `sharpa_balls` | 3.8 s | 5.13 → 4.70 (-8 %) | 3.0 mm | 10 of 12 |
| `sharpa_marker`, 90 degrees | 4.0 s | 19.56 → 18.97 (-3 %) | 3.2 degrees, 8.5 mm | 5 of 5 |
| `sharpa_egg`, 90 degrees | 1.0 s | 2.13 → 1.76 (-17 %) | 0.3 degrees, 3.5 mm | 5 of 5 |
| `sharpa_ball`, 90 degrees | 1.1 s | 3.15 → 1.71 (-46 %) | 0.6 degrees, 0.4 mm | 5 of 5 |
| `sharpa_cube`, 90 degrees | 3.8 s | 5.60 → 5.32 (-5 %) | 0.9 degrees, 3.6 mm | 5 of 5 |
| `sharpa_hammer`, 6 cm | 2.7 s | 31.99 → 31.95 (-0.1 %) | 1.8 degrees, 2.2 mm | 4 of 5, 5 of 5 after correcting |

<details>
<summary><b>How reliable it is, and what it leaves out</b></summary>

- When the fingers let go and grip comes from the search, and HM-iLQR mostly keeps it. The solutions are local
  improvements of the searched motion, and those of the phone, the marker and the hammer stay very close to it.
- At the target means within 8 degrees and 12 mm for the last 0.5 s, 10 degrees and 15 mm for the phone, and
  10 mm for the balls. That is looser than the 5 degrees and 10 mm of the cube and the hammer.
- The search needs up to three seeds. For the marker it matters which: of six solutions from different seeds, only the one
  used here (seed 6) was followed in all runs. Four were never followed, and one in 2 of 4 runs.
- In the first follow run of the hammer that missed, it ended 10.4 mm off, where 10 mm count. `both` tries again
  with a new seed if a run fails.
- The simulated hand has the friction and the masses of the planning model, and the pose of the object is
  known exactly. The objects are simple shapes with assumed masses.
- It is not real time: HM-iLQR had 1 to 12 minutes for each task on 5 or 6 threads, with several tasks at once, and
  the search up to several minutes more. At contacts only short steps lower the cost, so the line search tries all
  step sizes at once and starts with a damping that has an effect. In 60 s this lowered the cost by 2.9, 19.9 and
  3.6 % on the cube, the egg and the marker, against 1.4, 15.9 and 0.5 % before.
- A valve on a hinge was tried too and left out: with friction in the hinge, three searches did not get
  through a full turn.

</details>

## Push-T

```sh
uv run python -m hm_ddp.examples.contact.push_t --start 5 --video videos/search_hm_ilqr/push_t.mp4   # only the solution
uv run python -m hm_ddp.examples.both push_t                                  # and the run that follows it
```

A round pusher slides a T-shaped block onto a target pose, shown in green. This is the task of
[Diffusion Policy](https://arxiv.org/abs/2303.04137), with the T scaled to a 20 cm bar, and as there it counts as done when
the T covers 95 % of the target. Only the start and the target are given. The code is in `examples/contact/push_t.py`.

As for the hand, a search in the planning model finds a motion, here from which sides to push. HM-iLQR optimizes
the whole of it without gaps, and a finer simulation carries out the result, with a search over small corrections
every 50 ms. From 8 random starts:

| Start | Turn needed | Length | Cost, searched and solved | Coverage, before and solved | Follow runs with 95 % |
| --- | --- | --- | --- | --- | --- |
| 0 | 76 degrees | 3.2 s | 0.701 → 0.680 (-3 %) | 19 → 96.0 % | 4 of 4 |
| 1 | 103 degrees | 1.7 s | 0.698 → 0.655 (-6 %) | 12 → 100 % | 4 of 4 |
| 2 | 117 degrees | 2.5 s | 0.864 → 0.786 (-9 %) | 16 → 98.4 % | 4 of 4 |
| 3 | 114 degrees | 3.1 s | 0.925 → 0.901 (-3 %) | 16 → 98.9 % | 4 of 4 |
| 4 | 102 degrees | 1.7 s | 1.051 → 0.994 (-5 %) | 15 → 100 % | 4 of 4 |
| 5 (default) | 145 degrees | 2.1 s | 1.207 → 1.128 (-7 %) | 5 → 99.3 % | 3 of 4 |
| 6 | 136 degrees | 3.3 s | 4.897 → 4.850 (-1 %) | 0 → 98.4 % | 4 of 4 |
| 7 | 1 degree | 9.3 s | 0.035 → 0.032 (-6 %) | 39 → 99.2 % | 4 of 4 |

<details>
<summary><b>What it leaves out</b></summary>

- HM-iLQR does not find the way around the block by itself. In a first version of the task, with a faster pusher
  and averaged Jacobians, it ended at 10 to 43 % coverage from three starts.
- HM-iLQR's `MPC` does not follow the solutions reliably: 18 to 95 % coverage at the end, from five starts with three
  sets of weights. The follow runs use the search instead.
- The friction under the T acts separately along x, along y and against turning. Real friction couples the three.
- These numbers do not compare with those of learned policies: they see images or keypoints and other starts, while
  here the state and the model are known exactly.
- A solve takes 18 to 96 s on 4 threads, with seven at once. A plan of the follow run took 10 to 15 ms in the prototype.

</details>

## Repeating a human hand

```sh
uv run python -m hm_ddp.examples.contact.retarget_hand --video videos/search_hm_ilqr/sharpa_pour.mp4
```

The hand repeats a recording of a human who lifts a cup by 6 cm, tilts it to pour and sets it down
again, 6.6 s in all. The recording is the example demo of
[DexRetargetBench](https://dexretargetbench.github.io/), from the TACO dataset
(`examples/assets/taco`, CC BY 4.0). In the video, the green cup is the recorded one and the yellow
dots are the human's fingertips. The code is in `examples/contact/retarget_hand.py`.

The recording cannot be copied as it is: fingers pass through the cup. There are three stages:

1. **Fit.** Frame by frame, the fingertips follow the human's as far as they can while no part of the
   hand enters the cup, the table or the hand itself.
2. **Guess.** The fit becomes joint targets. The fingers close a little further where they hold the
   cup, since a hand that only touches it cannot lift it.
3. **Track.** Every 50 ms, a search simulates 512 random corrections of the next 0.5 s and checks the
   best with less and more friction. HM-iLQR then takes 4 steps from the winner. Its plan is used if
   it is better over the three frictions together.

HM-iLQR improved 71 to 83 % of the plans. The table gives the mean distance and angle of the cup from
the recorded one, with the same seed:

| Simulated world | Search alone | Search and HM-iLQR |
|---|---|---|
| as planned | 12.7 mm, 6.3° | 2.3 mm, 1.0° |
| friction x 0.8 | 12.9 mm, 7.3° | 11.2 mm, 3.9° |
| friction x 1.25 | 7.1 mm, 5.4° | 4.8 mm, 2.4° |

The video shows the first run with HM-iLQR. At its worst moment the cup is 16 mm and 5° from the
recorded one, and at the end 2 mm and 2°. By the distance that DexRetargetBench uses, that of the
cup's surface, it is 2.4 mm off on average and 16 mm at most; the benchmark allows 25 and 50 mm.
This is not a benchmark score, since the left hand and the bowl are left out.

<details>
<summary><b>How reliable it is, and what it leaves out</b></summary>

- With HM-iLQR, only the three runs in the table were made. The search alone was run 12 times, with up
  to three seeds and also with a cup 20 % lighter and 30 % heavier. In all 15 runs the cup stayed
  within 31 mm and 26 degrees of the recorded one.
- It can fail. A prototype of the same method dropped the 30 % heavier cup with seed 2, and lost it
  with HM-iLQR as well. That case was not repeated with this code.
- These are not benchmark scores. The left hand and the bowl of the recording are left out, and only
  this one recording was tried. The limits of the benchmark are 50 mm and 30 degrees at every frame,
  and 25 mm and 15 degrees on average, for the mean distance of the cup's surface. The program prints
  that distance too, but the table and the 31 mm above are for the position of the cup. In five runs of the
  prototype, the surface distance was 0.4 to 2.1 mm larger on average.
- HM-iLQR alone did not work. One plan for the whole motion follows the cup, but in most simulated
  worlds the hand loses the cup when the plan is replayed.
- It is not real time: 3 minutes to fit, then 3 minutes to track with the search alone and 8 to 11
  with HM-iLQR, on 16 threads of a busy computer.
- The state of the cup is known exactly, and its mass is a nominal value.

</details>

## DexRetargetBench

Two Sharpa hands repeat what two human hands do with a tool and a target object, in ten tasks of
[DexRetargetBench](https://dexretargetbench.github.io/) from the [TACO](https://github.com/leolyliu/TACO-Instructions)
dataset (Liu et al., CVPR 2024, CC BY 4.0; motions retargeted to the robot). The GIFs show official runs.

<table>
  <tr>
    <td align="center"><img src="docs/gifs/dexbench_pour.gif" width="170" alt="Pouring"><br><sub>Pouring</sub></td>
    <td align="center"><img src="docs/gifs/dexbench_stick_mug.gif" width="170" alt="Stick and mug"><br><sub>Stick and mug</sub></td>
    <td align="center"><img src="docs/gifs/dexbench_glue_box.gif" width="170" alt="Glue gun and box"><br><sub>Glue gun and box</sub></td>
    <td align="center"><img src="docs/gifs/dexbench_fill_teapot.gif" width="170" alt="Filling a teapot"><br><sub>Filling a teapot</sub></td>
    <td align="center"><img src="docs/gifs/dexbench_brush_tray.gif" width="170" alt="Brush and tray"><br><sub>Brush and tray</sub></td>
  </tr>
  <tr>
    <td align="center"><img src="docs/gifs/dexbench_spatula_bowl.gif" width="170" alt="Spatula and bowl"><br><sub>Spatula and bowl</sub></td>
    <td align="center"><img src="docs/gifs/dexbench_two_bowls.gif" width="170" alt="Two bowls"><br><sub>Two bowls</sub></td>
    <td align="center"><img src="docs/gifs/dexbench_hammer_helmet.gif" width="170" alt="Hammer and helmet"><br><sub>Hammer and helmet</sub></td>
    <td align="center"><img src="docs/gifs/dexbench_roller_jug.gif" width="170" alt="Roller and jug"><br><sub>Roller and jug</sub></td>
    <td align="center"><img src="docs/gifs/dexbench_spatula_pan.gif" width="170" alt="Spatula and pan"><br><sub>Spatula and pan</sub></td>
  </tr>
</table>

All ten pass the benchmark's four success measures in all ten runs, each with other random pushes on the
objects. We ran the benchmark's own server and scoring ourselves; nothing was submitted to its leaderboard.
The score is the area under the tracking curve (0 to 100), and the last column tells how much the fingers shake.

| Task | TACO sequence | Score | Finger acceleration, rad/s² |
|---|---|---|---|
| Pouring | the example task | 97.2 | 17.8 |
| Stick and mug | 20231104_133 | 93.0 | 13.2 |
| Glue gun and box | 20231010_188 | 91.8 | 14.3 |
| Filling a teapot | 20231031_116 | 91.7 | 10.2 |
| Brush and tray | 20231103_190 | 89.5 | 17.7 |
| Spatula and bowl | 20231031_174 | 87.4 | 20.0 |
| Two bowls | 20231020_088 | 86.6 | 19.8 |
| Hammer and helmet | 20231002_063 | 86.3 | 23.4 |
| Roller and jug | 20231103_139 | 85.4 | 21.5 |
| Spatula and pan | 20231005_018 | 83.5 | 20.3 |

A search finds a motion that holds up when the objects are nudged, and a sampling controller follows it in the
benchmark's simulation. HM-iLQR refined the motions of four tasks (pouring, teapot, two bowls, spatula and
bowl). For the others it was not used, or gave a motion that lost the tool. The code is
not in the current version; it is in the git history, at commit
[7b1ca6c](https://github.com/YunxiTang/hm-ddp/tree/7b1ca6c/hm_ddp/tools/dexbench).
The benchmark, TACO and MANO have to be installed separately.

- These are ten chosen tasks, not a whole suite of the benchmark.
- The motions were picked with our own push tests. The final picks used other random seeds than the official ones.
- The controller does not run in real time: the simulation waits for it.
- Before the final motions, weaker ones of some tasks failed the official test.
- `dexbench_TASK_opt.npz` is the solved motion, `_mpc.npz` the ten official runs at 30 Hz (for the DexterHand tasks below, one run of our own).
- The videos `dexbench_*.mp4` show the robot on the left, and on the right the recorded objects with the human hands drawn as skeletons.

**Turning an object in one hand (in progress).** The benchmark also has ten motions of 20 s from the
[DexterHand](https://huggingface.co/datasets/pku-mocca/DexterHand) dataset (DexterCap, Apache 2.0; motions retargeted to
the robot), in which the left hand keeps turning an object. One search setup, the same for all ten, found whole motions
within the benchmark's error limits for nine of them, in simulation without pushes. The controller then followed each
motion once, in our own test without pushes; none of these runs is official:

| Task | Mean error of `_opt` | `_mpc` |
|---|---|---|
| `plate_00_12810` | 5 mm, 9° | within the limits |
| `plate_00_29910` | 4 mm, 8° | within the limits |
| `cuboid_02_4890` | 5 mm, 10° | within the limits |
| `cylinder_00_15030` | 5 mm, 9° | within the limits |
| `prism_00_5640` | 5 mm, 9° | within the limits |
| `ring_00_11700` | 5 mm, 12° | within the limits |
| `cuboid_01_5880` | 3 mm, 5° | over the limits for 1.5 % of the time |
| `cuboid_00_16200` | 6 mm, 10° | drops the object |
| `ring_00_7440` | 7 mm, 12° | drops the object |

This setup did not solve `cuboid_01_35430`; its files come from another version of the search, and there the object stays
within the limits. Neither version is in this repository. Earlier motions of `plate_00_29910` and `cuboid_01_5880`,
which are in the git history, passed 10 and 9 of 10 official runs with pushes; the present ones have no official runs.

**Learning the corrections.** Where the search is not enough, a policy can learn small corrections to planned
commands, as in [LeanRetarget](https://arxiv.org/abs/2612.40583). The hand motion comes from the recording and is
smoothed, HM-iLQR computes the commands that make the hand follow it, and
[FlashSAC](https://github.com/Holiday-Robot/FlashSAC) trains the policy in MuJoCo Warp. All ten motions use the same
setup. Each policy is then run eight times in normal MuJoCo:

| Task | Whole motions | Mean error | Largest error | Simulated control steps | Training | Without the policy |
|---|---|---|---|---|---|---|
| `plate_00_12810` | 7 of 8 | 3 mm, 5° | 9 mm, 22° | 80 million | 23 min | 0 of 8, fails after 1.1–2.6 s |
| `plate_00_29910` | 8 of 8 | 2 mm, 6° | 9 mm, 19° | 37 million | 8 min | 0 of 8, 1.5 s |
| `cuboid_02_4890` | 8 of 8 | 1 mm, 3° | 7 mm, 11° | 157 million | 30 min | 0 of 8, 0.9–1.0 s |
| `cylinder_00_15030` | 8 of 8 | 4 mm, 9° | 15 mm, 23° | 25 million | 5 min | 0 of 8, 0.9 s |
| `prism_00_5640` | 8 of 8 | 2 mm, 5° | 8 mm, 23° | 51 million | 10 min | 0 of 8, 0.7 s |
| `ring_00_11700` | 7 of 8 | 4 mm, 13° | 12 mm, 22° | 24 million | 5 min | 0 of 8, 0.8 s |
| `ring_00_7440` | 8 of 8 | 7 mm, 11° | 23 mm, 25° | 22 million | 10 min | 0 of 8, 0.7–2.5 s |
| `cuboid_00_16200` | 8 of 8 | 2 mm, 5° | 12 mm, 22° | 70 million | 20 min | 0 of 8, 1.2 s |
| `cuboid_01_5880` | 8 of 8 | 5 mm, 9° | 18 mm, 29° | 27 million | 5 min | 0 of 8, 2.0 s |
| `cuboid_01_35430` | 8 of 8 | 9 mm, 9° | 38 mm, 24° | 46 million | 10 min | 0 of 8, 1.3–1.4 s |

A motion is whole when the object stays within 5 cm and 30° of the recording for all 20 s. The errors are those of the
first of the eight runs; the others start with slightly different finger angles. Each row is one training run on an
RTX 4060 laptop GPU, and some of them shared the computer with other work, so the times are rough.

The last column replays the same HM-iLQR commands with the corrections set to zero. HM-iLQR computes them for the hand
alone, without the object, and nothing reacts to the object during the replay. It shows that the corrections are needed;
it is not a test of HM-iLQR planning the hand and the object together.

There are no pushes, so these are not benchmark results either. The code is in
[`tools/dexbench/learn/`](tools/dexbench/README.md#learning-the-corrections). The first of the eight runs is in
`results/hm_ilqr_rl/`, and the videos are in `videos/hm_ilqr_rl/`.

## Walk without a step schedule (experimental)

```sh
uv run python -m hm_ddp.examples.contact.quadruped_walk --video walk.mp4
uv run python -m hm_ddp.examples.contact.quadruped_walk --seeds 4 26 41  # keeps the valid walk that slides least
uv run python -m hm_ddp.examples.contact.quadruped_walk --seeds 50 --tries 5  # further seeds until one is valid
```

Here nobody says which feet step or when. A random search simulates random steps and joint
motions, 1,024 at a time, and follows the best. The step times and footholds of that walk
become the reference for HM-iLQR, which solves for the whole 5.5 s twice: first freely, and then
with the contact pattern of that motion kept. Touchdowns and lift-offs that block it are moved by a
step. MuJoCo switches a contact force on at once, and
without the second solve the solver gets stuck on such a switch (section 11 of
[docs/algorithm.md](docs/algorithm.md)). If the search dragged a foot by more than 15 cm, a simple
rule adds a step for it, at a time when few other feet are in the air. In
`videos/search_hm_ilqr/quadruped_walk_improved.mp4`, from an earlier version of the refinement, the dots mark where
each foot touched the floor. `videos/search_hm_ilqr/quadruped_walk.mp4` is from an early prototype.

- 9 of 10 seeds that were not used during development (60 to 69) give a valid walk, all but 68, and
  the feet slide 42 to 57 cm in total over the four feet, 47 cm in the median. Of the 18 seeds used
  during development, 17 are valid; the footholds of 43 are out of reach. The walks go 0.6 to 1.0 m.
  Simulating their torques again gives exactly the planned motion. This is on a Linux PC; the search
  gives other walks on a Mac.
- Most of the sliding is slow creep under load, because MuJoCo's friction is soft. `--impratio`
  sets how stiff it is: with 45 instead of 100, the feet slide about 8 cm further. If the solver does
  not converge with stiff friction, it first solves with 45 and starts again from there.
- `--slip 0.08` keeps standing feet below 8 cm/s. With `--impratio 45` that gained 2 to 4 cm (seeds 4
  and 42), and 4 cm/s did not converge.
- "Converged" means that all constraints hold and that no step improves the motion any more. Several
  inner solves end on a kink of the friction, where the gradient is not zero (`Result.kinks`).
- It takes 1.5 to 4 minutes per seed with 10 threads, about 35 s of it in the search.

# Reference

## Solution and MPC run of each task

```sh
uv run python -m hm_ddp.examples.both --list
uv run python -m hm_ddp.examples.both acrobot g1_squat
```

`both` solves a task, lets MPC execute the solution in a finer simulation, and saves both:
`results/METHOD/TASK_opt.npz` and `videos/METHOD/TASK_opt.mp4` for the solved trajectory, and the same with `_mpc`
for the execution. METHOD is `hm_ilqr`, or `search_hm_ilqr` if a search comes first. The files hold the states, the controls, the time step and, where the solver returns
them, the feedback gains.

- The solutions have been checked apart from the solver: every step follows from the one before
  (within 8e-9), and all limits hold (within 7e-7).
- MPC completes the tasks other than Push-T, those of the hand and [four of the motion tracking clips](#motion-tracking-unitree-g1).
  The simulation assumes 30 ms of planning time, whatever it really takes.
- The small systems and ANYmal go on for 1 s after the end, to show that they stay there.
- The solutions of the motion tracking clips start from the fitted recording, see `plan` in `retarget.py`.
  Their `_opt` videos, and that of the side flip, show the recorded person (CMU) next to G1.
- [Push-T](#push-t) and [seven hand tasks](#seven-objects-solved-as-one-motion) have both, but a search follows
  the solution instead of `MPC`.
- The ten TACO tasks of [DexRetargetBench](#dexretargetbench) have both, from code that is now only in the git history, not from `both`; so do its ten DexterHand tasks.
- `sharpa_pour` only has `_mpc`: it runs in closed loop, with a search and HM-iLQR over short windows. A solve of the whole cup motion, started from the closed-loop
  run, was tried and does not give a valid motion: with one step per phase the tracking cost falls
  from 13.7 to 1.5, but only by leaving gaps, and in a simulation from start to end the cup is lost.

## Method

Each outer iteration minimizes the cost plus an *augmented barrier* penalty with
multiple-shooting iLQR, updates the multipliers, and shrinks `tau`. The penalty is
a relaxed log barrier shifted and scaled by the multipliers, so it is also an
augmented Lagrangian. See `src/hm_ddp/penalty.py` for the formula, and
[docs/algorithm.md](docs/algorithm.md) for a full description of the algorithm.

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
[docs/algorithm.md](docs/algorithm.md).

Differences from the MATLAB solvers: phases do not wait for each other, gaps are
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

## Random search

The solver follows gradients, so it does not find a motion in which a contact first has to be
given up: a foot that lifts to step, or a finger that lets go to grip again. The walk without a
step schedule and the cube in the hand get these from a random search (`search.py`), which is not
part of the solver:

1. From the current state, simulate several hundred random changes of the planned joint
   targets for about 0.5 s. A change is a few random knots joined by straight lines, of a random
   size and for a random part of the joints.
2. Give each the average of a cost over its states. The walk then searches twice more around
   the average of its 10 best.
3. Carry out the first 40 or 50 ms of the best, and search again from the new state.

For the walk, half of the candidates are random steps of random legs instead, and the walk that
is found only supplies the step times and footholds; the solver finds the motion. For the cube,
the 12 best candidates are simulated again at a finer time step with less, normal and more
friction before one is carried out. The numbers and the costs are in
[docs/algorithm.md](docs/algorithm.md#11-random-search-searchpy).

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
| `search.py` | What the random searches of the walk and the cube share |
| `penalty.py` | The augmented barrier |
| `statespace.py` | State differences for free and ball joints (rotations) |
| `problem.py` | Cost and constraints |
| `riccati.py` | Backward pass and linear rollout, compiled with Numba |
| `solver.py` | `HMDDP`, `Options`, `Result`, and restarts after getting stuck |
| `mpc.py` | `MPC` |
| `examples/optimize/` | Part 1: example systems, ANYmal and G1 walking, motion retargeting, the flips of G1, a mobile manipulator, a ball that pushes a box, sensor noise and model errors |
| `examples/contact/` | Part 2: turning a cube in a hand, moving the grip along a hammer, seven objects in the hand solved as one motion, Push-T, repeating a human hand, walking without a step schedule |
| `examples/both.py` | Saves the solution and the MPC run of each task |
| `examples/video.py` | Video output |
| `tools/blender/` | Blender (Cycles) snapshot renders of the examples ([README](tools/blender/README.md)) |
| `tools/benchmark_gpu.py` | Times the parts of the solver on a GPU |
| `tools/dexbench/` | Learns corrections for in-hand tasks of DexRetargetBench ([README](tools/dexbench/README.md)) |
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
- The solver does not find by itself how to let go and grip again; `examples/contact/inhand.py`,
  `examples/contact/hand_tasks.py` and `examples/contact/push_t.py` use a random search for that.
- The solver does not choose which feet step or when; the trot follows a given
  schedule, and `examples/contact/quadruped_walk.py` gets one from a random search, which does not
  work for every seed. For G1, a separate rule moves the footholds, and the step times stay fixed.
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
