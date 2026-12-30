<h1 align="center">HM-iLQR</h1>

<p align="center">
  Trajectory optimization and model predictive control for robots, from a pendulum to a humanoid.<br>
  One constrained multiple-shooting iLQR solver, in Python on MuJoCo.
</p>

<p align="center">
  <a href="https://yunxitang.github.io/hm-ddp/"><b>Website</b></a> ·
  <a href="#quick-start">Quick start</a> ·
  <a href="#tasks">Tasks</a> ·
  <a href="hm_ddp/README.md">Documentation</a> ·
  <a href="hm_ddp/docs/algorithm.md">Algorithm</a>
</p>

## Highlights

- **One solver for every task:** dynamics, torque, joint, obstacle and self-collision limits in one method.
- **Solves whole motions:** trajectory optimization turns rough sketches into G1 flips: backward, forward and sideways.
- **Runs in real time:** G1 replans its whole body every 20 ms, in about 14 ms on an 18-core Mac.
- **Recovers from pushes:** while walking, G1 moves its footholds and takes extra steps.
- **Follows people:** G1 repeats recorded human motions, even dances with steps and kicks, within its own limits.

## Quick start

Needs [uv](https://docs.astral.sh/uv/), and `ffmpeg` for videos.

```sh
cd hm_ddp
uv sync
uv run python -m hm_ddp.examples.optimize.systems quadruped --video quadruped.mp4
uv run python -m hm_ddp.examples.optimize.retarget lambada --video lambada.mp4
uv run python -m hm_ddp.examples.both g1_backflip
```

The last command saves two results and two videos: `g1_backflip_opt`, the solved trajectory, and
`g1_backflip_mpc`, MPC following it in simulation. `both --list` shows the other tasks; one of them,
`sharpa_pour`, only has `_mpc` ([details](hm_ddp/README.md#solution-and-mpc-run-of-each-task)).

## Tasks

Green is the goal, red arrows are pushes, and the skeleton is the recorded person
(blue: left side, orange: right side). The recorded motions of G1 are from the
[CMU Graphics Lab Motion Capture Database](https://mocap.cs.cmu.edu)
([which recordings](hm_ddp/README.md#where-the-reference-motions-come-from)).

### Part 1: HM-iLQR is enough

The solver finds the whole motion itself, from a simple guess, a sketch or a recording.

#### Classic control

<table>
  <tr>
    <td align="center"><img src="hm_ddp/docs/gifs/acrobot.gif" width="260" alt="Acrobot swing-up"><br><sub>Acrobot swing-up</sub></td>
    <td align="center"><img src="hm_ddp/docs/gifs/cart_double_pendulum.gif" width="260" alt="Double pendulum on a cart"><br><sub>Double pendulum on a cart</sub></td>
  </tr>
</table>

[How it works and results](hm_ddp/README.md#classic-control)

#### Flight

<table>
  <tr>
    <td align="center"><img src="hm_ddp/docs/gifs/planar_quadrotor.gif" width="260" alt="Planar quadrotor"><br><sub>Planar quadrotor</sub></td>
    <td align="center"><img src="hm_ddp/docs/gifs/quadrotor3d.gif" width="260" alt="3D quadrotor through pillars and balls"><br><sub>3D quadrotor through pillars and balls</sub></td>
  </tr>
</table>

[How it works and results](hm_ddp/README.md#flight)

#### Manipulation

<table>
  <tr>
    <td align="center"><img src="hm_ddp/docs/gifs/ur5e.gif" width="260" alt="UR5e reaches around a ball"><br><sub>UR5e reaches around a ball</sub></td>
    <td align="center"><img src="hm_ddp/docs/gifs/mobile_manipulator.gif" width="260" alt="TidyBot carries a cup to a table"><br><sub>TidyBot carries a cup to a table</sub></td>
  </tr>
</table>

[How it works and results](hm_ddp/README.md#manipulation)

#### Quadruped: ANYmal C

<table>
  <tr>
    <td align="center"><img src="hm_ddp/docs/gifs/quadruped.gif" width="260" alt="Stand up and twist"><br><sub>Stand up and twist</sub></td>
    <td align="center"><img src="hm_ddp/docs/gifs/quadruped_trot.gif" width="260" alt="Trot, one long plan"><br><sub>Trot, one long plan</sub></td>
    <td align="center"><img src="hm_ddp/docs/gifs/mpc_trot.gif" width="260" alt="Trot under MPC, 40 N s push"><br><sub>Trot under MPC, 40 N s push</sub></td>
  </tr>
</table>

[How it works and results](hm_ddp/README.md#quadruped-anymal-c)

#### Humanoid walking: Unitree G1

<table>
  <tr>
    <td align="center"><img src="hm_ddp/docs/gifs/g1_mpc.gif" width="260" alt="Walk under MPC, 40 N s push"><br><sub>Walk under MPC, 40 N s push</sub></td>
    <td align="center"><img src="hm_ddp/docs/gifs/g1_errors.gif" width="260" alt="Noise, payload, slippery floor, weak motors, 20 N s push"><br><sub>Noise, payload, slippery floor, weak motors, 20 N s push</sub></td>
  </tr>
</table>

[How it works and results](hm_ddp/README.md#humanoid-walking-unitree-g1)

#### Motion tracking: Unitree G1

The solution of HM-iLQR for the whole motion, next to the recorded person:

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
  </tr>
</table>

[How it works and results](hm_ddp/README.md#motion-tracking-unitree-g1)

#### Flips: Unitree G1

<table>
  <tr>
    <td align="center"><img src="hm_ddp/docs/gifs/g1_backflip.gif" width="260" alt="Backflip"><br><sub>Backflip, solved from a rough sketch</sub></td>
    <td align="center"><img src="hm_ddp/docs/gifs/g1_frontflip.gif" width="260" alt="Forward flip"><br><sub>Forward flip</sub></td>
    <td align="center"><img src="hm_ddp/docs/gifs/g1_sideflip.gif" width="260" alt="Side flip"><br><sub>Side flip, after a recorded person</sub></td>
  </tr>
</table>

How it works and results: [backflip](hm_ddp/README.md#backflip-unitree-g1),
[forward and side flip](hm_ddp/README.md#forward-and-side-flip-unitree-g1)

### Part 2: HM-iLQR is not enough

Fingers have to let go and grip again, and gradients do not show the solver when. A random search finds the contacts,
and in most tasks HM-iLQR then improves the motion.

<table>
  <tr>
    <td align="center"><img src="hm_ddp/docs/gifs/sharpa_cube.gif" width="260" alt="Sharpa hand turns a magic cube"><br><sub>Sharpa hand turns a magic cube</sub></td>
    <td align="center"><img src="hm_ddp/docs/gifs/sharpa_hammer.gif" width="260" alt="Sharpa hand moves its grip along a hammer"><br><sub>Sharpa hand moves its grip along a hammer</sub></td>
    <td align="center"><img src="hm_ddp/docs/gifs/sharpa_pour.gif" width="260" alt="Sharpa hand repeats a human who pours from a cup"><br><sub>Sharpa hand repeats a human who pours from a cup</sub></td>
  </tr>
  <tr>
    <td align="center"><img src="hm_ddp/docs/gifs/sharpa_phone.gif" width="260" alt="Sharpa hand turns a phone over"><br><sub>Sharpa hand turns a phone over</sub></td>
    <td align="center"><img src="hm_ddp/docs/gifs/sharpa_balls.gif" width="260" alt="Sharpa hand lets two balls trade places"><br><sub>Sharpa hand lets two balls trade places</sub></td>
    <td align="center"><img src="hm_ddp/docs/gifs/sharpa_marker.gif" width="260" alt="Sharpa hand turns a marker"><br><sub>Sharpa hand turns a marker</sub></td>
  </tr>
  <tr>
    <td align="center"><img src="hm_ddp/docs/gifs/sharpa_egg.gif" width="260" alt="Sharpa hand turns an egg"><br><sub>Sharpa hand turns an egg</sub></td>
    <td align="center"><img src="hm_ddp/docs/gifs/sharpa_ball.gif" width="260" alt="Sharpa hand turns a ball"><br><sub>Sharpa hand turns a ball</sub></td>
    <td align="center"><img src="hm_ddp/docs/gifs/push_t.gif" width="260" alt="Push-T: a pusher slides a T onto its target"><br><sub>Push-T: a pusher slides a T onto its target</sub></td>
  </tr>
</table>

[How it works and results](hm_ddp/README.md#part-2-hm-ilqr-is-not-enough), also for the hand tasks of
[DexRetargetBench](hm_ddp/README.md#dexretargetbench) and a
[walk without a step schedule](hm_ddp/README.md#walk-without-a-step-schedule-experimental)

## Repository

| Folder | Contents |
| --- | --- |
| [`hm_ddp/`](hm_ddp/README.md) | The solver, the MPC and all the tasks above |

The MATLAB solvers that `hm_ddp/` replaces (`ddp/`: basic, augmented Lagrangian and
relaxed barrier DDP), the course material (`numerical_optimal_control/`), the sum-of-squares
code (`sum_of_squares/`), `tools/` and OptimTraj were removed. They are still in the git history,
for example `git checkout 28c68c4 -- ddp` or `git checkout b79b9ea -- sum_of_squares`.
