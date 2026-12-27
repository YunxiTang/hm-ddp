# Plan: fixing the limitations of HM-iLQR

Status: 26 December 2026. The current limitations are listed in
[hm_ddp/README.md](hm_ddp/README.md#limitations).

## Next

`nvidia-smi` works again, and the 9 Warp tests pass on CUDA (26 December 2026). Choose from the open
items below.

All other tests have run on the solver of commit `6774a70`. Only the three known failures of section 3
remain.

## Done

- [x] Restarts when a solve gets stuck at an infeasible point
- [x] Constraint Jacobians are optional, models may have actuator states, and any phase count works
- [x] Less foot creep in the trot (`--impratio 30 100`)
- [x] ANYmal walks without a foot schedule (`examples/quadruped_walk.py`, experimental)
- [x] Merging phases no longer accepts a motion in which the robot fell
- [x] A valid walk without a foot schedule for 9 of 10 new seeds (section 1)
- [x] Five more G1 clips, 13 in all (section 6)
- [x] G1 backflip, solved from a sketch (`examples/backflip.py`)
- [x] Forward flip and side flip (`examples/flips.py`), the side flip after a CMU recording
- [x] A solution and an MPC run for each task (`examples/both.py`)
- [x] Backflip on the usual planning floor: the solve starts from an MPC run on that floor. Stiffening
      the floor step by step had stopped at 8.3 mm instead of 3 mm; the reason is not known

## 1. Reliable walking without a foot schedule

On the Mac, 5 of the 8 seeds tried give a valid walk, up from 2 of 5. Of the other three, two have
footholds out of reach, and the refinement of the third diverges.

On the Linux PC (25 December 2026) the same 8 seeds give 6 valid walks, and not the same ones: 4,
22, 25, 26, 41 and 44, not 42 (not valid at the softest friction) and 43 (footholds 11 cm out of
reach). They go 0.58 to 0.97 m, and the feet slide 47 to 51 cm in total, or 100 cm with seed 25,
which is only valid at the softest friction. A seed takes 15 to 25 minutes with 8 running at once
on 4 threads each, of which the search takes 2.

- [x] Allow more iterations, and skip walks with footholds out of reach
- [x] Make the search step with the foot that lags furthest, and turn long drags into steps
- [ ] Walk the whole metre: the walks now end after 0.6 to 1.0 m, because the search gets no
      further in its 5.5 s
- [x] Solve a failed stage again from where it stopped, and then with smoothed Jacobians
      (section 5). Of the 8 seeds, 7 are now valid on the Linux PC: 42 is new (valid up to
      impratio 30), and 4 and 26 now reach impratio 45. The feet slide 43 to 56 cm in total, and
      100 cm with seed 25, which stays at impratio 10. Solving again helped in 2 of 5 stages and
      smoothing in 1 of 3.
- [x] Find out why the refinement gets stuck, and make it converge at one friction setting. MuJoCo
      switches a contact force on at once, and its friction has kinks; the solver is drawn onto
      both. `refine` now solves twice at impratio 45: freely, and then with the contact pattern
      of that motion kept (`ContactPattern`), with `Options.damping` and a finite-difference step
      of 1e-8. This replaces the friction stages, the second tries and the smoothed Jacobians.

      | Seed | Before (impratio, sliding) | Now, all converged at impratio 45 |
      | --- | --- | --- |
      | 4 | 45, 53 cm | 49 cm, 41 s |
      | 25 | 10, 111 cm | 79 cm, 59 s |
      | 26 | 45, 58 cm | 47 cm, 64 s |
      | 42 | 30, 67 cm | 53 cm, 33 s |

      The times are without the search. Seeds 22, 41 and 44 converge too, with 53 to 54 cm, and
      the torques of all seven reproduce the plan exactly when simulated again. Sliding now counts every step in which a foot touches the
      floor; before, it had to be 3 mm deep, so the figures above in this section are 7 to 14 cm
      too low.
- [x] Make the refinement faster: about a minute per seed, was 15 to 25
- [x] Limit the speed of standing feet (`NoSlip`, `--slip`). It needs a third solve from the
      converged walk, converges down to 8 cm/s and gains 2 to 4 cm: most of the sliding is creep of
      1 to 2 cm/s under load.
- [x] Less creep, with stiffer friction (`--impratio 100`, now the default). The second solve now has
      one step per phase, so that the contact pattern survives the change of friction, and contacts
      that block it are switched (`ContactPattern.switched`). If it still fails, it goes through
      impratio 45. All 17 seeds above and below are valid, and slide 40 to 57 cm.
- [x] Fix the sketch of a walk that ends with a foot in the air: the end of that step was never set,
      so the leg followed whatever was in memory. Only seed 25 had this; its figures above are wrong.
      It now slides 48 cm.
- [x] Measure the goal on 10 new seeds. 50 to 59 at impratio 45: 9 valid, 51 to 67 cm of sliding. They
      then served to improve the method. 60 to 69 with the final one: 9 valid, all but 68, with 42 to
      57 cm, 47 cm in the median, and 7 of them at most 50 cm.
- [x] Add an option to try seeds until one works (`--tries`; not yet run to the end)

Goal: at least 7 of 10 new seeds give a valid walk, with at most 50 cm of sliding over all four feet
(reached on 26 December 2026: exactly 7).

## 2. Magic cube in the Sharpa hand

- [x] Move the shared parts of both random searches into `hm_ddp/search.py`
- [x] Average the best samples, as the walking search does (`Settings.rounds`). No clear gain on the Linux
      PC: 11 of 20 tries without it, 13 with one round and 13 with two. Of the same tries, one round
      gains 4 and loses 2, two rounds gain 5 and lose 3. It stays off. `back` works in 1 of 12.
- [ ] Find another way to 16 of 20. `back` needs it most.

- [x] Five more objects (`hand_tasks.py`), each solved as one motion: search in the planning model, then HM-iLQR
      from the end backwards. The phone and the marker gain little (3 %).
- [x] The same for the cube and the hammer. With the quicker contacts below, only the hammer
      still needs a correction at the end, in 1 of 5 runs.
- [x] Push-T (`push_t.py`), with the same method
- [ ] Follow the solutions of the hand and of Push-T with `MPC`, which loses the contact, instead of a search

Goal: 16 of 20 tries (now 11), and 5 of 9 with 30 % less friction (now 1).

## 3. CUDA check and benchmark

Run on 25 December 2026 on a laptop with an RTX 4060 (8 GB) and an i9-14900HX (32 threads), with
Warp 1.20.1. The numbers are in `hm_ddp/benchmark_gpu.json` (not committed).

- [x] The Warp tests pass on CUDA (9 passed)
- [x] Benchmark of simulation, copying and the backward pass

Times in ms, GPU against all CPU threads:

- `quadruped`, 2,048 worlds: a step takes 0.7 on the GPU and 3.5 on the CPU, a rollout of 50 steps
  39 and 90. Linearizing 100 steps takes 6 and 15.
- `hand`, 2,048 worlds: the GPU is slower. A step takes 17 and 8, a rollout 438 and 245. The two
  also differ by up to 3e-3 after one step, against 8e-6 for `quadruped`.
- Copying the states of one step takes 0.1 to 0.8, far less than the step except for `planar_quadrotor`.
- The backward pass of 100 steps takes 2.2 for `quadruped` and 6.3 for `hand`, less than linearizing.

On this PC, 3 CPU tests fail that pass on the Mac (`test_steps[charleston]`,
`test_system_converges_and_replays[quadruped_trot]`, `test_walks_with_noise_on_a_different_robot`),
each by a small margin. The cause has not been found; rounding that differs between the two
processors is the likely one.

- [ ] Find out why, and make the three tests pass on both

## 4. GPU speed

- [ ] Run the walking search on the GPU without copying states to the CPU. The benchmark promises
      about twice the speed on this GPU, and 4,096 samples were barely better than 1,024, so the
      gain is time, not quality.

Dropped after the benchmark: the cube search on the GPU (the GPU is slower for the hand), and the
backward pass on the GPU (it is not the bottleneck).

Tried on 27 December 2026 and dropped: Newton 1.9 with hydroelastic contact, through its MuJoCo solver.

- With the usual `solimp` (0.95), the many contact points of one surface act like a lock: a foot pressed 0 to
  1 mm into the floor always gets a force equal to its weight. The first numbers for the egg came from this setting,
  and from motions made for softer contacts, so they say little about hydroelastic contact.
- With `solimp` at 0.001 the force of the foot grows by 50 N/mm (63 by hand), but G1 does not stand: the
  simulation diverges. The same holds for 0.01, 0.05 and 0.2, with stiffnesses of 1e7 and 1e8.
- On five G1 motions, no setting had G1 standing and better Jacobians than MuJoCo. The settings with 1 to 2 % error
  were those in which the feet did not carry the weight properly.
- Newton's ordinary contacts do solve the egg and the cube, but give no better Jacobians on G1. Its other solvers were
  not tried. Worth another look if hydroelastic contact works with its MuJoCo solver at 10 ms steps.

Found on the way: the fingertips of the planning model are so soft that they sink into the objects by 0.7 to 1.9 mm
in the median and by 7 to 19 mm at most, on the solutions for the cube, egg, hammer and marker.

- [x] Stiffer contacts in the planning model: two simulation steps of 5 ms for each step, with a time constant of 10 ms.
      The deepest overlap falls to 3 to 5 mm, and follow runs reach the target more often. The balls slip out of their
      grasp with it and keep the soft contacts; from another grasp, 1 of 8 follow runs worked.
- [x] Faster line search at contacts (`all_steps`, `reg_first`), and stored Jacobians (`keep`)

## 5. Smoothed Jacobians

`hm_ddp/smoothing.py` averages the Jacobians over random changes of the state and the control
(Suh, Pang and Tedrake, arXiv:2109.05143), as an option for any backend. In `examples/push.py` it
makes a ball push a box that it does not touch at the start, which the exact Jacobians cannot.

- [x] `Smoothed`, with a decay. `"difference"` (central differences with a large step) costs as
      much as the exact Jacobians; the paper's `"fit"` and `"average"` cost 2 and 8 times that.
      On `quadruped` a solve takes 3.5 s exact, 4.6 s with `"difference"` and 9.4 s with `"fit"`.
- [x] Try it on the refinement of the walk with stiff friction: no clear gain. Three stages that
      were not valid in the baseline (8 steps per phase), each solved again in three ways:

      - seed 4, impratio 45: valid with `"difference"`, sigma (5e-3, 5e-2, 2), then exact
        (164 s, 43 cm of sliding). Not valid with exact twice, nor with 3 restarts.
      - seed 26, impratio 45: valid with exact twice (516 s, 43 cm). Smoothed then exact ends
        just short of valid after 893 s. Not valid with restarts.
      - seed 25, impratio 30: none is valid. Exact twice ends just short of it after 740 s.

      Sigma 5 and 25 times smaller did not help seed 4. The smoothed solve itself always ended
      with gaps between the phases, so its part may be a change of the starting point, not
      better Jacobians.
- [ ] Try it on the cube without the random search

`refine` no longer uses them: the stages above got stuck on contact switches, which section 1 now
deals with directly.

## 6. More G1 motions

- [x] Add `signals`, `balance`, `boxing`, `walk` and `sweep` from the CMU database. All five plans are
      within the limits, and G1 completes all five without a push.
- [x] Add `chicken` and `chop`, 15 clips in all. With a fixed MPC delay of 30 ms, G1 falls in 1 of 6 runs
      with a push. With plans of 60 to 150 ms on a busy PC, `chicken` falls even without one.
- [ ] Make `balance` independent of rounding: `test_steps[balance]` passes on the Linux PC by default and
      fails with `OMP_NUM_THREADS=1`, already in commit `25de8a3`.
- [ ] Find out why pushes make G1 fall in 6 of 15 runs with these clips (`boxing` in 2 of 3). On the
      Linux PC an MPC plan takes about 30 ms and the next is due after 20 ms. Simulate without that
      delay to see whether it is the cause.
- [ ] Keep the contact pattern for G1's feet, as section 1 does for ANYmal's. A soccer kick
      (`10_01`), a march (`20_07`) and sword play (`02_08`) were left out, because differences in the
      last digit decide whether G1 falls. Each foot has four contact balls that switch on and off.
      Playing the clips slower, damping, and the two solves of the walk did not help.

## Not planned

- Solutions remain local.
- A single plan still needs `MPC` to handle pushes.
