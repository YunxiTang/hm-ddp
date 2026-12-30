# DexRetargetBench

Code that solves tasks of [DexRetargetBench](https://dexretargetbench.github.io/) (`h2r-bench`, tested with
`78a2a2d`). Prepare a task with the benchmark's own commands (`preprocess-human-demo`, `prepare-task`,
`prepare-metrics`). This needs the dataset and MANO; neither is included here.

## Learning the corrections

`learn/` trains a policy that corrects planned commands, after [LeanRetarget](https://arxiv.org/abs/2612.40583), for tasks
with one or two hands and one or two objects without hinges. The method is theirs in outline; the differences are the hand
motion with palm contact, the finger forces in the commands, and HM-iLQR for the commands. The policy is trained with the
authors' code of [FlashSAC](https://github.com/Holiday-Robot/FlashSAC) (MIT), which is not included. If that does not solve
the task in time, PPO tries it for as long, with everything else unchanged:

```sh
export H2R_BENCH=/path/to/h2r-bench OMP_NUM_THREADS=1
git clone https://github.com/Holiday-Robot/FlashSAC && export FLASHSAC=$PWD/FlashSAC   # tested with 87edc90
sh tools/dexbench/learn/run.sh $TASK out/learn 14
```

| File | Content |
|---|---|
| `learn/task.py` | Task loader, planning model (`stiffen`), cheap model, and initial IK |
| `learn/hand.py` | The hand's motion for the whole recording, by geometry alone, smoothed |
| `learn/commands.py` | The finger forces that carry the object, and HM-iLQR for the commands with which the hand follows its motion |
| `learn/env.py` | The simulation on the GPU: what the policy sees, the reward, and where attempts start and end |
| `learn/agent.py`, `learn/train.py` | FlashSAC, starting from no correction, and the training. It is judged in the exact model. What is judged and kept is a running average of the policy |
| `learn/ppo.py` | PPO, for the tasks that FlashSAC does not solve |
| `learn/replay.py` | The policy in ordinary MuJoCo |

Training takes at most 30 minutes by default, and as long again if PPO is needed, and needs an NVIDIA GPU; we used an RTX 4060 laptop GPU with 8 GB. There are no
pushes in the training or in the check, so these are not benchmark scores.
