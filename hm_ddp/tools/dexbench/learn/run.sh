#!/bin/sh
# Learn corrections for one task: hand motion, HM-iLQR commands, policy, and 8 runs in ordinary MuJoCo.
#
#   cd hm_ddp && sh tools/dexbench/learn/run.sh TASK DIR [THREADS] [MINUTES] [SEED]
#
# TASK is a prepared task package, DIR gets all results. Needs an NVIDIA GPU, H2R_BENCH (the h2r-bench folder)
# and FLASHSAC (a clone of github.com/Holiday-Robot/FlashSAC). The same settings are used for every task.
set -e
task=$1 dir=$2 threads=${3:-8} minutes=${4:-30} seed=${5:-1}
here=tools/dexbench/learn
export OMP_NUM_THREADS=1
learn="uv run --extra warp --with torch --with gymnasium --with omegaconf python -u"
uv run python "$here/hand.py" "$task" "$dir"
uv run python "$here/commands.py" "$task" "$dir" "$threads"
$learn "$here/train.py" "$dir" "$seed" "$minutes"
$learn "$here/replay.py" "$dir" 8
