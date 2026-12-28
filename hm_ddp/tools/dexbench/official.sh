#!/bin/bash
# official.sh TASK_DIR SPEC_DIR SOLUTION.npz OUT_DIR THREADS SEEDS: the benchmark's own server and scoring, with our controller.
# Needs H2R_BENCH (the h2r-bench repository). SEEDS: 0,1,2,... ; CTL=control.py for the faster controller.
set -u; HERE=$(cd "$(dirname "$0")" && pwd); T=$(realpath "$1"); P=$(realpath "$2"); SOL=$(realpath "$3"); O=$(realpath -m "$4"); TH=$5; N=$6; mkdir -p "$O"; K=$O/bench.sock; rm -f "$K"
export OMP_NUM_THREADS=1; PY=${PY:-$HERE/../../.venv/bin/python}; H2R=${H2R:-$H2R_BENCH/.venv/bin/h2r-bench}
(cd "$H2R_BENCH" && env -u PYTHONPATH -u VIRTUAL_ENV "$H2R" evaluate-server task="$T" spec="$P" mode=sim backend=mujoco workers=4 "seeds=[$N]" timeout_s=600 video.enabled=false socket="$K" output="$O/run") > "$O/server.log" 2>&1 &
V=$!; until [ -S "$K" ]; do sleep .5; kill -0 $V 2>/dev/null || { cat "$O/server.log"; exit 1; }; done
"$PY" "$HERE/${CTL:-control_hard.py}" --socket "$K" --task "$T" --solution "$SOL" --threads "$TH" > "$O/controller.log" 2>&1; wait
env -u PYTHONPATH -u VIRTUAL_ENV "$H2R" score-evaluation --run "$O/run" --spec "$P" --output "$O/score"
