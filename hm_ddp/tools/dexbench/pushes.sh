#!/bin/bash
# pushes.sh TASK_DIR SOLUTION.npz OUT_DIR THREADS SEED...: the same with our stand-in server, for tests on other random pushes. Not an official score.
set -u; HERE=$(cd "$(dirname "$0")" && pwd); T=$1; SOL=$2; O=$3; TH=$4; shift 4; mkdir -p "$O"; K=$O/pushes.sock; rm -f "$K"
export OMP_NUM_THREADS=1 PYTHONPATH=$H2R_BENCH/packages/h2r-io/src; PY=${PY:-$HERE/../../.venv/bin/python}
"$PY" "$HERE/server.py" --task "$T" --socket "$K" --seeds "$@" --save "$O/runs.npz" > "$O/server.log" 2>&1 &
V=$!; until [ -S "$K" ]; do sleep .5; kill -0 $V 2>/dev/null || { cat "$O/server.log"; exit 1; }; done
"$PY" "$HERE/${CTL:-control.py}" --socket "$K" --task "$T" --solution "$SOL" --threads "$TH" > "$O/controller.log" 2>&1; wait; grep "push seed" "$O/server.log"
