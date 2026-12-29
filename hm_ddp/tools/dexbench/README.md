# DexRetargetBench

Code that solves tasks of [DexRetargetBench](https://dexretargetbench.github.io/) (`h2r-bench`, tested with
`78a2a2d`): two Sharpa Wave hands on free wrists repeat what two human hands do with objects.
The results are in the [main README](../../README.md#dexretargetbench).

Prepare a task with the benchmark's own commands (`preprocess-human-demo`, `prepare-task`, `prepare-metrics`).
This needs the dataset and MANO; neither is included here. Then:

```sh
export H2R_BENCH=/path/to/h2r-bench OMP_NUM_THREADS=1
PY="uv run python"; HERE=tools/dexbench; TASK=...; SPEC=...       # task package and its metric spec

$PY $HERE/beam.py $TASK motion 1 14 H=80 knots=7 turn=8 mm=40 deg=27 tries_max=12   # search: name, seed, threads
$PY $HERE/margin.py $TASK motion.npz motion_m.npz 14 5                # optional: away from the limits, 5 minutes
$PY $HERE/grip.py $TASK motion.npz motion_g.npz 14 9                  # optional: firmer against steady pushes
$PY $HERE/refine.py $TASK motion.npz motion_r.npz 14 5                # optional: HM-iLQR
$PY $HERE/hold.py $TASK 5 100 motion motion_g                         # blind runs under 100 pushes, up to 5 s
$HERE/pushes.sh $TASK motion_g.npz out/pushes 14 20 21 22             # closed loop, our stand-in for the server
$HERE/official.sh $TASK $SPEC motion_g.npz out/official 14 0,1,2,3,4,5,6,7,8,9   # the benchmark's server and scores
```

| File | Content |
|---|---|
| `bench.py` | The task as a planning model. The wrists' servo is matched to the benchmark's explicit one (`stiffen`) |
| `track.py`, `quick.py` | Tracking cost, start from the recording, and a cheaper model for the search |
| `beam.py` | The search: six motions side by side, checked with nudged objects; goes back when an object is too far off |
| `margin.py`, `grip.py` | Random improvement of a motion: away from the limits, or under 32 steady random pushes |
| `improve.py`, `refine.py` | HM-iLQR on a motion |
| `control.py`, `control_hard.py` | Controllers that follow a motion: a fast one, and a slower one with a wider search |
| `server.py`, `pushes.sh`, `hold.py` | Our own tests. They are not official scores |
| `official.sh`, `official2qs.py`, `film.py` | Official runs, their joint positions, and videos |

`server.py`, `official2qs.py` and `film.py` need `$H2R_BENCH/packages/h2r-io/src` in `PYTHONPATH`.
The simulation waits for the controller, so nothing here runs in real time.

The benchmark supports only Linux on x86_64, so prepare the tasks and run `official.sh` there. We have run these tools only on
Linux. On a Mac, the others need only a prepared task and the `h2r-bench` folder for its reader, but that is untested.
