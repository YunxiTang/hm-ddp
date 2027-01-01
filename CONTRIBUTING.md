# Contributing

Use Python 3.11 or newer. The package and tests live in `hm_ddp/`.

```sh
cd hm_ddp
uv sync --frozen
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl uv run --frozen pytest -q \
  tests/test_mpc.py tests/test_statespace.py tests/test_components.py \
  tests/test_features.py tests/test_both.py tests/test_motion_data.py
```

The EGL setting is for headless Linux; leave it unset on macOS. Video tests require
`ffmpeg`. Warp tests are optional and are skipped when `mujoco-warp` is absent.

CI runs the core checks above and builds the wheel and source distribution.
The full suite (`uv run --frozen pytest -q`, with the same environment settings)
also solves flips and many motion clips from scratch; individual tests take
several minutes. It can be enabled with `full_suite` in a manual CI run.
Recording-based tests also require the separately obtained files configured by
`HM_DDP_CMU_DIR`; they are marked as skipped when those inputs are unavailable.

Keep changes focused and include tests for behavior changes. For solver or MPC
issues, report the clip or model, Python and MuJoCo versions, NumPy/BLAS thread
settings, seed, timestep, controller parameters and a minimal reproduction.
Separate optimization feasibility from closed-loop execution and timing results.

Put local experiments, logs and render intermediates under `codex/`, which is
ignored by Git. Keep deliberate changes to published demos and reference results
separate from incidental output of local runs.

Contributions are provided under the project's Apache-2.0 license. Preserve
third-party notices and include the source and redistribution terms for new
models, datasets or media; see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
