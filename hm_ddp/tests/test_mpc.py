from dataclasses import replace

import numpy as np
import pytest

from hm_ddp import MPC, MujocoCPU
from hm_ddp.examples.optimize.mpc_trot import fine_plant, simulate
from hm_ddp.examples.optimize.systems import trot_problem


@pytest.fixture(scope="module")
def trot():
    model, p, *_ = trot_problem(1.2, 6)
    return model, p, MujocoCPU(model)


def test_plan_starts_at_the_measured_state(trot):
    _, p, dyn = trot
    c = MPC(dyn, p)
    c.plan(0, p.x0)
    x = p.x0.copy()
    x[20] += 0.2  # sideways speed
    xs, us, K = c.plan(2, x)
    np.testing.assert_allclose(xs[0], x, atol=1e-12)
    assert len(xs) == 41 and us.shape == (40, 12) and K.shape == (40, 12, 36)


@pytest.mark.parametrize("push", [None, (0, 30, 0), (-30, 0, 0)])
def test_trot_recovers_from_pushes(trot, push):
    """With computation delay and a plant with a finer time step than the plans."""
    model, p, dyn = trot
    pushes = [(100, push)] if push else []
    xs, us, _, up = simulate(MPC(dyn, p), fine_plant(model), p, pushes=pushes)
    assert up
    assert np.linalg.norm(xs[-1, :3] - p.goal[:3]) < 0.03


def test_late_plans_take_effect_late():
    """The old plan stays in use until the new one is ready, and planning waits for it."""

    class Recorder:
        def __init__(self, mpc):
            self.mpc, self.dyn, self.at = mpc, mpc.dyn, []

        def plan(self, t, x):
            self.at.append(t)
            return self.mpc.plan(t, x)

    model, p, *_ = trot_problem(0.4, 2)
    plant = fine_plant(model)

    def run(latency):
        c = Recorder(MPC(MujocoCPU(model, central=False), p, horizon=20))
        return simulate(c, plant, replace(p, N=12), extra_steps=0, latency=latency)[1], c.at

    on_time, at = run(0.02)
    assert at == [0, 2, 4, 6, 8, 10, 12]
    np.testing.assert_allclose(run(0.0)[0], on_time, atol=1e-9)
    # the plan started at step 4 takes 35 ms, so it is ready at step 8 instead of 6
    late, at = run(lambda i: 0.035 if i == 2 else 0.01)
    assert at == [0, 2, 4, 6, 10, 12]
    np.testing.assert_allclose(late[:6], on_time[:6], atol=1e-9)
    assert np.abs(late[6:8] - on_time[6:8]).max() > 1e-6


def test_recorder_preserves_fine_states_and_applied_substep_controls(trot):
    model, p, dyn = trot
    plant = fine_plant(model)
    fine_states, fine_controls = [], []

    def record(x, u):
        fine_states.append(x)
        fine_controls.append(u)

    xs, us, _, _ = simulate(MPC(dyn, p, horizon=10), plant, replace(p, N=4),
                             extra_steps=0, fallen=None, recorder=record)
    substeps = round(dyn.dt/plant.opt.timestep)
    assert len(fine_states) == 4*substeps
    np.testing.assert_array_equal(np.array(fine_states)[substeps-1::substeps], xs[1:])
    np.testing.assert_array_equal(np.array(fine_controls)[substeps-1::substeps], us)
