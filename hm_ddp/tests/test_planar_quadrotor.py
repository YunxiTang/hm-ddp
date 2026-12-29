import dataclasses
from pathlib import Path

import numpy as np
import pytest
from scipy.io import loadmat

from hm_ddp import HMDDP, MujocoCPU, Options
from hm_ddp.examples.optimize.planar_quadrotor import initial_guess, make_model, make_problem, path

# solution of the former MATLAB solver, ddp/al_barrier/Planar_Quadrotor in the git history
MATLAB = Path(__file__).parent / "data/matlab_planar_quadrotor"


@pytest.fixture(scope="module")
def dyn():
    d = MujocoCPU(make_model(), nthread=2)
    yield d
    d.close()


# The problem has two local optima: weaving between the obstacles, or passing over
# both upper ones. Single shooting ends up in the second from this guess.
BETWEEN, OVER = 21.91654, 22.07042


@pytest.mark.parametrize("phases, cost", [(1, OVER), (10, BETWEEN), (100, BETWEEN), (600, BETWEEN)])
def test_solves_for_any_phase_count(dyn, phases, cost):
    p = make_problem()
    r = HMDDP(dyn, p, Options(phases=phases)).solve(*initial_guess(p))
    assert r.converged
    assert r.max_violation < 1e-6
    assert r.terminal_error < 1e-6
    # the returned trajectory really follows the dynamics
    assert np.abs(dyn.step(r.xs[:-1], r.us) - r.xs[1:]).max() < 1e-7
    assert r.cost == pytest.approx(cost, abs=1e-4)


def test_no_worse_than_matlab(dyn):
    """The MATLAB terminal constraint is effectively soft, so compare without it."""
    X = loadmat(MATLAB / "x_sol.mat")["xsol"].T
    U = loadmat(MATLAB / "u_sol.mat")["usol"].T
    p = dataclasses.replace(make_problem(), terminal_idx=())
    r = HMDDP(dyn, p, Options()).solve(*initial_guess(p))
    assert r.converged and path(r.xs[:-1], r.us).max() < 1e-6
    assert r.cost <= p.cost(X, U, dyn)
    assert np.abs(r.xs - X)[:, :3].max() < 0.05


def scenario(monkeypatch, obstacles, x0, xf):
    import hm_ddp.examples.optimize.planar_quadrotor as q

    monkeypatch.setattr(q, "OBSTACLES", np.array(obstacles))
    return dataclasses.replace(make_problem(), x0=np.array(x0), xf=np.array(xf))


def test_terminal_multipliers_do_not_cycle(dyn, monkeypatch):
    """Skipping the inner step after a multiplier update used to cause a limit cycle."""
    p = scenario(
        monkeypatch,
        [[2.00709, 2.27028, 0.6], [2.78650, 1.26919, 0.5], [3.88710, 1.95400, 0.6]],
        [4.96621556, 1.72759741, 0.20281049, 0.03814331, -0.17026828, 0],
        [3.29756213, 0.58267734, 0, 0, 0, 0],
    )
    r = HMDDP(dyn, p, Options()).solve(*initial_guess(p))
    assert r.converged and r.terminal_error < 1e-6


def test_restarts_get_past_a_blocked_guess(dyn, monkeypatch):
    """The straight-line guess passes between two obstacles that overlap."""
    p = scenario(
        monkeypatch,
        [[1.75139, 1.84209, 0.6], [3.18076, 1.04930, 0.5], [3.75648, 1.95988, 0.6]],
        [4.40746291, 0.84101606, 0.19027023, 0.45626725, -0.21579884, 0],
        [2.58376812, 2.26039571, 0, 0, 0, 0],
    )
    r = HMDDP(dyn, p, Options(restarts=0)).solve(*initial_guess(p))
    assert r.status == "infeasible" and r.max_violation > 1e-3
    r = HMDDP(dyn, p, Options()).solve(*initial_guess(p))
    assert r.converged and r.restarts > 0 and r.max_violation < 1e-6


def test_impossible_goal_is_reported_as_infeasible(dyn, monkeypatch):
    p = scenario(monkeypatch, [[2.0, 2.0, 0.6], [3.0, 1.0, 0.5], [4.0, 2.0, 0.6]],
                 [5.0, 2.5, 0.2, 0, 0, 0], [2.0, 1.6, 0, 0, 0, 0])  # inside the first obstacle
    r = HMDDP(dyn, p, Options(restarts=2)).solve(*initial_guess(p))
    assert r.status == "infeasible" and max(r.max_violation, r.terminal_error) > 1e-3


def test_damping_reaches_the_same_solution(dyn):
    p = make_problem()
    r = HMDDP(dyn, p, Options(phases=100, damping=True)).solve(*initial_guess(p))
    assert r.max_gap == 0  # one continuous simulation in the end
    assert r.converged and r.kinks == 0  # the dynamics are smooth, so it does not end on a kink
    assert np.abs(dyn.step(r.xs[:-1], r.us) - r.xs[1:]).max() < 1e-7
    assert r.cost == pytest.approx(BETWEEN, abs=1e-4)


@pytest.mark.parametrize("damping", [False, True])
def test_steps_outside_are_refused(dyn, damping):
    p = make_problem()
    xs, us = initial_guess(p)
    free = HMDDP(dyn, p, Options(phases=100, restarts=0)).solve(xs, us)
    i = int(np.argmax(np.abs(free.xs).max(0) - np.abs(xs).max(0)))  # the state that grows most
    limit = 0.5 * (np.abs(free.xs[:, i]).max() + np.abs(xs[:, i]).max())
    assert np.abs(free.xs[:, i]).max() > limit + 0.05
    seen = []

    def inside(X, U):
        seen.append(X.shape)
        return np.abs(X[..., i]).max(-1) < limit

    held = dataclasses.replace(p, inside=inside)
    r = HMDDP(dyn, held, Options(phases=100, restarts=0, max_outer=3, damping=damping)).solve(xs, us)
    assert seen and all(len(shape) == 3 for shape in seen)  # asked about each batch of step sizes
    assert np.abs(r.xs[:, i]).max() < limit


def test_damping_ends_on_a_kink():
    """Lowering a ball onto the floor. The best motion touches down where the contact force
    switches on, so the gradient does not vanish there and small gaps stay behind."""
    import mujoco

    from hm_ddp import Problem
    from hm_ddp.examples.optimize.systems import bounds

    model = mujoco.MjModel.from_xml_string("""<mujoco><option timestep="0.01"/><worldbody>
      <geom type="plane" size="1 1 1"/>
      <body><joint name="z" type="slide" axis="0 0 1"/><geom type="sphere" size="0.03" mass="2"/></body>
    </worldbody><actuator><motor joint="z"/></actuator></mujoco>""")
    path, path_jac = bounds([40.0], 2)
    x0, goal, N, hold = np.array([0.08, 0.0]), np.array([0.029, 0.0]), 60, np.array([2 * 9.81])
    p = Problem(x0, goal, N, Q=np.diag([10.0, 0.1]), R=1e-3 * np.eye(1), Qf=np.diag([100.0, 1.0]),
                path=path, path_jac=path_jac, uref=hold)
    s, ball = np.linspace(0, 1, N + 1)[:, None], MujocoCPU(model, nthread=1, eps=1e-8)
    r = HMDDP(ball, p, Options(phases=10, restarts=0, damping=True)).solve((1 - s) * x0 + s * goal, np.tile(hold, (N, 1)))
    assert r.converged and r.kinks > 0 and r.max_gap == 0
    assert np.abs(ball.step(r.xs[:-1], r.us) - r.xs[1:]).max() < 1e-12
    assert r.cost < 0.00295
