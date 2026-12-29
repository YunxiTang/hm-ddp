import numpy as np
import pytest

from hm_ddp.examples.optimize import systems
from hm_ddp.examples import both


@pytest.mark.parametrize("name, low, high", [("quadrotor3d", 0.2, 6.0), ("ur5e", -systems.UR5E_TORQUE, systems.UR5E_TORQUE)])
def test_control_limits_are_told_from_other_constraints(name, low, high):
    model, p, *_ = systems.SYSTEMS[name]()
    found = both.control_limits(p, model.nu)
    assert np.allclose(found[0], low) and np.allclose(found[1], high)


def test_mpc_follows_a_solution_and_stays_at_its_end():
    """The acrobot falls over within 2 s if the controller does not hold it."""
    model, opt, mpc, up, _, _ = both.system("acrobot", 4, 0.03)
    off = both.distances(model, mpc[0], opt[0])
    assert up and off.max() < 0.1 and off[len(opt[0]) - 1 :].max() < 0.02
    assert len(mpc[0]) == len(opt[0]) + round(both.AFTER / model.opt.timestep)


def test_results_are_sorted_by_method(tmp_path):
    for name, method in ("g1_squat", "hm_ilqr"), ("push_t", "search_hm_ilqr"), ("quadruped_walk", "search_hm_ilqr"), ("sharpa_pour", "search_hm_ilqr"):
        assert both.folders(name, tmp_path) == (tmp_path / "results" / method, tmp_path / "videos" / method)


def test_save_writes_both_files(tmp_path):
    model, *_ = systems.SYSTEMS["acrobot"]()
    xs, us = np.zeros((11, 4)), np.zeros((10, 1))
    both.save("task", "opt", model, xs, us, ((0, 0, 0), 5), K=np.zeros((10, 1, 4)), folder=tmp_path)
    data = np.load(tmp_path / "results" / "hm_ilqr" / "task_opt.npz")
    assert data["xs"].shape == (11, 4) and data["K"].shape == (10, 1, 4) and data["dt"] == model.opt.timestep
    assert (tmp_path / "videos" / "hm_ilqr" / "task_opt.mp4").stat().st_size > 0
