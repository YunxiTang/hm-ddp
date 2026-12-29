import numpy as np
import pytest

from hm_ddp import MujocoCPU, Smoothed
from hm_ddp.examples.optimize import push, systems
from hm_ddp.examples.optimize.planar_quadrotor import make_model
from hm_ddp.smoothing import METHODS


@pytest.mark.parametrize("method", METHODS)
def test_small_changes_give_the_exact_jacobians(method):
    dyn = MujocoCPU(make_model(), nthread=2)
    rng = np.random.default_rng(0)
    x, u = rng.normal(size=(5, 6)), rng.uniform(0.1, 5, size=(5, 2))
    for a, b in zip(Smoothed(dyn, 1e-4, method=method).linearize(x, u), dyn.linearize(x, u)):
        np.testing.assert_allclose(a, b, atol=1e-5)


def test_states_with_rotations():
    model, p, xs, us, _ = systems.quadruped()
    dyn = MujocoCPU(model, nthread=4)
    A, B = dyn.linearize(xs[:2], us[:2])
    a, b = Smoothed(dyn, 1e-6, "fit").linearize(xs[:2], us[:2])
    assert a.shape == A.shape and b.shape == B.shape
    assert np.abs(a - A).max() < 0.01 * np.abs(A).max() and np.abs(b - B).max() < 0.01 * np.abs(B).max()


@pytest.mark.parametrize("method", METHODS)
def test_sees_a_contact_nearby(method):
    model, p, xs, us = push.push()
    dyn = MujocoCPU(model, nthread=2)
    assert dyn.linearize(xs[:1], us[:1])[0][0, 3, 0] == 0  # the ball's position does not move the box
    smooth = Smoothed(dyn, push.SIGMA, samples=200, method=method)
    assert smooth.linearize(xs[:1], us[:1])[0][0, 3, 0] > 0.5
    np.testing.assert_array_equal(smooth.step(xs[:1], us[:1]), dyn.step(xs[:1], us[:1]))  # not smoothed


def test_decay_ends_with_the_exact_jacobians():
    model, p, xs, us = push.push()
    dyn = MujocoCPU(model, nthread=2)
    smooth = Smoothed(dyn, push.SIGMA, "fit", decay=0.01)  # exact from the third call on
    first = smooth.linearize(xs[:1], us[:1])[0]
    smooth.linearize(xs[:1], us[:1])
    np.testing.assert_array_equal(smooth.linearize(xs[:1], us[:1])[0], dyn.linearize(xs[:1], us[:1])[0])
    smooth.reset()
    np.testing.assert_array_equal(smooth.linearize(xs[:1], us[:1])[0], first)


def test_arguments():
    dyn = MujocoCPU(make_model(), nthread=1)
    with pytest.raises(ValueError, match="samples"):
        Smoothed(dyn, 0.1, "fit", samples=14)
    with pytest.raises(ValueError, match="method"):
        Smoothed(dyn, 0.1, "other")
    with pytest.raises(ValueError, match="positive"):
        Smoothed(dyn, (0.1, 0, 0.1))


def test_push_needs_smoothing():
    _, exact = push.solve(smooth=False, threads=2)
    assert exact.converged and exact.xs[-1, 1] == 0  # nothing moved
    for method in METHODS:
        _, r = push.solve(smooth=True, method=method, threads=2)
        assert r.converged and r.max_violation < 1e-6
        assert abs(r.xs[-1, 1] - push.GOAL) < 2e-3 and r.cost < 0.01 * exact.cost
