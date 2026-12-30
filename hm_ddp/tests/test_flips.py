import numpy as np
import pytest

from hm_ddp import MujocoCPU
from hm_ddp.examples.optimize import backflip, flips
from hm_ddp.examples.optimize.systems import replay


def test_sketches_turn_once_in_the_air():
    m = backflip.planning_model(gradual=True)
    for name in ("frontflip", "sideflip"):
        sketch, rise = flips.FLIPS[name]
        s = sketch(m, rise)
        air = np.flatnonzero(~s.on)
        assert flips.turned(s.qs) == pytest.approx(360, abs=10)
        assert np.all(np.diff(air) == 1) and 0.4 < len(air) * m.opt.timestep < 0.7
    assert backflip.turned(flips.Front(m).qs) > 0  # the other way than the backflip
    push = ~s.feet_on[:, 1] & s.feet_on[:, 0]
    assert push[: air[0]].any() and len(s.person["Hips"]) == len(s.qs)  # one leg pushes last


@pytest.mark.parametrize("name", [
    pytest.param("frontflip", marks=pytest.mark.xfail(
        raises=RuntimeError, reason="known failure: its last stage depends on an MPC run that often falls")),
    "sideflip"])
def test_solves_the_flip(name):
    """Five minutes or more for each. No gaps, all limits, and G1 stands at the end."""
    m, r, worst = flips.solve(name)
    dyn = MujocoCPU(m)
    assert r.us.shape[1] == m.nu == 29
    assert np.abs(dyn.space.diff(dyn.step(r.xs[:-1], r.us), r.xs[1:])).max() < 1e-7
    assert worst <= 0 and (np.abs(r.us) <= m.actuator_forcerange[:, 1]).all()
    assert flips.turned(r.xs) == pytest.approx(360, abs=15)
    assert r.xs[-1, 2] > 0.7 and np.abs(r.xs[-1, m.nq :]).max() < 0.3
    assert np.abs(replay(m, r.xs[0], r.us, r.xs, r.K, dyn.space) - r.xs).max() < 1e-2
