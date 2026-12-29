import numpy as np
import pytest

from hm_ddp import MujocoCPU
from hm_ddp.examples.optimize import backflip as B
from hm_ddp.examples.optimize.humanoid import g1
from hm_ddp.examples.optimize.systems import replay


def test_sketch_turns_once_in_the_air():
    m = B.planning_model()
    s = B.Sketch(m)
    assert B.turned(s.qs) == pytest.approx(-360, abs=1)
    air = np.flatnonzero(~s.on)
    assert np.all(np.diff(air) == 1) and 0.5 < len(air) * m.opt.timestep < 0.6


def test_turned_tells_a_flip_from_a_jump():
    xs = np.zeros((101, 7))
    xs[:, 3:7] = [B.pitch(a) for a in np.linspace(0, -2 * np.pi, 101)]
    assert B.turned(xs) == pytest.approx(-360)
    xs[:, 3:7] = [B.pitch(a) for a in 0.5 * np.sin(np.linspace(0, 2 * np.pi, 101))]
    assert B.turned(xs) == pytest.approx(0, abs=1e-6)


def test_solves_the_flip_from_the_sketch():
    """Four minutes or more. On the usual floor, and without helper forces in the result."""
    m, r, worst = B.solve()
    dyn = MujocoCPU(m)
    assert (m.geom_solimp[B.soles(m)] == g1().geom_solimp[B.soles(m)]).all()
    assert r.us.shape[1] == m.nu == 29
    assert np.abs(dyn.space.diff(dyn.step(r.xs[:-1], r.us), r.xs[1:])).max() < 1e-7
    assert worst <= 0 and (np.abs(r.us) <= m.actuator_forcerange[:, 1]).all()
    assert (np.abs(r.xs[:, m.nq + 6 :]) <= B.SPEED + 0.05).all()
    assert B.turned(r.xs) == pytest.approx(-360, abs=5)
    assert r.xs[-1, 2] > 0.7 and np.abs(r.xs[-1, m.nq :]).max() < 0.2
    # plain MuJoCo needs the feedback gains, since tiny differences grow during the flip
    assert np.abs(replay(m, r.xs[0], r.us, r.xs, r.K, dyn.space) - r.xs).max() < 1e-2
