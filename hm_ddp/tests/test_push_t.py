import numpy as np

from hm_ddp import MujocoCPU
from hm_ddp.examples.contact import push_t
from hm_ddp.examples.contact.hand_tasks import rollout


def test_coverage():
    x = np.r_[0, 0, push_t.GOAL, np.zeros(5)]
    assert push_t.coverage(x) == 1
    x[4] += 2 * np.pi
    assert push_t.coverage(x) > 0.999
    x[2] += 0.005
    assert 0.9 < push_t.coverage(x) < 0.97
    x[2] += 1
    assert push_t.coverage(x) == 0


def test_starts_are_away_from_the_target():
    for seed in range(20):
        x = push_t.start(seed)
        assert push_t.coverage(x) < 0.8 and (np.abs(x[:2]) < push_t.SPAN).all()


def test_push_t_is_solved_as_one_motion_and_followed():
    r = push_t.solve(1, threads=8)
    assert r.done and r.costs[-1] < r.costs[0] and np.abs(r.us).max() <= push_t.SPAN
    dyn = MujocoCPU(r.model, nthread=1)
    assert np.abs(rollout(dyn, r.xs[0], r.us) - r.xs).max() < 1e-9  # no gaps
    done, _ = push_t.perform(r, threads=8)
    assert done.done
