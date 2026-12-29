import numpy as np
import pytest

from hm_ddp import MujocoCPU
from hm_ddp.examples.contact import hand_tasks


@pytest.mark.parametrize("name", hand_tasks.TASKS)
def test_the_hand_holds_the_object_and_the_target_is_elsewhere(name):
    task = hand_tasks.TASKS[name]()
    x = task.grasp(task.model())
    task.begin(x)
    assert not task.lost(x) and not task.there(x)
    if name != "balls":
        # The egg lies tilted by 30 degrees, so its axis moves by less than it turns
        angle = 76 if name == "egg" else np.linalg.norm(task.turn)
        assert np.isclose(task.errors(x)[0], angle, atol=1)
        assert np.isclose(np.linalg.norm(np.rad2deg(task.missing(x))), task.errors(x)[0], atol=0.1)


def test_egg_is_solved_as_one_motion_and_followed():
    task, r = hand_tasks.solve("egg", threads=8, sweeps=3)
    assert r.costs[-1] < 0.995 * r.costs[0] and task.there(r.xs[-1])
    low, high = r.model.actuator_ctrlrange.T
    assert (r.us >= low).all() and (r.us <= high).all()
    dyn = MujocoCPU(r.model, nthread=1, substeps=task.substeps)
    assert np.abs(hand_tasks.rollout(dyn, r.xs[0], r.us) - r.xs).max() < 1e-9  # no gaps
    done, _ = hand_tasks.perform(task, r, threads=8)
    assert done.done
