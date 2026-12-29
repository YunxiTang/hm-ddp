import mujoco
import numpy as np
import pytest

from hm_ddp.examples.contact.retarget_hand import CLEAR, DT, FINGERS, PADS, SUB, demo, errors, guess, scene, success, track


@pytest.fixture(scope="module")
def rec():
    return demo()


@pytest.fixture(scope="module")
def sketch(rec):
    return guess(rec)


def test_demo(rec):
    assert len(rec.t) == 657 and np.isclose(rec.t[1], DT)
    lift = rec.cup[:, 2] - rec.cup[0, 2]
    assert 0.05 < lift.max() < 0.07 and abs(lift[-1]) < 0.002  # the cup is lifted 6 cm and set down again
    assert np.allclose(np.linalg.norm(rec.cup[:, 3:], axis=1), 1)


def test_scene(rec):
    m = scene(rec=rec)
    assert (m.nq, m.nv, m.nu) == (35, 34, 28) and np.isclose(m.opt.timestep, DT / SUB)
    assert np.isclose(m.body("object_tool").mass[0], 0.15)
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    base = m.body("right_hand_C_MC").id
    assert np.allclose(d.xpos[base], rec.wrist_pos[0]) and np.allclose(d.xmat[base].reshape(3, 3), rec.wrist_rot[0].as_matrix())
    assert np.isclose(scene(friction=0.8, rec=rec).geom_friction[0, 0], 0.8 * m.geom_friction[0, 0])


def test_sketch_is_clear_and_near_the_human(rec, sketch):
    m = scene(DT, rec=rec)
    d = mujoco.MjData(m)
    hand = np.array([m.body(i).name.startswith("right_") for i in range(m.nbody)])
    sites = [m.site(f"right_{f}_fingertip").id for f in FINGERS]
    lo, hi = m.jnt_range[7:].T
    off = []
    for i in range(0, len(sketch.ref), 3):
        d.qpos[:] = sketch.ref[i, : m.nq]
        mujoco.mj_forward(m, d)
        for c in d.contact[: d.ncon]:  # nothing of the hand is inside anything
            if hand[m.geom_bodyid[[c.geom1, c.geom2]]].any():
                assert c.dist > -1e-4, (i, m.geom(c.geom1).name, m.geom(c.geom2).name)
        q = sketch.ref[i, 13:35]
        assert (q > lo + 0.02).all() and (q < hi - 0.02).all()  # and no finger joint rests on a limit
        off.append([np.linalg.norm(d.site_xpos[s] + d.site_xmat[s].reshape(3, 3) @ PADS[f] - rec.tips[i, k]) for k, (f, s) in enumerate(zip(FINGERS, sites))])
    assert np.mean(off) < 0.012 and CLEAR > 0
    assert (sketch.guess >= sketch.low).all() and (sketch.guess <= sketch.high).all()
    held = sketch.grip.max(1) > 0.5
    assert held[200:400].all() and not held[:60].any() and not held[-100:].any()


def test_track(sketch):
    """The cup follows the demo's within the benchmark's limits, at every frame and on average."""
    xs, us, tracker = track(sketch)
    assert success(sketch, xs) == (True, True)
    pos, ang = errors(sketch, xs)
    assert pos.mean() < 0.02 and ang.mean() < 10 and pos[-1] < 0.03
    assert (us >= sketch.low).all() and (us <= sketch.high).all()
    assert len(tracker.improved) == len(sketch.guess) // tracker.every + 1
