import mujoco
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from hm_ddp.examples.contact.hammer import CENTER, GRASP, HOLD, MASS, grasp, hand, shift, vertices
from hm_ddp.examples.contact.inhand import DT, FINE, REACHED


@pytest.fixture(scope="module")
def robot():
    return hand(DT / FINE)


@pytest.fixture(scope="module")
def held(robot):
    return grasp(robot)


def touching(model, x):
    """Names of the bodies of the hand that touch the hammer."""
    d = mujoco.MjData(model)
    d.qpos[:] = x[: model.nq]
    mujoco.mj_forward(model, d)
    hammer, out = model.body("hammer").id, set()
    for c in d.contact[: d.ncon]:
        bodies = model.geom_bodyid[[c.geom1, c.geom2]]
        if hammer in bodies:
            out.add(model.body(bodies[bodies != hammer][0]).name)
    return out


def test_hammer(robot):
    v = vertices()
    assert np.ptp(v, 0) == pytest.approx([0.338, 0.131, 0.032], abs=1e-3)  # a claw hammer of 34 cm
    body = robot.body("hammer")
    assert body.mass[0] == pytest.approx(MASS) and body.ipos == pytest.approx(CENTER)
    assert sorted(body.inertia) == pytest.approx([2.64e-4, 4.947e-3, 5.147e-3], rel=1e-2)
    # the pieces it collides with cover the whole hammer and are not much larger
    d = mujoco.MjData(robot)
    mujoco.mj_forward(robot, d)
    low, high = np.full(3, np.inf), np.full(3, -np.inf)
    for g in range(robot.ngeom):
        if robot.geom(g).name.startswith("piece"):
            mesh = robot.geom_dataid[g]
            piece = robot.mesh_vert[robot.mesh_vertadr[mesh] :][: robot.mesh_vertnum[mesh]]
            piece = d.geom_xpos[g] + piece @ d.geom_xmat[g].reshape(3, 3).T
            low, high = np.minimum(low, piece.min(0)), np.maximum(high, piece.max(0))
    whole = d.xpos[body.id] + v @ d.xmat[body.id].reshape(3, 3).T
    assert low == pytest.approx(whole.min(0), abs=1e-6) and high == pytest.approx(whole.max(0), abs=1e-6)


def test_grasp_holds_the_end_of_the_handle(robot, held):
    fingers = {name.split("_")[1] for name in touching(robot, held) if name.endswith(("_MP", "_DP"))}
    assert fingers == {"thumb", "index", "middle", "ring", "pinky"}
    # the fist is around the end of the handle, which points to the side of the little finger
    rot = Rotation.from_quat(held[25:29], scalar_first=True)
    end = held[22:25] + rot.apply([vertices()[:, 0].min(), 0, 0])
    d = mujoco.MjData(robot)
    d.qpos[:] = held[: robot.nq]
    mujoco.mj_forward(robot, d)
    tips = np.array([d.site_xpos[robot.site(f"right_{f}_fingertip").id] for f in ("index", "pinky")])
    assert tips[:, 1].min() < end[1] - HOLD < tips[:, 1].max() and end[1] > tips[:, 1].max()
    assert abs(rot.apply([1, 0, 0])[1]) > 0.95  # the handle lies across the palm
    d.qvel[:], d.ctrl[:] = held[robot.nq :], np.clip(GRASP, *robot.actuator_ctrlrange.T)
    mujoco.mj_step(robot, d, round(1 / robot.opt.timestep))
    assert np.linalg.norm(d.qpos[22:25] - held[22:25]) < 0.004


def test_shift(held):
    r = shift(0.03)
    assert r.success and r.placed > 3
    angle, distance = r.errors
    assert angle[0] == pytest.approx(0, abs=1e-3) and distance[0] == pytest.approx(30)
    assert angle[-1] < REACHED[0] and distance[-1] < 1000 * REACHED[1]
    # the hammer moved along its handle, towards the end that was in the fist
    rot = Rotation.from_quat(held[25:29], scalar_first=True)
    moved = rot.inv().apply(r.xs[-1, 22:25] - r.xs[0, 22:25])
    assert moved[0] == pytest.approx(-0.03, abs=0.01) and np.abs(moved[1:]).max() < 0.01
    m = hand()
    assert (r.us >= m.actuator_ctrlrange[:, 0]).all() and (r.us <= m.actuator_ctrlrange[:, 1]).all()
    assert r.xs[:, 24].min() > r.goal.pos[2] - 0.05  # never dropped
