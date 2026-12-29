import numpy as np
import pytest

from hm_ddp.examples.contact import quadruped_walk as W
from hm_ddp.examples.optimize.systems import anymal


def test_footholds_keep_steps_and_drop_noise():
    _, _, feet = W.start()
    found = np.tile(feet, (200, 1, 1))
    found[50:70, 0, 2] += 0.05  # a step of 20 cm
    found[50:70, 0, 0] += np.linspace(0, 0.2, 20)
    found[70:, 0, 0] += 0.2
    found[90:94, 1, 2] += 0.05  # too short
    found[40:160, 2, 2] += 0.05  # too long: only the part that travels is kept
    found[100:120, 2, 0] += np.linspace(0, 0.2, 20)
    found[120:, 2, 0] += 0.2
    target, swings = W.footholds(found, feet)
    assert swings[0] == [(50, 70)] and swings[1] == swings[3] == []
    (a, b), = swings[2]
    assert b - a == 45 and a <= 100 and b >= 120
    assert np.allclose(target[-1, 0] - feet[0], [0.2, 0, 0], atol=1e-9)
    down = target[..., 2] <= feet[:, 2] + 1e-12
    still = np.abs(np.diff(target[..., :2], axis=0)).max(-1) < 1e-12
    assert (still | ~(down[1:] & down[:-1])).all()  # a foot on the floor does not move


def test_search_walks_and_can_be_sketched():
    search = W.Search(samples=256, threads=4)
    xs = search.run(0, duration=0.8)
    assert np.array_equal(xs, search.run(0, duration=0.8))  # the same seed gives the same walk
    assert xs[-1, 0] > xs[0, 0] + 0.05 and xs[:, 2].min() > 0.4
    model = anymal()
    ref, swings = W.sketch(model, xs, search.x0, search.feet)
    assert ref.shape == xs.shape and np.isfinite(ref).all() and len(swings) == 4


def test_footholds_end_with_a_foot_in_the_air():
    _, _, feet = W.start()
    found = np.tile(feet, (200, 1, 1))
    found[180:, 3, 2] += 0.05  # still in this step when the search ends
    found[180:, 3, 0] += np.linspace(0.01, 0.2, 20)
    target, swings = W.footholds(found, feet)
    assert np.isfinite(target).all() and swings[3] == [(180, 199)]
    np.testing.assert_allclose(target[-1, 3], feet[3] + [0.2, 0, 0])  # it lands in the last step
    assert target[185:195, 3, 2].min() > feet[3, 2] + 0.01 and np.abs(np.diff(target[:, 3], axis=0)).max() < 0.03


def test_settled_leaves_out_the_steps_next_to_a_change():
    touching = np.ones((40, 2), bool)
    touching[10:20, 0] = False
    on = W.settled(touching, margin=3)
    assert on[:, 1].all() and not on[7:23, 0].any() and on[:7, 0].all() and on[23:, 0].all()
    assert touching[10:20, 0].sum() == 0 and touching[:10, 0].all()  # the argument is left as it was


def test_no_slip_constraint():
    from hm_ddp import MujocoCPU, Problem
    from hm_ddp.examples.optimize.systems import FEET, NoSlip, quadruped

    model, p, xs, us, _ = quadruped()
    rng, N, dyn = np.random.default_rng(0), 6, MujocoCPU(model, nthread=2)
    x = dyn.space.integrate(xs[:N], 0.05 * rng.normal(size=(N, 36)))
    on = rng.random((N, 4)) < 0.7
    still = NoSlip(model, FEET, on, 0.02)
    c = still(x)
    assert (c[~on] == -1).all() and (c[on] > -1).all()
    faster = x.copy()
    faster[:, 19:] *= 2  # twice the speed of every foot
    np.testing.assert_allclose(still(faster)[on] + 1, 4 * (c[on] + 1))
    fd, _ = Problem(p.x0, p.xf, N, p.Q, p.R, p.Qf, path=lambda x, u: still(x)).path_jacobian(x, us[:N], dyn)
    np.testing.assert_allclose(still.jac(x), fd, atol=1e-3 * np.abs(fd).max())
    assert still(np.stack([x, x])).shape == (2, N, 4) and still.jac(np.stack([x, x])).shape == (2, N, 4, 36)


def test_contact_pattern_constraint():
    from hm_ddp import MujocoCPU, Problem
    from hm_ddp.examples.optimize.systems import FEET, ContactPattern, quadruped

    model, p, xs, us, _ = quadruped()
    rng, N, dyn = np.random.default_rng(0), 6, MujocoCPU(model, nthread=2)
    x = dyn.space.integrate(xs[: N + 1], 0.05 * rng.normal(size=(N + 1, 36)))
    keep = ContactPattern.of(model, FEET, x)
    c, far = keep(x[:-1]), keep.distance(x[:-1])
    assert (keep.sign > 0).any() and (keep.sign < 0).any()  # some feet touch the floor and some do not
    np.testing.assert_allclose(c, (1e-4 - np.abs(far)) / 0.01)
    up = x.copy()
    up[:, 2] += 0.5  # lift the robot: every touching foot breaks the pattern
    assert ((keep(up[:-1]) > 0) == (keep.sign > 0)).all()
    fd, _ = Problem(p.x0, p.xf, N, p.Q, p.R, p.Qf, path=lambda x, u: keep(x)).path_jacobian(x[:-1], us[:N], dyn)
    np.testing.assert_allclose(keep.jac(x[:-1]), fd, atol=1e-5 * np.abs(fd).max())
    two = np.stack([x[:-1], x[:-1]])
    assert keep(two).shape == (2, N, 4) and keep.jac(two).shape == (2, N, 4, 36)
    assert keep.inside(x) and not keep.inside(up) and keep.inside(np.stack([x, up])).tolist() == [True, False]
    # a foot between the limit and the floor breaks the constraint, but such a step is not refused
    far = np.abs(keep.distance(x[:-1]))
    t, i = np.unravel_index(np.where(keep.sign > 0, far, np.inf).argmin(), far.shape)
    near = x.copy()
    near[t, 2] += far[t, i] - 0.5 * keep.clear
    assert keep(near[:-1])[t, i] > 0 and keep.inside(near)
    with pytest.raises(ValueError, match="steps"):
        keep(x)


def test_blocking_contacts_are_switched():
    from hm_ddp.examples.optimize.systems import FEET, ContactPattern, quadruped

    model, _, xs, _, _ = quadruped()
    x = xs[:9].copy()
    keep = ContactPattern.of(model, FEET, x)
    keep.sign[4, 1] *= -1  # this foot is now on the wrong side, and so past its limit
    lam = np.zeros((8, 4))
    assert keep.blocking(x, lam) == []  # nothing pushes
    lam[:] = 1
    lam[4, 1] = 5
    blocked = keep.blocking(x, lam)
    assert (4, 1) in blocked and all(t > 0 for t, _ in blocked)
    sign = keep.sign.copy()
    new, moved = keep.switched(x, [(4, 1), (5, 2)])
    changed = np.zeros_like(sign, bool)
    changed[4, 1] = changed[5, 2] = True
    assert ((new.sign != keep.sign) == changed).all() and (keep.sign == sign).all()
    # those feet end up just across the surface, and nothing else moves
    np.testing.assert_allclose(new.distance(moved[:-1])[changed], -1.5e-4 * new.sign[changed], atol=1e-9)
    assert (new(moved[:-1])[changed] < 0).all()
    different = moved != x
    assert not np.delete(different, [4, 5], axis=0).any() and not different[:, :7].any() and not different[:, 19:].any()
    np.testing.assert_allclose(np.delete(new.distance(moved[:-1]), [4, 5], axis=0), np.delete(keep.distance(x[:-1]), [4, 5], axis=0))
