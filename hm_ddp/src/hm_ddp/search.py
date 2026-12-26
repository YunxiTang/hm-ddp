"""What the random searches of the examples share.

A search simulates many random changes of a motion from the current state and keeps the best.
"""

import mujoco
import numpy as np
from mujoco import rollout


class Simulator:
    """Simulates many motions at once on CPU threads."""

    def __init__(self, model, threads):
        self.pool = rollout.Rollout(nthread=threads)
        self.data = [mujoco.MjData(model) for _ in range(threads)]
        self.nstate = mujoco.mj_stateSize(model, mujoco.mjtState.mjSTATE_FULLPHYSICS)

    def __call__(self, models, x, us, substeps=1):
        """States (n, steps, nx) and sensor values after each step, for controls (n, steps, nu) from ``x``.

        ``models`` is one model, or one per motion. Each step is ``substeps`` steps of the model.
        """
        start = np.zeros((len(us), self.nstate))
        start[:, 1 : 1 + len(x)] = x
        if substeps > 1:
            us = np.repeat(us, substeps, axis=1)
        out, sensors = self.pool.rollout(models, self.data, start, us)
        return out[:, substeps - 1 :: substeps, 1 : 1 + len(x)], sensors[:, substeps - 1 :: substeps]

    def close(self):
        self.pool.close()


def shape(steps, knots):
    """Matrix (steps, knots) that turns knot values into a piecewise linear motion."""
    at = np.arange(steps) * (knots - 1) / steps
    return np.maximum(0, 1 - np.abs(at[:, None] - np.arange(knots)))


def changes(rng, n, knots, groups, sizes, *scales, repeat=1):
    """Random knot values (n, knots, groups * repeat). The first sample is zero.

    Each sample has one of ``sizes``, times ``scales``, and changes 30 %, 60 % or all of the
    groups, each of ``repeat`` neighbouring controls.
    """
    size = rng.choice(sizes, size=(n, 1, 1))
    for scale in scales:
        size = size * scale
    some = (rng.random((n, 1, groups)) < rng.choice([0.3, 0.6, 1.0], size=(n, 1, 1))).repeat(repeat, -1)
    out = rng.normal(size=(n, knots, groups * repeat)) * size * some
    out[0] = 0
    return out


def small_changes(rng, n, knots, dim, *scales):
    """Random knot values (n, knots, dim) for a search around the average of the best."""
    out = rng.normal(size=(n, knots, dim))
    for scale in scales:
        out = out * scale
    return out * rng.choice([0.05, 0.15, 0.3], size=(n, 1, 1))


def average(tries, cost, elite):
    """Average of the ``elite`` best motions, with more weight for the better ones."""
    i = np.argsort(cost)[:elite]
    w = np.exp(-(cost[i] - cost[i[0]]) / (cost[i[-1]] - cost[i[0]] + 1e-9) * 3)
    return np.einsum("i,ijk->jk", w / w.sum(), tries[i])
