"""Jacobians that are averaged over changes of the state and the control.

At a contact, the exact Jacobians only describe the side that the state is on: a finger that
does not touch yet has no effect on the object. Averaged over a neighbourhood they also see the
contacts nearby. This is the bundled gradient of H. J. T. Suh, T. Pang and R. Tedrake, "Bundled
Gradients through Contact via Randomized Smoothing", RA-L 2022 (arXiv:2109.05143).

    dyn = Smoothed(MujocoCPU(model), sigma=(0.02, 0.2, 0.5), decay=0.9)
    HMDDP(dyn, problem).solve(xs, us)

Only the Jacobians change. ``step`` is that of the backend, so a solution is still a motion of
the simulator. But the solver's direction is then no longer exact for its objective, and it
converges only once the changes are small: use ``decay``, or solve again from the result with
the backend itself.
"""

import numpy as np

from .dynamics import central_difference

METHODS = ("difference", "fit", "average")


class Smoothed:
    def __init__(self, dyn, sigma, method: str = "difference", samples: int | None = None, decay: float = 1.0,
                 exact_below: float = 1e-3, seed: int = 0):
        """``sigma`` is the size of the changes, one for all directions or a tuple for (positions,
        velocities and activations, controls), in the units of the tangent space.

        ``method`` is one of:

        - ``"difference"``: central differences with the step ``sigma``. Each column is the
          average of the exact one over changes of up to ``sigma`` in its own direction. It costs
          as much as the exact Jacobians and uses no random numbers, but it does not see what
          only happens when several directions change together.
        - ``"fit"``: a least-squares fit to ``samples`` simulated steps from random changes with
          the standard deviation ``sigma`` (eq. 15 of the paper). By default there are 4 for
          each of the ndx + nu directions, at twice the cost of ``"difference"``; with fewer
          the fit gets noisy, and with fewer than 2 for each direction there is none.
        - ``"average"``: the average of the backend's Jacobians at ``samples`` such changes
          (eq. 14, by default 8), at the cost of that many linearizations. It does not see a
          jump of the dynamics, as the other two do.

        The random changes come in opposite pairs, so that the curvature of the dynamics cancels.

        Each call of ``linearize`` multiplies the changes by ``decay``. Once they are smaller than
        ``exact_below`` times ``sigma``, the Jacobians are those of the backend.
        """
        if method not in METHODS:
            raise ValueError(f"method must be one of {METHODS}")
        space = dyn.space
        self.dyn, self.method, self.decay, self.exact_below = dyn, method, decay, exact_below
        self.sigma = np.repeat(np.broadcast_to(np.asarray(sigma, float), 3), [space.nv, space.nv + space.na, dyn.nu])
        if not (self.sigma > 0).all():
            raise ValueError("sigma must be positive")
        n = len(self.sigma)
        self.pairs = ((samples or (4 * n if method == "fit" else 8)) + 1) // 2
        if method == "fit" and self.pairs < n:
            raise ValueError(f"a fit needs at least {2 * n} samples, two for each direction")
        self.seed = seed
        self.reset()

    def __getattr__(self, name):  # everything else is the backend's
        return getattr(self.dyn, name)

    def reset(self):
        """Start again with the full ``sigma`` and the same random numbers."""
        self.scale, self.rng = 1.0, np.random.default_rng(self.seed)

    def linearize(self, x, u):
        scale, self.scale = self.scale, self.scale * self.decay
        if scale < self.exact_below:
            return self.dyn.linearize(x, u)
        space, nb, ndx, nu = self.dyn.space, len(x), self.dyn.space.ndx, self.dyn.nu
        n = ndx + nu
        if self.method == "difference":
            return central_difference(self.dyn.step, space, x, u, scale * self.sigma)
        z = self.rng.normal(size=(nb, self.pairs, n))
        z = np.concatenate([z, -z], axis=1)
        d = z * (scale * self.sigma)
        xp = space.integrate(x[:, None], d[..., :ndx]).reshape(-1, space.nx)
        up = (u[:, None] + d[..., ndx:]).reshape(-1, nu)
        if self.method == "average":
            A, B = (j.reshape(nb, -1, *j.shape[1:]) for j in self.dyn.linearize(xp, up))
            ok = (np.isfinite(A).all((2, 3)) & np.isfinite(B).all((2, 3)))[..., None, None]
            count = np.maximum(ok.sum(1), 1)
            return np.where(ok, A, 0).sum(1) / count, np.where(ok, B, 0).sum(1) / count
        y = self.dyn.step(np.concatenate([x, xp]), np.concatenate([u, up]))
        r = space.diff(y[nb:].reshape(nb, -1, space.nx), y[:nb, None])
        ok = np.isfinite(r).all(-1, keepdims=True)  # samples that diverged are left out
        z, r = np.where(ok, z, 0), np.where(ok, r, 0)
        zt = np.swapaxes(z, 1, 2)
        fit = np.linalg.solve(zt @ z + 1e-9 * np.eye(n), zt @ r)  # (nb, ndx + nu, ndx)
        jac = np.swapaxes(fit, 1, 2) / (scale * self.sigma)
        jac[(ok.sum((1, 2)) < 2 * n) | ~np.isfinite(y[:nb]).all(1)] = np.nan
        return jac[:, :, :ndx], jac[:, :, ndx:]
