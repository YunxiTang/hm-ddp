"""Multiple-shooting iLQR (Gauss-Newton DDP) with constraints.

One loop handles everything: minimize the objective plus a single augmented
barrier penalty (see ``penalty.py``), update the multipliers, and shrink ``tau``.
The guess may be infeasible.
"""

import copy
from dataclasses import dataclass, field

import numpy as np

from .dynamics import Dynamics
from .penalty import AugmentedBarrier
from .problem import Problem
from .riccati import backward, linear_rollout


RESTART_PHASES = 30  # at least this many after getting stuck
DAMPING_START = 1e-2  # the largest damping weight that one inner solve passes on to the next
NO_GAIN = 10  # with damping, stop when this many steps together gain less than the tolerance


@dataclass
class Options:
    phases: int = 100
    n_alphas: int = 12
    reg_first: float = 1e-6  # weight of the damping after the first failed step
    reg_last: float = 1e8  # gives up beyond it
    all_steps: bool = False  # simulate all step sizes at once, for problems where long steps fail
    max_inner: int = 100
    max_small: int = 8  # stalled after this many steps in a row below 0.1
    merge: bool | None = None  # merge the phases when stalled; None: float64 only, without damping
    # Keep a damping weight on the control step and adapt it to how the last step went, where
    # the default only shortens the step. For dynamics with kinks, such as contact: there the
    # linear model holds only nearby, and a minimum may lie on a kink, which this accepts.
    damping: bool = False
    tol: float = 1e-7  # predicted decrease, relative to 1 + |J|
    tol_early: float = 1e-4  # looser inner tolerance, tightened along with tau
    gap_tol: float = 1e-8
    armijo: float = 1e-4
    gap_factor: float = 10.0  # on the quadratic cost of gaps in the line search
    max_outer: int = 30
    con_tol: float = 1e-6  # violation, terminal error and complementarity
    tau0: float = 0.1
    tau_scale: float = 0.2
    tau_min: float = 5e-7  # below con_tol, since tau bounds complementarity
    stall: int = 5  # give up after this many passes without halving the violation
    stall_tol: float = 1e-3  # ... if it is still above this
    restarts: int = 12  # new tries after "infeasible", from randomly changed guesses
    restart_scale: tuple = (0.1, 2.0)  # smallest and largest size of these changes, rad or m
    seed: int = 0
    verbose: bool = False


@dataclass
class Result:
    xs: np.ndarray
    us: np.ndarray
    K: np.ndarray
    cost: float
    max_violation: float
    terminal_error: float
    max_gap: float
    penalty: AugmentedBarrier  # multipliers and tau, to continue from
    status: str  # "converged", "infeasible" (locally) or "max_iterations"
    history: list = field(default_factory=list)
    restarts: int = 0  # how many were needed
    kinks: int = 0  # inner solves that ended because steps gain nothing, not at a zero gradient

    @property
    def converged(self) -> bool:
        return self.status == "converged"


class HMDDP:
    def __init__(self, dyn: Dynamics, problem: Problem, options: Options | None = None):
        self.dyn, self.p, self.o = dyn, problem, options or Options()
        if not 1 <= self.o.phases <= problem.N:
            raise ValueError("the number of phases must be between 1 and N")
        self._set_phases(self.o.phases)
        self.alphas = 0.5 ** np.arange(self.o.n_alphas)
        self.history = []
        # Rounding in the simulation limits what can be reached and measured. These
        # floors only matter for float32 backends. The gap floor is far above the error
        # of one step because the feedback gains (up to ~1e4 near active constraints)
        # amplify rounding within a phase.
        r = dyn.precision
        self.gap_tol = max(self.o.gap_tol, 1000 * r)
        self.min_tol = max(1e-13, r)
        self.tol = max(self.o.tol, 32 * r)
        self.noise = max(1e-12, 8 * r)
        self.con_tol = max(self.o.con_tol, 1000 * r)
        self.tau_min = max(self.o.tau_min, 500 * r)
        # Merging gives up the batching over phases that a float32 (GPU) backend needs,
        # and there small steps are often only rounding.
        self.merge = (r < 1e-10 and not self.o.damping) if self.o.merge is None else self.o.merge
        self.reg, self.kinks = 0.0, 0

    # ---- simulation -----------------------------------------------------
    def _simulate(self, x_starts, xs, us, k, K, alphas):
        """Simulate all phases for all step sizes together.

        x_starts is (A, M, nx). Returns states (A, N+1, nx) whose boundary nodes
        hold the phase starts, controls (A, N, nu) and gaps (A, N, ndx), where
        gaps[t] = step(x_t, u_t) - x_{t+1} as a tangent vector.
        """
        A, M = x_starts.shape[:2]
        N, nx, nu, space = self.p.N, self.dyn.nx, self.dyn.nu, self.dyn.space
        X, U = np.empty((A, N + 1, nx)), np.empty((A, N, nu))
        gaps = np.zeros((A, N, space.ndx))
        x = x_starts
        with np.errstate(all="ignore"):
            for j in range(self.lengths.max()):
                on = slice(None) if j < self.lengths.min() else self.lengths > j
                t, y = self.starts[on] + j, x[:, on]
                u = us[t] + alphas[:, None, None] * k[t]
                u = u + np.einsum("mij,amj->ami", K[t], space.diff(y, xs[t]))
                X[:, t], U[:, t] = y, u
                y = self.dyn.step(y.reshape(-1, nx), u.reshape(-1, nu)).reshape(A, -1, nx)
                if y.shape == x.shape:
                    x = y
                else:  # the longer phases take one more step
                    x[:, on] = y
        X[:, -1] = x[:, -1]
        with np.errstate(all="ignore"):
            gaps[:, self.starts[1:] - 1] = space.diff(x[:, :-1], x_starts[:, 1:])
        return X, U, gaps

    def initialize(self, xs, us):
        """Simulate each phase open-loop from the guessed boundary states."""
        N, ndx, nu = self.p.N, self.dyn.space.ndx, self.dyn.nu
        x_starts = xs[self.starts].copy()
        x_starts[0] = self.p.x0
        X, U, g = self._simulate(
            x_starts[None], xs, us, np.zeros((N, nu)), np.zeros((N, nu, ndx)), np.ones(1)
        )
        return X[0], U[0], g[0]

    def _set_phases(self, phases):
        self.starts = np.arange(phases) * self.p.N // phases
        self.lengths = np.diff(self.starts, append=self.p.N)  # these differ by at most one step

    def _merge(self, xs, us, K, pen, rise=0.1, phases=1):
        """Join the phases to ``phases`` longer ones by simulating with feedback, which closes the gaps inside them.

        One phase starts at x0 and has no gaps left. Returns None and keeps the phases if that simulation strays far from the plan, so that
        the objective rises by more than ``rise``, relative to 1 + |J|.
        """
        starts = self.starts
        self._set_phases(phases)
        X, U, gaps = self._simulate(
            xs[None, self.starts], xs, us, np.zeros_like(us), K, np.zeros(1)
        )
        before, after = self._objective(xs, us, pen), self._objective(X[0], U[0], pen)
        # A loose limit would accept a robot that falls in that simulation. False for NaN too.
        if after - before < rise * (1 + abs(before)) and (self.p.inside is None or self.p.inside(X, U)[0]):
            return X[0], U[0], gaps[0]
        self._set_phases(len(starts))
        return None

    # ---- objective ------------------------------------------------------
    def _objective(self, X, U, pen):
        dt = self.dyn.dt
        J = self.p.cost(X, U, self.dyn)
        J = J + dt * pen.ineq(self.p.path(X[..., :-1, :], U))[0].sum((-1, -2))
        return J + pen.eq(self.p.terminal(X[..., -1, :], self.dyn))[0].sum(-1)

    def _expand(self, xs, us, pen):
        p, dt, space = self.p, self.dyn.dt, self.dyn.space
        _, d1, d2 = pen.ineq(p.path(xs[:-1], us))
        cx, cu = p.path_jacobian(xs[:-1], us, self.dyn)
        e = space.diff(xs, p.xf)
        if space.quats:
            J = space.diff_jac(e)
            QJ = np.concatenate([p.Q @ J[:-1], (p.Qf @ J[-1])[None]])
            ex = np.einsum("tji,tj->ti", QJ, e)
            exx = np.swapaxes(J, 1, 2) @ QJ
        else:
            ex = np.concatenate([e[:-1] @ p.Q, e[-1:] @ p.Qf])
            exx = np.concatenate([np.broadcast_to(p.Q, (p.N, *p.Q.shape)), p.Qf[None]])
        lx = dt * (ex[:-1] + np.einsum("tc,tci->ti", d1, cx))
        lu = dt * ((us - p.uref) @ p.R + np.einsum("tc,tci->ti", d1, cu))
        Dx, Du = d2[..., None] * cx, d2[..., None] * cu
        cxT, cuT = np.swapaxes(cx, 1, 2), np.swapaxes(cu, 1, 2)
        lxx, luu, lux = dt * (exx[:-1] + cxT @ Dx), dt * (p.R + cuT @ Du), dt * (cuT @ Dx)
        _, e1, e2 = pen.eq(p.terminal(xs[-1], self.dyn))
        T = p.terminal_jacobian(xs[-1], self.dyn)
        vx, vxx = ex[-1] + T.T @ e1, exx[-1] + (T.T * e2) @ T
        return lx, lu, lxx, luu, lux, vx, vxx

    @staticmethod
    def _gap_cost(g, p, V):
        """Linear and quadratic terms (p . g, g' V g) of the gaps at the phase starts."""
        return (g * p).sum((-1, -2)), (g * (V @ g[..., None])[..., 0]).sum((-1, -2))

    # ---- iLQR -----------------------------------------------------------
    def _minimize(self, xs, us, gaps, AB, pen, tol):
        """Minimize the penalized objective subject to the dynamics.

        Takes at least one step unless the gradient is at rounding level. Otherwise
        a small multiplier change would leave the iterate as it is, the next update
        would reuse the same constraint values, and the multipliers would cycle.
        """
        o = self.o
        reg = min(self.reg, DAMPING_START) if o.damping else 0.0
        # With damping a failed step raises the weight, which is cheaper than a very short step
        tries = self.alphas[:4] if o.damping else self.alphas
        K = np.zeros((self.p.N, self.dyn.nu, self.dyn.space.ndx))
        J = self._objective(xs, us, pen)
        converged, it, steps, small = False, 0, 0, 0
        terms, gains, stuck, W = None, [], False, None
        while it < o.max_inner:
            it += 1
            if AB is None:
                AB = self.dyn.linearize(xs[:-1], us)
            A, B = AB
            if terms is None:
                terms = self._expand(xs, us, pen)
            lx, lu, lxx, luu, lux, vx, vxx = terms
            pd, k, K_new, v, V = backward(A, B, gaps, *terms, reg)
            if not pd:
                reg = max(10 * reg, o.reg_first)
                if reg > o.reg_last:
                    break
                continue
            K = K_new
            dx, du = linear_rollout(A, B, gaps, k, K)

            slope = (lx * dx[:-1]).sum() + (lu * du).sum() + vx @ dx[-1]
            gap_max = np.abs(gaps).max()
            tol_now = tol if steps else self.min_tol
            if gap_max < self.gap_tol and abs(slope) < tol_now * (1 + abs(J)):
                # With damping the step is small anywhere, so the step without it decides
                check = o.damping and reg > 0
                free, k0, K0, _, _ = backward(A, B, gaps, *terms, 0.0) if check else (True, k, K, v, V)
                if free and check:
                    dx0, du0 = linear_rollout(A, B, gaps, k0, K0)
                    free = abs((lx * dx0[:-1]).sum() + (lu * du0).sum() + vx @ dx0[-1]) < tol_now * (1 + abs(J))
                if free:
                    converged = True
                    break
            # Merit: the objective plus the predicted cost of closing the gaps, from the
            # quadratic model of the value function at the phase starts. The step is a
            # descent direction for it, and unlike an l1 penalty it does not reject good
            # steps for their second-order gaps. The quadratic term is raised by a
            # factor, since the model hardly prices gaps in some directions; 10 and 100
            # work alike. The Hessians W are those of the first step: near a contact that
            # just opens or closes, V can be a million times larger for a single step,
            # which would then ruin the motion to close a gap.
            j = self.starts[1:]
            W = V[j] if W is None else W
            p = v[j] + np.einsum("tij,tj->ti", V[j], dx[j])  # multipliers of the gaps
            linear, quad = self._gap_cost(gaps[j - 1], p, W)
            m0 = J + linear + 0.5 * o.gap_factor * quad
            slope_merit = min(slope - linear - o.gap_factor * quad, 0.0)
            noise = self.noise * (1 + abs(m0))
            # the full step usually passes, and tiny steps are rarely needed, so only
            # simulate them when the larger ones fail
            for alphas in [tries] if o.all_steps else np.split(tries, [1, 4]):
                if not len(alphas):
                    break
                x_starts = self.dyn.space.integrate(
                    xs[self.starts], alphas[:, None, None] * dx[self.starts]
                )
                # Exactly x0: rounding the quaternion again would change a long unstable
                # motion completely, so that the result could not be simulated again.
                x_starts[:, 0] = xs[0]
                X, U, G = self._simulate(x_starts, xs, us, k, K, alphas)
                with np.errstate(all="ignore"):
                    Js = self._objective(X, U, pen)
                    linear, quad = self._gap_cost(G[:, j - 1], p, W)
                    merit = Js + linear + 0.5 * o.gap_factor * quad
                ok = merit <= m0 + o.armijo * alphas * slope_merit + noise
                if self.p.inside is not None and ok.any():
                    ok = ok & self.p.inside(X, U)
                if ok.any():
                    break
            if not ok.any():
                reg = max(10 * reg, o.reg_first)
                if reg > o.reg_last:
                    stuck = o.damping  # no step lowers the merit, however small
                    break
                continue
            a = int(np.argmin(np.where(ok, merit, np.inf)))
            xs, us, gaps, J = X[a], U[a], G[a], Js[a]
            steps += 1
            small = small + 1 if alphas[a] < 0.1 else 0
            if not o.damping:
                reg = 0.0 if reg < o.reg_first else reg / 10
            elif alphas[a] == 1:
                reg = 0.0 if reg < 1e-7 else reg / 3
            elif alphas[a] < 0.5:
                reg = max(10 * reg, 1e-6)
            self.history.append(
                dict(tau=pen.tau, cost=float(self.p.cost(xs, us, self.dyn)),
                     merit=float(merit[a]), gap=float(np.abs(gaps).max()),
                     alpha=float(alphas[a]))
            )
            AB = terms = None  # computed again if there is another iteration
            gains.append(m0 - float(merit[a]))
            if o.damping and len(gains) >= NO_GAIN and sum(gains[-NO_GAIN:]) < tol * (1 + abs(J)):
                stuck = True
                break
            if self.merge and small >= o.max_small and len(self.starts) > 1:
                break
        self.reg = reg
        if stuck:
            # The minimum lies on a kink of the dynamics, where the gradient does not vanish.
            # That is the end if the motion is consistent, or can be made so at no cost.
            closed = self._close(xs, us, gaps, AB, pen, tol, limit=self.gap_tol)
            if closed:
                xs, us, gaps, AB, K = closed
                converged = True
                self.kinks += 1
        return xs, us, gaps, AB, K, converged, it

    def _feedback(self, xs, us, gaps, AB, pen, K):
        """Gains that can follow the motion, with as little damping as possible, or ``K`` if there are none.

        After failed steps the damping is huge, and the gains ``K`` of that last try are too small
        to keep an unstable motion on its path when it is simulated from x0.
        """
        AB, terms = AB or self.dyn.linearize(xs[:-1], us), self._expand(xs, us, pen)
        for reg in (0.0, 1e-6, 1e-5, 1e-4):
            pd, _, gains, _, _ = backward(*AB, gaps, *terms, reg)
            if pd:
                return gains
        return K

    def _close(self, xs, us, gaps, AB, pen, tol, limit=0.0):
        """The motion without its last small gaps, and the feedback along it, or None.

        Gaps below ``limit`` may stay.

        The gains of a heavily damped step are too small to follow the motion, so these are
        those of the step without damping.
        """
        AB = AB or self.dyn.linearize(xs[:-1], us)
        pd, _, K, _, _ = backward(*AB, gaps, *self._expand(xs, us, pen), 0.0)
        if not pd:
            return None
        if np.abs(gaps).max() <= limit:
            return xs, us, gaps, AB, K
        phases = len(self.starts)
        merged = self._merge(xs, us, K, pen, tol)
        self._set_phases(phases)
        return (*merged, None, K) if merged else None

    # ---- outer loop -----------------------------------------------------
    def _errors(self, xs, us):
        viol = max(0.0, float(self.p.path(xs[:-1], us).max()))
        term = float(np.abs(self.p.terminal(xs[-1], self.dyn)).max(initial=0.0))
        return viol, term

    def solve(self, xs_guess, us_guess, penalty: AugmentedBarrier | None = None) -> Result:
        """Solve from a guess of (N+1, nx) states and (N, nu) controls.

        Pass ``result.penalty`` along with ``result.xs, result.us`` to continue an
        earlier solve, e.g. to polish a float32 solution with a float64 backend.

        If the solve gets stuck at an infeasible point, it starts again from the guess plus
        a smooth random motion, up to ``Options.restarts`` times. If all of them fail, the
        result with the smallest violation is returned.
        """
        best = self._solve(xs_guess, us_guess, penalty, self.o.phases)
        rng = np.random.default_rng(self.o.seed)
        # The changes are in the states at the phase starts, so there have to be some
        phases = max(self.o.phases, min(RESTART_PHASES, self.p.N))
        for i in range(self.o.restarts):
            if best.converged or (i == 0 and best.status != "infeasible"):
                break
            xs = self._shake(xs_guess, rng)
            if self.o.verbose:
                print(f"infeasible, restart {i + 1}")
            try:
                r = self._solve(xs, us_guess, None, phases)
            except ValueError:  # the simulation diverges from there
                continue
            r.restarts = i + 1
            if r.converged or max(r.max_violation, r.terminal_error) < max(
                    best.max_violation, best.terminal_error):
                best = r
        return best

    def _shake(self, xs, rng, waves=3):
        """Add a smooth random motion of about half the joints, with matching velocities.

        It starts and ends at zero. Its size varies widely, since the right one is not known,
        and the other joints stay as guessed, since a detour rarely needs all of them.
        """
        N, space, w = self.p.N, self.dyn.space, np.pi * np.arange(1, waves + 1)
        s = np.linspace(0, 1, N + 1)[:, None]
        moved = rng.random(space.nv) < 0.5
        moved[rng.integers(space.nv)] = True  # at least one
        scale = np.exp(rng.uniform(*np.log(self.o.restart_scale))) * moved
        a = scale * rng.normal(size=(waves, space.nv)) * np.pi / w[:, None]
        d = np.zeros((N + 1, space.ndx))
        d[:, : space.nv] = np.sin(s * w) @ a
        d[:, space.nv : 2 * space.nv] = (np.cos(s * w) * w / (N * self.dyn.dt)) @ a
        return space.integrate(xs, d)

    def _solve(self, xs_guess, us_guess, penalty, phases) -> Result:
        o, p = self.o, self.p
        self.history, self.reg, self.kinks = [], 0.0, 0
        self._set_phases(phases)
        xs, us, gaps = self.initialize(xs_guess, us_guess)
        pen = copy.deepcopy(penalty) or AugmentedBarrier(
            p.path(xs[:-1], us).shape, p.terminal(xs[-1], self.dyn).shape, o.tau0
        )
        if not np.isfinite(self._objective(xs, us, pen)):
            raise ValueError("the simulation from the guess diverges; try more phases")

        AB = None
        status, best, best_at = "max_iterations", np.inf, 0
        for i in range(o.max_outer):
            tol = max(self.tol, min(o.tol_early, o.tol_early * pen.tau / o.tau0))
            xs, us, gaps, AB, K, ok, it = self._minimize(xs, us, gaps, AB, pen, tol)
            while self.merge and not ok and len(self.starts) > 1:
                # Typically a kink of the contact dynamics, where multiple shooting can
                # zigzag forever with small gaps. Single shooting has no gaps to trade.
                # An unstable motion may not survive a simulation from x0 to the end. Then
                # phases are joined in pairs, which only doubles their length, and the motion
                # is optimized before the next try.
                gains = self._feedback(xs, us, gaps, AB, pen, K)
                merged = self._merge(xs, us, gains, pen)
                if not merged and len(self.starts) > 3:
                    merged = self._merge(xs, us, gains, pen, phases=len(self.starts) // 2)
                if not merged:
                    break
                xs, us, gaps = merged
                xs, us, gaps, AB, K, ok, more = self._minimize(xs, us, gaps, None, pen, tol)
                it += more
            c = p.path(xs[:-1], us)
            if ok:  # the update holds at a minimum only; elsewhere the multipliers can run away
                pen.update(c, p.terminal(xs[-1], self.dyn))
            viol, term = self._errors(xs, us)
            comp = float(np.abs(pen.lam * c).max())
            if o.verbose:
                print(f"{i:2d} tau={pen.tau:.1e} phases={len(self.starts)} iters={it:3d} ok={ok!s:<5} "
                      f"cost={p.cost(xs, us, self.dyn):.6f} viol={viol:.2e} "
                      f"term={term:.2e} comp={comp:.2e} gap={np.abs(gaps).max():.2e}")
            err = max(viol, term, comp)
            if ok and err < self.con_tol:
                status = "converged"
                break
            # Stuck on an infeasible point, e.g. the guess crosses a blocked passage
            if max(viol, term) < 0.5 * best:
                best, best_at = max(viol, term), i
            elif i - best_at >= o.stall and best > o.stall_tol:
                status = "infeasible"
                break
            pen.tau = max(self.tau_min, pen.tau * o.tau_scale)

        if o.damping:
            # An unstable motion (a walk) multiplies even gaps below the tolerance until its
            # controls no longer reproduce it. Without damping, merging the phases prevents that.
            closed = self._close(xs, us, gaps, AB, pen, self.tol)
            if closed and max(errors := self._errors(*closed[:2])) <= max(self.con_tol, viol, term):
                xs, us, gaps, _, K = closed
                viol, term = errors
        return Result(xs, us, K, float(p.cost(xs, us, self.dyn)), viol, term,
                      float(np.abs(gaps).max()), pen, status, self.history, kinks=self.kinks)
