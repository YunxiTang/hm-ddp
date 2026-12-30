# The HM-iLQR algorithm

`hm_ddp` solves constrained trajectory optimization problems with **multiple-shooting
iLQR** on batched MuJoCo dynamics. Constraints are handled by a single
**augmented barrier** penalty inside one outer loop. This page summarizes the method as
implemented in `src/hm_ddp/`; the file for each part is given in its heading.

- [1. Problem](#1-problem-problempy)
- [2. States with rotations](#2-states-with-rotations-statespacepy)
- [3. Dynamics and derivatives](#3-dynamics-and-derivatives-dynamicspy)
- [4. The augmented barrier](#4-the-augmented-barrier-penaltypy)
- [5. Outer loop](#5-outer-loop-solverpysolve)
- [6. Inner loop: multiple-shooting iLQR](#6-inner-loop-multiple-shooting-ilqr-solverpy_minimize)
- [7. Merging the phases](#7-merging-the-phases-solverpy_merge)
- [8. Tolerances and float32](#8-tolerances-and-float32)
- [9. Model predictive control](#9-model-predictive-control-mpcpy)
- [10. Default options](#10-default-options)
- [11. Random search](#11-random-search-searchpy)

## 1. Problem (`problem.py`)

$$
\begin{aligned}
\min_{x,u}\quad & \sum_{t=0}^{N-1} \frac{\Delta t}{2}\Big(\|x_t \ominus x^f_t\|_Q^2 + \|u_t - u^{\mathrm{ref}}_t\|_R^2\Big) + \frac12 \|x_N \ominus x^f_N\|_{Q_f}^2 \\
\text{s.t.}\quad & x_{t+1} = f(x_t, u_t), \qquad x_0 \text{ given} \\
& c(x_t, u_t) \le 0 \quad (t = 0,\dots,N-1) \\
& h(x_N) = 0
\end{aligned}
$$

- $f$ is one MuJoCo step of length $\Delta t$. The state is $x = [q_{\mathrm{pos}}, q_{\mathrm{vel}}]$.
- $x^f$ is a goal state or a reference trajectory; $u^{\mathrm{ref}}$ is a constant or a trajectory.
- The path constraints $c$ are supplied by the user. Their Jacobians $c_x, c_u$ may be
  supplied too; otherwise central differences are used (section 3).
- The terminal equality $h$ is a selection of $x_N \ominus x^f_N$ (`terminal_idx`)
  followed by an optional user function `terminal_fn` with its Jacobian.

## 2. States with rotations (`statespace.py`)

Free and ball joints carry unit quaternions, so the state has $n_x = n_q + n_v + n_a$ entries
($n_a$ activations of actuators with their own dynamics, often none) while perturbations
live in a tangent space of $n_{dx} = 2 n_v + n_a$ entries. Two operations
replace $+$ and $-$:

- $x \oplus d$ (`integrate`): adds $d$ to plain entries; for quaternions $q \cdot \exp(\omega)$
  with $\omega$ in the body frame, as in MuJoCo's `mj_integratePos`.
- $x \ominus x_0$ (`diff`): the tangent vector $d$ with $x = x_0 \oplus d$, using the
  quaternion log of $q_0^{-1} q$ (shortest rotation).

All Jacobians ($A$, $B$, $c_x$, cost gradients) are with respect to tangent perturbations.
For the cost, the Jacobian of $\ominus$ (the inverse right Jacobian of SO(3), `diff_jac`)
maps the tracking error into the tangent space, so the Gauss-Newton Hessian is
$J^\top Q J$. Without free or ball joints, everything reduces to plain vectors.

## 3. Dynamics and derivatives (`dynamics.py`)

The solver only needs two batched operations on a backend:

- `step(x, u)`: advance $B$ states by one step. The CPU backend runs MuJoCo's
  multithreaded `rollout`. Diverged rows (values above $10^6$) return NaN instead of
  MuJoCo's silent reset to `qpos0`.
- `linearize(x, u)`: $A_t = \partial f / \partial x$, $B_t = \partial f / \partial u$ by
  finite differences in the tangent space, all time steps in **one batch**:
  - central differences (default): $2 N (n_{dx} + n_u)$ steps, error $O(\varepsilon^2)$;
  - forward differences (`central=False`): $N (n_{dx} + n_u + 1)$ steps, half the cost;
  - `skip_jumps=True`: central, but one-sided in the directions where the state jumps to one
    side because a contact is just being made. The central difference there is the jump divided
    by $2\varepsilon$, in the millions.

  MuJoCo has no analytic derivatives of a step (`mjd_transitionFD` uses finite differences too),
  and MuJoCo Warp 4.2 registers none. With contacts, $\varepsilon$ (`eps`) should be small: a
  difference across a kink mixes both sides. The walk uses $10^{-8}$ instead of $10^{-6}$.

`warp_dynamics.py` implements the same interface with MuJoCo Warp (one world per
batch row, float32).

Second derivatives of the dynamics and of the constraints are never used: this is
iLQR, or Gauss-Newton DDP.

### Smoothed Jacobians (`smoothing.py`, optional)

`Smoothed(dyn, sigma)` replaces `linearize` by the bundled gradient of Suh, Pang and Tedrake
(arXiv:2109.05143), and leaves `step` as it is.

- `method="difference"` (default): central differences with the step $\sigma_j$ in direction
  $j$, which is the average of the exact column over $[-\sigma_j, \sigma_j]$ along that
  direction. The cost is that of the exact Jacobians, and there are no random numbers.

The other two are the paper's, with changes
$w_i \sim \mathcal N(0, \operatorname{diag}(\sigma^2))$ of the state (in the tangent space) and
the control, drawn in pairs $\pm w_i$:

- `method="fit"`: $[A_t\ B_t] = \arg\min_J \sum_i \lVert f(z_t \oplus w_i) \ominus f(z_t) - J w_i \rVert^2$,
  with $z_t = (x_t, u_t)$, from $N \ge 2 (n_{dx} + n_u)$ steps per time step (by default twice that,
  which is twice the cost of central differences). Diverged samples are left out.
- `method="average"`: $[A_t\ B_t] = \frac{1}{N} \sum_i \partial f / \partial z\,(z_t \oplus w_i)$, from $N$
  linearizations (by default 8). At a jump of $f$ this misses the jump; the other two do not.

Call $k$ of `linearize` uses $\sigma\,\texttt{decay}^k$, and the exact Jacobians once that
factor is below `exact_below` ($10^{-3}$). While $\sigma > 0$ the step of the inner loop is a
descent direction of the smoothed problem, not of the simulated one, so the line search can fail
and the stop test of section 6 says little. The paper solves a QP at every step of a rollout
instead of a backward pass; here the smoothed Jacobians go into the same backward pass and line
search as the exact ones.

## 4. The augmented barrier (`penalty.py`)

### Inequalities

Each inequality $c \le 0$ has a multiplier $\lambda > 0$ and contributes

$$
P(c) = \lambda\, w\, \phi(c / w), \qquad w = \tau \min(\lambda, 1 / \lambda),
$$

$$
\phi(s) = \begin{cases} -\log(1 - s) & s \le s_0 \\[2pt]
-\log d + \dfrac{r}{d} + \dfrac12\Big(\dfrac{r}{d}\Big)^2,\quad d = 1 - s_0,\ r = s - s_0 & s > s_0 \end{cases}
\qquad (s_0 = 0.5)
$$

- $\phi$ is a **log barrier with its wall at** $c = w$, not at $c = 0$, so slightly
  infeasible points still have a finite value. Past $s_0$ it continues as the quadratic
  that matches value, slope and curvature ($C^2$), so any infeasible point, however far,
  is accepted. The guess may be infeasible.
- Because $\phi(0) = 0$ and $\phi'(0) = 1$, it is also an **augmented Lagrangian** term:
  $\partial P / \partial c = \lambda\, \phi'(c/w)$ equals $\lambda$ at $c = 0$.
- Derivatives used in the expansion: $P' = \lambda \phi'(c/w)$, $P'' = (\lambda / w)\, \phi''(c/w)$.

**Multiplier update** (first order, after each inner solve that converged):

$$\lambda \leftarrow \max\big(\lambda\, \phi'(c / w),\ 10^{-10}\big)$$

With this $w$, a satisfied constraint ends with
$\lambda |c| < \tau$ after the update, so $\tau$ **bounds the complementarity error**, as
the barrier parameter does in an interior-point method, and it can shrink at every outer
iteration.

A small multiplier does not weaken the penalty on a violation: its curvature
$(\lambda / w)\, \phi''$ is at least $1 / \tau$, as in the classic augmented Lagrangian. With
$w = \tau$ for $\lambda < 1$ it would vanish along with $\lambda$, and a limit that was once far
away could later be broken at no cost.

The update holds at a minimum of $\mathcal J$. After an inner solve that stalled, the
multipliers stay as they are and only $\tau$ shrinks. Otherwise the multiplier of a violated
constraint grows with its own square and can run away within a few rounds.

### Equalities

The terminal equality $e = h(x_N)$ uses a plain augmented Lagrangian,

$$P_{\mathrm{eq}}(e) = \lambda_{\mathrm{eq}}^\top e + \frac{\|e\|^2}{2\tau_{\mathrm{eq}}},\qquad \tau_{\mathrm{eq}} = \max(\tau, 10^{-4}),$$

with the update $\lambda_{\mathrm{eq}} \leftarrow \lambda_{\mathrm{eq}} + e / \tau_{\mathrm{eq}}$.

### Penalized objective

$$
\mathcal{J}(x, u) = \text{cost}(x,u) + \Delta t \sum_t \sum_i P\big(c_i(x_t,u_t)\big) + \sum_i P_{\mathrm{eq}}\big(h_i(x_N)\big)
$$

This replaces the separate augmented Lagrangian and relaxed-barrier stages of the old
MATLAB solvers.

## 5. Outer loop (`solver.py`, `solve`)

```
initialize: simulate each phase open loop from the guessed phase starts
            (the first phase starts at x0); λ = 1, λ_eq = 0, τ = τ0
for i = 1 .. max_outer:
    tol = max(tol_min, min(tol_early, tol_early · τ / τ0))   # inner tolerance tightens with τ
    (x, u) = inner iLQR solve of 𝒥 with λ, τ fixed           # section 6
    if the inner solve stalled and merging is on: merge phases, solve again   # section 7
    if the inner solve converged: update λ, λ_eq            # section 4
    viol = max(c, 0), term = |h(x_N)|, comp = max |λ c|
    if inner converged and max(viol, term, comp) < con_tol: return "converged"
    if max(viol, term) has not halved in `stall` iterations and is > stall_tol:
        return "infeasible"            # stuck at an infeasible point from this guess: restart
    τ ← max(τ_min, τ_scale · τ)
return "max_iterations"
```

**Restarts.** An infeasible result usually means that the guess took a wrong route, e.g.
between two obstacles that overlap. The solve then starts again from the original guess plus
a smooth random motion, up to `restarts` times, and returns the first converged result:

$$\delta q(s) = \sum_{k=1}^{3} \frac{a_k}{k} \sin(k \pi s),\qquad a_k \sim \sigma\,\mathcal N(0, 1)\ \text{for a random half of the joints},\qquad s = t / N,$$

with matching velocities and $\sigma$ log-uniform in `restart_scale`, since neither the size
nor the joints of a useful detour are known. Changes start from the guess and not from the
infeasible point, from which they lead back to it. Restarts use at least 30 phases, because
only the states at the phase starts carry the change. If all fail, the result with the
smallest violation is returned as "infeasible", which is no proof that there is no solution.

The returned `Result.penalty` holds $\lambda$, $\lambda_{\mathrm{eq}}$ and $\tau$, so a later
solve can continue from it, e.g. to polish a float32 (Warp) solution with float64 CPU
MuJoCo.

## 6. Inner loop: multiple-shooting iLQR (`solver.py`, `_minimize`)

### Phases and gaps

The horizon of $N$ steps is split into $M$ **phases** (`Options.phases`) of equal length,
or differing by one step if $M$ does not divide $N$. Each phase is simulated from its own start state, so the trajectory
may have **gaps** at the phase boundaries:

$$g_t = f(x_t, u_t) \ominus x_{t+1},$$

which are nonzero only where $t+1$ is a phase start. All phases are simulated in one
batch, step by step, so $M$ phases of length $N/M$ cost $N/M$ batched calls instead of
$N$ sequential ones.

Each inner iteration does the following.

### 6.1 Linearize and expand

All $N$ steps are linearized in one batch (section 3). The penalized objective is
expanded to second order (Gauss-Newton):

$$
\begin{aligned}
\ell_x &= \Delta t\,\big(J^\top Q e_t + c_x^\top P'\big), &
\ell_u &= \Delta t\,\big(R(u_t - u^{\mathrm{ref}}_t) + c_u^\top P'\big), \\
\ell_{xx} &= \Delta t\,\big(J^\top Q J + c_x^\top \mathrm{diag}(P'') c_x\big), &
\ell_{uu} &= \Delta t\,\big(R + c_u^\top \mathrm{diag}(P'') c_u\big), \\
\ell_{ux} &= \Delta t\, c_u^\top \mathrm{diag}(P'') c_x, &
v_x^N &= J^\top Q_f e_N + h_x^\top P_{\mathrm{eq}}', \quad V_{xx}^N = J^\top Q_f J + h_x^\top \mathrm{diag}(P_{\mathrm{eq}}'') h_x,
\end{aligned}
$$

with $e_t = x_t \ominus x^f_t$ and $J$ the Jacobian of $\ominus$ (identity without rotations).

### 6.2 Backward pass with gaps (`riccati.py`, `backward`)

A Riccati recursion that accounts for the gap entering each node. For
$t = N-1, \dots, 0$:

$$
\begin{aligned}
\tilde v &= v_{t+1} + V_{t+1}\, g_t \\
Q_x &= \ell_x + A^\top \tilde v, \quad Q_u = \ell_u + B^\top \tilde v \\
Q_{xx} &= \ell_{xx} + A^\top V_{t+1} A, \quad Q_{uu} = \ell_{uu} + B^\top V_{t+1} B, \quad Q_{ux} = \ell_{ux} + B^\top V_{t+1} A \\
k_t &= -(Q_{uu} + \mu I)^{-1} Q_u, \qquad K_t = -(Q_{uu} + \mu I)^{-1} Q_{ux} \\
v_t &= Q_x + K_t^\top (Q_{uu} k_t + Q_u) + Q_{ux}^\top k_t \\
V_t &= Q_{xx} + K_t^\top (Q_{uu} K_t + Q_{ux}) + Q_{ux}^\top K_t \quad \text{(symmetrized)}
\end{aligned}
$$

The solve uses an in-place Cholesky factorization. If $Q_{uu} + \mu I$ is not positive
definite, the regularization grows, $\mu \leftarrow \max(10\mu, 10^{-6})$, and the pass is
repeated; the solve gives up above $\mu = 10^8$. After an accepted step $\mu$ shrinks by
10 (to 0 below $10^{-6}$). The loops over time are compiled with Numba; matrix products
use BLAS.

### 6.3 Linear rollout (`riccati.py`, `linear_rollout`)

The full step of the linearized problem:

$$\delta x_0 = 0,\qquad \delta u_t = k_t + K_t\,\delta x_t,\qquad \delta x_{t+1} = A_t\,\delta x_t + B_t\,\delta u_t + g_t.$$

Since the gaps enter linearly, the step for a step size $\alpha$ is $\alpha$ times this one.
It gives:

- the directional derivative $s = \sum_t (\ell_x \cdot \delta x_t + \ell_u \cdot \delta u_t) + v_x^N \cdot \delta x_N$;
- the new **phase starts** $x_{\mathrm{start}} \oplus \alpha\, \delta x_{\mathrm{start}}$. Taking
  them from the linear rollout, instead of keeping them fixed, makes every gap shrink by
  the factor $1 - \alpha$ (to first order).

**Stopping test:** the inner loop stops when $\max |g| < $ `gap_tol` and
$|s| < \text{tol}\,(1 + |\mathcal J|)$. On the first iteration the tolerance is at
rounding level, so at least one step is taken; otherwise a small multiplier change could
leave the iterate unchanged and the multipliers would cycle.

### 6.4 Forward pass: batched line search

Each phase is simulated in closed loop from its new start:

$$u_t = \bar u_t + \alpha\, k_t + K_t\,(x_t \ominus \bar x_t),\qquad x_{t+1} = f(x_t, u_t).$$

The step sizes are $\alpha \in \{1, \tfrac12, \dots, 2^{-11}\}$, simulated together in the
batch, in three groups: first $\{1\}$ alone, then $\{\tfrac12, \tfrac14, \tfrac18\}$, and
the rest only if those fail. The full step usually passes.

### 6.5 Merit function

A step is judged by the penalized objective **plus the predicted cost of closing the
remaining gaps**, taken from the quadratic model of the value function at each phase start
$j$:

$$
m(\alpha) = \mathcal J\big(x(\alpha), u(\alpha)\big) + \sum_j p_j^\top g_j(\alpha) + \frac{\gamma}{2}\sum_j g_j(\alpha)^\top W_j\, g_j(\alpha),
\qquad p_j = v_j + V_j\, \delta x_j,
$$

with $\gamma = $ `gap_factor` $= 10$ and $W_j$ the Hessian $V_j$ at the first step of the inner solve. Here $p_j$ acts as the multiplier of the gap
constraint. The step is a descent direction for $m$, and unlike an $\ell_1$ penalty on the
gaps, $m$ does not reject good steps because of their second-order gaps. The quadratic term
is raised by $\gamma$ because the model hardly prices gaps in some directions; 10 and 100
work alike. $W_j$ stays fixed within an inner solve: near a contact that just opens or closes,
$V_j$ can be a million times larger for a single step. Priced with that, closing a gap
would be worth ruining the motion, and the next step would no longer see a reason to repair it.

**Armijo test** with $c = 10^{-4}$ and a noise allowance at rounding level:

$$m(\alpha) \le m(0) + c\,\alpha\, \min\!\big(s - \textstyle\sum_j p_j^\top g_j - \gamma \sum_j g_j^\top W_j g_j,\ 0\big) + \text{noise}.$$

Among the step sizes that pass, the one with the **lowest merit** is taken. If none
passes, $\mu$ grows and the iteration is repeated.

### 6.6 Stall detection

If `max_small` (8) steps in a row have $\alpha < 0.1$ and there is more than one phase,
the inner loop stops early so the phases can be merged.

### 6.7 Damping (`Options.damping`, optional)

By default $\mu$ is only raised after every step size has failed, and falls again after any
success. With contacts this makes the solver crawl. The control cost is small, so the full step
changes the torques by several N m for a tiny predicted gain, leaves the region where the linear
model holds, and is cut to a few percent of its length in every iteration. With `damping`,
$\mu$ is kept and follows how the last step went:

| Last iteration | $\mu$ |
| --- | --- |
| the full step passed | divided by 3 |
| $\alpha < \tfrac12$ | times 10 |
| no step passed | times 10, and the iteration is repeated |

Only the step sizes 1 to $\tfrac18$ are tried, and the next inner solve starts with at most
$\mu = 10^{-2}$. A damped step is small everywhere, so the predicted decrease of the step without
damping decides about convergence.

If the minimum lies on a kink of the dynamics, the gradient does not vanish there and the test of
section 6.3 is never met. Two signs of that also end the inner solve:

- $\mu$ passes $10^8$: no step lowers the merit, however small;
- the last 10 steps together lowered the merit by less than the inner tolerance.

Small gaps may be left at such a point. They are closed as in section 7, by simulating from $x_0$
with the gains of the undamped step, if that raises the objective by less than the tolerance; the
phases stay. If it does not, the inner solve counts as not converged. `Result.kinks` counts the
inner solves that ended this way. A result with `kinks > 0` and status "converged" meets all
constraints and is a point the solver cannot improve, which is weaker than a zero gradient.

When the whole solve ends, the gaps are closed in the same way once more, however small, if the
constraints still hold. A walk is unstable, so its simulation multiplies even gaps below `gap_tol`:
one walk with all gaps below $10^{-8}$ ended 0.7 m from the plan when its controls were replayed.

## 7. Merging the phases (`solver.py`, `_merge`)

With contacts, the kinks of the dynamics (touching, sticking, slipping) can make multiple
shooting zigzag forever with small gaps. When the inner loop stalls:

1. Simulate from $x_0$ as one phase with feedback and no feedforward
   ($\alpha = 0$): $u_t = \bar u_t + K_t (x_t \ominus \bar x_t)$. This closes all gaps. The gains
   come from a backward pass with as little damping as possible, since those of the last failed
   step are damped so much that they are almost zero.
2. Accept if the objective rises by less than $0.1\,(1 + |\mathcal J|)$; otherwise keep
   the phases. A legged robot often falls in this simulation, and must not be accepted then.
3. If it is refused, join the phases in pairs with the same simulation and the same test, which
   closes every other gap. The error of an unstable motion grows exponentially with the
   simulated length, and this only doubles it.
4. Continue the inner solve with the phases that are left (single shooting has no gaps to
   trade). If it stalls again, go back to step 1. The loop ends if both are refused.

Merging is on by default only for float64 backends (`Options.merge = None`), because it
gives up batching over phases, which a GPU backend needs, and in float32 small steps are
often just rounding. It is also off with `damping`, which deals with the same stalls.

## 8. Tolerances and float32

Each backend reports its machine precision $r$ (`dyn.precision`). Floors derived from it
only matter for float32 (Warp):

| Quantity | Value |
| --- | --- |
| gap tolerance | $\max(10^{-8},\ 1000\,r)$ |
| inner tolerance | $\max(10^{-7},\ 32\,r)$ |
| constraint tolerance | $\max(10^{-6},\ 1000\,r)$ |
| minimum $\tau$ | $\max(5\cdot10^{-7},\ 500\,r)$ |
| line-search noise | $\max(10^{-12},\ 8\,r)\,(1 + |m|)$ |

The gap floor is far above the error of one step because feedback gains (up to about
$10^4$ near active constraints) amplify rounding within a phase. With Warp the solver
therefore reaches about $10^{-4}$; `--polish` continues with float64 to $10^{-6}$.

## 9. Model predictive control (`mpc.py`)

`MPC` tracks the reference of a long problem by solving a short window (`horizon` steps)
from the measured state, again and again:

- **One phase per time step** (the default). The difference between the measured state and
  the planned one is then just a gap, which the next step closes.
- **One iLQR iteration** per plan (`max_outer = 1`, `max_inner = iterations = 1`) with only
  4 step sizes ($1$ to $\tfrac18$). If none helps, the shifted plan is kept, which bounds
  the planning time.
- **Warm start:** the previous plan, shifted in time; nodes past its end come from the
  reference.
- The terminal equality of the long problem is dropped and $Q_f$ is applied at the end of
  the window. A fresh penalty with $\tau = 10^{-2}$ is used for each plan; merging is off.
- The returned gains are scaled by `feedback` ($\le 1$ can be steadier when the real
  contacts differ from the planned ones). Between plans the robot applies
  $u = \bar u_t + K_t (x \ominus \bar x_t)$.

The examples build on this: ANYmal trotting (`examples/optimize/mpc_trot.py`) and the Unitree G1
(`examples/optimize/humanoid.py`), where a linear-inverted-pendulum capture-point rule moves the
footholds at every plan (`examples/optimize/stepping.py`) and capsule constraints keep the limbs
apart (`examples/optimize/limbs.py`). These are applications of the solver, not part of it.

## 10. Default options

| Option | Default | Meaning |
| --- | --- | --- |
| `phases` | 100 | number of shooting phases $M$ |
| `n_alphas` | 12 | step sizes $2^0 \dots 2^{-11}$ |
| `max_inner` / `max_outer` | 100 / 30 | iteration limits |
| `tol`, `tol_early` | 1e-7, 1e-4 | inner tolerance, final and initial |
| `gap_tol` | 1e-8 | largest gap at convergence |
| `con_tol` | 1e-6 | violation, terminal error and complementarity |
| `tau0`, `tau_scale`, `tau_min` | 0.1, 0.2, 5e-7 | barrier schedule |
| `armijo`, `gap_factor` | 1e-4, 10 | line search |
| `max_small` | 8 | small steps in a row before merging |
| `merge` | None | merge stalled phases; None means float64 backends only, without `damping` |
| `damping` | False | adapt $\mu$ to the last step and accept a minimum on a kink (section 6.7) |
| `reg_first`, `reg_last` | 1e-6, 1e8 | $\mu$ after the first failed step, and the largest one before giving up |
| `all_steps` | False | simulate all step sizes at once, for problems where long steps fail, such as the hand |
| `stall`, `stall_tol` | 5, 1e-3 | infeasibility detection |
| `restarts`, `restart_scale`, `seed` | 12, (0.1, 2), 0 | new tries from changed guesses |

## 11. Random search (`search.py`)

The solver follows gradients, so it does not find a motion in which a contact first has to be
given up: a foot that has to lift to step, or a finger that has to let go to grip again. Two
examples get such motions from a random search and leave the rest to the solver. The search is
not part of the solver and uses no derivatives. `search.py` holds what both searches share.

### One search

The robot is driven by joint position targets $u_t$ (its position controllers), so that a random
change of $u$ still gives a sensible motion. A plan is the targets of the next $T$ steps. From
the current state $x$, one search

1. makes $n$ candidates $u^i_t = \bar u_t + \sum_k S_{tk}\,\delta^i_k$ from the last plan
   $\bar u$ (`changes`, `shape`). The $K$ knots $\delta^i_k \sim s_i\,\sigma\,\mathcal N(0, I)$
   are joined by straight lines, $S_{tk} = \max(0,\ 1 - |t (K - 1) / T - k|)$. Each candidate has
   its own size $s_i$, one of three, and changes 30 %, 60 % or all of the joints (of the legs,
   for the walk). The first candidate is $\bar u$ itself and the second is the rest pose, so
   the search can always keep its plan or stand still;
2. simulates all candidates for $T$ steps on the CPU threads (`Simulator`, which is MuJoCo's
   `rollout`) and gives each the average of a cost over its states, with the last state weighted
   more. A candidate that diverges costs infinity;
3. optionally searches again around the best (`average`, `small_changes`): the new centre is the
   average of the `elite` best, with the weights
   $w_i \propto \exp(-3\,(c_i - c_{\min}) / (c_{\text{elite}} - c_{\min}))$, and $n/2$ candidates
   with sizes of 5, 15 or 30 % of $\sigma$ are simulated around it. The centre and the best so
   far are among them;
4. returns the best candidate. The robot follows its first few steps, the plan is shifted by
   them, and the search runs again.

This is predictive sampling with a round or two of a cross-entropy-like update. Every random
number comes from one generator, so a seed gives the same motion again.

| | Walk (`examples/contact/quadruped_walk.py`) | Cube (`examples/contact/inhand.py`) |
| --- | --- | --- |
| candidates $n$ | 1,024 | 512 |
| horizon $T$, knots $K$ | 0.4 s, 4 | 0.5 s, 5 |
| a new search every | 40 ms | 50 ms |
| $\sigma$ | 0.35 rad | 0.6 rad, less for joints with a range below 1 rad |
| sizes $s_i$ | 0.15, 0.5, 1 | 0.1, 0.4, 1 |
| searches around the best | 2, of the 10 best | none (`Settings.rounds`) |
| weight of the last state | 5 | 8 |

### Walk: steps among the candidates

Random joint motions alone rarely lift a foot and put it down further ahead. So half of the
candidates of the walk are random steps instead (`random_steps`):

- which legs step is random; in half of these candidates it is only the foot that is furthest
  behind its place under the trunk;
- a step starts between 0.1 s ago and 0.28 s from now, lasts 0.15 to 0.35 s and lifts the foot by
  3 to 12 cm. In 80 % of them it aims at where the foot belongs 0.4 s from now, plus noise;
- in 60 % of them the trunk drifts at a random velocity, and in 60 % forwards at the walking
  speed;
- a leg in the air hands its share of the weight to the others, through the joint targets;
- the foot motions become joint targets with the inverse of the leg Jacobians at the standing
  pose.

The cost asks for the walking speed of 0.25 m/s until the goal, a level trunk at standing
height, feet near their places under the moving trunk, no foot higher than 10 cm, and no foot
speed along the floor: $6 \sum_{\text{feet}} |v_{xy}|\, e^{-h / 2\,\text{cm}}$ with the foot height
$h$. The search simulates with stiff friction (`impratio` 100) and a torque limit on the
position controllers.

The walk that the search finds slides and jerks. It only supplies the contact schedule
(`footholds`): a foot is in a step while it is more than 1 cm above the floor; stances
shorter than 60 ms and steps shorter than 80 ms are dropped, and of a step longer than 0.45 s
only the 0.45 s in which the foot travels most are kept. A foot that was dragged further than
15 cm during a stance gets extra steps of 0.35 s, when the fewest other feet are in the air. Each
foothold is the average place of the foot during its stance. Inverse kinematics turns these
into the reference states of the problem (`sketch`), and the solver then finds the torques
and forces (`refine`), in two solves.

MuJoCo's step is smooth in pieces. Its borders are where a contact force switches on, at zero
distance and at once (a jump, 152 N in one walk), and where one of the four edge forces of the
friction pyramid drops to zero (a kink). The best motion within a piece often lies on its border,
so a solver that follows derivatives is drawn there and gets stuck.

1. The free solve starts from the sketch with 2 steps per phase, `damping` and 2 outer iterations.
   Contacts may change. It ends where it gets stuck, after seconds, often with gaps left. It uses
   softer friction (`impratio` 45), because it gets stuck early with stiff friction.
2. The second solve uses `impratio` 100 and keeps the contact pattern of that motion
   (`ContactPattern` in `examples/optimize/systems.py`): for each foot and time step the distance to the
   floor keeps its sign, with 0.1 mm to spare. This is a path constraint, and the motion may break
   it at first: the free solve often ends with a foot within nanometres of the switch, and the
   penalty then moves it away. `Problem.inside` also refuses every step in which a foot crosses the
   floor, so the jumps are never reached. It is looser than the constraint by those 0.1 mm;
   otherwise a foot at its limit blocks all steps before the multiplier can push it back. The kinks
   of the friction remain, and `damping` accepts them.

The second solve has one step per phase. Then no step is simulated from the end of another one
at the start, so all states stay where they are and in the pattern, although the friction has
changed; the difference shows up as gaps, which the solver closes. With 8 steps per phase, the
simulated feet left the pattern, and the solver could not take a single step.

**Switching contacts.** The pattern may not fit the goal: a foot then sits at its limit, usually in
the first or last step of a stance, with a large multiplier. If the second solve fails, all such
contacts are switched, which moves a touchdown or lift-off by a step. The leg joints
move the foot just across the surface (`ContactPattern.switched`), and the solve is repeated from
there, up to 3 times. If it still fails, the same is done with `impratio` 45, and its walk is the
start for another try with 100; if that fails too, the walk with 45 is the result.

The pattern cannot be kept from the sketch on: that is a drawn motion, and making it consistent
needs many contacts to change.

The feet creep under load at a speed that `impratio` sets: MuJoCo's friction is soft. `--slip` adds
a last solve from the converged walk with `NoSlip` (same file). It limits the
horizontal speed of the feet that stand, $(|v_{xy}| / v_{\max})^2 \le 1$, except within 3 steps of a
touchdown or lift-off, with an exact Jacobian from `mj_jacDot`.

### Cube: comparing the finalists

The cost of the cube search is the rotation and distance of the cube from a target that is at
most 30 degrees ahead of its orientation now, plus small costs on the joints, their speed and the spin
of the cube. A grasp that works in one simulation often slips in another, so the 12 best
candidates are simulated again with a time step of 2 ms instead of 10 ms and with 0.8, 1 and 1.25 times
the friction, and the one with the best average cost is carried out (`compare`). Within 10 degrees
and 15 mm of the target the solver takes over; its plans then compete with a searched motion in
the same comparison.
