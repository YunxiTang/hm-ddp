"""refine.py TASK IN OUT THREADS MINUTES: HM-iLQR whose changes are smoothed in time before they are tried, so that the motion stays calm."""
import sys, time, numpy as np, track, bench as B, quick
from dataclasses import replace
from scipy.ndimage import gaussian_filter1d
from hm_ddp import HMDDP, MujocoCPU, Options
import improve as I
T = track.Track(sys.argv[1]); m = T.m; z = np.load(sys.argv[2]); xs, us = z["xs"], z["us"]; th, stop = int(sys.argv[4]), time.time()+60*float(sys.argv[5]); p = I.problem(T, xs, us); F = np.concatenate([T.fact[s] for s in T.b.sides]); fv = m.jnt_dofadr[m.actuator_trnid[F, 0]]+m.nq
R = p.R.copy(); R[F, F] = .1; p = replace(p, R=R, uref=us.copy()); exact = MujocoCPU(m, nthread=th, substeps=B.SUB); dyn = MujocoCPU(m, nthread=th, eps=3e-4, substeps=B.SUB, keep=len(us)); pool = quick.Sim(m, th); o = Options(phases=1, max_outer=1, max_inner=3, tau0=1e-3, merge=False, restarts=0, all_steps=True, reg_first=1e-2, reg_last=1e2)
def total(X, U): return p.cost(X, U, exact)+2e-3*.5*B.DT*((np.diff(X[..., fv], axis=-2)/B.DT)**2).sum((-1, -2))
cost = total(xs, us); print(f"start {cost:.2f}; {T.report(xs)}", flush=True); PART = 40; n = 0
while time.time() < stop:
    old = cost
    for s in [*range(p.N-PART, 0, -PART), 0]:
        if time.time() > stop: break
        e = min(p.N, s+3*PART); q = replace(p, x0=xs[s], xf=p.xf[s:e+1], uref=p.uref[s:e], N=e-s)  # a window; the rest follows and is judged too
        r = HMDDP(dyn, q, o).solve(xs[s:e+1], us[s:e]); d = np.zeros_like(us); d[s:e] = np.clip(r.us, T.low, T.high)-us[s:e]; w = np.ones(len(us)); w[s:s+6] = np.arange(6)/6; w[max(s+6, e-10):e] *= np.linspace(1, 0, e-max(s+6, e-10)) if e < p.N else 1
        U = np.clip(np.stack([us+a*(gaussian_filter1d(d, g, axis=0) if g else d)*w[:, None]*(np.arange(len(us)) >= s)[:, None] for g in (0, 1.5, 3, 6) for a in (1., .6, .3, .1)]), T.low, T.high); X = pool.run(m, xs[s], U[:, s:], B.SUB); X = np.concatenate([np.tile(xs[:s+1], (len(U), 1, 1)), X], 1); c = np.nan_to_num([total(x, u) for x, u in zip(X, U)], nan=np.inf); k = int(np.argmin(c))
        if c[k] < cost: xs, us, cost = X[k], U[k], c[k]
    n += 1; print(f"sweep {n}: {cost:.2f}; {T.report(xs)}", flush=True)
    if cost > .99*old: break
np.savez_compressed(sys.argv[3], xs=xs, us=us)
