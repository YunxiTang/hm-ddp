"""margin.py TASK IN OUT THREADS MINUTES: like calm.py, but prices angles near the limits more steeply and judges the best changes with nudged objects too: smooths short stretches of a solution; a change stays only if the whole motion, simulated in the exact model, gets better."""
import sys, time, numpy as np, track, bench as B, quick
from scipy.ndimage import gaussian_filter1d
T = track.Track(sys.argv[1]); m = T.m; z = np.load(sys.argv[2]); us = z["us"].copy(); N = len(us); th = int(sys.argv[4]); stop = time.time()+60*float(sys.argv[5]); pool = quick.Sim(m, th); rng = np.random.default_rng(0); F = np.concatenate([T.fact[s] for s in T.b.sides]); fv = m.nq+m.jnt_dofadr[m.actuator_trnid[F, 0]]; J = m.jnt_qposadr[m.actuator_trnid[F, 0]]; t = np.minimum(np.arange(1, N+1), T.b.N); WEIGHT = float(sys.argv[6]) if len(sys.argv) > 6 else 1.2e-3
def parts(X, U):
    """Per motion: how far the objects are off (with a steep price near the limits), pose, shaking."""
    c = 0
    for e, a in T.errors(X, 1).values(): c = c+(3e4*np.minimum(e, .1)**2+8*np.minimum(a, 1.5)**2+1500*np.maximum(0, a-.28)**2+4e5*np.maximum(0, e-.015)**2).mean(-1)
    pose = (.05*(X[..., J]-T.Q[t][:, J])**2).sum(-1).mean(-1)+sum(60*((X[..., T.jq[s][0]:T.jq[s][0]+3]-T.Q[t, T.jq[s][0]:T.jq[s][0]+3])**2).sum(-1).mean(-1) for s in T.b.sides); return c, pose, WEIGHT*((np.diff(X[..., fv], axis=-2)/B.DT)**2).mean(-1).mean(-1)*len(fv)/22
def acc(x): q = x[:, J][::3]; return np.sqrt((np.diff(q, 2, axis=0)**2).mean())/.03**2
x0 = z["xs"][0]; X = pool.run(m, x0, us[None], B.SUB); C = parts(X, us[None]); cost = sum(C)[0]; xs = np.r_[x0[None], X[0]]; print(f"start {cost:.2f} = objects {C[0][0]:.2f}, pose {C[1][0]:.2f}, shaking {C[2][0]:.2f}; finger acceleration {acc(xs):.1f}; {T.report(xs)}", flush=True); n = took = 0; P = 4*th; E = 8
while time.time() < stop:
    s = int(rng.integers(0, N-10)); s -= s % 5; base = xs[s]; U = np.repeat(us[None], P, 0)
    for k in range(P):
        a = int(rng.integers(s, min(N-5, s+60))); L = int(rng.choice([15, 30, 60, 120, 250])); e = min(N, a+L); g = rng.choice([1.5, 3, 6, 10]); w = np.ones(e-a); r = min(8, (e-a)//3); w[:r] = np.arange(r)/r
        if e < N: w[-r:] = np.arange(r)[::-1]/r
        some = (rng.random(m.nu) < rng.choice([.15, .5, 1.]))*rng.choice([.4, 1.]); lo = max(0, a-30); sm = gaussian_filter1d(U[k][lo:e+30], g, axis=0, mode="nearest")[a-lo:a-lo+e-a]; U[k][a:e] += (w[:, None]*some)*(sm-us[a:e])
        if rng.random() < .4: K = 3; U[k][a:e] += w[:, None]*np.clip(rng.normal(size=m.nu), -2, 2)*(rng.random(m.nu) < .15)*np.where(np.isin(np.arange(m.nu), F), .05, .004)
    U = np.clip(U, T.low, T.high); Y = pool.run(m, base, U[:, s:], B.SUB); Y = np.concatenate([np.repeat(xs[None, 1:s+1], P, 0), Y], 1); c = np.nan_to_num(sum(parts(Y, U)), nan=np.inf); k = int(np.argmin(c)); n += 1
    # the best few and the present motion, each with the same nudges of the objects at s
    if not c[k] < cost+.3: continue
    top = np.r_[np.argsort(c)[:7]]; V = np.concatenate([us[None], U[top]]); y0 = np.repeat(base[None], E, 0)
    for p in T.b.parts: j = m.nq+T.ov[p]; y0[:, j:j+3] += rng.normal(size=(E, 3))*.05; y0[:, j+3:j+6] += rng.normal(size=(E, 3))*.7
    Z = pool.run(m, np.tile(y0, (len(V), 1)), np.repeat(V[:, s:], E, 0), B.SUB); Z = np.concatenate([np.repeat(xs[None, 1:s+1], len(Z), 0), Z], 1)
    w = np.minimum(np.nan_to_num(sum(parts(Z, np.repeat(V, E, 0))), nan=60), 60).reshape(-1, E).mean(1); own = np.r_[cost, c[top]]; v = .4*own+.6*w; i = int(np.argmin(v))
    if i and v[i] < v[0]-1e-3: k = top[i-1]; cost, us, xs, took = c[k], U[k].copy(), np.r_[x0[None], Y[k]], took+1
    if n % 60 == 59: C = parts(xs[None, 1:], us[None]); print(f"  {n} rounds, {took} kept: {cost:.2f}, shaking {C[2][0]:.2f}, finger acceleration {acc(xs):.1f}; {T.report(xs)}", flush=True)
np.savez_compressed(sys.argv[3], xs=xs, us=us); print(f"{n} rounds, {took} kept: {cost:.2f}; finger acceleration {acc(xs):.1f}; {T.report(xs)}")
