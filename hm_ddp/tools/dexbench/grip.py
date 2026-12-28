"""grip.py TASK IN OUT THREADS MINUTES: like calm.py, but prices angles near the limits more steeply and judges the best changes under steady random pushes like the benchmark's, too: smooths short stretches of a solution; a change stays only if the whole motion, simulated in the exact model, gets better."""
import sys, time, mujoco, numpy as np, track, bench as B, quick
from scipy.ndimage import gaussian_filter1d
T = track.Track(sys.argv[1]); m = T.m; z = np.load(sys.argv[2]); us = z["us"].copy(); N = len(us); th = int(sys.argv[4]); stop = time.time()+60*float(sys.argv[5]); pool = quick.Sim(m, th); rng = np.random.default_rng(0); F = np.concatenate([T.fact[s] for s in T.b.sides]); fv = m.nq+m.jnt_dofadr[m.actuator_trnid[F, 0]]; J = m.jnt_qposadr[m.actuator_trnid[F, 0]]; t = np.minimum(np.arange(1, N+1), T.b.N); WEIGHT = float(sys.argv[6]) if len(sys.argv) > 6 else 1.2e-3
def parts(X, U):
    """Per motion: how far the objects are off (with a steep price near the limits), pose, shaking."""
    c = 0
    for e, a in T.errors(X, 1).values(): c = c+(3e4*np.minimum(e, .1)**2+8*np.minimum(a, 1.5)**2+1500*np.maximum(0, a-.28)**2+4e5*np.maximum(0, e-.015)**2).mean(-1)
    pose = (.05*(X[..., J]-T.Q[t][:, J])**2).sum(-1).mean(-1)+sum(60*((X[..., T.jq[s][0]:T.jq[s][0]+3]-T.Q[t, T.jq[s][0]:T.jq[s][0]+3])**2).sum(-1).mean(-1) for s in T.b.sides); return c, pose, WEIGHT*((np.diff(X[..., fv], axis=-2)/B.DT)**2).mean(-1).mean(-1)*len(fv)/22
def acc(x): q = x[:, J][::3]; return np.sqrt((np.diff(q, 2, axis=0)**2).mean())/.03**2
E, TOP = 32, 3
def pushes(n, seed):
    d = mujoco.MjData(m); d.qpos[:] = z["xs"][0][:m.nq]; mujoco.mj_forward(m, d); r = np.random.default_rng(seed); f = np.zeros((n, m.nbody, 6))
    for k in range(n):
        for p in T.b.parts: b = m.body(f"object_{p}").id; I = B.rot(d.xquat[b])*B.rot(m.body_iquat[b]); w = r.normal(size=3)*.3; f[k, b] = np.r_[r.normal(size=3)*.1*m.body_mass[b], I.apply(m.body_inertia[b]*I.inv().apply(w))]
    return f.reshape(n, -1)
SPEC = mujoco.mjtState.mjSTATE_CTRL | mujoco.mjtState.mjSTATE_XFRC_APPLIED
def pushed(x, U, f):
    """Motions from states x with controls U and one steady push f each."""
    s = np.zeros((len(U), pool.nstate)); s[:, 1:1+x.shape[-1]] = x; c = np.concatenate([np.repeat(U, B.SUB, 1), np.repeat(f[:, None], B.SUB*U.shape[1], 1)], -1); out, _ = pool.pool.rollout(m, pool.data, s, c, control_spec=int(SPEC)); return out[:, B.SUB-1::B.SUB, 1:1+x.shape[-1]]
def capped(X, U): return np.minimum(np.nan_to_num(sum(parts(X, U)), nan=60), 60)
PF = pushes(E, 5)
x0 = z["xs"][0]; X = pool.run(m, x0, us[None], B.SUB); C = parts(X, us[None]); cost = sum(C)[0]; xs = np.r_[x0[None], X[0]]; print(f"start {cost:.2f} = objects {C[0][0]:.2f}, pose {C[1][0]:.2f}, shaking {C[2][0]:.2f}; finger acceleration {acc(xs):.1f}; {T.report(xs)}", flush=True); n = took = 0; P = 4*th
XP = np.concatenate([np.repeat(xs[None, :1], E, 0), pushed(np.repeat(xs[:1], E, 0), np.repeat(us[None], E, 0), PF)], 1); wp = capped(XP[:, 1:], np.repeat(us[None], E, 0)).mean(); print(f"under pushes {wp:.2f}", flush=True)
while time.time() < stop:
    s = int(rng.integers(0, N-10)); s -= s % 5; base = xs[s]; U = np.repeat(us[None], P, 0)
    for k in range(P):
        a = int(rng.integers(s, min(N-5, s+60))); L = int(rng.choice([15, 30, 60, 120, 250])); e = min(N, a+L); g = rng.choice([1.5, 3, 6, 10]); w = np.ones(e-a); r = min(8, (e-a)//3); w[:r] = np.arange(r)/r
        if e < N: w[-r:] = np.arange(r)[::-1]/r
        some = (rng.random(m.nu) < rng.choice([.15, .5, 1.]))*rng.choice([.4, 1.]); lo = max(0, a-30); sm = gaussian_filter1d(U[k][lo:e+30], g, axis=0, mode="nearest")[a-lo:a-lo+e-a]; U[k][a:e] += (w[:, None]*some)*(sm-us[a:e])
        if rng.random() < .4: K = 3; U[k][a:e] += w[:, None]*np.clip(rng.normal(size=m.nu), -2, 2)*(rng.random(m.nu) < .15)*np.where(np.isin(np.arange(m.nu), F), .05, .004)
    U = np.clip(U, T.low, T.high); Y = pool.run(m, base, U[:, s:], B.SUB); Y = np.concatenate([np.repeat(xs[None, 1:s+1], P, 0), Y], 1); c = np.nan_to_num(sum(parts(Y, U)), nan=np.inf); k = int(np.argmin(c)); n += 1
    top = np.argsort(c)[:TOP]; V = np.repeat(U[top], E, 0); Z = pushed(np.tile(XP[:, s], (TOP, 1)), V[:, s:], np.tile(PF, (TOP, 1))); Z = np.concatenate([np.tile(XP[:, 1:s+1], (TOP, 1, 1)), Z], 1); w = capped(Z, V).reshape(TOP, E).mean(1); v = .3*c[top]+.7*w; i = int(np.argmin(v))
    if v[i] < .3*cost+.7*wp-1e-3: k = top[i]; cost, us, xs, took, wp = c[k], U[k].copy(), np.r_[x0[None], Y[k]], took+1, w[i]; XP = np.concatenate([XP[:, :1], Z[i*E:i*E+E]], 1)
    if n % 60 == 59: C = parts(xs[None, 1:], us[None]); print(f"  pushed {wp:.2f}; {n} rounds, {took} kept: {cost:.2f}, shaking {C[2][0]:.2f}, finger acceleration {acc(xs):.1f}; {T.report(xs)}", flush=True)
np.savez_compressed(sys.argv[3], xs=xs, us=us); print(f"pushed {wp:.2f}; {n} rounds, {took} kept: {cost:.2f}; finger acceleration {acc(xs):.1f}; {T.report(xs)}")
