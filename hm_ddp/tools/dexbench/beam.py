"""beam.py TASK NAME SEED THREADS [key=value...]: several motions side by side; goes back and searches wider when an object gets too far off."""
import sys, time, mujoco, numpy as np, track, quick, bench as B
from hm_ddp import search, MujocoCPU
class Tips(quick.Sim):
    """Simulates like Sim, and appends the fingertip positions to each state."""
    def run(self, m, x, us, sub):
        s = np.zeros((len(us), self.nstate)); s[:, 1:1+x.shape[-1]] = x; out, sens = self.pool.rollout(m, self.data, s, np.repeat(us, sub, 1) if sub > 1 else us); return np.concatenate([out[:, sub-1::sub, 1:1+x.shape[-1]], sens[:, sub-1::sub, -self.ntip:]], -1)
class T2(track.Track):
    turn, hold, wide, grip, calm = 16., .05, .35, 2000., 2e-5
    tie, firm = 1, 1.
    def ready(self):
        """Fingertips of the recording, and how much each counts: more when it is near an object."""
        b, m, d = self.b, self.m, self.d; self.tip = np.concatenate([b.tips[s] for s in b.sides], 1); W = np.zeros(self.tip.shape[:2]); G = {p: [g for g in range(m.ngeom) if m.geom_bodyid[g] == m.body(f"object_{p}").id and m.geom_contype[g]] for p in b.parts}
        sites = [m.geom_bodyid == m.site_bodyid[m.site(f"{s}_tip{i}").id] for s in b.sides for i in range(5)]
        for t in range(0, b.N+1, 5):
            d.qpos[:] = self.Q[t]; mujoco.mj_kinematics(m, d)
            for i, k in enumerate(sites): W[t:t+5, i] = min([mujoco.mj_geomDistance(m, d, h, g, .03, None) for h in np.flatnonzero(k & (m.geom_contype > 0)) for g in sum(G.values(), [])] or [.03])
        self.fv = np.concatenate([m.jnt_dofadr[m.actuator_trnid[self.fact[s], 0]] for s in b.sides]); self.near = .15+np.clip(1-np.maximum(W, 0)/.02, 0, 1)
    def tipcost(self, xs, t0):
        k, nx = self.tip.shape[1], self.m.nq+self.m.nv; t = np.minimum(np.arange(t0+1, t0+1+xs.shape[1]), self.b.N); p = xs[..., nx:].reshape(*xs.shape[:2], k, 3); r = self.tip[t]
        if len(self.b.parts) == 1:  # as seen from the object
            a = self.oq[self.b.parts[0]]; o, R = self.b.obj[self.b.parts[0]]; r = np.einsum("tji,tkj->tki", R[t].as_matrix(), r-o[t][:, None]); M = np.zeros((*xs.shape[:2], 9)); q = xs[..., a+3:a+7]; q = q/np.linalg.norm(q, axis=-1, keepdims=True); w, x, y, z = np.moveaxis(q, -1, 0)
            M = np.stack([1-2*(y*y+z*z), 2*(x*y-w*z), 2*(x*z+w*y), 2*(x*y+w*z), 1-2*(x*x+z*z), 2*(y*z-w*x), 2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)], -1).reshape(*xs.shape[:2], 3, 3); p = np.einsum("ntji,ntkj->ntki", M, p-xs[..., None, a:a+3])
        return self.grip*(self.near[t]*np.minimum(((p-r)**2).sum(-1), .03**2)).sum(-1)
    def cost(self, xs, us, t0):
        c = super().cost(xs, us, t0); v = xs[..., self.m.nq+self.fv]; c = c+self.calm*((np.diff(v, axis=-2)/B.DT)**2).sum(-1).mean(-1); c = np.nan_to_num(c+(self.tipcost(xs, t0).mean(-1) if self.grip and xs.shape[-1] > self.m.nq+self.m.nv else 0), nan=np.inf); return c+sum((400*np.maximum(0, a-.35)**2+4e5*np.maximum(0, e-.02)**2).mean(-1) for e, a in self.errors(xs, t0+1).values())
def run(T, name, seed, threads, samples=1024, parents=6, H=40, knots=4, every=5, rounds=2, first=16, keep=.35, start=0, stop=0, warm="", deg=27., mm=30., back=60, tries_max=40, say=True):
    m, N = T.m, T.b.N; stop = int(stop) or N; rng = np.random.default_rng(seed); pool = Tips(m, threads); pool.ntip = 15*len(T.b.sides); T.ready(); nx = m.nq+m.nv; c = quick.cheap(m, bench=T.b); dyn = MujocoCPU(m, nthread=min(parents, threads), substeps=B.SUB); shape = search.shape(H, knots); U = np.r_[T.U[:-1], np.tile(T.U[-1], (H, 1))]; x0 = np.r_[T.Q[0], np.zeros(m.nv)]; size = np.zeros(m.nu)
    if start: x0 = np.load(warm)["xs"][start]
    for s in T.b.sides: size[T.fact[s]] = T.wide; size[T.wact[s][:3]] = .02; size[T.wact[s][3:]] = .15
    # hist[t]: states (P, nx), deviations (P, H, nu), and for each its parent before and the states and controls between
    hist = {start: (x0[None], np.zeros((1, H, m.nu)), None, None, None)}; fails, far, t, t0, wide, log = 0, start, start, time.time(), 1., []
    while t < stop:
        X, dev = hist[t][:2]; P = len(X); n = int(samples*wide)//P; plan = U[t:t+H]; best = None
        for r in range(rounds):
            D = np.repeat(dev, n, 0); z = shape@search.changes(rng, n*P, knots, m.nu, [.1, .4, 1.] if r == 0 else [.05, .15, .3], size*(1 if wide == 1 else 1.4)); z = z-z[:, :1]*np.maximum(0, 1-np.arange(H)/8)[None, :, None]*T.tie; z[::n] = 0; u = np.clip(plan+D+z, T.low, T.high); u[1::n] = np.clip(plan+D[1::n]*(1-T.tie+T.tie*np.maximum(0, 1-np.arange(H)/10)[None, :, None]), T.low, T.high); own = np.repeat(np.arange(P), n)
            a = pool.run(c, X[own], u[:, :first], 1); q = T.cost(a, u[:, :first], t); k = np.unique(np.r_[np.argsort(q)[:int(keep*len(q))], [i*n+np.argmin(q[i*n:i*n+n]) for i in range(P)]]); u, own, a = u[k], own[k], a[k]; y = np.concatenate([a, pool.run(c, a[:, -1, :nx], u[:, first:], 1)], 1); v = T.cost(y, u, t); best_x = y[np.argmin(v)]
            if best is not None: u, own, v = np.concatenate([u, best[0]]), np.r_[own, best[1]], np.r_[v, best[2]]
            i = np.array([np.flatnonzero(own == p)[np.argmin(v[own == p])] for p in range(P)]); best = u[i], own[i], v[i]; dev = u[i]-plan
        if T.firm:  # the best ones again, with the objects nudged: what counts is how they do on average
            i = np.unique(np.r_[np.argsort(v)[:24], [np.flatnonzero(own == p)[np.argmin(v[own == p])] for p in range(P)]]); u, own, v = u[i], own[i], v[i]; E = 5; y0 = np.repeat(X[own], E, 0)
            for p in T.b.parts: j = m.nq+T.ov[p]; y0[:, j:j+3] += rng.normal(size=(len(y0), 3))*.04*T.firm; y0[:, j+3:j+6] += rng.normal(size=(len(y0), 3))*.6*T.firm
            w = T.cost(pool.run(c, y0, np.repeat(u, E, 0), 1), np.repeat(u, E, 0), t).reshape(-1, E); v = .4*v+.6*np.minimum(w, 200).mean(1)
        # the next ones: the best of all, at most two from one parent
        o, take, cnt = np.argsort(v), [], np.zeros(P, int)
        for j in o:
            if cnt[own[j]] < (parents if P == 1 else 2): take.append(j); cnt[own[j]] += 1
            if len(take) == parents: break
        L = min(every, stop-t); x, mid = X[own[take]], []
        for j in range(L): x = dyn.step(x, u[take, j]); mid.append(x)
        ok = np.isfinite(x).all(1)
        for e, a in T.errors(x[:, None], t+L).values(): ok &= (e[:, 0] < mm/1000) & (np.rad2deg(a[:, 0]) < deg)
        far = max(far, t+L)
        if not ok.any() and fails < tries_max:
            fails += 1; b = max(start, t-every*round(back/every*rng.uniform(.3, 1.5)*(1+fails % 4)/2)); b -= (b-start) % every; log.append((t, b)); wide = 1.5; t = b; [hist.pop(k) for k in list(hist) if k > t]; continue
        if not ok.any(): print(f"  gave up at {t/100:.2f} s, farthest {far/100:.2f} s", flush=True); break
        g = np.flatnonzero(ok) if ok.any() else np.arange(len(take)); take = np.array(take)[g]; d = u[take]-plan; hist[t+L] = x[g], np.concatenate([d[:, L:], np.repeat(d[:, -1:], L, 1)], 1)*.98, own[take], np.array(mid)[:, g].swapaxes(0, 1), u[take, :L]; t += L
        if t >= far: wide = 1.
        if say and t % 100 == 0: print(f"  t {t/100:.1f} s, {time.time()-t0:.0f} s, went back {fails} times, tips {1000*np.sqrt(np.mean([T.tipcost(best_x[None, -1:], t+len(u[0])-1)[0, 0]/T.grip/T.near[min(t+len(u[0]), N)].sum()])):.0f} mm, best {v.min():.2f}, {len(g)} motions, "+", ".join(f"{p} {1000*e.min():.0f} mm {np.rad2deg(a.min()):.0f} deg" for p, (e, a) in T.errors(x[g][:, None], t).items()), flush=True)
    i, S, C = 0, [], []
    while hist[t][2] is not None: _, _, par, mid, uu = hist[t]; S.append(mid[i]); C.append(uu[i]); t -= len(uu[i]); i = par[i]
    pool.close(); return np.r_[x0[None], np.concatenate(S[::-1])], np.concatenate(C[::-1]), time.time()-t0, log
if __name__ == "__main__":
    kw = {k: (v if k == "warm" else float(v) if k in ("keep", "turn", "hold", "wide", "deg", "mm", "grip", "calm", "firm") else int(v)) for k, v in (a.split("=") for a in sys.argv[5:])}; T = T2(sys.argv[1]); [setattr(T, k, kw.pop(k)) for k in ("turn", "hold", "wide", "grip", "calm", "tie", "firm") if k in kw]; n, a = sys.argv[2], kw.get("start", 0)
    xs, us, s, log = run(T, n, int(sys.argv[3]), int(sys.argv[4]), **kw); np.savez_compressed(n+".npz", xs=xs, us=us, start=a); e = T.errors(xs, a)
    print(f"{n}: {s:.0f} s, went back {len(log)} times; "+"; ".join(f"{p} mean {1000*x.mean():.0f} mm {np.rad2deg(y.mean()):.0f} deg, worst {1000*x.max():.0f} mm {np.rad2deg(y.max()):.0f} deg" for p, (x, y) in e.items()), flush=True)
