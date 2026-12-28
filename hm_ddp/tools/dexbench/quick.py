"""quick.py TASK NAME SEED THREADS [key=value...]: the search with a cheaper planning model; the chosen motion is carried out with the exact one."""
import sys, time, copy, numpy as np, mujoco, track, bench as B
from hm_ddp import search, MujocoCPU
class Sim(search.Simulator):
    def run(self, m, x, us, sub):
        s = np.zeros((len(us), self.nstate)); s[:, 1:1+x.shape[-1]] = x; out, _ = self.pool.rollout(m, self.data, s, np.repeat(us, sub, 1) if sub > 1 else us); return out[:, sub-1::sub, 1:1+x.shape[-1]]
def cheap(m, sub=1, flat=1, twist=1, bench=None):
    c = copy.copy(m); c.opt.timestep = B.DT/sub
    if bench: bench.stiffen(c, B.DT/sub)
    if flat: c.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_MULTICCD)
    if not twist: c.geom_condim[:] = 3
    return c
def run(T, name, seed, threads, samples=512, H=40, knots=4, every=5, rounds=2, sub=1, flat=1, twist=1, first=16, keep=.35, start=0, stop=0, warm="", say=True):
    m, N = T.m, T.b.N; stop = int(stop) or N; rng = np.random.default_rng(seed); pool = Sim(m, threads); c = cheap(m, sub, flat, twist, T.b); dyn = MujocoCPU(m, nthread=1, substeps=B.SUB); shape = search.shape(H, knots); U = np.r_[T.U[:-1], np.tile(T.U[-1], (H, 1))]; x = np.r_[T.Q[0], np.zeros(m.nv)]; xs, sent = [x], []; size = np.zeros(m.nu)
    if start: z = np.load(warm); xs, sent = list(z["xs"][:start+1]), list(z["us"][:start]); x = xs[-1]
    for s in T.b.sides: size[T.fact[s]] = T.wide; size[T.wact[s][:3]] = .02; size[T.wact[s][3:]] = .15
    dev = np.zeros((H, m.nu)); t0 = time.time()
    for t in range(start, stop, every):
        plan = U[t:t+H]
        for r in range(rounds):
            tries = np.clip(plan+dev+shape@search.changes(rng, samples, knots, m.nu, [.1, .4, 1.] if r == 0 else [.05, .15, .3], size), T.low, T.high); tries[1] = np.clip(plan, T.low, T.high)
            if first: a = pool.run(c, x, tries[:, :first], sub); k = np.argsort(T.cost(a, tries[:, :first], t))[:int(keep*samples)]; tries, a = tries[k], a[k]; y = np.concatenate([a, pool.run(c, a[:, -1], tries[:, first:], sub)], 1)
            else: y = pool.run(c, x, tries, sub)
            v = T.cost(y, tries, t); b = tries[np.argmin(v)]; dev = b-plan
        for u in b[:min(every, stop-t)]: x = dyn.step(x[None], u[None])[0]; xs.append(x); sent.append(u)
        dev = np.r_[dev[every:], np.tile(dev[-1], (every, 1))]*.98
        if say and t % 100 == 0: np.savez_compressed(f"part_{name}.npz", xs=np.array(xs), us=np.array(sent)); print(f"  t {t/100:.1f} s cost {v.min():.3f} "+", ".join(f"{p} {1000*e[-1]:.0f} mm {np.rad2deg(a[-1]):.0f} deg" for p, (e, a) in T.errors(np.array(xs)).items()), flush=True)
    pool.close(); return np.array(xs), np.array(sent), time.time()-t0
def total(T, xs, us, a=0): return float(np.mean([T.cost(xs[t+1:t+41][None], us[t:t+40][None], t)[0] for t in range(a, len(us)-40, 20)]))
if __name__ == "__main__":
    kw = {k: (v if k == "warm" else float(v) if k in ("keep", "turn", "hold", "wide") else int(v)) for k, v in (a.split("=") for a in sys.argv[5:])}; T = track.Track(sys.argv[1]); [setattr(T, k, kw.pop(k)) for k in ("turn", "hold", "wide") if k in kw]; n, a = sys.argv[2], kw.get("start", 0)
    xs, us, s = run(T, n, int(sys.argv[3]), int(sys.argv[4]), **kw); np.savez_compressed(n+".npz", xs=xs, us=us); T.turn, T.hold = 4., .15; e = T.errors(xs[a:], a)
    print(f"{n}: {s:.0f} s, cost {total(T, xs, us, a):.3f}; "+"; ".join(f"{p} mean {1000*x.mean():.0f} mm {np.rad2deg(y.mean()):.0f} deg, worst {1000*x.max():.0f} mm {np.rad2deg(y.max()):.0f} deg" for p, (x, y) in e.items()), flush=True)
