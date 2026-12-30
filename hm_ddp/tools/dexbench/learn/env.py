"""env.py: the hands and the objects in simulation, for a policy that corrects planned commands: command = plan + SIZE * policy(state), after LeanRetarget (arXiv 2612.40583).
For any number of hands and objects. The first argument of the program is the folder with plan.npz, exact.mjb and cheap.mjb."""
import pathlib, sys, numpy as np, mujoco, torch, warp as wp, mujoco_warp as mjw
DIR = pathlib.Path(sys.argv[1]); D = "cuda:0" if torch.cuda.is_available() else "cpu"; z = np.load(DIR/"plan.npz"); T3 = lambda a: torch.tensor(np.asarray(a), dtype=torch.float32, device=D); HOLD = 3  # commands of 10 ms per correction
def qmul(a, b): w, x, y, z_ = a.unbind(-1); W, X, Y, Z = b.unbind(-1); return torch.stack([w*W-x*X-y*Y-z_*Z, w*X+x*W+y*Z-z_*Y, w*Y-x*Z+y*W+z_*X, w*Z+x*Y-y*X+z_*W], -1)
def qinv(a): return a*a.new_tensor([1, -1, -1, -1])
def qlog(q): q = q*torch.where(q[..., :1] < 0, -1., 1.); v = q[..., 1:]; n = v.norm(dim=-1, keepdim=True); return v*torch.where(n > 1e-6, 2*torch.atan2(n, q[..., :1])/n.clamp_min(1e-6), 2*torch.ones_like(n))
def qrot(q, v): u = q[..., 1:]; t = 2*torch.cross(u, v, dim=-1); return v+q[..., :1]*t+torch.cross(u, t, dim=-1)
class Sim:
    """Many copies of the model in MuJoCo Warp; ``sub`` steps of it make one command of 10 ms."""
    def __init__(self, file, sub, n, it):
        self.m = m = mujoco.MjModel.from_binary_path(str(DIR/file)); m.opt.iterations = it; m.opt.ls_iterations = min(m.opt.ls_iterations, 20); self.mw = mjw.put_model(m); self.mw.opt.warn_overflow = 0; self.d = d = mjw.make_data(m, nworld=n, nconmax=80*BIG, njmax=420*BIG); self.n = n
        with wp.ScopedCapture() as c:
            for _ in range(sub): mjw.step(self.mw, d)
        self.g = c.graph; self.q, self.v, self.u, self.w = (wp.to_torch(a) for a in (d.qpos, d.qvel, d.ctrl, d.qacc_warmstart))
    def step(self, u): self.u[:] = u; torch.cuda.synchronize(); wp.capture_launch(self.g); wp.synchronize()
m = mujoco.MjModel.from_binary_path(str(DIR/"exact.mjb")); free = [j for j in range(m.njnt) if m.jnt_type[j] == 0]; oj = [j for j in free if m.joint(j).name.startswith("object")]; wj = [j for j in free if j not in oj]; OB, WR = ([(int(m.jnt_qposadr[j]), int(m.jnt_dofadr[j])) for j in k] for k in (oj, wj)); BIG = max(len(OB), len(WR))  # first entries in qpos and qvel; room for contacts
fa = [i for i in range(m.nu) if m.actuator(i).name.endswith("_ctrl")]; fq = [int(m.jnt_qposadr[m.actuator_trnid[i, 0]]) for i in fa]; fv = [int(m.jnt_dofadr[m.actuator_trnid[i, 0]]) for i in fa]; wa = [i for i in range(m.nu) if i not in fa]
Q, U = z["Q"].astype(float), z["U"]; N = len(U); V = np.zeros((N+1, m.nv))
for t in range(N+1): a, b = max(t-1, 0), min(t+1, N); mujoco.mj_differentiatePos(m, V[t], (b-a)*.01, Q[a], Q[b])
V[-3:] = V[-4]; Q, U, V = T3(Q), T3(U), T3(V); lo, hi = (T3(np.where(m.actuator_ctrllimited > 0, m.actuator_ctrlrange[:, k], [-1e9, 1e9][k])) for k in (0, 1)); S = torch.zeros(m.nu, device=D); S[fa] = .35; S[[i for k, i in enumerate(wa) if k % 6 < 3]] = .02; S[[i for k, i in enumerate(wa) if k % 6 > 2]] = .15
def errors(q, f):
    """Per object: metres and radians from the recording."""
    f = f.clamp(max=N); return torch.stack([(q[:, a:a+3]-Q[f, a:a+3]).norm(dim=-1) for a, _ in OB], -1), torch.stack([qlog(qmul(q[:, a+3:a+7], qinv(Q[f, a+3:a+7]))).norm(dim=-1) for a, _ in OB], -1)
def observe(s, f, last):
    """What the policy sees, in the frame of each wrist: the objects, the hand, the plan now and up to 0.35 s ahead, and the last correction."""
    q, v = s.q, s.v; c = lambda k: (f+k).clamp(max=N); R = Q[c(0)]; out = []; inv = [qinv(q[:, w+3:w+7]) for w, _ in WR]; both = [(wi, w, a, b) for wi, (w, _) in zip(inv, WR) for a, b in OB]
    for wi, w, a, b in both: out += [qrot(wi, q[:, a:a+3]-q[:, w:w+3])*10, qrot(wi, v[:, b:b+3]), qrot(wi, qrot(q[:, a+3:a+7], v[:, b+3:b+6]))*.1]
    for wi, (w, _) in zip(inv, WR): out += [qrot(wi, q[:, w:w+3]-R[:, w:w+3])*20, qlog(qmul(wi, R[:, w+3:w+7]))*3]
    out += [q[:, fq], (q[:, fq]-R[:, fq])*3, v[:, fv]*.1, (U[c(0).clamp(max=N-1)][:, fa]-q[:, fq])*3, last, (f/N)[:, None]]
    for wi, w, a, b in both: rel = qmul(wi, q[:, a+3:a+7]); out += [qrot(rel, torch.eye(3, device=D)[i].expand(len(q), 3)) for i in (0, 1)]
    for k in (0, 5, 15, 35):
        G = Q[c(k)]
        for wi, w, a, b in both: out += [qrot(wi, G[:, a:a+3]-q[:, a:a+3])*20, qrot(wi, qlog(qmul(G[:, a+3:a+7], qinv(q[:, a+3:a+7]))))*3]
    return torch.cat(out+[Q[c(9)][:, fq]-q[:, fq]], -1).nan_to_num().clamp(-10, 10)
class Env:
    """Attempts start anywhere in the motion, more often where they fail, and last 5 s; one in ten is the whole motion from its start."""
    def __init__(self, sim): self.s = sim; n = sim.n; self.f = torch.zeros(n, dtype=torch.long, device=D); self.end = self.f.clone(); self.last = torch.zeros(n, m.nu, device=D); self.prev = self.last.clone(); self.B = 50; self.fail = torch.ones(self.B, device=D); self.used = torch.ones(self.B, device=D); self.b0 = self.f.clone(); self.reset(torch.ones(n, dtype=torch.bool, device=D)); self.f0 = self.f.clone()
    def reset(self, k, start=None):
        """Start the copies ``k`` again, on the plan with a little noise, or all of them at frame ``start``."""
        i = k.nonzero()[:, 0]; c = len(i)
        if not c: return
        if start is None:
            p = self.fail/self.used; p = .7*p/p.sum()+.3/self.B; b = torch.multinomial(p, c, True); f = (b+torch.rand(c, device=D))*(N-20)/self.B; f = torch.where(torch.rand(c, device=D) < .1, 0., f).long()
        else: f = torch.full((c,), start, device=D)
        q = Q[f].clone(); noise = 0. if start is not None else 1.; q[:, fq] += noise*.02*torch.randn(c, len(fq), device=D)
        for a, _ in OB: q[:, a:a+3] += noise*.001*torch.randn(c, 3, device=D)
        s = self.s; s.q[i], s.v[i], s.w[i] = q, V[f], 0.; self.f[i] = f; self.end[i] = torch.where(f == 0, N, f+500).clamp(max=N) if start is None else N; self.last[i] = self.prev[i] = 0.
    def obs(self): return observe(self.s, self.f, self.last)
    def step(self, a):
        """One correction, held for 30 ms. The reward is mostly for the objects, a little for the fingers and against jerky corrections; more than 5 cm or 30 degrees off ends the attempt."""
        a = a.clamp(-1, 1); s = self.s
        for k in range(HOLD): s.step(torch.clamp(U[(self.f+k).clamp(max=N-1)]+S*a, lo, hi))
        self.f += HOLD; e, g = errors(s.q, self.f); bad = ~torch.isfinite(s.q).all(-1) | ((e > .05) | (g > .5236) | ~torch.isfinite(e+g)).any(-1); R = Q[self.f.clamp(max=N)]; vr = V[self.f.clamp(max=N)]
        r = (torch.exp(-e/.015)+.7*torch.exp(-g/.25)).mean(-1)+sum(.1*torch.exp(-(s.v[:, b:b+3]-vr[:, b:b+3]).square().sum(-1)/.02)+.1*torch.exp(-(s.v[:, b+3:b+6]-vr[:, b+3:b+6]).square().sum(-1)/4) for _, b in OB)/len(OB)+.1*torch.exp(-(s.q[:, fq]-R[:, fq]).square().mean(-1)/.05)+.3-.02*(a-2*self.last+self.prev).square().mean(-1)
        r = torch.where(bad, -3., r.nan_to_num())*.1; self.prev, self.last = self.last, a; b = (self.f*self.B//(N+1)).clamp(max=self.B-1); self.used.mul_(.9995).index_add_(0, b, torch.full_like(r, .01)); self.fail.mul_(.9995).index_add_(0, b, .3*bad.float()); self.fail.clamp_(min=1e-3); self.used.clamp_(min=1e-2); return r, bad, (self.f >= self.end) & ~bad, e.amax(-1), g.amax(-1)
@torch.no_grad()
def judge(env, act):
    """All copies from the first frame in the exact model: how far they get within 5 cm and 30 degrees, and their errors."""
    env.reset(torch.ones(env.s.n, dtype=torch.bool, device=D), 0); alive = torch.ones(env.s.n, dtype=torch.bool, device=D); far = torch.zeros(env.s.n, device=D); E, G = torch.zeros(env.s.n, device=D), torch.zeros(env.s.n, device=D); k = 0
    env.s.q[1:, fq] += .005*torch.randn(env.s.n-1, len(fq), device=D)
    while env.f[0] < N and alive.any(): _, bad, _, e, g = env.step(act(env.obs())); alive &= ~bad; far = torch.where(alive, env.f.float(), far); E += torch.where(alive, e, 0.); G += torch.where(alive, g, 0.); k += 1
    s = (far/HOLD).clamp(min=1); return f"exact model: whole {100*alive.float().mean():.0f} % of {env.s.n}, reached median {far.median()/100:.1f} s, best {far.max()/100:.1f}; first copy {far[0]/100:.1f} s; mean {1000*(E/s).mean():.0f} mm {np.rad2deg(float((G/s).mean())):.0f} deg", float(alive.float().mean()), float(far.mean())
