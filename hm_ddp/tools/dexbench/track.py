"""Search along a recording: IK of the human hands as the first motion, then random changes of it, in the planning model itself."""
import glob, sys, time, numpy as np, mujoco; import bench as B
from hm_ddp import search, MujocoCPU
from scipy.ndimage import gaussian_filter1d
class Track:
    turn, hold, wide, warm = 4., .15, .35, None  # weights of the object's rotation and of the human pose; size of the finger changes
    def __init__(self, path):
        self.b = b = B.Bench(path); self.mean = {s: b.wrot[s].mean() for s in b.sides}; self.m = m = b.build(self.mean); d = self.d = mujoco.MjData(m)
        self.jq = {s: np.array([m.joint(f"{s}_wrist_joint").qposadr[0]]) for s in b.sides}; self.oq = {p: m.joint(f"object_{p}_free").qposadr[0] for p in b.parts}; self.ov = {p: m.joint(f"object_{p}_free").dofadr[0] for p in b.parts}
        self.low, self.high = np.where(m.actuator_ctrllimited[:, None] > 0, m.actuator_ctrlrange, [-np.inf, np.inf]).T
        self.fact = {s: [i for i in range(m.nu) if m.actuator(i).name.startswith(s) and m.actuator(i).name.endswith("_ctrl")] for s in b.sides}; self.wact = {s: [m.actuator(f"{s}_w{i}").id for i in range(6)] for s in b.sides}
        self.ik()
    def ik(self):
        b, m, d = self.b, self.m, self.d; N = b.N; Q = np.zeros((N+1, m.nq)); mujoco.mj_resetData(m, d)
        for s in b.sides:
            a = self.jq[s][0]; d.qpos[a:a+3], d.qpos[a+3:a+7] = b.wpos[s][0], B.quat(b.wrot[s][0])
            c = min((b.obj[p][0][0] for p in b.parts), key=lambda x: np.linalg.norm(x-b.tips[s][0].mean(0))); v = b.wpos[s][0]-c; d.qpos[a:a+3] += .06*v/np.linalg.norm(v)+[0, 0, .02]  # comes in from outside, with an open hand
        err = []
        for t in range(0, N+1, 2):
            for p in b.parts: a = self.oq[p]; d.qpos[a:a+3], d.qpos[a+3:a+7] = b.obj[p][0][t], B.quat(b.obj[p][1][t])
            for it in range(260 if t == 0 else 8):
                mujoco.mj_fwdPosition(m, d); H = 1e-3*np.eye(m.nv); g = np.zeros(m.nv); e = []
                for s in b.sides:
                    w = m.body(f"{s}_wrist_carriage").id; J = np.zeros((6, m.nv)); mujoco.mj_jacBody(m, d, J[:3], J[3:], w)
                    r = np.r_[b.wpos[s][t]-d.xpos[w], (b.wrot[s][t]*B.rot(d.xquat[w]).inv()).as_rotvec()]; W = np.r_[[.2]*3, [.002]*3]; r *= min(1, (.01 if t == 0 else 1)/(np.linalg.norm(r[:3])+1e-9)); H += J.T@(W[:, None]*J); g += J.T@(W*r)
                    for i, f in enumerate(B.FING):
                        k = m.body(f"{s}_{f}_fingertip").id; x = d.xpos[k]+d.xmat[k].reshape(3, 3)@B.TIP[i]; J = np.zeros((3, m.nv)); mujoco.mj_jac(m, d, J, None, x, k); r = b.tips[s][t, i]-x; e.append(np.linalg.norm(r)); r = r*min(1, (.01 if t == 0 else 1)/(e[-1]+1e-9)); H += J.T@J; g += J.T@r
                    q = m.jnt_qposadr[m.actuator_trnid[self.fact[s], 0]]; v = m.jnt_dofadr[m.actuator_trnid[self.fact[s], 0]]; H[v, v] += 2e-5; g[v] += 2e-5*(.2-d.qpos[q])
                # push the hands out of the objects, the table and each other
                push = 30. if t == 0 else 6.
                for c in d.contact if push else ():
                    if c.dist > -.0005: continue
                    J = [np.zeros((3, m.nv)), np.zeros((3, m.nv))]; [mujoco.mj_jac(m, d, j, None, c.pos, m.geom_bodyid[k]) for j, k in zip(J, c.geom)]; n = c.frame[:3]@(J[1]-J[0])
                    for p in b.parts: v = self.ov[p]; n[v:v+6] = 0
                    H += push*np.outer(n, n); g += push*n*min(-c.dist, .004)
                for p in b.parts: v = self.ov[p]; g[v:v+6] = 0
                mujoco.mj_integratePos(m, d.qpos, np.clip(np.linalg.solve(H, g), *((-.06, .06) if t == 0 else (-.3, .3))), 1); 
                for s in b.sides: q = m.jnt_qposadr[m.actuator_trnid[self.fact[s], 0]]; d.qpos[q] = np.clip(d.qpos[q], self.low[self.fact[s]], self.high[self.fact[s]])
            Q[t] = d.qpos; err.append(np.mean(e))
        for t in range(1, N, 2): Q[t] = (Q[t-1]+Q[t+1])/2
        Q[-1] = d.qpos
        for s in b.sides:  # the pushing makes it jump a little from frame to frame
            q = m.jnt_qposadr[m.actuator_trnid[self.fact[s], 0]]; a = self.jq[s][0]; Q[:, q] = gaussian_filter1d(Q[:, q], 5, axis=0, mode="nearest"); Q[:, a:a+3] = gaussian_filter1d(Q[:, a:a+3], 3, axis=0, mode="nearest"); w = Q[:, a+3:a+7]*np.sign((Q[:, a+3:a+7]*Q[0, a+3:a+7]).sum(1, keepdims=True)); w = gaussian_filter1d(w, 3, axis=0, mode="nearest"); Q[:, a+3:a+7] = w/np.linalg.norm(w, axis=1, keepdims=True)
        self.Q = Q; self.ikerr = 1000*np.array(err)
        # targets: finger angles, and the wrist's position and rotation vector about its mean
        U = np.zeros((N+1, m.nu))
        for s in b.sides:
            a = self.jq[s][0]; U[:, self.fact[s]] = Q[:, m.jnt_qposadr[m.actuator_trnid[self.fact[s], 0]]]
            U[:, self.wact[s][:3]] = self.mean[s].inv().apply(Q[:, a:a+3]); U[:, self.wact[s][3:]] = (self.mean[s].inv()*B.rot(Q[:, a+3:a+7])).as_rotvec()
            # the damper holds the wrist back by kd/kp times its speed
            for w, lag in ((self.wact[s][:3], 62.4/300), (self.wact[s][3:], 4.07/20)): U[:, w] = gaussian_filter1d(U[:, w], 3, axis=0, mode="nearest"); U[:, w] += lag*np.gradient(U[:, w], B.DT, axis=0)
        self.U = np.clip(U, self.low, self.high)
    def errors(self, xs, t0=0):
        """Per part: metres and degrees from the recording, for states (..., T, nx) that start at step t0."""
        out = {}
        for p in self.b.parts:
            a = self.oq[p]; T = xs.shape[-2]; t = np.minimum(np.arange(t0, t0+T), self.b.N); q = B.quat(self.b.obj[p][1][t]); out[p] = np.linalg.norm(xs[..., a:a+3]-self.b.obj[p][0][t], axis=-1), 2*np.arccos(np.clip(np.abs((xs[..., a+3:a+7]*q).sum(-1)), 0, 1))
        return out
    def cost(self, xs, us, t0):
        T = us.shape[-2]; t = np.minimum(np.arange(t0+1, t0+1+T), self.b.N); c = 0
        for p, (e, a) in self.errors(xs, t0+1).items(): c = c+3000*np.minimum(e, .1)**2*10/(1)+self.turn*np.minimum(a, 1.5)**2; c = c+2e-3*(xs[..., self.m.nq+self.ov[p]+3:self.m.nq+self.ov[p]+6]**2).sum(-1)
        for s in self.b.sides:
            a = self.jq[s][0]; q = self.m.jnt_qposadr[self.m.actuator_trnid[self.fact[s], 0]]; c = c+self.hold*((xs[..., q]-self.Q[t][:, q])**2).sum(-1)+60*((xs[..., a:a+3]-self.Q[t, a:a+3])**2).sum(-1)+.3*4*(1-(xs[..., a+3:a+7]*self.Q[t, a+3:a+7]).sum(-1)**2)
        c = c+.02*((us-self.U[t-1])**2).sum(-1); c[..., -1] *= 4; return np.nan_to_num(c.mean(-1), nan=np.inf)
    def search(self, seed=0, threads=8, samples=512, H=40, knots=4, every=5, spread=1.0, rounds=1, verbose=True, name="part", start=0, stop=None):
        m, N = self.m, self.b.N; rng = np.random.default_rng(seed); pool = search.Simulator(m, threads); dyn = MujocoCPU(m, nthread=1, substeps=B.SUB); shape = search.shape(H, knots); x = np.r_[self.Q[0], np.zeros(m.nv)]; U = np.r_[self.U[:-1], np.tile(self.U[-1], (H, 1))]
        size = np.zeros(m.nu); 
        for s in self.b.sides: size[self.fact[s]] = self.wide; size[self.wact[s][:3]] = .02; size[self.wact[s][3:]] = .15
        dev, xs, sent = np.zeros((H, m.nu)), [x], []
        if start: z = np.load(self.warm); xs, sent = list(z["xs"][:start+1]), list(z["us"][:start]); x = xs[-1]
        for t in range(start, stop or N, every):
            plan = U[t:t+H]
            for r in range(rounds+1):
                tries = np.clip(plan+dev+shape@search.changes(rng, samples, knots, m.nu, [.1, .4, 1.]if r == 0 else [.05, .15, .3], spread, size), self.low, self.high); tries[1] = np.clip(plan, self.low, self.high); c = self.cost(pool(m, x, tries, B.SUB)[0], tries, t); dev = tries[np.argmin(c)]-plan
            us = tries[np.argmin(c)]
            for u in us[:min(every, N-t)]: x = dyn.step(x[None], u[None])[0]; xs.append(x); sent.append(u)
            dev = np.r_[dev[every:], np.tile(dev[-1], (every, 1))]*.98
            if t % 50 == 0: np.savez_compressed(f"part_{name}.npz", xs=np.array(xs), us=np.array(sent))
            if verbose and t % 50 == 0: print(f"  t {t/100:.1f} s cost {c.min():.3f} "+", ".join(f"{p} {1000*e[-1]:.0f} mm {np.rad2deg(a[-1]):.0f} deg" for p, (e, a) in self.errors(np.array(xs)).items()), flush=True)
        pool.close(); return np.array(xs), np.array(sent)
    def report(self, xs): return "; ".join(f"{p}: mean {1000*e.mean():.0f} mm {np.rad2deg(a.mean()):.0f} deg, worst {1000*e.max():.0f} mm {np.rad2deg(a.max()):.0f} deg" for p, (e, a) in self.errors(xs).items())
if __name__ == "__main__":
    p, name, seed, th = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]); t = time.time(); T = Track(p); m, d = T.m, T.d
    d.qpos[:] = T.Q[0]; mujoco.mj_forward(m, d); print(f"IK {time.time()-t:.0f} s, fingertips {T.ikerr.mean():.0f} mm from the human's; first pose: deepest overlap {1000*max([0]+[-c.dist for c in d.contact]):.1f} mm", flush=True)
    if th:
        t = time.time(); xs, us = T.search(seed, th, name=f"{name}_{seed}"); np.savez_compressed(f"{name}_{seed}.npz", xs=xs, us=us); print(f"seed {seed}: {T.report(xs)}, {time.time()-t:.0f} s", flush=True)
