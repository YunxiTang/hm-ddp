"""Plays a solution in the benchmark: every 50 ms a search over small corrections, or --open for the targets alone."""
import argparse, json, socket, struct, time, numpy as np, mujoco, track, bench as B
from hm_ddp import search
import quick
from hm_ddp.statespace import StateSpace
import h2r_io.client as C
ap = argparse.ArgumentParser(); ap.add_argument("--socket", required=True); ap.add_argument("--method", default="hm-ilqr"); ap.add_argument("--task", required=True); ap.add_argument("--solution", required=True); ap.add_argument("--open", action="store_true"); ap.add_argument("--threads", type=int, default=16); a = ap.parse_args()
T = track.Track(a.task); m = T.m; z = np.load(a.solution); X, U = z["xs"], z["us"]; N = len(U); H, K, EV = 40, 4, 5; pool = quick.Sim(m, min(a.threads, 20)); fast = quick.cheap(m, bench=T.b); FIRST, KEEP = 16, .35; FV = m.nq+np.concatenate([m.jnt_dofadr[m.actuator_trnid[T.fact[q], 0]] for q in T.b.sides]); space = StateSpace(m); shape = search.shape(H, K)
size = np.zeros(m.nu); w = np.r_[np.full(m.nv, .3), np.full(m.nv, 1e-3)]
for s in T.b.sides: size[T.fact[s]] = .3; size[T.wact[s][:3]] = .015; size[T.wact[s][3:]] = .1; v = m.joint(f"{s}_wrist_joint").dofadr[0]; w[v:v+3] = 100
for p in T.b.parts: v = T.ov[p]; w[v:v+3], w[v+3:v+6], w[m.nv+v:m.nv+v+6] = 1e4, 40, .02
XR = np.r_[X[1:], np.tile(np.r_[X[-1][:m.nq], np.zeros(m.nv)], (H+EV, 1))]; UR = np.r_[U, np.tile(U[-1], (H+EV, 1))]
def state(f, hello):
    x = np.zeros(m.nq+m.nv); i = j = 0; q, dq = np.asarray(f["robot_q"]), np.asarray(f["robot_dq"])
    for n, k in zip(hello["joint_names"], hello["joint_controls"]):
        if n.split("_")[0] not in T.b.sides: i += 7 if k == "pose" else 1; j += 6 if k == "pose" else 1; continue
        J = m.joint(n); a_, b_ = J.qposadr[0], J.dofadr[0]; nq, nv = (7, 6) if k == "pose" else (1, 1); x[a_:a_+nq] = q[i:i+nq]; x[m.nq+b_:m.nq+b_+nv] = dq[j:j+nv]; i += nq; j += nv
    for p, name in bodies.items(): y = np.asarray(f["bodies"][name]); a_, b_ = T.oq[p], T.ov[p]; x[a_:a_+7] = y[:7]; x[m.nq+b_:m.nq+b_+3] = y[7:10]; x[m.nq+b_+3:m.nq+b_+6] = B.rot(y[3:7]).inv().apply(y[10:13])
    return x
def turn(s, u, x):
    """The target rotation at which the benchmark's wrist torque equals that of the planning model in state x."""
    q = T.jq[s][0]; r = B.rot(x[q+3:q+7]); return r*B.R.from_rotvec((r.inv()*T.mean[s]).apply(u-(T.mean[s].inv()*r).as_rotvec()))
def aside():
    """Targets of a hand that the task does not use: still, 0.7 m to the side and above."""
    c = T.b.wpos[T.b.sides[0]][0]; return {n: [float(c[0]), float(c[1]+(.7 if n.startswith("left") else -.7)), float(c[2]+.3), 1., 0., 0., 0.] if k == "pose" else float(np.clip(0, *r)) for n, k, r in zip(hello["joint_names"], hello["joint_controls"], hello.get("ctrl_range") or [(-9, 9)]*99) if n.split("_")[0] not in T.b.sides}
def targets(u, x):
    out = {m.actuator(i).name[:-5]: float(u[i]) for s in ("left", "right") if s in T.b.sides for i in T.fact[s]}
    for s in T.b.sides: k = T.wact[s]; out[f"{s}_wrist_joint"] = [*map(float, T.mean[s].apply(u[k[:3]])), *map(float, B.quat(turn(s, u[k[3:]], x)))]
    return {**aside(), **out}
def initial(): 
    x = X[0]; out = {m.actuator(i).name[:-5]: float(x[m.jnt_qposadr[m.actuator_trnid[i, 0]]]) for s in T.b.sides for i in T.fact[s]}
    for s in T.b.sides: q = T.jq[s][0]; out[f"{s}_wrist_joint"] = [*map(float, x[q:q+3]), *map(float, x[q+3:q+7]/np.linalg.norm(x[q+3:q+7]))]
    return {**aside(), **out}
class Episode:
    def __init__(self, seed): self.rng, self.dev, self.plan, self.log = np.random.default_rng(seed), np.zeros((H, m.nu)), None, []
    def cost(self, xs, us, ref, base, t):
        n, L = us.shape[:2]; calm = 1e-5*((np.diff(xs[..., FV], axis=-2)/B.DT)**2).sum(-1).mean(-1); e = space.diff(xs.reshape(-1, xs.shape[-1]), np.tile(ref, (n, 1))); c = (w*e**2).sum(-1).reshape(n, L)+.005*(((us-base)/np.maximum(size, 1e-9))**2).sum(-1); c[:, -1] *= 5; c = c+sum(3000*np.maximum(0, g-.33)**2+1e6*np.maximum(0, d-.02)**2 for d, g in T.errors(xs, t+1).values()); return np.nan_to_num(c.mean(-1)+calm, nan=np.inf)
    def next(self, t, f):
        if a.open: return UR[t]
        if t % EV == 0:
            x = state(f, hello); ref, base = XR[t:t+H], UR[t:t+H]; L = np.arange(H); dev, best = self.dev, None
            for r, (n, sc) in enumerate(((1024, 1.), (512, .4), (512, .2))):  # wide first, then closer around the best so far
                z = shape@search.changes(self.rng, n, K, m.nu, [.02, .1, .3], size*sc); z = z-z[:, :1]*np.maximum(0, 1-(L+1)/3)[None, :, None]; tries = np.clip(base+dev+z, T.low, T.high)
                if r == 0: tries[0] = np.clip(base+dev, T.low, T.high); tries[1] = np.clip(base+dev*np.maximum(0, 1-L/5)[:, None], T.low, T.high)
                xs = pool.run(fast, x, tries[:, :FIRST], 1); k = np.argsort(self.cost(xs, tries[:, :FIRST], ref[:FIRST], base[:FIRST], t))[:int(KEEP*n)]; tries, xs = tries[k], xs[k]; xs = np.concatenate([xs, pool.run(fast, xs[:, -1], tries[:, FIRST:], 1)], 1); c = np.nan_to_num(self.cost(xs, tries, ref, base, t), nan=np.inf); i = np.argsort(c)[:12]
                if best is not None: C, V = np.r_[best[0], c[i]], np.concatenate([best[1], tries[i]])
                else: C, V = c[i], tries[i]
                best = C, V; dev = V[np.argmin(C)]-base
            # the best ones again with the objects nudged: the one that does best on average is used
            C, V = best; E_ = 6; y = np.repeat(x[None], E_, 0)
            for p in T.b.parts: v = m.nq+T.ov[p]; y[:, v:v+3] += self.rng.normal(size=(E_, 3))*.03; y[:, v+3:v+6] += self.rng.normal(size=(E_, 3))*.4
            W = np.repeat(V, E_, 0); w_ = np.minimum(np.nan_to_num(self.cost(pool.run(fast, np.tile(y, (len(V), 1)), W, 1), W, ref, base, t), nan=1e3), 1e3).reshape(-1, E_).mean(1)
            self.plan = V[np.argmin(.5*C+.5*w_)]; self.dev = np.r_[self.plan[EV:]-base[EV:], np.zeros((EV, m.nu))]
        return self.plan[t % EV]
with socket.socket(socket.AF_UNIX) as S:
    S.connect(a.socket); send = lambda q: S.sendall(struct.pack(">I", len(p := json.dumps(q, allow_nan=False).encode()))+p)
    def receive():
        def rd(n):
            d = b""
            while len(d) < n:
                c = S.recv(n-len(d))
                if not c: raise ConnectionError("closed")
                d += c
            return d
        q = json.loads(rd(struct.unpack(">I", rd(4))[0])); assert q["type"] != "error", q; return q
    hello = receive(); print({k: v for k, v in hello.items() if k in ("dt_s", "end_tick", "joint_names", "joint_controls", "object", "observation")}, flush=True); names = hello["observation"]["bodies"]; bodies = {p: next(n for n in names if n in (p, f"object_{p}")) for p in T.b.parts}
    send({"type": "start", "task_id": hello["task_id"], "binding": {"demo_id": hello["demo_id"], "robot_id": hello["robot_id"], "method": a.method, "controller": {"name": "hm-ilqr"}}, "requirements": {"bodies": list(bodies.values()), "contacts": False, "control_dt_s": B.DT}, "initial_robot": {e["episode_id"]: initial() for e in hello["episodes"]}})
    E = {e["episode_id"]: Episode(e["controller_seed"] % 2**32) for e in hello["episodes"]}; step = round(B.DT/hello["dt_s"]); F = receive(); names0 = set(hello["joint_names"]); 
    while not F["done"]:
        cmd = {}
        for f in F["episodes"]:
            if not f["done"]: out = targets(E[f["episode_id"]].next(f["tick"]//step, f), state(f, hello)); cmd[f["episode_id"]] = {"tick": f["tick"], "joint_targets": out}
        t = max(f["tick"] for f in F["episodes"])
        if not a.open and t % 300 == 0: print(f"{t*hello['dt_s']:.0f} s of {hello['end_tick']*hello['dt_s']:.0f}", time.strftime("%H:%M:%S"), flush=True)
        send({"type": "step", "commands": cmd}); F = receive()
    for f in F["episodes"]: print(f["episode_id"], f["seed"], f.get("reason"), "at tick", f["tick"], f.get("detail"), flush=True)
