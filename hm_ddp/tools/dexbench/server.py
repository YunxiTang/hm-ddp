"""Our own stand-in for `h2r-bench evaluate-server`: same protocol, scene, wrist servo, step and random pushes. Not the official score."""
import argparse, json, os, socket, struct, numpy as np, mujoco, h2r_io
from scipy.spatial.transform import Rotation as R
ap = argparse.ArgumentParser(); ap.add_argument("--task", required=True); ap.add_argument("--socket", required=True); ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1]); ap.add_argument("--save"); ap.add_argument("--friction", type=float, default=1.0); a = ap.parse_args()
rot = lambda q: R.from_quat(q, scalar_first=True); quat = lambda r: r.as_quat(scalar_first=True)
t = h2r_io.load_task(a.task); demo, sem = t.demo, t.robot.semantics; m = mujoco.MjModel.from_xml_path(str(t.scene_xml)); m.geom_friction[:, 0] *= a.friction; parts = list(demo.part_order); time = np.asarray(demo.time_s); dt = m.opt.timestep; end = round(time[-1]/dt); names = sem["joint_names"]; J = [m.joint(n) for n in names]; pose = [m.jnt_type[j.id] == 0 for j in J]; act = [None if p else m.actuator(n+"_ctrl").id for n, p in zip(names, pose)]
servo = sem["pose_servos"]; body = {p: m.body(f"object_{p}").id for p in parts}
def points(b):
    P = []
    for g in np.flatnonzero(m.geom_bodyid == b):
        if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH: k = m.geom_dataid[g]; V = m.mesh_vert[m.mesh_vertadr[k]:m.mesh_vertadr[k]+m.mesh_vertnum[k]]; P.append(m.geom_pos[g]+rot(m.geom_quat[g]).apply(V))
    P = np.concatenate(P); return P[np.random.default_rng(0).choice(len(P), 256)]
PT = {p: points(b) for p, b in body.items()}
class World:
    def __init__(self, seed): self.d, self.rng, self.push, self.rec, self.done, self.reason, self.target = mujoco.MjData(m), np.random.default_rng(seed), {}, [], False, None, None
    def start(self, q):
        d = self.d; mujoco.mj_resetData(m, d)
        for p, v in t.initial_object_state["object_roots"].items(): k = m.joint(f"object_{p}_free").qposadr[0]; d.qpos[k:k+7] = v
        for n, j, p in zip(names, J, pose): d.qpos[j.qposadr[0]:j.qposadr[0]+(7 if p else 1)] = q[n]
        self.target = q; mujoco.mj_forward(m, d); deep = -1000*min([0]+[c.dist for c in d.contact]); self.deep = deep
        if deep > 20: self.done, self.reason = True, "initial_collision"
    def step(self, tick):
        d = self.d; d.xfrc_applied[:] = 0
        if tick % round(1/30/dt) == 0:
            for p, b in body.items(): I = R.from_quat(d.xquat[b], scalar_first=True)*rot(m.body_iquat[b]); w = self.rng.normal(size=3)*.3; self.push[b] = np.r_[self.rng.normal(size=3)*.1*m.body_mass[b], I.apply(m.body_inertia[b]*I.inv().apply(w))]
        for b, f in self.push.items(): d.xfrc_applied[b] = f
        for n, j, p, k in zip(names, J, pose, act):
            if not p: d.ctrl[k] = self.target[n]; continue
            g, q, v = servo[n], d.qpos[j.qposadr[0]:j.qposadr[0]+7], d.qvel[j.dofadr[0]:j.dofadr[0]+6]; T = np.asarray(self.target[n]); r = rot(q[3:]); f = g["kp_translation"]*(T[:3]-q[:3])-g["kd_translation"]*v[:3]; tau = g["kp_rotation"]*(r.inv()*rot(T[3:])).as_rotvec()-g["kd_rotation"]*v[3:]; b = m.jnt_bodyid[j.id]; com = r.apply(m.body_ipos[b]); d.xfrc_applied[b] = np.r_[f, r.apply(tau)+np.cross(-com, f)]
        mujoco.mj_step(m, d)
    def frame(self, i, seed, tick):
        d = self.d; f = {"episode_id": str(i), "seed": seed, "done": self.done, "tick": tick, "reason": self.reason}
        if self.done: return f
        q = np.concatenate([d.qpos[j.qposadr[0]:j.qposadr[0]+(7 if p else 1)] for j, p in zip(J, pose)]); v = np.concatenate([d.qvel[j.dofadr[0]:j.dofadr[0]+(6 if p else 1)] for j, p in zip(J, pose)]); B = {}
        for p in parts: j = m.joint(f"object_{p}_free"); x, w = d.qpos[j.qposadr[0]:j.qposadr[0]+7], d.qvel[j.dofadr[0]:j.dofadr[0]+6]; B[f"object_{p}"] = [*x, *w[:3], *rot(x[3:]).apply(w[3:])]
        return {**f, "robot_q": q.tolist(), "robot_dq": v.tolist(), "bodies": {k: list(map(float, v)) for k, v in B.items()}}
C = h2r_io.load_task  # noqa
AX = {"right": np.array([[0, -1, 0], [0, 0, 1], [-1, 0, 0.]]), "left": np.array([[0, -1, 0], [0, 0, -1], [1, 0, 0.]])}; F = ["thumb", "index", "middle", "ring", "pinky"]; VT = [766, 327, 442, 578, 694]; TP = [[.001396, 0, .000319]]+[[.003567, 0, -.001245]]*4
def score(w):
    """The benchmark's success measures on its 30 Hz frames, with our own surface points."""
    X = np.array(w.rec)[::round(1/30/dt)]; n = min(len(X), len(time)); d = mujoco.MjData(m); e = {p: [] for p in parts}; h = {s: [] for s in t.hand_sides}
    for k in range(n):
        d.qpos[:] = X[k]; mujoco.mj_kinematics(m, d)
        for p in parts: x, q = demo.part_pose(p); r0, r = rot(q[k]), rot(d.xquat[body[p]]); e[p].append((np.linalg.norm(r.apply(PT[p])+d.xpos[body[p]]-r0.apply(PT[p])-x[k], axis=1).mean(), np.rad2deg((r0.inv()*r).magnitude())))
        for s in t.hand_sides:
            H = demo.hands[s]; b = m.body(f"{s}_wrist_carriage").id; tips = [np.linalg.norm(d.xpos[c]+d.xmat[c].reshape(3, 3)@TP[i]-H.vertices_m[k, VT[i]]) for i, c in enumerate(m.body(f"{s}_{f}_fingertip").id for f in F)]; h[s].append((np.mean(tips), np.linalg.norm(d.xpos[b]-H.mano_trans[k]), np.rad2deg((rot(d.xquat[b]).inv()*rot(np.asarray(H.mano_quat)[k, 0])*R.from_matrix(AX[s].T)).magnitude())))
    e, h, full = {p: np.array(v) for p, v in e.items()}, {s: np.array(v) for s, v in h.items()}, w.reason == "target_end"
    om, oM = all((v.mean(0) < (.025, 15)).all() for v in e.values()) and full, all((v.max(0) < (.05, 30)).all() for v in e.values()) and full
    out = {"SR-Obj-Max": oM, "SR-Obj-Mean": om, "SR-Max": oM and all((v.max(0) < (.10, .20, 90)).all() for v in h.values()), "SR-Mean": om and all((v.mean(0) < (.05, .10, 45)).all() for v in h.values())}; add = np.mean([v[:, 0] for v in e.values()], 0); out["AUC10"] = round(100*np.maximum(1-add/.1, 0).sum()/len(time), 1)
    FI = [m.joint(n).qposadr[0] for n, p_ in zip(names, pose) if not p_ and n.split('_')[0] in t.hand_sides]; out['jerky'] = round(float(np.sqrt((np.diff(X[:n][:, FI], 2, axis=0)**2).mean())*900), 1)
    return out, "; ".join(f"{p} mean {1000*v[:, 0].mean():.0f} mm {v[:, 1].mean():.0f} deg, worst {1000*v[:, 0].max():.0f} mm {v[:, 1].max():.0f} deg" for p, v in e.items())+" | "+"; ".join(f"{s} hand: tips {1000*v[:, 0].mean():.0f} mm, wrist {1000*v[:, 1].mean():.0f} mm {v[:, 2].mean():.0f} deg" for s, v in h.items())
if os.path.exists(a.socket): os.remove(a.socket)
S = socket.socket(socket.AF_UNIX); S.bind(a.socket); S.listen(1); c, _ = S.accept(); send = lambda q: c.sendall(struct.pack(">I", len(p := json.dumps(q).encode()))+p)
def receive():
    def rd(n):
        b = b""
        while len(b) < n:
            x = c.recv(n-len(b))
            if not x: raise ConnectionError("closed")
            b += x
        return b
    return json.loads(rd(struct.unpack(">I", rd(4))[0]))
W = [World(s) for s in a.seeds]; send({"type": "hello", "protocol": "h2r-evaluation-v2", "task_id": t.task_id, "demo_id": getattr(t, "demo_id", "demo"), "robot_id": getattr(t, "robot_id", "robot"), "dt_s": dt, "end_tick": end, "joint_names": names, "joint_controls": ["pose" if p else "position" for p in pose], "object": {}, "observation": {"bodies": [f"object_{p}" for p in parts]}, "episodes": [{"episode_id": str(i), "seed": s, "controller_seed": s} for i, s in enumerate(a.seeds)]})
start = receive(); n = round(start["requirements"]["control_dt_s"]/dt); [w.start(start["initial_robot"][str(i)]) for i, w in enumerate(W)]; [w.rec.append(w.d.qpos.copy()) for w in W]; tick = 0
while True:
    fs = [w.frame(i, s, tick) for i, (w, s) in enumerate(zip(W, a.seeds))]; send({"type": "frames", "done": all(w.done for w in W), "episodes": fs})
    if all(w.done for w in W): break
    cmd = receive()["commands"]
    for i, w in enumerate(W):
        if w.done: continue
        assert cmd[str(i)]["tick"] == tick and set(cmd[str(i)]["joint_targets"]) == set(names); w.target = cmd[str(i)]["joint_targets"]
        for k in range(tick, min(tick+n, end)): w.step(k); w.rec.append(w.d.qpos.copy())
        if tick+n >= end: w.done, w.reason = True, "target_end"
    tick = min(tick+n, end)
for w, s in zip(W, a.seeds): o, txt = score(w); print(f"push seed {s}: {w.reason}, first pose {w.deep:.0f} mm deep; {o}; {txt}", flush=True)
if a.save: np.savez_compressed(a.save, **{f"q{s}": np.array(w.rec) for w, s in zip(W, a.seeds)})
