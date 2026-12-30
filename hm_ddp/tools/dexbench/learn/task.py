"""Task loader, planning model, cheap model and initial IK for learn/."""
import copy, os, sys, numpy as np, mujoco
sys.path.insert(0, os.environ.get("H2R_BENCH", "h2r-bench")+"/packages/h2r-io/src")
import h2r_io
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation as R, Slerp

DT, SUB = 0.01, 3
FING = ["thumb", "index", "middle", "ring", "pinky"]
VERT = [766, 327, 442, 578, 694]
TIP = [[.001396, 0, .000319]] + [[.003567, 0, -.001245]]*4
AX = {"right": np.array([[0, -1, 0], [0, 0, 1], [-1, 0, 0.]]), "left": np.array([[0, -1, 0], [0, 0, -1], [1, 0, 0.]])}

def quat(r): return r.as_quat(scalar_first=True)
def rot(q): return R.from_quat(q, scalar_first=True)

class Bench:
    def __init__(self, path):
        self.task = t = h2r_io.load_task(path); d = t.demo; self.sides = list(t.hand_sides); self.parts = list(d.part_order); time = np.asarray(d.time_s); self.N = round(time[-1]/DT); self.t = np.minimum(np.arange(self.N+1)*DT, time[-1])
        lerp = lambda y: np.stack([np.interp(self.t, time, y.reshape(len(time), -1)[:, i]) for i in range(y[0].size)], 1).reshape(-1, *y.shape[1:])
        slerp = lambda q: Slerp(time, rot(q))(self.t)
        self.obj = {p: (lerp(d.part_pose(p)[0]), slerp(d.part_pose(p)[1])) for p in self.parts}
        sem = t.robot.semantics; self.frames = sem.get("wrist_frame_in_body") or {k: v for k, v in sem.items() if "wrist" in k}
        self.tips = {s: lerp(d.hands[s].vertices_m[:, VERT]) for s in self.sides}
        self.wpos = {s: lerp(d.hands[s].mano_trans) for s in self.sides}
        self.wrot = {s: slerp(np.asarray(d.hands[s].mano_quat)[:, 0])*R.from_matrix(AX[s].T) for s in self.sides}
        self.sem = sem

    def stiffen(self, m, dt):
        """The benchmark applies the wrist force of the start of a step; MuJoCo's own damping is implicit and so weaker by 1+dt*kd/mass. This makes up for it."""
        d = mujoco.MjData(m); mujoco.mj_forward(m, d); M = np.zeros((m.nv, m.nv)); mujoco.mj_fullM(m, d, M) if mujoco.__version__ > "3.9" else mujoco.mj_fullM(m, M, d.qM)
        for s in self.sides:
            g, v = self.sem["pose_servos"][f"{s}_wrist_joint"], m.joint(f"{s}_wrist_joint").dofadr[0]
            for i in range(6):
                kp, kd = (g["kp_translation"], g["kd_translation"]) if i < 3 else (g["kp_rotation"], g["kd_rotation"]); f = 1/(1-dt*kd/(M[v:v+3].diagonal(v) if i < 3 else M[v+3:v+6].diagonal(v+3)).mean()); a = m.actuator(f"{s}_w{i}").id; m.actuator_gainprm[a, 0], m.actuator_biasprm[a, 1], m.actuator_biasprm[a, 2] = kp*f, -kp*f, -kd*f

    def build(self, mean, timestep=DT/SUB, friction=None):
        """mean[s]: rotation about which the wrist's rotation vector is counted, so that it stays small."""
        spec = mujoco.MjSpec.from_file(str(self.task.scene_xml)); spec.option.timestep = timestep
        for s in {"left", "right"}-set(self.sides): spec.delete(spec.body(f"{s}_wrist_carriage"))
        for s in self.sides:
            g = self.sem["pose_servos"][f"{s}_wrist_joint"]; b = spec.body(f"{s}_wrist_carriage"); q = quat(mean[s]) if s in mean else [1, 0, 0, 0]
            b.add_site(name=f"{s}_ws", pos=[0, 0, 0]); spec.worldbody.add_site(name=f"{s}_wr", quat=q)
            for i in range(6):
                kp, kd = (g["kp_translation"], g["kd_translation"]) if i < 3 else (g["kp_rotation"], g["kd_rotation"]); gear = np.zeros(6); gear[i] = 1
                a = spec.add_actuator(name=f"{s}_w{i}", target=f"{s}_ws", refsite=f"{s}_wr", trntype=mujoco.mjtTrn.mjTRN_SITE, gear=gear); a.set_to_position(kp=kp, kv=kd)
        for s in self.sides:
            for i, f in enumerate(FING): spec.body(f"{s}_{f}_fingertip").add_site(name=f"{s}_tip{i}", pos=TIP[i]); spec.add_sensor(name=f"{s}_tip{i}", type=mujoco.mjtSensor.mjSENS_FRAMEPOS, objtype=mujoco.mjtObj.mjOBJ_SITE, objname=f"{s}_tip{i}")
        m = spec.compile()
        self.stiffen(m, timestep)
        if friction: m.geom_friction[:, 0] *= friction
        return m


def cheap(m, sub=1, flat=1, twist=1, bench=None):
    c = copy.copy(m); c.opt.timestep = DT/sub
    if bench: bench.stiffen(c, DT/sub)
    if flat: c.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_MULTICCD)
    if not twist: c.geom_condim[:] = 3
    return c


class Task:
    def __init__(self, path, run_ik=True):
        self.b = b = Bench(path); self.mean = {s: b.wrot[s].mean() for s in b.sides}; self.m = m = b.build(self.mean); self.d = mujoco.MjData(m)
        self.jq = {s: np.array([m.joint(f"{s}_wrist_joint").qposadr[0]]) for s in b.sides}; self.oq = {p: m.joint(f"object_{p}_free").qposadr[0] for p in b.parts}; self.ov = {p: m.joint(f"object_{p}_free").dofadr[0] for p in b.parts}
        self.low, self.high = np.where(m.actuator_ctrllimited[:, None] > 0, m.actuator_ctrlrange, [-np.inf, np.inf]).T
        self.fact = {s: [i for i in range(m.nu) if m.actuator(i).name.startswith(s) and m.actuator(i).name.endswith("_ctrl")] for s in b.sides}; self.wact = {s: [m.actuator(f"{s}_w{i}").id for i in range(6)] for s in b.sides}
        if run_ik:
            self.ik()

    def ik(self):
        b, m, d = self.b, self.m, self.d; N = b.N; Q = np.zeros((N+1, m.nq)); mujoco.mj_resetData(m, d)
        for s in b.sides:
            a = self.jq[s][0]; d.qpos[a:a+3], d.qpos[a+3:a+7] = b.wpos[s][0], quat(b.wrot[s][0])
            c = min((b.obj[p][0][0] for p in b.parts), key=lambda x: np.linalg.norm(x-b.tips[s][0].mean(0))); v = b.wpos[s][0]-c; d.qpos[a:a+3] += .06*v/np.linalg.norm(v)+[0, 0, .02]
        err = []
        for t in range(0, N+1, 2):
            for p in b.parts: a = self.oq[p]; d.qpos[a:a+3], d.qpos[a+3:a+7] = b.obj[p][0][t], quat(b.obj[p][1][t])
            for it in range(260 if t == 0 else 8):
                mujoco.mj_fwdPosition(m, d); H = 1e-3*np.eye(m.nv); g = np.zeros(m.nv); e = []
                for s in b.sides:
                    w = m.body(f"{s}_wrist_carriage").id; J = np.zeros((6, m.nv)); mujoco.mj_jacBody(m, d, J[:3], J[3:], w)
                    r = np.r_[b.wpos[s][t]-d.xpos[w], (b.wrot[s][t]*rot(d.xquat[w]).inv()).as_rotvec()]; W = np.r_[[.2]*3, [.002]*3]; r *= min(1, (.01 if t == 0 else 1)/(np.linalg.norm(r[:3])+1e-9)); H += J.T@(W[:, None]*J); g += J.T@(W*r)
                    for i, f in enumerate(FING):
                        k = m.body(f"{s}_{f}_fingertip").id; x = d.xpos[k]+d.xmat[k].reshape(3, 3)@TIP[i]; J = np.zeros((3, m.nv)); mujoco.mj_jac(m, d, J, None, x, k); r = b.tips[s][t, i]-x; e.append(np.linalg.norm(r)); r = r*min(1, (.01 if t == 0 else 1)/(e[-1]+1e-9)); H += J.T@J; g += J.T@r
                    q = m.jnt_qposadr[m.actuator_trnid[self.fact[s], 0]]; v = m.jnt_dofadr[m.actuator_trnid[self.fact[s], 0]]; H[v, v] += 2e-5; g[v] += 2e-5*(.2-d.qpos[q])
                push = 30. if t == 0 else 6.
                for c in d.contact if push else ():
                    if c.dist > -.0005: continue
                    J = [np.zeros((3, m.nv)), np.zeros((3, m.nv))]; [mujoco.mj_jac(m, d, j, None, c.pos, m.geom_bodyid[k]) for j, k in zip(J, c.geom)]; n = c.frame[:3]@(J[1]-J[0])
                    for p in b.parts: v = self.ov[p]; n[v:v+6] = 0
                    H += push*np.outer(n, n); g += push*n*min(-c.dist, .004)
                for p in b.parts: v = self.ov[p]; g[v:v+6] = 0
                mujoco.mj_integratePos(m, d.qpos, np.clip(np.linalg.solve(H, g), *((-.06, .06) if t == 0 else (-.3, .3))), 1)
                for s in b.sides: q = m.jnt_qposadr[m.actuator_trnid[self.fact[s], 0]]; d.qpos[q] = np.clip(d.qpos[q], self.low[self.fact[s]], self.high[self.fact[s]])
            Q[t] = d.qpos; err.append(np.mean(e))
        for t in range(1, N, 2): Q[t] = (Q[t-1]+Q[t+1])/2
        Q[-1] = d.qpos
        for s in b.sides:
            q = m.jnt_qposadr[m.actuator_trnid[self.fact[s], 0]]; a = self.jq[s][0]; Q[:, q] = gaussian_filter1d(Q[:, q], 5, axis=0, mode="nearest"); Q[:, a:a+3] = gaussian_filter1d(Q[:, a:a+3], 3, axis=0, mode="nearest"); w = Q[:, a+3:a+7]*np.sign((Q[:, a+3:a+7]*Q[0, a+3:a+7]).sum(1, keepdims=True)); w = gaussian_filter1d(w, 3, axis=0, mode="nearest"); Q[:, a+3:a+7] = w/np.linalg.norm(w, axis=1, keepdims=True)
        self.Q = Q; self.ikerr = 1000*np.array(err)
