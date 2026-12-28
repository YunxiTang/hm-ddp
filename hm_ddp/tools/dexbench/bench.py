"""A task of DexRetargetBench as a planning model for HM-iLQR: wrists on spring-dampers, references at 100 Hz."""
import glob, os, sys, numpy as np, mujoco
sys.path.insert(0, os.environ.get("H2R_BENCH", "h2r-bench")+"/packages/h2r-io/src")
import h2r_io
from scipy.spatial.transform import Rotation as R, Slerp
DT, SUB = 0.01, 3
FING = ["thumb", "index", "middle", "ring", "pinky"]; VERT = [766, 327, 442, 578, 694]; TIP = [[.001396, 0, .000319]] + [[.003567, 0, -.001245]]*4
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
        self.wrot = {s: slerp(np.asarray(d.hands[s].mano_quat)[:, 0])*R.from_matrix(AX[s].T) for s in self.sides}  # of the wrist measurement frame
        self.sem = sem
    def wristframe(self, s):
        """Pose of the measurement frame in the body of the free joint."""
        w = self.sem.get("wrist_frame_in_body"); w = w[s] if isinstance(w, dict) and s in w else w
        return w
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
        for s in {"left", "right"}-set(self.sides): spec.delete(spec.body(f"{s}_wrist_carriage"))  # a hand that the task does not use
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
