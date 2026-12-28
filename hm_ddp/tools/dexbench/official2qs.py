"""official2qs.py TASK OFFICIAL_RUN OUT.npz: joint positions of the scene, 30 Hz, for every seed of an official run."""
import sys, glob, numpy as np, mujoco, h2r_io
from h2r_io.arrays import read_arrays
t = h2r_io.load_task(sys.argv[1]); m = mujoco.MjModel.from_xml_path(str(t.scene_xml)); n = t.robot.semantics["joint_names"]; out = []
for f in sorted(glob.glob(sys.argv[2]+"/seed-*/physical.npz"), key=lambda f: int(f.split("seed-")[1].split("/")[0])):
    z = read_arrays(f); q = np.tile(m.qpos0, (len(z["tick"]), 1)); i = 0
    for j in n: a = m.joint(j).qposadr[0]; w = 7 if m.jnt_type[m.joint(j).id] == 0 else 1; q[:, a:a+w] = z["robot_q"][:, i:i+w]; i += w
    assert i == z["robot_q"].shape[1]
    for p in t.demo.part_order: a = m.joint(f"object_{p}_free").qposadr[0]; q[:, a:a+7] = z[f"object_{p}_pose"]
    out.append(q)
T = max(map(len, out)); np.savez_compressed(sys.argv[3], qs=np.stack([np.r_[q, np.full((T-len(q), q.shape[1]), np.nan)] for q in out]).astype(np.float32), dt=1/30, official=True)
q = out[0]; k = np.arange(0, len(q)-1+1e-9, .3); i = np.minimum(k.astype(int), len(q)-2); w = (k-i)[:, None]; np.savez_compressed(sys.argv[3].replace(".npz", "_fine.npz"), xs=(1-w)*q[i]+w*q[i+1])  # 100 Hz, for the video
