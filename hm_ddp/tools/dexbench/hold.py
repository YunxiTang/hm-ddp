"""hold.py TASK_DIR END N FILES...: plays motions blindly under N random steady pushes (as the benchmark's), and tells how many keep every object within limits up to END seconds."""
import sys, mujoco, numpy as np, track, bench as B
from concurrent.futures import ThreadPoolExecutor
T = track.Track(sys.argv[1]); m = T.m; end = float(sys.argv[2]); N = int(sys.argv[3]); body = {p: m.body(f"object_{p}").id for p in T.b.parts}
def one(a):
    xs, us, s = a; d = mujoco.MjData(m); r = np.random.default_rng(1000+s); d.qpos[:] = xs[0][:m.nq]; mujoco.mj_forward(m, d); W = []; n = min(len(us), int(end*100))
    for b in body.values(): I = B.rot(d.xquat[b])*B.rot(m.body_iquat[b]); w = r.normal(size=3)*.3; d.xfrc_applied[b] = np.r_[r.normal(size=3)*.1*m.body_mass[b], I.apply(m.body_inertia[b]*I.inv().apply(w))]
    for t in range(n): d.ctrl[:] = us[t]; mujoco.mj_step(m, d, B.SUB); W.append(np.r_[d.qpos, d.qvel])
    e = T.errors(np.array(W)[None], 1); bad = np.any([(x[0] > .05) | (np.rad2deg(y[0]) > 30) for x, y in e.values()], 0); return (np.flatnonzero(bad)[0]/100 if bad.any() else 99), max(np.rad2deg(y[0]).max() for x, y in e.values())
with ThreadPoolExecutor(8) as E:
    for f in sys.argv[4:]:
        z = np.load(f+".npz"); R = np.array(list(E.map(one, [(z["xs"], z["us"], s) for s in range(N)]))); g = R[:, 0] > 90; print(f"{f}: {g.sum()} of {N} hold to {end} s; first losses at {np.sort(R[~g, 0])[:5]}", flush=True)
