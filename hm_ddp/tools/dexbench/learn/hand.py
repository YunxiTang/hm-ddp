"""hand.py TASK DIR: the robot hand's motion for the whole recording, by geometry alone: fingertips at the human's, palm and lower finger parts on the object where the human's are, nothing inside the objects. First frame by frame, then sweeps over all frames in which each is also tied to its neighbours, then one filter. Also saves the exact and the cheaper model."""
import pathlib, sys, time, numpy as np, mujoco
from scipy.ndimage import gaussian_filter1d as gf
sys.path.insert(0, str(pathlib.Path(__file__).parents[1])); import beam, quick, bench as B
PASSES, SMOOTH = 12, 3.  # sweeps over all frames; width of the filter in frames of 10 ms
T = beam.T2(sys.argv[1]); out_dir = pathlib.Path(sys.argv[2]); out_dir.mkdir(parents=True, exist_ok=True); mujoco.mj_saveModel(T.m, str(out_dir/"exact.mjb"), None); mujoco.mj_saveModel(quick.cheap(T.m, bench=T.b), str(out_dir/"cheap.mjb"), None)
t0 = time.time(); m, b, N = T.m, T.b, T.b.N; d = mujoco.MjData(m); nv = m.nv; objs = {p: m.body(f"object_{p}").id for p in b.parts}; HOVER = .013
ov = np.concatenate([np.arange(T.ov[p], T.ov[p]+6) for p in b.parts]); og = {p: [g for g in range(m.ngeom) if m.geom_bodyid[g] == o and m.geom_contype[g]] for p, o in objs.items()}; col = [g for g in range(m.ngeom) if (m.geom_contype[g] or m.geom_conaffinity[g]) and m.geom_bodyid[g] not in (0, *objs.values())]
tipb = {(s, i): m.body(f"{s}_{f}_fingertip").id for s in b.sides for i, f in enumerate(B.FING)}; dp = {(s, i): [g for g in col if f"{s}_{f}_DP" == m.body(m.geom_bodyid[g]).name] for s in b.sides for i, f in enumerate(B.FING)}
rng = np.array([m.jnt_range[j] if m.jnt_limited[j] else (-9, 9) for j in range(m.njnt)]); hinge = [j for j in range(m.njnt) if m.jnt_type[j] == 3]; F = np.arange(0, N+1, 2)
def gap(g, os, far):
    best = (far, None, None)
    for o in os:
        ft = np.zeros(6); e = mujoco.mj_geomDistance(m, d, g, o, best[0], ft); w = ft[3:]-ft[:3]; l = np.linalg.norm(w)
        if e < best[0] and l > 1e-7: best = (e, ft[:3].copy(), w/l*(1 if e >= 0 else -1))
    return best
def solve(t, q, near, its, tie):
    allo = sum(og.values(), [])
    for _ in range(its):
        d.qpos[:] = q; mujoco.mj_fwdPosition(m, d); H, g = 1e-4*np.eye(nv), np.zeros(nv); pj = {}
        def add(J, r, w):
            nonlocal H, g; J = J.copy(); J[..., ov] = 0; J = np.atleast_2d(J); H += w*J.T@J; g += w*J.T@np.atleast_1d(r)
        for s in b.sides:
            w = m.body(f"{s}_wrist_carriage").id; J = np.zeros((6, nv)); mujoco.mj_jacBody(m, d, J[:3], J[3:], w); add(J[:3], b.wpos[s][t]-d.xpos[w], .1); add(J[3:], (b.wrot[s][t]*B.rot(d.xquat[w]).inv()).as_rotvec(), .001)
            for i in range(5):
                k = tipb[s, i]; x = d.xpos[k]+d.xmat[k].reshape(3, 3)@B.TIP[i]; J = np.zeros((3, nv)); mujoco.mj_jac(m, d, J, None, x, k); add(J, b.tips[s][t, i]-x, 1.)
                if near[t][s, i]:
                    e, y, n = min((gap(h, allo, .03) for h in dp[s, i]), key=lambda a: a[0], default=(1, None, None))
                    if y is not None and e > 0: J = np.zeros((3, nv)); mujoco.mj_jac(m, d, J, None, y, m.geom_bodyid[dp[s, i][0]]); add(n@J, e, 3.)
        for part, c in low[t]:
            e, y, n = min((gap(h, allo, .04) for h in pg[part]), key=lambda a: a[0], default=(1, None, None))
            if y is None or e <= 0: continue
            k = m.geom_bodyid[pg[part][0]]; J = np.zeros((3, nv)); mujoco.mj_jac(m, d, J, None, y, k); add(n@J, e, 1.); u = c-y; u = u-n*(n@u); add((np.eye(3)-np.outer(n, n))@J, u, .03)
        for h in col:  # nothing inside the objects
            e, y, n = gap(h, allo, .0)
            if y is not None and e < 0: J = np.zeros((3, nv)); mujoco.mj_jac(m, d, J, None, y, m.geom_bodyid[h]); add(n@J, e, 100.)
        for c in d.contact:  # nor in the table or the hand itself
            if c.dist > 0 or m.geom_bodyid[c.geom[0]] in objs.values() or m.geom_bodyid[c.geom[1]] in objs.values(): continue
            J = [np.zeros((3, nv)), np.zeros((3, nv))]; [mujoco.mj_jac(m, d, j, None, c.pos, m.geom_bodyid[k]) for j, k in zip(J, c.geom)]; add(c.frame[:3]@(J[1]-J[0]), -c.dist, 30.)
        for z, w in tie: r = np.zeros(nv); mujoco.mj_differentiatePos(m, r, 1., q, z); D = w*reg; D[ov] = 0; H += np.diag(D); g += D*r
        # joint limits inside the step: joints that would leave their range go to its edge, and the others are solved again
        qa, va = np.array([m.jnt_qposadr[j] for j in hinge]), np.array([m.jnt_dofadr[j] for j in hinge]); lo, hi = rng[hinge, 0]-q[qa], rng[hinge, 1]-q[qa]; fixed = {}
        for _ in range(6):
            fr = np.array([v for v in range(nv) if v not in fixed and v not in ov]); r = np.zeros(nv)
            for v, x in fixed.items(): r[v] = x
            r[fr] = np.linalg.solve(H[np.ix_(fr, fr)], g[fr]-H[np.ix_(fr, list(fixed))]@np.array(list(fixed.values())) if fixed else g[fr]); new = {int(v): (l if r[v] < l else h) for v, l, h in zip(va, lo, hi) if v not in fixed and not l-1e-9 <= r[v] <= h+1e-9}
            if not new: break
            fixed.update(new)
        k = min(1., .15/max(np.abs(r).max(), 1e-9)); mujoco.mj_integratePos(m, q, r*k, 1)
        for j in hinge: q[m.jnt_qposadr[j]] = np.clip(q[m.jnt_qposadr[j]], *rng[j])
    return q
reg = np.full(nv, 1e-3);
for j in range(m.njnt):
    if m.jnt_type[j] == 0: k = m.jnt_dofadr[j]; reg[k:k+3] = 1.; reg[k+3:k+6] = 3e-3
near = {}
for t in F:  # which human fingertips are close to an object
    d.qpos[:] = T.Q[t]; mujoco.mj_kinematics(m, d); near[t] = {}
    for s in b.sides:
        for i in range(5):
            h = b.tips[s][t, i]; near[t][s, i] = min(np.linalg.norm(np.maximum(np.abs(d.geom_xmat[g].reshape(3, 3).T@(h-d.geom_xpos[g])-m.geom_aabb[g, :3])-m.geom_aabb[g, 3:], 0)) for g in sum(og.values(), [])) < HOVER
# contacts of the lower finger parts and the palm: the human part within PALM of the object, and where on the object
PALM = .009; PART = {"hand_C_MC": (0, 13), "thumb_MC": (13, 14), "thumb_PP": (14, 15), "index_MCP_VL": (1,), "index_PP": (1, 2), "index_MP": (2, 3), "middle_MCP_VL": (4,), "middle_PP": (4, 5), "middle_MP": (5, 6), "ring_MCP_VL": (10,), "ring_PP": (10, 11), "ring_MP": (11, 12), "pinky_MC": (7, 0), "pinky_MCP_VL": (7,), "pinky_PP": (7, 8), "pinky_MP": (8, 9)}
pg = {(s, n): [g for g in col if m.body(m.geom_bodyid[g]).name == f"{s}_{n}"] for s in b.sides for n in PART}; low = {t: [] for t in F}; tm = np.asarray(b.task.demo.time_s)
for s in b.sides:
    h = b.task.demo.hands[s]; seg = np.argmin(np.linalg.norm(h.vertices_m[0][:, None]-h.joints_m[0][None], axis=-1), 1)
    for t in F:
        i = min(np.searchsorted(tm, b.t[t]), len(tm)-1); d.qpos[:] = T.Q[t]; mujoco.mj_kinematics(m, d); Vh = h.vertices_m[i]
        for o in sum(og.values(), []):
            R0, x0 = d.geom_xmat[o].reshape(3, 3), d.geom_xpos[o]; P = (Vh-x0)@R0-m.geom_aabb[o, :3]; C = np.clip(P, -m.geom_aabb[o, 3:], m.geom_aabb[o, 3:]); D = np.linalg.norm(P-C, axis=1)
            for n, js in PART.items():
                k = np.flatnonzero(np.isin(seg, js)); j = k[D[k].argmin()]
                if D[j] < PALM: low[t].append(((s, n), x0+R0@(C[j]+m.geom_aabb[o, :3])))
print("frames in which the human has a lower part or the palm at the object: %.0f %%, parts mean %.1f" % (100*np.mean([len(v) > 0 for v in low.values()]), np.mean([len(v) for v in low.values()])))
def place(q, t):
    for p in b.parts: a = T.oq[p]; q[a:a+7] = T.Q[t, a:a+7]
    return q
Q = {}; q = T.Q[0].copy()
for t in F: q = place(q.copy(), t); Q[t] = solve(t, q, near, 25 if t == 0 else 6, [(place(q.copy(), t), .3)])
for sweep in range(PASSES):
    for t in (F[1:-1] if sweep % 2 == 0 else F[-2:0:-1]): Q[t] = solve(t, Q[t].copy(), near, 2, [(place(Q[t-2].copy(), t), 1.), (place(Q[t+2].copy(), t), 1.)])
out = T.Q.copy()
for t in F: out[t] = Q[t]
if N > F[-1]: out[N] = place(Q[F[-1]].copy(), N)  # the last frame too, or the hand jumps back there
for t in range(1, N, 2):
    if t+1 > F[-1]: continue
    v = np.zeros(nv); mujoco.mj_differentiatePos(m, v, 1., out[t-1], out[t+1]); q = out[t-1].copy(); mujoco.mj_integratePos(m, q, v, .5); out[t] = place(q, t)
# one filter over the whole hand, fingers and wrists; the objects' path stays as recorded
c = [m.jnt_qposadr[j] for j in hinge]
for j in range(m.njnt):
    a = m.jnt_qposadr[j]
    if m.jnt_type[j] != 0 or a in T.oq.values(): continue
    c += [a, a+1, a+2]; h = out[:, a+3:a+7].copy()
    for i in range(1, len(h)): h[i] *= 1 if h[i]@h[i-1] >= 0 else -1
    h = gf(h, SMOOTH, axis=0, mode="nearest"); out[:, a+3:a+7] = h/np.linalg.norm(h, axis=1, keepdims=True)
out[:, c] = gf(out[:, c], SMOOTH, axis=0, mode="nearest"); sec = time.time()-t0; np.savez_compressed(out_dir/"hand.npz", Q=out)
def rep(Q, tag):
    P, E, C, A = [], [], [], []
    for t in range(0, N, 10):
        d.qpos[:] = Q[t]; mujoco.mj_kinematics(m, d); e = [min(mujoco.mj_geomDistance(m, d, h, o, .05, None) for o in sum(og.values(), [])) for h in col]; P.append(max(0, -min(e))*1000); C.append(len({m.body(m.geom_bodyid[h]).name.split("_")[1] for h, x in zip(col, e) if x < .002})); E.append(np.mean([np.linalg.norm(d.xpos[k]+d.xmat[k].reshape(3, 3)@B.TIP[i]-b.tips[s][t, i]) for (s, i), k in tipb.items()])*1000)
    v = np.diff(Q[:, [m.jnt_qposadr[j] for j in hinge]], axis=0)/B.DT; P, C = np.array(P), np.array(C); print(f"{tag}: deepest overlap mean {P.mean():.1f} mm, max {P.max():.1f}; tips {np.mean(E):.1f} mm from the human's; fingers touching mean {C.mean():.1f}, fewer than 2 in {100*np.mean(C < 2):.0f} % of time (last 9 s: {100*np.mean(C[110:] < 2):.0f} %); joint jerkiness {np.abs(np.diff(v, axis=0)/B.DT).mean():.0f} rad/s2", flush=True)
rep(T.Q, "first guess"); rep(out, "hand motion"); print(f"took {sec:.0f} s")
