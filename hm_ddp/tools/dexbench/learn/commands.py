"""commands.py TASK DIR THREADS: motor commands for DIR/hand.npz. The finger forces that carry the objects come from their recorded motion, and HM-iLQR finds the commands with which the hand follows its own."""
import copy, pathlib, sys, time, numpy as np, mujoco
from scipy.ndimage import gaussian_filter1d as gf
from scipy.optimize import nnls
sys.path.insert(0, str(pathlib.Path(__file__).parents[1])); import beam, bench as B
from hm_ddp import HMDDP, MujocoCPU, Options, Problem
NEAR, MU, R = .008, .6, 20.  # a finger this near an object may push it [m]; friction used; weight on changes of the commands
D = pathlib.Path(sys.argv[2]); T = beam.T2(sys.argv[1]); T.Q = np.load(D/"hand.npz")["Q"]; t0 = time.time(); m, N = T.m, T.b.N; free = copy.copy(m); free.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_CONTACT); d = mujoco.MjData(free); nv, nu = m.nv, m.nu; Q = T.Q; ov = np.concatenate([np.arange(T.ov[p], T.ov[p]+6) for p in T.b.parts]); hv = np.setdiff1d(np.arange(nv), ov)
V = np.zeros((N+1, nv))
for t in range(N+1): a, b = max(t-1, 0), min(t+1, N); mujoco.mj_differentiatePos(m, V[t], (b-a)*B.DT, Q[a], Q[b])
V = gf(V, 1.5, axis=0, mode="nearest"); A = np.gradient(V, B.DT, axis=0); load, closing, held = np.zeros((N+1, nv)), np.zeros((N+1, nv)), []
# per frame, the fingers' forces within friction that move the objects as recorded
objs = {p: m.body(f"object_{p}").id for p in T.b.parts}; hand = [g for g in range(m.ngeom) if m.geom_contype[g]+m.geom_conaffinity[g] and m.geom_bodyid[g] and m.geom_bodyid[g] not in objs.values()]; world = [g for g in range(m.ngeom) if m.geom_contype[g]+m.geom_conaffinity[g] and m.geom_bodyid[g] == 0]
for t in range(0, N+1, 2):
    d.qpos[:], d.qvel[:] = Q[t], V[t]; mujoco.mj_fwdPosition(free, d); G, W, C = [], [], []
    for k, (p, b) in enumerate(objs.items()):
        I = d.ximat[b].reshape(3, 3)@np.diag(m.body_inertia[b])@d.ximat[b].reshape(3, 3).T; Rq = B.rot(Q[t, T.oq[p]+3:T.oq[p]+7]); al, om = Rq.apply(A[t, T.ov[p]+3:T.ov[p]+6]), Rq.apply(V[t, T.ov[p]+3:T.ov[p]+6]); W += [m.body_mass[b]*(A[t, T.ov[p]:T.ov[p]+3]-m.opt.gravity), (I@al+np.cross(om, I@om))/.03]
        for g in hand+world:
            best = (NEAR, None, None)
            for og in np.flatnonzero((m.geom_bodyid == b) & (m.geom_contype > 0)):
                ft = np.zeros(6); e = mujoco.mj_geomDistance(m, d, g, og, best[0], ft)
                if e < best[0] and np.linalg.norm(ft[3:]-ft[:3]) > 1e-7: best = (e, ft[3:].copy(), (ft[3:]-ft[:3])/np.linalg.norm(ft[3:]-ft[:3])*(1 if e >= 0 else -1))
            if best[1] is None: continue
            e, x, n = best; u = np.cross(n, [1, 0, 0] if abs(n[0]) < .8 else [0, 1, 0]); u /= np.linalg.norm(u); w = np.cross(n, u); r = np.zeros((6*len(objs), 4)); f = np.array([n+MU*s for s in (u, -u, w, -w)]).T
            r[6*k:6*k+3] = f; r[6*k+3:6*k+6] = np.cross(x-d.xipos[b], f.T).T/.03; G.append(r); C.append((g, x, n, e, f))
    W = np.concatenate(W); held.append(np.nan)
    if not C: continue
    G = np.concatenate(G, 1); reg = np.repeat([.03*(1+(max(c[3], 0)/.003)**2) for c in C], 4); s, _ = nnls(np.r_[G, np.diag(reg)], np.r_[W, np.zeros(len(reg))]); held[-1] = np.linalg.norm(G@s-W)/np.linalg.norm(W)
    for (g, x, n, e, f), c in zip(C, s.reshape(-1, 4)):
        if m.geom_bodyid[g] == 0 or c.sum() < 1e-3: continue
        J = np.zeros((3, nv)); mujoco.mj_jac(m, d, J, None, x, m.geom_bodyid[g]); J[:, ov] = 0; F = f@c; load[t] += J.T@F; on = c.sum()/(c.sum()+.05); J[:, [i for i in range(nv) if m.jnt_type[m.dof_jntid[i]] == 0]] = 0; closing[t] += on*J.T@np.linalg.solve(J@J.T+1e-4*np.eye(3), n*max(e, 0))
load[1:-1:2] = (load[0:-2:2]+load[2::2])/2; closing[1:-1:2] = (closing[0:-2:2]+closing[2::2])/2; load, closing = gf(load, 2., axis=0), gf(closing, 3., axis=0); h = np.array(held); print(f"forces: fingers near enough in {100*np.mean(np.isfinite(h)):.0f} % of frames; there the object's motion is matched within 10 % in {100*np.mean(h[np.isfinite(h)] < .1):.0f} %, median rest {np.nanmedian(h):.2f}; per joint up to {np.abs(load[:, hv]).max():.2f}")
def commands(force):
    """Inverse dynamics through the motors, so that the hand follows its motion in spite of their lag; with the finger forces or without."""
    U = np.zeros((N+1, nu))
    for t in range(N+1):
        mujoco.mj_integratePos(m, (q := Q[t].copy()), V[t]*B.DT/2+closing[t]*force, 1); d.qpos[:], d.qvel[:], d.qacc[:] = q, V[t], A[t]; mujoco.mj_inverse(free, d); need = d.qfrc_inverse+load[t]*force; d.ctrl[:] = 0; mujoco.mj_fwdPosition(free, d); mujoco.mj_fwdVelocity(free, d); mujoco.mj_fwdActuation(free, d); M = np.zeros((nu, nv)); mujoco.mju_sparse2dense(M, d.actuator_moment, d.moment_rownnz, d.moment_rowadr, d.moment_colind); U[t] = (np.linalg.lstsq(M[:, hv].T, need[hv], rcond=None)[0]-d.actuator_force)/m.actuator_gainprm[:, 0]
    return np.clip(U, T.low, T.high)[:N]

# HM-iLQR: the hand alone, without contacts, follows its motion; the command shifts of the finger forces are added, and the motors' ranges hold for the sum
UF, U0 = commands(1), commands(0); push = UF-U0; nq = m.nq; c = copy.copy(free); ob = [m.body(f"object_{p}").id for p in T.b.parts]; assert c.ngravcomp > 0; c.body_gravcomp[ob] = 1  # the objects just rest
oj = [j for j in range(m.njnt) if m.jnt_type[j] == 0 and m.joint(j).name.startswith("object")]; Q = Q.copy(); V = np.zeros((N+1, nv))
for j in oj: a = m.jnt_qposadr[j]; Q[:, a:a+7] = Q[0, a:a+7]
for t in range(N+1): a, b = max(t-1, 0), min(t+1, N); mujoco.mj_differentiatePos(m, V[t], (b-a)*.01, Q[a], Q[b])
X = np.c_[Q, V]; w, wv = np.zeros(nv), np.zeros(nv)
for j in range(m.njnt):
    a = m.jnt_dofadr[j]
    if m.jnt_type[j] == 0 and j not in oj: w[a:a+3], w[a+3:a+6] = 1e4, 1e2; wv[a:a+3], wv[a+3:a+6] = 1., .01
    if m.jnt_type[j] == 3: w[m.jnt_dofadr[j]] = 1e2; wv[m.jnt_dofadr[j]] = .01
lo, hi = np.where(m.actuator_ctrllimited > 0, m.actuator_ctrlrange[:, 0], -1e9), np.where(m.actuator_ctrllimited > 0, m.actuator_ctrlrange[:, 1], 1e9); k = np.flatnonzero(m.actuator_ctrllimited)
L, Hh = np.minimum(lo-push, U0-1e-3), np.maximum(hi-push, U0+1e-3); nc, nu = 2*len(k), m.nu; Cu = np.zeros((nc, nu)); Cu[np.arange(len(k)), k] = 1; Cu[len(k)+np.arange(len(k)), k] = -1
path = lambda x, u: np.concatenate([(u-Hh)[..., k], (L-u)[..., k]], -1); jac = lambda x, u: (np.zeros((N, nc, 2*nv)), np.broadcast_to(Cu, (N, nc, nu)))
dyn = MujocoCPU(c, nthread=int(sys.argv[3]), substeps=3); W = np.diag(np.r_[w, wv]); d = mujoco.MjData(c); tip = [b for b in range(m.nbody) if m.body(b).name.endswith("_fingertip")]
def lag(U):
    x = X[0].copy(); e = []; r = mujoco.MjData(c)
    for t in range(N): x = dyn.step(x[None], U[t][None])[0]; d.qpos[:] = x[:nq]; mujoco.mj_kinematics(c, d); r.qpos[:] = Q[t+1]; mujoco.mj_kinematics(c, r); e.append(1000*np.linalg.norm(d.xpos[tip]-r.xpos[tip], axis=1))
    return "fingertips mean %.2f mm, max %.1f" % (np.mean(e), np.max(e))
print("inverse dynamics, hand alone:", lag(U0), flush=True); t0 = time.time()
p = Problem(x0=X[0], xf=X, N=N, Q=100*W, R=R*np.eye(nu), Qf=W, path=path, path_jac=jac, uref=U0); s = HMDDP(dyn, p, Options(phases=100, restarts=0, con_tol=1e-4, tol=1e-5, tau0=1e-2, damping=True, max_inner=20, max_outer=1))
r = s.solve(X.copy(), U0.copy())  # stops after 20 rounds, before full convergence
U = np.clip(r.us+push, lo, hi); print(f"HM-iLQR: {len(r.history)} rounds, cost {r.history[0]['cost']:.3f} -> {r.cost:.3f}, {time.time()-t0:.0f} s, violation {r.max_violation:.1e}, gap {r.max_gap:.1e}; hand alone:", lag(np.clip(r.us, L, Hh)), "| largest command change per frame %.2f (inverse dynamics %.2f); differs from it by mean %.3f max %.2f" % (np.abs(np.diff(U, axis=0)).max(), np.abs(np.diff(UF, axis=0)).max(), np.abs(U-UF).mean(), np.abs(U-UF).max()), flush=True)
np.savez(D/"plan.npz", Q=T.Q, U=U)
