"""HM-iLQR on a searched motion along a recording, from its end backwards, as in hm_ddp/examples/contact/hand_tasks.py."""
import sys, time, numpy as np, track, bench as B
from dataclasses import replace
from hm_ddp import HMDDP, MujocoCPU, Options, Problem
def rollout(dyn, x, us):
    xs = [x]
    for u in us: xs.append(dyn.step(xs[-1][None], u[None])[0])
    return np.array(xs)
def problem(T, xs, us):
    m, N = T.m, len(us); ref = np.c_[T.Q[:N+1], np.zeros((N+1, m.nv))]; Qp, Qv = np.zeros(m.nv), np.full(m.nv, 1e-3)
    for p in T.b.parts: v = T.ov[p]; Qp[v:v+3], Qp[v+3:v+6], Qv[v:v+6] = 3e4, 40., 1e-2
    for s in T.b.sides: v = m.joint(f"{s}_wrist_joint").dofadr[0]; Qp[v:v+3], Qp[v+3:v+6] = 60., 1.; Qp[m.jnt_dofadr[m.actuator_trnid[T.fact[s], 0]]] = .15
    for p in T.b.parts: a = T.oq[p]; ref[:, a:a+3], ref[:, a+3:a+7] = T.b.obj[p][0][:N+1], B.quat(T.b.obj[p][1][:N+1])
    R = np.full(m.nu, .02); 
    for s in T.b.sides: R[T.wact[s][:3]] = 2.; R[T.wact[s][3:]] = .1
    n = 2*m.nv; Q = np.r_[Qp, Qv]
    return Problem(xs[0], ref, N, Q=np.diag(Q), R=np.diag(R), Qf=np.diag(Q*.1), uref=T.U[:N], path=lambda x, u: np.full((*u.shape[:-1], 1), -1.0), path_jac=lambda x, u: (np.zeros((*u.shape[:-1], 1, n)), np.zeros((*u.shape[:-1], 1, m.nu))))
def improve(T, xs, us, threads, minutes, part=50, say=print):
    p = problem(T, xs, us); o = Options(phases=1, max_outer=1, max_inner=8, tau0=1e-3, merge=False, restarts=0, all_steps=True, reg_first=1e-2, reg_last=1e2)
    exact = MujocoCPU(T.m, nthread=threads, substeps=B.SUB); eps = (1e-3, 3e-4, 1e-4); models = [MujocoCPU(T.m, nthread=threads, eps=e, substeps=B.SUB, keep=len(us)) for e in eps]
    cost = p.cost(xs, us, exact); C = [cost]; stop = time.time()+60*minutes; i = 0
    say(f"start: cost {cost:.3f}; {T.report(xs)}")
    while time.time() < stop:
        for s in [*range(p.N-part, 0, -part), 0]:
            if time.time() > stop: break
            r = HMDDP(models[i % 3], replace(p, x0=xs[s], xf=p.xf[s:], uref=p.uref[s:], N=p.N-s), o).solve(xs[s:], us[s:]); tried = np.r_[us[:s], np.clip(r.us, T.low, T.high)]; st = np.r_[xs[:s], rollout(exact, xs[s], tried[s:])]; c = p.cost(st, tried, exact)
            if c < cost: xs, us, cost = st, tried, c
        i += 1; C.append(cost); say(f"sweep {i}: cost {cost:.3f}; {T.report(xs)}")
        if len(C) > 3 and cost > .995*C[-4]: break
    return xs, us, C
if __name__ == "__main__":
    task, name, th, mins = sys.argv[1], sys.argv[2], int(sys.argv[3]), float(sys.argv[4]); T = track.Track(task); z = np.load(name+".npz"); xs, us, C = improve(T, z["xs"], z["us"], th, mins, say=lambda s: print(s, flush=True)); np.savez_compressed(name+"_opt.npz", xs=xs, us=us, costs=C)
