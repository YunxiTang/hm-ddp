"""replay.py DIR RUNS: the policy in ordinary MuJoCo, in the exact model. Run 0 starts on the plan, the others with 0.005 rad of finger noise. Saves run 0 as DIR/motion.npz."""
import os, sys, types; os.environ["CUDA_VISIBLE_DEVICES"] = ""
import numpy as np, mujoco, torch
from env import DIR, HOLD, N, Q, S, T3, U, V, errors, fq, hi, lo, m, observe
import agent
torch.set_num_threads(1); state = torch.load(DIR/"policy.pt", map_location="cpu"); rng = np.random.default_rng(0); whole = 0; act = None
for run in range(int(sys.argv[2])):
    d = mujoco.MjData(m); d.qpos[:], d.qvel[:] = Q[0].numpy(), V[0].numpy(); last = torch.zeros(1, m.nu); f = 0; E, G, us = [], [], []
    if run: d.qpos[fq] += .005*rng.standard_normal(len(fq))
    xs = [np.r_[d.qpos, d.qvel]]
    while f < N:
        o = observe(types.SimpleNamespace(q=T3(d.qpos[None]), v=T3(d.qvel[None])), torch.tensor([f]), last); act = act or agent.actor(o.shape[1], m.nu, state)
        with torch.no_grad(): last = act(o)
        for _ in range(min(HOLD, N-f)):
            d.ctrl[:] = torch.clamp(U[f]+S*last[0], lo, hi).numpy(); us.append(d.ctrl.copy())
            for _ in range(3): mujoco.mj_step(m, d)
            f += 1; xs.append(np.r_[d.qpos, d.qvel]); e, g = errors(T3(d.qpos[None]), torch.tensor([f])); E.append(1000*float(e.max())); G.append(np.rad2deg(float(g.max())))
    bad = np.flatnonzero((np.array(E) > 50) | (np.array(G) > 30)); whole += not len(bad); print(f"run {run}: {'whole' if not len(bad) else 'out at %.1f s' % (bad[0]/100)}; mean {np.mean(E):.0f} mm {np.mean(G):.0f} deg, most {np.max(E):.0f} mm {np.max(G):.0f} deg", flush=True)
    if not run: np.savez_compressed(DIR/"motion.npz", xs=np.array(xs), us=np.array(us), dt=.01)
print("whole:", whole, "of", sys.argv[2])
