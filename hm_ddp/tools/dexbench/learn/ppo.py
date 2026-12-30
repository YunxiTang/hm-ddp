"""ppo.py DIR SEED MINUTES [BEST]: PPO in place of FlashSAC, with the same observations, rewards, starts, limits and running average. train.py starts it when FlashSAC has not solved a task. DIR/policy.pt is replaced only by a policy that gets further than BEST, the score of FlashSAC's."""
import sys, time, numpy as np, torch, warp as wp
from torch import nn
from env import DIR, D, HOLD, N, Env, Sim, judge, m
from agent import Net
seed, minutes, best = int(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4]) if len(sys.argv) > 4 else -1.; NE, HOR = 2048, 16; torch.manual_seed(seed); np.random.seed(seed); wp.config.quiet = True
env, test = Env(Sim("cheap.mjb", 1, NE, 8)), Env(Sim("exact.mjb", 3, 64, 20)); o = env.obs(); net, slow = Net(o.shape[1], m.nu).to(D), Net(o.shape[1], m.nu).to(D); slow.load_state_dict(net.state_dict()); lr = 3e-4; opt = torch.optim.Adam(net.parameters(), lr)
print("observations", o.shape[1], "| plan alone:", judge(test, lambda o: torch.zeros(64, m.nu, device=D))[0], flush=True)
t0 = time.time(); steps = it = 0;  nextj = 0.
while time.time()-t0 < 60*minutes:
    O, A, L, Rw, Dn, Vl, M, Nv = [], [], [], [], [], [], [], []; bads = ends = 0
    with torch.no_grad():
        for _ in range(HOR):
            if it < 2000: net.seen(o)
            x = net.norm(o); mu = net.pi(x); sd = net.logstd.exp(); a = mu+sd*torch.randn_like(mu); O.append(x); A.append(a); M.append(mu); L.append((-.5*((a-mu)/sd)**2-net.logstd).sum(-1)); Vl.append(net.vf(x)[:, 0]); r, bad, end, e, g = env.step(a); nv = torch.zeros_like(r)
            if end.any(): nv = torch.where(end & (env.f < N), net.vf(net.norm(env.obs()))[:, 0], 0.)
            Rw.append(r+.99*nv); Dn.append((bad | end).float()); env.reset(bad | end); o = env.obs(); bads += int(bad.sum()); ends += int(end.sum())
        last = net.vf(net.norm(o))[:, 0]; adv = torch.zeros_like(last); Ad = [None]*HOR
        for k in range(HOR-1, -1, -1): nx = last if k == HOR-1 else Vl[k+1]; adv = Rw[k]+.99*nx*(1-Dn[k])-Vl[k]+.99*.95*(1-Dn[k])*adv; Ad[k] = adv
    X, A, L, Ad, Vl, M = (torch.cat(a) for a in (O, A, L, Ad, Vl, M)); Rt = Ad+Vl; Ad = (Ad-Ad.mean())/(Ad.std()+1e-8); sd0 = net.logstd.detach().exp()
    for ep in range(5):
        for i in torch.randperm(len(X), device=D).chunk(4):
            mu = net.pi(X[i]); sd = net.logstd.exp(); lp = (-.5*((A[i]-mu)/sd)**2-net.logstd).sum(-1); ra = (lp-L[i]).exp(); v = net.vf(X[i])[:, 0]; loss = -torch.min(ra*Ad[i], ra.clamp(.8, 1.2)*Ad[i]).mean()+(v-Rt[i]).square().mean()-.001*net.logstd.sum()+.001*(mu.abs()-1).clamp(min=0).square().sum(-1).mean(); opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.); opt.step(); net.logstd.data.clamp_(-4, -.7)
        with torch.no_grad(): sd = net.logstd.exp(); kl = float((torch.log(sd/sd0)+(sd0**2+(M[i]-mu)**2)/(2*sd**2)-.5).sum(-1).mean())
        lr = max(1e-5, lr/1.5) if kl > .02 else min(1e-3, lr*1.5) if kl < .005 else lr; opt.param_groups[0]["lr"] = lr
    it += 1; steps += NE*HOR*HOLD
    with torch.no_grad():  # the same running average over about 1000 simulated corrections as with FlashSAC
        k = min(.999, it*HOR/(it*HOR+10))**HOR
        for p, q in zip(slow.state_dict().values(), net.state_dict().values()): p.lerp_(q, 1-k)
    if it % 50 == 0: print(f"  {time.time()-t0:.0f} s, round {it}, {steps/1e6:.0f} M steps, reward {float(torch.stack(Rw).mean()):.3f}, attempts that fail {100*bads/max(1, bads+ends):.0f} %, hardest at {float(torch.argmax(env.fail/env.used))*N/100/env.B:.1f} s, spread {float(net.logstd.exp().mean()):.2f}, value error {float(loss):.3f}", flush=True)
    if time.time()-t0 > nextj:
        nextj += 150; txt, w, far = judge(test, lambda o: slow.pi(slow.norm(o))); print(f"{time.time()-t0:.0f} s, {steps/1e6:.1f} M steps | {txt}", flush=True)
        if w*1e4+far > best: best = w*1e4+far; torch.save(slow.state_dict(), DIR/"policy.pt")
        if w > .95: print("SOLVED", flush=True); break
print(f"done: {time.time()-t0:.0f} s, {steps/1e6:.0f} M steps, {steps/1e3/(time.time()-t0):.0f} thousand steps/s", flush=True)
