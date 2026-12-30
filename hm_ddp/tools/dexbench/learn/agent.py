"""agent.py: the authors' FlashSAC (github.com/Holiday-Robot/FlashSAC, MIT; arXiv 2604.04539), from the folder in the variable FLASHSAC. Tested with 87edc90."""
import os, sys, types, numpy as np, torch
j, k = types.ModuleType("jax"), types.ModuleType("jax.numpy"); k.ndarray = np.ndarray; j.numpy = k; sys.modules.setdefault("jax", j); sys.modules.setdefault("jax.numpy", k)  # used there only to name a type
from torch import nn
sys.path.append(os.environ["FLASHSAC"])
import flash_rl.agents.flashSAC.network as fnet
class Head(fnet.NormalTanhPolicy):
    """As in LeanRetarget: no correction at the start, for every state, and a small spread (0.2)."""
    def __init__(self, hidden_dim, action_dim, **k):
        super().__init__(hidden_dim, action_dim, **k)
        for n in ("mean_w", "std_w"): h = torch.nn.Module(); h.w = torch.nn.Linear(hidden_dim, action_dim, bias=False); h.w.weight.data.zero_(); setattr(self, n, h)
        self.std_bias.data.fill_(float(np.arctanh((np.log(.2)+4)/6)))
fnet.NormalTanhPolicy = Head
class Net(nn.Module):
    """The networks of PPO; the observations are scaled by their running mean and spread."""
    def __init__(self, no, nu):
        super().__init__(); f = lambda o: nn.Sequential(nn.Linear(no, 512), nn.ELU(), nn.Linear(512, 256), nn.ELU(), nn.Linear(256, 128), nn.ELU(), nn.Linear(128, o)); self.pi, self.vf = f(nu), f(1); self.pi[-1].weight.data.mul_(.01); self.pi[-1].bias.data.zero_(); self.logstd = nn.Parameter(torch.full((nu,), float(np.log(.25)))); self.register_buffer("mean", torch.zeros(no)); self.register_buffer("var", torch.ones(no)); self.register_buffer("cnt", torch.tensor(1e-2))
    def norm(self, o): return ((o-self.mean)/(self.var+1e-4).sqrt()).clamp(-6, 6)
    def seen(self, o): n = len(o); d = o.mean(0)-self.mean; t = self.cnt+n; self.var = (self.var*self.cnt+o.var(0)*n+d*d*self.cnt*n/t)/t; self.mean = self.mean+d*n/t; self.cnt = t.clamp(max=5e6)
def actor(n_obs, n_act, weights):
    """A trained policy, as a function from observations to corrections."""
    if "logstd" in weights: ppo = Net(n_obs, n_act); ppo.load_state_dict(weights); ppo.eval(); return lambda o: ppo.pi(ppo.norm(o)).clamp(-1, 1)
    net = fnet.FlashSACActor(num_blocks=2, input_dim=n_obs, hidden_dim=128, action_dim=n_act); net.load_state_dict(weights); net.eval(); return lambda o: torch.tanh(net.get_mean_and_std(o, False)[0])
