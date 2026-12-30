"""train.py DIR SEED MINUTES [COPIES]: trains the policy in the cheaper model and judges it every 2.5 minutes in the exact one. If FlashSAC does not solve the task in MINUTES, PPO tries it for as long (ppo.py). Stops when more than 95 % of 64 copies keep the objects on their way for the whole motion. What is judged and kept, in DIR/policy.pt, is a running average of the policy over about the last 1000 rounds: the policy itself still changes a lot from one minute to the next."""
import os, sys, time, numpy as np, torch, warp as wp, gymnasium as gym
from env import DIR, D, HOLD, N, Env, Sim, judge, m
import agent
import flash_rl.agents.flashSAC.network as fnet
from flash_rl.agents.flashSAC.agent import FlashSACAgent, FlashSACConfig
seed, minutes = int(sys.argv[2]), float(sys.argv[3]); NE, UPD = int(sys.argv[4]) if len(sys.argv) > 4 else 1024, 2; torch.manual_seed(seed); np.random.seed(seed); wp.config.quiet = True
torch.backends.cuda.matmul.allow_tf32 = True; torch.set_float32_matmul_precision("high")
# their settings for simulators on the GPU, with 1 million stored attempts
cfg = FlashSACConfig(seed=seed, normalize_reward=True, normalized_G_max=5., asymmetric_observation=False, device_type="cuda", buffer_max_length=1_000_000, buffer_min_length=10_000, buffer_device_type="cuda", sample_batch_size=2048, learning_rate_init=3e-4, learning_rate_peak=3e-4, learning_rate_end=1.5e-4, learning_rate_warmup_rate=1e-6, learning_rate_warmup_step=1, learning_rate_decay_rate=1., learning_rate_decay_step=150_000, actor_num_blocks=2, actor_hidden_dim=128, actor_bc_alpha=0., actor_noise_zeta_mu=2., actor_noise_zeta_max=16, actor_update_period=2, critic_num_blocks=2, critic_hidden_dim=256, critic_num_bins=101, critic_min_v=-5., critic_max_v=5., critic_target_update_tau=.01, temp_initial_value=.01, temp_target_sigma=.15, temp_target_entropy=0., gamma=.99, n_step=1, use_compile=True, compile_mode="default", use_amp=True, load_optimizer=False, load_reward_normalizer=False)
env, test = Env(Sim("cheap.mjb", 1, NE, 8)), Env(Sim("exact.mjb", 3, 64, 20)); o = env.obs(); box = lambda k: gym.spaces.Box(-1, 1, (NE, k), np.float32); ag = FlashSACAgent(box(o.shape[1]), box(m.nu), {}, cfg); net = getattr(ag._actor.network, "_orig_mod", ag._actor.network)
# a network of its own: a deepcopy of net would still call net through its compiled function
slow = fnet.FlashSACActor(num_blocks=cfg.actor_num_blocks, input_dim=o.shape[1], hidden_dim=cfg.actor_hidden_dim, action_dim=m.nu).to(D); slow.load_state_dict(net.state_dict()); slow.eval()
@torch.no_grad()
def act(o): return torch.tanh(slow.get_mean_and_std(o, False)[0])
print("observations", o.shape[1], "| plan alone:", judge(test, lambda o: torch.zeros(64, m.nu, device=D))[0], flush=True)
t0 = time.time(); steps = it = bads = ends = 0; best = -1.; nextj = 0.; R = []; info = {}
while time.time()-t0 < 60*minutes:
    a = torch.as_tensor(ag.sample_actions(it, {"next_observation": o}, True), device=D)
    with torch.no_grad():
        r, bad, end, e, g = env.step(a); o2 = env.obs(); over = env.f >= N
        ag.process_transition(dict(observation=o, action=a, reward=r, terminated=(bad | (end & over)).float(), truncated=(end & ~over).float(), next_observation=o2)); env.reset(bad | end); o = env.obs()
    if ag.can_start_training():
        for _ in range(UPD): info.update(ag.update())
    with torch.no_grad():
        k = min(.999, it/(it+10))
        for p, q in zip(slow.state_dict().values(), net.state_dict().values()): p.lerp_(q, 1-k) if p.is_floating_point() else p.copy_(q)
    it += 1; steps += NE*HOLD; bads += int(bad.sum()); ends += int(end.sum()); R.append(float(r.mean()))
    if it % 500 == 0: print(f"  {time.time()-t0:.0f} s, round {it}, {steps/1e6:.1f} M steps, reward {np.mean(R):.3f}, attempts that fail {100*bads/max(1, bads+ends):.0f} %, hardest at {float(torch.argmax(env.fail/env.used))*N/100/env.B:.1f} s, spread of commands {float(a.std(0).mean()):.2f}, temperature {float(ag._temperature.network().detach()):.4f}", flush=True); R = []; bads = ends = 0
    if time.time()-t0 > nextj:
        nextj += 150; txt, w, far = judge(test, act); print(f"{time.time()-t0:.0f} s, {steps/1e6:.1f} M steps | {txt}", flush=True)
        if w*1e4+far > best: best = w*1e4+far; torch.save(slow.state_dict(), DIR/"policy.pt")
        if w > .95: print("SOLVED", flush=True); break
print(f"done: {time.time()-t0:.0f} s, {steps/1e6:.1f} M steps, {steps/1e3/(time.time()-t0):.0f} thousand steps/s", flush=True)
if w <= .95: print("not solved with FlashSAC, now PPO", flush=True); os.execv(sys.executable, [sys.executable, "-u", str(__import__("pathlib").Path(__file__).with_name("ppo.py")), str(DIR), str(seed), str(minutes), str(best)])
