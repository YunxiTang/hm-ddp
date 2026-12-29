"""Push-T: a round pusher slides a T-shaped block onto a target pose.

    uv run python -m hm_ddp.examples.contact.push_t --start 5 --video push_t.mp4

The task is that of Diffusion Policy (Chi et al., arXiv:2303.04137), with the T scaled to a 20 cm bar. It
counts as done when the T covers 95 % of the target. Only the start and the target are given.

``explore`` finds from which sides to push: every 0.1 s it simulates many random paths of the pusher for
the next 1.5 s and carries out the start of the best one. ``improve`` lets HM-iLQR optimize the whole
motion from there, and ``follow`` lets a finer simulation carry out the result, with a search over small
corrections. The friction under the T acts separately along x, along y and against turning.
"""

import argparse
import os
import time
from dataclasses import dataclass, replace

import mujoco
import numpy as np

from hm_ddp import HMDDP, MujocoCPU, Options, Problem, search
from hm_ddp.examples.contact.hand_tasks import rollout
from hm_ddp.examples.video import add_geom, save_video

BAR, STEM = (0.1, 0.025), (0.025, 0.075)  # half sizes of the two boxes of the T [m]
AREA = BAR[0] * BAR[1], STEM[0] * STEM[1]
CENTER = -(BAR[1] + STEM[1]) * AREA[1] / sum(AREA)  # y of the center of mass from the center of the bar
BAR_Y, STEM_Y = -CENTER, -BAR[1] - STEM[1] - CENTER  # the origin of the T is its center of mass
MASS, FRICTION, ARM = 0.5, 0.5, 0.066  # kg, of the T on the table, and m, lever arm of the friction against turning
SLIDE = MASS * 9.81 * FRICTION
SPAN = 0.35  # m, how far from the middle the pusher can go
GOAL = np.array([0, 0, -np.pi / 4])  # x, y and angle of the T
DONE = 0.95  # coverage
DT, FINE = 0.01, 5  # time step, and simulation steps in it when following
XML = f"""<mujoco><option timestep="{DT}" integrator="implicitfast" cone="elliptic"/><worldbody>
  <light pos="0 -0.3 1" dir="0 0.3 -1"/>
  <geom type="plane" size="1 1 0.1" rgba=".93 .93 .95 1" contype="0" conaffinity="0"/>
  <body pos="0 0 0.02"><joint name="px" type="slide" axis="1 0 0" damping="20"/>
    <joint name="py" type="slide" axis="0 1 0" damping="20"/>
    <geom type="cylinder" size="0.015 0.02" mass="0.2" friction="0.5" rgba=".2 .4 .9 1"/></body>
  <body name="T" pos="0 0 0.02"><joint name="tx" type="slide" axis="1 0 0" frictionloss="{SLIDE}" damping="1"/>
    <joint name="ty" type="slide" axis="0 1 0" frictionloss="{SLIDE}" damping="1"/>
    <joint name="turn" type="hinge" axis="0 0 1" frictionloss="{SLIDE * ARM}" damping="0.005"/>
    <geom type="box" size="{BAR[0]} {BAR[1]} 0.015" pos="0 {BAR_Y} 0" mass="{MASS * AREA[0] / sum(AREA)}"
      friction="0.5" rgba=".9 .5 .1 1"/>
    <geom type="box" size="{STEM[0]} {STEM[1]} 0.015" pos="0 {STEM_Y} 0" mass="{MASS * AREA[1] / sum(AREA)}"
      friction="0.5" rgba=".9 .5 .1 1"/></body>
</worldbody><actuator>
  <position joint="px" kp="200" kv="12" ctrlrange="-{SPAN} {SPAN}" forcerange="-10 10"/>
  <position joint="py" kp="200" kv="12" ctrlrange="-{SPAN} {SPAN}" forcerange="-10 10"/>
</actuator></mujoco>"""


@dataclass
class Motion:
    model: mujoco.MjModel
    xs: np.ndarray  # pusher x and y, T x, y and angle, then the speeds
    us: np.ndarray  # target position of the pusher
    costs: tuple = ()  # of the start and after each round

    @property
    def done(self):
        return coverage(self.xs[-1]) > DONE


def make_model(timestep=DT):
    model = mujoco.MjModel.from_xml_string(XML)
    model.opt.timestep = timestep
    return model


def inside(p):
    """Whether points (..., 2) in the frame of the T are on it."""
    x, y = np.abs(p[..., 0]), p[..., 1]
    return ((x < BAR[0]) & (np.abs(y - BAR_Y) < BAR[1])) | ((x < STEM[0]) & (np.abs(y - STEM_Y) < STEM[1]))


GRID = np.stack(np.meshgrid(*[np.arange(-0.119, 0.12, 0.002)] * 2), -1).reshape(-1, 2)
POINTS = GRID[inside(GRID)]


def coverage(x):
    """Part of the target that the T covers in the state ``x``."""
    def rot(t):
        return np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
    return inside((POINTS @ rot(GOAL[2]).T + GOAL[:2] - x[2:4]) @ rot(x[4])).mean()


def describe(x):
    turn = np.rad2deg(np.abs((x[4] - GOAL[2] + np.pi) % (2 * np.pi) - np.pi))
    return f"coverage {100 * coverage(x):.1f} %, {turn:.1f} deg and {1000 * np.linalg.norm(x[2:4] - GOAL[:2]):.1f} mm off"


def start(seed):
    """A random pose of the T, up to 21 cm and half a turn from the target, and the pusher beside it."""
    rng = np.random.default_rng(100 + seed)
    pose = np.r_[rng.uniform(-0.15, 0.15, 2), GOAL[2] + rng.uniform(-np.pi, np.pi)]
    while True:
        pusher = rng.uniform(-0.25, 0.25, 2)
        if np.linalg.norm(pusher - pose[:2]) > 0.16:
            return np.r_[pusher, pose, np.zeros(5)]


def explore(x, seed=0, threads=None, horizon=150, knots=7, samples=512, every=10, seconds=15.0):
    """Closed-loop search, in the planning model itself, for a motion that brings the T to the target."""
    m, rng = make_model(), np.random.default_rng(seed)
    pool, dyn, shape = search.Simulator(m, threads or os.cpu_count() or 1), MujocoCPU(m, nthread=1), search.shape(horizon, knots)
    us, xs, sent, held = np.tile(x[:2], (horizon, 1)), [x], [], 0
    ways, go = samples // 4, 30  # a quarter are ways to a random point near the T in 0.3 s and on to another
    first, then = np.linspace(0, 1, go)[:, None], np.linspace(0, 1, horizon - go)[:, None]
    while len(sent) * DT < seconds and held < 30:
        tries = us + shape @ (rng.normal(size=(samples, knots, 2)) * rng.choice([0.01, 0.03, 0.1, 0.2], size=(samples, 1, 1)))
        tries[0], tries[1] = us, x[:2]
        a, b = (x[2:4] + rng.uniform(-0.17, 0.17, (2, ways, 1, 2)))
        tries[-ways:] = np.concatenate([x[:2] + (a - x[:2]) * first, a + (b - a) * then], 1)
        tries = np.clip(tries, -SPAN, SPAN)
        out = pool(m, x, tries)[0]
        c = 20 * ((out[..., 2:4] - GOAL[:2]) ** 2).sum(-1) + 0.12 * (1 - np.cos(out[..., 4] - GOAL[2]))
        c = c + 0.05 * np.maximum(np.linalg.norm(out[..., :2] - out[..., 2:4], axis=-1) - 0.1, 0)  # stay near the T
        c = c + 1e-3 * (out[..., 5:7] ** 2).sum(-1)
        us = tries[np.argmin(np.nan_to_num(c.mean(1) + 2 * c[:, -1], nan=np.inf))]
        steps = rollout(dyn, x, us[:every])
        x = steps[-1]
        xs.extend(steps[1:])
        sent.extend(us[:every])
        us = np.r_[us[every:], np.tile(us[-1], (every, 1))]
        held = held + every if coverage(x) > DONE else 0
    pool.close()
    dyn.close()
    return Motion(m, np.array(xs), np.array(sent))


def problem(x, steps):
    goal = np.r_[0, 0, GOAL, np.zeros(5)]
    Q, Qf = [0, 0, 20, 20, 0.5, 2e-3, 2e-3, 0.01, 0.01, 1e-3], [0, 0, 4000, 4000, 100, 0.1, 0.1, 1, 1, 0.1]
    both = np.r_[np.eye(2), -np.eye(2)]
    return Problem(x, goal, steps, Q=np.diag(Q), R=1e-3 * np.eye(2), Qf=np.diag(Qf), uref=np.zeros(2),
                   path=lambda x, u: np.concatenate([u - SPAN, -SPAN - u], -1),
                   path_jac=lambda x, u: (np.zeros((*u.shape[:-1], 4, 10)), np.broadcast_to(both, (*u.shape[:-1], 4, 2))))


def improve(motion, threads=None, rounds=3, verbose=False):
    """HM-iLQR on the whole motion, then on longer and longer parts at its end.

    Everything runs in one phase, and only changes that lower the cost and still cover the target are kept.
    """
    dyn, us = MujocoCPU(motion.model, nthread=threads), np.clip(motion.us, -SPAN, SPAN)
    x = motion.xs[0].copy()
    x[4] -= 2 * np.pi * np.round((motion.xs[-1, 4] - GOAL[2]) / (2 * np.pi))  # so that the T turns to GOAL
    xs = rollout(dyn, x, us)
    p, N = problem(x, len(us)), len(us)
    costs = [p.cost(xs, us, dyn)]
    whole = Options(phases=1, restarts=0, max_outer=3, max_inner=30, tau0=1e-3)
    part = replace(whole, max_outer=1, max_inner=10)
    for i in range(rounds):
        cost = costs[-1]
        for k, options in [(0, whole), (0, replace(whole, damping=True)), *((k, part) for k in range(N - 50, 0, -50))]:
            r = HMDDP(dyn, replace(p, x0=xs[k], N=N - k), options).solve(xs[k:], us[k:])
            tried = np.r_[us[:k], np.clip(r.us, -SPAN, SPAN)]
            states = np.r_[xs[:k], rollout(dyn, xs[k], tried[k:])]
            c = p.cost(states, tried, dyn)
            if c < cost and coverage(states[-1]) > DONE:
                xs, us, cost = states, tried, c
        costs.append(cost)
        if verbose:
            print(f"  round {i + 1}: cost {cost:.4f}, {describe(xs[-1])}", flush=True)
    dyn.close()
    return Motion(motion.model, xs, us, tuple(costs))


def solve(where=5, threads=None, tries=5, verbose=False):
    """The motion from the start number ``where``. A failed search gets a new seed."""
    for seed in range(tries):
        r = explore(start(where), seed, threads)
        if verbose:
            print(f"  search, seed {seed}: {describe(r.xs[-1])} after {len(r.us) * DT:.1f} s", flush=True)
        if r.done:
            return improve(r, threads, verbose=verbose)
    raise RuntimeError(f"the search found no motion for start {where}")


def follow(motion, seed=0, threads=None, horizon=50, knots=6, samples=256, every=5, after=2.0):
    """A finer simulation carries out ``motion`` and has ``after`` s more to correct the end.

    Every 50 ms, a search over small corrections of the pusher's path brings the T back to the solution.
    """
    m, rng = motion.model, np.random.default_rng(seed)
    pool, shape = search.Simulator(m, threads or os.cpu_count() or 1), search.shape(horizon, knots)
    robot, tail = make_model(DT / FINE), round(after / DT)
    d, x = mujoco.MjData(robot), motion.xs[0]
    d.qpos[:], d.qvel[:] = x[:5], x[5:]
    xref = np.r_[motion.xs[1:], np.tile(np.r_[motion.xs[-1][:5], np.zeros(5)], (tail + horizon, 1))]
    uref = np.r_[motion.us, np.tile(motion.xs[-1][:2], (tail + horizon, 1))]
    weights = np.r_[0.2, 0.2, 20, 20, 0.12, 0, 0, 0.01, 0.01, 1e-4]
    xs, sent, change = [x], [], np.zeros((horizon, 2))
    for t in range(0, len(motion.us) + tail - every + 1, every):
        plan = uref[t : t + horizon]
        size = rng.choice([0.003, 0.01, 0.03, 0.1], size=(samples, 1, 1))
        tries = plan + change + shape @ (rng.normal(size=(samples, knots, 2)) * size)
        tries[0], tries[1] = plan + change, plan
        tries = np.clip(tries, -SPAN, SPAN)
        c = (weights * (pool(m, x, tries)[0] - xref[t : t + horizon]) ** 2).sum(-1)
        us = tries[np.argmin(np.nan_to_num(c.mean(1) + 3 * c[:, -1], nan=np.inf))]
        for u in us[:every]:
            d.ctrl[:] = u
            mujoco.mj_step(robot, d, FINE)
            x = np.r_[d.qpos, d.qvel]
            xs.append(x)
            sent.append(u)
        change = np.r_[us[every:] - plan[every:], np.zeros((every, 2))]
    pool.close()
    return Motion(m, np.array(xs), np.array(sent))


def perform(motion, threads=None, tries=6, verbose=False):
    """``follow`` with a new seed after each failure: (motion, seed)."""
    for seed in range(tries):
        r = follow(motion, seed, threads)
        if verbose:
            print(f"  follow, seed {seed}: {describe(r.xs[-1])}", flush=True)
        if r.done:
            break
    return r, seed


def save(motion, filename):
    """A video from above, with the target in green."""
    m, pause = motion.model, 40
    xs = np.r_[np.tile(motion.xs[0], (pause, 1)), motion.xs, np.tile(motion.xs[-1], (pause, 1))]
    c, s = np.cos(GOAL[2]), np.sin(GOAL[2])
    turn = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])

    def target(scene, t):
        for (a, b), y in ((BAR, BAR_Y), (STEM, STEM_Y)):
            add_geom(scene, mujoco.mjtGeom.mjGEOM_BOX, [a, b, 0.0005], np.r_[GOAL[:2], 0.001] + turn @ [0, y, 0], turn, (0.2, 0.75, 0.35, 1))

    save_video(m, xs, filename, (0, 0, 0), 0.75, 90, -65, decorate=target, hold=0)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--start", type=int, default=5, help="number of the random start")
    ap.add_argument("--threads", type=int)
    ap.add_argument("--follow", action="store_true", help="show the finer simulation that follows the solution")
    ap.add_argument("--video", metavar="MP4")
    args = ap.parse_args()
    begin = time.perf_counter()
    r = solve(args.start, args.threads, verbose=True)
    print(f"cost {r.costs[0]:.3f} -> {r.costs[-1]:.3f}, {describe(r.xs[-1])}, {len(r.us) * DT:.1f} s, "
          f"took {time.perf_counter() - begin:.0f} s", flush=True)
    if args.follow:
        r, _ = perform(r, args.threads, verbose=True)
    if args.video:
        save(r, args.video)


if __name__ == "__main__":
    main()
