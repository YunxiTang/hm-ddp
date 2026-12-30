"""Solve a task, let MPC execute the solution, and save both.

    uv run python -m hm_ddp.examples.both acrobot g1_squat
    uv run python -m hm_ddp.examples.both --list

For each task there are two results and two videos: ``results/hm_ilqr/TASK_opt.npz`` and
``videos/hm_ilqr/TASK_opt.mp4`` with the trajectory that HM-iLQR solved, and the same with ``_mpc`` for the
simulated robot that follows it with MPC. The files hold the states ``xs``, the controls ``us``,
the time step ``dt`` and, for a solution, the feedback gains ``K`` if there are any.
"""

import argparse
import time
from pathlib import Path

import mujoco
import numpy as np

from hm_ddp import HMDDP, MPC, MujocoCPU, Options, Problem
from hm_ddp.examples.optimize import backflip, flips, humanoid, planar_quadrotor, push, retarget, systems
from hm_ddp.examples.optimize.mpc_trot import fine_plant, simulate
from hm_ddp.examples.optimize.uncertainty import different_robot
from hm_ddp.examples.video import save_video
from hm_ddp.statespace import StateSpace

ROOT = Path(__file__).parents[3]
LOST = 0.3  # rad or m from the end of the solution: MPC did not get there
AFTER = 1.0  # s that MPC goes on after the end of the solution, to show whether it stays there
LATENCY = 0.03  # s, assumed planning time, so that the result does not depend on the computer's load


def folders(name, folder):
    """Where the results and the videos of a task go."""
    results, videos = (Path(folder) / top / "hm_ilqr" for top in ("results", "videos"))
    results.mkdir(parents=True, exist_ok=True)
    return results, videos


def save(name, kind, model, xs, us, view, K=None, folder=ROOT, **video):
    """Write ``name_kind.npz`` and ``name_kind.mp4`` into the folders of the method. The solution of a motion tracking
    clip and of the side flip is drawn next to the recorded person."""
    results, videos = folders(name, folder)
    gains = {} if K is None else {"K": K}
    np.savez_compressed(results / f"{name}_{kind}.npz", xs=xs, us=us, dt=model.opt.timestep, **gains)
    filename = videos / f"{name}_{kind}.mp4"
    if kind == "opt" and TASKS.get(name) is clip:
        retarget.save(model, xs, name.removeprefix("g1_"), filename)
    elif kind == "opt" and name == "g1_sideflip":
        save_video(model, xs, filename, *flips.view("sideflip", xs, True), decorate=flips.person(model))
    else:
        save_video(model, xs, filename, *view, **video)


def control_limits(p, nu):
    """Lower and upper limits of the controls: the constraints on a single control and nothing else."""
    x, u = p.x0[None], np.zeros((1, nu))
    c, (cx, cu) = p.path(x, u)[0], p.path_jac(x, u)
    low, high = np.full(nu, -np.inf), np.full(nu, np.inf)
    for value, dx, du in zip(c, cx[0], cu[0]):
        if not dx.any() and np.count_nonzero(du) == 1:
            i = int(np.flatnonzero(du)[0])
            if du[i] > 0:
                high[i] = min(high[i], -value / du[i])
            else:
                low[i] = max(low[i], -value / du[i])
    return low, high


def holding(dyn, x, last):
    """Controls that keep the pose of ``x``: against gravity, or ``last`` if that holds it better."""
    m, d = dyn.model, mujoco.MjData(dyn.model)
    rest = x.copy()
    rest[m.nq : m.nq + m.nv] = 0
    d.qpos[:] = rest[: m.nq]
    mujoco.mj_forward(m, d)
    moment = np.zeros((m.nu, m.nv))
    mujoco.mju_sparse2dense(moment, d.actuator_moment, d.moment_rownnz, d.moment_rowadr, d.moment_colind)
    choices = np.array([np.linalg.lstsq(moment.T, d.qfrc_bias - d.qfrc_passive, rcond=None)[0], last])
    moved = dyn.space.diff(dyn.step(np.tile(rest, (2, 1)), choices), rest)
    return rest, choices[np.argmin(np.abs(moved).max(1))]


def follow(model, p, r, limits, threads=None, latency=LATENCY, horizon=100):
    """MPC keeps a finer simulation of ``model`` on the solution ``r``. Same as ``simulate``."""
    nv, (low, high) = model.nv, limits
    w = np.r_[np.full(nv, 50.0), np.full(nv, 0.5), np.zeros(p.xf.shape[-1] - model.nq - nv)]
    dyn = MujocoCPU(model, nthread=threads, central=False)
    rest, hold = holding(dyn, r.xs[-1], r.us[-1])
    tail = round(AFTER / dyn.dt)
    task = Problem(r.xs[0], np.r_[r.xs, np.tile(rest, (tail, 1))], p.N + tail, Q=np.diag(w), R=np.diag(0.1 / np.maximum(high, 1e-6) ** 2),
                   Qf=np.diag(10 * w), path=p.path, path_jac=p.path_jac,
                   uref=np.r_[r.us, np.tile(hold, (tail, 1))])
    plant = fine_plant(model, model.opt.timestep / 5)
    plant.actuator_ctrllimited[:], plant.actuator_ctrlrange[:] = True, np.c_[low, high]
    mpc = MPC(dyn, task, horizon=horizon)
    xs, us, times, up = simulate(mpc, plant, task, extra_steps=0, limit=np.maximum(-low, high),
                                 fallen=None, latency=latency)
    return xs, np.clip(us, low, high), times, up


def system(name, threads, latency):
    """One of the systems of ``systems.py`` or the planar quadrotor."""
    if name == "planar_quadrotor":
        p, model = planar_quadrotor.make_problem(), planar_quadrotor.make_model()
        xs, us = planar_quadrotor.initial_guess(p)
        options, view = Options(), ((3, 0, 1.6), 4.6, 90, 0)
    else:
        model, p, xs, us, options = systems.SYSTEMS[name]()
        view = systems.VIEWS[name]
    r = HMDDP(MujocoCPU(model, nthread=threads), p, options).solve(xs, us)
    print(f"{name}: {r.status} cost={r.cost:.4f} violation={r.max_violation:.0e} gap={r.max_gap:.0e}", flush=True)
    x, u, times, up = follow(model, p, r, control_limits(p, model.nu), threads, latency)
    return model, (r.xs, r.us, r.K), (x, u), up, times, view


def clip(name, threads, latency):
    """A human motion of ``retarget.py``."""
    name = name.removeprefix("g1_")
    m = different_robot(humanoid.g1(), "torso_link", friction=retarget.GRIP)
    _, p, _, _ = retarget.retarget_problem(name, m)
    motion = retarget.plan(p, MujocoCPU(m, nthread=threads))
    if motion is None:
        raise RuntimeError(f"{name}: no valid motion found")
    xs, us = motion
    robot = humanoid.g1(soft=False, timestep=0.002)
    x, u, times, up = retarget.perform(p, MujocoCPU(m, nthread=threads, central=False), (xs, us), robot,
                                       latency=latency)
    (x0, y0), (x1, y1) = xs[:, :2].min(0), xs[:, :2].max(0)
    ahead, side = (v if abs(v) > 0.3 else 0 for v in ((x0 + x1) / 2, (y0 + y1) / 2))
    return m, (xs, us, None), (x, u), up, times, ((ahead, side, 0.62), 2.6 + (x1 - x0) / 2, 180, -8)


def flip(name, threads, latency):
    """One of the flips of ``flips.py``."""
    m, r, _ = flips.solve(name.removeprefix("g1_"), threads)
    x, u, times, up = backflip.perform(m, r.xs, r.us, threads, latency)
    return m, (r.xs, r.us, r.K), (x, u), up, times, flips.view(name.removeprefix("g1_"), r.xs)


def steps(name, threads, latency):
    """G1 takes eight steps, with the plan of ``humanoid.py``."""
    m, p, xs, us = humanoid.walk_problem(8)
    r = HMDDP(MujocoCPU(m, nthread=threads), p, Options(phases=50)).solve(xs, us)
    print(f"{name}: {r.status} cost={r.cost:.4f} violation={r.max_violation:.0e} gap={r.max_gap:.0e}", flush=True)
    x, u, times, up = retarget.perform(p, MujocoCPU(m, nthread=threads, central=False), (r.xs, r.us),
                                       humanoid.g1(soft=False, timestep=0.002), latency=latency)
    return m, (r.xs, r.us, r.K), (x, u), up, times, ((p.goal[0] / 2, 0, 0.65), 2 + 0.55 * p.goal[0], 125, -10)


def box(name, threads, latency):
    """The ball that pushes a box, solved with averaged Jacobians and then with exact ones."""
    m, r = push.solve(True, threads=threads)
    p = push.push()[1]
    x, u, times, up = follow(m, p, r, control_limits(p, m.nu), threads, latency)
    return m, (r.xs, r.us, r.K), (x, u), up, times, ((0.2, 0, 0.05), 0.9, 90, -20)


TASKS = {**{n: system for n in ("planar_quadrotor", *systems.SYSTEMS)},
         **{f"g1_{n}": clip for n in retarget.CLIPS}, "g1_steps": steps, **{f"g1_{n}": flip for n in flips.FLIPS},
         "push": box}


def distances(model, xs, target):
    """Distance of the positions from those of ``target``, which rests at its end; the largest over the joints."""
    target = target[np.minimum(np.arange(len(xs)), len(target) - 1)]
    return np.abs(StateSpace(model).diff(xs, target)[:, : model.nv]).max(1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("tasks", nargs="*", metavar="TASK")
    ap.add_argument("--list", action="store_true", help="the names of the tasks")
    ap.add_argument("--threads", type=int)
    ap.add_argument("--latency", type=float, default=LATENCY, help="assumed planning time of MPC [s]")
    ap.add_argument("--folder", default=ROOT, help="where to put results/ and videos/")
    args = ap.parse_args()
    if unknown := set(args.tasks) - set(TASKS):
        ap.error(f"unknown: {', '.join(sorted(unknown))}; see --list")
    if args.list or not args.tasks:
        print(*TASKS, sep="\n")
    for name in args.tasks:
        start = time.perf_counter()
        model, opt, mpc, up, times, view = TASKS[name](name, args.threads, args.latency)
        for kind, xs, us, *K in (("opt", *opt), ("mpc", *mpc)):
            extra = {}
            if name == "planar_quadrotor":  # its obstacles are not in the model
                extra["decorate"] = planar_quadrotor.scenery(planar_quadrotor.make_problem(), xs)
            save(name, kind, model, xs, us, view, *K, folder=args.folder, **extra)
        off = distances(model, mpc[0], opt[0])
        outcome = "FELL" if not up else "done" if off[-1] < LOST else "LOST"
        print(f"{name}: MPC {outcome}, at most {off.max():.3f} rad or m from the solution, {off[-1]:.3f} at its end, "
              f"planning {1e3 * np.median(times):.0f} ms, {time.perf_counter() - start:.0f} s in total",
              flush=True)


if __name__ == "__main__":
    main()
