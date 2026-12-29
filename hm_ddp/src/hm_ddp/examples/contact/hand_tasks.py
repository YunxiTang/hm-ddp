"""Seven tasks for the Sharpa Wave hand, each solved as one motion.

    uv run python -m hm_ddp.examples.contact.hand_tasks phone balls --video hand.mp4

- ``phone``: turn a thin box over
- ``balls``: let two balls trade places in the palm
- ``marker``, ``egg``: turn it by 90 degrees about the vertical; only the direction of its axis counts
- ``ball``: turn a ball by 90 degrees
- ``cube``, ``hammer``: the tasks of ``inhand.py`` and ``hammer.py``, with their limits at the end

Only the goal is given. ``explore`` finds how the fingers let go and grip again: every 50 ms it
simulates many random finger motions for the next half second and carries out the start of the
best one. In the planning model itself this gives a motion without gaps. ``solve`` then lets
HM-iLQR optimize the motion from there, from its end backwards until it covers all of it, in one
phase, so that no gaps can appear. When the fingers grip mostly stays as the search found it.
``follow`` lets a finer simulation of the hand carry out the solution.
"""

import argparse
import copy
import os
import time
from dataclasses import dataclass, replace

import mujoco
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation

from hm_ddp import HMDDP, MujocoCPU, Options, Problem, search
from hm_ddp.examples.contact import hammer, inhand
from hm_ddp.examples.contact.inhand import DT, FINE, GRASP, JOINTS, finish, palm_up
from hm_ddp.examples.video import add_geom, save_video
from hm_ddp.statespace import StateSpace

SPHERE, CYLINDER, BOX, ELLIPSOID, MESH = (getattr(mujoco.mjtGeom, f"mjGEOM_{n}")
                                          for n in ("SPHERE", "CYLINDER", "BOX", "ELLIPSOID", "MESH"))
ALONG_X = Rotation.from_euler("y", 90, degrees=True).as_quat(scalar_first=True)  # the axis of a cylinder
FLAT = {"mass": 0, "contype": 0, "conaffinity": 0}  # only for the video
HORIZON, KNOTS, EVERY = 50, 5, 5  # steps of a searched motion, knots of its changes, steps carried out
FRICTIONS = 0.8, 1.0, 1.25  # with which the best corrections are compared
HOLD = 0.5  # s that the object has to stay at the goal
EFFORT = 0.05  # weight of the distance of the joints and of their targets from the grasp
# Steps of the finite differences. At a contact, a coarse step sees what a fine one misses, and none is
# the best for all tasks, so the sweeps take turns.
STEPS = 1e-3, 3e-4, 1e-4
PART = 50  # steps by which the solved part of the motion grows


class Task:
    """One free object with a target pose, see ``TASKS``. ``shape(body)`` adds its geoms."""

    rest = GRASP  # joint targets of the grasp
    place = (0.05, 0, 0.1)  # where the object starts, in the frame of the hand [m]
    lie = (0, 0, 0)  # and how [deg]
    turn = (0, 0, 90)  # rotation vector to the target [deg]
    axis = None  # of the object, if only its direction counts
    position, rotation = 2000.0, 10.0  # weights
    near = 8.0, 0.012  # degrees and meters from the target that count as there
    seconds = 6.0  # for the search
    hold_rotation = 50.0  # weight of the rotation when following a solution
    lead = 30.0  # degrees that the search tries to turn the object within a motion
    substeps = 2  # simulation steps in one step of the plan
    contact = 0.01  # s, time constant of all contacts, at least two simulation steps; None: that of each geom
    first = 0  # seed of the first search
    view = (-0.02, 0.0, 0.05), 0.36, 15, -52  # of the video: where it looks, distance, azimuth, elevation

    def model(self, timestep=None, friction=1.0):
        """The hand with its object, by default at the time step of the plan."""
        model = self.build(timestep or DT / self.substeps, friction)
        if self.contact:  # quicker contacts, so that the fingers sink less into the object
            model.geom_solref[(model.geom_contype | model.geom_conaffinity) > 0] = self.contact, 1
        return model

    def build(self, timestep, friction):
        spec, lean, turn = palm_up(timestep)
        self.add(spec, spec.body("right_hand_C_MC").pos, lean, turn)
        return finish(spec, friction)

    def add(self, spec, base, lean, turn):
        rot = lean * Rotation.from_euler("xyz", self.lie, degrees=True)
        body = spec.worldbody.add_body(name="object", pos=base + turn.apply(self.place), quat=rot.as_quat(scalar_first=True))
        body.add_freejoint(name="object")
        self.shape(body)

    def grasp(self, model):
        """The state after closing the fingers for 1 s."""
        d = mujoco.MjData(model)
        d.qpos[:JOINTS] = d.ctrl[:] = np.clip(self.rest, *model.actuator_ctrlrange.T)
        mujoco.mj_step(model, d, round(1 / model.opt.timestep))
        return np.r_[d.qpos, d.qvel]

    def begin(self, x):
        """Set the goal for a motion that starts at ``x``."""
        self.pos = x[JOINTS : JOINTS + 3].copy()
        self.rot = Rotation.from_rotvec(self.turn, degrees=True) * self.now(x)

    def now(self, x):
        return Rotation.from_quat(x[JOINTS + 3 : JOINTS + 7], scalar_first=True)

    def angle(self, xs, rot):
        q = xs[..., JOINTS + 3 : JOINTS + 7]
        if self.axis is None:
            return 2 * np.arccos(np.clip(np.abs(q @ rot.as_quat(scalar_first=True)), 0, 1))
        way = Rotation.from_quat(q.reshape(-1, 4), scalar_first=True).apply(self.axis).reshape(*q.shape[:-1], 3)
        return np.arccos(np.clip(way @ rot.apply(self.axis), -1, 1))

    def missing(self, x):
        """Rotation vector from the pose in ``x`` to the target."""
        if self.axis is None:
            return (self.rot * self.now(x).inv()).as_rotvec()
        a, b = self.now(x).apply(self.axis), self.rot.apply(self.axis)
        normal = np.cross(a, b)
        size = np.linalg.norm(normal)
        return normal / max(size, 1e-9) * np.arctan2(size, a @ b)

    def cost(self, xs, x):
        """Of the object in states (..., nx), for a search from ``x``."""
        way = self.missing(x)
        way *= min(1, np.deg2rad(self.lead) / max(np.linalg.norm(way), 1e-9))
        aim = Rotation.from_rotvec(way) * self.now(x)
        return (self.rotation * self.angle(xs, aim) ** 2 + 0.01 * (xs[..., -3:] ** 2).sum(-1)
                + self.position * ((xs[..., JOINTS : JOINTS + 3] - self.pos) ** 2).sum(-1))

    def errors(self, x):
        """Degrees and meters from the target."""
        return np.rad2deg(self.angle(x[None], self.rot)[0]), np.linalg.norm(x[JOINTS : JOINTS + 3] - self.pos)

    def there(self, x):
        angle, distance = self.errors(x)
        return angle < self.near[0] and distance < self.near[1]

    def lost(self, x):
        return not x[JOINTS + 2] > self.pos[2] - 0.05

    def describe(self, x):
        angle, distance = self.errors(x)
        return f"{angle:.1f} deg and {1000 * distance:.1f} mm from the target"

    def reference(self, xs):
        """The target, for HM-iLQR, and the weights of the object's 6 coordinates on the way and at the end."""
        rot = Rotation.from_rotvec(self.missing(xs[-1])) * self.now(xs[-1])
        weights = np.r_[[self.position] * 3, [self.rotation] * 3]
        return np.tile(np.r_[self.pos, rot.as_quat(scalar_first=True)], (len(xs), 1)), weights, np.r_[[1e4] * 3, [50] * 3]

    def corrector(self, seed, threads):
        """What brings the object to the target after following the solution, if there is anything."""

    def targets(self):
        """Poses to draw in the video, one for each object."""
        return [(self.pos, self.rot)]


class Phone(Task):
    turn, position, near, seconds = (180, 0, 0), 6000.0, (10.0, 0.015), 9.0

    def shape(self, body):
        body.add_geom(type=BOX, size=[0.05, 0.03, 0.008], mass=0.08, rgba=[0.12, 0.12, 0.13, 1])
        body.add_geom(type=BOX, size=[0.046, 0.027, 0.0005], pos=[0, 0, 0.008], rgba=[0.25, 0.6, 0.95, 1], **FLAT)
        body.add_geom(type=BOX, size=[0.046, 0.027, 0.0005], pos=[0, 0, -0.008], rgba=[0.95, 0.5, 0.1, 1], **FLAT)


class Marker(Task):
    axis, place, lie = (1, 0, 0), (0.05, 0, 0.09), (0, 0, 90)
    first = 6  # what most other seeds find ends in a loose grip, and is lost when it is followed

    def shape(self, body):
        body.add_geom(type=CYLINDER, size=[0.012, 0.065, 0], quat=ALONG_X, mass=0.03, rgba=[0.95, 0.95, 0.93, 1])
        body.add_geom(type=CYLINDER, size=[0.0124, 0.02, 0], pos=[0.0455, 0, 0], quat=ALONG_X, rgba=[0.1, 0.35, 0.85, 1], **FLAT)


class Egg(Task):
    axis = (1, 0, 0)

    def shape(self, body):
        body.add_geom(type=ELLIPSOID, size=[0.0375, 0.028, 0.028], mass=0.06, rgba=[0.96, 0.87, 0.74, 1])
        for x, color in ((0.018, [0.85, 0.2, 0.2, 1]), (-0.018, [0.15, 0.45, 0.8, 1])):  # painted rings
            r = 0.028 * np.sqrt(1 - (x / 0.0375) ** 2) + 0.0012
            body.add_geom(type=CYLINDER, size=[r, 0.003, 0], pos=[x, 0, 0], quat=ALONG_X, rgba=color, **FLAT)


class Ball(Task):
    def shape(self, body):
        body.add_geom(type=SPHERE, size=[0.0335, 0, 0], mass=0.058, rgba=[0.96, 0.96, 0.94, 1])
        for i, color in enumerate(([0.85, 0.2, 0.2, 1], [0.15, 0.45, 0.8, 1], [0.2, 0.65, 0.3, 1])):  # a patch at each end
            for side in (-1, 1):  # of each axis
                pos = np.zeros(3)
                pos[i] = side * 0.0335 * 0.42
                body.add_geom(type=SPHERE, size=[0.0335 * 0.62, 0, 0], pos=pos, rgba=color, **FLAT)


class Balls(Task):
    """Two balls that trade places. How they turn does not matter."""

    substeps, contact = 1, None  # with quicker contacts, a ball slips out of this grasp
    rest = np.array([1.6, 0, 0.4, 0, 0.6, *[0.8, 0, 1.0, 0.6] * 3, 0.3, 0.95, 0, 1.0, 0.6])
    radius, seconds, near, lead, hold_rotation = 0.022, 8.0, 0.01, 50.0, 0.0
    where = np.r_[JOINTS : JOINTS + 3, JOINTS + 7 : JOINTS + 10]

    def add(self, spec, base, lean, turn):
        for name, side, color in (("orange", 1, [0.95, 0.45, 0.1, 1]), ("blue", -1, [0.1, 0.4, 0.85, 1])):
            body = spec.worldbody.add_body(name=name, pos=base + turn.apply([0.03, side * (self.radius + 0.001), 0.1]))
            body.add_freejoint(name=name)
            body.add_geom(type=SPHERE, size=[self.radius, 0, 0], mass=0.05, rgba=color)

    def begin(self, x):
        self.goal = x[self.where].reshape(2, 3)[::-1].copy()
        self.middle = self.goal.mean(0)

    def cost(self, xs, x):
        """The balls go around each other in the horizontal plane, always the same way."""
        (a, b), (c, d) = x[self.where].reshape(2, 3)[:, :2], self.goal[:, :2]
        now, end = (np.arctan2(*(p - q)[::-1]) for p, q in ((a, b), (c, d)))
        left = (end - now) % (2 * np.pi)
        left -= 2 * np.pi * (left > 2 * np.pi - 0.7)
        angle = now + min(left, np.deg2rad(self.lead))
        half = np.array([np.cos(angle), np.sin(angle)]) * max(np.linalg.norm(c - d), 2 * self.radius) / 2
        at = xs[..., self.where]
        flat = ((at[..., [0, 1]] - self.middle[:2] - half) ** 2 + (at[..., [3, 4]] - self.middle[:2] + half) ** 2).sum(-1)
        return 4000 * flat + 4e4 * np.maximum(self.middle[2] - 0.01 - at[..., [2, 5]], 0).sum(-1) ** 2

    def errors(self, x):
        return np.linalg.norm(x[self.where].reshape(2, 3) - self.goal, axis=1).max()

    def there(self, x):
        return self.errors(x) < self.near

    def lost(self, x):
        return not x[self.where].reshape(2, 3)[:, 2].min() > self.middle[2] - 0.05

    def describe(self, x):
        return f"{1000 * self.errors(x):.1f} mm from the target"

    def reference(self, xs):
        """The smoothed path of the balls: the straight ways to the targets would cross."""
        ref = xs[:, JOINTS : JOINTS + 14].copy()
        for i, goal in zip((0, 7), self.goal):
            path = gaussian_filter1d(xs[:, JOINTS + i : JOINTS + i + 3], 10, axis=0, mode="nearest")
            ref[:, i : i + 3] = path + np.linspace(0, 1, len(xs))[:, None] * (goal - path[-1])
        weights = np.r_[[4000.0] * 3, [0.0] * 3]
        return ref, np.tile(weights, 2), np.tile(np.r_[[1e4] * 3, [0] * 3], 2)

    def targets(self):
        return [(p, Rotation.identity()) for p in self.goal]


class Cube(Task):
    near = inhand.REACHED

    def build(self, timestep, friction):
        return inhand.hand(timestep, friction, stickers=True)

    def corrector(self, seed, threads):
        return inhand.Hand(inhand.Goal(self.pos, self.rot), None, seed, threads, self.model)


class Hammer(Task):
    """The grip moves towards the head, and the hand stays where it is."""

    rest, turn, near = hammer.GRASP, (0, 0, 0), inhand.REACHED
    position, rotation, seconds = 2e4, 50.0, 12.0
    shift, reach = 0.06, 0.03  # m that the hammer moves, and that the search tries to move it within a motion
    view = (-0.03, -0.1, 0.05), 0.5, 180, -38

    def build(self, timestep, friction):
        return hammer.hand(timestep, friction)

    def grasp(self, model):
        return hammer.grasp(model)

    def corrector(self, seed, threads):
        return inhand.Hand(inhand.Goal(self.pos, self.rot), hammer.SETTINGS, seed, threads, self.model, hammer.GRASP)

    def begin(self, x):
        super().begin(x)
        self.pos = self.pos - self.shift * self.now(x).apply([1, 0, 0])

    def cost(self, xs, x):
        aim = inhand.Goal(self.pos, self.rot).ahead(x, self.reach)
        far = ((xs[..., JOINTS : JOINTS + 3] - aim) ** 2 - (xs[..., JOINTS : JOINTS + 3] - self.pos) ** 2).sum(-1)
        return super().cost(xs, x) + self.position * far


TASKS = {"phone": Phone, "balls": Balls, "marker": Marker, "egg": Egg, "ball": Ball, "cube": Cube, "hammer": Hammer}


@dataclass
class Motion:
    model: mujoco.MjModel
    xs: np.ndarray
    us: np.ndarray
    done: bool  # the object stayed at the target for ``HOLD`` seconds at the end
    costs: tuple = ()  # of the start and after each sweep


def explore(task, seed=0, threads=None, samples=512, spread=0.6):
    """Closed-loop search, in the planning model itself, for a motion that brings the object to its target."""
    threads, rng = threads or os.cpu_count() or 1, np.random.default_rng(seed)
    model = task.model()
    low, high = model.actuator_ctrlrange.T
    rest, nq = np.clip(task.rest, low, high), model.nq
    pool, dyn = search.Simulator(model, threads), MujocoCPU(model, nthread=1, substeps=task.substeps)
    reach, shape = np.minimum(high - low, 1), search.shape(HORIZON, KNOTS)
    x = task.grasp(model)
    task.begin(x)

    def cost(xs, us):
        c = task.cost(xs, x) + 5e-4 * (xs[..., nq : nq + JOINTS] ** 2).sum(-1)
        c = c + EFFORT * (((xs[..., :JOINTS] - rest) ** 2).sum(-1) + ((us - rest) ** 2).sum(-1))
        c[..., -1] *= 8
        return np.nan_to_num(c.mean(-1), nan=np.inf)

    us, xs, sent, held = np.tile(rest, (HORIZON, 1)), [x], [], 0
    while len(sent) * DT < task.seconds and held < HOLD / DT and not task.lost(x):
        knots = search.changes(rng, samples, KNOTS, JOINTS, [0.1, 0.4, 1.0], spread, reach)
        tries = np.clip(us + shape @ knots, low, high)
        tries[1] = rest
        us = tries[np.argmin(cost(pool(model, x, tries, task.substeps)[0], tries))]
        steps = rollout(dyn, x, us[:EVERY])  # exactly the steps of HM-iLQR
        x = steps[-1]
        xs.extend(steps[1:])
        sent.extend(us[:EVERY])
        us = np.r_[us[EVERY:], np.tile(us[-1], (EVERY, 1))]
        held = held + EVERY if task.there(x) else 0
    pool.close()
    dyn.close()
    return Motion(model, np.array(xs), np.array(sent), held >= HOLD / DT)


def problem(task, model, xs):
    """Bring the object to its target soon and gently, with the hand near its grasp.

    The model cuts joint targets off at their limits, so they need no constraint.
    """
    nv, N = model.nv, len(xs) - 1
    rest, objects = np.clip(task.rest, *model.actuator_ctrlrange.T), nv - JOINTS
    ref, way, end = task.reference(xs)
    goal = np.c_[np.tile(rest, (N + 1, 1)), ref, np.zeros((N + 1, nv))]
    speeds = np.r_[[2e-3] * JOINTS, [0.01] * objects]
    Q, Qf = np.r_[[EFFORT] * JOINTS, way, speeds], np.r_[[0.005] * JOINTS, end, [0.002] * JOINTS, [0.05] * objects]
    return Problem(xs[0], goal, N, Q=np.diag(Q), R=EFFORT * np.eye(JOINTS), Qf=np.diag(Qf), uref=rest,
                   path=lambda x, u: np.full((*u.shape[:-1], 1), -1.0),
                   path_jac=lambda x, u: (np.zeros((*u.shape[:-1], 1, 2 * nv)), np.zeros((*u.shape[:-1], 1, JOINTS))))


def improve(task, motion, threads=None, sweeps=30, minutes=8.0, verbose=False):
    """HM-iLQR on the whole motion, from its end backwards.

    A sweep solves the last ``PART`` steps, then the last 2 ``PART`` and so on up to the whole motion.
    Far from the end, a small change early on makes the fingers miss a grip later, and the line
    search finds nothing. The later part has been improved by then, and each solve starts at a
    state of the motion, so that the result is always one simulation from start to end.
    Only changes that lower the cost and still end at the target are kept.
    """
    m, xs, us = motion.model, motion.xs, motion.us
    task.begin(xs[0])
    p, (low, high) = problem(task, m, xs), m.actuator_ctrlrange.T
    # At contacts only short steps lower the cost, and weak damping changes nothing
    options = Options(phases=1, max_outer=1, max_inner=8, tau0=1e-3, merge=False, restarts=0,
                      all_steps=True, reg_first=1e-2, reg_last=1e2)
    exact = MujocoCPU(m, nthread=threads, substeps=task.substeps)
    models = [MujocoCPU(m, nthread=threads, eps=e, substeps=task.substeps, keep=2 * len(us)) for e in STEPS]
    costs, stop = [p.cost(xs, us, exact)], time.perf_counter() + 60 * minutes
    for i in range(sweeps):
        cost = costs[-1]
        for s in [*range(p.N - PART, 0, -PART), 0]:
            if time.perf_counter() > stop:
                break
            part = replace(p, x0=xs[s], xf=p.xf[s:], N=p.N - s)
            r = HMDDP(models[i % len(STEPS)], part, options).solve(xs[s:], us[s:])
            tried = np.r_[us[:s], np.clip(r.us, low, high)]  # the same motion, since the model does that too
            states = np.r_[xs[:s], rollout(exact, xs[s], tried[s:])]
            c = p.cost(states, tried, exact)
            if c < cost and all(task.there(x) for x in states[: -round(HOLD / DT) : -EVERY]):  # as in the search
                xs, us, cost = states, tried, c
        costs.append(cost)
        if verbose:
            print(f"  sweep {i + 1}: cost {cost:.4f}, {task.describe(xs[-1])}", flush=True)
        if time.perf_counter() > stop or len(costs) > len(STEPS) and cost > 0.995 * costs[-1 - len(STEPS)]:
            break
    for dyn in (exact, *models):
        dyn.close()
    return replace(motion, xs=xs, us=us, costs=tuple(costs))


def rollout(dyn, x, us):
    xs = [x]
    for u in us:
        xs.append(dyn.step(xs[-1][None], u[None])[0])
    return np.array(xs)


def solve(name, threads=None, tries=8, verbose=False, **options):
    """One motion that HM-iLQR optimized as a whole: (task, motion). A failed search gets a new seed."""
    for seed in range(TASKS[name].first, TASKS[name].first + tries):
        task = TASKS[name]()
        start = explore(task, seed, threads)
        if verbose:
            print(f"  seed {seed}: {'done' if start.done else 'failed'}, {task.describe(start.xs[-1])} "
                  f"after {len(start.us) * DT:.1f} s", flush=True)
        if start.done:
            return task, improve(task, start, threads, verbose=verbose, **options)
    raise RuntimeError(f"the search found no motion for {name}")


def follow(task, motion, seed=0, threads=None, samples=512, finalists=12, horizon=40, after=1.0):
    """A finer simulation of the hand carries out ``motion`` and then holds the object for ``after`` s.

    The joint targets of the solution alone lose the object: at a finer time step the contacts
    come a little earlier or later. So every 50 ms a search over small corrections of the next
    ``horizon`` steps brings the object back to the solution. The best are compared with less,
    normal and more friction, as in ``inhand.py``.
    """
    threads, rng, m = threads or os.cpu_count() or 1, np.random.default_rng(seed), motion.model
    robot, checks = task.model(DT / FINE), [task.model(DT / FINE, f) for f in FRICTIONS]
    pool, space, d = search.Simulator(m, threads), StateSpace(m), mujoco.MjData(robot)
    low, high = m.actuator_ctrlrange.T
    nq, nv, objects = m.nq, m.nv, (m.nv - JOINTS) // 6
    end, tail = np.r_[motion.xs[-1][:nq], np.zeros(nv)], round(after / DT)
    xref = np.r_[motion.xs[1:], np.tile(end, (tail + horizon, 1))]
    uref = np.r_[motion.us, np.tile(motion.us[-1], (tail + horizon, 1))]
    weights = np.r_[[0.5] * JOINTS, [*[1e4] * 3, *[task.hold_rotation] * 3] * objects, [2e-3] * JOINTS, [0.02] * 6 * objects]
    shape, reach = search.shape(horizon, KNOTS), np.minimum(high - low, 1)

    def cost(xs, us, t):
        off = space.diff(xs.reshape(-1, nq + nv), np.tile(xref[t : t + horizon], (len(xs), 1)))
        c = (weights * off**2).sum(-1).reshape(us.shape[:2]) + 0.3 * ((us - uref[t : t + horizon]) ** 2).sum(-1)
        c[:, -1] *= 5
        return np.nan_to_num(c.mean(-1), nan=np.inf)

    x = motion.xs[0]
    task.begin(x)
    d.qpos[:], d.qvel[:] = x[:nq], x[nq:]
    xs, sent, change = [x], [], np.zeros((horizon, JOINTS))
    for t in range(0, len(motion.us) + tail - EVERY + 1, EVERY):
        plan = uref[t : t + horizon]
        tries = plan + change + shape @ search.changes(rng, samples, KNOTS, JOINTS, [0.02, 0.1, 0.3], reach)
        tries[1] = plan
        tries = np.clip(tries, low, high)
        best = np.argsort(cost(pool(m, x, tries, task.substeps)[0], tries, t))[:finalists]
        some = np.tile(tries[best], (len(checks), 1, 1))
        out = pool([c for c in checks for _ in best], x, some, FINE)[0]
        us = tries[best[np.argmin(cost(out, some, t).reshape(len(checks), -1).mean(0))]]
        for u in us[:EVERY]:
            d.ctrl[:] = u
            mujoco.mj_step(robot, d, FINE)
            x = np.r_[d.qpos, d.qvel]
            xs.append(x)
            sent.append(u)
        change = np.r_[us[EVERY:] - plan[EVERY:], np.zeros((EVERY, JOINTS))]
        if task.lost(x):
            break
    pool.close()
    done = not task.lost(x) and all(task.there(x) for x in xs[: -round(HOLD / DT) : -EVERY])
    return Motion(m, np.array(xs), np.array(sent), done)


def perform(task, motion, threads=None, tries=6, verbose=False):
    """``follow`` with a new seed after each failure: (motion, seed).

    If the cube or the hammer does not end at the target, the search and the placement of ``inhand.py``
    go on from there.
    """
    for seed in range(tries):
        rest = task.corrector(seed, threads)
        r = follow(task, motion, seed, threads)
        if verbose:
            print(f"  follow, seed {seed}: {'done' if r.done else 'failed'}, {task.describe(r.xs[-1])}", flush=True)
        if rest and not r.done and not task.lost(r.xs[-1]):
            end = inhand.move(rest, task.model(DT / FINE), r.xs[-1], task.seconds)
            r = replace(r, xs=np.r_[r.xs, end.xs[1:]], us=np.r_[r.us, end.us], done=end.success)
            if verbose:
                print(f"  then corrected: {'done' if r.done else 'failed'}, {task.describe(r.xs[-1])} "
                      f"after {len(end.us) * DT:.1f} s more", flush=True)
        if r.done:
            break
    return r, seed


def save(task, motion, filename):
    """A video with the target in translucent green."""
    m, pause = copy.copy(motion.model), 40
    m.opt.timestep = DT  # between two states
    task.begin(motion.xs[0])
    xs = np.r_[np.tile(motion.xs[0], (pause, 1)), motion.xs, np.tile(motion.xs[-1], (pause, 1))]
    bodies = [m.jnt_bodyid[j] for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE]

    def decorate(scene, t):
        for body, (pos, rot) in zip(bodies, task.targets()):
            for g in np.flatnonzero((m.geom_bodyid == body) & (m.geom_group != 3) & ((m.geom_contype > 0) | (m.geom_type == MESH))):
                turn, mesh = rot * Rotation.from_quat(m.geom_quat[g], scalar_first=True), m.geom_dataid[g]
                size = m.geom_size[g] * (1.03 if mesh < 0 else 1)
                add_geom(scene, m.geom_type[g], size, pos + rot.apply(m.geom_pos[g]), turn.as_matrix(), (0.1, 0.8, 0.2, 0.22))
                if mesh >= 0:
                    scene.geoms[scene.ngeom - 1].dataid = 2 * mesh

    save_video(m, xs, filename, *task.view, decorate=decorate, hold=0)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("tasks", choices=TASKS, nargs="+")
    ap.add_argument("--threads", type=int)
    ap.add_argument("--video", metavar="MP4", help="of the last task")
    ap.add_argument("--follow", action="store_true", help="show the simulated hand that follows the solution")
    ap.add_argument("--save", metavar="NPZ", help="states and joint targets of the last task")
    args = ap.parse_args()
    for name in args.tasks:
        start = time.perf_counter()
        print(name, flush=True)
        task, r = solve(name, args.threads, verbose=True)
        print(f"{name}: {len(r.us) * DT:.1f} s, cost {r.costs[0]:.3f} -> {r.costs[-1]:.3f}, {task.describe(r.xs[-1])}, "
              f"took {time.perf_counter() - start:.0f} s", flush=True)
    if args.follow:
        r, _ = perform(task, r, args.threads, verbose=True)
    if args.save:
        np.savez_compressed(args.save, xs=r.xs, us=r.us, dt=DT)
    if args.video:
        save(task, r, args.video)


if __name__ == "__main__":
    main()
