"""A point reaching from the bottom of the unit square to the top, round a disc it may pass on either side."""
# ---------------------------------------------------------------------------------------------------------------
# The agent is a point at p = (x, y) in the unit square. An action is a velocity a, clipped to |a| <= 1, held for
# dt:  p <- p + dt a  (so at most 0.05 per step). It must not touch the disc OBSTACLE = (centre x, centre y,
# radius) or leave the square, and succeeds when it comes within GOAL_TOL of GOAL. The observation is
# [x, y, goal_x, goal_y].
#
# There are two equally good ways round the disc. The expert picks one (side = -1: left, +1: right) and draws a
# Bezier curve B(t) = sum_k C(n, k) t^k (1 - t)^(n - k) Q_k from the start to the goal. Its control points Q_k
# are the start, a point straight above it, three via points well out to the chosen side of the obstacle, a
# point straight below the goal and the goal, so the curve leaves heading straight up, swings out and comes back
# in heading straight up; it never reaches its control points, and SWING is set so that it passes the obstacle
# CLEARANCE beyond its edge. A little noise on the via points (wobble) makes demonstrations a tube rather than a
# single line. The expert walks along the curve at a constant pace (each demonstrator has their own, within 10%
# of CRUISE) until it homes in on the goal, slowing in proportion to the distance left, so its last steps are
# small. The two sides are mirror images in distribution: averaging a left and a right demonstration cancels the
# sideways motion and leaves "go straight up", which runs into the obstacle.
# ---------------------------------------------------------------------------------------------------------------
from math import comb

import numpy as np

__all__ = ["START", "GOAL", "OBSTACLE", "GOAL_TOL", "CLEARANCE", "Reach2D", "expert_path",
           "collect_reach_demos", "rollout", "draw", "draw_paths"]

START = np.array([0.5, 0.1])
GOAL = np.array([0.5, 0.9])
OBSTACLE = np.array([0.5, 0.5, 0.15])  # centre x, centre y, radius
GOAL_TOL = 0.04  # success radius round the goal
START_JITTER = 0.03  # each start coordinate is drawn from START +- this
DT = 0.05  # the default time step; the expert's actions assume it
CLEARANCE = 0.12  # how far beyond the obstacle's edge the expert's (wobble-free) path passes at its closest
SWING = 0.42  # sideways distance of the via points from the obstacle's centre (gives that clearance)
CRUISE = 0.57  # the expert's typical cruising speed (units per second, about 0.029 per step)
HOMING = 0.35  # over the last HOMING units of its path the expert's speed is proportional to the distance left


def _segment_distance(p, q, c):
    """Distance from the point c to the segment from p to q."""
    d = q - p
    t = np.clip(np.dot(c - p, d) / np.dot(d, d), 0.0, 1.0) if np.dot(d, d) > 0 else 0.0
    return np.linalg.norm(p + t * d - c)


class Reach2D:
    """Point agent, velocity actions, a disc to pass on the left or the right; ends on success, collision or time."""

    def __init__(self, max_steps=80, dt=DT, seed=0):
        self.max_steps, self.dt = max_steps, dt
        self.rng = np.random.default_rng(seed)
        self.reset(start=START)  # a valid state without drawing from rng; call reset() to start an episode

    def _obs(self):
        """The observation [x, y, goal_x, goal_y]."""
        return np.concatenate([self.pos, GOAL])

    def reset(self, seed=None, start=None):
        """Start a new episode near START (or exactly at start); returns the observation [x, y, goal_x, goal_y]."""
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        if start is None:
            start = START + self.rng.uniform(-START_JITTER, START_JITTER, 2)
        self.pos = np.array(start, dtype=float)
        self.t, self.side, self.success, self.collided = 0, 0, False, False
        return self._obs()

    def step(self, action):
        """Move by dt * action (norm clipped to 1); returns (obs, reward, done, info)."""
        a = np.nan_to_num(np.asarray(action, dtype=float).reshape(2), nan=0.0, posinf=0.0, neginf=0.0)
        a = a / max(1.0, np.linalg.norm(a))  # clip to unit norm, keeping the direction
        old, self.pos = self.pos, self.pos + self.dt * a
        self.t += 1
        centre, radius = OBSTACLE[:2], OBSTACLE[2]
        outside = np.any(self.pos < 0.0) or np.any(self.pos > 1.0)
        self.collided = bool(outside or _segment_distance(old, self.pos, centre) < radius)
        if not self.collided and self.side == 0 and self.pos[1] >= centre[1]:  # first time level with the centre
            self.side = 1 if self.pos[0] > centre[0] else -1
        self.success = bool(not self.collided and np.linalg.norm(self.pos - GOAL) < GOAL_TOL)
        reward = 1.0 if self.success else -1.0 if self.collided else 0.0
        done = self.success or self.collided or self.t >= self.max_steps
        return self._obs(), reward, done, {"success": self.success, "collided": self.collided, "side": self.side}


def _bezier(control, n=2000):
    """(n, 2) points of the Bezier curve with the given (K, 2) control points, at evenly spaced t in [0, 1]."""
    t, k = np.linspace(0.0, 1.0, n)[:, None], len(control) - 1
    return sum(comb(k, i) * t**i * (1 - t) ** (k - i) * control[i] for i in range(k + 1))


def expert_path(side, rng, wobble=0.02, start=None):
    """(T, 2) positions, one per time step of DT, from start (default START) round the given side to GOAL."""
    start = START if start is None else np.asarray(start, dtype=float)
    lift = np.array([0.0, 0.2])  # the handles straight above the start and below the goal
    via = OBSTACLE[:2] + np.array([[side * SWING, -0.2], [side * SWING, 0.0], [side * SWING, 0.2]])
    via = via + np.clip(rng.normal(0.0, wobble, via.shape), -2 * wobble, 2 * wobble)  # bounded hand wobble
    curve = _bezier(np.vstack([start, start + lift, via, GOAL - lift, GOAL]))
    arc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(curve, axis=0), axis=1))])
    speed, s = CRUISE * rng.uniform(0.9, 1.1), [0.0]  # each demonstrator moves at their own pace
    while s[-1] < arc[-1]:
        homing = (arc[-1] - s[-1]) / HOMING  # below 1 only in the last HOMING units
        s.append(min(arc[-1], s[-1] + DT * speed * np.clip(homing, 0.2, 1.0)))  # never below a fifth of the pace
    return np.column_stack([np.interp(s, arc, curve[:, 0]), np.interp(s, arc, curve[:, 1])])


def collect_reach_demos(n, seed=0, sides=(-1, 1), wobble=0.02):
    """n expert episodes cycling through sides (shuffled): per-step "obs", "action", "episode"; per-episode "side"."""
    env_seed, expert_seed = np.random.SeedSequence(seed).spawn(2)
    env, rng = Reach2D(seed=env_seed), np.random.default_rng(expert_seed)
    episode_sides = rng.permutation(np.resize(np.asarray(sides, dtype=int), n))
    obs_log, action_log, episode_log = [], [], []
    for e, side in enumerate(episode_sides):
        obs = env.reset()
        actions = np.diff(expert_path(side, rng, wobble, start=obs[:2]), axis=0) / env.dt
        for a in actions:
            obs_log.append(obs); action_log.append(a); episode_log.append(e)
            obs, _, done, info = env.step(a)
            if done:
                break
        if not info["success"]:
            raise RuntimeError(f"expert episode {e} failed: {info}")
    return {"obs": np.array(obs_log), "action": np.array(action_log), "episode": np.array(episode_log),
            "side": episode_sides}


def rollout(policy_fn, episodes, seed=0):
    """Run policy_fn(obs) -> action for some episodes; rates of success, collision and timeout, sides and paths."""
    env = Reach2D(seed=seed)
    success, collision, sides, paths = [], [], [], []
    for _ in range(episodes):
        obs = env.reset()
        if hasattr(policy_fn, "reset"):
            policy_fn.reset()
        path, done = [obs[:2]], False
        while not done:
            obs, _, done, info = env.step(policy_fn(obs.copy()))
            path.append(obs[:2])
        success.append(info["success"]); collision.append(info["collided"])
        sides.append(info["side"]); paths.append(np.array(path))
    success, collision = np.array(success), np.array(collision)
    return {"success": success.mean(), "collision": collision.mean(), "timeout": 1.0 - (success | collision).mean(),
            "sides": np.array(sides), "paths": paths}


def draw(ax):
    """Draw the square, the obstacle, the start region and the goal region in neutral greys."""
    from matplotlib.patches import Circle, Rectangle
    ax.add_patch(Rectangle((0.0, 0.0), 1.0, 1.0, fill=False, ec="0.4", lw=1.2))
    ax.add_patch(Circle(OBSTACLE[:2], OBSTACLE[2], fc="0.8", ec="0.45", lw=1.0, zorder=3))
    ax.add_patch(Rectangle(START - START_JITTER, 2 * START_JITTER, 2 * START_JITTER, fc="0.88", ec="0.5", lw=0.8))
    ax.add_patch(Circle(GOAL, GOAL_TOL, fc="0.88", ec="0.5", lw=0.8))
    ax.set_xlim(-0.02, 1.02); ax.set_ylim(-0.02, 1.02); ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)


def draw_paths(ax, paths, **kw):
    """Overlay (T, 2) paths as thin lines; keyword arguments go to plot (a label goes on the first path only)."""
    kw = {"lw": 1.0, "alpha": 0.7, "zorder": 2, **kw}
    label = kw.pop("label", None)
    return [ax.plot(p[:, 0], p[:, 1], label=label if i == 0 else None, **kw)[0] for i, p in enumerate(paths)]
