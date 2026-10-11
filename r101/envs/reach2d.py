"""A point reaching up the unit square round a disc: one shared stem, then a late, sharp fork to the left or right.

The expert climbs a stem whose wobble is independent of the side it will take, so nothing in the observation
hints at the side until the fork, where it turns sharply (60 degrees) to its side. A closed-loop policy
re-decides at every step and gets through, but a plan made on the stem (a chunk of 16 actions) averages the two
turns into "keep going up", and the obstacle sits low enough that this plan runs into it before it ends.

Constants: START (0.5, 0.08) jittered by +-0.03; GOAL (0.5, 0.94), reached within 0.04; OBSTACLE centre
(0.5, 0.55), radius 0.14 (bottom at 0.41); fork at y = 0.28, reached 0.425 / pace s after the start, pace within
4% of 1, so always at step 9 (the decision is action 8) of a 38-42-step episode; turn 60 degrees; cruise 0.95
after the fork; max_steps 80; dt 0.05.
"""
# ---------------------------------------------------------------------------------------------------------------
# The agent is a point at p = (x, y) in the unit square. An action is a velocity a, clipped to |a| <= 1, held for
# dt:  p <- p + dt a  (so at most 0.05 per step). It must not touch the disc OBSTACLE = (centre x, centre y,
# radius) or leave the square, and succeeds when it comes within GOAL_TOL of GOAL. The observation is
# [x, y, goal_x, goal_y].
#
# The expert's path is two Bezier curves B(t) = sum_k C(n, k) t^k (1 - t)^(n - k) Q_k, one after the other:
#   the stem, from the start to a fork point at height FORK, leaving the start and arriving at the fork heading
#     straight up; the fork's x and a sideways nudge of the stem's middle control point are random but drawn
#     before, and independently of, the side, so stems cross and a stem says nothing about where it will go;
#   the branch, which leaves the fork at TURN degrees from vertical towards the chosen side (side = -1: left,
#     +1: right), swings out through three via points SWING beside the obstacle's centre and comes back to the
#     goal heading straight up.
# The kink at the fork is the decision: the two sides' actions there differ by 2 * CRUISE * sin(TURN) sideways,
# while their mean, CRUISE * cos(TURN) = 0.475 straight up, is close to the stem's own speed (about 0.47). The
# expert takes STEM_TIME / pace to reach the fork, whatever its start's jitter, so the decision always falls at
# the same step; then it walks the branch at pace * CRUISE (each demonstrator's speed scaled by their own pace)
# and homes in on the goal, slowing in proportion to the distance left over the last HOMING units.
# ---------------------------------------------------------------------------------------------------------------
from math import comb

import numpy as np

__all__ = ["START", "GOAL", "OBSTACLE", "GOAL_TOL", "FORK", "CLEARANCE", "MAX_STEPS", "Reach2D", "expert_path",
           "collect_reach_demos", "rollout", "draw", "draw_paths"]

START = np.array([0.5, 0.08])
GOAL = np.array([0.5, 0.94])
OBSTACLE = np.array([0.5, 0.55, 0.14])  # centre x, centre y, radius
GOAL_TOL = 0.04  # success radius round the goal
START_JITTER = 0.03  # each start coordinate is drawn from START +- this
DT = 0.05  # the default time step; the expert's actions assume it
MAX_STEPS = 80  # the default episode limit
FORK = 0.28  # height at which the expert's stem ends and it turns to its side
TURN = 60.0  # degrees from vertical of the expert's heading as it leaves the fork
STEM_TIME = 0.425  # the expert's time from the start to the fork at pace 1 (seconds), whatever the start's jitter
PACE = 0.04  # each demonstrator's pace (speed factor) is drawn from 1 +- PACE; the fork then falls at step 9
CRUISE = 0.95  # the expert's speed after the fork at pace 1 (at most 0.988 with PACE, so never clipped)
HOMING = 0.45  # over the last HOMING units of its path the expert's speed is proportional to the distance left
SWING = 0.40  # sideways distance of the via points from the obstacle's centre
CLEARANCE = 0.105  # how far beyond the obstacle's edge the wobble-free expert path passes at its closest

def _segment_distance(p, q, c):
    """Distance from the point c to the segment from p to q."""
    d = q - p
    t = np.clip(np.dot(c - p, d) / np.dot(d, d), 0.0, 1.0) if np.dot(d, d) > 0 else 0.0
    return np.linalg.norm(p + t * d - c)


class Reach2D:
    """Point agent, velocity actions, a disc to pass on the left or the right; ends on success, collision or time."""

    def __init__(self, max_steps=MAX_STEPS, dt=DT, seed=0):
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
    """(T, 2) positions, one per time step of DT, from start (default START) up the stem, round the side, to GOAL."""
    start = START if start is None else np.asarray(start, dtype=float)
    noise = lambda *shape: np.clip(rng.normal(0.0, wobble, shape), -2 * wobble, 2 * wobble)  # bounded hand wobble
    fork = np.array([0.5 + noise() / 2, FORK])  # drawn before, and independently of, the side
    lift = np.array([0.0, (FORK - start[1]) / 3])
    middle = (start + fork) / 2 + [noise(), 0.0]  # a sideways nudge mid-stem; both ends stay vertical
    stem = _bezier(np.array([start, start + lift, middle, fork - lift, fork]))
    turn = np.radians(TURN)
    heading = np.array([side * np.sin(turn), np.cos(turn)])
    via = OBSTACLE[:2] + np.array([[side * SWING, -0.15], [side * SWING, 0.0], [side * SWING, 0.15]]) + noise(3, 2)
    branch = _bezier(np.vstack([fork, fork + 0.15 * heading, via, GOAL - [0.0, 0.15], GOAL]))
    curve = np.vstack([stem, branch[1:]])
    arc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(curve, axis=0), axis=1))])
    at_fork, pace, s = arc[len(stem) - 1], rng.uniform(1 - PACE, 1 + PACE), [0.0]  # each demonstrator's own pace
    while s[-1] < arc[-1]:
        speed = pace * (at_fork / STEM_TIME if s[-1] < at_fork else CRUISE)  # the stem takes STEM_TIME / pace
        homing = np.clip((arc[-1] - s[-1]) / HOMING, 0.2, 1.0)  # below 1 only in the last HOMING units
        s.append(min(arc[-1], s[-1] + DT * speed * homing))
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
    env = Reach2D(max_steps=MAX_STEPS, seed=seed)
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
