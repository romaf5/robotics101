"""A scripted expert for the pick-and-place task: waypoints from the simulator's true state, and demonstrations.

The expert has no memory of where it is in the task. Each step it looks at the true state (hand, fingers, cube,
zone) and works out which stage that state belongs to: go above the cube, come down, close, lift, go above the zone,
come down, open. That makes it usable as a teacher from any state a learner wanders into (relabel, for DAgger).
"""
import numpy as np

from r101.envs.tabletop import ACTION_STEP, CUBE_COLOURS, CUBE_SIZE, TASKS, ZONE_COLOURS, PickPlace

__all__ = ["GRASP_HEIGHT", "PLACE_HEIGHT", "APPROACH_HEIGHT", "TRAVEL_HEIGHT", "expert_action", "PickPlaceExpert",
           "relabel", "collect_pick_demos"]

GRASP_HEIGHT = CUBE_SIZE / 2  # hand height for grasping: the finger pads straddle the cube at mid-height
PLACE_HEIGHT = CUBE_SIZE / 2 + 0.006  # hand height for letting go: the cube's underside just above the table
APPROACH_HEIGHT = 0.11  # hand height for arriving above the cube: fingertips 6 cm clear of a cube's top
TRAVEL_HEIGHT = 0.13  # hand height for carrying the cube: its underside 7 cm clear of the other cubes' tops
CLEAR_HEIGHT = CUBE_SIZE + 0.02  # above this hand height the open fingertips are clear of a cube standing on the table
GAIN = 0.3  # fraction of the remaining distance commanded per step; the hand lags its command, so 1 would overshoot
ALIGN_TOL = 0.006  # the hand counts as above a point when it is this close horizontally (m)
HEIGHT_TOL = 0.006  # and as at a height when it is this close vertically (m)
PLACE_TOL = 0.008  # the cube counts as above the zone's centre when it is this close horizontally (m)


def _move(hand, target, speed):
    """Displacement action (3,) towards target: proportional to the distance, at most `speed` on any axis."""
    a = GAIN * (np.asarray(target, dtype=float) - hand) / ACTION_STEP
    biggest = np.abs(a).max()
    return a * (speed / biggest) if biggest > speed else a


def expert_action(env, approach=APPROACH_HEIGHT, offset=(0.0, 0.0), travel=TRAVEL_HEIGHT, speed=1.0):
    """(action (4,), free) for env's current true state; free is True for a move through free space.

    approach and travel are the hand heights for arriving above the cube and for carrying it, offset is a horizontal
    shift of the arrival point that fades out on the way down, and speed scales the largest action component.
    """
    hand, opening = env.hand_position(), env.gripper_opening()
    cube, zone = env.cube_position(env.task[0]), env.zone_xy()
    to_cube, to_zone = cube[:2] - hand[:2], zone - cube[:2]
    between = np.linalg.norm(to_cube) < 0.02 and abs(cube[2] - hand[2]) < 0.02  # the cube is between the fingers
    stay, open_, close = np.zeros(3), -1.0, 1.0

    if env.gripper_closed and between:
        fingers_moving = np.abs(env.data.qvel[7:9]).max() > 0.03
        if opening > 1.5 * CUBE_SIZE or (fingers_moving and hand[2] < GRASP_HEIGHT + HEIGHT_TOL):
            return np.append(stay, close), False  # the fingers are still closing on the cube: wait
        # Holding the cube. Carry it so that the cube (not the hand) ends up above the zone's centre.
        distance = np.linalg.norm(to_zone)
        low = hand[2] < travel - 0.03
        if distance > (0.02 if low else PLACE_TOL):
            if hand[2] < GRASP_HEIGHT + 0.03:  # straight up first: the cube must clear the table and its neighbours
                return np.append(_move(hand, [hand[0], hand[1], travel], speed), close), False
            return np.append(_move(hand, [*(hand[:2] + to_zone), travel], speed), close), True
        if hand[2] > PLACE_HEIGHT + HEIGHT_TOL:  # above the zone: come down
            return np.append(_move(hand, [*(hand[:2] + to_zone), PLACE_HEIGHT], speed), close), False
        return np.append(stay, open_), False  # down: let go

    if env.gripper_closed or opening < 0.07:  # closed on nothing, or still opening: open fully before anything else
        return np.append(stay, open_), False
    placed = np.linalg.norm(to_zone) < 0.03 and cube[2] < CUBE_SIZE / 2 + 0.004
    if placed:  # the cube is in the zone: back off upwards
        return np.append(_move(hand, [hand[0], hand[1], approach], speed), open_), True

    # Picking. Aim above the cube (shifted by offset while high), then straight down onto it.
    high = hand[2] > GRASP_HEIGHT + CLEAR_HEIGHT - 0.005
    fade = np.clip((hand[2] - GRASP_HEIGHT - CLEAR_HEIGHT) / max(approach - GRASP_HEIGHT - CLEAR_HEIGHT, 1e-6), 0.0, 1.0)
    aim = cube[:2] + fade * np.asarray(offset, dtype=float)
    error = np.linalg.norm(aim - hand[:2])
    if error > 0.02:
        if not high:  # low and off to the side: rise before moving sideways, so the fingers do not sweep the table
            return np.append(_move(hand, [hand[0], hand[1], approach], speed), open_), True
        return np.append(_move(hand, [*aim, approach], speed), open_), True
    if hand[2] > GRASP_HEIGHT + HEIGHT_TOL:
        # Nearly above: come down, but only as far as just above the cube's top until the hand is lined up.
        floor = GRASP_HEIGHT if error < ALIGN_TOL else GRASP_HEIGHT + CLEAR_HEIGHT
        return np.append(_move(hand, [*aim, floor], speed), open_), False
    return np.append(stay, close), False  # down, with the cube between the open fingers: close


def relabel(env):
    """The expert's action (4,) for env's current state, whatever policy brought it there (for DAgger)."""
    return expert_action(env)[0]


class PickPlaceExpert:
    """Scripted pick-and-place policy: above the cube, down, close, lift, above the zone, down, open, up.

    With noise > 0 every episode (every reset) draws its own approach height, sideways approach offset, travel
    height and speed, and free-space moves get Gaussian action noise, so that demonstrations vary. Actions stay in
    [-1, 1]. With noise = 0 act(env) equals relabel(env).
    """

    def __init__(self, noise=0.0, seed=0):
        self.noise = float(noise)
        self.rng = np.random.default_rng(seed)
        self.reset()

    def reset(self):
        """Start a new episode: draw this episode's waypoint heights, approach offset and speed."""
        n, u = self.noise, self.rng.uniform
        self.approach = APPROACH_HEIGHT + 0.10 * n * u(-0.67, 1)  # -2 to +3 cm at noise 0.3
        self.travel = TRAVEL_HEIGHT + 0.10 * n * u(-0.5, 1)     # -1.5 to +3 cm
        self.offset = 0.10 * n * u(-1, 1, size=2)               # +-3 cm each way
        self.speed = 1.0 - n * u(0, 1)                          # 0.7 to 1

    def act(self, env):
        """Action (4,) in [-1, 1] for the environment's current true state."""
        action, free = expert_action(env, self.approach, self.offset, self.travel, self.speed)
        if self.noise > 0 and free:
            action[:3] += self.rng.normal(0.0, 0.5 * self.noise, size=3)
        return np.clip(action, -1.0, 1.0)


def collect_pick_demos(n, seed=0, noise=0.3, tasks=TASKS):
    """Demonstrations from n successful expert episodes, as a dict of arrays.

    "state" (M, 15) float32 and "action" (M, 4) float32 hold every step of every kept episode; "episode" (M,) and
    "step" (M,) say which episode and step each row is. Per episode: "task" (n, 2) the cube and zone as indices
    into CUBE_COLOURS and ZONE_COLOURS, "seed" (n,) and "layout" (n, 5, 3). PickPlace().reset(seed=seed[e],
    task=...) followed by the stored actions replays episode e exactly. Episodes cycle through `tasks`; failed
    ones are dropped, and "attempted" and "successful" count the episodes run and kept.
    """
    tasks = [tuple(task) for task in tasks]
    env = PickPlace()
    seeds = np.random.default_rng(seed)
    out = {key: [] for key in ("state", "action", "episode", "step", "task", "seed", "layout")}
    attempted = 0
    while len(out["seed"]) < n:
        if attempted >= 3 * n + 10:
            raise RuntimeError(f"the expert succeeded in only {len(out['seed'])} of {attempted} episodes")
        episode_seed = int(seeds.integers(2**31 - 1))
        task = tasks[attempted % len(tasks)]
        attempted += 1
        obs = env.reset(seed=episode_seed, task=task)
        expert = PickPlaceExpert(noise=noise, seed=episode_seed)
        states, actions, done = [], [], False
        while not done:
            action = expert.act(env).astype(np.float32)
            states.append(obs["state"])
            actions.append(action)
            obs, _, done, info = env.step(action)
        if not info["success"]:
            continue
        e = len(out["seed"])
        out["state"] += states
        out["action"] += actions
        out["episode"] += [e] * len(states)
        out["step"] += list(range(len(states)))
        out["task"].append([CUBE_COLOURS.index(task[0]), ZONE_COLOURS.index(task[1])])
        out["seed"].append(episode_seed)
        out["layout"].append(env.layout.copy())
    demos = {"state": np.array(out["state"], dtype=np.float32), "action": np.array(out["action"], dtype=np.float32),
             "episode": np.array(out["episode"], dtype=np.int64), "step": np.array(out["step"], dtype=np.int64),
             "task": np.array(out["task"], dtype=np.int64), "seed": np.array(out["seed"], dtype=np.int64),
             "layout": np.array(out["layout"], dtype=np.float64)}
    demos["attempted"], demos["successful"] = np.int64(attempted), np.int64(n)
    return demos
