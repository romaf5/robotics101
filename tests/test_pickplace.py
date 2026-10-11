import itertools

import numpy as np
import pytest

from r101.envs.tabletop import (ACTION_STEP, CUBE_SIZE, LAYOUT_HIGH, LAYOUT_LOW, LEASH, PROPRIO, STATE_DIM, TASKS,
                                WORKSPACE_HIGH, WORKSPACE_LOW, ZONE_RADIUS, PickPlace, instruction)
from r101.expert import PickPlaceExpert, collect_pick_demos, relabel

# rows: red, green, blue cube (x, y, yaw), then yellow, purple zone (x, y, 0)
LAYOUT = np.array([[0.50, 0.00, 0.0], [0.45, -0.20, 0.3], [0.60, 0.20, 0.6], [0.62, -0.12, 0.0], [0.42, 0.18, 0.0]])
RED_YELLOW = ("red", "yellow")


def drive(env, target, grip, steps=60, gain=0.3, tol=0.003):
    """Step towards a hand position with a proportional action until the hand has settled there; last result."""
    out = None
    for _ in range(steps):
        error = np.asarray(target) - env.hand_position()
        out = env.step(np.append(np.clip(gain * error / ACTION_STEP, -1, 1), grip))
        if np.linalg.norm(error) < tol and np.linalg.norm(env.hand_target - env.hand_position()) < tol:
            break
    return out


def grasp_red(env, lift=0.10):
    """Pick the red cube of LAYOUT up by hand-written actions and lift it; returns the env."""
    env.reset(task=RED_YELLOW, layout=LAYOUT)
    x, y = LAYOUT[0, :2]
    drive(env, [x, y, 0.12], -1)
    drive(env, [x, y, CUBE_SIZE / 2], -1)
    for _ in range(6):
        env.step([0, 0, 0, 1])
    drive(env, [x, y, CUBE_SIZE / 2 + lift], 1)
    return env


def run_expert(env, expert, seed, task=None):
    obs = env.reset(seed=seed, task=task)
    expert.reset()
    for _ in range(env.max_steps + 5):  # the environment must end the episode by itself
        obs, reward, done, info = env.step(expert.act(env))
        if done:
            return info
    raise AssertionError("the episode did not end")


def test_tasks_instruction_and_observation():
    assert len(TASKS) == 6 and set(TASKS) == set(itertools.product(("red", "green", "blue"), ("yellow", "purple")))
    assert instruction(("green", "purple")) == "put the green cube in the purple zone"
    env = PickPlace()
    obs = env.reset(task=("green", "purple"), layout=LAYOUT)
    s = obs["state"]
    assert STATE_DIM == 15 and s.shape == (15,) and s.dtype == np.float32 and PROPRIO == slice(0, 4)
    assert obs["task"] == ("green", "purple") and obs["instruction"] == "put the green cube in the purple zone"
    assert "image" not in obs
    assert np.allclose(s[0:3], env.hand_position(), atol=1e-6) and s[3] == pytest.approx(0.08, abs=0.003)
    assert np.allclose(s[4:7], [0.45, -0.20, CUBE_SIZE / 2], atol=2e-3) and np.allclose(s[7:9], [0.42, 0.18])
    assert np.allclose(s[9:15], [0.50, 0.00, CUBE_SIZE / 2, 0.60, 0.20, CUBE_SIZE / 2], atol=2e-3)  # red, then blue
    with pytest.raises(ValueError, match="unknown task"):
        env.reset(task=("red", "pink"))


def test_hand_follows_a_straight_line_within_5_mm():
    env = PickPlace()
    env.reset(layout=LAYOUT)
    start = env.hand_position()
    assert np.allclose(start, env.hand_target, atol=1e-3)
    off_line = []
    for _ in range(25):  # 25 steps of 1 cm: 0.2 m/s along +x and down
        env.step([0.5, 0.0, -0.5, 0.0])
        moved = env.hand_position() - start
        direction = np.array([1.0, 0.0, -1.0]) / np.sqrt(2)
        off_line.append(np.linalg.norm(moved - (moved @ direction) * direction))
    for _ in range(10):
        env.step(np.zeros(4))
    assert max(off_line) < 0.005
    assert np.allclose(env.hand_target, start + [0.25, 0.0, -0.25], atol=1e-9)
    assert np.linalg.norm(env.hand_position() - env.hand_target) < 0.005  # no gravity sag left once it has arrived


def test_commanded_position_stays_in_the_workspace_box():
    env = PickPlace(max_steps=400)
    env.reset(layout=LAYOUT)
    for action in ([1, 1, 1, 0], [-1, -1, -1, 0], [1, -1, -1, 0]):
        for _ in range(200):
            obs, *_ = env.step(action)
            assert np.all(env.hand_target >= WORKSPACE_LOW) and np.all(env.hand_target <= WORKSPACE_HIGH)
            assert np.linalg.norm(env.hand_target - env.hand_position()) < LEASH + 0.01  # no run-away command
            assert np.all(np.isfinite(obs["state"]))
    # the far top corner is beyond the arm's reach: the command waits near the hand instead of going there
    assert np.allclose(env.hand_target[2], WORKSPACE_LOW[2]) and env.hand_position()[2] > 0.0
    env.reset(layout=LAYOUT)
    for _ in range(60):
        env.step([-1, -1, -1, 0])
    assert np.allclose(env.hand_target, WORKSPACE_LOW) and np.linalg.norm(env.hand_position() - WORKSPACE_LOW) < 0.01


def test_huge_actions_are_clipped():
    a, b = PickPlace(), PickPlace()
    a.reset(layout=LAYOUT), b.reset(layout=LAYOUT)
    for _ in range(10):
        oa, *_ = a.step([100.0, -100.0, -100.0, 100.0])
        ob, *_ = b.step([1.0, -1.0, -1.0, 1.0])
    assert np.array_equal(oa["state"], ob["state"]) and np.all(np.isfinite(oa["state"]))
    assert np.allclose(a.hand_target - a.reset(layout=LAYOUT)["state"][:3], 0, atol=10 * ACTION_STEP + 1e-3)
    a.step([np.nan, np.inf, -np.inf, np.nan])  # not-a-number becomes "do nothing"; infinities clip like big numbers
    assert np.all(np.isfinite(a.hand_target)) and np.all(np.isfinite(a.data.qpos))


def test_grasped_cube_survives_a_lift_and_two_seconds():
    env = grasp_red(PickPlace(), lift=0.10)
    assert env.cube_position("red")[2] > CUBE_SIZE / 2 + 0.09
    heights = []
    for _ in range(40):  # 2 s at 20 Hz
        env.step([0, 0, 0, 1])
        heights.append(env.cube_position("red")[2])
    assert min(heights) > CUBE_SIZE / 2 + 0.09 and abs(heights[-1] - heights[0]) < 0.002  # held, not creeping
    assert np.linalg.norm(env.cube_position("red") - env.hand_position()) < 0.01


def test_grasped_cube_survives_a_fast_lateral_move():
    env = grasp_red(PickPlace(), lift=0.10)
    for sign in (1, -1, 1):
        for _ in range(12):  # full speed, 0.4 m/s, reversing twice
            env.step([0.5 * sign, sign, 0, 1])
    for _ in range(10):
        env.step([0, 0, 0, 1])
    assert np.linalg.norm(env.cube_position("red") - env.hand_position()) < 0.01


@pytest.mark.parametrize("yaw_deg", [0, 15, 30, 45, 60, 75])
def test_grasp_works_for_every_yaw(yaw_deg):
    layout = LAYOUT.copy()
    layout[0, 2] = np.radians(yaw_deg)
    env = PickPlace()
    env.reset(task=RED_YELLOW, layout=layout)
    x, y = layout[0, :2]
    drive(env, [x, y, 0.12], -1)
    drive(env, [x, y, CUBE_SIZE / 2], -1)
    for _ in range(6):
        env.step([0, 0, 0, 1])
    drive(env, [x, y, 0.12], 1)
    for _ in range(20):
        env.step([0, 0, 0, 1])
    assert np.linalg.norm(env.cube_position("red") - env.hand_position()) < 0.01


def test_random_layouts_respect_the_spacing_rule():
    env = PickPlace()
    seen = set()
    for seed in range(100):
        obs = env.reset(seed=seed)
        seen.add(obs["task"])
        layout = env.layout
        xy = layout[:, :2]
        assert layout.shape == (5, 3) and np.all(xy >= LAYOUT_LOW) and np.all(xy <= LAYOUT_HIGH)
        for i, j in itertools.combinations(range(5), 2):
            assert np.linalg.norm(xy[i] - xy[j]) >= 0.08
        for cube, zone in itertools.product(range(3), (3, 4)):  # no cube touches a zone disc at the start
            assert np.linalg.norm(xy[cube] - xy[zone]) >= ZONE_RADIUS + CUBE_SIZE / 2 * np.sqrt(2)
        for i, colour in enumerate(("red", "green", "blue")):
            assert np.allclose(env.cube_position(colour)[:2], xy[i], atol=1e-3)
        assert not env.is_success()
    assert seen == set(TASKS)
    assert np.ptp([PickPlace().reset(seed=s)["state"][4] for s in range(20)]) > 0.1  # layouts do vary


def test_reset_is_reproducible():
    a, b = PickPlace(seed=3), PickPlace(seed=3)
    assert np.array_equal(a.reset()["state"], b.reset()["state"])  # the constructor's seed drives unseeded resets
    assert not np.array_equal(a.reset()["state"], a.reset()["state"])
    first = a.reset(seed=11)
    a.step([1, 0, -1, 1])
    again = a.reset(seed=11)
    other = b.reset(seed=11)
    assert first["task"] == again["task"] == other["task"]
    assert np.array_equal(first["state"], again["state"]) and np.array_equal(first["state"], other["state"])
    assert np.array_equal(a.layout, b.layout)
    fixed = a.reset(seed=5, task=("blue", "yellow"), layout=LAYOUT)
    assert fixed["task"] == ("blue", "yellow") and np.array_equal(a.layout, LAYOUT)


def test_snapshot_and_restore_reproduce_the_next_20_states():
    env = PickPlace()
    env.reset(seed=4)
    rng = np.random.default_rng(0)
    for _ in range(15):
        env.step(rng.uniform(-1, 1, 4))
    snap = env.snapshot()
    actions = rng.uniform(-1, 1, (20, 4))
    first = [env.step(a) for a in actions]
    other = PickPlace()  # a snapshot carries everything: it restores into a fresh environment too
    for e in (env, other):
        e.restore(snap)
        assert e.steps == 15
        again = [e.step(a) for a in actions]
        for (o1, r1, d1, i1), (o2, r2, d2, i2) in zip(first, again):
            assert np.array_equal(o1["state"], o2["state"]) and o1["task"] == o2["task"]
            assert (r1, d1, i1) == (r2, d2, i2)
        assert np.array_equal(e.hand_target, env.hand_target) and np.array_equal(e.layout, env.layout)


def test_cube_pushed_off_the_table_ends_the_episode():
    layout = LAYOUT.copy()
    layout[0] = [0.50, 0.33, 0.0]  # red cube near the +y edge of the table
    layout[2] = [0.62, 0.05, 0.6]
    env = PickPlace()
    env.reset(task=RED_YELLOW, layout=layout)
    drive(env, [0.50, 0.20, 0.12], -1)
    drive(env, [0.50, 0.20, 0.016], -1)
    for _ in range(60):  # sweep the open gripper along +y: its outer finger shoves the cube over the edge
        obs, reward, done, info = env.step([0, 1, 0, -1])
        if done:
            break
    assert done and info == {"success": False, "reason": "cube left the table"} and reward == 0.0
    assert env.steps < env.max_steps


def test_a_policy_that_never_moves_ends_at_the_step_limit():
    env = PickPlace(max_steps=50)
    env.reset(seed=0)
    for k in range(50):
        obs, reward, done, info = env.step(np.zeros(4))
        assert reward == 0.0 and done == (k == 49)
    assert info == {"success": False, "reason": "time limit"}


def test_success_only_after_release_and_reward_once():
    env = grasp_red(PickPlace(), lift=0.08)
    zx, zy = LAYOUT[3, :2]
    out = drive(env, [zx, zy, CUBE_SIZE / 2 + 0.08], 1)
    out = drive(env, [zx, zy, CUBE_SIZE / 2 + 0.004], 1)
    for _ in range(10):  # the cube sits in the zone but is still held
        out = env.step([0, 0, 0, 1])
    obs, reward, done, info = out
    assert np.linalg.norm(obs["state"][4:6] - [zx, zy]) < 0.02
    assert not done and reward == 0.0 and info == {"success": False, "reason": ""} and not env.is_success()
    rewards = []
    for _ in range(10):
        obs, reward, done, info = env.step([0, 0, 0, -1])
        rewards.append(reward)
        if done:
            break
    assert done and info == {"success": True, "reason": "success"} and rewards[-1] == 1.0 and sum(rewards) == 1.0
    obs, reward, done, info = env.step([0, 0, 1, -1])  # stepping on after the end is harmless and pays nothing
    assert done and reward == 0.0 and info["success"]


def test_agent_image_shape_and_cube_size():
    env = PickPlace(image_size=96)
    (x0, y0), (x1, y1) = LAYOUT_LOW, LAYOUT_HIGH
    for corners in ([(x0, y0), (x1, y1), (x0, y1)], [(x1, y0), (x0, y1), (x1, y1)]):
        layout = np.array([[*corners[0], 0.0], [*corners[1], 0.0], [*corners[2], 0.0],
                           [0.45, 0.0, 0.0], [0.61, 0.0, 0.0]])
        img = env.reset(layout=layout)["image"]
        assert img.shape == (96, 96, 3) and img.dtype == np.uint8
        r, g, b = (img[..., i].astype(int) for i in range(3))
        masks = {"red": (r > 120) & (g < 90) & (b < 90), "green": (g > 120) & (r < 90) & (b < 90),
                 "blue": (b > 120) & (r < 90) & (g < 90), "yellow": (r > 150) & (g > 120) & (b < 90),
                 "purple": (r > 80) & (b > 100) & (g < 80) & (r < 200)}
        for colour in ("red", "green", "blue"):
            assert masks[colour].any(axis=0).sum() >= 9, colour  # columns the cube covers
        for colour in ("yellow", "purple"):
            assert masks[colour].sum() > 100, colour
    assert env.render("front", 160, 120).shape == (120, 160, 3) and env.render("overhead", 64, 48).shape == (48, 64, 3)
    assert np.array_equal(env.render("agent", 96, 96), img)
    not_table = lambda im: (np.abs(im.astype(int) - im[0, 0].astype(int)).max(axis=2) > 30).sum()  # noqa: E731
    objects_only = not_table(env.render("agent", 96, 96))  # the arm at PANDA_HOME is out of this view
    env = grasp_red(PickPlace(image_size=96), lift=0.08)
    assert not_table(env.render("agent", 96, 96)) > objects_only + 300  # the gripper is in view while it works


def test_expert_smoke_and_actions_are_valid():
    env = PickPlace()
    for seed, noise in ((0, 0.0), (1, 0.3), (2, 0.3)):
        env.reset(seed=seed)
        expert = PickPlaceExpert(noise=noise, seed=seed)
        expert.reset()
        for _ in range(env.max_steps):
            action = expert.act(env)
            assert action.shape == (4,) and np.all(np.abs(action) <= 1.0)
            if noise == 0.0:
                assert np.array_equal(action, relabel(env))  # the noise-free expert is the relabelling function
            obs, reward, done, info = env.step(action)
            if done:
                break
        assert info["success"], (seed, noise, info)
        assert env.steps < 150


def test_relabel_recovers_after_a_stretch_of_random_actions():
    env = PickPlace(max_steps=300)
    env.reset(seed=5)
    rng = np.random.default_rng(0)
    for k in range(300):
        action = rng.uniform(-1, 1, 4) if 30 <= k < 40 else relabel(env)  # ten wild steps while it carries the cube
        obs, reward, done, info = env.step(action)
        if done:
            break
    assert info["success"] and k > 40


def test_collect_pick_demos_arrays_and_exact_replay():
    demos = collect_pick_demos(4, seed=7, noise=0.3)
    E, M = 4, len(demos["state"])
    assert demos["state"].shape == (M, STATE_DIM) and demos["state"].dtype == np.float32
    assert demos["action"].shape == (M, 4) and demos["action"].dtype == np.float32
    assert np.abs(demos["action"]).max() <= 1.0
    assert demos["episode"].shape == (M,) and demos["step"].shape == (M,) and set(demos["episode"]) == set(range(E))
    assert demos["task"].shape == (E, 2) and demos["seed"].shape == (E,) and demos["layout"].shape == (E, 5, 3)
    assert int(demos["attempted"]) >= E and int(demos["successful"]) == E
    env = PickPlace()
    for e in range(E):
        task = (("red", "green", "blue")[demos["task"][e, 0]], ("yellow", "purple")[demos["task"][e, 1]])
        obs = env.reset(seed=int(demos["seed"][e]), task=task)
        assert np.array_equal(env.layout, demos["layout"][e])
        rows = np.flatnonzero(demos["episode"] == e)
        assert np.array_equal(demos["step"][rows], np.arange(len(rows)))
        for row in rows:
            assert np.array_equal(obs["state"], demos["state"][row])
            obs, reward, done, info = env.step(demos["action"][row])
        assert done and info["success"]
    only = collect_pick_demos(2, seed=1, noise=0.0, tasks=[("blue", "purple")])
    assert np.array_equal(only["task"], [[2, 1], [2, 1]])


@pytest.mark.slow
@pytest.mark.parametrize("noise, needed", [(0.0, 95), (0.3, 90)])
def test_expert_success_rate_over_100_episodes(noise, needed):
    env = PickPlace()
    expert = PickPlaceExpert(noise=noise, seed=0)
    wins = {task: [] for task in TASKS}
    for k in range(100):
        task = TASKS[k % 6]
        wins[task].append(run_expert(env, expert, seed=1000 + k, task=task)["success"])
    assert sum(sum(w) for w in wins.values()) >= needed
    assert all(np.mean(w) >= 0.8 for w in wins.values()), wins  # no single task is the weak one
