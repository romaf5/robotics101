import numpy as np
from r101.envs.reach2d import *

C, R = np.array(OBSTACLE[:2]), OBSTACLE[2]

def episodes(demos):
    """Per-episode (obs, action, side) slices of a demonstration dict."""
    return [(demos["obs"][demos["episode"] == e], demos["action"][demos["episode"] == e], demos["side"][e])
            for e in range(len(demos["side"]))]

class OpenLoopExpert:
    """Plans an expert path from the first observation of each episode, then replays its actions blind."""
    def __init__(self, side, seed=0):
        self.side, self.rng, self.actions = side, np.random.default_rng(seed), None
    def reset(self):
        self.actions, self.t = None, 0
    def __call__(self, obs):
        if self.actions is None:
            self.actions = np.diff(expert_path(self.side, self.rng, start=obs[:2]), axis=0) / 0.05
        a = self.actions[min(self.t, len(self.actions) - 1)]; self.t += 1
        return a

def test_expert_demos_succeed_replay_open_loop_and_split_in_the_requested_proportion():
    demos = collect_reach_demos(20, seed=3)
    assert demos["obs"].shape[1] == 4 and demos["action"].shape == (len(demos["obs"]), 2)
    assert (demos["side"] == -1).sum() == 10 and (demos["side"] == 1).sum() == 10
    env = Reach2D()
    for obs, act, side in episodes(demos):
        assert 40 <= len(act) <= 60
        o = env.reset(start=obs[0, :2]); assert np.allclose(o, obs[0])
        for t, a in enumerate(act):                                       # open-loop replay reproduces the recorded path
            assert np.allclose(o, obs[t], atol=1e-12)
            o, _, done, info = env.step(a)
            assert done == (t == len(act) - 1)
        assert info["success"] and not info["collided"] and info["side"] == side
    assert np.bincount(collect_reach_demos(9, sides=(-1, -1, 1))["side"] + 1, minlength=3).tolist() == [6, 0, 3]
    assert set(collect_reach_demos(4, sides=(1,))["side"]) == {1}

def test_averaging_a_left_and_a_right_demo_drives_into_the_obstacle():
    eps = episodes(collect_reach_demos(12, seed=0))
    left, right = [e for e in eps if e[2] == -1], [e for e in eps if e[2] == 1]
    for (obs_a, act_a, _), (obs_b, act_b, _) in [(a, b) for a in left for b in right]:   # every left-right pair
        n = min(len(act_a), len(act_b)) // 3                              # the first third of the episode
        mean = (act_a[:n] + act_b[:n]) / 2
        path = (obs_a[0, :2] + obs_b[0, :2]) / 2 + 0.05 * np.cumsum(mean, axis=0)
        assert np.linalg.norm(path - C, axis=1).min() < R
    for obs, _, _ in eps:                                                 # while each demonstration keeps well clear
        assert np.linalg.norm(obs[:, :2] - C, axis=1).min() > R + 0.05
    for side in (-1, 1):                                                  # and the wobble-free path passes CLEARANCE out
        p = expert_path(side, np.random.default_rng(0), wobble=0.0)
        assert abs(np.linalg.norm(p - C, axis=1).min() - R - CLEARANCE) < 0.01

def test_straight_up_policy_collides():
    result = rollout(lambda obs: np.array([0.0, 1.0]), 10, seed=1)
    assert result["collision"] == 1.0 and result["success"] == 0.0 and result["timeout"] == 0.0
    assert np.all(result["sides"] == 0)
    env = Reach2D(); env.reset(seed=0)
    for _ in range(80):
        _, reward, done, info = env.step([0.0, 1.0])
        if done: break
    assert info["collided"] and not info["success"] and reward < 0

def test_rollout_of_the_open_loop_expert_succeeds_on_the_requested_side():
    for side in (-1, 1):
        result = rollout(OpenLoopExpert(side), 10, seed=2)
        assert result["success"] == 1.0 and result["collision"] == 0.0 and result["timeout"] == 0.0
        assert np.all(result["sides"] == side) and len(result["paths"]) == 10
        assert all(p.ndim == 2 and p.shape[1] == 2 and np.allclose(p[0, 1], START[1], atol=0.03) for p in result["paths"])
        assert all(np.linalg.norm(p[-1] - GOAL) < 0.04 for p in result["paths"])

def test_seeded_runs_are_deterministic():
    a, b = collect_reach_demos(6, seed=5), collect_reach_demos(6, seed=5)
    assert all(np.array_equal(a[k], b[k]) for k in ("obs", "action", "episode", "side"))
    assert not np.array_equal(a["obs"][:5], collect_reach_demos(6, seed=6)["obs"][:5])
    assert np.array_equal(expert_path(1, np.random.default_rng(7)), expert_path(1, np.random.default_rng(7)))
    env = Reach2D(seed=4)
    first = [env.reset() for _ in range(3)]
    assert np.array_equal(Reach2D(seed=4).reset(), first[0]) and not np.array_equal(first[0], first[1])
    assert np.array_equal(env.reset(seed=11), Reach2D().reset(seed=11))
    assert np.all(np.abs(np.array(first)[:, :2] - START) <= 0.03) and np.all(np.array(first)[:, 2:] == GOAL)

def test_actions_are_clipped_to_unit_norm():
    env = Reach2D(); obs = env.reset(start=[0.2, 0.2])
    obs2, *_ = env.step([300.0, 400.0])
    assert np.allclose(obs2[:2] - obs[:2], 0.05 * np.array([0.6, 0.8]))
    obs3, *_ = env.step([0.1, -0.2])                                      # small actions pass unchanged
    assert np.allclose(obs3[:2] - obs2[:2], 0.05 * np.array([0.1, -0.2]))
    obs4, *_ = env.step([np.nan, np.inf])
    assert np.all(np.isfinite(obs4)) and np.linalg.norm(obs4[:2] - obs3[:2]) <= 0.05 + 1e-12

def test_draw_and_draw_paths():
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots()
    draw(ax); draw_paths(ax, [expert_path(s, np.random.default_rng(0)) for s in (-1, 1)], color="C0")
    assert len(ax.patches) >= 2 and len(ax.lines) >= 2
    plt.close(fig)
