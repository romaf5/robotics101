import numpy as np, pytest, torch
from r101.envs.reach2d import *

C, R = np.array(OBSTACLE[:2]), OBSTACLE[2]
H = 16                                                                    # the chunk length of the chunked learner

def episodes(demos):
    """Per-episode (obs, action, side) slices of a demonstration dict."""
    return [(demos["obs"][demos["episode"] == e], demos["action"][demos["episode"] == e], demos["side"][e])
            for e in range(len(demos["side"]))]

def fork_step(obs):
    """Index of the first observation past the fork (the number of stem observations)."""
    return int(np.sum(obs[:, 1] < FORK))

# --- Stand-in learners: the goal is the same in every observation, so they see only (x, y). ---------------------
def fit_knn(obs, target, k=20):
    """Nearest-neighbour regressor: the mean target of the k nearest (x, y)."""
    X = obs[:, :2]
    return lambda o: target[np.argpartition(np.sum((X - o[:2]) ** 2, axis=1), k)[:k]].mean(axis=0)

def fit_mlp(obs, target, seed=0, steps=2000, batch=256):
    """Two hidden layers of 64 ReLU units on standardised (x, y), trained by mean-squared error with Adam."""
    threads = torch.get_num_threads(); torch.set_num_threads(1)           # a net this small is fastest on one thread
    try:
        return _fit_mlp(obs, target, seed, steps, batch)
    finally:
        torch.set_num_threads(threads)

def _fit_mlp(obs, target, seed, steps, batch):
    torch.manual_seed(seed); g = torch.Generator().manual_seed(seed)
    X, Y = torch.tensor(obs[:, :2], dtype=torch.float32), torch.tensor(target, dtype=torch.float32)
    mu, sd = X.mean(0), X.std(0)
    net = torch.nn.Sequential(torch.nn.Linear(2, 64), torch.nn.ReLU(), torch.nn.Linear(64, 64), torch.nn.ReLU(),
                              torch.nn.Linear(64, Y.shape[1]))
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    for _ in range(steps):
        i = torch.randint(0, len(X), (batch,), generator=g)
        loss = ((net((X[i] - mu) / sd) - Y[i]) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    def predict(o):
        with torch.no_grad():
            return net((torch.tensor(np.atleast_2d(o)[:, :2], dtype=torch.float32) - mu) / sd).numpy().astype(float).squeeze(0)
    return predict

def chunk_targets(demos, h=H):
    """For every step, the next h actions flattened; chunks that run past the episode's end are padded with zeros."""
    out = []
    for _, act, _ in episodes(demos):
        padded = np.vstack([act, np.zeros((h, 2))])
        out += [padded[t:t + h].ravel() for t in range(len(act))]
    return np.array(out)

class ChunkPolicy:
    """Predicts h actions from the observation and executes the first `every` of them open-loop, then re-plans."""
    def __init__(self, predict, h=H, every=H):
        self.predict, self.h, self.every, self.queue = predict, h, every, []
    def reset(self):
        self.queue = []
    def __call__(self, obs):
        if not self.queue:
            self.queue = list(self.predict(obs).reshape(self.h, 2)[: self.every])
        return self.queue.pop(0)

@pytest.fixture(scope="module")
def two_sided():
    return collect_reach_demos(200, seed=0)

@pytest.fixture(scope="module")
def step_mlp(two_sided):
    return fit_mlp(two_sided["obs"], two_sided["action"], seed=0)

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

# --- The environment and its expert ------------------------------------------------------------------------------
def test_expert_demos_succeed_replay_open_loop_and_split_in_the_requested_proportion():
    demos = collect_reach_demos(20, seed=3)
    assert demos["obs"].shape[1] == 4 and demos["action"].shape == (len(demos["obs"]), 2)
    assert (demos["side"] == -1).sum() == 10 and (demos["side"] == 1).sum() == 10
    env = Reach2D()
    for obs, act, side in episodes(demos):
        assert 30 <= len(act) <= 60 and 9 <= fork_step(obs) <= 10      # the decision is action 8 or 9
        assert np.linalg.norm(obs[:, :2] - C, axis=1).min() > R + 0.09 and np.linalg.norm(act, axis=1).max() < 1
        o = env.reset(start=obs[0, :2]); assert np.allclose(o, obs[0])
        for t, a in enumerate(act):                                       # open-loop replay reproduces the recorded path
            assert np.allclose(o, obs[t], atol=1e-12)
            o, _, done, info = env.step(a)
            assert done == (t == len(act) - 1)
        assert info["success"] and not info["collided"] and info["side"] == side
    assert np.bincount(collect_reach_demos(9, sides=(-1, -1, 1))["side"] + 1, minlength=3).tolist() == [6, 0, 3]
    assert set(collect_reach_demos(4, sides=(1,))["side"]) == {1}
    for side in (-1, 1):                                                  # the wobble-free path passes CLEARANCE out
        p = expert_path(side, np.random.default_rng(0), wobble=0.0)
        assert abs(np.linalg.norm(p - C, axis=1).min() - R - CLEARANCE) < 0.01

def test_the_two_sides_are_mirror_images(two_sided):
    eps = episodes(two_sided)
    left = np.concatenate([o[:, :2] - [0.5, 0] for o, _, s in eps if s == -1])
    right = np.concatenate([o[:, :2] - [0.5, 0] for o, _, s in eps if s == 1]) * [-1, 1]   # mirrored in x
    assert np.all(np.abs(np.median(left, axis=0) - np.median(right, axis=0)) < 0.02)
    assert np.median(left[:, 0]) < -0.05                                  # and the left side really is on the left
    lengths = {s: np.mean([len(a) for _, a, side in eps if side == s]) for s in (-1, 1)}
    assert abs(lengths[-1] - lengths[1]) < 1.5

def test_straight_up_collides_and_standing_still_times_out():
    result = rollout(lambda obs: np.array([0.0, 1.0]), 10, seed=1)
    assert result["collision"] == 1.0 and result["success"] == 0.0 and np.all(result["sides"] == 0)
    result = rollout(lambda obs: np.zeros(2), 3, seed=1)
    assert result["timeout"] == 1.0 and all(len(p) == MAX_STEPS + 1 for p in result["paths"])
    env = Reach2D(); env.reset(seed=0)
    for _ in range(MAX_STEPS):
        _, reward, done, info = env.step([0.0, 1.0])
        if done: break
    assert info["collided"] and not info["success"] and reward < 0

def test_rollout_of_the_open_loop_expert_succeeds_on_the_requested_side():
    for side in (-1, 1):
        result = rollout(OpenLoopExpert(side), 10, seed=2)
        assert result["success"] == 1.0 and result["collision"] == 0.0 and result["timeout"] == 0.0
        assert np.all(result["sides"] == side) and len(result["paths"]) == 10
        assert all(np.linalg.norm(p[-1] - GOAL) < GOAL_TOL for p in result["paths"])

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

# --- What the learners make of it --------------------------------------------------------------------------------
def test_the_stem_says_nothing_about_the_side(two_sided):
    eps = episodes(two_sided)
    stem = [(o[:fork_step(o), :2], s) for o, _, s in eps]
    train, test = stem[:150], stem[150:]                                  # held-out episodes
    X = np.concatenate([p for p, _ in train]); y = np.concatenate([np.full(len(p), s) for p, s in train])
    Xt = np.concatenate([p for p, _ in test]); yt = np.concatenate([np.full(len(p), s) for p, s in test])
    mu, sd = X.mean(0), X.std(0)
    Z, Zt = np.column_stack([(X - mu) / sd, np.ones(len(X))]), np.column_stack([(Xt - mu) / sd, np.ones(len(Xt))])
    w = np.zeros(3)
    for _ in range(500):                                                  # logistic regression by gradient descent
        w -= 0.5 * Z.T @ (1 / (1 + np.exp(-Z @ w)) - (y > 0)) / len(Z)
    assert np.mean((Zt @ w > 0) == (yt > 0)) <= 0.6
    knn = fit_knn(X, y[:, None].astype(float))
    assert np.mean([(knn(o)[0] > 0) == (s > 0) for o, s in zip(Xt, yt)]) <= 0.6

def test_single_step_learners_get_through_by_feedback(two_sided, step_mlp):
    for policy in (step_mlp, fit_knn(two_sided["obs"], two_sided["action"])):
        result = rollout(policy, 50, seed=100)
        assert result["success"] >= 0.9

def test_the_single_step_mlp_predicts_the_mean_of_the_modes_at_the_fork(two_sided, step_mlp):
    eps = episodes(two_sided)
    after = np.concatenate([a[fork_step(o):fork_step(o) + 5, 0] for o, a, _ in eps])   # lateral, 5 steps past the fork
    typical = np.median(np.abs(after))
    assert np.mean(np.abs(after) > 0.5 * typical) > 0.95 and 0.4 < np.mean(after > 0) < 0.6   # two peaks, ±
    below = np.array([o[fork_step(o) - 1] for o, _, _ in eps])           # the last observation before the fork
    assert abs(step_mlp(np.array([0.5, FORK - 0.01, *GOAL]))[0]) < 0.25 * typical
    assert np.median(np.abs([step_mlp(o)[0] for o in below])) < 0.25 * typical

def test_a_chunk_planned_on_the_stem_averages_the_sides_into_the_obstacle():
    collisions = []
    for seed in range(3):
        demos = collect_reach_demos(200, seed=seed)
        result = rollout(ChunkPolicy(fit_mlp(demos["obs"], chunk_targets(demos), seed=seed)), 50, seed=100 + seed)
        collisions.append(result["collision"])
        if seed == 0:                                                     # the first plan itself runs into the disc
            first = [len(p) - 1 <= H and np.linalg.norm(p[-1] - GOAL) >= GOAL_TOL for p in result["paths"]]
            assert np.mean(first) >= 0.8
    assert np.mean(collisions) >= 0.85 and min(collisions) >= 0.75

def test_a_chunk_learner_on_one_side_only_succeeds():
    demos = collect_reach_demos(200, seed=0, sides=(-1,))
    policy = ChunkPolicy(fit_mlp(demos["obs"], chunk_targets(demos), seed=0))
    assert rollout(policy, 50, seed=100)["success"] >= 0.9
