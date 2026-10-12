import numpy as np, pytest, torch
from r101.envs.reach2d import FORK, GOAL, collect_reach_demos
from r101.envs.tabletop import STATE_DIM, TASKS, PickPlace
from r101.expert import collect_pick_demos, relabel
from r101.learn.bc import *

REACH_EPOCHS = 60                                                         # about 2000 Adam steps on 200 reach demos
PICK_EPOCHS = {20: 300, 200: 100}                                         # about 1800 and 5400 Adam steps


@pytest.fixture(autouse=True)
def few_threads():
    """Networks this small train fastest on one thread (and do not stall a busy machine); restore afterwards."""
    threads = torch.get_num_threads(); torch.set_num_threads(1)
    yield
    torch.set_num_threads(threads)


def episodes(demos):
    """Per-episode (obs, action) slices of a reach demonstration dict."""
    return [(demos["obs"][demos["episode"] == e], demos["action"][demos["episode"] == e])
            for e in range(len(demos["side"]))]


def fork_step(obs):
    """Index of the first observation past the fork."""
    return int(np.sum(obs[:, 1] < FORK))


@pytest.fixture(scope="module")
def two_sided():
    demos = collect_reach_demos(200, seed=0)
    threads = torch.get_num_threads(); torch.set_num_threads(1)           # module fixtures run outside few_threads
    try:
        policy_fn, *_ = bc_train(demos["obs"], demos["action"], REACH_EPOCHS, device="cpu", seed=0)
    finally:
        torch.set_num_threads(threads)
    return demos, policy_fn


@pytest.fixture(scope="module")
def few_pick_demos():
    return collect_pick_demos(4, seed=7)


# --- Building blocks ---------------------------------------------------------------------------------------------
def test_normalizer_round_trip_and_constant_columns():
    rng = np.random.default_rng(0)
    x = np.column_stack([rng.normal(3.0, 2.0, 500), np.full(500, 7.0), rng.normal(0.02, 1e-6, 500)])
    norm = Normalizer().fit(x)
    z = norm(x)
    assert z.dtype == np.float32 and np.all(np.isfinite(z))
    assert abs(z[:, 0].mean()) < 1e-5 and abs(z[:, 0].std() - 1.0) < 1e-4
    assert np.all(z[:, 1] == 0.0) and np.all(np.abs(z[:, 2]) < 1e-4)  # constant and near-constant: shifted only
    assert np.allclose(norm.inverse(z), x, atol=1e-5)
    assert np.allclose(norm(x[0]), z[0])                                 # a single row works too
    state = norm.state_dict()
    assert set(state) == {"mean", "std"} and all(isinstance(v, torch.Tensor) for v in state.values())
    again = Normalizer().load_state_dict(state)
    assert np.array_equal(again(x), z)


def test_mlp_policy_shapes():
    model = MLPPolicy(5, 3, hidden=(32, 16))
    assert model(torch.zeros(7, 5)).shape == (7, 3)
    assert [m.out_features for m in model.modules() if isinstance(m, torch.nn.Linear)] == [32, 16, 3]


def test_bc_train_fits_a_linear_map():
    rng = np.random.default_rng(0)
    W, b = rng.normal(0.0, 0.3, (3, 2)), np.array([0.1, -0.2])
    x = rng.uniform(-1.0, 1.0, (4000, 3)); y = x @ W + b
    policy_fn, model, normalizers, log = bc_train(x, y, epochs=150, device="cpu", seed=0)
    test = rng.uniform(-0.9, 0.9, (1000, 3))
    error = policy_fn(test) - (test @ W + b)
    assert np.mean(error ** 2) < 1e-3 and log["loss"][-1] < log["loss"][0] / 100
    assert len(log["loss"]) == 150 and "seconds" in log
    assert set(normalizers) == {"obs", "act"} and isinstance(model, MLPPolicy)


def test_policy_fn_takes_one_or_many_observations_clips_and_zeroes_non_finite_outputs():
    x = np.linspace(-1, 1, 200)[:, None].astype(np.float32)
    policy_fn, model, normalizers, _ = bc_train(x, 5.0 * x, epochs=5, device="cpu")   # targets reach +-5
    batch = policy_fn(np.array([[1.0], [-1.0], [0.0]]))
    single = policy_fn(np.array([1.0]))
    assert batch.shape == (3, 1) and single.shape == (1,) and batch.dtype == np.float32
    assert np.all(np.abs(batch) <= 1.0) and batch[0, 0] == 1.0 and batch[1, 0] == -1.0
    with torch.no_grad():
        model.net[-1].bias.fill_(float("nan"))
    assert np.array_equal(policy_fn(np.zeros((2, 1))), np.zeros((2, 1), dtype=np.float32))


def test_losses_and_a_bad_loss_name():
    x = np.random.default_rng(0).normal(size=(64, 2)); y = x[:, :1]
    for loss in ("mse", "l1", "huber"):
        _, _, _, log = bc_train(x, y, epochs=3, device="cpu", loss=loss)
        assert len(log["loss"]) == 3 and np.all(np.isfinite(log["loss"]))
    with pytest.raises(ValueError, match="loss"):
        bc_train(x, y, epochs=1, device="cpu", loss="cross_entropy")


def test_bc_train_is_deterministic_for_a_seed():
    x = np.random.default_rng(0).normal(size=(300, 4)); y = np.tanh(x[:, :2])
    a = bc_train(x, y, epochs=3, device="cpu", seed=3)[0](x)
    b = bc_train(x, y, epochs=3, device="cpu", seed=3)[0](x)
    c = bc_train(x, y, epochs=3, device="cpu", seed=4)[0](x)
    assert np.array_equal(a, b) and not np.array_equal(a, c)


# --- The 2-D task: averaging at the fork is harmless for a closed-loop policy ------------------------------------
def test_bc_on_one_sided_reach_demos_succeeds():
    demos = collect_reach_demos(200, seed=0, sides=(-1,))
    policy_fn, *_ = bc_train(demos["obs"], demos["action"], REACH_EPOCHS, device="cpu", seed=0)
    result = evaluate_reach(policy_fn, 50, seed=100)
    assert result["success"] >= 0.9 and np.all(result["sides"][result["sides"] != 0] == -1)


def test_single_step_bc_on_two_sided_reach_demos_also_succeeds(two_sided):
    _, policy_fn = two_sided
    result = evaluate_reach(policy_fn, 50, seed=100)
    assert result["success"] >= 0.9
    assert {-1, 1} <= set(result["sides"].tolist())                      # and it uses both sides


def test_single_step_bc_predicts_the_mean_of_the_two_modes_at_the_fork(two_sided):
    demos, policy_fn = two_sided
    eps = episodes(demos)
    after = np.concatenate([a[fork_step(o):fork_step(o) + 5, 0] for o, a in eps])   # lateral, 5 steps past the fork
    typical = np.median(np.abs(after))
    assert typical > 0.5 and 0.4 < np.mean(after > 0) < 0.6             # the data: strongly left or right
    below = np.array([o[fork_step(o) - 1] for o, _ in eps])              # the last observation before the fork
    assert abs(policy_fn(np.array([0.5, FORK - 0.01, *GOAL]))[0]) < 0.25 * typical
    assert np.median(np.abs(policy_fn(below)[:, 0])) < 0.25 * typical


# --- Pick and place ----------------------------------------------------------------------------------------------
def test_pick_features_and_pick_dataset_agree(few_pick_demos):
    demos = few_pick_demos
    obs, act = pick_dataset(demos)
    assert obs.shape == (len(demos["state"]), STATE_DIM + len(TASKS)) and act.shape == (len(obs), 4)
    assert obs.dtype == np.float32 and act.dtype == np.float32
    assert np.all(obs[:, STATE_DIM:].sum(axis=1) == 1.0)
    env = PickPlace()
    for e in range(len(demos["seed"])):
        first = np.flatnonzero(demos["episode"] == e)[0]
        task = TASKS[int(np.argmax(obs[first, STATE_DIM:]))]
        features = pick_features(env.reset(seed=int(demos["seed"][e]), task=task))
        assert features.shape == (21,) and features.dtype == np.float32
        assert np.allclose(features, obs[first], atol=1e-6)
    two, _ = pick_dataset(demos, episodes=2)
    assert len(two) == np.sum(demos["episode"] < 2) and np.array_equal(two, obs[:len(two)])


def test_pick_stages_come_in_order_along_an_expert_episode():
    env, task = PickPlace(), TASKS[3]
    env.reset(seed=5, task=task)
    first, done, seen = pick_stages(env, task), False, []
    assert tuple(first) == PICK_STAGES and not any(first.values())
    while not done:
        _, _, done, info = env.step(relabel(env))
        seen.append(pick_stages(env, task))
    step = {s: next(t for t, now in enumerate(seen) if now[s]) for s in PICK_STAGES}
    assert info["success"] and seen[-1]["success"]
    assert step["above"] < step["reached"] < step["lifted"] < step["success"]
    assert not seen[-1]["lifted"]                                         # set down: the cube rests on the table


def test_evaluate_pick_counts_a_policy_that_never_grasps_as_a_failure_and_stops():
    tasks = TASKS[:2]
    result = evaluate_pick(lambda f: np.full(4, np.nan), 2, seed=0, tasks=tasks)
    assert result["success"] == result["reached"] == result["lifted"] == 0.0
    assert set(result["stages_per_task"][tasks[0]]) == set(PICK_STAGES)
    assert all(result["stages_per_task"][task][s] == 0.0 for task in tasks for s in ("reached", "lifted", "success"))
    assert not any(e["reached"] or e["lifted"] for e in result["episodes"])
    assert result["success"] == 0.0 and set(result["per_task"]) == set(tasks)
    assert [e["reason"] for e in result["episodes"]] == ["time limit"] * 2
    assert all(e["steps"] == 200 for e in result["episodes"]) and "frames" not in result


def test_evaluate_pick_layouts_are_disjoint_from_demonstrations_and_can_record(few_pick_demos):
    seeds = [e["seed"] for e in evaluate_pick(lambda f: np.zeros(4), 1, seed=0, tasks=TASKS[:1])["episodes"]]
    assert all(s >= 2**31 for s in seeds) and np.all(few_pick_demos["seed"] < 2**31)
    expert_like = lambda f: np.array([0.0, 0.0, 1.0, -1.0])            # straight up, out of the way
    result = evaluate_pick(expert_like, 1, seed=1, tasks=TASKS[:1], record=True)
    frames = result["frames"][0]
    assert frames.ndim == 4 and frames.shape[-1] == 3 and frames.dtype == np.uint8
    assert len(frames) == result["episodes"][0]["steps"] + 1


def test_dagger_runs_and_logs_each_round(few_pick_demos):
    obs, act = pick_dataset(few_pick_demos)
    policy_fn, log = dagger(PickPlace, relabel, obs, act, rounds=1, episodes_per_round=1, epochs=2,
                            eval_episodes=1, device="cpu", hidden=(32, 32))
    assert len(log["success"]) == len(log["dataset_size"]) == 2                 # round 0 is plain cloning
    assert log["dataset_size"][0] == len(obs) and log["dataset_size"][1] > len(obs)
    assert log["beta"] == [0.0, 0.5] and np.isnan(log["rollout_success"][0]) and len(log["train_loss"]) == 2
    assert all(len(log[s]) == 2 and 0.0 <= min(log[s]) <= max(log[s]) <= 1.0 for s in PICK_STAGES)
    assert policy_fn(obs[:3]).shape == (3, 4) and policy_fn.model.hidden == (32, 32)


@pytest.fixture(scope="module")
def pick_demos_200():
    return collect_pick_demos(200, seed=0)                               # about a minute; its first 20 = seed 0's 20


@pytest.mark.slow
def test_bc_from_200_pick_demos_beats_bc_from_20(pick_demos_200):
    result = {}
    for n in (20, 200):
        policy_fn, *_ = bc_train(*pick_dataset(pick_demos_200, episodes=n), PICK_EPOCHS[n], device="cpu", seed=0)
        result[n] = evaluate_pick(policy_fn, 40, seed=0)
    print({n: {s: r[s] for s in PICK_STAGES} for n, r in result.items()})
    assert all(e["above"] >= e["reached"] >= e["lifted"] >= e["success"] for e in result[200]["episodes"])
    assert result[20]["success"] <= 0.15                                 # measured 0.0 (seeds 0-2: 0-5 %)
    assert result[200]["success"] >= result[20]["success"] + 0.4         # measured 0.725 (seeds 0-2: 70-82 %)


@pytest.mark.slow
def test_dagger_from_20_pick_demos_brings_the_hand_over_the_cube_but_does_not_grasp(pick_demos_200):
    # Measured, against the plan's prediction that DAgger from 20 demonstrations beats cloning them by 15 points of
    # success. Training seeds 0, 1, 2, evaluation seed 0, 40 episodes; cloning = DAgger's round 0 (100 epochs):
    #   "above" (hand within 2 cm of the cube horizontally at some step): cloning 0.23 / 0.28 / 0.20, DAgger after
    #   4 rounds 0.95 / 0.83 / 0.90; cloning leaves the hand parked on the table beside the cube in 50-68 % of the
    #   episodes, DAgger in 5-13 %. "Reached" (low enough to grasp) does not rise reliably: 0.15 -> 0.35,
    #   0.13 -> 0.13, 0.08 -> 0.20. Success: 0 for all three. This run printed above 0.25 -> 0.95, reached
    #   0.15 -> 0.35, success 0 -> 0. See the task report.
    obs, act = pick_dataset(pick_demos_200, episodes=20)
    dagger_fn, log = dagger(PickPlace, relabel, obs, act, rounds=4, episodes_per_round=20, epochs=100,
                            eval_episodes=0, device="cpu", seed=0)
    cloning_fn, *_ = bc_train(obs, act, 100, device="cpu", seed=0)     # the policy of DAgger's round 0
    before, after = evaluate_pick(cloning_fn, 40, seed=0), evaluate_pick(dagger_fn, 40, seed=0)
    print({name: {s: r[s] for s in PICK_STAGES} for name, r in (("cloning", before), ("dagger", after))}, log)
    assert log["dataset_size"][-1] > len(pick_demos_200["state"])        # more labels than 200 demonstrations hold
    assert after["above"] >= before["above"] + 0.4                       # measured +0.70 (seeds 0-2: +0.55 or more)
    assert after["success"] <= 0.15                                      # measured 0


# --- Checkpoints and devices -------------------------------------------------------------------------------------
def test_checkpoint_round_trip(tmp_path):
    x = np.random.default_rng(0).normal(size=(200, 3)); y = np.tanh(x[:, :2])
    policy_fn, model, normalizers, _ = bc_train(x, y, epochs=3, device="cpu", hidden=(16, 8))
    path = tmp_path / "sub" / "bc_test.pt"
    save_bc(path, model, normalizers, {"epochs": 3, "demos": np.int64(20)}, {"success": np.float64(0.5)})
    raw = torch.load(path, map_location="cpu", weights_only=True)
    assert set(raw) == {"state_dict", "config", "metrics"}
    loaded_fn, loaded, loaded_norms, config, metrics = load_bc(path, device="cpu")
    assert np.array_equal(loaded_fn(x), policy_fn(x)) and loaded.hidden == (16, 8)
    assert config["epochs"] == 3 and config["demos"] == 20 and metrics == {"success": 0.5}
    assert np.array_equal(loaded_norms["obs"].mean, normalizers["obs"].mean)
    with pytest.raises(FileNotFoundError, match=r"bc_missing\.pt.*python tools/train/nb4\.py bc_missing"):
        load_bc(tmp_path / "bc_missing.pt")


DEVICES = ["cpu"] + ["cuda"] * torch.cuda.is_available() + ["mps"] * torch.backends.mps.is_available()


@pytest.mark.parametrize("device", DEVICES)
def test_bc_trains_and_acts_on_every_device(device, tmp_path):
    x = np.random.default_rng(0).normal(size=(300, 4)); y = np.tanh(x[:, :2])
    policy_fn, model, normalizers, log = bc_train(x, y, epochs=3, device=device, hidden=(32, 32))
    assert next(model.parameters()).device.type == device
    assert all(p.dtype == torch.float32 for p in model.parameters())
    assert policy_fn(x[0]).shape == (2,) and policy_fn(x).shape == (300, 2)
    assert log["loss"][-1] < log["loss"][0]
    save_bc(tmp_path / "d.pt", model, normalizers, {}, {})
    loaded_fn, *_ = load_bc(tmp_path / "d.pt", device=device)
    assert np.allclose(loaded_fn(x), policy_fn(x), atol=1e-6)
