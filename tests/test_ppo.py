import math, time
import pytest, torch
from r101.envs.cartpole import BatchedCartPole
from r101.learn.ppo import ActorCritic, RunningNorm, evaluate, gae, load_policy, ppo_train, ppo_update, save_policy

DEVICES = ["cpu"] + [d for d, ok in (("cuda", torch.cuda.is_available()), ("mps", torch.backends.mps.is_available()))
                     if ok]
STATS = {"policy_loss", "value_loss", "entropy", "approx_kl", "clip_fraction"}


def test_gae_matches_a_hand_computed_example_with_termination_and_truncation():
    # columns: environment 0 terminates at step 2 (t = 1), environment 1 is truncated at step 2
    rewards = torch.tensor([[1.0, 0.0], [2.0, 1.0], [3.0, 0.0]])
    values = torch.tensor([[0.5, 1.0], [1.0, 2.0], [2.0, 3.0]])
    # next_values[t] = V(state after step t); where truncated, V(final_obs); where terminated, anything (even NaN)
    next_values = torch.tensor([[1.0, 2.0], [float("nan"), 5.0], [4.0, 6.0]])
    terminated = torch.tensor([[False, False], [True, False], [False, False]])
    truncated = torch.tensor([[False, False], [False, True], [False, False]])
    adv, ret = gae(rewards, values, next_values, terminated, truncated, gamma=0.9, lam=0.8)
    # env 0: δ2 = 3 + .9·4 − 2 = 4.6; δ1 = 2 + 0 − 1 = 1.0 (no bootstrap); A0 = (1 + .9·1 − .5) + .72·1.0 = 2.12
    # env 1: δ2 = 0 + .9·6 − 3 = 2.4; δ1 = 1 + .9·5 − 2 = 3.5 (bootstrap from final_obs); A0 = 0.8 + .72·3.5 = 3.32
    expected_adv = torch.tensor([[2.12, 3.32], [1.0, 3.5], [4.6, 2.4]])
    assert torch.allclose(adv, expected_adv, atol=1e-5)
    assert torch.allclose(ret, expected_adv + values, atol=1e-5)


def test_truncation_bootstraps_the_infinite_horizon_value_and_termination_does_not():
    T, gamma = 20, 0.9
    ones = torch.ones(T, 3)
    v = torch.full((T, 3), 10.0)  # 1 / (1 − 0.9): the exact value of reward 1 forever
    ends = torch.zeros(T, 3, dtype=torch.bool)
    ends[4::5] = True  # every 5 steps
    _, ret = gae(ones, v, v, torch.zeros_like(ends), ends, gamma=gamma, lam=0.95)
    assert torch.allclose(ret, v, atol=1e-5)  # a time limit is not the end of the world: still 10
    _, ret = gae(ones, v, v, ends, torch.zeros_like(ends), gamma=gamma, lam=1.0)
    k = torch.arange(T) % 5  # position in the episode
    geometric = (1 - gamma ** (5 - k)) / (1 - gamma)  # 1 + γ + … up to the failure
    assert torch.allclose(ret, geometric[:, None].expand(T, 3), atol=1e-5)


def test_actor_critic_act_shapes_log_probability_and_deterministic_mean():
    torch.manual_seed(0)
    model, obs = ActorCritic(7, 2), torch.randn(16, 7)
    a, logp, v = model.act(obs)
    assert a.shape == (16, 2) and logp.shape == (16,) and v.shape == (16,)
    d = model.dist(obs)
    assert isinstance(d, torch.distributions.Normal)
    assert torch.allclose(logp, d.log_prob(a).sum(-1)) and torch.allclose(v, model.value(obs))
    a_det, _, _ = model.act(obs, deterministic=True)
    assert torch.equal(a_det, d.mean)


def test_ppo_update_moves_the_mean_toward_higher_advantage_actions():
    torch.manual_seed(0)
    model, obs = ActorCritic(3, 1), torch.randn(4096, 3)
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-3, eps=1e-5)
    a, logp, v = model.act(obs)
    batch = {"obs": obs, "actions": a, "log_probs": logp, "advantages": a[:, 0].sign(), "returns": v}
    before = model.dist(obs).mean.mean().item()
    stats = ppo_update(model, optimizer, batch)
    after = model.dist(obs).mean.mean().item()
    assert after > before + 0.02, (before, after)
    assert set(stats) >= STATS and all(math.isfinite(stats[k]) for k in STATS)


def test_running_norm_normalises_clips_and_round_trips():
    norm = RunningNorm(2, "cpu")
    gen = torch.Generator().manual_seed(0)
    for _ in range(10):
        norm.update(torch.randn(500, 2, generator=gen) * torch.tensor([2.0, 0.5]) + torch.tensor([3.0, -1.0]))
    z = norm(torch.randn(5000, 2, generator=gen) * torch.tensor([2.0, 0.5]) + torch.tensor([3.0, -1.0]))
    assert torch.allclose(z.mean(0), torch.zeros(2), atol=0.05) and torch.allclose(z.std(0), torch.ones(2), atol=0.05)
    assert norm(torch.tensor([[1e6, -1e6]])).tolist() == [[10.0, -10.0]]
    other = RunningNorm(2, "cpu")
    other.load_state_dict(norm.state_dict())
    x = torch.randn(4, 2)
    assert torch.equal(other(x), norm(x))


def test_ppo_learns_to_balance_in_seconds():
    env = BatchedCartPole(256, task="balance", seed=0)
    t0 = time.time()
    model, obs_norm, log = ppo_train(env, 200_000, lr=2e-3, seed=0)  # 24 updates: a larger step than the default
    elapsed = time.time() - t0
    assert {"steps", "return", "length"} | STATS <= set(log) and log["steps"][-1] >= 200_000
    result = evaluate(BatchedCartPole(256, task="balance", seed=1), model, obs_norm, episodes=256)
    assert result["length"] > 200, result
    assert elapsed < 30, elapsed


@pytest.mark.slow
def test_ppo_swings_up_and_holds_the_pole_upright():
    # PPO hyperparameters tuned in this call only: 1024 environments, n_steps 32, lr 3e-4 and 3M steps reached a
    # return of 52 (the policy learned to leave the rail, which ends the -1 per step of hanging). More, smaller
    # updates do better: 256 environments, n_steps 16, lr 5e-4 swing up after about 1.4M steps (3 of 3 seeds).
    env = BatchedCartPole(256, task="swingup", seed=0)
    model, obs_norm, log = ppo_train(env, 2_000_000, n_steps=16, lr=5e-4, seed=0)
    ev = BatchedCartPole(100, task="swingup", seed=1)
    result = evaluate(ev, model, obs_norm, episodes=100)
    assert result["return"] > 150, result
    # one more deterministic episode in each of the 100 environments: upright for the last 50 steps?
    obs, failed, upright = ev.reset(), torch.zeros(100, dtype=torch.bool), []
    for t in range(ev.episode_steps):
        obs, _, term, trunc, info = ev.step(model.act(obs_norm(obs), deterministic=True)[0])
        last = torch.where((term | trunc)[:, None], info["final_obs"], obs)  # the state this step reached
        failed |= term
        if t >= ev.episode_steps - 50:
            upright.append(torch.atan2(last[:, 2], last[:, 1]).abs() < 0.2)
    held = torch.stack(upright).all(0) & ~failed
    assert held.float().mean() >= 0.9, held.float().mean()


def test_save_and_load_round_trip_and_a_missing_file_names_the_command(tmp_path):
    torch.manual_seed(0)
    model, norm = ActorCritic(5 + 3, 1, hidden=(32, 16)), RunningNorm(5, "cpu")
    norm.update(torch.randn(100, 5) * 3 + 1)
    path = tmp_path / "cartpole_test.pt"
    save_policy(path, model, norm, {"task": "swingup"}, {"return": 123.4})
    raw = torch.load(path, map_location="cpu", weights_only=True)
    assert {"state_dict", "config", "metrics"} <= set(raw)
    model2, norm2, config, metrics = load_policy(path)
    assert config["task"] == "swingup" and config["obs_dim"] == 5 and config["extra_dim"] == 3
    assert config["act_dim"] == 1 and list(config["hidden"]) == [32, 16] and metrics == {"return": 123.4}
    x = torch.cat([torch.randn(10, 5), torch.rand(10, 3) * 2 - 1], dim=1)
    inp = lambda n, x: torch.cat([n(x[:, :5]), x[:, 5:]], dim=1)
    assert torch.equal(model.act(inp(norm, x), deterministic=True)[0], model2.act(inp(norm2, x), True)[0])
    with pytest.raises(FileNotFoundError, match=r"tools/train/nb4\.py cartpole_missing"):
        load_policy(tmp_path / "cartpole_missing.pt")


@pytest.mark.parametrize("device", DEVICES)
def test_ppo_trains_and_evaluates_on_every_available_device(device):
    env = BatchedCartPole(64, device=device, task="swingup", episode_steps=20)
    model, obs_norm, log = ppo_train(env, 2_000, n_steps=16, log_every=1, extra_obs=BatchedCartPole.privileged)
    assert next(model.parameters()).device.type == device and obs_norm.mean.device.type == device
    assert all(math.isfinite(x) for k in STATS for x in log[k]) and math.isfinite(log["return"][-1])
    result = evaluate(env, model, obs_norm, 8, extra_obs=BatchedCartPole.privileged)
    assert math.isfinite(result["return"]) and result["length"] == 20
