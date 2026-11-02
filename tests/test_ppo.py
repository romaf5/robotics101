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
    print(f"balance: {elapsed:.1f} s of wall-clock time, deterministic episode length {result['length']:.1f}")
    assert result["length"] > 200, result


@pytest.mark.slow
def test_ppo_swings_up_and_holds_the_pole_upright():
    # PPO hyperparameters tuned in this call only: 256 environments and lr 1e-3 (the defaults, 1024 and 3e-4, reach
    # a return of 118 and never hold the pole after 3M steps); this swings up after about 0.8-1.1M steps, 5 of 5 seeds.
    env = BatchedCartPole(256, task="swingup", seed=0)
    model, obs_norm, log = ppo_train(env, 1_500_000, lr=1e-3, seed=0)
    ev = BatchedCartPole(100, task="swingup", seed=1)
    result = evaluate(ev, model, obs_norm, episodes=100)
    # The return sums a reward in [0.04, 1] per step over 250 steps: 250 would be upright and centred from the first
    # step, hanging still earns about 10; swinging up in about 0.8 s and holding earned 215-224 over five seeds.
    assert result["return"] > 200, result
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
    assert set(raw) == {"state_dict", "config", "metrics"}  # the normaliser travels inside state_dict
    assert {"obs_norm.mean", "obs_norm.var", "obs_norm.count"} <= set(raw["state_dict"])
    assert all(isinstance(v, torch.Tensor) for v in raw["state_dict"].values())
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
    model, obs_norm, log = ppo_train(env, 2_000, n_steps=16, log_every=1, extra_obs=BatchedCartPole.privileged,
                                     obs_norm=RunningNorm(5, "cpu"))  # a normaliser built on the CPU moves too
    assert next(model.parameters()).device.type == device and obs_norm.mean.device.type == device
    assert all(math.isfinite(x) for k in STATS for x in log[k]) and math.isfinite(log["return"][-1])
    result = evaluate(env, model, obs_norm, 8, extra_obs=BatchedCartPole.privileged)
    assert math.isfinite(result["return"]) and result["length"] == 20


class LevelsEnv:
    """Fake vectorised environment: episodes of `limit` steps alternate between earning 1 and 0 per step.

    Observation [c, (t mod limit) / limit] with c the episode's level (1 or 0) and t the step within the episode;
    reward c. Counting t modulo the limit makes the final observation one the critic also learns from.
    At the time limit the episode is truncated (or terminated, if `terminate`), the environment resets itself with
    the other level and info["final_obs"] holds the last observation of the old episode.
    """

    obs_dim, act_dim, device = 2, 1, torch.device("cpu")

    def __init__(self, n=16, limit=5, terminate=False):
        self.n, self.limit, self.terminate = n, limit, terminate

    def _obs(self):
        return torch.stack([self.c, self.t % self.limit / self.limit], dim=1)

    def reset(self):
        self.c, self.t, self.ret = (torch.arange(self.n) % 2).float(), torch.zeros(self.n), torch.zeros(self.n)
        return self._obs()

    def step(self, action):
        reward = self.c.clone()
        self.t, self.ret = self.t + 1, self.ret + reward
        ended = self.t >= self.limit
        info = {"final_obs": self._obs(), "episode_return": self.ret, "episode_length": self.t.long()}
        self.c = torch.where(ended, 1 - self.c, self.c)  # the next episode has the other level
        self.t, self.ret = torch.where(ended, 0.0, self.t), torch.where(ended, 0.0, self.ret)
        terminated = ended & self.terminate
        return self._obs(), reward, terminated, ended & ~terminated, info


def _value_at(model, obs_norm, c, t=0.0):
    return model.value(obs_norm(torch.tensor([[c, t]]))).item()


def test_ppo_train_bootstraps_truncated_episodes_from_final_obs():
    # Level-1 episodes earn 1 per step. Truncated, they would have gone on earning: V = 1 / (1 - 0.9) = 10, and the
    # level-0 ones are worth 0. Bootstrapping from the reset observation (the other level) would give about 6.3 and
    # 3.7 instead; treating truncation as failure would give the finite sum 4.1.
    fit = dict(n_steps=10, gamma=0.9, lr=1e-2, minibatches=1, epochs=8, max_grad_norm=10.0, seed=0)  # a quick critic
    model, obs_norm, _ = ppo_train(LevelsEnv(n=64), 32_000, **fit)
    assert abs(_value_at(model, obs_norm, 1.0) - 10.0) < 0.5 and abs(_value_at(model, obs_norm, 0.0)) < 0.5
    # Terminated, a level-1 episode is worth only 1 + 0.9 + … + 0.9⁴ = 4.0951 from its first step.
    model, obs_norm, _ = ppo_train(LevelsEnv(n=64, terminate=True), 32_000, **fit)
    assert abs(_value_at(model, obs_norm, 1.0) - (1 - 0.9**5) / 0.1) < 0.2


class HalfEnv:
    """Fake vectorised environment that teaches only half of its states: observation x uniform in [-1, 1], redrawn
    every step; reward -(a - x)² where x > 0 and 0 where x < 0 (nothing to learn there); episodes of 10 steps. Its
    mirror image is x -> -x, a -> -a."""

    obs_dim, act_dim, device = 1, 1, torch.device("cpu")

    def __init__(self, n=64):
        self.n, self.gen = n, torch.Generator().manual_seed(1)

    def _draw(self):
        self.x = torch.rand(self.n, 1, generator=self.gen) * 2 - 1
        return self.x

    def reset(self):
        self.t = torch.zeros(self.n)
        return self._draw()

    def step(self, action):
        reward = torch.where(self.x[:, 0] > 0, -(action[:, 0].clamp(-1, 1) - self.x[:, 0]) ** 2, 0.0)
        self.t = self.t + 1
        ended = self.t >= 10
        info = {"final_obs": self.x, "episode_return": torch.zeros(self.n), "episode_length": self.t.long()}
        self.t = torch.where(ended, 0.0, self.t)
        return self._draw(), reward, torch.zeros_like(ended), ended, info


def test_a_symmetry_loss_teaches_the_mirror_image_of_what_the_reward_teaches():
    fit = dict(n_steps=10, lr=3e-3, minibatches=4, epochs=8, seed=0)
    mirror = (lambda obs: -obs, lambda action: -action)
    plain, norm_p, _ = ppo_train(HalfEnv(), 40_000, **fit)
    sym, norm_s, log = ppo_train(HalfEnv(), 40_000, mirror=mirror, mirror_coef=1.0, **fit)
    x = torch.tensor([[0.6], [-0.6]])
    a_plain = plain.act(norm_p(x), deterministic=True)[0][:, 0]
    a_sym = sym.act(norm_s(x), deterministic=True)[0][:, 0]
    assert abs(a_plain[0] - 0.6) < 0.15 and abs(a_sym[0] - 0.6) < 0.15  # both learn the half that pays
    assert abs(a_sym[1] + 0.6) < 0.15 and abs(a_plain[1] + 0.6) > 0.3  # only the symmetric one knows the other half
    assert all(math.isfinite(v) for v in log["mirror_loss"])
    # off by default: the same weights as ppo_train had before the symmetry loss existed. PRE_MIRROR is the sum of
    # |weights| after this run with r101/learn/ppo.py of commit 6aa2601 (one thread; today's ppo_train gives it to
    # the last bit). The tolerance allows other float rounding (three threads move the sum by 2e-6, a nudge of 1e-7
    # to one initial weight by 4e-7) and refuses a symmetry loss of weight 1e-3 (4e-2) or another minibatch order
    # (1.3).
    PRE_MIRROR = 1229.899227468496
    a, _, log_a = ppo_train(LevelsEnv(), 1_280, n_steps=10, seed=3)
    assert sum(float(v.double().abs().sum()) for v in a.state_dict().values()) == pytest.approx(PRE_MIRROR, abs=1e-4)
    b, _, log_b = ppo_train(LevelsEnv(), 1_280, n_steps=10, seed=3, mirror=None)
    assert all(torch.equal(p, q) for p, q in zip(a.state_dict().values(), b.state_dict().values()))
    assert log_a == log_b and "mirror_loss" not in log_a


def test_pasted_sources_run_in_a_namespace_with_only_the_notebook_names(tmp_path):
    # The notebook pastes these sources into cells: they may use only np, torch, nn, F, dataclass, field and
    # seed_everything (from the setup cell), plus the helpers pasted before them.
    import inspect
    from dataclasses import dataclass, field
    import numpy as np
    import torch.nn.functional as F
    import r101.learn.ppo as ppo
    from r101.core import seed_everything
    namespace = {"np": np, "torch": torch, "nn": torch.nn, "F": F, "dataclass": dataclass, "field": field,
                 "seed_everything": seed_everything}
    for obj in [ppo._mlp, ppo._inputs, ppo._n_envs] + [getattr(ppo, n) for n in ppo.__all__]:
        exec(inspect.getsource(obj), namespace)
    args = (torch.tensor([[1.0], [2.0]]), torch.tensor([[0.5], [1.0]]), torch.tensor([[1.0], [3.0]]),
            torch.tensor([[False], [False]]), torch.tensor([[False], [True]]), 0.9, 0.8)
    assert all(torch.equal(a, b) for a, b in zip(namespace["gae"](*args), gae(*args)))
    model, obs_norm, log = namespace["ppo_train"](LevelsEnv(), 640, n_steps=10, log_every=1)
    assert len(log["steps"]) == 4 and all(math.isfinite(x) for x in log["value_loss"])
    assert math.isfinite(namespace["evaluate"](LevelsEnv(), model, obs_norm, 4)["return"])
    namespace["save_policy"](tmp_path / "levels.pt", model, obs_norm, {}, {})
    assert namespace["load_policy"](tmp_path / "levels.pt")[2]["obs_dim"] == 2
