import numpy as np, pytest, torch
from r101.dynamics import CartPoleParams, cartpole_dynamics, rk4_step
from r101.envs.cartpole import DEFAULT_RANGES, BatchedCartPole, cartpole_dynamics_torch

DEVICES = [d for d, ok in (("cuda", torch.cuda.is_available()), ("mps", torch.backends.mps.is_available())) if ok]

def test_torch_dynamics_match_numpy_with_per_environment_parameters():
    rng = np.random.default_rng(0)
    x = rng.uniform([-2, -np.pi, -3, -5], [2, np.pi, 3, 5], size=(100, 4))
    u = rng.uniform(-20, 20, 100)
    mc, mp, l = rng.uniform(0.7, 1.3, 100), rng.uniform(0.05, 0.3, 100), rng.uniform(0.3, 0.9, 100)
    expected = cartpole_dynamics(x, u, CartPoleParams(mc=mc, mp=mp, l=l))  # NumPy broadcasts the parameter arrays
    t = lambda a: torch.tensor(a, dtype=torch.float32)
    got = cartpole_dynamics_torch(t(x), t(u), t(mc), t(mp), t(l))
    assert got.shape == (100, 4) and got.dtype == torch.float32
    assert np.allclose(got.numpy(), expected, rtol=1e-4, atol=1e-4)

def test_twenty_rk4_steps_match_numpy():
    env = BatchedCartPole(1, task="swingup", episode_steps=1000)
    x0 = np.array([0.1, 2.5, -0.3, 1.0])
    env.state = torch.tensor(x0[None], dtype=torch.float32)
    a, p = 0.3, CartPoleParams()
    x = x0.copy()
    for _ in range(20):
        env.step(torch.full((1, 1), a))
        x = rk4_step(lambda x, u: cartpole_dynamics(x, u, p), x, a * env.max_force, env.dt)
    assert np.allclose(env.state[0].numpy(), x, atol=1e-3)

def test_vectorised_contract_terminates_past_x_limit_and_truncates_at_the_time_limit():
    env = BatchedCartPole(3, task="swingup", episode_steps=5)
    env.state[0] = torch.tensor([2.39, np.pi, 3.0, 0.0])  # about to leave the rail
    obs, r, term, trunc, info = env.step(torch.tensor([[1.0], [0.0], [0.0]]))
    assert obs.shape == (3, 5) and r.shape == term.shape == trunc.shape == (3,)
    assert term.tolist() == [True, False, False] and not trunc.any()
    assert info["final_obs"][0, 0] > env.x_limit  # the last observation of the episode that ended
    assert abs(obs[0, 0]) < 0.1 and obs[0, 1] < -0.99  # a fresh episode: near the centre, hanging down
    assert info["episode_length"][0] == 1 and torch.isfinite(info["episode_return"][0])
    for k in range(4):
        obs, r, term, trunc, info = env.step(torch.zeros(3, 1))
        assert not term.any() and trunc.tolist() == ([False, True, True] if k == 3 else [False] * 3)
    assert info["episode_length"][1:].tolist() == [5, 5]
    assert torch.isfinite(info["final_obs"][1:]).all() and not torch.equal(info["final_obs"][1:], obs[1:])
    assert env.t.tolist() == [4, 0, 0]

def test_actions_beyond_the_limits_are_clipped():
    a, b = BatchedCartPole(2, seed=3), BatchedCartPole(2, seed=3)
    for _ in range(30):
        a.step(torch.tensor([[100.0], [-100.0]]))
        b.step(torch.tensor([[1.0], [-1.0]]))
    assert torch.isfinite(a.state).all() and torch.equal(a.state, b.state)

def test_an_action_carrying_a_graph_is_detached():
    env, w = BatchedCartPole(3), torch.zeros(3, 1, requires_grad=True)
    obs, r, term, trunc, info = env.step(w + 0.1)
    assert not (obs.requires_grad or r.requires_grad or env.state.requires_grad or info["final_obs"].requires_grad)

def test_nan_actions_do_nothing_and_a_non_finite_state_terminates():
    a, b = BatchedCartPole(2, seed=4), BatchedCartPole(2, seed=4)
    obs, r, *_ = a.step(torch.tensor([[float("nan")], [float("inf")]]))
    b.step(torch.tensor([[0.0], [1.0]]))
    assert torch.isfinite(obs).all() and torch.isfinite(r).all() and torch.equal(a.state, b.state)
    a.state[1] = float("nan")  # e.g. physics broken by hand
    obs, r, term, trunc, info = a.step(torch.zeros(2, 1))
    assert term.tolist() == [False, True] and not trunc.any()
    assert torch.isfinite(obs).all() and torch.isfinite(r).all() and torch.isfinite(a.state).all()
    assert torch.isfinite(info["episode_return"]).all() and a.t.tolist() == [2, 0]
    assert torch.isfinite(info["final_obs"]).all() and info["nonfinite"].tolist() == [False, True]
    assert not a.step(torch.zeros(2, 1))[4]["nonfinite"].any()

def test_randomize_set_params_and_privileged():
    env = BatchedCartPole(64, seed=1)
    nominal = BatchedCartPole(64, seed=1)
    env.randomize(DEFAULT_RANGES)
    for k in ("mc", "mp", "l", "gain"):
        lo, hi = DEFAULT_RANGES[k]
        v = env.params[k]
        assert v.shape == (64,) and v.dtype == torch.float32 and v.min() >= lo and v.max() <= hi and v.std() > 0
    assert env.delay.dtype == torch.long and set(env.delay.tolist()) == {0, 1, 2}
    act = torch.full((64, 1), 0.5)
    for _ in range(3):
        env.step(act); nominal.step(act)
    assert (env.state - nominal.state).abs().max() > 1e-3  # different physics, different motion
    priv = env.privileged()
    assert priv.shape == (64, 5) and priv.abs().max() <= 1.5
    env.set_params(mc=1.2, mp=0.2, l=0.6, gain=0.8, delay=1)
    assert all((env.params[k] == v).all() for k, v in (("mc", 1.2), ("mp", 0.2), ("l", 0.6), ("gain", 0.8)))
    assert (env.delay == 1).all() and (env.privileged() == env.privileged()[0]).all()

def test_delay_applies_the_action_two_steps_late():
    late, now = BatchedCartPole(4, seed=5), BatchedCartPole(4, seed=5)
    late.set_params(delay=2)
    actions = torch.rand(20, 4, 1, generator=torch.Generator().manual_seed(0)) * 2 - 1
    shifted = torch.cat([torch.zeros(2, 4, 1), actions[:-2]])
    for a, s in zip(actions, shifted):
        late.step(a); now.step(s)
    assert torch.allclose(late.state, now.state, atol=1e-6)

def test_delayed_commands_do_not_carry_into_the_next_episode():
    late = BatchedCartPole(1, seed=6)
    late.set_params(delay=2)
    late.step(torch.ones(1, 1)); late.step(torch.ones(1, 1))  # two commands waiting in the pipeline
    late.state[0] = torch.tensor([2.39, np.pi, 3.0, 0.0])
    _, _, term, *_ = late.step(torch.ones(1, 1))  # off the rail: a new episode starts
    assert term.item()
    unforced = BatchedCartPole(1)
    unforced.state = late.state.clone()
    for _ in range(2):  # the new episode's first two steps feel no force: its history was cleared
        late.step(torch.ones(1, 1)); unforced.step(torch.zeros(1, 1))
    assert torch.equal(late.state, unforced.state)

def _rollout(device, seed=0, steps=40):
    env = BatchedCartPole(16, device=device, task="balance", episode_steps=15, seed=seed)
    env.randomize(DEFAULT_RANGES)
    env.obs_noise = 0.01
    g = torch.Generator().manual_seed(1)
    out = [env.reset()]
    for _ in range(steps):
        obs, r, term, trunc, info = env.step((torch.rand(16, 1, generator=g) * 2 - 1).to(device))
        out += [obs, r[:, None], term[:, None].float(), trunc[:, None].float(), info["final_obs"]]
    return torch.cat(out, 1).cpu()

def test_seeding_and_partial_reset():
    assert torch.equal(_rollout("cpu"), _rollout("cpu")) and not torch.equal(_rollout("cpu"), _rollout("cpu", seed=1))
    env = BatchedCartPole(4)
    for _ in range(5):
        env.step(torch.ones(4, 1))
    before = env.state.clone()
    obs = env.reset(torch.tensor([1, 3]))
    assert obs.shape == (4, 5)
    assert torch.equal(env.state[[0, 2]], before[[0, 2]]) and env.t.tolist() == [5, 0, 5, 0]
    assert (env.state[[1, 3]] - before[[1, 3]]).abs().min() > 0 and env.state[[1, 3], 0].abs().max() < 0.1

@pytest.mark.parametrize("device", DEVICES or [pytest.param("cuda", marks=pytest.mark.skip("no GPU"))])
def test_device_matches_cpu(device):
    on_device, on_cpu = _rollout(device), _rollout("cpu")
    assert torch.allclose(on_device, on_cpu, atol=1e-4)
    env = BatchedCartPole(4, device=device)
    assert env.state.device.type == device and all(v.device.type == device for v in env.params.values())

def test_swingup_reward_lies_in_zero_one_is_one_upright_and_near_zero_hanging():
    env = BatchedCartPole(1000, task="swingup", episode_steps=1000)
    g = torch.Generator().manual_seed(2)
    env.state = (torch.rand(1000, 4, generator=g) * 2 - 1) * torch.tensor([2.4, np.pi, 5.0, 10.0])
    _, r, *_ = env.step(torch.randn(1000, 1, generator=g) * 3)  # commands beyond ±1 too
    assert r.min() >= 0 and r.max() <= 1
    for theta, check in ((0.0, lambda r: abs(r - 1) < 1e-6), (np.pi, lambda r: r < 0.05)):
        one = BatchedCartPole(1, task="swingup")
        one.state = torch.tensor([[0.0, theta, 0.0, 0.0]])
        assert check(one.step(torch.zeros(1, 1))[1].item()), theta

def test_swingup_driving_off_the_rail_earns_less_than_hanging_still():
    def first_episode(command):  # (return, terminated) of each environment's first episode
        env = BatchedCartPole(32, task="swingup", seed=3)
        ret, failed, done = torch.zeros(32), torch.zeros(32, dtype=torch.bool), torch.zeros(32, dtype=torch.bool)
        for _ in range(env.episode_steps):
            _, _, term, trunc, info = env.step(torch.full((32, 1), command))
            first = (term | trunc) & ~done
            ret, failed, done = torch.where(first, info["episode_return"], ret), failed | (first & term), done | first
        return ret, failed
    off, crashed = first_episode(1.0)
    still, hung_on = first_episode(0.0)
    assert crashed.all() and not hung_on.any() and off.max() < still.min(), (off.max(), still.min())

def test_the_docstring_states_the_reward_floor_exactly_and_what_it_does_not_guarantee():
    # the floor holds: every step that does not end the episode earns at least 0.04, whatever the state and command
    env = BatchedCartPole(1000, task="swingup", episode_steps=1000)
    g = torch.Generator().manual_seed(5)
    env.state = (torch.rand(1000, 4, generator=g) * 2 - 1) * torch.tensor([2.3, np.pi, 5.0, 10.0])
    _, r, term, *_ = env.step(torch.randn(1000, 1, generator=g) * 3)
    assert (r[~term] >= 0.04 - 1e-6).all() and (~term).sum() > 900
    # and the docstring says only that: not that every policy that leaves the rail earns less than every one that
    # stays (Part 14 measured policies that drive off the rail earning 22-46, against about 10 for hanging still)
    doc = " ".join(BatchedCartPole.__doc__.split())
    assert "Every step on the rail earns at least 0.04" in doc and "22 to 46" in doc
    assert "can never pay" not in doc and "worth more" not in doc
