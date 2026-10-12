import inspect
from dataclasses import dataclass

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

import r101.learn.diffusion as diffusion
from r101.envs.reach2d import collect_reach_demos
from r101.learn.act import ChunkExecutor, make_chunks
from r101.learn.bc import Normalizer, evaluate_reach
from r101.learn.diffusion import (Denoiser, cosine_schedule, ddim_sample, ddpm_loss, ddpm_sample, flow_loss,
                                  flow_sample, generative_train, load_generative, make_chunk_policy, policy_train,
                                  save_generative, time_embedding, toy_dataset)

RING_RADIUS, RING_STD = 2.0, 0.1  # the "ring" toy: eight Gaussians on a circle (as documented in toy_dataset)


@pytest.fixture(autouse=True)
def one_thread():
    # These networks are tiny: one thread is fastest, and it does not fight other jobs for cores.
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(threads)


def _gen(seed):
    return torch.Generator().manual_seed(seed)


# --------------------------------------------------------------------------------------------- schedule, embedding

def test_cosine_schedule_alpha_bar_is_monotone_from_near_one_to_near_zero():
    T = 100
    s = cosine_schedule(T)
    abar, beta, alpha = s["alpha_bar"], s["beta"], s["alpha"]
    assert abar.shape == beta.shape == alpha.shape == (T + 1,)
    assert abar.dtype == torch.float32
    assert abar[0] == 1.0 and beta[0] == 0.0  # index 0 is clean data
    assert torch.all(abar[1:] < abar[:-1])  # strictly decreasing
    assert abar[1] > 0.99 and abar[T] < 1e-3
    assert abar[T] > 1e-4  # β is capped: DDIM's first jump divides by √ᾱ_T, which must not be ~0
    assert torch.all((beta[1:] > 0) & (beta[1:] < 1))
    assert torch.allclose(alpha, 1 - beta)
    assert torch.allclose(abar, torch.cumprod(alpha, 0), rtol=1e-4, atol=1e-7)


def test_time_embedding_is_sinusoidal_with_one_row_per_time():
    t = torch.tensor([0.0, 0.01, 0.5, 1.0])
    e = time_embedding(t, 64)
    assert e.shape == (4, 64) and torch.isfinite(e).all()
    assert torch.allclose(e.pow(2).sum(1), torch.full((4,), 32.0), atol=1e-4)  # sin² + cos² = 1 per frequency
    assert (e[1] - e[0]).abs().max() > 0.1  # neighbouring DDPM steps are distinguishable
    assert time_embedding(0.3, 16).shape == (1, 16)


# ------------------------------------------------------------------------------------------------------- network

def test_denoiser_without_condition_needs_no_condition_argument():
    model = Denoiser(2, 0, hidden=32, n_blocks=2, time_dim=16)
    x = torch.randn(5, 2)
    assert model(x, torch.rand(5)).shape == (5, 2)
    assert model(x, 0.3).shape == (5, 2)  # one time for the whole batch


def test_conditioned_denoiser_uses_its_condition_and_requires_it():
    model = Denoiser(4, 3, hidden=32, n_blocks=2, time_dim=16)
    x, t = torch.randn(5, 4), torch.rand(5)
    out1, out2 = model(x, t, torch.zeros(5, 3)), model(x, t, torch.ones(5, 3))
    assert out1.shape == (5, 4) and not torch.allclose(out1, out2)
    with pytest.raises(ValueError):
        model(x, t)


@pytest.mark.parametrize("kind", ["ddpm", "flow"])
@pytest.mark.parametrize("cond_dim", [0, 3])
def test_losses_are_finite_scalars_and_reach_every_parameter(kind, cond_dim):
    torch.manual_seed(0)
    model = Denoiser(6, cond_dim, hidden=32, n_blocks=2, time_dim=16)
    x = torch.randn(64, 6)
    cond = torch.randn(64, cond_dim) if cond_dim else None
    loss = ddpm_loss(model, x, cond, cosine_schedule(50)) if kind == "ddpm" else flow_loss(model, x, cond)
    assert loss.shape == () and torch.isfinite(loss)
    loss.backward()
    for name, p in model.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), name
        assert p.grad.abs().max() > 0, name


# ------------------------------------------------------------------------------------------------------ samplers

class GaussianVelocity(nn.Module):
    """The exact flow-matching velocity E[x1 − x0 | x_t = x] for data x1 ~ N(m, diag(s²)) and noise x0 ~ N(0, I)."""

    def __init__(self, m, s):
        super().__init__()
        self.register_buffer("m", torch.as_tensor(m, dtype=torch.float32))
        self.register_buffer("s", torch.as_tensor(s, dtype=torch.float32))
        self.anchor = nn.Parameter(torch.zeros(()))  # gives the samplers a device to read

    def forward(self, x, t, cond=None):
        t = torch.as_tensor(t, dtype=torch.float32).reshape(-1, 1)
        # x_t = (1 − t) x0 + t x1 is Gaussian; regress x1 − x0 on x_t: mean + Cov(x1 − x0, x_t) / Var(x_t) (x − E x_t)
        var = (1 - t) ** 2 + t**2 * self.s**2
        cov = t * self.s**2 - (1 - t)
        return self.m + cov / var * (x - t * self.m)


def test_flow_sample_with_the_optimal_velocity_transports_noise_to_a_gaussian():
    m, s = [2.0, -3.0], [0.5, 2.0]
    x, path = flow_sample(GaussianVelocity(m, s), None, (20000, 2), steps=50, generator=_gen(0), return_path=True)
    assert path.shape == (51, 20000, 2)
    assert torch.equal(path[-1], x)
    assert abs(path[0].mean()) < 0.05 and abs(path[0].std() - 1) < 0.05  # starts at noise
    mean, std = x.mean(0).numpy(), x.std(0).numpy()
    assert np.all(np.abs(mean - m) < 0.05 * np.abs(m)), mean
    assert np.all(np.abs(std - s) < 0.05 * np.abs(s)), std


def _tiny(cond_dim=0, x_dim=2):
    torch.manual_seed(0)
    return Denoiser(x_dim, cond_dim, hidden=32, n_blocks=2, time_dim=16)


def _all_samplers(model, cond, shape, seed):
    sch = cosine_schedule(20)
    return [ddpm_sample(model, cond, shape, sch, generator=_gen(seed)),
            ddim_sample(model, cond, shape, sch, steps=5, generator=_gen(seed)),
            flow_sample(model, cond, shape, steps=5, generator=_gen(seed))]


@pytest.mark.parametrize("cond_dim", [0, 3])
def test_samplers_are_reproducible_given_a_generator(cond_dim):
    model = _tiny(cond_dim)
    cond = torch.randn(7, 3) if cond_dim else None
    a, b, c = (_all_samplers(model, cond, (7, 2), seed) for seed in (1, 1, 2))
    for x, y, z in zip(a, b, c):
        assert x.shape == (7, 2) and torch.isfinite(x).all()
        assert torch.equal(x, y) and not torch.allclose(x, z)


@pytest.mark.parametrize("steps", [1, 3, 5, 7, 10, 20, 100])
def test_ddim_runs_for_any_number_of_steps_and_is_deterministic_given_the_noise(steps):
    model = _tiny()
    sch = cosine_schedule(100)
    x = ddim_sample(model, None, (9, 2), sch, steps=steps, generator=_gen(3))
    assert x.shape == (9, 2) and torch.isfinite(x).all()
    assert torch.equal(x, ddim_sample(model, None, (9, 2), sch, steps=steps, generator=_gen(3)))


def test_samplers_leave_the_model_in_training_mode_if_it_was():
    model = _tiny()
    model.train()
    _all_samplers(model, None, (3, 2), 0)
    assert model.training


# ----------------------------------------------------------------------------------------------------------- toys

@pytest.mark.parametrize("name", ["two_moons", "ring", "two_modes"])
def test_toy_datasets_have_the_right_shape_and_follow_the_rng(name):
    x = toy_dataset(name, 500, np.random.default_rng(0))
    assert x.shape == (500, 2) and x.dtype == np.float32 and np.isfinite(x).all()
    assert np.array_equal(x, toy_dataset(name, 500, np.random.default_rng(0)))
    assert not np.array_equal(x, toy_dataset(name, 500, np.random.default_rng(1)))
    assert np.abs(x).max() < 4


def test_ring_has_eight_equal_modes_on_its_circle():
    x = toy_dataset("ring", 8000, np.random.default_rng(0))
    near, counts = _ring_stats(x)
    assert near > 0.98 and counts.min() > 0.11


def test_unknown_toy_raises():
    with pytest.raises(ValueError, match="ring"):
        toy_dataset("spiral", 10, np.random.default_rng(0))


def _ring_stats(x):
    """Fraction of points within 3 std of their nearest ring mode, and the share of points at each mode."""
    angles = np.arange(8) * 2 * np.pi / 8
    modes = RING_RADIUS * np.stack([np.cos(angles), np.sin(angles)], 1)
    d = np.linalg.norm(np.asarray(x)[:, None, :] - modes[None], axis=2)
    nearest = d.argmin(1)
    near = d.min(1) < 3 * RING_STD
    counts = np.bincount(nearest[near], minlength=8) / len(x)
    return near.mean(), counts


RING_STEPS = 2000  # the notebook's recipe; seeds 0–2 measured ≥ 0.937 near a mode and ≥ 9.6% per mode


@pytest.fixture(scope="module")
def ring_models():
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        x = toy_dataset("ring", 20000, np.random.default_rng(0))
        ddpm, _ = generative_train("ddpm", x, None, steps=RING_STEPS, device="cpu", seed=0)
        flow, _ = generative_train("flow", x, None, steps=RING_STEPS, device="cpu", seed=0)
    finally:
        torch.set_num_threads(threads)
    return ddpm, flow


@pytest.mark.slow
@pytest.mark.parametrize("sampler", ["ddpm-100", "ddim-20", "flow-20"])
def test_trained_samplers_cover_every_ring_mode(ring_models, sampler):
    ddpm, flow = ring_models
    g = _gen(0)
    if sampler == "ddpm-100":
        x = ddpm_sample(ddpm, None, (2000, 2), cosine_schedule(100), generator=g)
    elif sampler == "ddim-20":
        x = ddim_sample(ddpm, None, (2000, 2), cosine_schedule(100), steps=20, generator=g)
    else:
        x = flow_sample(flow, None, (2000, 2), steps=20, generator=g)
    near, counts = _ring_stats(x.numpy())
    assert near >= 0.90, near
    assert counts.min() >= 0.05, counts


# ------------------------------------------------------------------------------------------------------ training

def test_generative_train_is_deterministic_for_a_seed_and_lowers_the_loss():
    x = toy_dataset("two_modes", 2000, np.random.default_rng(0))
    kw = dict(steps=200, batch_size=64, hidden=32, n_blocks=1, device="cpu", seed=3, log_every=50)
    m1, log1 = generative_train("flow", x, None, **kw)
    m2, log2 = generative_train("flow", x, None, **kw)
    assert log1["step"] == [50, 100, 150, 200]
    assert log1["loss"] == log2["loss"]
    assert log1["loss"][-1] < log1["loss"][0]
    assert all(torch.equal(a, b) for a, b in zip(m1.state_dict().values(), m2.state_dict().values()))


def test_generative_train_with_a_condition():
    rng = np.random.default_rng(0)
    cond = rng.normal(size=(500, 3)).astype(np.float32)
    x = cond[:, :2] + 0.1 * rng.normal(size=(500, 2)).astype(np.float32)
    model, log = generative_train("ddpm", x, cond, steps=20, hidden=32, n_blocks=1, device="cpu")
    assert model.config["cond_dim"] == 3 and np.isfinite(log["loss"]).all()


def test_generative_train_rejects_an_unknown_kind():
    with pytest.raises(ValueError, match="flow"):
        generative_train("gan", np.zeros((10, 2), np.float32), None, steps=1)


# --------------------------------------------------------------------------------------------------- checkpoints

def test_checkpoints_round_trip_and_load_with_weights_only(tmp_path):
    model = _tiny(cond_dim=3, x_dim=4)
    path = tmp_path / "toy_flow.pt"
    save_generative(path, model, {"kind": "flow", "T": 100}, {"loss": 0.5})
    raw = torch.load(path, map_location="cpu", weights_only=True)
    assert set(raw) == {"state_dict", "config", "metrics"}
    loaded, config, metrics = load_generative(path)
    assert config["kind"] == "flow" and config["cond_dim"] == 3 and metrics == {"loss": 0.5}
    cond = torch.randn(6, 3)
    a = flow_sample(model, cond, (6, 4), steps=4, generator=_gen(0))
    b = flow_sample(loaded, cond, (6, 4), steps=4, generator=_gen(0))
    assert torch.equal(a, b)


def test_loading_a_missing_checkpoint_names_the_file_and_the_command(tmp_path):
    with pytest.raises(FileNotFoundError) as err:
        load_generative(tmp_path / "ring_flow.pt")
    assert "ring_flow.pt" in str(err.value) and "python tools/train/nb4.py ring_flow" in str(err.value)


# ------------------------------------------------------------------------------------------------------ policies

H = 16  # the chunk length of Parts 17 and 18


@pytest.fixture(scope="module")
def few_demos():
    return collect_reach_demos(6, seed=0)


def _small_policy(demos, kind, **kw):
    kw = {"steps": 20, "hidden": 32, "n_blocks": 1, "device": "cpu", **kw}
    return policy_train(kind, demos["obs"], demos["action"], demos["episode"], H, **kw)


@pytest.mark.parametrize("kind", ["ddpm", "flow"])
def test_policy_train_fits_a_conditioned_denoiser_to_standardised_chunks(few_demos, kind):
    model, normalizers, extras, log = _small_policy(few_demos, kind)
    assert model.config["x_dim"] == H * 2 and model.config["cond_dim"] == 4
    assert extras == {"kind": kind, "horizon": H, "act_dim": 2, "T": 100}
    assert set(normalizers) == {"obs", "act"} and all(isinstance(n, Normalizer) for n in normalizers.values())
    assert np.allclose(normalizers["act"].mean, few_demos["action"].mean(0), atol=1e-5)
    assert np.isfinite(log["loss"]).all() and log["step"][-1] == 20


@pytest.mark.parametrize("kind,steps", [("ddpm", 100), ("ddpm", None), ("ddim", 5), ("flow", 5)])
def test_a_chunk_policy_returns_a_clipped_numpy_plan_for_one_or_many_observations(few_demos, kind, steps):
    model, normalizers, extras, _ = _small_policy(few_demos, "flow" if kind == "flow" else "ddpm")
    chunk_fn = make_chunk_policy(kind, model, normalizers, extras, steps, "cpu")
    plan = chunk_fn(few_demos["obs"][0])
    assert isinstance(plan, np.ndarray) and plan.shape == (H, 2)
    assert np.isfinite(plan).all() and np.abs(plan).max() <= 1.0
    assert chunk_fn(few_demos["obs"][:3]).shape == (3, H, 2)


def test_a_diverging_chunk_policy_gives_zeros_not_nan(few_demos):
    model, normalizers, extras, _ = _small_policy(few_demos, "flow")
    with torch.no_grad():
        model.out[-1].bias.fill_(float("nan"))
    plan = make_chunk_policy("flow", model, normalizers, extras, 5, "cpu")(few_demos["obs"][0])
    assert np.array_equal(plan, np.zeros((H, 2)))


def test_chunk_policies_are_reproducible_given_a_seed(few_demos):
    model, normalizers, extras, _ = _small_policy(few_demos, "ddpm")
    o = few_demos["obs"][0]
    plans = [make_chunk_policy("ddim", model, normalizers, extras, 5, "cpu", seed=s)(o) for s in (1, 1, 2)]
    assert np.array_equal(plans[0], plans[1]) and not np.allclose(plans[0], plans[2])
    chunk_fn = make_chunk_policy("ddim", model, normalizers, extras, 5, "cpu", seed=1)
    assert not np.allclose(chunk_fn(o), chunk_fn(o))  # successive plans draw fresh noise


def test_a_chunk_policy_rejects_a_sampler_its_model_was_not_trained_for(few_demos):
    flow = _small_policy(few_demos, "flow", steps=1)
    ddpm = _small_policy(few_demos, "ddpm", steps=1)
    for kind, (model, normalizers, extras, _) in (("ddim", flow), ("ddpm", flow), ("flow", ddpm), ("gan", ddpm)):
        with pytest.raises(ValueError):
            make_chunk_policy(kind, model, normalizers, extras, 5, "cpu")
    with pytest.raises(ValueError, match="ddim"):
        make_chunk_policy("ddpm", ddpm[0], ddpm[1], ddpm[2], 10, "cpu")  # DDPM takes all T steps


POLICY_STEPS = 3000  # the measured recipe (hidden 256, 3 blocks, 200 two-sided demonstrations)


@pytest.fixture(scope="module")
def reach_policies():
    threads = torch.get_num_threads()
    torch.set_num_threads(1)  # small networks: one thread is fast and does not stall on a busy machine
    try:
        demos = collect_reach_demos(200, seed=0)
        args = (demos["obs"], demos["action"], demos["episode"], H, POLICY_STEPS)
        return {kind: policy_train(kind, *args, device="cpu", seed=0) for kind in ("ddpm", "flow")}
    finally:
        torch.set_num_threads(threads)


@pytest.mark.slow
@pytest.mark.parametrize("sampler,steps", [("ddpm", 100), ("ddim", 20), ("flow", 10)])
@pytest.mark.parametrize("execute", [16, 8])
def test_generative_chunk_policies_reach_the_goal_round_both_sides(reach_policies, sampler, steps, execute):
    # The regression chunk predictor of Part 17 collides on these demonstrations in every episode when it runs its
    # 16 actions open loop; a sampled chunk commits to one side. Measured on demonstration seeds 0–2 (50 episodes
    # each): DDPM-100 100 %, DDIM-20 90–96 %, flow-10 100 % success; each side 34–66 % of episodes.
    model, normalizers, extras, _ = reach_policies["flow" if sampler == "flow" else "ddpm"]
    chunk_fn = make_chunk_policy(sampler, model, normalizers, extras, steps, "cpu")
    result = evaluate_reach(ChunkExecutor(chunk_fn, H, mode="receding", execute=execute), 50, seed=100)
    left, right = np.mean(result["sides"] == -1), np.mean(result["sides"] == 1)
    print(f"{sampler}-{steps} execute {execute}: success {result['success']:.2f}, left {left:.2f}, right {right:.2f}")
    assert result["success"] >= 0.85
    assert left >= 0.25 and right >= 0.25


def test_a_policy_checkpoint_round_trips_with_its_normalizers(few_demos, tmp_path):
    model, normalizers, extras, _ = _small_policy(few_demos, "flow")
    save_generative(tmp_path / "reach_flow.pt", model, extras, {"success": 1.0}, normalizers=normalizers)
    loaded, config, metrics = load_generative(tmp_path / "reach_flow.pt")
    assert metrics == {"success": 1.0} and config["horizon"] == H
    o = few_demos["obs"][0]
    a = make_chunk_policy("flow", model, normalizers, extras, 5, "cpu")(o)
    b = make_chunk_policy("flow", loaded, config["normalizers"], config, 5, "cpu")(o)
    assert np.array_equal(a, b)


# -------------------------------------------------------------------------------------------- devices, notebooks

DEVICES = ["cpu"] + [d for d, ok in (("cuda", torch.cuda.is_available()), ("mps", torch.backends.mps.is_available()))
                     if ok]


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("kind", ["ddpm", "flow"])
def test_training_and_sampling_run_on_every_device(device, kind):
    rng = np.random.default_rng(0)
    x, cond = toy_dataset("two_moons", 300, rng), rng.normal(size=(300, 2)).astype(np.float32)
    model, log = generative_train(kind, x, cond, steps=10, hidden=32, n_blocks=1, device=device)
    assert next(model.parameters()).device.type == device and np.isfinite(log["loss"]).all()
    c = torch.zeros(4, 2, device=device)
    if kind == "ddpm":
        sch = cosine_schedule(20)
        outs = [ddpm_sample(model, c, (4, 2), sch, generator=_gen(0)),
                ddim_sample(model, c, (4, 2), sch, steps=5, generator=_gen(0))]
    else:
        outs = [flow_sample(model, c, (4, 2), steps=5, generator=_gen(0))]
    for out in outs:
        assert out.device.type == device and out.dtype == torch.float32 and torch.isfinite(out).all()
    if device != "cpu":  # the same CPU noise gives nearly the same samples on the CPU
        cpu_model = Denoiser(**model.config).eval()
        cpu_model.load_state_dict({k: v.cpu() for k, v in model.state_dict().items()})
        if kind == "flow":
            ref = flow_sample(cpu_model, c.cpu(), (4, 2), steps=5, generator=_gen(0))
            assert torch.allclose(outs[0].cpu(), ref, atol=1e-3)


@pytest.mark.parametrize("device", DEVICES)
def test_a_chunk_policy_trains_and_plans_on_every_device(device, few_demos):
    model, normalizers, extras, log = _small_policy(few_demos, "flow", steps=5, device=device)
    assert next(model.parameters()).device.type == device and np.isfinite(log["loss"]).all()
    plan = make_chunk_policy("flow", model, normalizers, extras, 5, device)(few_demos["obs"][0])
    assert isinstance(plan, np.ndarray) and plan.shape == (H, 2) and np.isfinite(plan).all()


def test_pasted_sources_run_in_a_namespace_with_only_np_torch_nn_F_and_dataclass():
    # The notebook pastes these sources into cells: they must not need any other module-level name, apart from
    # Normalizer (Part 16) and make_chunks (Part 17), which earlier cells define.
    namespace = {"np": np, "torch": torch, "nn": nn, "F": F, "dataclass": dataclass, "Normalizer": Normalizer,
                 "make_chunks": make_chunks}
    for name in diffusion.__all__:
        exec(inspect.getsource(getattr(diffusion, name)), namespace)
    model = _tiny()
    pasted = namespace["Denoiser"](2, 0, hidden=32, n_blocks=2, time_dim=16)
    pasted.load_state_dict(model.state_dict())
    sch, psch = cosine_schedule(20), namespace["cosine_schedule"](20)
    assert torch.equal(sch["alpha_bar"], psch["alpha_bar"])
    assert torch.equal(ddpm_sample(model, None, (5, 2), sch, generator=_gen(0)),
                       namespace["ddpm_sample"](pasted, None, (5, 2), psch, generator=_gen(0)))
    assert torch.equal(ddim_sample(model, None, (5, 2), sch, 4, generator=_gen(0)),
                       namespace["ddim_sample"](pasted, None, (5, 2), psch, 4, generator=_gen(0)))
    assert torch.equal(flow_sample(model, None, (5, 2), 4, generator=_gen(0)),
                       namespace["flow_sample"](pasted, None, (5, 2), 4, generator=_gen(0)))
    assert np.array_equal(toy_dataset("ring", 5, np.random.default_rng(0)),
                          namespace["toy_dataset"]("ring", 5, np.random.default_rng(0)))
    m, _ = namespace["generative_train"]("flow", toy_dataset("ring", 64, np.random.default_rng(0)), None, steps=3,
                                         hidden=16, n_blocks=1, device="cpu")
    assert isinstance(m, nn.Module)
    demos = collect_reach_demos(3, seed=0)
    args = ("flow", demos["obs"], demos["action"], demos["episode"], H, 3)
    model, norms, extras, _ = policy_train(*args, hidden=16, n_blocks=1, device="cpu")
    pmodel, pnorms, pextras, _ = namespace["policy_train"](*args, hidden=16, n_blocks=1, device="cpu")
    assert extras == pextras and torch.equal(model.inp.weight, pmodel.inp.weight)
    assert np.array_equal(make_chunk_policy("flow", model, norms, extras, 4, "cpu")(demos["obs"][0]),
                          namespace["make_chunk_policy"]("flow", pmodel, pnorms, pextras, 4, "cpu")(demos["obs"][0]))
