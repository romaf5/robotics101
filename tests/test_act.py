import numpy as np, pytest, torch
from r101.learn.act import *
from r101.learn.bc import Normalizer

@pytest.fixture(autouse=True, scope="module")
def few_threads():
    """Networks this small run fastest on one CPU thread, and then do not fight other jobs on the machine."""
    threads = torch.get_num_threads(); torch.set_num_threads(1)
    yield
    torch.set_num_threads(threads)

# --- make_chunks -------------------------------------------------------------------------------------------------
def test_make_chunks_pads_with_the_last_action_and_masks_past_each_episode_end():
    act = np.arange(16.0).reshape(8, 2)                                   # row i is [2i, 2i + 1]
    obs = np.arange(24.0).reshape(8, 3)
    episode = np.array([5, 5, 5, 2, 2, 2, 2, 2])                          # two episodes, of 3 and 5 steps
    o, chunks, mask = make_chunks(obs, act, episode, 4)
    assert o.shape == (8, 3) and chunks.shape == (8, 4, 2) and mask.shape == (8, 4) and mask.dtype == bool
    assert np.array_equal(o, obs)
    rows = lambda c: (c[:, 0] / 2).astype(int).tolist()                   # which act row each chunk step holds
    assert rows(chunks[0]) == [0, 1, 2, 2] and mask[0].tolist() == [False, False, False, True]
    assert rows(chunks[2]) == [2, 2, 2, 2] and mask[2].tolist() == [False, True, True, True]
    assert rows(chunks[3]) == [3, 4, 5, 6] and not mask[3].any()
    assert rows(chunks[4]) == [4, 5, 6, 7] and not mask[4].any()
    assert rows(chunks[6]) == [6, 7, 7, 7] and mask[6].tolist() == [False, False, True, True]
    assert rows(chunks[7]) == [7, 7, 7, 7] and mask[7].tolist() == [False, True, True, True]
    assert np.array_equal(chunks[0, 3], act[2])                           # padding repeats the episode's last action
    _, c1, m1 = make_chunks(obs, act, episode, 1)
    assert np.array_equal(c1[:, 0], act) and not m1.any()

def test_make_chunks_on_demonstrations_never_mixes_episodes():
    rng = np.random.default_rng(0)
    lengths = rng.integers(3, 30, 20)
    episode = np.repeat(np.arange(20), lengths)
    act = np.column_stack([episode, np.concatenate([np.arange(n) for n in lengths])]).astype(float)
    _, chunks, mask = make_chunks(np.zeros((len(act), 4)), act, episode, 16)
    assert np.all(chunks[:, :, 0] == episode[:, None])                    # every step from its own episode
    t, n = act[:, 1].astype(int), lengths[episode]
    assert np.array_equal((~mask).sum(1), np.minimum(16, n - t))          # unpadded steps = steps left in the episode
    assert np.all(chunks[:, :, 1] == np.minimum(t[:, None] + np.arange(16), n[:, None] - 1))

# --- Networks and loss -------------------------------------------------------------------------------------------
def test_act_forward_shapes_with_and_without_the_chunk():
    torch.manual_seed(0)
    model = ACT(4, 2, 16, d_model=64, n_heads=4, n_layers=2, latent_dim=8)
    obs, chunk = torch.randn(5, 4), torch.randn(5, 16, 2)
    mask = torch.zeros(5, 16, dtype=torch.bool); mask[:, 10:] = True
    pred, mu, logvar = model(obs, chunk, mask)
    assert pred.shape == (5, 16, 2) and mu.shape == (5, 8) and logvar.shape == (5, 8)
    pred0, mu0, logvar0 = model(obs)                                      # no chunk: the prior, z = 0
    assert pred0.shape == (5, 16, 2) and torch.all(mu0 == 0) and torch.all(logvar0 == 0)
    assert torch.allclose(model.sample(obs), pred0, atol=1e-6)
    z = torch.randn(5, 8)
    assert not torch.allclose(model.sample(obs, z), pred0)
    assert torch.allclose(model.sample(obs, z), model.decode(obs, z), atol=1e-6)
    model.eval()                                                          # eval: the posterior mean, deterministic
    assert torch.equal(model(obs, chunk, mask)[0], model(obs, chunk, mask)[0])
    # padded steps are not attended to: changing them leaves the posterior unchanged
    changed = chunk.clone(); changed[:, 10:] = 5.0
    assert torch.allclose(model.encode(obs, chunk, mask)[0], model.encode(obs, changed, mask)[0], atol=1e-5)
    assert not torch.allclose(model.encode(obs, chunk)[0], model.encode(obs, changed)[0], atol=1e-3)

def test_gradients_reach_every_parameter_of_act_and_chunk_mlp():
    torch.manual_seed(0)
    obs, chunk = torch.randn(6, 4), torch.randn(6, 16, 2)
    mask = torch.zeros(6, 16, dtype=torch.bool); mask[:3, 12:] = True
    for model in (ACT(4, 2, 16, d_model=32, latent_dim=4), ChunkMLP(4, 2, 16)):
        pred, mu, logvar = model(obs, chunk, mask)
        loss, parts = act_loss(pred, chunk, mask, mu, logvar, beta=1.0)
        loss.backward()
        for name, p in model.named_parameters():
            assert p.grad is not None and p.grad.abs().sum() > 0, name
        assert set(parts) == {"recon", "kl"} and all(isinstance(v, float) for v in parts.values())

def test_chunk_mlp_has_the_same_call_as_act_without_a_latent():
    model = ChunkMLP(4, 2, 16)
    pred, mu, logvar = model(torch.randn(3, 4))
    assert pred.shape == (3, 16, 2) and mu is None and logvar is None
    assert model.sample(torch.randn(3, 4)).shape == (3, 16, 2)
    loss, parts = act_loss(pred, torch.zeros_like(pred), None, mu, logvar, beta=1.0)
    assert parts["kl"] == 0.0 and torch.isclose(loss, pred.abs().mean())

def test_act_loss_ignores_padded_steps_and_adds_beta_times_the_kl():
    torch.manual_seed(0)
    pred, chunk = torch.randn(4, 8, 2), torch.randn(4, 8, 2)
    mask = torch.zeros(4, 8, dtype=torch.bool); mask[0, 5:] = True; mask[2, 1:] = True
    mu, logvar = torch.randn(4, 3), torch.randn(4, 3)
    loss, parts = act_loss(pred, chunk, mask, mu, logvar, beta=0.0)
    expected = (pred - chunk).abs()[~mask].mean()
    assert torch.isclose(loss, expected) and abs(parts["recon"] - expected.item()) < 1e-6
    junk_pred, junk_chunk = pred.clone(), chunk.clone()
    junk_pred[mask], junk_chunk[mask] = 100.0, -100.0                     # padded steps can hold anything
    assert torch.isclose(act_loss(junk_pred, junk_chunk, mask, mu, logvar, beta=0.0)[0], loss)
    kl = 0.5 * (mu**2 + logvar.exp() - 1 - logvar).sum(1).mean()
    loss10, parts10 = act_loss(pred, chunk, mask, mu, logvar, beta=10.0)
    assert torch.isclose(loss10, expected + 10 * kl) and abs(parts10["kl"] - kl.item()) < 1e-5
    assert act_loss(pred, chunk, mask, torch.zeros(4, 3), torch.zeros(4, 3), beta=1.0)[1]["kl"] == 0.0

def test_act_loss_has_no_default_kl_weight():
    # the paper's 10 collapses the latent on Reach2D and act_train uses 0.01: a caller has to choose
    pred = torch.zeros(2, 4, 2)
    with pytest.raises(TypeError, match="beta"):
        act_loss(pred, pred, None, torch.zeros(2, 3), torch.zeros(2, 3))

def test_with_beta_zero_act_overfits_32_chunks():
    # 32 steps of four smooth, demonstration-like episodes; chunks run past every episode's end
    torch.manual_seed(0); rng = np.random.default_rng(0)
    lengths = [10, 6, 9, 7]; episode = np.repeat(np.arange(4), lengths)
    t = np.concatenate([np.arange(n) for n in lengths]); phase = rng.uniform(0, 6, 4)[episode]
    act = 0.8 * np.column_stack([np.sin(0.3 * t + phase), np.cos(0.2 * t + 2 * phase)])
    obs = np.column_stack([np.cos(phase), np.sin(phase), t / 10, np.ones_like(t)])
    obs, chunks, mask = make_chunks(obs, act, episode, 16)
    obs, chunks, mask = torch.tensor(obs, dtype=torch.float32), torch.tensor(chunks, dtype=torch.float32), \
        torch.tensor(mask)
    model = ACT(4, 2, 16, d_model=64)          # d_model 128 also gets there, in twice the time
    opt = torch.optim.Adam(model.parameters(), lr=1.5e-3)
    anneal = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 400)   # L1's steps do not shrink near the optimum
    def loss():
        pred, mu, logvar = model(obs, chunks, mask)
        return act_loss(pred, chunks, mask, mu, logvar, beta=0.0)
    for _ in range(400):
        value, _ = loss()
        opt.zero_grad(); value.backward(); opt.step(); anneal.step()
    model.eval()
    with torch.no_grad():
        assert loss()[1]["recon"] < 0.01

# --- ChunkExecutor -----------------------------------------------------------------------------------------------
class Planner:
    """A chunk function that counts its calls; obs[0] is the step, and the plan is traj[step : step + h]."""
    def __init__(self, traj, h):
        self.traj, self.h, self.calls = traj, h, 0
    def __call__(self, obs):
        self.calls += 1
        return self.traj[int(obs[0]):int(obs[0]) + self.h]

def test_receding_executes_each_chunk_open_loop_for_execute_steps():
    chunk = np.linspace(-0.9, 0.9, 32).reshape(16, 2)
    calls = []
    run = ChunkExecutor(lambda obs: calls.append(obs.copy()) or chunk, 16, mode="receding", execute=8)
    out = np.array([run(np.array([t, 0.0])) for t in range(20)])
    assert len(calls) == 3 and [c[0] for c in calls] == [0, 8, 16]       # planned at steps 0, 8, 16
    assert np.array_equal(out, np.vstack([chunk[:8], chunk[:8], chunk[:4]]))
    assert isinstance(out[0], np.ndarray) and out[0].shape == (2,)
    whole = ChunkExecutor(lambda obs: chunk, 16, mode="receding", execute=16)
    assert np.array_equal(np.array([whole(None) for _ in range(16)]), chunk)
    run.reset(); calls.clear()                                            # a new episode plans at once
    assert np.array_equal(run(np.array([99.0, 0.0])), chunk[0]) and len(calls) == 1

def test_ensemble_plans_every_step_and_follows_a_consistent_plan():
    traj = np.linspace(-1, 1, 2 * 60).reshape(60, 2)
    planner = Planner(traj, 16)
    run = ChunkExecutor(planner, 16, mode="ensemble", ensemble_k=0.01)
    out = np.array([run(np.array([t])) for t in range(30)])
    assert planner.calls == 30 and np.allclose(out, traj[:30])          # every plan agrees, so the mean is the plan
    assert len(run.plans) == 16                                           # only plans that still cover this step
    run.reset()
    assert run.plans == [] and np.allclose(run(np.array([5])), traj[5])

def test_ensemble_weighs_the_oldest_prediction_most():
    calls = []
    def planner(obs):
        calls.append(None)
        return np.full((4, 2), 0.05 * len(calls))                         # plan n says 0.05 n for every step
    run = ChunkExecutor(planner, 4, mode="ensemble", ensemble_k=1.0)
    run(None)
    a = run(None)                                                         # plans 1 (older) and 2 (newer)
    w = np.exp(-1.0 * np.arange(2))
    assert np.allclose(a, (w @ [0.05, 0.1]) / w.sum()) and a[0] < 0.075
    for _ in range(10):
        a = run(None)                                                     # only the last 4 plans cover a step
    w = np.exp(-np.arange(4.0))
    assert np.allclose(a, (w @ (0.05 * np.arange(9, 13))) / w.sum())

def test_executor_cleans_non_finite_and_out_of_range_actions_and_checks_its_arguments():
    chunk = np.array([[np.nan, 3.0], [-np.inf, -0.5]])
    for mode in ("receding", "ensemble"):
        run = ChunkExecutor(lambda obs: chunk, 2, mode=mode, execute=2)
        assert np.array_equal(run(None), [0.0, 1.0])
    run = ChunkExecutor(lambda obs: chunk, 2, execute=2)
    assert [run(None).tolist() for _ in range(2)] == [[0.0, 1.0], [0.0, -0.5]]
    with pytest.raises(ValueError):
        ChunkExecutor(lambda obs: chunk, 2, mode="sometimes")
    for execute in (3, 0, 1.5, float("inf"), float("nan"), "2", None):    # an integer from 1 to the horizon
        with pytest.raises(ValueError, match="execute"):
            ChunkExecutor(lambda obs: chunk, 2, mode="receding", execute=execute)
    run = ChunkExecutor(lambda obs: chunk, 2, mode="ensemble", execute=1.5)   # ensemble mode does not use it
    assert np.array_equal(run(None), [0.0, 1.0])
    ChunkExecutor(lambda obs: chunk, 2, execute=2.0)                      # a whole number is a whole number

# --- Training, checkpoints, devices ------------------------------------------------------------------------------
def tiny_demos():
    """Ten short episodes of a smooth 2-D motion that depends on the observation."""
    rng = np.random.default_rng(0)
    lengths = rng.integers(8, 14, 10); episode = np.repeat(np.arange(10), lengths)
    t = np.concatenate([np.arange(n) for n in lengths]); phase = rng.uniform(0, 6, 10)[episode]
    obs = np.column_stack([np.cos(phase), np.sin(phase), t / 10, np.ones_like(t)])
    act = 0.8 * np.column_stack([np.sin(0.3 * t + phase), np.cos(0.2 * t + phase)])
    return obs, act, episode

def test_act_train_returns_a_model_normalizers_and_a_falling_loss():
    obs, act, episode = tiny_demos()
    for use_latent, kind in ((True, ACT), (False, ChunkMLP)):
        model, normalizers, log = act_train(obs, act, episode, 8, epochs=30, batch_size=32, device="cpu",
                                            use_latent=use_latent, **({"d_model": 32} if use_latent else {}))
        assert isinstance(model, kind) and not model.training and set(normalizers) == {"obs", "act"}
        assert len(log["loss"]) == len(log["recon"]) == len(log["kl"]) == 30 and log["seconds"] > 0
        assert log["recon"][-1] < 0.5 * log["recon"][0] and np.all(np.isfinite(log["loss"]))
        assert (log["kl"][-1] > 0) == use_latent
        chunk = act_chunk_fn(model, normalizers, sample_z=False)(obs[0])
        assert chunk.shape == (8, 2) and chunk.dtype.kind == "f" and np.all(np.abs(chunk) <= 1)
    print(f"act_train, 30 tiny epochs: {log['seconds']:.1f} s")

def test_act_train_is_seeded_and_takes_the_mse_loss():
    obs, act, episode = tiny_demos()
    run = lambda **kw: act_train(obs, act, episode, 8, epochs=2, batch_size=32, device="cpu", d_model=32, **kw)
    a, b, c = run(seed=3), run(seed=3), run(seed=4)
    x = torch.tensor(a[1]["obs"](obs[:5]))
    assert torch.equal(a[0].sample(x), b[0].sample(x)) and not torch.equal(a[0].sample(x), c[0].sample(x))
    assert run(recon="mse")[2]["recon"][-1] != a[2]["recon"][-1]
    with pytest.raises(KeyError):
        run(recon="huber")

def test_act_chunk_fn_samples_z_reproducibly_and_cleans_its_output():
    torch.manual_seed(0)
    model = ACT(4, 2, 6, d_model=32)
    big = {"obs": Normalizer(), "act": Normalizer(0.0, 10.0)}            # actions scaled up 10x: they clip
    o = np.ones(4)
    assert np.all(np.abs(act_chunk_fn(model, big, sample_z=False)(o)) == 1)
    norms = {"obs": Normalizer(), "act": Normalizer(0.0, 0.1)}
    mean = act_chunk_fn(model, norms, sample_z=False)                     # z = 0
    assert np.array_equal(mean(o), mean(o)) and np.all(np.abs(mean(o)) < 1)
    first, second = act_chunk_fn(model, norms, sample_z=True, seed=1), act_chunk_fn(model, norms, sample_z=True, seed=1)
    draws = [first(o) for _ in range(3)]
    assert not np.array_equal(draws[0], draws[1])                        # a fresh z for every chunk
    assert all(np.array_equal(d, second(o)) for d in draws)              # the same draws for the same seed
    assert act_chunk_fn(ChunkMLP(4, 2, 6), norms, sample_z=True)(o).shape == (6, 2)

def test_act_chunk_fn_samples_z_by_default():
    torch.manual_seed(0)
    model = ACT(4, 2, 6, d_model=32)
    norms = {"obs": Normalizer(), "act": Normalizer(0.0, 0.1)}
    o = np.ones(4)
    a, b, a_again = (act_chunk_fn(model, norms, seed=s) for s in (1, 2, 1))
    assert not np.array_equal(a(o), b(o))                                 # different seeds, different z, different plans
    assert np.array_equal(a_again(o), act_chunk_fn(model, norms, sample_z=True, seed=1)(o))   # the default is sampling
    assert np.array_equal(act_chunk_fn(model, norms, seed=1)(o), act_chunk_fn(model, norms, seed=1)(o))
    assert not np.array_equal(act_chunk_fn(model, norms, seed=1)(o), act_chunk_fn(model, norms, sample_z=False)(o))

def test_checkpoints_round_trip_and_a_missing_one_names_the_command(tmp_path):
    obs, act, episode = tiny_demos()
    for use_latent in (True, False):
        kwargs = {"d_model": 32, "latent_dim": 4} if use_latent else {"hidden": (16,)}
        model, normalizers, _ = act_train(obs, act, episode, 8, epochs=1, batch_size=32, device="cpu",
                                          use_latent=use_latent, **kwargs)
        path = tmp_path / "sub" / "reach_act.pt"
        save_act(path, model, normalizers, {"horizon": 8, "epochs": 1}, {"success": 0.9})
        loaded, norms, config, metrics = load_act(path, device="cpu")
        assert type(loaded) is type(model) and not loaded.training and config["horizon"] == 8
        assert metrics == {"success": 0.9} and config["model"]["kind"] == type(model).__name__
        x = torch.tensor(normalizers["obs"](obs[:5]))
        z = torch.randn(5, 4)
        assert torch.equal(loaded.sample(x, z), model.sample(x, z))
        assert np.array_equal(norms["act"].std, normalizers["act"].std)
        raw = torch.load(path, map_location="cpu", weights_only=True)
        assert set(raw) == {"state_dict", "config", "metrics"}
    with pytest.raises(FileNotFoundError, match=r"reach_chunk\.pt.*python tools/train/nb4\.py reach_chunk"):
        load_act(tmp_path / "reach_chunk.pt")

DEVICES = ["cpu"] + ["cuda"] * torch.cuda.is_available() + ["mps"] * torch.backends.mps.is_available()

@pytest.mark.parametrize("device", DEVICES)
def test_act_trains_and_acts_on_every_device(device, tmp_path):
    obs, act, episode = tiny_demos()
    for use_latent in (True, False):
        model, normalizers, log = act_train(obs, act, episode, 8, epochs=2, batch_size=32, device=device,
                                            use_latent=use_latent, **({"d_model": 32} if use_latent else {}))
        assert all(p.device.type == device and p.dtype == torch.float32 for p in model.parameters())
        assert np.all(np.isfinite(log["loss"]))
        for sample_z in (False, True):
            run = ChunkExecutor(act_chunk_fn(model, normalizers, device, sample_z=sample_z), 8, mode="ensemble")
            a = run(obs[0])
            assert isinstance(a, np.ndarray) and a.shape == (2,) and np.all(np.isfinite(a))
        save_act(tmp_path / "d.pt", model, normalizers, {}, {})
        loaded, *_ = load_act(tmp_path / "d.pt", device=device)
        assert next(loaded.parameters()).device.type == device
        x = torch.tensor(normalizers["obs"](obs[:3]), device=device)
        assert torch.allclose(loaded.sample(x).cpu(), model.sample(x).cpu(), atol=1e-6)
        if device != "cpu":                                               # the same function as on the CPU
            cpu, *_ = load_act(tmp_path / "d.pt", device="cpu")
            assert torch.allclose(cpu.sample(x.cpu()), model.sample(x).cpu(), atol=1e-4)

# --- What chunking does on the reaching task (slow: each test trains on 200 demonstrations) ----------------------
# Measured on demonstration seeds 0, 1, 2 (ChunkMLP) and 0, 1, 2, 5 (ACT) with 100 evaluation episodes each (see the
# task reports); these tests fix seed 1. Evaluation starts come from rollout(seed=1000 + SEED), a stream disjoint
# from the demonstrations' (collect_reach_demos draws from children of SeedSequence(seed)). Chunks of 16 run open
# loop to their end.
from r101.envs.reach2d import GOAL, OBSTACLE, START, Reach2D, collect_reach_demos, rollout

SEED, H = 1, 16
ACT_REACH = dict(epochs=40, beta=0.01, d_model=32)                       # about 2 to 3 minutes on one CPU thread
MLP_REACH = dict(epochs=100, use_latent=False)                            # about 15 s

def train_reach(sides=(-1, 1), **kw):
    demos = collect_reach_demos(200, seed=SEED, sides=sides)
    return act_train(demos["obs"], demos["action"], demos["episode"], H, device="cpu", seed=SEED, **kw)

def reach_eval(model, norms, sample_z, episodes=100):
    run = ChunkExecutor(act_chunk_fn(model, norms, sample_z=sample_z, seed=SEED), H, mode="receding", execute=H)
    return rollout(run, episodes, seed=1000 + SEED)

def sides(result):
    return {side: float(np.mean(result["sides"] == s)) for side, s in (("left", -1), ("right", 1))}

@pytest.fixture(scope="module")
def chunk_mlp_two_sided():
    model, norms, log = train_reach(**MLP_REACH)
    print(f"ChunkMLP: {log['seconds']:.0f} s")
    return model, norms, reach_eval(model, norms, sample_z=False)   # ChunkMLP has no z

@pytest.mark.slow
def test_a_chunk_mlp_plans_the_mean_of_the_two_sides_into_the_obstacle(chunk_mlp_two_sided):
    model, norms, result = chunk_mlp_two_sided
    print("ChunkMLP, two sides:", {k: result[k] for k in ("success", "collision")}, sides(result))
    assert result["collision"] >= 0.6                                    # measured 0.99 (seeds 0-2: 0.99 0.99 0.81)
    # the plan made at the start: past the fork the demonstrations swerve hard left or right, the plan barely does
    demos = collect_reach_demos(200, seed=SEED)
    starts = demos["obs"][np.flatnonzero(np.diff(demos["episode"], prepend=-1))]
    swerve = lambda chunks: np.abs(chunks[:, 9:, 0].sum(1))              # sideways travel over steps 9-15
    _, demo_chunks, _ = make_chunks(demos["obs"], demos["action"], demos["episode"], H)
    planned = np.array([act_chunk_fn(model, norms, sample_z=False)(o) for o in starts[:20]])
    first = demo_chunks[np.flatnonzero(np.diff(demos["episode"], prepend=-1))]
    assert np.median(swerve(planned)) < 0.25 * np.median(swerve(first))

@pytest.mark.slow
def test_a_chunk_mlp_on_one_side_alone_succeeds():
    result = reach_eval(*train_reach(sides=(-1,), **MLP_REACH)[:2], sample_z=False)
    print("ChunkMLP, left only:", result["success"])
    assert result["success"] >= 0.9                                      # measured 1.00 on seeds 0-2

@pytest.fixture(scope="module")
def act_two_sided():
    return train_reach(**ACT_REACH)

def stem_posterior(model, norms):
    """Posterior means (rows, latent_dim) of the demonstrations' stem rows (before the fork), and their sides."""
    demos = collect_reach_demos(200, seed=SEED)
    first = np.flatnonzero(np.diff(demos["episode"], prepend=-1))
    on_stem = np.arange(len(demos["episode"])) - first[demos["episode"]] < 9   # the fork falls at step 9
    _, chunks, mask = make_chunks(demos["obs"], demos["action"], demos["episode"], H)
    with torch.no_grad():
        mu, _ = model.encode(torch.as_tensor(norms["obs"](demos["obs"])), torch.as_tensor(norms["act"](chunks)),
                             torch.as_tensor(mask))
    return mu.numpy()[on_stem], demos["side"][demos["episode"]][on_stem]

def side_axis(mu, side):
    """Each side's mean posterior, and the unit vector from the left one to the right one."""
    left, right = mu[side == -1].mean(0), mu[side == 1].mean(0)
    return left, right, (right - left) / np.linalg.norm(right - left)

@pytest.mark.slow
def test_act_with_a_light_kl_weight_succeeds_and_samples_both_sides(act_two_sided, chunk_mlp_two_sided):
    model, norms, log = act_two_sided
    sampled, zero = reach_eval(model, norms, sample_z=True), reach_eval(model, norms, sample_z=False)
    # z = 0 is printed, not asserted: it lies in the gap between the two sides' posteriors, where the decoder
    # switches side, so training decides by accident what it decodes to (success on seeds 0 1 2 5: 0.51 1.00 0.94 0.60)
    print(f"ACT beta=0.01: {log['seconds']:.0f} s, KL {log['kl'][-1]:.2f} nats; sampled z {sampled['success']:.2f}"
          f" {sides(sampled)}; z = 0 {zero['success']:.2f} {sides(zero)}")
    assert log["kl"][-1] > 0.2                                            # measured 0.87 0.95 0.83 0.92 nats
    # measured on seeds 0 1 2 5: success 0.92 0.96 0.95 0.93, the rarer side 0.37 0.33 0.42 0.45
    assert sampled["success"] >= 0.8 and min(sides(sampled).values()) >= 0.2
    assert sampled["success"] - chunk_mlp_two_sided[2]["success"] >= 0.3  # ChunkMLP: 0.01

@pytest.mark.slow
def test_act_posterior_puts_the_sides_either_side_of_the_origin_and_each_side_decodes_to_its_way_round(act_two_sided):
    model, norms, _ = act_two_sided
    mu, side = stem_posterior(model, norms)
    left, right, u = side_axis(mu, side)
    agree = np.mean(np.sign(mu @ u) == side)
    print(f"stem posterior means along the left-right axis: left {left @ u:.2f}, right {right @ u:.2f}; the sign"
          f" agrees with the side on {agree:.3f} of rows")
    assert agree > 0.9                                                    # measured 1.000 on seeds 0 1 2 5
    assert left @ u < 0 < right @ u                                       # the prior's mean lies between the sides
    # a collapsed latent (beta 10) still splits by sign (0.85-0.98) but at a scale the decoder ignores; the gap, in
    # the prior's standard deviations, and the decoded plans tell the two apart
    assert right @ u - left @ u > 1.0                                     # measured 2.21-2.46 (beta 10: below 0.02)
    # decoded from the start with z at each side's mean posterior, the plan run open loop ends beside the obstacle,
    # beyond its edge (x 0.36 or 0.64) on that side: measured x 0.19-0.20 (left) and 0.80-0.81 (right)
    x = torch.as_tensor(norms["obs"](np.concatenate([START, GOAL])[None]))
    for z, s in ((left, -1), (right, 1)):
        with torch.no_grad():
            plan = np.clip(norms["act"].inverse(model.decode(x, torch.as_tensor(z[None])).numpy()[0]), -1, 1)
        env = Reach2D(); env.reset(start=START)
        collided = any([env.step(a)[3]["collided"] for a in plan])
        assert not collided and s * (env.pos[0] - OBSTACLE[0]) > OBSTACLE[2], (s, env.pos)

@pytest.mark.slow
def test_with_the_papers_kl_weight_the_latent_collapses_and_act_averages_like_chunk_mlp():
    # the like-for-like control for "the latent is what helps": the same network, epochs and execution as above
    model, norms, log = train_reach(**{**ACT_REACH, "beta": 10.0})
    sampled, zero = reach_eval(model, norms, sample_z=True), reach_eval(model, norms, sample_z=False)
    left, right, u = side_axis(*stem_posterior(model, norms))
    print(f"ACT beta=10: KL {log['kl'][-1]:.5f} nats; gap between the sides' posteriors {right @ u - left @ u:.4f};"
          f" collisions {sampled['collision']:.2f} {zero['collision']:.2f}")
    assert log["kl"][-1] < 0.01                                           # measured 0.0001 nats on seeds 0 1 2 5
    assert right @ u - left @ u < 0.1                                     # measured 0.008-0.013: z carries nothing
    assert sampled["collision"] >= 0.8 and zero["collision"] >= 0.8     # measured 1.00 and 1.00 on seeds 0 1 2 5
    # "averages": the plan decoded at z = 0 from the start barely leaves the centre line (largest sideways distance
    # 0.01-0.03 on seeds 0 1 2 5), while a working latent's side means end 0.30-0.31 to one side of it
    x = torch.as_tensor(norms["obs"](np.concatenate([START, GOAL])[None]))
    with torch.no_grad():
        plan = np.clip(norms["act"].inverse(model.decode(x, torch.zeros(1, model.latent_dim)).numpy()[0]), -1, 1)
    env = Reach2D(); env.reset(start=START)
    sideways = []
    for a in plan:
        env.step(a); sideways.append(abs(env.pos[0] - START[0]))
    assert max(sideways) < 0.1

# --- The notebook pastes these sources ---------------------------------------------------------------------------
def test_pasted_sources_run_in_the_notebook_namespace(tmp_path):
    # The notebook's namespace: np, torch, nn, F, dataclass, time and pathlib, r101.core's pick_device and
    # seed_everything (setup cell), and Normalizer (Part 16); nothing else of this module's imports.
    import inspect, pathlib, time
    from dataclasses import dataclass
    import torch.nn as nn, torch.nn.functional as F
    import r101.learn.act as act
    from r101.core import pick_device, seed_everything
    namespace = {"np": np, "torch": torch, "nn": nn, "F": F, "dataclass": dataclass, "time": time,
                 "pathlib": pathlib, "pick_device": pick_device, "seed_everything": seed_everything,
                 "Normalizer": Normalizer}
    for name in act.__all__:
        exec(inspect.getsource(getattr(act, name)), namespace)
    shown = lambda name: namespace[name]
    # act_train (and through it make_chunks, ACT, ChunkMLP and act_loss as pasted), act_chunk_fn
    o, a, e = tiny_demos()
    for kw in ({"d_model": 32}, {"use_latent": False}):
        pasted = shown("act_train")(o, a, e, 8, epochs=1, batch_size=32, device="cpu", **kw)
        imported = act_train(o, a, e, 8, epochs=1, batch_size=32, device="cpu", **kw)
        assert pasted[2]["loss"] == imported[2]["loss"] and type(pasted[0]).__name__ == type(imported[0]).__name__
        assert np.array_equal(shown("act_chunk_fn")(*pasted[:2])(o[0]), act_chunk_fn(*imported[:2])(o[0]))
    episode = np.repeat(np.arange(3), [4, 7, 5])
    obs, act_ = np.random.default_rng(0).normal(size=(16, 4)), np.random.default_rng(1).normal(size=(16, 2))
    for a, b in zip(shown("make_chunks")(obs, act_, episode, 6), make_chunks(obs, act_, episode, 6)):
        assert np.array_equal(a, b)
    # ACT's encode, decode, forward and sample; ChunkMLP; act_loss
    torch.manual_seed(0); pasted = shown("ACT")(4, 2, 6, d_model=32)
    torch.manual_seed(0); imported = ACT(4, 2, 6, d_model=32)
    x, chunk, z = torch.randn(3, 4), torch.randn(3, 6, 2), torch.randn(3, 16)
    assert torch.allclose(pasted.sample(x), imported.sample(x))
    assert all(torch.allclose(p, i) for p, i in zip(pasted.encode(x, chunk), imported.encode(x, chunk)))
    assert torch.allclose(pasted.decode(x, z), imported.decode(x, z))
    pasted.eval(); imported.eval()                                        # as load_act returns them
    pred, mu, logvar = pasted(x, chunk)
    assert shown("act_loss")(pred, chunk, None, mu, logvar, beta=0.5)[1] == act_loss(pred, chunk, None, mu, logvar,
                                                                                       beta=0.5)[1]
    torch.manual_seed(0); mlp = shown("ChunkMLP")(4, 2, 6)
    torch.manual_seed(0); assert torch.allclose(mlp.sample(x), ChunkMLP(4, 2, 6).sample(x))
    # save_act and load_act, each read by the other's version
    norms = {"obs": Normalizer().fit(o), "act": Normalizer().fit(a)}
    shown("save_act")(tmp_path / "pasted.pt", pasted, norms, {"horizon": 6}, {})
    save_act(tmp_path / "imported.pt", imported, norms, {"horizon": 6}, {})
    assert torch.equal(load_act(tmp_path / "pasted.pt", device="cpu")[0].sample(x, z), pasted.sample(x, z))
    assert torch.equal(shown("load_act")(tmp_path / "imported.pt", device="cpu")[0].sample(x, z), imported.sample(x, z))
    # ChunkExecutor
    run = shown("ChunkExecutor")(lambda o: np.full((6, 2), 0.3), 6, mode="ensemble")
    assert np.allclose(run(None), 0.3)
