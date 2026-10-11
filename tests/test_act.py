import numpy as np, pytest, torch
from r101.learn.act import *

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
        assert set(parts) == {"l1", "kl"} and all(isinstance(v, float) for v in parts.values())

def test_chunk_mlp_has_the_same_call_as_act_without_a_latent():
    model = ChunkMLP(4, 2, 16)
    pred, mu, logvar = model(torch.randn(3, 4))
    assert pred.shape == (3, 16, 2) and mu is None and logvar is None
    assert model.sample(torch.randn(3, 4)).shape == (3, 16, 2)
    loss, parts = act_loss(pred, torch.zeros_like(pred), None, mu, logvar)
    assert parts["kl"] == 0.0 and torch.isclose(loss, pred.abs().mean())

def test_act_loss_ignores_padded_steps_and_adds_beta_times_the_kl():
    torch.manual_seed(0)
    pred, chunk = torch.randn(4, 8, 2), torch.randn(4, 8, 2)
    mask = torch.zeros(4, 8, dtype=torch.bool); mask[0, 5:] = True; mask[2, 1:] = True
    mu, logvar = torch.randn(4, 3), torch.randn(4, 3)
    loss, parts = act_loss(pred, chunk, mask, mu, logvar, beta=0.0)
    expected = (pred - chunk).abs()[~mask].mean()
    assert torch.isclose(loss, expected) and abs(parts["l1"] - expected.item()) < 1e-6
    junk_pred, junk_chunk = pred.clone(), chunk.clone()
    junk_pred[mask], junk_chunk[mask] = 100.0, -100.0                     # padded steps can hold anything
    assert torch.isclose(act_loss(junk_pred, junk_chunk, mask, mu, logvar, beta=0.0)[0], loss)
    kl = 0.5 * (mu**2 + logvar.exp() - 1 - logvar).sum(1).mean()
    loss10, parts10 = act_loss(pred, chunk, mask, mu, logvar, beta=10.0)
    assert torch.isclose(loss10, expected + 10 * kl) and abs(parts10["kl"] - kl.item()) < 1e-5
    assert act_loss(pred, chunk, mask, torch.zeros(4, 3), torch.zeros(4, 3))[1]["kl"] == 0.0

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
        assert loss()[1]["l1"] < 0.01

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
    with pytest.raises(ValueError):
        ChunkExecutor(lambda obs: chunk, 2, mode="receding", execute=3)

# --- The notebook pastes these sources ---------------------------------------------------------------------------
def test_pasted_sources_run_in_a_namespace_with_only_np_torch_nn_f_and_dataclass():
    import inspect
    from dataclasses import dataclass
    import torch.nn as nn, torch.nn.functional as F
    import r101.learn.act as act
    namespace = {"np": np, "torch": torch, "nn": nn, "F": F, "dataclass": dataclass}
    for name in act.__all__:
        exec(inspect.getsource(getattr(act, name)), namespace)
    episode = np.repeat(np.arange(3), [4, 7, 5])
    obs, act_ = np.random.default_rng(0).normal(size=(16, 4)), np.random.default_rng(1).normal(size=(16, 2))
    for a, b in zip(namespace["make_chunks"](obs, act_, episode, 6), make_chunks(obs, act_, episode, 6)):
        assert np.array_equal(a, b)
    torch.manual_seed(0); pasted = namespace["ACT"](4, 2, 6, d_model=32)
    torch.manual_seed(0); imported = ACT(4, 2, 6, d_model=32)
    x = torch.randn(3, 4)
    assert torch.allclose(pasted.sample(x), imported.sample(x))
    run = namespace["ChunkExecutor"](lambda o: np.full((6, 2), 0.3), 6, mode="ensemble")
    assert np.allclose(run(None), 0.3)
