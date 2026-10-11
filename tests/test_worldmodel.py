import time

import numpy as np, pytest, torch
from r101.dynamics import cartpole_dynamics
from r101.geometry import wrap_angle
from r101.optimal import discretize, mppi, quadratic_cost
from r101.learn.worldmodel import *

DT = 0.02
F = discretize(cartpole_dynamics, DT)
F1 = lambda x, u: F(x, u[..., 0])                                       # the real system: controls carry an axis of size 1
DEVICES = ["cpu"] + [d for d, ok in (("cuda", torch.cuda.is_available()), ("mps", torch.backends.mps.is_available())) if ok]
LOW, HIGH = np.array([-2.4, -np.pi, -3.0, -8.0]), np.array([2.4, np.pi, 3.0, 8.0])   # the box random states come from

def random_transitions(n, seed):
    r = np.random.default_rng(seed)
    x, u = r.uniform(LOW, HIGH, size=(n, 4)), r.uniform(-20.0, 20.0, size=(n, 1))
    return {"x": x, "u": u, "x_next": F1(x, u)}

@pytest.fixture(scope="module", autouse=True)
def laptop_threads():
    # small networks gain nothing from dozens of threads, and lose a lot when the machine is shared: train as on
    # an 8-core laptop, then give the rest of the suite its setting back
    before = torch.get_num_threads()
    torch.set_num_threads(min(before, 8))
    yield
    torch.set_num_threads(before)

@pytest.fixture(scope="module")
def trained(laptop_threads):
    torch.manual_seed(0)
    model = DynamicsEnsemble()
    log = train_ensemble(model, random_transitions(20_000, 0), epochs=40, device="cpu")
    return model, log

def test_featurize_shape_and_values():
    x = torch.tensor([[1.0, np.pi / 2, 3.0, 4.0], [-0.5, np.pi, 0.0, -2.0]])
    f = featurize(x)
    assert torch.allclose(f, torch.tensor([[1.0, 0.0, 1.0, 3.0, 4.0], [-0.5, -1.0, 0.0, 0.0, -2.0]]), atol=1e-6)
    assert featurize(torch.zeros(2, 3, 4)).shape == (2, 3, 5)

def test_collect_calls_the_real_system_once_per_step():
    calls = []
    def counted(x, u):
        calls.append(1)
        return F1(x, u)
    data = collect(counted, lambda x, r: r.uniform(-20, 20, size=1), np.array([0.0, np.pi, 0, 0]), 37, np.random.default_rng(0))
    assert len(calls) == 37 and data["x"].shape == (37, 4) and data["u"].shape == (37, 1) and data["x_next"].shape == (37, 4)
    assert np.allclose(data["x"][1:], data["x_next"][:-1]) and np.allclose(data["x_next"], F1(data["x"], data["u"]))

def test_ensemble_members_differ_after_initialisation():
    torch.manual_seed(0)
    model = DynamicsEnsemble(n_models=5)
    x, u = torch.randn(16, 4), torch.randn(16, 1)
    preds = model(x, u)
    assert preds.shape == (5, 16, 4)
    gaps = [(preds[i] - preds[j]).abs().max().item() for i in range(5) for j in range(i + 1, 5)]
    assert min(gaps) > 1e-3
    mean, disagreement = model.predict(x, u)
    assert mean.shape == (16, 4) and disagreement.shape == (16,) and bool((disagreement > 0).all())

def test_ensemble_learns_the_dynamics_to_1e_2_per_step(trained):
    model, log = trained
    test = random_transitions(2000, 1)                                      # held-out states from the same box
    mean, _ = model.predict(torch.tensor(test["x"], dtype=torch.float32), torch.tensor(test["u"], dtype=torch.float32))
    err = np.abs(mean.detach().numpy() - test["x_next"]).mean(0)                    # mean absolute error of each component
    print("one-step error per component", err, "final loss", log["loss"][-1])
    assert err.max() < 1e-2 and log["loss"][-1] < log["loss"][0]

def test_disagreement_is_five_times_larger_far_outside_the_data(trained):
    model, _ = trained
    test = random_transitions(2000, 2)
    x_in = torch.tensor(test["x"], dtype=torch.float32); u = torch.tensor(test["u"], dtype=torch.float32)
    x_out = x_in.clone()
    signs = torch.from_numpy(np.random.default_rng(3).choice([-1.0, 1.0], size=(2000, 2))).float()
    x_out[:, 2:] = 30.0 * signs                                             # speeds of 30: far outside |ṗ| ≤ 3, |θ̇| ≤ 8
    d_in, d_out = model.predict(x_in, u)[1].mean().item(), model.predict(x_out, u)[1].mean().item()
    print(f"disagreement in {d_in:.4f}  out {d_out:.4f}  ratio {d_out / d_in:.1f}")
    assert d_out >= 5 * d_in

def test_model_step_fn_works_with_mppi(trained):
    model, _ = trained
    step = model_step_fn(model, device="cpu")
    out = step(np.zeros((8, 4)), np.zeros((8, 1)))
    assert isinstance(out, np.ndarray) and out.shape == (8, 4) and out.dtype == np.float64
    cost = lambda X, U: quadratic_cost(X, U, np.diag([1.0, 10.0, 0.1, 0.1]), np.array([[0.01]]), np.eye(4), np.zeros(4), (1,))
    for member in ("mean", "sample"):
        U, info = mppi(model_step_fn(model, device="cpu", member=member), cost, np.array([0.0, np.pi, 0, 0]),
                       np.zeros((20, 1)), n_samples=64, sigma=4.0, lam=1.0, rng=np.random.default_rng(0), u_limit=20.0)
        assert isinstance(U, np.ndarray) and U.shape == (20, 1) and info["X"].shape == (64, 21, 4)
        assert np.all(np.isfinite(U)) and np.all(np.isfinite(info["X"]))
    sample = model_step_fn(model, device="cpu", member="sample")
    X, U0 = np.tile([0.0, np.pi, 0.0, 0.0], (10, 1)), np.ones((10, 1))
    assert np.allclose(sample(X, U0), sample(X, U0))                       # each row keeps its member over a rollout
    assert not np.allclose(sample(X, U0), step(X, U0), atol=1e-6)

def test_model_step_fn_never_returns_non_finite_values(trained):
    model, _ = trained
    step = model_step_fn(model, device="cpu")
    X = np.array([[np.nan, 0, 0, 0], [0, np.inf, 0, 0], [1e30, 0, -1e30, 1e30], [0.0, 3.0, 500.0, -500.0]])
    out = step(X, np.array([[np.nan], [1e9], [-1e9], [20.0]]))
    assert np.all(np.isfinite(out))
    X = np.tile([0.0, np.pi, 0.0, 0.0], (4, 1))
    for _ in range(500):                                                   # a long imagined rollout pushed hard
        X = step(X, np.full((4, 1), 20.0))
    assert np.all(np.isfinite(X))

def test_open_loop_error_grows_with_the_horizon(trained):
    model, _ = trained
    r = np.random.default_rng(4)
    errs = np.mean([open_loop_error(model, r.uniform(LOW / 2, HIGH / 2), r.uniform(-20, 20, size=(50, 1)), F1)
                    for _ in range(10)], axis=0)
    print("open-loop error at steps 1, 10, 25, 50:", errs[[0, 9, 24, 49]])
    assert errs.shape == (50,) and errs[0] < errs[9] < errs[49] and errs[49] > 10 * errs[0]

@pytest.mark.slow
def test_mbrl_swingup_holds_the_pole_within_3000_real_steps():
    calls = []
    def counted(x, u):
        calls.append(1)
        return F1(x, u)
    start = time.time()
    model, log = mbrl_swingup(counted, episodes=15, steps_per_episode=200, seed=0, stop_when_upright=50, device="cpu")
    seconds = time.time() - start
    print("real steps", log["real_steps"], "upright", log["upright_steps"], f"{seconds:.0f} s")
    assert len(calls) == log["real_steps"][-1] == 200 * len(log["upright_steps"])   # every real interaction counted
    assert log["upright_steps"][-1] >= 50 and log["real_steps"][-1] <= 3000 and seconds < 180

def test_render_cartpole_draws_the_pole_at_the_right_angle():
    def bright_centroid(theta, p=0.0):
        img = render_cartpole(torch.tensor([p, theta, 0.0, 0.0]))
        rows, cols = torch.nonzero(img >= 0.95, as_tuple=True)              # the pole is the brightest thing drawn
        return np.array([cols.float().mean().item(), rows.float().mean().item()]), img
    for theta in (0.0, 0.4, np.pi / 2, 2.0, -1.0, -2.5):
        a, img = bright_centroid(theta)
        b, _ = bright_centroid(theta + np.pi)
        d = a - b                                                           # = pole length × (-sin θ, -cos θ) in (column, row)
        assert img.shape == (64, 64) and img.dtype == torch.float32 and 0.0 <= img.min() and img.max() <= 1.0
        assert abs(wrap_angle(np.arctan2(-d[0], -d[1]) - theta)) < 0.1
        rows, cols = torch.nonzero(img >= 0.95, as_tuple=True)              # and the bright pixels lie on one line
        pts = np.stack([cols.numpy(), rows.numpy()], 1).astype(float)
        assert np.linalg.svd(pts - pts.mean(0), compute_uv=False)[1] / np.sqrt(len(pts)) < 1.5
    for p in (-2.4, 2.4):                                                   # the cart stays in view at the ends of the rail
        right, _ = bright_centroid(0.0, p)
        assert (right[0] > 32) == (p > 0)
        img = render_cartpole(torch.tensor([p, 0.0, 0.0, 0.0]))
        assert img[:, 0].max() < 0.5 and img[:, -1].max() < 0.5            # nothing but the track touches the edges
    assert render_cartpole(torch.zeros(3, 5, 4)).shape == (3, 5, 64, 64)

@pytest.mark.slow
def test_latent_model_predicts_five_steps_better_than_repeating_the_last_frame():
    r = np.random.default_rng(0)
    train, test = trajectories(F1, 400, 40, r), trajectories(F1, 50, 40, r)
    torch.manual_seed(0)
    model = LatentModel()
    log = latent_train(model, train, steps=500, horizon=5, device="cpu")
    model_err, repeat_err = latent_prediction_error(model, test, 10)
    print("latent model", model_err[[0, 4, 9]], "repeat last frame", repeat_err[[0, 4, 9]], "loss", log["loss"][-1])
    assert model_err[4] < repeat_err[4]
    frames = imagine(model, render_cartpole(torch.tensor(test["x"][0, :2])), test["u"][0, 1:11])
    assert frames.shape == (10, 64, 64) and torch.isfinite(frames).all()

@pytest.mark.parametrize("device", DEVICES)
def test_world_models_run_on_the_device(device):
    torch.manual_seed(0)
    model = DynamicsEnsemble(n_models=3, hidden=32)
    log = train_ensemble(model, random_transitions(600, 5), epochs=2, device=device)
    assert len(log["loss"]) == 2 and np.isfinite(log["loss"]).all()
    assert next(model.parameters()).device.type == device and model.in_mean.device.type == device
    out = model_step_fn(model, device=device, member="sample")(np.zeros((5, 4)), np.ones((5, 1)))
    assert out.dtype == np.float64 and np.all(np.isfinite(out))
    img = render_cartpole(torch.zeros(2, 4, device=device))
    assert img.device.type == device and img.dtype == torch.float32
    data = trajectories(F1, 4, 12, np.random.default_rng(0))
    latent = LatentModel()
    log = latent_train(latent, data, steps=2, horizon=3, batch_size=4, device=device)
    assert len(log["loss"]) == 2 and np.isfinite(log["loss"]).all()
    frames = imagine(latent, render_cartpole(torch.tensor(data["x"][0, :2])), data["u"][0, :4])
    assert frames.shape == (4, 64, 64) and torch.isfinite(frames).all()

def test_checkpoint_round_trip(tmp_path):
    torch.manual_seed(0)
    model = DynamicsEnsemble(n_models=3, hidden=32)
    train_ensemble(model, random_transitions(600, 6), epochs=2, device="cpu")
    latent = LatentModel(latent=16)
    x, u = torch.randn(7, 4), torch.randn(7, 1)
    frames = render_cartpole(torch.randn(3, 2, 4))
    for net, name in ((model, "ensemble.pt"), (latent, "latent.pt")):
        save_worldmodel(net, tmp_path / name, metrics={"error": 0.5})
        ckpt = torch.load(tmp_path / name, map_location="cpu", weights_only=True)
        assert set(ckpt) == {"state_dict", "config", "metrics"} and ckpt["metrics"] == {"error": 0.5}
    loaded = load_worldmodel(tmp_path / "ensemble.pt")
    assert isinstance(loaded, DynamicsEnsemble) and torch.equal(loaded.out_std, model.out_std)
    assert torch.allclose(loaded(x, u), model(x, u))
    loaded = load_worldmodel(tmp_path / "latent.pt")
    assert isinstance(loaded, LatentModel)
    assert torch.allclose(loaded.decode(loaded.encode(frames)), latent.decode(latent.encode(frames)))
