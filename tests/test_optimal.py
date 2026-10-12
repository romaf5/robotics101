import numpy as np, pytest
from r101.dynamics import CartPoleParams, cartpole_dynamics
from r101.geometry import wrap_angle
from r101.optimal import *
rng = np.random.default_rng(0)
DT = 0.02
F = discretize(lambda x, u: cartpole_dynamics(x, u), DT)
F1 = lambda x, u: F(x, u[..., 0])                                       # controls carry a trailing axis of size m = 1

def test_linearize_is_exact_for_a_linear_system():
    A0, B0 = rng.normal(size=(3, 3)), rng.normal(size=(3, 2))
    A, B = linearize(lambda x, u: A0 @ x + B0 @ u, rng.normal(size=3), rng.normal(size=2))
    assert np.allclose(A, A0, atol=1e-8) and np.allclose(B, B0, atol=1e-8)

def test_lqr_infinite_solves_the_riccati_equation_and_stabilises():
    A, B = linearize(F1, np.zeros(4), np.zeros(1)); Q, R = np.diag([1.0, 10.0, 0.1, 0.1]), np.array([[0.1]])
    K, P = lqr_infinite(A, B, Q, R)
    residual = Q + A.T @ P @ A - A.T @ P @ B @ np.linalg.solve(R + B.T @ P @ B, B.T @ P @ A) - P
    assert np.abs(residual).max() < 1e-6 and np.abs(np.linalg.eigvals(A - B @ K)).max() < 1
    assert np.abs(np.linalg.eigvals(A)).max() > 1                        # the open loop is unstable

def test_lqr_rejects_problems_it_cannot_solve():
    with pytest.raises(ValueError, match="positive definite"):
        lqr_infinite(np.eye(2), np.ones((2, 1)), np.eye(2), np.array([[0.0]]))
    # an unstable mode (eigenvalue 2) that B cannot move: the cost-to-go grows without bound, and the message says so
    with pytest.raises(ValueError, match=r"grew without bound: an unstable mode of A cannot be moved by B, "
                                         r"so \(A, B\) is not stabilisable"):
        lqr_infinite(np.diag([2.0, 0.5]), np.array([[0.0], [1.0]]), np.eye(2), np.eye(1), max_iters=2000)
    # a mode on the unit circle that B cannot move: P grows by Q at every step and never settles, and never overflows
    with pytest.raises(ValueError, match=r"did not converge in 2000 iterations: P was still changing\. "
                                         r"Either a mode of A with \|eigenvalue\| = 1 cannot be moved by B"):
        lqr_infinite(np.diag([1.0, 0.5]), np.array([[0.0], [1.0]]), np.eye(2), np.eye(1), max_iters=2000)

@pytest.mark.filterwarnings("error")
def test_lqr_infinite_raises_no_numpy_warning_on_the_way_to_a_gain_or_to_its_error():
    # A diverging P overflows on its way to the error; that must reach the caller as the ValueError alone.
    A, B = linearize(F1, np.zeros(4), np.zeros(1))
    K, P = lqr_infinite(A, B, np.diag([1.0, 10.0, 0.1, 0.1]), np.array([[0.1]]))
    assert np.all(np.isfinite(K)) and np.all(np.isfinite(P))
    with pytest.raises(ValueError, match="not stabilisable"):
        lqr_infinite(np.diag([2.0, 0.5]), np.array([[0.0], [1.0]]), np.eye(2), np.eye(1))

def test_finite_horizon_gain_approaches_the_infinite_horizon_gain():
    A, B = linearize(F1, np.zeros(4), np.zeros(1)); Q, R = np.eye(4), np.eye(1)
    K_inf, P_inf = lqr_infinite(A, B, Q, R); K, P = lqr_finite(A, B, Q, R, Q, 2000)
    assert np.allclose(P[-1], Q) and np.allclose(K[0], K_inf, atol=1e-6) and K.shape == (2000, 1, 4)

def test_lqr_balances_the_nonlinear_cartpole():
    A, B = linearize(F1, np.zeros(4), np.zeros(1)); K, _ = lqr_infinite(A, B, np.diag([1.0, 10.0, 0.1, 0.1]), np.array([[0.1]]))
    x = np.array([0.0, 0.25, 0.0, 0.0])
    for _ in range(500):
        x = F1(x, -K @ x)
    assert np.abs(x).max() < 1e-2

def test_linearize_trajectory_takes_the_same_differences_as_linearize_in_one_batch():
    U = 5.0 * rng.normal(size=(60, 1))
    X = rollout(F1, np.array([0.0, np.pi, 0.0, 0.0]), U)
    A, B = linearize_trajectory(F1, X, U)
    assert A.shape == (60, 4, 4) and B.shape == (60, 4, 1)
    for t in (0, 17, 59):
        A_t, B_t = linearize(F1, X[t], U[t])
        assert np.allclose(A[t], A_t, rtol=0, atol=1e-9) and np.allclose(B[t], B_t, rtol=0, atol=1e-9)

def test_linearize_trajectory_says_that_f_must_take_a_batch():
    A, B = np.array([[1.0, 0.1], [0.0, 1.0]]), np.array([[0.005], [0.1]])
    one_at_a_time = lambda x, u: A @ x + B @ u                           # fine for one state, wrong for a batch
    X, U = rollout(one_at_a_time, np.array([1.0, 0.0]), np.zeros((5, 1))), np.zeros((5, 1))
    with pytest.raises(ValueError, match=r"F must accept a batch of states \(K, n\) and controls \(K, m\)"):
        linearize_trajectory(one_at_a_time, X, U)
    A_t, B_t = linearize_trajectory(lambda x, u: x @ A.T + u @ B.T, X, U)  # the same model, written for a batch
    assert np.allclose(A_t, A) and np.allclose(B_t, B)

def test_ilqr_matches_lqr_on_a_linear_problem():
    A, B = np.array([[1.0, 0.1], [0.0, 1.0]]), np.array([[0.005], [0.1]]); Q, R, N = np.eye(2), np.eye(1), 50
    x0 = np.array([1.0, 0.0]); K, P = lqr_finite(A, B, Q, R, Q, N)
    F_lin = lambda x, u: x @ A.T + u @ B.T                                   # written for a batch, as ilqr needs
    X, U, info = ilqr(F_lin, x0, np.zeros((N, 1)), Q, R, Q, np.zeros(2))
    assert info["costs"][-1] == pytest.approx(0.5 * x0 @ P[0] @ x0, rel=1e-6) and len(info["costs"]) <= 4

def test_ilqr_swings_the_cartpole_up():
    N, x0 = 150, np.array([0.0, np.pi, 0.0, 0.0])
    Q, R, Qf = np.diag([0.1, 0.1, 0.01, 0.01]), np.array([[0.01]]), np.diag([100.0, 500.0, 10.0, 10.0])
    X, U, info = ilqr(F1, x0, 0.1 * rng.normal(size=(N, 1)), Q, R, Qf, np.zeros(4), angle_indices=(1,), iters=200, u_limit=20.0)
    assert abs(wrap_angle(X[-1, 1])) < 0.05 and abs(X[-1, 3]) < 0.3 and np.abs(U).max() <= 20.0 + 1e-9
    assert all(b <= a + 1e-9 for a, b in zip(info["costs"], info["costs"][1:]))                # never gets worse

def test_ilqr_started_at_the_optimum_stops_at_once():
    Q, R, Qf = np.diag([0.1, 0.1, 0.01, 0.01]), np.array([[0.01]]), np.diag([100.0, 500.0, 10.0, 10.0])
    X, U, info = ilqr(F1, np.zeros(4), np.zeros((150, 1)), Q, R, Qf, np.zeros(4), angle_indices=(1,))   # balanced at the goal
    assert info["converged"] and len(info["costs"]) <= 2 and np.allclose(U, 0)

def test_ilqr_does_not_claim_convergence_when_the_line_search_keeps_failing_away_from_an_optimum(monkeypatch):
    # A forward pass that never lowers the cost (as when clipping or strong nonlinearity defeats every step size),
    # at a start whose gradient is far from zero: iLQR must give up at the regularisation cap, not report an optimum.
    import r101.optimal as optimal
    monkeypatch.setattr(optimal, "ilqr_forward", lambda F, X, U, k, K, alpha, u_limit=None: (X, U))
    Q, R = np.diag([1.0, 10.0, 0.1, 0.1]), np.array([[0.1]])
    X, U, info = ilqr(F1, np.array([0.0, 0.3, 0.0, 0.0]), np.zeros((50, 1)), Q, R, Q, np.zeros(4), angle_indices=(1,))
    assert not info["converged"] and len(info["costs"]) == 1

DI_OPTIMA = {}                             # every argument that shapes the problem -> cost of its constrained optimum

def double_integrator_optimum(F_lin, A, B, x0, Q, R, Qf, N, u_limit):
    # F_lin is the model x -> A x + B u, so A and B stand for it in the key
    key = (u_limit, N) + tuple(np.asarray(M, dtype=float).tobytes() for M in (A, B, x0, Q, R, Qf))
    if key not in DI_OPTIMA:
        U = V = np.zeros((N, 1)); t = 1.0
        for _ in range(1000):                                                # projected gradient descent, step 1/L, with Nesterov momentum (FISTA)
            g = cost_gradient(np.array([A] * N), np.array([B] * N), rollout(F_lin, x0, V), V, Q, R, Qf)
            U_new, t_new = np.clip(V - 0.02 * g, -u_limit, u_limit), (1 + np.sqrt(1 + 4 * t * t)) / 2
            V = U_new + (t - 1) / t_new * (U_new - U); U, t = U_new, t_new
        DI_OPTIMA[key] = quadratic_cost(rollout(F_lin, x0, U), U, Q, R, Qf, np.zeros(2))
    return DI_OPTIMA[key]

@pytest.mark.parametrize("u_limit, reg", [(1.0, 1e-3), (0.5, 1e-3), (1.0, 1e3), (1.0, 1e6), (2.0, 1e-3)])
def test_ilqr_with_active_limits_never_reports_a_false_convergence(u_limit, reg):
    # Clipping in the forward pass is not a box-constrained solver: with the limit active for long stretches a step
    # can be small because of clipping, the line search or reg. converged=True must still mean "at the constrained
    # optimum", whatever the limit and the starting regularisation.
    A, B = np.array([[1.0, 0.1], [0.0, 1.0]]), np.array([[0.005], [0.1]])
    Q, R, Qf, N, x0 = np.eye(2), np.array([[0.01]]), 10 * np.eye(2), 40, np.array([5.0, 0.0])
    F_lin = lambda x, u: x @ A.T + u @ B.T                                   # written for a batch, as ilqr needs
    J_opt = double_integrator_optimum(F_lin, A, B, x0, Q, R, Qf, N, u_limit)
    assert J_opt == pytest.approx({1.0: 257.2603, 0.5: 340.9334}.get(u_limit, J_opt), abs=1e-3)   # checked with FISTA
    X, U, info = ilqr(F_lin, x0, np.zeros((N, 1)), Q, R, Qf, np.zeros(2), iters=200, reg=reg, u_limit=u_limit)
    assert np.abs(U).max() <= u_limit and all(b <= a for a, b in zip(info["costs"], info["costs"][1:]))
    assert info["costs"][-1] >= J_opt * (1 - 1e-6)                           # the reference really is the optimum
    assert not info["converged"] or info["costs"][-1] <= J_opt * (1 + 1e-3)

def test_cost_gradient_matches_finite_differences():
    A, B = np.array([[1.0, 0.1], [0.0, 1.0]]), np.array([[0.005], [0.1]]); Q, R, Qf, N = np.diag([1.0, 2.0]), np.eye(1) * 0.3, np.eye(2) * 5, 20
    F_lin, x0, U = lambda x, u: A @ x + B @ u, np.array([1.0, -0.5]), rng.normal(size=(N, 1))
    J = lambda U: quadratic_cost(rollout(F_lin, x0, U), U, Q, R, Qf, np.zeros(2))
    g = cost_gradient(np.array([A] * N), np.array([B] * N), rollout(F_lin, x0, U), U, Q, R, Qf)
    g_fd = np.array([(J(U + d) - J(U - d)) / 2e-6 for d in 1e-6 * np.eye(N)[:, :, None]])
    assert g.shape == (N, 1) and np.allclose(g[:, 0], g_fd, atol=1e-5)

def test_ilqr_resolving_a_converged_swing_up_converges_in_a_couple_of_iterations():
    N, x0 = 150, np.array([0.0, np.pi, 0.0, 0.0])
    Q, R, Qf = np.diag([0.1, 0.1, 0.01, 0.01]), np.array([[0.01]]), np.diag([100.0, 500.0, 10.0, 10.0])
    args = (Q, R, Qf, np.zeros(4), (1,))
    X, U, info = ilqr(F1, x0, 0.1 * np.random.default_rng(0).normal(size=(N, 1)), *args, iters=200, u_limit=20.0)
    X2, U2, info2 = ilqr(F1, x0, U, *args, iters=200, u_limit=20.0)
    assert info["converged"] and info2["converged"] and len(info2["costs"]) <= 3
    assert info2["costs"][-1] <= info["costs"][-1] and np.allclose(U2, U, atol=1e-2)

def test_quadratic_cost_ignores_full_turns():
    Q, R = np.eye(4), np.eye(1); X = np.zeros((1, 3, 4)); X2 = X.copy(); X2[..., 1] += 2 * np.pi
    assert quadratic_cost(X, np.zeros((1, 2, 1)), Q, R, Q, np.zeros(4), (1,)) == pytest.approx(quadratic_cost(X2, np.zeros((1, 2, 1)), Q, R, Q, np.zeros(4), (1,)))

def test_mppi_weights_are_finite_and_favour_low_cost():
    for costs in (np.zeros(8), 1e6 + rng.normal(size=8), np.array([0.0, 1e12, np.inf])):
        for lam in (1e-9, 1.0, 1e9):
            w = mppi_weights(costs, lam)
            assert np.all(np.isfinite(w)) and w.sum() == pytest.approx(1.0) and w.argmax() == costs.argmin()

@pytest.mark.parametrize("costs", [[np.inf, np.inf, np.inf], [np.nan, np.inf, -np.inf, np.nan], [np.nan]])
def test_mppi_weights_are_uniform_when_no_cost_is_finite(costs):
    # every rollout blew up: no sample is better than another, and the update must not be NaN
    w = mppi_weights(np.array(costs), 1.0)
    assert np.all(np.isfinite(w)) and np.allclose(w, 1 / len(costs))

def test_mppi_swings_up_and_holds_the_cartpole():
    cost = lambda X, U: quadratic_cost(X, U, np.diag([1.0, 10.0, 0.1, 0.1]), np.array([[0.01]]), np.diag([10.0, 100.0, 1.0, 1.0]), np.zeros(4), (1,))
    r, x, U = np.random.default_rng(1), np.array([0.0, np.pi, 0.0, 0.0]), np.zeros((50, 1))
    thetas = []
    for _ in range(400):
        U, _ = mppi(F1, cost, x, U, n_samples=512, sigma=4.0, lam=1.0, rng=r, u_limit=20.0)
        x = F1(x, U[0]); U = np.vstack([U[1:], U[-1:]]); thetas.append(abs(wrap_angle(x[1])))
    assert max(thetas[-50:]) < 0.2

def test_shooting_and_cem_return_no_worse_than_zero_control():
    cost = lambda X, U: quadratic_cost(X, U, np.eye(4), np.eye(1) * 0.01, np.eye(4), np.zeros(4), (1,))
    x0 = np.array([0.0, 0.3, 0.0, 0.0]); zero = cost(rollout(F1, x0, np.zeros((30, 1)))[None], np.zeros((1, 30, 1)))[0]
    U1, _ = random_shooting(F1, cost, x0, 30, 256, 5.0, np.random.default_rng(0)); U2, i2 = cem(F1, cost, x0, 30, 256, 32, 5, 5.0, np.random.default_rng(0))
    c1, c2 = (cost(rollout(F1, x0, U)[None], U[None])[0] for U in (U1, U2))
    assert c1 < zero and c2 < zero
    assert all(b <= a + 1e-9 for a, b in zip(i2["costs"], i2["costs"][1:]))     # best cost so far, one entry per CEM iteration

def test_pasted_sources_run_in_a_namespace_with_only_np_mujoco_and_dataclass():
    # The notebooks paste these functions' source into cells: they must not need any other module-level name.
    import inspect, mujoco
    from dataclasses import dataclass, field
    import r101.geometry as geometry, r101.dynamics as dynamics, r101.optimal as optimal
    namespace = {"np": np, "mujoco": mujoco, "dataclass": dataclass, "field": field}
    for module in (geometry, dynamics, optimal):
        for name in module.__all__:
            exec(inspect.getsource(getattr(module, name)), namespace)
    A, B = linearize(F1, np.zeros(4), np.zeros(1)); Q, R = np.diag([1.0, 10.0, 0.1, 0.1]), np.array([[0.1]])
    for got, expected in zip(namespace["lqr_infinite"](A, B, Q, R), lqr_infinite(A, B, Q, R)):
        assert np.allclose(got, expected)
    costs = np.array([3.0, 1.0, np.inf, 2.5])
    assert np.allclose(namespace["mppi_weights"](costs, 0.7), mppi_weights(costs, 0.7))
