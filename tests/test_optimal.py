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
    with pytest.raises(ValueError, match="did not converge"):
        lqr_infinite(np.diag([2.0, 0.5]), np.array([[0.0], [1.0]]), np.eye(2), np.eye(1), max_iters=2000)   # unstable mode not controllable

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

def test_ilqr_matches_lqr_on_a_linear_problem():
    A, B = np.array([[1.0, 0.1], [0.0, 1.0]]), np.array([[0.005], [0.1]]); Q, R, N = np.eye(2), np.eye(1), 50
    x0 = np.array([1.0, 0.0]); K, P = lqr_finite(A, B, Q, R, Q, N)
    X, U, info = ilqr(lambda x, u: A @ x + B @ u, x0, np.zeros((N, 1)), Q, R, Q, np.zeros(2))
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
