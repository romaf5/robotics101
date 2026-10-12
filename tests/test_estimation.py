import numpy as np, pytest
from r101.envs.unicycle import LANDMARKS, drive, figure_eight, observe, range_bearing, unicycle_step
from r101.estimation import *
from r101.geometry import wrap_angle
from r101.kinematics import numeric_jacobian
rng = np.random.default_rng(0)

def test_unicycle_step_arc_straight_limit_and_batching():
    assert np.allclose(unicycle_step(np.zeros(3), np.array([1.0, np.pi / 2]), 1.0), [2 / np.pi, 2 / np.pi, np.pi / 2])   # quarter circle of radius 2/pi
    assert np.allclose(unicycle_step(np.zeros(3), np.array([1.0, 0.0]), 2.0), [2.0, 0.0, 0.0])
    assert np.allclose(unicycle_step(np.zeros(3), np.array([1.0, 1e-9]), 2.0), [2.0, 0.0, 0.0], atol=1e-6)
    X, U = rng.normal(size=(4, 3)), rng.normal(size=(4, 2))
    assert np.allclose(unicycle_step(X, U, 0.1)[2], unicycle_step(X[2], U[2], 0.1))

def test_jacobians_match_finite_differences():
    x, u, lm = np.array([1.0, 2.0, 0.7]), np.array([0.8, 0.3]), np.array([4.0, 5.0])
    G, V = unicycle_jacobians(x, u, 0.1)
    assert np.allclose(G, numeric_jacobian(lambda s: unicycle_step(s, u, 0.1), x), atol=1e-6)
    assert np.allclose(V, numeric_jacobian(lambda c: unicycle_step(x, c, 0.1), u), atol=1e-6)
    assert np.allclose(range_bearing_jacobian(x, lm), numeric_jacobian(lambda s: range_bearing(s, lm), x), atol=1e-6)

@pytest.mark.parametrize("omega", [0.0, 3e-6, -4e-6])
def test_jacobians_on_a_straight_step_use_the_small_turn_limit(omega):
    # |omega dt| < 1e-6 takes the branch ds/d(dtheta) = -dtheta/12; it must agree with finite differences too
    x, u, dt = np.array([1.0, 2.0, 0.7]), np.array([0.8, omega]), 0.1
    assert abs(omega * dt) < 1e-6
    G, V = unicycle_jacobians(x, u, dt)
    assert np.allclose(G, numeric_jacobian(lambda s: unicycle_step(s, u, dt), x), atol=1e-6)
    assert np.allclose(V, numeric_jacobian(lambda c: unicycle_step(x, c, dt), u), atol=1e-6)
    # on a straight step a turn rate moves the end point sideways by v dt² / 2 per rad/s, along the heading's normal
    assert np.allclose(V[:2, 1], 0.8 * dt**2 / 2 * np.array([-np.sin(0.7), np.cos(0.7)]), atol=1e-9)

def test_histogram_filter_normalises_spreads_and_sharpens():
    b = np.zeros(20); b[5] = 1.0
    b2 = histogram_predict(b, np.array([0.1, 0.8, 0.1]))
    assert b2.sum() == pytest.approx(1) and b2[5] == pytest.approx(0.8) and b2[4] == pytest.approx(0.1)
    assert histogram_predict(np.eye(20)[0], np.array([0.1, 0.8, 0.1]))[19] == pytest.approx(0.1)        # circular
    like = np.full(20, 0.1); like[6] = 0.9
    b3 = histogram_update(b2, like); assert b3.sum() == pytest.approx(1) and b3[6] > b2[6]
    assert np.allclose(histogram_update(b, np.eye(20)[9]), 1 / 20)                                      # contradiction: back to uniform

def test_kalman_filter_equals_batch_least_squares():
    A, H = np.array([[1.0, 0.1], [0.0, 1.0]]), np.array([[1.0, 0.0]])
    Q, R, P0, mu0 = np.diag([1e-4, 1e-2]), np.array([[0.04]]), np.eye(2), np.zeros(2)
    x = np.array([0.3, -0.2]); zs = []
    for _ in range(15):
        x = A @ x + rng.multivariate_normal(np.zeros(2), Q); zs.append(H @ x + rng.normal(0, 0.2, 1))
    mu, P = mu0, P0
    for z in zs:
        mu, P = kf_predict(mu, P, A, Q); mu, P, K = kf_update(mu, P, z, H, R)
    # batch: maximise the joint Gaussian over the whole trajectory x_0..x_15, read off the last state
    n, T = 2, len(zs); Hbig = np.zeros(((T + 1) * n, (T + 1) * n)); g = np.zeros((T + 1) * n)
    Hbig[:n, :n] += np.linalg.inv(P0); g[:n] += np.linalg.inv(P0) @ mu0
    Qi, Ri = np.linalg.inv(Q), np.linalg.inv(R)
    for k in range(T):
        a, b = slice(k * n, (k + 1) * n), slice((k + 1) * n, (k + 2) * n)
        Hbig[a, a] += A.T @ Qi @ A; Hbig[a, b] -= A.T @ Qi; Hbig[b, a] -= Qi @ A; Hbig[b, b] += Qi + H.T @ Ri @ H
        g[b] += H.T @ Ri @ zs[k]
    cov = np.linalg.inv(Hbig); est = cov @ g
    assert np.allclose(mu, est[-n:], atol=1e-8) and np.allclose(P, cov[-n:, -n:], atol=1e-8)
    assert np.allclose(P, P.T) and K.shape == (2, 1)

def test_ekf_tracks_the_robot_and_is_roughly_consistent():
    r = np.random.default_rng(1); dt, U = 0.1, figure_eight(400, 0.1)
    X = drive(np.array([5.0, 5.0, 0.0]), U, dt, np.array([0.05, 0.03]), r)
    mu, P = X[0] + np.array([0.3, -0.3, 0.1]), np.diag([0.2, 0.2, 0.05]); M, R = np.diag([0.05, 0.03]) ** 2, np.diag([0.1, 0.03]) ** 2
    scores = []
    for k in range(400):
        mu, P = ekf_predict(mu, P, U[k], dt, M)
        for idx, z in observe(X[k + 1], LANDMARKS, np.array([0.1, 0.03]), r):
            mu, P = ekf_update(mu, P, z, LANDMARKS[idx], R)
        e = mu - X[k + 1]; e[2] = wrap_angle(e[2]); scores.append(nees(e, P))
    assert np.linalg.norm(mu[:2] - X[-1, :2]) < 0.15 and 0.5 < np.mean(scores[50:]) < 8.0 and np.allclose(P, P.T)

def test_ekf_update_wraps_the_bearing_innovation():
    lm = np.array([-5.0, 0.0]); x_true = np.array([0.0, 0.0, 0.1]); mu = np.array([0.0, 0.0, -0.1])   # the landmark is straight behind
    z = range_bearing(x_true, lm)                                                                        # bearing near +pi from one, -pi from the other
    mu2, _ = ekf_update(mu, np.diag([1e-6, 1e-6, 0.1]), z, lm, np.diag([0.01, 0.01]))
    assert abs(wrap_angle(mu2[2] - 0.1)) < 0.05

def test_particle_filter_localises_from_a_uniform_prior():
    r = np.random.default_rng(2); dt, U = 0.1, figure_eight(300, 0.1)
    X = drive(np.array([5.0, 5.0, 0.0]), U, dt, np.array([0.05, 0.03]), r)
    N = 2000; particles = np.column_stack([r.uniform(0, 10, N), r.uniform(0, 10, N), r.uniform(-np.pi, np.pi, N)]); w = np.full(N, 1 / N)
    for k in range(300):
        particles = pf_predict(particles, U[k], dt, np.array([0.1, 0.06]), r)
        for idx, z in observe(X[k + 1], LANDMARKS, np.array([0.1, 0.03]), r):
            w, _ = pf_weights(particles, w, z, LANDMARKS[idx], np.diag([0.2, 0.06]) ** 2)
        if effective_sample_size(w) < N / 2:
            particles, w = systematic_resample(particles, w, r), np.full(N, 1 / N)
    est = pf_estimate(particles, w)
    assert np.linalg.norm(est[:2] - X[-1, :2]) < 0.3 and abs(wrap_angle(est[2] - X[-1, 2])) < 0.2

def test_particle_helpers_handle_depletion_wrap_and_resampling():
    p = np.array([[0.0, 0.0, np.pi - 0.05], [0.0, 0.0, -np.pi + 0.05]]); w = np.array([0.5, 0.5])
    assert abs(abs(pf_estimate(p, w)[2]) - np.pi) < 1e-6                                                 # circular mean, not zero
    w2, depleted = pf_weights(np.zeros((5, 3)), np.full(5, 0.2), np.array([1e6, 0.0]), np.array([1.0, 0.0]), np.diag([1e-6, 1e-6]))
    assert depleted and np.allclose(w2, 0.2)
    q = systematic_resample(np.arange(12.0).reshape(4, 3), np.array([0.0, 0.0, 1.0, 0.0]), np.random.default_rng(0))
    assert np.allclose(q, np.arange(12.0).reshape(4, 3)[2]) and effective_sample_size(np.array([0.25] * 4)) == pytest.approx(4.0)

def test_pf_weights_stay_finite_with_zero_incoming_weights_and_likelihoods_near_the_floor():
    # Particles 1 and 2 are 0.30 and 0.31 m short in range: log-likelihoods of about -450 and -480, above the floor of
    # -500, so the update is used; particle 0 explains z perfectly but already has weight 0, and must keep it.
    lm, R = np.array([5.0, 0.0]), np.diag([1e-4, 1e-4])
    particles = np.array([[0.0, 0.0, 0.0], [0.30, 0.0, 0.0], [0.31, 0.0, 0.0]])
    z = range_bearing(particles[0], lm)
    w, depleted = pf_weights(particles, np.array([0.0, 0.5, 0.5]), z, lm, R)
    assert not depleted and np.all(np.isfinite(w)) and w.sum() == pytest.approx(1.0)
    assert w[0] == 0.0 and w[1] > w[2] > 0.0 and w[1] / w[2] == pytest.approx(np.exp(0.5 * (0.31**2 - 0.30**2) / 1e-4))
    w, depleted = pf_weights(particles, np.array([0.0, 1.0, 0.0]), z, lm, R)     # a single particle left with weight
    assert not depleted and np.array_equal(w, [0.0, 1.0, 0.0])

def test_heading_near_pi_is_corrected_the_short_way():
    # A robot believed to face pi - 0.05 whose measurement implies -pi + 0.05 turns by 0.1 rad, not by 6.18.
    lm, x_true = np.array([-5.0, 0.0]), np.array([0.0, 0.0, -np.pi + 0.05])     # the landmark is straight ahead
    z = range_bearing(x_true, lm)
    mu2, _ = ekf_update(np.array([0.0, 0.0, np.pi - 0.05]), np.diag([1e-6, 1e-6, 1.0]), z, lm, np.diag([1e-4, 1e-4]))
    assert abs(wrap_angle(mu2[2] - x_true[2])) < 0.01 and -np.pi <= mu2[2] < np.pi
    w, depleted = pf_weights(np.array([[0.0, 0.0, np.pi - 0.05], [0.0, 0.0, 0.5]]), np.array([0.5, 0.5]), z, lm, np.diag([0.01, 0.01]))
    assert not depleted and w[0] > 0.99 and np.all(np.isfinite(w))

def test_pf_weights_wraps_the_bearing_residual():
    # The landmark is straight behind: the truth sees it at about +3.04, the closer particle predicts about -3.04.
    lm, x_true = np.array([-5.0, 0.0]), np.array([0.0, 0.0, 0.1])
    z = range_bearing(x_true, lm)
    w, depleted = pf_weights(np.array([[0.0, 0.0, -0.1], [0.0, 0.0, 1.0]]), np.array([0.5, 0.5]), z, lm, np.diag([0.01, 0.01]))
    assert not depleted and w[0] > 0.99                                                                 # residual 0.2 rad, not 6.08

def test_figure_eight_stays_inside_the_world():
    for dt in (0.1, 0.05):
        X = drive(np.array([5.0, 5.0, 0.0]), figure_eight(round(60 / dt), dt), dt, np.zeros(2), np.random.default_rng(0))
        assert np.all(X[:, :2] >= 1.0) and np.all(X[:, :2] <= 9.0)
        assert X[:, 0].max() - X[:, 0].min() > 2.0 and X[:, 1].max() > 6.0 and X[:, 1].min() < 4.0     # it goes round both loops
    U = figure_eight(126, 0.05, radius=1.0)                                  # one loop of radius 1 m takes 126 steps
    X = drive(np.array([5.0, 5.0, 0.0]), U, 0.05, np.zeros(2), np.random.default_rng(0))
    assert np.allclose(X[-1], X[0], atol=1e-9) and np.allclose(X[:, 1].max() - X[:, 1].min(), 2.0, atol=1e-3)

def test_pasted_sources_run_in_a_namespace_with_only_np_mujoco_and_dataclass():
    # The notebooks paste these functions' source into cells: they must not need any other module-level name.
    import inspect, mujoco
    from dataclasses import dataclass, field
    import r101.geometry as geometry, r101.kinematics as kinematics, r101.envs.unicycle as unicycle, r101.estimation as estimation
    namespace = {"np": np, "mujoco": mujoco, "dataclass": dataclass, "field": field}
    objects = [getattr(geometry, n) for n in geometry.__all__] + [kinematics._body_offset]
    objects += [getattr(kinematics, n) for n in kinematics.__all__]
    objects += [getattr(unicycle, n) for n in unicycle.__all__ if callable(getattr(unicycle, n))]
    objects += [getattr(estimation, n) for n in estimation.__all__]
    for obj in objects:
        exec(inspect.getsource(obj), namespace)
    mu, P, H, R = np.array([1.0, -0.5]), np.array([[0.5, 0.1], [0.1, 0.3]]), np.array([[1.0, 0.0]]), np.array([[0.04]])
    for a, b in zip(namespace["kf_update"](mu, P, np.array([1.3]), H, R), kf_update(mu, P, np.array([1.3]), H, R)):
        assert np.allclose(a, b)
    mu, P, lm, z = np.array([2.0, 3.0, 3.0]), np.diag([0.1, 0.1, 0.05]), LANDMARKS[2], np.array([5.0, -2.9])
    for a, b in zip(namespace["ekf_update"](mu, P, z, lm, np.diag([0.01, 0.001])), ekf_update(mu, P, z, lm, np.diag([0.01, 0.001]))):
        assert np.allclose(a, b)
