import mujoco, numpy as np, pytest
from r101.envs.unicycle import range_bearing
from r101.slam import *
rng = np.random.default_rng(0)

def test_se2_helpers_round_trip_and_compose():
    a, b = np.array([1.0, 2.0, 0.5]), np.array([-0.3, 0.8, -2.0])
    assert np.allclose(t2v(v2t(a)), a) and np.allclose(v2t(a) @ v2t(relative_pose(a, b)), v2t(b))
    assert np.allclose(edge_error(a, b, relative_pose(a, b)), 0, atol=1e-12)

def test_a_consistent_graph_has_zero_error_and_is_left_alone():
    truth, _, edges = make_loop(odom_noise=(0, 0, 0), closure_noise=(0, 0, 0), rng=np.random.default_rng(0))
    assert graph_error(truth, edges) < 1e-18
    poses, info = optimize_pose_graph(truth.copy(), edges)
    assert np.allclose(poses, truth, atol=1e-9)

def test_loop_closure_pulls_the_drifted_map_into_shape():
    truth, odom, edges = make_loop(rng=np.random.default_rng(1))
    before = absolute_trajectory_error(odom, truth)
    poses, info = optimize_pose_graph(odom.copy(), edges)
    assert absolute_trajectory_error(poses, truth) < 0.5 * before and info["chi2"][-1] < 0.1 * info["chi2"][0]
    assert all(b <= a * (1 + 1e-6) + 1e-12 for a, b in zip(info["chi2"], info["chi2"][1:]))
    assert np.allclose(poses[0], odom[0])                                  # the fixed pose did not move
    without, _ = optimize_pose_graph(odom.copy(), edges[:-1])              # odometry alone: nothing to correct
    assert np.allclose(without, odom, atol=1e-6)

def test_a_wrong_closure_with_a_heading_error_of_pi_is_optimised_properly():
    # A clean loop plus a wrong closure "pose n//2 is where pose 0 is": its heading error starts at exactly -pi, where
    # differences of the wrapped error jump by 2 pi. Shifting pose n//2's heading by 1e-5 moves the start off the wrap
    # (a uniform shift of every heading would not: relative headings would stay the same). Measured: both runs end at
    # chi2 = 157184.7629 (relative difference 1e-15; 7e-9 when shifting by -1e-5 instead), max |H| = 2.4e6. With
    # unwrapped differences the run from -pi stalled at chi2 = 239959 (relative gap 0.53) with max |H| = 9.9e16, so
    # rel=1e-6 leaves 100x headroom over the measured spread and still catches the stall by five orders of magnitude.
    truth, _, edges = make_loop(odom_noise=(0, 0, 0), closures=(), rng=np.random.default_rng(0))
    n = len(truth); wrong = edges + [Edge(0, n // 2, np.zeros(3), np.diag([2500.0, 2500.0, 1e4]))]
    assert np.isclose(abs(edge_error(truth[0], truth[n // 2], np.zeros(3))[2]), np.pi)
    _, info = optimize_pose_graph(truth.copy(), wrong)
    shifted = truth.copy(); shifted[n // 2, 2] += 1e-5
    _, info_shifted = optimize_pose_graph(shifted, wrong)
    assert info["chi2"][-1] == pytest.approx(info_shifted["chi2"][-1], rel=1e-6)
    assert np.abs(info["H"]).max() < 1e8

def test_make_loop_closes_the_loop_by_default_for_any_n():
    truth, _, edges = make_loop(n=20, rng=np.random.default_rng(0))
    assert len(truth) == 20 and len(edges) == 20 and (edges[-1].i, edges[-1].j) == (0, 19)
    assert len(make_loop(n=20, closures=((0, 10), (5, 15)), rng=np.random.default_rng(0))[2]) == 21
    for bad in (((0, 20),), ((-1, 3),)):
        with pytest.raises(ValueError, match="closure index out of range"):
            make_loop(n=20, closures=bad)

def test_information_matrix_is_sparse_like_the_graph():
    _, odom, edges = make_loop(n=20, closures=((0, 19),), rng=np.random.default_rng(2))
    _, info = optimize_pose_graph(odom.copy(), edges, iters=1)
    blocks = np.abs(info["H"]).reshape(20, 3, 20, 3).sum(axis=(1, 3)) > 1e-12
    expected = np.eye(20, dtype=bool) | np.eye(20, k=1, dtype=bool) | np.eye(20, k=-1, dtype=bool)
    expected[0, 19] = expected[19, 0] = True
    assert np.array_equal(blocks, expected)

def test_under_constrained_graphs_are_rejected():
    _, odom, edges = make_loop(n=10, closures=(), rng=np.random.default_rng(0))
    with pytest.raises(ValueError, match="pose 9 has no edge"):
        optimize_pose_graph(odom.copy(), [e for e in edges if 9 not in (e.i, e.j)])
    with pytest.raises(ValueError, match="no pose is fixed"):
        optimize_pose_graph(odom.copy(), edges, fixed=None)

def test_disconnected_graphs_and_bad_fixed_indices_are_rejected():
    _, odom, edges = make_loop(n=10, closures=(), rng=np.random.default_rng(0))
    two_chains = [e for e in edges if (e.i, e.j) != (4, 5)]                # 0-1-2-3-4 and 5-6-7-8-9
    with pytest.raises(ValueError, match="pose 5 is not connected to the fixed pose"):
        optimize_pose_graph(odom.copy(), two_chains)
    with pytest.raises(ValueError, match="pose 0 is not connected to the fixed pose"):
        optimize_pose_graph(odom.copy(), two_chains, fixed=7)
    for bad in (10, -1):
        with pytest.raises(ValueError, match="fixed pose index out of range"):
            optimize_pose_graph(odom.copy(), edges, fixed=bad)
    assert connected_poses(two_chains, 0) == {0, 1, 2, 3, 4} and connected_poses(edges, 9) == set(range(10))

@pytest.mark.parametrize("i, j", [(3, 10), (-1, 4), (12, 2)])
def test_an_edge_to_a_pose_that_does_not_exist_is_rejected(i, j):
    _, odom, edges = make_loop(n=10, rng=np.random.default_rng(0))
    bad = Edge(i, j, np.zeros(3), np.eye(3))
    with pytest.raises(ValueError, match=rf"edge \({i}, {j}\) joins a pose outside 0\.\.9"):
        optimize_pose_graph(odom.copy(), edges + [bad])

def _walls_scan(v):
    # three walls sampled every 3/59 m (5 cm) along x and 2/59 m along y; source = target seen from the transform v2t(v)
    t = np.linspace(0, 1, 60); target = np.concatenate([np.column_stack([3 * t, 0 * t]), np.column_stack([0 * t, 2 * t]), np.column_stack([3 * t, 2 + 0.3 * np.sin(6 * t)])])
    T_true = v2t(v); source = (np.linalg.inv(T_true) @ np.column_stack([target, np.ones(len(target))]).T).T[:, :2]
    return source, target, T_true

def test_icp_recovers_a_small_misalignment_exactly():
    # the brief's [0.2, -0.1, 0.15] divided by 8 (three halvings): the first power-of-two reduction that converges exactly
    source, target, T_true = _walls_scan(np.array([0.2, -0.1, 0.15]) / 8)
    T, info = icp_2d(source, target, iters=50)
    assert np.allclose(T, T_true, atol=1e-6) and info["rmse"][-1] < 1e-8 and info["rmse"][-1] <= info["rmse"][0]

def test_icp_slides_along_walls_from_a_larger_misalignment():
    # point-to-point ICP has local minima about one point spacing apart along the straight walls. Measured from the
    # identity: rmse 0.142 -> 0.0197, never increasing; translation error 0.0414 m, rotation error 0.0156 rad.
    source, target, T_true = _walls_scan(np.array([0.2, -0.1, 0.15]))
    T, info = icp_2d(source, target, iters=50)
    rmse = info["rmse"]
    # never increasing, up to rounding: each update lowers the matched pairs' error and re-matching lowers it further
    assert all(b <= a * (1 + 1e-9) + 1e-12 for a, b in zip(rmse, rmse[1:])) and rmse[-1] < 0.2 * rmse[0]
    assert np.linalg.norm(T[:2, 2] - T_true[:2, 2]) < 0.062                # about 1.5x the measured 0.0414 m
    assert abs(t2v(T @ np.linalg.inv(T_true))[2]) < 0.023                 # about 1.5x the measured 0.0156 rad

def test_icp_rmse_entry_k_is_measured_under_the_transform_after_k_updates():
    # info["rmse"] lags the returned T by one update: entry k is the distance under icp_2d(..., iters=k)'s transform
    source, target, _ = _walls_scan(np.array([0.2, -0.1, 0.15]))
    T, info = icp_2d(source, target, iters=6)
    assert len(info["rmse"]) == 6
    def rms_under(T_k):
        moved = source @ T_k[:2, :2].T + T_k[:2, 2]
        return np.sqrt(np.mean(np.min(np.sum((moved[:, None] - target[None]) ** 2, axis=2), axis=1)))
    for k in range(6):
        assert info["rmse"][k] == pytest.approx(rms_under(icp_2d(source, target, iters=k)[0] if k else np.eye(3)))
    assert rms_under(T) < info["rmse"][-1]                                # the returned T is one update further on
    assert "lags" in icp_2d.__doc__                                       # and the docstring says so

def test_icp_from_a_rough_initial_guess_recovers_a_larger_misalignment_exactly():
    # T0 (from odometry, say) puts ICP within a point spacing: the truth composed with the small error used above
    source, target, T_true = _walls_scan(np.array([0.2, -0.1, 0.15]))
    T0 = T_true @ v2t(np.array([0.2, -0.1, 0.15]) / 8)
    T, info = icp_2d(source, target, iters=50, T0=T0)
    assert np.allclose(T, T_true, atol=1e-6) and info["rmse"][-1] < 1e-8

def test_ekf_slam_initialises_landmarks_and_correlates_them_with_the_pose():
    n_l = 2; mu = np.zeros(3 + 2 * n_l); P = np.zeros((7, 7)); P[:3, :3] = np.diag([0.01, 0.01, 0.005]); seen = np.zeros(n_l, bool)
    lm = np.array([3.0, 1.0]); z = np.array([np.hypot(3, 1), np.arctan2(1, 3)]); R = np.diag([0.05, 0.02]) ** 2
    mu, P, seen = ekf_slam_update(mu, P, z, 0, R, seen)
    assert seen[0] and not seen[1] and np.allclose(mu[3:5], lm, atol=1e-9)
    assert np.abs(P[:3, 3:5]).max() > 1e-4                                 # the landmark inherits the pose's uncertainty
    first = np.trace(P[3:5, 3:5])
    mu, P = ekf_slam_predict(mu, P, np.array([0.5, 0.1]), 0.1, np.diag([0.05, 0.03]) ** 2)
    assert np.trace(P[3:5, 3:5]) == pytest.approx(first)                   # landmarks do not move
    for _ in range(5):
        mu, P, seen = ekf_slam_update(mu, P, range_bearing(mu[:3], lm), 0, R, seen)
    assert np.trace(P[3:5, 3:5]) < first and np.allclose(P, P.T)

def test_pasted_sources_run_in_a_namespace_with_only_np_mujoco_and_dataclass():
    # The notebooks paste these functions' source into cells: they must not need any other module-level name.
    import inspect
    from dataclasses import dataclass, field
    import r101.envs.unicycle as unicycle, r101.estimation as estimation, r101.geometry as geometry, r101.slam as slam
    namespace = {"np": np, "mujoco": mujoco, "dataclass": dataclass, "field": field}
    objects = [getattr(geometry, n) for n in geometry.__all__]
    objects += [getattr(unicycle, n) for n in unicycle.__all__ if callable(getattr(unicycle, n))]   # EKF-SLAM reuses
    objects += [getattr(estimation, n) for n in estimation.__all__]                                 # Part 11's filter
    for obj in objects + [getattr(slam, n) for n in slam.__all__]:
        exec(inspect.getsource(obj), namespace)
    truth, odom, edges = namespace["make_loop"](n=12, closures=((0, 11), (2, 8)), rng=np.random.default_rng(3))
    truth2, odom2, edges2 = make_loop(n=12, closures=((0, 11), (2, 8)), rng=np.random.default_rng(3))
    assert np.allclose(odom, odom2) and all(np.allclose(a.z, b.z) for a, b in zip(edges, edges2))
    pasted, info = namespace["optimize_pose_graph"](odom.copy(), edges)
    poses, info2 = optimize_pose_graph(odom2.copy(), edges2)
    assert np.allclose(pasted, poses) and np.allclose(info["chi2"], info2["chi2"])
    source, target = rng.uniform(-1, 1, (30, 2)), rng.uniform(-1, 1, (40, 2))
    T0 = v2t(np.array([0.1, 0.0, 0.05]))
    assert np.allclose(namespace["icp_2d"](source, target, 10, T0)[0], icp_2d(source, target, 10, T0)[0])
    mu, P = np.array([0.0, 0.0, 0.3, 0.0, 0.0]), np.diag([0.01, 0.01, 0.005, 0.0, 0.0])
    a = namespace["ekf_slam_update"](mu, P, np.array([2.0, 0.4]), 0, np.eye(2) * 1e-3, np.zeros(1, bool))
    b = ekf_slam_update(mu, P, np.array([2.0, 0.4]), 0, np.eye(2) * 1e-3, np.zeros(1, bool))
    assert all(np.allclose(x, y) for x, y in zip(a, b))
    a = namespace["ekf_slam_update"](*a[:2], np.array([2.1, 0.35]), 0, np.eye(2) * 1e-3, a[2])        # a second sighting
    b = ekf_slam_update(*b[:2], np.array([2.1, 0.35]), 0, np.eye(2) * 1e-3, b[2])
    assert all(np.allclose(x, y) for x, y in zip(a, b))
    a = namespace["ekf_slam_predict"](a[0], a[1], np.array([0.5, 0.2]), 0.1, np.eye(2) * 1e-2)
    b = ekf_slam_predict(b[0], b[1], np.array([0.5, 0.2]), 0.1, np.eye(2) * 1e-2)
    assert all(np.allclose(x, y) for x, y in zip(a, b))
    # check_graph, pasted, refuses the same graphs with the same messages as the package's
    _, odom, edges = make_loop(n=10, closures=(), rng=np.random.default_rng(0))
    for bad_edges, fixed, message in [(edges, None, "no pose is fixed"), (edges, 10, "fixed pose index out of range"),
                                      (edges + [Edge(3, 10, np.zeros(3), np.eye(3))], 0, r"edge \(3, 10\) joins"),
                                      (edges[:-1], 0, "pose 9 has no edge"),
                                      ([e for e in edges if (e.i, e.j) != (4, 5)], 0, "pose 5 is not connected")]:
        for check in (namespace["check_graph"], check_graph):
            with pytest.raises(ValueError, match=message):
                check(bad_edges, 10, fixed)
    assert namespace["check_graph"](edges, 10, 0) is None


def test_optimize_pose_graph_leaves_its_input_checks_to_check_graph():
    # The notebook shows optimize_pose_graph as the algorithm: the input checks live in check_graph, which it calls.
    import inspect
    source = inspect.getsource(optimize_pose_graph)
    assert "check_graph(edges, N, fixed)" in source and "raise ValueError" not in source
