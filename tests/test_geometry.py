import numpy as np, pytest
from r101.geometry import *
rng = np.random.default_rng(0)

def rand_R(): return exp_so3(rng.normal(size=3))

def test_rotations_are_orthonormal_with_det_one():
    for R in (rotx(0.3), roty(-1.2), rotz(2.0), rand_R()):
        assert np.allclose(R.T @ R, np.eye(3)) and np.isclose(np.linalg.det(R), 1)

def test_columns_are_rotated_axes():
    assert np.allclose(rotz(np.pi / 2)[:, 0], [0, 1, 0]) and np.allclose(rotx(np.pi / 2)[:, 1], [0, 0, 1])

def test_rotations_do_not_commute():
    assert not np.allclose(rotx(0.5) @ rotz(0.5), rotz(0.5) @ rotx(0.5))

def test_exp_log_round_trip_including_small_and_near_pi():
    for w in (np.zeros(3), 1e-9 * np.ones(3), np.array([0.3, -0.2, 0.9]), (np.pi - 1e-4) * np.array([0, 0, 1.0])):
        assert np.allclose(log_so3(exp_so3(w)), w, atol=1e-6)

def test_exp_matches_axis_rotations():
    assert np.allclose(exp_so3([0, 0, 0.7]), rotz(0.7)) and np.allclose(exp_so3([0.4, 0, 0]), rotx(0.4))

def test_rpy_round_trip_and_gimbal_lock_still_reconstructs():
    for rpy in ([0.1, -0.4, 2.0], [0.3, np.pi / 2, 0.2]):
        assert np.allclose(rpy_to_R(*R_to_rpy(rpy_to_R(*rpy))), rpy_to_R(*rpy), atol=1e-9)

def test_quaternion_round_trip_product_and_sign():
    A, B = rand_R(), rand_R()
    assert np.allclose(R_from_quat(quat_from_R(A)), A) and quat_from_R(A)[0] >= 0
    assert np.allclose(R_from_quat(quat_mul(quat_from_R(A), quat_from_R(B))), A @ B)
    assert np.allclose(R_from_quat(-quat_from_R(A)), A)

def test_slerp_endpoints_halfway_and_shortest_path():
    q0, q1 = quat_from_R(np.eye(3)), quat_from_R(rotz(1.0))
    assert np.allclose(slerp(q0, q1, 0), q0) and np.allclose(slerp(q0, q1, 1), q1)
    assert np.allclose(R_from_quat(slerp(q0, q1, 0.5)), rotz(0.5))
    assert np.allclose(R_from_quat(slerp(q0, -q1, 0.5)), rotz(0.5))
    assert np.allclose(slerp(q0, q0, 0.3), q0)

def test_transforms_invert_and_compose():
    T = make_T(rand_R(), rng.normal(size=3)); pts = rng.normal(size=(5, 3))
    assert np.allclose(inv_T(T) @ T, np.eye(4)) and np.allclose(inv_T(T), np.linalg.inv(T))
    assert np.allclose(transform_points(inv_T(T), transform_points(T, pts)), pts)

def test_log_of_a_half_turn_about_each_axis_has_norm_pi_along_that_axis():
    for axis, R in zip(np.eye(3), (rotx(np.pi), roty(np.pi), rotz(np.pi))):
        w = log_so3(R)
        assert np.isclose(np.linalg.norm(w), np.pi) and np.isclose(abs(w @ axis), np.pi)

def test_quaternion_round_trip_near_a_half_turn():
    for w in ((np.pi - 1e-7) * np.array([1.0, 0, 0]), np.pi * np.array([0, 0.6, 0.8]), (np.pi - 1e-3) * np.array([0.48, -0.6, 0.64])):
        R = exp_so3(w)
        q = quat_from_R(R)
        assert np.isclose(np.linalg.norm(q), 1) and q[0] >= 0 and np.allclose(R_from_quat(q), R, atol=1e-9)
