import mujoco, numpy as np, pytest
from r101.dynamics import *
from r101.geometry import wrap_angle
from r101.robots import load_arm2, load_cartpole
rng = np.random.default_rng(0)

def test_wrap_angle():
    assert np.allclose(wrap_angle(np.array([0.0, np.pi, -np.pi, 3 * np.pi, 2 * np.pi + 0.3])), [0.0, -np.pi, -np.pi, -np.pi, 0.3])

def test_wrap_angle_stays_in_the_half_open_interval_and_keeps_the_shape():
    # np.nextafter(-np.pi, -np.inf) is the float just below -pi: plain (a + pi) % 2pi - pi rounds it to +pi
    a = np.concatenate([rng.uniform(-50, 50, 1000), [-1e-17, -np.pi, np.pi, 1e-300, np.nextafter(-np.pi, -np.inf)]])
    w = wrap_angle(a)
    assert w.shape == a.shape and np.all(w >= -np.pi) and np.all(w < np.pi)
    assert np.allclose(np.cos(w), np.cos(a)) and np.allclose(np.sin(w), np.sin(a))
    assert np.shape(wrap_angle(0.5)) == () and np.isclose(wrap_angle(0.5 + 4 * np.pi), 0.5)

def test_wrap_angle_near_pi_is_the_same_direction_to_rounding_and_the_float_below_pi_becomes_minus_pi():
    # What the comment above wrap_angle in r101/geometry.py says, exactly: the result is always in [-π, π) and is
    # the input's direction up to rounding. Adding π loses the input's last bit near ±π, so a float a few ulps below
    # π can come back as its neighbour, and the float just below π lands on +π and comes back as -π: one ulp of
    # direction away, inside the half-open interval.
    below = [np.pi]
    for _ in range(8):
        below.append(np.nextafter(below[-1], 0.0))
    below = np.array(below[1:])                                               # the 8 floats just below π
    w = wrap_angle(below)
    assert np.all(w >= -np.pi) and np.all(w < np.pi)
    assert np.abs(np.angle(np.exp(1j * (w - below)))).max() < 2e-15           # the same direction, to an ulp or two
    assert wrap_angle(below[0]) == -np.pi                                     # the one float that crosses over
    assert np.all(np.abs(w[1:] - below[1:]) < 1e-15)                          # the others stay just below π
    inside = np.random.default_rng(1).uniform(-np.pi, np.pi, 10000)
    assert np.abs(wrap_angle(inside) - inside).max() < 1e-15                   # away from π: unchanged, to rounding

def _error_after_one_second(step, dt):
    f = lambda x, u: np.array([x[1], -x[0]])                 # harmonic oscillator
    x = np.array([1.0, 0.0])
    for _ in range(round(1.0 / dt)):
        x = step(f, x, 0.0, dt)
    return np.linalg.norm(x - np.array([np.cos(1.0), -np.sin(1.0)]))

def test_integrator_orders():
    assert 0.8 < np.log2(_error_after_one_second(euler_step, 0.1) / _error_after_one_second(euler_step, 0.05)) < 1.2
    assert 3.7 < np.log2(_error_after_one_second(rk4_step, 0.1) / _error_after_one_second(rk4_step, 0.05)) < 4.3

def test_euler_gains_energy_and_semi_implicit_does_not():
    p = PendulumParams(); x0 = np.array([1.0, 0.0]); E0 = pendulum_energy(x0, p)
    f = lambda x, u: pendulum_dynamics(x, u, p)
    x = x0.copy()
    for _ in range(2000):
        x = euler_step(f, x, 0.0, 0.01)
    assert pendulum_energy(x, p) > 1.5 * E0
    q, v = 1.0, 0.0
    for _ in range(2000):
        q, v = semi_implicit_euler_step(lambda q, v, u: f(np.array([q, v]), u)[1], q, v, 0.0, 0.01)
    assert abs(pendulum_energy(np.array([q, v]), p) - E0) < 0.05 * E0

def test_pendulum_rest_states_and_damping():
    assert np.allclose(pendulum_dynamics(np.array([0.0, 0.0]), 0.0), 0) and np.allclose(pendulum_dynamics(np.array([np.pi, 0.0]), 0.0), 0, atol=1e-12)
    assert pendulum_dynamics(np.array([0.0, 1.0]), 0.0, PendulumParams(b=0.5))[1] < 0

def test_pendulum_sign_convention():
    # theta = 0 hangs down and positive is counter-clockwise, so gravity pulls a positive angle back (negative accel),
    # and a positive torque at rest gives a positive (counter-clockwise) acceleration.
    assert pendulum_dynamics(np.array([0.3, 0.0]), 0.0)[1] < 0 < pendulum_dynamics(np.array([0.0, 0.0]), 1.0)[1]
    assert np.isclose(pendulum_energy(np.array([0.0, 0.0])), 0) and np.isclose(pendulum_energy(np.array([np.pi, 0.0])), 2 * 9.81)

def test_semi_implicit_euler_updates_velocity_first():
    q, v = semi_implicit_euler_step(lambda q, v, u: u, 0.0, 1.0, 2.0, 0.5)
    assert np.isclose(v, 2.0) and np.isclose(q, 1.0)          # v = 1 + 0.5*2, then q = 0 + 0.5*v_new

def test_arm2_matches_mujoco():
    p = Arm2Params(m1=1.3, m2=0.7, l1=0.9, l2=0.6, lc1=0.4, lc2=0.25, I1=0.08, I2=0.03)
    model, data = load_arm2(p)
    for _ in range(10):
        q, qd = rng.uniform(-3, 3, 2), rng.uniform(-2, 2, 2)
        data.qpos[:], data.qvel[:] = q, qd
        mujoco.mj_forward(model, data)
        assert np.allclose(arm2_mass_matrix(q, p), mj_mass_matrix(model, data), atol=1e-8)
        assert np.allclose(arm2_coriolis(q, qd, p) + arm2_gravity(q, p), mj_bias(model, data), atol=1e-8)

def test_arm2_mujoco_model_follows_the_planar_convention():
    # fk_planar's (x, y) is the MuJoCo model's world (x, z): positive q turns counter-clockwise seen with x right, z up.
    from r101.kinematics import fk_planar
    p = Arm2Params(l1=0.9, l2=0.6)
    model, data = load_arm2(p)
    q = np.array([0.7, -1.1])
    data.qpos[:] = q; mujoco.mj_forward(model, data)
    tip = data.site_xpos[model.site("tip").id]
    assert np.allclose(tip[[0, 2]], fk_planar(q, [p.l1, p.l2])[-1]) and np.isclose(tip[1], 0)
    assert model.nu == 2 and np.allclose(model.opt.gravity, [0, 0, -p.g])
    data.qvel[:] = 0; data.ctrl[:] = [1.0, -0.5]; mujoco.mj_forward(model, data)
    assert np.allclose(data.qacc, arm2_forward_dynamics(q, np.zeros(2), data.ctrl, p), atol=1e-8)

def test_arm2_forward_and_inverse_dynamics_agree_and_energy_is_conserved():
    p = Arm2Params()
    q, qd, tau = rng.uniform(-3, 3, 2), rng.uniform(-2, 2, 2), rng.uniform(-5, 5, 2)
    assert np.allclose(arm2_inverse_dynamics(q, qd, arm2_forward_dynamics(q, qd, tau, p), p), tau)
    f = lambda x, u: np.concatenate([x[2:], arm2_forward_dynamics(x[:2], x[2:], u, p)])
    x = np.array([0.3, 0.8, 0.0, 0.0]); E0 = arm2_energy(x[:2], x[2:], p)
    for _ in range(2000):
        x = rk4_step(f, x, np.zeros(2), 1e-3)
    assert abs(arm2_energy(x[:2], x[2:], p) - E0) < 1e-6 * max(1.0, abs(E0))

def test_arm2_mass_matrix_is_symmetric_positive_definite():
    for _ in range(20):
        M = arm2_mass_matrix(rng.uniform(-3, 3, 2), Arm2Params())
        assert np.allclose(M, M.T) and np.all(np.linalg.eigvalsh(M) > 0)

def test_cartpole_matches_mujoco():
    p = CartPoleParams(mc=1.2, mp=0.3, l=0.7)
    model, data = load_cartpole(p)
    for _ in range(10):
        x, u = rng.uniform(-2, 2, 4), rng.uniform(-5, 5)
        data.qpos[:], data.qvel[:], data.ctrl[0] = x[:2], x[2:], u
        mujoco.mj_forward(model, data)
        assert np.allclose(cartpole_dynamics(x, u, p)[2:], data.qacc, atol=1e-8)

def test_cartpole_mujoco_model_follows_the_convention():
    # theta = 0 upright, theta = pi hanging down; positive theta turns counter-clockwise (seen with x right, z up),
    # so the point mass sits at (p - l sin(theta), l cos(theta)) relative to the cart's centre.
    p = CartPoleParams(l=0.7)
    model, data = load_cartpole(p)
    assert model.nu == 1 and model.nq == 2 and np.allclose(model.opt.gravity, [0, 0, -p.g])
    data.qpos[:] = [0.4, 0.5]; mujoco.mj_forward(model, data)
    pole, cart = model.body("pole").id, model.body("cart").id
    assert np.allclose(data.xipos[pole] - data.xpos[cart], [-p.l * np.sin(0.5), 0, p.l * np.cos(0.5)])
    assert np.isclose(data.xpos[cart][0], 0.4)

def test_cartpole_equilibria_batching_and_energy():
    assert np.allclose(cartpole_dynamics(np.zeros(4), 0.0), 0) and np.allclose(cartpole_dynamics(np.array([0, np.pi, 0, 0.0]), 0.0), 0, atol=1e-12)
    X, U = rng.uniform(-2, 2, (5, 3, 4)), rng.uniform(-5, 5, (5, 3))
    out = cartpole_dynamics(X, U)
    assert out.shape == (5, 3, 4) and np.allclose(out[2, 1], cartpole_dynamics(X[2, 1], U[2, 1]))
    assert cartpole_energy(np.zeros(4)) > cartpole_energy(np.array([0, np.pi, 0, 0.0]))        # upright stores more
    f = lambda x, u: cartpole_dynamics(x, u)
    x = np.array([0.0, 2.5, 0.0, 0.0]); E0 = cartpole_energy(x)
    for _ in range(2000):
        x = rk4_step(f, x, 0.0, 1e-3)
    assert abs(cartpole_energy(x) - E0) < 1e-6

@pytest.mark.parametrize("x_shape, u_shape", [((4,), (1,)), ((6, 4), (6, 1)), ((5, 3, 4), (5, 3, 1)), ((4,), (3,))])
def test_cartpole_dynamics_says_which_shape_the_force_must_have(x_shape, u_shape):
    # A control of shape (1,) or (N, 1) is what a caller of the samplers holds; the dynamics want one number per state.
    x, u = rng.uniform(-1, 1, x_shape), rng.uniform(-5, 5, u_shape)
    with pytest.raises(ValueError, match=r"one force per state.*pass u\[\.\.\., 0\]") as error:
        cartpole_dynamics(x, u)
    assert f"shape {x_shape[:-1]} for x of shape {x_shape}, got {u_shape}" in str(error.value)   # what to pass, exactly
    if u_shape[-1] == 1:                                                # the advice in the message works
        assert np.allclose(cartpole_dynamics(x, u[..., 0]), np.stack([cartpole_dynamics(xi, ui) for xi, ui in
                                                                      zip(x.reshape(-1, 4), u.reshape(-1))]).reshape(x.shape))


def test_cartpole_energy_is_batched():
    X = rng.uniform(-2, 2, (5, 3, 4))
    E = cartpole_energy(X)
    assert E.shape == (5, 3) and np.isclose(E[4, 2], cartpole_energy(X[4, 2]))

def test_mj_helpers_return_copies():
    model, data = load_arm2(Arm2Params())
    data.qpos[:] = [0.4, 0.9]; mujoco.mj_forward(model, data)
    b = mj_bias(model, data); b[:] = 0
    assert not np.allclose(data.qfrc_bias, 0) and mj_mass_matrix(model, data).shape == (2, 2)

def test_pasted_sources_run_in_a_namespace_with_only_np_mujoco_and_dataclass():
    # The notebooks paste these functions' source into cells: they must not need any other module-level name.
    import inspect
    from dataclasses import dataclass, field
    import r101.geometry as geometry, r101.dynamics as dynamics
    namespace = {"np": np, "mujoco": mujoco, "dataclass": dataclass, "field": field}
    objects = [getattr(geometry, n) for n in geometry.__all__] + [getattr(dynamics, n) for n in dynamics.__all__]
    for obj in objects:
        exec(inspect.getsource(obj), namespace)
    q, qd = np.array([0.3, -1.2]), np.array([0.5, 0.7])
    assert np.allclose(namespace["arm2_mass_matrix"](q, namespace["Arm2Params"]()), arm2_mass_matrix(q, Arm2Params()))
    X, U = rng.uniform(-2, 2, (4, 4)), rng.uniform(-5, 5, 4)
    assert np.allclose(namespace["cartpole_dynamics"](X, U), cartpole_dynamics(X, U))
    f = lambda x, u: cartpole_dynamics(x, u)
    assert np.allclose(namespace["rk4_step"](f, X[0], U[0], 0.01), rk4_step(f, X[0], U[0], 0.01))
    assert np.allclose(namespace["arm2_forward_dynamics"](q, qd, np.ones(2), namespace["Arm2Params"]()),
                       arm2_forward_dynamics(q, qd, np.ones(2), Arm2Params()))
