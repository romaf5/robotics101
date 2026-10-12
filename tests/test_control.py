import mujoco, numpy as np, pytest
from r101.control import *
from r101.dynamics import *
from r101.kinematics import fk, jacobian, jacobian_planar, pose_error
from r101.robots import PANDA_HOME, PANDA_TORQUE_LIMITS, load_panda, panda_chain, panda_spec
rng = np.random.default_rng(0)

def test_pid_terms_and_integral_clamp():
    pid = PID(kp=2.0, ki=1.0, kd=0.5, i_limit=0.3)
    assert pid.step(1.0, 0.1) == pytest.approx(2.0 + 0.1)             # no derivative on the first call
    assert pid.step(1.0, 0.1) == pytest.approx(2.0 + 0.2)
    for _ in range(50):
        u = pid.step(1.0, 0.1)
    assert u == pytest.approx(2.0 + 0.3)                               # clamped
    pid.reset(); assert pid.step(0.0, 0.1) == 0.0

def test_pid_derivative_acts_on_the_change_of_the_error():
    pid = PID(kp=0.0, kd=0.5)
    pid.step(1.0, 0.1)
    assert pid.step(1.5, 0.1) == pytest.approx(0.5 * (1.5 - 1.0) / 0.1)

def test_pd_torque_wraps_the_angle_error_only_when_asked():
    assert pd_torque(np.array([3.1]), np.zeros(1), np.array([-3.1]), np.zeros(1), 10.0, 0.0, wrap=True)[0] == pytest.approx(10.0 * (2 * np.pi - 6.2))
    assert pd_torque(np.array([3.1]), np.zeros(1), np.array([-3.1]), np.zeros(1), 10.0, 0.0)[0] == pytest.approx(10.0 * (-6.2))

def test_pd_torque_on_a_limited_joint_drives_through_its_range_not_the_short_way():
    # A Panda joint with range ±2.8973: from -2.8 to 2.8 the only way is through 0, i.e. a positive torque.
    assert pd_torque(np.array([-2.8]), np.zeros(1), np.array([2.8]), np.zeros(1), 10.0, 1.0)[0] > 0

def test_computed_torque_wraps_only_when_asked():
    q, q_des, M, z = np.array([3.1]), np.array([-3.1]), np.eye(1), np.zeros(1)
    assert computed_torque(q, z, q_des, z, z, 10.0, 0.0, M, z)[0] == pytest.approx(10.0 * (-6.2))
    assert computed_torque(q, z, q_des, z, z, 10.0, 0.0, M, z, wrap=True)[0] == pytest.approx(10.0 * (2 * np.pi - 6.2))

def test_computed_torque_gives_the_designed_error_dynamics_on_the_two_link_arm():
    p, kp, kd = Arm2Params(), 100.0, 20.0                              # critically damped, natural frequency 10 rad/s
    ref = lambda t: (np.array([np.sin(t), 0.5 * np.cos(2 * t)]), np.array([np.cos(t), -np.sin(2 * t)]), np.array([-np.sin(t), -2 * np.cos(2 * t)]))
    x, dt, errs = np.array([0.5, -0.5, 0.0, 0.0]), 1e-3, []
    for k in range(4000):
        t = k * dt; qd_, qdd_, qddd_ = ref(t)
        tau = computed_torque(x[:2], x[2:], qd_, qdd_, qddd_, kp, kd, arm2_mass_matrix(x[:2], p), arm2_coriolis(x[:2], x[2:], p) + arm2_gravity(x[:2], p))
        x = rk4_step(lambda x, u: np.concatenate([x[2:], arm2_forward_dynamics(x[:2], x[2:], u, p)]), x, tau, dt)
        errs.append(np.abs(x[:2] - ref(t + dt)[0]).max())
    assert max(errs[2000:]) < 2e-3

def test_panda_motors_hold_the_pose_with_bias_torques_and_sag_without():
    model, data = load_panda(torque_control=True)
    assert np.allclose(model.actuator_ctrlrange[:7, 1], PANDA_TORQUE_LIMITS)
    hold = simulate(model, data, lambda m, d, t: mj_bias(m, d)[:7] + pd_torque(d.qpos[:7], d.qvel[:7], PANDA_HOME, np.zeros(7), 100.0, 20.0), 2.0)
    assert not hold["diverged"] and np.abs(hold["q"][-1] - PANDA_HOME).max() < 1e-3
    model, data = load_panda(torque_control=True)
    sag = simulate(model, data, lambda m, d, t: pd_torque(d.qpos[:7], d.qvel[:7], PANDA_HOME, np.zeros(7), 100.0, 20.0), 2.0)
    assert np.abs(sag["q"][-1] - PANDA_HOME).max() > 0.01

def test_default_load_panda_is_unchanged():
    model, _ = load_panda()
    assert model.nu == 8 and model.actuator_biastype[0] != mujoco.mjtBias.mjBIAS_NONE

def test_torque_control_makes_the_arm_actuators_motors_and_leaves_the_gripper_alone():
    default, _ = load_panda()
    model, data = load_panda(torque_control=True)
    assert model.nu == 8 and np.all(model.actuator_biastype[:7] == mujoco.mjtBias.mjBIAS_NONE)
    assert np.allclose(model.actuator_gainprm[:7, 0], 1) and np.allclose(model.actuator_ctrlrange[:7, 0], -PANDA_TORQUE_LIMITS)
    assert np.allclose(model.actuator_gainprm[7], default.actuator_gainprm[7]) and np.allclose(model.actuator_biasprm[7], default.actuator_biasprm[7])
    assert np.allclose(model.actuator_ctrlrange[7], default.actuator_ctrlrange[7])
    assert np.allclose(data.qpos[:7], PANDA_HOME)
    data.ctrl[:7] = mj_bias(model, data)[:7]; mujoco.mj_forward(model, data)          # torques that cancel gravity
    assert np.abs(data.qacc[:7]).max() < 1e-6

def test_panda_spec_is_not_compiled_yet_and_has_the_tcp_site():
    spec = panda_spec()
    assert isinstance(spec, mujoco.MjSpec) and spec.site("tcp") is not None
    spec.worldbody.add_body(name="extra")                                  # a later scene adds its own bodies
    assert spec.compile().body("extra").id > 0

def test_simulate_survives_a_violent_controller_and_reports_a_broken_one(capfd):
    model, data = load_panda(torque_control=True)
    wild = simulate(model, data, lambda m, d, t: 1e6 * (d.qpos[:7] - PANDA_HOME) + 1e5 * d.qvel[:7], 1.0)   # positive feedback
    assert np.all(np.isfinite(wild["q"]))
    # every motor is clipped to its own limit: 87 N·m for the four large joints, 12 N·m for the three wrist joints
    assert np.all(np.abs(wild["tau"]) <= PANDA_TORQUE_LIMITS + 1e-9)
    assert np.allclose(np.abs(wild["tau"]).max(axis=0), PANDA_TORQUE_LIMITS)     # and the controller drove each to it
    model, data = load_panda(torque_control=True)
    broken = simulate(model, data, lambda m, d, t: np.full(7, np.nan) if t > 0.1 else np.zeros(7), 1.0)
    assert broken["diverged"] and broken["t_diverged"] == pytest.approx(0.1, abs=0.01)
    assert np.all(np.isfinite(broken["q"])) and np.all(np.isfinite(broken["tau"])) and broken["t"][-1] < 0.2
    assert capfd.readouterr().err == ""

@pytest.mark.parametrize("kick", ["absurd velocity", "mujoco warning"])
def test_simulate_stops_at_an_absurd_velocity_or_a_mujoco_warning_and_keeps_it_quiet(kick, capfd):
    model, data = load_panda(torque_control=True)
    def ctrl(m, d, t):
        if t > 0.05 and kick == "absurd velocity":
            d.qvel[0] = 1e6
        if t > 0.05 and kick == "mujoco warning":
            d.qfrc_applied[0] = 1e30                                       # MuJoCo warns about a huge qacc and resets the state
        return np.zeros(7)
    log = simulate(model, data, ctrl, 0.5)
    assert log["diverged"] and log["t_diverged"] == pytest.approx(0.05, abs=0.01)
    assert log["q"].shape == log["qd"].shape == log["tau"].shape == (len(log["t"]), 7)
    assert np.all(np.isfinite(log["q"])) and np.abs(log["qd"]).max() <= 100
    out = capfd.readouterr(); assert out.err == "" and out.out == ""
    assert mujoco.get_mju_user_warning() is None                         # MuJoCo's own warning handler is restored

def test_simulate_catches_a_mujoco_reset_when_data_already_has_warnings():
    # MuJoCo's reset zeroes every warning counter and then sets one to 1, so the total can stay the same or drop.
    model, data = load_panda(torque_control=True)
    data.warning[mujoco.mjtWarning.mjWARN_BADCTRL].number = 2                  # left over from earlier runs
    def ctrl(m, d, t):
        if t > 0.05:
            d.qfrc_applied[0] = 1e30                                           # MuJoCo warns about a huge qacc and resets
        return np.zeros(7)
    log = simulate(model, data, ctrl, 0.2)
    assert log["diverged"] and log["t_diverged"] == pytest.approx(0.05, abs=0.01)
    assert np.all(np.diff(log["t"]) > 0)                                       # time never runs backwards
    assert np.abs(np.diff(log["q"], axis=0)).max() < 100 * model.opt.timestep    # no jump faster than |qd| <= 100

def test_simulate_logs_shapes_saturates_and_records_frames():
    model, data = load_panda(torque_control=True)
    log = simulate(model, data, lambda m, d, t: np.full(7, 1000.0), 0.2, record_fps=10, width=64, height=48)
    assert log["t"].shape == (100,) and log["q"].shape == (100, 7) and np.isclose(log["t"][1] - log["t"][0], model.opt.timestep)
    assert np.allclose(log["tau"], PANDA_TORQUE_LIMITS) and log["t_diverged"] is None
    assert len(log["frames"]) == 2 and log["frames"][0].shape == (48, 64, 3)
    model, data = load_panda(torque_control=True)
    assert np.allclose(simulate(model, data, lambda m, d, t: np.full(7, 1000.0), 0.01, tau_limit=np.full(7, 5.0))["tau"], 5.0)

def test_saturate():
    assert np.allclose(saturate(np.array([100.0, -100.0, 5.0]), np.array([87.0, 87.0, 12.0])), [87.0, -87.0, 5.0])

def test_task_inertia_and_nullspace_projector():
    model, data = load_panda(torque_control=True); chain = panda_chain(model)
    M, J = mj_mass_matrix(model, data)[:7, :7], jacobian(chain, PANDA_HOME)
    L = task_inertia(J, M)
    assert np.allclose(L, L.T) and np.all(np.linalg.eigvalsh(L) > 0)
    N = nullspace_projector(J, M)
    assert np.allclose(J @ np.linalg.solve(M, N @ rng.normal(size=7)), 0, atol=1e-6)      # no task acceleration

def test_operational_space_torque_produces_the_commanded_task_acceleration():
    model, data = load_panda(torque_control=True); chain = panda_chain(model)
    M, bias, J = mj_mass_matrix(model, data)[:7, :7], mj_bias(model, data)[:7], jacobian(chain, PANDA_HOME)
    a_task = rng.normal(size=6)
    tau = operational_space_torque(J, M, bias, a_task)
    assert np.allclose(J @ np.linalg.solve(M, tau - bias), a_task, atol=1e-6)          # at rest, J̇ q̇ = 0

def test_task_space_functions_stay_finite_at_a_singularity():
    J = jacobian_planar([0.3, 0.0], [1, 1])                                                # straight arm: rank 1
    M = arm2_mass_matrix(np.array([0.3, 0.0]), Arm2Params())
    assert np.all(np.isfinite(task_inertia(J, M))) and np.all(np.isfinite(operational_space_torque(J, M, np.zeros(2), np.array([1.0, 1.0]))))
    # The finite values come from the damping: (J M⁻¹ Jᵀ + λ² I)⁻¹ cannot exceed 1/λ², whatever J does.
    damping, a = 1e-4, np.array([1.0, 1.0])
    L, tau = task_inertia(J, M, damping), operational_space_torque(J, M, np.zeros(2), a, damping)
    assert np.abs(L).max() <= 1 / damping**2 and np.abs(tau).max() < 10.0
    # At the straight arm the damped torque is the pseudo-inverse answer, which drops the direction the tip cannot move.
    tau_ref = J.T @ np.linalg.pinv(J @ np.linalg.solve(M, J.T), rcond=1e-10) @ a
    assert np.abs(tau - tau_ref).max() < 1e-6

def test_damping_bounds_task_inertia_and_torque_near_a_singularity():
    # A Jacobian next to the straight arm whose smallest singular value is exactly sigma, by construction, so nothing
    # depends on how rounding leaves a truly singular matrix.
    J0, M = jacobian_planar([0.3, 0.0], [1, 1]), arm2_mass_matrix(np.array([0.3, 0.0]), Arm2Params())
    U, S, Vt = np.linalg.svd(J0)
    sigma, damping, a = 1e-6, 1e-4, np.array([1.0, 1.0])
    J = U @ np.diag([S[0], sigma]) @ Vt
    v = Vt[1]                                                                  # the joint motion that barely moves the tip
    # Without damping the tip feels a mass of about (vᵀ M v) / σ² ≈ 1.3e11 in the direction it can barely move.
    assert np.linalg.eigvalsh(task_inertia(J, M, 0.0)).max() == pytest.approx((v @ M @ v) / sigma**2, rel=1e-3)
    assert np.abs(task_inertia(J, M, damping)).max() <= 1 / damping**2           # with damping: at most 1/λ² = 1e8
    # Torque: without damping it grows like 1/σ (about 5.6e5 here); with damping it is at most
    # sqrt(λ_max(M)) |a| / (2λ): with B = J M^(-1/2), τ = M^(1/2) Bᵀ (B Bᵀ + λ² I)⁻¹ a, and every singular value
    # s / (s² + λ²) of Bᵀ (B Bᵀ + λ² I)⁻¹ is at most 1/(2λ).
    tau0, tau = operational_space_torque(J, M, np.zeros(2), a, 0.0), operational_space_torque(J, M, np.zeros(2), a, damping)
    bound = np.sqrt(np.linalg.eigvalsh(M).max()) * np.linalg.norm(a) / (2 * damping)
    assert np.linalg.norm(tau) <= bound < np.linalg.norm(tau0) and np.linalg.norm(tau0) > 1e5

def test_impedance_torque_accepts_vector_or_matrix_gains_and_adds_posture_in_the_null_space():
    model, data = load_panda(torque_control=True); chain = panda_chain(model)
    M, J = mj_mass_matrix(model, data)[:7, :7], jacobian(chain, PANDA_HOME)
    e, v, bias, K, D = rng.normal(size=6), rng.normal(size=6), rng.normal(size=7), rng.uniform(1, 9, 6), rng.uniform(1, 9, 6)
    tau = impedance_torque(J, e, v, K, D, bias)
    assert np.allclose(tau, J.T @ (K * e - D * v) + bias) and np.allclose(impedance_torque(J, e, v, np.diag(K), np.diag(D), bias), tau)
    tau_posture = rng.normal(size=7)
    with_posture = impedance_torque(J, e, v, K, D, bias, tau_posture=tau_posture, M=M)
    assert np.allclose(J @ np.linalg.solve(M, with_posture - tau), 0, atol=1e-6) and not np.allclose(with_posture, tau)
    with pytest.raises(ValueError, match="tau_posture needs the mass matrix M"):        # never dropped silently
        impedance_torque(J, e, v, K, D, bias, tau_posture=tau_posture)

def test_impedance_control_displaces_by_force_over_stiffness():
    model, data = load_panda(torque_control=True); chain = panda_chain(model)
    _, T_goal = fk(chain, PANDA_HOME); K, D, F = np.array([400.0] * 3 + [40.0] * 3), np.array([40.0] * 3 + [4.0] * 3), 8.0
    hand = model.body("hand").id
    def ctrl(m, d, t):
        q, qd = d.qpos[:7], d.qvel[:7]; Jq = jacobian(chain, q)
        d.xfrc_applied[hand, 0] = F if t > 0.5 else 0.0                 # push the hand along world x
        return impedance_torque(Jq, pose_error(fk(chain, q)[1], T_goal), Jq @ qd, K, D, mj_bias(m, d)[:7])
    log = simulate(model, data, ctrl, 3.0)
    dx = fk(chain, log["q"][-1])[1][0, 3] - T_goal[0, 3]
    assert not log["diverged"] and dx == pytest.approx(F / K[0], rel=0.15)

def test_pasted_sources_run_in_a_namespace_with_only_np_mujoco_and_dataclass():
    # The notebooks paste these functions' source into cells: they must not need any other module-level name.
    import inspect
    from dataclasses import dataclass, field
    import r101.control as control, r101.dynamics as dynamics, r101.geometry as geometry, r101.kinematics as kinematics
    namespace = {"np": np, "mujoco": mujoco, "dataclass": dataclass, "field": field}
    objects = [getattr(geometry, n) for n in geometry.__all__] + [kinematics._body_offset]
    objects += [getattr(kinematics, n) for n in kinematics.__all__] + [getattr(dynamics, n) for n in dynamics.__all__]
    objects += [getattr(control, n) for n in control.__all__]
    for obj in objects:
        exec(inspect.getsource(obj), namespace)
    q, qd, qdd = rng.normal(size=7), rng.normal(size=7), rng.normal(size=7)
    M = np.eye(7) + 0.1 * np.ones((7, 7)); bias, J = rng.normal(size=7), rng.normal(size=(6, 7))
    assert np.allclose(namespace["computed_torque"](q, qd, q + 0.1, qd, qdd, 100.0, 20.0, M, bias),
                       computed_torque(q, qd, q + 0.1, qd, qdd, 100.0, 20.0, M, bias))
    assert np.allclose(namespace["task_inertia"](J, M), task_inertia(J, M))
    K, D, e, v = rng.uniform(1, 9, 6), rng.uniform(1, 9, 6), rng.normal(size=6), rng.normal(size=6)
    assert np.allclose(namespace["impedance_torque"](J, e, v, K, D, bias, tau_posture=qdd, M=M),
                       impedance_torque(J, e, v, K, D, bias, tau_posture=qdd, M=M))
    model, data = load_panda(torque_control=True)
    log = namespace["simulate"](model, data, lambda m, d, t: namespace["mj_bias"](m, d)[:7], 0.02)
    assert log["q"].shape == (10, 7) and not log["diverged"]
