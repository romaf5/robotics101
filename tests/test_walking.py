import mujoco, numpy as np, pytest
from r101.dynamics import rk4_step
from r101.walking import *
from r101.robots import load_g1, g1_info
import r101.robots as robots

KP, KD = 300.0, 5.0  # joint PD gains that hold the G1 up (N·m/rad, N·m·s/rad)


def test_lipm_exact_matches_numerical_integration():
    z_c, p, x0, v0 = 0.8, 0.05, 0.12, -0.3
    omega2 = 9.81 / z_c
    f = lambda s, u: np.array([s[1], omega2 * (s[0] - p)])  # ẍ = (g / z_c)(x - p)
    s, dt = np.array([x0, v0]), 1e-3
    for _ in range(800):
        s = rk4_step(f, s, 0.0, dt)
    x, v = lipm_exact(x0, v0, p, z_c, 0.8)
    assert np.allclose([x, v], s, atol=1e-9)
    X, V = lipm_exact(x0, v0, p, z_c, np.linspace(0, 1, 5))  # vectorised over t
    assert X.shape == (5,) and np.isclose(X[0], x0) and np.isclose(V[0], v0)


def test_capture_point_is_where_the_centre_of_mass_comes_to_rest():
    z_c, x0, v0 = 0.7, 0.1, 0.4
    xi = capture_point(x0, v0, z_c)
    assert np.isclose(xi, x0 + v0 / np.sqrt(9.81 / z_c))
    x, v = lipm_exact(x0, v0, xi, z_c, 6.0)  # zero-moment point placed on the capture point
    assert abs(x - xi) < 1e-6 and abs(v) < 1e-6
    x_short, _ = lipm_exact(x0, v0, xi - 0.01, z_c, 3.0)  # a little behind it: the body keeps going
    assert x_short > xi + 0.1


def test_zmp_reference_holds_over_each_stance_foot_and_has_the_right_length():
    steps = footsteps(6, 0.25, 0.2)
    assert steps.shape == (6, 2) and np.allclose(steps[:, 0], 0.25 * np.arange(6))
    assert np.allclose(steps[:, 1], [0.1, -0.1, 0.1, -0.1, 0.1, -0.1])
    dt, step_time, ds, start = 0.01, 0.8, 0.2, 1.6
    ref = zmp_reference(steps, step_time, ds, dt)
    assert ref.shape == (round((start + 6 * step_time) / dt), 2)
    t = np.arange(len(ref)) * dt
    assert np.allclose(ref[t < start - ds - 1e-9], (steps[0] + steps[1]) / 2)  # standing, weight between the feet
    for k in range(6):
        t0 = start + k * step_time
        single = (t >= t0 - 1e-9) & (t < t0 + step_time - ds - 1e-9)
        assert single.sum() == 60 and np.allclose(ref[single], steps[k])  # held over the stance foot
        assert len(stance_feet(steps, step_time, ds, t0 + 0.3)) == 1
    moving = (t > start + step_time - ds + 1e-9) & (t < start + step_time - 1e-9)
    assert np.all(np.diff(ref[moving, 0]) > 0)  # during double support it slides to the next foot
    assert len(stance_feet(steps, step_time, ds, start + step_time - 0.1)) == 2
    assert np.allclose(ref[-1], steps[-1]) and len(zmp_reference(steps, step_time, ds, dt, start=0.5)) == 530


def test_zmp_reference_rejects_plans_it_cannot_build():
    steps = footsteps(4, 0.2, 0.2)
    with pytest.raises(ValueError, match="at least two footsteps"):
        zmp_reference(steps[:1], 0.8, 0.2, 0.01)
    with pytest.raises(ValueError, match="start"):
        zmp_reference(steps, 0.8, 0.2, 0.01, start=0.1)
    with pytest.raises(ValueError, match="double_support"):
        zmp_reference(steps, 0.8, 0.9, 0.01)
    with pytest.raises(ValueError, match="double_support"):
        zmp_reference(steps, 0.8, -0.1, 0.01)
    with pytest.raises(ValueError, match="dt"):
        zmp_reference(steps, 0.8, 0.2, 0.0)


def test_preview_control_tracks_a_step_and_anticipates_it():
    dt, t_step = 0.01, 3.0
    t = np.arange(round(6.0 / dt)) * dt
    ref = np.where(t >= t_step, 0.1, 0.0)
    out = preview_control(ref, 0.8, dt)
    com, zmp = out["com"], out["zmp"]
    assert com.shape == (len(t), 3) and zmp.shape == (len(t),)
    assert np.allclose(zmp, com[:, 0] - 0.8 / 9.81 * com[:, 2])  # zmp = x - (z_c / g) ẍ
    settled = t >= t_step + 1.0
    assert np.abs(zmp[settled] - ref[settled]).max() < 0.01  # under 1 cm after the transient
    assert np.abs(zmp[t < t_step - 1.6] - ref[t < t_step - 1.6]).max() < 1e-3  # nothing to see yet
    assert com[np.searchsorted(t, t_step - 0.2), 0] > 0.01  # the body sets off before the reference steps
    assert abs(com[-1, 0] - 0.1) < 0.005


def test_preview_control_does_not_depend_on_where_the_plan_is():
    dt = 0.01
    t = np.arange(round(6.0 / dt)) * dt
    step = np.where(t >= 3.0, 0.1, 0.0)
    far = preview_control(step + 2.0, 0.8, dt)  # the same step, 2 m from the origin
    assert np.abs(far["zmp"] - (step + 2.0))[t < 1.4].max() < 1e-6  # at rest while the reference is flat
    ref = zmp_reference(footsteps(10, 0.2, 0.2), 0.8, 0.2, dt)
    for axis in range(2):
        error = preview_control(ref[:, axis], 0.8, dt)["zmp"] - ref[:, axis]
        error_shifted = preview_control(ref[:, axis] + 5.0, 0.8, dt)["zmp"] - (ref[:, axis] + 5.0)
        assert np.abs(error_shifted - error).max() < 1e-6


def test_realised_zmp_stays_in_the_support_polygon_over_a_ten_step_plan():
    dt, step_time, ds, foot = 0.01, 0.8, 0.2, (0.2, 0.1)
    steps = footsteps(10, 0.2, 0.2)
    ref = zmp_reference(steps, step_time, ds, dt)
    zmp = np.stack([preview_control(ref[:, i], 0.8, dt)["zmp"] for i in range(2)], axis=1)
    margins = [support_margin(z, support_polygon(stance_feet(steps, step_time, ds, k * dt), foot))
               for k, z in enumerate(zmp)]
    assert min(margins) > 0.01
    assert all(in_support(z, stance_feet(steps, step_time, ds, k * dt), foot) for k, z in enumerate(zmp))
    assert not in_support(np.array([0.0, 0.0]), steps[:1], foot)  # between the feet is outside one foot
    assert in_support(np.array([0.1, 0.0]), steps[:2], foot)  # but inside the hull of both


def test_load_g1_info_matches_the_model_and_feet_are_on_the_floor():
    model, data = load_g1()
    info = g1_info(model)
    assert info["joints"] == model.njnt == 30 and info["actuated_joints"] == model.nu == 29
    assert info["bodies"] == model.nbody - 1 and np.isclose(info["mass"], model.body_subtreemass[0])
    assert 30 < info["mass"] < 40 and 1.1 < info["height"] < 1.5 and 0.5 < info["com_height"] < 0.8
    assert 0.15 < info["foot_length"] < 0.25 and 0.05 < info["com_to_toe"] < info["foot_length"]
    assert np.all(model.actuator_biastype == 0) and np.all(model.actuator_gainprm[:, 0] == 1)  # torque motors
    assert np.allclose(data.ctrl, 0) and model.camera("track").id >= 0
    feet = [g for g in range(model.ngeom) if model.geom_type[g] == mujoco.mjtGeom.mjGEOM_SPHERE]
    bottoms = np.array([data.geom_xpos[g][2] - model.geom_size[g][0] for g in feet])
    assert len(feet) == 8 and np.abs(bottoms).max() < 0.005  # all eight foot contact points touch the floor


def test_importing_robots_never_loads_the_g1():
    # Other notebooks run `from r101.robots import *`: that must not load the humanoid's meshes behind their back.
    assert "G1_INFO" not in robots.__all__ and "g1_info" in robots.__all__ and "load_g1" in robots.__all__
    assert not hasattr(robots, "__getattr__") and not hasattr(robots, "G1_INFO")


def test_stand_keeps_the_g1_up_for_five_seconds():
    model, data = load_g1()
    out = stand(model, data, 5.0, KP, KD)
    assert not out["fell"] and out["t_fell"] is None and out["t"][-1] > 4.99
    assert out["height"].min() > 0.95 * out["height"][0] and np.degrees(out["tilt"].max()) < 5
    assert np.linalg.norm(out["xy"][-1] - out["xy"][0]) < 0.05 and out["frames"] == []


def test_a_large_push_makes_it_fall_and_the_run_stops_cleanly(capfd):
    model, data = load_g1()
    handler = lambda message: None
    mujoco.set_mju_user_warning(handler)
    try:
        out = stand(model, data, 5.0, KP, KD, push=(0.5, [40.0, 0.0, 0.0]))
        assert mujoco.get_mju_user_warning() is handler  # the caller's warning handler is restored
    finally:
        mujoco.set_mju_user_warning(None)
    assert out["fell"] and 0.5 < out["t_fell"] < 5.0
    assert out["t"][-1] <= out["t_fell"] + 1e-9 and out["height"][-1] < 0.6 * out["height"][0] + 0.05
    assert all(np.all(np.isfinite(out[k])) for k in ("t", "height", "tilt", "xy"))
    assert np.allclose(data.xfrc_applied, 0)  # the push force does not linger in data
    printed = capfd.readouterr()
    assert printed.out == "" and printed.err == ""  # MuJoCo's default handler prints warnings to stdout


def test_a_huge_push_ends_cleanly_with_finite_samples(capfd):
    model, data = load_g1()
    out = stand(model, data, 2.0, KP, KD, push=(0.1, [1e6, 0.0, 0.0]))
    assert out["fell"] and out["t_fell"] < 2.0
    assert all(np.all(np.isfinite(out[k])) for k in ("t", "height", "tilt", "xy"))
    printed = capfd.readouterr()
    assert printed.out == "" and printed.err == ""  # MuJoCo's default handler prints warnings to stdout


def test_a_small_push_is_survived():
    model, data = load_g1()
    out = stand(model, data, 5.5, KP, KD, push=(0.5, [2.5, 0.0, 0.0]))  # about half the largest push survived
    # survived means still standing 5 s after the push
    assert not out["fell"] and out["height"].min() > 0.9 * out["height"][0]


def test_stand_records_frames():
    model, data = load_g1()
    out = stand(model, data, 0.2, KP, KD, record_fps=20, width=96, height=72)
    assert len(out["frames"]) == 4 and out["frames"][0].shape == (72, 96, 3)


def test_pasted_sources_run_in_a_namespace_with_only_np_mujoco_and_dataclass():
    # The notebooks paste these functions' source into cells: they must not need any other module-level name.
    import inspect
    from dataclasses import dataclass, field
    import r101.geometry as geometry, r101.dynamics as dynamics, r101.optimal as optimal, r101.walking as walking
    namespace = {"np": np, "mujoco": mujoco, "dataclass": dataclass, "field": field}
    for module in (geometry, dynamics, optimal, walking):
        for name in module.__all__:
            exec(inspect.getsource(getattr(module, name)), namespace)
    A, B, C = namespace["lipm_matrices"](0.8, 0.01)
    for got, expected in zip(namespace["preview_gains"](A, B, C, 1.0, 1e-6, 160), preview_gains(A, B, C, 1.0, 1e-6, 160)):
        assert np.allclose(got, expected)
    steps = namespace["footsteps"](4, 0.2, 0.2)
    ref = namespace["zmp_reference"](steps, 0.8, 0.2, 0.01)
    assert np.allclose(ref, zmp_reference(footsteps(4, 0.2, 0.2), 0.8, 0.2, 0.01))
    assert np.allclose(namespace["preview_control"](ref[:, 1], 0.8, 0.01)["com"], preview_control(ref[:, 1], 0.8, 0.01)["com"])
    assert np.allclose(namespace["lipm_exact"](0.1, 0.2, 0.0, 0.8, 0.5), lipm_exact(0.1, 0.2, 0.0, 0.8, 0.5))
    assert namespace["in_support"](np.array([0.1, 0.0]), steps[:2], (0.2, 0.1))
    model, data = load_g1()
    out = namespace["stand"](model, data, 0.1, KP, KD, record_fps=10, width=64, height=48)  # renders in a cell too
    assert not out["fell"] and len(out["frames"]) == 1
