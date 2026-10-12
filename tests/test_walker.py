import pathlib

import numpy as np, pytest, torch

from r101.envs.walker import DEFAULT_RANGES, WALKER_XML, TorchEnv, VecWalker, WalkerParams

ROOT = pathlib.Path(__file__).resolve().parents[1]
CHECKPOINTS = ["walker_nominal", "walker_velocity_only", "walker_pd", "walker_dr"]


def _height(env, i=0):
    return env.datas[i].qpos[1]


def test_model_has_nine_degrees_of_freedom_six_actuators_and_a_track_camera():
    import mujoco
    env = VecWalker(1)
    m = env.models[0]
    assert (m.nq, m.nv, m.nu) == (9, 9, 6) and m.opt.timestep == pytest.approx(0.002)
    assert m.opt.gravity[2] == pytest.approx(-9.81) and m.camera("track").id >= 0
    assert [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) for g in range(m.ngeom)].count("floor") == 1
    assert (env.obs_dim, env.act_dim, env.n_envs) == (17, 6, 1)


def test_the_standing_start_is_healthy_and_falls_only_slowly_with_zero_action():
    env = VecWalker(8, seed=1)
    obs = env.reset()
    assert obs.shape == (8, 17) and obs.dtype == np.float32
    assert np.allclose(obs[:, 0], 1.2, atol=0.02) and np.abs(obs[:, 1]).max() < 0.02  # torso height, pitch
    alive = np.zeros(8)
    done = np.zeros(8, bool)
    for _ in range(100):
        _, _, term, trunc, _ = env.step(np.zeros((8, 6)))
        done |= term | trunc
        alive += ~done
    assert alive.min() >= 20, alive  # the knees buckle, but not at once


def _rollout(seed, steps=30, **kwargs):
    env = VecWalker(4, episode_steps=12, seed=seed, **kwargs)
    rng = np.random.default_rng(7)
    out = [env.reset()]
    for _ in range(steps):
        obs, r, term, trunc, info = env.step(rng.uniform(-1, 1, (4, 6)))
        out += [obs, r[:, None], term[:, None], trunc[:, None], info["final_obs"]]
    return np.concatenate(out, 1)


def test_a_seed_determines_the_rollout():
    assert np.array_equal(_rollout(0), _rollout(0)) and not np.array_equal(_rollout(0), _rollout(1))
    noisy = dict(params=WalkerParams(obs_noise=0.02))
    assert np.array_equal(_rollout(3, **noisy), _rollout(3, **noisy))


def test_vectorised_contract_terminates_when_unhealthy_and_truncates_at_the_time_limit():
    env = VecWalker(3, episode_steps=5, seed=2)
    env.reset()
    env.datas[0].qpos[1] = 0.5  # the torso has dropped below the healthy range
    obs, r, term, trunc, info = env.step(np.zeros((3, 6)))
    assert obs.shape == info["final_obs"].shape == (3, 17) and r.shape == term.shape == trunc.shape == (3,)
    assert term.dtype == trunc.dtype == bool and obs.dtype == r.dtype == np.float32
    assert term.tolist() == [True, False, False] and not trunc.any()
    assert info["final_obs"][0, 0] < 0.8 and abs(obs[0, 0] - 1.2) < 0.02  # old episode's end, new one's start
    assert info["episode_length"][0] == 1 and np.isfinite(info["episode_return"][0])
    for k in range(4):
        obs, r, term, trunc, info = env.step(np.zeros((3, 6)))
        assert not term.any() and trunc.tolist() == ([False, True, True] if k == 3 else [False] * 3)
    assert info["episode_length"][1:].tolist() == [5, 5]
    assert not np.array_equal(info["final_obs"][1:], obs[1:])
    assert np.allclose(obs[1:, 0], 1.2, atol=0.02) and env.t.tolist() == [4, 0, 0]
    # the alive bonus is paid while healthy; the step that fails earns none
    env = VecWalker(2, seed=2, reward_weights={"forward": 0.0, "alive": 1.0, "control": 0.0})
    env.datas[1].qpos[2] = 1.5  # pitched too far
    _, r, term, _, _ = env.step(np.zeros((2, 6)))
    assert r.tolist() == [1.0, 0.0] and term.tolist() == [False, True]


def test_actions_of_size_100_are_clipped_and_the_state_stays_finite(capfd):
    big, unit = VecWalker(4, seed=5), VecWalker(4, seed=5)
    rng = np.random.default_rng(0)
    for _ in range(200):
        a = 100 * rng.normal(size=(4, 6))
        obs, r, *_ = big.step(a)
        unit.step(np.clip(a, -1, 1))
        assert np.isfinite(obs).all() and np.isfinite(r).all()
    assert all(np.array_equal(a.qpos, b.qpos) for a, b in zip(big.datas, unit.datas))
    assert np.abs(obs[:, 8:]).max() <= 10.0  # velocities clipped to ±10
    assert capfd.readouterr().out == ""  # no MuJoCo warnings printed


def test_a_non_finite_state_terminates_resets_and_is_flagged(capfd):
    env = VecWalker(2, seed=6)
    env.datas[1].qvel[0] = np.nan
    obs, r, term, trunc, info = env.step(np.full((2, 6), np.nan))  # NaN actions push nothing
    assert term.tolist() == [False, True] and info["nonfinite"].tolist() == [False, True]
    assert np.isfinite(obs).all() and np.isfinite(r).all() and np.isfinite(info["final_obs"]).all()
    assert np.isfinite(env.datas[1].qvel).all() and env.t.tolist() == [1, 0]
    assert not env.step(np.zeros((2, 6)))[4]["nonfinite"].any()
    assert capfd.readouterr().out == ""


def test_mass_friction_and_motor_scale_change_the_compiled_model():
    nominal = VecWalker(2)
    assert nominal.models[0] is nominal.models[1]  # equal parameters share one compiled model
    m0 = nominal.models[0]
    env = VecWalker(3, params=[WalkerParams(), WalkerParams(mass_scale=1.3, friction=0.5),
                               WalkerParams(motor_scale=0.8)])
    heavy, weak = env.models[1], env.models[2]
    assert env.models[0] is not heavy and heavy is not weak
    assert heavy.body_mass.sum() == pytest.approx(1.3 * m0.body_mass.sum())
    assert np.allclose(heavy.body_inertia, 1.3 * m0.body_inertia)
    floor = heavy.geom("floor").id
    assert heavy.geom_friction[floor, 0] == pytest.approx(0.5) and m0.geom_friction[floor, 0] == pytest.approx(1.0)
    assert np.allclose(weak.actuator_gear[:, 0], 0.8 * m0.actuator_gear[:, 0])
    assert np.allclose(m0.actuator_gear[:, 0], [100, 100, 50, 100, 100, 50])
    # and the motion differs
    a = np.full((3, 6), 0.5)
    for _ in range(20):
        env.step(a)
    assert not np.allclose(env.datas[0].qpos, env.datas[2].qpos, atol=1e-3)


def test_delay_applies_each_action_two_control_steps_late():
    late, now = VecWalker(2, params=WalkerParams(delay=2), seed=4), VecWalker(2, seed=4)
    rng = np.random.default_rng(1)
    actions = rng.uniform(-1, 1, (15, 2, 6))
    shifted = np.concatenate([np.zeros((2, 2, 6)), actions[:-2]])
    for a, s in zip(actions, shifted):
        late.step(a)
        now.step(s)
    assert all(np.allclose(x.qpos, y.qpos) for x, y in zip(late.datas, now.datas))


def test_randomize_draws_parameters_applied_at_the_next_reset_and_privileged():
    env = VecWalker(32, seed=3)
    env.randomize(DEFAULT_RANGES, np.random.default_rng(0))
    assert all(p == WalkerParams() for p in env.params)  # not yet: at each environment's next reset
    env.reset()
    for name, (lo, hi) in DEFAULT_RANGES.items():
        v = np.array([getattr(p, name) for p in env.params])
        assert v.min() >= lo and v.max() <= hi and v.std() > 0, name
    assert {p.delay for p in env.params} == {0, 1, 2}
    assert env.models[0].body_mass.sum() == pytest.approx(23.0 * env.params[0].mass_scale)
    priv = env.privileged()
    assert priv.shape == (32, 4) and priv.dtype == np.float32 and np.abs(priv).max() <= 1.0 + 1e-6
    assert np.abs(VecWalker(2).privileged()[:, :3]).max() < 1e-6  # nominal mass, friction, motors: the middle


def test_pd_mode_holds_the_standing_pose_with_zero_action():
    env = VecWalker(4, action_mode="pd", seed=8)
    for _ in range(200):
        obs, r, term, trunc, _ = env.step(np.zeros((4, 6)))
        assert not (term | trunc).any()
    assert np.allclose(obs[:, 0], 1.2, atol=0.03) and np.abs(obs[:, 1:8]).max() < 0.1
    assert np.abs(env.x_position()).max() < 0.05
    # the servos' torque is clipped to the torque-mode limits, scaled by motor strength like the motors
    weak = VecWalker(1, action_mode="pd", params=WalkerParams(motor_scale=0.8)).models[0]
    m = env.models[0]
    assert np.allclose(m.actuator_forcerange[:, 1], [100, 100, 50, 100, 100, 50]) and m.actuator_forcelimited.all()
    assert np.allclose(weak.actuator_gear[:, 0], 0.8) and np.allclose(m.actuator_gear[:, 0], 1.0)
    # and a target far outside the joint range is clipped to it: the knee bends to its limit, no further
    env = VecWalker(1, action_mode="pd", seed=8)
    env.datas[0].qpos[1] += 0.5  # lifted clear of the floor: the legs move freely for a moment
    for _ in range(15):
        env.step(np.array([[0.0, 1.0, 0.0, 0.0, 0.0, 0.0]]))
    assert env.datas[0].qpos[4] > 1.0 and env.datas[0].qpos[4] < np.radians(150) + 0.02


def test_torch_env_returns_float32_tensors_on_the_device():
    env = TorchEnv(VecWalker(3, episode_steps=2), "cpu")
    assert (env.n_envs, env.obs_dim, env.act_dim, env.device.type) == (3, 17, 6, "cpu")
    obs = env.reset()
    assert isinstance(obs, torch.Tensor) and obs.dtype == torch.float32 and obs.shape == (3, 17)
    for _ in range(2):
        obs, r, term, trunc, info = env.step(torch.zeros(3, 6, requires_grad=True))
    assert obs.dtype == r.dtype == info["final_obs"].dtype == info["episode_return"].dtype == torch.float32
    assert term.dtype == trunc.dtype == torch.bool and trunc.all()
    assert all(v.device.type == "cpu" for v in (obs, r, term, trunc, *info.values()))
    assert env.privileged().dtype == torch.float32 and env.x_position().shape == (3,)


def test_render_shows_the_walker():
    env = VecWalker(1)
    image = env.render(width=240, height=180)
    assert image.shape == (180, 240, 3) and image.dtype == np.uint8
    colours = np.unique(image.reshape(-1, 3), axis=0)
    assert len(colours) > 50
    orange = (image[..., 0] > 180) & (image[..., 1] > 70) & (image[..., 1] < 160) & (image[..., 2] < 90)
    assert orange.sum() > 50  # the right leg, nearer the camera


def test_pasted_sources_run_in_a_namespace_with_only_the_notebook_names():
    # The notebook pastes WalkerParams, VecWalker and TorchEnv: they may use only np, torch, mujoco, dataclass,
    # field, render (r101.viz, from the setup cell) and the names of their own module (here the model's path and
    # the module-level constants).
    import inspect
    from dataclasses import dataclass, field
    import mujoco
    import r101.envs.walker as walker
    from r101.viz import render
    namespace = {"np": np, "torch": torch, "mujoco": mujoco, "dataclass": dataclass, "field": field,
                 "render": render, "WALKER_XML": WALKER_XML}
    for name in ("DEFAULT_RANGES", "MAX_DELAY"):
        namespace[name] = getattr(walker, name)
    for obj in (walker.WalkerParams, walker.VecWalker, walker.TorchEnv):
        exec(inspect.getsource(obj), namespace)
    pasted = namespace["TorchEnv"](namespace["VecWalker"](2, seed=1, action_mode="pd"), "cpu")
    ours = TorchEnv(VecWalker(2, seed=1, action_mode="pd"), "cpu")
    a = torch.full((2, 6), 0.3)
    assert torch.equal(pasted.reset(), ours.reset()) and torch.equal(pasted.step(a)[0], ours.step(a)[0])


@pytest.mark.parametrize("name", CHECKPOINTS)
def test_shipped_checkpoint_rebuilds_its_environment_and_walks_healthily(name):
    from r101.envs.walker import make_walker
    from r101.learn.ppo import load_policy
    path = ROOT / "checkpoints" / f"{name}.pt"
    if not path.is_file():
        pytest.skip(f"{path.name} not trained yet")
    assert path.stat().st_size < 5e6
    model, obs_norm, config, metrics = load_policy(path)
    assert set(torch.load(path, map_location="cpu", weights_only=True)) == {"state_dict", "config", "metrics"}
    env = TorchEnv(make_walker(config, n_envs=1, seed=123), "cpu")
    obs = env.reset()
    for _ in range(200):
        obs, r, term, trunc, info = env.step(model.act(obs_norm(obs), deterministic=True)[0])
        assert not info["nonfinite"].any()
        if name != "walker_velocity_only":
            assert not term.any(), "the policy fell within 200 steps"
    assert torch.isfinite(obs).all()
