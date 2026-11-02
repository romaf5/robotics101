import pathlib

import numpy as np, pytest, torch

from r101.envs.walker import (DEFAULT_RANGES, WALKER_XML, TorchEnv, VecWalker, WalkerParams, gait_measures,
                              record_gait)

ROOT = pathlib.Path(__file__).resolve().parents[1]
CHECKPOINTS = ["walker_nominal", "walker_velocity_only", "walker_pd", "walker_dr"]
ONLY = lambda **w: {k: 0.0 for k in VecWalker.REWARD_WEIGHTS} | w  # noqa: E731  (these weights, others 0)
DEVICES = [d for d, ok in (("cuda", torch.cuda.is_available()), ("mps", torch.backends.mps.is_available())) if ok]


def _height(env, i=0):
    return env.datas[i].qpos[1]


def test_model_has_nine_degrees_of_freedom_six_actuators_and_a_track_camera():
    import mujoco
    env = VecWalker(1)
    m = env.models[0]
    assert (m.nq, m.nv, m.nu) == (9, 9, 6) and m.opt.timestep == pytest.approx(0.002)
    assert m.opt.gravity[2] == pytest.approx(-9.81) and m.camera("track").id >= 0
    assert [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) for g in range(m.ngeom)].count("floor") == 1
    assert (env.obs_dim, env.act_dim, env.n_envs) == (19, 6, 1)  # with the gait clock, on by default
    assert np.allclose(m.actuator_gear[:, 0], VecWalker.TORQUE_LIMIT)  # the motors' limits, as the class states


def test_positive_pitch_tips_the_top_of_the_torso_forward():
    import mujoco
    env = VecWalker(1)
    m, d = env.models[0], env.datas[0]
    d.qpos[2] = 0.3
    mujoco.mj_forward(m, d)
    torso = m.body("torso").id
    top = d.xpos[torso] + 0.2 * d.xmat[torso].reshape(3, 3)[:, 2]  # the torso's upper end, 0.2 m up its own z axis
    hip = d.xpos[m.body("right_thigh").id]
    assert top[0] > hip[0] + 0.1 and top[2] > hip[2]  # ahead of the hip: leaning forward


def test_the_standing_start_is_healthy_and_falls_only_slowly_with_zero_action():
    env = VecWalker(8, seed=1)
    obs = env.reset()
    assert obs.shape == (8, 19) and obs.dtype == np.float32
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
    clock = dict(gait_period=0.8)
    assert np.array_equal(_rollout(3, **clock), _rollout(3, **clock))


def test_one_environments_noise_and_resets_leave_the_others_start_states_alone():
    def starts(params, kill_second):
        env = VecWalker(2, params=params, episode_steps=5, seed=11)
        out = []
        for k in range(12):
            if kill_second and k % 2:
                env.datas[1].qpos[1] = 0.5  # environment 1 falls and resets more often
            obs, *_ = env.step(np.zeros((2, 6)))
            out.append(env.datas[0].qpos.copy())
        return np.array(out)
    quiet = starts([WalkerParams(), WalkerParams()], False)
    assert np.array_equal(quiet, starts([WalkerParams(), WalkerParams(obs_noise=0.05)], False))
    assert np.array_equal(quiet, starts([WalkerParams(), WalkerParams()], True))


def test_vectorised_contract_terminates_when_unhealthy_and_truncates_at_the_time_limit():
    env = VecWalker(3, episode_steps=5, seed=2)
    env.reset()
    env.datas[0].qpos[1] = 0.5  # the torso has dropped below the healthy range
    obs, r, term, trunc, info = env.step(np.zeros((3, 6)))
    assert obs.shape == info["final_obs"].shape == (3, 19) and r.shape == term.shape == trunc.shape == (3,)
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
    # a fall on the time-limit step is a fall: terminated, not truncated
    env.datas[0].qpos[1] = 0.5
    obs, r, term, trunc, info = env.step(np.zeros((3, 6)))
    assert term.tolist() == [True, False, False] and not trunc.any() and info["episode_length"][0] == 5
    # the alive bonus is paid while healthy; the step that fails earns none
    env = VecWalker(2, seed=2, reward_weights=ONLY(alive=1.0))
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


def test_walker_params_sample_draws_each_named_parameter_from_its_range():
    assert DEFAULT_RANGES == {"mass_scale": (0.85, 1.15), "friction": (0.7, 1.3), "motor_scale": (0.9, 1.1),
                              "delay": (0, 2), "obs_noise": (0.0, 0.02)}  # the ranges the README states
    rng = np.random.default_rng(0)
    draws = [WalkerParams.sample(rng) for _ in range(200)]
    for name, (lo, hi) in DEFAULT_RANGES.items():
        v = np.array([getattr(p, name) for p in draws])
        assert lo <= v.min() < lo + 0.1 * (hi - lo) and hi - 0.1 * (hi - lo) < v.max() <= hi, name
    assert {p.delay for p in draws} == {0, 1, 2} and all(isinstance(p.delay, int) for p in draws)
    only = WalkerParams.sample(rng, {"friction": (0.5, 0.6)})
    assert 0.5 <= only.friction <= 0.6 and only == WalkerParams(friction=only.friction)  # the others nominal
    with pytest.raises(ValueError):
        WalkerParams.sample(rng, {"gravity": (0, 1)})
    with pytest.raises(ValueError):
        WalkerParams.sample(rng, {"delay": (0, 9)})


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
    again = VecWalker(32, seed=3)  # randomize draws with WalkerParams.sample, environment after environment
    again.randomize(DEFAULT_RANGES, np.random.default_rng(0))
    again.reset()
    rng = np.random.default_rng(0)
    assert again.params == env.params == [WalkerParams.sample(rng) for _ in range(32)]
    priv = env.privileged()
    assert priv.shape == (32, 4) and priv.dtype == np.float32 and np.abs(priv).max() <= 1.0 + 1e-6
    assert np.abs(VecWalker(2).privileged()[:, :3]).max() < 1e-6  # nominal mass, friction, motors: the middle
    # the map is linear, so a value outside DEFAULT_RANGES lands outside [-1, 1], as documented: a delay of 4 is 3
    assert VecWalker(1, params=WalkerParams(delay=4)).privileged()[0, 3] == pytest.approx(3.0)


def test_pd_mode_holds_its_centre_pose_with_zero_action():
    env = VecWalker(4, action_mode="pd", seed=8)
    for _ in range(200):
        obs, r, term, trunc, _ = env.step(np.zeros((4, 6)))
        assert not (term | trunc).any()
    # (the ankles sag about 0.1 rad: a P term holds a load only with an error, here the body's weight / KP)
    assert np.abs(obs[:, 2:8] - VecWalker.PD_CENTRE).max() < 0.15 and np.abs(obs[:, 1]).max() < 0.25  # pitch
    assert obs[:, 0].min() > 1.1 and np.abs(env.x_position()).max() < 0.1
    m = env.models[0]  # servos with the motors' limits
    assert np.allclose(m.actuator_forcerange[:, 1], VecWalker.TORQUE_LIMIT) and m.actuator_forcelimited.all()
    # the largest knee action bends the knee to the highest target, PD_CENTRE + ACTION_SCALE, and no further
    env = VecWalker(1, action_mode="pd", seed=8)
    env.datas[0].qpos[1] += 0.5  # lifted clear of the floor: the legs move freely for a moment
    for _ in range(20):
        env.step(np.array([[0.0, 1.0, 0.0, 0.0, 0.0, 0.0]]))
    top = VecWalker.PD_CENTRE[1] + VecWalker.ACTION_SCALE[1]
    assert top - 0.1 < env.datas[0].qpos[4] < top + 0.02
    assert np.allclose(m.actuator_ctrlrange, m.jnt_range[3:])  # and MuJoCo would clip any target to the range


def test_pd_targets_cover_the_joint_ranges_without_a_dead_zone():
    import mujoco
    m = mujoco.MjModel.from_xml_path(str(WALKER_XML))
    lo, hi = m.jnt_range[3:, 0], m.jnt_range[3:, 1]
    low, high = VecWalker.PD_CENTRE - VecWalker.ACTION_SCALE, VecWalker.PD_CENTRE + VecWalker.ACTION_SCALE
    clipped = (np.maximum(lo - low, 0) + np.maximum(high - hi, 0)) / (high - low)
    assert clipped.max() < 0.02  # under 2 % of any joint's action range is clipped by the joint limit
    # the centre is a stance: feet flat (hip + knee + ankle = 0), the ankle under the hip
    hip, knee, ankle = VecWalker.PD_CENTRE[:3]
    assert abs(hip + knee + ankle) < 1e-9 and abs(0.45 * np.sin(-hip) - 0.5 * np.sin(hip + knee)) < 0.03


@pytest.mark.parametrize("scale", [0.8, 1.2])
def test_pd_motor_scale_scales_the_torque_and_keeps_the_target(scale):
    import mujoco
    envs = {s: VecWalker(1, action_mode="pd", params=WalkerParams(motor_scale=s), seed=8) for s in (1.0, scale)}
    target = 0.5  # knee angle (rad)
    a = np.zeros((1, 6))
    a[0, 1] = (target - VecWalker.PD_CENTRE[1]) / VecWalker.ACTION_SCALE[1]
    for env in envs.values():
        env.models[0].opt.gravity[:] = 0.0  # no weight: the lifted leg settles where the servo puts it
        env.datas[0].qpos[1] += 0.5
        for _ in range(150):
            env.step(a)
        assert env.datas[0].qpos[4] == pytest.approx(target, abs=0.01)
        assert env.models[0].actuator_gear[:, 0] == pytest.approx(1.0)
    # in one same state the weaker or stronger servo gives `scale` times the torque, clipped to `scale` times the limit
    rng = np.random.default_rng(0)
    q, v = envs[1.0].datas[0].qpos.copy(), rng.normal(size=9)
    q[3:] += 0.8 * rng.normal(size=6)  # far enough from the targets for some torques to reach their limits
    for env in envs.values():
        m, d = env.models[0], env.datas[0]
        d.qpos[:], d.qvel[:] = q, v
        d.ctrl[:] = VecWalker.PD_CENTRE + VecWalker.ACTION_SCALE * a[0]
        mujoco.mj_forward(m, d)
    nominal, scaled = envs[1.0].datas[0].qfrc_actuator[3:], envs[scale].datas[0].qfrc_actuator[3:]
    assert np.isclose(np.abs(nominal), VecWalker.TORQUE_LIMIT).any()  # the clipping is part of the comparison
    assert np.allclose(scaled, scale * nominal)
    assert np.allclose(envs[scale].models[0].actuator_forcerange[:, 1], scale * VecWalker.TORQUE_LIMIT)


def test_foot_contacts_and_the_reward_terms():
    env = VecWalker(2, seed=3, reward_weights={"forward": 1.0, "speed": 2.0, "alive": 0.5, "effort": 0.1,
                                               "flight": 1.0, "upright": 2.0})
    for _ in range(3):  # a start up to 1 cm high settles onto the floor
        env.step(np.zeros((2, 6)))
    assert env.foot_contacts().tolist() == [[True, True], [True, True]]  # standing on both feet
    env.datas[1].qpos[1] += 0.3  # lifted: no foot touches
    import mujoco
    mujoco.mj_forward(env.models[1], env.datas[1])
    assert env.foot_contacts().tolist() == [[True, True], [False, False]]
    speed, torque = np.array([1.2, 0.0]), np.array([[50.0, 0, 0, 0, 0, 25.0], [0.0] * 6])
    pitch = np.array([0.0, 0.3])
    reward, terms = env.reward(speed, np.array([True, True]), pitch, torque, env.foot_contacts(), np.zeros(2))
    assert terms["upright"].tolist() == pytest.approx([0.0, -2.0 * 0.09])
    assert terms["forward"].tolist() == pytest.approx([1.2, 0.0])
    assert terms["speed"][0] == pytest.approx(2.0) and terms["speed"][1] < 1e-3  # at the command, not standing
    assert terms["effort"].tolist() == pytest.approx([-0.1 * (0.5**2 + 0.5**2), 0.0])
    assert terms["flight"].tolist() == [0.0, -1.0] and terms["alive"].tolist() == [0.5, 0.5]
    assert reward == pytest.approx(sum(terms.values()))
    assert set(terms) == set(VecWalker.REWARD_WEIGHTS) == {"forward", "speed", "alive", "effort", "flight",
                                                            "upright", "clock"}  # the terms of the specification
    # velocity only: the reward is the forward speed itself
    fast = VecWalker(1, reward_weights=ONLY(forward=1.0))
    x0 = fast.x_position()[0]
    _, r, *_ = fast.step(np.zeros((1, 6)))
    assert r[0] == pytest.approx((fast.x_position()[0] - x0) / fast.dt, abs=1e-5)
    with pytest.raises(ValueError):
        VecWalker(1, reward_weights={"control": 1.0})


def test_the_mirror_image_walker_is_the_same_walker_with_its_legs_swapped_and_its_clock_half_a_period_on():
    obs = np.arange(19.0)[None] + 0.5
    m = VecWalker.mirror_obs(obs)
    assert m[0].tolist() == [0.5, 1.5, 5.5, 6.5, 7.5, 2.5, 3.5, 4.5, 8.5, 9.5, 10.5, 14.5, 15.5, 16.5, 11.5, 12.5,
                             13.5, -17.5, -18.5]
    assert np.array_equal(VecWalker.mirror_obs(m), obs) and obs[0, 2] == 2.5  # twice is nothing; a copy
    assert VecWalker.mirror_obs(obs[:, :17]).shape == (1, 17)  # without the clock
    t = torch.arange(6.0)[None]
    assert VecWalker.mirror_action(t).tolist() == [[3.0, 4.0, 5.0, 0.0, 1.0, 2.0]]
    # the physics agree: swap the legs of a walker's state and its commands, and it moves as the mirror image; the
    # reward is the same for both (the task itself is symmetric, which is what the symmetry loss assumes)
    a, b = VecWalker(1, seed=2), VecWalker(1, seed=2)
    da, db = a.datas[0], b.datas[0]
    db.qpos[3:], db.qvel[3:] = da.qpos[[6, 7, 8, 3, 4, 5]], da.qvel[[6, 7, 8, 3, 4, 5]]
    b.phase[:] = (a.phase + 0.5) % 1.0
    rng = np.random.default_rng(0)
    rewards = []
    for _ in range(40):
        act = rng.uniform(-0.5, 0.5, (1, 6))
        oa, ra, *_ = a.step(act)
        ob, rb, *_ = b.step(VecWalker.mirror_action(act))
        rewards.append((ra[0], rb[0]))
    assert np.allclose(VecWalker.mirror_obs(oa), ob, atol=1e-4)
    assert np.allclose(*zip(*rewards), atol=1e-3) and len({round(r, 3) for r, _ in rewards}) > 5


def test_effort_charges_the_joint_torque_the_same_way_in_both_action_modes():
    weights = ONLY(effort=1.0)
    torque, pd = VecWalker(1, reward_weights=weights, seed=1), VecWalker(1, reward_weights=weights, seed=1,
                                                                          action_mode="pd")
    _, r, *_ = torque.step(np.full((1, 6), 0.5))
    assert r[0] == pytest.approx(-6 * 0.5**2, rel=1e-5)  # half of every motor's limit
    _, r, *_ = pd.step(np.zeros((1, 6)))
    tau = pd.datas[0].qfrc_actuator[3:]
    assert np.abs(tau).max() > 1.0 and r[0] == pytest.approx(-((tau / VecWalker.TORQUE_LIMIT) ** 2).sum(), rel=1e-5)


def test_a_gait_clock_adds_its_phase_to_the_observation():
    env = VecWalker(3, params=WalkerParams(obs_noise=0.05), gait_period=0.8, seed=2)
    obs = env.reset()
    assert env.obs_dim == 19 and obs.shape == (3, 19)
    assert VecWalker(1, gait_period=None, reward_weights=ONLY()).obs_dim == 17  # no clock: 17 numbers
    assert np.allclose(obs[:, 17] ** 2 + obs[:, 18] ** 2, 1.0, atol=1e-6)  # a clock, not a sensor: no noise
    assert len(set(env.phase.tolist())) == 3  # each episode starts at a phase of its own
    phase = env.phase.copy()
    for _ in range(30):  # the clock turns by dt / period per control step and wraps at 1
        obs, *_ = env.step(np.zeros((3, 6)))
    assert np.allclose(env.phase, (phase + 30 * env.dt / 0.8) % 1.0)
    assert np.allclose(obs[:, 17:], np.stack([np.sin(2 * np.pi * env.phase), np.cos(2 * np.pi * env.phase)], 1),
                       atol=1e-6)
    # the clock's reward, per foot (mean over the two): a foot down in its own half of the cycle (the right foot's
    # is the first half, the left's the second) earns 1, a foot down in the middle of its swing (the other half's
    # middle 60 %) costs 1, and a foot down at either end of its swing (a tenth of a cycle) neither earns nor costs:
    # double support within 0.1 cycle of a change of foot is free, in mid-stance it costs the swinging foot's 1
    R, L, both, none = [True, False], [False, True], [True, True], [False, False]
    cases = [(0.25, R, 0.5), (0.25, both, 0.0), (0.25, L, -0.5), (0.25, none, 0.0),  # right's mid-stance
             (0.75, L, 0.5), (0.75, both, 0.0), (0.75, R, -0.5),  # left's mid-stance
             (0.05, both, 0.5), (0.45, both, 0.5), (0.55, both, 0.5), (0.95, both, 0.5),  # the ends: no charge
             (0.12, both, 0.0), (0.38, both, 0.0), (0.62, both, 0.0), (0.88, both, 0.0)]  # past them: charged
    w = VecWalker(1, gait_period=0.8, reward_weights=ONLY(clock=1.0))
    n = len(cases)
    phase, contact = np.array([c[0] for c in cases]), np.array([c[1] for c in cases])
    _, terms = w.reward(np.zeros(n), np.ones(n, bool), np.zeros(n), np.zeros((n, 6)), contact, phase)
    assert terms["clock"].tolist() == pytest.approx([c[2] for c in cases])
    with pytest.raises(ValueError):
        VecWalker(1, gait_period=None)  # the default reward rewards stepping with the clock: it needs one


def test_make_walker_takes_what_a_config_names_and_vecwalkers_defaults_for_the_rest():
    from r101.envs.walker import make_walker
    env = make_walker({"action_mode": "torque"}, 1)  # one set of defaults, VecWalker's: the clock is on
    default = VecWalker(1)
    assert (env.obs_dim, env.gait_period, env.command_speed) == (default.obs_dim, default.gait_period, 1.2)
    assert env.reward_weights == VecWalker.REWARD_WEIGHTS
    env = make_walker({"action_mode": "pd", "gait_period": None, "reward_weights": ONLY(forward=1.0),
                       "command_speed": 0.8, "episode_steps": 7}, 2, seed=3)
    assert (env.obs_dim, env.action_mode, env.command_speed, env.episode_steps, env.n_envs) == (17, "pd", 0.8, 7, 2)
    assert "obs_dim" not in vars(VecWalker)  # an attribute of each environment: 17 or 19 numbers


def _hand_made_walk(cycles=4, period=100, dt=0.01, right_step=0.5, left_step=0.5, limp=0.0):
    """A walk drawn by hand: in each period of 100 steps of 10 ms, right foot alone 40 steps, both 10, left alone
    40, both 10. The left foot lands left_step ahead of the right foot, the right foot right_step ahead of the left
    (0.5 m each: 0.25 m ahead of the hip, which moves at a steady (right_step + left_step) m/s); a swinging foot is
    under the hip and 5 cm up. The joints swing as sines, the left leg as the right one half a period later, plus
    `limp` rad."""
    T = cycles * period
    t = np.arange(T) % period
    right, left = (t < 50) | (t >= 90), (t >= 40)
    x = np.arange(T) * dt * (right_step + left_step) / (period * dt)
    foot_x, foot_z = np.zeros((T, 2)), np.zeros((T, 2))
    stance = {0: 0.15, 1: 0.15 + left_step}  # where each foot stands; the right foot has just landed at t = 0
    for k in range(T):
        if k and right[k] and not right[k - 1]:
            stance[0] = stance[1] + right_step
        if k and left[k] and not left[k - 1]:
            stance[1] = stance[0] + left_step
        for j, on in enumerate((right, left)):
            foot_x[k, j] = stance[j] if on[k] else x[k]
            foot_z[k, j] = 0.0 if on[k] else 0.05
    swing = 2 * np.pi * np.arange(T) / period
    joints = np.stack([0.4 * np.sin(swing), 0.5 + 0.3 * np.cos(swing), 0.1 * np.sin(2 * swing)], 1)  # right leg
    later = np.roll(joints, period // 2, axis=0)  # the left leg is the right leg half a period later
    return {"contact": np.stack([right, left], 1)[:, None], "x": x[:, None], "hip_x": x[:, None],
            "pitch": np.full((T, 1), 0.1), "hip_height": np.full((T, 1), 0.95), "foot_x": foot_x[:, None],
            "foot_z": foot_z[:, None], "joints": np.concatenate([joints, later + limp], 1)[:, None],
            "power": np.full((T, 1), 46.0), "torque": np.full((T, 1, 6), 0.2), "action": np.zeros((T, 1, 6)),
            "reward": np.ones((T, 1)), "alive": np.ones((T, 1), bool), "fell": np.array([False]), "dt": dt,
            "mass": np.array([23.0])}


def test_gait_measures_on_a_hand_made_walk():
    g = gait_measures(_hand_made_walk(), skip=0)
    assert g["speed"] == pytest.approx(1.0) and g["no_fall"] == 1.0
    assert g["flight"] == 0.0 and g["single_right"] == pytest.approx(0.4) and g["single_left"] == pytest.approx(0.4)
    assert g["double"] == pytest.approx(0.2) and g["lr_ratio"] == pytest.approx(1.0)
    assert g["pitch_abs"] == pytest.approx(0.1) and g["hip_height"] == pytest.approx(0.95)
    assert g["period"] == pytest.approx(1.0) and g["step_length"] == pytest.approx(0.5, abs=0.02)
    assert g["clearance"] == pytest.approx(0.05)
    assert g["cot"] == pytest.approx(46.0 / (23.0 * 9.81 * 1.0), rel=0.02) and g["effort"] == pytest.approx(0.24)
    assert g["action_change"] == 0.0 and g["return"] == pytest.approx(400.0)
    # both legs alike: equal steps, each foot reaching 0.25 m ahead of the hip, and no mirror error
    assert g["step_length_right"] == pytest.approx(0.5) and g["step_length_left"] == pytest.approx(0.5)
    assert g["step_length"] == pytest.approx(0.5) and g["step_ratio"] == pytest.approx(1.0)
    assert g["reach_right"] == pytest.approx(0.25) and g["reach_left"] == pytest.approx(0.25)
    for joint in ("hip", "knee", "ankle"):
        assert g[f"mirror_{joint}"] == pytest.approx(0.0, abs=1e-12)


def test_gait_measures_see_a_step_to_gait_that_single_support_times_cannot():
    # the right foot steps up 0.1 m past the left, the left 0.9 m past the right: equal in time, not in space
    rec = _hand_made_walk(cycles=5, right_step=0.1, left_step=0.9, limp=0.3)
    rec["contact"][220:223, 0, 0] = False  # a 3-step scuff in the right foot's stance: not a landing
    g = gait_measures(rec, skip=0)
    assert g["lr_ratio"] == pytest.approx(1.0, abs=0.02) and g["speed"] == pytest.approx(1.0)
    assert g["step_length_right"] == pytest.approx(0.1) and g["step_length_left"] == pytest.approx(0.9)
    assert g["step_ratio"] == pytest.approx(0.1 / 0.9) and g["step_length"] == pytest.approx(0.5)
    assert g["double"] == pytest.approx(0.2) and g["period"] == pytest.approx(1.0)
    assert g["reach_right"] == pytest.approx(0.25) and g["reach_left"] == pytest.approx(0.65)
    for joint in ("hip", "knee", "ankle"):  # the left leg is the right one half a period later, plus 0.3 rad
        assert g[f"mirror_{joint}"] == pytest.approx(0.3)
    # a swinging foot that brushes the floor for one step half-way through its swing has not landed: one landing per
    # swing, the period and the steps unchanged
    rec = _hand_made_walk(cycles=5)
    for k in range(0, 500, 100):
        rec["contact"][k + 70, 0, 0] = True  # the right foot swings from step 50 to 89
    g = gait_measures(rec, skip=0)
    assert g["period"] == pytest.approx(1.0) and g["step_length_right"] == pytest.approx(0.5)
    assert g["mirror_hip"] == pytest.approx(0.0, abs=1e-12)
    # a foot that never gets ahead of the hip: its farthest forward point is behind it
    rec = _hand_made_walk()
    rec["foot_x"][:, :, 0] -= 0.3
    g = gait_measures(rec, skip=0)
    assert g["reach_right"] == pytest.approx(-0.05) and g["reach_left"] == pytest.approx(0.25)
    # a foot put down behind the other: a negative step, and a negative ratio
    rec = _hand_made_walk(right_step=-0.2, left_step=1.2)
    g = gait_measures(rec, skip=0)
    assert g["step_length_right"] == pytest.approx(-0.2) and g["step_ratio"] < 0


def test_gait_measures_on_a_hand_made_run_and_a_limp():
    rec = _hand_made_walk()
    T = len(rec["x"])
    t = np.arange(T) % 100
    rec["contact"] = np.stack([t < 30, (t >= 50) & (t < 70)], 1)[:, None]  # a run: 30 % and 20 %, 50 % flight
    g = gait_measures(rec, skip=0)
    assert g["flight"] == pytest.approx(0.5) and g["double"] == 0.0 and g["single_right"] == pytest.approx(0.3)
    assert g["lr_ratio"] == pytest.approx(0.2 / 0.3)
    rec["contact"] = np.stack([t < 80, t >= 70], 1)[:, None]  # a limp: long on the right, short on the left
    g = gait_measures(rec, skip=0)
    assert g["lr_ratio"] == pytest.approx(0.2 / 0.7) and g["flight"] == 0.0
    # only the steps after `skip` and before a fall count; a fall is counted per episode
    rec = _hand_made_walk()
    rec = {k: (np.concatenate([v, v], 1) if np.ndim(v) > 1 else v) for k, v in rec.items()}
    rec["alive"][200:, 1] = False
    rec["fell"], rec["mass"] = np.array([False, True]), np.array([23.0, 23.0])
    g = gait_measures(rec, skip=100)
    assert g["no_fall"] == 0.5 and g["single_right"] == pytest.approx(0.4) and g["speed"] == pytest.approx(1.0)
    # every episode over before the window opens: nothing to measure, NaN without a warning
    rec["alive"][100:] = False
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        g = gait_measures(rec, skip=100)
    assert np.isnan(g["speed"]) and np.isnan(g["flight"]) and np.isnan(g["pitch_abs"]) and g["no_fall"] == 0.5


def test_record_gait_runs_a_policy_and_records_what_the_measures_need():
    env = VecWalker(2, episode_steps=60, seed=3)
    rec = record_gait(env, lambda obs: np.zeros((len(obs), 6)), steps=60)
    assert rec["contact"].shape == (60, 2, 2) and rec["foot_z"].shape == (60, 2, 2) and rec["x"].shape == (60, 2)
    assert rec["joints"].shape == (60, 2, 6) and rec["hip_x"].shape == (60, 2)
    assert np.allclose(rec["joints"][-1], np.array([d.qpos[3:] for d in env.datas]))
    assert np.abs(rec["hip_x"] - rec["x"]).max() < 0.05  # the hip is under the (upright) torso
    assert rec["contact"][5:10].all() and np.abs(rec["foot_z"][5:10]).max() < 0.01  # standing: feet flat, down
    assert np.allclose(rec["hip_height"][0], 1.0, atol=0.02) and rec["mass"].tolist() == pytest.approx([23, 23])
    g = gait_measures(rec, skip=0)
    assert g["flight"] < 0.1 and abs(g["speed"]) < 0.5 and 0 <= g["no_fall"] <= 1  # a slow collapse, no walk


def test_torch_env_returns_float32_tensors_on_the_device():
    env = TorchEnv(VecWalker(3, episode_steps=2), "cpu")
    assert (env.n_envs, env.obs_dim, env.act_dim, env.device.type) == (3, 19, 6, "cpu")
    obs = env.reset()
    assert isinstance(obs, torch.Tensor) and obs.dtype == torch.float32 and obs.shape == (3, 19)
    for _ in range(2):
        obs, r, term, trunc, info = env.step(torch.zeros(3, 6, requires_grad=True))
    assert obs.dtype == r.dtype == info["final_obs"].dtype == info["episode_return"].dtype == torch.float32
    assert term.dtype == trunc.dtype == torch.bool and trunc.all()
    assert all(v.device.type == "cpu" for v in (obs, r, term, trunc, *info.values()))
    assert env.privileged().dtype == torch.float32 and env.x_position().shape == (3,)


@pytest.mark.parametrize("device", DEVICES or [pytest.param("cuda", marks=pytest.mark.skip("no GPU"))])
def test_torch_env_on_a_gpu_gives_the_cpu_results(device):
    cpu, gpu = TorchEnv(VecWalker(2, seed=4), "cpu"), TorchEnv(VecWalker(2, seed=4), device)
    assert torch.equal(cpu.reset(), gpu.reset().cpu())
    a = torch.full((2, 6), 0.3)
    obs, r, term, trunc, info = gpu.step(a.to(device))
    assert obs.device.type == device and obs.dtype == r.dtype == torch.float32 and term.dtype == torch.bool
    assert torch.allclose(cpu.step(a)[0], obs.cpu())


def test_render_shows_the_walker():
    env = VecWalker(1)
    image = env.render(width=240, height=180)
    assert image.shape == (180, 240, 3) and image.dtype == np.uint8
    colours = np.unique(image.reshape(-1, 3), axis=0)
    assert len(colours) > 50
    orange = (image[..., 0] > 180) & (image[..., 1] > 70) & (image[..., 1] < 160) & (image[..., 2] < 90)
    assert orange.sum() > 50  # the right leg, nearer the camera


def test_pasted_sources_run_in_a_namespace_with_only_the_notebook_names():
    # The notebook pastes WalkerParams, VecWalker, TorchEnv, record_gait and gait_measures: they may use only np,
    # torch, mujoco, dataclass, field, viz_render (r101.viz.render under another name) and the names of their own
    # module (here the model's path and the module-level constants).
    import inspect
    from dataclasses import dataclass, field
    import mujoco
    import r101.envs.walker as walker
    from r101.viz import render
    namespace = {"np": np, "torch": torch, "mujoco": mujoco, "dataclass": dataclass, "field": field,
                 "viz_render": render, "WALKER_XML": WALKER_XML}
    for name in ("DEFAULT_RANGES", "MAX_DELAY"):
        namespace[name] = getattr(walker, name)
    for obj in (walker.WalkerParams, walker.VecWalker, walker.TorchEnv, walker.record_gait, walker.gait_measures):
        exec(inspect.getsource(obj), namespace)
    pasted = namespace["TorchEnv"](namespace["VecWalker"](2, seed=1, action_mode="pd", gait_period=0.8), "cpu")
    ours = TorchEnv(VecWalker(2, seed=1, action_mode="pd", gait_period=0.8), "cpu")
    a = torch.full((2, 6), 0.3)
    assert torch.equal(pasted.reset(), ours.reset()) and torch.equal(pasted.step(a)[0], ours.step(a)[0])
    zero = lambda obs: np.zeros((len(obs), 6))  # noqa: E731
    g = namespace["gait_measures"](namespace["record_gait"](namespace["VecWalker"](2, seed=1), zero, steps=30), skip=0)
    np.testing.assert_equal(g, gait_measures(record_gait(VecWalker(2, seed=1), zero, steps=30), skip=0))
    assert pasted.env.render(width=64, height=48).shape == (48, 64, 3)


@pytest.mark.parametrize("name", CHECKPOINTS)
def test_shipped_checkpoint_rebuilds_its_environment_and_stays_up(name):
    from r101.envs.walker import make_walker
    from r101.learn.ppo import load_policy
    path = ROOT / "checkpoints" / f"{name}.pt"
    if not path.is_file():
        pytest.skip(f"{path.name} not trained yet")
    assert path.stat().st_size < 5e6
    model, obs_norm, config, metrics = load_policy(path)
    assert set(torch.load(path, map_location="cpu", weights_only=True)) == {"state_dict", "config", "metrics"}
    env = TorchEnv(make_walker(config, n_envs=1, seed=123), "cpu")
    assert env.obs_dim == config["obs_dim"]
    obs = env.reset()
    for _ in range(200):
        obs, r, term, trunc, info = env.step(model.act(obs_norm(obs), deterministic=True)[0])
        assert not info["nonfinite"].any()
        if name != "walker_velocity_only":
            assert not term.any(), "the policy fell within 200 steps"
    assert torch.isfinite(obs).all()
