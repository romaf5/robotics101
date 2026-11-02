"""Motion tracking on the planar walker (notebook 5, Part 21): record_reference, tracking_reward, TrackingWalker and
the training script tools/train/nb5_walker.py."""
import importlib.util
import pathlib

import numpy as np, pytest, torch

from r101.envs.walker import (TrackingWalker, VecWalker, load_tracking, make_tracking_walker, make_walker,
                              record_gait, record_reference, reference_fingerprint, tracking_reward)

ROOT = pathlib.Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "tools" / "train" / "nb5_walker.py"
NOISE = VecWalker.INIT_NOISE
KEYS = {"phase", "qpos", "qvel", "joints", "height", "pitch", "speed", "period", "source_period", "slow", "dt",
        "stride", "cycles"}


def synthetic_reference(K=150, period=1.2, swing=0.3, speed=0.5):
    """A reference made by hand: the torso at standing height moving at `speed`, the hips swinging ±swing rad in
    antiphase once per cycle, everything else still."""
    phase = np.arange(K) / K
    angle, rate = 2 * np.pi * phase, 2 * np.pi / period
    qpos, qvel = np.zeros((K, 9)), np.zeros((K, 9))
    qpos[:, 0], qpos[:, 1], qvel[:, 0] = speed * period * phase, 1.2, speed
    qpos[:, 3], qpos[:, 6] = swing * np.sin(angle), swing * np.sin(angle + np.pi)
    qvel[:, 3], qvel[:, 6] = swing * rate * np.cos(angle), swing * rate * np.cos(angle + np.pi)
    return {"phase": phase, "qpos": qpos, "qvel": qvel, "joints": qpos[:, 3:], "height": qpos[:, 1],
            "pitch": qpos[:, 2], "speed": qvel[:, 0], "period": period, "source_period": period, "slow": 1.0,
            "dt": 0.008, "stride": speed * period, "cycles": 1}


@pytest.fixture(scope="module")
def nominal():
    """walker_nominal as a function of NumPy observations, and its config."""
    from r101.learn.ppo import load_policy
    path = ROOT / "checkpoints" / "walker_nominal.pt"
    if not path.is_file():
        pytest.skip("walker_nominal.pt not trained yet")
    model, obs_norm, config, _ = load_policy(path)
    return (lambda obs: model.act(obs_norm(torch.as_tensor(obs)), deterministic=True)[0].numpy()), config


@pytest.fixture(scope="module")
def references(nominal):
    """walker_nominal's reference at its own speed and 1.5 times slower, from the same 2 walkers and 500 steps."""
    policy, config = nominal
    return {slow: record_reference(policy, steps=500, slow=slow, env=make_walker(config, 2, seed=3), skip=200)
            for slow in (1.0, 1.5)}


# ---- record_reference -------------------------------------------------------------------------------------------

def test_record_reference_returns_one_gait_cycle_of_the_policy_played_slow_times_slower(references):
    ref = references[1.5]
    assert set(ref) == KEYS
    K = 150  # one sample per control step of the slowed cycle: 0.8 s × 1.5 / 8 ms
    assert ref["period"] == pytest.approx(1.2) and ref["source_period"] == pytest.approx(0.8)
    assert ref["slow"] == 1.5 and ref["dt"] == pytest.approx(0.008) and ref["cycles"] >= 4
    np.testing.assert_allclose(ref["phase"], np.arange(K) / K)
    assert ref["qpos"].shape == ref["qvel"].shape == (K, 9) and ref["joints"].shape == (K, 6)
    np.testing.assert_array_equal(ref["joints"], ref["qpos"][:, 3:])
    np.testing.assert_array_equal(ref["height"], ref["qpos"][:, 1])
    np.testing.assert_array_equal(ref["pitch"], ref["qpos"][:, 2])
    np.testing.assert_array_equal(ref["speed"], ref["qvel"][:, 0])
    # walker_nominal walks at 1.2 m/s with a 0.96 m stride; slowed, the stride stays and the speed is 0.8 m/s
    assert ref["speed"].mean() == pytest.approx(0.8, abs=0.03)
    assert ref["stride"] == pytest.approx(0.96, abs=0.03)
    assert ref["stride"] == pytest.approx(ref["speed"].mean() * ref["period"], rel=0.02)
    # x is the distance since phase 0: it starts at 0 and grows through the cycle, short of one stride
    assert ref["qpos"][0, 0] == 0.0 and (np.diff(ref["qpos"][:, 0]) > 0).all() and ref["qpos"][-1, 0] < ref["stride"]
    # the averaged cycle closes on itself: from its last sample to its first a step like those either side of it
    q = ref["qpos"][:, 1:]
    wrap, beside = np.abs(q[0] - q[-1]), np.maximum(np.abs(q[-1] - q[-2]), np.abs(q[1] - q[0]))
    assert (wrap <= 1.5 * beside + 1e-3).all(), (wrap, beside)
    # an upright torso and both knees bending through the swing (the walk's knee fold reaches about 1.15 rad)
    assert np.abs(ref["pitch"]).max() < 0.1 and ref["height"].min() > 1.1
    assert ref["joints"][:, 1].max() > 1.0 and ref["joints"][:, 4].max() > 1.0


def test_slowing_keeps_the_poses_at_each_phase_and_divides_the_rates(references):
    own, slow = references[1.0], references[1.5]
    assert own["qpos"].shape == (100, 9) and own["period"] == pytest.approx(0.8)
    # the phases k/150 with k a multiple of 3 are the phases 2k/300 = j/100 of the reference at its own speed
    np.testing.assert_allclose(slow["qpos"][::3], own["qpos"][::2], atol=1e-12)
    np.testing.assert_allclose(slow["qvel"][::3], own["qvel"][::2] / 1.5, atol=1e-12)
    assert slow["stride"] == pytest.approx(own["stride"]) and slow["cycles"] == own["cycles"]


def test_the_reference_is_its_own_mirror_image_half_a_cycle_later(references):
    # Why one clock suffices and VecWalker.mirror_obs stays valid: half a cycle on, each leg does what the other did.
    for ref in references.values():
        joints, half = ref["joints"], len(ref["phase"]) // 2
        mirrored = np.roll(joints, -half, axis=0)[:, [3, 4, 5, 0, 1, 2]]
        assert np.abs(mirrored - joints).mean() < 0.1


def test_record_reference_needs_a_gait_clock_and_a_whole_cycle_without_a_fall():
    zero = lambda obs: np.zeros((len(obs), 6))  # noqa: E731  (the knees buckle and the walker falls)
    with pytest.raises(ValueError, match="gait clock"):
        record_reference(zero, steps=10, env=VecWalker(1, gait_period=None, reward_weights={"clock": 0.0}))
    with pytest.raises(ValueError, match="whole gait cycle"):
        record_reference(zero, steps=300, env=VecWalker(2, seed=1), skip=250)


# ---- tracking_reward --------------------------------------------------------------------------------------------

def _matched(n=5, seed=0):
    rng = np.random.default_rng(seed)
    q, v, q_dot = rng.normal(size=(n, 7)), rng.normal(size=n), rng.normal(size=(n, 7))
    return q, v, 1.2 + 0.05 * rng.normal(size=n), q_dot


def test_tracking_reward_is_one_when_the_state_matches_the_reference_exactly():
    q, v, z, q_dot = _matched()
    reward, terms = tracking_reward(q, q.copy(), v, v.copy(), z, z.copy(), q_dot, q_dot.copy())
    np.testing.assert_allclose(reward, 1.0)
    assert set(terms) == {"pose", "speed", "height", "rates"}
    for name, weight in {"pose": 0.6, "speed": 0.2, "height": 0.1, "rates": 0.1}.items():
        np.testing.assert_allclose(terms[name], weight)
    np.testing.assert_allclose(sum(terms.values()), reward)


def test_each_tracking_term_is_its_weight_times_the_exponential_of_its_error():
    q, v, z, q_dot = _matched(n=3)
    q_ref, v_ref, z_ref, q_dot_ref = q.copy(), v.copy(), z.copy(), q_dot.copy()
    q_ref[:, 4] += 0.1  # 0.1 rad off on one joint
    v_ref += 0.2  # m/s
    z_ref -= 0.05  # m
    q_dot_ref += 1.0  # 1 rad/s off on all seven rates
    reward, terms = tracking_reward(q, q_ref, v, v_ref, z, z_ref, q_dot, q_dot_ref)
    expected = {"pose": 0.6 * np.exp(-2 * 0.01), "speed": 0.2 * np.exp(-10 * 0.04),
                "height": 0.1 * np.exp(-40 * 0.0025), "rates": 0.1 * np.exp(-0.1 * 7)}
    for name, value in expected.items():
        np.testing.assert_allclose(terms[name], value, rtol=1e-9)
    np.testing.assert_allclose(reward, sum(expected.values()), rtol=1e-9)
    assert reward.shape == (3,)


# ---- TrackingWalker ---------------------------------------------------------------------------------------------

def test_the_walker_in_the_reference_state_earns_one_and_stays_healthy():
    env = TrackingWalker(3, synthetic_reference(), seed=2)
    reached = (env.phase + env.dt / env.gait_period) % 1.0  # the reward compares the state a step reaches ...
    ref = env.reference_state(reached)  # ... with the reference at the phase that step reaches
    import mujoco
    for i, d in enumerate(env.datas):
        d.qpos[:], d.qvel[:] = ref[i, :9], ref[i, 9:]
        mujoco.mj_forward(env.models[i], d)
    state = env._state(range(3))
    healthy = env._healthy(state)
    assert healthy.all() and not env.lost.any() and np.allclose(env.pose_error, 0.0)
    reward, terms = env.reward(ref[:, 9], healthy, state[:, 2], np.zeros((3, 6)), env.foot_contacts(), env.phase)
    np.testing.assert_allclose(reward, 1.0)
    assert set(terms) == {"pose", "speed", "height", "rates"}


def test_the_clock_is_the_reference_phase_advancing_one_sample_per_step_and_wrapping():
    env = TrackingWalker(2, synthetic_reference(K=150, period=1.2), seed=0)
    assert env.gait_period == pytest.approx(1.2) and env.obs_dim == 19  # the walker's own clock: no second input
    obs = env.reset()
    np.testing.assert_allclose(obs[:, 17:19], np.stack([np.sin(2 * np.pi * env.phase),
                                                        np.cos(2 * np.pi * env.phase)], 1), atol=1e-6)
    before = env.phase.copy()
    obs, *_ = env.step(np.zeros((2, 6)))
    np.testing.assert_allclose(env.phase, (before + 1 / 150) % 1.0, atol=1e-12)  # 8 ms of a 1.2 s cycle
    env.phase[:] = 1.0 - 0.5 / 150
    obs, *_ = env.step(np.zeros((2, 6)))
    np.testing.assert_allclose(env.phase, 0.5 / 150, atol=1e-12)  # wrapped
    np.testing.assert_allclose(obs[:, 17:19], [[np.sin(np.pi / 150), np.cos(np.pi / 150)]] * 2, atol=1e-6)
    # the mirror-image walker's clock is half a cycle on, as VecWalker.mirror_obs assumes
    np.testing.assert_allclose(VecWalker.mirror_obs(obs)[:, 17:19], [[np.sin(np.pi / 150 + np.pi),
                                                                      np.cos(np.pi / 150 + np.pi)]] * 2, atol=1e-6)


def test_reference_state_initialisation_covers_all_phases():
    ref = synthetic_reference()
    env = TrackingWalker(300, ref, seed=4)
    counts = np.histogram(env.phase, bins=10, range=(0, 1))[0]
    assert counts.min() >= 15, counts  # 30 expected in each tenth of the cycle
    state = env._state(range(300))
    target = env.reference_state(env.phase)
    target[:, 0] = 0.0  # each episode starts at x = 0
    assert np.abs(state - target).max() <= NOISE + 1e-12  # the reference's state there, with the start noise
    assert np.abs(state - target).max() > NOISE / 2  # (and the noise is there)
    # an episode that ends starts again from the reference, at a phase of its own
    env.datas[0].qpos[1] = 0.5  # torso on the floor
    _, _, terminated, _, _ = env.step(np.zeros((300, 6)))
    assert terminated[0]
    s = env._state([0])[0]
    t = env.reference_state(env.phase[:1])[0]
    t[0] = 0.0
    assert np.abs(s - t).max() <= NOISE + 1e-12


def test_a_large_pose_error_ends_the_episode_and_a_small_one_does_not():
    import mujoco
    env = TrackingWalker(2, synthetic_reference(swing=0.0, speed=0.0), max_pose_error=1.0, seed=1)
    env.datas[0].qpos[4] += 1.2  # right knee 1.2 rad from the reference: 1.44 rad² of pose error
    env.datas[1].qpos[4] += 0.3  # 0.09 rad²
    for m, d in zip(env.models, env.datas):
        mujoco.mj_forward(m, d)
    _, _, terminated, truncated, info = env.step(np.zeros((2, 6)))
    assert terminated.tolist() == [True, False] and not truncated.any()
    assert env.lost.tolist() == [True, False]
    assert env.pose_error[0] > 1.0 and env.pose_error[1] < 0.2
    z, pitch = info["final_obs"][0, :2]
    assert 0.8 < z < 2.0 and abs(pitch) < 1.0  # it had not fallen: it had lost the reference
    assert env.t[0] == 0 and env.t[1] == 1  # and it started a new episode


def test_reference_pose_interpolates_the_samples_and_wraps():
    ref = synthetic_reference(K=150)
    env = TrackingWalker(1, ref)
    K = 150
    np.testing.assert_allclose(env.reference_pose(ref["phase"]), ref["qpos"], atol=1e-12)
    assert env.reference_pose(0.25).shape == (9,) and env.reference_pose(np.zeros(4)).shape == (4, 9)
    np.testing.assert_allclose(env.reference_pose(1.0), env.reference_pose(0.0), atol=1e-12)
    np.testing.assert_allclose(env.reference_pose(1.5 / K), (ref["qpos"][1] + ref["qpos"][2]) / 2, atol=1e-12)
    # between the last sample and the next cycle's first, x runs on to one stride instead of jumping back
    last = env.reference_pose((K - 0.5) / K)
    assert last[0] == pytest.approx((ref["qpos"][-1, 0] + ref["stride"]) / 2)
    np.testing.assert_allclose(last[1:], (ref["qpos"][-1, 1:] + ref["qpos"][0, 1:]) / 2, atol=1e-12)
    np.testing.assert_allclose(env.reference_state(0.5)[9:], ref["qvel"][75], atol=1e-12)


def test_a_seed_determines_the_tracking_rollout():
    def rollout(seed):
        env = TrackingWalker(3, synthetic_reference(), episode_steps=15, seed=seed)
        rng = np.random.default_rng(7)
        out = [env.reset()]
        for _ in range(40):
            obs, r, term, trunc, info = env.step(rng.uniform(-1, 1, (3, 6)))
            out += [obs, r[:, None], term[:, None], trunc[:, None]]
        return np.concatenate(out, 1)
    assert np.array_equal(rollout(0), rollout(0)) and not np.array_equal(rollout(0), rollout(1))


def test_the_ghost_is_the_reference_drawn_over_the_walker():
    env = TrackingWalker(1, synthetic_reference(swing=0.5))
    import mujoco
    d = env.datas[0]
    d.qpos[3:] = 0.0  # the walker stands straight while the reference swings its hips
    mujoco.mj_forward(env.models[0], d)
    before = d.qpos.copy()
    plain, ghosted = env.render(width=240, height=180, ghost=False), env.render(width=240, height=180)
    assert plain.shape == ghosted.shape == (180, 240, 3) and ghosted.dtype == np.uint8
    changed = np.abs(plain.astype(int) - ghosted.astype(int)).sum(-1) > 30
    assert changed.sum() > 200  # the ghost's swung legs where the walker has none
    np.testing.assert_array_equal(d.qpos, before)  # drawing the ghost leaves the walker alone
    # ... and the picture after it (two renders of one state may differ by a few levels: EGL's first frame)
    assert np.abs(env.render(width=240, height=180, ghost=False).astype(int) - plain).max() <= 8


def test_the_ghost_is_far_lighter_than_every_part_of_the_walker():
    # Under red-green colour blindness hues fail (a green ghost and the orange leg turn the same olive), lightness
    # does not. Where the ghost stands on its own, over the floor, it is far lighter than the torso and both legs.
    import mujoco
    env = TrackingWalker(1, synthetic_reference(swing=0.5))
    m, d = env.models[0], env.datas[0]
    env.phase[0] = 0.25  # the reference's right hip 0.5 rad back, its left 0.5 rad forward
    d.qpos[3:] = 0.0
    d.qpos[3], d.qpos[6] = -0.25, 0.25  # the walker's the other way round, both legs in view
    mujoco.mj_forward(m, d)
    plain, ghosted = env.render(ghost=False), env.render()
    seg = mujoco.Renderer(m, 360, 480)  # which geom of the walker's own picture each pixel shows
    try:
        seg.enable_segmentation_rendering()
        seg.update_scene(d, camera="track")
        ids = seg.render()
    finally:
        seg.close()
    geom = np.where(ids[..., 1] == mujoco.mjtObj.mjOBJ_GEOM, ids[..., 0], -1)
    part = {name: np.isin(geom, [m.geom(g).id for g in geoms]) for name, geoms in
            (("torso", ["torso"]), ("right leg", ["right_thigh", "right_shin", "right_foot"]),
             ("left leg", ["left_thigh", "left_shin", "left_foot"]))}
    ghost_alone = (np.abs(plain.astype(int) - ghosted).sum(-1) > 60) & (geom == m.geom("floor").id)

    def lightness(pixels):  # CIE L* (0 black .. 100 white) of sRGB pixels, the median
        c = pixels / 255.0
        linear = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
        y = linear @ [0.2126, 0.7152, 0.0722]
        return float(np.median(116 * np.cbrt(y) - 16))
    assert ghost_alone.sum() > 200
    for name, mask in part.items():
        assert lightness(ghosted[ghost_alone]) > lightness(plain[mask]) + 15, name


def test_make_tracking_walker_takes_the_settings_a_config_names():
    config = {"action_mode": "torque", "frame_skip": 4, "episode_steps": 500, "max_pose_error": 2.0}
    env = make_tracking_walker(config, synthetic_reference(), 2, seed=5)
    assert isinstance(env, TrackingWalker) and env.episode_steps == 500 and env.max_pose_error == 2.0
    assert env.n_envs == 2 and env.action_mode == "torque"
    rec = record_gait(env, lambda obs: np.zeros((len(obs), 6)), steps=5)  # the gait tools take it as a VecWalker
    assert rec["reward"].shape == (5, 2) and (rec["reward"] <= 1.0).all()


# ---- pasted into the notebook -------------------------------------------------------------------------------------

def _pasted():
    """A notebook's namespace after Part 21 pastes the tracking code with src(...): only the setup cell's names
    (np, torch, mujoco, dataclass, field, viz_render and the walker module's constants), notebook 4's WalkerParams
    and VecWalker, then _periodic_interp, record_reference, tracking_reward, TrackingWalker and make_tracking_walker
    as the module's walker.py header says."""
    import inspect
    from dataclasses import dataclass, field
    import mujoco
    import r101.envs.walker as walker
    from r101.viz import render
    namespace = {"np": np, "torch": torch, "mujoco": mujoco, "dataclass": dataclass, "field": field,
                 "viz_render": render, "WALKER_XML": walker.WALKER_XML, "DEFAULT_RANGES": walker.DEFAULT_RANGES,
                 "MAX_DELAY": walker.MAX_DELAY}
    for obj in (walker.WalkerParams, walker.VecWalker, walker._periodic_interp, walker.record_reference,
                walker.tracking_reward, walker.TrackingWalker, walker.make_tracking_walker):
        exec(inspect.getsource(obj), namespace)
    return namespace


def test_pasted_tracking_walker_reproduces_the_library_bit_for_bit():
    pasted = _pasted()["make_tracking_walker"]({"episode_steps": 50}, synthetic_reference(), 2, seed=3)
    ours = make_tracking_walker({"episode_steps": 50}, synthetic_reference(), 2, seed=3)
    assert type(pasted) is not TrackingWalker  # (the pasted class, not the library's)
    np.testing.assert_array_equal(pasted.reset(), ours.reset())
    rng = np.random.default_rng(0)
    ended = 0
    for _ in range(60):  # past the 50-step limit, and through episodes that end early: resets in the reference
        action = rng.uniform(-1, 1, (2, 6))
        np.testing.assert_equal(pasted.step(action), ours.step(action))  # obs, reward, ends and info, exactly
        np.testing.assert_equal((pasted.pose_error, pasted.lost, pasted.last_terms),
                                (ours.pose_error, ours.lost, ours.last_terms))
        ended += int(ours.t.min() == 0)
    assert ended >= 1
    assert np.abs(pasted.render(0, 64, 48).astype(int) - ours.render(0, 64, 48)).max() <= 8  # and draws the ghost


def test_pasted_record_reference_reproduces_the_library_bit_for_bit(nominal):
    policy, config = nominal
    pasted = _pasted()["record_reference"](policy, steps=250, env=make_walker(config, 2, seed=3), skip=20)
    ours = record_reference(policy, steps=250, env=make_walker(config, 2, seed=3), skip=20)
    assert set(pasted) == KEYS and pasted["cycles"] >= 1
    np.testing.assert_equal(pasted, ours)


# ---- load_tracking ------------------------------------------------------------------------------------------------

def _write_pair(folder, trained_on, reference):
    """walker_track.pt, a policy (untrained weights) whose config says it was trained to track the motion
    trained_on, and walker_reference.npz holding the motion reference, written into folder as the script writes
    them."""
    from r101.learn import hub
    from r101.learn.ppo import ActorCritic, RunningNorm, save_policy
    config = {"name": "walker_track", "episode_steps": 500, "reference_fingerprint": reference_fingerprint(trained_on)}
    save_policy(folder / "walker_track.pt", ActorCritic(19, 6), RunningNorm(19), config, {"track_reward": 0.9})
    hub.save_demos(folder / "walker_reference.npz", reference, {"source": "walker_nominal.pt"},
                   {"fingerprint": reference_fingerprint(reference)})


def test_reference_fingerprint_is_the_training_scripts(script):
    one, other = synthetic_reference(), synthetic_reference(swing=0.4)
    for motion in (one, other):
        assert reference_fingerprint(motion) == script.fingerprint(motion)
    assert reference_fingerprint(one) != reference_fingerprint(other) and len(reference_fingerprint(one)) == 16


def test_load_tracking_returns_a_policy_with_the_reference_it_was_trained_to_track(tmp_path, monkeypatch):
    from r101.learn import hub
    monkeypatch.setattr(hub, "CHECKPOINTS", tmp_path)
    motion = synthetic_reference()
    _write_pair(tmp_path, motion, motion)
    model, obs_norm, config, metrics, reference = load_tracking()
    assert config["reference_fingerprint"] == reference_fingerprint(reference) and metrics == {"track_reward": 0.9}
    assert set(reference) == KEYS
    np.testing.assert_array_equal(reference["qpos"], motion["qpos"])
    assert type(reference["period"]) is float and type(reference["cycles"]) is int  # numbers, not 0-d arrays
    env = make_tracking_walker(config, reference, 2)
    assert env.episode_steps == 500 and env.gait_period == 1.2
    assert model.act(obs_norm(torch.as_tensor(env.reset())), deterministic=True)[0].shape == (2, 6)


def test_load_tracking_refuses_a_policy_trained_to_track_another_motion(tmp_path, monkeypatch):
    # e.g. after a learner re-recorded the reference (or retrained the policy) and wrote only one of the two files
    from r101.learn import hub
    monkeypatch.setattr(hub, "CHECKPOINTS", tmp_path)
    trained_on, other = synthetic_reference(), synthetic_reference(swing=0.4)
    _write_pair(tmp_path, trained_on, other)
    with pytest.raises(ValueError) as error:
        load_tracking()
    for part in ("checkpoints/walker_track.pt", "checkpoints/walker_reference.npz", reference_fingerprint(trained_on),
                 reference_fingerprint(other), hub.rebuild_command("walker_track.pt")):
        assert part in str(error.value), (part, str(error.value))


def test_load_tracking_names_hubs_rebuild_command_for_a_missing_file(tmp_path, monkeypatch):
    from r101.learn import hub
    monkeypatch.setattr(hub, "CHECKPOINTS", tmp_path)
    motion = synthetic_reference()
    for missing in ("walker_track.pt", "walker_reference.npz"):
        with pytest.raises(FileNotFoundError) as expected:
            hub.require(missing)
        with pytest.raises(FileNotFoundError) as error:
            load_tracking()
        assert str(error.value) == str(expected.value)
        _write_pair(tmp_path, motion, motion)
        (tmp_path / "walker_reference.npz").unlink()  # the policy is there now; its reference is not


def test_the_shipped_tracking_policy_loads_with_its_reference():
    if not (ROOT / "checkpoints" / "walker_track.pt").is_file():
        pytest.skip("walker_track.pt not trained yet")
    model, obs_norm, config, metrics, reference = load_tracking()
    assert reference_fingerprint(reference) == config["reference_fingerprint"] and metrics["threshold_met"]
    assert reference["period"] == pytest.approx(1.2) and reference["qpos"].shape == (150, 9)


# ---- the training script and the shipped files --------------------------------------------------------------------

@pytest.fixture(scope="module")
def script():
    """tools/train/nb5_walker.py as a module (its main() does not run)."""
    spec = importlib.util.spec_from_file_location("nb5_walker", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_bars_are_the_briefs(script):
    good = {"track_reward": 0.6, "speed_ratio": 0.8, "no_fall": 0.8}
    assert all(met for _, met in script.check(good).values())
    for key, value in (("track_reward", 0.599), ("speed_ratio", 0.79), ("speed_ratio", 1.21), ("no_fall", 0.79)):
        bars = script.check({**good, key: value})
        assert not all(met for _, met in bars.values()), (key, value)
    assert script.EVAL_EPISODES == 100


def test_a_trial_is_written_only_to_out_and_never_into_checkpoints(script, tmp_path):
    assert script.destination(None, fast=True) is None  # nothing written
    assert script.destination(tmp_path, fast=True) == tmp_path
    for inside in (ROOT / "checkpoints", ROOT / "checkpoints" / "sub"):
        for fast, force in ((True, False), (False, True), (False, False)):  # the registry nb5.py writes checkpoints/
            with pytest.raises(SystemExit, match="python tools/train/nb5.py walker_track"):
                script.destination(inside, fast=fast, force=force)
    with pytest.raises(SystemExit, match="needs --out.*python tools/train/nb5.py walker_track"):
        script.destination(None, fast=False)
    assert script.destination(tmp_path, fast=False) == tmp_path
    assert script.destination(tmp_path, fast=False, force=True) == tmp_path


@pytest.mark.slow
def test_the_script_runs_fast_into_out_and_writes_files_that_load(tmp_path):
    import os
    import subprocess
    import sys
    from r101.learn.ppo import load_policy
    before = sorted((p.name, p.stat().st_mtime_ns) for p in (ROOT / "checkpoints").iterdir())
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    result = subprocess.run([sys.executable, str(SCRIPT), "walker_track", "--fast", "--out", str(tmp_path)], env=env,
                            capture_output=True, text=True, timeout=600)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "(not checked: --fast)" in result.stdout
    assert sorted(p.name for p in tmp_path.iterdir()) == ["walker_reference.npz", "walker_track.pt"]
    _, _, config, metrics = load_policy(tmp_path / "walker_track.pt")
    assert metrics["fast"] is True and metrics["episodes"] == 4 and config["total_steps"] == 20_000
    assert sorted((p.name, p.stat().st_mtime_ns) for p in (ROOT / "checkpoints").iterdir()) == before


def test_a_trial_below_the_bars_is_written_only_with_force(script, tmp_path, monkeypatch, capsys):
    from r101.learn.ppo import ActorCritic, RunningNorm, load_policy
    ref = synthetic_reference()

    def fake_train(track_reward):  # train's result without training: an untrained policy and these measures
        def train(*args, **kwargs):
            metrics = {"episodes": 100, "seed": 777777, "track_reward": track_reward, "track_return": track_reward,
                       "speed": 0.5, "reference_speed": 0.5, "speed_ratio": 1.0, "no_fall": 0.9, "fell": 0.0,
                       "lost": 0.1, "no_fall_free": 1.0, "terms": {}, "rms_error": {}, "gait": {}}
            return (ActorCritic(19, 6), RunningNorm(19), {"name": "walker_track"}, metrics,
                    (ref, {"source": "walker_nominal.pt"}, {"fingerprint": script.fingerprint(ref)}))
        return train
    threads = torch.get_num_threads()
    try:
        for name, track_reward, extra, code, written in (("below", 0.5, [], 1, False),
                                                        ("forced", 0.5, ["--force"], 0, True),
                                                        ("met", 0.9, [], 0, True)):
            monkeypatch.setattr(script, "train", fake_train(track_reward))
            out = tmp_path / name
            assert script.main(["walker_track", "--out", str(out), *extra]) == code, name
            files = sorted(p.name for p in out.iterdir()) if out.exists() else []
            assert files == (["walker_reference.npz", "walker_track.pt"] if written else []), name
            if written:
                assert load_policy(out / "walker_track.pt")[3]["threshold_met"] is (track_reward >= 0.6), name
    finally:
        torch.set_num_threads(threads)
    assert "not written (--force writes it anyway)" in capsys.readouterr().out


def test_the_written_files_load_safely_even_from_numpy_numbers(script, tmp_path):
    from r101.learn import hub
    from r101.learn.ppo import ActorCritic, RunningNorm, load_policy
    ref = synthetic_reference()
    metrics = {"track_reward": np.float64(0.7), "terms": {"pose": np.float64(0.4)}, "episodes": np.int64(100)}
    config = {"name": "walker_track", "gait_period": np.float64(1.2), "ppo": {"hidden": (64, 64)}}
    script.write_files(tmp_path, ActorCritic(19, 6), RunningNorm(19), config, metrics, ref, {"source": "x"},
                       {"fingerprint": script.fingerprint(ref)})
    assert sorted(p.name for p in tmp_path.iterdir()) == ["walker_reference.npz", "walker_track.pt"]
    _, _, cfg, met = load_policy(tmp_path / "walker_track.pt")  # weights_only=True
    assert met["terms"]["pose"] == 0.4 and type(met["track_reward"]) is float and cfg["ppo"]["hidden"] == [64, 64]
    with np.load(tmp_path / "walker_reference.npz", allow_pickle=False) as f:
        arrays = {k: f[k] for k in f.files}
    assert arrays["qpos"].shape == (150, 9) and float(arrays["period"]) == 1.2
    env = TrackingWalker(1, {k: v for k, v in arrays.items() if k not in ("config", "metrics")})
    assert env.gait_period == 1.2 and script.fingerprint(env.reference) == script.fingerprint(ref)
    assert hub.json.loads(str(arrays["metrics"]))["fingerprint"] == script.fingerprint(ref)


def test_shipped_tracking_policy_and_reference_belong_together_and_track():
    from r101.learn import hub
    from r101.learn.ppo import load_policy
    path, ref_path = ROOT / "checkpoints" / "walker_track.pt", ROOT / "checkpoints" / "walker_reference.npz"
    if not path.is_file():
        pytest.skip("walker_track.pt not trained yet")
    assert path.stat().st_size < 5e6 and ref_path.stat().st_size < 1e6
    assert set(torch.load(path, map_location="cpu", weights_only=True)) == {"state_dict", "config", "metrics"}
    model, obs_norm, config, metrics = load_policy(path)
    arrays, ref_config, ref_metrics = hub.load_demos("walker_reference.npz")
    assert config["reference_fingerprint"] == ref_metrics["fingerprint"] and ref_config["source"] == "walker_nominal.pt"
    assert metrics["threshold_met"] and metrics["episodes"] == 100
    env = make_tracking_walker(config, arrays, 1, seed=123)
    assert env.obs_dim == config["obs_dim"] == 19 and env.gait_period == pytest.approx(1.2)
    obs = torch.as_tensor(env.reset())
    for _ in range(200):
        obs, r, term, trunc, info = env.step(model.act(obs_norm(obs), deterministic=True)[0].numpy())
        obs = torch.as_tensor(obs)
        assert not term.any(), "the tracking policy fell or lost the reference within 200 steps"
