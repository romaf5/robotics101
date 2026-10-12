import mujoco, numpy as np, pytest
from r101.geometry import exp_so3, make_T, rotx
from r101.kinematics import *
from r101.robots import PANDA_HOME, PANDA_JOINTS, load_panda, panda_chain
rng = np.random.default_rng(0)

def test_fk_planar_known_poses():
    assert np.allclose(fk_planar([0, 0], [1, 1])[-1], [2, 0])
    assert np.allclose(fk_planar([np.pi / 2, -np.pi / 2], [1, 1]), [[0, 0], [0, 1], [1, 1]])

def test_planar_jacobian_matches_finite_differences():
    for n in (2, 3, 5):
        q, L = rng.uniform(-2, 2, n), rng.uniform(0.5, 1.5, n)
        assert np.allclose(jacobian_planar(q, L), numeric_jacobian(lambda x: fk_planar(x, L)[-1], q), atol=1e-6)

def test_planar_ik_both_elbows_and_unreachable():
    L, target = [1.0, 0.8], np.array([0.9, 0.7])
    qa, qb = ik_planar_2link(target, L, elbow=1), ik_planar_2link(target, L, elbow=-1)
    assert np.allclose(fk_planar(qa, L)[-1], target) and np.allclose(fk_planar(qb, L)[-1], target) and not np.allclose(qa, qb)
    assert ik_planar_2link([5, 0], L) is None

@pytest.fixture(scope="module")
def panda():
    model, data = load_panda(); return model, data, panda_chain(model)

def test_panda_fk_matches_mujoco(panda):
    model, data, chain = panda
    for _ in range(20):
        q = rng.uniform(chain.lower, chain.upper)
        data.qpos[:7] = q; mujoco.mj_forward(model, data)
        site = model.site("tcp").id
        _, T = fk(chain, q)
        assert np.allclose(T[:3, 3], data.site_xpos[site], atol=1e-6)
        assert np.allclose(T[:3, :3], data.site_xmat[site].reshape(3, 3), atol=1e-6)

def test_panda_jacobian_matches_mujoco_and_finite_differences(panda):
    model, data, chain = panda
    q = rng.uniform(chain.lower, chain.upper)
    data.qpos[:7] = q; mujoco.mj_forward(model, data)
    jp, jr = np.zeros((3, model.nv)), np.zeros((3, model.nv))
    mujoco.mj_jacSite(model, data, jp, jr, model.site("tcp").id)
    J = jacobian(chain, q)
    assert np.allclose(J[:3], jp[:, :7], atol=1e-6) and np.allclose(J[3:], jr[:, :7], atol=1e-6)
    assert np.allclose(J[:3], numeric_jacobian(lambda x: fk(chain, x)[1][:3, 3], q), atol=1e-5)

# Plain damped least squares is a local method: from a far start it can stall against the Panda's joint limits.
# Measured over 600 random targets: 83% converge from PANDA_HOME, 98% from the goal plus 0.3 rad noise.
# The IK tests use their own seeded generators so their targets do not depend on which other tests ran first.

def random_q_within_limits(chain, rng_ik):
    """Joint angles drawn from the middle 80% of each joint's range."""
    mid, half = (chain.upper + chain.lower) / 2, (chain.upper - chain.lower) / 2
    return mid + 0.8 * rng_ik.uniform(-half, half)

def test_ik_dls_reaches_reachable_poses_within_limits(panda):
    _, _, chain = panda
    rng_ik = np.random.default_rng(0)
    for _ in range(10):
        q_goal = random_q_within_limits(chain, rng_ik)
        _, T_goal = fk(chain, q_goal)
        q0 = np.clip(q_goal + rng_ik.normal(0, 0.3, 7), chain.lower, chain.upper)
        q, info = ik_dls(chain, T_goal, q0)
        assert info["converged"] and info["error"] < 1e-4, info["error"]
        assert np.all(q >= chain.lower - 1e-9) and np.all(q <= chain.upper + 1e-9)

def test_ik_dls_from_home_converges_for_most_reachable_poses(panda):
    _, _, chain = panda
    rng_ik = np.random.default_rng(7)
    targets = [fk(chain, random_q_within_limits(chain, rng_ik))[1] for _ in range(30)]
    converged = [ik_dls(chain, T_goal, PANDA_HOME)[1]["converged"] for T_goal in targets]
    assert np.mean(converged) >= 0.7, np.mean(converged)  # measured on this seed: 25/30 = 83%

def test_ik_dls_stays_finite_for_an_unreachable_pose(panda):
    _, _, chain = panda
    q, info = ik_dls(chain, make_T(rotx(np.pi), [3.0, 0, 0.5]), PANDA_HOME)
    assert not info["converged"] and np.all(np.isfinite(q))

def test_manipulability_vanishes_when_the_planar_arm_is_straight():
    assert manipulability(jacobian_planar([0.3, 0.0], [1, 1])) < 1e-9 < manipulability(jacobian_planar([0.3, 1.2], [1, 1]))

def test_chain_from_mujoco_rejects_a_non_hinge_joint(panda):
    model, _, _ = panda
    with pytest.raises(ValueError, match="finger_joint1"):
        Chain.from_mujoco(model, "tcp", PANDA_JOINTS[:6] + ["finger_joint1"])

def test_chain_treats_an_unlisted_joint_as_fixed_at_zero(panda):
    model, data, _ = panda
    names = [n for n in PANDA_JOINTS if n != "joint4"]
    chain = Chain.from_mujoco(model, "tcp", names)
    q = rng.uniform(chain.lower, chain.upper)
    data.qpos[:7] = np.insert(q, 3, 0.0); mujoco.mj_forward(model, data)
    _, T = fk(chain, q)
    assert np.allclose(T[:3, 3], data.site_xpos[model.site("tcp").id], atol=1e-6)

def test_chain_rejects_joints_out_of_order(panda):
    model, _, _ = panda
    with pytest.raises(ValueError, match="base to tip"):
        Chain.from_mujoco(model, "tcp", ["joint2", "joint1"])

TWO_LINK_XML = """
<mujoco>
  <compiler angle="radian"/>
  <worldbody>
    <body name="link1">
      <joint name="j1" type="hinge" axis="0 0 1" ref="{ref}"/>
      <geom size="0.05"/>
      <body name="link2" pos="1 0 0">
        <joint name="j2" type="hinge" axis="0 0 1"/>
        <geom size="0.05"/>
        <site name="tip" pos="1 0 0"/>
      </body>
    </body>
  </worldbody>
</mujoco>
"""

def test_chain_rejects_a_hinge_with_a_reference_angle():
    model = mujoco.MjModel.from_xml_string(TWO_LINK_XML.format(ref=0.5))
    with pytest.raises(ValueError, match="'j1' has a non-zero reference angle"):
        Chain.from_mujoco(model, "tip", ["j1", "j2"])

def test_chain_matches_mujoco_on_the_same_model_without_a_reference_angle():
    model = mujoco.MjModel.from_xml_string(TWO_LINK_XML.format(ref=0))
    data = mujoco.MjData(model)
    chain = Chain.from_mujoco(model, "tip", ["j1", "j2"])
    data.qpos[:] = [0.7, -0.4]; mujoco.mj_forward(model, data)
    assert np.allclose(fk(chain, [0.7, -0.4])[1][:3, 3], data.site_xpos[model.site("tip").id])

def test_pasted_sources_run_in_a_namespace_with_only_np_mujoco_and_dataclass(panda):
    # The notebooks paste these functions' source into cells: they must not need any other module-level name.
    import inspect
    from dataclasses import dataclass, field
    import r101.geometry as geometry, r101.kinematics as kinematics
    namespace = {"np": np, "mujoco": mujoco, "dataclass": dataclass, "field": field}
    objects = [getattr(geometry, n) for n in geometry.__all__] + [kinematics._body_offset]
    objects += [getattr(kinematics, n) for n in kinematics.__all__]
    for obj in objects:
        exec(inspect.getsource(obj), namespace)
    model, _, chain = panda
    pasted_chain = namespace["Chain"].from_mujoco(model, "tcp", PANDA_JOINTS)
    q = PANDA_HOME + 0.1
    T_goal = fk(chain, q + 0.2)[1]
    assert np.allclose(namespace["fk"](pasted_chain, q)[1], fk(chain, q)[1])
    assert np.allclose(namespace["jacobian"](pasted_chain, q), jacobian(chain, q))
    assert np.allclose(namespace["ik_dls"](pasted_chain, T_goal, q)[0], ik_dls(chain, T_goal, q)[0])

def test_fk_and_jacobian_do_not_modify_q(panda):
    _, _, chain = panda
    q = PANDA_HOME.copy()
    fk(chain, q); jacobian(chain, q)
    assert np.array_equal(q, PANDA_HOME)

@pytest.mark.parametrize("n", [6, 8])
def test_fk_and_jacobian_refuse_a_q_of_the_wrong_length(panda, n):
    _, _, chain = panda
    for f in (fk, jacobian):
        with pytest.raises(ValueError, match=rf"{n} joint angles.*7 joints"):
            f(chain, np.zeros(n))

def test_robots_does_not_load_the_dynamics_of_notebook_2():
    import subprocess, sys
    code = ("import sys, r101.robots as r; r.load_panda(); print('r101.dynamics' in sys.modules); "
            "r.load_arm2(); print('r101.dynamics' in sys.modules)")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert out.stdout.split() == ["False", "True"], out.stdout + out.stderr

def test_pose_error_is_zero_for_equal_poses_and_the_rotation_vector_for_a_pure_rotation():
    T = make_T(rotx(0.4), [0.1, 0.2, 0.3])
    assert np.allclose(pose_error(T, T), 0)
    w = np.array([0.2, -0.5, 0.3])
    T_target = make_T(exp_so3(w) @ T[:3, :3], T[:3, 3])
    assert np.allclose(pose_error(T, T_target), np.r_[0, 0, 0, w])
