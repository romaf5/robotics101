"""Robots in MuJoCo: the Franka Emika Panda (loader, home pose, kinematic chain), a two-link arm and a cart-pole."""
import pathlib

import mujoco
import numpy as np

from r101.dynamics import Arm2Params, CartPoleParams
from r101.kinematics import Chain

__all__ = ["ASSETS", "PANDA_HOME", "PANDA_JOINTS", "PANDA_TORQUE_LIMITS", "panda_spec", "load_panda", "panda_chain",
           "load_arm2", "load_cartpole"]

ASSETS = pathlib.Path(__file__).resolve().parents[1] / "assets"
PANDA_HOME = np.array([0, -0.785, 0, -2.356, 0, 1.571, 0.785])  # elbow bent, gripper pointing down
PANDA_JOINTS = [f"joint{i}" for i in range(1, 8)]
PANDA_TORQUE_LIMITS = np.array([87.0, 87.0, 87.0, 87.0, 12.0, 12.0, 12.0])  # N·m, the Panda's rated joint torques


def panda_spec(torque_control=False):
    """MjSpec of the Panda scene with a site 'tcp' between the fingertips, not yet compiled.

    The Menagerie model drives each arm joint with a position servo (actuators 0-6) and the gripper with an eighth
    actuator. With torque_control=True the seven arm actuators become plain motors: gain 1, no bias, control range
    ± PANDA_TORQUE_LIMITS, so data.ctrl[:7] is the joint torque in N·m. The gripper actuator is left unchanged.
    """
    spec = mujoco.MjSpec.from_file(str(ASSETS / "franka_emika_panda" / "scene.xml"))
    spec.body("hand").add_site(name="tcp", pos=[0, 0, 0.1034])  # tool centre point, 10.34 cm beyond the hand
    if torque_control:
        for actuator, limit in zip(spec.actuators[:7], PANDA_TORQUE_LIMITS):
            actuator.set_to_motor()  # gain 1 and bias type none: the force is ctrl itself
            actuator.biasprm[:] = 0  # unused without a bias type; cleared so the model reads plainly
            actuator.ctrlrange = [-limit, limit]
            actuator.forcerange = [-limit, limit]
    return spec


def load_panda(torque_control=False):
    """(model, data) for the Panda scene, with a site 'tcp' between the fingertips and the arm at PANDA_HOME.

    torque_control=True turns the seven arm actuators into torque motors (see panda_spec).
    """
    model = panda_spec(torque_control).compile()
    data = mujoco.MjData(model)
    data.qpos[:7] = PANDA_HOME
    mujoco.mj_forward(model, data)
    return model, data


def panda_chain(model):
    """Kinematic chain of the Panda's 7 arm joints, ending at the 'tcp' site."""
    return Chain.from_mujoco(model, "tcp", PANDA_JOINTS)


# The two models below are built from the same parameters as the hand-derived equations in r101.dynamics, so that
# MuJoCo can check them. Explicit <inertial> elements set mass, centre of mass and inertia exactly; the geoms are
# zero-mass pictures that never collide; joints have no damping, armature or friction loss.
_ARM2_XML = """
<mujoco model="arm2">
  <compiler angle="radian" inertiafromgeom="false"/>
  <option integrator="RK4" timestep="0.001" gravity="0 0 {neg_g}"/>
  <default>
    <joint type="hinge" axis="0 -1 0" damping="0" armature="0" frictionloss="0"/>
    <geom contype="0" conaffinity="0" mass="0"/>
  </default>
  <worldbody>
    <light pos="0 -3 3" dir="0 1 -1"/>
    <geom name="base" type="sphere" size="0.06" rgba="0.3 0.3 0.3 1"/>
    <body name="link1">
      <joint name="q1"/>
      <inertial pos="{lc1} 0 0" mass="{m1}" diaginertia="{I1} {I1} {I1}"/>
      <geom type="capsule" fromto="0 0 0 {l1} 0 0" size="0.04" rgba="0.2 0.45 0.8 1"/>
      <body name="link2" pos="{l1} 0 0">
        <joint name="q2"/>
        <inertial pos="{lc2} 0 0" mass="{m2}" diaginertia="{I2} {I2} {I2}"/>
        <geom type="capsule" fromto="0 0 0 {l2} 0 0" size="0.03" rgba="0.9 0.55 0.15 1"/>
        <site name="tip" pos="{l2} 0 0" size="0.02"/>
      </body>
    </body>
  </worldbody>
  <actuator>
    <motor name="tau1" joint="q1"/>
    <motor name="tau2" joint="q2"/>
  </actuator>
</mujoco>
"""

_CARTPOLE_XML = """
<mujoco model="cartpole">
  <compiler angle="radian" inertiafromgeom="false"/>
  <option integrator="RK4" timestep="0.001" gravity="0 0 {neg_g}"/>
  <default>
    <joint damping="0" armature="0" frictionloss="0"/>
    <geom contype="0" conaffinity="0" mass="0"/>
  </default>
  <worldbody>
    <light pos="0 -3 3" dir="0 1 -1"/>
    <geom name="floor" type="plane" pos="0 0 {floor_z}" size="4 2 0.1" rgba="0.85 0.85 0.85 1"/>
    <geom name="rail" type="capsule" fromto="-4 0 0 4 0 0" size="0.015" rgba="0.4 0.4 0.4 1"/>
    <body name="cart">
      <joint name="slide" type="slide" axis="1 0 0"/>
      <inertial pos="0 0 0" mass="{mc}" diaginertia="0.001 0.001 0.001"/>
      <geom type="box" size="0.2 0.1 0.08" rgba="0.2 0.45 0.8 1"/>
      <body name="pole">
        <joint name="hinge" type="hinge" axis="0 -1 0"/>
        <inertial pos="0 0 {l}" mass="{mp}" diaginertia="1e-12 1e-12 1e-12"/>
        <geom type="capsule" fromto="0 -0.13 0 0 -0.13 {l}" size="0.015" rgba="0.3 0.3 0.3 1"/>
        <geom type="sphere" pos="0 -0.13 {l}" size="0.05" rgba="0.9 0.55 0.15 1"/>
      </body>
    </body>
  </worldbody>
  <actuator>
    <motor name="force" joint="slide"/>
  </actuator>
</mujoco>
"""


def load_arm2(p=Arm2Params()):
    """(model, data) for the planar two-link arm with parameters p, in the world x-z plane, with a motor per joint.

    The plane's (x, y) of r101.kinematics.fk_planar is the world (x, z); gravity is along -z. The hinge axes point
    along -y, so a positive joint angle turns counter-clockwise seen with x to the right and z up, and
    data.qpos is q. data.ctrl is the joint torque in N·m. A site 'tip' marks the end of link 2.
    """
    xml = _ARM2_XML.format(neg_g=-p.g, m1=p.m1, m2=p.m2, l1=p.l1, l2=p.l2, lc1=p.lc1, lc2=p.lc2, I1=p.I1, I2=p.I2)
    model = mujoco.MjModel.from_xml_string(xml)
    return model, mujoco.MjData(model)


def load_cartpole(p=CartPoleParams()):
    """(model, data) for the cart-pole with parameters p: data.qpos is [p, theta], data.ctrl[0] the force on the cart.

    The cart slides along world x; the pole's hinge sits at the cart's centre with its axis along -y, so theta = 0
    is upright and positive theta turns counter-clockwise seen with x to the right and z up, as in r101.dynamics.
    MuJoCo rejects a moving body with zero inertia, so the point mass carries 1e-12 kg·m², negligible next to its
    mp l² (about 1e-10 m/s² of acceleration for mp = 0.3 kg, l = 0.7 m). The rail is unlimited and the cart's own
    inertia never matters (it cannot turn).
    """
    xml = _CARTPOLE_XML.format(neg_g=-p.g, mc=p.mc, mp=p.mp, l=p.l, floor_z=-(p.l + 0.3))
    model = mujoco.MjModel.from_xml_string(xml)
    return model, mujoco.MjData(model)
