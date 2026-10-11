"""The Franka Emika Panda arm in MuJoCo: loader, home pose and its kinematic chain."""
import pathlib

import mujoco
import numpy as np

from r101.kinematics import Chain

__all__ = ["ASSETS", "PANDA_HOME", "PANDA_JOINTS", "load_panda", "panda_chain"]

ASSETS = pathlib.Path(__file__).resolve().parents[1] / "assets"
PANDA_HOME = np.array([0, -0.785, 0, -2.356, 0, 1.571, 0.785])  # elbow bent, gripper pointing down
PANDA_JOINTS = [f"joint{i}" for i in range(1, 8)]


def load_panda():
    """(model, data) for the Panda scene, with a site 'tcp' between the fingertips and the arm at PANDA_HOME."""
    spec = mujoco.MjSpec.from_file(str(ASSETS / "franka_emika_panda" / "scene.xml"))
    spec.body("hand").add_site(name="tcp", pos=[0, 0, 0.1034])  # tool centre point, 10.34 cm beyond the hand
    model = spec.compile()
    data = mujoco.MjData(model)
    data.qpos[:7] = PANDA_HOME
    mujoco.mj_forward(model, data)
    return model, data


def panda_chain(model):
    """Kinematic chain of the Panda's 7 arm joints, ending at the 'tcp' site."""
    return Chain.from_mujoco(model, "tcp", PANDA_JOINTS)
