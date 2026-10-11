Unitree G1 (29 degrees of freedom, revision 1.0) model, vendored unmodified from MuJoCo Menagerie.

- Upstream: https://github.com/google-deepmind/mujoco_menagerie/tree/main/unitree_g1
- Menagerie commit: 0059d4335f8156206f63a35662313385f7ad6d74
- Files copied: g1.xml, scene.xml, LICENSE, and the 35 meshes in assets/ that g1.xml references (the hand meshes,
  used only by g1_with_hands.xml, and the MJX variants were left out).
- License: BSD-3-Clause, Unitree Robotics; see LICENSE in this directory.
- r101.robots.load_g1 changes the model in memory only (through MjSpec): torque motors in place of the position
  servos, and a tracking camera. The files here are as upstream.
