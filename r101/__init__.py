"""Shared helpers for the robotics101 notebooks."""
# MuJoCo picks its GL backend (EGL, OSMesa, CGL) once, when `mujoco` is first imported, from the MUJOCO_GL
# environment variable.  r101.viz sets that variable on headless Linux, so it is imported here, before any other
# r101 module can import mujoco.  (r101.viz itself imports neither mujoco nor torch at module level.)
from r101 import viz  # noqa: F401
