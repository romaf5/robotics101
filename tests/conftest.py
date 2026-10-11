import pathlib, sys
ROOT = pathlib.Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "tools" / "notebook_builder", ROOT / "tools" / "manim_scenes"):
    sys.path.insert(0, str(p))
import r101.viz  # noqa: F401 — selects the MuJoCo GL backend before any test module imports mujoco
