import subprocess, sys, types
import numpy as np
import pytest
from r101 import doctor

def fake_viz(monkeypatch, shape):
    mod = types.ModuleType("r101.viz")
    mod.render = lambda model, data, camera=None, width=480, height=360: np.random.randint(0, 256, shape, dtype=np.uint8)
    monkeypatch.setitem(sys.modules, "r101.viz", mod)

def raising_viz(monkeypatch, exc):
    mod = types.ModuleType("r101.viz")
    def render(model, data, camera=None, width=480, height=360):
        raise exc
    mod.render = render
    monkeypatch.setitem(sys.modules, "r101.viz", mod)

def test_render_check_passes_with_correct_image(monkeypatch):
    fake_viz(monkeypatch, (120, 160, 3))
    doctor.check_render()

def test_render_check_fails_on_wrong_shape_and_main_returns_1(monkeypatch, capsys):
    fake_viz(monkeypatch, (60, 80, 3))
    with pytest.raises(RuntimeError, match="shape"):
        doctor.check_render()
    assert doctor.main() == 1
    assert "FAILED check_render" in capsys.readouterr().out

@pytest.mark.parametrize("platform, hint", [("darwin", "macOS"), ("linux", "Linux")])
def test_render_check_fails_when_the_renderer_cannot_be_created(monkeypatch, capsys, platform, hint):
    # What mujoco.Renderer raises when no GL context can be made, for example EGL missing on a headless Linux box.
    raising_viz(monkeypatch, RuntimeError("Failed to initialize EGL"))
    monkeypatch.setattr(sys, "platform", platform)
    assert doctor.main() == 1
    out = capsys.readouterr().out
    assert "FAILED check_render" in out and "Failed to initialize EGL" in out and "OK" not in out.split()
    hint_lines = [line for line in out.splitlines() if line.lstrip().startswith("hint")]
    assert len(hint_lines) == 1 and hint in hint_lines[0], out

def test_render_check_fails_without_viz(monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "r101.viz", None)        # makes `import r101.viz` raise ImportError
    with pytest.raises(Exception, match="r101.viz"):
        doctor.check_render()
    assert doctor.main() == 1
    out = capsys.readouterr().out
    assert "FAILED check_render" in out and "r101.viz" in out and "skipped" not in out

_BROKEN_RENDER = """
import runpy, r101.viz
def render(*args, **kwargs):
    raise RuntimeError("no GL context")
r101.viz.render = render
runpy.run_module("r101.doctor", run_name="__main__")
"""

def test_doctor_module_exits_nonzero_when_rendering_fails():
    # As `python -m r101.doctor` runs, with r101.viz.render broken first (portable: no real GL backend is touched).
    import os, pathlib
    root = pathlib.Path(doctor.__file__).resolve().parents[1]
    env = {**os.environ, "R101_DEVICE": "cpu"}
    r = subprocess.run([sys.executable, "-c", _BROKEN_RENDER], cwd=root, env=env, capture_output=True, text=True)
    assert r.returncode == 1, r.stdout + r.stderr
    assert "FAILED check_render" in r.stdout and "no GL context" in r.stdout and "hint" in r.stdout, r.stdout
