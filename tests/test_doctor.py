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

def test_render_check_passes_with_correct_image(monkeypatch, capsys):
    fake_viz(monkeypatch, (120, 160, 3))
    doctor.check_render()
    assert capsys.readouterr().out.strip() == "render: one frame OK"

def test_render_check_says_when_the_mac_renders_in_software(monkeypatch, capsys):
    fake_viz(monkeypatch, (120, 160, 3))
    sys.modules["r101.viz"].software_gl = lambda: True
    doctor.check_render()
    assert "software OpenGL" in capsys.readouterr().out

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
    assert "requirements.txt" not in hint_lines[0], "a renderer that fails is not an installation problem"

@pytest.mark.parametrize("platform", ["darwin", "linux"])
def test_render_check_fails_without_viz_with_a_hint_about_the_installation(monkeypatch, capsys, platform):
    monkeypatch.setitem(sys.modules, "r101.viz", None)        # makes `import r101.viz` raise ImportError
    monkeypatch.setattr(sys, "platform", platform)
    with pytest.raises(Exception, match="r101.viz"):
        doctor.check_render()
    assert doctor.main() == 1
    out = capsys.readouterr().out
    assert "FAILED check_render" in out and "r101.viz" in out and "skipped" not in out
    assert "ModuleNotFoundError: import of r101.viz halted" in out, "print the exception"
    hint_lines = [line for line in out.splitlines() if line.lstrip().startswith("hint")]
    assert len(hint_lines) == 1, out
    h = hint_lines[0]
    assert "environment" in h and "pip install -r requirements.txt" in h and "r101.doctor again" in h, out
    assert h.index("activate") < h.index("pip install") < h.index("r101.doctor again"), "the steps in their order"
    assert "repository folder" in h, out
    assert not any(gl in hint_lines[0] for gl in ("OpenGL", "EGL", "MUJOCO_GL")), "an import failure is not a GL problem"

def test_a_package_that_cannot_be_imported_gets_the_installation_hint(monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "mujoco", None)          # the first check imports mujoco
    assert doctor.main() == 1
    out = capsys.readouterr().out
    assert "FAILED check_versions" in out and "mujoco" in out, out
    hint_lines = [line for line in out.splitlines() if line.lstrip().startswith("hint")]
    assert len(hint_lines) == 1 and "pip install -r requirements.txt" in hint_lines[0], out

_RECORD_TORCH_IMPORT = """
import os, sys
seen = []
class Spy:                          # sees every import; records the variable when torch is first looked up
    def find_spec(self, name, path=None, target=None):
        if name == "torch" and not seen:
            seen.append(os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK"))
        return None
sys.meta_path.insert(0, Spy())
from r101 import doctor
doctor.check_versions()
print("at the first import of torch:", seen)
"""

def test_doctor_sets_the_mps_fallback_before_it_imports_torch():
    # PyTorch reads PYTORCH_ENABLE_MPS_FALLBACK when it loads: the doctor must set it before its first `import torch`.
    import os, pathlib
    root = pathlib.Path(doctor.__file__).resolve().parents[1]
    env = {k: v for k, v in os.environ.items() if k != "PYTORCH_ENABLE_MPS_FALLBACK"}
    env["R101_DEVICE"] = "cpu"
    r = subprocess.run([sys.executable, "-c", _RECORD_TORCH_IMPORT], cwd=root, env=env, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "at the first import of torch: ['1']" in r.stdout, r.stdout

_BROKEN_RENDER = """
import runpy, r101.viz
def render(*args, **kwargs):
    raise RuntimeError("no GL context")
r101.viz.render = render
runpy.run_module("r101.doctor", run_name="__main__")
"""

def test_video_check_encodes_through_the_notebooks_encoder(monkeypatch, capsys):
    # The notebooks' clips go through r101.viz.encode_mp4 (libx264, yuv420p, +faststart): the doctor checks that path.
    import r101.viz
    calls = []
    real = r101.viz.encode_mp4
    monkeypatch.setattr(r101.viz, "encode_mp4", lambda frames, fps=30: calls.append(len(frames)) or real(frames, fps))
    doctor.check_imageio()
    assert calls == [10] and "10 frames" in capsys.readouterr().out
    monkeypatch.setattr(r101.viz, "encode_mp4", lambda frames, fps=30: b"not a video")
    with pytest.raises(RuntimeError, match="mp4"):
        doctor.check_imageio()


def test_doctor_module_exits_nonzero_when_rendering_fails():
    # As `python -m r101.doctor` runs, with r101.viz.render broken first (portable: no real GL backend is touched).
    import os, pathlib
    root = pathlib.Path(doctor.__file__).resolve().parents[1]
    env = {**os.environ, "R101_DEVICE": "cpu"}
    r = subprocess.run([sys.executable, "-c", _BROKEN_RENDER], cwd=root, env=env, capture_output=True, text=True)
    assert r.returncode == 1, r.stdout + r.stderr
    assert "FAILED check_render" in r.stdout and "no GL context" in r.stdout and "hint" in r.stdout, r.stdout
