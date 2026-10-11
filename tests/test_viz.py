import os
import pathlib
import subprocess
import sys

import numpy as np
import pytest

from r101 import viz

ROOT = pathlib.Path(__file__).resolve().parents[1]

XML = '<mujoco><worldbody><light pos="0 0 3"/><geom type="sphere" size="{s}" rgba="1 0 0 1"/></worldbody></mujoco>'


def _model(size=".2"):
    import mujoco
    m = mujoco.MjModel.from_xml_string(XML.format(s=size))
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    return m, d


def test_gl_backend_rules(monkeypatch):
    monkeypatch.delenv("MUJOCO_GL", raising=False)
    monkeypatch.setattr(viz.sys, "platform", "linux")
    assert viz.setup_mujoco_gl() == "egl"
    monkeypatch.setenv("MUJOCO_GL", "osmesa")
    assert viz.setup_mujoco_gl() == "osmesa"  # the user's value wins
    monkeypatch.delenv("MUJOCO_GL", raising=False)
    monkeypatch.setattr(viz.sys, "platform", "darwin")
    assert viz.setup_mujoco_gl() is None and "MUJOCO_GL" not in viz.os.environ


def test_encode_pads_odd_sizes_and_accepts_floats():
    frames = [np.random.rand(33, 47, 3) for _ in range(5)]  # odd size, float 0..1
    assert viz.encode_mp4(frames, fps=10)[4:8] == b"ftyp"


def test_empty_frames_raise():
    with pytest.raises(ValueError, match="no frames"):
        viz.encode_mp4([])


def test_show_video_embeds_mp4():
    html = viz.show_video([np.zeros((32, 32, 3), np.uint8)] * 3, fps=5).data
    assert "<video" in html and "data:video/mp4;base64," in html


def test_save_video_writes_file(tmp_path):
    p = tmp_path / "clip.mp4"
    viz.save_video([np.zeros((16, 16, 3), np.uint8)] * 3, p, fps=5)
    assert p.read_bytes()[4:8] == b"ftyp"


def test_render_returns_image():
    m, d = _model()
    img = viz.render(m, d, width=160, height=120)
    assert img.shape == (120, 160, 3) and img.dtype == np.uint8 and img.std() > 1


def test_render_two_models_each_right_size():
    m1, d1 = _model(".2")
    m2, d2 = _model(".4")
    a = viz.render(m1, d1, width=64, height=48)
    b = viz.render(m2, d2, width=96, height=80)
    assert a.shape == (48, 64, 3) and b.shape == (80, 96, 3)
    assert not np.array_equal(a[:48, :64], viz.render(m2, d2, width=64, height=48))


def test_render_cache_is_capped_and_checks_model_identity():
    models = [_model() for _ in range(viz._MAX_RENDERERS + 3)]
    for m, d in models:
        viz.render(m, d, width=32, height=24)
    assert len(viz._RENDERERS) <= viz._MAX_RENDERERS
    # a cached entry whose model is a different object must never be reused
    m, d = models[-1]
    key = next(k for k in viz._RENDERERS if k[0] == id(m))
    assert viz._RENDERERS[key][0] is m


def test_render_process_exits_silently():
    code = ("import mujoco\nfrom r101 import viz\n"
            "m = mujoco.MjModel.from_xml_string('<mujoco><worldbody><geom size=\".1\"/></worldbody></mujoco>')\n"
            "viz.render(m, mujoco.MjData(m), width=32, height=24)\n")
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                       cwd=str(__import__("pathlib").Path(__file__).resolve().parents[1]))
    assert r.returncode == 0 and r.stderr == ""


def test_any_r101_module_selects_the_gl_backend_before_mujoco_loads():
    # MuJoCo reads MUJOCO_GL once, when `mujoco` is first imported; r101.kinematics imports mujoco at module level.
    code = "import os, r101.kinematics; print(os.environ.get('MUJOCO_GL'))"
    env = {k: v for k, v in os.environ.items() if k != "MUJOCO_GL"}
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, cwd=str(ROOT))
    assert out.returncode == 0, out.stderr
    if sys.platform.startswith("linux"):
        assert out.stdout.strip() == "egl"
