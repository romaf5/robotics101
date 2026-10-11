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


def test_render_depth_measures_distance_to_a_plane_and_marks_empty_pixels():
    import mujoco
    xml = '''<mujoco><worldbody><light pos="0 0 3"/>
      <geom type="box" size="0.2 0.2 0.01" pos="0 0 0"/>
      <camera name="top" pos="0 0 1.5" xyaxes="1 0 0 0 1 0" fovy="45"/></worldbody></mujoco>'''
    m = mujoco.MjModel.from_xml_string(xml); d = mujoco.MjData(m); mujoco.mj_forward(m, d)
    depth = viz.render_depth(m, d, camera="top", width=160, height=120)
    assert depth.shape == (120, 160) and depth.dtype == np.float32
    assert depth[60, 80] == pytest.approx(1.5 - 0.01, abs=2e-3)            # the box's top face under the camera
    assert np.isinf(depth[0, 0])                                           # nothing in the corner


def test_render_and_render_depth_are_separate_cache_entries():
    # In-process, on the suite's backend (EGL on Linux). EGL masks the eviction bug that _close guards against,
    # so this test checks the cache's colour/depth separation; the GLFW subprocess test below guards _close.
    import mujoco
    xml = '''<mujoco><worldbody><light pos="0 0 3"/>
      <geom type="box" size="0.2 0.2 0.01" rgba="1 0 0 1"/>
      <camera name="top" pos="0 0 1.5" xyaxes="1 0 0 0 1 0" fovy="45"/></worldbody></mujoco>'''
    m = mujoco.MjModel.from_xml_string(xml); d = mujoco.MjData(m); mujoco.mj_forward(m, d)
    depth = viz.render_depth(m, d, camera="top", width=160, height=120)
    assert depth[60, 80] == pytest.approx(1.49, abs=2e-3) and np.isinf(depth[0, 0])
    rgb = viz.render(m, d, camera="top", width=160, height=120)            # a separate entry: still colour, not depth
    assert rgb.shape == (120, 160, 3) and rgb.dtype == np.uint8 and rgb[60, 80, 0] > 100
    assert np.array_equal(viz.render_depth(m, d, camera="top", width=160, height=120), depth)


def test_close_always_closes_the_renderer_even_if_freeing_fails():
    class Broken:
        def make_current(self):
            raise RuntimeError("no context")

    class FakeRenderer:
        _gl_context, _mjr_context, closed = Broken(), object(), False

        def close(self):
            self.closed = True

    r = FakeRenderer()
    viz._close(r)
    assert r.closed


# Runs in a subprocess on GLFW, the backend where Renderer.close()'s order corrupts the live renderer (GLFW leaves
# another renderer's context current while the evicted one's MjrContext is freed). Exit code 77 means "no GLFW".
EVICTION_SCRIPT = '''
import sys
import warnings
import mujoco
assert mujoco.GLContext.__module__ == "mujoco.glfw", mujoco.GLContext.__module__
try:
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # GLFW reports a missing display only as a warning
        mujoco.Renderer(mujoco.MjModel.from_xml_string("<mujoco/>"), 16, 16).close()
except Exception as e:
    print(f"GLFW cannot create a context: {e}")
    sys.exit(77)
import numpy as np
from r101 import viz
from r101.robots import load_panda
pm, pd = load_panda()  # renderers holding many GL objects (meshes, textures), colour and depth
viz.render(pm, pd, width=320, height=240)
viz.render_depth(pm, pd, width=320, height=240)
SPHERE = '<mujoco><worldbody><light pos="0 0 3"/><geom type="sphere" size=".2"/></worldbody></mujoco>'
keep = []
for _ in range(viz._MAX_RENDERERS + 3):  # each new renderer evicts an old one once the cache is full, Panda's first
    m = mujoco.MjModel.from_xml_string(SPHERE); d = mujoco.MjData(m); mujoco.mj_forward(m, d)
    keep.append((m, d))
    viz.render(m, d, width=32, height=24)
m = mujoco.MjModel.from_xml_string("""<mujoco><worldbody><light pos="0 0 3"/>
  <geom type="box" size="0.2 0.2 0.01"/>
  <camera name="top" pos="0 0 1.5" xyaxes="1 0 0 0 1 0" fovy="45"/></worldbody></mujoco>""")
d = mujoco.MjData(m); mujoco.mj_forward(m, d)
depth = viz.render_depth(m, d, camera="top", width=160, height=120)
print("centre", depth[60, 80], "corner", depth[0, 0])
assert abs(depth[60, 80] - 1.49) < 2e-3 and np.isinf(depth[0, 0]), "depth corrupted after cache evictions"
'''


def test_render_depth_survives_cache_evictions_on_glfw():
    import os
    if not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
        pytest.skip("GLFW needs a display (neither DISPLAY nor WAYLAND_DISPLAY is set)")
    r = subprocess.run([sys.executable, "-c", EVICTION_SCRIPT], capture_output=True, text=True,
                       env={**os.environ, "MUJOCO_GL": "glfw"},
                       cwd=str(__import__("pathlib").Path(__file__).resolve().parents[1]))
    if r.returncode == 77:
        pytest.skip(r.stdout.strip())
    assert r.returncode == 0, r.stdout + r.stderr


def test_lesson_plays_the_part_video_with_its_caption_track(tmp_path, monkeypatch):
    from IPython.display import HTML
    monkeypatch.chdir(tmp_path)
    (tmp_path / "videos").mkdir()
    (tmp_path / "videos" / "part03.mp4").write_bytes(b"")
    h = viz.lesson(3)
    assert isinstance(h, HTML)
    assert '<video controls preload="metadata"' in h.data and 'width="100%"' in h.data
    assert 'src="videos/part03.mp4"' in h.data
    assert '<track kind="subtitles" srclang="en" label="English" src="videos/part03.vtt">' in h.data
    assert h.data.index("<track") < h.data.index("</video>")
    assert ("Narrated lesson for Part 3. Captions: the CC button (run this cell first), or videos/part03.srt."
            in h.data)
    assert 'width="640"' in viz.lesson(3, width="640").data


def test_lesson_says_how_to_render_a_missing_video(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    h = viz.lesson(3)
    assert "<video" not in h.data
    assert ("videos/part03.mp4 is not here yet; render it with: python tools/manim_scenes/render.py --final 3"
            in h.data)
