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
    # setenv first: it records how the variable stood, so that the value setup_mujoco_gl() writes below is undone
    # afterwards (delenv on an unset variable records nothing, and "egl" would then leak into later tests, which is
    # an invalid value on macOS)
    monkeypatch.setenv("MUJOCO_GL", "recorded")
    monkeypatch.delenv("MUJOCO_GL")
    monkeypatch.setattr(viz.sys, "platform", "linux")
    assert viz.setup_mujoco_gl() == "egl"
    monkeypatch.setenv("MUJOCO_GL", "osmesa")
    assert viz.setup_mujoco_gl() == "osmesa"  # the user's value wins
    monkeypatch.delenv("MUJOCO_GL", raising=False)
    monkeypatch.setattr(viz.sys, "platform", "darwin")
    assert viz.setup_mujoco_gl() is None and "MUJOCO_GL" not in viz.os.environ


def _decode(mp4, tmp_path):
    """The frames of an mp4, through imageio's ffmpeg (no PyAV needed), as an (n, H, W, 3) uint8 array."""
    import imageio
    path = tmp_path / "decoded.mp4"
    path.write_bytes(mp4)
    with imageio.get_reader(str(path), format="FFMPEG") as reader:
        return np.array([f for f in reader])


# Pictures of three flat regions of known value, so that H.264's loss stays far below the differences tested.
_LEVELS = (0.2, 0.5, 0.8)


def _blocks(h, w, levels=_LEVELS):
    img = np.zeros((h, w))
    for k, v in enumerate(levels):
        img[:, k * w // 3:(k + 1) * w // 3] = v
    return img


def _centres(frame):
    w = frame.shape[1]
    return [frame[frame.shape[0] // 2, (2 * k + 1) * w // 6].astype(float) for k in range(3)]


def test_encode_pads_odd_sizes_and_accepts_floats(tmp_path):
    # Floats are 0..1 and clipped there. (imageio would instead stretch a float frame's own minimum and maximum
    # to 0..255, which here would turn 0.25 into black and 0.5 into dark grey.)
    frames = [np.repeat(_blocks(33, 47, (0.25, 0.5, 2.0))[..., None], 3, axis=2)] * 5   # odd size, floats
    mp4 = viz.encode_mp4(frames, fps=10)
    assert mp4[4:8] == b"ftyp"
    decoded = _decode(mp4, tmp_path)
    assert decoded.shape == (5, 34, 48, 3)                              # padded to even sizes
    for got, want in zip(_centres(decoded[-1]), (64, 128, 255)):
        assert np.allclose(got, want, atol=10), (got, want)


def test_encode_accepts_grayscale_and_integer_frames(tmp_path):
    gray = (255 * _blocks(32, 48)).astype(np.uint8)                     # (H, W): a grayscale frame
    wide_ints = (255 * _blocks(32, 48)).astype(np.int64)[..., None].repeat(3, axis=2)   # 0..255 in int64
    for frames in ([gray] * 3, [wide_ints] * 3):
        decoded = _decode(viz.encode_mp4(frames, fps=10), tmp_path)
        assert decoded.shape == (3, 32, 48, 3)
        for got, level in zip(_centres(decoded[-1]), _LEVELS):
            assert np.allclose(got, 255 * level, atol=10), (frames[0].dtype, got, level)


def test_encode_leaves_the_imageio_ffmpeg_logger_as_it_found_it():
    import logging
    logger = logging.getLogger("imageio_ffmpeg")
    before = logger.level
    try:
        logger.setLevel(logging.DEBUG)
        viz.encode_mp4([np.zeros((16, 16, 3), np.uint8)] * 2, fps=5)
        assert logger.level == logging.DEBUG
    finally:
        logger.setLevel(before)


def test_lesson_escapes_the_width(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "videos").mkdir()
    (tmp_path / "videos" / "part03.mp4").write_bytes(b"")
    html = viz.lesson(3, width='50%" onplay="alert(1)').data
    assert 'onplay="' not in html and 'width="50%&quot; onplay=&quot;alert(1)"' in html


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


# A robot of two links, an orange bar and a blue limb hinged to its end, between a perspective and an orthographic
# camera that look along +y at the same spot.
GHOST_XML = '''<mujoco><worldbody><light pos="0 -1 2" dir="0 0.5 -1" castshadow="false"/>
  <camera name="side" pos="0 -2 0" xyaxes="1 0 0 0 0 1" fovy="45"/>
  <camera name="flat" pos="0 -2 0" xyaxes="1 0 0 0 0 1" projection="orthographic" fovy="1.2"/>
  <body><freejoint/><geom type="capsule" fromto="-.3 0 0 .3 0 0" size=".08" rgba=".9 .5 .15 1"/>
    <body pos=".3 0 0"><joint type="hinge" axis="0 1 0"/>
      <geom type="capsule" fromto="0 0 0 0 0 -.4" size=".06" rgba=".2 .45 .8 1"/></body></body>
</worldbody></mujoco>'''


def _ghost_scene(tilt=0.0, bend=0.0):
    """The robot's model, its state, and a second state to draw as the ghost: the robot's pose with the bar tilted
    by `tilt` and the limb bent by `bend` more (rad, about y)."""
    import mujoco
    m = mujoco.MjModel.from_xml_string(GHOST_XML)
    d, ghost = mujoco.MjData(m), mujoco.MjData(m)
    ghost.qpos[3:7] = np.cos(tilt / 2), 0.0, np.sin(tilt / 2), 0.0
    ghost.qpos[7] = bend
    for state in (d, ghost):
        mujoco.mj_forward(m, state)
    return m, d, ghost


def _silhouette(m, state, camera):
    """(H, W) bool: where the robot in `state` is, from the picture with it against the picture with it moved far
    out of view (the cameras are fixed in the world)."""
    import mujoco
    away = mujoco.MjData(m)
    away.qpos[:] = state.qpos
    away.qpos[2] += 100.0
    mujoco.mj_forward(m, away)
    here, empty = (viz.render(m, s, camera, 160, 120).astype(int) for s in (state, away))
    return np.abs(here - empty).sum(-1) > 30


def _grow(mask, n=2):
    """mask grown by n pixels (n < 0: shrunk), 4-connected."""
    for _ in range(abs(n)):
        p = np.pad(mask, 1, constant_values=n < 0)
        stacked = (p[1:-1, 1:-1], p[:-2, 1:-1], p[2:, 1:-1], p[1:-1, :-2], p[1:-1, 2:])
        mask = np.logical_or.reduce(stacked) if n > 0 else np.logical_and.reduce(stacked)
    return mask


@pytest.mark.parametrize("camera", ["side", "flat"])  # perspective and orthographic
def test_a_ghost_in_nearly_the_robots_pose_tints_every_pixel_where_they_overlap(camera):
    # A robot that tracks a motion closely: the ghost's surfaces lie within millimetres of the robot's, crossing
    # them. Drawn where they are, the two would cut through each other, a patchwork of tinted and untinted pixels
    # that changes from frame to frame. render_with_ghost draws the ghost in front of the robot, over exactly the
    # pixels it would cover in its own place.
    m, d, ghost = _ghost_scene(tilt=0.02, bend=0.03)
    plain = viz.render(m, d, camera, 160, 120).astype(int)
    ghosted = viz.render_with_ghost(m, d, ghost, camera, 160, 120).astype(int)
    robot, figure = _silhouette(m, d, camera), _silhouette(m, ghost, camera)
    tint = np.abs(ghosted - plain).sum(-1)
    both = _grow(robot & figure, -2)  # (a silhouette's edge pixels are part figure, part background)
    assert both.sum() > 300
    assert (tint[both] > 30).all(), f"{(tint[both] <= 30).sum()} of {both.sum()} pixels of the robot untinted"
    assert (tint[~_grow(robot | figure, 2)] <= 8).all()  # and nothing beside the two changes


def test_a_ghost_in_another_pose_shows_its_own_limb_and_the_robot_through_it():
    m, d, ghost = _ghost_scene(bend=-1.2)  # the ghost's limb swung forward
    plain = viz.render(m, d, "side", 160, 120).astype(int)
    ghosted = viz.render_with_ghost(m, d, ghost, "side", 160, 120).astype(int)
    robot, figure = _silhouette(m, d, "side"), _silhouette(m, ghost, "side")
    alone = _grow(figure & ~_grow(robot, 2), -2)  # the ghost's own limb, where the robot has none
    assert alone.sum() > 100
    assert (ghosted[alone].mean(-1) > plain[alone].mean(-1) + 40).all()  # a light figure over the background
    bare = _grow(robot & ~_grow(figure, 2), -2)  # the robot's limb, where the ghost has none
    assert bare.sum() > 100 and (np.abs(ghosted - plain).sum(-1)[bare] <= 8).all()
    under = _grow(robot & figure, -2)  # the orange bar, under the ghost's: its colour still shows through
    red, blue = ghosted[under][:, 0], ghosted[under][:, 2]
    assert under.sum() > 100 and np.median(red - blue) > 40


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


def test_a_mac_without_accelerated_opengl_falls_back_to_the_software_renderer_once(monkeypatch):
    import mujoco

    class Refusing:                                     # mujoco.Renderer on such a Mac, until the fallback is in
        accepts_software, made = False, 0

        def __init__(self, model, height, width):
            if not Refusing.accepts_software:
                raise RuntimeError("invalid pixel format")
            Refusing.made += 1

    def fallback(module):
        assert module is mujoco
        Refusing.accepts_software = True

    monkeypatch.setattr(mujoco, "Renderer", Refusing)
    monkeypatch.setattr(viz, "_use_software_cgl", fallback)
    monkeypatch.setattr(viz, "_SOFTWARE_GL", False)
    monkeypatch.setattr(sys, "platform", "linux")       # elsewhere the error is the caller's to see
    with pytest.raises(RuntimeError, match="invalid pixel format"):
        viz._new_renderer(mujoco, None, 16, 16)
    assert not viz.software_gl()
    monkeypatch.setattr(sys, "platform", "darwin")
    assert isinstance(viz._new_renderer(mujoco, None, 16, 16), Refusing) and viz.software_gl() and Refusing.made == 1
    Refusing.accepts_software = False                   # a second refusal is a real failure: no endless retry
    with pytest.raises(RuntimeError, match="invalid pixel format"):
        viz._new_renderer(mujoco, None, 16, 16)


def test_another_renderer_error_on_a_mac_is_not_swallowed(monkeypatch):
    import mujoco

    def broken(model, height, width):
        raise RuntimeError("framebuffer is too small")

    monkeypatch.setattr(mujoco, "Renderer", broken)
    monkeypatch.setattr(viz, "_SOFTWARE_GL", False)
    monkeypatch.setattr(sys, "platform", "darwin")
    with pytest.raises(RuntimeError, match="too small"):
        viz._new_renderer(mujoco, None, 16, 16)
    assert not viz.software_gl()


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
    try:                                   # a GL driver that hangs must fail this test, not stall the whole suite
        r = subprocess.run([sys.executable, "-c", EVICTION_SCRIPT], capture_output=True, text=True,
                           env={**os.environ, "MUJOCO_GL": "glfw"},
                           cwd=str(__import__("pathlib").Path(__file__).resolve().parents[1]), timeout=300)
    except subprocess.TimeoutExpired as e:
        pytest.fail(f"the GLFW subprocess did not finish within {e.timeout:.0f} s (killed); output so far: {e.stdout!r}")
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
