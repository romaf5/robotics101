"""MuJoCo rendering and inline video for the notebooks."""
import atexit
import base64
import html
import logging
import os
import sys
import tempfile
from collections import OrderedDict

import numpy as np


def setup_mujoco_gl():
    """Headless Linux needs MUJOCO_GL chosen before mujoco is imported. A value the user set wins; macOS needs none."""
    if "MUJOCO_GL" in os.environ:
        return os.environ["MUJOCO_GL"]
    if sys.platform.startswith("linux"):
        os.environ["MUJOCO_GL"] = "egl"
        return "egl"
    return None


setup_mujoco_gl()

_MAX_RENDERERS = 8
_RENDERERS = OrderedDict()  # (id(model), width, height, depth) -> (model, renderer), least recently used first


def _close(renderer):
    # Free the renderer's GL objects (its MjrContext) while its own GL context is current, then the context.
    # Renderer.close() destroys the GL context first and frees the MjrContext afterwards. The GLFW and OSMesa
    # contexts' free() only detaches a context that is current, so when the cache evicts an old renderer the newest
    # renderer's context is still current, and the MjrContext's deletes remove texture, framebuffer and renderbuffer
    # names there, where the same numbers belong to the live renderer (its depth image turns to inf and NaN).
    # EGL masks this (its free() calls eglReleaseThread, so the deletes hit no context); CGL frees with no context
    # current. The second MjrContext free inside close() is then harmless (already emptied).
    try:
        gl, mjr = getattr(renderer, "_gl_context", None), getattr(renderer, "_mjr_context", None)
        if gl is not None and mjr is not None:
            gl.make_current()
            mjr.free()
    except Exception:
        pass
    finally:
        try:
            renderer.close()
        except Exception:
            pass


def _close_all_renderers():
    while _RENDERERS:
        _close(_RENDERERS.popitem(last=False)[1][1])


_atexit_registered = False


def _register_atexit():
    # atexit runs last-registered first. mujoco's EGL module registers its own teardown when the first Renderer
    # creates a GL context, so ours must be registered after that or the renderers close into a dead display.
    global _atexit_registered
    if not _atexit_registered:
        atexit.register(_close_all_renderers)
        _atexit_registered = True


_SOFTWARE_GL = False              # macOS only: True once rendering has fallen back to Apple's software renderer


def software_gl():
    """True if this process renders with Apple's software OpenGL because the Mac offered no accelerated one."""
    return _SOFTWARE_GL


def _use_software_cgl(mujoco):
    """Make mujoco.Renderer accept an OpenGL context that is not hardware-accelerated (macOS).

    MuJoCo's CGL context asks for an accelerated pixel format; a Mac without one (a virtual machine, some remote
    sessions) answers "invalid pixel format". The same format without that one attribute is served by Apple's
    software renderer: the same pictures, more slowly."""
    import ctypes
    from mujoco.cgl import GLContext as Accelerated, cgl
    # mujoco's own list (mujoco/cgl/__init__.py) without kCGLPFAAccelerated (73), as CGL's numbers: OpenGL profile (99)
    # legacy (0x1000); colour (8) 24, alpha (11) 8, depth (12) 24, stencil (13) 8 bits; multisample (59) with
    # 1 sample buffer (55) of 4 samples (56); 0 ends the list
    wanted = (99, 0x1000, 8, 24, 11, 8, 12, 24, 13, 8, 59, 55, 1, 56, 4, 0)

    class Software(Accelerated):
        def __init__(self, max_width, max_height):
            self._pix = cgl.CGLPixelFormatObj()
            cgl.CGLChoosePixelFormat((ctypes.c_int * len(wanted))(*wanted), ctypes.byref(self._pix),
                                     ctypes.byref(cgl.GLint()))
            self._context = cgl.CGLContextObj()
            cgl.CGLCreateContext(self._pix, 0, ctypes.byref(self._context))

    # Renderer looks its context class up in its own module's `gl_context` every time one is made
    mujoco.Renderer.__init__.__globals__["gl_context"].GLContext = Software


def _new_renderer(mujoco, model, height, width):
    """mujoco.Renderer(model, height, width); on a Mac that refuses the accelerated pixel format, once more with the
    software one (and from then on: see _use_software_cgl)."""
    global _SOFTWARE_GL
    try:
        return mujoco.Renderer(model, height, width)
    except Exception as e:
        if sys.platform != "darwin" or _SOFTWARE_GL or "invalid pixel format" not in str(e):
            raise
    _use_software_cgl(mujoco)
    _SOFTWARE_GL = True
    return mujoco.Renderer(model, height, width)


def _renderer(model, width, height, depth=False):
    """Cached mujoco.Renderer for this model and size; depth renderers are separate entries, never mode-switched."""
    import mujoco
    key = (id(model), width, height, depth)
    entry = _RENDERERS.get(key)
    if entry is not None and entry[0] is not model:  # id reused after the old model was collected
        _close(_RENDERERS.pop(key)[1])
        entry = None
    if entry is None:
        r = _new_renderer(mujoco, model, height, width)
        if depth:
            r.enable_depth_rendering()
        entry = (model, r)
        _RENDERERS[key] = entry
        _register_atexit()
        while len(_RENDERERS) > _MAX_RENDERERS:
            _close(_RENDERERS.popitem(last=False)[1][1])
    _RENDERERS.move_to_end(key)
    return entry[1]


def render(model, data, camera=None, width=480, height=360):
    """Render one frame as an (H, W, 3) uint8 array. camera: None (free camera), a name, or an id."""
    r = _renderer(model, width, height)
    r.update_scene(data, camera=-1 if camera is None else camera)
    return r.render().copy()


def render_with_ghost(model, data, ghost, camera=None, width=480, height=360, rgba=(1.0, 1.0, 1.0, 0.45), lift=0.25):
    """Render data as render() does, with the moving bodies of a second state of the same model, ghost (an MjData
    whose positions are computed), drawn over it as one see-through figure of colour rgba: a reference motion over
    the robot that follows it. Where the two coincide the robot shows through the ghost, paler; where they part the
    ghost is a figure of its own. The camera follows data, not the ghost.

    The ghost is drawn in front of the robot. A robot that tracks closely is within millimetres of its ghost, and
    surfaces drawn where they are would cut through each other: a patchwork of tinted and untinted pixels that
    changes from frame to frame. So each ghost geom is moved `lift` metres towards the camera along its line of
    sight and shrunk in proportion: it covers exactly the pixels it would cover in its own place, nearer. A lift
    larger than the robot is deep as the camera sees it (the planar walker: 0.22 m from its near leg to its far
    one) puts the whole ghost in front of the whole robot.

    The default colour is white, glowing a little so that it stays light where the scene's light is weak: a figure
    far lighter than a robot's dark, middle and bright parts alike. Lightness is what eyes with red-green colour
    blindness still tell apart (to them a green ghost and an orange leg are the same olive)."""
    import mujoco
    r = _renderer(model, width, height)
    r.update_scene(data, camera=-1 if camera is None else camera)  # starts the scene afresh
    first = r.scene.ngeom
    mujoco.mjv_addGeoms(model, ghost, mujoco.MjvOption(), mujoco.MjvPerturb(), mujoco.mjtCatBit.mjCAT_DYNAMIC,
                        r.scene)
    eye = mujoco.mjv_averageCamera(r.scene.camera[0], r.scene.camera[1])  # the camera the picture is drawn from
    for g in range(first, r.scene.ngeom):
        geom = r.scene.geoms[g]
        geom.rgba[:] = rgba
        geom.emission = 0.4
        if eye.orthographic:  # parallel lines of sight: straight towards the camera
            geom.pos[:] -= lift * np.asarray(eye.forward)
        else:  # scaled about the eye: every point of the geom stays on its line of sight
            s = 1.0 - lift / np.linalg.norm(geom.pos - eye.pos)
            geom.pos[:] = eye.pos + s * (geom.pos - eye.pos)
            geom.mat[:] *= s  # (mat scales a geom of any type; a mesh ignores size)
    return r.render().copy()


def render_depth(model, data, camera=None, width=480, height=360):
    """Depth image as (H, W) float32 metres along the camera's viewing axis; np.inf where nothing is in view."""
    r = _renderer(model, width, height, depth=True)
    r.update_scene(data, camera=-1 if camera is None else camera)
    depth = np.array(r.render(), dtype=np.float32)  # mujoco's Renderer already linearises to metres (3.15)
    far = model.vis.map.zfar * model.stat.extent      # the far clipping plane, where the background lands
    depth[depth >= np.float32(0.999 * far)] = np.inf  # 0.1 % slack: the depth buffer rounds the far plane
    return depth


def fig_to_frame(fig):
    fig.canvas.draw()
    return np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()


def _prepare(frames):
    """(H, W, 3) uint8 frames of even size from frames that are RGB, RGBA or grayscale (H, W), and either floats
    in 0..1 or integers in 0..255 (values outside are clipped)."""
    if len(frames) == 0:
        raise ValueError("no frames to encode")
    out = []
    for f in frames:
        f = np.asarray(f)
        if f.dtype == np.bool_:
            f = f.astype(np.uint8) * 255
        elif np.issubdtype(f.dtype, np.integer):
            f = np.clip(f, 0, 255).astype(np.uint8)
        elif f.dtype != np.uint8:
            f = (np.clip(f, 0, 1) * 255).astype(np.uint8)
        if f.ndim == 2:
            f = f[..., None]
        if f.shape[-1] == 1:
            f = np.repeat(f, 3, axis=-1)
        h, w = f.shape[:2]
        out.append(np.pad(f[..., :3], ((0, h % 2), (0, w % 2), (0, 0)), mode="edge"))  # H.264 needs even sizes
    return out


def encode_mp4(frames, fps=30):
    """Encode frames to H.264 mp4 bytes. Goes through a temp file because +faststart needs a seekable output."""
    import imageio
    frames = _prepare(frames)
    fd, path = tempfile.mkstemp(suffix=".mp4")
    os.close(fd)
    # imageio-ffmpeg logs through the "imageio_ffmpeg" logger: quiet it while encoding (keeps notebook and test output
    # clean), and give it back as it was
    logger = logging.getLogger("imageio_ffmpeg")
    level = logger.level
    try:
        logger.setLevel(logging.ERROR)
        writer = imageio.get_writer(path, fps=fps, codec="libx264", macro_block_size=1, pixelformat="yuv420p",
                                    output_params=["-crf", "28", "-movflags", "+faststart"], ffmpeg_log_level="error")
        try:
            for f in frames:
                writer.append_data(f)
        finally:
            writer.close()
        with open(path, "rb") as fh:
            return fh.read()
    finally:
        logger.setLevel(level)
        os.remove(path)


def save_video(frames, path, fps=30):
    with open(path, "wb") as f:
        f.write(encode_mp4(frames, fps))


def show_video(frames, fps=30, width=480):
    from IPython.display import HTML
    b64 = base64.b64encode(encode_mp4(frames, fps)).decode()
    return HTML(f'<video controls loop width="{html.escape(str(width))}" src="data:video/mp4;base64,{b64}"></video>')


def lesson(n, width="100%"):
    """Part n's narrated video (videos/partNN.mp4) with its English captions, as the output of a code cell."""
    # Code-cell output, not Markdown: JupyterLab's Markdown sanitiser drops the <track> element's src attribute.
    from IPython.display import HTML
    mp4, vtt, srt = (f"videos/part{n:02d}.{ext}" for ext in ("mp4", "vtt", "srt"))
    if not os.path.exists(mp4):
        return HTML(f"<p><em>{mp4} is not here yet; render it with: "
                    f"python tools/manim_scenes/render.py --final {n}</em></p>")
    return HTML(f'<video controls preload="metadata" width="{html.escape(str(width))}" src="{mp4}">'
                f'<track kind="subtitles" srclang="en" label="English" src="{vtt}"></video>\n'
                f"<p><em>Narrated lesson for Part {n}. Captions: the CC button (run this cell first), or {srt}.</em></p>")
