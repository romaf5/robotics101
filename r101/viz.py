"""MuJoCo rendering and inline video for the notebooks."""
import atexit
import base64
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
_RENDERERS = OrderedDict()  # (id(model), width, height) -> (model, renderer), least recently used first


def _close(renderer):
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


def render(model, data, camera=None, width=480, height=360):
    """Render one frame as an (H, W, 3) uint8 array. camera: None (free camera), a name, or an id."""
    import mujoco
    key = (id(model), width, height)
    entry = _RENDERERS.get(key)
    if entry is not None and entry[0] is not model:  # id reused after the old model was collected
        _close(_RENDERERS.pop(key)[1])
        entry = None
    if entry is None:
        entry = (model, mujoco.Renderer(model, height, width))
        _RENDERERS[key] = entry
        _register_atexit()
        while len(_RENDERERS) > _MAX_RENDERERS:
            _close(_RENDERERS.popitem(last=False)[1][1])
    _RENDERERS.move_to_end(key)
    r = entry[1]
    r.update_scene(data, camera=-1 if camera is None else camera)
    return r.render().copy()


def fig_to_frame(fig):
    fig.canvas.draw()
    return np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()


def _prepare(frames):
    if len(frames) == 0:
        raise ValueError("no frames to encode")
    out = []
    for f in frames:
        f = np.asarray(f)
        if f.dtype != np.uint8:
            f = (np.clip(f, 0, 1) * 255).astype(np.uint8)
        h, w = f.shape[:2]
        out.append(np.pad(f[..., :3], ((0, h % 2), (0, w % 2), (0, 0)), mode="edge"))  # H.264 needs even sizes
    return out


def encode_mp4(frames, fps=30):
    """Encode frames to H.264 mp4 bytes. Goes through a temp file because +faststart needs a seekable output."""
    import imageio
    frames = _prepare(frames)
    fd, path = tempfile.mkstemp(suffix=".mp4")
    os.close(fd)
    try:
        # imageio-ffmpeg logs through the "imageio_ffmpeg" logger; keep notebook and test output clean
        logging.getLogger("imageio_ffmpeg").setLevel(logging.ERROR)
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
        os.remove(path)


def save_video(frames, path, fps=30):
    with open(path, "wb") as f:
        f.write(encode_mp4(frames, fps))


def show_video(frames, fps=30, width=480):
    from IPython.display import HTML
    b64 = base64.b64encode(encode_mp4(frames, fps)).decode()
    return HTML(f'<video controls loop width="{width}" src="data:video/mp4;base64,{b64}"></video>')
