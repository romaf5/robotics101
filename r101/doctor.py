"""Environment self-check: `python -m r101.doctor` exits 0 when everything works."""
import os
import platform
import sys

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")  # as r101.core does, before any check imports torch

import numpy as np


def check_versions():
    """Print interpreter, platform, library versions and the chosen device."""
    import mujoco
    import torch
    from r101.core import pick_device
    print(f"python {platform.python_version()} | {platform.platform()}")
    print(f"torch {torch.__version__} | mujoco {mujoco.__version__}")
    print(f"device: {pick_device()}")


def check_expected_device():
    """With R101_EXPECT_MPS=1, fail unless the device is mps."""
    from r101.core import pick_device
    if os.environ.get("R101_EXPECT_MPS") == "1" and pick_device().type != "mps":
        raise RuntimeError(f"R101_EXPECT_MPS=1 but the device is {pick_device()}")


def check_mlp_fit():
    """Fit y = sin(x) with a 2-layer MLP on the device; the loss must fall at least 10x."""
    import torch
    from r101.core import pick_device, seed_everything
    seed_everything(0)
    dev = pick_device()
    x = torch.linspace(-3, 3, 256, dtype=torch.float32, device=dev)[:, None]
    y = torch.sin(x)
    net = torch.nn.Sequential(torch.nn.Linear(1, 64), torch.nn.Tanh(), torch.nn.Linear(64, 1)).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=1e-2)
    first = None
    for _ in range(200):
        loss = torch.nn.functional.mse_loss(net(x), y)
        first = loss.item() if first is None else first
        opt.zero_grad(); loss.backward(); opt.step()
    print(f"mlp fit: loss {first:.4f} -> {loss.item():.5f}")
    if not loss.item() < first / 10:
        raise RuntimeError("MLP loss did not fall by 10x")


_RENDER_XML = """<mujoco><worldbody><light pos="0 0 3" dir="0 0 -1"/>
<geom type="sphere" size="0.3" pos="0 0 0.3" rgba="1 0 0 1"/></worldbody></mujoco>"""


_RENDER_HINTS = {
    "darwin": "hint (macOS): MuJoCo renders through the system's OpenGL (CGL) with nothing to install, and r101 falls "
              "back to Apple's software renderer where no accelerated one is offered; unset MUJOCO_GL if you set it, "
              "else reinstall mujoco: pip install --force-reinstall --no-deps mujoco",
    "linux": "hint (Linux): without a display MuJoCo renders through EGL; install it (Debian/Ubuntu: sudo apt "
             "install libegl1), or try MUJOCO_GL=osmesa with libosmesa6 installed",
}


class CheckFailed(RuntimeError):
    """A failed check with a one-line hint on how to fix it."""

    def __init__(self, message, hint):
        super().__init__(message)
        self.hint = hint


def _render_hint():
    key = "darwin" if sys.platform == "darwin" else "linux" if sys.platform.startswith("linux") else None
    return _RENDER_HINTS[key] if key else "\n".join(_RENDER_HINTS.values())


def _install_hint():
    return (f"hint: activate the course's environment (source .venv/bin/activate; this Python is {sys.executable}), "
            f"install the requirements from the repository folder (pip install -r requirements.txt), "
            f"then run python -m r101.doctor again")


def check_render():
    """Render one MuJoCo frame through r101.viz; fail, with a hint, if r101.viz or a renderer cannot be made."""
    try:
        from r101.viz import render
        import mujoco
    except Exception as e:                  # an installation problem, not a GL one
        raise CheckFailed(f"could not import r101.viz and mujoco ({type(e).__name__}: {e})", _install_hint()) from e
    try:
        model = mujoco.MjModel.from_xml_string(_RENDER_XML)
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        img = render(model, data, width=160, height=120)
    except Exception as e:
        raise CheckFailed(f"could not render a frame through r101.viz ({type(e).__name__}: {e})",
                          _render_hint()) from e
    if img.shape != (120, 160, 3) or img.dtype != np.uint8:
        raise RuntimeError(f"render returned shape {img.shape} dtype {img.dtype}, expected (120, 160, 3) uint8")
    if not img.std() > 1:
        raise RuntimeError("rendered frame is blank")
    software = getattr(sys.modules.get("r101.viz"), "software_gl", lambda: False)()
    print("render: one frame OK" + (" (software OpenGL: this Mac offered no accelerated one, so rendering is slower)"
                                    if software else ""))


def check_imageio():
    """Encode 10 small frames as the notebooks' clips are encoded (r101.viz.encode_mp4: H.264 through imageio's
    ffmpeg) and confirm the result is an mp4."""
    import r101.viz
    mp4 = r101.viz.encode_mp4([np.full((64, 64, 3), i * 20, dtype=np.uint8) for i in range(10)], fps=10)
    if mp4[4:8] != b"ftyp":
        raise RuntimeError(f"r101.viz.encode_mp4 did not produce an mp4 ({len(mp4)} bytes)")
    print(f"video: 10 frames -> {len(mp4)} bytes of H.264 mp4")


CHECKS = [check_versions, check_expected_device, check_mlp_fit, check_render, check_imageio]


def main():
    """Run every check; print OK and return 0, or name the failing check and return 1."""
    for check in CHECKS:
        try:
            check()
        except Exception as e:
            print(f"FAILED {check.__name__}: {type(e).__name__}: {e}")
            hint = getattr(e, "hint", None) or (_install_hint() if isinstance(e, ImportError) else None)
            if hint:
                print(hint)
            return 1
    print("OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
