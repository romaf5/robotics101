import subprocess
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest

from r101 import plot3d
from r101.geometry import rotz


def test_import_loads_neither_torch_nor_mujoco():
    code = "import sys, r101.plot3d; print('torch' in sys.modules, 'mujoco' in sys.modules)"
    assert subprocess.run([sys.executable, "-c", code], capture_output=True, text=True).stdout.strip() == "False False"


def test_axis_colours_are_red_green_blue():
    rgb = np.array([matplotlib.colors.to_rgb(c) for c in plot3d.XYZ])
    assert len(plot3d.XYZ) == 3 and list(rgb.argmax(axis=1)) == [0, 1, 2]


def test_axes_3d_has_equal_scale_for_scalar_and_box_limits():
    fig = plt.figure()
    ax = plot3d.axes_3d(fig, 121, lim=2.0, title="t")
    assert ax.name == "3d" and ax.get_xlim() == (-2.0, 2.0) and "t" in (ax.get_title(), ax.get_title(loc="left"))
    ax2 = plot3d.axes_3d(fig, 122, lim=((0, 1), (0, 2), (0, 4)))
    assert ax2.get_zlim() == (0, 4) and np.allclose(ax2.get_box_aspect() / ax2.get_box_aspect()[0], [1, 2, 4])
    plt.close(fig)


def test_draw_frame_and_draw_box_return_their_artists():
    fig = plt.figure()
    ax = plot3d.axes_3d(fig)
    before = set(ax.get_children())
    arrows = plot3d.draw_frame(ax, rotz(0.3), p=[1, 0, 0], length=0.5)
    box = plot3d.draw_box(ax, rotz(0.3), size=(2, 1, 0.5))
    assert len(arrows) == 3 and set(arrows) | {box} == set(ax.get_children()) - before
    assert len(box._segments3d) == 12
    plt.close(fig)


def test_clip_3d_returns_frames_and_holds_the_last():
    calls = []

    def draw(ax, i, s):
        calls.append((i, s))
        plot3d.draw_frame(ax, rotz(s))

    n_open = len(plt.get_fignums())
    frames = plot3d.clip_3d(["a", "b"], draw, [0.0, 0.5, 1.0], hold=4)
    assert len(frames) == 3 + 4 and frames[-1] is frames[2]
    assert frames[0].shape == (255, 480, 3) and frames[0].dtype == np.uint8          # 6.4 x 3.4 inches at dpi 75
    assert calls == [(i, s) for s in (0.0, 0.5, 1.0) for i in (0, 1)]
    assert not np.array_equal(frames[0], frames[2])                                  # the drawing changed
    assert len(plt.get_fignums()) == n_open                                          # the figure was closed
