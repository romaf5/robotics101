"""3-D matplotlib figures and short clips for the notebooks: frames, boxes, side-by-side animations.

The home of any plotting helper that more than one Part needs.  Importing this module loads neither torch nor
mujoco.  Axis colours follow the convention of every figure and video in the course: x red, y green, z blue.
"""
import numpy as np

from r101.viz import fig_to_frame

__all__ = ["XYZ", "axes_3d", "draw_frame", "draw_box", "clip_3d"]

XYZ = ("#e34948", "#008300", "#2a78d6")  # colours of the x, y and z axes (the red, green and blue of core.PALETTE)
_INK2 = "#52514e"  # core.INK2, repeated here because importing r101.core would import torch


def axes_3d(fig, pos=111, lim=1.1, title=None):
    """Add a clean 3-D axes with equal scale to fig and return it. lim: a half-width, or ((x0, x1), (y0, y1), (z0, z1))."""
    ax = fig.add_subplot(pos, projection="3d")
    lims = [(-lim, lim)] * 3 if np.isscalar(lim) else lim
    ax.set(xlim=lims[0], ylim=lims[1], zlim=lims[2], xlabel="x", ylabel="y", zlabel="z")
    ax.set_box_aspect([hi - lo for lo, hi in lims])
    ax.view_init(elev=22, azim=-62)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.set_ticklabels([])
        axis.set_pane_color("white")
        axis.labelpad = -12
        axis.set_tick_params(length=0)
    if title:
        ax.set_title(title)
    return ax


def draw_frame(ax, R=np.eye(3), p=np.zeros(3), length=1.0, alpha=1.0):
    """Draw the frame with orientation R (3x3) and origin p as red, green and blue arrows; return the three arrows."""
    R, p = np.asarray(R, dtype=float), np.asarray(p, dtype=float)
    return [ax.quiver(*p, *(length * R[:, i]), color=XYZ[i], alpha=alpha, linewidth=2.5, arrow_length_ratio=0.18)
            for i in range(3)]


def draw_box(ax, R, size=(1.2, 0.8, 0.4), color=_INK2):
    """Draw the 12 edges of a box centred on the origin with orientation R; return them as one line collection."""
    from mpl_toolkits.mplot3d.art3d import Line3DCollection
    corners = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]) * np.array(size) / 2
    corners = corners @ np.asarray(R, dtype=float).T
    edges = [(i, j) for i in range(8) for j in range(i + 1, 8) if bin(i ^ j).count("1") == 1]  # differ in one sign
    return ax.add_collection3d(Line3DCollection([corners[[i, j]] for i, j in edges], colors=color, linewidths=1.2))


def clip_3d(titles, draw, steps, lim=1.0, hold=20):
    """Frames of a clip with one 3-D panel per title: for every s in steps, draw(ax, i, s) draws panel i.

    The world frame stays in every panel; whatever draw added for the previous step is removed first. The last
    frame is repeated `hold` times. Returns a list of (H, W, 3) uint8 arrays, 480 pixels wide for two panels,
    ready for show_video(frames, fps=20, width=480).
    """
    import matplotlib.pyplot as plt
    fig = plt.figure(figsize=(3.2 * len(titles), 3.4), dpi=75)  # one figure for the whole clip: creating it is the slow part
    panels = [axes_3d(fig, 100 + 10 * len(titles) + i + 1, lim, title) for i, title in enumerate(titles)]
    for ax in panels:
        draw_frame(ax, alpha=0.2)
    static = [set(ax.get_children()) for ax in panels]
    frames = []
    for s in steps:
        for i, ax in enumerate(panels):
            for artist in set(ax.get_children()) - static[i]:
                artist.remove()
            draw(ax, i, s)
        frames.append(fig_to_frame(fig))
    plt.close(fig)
    return frames + [frames[-1]] * hold
