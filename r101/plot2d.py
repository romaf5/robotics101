"""2-D matplotlib drawings that several Parts share: the planar arm.

Importing this module loads neither torch nor mujoco.  Colours follow every figure and video of the course: the hand
is yellow (task space), lines are the dark ink of r101.core.
"""
import numpy as np

__all__ = ["draw_planar_arm"]

INK2 = "#52514e"  # core.INK2, repeated here because importing r101.core would import torch
HAND = "#eda100"  # core.PALETTE[3], the yellow of the hand and of task space


def draw_planar_arm(ax, q, lengths, color=INK2, alpha=1.0, label=None):
    """Draw the planar arm with joint angles q and link lengths `lengths` on the matplotlib axes ax, and return the
    (n+1, 2) points it drew: the base, every joint and the hand, as r101.kinematics.fk_planar computes them.

    The links are a thick line in `color` (labelled `label` in a legend), the base and the joints white rings edged
    in `color`, and the hand a yellow dot.  `alpha` fades the whole arm.
    """
    q, lengths = np.asarray(q, dtype=float), np.asarray(lengths, dtype=float)
    if q.shape != lengths.shape:
        raise ValueError(f"{q.size} joint angles and {lengths.size} link lengths: give one length per joint")
    angles = np.cumsum(q)  # each joint angle is measured from the previous link
    steps = lengths[:, None] * np.column_stack([np.cos(angles), np.sin(angles)])
    points = np.vstack([np.zeros(2), np.cumsum(steps, axis=0)])  # fk_planar's points (not imported: it loads mujoco)
    ax.plot(*points.T, color=color, lw=4, alpha=alpha, solid_capstyle="round", label=label)
    ax.plot(*points[:-1].T, "o", color="white", mec=color, mew=2, ms=8, alpha=alpha)
    ax.plot(*points[-1:].T, "o", color=HAND, mec=color, mew=1.5, ms=9, alpha=alpha, zorder=5)
    return points
