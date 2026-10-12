import subprocess
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from r101 import plot2d


def test_import_loads_neither_torch_nor_mujoco():
    code = "import sys, r101.plot2d; print('torch' in sys.modules, 'mujoco' in sys.modules)"
    assert subprocess.run([sys.executable, "-c", code], capture_output=True, text=True).stdout.strip() == "False False"


def test_colours_are_the_course_palette():
    from r101.core import INK2, PALETTE
    assert plot2d.INK2 == INK2 and plot2d.HAND == PALETTE[3]          # the hand is yellow, as in the videos


def test_draws_the_points_of_fk_planar_and_returns_them():
    from r101.kinematics import fk_planar
    rng = np.random.default_rng(0)
    for n in (2, 3, 5):
        q, lengths = rng.uniform(-3, 3, n), rng.uniform(0.3, 1.5, n)
        fig, ax = plt.subplots()
        points = plot2d.draw_planar_arm(ax, q, lengths)
        assert np.allclose(points, fk_planar(q, lengths))
        links, rings, hand = ax.get_lines()
        assert np.allclose(np.column_stack(links.get_data()), points)          # base, joints and tip, joined
        assert np.allclose(np.column_stack(rings.get_data()), points[:-1])     # a ring at the base and every joint
        assert np.allclose(np.column_stack(hand.get_data()), points[-1:])      # the hand
        plt.close(fig)


def test_one_style_the_colour_alpha_and_label_of_the_arm():
    fig, ax = plt.subplots()
    plot2d.draw_planar_arm(ax, [0.3, 0.4], [1.0, 0.8], color="#2a78d6", alpha=0.4, label="start")
    links, rings, hand = ax.get_lines()
    same = lambda a, b: matplotlib.colors.same_color(a, b)
    assert same(links.get_color(), "#2a78d6") and links.get_linewidth() == 4 and links.get_label() == "start"
    assert same(rings.get_markerfacecolor(), "white") and same(rings.get_markeredgecolor(), "#2a78d6")
    assert same(hand.get_markerfacecolor(), plot2d.HAND) and same(hand.get_markeredgecolor(), "#2a78d6")
    assert {a.get_alpha() for a in (links, rings, hand)} == {0.4}
    assert [h.get_label() for h in ax.get_legend_handles_labels()[0]] == ["start"]   # one legend entry per arm
    plt.close(fig)
    fig, ax = plt.subplots()
    plot2d.draw_planar_arm(ax, [0.3, 0.4], [1.0, 0.8])
    assert same(ax.get_lines()[0].get_color(), plot2d.INK2) and ax.get_legend_handles_labels()[0] == []
    plt.close(fig)


def test_lengths_must_match_the_joint_angles():
    fig, ax = plt.subplots()
    try:
        plot2d.draw_planar_arm(ax, [0.3, 0.4, 0.5], [1.0, 0.8])
    except ValueError as e:
        assert "3 joint angles" in str(e) and "2 link lengths" in str(e)
    else:
        raise AssertionError("a length per joint angle is required")
    plt.close(fig)
