"""Shared look of every Part.  Scenes import colours and helpers from here (`from style import *`); they never
hard-code colours.

Contents: colour roles, the Part list and which loop boxes each Part lights, text helpers, title card, the loop
diagram and the outro built on it, takeaway + clean-up helpers, a planar arm, and 3-D frames in a fixed oblique
projection.
"""
import numpy as np
from manim import *  # noqa: F401,F403

from voice import R101Scene  # noqa: F401  (re-exported for the scenes)

# ------------------------------------------------------------------------------------------------ colour roles
Q_C = BLUE_C        # joint angles, configuration space
X_C = YELLOW        # task space, the end effector
F_C = RED_C         # forces and torques
EST_C = TEAL_C      # estimates and beliefs
LEARN_C = PURPLE_B  # learned components (networks, policies)
REF_C = GREY_A      # ground truth and references
MUTED, FAINT = GREY_B, GREY_D   # secondary text / guides and grid lines
LIT_C = YELLOW      # "this one": the current Part on the title strip, the lit boxes of the loop
LINK_C = GREY_A     # the links of a drawn arm
BG_C = BLACK        # the background (Manim's default); fill for shapes that must hide what is behind them

# Coordinate-frame triads use the universal convention x = red, y = green, z = blue.  This is the one deliberate
# exception to the colour roles above: on a triad, red and blue mean the x and z axes, not force and configuration.
AXIS_COLORS = (RED, GREEN, BLUE)

FONT = "Latin Modern Roman"
MAX_W = 13.0

# ------------------------------------------------------------------------------------------------ the course
PARTS = [
    "The robot loop", "Rotations and rigid transforms", "Forward kinematics", "Jacobians and inverse kinematics",
    "Dynamics and simulation", "Feedback control", "Task-space and impedance control", "LQR and iLQR",
    "MPC and MPPI", "Motion planning", "State estimation", "SLAM", "Perception", "RL for robots", "Sim-to-real",
    "Imitation learning", "Action chunking and ACT", "Diffusion and flow policies",
    "Vision-language-action models", "World models", "Humanoids", "The map",
]
NOTEBOOKS = [(1, 4), (5, 9), (10, 13), (14, 18), (19, 22)]  # first and last Part of each notebook

_ALL = {"sense", "estimate", "plan", "control", "act", "model"}
_SEPC = {"sense", "estimate", "plan", "control"}
LOOP = {  # which boxes of the loop diagram each Part lights
    1: set(_ALL), 2: {"model"}, 3: {"model"}, 4: {"model"}, 5: {"model"}, 6: {"control"}, 7: {"control"},
    8: {"plan", "control"}, 9: {"plan", "control"}, 10: {"plan"}, 11: {"estimate"}, 12: {"estimate"},
    13: {"sense"}, 14: {"plan", "control"}, 15: {"plan", "control"}, 16: set(_SEPC), 17: set(_SEPC),
    18: set(_SEPC), 19: set(_SEPC), 20: {"model"}, 21: {"plan", "control"}, 22: set(_ALL),
}


# ------------------------------------------------------------------------------------------------ text
def T(text, size=32, color=WHITE, **kw):
    """Serif text in the 3b1b look."""
    return Text(text, font=FONT, font_size=size, color=color, **kw)


def fit(mob, max_width=MAX_W):
    """Shrink `mob` to `max_width` if it is wider (never enlarges)."""
    if mob.width > max_width:
        mob.scale_to_fit_width(max_width)
    return mob


def label(text, size=24, color=MUTED, **kw):
    return T(text, size=size, color=color, **kw)


# ------------------------------------------------------------------------------------------------ title card
def part_strip(current, width=11.0):
    """22 dots, grouped by notebook: `current` lit and enlarged, earlier Parts grey, later ones faint."""
    gap = 0.45  # extra space between notebooks
    step = (width - gap * (len(NOTEBOOKS) - 1)) / (len(PARTS) - 1)
    dots, x = VGroup(), 0.0
    for i in range(1, len(PARTS) + 1):
        if i > 1 and any(i == first for first, _ in NOTEBOOKS):
            x += gap
        d = Dot([x, 0, 0], radius=0.07)
        d.set_color(LIT_C if i == current else (MUTED if i < current else FAINT))
        if i == current:
            d.scale(1.8)
        dots.add(d)
        x += step
    return dots.move_to(ORIGIN)


def title_card(scene, n):
    """Kicker "Part n", the title and the Part strip; leaves a small header in the top-left corner (returned)."""
    kicker = T(f"Part {n}", size=30, color=MUTED)
    head = fit(T(PARTS[n - 1], size=60))
    strip = part_strip(n)
    VGroup(kicker, head).arrange(DOWN, buff=0.3).move_to(0.3 * UP)
    strip.next_to(head, DOWN, buff=0.9)
    scene.play(FadeIn(kicker, shift=0.2 * UP), Write(head), FadeIn(strip), run_time=1.5)
    scene.wait(0.6)
    header = T(f"{n} · {PARTS[n - 1]}", size=22, color=MUTED).to_corner(UL, buff=0.3)
    scene.play(FadeOut(kicker), FadeOut(strip), ReplacementTransform(head, header), run_time=1)
    return header


# ------------------------------------------------------------------------------------------------ the loop
LOOP_BOXES = ("sense", "estimate", "plan", "control", "act")
_RING = {  # angle (degrees) of each node on the ring; the flow runs clockwise, up the left side and down the right
    "world": -90, "sense": -150, "estimate": 150, "plan": 90, "control": 30, "act": -30,
}


def _loop_box(text, lit, width, height, size):
    box = RoundedRectangle(corner_radius=0.18, width=width, height=height)
    if lit:
        box.set_fill(LIT_C, 0.4).set_stroke(LIT_C, 4)
        txt = T(text, size=size, color=WHITE)
    else:
        box.set_fill(FAINT, 0.25).set_stroke(FAINT, 2.5)
        txt = T(text, size=size, color=MUTED)
    txt.move_to(box)
    g = VGroup(box, txt)
    g.box, g.text, g.lit = box, txt, lit
    return g


def _edge_point(mob, direction):
    """Where the ray from `mob`'s centre along `direction` leaves its bounding box."""
    d = np.asarray(direction, float)
    d = d / np.linalg.norm(d)
    tx = mob.width / 2 / abs(d[0]) if abs(d[0]) > 1e-9 else np.inf
    ty = mob.height / 2 / abs(d[1]) if abs(d[1]) > 1e-9 else np.inf
    return mob.get_center() + d * min(tx, ty)


def _ring_arrow(a, b, angle=-0.35, color=MUTED, gap=0.12):
    """Curved arrow from node `a` to node `b`, bulging away from the ring's centre."""
    chord = b.get_center() - a.get_center()
    out = normalize(rotate_vector(chord, -angle / 2))   # the arc's direction where it leaves `a`
    into = normalize(rotate_vector(chord, angle / 2))   # and where it arrives at `b`
    start = _edge_point(a, out) + gap * out
    end = _edge_point(b, -into) - gap * into
    arc = ArcBetweenPoints(start, end, angle=angle, color=color, stroke_width=3)
    arc.add_tip(tip_length=0.2, tip_width=0.18)
    return arc


def loop_diagram(lit=()):
    """The robot loop: sense → estimate → plan → control → act → (the world) → sense, around "model of the robot".

    Boxes named in `lit` (any of "sense", "estimate", "plan", "control", "act", "model") are yellow with white text;
    the others grey.  Returns a VGroup with handles: `.boxes[name]` (each with `.box` and `.text`), `.world`,
    `.model`, `.arrows` (in flow order, starting with sense → estimate).  About 11 x 5.6 units, centred on ORIGIN.
    """
    lit = set(lit)
    rx, ry = 4.4, 2.35
    pos = {k: np.array([rx * np.cos(a * DEGREES), ry * np.sin(a * DEGREES), 0]) for k, a in _RING.items()}
    boxes = {k: _loop_box(k, k in lit, 2.3, 0.85, 34).move_to(pos[k]) for k in LOOP_BOXES}
    world = T("the world", size=30, color=REF_C, slant=ITALIC).move_to(pos["world"])
    model = _loop_box("model of the robot", "model" in lit, 3.6, 0.85, 30)
    order = [boxes["sense"], boxes["estimate"], boxes["plan"], boxes["control"], boxes["act"], world]
    arrows = VGroup(*[_ring_arrow(a, b) for a, b in zip(order, order[1:] + order[:1])])
    g = VGroup(arrows, model, world, *boxes.values())
    g.boxes, g.world, g.model, g.arrows = boxes, world, model, arrows
    g.boxes["model"] = model
    return g


def loop_outro(scene, n):
    """Clear the scene, show the loop with the Part title above it, light this Part's boxes, hold 3 seconds."""
    clear_act(scene)
    title = fit(T(f"Part {n} · {PARTS[n - 1]}", size=40))
    dark = loop_diagram()
    VGroup(title, dark).arrange(DOWN, buff=0.45).move_to(ORIGIN)
    lit = loop_diagram(LOOP[n]).move_to(dark)
    scene.play(FadeIn(title, shift=0.2 * DOWN), FadeIn(dark), run_time=1.2)
    scene.play(*[Transform(dark.boxes[k], lit.boxes[k]) for k in sorted(LOOP[n])], run_time=1)
    scene.wait(3)
    return VGroup(title, dark)


# ------------------------------------------------------------------------------------------------ acts
def takeaway(scene, text, keep=()):
    """Clear the act, show the one-line takeaway in yellow for 2 seconds, then remove it."""
    clear_act(scene, keep=keep)
    t = fit(T(text, size=36, color=LIT_C))
    scene.play(FadeIn(t, shift=0.2 * UP))
    scene.wait(2)
    scene.play(FadeOut(t))
    scene.remove(t)


def clear_act(scene, keep=(), run_time=0.8):
    """Fade out and remove everything except `keep`."""
    keep_ids = {id(m) for k in keep for m in k.get_family()}
    doomed = [m for m in scene.mobjects if id(m) not in keep_ids]
    if doomed:
        for m in doomed:
            m.clear_updaters()
        scene.play(*[FadeOut(m) for m in doomed], run_time=run_time)
    scene.remove(*doomed)


# ------------------------------------------------------------------------------------------------ planar arm
class PlanarArm(VGroup):
    """A drawn planar arm.  `.points` holds the joint positions (base, each joint, end effector; shape (n+1, 3)).

    Manim stores a mobject's own geometry in `.points`; here the group's own "geometry" is the joint positions, so
    shifts, scales, rotations and Transforms between arms with the same number of links keep them in step with the
    drawing.  They are not a Bezier path, so: the group's own stroke and fill are pinned to zero (never painted),
    `get_anchors` returns them as they are (bounding boxes), and `pointwise_become_partial` (Create, Uncreate)
    keeps them whole.  Handles: `.base`, `.links`, `.joints` (joint circles), `.ee` (end-effector dot).
    """

    def get_anchors(self):
        return self.points

    def pointwise_become_partial(self, vmobject, a, b):
        self.set_points(vmobject.points)
        return self

    def _hide_own_path(self):
        self.fill_rgbas[:, 3] = 0
        self.stroke_width = 0
        self.background_stroke_width = 0
        return self

    def set_fill(self, *args, **kwargs):
        super().set_fill(*args, **kwargs)
        return self._hide_own_path()

    def set_stroke(self, *args, **kwargs):
        super().set_stroke(*args, **kwargs)
        return self._hide_own_path()


def planar_arm(q, lengths, base=ORIGIN, scale=1.0):
    """A planar serial arm with joint angles `q` (radians, each relative to the previous link) and link `lengths`.

    Links are light grey, joints are rings in the configuration colour, the end effector is a dot in the
    task-space colour.  `.points[i]` is the position of joint i (`.points[0]` the base, `.points[-1]` the end
    effector), in scene coordinates.
    """
    q, lengths = np.asarray(q, float), np.asarray(lengths, float)
    angles = np.cumsum(q)
    steps = scale * lengths[:, None] * np.stack([np.cos(angles), np.sin(angles), np.zeros_like(angles)], axis=1)
    pts = np.asarray(base, float) + np.vstack([np.zeros(3), np.cumsum(steps, axis=0)])

    r = 0.13 * scale
    h = 0.32 * scale  # pedestal height below the base joint
    ground = Line(pts[0] + h * DOWN + 0.6 * scale * LEFT, pts[0] + h * DOWN + 0.6 * scale * RIGHT,
                  color=MUTED, stroke_width=3)
    pedestal = Polygon(pts[0] + 0.12 * scale * LEFT, pts[0] + 0.12 * scale * RIGHT,
                       pts[0] + h * DOWN + 0.32 * scale * RIGHT, pts[0] + h * DOWN + 0.32 * scale * LEFT)
    pedestal.set_fill(FAINT, 1).set_stroke(MUTED, 2)
    base_g = VGroup(ground, pedestal)
    links = VGroup(*[Line(a, b, color=LINK_C, stroke_width=9 * min(scale, 1.5) ** 0.5).set_cap_style(CapStyleType.ROUND)
                     for a, b in zip(pts[:-1], pts[1:])])
    joints = VGroup(*[Circle(radius=r).set_fill(BG_C, 1).set_stroke(Q_C, 4).move_to(p) for p in pts[:-1]])
    ee = Dot(pts[-1], radius=0.1 * scale, color=X_C)

    arm = PlanarArm(base_g, links, joints, ee)
    arm.set_points(pts)
    arm._hide_own_path()
    arm.base, arm.links, arm.joints, arm.ee = base_g, links, joints, ee
    arm.q, arm.lengths = q, lengths
    return arm


def arm_to(arm, q, **kwargs):
    """Animation: move `arm` (from `planar_arm`) rigidly to joint angles `q`, interpolating the angles.

    (A plain Transform between two arms interpolates joint positions instead, so the links stretch on the way.)
    The base position and scale are read from the arm as it is when the animation is created, so an arm that was
    shifted or scaled since `planar_arm` moves in place.
    """
    q0, q1 = np.asarray(arm.q, float), np.asarray(q, float)
    base = arm.points[0].copy()
    scale = np.linalg.norm(arm.points[1] - arm.points[0]) / arm.lengths[0]

    def update(m, alpha):
        qa = q0 + (q1 - q0) * alpha
        m.become(planar_arm(qa, m.lengths, base=base, scale=scale))
        m.q = qa

    return UpdateFromAlphaFunc(arm, update, **kwargs)


# ------------------------------------------------------------------------------------------------ 3-D frames
def proj(p3):
    """Fixed oblique projection of a 3-D point onto the screen: x' = x - 0.45 y, y' = z - 0.30 y."""
    x, y, z = np.asarray(p3, float)[:3]
    return np.array([x - 0.45 * y, z - 0.30 * y, 0.0])


def triad(R, p=ORIGIN, length=1.0, labels=False, stroke_width=5):
    """A coordinate frame: the columns of rotation `R` drawn from 3-D point `p` as arrows (x red, y green, z blue).

    `p` is a 3-D point in world coordinates (it goes through `proj`).  With `labels=True` each tip carries its
    axis letter.  Handles: `.axes` (the three arrows), `.labels`.
    """
    R, p = np.asarray(R, float), np.asarray(p, float)
    o = proj(p)
    axes, labs = VGroup(), VGroup()
    for i, (name, color) in enumerate(zip("xyz", AXIS_COLORS)):
        tip = proj(p + length * R[:, i])
        arrow = Arrow(o, tip, buff=0, color=color, stroke_width=stroke_width, tip_length=0.2,
                      max_tip_length_to_length_ratio=0.35, max_stroke_width_to_length_ratio=12)
        axes.add(arrow)
        if labels:
            d = tip - o
            d = d / np.linalg.norm(d) if np.linalg.norm(d) > 1e-6 else UP
            labs.add(T(name, size=26, color=color, slant=ITALIC).move_to(tip + 0.25 * d))
    g = VGroup(axes, labs)
    g.axes, g.labels = axes, labs
    return g
