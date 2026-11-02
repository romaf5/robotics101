"""Shared look of every Part.  Scenes import colours and helpers from here (`from style import *`); they never
hard-code colours.

Contents: colour roles, the Part list and which loop boxes each Part lights, text helpers, title card, the loop
diagram and the outro built on it, takeaway + clean-up helpers, `rebuild` (animate anything that is a function of
one parameter), a planar arm, 3-D shapes in a fixed oblique projection (`proj`, `triad`, `box3d`, `ring3d`,
`path3d`), and `num_matrix`, a matrix of numbers that updates in place.  `end_act` closes every act.
"""
import pathlib
import sys
import warnings

import numpy as np

# Scenes compute what they draw with the course package.  Manim runs from tools/manim_scenes, so put the repository
# root on the path here; a scene file does `from style import *` first and can then import r101.
_REPO = str(pathlib.Path(__file__).resolve().parents[2])
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)

# pydub (imported by manim) uses the stdlib's deprecated audioop module; same filter as in voice.py, so the import
# order of the two does not matter.
warnings.filterwarnings("ignore", ".*audioop.*", DeprecationWarning)

from manim import *  # noqa: F401,F403,E402

from voice import R101Scene  # noqa: F401,E402  (re-exported for the scenes)

from r101.geometry import exp_so3  # noqa: E402
from r101.kinematics import fk_planar  # noqa: E402

# ------------------------------------------------------------------------------------------------ colour roles
Q_C = BLUE_C        # joint angles, configuration space
X_C = YELLOW        # task space, the end effector
F_C = RED_C         # forces and torques
EST_C = TEAL_C      # estimates and beliefs
LEARN_C = PURPLE_B  # learned components (networks, policies)
REF_C = GREY_A      # ground truth and references
MUTED, FAINT = GREY_B, GREY_D   # secondary text / guides and grid lines
LIT_C = YELLOW      # the current Part on the title strip, the lit loop boxes, the hook question, the takeaway
INK = WHITE         # ordinary text and lines.  Scenes write INK, never WHITE.
EMPH = ManimColor("#FFB366")    # emphasis that is not a physical quantity (a key sentence, a highlight box, "this arrow"):
#                     light orange, deliberately not one of the role colours.  Yellow is reserved: X_C for
#                     task-space quantities, LIT_C only for the four uses listed on its line.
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
    "Dynamics and simulation", "Feedback control", "Task-space and impedance control",
    "Optimal control: LQR and iLQR", "MPC and MPPI", "Motion planning", "State estimation", "SLAM", "Perception",
    "RL for robots", "Sim-to-real", "Imitation: behaviour cloning and DAgger", "Action chunking and ACT",
    "Diffusion and flow-matching policies",
    "Vision-language-action models", "World models", "Humanoids and whole-body control", "The map",
]
NOTEBOOKS = [(1, 4), (5, 9), (10, 13), (14, 18), (19, 22)]  # first and last Part of each notebook

_ALL = {"sense", "estimate", "plan", "control", "act", "model"}
_SEPC = {"sense", "estimate", "plan", "control"}
LOOP = {  # which boxes of the loop diagram each Part lights
    1: set(_ALL), 2: {"model"}, 3: {"model"}, 4: {"model"}, 5: {"model"}, 6: {"control"}, 7: {"control"},
    8: {"plan", "control"}, 9: {"plan", "control"}, 10: {"plan"}, 11: {"estimate"}, 12: {"estimate"},
    13: {"sense"}, 14: {"plan", "control"}, 15: {"plan", "control"}, 16: {"plan", "control"},
    17: {"plan", "control"}, 18: {"plan", "control"},   # policies of notebook 4 are handed the state: no sensing yet
    19: set(_SEPC), 20: {"model"}, 21: {"plan", "control"}, 22: set(_ALL),
}


# ------------------------------------------------------------------------------------------------ text
def T(text, size=32, color=INK, **kw):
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


SAFE_X = 6.6            # half the safe area's width (docs/authoring-a-part.md)
HEADER_CORNER_Y = 3.2   # left of -SAFE_X and above this height is the header's corner, which the safe area leaves to it


def _outline(mob, samples=8):
    """Points along every cubic Bezier curve of mob and its family, (n, 3): the drawn outline, not just its anchors."""
    t = np.linspace(0, 1, samples)[:, None, None]
    pts = [np.zeros((0, 3))]
    for m in mob.family_members_with_points():
        c = m.points[:len(m.points) // 4 * 4].reshape(-1, 4, 3)
        pts.append((((1 - t) ** 3) * c[:, 0] + 3 * ((1 - t) ** 2) * t * c[:, 1] + 3 * (1 - t) * t ** 2 * c[:, 2]
                    + t ** 3 * c[:, 3]).reshape(-1, 3))
    return np.vstack(pts)


def leaves_safe_area(start, end, path_func=None, steps=120):
    """Whether Transform(start, end) along `path_func` (default: the straight path) puts any point of the moving
    mobject left of -SAFE_X below HEADER_CORNER_Y, at any of steps + 1 values of the path's parameter (whatever the
    frame rate).  Run on copies; start and end are not changed."""
    probe = Transform(start.copy(), end.copy(), path_func=path_func, rate_func=linear)
    probe.begin()
    for alpha in np.linspace(0, 1, steps + 1):
        probe.interpolate(alpha)
        p = _outline(probe.mobject)
        if ((p[:, 0] < -SAFE_X) & (p[:, 1] < HEADER_CORNER_Y)).any():
            return True
    return False


def _settle_path(shift, settle=0.05):
    """Straight towards the target moved by `shift`, then, over the last `settle` of the path, a slide back by
    `shift` (eased), so the target is reached exactly."""
    def path(a, b, alpha):
        s = np.clip((alpha - (1 - settle)) / settle, 0.0, 1.0)
        return a + alpha * (b + shift - a) - s * s * (3 - 2 * s) * shift
    return path


def title_to_header(head, header):
    """The title card's title turning into the header in the top-left corner.

    Every point of a ReplacementTransform moves on a straight line, and the header starts left of the safe area
    (x = -6.81).  A long title's first letters, flying from far to the right, cross x = -6.6 low down, well before
    they reach the corner (Part 21's at y = 1.4).  Such a title flies instead to the header moved right until it is
    inside the safe area, and settles into the corner in the last 5% of the path, at the header's height.  A title
    whose straight flight stays inside |x| <= 6.6 until the corner gets the plain ReplacementTransform, as before."""
    if not leaves_safe_area(head, header):
        return ReplacementTransform(head, header)
    path = _settle_path((-SAFE_X - header.get_left()[0]) * RIGHT)
    assert not leaves_safe_area(head, header, path)
    return ReplacementTransform(head, header, path_func=path)


def title_card(scene, n):
    """Kicker "Part n", the title and the Part strip; leaves a small header in the top-left corner (`title_to_header`).

    The header is returned and stored as `scene.header`, which is how `end_act` knows to keep it."""
    kicker = T(f"Part {n}", size=30, color=MUTED)
    head = fit(T(PARTS[n - 1], size=60))
    strip = part_strip(n)
    VGroup(kicker, head).arrange(DOWN, buff=0.3).move_to(0.3 * UP)
    strip.next_to(head, DOWN, buff=0.9)
    scene.play(FadeIn(kicker, shift=0.2 * UP), Write(head), FadeIn(strip), run_time=1.5)
    scene.wait(0.6)
    header = T(f"{n} · {PARTS[n - 1]}", size=22, color=MUTED).to_corner(UL, buff=0.3)
    scene.play(FadeOut(kicker), FadeOut(strip), title_to_header(head, header), run_time=1)
    scene.header = header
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
        txt = T(text, size=size, color=INK)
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
    model = _loop_box("model of the robot", "model" in lit, 4.0, 0.85, 30)    # side padding as in "estimate"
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
def takeaway(scene, text, keep=(), hold=2.0):
    """Clear the act, show the one-line takeaway in yellow for `hold` seconds, then remove it.

    Keep `text` under about 60 characters so it is not shrunk (the narration can be the longer sentence).
    Spoken takeaway: end the act first, then start the sentence, so that no word plays over the old stage:

        end_act(self)
        with self.say(sentence) as tr:
            takeaway(self, text, keep=[self.header], hold=max(2.0, tr.duration - 1.2))
    """
    clear_act(scene, keep=keep)
    t = fit(T(text, size=36, color=LIT_C))
    scene.play(FadeIn(t, shift=0.2 * UP))
    scene.wait(hold)
    scene.play(FadeOut(t))
    scene.remove(t)


def end_act(scene, keep=(), run_time=0.8):
    """End an act: fade out and remove everything except the header from `title_card` and the mobjects in `keep`.

    Call it as the last line of every act.  (Not a method named `clear`: Manim's own `Scene.clear` removes
    everything at once, header included, without a fade.)"""
    header = getattr(scene, "header", None)
    clear_act(scene, keep=[*keep, *([header] if header is not None else [])], run_time=run_time)


def clear_act(scene, keep=(), run_time=0.8):
    """Fade out and remove everything except `keep` (the header too, unless it is in `keep`: see `end_act`)."""
    keep_ids = {id(m) for k in keep for m in k.get_family()}
    doomed = [m for m in scene.mobjects if id(m) not in keep_ids]
    if doomed:
        for m in doomed:
            m.clear_updaters()
        scene.play(*[FadeOut(m) for m in doomed], run_time=run_time)
    scene.remove(*doomed)


def rebuild(mob, build, **kwargs):
    """Animation: on every frame replace `mob` by `build(alpha)`, alpha running from 0 to 1 (through the rate
    function, `smooth` by default).

    The way to animate anything computed from a parameter: a frame turning with `triad(exp_so3(alpha * w))`, a box,
    a trail that grows.  Interpolating between two finished drawings (Transform) would shear a rotating frame;
    this redraws the true shape at every instant.  Pass `rate_func=linear` for constant speed.

    `build` must return the same structure on every frame (the same nesting and number of submobjects), because
    `become` copies it into `mob` piece by piece.  Afterwards the mobject handles of `mob` (`.axes`, `.edges`,
    indexing) are still valid and show the last frame, but plain-data handles such as `box3d(...).corners` or
    `planar_arm(...).joints` still hold the values from when `mob` was first built: recompute those.
    """
    return UpdateFromAlphaFunc(mob, lambda m, alpha: m.become(build(alpha)), **kwargs)


# ------------------------------------------------------------------------------------------------ planar arm
def planar_arm(q, lengths, base=ORIGIN, scale=1.0):
    """A planar serial arm with joint angles `q` (radians, each relative to the previous link) and link `lengths`.

    Returns a plain VGroup.  Links are light grey, joints are rings in the configuration colour, the end effector
    is a dot in the task-space colour.
    `.joints`: NumPy array of shape (n+1, 3), the joint positions in scene coordinates from base to tip
    (`.joints[0]` the base, `.joints[-1]` the end effector).  It is set here and kept current by `arm_to`; after
    moving the arm some other way (shift, scale), read positions from the drawn parts (`.rings`, `.ee`) instead.
    Other handles: `.base` (pedestal), `.links`, `.rings` (joint circles), `.ee` (end-effector dot), `.q`,
    `.lengths`.
    """
    q, lengths = np.asarray(q, float), np.asarray(lengths, float)
    xy = fk_planar(q, lengths)                     # the same forward kinematics the notebooks teach
    pts = np.asarray(base, float) + scale * np.hstack([xy, np.zeros((len(xy), 1))])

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
    rings = VGroup(*[Circle(radius=r).set_fill(BG_C, 1).set_stroke(Q_C, 4).move_to(p) for p in pts[:-1]])
    ee = Dot(pts[-1], radius=0.1 * scale, color=X_C)

    arm = VGroup(base_g, links, rings, ee)
    arm.base, arm.links, arm.rings, arm.ee = base_g, links, rings, ee
    arm.joints, arm.q, arm.lengths = pts, q, lengths
    return arm


def arm_to(arm, q, **kwargs):
    """Animation: move `arm` (from `planar_arm`) rigidly to joint angles `q`, interpolating the angles.

    A plain Transform between two arms interpolates joint positions instead, so the links stretch on the way.
    The base position and scale are read from the drawn arm when the animation is created, so an arm that was
    shifted or scaled since `planar_arm` moves in place.  `.q` and `.joints` are updated on every frame.
    """
    q0, q1 = np.asarray(arm.q, float), np.asarray(q, float)
    base = arm.rings[0].get_center()
    second = arm.rings[1] if len(arm.rings) > 1 else arm.ee
    scale = np.linalg.norm(second.get_center() - base) / arm.lengths[0]

    def update(m, alpha):
        qa = q0 + (q1 - q0) * alpha
        target = planar_arm(qa, m.lengths, base=base, scale=scale)
        m.become(target)
        m.q, m.joints = qa, target.joints

    return UpdateFromAlphaFunc(arm, update, **kwargs)


# ------------------------------------------------------------------------------------------------ 3-D frames
def proj(p3):
    """Fixed oblique projection of a 3-D point onto the screen: x' = x + 0.45 y, y' = z + 0.30 y.

    x points right, z up, and +y recedes from the viewer (drawn up and to the right), so a right-handed frame
    reads as right-handed.
    """
    x, y, z = np.asarray(p3, float)[:3]
    return np.array([x + 0.45 * y, z + 0.30 * y, 0.0])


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


def box3d(R=np.eye(3), p=ORIGIN, size=(1.6, 1.0, 0.5), color=LINK_C, stroke_width=3):
    """Wireframe box with orientation `R`, centre `p` (3-D) and edge lengths `size`, drawn through `proj`.

    The three edge lengths differ by default so that the pose of the box can be read from its outline.
    Handles: `.edges` (12 lines), `.corners` ((8, 3) array, 3-D).
    """
    half = np.asarray(size, float) / 2
    signs = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
    corners = (signs * half) @ np.asarray(R, float).T + np.asarray(p, float)
    pairs = [(i, j) for i in range(8) for j in range(i + 1, 8) if bin(i ^ j).count("1") == 1]  # differ in one sign
    edges = VGroup(*[Line(proj(corners[i]), proj(corners[j]), color=color, stroke_width=stroke_width)
                     for i, j in pairs])
    g = VGroup(edges)
    g.edges, g.corners = edges, corners
    return g


def path3d(points, color=INK, stroke_width=3):
    """Polyline through 3-D `points` (N, 3), drawn through `proj`: trails and paths of points in space."""
    path = VMobject(color=color, stroke_width=stroke_width)
    path.set_points_as_corners([proj(q) for q in np.asarray(points, float)])
    return path


def ring3d(axis, radius=1.0, p=ORIGIN, angle=TAU, start=None, color=INK, stroke_width=3, n=64):
    """Circle (or an arc of `angle` radians) of `radius` around the 3-D direction `axis` through `p`, via `proj`.

    The ring a rotation about `axis` sweeps.  It starts at the direction `start` (made perpendicular to the axis;
    any perpendicular by default) and turns by the right-hand rule, computed with `r101.geometry.exp_so3`.
    """
    axis = np.asarray(axis, float) / np.linalg.norm(axis)
    if start is None:
        start = np.cross(axis, [0, 0, 1.0]) if abs(axis[2]) < 0.9 else np.array([1.0, 0, 0])
    start = np.asarray(start, float) - (np.asarray(start, float) @ axis) * axis
    start = radius * start / np.linalg.norm(start)
    return path3d([np.asarray(p, float) + exp_so3(t * axis) @ start for t in np.linspace(0, angle, n + 1)],
                  color=color, stroke_width=stroke_width)


# ------------------------------------------------------------------------------------------------ matrices
class NumMatrix(VGroup):
    """A matrix of numbers between square brackets whose entries can change.  Build it with `num_matrix(...)`.

    Everything is looked up from the group's own submobjects, so `.copy()` gives an independent matrix and the
    matrix can be shifted, scaled and animated freely.  Its bounding box is exactly what is drawn (brackets and
    numbers), for column and row vectors too, so `next_to` and `arrange` leave the gap you ask for.
    Handles: `.entries[i][j]` (DecimalNumber), `.columns[j]`, `.brackets`, `.slots` (the fixed centre of each cell).
    """

    def __init__(self, values, places=2, size=36, colors=None, cell=None):
        super().__init__()
        values = np.atleast_2d(np.asarray(values, float))
        self.n_rows, self.n_cols = values.shape
        self.places = places
        rows, cols = values.shape
        w, h = cell if cell is not None else ((1.55 + 0.42 * places) * size / 48, 1.0 * size / 48)
        slots = VGroup(*[VectorizedPoint([(j - (cols - 1) / 2) * w, ((rows - 1) / 2 - i) * h, 0])
                         for i in range(rows) for j in range(cols)])
        numbers = VGroup(*[DecimalNumber(0, num_decimal_places=places, font_size=size,
                                         color=INK if colors is None else colors[j])
                           for i in range(rows) for j in range(cols)])
        half_w, half_h, tick = cols * w / 2, rows * h / 2 + 0.08, 0.18
        left = VMobject(color=INK, stroke_width=3).set_points_as_corners(
            [[-half_w + tick, half_h, 0], [-half_w, half_h, 0], [-half_w, -half_h, 0], [-half_w + tick, -half_h, 0]])
        right = left.copy().rotate(PI, about_point=ORIGIN)
        self._pad = 2 * 0.08 / h        # the brackets overshoot the rows by this fraction of a cell height, at any scale
        self.add(slots, numbers, VGroup(left, right))
        self.set_values(values)

    slots = property(lambda self: self[0])
    brackets = property(lambda self: self[2])

    @property
    def entries(self):
        return [[self[1][i * self.n_cols + j] for j in range(self.n_cols)] for i in range(self.n_rows)]

    @property
    def columns(self):
        return [VGroup(*[self[1][i * self.n_cols + j] for i in range(self.n_rows)]) for j in range(self.n_cols)]

    @property
    def cell(self):
        """(width, height) of one cell as currently drawn, measured from the brackets (it follows a scaled matrix)."""
        left, right = self[2]
        return ((right.get_right()[0] - left.get_left()[0]) / self.n_cols, left.height / (self.n_rows + self._pad))

    def set_values(self, M):
        """Rewrite every entry from the array `M`; each number stays centred in its cell.  Returns self."""
        M = np.round(np.atleast_2d(np.asarray(M, float)), self.places) + 0.0     # + 0.0: never show "-0.00"
        for k, number in enumerate(self[1]):
            number.set_value(M[k // self.n_cols, k % self.n_cols]).move_to(self[0][k])
        return self

    def block(self, rows, cols, buff=None, color=None, stroke_width=2, **style):
        """A rectangle around the cells in `rows` x `cols` (two ranges or lists of indices), not added to the matrix.

        It is sized from the cells, never from the digits they show at the moment, so it stays right when the
        entries change (a minus sign widens a number).  Use this, not `SurroundingRectangle`, to box part of a
        matrix.  By default the rectangle is drawn 0.12 of a cell height inside the cells' outline.  That keeps it
        the same distance clear of the brackets' verticals, leaves twice that between two neighbouring blocks, and
        (with the default cell size) still clears the widest two-decimal entry; at size 44 the margin is 0.11
        units, about 10 pixels in a 1280-pixel frame.  Pass `buff` to change it: 0 is the cells' exact outline,
        a positive value grows the rectangle.
        """
        rows, cols = list(rows), list(cols)
        w, h = self.cell
        buff = -0.12 * h if buff is None else buff
        first = self[0][min(rows) * self.n_cols + min(cols)].get_center()
        last = self[0][max(rows) * self.n_cols + max(cols)].get_center()
        rect = Rectangle(width=(max(cols) - min(cols) + 1) * w + 2 * buff, height=(max(rows) - min(rows) + 1) * h + 2 * buff,
                         color=INK if color is None else color, stroke_width=stroke_width, **style)
        return rect.move_to((first + last) / 2)


def num_matrix(values, places=2, size=36, colors=None, cell=None):
    """A `NumMatrix`: numbers between square brackets that can change in place with `.set_values(M)`.

    `values` is (rows, cols).  `colors` gives one colour per column (for a rotation matrix pass `AXIS_COLORS`, so
    each column matches the axis it describes).  `cell` is the (width, height) of one cell, chosen from the font
    size by default; with two decimals a cell must be about 1.4 wide at size 36 to hold "-0.57".
    As an updater target: `m.add_updater(lambda m: m.set_values(rot2(t.get_value())))`.  To box some of its cells
    use `m.block(rows, cols)`.  Handles: `.entries[i][j]`, `.columns[j]`, `.brackets`, `.slots`.
    """
    return NumMatrix(values, places=places, size=size, colors=colors, cell=cell)
