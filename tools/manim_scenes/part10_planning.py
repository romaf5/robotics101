"""Part 10 - motion planning.

Hook: a tracking controller follows the steady motion straight through an obstacle, and MPPI's variations of its
      plan cannot tell whether a route exists at all; which motion should be commanded?  Choosing it is planning,
      and the room dims: planning stops looking at it.
Act 1: the arm's two joint angles as the axes of a second picture, in which the whole arm is one point.
Act 2: every posture is tested for collision, and the two discs become two curved stripes: configuration space.
Act 3: the picture as a grid: Dijkstra's flood, A* heading for the goal, and the arm replaying the path.
Act 4: why grids die: the number of cells for 2, 3 and 7 joints.
Act 5: sampling instead: an RRT growing step by step, then RRT* on the same random points, with one rewiring
       shown step by step and each stage of the tree drawn with the parents it had at that stage.
Act 6: shortcut the path and let the arm replay it.

Everything drawn is computed by r101.planning when the scene renders: the stripes, the searches, the trees, the
paths.  The facts that the narration states in words are asserted below.
"""
from style import *
from r101.planning import (arm_collides, cspace_grid, astar, edge_free, path_length, rrt, rrt_connect, rrt_star,
                           shortcut)

# ---- the problem: the two-link arm, two discs, a start and a goal (the notebook's scene)
LENGTHS = [1.0, 0.8]
OBSTACLES = np.array([[1.2, 0.9, 0.30], [-0.9, 1.2, 0.25]])          # discs: centre x, centre y, radius
Q_START, Q_GOAL = np.array([-0.5, 0.5]), np.array([2.8, -0.8])
DISC_C = [EMPH, interpolate_color(EMPH, BG_C, 0.4)]                 # each disc and its stripe: two shades, light and deep


def is_free(q):
    return not arm_collides(q, LENGTHS, OBSTACLES)


def sample(rng):
    return rng.uniform(-np.pi, np.pi, 2)


assert is_free(Q_START) and is_free(Q_GOAL) and not edge_free(Q_START, Q_GOAL, is_free)   # "runs straight through an obstacle"

# ---- Act 1: two moves that change one joint each, both through free postures
Q_SHOULDER, Q_ELBOW = np.array([-1.7, 0.5]), np.array([-1.7, 1.9])
assert edge_free(Q_START, Q_SHOULDER, is_free) and edge_free(Q_SHOULDER, Q_ELBOW, is_free) and edge_free(Q_ELBOW, Q_START, is_free)

# ---- Act 2: the configuration space on a grid, one map per disc
N = 120                                                             # cells per joint: 3 degrees each
BLOBS = [cspace_grid(LENGTHS, OBSTACLES[k:k + 1], n=N) for k in range(2)]
OCCUPIED = BLOBS[0] | BLOBS[1]
ANGLES = -np.pi + 2 * np.pi * np.arange(N) / N


def stripe_line(blob):
    """Configurations down the middle of one stripe: for each q1 column the stripe covers, its middle q2."""
    return np.array([[ANGLES[i], ANGLES[int(np.median(np.flatnonzero(blob[i])))]] for i in range(N) if blob[i].any()])


STRIPES = [stripe_line(b) for b in BLOBS]
for k, line in enumerate(STRIPES):                                  # "the arm stays pressed against the same disc"
    assert all(arm_collides(q, LENGTHS, OBSTACLES[k:k + 1]) for q in line)
    assert not any(arm_collides(q, LENGTHS, OBSTACLES[1 - k:2 - k]) for q in line)
PROBES = [np.array([-2.0, -1.2]), STRIPES[0][len(STRIPES[0]) // 2], np.array([1.2, 1.9]), STRIPES[1][len(STRIPES[1]) // 3]]
assert [is_free(q) for q in PROBES] == [True, False, True, False]

# ---- Act 3: Dijkstra and A* on the grid
CELL = 2 * np.pi / N


def to_cell(q):
    return tuple(int(c) for c in np.round((np.asarray(q) + np.pi) / CELL).astype(int) % N)


def to_q(cells):
    return -np.pi + CELL * np.asarray(cells, dtype=float)


_, DIJKSTRA = astar(OCCUPIED, to_cell(Q_START), to_cell(Q_GOAL), weight=0.0)
ASTAR_CELLS, ASTAR = astar(OCCUPIED, to_cell(Q_START), to_cell(Q_GOAL))
ASTAR_PATH = to_q(ASTAR_CELLS)
assert np.isclose(DIJKSTRA["cost"], ASTAR["cost"])                           # "a path of the same length"
assert len(ASTAR["expanded"]) < len(DIJKSTRA["expanded"]) / 3                # "far fewer cells"
assert all(is_free(q) for q in ASTAR_PATH)                                   # "this time it touches nothing"

# ---- Act 4: cells in a grid at 3 degrees per joint
CELLS = {d: N ** d for d in (2, 3, 7)}
assert 13_500 < CELLS[2] < 14_500 and 1.6e6 < CELLS[3] < 2e6 and 1e14 < CELLS[7] < 1e15   # 14 thousand; almost 2 million; hundreds of trillions

# ---- Act 5: an RRT, its first steps, and RRT* on the same random numbers
STEP = 0.3
RRT_PATH, RRT = rrt(Q_START, Q_GOAL, sample, is_free, STEP, 5000, np.random.default_rng(0))
assert RRT_PATH is not None


def recover_steps(count):
    """(random point, nearest node, new node, index of the new node) for the first `count` node-adding iterations
    whose target was a random point (not the goal)."""
    steps, previous_nodes, previous_drawn = [], 1, 0
    for budget in range(1, 80):
        drawn = []

        def recording(rng):
            drawn.append(sample(rng))
            return drawn[-1]

        _, info = rrt(Q_START, Q_GOAL, recording, is_free, STEP, budget, np.random.default_rng(0))
        added, sampled = len(info["nodes"]) > previous_nodes, len(drawn) > previous_drawn
        if added and sampled:
            k = len(info["nodes"]) - 1
            steps.append((drawn[-1].copy(), info["nodes"][info["parent"][k]].copy(), info["nodes"][k].copy(), k))
            if len(steps) == count:
                return steps
        previous_nodes, previous_drawn = len(info["nodes"]), len(drawn)
    raise RuntimeError("the RRT's first steps could not be recovered")


DEMO_STEPS = recover_steps(3)
for point, near, new, k in DEMO_STEPS:                              # they are steps of the tree that is shown
    assert np.allclose(RRT["nodes"][k], new) and np.allclose(RRT["nodes"][RRT["parent"][k]], near)
    assert np.linalg.norm(new - near) <= STEP + 1e-9 and np.linalg.norm(point - new) < np.linalg.norm(point - near)

def star_at(iters):
    """RRT* on the RRT's random numbers, stopped after `iters` iterations: (path or None, info).  A run with a
    smaller budget repeats the first iterations of a longer one exactly (the same draws from the same seed), so
    its `parent` array is the tree as it was at that iteration, before any later rewiring."""
    return rrt_star(Q_START, Q_GOAL, sample, is_free, STEP, iters, np.random.default_rng(0), radius=0.8)


STAR_ITERS = RRT["iters"]                                           # RRT* stopped where the RRT stopped
STAR_PATH, STAR = star_at(STAR_ITERS)
assert np.isfinite(STAR["best_cost"][-1]) and not np.isfinite(STAR["best_cost"][-2])   # its first path, at that iteration
assert len(STAR["nodes"]) == len(RRT["nodes"]) and np.allclose(RRT["nodes"], STAR["nodes"])  # "the same random points"
assert path_length(STAR_PATH) < 0.8 * path_length(RRT_PATH)                   # "a shorter path"


def route(info, j):
    """The tree's route from node j back to the start, as configurations."""
    walk = [j]
    while info["parent"][walk[-1]] >= 0:
        walk.append(info["parent"][walk[-1]])
    return info["nodes"][walk]


# One rewiring, shown step by step: at iteration REWIRE_AT the new node becomes the parent of one older node.
REWIRE_AT = 142
_, BEFORE = star_at(REWIRE_AT - 1)
_, AFTER = star_at(REWIRE_AT)
NEW = len(BEFORE["nodes"])                                          # the index of the node added at REWIRE_AT
assert len(AFTER["nodes"]) == NEW + 1
REWIRED = np.flatnonzero(AFTER["parent"][:NEW] != BEFORE["parent"])
assert len(REWIRED) == 1                                            # exactly one branch changes parent
J = int(REWIRED[0])
assert AFTER["parent"][J] == NEW and AFTER["cost"][J] < BEFORE["cost"][J] - 0.05    # "rewired through it", "shorter"
for info in (BEFORE, AFTER):
    assert np.isclose(path_length(route(info, J)), info["cost"][J])

# The tree as it was at each shown iteration, its parents included: before the rewiring, and after it.
EARLY = [star_at(k)[1] for k in np.unique(np.linspace(1, REWIRE_AT - 1, 24).astype(int))]
LATE = [star_at(k)[1] for k in np.unique(np.linspace(REWIRE_AT, STAR_ITERS, 40).astype(int))]
assert np.array_equal(LATE[-1]["parent"], STAR["parent"])



def then_hold(run_time, hold):
    """Keywords for play(): the animations take `run_time` seconds, then the picture holds still for `hold` seconds,
    all in one animation.  Each separate play or wait starts the video file afresh with a full key frame, which
    costs 0.1 to 0.2 MB while the dense trees of the RRT* act are on screen; this keeps the act under the size limit."""
    total = run_time + max(hold, 0.0)
    return dict(run_time=total, rate_func=lambda t: smooth(min(1.0, t * total / run_time)))

# ---- Act 6: RRT-Connect, then shortcutting
RAW_PATH, _ = rrt_connect(Q_START, Q_GOAL, sample, is_free, STEP, 5000, np.random.default_rng(0))
SHORT_PATH = shortcut(RAW_PATH, is_free, 200, np.random.default_rng(0))
assert len(SHORT_PATH) < len(RAW_PATH) and path_length(SHORT_PATH) < path_length(RAW_PATH)
assert all(edge_free(a, b, is_free) for a, b in zip(SHORT_PATH, SHORT_PATH[1:]))


def along(path, s):
    """The configuration a fraction s (0 to 1) of the way along a polyline path (m, 2), by length."""
    path = np.asarray(path, dtype=float)
    lengths = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
    return np.array([np.interp(s * lengths[-1], lengths, path[:, k]) for k in range(path.shape[1])])


def rgba(color, alpha):
    """A colour as four bytes."""
    return np.array([*(255 * color_to_rgb(color)).astype(int), alpha], dtype=np.uint8)


def set_pixels(image, pixels):
    """Replace what an ImageMobject shows (and the alpha channel its fades start from)."""
    image.pixel_array = pixels
    image.orig_alpha_pixel_array = pixels[:, :, 3].copy()
    return image


def on_screen(grid):
    """A grid indexed [i, j] = (q1, q2) as image rows and columns: q1 to the right, q2 up."""
    return np.ascontiguousarray(np.swapaxes(grid, 0, 1)[::-1])


def segments(pairs, color, stroke_width):
    """Many separate line segments as one mobject (the branches of a tree)."""
    mob = VMobject(color=color, stroke_width=stroke_width)
    for a, b in pairs:
        mob.start_new_path(a)
        mob.add_line_to(b)
    return mob


class CSpace:
    """The square picture of the two joint angles, drawn at `centre` with the given `side` (scene units)."""

    def __init__(self, centre, side=4.6):
        self.centre, self.side = np.array(centre, dtype=float), side
        self.frame = Square(side_length=side, color=MUTED, stroke_width=2).move_to(self.centre)

    def at(self, q):
        """Screen position of the configuration q."""
        return self.centre + self.side / (2 * np.pi) * np.array([q[0], q[1], 0.0])

    def image(self, pixels):
        """An image of an (N, N, 4) pixel array (already in screen orientation), laid over the square."""
        im = ImageMobject(pixels)
        im.set_resampling_algorithm(RESAMPLING_ALGORITHMS["nearest"])
        im.scale_to_fit_height(self.side)
        half_cell = self.side / (2 * N)                 # cell i is centred on its angle, so the image sits half a cell low and left
        return im.move_to(self.centre - np.array([half_cell, half_cell, 0.0]))

    def stripes(self, upto=N):
        """Pixels of the two stripes, for the q1 columns before `upto`."""
        pixels = np.zeros((N, N, 4), dtype=np.uint8)
        for blob, colour in zip(BLOBS, DISC_C):
            pixels[on_screen(blob)] = rgba(colour, 255)
        pixels[:, upto:] = 0
        return pixels

    def axes_labels(self):
        q1 = MathTex("q_1", font_size=40, color=Q_C).next_to(self.frame, DOWN, buff=0.2)
        q2 = MathTex("q_2", font_size=40, color=Q_C).next_to(self.frame, LEFT, buff=0.2)
        return VGroup(q1, q2)

    def polyline(self, path, color=Q_C, stroke_width=5):
        return VMobject(color=color, stroke_width=stroke_width).set_points_as_corners([self.at(q) for q in path])

    def tree(self, info, upto=None, color=MUTED, stroke_width=1.6):
        nodes, parent = info["nodes"], info["parent"]
        upto = len(nodes) if upto is None else upto
        return segments([(self.at(nodes[k]), self.at(nodes[parent[k]])) for k in range(1, upto)], color, stroke_width)


BASE, SCALE = np.array([-3.7, -0.9, 0.0]), 1.3          # the arm's base on screen, and scene units per metre
RIGHT_PANEL, LEFT_PANEL = (3.4, -0.3, 0.0), (-3.4, -0.3, 0.0)


def room_point(xy):
    return BASE + SCALE * np.array([xy[0], xy[1], 0.0])


def discs():
    return VGroup(*[Circle(radius=SCALE * r).set_fill(c, 0.85).set_stroke(c, 2).move_to(room_point((cx, cy)))
                    for (cx, cy, r), c in zip(OBSTACLES, DISC_C)])


def touched(q):
    """The index of the first disc the arm at q touches, or None."""
    return next((k for k in range(len(OBSTACLES)) if arm_collides(q, LENGTHS, OBSTACLES[k:k + 1])), None)


def arm(q, opacity=1.0):
    """The arm at q; its links take the colour of the disc it touches while it touches one."""
    a = planar_arm(q, LENGTHS, base=BASE, scale=SCALE)
    k = touched(q)
    if k is not None:
        a.links.set_color(DISC_C[k])
    return a.set_opacity(opacity) if opacity < 1 else a


def angle_marks(q):
    """The two joint angles drawn on the arm: q1 from the x axis, q2 from the line of link 1."""
    shoulder, elbow, _ = arm(q).joints
    reference = DashedLine(shoulder, shoulder + 1.0 * RIGHT, color=MUTED, stroke_width=2, dash_length=0.08)
    extension = DashedLine(elbow, elbow + 0.9 * np.array([np.cos(q[0]), np.sin(q[0]), 0]), color=MUTED, stroke_width=2,
                           dash_length=0.08)
    arc1 = Arc(radius=0.55, start_angle=0, angle=q[0] or 1e-3, arc_center=shoulder, color=Q_C, stroke_width=4)
    arc2 = Arc(radius=0.45, start_angle=q[0], angle=q[1] or 1e-3, arc_center=elbow, color=Q_C, stroke_width=4)
    # Each name sits beside the dashed line its angle is measured from, on the side away from the link, so that it
    # touches neither line however small the angle is.
    def beside(vertex, direction, angle):
        along_line = np.array([np.cos(direction), np.sin(direction), 0.0])
        away = np.array([-along_line[1], along_line[0], 0.0]) * (-1.0 if angle >= 0 else 1.0)
        return vertex + 0.72 * along_line + 0.3 * away

    name1 = MathTex("q_1", font_size=36, color=Q_C).move_to(beside(shoulder, 0.0, q[0]))
    name2 = MathTex("q_2", font_size=36, color=Q_C).move_to(beside(elbow, q[0], q[1]))
    return VGroup(reference, extension, arc1, arc2, name1, name2)


class Part10(R101Scene):
    def construct(self):
        title_card(self, 10)
        self.hook()
        self.point()
        self.stripes()
        self.grid()
        self.grids_die()
        self.tree()
        self.rewire()
        self.replay()
        end_act(self)
        with self.say("Plan in configuration space, where the whole robot is a point. And when that space is too big "
                      "for a grid, sample it.") as tr:
            takeaway(self, "Plan in configuration space. Too big for a grid? Sample it.", keep=[self.header],
                     hold=max(2.0, tr.duration - 1.2))
        with self.say("Planning fills the plan box of the loop: it is what you add when something is in the way. "
                      "But every planner here was told exactly where the robot is. Next: how a robot finds that out."):
            loop_outro(self, 10)

    # ------------------------------------------------------------------------------------- shared pieces
    def room(self):
        """The discs, the arm at the start, faint arms at the start and the goal (so that each name keeps naming a
        posture once the arm has moved away) and the two names; stored on self."""
        self.discs, self.arm = discs(), arm(Q_START)
        self.start_ghost, self.ghost = arm(Q_START, opacity=0.3), arm(Q_GOAL, opacity=0.3)
        start_name = label("start", size=28, color=INK).next_to(self.start_ghost.ee, DOWN, buff=0.25)
        goal_name = label("goal", size=28, color=INK).next_to(self.ghost.ee, LEFT, buff=0.3)
        self.names = VGroup(start_name, goal_name)
        return VGroup(self.discs, self.start_ghost, self.ghost, self.arm, self.names)

    def move(self, q_of, run_time, cs=None, dot=None, trail=None, marks=None, rate_func=smooth):
        """Play the arm (and, when given, its point, the point's trail and the angle marks) along q_of(alpha)."""
        anims = [rebuild(self.arm, lambda al: arm(q_of(al)), rate_func=rate_func)]
        if dot is not None:
            anims.append(rebuild(dot, lambda al: Dot(cs.at(q_of(al)), radius=0.11, color=Q_C), rate_func=rate_func))
        if trail is not None:
            ts = np.linspace(0, 1, 120)
            anims.append(rebuild(trail, lambda al: cs.polyline([q_of(t) for t in ts[ts <= max(rate_func(al), 0.01)]]),
                                 rate_func=linear))
        if marks is not None:
            anims.append(rebuild(marks, lambda al: angle_marks(q_of(al)), rate_func=rate_func))
        self.play(*anims, run_time=run_time)

    def panel(self, centre=RIGHT_PANEL, stripes=True):
        """A configuration-space square with its axis names, and optionally the stripes."""
        cs = CSpace(centre)
        parts = Group(cs.frame, cs.axes_labels())
        if stripes:
            parts.add(cs.image(cs.stripes()))
        return cs, parts

    def ends(self, cs):
        """The start and goal points of a configuration-space square, with their names."""
        start, goal = Dot(cs.at(Q_START), radius=0.11, color=Q_C), Dot(cs.at(Q_GOAL), radius=0.11, color=INK)
        names = VGroup(label("start", size=26, color=INK).next_to(start, LEFT, buff=0.15),
                       label("goal", size=26, color=INK).next_to(cs.frame, RIGHT, buff=0.12).set_y(goal.get_y()))
        return VGroup(start, goal, names)

    # ------------------------------------------------------------------------------------- hook
    def hook(self):
        room = self.room()
        room.shift(3.7 * RIGHT)                                 # centred for the hook
        shift = np.array([3.7, 0, 0])
        with self.say("This arm has to move from here, to here. A tracking controller follows any path, even through "
                      "an obstacle. MPPI varied its plan to get round one obstacle, but cannot tell if a cluttered "
                      "room has a route at all.") as tr:
            self.play(FadeIn(self.discs), FadeIn(self.start_ghost), FadeIn(self.arm), FadeIn(self.names[0]), run_time=1.2)
            self.play(FadeIn(self.ghost), FadeIn(self.names[1]), run_time=1.0)
            # the steady motion, from "A tracking controller" to "MPPI", through one disc and then the other; the
            # discs are lit on "a cluttered room"
            self.wait(max(0.1, tr.get_remaining_duration() - 11.1))
            self.play(rebuild(self.arm, lambda al: arm(Q_START + al * (Q_GOAL - Q_START)).shift(shift), rate_func=linear),
                      run_time=5.0)
            self.wait(max(0.1, tr.get_remaining_duration() - 2.9))
            self.play(Indicate(self.discs, color=EMPH, scale_factor=1.15), run_time=1.2)
        question = T("Which motion should we command?", size=44, color=LIT_C).move_to([0, 3.0, 0])
        named = VGroup(T("choosing it:", size=36), T("planning", size=36, color=EMPH)).arrange(RIGHT, buff=0.2)
        named.move_to([0, 2.15, 0])
        rest_of_room = VGroup(self.discs, self.start_ghost, self.ghost, self.names)      # all but the arm
        with self.say("So which motion should we command? Choosing it is called planning. And the idea that makes "
                      "planning possible is to stop looking at the room.") as tr:
            self.play(rebuild(self.arm, lambda al: arm(Q_GOAL + al * (Q_START - Q_GOAL)).shift(shift)), Write(question),
                      run_time=2.2)
            self.wait(0.4)
            self.play(FadeIn(named, shift=0.2 * UP), run_time=0.8)                    # on "called planning"
            # the room dims under "the idea that makes planning possible is to stop looking at the room", leaving
            # the arm that the next act turns into a point
            self.wait(max(0.1, tr.get_remaining_duration() - 3.6))
            self.play(rest_of_room.animate.set_opacity(0.15), run_time=3.3)
            self.wait(max(0.1, tr.get_remaining_duration() - 0.3))
        end_act(self)

    # ------------------------------------------------------------------------------------- act 1: the arm is a point
    def point(self):
        room = self.room()
        cs, panel = self.panel(stripes=False)
        room_name = label("the room", size=30, color=INK).move_to([BASE[0], 2.45, 0])
        cs_name = label("the two joint angles", size=30, color=INK).move_to([RIGHT_PANEL[0], 2.45, 0])
        marks = angle_marks(Q_START)
        dot = Dot(cs.at(Q_START), radius=0.11, color=Q_C)
        with self.say("The posture of this arm is fixed by two numbers: the shoulder angle, and the elbow angle. So "
                      "draw a second picture, with those two angles as its axes. In that picture, the whole arm is "
                      "a single point.") as tr:
            self.play(FadeIn(self.arm), FadeIn(room_name), run_time=1.0)
            self.play(Create(marks[0]), Create(marks[2]), FadeIn(marks[4]), run_time=1.3)
            self.play(Create(marks[1]), Create(marks[3]), FadeIn(marks[5]), run_time=1.3)
            self.wait(max(0.1, tr.get_remaining_duration() - 6.5))
            self.play(FadeIn(panel), FadeIn(cs_name), run_time=1.5)
            self.wait(max(0.1, tr.get_remaining_duration() - 2.6))
            self.play(TransformFromCopy(self.arm.links, dot), run_time=1.6)
            self.play(Indicate(dot, color=INK, scale_factor=1.6), run_time=1.0)
        with self.say("Move the arm, and the point moves. Turn only the shoulder, and it slides sideways. Bend only "
                      "the elbow, and it slides up.") as tr:
            self.wait(1.6)
            self.move(lambda al: Q_START + al * (Q_SHOULDER - Q_START), 2.6, cs, dot, marks=marks)
            self.wait(max(0.1, tr.get_remaining_duration() - 3.0))
            self.move(lambda al: Q_SHOULDER + al * (Q_ELBOW - Q_SHOULDER), 2.6, cs, dot, marks=marks)
        self.move(lambda al: Q_ELBOW + al * (Q_START - Q_ELBOW), 1.2, cs, dot, marks=marks)
        end_act(self)

    # ------------------------------------------------------------------------------------- act 2: the stripes
    def stripes(self):
        room = self.room()
        cs, panel = self.panel(stripes=False)
        room_name = label("the room", size=30, color=INK).move_to([BASE[0], 2.45, 0])
        cs_name = label("the two joint angles", size=30, color=INK).move_to([RIGHT_PANEL[0], 2.45, 0])
        dot = Dot(cs.at(Q_START), radius=0.11, color=Q_C)
        self.play(*[FadeIn(m) for m in (self.arm, panel, room_name, cs_name, dot)], run_time=0.8)
        marks = VGroup()

        def probe(k, run_time):
            """Jump the arm to PROBES[k] and mark its point: filled in the colour of the disc the arm touches, if any."""
            q, q_from = PROBES[k], (PROBES[k - 1] if k else Q_START)
            self.move(lambda al: q_from + al * (q - q_from), run_time, cs, dot)
            hit = touched(q)
            mark = Square(side_length=0.2).move_to(cs.at(q))
            if hit is None:
                mark.set_fill(BG_C, 1).set_stroke(MUTED, 2)
            else:
                mark.set_fill(DISC_C[hit], 1).set_stroke(DISC_C[hit], 2)
            marks.add(mark)
            self.play(FadeIn(mark, scale=2.5),
                      *([Indicate(self.discs[hit], color=DISC_C[hit], scale_factor=1.1)] if hit is not None else []),
                      run_time=0.7)

        with self.say("Now bring in the obstacles. Take any point, put the arm in that posture, and ask one question: "
                      "does the arm touch something? If it does, colour the point in.") as tr:
            self.play(FadeIn(self.discs), run_time=1.0)
            self.wait(1.0)
            probe(0, 1.6)
            self.wait(max(0.1, tr.get_remaining_duration() - 4.6))
            probe(1, 1.6)
            self.wait(max(0.1, tr.get_remaining_duration() - 0.2))
        image = cs.image(cs.stripes(0))

        def sweep(al):                                           # q1 crosses the picture once while the elbow swings
            return np.array([-np.pi + 2 * np.pi * al, 0.97 * np.pi * np.sin(2 * np.pi * 9 * al)])

        with self.say("Then ask the same question for every point of the picture.") as tr:
            probe(2, 0.8)
            probe(3, 0.8)
            q_from = PROBES[3]
            self.move(lambda al: q_from + al * (sweep(0) - q_from), 0.7, cs, dot)
            self.add(image)
            self.bring_to_front(dot)
            self.play(rebuild(self.arm, lambda al: arm(sweep(al)), rate_func=linear),
                      rebuild(dot, lambda al: Dot(cs.at(sweep(al)), radius=0.11, color=Q_C), rate_func=linear),
                      UpdateFromAlphaFunc(image, lambda m, al: set_pixels(m, cs.stripes(int(al * N))), rate_func=linear),
                      FadeOut(marks), run_time=max(6.0, tr.get_remaining_duration() + 3.5))
            set_pixels(image, cs.stripes())

        def slide(k, run_time):
            line, q_from = STRIPES[k], sweep(1.0) if k == 0 else STRIPES[0][-1]
            self.move(lambda al: q_from + al * (line[0] - q_from), 0.8, cs, dot)
            self.move(lambda al: along(line, al), run_time, cs, dot)

        with self.say("The two round obstacles have become two curved stripes. A stripe is not an obstacle. It is "
                      "every posture in which the arm touches one. Slide the point along a stripe, and the arm stays "
                      "pressed against the same disc.") as tr:
            self.play(Indicate(self.discs, color=EMPH, scale_factor=1.12), run_time=1.5)
            self.play(Circumscribe(cs.frame, color=EMPH, buff=0.05), run_time=1.8)
            self.wait(max(0.1, tr.get_remaining_duration() - 8.6))
            slide(0, 3.4)
            slide(1, 3.4)
        ends = self.ends(cs)
        name = T("configuration space", size=36, color=EMPH).move_to(cs_name)
        line = DashedLine(cs.at(Q_START), cs.at(Q_GOAL), color=INK, stroke_width=3, dash_length=0.12)
        q_from = STRIPES[1][-1]
        with self.say("This picture is called configuration space. In it, planning is easy to state: take a point "
                      "from the start to the goal without crossing a stripe. The steady motion was this straight "
                      "line, and it crosses.") as tr:
            self.play(FadeOut(cs_name), run_time=0.5)          # one title after the other: they would overprint
            self.play(Write(name), run_time=0.8)
            self.move(lambda al: q_from + al * (Q_START - q_from), 1.4, cs, dot)
            self.play(FadeIn(ends), FadeIn(self.ghost), run_time=1.2)
            self.wait(max(0.1, tr.get_remaining_duration() - 5.2))
            self.play(Create(line), run_time=1.0)
            self.move(lambda al: Q_START + al * (Q_GOAL - Q_START), 3.6, cs, dot, rate_func=linear)
        self.wait(0.6)
        end_act(self)

    # ------------------------------------------------------------------------------------- act 3: grid search
    def flood(self, cs, info, alpha):
        """An image of the cells a search expanded, to be revealed in order, and the reveal function."""
        order = np.array(info["expanded"])
        rank = np.full((N, N), np.iinfo(np.int64).max)
        rank[order[:, 0], order[:, 1]] = np.arange(len(order))
        rank = on_screen(rank)
        image = cs.image(np.zeros((N, N, 4), dtype=np.uint8))

        def reveal(m, al):
            pixels = np.zeros((N, N, 4), dtype=np.uint8)
            pixels[rank < al * len(order)] = rgba(Q_C, alpha)
            return set_pixels(m, pixels)

        return image, reveal, len(order)

    def grid(self):
        room = self.room()
        cs, panel = self.panel()
        ends = self.ends(cs)
        self.play(FadeIn(room), FadeIn(panel), FadeIn(ends), run_time=1.0)

        def counter(name, y):
            row = VGroup(T(name, size=30), Integer(0, font_size=40, color=Q_C), T("cells", size=30, color=MUTED))
            row.arrange(RIGHT, buff=0.25).move_to([RIGHT_PANEL[0], y, 0])
            return row

        def run(row, info, alpha, run_time):
            image, reveal, total = self.flood(cs, info, alpha)
            self.add(image)
            self.bring_to_front(ends)
            self.play(UpdateFromAlphaFunc(image, reveal, rate_func=linear),
                      UpdateFromAlphaFunc(row[1], lambda m, al: m.set_value(int(al * total)).next_to(row[0], RIGHT, buff=0.25),
                                          rate_func=linear), run_time=run_time)
            row[2].next_to(row[1], RIGHT, buff=0.25)
            return image

        rows = [counter("Dijkstra:", 3.1), counter("A*:", 2.5)]
        for row, total, y in zip(rows, [len(DIJKSTRA["expanded"]), len(ASTAR["expanded"])], [3.1, 2.5]):
            row[1].set_value(total)                             # lay the row out for the widest value it will show
            row.arrange(RIGHT, buff=0.25).move_to([RIGHT_PANEL[0], y, 0])
            row[1].set_value(0).next_to(row[0], RIGHT, buff=0.25)
        with self.say("The picture is a grid of cells, so it can be searched. Dijkstra's algorithm floods outwards "
                      "from the start in every direction, until the flood reaches the goal.") as tr:
            self.wait(1.5)
            self.play(FadeIn(rows[0][0]), FadeIn(rows[0][1]), run_time=0.6)
            wide = run(rows[0], DIJKSTRA, 150, max(4.0, tr.get_remaining_duration() - 0.6))
            self.play(FadeIn(rows[0][2]), run_time=0.4)
        path = cs.polyline(ASTAR_PATH, color=INK, stroke_width=5)
        with self.say("A* adds a compass: an estimate of the distance still to go. It heads for the goal first, "
                      "and finds a path of the same length after visiting far fewer cells.") as tr:
            self.play(wide.animate.set_opacity(0.3), FadeIn(rows[1][0]), FadeIn(rows[1][1]), run_time=1.0)
            arrow = Arrow(cs.at(Q_START), cs.at(Q_START) + 1.1 * normalize(cs.at(Q_GOAL) - cs.at(Q_START)), buff=0.15,
                          color=INK, stroke_width=5, tip_length=0.22)
            self.play(GrowArrow(arrow), run_time=1.0)
            self.wait(max(0.1, tr.get_remaining_duration() - 7.5))
            self.play(FadeOut(arrow), run_time=0.4)
            run(rows[1], ASTAR, 220, 3.2)
            self.play(FadeIn(rows[1][2]), Create(path), run_time=1.4)
            self.bring_to_front(ends)
            self.play(Indicate(rows[1][1], color=INK, scale_factor=1.3), run_time=1.2)
        dot = Dot(cs.at(Q_START), radius=0.11, color=Q_C)
        with self.say("Every point of that path is a posture, so the arm can simply replay it. And this time, it "
                      "touches nothing.") as tr:
            self.add(dot)
            self.move(lambda al: along(ASTAR_PATH, al), max(5.0, tr.get_remaining_duration() - 0.3), cs, dot)
        self.wait(0.6)
        end_act(self)

    # ------------------------------------------------------------------------------------- act 4: why grids die
    def grids_die(self):
        def count(d):
            cells = CELLS[d]
            if cells < 1e7:
                return T(f"{cells:,}", size=44, color=Q_C)
            exponent = int(np.floor(np.log10(cells)))
            return MathTex(rf"{cells / 10 ** exponent:.1f} \times 10^{{{exponent}}}", font_size=56, color=Q_C)

        head = T(f"a grid at {360 // N}° per cell:  {N} cells per joint", size=34).move_to([0, 2.4, 0])
        rows = VGroup(*[VGroup(T(f"{d} joints", size=40), MathTex(rf"{N}^{{{d}}} =", font_size=52), count(d), T("cells", size=34, color=MUTED))
                        for d in CELLS])
        for k, row in enumerate(rows):
            row[0].move_to([-2.3, 1.0 - 1.3 * k, 0], aligned_edge=RIGHT)
            row[1].move_to([-0.2, 1.0 - 1.3 * k, 0], aligned_edge=RIGHT)
            row[2].next_to(row[1], RIGHT, buff=0.3)
            row[3].next_to(row[2], RIGHT, buff=0.3).set_y(row[0].get_y())
        verdict = T("too many to fill in", size=40, color=EMPH).next_to(rows, DOWN, buff=0.7)
        with self.say("Why not always do this? Count the cells. At three degrees per cell, two joints need about "
                      "fourteen thousand. Three joints need almost two million. A real arm can have seven joints, and "
                      "then its grid has hundreds of trillions of cells. Nobody can fill that in.") as tr:
            self.play(FadeIn(head), run_time=1.2)
            self.wait(max(0.1, tr.get_remaining_duration() - 13.5))
            self.play(FadeIn(rows[0], shift=0.2 * UP), run_time=1.0)
            self.wait(max(0.1, tr.get_remaining_duration() - 10.0))
            self.play(FadeIn(rows[1], shift=0.2 * UP), run_time=1.0)
            self.wait(max(0.1, tr.get_remaining_duration() - 7.0))
            self.play(FadeIn(rows[2], shift=0.2 * UP), run_time=1.0)
            self.play(Indicate(rows[2][2], color=INK, scale_factor=1.15), run_time=1.5)
            self.wait(max(0.1, tr.get_remaining_duration() - 1.6))
            self.play(Write(verdict), run_time=1.2)
        self.wait(0.8)
        end_act(self)

    # ------------------------------------------------------------------------------------- act 5: trees
    def tree(self):
        cs, panel = self.panel()
        ends = self.ends(cs)
        recipe = VGroup(T("1.  pick a random point", size=34), T("2.  find the nearest tree point", size=34),
                        T("3.  step towards it, if free", size=34))
        recipe.arrange(DOWN, buff=0.6, aligned_edge=LEFT)
        fit(recipe, 5.6).move_to([-3.5, 0.2, 0])
        name = T("a rapidly-exploring random tree", size=32, color=EMPH).next_to(recipe, UP, buff=0.8)
        fit(name, 5.6)
        grown = cs.tree(RRT, upto=1, color=Q_C, stroke_width=2.5)
        self.add(grown)

        def step(k, run_time, numbered):
            point, near, new, index = DEMO_STEPS[k]
            spot = Circle(radius=0.12, color=INK, stroke_width=3).move_to(cs.at(point))
            reach = DashedLine(cs.at(near), cs.at(point), color=MUTED, stroke_width=2, dash_length=0.08)
            ring = Circle(radius=0.16, color=EMPH, stroke_width=4).move_to(cs.at(near))
            branch = Line(cs.at(near), cs.at(new), color=Q_C, stroke_width=4)
            t = run_time / 3
            self.play(FadeIn(spot, scale=2), *([Indicate(recipe[0], color=EMPH, scale_factor=1.05)] if numbered else []), run_time=t)
            self.play(Create(ring), Create(reach), *([Indicate(recipe[1], color=EMPH, scale_factor=1.05)] if numbered else []), run_time=t)
            self.play(Create(branch), *([Indicate(recipe[2], color=EMPH, scale_factor=1.05)] if numbered else []), run_time=t)
            self.remove(branch)
            grown.become(cs.tree(RRT, upto=index + 1, color=Q_C, stroke_width=2.5))
            self.play(FadeOut(spot), FadeOut(reach), FadeOut(ring), run_time=0.3)

        with self.say("So do not fill in the picture. Sample it. A rapidly exploring random tree starts as a single "
                      "point. Pick a random spot. Find the nearest point of the tree. And grow one short step "
                      "towards the spot, if that step is free.") as tr:
            self.play(FadeIn(panel), FadeIn(ends), run_time=1.2)
            self.wait(max(0.1, tr.get_remaining_duration() - 11.8))
            self.play(FadeIn(name), FadeIn(recipe), Indicate(ends[0], color=INK, scale_factor=1.5), run_time=1.5)
            self.wait(max(0.1, tr.get_remaining_duration() - 8.2))
            step(0, 7.0, numbered=True)
        first = DEMO_STEPS[-1][3] + 1
        path = cs.polyline(RRT_PATH, color=INK, stroke_width=5)
        with self.say("Repeat that, and the tree spreads into empty space by itself, checking only the postures it "
                      "actually visits. When a branch reaches the goal, the tree holds a path.") as tr:
            self.play(FadeOut(ends[2][0]), run_time=0.4)        # the name "start" would end up under the branches
            step(1, 1.3, numbered=False)
            step(2, 1.3, numbered=False)
            total = len(RRT["nodes"])
            self.play(rebuild(grown, lambda al: cs.tree(RRT, upto=first + int(al * (total - first)), color=Q_C, stroke_width=2.5),
                              rate_func=linear), run_time=max(4.0, tr.get_remaining_duration() - 2.2))
            self.bring_to_front(ends[0], ends[1])               # the two points only: the name "start" stays hidden
            self.play(Create(path), run_time=1.6)
        self.wait(0.6)
        end_act(self)

    def rewire(self):
        panels = [self.panel(LEFT_PANEL), self.panel(RIGHT_PANEL)]
        infos, paths, names = [RRT, STAR], [RRT_PATH, STAR_PATH], ["RRT", "RRT*"]
        heads = [T(n, size=36).move_to([cs.centre[0], 2.5, 0]) for (cs, _), n in zip(panels, names)]
        lengths = []
        for (cs, _), p in zip(panels, paths):
            row = VGroup(T("path length", size=30, color=MUTED), T(f"{path_length(p):.1f} rad", size=36))
            lengths.append(row.arrange(RIGHT, buff=0.3).move_to([cs.centre[0], -3.05, 0]))
        trees = [cs.tree(info, color=Q_C, stroke_width=1.6) for (cs, _), info in zip(panels, infos)]
        lines = [cs.polyline(p, color=INK, stroke_width=5) for (cs, _), p in zip(panels, paths)]
        dots = [self.ends(cs)[:2] for cs, _ in panels]
        for (cs, parts) in panels:
            parts.remove(parts[1])                              # no axis names here: two pictures side by side
        cs_star = panels[1][0]

        def stage(infos, opacity=1.0):
            """The RRT* tree at one of the recorded iterations, drawn with the parents it had then."""
            return cs_star.tree(infos, color=Q_C, stroke_width=1.6).set_stroke(opacity=opacity)

        def grow(stages, run_time):
            """Show the recorded stages one after another, evenly in time."""
            self.play(rebuild(growing, lambda al: stage(stages[min(int(al * len(stages)), len(stages) - 1)]),
                              rate_func=linear), run_time=run_time)

        growing = stage(EARLY[0])
        with self.say("That path wanders. A variant called RRT* repairs the tree while it grows. Each new point "
                      "joins the tree by the cheapest route back to the start.") as tr:
            self.play(FadeIn(panels[0][1]), FadeIn(trees[0]), FadeIn(lines[0]), FadeIn(dots[0]), FadeIn(heads[0]), run_time=1.2)
            self.play(Indicate(lines[0], color=EMPH, scale_factor=1.03), run_time=1.3)
            self.play(FadeIn(panels[1][1]), FadeIn(dots[1]), FadeIn(heads[1]), run_time=1.0)
            self.add(growing)
            grow(EARLY, max(3.0, tr.get_remaining_duration() + 0.05))     # to the end of the line: no wait after it

        # one rewiring: the new node, the old route of node J (a detour), its new route through the new node
        new_at, parent_at = cs_star.at(AFTER["nodes"][NEW]), cs_star.at(AFTER["nodes"][AFTER["parent"][NEW]])
        ring = Circle(radius=0.13, color=INK, stroke_width=3).move_to(new_at)
        joins = Line(parent_at, new_at, color=Q_C, stroke_width=5)
        old_route = cs_star.polyline(route(BEFORE, J), color=EMPH, stroke_width=5)
        new_route = cs_star.polyline(route(AFTER, J), color=EMPH, stroke_width=5)
        old_edge = Line(cs_star.at(BEFORE["nodes"][J]), cs_star.at(BEFORE["nodes"][BEFORE["parent"][J]]), color=EMPH,
                        stroke_width=7)
        new_edge = Line(cs_star.at(AFTER["nodes"][J]), new_at, color=EMPH, stroke_width=7)
        caption = label("its route back to the start", size=28).move_to([RIGHT_PANEL[0], -2.9, 0])
        old_cost = T(f"{BEFORE['cost'][J]:.2f} rad", size=32, color=EMPH)
        arrow = MathTex(r"\rightarrow", font_size=36, color=MUTED)
        new_cost = T(f"{AFTER['cost'][J]:.2f} rad", size=32, color=EMPH)
        costs = VGroup(old_cost, arrow, new_cost).arrange(RIGHT, buff=0.25).move_to([RIGHT_PANEL[0], -3.3, 0])
        with self.say("Then the new point is offered to its neighbours as a shortcut. This branch reached the start "
                      "by a detour. Through the new point, its way back is shorter. So it drops its old parent, and "
                      "is rewired through the new point.") as tr:
            # (each play below also holds its last picture until the next clause: see then_hold)
            self.play(growing.animate.set_stroke(opacity=0.3), FadeIn(ring, scale=2), Create(joins),
                      **then_hold(1.4, tr.get_remaining_duration() - 1.4 - 9.5))
            self.play(Create(old_route), FadeIn(caption), FadeIn(old_cost),
                      **then_hold(1.6, tr.get_remaining_duration() - 1.6 - 6.8))
            self.play(old_route.animate.set_stroke(color=MUTED), old_cost.animate.set_color(MUTED), Create(new_route),
                      FadeIn(arrow), FadeIn(new_cost),                # the detour turns grey, the new route is lit
                      **then_hold(1.8, tr.get_remaining_duration() - 1.8 - 4.0))
            self.play(FadeIn(old_edge), run_time=0.6)            # the edge that is about to go
            growing.become(stage(AFTER, opacity=0.3))           # the tree as it is after this iteration: old edge gone
            self.play(FadeOut(old_edge), FadeOut(old_route), Create(new_edge),
                      **then_hold(1.6, tr.get_remaining_duration() - 1.6 + 0.05))
        with self.say("Repeat that for every new point, and the whole tree straightens out.") as tr:
            self.play(growing.animate.set_stroke(opacity=1.0),
                      *[FadeOut(m) for m in (ring, joins, new_route, new_edge, caption, costs)], run_time=0.8)
            grow(LATE, max(3.0, tr.get_remaining_duration() + 0.05))
        same = label(f"both stopped after {STAR_ITERS} iterations, on the same random points", size=28)
        same.move_to([0, 3.05, 0])
        with self.say("After the same number of steps, on the same random points, RRT* has a much straighter tree, "
                      "and a shorter path.") as tr:
            self.bring_to_front(dots[1])
            self.play(FadeIn(same), Create(lines[1]), run_time=1.5)
            lengths[1][1].set_color(EMPH)                       # the shorter length, in the emphasis colour
            self.play(FadeIn(lengths[0]), FadeIn(lengths[1][0]), FadeIn(lengths[1][1], shift=0.25 * UP),
                      **then_hold(1.2, tr.get_remaining_duration() - 1.2 + 0.8))
        end_act(self)

    # ------------------------------------------------------------------------------------- act 6: replay
    def replay(self):
        room = self.room()
        cs, panel = self.panel()
        ends = self.ends(cs)
        raw = cs.polyline(RAW_PATH, color=MUTED, stroke_width=3)
        short = cs.polyline(SHORT_PATH, color=Q_C, stroke_width=5)
        dot = Dot(cs.at(Q_START), radius=0.11, color=Q_C)
        with self.say("Either way, the planner returns a list of postures. Cut the corners that can be cut, give "
                      "the path a timing, and hand it to the controller from the last notebook.") as tr:
            self.play(FadeIn(room), FadeIn(panel), FadeIn(ends), run_time=1.0)
            self.play(Create(raw), run_time=1.5)
            self.wait(max(0.1, tr.get_remaining_duration() - 6.5))
            self.play(Create(short), raw.animate.set_stroke(opacity=0.4), run_time=1.8)
            self.bring_to_front(ends)
            self.add(dot)
            self.move(lambda al: along(SHORT_PATH, al), max(4.0, tr.get_remaining_duration() + 1.5), cs, dot)
        with self.say("None of this needed the picture. It only needed an answer to one question: is this posture "
                      "free? That is why the same tree also works for an arm with seven joints.") as tr:
            asked = T("is this posture free?", size=40, color=EMPH).move_to([0, 3.0, 0])
            self.play(Write(asked), run_time=1.5)
            self.move(lambda al: along(SHORT_PATH, 1 - al), max(3.0, tr.get_remaining_duration() - 0.3), cs, dot)
        self.wait(0.6)
