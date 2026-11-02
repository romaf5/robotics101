"""Part 12 - SLAM.

Hook: a robot drives one lap by adding up its own steps, and its estimate does not close the loop.  Act 1: why dead
reckoning drifts.  Act 2: every pose becomes an unknown and every measured step a spring; the drifted path stores no
energy.  Act 3: a loop closure is one stretched spring, and letting the network relax (Gauss-Newton) snaps the loop
shut.  Act 4: the matrix behind the solve is as sparse as the graph, and sparser as the path grows.

Every path, number and matrix cell on screen is computed by r101.slam when the scene renders.  The facts that the
narration states in words are asserted below, so the script cannot drift from the mathematics.
"""
import inspect

from style import *
from r101.geometry import wrap_angle
from r101.slam import (v2t, t2v, edge_error, graph_error, optimize_pose_graph, make_loop,
                       absolute_trajectory_error)

# ---- the experiment of the notebook: one lap of a circle, 40 poses, noisy odometry, one loop closure
TRUTH, ODOM, EDGES = make_loop(rng=np.random.default_rng(0))
N = len(TRUTH)
ODOM_EDGES, CLOSURE = EDGES[:N - 1], EDGES[N - 1]
assert (CLOSURE.i, CLOSURE.j) == (0, N - 1)                         # "where the last pose is, as seen from the first"
NOISE = inspect.signature(make_loop).parameters["odom_noise"].default      # std per step: forward, sideways (m), heading (rad)
assert max(NOISE[:2]) < 0.05 and 0.8 < np.rad2deg(NOISE[2]) < 1.5   # "a few centimetres, and about one degree"

DRIFT = np.linalg.norm(ODOM[:, :2] - TRUTH[:, :2], axis=1)
assert 1.4 < DRIFT[-1] < 1.6 and DRIFT.argmax() == N - 1            # "one and a half metres away", "keeps growing"

E_ODOM = graph_error(ODOM, ODOM_EDGES)
assert E_ODOM < 1e-12                                               # "for the drifted path, that number is zero"
STRETCH = edge_error(ODOM[0], ODOM[-1], CLOSURE.z)
assert np.linalg.norm(STRETCH[:2]) > 1.0                            # "stretched by more than a metre"
E_START = graph_error(ODOM, EDGES)
assert E_START > 1000                                               # "a lot of energy"

ITERATES = [optimize_pose_graph(ODOM.copy(), EDGES, iters=k)[0] for k in range(4)]     # after 0, 1, 2, 3 Gauss-Newton steps
OPT, INFO = optimize_pose_graph(ODOM.copy(), EDGES)
assert np.allclose(ITERATES[3], OPT, atol=1e-3)                     # three steps are the relaxed network
ATE_BEFORE, ATE_AFTER = absolute_trajectory_error(ODOM, TRUTH), absolute_trajectory_error(OPT, TRUTH)
assert round(100 * ATE_BEFORE) == 71 and round(100 * ATE_AFTER) == 12      # "from seventy-one centimetres to twelve"
assert INFO["chi2"][1] < 0.01 * INFO["chi2"][0]                     # "it gets there in essentially one step"
MOVED = np.linalg.norm(OPT[:, :2] - ODOM[:, :2], axis=1)
assert (MOVED[1:] > 0).all()                                        # "moved every pose on the lap"

BLOCKS = np.abs(INFO["H"]).reshape(N, 3, N, 3).sum(axis=(1, 3)) > 1e-9     # which 3x3 blocks of H are nonzero
assert BLOCKS.sum() == 120 and BLOCKS.size == 1600                  # "a hundred and twenty cells out of sixteen hundred"
assert BLOCKS[0, N - 1] and BLOCKS[N - 1, 0]                        # "two cells in the far corners"
assert all(abs(i - j) <= 1 for i, j in zip(*np.nonzero(BLOCKS)) if {i, j} != {0, N - 1})   # "a thin band"




def block_pattern(n):
    """Which 3x3 blocks of H are nonzero for a lap of n poses with one loop closure (one Gauss-Newton step builds H)."""
    _, odom, edges = make_loop(n=n, rng=np.random.default_rng(0))
    H = optimize_pose_graph(odom, edges, iters=1)[1]["H"]
    return np.abs(H).reshape(n, 3, n, 3).sum(axis=(1, 3)) > 1e-9


PATTERNS = {n: block_pattern(n) for n in (40, 80, 160)}             # the path, twice as long, twice as long again
assert np.array_equal(PATTERNS[40], BLOCKS)
FILLED = {n: 100 * P.mean() for n, P in PATTERNS.items()}           # percent of the blocks that are nonzero
assert np.isclose(FILLED[40], 7.5) and 3.5 < FILLED[80] < 4 and 1.5 < FILLED[160] < 2      # "seven and a half, under four, under two"
assert all(max(abs(i - j) for i, j in zip(*np.nonzero(P)) if {i, j} != {0, n - 1}) == 1 for n, P in PATTERNS.items())  # "no wider"


def blend(A, B, s):
    """Poses a fraction s of the way from the array A to the array B (headings the short way round)."""
    out = A + s * (B - A)
    out[..., 2] = wrap_angle(A[..., 2] + s * wrap_angle(B[..., 2] - A[..., 2]))
    return out


def relaxing(al):
    """The poses shown while the network relaxes: straight lines between consecutive Gauss-Newton iterates."""
    cuts = [0.0, 0.8, 0.9, 1.0]
    k = min(int(np.searchsorted(cuts, al, side="right")) - 1, 2)
    return blend(ITERATES[k], ITERATES[k + 1], (al - cuts[k]) / (cuts[k + 1] - cuts[k]))


def along(P, x):
    """The pose at the fractional index x of the trajectory P."""
    k = int(min(np.floor(x), len(P) - 2))
    return blend(P[k], P[k + 1], x - k)


def closure_target(poses):
    """Where the loop closure says the last pose is, given the first pose."""
    return t2v(v2t(poses[CLOSURE.i]) @ v2t(CLOSURE.z))


def polyline(points, color, width=4):
    return VMobject(color=color, stroke_width=width).set_points_as_corners([np.asarray(p, float) for p in points])


def spring(a, b, color=INK, width=2.5, teeth=4, amp=0.07):
    """A zigzag spring from the screen point a to the screen point b."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = b - a
    length = np.linalg.norm(d)
    side = np.array([-d[1], d[0], 0.0]) / length if length > 1e-9 else np.zeros(3)
    ts = np.linspace(0.2, 0.8, 2 * teeth + 1)
    zig = [a + t * d + amp * side * (0 if k in (0, 2 * teeth) else (-1) ** k) for k, t in enumerate(ts)]
    return polyline([a, *zig, b], color, width)


def bowed_spring(a, b, out, color=EMPH, width=4, teeth=6, amp=0.09, bow=0.9):
    """A zigzag spring from a to b along an arc that bulges in the direction `out` by about half its length."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    c = (a + b) / 2 + bow * np.linalg.norm(b - a) * np.asarray(out, float)       # control point of a quadratic curve
    ts = np.linspace(0.08, 0.92, 2 * teeth + 1)
    points = [a]
    for k, t in enumerate(ts):
        q = (1 - t) ** 2 * a + 2 * t * (1 - t) * c + t ** 2 * b
        d = 2 * (1 - t) * (c - a) + 2 * t * (b - c)                                # tangent of the curve
        n = np.linalg.norm(d)
        side = np.array([-d[1], d[0], 0.0]) / n if n > 1e-9 else np.zeros(3)
        points.append(q + amp * side * (0 if k in (0, 2 * teeth) else (-1) ** k))
    return polyline([*points, b], color, width)


def robot(at, pose, color, size=0.2):
    """A small arrowhead at the screen position of `pose`, pointing along its heading."""
    c, s = np.cos(pose[2]), np.sin(pose[2])
    fwd, left = np.array([c, s, 0.0]), np.array([-s, c, 0.0])
    p = at(pose)
    tri = Polygon(p + size * fwd, p - 0.6 * size * fwd + 0.6 * size * left, p - 0.6 * size * fwd - 0.6 * size * left)
    return tri.set_fill(color, 1).set_stroke(color, 1)


def screen(centre, scale):
    """A function from a pose (world metres) to its screen point."""
    centre = np.asarray(centre, float)
    return lambda p: centre + scale * np.array([p[0], p[1], 0.0])


def network(at, poses, spring_color=INK, amp=0.07):
    """The pose graph on screen: the odometry springs and a node per pose.  Handles: .springs, .nodes."""
    pts = [at(p) for p in poses]
    springs = VGroup(*[spring(pts[e.i], pts[e.j], spring_color, amp=amp) for e in ODOM_EDGES])
    nodes = VGroup(*[Dot(p, radius=0.06, color=EST_C) for p in pts])
    g = VGroup(springs, nodes)
    g.springs, g.nodes = springs, nodes
    return g


def closure_spring(at, poses, amp=0.09):
    """The loop-closure spring: from the last pose to where the measurement says it is (a ring marks that place).
    It bows outward, away from the centre of the lap, so that it stays clear of the odometry springs.  Its teeth
    flatten faster than it shortens (full size when it is stretched as on the dead-reckoned path, amplitude as the
    square of the length), so that a relaxing spring becomes a short calm arc, with no spikes from the stroke's
    corners, and vanishes as its two ends meet."""
    last, target = at(poses[CLOSURE.j]), at(closure_target(poses))
    out = (last + target) / 2 - at([0.0, 0.0])
    full = np.linalg.norm(at(ODOM[CLOSURE.j]) - at(closure_target(ODOM)))
    amp *= min(1.0, np.linalg.norm(target - last) / full) ** 2
    return VGroup(bowed_spring(last, target, out / np.linalg.norm(out), amp=amp),
                  Circle(radius=0.11, color=EMPH, stroke_width=3).move_to(target))


class Part12(R101Scene):
    def construct(self):
        title_card(self, 12)
        self.hook()
        self.drift()
        self.springs()
        self.closure()
        self.sparsity()
        end_act(self)
        with self.say("SLAM treats the whole path as the unknown. Measurements are springs between poses, and a loop "
                      "closure is the spring that pulls the map into shape.") as tr:
            takeaway(self, "Measurements are springs. A loop closure snaps the map shut.", keep=[self.header],
                     hold=max(2.0, tr.duration - 1.2))
        with self.say("Building a map while finding yourself on it completes the estimate box of the loop. In the "
                      "next part, we look at where the measurements come from, starting with a camera."):
            loop_outro(self, 12)

    # ------------------------------------------------------------------------------------- hook
    def hook(self):
        at = screen([-3.3, -0.3, 0], 0.72)
        start = Square(side_length=0.2).set_fill(INK, 1).set_stroke(INK, 1).move_to(at(TRUTH[0]))
        start_tag = label("start", size=26, color=INK).next_to(start, RIGHT, buff=0.2)

        def stage(al):
            x = al * (N - 1)
            k = int(np.floor(x))
            lines = [polyline([at(p) for p in P[:k + 1]] + [at(along(P, x))], color, width)
                     for P, color, width in [(TRUTH, REF_C, 3), (ODOM, EST_C, 5)]]
            return VGroup(*lines, robot(at, along(TRUTH, x), INK), robot(at, along(ODOM, x), EST_C))

        legend = VGroup(*[VGroup(Line(ORIGIN, 0.7 * RIGHT, color=color, stroke_width=width), T(text, size=30, color=color))
                          .arrange(RIGHT, buff=0.25) for text, color, width in
                          [("where it really went", REF_C, 3), ("where it believes it went", EST_C, 5)]])
        legend.arrange(DOWN, buff=0.35, aligned_edge=LEFT).move_to([3.4, 2.3, 0])
        drive = stage(0.0)
        with self.say("A robot drives one lap of a circle and comes back to where it started. It has no map. It only "
                      "adds up its own steps, one after another, to keep track of where it is.") as tr:
            self.play(FadeIn(start), FadeIn(start_tag), FadeIn(drive), FadeIn(legend[0]), run_time=1.0)
            self.play(rebuild(drive, stage, rate_func=linear), FadeIn(legend[1]),
                      run_time=max(3.0, tr.get_remaining_duration() - 0.3))

        gap = Line(at(TRUTH[-1]), at(ODOM[-1]), color=EMPH, stroke_width=5)
        gap_tag = VGroup(T(f"{DRIFT[-1]:.1f} m", size=44, color=EMPH), T("apart", size=30, color=EMPH))
        gap_tag.arrange(RIGHT, buff=0.2, aligned_edge=DOWN).next_to(gap, RIGHT, buff=0.55)
        with self.say("This is the path it believes it drove. By the end of the lap, the estimate is one and a half "
                      "metres away from the truth, and the loop does not close.") as tr:
            self.play(Indicate(drive[1], color=EST_C, scale_factor=1.04), Indicate(legend[1], color=EST_C, scale_factor=1.06),
                      run_time=1.8)
            self.wait(max(0.1, tr.get_remaining_duration() - 5.0))
            self.play(FadeOut(start_tag), Create(gap), FadeIn(gap_tag, shift=0.2 * RIGHT), run_time=1.4)
            self.play(Indicate(gap_tag, color=EMPH, scale_factor=1.1), run_time=1.2)
        question = VGroup(T("How can a robot correct a path", size=38, color=LIT_C),
                          T("it has already driven?", size=38, color=LIT_C)).arrange(DOWN, buff=0.2)
        fit(question, 5.6).move_to([3.5, -1.9, 0])
        with self.say("The steps are already taken. So how can the robot correct a path it has already driven?") as tr:
            self.wait(1.2)
            self.play(Write(question), run_time=2.0)
            self.wait(max(0.1, tr.get_remaining_duration()))
        self.wait(0.6)
        end_act(self)

    # ------------------------------------------------------------------------------------- act 1: drift
    def drift(self):
        at = screen([-3.3, -0.3, 0], 0.72)
        true_path = polyline([at(p) for p in TRUTH], REF_C, 3)
        est_path = polyline([at(p) for p in ODOM], EST_C, 5)
        noise = VGroup(T("error of one measured step", size=30, color=MUTED),
                       T(f"about {100 * NOISE[0]:.0f} cm,  about {np.rad2deg(NOISE[2]):.0f}° of heading", size=34))
        fit(noise.arrange(DOWN, buff=0.2), 5.4).move_to([3.5, 2.5, 0])
        with self.say("Why does the estimate drift? Each step is measured with only a small error: a few centimetres, "
                      "and about one degree of heading.") as tr:
            self.play(FadeIn(true_path), FadeIn(est_path), run_time=1.0)
            self.wait(max(0.1, tr.get_remaining_duration() - 4.5))
            self.play(FadeIn(noise, shift=0.2 * UP), run_time=1.2)

        ax = Axes(x_range=[0, 40, 10], y_range=[0, 1.5, 0.5], x_length=4.6, y_length=2.7, tips=False,
                  axis_config={"color": MUTED, "include_numbers": True, "font_size": 28})
        ax.move_to([3.6, -0.7, 0])
        x_tag = label("pose number", size=26).next_to(ax, DOWN, buff=0.25)
        y_tag = label("error of the estimate (m)", size=26).next_to(ax, UP, buff=0.25).align_to(ax, LEFT)
        curve = polyline([ax.c2p(k, DRIFT[k]) for k in range(N)], EMPH, 5)
        errors = VGroup(*[Line(at(TRUTH[k]), at(ODOM[k]), color=EMPH, stroke_width=3) for k in range(1, N)])
        with self.say("But a heading error is never forgotten. Every later step is laid down in a slightly wrong "
                      "direction, so the error keeps growing, and nothing ever pulls the estimate back.") as tr:
            self.play(FadeIn(ax), FadeIn(x_tag), FadeIn(y_tag), run_time=1.2)
            self.play(LaggedStart(*[Create(e) for e in errors], lag_ratio=0.5), Create(curve), rate_func=linear,
                      run_time=max(3.0, tr.get_remaining_duration() - 2.2))
            self.play(Indicate(errors[-1], color=EMPH, scale_factor=1.15), run_time=1.5)
        self.wait(0.5)
        end_act(self)

    # ------------------------------------------------------------------------------------- act 2: springs
    def springs(self):
        at = screen([-3.3, -0.3, 0], 0.72)
        est_path = polyline([at(p) for p in ODOM], EST_C, 5)
        net = network(at, ODOM)
        unknown = VGroup(T("the unknown:", size=32, color=MUTED), T("every pose along the path", size=36, color=EST_C))
        unknown.arrange(DOWN, buff=0.2).move_to([3.5, 2.4, 0])
        with self.say("The way out is to change the unknown. Stop asking where the robot is now. Instead, treat "
                      "every pose along the path as a variable that can still move.") as tr:
            self.play(FadeIn(est_path), run_time=0.8)
            self.wait(max(0.1, tr.get_remaining_duration() - 6.5))
            self.play(LaggedStart(*[FadeIn(d, scale=2.5) for d in net.nodes], lag_ratio=0.4), FadeIn(unknown), run_time=3.0)
            self.play(LaggedStart(*[Indicate(d, color=EST_C, scale_factor=1.8) for d in net.nodes[5::7]], lag_ratio=0.3),
                      run_time=max(1.0, tr.get_remaining_duration()))

        # one spring, large: two poses and the measured step between them
        left_pose, base = np.array([0.0, 0.0, 0.25]), np.array([1.6, 0.3, 0])
        big = screen(base, 1.0)

        def pair(stretch):
            """Two poses 3.2 apart at rest, the second pulled `stretch` further along the spring, and the energy bar."""
            right_pose = np.array([3.2 + stretch, 0.35 + 0.1 * stretch, 0.55])
            bar = Rectangle(width=max(1e-3, 2.4 * stretch ** 2), height=0.28).set_fill(EMPH, 1).set_stroke(EMPH, 1)
            bar.move_to(base + np.array([0.0, -2.35, 0]), aligned_edge=LEFT)
            return VGroup(spring(big(left_pose), big(right_pose), INK, width=4, teeth=6, amp=0.2),
                          robot(big, left_pose, EST_C, size=0.32), robot(big, right_pose, EST_C, size=0.32), bar)

        one = pair(0.0)
        rest_tag = label("at rest: one measured step apart", size=28, color=INK).move_to(base + np.array([1.7, 1.05, 0]))
        stiff_tag = label("stiffness: how precise the step is", size=28, color=INK).move_to(base + np.array([1.7, -0.8, 0]))
        with self.say("Each measured step becomes a spring between two neighbouring poses. The spring is at rest when "
                      "the two poses are exactly one measured step apart, and the more precise the measurement, the "
                      "stiffer the spring.") as tr:
            self.play(FadeOut(unknown), FadeOut(est_path), LaggedStart(*[Create(sp) for sp in net.springs], lag_ratio=0.3),
                      run_time=3.0)
            self.play(FadeIn(one[:3]), run_time=1.0)
            self.wait(max(0.1, tr.get_remaining_duration() - 6.5))
            self.play(FadeIn(rest_tag), run_time=1.0)
            self.wait(max(0.1, tr.get_remaining_duration() - 3.0))
            self.play(FadeIn(stiff_tag), run_time=1.0)

        energy_tag = label("energy", size=28, color=EMPH).move_to(base + np.array([0.55, -1.9, 0]))
        total = VGroup(T("energy of all the springs", size=32, color=MUTED), T(f"{E_ODOM:.0f}", size=52, color=EMPH))
        total.arrange(DOWN, buff=0.25).move_to([3.5, -1.2, 0])
        self.add(one[3])
        with self.say("Stretch a spring and it stores energy. Add up the energy of all the springs, and you have one "
                      "number that says how badly a path disagrees with its measurements.") as tr:
            self.play(FadeOut(stiff_tag), FadeOut(rest_tag), FadeIn(energy_tag), run_time=0.8)
            self.play(rebuild(one, lambda al: pair(1.2 * al), rate_func=there_and_back), run_time=3.2)
            self.play(rebuild(one, lambda al: pair(0.8 * al), rate_func=there_and_back),
                      run_time=max(1.5, tr.get_remaining_duration() - 0.2))
        with self.say("For the drifted path, that number is zero. It was built from these very steps, so every "
                      "spring is at rest.") as tr:
            self.play(FadeOut(one), FadeOut(energy_tag), FadeIn(total), run_time=1.2)
            self.play(Indicate(total[1], color=EMPH, scale_factor=1.3), run_time=1.2)
            self.play(LaggedStart(*[Indicate(sp, color=INK, scale_factor=1.25) for sp in net.springs], lag_ratio=0.15),
                      run_time=max(1.5, tr.get_remaining_duration()))
        self.wait(0.6)
        end_act(self)

    # ------------------------------------------------------------------------------------- act 3: the loop closure
    def closure(self):
        at = screen([-3.3, -0.3, 0], 0.72)
        net = network(at, ODOM)
        clos = closure_spring(at, ODOM)
        first_tag = label("first pose", size=26, color=INK).next_to(net.nodes[0], RIGHT, buff=0.25)
        last_tag = label("last pose", size=26, color=INK).next_to(net.nodes[-1], LEFT, buff=0.25)
        seen_tag = VGroup(T("measured from the first pose:", size=28, color=EMPH),
                          T("the last pose is here", size=28, color=EMPH)).arrange(DOWN, buff=0.12)
        seen_tag.next_to(clos[1], RIGHT, buff=0.3).shift(0.55 * DOWN)
        name = T("a loop closure", size=40, color=EMPH).move_to([3.5, 2.4, 0])
        energy_at = np.array([3.7, 0.75, 0])
        stretch_tag = T(f"stretched by {np.linalg.norm(STRETCH[:2]):.1f} m", size=30, color=EMPH)
        stretch_tag.next_to(clos[0], RIGHT, buff=0.3)
        energy_tag = T("energy of all the springs", size=32, color=MUTED).move_to(energy_at + 0.75 * UP)
        energy = DecimalNumber(E_ODOM, num_decimal_places=0, font_size=64, color=EMPH).move_to(energy_at)

        with self.say("Now the robot looks around and recognises the place where it started. That gives one new "
                      "measurement: where the last pose is, as seen from the first. It is called a loop closure.") as tr:
            self.play(FadeIn(net), FadeIn(energy_tag), FadeIn(energy), run_time=1.0)
            self.play(Indicate(net.nodes[0], color=INK, scale_factor=2.5), FadeIn(first_tag), run_time=1.3)
            self.wait(max(0.1, tr.get_remaining_duration() - 6.5))
            self.play(Indicate(net.nodes[-1], color=INK, scale_factor=2.5), FadeIn(last_tag), run_time=1.3)
            self.play(GrowFromCenter(clos[1]), FadeIn(seen_tag), run_time=1.3)
            self.wait(max(0.1, tr.get_remaining_duration() - 1.5))
            self.play(Write(name), run_time=1.2)
        with self.say("It becomes one more spring, and this one is stretched by more than a metre. Suddenly the "
                      "network holds a lot of energy.") as tr:
            self.play(FadeOut(first_tag), FadeOut(last_tag), Create(clos[0]), run_time=1.5)
            self.play(FadeIn(stretch_tag, shift=0.2 * RIGHT), run_time=1.0)
            self.wait(max(0.1, tr.get_remaining_duration() - 2.2))
            self.play(UpdateFromAlphaFunc(energy, lambda m, al: m.set_value(E_ODOM + al * (E_START - E_ODOM)).move_to(energy_at)),
                      run_time=1.2)
        self.play(FadeOut(seen_tag), FadeOut(stretch_tag), run_time=0.5)

        both = VGroup(net, clos)
        method = VGroup(T("Gauss-Newton:", size=30, color=MUTED),               # two lines: in one, it would reach x = 6.79
                        T("find the least energy", size=30, color=MUTED)).arrange(DOWN, buff=0.15).move_to([3.5, -1.3, 0])
        with self.say("So let it go. Gauss-Newton searches for the poses with the least energy. It gets there in "
                      "essentially one step; the picture slides between its steps, so that you can follow.") as tr:
            self.play(FadeIn(method), run_time=0.8)
            # released on "go" and sliding at a steady pace under the whole sentence, so that the motion lasts as long as the words
            self.play(rebuild(both, lambda al: VGroup(network(at, relaxing(al)), closure_spring(at, relaxing(al))),
                              rate_func=linear),
                      UpdateFromAlphaFunc(energy, lambda m, al: m.set_value(graph_error(relaxing(al), EDGES)).move_to(energy_at),
                                          rate_func=linear),
                      run_time=max(5.5, tr.get_remaining_duration() - 0.3))

        truth = DashedVMobject(polyline([at(p) for p in [*TRUTH, TRUTH[0]]], REF_C, 3), num_dashes=70)
        tag_text = label("the true path", size=26, color=REF_C).move_to(at([0, -2.6, 0]))
        truth_tag = VGroup(tag_text, Line(tag_text.get_bottom() + 0.08 * DOWN, at(TRUTH[3 * N // 4]) + 0.1 * UP,
                                          color=REF_C, stroke_width=2))
        rows = VGroup(*[VGroup(T(text, size=30, color=MUTED), T(f"{100 * value:.0f} cm", size=40, color=color))
                        .arrange(RIGHT, buff=0.3) for text, value, color in
                        [("typical error before", ATE_BEFORE, INK), ("after", ATE_AFTER, EST_C)]])
        rows.arrange(DOWN, buff=0.3, aligned_edge=RIGHT).move_to([3.5, -2.2, 0])
        with self.say("The loop snaps shut. One measurement between two poses has moved every pose on the lap, "
                      "because the springs pass the correction along the chain. Against the true path, the typical "
                      "error drops from seventy-one centimetres to twelve.") as tr:
            self.play(Indicate(both[1], color=EMPH, scale_factor=1.6), run_time=1.5)
            self.play(LaggedStart(*[Indicate(d, color=INK, scale_factor=2.0) for d in reversed(both[0][1])], lag_ratio=0.12),
                      run_time=7.2)
            self.wait(max(0.1, tr.get_remaining_duration() - 5.6))
            self.play(FadeOut(method), FadeOut(name), Create(truth), FadeIn(truth_tag), run_time=1.6)
            self.play(FadeIn(rows[0]), run_time=1.0)
            self.play(FadeIn(rows[1]), run_time=1.0)
        self.wait(1.0)
        end_act(self)

    # ------------------------------------------------------------------------------------- act 4: sparsity
    def sparsity(self):
        at = screen([-4.0, -0.3, 0], 0.55)
        net = network(at, OPT, spring_color=MUTED, amp=0.05)
        loop_spring = spring(at(OPT[CLOSURE.j]), at(OPT[CLOSURE.i]), EMPH, width=4, teeth=2, amp=0.06)
        first_tag = label("pose 0", size=26, color=INK).next_to(net.nodes[0], RIGHT, buff=0.2).shift(0.12 * UP)
        last_tag = label(f"pose {N - 1}", size=26, color=INK).next_to(net.nodes[-1], RIGHT, buff=0.2).shift(0.15 * DOWN)

        side, centre = 4.8, np.array([3.3, -0.2, 0])
        cell = side / N
        corner = centre + np.array([-side / 2, side / 2, 0])           # top-left corner of the matrix

        def cells(pairs, color):
            return VGroup(*[Square(side_length=cell).set_fill(color, 1).set_stroke(color, 0.5)
                            .move_to(corner + np.array([(j + 0.5) * cell, -(i + 0.5) * cell, 0])) for i, j in pairs])

        frame = Square(side_length=side, color=MUTED, stroke_width=2).move_to(centre)
        caption = label("one row and one column per pose", size=28, color=INK).next_to(frame, UP, buff=0.45)
        row_tags = VGroup(label("pose 0", size=26).next_to(frame.get_corner(UL), LEFT, buff=0.2).shift(0.15 * DOWN),
                          label(f"pose {N - 1}", size=26).next_to(frame.get_corner(DL), LEFT, buff=0.38).shift(0.15 * UP))
        with self.say("Real maps have hundreds of thousands of poses. Solving for all of them at once sounds "
                      "hopeless, until you look at the matrix that Gauss-Newton has to solve.") as tr:
            self.play(FadeIn(net), FadeIn(loop_spring), FadeIn(first_tag), FadeIn(last_tag), run_time=1.2)
            self.wait(max(0.1, tr.get_remaining_duration() - 4.0))
            self.play(Create(frame), FadeIn(caption), FadeIn(row_tags), run_time=1.8)

        band = [cells([(e.i, e.i), (e.j, e.j), (e.i, e.j), (e.j, e.i)], INK) for e in ODOM_EDGES]
        corners = cells([(CLOSURE.i, CLOSURE.j), (CLOSURE.j, CLOSURE.i)], EMPH)
        assert all(BLOCKS[e.i, e.j] and BLOCKS[e.j, e.i] and BLOCKS[e.i, e.i] and BLOCKS[e.j, e.j] for e in EDGES)
        rings = VGroup(*[Circle(radius=0.22, color=EMPH, stroke_width=3).move_to(c) for c in corners])
        with self.say("A spring connects only two poses, so it touches only the cells where those two meet. The "
                      "odometry chain fills a thin band along the diagonal. The loop closure adds two cells in the "
                      "far corners.") as tr:
            self.play(net.springs[0].animate.set_color(INK).set_stroke(width=5), FadeIn(band[0]), run_time=1.2)
            self.play(Indicate(band[0], color=INK, scale_factor=2.5), run_time=1.5)
            self.wait(max(0.1, tr.get_remaining_duration() - 8.4))
            self.play(LaggedStart(*[AnimationGroup(sp.animate.set_color(INK), FadeIn(b))
                                    for sp, b in zip(net.springs[1:], band[1:])], lag_ratio=0.3), run_time=4.0)
            self.wait(max(0.1, tr.get_remaining_duration() - 3.6))
            self.play(Indicate(loop_spring, color=EMPH, scale_factor=1.8), FadeIn(corners), Create(rings), run_time=1.6)
            self.play(Indicate(rings, color=EMPH, scale_factor=1.3), run_time=1.5)

        count = VGroup(T(f"{BLOCKS.sum()}", size=44, color=EMPH), T(f"of {BLOCKS.size} cells are filled", size=32))
        count.arrange(RIGHT, buff=0.25, aligned_edge=DOWN).next_to(frame, DOWN, buff=0.4)
        with self.say("Everything else is exactly zero: here, a hundred and twenty cells are filled out of sixteen "
                      "hundred.") as tr:
            self.wait(1.2)
            self.play(FadeIn(count, shift=0.2 * UP), run_time=1.2)
            self.play(Indicate(count[0], color=EMPH, scale_factor=1.25), run_time=max(1.0, tr.get_remaining_duration()))

        # the same pattern for a path twice as long, and twice as long again
        size, centres = 3.3, {40: np.array([-4.2, 0.4, 0]), 80: np.array([0.0, 0.4, 0]), 160: np.array([4.2, 0.4, 0])}

        def pattern(n):
            c = size / n
            corner_ul = centres[n] + np.array([-size / 2, size / 2, 0])
            filled = VGroup(*[Square(side_length=c).set_fill(INK, 1).set_stroke(INK, 0.5)
                              .move_to(corner_ul + np.array([(j + 0.5) * c, -(i + 0.5) * c, 0]))
                              for i, j in zip(*np.nonzero(PATTERNS[n]))])
            return VGroup(Square(side_length=size, color=MUTED, stroke_width=2).move_to(centres[n]), filled)

        first = VGroup(frame, *band, corners)
        longer = {n: pattern(n) for n in (80, 160)}
        sizes = {n: T(f"{n} poses", size=30, color=MUTED).move_to(centres[n] + (size / 2 + 0.45) * DOWN) for n in PATTERNS}
        shares = {n: T(f"{FILLED[n]:.2f}".rstrip("0").rstrip(".") + "% filled", size=36, color=EMPH)
                  .move_to(centres[n] + (size / 2 + 1.05) * DOWN) for n in PATTERNS}
        with self.say("Make the path twice as long, and twice as long again. The band gets longer, but no wider, so "
                      "the filled share keeps falling: seven and a half percent, then under four, then under two. "
                      "Sparse systems like this can be solved fast, and that is why this method scales.") as tr:
            self.play(*[FadeOut(m) for m in (net, loop_spring, first_tag, last_tag, caption, row_tags, rings, count)],
                      run_time=0.7)
            self.play(first.animate.scale(size / side).move_to(centres[40]), run_time=1.0)
            self.play(FadeIn(sizes[40]), FadeIn(longer[80]), FadeIn(sizes[80]), run_time=1.0)
            self.play(FadeIn(longer[160]), FadeIn(sizes[160]), run_time=1.0)
            self.wait(max(0.1, tr.get_remaining_duration() - 9.9))
            for n in PATTERNS:
                self.play(FadeIn(shares[n], shift=0.2 * UP), run_time=1.3)
            self.wait(max(0.1, tr.get_remaining_duration() - 3.5))
            self.play(LaggedStart(*[Indicate(shares[n], color=EMPH, scale_factor=1.15) for n in PATTERNS], lag_ratio=0.4),
                      run_time=2.5)
            self.wait(max(0.1, tr.get_remaining_duration()))
        self.wait(1.0)
