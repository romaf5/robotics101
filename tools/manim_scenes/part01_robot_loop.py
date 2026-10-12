"""Part 1 - the robot loop.

Hook: an arm replays its motor commands, is knocked on the way, and misses without knowing.  Act 1: the loop
assembles box by box around the arm (sense, estimate, plan, control, act), then runs closed and recovers from the
same knock; the model takes the middle.  Act 2: the arm's two angles become a point in a square whose edges wrap.
Act 3: a disc on the table becomes a wall with two hooks in that square, and the way past it leads through the
edge.  Act 4: the loop as the map of the course.

The loop that moves the arm is simulated here with the same five steps as the notebook's section 1.1, and the
obstacle is computed on a grid as in 1.3.  The facts that the narration states in words are asserted below.
"""
from style import *
from r101.geometry import wrap_angle
from r101.kinematics import fk_planar

# ---- the arm and its task (the notebook's numbers: metres, radians)
L = np.array([1.0, 0.8])
Q_START, Q_GOAL = np.deg2rad([-30.0, 60.0]), np.deg2rad([70.0, 50.0])
HAND_GOAL = fk_planar(Q_GOAL, L)[-1]
DT, MOVE_TIME, GAIN, WINDOW = 0.01, 2.0, 8.0, 5
NOISE = np.deg2rad(4.0)                        # larger than the notebook's 2 degrees, so that the jitter can be seen
KNOCK, KNOCK_AT = np.deg2rad([-25.0, 0.0]), 1.0
assert round(1 / DT) == 100                    # "a hundred times every second"


def plan(t):
    """Where the arm should be at time t: a straight line in joint angles, covered in MOVE_TIME."""
    s = min(t / MOVE_TIME, 1.0)
    return (1 - s) * Q_START + s * Q_GOAL


def simulate(feedback, knock, seconds=3.4, seed=3):
    """The loop of section 1.1.  Returns arrays with one row per step: true angles, reading, estimate, plan."""
    rng = np.random.default_rng(seed)
    q, readings = Q_START.copy(), []
    log = {name: [] for name in ("q", "reading", "est", "plan")}
    for k in range(round(seconds / DT)):
        t = k * DT
        if knock and k == round(KNOCK_AT / DT):
            q = q + KNOCK
        readings.append(q + rng.normal(0.0, NOISE, size=2))                    # sense
        est = np.mean(readings[-WINDOW:], axis=0)                              # estimate
        ref = plan(t)                                                          # plan
        command = GAIN * (ref - est) if feedback else (plan(t + DT) - ref) / DT   # control
        for name, value in zip(log, (q, readings[-1], est, ref)):
            log[name].append(value)
        q = q + DT * command                                                   # act
    return {name: np.array(values) for name, values in log.items()}


def miss(run):
    """Distance (metres) between the hand at the end of a run and the goal."""
    return np.linalg.norm(fk_planar(run["q"][-1], L)[-1] - HAND_GOAL)


REPLAY, REPLAY_KNOCKED, CLOSED_KNOCKED = simulate(False, False), simulate(False, True), simulate(True, True)
K_KNOCK = round(KNOCK_AT / DT)
assert miss(REPLAY) < 1e-6                      # "It works."
assert miss(REPLAY_KNOCKED) > 0.5               # "nowhere near its goal"
assert miss(CLOSED_KNOCKED) < 0.05              # "the loop steers the hand back"
assert np.abs(CLOSED_KNOCKED["reading"] - CLOSED_KNOCKED["q"]).mean() > 1.3 * np.abs(
    CLOSED_KNOCKED["est"] - CLOSED_KNOCKED["q"])[300:].mean()                   # "a steadier guess"
Q_SNAP = plan(0.5)                              # the plan's pose half a second in: the snapshot of the plan step

# ---- the obstacle (section 1.3) and its image in configuration space
DISC, DISC_R = np.array([0.6, 0.6]), 0.15


def link_hits(q):
    """For each link of the arm at q: does it touch the disc?"""
    P = fk_planar(q, L)
    out = []
    for a, b in zip(P[:-1], P[1:]):
        s = np.clip((DISC - a) @ (b - a) / ((b - a) @ (b - a)), 0.0, 1.0)
        out.append(bool(np.linalg.norm(a + s * (b - a) - DISC) <= DISC_R))
    return out


N_GRID = 120
GRID = -np.pi + (np.arange(N_GRID) + 0.5) * 2 * np.pi / N_GRID                  # cell centres from -180 to 180 degrees
BLOCKED = np.array([[any(link_hits([q1, q2])) for q1 in GRID] for q2 in GRID])  # [row: elbow, column: shoulder]
WALL = BLOCKED.all(axis=0)                                                      # columns where no elbow angle helps
assert WALL.any() and all(link_hits([q1, 0.3])[0] for q1 in GRID[WALL])         # the wall: the first link on the disc
HOOKS = BLOCKED.any(axis=0) & ~WALL
assert HOOKS[:np.argmax(WALL)].any() and HOOKS[np.argmax(WALL):].any()          # "two hooks": one on each side
STRAIGHT = np.linspace(Q_START, Q_GOAL, 200)
OTHER_WAY = np.linspace(Q_START, Q_GOAL - [2 * np.pi, 0.0], 520)
K_HIT = next(k for k, q in enumerate(STRAIGHT) if any(link_hits(q)))            # "the arm hits the disc"
assert not any(any(link_hits(q)) for q in OTHER_WAY)                            # "and touches nothing"
assert wrap_angle(OTHER_WAY[:, 0]).min() < -3.1                                 # it leaves through the left edge
Q_SCAN, Q_WALL = GRID[np.argmax(WALL) + np.sum(WALL) + 7], GRID[np.argmax(WALL) + np.sum(WALL) // 2]
assert BLOCKED[:, np.argmin(np.abs(GRID - Q_SCAN))].any() and not WALL[np.argmin(np.abs(GRID - Q_SCAN))]

# ---- the map: which boxes each stretch of the course lights (from style.LOOP)
STRETCHES = [(2, 5, "geometry and physics"), (6, 9, "control"), (10, 13, "planning, estimation, perception"),
             (14, 21, "learning")]
LIT_BY = [set().union(*[LOOP[p] for p in range(a, b + 1)]) for a, b, _ in STRETCHES]
assert LIT_BY[0] == {"model"} and LIT_BY[1] == {"plan", "control"} and LIT_BY[2] == {"plan", "estimate", "sense"}
assert LIT_BY[3] >= {"sense", "estimate", "plan", "control"}                    # "several of these boxes at once"

# ---- layout of the acts with the arm on the left and the square on the right
ARM_B, ARM_S = np.array([-3.7, -0.3, 0.0]), 1.4
SQ, SIDE = np.array([3.55, 0.3, 0.0]), 4.4


def on_table(xy, base=ARM_B, scale=ARM_S):
    """Task-space metres -> the screen."""
    return np.asarray(base, float) + scale * np.array([xy[0], xy[1], 0.0])


def in_square(q):
    """A configuration -> its point in the square (angles wrapped to [-180, 180) degrees)."""
    w = wrap_angle(np.asarray(q, float))
    return SQ + SIDE * np.array([w[0], w[1], 0.0]) / (2 * np.pi)


def ghost(q, color, base, scale, width=4, opacity=1.0):
    """The arm at q as two plain lines: a reading, an estimate or a plan drawn over the real arm."""
    P = [on_table(p, base, scale) for p in fk_planar(q, L)]
    return VGroup(*[Line(a, b, color=color, stroke_width=width).set_cap_style(CapStyleType.ROUND)
                    for a, b in zip(P[:-1], P[1:])]).set_opacity(opacity)


def knock_mark(center, age):
    """A ring that spreads and fades (age from 0 to 1; invisible before 0 and after 1)."""
    a = float(np.clip(age, 0.0, 1.0))
    visible = 0.0 < age < 1.0
    ring = Circle(radius=0.2 + 0.5 * a, color=EMPH, stroke_width=6).move_to(center)
    return ring.set_stroke(opacity=(1.0 - a) if visible else 0.0)


def trail(qs, color=Q_C, width=4):
    """The path of the point through the square: two polylines, split where it crosses an edge (the second is a
    single point while the path has not wrapped), so that its structure is the same on every frame."""
    pts = [in_square(q) for q in qs]
    jumps = [k for k in range(1, len(pts)) if np.linalg.norm(pts[k] - pts[k - 1]) > SIDE / 2]
    cut = jumps[0] if jumps else len(pts)
    first, second = pts[:cut], pts[cut:] or [pts[-1]]
    pieces = VGroup()
    for piece in (first, second):
        piece = piece if len(piece) > 1 else [piece[0], piece[0]]
        pieces.add(VMobject(color=color, stroke_width=width).set_points_as_corners(piece))
    return pieces


class Part01(R101Scene):
    def construct(self):
        title_card(self, 1)
        self.hook()
        self.the_loop()
        self.two_numbers()
        self.obstacle()
        self.course_map()
        with self.say("A robot is a loop that senses, decides and acts, over and over. And in configuration space, "
                      "the whole robot is a single point.") as tr:
            takeaway(self, "A robot is a loop, and its pose is one point.", keep=[self.header],
                     hold=max(2.0, tr.duration - 1.2))
        with self.say("Every part from here on fills in one box of this loop. Next comes the first piece of the "
                      "model: rotations and frames, the language for where things are."):
            loop_outro(self, 1)

    # ------------------------------------------------------------------------------------- hook
    def hook(self):
        base, s = np.array([-3.6, -1.3, 0.0]), 1.5
        arm = planar_arm(Q_START, L, base=base, scale=s)
        goal = Circle(radius=0.26, color=X_C, stroke_width=5).move_to(on_table(HAND_GOAL, base, s))
        goal_tag = label("goal", size=28, color=X_C).next_to(goal, LEFT, buff=0.2)

        def replay(run, last, knocked):
            def build(alpha):
                k = int(round(alpha * last))
                where = on_table(fk_planar(run["q"][K_KNOCK - 1], L)[-1], base, s)
                age = (k - K_KNOCK) / 45 if knocked else -1.0
                return VGroup(planar_arm(run["q"][k], L, base=base, scale=s), knock_mark(where, age))
            return build

        stage = VGroup(arm, knock_mark(ORIGIN, -1.0))
        with self.say("Here is a robot arm with two joints. Its job is to move its hand to this spot. Suppose we "
                      "work out the right motor commands in advance, and simply play them back.") as tr:
            self.play(FadeIn(stage), run_time=1.2)
            self.wait(1.6)
            self.play(Create(goal), FadeIn(goal_tag), run_time=1.0)
            self.play(Indicate(goal, color=X_C, scale_factor=1.4), run_time=1.0)
            self.wait(max(0.1, tr.get_remaining_duration() - 3.4))
            self.play(rebuild(stage, replay(REPLAY, 220, False), rate_func=linear), run_time=3.2)

        end = REPLAY_KNOCKED["q"][260]
        hand_end = on_table(fk_planar(end, L)[-1], base, s)
        gap = DashedLine(hand_end, goal.get_center(), color=X_C, stroke_width=3, dash_length=0.1)
        off = label(f"{100 * miss(REPLAY_KNOCKED):.0f} cm off", size=28, color=X_C).move_to(hand_end + np.array([1.05, 0.45, 0.0]))
        with self.say("It works. Now play the same commands again, and give the arm a knock on the way. The "
                      "playback finishes exactly as before, and the hand ends up nowhere near its goal.") as tr:
            self.play(Indicate(goal, color=X_C, scale_factor=1.3), run_time=0.9)
            self.play(rebuild(stage, lambda al: VGroup(planar_arm(Q_GOAL + al * (Q_START - Q_GOAL), L, base=base, scale=s),
                                                       knock_mark(ORIGIN, -1.0))), run_time=1.3)
            self.wait(max(0.1, tr.get_remaining_duration() - 6.6))
            self.play(rebuild(stage, replay(REPLAY_KNOCKED, 260, True), rate_func=linear), run_time=4.2)
            self.play(Create(gap), FadeIn(off), run_time=1.0)

        question = T("How would it know?", size=46, color=LIT_C).move_to([3.0, 0.9, 0])
        steps = T("look, compare, correct", size=36, color=EMPH).next_to(question, DOWN, buff=0.7)
        with self.say("The machine has no idea that it missed. How would it know? It would have to look at what "
                      "actually happened, and correct. That is what makes a machine a robot. So let us build "
                      "that, one step at a time.") as tr:
            self.play(Indicate(off, color=X_C, scale_factor=1.2), run_time=1.6)
            self.wait(0.5)
            self.play(Write(question), run_time=1.4)
            self.wait(1.0)
            self.play(FadeIn(steps, shift=0.2 * UP), run_time=1.2)
            self.wait(max(0.1, tr.get_remaining_duration() - 4.5))
            self.play(Indicate(steps, color=EMPH, scale_factor=1.08), run_time=1.5)
        end_act(self)

    # ------------------------------------------------------------------------------------- act 1: the loop
    def the_loop(self):
        down = 0.15 * DOWN
        D, lit, dark = loop_diagram().shift(down), loop_diagram(LOOP_BOXES + ("model",)).shift(down), loop_diagram().shift(down)
        base, s = np.array([-0.45, -1.0, 0.0]), 1.1

        def light(*names):
            """Animations that leave exactly the boxes in `names` lit (among the five boxes of the ring)."""
            return [Transform(D.boxes[k], (lit if k in names else dark).boxes[k].copy()) for k in LOOP_BOXES
                    if self.lit_now.get(k, False) != (k in names)], {k: k in names for k in LOOP_BOXES}

        def step(name, *more, run_time=1.0):
            """Bring in (or re-light) the box `name` alone, with `more` animations beside it."""
            anims, state = light(name)
            self.lit_now = state
            self.play(*anims, *more, run_time=run_time)

        self.lit_now = {}
        for k in LOOP_BOXES:                                     # the boxes come in one at a time: start them invisible
            D.boxes[k].set_opacity(0)
        big_base, big = np.array([-1.3, 0.2, 0.0]), 2.4        # steps one and two are shown close up
        arm = planar_arm(Q_START, L, base=big_base, scale=big)

        def tagged(text, color, at, side, to):
            """A tag at `at` with a thin leader line from its `side` to the thing it names, at `to`."""
            tag = label(text, size=28, color=color).move_to(at)
            return VGroup(tag, Line(tag.get_edge_center(side) + 0.1 * side, to, color=MUTED, stroke_width=2))

        rng = np.random.default_rng(1)
        readings = Q_START + rng.normal(0.0, NOISE, size=(60, 2))
        estimates = np.array([readings[max(0, k - WINDOW + 1):k + 1].mean(axis=0) for k in range(len(readings))])

        def cloud(k):
            """The last eight readings up to number k, each a thin arm with dots at its elbow and hand: older ones
            fainter, the newest in white.  A neutral colour: a reading is not yet an estimate."""
            g = VGroup()
            for age in range(7, -1, -1):
                P = [on_table(pt, big_base, big) for pt in fk_planar(readings[max(k - age, 0)], L)]
                color, opacity = (INK, 1.0) if age == 0 else (MUTED, 0.95 - 0.07 * age)
                g.add(VGroup(Line(P[0], P[1]), Line(P[1], P[2])).set_stroke(color, 2.5, opacity),
                      Dot(P[1], radius=0.07, color=color).set_opacity(opacity),
                      Dot(P[2], radius=0.07, color=color).set_opacity(opacity))
            return g

        def believed(q, at=base, scale=s):
            """The estimate, in the estimate colour: the arm at q as two lines with a dot at the elbow and the hand."""
            P = [on_table(pt, at, scale) for pt in fk_planar(q, L)]
            return VGroup(ghost(q, EST_C, at, scale, width=5), Dot(P[1], radius=0.05 * scale, color=EST_C),
                          Dot(P[2], radius=0.05 * scale, color=EST_C))

        big_joints = [on_table(pt, big_base, big) for pt in fk_planar(Q_START, L)]
        seen = cloud(0)
        seen_tag = tagged("readings", MUTED, big_joints[2] + np.array([1.5, 1.0, 0]), LEFT, big_joints[2] + np.array([0.3, 0.25, 0]))
        with self.say("Step one: sense. A sensor on each joint reports its angle. The readings are never exact. "
                      "They jitter around the truth.") as tr:
            self.add(D.boxes["sense"])
            step("sense", FadeIn(arm))
            self.wait(1.2)
            self.play(FadeIn(seen), FadeIn(seen_tag), run_time=0.6)
            self.play(rebuild(seen, lambda al: cloud(int(al * 27)), rate_func=linear),
                      run_time=max(1.0, tr.get_remaining_duration()))

        guess = believed(estimates[27], big_base, big)
        guess_tag = tagged("estimate", EST_C, big_joints[1] + np.array([1.3, -0.8, 0]), LEFT, big_joints[1] + np.array([0.12, -0.12, 0]))
        both = VGroup(seen, guess)
        with self.say("Step two: estimate. Average the last few readings, and you get a steadier guess of where "
                      "the arm really is.") as tr:
            self.add(D.boxes["estimate"])
            step("estimate", Create(D.arrows[0]))
            self.play(FadeIn(guess), FadeIn(guess_tag), run_time=0.6)
            self.play(rebuild(both, lambda al: VGroup(cloud(28 + int(al * 31)),
                                                      believed(estimates[28 + int(al * 31)], big_base, big)),
                              rate_func=linear), run_time=max(1.0, tr.get_remaining_duration()))

        hand_path = VMobject(color=X_C, stroke_width=3).set_points_as_corners(
            [on_table(fk_planar(plan(t), L)[-1], base, s) for t in np.linspace(0, MOVE_TIME, 60)])
        hand_path = DashedVMobject(hand_path, num_dashes=30)
        goal = Circle(radius=0.2, color=X_C, stroke_width=4).move_to(on_table(HAND_GOAL, base, s))
        wanted = ghost(Q_START, REF_C, base, s, width=4)
        have = [on_table(pt, base, s) for pt in fk_planar(estimates[-1], L)]
        want = [on_table(pt, base, s) for pt in fk_planar(Q_SNAP, L)]
        small_tag = tagged("estimate", EST_C, have[1] + np.array([0.45, -0.5, 0]), UP, have[1] + np.array([0.05, -0.1, 0]))
        plan_tag = tagged("plan", REF_C, [2.0, 0.0, 0], LEFT, want[2] + np.array([0.1, 0.03, 0]))
        pair = VGroup(arm, guess)

        def shrinking(al):                                       # from the close-up to the arm's place inside the ring
            at, scale = big_base + al * (base - big_base), big + al * (s - big)
            return VGroup(planar_arm(Q_START, L, base=at, scale=scale), believed(estimates[-1], at, scale))

        with self.say("Step three: plan. Decide where the arm should be at each moment on its way to the "
                      "goal.") as tr:
            self.add(D.boxes["plan"])
            step("plan", Create(D.arrows[1]), FadeOut(seen), FadeOut(seen_tag), FadeOut(guess_tag), rebuild(pair, shrinking),
                 run_time=1.4)
            self.play(Create(hand_path), FadeIn(goal), FadeIn(small_tag), run_time=1.2)
            self.play(FadeIn(wanted), run_time=0.4)
            self.play(rebuild(wanted, lambda al: ghost(Q_START + al * (Q_SNAP - Q_START), REF_C, base, s, width=4)),
                      run_time=max(1.0, tr.get_remaining_duration() - 0.6))
            self.play(FadeIn(plan_tag), run_time=0.5)

        commands = VGroup(*[Arrow(have[i], want[i], buff=0.06, color=EMPH, stroke_width=6, tip_length=0.2,
                                  max_tip_length_to_length_ratio=0.5, max_stroke_width_to_length_ratio=20)
                            for i in (1, 2)])                       # from where the arm is believed to be to the plan
        command_tag = tagged("command", EMPH, [2.3, -0.62, 0], LEFT, commands[1].get_center() + 0.1 * RIGHT)
        with self.say("Step four: control. Compare the plan with the estimate. The difference becomes a command "
                      "for each motor.") as tr:
            self.add(D.boxes["control"])
            step("control", Create(D.arrows[2]))
            self.play(Indicate(wanted, color=REF_C, scale_factor=1.05), Indicate(guess, color=EST_C, scale_factor=1.05),
                      run_time=1.6)
            self.wait(max(0.1, tr.get_remaining_duration() - 2.6))
            self.play(LaggedStart(*[Create(c) for c in commands], lag_ratio=0.4), FadeIn(command_tag), run_time=1.6)

        with self.say("Step five: act. The motors turn, the arm moves, the world changes. And the sensors read it "
                      "again.") as tr:
            self.add(D.boxes["act"])
            step("act", Create(D.arrows[3]), FadeOut(small_tag), FadeOut(plan_tag), FadeOut(command_tag))
            self.play(arm_to(arm, Q_SNAP), rebuild(guess, lambda al: believed(estimates[-1] + al * (Q_SNAP - estimates[-1]))),
                      FadeOut(commands), run_time=1.8)
            self.play(Create(D.arrows[4]), FadeIn(D.world), run_time=1.0)
            self.wait(max(0.1, tr.get_remaining_duration() - 1.4))
            step("sense", Create(D.arrows[5]), run_time=1.2)

        run, last = CLOSED_KNOCKED, len(CLOSED_KNOCKED["q"]) - 1
        knock_at = on_table(fk_planar(run["q"][K_KNOCK - 1], L)[-1], base, s)
        knock_tag = label("a knock", size=26, color=EMPH).move_to(knock_at + np.array([1.35, -0.35, 0]))

        def running(alpha):
            k = int(round(alpha * last))
            return VGroup(ghost(run["plan"][k], REF_C, base, s, width=4), planar_arm(run["q"][k], L, base=base, scale=s),
                          ghost(run["est"][k], EST_C, base, s, width=3), knock_mark(knock_at, (k - K_KNOCK) / 40),
                          knock_tag.copy().set_opacity(1.0 if K_KNOCK <= k < K_KNOCK + 90 else 0.0))

        def cycling(group, alpha):                                   # the five boxes light up in turn, round and round
            active = LOOP_BOXES[int(alpha * 5 * 14) % 5]
            for k in LOOP_BOXES:
                D.boxes[k].become((lit if k == active else dark).boxes[k])

        live = running(0.0)
        ring = VGroup(*[D.boxes[k] for k in LOOP_BOXES])
        with self.say("Five steps in a circle, a hundred times every second. Now give the arm the same knock as "
                      "before. The error shows up in the very next readings, and the loop steers the hand back to "
                      "the plan.") as tr:
            self.play(arm_to(arm, Q_START), FadeOut(guess), FadeOut(wanted), run_time=1.0)
            self.remove(arm)
            self.add(live)
            self.play(rebuild(live, running, rate_func=linear), UpdateFromAlphaFunc(ring, cycling, rate_func=linear),
                      run_time=max(6.0, tr.get_remaining_duration() - 0.3))
        for k in LOOP_BOXES:
            D.boxes[k].become(dark.boxes[k])

        mini_base, ms = np.array([-0.75, -1.85, 0.0]), 0.7
        q_mini = np.deg2rad([25.0, 40.0])
        mini = planar_arm(q_mini, L, base=mini_base, scale=ms)
        with self.say("In the middle sits what every box relies on: a model of the robot. Its first job is to say "
                      "how the joint angles relate to where the hand is.") as tr:
            self.play(FadeOut(live), FadeOut(hand_path), FadeOut(goal), run_time=0.8)
            self.play(FadeIn(D.model), run_time=0.8)
            self.play(Transform(D.model, lit.model.copy()), run_time=0.8)
            self.wait(max(0.1, tr.get_remaining_duration() - 4.6))
            self.play(FadeIn(mini), run_time=0.8)
            self.play(Indicate(mini.rings, color=Q_C, scale_factor=1.5), run_time=1.2)
            self.play(Indicate(mini.ee, color=X_C, scale_factor=1.7), run_time=1.4)
        self.wait(0.6)
        end_act(self)

    # ------------------------------------------------------------------------------------- acts 2 and 3: shared stage
    def square(self):
        """The square of configurations with its tick labels and axis names."""
        frame = Square(side_length=SIDE, color=MUTED, stroke_width=3).move_to(SQ)
        cross = VGroup(Line(SQ + SIDE / 2 * LEFT, SQ + SIDE / 2 * RIGHT), Line(SQ + SIDE / 2 * DOWN, SQ + SIDE / 2 * UP))
        cross.set_stroke(FAINT, 2)
        ticks = VGroup()
        for value in (-180, 0, 180):
            f = value / 360 * SIDE
            ticks.add(label(f"{value}°".replace("-", "−"), size=26).next_to(SQ + np.array([f, -SIDE / 2, 0]), DOWN, buff=0.15))
            ticks.add(label(f"{value}°".replace("-", "−"), size=26).next_to(SQ + np.array([-SIDE / 2, f, 0]), LEFT, buff=0.15))
        names = VGroup(T("shoulder angle", size=28, color=Q_C).next_to(frame, DOWN, buff=0.62),
                       T("elbow angle", size=28, color=Q_C).rotate(PI / 2).next_to(frame, LEFT, buff=1.05))
        g = VGroup(cross, frame, ticks, names)
        g.frame = frame
        return g

    def angle_marks(self, q, base=ARM_B):
        """The two joint angles drawn on the arm: a dashed reference line and an arc at each joint."""
        w = wrap_angle(np.asarray(q, float))
        P = [on_table(p, base) for p in fk_planar(q, L)]
        along = (P[1] - P[0]) / np.linalg.norm(P[1] - P[0])
        refs = VGroup(DashedLine(P[0], P[0] + 1.0 * RIGHT, color=MUTED, stroke_width=2, dash_length=0.08),
                      DashedLine(P[1], P[1] + 0.9 * along, color=MUTED, stroke_width=2, dash_length=0.08))
        arcs = VGroup(Arc(radius=0.6, start_angle=0, angle=w[0] or 1e-3, arc_center=P[0], color=Q_C, stroke_width=5),
                      Arc(radius=0.5, start_angle=q[0], angle=w[1] or 1e-3, arc_center=P[1], color=Q_C, stroke_width=5))
        return VGroup(refs, arcs)

    def number_spots(self, q, base=ARM_B):
        """Where the two angle read-outs sit: beside each arc, just outside it on the side of its dashed reference
        line, where no link can be (inside a narrow angle the number would sit on the link)."""
        w = wrap_angle(np.asarray(q, float))
        P = [on_table(p, base) for p in fk_planar(q, L)]
        side = -np.deg2rad([40.0, 24.0]) * np.tanh(w / 0.15)     # below the reference line for a positive angle
        at, far = [side[0], q[0] + side[1]], [1.15, 1.2]         # (the shoulder's sits clear of the ground line)
        return [P[i] + far[i] * np.array([np.cos(at[i]), np.sin(at[i]), 0.0]) for i in range(2)]

    def two_numbers(self):
        q0 = np.deg2rad([20.0, 40.0])
        centre = ARM_B + np.array([3.0, 0.0, 0.0])               # the arm starts mid-screen and makes room for the square
        arm = planar_arm(q0, L, base=centre, scale=ARM_S)
        marks = self.angle_marks(q0, centre)
        numbers = VGroup(*[Integer(0, unit=r"^\circ", font_size=38, color=Q_C) for _ in range(2)])

        def show_numbers(q, base=ARM_B):
            for number, value, spot in zip(numbers, np.rad2deg(wrap_angle(np.asarray(q, float))),
                                           self.number_spots(q, base)):
                number.set_value(value).move_to(spot)

        show_numbers(q0, centre)
        with self.say("How many numbers does it take to describe this arm's pose? Exactly two: the angle of the "
                      "shoulder, and the angle of the elbow. The arm has two degrees of freedom.") as tr:
            self.play(FadeIn(arm), run_time=1.0)
            self.wait(max(0.1, tr.get_remaining_duration() - 8.4))
            self.play(Create(marks[0][0]), Create(marks[1][0]), FadeIn(numbers[0]), run_time=1.4)
            self.wait(0.6)
            self.play(Create(marks[0][1]), Create(marks[1][1]), FadeIn(numbers[1]), run_time=1.4)
            self.wait(max(0.1, tr.get_remaining_duration() - 2.4))
            self.play(Indicate(numbers, color=Q_C, scale_factor=1.25), run_time=1.6)

        sq = self.square()
        dot = Dot(in_square(q0), radius=0.11, color=Q_C)
        drops = VGroup(                                           # the dot is two numbers: read them off the axes
            DashedLine(dot.get_center(), [dot.get_x(), SQ[1] - SIDE / 2, 0], color=Q_C, stroke_width=2, dash_length=0.08),
            DashedLine(dot.get_center(), [SQ[0] - SIDE / 2, dot.get_y(), 0], color=Q_C, stroke_width=2, dash_length=0.08))
        stage = VGroup(marks, arm)                                # the trail and the dot join it once the square is there
        self.remove(marks, arm)
        self.add(stage)

        def move(qa, qb, **kw):
            """The arm, its angle marks, its point in the square and the point's trail, from qa to qb."""
            qa, qb = np.asarray(qa, float), np.asarray(qb, float)

            def build(alpha):
                q = qa + alpha * (qb - qa)
                return VGroup(self.angle_marks(q), planar_arm(q, L, base=ARM_B, scale=ARM_S),
                              trail(np.linspace(qa, q, 160)), Dot(in_square(q), radius=0.11, color=Q_C))

            def follow(m, alpha):
                show_numbers(qa + alpha * (qb - qa))
            return [rebuild(stage, build, **kw), UpdateFromAlphaFunc(numbers, follow, **kw)]

        stops = np.deg2rad([[20.0, 40.0], [100.0, -60.0], [35.0, 95.0], [60.0, 80.0]])
        with self.say("So draw those two angles on two axes. Every pose of the arm is now a single point in this "
                      "square. Move the arm, and the point moves. This square is the arm's configuration "
                      "space.") as tr:
            slide = lambda al: centre + al * (ARM_B - centre)
            self.play(rebuild(VGroup(marks, arm), lambda al: VGroup(self.angle_marks(q0, slide(al)),
                                                                   planar_arm(q0, L, base=slide(al), scale=ARM_S))),
                      UpdateFromAlphaFunc(numbers, lambda m, al: show_numbers(q0, slide(al))), run_time=1.2)
            self.play(FadeIn(sq), run_time=1.0)
            self.play(TransformFromCopy(numbers[0], dot), TransformFromCopy(numbers[1], dot.copy().set_opacity(0)),
                      run_time=1.4)
            stage.add(trail([q0]), dot)
            self.play(Create(drops), run_time=0.4)
            self.wait(max(0.1, tr.get_remaining_duration() - 7.3))   # 7.3: fade 0.3, moves 5.4, "configuration space" 1.6
            self.play(FadeOut(drops), run_time=0.3)
            self.play(*move(stops[0], stops[1]), run_time=2.0)
            self.play(*move(stops[1], stops[2]), run_time=2.0)
            self.play(*move(stops[2], stops[3]), run_time=1.4)
            name = T("configuration space", size=32, color=Q_C).next_to(sq.frame, UP, buff=0.25)
            self.play(Write(name), run_time=max(1.0, tr.get_remaining_duration()))

        turn_to = stops[3] + np.deg2rad([290.0, -30.0])
        edges = VGroup(*[Line(SQ + np.array([sx * SIDE / 2, -SIDE / 2, 0]), SQ + np.array([sx * SIDE / 2, SIDE / 2, 0]),
                              color=EMPH, stroke_width=7) for sx in (1, -1)])
        with self.say("Keep turning the shoulder the same way. The arm moves smoothly, but the point runs off the "
                      "right edge and comes back in on the left. The two edges are the same place.") as tr:
            self.play(*move(stops[3], turn_to, rate_func=linear), run_time=max(6.0, tr.get_remaining_duration() - 3.0))
            self.play(Create(edges[0]), Create(edges[1]), run_time=1.0)
            self.play(Indicate(edges, color=EMPH, scale_factor=1.03), run_time=1.4)
        self.wait(0.5)
        end_act(self)

    # ------------------------------------------------------------------------------------- act 3: the obstacle
    def obstacle(self):
        cell = SIDE / N_GRID
        corner = SQ - np.array([SIDE / 2, SIDE / 2, 0.0])

        def column(j, upto=N_GRID):
            """The forbidden cells of column j as rectangles, one per run of blocked rows, shown up to row `upto`."""
            rows = np.flatnonzero(BLOCKED[:, j])
            runs = np.split(rows, np.flatnonzero(np.diff(rows) > 1) + 1) if len(rows) else []
            rects = VGroup()
            for r in runs:
                top = min(r[-1] + 1, max(upto, r[0]))
                rect = Rectangle(width=1.1 * cell, height=max((top - r[0]) * cell, 1e-3))
                rect.set_fill(EMPH, 0.85 if top > r[0] else 0.0).set_stroke(width=0)
                rects.add(rect.move_to(corner + np.array([(j + 0.5) * cell, (r[0] + top) / 2 * cell, 0.0])))
            return rects

        def arm_at(q):
            arm = planar_arm(q, L, base=ARM_B, scale=ARM_S)
            for link, hit in zip(arm.links, link_hits(q)):
                if hit:
                    link.set_color(EMPH)
            return arm

        sq = self.square()
        arm = arm_at(Q_START)
        disc = Circle(radius=DISC_R * ARM_S).set_fill(EMPH, 0.9).set_stroke(EMPH, 2).move_to(on_table(DISC))
        dot = Dot(in_square(Q_START), radius=0.11, color=Q_C)
        ask = T("?", size=64, color=EMPH).move_to(SQ)
        with self.say("Now put an obstacle on the table: a disc. For the arm, it is a round thing in the way. What "
                      "is it for the point?") as tr:
            self.play(FadeIn(arm), FadeIn(sq), FadeIn(dot), run_time=1.2)
            self.play(GrowFromCenter(disc), run_time=1.0)
            self.play(Indicate(disc, color=EMPH, scale_factor=1.3), run_time=1.2)
            self.wait(max(0.1, tr.get_remaining_duration() - 2.2))
            self.play(Indicate(dot, color=Q_C, scale_factor=1.8), FadeIn(ask), run_time=1.4)
        self.play(FadeOut(ask), run_time=0.4)

        def scan(q1):
            """Animation: hold the shoulder at q1 and sweep the elbow through a full turn, painting the collisions."""
            j = int(np.argmin(np.abs(GRID - q1)))
            x = corner[0] + (j + 0.5) * cell

            def build(alpha):
                q2 = -np.pi + alpha * (2 * np.pi - 1e-6)
                upto = int((q2 + np.pi) / (2 * np.pi) * N_GRID)
                q = np.array([GRID[j], q2])
                band = Rectangle(width=7 * cell, height=SIDE).set_fill(INK, 0.16).set_stroke(width=0)
                return VGroup(band.move_to([x, SQ[1], 0]),
                              column(j, upto), arm_at(q), Dot(in_square(q), radius=0.11, color=Q_C))
            return build, j

        self.remove(arm, dot)
        build, j_scan = scan(Q_SCAN)
        live = build(0.0)
        with self.say("Ask every point of the square one question: with these two angles, does the arm touch the "
                      "disc? Hold the shoulder here and sweep the elbow. Where the arm collides, the point is "
                      "forbidden.") as tr:
            self.add(live)
            self.play(rebuild(live, lambda al: VGroup(*build(0.0)[:2], arm_at(Q_START + al * (np.array([GRID[j_scan], -np.pi]) - Q_START)),
                                                      Dot(in_square(Q_START + al * (np.array([GRID[j_scan], -np.pi + 1e-6]) - Q_START)),
                                                          radius=0.11, color=Q_C))), run_time=2.0)
            self.wait(max(0.1, tr.get_remaining_duration() - 7.0))
            self.play(rebuild(live, build, rate_func=linear), run_time=6.6)
        painted = [column(j_scan)]
        self.remove(live)
        self.add(painted[0])

        build, j_wall = scan(Q_WALL)
        live = build(0.0)
        with self.say("With the first link lying across the disc, no elbow angle helps, and the whole column is "
                      "forbidden.") as tr:
            self.add(live)
            self.play(rebuild(live, build, rate_func=linear), run_time=max(4.0, tr.get_remaining_duration() - 0.2))
        painted.append(column(j_wall))
        self.remove(live)
        arm, dot = arm_at(Q_START), Dot(in_square(Q_START), radius=0.11, color=Q_C)
        self.add(painted[1], arm)

        blob = VGroup(*[column(j) for j in range(N_GRID) if j not in (j_scan, j_wall) and BLOCKED[:, j].any()])
        shape_tag = label("the disc, in configuration space", size=28, color=EMPH).next_to(sq.frame, UP, buff=0.25)
        with self.say("Do this for every column, and the disc turns into this shape: a wall with two hooks. It is "
                      "the same obstacle, seen from configuration space.") as tr:
            self.play(LaggedStart(*[FadeIn(c) for c in blob], lag_ratio=0.04), run_time=3.6)
            self.wait(max(0.1, tr.get_remaining_duration() - 3.4))
            self.play(Indicate(disc, color=EMPH, scale_factor=1.25), FadeIn(shape_tag), run_time=1.6)
        blob.add(*painted)

        goal = Circle(radius=0.24, color=X_C, stroke_width=5).move_to(on_table(HAND_GOAL))
        ends = VGroup(Dot(in_square(Q_START), radius=0.09, color=INK), Dot(in_square(Q_GOAL), radius=0.09, color=INK))
        end_tags = VGroup(label("start", size=26, color=INK).next_to(ends[0], DOWN, buff=0.15),
                          label("goal", size=26, color=INK).next_to(ends[1], DOWN, buff=0.15).shift(0.25 * RIGHT))
        line = Line(in_square(Q_START), in_square(Q_GOAL), color=MUTED, stroke_width=3)
        self.remove(arm)                       # before it joins the group: removing a member later would take it out
        stage = VGroup(arm, trail([Q_START]), dot)
        self.add(stage)

        def follow(path, **kw):
            def build(alpha):
                k = int(round(alpha * (len(path) - 1)))
                return VGroup(arm_at(path[k]), trail(path[:k + 1]), Dot(in_square(path[k]), radius=0.11, color=Q_C))
            return rebuild(stage, build, **kw)

        with self.say("Now moving the arm is a problem about a point. The straight path from start to goal runs "
                      "into the wall: the arm hits the disc.") as tr:
            self.play(FadeIn(ends), FadeIn(end_tags), FadeIn(goal), run_time=1.0)
            self.play(Create(line), run_time=1.2)
            self.wait(max(0.1, tr.get_remaining_duration() - 4.6))
            self.play(follow(STRAIGHT[:K_HIT + 6]), run_time=2.6)
            self.play(Flash(on_table(DISC), color=EMPH, flash_radius=0.5, line_length=0.3), run_time=1.0)
        with self.say("But the edges are the same place. So the point can leave on the left and come back on the "
                      "right. The arm swings round the other way, and touches nothing.") as tr:
            self.play(follow(STRAIGHT[:K_HIT + 6][::-1]), FadeOut(line), run_time=1.4)
            self.wait(max(0.1, tr.get_remaining_duration() - 8.2))
            self.play(follow(OTHER_WAY, rate_func=smooth), run_time=6.6)
            self.play(Indicate(goal, color=X_C, scale_factor=1.4), run_time=1.2)
        self.wait(0.6)
        end_act(self)

    # ------------------------------------------------------------------------------------- act 4: the map
    def course_map(self):
        scale, centre = 0.88, np.array([0.0, 0.6, 0.0])
        place = lambda d: d.scale(scale).move_to(centre)
        D, dark = place(loop_diagram()), place(loop_diagram())
        strip = part_strip(1).move_to([0, -3.1, 0])
        caption = T("you are here: Part 1", size=30).move_to([0, -2.45, 0])
        with self.say("This loop is also the map of the course. Each part ahead rebuilds one piece of it "
                      "properly.") as tr:
            self.play(FadeIn(D), run_time=1.2)
            self.play(FadeIn(strip), FadeIn(caption), run_time=1.0)
            self.play(Indicate(strip[0], color=LIT_C, scale_factor=1.6), run_time=1.2)
            self.wait(max(0.1, tr.get_remaining_duration() - 0.2))

        def show(i, run_time=1.2):
            """Light the boxes of stretch i and the dots of its Parts, and name it."""
            first, last, what = STRETCHES[i]
            target = place(loop_diagram(LIT_BY[i]))
            new = T(f"Parts {first} to {last} · {what}", size=30).move_to(caption)
            anims = [Transform(D.boxes[k], target.boxes[k]) for k in D.boxes]
            anims += [strip[p - 1].animate.set_color(EMPH if first <= p <= last else MUTED) for p in range(1, last + 1)]
            self.play(FadeOut(caption), run_time=0.3)
            self.play(*anims, FadeIn(new), run_time=run_time)
            return new

        with self.say("First the model in the middle: geometry, then physics.") as tr:
            caption = show(0)
            self.wait(max(0.1, tr.get_remaining_duration()))
        with self.say("Then control, and planning by optimisation. Then motion planning, estimation and "
                      "perception.") as tr:
            caption = show(1)
            self.wait(max(0.1, tr.get_remaining_duration() - 3.6))
            caption = show(2)
            self.wait(max(0.1, tr.get_remaining_duration()))
        with self.say("And in the last two notebooks, neural networks learn to do several of these boxes at "
                      "once.") as tr:
            caption = show(3)
            self.wait(max(0.1, tr.get_remaining_duration()))
        self.wait(0.5)
        end_act(self)
