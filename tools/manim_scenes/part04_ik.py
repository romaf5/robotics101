"""Part 4 - Jacobians and inverse kinematics.

Hook: forward kinematics the other way round; the two-link arm has two answers.  Act 1: turning one joint at a time
draws the columns of the Jacobian.  Act 2: a budget of joint speed buys an ellipse of hand velocities, which
collapses when the elbow straightens.  Act 3: inverse kinematics as iteration, step by step to a target.  Act 4: an
unreachable target throws the exact step across the room; damping tames it.  Act 5: the Panda, six rows and seven
columns, and the elbow swinging in the null space while the hand stays put.

Every number, arrow and arm pose on screen is computed by r101.kinematics when the scene renders.  The facts that
the narration states in words are asserted below, so the script cannot drift from the mathematics.
"""
from style import *
from r101.geometry import make_T, rotz, log_so3
from r101.kinematics import fk_planar, jacobian_planar, ik_planar_2link, manipulability, fk, jacobian, ik_dls
from r101.robots import load_panda, panda_chain, PANDA_HOME

L = np.array([1.0, 0.8])                              # the planar arm of the notebook: link lengths in metres


def tip(q):
    return fk_planar(q, L)[-1]


# ---- Hook: one target, two sets of joint angles
Q_FK = [np.deg2rad([75.0, 55.0]), np.deg2rad([40.0, -70.0]), np.deg2rad([110.0, -40.0])]   # poses of the FK demo
TARGET_HOOK = np.array([1.2, 0.9])
Q_PLUS, Q_MINUS = (ik_planar_2link(TARGET_HOOK, L, elbow=s) for s in (+1, -1))
assert np.allclose(tip(Q_PLUS), TARGET_HOOK) and np.allclose(tip(Q_MINUS), TARGET_HOOK)     # "it gives two"
assert not np.allclose(Q_PLUS, Q_MINUS)

# ---- Act 1: the columns of the Jacobian at one pose
Q_COL = np.deg2rad([30.0, 70.0])
J_COL = jacobian_planar(Q_COL, L)
assert np.linalg.norm(J_COL[:, 1]) < np.linalg.norm(J_COL[:, 0])                            # "its arrow is shorter"
for i in range(2):                                                                          # "at right angles to the line"
    assert abs(J_COL[:, i] @ (tip(Q_COL) - fk_planar(Q_COL, L)[i])) < 1e-12
Q_ELSEWHERE = [np.deg2rad([65.0, 35.0]), np.deg2rad([15.0, 100.0])]                         # "move the arm"

# ---- Act 2: the ellipse, and the elbow straightening
SHOULDER, BEND_0 = np.deg2rad(25.0), np.deg2rad(110.0)
J_STRAIGHT = jacobian_planar([SHOULDER, 0.0], L)
ALONG = np.array([np.cos(SHOULDER), np.sin(SHOULDER)])                                      # the direction of the straight arm
assert manipulability(J_STRAIGHT) < 1e-9                                                    # "it collapses into a line"
assert np.allclose(ALONG @ J_STRAIGHT, 0)                                                   # "not along the arm"
assert np.linalg.svd(J_STRAIGHT, compute_uv=False)[0] > 1                                   # "can still move sideways"


def iterate(step, q0, target, iters, max_error):
    """Repeat q <- q + step(J, e) with the error limited to max_error per step: (joint angles visited, errors)."""
    q, visited, errors = np.array(q0, float), [np.array(q0, float)], []
    for _ in range(iters):
        e = target - tip(q)
        errors.append(np.linalg.norm(e))
        e = e * min(1.0, max_error / max(errors[-1], 1e-12))
        q = q + step(jacobian_planar(q, L), e)
        visited.append(q.copy())
    errors.append(np.linalg.norm(target - tip(q)))
    return np.array(visited), np.array(errors)


def exact_step(J, e):
    return np.linalg.pinv(J) @ e


def damped_step(damping):
    return lambda J, e: J.T @ np.linalg.solve(J @ J.T + damping**2 * np.eye(2), e)


# ---- Act 3: iteration to a reachable target
Q_START = np.deg2rad([20.0, 30.0])
TARGET_IN = np.array([-0.4, 1.1])
IN_Q, IN_E = iterate(damped_step(0.1), Q_START, TARGET_IN, iters=6, max_error=0.5)
assert IN_E[-1] < 1e-3 and IN_E[2] > 0.5                                                    # "a few more steps": on target after six
assert len(IN_Q) == 7 and IN_E[3] > 0.3                    # steps 4 to 6 are taken on "a few more steps": still 0.4 m to go

# ---- Act 4: a target just out of reach
TARGET_OUT = np.array([1.9, 0.6])
CLOSEST = np.linalg.norm(TARGET_OUT) - L.sum()
assert CLOSEST > 0                                                                          # "just out of reach"
EX_Q, EX_E = iterate(exact_step, Q_START, TARGET_OUT, iters=6, max_error=0.2)
EX_MOVE = np.abs(np.diff(EX_Q, axis=0)).max(axis=1)
assert EX_MOVE.max() > 2 * np.pi and EX_E.max() > 3                                         # "thrown across the room"
DA_Q, DA_E = iterate(damped_step(0.3), Q_START, TARGET_OUT, iters=7, max_error=0.2)
DA_MOVE = np.abs(np.diff(DA_Q, axis=0)).max(axis=1)
assert DA_MOVE.max() < 0.2 and DA_MOVE[-1] < 2e-3 and abs(DA_E[-1] - CLOSEST) < 2e-3        # "steps stay small ... settles"

# ---- Act 5: the Panda
_MODEL, _ = load_panda()
CHAIN = panda_chain(_MODEL)
T_HOME = fk(CHAIN, PANDA_HOME)[1]
T_GOAL = make_T(rotz(np.deg2rad(40)) @ T_HOME[:3, :3], T_HOME[:3, 3] + [0.20, 0.25, -0.15])
Q_GOAL, _INFO = ik_dls(CHAIN, T_GOAL, PANDA_HOME)
PANDA_HISTORY = _INFO["history"]
J_PANDA = jacobian(CHAIN, Q_GOAL)
assert _INFO["converged"] and J_PANDA.shape == (6, 7)                                       # "six rows and seven columns"


def self_motion(q_start, T_hold, sign, step=0.03, max_steps=300):
    """Joint configurations met while sliding along the null space of J, the hand held at T_hold by ik_dls."""
    q, previous, visited = np.array(q_start, float), None, [np.array(q_start, float)]
    for _ in range(max_steps):
        n = np.linalg.svd(jacobian(CHAIN, q))[2][-1]
        n = sign * n if previous is None else n * np.sign(n @ previous)
        q_next = q + step * n
        if np.any(q_next < CHAIN.lower) or np.any(q_next > CHAIN.upper):
            break
        q, _ = ik_dls(CHAIN, T_hold, q_next)
        previous = n
        visited.append(q.copy())
    return np.array(visited)


_ONE, _OTHER = self_motion(Q_GOAL, T_GOAL, +1), self_motion(Q_GOAL, T_GOAL, -1)
SWEEP = np.vstack([_OTHER[::-1], _ONE])                                                     # one end, the solution, the other end
SWEEP_MID = len(_OTHER) - 1
SWEEP_ELBOW = np.array([fk(CHAIN, q)[0][3][:3, 3] for q in SWEEP])
_HANDS = [fk(CHAIN, q)[1] for q in SWEEP]
assert max(np.linalg.norm(T[:3, 3] - T_GOAL[:3, 3]) for T in _HANDS) < 1e-4                 # "the hand stays exactly where it is"
assert max(np.linalg.norm(log_so3(T[:3, :3] @ T_GOAL[:3, :3].T)) for T in _HANDS) < 1e-3
assert np.linalg.norm(SWEEP_ELBOW[0] - SWEEP_ELBOW[-1]) > 0.3                               # "the elbow can swing"
# The sweep takes equal steps in joint space, and near the solution those steps hardly move the drawn arm: joints 1
# and 3 are almost coaxial there and counter-rotate, so the elbow covers under half a millimetre per step, against
# five further out.  The video therefore moves along the sweep by the distance the elbow has travelled.
SWEEP_ARC = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(SWEEP_ELBOW, axis=0), axis=1))]
assert min(SWEEP_ARC[-1] - SWEEP_ARC[SWEEP_MID], SWEEP_ARC[SWEEP_MID]) > 0.25              # a visible swing to either side


def deg(q):
    """Joint angles as on-screen text: (7°, 68°)."""
    return "(" + ", ".join(f"{v + 0.0:.0f}°".replace("-", "−") for v in np.round(np.rad2deg(q))) + ")"


def at(base, xy, s):
    """Scene position of the point `xy` (metres, arm frame) for an arm drawn at `base` with scale `s`."""
    return np.asarray(base, float) + s * np.array([xy[0], xy[1], 0.0])


def target_mark(p, size=0.17):
    """A cross in the task-space colour, centred on the scene point `p`."""
    d1, d2 = size * (UP + RIGHT), size * (UP + LEFT)
    return VGroup(Line(p - d1, p + d1), Line(p - d2, p + d2)).set_stroke(X_C, 6)


def velocity_arrow(start, v, k):
    """A hand velocity `v` (m/s) drawn from the scene point `start` at `k` scene units per m/s."""
    return Arrow(start, start + k * np.array([v[0], v[1], 0.0]), buff=0, color=X_C, stroke_width=6, tip_length=0.24,
                 max_tip_length_to_length_ratio=0.4, max_stroke_width_to_length_ratio=20)


class Part04(R101Scene):
    def construct(self):
        title_card(self, 4)
        self.hook()
        self.columns()
        self.ellipse()
        self.iteration()
        self.damping()
        self.panda()
        end_act(self)                                  # clear first: no word of the takeaway plays over the old stage
        with self.say("The Jacobian tells you how the hand moves when the joints move. Inverse kinematics follows "
                      "it backwards, in small, damped steps.") as tr:
            takeaway(self, "IK follows the Jacobian backwards, in small damped steps.", keep=[self.header],
                     hold=max(2.0, tr.duration - 1.2))
        with self.say("Kinematics completes the geometric model of the robot, and this solver will return later "
                      "as the teacher for learned policies. Next, the model gets mass and forces: dynamics."):
            loop_outro(self, 4)

    # ------------------------------------------------------------------------------------- hook
    def hook(self):
        base, s = np.array([-3.7, -2.3, 0]), 1.5
        arm = planar_arm(Q_FK[0], L, base=base, scale=s)

        angles = VGroup(*[Integer(0, unit=r"^\circ", font_size=46, color=Q_C) for _ in range(2)])
        hand = VGroup(*[DecimalNumber(0, num_decimal_places=2, font_size=46, color=X_C) for _ in range(2)])
        slots = {"angles": [np.array([2.7, 1.7, 0]), np.array([4.3, 1.7, 0])],
                 "hand": [np.array([2.7, -0.9, 0]), np.array([4.3, -0.9, 0])]}

        def refresh(*_):
            for k in range(2):
                angles[k].set_value(np.rad2deg(arm.q[k])).move_to(slots["angles"][k])
                hand[k].set_value(tip(arm.q)[k] + 0.0).move_to(slots["hand"][k])

        refresh()
        angle_tag = T("joint angles", size=30, color=MUTED).move_to([3.5, 2.4, 0])
        hand_tag = T("where the hand is (metres)", size=30, color=MUTED).move_to([3.5, -0.2, 0])
        down = Arrow([3.5, 1.2, 0], [3.5, 0.3, 0], buff=0, color=INK, stroke_width=4, tip_length=0.22)
        fk_tag = label("forward kinematics", size=28).next_to(down, LEFT, buff=0.25)     # on the left: 3.5 - 0.25 - width stays inside
        readout = VGroup(angle_tag, angles, down, fk_tag, hand_tag, hand)
        stage = VGroup(arm, readout)                   # everything that changes while the arm moves, in one group

        def drive(q, run_time):
            """Move the arm and rewrite the readout's digits, as one animation on the whole stage (so the digits
            are redrawn on every frame, whatever the order in which things were added)."""
            move = arm_to(arm, q).update_function
            self.play(UpdateFromAlphaFunc(stage, lambda m, alpha: (move(arm, alpha), refresh())), run_time=run_time)

        goal = at(base, TARGET_HOOK, s)
        mark = target_mark(goal)
        mark_tag = label("the cup", size=28, color=X_C).next_to(mark, UR, buff=0.12)
        question = fit(T("Which joint angles put the hand there?", size=38, color=LIT_C), 6.0).move_to([3.5, 2.0, 0])
        with self.say("Forward kinematics answers one question: the joints are at these angles, so where is the "
                      "hand? A robot that wants to pick up a cup needs the opposite. The cup is there. Which joint "
                      "angles put the hand on it?") as tr:
            self.play(FadeIn(stage), run_time=1.2)
            drive(Q_FK[1], 2.6)
            drive(Q_FK[2], 2.4)
            self.wait(max(0.1, tr.get_remaining_duration() - 5.6))
            self.play(FadeOut(readout), FadeIn(mark, scale=1.5), FadeIn(mark_tag), run_time=1.4)
            self.wait(max(0.1, tr.get_remaining_duration() - 2.6))
            self.play(Write(question), run_time=1.8)

        ghost = planar_arm(Q_MINUS, L, base=base, scale=s).set_opacity(0.45)
        rows = VGroup(VGroup(T("one answer", size=30, color=MUTED), T(deg(Q_PLUS), size=38, color=Q_C)),
                      VGroup(T("another", size=30, color=MUTED), T(deg(Q_MINUS), size=38, color=Q_C)))
        for row, y in zip(rows, [0.6, -0.3]):
            row[0].move_to([3.2, y, 0], aligned_edge=RIGHT)
            row[1].move_to([3.6, y, 0], aligned_edge=LEFT)
        more = VGroup(T("bigger arms: more answers,", size=30), T("and usually no formula", size=30))
        more.arrange(DOWN, buff=0.15).move_to([3.5, -1.6, 0])
        nudge = Q_PLUS + np.deg2rad([0.0, 14.0])
        with self.say("For this small arm, geometry gives the answer, and it gives two: elbow on one side, or on "
                      "the other. Bigger arms have more answers, and usually no formula at all. So we take a "
                      "different road, and start with a simpler question: when a joint moves a little, which way "
                      "does the hand go?") as tr:
            self.play(arm_to(arm, Q_PLUS), FadeOut(mark_tag), run_time=2.2)
            self.play(FadeIn(rows[0]), run_time=0.8)
            self.play(FadeIn(ghost), FadeIn(rows[1]), run_time=1.4)
            self.wait(max(0.1, tr.get_remaining_duration() - 13.4))
            self.play(FadeIn(more, shift=0.2 * UP), run_time=1.2)
            self.wait(max(0.1, tr.get_remaining_duration() - 7.6))
            self.play(FadeOut(ghost), FadeOut(rows), FadeOut(more), FadeOut(question), run_time=1.0)
            for q_next, t in [(nudge, 1.3), (Q_PLUS, 1.3), (Q_PLUS + np.deg2rad([12.0, 0.0]), 1.3), (Q_PLUS, 1.3)]:
                self.play(arm_to(arm, q_next), run_time=t)
        end_act(self)

    # ------------------------------------------------------------------------------------- act 1: the columns of J
    def columns(self):
        base, s, k = np.array([-3.0, -2.7, 0]), 1.6, 1.2       # k: scene units per m/s for the velocity arrows
        arm = planar_arm(Q_COL, L, base=base, scale=s)
        joints0 = arm.joints.copy()                            # base, elbow, tip at Q_COL (scene coordinates)

        def lever(i):
            return always_redraw(lambda: DashedLine(arm.rings[i].get_center(), arm.ee.get_center(), color=MUTED,
                                                    stroke_width=3, dash_length=0.12))

        def swing(i, half):
            """The arc the hand follows when joint i alone turns by +-half radians."""
            r = joints0[-1] - joints0[i]
            return Arc(radius=np.linalg.norm(r), start_angle=np.arctan2(r[1], r[0]) - half, angle=2 * half,
                       arc_center=joints0[i], color=MUTED, stroke_width=2)

        def wiggle(i, half, run_time):
            dq = np.zeros(2)
            dq[i] = half
            for q_next, share in [(Q_COL + dq, 0.25), (Q_COL - dq, 0.5), (Q_COL, 0.25)]:
                self.play(arm_to(arm, q_next), run_time=share * run_time)

        arrows = [velocity_arrow(joints0[-1], J_COL[:, i], k) for i in range(2)]
        tags = [label("joint 1 turning", size=26, color=Q_C).next_to(arrows[0].get_end(), UP, buff=0.15),
                label("joint 2 turning", size=26, color=Q_C).next_to(arrows[1].get_end(), LEFT, buff=0.15)]
        M = num_matrix(J_COL, places=2, size=50, colors=[X_C, X_C], cell=(1.9, 1.0)).move_to([4.0, 1.0, 0])
        lhs = MathTex("J", "=", font_size=56).next_to(M, LEFT, buff=0.3)
        under = [label(f"joint {i + 1}", size=28, color=Q_C).move_to([M.columns[i].get_x(), M.get_bottom()[1] - 0.4, 0])
                 for i in range(2)]

        levers, arcs = [lever(0), lever(1)], [swing(0, 0.28), swing(1, 0.42)]
        with self.say("Hold the arm still and turn only the first joint. Everything swings around that joint, so "
                      "the hand moves at right angles to the line between them. The longer that line, the faster "
                      "the hand.") as tr:
            self.play(FadeIn(arm), run_time=1.0)
            self.play(Indicate(arm.rings[0], color=EMPH, scale_factor=1.8), run_time=1.0)
            self.add(levers[0])
            self.play(Create(arcs[0]), run_time=0.8)
            wiggle(0, 0.28, 4.4)
            self.wait(max(0.1, tr.get_remaining_duration() - 2.6))
            wiggle(0, 0.28, 2.6)
        with self.say("Draw that velocity as an arrow, and write it down as a column of two numbers. Now turn only "
                      "the second joint. Its arrow is shorter, because the joint is closer to the hand. That is a "
                      "second column.") as tr:
            self.play(GrowArrow(arrows[0]), FadeIn(tags[0]), run_time=1.3)
            self.play(TransformFromCopy(arrows[0], M.columns[0]), FadeIn(under[0]), run_time=1.6)
            self.wait(max(0.1, tr.get_remaining_duration() - 9.6))
            self.remove(levers[0])
            self.play(FadeOut(arcs[0]), Indicate(arm.rings[1], color=EMPH, scale_factor=1.8), run_time=0.9)
            self.add(levers[1])
            self.play(Create(arcs[1]), run_time=0.6)
            wiggle(1, 0.42, 3.2)
            self.play(GrowArrow(arrows[1]), FadeIn(tags[1]), run_time=1.2)
            self.wait(max(0.1, tr.get_remaining_duration() - 1.6))
            self.play(TransformFromCopy(arrows[1], M.columns[1]), FadeIn(under[1]), run_time=1.6)

        product = VGroup(T("hand velocity", size=32, color=X_C), T("=", size=32), T("J", size=36, slant=ITALIC),
                         T("×", size=32), T("joint speeds", size=32, color=Q_C)).arrange(RIGHT, buff=0.22)
        fit(product, 5.8).move_to([3.6, -1.6, 0])            # 3.6 + 2.9 = 6.5: inside the safe area
        local = fit(T("valid at this pose only", size=32, color=EMPH), 5.6).next_to(product, DOWN, buff=0.5)
        live = [always_redraw(lambda i=i: velocity_arrow(arm.ee.get_center(), jacobian_planar(arm.q, L)[:, i], k))
                for i in range(2)]
        numbers = VGroup(*M.columns)
        with self.say("Side by side, the columns form a matrix called the Jacobian. Multiply it by the joint "
                      "speeds, and you get the velocity of the hand. And it is only valid here: move the arm, and "
                      "every number changes.") as tr:
            self.remove(levers[1])
            self.play(FadeOut(arcs[1]), FadeOut(VGroup(*tags)), Create(M.brackets), Write(lhs), run_time=1.5)
            self.wait(max(0.1, tr.get_remaining_duration() - 9.6))
            self.play(FadeIn(product, shift=0.2 * UP), run_time=1.2)
            self.wait(max(0.1, tr.get_remaining_duration() - 5.6))
            self.remove(*arrows)
            self.add(*live, numbers)                           # an updater only runs on a mobject that is in the scene
            numbers.add_updater(lambda m: M.set_values(jacobian_planar(arm.q, L)))
            self.play(arm_to(arm, Q_ELSEWHERE[0]), FadeIn(local), run_time=2.4)
            self.play(arm_to(arm, Q_ELSEWHERE[1]), run_time=2.6)
        self.wait(0.6)
        end_act(self)

    # ------------------------------------------------------------------------------------- act 2: the ellipse
    def ellipse(self):
        base, s, k = np.array([-4.8, -2.3, 0]), 1.5, 0.6       # k: scene units per m/s
        centre, radius = np.array([3.4, 0.9, 0]), 1.15         # the circle of joint speeds, on the right
        q0 = np.array([SHOULDER, BEND_0])
        arm = planar_arm(q0, L, base=base, scale=s)
        J0, hand0 = jacobian_planar(q0, L), arm.joints[-1]

        def curve(J, hand, upto=TAU, n=90):
            """The hand velocities J @ (cos a, sin a) for a from 0 to `upto`, drawn at the hand."""
            a = np.linspace(0, max(upto, 1e-3), n)
            v = J @ np.stack([np.cos(a), np.sin(a)])
            path = VMobject(color=X_C, stroke_width=5)
            path.set_points_as_corners([hand + k * np.array([x, y, 0.0]) for x, y in v.T])
            return path

        axes = VGroup(Line(centre + 1.5 * radius * LEFT, centre + 1.5 * radius * RIGHT),
                      Line(centre + 1.35 * radius * DOWN, centre + 1.35 * radius * UP)).set_stroke(FAINT, 2)
        ring = Circle(radius=radius, color=Q_C, stroke_width=4).move_to(centre)
        axis_tags = VGroup(label("joint 1", size=26, color=Q_C).next_to(axes[0], RIGHT, buff=0.12),
                           label("joint 2", size=26, color=Q_C).next_to(axes[1], UP, buff=0.12))
        budget = T("a fixed budget of joint speed", size=30, color=Q_C).move_to([centre[0], -1.35, 0])
        buys = T("the hand velocities it buys", size=30, color=X_C).next_to(budget, DOWN, buff=0.3)
        phase = ValueTracker(0.0)

        def spending():
            a = phase.get_value()
            on_ring = centre + radius * np.array([np.cos(a), np.sin(a), 0.0])
            return VGroup(Line(centre, on_ring, color=Q_C, stroke_width=4), Dot(on_ring, radius=0.1, color=Q_C),
                          velocity_arrow(hand0, J0 @ [np.cos(a), np.sin(a)], k), curve(J0, hand0, upto=a))

        with self.say("The Jacobian also tells you what the arm is good at. Give the joints a fixed budget of "
                      "speed, and spend it in every possible way. The hand velocities you can buy trace out an "
                      "ellipse.") as tr:
            self.play(FadeIn(arm), run_time=1.0)
            self.wait(max(0.1, tr.get_remaining_duration() - 9.4))
            self.play(Create(axes), Create(ring), FadeIn(axis_tags), FadeIn(budget), run_time=1.6)
            live = always_redraw(spending)
            self.add(live)
            self.play(phase.animate.set_value(TAU), FadeIn(buys), run_time=6.0, rate_func=linear)
            self.wait(max(0.1, tr.get_remaining_duration()))
        self.remove(live)

        def stage(bend):
            q = np.array([SHOULDER, bend])
            a, J = planar_arm(q, L, base=base, scale=s), jacobian_planar(q, L)
            hand = a.joints[-1]
            return VGroup(a, curve(J, hand), velocity_arrow(hand, J[:, 0], k), velocity_arrow(hand, J[:, 1], k))

        drawn = stage(BEND_0)
        self.remove(arm)
        self.add(drawn)
        width = VGroup(T("short axis of the ellipse", size=30, color=MUTED),
                       DecimalNumber(np.linalg.svd(J0, compute_uv=False)[1], num_decimal_places=2, font_size=48, color=X_C))
        width.arrange(DOWN, buff=0.2).move_to([centre[0], 0.9, 0])
        side = VGroup(axes, ring, axis_tags, budget, buys)

        width_slot = width[1].get_center()

        def set_width(m, alpha):                               # alpha arrives through the rate function, as in rebuild
            J = jacobian_planar([SHOULDER, BEND_0 * (1 - alpha)], L)
            m.set_value(np.linalg.svd(J, compute_uv=False)[1]).move_to(width_slot)

        hand1 = at(base, tip([SHOULDER, 0.0]), s)
        along = np.array([*ALONG, 0.0])
        blocked = DoubleArrow(hand1 + 0.3 * along, hand1 + 1.9 * along, buff=0, color=EMPH, stroke_width=5, tip_length=0.22)
        strike = Line(blocked.get_center() + 0.3 * (UP + LEFT), blocked.get_center() + 0.3 * (DOWN + RIGHT),
                      color=EMPH, stroke_width=7)
        blocked_tag = label("impossible", size=28, color=EMPH).next_to(blocked, DOWN, buff=0.25).shift(0.5 * RIGHT)
        name = T("singularity", size=46, color=EMPH).move_to([centre[0], -1.2, 0])
        with self.say("Now straighten the elbow. The two arrows turn towards each other, and the ellipse gets "
                      "thinner. With the arm fully straight, it collapses into a line. The hand can still move "
                      "sideways, but not along the arm, however fast the joints turn. This pose is called a "
                      "singularity.") as tr:
            self.play(FadeOut(side), run_time=0.5)
            self.play(FadeIn(width), run_time=0.5)
            self.play(rebuild(drawn, lambda al: stage(BEND_0 * (1 - al))),
                      UpdateFromAlphaFunc(width[1], set_width), run_time=7.5)
            self.wait(max(0.1, tr.get_remaining_duration() - 7.4))
            self.play(Indicate(drawn[1], color=X_C, scale_factor=1.15), run_time=1.4)
            self.play(GrowFromCenter(blocked), run_time=0.9)
            self.play(Create(strike), FadeIn(blocked_tag), run_time=0.8)
            self.wait(max(0.1, tr.get_remaining_duration() - 1.6))
            self.play(Write(name), run_time=1.3)
        self.wait(0.8)
        end_act(self)

    # ------------------------------------------------------------------------------------- act 3: iteration
    def step_list(self, x, y):
        rows = VGroup(T("1.  measure the error at the hand", size=30), T("2.  solve for a small joint step", size=30),
                      T("3.  take it, and repeat", size=30))
        rows.arrange(DOWN, buff=0.35, aligned_edge=LEFT).move_to([x, y, 0])
        return rows

    def error_arrow(self, arm, goal):
        """A live thin arrow from the hand to the target (nothing once the hand is on it)."""
        def build():
            start = arm.ee.get_center()
            if np.linalg.norm(goal - start) < 0.5:
                return VectorizedPoint(start)
            return Arrow(start, goal, buff=0.16, color=X_C, stroke_width=3, tip_length=0.2)
        return always_redraw(build)

    def iteration(self):
        base, s = np.array([-2.7, -2.6, 0]), 1.5
        arm = planar_arm(Q_START, L, base=base, scale=s)
        goal = at(base, TARGET_IN, s)
        mark = target_mark(goal)
        mark_tag = label("target", size=28, color=X_C).next_to(mark, UP, buff=0.2)
        rows = self.step_list(3.4, 1.6)                     # the first row ends at x = 6.42
        count = VGroup(T("step", size=32, color=MUTED), Integer(0, font_size=48))
        error = VGroup(T("error", size=32, color=MUTED), DecimalNumber(IN_E[0], num_decimal_places=2, font_size=48, color=X_C),
                       T("m", size=32, color=MUTED))
        for row, y in [(count, -0.9), (error, -1.8)]:
            row[0].move_to([3.0, y, 0], aligned_edge=RIGHT)
            row[1].move_to([3.4, y, 0], aligned_edge=LEFT)
        error[2].next_to(error[1], RIGHT, buff=0.2, aligned_edge=DOWN)
        trail = VGroup()

        def advance(i, run_time):
            """Step i of the iteration: move the arm, leave a dot where the hand was, update the readouts."""
            trail.add(Dot(arm.ee.get_center(), radius=0.05, color=MUTED))
            self.add(trail)
            self.play(arm_to(arm, IN_Q[i]), run_time=run_time)
            count[1].set_value(i).move_to([3.4, -0.9, 0], aligned_edge=LEFT)
            error[1].set_value(IN_E[i]).move_to([3.4, -1.8, 0], aligned_edge=LEFT)
            error[2].next_to(error[1], RIGHT, buff=0.2, aligned_edge=DOWN)

        e_arrow = self.error_arrow(arm, goal)
        with self.say("Now back to the cup. Measure the error: the arrow from the hand to the target. Ask the "
                      "Jacobian which small change of the joints moves the hand along that arrow. Take that step, "
                      "measure again, and repeat.") as tr:
            self.play(FadeIn(arm), FadeIn(mark, scale=1.5), FadeIn(mark_tag), run_time=1.2)
            self.add(e_arrow)
            self.play(FadeIn(rows[0]), FadeIn(error), run_time=1.2)
            self.wait(max(0.1, tr.get_remaining_duration() - 8.6))
            self.play(FadeIn(rows[1]), run_time=1.0)
            self.wait(max(0.1, tr.get_remaining_duration() - 4.4))
            self.play(FadeIn(rows[2]), FadeIn(count), run_time=0.8)
            advance(1, 1.6)
            advance(2, 1.4)
        with self.say("Each step uses a fresh Jacobian, because the old one is out of date as soon as the arm "
                      "moves. A few more steps, and the hand is on the target. This is inverse kinematics as "
                      "iteration, and it applies to any arm.") as tr:
            self.wait(0.4)
            self.play(Indicate(rows[1], color=EMPH, scale_factor=1.05), run_time=1.6)    # "a fresh Jacobian"
            self.wait(max(0.1, tr.get_remaining_duration() - 10.8))
            advance(3, 1.4)                                                            # "as soon as the arm moves"
            self.wait(max(0.1, tr.get_remaining_duration() - 8.0))
            for i, t in zip(range(4, len(IN_Q)), [1.0, 0.8, 0.6]):                    # "a few more steps, and the hand
                advance(i, t)                                                          # is on the target"
                self.wait(0.15)
            self.remove(e_arrow)
            self.play(Flash(goal, color=X_C, flash_radius=0.45), FadeOut(mark_tag), run_time=1.0)
            self.wait(max(0.1, tr.get_remaining_duration() - 3.2))
            self.play(LaggedStart(*[Indicate(r, color=EMPH, scale_factor=1.05) for r in rows], lag_ratio=0.5),
                      run_time=3.0)
        end_act(self)

    # ------------------------------------------------------------------------------------- act 4: damping
    def damping(self):
        base, s = np.array([-3.5, -0.45, 0]), 1.35
        arm = planar_arm(Q_START, L, base=base, scale=s)
        goal = at(base, TARGET_OUT, s)
        mark = target_mark(goal)
        mark_tag = label("target", size=28, color=X_C).next_to(mark, UR, buff=0.12)
        reach = DashedVMobject(Circle(radius=s * L.sum(), color=MUTED, stroke_width=2).move_to(base), num_dashes=60)
        reach_tag = label("as far as the arm reaches", size=26).move_to(base + np.array([0.3, -s * L.sum() - 0.3, 0]))

        exact = VGroup(T("exact step", size=34), MathTex(r"\Delta q = J^{-1}\, e", font_size=46)).arrange(DOWN, buff=0.25)
        exact.move_to([3.6, 2.2, 0])
        move = VGroup(T("largest joint move", size=30, color=MUTED), DecimalNumber(0, num_decimal_places=2, font_size=48),
                      T("rad", size=30, color=MUTED))
        move[0].move_to([3.6, 0.5, 0])
        slot = np.array([3.3, -0.2, 0])

        def show_move(value):
            move[1].set_value(value).set_color(EMPH if value > 1 else INK).move_to(slot)
            move[2].next_to(move[1], RIGHT, buff=0.2, aligned_edge=DOWN)

        show_move(0.0)
        with self.say("But watch what happens when the target is just out of reach. The arm stretches towards it, "
                      "and a straight arm is a singularity. Solving for the step now means dividing by something "
                      "close to zero, and the arm is thrown across the room.") as tr:
            self.play(FadeIn(arm), FadeIn(mark, scale=1.5), FadeIn(mark_tag), Create(reach), FadeIn(reach_tag), run_time=1.5)
            self.play(FadeIn(exact), FadeIn(move), run_time=1.0)
            for i in (1, 2, 3):                                # three ordinary steps: the arm stretches out
                self.play(arm_to(arm, EX_Q[i]), run_time=1.2)
                show_move(EX_MOVE[i - 1])
                self.wait(0.3)
            self.wait(max(0.1, tr.get_remaining_duration() - 5.2))
            for i, t in [(4, 2.2), (5, 1.6), (6, 0.8)]:        # then the blow-up
                show_move(EX_MOVE[i - 1])
                self.play(arm_to(arm, EX_Q[i]), run_time=t)
        self.wait(0.4)

        damped = VGroup(T("damped step", size=34, color=EMPH),
                        MathTex(r"\Delta q = J^{\top} (J J^{\top} +", r"\lambda^{2} I", r")^{-1} e", font_size=42))
        damped[1][1].set_color(EMPH)
        damped.arrange(DOWN, buff=0.25).move_to([3.6, 2.2, 0])
        penalty = label("the penalty on large joint motion", size=26, color=EMPH).next_to(damped, DOWN, buff=0.3)
        fresh = planar_arm(Q_START, L, base=base, scale=s)
        with self.say("The fix is called damped least squares. Find the step that reduces the error, with a "
                      "penalty on large joint motion. Away from singularities almost nothing changes. Near them "
                      "the steps stay small, and the arm settles as close to the target as it can get.") as tr:
            self.play(FadeOut(arm), FadeOut(exact), FadeOut(move), run_time=0.8)
            show_move(0.0)
            self.play(FadeIn(fresh), FadeIn(damped), run_time=1.2)
            self.wait(max(0.1, tr.get_remaining_duration() - 12.6))
            self.play(Indicate(damped[1][1], color=EMPH, scale_factor=1.3), FadeIn(penalty), run_time=1.4)
            move[0].move_to([3.6, -0.6, 0])
            slot[1] = -1.3
            show_move(0.0)
            self.play(FadeIn(move), run_time=0.6)
            self.wait(max(0.1, tr.get_remaining_duration() - 9.4))
            for i in range(1, len(DA_Q)):
                self.play(arm_to(fresh, DA_Q[i]), run_time=0.9)
                show_move(DA_MOVE[i - 1])
                self.wait(0.15)
            gap = DashedLine(fresh.ee.get_center(), goal, color=X_C, stroke_width=4, dash_length=0.1)
            self.play(Create(gap), Indicate(fresh.ee, color=X_C, scale_factor=1.6), run_time=1.2)
            self.wait(max(0.1, tr.get_remaining_duration()))
        self.wait(0.6)
        end_act(self)

    # ------------------------------------------------------------------------------------- act 5: the Panda
    def panda(self):
        o, s = np.array([-3.7, -2.9, 0]), 6.5                  # screen position of the robot's base; units per metre

        def sketch(q, trail=None):
            """The Panda as a stick figure through its joint frames (from r101's forward kinematics), drawn with
            `proj`: links, the shoulder, elbow and wrist, the hand's frame, and the path of the elbow so far."""
            frames, T_tip = fk(CHAIN, q)
            origins = [np.zeros(3)] + [frames[i][:3, 3] for i in (0, 2, 3, 4, 6)] + [T_tip[:3, 3]]
            links = path3d([s * p for p in origins], color=LINK_C, stroke_width=9)
            joints = VGroup(*[Circle(radius=0.13).set_fill(BG_C, 1).set_stroke(Q_C, 4).move_to(proj(s * origins[i]))
                              for i in (1, 3, 4)])
            hand = triad(T_tip[:3, :3], p=s * T_tip[:3, 3], length=0.55, stroke_width=4)
            dot = Dot(proj(s * T_tip[:3, 3]), radius=0.1, color=X_C)
            path = path3d([s * p for p in (trail if trail is not None else [origins[3], origins[3]])], color=Q_C,
                          stroke_width=3)
            elbow = label("elbow", size=26, color=Q_C).move_to(proj(s * origins[3]) + np.array([-0.35, 0.42, 0]))
            elbow.set_opacity(0 if trail is not None else 1)   # named while the arm is still; hidden while it swings
            return VGroup(path, links, joints, hand, dot, elbow).shift(o)

        floor = Polygon(*[o + proj(s * np.array(c)) for c in ([-0.2, -0.25, 0], [0.7, -0.25, 0], [0.7, 0.4, 0],
                                                              [-0.2, 0.4, 0])])
        floor.set_fill(FAINT, 0.35).set_stroke(MUTED, 2)
        goal = triad(T_GOAL[:3, :3], p=s * T_GOAL[:3, 3], length=0.55, stroke_width=4).shift(o).set_opacity(0.45)
        goal_at = o + proj(s * T_GOAL[:3, 3])
        goal_tag = label("target pose", size=26, color=X_C).move_to(goal_at + np.array([1.45, 0.5, 0]))
        robot = sketch(PANDA_HOME)

        def along_history(alpha):
            x = alpha * (len(PANDA_HISTORY) - 1)
            i = min(int(x), len(PANDA_HISTORY) - 2)
            return sketch(PANDA_HISTORY[i] + (x - i) * (PANDA_HISTORY[i + 1] - PANDA_HISTORY[i]))

        rows, cols = J_PANDA.shape
        cellsize = 0.34
        grid = VGroup(*[Square(cellsize).set_stroke(MUTED, 2).move_to([j * cellsize, -i * cellsize, 0])
                        for i in range(rows) for j in range(cols)]).move_to([4.1, -1.4, 0])
        n_joints = VGroup(T(f"{cols} joints", size=36, color=Q_C), label(f"{cols} columns", size=28, color=Q_C))
        n_hand = VGroup(T(f"{rows} numbers for the hand", size=36, color=X_C),
                        label("position 3 + orientation 3", size=28), label(f"{rows} rows", size=28, color=X_C))
        n_joints[0].move_to([3.9, 2.4, 0])
        n_hand[0].move_to([3.9, 1.5, 0])
        n_hand[1].next_to(n_hand[0], DOWN, buff=0.2)
        n_joints[1].next_to(grid, UP, buff=0.2)
        n_hand[2].next_to(grid, RIGHT, buff=0.15)           # ends at x = 6.50
        j_tag = MathTex("J", "=", font_size=48).next_to(grid, LEFT, buff=0.25)
        with self.say("The same loop drives a real arm. The Panda has seven joints, and its hand has a position "
                      "and an orientation: six numbers. So the Jacobian has six rows and seven columns, and the "
                      "error has six parts.") as tr:
            self.play(FadeIn(floor), FadeIn(robot), FadeIn(goal), FadeIn(goal_tag), run_time=1.2)
            self.play(rebuild(robot, along_history), run_time=3.2)
            self.play(FadeIn(n_joints[0]),
                      LaggedStart(*[Indicate(ring, color=Q_C, scale_factor=1.5) for ring in robot[2]], lag_ratio=0.3),
                      run_time=1.4)
            self.wait(max(0.1, tr.get_remaining_duration() - 7.6))
            self.play(FadeIn(n_hand[0]), FadeIn(n_hand[1]), run_time=1.2)
            self.wait(max(0.1, tr.get_remaining_duration() - 4.8))
            self.play(FadeIn(grid), FadeIn(j_tag), FadeIn(n_hand[2]), FadeIn(n_joints[1]), run_time=1.4)
            self.wait(max(0.1, tr.get_remaining_duration()))

        # The elbow's tour: from the solution to one end of the null-space sweep, to the other end, and back,
        # at a steady speed of the elbow on screen (see SWEEP_ARC).
        seen = {"lo": SWEEP_MID, "hi": SWEEP_MID}

        def leg(arc_from, arc_to):
            """Animation builder: the arm along the sweep from elbow distance `arc_from` to `arc_to`."""
            def build(alpha):
                arc = arc_from + alpha * (arc_to - arc_from)
                n = int(np.clip(np.searchsorted(SWEEP_ARC, arc), 0, len(SWEEP) - 1))
                seen["lo"], seen["hi"] = min(seen["lo"], n), max(seen["hi"], n)
                lo, hi = seen["lo"], max(seen["hi"], seen["lo"] + 1)
                return sketch(SWEEP[n], trail=SWEEP_ELBOW[lo:hi + 1])
            return build

        arc_mid, arc_end = SWEEP_ARC[SWEEP_MID], SWEEP_ARC[-1]

        spare = T(f"{cols} − {rows} = {cols - rows} freedom to spare", size=34, color=EMPH).move_to([3.7, 2.0, 0])
        name = T("the null space", size=46, color=EMPH).move_to([3.7, 0.6, 0])
        still = label("the hand does not move", size=28, color=X_C).move_to(goal_at + np.array([1.9, -0.75, 0]))
        with self.say("Seven joints for six numbers leaves one freedom to spare. The elbow can swing while the "
                      "hand stays exactly where it is. These motions are the null space of the Jacobian, and a "
                      "robot uses them to stay comfortable while its hand does the work.") as tr:
            self.play(FadeOut(VGroup(n_joints, n_hand, grid, j_tag, goal, goal_tag)), run_time=0.6)
            self.play(FadeIn(spare), run_time=0.6)
            self.wait(max(0.1, tr.get_remaining_duration() - 12.6))
            self.play(Indicate(robot[2][1], color=Q_C, scale_factor=1.8), FadeIn(still), run_time=1.0)
            self.play(rebuild(robot, leg(arc_mid, arc_end)), run_time=3.4)
            self.play(Write(name), run_time=1.2)
            self.play(rebuild(robot, leg(arc_end, 0.0)), run_time=4.2)
            self.play(rebuild(robot, leg(0.0, arc_mid)), run_time=max(2.4, tr.get_remaining_duration() - 0.2))
        self.wait(0.8)
