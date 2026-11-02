"""Part 3 - forward kinematics.

Hook: the motors know angles, the task is about the hand.  Act 1: the hand of a two-link arm from two stacked right
triangles.  Act 2: a frame on every link, each described from the one before by a slide and a turn; their product
gives the hand.  Act 3: one joint moves everything after it and nothing before it.  Act 4: sweeping both joints
fills the workspace, a ring.  Act 5: the Panda's seven frames and the 4x4 pose of its hand.

Every number on screen is computed by r101 when the scene renders.  The facts that the narration states in words
are asserted below, so the script cannot drift from the mathematics.
"""
from style import *
import mujoco
from r101 import robots
from r101.geometry import rot2
from r101.kinematics import fk

# ---- the two-link arm of the notebook (metres, radians; each angle measured from the previous link)
LENGTHS = np.array([1.0, 0.7])
Q_A = np.deg2rad([25.0, 40.0])
HAND_A = fk_planar(Q_A, LENGTHS)[-1]
assert np.allclose(np.rad2deg(Q_A), [25, 40])                      # "twenty-five degrees ... forty"
BASE, S = np.array([-5.0, -2.3, 0.0]), 2.6                         # where the hook and act 1 draw it; scene units per metre
                                                                   # (the ground line then ends at x = -6.56, inside the safe area)
BASE2 = np.array([-4.6, -2.3, 0.0])                                # act 2: room on the left for the frame names


def se2(theta, x, y):
    """3x3 homogeneous transform of the plane: a frame at (x, y), turned by theta."""
    M = np.eye(3)
    M[:2, :2], M[:2, 2] = rot2(theta), [x, y]
    return M


def product2(q):
    """T_base_tip of the two-link arm as the product of one transform per joint and the tip offset."""
    return se2(q[0], 0, 0) @ se2(q[1], LENGTHS[0], 0) @ se2(0, LENGTHS[1], 0)


assert np.allclose(product2(Q_A)[:2, 2], HAND_A)                   # "the same two numbers that the triangles gave"

# ---- Act 3: a three-link arm, one joint wiggling at a time
LENGTHS3 = np.array([0.8, 0.6, 0.45])
Q3 = np.deg2rad([35.0, 40.0, -50.0])


def moved(joint, dq=0.5):
    """Which of the points (base, joint 2, joint 3, tip) of the three-link arm move when `joint` (0-based) turns."""
    q = Q3.copy()
    q[joint] += dq
    return np.linalg.norm(fk_planar(q, LENGTHS3) - fk_planar(Q3, LENGTHS3), axis=1) > 1e-9


assert moved(2).tolist() == [False, False, False, True]            # "turn only the last joint, and only the hand moves"
assert moved(1).tolist() == [False, False, True, True]             # "everything after the elbow ... the link before it stays"
assert moved(0).tolist() == [False, True, True, True]              # "turn the shoulder, and the whole arm goes"

# ---- Act 4: the workspace of the two-link arm
R_OUT, R_IN = LENGTHS.sum(), LENGTHS[0] - LENGTHS[1]
_grid = np.linspace(-np.pi, np.pi, 181)
_reach = np.array([np.linalg.norm(fk_planar([a, b], LENGTHS)[-1]) for a in _grid[::30] for b in _grid])
assert np.isclose(_reach.max(), R_OUT) and np.isclose(_reach.min(), R_IN)      # "the two lengths added ... subtracted"
assert np.isclose(np.linalg.norm(fk_planar([0.3, 0.0], LENGTHS)[-1]), R_OUT)   # outer edge: the arm straight
assert np.isclose(np.linalg.norm(fk_planar([0.3, np.pi], LENGTHS)[-1]), R_IN)  # inner edge: the arm folded back
TARGET = np.array([1.6, -1.3])                                      # a target the arm cannot reach
assert np.linalg.norm(TARGET) > R_OUT

# ---- Act 5: the Panda.  Its chain is read from the model file; the check against MuJoCo is the notebook's.
MODEL, DATA = robots.load_panda()
CHAIN = robots.panda_chain(MODEL)
Q_HOME = robots.PANDA_HOME
Q_BENT = Q_HOME + np.array([0, 0, 0, -0.5, 0, 0, 0])               # the elbow (joint 4) bent 0.5 rad further
Q_TWIST = Q_BENT + np.array([0.7, 0, 0, 0, 0, 0, 0])               # then the base joint turned
assert len(CHAIN.axes) == 7                                         # "seven joints, so seven frames"
_home, _bent = fk(CHAIN, Q_HOME), fk(CHAIN, Q_BENT)
assert all(np.allclose(a, b) for a, b in zip(_home[0][:3], _bent[0][:3]))      # "the shoulder stays where it was"
assert all(not np.allclose(a, b) for a, b in zip(_home[0][3:], _bent[0][3:])) and not np.allclose(_home[1], _bent[1])
_origins = [F[:3, 3] for F in _home[0]]                             # "1 and 2 share an origin, as do 5 and 6"
assert np.allclose(_origins[0], _origins[1]) and np.allclose(_origins[4], _origins[5])
assert all(np.linalg.norm(_origins[k] - _origins[k + 1]) > 0.05 for k in (1, 2, 3, 5))       # the others stand apart

N_CHECK = 1000                                                      # "a thousand random poses"


def mujoco_difference():
    """Largest distance between our tool position and MuJoCo's over N_CHECK random configurations."""
    rng, site, worst = np.random.default_rng(0), MODEL.site("tcp").id, 0.0
    for _ in range(N_CHECK):
        q = rng.uniform(CHAIN.lower, CHAIN.upper)
        DATA.qpos[:7] = q
        mujoco.mj_kinematics(MODEL, DATA)
        worst = max(worst, np.linalg.norm(fk(CHAIN, q)[1][:3, 3] - DATA.site_xpos[site]))
    return worst


DIFFERENCE = mujoco_difference()
assert 0 < DIFFERENCE < 1e-14                                       # "they agree to about fifteen decimal places"


def unit(angle):
    return np.array([np.cos(angle), np.sin(angle), 0.0])


def dashed(a, b, color=MUTED, width=3):
    return DashedLine(a, b, color=color, stroke_width=width, dash_length=0.12)


def frame2d(p, angle, length=0.75, opacity=1.0, width=5):
    """A planar frame at screen point `p`, turned by `angle`: x red, y green."""
    arrows = VGroup(*[Arrow(p, p + length * unit(angle + k * PI / 2), buff=0, color=AXIS_COLORS[k], stroke_width=width,
                            tip_length=0.2, max_tip_length_to_length_ratio=0.35, max_stroke_width_to_length_ratio=12)
                      for k in range(2)])
    return arrows.set_opacity(opacity)


def rig(q, lengths, base, scale, tags=False, moving_from=None):
    """A planar arm with a frame on every link: `.arm`, `.frames` (base, one per link, tip), `.tags`.

    `moving_from=j` draws the links from joint j on (0-based) in the emphasis colour."""
    arm = planar_arm(q, lengths, base=base, scale=scale)
    if moving_from is not None:
        for link in arm.links[moving_from:]:
            link.set_color(EMPH)
    heading = np.concatenate([[0.0], np.cumsum(q), [np.sum(q)]])          # base, frame 1 .. n, tip
    origin = [arm.joints[0], *arm.joints[:-1], arm.joints[-1]]
    frames = VGroup(*[frame2d(o, a, opacity=0.4 if k == 0 else 1.0) for k, (o, a) in enumerate(zip(origin, heading))])
    names = ["base", *[f"frame {i + 1}" for i in range(len(q))], "tip"]
    tag_list = VGroup()
    if tags:
        for k, (o, a, name) in enumerate(zip(origin, heading, names)):
            tag = label(name, size=26, color=INK)
            if k == 0:
                tag.move_to(o + np.array([-1.25, -0.55, 0]))            # beside the pedestal, clear of every arrow
            else:                                                       # beyond the tip of the frame's y arrow
                d = unit(a + PI / 2)
                tag.move_to(o + d * (0.75 + 0.18 + 0.5 * (tag.width * abs(d[0]) + tag.height * abs(d[1]))))
            tag_list.add(tag)
    g = VGroup(arm, frames, tag_list)
    g.arm, g.frames, g.tags = arm, frames, tag_list
    return g


def sci(v):
    """A small number as TeX: 1.6 \\times 10^{-15}."""
    e = int(np.floor(np.log10(v)))
    return rf"{v / 10.0 ** e:.1f} \times 10^{{{e}}}"


class Part03(R101Scene):
    def construct(self):
        title_card(self, 3)
        self.hook()
        self.triangles()
        self.frames()
        self.downstream()
        self.workspace()
        self.panda()
        end_act(self)
        with self.say("Forward kinematics is one transform per joint, multiplied from the base to the tip.") as tr:
            takeaway(self, "Forward kinematics: one transform per joint, base to tip.", keep=[self.header],
                     hold=max(2.0, tr.duration - 1.2))
        with self.say("This chain is the robot's model of its own body. In the next part, we run it backwards: "
                      "from where the hand should be, to the joint angles."):
            loop_outro(self, 3)

    # ------------------------------------------------------------------------------------- hook
    def hook(self):
        arm = planar_arm(Q_A, LENGTHS, base=BASE, scale=S)
        B, E, H = arm.joints
        ref1 = dashed(B, B + 1.9 * RIGHT)
        ref2 = dashed(E, E + 1.5 * unit(Q_A[0]))
        arc1 = Arc(radius=1.0, start_angle=0, angle=Q_A[0], arc_center=B, color=Q_C, stroke_width=5)
        arc2 = Arc(radius=0.8, start_angle=Q_A[0], angle=Q_A[1], arc_center=E, color=Q_C, stroke_width=5)
        deg1 = T(f"{np.rad2deg(Q_A[0]):.0f}°", size=36, color=Q_C).move_to(B + 1.55 * unit(Q_A[0] / 2))
        deg2 = T(f"{np.rad2deg(Q_A[1]):.0f}°", size=36, color=Q_C).move_to(E + 1.3 * unit(Q_A[0] + Q_A[1] / 2))
        knows = VGroup(T("what the motors know", size=32, color=MUTED),
                       MathTex(r"(q_1,\ q_2)", font_size=52, color=Q_C)).arrange(DOWN, buff=0.3).move_to([1.5, 2.0, 0])
        with self.say("A robot arm can only sense its own joints. This shoulder is turned by twenty-five degrees. "
                      "This elbow, by forty. Angles are all the motors know.") as tr:
            self.play(FadeIn(arm), run_time=1.2)
            self.wait(max(0.1, tr.get_remaining_duration() - 7.6))
            self.play(Create(ref1), Create(arc1), FadeIn(deg1), Indicate(arm.rings[0], color=Q_C, scale_factor=1.5),
                      run_time=1.6)
            self.wait(0.6)
            self.play(Create(ref2), Create(arc2), FadeIn(deg2), Indicate(arm.rings[1], color=Q_C, scale_factor=1.5),
                      run_time=1.6)
            self.wait(max(0.1, tr.get_remaining_duration() - 2.2))
            self.play(FadeIn(knows, shift=0.2 * UP), run_time=1.2)

        wants = VGroup(MathTex(r"(x,\ y)", font_size=52, color=X_C),
                       T("what the task needs", size=32, color=MUTED)).arrange(DOWN, buff=0.3).move_to([1.5, -1.9, 0])
        arrow = Arrow(knows.get_bottom(), wants.get_top(), buff=0.25, color=INK, stroke_width=4, tip_length=0.25)
        question = fit(T("Where is the hand?", size=40, color=LIT_C), 4.4)
        name = fit(T("forward kinematics", size=38, color=EMPH), 4.4)
        VGroup(question, name).arrange(DOWN, buff=0.4, aligned_edge=LEFT).next_to(arrow, RIGHT, buff=0.4)
        marks = VGroup(ref1, ref2, arc1, arc2, deg1, deg2)
        with self.say("But the job is never about angles. The job is to put the hand somewhere. So the first "
                      "question for any arm is: given the joint angles, where is the hand? Answering it is called "
                      "forward kinematics.") as tr:
            self.play(FadeOut(marks), run_time=0.6)
            self.play(arm_to(arm, np.deg2rad([70, -80])), run_time=1.8)
            self.play(arm_to(arm, Q_A), FadeIn(wants, shift=0.2 * UP), run_time=1.8)
            self.play(Indicate(arm.ee, color=X_C, scale_factor=2.0), run_time=1.0)
            self.wait(max(0.1, tr.get_remaining_duration() - 6.6))
            self.play(GrowArrow(arrow), Write(question), run_time=1.8)
            self.wait(max(0.1, tr.get_remaining_duration() - 2.2))
            self.play(Write(name), run_time=1.2)
        end_act(self)

    # ------------------------------------------------------------------------------------- act 1: two triangles
    def triangles(self):
        arm = planar_arm(Q_A, LENGTHS, base=BASE, scale=S)
        B, E, H = arm.joints
        C1, C2 = np.array([E[0], B[1], 0]), np.array([H[0], E[1], 0])        # the right-angle corners
        legs = [dashed(B, C1, INK), dashed(C1, E, INK), dashed(E, C2, INK), dashed(C2, H, INK)]
        arc1 = Arc(radius=1.0, start_angle=0, angle=Q_A[0], arc_center=B, color=Q_C, stroke_width=5)
        q1 = MathTex("q_1", font_size=40, color=Q_C).move_to(B + 1.5 * unit(Q_A[0] / 2))
        arm.links[1].set_opacity(0.2)
        arm.ee.set_opacity(0.2)
        arm.rings[1].set_stroke(opacity=0.2)

        def row(name, fn, y):
            """x = l1 cos q1 + l2 cos(q1 + q2), in pieces that can appear one at a time."""
            parts = MathTex(name, "=", rf"l_1 \{fn}", "q_1", "+", rf"l_2 \{fn}(", "q_1 + q_2", ")", font_size=40)
            parts[0].set_color(X_C)
            parts[3].set_color(Q_C)
            parts[6].set_color(Q_C)
            more = MathTex(rf"+\ l_3 \{fn}(", "q_1 + q_2 + q_3", r")\ + \ \cdots", font_size=40, color=MUTED)
            fit(parts, 6.0).move_to([3.4, y, 0])
            more.next_to(parts, DOWN, buff=0.3).align_to(parts, RIGHT)
            return parts, more

        (xrow, xmore), (yrow, ymore) = row("x", "cos", 2.2), row("y", "sin", 0.3)

        def flash(k):
            return ShowPassingFlash(Line(legs[k].get_start(), legs[k].get_end(), color=EMPH, stroke_width=9), time_width=1.0)

        with self.say("Start with one link. It is the long side of a right triangle. So its end is at the length "
                      "times the cosine of the angle, across, and the length times the sine, up.") as tr:
            self.play(FadeIn(arm), run_time=1.0)
            self.play(Create(arc1), FadeIn(q1), Create(legs[0]), Create(legs[1]), run_time=1.6)
            self.wait(max(0.1, tr.get_remaining_duration() - 6.2))
            self.play(FadeIn(xrow[:4]), flash(0), run_time=1.6)
            self.wait(max(0.1, tr.get_remaining_duration() - 2.2))
            self.play(FadeIn(yrow[:4]), flash(1), run_time=1.6)

        ext = DashedLine(E, E + 1.9 * unit(Q_A[0]), color=MUTED, stroke_width=3, dash_length=0.06)
        flat = dashed(E, E + 1.9 * RIGHT)
        arc2 = Arc(radius=0.8, start_angle=Q_A[0], angle=Q_A[1], arc_center=E, color=Q_C, stroke_width=5)
        q2 = MathTex("q_2", font_size=40, color=Q_C).move_to(E + 1.25 * unit(Q_A[0] + Q_A[1] / 2))
        arc1b = Arc(radius=0.8, start_angle=0, angle=Q_A[0], arc_center=E, color=Q_C, stroke_width=5)
        q1b = MathTex("q_1", font_size=40, color=Q_C).move_to(E + 1.3 * unit(Q_A[0] / 2))
        with self.say("The second link is another triangle, stacked on the end of the first. One thing to watch: "
                      "the elbow angle is measured from the first link, not from the floor. So the second link "
                      "points along the sum of the two angles.") as tr:
            self.play(arm.links[1].animate.set_opacity(1), arm.ee.animate.set_opacity(1),
                      arm.rings[1].animate.set_stroke(opacity=1), FadeOut(arc1), FadeOut(q1), run_time=1.2)
            self.wait(max(0.1, tr.get_remaining_duration() - 9.6))
            self.play(Create(ext), run_time=0.8)
            self.play(Create(arc2), FadeIn(q2), run_time=1.2)
            self.wait(max(0.1, tr.get_remaining_duration() - 4.6))
            self.play(Create(flat), run_time=0.8)
            self.play(Create(arc1b), FadeIn(q1b), run_time=1.0)
            self.play(Indicate(VGroup(arc1b, arc2), color=INK, scale_factor=1.15), run_time=1.4)

        number = T("(" + ", ".join(f"{v:.2f}" for v in HAND_A) + ")", size=36, color=X_C).next_to(H, UP, buff=0.3)
        with self.say("Add the two triangles, and you have the hand. This works. But every extra joint makes the "
                      "formula longer, and in three dimensions, with joints turning about different axes, it "
                      "gets out of hand.") as tr:
            self.play(FadeOut(VGroup(ext, flat, arc2, q2, arc1b, q1b)), run_time=0.6)
            self.play(Create(legs[2]), Create(legs[3]), run_time=1.0)
            self.play(FadeIn(xrow[4:]), flash(0), flash(2), run_time=1.5)
            self.play(FadeIn(yrow[4:]), flash(1), flash(3), run_time=1.5)
            self.play(FadeIn(number, shift=0.2 * UP), Indicate(arm.ee, color=X_C, scale_factor=1.8), run_time=1.0)
            self.wait(max(0.1, tr.get_remaining_duration() - 5.2))
            self.play(FadeIn(xmore, shift=0.2 * DOWN), run_time=1.0)
            self.play(FadeIn(ymore, shift=0.2 * DOWN), run_time=1.0)
        self.wait(0.6)
        end_act(self)

    # ------------------------------------------------------------------------------------- act 2: frames and their product
    def frames(self):
        r = rig(Q_A, LENGTHS, BASE2, S, tags=True)
        B, E, H = r.arm.joints
        with self.say("Here is a better way, with the transforms from the last part. Give every link its own "
                      "frame. One fixed to the base. One at the shoulder, riding on the first link. One at the "
                      "elbow, riding on the second. And one at the hand.") as tr:
            self.play(FadeIn(r.arm), run_time=2.6)                      # across "here is a better way ... last part"
            self.wait(max(0.1, tr.get_remaining_duration() - 11.2))
            for link in r.arm.links:                                    # "give every link its own frame": each in turn
                self.play(Indicate(link, color=EMPH, scale_factor=1.08), run_time=0.9)
            for k, pause in enumerate([1.0, 1.9, 1.7, 0.2]):
                self.play(*[GrowArrow(a) for a in r.frames[k]], FadeIn(r.tags[k]), run_time=1.0)
                self.wait(pause)

        ghost = frame2d(B, Q_A[0], width=8)
        name = MathTex(r"T_{12}", "(", "q_2", ")", font_size=52).move_to([3.4, 2.2, 0])
        name[2].set_color(Q_C)
        what = label("frame 2, described from frame 1", size=28).next_to(name, DOWN, buff=0.3)
        steps = VGroup(VGroup(T("slide along the link", size=34), T("fixed by how the arm is built", size=28, color=MUTED))
                       .arrange(DOWN, buff=0.15),
                       VGroup(T("then turn by the joint angle", size=34, color=Q_C), T("the part that changes", size=28, color=MUTED))
                       .arrange(DOWN, buff=0.15)).arrange(DOWN, buff=0.7).move_to([3.4, -0.9, 0])
        with self.say("Each frame is described from the frame before it, by one transform. That transform has two "
                      "steps. A slide along the link, which never changes. Then a turn by the joint angle, which "
                      "does.") as tr:
            self.play(FadeIn(name), FadeIn(what), Indicate(r.frames[1], scale_factor=1.15, color=INK),
                      Indicate(r.frames[2], scale_factor=1.15, color=INK), run_time=1.6)
            self.wait(max(0.1, tr.get_remaining_duration() - 7.4))
            self.add(ghost)
            self.play(rebuild(ghost, lambda al: frame2d(B + al * (E - B), Q_A[0], width=8)), FadeIn(steps[0]), run_time=2.2)
            self.wait(max(0.1, tr.get_remaining_duration() - 3.6))
            self.play(rebuild(ghost, lambda al: frame2d(E, Q_A[0] + al * Q_A[1], width=8)), FadeIn(steps[1]), run_time=2.2)
        self.play(FadeOut(ghost), FadeOut(steps), FadeOut(name), FadeOut(what), run_time=0.6)

        prod = MathTex(r"T_{\text{base},\text{tip}}", "=", r"T_{\text{base},1}(q_1)", r"\,T_{12}(q_2)", r"\,T_{2,\text{tip}}",
                       font_size=44)
        fit(prod, 6.2).move_to([3.4, 2.7, 0])
        M = num_matrix(product2(Q_A), places=2, size=40, colors=[*AXIS_COLORS[:2], X_C], cell=(1.5, 0.85)).move_to([3.9, 0.4, 0])
        for e in M.entries[2]:
            e.set_color(MUTED)
        eq = MathTex("=", font_size=52).next_to(M, LEFT, buff=0.3)
        pos_box = M.block(range(2), [2], color=X_C)
        rot_box = M.block(range(2), range(2), color=INK)
        above = M.brackets.get_top()[1] + 0.32
        pos_tag = T("hand", size=28, color=X_C).move_to([pos_box.get_x(), above, 0])
        rot_tag = T("orientation", size=28).move_to([rot_box.get_x(), above, 0])
        same = VGroup(T("the triangles gave", size=30, color=MUTED),
                      T("(" + ", ".join(f"{v:.2f}" for v in HAND_A) + ")", size=36, color=X_C)).arrange(RIGHT, buff=0.3)
        same.move_to([3.6, -1.9, 0])
        Q_B = np.deg2rad([60.0, -70.0])
        with self.say("Multiply the transforms in order, from the base to the tip. The last column of the product "
                      "is the position of the hand: the same two numbers that the triangles gave. And the other "
                      "columns give its orientation, for free.") as tr:
            self.play(Write(prod), run_time=1.8)
            self.play(FadeIn(M), FadeIn(eq), run_time=1.0)
            self.wait(max(0.1, tr.get_remaining_duration() - 10.6))
            self.play(Create(pos_box), FadeIn(pos_tag), Indicate(r.arm.ee, color=X_C, scale_factor=1.8), run_time=1.4)
            self.wait(0.8)
            self.play(FadeIn(same, shift=0.2 * UP), run_time=1.0)
            self.wait(max(0.1, tr.get_remaining_duration() - 4.6))
            self.play(Create(rot_box), FadeIn(rot_tag), Indicate(r.frames[3], color=INK, scale_factor=1.2), run_time=1.4)
            self.play(FadeOut(same), run_time=0.4)
            self.play(rebuild(r, lambda al: rig(Q_A + al * (Q_B - Q_A), LENGTHS, BASE2, S, tags=True)),
                      UpdateFromAlphaFunc(M, lambda m, al: m.set_values(product2(Q_A + al * (Q_B - Q_A)))),
                      run_time=max(2.0, tr.get_remaining_duration() + 0.6))
        self.wait(1.0)
        end_act(self)

    # ------------------------------------------------------------------------------------- act 3: what a joint moves
    def downstream(self):
        base, s = np.array([-4.7, -2.4, 0.0]), 2.4
        r = rig(Q3, LENGTHS3, base, s)
        prod = MathTex(r"T_{\text{base},\text{tip}}", "=", r"T_{\text{base},1}(q_1)", r"\,T_{12}(q_2)", r"\,T_{23}(q_3)",
                       r"\,T_{3,\text{tip}}", font_size=46)                 # the notebook's names: T_base_1 T_1_2 T_2_3 T_3_tip
        fit(prod, 6.8).move_to([3.1, 2.0, 0])                             # 3.1 + 3.4 = 6.5; the arm stays left of -0.5
        factors = prod[2:]
        joint_names = ["the shoulder turns", "the elbow turns", "the wrist turns"]

        def wiggle(j, amount, run_time):
            """Turn joint j (0-based) out and back; colour what moves, on the arm and in the product."""
            caption = T(joint_names[j], size=34, color=EMPH).move_to([3.4, 0.2, 0])
            moves = Brace(factors[j:], DOWN, buff=0.15, color=EMPH)
            moves_tag = label("moves", size=28, color=EMPH).next_to(moves, DOWN, buff=0.1)
            extra = [moves, moves_tag, caption]
            if j > 0:
                stays = Brace(factors[:j], UP, buff=0.15, color=MUTED)
                extra += [stays, label("stays", size=28, color=MUTED).next_to(stays, UP, buff=0.1)]
            self.play(*[f.animate.set_color(EMPH if k >= j else MUTED) for k, f in enumerate(factors)],
                      *[FadeIn(m) for m in extra], r.arm.links[j:].animate.set_color(EMPH), run_time=0.6)

            def at(al):
                q = Q3.copy()
                q[j] += amount * np.sin(TAU * al)
                return rig(q, LENGTHS3, base, s, moving_from=j)

            self.play(rebuild(r, at, rate_func=linear), run_time=run_time)
            self.play(*[FadeOut(m) for m in extra], *[f.animate.set_color(INK) for f in factors],
                      r.arm.links.animate.set_color(LINK_C), run_time=0.5)

        with self.say("Now watch what the product means. Turn only the last joint, and only the hand moves. Turn "
                      "the elbow, and everything after the elbow swings with it, while the link before it stays "
                      "still.") as tr:
            self.play(FadeIn(r), Write(prod), run_time=1.6)
            self.wait(max(0.1, tr.get_remaining_duration() - 10.4))
            wiggle(2, np.deg2rad(40), 3.0)
            wiggle(1, np.deg2rad(35), max(3.0, tr.get_remaining_duration() - 1.2))
        rule = VGroup(T("A joint moves everything after it,", size=34, color=EMPH),
                      T("and nothing before it.", size=34, color=EMPH)).arrange(DOWN, buff=0.2)
        fit(rule, 5.8).move_to([3.4, -1.6, 0])
        with self.say("Turn the shoulder, and the whole arm goes. Each joint angle sits in one factor of the "
                      "product, and that factor carries every factor to its right. A joint moves everything after "
                      "it, and nothing before it.") as tr:
            wiggle(0, np.deg2rad(25), 3.2)
            self.play(LaggedStart(*[Indicate(f, color=EMPH, scale_factor=1.2) for f in factors], lag_ratio=0.5),
                      run_time=max(1.5, tr.get_remaining_duration() - 4.4))
            self.play(Write(rule), run_time=2.0)
        self.wait(1.0)
        end_act(self)

    # ------------------------------------------------------------------------------------- act 4: the workspace
    def workspace(self):
        c, s = np.array([-3.0, -0.3, 0.0]), 1.75
        l1, l2 = LENGTHS
        turns, n = 8, 1600

        def q_of(al):                                   # the shoulder goes round `turns` times while the elbow folds
            return np.array([TAU * turns * al, PI * al])

        alphas = np.linspace(0, 1, n + 1)
        tips = np.array([fk_planar(q_of(al), LENGTHS)[-1] for al in alphas])
        trail_pts = c + s * np.hstack([tips, np.zeros((n + 1, 1))])

        def bare_arm(q, base_opacity=0.0):
            """The arm of this act, its pedestal faded out so that it does not cover the hole of the ring."""
            arm = planar_arm(q, LENGTHS, base=c, scale=s)
            arm.base.set_opacity(base_opacity)
            return arm

        def swing(arm, q0, q1):
            """arm_to for the bare arm (arm_to would draw the pedestal again)."""
            q0, q1 = np.asarray(q0, float), np.asarray(q1, float)
            return rebuild(arm, lambda al: bare_arm(q0 + al * (q1 - q0)))

        def stage(al):
            k = max(1, int(round(al * n)))
            trail = VMobject(color=X_C, stroke_width=3, stroke_opacity=0.75).set_points_as_corners(trail_pts[:k + 1])
            return VGroup(trail, bare_arm(q_of(alphas[k]), base_opacity=max(0.0, 1.0 - al / 0.15)))   # gone early in the sweep

        st = stage(0)
        with self.say("Now ask the question for every pair of angles at once. Sweep the shoulder round and round, "
                      "while the elbow slowly folds, and mark every place the hand visits.") as tr:
            self.play(FadeIn(st), run_time=1.0)
            self.wait(max(0.1, tr.get_remaining_duration() - 6.5))
            self.play(rebuild(st, stage, rate_func=linear), run_time=max(8.0, tr.get_remaining_duration() + 1.5))

        trail = st[0]
        arm = bare_arm([0.0, PI])                                       # the same pose as the end of the sweep
        self.remove(st)
        self.add(trail, arm)
        ring = Annulus(inner_radius=s * R_IN, outer_radius=s * R_OUT, color=X_C, fill_opacity=0.28, stroke_width=0).move_to(c)
        outer = Circle(radius=s * R_OUT, color=X_C, stroke_width=4).move_to(c)
        inner = Circle(radius=s * R_IN, color=X_C, stroke_width=4).move_to(c)
        title = T("the workspace", size=42, color=X_C).move_to([3.5, 2.4, 0])
        rows = VGroup(
            VGroup(T("outer edge: the arm straight", size=30),
                   MathTex(r"l_1 + l_2 =", rf"{R_OUT:.1f}\ \text{{m}}", font_size=44)).arrange(DOWN, buff=0.2),
            VGroup(T("inner edge: the arm folded back", size=30),
                   MathTex(r"l_1 - l_2 =", rf"{R_IN:.1f}\ \text{{m}}", font_size=44)).arrange(DOWN, buff=0.2),
        ).arrange(DOWN, buff=0.6).move_to([3.5, 0.3, 0])
        with self.say("The marks fill a ring. Its outer edge is the arm stretched out straight: the two lengths "
                      "added. Its inner edge is the arm folded back on itself: the two lengths subtracted.") as tr:
            self.add(ring)
            self.bring_to_front(arm)
            self.play(FadeIn(ring), trail.animate.set_stroke(opacity=0.3), run_time=1.5)
            self.wait(max(0.1, tr.get_remaining_duration() - 9.6))
            self.play(swing(arm, [0.0, PI], [0.9, 0.0]), Create(outer), FadeIn(rows[0]), run_time=2.2)
            self.wait(max(0.1, tr.get_remaining_duration() - 4.4))
            self.play(swing(arm, [0.9, 0.0], [0.9, PI]), Create(inner), FadeIn(rows[1]), run_time=2.2)

        target = c + s * np.append(TARGET, 0)
        cross = VGroup(Line(UL, DR), Line(UR, DL)).scale(0.16).set_stroke(INK, 6).move_to(target)
        out = label("out of reach", size=30, color=EMPH).next_to(cross, RIGHT, buff=0.3)
        aim = np.arctan2(TARGET[1], TARGET[0])
        with self.say("This ring is the workspace: every place the hand can reach. A target outside it cannot be "
                      "reached, whatever the controller does.") as tr:
            self.play(Write(title), Indicate(ring, color=X_C, scale_factor=1.03), run_time=1.6)
            self.wait(max(0.1, tr.get_remaining_duration() - 4.6))
            self.play(FadeIn(cross, scale=2.0), run_time=0.8)
            self.play(swing(arm, [0.9, PI], [aim, 0.0]), run_time=1.8)
            self.play(FadeIn(out), Indicate(cross, color=EMPH, scale_factor=1.4), run_time=1.0)
        self.wait(1.0)
        end_act(self)

    # ------------------------------------------------------------------------------------- act 5: the Panda
    def panda(self):
        o, s = np.array([-3.9, -3.1, 0.0]), 6.3                       # the base on screen, scene units per metre

        def skeleton(q):
            """The joint frames from fk joined by lines, a triad on each, and the tool point."""
            joint_frames, T_tip = fk(CHAIN, q)
            origins = [np.zeros(3)] + [F[:3, 3] for F in joint_frames] + [T_tip[:3, 3]]
            bones = path3d(s * np.array(origins), color=LINK_C, stroke_width=9)
            triads = VGroup(*[triad(F[:3, :3], p=s * F[:3, 3], length=0.62, stroke_width=4) for F in joint_frames])
            tool = Dot(proj(s * T_tip[:3, 3]), radius=0.12, color=X_C)
            g = VGroup(bones, triads, tool).shift(o)
            g.bones, g.triads, g.tool = bones, triads, tool
            return g

        floor = Line(o + 1.1 * LEFT, o + 1.1 * RIGHT, color=MUTED, stroke_width=3)
        robot_name = label("Franka Panda", size=30).next_to(floor, RIGHT, buff=0.4).shift(0.3 * UP)
        sk = skeleton(Q_HOME)
        count = VGroup(Integer(len(CHAIN.axes), font_size=56, color=Q_C), T("joints,", size=36),
                       Integer(len(sk.triads), font_size=56), T("frames", size=36)).arrange(RIGHT, buff=0.25)
        count.move_to([3.3, 2.3, 0])
        # a number beside every frame, so that all seven can be counted where two share an origin
        pair12, pair56 = T("1, 2", size=28), T("5, 6", size=28)
        numbers = [pair12[0], pair12[1:], T("3", size=28), T("4", size=28), pair56[0], pair56[1:], T("7", size=28)]
        at = [t.axes[0].get_start() for t in sk.triads]                     # the frame origins on screen
        for tag, k, offset in [(pair12, 0, (-0.55, -0.25)), (numbers[2], 2, (-0.44, -0.16)), (numbers[3], 3, (0.0, 0.43)),
                               (pair56, 4, (-0.62, 0.41)), (numbers[6], 6, (0.27, 0.33))]:
            tag.move_to(at[k] + np.array([*offset, 0.0]))
        shared = label("1 and 2 share an origin, as do 5 and 6", size=26).move_to([3.3, 1.55, 0])
        recipe = VGroup(T("each frame:", size=32, color=MUTED), T("a fixed offset, from the model file", size=32),
                        T("then a turn about its blue axis", size=32, color=Q_C)).arrange(DOWN, buff=0.3)
        recipe.move_to([3.3, 0.2, 0])                                  # its widest line ends at x = 6.51
        with self.say("A real arm is the same idea in three dimensions. This is the skeleton of the Franka Panda, "
                      "the arm we use for the rest of the course. Seven joints, so seven frames. Each is a fixed "
                      "offset from the one before, read from the robot's model file, followed by a turn about "
                      "its own blue axis.") as tr:
            self.play(FadeIn(floor), Create(sk.bones), FadeIn(sk.tool), run_time=2.0)
            self.wait(max(0.1, tr.get_remaining_duration() - 18.0))
            self.play(FadeIn(robot_name), run_time=0.8)
            self.wait(max(0.1, tr.get_remaining_duration() - 11.0))
            self.play(LaggedStart(*[AnimationGroup(FadeIn(t, scale=0.5), FadeIn(n)) for t, n in zip(sk.triads, numbers)],
                                  lag_ratio=0.5), FadeIn(count), run_time=3.5)
            self.play(FadeIn(shared), run_time=0.8)
            self.wait(max(0.1, tr.get_remaining_duration() - 6.0))
            self.play(FadeIn(recipe[:2]), run_time=1.0)
            self.wait(max(0.1, tr.get_remaining_duration() - 2.4))
            self.play(FadeIn(recipe[2]), *[Indicate(t.axes[2], color=AXIS_COLORS[2], scale_factor=1.5) for t in sk.triads],
                      run_time=1.6)

        prod = MathTex(r"T_{\text{base},\text{tcp}}", "=",                 # the notebook's T_base_tcp, one factor per joint
                       r"T_{\text{base},1}(q_1)\,T_{12}(q_2)\,\cdots\,T_{67}(q_7)\,T_{7,\text{tcp}}", font_size=40)
        fit(prod, 6.4).move_to([3.3, 2.9, 0])                             # 3.3 + 3.2 = 6.5
        M = num_matrix(fk(CHAIN, Q_HOME)[1], places=2, size=34, colors=[*AXIS_COLORS, X_C], cell=(1.3, 0.8)).move_to([3.7, 0.3, 0])
        for e in M.entries[3]:
            e.set_color(MUTED)
        eq = MathTex("=", font_size=48).next_to(M, LEFT, buff=0.25)
        rot_box = M.block(range(3), range(3), color=INK)
        pos_box = M.block(range(3), [3], color=X_C)
        above = M.brackets.get_top()[1] + 0.32
        rot_tag = T("which way it points", size=28).move_to([rot_box.get_x(), above, 0])
        pos_tag = T("where", size=28, color=X_C).move_to([pos_box.get_x(), above, 0])

        def move(q0, q1, run_time):
            self.play(rebuild(sk, lambda al: skeleton(q0 + al * (q1 - q0))),
                      UpdateFromAlphaFunc(M, lambda m, al: m.set_values(fk(CHAIN, q0 + al * (q1 - q0))[1])), run_time=run_time)

        with self.say("Multiply seven four by four matrices, and out comes the pose of the hand: where it is, and "
                      "which way it points. Bend the elbow, and the forearm and the hand follow, while the "
                      "shoulder stays where it was.") as tr:
            self.play(FadeOut(count), FadeOut(recipe), FadeOut(shared), *[FadeOut(n) for n in numbers], run_time=0.5)
            self.play(Write(prod), FadeIn(M), FadeIn(eq), run_time=1.8)
            self.wait(max(0.1, tr.get_remaining_duration() - 9.4))
            self.play(Create(pos_box), FadeIn(pos_tag), Indicate(sk.tool, color=X_C, scale_factor=1.8), run_time=1.2)
            self.play(Create(rot_box), FadeIn(rot_tag), run_time=1.2)
            self.wait(max(0.1, tr.get_remaining_duration() - 5.6))
            move(Q_HOME, Q_BENT, 2.6)
            move(Q_BENT, Q_HOME, max(2.0, tr.get_remaining_duration()))

        check = VGroup(VGroup(T("checked against MuJoCo", size=30), T(f"on {N_CHECK:,} random poses", size=30))
                       .arrange(DOWN, buff=0.15),
                       VGroup(T("largest gap", size=30, color=MUTED),
                              MathTex(sci(DIFFERENCE) + r"\ \text{m}", font_size=40, color=EMPH)).arrange(RIGHT, buff=0.3))
        check.arrange(DOWN, buff=0.22).move_to([3.7, -2.5, 0])
        assert check.width <= 5.6 and check.get_bottom()[1] >= -3.5 and check.get_top()[1] < M.get_bottom()[1] - 0.2
        with self.say("In the notebook, you check this product against the simulator, MuJoCo, on a thousand "
                      "random poses. They agree to about fifteen decimal places.") as tr:
            self.play(FadeIn(check[0]), run_time=1.0)
            move(Q_HOME, Q_TWIST, 2.4)
            self.wait(max(0.1, tr.get_remaining_duration() - 3.4))
            self.play(FadeIn(check[1], shift=0.2 * UP), run_time=1.0)
            move(Q_TWIST, Q_HOME, 2.4)
        self.wait(1.0)
