"""Part 5 - dynamics and simulation.

Hook: one arm in two poses, the same shoulder torque, different accelerations.  Act 1: F = m a becomes the
manipulator equation on the two-link arm.  Act 2: the mass matrix changing as the elbow folds ("felt inertia").
Act 3: the pendulum's phase plane, where Euler's method spirals outwards and the semi-implicit step stays on a
closed loop.  Act 4: one step of a physics engine as a pipeline, and the cart-pole it will drive later.

Everything on screen is computed by r101.dynamics when the scene renders.  The facts that the narration states in
words are asserted below, so the script cannot drift from the physics.
"""
from style import *
import mujoco
from r101.dynamics import (Arm2Params, arm2_mass_matrix, arm2_forward_dynamics, arm2_energy, PendulumParams,
                           pendulum_dynamics, pendulum_energy, euler_step, semi_implicit_euler_step, rk4_step,
                           CartPoleParams, cartpole_dynamics)

# ---- the two-link arm: its mass matrix stretched out and folded, and a fall with the motors off
ARM = Arm2Params()
LENGTHS = [ARM.l1, ARM.l2]
FOLD = np.deg2rad(150)                                   # "folded": the elbow bent back by 150 degrees
M_OPEN, M_FOLD = arm2_mass_matrix([0.0, 0.0], ARM), arm2_mass_matrix([0.0, FOLD], ARM)
RATIO = M_OPEN[0, 0] / M_FOLD[0, 0]                      # how much faster the folded arm speeds up, elbow held stiff
assert 3 < RATIO < 4                                     # "more than three times", "less than a third"
assert M_OPEN[0, 1] > 0.5 and abs(M_FOLD[0, 1]) < 0.2    # the coupling entries are there, and change with the pose


def arm_xdot(x, tau):
    """State derivative of the two-link arm, x = [q1, q2, q1_dot, q2_dot]."""
    return np.concatenate([x[2:], arm2_forward_dynamics(x[:2], x[2:], tau, ARM)])


FALL_DT = 0.002
FALL = [np.zeros(4)]                                     # released stretched out horizontally, at rest
for _ in range(1500):                                    # 3 seconds
    FALL.append(rk4_step(arm_xdot, FALL[-1], np.zeros(2), FALL_DT))
FALL = np.array(FALL)
_E = np.array([arm2_energy(x[:2], x[2:], ARM) for x in FALL])
assert np.abs(_E - _E[0]).max() < 1e-5                   # the fall is a faithful simulation: energy is conserved

# ---- the pendulum, released from 1 radian, simulated three ways with the same step
PEND = PendulumParams()
PEND_DT, PEND_STEPS = 0.02, 400                          # 8 seconds


def _pend_f(x, u):
    return pendulum_dynamics(x, u, PEND)


def _pend_accel(q, v, u):
    return pendulum_dynamics(np.array([q, v]), u, PEND)[1]


def _simulate(step):
    xs = [np.array([1.0, 0.0])]
    for _ in range(PEND_STEPS):
        xs.append(step(xs[-1]))
    return np.array(xs)


TRUE = _simulate(lambda x: rk4_step(_pend_f, x, 0.0, PEND_DT))
EULER = _simulate(lambda x: euler_step(_pend_f, x, 0.0, PEND_DT))
SEMI = _simulate(lambda x: np.array(semi_implicit_euler_step(_pend_accel, x[0], x[1], 0.0, PEND_DT)))
E_TRUE, E_EULER, E_SEMI = (pendulum_energy(xs.T, PEND) for xs in (TRUE, EULER, SEMI))
E_TOP = pendulum_energy(np.array([np.pi, 0.0]), PEND)
assert np.abs(E_TRUE - E_TRUE[0]).max() < 1e-4           # "the energy never changes": the reference path is closed
assert np.all(np.diff(E_EULER) > 0) and E_EULER[-1] > 2.5 * E_EULER[0]   # "every step lands outside", "gaining energy"
assert E_EULER.max() < E_TOP                             # it keeps swinging (never goes over the top) while on screen
assert np.abs(E_SEMI - E_SEMI[0]).max() < 0.05 * E_SEMI[0]               # "stays on a closed loop"

# ---- the cart-pole, released just off upright with no force
CART = CartPoleParams()
CART_DT = 0.005
POLE = [np.array([0.0, 0.05, 0.0, 0.0])]
for _ in range(360):                                     # 1.8 seconds: the pole falls and swings through hanging
    POLE.append(rk4_step(lambda x, u: cartpole_dynamics(x, u, CART), POLE[-1], 0.0, CART_DT))
POLE = np.array(POLE)
assert np.abs(POLE[:, 1]).max() > np.pi / 2              # "falls over"

STEPS_PER_SECOND = round(1 / mujoco.MjModel.from_xml_string("<mujoco/>").opt.timestep)
assert STEPS_PER_SECOND == 500                           # "five hundred times per simulated second"


def arm_pic(q, base, scale):
    """The planar arm without its pedestal (it hangs and falls here, so there is no floor under it)."""
    arm = planar_arm(q, LENGTHS, base=base, scale=scale)
    arm.base.set_opacity(0)
    return arm


def torque_arc(centre, radius=0.5, start=-0.6, angle=4.2, color=F_C):
    """A curved arrow around a joint: a torque, counter-clockwise for a positive angle."""
    arc = Arc(radius=radius, start_angle=start, angle=angle, arc_center=centre, color=color, stroke_width=5)
    arc.add_tip(tip_length=0.2, tip_width=0.2)
    return arc


class Part05(R101Scene):
    def construct(self):
        title_card(self, 5)
        self.hook()
        self.newton()
        self.manipulator()
        self.inertia()
        self.phase_plane()
        self.integrators()
        self.pipeline()
        self.cartpole()
        end_act(self)
        with self.say("Dynamics is F equals m a, written in joint space. And a simulation is that equation, "
                      "integrated in small steps.") as tr:
            takeaway(self, "Dynamics: F = ma in joint space. Simulation: small steps.", keep=[self.header],
                     hold=max(2.0, tr.duration - 1.2))
        with self.say("Dynamics is the model in the middle of the loop: it predicts how the robot will move. In the "
                      "next part, feedback makes it move the way we want."):
            loop_outro(self, 5)

    # ------------------------------------------------------------------------------------- hook
    def hook(self):
        scale, T_RUN = 1.35, 1.0
        bases = [np.array([-5.2, -0.5, 0]), np.array([1.4, -0.5, 0])]
        elbows, inertias = [0.0, FOLD], [M_OPEN[0, 0], M_FOLD[0, 0]]
        torque = 2 * np.deg2rad(25) * M_OPEN[0, 0] / T_RUN**2          # turns the stretched arm by 25 degrees in T_RUN

        def turned(k, al):
            """Angle of arm k after the fraction `al` of the run: constant torque, so constant acceleration."""
            return 0.5 * torque / inertias[k] * (al * T_RUN) ** 2

        arms = [arm_pic([0.0, elbows[k]], bases[k], scale) for k in range(2)]
        arcs = [torque_arc(b) for b in bases]
        names = [T(n, size=32).move_to(b + np.array([1.7, -1.0, 0])) for n, b in zip(["stretched out", "folded"], bases)]
        tags = [label("same torque", size=26, color=F_C).next_to(a, UP, buff=0.15) for a in arcs]
        tags[1].next_to(arcs[1], LEFT, buff=0.35).shift(0.5 * DOWN)     # clear of the folded arm's tip as it turns
        counters = []
        for b in bases:
            row = VGroup(T("turned", size=30, color=MUTED), Integer(0, unit=r"^\circ", font_size=46, color=Q_C))
            counters.append(row.arrange(RIGHT, buff=0.3).move_to(b + np.array([1.7, -1.8, 0])))
        note = label("elbow held stiff, gravity ignored", size=26).move_to([0, -3.2, 0])

        with self.say("Here is one robot arm in two poses: stretched out, and folded. Hold the elbow stiff, ignore "
                      "gravity for a moment, and let the shoulder motor push with exactly the same torque in both.") as tr:
            self.play(FadeIn(arms[0]), FadeIn(names[0]), run_time=1.2)
            self.play(FadeIn(arms[1]), FadeIn(names[1]), run_time=1.2)
            self.wait(1.5)                                              # "Hold the elbow stiff" starts 4.2 s into the line
            self.play(FadeIn(note), *[Indicate(a.rings[1], color=EMPH, scale_factor=1.7) for a in arms], run_time=1.5)
            self.wait(max(0.1, tr.get_remaining_duration() - 4.2))
            self.play(*[Create(a) for a in arcs], *[FadeIn(t) for t in tags], run_time=1.5)
            self.play(*[Indicate(a, color=F_C, scale_factor=1.15) for a in arcs], run_time=1.2)
        question = fit(T("Same torque. Same acceleration?", size=42, color=LIT_C), 8.0).move_to([0.6, 2.9, 0])

        def run(k):
            return [rebuild(arms[k], lambda al: arm_pic([turned(k, al), elbows[k]], bases[k], scale), rate_func=linear),
                    UpdateFromAlphaFunc(counters[k][1], lambda m, al: m.set_value(np.rad2deg(turned(k, al)))
                                        .next_to(counters[k][0], RIGHT, buff=0.3), rate_func=linear)]

        final = [np.rad2deg(turned(k, 1.0)) for k in range(2)]
        assert final[1] > 3 * final[0]                                  # "more than three times as far"
        with self.say("Does the arm speed up equally fast? No. In the same time, the folded arm turns more than "
                      "three times as far. Why the same push gives a different motion is the subject of this "
                      "lesson: dynamics.") as tr:
            self.play(Write(question), FadeIn(counters[0]), FadeIn(counters[1]), run_time=1.5)
            self.wait(0.6)
            self.play(*run(0), *run(1), run_time=3.2)
            self.play(Indicate(counters[1][1], color=EMPH, scale_factor=1.3), run_time=1.2)
            self.wait(max(0.1, tr.get_remaining_duration() - 5.8))                      # "Why the same push"
            self.play(*[Indicate(a, color=F_C, scale_factor=1.15) for a in arcs],
                      *[Indicate(t, color=F_C, scale_factor=1.1) for t in tags], run_time=1.2)
            self.wait(max(0.1, tr.get_remaining_duration() - 4.4))                      # "gives a different motion"
            self.play(*[Indicate(a.links, color=EMPH, scale_factor=1.05) for a in arms], run_time=1.2)
            self.wait(max(0.1, tr.get_remaining_duration() - 2.6))                      # "the subject of this lesson"
            self.play(Indicate(question, color=EMPH, scale_factor=1.08), run_time=1.2)
            self.wait(max(0.1, tr.get_remaining_duration() - 0.2))
        end_act(self)

    # ------------------------------------------------------------------------------------- act 1: F = m a
    def newton(self):
        eq = [MathTex("F", "=", "m", "a", font_size=64), MathTex(r"\tau", "=", "I", r"\ddot\theta", font_size=64),
              MathTex(r"\tau", "=", "M(q)", r"\ddot q", font_size=64)]
        for e, y in zip(eq, [2.2, 0.9, -0.4]):
            e[0].set_color(F_C)
            e.shift(np.array([1.2, y, 0]) - e[1].get_center())          # line the three up on their equals signs
        eq[1][3].set_color(Q_C)
        eq[2][3].set_color(Q_C)
        words = [label(w, size=26).next_to(e, RIGHT, buff=0.6) for w, e in
                 zip(["a mass on a line", "one link on a hinge", "an arm"], eq)]

        floor = Line([-6.2, -1.0, 0], [-1.2, -1.0, 0], color=MUTED, stroke_width=3)
        block = Square(0.9).set_fill(FAINT, 1).set_stroke(LINK_C, 3).move_to([-4.6, -0.55, 0])
        push = Arrow(block.get_left() + 1.2 * LEFT, block.get_left(), buff=0, color=F_C, stroke_width=7)
        push.next_to(block, LEFT, buff=0.05)
        mass = VGroup(block, push)
        with self.say("Start with Newton. A force on a mass gives it an acceleration: F equals m a.") as tr:
            self.play(Create(floor), FadeIn(block), run_time=1.0)
            self.play(GrowArrow(push), run_time=0.8)
            self.play(mass.animate(rate_func=rush_into).shift(2.6 * RIGHT), Write(eq[0]), FadeIn(words[0]),
                      run_time=max(1.5, tr.get_remaining_duration()))

        base, scale = np.array([-4.6, -1.2, 0]), 1.2
        link = planar_arm([0.25], [2.0], base=base, scale=scale)
        arc = torque_arc(base, radius=0.55)
        with self.say("For one link turning on a hinge, the same law reads: torque equals inertia times angular "
                      "acceleration.") as tr:
            self.play(FadeOut(mass), FadeOut(floor), FadeIn(link), run_time=1.0)
            self.play(Create(arc), Write(eq[1]), FadeIn(words[1]), run_time=1.5)
            self.play(rebuild(link, lambda al: planar_arm([0.25 + 1.1 * al**2], [2.0], base=base, scale=scale),
                              rate_func=linear), run_time=max(1.5, tr.get_remaining_duration()))

        base2, scale2 = np.array([-5.0, -1.4, 0]), 1.45
        q_show = np.array([0.5, 0.9])
        arm = arm_pic(q_show, base2, scale2)
        arcs = VGroup(torque_arc(arm.joints[0], radius=0.5), torque_arc(arm.joints[1], radius=0.45))
        matrix_form = MathTex(r"\begin{bmatrix}\tau_1\\ \tau_2\end{bmatrix}", "=",
                              r"\begin{bmatrix}M_{11} & M_{12}\\ M_{21} & M_{22}\end{bmatrix}",
                              r"\begin{bmatrix}\ddot q_1\\ \ddot q_2\end{bmatrix}", font_size=46)
        matrix_form[0].set_color(F_C)
        matrix_form[3].set_color(Q_C)
        matrix_form.shift(np.array([1.2, -2.2, 0]) - matrix_form[1].get_center())
        with self.say("Give the arm a second link, and every symbol grows. The torque becomes a list, one entry "
                      "per motor. The acceleration becomes a list, one entry per joint. And the mass becomes a "
                      "matrix.") as tr:
            self.play(FadeOut(link), FadeOut(arc), FadeIn(arm), run_time=1.0)
            self.play(Write(eq[2]), FadeIn(words[2]), run_time=1.2)
            self.wait(max(0.1, tr.get_remaining_duration() - 8.6))
            self.play(Create(arcs), FadeIn(matrix_form[0]), FadeIn(matrix_form[1]), run_time=1.5)
            self.play(Indicate(matrix_form[0], color=F_C, scale_factor=1.15), run_time=1.2)
            self.play(FadeIn(matrix_form[3]), run_time=0.8)
            self.play(Indicate(matrix_form[3], color=Q_C, scale_factor=1.15), run_time=1.6)
            self.wait(max(0.1, tr.get_remaining_duration() - 2.6))
            self.play(FadeIn(matrix_form[2]), run_time=0.8)
            self.play(Indicate(matrix_form[2], color=EMPH, scale_factor=1.12), run_time=1.5)
        self.wait(0.6)
        end_act(self)

    def manipulator(self):
        base, scale = np.array([-3.9, 1.3, 0]), 1.25
        arm = arm_pic(FALL[0, :2], base, scale)
        mount = Dot(base, radius=0.05, color=MUTED)
        full = MathTex(r"\tau", "=", r"M(q)\,\ddot q", r"\;+\;", r"C(q,\dot q)\,\dot q", r"\;\;+\;\;", "g(q)", font_size=48)
        full[0].set_color(F_C)
        full.move_to([2.75, 1.9, 0])
        assert full.get_right()[0] < 6.5 and full.get_left()[0] > -1.0
        names = ["inertia", "velocity products", "gravity"]
        braces = [Brace(full[i], DOWN, buff=0.15, color=MUTED) for i in (2, 4, 6)]
        tags = [label(n, size=26, color=INK).next_to(b, DOWN, buff=0.12) for n, b in zip(names, braces)]

        def weights(q):
            """Red arrows at the two centres of mass: the links' weights."""
            j = arm_pic(q, base, scale).joints
            com = [(j[0] + j[1]) / 2, (j[1] + j[2]) / 2]
            return VGroup(*[Arrow(c, c + 0.8 * DOWN, buff=0, color=F_C, stroke_width=5, tip_length=0.2) for c in com])

        pulls = weights(FALL[0, :2])
        with self.say("Two more terms join in. Gravity pulls on every link, so the motors must hold the arm up, "
                      "even when nothing moves.") as tr:
            self.play(FadeIn(arm), FadeIn(mount), FadeIn(full[:3]), FadeIn(braces[0]), FadeIn(tags[0]), run_time=1.2)
            self.wait(max(0.1, tr.get_remaining_duration() - 5.5))
            self.play(LaggedStart(*[GrowArrow(a) for a in pulls], lag_ratio=0.4), run_time=1.2)
            self.play(FadeIn(full[5:]), FadeIn(braces[2]), FadeIn(tags[2]), run_time=1.2)
            self.play(Indicate(full[6], color=EMPH), run_time=1.2)

        last = len(FALL) - 1
        with self.say("And once the joints are turning, the links fling each other around, with forces that depend "
                      "on the velocities. Let go, and as it falls, all three terms act together.") as tr:
            self.play(FadeOut(pulls), FadeIn(full[3:5]), FadeIn(braces[1]), FadeIn(tags[1]), run_time=1.2)
            self.play(Indicate(full[4], color=EMPH), run_time=1.2)
            self.play(rebuild(arm, lambda al: arm_pic(FALL[int(round(al * last)), :2], base, scale), rate_func=linear),
                      run_time=max(4.0, tr.get_remaining_duration() + 0.8))
        assert tags[1].get_right()[0] + 0.2 < tags[2].get_left()[0] and tags[0].get_right()[0] + 0.2 < tags[1].get_left()[0]
        name = T("the manipulator equation", size=38, color=EMPH).move_to([2.75, -0.6, 0])
        with self.say("This is the manipulator equation. Every robot arm obeys it; only the size of the matrix "
                      "changes.") as tr:
            self.play(Write(name), run_time=1.5)
            self.play(Indicate(full, color=INK, scale_factor=1.06), run_time=1.5)
            self.wait(max(0.1, tr.get_remaining_duration()))
        end_act(self)

    # ------------------------------------------------------------------------------------- act 2: felt inertia
    def inertia(self):
        base, scale, q1 = np.array([-5.8, -1.7, 0]), 2.0, 0.45     # the shoulder's torque arc keeps to x >= -6.52

        def picture(q2):
            """The arm, and a dashed line from the shoulder to the centre of mass of the far link."""
            arm = arm_pic([q1, q2], base, scale)
            com = (arm.joints[1] + arm.joints[2]) / 2
            reach = DashedLine(base, com, color=EMPH, stroke_width=3, dash_length=0.1)
            return VGroup(arm, reach, Dot(com, radius=0.08, color=EMPH))

        pic = picture(0.0)
        elbow = VGroup(T("elbow", size=30, color=MUTED), Integer(0, unit=r"^\circ", font_size=46, color=Q_C))
        elbow.arrange(RIGHT, buff=0.3).move_to([-4.0, -2.9, 0])
        M = num_matrix(M_OPEN, places=2, size=50, cell=(1.9, 1.0)).move_to([3.9, 1.3, 0])
        lhs = MathTex("M(q)", "=", font_size=52).next_to(M, LEFT, buff=0.3)
        box11 = M.block([0], [0], color=EMPH, stroke_width=3)
        tag11 = label("what the shoulder motor has to turn", size=26, color=EMPH)
        tag11.next_to(M, UP, buff=0.35).align_to(lhs, LEFT)

        def fold(a, b, **kw):
            return [rebuild(pic, lambda al: picture(a + (b - a) * al), **kw),
                    UpdateFromAlphaFunc(M, lambda m, al: m.set_values(arm2_mass_matrix([q1, a + (b - a) * al], ARM)), **kw),
                    UpdateFromAlphaFunc(elbow[1], lambda m, al: m.set_value(np.rad2deg(a + (b - a) * al))
                                        .next_to(elbow[0], RIGHT, buff=0.3), **kw)]

        with self.say("Here is that matrix for the two-link arm. Its top left entry is the inertia the shoulder "
                      "motor has to turn. Stretched out, the far link is a long way from the shoulder, and the "
                      "number is large.") as tr:
            self.play(FadeIn(pic[0]), FadeIn(elbow), FadeIn(M), Write(lhs), run_time=1.5)
            self.wait(max(0.1, tr.get_remaining_duration() - 8.5))
            self.play(Create(box11), FadeIn(tag11), run_time=1.2)
            self.wait(max(0.1, tr.get_remaining_duration() - 4.0))
            self.play(Create(pic[1]), FadeIn(pic[2]), run_time=1.2)
            self.play(Indicate(M.entries[0][0], color=EMPH, scale_factor=1.25), run_time=1.5)

        gain = VGroup(T("same torque, elbow held stiff:", size=30, color=MUTED),
                      T(f"{RATIO:.1f} × the acceleration", size=38, color=EMPH))
        gain.arrange(DOWN, buff=0.25).move_to([3.5, -1.4, 0])
        assert gain.get_right()[0] < 6.3
        with self.say("Now fold the elbow. The far link comes in close, and the number drops to less than a third. "
                      "So the same torque gives more than three times the acceleration.") as tr:
            self.play(*fold(0.0, FOLD), run_time=4.5)
            self.play(Indicate(M.entries[0][0], color=EMPH, scale_factor=1.25), run_time=1.2)
            self.wait(max(0.1, tr.get_remaining_duration() - 3.0))
            self.play(FadeIn(gain, shift=0.2 * UP), run_time=1.0)
        with self.say("That answers the opening question. The mass of an arm is not one number: it changes with "
                      "the pose.") as tr:
            self.play(FadeOut(gain), run_time=0.5)             # the number belongs to the folded pose only
            self.play(*fold(FOLD, 0.0), run_time=max(2.0, tr.duration / 2 - 0.5))
            self.play(*fold(0.0, np.pi / 2), run_time=max(1.5, tr.get_remaining_duration()))

        off = VGroup(M.block([0], [1], color=EMPH, stroke_width=3), M.block([1], [0], color=EMPH, stroke_width=3))
        tag_off = label("the joints are coupled", size=28, color=EMPH).next_to(M, DOWN, buff=0.35)
        with self.say("And the entries off the diagonal tie the joints together: speeding up the elbow takes "
                      "torque at the shoulder too.") as tr:
            self.play(FadeOut(box11), FadeOut(tag11), FadeOut(pic[1]), FadeOut(pic[2]), run_time=0.8)
            self.play(Create(off), FadeIn(tag_off), run_time=1.2)
            joints = arm_pic([q1, np.pi / 2], base, scale).joints
            arcs = [torque_arc(joints[1], radius=0.55, color=Q_C), torque_arc(joints[0], radius=0.6)]
            self.wait(max(0.1, tr.get_remaining_duration() - 4.0))
            self.play(Create(arcs[0]), run_time=1.2)
            self.play(Create(arcs[1]), run_time=1.2)
            self.wait(max(0.1, tr.get_remaining_duration()))
        self.wait(0.6)
        end_act(self)

    # ------------------------------------------------------------------------------------- act 3: integrators
    PIVOT, ROD = np.array([-4.3, 1.3, 0]), 1.9                  # the pendulum on the left
    PLANE, SX, SY = np.array([2.8, -0.4, 0]), 1.1, 0.42          # the phase plane on the right: units per rad, per rad/s

    def at(self, x):
        """Screen position of the state x = [angle, angular velocity] in the phase plane."""
        return self.PLANE + np.array([self.SX * x[0], self.SY * x[1], 0.0])

    def state_pic(self, traj, k, color):
        """The pendulum at step k of a trajectory, with the path of its state in the phase plane up to step k."""
        theta = traj[k, 0]
        bob = self.PIVOT + self.ROD * np.array([np.sin(theta), -np.cos(theta), 0])
        rod = Line(self.PIVOT, bob, color=LINK_C, stroke_width=6)
        trail = VMobject(color=color, stroke_width=4).set_points_as_corners([self.at(x) for x in traj[:max(k, 1) + 1]])
        return VGroup(rod, Dot(bob, radius=0.17, color=Q_C), trail, Dot(self.at(traj[k]), radius=0.09, color=color))

    def run_traj(self, pic, traj, color, energy=None, energies=None, **kw):
        last = len(traj) - 1
        anims = [rebuild(pic, lambda al: self.state_pic(traj, int(round(al * last)), color), rate_func=linear, **kw)]
        if energy is not None:
            anims.append(UpdateFromAlphaFunc(energy[1], lambda m, al: m.set_value(energies[int(round(al * last))])
                                             .next_to(energy[0], RIGHT, buff=0.3), rate_func=linear, **kw))
        return anims

    def phase_plane(self):
        c = self.PLANE
        axes = VGroup(Line(c + 3.1 * LEFT, c + 3.1 * RIGHT), Line(c + 2.65 * DOWN, c + 2.75 * UP)).set_stroke(MUTED, 2)
        names = VGroup(label("angle", size=26).move_to(c + np.array([3.3, -0.3, 0])),    # past the field's last column
                       label("angular velocity", size=26).move_to(c + np.array([1.25, 2.95, 0])))
        hinge = VGroup(Dot(self.PIVOT, radius=0.07, color=MUTED),
                       DashedLine(self.PIVOT, self.PIVOT + (self.ROD + 0.4) * DOWN, color=FAINT, stroke_width=2))
        pic = self.state_pic(TRUE, 0, REF_C)
        one_swing = TRUE[:PEND_STEPS // 2 + 1]                   # 4 seconds: almost two full swings
        with self.say("To see how a simulator works, take the simplest system: a pendulum. Its state is two "
                      "numbers, the angle and the angular velocity, so the state is a point in a plane.") as tr:
            self.play(FadeIn(hinge), FadeIn(pic[:2]), run_time=1.0)
            self.play(Create(axes), FadeIn(names), FadeIn(pic[2:]), run_time=1.5)
            self.play(*self.run_traj(pic, one_swing, REF_C), run_time=max(3.0, tr.get_remaining_duration()))

        def level(amplitude):
            """The curve of constant energy through the state [amplitude, 0]."""
            E = pendulum_energy(np.array([amplitude, 0.0]), PEND)
            th = amplitude * np.cos(np.linspace(0, np.pi, 60))   # from +amplitude to -amplitude, dense at the ends
            om = np.sqrt(np.maximum(0, 2 * (E - PEND.m * PEND.g * PEND.l * (1 - np.cos(th))) / (PEND.m * PEND.l**2)))
            pts = [self.at([a, b]) for a, b in zip(th, om)] + [self.at([a, -b]) for a, b in zip(th[::-1], om[::-1])]
            return VMobject(color=FAINT, stroke_width=2).set_points_as_corners(pts + pts[:1])

        levels = VGroup(*[level(a) for a in (0.5, 1.5, 2.0, 2.4)])
        tag = label("curves of constant energy", size=26).move_to(c + np.array([0.0, -2.9, 0]))   # bottom y = -3.46
        with self.say("With no friction, the energy never changes. So the point runs round one closed curve of "
                      "constant energy, again and again.") as tr:
            self.play(FadeIn(levels), FadeIn(tag), run_time=1.5)
            self.play(*self.run_traj(pic, one_swing, REF_C), run_time=max(3.0, tr.get_remaining_duration()))
        self.levels, self.axes_group = levels, VGroup(axes, names, hinge, tag)
        true_loop = pic[2].copy().set_stroke(REF_C, 2)
        self.add(true_loop)
        self.true_pic = pic

    def integrators(self):
        c = self.PLANE
        field = VGroup()
        for th in np.linspace(-2.4, 2.4, 9):
            for om in np.linspace(-5.4, 5.4, 7):
                d = pendulum_dynamics(np.array([th, om]), 0.0, PEND) * [self.SX, self.SY]
                if np.linalg.norm(d) > 1e-6:
                    p = self.at([th, om])
                    field.add(Arrow(p, p + 0.42 * np.append(d / np.linalg.norm(d), 0), buff=0, color=Q_C, stroke_width=3,
                                    tip_length=0.12, max_tip_length_to_length_ratio=0.5).set_opacity(0.7))
        angle_name = self.axes_group[1][0]
        box = (angle_name.get_corner(DL) - 0.1, angle_name.get_corner(UR) + 0.1)
        assert angle_name.get_right()[0] < 6.6
        for m in [*field, *self.levels]:                         # the axis name is clear of every arrow and curve
            pts = m.get_all_points()[:, :2]
            assert not np.any(np.all((pts > box[0][:2]) & (pts < box[1][:2]), axis=1))
            if isinstance(m, Arrow):
                lo, hi = m.get_corner(DL), m.get_corner(UR)
                assert np.any(hi[:2] < box[0][:2]) or np.any(lo[:2] > box[1][:2])

        # "in small steps": the state point goes on along the same simulated path, jumping HOP steps of it at a time
        start, HOP, n_hops = PEND_STEPS // 2, 6, 17              # it stands at step `start`, where the last run ended
        hops = TRUE[start - HOP::HOP][:n_hops + 2]               # one hop behind it (the trail), then n_hops ahead
        assert len(hops) == n_hops + 2

        def stepped(al):
            """Hold each state for an equal share of the time, then jump to the next: the simulator's steps."""
            return self.state_pic(hops, 1 + min(n_hops, int(al * (n_hops + 1))), REF_C)

        with self.say("The equation of motion gives only an arrow at each point: where the state is heading. A "
                      "simulator has to follow those arrows in small steps.") as tr:
            self.play(LaggedStart(*[GrowArrow(a) for a in field], lag_ratio=0.02), run_time=4.4)
            self.play(rebuild(self.true_pic, stepped, rate_func=linear), run_time=max(2.0, tr.get_remaining_duration()))

        def readout(name, color):
            title = T(name, size=32, color=color).move_to([-4.3, -1.9, 0])
            row = VGroup(T("energy", size=30, color=MUTED), DecimalNumber(E_TRUE[0], num_decimal_places=1, font_size=46),
                         T("J", size=30, color=MUTED))
            row.arrange(RIGHT, buff=0.3).move_to([-4.5, -2.75, 0])
            row[2].add_updater(lambda m: m.next_to(row[1], RIGHT, buff=0.2).align_to(row[0], DOWN))
            return title, row

        title, row = readout("Euler's method", EMPH)
        pic = self.state_pic(EULER, 0, EMPH)
        with self.say("The obvious way is Euler's method: take each step straight along the current direction. "
                      "But the curve bends away under a straight step. Every step lands a little outside, and the "
                      "pendulum spirals outwards, gaining energy from nowhere.") as tr:
            self.play(field.animate.set_opacity(0.25), FadeOut(self.true_pic), FadeIn(pic), FadeIn(title), FadeIn(row),
                      run_time=1.2)
            self.play(*self.run_traj(pic, EULER, EMPH, energy=row, energies=E_EULER),
                      run_time=max(6.0, tr.get_remaining_duration() - 1.2))
            self.play(Indicate(row[1], color=EMPH, scale_factor=1.3), run_time=1.2)
        euler_path = pic[2].copy().set_stroke(opacity=0.45)
        self.add(euler_path)
        title2, row2 = readout("semi-implicit Euler", EST_C)
        pic2 = self.state_pic(SEMI, 0, EST_C)
        with self.say("Now change one detail: update the velocity first, then move the position with the new "
                      "velocity. It costs exactly the same, and the point stays on a closed loop. This is the "
                      "semi-implicit Euler step, the default in MuJoCo.") as tr:
            self.play(FadeOut(pic), FadeOut(title), FadeOut(row), run_time=0.8)
            self.play(FadeIn(pic2), FadeIn(title2), FadeIn(row2), run_time=1.0)
            self.play(*self.run_traj(pic2, SEMI, EST_C, energy=row2, energies=E_SEMI),
                      run_time=max(6.0, tr.get_remaining_duration() - 1.2))
            self.play(Indicate(row2[1], color=EST_C, scale_factor=1.3), run_time=1.2)
        self.wait(0.8)
        end_act(self)

    # ------------------------------------------------------------------------------------- act 4: one step
    def pipeline(self):
        stages = ["kinematics", "mass matrix, gravity, velocity terms", "contact forces", "solve for the accelerations",
                  "integrate one step"]
        boxes = VGroup()
        for k, name in enumerate(stages):
            rect = RoundedRectangle(corner_radius=0.15, width=6.9, height=0.85).set_fill(FAINT, 0.25).set_stroke(MUTED, 2)
            number = T(str(k + 1), size=28, color=MUTED).move_to(rect.get_left() + 0.45 * RIGHT)
            text = T(name, size=28)
            assert text.width * 26 / 28 <= 5.75                         # fitting it never takes it below size 26
            text = fit(text, 5.75).move_to(rect.get_left() + 0.9 * RIGHT, aligned_edge=LEFT)
            assert text.get_right()[0] < rect.get_right()[0] - 0.2
            boxes.add(VGroup(rect, number, text).shift([-2.6, 2.3 - 1.2 * k, 0]))
        arrows = VGroup(*[Arrow(a.get_bottom(), b.get_top(), buff=0.05, color=MUTED, stroke_width=3, tip_length=0.16,
                                max_tip_length_to_length_ratio=0.6) for a, b in zip(boxes[:-1], boxes[1:])])
        back = VMobject(color=MUTED, stroke_width=3).set_points_as_corners(
            [boxes[-1].get_left(), boxes[-1].get_left() + 0.45 * LEFT, boxes[0].get_left() + 0.45 * LEFT])
        back_tip = Arrow(boxes[0].get_left() + 0.45 * LEFT, boxes[0].get_left(), buff=0, color=MUTED, stroke_width=3,
                         tip_length=0.16, max_tip_length_to_length_ratio=0.6)

        base, scale = np.array([4.0, 1.9, 0]), 1.15
        arm = arm_pic(FALL[0, :2], base, scale)
        mount = Dot(base, radius=0.05, color=MUTED)
        counter = VGroup(T("step", size=30, color=MUTED), Integer(0, font_size=46)).arrange(RIGHT, buff=0.3)
        counter.move_to([3.7, -2.9, 0])
        glow = RoundedRectangle(corner_radius=0.15, width=6.9, height=0.85).set_fill(EMPH, 0.3).set_stroke(EMPH, 4)

        def visit(k, run_time=0.6):
            if k == 0:
                glow.move_to(boxes[0][0])
                return FadeIn(glow, run_time=run_time)
            return glow.animate(run_time=run_time).move_to(boxes[k][0])

        with self.say("So what does a physics engine do in one step? First, kinematics: from the joint angles, "
                      "where is every body? Second, it builds the mass matrix, and the gravity and velocity terms. "
                      "Third, if bodies touch, it finds the contact forces that keep them apart.") as tr:
            self.play(FadeIn(arm), FadeIn(mount), FadeIn(counter), LaggedStart(*[FadeIn(b) for b in boxes], lag_ratio=0.15),
                      FadeIn(arrows), run_time=2.2)
            self.wait(max(0.1, tr.get_remaining_duration() - 13.0))
            self.play(visit(0))
            self.play(Indicate(arm.links, color=EMPH, scale_factor=1.05), run_time=1.2)
            self.wait(max(0.1, tr.get_remaining_duration() - 9.0))
            self.play(visit(1))
            self.wait(max(0.1, tr.get_remaining_duration() - 4.6))
            self.play(visit(2))
            self.wait(max(0.1, tr.get_remaining_duration()))

        last = 600                                               # 1.2 simulated seconds of the fall
        with self.say("Fourth, it solves the manipulator equation for the accelerations. And fifth, it integrates "
                      "one small step, and has the next state.") as tr:
            self.play(visit(3))
            self.wait(max(0.1, tr.get_remaining_duration() - 4.6))
            self.play(visit(4))
            self.play(counter[1].animate.set_value(1), run_time=0.6)
            counter[1].next_to(counter[0], RIGHT, buff=0.3)
            self.wait(max(0.1, tr.get_remaining_duration()))

        rate = label(f"{STEPS_PER_SECOND} steps per simulated second", size=26, color=EMPH).next_to(counter, UP, buff=0.3)
        assert rate.get_right()[0] < 6.6 and rate.get_left()[0] > boxes.get_right()[0] + 0.2

        column = VGroup(*[glow.copy().move_to(b[0]) for b in boxes])     # all five stages lit: every step runs them all

        def pulse(m, al):
            m.set_fill(EMPH, 0.2 + 0.15 * np.cos(2 * np.pi * 10 * al) ** 2)

        with self.say("Then it starts again. MuJoCo, the engine used in this course, repeats this loop five "
                      "hundred times per simulated second.") as tr:
            self.play(Create(back), GrowArrow(back_tip), FadeIn(rate), FadeOut(glow), FadeIn(column), run_time=1.0)
            self.play(rebuild(arm, lambda al: arm_pic(FALL[int(round(al * last)), :2], base, scale), rate_func=linear),
                      UpdateFromAlphaFunc(column, pulse, rate_func=linear),
                      UpdateFromAlphaFunc(counter[1], lambda m, al: m.set_value(1 + int(round(al * (last - 1))))
                                          .next_to(counter[0], RIGHT, buff=0.3), rate_func=linear),
                      run_time=max(4.0, tr.get_remaining_duration()))
        self.wait(1.0)
        end_act(self)

    def cartpole(self):
        origin, s = np.array([0.0, -1.2, 0]), 4.2                # screen position of the rail's zero, units per metre

        def picture(x):
            p, theta = x[0], x[1]
            pivot = origin + np.array([s * p, 0.0, 0.0])
            tip = pivot + s * CART.l * np.array([-np.sin(theta), np.cos(theta), 0.0])
            cart = Rectangle(width=1.5, height=0.7).set_fill(FAINT, 1).set_stroke(LINK_C, 3).move_to(pivot)
            pole = Line(pivot, tip, color=LINK_C, stroke_width=7)
            return VGroup(cart, pole, Dot(pivot, radius=0.07, color=Q_C), Dot(tip, radius=0.17, color=Q_C))

        rail = Line(origin + 5.5 * LEFT, origin + 5.5 * RIGHT, color=MUTED, stroke_width=3).shift(0.35 * DOWN)
        pic = picture(POLE[0])
        name = T("the cart-pole", size=40, color=EMPH).move_to([0, 2.6, 0])
        later = label("back in Parts 8, 9, 14 and 20", size=28).next_to(name, DOWN, buff=0.25)
        last = len(POLE) - 1
        with self.say("The same loop drives every system in this course. One of them you will meet again and "
                      "again: a pole on a cart, which falls over unless a controller catches it.") as tr:
            self.play(Create(rail), FadeIn(pic), run_time=1.2)
            self.wait(max(0.1, tr.get_remaining_duration() - 6.6))
            self.play(Write(name), FadeIn(later), run_time=1.5)
            self.play(rebuild(pic, lambda al: picture(POLE[int(round(al * last))]), rate_func=linear),
                      run_time=max(3.0, tr.get_remaining_duration() + 0.4))
        self.wait(0.6)
