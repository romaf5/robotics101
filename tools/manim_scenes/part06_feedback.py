"""Part 6 - feedback control.

Hook: a torque profile played back blind, on the arm in the model and on an arm ten percent heavier.  Act 1: one
joint, the error, and the spring the motor imitates; then the damper.  Act 2: natural frequency and damping ratio,
three step responses.  Act 3: the spring sags under gravity; the integral term and gravity compensation.  Act 4:
a fast reference, PD with gravity compensation against computed torque.  Act 5: the block diagram.

Every curve, pose and number on screen is simulated with r101.dynamics and r101.control when the scene renders.
The facts that the narration states in words are asserted below, so the script cannot drift from the physics.
"""
from style import *
from r101.control import PID, pd_torque, computed_torque
from r101.dynamics import (rk4_step, PendulumParams, pendulum_dynamics, Arm2Params, arm2_mass_matrix, arm2_coriolis,
                           arm2_gravity, arm2_forward_dynamics, arm2_inverse_dynamics)

DEG = 180 / np.pi


# ---------------------------------------------------------------------------------------------- one joint
def joint_run(pid, p, target, duration, x0=(0.0, 0.0), feedforward=None, dt=1e-3):
    """One joint (the pendulum with parameters p) under a PID towards `target`: times, angles, integral term, end state."""
    x, q, integral = np.array(x0, float), [], []
    for _ in range(round(duration / dt)):
        u = pid.step(target - x[0], dt) + (feedforward(x[0]) if feedforward else 0.0)
        q.append(x[0])
        integral.append(pid.ki * pid.integral)
        x = rk4_step(lambda x, u: pendulum_dynamics(x, u, p), x, u, dt)
    return np.arange(len(q)) * dt, np.array(q), np.array(integral), x


def overshoot(q, target):
    return max(0.0, (q.max() - target) / target)


def settling(t, q, target):
    outside = np.abs(q - target) > 0.02 * target
    return t[outside][-1] if outside.any() else 0.0


DOOR = PendulumParams(m=1.0, l=0.5, g=0.0)             # no gravity: a link swinging in a horizontal plane
INERTIA = DOOR.m * DOOR.l**2
STEP = np.deg2rad(60)
KP = 25.0
KD = {"under": 1.0, "critical": 5.0, "over": 10.0}
ZETA = {k: kd / (2 * np.sqrt(KP * INERTIA)) for k, kd in KD.items()}
assert np.isclose(ZETA["critical"], 1.0) and ZETA["under"] < 1 < ZETA["over"]

T_J, Q_SPRING, _, _ = joint_run(PID(kp=KP), DOOR, STEP, 2.0)
RESP = {k: joint_run(PID(kp=KP, kd=kd), DOOR, STEP, 2.0)[1] for k, kd in KD.items()}
KP_FAST = 4 * KP                                       # a spring four times stiffer, damped critically again
Q_FAST = joint_run(PID(kp=KP_FAST, kd=2 * np.sqrt(KP_FAST * INERTIA)), DOOR, STEP, 2.0)[1]
assert Q_SPRING[1500:].max() > 1.9 * STEP              # "a spring alone never comes to rest"
assert overshoot(RESP["under"], STEP) > 0.3            # "too little damping: overshoots and rings"
assert overshoot(RESP["critical"], STEP) < 1e-3 and overshoot(RESP["over"], STEP) < 1e-3
assert settling(T_J, RESP["critical"], STEP) < min(settling(T_J, RESP["over"], STEP), settling(T_J, RESP["under"], STEP))
assert settling(T_J, Q_FAST, STEP) < 0.6 * settling(T_J, RESP["critical"], STEP)   # "a stiffer spring: faster"

# ---- the same joint under gravity, asked to hold the link level
LINK = PendulumParams(m=1.0, l=0.5)
LEVEL = np.pi / 2
WEIGHT = LINK.m * LINK.g * LINK.l                      # the gravity torque on a level link
T_SAG, Q_SAG, _, X_REST = joint_run(PID(kp=KP, kd=KD["critical"]), LINK, LEVEL, 1.5)
SAG = LEVEL - Q_SAG[-1]
assert SAG > np.deg2rad(5) and np.isclose(KP * SAG, WEIGHT * np.sin(Q_SAG[-1]), rtol=1e-3)   # stretch carries the weight
T_INT, Q_INT, I_INT, _ = joint_run(PID(kp=KP, ki=40.0, kd=KD["critical"]), LINK, LEVEL, 3.0, x0=X_REST)
assert abs(LEVEL - Q_INT[-1]) < np.deg2rad(0.1) and np.isclose(I_INT[-1], WEIGHT, rtol=0.01)   # the integral carries it
T_GC, Q_GC, _, _ = joint_run(PID(kp=KP, kd=KD["critical"]), LINK, LEVEL, T_SAG[-1] + T_INT[-1] + 2e-3,
                             feedforward=lambda q: WEIGHT * np.sin(q))   # as long as the sag and integral runs together
assert np.isclose(T_GC[-1], T_SAG[-1] + 0.001 + T_INT[-1])             # so its curve runs to the end of the time axis
assert abs(LEVEL - Q_GC[-1]) < np.deg2rad(0.1)         # "the spring is left with nothing to carry"
assert np.abs(LEVEL - Q_GC[len(T_SAG):]).max() < np.deg2rad(0.5)      # level from the end of the rise on

# ---------------------------------------------------------------------------------------------- the two-link arm
ARM = Arm2Params()
HEAVY = Arm2Params(m1=1.1, m2=1.1, I1=1.1 / 12, I2=1.1 / 12)        # "ten percent heavier than the model says"
LIGHT = Arm2Params(m1=0.8, m2=0.8, I1=0.8 / 12, I2=0.8 / 12)        # a model that is 20% off
LENGTHS = [ARM.l1, ARM.l2]
Q_START, Q_GOAL, T_MOVE = np.array([-np.pi / 2, 0.0]), np.array([0.3, 1.2]), 1.5


def min_jerk(q0, q1, T, t):
    s = np.clip(t / T, 0.0, 1.0)
    return (q0 + (q1 - q0) * (10 * s**3 - 15 * s**4 + 6 * s**5), (q1 - q0) * (30 * s**2 - 60 * s**3 + 30 * s**4) / T,
            (q1 - q0) * (60 * s - 180 * s**2 + 120 * s**3) / T**2)


def arm_run(controller, q0, qd0, p_true, duration, dt=2e-3):
    x, t, q = np.concatenate([q0, qd0]), [], []
    f = lambda x, tau: np.concatenate([x[2:], arm2_forward_dynamics(x[:2], x[2:], tau, p_true)])
    for k in range(round(duration / dt)):
        t.append(k * dt)
        q.append(x[:2].copy())
        x = rk4_step(f, x, controller(k * dt, x[:2], x[2:]), dt)
    return np.array(t), np.array(q)


def open_loop(t, q, qd):                                             # the torques of the plan, never looking at the arm
    return arm2_inverse_dynamics(*min_jerk(Q_START, Q_GOAL, T_MOVE, t), ARM)


T_OPEN, Q_OPEN = arm_run(open_loop, Q_START, np.zeros(2), ARM, 3.0)
_, Q_OPEN_HEAVY = arm_run(open_loop, Q_START, np.zeros(2), HEAVY, 3.0)
K_END = round(T_MOVE / 2e-3)
assert np.abs(Q_OPEN[K_END] - Q_GOAL).max() < np.deg2rad(0.5)        # "on the arm in the model, that works"
assert np.abs(Q_OPEN_HEAVY[K_END] - Q_GOAL).max() > np.deg2rad(15)   # "it falls short"
assert np.abs(Q_OPEN_HEAVY[-1] - Q_GOAL).max() > np.deg2rad(60)      # "and then it falls"

Q_MID, SWING, RATE = np.array([0.3, 0.8]), np.array([0.5, 0.7]), 2 * np.pi / np.array([1.6, 1.0])


def reference(t):
    return Q_MID + SWING * np.sin(RATE * t), SWING * RATE * np.cos(RATE * t), -SWING * RATE**2 * np.sin(RATE * t)


def pd_gravity(t, q, qd):
    q_des, qd_des, _ = reference(t)
    return pd_torque(q, qd, q_des, qd_des, 100.0, 20.0) + arm2_gravity(q, ARM)


def computed(model):
    def controller(t, q, qd):
        return computed_torque(q, qd, *reference(t), 100.0, 20.0, arm2_mass_matrix(q, model),
                               arm2_coriolis(q, qd, model) + arm2_gravity(q, model))
    return controller


T_TRACK, Q_PD = arm_run(pd_gravity, reference(0.0)[0], reference(0.0)[1], ARM, 2.5)
_, Q_CT = arm_run(computed(ARM), reference(0.0)[0], reference(0.0)[1], ARM, 2.5)
_, Q_CT_OFF = arm_run(computed(LIGHT), reference(0.0)[0], reference(0.0)[1], ARM, 2.5)
Q_REF = np.array([reference(t)[0] for t in T_TRACK])
WORST = {k: np.maximum.accumulate(np.abs(Q_REF - q).max(axis=1)) * DEG for k, q in
         [("pd", Q_PD), ("ct", Q_CT), ("off", Q_CT_OFF)]}             # largest error so far, in degrees
assert WORST["pd"][-1] > 8 and WORST["ct"][-1] < 0.5                  # "trails behind" / "stays on its target"
assert 10 * WORST["ct"][-1] < WORST["off"][-1] < WORST["pd"][-1]      # "exactly as good as its model"
MODEL_OFF = 1 - LIGHT.m1 / ARM.m1


# ---------------------------------------------------------------------------------------------- drawings
def unit(angle):
    return np.array([np.cos(angle), np.sin(angle), 0.0])


def link_pic(angle, pivot, length):
    """One link turning about `pivot`, at screen angle `angle` (radians, counter-clockwise from +x)."""
    tip = pivot + length * unit(angle)
    rod = Line(pivot, tip, color=LINK_C, stroke_width=10).set_cap_style(CapStyleType.ROUND)
    mass = Dot(tip, radius=0.17, color=LINK_C)
    ring = Circle(radius=0.14).set_fill(BG_C, 1).set_stroke(Q_C, 4).move_to(pivot)
    return VGroup(rod, mass, ring)


def spring_pic(a, b, pivot, radius, pitch=0.11, amp=0.14):
    """A spring along the arc of `radius` about `pivot`, from screen angle a to screen angle b.

    The number of teeth follows the arc length (one per `pitch` units, between 3 and 9), so a short spring is
    still a zigzag."""
    n = 2 * int(np.clip(round(radius * abs(b - a) / pitch), 3, 9))
    amp = amp * min(1.0, abs(b - a) / 0.12)                # a relaxed spring is drawn flat
    radii = radius + amp * np.array([0.0] + [(-1.0) ** k for k in range(1, n)] + [0.0])
    path = VMobject(color=F_C, stroke_width=4)
    return path.set_points_as_corners([pivot + r * unit(t) for t, r in zip(np.linspace(a, b, n + 1), radii)])


def arm_pic(q, base, s=1.05, reference_pose=False):
    """The planar two-link arm at joint angles q, hinged on a small wall mount at `base`."""
    xy = fk_planar(q, LENGTHS)
    pts = base + s * np.hstack([xy, np.zeros((len(xy), 1))])
    if reference_pose:
        links = VGroup(*[Line(a, b, color=REF_C, stroke_width=5) for a, b in zip(pts[:-1], pts[1:])])
        return VGroup(links, Dot(pts[-1], radius=0.07, color=REF_C)).set_opacity(0.45)
    mount = Square(side_length=0.42).set_fill(FAINT, 1).set_stroke(MUTED, 2).move_to(pts[0])
    links = VGroup(*[Line(a, b, color=LINK_C, stroke_width=9).set_cap_style(CapStyleType.ROUND)
                     for a, b in zip(pts[:-1], pts[1:])])
    rings = VGroup(*[Circle(radius=0.12).set_fill(BG_C, 1).set_stroke(Q_C, 4).move_to(p) for p in pts[:-1]])
    return VGroup(mount, links, rings, Dot(pts[-1], radius=0.1, color=X_C))


def plot_axes(centre, width, height, t_max, y_min, y_max):
    """Bare axes for angle (degrees) against time (seconds), with their two captions."""
    ax = Axes(x_range=[0, t_max, t_max], y_range=[y_min, y_max, y_max - y_min], x_length=width, y_length=height,
              tips=False, axis_config={"color": MUTED, "stroke_width": 2, "include_ticks": False}).move_to(centre)
    time_tag = label("time", size=26).next_to(ax.c2p(t_max, 0), DOWN, buff=0.15).shift(0.4 * LEFT)
    angle_tag = label("angle", size=26).next_to(ax.c2p(0, y_max), LEFT, buff=0.15).shift(0.2 * DOWN)
    g = VGroup(ax, time_tag, angle_tag)
    g.ax = ax
    return g


def curve(ax, t, y_deg, upto=None, color=Q_C, width=4):
    """The curve (t, y_deg) on `ax`, up to sample index `upto`."""
    upto = len(t) - 1 if upto is None else max(1, upto)
    keep = np.unique(np.r_[np.arange(0, upto, max(1, len(t) // 250)), upto])
    return VMobject(color=color, stroke_width=width).set_points_as_corners([ax.c2p(t[k], y_deg[k]) for k in keep])


def level_line(ax, y, t_max):
    return DashedLine(ax.c2p(0, y), ax.c2p(t_max, y), color=REF_C, stroke_width=2, dash_length=0.1)


def at(alpha, n):
    """Sample index for animation progress alpha in a series of n samples."""
    return int(round(alpha * (n - 1)))


def box(title, sub=None, width=2.8, height=1.3):
    """A block of the block diagram: a rounded box with a title and an optional second line."""
    frame = RoundedRectangle(corner_radius=0.15, width=width, height=height).set_stroke(INK, 3).set_fill(FAINT, 0.25)
    text = VGroup(T(title, size=30)) if sub is None else VGroup(T(title, size=30), label(sub, size=26)).arrange(DOWN, buff=0.12)
    return VGroup(frame, text.move_to(frame))


def wire(*points, color=INK, tip=True):
    """A connection of the block diagram through `points`, ending in an arrow tip."""
    points = [np.array(p, float) for p in points]
    path = VMobject(color=color, stroke_width=4).set_points_as_corners(points)
    g = VGroup(path)
    if tip:
        d = normalize(points[-1] - points[-2])
        g.add(Triangle(color=color, fill_opacity=1, stroke_width=0).scale(0.11).rotate(angle_of_vector(d) - PI / 2)
              .move_to(points[-1] - 0.09 * d))
    g.path = path
    return g


class Part06(R101Scene):
    def construct(self):
        title_card(self, 6)
        self.hook()
        self.spring()
        self.shape()
        self.sag()
        self.computed()
        self.diagram()
        end_act(self)                                  # clear first: no word of the takeaway plays over the old stage
        with self.say("Feedback is a spring and a damper on the error, and a model cancels what the spring "
                      "cannot.") as tr:
            takeaway(self, "Feedback is a spring and a damper. A model cancels the rest.", keep=[self.header],
                     hold=max(2.0, tr.duration - 1.2))
        with self.say("Feedback control is the control box of the robot loop. In the next part, we attach the "
                      "spring to the hand instead of the joints."):
            loop_outro(self, 6)

    # ------------------------------------------------------------------------------------- hook
    def hook(self):
        bases = [np.array([-4.3, 0.4, 0]), np.array([2.2, 0.4, 0])]
        heavier = 100 * (HEAVY.m1 / ARM.m1 - 1)
        titles = [T("the arm in the model", size=32), T(f"a real arm, {heavier:.0f}% heavier", size=32)]
        for title, base in zip(titles, bases):
            title.move_to([base[0] + 0.7, 2.75, 0])
        goals = [arm_pic(Q_GOAL, b, reference_pose=True) for b in bases]
        goal_tags = [label("the plan ends here", size=26).next_to(g, RIGHT, buff=0.2).shift(0.5 * UP) for g in goals]
        arms = [arm_pic(Q_START, b) for b in bases]
        n = len(T_OPEN)

        with self.say("A robot arm wants to lift itself to a new pose. From its equations of motion, it computes "
                      "exactly the torques this takes, and plays them back. On the arm in the model, that "
                      "works.") as tr:
            self.play(FadeIn(arms[0]), FadeIn(titles[0]), run_time=1.0)
            self.play(FadeIn(goals[0]), FadeIn(goal_tags[0]), run_time=1.0)
            self.wait(max(0.1, tr.get_remaining_duration() - 6.5))
            self.play(rebuild(arms[0], lambda al: arm_pic(Q_OPEN[at(al, n)], bases[0]), rate_func=linear), run_time=5.0)
        question = fit(T("How do you move precisely with a model that is a little wrong?", size=38, color=LIT_C), 12.5)
        question.move_to([0, -3.0, 0])
        with self.say("Now the same torques, on a real arm that is ten percent heavier than the model says. It falls "
                      "short, and then it falls. Nothing was watching. So how does a robot move precisely, with a "
                      "model that is always a little wrong?") as tr:
            self.play(FadeIn(arms[1]), FadeIn(titles[1]), FadeIn(goals[1]), FadeIn(goal_tags[1]), run_time=1.2)
            self.wait(2.6)
            self.play(rebuild(arms[1], lambda al: arm_pic(Q_OPEN_HEAVY[at(al, n)], bases[1]), rate_func=linear),
                      run_time=5.5)
            self.wait(max(0.1, tr.get_remaining_duration() - 4.2))
            self.play(Write(question), run_time=2.0)
        self.wait(0.6)
        end_act(self)

    # ------------------------------------------------------------------------------------- act 1: spring and damper
    def spring(self):
        pivot, length = np.array([-4.9, -1.9, 0]), 2.7
        r_spring = 0.72 * length
        link = link_pic(0.0, pivot, length)
        target_line = DashedLine(pivot, pivot + 1.2 * length * unit(STEP), color=REF_C, stroke_width=3, dash_length=0.12)
        target_tag = label("target", size=28, color=REF_C).next_to(target_line.get_end(), UR, buff=0.08)
        error_arc = Arc(radius=r_spring, start_angle=0, angle=STEP, arc_center=pivot, color=EMPH, stroke_width=5)
        error_tag = T("error", size=30, color=EMPH).move_to(pivot + (r_spring + 0.6) * unit(STEP / 2))
        law = MathTex(r"\tau", "=", "k_p", "e", "+", "k_d", r"\dot e", font_size=56).move_to([3.0, 2.75, 0])
        law[0].set_color(F_C)
        spring_tag = label("spring", size=28, color=F_C).next_to(law[2:4], DOWN, buff=0.2)
        damper_tag = label("damper", size=28, color=F_C).next_to(law[5:7], DOWN, buff=0.2)
        axes = plot_axes([3.0, -0.75, 0], 4.8, 3.6, 2.0, -15, 135)
        ax = axes.ax
        level = level_line(ax, STEP * DEG, 2.0)
        level_tag = label("target", size=26, color=REF_C).next_to(level, RIGHT, buff=0.1)
        n = len(T_J)

        with self.say("The answer starts with one joint, and one rule. Measure the angle. Compare it with the "
                      "target. Push in proportion to the error.") as tr:
            self.play(FadeIn(link), run_time=1.0)
            self.wait(max(0.1, tr.get_remaining_duration() - 6.3))
            self.play(Indicate(link, color=Q_C, scale_factor=1.05), run_time=1.3)
            self.play(Create(target_line), FadeIn(target_tag), run_time=1.3)
            self.wait(max(0.1, tr.get_remaining_duration() - 2.6))
            self.play(Create(error_arc), FadeIn(error_tag), run_time=1.0)
            self.play(Write(law[:4]), run_time=1.4)

        spring = spring_pic(0.0, STEP, pivot, r_spring)
        with self.say("That rule has a physical meaning. The motor is imitating a spring, stretched between the "
                      "joint and its target. The stiffness of the spring is the proportional gain.") as tr:
            self.wait(1.8)
            self.play(FadeOut(error_tag), ReplacementTransform(error_arc, spring), FadeIn(spring_tag), run_time=1.8)
            self.wait(max(0.1, tr.get_remaining_duration() - 2.6))
            self.play(Indicate(law[2], color=EMPH, scale_factor=1.4), run_time=1.6)

        def stage(q):
            return VGroup(link_pic(q, pivot, length), spring_pic(q, STEP, pivot, r_spring))

        moving = stage(0.0)
        trace = curve(ax, T_J, Q_SPRING * DEG, 1, color=Q_C)
        with self.say("But a spring alone never comes to rest. The joint swings through the target, and back, "
                      "and through again.") as tr:
            self.play(FadeIn(axes), FadeIn(level), FadeIn(level_tag), run_time=0.8)
            self.remove(link, spring)
            self.add(moving, trace)
            self.play(rebuild(moving, lambda al: stage(Q_SPRING[at(al, n)]), rate_func=linear),
                      rebuild(trace, lambda al: curve(ax, T_J, Q_SPRING * DEG, at(al, n)), rate_func=linear),
                      run_time=max(4.0, tr.get_remaining_duration()))

        q_now = Q_SPRING[-1]
        damper = Arc(radius=0.42, start_angle=-0.3, angle=STEP + 0.6, arc_center=pivot, color=F_C, stroke_width=9)
        arc_tag = label("damper", size=26, color=F_C).move_to(pivot + [1.0, -0.45, 0])
        name = T("a PD controller", size=38, color=EMPH).move_to([3.0, -3.15, 0])
        damped = curve(ax, T_J, RESP["critical"] * DEG, 1, color=EMPH)
        with self.say("So add a brake: a second torque, against the velocity. That is a damper, and its strength "
                      "is the derivative gain. A spring and a damper on the error: this is a PD controller.") as tr:
            self.play(rebuild(moving, lambda al: stage((1 - al) * q_now)), trace.animate.set_stroke(opacity=0.35),
                      run_time=1.2)
            self.play(Write(law[4:]), FadeIn(damper_tag), FadeIn(damper), FadeIn(arc_tag), run_time=1.6)
            self.wait(max(0.1, tr.get_remaining_duration() - 7.4))
            self.add(damped)
            self.play(rebuild(moving, lambda al: stage(RESP["critical"][at(al, n)]), rate_func=linear),
                      rebuild(damped, lambda al: curve(ax, T_J, RESP["critical"] * DEG, at(al, n), color=EMPH),
                              rate_func=linear), run_time=4.6)
            self.wait(max(0.1, tr.get_remaining_duration() - 1.6))
            self.play(Write(name), run_time=1.2)
        self.wait(0.8)
        end_act(self)

    # ------------------------------------------------------------------------------------- act 2: speed and shape
    def shape(self):
        axes = plot_axes([2.6, 0.55, 0], 5.6, 3.9, 2.0, -15, 135)
        ax = axes.ax
        level = level_line(ax, STEP * DEG, 2.0)
        level_tag = label("target", size=26, color=REF_C).next_to(level, RIGHT, buff=0.1)
        rows = VGroup(
            VGroup(T("natural frequency", size=32), MathTex(r"\omega_n = \sqrt{k_p / I}", font_size=44),
                   T("how fast", size=30, color=EMPH)).arrange(DOWN, buff=0.22),
            VGroup(T("damping ratio", size=32), MathTex(r"\zeta = \frac{k_d}{2\sqrt{k_p\, I}}", font_size=44),
                   T("what shape", size=30, color=EMPH)).arrange(DOWN, buff=0.22),
        ).arrange(DOWN, buff=0.75).move_to([-4.3, -0.2, 0])
        slow = curve(ax, T_J, RESP["critical"] * DEG, color=Q_C)
        fast = curve(ax, T_J, Q_FAST * DEG, color=EMPH)
        fast_tag = label(f"spring × {KP_FAST / KP:.0f}", size=28, color=EMPH).move_to(ax.c2p(0.42, 98))
        with self.say("Two numbers describe everything this joint will do. The natural frequency, set by the "
                      "spring against the inertia, says how fast. The damping ratio, set by the damper against the "
                      "spring and the inertia, says what shape.") as tr:
            self.play(FadeIn(axes), FadeIn(level), FadeIn(level_tag), run_time=1.0)
            self.play(FadeIn(rows[0][0]), run_time=0.8)               # "two numbers": their names, in turn
            self.play(FadeIn(rows[1][0]), run_time=0.8)
            self.wait(max(0.1, tr.get_remaining_duration() - 10.5))
            self.play(FadeIn(rows[0][1]), Create(slow), run_time=3.3)
            self.play(Create(fast), FadeIn(fast_tag), FadeIn(rows[0][2]), run_time=1.8)
            self.wait(max(0.1, tr.get_remaining_duration() - 3.6))
            self.play(FadeIn(rows[1][1:]), run_time=1.2)

        styles = [("under", Q_C, "rings"), ("over", MUTED, "creeps"), ("critical", EMPH, "critical damping")]
        curves = [curve(ax, T_J, RESP[k] * DEG, color=c, width=6 if k == "critical" else 4) for k, c, _ in styles]
        legend = VGroup(*[VGroup(Line(ORIGIN, 0.6 * RIGHT, color=c, stroke_width=6),
                                 T(f"ζ = {ZETA[k]:.1f}", size=28, color=c), T(word, size=28, color=c)).arrange(RIGHT, buff=0.25)
                          for k, c, word in styles]).arrange(DOWN, buff=0.22, aligned_edge=LEFT)
        legend.move_to([2.6, -2.6, 0])
        with self.say("With too little damping, the joint overshoots and rings. With too much, it creeps. In "
                      "between is critical damping: the fastest way there without overshoot.") as tr:
            self.play(FadeOut(fast), FadeOut(fast_tag), FadeOut(slow), run_time=0.6)
            self.play(Create(curves[0]), FadeIn(legend[0]), run_time=2.4)
            self.wait(max(0.1, tr.get_remaining_duration() - 7.2))
            self.play(Create(curves[1]), FadeIn(legend[1]), run_time=2.0)
            self.wait(max(0.1, tr.get_remaining_duration() - 4.6))
            self.play(Create(curves[2]), FadeIn(legend[2]), run_time=2.2)
            self.play(Indicate(legend[2], color=EMPH, scale_factor=1.08), run_time=1.2)
        self.wait(0.8)
        end_act(self)

    # ------------------------------------------------------------------------------------- act 3: gravity
    def sag(self):
        pivot, length = np.array([-4.3, 1.0, 0]), 2.5
        r_spring = 0.85 * length
        screen = lambda q: q - np.pi / 2                       # q = 0 hangs straight down; the target is level

        def stage(q, push=0.0):
            """The link at joint angle q with the spring to its target, gravity on its mass, and a helping torque
            `push` (as a fraction of the gravity torque on a level link) drawn along the mass's path."""
            tip = pivot + length * unit(screen(q))
            gravity = Arrow(tip, tip + 0.95 * DOWN, buff=0, color=F_C, stroke_width=6, tip_length=0.22)
            helper = Arrow(tip, tip + max(push, 0.05) * 0.95 * unit(screen(q) + np.pi / 2), buff=0, color=EMPH,
                           stroke_width=6, tip_length=0.22, max_tip_length_to_length_ratio=0.5)
            helper.set_opacity(1.0 if push > 0.08 else 0.0)
            return VGroup(spring_pic(screen(q), 0.0, pivot, r_spring), link_pic(screen(q), pivot, length), gravity, helper)

        target_line = DashedLine(pivot, pivot + 1.28 * length * RIGHT, color=REF_C, stroke_width=3, dash_length=0.12)
        target_tag = label("target", size=28, color=REF_C).next_to(target_line.get_end(), RIGHT, buff=0.12)
        t_all = T_SAG[-1] + 0.001 + T_INT[-1]
        axes = plot_axes([3.8, -0.9, 0], 4.8, 3.4, t_all, -10, 115)
        ax = axes.ax
        level = level_line(ax, LEVEL * DEG, t_all)
        moving = stage(0.0)
        gravity_tag = label("gravity", size=28, color=F_C).move_to(pivot + length * DOWN + [0.95, -0.55, 0])
        n = len(T_SAG)
        trace = curve(ax, T_SAG, Q_SAG * DEG, 1)
        rest_tip = pivot + length * unit(screen(Q_SAG[-1]))
        sag_tag = T(f"sag: {SAG * DEG:.0f}°", size=32, color=EMPH).move_to(pivot + [1.1, -0.85, 0])
        balance = MathTex(r"k_p\, e", "=", r"\text{gravity torque}", font_size=46).move_to([3.6, 2.55, 0])
        with self.say("Now let gravity act on the link, and ask the controller to hold it level. It stops short. "
                      "At rest, the only torque a spring can give comes from being stretched. So the link sags, "
                      "by exactly the stretch that carries its weight.") as tr:
            self.play(FadeIn(moving), FadeIn(gravity_tag), run_time=1.0)
            self.play(Create(target_line), FadeIn(target_tag), FadeIn(axes), FadeIn(level), run_time=1.2)
            self.wait(max(0.1, tr.get_remaining_duration() - 12.2))
            self.add(trace)
            self.play(FadeOut(gravity_tag), run_time=0.3)
            self.play(rebuild(moving, lambda al: stage(Q_SAG[at(al, n)]), rate_func=linear),
                      rebuild(trace, lambda al: curve(ax, T_SAG, Q_SAG * DEG, at(al, n)), rate_func=linear), run_time=3.2)
            self.play(Indicate(moving[0], color=EMPH, scale_factor=1.15), run_time=1.6)
            self.wait(max(0.1, tr.get_remaining_duration() - 4.4))
            self.play(FadeIn(sag_tag), run_time=0.8)
            self.play(Write(balance), run_time=1.6)
        self.wait(0.5)

        fix = T("fix 1: the integral term", size=34, color=EMPH).move_to([3.6, 3.05, 0])
        pid_law = MathTex(r"\tau", "=", r"k_p e + k_d \dot e", "+", r"k_i\!\int\! e\,\mathrm{d}t", font_size=46).move_to([3.6, 2.2, 0])
        pid_law[0].set_color(F_C)
        pid_law[4].set_color(EMPH)
        helper_tag = label("integral", size=28, color=EMPH).move_to(pivot + length * RIGHT + [0.0, 1.3, 0])
        m = len(T_INT)
        rise = curve(ax, T_SAG[-1] + T_INT, Q_INT * DEG, 1)
        with self.say("There are two fixes. The first is a third term, the integral: add up the error over time, "
                      "and push harder for as long as any is left. It needs no model, but it can only react "
                      "after the error has built up.") as tr:
            self.play(FadeOut(balance), run_time=0.5)
            self.wait(1.0)
            self.play(FadeIn(fix), Write(pid_law), run_time=2.0)
            self.wait(max(0.1, tr.get_remaining_duration() - 8.6))
            self.add(rise)
            self.play(FadeOut(sag_tag), FadeIn(helper_tag), run_time=0.6)
            self.play(rebuild(moving, lambda al: stage(Q_INT[at(al, m)], I_INT[at(al, m)] / WEIGHT), rate_func=linear),
                      rebuild(rise, lambda al: curve(ax, T_SAG[-1] + T_INT, Q_INT * DEG, at(al, m)), rate_func=linear),
                      run_time=6.0)
        self.wait(0.5)

        fix2 = T("fix 2: gravity compensation", size=34, color=EMPH).move_to([3.6, 3.05, 0])
        gc_law = MathTex(r"\tau", "=", "g(q)", "+", r"k_p e + k_d \dot e", font_size=46).move_to([3.6, 2.2, 0])
        gc_law[0].set_color(F_C)
        gc_law[2].set_color(EMPH)
        model_tag = label("from the model", size=28, color=EMPH).move_to(helper_tag)
        k, k_rise = len(T_GC), len(T_SAG)                     # the rise takes as long as the sag run; then it holds
        direct = curve(ax, T_GC, Q_GC * DEG, 1, color=EMPH)
        with self.say("The second fix uses the model. We know the torque gravity demands at every angle, so the "
                      "motor simply adds it. The spring is left with nothing to carry. This is gravity "
                      "compensation.") as tr:
            self.play(FadeOut(fix), FadeOut(pid_law), FadeOut(helper_tag), run_time=0.5)
            self.play(FadeIn(fix2), Write(gc_law), rebuild(moving, lambda al: stage((1 - al) * Q_INT[-1], (1 - al) * I_INT[-1] / WEIGHT)),
                      trace.animate.set_stroke(opacity=0.35), rise.animate.set_stroke(opacity=0.35), run_time=1.8)
            self.wait(max(0.1, tr.get_remaining_duration() - 7.6))
            self.add(direct)
            self.play(FadeIn(model_tag), Indicate(gc_law[2], color=EMPH, scale_factor=1.3), run_time=1.0)
            self.play(rebuild(moving, lambda al: stage(Q_GC[at(al, k_rise)], np.sin(Q_GC[at(al, k_rise)])), rate_func=linear),
                      rebuild(direct, lambda al: curve(ax, T_GC, Q_GC * DEG, at(al, k_rise), color=EMPH), rate_func=linear),
                      run_time=3.6)
            held = lambda al: k_rise - 1 + at(al, k - k_rise + 1)     # the rest of the run: the link holds level
            self.play(rebuild(moving, lambda al: stage(Q_GC[held(al)], np.sin(Q_GC[held(al)])), rate_func=linear),
                      rebuild(direct, lambda al: curve(ax, T_GC, Q_GC * DEG, held(al), color=EMPH), rate_func=linear),
                      run_time=max(1.5, tr.get_remaining_duration()))
        self.wait(1.0)
        end_act(self)

    # ------------------------------------------------------------------------------------- act 4: computed torque
    def computed(self):
        bases = [np.array([-5.3, -0.2, 0]), np.array([1.2, -0.2, 0])]
        s = 1.15
        n = len(T_TRACK)

        def station(k, q, i):
            return VGroup(arm_pic(Q_REF[i], bases[k], s, reference_pose=True), arm_pic(q[i], bases[k], s))

        def readout(k):
            row = VGroup(label("largest error", size=28), DecimalNumber(0, num_decimal_places=1, unit=r"^\circ", font_size=46))
            return row.arrange(RIGHT, buff=0.3).move_to([bases[k][0] + 1.4, -1.45, 0])

        def run(k, q, worst, row, **kw):
            return [rebuild(stations[k], lambda al: station(k, q, at(al, n)), rate_func=linear, **kw),
                    UpdateFromAlphaFunc(row[1], lambda mob, al: mob.set_value(worst[at(al, n)]).next_to(row[0], RIGHT, buff=0.3),
                                        rate_func=linear, **kw)]

        stations = [station(0, Q_PD, 0), station(1, Q_CT, 0)]
        titles = [T("PD + gravity compensation", size=32), T("computed torque", size=32)]
        titles[0].move_to([bases[0][0] + 1.6, 2.85, 0])
        titles[1].move_to([bases[1][0] + 1.6, 2.85, 0])
        rows = [readout(0), readout(1)]
        ref_tag = label("target", size=26, color=REF_C)
        with self.say("A fast motion wakes up the rest of the dynamics: inertia that changes with the pose, and "
                      "joints that push on each other. A spring with gravity compensation trails behind the "
                      "target.") as tr:
            self.play(FadeIn(stations[0]), FadeIn(titles[0]), FadeIn(rows[0]), run_time=1.0)
            self.play(*run(0, Q_PD, WORST["pd"], rows[0]), run_time=max(6.0, tr.get_remaining_duration()))

        law = MathTex(r"\tau", "=", "M(q)", r"\big(\ddot q_{\rm des} + k_p e + k_d \dot e\big)", "+", r"C\dot q + g(q)",
                      font_size=44).move_to([0, -2.75, 0])
        law[0].set_color(F_C)
        result = VGroup(MathTex(r"\ddot e + k_d \dot e + k_p e = 0", font_size=44),
                        T("each joint: a unit mass on a spring and a damper", size=30, color=EMPH)).arrange(RIGHT, buff=0.5)
        fit(result, 12.6).move_to([0, -2.75, 0])
        with self.say("Computed torque goes all the way. It cancels every term the model knows, and scales the "
                      "feedback by the mass matrix. What is left of each joint is a unit mass on a spring and a "
                      "damper, and the arm stays on its target.") as tr:
            self.play(FadeIn(stations[1]), FadeIn(titles[1]), FadeIn(rows[1]), Write(law), run_time=2.2)
            self.play(Indicate(law[5], color=EMPH, scale_factor=1.15), run_time=1.6)
            self.wait(max(0.1, tr.get_remaining_duration() - 10.4))
            self.play(Indicate(law[2], color=EMPH, scale_factor=1.25), run_time=1.6)
            self.play(FadeOut(law), FadeIn(result), run_time=1.0)
            rows[0][1].set_value(0.0).next_to(rows[0][0], RIGHT, buff=0.3)
            self.play(*run(0, Q_PD, WORST["pd"], rows[0]), *run(1, Q_CT, WORST["ct"], rows[1]),
                      run_time=max(6.0, tr.get_remaining_duration()))

        off_title = T(f"computed torque, model {100 * MODEL_OFF:.0f}% off", size=32, color=EMPH).move_to(titles[1])
        with self.say("But it is exactly as good as its model. Whatever the model misses is left for "
                      "feedback.") as tr:
            self.play(FadeOut(titles[1]), FadeIn(off_title), run_time=0.8)
            rows[1][1].set_value(0.0).next_to(rows[1][0], RIGHT, buff=0.3)
            self.play(*run(1, Q_CT_OFF, WORST["off"], rows[1]), run_time=max(4.5, tr.get_remaining_duration()))
        self.wait(1.0)
        end_act(self)

    # ------------------------------------------------------------------------------------- act 5: the block diagram
    def diagram(self):
        y = -0.2
        target = T("target", size=30, color=REF_C).move_to([-5.9, y, 0])     # x >= -6.54 when indicated
        compare = Circle(radius=0.28, color=INK, stroke_width=3).move_to([-4.6, y, 0])
        minus = T("−", size=32).move_to([-4.95, y - 0.55, 0])
        feedback = box("feedback", "spring + damper", width=2.95).move_to([-1.8, y, 0])
        add = Circle(radius=0.28, color=INK, stroke_width=3).move_to([0.6, y, 0])
        plus = T("+", size=30).move_to(add)
        model = box("model", "gravity, inertia").move_to([0.6, 1.85, 0])
        robot = box("robot", width=2.0).move_to([3.4, y, 0])
        w_target = wire(target.get_right() + 0.12 * RIGHT, compare.get_left())
        w_error = wire(compare.get_right(), feedback.get_left())
        w_fb = wire(feedback.get_right(), add.get_left(), color=F_C)
        w_model = wire(model.get_bottom(), add.get_top(), color=F_C)
        w_torque = wire(add.get_right(), robot.get_left(), color=F_C)
        w_out = wire(robot.get_right(), [6.3, y, 0], color=Q_C)
        tap = Dot([5.0, y, 0], radius=0.07, color=Q_C)
        w_back = wire([5.0, y, 0], [5.0, -2.5, 0], [-4.6, -2.5, 0], compare.get_bottom(), color=Q_C)
        error_tag = label("error", size=28, color=EMPH).next_to(w_error, UP, buff=0.15)
        torque_tag = label("torque", size=28, color=F_C).next_to(w_torque, UP, buff=0.15)
        angle_tag = label("angle", size=28, color=Q_C).move_to([5.6, y + 0.4, 0])
        back_tag = label("measured angle", size=28, color=Q_C).move_to([0.2, -2.9, 0])
        w_scale = DashedVMobject(VMobject(color=MUTED, stroke_width=3).set_points_as_corners(
            [model.get_left(), [feedback.get_x(), model.get_y(), 0], feedback.get_top()]), num_dashes=24)
        scale_tag = MathTex(r"\times M(q)", font_size=36, color=MUTED).next_to(w_scale, LEFT, buff=0.15).shift(0.25 * DOWN)
        with self.say("Every controller here has this shape. A target comes in. The measured angle is "
                      "subtracted from it, and that is the error. Feedback turns the error into torque. The model "
                      "adds the torque it can predict, and in computed torque it also scales the feedback. The "
                      "robot moves, and is measured again.") as tr:
            total = tr.duration
            self.play(FadeIn(robot), run_time=1.0)
            self.wait(max(0.1, tr.get_remaining_duration() - 0.87 * total))
            self.play(FadeIn(target), Create(w_target), Create(compare), run_time=1.2)
            self.wait(max(0.1, tr.get_remaining_duration() - 0.77 * total))
            self.play(Create(w_out), FadeIn(tap), FadeIn(angle_tag), run_time=1.0)
            self.play(Create(w_back), FadeIn(back_tag), FadeIn(minus), run_time=1.6)
            self.play(Create(w_error), FadeIn(error_tag), run_time=1.0)
            self.wait(max(0.1, tr.get_remaining_duration() - 0.52 * total))
            self.play(FadeIn(feedback), Create(w_fb), Create(add), FadeIn(plus), run_time=1.4)
            self.wait(max(0.1, tr.get_remaining_duration() - 0.40 * total))
            self.play(FadeIn(model), Create(w_model), run_time=1.4)
            self.wait(max(0.1, tr.get_remaining_duration() - 0.24 * total))
            self.play(Create(w_scale), FadeIn(scale_tag), run_time=1.2)
            self.wait(max(0.1, tr.get_remaining_duration() - 0.12 * total))
            self.play(Create(w_torque), FadeIn(torque_tag), run_time=1.0)
            self.play(ShowPassingFlash(VGroup(w_out.path.copy(), w_back.path.copy()).set_color(EMPH).set_stroke(width=7), time_width=0.5),
                      run_time=max(1.0, tr.get_remaining_duration()))

        rate = T("hundreds of times a second", size=32, color=EMPH).move_to([0.2, -1.55, 0])   # the Panda: 500
        above = box("planner or", "learned policy", width=2.6).move_to([-5.2, 1.85, 0])
        w_above = wire([target.get_x(), above.get_bottom()[1], 0], target.get_top() + 0.1 * UP)
        loop = VGroup(*[w.path.copy() for w in (w_error, w_fb, w_torque, w_out, w_back)]).set_color(EMPH).set_stroke(width=7)
        with self.say("On the arm, this small loop runs hundreds of times a second under the planners and, later, "
                      "the learned policies: they only send it targets.") as tr:
            self.play(FadeIn(rate), run_time=1.0)
            self.play(LaggedStart(*[ShowPassingFlash(w, time_width=0.6) for w in loop], lag_ratio=0.35), run_time=2.6)
            self.wait(max(0.1, tr.get_remaining_duration() - 5.0))                      # "under the planners"
            self.play(FadeIn(above), Create(w_above), run_time=1.4)
            self.wait(max(0.1, tr.get_remaining_duration() - 1.8))                      # "they only send it targets"
            self.play(Indicate(target, color=EMPH, scale_factor=1.2), run_time=1.2)
        self.wait(1.0)
        end_act(self)
