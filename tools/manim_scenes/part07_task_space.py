"""Part 7 - task-space and impedance control.

Hook: a hand told to rest on a table that is higher than the robot believes.  Act 1: a force on the hand, its lever
arm about each joint, and the two torques it causes; the force turns until its line passes through the elbow.
Act 2: a virtual spring from the hand to a target pulls a simulated arm there; then the hand is pushed and gives way
by force over stiffness; pushed again, the spring is made ten times stiffer and the hand comes ten times closer.
Act 3: the Panda lowers a ball onto a table that is 3 cm higher than it believes, under stiff position control and
under a soft impedance, with the two contact forces.
Act 4: the Panda's seven joints against the six numbers of the hand's pose: the elbow swings, the hand stays.

Everything on screen is computed by r101 when the scene renders: the planar arm is integrated with r101.dynamics,
the Panda runs in MuJoCo through r101.control.simulate with the controllers of the notebook.  The facts that the
narration states in words are asserted below.
"""
from style import *
import mujoco
from r101.control import impedance_torque, nullspace_projector, operational_space_torque, pd_torque, simulate
from r101.dynamics import (Arm2Params, arm2_coriolis, arm2_forward_dynamics, arm2_gravity, mj_bias, mj_mass_matrix,
                           rk4_step)
from r101.geometry import rotz
from r101.kinematics import fk, fk_planar, ik_dls, ik_planar_2link, jacobian, jacobian_planar, pose_error
from r101.robots import PANDA_HOME, load_panda, panda_chain, panda_spec

P2 = Arm2Params()                                   # the two-link arm of Part 5: links of 1 m and 1 kg
LEN = [P2.l1, P2.l2]

# ---- Act 1: a 10 N force on the tip, turned until its line of action passes through the elbow
Q_LEVER = np.array([0.35, 1.25])
F_SIZE = 10.0                                       # newtons
PHI_0, PHI_1 = np.deg2rad(10.0), Q_LEVER.sum()      # direction of the force: at first, and along the last link


def lever_torques(phi):
    """Joint torques (N·m) that the force of size F_SIZE in direction phi on the tip is equivalent to: Jᵀ F."""
    return jacobian_planar(Q_LEVER, LEN).T @ (F_SIZE * np.array([np.cos(phi), np.sin(phi)]))


assert abs(lever_torques(PHI_1)[1]) < 1e-9 and abs(lever_torques(PHI_1)[0]) > 1.0   # "the elbow feels nothing at all"
assert np.all(np.abs(lever_torques(PHI_0)) > 1.0)                                    # at first both joints feel it
# "the lever arm rule for every joint and every direction of the force as one matrix ... the transpose of the
# Jacobian": entry (joint i, direction j) of Jᵀ is the signed lever arm of joint i about a force along axis j
JT_LEVER = jacobian_planar(Q_LEVER, LEN).T
_pts = fk_planar(Q_LEVER, LEN)
assert np.allclose(JT_LEVER, [[-(_pts[-1] - p)[1], (_pts[-1] - p)[0]] for p in _pts[:2]])
assert np.allclose(lever_torques(0.0), F_SIZE * JT_LEVER[:, 0]) and np.allclose(lever_torques(np.pi / 2), F_SIZE * JT_LEVER[:, 1])

# ---- Act 2: a spring and a damper between the tip and a target, sent to the joints through Jᵀ
FPS = 30                                            # samples per second of every simulated motion shown


def spring_arm(q0, goal, K, D, seconds, push=np.zeros(2)):
    """Joint angles, FPS per second, of the two-link arm whose tip is pulled to `goal` by a spring K and a damper D
    (through Jᵀ, with gravity and Coriolis torques compensated) while the force `push` acts on the tip.
    K may instead be a function of the time (s) that returns the pair (K, D), held for each sample."""
    gains = K if callable(K) else (lambda t: (K, D))

    def f(x, u):
        q, qd = x[:2], x[2:]
        J = jacobian_planar(q, LEN)
        F = k * (goal - fk_planar(q, LEN)[-1]) - d * (J @ qd)
        tau = J.T @ F + arm2_coriolis(q, qd, P2) + arm2_gravity(q, P2)
        return np.r_[qd, arm2_forward_dynamics(q, qd, tau + J.T @ u, P2)]

    x, out = np.r_[q0, 0.0, 0.0], [np.asarray(q0, float)]
    for i in range(round(seconds * FPS)):
        k, d = gains(i / FPS)
        for _ in range(8):
            x = rk4_step(f, x, push, 1 / (8 * FPS))
        out.append(x[:2].copy())
    return np.array(out)


def tip_of(q):
    return fk_planar(q, LEN)[-1]


START, GOAL = np.array([1.5, 0.4]), np.array([0.6, 1.5])
K_SOFT, D_SOFT, K_STIFF, D_STIFF = 20.0, 9.0, 200.0, 28.0          # N/m and N·s/m
PUSH = np.array([5.0, 0.0])                                         # newtons
REACH = spring_arm(ik_planar_2link(START, LEN, elbow=1), GOAL, K_SOFT, D_SOFT, 3.0)
PUSHED_SOFT = spring_arm(REACH[-1], GOAL, K_SOFT, D_SOFT, 2.5, push=PUSH)
BACK_SOFT = spring_arm(PUSHED_SOFT[-1], GOAL, K_SOFT, D_SOFT, 2.0)
PUSHED_AGAIN = spring_arm(BACK_SOFT[-1], GOAL, K_SOFT, D_SOFT, 2.0, push=PUSH)
RAMP = 3.0                                                          # s: the stiffness goes from soft to stiff


def stiffness_at(t):
    """Stiffness and damping at time t of the ramp: K grows by the same factor every second, D in step."""
    s = min(t / RAMP, 1.0)
    return K_SOFT * (K_STIFF / K_SOFT) ** s, D_SOFT * (D_STIFF / D_SOFT) ** s


PUSHED_STIFF = spring_arm(PUSHED_AGAIN[-1], GOAL, stiffness_at, None, RAMP + 0.5, push=PUSH)   # pushed throughout
GIVE_SOFT = np.linalg.norm(tip_of(PUSHED_SOFT[-1]) - GOAL)
GIVE_STIFF = np.linalg.norm(tip_of(PUSHED_STIFF[-1]) - GOAL)
assert np.isclose(np.linalg.norm(tip_of(PUSHED_AGAIN[-1]) - GOAL), GIVE_SOFT, rtol=0.02)   # "the same push"
assert np.isclose(stiffness_at(RAMP)[0], K_STIFF) and np.isclose(stiffness_at(RAMP)[1], D_STIFF)
assert f"{100 * GIVE_STIFF:.2g}" == f"{100 * 5.0 / K_STIFF:.2g}" == "2.5"                 # the row ends as force ÷ stiffness
assert np.linalg.norm(tip_of(REACH[-1]) - GOAL) < 2e-3                       # "the hand is pulled to the target"
assert np.linalg.norm(PUSH) == 5.0                                           # "five newtons"
assert np.isclose(GIVE_SOFT, 5.0 / K_SOFT, rtol=0.02) and np.isclose(GIVE_STIFF, 5.0 / K_STIFF, rtol=0.02)   # F / K
assert K_STIFF == 10 * K_SOFT and np.isclose(GIVE_SOFT / GIVE_STIFF, 10, rtol=0.03)   # "ten times ... ten times less"
assert np.linalg.norm(tip_of(BACK_SOFT[-1]) - GOAL) < 5e-3                   # "then comes back"

# ---- Act 3: the Panda lowers a ball onto a table that is 3 cm higher than it believes (the notebook's 7.6)
BALL, TOP, DEPTH = 0.02, 0.35, 0.03                 # ball radius, height of the table top, error of the belief (m)
Z_TOUCH = TOP + BALL                                # height of the tool point when the ball touches
K_HAND = 300.0                                      # N/m, the soft spring


def panda_at_table():
    """The torque-controlled Panda holding a ball above a rigid, frictionless slab with a touch sensor."""
    spec = panda_spec(torque_control=True)
    spec.body("hand").add_geom(type=mujoco.mjtGeom.mjGEOM_SPHERE, pos=[0, 0, 0.1034], size=[BALL, 0, 0], mass=0.01)
    slab = spec.worldbody.add_body(name="slab", pos=[0.45, 0, TOP - 0.02])
    slab.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.25, 0.3, 0.02], condim=1, priority=1)
    slab.add_site(name="pad", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.25, 0.3, 0.03])
    spec.add_sensor(name="press", type=mujoco.mjtSensor.mjSENS_TOUCH, objtype=mujoco.mjtObj.mjOBJ_SITE, objname="pad")
    model = spec.compile()
    return model, mujoco.MjData(model)


MODEL, _ = load_panda(torque_control=True)
CHAIN = panda_chain(MODEL)
T_HOME = fk(CHAIN, PANDA_HOME)[1]


def target_pose(t):
    """The hand's target: from 3 cm above the touching height down at 5 cm/s to DEPTH below it."""
    T = T_HOME.copy()
    T[2, 3] = max(Z_TOUCH + 0.03 - 0.05 * t, Z_TOUCH - DEPTH)
    return T


T_WAY = np.linspace(0.0, 1.2, 25)
Q_WAY = [ik_dls(CHAIN, target_pose(0.0), PANDA_HOME)[0]]
for _t in T_WAY[1:]:
    Q_WAY.append(ik_dls(CHAIN, target_pose(_t), Q_WAY[-1])[0])
Q_WAY = np.array(Q_WAY)


def position_control(model, data, t):
    """Joint PD with gravity compensation (Part 6) on the joint angles of the descent."""
    q_des = np.array([np.interp(t, T_WAY, Q_WAY[:, i]) for i in range(7)])
    return pd_torque(data.qpos[:7], data.qvel[:7], q_des, 0.0, 1000.0, 60.0) + mj_bias(model, data)[:7]


def soft_impedance(model, data, t):
    q, qd = data.qpos[:7], data.qvel[:7]
    J = jacobian(CHAIN, q)
    K = np.array([K_HAND] * 3 + [K_HAND / 10] * 3)
    D = 2 * np.sqrt(K * np.array([4.0, 4.0, 4.0, 0.1, 0.1, 0.1]))
    return impedance_torque(J, pose_error(fk(CHAIN, q)[1], target_pose(t)), J @ qd, K, D, mj_bias(model, data)[:7])


def lower_onto_table(controller, seconds=2.0, every=10):
    """Run the descent; return per shown sample the hand height, the target height and the largest contact force."""
    model, data = panda_at_table()
    data.qpos[:7] = Q_WAY[0]
    mujoco.mj_forward(model, data)
    forces = []

    def logged(model, data, t):
        forces.append(data.sensordata[0])
        return controller(model, data, t)

    log = simulate(model, data, logged, seconds)
    forces = np.array(forces)
    idx = range(0, len(forces), every)
    return {"t": log["t"][::every], "hand": np.array([fk(CHAIN, log["q"][i])[1][2, 3] for i in idx]),
            "target": np.array([target_pose(log["t"][i])[2, 3] for i in idx]),
            "force": np.array([forces[i:i + every].max() for i in idx]), "end": forces[-1]}


STIFF, SOFT = lower_onto_table(position_control), lower_onto_table(soft_impedance)
assert 80 < STIFF["end"] < 90                                         # "more than eighty newtons"
assert np.isclose(SOFT["end"], 9.0, atol=0.2) and np.isclose(K_HAND * DEPTH, 9.0)   # "nine newtons: stiffness times 3 cm"
assert abs(STIFF["hand"][-1] - Z_TOUCH) < 1e-3 and abs(SOFT["hand"][-1] - Z_TOUCH) < 1e-3   # both hands stop at the table

# ---- Act 4: hold the hand, swing the elbow in the null space (the notebook's 7.4)
SWING_PERIOD = 3.0


def hold_hand_swing_elbow(model, data, t):
    q, qd = data.qpos[:7], data.qvel[:7]
    J, M = jacobian(CHAIN, q), mj_mass_matrix(model, data)[:7, :7]
    a = 100.0 * pose_error(fk(CHAIN, q)[1], T_HOME) - 20.0 * (J @ qd)
    tau_task = operational_space_torque(J, M, mj_bias(model, data)[:7], a)
    q_posture = PANDA_HOME + 0.8 * np.sin(2 * np.pi * t / SWING_PERIOD) * np.array([1.0, 0, -1.0, 0, 0, 0, 0])
    return tau_task + nullspace_projector(J, M) @ pd_torque(q, qd, q_posture, 0.0, 60.0, 10.0)


def skeleton(q):
    """(8, 3) points of the Panda's skeleton: the base, the origins of the seven joint frames, the tool point."""
    frames, T_tip = fk(CHAIN, q)
    return np.array([np.zeros(3)] + [T[:3, 3] for T in frames] + [T_tip[:3, 3]])


_model, _data = load_panda(torque_control=True)
_log = simulate(_model, _data, hold_hand_swing_elbow, 2 * SWING_PERIOD)
SWING = np.array([skeleton(q) for q in _log["q"][::round(1 / (FPS * _model.opt.timestep))]])
_first = round(SWING_PERIOD * FPS) + 1               # the numbers shown are those of the first swing, as in the notebook
HAND_DRIFT = np.linalg.norm(SWING[:_first, -1] - T_HOME[:3, 3], axis=1).max()
ELBOW_TRAVEL = np.ptp(SWING[:_first, 4, 1])
assert HAND_DRIFT < 0.01 and ELBOW_TRAVEL > 0.2                        # "the elbow moves, the hand stays"
assert BALL == 0.02 and DEPTH == 0.03                                  # "two centimetres in radius", "three centimetres"
assert MODEL.nu - 1 == 7 and len(pose_error(T_HOME, T_HOME)) == 6      # "seven joints", "six numbers"


def spring_shape(a, b, coils=7, width=0.16, color=INK, stroke_width=3):
    """A zigzag spring from point a to point b (a straight stub at either end)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = b - a
    length = np.linalg.norm(d)
    u = d / length if length > 1e-6 else UP
    n = np.array([-u[1], u[0], 0.0])
    pts = [a, a + 0.12 * d]
    pts += [a + d * (0.12 + 0.76 * (k + 0.5) / coils) + n * width * (1 if k % 2 else -1) for k in range(coils)]
    pts += [a + 0.88 * d, b]
    return VMobject(color=color, stroke_width=stroke_width).set_points_as_corners(pts)


def segment(a, b, **style):
    """A line from a to b that survives a == b (a lever arm of length zero)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    if np.linalg.norm(b - a) < 1e-3:
        b = a + 1e-3 * RIGHT
    return Line(a, b, **style)


class Part07(R101Scene):
    def construct(self):
        title_card(self, 7)
        self.hook()
        self.lever()
        self.spring()
        self.contact()
        self.spare()
        end_act(self)
        with self.say("The transpose of the Jacobian turns a force at the hand into torques at the joints. So the "
                      "motors can make the hand behave like any spring we design.") as tr:
            self.takeaway_line(hold=max(2.0, tr.duration - 1.2))
        with self.say("This is the control box of the loop, for a robot that touches the world. Every gain here "
                      "was chosen by hand. In the next part, we choose a cost, and the gains follow."):
            loop_outro(self, 7)

    def takeaway_line(self, hold):
        """`takeaway` with Jᵀ typeset as in the act's formulas: the line is text, the J and its transpose sign are
        maths, the J as tall as the line's capitals and on its baseline.  Timed like `takeaway`."""
        head = T("Through", size=36, color=LIT_C)
        jt = MathTex(r"J^{\top}", color=LIT_C)
        tail = T(", the motors make the hand a spring you design.", size=36, color=LIT_C)
        jt.scale(head[0].height / jt[0][0].height).next_to(head, RIGHT, buff=0.2)
        jt.shift((head[1].get_bottom()[1] - jt[0][0].get_bottom()[1]) * UP)        # J on the baseline of "h"
        tail.next_to(jt, RIGHT, buff=0.05)
        tail.shift((head[1].get_bottom()[1] - tail[2].get_bottom()[1]) * UP)      # the "h" of "the" likewise
        line = fit(VGroup(head, jt, tail)).move_to(ORIGIN)
        clear_act(self, keep=[self.header])
        self.play(FadeIn(line, shift=0.2 * UP))
        self.wait(hold)
        self.play(FadeOut(line))
        self.remove(line)

    # ------------------------------------------------------------------------------------- hook
    def hook(self):
        base, s = np.array([-4.2, -2.7, 0]), 1.9
        x_tip, y_table, y_belief, r = -1.6, -1.5, -2.2, 0.19

        def q_for(y):                                   # joint angles that put the tip at screen height y
            return ik_planar_2link([(x_tip - base[0]) / s, (y - base[1]) / s], LEN, elbow=-1)

        y_top, y_rest = -0.35, y_table + r
        arm = planar_arm(q_for(y_top), LEN, base=base, scale=s)
        block = Rectangle(width=3.6, height=1.5).set_fill(FAINT, 0.45).set_stroke(width=0)
        block.move_to([x_tip + 0.4, y_table - 0.75, 0])
        surface = Line([x_tip - 1.4, y_table, 0], [x_tip + 2.2, y_table, 0], color=INK, stroke_width=5)
        belief = DashedLine([x_tip - 1.4, y_belief, 0], [x_tip + 2.2, y_belief, 0], color=MUTED, stroke_width=3)
        table_tag = label("the table", size=28, color=INK).next_to(surface, RIGHT, buff=0.25)
        belief_tag = label("where the robot believes it is", size=28).next_to(belief, RIGHT, buff=0.25)
        target = Circle(radius=r, color=X_C, stroke_width=5).move_to([x_tip, y_top, 0])
        target_tag = label("target", size=28, color=X_C).next_to(target, RIGHT, buff=0.2)
        with self.say("A robot is told to rest its hand on a table. But the table is a little higher than the robot "
                      "believes.") as tr:
            self.play(FadeIn(arm), FadeIn(block), Create(surface), FadeIn(table_tag), run_time=1.5)
            self.play(FadeIn(target), FadeIn(target_tag), run_time=0.8)
            self.wait(max(0.1, tr.get_remaining_duration() - 2.2))
            self.play(Create(belief), FadeIn(belief_tag), run_time=1.5)
        push = Arrow([x_tip, y_rest, 0], [x_tip, y_rest - 1.5, 0], buff=0, color=F_C, stroke_width=9, tip_length=0.3)
        question = fit(T("How should a robot touch the world?", size=42, color=LIT_C), 6.4).move_to([3.1, 1.9, 0])
        with self.say("With the position controller of the last part, the motors push as hard as their gains "
                      "allow, to reach a target that is inside the table. How should a robot touch things "
                      "instead?") as tr:
            self.play(FadeOut(target_tag), run_time=0.4)
            self.play(arm_to(arm, q_for(y_rest)), target.animate.move_to([x_tip, y_rest, 0]), run_time=1.6)
            self.play(target.animate.move_to([x_tip, y_belief, 0]), run_time=1.4)
            self.play(GrowArrow(push), run_time=1.6)
            self.wait(max(0.1, tr.get_remaining_duration() - 3.2))
            self.play(Write(question), run_time=1.6)
        self.wait(0.6)
        end_act(self)

    # ------------------------------------------------------------------------------------- act 1: lever arms
    def lever(self):
        base, s = np.array([-4.4, -2.6, 0]), 2.0
        arm = planar_arm(Q_LEVER, LEN, base=base, scale=s)
        joints = arm.joints                                # base, elbow, tip in scene coordinates
        tip = joints[-1]

        def clipped(u, lo=(-6.4, -3.3), hi=(0.8, 3.0)):
            """The two ends of the line through the tip along u, cut to a box."""
            ts = [-9.0, 9.0]
            for k in range(2):
                if abs(u[k]) > 1e-9:
                    a, b = sorted([(lo[k] - tip[k]) / u[k], (hi[k] - tip[k]) / u[k]])
                    ts = [max(ts[0], a), min(ts[1], b)]
            return tip + ts[0] * u, tip + ts[1] * u

        def picture(phi):
            u = np.array([np.cos(phi), np.sin(phi), 0.0])
            line = Line(*clipped(u), color=MUTED, stroke_width=2)
            levers = VGroup(*[segment(p, tip + ((p - tip) @ u) * u, color=EMPH, stroke_width=6) for p in joints[:2]])
            force = Arrow(tip, tip + 1.7 * u, buff=0, color=F_C, stroke_width=9, tip_length=0.32)
            return VGroup(line, levers, force)

        pic = picture(PHI_0)
        line, levers, force = pic
        force_tag = T(f"{F_SIZE:.0f} N", size=32, color=F_C).next_to(force.get_end(), RIGHT, buff=0.2)
        with self.say("Start with one fact. Push on the hand of an arm with a force.") as tr:
            self.play(FadeIn(arm), run_time=1.0)
            self.play(GrowArrow(force), FadeIn(force_tag), run_time=1.2)
            self.wait(max(0.1, tr.get_remaining_duration()))

        tau_m = num_matrix(lever_torques(PHI_0)[:, None], places=1, size=46, colors=[F_C]).move_to([4.3, 1.6, 0])
        names = VGroup(*[T(n, size=30, color=MUTED).next_to(tau_m.slots[k], LEFT, buff=1.35) for k, n in
                         enumerate(["shoulder", "elbow"])])
        unit = T("N·m", size=30, color=MUTED).next_to(tau_m, RIGHT, buff=0.25)
        heading = T("torque  =  lever arm × force", size=32, color=EMPH).next_to(VGroup(names, tau_m, unit), UP, buff=0.3)
        heading.shift(0.2 * LEFT)                          # inside the safe area: x 0.97..6.53, top y 3.34
        lever_tag = label("lever arm", size=28, color=EMPH).next_to(levers[0].get_center(), LEFT, buff=0.3)
        with self.say("Each joint feels that push as a torque: the force, times its lever arm, which is the "
                      "distance from the joint to the line of the force.") as tr:
            self.play(Create(line), run_time=1.2)
            self.play(Create(levers[0]), Create(levers[1]), FadeIn(lever_tag), Write(heading), run_time=1.6)
            self.wait(max(0.1, tr.get_remaining_duration() - 4.2))
            self.play(FadeIn(names), FadeIn(tau_m), FadeIn(unit), run_time=1.2)
            self.play(Indicate(levers[0], color=INK), Indicate(tau_m.entries[0][0], color=INK), run_time=1.3)
            self.play(Indicate(levers[1], color=INK), Indicate(tau_m.entries[1][0], color=INK), run_time=1.3)

        zero_box = tau_m.block([1], [0], color=EMPH, stroke_width=3)
        with self.say("Turn the force, and the torques change. When the line of the force passes through the "
                      "elbow, the elbow feels nothing at all.") as tr:
            self.play(FadeOut(force_tag), FadeOut(lever_tag), run_time=0.4)
            self.play(rebuild(pic, lambda al: picture(PHI_0 + al * (PHI_1 - PHI_0))),
                      UpdateFromAlphaFunc(tau_m, lambda m, al: m.set_values(lever_torques(PHI_0 + al * (PHI_1 - PHI_0))[:, None])),
                      run_time=max(3.0, tr.get_remaining_duration() - 2.6))
            self.play(Create(zero_box), Indicate(arm.rings[1], color=EMPH, scale_factor=1.6), run_time=1.4)

        vel = MathTex("v", "=", "J", r"\dot q", font_size=54)
        vel[0].set_color(X_C), vel[3].set_color(Q_C)
        frc = MathTex(r"\tau", "=", r"J^{\top}", "F", font_size=54)
        frc[0].set_color(F_C), frc[3].set_color(F_C)
        rows = VGroup(VGroup(vel, T("velocities: joints → hand", size=28, color=MUTED)).arrange(DOWN, buff=0.2),
                      VGroup(frc, T("forces: hand → joints", size=28, color=MUTED)).arrange(DOWN, buff=0.2))
        rows.arrange(DOWN, buff=0.6).move_to([3.8, -1.6, 0])

        # the lever arm rule as one matrix: the force turned to point right, then up; each time the two lever arms
        # become one column of Jᵀ (in metres: the torques above divided by the 10 N), under an arrow for the force
        jt_m = num_matrix(JT_LEVER, places=2, size=40, cell=(1.55, 40 / 48))
        jt_name = MathTex(r"J^{\top}", "=", font_size=54)
        jt = VGroup(jt_name, jt_m).arrange(RIGHT, buff=0.3).move_to([frc.get_x(), rows[1].get_y(), 0])
        heads = VGroup(*[Arrow(ORIGIN, 0.5 * d, buff=0, color=F_C, stroke_width=6, tip_length=0.18)
                         .move_to([jt_m.slots[j].get_x(), jt_m.get_top()[1] + 0.32, 0]) for j, d in enumerate([RIGHT, UP])])

        def turn(a, b, seconds):                           # the force turns from direction a to b, the torques follow
            self.play(rebuild(pic, lambda al: picture(a + al * (b - a))),
                      UpdateFromAlphaFunc(tau_m, lambda m, al: m.set_values(lever_torques(a + al * (b - a))[:, None])),
                      run_time=seconds)

        def to_column(j, *extra):                          # the lever arms and the force become column j
            # the first column flies in from the levers; the second drops into place, so as not to cross the first
            come = [dict(target_position=levers[i].get_center(), scale=0.6) if j == 0 else dict(shift=0.25 * DOWN)
                    for i in range(2)]
            self.play(*[FadeIn(jt_m.entries[i][j], **come[i]) for i in range(2)],
                      Indicate(levers, color=INK, scale_factor=1.0), TransformFromCopy(force, heads[j]), *extra,
                      run_time=0.8)

        with self.say("Write the lever arm rule for every joint and every direction of the force as one matrix, "
                      "and you have the transpose of the Jacobian. In part four, the Jacobian carried joint velocities out to the hand. Its transpose "
                      "carries a force at the hand back to the joints.") as tr:
            self.play(Indicate(levers, color=INK, scale_factor=1.05), FadeOut(zero_box), run_time=1.5)
            turn(PHI_1, 0.0, 1.1)
            to_column(0)
            turn(0.0, np.pi / 2, 1.0)
            to_column(1, FadeIn(jt_m.brackets))
            self.remove(*[e for r in jt_m.entries for e in r], jt_m.brackets)
            self.add(jt_m)
            self.wait(max(0.1, tr.get_remaining_duration() - 11.4))
            self.play(Write(jt_name), run_time=1.0)
            self.play(Indicate(jt_name[0], color=EMPH, scale_factor=1.4), run_time=1.2)
            self.play(FadeOut(heads), run_time=0.5)
            self.wait(max(0.1, tr.get_remaining_duration() - 8.5))
            self.play(FadeIn(rows[0], shift=0.2 * UP), run_time=1.2)
            self.wait(max(0.1, tr.get_remaining_duration() - 4.6))
            self.play(FadeOut(jt), run_time=0.4)
            self.play(FadeIn(rows[1], shift=0.2 * UP), run_time=1.2)
            self.play(Indicate(frc[2], color=EMPH, scale_factor=1.4), run_time=1.4)
        self.wait(0.8)
        end_act(self)

    # ------------------------------------------------------------------------------------- act 2: a virtual spring
    def spring(self):
        base, s = np.array([-4.9, -2.2, 0]), 1.7

        def at(p):                                         # arm coordinates (m) -> the screen
            return base + s * np.array([p[0], p[1], 0.0])

        goal = at(GOAL)

        def stage(q, coils=7, stroke=3, push=False, narrow=False):
            """The arm at joint angles q with the spring from its tip to the target (and the pushing force);
            `narrow`: the zigzag narrows with the spring's length, so that a short spring stays a spring."""
            arm = planar_arm(q, LEN, base=base, scale=s)
            width = min(0.16, 0.4 * np.linalg.norm(arm.joints[-1] - goal)) if narrow else 0.16
            parts = VGroup(spring_shape(arm.joints[-1], goal, coils=coils, width=width, stroke_width=stroke), arm)
            if push:
                tip = arm.joints[-1]
                parts.add(Arrow(tip + 0.42 * RIGHT, tip + 1.82 * RIGHT, buff=0, color=F_C, stroke_width=9, tip_length=0.3))
            return parts

        def play_motion(mob, Q, seconds=None, **kw):
            last = len(Q) - 1
            self.play(rebuild(mob, lambda al: stage(Q[int(round(al * last))], **kw), rate_func=linear),
                      run_time=seconds or last / FPS)

        target = VGroup(Circle(radius=0.26, color=X_C, stroke_width=5), Dot(radius=0.07, color=X_C)).move_to(goal)
        target_tag = label("target", size=28, color=X_C).next_to(target, UP, buff=0.15)
        law = MathTex("F", "=", "K", r"\,(x_{\text{target}} - x)", "-", "D", r"\,\dot x", font_size=46)
        law[0].set_color(F_C)
        law.move_to([3.3, 2.3, 0])
        law_tags = VGroup(T("spring", size=28, color=MUTED).next_to(law[2:4], DOWN, buff=0.2),
                          T("damper", size=28, color=MUTED).next_to(law[5:], DOWN, buff=0.2))
        through = MathTex(r"\tau", "=", r"J^{\top}", "F", "+", r"\text{gravity}", font_size=46).next_to(law, DOWN, buff=1.0)
        through[0].set_color(F_C), through[3].set_color(F_C)

        no_ik = T("no inverse kinematics", size=34, color=EMPH).next_to(through, DOWN, buff=0.8)

        scene = stage(REACH[0])
        with self.say("Now run it the other way. The motors can make the hand push with any force we like. So "
                      "choose the force that a spring would make: one end on the hand, the other on a target.") as tr:
            self.play(FadeIn(scene[1]), run_time=1.0)
            self.wait(max(0.1, tr.get_remaining_duration() - 6.5))
            self.play(FadeIn(target), FadeIn(target_tag), run_time=0.8)
            self.play(Create(scene[0]), run_time=1.4)
            self.play(Write(law[:4]), FadeIn(law_tags[0]), run_time=1.6)

        trail = VMobject(color=X_C, stroke_width=3)
        tips = [at(tip_of(q)) for q in REACH]
        last = len(REACH) - 1
        with self.say("Add a damper, and send the force through the transpose. One more term, from the last part, "
                      "carries the arm's own weight.") as tr:
            self.play(Write(law[4:]), FadeIn(law_tags[1]), run_time=1.0)
            self.play(Write(through[:4]), run_time=1.0)
            self.wait(max(0.1, tr.get_remaining_duration() - 2.0))
            self.play(Write(through[4:]), run_time=1.2)
        with self.say("Now the hand is pulled to the target. Nobody solved inverse kinematics. The spring only "
                      "needs to know which way the target is.") as tr:
            self.add(trail)
            self.bring_to_back(trail)
            self.play(rebuild(scene, lambda al: stage(REACH[int(round(al * last))]), rate_func=linear),
                      UpdateFromAlphaFunc(trail, lambda m, al: m.set_points_as_corners(tips[:max(int(round(al * last)), 1) + 1]),
                                          rate_func=linear), FadeOut(target_tag), run_time=3.5)
            self.wait(max(0.1, tr.get_remaining_duration() - 4.0))
            self.play(Write(no_ik), run_time=1.2)
            self.play(Indicate(target, color=X_C, scale_factor=1.3), run_time=1.2)

        def row(K, give):
            return VGroup(T(f"{np.linalg.norm(PUSH):.0f} N", size=34, color=F_C), T("÷", size=34),
                          T(f"{K:.0f} N/m", size=34), T("=", size=34),
                          T(f"{100 * give:.2g} cm", size=34, color=X_C)).arrange(RIGHT, buff=0.22)

        heading = T("pushed, the hand gives way by", size=30, color=MUTED).move_to([3.3, 0.0, 0])
        formula = T("force ÷ stiffness", size=34, color=EMPH).next_to(heading, DOWN, buff=0.25)
        soft_row = row(K_SOFT, GIVE_SOFT).next_to(formula, DOWN, buff=0.45)
        with self.say("And the spring is still there when the hand has arrived. Push the hand with five newtons, "
                      "and it gives way by the force divided by the stiffness. Let go, and it comes back.") as tr:
            self.play(FadeOut(trail), FadeOut(no_ik), run_time=0.5)
            self.wait(max(0.1, tr.get_remaining_duration() - 8.6))
            self.remove(scene)
            scene = stage(PUSHED_SOFT[0], push=True)
            self.add(scene)
            self.play(FadeIn(heading), run_time=0.5)
            play_motion(scene, PUSHED_SOFT, seconds=2.5, push=True)
            self.play(FadeIn(formula), FadeIn(soft_row), run_time=1.0)
            self.wait(max(0.1, tr.get_remaining_duration() - 2.2))
            self.remove(scene)
            scene = stage(BACK_SOFT[0])
            self.add(scene)
            play_motion(scene, BACK_SOFT, seconds=2.0)

        name = T("impedance control", size=40, color=EMPH).move_to([3.3, -3.1, 0])
        last_stiff = len(PUSHED_STIFF) - 1

        def stiffer(al):                                   # K and the hand at the same instant of the ramp
            K = stiffness_at(int(round(al * last_stiff)) / FPS)[0]
            return K, np.log(K / K_SOFT) / np.log(K_STIFF / K_SOFT)   # and how far it has come, from 0 to 1

        def stiff_stage(al):
            s = stiffer(al)[1]
            return stage(PUSHED_STIFF[int(round(al * last_stiff))], coils=7 + int(round(6 * s)), stroke=3 + 3 * s, push=True,
                         narrow=True)

        def live_row(al):
            K = stiffer(al)[0]
            return row(K, np.linalg.norm(PUSH) / K).next_to(soft_row, DOWN, buff=0.35)

        with self.say("The stiffness is a number in our code. Make it ten times larger, and the same push moves "
                      "the hand ten times less. Choosing how the hand responds to a force is called impedance "
                      "control.") as tr:
            self.remove(scene)
            scene = stage(PUSHED_AGAIN[0], push=True)
            self.add(scene)
            last_again = len(PUSHED_AGAIN) - 1
            self.play(rebuild(scene, lambda al: stage(PUSHED_AGAIN[int(round(al * last_again))], push=True),
                              rate_func=linear),
                      Indicate(soft_row[2], color=EMPH, scale_factor=1.2), run_time=last_again / FPS)
            stiff_row = live_row(0.0)
            self.play(TransformFromCopy(soft_row, stiff_row), run_time=0.6)
            self.play(rebuild(scene, stiff_stage, rate_func=linear), rebuild(stiff_row, live_row, rate_func=linear),
                      run_time=last_stiff / FPS)
            self.wait(max(0.1, tr.get_remaining_duration() - 3.2))
            self.play(Write(name), run_time=1.4)
        self.wait(1.0)
        end_act(self)

    # ------------------------------------------------------------------------------------- act 3: contact
    def contact(self):
        S = 35.0                                           # screen units per metre: the 2 cm ball is drawn to scale
        y_table, r = -2.2, BALL * 35.0
        columns = [(-5.1, STIFF, "position control", "stiff joint springs", 9, 6),   # its head, indicated, >= -6.53
                   (-1.6, SOFT, "impedance control", f"soft spring, {K_HAND:.0f} N/m", 5, 3)]

        def y_of(z):                                       # height of the tool point (m) -> screen y of the ball's centre
            return y_table + r + S * (z - Z_TOUCH)

        def column(x, run, k, coils, stroke):
            hand, goal = np.array([x, y_of(run["hand"][k]), 0]), np.array([x, y_of(run["target"][k]), 0])
            ball = Circle(radius=r - 0.05).set_fill(FAINT, 1).set_stroke(LINK_C, 4).move_to(hand)
            ring = Circle(radius=r, color=X_C, stroke_width=5).move_to(goal)
            coil = spring_shape(hand, goal, coils=coils, width=0.14, stroke_width=stroke)
            return VGroup(ball, ring, coil.set_stroke(opacity=float(hand[1] - goal[1] > 0.08)))   # hidden while slack

        table = VGroup(Rectangle(width=6.4, height=1.2).set_fill(FAINT, 0.45).set_stroke(width=0).move_to([-3.3, y_table - 0.6, 0]),
                       Line([-6.5, y_table, 0], [-0.1, y_table, 0], color=INK, stroke_width=5))
        believed = DashedLine([-6.5, y_table - S * DEPTH, 0], [-0.1, y_table - S * DEPTH, 0], color=MUTED, stroke_width=3)
        mobs, heads, reads = [], [], []
        for x, run, name, sub, coils, stroke in columns:
            mobs.append(column(x, run, 0, coils, stroke))
            head = VGroup(T(name, size=28), T(sub, size=26, color=MUTED)).arrange(DOWN, buff=0.12).move_to([x, 2.55, 0])
            read = VGroup(DecimalNumber(0, num_decimal_places=0, font_size=50, color=F_C), T("N", size=34, color=F_C))
            read.arrange(RIGHT, buff=0.15).move_to([x, 1.55, 0])
            heads.append(head), reads.append(read)

        axes = Axes(x_range=[0, 2, 0.5], y_range=[0, 100, 25], x_length=4.3, y_length=3.6, tips=False,
                    axis_config={"color": MUTED, "stroke_width": 2, "include_numbers": True, "font_size": 28})
        axes.move_to([3.9, -0.2, 0])
        x_name = label("time (s)", size=26).next_to(axes.x_axis, DOWN, buff=0.3)
        y_name = label("force on the table (N)", size=26).next_to(axes, UP, buff=0.25)
        curves = [VMobject(color=F_C, stroke_width=4) for _ in columns]

        def advance(i, seconds):
            x, run, _, _, coils, stroke = columns[i]
            last = len(run["t"]) - 1

            def number(m, al):
                m.set_value(run["force"][int(round(al * last))])
                reads[i].arrange(RIGHT, buff=0.15).move_to([x, 1.55, 0])

            self.add(curves[i])
            self.play(rebuild(mobs[i], lambda al: column(x, run, int(round(al * last)), coils, stroke), rate_func=linear),
                      UpdateFromAlphaFunc(reads[i][0], number, rate_func=linear),
                      UpdateFromAlphaFunc(curves[i], lambda m, al: m.set_points_as_corners(
                          [axes.c2p(t, f) for t, f in zip(run["t"][:max(int(round(al * last)), 1) + 1], run["force"])]),
                          rate_func=linear), run_time=seconds)

        with self.say("Back to the table, this time with a real arm in a simulator. Its hand holds a ball, two "
                      "centimetres in radius. The robot lowers its target, the yellow ring, to where it believes "
                      "the surface is: three centimetres inside the real one.") as tr:
            self.play(FadeIn(table), *[FadeIn(m) for m in mobs], *[FadeIn(h) for h in heads], run_time=1.4)
            mid, y0 = (columns[0][0] + columns[1][0]) / 2, y_of(STIFF["hand"][0])
            ball_tag = label(f"ball, {100 * BALL:.0f} cm", size=28, color=INK).move_to([mid, y0 + 0.25, 0])
            ring_tag = label("target", size=28, color=X_C).move_to([mid, y0 - 0.25, 0])
            self.wait(max(0.1, tr.get_remaining_duration() - 13.0))
            self.play(FadeIn(ball_tag), *[Indicate(m[0], color=INK, scale_factor=1.12) for m in mobs], run_time=1.4)
            self.wait(max(0.1, tr.get_remaining_duration() - 8.5))
            self.play(FadeIn(ring_tag), *[Indicate(m[1], color=X_C, scale_factor=1.15) for m in mobs], run_time=1.4)
            self.wait(max(0.1, tr.get_remaining_duration() - 4.6))
            self.play(Create(believed), run_time=1.4)
            self.play(Indicate(believed, color=INK, scale_factor=1.0), run_time=1.0)
            self.play(FadeIn(axes), FadeIn(x_name), FadeIn(y_name), *[FadeIn(rd) for rd in reads],
                      FadeOut(ball_tag), FadeOut(ring_tag), run_time=1.2)
        tags = [label("stiff", size=28, color=INK), label("soft", size=28, color=INK)]
        with self.say("On the left, a stiff position controller, like the one from part six. The hand stops at "
                      "the table, the target keeps going, and the force climbs to more than eighty newtons.") as tr:
            self.play(Indicate(heads[0], color=EMPH, scale_factor=1.08), run_time=1.2)
            self.wait(max(0.1, tr.get_remaining_duration() - 6.6))
            advance(0, 5.0)
            tags[0].next_to(curves[0].get_end(), DOWN, buff=0.2).shift(0.5 * LEFT)
            self.play(FadeIn(tags[0]), Indicate(reads[0], color=INK, scale_factor=1.2), run_time=1.0)
        with self.say("On the right, the soft spring. The same table, the same mistake, and the force settles at "
                      "nine newtons: the stiffness, times three centimetres.") as tr:
            self.play(Indicate(heads[1], color=EMPH, scale_factor=1.08), run_time=1.2)
            self.wait(max(0.1, tr.get_remaining_duration() - 7.8))
            advance(1, 5.0)
            tags[1].next_to(curves[1].get_end(), UP, buff=0.2).shift(0.5 * LEFT)
            self.play(FadeIn(tags[1]), Indicate(reads[1], color=INK, scale_factor=1.2), run_time=1.0)
        moral = T("force  =  stiffness × error", size=34, color=EMPH).move_to([3.9, -3.1, 0])
        with self.say("A stiff hand turns every error in what the robot believes about the world into force. A "
                      "soft hand forgives. And the stiffness can be chosen separately for each direction: firm "
                      "along the table, gentle against it.") as tr:
            self.play(FadeOut(x_name), run_time=0.3)
            self.play(Write(moral), run_time=1.6)
            self.wait(max(0.1, tr.get_remaining_duration() - 9.2))                      # "... into force"
            self.play(Indicate(reads[0], color=INK, scale_factor=1.2), run_time=1.2)
            self.play(Indicate(reads[1], color=INK, scale_factor=1.2), run_time=1.2)    # "A soft hand forgives"
            sideways = VGroup(*[Arrow([x - 1.1, -0.45, 0], [x + 1.1, -0.45, 0], buff=0, color=EMPH, stroke_width=5,
                                      tip_length=0.22).add_tip(at_start=True, tip_length=0.22) for x in [-1.6]])
            firm = label("firm along the table", size=28, color=EMPH).next_to(sideways, UP, buff=0.12)
            self.wait(max(0.1, tr.get_remaining_duration() - 4.6))                      # "for each direction"
            self.play(FadeIn(sideways), run_time=0.8)
            self.wait(max(0.1, tr.get_remaining_duration() - 2.6))                      # "firm along the table"
            self.play(FadeIn(firm), run_time=0.8)
            self.wait(max(0.1, tr.get_remaining_duration()))
        self.wait(0.8)
        end_act(self)

    # ------------------------------------------------------------------------------------- act 4: the spare joint
    def spare(self):
        S, o = 6.0, np.array([-3.6, -3.0, 0])
        view = rotz(np.deg2rad(-30))                       # turn the arm a little, so that its sideways motion shows

        def arm(k):
            pts = S * SWING[k] @ view.T
            links = path3d(pts, color=LINK_C, stroke_width=9)
            joints = VGroup(*[Circle(radius=0.12).set_fill(BG_C, 1).set_stroke(Q_C, 4).move_to(proj(p)) for p in pts[[1, 3, 4, 5, 7]]])
            trail = path3d(S * SWING[:max(k, 1) + 1, 4] @ view.T, color=Q_C, stroke_width=3)
            hand = Dot(proj(pts[-1]), radius=0.15, color=X_C)
            return VGroup(trail, links, joints, hand).shift(o)

        floor = ring3d([0, 0, 1], radius=0.9, color=FAINT, stroke_width=3).shift(o)
        robot = arm(0)
        hand_at = robot[3].get_center()
        elbow_at = robot[2][2].get_center()
        hand_tag = label("hand", size=28, color=X_C).next_to(hand_at, DOWN, buff=0.25)
        elbow_tag = label("elbow", size=28, color=Q_C).next_to(elbow_at, LEFT, buff=0.3)
        counts = VGroup(VGroup(T("pose of the hand", size=34), T("6 numbers", size=34, color=X_C)),
                        VGroup(T("joints of this arm", size=34), T(f"{MODEL.nu - 1}", size=34, color=Q_C)))
        for c in counts:
            c.arrange(RIGHT, buff=0.5)
        counts.arrange(DOWN, buff=0.4, aligned_edge=LEFT).move_to([3.2, 1.9, 0])
        spare = T("one to spare", size=36, color=EMPH).next_to(counts, DOWN, buff=0.5)
        with self.say("One more thing. The pose of the hand is six numbers, and this arm has seven joints. One is "
                      "to spare.") as tr:
            self.play(FadeIn(floor), FadeIn(robot), FadeIn(hand_tag), FadeIn(elbow_tag), run_time=1.4)
            self.play(FadeIn(counts[0]), run_time=1.0)
            self.play(FadeIn(counts[1]), run_time=1.0)
            self.wait(max(0.1, tr.get_remaining_duration() - 1.3))
            self.play(Write(spare), run_time=1.2)

        law = MathTex(r"\tau", "=", r"J^{\top} F", "+", "N", r"\,\tau_{0}", font_size=50).move_to([3.2, -0.9, 0])
        law[0].set_color(F_C)
        law_tags = VGroup(T("hold the hand", size=28, color=MUTED), T("swing the elbow", size=28, color=MUTED))
        law_tags[0].move_to([law[2].get_x() - 0.6, law.get_bottom()[1] - 0.5, 0], aligned_edge=UP)   # 0.34 from the next tag
        law_tags[1].move_to([law[4:].get_x() + 0.6, law.get_bottom()[1] - 0.5, 0], aligned_edge=UP)   # ends at x = 6.51
        result = T(f"hand moves {1000 * HAND_DRIFT:.0f} mm,  elbow {100 * ELBOW_TRAVEL:.0f} cm", size=30, color=EMPH)
        result.move_to([3.2, -2.8, 0])
        last = len(SWING) - 1
        with self.say("So a second controller can ask for something else, here a swinging elbow. Its torques go "
                      "through a filter, the null space projector, which removes whatever would disturb the hand. "
                      "The elbow moves. The hand stays. A robot uses this to keep its elbow clear of obstacles "
                      "while the hand works.") as tr:
            self.play(FadeOut(elbow_tag), Write(law), run_time=1.4)
            self.play(FadeIn(law_tags), run_time=0.8)
            self.play(Indicate(law[4], color=EMPH, scale_factor=1.5), run_time=1.2)
            self.play(rebuild(robot, lambda al: arm(int(round(al * last))), rate_func=linear),
                      run_time=max(6.0, tr.get_remaining_duration() - 0.2))
        self.play(FadeIn(result), run_time=1.0)
        self.wait(3.0)
