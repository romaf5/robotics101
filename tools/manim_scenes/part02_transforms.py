"""Part 2 - rotations and rigid transforms.

Hook: one cup, three sets of coordinates.  Act 1: a frame turning in the plane, with the two columns of its matrix
tracking the two arrows.  Act 2: the third axis, then two quarter turns in both orders.  Act 3: three shorter
descriptions of a rotation (axis and angle, Euler angles and gimbal lock, quaternions and slerp).  Act 4: rotation
and position in one 4x4 matrix, and the chain camera -> gripper -> base that re-expresses the cup frame by frame.

Every number and matrix entry on screen is computed by r101.geometry when the scene renders.  The facts that the
narration states in words are asserted below, so the script cannot drift from the mathematics.
"""
from style import *
from r101.geometry import (rot2, rotx, rotz, exp_so3, log_so3, rpy_to_R, R_to_rpy, quat_from_R, R_from_quat,
                           slerp, make_T, inv_T, transform_points)

QUARTER = np.pi / 2
BOX = (2.0, 1.3, 0.6)                      # edge lengths of the demonstration box: all different, so its pose reads

# ---- Act 2: two quarter turns about the fixed axes, in both orders
R_XZ = rotz(QUARTER) @ rotx(QUARTER)       # about x first, then about z
R_ZX = rotx(QUARTER) @ rotz(QUARTER)       # about z first, then about x
assert not np.allclose(R_XZ, R_ZX)         # "the two matrices are different"

# ---- Act 3: the same rotation as one turn; Euler angles; slerp against blended Euler angles
W_XZ = log_so3(R_XZ)
ANGLE_XZ, AXIS_XZ = np.linalg.norm(W_XZ), W_XZ / np.linalg.norm(W_XZ)
assert np.isclose(np.rad2deg(ANGLE_XZ), 120) and np.allclose(AXIS_XZ, np.ones(3) / np.sqrt(3))  # "120 degrees about this diagonal"

Q_XZ = quat_from_R(R_XZ)                   # the same turn as a quaternion: (cos of half the angle, sin of it times the axis)
assert np.allclose(Q_XZ, np.r_[np.cos(ANGLE_XZ / 2), np.sin(ANGLE_XZ / 2) * AXIS_XZ]) and np.allclose(Q_XZ, 0.5)

RPY_0, RPY_1 = np.zeros(3), np.deg2rad([120.0, 60.0, 120.0])     # roll, pitch, yaw of the two orientations to blend
Q_0, Q_1 = quat_from_R(rpy_to_R(*RPY_0)), quat_from_R(rpy_to_R(*RPY_1))
TS = np.linspace(0, 1, 121)
SLERP = [R_from_quat(slerp(Q_0, Q_1, t)) for t in TS]
EULER = [rpy_to_R(*((1 - t) * RPY_0 + t * RPY_1)) for t in TS]


def turned(Rs):
    """Degrees turned so far along a sequence of orientations (0 at the start)."""
    steps = [np.linalg.norm(log_so3(a.T @ b)) for a, b in zip(Rs, Rs[1:])]
    return np.rad2deg(np.concatenate([[0.0], np.cumsum(steps)]))


TURN_SLERP, TURN_EULER = turned(SLERP), turned(EULER)
assert np.allclose(SLERP[-1], EULER[-1])                                   # both paths end at the same orientation
assert TURN_EULER[-1] > TURN_SLERP[-1] + 20                                # "a longer path"
assert np.ptp(np.diff(TURN_SLERP)) < 1e-6 and np.diff(TURN_EULER).max() > 1.5 * np.diff(TURN_EULER).min()  # "uneven speed"

# ---- Hook and Act 4: a robot with a camera on its gripper, and a cup (metres, base frame: x forward, z up)
T_ROOM_BASE = make_T(np.eye(3), [0.60, 0.50, 0.00])
T_BASE_GRIPPER = make_T(rpy_to_R(0.0, np.deg2rad(135), 0.0), [0.40, 0.00, 0.62])    # gripper pointing forward and down
T_GRIPPER_CAMERA = make_T(rotz(QUARTER), [-0.20, 0.00, 0.00])                        # camera on a bracket above the wrist
T_BASE_CAMERA = T_BASE_GRIPPER @ T_GRIPPER_CAMERA
P_CAMERA = np.array([0.05, -0.04, 0.60])                                             # the cup, as the camera reports it
P_GRIPPER = transform_points(T_GRIPPER_CAMERA, P_CAMERA)[0]
P_BASE = transform_points(T_BASE_GRIPPER, P_GRIPPER)[0]
P_ROOM = transform_points(T_ROOM_BASE, P_BASE)[0]
ARM = np.array([[0, 0, 0], [0, 0, 0.36], [0.10, 0, 0.74], T_BASE_GRIPPER[:3, 3]])    # a sketch of the arm's links
assert np.allclose(transform_points(inv_T(T_BASE_CAMERA), P_BASE)[0], P_CAMERA)

# ---- Act 4: the pose that is packed into a 4x4 matrix (scene units)
R_POSE, P_POSE = rpy_to_R(0.5, -0.4, 0.9), np.array([1.9, 0.6, 2.4])   # steep enough that the dashed line to it
#                                                                         does not run along the world y axis


def vec(p, places=2):
    """A point as on-screen text: (0.05, −0.04, 0.60)."""
    return "(" + ", ".join(f"{v + 0.0:.{places}f}".replace("-", "−") for v in np.round(p, places)) + ")"


def dashed(a, b, color=X_C):
    return DashedLine(a, b, color=color, stroke_width=3, dash_length=0.12)


def cup_shape():
    """A small cup in the task-space colour, centred on ORIGIN."""
    body = Polygon([-0.17, 0.2, 0], [0.17, 0.2, 0], [0.12, -0.2, 0], [-0.12, -0.2, 0])
    body.set_fill(X_C, 0.9).set_stroke(X_C, 2)
    handle = Arc(radius=0.1, start_angle=-PI / 2, angle=PI, color=X_C, stroke_width=4).move_to([0.2, 0.02, 0])
    return VGroup(handle, body)


class Part02(R101Scene):
    def construct(self):
        title_card(self, 2)
        self.hook()
        self.plane()
        self.space()
        self.order()
        self.shorter()
        self.axis_angle()
        self.euler()
        self.quaternion()
        self.pose()
        self.chain()
        end_act(self)                                  # clear first: no word of the takeaway plays over the old stage
        with self.say("A transform is a change of viewpoint, and chaining viewpoints is matrix multiplication.") as tr:
            takeaway(self, "Transforms change viewpoints. To chain them, multiply.", keep=[self.header],
                     hold=max(2.0, tr.duration - 1.2))
        with self.say("Frames and transforms are how a robot models where things are. In the next part, we chain "
                      "them along an arm."):
            loop_outro(self, 2)

    # ------------------------------------------------------------------------------------- the robot, drawn in 3-D
    def robot(self, origin, s, T_base=np.eye(4)):
        """The arm sketch, the table and the cup, and a function `at(p)` from base-frame metres to the screen."""
        def at(p):
            return origin + s * proj(transform_points(T_base, p)[0])

        links = VGroup(*[Line(at(a), at(b), color=LINK_C, stroke_width=9).set_cap_style(CapStyleType.ROUND)
                         for a, b in zip(ARM[:-1], ARM[1:])])
        bracket = Line(at(ARM[-1]), at(T_BASE_CAMERA[:3, 3]), color=LINK_C, stroke_width=5)
        joints = VGroup(*[Circle(radius=0.11).set_fill(BG_C, 1).set_stroke(Q_C, 4).move_to(at(a)) for a in ARM[:-1]])
        top = P_BASE - [0, 0, 0.05]                    # the table top, just under the cup
        table = Polygon(*[at(top + d) for d in ([-0.16, -0.22, 0], [0.16, -0.22, 0], [0.16, 0.22, 0], [-0.16, 0.22, 0])])
        table.set_fill(FAINT, 0.5).set_stroke(MUTED, 2)
        cup = cup_shape().move_to(at(P_BASE))
        g = VGroup(table, bracket, links, joints, cup)
        g.cup, g.at = cup, at
        return g

    def frame_at(self, at, T, s, name, offset, length=0.17):
        """A triad for the frame with pose `T` (base frame), drawn with the robot's `at`, and its name at the
        screen `offset` from the frame's origin (chosen by hand per frame, to keep clear of the arm)."""
        tri = triad(T[:3, :3], length=s * length).shift(at(T[:3, 3]))
        tag = label(name, size=26, color=INK).move_to(at(T[:3, 3]) + np.array([*offset, 0.0]))
        return VGroup(tri, tag)

    # ------------------------------------------------------------------------------------- hook
    def hook(self):
        s, origin = 3.7, np.array([-6.3, -2.9, 0])
        rob = self.robot(origin + s * proj(T_ROOM_BASE[:3, 3]), s)
        T_room = inv_T(T_ROOM_BASE)                                    # the room frame, seen from the base
        frames = [self.frame_at(rob.at, T, s, name, where, length=0.2) for T, name, where in
                  [(T_room, "room", (0.3, -0.35)), (np.eye(4), "base", (0, -0.35)), (T_BASE_CAMERA, "camera", (-0.8, 0.42))]]
        # "room" sits 0.3 right of its frame: under the frame, its box reached x = -6.8, outside the safe area
        rays = [dashed(rob.at(T[:3, 3]), rob.cup.get_center()) for T in (T_room, np.eye(4), T_BASE_CAMERA)]
        rows = VGroup(*[VGroup(T(name, size=30, color=MUTED), T(vec(p), size=38, color=X_C)).arrange(DOWN, buff=0.12)
                        for name, p in [("measured from the room", P_ROOM), ("measured from the base", P_BASE),
                                        ("measured from the camera", P_CAMERA)]])
        rows.arrange(DOWN, buff=0.5).move_to([3.7, -0.5, 0])
        with self.say("A robot is looking at a cup on a table. Measured from the corner of the room, the cup is at "
                      "these three numbers. Measured from the robot's base, it is at these. And the camera on the "
                      "robot's wrist reports these.") as tr:
            self.play(FadeIn(rob), run_time=1.5)
            self.play(Indicate(rob.cup, color=X_C, scale_factor=1.5), run_time=1)
            for k, pause in enumerate([0.6, 0.4, 0.2]):
                self.play(FadeIn(frames[k]), Create(rays[k]), run_time=1.2)
                self.play(FadeIn(rows[k], shift=0.2 * UP), run_time=0.8)
                self.wait(pause)
        question = fit(T("Which numbers are the cup?", size=40, color=LIT_C), 5.6).next_to(rows, UP, buff=0.6)
        boxes = VGroup(*[SurroundingRectangle(f[1], color=EMPH, buff=0.1, stroke_width=3) for f in frames])
        with self.say("Three different answers, and every one of them is correct. So which numbers are the cup? "
                      "None of them, until you say which frame they are measured in. This lesson is about frames, "
                      "and how to move numbers from one to another.") as tr:
            self.play(LaggedStart(*[Indicate(r[1], color=INK, scale_factor=1.12) for r in rows], lag_ratio=0.5),
                      run_time=3)
            self.play(Write(question), run_time=1.5)
            self.wait(1.2)
            self.play(Create(boxes), *[r[0].animate.set_color(EMPH) for r in rows], run_time=1.5)
            self.play(LaggedStart(*[Indicate(f[0], color=INK, scale_factor=1.25) for f in frames], lag_ratio=0.4),
                      run_time=max(1.0, tr.get_remaining_duration() - 1.0))
        end_act(self)

    # ------------------------------------------------------------------------------------- act 1: the plane
    def plane(self):
        c, u = np.array([-3.8, -0.4, 0]), 2.1                 # centre of the plane and the length of a unit arrow
        th = ValueTracker(0.0)

        def tip(i, k=1.0):
            return c + k * u * np.append(rot2(th.get_value())[:, i], 0)

        def arrow(i, static=False):
            build = lambda: Arrow(c, tip(i), buff=0, color=AXIS_COLORS[i], stroke_width=7, tip_length=0.28)
            return build() if static else always_redraw(build)

        # the horizontal axis is shorter on the left, where it would cross x = -6.6 (it ends at -6.53)
        world = VGroup(Line(c + 1.3 * u * LEFT, c + 1.45 * u * RIGHT), Line(c + 1.2 * u * DOWN, c + 1.45 * u * UP))
        world.set_stroke(FAINT, 2)
        circle = DashedVMobject(Circle(radius=u, color=FAINT, stroke_width=2).move_to(c), num_dashes=48)
        names = VGroup(*[T(n, size=30, color=col, slant=ITALIC) for n, col in zip("xy", AXIS_COLORS)])
        for i, n in enumerate(names):                         # beside each tip, on the side away from the other arrow
            n.add_updater(lambda m, i=i: m.move_to(tip(i) - (tip(1 - i) - c) * 0.38 / u))
        arc = always_redraw(lambda: Arc(radius=0.7, start_angle=0, angle=th.get_value() or 1e-3, arc_center=c,
                                        color=INK, stroke_width=3))
        theta = MathTex(r"\theta", font_size=40)
        theta.add_updater(lambda m: m.move_to(c + 1.0 * np.array([np.cos(th.get_value() / 2),
                                                                   np.sin(th.get_value() / 2), 0])))
        readout = VGroup(MathTex(r"\theta =", font_size=48), Integer(0, unit=r"^\circ", font_size=48))
        readout.arrange(RIGHT, buff=0.2).move_to([4.0, 2.6, 0])

        M = num_matrix(rot2(0), places=2, size=50, colors=AXIS_COLORS[:2], cell=(1.9, 1.0)).move_to([4.2, 1.0, 0])
        lhs = MathTex("R", "=", font_size=56).next_to(M, LEFT, buff=0.3)

        static = [arrow(0, static=True), arrow(1, static=True)]
        with self.say("Start flat, in the plane. A frame is two arrows at right angles: x in red, y in green. "
                      "Now turn the frame by some angle, theta.") as tr:
            self.play(Create(world), Create(circle), run_time=1.2)
            self.play(GrowArrow(static[0]), GrowArrow(static[1]), run_time=1.2)
            self.remove(*static)
            xa, ya = arrow(0), arrow(1)
            self.add(xa, ya, names)
            self.play(FadeIn(names), FadeIn(readout), run_time=0.8)
            # Updaters that rewrite a number go on after the fade-in: an animation must not find its mobject's
            # digits replaced under it.
            readout[1].add_updater(lambda m: m.set_value(np.rad2deg(th.get_value())).next_to(readout[0], RIGHT, buff=0.2))
            self.wait(max(0.1, tr.get_remaining_duration() - 3.4))
            self.add(arc, theta)                               # the angle mark appears as the turn begins
            self.play(th.animate.set_value(np.deg2rad(35)), run_time=3)

        R = rot2(th.get_value())
        drops, tags = [], []
        for i, side in enumerate([RIGHT, UP]):
            p = tip(i)
            drops.append(VGroup(dashed(p, [p[0], c[1], 0], AXIS_COLORS[i]), dashed(p, [c[0], p[1], 0], AXIS_COLORS[i])))
            tags.append(T(vec(R[:, i]), size=30, color=AXIS_COLORS[i]).next_to(p, side, buff=0.45))
        tags[1].shift(0.25 * LEFT)                             # clear of the vertical axis line, and of x = -6.6
        M.set_values(R)
        with self.say("Look at where the tip of the red arrow landed, and write its coordinates down as a column. "
                      "Then do the same for the green arrow.") as tr:
            self.play(Create(drops[0]), FadeIn(tags[0]), run_time=1.5)
            self.play(TransformFromCopy(tags[0], M.columns[0]), run_time=1.8)
            self.wait(max(0.1, tr.get_remaining_duration() - 3.6))
            self.play(Create(drops[1]), FadeIn(tags[1]), run_time=1.3)
            self.play(TransformFromCopy(tags[1], M.columns[1]), run_time=1.8)

        rule = fit(T("The columns of a rotation matrix are where the axes land.", size=36, color=EMPH), 12.5)
        rule.move_to([0, -3.2, 0])
        with self.say("Those two columns, side by side, are the rotation matrix. There is nothing else in it: the "
                      "columns of a rotation matrix are where the axes land.") as tr:
            self.play(Create(M.brackets), Write(lhs), run_time=1.5)
            self.wait(max(0.1, tr.get_remaining_duration() - 5.5))
            self.play(Write(rule), run_time=2)
            self.play(Indicate(M.columns[0], color=AXIS_COLORS[0]), Indicate(tags[0], color=AXIS_COLORS[0]), run_time=1.2)
            # the green tag grows less, so that it keeps clear of the vertical axis line and of x = -6.6
            self.play(Indicate(M.columns[1], color=AXIS_COLORS[1]), Indicate(tags[1], color=AXIS_COLORS[1], scale_factor=1.1),
                      run_time=1.2)

        sym = Matrix([[r"\cos\theta", r"-\sin\theta"], [r"\sin\theta", r"\cos\theta"]], h_buff=2.3,
                     element_to_mobject_config={"font_size": 44}).set_column_colors(*AXIS_COLORS[:2])
        sym.scale_to_fit_width(4.4).next_to(M, DOWN, buff=0.55)
        eq = MathTex("=", font_size=56).next_to(sym, LEFT, buff=0.3)
        live = VGroup(*M.columns)
        with self.say("Keep turning, and the numbers follow the arrows. The first column is always cosine theta, "
                      "sine theta. The second is minus sine theta, cosine theta.") as tr:
            self.play(FadeOut(VGroup(*drops, *tags)), run_time=0.5)
            self.add(live)                                     # an updater only runs on a mobject that is in the scene
            live.add_updater(lambda m: M.set_values(rot2(th.get_value())))
            self.play(th.animate.set_value(np.deg2rad(125)), run_time=2.5)
            self.play(th.animate.set_value(np.deg2rad(-40)), FadeIn(sym), FadeIn(eq), run_time=3)
            self.play(Indicate(sym.get_columns()[0], color=AXIS_COLORS[0]), th.animate.set_value(np.deg2rad(20)), run_time=2)
            self.play(Indicate(sym.get_columns()[1], color=AXIS_COLORS[1]), th.animate.set_value(np.deg2rad(50)),
                      run_time=max(1.5, tr.get_remaining_duration()))

        a, b = 1.2, 0.5                                        # the point's coordinates in the turning frame
        leg1 = always_redraw(lambda: Line(c, tip(0, a), color=AXIS_COLORS[0], stroke_width=5))
        leg2 = always_redraw(lambda: Line(tip(0, a), tip(0, a) + tip(1, b) - c, color=AXIS_COLORS[1], stroke_width=5))
        dot = always_redraw(lambda: Dot(tip(0, a) + tip(1, b) - c, radius=0.11, color=X_C))
        ab = num_matrix([[a], [b]], places=1, size=44)
        out = num_matrix([[0], [0]], places=2, size=44, colors=[X_C])
        product = VGroup(MathTex("R", font_size=56), ab, MathTex("=", font_size=56), out).arrange(RIGHT, buff=0.3)
        product.move_to([0, -1.35, 0]).align_to(M.brackets, RIGHT)        # right edges in line: both end at x = 6.1
        point = lambda: (rot2(th.get_value()) @ [a, b])[:, None]
        steps = VGroup(T(f"{a:.1f} × red", size=28, color=AXIS_COLORS[0]), T("then", size=28, color=MUTED),
                       T(f"{b:.1f} × green", size=28, color=AXIS_COLORS[1])).arrange(RIGHT, buff=0.25)
        steps.next_to(product, DOWN, buff=0.3)
        with self.say("Any other point rides along with the frame. Step along the red arrow, then along the green "
                      "one: that is the matrix, times the point's coordinates.") as tr:
            self.play(FadeOut(sym), FadeOut(eq), FadeOut(rule), run_time=0.6)
            self.add(leg1, leg2, dot)
            self.play(FadeIn(dot, scale=2), run_time=0.8)
            self.play(th.animate.set_value(np.deg2rad(95)), run_time=2.2)
            out.set_values(point())
            self.play(FadeIn(steps), FadeIn(product), run_time=1)
            out.add_updater(lambda m: m.set_values(point()))
            self.play(th.animate.set_value(np.deg2rad(15)), run_time=2.5)
            self.play(th.animate.set_value(np.deg2rad(60)), run_time=max(1.0, tr.get_remaining_duration()))
        end_act(self)

    # ------------------------------------------------------------------------------------- act 2: three dimensions
    def space(self):
        o, L = np.array([-3.6, -1.0, 0]), 2.3
        world = triad(np.eye(3), length=L).shift(o).set_opacity(0.25)
        body = lambda R: triad(R, length=L, labels=True, stroke_width=7).shift(o)
        tri = body(np.eye(3))
        M = num_matrix(np.eye(3), places=2, size=42, colors=AXIS_COLORS, cell=(1.6, 0.9)).move_to([4.0, 0.2, 0])   # reaches x = 6.4
        lhs = MathTex("R", "=", font_size=56).next_to(M, LEFT, buff=0.3)
        R_a, R_b = rotz(np.deg2rad(40)) @ rotx(np.deg2rad(30)), rpy_to_R(-0.7, 0.5, -1.0)

        def turn(R0, R1, **kw):
            w = log_so3(R0.T @ R1)
            return [rebuild(tri, lambda al: body(R0 @ exp_so3(al * w)), **kw),
                    UpdateFromAlphaFunc(M, lambda m, al: m.set_values(R0 @ exp_so3(al * w)), **kw)]

        with self.say("In three dimensions a frame gets a third arrow, z in blue, and the matrix gets a third "
                      "column. The rule is the same: each column is where one axis lands.") as tr:
            self.play(FadeIn(world), LaggedStart(*[GrowArrow(a) for a in tri.axes], lag_ratio=0.3),
                      FadeIn(tri.labels), run_time=1.8)
            self.play(FadeIn(M), Write(lhs), run_time=1.2)
            self.play(*turn(np.eye(3), R_a), run_time=3)
            self.play(*turn(R_a, R_b), run_time=3)
            for i in range(3):
                self.play(Indicate(M.columns[i], color=AXIS_COLORS[i]), Indicate(tri.axes[i], color=AXIS_COLORS[i]),
                          run_time=max(0.8, tr.get_remaining_duration() / (3 - i)))
        end_act(self)

    def order(self):
        stations = [np.array([-3.9, 0.55, 0]), np.array([2.9, 0.55, 0])]
        orders = [("x", "z"), ("z", "x")]
        rot, axis_of = {"x": rotx, "z": rotz}, {"x": 0, "z": 2}
        finals = [R_XZ, R_ZX]

        def body(o, R):
            return VGroup(box3d(R, size=BOX).shift(o), triad(R, length=1.3).shift(o))

        worlds = [triad(np.eye(3), length=1.5, labels=True).shift(o) for o in stations]
        for w in worlds:
            w.axes.set_opacity(0.3)
        bodies = [body(o, np.eye(3)) for o in stations]
        captions = []
        for o, (first, second) in zip(stations, orders):
            cap = VGroup(T(f"about {first},", size=34, color=AXIS_COLORS[axis_of[first]]),
                         T(f"then about {second}", size=34, color=AXIS_COLORS[axis_of[second]])).arrange(RIGHT, buff=0.2)
            captions.append(cap.move_to([o[0] + 0.3, 2.8, 0]))

        def quarter_turns(k):
            """Animate station k: its first quarter turn, then its second, each with the ring it turns along."""
            o, (first, second) = stations[k], orders[k]
            for step, name in enumerate([first, second]):
                e = np.eye(3)[axis_of[name]]
                ring = ring3d(e, radius=1.25, color=AXIS_COLORS[axis_of[name]], stroke_width=2).shift(o)
                R_of = ((lambda al, f=rot[first]: f(al * QUARTER)) if step == 0 else
                        (lambda al, f=rot[first], g=rot[second]: g(al * QUARTER) @ f(QUARTER)))   # world axes: on the left
                self.play(FadeIn(ring), FadeIn(captions[k][step]),
                          worlds[k].axes[axis_of[name]].animate.set_opacity(1), run_time=0.6)
                self.play(rebuild(bodies[k], lambda al: body(o, R_of(al))), run_time=1.9)
                self.play(FadeOut(ring), worlds[k].axes[axis_of[name]].animate.set_opacity(0.3), run_time=0.4)

        with self.say("But something new happens here. Take a box and give it two quarter turns: first about the "
                      "x axis, then about the z axis.") as tr:
            self.play(FadeIn(worlds[0]), FadeIn(bodies[0]), run_time=1.2)
            self.wait(max(0.1, tr.get_remaining_duration() - 6.2))
            quarter_turns(0)
        with self.say("Take a second box, and make the same two turns in the opposite order: first about z, then "
                      "about x.") as tr:
            self.play(FadeIn(worlds[1]), FadeIn(bodies[1]), run_time=1.0)
            self.wait(max(0.1, tr.get_remaining_duration() - 6.0))
            quarter_turns(1)
        mats = [num_matrix(R, places=0, size=34, colors=AXIS_COLORS, cell=(0.85, 0.55)).move_to([o[0] + 0.3, -2.45, 0])
                for o, R in zip(stations, finals)]
        neq = MathTex(r"\neq", font_size=72, color=EMPH).move_to((mats[0].get_center() + mats[1].get_center()) / 2)
        with self.say("The two boxes end up in different poses, and the two matrices are different. In three "
                      "dimensions, the order of rotations matters.") as tr:
            self.play(Indicate(bodies[0], scale_factor=1.08, color=INK), Indicate(bodies[1], scale_factor=1.08, color=INK),
                      run_time=1.5)
            self.play(FadeIn(mats[0], shift=0.1 * UP), FadeIn(mats[1], shift=0.1 * UP), run_time=1.2)   # bottom >= -3.46
            self.play(Write(neq), run_time=0.8)
            self.wait(max(0.1, tr.get_remaining_duration() - 0.3))
        end_act(self)

    # ------------------------------------------------------------------------------------- act 3: shorter descriptions
    def shorter(self):
        R = R_XZ
        counts = [("rotation matrix", R.size), ("axis and angle", len(log_so3(R))), ("Euler angles", len(R_to_rpy(R))),
                  ("quaternion", len(quat_from_R(R)))]
        rows = VGroup(*[VGroup(T(name, size=40), T(f"{n} numbers", size=40, color=EMPH if n < 9 else MUTED))
                        for name, n in counts])
        for r in rows:
            r[0].move_to([-0.4, 0, 0], aligned_edge=RIGHT)
            r[1].move_to([0.4, 0, 0], aligned_edge=LEFT)
        rows.arrange(DOWN, buff=0.55, center=False).move_to(ORIGIN)
        for r in rows:                                          # arrange() centres each row: restore the two columns
            r.shift((-0.4 - r[0].get_right()[0]) * RIGHT)
        with self.say("A matrix spends nine numbers on something that has only three degrees of freedom. So robots "
                      "use shorter descriptions too, and each has a catch.") as tr:
            self.play(FadeIn(rows[0]), run_time=1)
            self.play(Indicate(rows[0][1], color=INK), run_time=1.5)
            self.wait(max(0.1, tr.get_remaining_duration() - 5.0))
            self.play(LaggedStart(*[FadeIn(r, shift=0.3 * UP) for r in rows[1:]], lag_ratio=0.5), run_time=3)
        end_act(self)

    def axis_angle(self):
        o = np.array([-3.4, -0.9, 0])
        title = T("axis and angle", size=40).move_to([3.6, 2.6, 0])
        world = triad(np.eye(3), length=1.7).shift(o).set_opacity(0.3)
        body = lambda R: VGroup(box3d(R, size=BOX).shift(o), triad(R, length=1.5).shift(o))
        box = body(np.eye(3))
        ghost = box3d(R_XZ, size=BOX, color=FAINT, stroke_width=2).shift(o)
        ghost_tag = label("after the two quarter turns", size=26).next_to(ghost, DOWN, buff=0.35)
        tipp = o + proj(2.5 * AXIS_XZ)
        axis = Arrow(o, tipp, buff=0, color=EMPH, stroke_width=6, tip_length=0.28)
        ring = ring3d(AXIS_XZ, radius=0.45, p=1.9 * AXIS_XZ, color=EMPH, stroke_width=3).shift(o)

        angle = VGroup(T("angle", size=34, color=MUTED), Integer(0, unit=r"^\circ", font_size=52))
        angle.arrange(RIGHT, buff=0.4).move_to([3.6, 1.3, 0])
        axis_row = VGroup(T("axis", size=34, color=MUTED), T(vec(AXIS_XZ), size=36)).arrange(RIGHT, buff=0.4)
        axis_row.move_to([3.6, 0.2, 0])
        vector = VGroup(T("one arrow:  angle × axis", size=32, color=EMPH),
                        T(vec(W_XZ) + "  radians", size=36, color=EMPH)).arrange(DOWN, buff=0.25).move_to([3.6, -1.6, 0])
        with self.say("The first: any rotation at all is a single turn about a single axis. The two quarter turns "
                      "from a moment ago are the same as one turn of a hundred and twenty degrees about this "
                      "diagonal. One arrow holds it: its direction is the axis, and its length is the angle.") as tr:
            self.play(FadeIn(title), FadeIn(world), FadeIn(box), run_time=1.2)
            self.play(FadeIn(ghost), FadeIn(ghost_tag), run_time=1.2)
            self.play(GrowArrow(axis), Create(ring), FadeIn(axis_row), run_time=1.8)
            self.play(FadeIn(angle), run_time=0.6)
            self.play(rebuild(box, lambda al: body(exp_so3(al * W_XZ))),
                      UpdateFromAlphaFunc(angle[1], lambda m, al: m.set_value(np.rad2deg(al * ANGLE_XZ))
                                          .next_to(angle[0], RIGHT, buff=0.4)), run_time=5.5)
            self.wait(max(0.1, tr.get_remaining_duration() - 4.5))
            self.play(FadeIn(vector, shift=0.2 * UP), run_time=1.2)
            self.play(Indicate(axis, color=INK, scale_factor=1.1), run_time=1.5)
        end_act(self)

    def euler(self):
        o = np.array([-3.3, -0.4, 0])
        title = T("Euler angles", size=40).move_to([3.9, 2.6, 0])
        roll, pitch, yaw = ValueTracker(0.0), ValueTracker(0.0), ValueTracker(0.0)
        radii = {"yaw": 2.35, "pitch": 2.0, "roll": 1.65}
        color = {"yaw": AXIS_COLORS[2], "pitch": AXIS_COLORS[1], "roll": AXIS_COLORS[0]}

        def ring_axes():
            """The three axes the angles turn about, read off the columns of the partial products."""
            Rz, Rzy = rotz(yaw.get_value()), rpy_to_R(0.0, pitch.get_value(), yaw.get_value())
            return {"yaw": np.eye(3)[2], "pitch": Rz[:, 1], "roll": Rzy[:, 0]}

        def rig():
            axes = ring_axes()
            R = rpy_to_R(roll.get_value(), pitch.get_value(), yaw.get_value())
            rings = VGroup(*[ring3d(axes[k], radius=radii[k], color=color[k], stroke_width=4) for k in radii])
            return VGroup(rings, box3d(R, size=(1.5, 1.0, 0.45)), triad(R, length=1.2)).shift(o)

        rigm = always_redraw(rig)
        rows = VGroup()
        for k, (name, tracker) in enumerate([("yaw", yaw), ("pitch", pitch), ("roll", roll)]):
            word = T(name, size=36, color=color[name]).move_to([3.7, 1.5 - 0.85 * k, 0], aligned_edge=RIGHT)
            number = Integer(0, unit=r"^\circ", font_size=50, color=color[name]).next_to(word, RIGHT, buff=0.4)
            row = VGroup(word, number)
            row.tracker = tracker
            rows.add(row)

        def wiggle(tracker, amount, run_time):
            centre = tracker.get_value()
            self.play(tracker.animate.set_value(centre + amount), run_time=run_time / 2)
            self.play(tracker.animate.set_value(centre), run_time=run_time / 2)

        with self.say("The second: three angles, called yaw, pitch and roll, each with its own ring to turn about. "
                      "They are easy to read. Now pitch up to ninety degrees.") as tr:
            self.add(rigm)
            self.play(FadeIn(title), FadeIn(rows), run_time=1.2)
            for row in rows:
                row[1].add_updater(lambda m, r=row: m.set_value(np.rad2deg(r.tracker.get_value()))
                                   .next_to(r[0], RIGHT, buff=0.4))
            wiggle(yaw, np.deg2rad(40), 1.7)
            wiggle(pitch, np.deg2rad(35), 1.7)
            wiggle(roll, np.deg2rad(40), 1.7)
            self.wait(max(0.1, tr.get_remaining_duration() - 2.6))
            self.play(pitch.animate.set_value(QUARTER), run_time=3)

        lock = T("gimbal lock", size=44, color=EMPH).move_to([3.9, -2.3, 0])
        same = label("roll and yaw: the same axis", size=28, color=INK).next_to(lock, UP, buff=0.3)
        axes = ring_axes()
        assert np.allclose(np.cross(axes["roll"], axes["yaw"]), 0)          # the two rings now share one axis
        flash = VGroup(*[ring3d(axes[k], radius=radii[k], color=INK, stroke_width=8).shift(o) for k in ("yaw", "roll")])
        line = dashed(o + proj([0, 0, -2.3]), o + proj([0, 0, 2.9]), INK)
        with self.say("The roll ring has tipped over onto the yaw ring. Roll and yaw now turn the frame about the "
                      "same line. Three angles, but only two different ways to turn. This is gimbal lock.") as tr:
            self.play(ShowPassingFlash(flash, time_width=0.6), run_time=2)
            self.play(Create(line), FadeIn(same), run_time=1)
            wiggle(roll, np.deg2rad(40), 2.2)
            wiggle(yaw, np.deg2rad(-40), 2.2)
            self.wait(max(0.1, tr.get_remaining_duration() - 2.0))
            self.play(Write(lock), run_time=1.2)
        end_act(self)

    def quaternion(self):
        # ---- what the four numbers are: the turn from the axis-and-angle act, written as a quaternion
        o = np.array([-3.4, -0.9, 0])
        title = T("quaternion", size=40).move_to([3.6, 2.6, 0])
        world = triad(np.eye(3), length=1.7).shift(o).set_opacity(0.3)
        box = VGroup(box3d(R_XZ, size=BOX).shift(o), triad(R_XZ, length=1.5).shift(o))
        axis = Arrow(o, o + proj(2.5 * AXIS_XZ), buff=0, color=EMPH, stroke_width=6, tip_length=0.28)
        angle_row = VGroup(T("angle", size=34, color=MUTED), T(f"{np.rad2deg(ANGLE_XZ):.0f}°", size=38)).arrange(RIGHT, buff=0.4)
        axis_row = VGroup(T("axis", size=34, color=MUTED), T(vec(AXIS_XZ), size=36)).arrange(RIGHT, buff=0.4)
        angle_row.move_to([3.6, 1.6, 0])
        axis_row.move_to([3.6, 0.9, 0])
        # x 0.9..6.3, and at most 6.51 while its Indicate enlarges it
        q = VGroup(*[T(f"{v:.2f}", size=46) for v in Q_XZ]).arrange(RIGHT, buff=0.35).move_to([3.6, -1.0, 0])
        cos_brace, sin_brace = Brace(q[0], UP, buff=0.15, color=MUTED), Brace(q[1:], DOWN, buff=0.15, color=MUTED)
        cos_tag = label("cos(angle / 2)", size=28, color=INK).next_to(cos_brace, UP, buff=0.12)
        sin_tag = label("sin(angle / 2) × axis", size=28, color=INK).next_to(sin_brace, DOWN, buff=0.12)
        with self.say("The third: a quaternion, four numbers that encode the axis and the angle.") as tr:
            self.play(FadeIn(title), FadeIn(world), FadeIn(box), GrowArrow(axis), FadeIn(angle_row), FadeIn(axis_row),
                      run_time=1.2)
            self.play(TransformFromCopy(angle_row[1], q[0]), GrowFromCenter(cos_brace), FadeIn(cos_tag), run_time=1.3)
            self.play(TransformFromCopy(axis_row[1], q[1:]), GrowFromCenter(sin_brace), FadeIn(sin_tag), run_time=1.3)
            self.play(Indicate(q, color=EMPH, scale_factor=1.08), run_time=max(0.8, tr.get_remaining_duration()))
        end_act(self)

        # ---- what they are good for: blending two orientations
        stations = [np.array([-3.9, 0.1, 0]), np.array([2.9, 0.1, 0])]
        paths, turns = [SLERP, EULER], [TURN_SLERP, TURN_EULER]
        titles = [T("slerp: the quaternion path", size=34), T("Euler angles, blended", size=34)]
        for t, st in zip(titles, stations):
            t.move_to([st[0] + 0.3, 2.75, 0])
        L = 1.6

        def body(k, i):
            """Station k at step i of its path: the box, its frame, and the trail of the tip of its x axis."""
            R, st = paths[k][i], stations[k]
            trail = path3d([L * Rj[:, 0] for Rj in paths[k][:max(i, 1) + 1]], color=AXIS_COLORS[0], stroke_width=3)
            return VGroup(box3d(R, size=BOX), triad(R, length=L), trail).shift(st)

        bodies = [body(k, 0) for k in range(2)]
        ghosts = []
        for k in range(2):                                     # the pose to reach, named at its own lowest corner
            ghost = box3d(paths[k][-1], size=BOX, color=FAINT, stroke_width=2)
            corner = min((proj(c) for c in ghost.corners), key=lambda q: q[1]) + stations[k]
            tag = label("target", size=26).next_to(corner, DOWN, buff=0.4)
            leader = Line(tag.get_top() + 0.06 * UP, corner + 0.06 * DOWN, color=MUTED, stroke_width=2)
            ghosts.append(VGroup(ghost.shift(stations[k]), tag, leader))
        counters = []
        for k, st in enumerate(stations):
            row = VGroup(T("turned", size=32, color=MUTED), Integer(0, unit=r"^\circ", font_size=50)).arrange(RIGHT, buff=0.35)
            counters.append(row.move_to([st[0] + 0.3, -2.9, 0]))

        def run(k, run_time):
            last = len(TS) - 1
            self.play(rebuild(bodies[k], lambda al: body(k, int(round(al * last))), rate_func=linear),
                      UpdateFromAlphaFunc(counters[k][1], lambda m, al: m.set_value(turns[k][int(round(al * last))])
                                          .next_to(counters[k][0], RIGHT, buff=0.35), rate_func=linear),
                      run_time=run_time)

        with self.say("Its strength is blending two orientations. The quaternion path, called slerp, turns "
                      "steadily along the shortest route. Blend Euler angles instead, and the frame wanders: a "
                      "longer path, at an uneven speed.") as tr:
            # ghosts first, so they lie under the bodies: a body that has arrived stays drawn on top of its ghost
            self.play(*[FadeIn(m) for m in (*ghosts, *bodies, *titles, *counters)], run_time=1.0)
            self.play(Indicate(ghosts[0], color=INK, scale_factor=1.06), Indicate(ghosts[1], color=INK, scale_factor=1.06),
                      run_time=1.2)
            self.wait(max(0.1, tr.get_remaining_duration() - 9.8))
            run(0, 4.3)
            run(1, 4.3)
            self.play(Indicate(counters[1][1], color=EMPH, scale_factor=1.3), run_time=1.2)
        end_act(self)

    # ------------------------------------------------------------------------------------- act 4: rigid transforms
    def pose(self):
        o, L = np.array([-5.4, -2.5, 0]), 1.6                     # the turning frame keeps to x >= -6.4
        world = triad(np.eye(3), length=L, labels=True).shift(o)
        world.axes.set_opacity(0.35)
        # The moving frame starts on the world triad and is as long, so it sweeps every spot near the letters; they
        # are drawn in front of it instead.  Only "y" has a red shaft running under it for seconds, so only "y" gets
        # an outline in the background colour that masks the arrow under it: on "z", which the green arrowhead only
        # crosses, an outline would cut a notch out of that head.
        world.labels[1].set_stroke(BG_C, width=8, background=True)
        w = log_so3(R_POSE)

        def pose_at(al, be):
            """Rotation carried out to fraction `al`, then the slide to fraction `be`."""
            return make_T(exp_so3(al * w), be * P_POSE)

        def frame(Tm):
            origin = o + proj(Tm[:3, 3])
            parts = VGroup(triad(Tm[:3, :3], length=L, stroke_width=7).shift(origin))
            if np.linalg.norm(Tm[:3, 3]) > 1e-3:
                parts.add(dashed(o, origin), Dot(origin, radius=0.07, color=X_C))
            return parts

        body = frame(pose_at(0, 0))
        M = num_matrix(pose_at(0, 0), places=2, size=36, colors=[*AXIS_COLORS, X_C], cell=(1.4, 0.85))
        M.move_to([3.6, -0.1, 0])
        for e in M.entries[3]:
            e.set_color(MUTED)
        rot_block = VGroup(*[M.entries[i][j] for i in range(3) for j in range(3)])
        pos_block = VGroup(*[M.entries[i][3] for i in range(3)])
        bottom = VGroup(*M.entries[3])
        # Boxes come from the matrix cells (M.block), never from the digits shown now: "-0.57" is wider than "0.00".
        rot_box = M.block(range(3), range(3), color=INK)
        pos_box = M.block(range(3), [3], color=X_C)
        above = M.brackets.get_top()[1] + 0.32                 # the tags sit clear of the brackets' top ticks
        rot_tag = T("rotation", size=30).move_to([rot_box.get_x(), above, 0])
        pos_tag = T("position", size=28, color=X_C).move_to([pos_box.get_x(), above, 0])
        lhs = MathTex("T", "=", font_size=56).next_to(M, LEFT, buff=0.3)
        name = T("a rigid transform", size=40, color=EMPH).next_to(M, DOWN, buff=0.6)

        with self.say("A frame also sits somewhere. So a full pose is a rotation and a position, and both fit in "
                      "one four by four matrix: the rotation in a three by three block, the position in the last "
                      "column. This is a rigid transform.") as tr:
            self.play(FadeIn(world.axes), FadeIn(body), FadeIn(world.labels), run_time=1)   # labels in front
            self.play(FadeIn(rot_block), FadeIn(rot_tag), run_time=0.8)
            self.play(rebuild(body, lambda al: frame(pose_at(al, 0))),
                      UpdateFromAlphaFunc(rot_block, lambda m, al: M.set_values(pose_at(al, 0))), run_time=2.6)
            self.play(FadeIn(pos_block), FadeIn(pos_tag), run_time=0.8)
            self.play(rebuild(body, lambda be: frame(pose_at(1, be))),
                      UpdateFromAlphaFunc(pos_block, lambda m, be: M.set_values(pose_at(1, be))), run_time=2.6)
            self.play(FadeIn(bottom), Create(M.brackets), Write(lhs), run_time=1.2)
            self.play(Create(rot_box), run_time=1.0)
            self.play(Create(pos_box), run_time=1.0)
            self.wait(max(0.1, tr.get_remaining_duration() - 1.6))
            self.play(Write(name), run_time=1.2)
        self.wait(1.0)
        end_act(self)

    def chain(self):
        s, origin = 4.8, np.array([-4.4, -3.0, 0])
        rob = self.robot(origin, s)
        poses = {"base": np.eye(4), "gripper": T_BASE_GRIPPER, "camera": T_BASE_CAMERA}
        tag_at = {"base": (0, -0.35), "gripper": (0.5, -0.95), "camera": (1.15, 0.2)}
        frames = {k: self.frame_at(rob.at, Tm, s, k, tag_at[k]) for k, Tm in poses.items()}
        at_origin = {k: rob.at(Tm[:3, 3]) for k, Tm in poses.items()}
        ray = dashed(at_origin["camera"], rob.cup.get_center())

        def T_name(a, b, size=38):
            return MathTex(rf"T_{{\text{{{a}}}\,\text{{{b}}}}}", font_size=size)

        def link(a, b, shift, leader=False):
            """The transform between two frames: an arrow from origin to origin, and its name (with a thin leader
            line to the arrow when the name cannot sit right beside it)."""
            arrow = Arrow(at_origin[a], at_origin[b], buff=0.12, color=INK, stroke_width=3, tip_length=0.2)
            name = T_name(a, b).move_to(arrow.get_center() + np.array([*shift, 0.0]))
            g = VGroup(arrow, name)
            if leader:
                g.add(Line(name.get_bottom() + 0.08 * DOWN, arrow.get_center() + 0.12 * UP, color=MUTED, stroke_width=2))
            return g

        links = {"gc": link("gripper", "camera", (-0.25, 1.45), leader=True), "bg": link("base", "gripper", (1.25, 0.0))}

        head = T("the cup", size=34, color=X_C)
        rows = VGroup(*[VGroup(T(f"in the {k} frame", size=30, color=MUTED), T(vec(p), size=36, color=X_C))
                        .arrange(DOWN, buff=0.15) for k, p in [("camera", P_CAMERA), ("gripper", P_GRIPPER), ("base", P_BASE)]])
        rows.arrange(DOWN, buff=1.2).move_to([4.4, -0.55, 0])    # widest row 4.0: reaches x = 6.4
        head.next_to(rows, UP, buff=0.35)
        ops = VGroup(*[VGroup(T_name(a, b), T("×", size=32), Arrow(0.32 * UP, 0.32 * DOWN, buff=0, color=INK,
                                                                   stroke_width=4, tip_length=0.18))
                       .arrange(RIGHT, buff=0.2).move_to((rows[i].get_bottom() + rows[i + 1].get_top()) / 2)
                       for i, (a, b) in enumerate([("gripper", "camera"), ("base", "gripper")])])

        with self.say("Now back to the cup. The camera reports the cup in its own frame. The camera's pose on the "
                      "gripper is one transform. The gripper's pose in the base frame is another.") as tr:
            self.play(FadeIn(rob), *[FadeIn(f) for f in frames.values()], run_time=1.5)
            self.play(Create(ray), FadeIn(head), FadeIn(rows[0], shift=0.2 * UP), run_time=1.5)
            self.wait(max(0.1, tr.get_remaining_duration() - 6.5))
            self.play(GrowArrow(links["gc"][0]), FadeIn(links["gc"][1:]), run_time=1.5)
            self.wait(max(0.1, tr.get_remaining_duration() - 3.2))
            self.play(GrowArrow(links["bg"][0]), FadeIn(links["bg"][1]), run_time=1.5)
        result = SurroundingRectangle(rows[2], color=EMPH, buff=0.14, stroke_width=3)
        with self.say("Multiply the cup's coordinates by the first, and you have the cup as the gripper sees it. "
                      "Multiply by the second, and you have it in the base frame, where the arm can reach for "
                      "it.") as tr:
            self.play(FadeIn(ops[0]), Indicate(links["gc"], color=EMPH, scale_factor=1.1), run_time=1.5)
            self.play(Transform(ray, dashed(at_origin["gripper"], rob.cup.get_center())),
                      FadeIn(rows[1], shift=0.2 * DOWN), run_time=1.8)
            self.wait(max(0.1, tr.get_remaining_duration() - 6.3))
            self.play(FadeIn(ops[1]), Indicate(links["bg"], color=EMPH, scale_factor=1.1), run_time=1.5)
            self.play(Transform(ray, dashed(at_origin["base"], rob.cup.get_center())),
                      FadeIn(rows[2], shift=0.2 * DOWN), run_time=1.8)
            self.play(Create(result), run_time=1.0)
        self.wait(1.0)
