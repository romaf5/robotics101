"""Part 21 - humanoids and whole-body control.

Hook: the G1 on its two small feet; what decides whether a shove topples it?
Act 1: the centre of mass over a foot as an inverted pendulum on the zero-moment point; it falls away exponentially;
the capture point says, at the instant of a shove, whether the ankles can stop the body or a step is needed; the G1's
measured push thresholds against the capture point's bound.
Act 2: walking as a plan for the zero-moment point, footprint to footprint, and the centre of mass weaving between
them, the push always inside the feet on the ground.
Act 3: a reference walk drawn as a see-through white ghost (as the notebook's renderer draws it), the tracking
reward's four terms, the learned walker following its ghost;
started from standing it lurches after it.
Act 4: two rates: while a slow model thinks, the capture point runs away; the measured TinyVLA times and two published
systems' rates against the shove that can still be caught.

Everything drawn is computed by r101 when the scene renders (the G1 in MuJoCo, push thresholds by bisection, the
linear inverted pendulum, preview control of a ten-step walk, the shipped tracking policy's rollouts, the TinyVLA
files' stored times).  The facts the narration states in words are asserted.
"""
from style import *
import mujoco
import torch
from r101.robots import load_g1, g1_info
from r101.viz import render
from r101.walking import (lipm_exact, capture_point, footsteps, zmp_reference, preview_control, stance_feet,
                          support_polygon, support_margin, stand)
from r101.learn import hub
from r101.envs.walker import VecWalker, TrackingWalker, make_tracking_walker, load_tracking

torch.set_num_threads(1)

# ---- the G1: facts, a picture, and the push thresholds of the notebook's 21.4
G1, _G1_DATA = load_g1()
G1_FACTS = g1_info(G1)
ZC = G1_FACTS["com_height"]
OMEGA = np.sqrt(9.81 / ZC)
MASS = G1_FACTS["mass"]


def g1_fresh():
    data = mujoco.MjData(G1)
    mujoco.mj_resetDataKeyframe(G1, data, G1.key("stand").id)
    data.ctrl[:] = 0
    mujoco.mj_forward(G1, data)
    return data


_d = g1_fresh()
_foot = G1.body("left_ankle_roll_link").id
_pads = np.flatnonzero((G1.geom_bodyid == _foot) & (G1.geom_type == mujoco.mjtGeom.mjGEOM_SPHERE))
_r = G1.geom_size[_pads, 0].max()
TOE = G1_FACTS["com_to_toe"]                                              # m ahead of the COM
HEEL = _d.subtree_com[1, 0] - (_d.geom_xpos[_pads, 0].min() - _r)          # m behind it
G1_PICTURE = np.dstack([render(G1, g1_fresh(), "track", 480, 360), np.full((360, 480), 255, np.uint8)])


def largest_push(kd, steps=12, high=16.0):
    low = 0.0
    for _ in range(steps):
        mid = (low + high) / 2
        log = stand(G1, g1_fresh(), 5.5, 300.0, kd, push=(0.5, [mid, 0.0, 0.0]))
        low, high = (low, mid) if log["fell"] else (mid, high)
    return low


BOUND = MASS * OMEGA * TOE                                                # the capture point's bound, N s
PD_PUSH = largest_push(5.0)
DAMPED_PUSH = largest_push(np.where(np.arange(G1.nu) < 15, 20.0, 5.0))
assert round(BOUND) == 15                                                 # "fifteen newton seconds"
assert round(PD_PUSH) == 5 and round(DAMPED_PUSH) == 9                    # "survives only five", "brings it to nine"

# ---- act 1: the pendulum
T_FALL = np.arccosh(0.2 / 0.01) / OMEGA
assert 0.9 < T_FALL < 1.1                                                 # "one centimetre ahead becomes twenty in about a second"
FALL_T = np.linspace(0, 1.2, 241)
FALL_X = lipm_exact(0.01, 0.0, 0.0, ZC, FALL_T)[0]                        # metres ahead of the ZMP
SHOVE_T = np.linspace(0, 1.6, 321)
SHOVES = {}
for ratio in (1.0, 1.25):
    v0 = ratio * TOE * OMEGA
    SHOVES[ratio] = lipm_exact(0.0, v0, TOE, ZC, SHOVE_T)                  # ZMP held at the toes from the shove on
assert abs(SHOVES[1.0][0][-1] - TOE) < 0.002 and SHOVES[1.25][0][-1] > 2 * TOE   # rests above the toes / runs away

# ---- act 2: the ten-step walk of the notebook's 21.3, with the G1's COM height and soles
SOLE = (0.18, 0.07)
STEPS = footsteps(10, 0.2, 0.2)
REF = zmp_reference(STEPS, 0.8, 0.2, 0.01)
_walk = [preview_control(REF[:, a], ZC, 0.01) for a in (0, 1)]
COM_PATH = np.stack([w["com"][:, 0] for w in _walk], axis=1)
ZMP_PATH = np.stack([w["zmp"] for w in _walk], axis=1)
WALK_T = 0.01 * np.arange(len(REF))
MARGIN = min(support_margin(ZMP_PATH[k], support_polygon(stance_feet(STEPS, 0.8, 0.2, WALK_T[k]), SOLE))
             for k in range(len(REF)))
assert 0.025 < MARGIN < 0.035                                             # "with three centimetres to spare"

# ---- act 3: the tracking walker (the notebook's 21.6)
_model, _norm, TRACK_CONFIG, TRACK_METRICS, TRACK_REF = load_tracking()   # the policy and its motion, checked
assert round(100 * TRACK_METRICS["track_reward"]) == 98 and TRACK_METRICS["lost"] == 0   # "ninety eight percent", "never loses"
assert TRACK_CONFIG["total_steps"] == 5_000_000                           # "five million steps"


def act(obs):
    with torch.no_grad():
        return _model.act(_norm(torch.as_tensor(obs, dtype=torch.float32)), deterministic=True)[0].numpy()


SEGMENTS = ("torso", "right_thigh", "right_shin", "right_foot", "left_thigh", "left_shin", "left_foot")


def segments(model, data):
    """(7, 2, 2): each capsule's two end points (x, z) in metres."""
    out = []
    for name in SEGMENTS:
        g = model.geom(name).id
        axis, half = data.geom_xmat[g].reshape(3, 3)[:, 2], model.geom_size[g, 1]
        c = data.geom_xpos[g]
        out.append([(c - half * axis)[[0, 2]], (c + half * axis)[[0, 2]]])
    return np.array(out)


def ghost_segments(env):
    g = mujoco.MjData(env.models[0])
    g.qpos[:] = env.reference_pose(env.phase[0])
    g.qpos[0] = env.datas[0].qpos[0]                                     # the ghost's torso at the walker's x
    mujoco.mj_kinematics(env.models[0], g)
    return segments(env.models[0], g)


def record(env, steps, skip=0):
    obs = env.reset()
    for _ in range(skip):
        obs = env.step(act(obs))[0]
    walker, ghost, terms, x = [], [], [], []
    for _ in range(steps):
        walker.append(segments(env.models[0], env.datas[0])); ghost.append(ghost_segments(env))
        x.append(env.datas[0].qpos[0])
        obs, _, terminated, _, _ = env.step(act(obs))
        terms.append([env.last_terms[k][0] for k in ("pose", "speed", "height", "rates")])
        if terminated[0]:
            return None
    return {"walker": np.array(walker), "ghost": np.array(ghost), "terms": np.array(terms), "x": np.array(x)}


TRACKING = record(make_tracking_walker(TRACK_CONFIG, TRACK_REF, 1, seed=8675309), 300, skip=500)


class StandingStart(TrackingWalker):
    def _reset(self, i):
        VecWalker._reset(self, i)                                        # Part 14's standing pose, a random phase


for _seed in range(20):
    STANDING = record(StandingStart(1, TRACK_REF, max_pose_error=np.inf, seed=_seed), 250)
    if STANDING is not None:
        break
_env = StandingStart(32, TRACK_REF, max_pose_error=np.inf, seed=31)
_obs, _alive, _fell = _env.reset(), np.ones(32, dtype=bool), 0
for _ in range(600):
    _obs, _, _term, _trunc, _ = _env.step(act(_obs))
    _fell += int((_alive & _term).sum())
    _alive &= ~(_term | _trunc)
FELL_SHARE = _fell / 32
assert 0.2 <= FELL_SHARE <= 0.35                                          # "about a quarter of the walkers fall"

# ---- act 4: two rates
VLA_FLOW_CPU = hub.load_checkpoint("tinyvla_flow.pt")["metrics"]["inference"]["cpu"]["seconds"]
assert 0.015 < VLA_FLOW_CPU < 0.025                                       # "about twenty milliseconds"
assert 0.05 < 1 - np.exp(-OMEGA * VLA_FLOW_CPU) < 0.1                     # "nearly a tenth of the shove"
RATES = [(f"joint PD, {1000 * G1.opt.timestep:.0f} ms", G1.opt.timestep),
         (f"Part 19's model, {1000 * VLA_FLOW_CPU:.0f} ms", VLA_FLOW_CPU),
         ("large model, 10 Hz", 0.1), ("large model, 7 Hz", 1 / 7)]
CAUGHT = [BOUND * np.exp(-OMEGA * wait) for _, wait in RATES]
assert 0.29 < 1 - np.exp(-OMEGA * 0.1) < 0.34 and 1 - np.exp(-OMEGA / 7) > 0.34   # "lose about a third, or more"

S1 = 5.5                                                                  # act 1: units per metre
FLOOR_1 = -2.2
X1 = -4.0                                                                 # where the COM starts, on screen


def p1(x, z=0.0):
    return np.array([X1 + S1 * x, FLOOR_1 + S1 * z, 0.0])


def pendulum(x, p, xi=None):
    """The COM at x over the ZMP at p (metres, along x), with the capture point xi drawn when given."""
    com, zmp = p1(x, ZC), p1(p)
    strut = Line(zmp, com, color=INK, stroke_width=4)
    push = Arrow(zmp, zmp + 0.42 * (com - zmp) / np.linalg.norm(com - zmp), buff=0, color=F_C, stroke_width=6,
                 max_tip_length_to_length_ratio=0.3)
    mark = Triangle(color=EMPH, fill_opacity=1).scale(0.11).move_to(p1(xi if xi is not None else 0.0) + 0.24 * DOWN)
    mark.set_opacity(1.0 if xi is not None else 0.0)
    return VGroup(strut, push, Dot(com, radius=0.16, color=INK), Dot(zmp, radius=0.1, color=F_C), mark)


S3, FLOOR_3, X3 = 2.9, -2.8, -3.5                                         # act 3: the walker's scale and place


def stick(segs, x0, color, width, opacity=1.0):
    """The walker as seven lines (torso, then each leg's thigh, shin and foot), the left leg drawn first, behind."""
    lines = VGroup()
    for k in (4, 5, 6, 0, 1, 2, 3):
        a, b = segs[k]
        lines.add(Line([X3 + S3 * (a[0] - x0), FLOOR_3 + S3 * a[1], 0], [X3 + S3 * (b[0] - x0), FLOOR_3 + S3 * b[1], 0],
                       color=color, stroke_width=width, stroke_opacity=opacity * (0.7 if k > 3 else 1.0)))
    return lines


class Part21(R101Scene):
    def construct(self):
        title_card(self, 21)
        self.hook()
        self.balance()
        self.walking()
        self.tracking()
        self.two_rates()
        end_act(self)
        with self.say("Balance is a race against an exponential: keep the capture point inside the feet, and act "
                      "in time.") as tr:
            takeaway(self, "Keep the capture point inside the feet, in time", keep=[self.header],
                     hold=max(2.0, tr.duration - 1.2))
        with self.say("In the loop, this part filled planning and control: a plan for where the floor pushes, and a "
                      "fast controller that keeps it. Next, the map of the whole course."):
            loop_outro(self, 21)

    # ------------------------------------------------------------------------------------------------ hook
    def hook(self):
        picture = ImageMobject(G1_PICTURE).scale_to_fit_height(4.6).move_to([-3.2, -0.4, 0])
        frame = SurroundingRectangle(picture, buff=0, color=MUTED, stroke_width=2)
        question = VGroup(T("Shove a humanoid.", size=36, color=LIT_C),
                          T("What decides whether", size=36, color=LIT_C),
                          T("it stays up?", size=36, color=LIT_C)).arrange(DOWN, aligned_edge=LEFT, buff=0.2)
        question.move_to([2.9, 0.2, 0])
        with self.say("A humanoid stands on two small feet, and the only thing it can push on is the floor. So when "
                      "something shoves it, what decides whether it stays up?") as tr:
            self.play(FadeIn(picture), Create(frame), run_time=1.2)
            self.wait(max(0.1, tr.get_remaining_duration() - 1.5))
            self.play(FadeIn(question, shift=0.2 * UP), run_time=1.5)
        self.wait(0.5)
        end_act(self)

    # ------------------------------------------------------------------------------------------------ act 1
    def balance(self):
        floor = Line([-6.4, FLOOR_1, 0], [-1.0, FLOOR_1, 0], color=MUTED, stroke_width=3)
        foot = Rectangle(width=S1 * (TOE + HEEL), height=0.16, color=MUTED, fill_color=MUTED, fill_opacity=0.5,
                         stroke_width=2)
        foot.move_to(p1((TOE - HEEL) / 2) + 0.08 * UP)
        body = pendulum(0.0, 0.0)
        com_tag = label("centre of mass", size=28, color=INK).next_to(body[2], LEFT, buff=0.3)
        zmp_tag = label("zero-moment point", size=26, color=F_C).next_to(foot, DOWN, buff=0.7)
        with self.say("Keep only what decides it. All the mass at one point, the centre of mass, high above the foot. "
                      "The floor pushes back along a strut, from one point under the foot: the zero moment "
                      "point.") as tr:
            self.play(Create(floor), FadeIn(foot), run_time=1.0)
            self.play(FadeIn(body[2]), FadeIn(com_tag), run_time=1.0)
            self.wait(max(0.1, tr.get_remaining_duration() - 2.2))
            self.play(Create(body[0]), FadeIn(body[3]), GrowArrow(body[1]), FadeIn(zmp_tag), run_time=2.0)
        self.add(body)
        toe_tag = label("toes", size=26).move_to(p1(TOE) + np.array([0.62, -0.3, 0]))     # clear of the marker
        heel_tag = label("heel", size=26).move_to(p1(-HEEL) + np.array([-0.62, -0.3, 0]))
        with self.say("The floor can only push, so that point never leaves the foot."):
            self.play(Indicate(foot, color=EMPH, scale_factor=1.05), FadeIn(toe_tag), FadeIn(heel_tag), run_time=1.6)

        axes = Axes(x_range=[0, 1.2, 0.4], y_range=[0, 25, 5], x_length=5.0, y_length=3.4, tips=False,
                    axis_config={"color": MUTED, "include_numbers": True, "font_size": 26}).move_to([3.4, 0.0, 0])
        ax_x = label("time (s)", size=26).next_to(axes.x_axis, DOWN, buff=0.45)
        ax_y = label("ahead of the ZMP (cm)", size=26).next_to(axes, UP, buff=0.25)
        curve = VMobject()

        def falling(alpha):
            k = max(1, int(alpha * (len(FALL_T) - 1)))
            x = FALL_X[k]
            line = axes.plot_line_graph(FALL_T[:k + 1], 100 * np.minimum(FALL_X[:k + 1], 0.25), add_vertex_dots=False,
                                        line_color=INK, stroke_width=4)
            return VGroup(pendulum(min(x, 0.6), 0.0), line)

        moving = VGroup(pendulum(0.01, 0.0), curve)
        self.remove(body)
        self.add(moving)
        with self.say("And the centre of mass falls away from it, faster the further it is. One centimetre ahead "
                      "becomes twenty in about a second.") as tr:
            self.play(FadeOut(com_tag), Create(axes), FadeIn(ax_x), FadeIn(ax_y), run_time=1.2)
            self.play(rebuild(moving, falling, rate_func=linear), run_time=max(1.5, tr.get_remaining_duration()))
        self.wait(0.5)

        rest = pendulum(0.0, 0.0, xi=0.0)
        xi_tag = label("capture point", size=26, color=EMPH).move_to(p1(0.0) + np.array([-1.5, -0.42, 0]))
        xi_lead = Line(xi_tag.get_right() + 0.08 * RIGHT, rest[4].get_left() + 0.06 * LEFT, color=EMPH, stroke_width=2)
        xi_tag = VGroup(xi_tag, xi_lead)
        with self.say("Now add the speed, divided by a rate set by the height. That point is the capture point. Push "
                      "the floor from there, and the body glides to rest above it.") as tr:
            self.play(FadeOut(axes), FadeOut(ax_x), FadeOut(ax_y), FadeOut(moving), FadeIn(rest), FadeOut(heel_tag),
                      run_time=1.2)
            self.play(FadeIn(xi_tag), Indicate(rest[4], color=EMPH), run_time=1.5)
            self.wait(max(0.1, tr.get_remaining_duration()))

        def shove(ratio):
            x_path, v_path = SHOVES[ratio]

            def build(alpha):
                k = int(alpha * (len(SHOVE_T) - 1))
                return pendulum(min(x_path[k], 0.7), TOE, xi=min(capture_point(x_path[k], v_path[k], ZC), 0.7))
            return build

        verdicts = VGroup(label("capture point at the toes: it stops above them", size=28, color=INK),
                          label("capture point beyond the toes: it must step", size=28, color=F_C))
        verdicts.arrange(DOWN, aligned_edge=LEFT, buff=0.3).move_to([3.0, 2.3, 0])
        with self.say("After a shove, the capture point jumps ahead. If it stays behind the toes, the ankles can stop "
                      "the body. If it lands beyond them, nothing can, except a step.") as tr:
            self.play(FadeOut(xi_tag), rebuild(rest, shove(1.0), rate_func=linear), run_time=2.6)
            self.play(FadeIn(verdicts[0]), run_time=0.8)
            self.add(rest)
            again = pendulum(0.0, 0.0)
            self.play(rest.animate.become(again), run_time=0.6)
            self.play(rebuild(rest, shove(1.25), rate_func=linear),
                      run_time=max(2.0, tr.get_remaining_duration() - 0.8))
            self.play(FadeIn(verdicts[1]), run_time=0.8)
        self.wait(0.5)

        # the G1's numbers
        bars = VGroup()
        rows = [("capture point bound", BOUND, EMPH), ("joint PD, damped legs", DAMPED_PUSH, F_C),
                ("joint PD", PD_PUSH, F_C)]
        for k, (name, value, color) in enumerate(rows):
            y = 1.0 - 1.1 * k
            bar = Rectangle(width=0.18 * value, height=0.45, color=color, fill_color=color, fill_opacity=0.75,
                            stroke_width=0).move_to([1.8 + 0.09 * value, y, 0])
            name_tag = label(name, size=26, color=INK)
            bars.add(VGroup(name_tag.move_to([1.6 - name_tag.width / 2, y, 0]), bar,
                            label(f"{value:.1f} N·s", size=26, color=INK).next_to(bar, RIGHT, buff=0.15)))
        heading = label("largest forward shove survived", size=28, color=INK).move_to([2.0, 2.3, 0])
        picture = ImageMobject(G1_PICTURE).scale_to_fit_height(3.0).move_to([-4.5, -0.6, 0])
        with self.say("For the robot of this part, the capture point allows a shove of fifteen newton seconds.") as tr:
            self.play(*[FadeOut(m) for m in (rest, verdicts, floor, foot, zmp_tag, toe_tag)], run_time=0.8)
            self.play(FadeIn(picture), FadeIn(heading), FadeIn(bars[0]), run_time=1.4)
            self.wait(max(0.1, tr.get_remaining_duration()))
        with self.say("Its simple joint controller survives only five. The joints act like springs: the body springs "
                      "back and falls backwards over its heels. More damping in the legs brings it to nine.") as tr:
            self.play(FadeIn(bars[2]), run_time=1.2)
            self.wait(max(0.1, tr.get_remaining_duration() - 1.2))
            self.play(FadeIn(bars[1]), run_time=1.2)
        self.wait(1.0)
        end_act(self)

    # ------------------------------------------------------------------------------------------------ act 2
    def walking(self):
        s, ox, oy = 5.6, -5.6, 0.7

        def q(xy):
            return np.array([ox + s * xy[0], oy + s * xy[1], 0.0])

        prints = VGroup(*[Rectangle(width=s * SOLE[0], height=s * SOLE[1], color=MUTED, fill_color=MUTED,
                                    fill_opacity=0.35, stroke_width=2).move_to(q(f)) for f in STEPS])
        plan = DashedVMobject(VMobject().set_points_as_corners([q(p) for p in REF[::5]]), num_dashes=120)
        plan.set_stroke(REF_C, width=3)
        keys = VGroup(label("footprints, seen from above", size=26).move_to([-2.6, -1.4, 0]),
                      label("plan for the push (ZMP)", size=26, color=REF_C),
                      label("the push, realised", size=26, color=F_C),
                      label("centre of mass", size=26, color=INK)).arrange(DOWN, aligned_edge=LEFT, buff=0.18)
        keys.move_to([-3.0, -2.1, 0])
        with self.say("Walking moves the support from foot to foot. So plan where the floor must push: over one foot, "
                      "sliding to the next, step after step.") as tr:
            self.play(LaggedStart(*[FadeIn(p) for p in prints], lag_ratio=0.15), FadeIn(keys[0]), run_time=2.0)
            self.wait(max(0.1, tr.get_remaining_duration() - 2.0))
            self.play(Create(plan), FadeIn(keys[1]), run_time=2.0)

        def walk(alpha):
            k = max(2, int(alpha * (len(WALK_T) - 1)))
            lit = VGroup(*[Rectangle(width=s * SOLE[0], height=s * SOLE[1], color=EMPH, stroke_width=4).move_to(q(f))
                           for f in stance_feet(STEPS, 0.8, 0.2, WALK_T[k])])
            if len(lit) == 1:
                lit.add(lit[0].copy().set_stroke(opacity=0))                 # the same structure on every frame
            com = VMobject().set_points_as_corners([q(p) for p in COM_PATH[:k + 1:3]] + [q(COM_PATH[k])])
            zmp = VMobject().set_points_as_corners([q(p) for p in ZMP_PATH[:k + 1:3]] + [q(ZMP_PATH[k])])
            com.set_stroke(INK, width=4)
            zmp.set_stroke(F_C, width=3)
            return VGroup(lit, zmp, com, Dot(q(ZMP_PATH[k]), radius=0.09, color=F_C),
                          Dot(q(COM_PATH[k]), radius=0.12, color=INK))

        trace = walk(0.0)
        self.add(trace)
        with self.say("Then find a motion of the body whose push follows that plan. It must lean towards the next "
                      "foot before it gets there, so the controller reads the plan more than a second ahead.") as tr:
            self.play(FadeIn(keys[2:]), run_time=0.8)
            self.play(rebuild(trace, walk, rate_func=linear), run_time=max(4.0, tr.get_remaining_duration()))
        spare = label(f"the push stays at least {100 * MARGIN:.1f} cm inside the feet", size=28,
                      color=INK).move_to([0.6, 2.5, 0])
        with self.say("The centre of mass weaves gently between the footprints, and the push stays inside the feet, "
                      "with three centimetres to spare.") as tr:
            self.play(Indicate(trace[2], color=EMPH, scale_factor=1.0), run_time=1.5)
            self.play(FadeIn(spare), run_time=1.0)
            self.wait(max(0.1, tr.get_remaining_duration()))
        self.wait(1.0)
        end_act(self)

    # ------------------------------------------------------------------------------------------------ act 3
    def tracking(self):
        floor = Line([-6.4, FLOOR_3, 0], [-0.8, FLOOR_3, 0], color=MUTED, stroke_width=3)

        def scene_at(run, k):
            x0 = run["x"][k]
            ticks = VGroup(*[Line([X3 + S3 * (m - x0), FLOOR_3, 0], [X3 + S3 * (m - x0), FLOOR_3 - 0.15, 0],
                                  color=MUTED, stroke_width=2)
                             for m in np.arange(np.floor(x0) - 2, np.floor(x0) + 3, 0.25)
                             if -6.3 < X3 + S3 * (m - x0) < -0.9][:16])
            while len(ticks) < 16:
                ticks.add(Line(ORIGIN, ORIGIN, stroke_opacity=0))
            return VGroup(ticks, stick(run["walker"][k], x0, LEARN_C, 9),
                          stick(run["ghost"][k], x0, INK, 18, opacity=0.35))      # see-through, in front

        weights = (0.6, 0.2, 0.1, 0.1)
        names = ("pose", "speed", "height", "rates")
        unit = 5.0                                                        # bar units per unit of reward

        def bars_at(values):
            group = VGroup()
            for k, (w, v) in enumerate(zip(weights, values)):
                x = 1.2 + 1.25 * k
                group.add(Rectangle(width=0.7, height=max(0.01, unit * v), color=LEARN_C, fill_color=LEARN_C,
                                    fill_opacity=0.8, stroke_width=0).move_to([x, -2.4 + unit * v / 2, 0]))
            return group

        frames = VGroup()
        for k, (w, name) in enumerate(zip(weights, names)):
            x = 1.2 + 1.25 * k
            frames.add(DashedVMobject(Rectangle(width=0.7, height=unit * w).move_to([x, -2.4 + unit * w / 2, 0]),
                                      num_dashes=24).set_stroke(MUTED, width=2))
            frames.add(label(name, size=26).move_to([x, -2.75, 0]))
            frames.add(label(f"{w:g}", size=26).move_to([x, -2.4 + unit * w + 0.3, 0]))
        heading = label("reward this step, against each weight", size=26).move_to([3.1, 1.2, 0])
        walker = scene_at(TRACKING, 0)
        bars = bars_at(TRACKING["terms"][0])
        ghost_tag = label("the reference: a see-through ghost", size=26, color=INK).move_to([-3.6, 2.6, 0])
        walker_tag = label("the learned walker", size=26, color=LEARN_C).move_to([-3.6, 2.1, 0])
        with self.say("Many of today's learned controllers learn something simpler: to follow a motion. Here, a walk "
                      "is drawn as a see-through ghost, and the walker is paid at every step for being where the ghost "
                      "is.") as tr:
            self.play(Create(floor), FadeIn(walker), FadeIn(ghost_tag), FadeIn(walker_tag), run_time=1.5)
            self.play(UpdateFromAlphaFunc(walker, lambda m, a: m.become(scene_at(TRACKING, int(a * 149)))),
                      rate_func=linear, run_time=max(2.0, tr.get_remaining_duration()))

        def both(alpha, start=150, n=150):
            k = start + int(alpha * (n - 1))
            return VGroup(scene_at(TRACKING, k), bars_at(TRACKING["terms"][k]))

        live = VGroup(walker, bars)
        with self.say("Four terms, each an exponential of an error. The pose weighs most. Each is bounded and never "
                      "negative, so staying alive always pays.") as tr:
            self.play(FadeIn(frames), FadeIn(heading), FadeIn(bars), run_time=1.2)
            self.play(rebuild(live, both, rate_func=linear), run_time=max(2.0, tr.get_remaining_duration()))
        result = VGroup(label(f"{TRACK_CONFIG['total_steps']:,} steps of PPO (Part 14)", size=26),
                        label(f"{TRACK_METRICS['track_reward']:.3f} of a possible 1 per step", size=26),
                        label(f"lost the ghost in {100 * TRACK_METRICS['lost']:.0f} % of episodes", size=26))
        result.arrange(DOWN, aligned_edge=LEFT, buff=0.15).move_to([3.1, 2.5, 0])
        with self.say("Episodes start anywhere along the motion, and end as soon as the walker loses it. After five "
                      "million steps of the reinforcement learning of part fourteen, it earns ninety eight percent of "
                      "the possible reward, and never loses its ghost.") as tr:
            self.play(FadeOut(heading), run_time=0.5)
            self.play(rebuild(live, lambda a: both(a, start=0, n=300), rate_func=linear),
                      run_time=max(2.0, tr.get_remaining_duration() - 1.4))
            self.play(FadeIn(result), run_time=1.2)
        self.wait(0.5)

        standing_tag = label(f"from standing: {round(32 * FELL_SHARE)} of 32 walkers fell", size=26,
                             color=INK).move_to([3.1, 2.5, 0])
        start_scene = scene_at(STANDING, 0)

        def stand_up(alpha):
            k = int(alpha * (len(STANDING["x"]) - 1))
            return VGroup(scene_at(STANDING, k), bars_at(STANDING["terms"][k]))

        with self.say("But it knows the motion only from inside. Started from standing, it lurches after its ghost, "
                      "and about a quarter of the walkers fall.") as tr:
            self.play(live.animate.become(VGroup(start_scene, bars_at(STANDING["terms"][0]))), FadeOut(result),
                      run_time=0.8)
            self.play(rebuild(live, stand_up, rate_func=linear), run_time=max(3.0, tr.get_remaining_duration() - 1.0))
            self.play(FadeIn(standing_tag), run_time=1.0)
        self.wait(0.5)
        real = VGroup(label("real humanoids:", size=28, color=INK),
                      label("hours of human motion capture", size=26),
                      label("mapped onto the robot's own body", size=26),
                      label("physics randomised in simulation", size=26)).arrange(DOWN, aligned_edge=LEFT, buff=0.15)
        real.move_to([3.1, 2.3, 0])
        with self.say("Real humanoids learn this way from hours of human motion capture, mapped onto their own "
                      "bodies, with the physics randomised in simulation.") as tr:
            self.play(FadeOut(standing_tag), live.animate.become(both(0.0, start=0, n=300)), run_time=0.6)
            self.play(LaggedStart(*[FadeIn(r) for r in real], lag_ratio=0.5),
                      rebuild(live, lambda a: both(a, start=0, n=300), rate_func=linear),
                      run_time=max(1.5, tr.duration - 1.0))
        self.wait(1.0)
        end_act(self)

    # ------------------------------------------------------------------------------------------------ act 4
    def two_rates(self):
        x0, x1, horizon = -6.0, -0.9, 0.6
        axis = NumberLine(x_range=[0, horizon, 0.1], length=x1 - x0, color=MUTED, include_numbers=True,
                          font_size=26).move_to([(x0 + x1) / 2, -2.2, 0])
        axis_tag = label("time after a shove (s)", size=26).next_to(axis, DOWN, buff=0.45)
        rows = [(f"fast controller, every {1000 * G1.opt.timestep:.0f} ms", G1.opt.timestep, INK, 2.2),
                (f"Part 19's model, every {1000 * VLA_FLOW_CPU:.0f} ms", VLA_FLOW_CPU, LEARN_C, 0.6),
                ("a large model, 7 times a second", 1 / 7, LEARN_C, -1.0)]
        lanes = VGroup()
        for name, period, color, y in rows:
            ticks = VGroup(*[Line([axis.n2p(t)[0], y - 0.18, 0], [axis.n2p(t)[0], y + 0.18, 0], color=color,
                                  stroke_width=2 if period < 0.01 else 4)
                             for t in np.arange(0, horizon + 1e-9, period)])
            grow = np.exp(OMEGA * period)
            lanes.add(VGroup(label(name, size=26, color=color).move_to([(x0 + x1) / 2, y + 0.5, 0]), ticks,
                             label(f"capture point ×{grow:.2f} by its answer", size=26,
                                   color=EMPH).move_to([(x0 + x1) / 2, y - 0.5, 0])))
        with self.say("Could the model of part nineteen, which reads the camera and the instruction, also keep a "
                      "humanoid upright?") as tr:
            self.play(Create(axis), FadeIn(axis_tag), FadeIn(lanes[0][:2]), FadeIn(lanes[1][:2]), run_time=1.5)
            self.wait(max(0.1, tr.get_remaining_duration()))
        bars = VGroup()
        for k, ((name, wait), caught) in enumerate(zip(RATES, CAUGHT)):
            y = 1.8 - 1.0 * k
            bar = Rectangle(width=0.22 * caught, height=0.42, color=F_C, fill_color=F_C, fill_opacity=0.75,
                            stroke_width=0).move_to([0.9 + 0.11 * caught, y, 0])
            bars.add(VGroup(bar, label(f"{name}: {caught:.1f} N·s", size=26, color=INK).next_to(bar, UP, buff=0.08)
                            .align_to(bar, LEFT)))
        bars_head = label("largest shove still caught", size=28, color=INK).move_to([2.9, 2.7, 0])
        with self.say("While it thinks, the capture point runs away, exponentially. That model answers in about twenty "
                      "milliseconds, which already costs nearly a tenth of the shove the robot could take.") as tr:
            self.play(FadeIn(lanes[1][2]), FadeIn(lanes[0][2]), run_time=1.2)
            self.play(FadeIn(bars_head), FadeIn(bars[0]), FadeIn(bars[1]), run_time=1.5)
            self.wait(max(0.1, tr.get_remaining_duration()))
        with self.say("The large models of two published humanoids answer seven to ten times a second, and lose about "
                      "a third, or more.") as tr:
            self.play(FadeIn(lanes[2]), run_time=1.2)
            self.play(FadeIn(bars[2]), FadeIn(bars[3]), run_time=max(1.2, tr.get_remaining_duration()))
        loops = VGroup(label("slow: what to do, a few times a second", size=26, color=LEARN_C),
                       label("fast: upright, hundreds of times a second", size=26, color=INK))
        loops.arrange(DOWN, aligned_edge=LEFT, buff=0.18).move_to([3.6, -2.55, 0])
        with self.say("So humanoids run two loops: a slow model that decides what to do, a few times a second, and a "
                      "fast controller that keeps them upright, hundreds of times a second.") as tr:
            self.play(FadeIn(loops[0]), run_time=1.0)
            self.wait(max(0.1, tr.get_remaining_duration() - 1.0))
            self.play(FadeIn(loops[1]), run_time=1.0)
        self.wait(1.0)
        end_act(self)
