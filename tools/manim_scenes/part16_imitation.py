"""Part 16 - imitation: behaviour cloning and DAgger.

Hook: a demonstration of pick-and-place, and the question whether a network can learn the task by copying.  Act 1:
the teacher (waypoints from the true state, Part 4's inverse kinematics, the PD servos), one step of a
demonstration as a training pair, cloning as regression, success against the number of demonstrations.  Act 2: the
side view in which the demonstrations form a tube, and the learner cloned from 20 of them leaving it and parking
beside the cube.  Act 3: DAgger's labels on the learner's states pointing back, round by round less parking, and no
grasp.  Act 4: the stall of cloning from 300 demonstrations, the hybrid test that blames the motion, and the probe
in which the motion stops above the height where the grip would close.  Takeaway, then the loop with plan and
control lit.

Every picture and number is computed at render time: the demonstration is replayed and rendered by MuJoCo, the
learners run in the simulator, the curves and logs are read from the shipped checkpoints.  The facts the narration
states in words are asserted below.
"""
from style import *
from r101.envs.tabletop import CUBE_COLOURS, TASKS, ZONE_COLOURS, PickPlace
from r101.expert import PickPlaceExpert, relabel
from r101.learn import hub
from r101.learn.bc import dagger_episode, eval_seeds, evaluate_pick, load_bc, pick_dataset, pick_features

EVAL_SEED = 12345                                  # the layouts every shipped file was scored on


def side_view(states):
    """(T, 2): the hand's sideways distance from the target cube and its height, in centimetres."""
    states = np.atleast_2d(states)
    return 100 * np.column_stack([np.linalg.norm(states[:, 0:2] - states[:, 4:6], axis=1), states[:, 2]])


def stalled(run):
    """The registry's stall (tools/train/nb4.py): still for 20 steps at the time limit, fingers open, not parked."""
    s = run["states"]
    if run["success"] or run["reason"] != "time limit" or run["parked"]:
        return False
    still = np.linalg.norm(s[-21:, :3] - s[-1, :3], axis=1).max() < 0.005
    return bool(still and s[-1, 3] > 0.06 and s[-1, 6] < 0.03)


# ---- Hook: demonstration 0 of the shipped set, replayed and rendered (the front camera, cropped to the work area)
DEMOS, DEMOS_CONFIG, _ = hub.load_demos("pick_demos.npz")
TASK0 = (CUBE_COLOURS[DEMOS["task"][0, 0]], ZONE_COLOURS[DEMOS["task"][0, 1]])
_env, _expert = PickPlace(), PickPlaceExpert(noise=DEMOS_CONFIG["noise"], seed=int(DEMOS["seed"][0]))
_env.reset(seed=int(DEMOS["seed"][0]), task=TASK0)
FRAMES, _done, ACTIONS0 = [_env.render("front", 640, 480)[40:440, 150:490]], False, []
while not _done:
    ACTIONS0.append(_expert.act(_env))
    _, _, _done, _info = _env.step(ACTIONS0[-1])
    if _env.steps % 3 == 0:
        FRAMES.append(_env.render("front", 640, 480)[40:440, 150:490])
assert _info["success"] and TASK0 == ("red", "yellow")                 # "a red cube in a yellow zone"
assert np.allclose(ACTIONS0, DEMOS["action"][DEMOS["episode"] == 0], atol=1e-6)
N_STEPS0 = len(ACTIONS0)

OBS_ALL, ACT_ALL = pick_dataset(DEMOS)
assert OBS_ALL.shape[1] == 21 and ACT_ALL.shape[1] == 4                 # "twenty one numbers", "four numbers"

# ---- Act 1: success against the number of demonstrations (pick_bc_curve.pt)
CURVE = hub.load_checkpoint("pick_bc_curve.pt")["metrics"]
SIZES, SUCCESS = np.array(CURVE["sizes"]), np.array(CURVE["success"])
MEAN = SUCCESS.mean(1)
assert 0.75 <= MEAN[-1] <= 0.85 and SIZES[-1] == 300                    # "about four times in five"
assert MEAN[list(SIZES).index(20)] < 0.03                               # "with twenty, almost never"

# ---- Act 2: the tube of 20 demonstrations and the learner cloned from them, on 10 new layouts
POLICY_20, *_, METRICS_20 = load_bc(hub.require("pick_bc_20.pt"), device="cpu")
TUBE = [side_view(DEMOS["state"][DEMOS["episode"] == e]) for e in range(20)]
RUNS_20 = evaluate_pick(POLICY_20, 10, seed=EVAL_SEED)["episodes"]
PATHS_20 = [side_view(r["states"]) for r in RUNS_20]
PARKED = [k for k, r in enumerate(RUNS_20) if r["parked"]]
assert len(PARKED) >= 2 and not any(r["success"] for r in RUNS_20)       # "the hand comes down beside the cube"
_all_tube = np.concatenate(TUBE)


def gap(path):
    """Distance (cm) from each point of a side-view path to the nearest demonstrated point."""
    return np.sqrt(((path[:, None] - _all_tube[None]) ** 2).sum(-1)).min(1)


for k in PARKED:                                                         # "it starts inside the tube", then leaves it
    assert gap(PATHS_20[k])[:5].max() < 1.5 and gap(PATHS_20[k])[-1] > 2.0
    assert PATHS_20[k][-1, 1] < 1.5 and PATHS_20[k][-1, 0] > 2.0         # parked: at the table, beside the cube
LOW_DEMO = np.concatenate([p[p[:, 1] < 3.0] for p in TUBE])
assert LOW_DEMO[:, 0].max() < 1.5                                        # "no demonstration ever went" low and beside

# ---- Act 3: DAgger's labels on the learner's states (3 layouts), and the shipped run's log
_rng, _env3 = np.random.default_rng(0), PickPlace()
LABELLED = []
for e, s in enumerate(eval_seeds(6, EVAL_SEED)):          # the 6 layouts of the notebook's figure
    features, labels, _ = dagger_episode(_env3, relabel, POLICY_20, 0.0, _rng, int(s), TASKS[e % len(TASKS)])
    LABELLED.append((features[:, :15], labels))


def label_arrows(states, labels):
    """Side-view components (cm per step) of the expert's labels: towards (-) or away from (+) the cube, and up."""
    rel = states[:, 0:2] - states[:, 4:6]
    away = rel / np.maximum(np.linalg.norm(rel, axis=1, keepdims=True), 1e-6)
    return 2.0 * np.column_stack([np.sum(labels[:, 0:2] * away, axis=1), labels[:, 2]])   # 2 cm per unit action


_low = np.concatenate([np.column_stack([side_view(s), label_arrows(s, l), s[:, 3]]) for s, l in LABELLED])
_low = _low[(_low[:, 1] < 7.0) & (_low[:, 0] > 2.0) & (_low[:, 4] > 0.07)]   # low, beside the cube, fingers open
assert len(_low) > 10 and np.mean(_low[:, 3] > 0) > 0.9                  # "rise first" (fingers open)
_closed = np.concatenate([np.column_stack([side_view(s), l, s[:, 3]]) for s, l in LABELLED])
_closed = _closed[(_closed[:, 1] < 7.0) & (_closed[:, 0] > 2.0) & (_closed[:, 6] <= 0.07)]
assert len(_closed) > 10 and np.all(_closed[:, 5] < 0) and np.all(_closed[:, 2:5] == 0)   # "open the fingers"
_, _, _, DAGGER_CONFIG, DAGGER = load_bc(hub.require("pick_dagger.pt"), device="cpu")
LOG = DAGGER["log"]
assert LOG["parked"][-1] < LOG["parked"][0] and DAGGER["parked_drop"] > 0   # "parks beside the cube less often"
assert LOG["above"][-1] >= 0.75                                          # "passes over the cube in most episodes"
assert max(LOG["success"]) <= 0.02                                       # "success stays near zero"
_i100 = list(SIZES).index(100)
assert CURVE["rows"][_i100] < LOG["dataset_size"][-1] and 0.35 <= MEAN[_i100] <= 0.5   # "a hundred ... fewer labels"

# ---- Act 4: cloning from 300 demonstrations: stalls, the hybrid test, the probe of one low stall
POLICY_300, *_, METRICS_300 = load_bc(hub.require("pick_bc_300.pt"), device="cpu")
assert METRICS_300["expert_grip"]["success"] <= METRICS_300["success"]  # "the grip: success does not improve"
assert METRICS_300["expert_motion"]["success"] >= 0.95                 # "it succeeds in almost every episode"
RUNS_300 = evaluate_pick(POLICY_300, 20, seed=EVAL_SEED)["episodes"]
LOW_STALLS = [r for r in RUNS_300 if stalled(r) and r["states"][-1, 2] - r["states"][-1, 6] < 0.03]
assert LOW_STALLS
HEIGHTS = np.linspace(-0.005, 0.04, 91)                                  # hand above the cube's centre (m)


def probe(run):
    """Policy outputs (dz, grip) with only the hand's height changed, at the last step before the fingers close."""
    s = run["states"]
    closing = np.flatnonzero(s[:, 3] < 0.075)
    k = closing[0] - 1 if len(closing) else len(s) - 1
    features = np.repeat(pick_features({"state": s[k], "task": run["task"]})[None], len(HEIGHTS), 0)
    features[:, 2] = s[k, 6] + HEIGHTS
    out = POLICY_300(features)
    return out[:, 2], out[:, 3]


def crossing(values):
    up = np.flatnonzero(values >= 0)
    return HEIGHTS[up.max()]


DZ, GRIP = probe(LOW_STALLS[0])
STOP, CLOSE = crossing(DZ), crossing(GRIP)
assert 0.002 <= STOP - CLOSE <= 0.010                                   # "a few millimetres above"
STALL_FINAL = LOW_STALLS[0]["states"][-1]
assert abs((STALL_FINAL[2] - STALL_FINAL[6]) - STOP) < 0.004             # the hand hovers where the motion stops


def pct(x):
    return f"{100 * x:.0f}%"


# ------------------------------------------------------------------------------------------------- drawing helpers
def picture(array, height):
    image = ImageMobject(array)
    image.scale_to_fit_height(height)
    return image


def polyline(points, color, width=3, opacity=1.0):
    return VMobject(stroke_color=color, stroke_width=width, stroke_opacity=opacity).set_points_as_corners(points)


def side_axes(centre, width=6.4, height=5.0, x_max=24.0, y_max=26.0):
    """Axes of the side view (cm), their captions, and a function from (sideways, height) in cm to the screen."""
    ax = Axes(x_range=[0, x_max, 5], y_range=[0, y_max, 5], x_length=width, y_length=height, tips=False,
              axis_config={"color": MUTED, "stroke_width": 2, "include_ticks": False}).move_to(centre)
    x_tag = label("sideways from the cube", size=26).next_to(ax.x_axis, DOWN, buff=0.2)
    y_tag = label("hand height", size=26).rotate(PI / 2).next_to(ax.y_axis, LEFT, buff=0.2)
    cube = Polygon(ax.c2p(0, 0), ax.c2p(2, 0), ax.c2p(2, 4), ax.c2p(0, 4))   # the cube's half beside its centre line
    cube.set_fill(LINK_C, 0.35).set_stroke(LINK_C, 1.5)
    cube_tag = label("cube", size=26, color=LINK_C).next_to(ax.c2p(0, 2), LEFT, buff=0.12)
    g = VGroup(ax, x_tag, y_tag, cube, cube_tag)
    g.ax, g.cube = ax, cube
    g.at = lambda p: ax.c2p(min(max(p[0], 0), x_max), min(max(p[1], 0), y_max))
    return g


def path_on(axes, path, color, width=3, opacity=1.0):
    clipped = path[(path[:, 1] <= axes.ax.y_range[1]) & (path[:, 0] <= axes.ax.x_range[1])]
    return polyline([axes.at(p) for p in clipped], color, width, opacity)


def block(text, color=INK, width=2.6, height=0.8, size=28):
    frame = RoundedRectangle(corner_radius=0.12, width=width, height=height).set_stroke(color, 3).set_fill(color, 0.12)
    return VGroup(frame, fit(T(text, size=size, color=color), width - 0.3).move_to(frame))


class Part16(R101Scene):
    def construct(self):
        title_card(self, 16)
        self.hook()
        self.teacher()
        self.cloning()
        self.tube()
        self.dagger()
        self.stall()
        end_act(self)
        with self.say("A cloned policy copies where the teacher went. When its own errors take it somewhere else, "
                      "it has nothing to copy.") as tr:
            takeaway(self, "Cloning copies where the teacher went, not how to recover.", keep=[self.header],
                     hold=max(2.0, tr.duration - 1.2))
        with self.say("This policy fills the plan and control boxes, from the true state to a motion command. Next, "
                      "the policy predicts a whole chunk of motion at once. Does that carry the hand past the "
                      "stall?"):
            self.outro()

    def outro(self):
        """The loop with plan and control lit: the policy is handed the true state, so it neither senses nor
        estimates.  (style.loop_outro(self, 16) would light LOOP[16], sense to control, as Part 1's table has it;
        see the Part 16 report.)"""
        clear_act(self)
        title = fit(T(f"Part 16 · {PARTS[15]}", size=40))
        dark = loop_diagram()
        VGroup(title, dark).arrange(DOWN, buff=0.45).move_to(ORIGIN)
        lit = loop_diagram({"plan", "control"}).move_to(dark)
        self.play(FadeIn(title, shift=0.2 * DOWN), FadeIn(dark), run_time=1.2)
        self.play(*[Transform(dark.boxes[k], lit.boxes[k]) for k in ("plan", "control")], run_time=1)
        self.wait(3)

    # ------------------------------------------------------------------------------------- hook
    def flipbook(self, frames, where, height, seconds):
        """Play rendered frames in place for `seconds`; returns the last frame's mobject (left on screen)."""
        shown = picture(frames[0], height).move_to(where)
        self.add(shown)
        for f in frames[1:]:
            nxt = picture(f, height).move_to(where)
            self.remove(shown)
            self.add(nxt)
            shown = nxt
            self.wait(seconds / (len(frames) - 1))
        return shown

    def hook(self):
        where, height = np.array([-3.0, -0.4, 0]), 5.6
        first = picture(FRAMES[0], height).move_to(where)
        caption = VGroup(T("one demonstration", size=36), label(f"{N_STEPS0} steps, 4 numbers each", size=28))
        caption.arrange(DOWN, buff=0.2).move_to([3.3, 1.2, 0])
        with self.say("This robot arm is putting a red cube in a yellow zone. Nobody wrote a reward for it: the "
                      "motion comes from a short program that can see where everything is.") as tr:
            self.play(FadeIn(first), FadeIn(caption), run_time=1.0)
            self.remove(first)
            self.last_frame = self.flipbook(FRAMES, where, height, max(3.0, tr.get_remaining_duration() - 0.3))
        question = fit(T("Can a network learn the task by copying?", size=38, color=LIT_C), 6.0).move_to([3.3, -1.0, 0])
        with self.say("Writing this task as a reward is hard. Showing it is easy. So can a network learn the task "
                      "just by copying the demonstrations?") as tr:
            self.wait(max(0.1, tr.get_remaining_duration() - 1.6))
            self.play(Write(question), run_time=1.5)
        self.wait(0.6)
        end_act(self)

    # ------------------------------------------------------------------------------------- act 1: the teacher
    def teacher(self):
        names = [("teacher: waypoints", REF_C), ("hand motion", X_C),
                 ("inverse kinematics  (Part 4)", INK), ("joint targets", Q_C), ("PD servos  (Part 6)", INK),
                 ("physics", MUTED)]
        stack = VGroup(*[block(n, c, width=5.0, height=0.62, size=28) for n, c in names]).arrange(DOWN, buff=0.28)
        stack.move_to([-3.75, -0.35, 0])
        arrows = VGroup(*[Arrow(a.get_bottom(), b.get_top(), buff=0.04, color=MUTED, stroke_width=3,
                                tip_length=0.14) for a, b in zip(stack[:-1], stack[1:])])
        with self.say("The teacher is your own controller. Every step it picks a waypoint from the simulator's true "
                      "state, and Part four's inverse kinematics turns the hand motion into joint targets for the "
                      "servos.") as tr:
            self.play(FadeIn(stack[0]), run_time=0.8)
            for k in range(1, len(stack)):
                self.play(GrowArrow(arrows[k - 1]), FadeIn(stack[k], shift=0.1 * DOWN),
                          run_time=max(0.5, (tr.get_remaining_duration() - 0.6) / (len(stack) - 1)))

        # one step of a demonstration as a training pair
        row = OBS_ALL[30]
        cells = VGroup(*[Square(0.27).set_stroke(MUTED, 1.5).set_fill(INK, 0.15 + 0.6 * min(1, abs(v)))
                         for v in row]).arrange(RIGHT, buff=0.03)
        cells.move_to([2.95, 1.9, 0])                                    # 21 cells, 6.3 wide: x from -0.2 to 6.1
        cells_tag = label("21 numbers: the state and the task", size=26).next_to(cells, UP, buff=0.18)
        net = block("network", LEARN_C, width=2.6, height=0.9, size=32).move_to([3.3, 0.4, 0])
        acts = VGroup(*[Square(0.56).set_stroke(X_C if i < 3 else INK, 2).set_fill(X_C if i < 3 else INK, 0.2)
                        for i in range(4)]).arrange(RIGHT, buff=0.08).move_to([3.3, -1.1, 0])
        act_names = VGroup(*[T(n, size=26, color=X_C if i < 3 else INK).move_to(acts[i])
                             for i, n in enumerate(["dx", "dy", "dz", "g"])])
        acts_tag = label("4 numbers: move the hand, close or open", size=26).next_to(acts, DOWN, buff=0.18)
        a1 = Arrow(cells.get_bottom(), net.get_top(), buff=0.1, color=MUTED, stroke_width=3, tip_length=0.16)
        a2 = Arrow(net.get_bottom(), acts.get_top(), buff=0.1, color=MUTED, stroke_width=3, tip_length=0.16)
        with self.say("Each step of a demonstration becomes one training pair: twenty one numbers that describe the "
                      "scene, and the four numbers the teacher chose: how far to move the hand, and whether to "
                      "close the fingers.") as tr:
            self.play(Indicate(stack[0], color=REF_C, scale_factor=1.04), run_time=1.0)
            self.play(FadeIn(cells), FadeIn(cells_tag), run_time=1.2)
            self.wait(max(0.1, tr.get_remaining_duration() - 3.6))
            self.play(FadeIn(acts), FadeIn(act_names), FadeIn(acts_tag), run_time=1.2)
            self.play(GrowArrow(a1), FadeIn(net), GrowArrow(a2), run_time=1.4)
        policy = block("policy: a network", LEARN_C, width=5.0, height=0.62, size=28).move_to(stack[0])
        with self.say("Behaviour cloning is plain regression on those pairs. Then the trained network takes the "
                      "teacher's place and drives the arm on layouts it has never seen.") as tr:
            self.play(Indicate(net, color=LEARN_C, scale_factor=1.08), run_time=1.5)
            self.wait(max(0.1, tr.get_remaining_duration() - 2.0))
            self.play(Transform(stack[0], policy), run_time=1.5)
        self.wait(0.5)
        end_act(self)

    def cloning(self):
        x_of = {n: i for i, n in enumerate(SIZES)}
        ax = Axes(x_range=[0, len(SIZES) - 1, 1], y_range=[0, 1, 0.5], x_length=7.6, y_length=4.2, tips=False,
                  axis_config={"color": MUTED, "stroke_width": 2, "include_ticks": False}).move_to([0.6, -0.2, 0])
        ticks = VGroup(*[T(str(n), size=28, color=MUTED).next_to(ax.c2p(i, 0), DOWN, buff=0.2)
                         for i, n in enumerate(SIZES)])
        x_tag = label("demonstrations", size=28).next_to(ticks, DOWN, buff=0.2)
        y_ticks = VGroup(*[T(f"{v:.0%}".replace("%", " %"), size=26, color=MUTED).next_to(ax.c2p(0, v), LEFT, buff=0.2)
                           for v in (0.5, 1.0)])
        y_tag = label("success", size=28).next_to(y_ticks, UP, buff=0.3).align_to(y_ticks, RIGHT)
        dots = VGroup(*[Dot(ax.c2p(x_of[n], v), radius=0.07, color=LEARN_C).set_opacity(0.55)
                        for n, row in zip(SIZES, SUCCESS) for v in row])
        line = polyline([ax.c2p(i, m) for i, m in enumerate(MEAN)], LEARN_C, 5)
        top = T(pct(MEAN[-1]), size=44, color=LEARN_C).next_to(ax.c2p(len(SIZES) - 1, MEAN[-1]), UP, buff=0.35)
        low = T(pct(MEAN[1]), size=44, color=LEARN_C).next_to(ax.c2p(1, MEAN[1]), UP, buff=0.35)
        note = label("three training seeds per point, 100 new layouts each", size=26).move_to([0.6, 2.75, 0])
        with self.say("With three hundred demonstrations it succeeds about four times in five. With twenty, almost "
                      "never. Why does the small dataset fail so completely?") as tr:
            self.play(Create(ax), FadeIn(ticks), FadeIn(x_tag), FadeIn(y_ticks), FadeIn(y_tag), FadeIn(note),
                      run_time=1.2)
            self.play(LaggedStart(*[FadeIn(d, scale=0.5) for d in dots], lag_ratio=0.08), Create(line), run_time=2.5)
            self.play(FadeIn(top, shift=0.2 * UP), run_time=0.8)
            self.wait(max(0.1, tr.get_remaining_duration() - 2.6))
            self.play(FadeIn(low, shift=0.2 * UP), run_time=0.8)
            self.play(Indicate(low, color=EMPH, scale_factor=1.2), run_time=1.2)
        self.wait(0.5)
        end_act(self)

    # ------------------------------------------------------------------------------------- act 2: the tube
    def tube(self):
        axes = side_axes([-2.2, -0.45, 0])
        demos = VGroup(*[path_on(axes, p, REF_C, 2.5, 0.55) for p in TUBE])
        tube_tag = label("20 demonstrations", size=28, color=REF_C).move_to([3.9, 2.4, 0])
        tag_line = Line(tube_tag.get_left() + 0.1 * LEFT, axes.at([15, 22]), color=MUTED, stroke_width=2)
        with self.say("Look at the task from the side: how far the hand is from the cube, and how high it is. Every "
                      "demonstration comes in from above, lines up over the cube, and drops straight onto it. "
                      "Together they form a narrow tube.") as tr:
            self.play(Create(axes.ax), FadeIn(axes[1:]), run_time=1.2)
            self.wait(max(0.1, tr.get_remaining_duration() - 4.6))
            self.play(LaggedStart(*[Create(d) for d in demos], lag_ratio=0.1), run_time=3.0)
            self.play(FadeIn(tube_tag), Create(tag_line), run_time=0.8)

        k = PARKED[0]
        path = PATHS_20[k]
        clipped = path[(path[:, 1] <= 26) & (path[:, 0] <= 24)]
        n = len(clipped)
        dot = Dot(axes.at(clipped[0]), radius=0.1, color=LEARN_C)
        trail = polyline([axes.at(clipped[0]), axes.at(clipped[0])], LEARN_C, 5)
        learner_tag = label("learner, cloned from them", size=28, color=LEARN_C).move_to([3.9, 1.6, 0])

        def grow(m, alpha):
            i = max(1, int(round(alpha * (n - 1))))
            m.set_points_as_corners([axes.at(p) for p in clipped[:i + 1]])

        first_leave = int(np.argmax(gap(clipped) > 1.5))
        with self.say("Now the learner trained on those twenty. It starts inside the tube. But each action is "
                      "slightly off, so the next state is slightly outside the data, and the next action is "
                      "worse.") as tr:
            self.play(FadeIn(dot), FadeIn(learner_tag), run_time=0.8)
            self.add(trail)
            alpha = first_leave / (n - 1)
            self.play(UpdateFromAlphaFunc(trail, lambda m, a: grow(m, a * alpha)),
                      MoveAlongPath(dot, polyline([axes.at(p) for p in clipped[:first_leave + 1]], LEARN_C)),
                      rate_func=linear, run_time=max(2.0, tr.get_remaining_duration() - 0.3))
        others = VGroup(*[path_on(axes, PATHS_20[j], LEARN_C, 2.5, 0.6) for j in PARKED[1:]])
        ends = VGroup(*[Dot(axes.at(PATHS_20[j][-1]), radius=0.09, color=EMPH) for j in PARKED])
        region = Rectangle(width=axes.at([14, 0])[0] - axes.at([2, 0])[0], height=axes.at([0, 3.5])[1] - axes.at([0, 0])[1])
        region.set_stroke(EMPH, 2).set_fill(EMPH, 0.08).move_to((axes.at([2, 0]) + axes.at([14, 3.5])) / 2)
        region_tag = label("no demonstration down here", size=26, color=EMPH).next_to(region, RIGHT, buff=0.2)
        with self.say("The errors compound. The hand comes down beside the cube, somewhere no demonstration ever "
                      "went, and there it stays. Nothing in the data says how to get back.") as tr:
            self.play(UpdateFromAlphaFunc(trail, lambda m, a: grow(m, alpha + a * (1 - alpha))),
                      MoveAlongPath(dot, polyline([axes.at(p) for p in clipped[first_leave:]], LEARN_C)),
                      rate_func=linear, run_time=2.5)
            self.play(Create(region), FadeIn(region_tag), run_time=1.0)
            self.play(LaggedStart(*[Create(o) for o in others], lag_ratio=0.3), FadeIn(ends), run_time=2.0)
            self.wait(max(0.1, tr.get_remaining_duration() - 1.2))
            self.play(Indicate(ends, color=EMPH, scale_factor=1.4), run_time=1.2)
        self.wait(0.5)
        self.tube_stage = (axes, demos, trail, others, ends, region, region_tag, dot, tube_tag, tag_line, learner_tag)
        end_act(self)

    # ------------------------------------------------------------------------------------- act 3: DAgger
    def dagger(self):
        axes = side_axes([-2.2, -0.45, 0])
        demos = VGroup(*[path_on(axes, p, REF_C, 2.0, 0.3) for p in TUBE])
        steps = VGroup(*[T(t, size=28) for t in ("1. run the learner", "2. ask the teacher in every state",
                                                 "3. add the answers, retrain, repeat")]).arrange(DOWN, buff=0.25,
                                                                                                 aligned_edge=LEFT)
        steps.move_to([4.0, 2.2, 0])
        paths = VGroup(*[path_on(axes, side_view(s), LEARN_C, 2.5, 0.8) for s, _ in LABELLED])
        arrows = VGroup()
        for s, l in LABELLED:
            pts, vec = side_view(s), label_arrows(s, l)
            for i in range(0, len(s), 6):
                p = pts[i]
                if p[0] > 23 or p[1] > 25:
                    continue
                tip = p + 1.6 * vec[i]                                   # drawn 1.6 times longer, to be visible
                arrows.add(Arrow(axes.at(p), axes.at(tip), buff=0, color=REF_C, stroke_width=3, tip_length=0.12,
                                 max_tip_length_to_length_ratio=0.4))
        legend = VGroup(VGroup(Line(ORIGIN, 0.5 * RIGHT, color=LEARN_C, stroke_width=4), label("the learner's states", size=26, color=LEARN_C)).arrange(RIGHT, buff=0.2),
                        VGroup(Arrow(ORIGIN, 0.5 * RIGHT, buff=0, color=REF_C, stroke_width=3, tip_length=0.12), label("the teacher's answers", size=26, color=REF_C)).arrange(RIGHT, buff=0.2))
        legend.arrange(DOWN, buff=0.2, aligned_edge=LEFT).move_to([4.0, 0.2, 0])
        with self.say("DAgger fixes the data, not the network. Run the learner, and in every state it visits, ask "
                      "the teacher what it would have done. Add those answers to the dataset, retrain, and "
                      "repeat.") as tr:
            self.play(Create(axes.ax), FadeIn(axes[1:]), FadeIn(demos), run_time=1.0)
            self.play(FadeIn(steps[0]), LaggedStart(*[Create(p) for p in paths], lag_ratio=0.2), FadeIn(legend[0]),
                      run_time=2.0)
            self.play(FadeIn(steps[1]), LaggedStart(*[GrowArrow(a) for a in arrows], lag_ratio=0.02),
                      FadeIn(legend[1]), run_time=3.0)
            self.wait(max(0.1, tr.get_remaining_duration() - 1.0))
            self.play(FadeIn(steps[2]), run_time=1.0)
        low = [a for a in arrows if a.get_start()[1] < axes.at([0, 7.0])[1] and a.get_start()[0] > axes.at([2, 0])[0]]
        with self.say("Low and beside the cube, the teacher says: open the fingers, rise first, then move over. "
                      "Those are exactly the pairs the demonstrations lacked.") as tr:
            self.play(LaggedStart(*[Indicate(a, color=EMPH, scale_factor=1.3) for a in low], lag_ratio=0.05),
                      run_time=max(2.0, tr.get_remaining_duration() - 0.5))
        end_act(self)

        # the run of the shipped DAgger: round by round
        rounds = len(LOG["parked"])
        ax = Axes(x_range=[0, rounds - 1, 1], y_range=[0, 1, 0.5], x_length=6.4, y_length=3.9, tips=False,
                  axis_config={"color": MUTED, "stroke_width": 2, "include_ticks": False}).move_to([-1.6, -0.5, 0])
        ticks = VGroup(*[T(str(r), size=28, color=MUTED).next_to(ax.c2p(r, 0), DOWN, buff=0.2) for r in range(rounds)])
        x_tag = label("round of DAgger", size=28).next_to(ticks, DOWN, buff=0.2)
        y_ticks = VGroup(*[T(f"{v:.0%}".replace("%", " %"), size=26, color=MUTED).next_to(ax.c2p(0, v), LEFT, buff=0.2)
                           for v in (0.5, 1.0)])
        series = [("parked beside the cube", "parked", EMPH), ("passed over the cube", "above", LEARN_C),
                  ("success", "success", INK)]
        lines = VGroup(*[polyline([ax.c2p(r, LOG[key][r]) for r in range(rounds)], c, 5) for _, key, c in series])
        names = VGroup(*[label(n, size=28, color=c) for n, _, c in series])
        for nm, (_, key, _) in zip(names, series):
            nm.next_to(ax.c2p(rounds - 1, LOG[key][-1]), RIGHT, buff=0.25)
        names[2].next_to(ax.c2p(rounds - 1, LOG["success"][-1]), RIGHT, buff=0.25).shift(0.12 * DOWN)
        names[0].next_to(ax.c2p(rounds - 1, LOG["parked"][-1]), RIGHT, buff=0.25).shift(0.12 * UP)
        start = T(pct(LOG["parked"][0]), size=40, color=EMPH).next_to(ax.c2p(0, LOG["parked"][0]), UR, buff=0.15)
        end = T(pct(LOG["parked"][-1]), size=40, color=EMPH).next_to(ax.c2p(rounds - 1, LOG["parked"][-1]), UP, buff=0.5)
        end.shift(0.6 * LEFT)
        with self.say("With the teacher's labels, the hand parks beside the cube less often than plain cloning, "
                      "and it comes to pass over the cube in most episodes.") as tr:
            self.play(Create(ax), FadeIn(ticks), FadeIn(x_tag), FadeIn(y_ticks), run_time=1.0)
            self.play(Create(lines[0]), FadeIn(names[0]), FadeIn(start), run_time=2.0)
            self.play(FadeIn(end), run_time=0.6)
            self.wait(max(0.1, tr.get_remaining_duration() - 2.0))
            self.play(Create(lines[1]), FadeIn(names[1]), run_time=2.0)
        i100 = list(SIZES).index(100)
        compare = VGroup(T(f"DAgger: {LOG['dataset_size'][-1]:,} labels, success {pct(LOG['success'][-1])}", size=30),
                         T(f"100 fresh demonstrations: {CURVE['rows'][i100]:,} labels, success {pct(MEAN[i100])}",
                           size=30)).arrange(DOWN, buff=0.25, aligned_edge=LEFT)
        fit(compare, 12.6).move_to([0, 2.45, 0])
        with self.say("But it still does not grasp. Success stays near zero, while a hundred fresh demonstrations, "
                      "with fewer labels than DAgger collected, already succeed about four times in ten.") as tr:
            self.play(Create(lines[2]), FadeIn(names[2]), run_time=1.5)
            self.play(FadeIn(compare[0], shift=0.2 * DOWN), run_time=1.0)
            self.play(FadeIn(compare[1], shift=0.2 * DOWN), run_time=1.0)
            self.wait(max(0.1, tr.get_remaining_duration() - 1.2))
            self.play(Indicate(compare[1], color=EMPH, scale_factor=1.05), run_time=1.2)
        self.wait(1.0)
        end_act(self)

    # ------------------------------------------------------------------------------------- act 4: the stall
    def stall(self):
        m = METRICS_300
        rows = [("learner alone", m["success"]), ("teacher decides the grip", m["expert_grip"]["success"]),
                ("teacher moves the hand", m["expert_motion"]["success"])]
        table = VGroup(*[VGroup(T(n, size=32), T(pct(v), size=40, color=LEARN_C if i == 0 else INK))
                         for i, (n, v) in enumerate(rows)])
        for i, r in enumerate(table):
            y = 1.3 - 0.9 * i
            r[0].move_to([1.0, y, 0], aligned_edge=RIGHT)
            r[1].move_to([1.5, y, 0], aligned_edge=LEFT)
        seeds = SUCCESS[list(SIZES).index(300)]
        head = VGroup(label("success of one policy cloned from 300 demonstrations, 100 new layouts", size=28),
                      label(f"(its three training seeds: {pct(seeds.min())} to {pct(seeds.max())})", size=26))
        head.arrange(DOWN, buff=0.12).move_to([0, 2.55, 0])
        stall_text = T(f"{pct(m['stalled'])} of the episodes: the hand stops just above the cube, fingers open",
                       size=30, color=EMPH)
        fit(stall_text, 12.6).move_to([0, -2.4, 0])
        with self.say("With three hundred demonstrations the hand reaches the cube, and most of the failures left "
                      "are stalls: the hand stops just above the cube, fingers open, until time runs out.") as tr:
            self.play(FadeIn(head), FadeIn(table[0]), run_time=1.2)
            self.wait(max(0.1, min(2.5, tr.get_remaining_duration() - 4.0)))   # the stall text as "stalls" is said
            self.play(FadeIn(stall_text, shift=0.2 * UP), run_time=1.2)
            self.wait(max(0.1, tr.get_remaining_duration() - 1.2))
            self.play(Indicate(stall_text, color=EMPH, scale_factor=1.04), run_time=1.2)
        box = SurroundingRectangle(table[2], color=EMPH, buff=0.15, stroke_width=3)
        with self.say("Swap in the teacher for one part at a time. If the teacher decides the grip, success does not "
                      "improve. If the teacher moves the hand, it succeeds in almost every episode. So the "
                      "problem is the motion.") as tr:
            self.play(FadeOut(stall_text), run_time=0.5)
            self.play(FadeIn(table[1], shift=0.2 * DOWN), run_time=1.0)
            self.wait(max(0.1, tr.get_remaining_duration() - 4.0))
            self.play(FadeIn(table[2], shift=0.2 * DOWN), run_time=1.0)
            self.play(Create(box), run_time=1.0)
        self.wait(0.5)
        end_act(self)

        # the probe: the learner's motion and grip outputs against the hand's height over the cube
        ax = Axes(x_range=[-1, 1, 1], y_range=[-0.5, 4, 1], x_length=5.6, y_length=5.0, tips=False,
                  axis_config={"color": MUTED, "stroke_width": 2, "include_ticks": False}).move_to([-3.0, -0.4, 0])
        zero = DashedLine(ax.c2p(0, -0.5), ax.c2p(0, 4), color=MUTED, stroke_width=2, dash_length=0.08)
        x_tags = VGroup(label("descend / open", size=26).next_to(ax.c2p(-0.6, -0.5), DOWN, buff=0.2),
                        label("rise / close", size=26).next_to(ax.c2p(0.6, -0.5), DOWN, buff=0.2))
        y_tag = label("hand height above the cube", size=26).rotate(PI / 2).next_to(ax, LEFT, buff=0.25)
        motion = polyline([ax.c2p(v, 100 * h) for v, h in zip(DZ, HEIGHTS)], LEARN_C, 5)
        grip = DashedVMobject(polyline([ax.c2p(v, 100 * h) for v, h in zip(GRIP, HEIGHTS)], INK, 4), num_dashes=40)
        names = VGroup(label("motion output", size=28, color=LEARN_C), label("grip output", size=28, color=INK))
        keys = VGroup(Line(ORIGIN, 0.6 * RIGHT, color=LEARN_C, stroke_width=5),
                      DashedLine(ORIGIN, 0.6 * RIGHT, color=INK, stroke_width=4, dash_length=0.1))
        for key, name in zip(keys, names):                               # a small legend under the teacher's line
            name.next_to(key, RIGHT, buff=0.2)
        names = VGroup(*[VGroup(k, n) for k, n in zip(keys, names)]).arrange(DOWN, buff=0.2, aligned_edge=LEFT)
        names.move_to([3.4, 1.2, 0])
        stop_line = DashedLine(ax.c2p(-1, 100 * STOP), ax.c2p(1, 100 * STOP), color=LEARN_C, stroke_width=2.5)
        close_line = DashedLine(ax.c2p(-1, 100 * CLOSE), ax.c2p(1, 100 * CLOSE), color=INK, stroke_width=2.5)
        stop_tag = label(f"the hand stops at {100 * STOP:.1f} cm", size=28, color=LEARN_C)
        close_tag = label(f"fingers close below {100 * CLOSE:.1f} cm", size=28, color=INK)
        stop_tag.next_to(ax.c2p(1, 100 * STOP), RIGHT, buff=0.3)
        close_tag.next_to(ax.c2p(1, 100 * CLOSE), RIGHT, buff=0.3)
        gap_brace = BraceBetweenPoints(ax.c2p(1, 100 * CLOSE) + 0.08 * RIGHT, ax.c2p(1, 100 * STOP) + 0.08 * RIGHT,
                                       direction=RIGHT, color=EMPH)
        gap_brace.shift(0.1 * RIGHT)
        stop_tag.next_to(gap_brace, RIGHT, buff=0.2).shift(0.35 * UP)
        close_tag.next_to(gap_brace, RIGHT, buff=0.2).shift(0.35 * DOWN)
        expert = VGroup(label("the teacher: descend slowly,", size=28, color=REF_C),
                        label("then stop and close", size=28, color=REF_C)).arrange(DOWN, buff=0.12, aligned_edge=LEFT)
        expert.move_to([3.6, 2.3, 0])
        with self.say("The teacher slows down as it arrives, then stops and closes. Regression rounds that corner "
                      "off.") as tr:
            self.play(Create(ax), FadeIn(zero), FadeIn(x_tags), FadeIn(y_tag), FadeIn(expert), run_time=1.2)
            self.play(Create(motion), FadeIn(names[0]), run_time=1.5)
            self.play(Create(grip), FadeIn(names[1]), run_time=max(1.0, tr.get_remaining_duration() - 0.2))
        with self.say("In a stall, the network's motion reaches zero a few millimetres above the height where its "
                      "grip would close. So the hand hovers there, fingers open, for ever.") as tr:
            self.play(Create(stop_line), run_time=0.8)
            self.play(Create(close_line), run_time=0.8)
            self.play(GrowFromCenter(gap_brace), FadeIn(stop_tag), FadeIn(close_tag), run_time=1.2)
            self.wait(max(0.1, tr.get_remaining_duration() - 1.2))
            self.play(Indicate(stop_tag, color=EMPH, scale_factor=1.1), run_time=1.2)
        self.wait(1.0)
