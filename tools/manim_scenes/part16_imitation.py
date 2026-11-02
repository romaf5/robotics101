"""Part 16 - imitation: behaviour cloning and DAgger.

Hook: a demonstration of pick-and-place, and the question whether a network can learn the task by copying.  Act 1:
the teacher (waypoints from the true state, Part 4's inverse kinematics, the PD servos), one step of a
demonstration as a training pair, cloning as regression, success against the number of demonstrations and its
spread over training seeds.  Act 2: the side view in which the demonstrations form a tube, drawn one demonstration
at a time, and the learner cloned from 20 of them leaving it and parking beside the cube.  Act 3: DAgger's labels on
the learner's states pointing back, and DAgger against cloning trained just as long: over the cube far more often,
parked a little less often, and no grasp.  Act 4: the stall of cloning from 300 demonstrations, shown acting (the
rendered arm and the recorded hand paths), the hybrid test that blames the motion, the teacher's labels beside the
network's outputs (one reading of the stall), and the push test.  Takeaway, then the loop with plan and control lit.

Every picture and number is computed at render time: the demonstration and the learners' episodes are replayed and
rendered by MuJoCo, the learners run in the simulator, the curves and logs are read from the shipped checkpoints.
The facts the narration states in words are asserted below.
"""
from style import *
import re
from r101.envs.tabletop import ACTION_STEP, CUBE_COLOURS, TASKS, ZONE_COLOURS, PickPlace
from r101.expert import PickPlaceExpert, relabel
from r101.learn import hub
from r101.learn.bc import dagger_episode, eval_seeds, evaluate_pick, load_bc, pick_dataset, pick_features
import mujoco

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


def above_centre(states):
    """Hand height above the target cube's centre, in centimetres."""
    states = np.atleast_2d(states)
    return 100 * (states[:, 2] - states[:, 6])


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

# ---- Act 1: success against the number of demonstrations (pick_bc_curve.pt), and 300 on every seed the file holds
_curve_file = hub.load_checkpoint("pick_bc_curve.pt")
CURVE, CURVE_CONFIG = _curve_file["metrics"], _curve_file["config"]
SIZES, SUCCESS = np.array(CURVE["sizes"]), np.array(CURVE["success"])
MEAN = SUCCESS.mean(1)
_more = CURVE.get("more_seeds_300")
SEEDS_300 = np.array(_more["success"] if isinstance(_more, dict) and "success" in _more else SUCCESS[-1], float)
MEAN_300 = float(SEEDS_300.mean())
assert SIZES[-1] == 300 and 0.72 <= MEAN_300 <= 0.86                  # "about four times in five"
assert SEEDS_300.max() - SEEDS_300.min() >= 0.1                         # "depending on the training seed"
assert MEAN[list(SIZES).index(20)] < 0.03                               # "with twenty, almost never"

# ---- Act 2: the tube of 20 demonstrations and the learner cloned from them, on 10 new layouts
POLICY_20, *_, METRICS_20 = load_bc(hub.require("pick_bc_20.pt"), device="cpu")
TUBE = [side_view(DEMOS["state"][DEMOS["episode"] == e]) for e in range(20)]
RUNS_20 = evaluate_pick(POLICY_20, 10, seed=EVAL_SEED)["episodes"]
PATHS_20 = [side_view(r["states"]) for r in RUNS_20]
PARKED = [k for k, r in enumerate(RUNS_20) if r["parked"]]
assert len(PARKED) >= 2 and not any(r["success"] for r in RUNS_20)       # "the hand comes down beside the cube"
_all_tube = np.concatenate(TUBE)
# "comes in from above, lines up over the cube, and drops straight onto it": demonstration 0 ends its approach over
# the cube (within 1 cm sideways) and only then goes below 5 cm
_d0 = TUBE[0]
assert _d0[0, 1] > 15 and _d0[np.argmax(_d0[:, 1] < 5.0), 0] < 1.0
GRASP0 = int(np.argmax(np.asarray(ACTIONS0)[:, 3] > 0))                 # the step at which demonstration 0 closes
TRACE0 = _d0[:GRASP0 + 1]                                               # the traced part: in, over the cube, down
assert TRACE0[-1, 0] < 1.0 and TRACE0[-1, 1] < 4.0 and np.all(np.diff(TRACE0[-15:, 1]) <= 0.05)   # ends on the cube


def gap(path):
    """Distance (cm) from each point of a side-view path to the nearest demonstrated point."""
    return np.sqrt(((path[:, None] - _all_tube[None]) ** 2).sum(-1)).min(1)


for k in PARKED:                                                         # "it starts inside the tube", then leaves it
    assert gap(PATHS_20[k])[:5].max() < 1.5 and gap(PATHS_20[k])[-1] > 2.0
    assert PATHS_20[k][-1, 1] < 1.5 and PATHS_20[k][-1, 0] > 2.0         # parked: at the table, beside the cube
LOW_DEMO = np.concatenate([p[p[:, 1] < 3.0] for p in TUBE])
assert LOW_DEMO[:, 0].max() < 1.5                                        # "no demonstration ever went" low and beside

# ---- Act 3: DAgger's labels on the learner's states (the 6 layouts of the notebook's figure), and the shipped run
_rng, _env3 = np.random.default_rng(0), PickPlace()
LABELLED = []
for e, s in enumerate(eval_seeds(6, EVAL_SEED)):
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
CLOSED_LOW = _closed[::6, :2]                                            # where the answer is "open the fingers"
_high = np.concatenate([np.column_stack([side_view(s), label_arrows(s, l)]) for s, l in LABELLED])
_high = _high[(_high[:, 1] >= 7.0) & (_high[:, 0] > 2.0)]
assert np.mean(_high[:, 2] < 0) > 0.5                                   # "then move over": higher up, towards the cube
_, _, _, DAGGER_CONFIG, DAGGER = load_bc(hub.require("pick_dagger.pt"), device="cpu")
LOG, MATCHED = DAGGER["log"], DAGGER["matched"]
# Which layouts each number comes from: dagger scores every round on layouts of its own training seed; the final
# policy, cloning trained as long and the cloning curve are all scored on the same layouts.
_rounds_on = re.fullmatch(r"eval_seeds\((\d+), (\d+)\).*", DAGGER["log_evaluation"])
ROUND_N = int(_rounds_on.group(1))                                       # "DAgger's own evaluation ... 100 layouts"
assert _rounds_on.group(2) == str(DAGGER_CONFIG["seed"])
COMMON_N = DAGGER["episodes"]                                           # "on the same 100 layouts"
_common = f"eval_seeds({COMMON_N}, {EVAL_SEED})"
assert DAGGER_CONFIG["evaluation"]["layouts"] == CURVE_CONFIG["evaluation"]["layouts"] == _common
assert MATCHED["episodes"] == COMMON_N and DAGGER_CONFIG["seed"] != EVAL_SEED
assert MATCHED["adam_steps"] == DAGGER["adam_steps"]                    # "cloning trained just as long"
ROUND0_STEPS = DAGGER_CONFIG["epochs"] * -(-LOG["dataset_size"][0] // DAGGER_CONFIG["batch_size"])
assert ROUND0_STEPS * 5 < MATCHED["adam_steps"]                          # round 0 is cloning trained far less
SEED_RUNS = DAGGER["seed_runs"]
assert LOG["above"][-1] >= 0.75 and DAGGER["above"] >= 0.75              # "passes over the cube in most episodes"
assert DAGGER["above"] - MATCHED["above"] >= 0.3 and min(SEED_RUNS["above_gain"]) >= 0.3   # "far more often"
assert DAGGER["parked_drop"] > 0 and min(SEED_RUNS["parked_drop"]) > 0  # "parks ... less often than that cloning"
assert DAGGER["success"] <= 0.03 and MATCHED["success"] <= 0.05 and max(LOG["success"]) <= 0.03   # "near zero"
_i100 = list(SIZES).index(100)
assert CURVE["rows"][_i100] < LOG["dataset_size"][-1] and 0.35 <= MEAN[_i100] <= 0.5   # "a hundred ... fewer labels"

# ---- Act 4: cloning from 300 demonstrations: stalls, the hybrid test, the probe of one low stall, the push test
POLICY_300, *_, METRICS_300 = load_bc(hub.require("pick_bc_300.pt"), device="cpu")
assert METRICS_300["expert_grip"]["success"] <= METRICS_300["success"]  # "the grip: success does not improve"
assert METRICS_300["expert_motion"]["success"] == 1.0                  # "it succeeds in every episode"
assert METRICS_300["reached"] >= 0.9                                    # "the hand reaches the cube"
assert METRICS_300["stalled"] > 0.5 * (1 - METRICS_300["success"])      # "most of the failures left are stalls"
RUNS_300 = evaluate_pick(POLICY_300, 20, seed=EVAL_SEED)["episodes"]
STALLS = [r for r in RUNS_300 if stalled(r)]
LOW_STALLS = [r for r in STALLS if above_centre(r["states"][-1])[0] < 3.0]
assert LOW_STALLS
OK_RUNS = [r for r in RUNS_300 if r["success"]]

# The teacher near the cube: every step of the 300 demonstrations up to its first "close", hand within 1 cm of the
# cube sideways and below 4 cm above its centre.  Its motion label against height, its grip label, where it closes.
_upto, _close_h = np.zeros(len(DEMOS["episode"]), dtype=bool), []
for e in range(int(DEMOS["episode"].max()) + 1):
    rows = np.flatnonzero(DEMOS["episode"] == e)
    first = rows[np.argmax(DEMOS["action"][rows, 3] > 0)]
    _upto[rows[0]:first + 1] = True
    _close_h.append(above_centre(DEMOS["state"][first])[0])
CLOSE_H = float(np.median(_close_h))                                    # cm above the cube's centre
_th = above_centre(DEMOS["state"])
_near = _upto & (np.linalg.norm(DEMOS["state"][:, 0:2] - DEMOS["state"][:, 4:6], axis=1) < 0.01) & (_th < 4.0)
TEACHER = np.column_stack([DEMOS["action"][_near, 2], DEMOS["action"][_near, 3], _th[_near]])
GRIP_OPEN = TEACHER[TEACHER[:, 1] < 0, 2]                               # heights at which the label says "open"
GRIP_CLOSE = TEACHER[TEACHER[:, 1] > 0, 2]                              # ... and "close"
assert GRIP_CLOSE.max() < GRIP_OPEN.min() + 0.3                         # the teacher's grip label is a step in height
assert np.all(TEACHER[TEACHER[:, 1] > 0, 0] == 0)                       # "then stops and closes"
_slow = TEACHER[(TEACHER[:, 1] < 0)]
assert np.corrcoef(_slow[:, 0], _slow[:, 2])[0, 1] < -0.9               # "slows down as it arrives"

# The push test: stored in pick_bc_300.pt by the registry (200 layouts) when the file holds it; otherwise run here on
# the low stalls of the 20 episodes above.
_push = METRICS_300.get("stall_push")
if isinstance(_push, dict) and "succeeded" in _push:
    PUSH = {"stored": True, "source": f"{_push['episodes']} layouts", "low": _push["stalled_low"], "high": _push["stalled_high"],
            "down": _push["succeeded"]["-10"], "half": _push["succeeded"].get("-5"), "up": _push["succeeded"]["10"],
            "rest": 100 * np.array(_push["low_rest_height_m"])}
else:
    _env4 = PickPlace()

    def _pushed(run, push_cm, after_still=5):
        s = run["states"]
        moving = np.flatnonzero(np.linalg.norm(s[:, :3] - s[-1, :3], axis=1) >= 0.005)
        t_push = (moving[-1] + 1 if len(moving) else 0) + after_still
        obs, done = _env4.reset(seed=run["seed"], task=run["task"]), False
        while not done:
            a = np.array(POLICY_300(pick_features(obs)), dtype=float)
            if _env4.steps == t_push:
                a[:3] = [0.0, 0.0, push_cm / 100 / ACTION_STEP]
            obs, _, done, info = _env4.step(a)
        return bool(info["success"])

    PUSH = {"stored": False, "source": f"{len(RUNS_300)} layouts", "low": len(LOW_STALLS), "high": len(STALLS) - len(LOW_STALLS),
            "down": sum(_pushed(r, -1.0) for r in LOW_STALLS), "half": None,
            "up": sum(_pushed(r, 1.0) for r in LOW_STALLS),
            "rest": np.array([above_centre(r["states"][-1])[0] for r in LOW_STALLS])}
assert PUSH["low"] > PUSH["high"]                                       # "in most of them" (low, over the cube)
assert 0.4 <= np.median(PUSH["rest"]) - CLOSE_H <= 1.6                   # "about a centimetre above where they close"
assert PUSH["down"] > PUSH["low"] / 2 and PUSH["up"] == 0               # "most stalls ... pushed up, it never does"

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


STALL = LOW_STALLS[0]
DZ, GRIP = probe(STALL)
STOP, CLOSE = crossing(DZ), crossing(GRIP)
assert 0.002 <= STOP - CLOSE <= 0.010                                   # "a few millimetres above"
STALL_FINAL = STALL["states"][-1]
assert abs((STALL_FINAL[2] - STALL_FINAL[6]) - STOP) < 0.004             # the hand hovers where the motion stops

# The stall acting: replayed and filmed from in front of the cube (the notebook's camera), once as it was (15 steps
# into the stall), and once with the push of the registry's test (5 steps into the stall); the recorded paths of the
# stall and of a success.
CAMERA = mujoco.MjvCamera()
CAMERA.lookat[:] = [STALL_FINAL[4], STALL_FINAL[5], 0.07]
CAMERA.azimuth, CAMERA.elevation, CAMERA.distance = 180.0, -6.0, 0.4


def replay(run, first, last, push_cm=None, t_push=None):
    """Frames (filmed with CAMERA, steps first..last) of POLICY_300 replayed on run's layout, optionally pushed once
    at step t_push; and whether the episode succeeded."""
    env = PickPlace()
    obs, done, frames = env.reset(seed=run["seed"], task=run["task"]), False, []
    while not done:
        if first <= env.steps <= last:
            frames.append(env.render(CAMERA, 480, 480))
        a = np.array(POLICY_300(pick_features(obs)), dtype=float)
        if push_cm is not None and env.steps == t_push:
            a[:3] = [0.0, 0.0, push_cm / 100 / ACTION_STEP]
        obs, _, done, info = env.step(a)
        if env.steps > last and push_cm is None:
            break
    return frames, bool(info["success"])


_s = STALL["states"]
_moving = np.flatnonzero(np.linalg.norm(_s[:, :3] - _s[-1, :3], axis=1) >= 0.005)
T_STILL = int(_moving[-1] + 1)
T_START = int(np.argmax(above_centre(_s) < 5.5))                        # from 5.5 cm above the cube's centre
STALL_FRAMES, _ = replay(STALL, T_START, T_STILL + 15)
PUSH_FRAMES, PUSH_OK = replay(STALL, T_STILL + 2, T_STILL + 34, push_cm=-1.0, t_push=T_STILL + 5)
assert PUSH_OK                                                           # the clip shows the pushed stall finishing
STALL_PATH = np.column_stack([side_view(_s)[:, 0], above_centre(_s)])[T_START:T_STILL + 16]
STALL_OPEN = _s[T_START:T_STILL + 16, 3]
_closing = lambda run: int(np.argmax(run["states"][:, 3] < 0.075))     # the step at which the fingers start closing
_heights = [above_centre(r["states"][_closing(r)])[0] for r in OK_RUNS]
_ok = OK_RUNS[int(np.argsort(_heights)[len(_heights) // 2])]["states"]   # the success that closes at the median height
_ok_start, _ok_closed = int(np.argmax(above_centre(_ok) < 5.5)), _closing({"states": _ok}) + 4
OK_PATH = np.column_stack([side_view(_ok)[:, 0], above_centre(_ok)])[_ok_start:_ok_closed + 1]
OK_OPEN = _ok[_ok_start:_ok_closed + 1, 3]
assert above_centre(STALL_FINAL)[0] > CLOSE_H + 0.4                     # the stall rests above where the teacher closes
assert above_centre(STALL_FINAL)[0] > OK_PATH[-1, 1] + 0.5               # ... and above where the success closes


def pct(x):
    return f"{100 * x:.0f}%"


def inside(*mobs):
    """Assert that every mobject lies in the safe area (|x| <= 6.6, |y| <= 3.5)."""
    for m in mobs:
        assert m.get_left()[0] >= -6.6 and m.get_right()[0] <= 6.6, (m, m.get_left(), m.get_right())
        assert m.get_bottom()[1] >= -3.5 and m.get_top()[1] <= 3.5, (m, m.get_bottom(), m.get_top())
    return mobs[0]


# ------------------------------------------------------------------------------------------------- drawing helpers
def picture(array, height):
    image = ImageMobject(array)
    image.scale_to_fit_height(height)
    return image


def player(frames, height):
    """An image that shows frames[k]; `show(alpha)` picks the frame for a fraction alpha of the clip."""
    rgba = [np.dstack([f, np.full(f.shape[:2], 255, np.uint8)]) for f in frames]
    image = picture(rgba[0], height)

    def show(m, alpha):
        k = min(len(rgba) - 1, int(alpha * (len(rgba) - 1) + 0.5))
        m.pixel_array = rgba[k]
        m.orig_alpha_pixel_array = rgba[k][:, :, 3].copy()
    image.show = show
    return image


def polyline(points, color, width=3, opacity=1.0):
    return VMobject(stroke_color=color, stroke_width=width, stroke_opacity=opacity).set_points_as_corners(points)


def side_axes(centre, width=6.4, height=5.0, x_max=24.0, y_max=26.0):
    """Axes of the side view (cm) with a centimetre scale, their captions, and a function from (sideways, height)
    in cm to the screen."""
    ax = Axes(x_range=[0, x_max, 5], y_range=[0, y_max, 5], x_length=width, y_length=height, tips=False,
              axis_config={"color": MUTED, "stroke_width": 2, "include_ticks": False}).move_to(centre)
    ticks = VGroup(*[T(str(v), size=26, color=MUTED).next_to(ax.c2p(v, 0), DOWN, buff=0.12) for v in (10, 20)],
                   *[T(str(v), size=26, color=MUTED).next_to(ax.c2p(0, v), LEFT, buff=0.12) for v in (10, 20)])
    x_tag = label("sideways from the cube (cm)", size=26).next_to(ax.x_axis, DOWN, buff=0.45)
    y_tag = label("hand height (cm)", size=26).rotate(PI / 2).next_to(ax.y_axis, LEFT, buff=0.55)
    cube = Polygon(ax.c2p(0, 0), ax.c2p(2, 0), ax.c2p(2, 4), ax.c2p(0, 4))   # the cube's half beside its centre line
    cube.set_fill(LINK_C, 0.35).set_stroke(LINK_C, 1.5)
    cube_tag = label("cube", size=26, color=LINK_C).next_to(ax.c2p(0, 2), LEFT, buff=0.12)
    g = VGroup(ax, x_tag, y_tag, cube, cube_tag, ticks)
    g.ax, g.cube = ax, cube
    g.at = lambda p: ax.c2p(min(max(p[0], 0), x_max), min(max(p[1], 0), y_max))
    return g


def path_on(axes, path, color, width=3, opacity=1.0):
    clipped = path[(path[:, 1] <= axes.ax.y_range[1]) & (path[:, 0] <= axes.ax.x_range[1])]
    return polyline([axes.at(p) for p in clipped], color, width, opacity)


def block(text, color=INK, width=2.6, height=0.8, size=28):
    frame = RoundedRectangle(corner_radius=0.12, width=width, height=height).set_stroke(color, 3).set_fill(color, 0.12)
    return VGroup(frame, fit(T(text, size=size, color=color), width - 0.3).move_to(frame))


def gripper(opening, color, at=ORIGIN, length=0.42, width=4):
    """A hand seen from the side: a palm at the hand point `at` and two fingers hanging `length` below it (the
    fingertips are 9 mm below the hand point: pass 0.9 cm on the drawing's scale), spread by `opening` (0 closed,
    1 fully open); the spread is drawn at a fixed size, not to scale."""
    half = 0.07 + 0.2 * float(np.clip(opening, 0, 1))
    palm = Line([-half - 0.06, 0, 0], [half + 0.06, 0, 0], color=color, stroke_width=width)
    fingers = VGroup(*[Line([x, 0, 0], [x, -length, 0], color=color, stroke_width=width) for x in (-half, half)])
    return VGroup(palm, fingers).shift(np.asarray(at, dtype=float))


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
            loop_outro(self, 16)

    def until(self, tr, fraction):
        """Wait until about `fraction` of the current narration line has been spoken (by its word count)."""
        elapsed = tr.duration - tr.get_remaining_duration()
        if fraction * tr.duration - elapsed > 0.05:
            self.wait(fraction * tr.duration - elapsed)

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
        caption.arrange(DOWN, buff=0.2).move_to([3.3, 1.9, 0])
        with self.say("This robot arm is putting a red cube in a yellow zone. Nobody wrote a reward for it: the "
                      "motion comes from a short program that reads the simulator's true state.") as tr:
            self.play(FadeIn(first), FadeIn(caption), run_time=1.0)
            self.remove(first)
            self.last_frame = self.flipbook(FRAMES, where, height, max(3.0, tr.get_remaining_duration() - 0.3))
        reward = VGroup(T("a reward:", size=32), T("hard to write", size=32, color=MUTED)).arrange(RIGHT, buff=0.2)
        demo = VGroup(T("a demonstration:", size=32), T("easy to show", size=32, color=MUTED)).arrange(RIGHT, buff=0.2)
        VGroup(reward, demo).arrange(DOWN, buff=0.3, aligned_edge=LEFT).move_to([3.3, 0.3, 0])
        question = fit(T("Can a network learn the task by copying?", size=38, color=LIT_C), 6.0).move_to([3.3, -1.6, 0])
        with self.say("Writing this task as a reward is hard. Showing it is easy. So can a network learn the task "
                      "just by copying the demonstrations?") as tr:
            self.play(FadeIn(reward, shift=0.2 * DOWN), run_time=0.8)
            self.play(Indicate(reward[1], color=EMPH, scale_factor=1.08), run_time=0.8)     # "is hard"
            self.until(tr, 0.3)
            self.play(FadeIn(demo, shift=0.2 * DOWN), run_time=0.8)
            self.play(Indicate(caption[0], color=EMPH, scale_factor=1.06), run_time=1.0)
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
            self.play(LaggedStart(*[Indicate(c, color=INK, scale_factor=1.4) for c in cells], lag_ratio=0.08),
                      run_time=1.6)                                    # "numbers that describe the scene"
            self.until(tr, 0.5)
            self.play(FadeIn(acts), FadeIn(act_names), FadeIn(acts_tag), run_time=1.2)    # "the four numbers"
            self.until(tr, 0.72)
            self.play(Indicate(VGroup(acts[:3], act_names[:3]), color=X_C, scale_factor=1.15), run_time=1.0)
            self.until(tr, 0.86)
            self.play(Indicate(VGroup(acts[3], act_names[3]), color=EMPH, scale_factor=1.25), run_time=1.0)
        policy = block("policy: a network", LEARN_C, width=5.0, height=0.62, size=28).move_to(stack[0])
        with self.say("Behaviour cloning is plain regression on those pairs. Then the trained network takes the "
                      "teacher's place and drives the arm on layouts it has never seen.") as tr:
            self.play(GrowArrow(a1), FadeIn(net), GrowArrow(a2), run_time=1.4)
            self.play(Indicate(net, color=LEARN_C, scale_factor=1.08), run_time=1.2)
            self.until(tr, 0.45)
            self.play(Transform(stack[0], policy), run_time=1.5)                  # "takes the teacher's place"
            self.until(tr, 0.75)
            self.play(Indicate(stack[1:], color=INK, scale_factor=1.03), run_time=1.2)   # "drives the arm"
        self.wait(0.5)
        end_act(self)

    def cloning(self):
        x_of = {n: i for i, n in enumerate(SIZES)}
        ax = Axes(x_range=[0, len(SIZES) - 1, 1], y_range=[0, 1, 0.5], x_length=7.6, y_length=4.2, tips=False,
                  axis_config={"color": MUTED, "stroke_width": 2, "include_ticks": False}).move_to([-0.6, -0.2, 0])
        ticks = VGroup(*[T(str(n), size=28, color=MUTED).next_to(ax.c2p(i, 0), DOWN, buff=0.2)
                         for i, n in enumerate(SIZES)])
        x_tag = label("demonstrations", size=28).next_to(ticks, DOWN, buff=0.2)
        y_ticks = VGroup(*[T(pct(v), size=26, color=MUTED).next_to(ax.c2p(0, v), LEFT, buff=0.2)
                           for v in (0.5, 1.0)])
        y_tag = label("success", size=28).rotate(PI / 2).next_to(y_ticks, LEFT, buff=0.3)
        rows = [*SUCCESS[:-1], SEEDS_300]
        dots = VGroup(*[Dot(ax.c2p(x_of[n], v), radius=0.07, color=LEARN_C).set_opacity(0.55)
                        for n, row in zip(SIZES, rows) for v in row])
        means = [*MEAN[:-1], MEAN_300]
        line = polyline([ax.c2p(i, m) for i, m in enumerate(means)], LEARN_C, 5)
        top = T(pct(MEAN_300), size=44, color=LEARN_C).next_to(ax.c2p(len(SIZES) - 1, MEAN_300), RIGHT, buff=0.4)
        spread = VGroup(label(f"{len(SEEDS_300)} training seeds:", size=26),
                        label(f"{pct(SEEDS_300.min())} to {pct(SEEDS_300.max())}", size=26))
        spread.arrange(DOWN, buff=0.1, aligned_edge=LEFT).next_to(top, DOWN, buff=0.2, aligned_edge=LEFT)
        low = T(pct(MEAN[1]), size=44, color=LEARN_C).next_to(ax.c2p(1, MEAN[1]), UP, buff=0.35)
        note = label("100 new layouts per point; three training seeds each" +
                     (f", {len(SEEDS_300)} at 300" if len(SEEDS_300) != 3 else ""), size=26)
        note.move_to([0.0, 2.75, 0])
        inside(note, top, spread, y_tag)
        with self.say("With three hundred demonstrations it succeeds about four times in five, depending on the "
                      "training seed. With twenty, almost never. Why does the small dataset fail so "
                      "completely?") as tr:
            self.play(Create(ax), FadeIn(ticks), FadeIn(x_tag), FadeIn(y_ticks), FadeIn(y_tag), FadeIn(note),
                      run_time=1.2)
            self.play(LaggedStart(*[FadeIn(d, scale=0.5) for d in dots], lag_ratio=0.08), Create(line), run_time=2.5)
            self.play(FadeIn(top, shift=0.2 * UP), run_time=0.8)
            self.until(tr, 0.38)
            self.play(FadeIn(spread), Indicate(dots[-len(SEEDS_300):], color=EMPH, scale_factor=1.4), run_time=1.2)
            self.wait(max(0.1, tr.get_remaining_duration() - 2.6))
            self.play(FadeIn(low, shift=0.2 * UP), run_time=0.8)
            self.play(Indicate(low, color=EMPH, scale_factor=1.2), run_time=1.2)
        self.wait(0.5)
        end_act(self)

    # ------------------------------------------------------------------------------------- act 2: the tube
    def tube(self):
        axes = side_axes([-2.2, 0.0, 0])
        hand = Dot(axes.at([14, 18]), radius=0.1, color=INK)
        hand_tag = label("hand", size=26, color=INK).next_to(hand, UR, buff=0.08)
        across = Arrow(axes.at([0, 18]), axes.at([14, 18]), buff=0, color=X_C, stroke_width=4, tip_length=0.18)
        across_tag = label("sideways", size=26, color=X_C).next_to(across, UP, buff=0.1)
        up = Arrow(axes.at([14, 0]), axes.at([14, 18]), buff=0, color=X_C, stroke_width=4, tip_length=0.18)
        up_tag = label("height", size=26, color=X_C).next_to(up, RIGHT, buff=0.1)
        with self.say("Look at the task from the side: how far the hand is from the cube, and how high it "
                      "is.") as tr:
            self.play(Create(axes.ax), FadeIn(axes[1:]), FadeIn(hand), FadeIn(hand_tag), run_time=1.2)
            self.until(tr, 0.4)
            self.play(GrowArrow(across), FadeIn(across_tag), run_time=1.0)
            self.until(tr, 0.75)
            self.play(GrowArrow(up), FadeIn(up_tag), run_time=1.0)
        demos = VGroup(*[path_on(axes, p, REF_C, 2.5, 0.55) for p in TUBE])
        first = path_on(axes, TRACE0, REF_C, 4, 1.0)                     # demonstration 0 up to its grasp
        ghost = Dot(axes.at(TRACE0[0]), radius=0.09, color=REF_C)
        tube_tag = label("20 demonstrations", size=28, color=REF_C).move_to([3.9, 2.4, 0])
        tag_line = Line(tube_tag.get_left() + 0.1 * LEFT, axes.at([15, 22]), color=MUTED, stroke_width=2)
        with self.say("Every demonstration comes in from above, lines up over the cube, and drops straight onto "
                      "it.") as tr:
            self.play(FadeOut(VGroup(hand, hand_tag, across, across_tag, up, up_tag)), FadeIn(ghost), run_time=0.6)
            self.play(Create(first), MoveAlongPath(ghost, first.copy()), rate_func=linear,
                      run_time=max(2.0, tr.get_remaining_duration() - 0.2))
        with self.say("Together they form a narrow tube."):
            self.play(LaggedStart(*[Create(d) for d in demos], lag_ratio=0.08), FadeOut(ghost), FadeOut(first),
                      run_time=1.8)                                       # all 20, whole: grasp, lift and place too
            self.play(FadeIn(tube_tag), Create(tag_line), run_time=0.6)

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
        inside(region_tag, tube_tag, learner_tag, axes)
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
        end_act(self)

    # ------------------------------------------------------------------------------------- act 3: DAgger
    def dagger(self):
        axes = side_axes([-2.6, 0.0, 0], width=5.8)
        demos = VGroup(*[path_on(axes, p, REF_C, 2.0, 0.3) for p in TUBE])
        steps = VGroup(*[T(t, size=28) for t in ("1. run the learner", "2. ask the teacher in every state",
                                                 "3. add, retrain, repeat")]).arrange(DOWN, buff=0.25,
                                                                                    aligned_edge=LEFT)
        steps.move_to([1.0, 2.4, 0], aligned_edge=LEFT)
        paths = VGroup(*[path_on(axes, side_view(s), LEARN_C, 2.5, 0.8) for s, _ in LABELLED])
        arrows, starts, vecs = VGroup(), [], []
        for s, l in LABELLED:
            pts, vec = side_view(s), label_arrows(s, l)
            for i in range(0, len(s), 6):
                p = pts[i]
                if p[0] > 23 or p[1] > 25:
                    continue
                tip = p + 1.6 * vec[i]                                   # drawn 1.6 times longer, to be visible
                arrows.add(Arrow(axes.at(p), axes.at(tip), buff=0, color=REF_C, stroke_width=3, tip_length=0.12,
                                 max_tip_length_to_length_ratio=0.4))
                starts.append(p)
                vecs.append(vec[i])
        starts, vecs = np.array(starts), np.array(vecs)
        legend = VGroup(VGroup(Line(ORIGIN, 0.5 * RIGHT, color=LEARN_C, stroke_width=4), label("the learner's states", size=26, color=LEARN_C)).arrange(RIGHT, buff=0.2),
                        VGroup(Arrow(ORIGIN, 0.5 * RIGHT, buff=0, color=REF_C, stroke_width=3, tip_length=0.12), label("the teacher's answers", size=26, color=REF_C)).arrange(RIGHT, buff=0.2))
        legend.arrange(DOWN, buff=0.2, aligned_edge=LEFT).move_to([1.0, 0.75, 0], aligned_edge=LEFT)
        dataset = block("the dataset, growing", INK, width=3.6, height=0.7, size=28).move_to([1.0, -0.6, 0],
                                                                                          aligned_edge=LEFT)
        inside(steps, legend, dataset, axes)
        with self.say("DAgger fixes the data, not the network. Run the learner, and in every state it visits, ask "
                      "the teacher what it would have done. Add those answers to the dataset, retrain, and "
                      "repeat.") as tr:
            self.play(Create(axes.ax), FadeIn(axes[1:]), FadeIn(demos), run_time=1.0)
            self.until(tr, 0.2)
            self.play(FadeIn(steps[0]), LaggedStart(*[Create(p) for p in paths], lag_ratio=0.2), FadeIn(legend[0]),
                      run_time=2.0)
            self.play(FadeIn(steps[1]), LaggedStart(*[GrowArrow(a) for a in arrows], lag_ratio=0.02),
                      FadeIn(legend[1]), run_time=3.0)
            self.until(tr, 0.68)
            copies = arrows.copy()
            self.play(FadeIn(steps[2]), FadeIn(dataset), copies.animate.scale(0.2).move_to(dataset).set_opacity(0.4),
                      run_time=1.4)                                      # "add those answers to the dataset"
            self.remove(copies)
            self.play(Indicate(dataset, color=EMPH, scale_factor=1.08), run_time=0.8)
            self.play(Circumscribe(steps, color=EMPH, run_time=1.0))
        closed = VGroup(*[Dot(axes.at(p), radius=0.06, color=EMPH) for p in CLOSED_LOW])
        hand = gripper(0.0, EMPH, [1.6, -1.75, 0])
        opened = gripper(1.0, EMPH, [1.6, -1.75, 0])                     # the glyph once its fingers are open
        open_tag = VGroup(label("fingers closed on nothing:", size=26, color=EMPH),
                          label("open them", size=26, color=EMPH)).arrange(DOWN, buff=0.1, aligned_edge=LEFT)
        open_tag.next_to(opened, RIGHT, buff=0.3)                          # placed against the open glyph's width
        rise = [a for a, p, v in zip(arrows, starts, vecs) if p[1] < 7.0 and p[0] > 2.0 and v[1] > 0]
        over = [a for a, p, v in zip(arrows, starts, vecs) if p[1] >= 7.0 and p[0] > 2.0 and v[0] < 0]
        inside(open_tag)
        with self.say("Low and beside the cube, the teacher says: open the fingers, rise first, then move over. "
                      "Those are exactly the pairs the demonstrations lacked.") as tr:
            self.play(FadeIn(closed), FadeIn(hand), FadeIn(open_tag), run_time=1.0)
            self.play(hand.animate.become(opened), run_time=0.8)                                 # "open the fingers"
            self.until(tr, 0.45)
            self.play(LaggedStart(*[Indicate(a, color=EMPH, scale_factor=1.3) for a in rise], lag_ratio=0.05),
                      run_time=1.2)                                                       # "rise first"
            self.play(LaggedStart(*[Indicate(a, color=EMPH, scale_factor=1.3) for a in over], lag_ratio=0.05),
                      run_time=1.2)                                                       # "then move over"
            self.wait(max(0.1, tr.get_remaining_duration() - 0.3))
        end_act(self)

        # Left: DAgger's own evaluation after each round (layouts of its training seed).  Right: on the same layouts,
        # DAgger against cloning trained just as long (over the cube, parked), then success against fresh demonstrations.
        rounds = len(LOG["above"])
        ax = Axes(x_range=[0, rounds - 1, 1], y_range=[0, 1, 0.5], x_length=5.6, y_length=3.3, tips=False,
                  axis_config={"color": MUTED, "stroke_width": 2, "include_ticks": False}).move_to([-2.6, -0.33, 0])
        ticks = VGroup(*[T(str(r), size=28, color=MUTED).next_to(ax.c2p(r, 0), DOWN, buff=0.2) for r in range(rounds)])
        r0 = label(f"cloning, {ROUND0_STEPS:,} steps", size=26).next_to(ticks[0], DOWN, buff=0.15).align_to(ticks[0], LEFT)
        x_tag = label("round of DAgger", size=28).next_to(r0, DOWN, buff=0.12).set_x(ax.get_center()[0])
        y_ticks = VGroup(*[T(pct(v), size=26, color=MUTED).next_to(ax.c2p(0, v), LEFT, buff=0.2)
                           for v in (0.5, 1.0)])
        title = VGroup(label("hand passed over the cube", size=28, color=LEARN_C),
                       label("DAgger's own evaluation", size=26),
                       label(f"after each round, {ROUND_N} layouts", size=26)).arrange(DOWN, buff=0.1, aligned_edge=LEFT)
        title.next_to(ax, UP, buff=0.3).align_to(ax, LEFT)
        above = polyline([ax.c2p(r, LOG["above"][r]) for r in range(rounds)], LEARN_C, 5)
        above_dots = VGroup(*[Dot(ax.c2p(r, LOG["above"][r]), radius=0.07, color=LEARN_C) for r in range(rounds)])
        success_line = polyline([ax.c2p(r, LOG["success"][r]) for r in range(rounds)], INK, 4)
        success_tag = label("success", size=26, color=INK).next_to(ax.c2p(rounds - 1, LOG["success"][-1]), UP,
                                                                  buff=0.15).align_to(ax.c2p(rounds - 1, 0), RIGHT)
        x0, bar_w = 0.8, 3.2
        assert title.get_right()[0] <= x0 - 1.0                          # the two panels' texts stay well apart
        common = label(f"on the same {COMMON_N} layouts", size=28, color=INK).move_to([x0, 2.9, 0], aligned_edge=LEFT)
        matched_tag = label(f"cloning trained as long: {MATCHED['adam_steps']:,} steps", size=26)
        matched_tag.next_to(common, DOWN, buff=0.15, aligned_edge=LEFT)

        def pair(name, values, y):
            """A tag at height y and two bars below it: cloning trained as long, and DAgger, on the same layouts."""
            out = VGroup(label(name, size=26, color=INK).move_to([x0, y, 0], aligned_edge=LEFT))
            for i, (who, v, c) in enumerate(zip(("cloning", "DAgger"), values, (REF_C, LEARN_C))):
                row_y = y - 0.55 - 0.5 * i
                bar = Rectangle(width=max(0.05, bar_w * v), height=0.32).set_fill(c, 0.6).set_stroke(c, 1.5)
                bar.move_to([2.4, row_y, 0], aligned_edge=LEFT)
                out.add(VGroup(label(who, size=26, color=c).move_to([x0, row_y, 0], aligned_edge=LEFT), bar,
                               label(pct(v), size=26, color=c).next_to(bar, RIGHT, buff=0.15)))
            return out
        over = pair("hand passed over the cube", (MATCHED["above"], DAGGER["above"]), 1.75)
        parked = pair("parked beside the cube", (MATCHED["parked"], DAGGER["parked"]), 0.05)
        seeds = VGroup(label("3 training seeds: DAgger parks", size=26),
                       label(f"{100 * min(SEED_RUNS['parked_drop']):.0f} to {100 * max(SEED_RUNS['parked_drop']):.0f}"
                             " points less often", size=26)).arrange(DOWN, buff=0.1, aligned_edge=LEFT)
        seeds.next_to(parked, DOWN, buff=0.3, aligned_edge=LEFT)
        i100 = list(SIZES).index(100)
        compare = VGroup(
            VGroup(T("DAgger:", size=30, color=LEARN_C),
                   T(f"{LOG['dataset_size'][-1]:,} labels, success {pct(DAGGER['success'])}", size=30)),
            VGroup(T("100 fresh demonstrations:", size=30),
                   T(f"{CURVE['rows'][i100]:,} labels, success {pct(MEAN[i100])}", size=30)))
        for c in compare:
            c.arrange(DOWN, buff=0.12, aligned_edge=LEFT)
        compare.arrange(DOWN, buff=0.5, aligned_edge=LEFT).next_to(common, DOWN, buff=0.45, aligned_edge=LEFT)
        inside(r0, x_tag, title, success_tag, common, matched_tag, over, parked, seeds, compare)
        with self.say("With the teacher's labels the hand comes to pass over the cube in most episodes, far more "
                      "often than cloning trained just as long.") as tr:
            self.play(Create(ax), FadeIn(ticks), FadeIn(r0), FadeIn(x_tag), FadeIn(y_ticks), FadeIn(title),
                      run_time=1.0)
            self.play(Create(above), FadeIn(above_dots), run_time=2.0)
            self.wait(max(0.1, tr.get_remaining_duration() - 1.8))
            self.play(FadeIn(common), FadeIn(matched_tag), FadeIn(over[0]), FadeIn(over[1]), run_time=0.9)
            self.play(FadeIn(over[2]), run_time=0.9)                         # "far more often than cloning"
        with self.say("It also parks beside the cube less often than that cloning.") as tr:
            self.play(FadeIn(parked[0]), FadeIn(parked[1]), run_time=0.8)
            self.play(FadeIn(parked[2]), run_time=0.8)
            self.play(FadeIn(seeds), run_time=0.8)
            self.wait(max(0.1, tr.get_remaining_duration()))
        with self.say("But it still does not grasp. Success stays near zero, while a hundred fresh demonstrations, "
                      "with fewer labels than DAgger collected, already succeed about four times in ten.") as tr:
            self.play(Create(success_line), FadeIn(success_tag), FadeOut(VGroup(matched_tag, over, parked, seeds)),
                      run_time=1.5)
            self.play(FadeIn(compare[0], shift=0.2 * DOWN), run_time=1.0)
            self.until(tr, 0.35)                                      # "while a hundred fresh demonstrations"
            self.play(FadeIn(compare[1], shift=0.2 * DOWN), run_time=1.0)
            self.until(tr, 0.54)                                      # "with fewer labels than DAgger collected"
            # the two label counts with their commas: at 1.05 they grow 0.06 each side; the gap to "success" is 0.18
            self.play(*[Indicate(c[1][:len(f"{n:,}labels,")], color=EMPH, scale_factor=1.05)
                        for c, n in zip(compare, (LOG["dataset_size"][-1], CURVE["rows"][i100]))], run_time=1.2)
            self.wait(max(0.1, tr.get_remaining_duration() - 1.2))
            self.play(Indicate(compare[1], color=EMPH, scale_factor=1.05), run_time=1.2)
        self.wait(1.0)
        end_act(self)

    # ------------------------------------------------------------------------------------- act 4: the stall
    def zoom_axes(self, centre, width=4.0, height=4.2):
        """The side view near the cube: sideways 0 to 6 cm, height above the cube's centre from the table (-2 cm) to
        6 cm; returns the group and a function from (sideways, height above the centre) in cm to the screen."""
        ax = Axes(x_range=[0, 6, 1], y_range=[0, 8, 1], x_length=width, y_length=height, tips=False,
                  axis_config={"color": MUTED, "stroke_width": 2, "include_ticks": False}).move_to(centre)
        at = lambda p: ax.c2p(min(max(p[0], 0), 6), min(max(p[1] + 2, 0), 8))
        cube = Polygon(at([0, -2]), at([2, -2]), at([2, 2]), at([0, 2])).set_fill(LINK_C, 0.3).set_stroke(LINK_C, 1.5)
        y_ticks = VGroup(*[T(str(v), size=26, color=MUTED).next_to(at([0, v]), LEFT, buff=0.12) for v in (0, 2, 4, 6)])
        x_ticks = VGroup(*[T(str(v), size=26, color=MUTED).next_to(at([v, -2]), DOWN, buff=0.12) for v in (2, 4, 6)])
        y_tag = label("above the centre (cm)", size=26).rotate(PI / 2).next_to(y_ticks, LEFT, buff=0.15)
        x_tag = label("sideways (cm)", size=26).next_to(x_ticks, DOWN, buff=0.1)
        top_tag = label("top of the cube", size=26, color=LINK_C).next_to(at([2, 2]), RIGHT, buff=0.15)
        close = DashedLine(at([0, CLOSE_H]), at([6, CLOSE_H]), color=REF_C, stroke_width=2.5, dash_length=0.1)
        close_tag = label("the teacher closes here", size=26, color=REF_C).next_to(at([2, CLOSE_H]), RIGHT, buff=0.15)
        close_tag.shift(0.18 * DOWN)
        g = VGroup(ax, cube, y_ticks, x_ticks, y_tag, x_tag, top_tag, close, close_tag)
        g.at = at
        return g

    def stall(self):
        m = METRICS_300
        head = label(f"one policy cloned from 300 demonstrations: success {pct(m['success'])} of 100 layouts",
                     size=28).move_to([0, 2.75, 0])
        if not PUSH["stored"]:
            head2 = label(f"stalls: {pct(m['stalled'])} of the episodes", size=28, color=EMPH)
        else:
            head2 = label(f"stalls on {PUSH['source']}: {PUSH['low']} low, over the cube; {PUSH['high']} higher up",
                          size=28, color=EMPH)
        head2.next_to(head, DOWN, buff=0.15)
        film = player(STALL_FRAMES, 4.4).move_to([-3.9, -0.75, 0])
        film_tag = label("the policy acting", size=26).next_to(film, DOWN, buff=0.12)
        zoom = self.zoom_axes([2.6, -0.5, 0], height=4.0)
        at = zoom.at
        n_stall, n_ok = len(STALL_PATH), len(OK_PATH)
        finger = at([0, 0.9])[1] - at([0, 0])[1]                         # 9 mm on this drawing's scale
        steps = max(n_stall, n_ok)

        def hands(alpha):
            k = int(round(alpha * (steps - 1)))
            out = VGroup()
            for path, opening, color in ((OK_PATH, OK_OPEN, LEARN_C), (STALL_PATH, STALL_OPEN, EMPH)):
                i = min(k, len(path) - 1)
                pts = [at(p) for p in path[:i + 1]]
                trail = polyline(pts if len(pts) > 1 else pts * 2, color, 3, 0.8)
                out.add(VGroup(trail, gripper(opening[i] / 0.08, color, at(path[i]), finger)))
            return out
        moving = hands(0.0)
        ok_tag = label("a success: closes", size=26, color=LEARN_C).move_to(at([2.8, 4.8]), aligned_edge=LEFT)
        stall_tag = label("a stall: stops, open", size=26, color=EMPH).move_to(at([2.8, 3.8]), aligned_edge=LEFT)
        tags = VGroup(ok_tag, stall_tag)
        film_group = Group(film, moving)
        inside(head, head2, film, film_tag, zoom, tags)
        with self.say("With three hundred demonstrations the hand reaches the cube, and most of the failures left "
                      "are stalls.") as tr:
            self.play(FadeIn(head), FadeIn(film), FadeIn(film_tag), Create(zoom[0]), FadeIn(zoom[1:]), run_time=1.2)
            self.until(tr, 0.55)
            self.play(FadeIn(head2, shift=0.2 * DOWN), FadeIn(moving), FadeIn(tags), run_time=1.0)
            self.wait(max(0.1, tr.get_remaining_duration()))
        with self.say("In most of them the hand stops with its open fingers around the cube, about a centimetre "
                      "above where they should close, until time runs out.") as tr:
            self.play(UpdateFromAlphaFunc(film_group, lambda g, a: (film.show(film, a), moving.become(hands(a)))),
                      rate_func=linear, run_time=max(3.0, tr.get_remaining_duration() - 1.4))
            self.play(Indicate(moving[1][1], color=EMPH, scale_factor=1.5), run_time=1.2)
        self.wait(0.3)
        end_act(self)

        rows = [("learner alone", m["success"]), ("teacher decides the grip", m["expert_grip"]["success"]),
                ("teacher moves the hand", m["expert_motion"]["success"])]
        table = VGroup(*[VGroup(T(n, size=32), T(pct(v), size=40, color=LEARN_C if i == 0 else INK))
                         for i, (n, v) in enumerate(rows)])
        for i, r in enumerate(table):
            y = 1.3 - 0.9 * i
            r[0].move_to([1.0, y, 0], aligned_edge=RIGHT)
            r[1].move_to([1.5, y, 0], aligned_edge=LEFT)
        hybrid_head = label("success on 100 new layouts", size=28).move_to([0, 2.55, 0])
        box = SurroundingRectangle(table[2], color=EMPH, buff=0.15, stroke_width=3)
        verdict = T("the problem is the motion", size=34, color=EMPH).move_to([0, -1.9, 0])
        with self.say("Swap in the teacher for one part at a time. If the teacher decides the grip, success does not "
                      "improve. If the teacher moves the hand, it succeeds in every episode. So the "
                      "problem is the motion.") as tr:
            self.play(FadeIn(hybrid_head), FadeIn(table[0]), run_time=1.0)
            self.until(tr, 0.22)
            self.play(FadeIn(table[1], shift=0.2 * DOWN), run_time=1.0)
            self.until(tr, 0.55)
            self.play(FadeIn(table[2], shift=0.2 * DOWN), run_time=1.0)
            self.play(Create(box), run_time=0.8)
            self.until(tr, 0.84)
            self.play(FadeIn(verdict, shift=0.2 * UP), run_time=0.8)
        self.wait(0.5)
        end_act(self)

        # the teacher's labels and the learner's outputs against the hand's height over the cube
        ax = Axes(x_range=[-1, 1, 1], y_range=[-0.5, 4, 1], x_length=5.6, y_length=5.0, tips=False,
                  axis_config={"color": MUTED, "stroke_width": 2, "include_ticks": False}).move_to([-2.6, -0.4, 0])
        zero = DashedLine(ax.c2p(0, -0.5), ax.c2p(0, 4), color=MUTED, stroke_width=2, dash_length=0.08)
        x_tags = VGroup(label("descend / open", size=26).next_to(ax.c2p(-0.6, -0.5), DOWN, buff=0.2),
                        label("rise / close", size=26).next_to(ax.c2p(0.6, -0.5), DOWN, buff=0.2))
        y_ticks = VGroup(*[T(str(v), size=26, color=MUTED).next_to(ax.c2p(-1, v), LEFT, buff=0.12) for v in (0, 1, 2, 3, 4)])
        y_tag = label("hand above the cube's centre (cm)", size=26).rotate(PI / 2).next_to(y_ticks, LEFT, buff=0.15)
        top = DashedLine(ax.c2p(-1, 2), ax.c2p(1, 2), color=LINK_C, stroke_width=2, dash_length=0.06)
        top_tag = label("top of the cube", size=26, color=LINK_C).next_to(ax.c2p(1, 2), RIGHT, buff=0.2)
        pick = TEACHER[::5]
        teacher_dz = VGroup(*[Dot(ax.c2p(dz, h), radius=0.03, color=REF_C) for dz, _, h in pick])
        teacher_grip = VGroup(Line(ax.c2p(-1, GRIP_OPEN.min()), ax.c2p(-1, 4), color=REF_C, stroke_width=8),
                              Line(ax.c2p(1, GRIP_CLOSE.min()), ax.c2p(1, GRIP_CLOSE.max()), color=REF_C, stroke_width=8))
        motion = polyline([ax.c2p(v, 100 * h) for v, h in zip(DZ, HEIGHTS)], LEARN_C, 5)
        grip = DashedVMobject(polyline([ax.c2p(v, 100 * h) for v, h in zip(GRIP, HEIGHTS)], INK, 4), num_dashes=40)
        keys = VGroup(Dot(radius=0.06, color=REF_C), Line(ORIGIN, 0.6 * RIGHT, color=LEARN_C, stroke_width=5),
                      DashedLine(ORIGIN, 0.6 * RIGHT, color=INK, stroke_width=4, dash_length=0.1))
        texts = [label("the teacher's labels", size=26, color=REF_C), label("network: motion", size=26, color=LEARN_C),
                 label("network: grip", size=26, color=INK)]
        legend = VGroup(*[VGroup(k, t).arrange(RIGHT, buff=0.2) for k, t in zip(keys, texts)])
        legend.arrange(DOWN, buff=0.18, aligned_edge=LEFT).move_to([1.4, 2.3, 0], aligned_edge=LEFT)
        stop_line = DashedLine(ax.c2p(-1, 100 * STOP), ax.c2p(1, 100 * STOP), color=LEARN_C, stroke_width=2.5)
        close_line = DashedLine(ax.c2p(-1, 100 * CLOSE), ax.c2p(1, 100 * CLOSE), color=INK, stroke_width=2.5)
        gap_brace = BraceBetweenPoints(ax.c2p(1, 100 * CLOSE) + 0.08 * RIGHT, ax.c2p(1, 100 * STOP) + 0.08 * RIGHT,
                                       direction=RIGHT, color=EMPH)
        gap_brace.shift(0.1 * RIGHT)
        stop_tag = label(f"the hand stops at {100 * STOP:.1f} cm", size=28, color=LEARN_C)
        close_tag = label(f"its grip closes below {100 * CLOSE:.1f} cm", size=28, color=INK)
        VGroup(stop_tag, close_tag).arrange(DOWN, buff=0.2, aligned_edge=LEFT).next_to(gap_brace, RIGHT, buff=0.2)
        hover = gripper(STALL_OPEN[-1] / 0.08, EMPH, ax.c2p(-0.55, above_centre(STALL_FINAL)[0]),
                        ax.c2p(0, 0.9)[1] - ax.c2p(0, 0)[1])
        hover_tag = label("hovers, open", size=26, color=EMPH).next_to(hover, DOWN, buff=0.1)
        inside(legend, stop_tag, close_tag, top_tag, y_tag, x_tags, hover_tag)
        with self.say("The teacher slows down as it arrives, then stops and closes.") as tr:
            self.play(Create(ax), FadeIn(zero), FadeIn(x_tags), FadeIn(y_ticks), FadeIn(y_tag), FadeIn(top),
                      FadeIn(top_tag), run_time=1.0)
            self.play(FadeIn(legend[0]), LaggedStart(*[FadeIn(d) for d in teacher_dz], lag_ratio=0.01),
                      run_time=max(1.0, 0.6 * tr.get_remaining_duration()))
            self.play(Create(teacher_grip), run_time=max(0.6, tr.get_remaining_duration() - 0.1))
        with self.say("One reading: regression rounds that corner off.") as tr:
            self.play(Create(motion), FadeIn(legend[1]), run_time=1.2)
            self.play(Create(grip), FadeIn(legend[2]), run_time=max(1.0, tr.get_remaining_duration() - 0.1))
        with self.say("In this reading, a stall is where the network's motion reaches zero a few millimetres above "
                      "the height where its own grip would close. So the hand hovers there, fingers open, until time "
                      "runs out.") as tr:
            self.play(Create(stop_line), run_time=0.8)
            self.play(Create(close_line), run_time=0.8)
            self.play(GrowFromCenter(gap_brace), FadeIn(stop_tag), FadeIn(close_tag), run_time=1.2)
            self.until(tr, 0.62)
            self.play(FadeIn(hover, shift=0.3 * DOWN), FadeIn(hover_tag), run_time=0.8)          # "hovers there"
            self.play(hover.animate.shift(0.06 * UP), rate_func=there_and_back, run_time=1.0)
            self.wait(max(0.1, tr.get_remaining_duration() - 1.0))
            self.play(hover.animate.shift(0.06 * UP), rate_func=there_and_back, run_time=1.0)
        end_act(self)

        # the push test
        film = player(PUSH_FRAMES, 4.4).move_to([-3.9, -0.4, 0])
        film_tag = label("pushed 1 cm down", size=26).next_to(film, DOWN, buff=0.12)
        rows = [("1 cm down", PUSH["down"]), ("5 mm down", PUSH["half"]), ("1 cm up", PUSH["up"])]
        lines = VGroup(*[VGroup(T(f"pushed {n}:", size=30), T(f"{v} of {PUSH['low']} succeed", size=30,
                                                                   color=LEARN_C if v else INK)).arrange(RIGHT, buff=0.25)
                         for n, v in rows if v is not None]).arrange(DOWN, buff=0.35, aligned_edge=LEFT)
        lines.move_to([-1.2, 0.2, 0], aligned_edge=LEFT)
        push_head = VGroup(label("push the hand once at a low stall,", size=28),
                           label("then let the same network act", size=28)).arrange(DOWN, buff=0.1, aligned_edge=LEFT)
        push_head.next_to(lines, UP, buff=0.5, aligned_edge=LEFT)
        source = label(f"the low stalls of {PUSH['source']}", size=26).next_to(lines, DOWN, buff=0.45, aligned_edge=LEFT)
        inside(film, film_tag, lines, push_head, source)
        with self.say("Push the hand one centimetre down at a stall, and the same network closes, lifts and "
                      "finishes in most stalls. Pushed up instead, it never does.") as tr:
            self.play(FadeIn(film), FadeIn(film_tag), FadeIn(push_head), run_time=0.8)
            self.play(UpdateFromAlphaFunc(film, lambda f, a: f.show(f, a)), rate_func=linear,
                      run_time=max(3.0, 0.6 * tr.get_remaining_duration()))
            self.play(FadeIn(lines[0]), FadeIn(source), run_time=0.8)
            for line in lines[1:]:
                self.play(FadeIn(line), run_time=0.6)
            self.play(Indicate(lines[-1], color=EMPH, scale_factor=1.05), run_time=1.0)
            self.wait(max(0.1, tr.get_remaining_duration()))
        self.wait(1.0)
