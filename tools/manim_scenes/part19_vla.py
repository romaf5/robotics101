"""Part 19 - vision-language-action models.

Hook: Part 16's policy got 21 numbers, three of them the position of the cube the sentence names: the simulator had
read the instruction.  A robot gets a camera image, a sentence and its hand.  Act 1: everything becomes a token: the
image cut into 12 x 12 patches flies into a row, the words become word tokens, the hand one token, plus a read-out;
one transformer reads the row.  Act 2: two ways out: action tokens decoded one per pass and turned back into the
gripper's path, next to a flow head straightening noise into a chunk in ten Euler steps; their measured times.
Act 3: the same scene with two instructions, the hand going to a different cube each time; success on the training
sentences.  Act 4: the two held-out sentences; what the model does instead (a training sentence that shares a word);
the state-based baselines say the gap is in tying words to things; pretraining as the missing ingredient.

Everything on screen is computed by r101 when the scene renders: the frames are rendered by the simulator, the
decoding and the denoising run the shipped checkpoints, the episodes run the flow head in PickPlace, and the stored
numbers are read from the checkpoints' metrics.  The held-out diagnosis (20 episodes) is cached in media/part19_cache,
which git ignores, keyed on the checkpoint's SHA-256.  Every fact the narration states in words is asserted below.
"""
from style import *
import hashlib
import inspect
import torch
import mujoco
from r101.envs.tabletop import (ACTION_STEP, CUBE_COLOURS, CUBE_SIZE, PANDA_ASIDE, PROPRIO, STATE_DIM, TASKS,
                                ZONE_COLOURS, ZONE_RADIUS, PickPlace, instruction)
from r101.expert import collect_pick_demos
from r101.learn.vla import (EVAL_SEED_BASE, TinyVLA, cube_patches, image_tensor, load_vla, make_chunk_index,
                            render_episodes, tokenize)
from r101.perception import camera_intrinsics, camera_pose, project

ROOT = pathlib.Path(__file__).resolve().parents[2]
torch.set_num_threads(4)
FLOW, FLOW_M = load_vla(ROOT / "checkpoints" / "tinyvla_flow.pt")
TOKENS, TOKENS_M = load_vla(ROOT / "checkpoints" / "tinyvla_tokens.pt")
HELD = [("red", "purple"), ("blue", "yellow")]
TRAIN = [t for t in TASKS if t not in HELD]

# ---- Hook: Part 16's observation (the 15-number state, ordered by the task, then a one-hot of the six tasks)
N_PART16 = STATE_DIM + len(TASKS)
assert N_PART16 == 21                                             # "twenty one numbers"
GROUPS = [("hand", 4), ("named\ncube", 3), ("named\nzone", 2), ("other cubes", 6), ("which task", 6)]
assert sum(n for _, n in GROUPS) == N_PART16 and GROUPS[1][1] == 3   # "three of them were the position of the right cube"

# ---- The notebook's first demonstration (collector seed 1919, red -> yellow), rendered by the agent camera
_demos = collect_pick_demos(4, seed=1919, tasks=TRAIN)
DEMO = render_episodes(_demos, [0])
SENTENCE = instruction(TRAIN[0])
assert SENTENCE == "put the red cube in the yellow zone"
WORDS = SENTENCE.split()
WORD_IDS = tokenize(SENTENCE)
FIRST = DEMO["image"][0]
G = FLOW.grid
assert G == 12 and FLOW.n_prefix == 154 and len(WORDS) == FLOW.config["max_text"] == 8   # "twelve by twelve", 154
PATCH_RGB = FIRST.reshape(G, 96 // G, G, 96 // G, 3).mean(axis=(1, 3)) / 255.0          # (12, 12, 3) mean colours
_env = PickPlace(image_size=96)
_env.reset(seed=int(_demos["seed"][0]), task=TRAIN[0], layout=_demos["layout"][0])
RED_PATCHES = np.flatnonzero(cube_patches(_env, "red", G).ravel())                      # row-major patch indices
HAND0 = DEMO["proprio"][0]
assert len(HAND0) == 4                                            # "four numbers about its own hand"
assert FLOW.config["n_layers"] == 4                               # "transformer: four layers" (on screen)
assert len(TRAIN) == 4 and len(HELD) == 2                         # "four sentences", "two sentences were held out"
assert all(any(w in t for t in TRAIN) for task in HELD for w in task)   # "every word was in training"
assert all(task not in TRAIN for task in HELD)                    # "just never in these pairs"

# ---- Act 2: the frame five steps before the grasp; the token head's decoding and the flow head's denoising
_close = int(np.argmax(DEMO["expert"][:, 3] > 0))
ROW = _close - 5
_inp = (image_tensor(DEMO["image"][ROW:ROW + 1]), torch.from_numpy(tokenize(SENTENCE))[None],
        torch.from_numpy(DEMO["proprio"][ROW:ROW + 1]))
assert TOKENS.horizon == 8 and TOKENS.act_dim == 4 and TOKENS.n_actions == 32       # "eight moves", "thirty two"
assert TOKENS.tokenizer.n_bins == 64                                                # "sixty four bins"
assert inspect.signature(TinyVLA.act).parameters["steps"].default == 10            # "in ten steps"


def decode_tokens(model, inp):
    """TinyVLA.token_act with the most likely token, one pass per token: the decoded bins (32,) and the chunk."""
    caches, new, out = [{} for _ in model.blocks], model.embed(*inp), []
    with torch.no_grad():
        for i in range(model.n_actions):
            choice = model.to_logits(model.backbone(new, caches)[:, -1]).argmax(dim=1)
            out.append(int(choice))
            new = model.action_words(choice)[:, None] + model.action_position[:, i:i + 1] + model.kind.weight[4]
    tokens = np.array(out)
    return tokens, model.tokenizer.decode(tokens).reshape(model.horizon, model.act_dim)


TOKEN_IDS, TOKEN_CHUNK = decode_tokens(TOKENS, _inp)
assert np.allclose(TOKEN_CHUNK, TOKENS.act(*_inp)[0].numpy())


def flow_trace(model, inp, seed, steps=10):
    """TinyVLA.flow_act keeping the chunk after every Euler step: (steps + 1, H, a), noise first."""
    with torch.no_grad():
        summary = model.prefix(*inp)[:, -1]
        x = torch.randn(1, model.n_actions, generator=torch.Generator().manual_seed(seed))
        trace = [x.clone()]
        for i in range(steps):
            x = x + model.flow_velocity(x, torch.full((1,), i / steps), summary) / steps
            trace.append(x.clone())
    return torch.cat(trace).view(steps + 1, model.horizon, model.act_dim).numpy()


TRACES = np.stack([flow_trace(FLOW, _inp, k) for k in range(6)])                  # (6 draws, 11, 8, 4)
assert np.allclose(np.clip(TRACES[0, -1], -1, 1), FLOW.act(*_inp, generator=torch.Generator().manual_seed(0))[0].numpy(),
                   atol=1e-5)


def height_path(chunk):
    """The commanded hand height over a chunk, in cm, from where the chunk starts: (H + 1,)."""
    dz = np.clip(np.asarray(chunk)[:, 2], -1, 1)
    return 100 * ACTION_STEP * np.concatenate([[0.0], np.cumsum(dz)])


TOKEN_PATH = height_path(TOKEN_CHUNK)
FLOW_PATHS = np.array([[height_path(TRACES[k, s]) for s in range(11)] for k in range(6)])   # (6, 11, 9)
assert TOKEN_PATH.argmin() in range(3, 8) and TOKEN_PATH[-1] > TOKEN_PATH.min() + 1.0       # "down ... and up"
assert TOKEN_CHUNK[0, 3] < 0 < TOKEN_CHUNK[-1, 3]                                          # "close"
MS_TOKENS = 1000 * TOKENS_M["inference"]["cpu"]["seconds"]
MS_FLOW = 1000 * FLOW_M["inference"]["cpu"]["seconds"]
assert round(MS_TOKENS) == 77 and round(MS_FLOW) == 22       # "about seventy seven milliseconds", "twenty two"
assert "Threadripper" in FLOW_M["inference_measured_on"]["cpu"]   # "the computer that trained them" (its CPU)

# ---- Act 3: one fresh layout, two instructions (the notebook's 19.7 layout), the flow head in closed loop
SCENE_SEED = EVAL_SEED_BASE + 19_200
assert FLOW_M["demonstrations"] == 2400 and TOKENS_M["demonstrations"] == 2400   # "two thousand four hundred"


def episode(model, task, seed, max_steps=200):
    """The notebook's vla_episode, keeping the hand path and the end state: dict(hand, success, lifted, left_in, env)."""
    env = PickPlace(image_size=model.image_size, max_steps=max_steps)
    obs = env.reset(seed=seed, task=task)
    text = torch.from_numpy(tokenize(instruction(task), model.config["max_text"]))[None]
    generator = torch.Generator().manual_seed(seed) if model.head == "flow" else None
    hand, lifted, grasp, done = [env.hand_position()], None, None, False
    while not done:
        chunk = model.act(image_tensor(obs["image"]), text, torch.from_numpy(obs["state"][PROPRIO])[None],
                          generator=generator)[0].numpy()
        for action in chunk[:4]:
            obs, _, done, info = env.step(action)
            hand.append(env.hand_position())
            if grasp is None and env.gripper_closed:
                grasp = len(hand) - 1
            if lifted is None:
                lifted = next((c for c in CUBE_COLOURS if env.cube_position(c)[2] > CUBE_SIZE / 2 + 0.02), None)
            if done:
                break
    left_in = None
    if lifted is not None:
        gaps = {z: np.linalg.norm(env.cube_position(lifted)[:2] - env.zone_xy(z)) for z in ZONE_COLOURS}
        left_in = min(gaps, key=gaps.get) if min(gaps.values()) < ZONE_RADIUS else "neither"
    return dict(hand=np.array(hand), success=bool(info["success"]), lifted=lifted, left_in=left_in, grasp=grasp, env=env)


PAIR = [("red", "yellow"), ("green", "yellow")]
TWICE = [episode(FLOW, task, SCENE_SEED) for task in PAIR]
assert [run["lifted"] for run in TWICE] == ["red", "green"] and all(run["success"] for run in TWICE)
#   "ask for the red cube, and it goes to the red cube; change one word to green, and it goes to the green one"
_view = PickPlace(image_size=96)
_view.reset(seed=SCENE_SEED, task=PAIR[0])
BIG = 384
SCENE_FIRST = _view.render("agent", BIG, BIG)
_K = camera_intrinsics(np.deg2rad(_view.model.cam_fovy[_view.model.camera("agent").id]), BIG, BIG)
_T = camera_pose(_view.model, _view.data, "agent")


def in_view(uv, size):
    """The part of a pixel path inside a size x size image (the hand starts above the picture and comes down into
    it), starting at the point where it crosses the border; returns (points, index of the first point kept)."""
    inside = np.all((uv >= 0) & (uv <= size), axis=1)
    first = int(np.argmax(inside))
    assert inside[first:].all()                                   # once in view, the hand stays in view
    if first == 0:
        return uv, 0
    a, b = uv[first - 1], uv[first]
    s = max(((0 - a[k]) / (b[k] - a[k]) if a[k] < 0 else (size - a[k]) / (b[k] - a[k]) if a[k] > size else 0.0)
            for k in range(2))                                     # the fraction of the step at which it crosses
    return np.vstack([a + s * (b - a), uv[first:]]), first - 1


PIXEL_PATHS, PATH_START = zip(*[in_view(project(_K, _T, run["hand"])[0], BIG) for run in TWICE])  # (u, v) pixels
assert all(run["grasp"] > start for run, start in zip(TWICE, PATH_START))   # the grasp happens in view


def where_cubes_ended(env, size=288):
    """The agent camera's view of an episode's end with the arm swung aside (PANDA_ASIDE), so that no cube is hidden;
    the cubes stay where the episode left them (no physics step is taken)."""
    env.data.qpos[:7] = PANDA_ASIDE
    mujoco.mj_forward(env.model, env.data)
    return env.render("agent", size, size)


END_FRAMES = [where_cubes_ended(run["env"]) for run in TWICE]
SUCCESS_FLOW, SUCCESS_TOKENS = FLOW_M["success"], TOKENS_M["success"]
EPISODES = FLOW_M["episodes_per_task"] * len(TRAIN)
assert EPISODES == 80 and SUCCESS_FLOW == 1.0 and np.isclose(SUCCESS_TOKENS, 0.9)
#   "over eighty test episodes, the flow version succeeds in all of them, the token version in nine of ten"
assert FLOW_M["evaluation_device"]["device"] == TOKENS_M["evaluation_device"]["device"] == FLOW_M["device"] == "cuda"
#   on screen: "evaluated on the GPU of the computer that trained them" (the evaluation ran in the training process)
_CPU_FLOW, _CPU_TOKENS = (m["cpu_reevaluation"]["final_seeds"] for m in (FLOW_M, TOKENS_M))
assert _CPU_FLOW["success"] == 1.0 and round(10 * _CPU_TOKENS["success"]) == 9   # the narration holds on a CPU too
assert all(np.isclose(_CPU_FLOW["per_task"][k], v) for k, v in FLOW_M["per_task"].items())   # act 4's grid too

# ---- Act 4: the held-out sentences; what the flow head does on blue -> yellow (the final evaluation seeds)
PER_TASK = {task: FLOW_M["per_task"][instruction(task)] for task in TASKS}
CACHE = ROOT / "media" / "part19_cache"
_sha = hashlib.sha256((ROOT / "checkpoints" / "tinyvla_flow.pt").read_bytes()).hexdigest()[:16]
_cache_file = CACHE / f"held_out_{_sha}.npz"
if _cache_file.exists():
    _saved = np.load(_cache_file, allow_pickle=False)
    WHAT, DONE_OK = [tuple(w) for w in _saved["what"]], _saved["success"]
else:
    _runs = [episode(FLOW, HELD[1], EVAL_SEED_BASE + k) for k in range(FLOW_M["episodes_per_task"])]
    WHAT = [(str(run["lifted"]), str(run["left_in"])) for run in _runs]
    DONE_OK = np.array([run["success"] for run in _runs])
    CACHE.mkdir(parents=True, exist_ok=True)
    np.savez(_cache_file, what=np.array(WHAT), success=DONE_OK)
assert np.isclose(DONE_OK.mean(), PER_TASK[HELD[1]])            # the stored rate, reproduced on these seeds
GREEN_TO_YELLOW = sum(w == ("green", "yellow") for w in WHAT)
assert GREEN_TO_YELLOW == 14 and len(WHAT) == 20                # "in fourteen of twenty episodes"
assert ("green", "yellow") in TRAIN                              # "green into yellow is a sentence it knows"
_example = episode(FLOW, HELD[1], EVAL_SEED_BASE + [w == ("green", "yellow") for w in WHAT].index(True))
assert (_example["lifted"], _example["left_in"]) == ("green", "yellow")
WRONG_END = where_cubes_ended(_example["env"])
BASE = FLOW_M["baselines_final_seeds"]
FULL_HELD, TARGET_HELD = BASE["full-state"][2400]["held_out_success"], BASE["target-state"][2400]["held_out_success"]
assert FULL_HELD == 0.0 and TARGET_HELD > 0.8                   # "fails too", "one handed the right cube does not"
HELD_FLOW, HELD_TOKENS = FLOW_M["held_out_success"], TOKENS_M["held_out_success"]
assert max(HELD_FLOW, HELD_TOKENS) < 0.2                         # "here it mostly fails"


# ------------------------------------------------------------------------------------------------ drawing helpers
def num(v, places=2):
    """A number as on-screen text with a real minus sign."""
    return f"{round(float(v), places) + 0.0:.{places}f}".replace("-", "−")


def picture(rgb, height):
    """An RGB image (H, W, 3) uint8 as a mobject `height` units tall, with hard pixel edges."""
    rgba = np.dstack([rgb, np.full(rgb.shape[:2], 255, np.uint8)])
    image = ImageMobject(rgba)
    image.set_resampling_algorithm(RESAMPLING_ALGORITHMS["nearest"])
    image.scale_to_fit_height(height)
    return image


def framed(rgb, height, at):
    img = picture(rgb, height).move_to(at)
    return Group(img, Rectangle(width=img.width, height=img.height, color=MUTED, stroke_width=1.5).move_to(at))


def to_scene(uv, image_mob, size):
    """Pixel (u right, v down) of a size x size image -> scene points on `image_mob`."""
    c, h = image_mob.get_center(), image_mob.height
    uv = np.atleast_2d(uv)
    return np.stack([c[0] + (uv[:, 0] / size - 0.5) * h, c[1] - (uv[:, 1] / size - 0.5) * h, 0 * uv[:, 0]], axis=1)


class FadeInto(FadeTransform):
    """FadeTransform that shows its start until it runs.  Inside a LaggedStart, Manim (0.21) updates only the members
    that have started, and FadeTransform.begin leaves its target drawn at its final place, fully opaque, until its
    first update: each word token would flash in the row before its word flew there.  Interpolating to 0 at the end of
    begin puts it at its start (the source, the target ghosted onto it)."""

    def begin(self):
        super().begin()
        self.interpolate(0)


def curve(points, color, width=4, opacity=1.0):
    path = VMobject(color=color, stroke_width=width, stroke_opacity=opacity)
    path.set_points_as_corners(points if len(points) > 1 else [points[0], points[0]])
    return path


class Part19(R101Scene):
    def construct(self):
        title_card(self, 19)
        self.hook()
        self.tokens()
        self.two_heads()
        self.two_instructions()
        self.held_out()
        end_act(self)
        with self.say("One network can look, read, and act, but its words mean something only if it learned them "
                      "before it met the robot.") as tr:
            takeaway(self, "One network to look, read and act; meaning from pretraining", keep=[self.header],
                     hold=max(2.0, tr.duration - 1.2))
        with self.say("A vision language action model fills four boxes of the loop at once, from what the camera "
                      "senses to the motion of the hand. Next, world models: a robot that learns how its world "
                      "moves."):
            loop_outro(self, 19)

    def wait_until(self, tr, fraction):
        """Wait until `fraction` of the narration line `tr` has been spoken (at least a tenth of a second)."""
        self.wait(max(0.1, fraction * tr.duration - (tr.duration - tr.get_remaining_duration())))

    # ------------------------------------------------------------------------------------- hook
    def hook(self):
        cells, labels = VGroup(), VGroup()
        for name, n in GROUPS:
            cells.add(VGroup(*[Square(0.42).set_stroke(MUTED, 2).set_fill(FAINT, 0.35) for _ in range(n)])
                      .arrange(RIGHT, buff=0.0))
        cells.arrange(RIGHT, buff=0.25).move_to([0, 0.0, 0])
        for (name, _), group in zip(GROUPS, cells):
            labels.add(label(name, size=26, line_spacing=0.8).next_to(group, DOWN, buff=0.22))
        count = label(f"{N_PART16} numbers, from the simulator", size=28).next_to(cells, UP, buff=0.35)
        sentence = T(f"“{SENTENCE}”", size=34).move_to([0, 2.45, 0])
        named = VGroup(cells[1], cells[2])
        box = SurroundingRectangle(named, color=EMPH, buff=0.1, stroke_width=4)
        with self.say("In part sixteen, a policy learned to put a cube in a zone from twenty one numbers, and three "
                      "of them were the position of the right cube.") as tr:
            self.play(LaggedStart(*[FadeIn(g, shift=0.2 * UP) for g in cells], lag_ratio=0.15), FadeIn(labels),
                      FadeIn(count), run_time=2.0)
            self.wait_until(tr, 0.62)                                                  # "three of them ..."
            self.play(cells[1].animate.set_fill(EMPH, 0.6), Create(box), run_time=1.2)
            self.wait(max(0.1, tr.get_remaining_duration()))
        arrow = Arrow(sentence.get_bottom() + 0.1 * DOWN, box.get_top() + 0.15 * UP, buff=0.05, color=MUTED,
                      stroke_width=3)
        who = label("read by the simulator", size=28).next_to(arrow, RIGHT, buff=0.25).shift(0.1 * UP)
        with self.say("The simulator had read the instruction for it.") as tr:
            self.play(FadeIn(sentence, shift=0.2 * DOWN), run_time=0.9)
            self.play(count.animate.set_opacity(0.0), GrowArrow(arrow), FadeIn(who), run_time=1.0)
            self.wait(max(0.1, tr.get_remaining_duration()))
        self.wait(0.6)
        end_act(self)

        self.camera_view = framed(FIRST, 3.0, [-4.3, 0.9, 0])
        cam_tag = label("camera", size=26).next_to(self.camera_view, DOWN, buff=0.15)
        line = T(SENTENCE, size=32).move_to([2.0, 2.0, 0])           # one line of text: the words share a baseline
        ends = np.cumsum([len(w) for w in WORDS])                      # Text has one submobject per non-space letter
        assert len(line) == ends[-1]
        self.sentence = VGroup(*[VGroup(*line[e - len(w):e]) for w, e in zip(WORDS, ends)])
        sent_tag = label("a sentence", size=26).next_to(self.sentence, DOWN, buff=0.15)
        self.hand_values = T("hand:  " + "   ".join(num(v, 3) for v in HAND0), size=30).move_to([2.0, 0.55, 0])
        hand_tag = label("x, y, z (m) and the finger opening (m)", size=26).next_to(self.hand_values, DOWN, buff=0.15)
        self.source_tags = VGroup(cam_tag, sent_tag, hand_tag)
        question = T("Can one network look, read, and act?", size=40, color=LIT_C).move_to([0, -2.6, 0])
        with self.say("A real robot gets a camera image, a sentence, and four numbers about its own hand.") as tr:
            self.play(FadeIn(self.camera_view), FadeIn(cam_tag), run_time=1.0)
            self.play(FadeIn(self.sentence), FadeIn(sent_tag), run_time=1.0)
            self.play(FadeIn(self.hand_values), FadeIn(hand_tag), run_time=max(0.8, tr.get_remaining_duration()))
        with self.say("Can one network look, read, and act?") as tr:
            self.play(Write(question), run_time=max(1.2, tr.duration))
        self.wait(0.8)
        self.play(FadeOut(question), run_time=0.6)
        self.remove(question)

    # ------------------------------------------------------------------------------------- act 1: tokens
    def tokens(self):
        sliver, words_w, cell_w, gap, y = 0.038, 0.48, 0.8, 0.25, -2.25
        patches = VGroup(*[Rectangle(width=sliver, height=0.6, stroke_width=0).set_fill(ManimColor(rgb), 1.0)
                           for rgb in PATCH_RGB.reshape(-1, 3)]).arrange(RIGHT, buff=0.0)
        words = VGroup(*[VGroup(Rectangle(width=words_w, height=0.6, color=LEARN_C, stroke_width=2)
                                .set_fill(LEARN_C, 0.25), T(str(i), size=26)) for i in WORD_IDS])
        for w in words:
            w[1].move_to(w[0])
        words.arrange(RIGHT, buff=0.04)
        hand = Rectangle(width=cell_w, height=0.6, color=X_C, stroke_width=2).set_fill(X_C, 0.3)   # the hand: task space
        readout = Rectangle(width=cell_w, height=0.6, color=EMPH, stroke_width=3).set_fill(EMPH, 0.15)
        row = VGroup(patches, words, hand, readout).arrange(RIGHT, buff=gap).move_to([0, y, 0])
        tags = VGroup(label(f"{G * G} image patches", size=26).next_to(patches, DOWN, buff=0.15),
                      label(f"{len(WORDS)} words", size=26).next_to(words, DOWN, buff=0.15),
                      label("hand", size=26).next_to(hand, DOWN, buff=0.15),
                      label("read-out", size=26).next_to(readout, DOWN, buff=0.5))    # a line lower than "hand"
        title = T(f"one row of {FLOW.n_prefix} tokens", size=34).next_to(row, UP, buff=0.35)

        # the image's 12 x 12 grid, and one square per patch on top of it, to fly into the row
        img = self.camera_view[0]
        side = img.height / G
        grid = VGroup(*[Line(img.get_corner(UL) + side * k * RIGHT, img.get_corner(DL) + side * k * RIGHT,
                             stroke_width=1, color=INK, stroke_opacity=0.6) for k in range(1, G)],
                      *[Line(img.get_corner(UL) + side * k * DOWN, img.get_corner(UR) + side * k * DOWN,
                             stroke_width=1, color=INK, stroke_opacity=0.6) for k in range(1, G)])
        squares = VGroup(*[Square(side, stroke_width=0).set_fill(ManimColor(PATCH_RGB[r, c]), 1.0)
                           .move_to(img.get_corner(UL) + side * (c + 0.5) * RIGHT + side * (r + 0.5) * DOWN)
                           for r in range(G) for c in range(G)])
        name = T("a vision-language-action model: a VLA", size=36).move_to([0, -2.4, 0])
        with self.say("This part builds a small one, a vision language action model, or VLA.") as tr:
            self.play(FadeOut(self.source_tags), run_time=0.8)
            self.play(FadeIn(name, shift=0.2 * UP), run_time=1.0)
            self.wait(max(0.1, tr.get_remaining_duration()))
        self.play(FadeOut(name), run_time=0.5)
        self.remove(name)
        with self.say("First, everything becomes a token. The image is cut into a grid of twelve by twelve patches, "
                      "and each patch becomes one vector.") as tr:
            self.wait_until(tr, 0.25)
            self.play(Create(grid), run_time=1.5)
            self.wait_until(tr, 0.7)                                                      # "each patch becomes ..."
            self.add(squares)
            self.play(LaggedStart(*[ReplacementTransform(s, p) for s, p in zip(squares, patches)], lag_ratio=0.01),
                      FadeIn(tags[0]), run_time=max(1.6, tr.get_remaining_duration()))
        self.remove(*squares)
        self.add(patches)
        sentence_words = self.sentence
        with self.say("The sentence becomes eight word tokens, the hand one more, and a last token, the read out, is "
                      "where the answer will appear.") as tr:
            self.play(LaggedStart(*[FadeInto(w.copy(), c) for w, c in zip(sentence_words, words)], lag_ratio=0.12),
                      FadeIn(tags[1]), run_time=2.0)
            self.wait_until(tr, 0.42)                                                     # "the hand one more"
            self.play(FadeTransform(self.hand_values.copy(), hand), FadeIn(tags[2]), run_time=1.2)
            self.wait_until(tr, 0.62)                                                     # "the read out"
            self.play(FadeIn(readout, scale=1.3), FadeIn(tags[3]), run_time=max(1.0, tr.get_remaining_duration()))
        with self.say("One row of a hundred and fifty four tokens.") as tr:
            self.play(FadeOut(self.camera_view), FadeOut(grid), FadeOut(sentence_words), FadeOut(self.hand_values),
                      run_time=1.0)
            self.play(FadeIn(title, shift=0.15 * UP), run_time=max(0.6, tr.get_remaining_duration()))
        self.remove(self.camera_view, grid, sentence_words, self.hand_values)
        self.wait(0.5)

        # the transformer over the row, and attention from the read-out to the word "red" and the red cube's patches
        box = RoundedRectangle(corner_radius=0.2, width=row.width + 0.3, height=1.5).set_fill(LEARN_C, 0.12) \
            .set_stroke(LEARN_C, 3).move_to([0, 0.15, 0])
        box_tag = T("transformer: four layers", size=30, color=LEARN_C).move_to(box)
        self.play(FadeOut(title), run_time=0.6)
        self.remove(title)
        start = words[2].get_top() + 0.04 * UP                         # the word "red"
        arcs = VGroup(*[ArcBetweenPoints(start, patches[i].get_top() + 0.04 * UP, angle=1.0, color=EMPH, stroke_width=2.5)
                        for i in RED_PATCHES])
        marked = VGroup(words[2][0].copy().set_stroke(EMPH, 4).set_fill(opacity=0),
                        *[patches[i].copy().set_fill(EMPH, 1.0) for i in RED_PATCHES])
        with self.say("A transformer reads the whole row at once. Every token can look at every other, so the word "
                      "red can meet the red patches.") as tr:
            self.play(FadeIn(box), FadeIn(box_tag), run_time=1.2)
            self.wait_until(tr, 0.55)                                                     # "so the word red ..."
            self.play(FadeIn(marked), LaggedStart(*[Create(a) for a in arcs], lag_ratio=0.1),
                      run_time=max(1.5, tr.get_remaining_duration()))
        rx = readout.get_center()[0]
        out_arrow = Arrow([rx, box.get_top()[1] + 0.05, 0], [rx, box.get_top()[1] + 1.25, 0], buff=0.0, color=EMPH,
                          stroke_width=4)
        through = DashedLine(readout.get_top(), [rx, box.get_bottom()[1], 0], color=EMPH, stroke_width=2.5)
        out_tag = T("a chunk of eight moves of the hand", size=30).next_to(out_arrow, LEFT, buff=0.3)
        with self.say("What comes out at the read out has to become actions: a chunk of eight moves of the "
                      "hand.") as tr:
            self.play(FadeOut(arcs), FadeOut(marked), Create(through), run_time=0.8)
            self.play(GrowArrow(out_arrow), FadeIn(out_tag, shift=0.2 * LEFT), run_time=max(1.0, tr.get_remaining_duration()))
        self.wait(0.8)
        end_act(self)

    # ------------------------------------------------------------------------------------- act 2: two heads
    def two_heads(self):
        lo = min(FLOW_PATHS.min(), TOKEN_PATH.min()) - 0.5
        hi = max(FLOW_PATHS.max(), TOKEN_PATH.max()) + 0.5
        step = 2 if hi - lo <= 16 else 4
        lo, hi = step * np.floor(lo / step), step * np.ceil(hi / step)

        def panel(cx):
            axes = Axes(x_range=[0, 8, 1], y_range=[lo, hi, step], x_length=5.0, y_length=3.0, tips=False,
                        axis_config={"color": MUTED, "stroke_width": 2}).move_to([cx, -0.9, 0])
            zero = DashedLine(axes.c2p(0, 0), axes.c2p(8, 0), color=FAINT, stroke_width=1.5)
            yt = VGroup(*[label(num(v, 0), size=26).next_to(axes.c2p(0, v), LEFT, buff=0.1)
                          for v in np.arange(lo, hi + 1e-9, step) if round(v / step) % 2 == 0])
            xl = label("step in the chunk", size=26).next_to(axes, DOWN, buff=0.12)
            yl = label("hand height (cm)", size=26).next_to(axes.c2p(0, hi), UP, buff=0.12).align_to(axes, LEFT)
            return axes, VGroup(axes, zero, yt, xl, yl)

        ax_l, frame_l = panel(-3.3)
        ax_r, frame_r = panel(3.3)
        title_l = T("actions as words", size=34).move_to([-3.3, 2.75, 0])
        title_r = T("actions as a flow", size=34).move_to([3.3, 2.75, 0])
        divider = DashedLine([0, 2.9, 0], [0, -2.45, 0], color=FAINT, stroke_width=1.5)

        def strip(n):
            """The 32 action tokens, the first n decoded: a cell each, with a tick at its bin's value."""
            cells = VGroup()
            for i in range(32):
                cell = Rectangle(width=0.14, height=0.42, color=MUTED, stroke_width=1.5)
                tick_y = 0.19 * TOKEN_CHUNK.reshape(-1)[i]
                tick = Line(0.06 * LEFT, 0.06 * RIGHT, color=EMPH, stroke_width=4).shift(tick_y * UP)
                cell.set_fill(LEARN_C, 0.35 if i < n else 0.0)
                tick.set_opacity(1.0 if i < n else 0.0)
                cells.add(VGroup(cell, tick))
            cells.arrange(RIGHT, buff=0.03)
            for g in range(1, 8):                                            # a little more room between steps
                for cell in cells[4 * g:]:
                    cell.shift(0.05 * RIGHT)
            cells.move_to([-3.3, 2.0, 0])
            text = (f"token {n} of 32: one pass each" if n else
                    f"each number: one of {TOKENS.tokenizer.n_bins} bins")
            count = label(text, size=26).next_to(cells, DOWN, buff=0.12)
            return VGroup(cells, count)

        def token_path(n):
            """The height path of the decoded steps so far (n tokens decoded: n // 4 complete steps)."""
            k = n // 4
            pts = [ax_l.c2p(i, TOKEN_PATH[i]) for i in range(k + 1)]
            def mark(i, shown):
                """Step i's point: a filled dot if its action closes the fingers, a ring (black inside) if not."""
                closed = TOKEN_CHUNK[i - 1, 3] > 0
                m = Circle(radius=0.1).move_to(ax_l.c2p(i, TOKEN_PATH[i]))
                m.set_stroke(X_C, 3, opacity=1.0 if shown else 0.0)
                m.set_fill(X_C if closed else BG_C, 1.0 if shown else 0.0)
                return m

            marks = VGroup(*[mark(i, i <= k) for i in range(1, 9)])
            return VGroup(curve(pts, X_C, 4), marks)

        tokens_now = strip(0)
        path_now = token_path(0)
        # the binning, on a ruler from -1 to 1: the chunk's first dz and the bin it falls in (the token's index)
        x0, x1, ry = -6.0, -0.6, 0.0
        n_bins = TOKENS.tokenizer.n_bins
        at = lambda v: x0 + (v + 1) / 2 * (x1 - x0)
        ticks = VGroup(*[Line([at(-1 + 2 * k / n_bins), ry - h, 0], [at(-1 + 2 * k / n_bins), ry + h, 0], color=MUTED,
                              stroke_width=1.5) for k in range(n_bins + 1) for h in [0.14 if k % 8 == 0 else 0.07]])
        ends = VGroup(*[label(t, size=26).next_to([at(v), ry - 0.14, 0], DOWN, buff=0.12)
                        for t, v in (("−1", -1), ("0", 0), ("+1", 1))])
        ruler = VGroup(Line([x0, ry, 0], [x1, ry, 0], color=MUTED, stroke_width=2), ticks, ends)
        v, k = float(TOKEN_CHUNK[0, 2]), int(TOKEN_IDS[2])                 # the decoded dz of the chunk's first step
        assert np.isclose(-1 + (k + 0.5) * 2 / n_bins, v)                 # the bin's centre is the decoded number
        cell = Rectangle(width=at(-1 + 2 * (k + 1) / n_bins) - at(-1 + 2 * k / n_bins), height=0.36, color=EMPH,
                         stroke_width=3).move_to([at(v), ry, 0])
        mark_tag = label(f"dz = {num(v)}  →  bin {k}", size=28, color=EMPH)
        mark_tag.next_to(cell, UP, buff=0.25)
        mark_tag.shift((max(x0 - mark_tag.get_left()[0], 0) + min(x1 - mark_tag.get_right()[0], 0)) * RIGHT)
        bin_mark = VGroup(cell, mark_tag)
        key = VGroup(VGroup(Circle(radius=0.1).set_stroke(X_C, 3).set_fill(BG_C, 1.0), label("open", size=26))
                     .arrange(RIGHT, buff=0.12),
                     VGroup(Circle(radius=0.1).set_stroke(X_C, 3).set_fill(X_C, 1.0), label("closed", size=26))
                     .arrange(RIGHT, buff=0.12))
        key.arrange(RIGHT, buff=0.4).next_to(ax_l.c2p(8, hi), DOWN + LEFT, buff=0.1)
        with self.say("There are two ways. The first writes actions as words: each number is cut into sixty four "
                      "bins, and its bin becomes a token.") as tr:
            self.play(FadeIn(title_l), FadeIn(divider), run_time=0.8)
            self.play(FadeIn(tokens_now), run_time=1.0)
            self.wait_until(tr, 0.45)                                        # "each number is cut into 64 bins"
            self.play(Create(ruler[0]), LaggedStart(*[Create(t) for t in ruler[1]], lag_ratio=0.02),
                      FadeIn(ruler[2]), run_time=1.4)
            self.wait_until(tr, 0.72)                                        # "and its bin becomes a token"
            self.play(FadeIn(bin_mark), run_time=0.8)
            self.play(Indicate(tokens_now[0][2][0], color=EMPH, scale_factor=1.4),             # dz of step 0
                      run_time=max(0.8, tr.get_remaining_duration()))
        with self.say("The tokens come out one at a time, each from a new pass of the transformer. Thirty two "
                      "numbers take thirty two passes.") as tr:
            self.play(FadeOut(ruler), FadeOut(bin_mark), run_time=0.5)
            self.play(FadeIn(frame_l), FadeIn(key), run_time=0.8)
            self.add(path_now)
            both = VGroup(tokens_now, path_now)
            self.play(rebuild(both, lambda a: VGroup(strip(int(round(32 * a))), token_path(int(round(32 * a)))),
                              rate_func=linear), run_time=max(2.0, tr.get_remaining_duration() - 0.2))
        with self.say("Turned back into numbers, they give the gripper's path: down, close, and up.") as tr:
            low = int(np.argmin(TOKEN_PATH))
            first_closed = int(np.argmax(TOKEN_CHUNK[:, 3] > 0)) + 1
            marks = both[1][1]
            self.play(Indicate(marks[low - 1], color=EMPH, scale_factor=1.6), run_time=1.0)
            self.play(Indicate(marks[first_closed - 1], color=EMPH, scale_factor=1.6), run_time=1.0)
            self.play(Indicate(marks[7], color=EMPH, scale_factor=1.6), run_time=max(1.0, tr.get_remaining_duration()))

        def flow_drawing(s):
            """The six draws after s of 10 Euler steps (s may be fractional: between two steps, linearly)."""
            s0 = int(np.floor(min(s, 9.999)))
            f = s - s0
            paths = (1 - f) * FLOW_PATHS[:, s0] + f * FLOW_PATHS[:, min(s0 + 1, 10)]
            final = s >= 10
            lines = VGroup(*[curve([ax_r.c2p(i, p[i]) for i in range(9)], X_C if final else LEARN_C,
                                   3, 0.9 if final else 0.75) for p in paths])
            count = label(f"Euler step {int(round(s))} of 10 (after one pass)", size=26)
            return VGroup(lines, count.move_to([3.3, 1.6, 0]))

        flow_now = flow_drawing(0)
        noise_tag = label("six draws of noise", size=26, color=LEARN_C).move_to([3.3, 2.05, 0])
        chunks_tag = label("six draws, now chunks", size=26).move_to(noise_tag)      # after the tenth step
        with self.say("The second way treats the chunk as a flow. Start from noise, read the transformer's output "
                      "once, and let a small network straighten the noise into a chunk in ten steps.") as tr:
            self.play(FadeIn(title_r), FadeIn(frame_r), run_time=0.8)
            self.play(FadeIn(flow_now), FadeIn(noise_tag), run_time=1.0)
            self.wait_until(tr, 0.55)                                                     # "and let a small network"
            self.play(rebuild(flow_now, lambda a: flow_drawing(10 * a), rate_func=linear),
                      run_time=max(3.0, tr.get_remaining_duration() - 0.6))
            self.play(FadeOut(noise_tag), FadeIn(chunks_tag), run_time=0.6)
        t_l = T(f"{MS_TOKENS:.0f} ms per chunk", size=34).move_to([-3.3, -3.18, 0])
        t_r = T(f"{MS_FLOW:.0f} ms per chunk", size=34).move_to([3.3, -3.18, 0])
        where = label("measured on the CPU of the computer that trained them", size=26).move_to([0, -2.75, 0])
        with self.say("On the computer that trained them, a chunk took about seventy seven milliseconds as tokens, "
                      "and twenty two as a flow.") as tr:
            self.play(FadeOut(frame_l[3]), FadeOut(frame_r[3]), run_time=0.5)          # the x labels make room
            # the tags rise 0.1 as they fade in: from 0.2 the descenders of "per" dipped below y = -3.5 mid-fade
            self.play(FadeIn(where), FadeIn(t_l, shift=0.1 * UP), run_time=1.2)
            self.wait_until(tr, 0.75)
            self.play(FadeIn(t_r, shift=0.1 * UP), run_time=max(0.8, tr.get_remaining_duration()))
        self.wait(1.0)
        end_act(self)

    # ------------------------------------------------------------------------------------- act 3: two instructions
    def two_instructions(self):
        big = framed(SCENE_FIRST, 5.2, [-3.1, -0.15, 0])
        img = big[0]
        demos = T(f"{FLOW_M['demonstrations']:,} demonstrations of four sentences".replace(",", " "), size=32)
        demos.move_to([0, 0.4, 0])
        with self.say("Trained on two thousand four hundred demonstrations of four sentences, does it read the "
                      "sentence?") as tr:
            self.play(FadeIn(demos), run_time=1.0)
            self.wait(max(0.1, tr.get_remaining_duration() - 1.0))
            self.play(FadeOut(demos), FadeIn(big), run_time=1.0)
        self.remove(demos)
        pts = [to_scene(uv, img, BIG) for uv in PIXEL_PATHS]
        ends = [framed(END_FRAMES[0], 2.0, [3.1, 1.3, 0]), framed(END_FRAMES[1], 2.0, [3.1, -1.6, 0])]
        texts = [T(f"“{instruction(task)}”", size=28).next_to(end, UP, buff=0.08)   # each sentence on its own inset
                 for task, end in zip(PAIR, ends)]

        def path(i, a):
            """Instruction i's hand path on the image, the first fraction a of it, and its grasp point."""
            p = pts[i]
            k = max(2, int(round(a * len(p))))
            line = curve(p[:k], X_C, 5 if i == 0 else 3)
            if i == 1:
                line = DashedVMobject(line, num_dashes=max(2, k // 2))
            g = grasp[i]
            dot = Dot(p[g], radius=0.09, color=X_C).set_opacity(1.0 if k > g else 0.0)
            return VGroup(line, dot)

        grasp = [run["grasp"] - start for run, start in zip(TWICE, PATH_START)]   # in the clipped paths
        tags = [label("“red”", size=28, color=INK), label("“green”", size=28, color=INK)]
        red_at = pts[0][grasp[0]]                                  # the red tag sits just outside the picture
        tags[0].next_to([img.get_right()[0], red_at[1], 0], RIGHT, buff=0.25)
        leader = Line(red_at, tags[0].get_left() + 0.08 * LEFT, color=MUTED, stroke_width=2)
        tags[0] = VGroup(leader, tags[0])
        green_at = pts[1][grasp[1]]                                # and the green one just below it
        tags[1].next_to([green_at[0], img.get_bottom()[1], 0], DOWN, buff=0.22)
        tags[1] = VGroup(DashedLine(green_at, tags[1].get_top() + 0.06 * UP, color=MUTED, stroke_width=2,
                                    dash_length=0.06), tags[1])
        p0, p1 = path(0, 0), path(1, 0)
        with self.say("Same scene, same hand. Ask for the red cube, and it goes to the red cube.") as tr:
            self.play(FadeIn(texts[0]), run_time=0.8)
            self.add(p0)
            self.play(rebuild(p0, lambda a: path(0, a), rate_func=linear), run_time=max(2.0, tr.get_remaining_duration() - 1.0))
            self.play(FadeIn(tags[0]), FadeIn(ends[0]), run_time=1.0)
        end_tag = VGroup(label("the end of each episode,", size=26), label("the arm moved aside", size=26))
        end_tag.arrange(DOWN, buff=0.06).next_to(ends[1], DOWN, buff=0.12)
        with self.say("Change one word to green, and it goes to the green one.") as tr:
            self.play(FadeIn(texts[1]), run_time=0.8)
            self.add(p1)
            self.play(rebuild(p1, lambda a: path(1, a), rate_func=linear), run_time=max(2.0, tr.get_remaining_duration() - 1.0))
            self.play(FadeIn(tags[1]), FadeIn(ends[1]), FadeIn(end_tag), run_time=1.0)
        self.wait(2.0)                                                # time to look at both end states
        right = Group(*texts, *ends, end_tag)
        score = VGroup(T(f"flow head  {SUCCESS_FLOW:.3f}", size=40), T(f"token head  {SUCCESS_TOKENS:.3f}", size=40))
        score.arrange(DOWN, buff=0.45, aligned_edge=LEFT).move_to([3.3, 1.1, 0])    # room below for the device
        score_tag = VGroup(label("success on the four training sentences", size=28),
                           label(f"{EPISODES} episodes for each head", size=28)).arrange(DOWN, buff=0.12)
        score_tag.next_to(score, UP, buff=0.45)
        where = VGroup(label("evaluated on the GPU", size=26),
                       label("of the computer that trained them", size=26)).arrange(DOWN, buff=0.08)
        where.next_to(score, DOWN, buff=0.45)
        with self.say("Over eighty test episodes, the flow version succeeds in all of them, the token version in nine "
                      "of ten.") as tr:
            self.play(FadeOut(right), run_time=0.8)
            self.remove(*right)
            self.play(FadeIn(score_tag), FadeIn(score[0]), FadeIn(where), run_time=1.2)
            self.wait_until(tr, 0.7)
            self.play(FadeIn(score[1]), run_time=max(0.8, tr.get_remaining_duration()))
        self.wait(1.0)
        end_act(self)

    # ------------------------------------------------------------------------------------- act 4: held out
    def held_out(self):
        cw, ch = 2.1, 0.85
        cubes, zones = CUBE_COLOURS, ZONE_COLOURS
        origin = np.array([-3.2, 0.55, 0])

        def cell_at(r, c):
            return origin + np.array([c * (cw + 0.1), -r * (ch + 0.1), 0])

        cells, values = VGroup(), VGroup()
        for r, cube in enumerate(cubes):
            for c, zone in enumerate(zones):
                held = (cube, zone) in HELD
                box = Rectangle(width=cw, height=ch, color=EMPH if held else MUTED, stroke_width=4 if held else 2)
                box.move_to(cell_at(r, c))
                cells.add(box)
                values.add(T(num(PER_TASK[(cube, zone)]), size=36, color=EMPH if held else INK).move_to(box))
        row_tags = VGroup(*[label(f"{cube} cube", size=28).next_to(cells[2 * r], LEFT, buff=0.3) for r, cube in enumerate(cubes)])
        col_tags = VGroup(*[label(f"{zone} zone", size=28).next_to(cells[c], UP, buff=0.2) for c, zone in enumerate(zones)])
        what = label("flow head: success per sentence", size=28).next_to(col_tags, UP, buff=0.3)
        held_cells = VGroup(*[cells[2 * cubes.index(cu) + zones.index(zo)] for cu, zo in HELD])
        held_tag = VGroup(Rectangle(width=0.5, height=0.3, color=EMPH, stroke_width=4), label("held out", size=28, color=EMPH))
        held_tag.arrange(RIGHT, buff=0.2).next_to(cells[5], RIGHT, buff=0.4)
        with self.say("Two sentences were held out: red into purple, and blue into yellow. Every word was in "
                      "training, just never in these pairs.") as tr:
            self.play(FadeIn(cells), FadeIn(row_tags), FadeIn(col_tags), FadeIn(what), run_time=1.4)
            self.play(Indicate(held_cells, color=EMPH, scale_factor=1.05), FadeIn(held_tag), run_time=1.2)
            self.wait_until(tr, 0.55)                                                     # "every word was in training"
            words_used = VGroup(row_tags[cubes.index("red")], row_tags[cubes.index("blue")], *col_tags)
            self.play(Indicate(words_used, color=EMPH, scale_factor=1.1), run_time=1.2)
            training_cells = VGroup(*[cells[2 * cubes.index(cu) + zones.index(zo)] for cu, zo in TRAIN])
            self.play(Indicate(training_cells, color=INK, scale_factor=1.04), run_time=max(1.0, tr.get_remaining_duration()))
        held_values = VGroup(*[values[2 * cubes.index(cu) + zones.index(zo)] for cu, zo in HELD])
        train_values = VGroup(*[v for i, v in enumerate(values) if v not in held_values])
        with self.say("Here it mostly fails.") as tr:
            self.play(FadeIn(train_values), run_time=0.6)
            self.play(FadeIn(held_values, scale=1.3), run_time=max(0.8, tr.get_remaining_duration()))
        self.wait(0.5)
        blue_yellow = cells[2 * cubes.index("blue") + zones.index("yellow")]
        green_yellow = cells[2 * cubes.index("green") + zones.index("yellow")]
        inset = framed(WRONG_END, 2.9, [3.6, 0.75, 0])
        inset_tag = VGroup(label(f"in {GREEN_TO_YELLOW} of {len(WHAT)} episodes:", size=28, color=EMPH),
                           label("the green cube, to the yellow zone", size=28, color=EMPH),
                           label("(one of them, the arm moved aside)", size=26)).arrange(DOWN, buff=0.1)
        inset_tag.next_to(inset, DOWN, buff=0.2)
        with self.say("Asked to put the blue cube in the yellow zone, in fourteen of twenty episodes it moves the "
                      "green cube there instead. Green into yellow is a sentence it knows.") as tr:
            self.play(Indicate(blue_yellow, color=EMPH, scale_factor=1.08), FadeOut(held_tag), run_time=1.0)
            self.play(FadeIn(inset), FadeIn(inset_tag[:2]), run_time=1.6)
            self.wait_until(tr, 0.5)
            self.play(FadeIn(inset_tag[2], shift=0.1 * UP), run_time=1.0)
            self.wait_until(tr, 0.72)                                                     # "green into yellow ..."
            self.play(Indicate(VGroup(green_yellow, values[2 * cubes.index("green")]), color=EMPH, scale_factor=1.1),
                      run_time=max(1.0, tr.get_remaining_duration()))
        self.wait(0.8)
        end_act(self)

        rows = [("TinyVLA, flow head", HELD_FLOW, LEARN_C, "sees the camera and the sentence"),
                ("TinyVLA, token head", HELD_TOKENS, LEARN_C, "sees the camera and the sentence"),
                ("full-state network", FULL_HELD, MUTED, "exact positions; must match words to cubes"),
                ("target-state network", TARGET_HELD, REF_C, "handed the right cube by the simulator")]
        bars, x0, scale = VGroup(), 0.9, 4.0
        for i, (name, v, color, sees) in enumerate(rows):
            y = 1.3 - 1.05 * i
            bar = Rectangle(width=max(scale * v, 0.02), height=0.42, stroke_width=0).set_fill(color, 0.85)
            bar.move_to([x0, y, 0], aligned_edge=LEFT)
            name_t = T(name, size=28).next_to([x0, y, 0], LEFT, buff=0.3)
            sees_t = label(sees, size=26).next_to(name_t, DOWN, buff=0.08).align_to(name_t, RIGHT)
            val = T(num(v, 3), size=30).next_to(bar, RIGHT, buff=0.2)
            bars.add(VGroup(bar, name_t, sees_t, val))
        head = label("success on the two held-out sentences", size=28).move_to([0, 2.45, 0])
        with self.say("A small network given every cube's exact position, but left to match the words itself, fails "
                      "too. One handed the right cube does not.") as tr:
            self.play(FadeIn(head), FadeIn(bars[0]), FadeIn(bars[1]), run_time=1.2)
            self.play(FadeIn(bars[2]), run_time=1.2)
            self.wait_until(tr, 0.55)                                                     # "fails too"
            self.play(Indicate(VGroup(bars[2][0], bars[2][3]), color=EMPH, scale_factor=1.15), run_time=1.0)
            self.wait_until(tr, 0.72)                                                     # "one handed the right cube"
            self.play(FadeIn(bars[3]), run_time=max(1.0, tr.get_remaining_duration()))
        lesson = T("the gap is in tying words to things, not in seeing", size=34, color=EMPH).move_to([0, -3.0, 0])
        sentences = [T(instruction(task), size=30) for task in TRAIN]
        box_w = max(s.width for s in sentences) + 0.6                    # every sentence inside its box with room
        commands = VGroup(*[VGroup(RoundedRectangle(corner_radius=0.12, width=box_w, height=0.62).set_stroke(MUTED, 2),
                                   s) for s in sentences])
        for c in commands:
            c[1].move_to(c[0])
        commands.arrange(DOWN, buff=0.22).move_to([0, 0.15, 0])
        commands_tag = label("four sentences, four whole commands", size=28).next_to(commands, UP, buff=0.3)
        with self.say("So the gap is in tying words to things, not in seeing. Four sentences can be learned as four "
                      "whole commands.") as tr:
            self.play(FadeIn(lesson), run_time=1.2)
            self.wait_until(tr, 0.57)                                                     # "four sentences ..."
            self.play(FadeOut(bars), FadeOut(head), run_time=0.6)
            self.play(LaggedStart(*[FadeIn(c, shift=0.15 * RIGHT) for c in commands], lag_ratio=0.25),
                      FadeIn(commands_tag), run_time=max(1.2, tr.get_remaining_duration()))
        self.wait(1.0)
        end_act(self)

        stages = [("images and text\nfrom the web", INK), ("a vision-language\nmodel", LEARN_C),
                  ("robot\ndemonstrations", REF_C), ("a VLA", LEARN_C)]
        boxes = VGroup()
        for text, color in stages:
            t = T(text, size=30, line_spacing=0.8)
            b = RoundedRectangle(corner_radius=0.15, width=t.width + 0.5, height=1.5).set_stroke(color, 3) \
                .set_fill(color, 0.15)
            boxes.add(VGroup(b, t.move_to(b)))
        # web -> vision-language model -> VLA in a row; the robot demonstrations join the last arrow from below, so
        # that they read as added to the pretrained model, not as made by it
        row = VGroup(boxes[0], boxes[1], boxes[3]).arrange(RIGHT, buff=0.75)
        boxes[3].shift(2.4 * RIGHT)                                       # room for the joining arrow
        row.move_to([0, 1.1, 0])
        assert row.width <= 12.6                                          # inside the safe area, unscaled
        arrow_style = dict(color=MUTED, stroke_width=3, tip_length=0.2, max_tip_length_to_length_ratio=0.4,
                           max_stroke_width_to_length_ratio=10)         # the same tip and shaft on short and long arrows
        to_vla = Arrow(boxes[1].get_right(), boxes[3].get_left(), buff=0.1, **arrow_style)
        boxes[2].move_to([to_vla.get_center()[0], -1.2, 0])
        join = Arrow(boxes[2].get_top(), to_vla.get_center() + 0.04 * DOWN, buff=0.0, **arrow_style)
        arrows = VGroup(Arrow(boxes[0].get_right(), boxes[1].get_left(), buff=0.1, **arrow_style), to_vla, join)
        meaning = label("“red” already means red", size=28, color=LEARN_C).next_to(boxes[1], UP, buff=0.3)
        link = label("only links known words to motion", size=28, color=REF_C).next_to(boxes[2], DOWN, buff=0.3)
        with self.say("Large models start from a network pretrained on images and text from the web, where red has "
                      "met thousands of red things.") as tr:
            self.play(FadeIn(boxes[0]), run_time=1.0)
            self.play(GrowArrow(arrows[0]), FadeIn(boxes[1]), run_time=1.2)
            self.play(FadeIn(meaning), run_time=max(0.8, tr.get_remaining_duration()))
        with self.say("The robot data then only has to link words it already knows to motion.") as tr:
            self.play(FadeIn(boxes[2]), GrowArrow(join), GrowArrow(to_vla), FadeIn(boxes[3]), run_time=1.4)
            self.play(FadeIn(link), run_time=max(1.0, tr.get_remaining_duration()))
        self.wait(1.0)
