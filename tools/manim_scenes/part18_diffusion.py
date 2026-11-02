"""Part 18 - diffusion and flow-matching policies.

Hook: the two-way fork of Part 17, two demonstrations and the regressor's plan between them, in the obstacle; ACT's
latent picks a side, a sampler draws whole plans.  Act 1: a ring of eight clumps; noise particles walking into the
clumps by DDPM's hundred steps; how one training example is made (noise a point, predict the noise; which clumps
could have made it); DDIM's clock against DDPM's, then its one jump landing at the mean and its twenty jumps reaching
the ring.  Act 2: flow matching trains on straight lines (points sliding along them at constant speed), but the
particles it moves follow bending paths (first inwards, then out to a clump); success against steps for DDIM and
flow.  Act 3: the flow policy on the reaching task, conditioned on the state; sixteen noisy chunks denoising into
plans on both sides; one Euler step gives the average plan; closed loop.  Act 4: cloning, ACT, diffusion and flow on
pick-and-place, with cloning's spread over eight seeds, the network calls of one plan and the action change.

Everything on screen is computed by r101 when the scene renders: the ring models are trained here with the
notebook's recipe (and cached in media/part18_cache, which git ignores), the policies and their measurements come
from the shipped checkpoints.  Every fact the narration states in words is asserted below.
"""
from style import *
import torch
from r101.core import seed_everything
from r101.envs.reach2d import GOAL, OBSTACLE, START, Reach2D
from r101.learn.act import act_chunk_fn, load_act
from r101.learn.act import ChunkExecutor
from r101.learn.bc import evaluate_reach, load_bc
from r101.learn.diffusion import (cosine_schedule, ddim_sample, flow_sample, generative_train, load_generative,
                                  make_chunk_policy, save_generative, toy_dataset)
from r101.learn.hub import load_checkpoint, load_demos, require

# ---- the ring and its two models (the notebook's recipe: 2,000 steps, 128 wide, seed 0)
RING = toy_dataset("ring", 20000, np.random.default_rng(0))
MODES = 2.0 * np.stack([np.cos(np.arange(8) * PI / 4), np.sin(np.arange(8) * PI / 4)], axis=1)
SCHEDULE = cosine_schedule(100)
CACHE = pathlib.Path(__file__).resolve().parents[2] / "media" / "part18_cache"


def ring_model(kind):
    """The notebook's ring model of this kind, trained once and cached."""
    path = CACHE / f"ring_{kind}.pt"
    if not path.exists():
        CACHE.mkdir(parents=True, exist_ok=True)
        model, _ = generative_train(kind, RING, None, steps=2000, device="cpu", seed=0)
        save_generative(path, model, {"kind": kind})
    return load_generative(path)[0]


DDPM, FLOW = ring_model("ddpm"), ring_model("flow")


def near_share(x):
    """Share of samples within 0.3 (three standard deviations) of a mode."""
    return float((np.linalg.norm(np.asarray(x)[:, None] - MODES[None], axis=2).min(axis=1) < 0.3).mean())


def ddpm_walk(n, seed):
    """Every state of DDPM's reverse walk for n particles: (101, n, 2), x_T first."""
    rng = np.random.default_rng(seed)
    beta, alpha, abar = (SCHEDULE[k] for k in ("beta", "alpha", "alpha_bar"))
    x = beta.new_tensor(rng.standard_normal((n, 2)).astype(np.float32))
    out = [x.numpy()]
    for t in range(100, 0, -1):
        eps = DDPM(x, t / 100).detach()
        x = (x - beta[t] / (1 - abar[t]) ** 0.5 * eps) / alpha[t] ** 0.5
        if t > 1:
            noise = x.new_tensor(rng.standard_normal((n, 2)).astype(np.float32))
            x = x + (beta[t] * (1 - abar[t - 1]) / (1 - abar[t])) ** 0.5 * noise
        out.append(x.numpy())
    return np.array(out)


def ddim(n, steps, seed=1):
    seed_everything(seed)
    return ddim_sample(DDPM, None, (n, 2), SCHEDULE, steps).numpy()


def flow(n, steps, seed=1):
    seed_everything(seed)
    return flow_sample(FLOW, None, (n, 2), steps).numpy()


@torch.no_grad()
def ddim_path(n, steps, seed=1):
    """Every state of ddim_sample's jumps for n particles, x_T first: (steps + 1, n, 2); ends where ddim() does."""
    seed_everything(seed)
    abar = SCHEDULE["alpha_bar"]
    times = np.linspace(100, 0, steps + 1).round().astype(int)
    x = torch.randn((n, 2))
    out = [x.numpy()]
    for t, s in zip(times[:-1], times[1:]):
        eps = DDPM(x, t / 100)
        x0 = (x - torch.sqrt(1 - abar[t]) * eps) / torch.sqrt(abar[t])
        x = torch.sqrt(abar[s]) * x0 + torch.sqrt(1 - abar[s]) * eps
        out.append(x.numpy())
    return np.array(out)


WALK = ddpm_walk(300, seed=1)
assert near_share(WALK[-1]) > 0.95                           # "each particle lands in one of the clumps"
ONE_JUMP, TWENTY_JUMPS = ddim(400, 1), ddim(400, 20)
ONE_PATH, TWENTY_PATH = ddim_path(400, 1), ddim_path(400, 20)
assert np.allclose(ONE_PATH[-1], ONE_JUMP, atol=1e-5) and np.allclose(TWENTY_PATH[-1], TWENTY_JUMPS, atol=1e-5)
assert np.allclose(ONE_PATH[0], TWENTY_PATH[0])              # both panels start from the same noise
assert near_share(ONE_JUMP) < 0.05 and near_share(TWENTY_JUMPS) > 0.9      # "one jump: the middle; twenty: the ring"
assert np.median(np.linalg.norm(ONE_JUMP, axis=1)) < 1.0      # "the samples pile up in the middle" (ring radius 2)
seed_everything(2)
FLOW_PATHS = flow_sample(FLOW, None, (90, 2), 50, return_path=True)[1].numpy()
RADIUS = np.linalg.norm(FLOW_PATHS, axis=2).mean(axis=1)
assert RADIUS[12] < RADIUS[0] - 0.1 and RADIUS[-1] > 1.9    # "first towards the middle, then out to a clump"
IN_VIEW = np.linalg.norm(FLOW_PATHS, axis=2).max(axis=0) <= 3.0   # paths drawn whole, never clamped into kinks
assert IN_VIEW.sum() >= 85                                   # the few that start outside the view are left out
STEPS = [1, 2, 5, 10, 20]
QUALITY = {"DDIM": [near_share(ddim(2000, n)) for n in STEPS], "flow": [near_share(flow(2000, n)) for n in STEPS]}
assert all(q[0] < 0.05 for q in QUALITY.values())                                  # "one step is the average"
assert all(abs(a - b) < 0.05 for a, b in zip(QUALITY["DDIM"][2:], QUALITY["flow"][2:]))   # "about equally good"
assert all(q[3] > 0.85 for q in QUALITY.values())                                  # "ten steps make samples"

# ---- the reaching task: two demonstrations, the regressor's plan, the flow policy (shipped checkpoints)
DEMOS = load_demos("reach_demos.npz")[0]
FIRST = {side: int(np.flatnonzero(DEMOS["side"] == side)[0]) for side in (-1, 1)}
DEMO_PATHS = {side: DEMOS["obs"][DEMOS["episode"] == e][:, :2] for side, e in FIRST.items()}
OBS0 = np.concatenate([START, GOAL])
REGRESSOR_PLAN = act_chunk_fn(*load_act(require("reach_chunk.pt"), "cpu")[:2], "cpu", sample_z=False)(OBS0)
REACH_FLOW, REACH_CONFIG, _ = load_generative(require("reach_flow.pt"))
NORMS = REACH_CONFIG["normalizers"]


def collides(plan, start=START):
    env = Reach2D()
    env.reset(start=start)
    return any(env.step(a)[3]["collided"] for a in plan)


def positions(plan):
    """Where a plan of velocities (16, 2), held 0.05 s each, takes the point from the start: (17, 2)."""
    return np.vstack([START, START + 0.05 * np.cumsum(plan, axis=0)])


assert collides(REGRESSOR_PLAN)                              # "that plan runs straight into the obstacle"
PLANS = {n: make_chunk_policy("flow", REACH_FLOW, NORMS, REACH_CONFIG, n, "cpu", seed=0)(np.repeat(OBS0[None], 200, 0))
         for n in (1, 10)}
HITS = {n: float(np.mean([collides(p) for p in plans])) for n, plans in PLANS.items()}
assert HITS[1] > 0.5 and HITS[10] <= 0.01                    # "with one step most plans hit; with ten, almost none"
_ends = np.array([positions(p)[-1, 0] for p in PLANS[10]])
_clear = np.array([not collides(p) for p in PLANS[10]])
HOOK_PLANS = [PLANS[10][i] for i in [*np.flatnonzero(_clear & (_ends < 0.45))[:3], *np.flatnonzero(_clear & (_ends > 0.55))[:3]]]
assert len(HOOK_PLANS) == 6                                  # "samples one": three sampled plans on each side
AVG_TAG_AT = (0.25, 0.20)               # task coordinates of the "between them" tag: inside the panel, left of the
#                                         stem's middle (plan points 4-6), above the start box and below the fork
assert positions(REGRESSOR_PLAN)[4:7, 0].max() < DEMO_PATHS[-1][:9, 0].min()   # there the regressor's plan is the
#                                         leftmost line: the tag, in the plan's colour, sits nearest to it
seed_everything(4)
_, DENOISE = flow_sample(REACH_FLOW, NORMS["obs"](np.repeat(OBS0[None], 16, 0)), (16, 32), 10, return_path=True)
DENOISE = np.clip(NORMS["act"].inverse(DENOISE.numpy().reshape(11, 16, 16, 2)), -1, 1)   # (Euler step, plan, 16, 2)
END_X = np.array([positions(p)[-1, 0] for p in DENOISE[-1]])
assert (END_X < 0.45).sum() >= 3 and (END_X > 0.55).sum() >= 3   # "on one side of the obstacle or the other"
assert not any(collides(p) for p in DENOISE[-1])
ROLLOUT = evaluate_reach(ChunkExecutor(make_chunk_policy("flow", REACH_FLOW, NORMS, REACH_CONFIG, 10, "cpu", seed=0),
                                       16, mode="receding", execute=8), 20, seed=12345)
assert ROLLOUT["success"] == 1.0 and min((ROLLOUT["sides"] == -1).sum(), (ROLLOUT["sides"] == 1).sum()) >= 3
#                                     "all twenty episodes reach the goal, some on the left, some on the right"

# ---- pick-and-place: the four policies' stored measurements
_, BC_NET, _, _, BC_M = load_bc(require("pick_bc_300.pt"), "cpu")
ACT_NET, _, ACT_CONFIG, ACT_M = load_act(require("pick_act.pt"), "cpu")
DIFF_NET, DIFF_CONFIG, DIFF_M = load_generative(require("pick_diffusion.pt"))
FLOW_NET, FLOW_CONFIG, FLOW_M = load_generative(require("pick_flow.pt"))
def params(net):
    """The network's parameter count, checked against the count its checkpoint stores."""
    n = sum(p.numel() for p in net.parameters())
    stored = {id(BC_NET): BC_M, id(ACT_NET): ACT_M, id(DIFF_NET): DIFF_M, id(FLOW_NET): FLOW_M}[id(net)]["n_parameters"]
    assert n == stored, (n, stored)
    return n



TABLE = [("cloning", BC_M["success"], BC_M["stalled"], DIFF_CONFIG["execute"], "—", params(BC_NET)),   # a call per action
         ("ACT", ACT_M["success"], ACT_M["stalled"], 1, f"{ACT_M['ms_per_chunk']:.0f} ms", params(ACT_NET)),
         ("diffusion", DIFF_M["success"], DIFF_M["stalled"], DIFF_CONFIG["sample_steps"],
          f"{DIFF_M['ms_per_chunk']:.0f} ms", params(DIFF_NET)),
         ("flow", FLOW_M["success"], FLOW_M["stalled"], FLOW_CONFIG["sample_steps"], f"{FLOW_M['ms_per_chunk']:.0f} ms",
          params(FLOW_NET))]
BC_SEEDS = load_checkpoint("pick_bc_curve.pt")["metrics"]["more_seeds_300"]   # cloning, 300 demonstrations
assert len(BC_SEEDS["seeds"]) == 8                                                  # "eight training seeds"
assert BC_SEEDS["success"][BC_SEEDS["seeds"].index(BC_M["seed"])] == BC_M["success"]   # the table's seed is one of them
assert [r[2] for r in TABLE[1:]] == [0, 0, 0]                                        # "no chunk policy stalls"
assert 0 < min(BC_SEEDS["stalled"]) and max(BC_SEEDS["stalled"]) <= 0.25   # "cloning does, on every one of eight
#                                                                             training seeds, in up to a quarter"
assert [round(100 * r[1]) for r in TABLE] == [77, 94, 97, 100]          # the four success counts, as spoken
assert DIFF_CONFIG["sample_steps"] == 100 and FLOW_CONFIG["sample_steps"] == 10 and DIFF_CONFIG["execute"] == 8
assert 55 < DIFF_M["ms_per_chunk"] < 65 and DIFF_M["ms_per_chunk"] > 10 * FLOW_M["ms_per_chunk"]   # "about sixty; many times faster"
assert 11 < params(FLOW_NET) / params(BC_NET) < 14                     # "twelve times larger"
assert min(DIFF_M["action_change"], FLOW_M["action_change"]) > 3 * BC_M["action_change"]   # "jerkier"


# ------------------------------------------------------------------------------------------------- drawing helpers
RC, RS = np.array([-3.0, -0.2, 0]), 1.05            # the ring panel: its centre on screen and its scale
DRAW_R = 3.0                                          # noise farther than this from the centre is drawn at this radius


def cloud(points, centre=RC, scale=RS, color=LEARN_C, radius=0.045, opacity=0.9):
    """Points of the plane as dots at `centre` + `scale` * (x, y); the rare far noise is pulled in to DRAW_R."""
    points = np.asarray(points, dtype=float)
    norm = np.maximum(np.linalg.norm(points, axis=1, keepdims=True), 1e-9)
    points = points * np.minimum(1.0, DRAW_R / norm)
    return VGroup(*[Dot(centre + scale * np.array([x, y, 0.0]), radius=radius, color=color, fill_opacity=opacity)
                    for x, y in points])


def task_panel(centre, size):
    """The reaching task (the unit square, the disc, the start box and the goal), and a function to the screen."""
    def at(p):
        return centre + size * np.array([p[0] - 0.5, p[1] - 0.5, 0.0])

    frame = Square(side_length=size, color=FAINT, stroke_width=2).move_to(centre)
    disc = Circle(radius=size * OBSTACLE[2], color=MUTED, stroke_width=2).set_fill(FAINT, 0.6).move_to(at(OBSTACLE[:2]))
    start = Square(side_length=size * 0.06, color=MUTED, stroke_width=2).move_to(at(START))
    goal = Circle(radius=size * 0.04, color=MUTED, stroke_width=2).move_to(at(GOAL))
    g = VGroup(frame, disc, start, goal)
    g.at = at
    return g


def polyline(points, at, color, width=3, opacity=1.0):
    line = VMobject(stroke_color=color, stroke_width=width, stroke_opacity=opacity)
    line.set_points_as_corners([at(p) for p in points])
    return line


def cue(scene, tr, phrase, lead=0.0):
    """Wait until about when `phrase` starts in the line being spoken (estimated by its share of the spoken text's
    characters, as Part 17 does), less `lead` seconds; at once if that moment has passed."""
    text = tr.data["input_text"]
    assert phrase in text, phrase
    gap = tr.duration * text.index(phrase) / len(text) - lead - (tr.duration - tr.get_remaining_duration())
    if gap > 1 / 30:
        scene.wait(gap)


class Part18(R101Scene):
    def construct(self):
        title_card(self, 18)
        self.hook()
        self.ring()
        self.training()
        self.jumps()
        self.flow_lines()
        self.steps_chart()
        self.policy()
        self.table()
        end_act(self)
        with self.say("Regression returns a single answer, between the right ones. A diffusion or flow policy turns "
                      "noise into one whole plan, step by step, so it can give either answer, but never one in "
                      "between.") as tr:
            takeaway(self, "Do not predict the plan. Sample it from noise.", keep=[self.header],
                     hold=max(2.0, tr.duration - 1.2))
        with self.say("In the loop, a generative chunk policy fills plan and control, with the PD loop still "
                      "underneath, and it is still handed the simulator's state. The next part adds a camera, and a "
                      "flow policy that learns to see and to read."):
            loop_outro(self, 18)

    # ------------------------------------------------------------------------------------------------- hook
    def hook(self):
        panel = task_panel(np.array([-3.2, -0.35, 0]), 5.6)
        at = panel.at
        demos = VGroup(*[polyline(DEMO_PATHS[s], at, REF_C, 4) for s in (-1, 1)])
        tags = VGroup(label("left", size=28).next_to(at(DEMO_PATHS[-1][24]), LEFT, buff=0.45),
                      label("right", size=28).next_to(at(DEMO_PATHS[1][24]), RIGHT, buff=0.45))
        mean = polyline(positions(REGRESSOR_PLAN), at, LEARN_C, 6)
        hit = positions(REGRESSOR_PLAN)[-1]
        cross = VGroup(Line(UL, DR), Line(UR, DL)).set_stroke(EMPH, 6).scale(0.18).move_to(at(hit))
        avg_tag = label("between them", size=28, color=LEARN_C).move_to(at(AVG_TAG_AT))   # inside the panel
        sampled = VGroup(*[polyline(positions(p), at, LEARN_C, 3, 0.85) for p in HOOK_PLANS])
        question = VGroup(T("Either plan,", size=40, color=LIT_C), T("never one in between?", size=40, color=LIT_C))
        question.arrange(DOWN, buff=0.25).move_to([3.4, 0.6, 0])
        with self.say("Here is the fork from the last part. Demonstrations pass the obstacle on the left or on the "
                      "right.") as tr:
            self.play(FadeIn(panel), run_time=1.0)
            self.play(Create(demos[0]), FadeIn(tags[0]), run_time=1.5)
            self.play(Create(demos[1]), FadeIn(tags[1]), run_time=max(1.0, tr.get_remaining_duration()))
        with self.say("A network trained by regression predicts a single plan between the two, and that plan runs "
                      "straight into the obstacle.") as tr:
            self.play(Create(mean), run_time=2.0)
            self.play(FadeIn(avg_tag), GrowFromCenter(cross), run_time=max(1.0, tr.get_remaining_duration()))
        with self.say("How can a network give us either plan, but never one in between?") as tr:
            self.play(Write(question), run_time=max(1.5, tr.get_remaining_duration()))
        answer = T("sample a plan from noise", size=32, color=LEARN_C).next_to(question, DOWN, buff=0.6)
        act_note = label("Part 17: a latent variable picks the side", size=26, color=INK).next_to(answer, DOWN, buff=0.9)
        assert act_note.get_right()[0] <= 6.6 and act_note.get_left()[0] > panel.get_right()[0] + 0.3   # safe area
        with self.say("In the last part, ACT answered with a latent variable that picks the side.") as tr:
            self.play(FadeIn(act_note), run_time=1.0)
            pick = max(0.8, (tr.get_remaining_duration() - 0.1) / 2)   # the latent picks one side, then the other
            self.play(Indicate(demos[0], color=EMPH, scale_factor=1.0), Indicate(tags[0], color=EMPH), run_time=pick)
            self.play(Indicate(demos[1], color=EMPH, scale_factor=1.0), Indicate(tags[1], color=EMPH), run_time=pick)
        with self.say("This part gives the other answer: a network that does not predict a plan, but samples "
                      "one.") as tr:
            self.play(FadeIn(answer, shift=0.2 * UP), FadeOut(mean), FadeOut(avg_tag), FadeOut(cross), run_time=1.2)
            self.play(LaggedStart(*[Create(p) for p in sampled], lag_ratio=0.3),
                      run_time=max(1.5, tr.get_remaining_duration()))
        self.wait(0.5)
        end_act(self)

    # ------------------------------------------------------------------------------------------------- act 1
    def ring(self):
        c, s = RC, RS
        data = cloud(RING[:500], c, s, color=REF_C, radius=0.025, opacity=0.6)
        title = T("eight right answers", size=36).move_to([3.2, 2.4, 0])
        particles = cloud(WALK[0], c, s)
        step = VGroup(T("step", size=32, color=MUTED), Integer(100, font_size=48)).arrange(RIGHT, buff=0.3)
        step.move_to([3.2, 0.9, 0])
        noise_tag = label("noise", size=28, color=LEARN_C).move_to([3.2, -0.4, 0])
        with self.say("Take a simpler picture, with eight right answers: a ring of eight clumps of data.") as tr:
            self.play(FadeIn(data), FadeIn(title), run_time=max(1.0, tr.get_remaining_duration()))
        with self.say("Start from random noise, and take a hundred small denoising steps. Each particle lands in "
                      "one of the clumps, and every clump gets its share.") as tr:
            self.play(FadeIn(particles), FadeIn(step), FadeIn(noise_tag), run_time=1.0)
            self.add(step)

            def frame(alpha):
                k = int(round(alpha * 100))
                return cloud(WALK[k], c, s)

            moving = VGroup(particles, step[1])
            self.play(UpdateFromAlphaFunc(moving, lambda m, a: (m[0].become(frame(a)),
                                                                 m[1].set_value(100 - int(round(a * 100))))),
                      run_time=max(3.0, tr.get_remaining_duration() - 0.5), rate_func=linear)
        self.wait(0.5)
        end_act(self)

    def training(self):
        c, s = RC, RS
        data = cloud(RING[:500], c, s, color=REF_C, radius=0.025, opacity=0.6)
        x0 = MODES[1] + np.array([0.05, -0.04])
        eps = np.array([-0.9, -1.3])
        a = float(SCHEDULE["alpha_bar"][45])
        xt = a ** 0.5 * x0 + (1 - a) ** 0.5 * eps
        p0, pt = c + s * np.append(x0, 0), c + s * np.append(xt, 0)
        clean = Dot(p0, radius=0.09, color=INK)
        noisy = Dot(pt, radius=0.09, color=LEARN_C)
        jump = Arrow(p0, pt, buff=0.12, color=MUTED, stroke_width=4, tip_length=0.2)
        clean_tag = label("a data point", size=28, color=INK).next_to(clean, UP, buff=0.45).shift(0.35 * RIGHT)
        #                                         above the clump's highest dot (0.46 over the point), clear of the top clump
        noisy_tag = label("noised", size=28, color=LEARN_C).next_to(noisy, LEFT, buff=0.25)
        box = RoundedRectangle(corner_radius=0.15, width=4.6, height=1.0, color=LEARN_C).move_to([3.3, 1.2, 0])
        box_text = T("network", size=34, color=INK).move_to(box)
        q = T("which noise was added?", size=32).next_to(box, UP, buff=0.3)
        answer = T("the average of the noises", size=32, color=EMPH).next_to(box, DOWN, buff=0.45)
        answer2 = T("that could have made this point", size=32, color=EMPH).next_to(answer, DOWN, buff=0.15)
        into = Arrow(noisy.get_right() + 0.1 * RIGHT, box.get_left(), buff=0.15, color=MUTED, stroke_width=3,
                     tip_length=0.2)
        with self.say("To train the network, take a data point, add a random amount of noise, and ask the network "
                      "which noise was added.") as tr:
            self.play(FadeIn(data), FadeIn(clean), FadeIn(clean_tag), run_time=1.0)
            self.play(GrowArrow(jump), FadeIn(noisy), FadeIn(noisy_tag), run_time=1.5)
            self.wait(max(0.1, tr.get_remaining_duration() - 2.0))
            self.play(GrowArrow(into), FadeIn(box), FadeIn(box_text), FadeIn(q), run_time=2.0)
        with self.say("That is plain regression, so its answer is an average, over the clean points that could have "
                      "produced this noisy one.") as tr:
            self.play(Indicate(box, color=LEARN_C), run_time=1.2)
            self.play(FadeIn(answer, shift=0.2 * UP), run_time=1.0)
            cue(self, tr, "over the clean points", lead=0.2)
            self.play(FadeIn(answer2, shift=0.2 * UP), run_time=1.0)
            cue(self, tr, "this noisy one", lead=0.4)
            self.play(Indicate(noisy, color=EMPH, scale_factor=1.6), run_time=max(0.8, tr.get_remaining_duration()))
        # the trained network's own guess at this point: the clean point its predicted noise implies; the arrow
        # shows only its direction (a fixed short length on screen), the way a small step would go
        with torch.no_grad():
            eps_hat = DDPM(torch.tensor(xt[None], dtype=torch.float32), 45 / 100)[0].numpy()
        x0_hat = (xt - (1 - a) ** 0.5 * eps_hat) / a ** 0.5
        heading = (x0_hat - xt) / np.linalg.norm(x0_hat - xt)
        assert heading @ (MODES[np.argsort(-np.exp(-np.sum((xt - a ** 0.5 * MODES) ** 2, axis=1)))[:2]].mean(0) - xt) > 0
        #                                                  "the right direction": towards the two likeliest clumps
        small = Arrow(pt, pt + 0.9 * np.append(heading, 0), buff=0.0, color=EMPH, stroke_width=6, tip_length=0.22,
                      max_tip_length_to_length_ratio=0.35)
        small_tag = label("a small step", size=28, color=EMPH).next_to(small.get_end(), UR, buff=0.08)   # at its tip,
        #                                       where the arrow into the network was: that arrow goes before this one comes
        # which clumps could have produced the noisy point: p(clump | x_t) for x_t = sqrt(a) clump + sqrt(1 - a) noise
        weight = np.exp(-np.sum((xt - a ** 0.5 * MODES) ** 2, axis=1) / (2 * (1 - a)))
        weight /= weight.sum()
        could = VGroup(*[DashedLine(pt, c + s * np.append(m, 0), color=MUTED, stroke_width=2,
                                    stroke_opacity=min(1.0, 0.3 + 2 * w))
                         for m, w in zip(MODES, weight) if w > 0.03])
        assert len(could) >= 3                                   # "far from the data, many could have"
        with self.say("Near the data, those are few, and their average is a good answer.") as tr:
            self.play(Indicate(clean, color=EMPH, scale_factor=1.6), run_time=max(1.5, tr.get_remaining_duration()))
        with self.say("Far from the data, as here, many could have, and the average is vague. But a small step only "
                      "needs the right direction.") as tr:
            self.play(FadeOut(into), LaggedStart(*[Create(l) for l in could], lag_ratio=0.3), run_time=3.0)
            cue(self, tr, "the average is vague", lead=0.1)
            # "the average" alone: the second line already reaches x = 6.40, and lit with it would pass 6.6
            self.play(Indicate(answer, color=EMPH, scale_factor=1.08), run_time=1.2)
            cue(self, tr, "But a small step", lead=0.2)
            self.play(GrowArrow(small), FadeIn(small_tag), run_time=1.5)
            self.wait(max(0.1, tr.get_remaining_duration()))
        self.wait(0.5)
        end_act(self)

    def jumps(self):
        s = 0.8                                  # the starting noise (drawn out to radius 3) stays clear of the words
        centres = [np.array([-3.3, -0.5, 0]), np.array([3.0, -0.5, 0])]
        panels = []
        for c, path, words in zip(centres, [ONE_PATH, TWENTY_PATH], ["DDIM, one jump", "DDIM, twenty jumps"]):
            ring = Circle(radius=2 * s, color=FAINT, stroke_width=2).move_to(c)
            dots = cloud(path[0], c, s, radius=0.03)                  # the starting noise, the same in both
            head = T(words, size=36).move_to(c + 2.75 * UP)
            share = label(f"{100 * near_share(path[-1]):.0f}% near a clump", size=28, color=INK).move_to(c + 2.75 * DOWN)
            panels.append(VGroup(ring, dots, head, share))

        def between(path, c, u):
            """The particles a fraction u of the way through the jumps of `path`, each jump a straight move."""
            k = min(int(u * (len(path) - 1)), len(path) - 2)
            f = u * (len(path) - 1) - k
            return cloud((1 - f) * path[k] + f * path[k + 1], c, s, radius=0.03)

        counter = VGroup(T("jump", size=30, color=MUTED), Integer(0, font_size=40)).arrange(RIGHT, buff=0.25)
        counter.move_to(centres[1] + 2.75 * DOWN)
        # the two samplers' clocks: DDPM's hundred small noisy steps, DDIM's twenty larger deterministic jumps
        x_of = lambda step: 5.2 - 10.4 * step / 100                      # step 100 on the left, step 0 on the right
        ddpm_y, ddim_y = 1.0, -1.4
        axes = VGroup(*[Line([x_of(100), y, 0], [x_of(0), y, 0], color=FAINT, stroke_width=2) for y in (ddpm_y, ddim_y)])
        ends = VGroup(label("step 100: noise", size=26).next_to([x_of(100), ddim_y, 0], DOWN, buff=0.3),
                      label("step 0: data", size=26).next_to([x_of(0), ddim_y, 0], DOWN, buff=0.3))
        # a picture of the two clocks, not data: DDPM's hundred steps each jostled by fresh noise, DDIM's twenty arcs
        jostle = np.r_[0.0, 0.16 * np.random.default_rng(3).standard_normal(99), 0.0]
        hops = VMobject(stroke_color=MUTED, stroke_width=2.5)
        hops.set_points_as_corners([[x_of(t), ddpm_y + jostle[100 - t], 0] for t in range(100, -1, -1)])
        times = np.linspace(100, 0, 21).round().astype(int)
        leaps = VGroup(*[ArcBetweenPoints([x_of(t), ddim_y, 0], [x_of(u), ddim_y, 0], angle=-2 * PI / 3,
                                          color=LEARN_C, stroke_width=3) for t, u in zip(times[:-1], times[1:])])
        ddpm_words = label("DDPM: 100 small steps, fresh noise at each", size=30, color=INK).move_to([0, ddpm_y + 1.0, 0])
        ddim_words = label("DDIM: 20 larger jumps, no fresh noise", size=30, color=LEARN_C).move_to([0, ddim_y + 1.0, 0])
        with self.say("DDIM samples the same network in a few large jumps, with no fresh noise on the way.") as tr:
            self.play(Create(axes), FadeIn(ends), FadeIn(ddpm_words), run_time=0.8)
            self.play(Create(hops), run_time=2.0, rate_func=linear)
            self.play(FadeIn(ddim_words), Create(leaps, lag_ratio=1.0),
                      run_time=max(2.0, tr.get_remaining_duration()), rate_func=linear)
        self.play(FadeOut(VGroup(axes, ends, hops, leaps, ddpm_words, ddim_words)), run_time=0.6)
        with self.say("Ask it for the whole journey in a single jump, and you get the average again: the samples "
                      "pile up in the middle, far from every clump.") as tr:
            self.play(FadeIn(panels[0][0]), FadeIn(panels[0][2]), FadeIn(panels[0][1]), run_time=1.2)
            self.wait(max(0.1, min(1.0, tr.get_remaining_duration() - 4.6)))
            self.play(UpdateFromAlphaFunc(panels[0][1], lambda m, u: m.become(between(ONE_PATH, centres[0], u))),
                      run_time=1.8, rate_func=smooth)
            self.play(FadeIn(panels[0][3]), run_time=0.8)
            self.play(Indicate(panels[0][3], color=EMPH, scale_factor=1.1), run_time=max(0.8, tr.get_remaining_duration()))
        with self.say("With twenty jumps of the same network, each one a little closer to the data, the samples reach "
                      "the ring.") as tr:
            self.play(FadeIn(panels[1][0]), FadeIn(panels[1][2]), FadeIn(panels[1][1]), FadeIn(counter), run_time=1.0)
            moving = VGroup(panels[1][1], counter[1])
            self.play(UpdateFromAlphaFunc(moving, lambda m, u: (m[0].become(between(TWENTY_PATH, centres[1], u)),
                                                                 m[1].set_value(min(20, int(u * 20) + (u > 0))))),
                      run_time=max(3.0, tr.get_remaining_duration() - 1.0), rate_func=linear)
            self.play(FadeOut(counter), FadeIn(panels[1][3]), run_time=0.8)
        self.wait(0.8)
        end_act(self)

    # ------------------------------------------------------------------------------------------------- act 2
    def flow_lines(self):
        c, s = RC, RS
        data = cloud(RING[:500], c, s, color=REF_C, radius=0.025, opacity=0.6)
        title = T("flow matching", size=40).move_to([3.3, 2.4, 0])
        rng = np.random.default_rng(5)
        pairs = [(np.clip(rng.standard_normal(2), -2.0, 2.0), MODES[k] + 0.1 * rng.standard_normal(2))
                 for k in rng.integers(0, 8, 14)]
        lines = VGroup(*[Line(c + s * np.append(a, 0), c + s * np.append(b, 0), color=EMPH, stroke_width=2.5)
                         for a, b in pairs])
        ends = VGroup(*[Dot(c + s * np.append(a, 0), radius=0.05, color=INK) for a, _ in pairs])
        rule1 = T("train on straight lines", size=32, color=EMPH).move_to([3.3, 1.2, 0])
        rule2 = T("follow the averaged field", size=32, color=LEARN_C).move_to([3.3, 0.3, 0])
        rule3 = T("first in, then out", size=32, color=INK).move_to([3.3, -0.6, 0])
        rule4 = T("the bend is the choice", size=32, color=INK).move_to([3.3, -1.5, 0])
        to_screen = lambda p: c + s * np.array([*p, 0.0])
        drawn = FLOW_PATHS[:, IN_VIEW]                       # (51, paths, 2): every drawn path lies inside the view

        def riders(path_points, u):
            """Particles a fraction u of the way along their paths (straight segments between recorded steps)."""
            k = min(int(u * (len(path_points) - 1)), len(path_points) - 2)
            f = u * (len(path_points) - 1) - k
            return cloud((1 - f) * path_points[k] + f * path_points[k + 1], c, s, radius=0.05)

        line_points = np.array([[a for a, _ in pairs], [b for _, b in pairs]])        # (2, lines, 2)
        sliders = riders(line_points, 0.0)
        movers = riders(drawn, 0.0)
        with self.say("Flow matching makes the training paths as simple as they can be. Join each noise sample to a "
                      "data sample by a straight line, and teach the network the velocity along it, which is the "
                      "same at every point of the line.") as tr:
            self.play(FadeIn(data), FadeIn(title), run_time=1.0)
            self.play(FadeIn(ends), run_time=0.8)
            self.play(LaggedStart(*[Create(l) for l in lines], lag_ratio=0.15), FadeIn(rule1), run_time=3.0)
            # each point slides along its line at constant speed: the velocity the network is taught
            self.add(sliders)
            slide = max(1.5, (tr.get_remaining_duration() - 0.1) / 2)
            for _ in range(2):
                self.play(UpdateFromAlphaFunc(sliders, lambda m, u: m.become(riders(line_points, u))),
                          run_time=slide, rate_func=linear)
        with self.say("But where many lines cross, the network learns their average velocity. So the paths it really "
                      "follows bend: first towards the middle, then out to a clump. The bend is where each sample "
                      "chooses its answer.") as tr:
            self.play(FadeOut(lines), FadeOut(ends), FadeOut(sliders), FadeIn(rule2), FadeIn(movers), run_time=1.0)
            # the particles ride the learned field, leaving their paths behind them; one VGroup holds all that moves
            def trails(u):
                k = max(1, int(round(u * (drawn.shape[0] - 1))))
                return VGroup(*[polyline(drawn[:k + 1, i], to_screen, LEARN_C, 2, 0.6) for i in range(drawn.shape[1])])

            riding = VGroup(trails(0.0), movers)
            self.add(riding)
            ride = max(4.0, tr.get_remaining_duration() - 1.8) / 2
            for lo, extra in ((0.0, []), (0.5, [FadeIn(rule3)])):     # "first in, then out" while they move out
                self.play(UpdateFromAlphaFunc(riding, lambda m, u, lo=lo: (m[0].become(trails(lo + u / 2)),
                                                                           m[1].become(riders(drawn, lo + u / 2)))),
                          *extra, run_time=ride, rate_func=linear)
            self.play(FadeIn(rule4), run_time=max(0.8, tr.get_remaining_duration()))
        self.wait(0.5)
        end_act(self)

    def steps_chart(self):
        x0, y0, w, h = -5.2, -2.6, 9.6, 4.4                    # the chart's lower-left corner, width and height
        title = T("samples near a clump", size=34).move_to([0, 2.6, 0])
        axis = VGroup(Line([x0, y0, 0], [x0 + w, y0, 0]), Line([x0, y0, 0], [x0, y0 + h, 0])).set_stroke(MUTED, 2)
        bars, ticks = VGroup(), VGroup()
        slot = w / len(STEPS)
        for i, n in enumerate(STEPS):
            for j, (name, colour) in enumerate([("DDIM", MUTED), ("flow", LEARN_C)]):
                v = QUALITY[name][i]
                bar = Rectangle(width=0.55, height=max(0.02, h * v), stroke_width=0).set_fill(colour, 0.9)
                bar.move_to([x0 + slot * (i + 0.5) + (j - 0.5) * 0.62, y0 + h * v / 2, 0])
                bars.add(bar)
            ticks.add(label(f"{n} step{'s' if n > 1 else ''}", size=28, color=INK).move_to([x0 + slot * (i + 0.5), y0 - 0.4, 0]))
        top = label("100%", size=26).next_to([x0, y0 + h, 0], LEFT, buff=0.15)
        key = VGroup(Square(0.3, stroke_width=0).set_fill(MUTED, 0.9), label("DDIM", size=28, color=INK),
                     Square(0.3, stroke_width=0).set_fill(LEARN_C, 0.9), label("flow", size=28, color=INK))
        key.arrange(RIGHT, buff=0.2).move_to([x0 + 1.6, y0 + h - 0.2, 0])
        with self.say("Does flow need fewer steps? On this toy, with the same number of steps, flow and DDIM are "
                      "about equally good. One step gives the average; five or ten steps give real samples.") as tr:
            self.play(FadeIn(title), Create(axis), FadeIn(ticks), FadeIn(top), FadeIn(key), run_time=1.2)
            self.play(LaggedStart(*[GrowFromEdge(b, DOWN) for b in bars], lag_ratio=0.12), run_time=3.5)
            self.wait(max(0.1, tr.get_remaining_duration() - 2.5))
            self.play(Indicate(VGroup(*bars[:2]), color=EMPH), run_time=1.2)
            self.play(Indicate(VGroup(*bars[4:8]), color=EMPH, scale_factor=1.05), run_time=1.3)
        self.wait(0.8)
        end_act(self)

    # ------------------------------------------------------------------------------------------------- act 3
    def policy(self):
        panel = task_panel(np.array([-3.2, -0.35, 0]), 5.6)
        at = panel.at
        cond = VGroup(T("condition:", size=30, color=MUTED), T("the state", size=30))
        cond.arrange(RIGHT, buff=0.2).move_to([3.3, 1.6, 0])
        sample = VGroup(T("sample:", size=30, color=MUTED), T("sixteen actions", size=30))
        sample.arrange(RIGHT, buff=0.2).move_to([3.3, 2.4, 0])
        counter = VGroup(T("Euler step", size=32, color=MUTED), Integer(0, font_size=48)).arrange(RIGHT, buff=0.3)
        counter.move_to([3.3, 0.2, 0])

        def plans(k):
            return VGroup(*[polyline(positions(p), at, LEARN_C, 3, 0.85) for p in DENOISE[k]])

        drawn = plans(0)
        state = VGroup(Dot(at(START), radius=0.08, color=X_C), Dot(at(GOAL), radius=0.08, color=X_C))
        state_tag = label("position and goal", size=28, color=X_C).next_to(cond, DOWN, buff=0.2).align_to(cond[1], LEFT)
        with self.say("A policy uses the same machinery. The sample is a chunk of sixteen actions, and the network "
                      "also reads the state the simulator hands it: where the point is, and the goal.") as tr:
            self.play(FadeIn(panel), run_time=0.8)
            self.play(FadeIn(sample), FadeIn(counter), LaggedStart(*[Create(p) for p in drawn], lag_ratio=0.15),
                      run_time=max(2.0, tr.get_remaining_duration() - 4.6))    # "a chunk of sixteen actions"
            self.play(FadeIn(cond), run_time=1.0)
            self.play(*[FadeIn(dot, scale=0.5) for dot in state], FadeIn(state_tag),   # each dot grows where it is
                      run_time=max(1.2, tr.get_remaining_duration()))
        with self.say("Start from noise, follow the field, and each chunk becomes a whole plan, on one side of the "
                      "obstacle or the other.") as tr:
            moving = VGroup(drawn, counter[1])
            self.play(UpdateFromAlphaFunc(moving, lambda m, a: (m[0].become(plans(int(round(a * 10)))),
                                                                 m[1].set_value(int(round(a * 10))))),
                      run_time=max(3.0, tr.get_remaining_duration() - 0.3), rate_func=linear)
        one = VGroup(*[polyline(positions(p), at, EMPH if collides(p) else LEARN_C, 2, 0.6) for p in PLANS[1][:40]])
        hit1 = label(f"1 step: {100 * HITS[1]:.0f}% of plans collide", size=30, color=EMPH).move_to([3.3, -1.0, 0])
        hit10 = label(f"10 steps: {100 * HITS[10]:.0f}% collide", size=30, color=LEARN_C).move_to([3.3, -1.7, 0])
        with self.say("With a single step, the policy returns the average plan, and most of its plans hit the "
                      "obstacle. With ten steps, almost none do.") as tr:
            self.play(FadeOut(drawn), FadeOut(counter), run_time=0.6)
            self.play(FadeIn(one), FadeIn(hit1), run_time=1.5)
            self.wait(max(0.1, tr.get_remaining_duration() - 2.0))
            self.play(FadeOut(one), FadeIn(plans(10)), FadeIn(hit10), run_time=1.5)
        self.wait(0.8)
        end_act(self)
        panel = task_panel(np.array([-3.2, -0.35, 0]), 5.6)
        runs = VGroup(*[polyline(path, panel.at, LEARN_C, 3, 0.8) for path in ROLLOUT["paths"]])
        loop = VGroup(T("execute 8 of the 16 actions,", size=32), T("then sample a fresh plan", size=32))
        loop.arrange(DOWN, buff=0.2).move_to([3.3, 1.6, 0])
        score = label(f"{100 * ROLLOUT['success']:.0f}% of {len(ROLLOUT['paths'])} episodes reach the goal",
                      size=30, color=INK).move_to([3.3, -0.3, 0])
        with self.say("In closed loop, the policy executes eight of the sixteen actions, then samples a fresh plan from "
                      "where it is. All twenty episodes here reach the goal, some on the left, some on the "
                      "right.") as tr:
            self.play(FadeIn(panel), FadeIn(loop), run_time=1.0)
            self.play(LaggedStart(*[Create(r) for r in runs], lag_ratio=0.1),
                      run_time=max(2.0, tr.get_remaining_duration() - 1.5))
            self.play(FadeIn(score), run_time=1.0)
        self.wait(0.8)
        end_act(self)

    # ------------------------------------------------------------------------------------------------- act 4
    def table(self):
        heads = ["policy", "success", "stalled", "network calls per 8 actions", "time per plan", "parameters"]
        xs = [-5.3, -3.2, -1.4, 0.7, 3.1, 5.3]
        head = VGroup(*[label(h, size=26, color=MUTED).move_to([x, 1.6, 0]) for h, x in zip(heads, xs)])
        head[3].become(VGroup(label("network calls", size=26), label("per 8 actions", size=26))
                       .arrange(DOWN, buff=0.08).move_to([xs[3], 1.6, 0]))
        rows = VGroup()
        for i, (name, success, stalled, calls, ms, n) in enumerate(TABLE):
            y = 0.7 - 0.85 * i
            colour = LEARN_C if name in ("diffusion", "flow") else INK
            cells = [T(name, size=34, color=colour), T(f"{100 * success:.0f}%", size=34),
                     T(f"{100 * stalled:.0f}%", size=34), T(f"{calls}", size=34), T(ms, size=34), T(f"{n / 1000:,.0f} k", size=34)]
            rows.add(VGroup(*[m.move_to([x, y, 0]) for m, x in zip(cells, xs)]))
        title = T("pick and place: 300 demonstrations, 100 new layouts", size=32).move_to([0, 2.7, 0])
        rule = Line([-6.2, 1.15, 0], [6.4, 1.15, 0], color=FAINT, stroke_width=2)
        box = SurroundingRectangle(rows[3], color=EMPH, buff=0.15, stroke_width=3)
        price = T("the price: networks twelve times larger, and jerkier motion", size=30, color=INK).move_to([0, -2.6, 0])
        # the stored action change of each policy (the mean change of the commanded hand motion from step to step)
        jerk = VGroup(label("action change per step:", size=28, color=MUTED),
                      *[label(f"{name} {m['action_change']:.2f}", size=28,
                              color=LEARN_C if name in ("diffusion", "flow") else INK)
                        for name, m in [("cloning", BC_M), ("ACT", ACT_M), ("diffusion", DIFF_M), ("flow", FLOW_M)]])
        jerk.arrange(RIGHT, buff=0.35).move_to([0, -3.2, 0])         # 12.6 wide, bottom at -3.38: inside the safe area
        with self.say("Back to the arm, with the same three hundred demonstrations. Cloning succeeds in seventy seven "
                      "episodes of a hundred, ACT in ninety four, diffusion in ninety seven, and flow in all of "
                      "them.") as tr:
            self.play(FadeIn(title), FadeIn(head), Create(rule), run_time=1.2)
            for r in rows:
                self.play(FadeIn(r, shift=0.15 * UP), run_time=max(0.6, (tr.get_remaining_duration() - 0.2) / 4))
        pct = lambda v: f"{100 * v:.0f}%"
        seeds = label(f"cloning over {len(BC_SEEDS['seeds'])} training seeds: success "
                      f"{pct(min(BC_SEEDS['success']))} to {pct(max(BC_SEEDS['success']))}, stalled "
                      f"{pct(min(BC_SEEDS['stalled']))} to {pct(max(BC_SEEDS['stalled']))}", size=28, color=INK)
        seeds.move_to([0, -2.75, 0])
        # the network calls of one plan, each a segment, the bar as long as the plan's stored time
        unit = 7.0 / DIFF_M["ms_per_chunk"]

        def calls_bar(name, calls, ms, y):
            width = unit * ms
            segs = VGroup(*[Rectangle(width=0.8 * width / calls, height=0.32, stroke_width=0)
                            .set_fill(LEARN_C, 0.9).move_to([-2.8 + width * (k + 0.5) / calls, y, 0])
                            for k in range(calls)])
            words = label(f"{name}: {calls} calls", size=28, color=INK)
            words.move_to([-3.1, y, 0], aligned_edge=RIGHT)
            time = label(f"{ms:.0f} ms", size=28, color=INK).next_to(segs, RIGHT, buff=0.25)
            return segs, words, time

        diff_bar = calls_bar("diffusion", DIFF_CONFIG["sample_steps"], DIFF_M["ms_per_chunk"], -2.55)
        flow_bar = calls_bar("flow", FLOW_CONFIG["sample_steps"], FLOW_M["ms_per_chunk"], -3.1)
        with self.say("No chunk policy stalls over the cube. Cloning does, on every one of eight training seeds, "
                      "in up to a quarter of its episodes.") as tr:
            self.play(Indicate(VGroup(*[r[2] for r in rows[1:]]), color=EMPH, scale_factor=1.1), run_time=1.5)
            self.play(Indicate(rows[0][2], color=EMPH, scale_factor=1.3), run_time=1.2)
            self.play(FadeIn(seeds, shift=0.15 * UP), run_time=1.0)
            self.play(Indicate(seeds, color=EMPH, scale_factor=1.0), run_time=max(1.0, tr.get_remaining_duration()))
        with self.say("Diffusion calls its network a hundred times for every plan it samples, which takes about sixty "
                      "milliseconds here. Flow calls it only ten times, and is many times faster.") as tr:
            self.play(FadeOut(seeds), run_time=0.4)
            self.play(Indicate(VGroup(rows[2][3], rows[2][4]), color=EMPH), FadeIn(diff_bar[1]), run_time=1.0)
            self.play(LaggedStart(*[FadeIn(seg) for seg in diff_bar[0]], lag_ratio=1.0), run_time=3.0,
                      rate_func=linear)
            self.play(FadeIn(diff_bar[2]), run_time=0.8)
            self.wait(max(0.1, tr.get_remaining_duration() - 3.0))
            self.play(Indicate(VGroup(rows[3][3], rows[3][4]), color=EMPH), FadeIn(flow_bar[1]),
                      LaggedStart(*[FadeIn(seg) for seg in flow_bar[0]], lag_ratio=1.0), run_time=1.5)
            self.play(FadeIn(flow_bar[2]), run_time=0.6)
            self.play(Create(box), run_time=max(1.0, tr.get_remaining_duration()))
        with self.say("The price is a network twelve times larger than cloning's, and a jerkier motion.") as tr:
            self.play(FadeOut(VGroup(*diff_bar, *flow_bar)), run_time=0.6)
            self.play(FadeIn(price), Indicate(VGroup(rows[0][5], rows[3][5]), color=EMPH, scale_factor=1.0),
                      run_time=max(1.5, tr.get_remaining_duration() - 2.2))
            self.play(FadeIn(jerk, shift=0.15 * UP), run_time=0.8)                       # "and a jerkier motion"
            self.play(Indicate(VGroup(jerk[3], jerk[4]), color=EMPH, scale_factor=1.1),
                      run_time=max(1.2, tr.get_remaining_duration()))
        self.wait(1.5)
