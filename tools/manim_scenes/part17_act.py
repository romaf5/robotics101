"""Part 17 - action chunking and ACT.

Hook: one step at a time, or sixteen?  Act 1: two ways round a disc; single-step cloning gets through by feedback, a
chunk predicted by regression plans between the two ways and collides, more often the longer the chunk.  Act 2:
ACT's latent: the encoder and decoder, the posterior codes of left and right demonstrations on either side of zero,
and a sweep of z that swings the decoded plan from left to right through a collision at zero; sampled z against
z = 0, and the collapsed latent.  Act 3: executing chunks: overlapping plans and ensembling weights, and why
ensembling plans with sampled z brings the average back.  Act 4: pick-and-place: the stall that executing a plan
cures, and the controls that say the latent is not what helps there.

Everything on screen is computed by r101 from the shipped checkpoints when the scene renders: the demonstrations,
the policies' plans and rollouts, ACT's posterior and decoder, the stored evaluations.  The facts the narration
states in words are asserted below.  torch is imported only to hand ACT's encoder and decoder their tensors.
"""
from style import *
import torch

from r101.envs.reach2d import GOAL, GOAL_TOL, OBSTACLE, START, Reach2D, rollout
from r101.envs.tabletop import TASKS, PickPlace
from r101.learn import hub
from r101.learn.act import ChunkExecutor, act_chunk_fn, load_act, make_chunks
from r101.learn.bc import eval_seeds, load_bc, pick_features

torch.set_num_threads(2)
H = 16

# ---- the demonstrations: 200 episodes, a shared stem, a fork at step 9
DEMOS, _, _ = hub.load_demos("reach_demos.npz")
FIRST = np.flatnonzero(np.diff(DEMOS["episode"], prepend=-1))
STEP = np.arange(len(DEMOS["episode"])) - FIRST[DEMOS["episode"]]
SIDE = DEMOS["side"][DEMOS["episode"]]
DEMO_PATHS = [DEMOS["obs"][DEMOS["episode"] == e, :2] for e in
              [*np.flatnonzero(DEMOS["side"] == -1)[:10], *np.flatnonzero(DEMOS["side"] == 1)[:10]]]
assert np.mean(DEMOS["side"] == -1) == 0.5                                   # "half on the left, half on the right"

# ---- Act 1: single-step cloning, closed loop
BC, *_, BC_METRICS = load_bc(hub.require("reach_bc.pt"), device="cpu")
BC_RUN = rollout(BC, 100, seed=12345)
assert BC_RUN["success"] == 1.0 and min(np.mean(BC_RUN["sides"] == s) for s in (-1, 1)) > 0.3   # "still gets through"
BC_PATHS = [p for p, s in zip(BC_RUN["paths"], BC_RUN["sides"]) if s == -1][:4] + \
           [p for p, s in zip(BC_RUN["paths"], BC_RUN["sides"]) if s == 1][:4]
BC_FORK = BC(DEMOS["obs"][STEP == 8])                                        # its action at the decision states
assert abs(BC_FORK[SIDE[STEP == 8] == -1, 0].mean() - BC_FORK[SIDE[STEP == 8] == 1, 0].mean()) < 0.05   # "the average"


def open_loop(plan_fn, start=START):
    """Positions (T, 2) of running plan_fn's plans to their ends from start, the plans (origin, actions), the info."""
    env = Reach2D(); obs = env.reset(start=start)
    path, plans, done = [env.pos.copy()], [], False
    while not done:
        plan = plan_fn(obs)
        plans.append((env.pos.copy(), plan))
        for a in plan:
            obs, _, done, info = env.step(a)
            path.append(env.pos.copy())
            if done:
                break
    return np.array(path), plans, info


# ---- Act 1: the chunk regressor (ChunkMLP, both sides) and its horizon sweep
CHUNK, CHUNK_NORMS, _, CHUNK_M = load_act(hub.require("reach_chunk.pt"), device="cpu")
CHUNK_PATH, CHUNK_PLANS, CHUNK_INFO = open_loop(act_chunk_fn(CHUNK, CHUNK_NORMS, sample_z=False))
assert CHUNK_INFO["collided"] and len(CHUNK_PATH) - 1 <= H                   # "the plan made at the start ... into the disc"
FIRST_PLAN = CHUNK_PLANS[0][0] + 0.05 * np.cumsum(np.clip(CHUNK_PLANS[0][1], -1, 1), axis=0)
HORIZONS = [1, 2, 4, 8, 16]
COLLIDE = [CHUNK_M["by_horizon"][str(h)]["collision"] for h in HORIZONS]
assert COLLIDE[0] == 0.0 and COLLIDE[-1] >= 0.95 and np.all(np.diff(COLLIDE) > 0)   # "none with one, almost all with 16"
assert CHUNK_M["one_side"]["success"] == 1.0                                 # "trained on one side, succeeds every time"

# ---- Act 2: ACT's posterior on the stem, and the decoder swept along the line from left to right
ACT, ACT_NORMS, _, ACT_M = load_act(hub.require("reach_act.pt"), device="cpu")
_, CHUNKS, PAD = make_chunks(DEMOS["obs"], DEMOS["action"], DEMOS["episode"], H)
with torch.no_grad():
    MU, _ = ACT.encode(torch.as_tensor(ACT_NORMS["obs"](DEMOS["obs"])), torch.as_tensor(ACT_NORMS["act"](CHUNKS)),
                       torch.as_tensor(PAD))
MU = MU.numpy()
STEM = STEP < 9
MU_L, MU_R = MU[STEM & (SIDE == -1)].mean(0), MU[STEM & (SIDE == 1)].mean(0)
U = (MU_R - MU_L) / np.linalg.norm(MU_R - MU_L)
ALONG, ALONG_SIDE = MU[STEM] @ U, SIDE[STEM]
assert np.all(np.sign(ALONG) == ALONG_SIDE)                                  # "left on one side of zero, right on the other"
assert np.abs(ALONG).max() < 2.0                                             # every code fits on the drawn line


def decoded(s):
    """The plan decoded from the start for z = s u, run open loop: positions (H + 1, 2) (padded after a collision)
    and whether it collided."""
    x = torch.as_tensor(ACT_NORMS["obs"](np.concatenate([START, GOAL])[None]))
    with torch.no_grad():
        plan = ACT.decode(x, torch.as_tensor((s * U)[None], dtype=torch.float32)).numpy()[0]
    env = Reach2D(); env.reset(start=START)
    path, hit = [env.pos.copy()], False
    for a in np.clip(ACT_NORMS["act"].inverse(plan), -1, 1):
        if not hit:
            _, _, _, info = env.step(a); hit = info["collided"]
        path.append(env.pos.copy())
    return np.array(path), hit


SWEEP_S = np.linspace(-2, 2, 81)
SWEEP = [decoded(s) for s in SWEEP_S]
assert all(p[-1, 0] < OBSTACLE[0] and not hit for (p, hit), s in zip(SWEEP, SWEEP_S) if s <= -0.2)   # left for s < 0
assert all(p[-1, 0] > OBSTACLE[0] and not hit for (p, hit), s in zip(SWEEP, SWEEP_S) if s >= 0.2)    # right for s > 0
assert SWEEP[40][1]                                                          # "exactly at zero ... it hits the disc"
assert ACT_M["success"] == 0.95 and 0.55 <= ACT_M["zero_z"]["success"] <= 0.65   # "95 in 100"; "about three in five"
assert ACT_M["collapsed"]["collision"] >= 0.95 and ACT_M["collapsed"]["kl"] < 0.001  # beta 10: "carries nothing", collides

# ---- Act 3: temporal ensembling with a fresh z every step: the plans covering step 9 of one episode
ENS = ChunkExecutor(act_chunk_fn(ACT, ACT_NORMS, sample_z=True, seed=7), H, mode="ensemble")
_env = Reach2D(); _obs = _env.reset(start=START)
ENS_PATH, _done = [_env.pos.copy()], False
while not _done:
    _obs, _, _done, ENS_INFO = _env.step(ENS(_obs))
    ENS_PATH.append(_env.pos.copy())
    if ENS.t == 9:
        AT9 = list(ENS.plans)
ENS_PATH = np.array(ENS_PATH)
AT9_PATHS = [ENS_PATH[m] + 0.05 * np.cumsum(np.clip(p, -1, 1), axis=0) for m, p in AT9]
AT9_RIGHT = [q[-1, 0] > OBSTACLE[0] for q in AT9_PATHS]
assert 0 < sum(AT9_RIGHT) < len(AT9_RIGHT) and ENS_INFO["collided"]          # "some go left, some go right"
assert ACT_M["ensemble"]["success"] < 1 / 3                                  # "under a third"
WEIGHTS = np.exp(-0.01 * np.arange(5))                                       # the paper's k = 0.01, five plans

# ---- Act 4: pick-and-place, stored evaluations on 100 held-out layouts, and one layout played by both policies
PICK_M = hub.load_checkpoint("pick_act.pt")["metrics"]
PBC_M = hub.load_checkpoint("pick_bc_300.pt")["metrics"]
PICK_ROWS = [("cloning", PBC_M), ("ACT, 8 of 16", PICK_M), ("regressor,\n8 of 16", PICK_M["chunk_mlp"]["execute_8"]),
             ("regressor,\nevery step", PICK_M["chunk_mlp"]["replan_every_step"])]
assert PBC_M["stalled"] >= 0.5 * (1 - PBC_M["success"])                      # "fails mostly by stalling"
assert PICK_M["stalled"] == 0 and PICK_M["chunk_mlp"]["execute_8"]["stalled"] == 0   # "never stalls"; "neither does"
assert PICK_M["chunk_mlp"]["replan_every_step"]["stalled"] == 1.0            # "stalls in every episode"
assert PICK_M["collapsed"]["execute_8"]["success"] >= PICK_M["success"] > PBC_M["success"]   # "at least as well"; "more often"
assert PICK_M["action_change"] > PBC_M["action_change"]                      # "its motion is jerkier"


def pick_final_frame(policy):
    """The last frame (cropped round the table) of layout 13 of the evaluation, played by policy, and how it ended."""
    env = PickPlace()
    obs = env.reset(seed=int(eval_seeds(100, 12345)[13]), task=TASKS[13 % 6])
    if hasattr(policy, "reset"):
        policy.reset()
    done = False
    while not done:
        obs, _, done, info = env.step(policy(pick_features(obs)))
    return env.render("front", 640, 480)[150:430, 180:460], info


PICK_BC, PICK_BC_MODEL, *_ = load_bc(hub.require("pick_bc_300.pt"), device="cpu")
PICK_ACT, PICK_NORMS, _, _ = load_act(hub.require("pick_act.pt"), device="cpu")
IMG_BC, INFO_BC = pick_final_frame(PICK_BC)
IMG_ACT, INFO_ACT = pick_final_frame(ChunkExecutor(act_chunk_fn(PICK_ACT, PICK_NORMS, sample_z=True, seed=0), H,
                                                   mode="receding", execute=8))
assert INFO_BC["reason"] == "time limit" and INFO_ACT["success"]
PARAMS_RATIO = PICK_M["n_parameters"] / PBC_M["n_parameters"]
assert PICK_M["n_parameters"] == sum(p.numel() for p in PICK_ACT.parameters())
assert PBC_M["n_parameters"] == sum(p.numel() for p in PICK_BC_MODEL.parameters())
assert PARAMS_RATIO > 2 and PICK_M["train_wall_seconds"] > 5 * PBC_M["train_wall_seconds"]   # "bigger", "longer"

# ---- drawing helpers
SQ_O, SQ_S = np.array([-3.5, -0.5, 0.0]), 5.2                                # the reaching task's square on screen


def at(p, o=SQ_O, s=SQ_S):
    return o + s * np.array([p[0] - 0.5, p[1] - 0.5, 0.0])


def arena(o=SQ_O, s=SQ_S):
    """The unit square, the disc, the start region and the goal (in the task-space colour)."""
    frame = Square(side_length=s).set_stroke(MUTED, 2).move_to(o)
    disc = Circle(radius=s * OBSTACLE[2]).set_fill(FAINT, 1).set_stroke(MUTED, 2).move_to(at(OBSTACLE[:2], o, s))
    goal = Circle(radius=s * GOAL_TOL).set_stroke(X_C, 3).move_to(at(GOAL, o, s))
    start = Square(side_length=s * 0.06).set_stroke(MUTED, 2).move_to(at(START, o, s))
    return VGroup(frame, disc, start, goal)


def polyline(points, color, width=3, opacity=1.0, o=SQ_O, s=SQ_S):
    line = VMobject().set_points_as_corners([at(p, o, s) for p in points])
    return line.set_stroke(color, width, opacity)


def dotted(points, color, radius=0.05, o=SQ_O, s=SQ_S):
    return VGroup(*[Dot(at(p, o, s), radius=radius, color=color) for p in points])


def crash(p, o=SQ_O, s=SQ_S, size=0.22):
    """A cross at a collision."""
    c = at(p, o, s)
    return VGroup(Line(c + size * (UL), c + size * (DR)), Line(c + size * (UR), c + size * (DL))).set_stroke(EMPH, 6)


def words(n):
    """A share as on-screen text: 0.95 -> "0.95"."""
    return f"{n:.2f}"


class Part17(R101Scene):
    def construct(self):
        title_card(self, 17)
        self.hook()
        self.two_ways()
        self.latent()
        self.execution()
        self.pick_place()
        end_act(self)
        with self.say("A chunk commits to a plan. That cures hesitation, and at a fork it needs a sampled latent to "
                      "choose the way.") as tr:
            takeaway(self, "Chunks commit; at a fork, a sampled latent picks the way.", keep=[self.header],
                     hold=max(2.0, tr.duration - 1.2))
        with self.say("Like cloning, a chunk policy is one network from what the robot senses to what it commands. "
                      "Next, diffusion and flow policies represent many answers another way."):
            loop_outro(self, 17)

    # ------------------------------------------------------------------------------------- hook
    def hook(self):
        steps = VGroup(*[Square(side_length=0.42).set_stroke(LEARN_C, 3) for _ in range(16)]).arrange(RIGHT, buff=0.08)
        steps.move_to([0, 0.3, 0])
        one = steps[0].copy().move_to([0, 1.6, 0])
        one_tag = T("one action", size=30, color=MUTED).next_to(one, RIGHT, buff=0.4)
        chunk_tag = T("a chunk of sixteen", size=30, color=MUTED).next_to(steps, DOWN, buff=0.35)
        question = T("Why plan sixteen steps at once?", size=40, color=LIT_C).move_to([0, -2.0, 0])
        with self.say("A robot that copies a person usually decides one step at a time. The policy called ACT "
                      "decides a whole stretch of motion at once, a chunk of sixteen steps, and runs it before it "
                      "looks again.") as tr:
            self.play(FadeIn(one), FadeIn(one_tag), run_time=1.0)
            self.wait(max(0.1, tr.get_remaining_duration() - 5.0))
            self.play(LaggedStart(*[FadeIn(s, shift=0.1 * RIGHT) for s in steps], lag_ratio=0.15), run_time=3)
            self.play(FadeIn(chunk_tag), run_time=0.8)
        with self.say("Why commit to a plan? And what happens when the demonstrations show two different ways to do "
                      "the task?") as tr:
            self.play(Write(question), run_time=1.5)
            self.wait(max(0.1, tr.get_remaining_duration()))
        end_act(self)

    # ------------------------------------------------------------------------------------- act 1
    def two_ways(self):
        board = arena()
        demos = VGroup(*[polyline(p, REF_C, 2, 0.7) for p in DEMO_PATHS])
        stem = Brace(VGroup(Dot(at([0.42, START[1]])), Dot(at([0.42, 0.28]))), LEFT, color=MUTED)
        stem_tag = label("shared stem", size=26).next_to(stem, LEFT, buff=0.1)
        fork = Dot(at([0.5, 0.28]), radius=0.08, color=EMPH)
        fork_tag = label("fork", size=26, color=EMPH).next_to(fork, RIGHT, buff=0.25)
        demo_key = VGroup(Line(ORIGIN, 0.5 * RIGHT).set_stroke(REF_C, 3), T("demonstrations", size=28, color=MUTED))
        demo_key.arrange(RIGHT, buff=0.2).move_to([0.6, 2.4, 0], aligned_edge=LEFT)
        with self.say("Here is a small task. A point climbs from the bottom to the goal at the top, round a disc. "
                      "Half the demonstrations pass on the left, half on the right, and on the shared stem nothing "
                      "tells which way they will turn.") as tr:
            self.play(FadeIn(board), run_time=1.0)
            self.play(LaggedStart(*[Create(d) for d in demos], lag_ratio=0.08), FadeIn(demo_key), run_time=4)
            self.wait(max(0.1, tr.get_remaining_duration() - 2.2))
            self.play(GrowFromCenter(stem), FadeIn(stem_tag), FadeIn(fork), FadeIn(fork_tag), run_time=1.2)
            self.wait(1.0)

        bc = VGroup(*[polyline(p, LEARN_C, 3) for p in BC_PATHS])
        bc_key = VGroup(Line(ORIGIN, 0.5 * RIGHT).set_stroke(LEARN_C, 4), T("one action per step", size=28))
        bc_key.arrange(RIGHT, buff=0.2).next_to(demo_key, DOWN, buff=0.35, aligned_edge=LEFT)
        bc_rate = T(f"success {words(BC_RUN['success'])}", size=34, color=LEARN_C).next_to(bc_key, DOWN, buff=0.3,
                                                                                         aligned_edge=LEFT)
        with self.say("A policy that predicts one action at a time still gets through. At the fork it predicts the "
                      "average, straight up, but it acts again at the next step, a tiny offset tips it to one side, "
                      "and feedback carries it round.") as tr:
            self.play(demos.animate.set_stroke(opacity=0.25), FadeIn(bc_key), run_time=1.0)
            self.play(Indicate(fork, color=EMPH, scale_factor=1.8), run_time=1.5)
            self.wait(max(0.1, tr.get_remaining_duration() - 5.0))
            self.play(LaggedStart(*[Create(p) for p in bc], lag_ratio=0.1), run_time=3.5)
            self.play(FadeIn(bc_rate), run_time=0.8)

        plan = dotted(FIRST_PLAN, LEARN_C, radius=0.05)
        agent = Dot(at(START), radius=0.1, color=X_C)
        trail = polyline(CHUNK_PATH[:2], X_C, 4)
        chunk_key = VGroup(VGroup(*[Dot(radius=0.05, color=LEARN_C) for _ in range(4)]).arrange(RIGHT, buff=0.08),
                           T("one 16-step plan", size=28))
        chunk_key.arrange(RIGHT, buff=0.2).move_to(bc_key, aligned_edge=LEFT)
        hit = crash(CHUNK_PATH[-1])

        def walk(alpha):
            k = 1 + int(round(alpha * (len(CHUNK_PATH) - 2)))
            return VGroup(polyline(CHUNK_PATH[:k + 1], X_C, 4), Dot(at(CHUNK_PATH[k]), radius=0.1, color=X_C))

        runner = VGroup(trail, agent)
        with self.say("Now let the same kind of network predict sixteen actions at once, trained by regression, and "
                      "run them without looking. The plan made at the start has to cover the fork. It is neither "
                      "the left plan nor the right one, but a plan between them, straight into the disc.") as tr:
            self.play(FadeOut(bc), FadeOut(bc_rate), FadeOut(bc_key), run_time=1.0)
            self.play(FadeIn(chunk_key), FadeIn(agent), run_time=0.8)
            self.wait(max(0.1, tr.get_remaining_duration() - 7.0))
            self.play(LaggedStart(*[FadeIn(d, scale=0.5) for d in plan], lag_ratio=0.1), run_time=2.0)
            self.remove(agent)
            self.add(runner)
            self.play(rebuild(runner, walk, rate_func=linear), run_time=3.0)
            self.play(Create(hit), run_time=0.6)

        chart = self.horizon_chart()
        chart.shift(np.array([3.4, -2.6, 0]) - chart[0].get_center())       # its base line, centred under the panel
        one_side = VGroup(T("trained on one side only:", size=28, color=MUTED),
                          T(f"success {words(CHUNK_M['one_side']['success'])}", size=34, color=LEARN_C))
        one_side.arrange(DOWN, buff=0.15, aligned_edge=LEFT).move_to([0.6, 0.95, 0], aligned_edge=LEFT)
        with self.say("Trained on one side only, the same network succeeds every time. So the trouble is the two "
                      "ways, and it grows with the chunk: no collisions with one step, almost all of them with "
                      "sixteen.") as tr:
            self.play(FadeIn(one_side), run_time=1.0)
            self.wait(max(0.1, tr.get_remaining_duration() - 4.5))
            self.play(FadeIn(chart.frame), run_time=0.8)
            self.play(LaggedStart(*[GrowFromEdge(b, DOWN) for b in chart.bars], lag_ratio=0.25),
                      LaggedStart(*[FadeIn(v) for v in chart.values], lag_ratio=0.25), run_time=3.0)
        self.wait(1.0)
        end_act(self)

    def horizon_chart(self):
        """Bars: share of 100 episodes that collide, against the chunk's length (stored in reach_chunk.pt)."""
        w, hmax, gap = 0.55, 2.0, 0.35
        base = Line(ORIGIN, (len(HORIZONS) * (w + gap)) * RIGHT).set_stroke(MUTED, 2)
        bars, ticks, values = VGroup(), VGroup(), VGroup()
        for i, (h, c) in enumerate(zip(HORIZONS, COLLIDE)):
            x = (i + 0.5) * (w + gap)
            bar = Rectangle(width=w, height=max(hmax * c, 0.01)).set_stroke(width=0).set_fill(EMPH, 0.9)
            bars.add(bar.move_to([x, hmax * max(c, 0.005) / 2, 0]))
            ticks.add(T(str(h), size=26, color=MUTED).move_to([x, -0.3, 0]))
            values.add(T(words(c), size=26).move_to([x, hmax * c + 0.25, 0]))
        title = T("collisions, by chunk length", size=28, color=MUTED).move_to([base.get_center()[0], hmax + 0.65, 0])
        g = VGroup(base, ticks, title, bars, values)
        g.frame, g.bars, g.values = VGroup(base, ticks, title), bars, values
        return g

    # ------------------------------------------------------------------------------------- act 2
    def latent(self):
        def box(text, color, w=2.2, h=0.8, size=28):
            b = RoundedRectangle(corner_radius=0.15, width=w, height=h).set_stroke(color, 3)
            return VGroup(b, T(text, size=size, color=INK).move_to(b))

        obs = box("observation", REF_C, 2.6).move_to([-4.6, 2.2, 0])
        demo = box("demonstrated chunk", REF_C, 3.6, size=26).move_to([-4.6, 0.3, 0])
        enc = box("encoder", LEARN_C).move_to([-1.15, 0.3, 0])
        z = MathTex("z", font_size=60, color=LEARN_C).move_to([0.8, 0.3, 0])
        dec = box("decoder", LEARN_C).move_to([2.9, 0.3, 0])
        obs2 = box("observation", REF_C, 2.6).move_to([2.9, 2.2, 0])
        out = box("chunk", LEARN_C, 1.5).move_to([5.6, 0.3, 0])
        arrows = VGroup(*[Arrow(a.get_right(), b.get_left(), buff=0.12, color=MUTED, stroke_width=3, tip_length=0.2)
                          for a, b in ((obs, enc), (demo, enc), (enc, z), (z, dec), (dec, out))],
                        Arrow(obs2.get_bottom(), dec.get_top(), buff=0.12, color=MUTED, stroke_width=3, tip_length=0.2))
        train_only = DashedVMobject(SurroundingRectangle(VGroup(enc, demo), buff=0.22, color=MUTED), num_dashes=60)
        train_tag = label("training only", size=26).next_to(train_only, DOWN, buff=0.12)
        prior = MathTex(r"z \sim \mathcal N(0, I)", font_size=44, color=LEARN_C).move_to([0.8, -1.7, 0])
        pull = Arrow(prior.get_top(), z.get_bottom(), buff=0.15, color=EMPH, stroke_width=3, tip_length=0.2)
        pull_tag = label("a penalty pulls the code here", size=26, color=EMPH).next_to(prior, DOWN, buff=0.25)
        with self.say("ACT fixes this with a latent variable. During training, an encoder reads the demonstrated "
                      "chunk, so it knows which way the demonstrator went, and writes that into a small code, z. The "
                      "decoder predicts the chunk from the observation and z.") as tr:
            self.play(FadeIn(obs), FadeIn(demo), run_time=1.0)
            self.play(GrowArrow(arrows[0]), GrowArrow(arrows[1]), FadeIn(enc), run_time=1.2)
            self.play(GrowArrow(arrows[2]), Write(z), run_time=1.0)
            self.play(Create(train_only), FadeIn(train_tag), run_time=1.0)
            self.wait(max(0.1, tr.get_remaining_duration() - 2.6))
            self.play(GrowArrow(arrows[3]), FadeIn(dec), FadeIn(obs2), GrowArrow(arrows[5]), run_time=1.3)
            self.play(GrowArrow(arrows[4]), FadeIn(out), run_time=1.0)
        with self.say("A penalty pulls the code towards a standard normal distribution, so that at test time, with "
                      "no demonstration to read, z can be drawn from it.") as tr:
            self.play(FadeIn(prior), GrowArrow(pull), FadeIn(pull_tag), run_time=1.5)
            self.wait(max(0.1, tr.get_remaining_duration() - 1.5))
            self.play(VGroup(train_only, train_tag, enc, demo, obs, arrows[0], arrows[1]).animate.set_opacity(0.3),
                      run_time=1.2)
        end_act(self)

        # ---- the codes of the stem rows on the line from left to right, and the sweep of z along it
        board = arena()
        line = NumberLine(x_range=[-2, 2, 1], length=5.2, color=MUTED, include_numbers=True,
                          font_size=26).move_to([3.4, -1.6, 0])
        line_tag = label("z, along the line from the left codes to the right codes", size=26).next_to(line, DOWN,
                                                                                                       buff=0.45)
        fit(line_tag, 6.2)
        rng = np.random.default_rng(0)
        pick = rng.choice(len(ALONG), 240, replace=False)
        codes = VGroup(*[Dot(line.n2p(ALONG[i]) + (0.25 + 0.5 * rng.random()) * UP, radius=0.04, color=LEARN_C)
                         for i in pick])
        left_tag = label("left", size=28, color=INK).move_to([line.n2p(-1.2)[0], 0.05, 0])
        right_tag = label("right", size=28, color=INK).move_to([line.n2p(1.1)[0], 0.05, 0])
        sides_tag = label("codes of the demonstrations' stems", size=26).move_to([line.n2p(0)[0], 0.5, 0])
        with self.say("After training, the codes of left demonstrations sit on one side of zero, and the codes of "
                      "right demonstrations on the other.") as tr:
            self.play(FadeIn(board), Create(line), FadeIn(line_tag), run_time=1.2)
            self.play(LaggedStart(*[FadeIn(c) for c in codes], lag_ratio=0.01), run_time=2.0)
            self.wait(max(0.1, tr.get_remaining_duration() - 1.0))
            self.play(FadeIn(left_tag), FadeIn(right_tag), FadeIn(sides_tag), run_time=1.0)

        def sweep_view(alpha):
            k = int(round(alpha * (len(SWEEP_S) - 1)))
            path, hit = SWEEP[k]
            end = Dot(at(path[-1]), radius=0.12 if hit else 0.09, color=EMPH if hit else LEARN_C)
            marker = Triangle(color=EMPH).set_fill(EMPH, 1).scale(0.14).rotate(PI).move_to(line.n2p(SWEEP_S[k]) + 0.95 * UP)
            return VGroup(polyline(path, LEARN_C, 4), end, marker)

        view = sweep_view(0.0)
        with self.say("Slide z along that line, and the decoded plan swings from the left way round to the right way "
                      "round. Exactly at zero, between the two, it hits the disc.") as tr:
            self.play(FadeIn(view), codes.animate.set_opacity(0.35), run_time=0.8)
            self.play(rebuild(view, lambda a: sweep_view(0.5 * a), rate_func=linear), run_time=3.5)
            self.play(rebuild(view, lambda a: sweep_view(0.5 + 0.5 * a), rate_func=linear), run_time=3.5)
            self.play(rebuild(view, lambda a: sweep_view(1.0 - 0.5 * a), rate_func=smooth),
                      run_time=max(1.0, tr.get_remaining_duration() - 0.3))
        stuck = crash(SWEEP[40][0][-1])
        rows = VGroup(*[VGroup(T(name, size=30, color=MUTED), T(words(v), size=40, color=LEARN_C)).arrange(RIGHT, buff=0.4)
                        for name, v in (("z = 0:", ACT_M["zero_z"]["success"]),
                                        ("z drawn for every chunk:", ACT_M["success"]))])
        rows.arrange(DOWN, buff=0.35, aligned_edge=RIGHT).move_to([3.4, 2.1, 0])
        rows_tag = label("success, 100 episodes", size=26).next_to(rows, UP, buff=0.3)
        with self.say("The paper sets z to zero at test time, which suits demonstrations that vary around one way of "
                      "doing a task. At a fork, zero is the boundary, and here it succeeds in only about three runs "
                      "out of five. Drawing a fresh z for every chunk picks a side each time, and succeeds in "
                      "ninety-five runs out of a hundred.") as tr:
            self.play(Create(stuck), run_time=0.8)
            self.play(FadeIn(rows_tag), FadeIn(rows[0]), run_time=1.0)
            self.wait(max(0.1, tr.get_remaining_duration() - 5.5))
            self.play(FadeOut(stuck), rebuild(view, lambda a: sweep_view(0.5 + 0.3 * a)), run_time=1.0)
            self.play(rebuild(view, lambda a: sweep_view(0.8 - 0.6 * a)), run_time=1.5)
            self.play(FadeIn(rows[1]), run_time=1.0)
            self.wait(1.0)
        beta = VGroup(T("with the paper's weight, 10:", size=28, color=MUTED),
                      T(f"gap between the sides {ACT_M['collapsed']['posterior']['gap']:.3f}", size=28, color=MUTED),
                      T(f"collisions {words(ACT_M['collapsed']['collision'])}", size=34, color=EMPH))
        beta.arrange(DOWN, buff=0.15).move_to([3.4, 0.55, 0])
        with self.say("The weight of that penalty matters too. With the paper's weight of ten, the code carries "
                      "nothing, and ACT collides like the plain regressor.") as tr:
            self.play(FadeOut(VGroup(left_tag, right_tag, sides_tag)), run_time=0.6)
            self.play(codes.animate.move_to(line.n2p(0) + 0.5 * UP).scale(0.05), FadeIn(beta[:2]), run_time=2.0)
            self.play(FadeIn(beta[2]), run_time=0.8)
            self.wait(max(0.1, tr.get_remaining_duration()))
        end_act(self)

    # ------------------------------------------------------------------------------------- act 3
    def execution(self):
        x0, unit = -1.4, 0.19                                        # step 0 at x0, one step is `unit` wide

        def plan_bar(start, y, run, height=0.3):
            """A 16-step plan made at step `start`: its first `run` steps executed (filled), the rest only outlined."""
            done = Rectangle(width=run * unit, height=height).set_stroke(LEARN_C, 2).set_fill(LEARN_C, 0.75)
            rest = Rectangle(width=(H - run) * unit, height=height).set_stroke(LEARN_C, 2).set_fill(LEARN_C, 0.0)
            done.move_to([x0 + (start + run / 2) * unit, y, 0])
            rest.move_to([x0 + (start + run + (H - run) / 2) * unit, y, 0])
            return VGroup(done, rest) if run < H else VGroup(done)

        names = [T("run all 16, plan again", size=30), T("run 8, plan again", size=30),
                 T("plan every step, average", size=30, color=EMPH)]
        for name, y in zip(names, (2.5, 1.4, -1.2)):
            name.move_to([-6.3, y, 0], aligned_edge=LEFT)
        whole = VGroup(plan_bar(0, 2.5, 16), plan_bar(16, 2.5, 16))
        half = VGroup(*[plan_bar(8 * i, 1.55 - 0.3 * (i % 2), 8) for i in range(4)])
        axis = VGroup(Line([x0, 0.65, 0], [x0 + 32 * unit, 0.65, 0]).set_stroke(MUTED, 2),
                      *[label(str(k), size=26).move_to([x0 + k * unit, 0.4, 0]) for k in (0, 8, 16, 24, 32)])
        axis_tag = label("step", size=26).next_to(axis[0], RIGHT, buff=0.2)
        t_now = 4
        stack = VGroup(*[Rectangle(width=H * unit, height=0.3).set_stroke(LEARN_C, 2).set_fill(LEARN_C, 0.25)
                         .move_to([x0 + (i + H / 2) * unit, -0.3 - 0.45 * i, 0]) for i in range(5)])
        now = DashedLine([x0 + (t_now + 0.5) * unit, 0.0, 0], [x0 + (t_now + 0.5) * unit, -2.5, 0], color=EMPH)
        now_tag = label("now: step 4", size=26, color=EMPH).next_to(now, DOWN, buff=0.1)
        cells = VGroup(*[Square(side_length=0.3).set_stroke(EMPH, 3).move_to([now.get_x(), b.get_y(), 0]) for b in stack])
        w = WEIGHTS / WEIGHTS.sum()
        weights = VGroup(*[T(f"made at {i}: weight {v:.3f}", size=26, color=INK)
                           .move_to([x0 + 21 * unit, b.get_y(), 0], aligned_edge=LEFT) for i, (v, b) in enumerate(zip(w, stack))])
        with self.say("How should a chunk be executed? Run it to the end, or run half and plan again, as model "
                      "predictive control does.") as tr:
            self.play(Create(axis), FadeIn(axis_tag), run_time=0.8)
            self.play(FadeIn(names[0]), LaggedStart(*[FadeIn(b, shift=0.2 * RIGHT) for b in whole], lag_ratio=0.5),
                      run_time=1.6)
            self.wait(max(0.1, tr.get_remaining_duration() - 2.2))
            self.play(FadeIn(names[1]), LaggedStart(*[FadeIn(b, shift=0.2 * RIGHT) for b in half], lag_ratio=0.4),
                      run_time=2.2)
        with self.say("The paper's third way, temporal ensembling, plans at every step and averages all the plans "
                      "that cover the current step, the oldest weighed most.") as tr:
            self.play(FadeIn(names[2]), LaggedStart(*[FadeIn(b, shift=0.2 * RIGHT) for b in stack], lag_ratio=0.2),
                      run_time=2.0)
            self.play(Create(now), FadeIn(now_tag), LaggedStart(*[Create(c) for c in cells], lag_ratio=0.15),
                      run_time=1.5)
            self.play(LaggedStart(*[FadeIn(x) for x in weights], lag_ratio=0.2),
                      run_time=max(1.0, tr.get_remaining_duration() - 0.2))
        self.wait(1.0)
        end_act(self)

        board = arena()
        plans = VGroup(*[polyline(np.vstack([ENS_PATH[m], q]), LEARN_C, 2, 0.8) for (m, _), q in zip(AT9, AT9_PATHS)])
        walked = polyline(ENS_PATH, X_C, 5)
        hit = crash(ENS_PATH[-1])
        rates = VGroup(*[VGroup(T(name, size=30, color=MUTED), T(words(v), size=40, color=LEARN_C)).arrange(RIGHT, buff=0.4)
                         for name, v in (("run each plan to its end:", ACT_M["success"]),
                                         ("plan every step, average:", ACT_M["ensemble"]["success"]))])
        rates.arrange(DOWN, buff=0.35, aligned_edge=RIGHT).move_to([3.2, 0.6, 0])
        rates_tag = label("ACT, z drawn per plan: success, 100 episodes", size=26).next_to(rates, UP, buff=0.35)
        plans_tag = label(f"the {len(AT9)} plans that cover step 9", size=26, color=LEARN_C).move_to([3.2, -1.6, 0])
        with self.say("With a fresh z at every step, those plans disagree. Some go left, some go right, and their "
                      "average goes straight up again. Success falls from ninety-five in a hundred to under a "
                      "third.") as tr:
            self.play(FadeIn(board), run_time=0.8)
            self.play(LaggedStart(*[Create(p) for p in plans], lag_ratio=0.15), FadeIn(plans_tag), run_time=2.5)
            self.play(Create(walked), run_time=2.0)
            self.play(Create(hit), run_time=0.6)
            self.wait(max(0.1, tr.get_remaining_duration() - 2.0))
            self.play(FadeIn(rates_tag), FadeIn(rates), run_time=1.5)
        self.wait(1.0)
        end_act(self)

    # ------------------------------------------------------------------------------------- act 4
    def pick_place(self):
        imgs = Group()
        for img, name in ((IMG_BC, "cloning: hovers, never closes"), (IMG_ACT, "ACT: cube in the zone")):
            im = ImageMobject(img).set_height(4.4)
            imgs.add(Group(im, T(name, size=28, color=MUTED).next_to(im, DOWN, buff=0.2)))
        imgs.arrange(RIGHT, buff=0.8).move_to([0, -0.1, 0])
        with self.say("Back to the arm. On pick and place, the observation names the cube and the zone, so there is "
                      "no hidden fork. Part sixteen's cloned policy fails mostly by stalling: the hand hovers over "
                      "the cube and never closes.") as tr:
            self.play(FadeIn(imgs[0]), run_time=1.2)
            self.wait(max(0.1, tr.get_remaining_duration()))

        chart = self.stall_chart().move_to([0, 0.2, 0])
        with self.say("ACT, on the same demonstrations, never stalls. Neither does a plain chunk regressor that "
                      "executes eight steps of each plan, while the same regressor planning a new chunk at every "
                      "step stalls in every episode. Executing a plan is what cures the stall.") as tr:
            self.play(FadeIn(imgs[1]), run_time=1.0)
            self.wait(1.2)
            self.play(FadeOut(imgs), run_time=0.6)
            self.play(FadeIn(chart.frame), run_time=0.8)
            for i in range(4):
                self.play(GrowFromEdge(chart.bars[i], DOWN), FadeIn(chart.values[i]),
                          run_time=max(0.8, (tr.get_remaining_duration() - 3.5) / (4 - i) - 0.2))
            self.play(Indicate(chart.names[2], color=EMPH), Indicate(chart.names[3], color=EMPH), run_time=1.5)
            self.wait(max(0.1, tr.get_remaining_duration()))
        end_act(self)

        rows = [("cloning", PBC_M["success"]), ("ACT", PICK_M["success"]),
                ("ACT, latent collapsed", PICK_M["collapsed"]["execute_8"]["success"])]
        table = VGroup(*[VGroup(T(n, size=32, color=MUTED), T(words(v), size=40, color=LEARN_C)).arrange(RIGHT, buff=0.5)
                         for n, v in rows]).arrange(DOWN, buff=0.35, aligned_edge=RIGHT).move_to([-2.6, 0.3, 0])
        table_tag = label("success, 100 held-out layouts", size=26).next_to(table, UP, buff=0.35)
        terms = VGroup(T(f"{PARAMS_RATIO:.1f} times the parameters", size=30),
                       T(f"{PICK_M['train_wall_seconds'] / PBC_M['train_wall_seconds']:.0f} times the training time",
                         size=30),
                       T(f"{PICK_M['gradient_steps'] / PBC_M['gradient_steps']:.1f} times the gradient steps", size=30),
                       T(f"motion {PICK_M['action_change'] / PBC_M['action_change']:.1f} times as jerky", size=30))
        terms.arrange(DOWN, buff=0.3, aligned_edge=LEFT).move_to([3.4, 0.0, 0])
        terms_tag = label("ACT against cloning", size=26).next_to(terms, UP, buff=0.35)
        with self.say("And the latent is not what helps here: with the paper's weight, the collapsed ACT does at "
                      "least as well. ACT also succeeds more often than cloning, but it is a bigger network, trained "
                      "for longer, and its motion is jerkier.") as tr:
            self.play(FadeIn(table_tag), FadeIn(table[:2]), run_time=1.0)
            self.play(FadeIn(table[2]), run_time=0.8)
            self.play(Indicate(table[2][1], color=EMPH), run_time=1.0)
            self.wait(max(0.1, tr.get_remaining_duration() - 4.0))
            self.play(FadeIn(terms_tag), LaggedStart(*[FadeIn(t) for t in terms], lag_ratio=0.4), run_time=3.0)
        self.wait(1.0)

    def stall_chart(self):
        """Bars: share of 100 pick-and-place episodes that end in a stall, for four policies (stored evaluations)."""
        w, hmax, gap = 1.0, 2.4, 2.2
        base = Line(ORIGIN, (len(PICK_ROWS) * (w + gap)) * RIGHT).set_stroke(MUTED, 2)
        bars, names, values = VGroup(), VGroup(), VGroup()
        for i, (name, m) in enumerate(PICK_ROWS):
            x = (i + 0.5) * (w + gap)
            v = m["stalled"]
            bars.add(Rectangle(width=w, height=max(hmax * v, 0.02)).set_stroke(width=0).set_fill(EMPH, 0.9)
                     .move_to([x, max(hmax * v, 0.02) / 2, 0]))
            names.add(VGroup(*[T(part, size=26, color=MUTED) for part in name.split("\n")]).arrange(DOWN, buff=0.1)
                      .move_to([x, -0.55, 0], aligned_edge=UP).shift(0.3 * UP))
            values.add(T(words(v), size=30).move_to([x, hmax * v + 0.3, 0]))
        title = T("share of episodes that stall", size=30, color=MUTED).move_to([base.get_center()[0], hmax + 0.9, 0])
        g = VGroup(base, names, title, bars, values)
        g.frame, g.bars, g.names, g.values = VGroup(base, names, title), bars, names, values
        return g
