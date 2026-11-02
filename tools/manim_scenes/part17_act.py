"""Part 17 - action chunking and ACT.

Hook: one step at a time, or sixteen?  Act 1: two ways round a disc; single-step cloning gets through by feedback, a
chunk predicted by regression plans between the two ways and collides, more often the longer the chunk.  Act 2:
ACT's latent: the encoder and decoder, the posterior codes of left and right demonstrations on either side of zero,
and a sweep of z that swings the decoded plan from left to right through a collision at zero; sampled z against
z = 0, and the collapsed latent.  Act 3: executing chunks: overlapping plans and ensembling weights, and why
ensembling plans with sampled z brings the average back.  Act 4: pick-and-place: Part 16's stall (the hand's height
coming down and stopping over the cube, above where the teacher closes; Part 16's hybrid test, which puts the fault in
the motion), the stall that executing a plan cures, and the controls that say the latent is not what helps there.

Everything on screen is computed by r101 from the shipped checkpoints when the scene renders: the demonstrations,
the policies' plans and rollouts, ACT's posterior and decoder, the stored evaluations.  The facts the narration
states in words are asserted below.  torch is imported to hand ACT's encoder and decoder their tensors and to count
the arithmetic (FLOPs) of one training example, as the notebook does.
"""
from style import *
import copy

import torch  # to hand ACT's own encode, decode and sample their tensors (no NumPy-level helper decodes a given z),
from torch.nn.attention import SDPBackend, sdpa_kernel  # and to count the arithmetic of one training example
from torch.utils.flop_counter import FlopCounterMode

from r101.envs.reach2d import GOAL, GOAL_TOL, OBSTACLE, START, Reach2D, rollout
from r101.envs.tabletop import CUBE_SIZE, TASKS, PickPlace
from r101.learn import hub
from r101.learn.act import ChunkExecutor, act_chunk_fn, act_loss, load_act, make_chunks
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
BC_UP = BC_FORK.mean(0)                                                      # its mean action there: straight up
assert abs(BC_UP[0]) < 0.05 < BC_UP[1]                                       # "straight up"
BC_WALK = BC_PATHS[0]                                                        # one closed-loop episode, walked on screen
DECIDE = 8                                                                   # the decision: the state before action 8
assert abs(BC_WALK[DECIDE, 0] - BC_WALK[0, 0]) < 0.05 < np.abs(BC_WALK[:, 0] - BC_WALK[0, 0]).max()   # stem, then a side
# the demonstrations' mean first 16 steps on each side: the left plan and the right plan the regressor averages
SIDE_PLANS = {s: np.mean([DEMOS["obs"][DEMOS["episode"] == e, :2][:H + 1] for e in np.flatnonzero(DEMOS["side"] == s)],
                         axis=0) for s in (-1, 1)}
assert SIDE_PLANS[-1][-1, 0] < OBSTACLE[0] - 0.1 and SIDE_PLANS[1][-1, 0] > OBSTACLE[0] + 0.1   # left, right of the disc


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
# where the decoder's plans from the start end, for the left codes' mean, z = 0 and the right codes' mean (stored)
ENDS = {beta: [np.array([m["posterior"][k]["end_x"], m["posterior"][k]["end_y"]]) for k in
               ("decode_left", "decode_zero", "decode_right")] for beta, m in (("small", ACT_M), ("ten", ACT_M["collapsed"]))}
assert all(ACT_M["collapsed"]["posterior"][k]["collided"] for k in ("decode_left", "decode_zero", "decode_right"))
assert np.ptp(np.array(ENDS["ten"]), axis=0).max() < 0.01                    # "the code carries nothing": one end point
S_LEFT, S_RIGHT = ALONG[ALONG_SIDE == -1].mean(), ALONG[ALONG_SIDE == 1].mean()   # the sides' mean codes along u
# five draws from the prior, along u, for the picture: a typical sequence (seed 1; seed 0's has draws within 0.2 of
# zero, the rare near-boundary draws behind the 5 collisions in 100 that the number on screen shows)
DRAWS = np.clip(np.random.default_rng(1).normal(size=5), -1.9, 1.9)
assert {np.sign(d) for d in DRAWS} == {-1.0, 1.0} and np.abs(DRAWS).min() > 0.2   # "picks a side each time"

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


class HeldZ:
    """A chunk function: z ~ N(0, I) drawn once per episode (new_episode) and used for every plan of it."""

    def __init__(self, seed):
        self.generator = torch.Generator().manual_seed(seed)
        self.new_episode()

    def new_episode(self):
        self.z = torch.randn(1, ACT.latent_dim, generator=self.generator)

    def __call__(self, obs):
        x = torch.as_tensor(ACT_NORMS["obs"](np.atleast_2d(obs)))
        return ACT_NORMS["act"].inverse(ACT.sample(x, self.z).numpy()[0])


class HeldZExecutor(ChunkExecutor):
    def reset(self):
        super().reset()
        self.policy_chunk_fn.new_episode()


HELD = rollout(HeldZExecutor(HeldZ(12345), H, mode="ensemble"), 100, seed=12345)   # the notebook's control, 17.4
assert HELD["success"] == 0.93 and min(np.mean(HELD["sides"] == s) for s in (-1, 1)) > 0.2   # "ninety-three"
assert ACT_M["ensemble"]["success"] == 0.29                                  # "falls ... to twenty-nine"
# one ensembled episode from the start with z held, and the plans covering its step 9
_held = HeldZExecutor(HeldZ(7), H, mode="ensemble")
_env = Reach2D(); _obs = _env.reset(start=START)
HELD_PATH, _done = [_env.pos.copy()], False
while not _done:
    _obs, _, _done, HELD_INFO = _env.step(_held(_obs))
    HELD_PATH.append(_env.pos.copy())
    if _held.t == 9:
        _at9 = list(_held.plans)
HELD_PATH = np.array(HELD_PATH)
HELD_AT9 = [(m, HELD_PATH[m] + 0.05 * np.cumsum(np.clip(p, -1, 1), axis=0)) for m, p in _at9]
assert HELD_INFO["success"] and len({q[-1, 0] > OBSTACLE[0] for _, q in HELD_AT9}) == 1   # "the plans agree"
WEIGHTS = np.exp(-0.01 * np.arange(5))                                       # the paper's k = 0.01, five plans

# ---- Act 4: pick-and-place, stored evaluations on 100 held-out layouts, and one layout played by both policies
PICK_M = hub.load_checkpoint("pick_act.pt")["metrics"]
PBC_M = hub.load_checkpoint("pick_bc_300.pt")["metrics"]
PICK_ROWS = [("cloning", PBC_M), ("ACT, 8 of 16", PICK_M), ("regressor,\n8 of 16", PICK_M["chunk_mlp"]["execute_8"]),
             ("regressor,\nevery step", PICK_M["chunk_mlp"]["replan_every_step"])]
assert PBC_M["stalled"] >= 0.5 * (1 - PBC_M["success"])                      # "fails mostly by stalling"
assert PICK_M["stalled"] == 0 and PICK_M["chunk_mlp"]["execute_8"]["stalled"] == 0   # "never stalls"; "neither does"
assert PICK_M["chunk_mlp"]["replan_every_step"]["stalled"] >= 0.95           # "stalls in nearly every episode"
assert PICK_M["collapsed"]["execute_8"]["success"] >= PICK_M["success"] > PBC_M["success"]   # "at least as well"; "more often"
assert PICK_M["action_change"] > PBC_M["action_change"]                      # "its motion is jerkier"
# cloning's recipe on eight training seeds (pick_bc_curve.pt), and the collapsed ACT's three (pick_act.pt): the spreads
BC8 = hub.load_checkpoint("pick_bc_curve.pt")["metrics"]["more_seeds_300"]
CURVE = hub.load_checkpoint("pick_bc_curve.pt")["metrics"]
BC_CHANGE = CURVE["action_change"][CURVE["sizes"].index(300)]                # cloning's action change, seeds 0, 1, 2
COLLAPSED8 = PICK_M["collapsed"]["seed_runs"]["execute_8"]["success"]        # the collapsed ACT, 8 of 16, seeds 0, 1, 2
assert len(BC8["success"]) == 8 and PBC_M["success"] in BC8["success"] and PBC_M["stalled"] in BC8["stalled"]
assert PICK_M["success"] >= max(BC8["success"]) and PICK_M["success"] > np.median(BC8["success"])  # "more often than
assert min(COLLAPSED8) >= PICK_M["success"]                                  # cloning usually does"; "at least as well"
assert min(s / max(0.01, 1 - v) for s, v in zip(BC8["stalled"], BC8["success"])) > 0.5   # "fails mostly by stalling"
assert PICK_M["action_change"] > max(BC_CHANGE)                              # "jerkier", on every seed stored


def pick_play(policy, every):
    """Layout 13 of the evaluation, played by policy: frames (cropped round the table) every `every` steps and at
    the end, the state at every step (the first one included), and how it ended."""
    env = PickPlace()
    obs = env.reset(seed=int(eval_seeds(100, 12345)[13]), task=TASKS[13 % 6])
    if hasattr(policy, "reset"):
        policy.reset()
    frames, states, done = [env.render("front", 640, 480)[150:430, 180:460]], [obs["state"]], False
    while not done:
        action = np.asarray(policy(pick_features(obs)), dtype=float)
        obs, _, done, info = env.step(action)
        states.append(obs["state"])
        if env.steps % every == 0 or done:
            frames.append(env.render("front", 640, 480)[150:430, 180:460])
    return frames, np.array(states), info, obs["instruction"]


PICK_BC, PICK_BC_MODEL, *_ = load_bc(hub.require("pick_bc_300.pt"), device="cpu")
PICK_ACT, PICK_NORMS, _, _ = load_act(hub.require("pick_act.pt"), device="cpu")
FRAMES_BC, STATES_BC, INFO_BC, TASK_WORDS = pick_play(PICK_BC, 8)
FRAMES_ACT, _, INFO_ACT, _ = pick_play(ChunkExecutor(act_chunk_fn(PICK_ACT, PICK_NORMS, sample_z=True, seed=0),
                                                     H, mode="receding", execute=8), 4)
assert INFO_BC["reason"] == "time limit" and INFO_ACT["success"]
# Part 16's stall, as Part 16 measured it, on this layout: the hand comes down and stops over the cube (the registry's
# stall: still for its last 20 steps, fingers open, the cube on the table), low enough that its open fingers are
# around the cube (below the cube's top), about a centimetre above the height at which the teacher closes them (the
# median, over the 300 demonstrations, of the hand's height at the teacher's first "close")
HAND_BC = 100 * STATES_BC[:, 2]                                              # the hand's height above the table (cm)
_rest = STATES_BC[-1]
assert np.linalg.norm(STATES_BC[-21:, :3] - _rest[:3], axis=1).max() < 0.005 and _rest[3] > 0.06 and _rest[6] < 0.03
assert np.linalg.norm(_rest[0:2] - _rest[4:6]) < 0.01                        # "stops over the cube"
assert 0 < _rest[2] - _rest[6] < CUBE_SIZE / 2                               # "its open fingers already around it"
PICK_DEMOS, _, _ = hub.load_demos("pick_demos.npz")
_first_close = [rows[np.argmax(PICK_DEMOS["action"][rows, 3] > 0)] for rows in
                (np.flatnonzero(PICK_DEMOS["episode"] == e) for e in range(int(PICK_DEMOS["episode"].max()) + 1))]
assert len(_first_close) == 300 and all(PICK_DEMOS["action"][_first_close, 3] > 0)
TEACHER_CLOSES = float(np.median(100 * PICK_DEMOS["state"][_first_close, 2]))   # cm above the table
assert 0.5 <= HAND_BC[-1] - TEACHER_CLOSES <= 1.5                            # "about a centimetre above"
T_STILL = int(np.flatnonzero(np.linalg.norm(STATES_BC[:, :3] - _rest[:3], axis=1) >= 0.005)[-1] + 1)   # it stops
assert len(FRAMES_BC) == len(STATES_BC[::8])                                 # a frame every 8 steps, the last at 200
# Part 16's hybrid test (stored in pick_bc_300.pt): the teacher decides the grip, or the teacher moves the hand
assert PBC_M["expert_grip"]["success"] <= PBC_M["success"]                   # "success does not improve"
assert PBC_M["expert_motion"]["success"] == 1.0                              # "it succeeds every time"
PARAMS_RATIO = PICK_M["n_parameters"] / PBC_M["n_parameters"]
assert PICK_M["n_parameters"] == sum(p.numel() for p in PICK_ACT.parameters())
assert PBC_M["n_parameters"] == sum(p.numel() for p in PICK_BC_MODEL.parameters())


def train_flops(model, loss_of):
    """FLOPs of one training example, forward and backward, through a copy of `model`, as PyTorch counts them (the
    notebook's count, 17.6); attention runs as plain matrix products so that the counter sees it."""
    model = copy.deepcopy(model).train()
    with torch.random.fork_rng(devices=[]), sdpa_kernel(SDPBackend.MATH), FlopCounterMode(display=False) as count:
        loss_of(model).backward()
    return count.get_total_flops()


def act_example_loss(model, obs=torch.zeros(1, PICK_ACT.obs_dim), chunk=torch.zeros(1, H, PICK_ACT.act_dim),
                     mask=torch.zeros(1, H, dtype=torch.bool)):
    pred, mu, logvar = model(obs, chunk, mask)
    return act_loss(pred, chunk, mask, mu, logvar, beta=0.01)[0]


# the arithmetic of training: FLOPs per example times the epochs (both runs see the same 300 demonstrations' rows once
# per epoch), a count that no machine load changes, unlike the stored wall times
ACT_FLOPS = train_flops(PICK_ACT, act_example_loss)
BC_FLOPS = train_flops(PICK_BC_MODEL, lambda m: torch.nn.functional.mse_loss(
    m(torch.zeros(1, PICK_ACT.obs_dim)), torch.zeros(1, PICK_ACT.act_dim)))
TRAIN_ARITH = ACT_FLOPS * hub.load_checkpoint("pick_act.pt")["config"]["epochs"] / (BC_FLOPS * PBC_M["epochs"])
assert PICK_M["gradient_steps"] < PBC_M["gradient_steps"]                    # fewer steps, each far heavier:
assert PARAMS_RATIO > 2 and TRAIN_ARITH > 5                                  # "bigger", "trained for longer"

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


def inside(*mobs):
    """Assert that every mobject lies in the safe area (|x| <= 6.6, |y| <= 3.5)."""
    for m in mobs:
        assert m.get_left()[0] >= -6.6 and m.get_right()[0] <= 6.6, (m, m.get_left(), m.get_right())
        assert m.get_bottom()[1] >= -3.5 and m.get_top()[1] <= 3.5, (m, m.get_bottom(), m.get_top())
    return mobs[0]


def until(tr, phrase, lead=0.0):
    """Seconds from now until about when `phrase` starts in the line being spoken (estimated by its share of the
    spoken text's characters), less `lead`; negative if that moment has passed."""
    text = tr.data["input_text"]
    return tr.duration * text.index(phrase) / len(text) - lead - (tr.duration - tr.get_remaining_duration())


def cue(scene, tr, phrase, lead=0.0):
    """Wait until about when `phrase` starts in the line being spoken, less `lead` seconds (at once if passed)."""
    scene.wait(max(0.05, until(tr, phrase, lead)))


def walker(path, color=X_C, width=4, upto=None):
    """build(alpha) for rebuild: the trail of `path` (positions) walked up to alpha, and a dot at its head; `upto`
    (start, end) indices restrict the walk to that stretch, the trail before it drawn in full."""
    a, b = upto if upto is not None else (0, len(path) - 1)

    def build(alpha):
        k = max(1, a + int(round(alpha * (b - a))))
        return VGroup(polyline(path[:k + 1], color, width), Dot(at(path[k]), radius=0.1, color=color))
    return build


class Part17(R101Scene):
    def construct(self):
        title_card(self, 17)
        self.hook()
        self.two_ways()
        self.latent()
        self.execution()
        self.pick_place()
        end_act(self)
        with self.say("A chunk commits to a plan. Executing plans removed the stall here, and at a fork, a chunk "
                      "needs a sampled latent to choose the way.") as tr:
            takeaway(self, "Chunks commit; at a fork, a sampled latent picks the way.", keep=[self.header],
                     hold=max(2.0, tr.duration - 1.2))
        with self.say("Like cloning, a chunk policy here is handed the simulator's state; a camera comes in part "
                      "nineteen. Next, diffusion and flow policies represent many answers another way."):
            loop_outro(self, 17)

    # ------------------------------------------------------------------------------------- hook
    def hook(self):
        slots = VGroup(*[Square(side_length=0.42).set_stroke(FAINT, 2) for _ in range(16)]).arrange(RIGHT, buff=0.08)
        slots.move_to([0, 0.3, 0])
        steps = VGroup(*[Square(side_length=0.42).set_stroke(LEARN_C, 3).set_fill(LEARN_C, 0.3).move_to(s)
                         for s in slots])
        one = steps[0].copy()
        one_tag = T("one action, then look again", size=30, color=MUTED).next_to(slots, UP, buff=0.5)
        chunk_tag = T("a chunk of sixteen, run without looking", size=30, color=MUTED).next_to(slots, UP, buff=0.5)
        runner = Triangle(color=EMPH).set_fill(EMPH, 1).scale(0.12).next_to(slots[0], DOWN, buff=0.15)
        question = T("Why plan sixteen steps at once?", size=40, color=LIT_C).move_to([0, -2.0, 0])
        with self.say("A robot that copies a person usually decides one step at a time.") as tr:
            self.play(FadeIn(slots), FadeIn(one), FadeIn(one_tag), run_time=0.8)
            done = VGroup()
            for k in range(1, 16):                                   # one decision per step: the action box hops on
                if tr.get_remaining_duration() < 0.6:
                    break
                ghost = one.copy().set_fill(LEARN_C, 0.1).set_stroke(opacity=0.35)
                done.add(ghost)
                self.add(ghost)
                self.play(one.animate.move_to(slots[k]), run_time=0.3)
                self.play(Indicate(one, color=LEARN_C, scale_factor=1.25), run_time=0.3)
        with self.say("The policy called ACT decides a whole stretch of motion at once, a chunk of sixteen steps, "
                      "and runs it before it looks again.") as tr:
            self.play(FadeOut(one), FadeOut(done), FadeOut(one_tag), run_time=0.6)
            cue(self, tr, "a whole stretch", lead=0.3)
            self.play(LaggedStart(*[FadeIn(s, shift=0.1 * RIGHT) for s in steps], lag_ratio=0.08), run_time=1.5)
            self.play(FadeIn(chunk_tag), FadeIn(runner), run_time=0.6)
            cue(self, tr, "and runs it")
            self.play(runner.animate.next_to(slots[-1], DOWN, buff=0.15), rate_func=linear,
                      run_time=max(1.0, tr.get_remaining_duration() - 0.1))
        with self.say("Why commit to a plan? And what happens when the demonstrations show two different ways to do "
                      "the task?") as tr:
            self.play(Write(question), run_time=1.5)
            # a stem and two branches that leave it upward and outward, then turn up, as the demonstrations do
            two_ways = VGroup(Line([0, -1.45, 0], [0, -1.05, 0]),
                              *[CubicBezier([0, -1.05, 0], [s * 0.4, -0.78, 0], [s * 0.7, -0.62, 0], [s * 0.7, -0.35, 0])
                                for s in (-1, 1)]).set_stroke(REF_C, 4)
            cue(self, tr, "two different ways", lead=0.3)
            self.play(Create(two_ways[0]), run_time=0.4)
            self.play(Create(two_ways[1]), Create(two_ways[2]), run_time=1.0)
            self.wait(max(0.1, tr.get_remaining_duration()))
        end_act(self)

    # ------------------------------------------------------------------------------------- act 1
    def two_ways(self):
        board = arena()
        demos = VGroup(*[polyline(p, REF_C, 2, 0.7) for p in DEMO_PATHS])
        stem = Brace(VGroup(Dot(at([0.42, START[1]])), Dot(at([0.42, 0.28]))), LEFT, color=MUTED)
        stem_tag = VGroup(label("shared", size=26), label("stem", size=26)).arrange(DOWN, buff=0.08, aligned_edge=RIGHT)
        stem_tag.next_to(stem, LEFT, buff=0.1)
        assert stem_tag.get_left()[0] > board[0].get_left()[0] + 0.1    # inside the square, clear of its border
        fork = Dot(at([0.5, 0.28]), radius=0.08, color=EMPH)
        fork_tag = label("fork", size=26, color=EMPH).next_to(fork, RIGHT, buff=0.25)
        demo_key = VGroup(Line(ORIGIN, 0.5 * RIGHT).set_stroke(REF_C, 3), T("demonstrations", size=28, color=MUTED))
        demo_key.arrange(RIGHT, buff=0.2).move_to([0.6, 2.4, 0], aligned_edge=LEFT)
        with self.say("Here is a small task. A point climbs from the bottom to the goal at the top, round a disc. "
                      "Half the demonstrations pass on the left, half on the right, and on the shared stem nothing "
                      "tells which way they will turn.") as tr:
            self.play(FadeIn(board), run_time=1.0)
            point = VGroup(polyline(DEMO_PATHS[0][:2], X_C, 4), Dot(at(DEMO_PATHS[0][0]), radius=0.1, color=X_C))
            self.add(point)                                           # a point climbs to the goal, round the disc
            self.play(rebuild(point, walker(DEMO_PATHS[0], X_C, 4), rate_func=linear),
                      run_time=max(1.5, until(tr, "Half the demonstrations", 0.6)))
            self.play(FadeOut(point), run_time=0.4)
            self.play(LaggedStart(*[Create(d) for d in demos[:10]], lag_ratio=0.1), FadeIn(demo_key),
                      run_time=max(1.5, until(tr, "half on the right", 0.2)))
            self.play(LaggedStart(*[Create(d) for d in demos[10:]], lag_ratio=0.1),
                      run_time=max(1.5, until(tr, "and on the shared stem", 0.2)))
            self.play(GrowFromCenter(stem), FadeIn(stem_tag), run_time=1.0)
            self.play(FadeIn(fork), FadeIn(fork_tag), Indicate(stem, color=EMPH), run_time=1.2)
            self.play(Indicate(fork, color=EMPH, scale_factor=1.6), run_time=max(0.8, tr.get_remaining_duration()))

        bc = VGroup(*[polyline(p, LEARN_C, 3) for p in BC_PATHS])
        bc_key = VGroup(Line(ORIGIN, 0.5 * RIGHT).set_stroke(LEARN_C, 4), T("one action per step", size=28))
        bc_key.arrange(RIGHT, buff=0.2).next_to(demo_key, DOWN, buff=0.35, aligned_edge=LEFT)
        bc_rate = T(f"success {words(BC_RUN['success'])}", size=34, color=LEARN_C).next_to(bc_key, DOWN, buff=0.3,
                                                                                         aligned_edge=LEFT)
        bc_walk = VGroup(polyline(BC_WALK[:2], LEARN_C, 4), Dot(at(BC_WALK[0]), radius=0.1, color=LEARN_C))
        up = Arrow(at(BC_WALK[DECIDE]), at(BC_WALK[DECIDE] + 0.6 * BC_UP), buff=0, color=LEARN_C, stroke_width=5,
                   max_tip_length_to_length_ratio=0.3)
        up_tag = VGroup(label("arrow: its prediction at the fork,", size=26, color=LEARN_C),
                        label("the average of the two sides", size=26, color=LEARN_C)).arrange(DOWN, buff=0.1,
                                                                                               aligned_edge=LEFT)
        up_tag.next_to(bc_key, DOWN, buff=0.35, aligned_edge=LEFT)
        with self.say("A policy that predicts one action at a time still gets through. At the fork it predicts the "
                      "average, straight up, but it acts again at the next step, a tiny offset tips it to one side, "
                      "and feedback carries it round.") as tr:
            self.play(demos.animate.set_stroke(opacity=0.25), FadeIn(bc_key), run_time=1.0)
            self.add(bc_walk)
            self.play(rebuild(bc_walk, walker(BC_WALK, LEARN_C, 4, (0, DECIDE)), rate_func=linear), run_time=1.8)
            cue(self, tr, "At the fork", lead=0.3)
            self.play(GrowArrow(up), FadeIn(up_tag), Indicate(fork, color=EMPH, scale_factor=1.6), run_time=1.0)
            cue(self, tr, "but it acts again")
            self.play(FadeOut(up), FadeOut(up_tag), run_time=0.4)
            self.play(rebuild(bc_walk, walker(BC_WALK, LEARN_C, 4, (DECIDE, len(BC_WALK) - 1)), rate_func=rush_into),
                      run_time=max(1.5, tr.get_remaining_duration() - 2.6))
            self.play(LaggedStart(*[Create(p) for p in bc[1:]], lag_ratio=0.1), bc_walk[1].animate.set_opacity(0),
                      run_time=1.5)
            self.play(FadeIn(bc_rate), run_time=0.8)

        plan = dotted(FIRST_PLAN, LEARN_C, radius=0.05)
        agent = Dot(at(START), radius=0.1, color=X_C)
        chunk_key = VGroup(VGroup(*[Dot(radius=0.05, color=LEARN_C) for _ in range(4)]).arrange(RIGHT, buff=0.08),
                           T("one 16-step plan", size=28))
        chunk_key.arrange(RIGHT, buff=0.2).move_to(bc_key, aligned_edge=LEFT)
        hit = crash(CHUNK_PATH[-1])
        sides = VGroup(dotted(SIDE_PLANS[-1], REF_C, radius=0.04), dotted(SIDE_PLANS[1], REF_C, radius=0.04))
        side_tags = VGroup(VGroup(*[Dot(radius=0.04, color=REF_C) for _ in range(4)]).arrange(RIGHT, buff=0.08),
                           T("the left and right plans,", size=28),
                           T("as demonstrated", size=28))
        side_tags[1].next_to(side_tags[0], RIGHT, buff=0.2)
        side_tags[2].next_to(side_tags[1], DOWN, buff=0.1, aligned_edge=LEFT)
        side_tags.next_to(chunk_key, DOWN, buff=0.35, aligned_edge=LEFT)
        inside(side_tags)
        runner = VGroup(polyline(CHUNK_PATH[:2], X_C, 4), agent)
        with self.say("Now let the same kind of network predict sixteen actions at once, trained by regression, and "
                      "run them without looking. The plan made at the start has to cover the fork. It is neither "
                      "the left plan nor the right one, but a plan between them, straight into the disc.") as tr:
            self.play(FadeOut(bc[1:]), FadeOut(bc_walk), FadeOut(bc_rate), FadeOut(bc_key), run_time=1.0)
            self.play(FadeIn(chunk_key), FadeIn(agent), run_time=0.8)
            self.play(LaggedStart(*[FadeIn(d, scale=0.5) for d in plan], lag_ratio=0.1), run_time=2.0)
            cue(self, tr, "and run them", lead=0.2)                   # the sixteen actions, one after another:
            #                      a white pulse up the plan, about two dots lit at a time: lit neighbours never merge
            self.play(LaggedStart(*[Indicate(d, color=INK, scale_factor=1.5) for d in plan], lag_ratio=0.4),
                      run_time=2.0)
            cue(self, tr, "The plan made at the start", lead=0.2)
            self.play(Indicate(fork, color=EMPH, scale_factor=1.8), Indicate(VGroup(*plan[DECIDE - 1:DECIDE + 3]),
                                                                             color=EMPH), run_time=1.5)
            cue(self, tr, "It is neither", lead=0.2)
            self.play(FadeIn(side_tags), LaggedStart(FadeIn(sides[0]), FadeIn(sides[1]), lag_ratio=0.5), run_time=1.5)
            cue(self, tr, "but a plan between them", lead=0.2)
            self.add(runner)
            self.play(rebuild(runner, walker(CHUNK_PATH, X_C, 4), rate_func=linear),
                      run_time=max(1.5, tr.get_remaining_duration() - 0.7))
            self.play(Create(hit), run_time=0.6)

        chart = self.horizon_chart()
        chart.shift(np.array([3.4, -2.6, 0]) - chart[0].get_center())       # its base line, centred under the panel
        one_side = VGroup(T("trained on one side only:", size=28, color=MUTED),
                          T(f"success {words(CHUNK_M['one_side']['success'])}", size=34, color=LEARN_C))
        one_side.arrange(DOWN, buff=0.15, aligned_edge=LEFT).move_to([0.6, 0.95, 0], aligned_edge=LEFT)
        with self.say("Trained on one side only, the same network succeeds every time. So the trouble is the two "
                      "ways, and it grows with the chunk: no collisions with one step, almost all of them with "
                      "sixteen.") as tr:
            self.play(FadeOut(sides), FadeOut(side_tags), run_time=0.4)
            self.play(FadeIn(one_side), run_time=0.8)
            cue(self, tr, "So the trouble", lead=0.2)
            self.play(demos.animate.set_stroke(opacity=0.8), run_time=0.8)          # the two ways
            self.play(demos.animate.set_stroke(opacity=0.25), run_time=0.6)
            cue(self, tr, "and it grows", lead=0.2)
            self.play(FadeIn(chart.frame), run_time=0.8)
            self.play(LaggedStart(*[GrowFromEdge(b, DOWN) for b in chart.bars], lag_ratio=0.25),
                      LaggedStart(*[FadeIn(v) for v in chart.values], lag_ratio=0.25),
                      run_time=max(2.0, tr.get_remaining_duration() - 0.1))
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
        frame = SurroundingRectangle(VGroup(enc, demo), buff=0.22, color=MUTED)
        train_only = DashedVMobject(frame.stretch_to_fit_width(frame.width - 0.1, about_edge=RIGHT), num_dashes=60)
        train_tag = label("training only", size=26).next_to(train_only, DOWN, buff=0.12)
        inside(train_only, demo, obs, out)
        prior = MathTex(r"z \sim \mathcal N(0, I)", font_size=44, color=LEARN_C).move_to([0.8, -1.7, 0])
        pull = Arrow(prior.get_top(), z.get_bottom(), buff=0.15, color=EMPH, stroke_width=3, tip_length=0.2)
        pull_tag = label("a penalty pulls the code here", size=26, color=EMPH).next_to(prior, DOWN, buff=0.25)
        z_tag = label("latent variable", size=26, color=LEARN_C).next_to(z, UP, buff=0.8)
        info = Dot(radius=0.09, color=EMPH).move_to(arrows[1].get_start())
        with self.say("ACT fixes this with a latent variable. During training, an encoder reads the demonstrated "
                      "chunk, so it knows which way the demonstrator went, and writes that into a small code, z. The "
                      "decoder predicts the chunk from the observation and z.") as tr:
            self.play(Write(z), FadeIn(z_tag), run_time=1.0)
            cue(self, tr, "During training", lead=0.2)
            self.play(FadeIn(demo), FadeIn(obs), run_time=0.8)
            self.play(GrowArrow(arrows[0]), GrowArrow(arrows[1]), FadeIn(enc), Create(train_only), FadeIn(train_tag),
                      run_time=1.4)
            cue(self, tr, "so it knows which way", lead=0.2)
            self.play(FadeIn(info, scale=0.5), run_time=0.3)
            self.play(MoveAlongPath(info, Line(arrows[1].get_start(), arrows[1].get_end())),
                      Indicate(demo, color=EMPH, scale_factor=1.0), run_time=1.4)   # colour only: it stays in its frame
            self.play(Indicate(enc, color=EMPH, scale_factor=1.1), run_time=0.8)
            cue(self, tr, "and writes that", lead=0.2)
            self.play(GrowArrow(arrows[2]), FadeOut(z_tag), run_time=0.8)
            self.play(MoveAlongPath(info, Line(arrows[2].get_start(), arrows[2].get_end())), run_time=0.9)
            self.play(FadeOut(info, scale=0.5), Indicate(z, color=EMPH), run_time=0.8)
            cue(self, tr, "decoder predicts", lead=0.6)
            self.play(GrowArrow(arrows[3]), FadeIn(dec), FadeIn(obs2), GrowArrow(arrows[5]), run_time=1.3)
            self.play(GrowArrow(arrows[4]), FadeIn(out), run_time=1.0)
            self.wait(max(0.1, tr.get_remaining_duration()))
        with self.say("A penalty pulls the code towards a standard normal distribution, so that at test time, with "
                      "no demonstration to read, z can be drawn from it.") as tr:
            self.play(FadeIn(prior), GrowArrow(pull), FadeIn(pull_tag), run_time=1.5)
            self.play(Indicate(prior, color=EMPH), run_time=max(0.8, until(tr, "so that at test time", 0.2)))
            self.play(VGroup(train_only, train_tag, enc, demo, obs, arrows[0], arrows[1]).animate.fade(0.7),
                      run_time=1.2)
            cue(self, tr, "can be drawn", lead=0.4)
            draw = Dot(radius=0.09, color=EMPH).move_to(pull.get_start())
            self.play(FadeIn(draw, scale=0.5), run_time=0.3)
            self.play(MoveAlongPath(draw, Line(pull.get_start(), pull.get_end())), run_time=0.9)
            self.play(FadeOut(draw, scale=0.5), Indicate(z, color=EMPH), run_time=0.8)
            self.wait(max(0.1, tr.get_remaining_duration()))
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

        def view_at(s):
            """The decoded plan for z = s u (the nearest swept s), its end, and the marker on the line."""
            k = int(np.argmin(np.abs(SWEEP_S - s)))
            path, hit = SWEEP[k]
            end = Dot(at(path[-1]), radius=0.12 if hit else 0.09, color=EMPH if hit else LEARN_C)
            marker = Triangle(color=EMPH).set_fill(EMPH, 1).scale(0.14).rotate(PI).move_to(line.n2p(SWEEP_S[k]) + 0.95 * UP)
            return VGroup(polyline(path, LEARN_C, 4), end, marker)

        def sweep_view(alpha):
            return view_at(SWEEP_S[0] + alpha * (SWEEP_S[-1] - SWEEP_S[0]))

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
        zero_path = SWEEP[40][0]
        zero_walk = VGroup(polyline(zero_path[:2], X_C, 4), Dot(at(zero_path[0]), radius=0.1, color=X_C))
        with self.say("The paper sets z to zero at test time, which suits demonstrations that vary around one way of "
                      "doing a task. At a fork, zero is the boundary, and here it succeeds in only about three runs "
                      "out of five. Drawing a fresh z for every chunk picks a side each time, and succeeds in "
                      "ninety-five runs out of a hundred.") as tr:
            self.add(zero_walk)                                       # the point runs the z = 0 plan into the disc
            self.play(rebuild(zero_walk, walker(zero_path, X_C, 4), rate_func=linear),   # spans the clause on z = 0
                      run_time=max(2.5, until(tr, "At a fork", lead=1.4)))
            self.play(Create(stuck), run_time=0.6)
            cue(self, tr, "At a fork", lead=0.2)
            self.play(Indicate(view[2], color=EMPH, scale_factor=1.6), Indicate(stuck, color=EMPH), run_time=1.2)
            cue(self, tr, "and here it succeeds", lead=0.2)
            self.play(FadeIn(rows_tag), FadeIn(rows[0]), run_time=1.0)
            cue(self, tr, "Drawing a fresh", lead=0.2)
            self.play(FadeOut(stuck), FadeOut(zero_walk), run_time=0.5)
            for s in DRAWS:                                           # a draw from the prior: a jump, not a slide
                view.become(view_at(s))
                self.play(Indicate(view[2], color=EMPH, scale_factor=1.5), run_time=0.7)
            cue(self, tr, "and succeeds in", lead=0.2)
            self.play(FadeIn(rows[1]), run_time=1.0)
            self.wait(max(0.1, tr.get_remaining_duration()))

        k_left, k_right = (int(np.argmin(np.abs(SWEEP_S - s))) for s in (S_LEFT, S_RIGHT))
        small = VGroup(*[polyline(SWEEP[k][0], LEARN_C, 3, 0.8) for k in (k_left, 40, k_right)])
        small_ends = VGroup(*[Dot(at(SWEEP[k][0][-1]), radius=0.09, color=LEARN_C) for k in (k_left, 40, k_right)])
        ten_ends = VGroup(*[Dot(at(e), radius=0.09, color=EMPH) for e in ENDS["ten"]])
        small_tag = VGroup(T("weight 0.01: plans for a left code,", size=28, color=MUTED),
                           T("for zero and for a right code", size=28, color=MUTED)).arrange(DOWN, buff=0.12)
        small_tag.move_to([3.4, 2.0, 0])
        beta = VGroup(T("with the paper's weight, 10:", size=28, color=MUTED),
                      T(f"gap between the sides {ACT_M['collapsed']['posterior']['gap']:.3f}", size=28, color=MUTED),
                      T("every code's plan ends in the disc", size=28, color=MUTED),
                      T(f"collisions {words(ACT_M['collapsed']['collision'])}", size=34, color=EMPH))
        beta.arrange(DOWN, buff=0.15).move_to([3.4, 0.0, 0])
        # the plain regressor's plan from the start (act 1), which runs into the disc next to where these plans end
        assert np.linalg.norm(CHUNK_PATH[-1] - ENDS["ten"][1]) < 0.05
        regressor = VGroup(polyline(CHUNK_PATH[:2], X_C, 4), Dot(at(CHUNK_PATH[0]), radius=0.1, color=X_C))
        regressor_key = VGroup(Line(ORIGIN, 0.5 * RIGHT).set_stroke(X_C, 4),
                               T("the plain regressor's plan", size=28, color=MUTED)).arrange(RIGHT, buff=0.2)
        regressor_key.next_to(beta, DOWN, buff=0.45)
        with self.say("The weight of that penalty matters too. With the paper's weight of ten, the code carries "
                      "nothing, and ACT collides like the plain regressor.") as tr:
            self.play(FadeOut(VGroup(view, codes, line, line_tag, left_tag, right_tag, sides_tag, rows, rows_tag)),
                      run_time=0.6)
            self.play(Create(small), FadeIn(small_ends), FadeIn(small_tag), run_time=1.2)
            cue(self, tr, "With the paper", lead=0.2)
            self.play(FadeIn(beta[:2]), small.animate.set_stroke(opacity=0.15), small_tag.animate.set_opacity(0.4),
                      run_time=0.8)
            self.play(Transform(small_ends, ten_ends), FadeIn(beta[2]), run_time=1.5)
            cue(self, tr, "collides like", lead=0.2)
            self.play(Create(crash(ENDS["ten"][1])), FadeIn(beta[3]), run_time=0.8)
            self.add(regressor)                                       # the regressor's plan runs into the disc too
            self.play(FadeIn(regressor_key), rebuild(regressor, walker(CHUNK_PATH, X_C, 4), rate_func=linear),
                      run_time=max(1.2, tr.get_remaining_duration() - 0.1))
        self.wait(1.0)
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
        rates = VGroup(*[VGroup(T(name, size=28, color=MUTED), T(words(v), size=40, color=LEARN_C)).arrange(RIGHT, buff=0.4)
                         for name, v in (("new z per plan, to the end:", ACT_M["success"]),
                                         ("new z per plan, averaged:", ACT_M["ensemble"]["success"]),
                                         ("z held per episode, averaged:", HELD["success"]))])
        rates.arrange(DOWN, buff=0.35, aligned_edge=RIGHT)
        rates.move_to([3.45, 0.9, 0])
        assert rates.get_right()[0] <= 6.6 and rates.get_left()[0] > -0.5   # inside the safe area, clear of the arena
        rates_tag = label("ACT: success, 100 episodes", size=26).next_to(rates, UP, buff=0.35)
        plans_tag = VGroup(Line(ORIGIN, 0.5 * RIGHT).set_stroke(LEARN_C, 3),
                           label(f"the {len(AT9)} plans that cover step 9", size=26, color=LEARN_C),
                           Line(ORIGIN, 0.5 * RIGHT).set_stroke(X_C, 5), label("executed", size=26, color=X_C))
        plans_tag[1].next_to(plans_tag[0], RIGHT, buff=0.2)
        plans_tag[2].next_to(plans_tag[0], DOWN, buff=0.35)
        plans_tag[3].next_to(plans_tag[2], RIGHT, buff=0.2)
        held_tag = plans_tag.copy()                                  # the same key for the held z, its own words
        held_tag[1].become(label(f"z held: the {len(HELD_AT9)} plans at step 9 agree", size=26, color=LEARN_C)
                           .next_to(held_tag[0], RIGHT, buff=0.2))
        held_tag.move_to([3.4, -1.7, 0])                             # the longer key centred under the rates,
        plans_tag.shift(held_tag[0].get_center() - plans_tag[0].get_center())   # the other on the same key lines
        inside(plans_tag, held_tag)
        assert plans_tag.get_left()[0] > -0.5                        # clear of the arena
        with self.say("With a fresh z at every step, those plans disagree. Some go left, some go right, and their "
                      "average goes straight up again. Success falls from ninety-five in a hundred to "
                      "twenty-nine.") as tr:
            self.play(FadeIn(board), run_time=0.8)
            self.play(LaggedStart(*[Create(p) for p in plans], lag_ratio=0.15), FadeIn(plans_tag), run_time=2.5)
            cue(self, tr, "and their average", lead=0.2)
            self.play(Create(walked), run_time=2.0)
            self.play(Create(hit), run_time=0.6)
            cue(self, tr, "Success falls", lead=0.2)
            self.play(FadeIn(rates_tag), FadeIn(rates[0]), run_time=1.0)
            self.play(FadeIn(rates[1]), run_time=max(0.8, tr.get_remaining_duration() - 0.1))
        held_plans = VGroup(*[polyline(np.vstack([HELD_PATH[m], q]), LEARN_C, 2, 0.8) for m, q in HELD_AT9])
        held_walk = VGroup(polyline(HELD_PATH[:2], X_C, 5), Dot(at(HELD_PATH[0]), radius=0.1, color=X_C))
        with self.say("Hold one z for the whole episode instead, and the plans agree: ensembling succeeds again, "
                      "ninety-three times in a hundred.") as tr:
            self.play(FadeOut(plans), FadeOut(walked), FadeOut(hit), FadeOut(plans_tag), run_time=0.6)
            self.play(LaggedStart(*[Create(p) for p in held_plans], lag_ratio=0.15), FadeIn(held_tag), run_time=1.6)
            self.add(held_walk)
            self.play(rebuild(held_walk, walker(HELD_PATH, X_C, 5), rate_func=linear),
                      run_time=max(1.5, tr.get_remaining_duration() - 1.2))
            self.play(FadeIn(rates[2]), run_time=1.0)
        self.wait(1.0)
        end_act(self)

    # ------------------------------------------------------------------------------------- act 4
    def play_frames(self, frames, where, total, trace=None):
        """Show `frames` (images) one after another at `where`, over `total` seconds; `trace` = (mob, build) is
        redrawn alongside, build(x) for x frames shown so far.  Returns the image left on screen."""
        imgs = [ImageMobject(f).set_height(4.4).move_to(where) for f in frames]
        dt = total / max(1, len(imgs) - 1)
        current = imgs[0]
        self.add(current)
        for k, im in enumerate(imgs[1:], 1):
            self.remove(current)
            self.add(im)
            current = im
            if trace is not None:
                self.play(rebuild(trace[0], lambda a, k=k: trace[1](k - 1 + a), rate_func=linear), run_time=dt)
            else:
                self.wait(dt)
        return current

    def pick_place(self):
        left, right = np.array([-3.3, -0.1, 0]), np.array([3.3, -0.1, 0])
        bc_name = T("cloning (Part 16)", size=28, color=MUTED).move_to(left + 2.55 * DOWN)
        task = T(f"in the observation: {TASK_WORDS}", size=26, color=MUTED).move_to([0, -3.15, 0])
        fit(task, 12.6)
        # the hand's height over the episode: steps 0..200 across, 0..10 cm above the table up; the cube (4 cm) a band
        # on the table, the teacher's closing height a dashed line
        x0, x1, y0, y1, top = 0.4, 6.2, -2.2, 1.0, 10.0
        steps = len(HAND_BC) - 1

        def gx(t):
            return x0 + (x1 - x0) * t / steps

        def gy(h):
            return y0 + (y1 - y0) * h / top

        cube = Rectangle(width=x1 - x0, height=gy(100 * CUBE_SIZE) - y0).set_stroke(width=0).set_fill(LINK_C, 0.25)
        cube.move_to([x0, y0, 0], aligned_edge=DL)
        cube_tag = label("the cube", size=26, color=LINK_C).move_to([x1 - 0.15, y0 + 0.25, 0], aligned_edge=RIGHT)
        y_ticks = VGroup(*[T(str(v), size=26, color=MUTED).next_to([x0, gy(v), 0], LEFT, buff=0.15) for v in (0, 4, 8)])
        frame = VGroup(cube, Line([x0, y0, 0], [x1, y0, 0]).set_stroke(MUTED, 2),
                       Line([x0, y0, 0], [x0, y1, 0]).set_stroke(MUTED, 2), cube_tag, y_ticks,
                       label("cm", size=26).next_to([x0, y1, 0], LEFT, buff=0.15),       # the ticks' unit, on top
                       label("0", size=26).next_to([x0, y0, 0], DOWN, buff=0.15),
                       label(f"{steps} steps", size=26).next_to([x1, y0, 0], DOWN, buff=0.15).align_to([x1, 0, 0], RIGHT),
                       T("cloning: the hand's height", size=28, color=MUTED).move_to([(x0 + x1) / 2, y1 + 0.55, 0]))
        closes = DashedLine([x0, gy(TEACHER_CLOSES), 0], [x1, gy(TEACHER_CLOSES), 0], color=REF_C, stroke_width=2.5,
                            dash_length=0.1)
        closes_tag = label("the teacher closes here", size=26, color=REF_C)
        closes_tag.next_to([x0 + 0.25, gy(TEACHER_CLOSES), 0], DOWN, buff=0.12, aligned_edge=LEFT)
        stops_tag = label("it stops here, fingers open", size=26, color=LEARN_C)
        stops_tag.move_to([x1 - 0.1, gy(100 * CUBE_SIZE) + 0.12, 0], aligned_edge=DR)
        # the trace enters the chart through its top edge: from the crossing of `top` on
        t_in = int(np.argmax(HAND_BC <= top))
        assert 0 < t_in < T_STILL and HAND_BC[t_in:].max() <= top
        h_a, h_b = HAND_BC[t_in - 1], HAND_BC[t_in]
        entry = [gx(t_in - 1 + (h_a - top) / (h_a - h_b)), y1, 0]
        assert closes_tag.get_top()[1] < closes.get_y() - 0.08 and closes_tag.get_bottom()[1] > y0 + 0.08
        assert closes_tag.get_right()[0] < cube_tag.get_left()[0] - 0.3      # the two tags apart on the table
        assert stops_tag.get_bottom()[1] > gy(HAND_BC[T_STILL:].max()) + 0.2  # clear above the stopped hand
        assert stops_tag.get_left()[0] > gx(T_STILL) + 0.3 and stops_tag.get_right()[0] < x1   # over its flat stretch
        assert gy(HAND_BC[-1]) - closes.get_y() > 0.25                       # the gap is visible
        inside(frame, closes_tag, stops_tag)

        def height_trace(n):
            """The hand's height for steps 0..n, from where it comes into the chart (hidden before that)."""
            n = int(np.clip(round(n), 1, steps))
            pts = [entry] + [[gx(t), gy(HAND_BC[t]), 0] for t in range(t_in, n + 1)] if n >= t_in else [entry, entry]
            return VMobject().set_points_as_corners(pts).set_stroke(LEARN_C, 4, opacity=1.0 if n >= t_in else 0.0)

        trace = height_trace(0)
        # the episode as a film (a frame every 8 steps) and its height trace, played together on one group
        rgba = [np.dstack([f, np.full(f.shape[:2], 255, np.uint8)]) for f in FRAMES_BC]
        film = ImageMobject(rgba[0]).set_height(4.4).move_to(left)
        assert frame.get_left()[0] > film.get_right()[0] + 0.5       # the chart's ticks clear of the picture
        shown = [0]                                                   # the step on screen

        def show(step):
            k = min(len(rgba) - 1, int(step / 8 + 0.5))
            film.pixel_array = rgba[k]
            film.orig_alpha_pixel_array = rgba[k][:, :, 3].copy()
            trace.become(height_trace(step))

        def play_to(n, run_time, *also):
            """Play the episode on to step n over run_time (film and trace), with the animations `also`."""
            a, b = shown[0], n
            self.play(UpdateFromAlphaFunc(Group(film, trace), lambda g, u: show(a + u * (b - a))), *also,
                      rate_func=linear, run_time=run_time)
            shown[0] = n

        with self.say("Back to the arm. On pick and place, the observation names the cube and the zone, so there is "
                      "no hidden fork. Part sixteen's cloned policy fails mostly by stalling: the hand stops over the "
                      "cube, its open fingers already around it, about a centimetre above where the teacher closes "
                      "them.") as tr:
            self.play(FadeIn(film), FadeIn(bc_name), run_time=1.0)
            cue(self, tr, "the observation names", lead=0.2)
            self.play(FadeIn(task, shift=0.1 * UP), run_time=0.8)
            self.play(Indicate(task, color=EMPH, scale_factor=1.05), run_time=1.0)
            cue(self, tr, "cloned policy fails", lead=0.6)
            self.play(FadeIn(frame), run_time=0.6)
            self.add(trace)
            # the whole episode at one pace to the end of the line: the hand comes down and stops ("the hand
            # stops"), its tag; then the teacher's closing height under it ("about a centimetre above")
            pace = steps / max(4.0, tr.get_remaining_duration() - 0.1)
            for phrase, also in (("the hand stops", (FadeIn(stops_tag),)),
                                 ("about a centimetre", (Create(closes), FadeIn(closes_tag)))):
                d = max(0.3, until(tr, phrase, 0.2))
                play_to(min(steps, shown[0] + pace * d), d)
                play_to(min(steps, shown[0] + pace * 1.0), 1.0, *also)
            play_to(steps, max(0.5, tr.get_remaining_duration() - 0.1))
            bc_img = film

        # Part 16's evidence: its hybrid test (stored in pick_bc_300.pt)
        rows = [("cloning alone", PBC_M["success"]), ("teacher decides the grip", PBC_M["expert_grip"]["success"]),
                ("teacher moves the hand", PBC_M["expert_motion"]["success"])]
        hybrid = VGroup(*[VGroup(T(n, size=28, color=MUTED), T(words(v), size=34, color=LEARN_C if i == 0 else INK))
                          for i, (n, v) in enumerate(rows)])
        for i, r in enumerate(hybrid):
            r[0].move_to([4.3, 0.9 - 0.8 * i, 0], aligned_edge=RIGHT)
            r[1].move_to([4.65, 0.9 - 0.8 * i, 0], aligned_edge=LEFT)
        hybrid_head = label("Part 16, success on 100 new layouts", size=26).move_to([hybrid.get_x(), 1.8, 0])
        hybrid_box = SurroundingRectangle(hybrid[2], color=EMPH, buff=0.15, stroke_width=3)
        verdict = T("the fault is in the motion", size=30, color=EMPH).move_to([hybrid.get_x(), -1.6, 0])
        inside(hybrid, hybrid_head, hybrid_box, verdict)
        assert hybrid.get_left()[0] > bc_img.get_right()[0] + 0.5              # clear of the cloning's picture
        with self.say("Part sixteen found the fault in the motion, not the grip: when the teacher decides the grip, "
                      "success does not improve; when the teacher moves the hand, it succeeds every time.") as tr:
            self.play(FadeOut(VGroup(frame, trace, closes, closes_tag, stops_tag, task)), run_time=0.6)
            self.play(FadeIn(hybrid_head), FadeIn(hybrid[0]), FadeIn(verdict, shift=0.1 * UP), run_time=1.0)
            cue(self, tr, "when the teacher decides", lead=0.2)
            self.play(FadeIn(hybrid[1], shift=0.1 * DOWN), run_time=0.8)
            cue(self, tr, "when the teacher moves", lead=0.2)
            self.play(FadeIn(hybrid[2], shift=0.1 * DOWN), run_time=0.8)
            self.play(Create(hybrid_box), run_time=max(0.8, tr.get_remaining_duration() - 0.1))

        chart = self.stall_chart().move_to([0, 0.2, 0])
        assert chart.get_left()[0] >= -6.6 and chart.get_right()[0] <= 6.6        # inside the safe area
        act_name = T("ACT, 8 of 16", size=28, color=MUTED).move_to(right + 2.55 * DOWN)
        with self.say("ACT, on the same demonstrations, never stalls. Neither does a plain chunk regressor that "
                      "executes eight steps of each plan, while the same regressor planning a new chunk at every "
                      "step stalls in nearly every episode. Executing a plan is what cures the stall.") as tr:
            self.play(FadeOut(VGroup(hybrid_head, hybrid, hybrid_box, verdict)), FadeIn(act_name), run_time=0.6)
            act_img = self.play_frames(FRAMES_ACT, right, 3.0)
            self.wait(0.4)
            self.play(FadeOut(bc_img), FadeOut(act_img), FadeOut(bc_name), FadeOut(act_name), run_time=0.5)
            self.play(FadeIn(chart.frame), GrowFromEdge(chart.bars[0], DOWN), FadeIn(chart.values[0]),
                      GrowFromEdge(chart.bars[1], DOWN), FadeIn(chart.values[1]), run_time=1.0)
            cue(self, tr, "Neither does", lead=0.2)
            self.play(GrowFromEdge(chart.bars[2], DOWN), FadeIn(chart.values[2]), Indicate(chart.names[2], color=EMPH),
                      run_time=1.2)
            cue(self, tr, "while the same", lead=0.2)
            self.play(Indicate(chart.names[3], color=EMPH), run_time=1.0)
            self.play(GrowFromEdge(chart.bars[3], DOWN), FadeIn(chart.values[3]), rate_func=linear,
                      run_time=max(1.5, until(tr, "Executing a plan", 0.2)))
            cue(self, tr, "Executing a plan", lead=0.2)
            self.play(Indicate(VGroup(chart.bars[1], chart.bars[2], chart.values[1], chart.values[2]), color=EMPH),
                      run_time=1.2)
            self.wait(max(0.1, tr.get_remaining_duration()))
        end_act(self)

        rows = [("cloning", PBC_M["success"]), ("ACT", PICK_M["success"]),
                ("ACT, latent collapsed", PICK_M["collapsed"]["execute_8"]["success"])]
        table = VGroup(*[VGroup(T(n, size=32, color=MUTED), T(words(v), size=40, color=LEARN_C)).arrange(RIGHT, buff=0.5)
                         for n, v in rows])
        spreads = VGroup(label(f"eight training seeds: {words(min(BC8['success']))} to {words(max(BC8['success']))}",
                               size=26),
                         label(f"three training seeds: {words(min(COLLAPSED8))} to {words(max(COLLAPSED8))}", size=26))
        blocks = VGroup(VGroup(table[0], spreads[0]).arrange(DOWN, buff=0.12, aligned_edge=RIGHT), VGroup(table[1]),
                        VGroup(table[2], spreads[1]).arrange(DOWN, buff=0.12, aligned_edge=RIGHT))
        blocks.arrange(DOWN, buff=0.4, aligned_edge=RIGHT).move_to([-3.5, 0.2, 0])   # a row, and its seeds under it
        assert blocks.get_left()[0] >= -6.6 and blocks.get_right()[0] < 0.4
        table_tag = label("success, 100 held-out layouts", size=26).next_to(table, UP, buff=0.35)
        terms = VGroup(T(f"{PARAMS_RATIO:.1f} times the parameters", size=28),
                       T(f"{TRAIN_ARITH:.0f} times the arithmetic of training", size=28),
                       T(f"{PICK_M['gradient_steps'] / PBC_M['gradient_steps']:.1f} times the gradient steps", size=28),
                       T(f"action change per step {PICK_M['action_change']:.2f},", size=28),
                       T(f"cloning's {min(BC_CHANGE):.2f} to {max(BC_CHANGE):.2f} on three seeds", size=28))
        terms.arrange(DOWN, buff=0.28, aligned_edge=LEFT).move_to([3.4, 0.0, 0])   # full size: 28, never shrunk
        inside(terms)
        assert terms.get_left()[0] > blocks.get_right()[0] + 0.5                   # clear of the table
        terms_tag = label("ACT against cloning", size=26).next_to(terms, UP, buff=0.35)
        terms_tag.align_to(table_tag, UP)
        with self.say("And the latent is not what helps here: with the paper's weight, the collapsed ACT does at "
                      "least as well. ACT also succeeds more often than cloning usually does, but it is a bigger "
                      "network, trained for longer, and its motion is jerkier.") as tr:
            self.play(FadeIn(table_tag), FadeIn(table[1]), run_time=1.0)
            cue(self, tr, "the collapsed", lead=0.2)
            self.play(FadeIn(table[2], shift=0.1 * UP), FadeIn(spreads[1], shift=0.1 * UP), run_time=0.8)
            self.play(Indicate(table[2][1], color=EMPH), run_time=1.0)
            cue(self, tr, "succeeds more often than cloning", lead=0.2)
            self.play(FadeIn(table[0], shift=0.1 * UP), FadeIn(spreads[0], shift=0.1 * UP), run_time=0.8)
            cue(self, tr, "a bigger network", lead=0.2)
            self.play(FadeIn(terms_tag), FadeIn(terms[0]), run_time=0.7)
            cue(self, tr, "trained for longer", lead=0.2)
            self.play(FadeIn(terms[1]), FadeIn(terms[2]), run_time=0.7)
            cue(self, tr, "its motion is jerkier", lead=0.2)
            self.play(FadeIn(terms[3]), FadeIn(terms[4]), run_time=0.7)
            self.wait(max(0.1, tr.get_remaining_duration()))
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
            parts = name.split("\n")
            if m is PBC_M:                                            # cloning: its eight training seeds
                parts += ["eight seeds:", f"{words(min(BC8['stalled']))} to {words(max(BC8['stalled']))}"]
            names.add(VGroup(*[T(part, size=26, color=MUTED) for part in parts]).arrange(DOWN, buff=0.1)
                      .move_to([x, -0.55, 0], aligned_edge=UP).shift(0.3 * UP))
            values.add(T(words(v), size=30).move_to([x, hmax * v + 0.3, 0]))
        title = T("share of episodes that stall", size=30, color=MUTED).move_to([base.get_center()[0], hmax + 0.9, 0])
        g = VGroup(base, names, title, bars, values)
        g.frame, g.bars, g.names, g.values = VGroup(base, names, title), bars, names, values
        return g
