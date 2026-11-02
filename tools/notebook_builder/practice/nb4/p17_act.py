"""Practice · Part 17 · Action chunking and ACT: five tasks on the two-way reaching task, from checking a plan before it
runs to a conditional VAE that picks a side."""
from common import md, code, practice_cells

PART = 17
CELLS = []

CELLS.append(md(r"""
---
# Part 17 · Action chunking and ACT

**What Part 17 taught** (`04_learning_to_act.ipynb`, Part 17): a chunk policy predicts the next $H$ actions at
once. On the reaching task (a point at the bottom of the unit square must reach the goal at the top without touching
the disc in the middle; its observation is $[x, y, x_\text{goal}, y_\text{goal}]$, its action a velocity, clipped to
length 1 and held for 0.05 s) the 200 demonstrations share a stem and fork late, half round each side. A chunk
predicted by regression is a plan *between* the two ways, straight into the disc. **ACT** makes the chunk predictor
the decoder of a conditional VAE: an encoder that sees the demonstrated chunk puts the side into a latent $z$, the KL
weight $\beta$ decides whether $z$ carries anything, and at test time $z$ is drawn from the prior. Chunks are executed
open loop (plan, run all $H$), receding (run the first $e$, plan again) or by **temporal ensembling** (plan every
step, act on the mean of every live plan's action for now, plan $i$ counted from the oldest weighing
$e^{-k i}$), which ruins ACT with a fresh $z$ per plan, since it averages plans from different sides. 17.7: a
plan computed while the old one runs arrives late, and its first actions are for moments already past.

The cell below loads the demonstrations, the shipped ACT (`reach_act.pt`) and Part 17's tools: `rollout(policy,
episodes, seed)` runs a policy (a function of one observation, with an optional `reset()`) on the reaching task and
returns its success, collision and the side of every episode; `ChunkExecutor` runs a chunk policy one step at a time.
"""))

CELLS.append(code(r"""
import time
from r101.learn import hub
from r101.envs.reach2d import Reach2D, rollout, START, GOAL, OBSTACLE, GOAL_TOL, collect_reach_demos
from r101.learn.act import load_act, act_chunk_fn, ChunkExecutor, make_chunks
torch.set_num_threads(2)
REACH_DEMOS = hub.load_demos("reach_demos.npz")[0]                  # obs, action, episode, side: 200 episodes
ACT_MODEL, ACT_NORMS = load_act(hub.require("reach_act.pt"), "cpu")[:2]
print(f"{len(REACH_DEMOS['action'])} demonstrated steps in {len(REACH_DEMOS['side'])} episodes; ACT loaded "
      f"({sum(p.numel() for p in ACT_MODEL.parameters()):,} parameters, horizon {ACT_MODEL.horizon})")
"""))

# ------------------------------------------------------------------------------------------------------ P17.1
CELLS += practice_cells("P17.1", "Check a plan before you run it", 1, "implement",
    r"""
A chunk policy hands you a whole plan before a single action of it runs, so you can check it first: does it hit
the disc, or leave the square? Write `plans_collide(start, plans)`, which judges many plans at once exactly as
`Reach2D.step` judges each step.

* **Receives** `start`, the point's position $(2,)$, and `plans`, an array $(B, H, 2)$ of $B$ plans of $H$
  velocity actions each.
* **Returns** a boolean array $(B,)$: `True` for a plan that, run from `start` to its end, touches the disc
  `OBSTACLE` = (centre x, centre y, radius) or leaves the square $[0, 1]^2$ at some step.

As in `Reach2D.step`: an action longer than 1 is shortened to length 1 (its direction kept), the point moves by
0.05 times the action, the step collides if the new position lies outside the square or if the **segment** of the
step passes closer than the radius to the disc's centre. The tests compare with `Reach2D` itself, including a step
that grazes the disc between two points outside it, and time 20,000 plans of 16 steps: under a second, so no Python
loop over the plans.
""",
    r"""
def plans_collide(start, plans):
    # YOUR CODE HERE: return a boolean array (B,)
    raise NotImplementedError
""",
    r"""
def _tests(fn):
    def judge(start, plan):                         # Reach2D itself, one plan at a time
        env = Reach2D()
        env.reset(start=start)
        for a in plan:
            if env.step(a)[3]["collided"]:
                return True
        return False

    rng = np.random.default_rng(0)
    start = np.array(START)
    plans = rng.normal(0, 0.6, (300, 16, 2)) + np.array([0.0, 0.5])
    plans[:40] *= 3.0                                                     # some actions far longer than 1
    before = plans.copy()
    got = fn(start, plans)
    assert got is not None, "return one boolean per plan"
    got = np.asarray(got)
    assert np.array_equal(plans, before), "the plans were changed in place"
    assert got.shape == (300,) and got.dtype == bool, f"a boolean array (300,), got {got.shape} {got.dtype}"
    want = np.array([judge(start, p) for p in plans])
    assert want.any() and not want.all(), "test data: both kinds of plan expected (please report this)"
    wrong = np.flatnonzero(got != want)
    if len(wrong):
        k = wrong[0]
        clipped_note = " (its actions are longer than 1: does your plan shorten them?)" if k < 40 else ""
        raise AssertionError(f"plan {k}: Reach2D says {'collides' if want[k] else 'clear'}, you said "
                             f"{'collides' if got[k] else 'clear'}{clipped_note}; {len(wrong)} plans differ")
    centre, radius = OBSTACLE[:2], OBSTACLE[2]
    graze_start = centre + np.array([-0.025, -(radius - 0.001)])   # ends 0.141 from the centre, the middle 0.139
    graze = np.array([[[1.0, 0.0]] * 4])
    assert judge(graze_start, graze[0]), "test data: the grazing step should collide (please report this)"
    assert bool(np.asarray(fn(graze_start, graze))[0]), (
        "a step whose two ends lie outside the disc but whose segment passes 1 mm inside it collides: test the "
        "segment, not only the points")
    edge = np.array([[[0.0, -1.0]] * 3])                                   # down and out through the bottom
    assert bool(np.asarray(fn(np.array([0.5, 0.06]), edge))[0]) == judge(np.array([0.5, 0.06]), edge[0]), (
        "a plan that leaves the square through its bottom edge collides")
    many = rng.normal(0, 0.6, (20_000, 16, 2)) + np.array([0.0, 0.5])
    t0 = time.perf_counter()
    out = np.asarray(fn(start, many))
    seconds = time.perf_counter() - t0
    assert seconds < 1.0, f"20,000 plans took {seconds:.1f} s: work on all plans at once, step by step"
    sample = rng.choice(20_000, 100, replace=False)
    assert np.array_equal(out[sample], [judge(start, many[i]) for i in sample]), "wrong on some of the 20,000 plans"
""",
    [r"""Run all $B$ plans together, one step at a time: positions $(B, 2)$, each step a vector operation. What does
each step need: the old position, the new one, and a distance from a point to a segment.""",
     r"""Shorten each action: `a / np.maximum(1, |a|)`. The step from `p` to `q` collides if `q` leaves $[0, 1]^2$ or
if the distance from the disc's centre `c` to the segment is below the radius: with `d = q - p`,
`s = clip(((c - p)·d) / (d·d), 0, 1)` and the distance `|p + s d - c|` (careful when `d` is zero). A plan collides
if any of its steps does.""",
     r"""`p = np.broadcast_to(start, (B, 2)).copy(); hit = zeros(B, bool)`; for each step `j`: `a = plans[:, j]`;
`a = a / np.maximum(1, norm(a))[:, None]`; `q = p + 0.05 * a`; `outside = (q < 0).any(1) | (q > 1).any(1)`; the
segment distance as above; `hit |= outside | (dist < radius)`; `p = q`."""],
    r"""
def plans_collide(start, plans):
    plans = np.asarray(plans, dtype=float)
    c, r = OBSTACLE[:2], OBSTACLE[2]                       # the disc's centre and radius
    p, hit = np.broadcast_to(np.asarray(start, dtype=float), (len(plans), 2)).copy(), np.zeros(len(plans), bool)
    for j in range(plans.shape[1]):                     # all plans together, one step at a time
        a = plans[:, j] / np.maximum(1.0, np.linalg.norm(plans[:, j], axis=1))[:, None]   # length at most 1
        q = p + 0.05 * a
        d = q - p
        dd = (d * d).sum(1)
        s = np.clip(((c - p) * d).sum(1) / np.where(dd > 0, dd, 1.0), 0.0, 1.0)
        dist = np.linalg.norm(p + s[:, None] * d - c, axis=1)        # the segment's closest approach to the centre
        hit |= (q < 0).any(1) | (q > 1).any(1) | (dist < r)
        p = q
    return hit
""", "plans_collide")

# ------------------------------------------------------------------------------------------------------ P17.2
CELLS += practice_cells("P17.2", "A plan that arrives late", 2, "implement",
    r"""
17.7 drew it: a large network needs several control steps to make a plan, so the robot keeps executing the old plan
while the new one is computed, and the new plan, made from an observation that is a few steps old by the time it is
ready, starts with actions for moments that have already passed. Write `latency_executor(chunk_fn, execute,
latency)`, which runs a chunk policy that way. With $e$ = `execute` and $L$ = `latency`:

* a plan is **requested** at steps $0, e, 2e, \dots$ of an episode: `chunk_fn` is called with that step's
  observation and returns an array $(H, a)$;
* a plan requested at step $s$ becomes **usable** at step $s + L$; from then until the next plan becomes usable, the
  action at step $t$ is that plan's entry $t - s$ (its first $L$ entries, for the steps that passed while it was
  computed, are skipped);
* before the episode's first plan is usable ($t < L$) the robot holds still: the action is zeros.

It returns an object with `reset()`, which starts a new episode (no plan, step 0), and a call `executor(obs)` that
returns the action $(a,)$ of the current step and moves on to the next. Assume $0 \le L < e$ and $e + L \le H$. The
tests check the timing exactly with made-up plans, then run the shipped ACT with $e = 8$ and $L = 4$ on the reaching
task. `ChunkExecutor` is switched off while they run.
""",
    r"""
def latency_executor(chunk_fn, execute, latency):
    # YOUR CODE HERE: return an object with reset() and __call__(obs) -> action
    raise NotImplementedError
""",
    r"""
def _tests(fn):
    why = "ChunkExecutor is switched off in this task: it has no latency; write the executor"
    asked = []

    def stamped(obs):                                # made-up plans: entry j of the plan requested at step s is (s, j)
        asked.append(int(obs[0]))
        return np.column_stack([np.full(16, obs[0]), np.arange(16)]).astype(float)

    with switched_off(["ChunkExecutor"], why):
        for e, L in ((8, 3), (6, 0), (5, 4)):
            ex = fn(stamped, e, L)
            for episode in range(2):
                ex.reset()
                asked.clear()
                for t in range(25):
                    got = np.asarray(ex(np.array([float(t), 0.0, 0.0, 0.0])), dtype=float)
                    assert got.shape == (2,), f"one action (a,) = (2,) per call, got {got.shape}"
                    if t < L:
                        assert np.allclose(got, 0), (f"execute {e}, latency {L}: at step {t} no plan is usable yet; "
                                                     f"the robot holds still (zeros), got {got}")
                        continue
                    s = (t - L) // e * e                     # the latest request whose plan is usable at step t
                    if not np.allclose(got, [s, t - s]):
                        if np.allclose(got, [s, t - s - L]):
                            raise AssertionError(
                                f"execute {e}, latency {L}: at step {t} you used entry {t - s - L} of the plan "
                                f"requested at step {s}, as if it had been made at step {s + L} when it arrived; it "
                                f"was made from the observation of step {s}, so entry {t - s} is the one for step {t}")
                        raise AssertionError(
                            f"execute {e}, latency {L}, {'first' if episode == 0 else 'second'} episode: at step {t} "
                            f"expected entry {t - s} of the plan requested at step {s}; got entry {got[1]:.0f} of "
                            f"the plan requested at step {got[0]:.0f}")
                assert asked == list(range(0, 25, e)), (
                    f"execute {e}: plans must be requested at steps {list(range(0, 25, e))} with that step's "
                    f"observation; chunk_fn saw the observations of steps {asked}")
        result = rollout(fn(act_chunk_fn(ACT_MODEL, ACT_NORMS, sample_z=True, seed=0), 8, 4), 100, seed=12345)
    assert result["success"] >= 0.45, (
        f"the shipped ACT under your executor (execute 8, latency 4) reached the goal in {result['success']:.0%} of "
        "100 episodes; expected at least 45% (about 70% when the stale entries are skipped; an executor that starts "
        "each late plan from its first entry reaches it in about 2%)")
""",
    [r"""Keep two plans in mind: the one being executed and the one being computed. What does the executor need to
remember about each to know which entry to hand out at step $t$?""",
     r"""Remember the step at which each plan was requested. At step $t$: if $t$ is a multiple of $e$, request a plan
(call `chunk_fn(obs)`) and keep it as *pending* with its request step $s$; if a pending plan's $s + L$ has come, make
it the *current* one; then return the current plan's entry $t - s_\text{current}$, or zeros if there is none yet.""",
     r"""State: `t`, `current = None`, `pending = None` (each a pair `(s, plan)`). In `__call__`: `if t % e == 0:
pending = (t, plan)`; `if pending and t >= pending[0] + L: current, pending = pending, None`; action
`current[1][t - current[0]]` or zeros; `t += 1`."""],
    r"""
def latency_executor(chunk_fn, execute, latency):
    class Late:
        def __init__(self):
            self.reset()

        def reset(self):
            self.t, self.current, self.pending, self.a_dim = 0, None, None, None

        def __call__(self, obs):
            if self.t % execute == 0:                           # request: the plan sees this step's observation
                new = np.asarray(chunk_fn(obs), float)
                self.pending, self.a_dim = (self.t, new), new.shape[1]
            if self.pending is not None and self.t >= self.pending[0] + latency:
                self.current, self.pending = self.pending, None      # it is ready: switch to it
            if self.current is None:
                action = np.zeros(self.a_dim)                   # nothing usable yet: hold still
            else:
                made, plan = self.current
                action = plan[self.t - made].copy()             # entries for the steps already past are skipped
            self.t += 1
            return action
    return Late()
""", "latency_executor")

# ------------------------------------------------------------------------------------------------------ P17.3
CELLS += practice_cells("P17.3", "An ensembler in a ring", 2, "debug",
    r"""
A colleague rewrote temporal ensembling for a robot whose controller may not allocate memory while it runs: the
plans live in a ring buffer of $H$ slots, the plan made at step $t$ in slot $t \bmod H$. Its contract is ACT's
temporal ensembling (17.4): at every step make a new plan from the observation, then act on the weighted mean, over
the plans made in this episode that still cover the current step, of each plan's action for the current step, the
$i$-th of them counted from the **oldest** ($i = 0$) weighing $e^{-k i}$. `reset()` starts a new episode.

Its robot jerks at the start of every episode but the first, and moves strangely in all of them. Delete the first
line, run the tests and fix what they find; they compare with `ChunkExecutor(..., mode="ensemble")`, which is
switched off while your code runs.
""",
    r"""
def ring_ensembler(chunk_fn, horizon, k):
    raise NotImplementedError("delete this line, run the tests, then find and fix the bugs below")

    class Ring:
        def __init__(self):
            self.buf, self.made, self.t = None, None, 0

        def reset(self):
            self.t = 0

        def __call__(self, obs):
            plan = np.asarray(chunk_fn(obs), dtype=float)
            if self.buf is None:                                  # allocated once, at the first call
                self.buf = np.zeros((horizon,) + plan.shape)
                self.made = np.full(horizon, -horizon)
            slot = self.t % horizon
            self.buf[slot], self.made[slot] = plan, self.t
            age = self.t - self.made                              # 0 for the plan just made
            live = age < horizon
            actions = self.buf[np.arange(horizon), np.minimum(age + 1, horizon - 1)][live]
            w = np.exp(-k * age[live])
            self.t += 1
            return w @ actions / w.sum()

    return Ring()
""",
    r"""
def _tests(fn):
    H = 4
    def plans(seed):                                   # made-up plans: each step's plan different, smooth in j
        g = np.random.default_rng(seed)
        shape = np.column_stack([np.linspace(0, 0.6, H), np.linspace(0.6, 0, H)])
        return lambda obs: shape * g.uniform(0.5, 1.0) + g.normal(0, 0.1, 2)

    def episode(ex, steps):
        ex.reset()
        return np.array([np.asarray(ex(np.zeros(4)), dtype=float) for _ in range(steps)])

    why = "ChunkExecutor is switched off in this task: fix the colleague's ring"
    for k, label in ((0.0, "with k = 0 (a plain average of the live plans)"), (0.5, "with k = 0.5")):
        judge = ChunkExecutor(plans(1), H, mode="ensemble", ensemble_k=k)
        want = [episode(judge, 9), episode(judge, 9)]
        with switched_off(["ChunkExecutor"], why):
            ex = fn(plans(1), H, k)
            for e, name in enumerate(("first", "second")):
                try:
                    got = episode(ex, 9)
                except Exception as error:
                    raise AssertionError(f"{label}: in the {name} episode (after reset()) your executor raised "
                                         f"{type(error).__name__}: {error}") from None
                assert got.shape == want[e].shape, f"one action (2,) per step, got {got.shape[1:]}"
                wrong = np.flatnonzero(~np.isclose(got, want[e], atol=1e-9).all(-1))
                if len(wrong):
                    t = wrong[0]
                    raise AssertionError(f"{label}, {name} episode, step {t}: your action is {got[t].round(4)}, "
                                         f"temporal ensembling's {want[e][t].round(4)}")
""",
    [r"""Run the tests with k = 0 first: then the weights do not matter, and only which plans and which of their entries
are averaged can be wrong. For each live plan, which entry is its action for the current step?""",
     r"""Three bugs. The entry of a plan made at step $m$ for step $t$ is $t - m$, its age, not age + 1. The weights
count plans from the oldest, but $e^{-k\,\text{age}}$ gives the newest plan (age 0) the largest weight. And `reset()`
forgets the step count but not the plans: their `made` steps from the last episode lie in this episode's future, so
their ages are negative, and they count as live.""",
     r"""`live = (age >= 0) & (age < horizon)` and clear `made` in `reset()` (for example `self.made[:] = -horizon`
when it exists); the action of each live plan is `self.buf[slots, age[slots]]`; order the live plans oldest first
(largest age first) and weigh them `np.exp(-k * np.arange(n))`."""],
    r"""
def ring_ensembler(chunk_fn, horizon, k):
    class Ring:
        def __init__(self):
            self.buf, self.made, self.t = None, None, 0

        def reset(self):
            self.t = 0
            if self.made is not None:
                self.made[:] = -horizon                          # bug 3: forget the last episode's plans

        def __call__(self, obs):
            plan = np.asarray(chunk_fn(obs), dtype=float)
            if self.buf is None:                                  # allocated once, at the first call
                self.buf = np.zeros((horizon,) + plan.shape)
                self.made = np.full(horizon, -horizon)
            slot = self.t % horizon
            self.buf[slot], self.made[slot] = plan, self.t
            age = self.t - self.made                              # 0 for the plan just made
            slots = np.flatnonzero((age >= 0) & (age < horizon))
            slots = slots[np.argsort(-age[slots])]                # oldest first
            actions = self.buf[slots, age[slots]]                 # bug 1: a plan's entry for now is its age
            w = np.exp(-k * np.arange(len(slots)))                # bug 2: counted from the oldest, not by age
            self.t += 1
            return w @ actions / w.sum()

    return Ring()
""", "ring_ensembler")

# ------------------------------------------------------------------------------------------------------ P17.4
CELLS += practice_cells("P17.4", "Ensembling that respects the modes", 3, "extend",
    r"""
17.4 showed temporal ensembling ruin ACT when $z$ is drawn afresh for every plan: the plans that cover the decision
disagree, some going left of the disc and some right, and their weighted mean is the averaged plan again, straight
into it. Yet ensembling has real merits (smooth motion, a fresh look at every step). Keep them: write
`mode_ensembler(chunk_fn, horizon, k)`, a temporal ensembler that never averages across modes.

* It plans at **every** step (one call of `chunk_fn` per step) and acts on a weighted mean of live plans' actions
  for the current step, with ACT's weights $e^{-k i}$ ($i$ counted from the oldest of the plans it averages).
* When all the live plans agree, it is exactly temporal ensembling.
* What "agree" means, and what to do with plans that do not, is yours to decide, from what the plans themselves
  say: the executor is given nothing about the task.

It returns an object with `reset()` and a call `executor(obs)` returning the action. The tests check the second rule
on made-up plans that agree (to 0.02), and run the shipped ACT with a fresh $z$ per plan under your executor on the
reaching task: at least 85% of 100 episodes must reach the goal (plain ensembling: about 30%), at least 25% on each
side. `ChunkExecutor` is switched off while your code runs.
""",
    r"""
def mode_ensembler(chunk_fn, horizon, k):
    # YOUR CODE HERE: return an object with reset() and __call__(obs) -> action
    raise NotImplementedError
""",
    r"""
def _tests(fn):
    why = "ChunkExecutor is switched off in this task: write the executor"
    H = 16

    def agreeing(seed):                               # plans that all say nearly the same thing
        g = np.random.default_rng(seed)
        base = 0.8 * np.column_stack([np.sin(np.linspace(0, 2, 40)), np.cos(np.linspace(0, 2, 40))])
        state = {"t": 0}
        def chunk_fn(obs):
            t = state["t"]; state["t"] += 1
            return base[t:t + H] + g.uniform(-0.01, 0.01, (H, 2))
        return chunk_fn

    want = ChunkExecutor(agreeing(3), H, mode="ensemble", ensemble_k=0.01)
    calls = {"n": 0}
    inner = agreeing(3)
    def counted(obs):
        calls["n"] += 1
        return inner(obs)
    with switched_off(["ChunkExecutor"], why):
        ex = fn(counted, H, 0.01)
        ex.reset()
        got = np.array([np.asarray(ex(np.zeros(4)), dtype=float) for _ in range(20)])
    expected = np.array([want(np.zeros(4)) for _ in range(20)])
    assert calls["n"] == 20, f"20 steps made {calls['n']} plans: an ensembler plans at every step"
    assert np.allclose(got, expected, atol=1e-9), (
        f"when every plan agrees, your executor must be temporal ensembling; it differs by up to "
        f"{np.abs(got - expected).max():.3f} (first at step {int(np.argmax(np.abs(got - expected).max(1) > 1e-9))})")
    plain = rollout(ChunkExecutor(act_chunk_fn(ACT_MODEL, ACT_NORMS, sample_z=True, seed=0), H, mode="ensemble"),
                    100, seed=12345)
    with switched_off(["ChunkExecutor"], why):
        result = rollout(fn(act_chunk_fn(ACT_MODEL, ACT_NORMS, sample_z=True, seed=0), H, 0.01), 100, seed=12345)
    left, right = np.mean(result["sides"] == -1), np.mean(result["sides"] == 1)
    assert result["success"] >= 0.85, (f"ACT with a fresh z per plan under your executor reached the goal in "
                                       f"{result['success']:.0%} of 100 episodes (plain ensembling: "
                                       f"{plain['success']:.0%}); expected at least 85%")
    assert min(left, right) >= 0.25, (f"it went left in {left:.0%} and right in {right:.0%} of the episodes: keep "
                                       "both ways, at least 25% each")
""",
    [r"""Look inside one episode at the fork: the live plans fall into groups that go different ways. Average within
one group, never across. Which group, and how will you tell the groups apart from the plans alone?""",
     r"""Compare plans by where they are going, not only by their action for this step (before the fork every plan
goes up; they part later). For example, take the oldest live plan as the reference and keep the plans whose path over
the steps they share with it (from now to the end of the reference) ends close to the reference's: within
0.15 of the square, say. The oldest plan was chosen first, so committing to its mode is what an open-loop plan would
have done.""",
     r"""Positions from actions: `0.05 * np.cumsum(plan[t - made:], axis=0)`. For each live plan, compare its
displacement after `n` steps (the number of steps the oldest still covers) with the oldest's; keep those within
0.15 (the oldest always), weigh the kept ones `exp(-k i)` in age order, oldest first."""],
    r"""
def mode_ensembler(chunk_fn, horizon, k, tol=0.15):
    class ModeEnsembler:
        def __init__(self):
            self.reset()

        def reset(self):
            self.t, self.plans = 0, []                        # (step made, plan), oldest first

        def __call__(self, obs):
            self.plans = [(m, c) for m, c in self.plans if self.t - m < horizon]
            self.plans.append((self.t, np.clip(np.asarray(chunk_fn(obs), dtype=float), -1.0, 1.0)))
            m0, c0 = self.plans[0]                            # the oldest live plan: its mode is the one we keep
            n = horizon - (self.t - m0)                       # the steps it still covers
            where = lambda m, c: 0.05 * c[self.t - m:self.t - m + n].sum(0)    # displacement over those steps
            ref = where(m0, c0)
            # same mode = going to nearly the same place over the steps they share; never average across modes
            keep = [np.abs(where(m, c) - ref).max() < tol for m, c in self.plans]
            actions = np.array([c[self.t - m] for (m, c), kept in zip(self.plans, keep) if kept])
            w = np.exp(-k * np.arange(len(actions)))          # ACT's weights over the kept plans, oldest first
            self.t += 1
            return w @ actions / w.sum()
    return ModeEnsembler()
""", "mode_ensembler")

# ------------------------------------------------------------------------------------------------------ P17.5
CELLS += practice_cells("P17.5", "A conditional VAE that picks a side", 3, "implement",
    r"""
ACT is a conditional VAE with transformers. The transformers are not what makes it pick a side; the latent is.
Build the smallest thing that works: write `train_cvae(obs, actions, episode, horizon)`, which trains a conditional
VAE of chunks with plain MLPs on the demonstrations and returns a chunk policy.

* **Receives** the demonstrations' `obs` $(N, 4)$, `actions` $(N, 2)$ and `episode` $(N,)$ (`REACH_DEMOS`'s
  arrays), and the chunk length `horizon`.
* **Returns** `chunk_fn(obs)`: from one observation $(4,)$, a plan $(H, 2)$ in action units, decoded from a latent
  drawn **from the prior** $\mathcal N(0, I)$ afresh at every call.

Everything else is yours: the chunks (`make_chunks` is fine to use), the normalisation, the sizes of the encoder,
the decoder and the latent, the loss and its KL weight, the training loop. Train in under 90 s on a laptop's CPU (two
threads; the reference takes about 15 s). The tests run your plans open loop (each of its 16 actions, then a new
plan) for 100 episodes: at least 75% must reach the goal, at least 20% on each side. The library's ACT and its
training (`ACT`, `act_train`, `act_loss`, `act_chunk_fn`, `ChunkMLP`) and Part 18's generative policies are switched
off while your function runs.
""",
    r"""
def train_cvae(obs, actions, episode, horizon):
    # YOUR CODE HERE: train, then return chunk_fn(obs) -> (horizon, 2)
    raise NotImplementedError
""",
    r"""
def _tests(fn):
    off = ["ACT", "act_train", "act_loss", "act_chunk_fn", "ChunkMLP", "load_act"] + [
        f"r101.learn.diffusion.{name}" for name in ("policy_train", "make_chunk_policy", "generative_train",
                                                    "flow_sample", "ddpm_sample", "ddim_sample")]
    why = "the library's ACT and generative policies are switched off in this task: build the CVAE yourself"
    print("training your conditional VAE (the reference takes about 15 to 25 s) ...")
    start = time.perf_counter()
    with switched_off(off, why):
        chunk_fn = fn(REACH_DEMOS["obs"], REACH_DEMOS["action"], REACH_DEMOS["episode"], 16)
        seconds = time.perf_counter() - start
        assert callable(chunk_fn), "return chunk_fn, a function of one observation"
        start_obs = np.r_[START, GOAL]
        plans = np.array([np.asarray(chunk_fn(start_obs), dtype=float) for _ in range(60)])
        assert plans.shape == (60, 16, 2), f"a plan is (horizon, 2) = (16, 2), got {plans.shape[1:]}"
        result = rollout(ChunkExecutor(chunk_fn, 16, mode="receding", execute=16), 100, seed=12345)
    assert seconds <= 90, f"training took {seconds:.0f} s, more than the 90 s allowed"
    spread = plans[:, :, 0].sum(1).std() * 0.05
    assert spread > 0.05, (
        f"60 plans from the start observation all go nearly the same way (their sideways displacement varies by "
        f"{spread:.3f}): the latent decides nothing. Is z drawn afresh at every call, and does the decoder use it?")
    left, right = np.mean(result["sides"] == -1), np.mean(result["sides"] == 1)
    assert result["success"] >= 0.75, (f"your plans reached the goal in {result['success']:.0%} of 100 episodes "
                                       f"(collisions {result['collision']:.0%}); expected at least 75%")
    assert min(left, right) >= 0.2, f"left {left:.0%}, right {right:.0%}: both ways, at least 20% each"
""",
    [r"""Train it as a VAE whose encoder sees the chunk and the observation, whose decoder sees the observation and
$z$. At test time the decoder must turn **any** draw from the prior into a plan round one side. What does the KL
weight do to that, when it is too small and when it is too large?""",
     r"""Normalise observations and actions (`Normalizer`-style: mean and standard deviation of the data). Chunks of
16 with `make_chunks`, flattened to 32 numbers. Encoder MLP(obs, chunk) → (μ, log σ²) of a small latent (1 or 2
dimensions); decoder MLP(obs, z) → chunk; loss L1 + β·KL. With β too small the posterior ignores the prior and
prior draws decode to garbage between the modes; too large and $z$ carries nothing (17.3). Something like 0.1
works here.""",
     r"""Two MLPs of two hidden layers of 256 (ReLU), latent of 2, Adam at 1e-3, batches of 256, about 4000 steps,
β = 0.1, reparameterised z = μ + exp(½ log σ²)·ε. `chunk_fn`: normalise the observation, z ~ N(0, I), decode,
undo the normalisation, reshape to (16, 2)."""],
    r"""
def train_cvae(obs, actions, episode, horizon, latent=2, beta=0.1, steps=4000, seed=0):
    torch.manual_seed(seed)
    obs_c, chunks, _ = make_chunks(obs, actions, episode, horizon)
    o_mean, o_std = obs.mean(0), np.where(obs.std(0) < 1e-4, 1.0, obs.std(0))
    a_mean, a_std = actions.mean(0), actions.std(0)
    X = torch.as_tensor((obs_c - o_mean) / o_std, dtype=torch.float32)
    C = torch.as_tensor(((chunks - a_mean) / a_std).reshape(len(chunks), -1), dtype=torch.float32)
    mlp = lambda i, o: nn.Sequential(nn.Linear(i, 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, o))
    encoder, decoder = mlp(X.shape[1] + C.shape[1], 2 * latent), mlp(X.shape[1] + latent, C.shape[1])
    optimizer = torch.optim.Adam([*encoder.parameters(), *decoder.parameters()], lr=1e-3)
    for _ in range(steps):
        i = torch.randint(len(X), (256,))
        mu, logvar = encoder(torch.cat([X[i], C[i]], 1)).chunk(2, dim=1)
        z = mu + torch.exp(0.5 * logvar) * torch.randn_like(mu)          # reparameterised draw from the posterior
        recon = (decoder(torch.cat([X[i], z], 1)) - C[i]).abs().mean()
        kl = 0.5 * (mu**2 + logvar.exp() - 1 - logvar).sum(1).mean()
        # β prices each nat z carries: small enough that z keeps the side, large enough that every prior draw decodes
        loss = recon + beta * kl
        optimizer.zero_grad(); loss.backward(); optimizer.step()
    generator = torch.Generator().manual_seed(seed)

    @torch.no_grad()
    def chunk_fn(o):
        x = torch.as_tensor((np.atleast_2d(o) - o_mean) / o_std, dtype=torch.float32)
        z = torch.randn(1, latent, generator=generator)                 # a fresh draw from the prior per plan
        return decoder(torch.cat([x, z], 1)).numpy().reshape(horizon, -1) * a_std + a_mean
    return chunk_fn
""", "train_cvae")
