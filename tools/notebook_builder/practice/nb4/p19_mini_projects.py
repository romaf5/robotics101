"""Practice · mini-projects: two ways round the disc from scratch (a chunk regressor that averages, then a flow policy
that chooses), and random search on a thousand cart-poles (a linear balance on one robot, then on a family of robots
up to four steps late)."""
from common import md, code, practice_cells

PART = "M"
CELLS = []

CELLS.append(md(r"""
---
# Mini-projects

Two projects that combine Parts 14 to 18 of `04_learning_to_act.ipynb`, two steps each. Each step is a task with its
own tests and hints; a later step's tests first run the earlier step's tests again and say so if those do not pass.
Both train, so their check cells take up to about forty seconds.

* **M1 · Two ways round, from scratch** (Parts 16, 17 and 18): on the reaching task of Part 17, a chunk policy you
  train by regression, which must fail exactly the way regression fails at a fork, then a flow-matching chunk policy
  of your own, which must take both ways.
* **M2 · Random search on a thousand cart-poles** (Parts 14 and 15): reinforcement learning without gradients, all
  candidates simulated at once: a linear policy that balances the cart-pole, then one searched on randomised robots
  that balances a family of them with motors up to four control steps late.
"""))

CELLS.append(code(r"""
import time
from r101.learn import hub
from r101.envs.reach2d import Reach2D, rollout, START, GOAL, OBSTACLE, collect_reach_demos
from r101.learn.act import ChunkExecutor, make_chunks
from r101.envs.cartpole import BatchedCartPole
torch.set_num_threads(2)
M1_DEMOS = hub.load_demos("reach_demos.npz")[0]                  # 200 episodes, half round each side
"""))

# ------------------------------------------------------------------------------------------------------ M1
CELLS.append(md(r"""
## M1 · Two ways round, from scratch

Part 17's reaching task: the demonstrations climb a common stem and fork late, half round the disc on the left and
half on the right. Both steps ask for a **chunk policy**: a function `chunk_fn(obs)` from one observation $(4,)$ to a
plan $(16, 2)$ of velocity actions, run open loop by `ChunkExecutor(chunk_fn, 16, mode="receding", execute=16)`
(each plan to its end, then a new one). Everything is yours to write: the chunks of the demonstrations
(`make_chunks` may help), the normalisation, the network, the loss, the training loop, the sampler. The library's
learners (`bc_train`, `act_train`, `ChunkMLP`, `ACT`, `policy_train`, `generative_train`, the losses and samplers of
`r101.learn.diffusion`), Part 17's trained `ACT_MODEL`, and the loaders of the shipped policies (`hub.require`,
`load_act`, `torch.load`) are switched off while your functions run, under their names in this notebook too.
"""))

_OFF_M1 = ('["bc_train", "act_train", "act_chunk_fn", "ChunkMLP", "ACT", "act_loss", "load_act", "ACT_MODEL", '
           '"ACT_NORMS", "policy_train", "make_chunk_policy", "generative_train", "flow_loss", "flow_sample", '
           '"ddpm_sample", "ddim_sample", "ddpm_loss", "load_generative", "load_bc", "load_checkpoint", '
           '"r101.learn.bc.bc_train", "r101.learn.bc.load_bc", "r101.learn.act.act_train", '
           '"r101.learn.act.act_chunk_fn", "r101.learn.act.ChunkMLP", "r101.learn.act.ACT", "r101.learn.act.act_loss", '
           '"r101.learn.act.load_act", "r101.learn.diffusion.policy_train", "r101.learn.diffusion.make_chunk_policy", '
           '"r101.learn.diffusion.generative_train", "r101.learn.diffusion.flow_loss", '
           '"r101.learn.diffusion.flow_sample", "r101.learn.diffusion.ddpm_sample", '
           '"r101.learn.diffusion.ddim_sample", "r101.learn.diffusion.ddpm_loss", '
           '"r101.learn.diffusion.load_generative", "r101.learn.hub.require", "r101.learn.hub.load_checkpoint", '
           '"torch.load"]')

CELLS += practice_cells("M1.1", "A chunk regressor, and where it fails", 4, "implement",
    r"""
Write `chunk_regressor(obs, actions, episode, horizon)`: train a network by **mean squared error** to predict the
chunk of the next `horizon` actions from the observation, and return `chunk_fn`, which predicts the plan for one
observation, in the demonstrations' units. A chunk never reaches into the next episode: near an episode's end it is
padded with that episode's last action, as Part 17 does.

* **Receives** the demonstrations' `obs` $(N, 4)$, `actions` $(N, 2)$, `episode` $(N,)$ and `horizon` (16).
* **Returns** `chunk_fn(obs)` → $(16, 2)$.

The tests train your regressor three times, each in under 60 s:

* on 100 demonstrations that all pass on the **left**, logged as a robot's map logs them: positions (the robot's and
  the goal's) in millimetres, in a map frame whose origin lies over a kilometre away, and velocities in millimetres per
  second. Converted back, its plans run open loop must reach the goal in at least 90% of 100 episodes, and along 30
  held-out demonstrations they must match the demonstrated chunks: a squared error, summed over a chunk's 32
  numbers in metres per second, of at most 0.12 on average. It fits, whatever the units;
* on 150 demonstrations of which two thirds pass on the left and one third on the right: its plan from the start
  must be what mean squared error makes of an unbalanced fork, the **mean** of the plans, whose end lies a third of
  the way from the left plans' end to the right plans' (within 0.09 of where the mean of the demonstrated chunks
  from the start ends); and from one step before an episode's end, its plan must go on with that episode's last
  action (on average within 0.1);
* on Part 17's demonstrations, half round each side: its plan from the start must be the regression's answer at a
  balanced fork, a plan whose end lies between the left and the right plans' ends (within 0.1 of the start's $x$),
  and at least 70% of its episodes must collide.
""",
    r"""
def chunk_regressor(obs, actions, episode, horizon):
    # YOUR CODE HERE: train by mean squared error, return chunk_fn(obs) -> (horizon, 2)
    raise NotImplementedError
""",
    r"""
def _tests(fn):
    why = "the library's learners are switched off in this mini-project: train your own"

    def train(demos):
        start = time.perf_counter()
        chunk_fn = fn(demos["obs"], demos["action"], demos["episode"], 16)
        seconds = time.perf_counter() - start
        assert callable(chunk_fn), "return chunk_fn, a function of one observation"
        assert seconds <= 60, f"training took {seconds:.0f} s, more than the 60 s allowed"
        return chunk_fn

    end_x = lambda plan: START[0] + 0.05 * np.clip(plan, -1, 1)[:, 0].sum()      # where a plan from the start ends
    to_map = lambda o: 1000 * (np.asarray(o, dtype=float) + [1000.0, -1000.0, 1000.0, -1000.0])    # mm, map frame
    print("three trainings of your regressor (the reference takes about 4 s each) ...")
    with switched_off(""" + _OFF_M1 + r""", why):             # while your functions train, and while they plan
        # 1. one side only, in a map's units: a regressor that fits
        left = collect_reach_demos(100, seed=0, sides=(-1,))
        in_map = train({"obs": to_map(left["obs"]), "action": 1000 * left["action"], "episode": left["episode"]})
        plan = np.asarray(in_map(to_map(np.r_[START, GOAL])), dtype=float)
        assert plan.shape == (16, 2), f"a plan is (16, 2), got {plan.shape}"
        chunk_fn = lambda o: np.asarray(in_map(to_map(o)), dtype=float) / 1000          # back in metres
        held_out = collect_reach_demos(30, seed=5, sides=(-1,))
        obs_c, chunks, _ = make_chunks(held_out["obs"], held_out["action"], held_out["episode"], 16)
        fit = np.mean([((chunk_fn(obs_c[i]) - chunks[i]) ** 2).sum() for i in np.arange(0, len(obs_c), 7)])
        one_side = rollout(ChunkExecutor(chunk_fn, 16, mode="receding", execute=16), 100, seed=12345)
        assert fit <= 0.12 and one_side["success"] >= 0.9, (
            f"trained on demonstrations that all go left, logged in millimetres in a map frame, your plans differ "
            f"from 30 held-out demonstrations' chunks by {fit:.3f} on average (squared error summed over a chunk, in "
            f"metres per second; at most 0.12) and reach the goal in {one_side['success']:.0%} of 100 episodes "
            "(at least 90%). Check the units your network sees (standardise its inputs and its targets), the "
            "chunks and the length of the training")
        # 2. an unbalanced fork: two thirds left, one third right
        mixed = collect_reach_demos(150, seed=3, sides=(-1, -1, 1))
        obs_c, chunks, _ = make_chunks(mixed["obs"], mixed["action"], mixed["episode"], 16)
        first = np.r_[True, mixed["episode"][1:] != mixed["episode"][:-1]]
        side = mixed["side"]
        mean_end = end_x(chunks[first].mean(0))
        left_end, right_end = end_x(chunks[first][side == -1].mean(0)), end_x(chunks[first][side == 1].mean(0))
        chunk_fn = train(mixed)
        end = end_x(np.asarray(chunk_fn(np.r_[START, GOAL]), dtype=float))
        if abs(end - mean_end) > 0.09 and abs(end - left_end) < abs(end - mean_end):
            raise AssertionError(
                f"two thirds of the demonstrations go left: your plan from the start ends at x = {end:.2f}, with the "
                f"left plans ({left_end:.2f}), not at the mean of all of them ({mean_end:.2f}). That is the median, "
                "the answer of an absolute error; the mean squared error's answer is the mean")
        assert abs(end - mean_end) <= 0.09, (
            f"two thirds of the demonstrations go left: your plan from the start ends at x = {end:.2f}; the mean of "
            f"the demonstrated plans ends at {mean_end:.2f} (left {left_end:.2f}, right {right_end:.2f}), which is "
            "where mean squared error puts it")
        last = np.flatnonzero(np.r_[mixed["episode"][1:] != mixed["episode"][:-1], True])[:-1]
        tails = np.array([np.asarray(chunk_fn(mixed["obs"][k - 1]), dtype=float)[2:] for k in last])
        own = np.abs(tails - mixed["action"][last][:, None]).mean()
        following = np.abs(tails - np.stack([mixed["action"][k + 1:k + 15] for k in last])).mean()
        assert own <= 0.1, (
            f"from one step before an episode's end, your plans' last actions are {own:.3f} on average from that "
            f"episode's last action ({following:.3f} from the next episode's first actions): a chunk near an "
            "episode's end must be padded with its own last action, not run on into the next episode")
        # 3. a balanced fork: where regression fails
        chunk_fn = train(M1_DEMOS)
        end = end_x(np.asarray(chunk_fn(np.r_[START, GOAL]), dtype=float))
        both = rollout(ChunkExecutor(chunk_fn, 16, mode="receding", execute=16), 100, seed=12345)
        assert abs(end - START[0]) <= 0.1, (
            f"trained on both sides, half each, your plan from the start ends at x = {end:.2f}, "
            f"{abs(end - START[0]):.2f} from the start's: regression by mean squared error predicts the mean of the "
            "left and right plans, which goes up the middle")
        assert both["collision"] >= 0.7, (
            f"trained on both sides, half each, your plans collided in {both['collision']:.0%} of the episodes; the "
            "averaged plan should run into the disc in most of them")
""",
    [r"""This is behaviour cloning with a whole chunk as the target. What are the inputs and the targets, and in
which units should the network see them?""",
     r"""`make_chunks(obs, actions, episode, horizon)` gives the chunks (padded with each episode's last action).
Standardise observations with their mean and standard deviation (a column that never varies, the goal, gets a
standard deviation of 1) and actions with theirs; an MLP of two hidden layers of 256 (ReLU) from 4 to 32 numbers;
Adam at 1e-3, batches of 256, about 2000 steps of mean squared error.""",
     r"""In `chunk_fn`: `x = (obs - o_mean) / o_std`, `net(x).reshape(16, 2) * a_std + a_mean`, under
`torch.no_grad()`."""],
    r"""
def chunk_regressor(obs, actions, episode, horizon, steps=2000, seed=0):
    torch.manual_seed(seed)
    obs_c, chunks, _ = make_chunks(obs, actions, episode, horizon)        # padded with each episode's last action
    o_mean, o_std = obs.mean(0), np.where(obs.std(0) < 1e-4, 1.0, obs.std(0))
    a_mean, a_std = actions.mean(0), actions.std(0)
    X = torch.as_tensor((obs_c - o_mean) / o_std, dtype=torch.float32)
    Y = torch.as_tensor(((chunks - a_mean) / a_std).reshape(len(chunks), -1), dtype=torch.float32)
    net = nn.Sequential(nn.Linear(4, 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, Y.shape[1]))
    optimizer = torch.optim.Adam(net.parameters(), lr=1e-3)
    for _ in range(steps):
        i = torch.randint(len(X), (256,))
        loss = ((net(X[i]) - Y[i]) ** 2).mean()          # squared error: at a fork its minimiser is the mean plan
        optimizer.zero_grad(); loss.backward(); optimizer.step()

    @torch.no_grad()
    def chunk_fn(o):
        x = torch.as_tensor((np.atleast_2d(o) - o_mean) / o_std, dtype=torch.float32)
        return net(x).numpy().reshape(horizon, -1) * a_std + a_mean
    return chunk_fn
""", "chunk_regressor")

CELLS += practice_cells("M1.2", "A flow policy that chooses", 4, "implement",
    r"""
Now make the policy **generate** plans instead of regressing them: write `flow_policy(obs, actions, episode,
horizon)`, a flow-matching chunk policy of your own (Part 18: straight lines from noise to standardised chunks,
regress their velocity, conditioned on the observation; sample with Euler steps).

* **Receives** the demonstrations, as in M1.1.
* **Returns** `chunk_fn(obs)` → $(16, 2)$: one plan, sampled from fresh noise with **10** Euler steps at every call.

The tests train it on Part 17's two-sided demonstrations, in under 90 s, and run its plans open loop for 100
episodes: at least 85% must reach the goal, at least 25% on each side, with plans sampled, not copies of the
demonstrated chunks. Your network is yours: an MLP that reads the noisy chunk, the time and the observation is
enough.
""",
    r"""
def flow_policy(obs, actions, episode, horizon):
    # YOUR CODE HERE: train by flow matching, return chunk_fn(obs) -> (horizon, 2), 10 Euler steps per plan
    raise NotImplementedError
""",
    r"""
def _tests(fn):
    builds_on("M1.1", globals().get("chunk_regressor"), fn)
    why = "the library's learners are switched off in this mini-project: train your own"
    print("training your flow policy (the reference takes about 10 to 15 s) ...")
    start = time.perf_counter()
    with switched_off(""" + _OFF_M1 + r""", why):
        chunk_fn = fn(M1_DEMOS["obs"], M1_DEMOS["action"], M1_DEMOS["episode"], 16)
        seconds = time.perf_counter() - start
        assert callable(chunk_fn), "return chunk_fn, a function of one observation"
        assert seconds <= 90, f"training took {seconds:.0f} s, more than the 90 s allowed"
        plans = np.array([np.asarray(chunk_fn(np.r_[START, GOAL]), dtype=float) for _ in range(40)])
        assert plans.shape == (40, 16, 2), f"a plan is (16, 2), got {plans.shape[1:]}"
        result = rollout(ChunkExecutor(chunk_fn, 16, mode="receding", execute=16), 100, seed=12345)
    _, chunks, _ = make_chunks(M1_DEMOS["obs"], M1_DEMOS["action"], M1_DEMOS["episode"], 16)
    copied = min(np.abs(chunks - plan).max(axis=(1, 2)).min() for plan in plans[:10])
    assert copied > 1e-3, (
        "a plan from the start equals a demonstrated chunk to within 1e-3: the policy must generate plans, not look "
        "them up")
    ends = START[0] + 0.05 * np.clip(plans, -1, 1)[:, :, 0].sum(1)
    assert ends.std() > 0.05, (
        f"40 plans from the start all end near x = {ends.mean():.2f}: a sampled plan should commit to one side or "
        "the other. Is each plan sampled from fresh noise?")
    left, right = np.mean(result["sides"] == -1), np.mean(result["sides"] == 1)
    assert result["success"] >= 0.85, (f"your flow policy reached the goal in {result['success']:.0%} of 100 episodes "
                                      f"(collisions {result['collision']:.0%}); expected at least 85%")
    assert min(left, right) >= 0.25, f"left {left:.0%}, right {right:.0%}: both ways, at least 25% each"
""",
    [r"""The pieces are those of 18.4 and 18.5 written by you: the training pairs (a standardised chunk, flattened to
32 numbers, and its observation), a network $v(x_t, t, o)$, the loss, the sampler.""",
     r"""Per training step: a batch of chunks $x_1$ and their observations, noise $x_0$, $t \sim U(0, 1)$,
$x_t = (1 - t)x_0 + t x_1$, loss $\lVert v(x_t, t, o) - (x_1 - x_0)\rVert^2$. A plain MLP on the concatenation
$[o, x_t, t]$ (37 numbers) works; so does feeding $t$ as a few sines and cosines. Sampling: $x \leftarrow x +
v(x, k/10, o)/10$ for $k = 0..9$ from fresh noise, then undo the standardisation.""",
     r"""An MLP 37 → 256 → 256 → 32 (ReLU), Adam at 1e-3 with a cosine decay to 0, about 5000 steps of batches of
256. Train in standardised units (subtract the mean and divide by the standard deviation of the actions, and of the
observations)."""],
    r"""
def flow_policy(obs, actions, episode, horizon, steps=5000, seed=0):
    torch.manual_seed(seed)
    obs_c, chunks, _ = make_chunks(obs, actions, episode, horizon)
    o_mean, o_std = obs.mean(0), np.where(obs.std(0) < 1e-4, 1.0, obs.std(0))
    a_mean, a_std = actions.mean(0), actions.std(0)
    O = torch.as_tensor((obs_c - o_mean) / o_std, dtype=torch.float32)
    X1 = torch.as_tensor(((chunks - a_mean) / a_std).reshape(len(chunks), -1), dtype=torch.float32)
    d = X1.shape[1]
    net = nn.Sequential(nn.Linear(4 + d + 1, 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, d))
    optimizer = torch.optim.Adam(net.parameters(), lr=1e-3)
    decay = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps)
    for _ in range(steps):
        i = torch.randint(len(O), (256,))
        x1, x0, t = X1[i], torch.randn(256, d), torch.rand(256, 1)
        xt = (1 - t) * x0 + t * x1                       # the straight line from noise to a demonstrated chunk
        loss = ((net(torch.cat([O[i], xt, t], 1)) - (x1 - x0)) ** 2).mean()
        optimizer.zero_grad(); loss.backward(); optimizer.step(); decay.step()
    generator = torch.Generator().manual_seed(seed)

    @torch.no_grad()
    def chunk_fn(o):
        cond = torch.as_tensor((np.atleast_2d(o) - o_mean) / o_std, dtype=torch.float32)
        x = torch.randn(1, d, generator=generator)       # fresh noise: the plan's side is decided by it
        for k in range(10):
            x = x + net(torch.cat([cond, x, torch.full((1, 1), k / 10)], 1)) / 10
        return x.numpy().reshape(horizon, -1) * a_std + a_mean
    return chunk_fn
""", "flow_policy")

# ------------------------------------------------------------------------------------------------------ M2
CELLS.append(md(r"""
## M2 · Random search on a thousand cart-poles

PPO is not the only way to learn a policy, and for a policy with a handful of parameters it is not the simplest.
**Augmented random search** (Mania, Guy and Recht, *Simple random search provides a competitive approach to
reinforcement learning*, NeurIPS 2018) needs no gradient and no critic: perturb the weights $w$ of a linear
policy along random directions $\delta_j$, measure the return of $w + \nu\delta_j$ and of $w - \nu\delta_j$,
and move $w$ along the directions whose two returns differ most, weighted by the difference and divided by
the spread of the returns. Its cost is simulation, and that is what a batched simulator is for (14.2): every
candidate of an iteration, on several robots each, can be one call of `BatchedCartPole.step`.

The task is Part 14's **balance** (`BatchedCartPole(n, task="balance")`: starts within 0.1 of upright; reward 1 per
step; the episode terminates when the pole leans past 0.4 rad or the cart leaves the rail; 250 steps). A policy
here reads the simulator's true state $x$ = `env.state` $= [p, \theta, \dot p, \dot\theta]$ and sends the command
$a = \operatorname{clip}(w \cdot x, -1, 1)$ for a vector of four weights $w$, the parameters the search moves (so
$\theta$ stays the pole's angle); a robot **succeeds** if its pole stays up for all 250 steps. Part 8's LQR and the
other planners of `r101.optimal`, Part 15's linear models and gains (`cartpole_AB`, `K_NOM`, `robust_gain`, ...),
`ppo_train` and the loaders of shipped policies are switched off while your functions run, under their names in
this notebook too: the policy must come from the search. The judges in plain sight (P15.5's check cell, and those
below) give each environment of one `BatchedCartPole` its own robot and score a $w$ on many robots at once; reading
them is fair.
"""))

_OFF_M2 = ('["lqr_infinite", "lqr_finite", "linearize", "discretize", "ilqr", "mppi", "cem", "random_shooting", '
           '"cartpole_AB", "cartpole_dynamics", "delayed_closed_loop", "stable_gains", "robust_gain", "K_NOM", '
           '"A_NOM", "B_NOM", "ppo_train", "ppo_update", "load_checkpoint", "load_ppo", "load_student", '
           '"r101.optimal.lqr_infinite", "r101.optimal.lqr_finite", "r101.optimal.linearize", '
           '"r101.optimal.discretize", "r101.optimal.ilqr", "r101.optimal.mppi", "r101.optimal.cem", '
           '"r101.optimal.random_shooting", "r101.learn.ppo.ppo_train", "r101.learn.ppo.ppo_update", '
           '"r101.learn.hub.require", "r101.learn.hub.load_checkpoint", "scipy.linalg.solve_discrete_are", '
           '"torch.load"]')

_JUDGE_M2 = r'''
    @torch.no_grad()
    def held(w, family, n, seed):
        # how many of n robots (from family, or nominal if None) a = clip(w . state) keeps balanced
        env = BatchedCartPole(n, task="balance", seed=seed)
        if family:
            env.randomize(family)
        env.reset()
        w = torch.as_tensor(np.asarray(w, dtype=float).reshape(-1), dtype=torch.float32)
        fell = torch.zeros(n, dtype=torch.bool)
        for _ in range(250):
            _, _, terminated, _, _ = env.step((env.state @ w).clamp(-1.0, 1.0)[:, None])
            fell |= terminated
        return int((~fell).sum())

    class Counted:                                    # counts the environment steps the search takes
        steps = 0
        def __enter__(self):
            self.original = BatchedCartPole.step
            def step(env, action):
                Counted.steps += env.n
                return self.original(env, action)
            BatchedCartPole.step = step
            return self
        def __exit__(self, *exc):
            BatchedCartPole.step = self.original
'''

CELLS += practice_cells("M2.1", "Random search, all candidates at once", 4, "implement",
    r"""
Write `ars_balance(seed)`: augmented random search for the linear policy $a = \operatorname{clip}(w \cdot x,
-1, 1)$ on the nominal cart-pole's balance task, from $w = 0$. Return $w$, an array $(4,)$.

* Evaluate each iteration's candidates **together**: one `BatchedCartPole` of (candidates × starts) environments,
  stepped 250 times. Scoring every candidate of an iteration on the same handful of starts (draw them from `seed`)
  makes the comparison of $w + \nu\delta$ with $w - \nu\delta$ fair and the search less noisy: we recommend it.
* The search's settings are yours (directions, the best few kept, the step size, the perturbation's size, the
  return). The tests want the pole held on at least 98% of 500 fresh starts, after between 1 and 5 million
  environment steps and at most 60 s of search; they run your search with two seeds.
""",
    r"""
def ars_balance(seed=0):
    # YOUR CODE HERE: return w, (4,)
    raise NotImplementedError
""",
    r"""
def _tests(fn):
""" + _JUDGE_M2 + r"""
    why = "LQR, the planners and PPO are switched off in this mini-project: the policy must come from the search"
    for seed in (0, 1):
        Counted.steps = 0
        start = time.perf_counter()
        with switched_off(""" + _OFF_M2 + r""", why), Counted():
            w = fn(seed)
        seconds = time.perf_counter() - start
        assert w is not None, "return w, (4,)"
        w = np.asarray(w, dtype=float).reshape(-1)
        assert w.shape == (4,) and np.all(np.isfinite(w)), f"w is 4 finite numbers, got {w}"
        assert Counted.steps <= 5_000_000, (f"seed {seed}: the search took {Counted.steps:,} environment steps, more "
                                            "than the 5 million allowed")
        assert seconds <= 60, f"seed {seed}: the search took {seconds:.0f} s, more than the 60 s allowed"
        assert Counted.steps >= 1_000_000, (
            f"seed {seed}: the search took {Counted.steps:,} environment steps; a random search that finds its "
            "policy takes at least a million: the policy must come from the search")
        count = held(w, None, 500, 777 + seed)
        assert count >= 490, (f"seed {seed}: your w = {w.round(3)} held the pole on {count} of 500 fresh starts; "
                              "expected at least 98% (490)")
""",
    [r"""Write the evaluation first: given $P$ candidate weight vectors, each one's mean return over a few starts,
all simulated in one batched environment. Why should every candidate of an iteration face the same starts?""",
     r"""One `BatchedCartPole(P * M)`, stepped 250 times; after `reset()`, copy the first $M$ starts to every block of
$M$ (`env.state = env.state[:M].repeat(P, 1)`) and repeat each candidate $M$ times
(`repeat_interleave`). Return = the number of steps the pole stayed up (count while not yet terminated; ignore
what happens after, the environment resets itself). One iteration: $N$ directions $\delta_j \sim \mathcal N(0, I)$;
returns $r^+_j, r^-_j$ of $w \pm \nu\delta_j$; keep the $b$ directions with the largest $\max(r^+_j, r^-_j)$;
$w \leftarrow w + \frac{\alpha}{b\,\sigma_r}\sum_{\text{kept}} (r^+_j - r^-_j)\,\delta_j$, with
$\sigma_r$ the standard deviation of the kept returns.""",
     r"""$N = 16$ directions, $b = 8$ kept, $\nu = 0.05$, $\alpha = 0.05$, 16 starts per candidate, 40 iterations:
32 candidates × 16 starts × 250 steps × 40 = 5.1 million is just over the budget, so use 38 iterations, or fewer
starts."""],
    r"""
def ars_balance(seed=0, iterations=38, directions=16, keep=8, step=0.05, nu=0.05, starts=16):
    draws = np.random.default_rng(seed)

    @torch.no_grad()
    def returns(candidates, run):
        '''Mean number of steps each candidate (P, 4) keeps the pole up, all P x starts robots stepped together.'''
        P = len(candidates)
        env = BatchedCartPole(P * starts, task="balance", seed=int(draws.integers(2**31)))
        env.reset()
        env.state = env.state[:starts].repeat(P, 1)              # every candidate on the same starts
        th = torch.as_tensor(candidates, dtype=torch.float32).repeat_interleave(starts, 0)
        up, alive = torch.zeros(P * starts), torch.ones(P * starts, dtype=torch.bool)
        for _ in range(250):
            _, _, terminated, _, _ = env.step((th * env.state).sum(1, keepdim=True).clamp(-1, 1))
            alive &= ~terminated
            up += alive.float()
        return up.view(P, starts).mean(1).numpy()

    w = np.zeros(4)
    for it in range(iterations):
        d = draws.normal(size=(directions, 4))
        r = returns(np.vstack([w + nu * d, w - nu * d]), it)
        r_plus, r_minus = r[:directions], r[directions:]
        best = np.argsort(np.maximum(r_plus, r_minus))[-keep:]
        sigma = np.concatenate([r_plus[best], r_minus[best]]).std() + 1e-6
        # move along the directions whose two sides differ most, scaled by the spread of the returns
        w = w + step / (keep * sigma) * ((r_plus[best] - r_minus[best])[:, None] * d[best]).sum(0)
    return w
""", "ars_balance")

CELLS += practice_cells("M2.2", "Randomise inside the search", 4, "extend",
    r"""
Your M2.1 policy has seen one robot. Part 15's answer is domain randomisation: train on robots drawn from a family.
In random search that is a change to the evaluation: score the candidates on robots drawn from the family. We
recommend a fresh handful every iteration, so that the search cannot tune itself to a few of them. Write
`ars_robust(family, seed)`, which returns $w$, an array $(4,)$, for the same policy
$a = \operatorname{clip}(w \cdot x, -1, 1)$, searched on robots drawn from `family` (a dict of ranges as Part 15's
`TEST_RANGE`; the delay as integers, both ends included). As in M2.1, scoring every candidate of an iteration on the
same robots and starts keeps the comparison of $w + \nu\delta$ with $w - \nu\delta$ fair and the search less
noisy.

The tests use a family far wider than Part 15's test range: motors from 0.3 to 1.5 times their nominal strength and
delays of 0 to **4** control steps, past the cliff of P15.2 where `K_NOM` has no stable gain at all. Your policy must
hold the pole on at least 905 of 1000 robots drawn from it and on at least 870 of 1000 robots of its
hardest corner (motors of 0.3 to 0.6, three or four steps late), after between 1 and 40 million environment steps
and at most 120 s of search. The tests print what your policy and your M2.1 policy do on both. With the hints'
settings, the same search on Part 15's test range holds 840 to 898 of the family and 622 to 827 of its corner (over
ten seeds), and an M2.1 policy about 600 and 100.
""",
    r"""
def ars_robust(family, seed=0):
    # YOUR CODE HERE: return w, (4,)
    raise NotImplementedError
""",
    r"""
def _tests(fn):
    earlier, kept = globals().get("ars_balance"), []

    def recorded(seed=0):                             # M2.1's search, keeping the policy its own tests find
        kept.append(earlier(seed))
        return kept[-1]
    builds_on("M2.1", earlier and recorded, fn)
""" + _JUDGE_M2 + r"""
    why = "LQR, the planners and PPO are switched off in this mini-project: the policy must come from the search"
    family = {"l": (0.3, 0.9), "mp": (0.05, 0.3), "gain": (0.3, 1.5), "delay": (0, 4)}
    corner = {"l": (0.3, 0.9), "mp": (0.05, 0.3), "gain": (0.3, 0.6), "delay": (3, 4)}
    saved = dict(family)
    Counted.steps = 0
    print("your randomised search (the reference takes about 25 s) ...")
    start = time.perf_counter()
    with switched_off(""" + _OFF_M2 + r""", why), Counted():
        w = fn(dict(family), 0)
    seconds = time.perf_counter() - start
    assert w is not None, "return w, (4,)"
    w = np.asarray(w, dtype=float).reshape(-1)
    assert w.shape == (4,) and np.all(np.isfinite(w)), f"w is 4 finite numbers, got {w}"
    assert Counted.steps <= 40_000_000, f"the search took {Counted.steps:,} environment steps, more than 40 million"
    assert Counted.steps >= 1_000_000, (
        f"the search took {Counted.steps:,} environment steps; a random search that finds its policy takes at least a "
        "million: the policy must come from the search")
    assert seconds <= 120, f"the search took {seconds:.0f} s, more than the 120 s allowed"
    assert family == saved, "the family dict was changed; leave the caller's dict as it was"
    counts = {"family": held(w, family, 1000, 4242), "corner": held(w, corner, 1000, 5151)}
    nominal = {"family": held(kept[0], family, 1000, 4242), "corner": held(kept[0], corner, 1000, 5151)}
    print(f"your policy holds {counts['family']} of 1000 robots of the family and {counts['corner']} of 1000 of its "
          f"hardest corner; your M2.1 policy {nominal['family']} and {nominal['corner']}")
    assert counts["family"] >= 905, (
        f"your policy held the pole on {counts['family']} of 1000 robots of the family; expected at least 905. "
        "Are the robots drawn from the family you were given? If your search sometimes finds a good policy and "
        "sometimes not, its comparisons are noisy: score each candidate on more robots, the same for all")
    assert counts["corner"] >= 870, (
        f"your policy holds {counts['family']} of 1000 robots of the family but only {counts['corner']} of 1000 of its "
        "hardest corner (motors of 0.3 to 0.6, three or four steps late); expected at least 870. Does your "
        "search see robots that weak and that late?")
""",
    [r"""One change to M2.1's search: the robots. What must stay the same between the candidates of one iteration,
and what should change from one iteration to the next?""",
     r"""Draw the iteration's robots once on a small `BatchedCartPole(M)` with `randomize(family)`, then copy its
`params` and `delay` to the big environment, repeated for each candidate (`.repeat(P)`), as you copy the starts. New
robots every iteration, so that the search cannot tune itself to a few of them. The task is harder than M2.1's: more
iterations, and more robots per candidate.""",
     r"""M2.1's settings with 120 iterations and 32 robots per candidate: 32 × 32 × 250 × 120 = 30.7 million steps,
about 25 s. The robots for an iteration: `draw = BatchedCartPole(robots, task="balance", seed=...)`,
`draw.randomize(family)`, then `env.params[name] = draw.params[name].repeat(P)` and
`env.delay = draw.delay.repeat(P)`."""],
    r"""
def ars_robust(family, seed=0, iterations=120, directions=16, keep=8, step=0.05, nu=0.05, robots=32):
    draws = np.random.default_rng(seed)

    @torch.no_grad()
    def returns(candidates):
        P = len(candidates)
        draw = BatchedCartPole(robots, task="balance", seed=int(draws.integers(2**31)))
        draw.randomize(family)                                   # this iteration's robots
        env = BatchedCartPole(P * robots, task="balance", seed=int(draws.integers(2**31)))
        for name in draw.params:
            env.params[name] = draw.params[name].repeat(P)      # every candidate on the same robots
        env.delay = draw.delay.repeat(P)
        env.reset()
        env.state = env.state[:robots].repeat(P, 1)             # and the same starts
        th = torch.as_tensor(candidates, dtype=torch.float32).repeat_interleave(robots, 0)
        up, alive = torch.zeros(P * robots), torch.ones(P * robots, dtype=torch.bool)
        for _ in range(250):
            _, _, terminated, _, _ = env.step((th * env.state).sum(1, keepdim=True).clamp(-1, 1))
            alive &= ~terminated
            up += alive.float()
        return up.view(P, robots).mean(1).numpy()

    w = np.zeros(4)
    for _ in range(iterations):
        d = draws.normal(size=(directions, 4))
        r = returns(np.vstack([w + nu * d, w - nu * d]))
        r_plus, r_minus = r[:directions], r[directions:]
        best = np.argsort(np.maximum(r_plus, r_minus))[-keep:]
        sigma = np.concatenate([r_plus[best], r_minus[best]]).std() + 1e-6
        w = w + step / (keep * sigma) * ((r_plus[best] - r_minus[best])[:, None] * d[best]).sum(0)
    return w
""", "ars_robust")
