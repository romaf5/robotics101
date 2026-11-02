"""Practice · Part 14 · RL for robots: six tasks, from the cart-pole's mirror symmetry to holding a command for several
steps of a vectorised environment that resets itself."""
from common import md, code, practice_cells

PART = 14
CELLS = []

CELLS.append(md(r"""
---
# Part 14 · RL for robots

**What Part 14 taught** (`04_learning_to_act.ipynb`, Part 14): `BatchedCartPole` steps $N$ cart-poles at once in
PyTorch. Its observation is $[p, \cos\theta, \sin\theta, \dot p, \dot\theta]$ ($\theta = 0$ upright, positive
counter-clockwise, which leans the pole to the left), its action a command in $[-1, 1]$ (the cart feels
$20\,a$ newtons times the motor's gain; larger commands are clipped by the environment). An episode
**terminates** when the robot fails and is **truncated** when the clock runs out; an environment that ends resets
itself inside `step`, so the returned observation already belongs to the next episode and `info["final_obs"]` holds
the last one of the old. PPO for continuous actions: a Gaussian policy $\mathcal N(\mu(o), \sigma^2)$ with a learned
log standard deviation shared by all states, the log-probability of the **unclipped** sample, observations
normalised by running statistics (`RunningNorm`), value targets that bootstrap from the critic at a time limit and
not at a failure (`gae`), and the clipped surrogate (`ppo_update`). 14.7: the reward is the specification, and a
symmetry loss built on two mirror maps made the walker's legs share the work.

Conventions: tensors are float32 unless a task says otherwise; a rollout is $(T, N)$, row $t$ for step $t$ of all
$N$ environments.
"""))

CELLS.append(code(r"""
from r101.envs.cartpole import BatchedCartPole, cartpole_dynamics_torch, NOMINAL
from r101.learn.ppo import ActorCritic, RunningNorm, gae, ppo_update, ppo_train
from r101.learn import hub                                  # the shipped checkpoints
torch.set_num_threads(2)
"""))

# ------------------------------------------------------------------------------------------------------ P14.1
CELLS += practice_cells("P14.1", "The cart-pole in a mirror", 1, "derive and verify",
    r"""
The walker of 14.7 learned to share the work between its legs through a symmetry loss, built on two maps that
mirror its observations and actions. The cart-pole has a mirror symmetry too. Reflect the whole scene in a vertical
mirror standing across the middle of the rail (at $p = 0$): the reflection is a cart-pole as well, obeying the same
equations, and the reflection of a motion is a motion. Write `cartpole_mirror(obs, action)`.

* **Receives** `obs`, a tensor $(N, 5)$ of observations $[p, \cos\theta, \sin\theta, \dot p, \dot\theta]$, and
  `action`, a tensor $(N, 1)$ of commands.
* **Returns** `(obs_mirrored, action_mirrored)`, tensors of the same shapes: what the reflected cart-pole
  observes, and the command that pushes it as the reflection of the push.

Work it out on paper first, from the picture and the conventions above. The tests then check it the way the
symmetry loss relies on it: they step many cart-poles, and the reflections of the same cart-poles under the
reflected commands, and compare. Leave the inputs unchanged.
""",
    r"""
def cartpole_mirror(obs, action):
    # YOUR CODE HERE: return (obs_mirrored, action_mirrored)
    raise NotImplementedError
""",
    r"""
def _tests(fn):
    gen = torch.Generator().manual_seed(0)
    n = 64
    states = torch.stack([4 * torch.rand(n, generator=gen) - 2, (2 * torch.rand(n, generator=gen) - 1) * np.pi,
                          4 * torch.rand(n, generator=gen) - 2, 12 * torch.rand(n, generator=gen) - 6], dim=1)
    commands = 2.4 * torch.rand(n, 1, generator=gen) - 1.2               # some beyond the motor's limit of 1

    def observe(s):                                                      # [p, θ, p_dot, θ_dot] -> observation
        return torch.stack([s[:, 0], torch.cos(s[:, 1]), torch.sin(s[:, 1]), s[:, 2], s[:, 3]], dim=1)

    def state_of(o):                                                     # observation -> [p, θ, p_dot, θ_dot]
        return torch.stack([o[:, 0], torch.atan2(o[:, 2], o[:, 1]), o[:, 3], o[:, 4]], dim=1)

    def step(s, a, **physics):                                           # one step of 0.02 s from the states s
        env = BatchedCartPole(len(s), task="swingup", seed=0, x_limit=100.0)    # nothing ends: no resets
        env.set_params(**physics)
        env.reset()
        env.state = s.clone()
        env.step(a)
        return env.state.clone()

    obs = observe(states)
    before = (obs.clone(), commands.clone())
    out = fn(obs, commands)
    assert out is not None and len(out) == 2, "return two things: (obs_mirrored, action_mirrored)"
    m_obs, m_act = (torch.as_tensor(x, dtype=torch.float32) for x in out)
    assert torch.equal(obs, before[0]) and torch.equal(commands, before[1]), (
        "the inputs were changed in place; build new tensors")
    assert m_obs.shape == (n, 5) and m_act.shape == (n, 1), (
        f"shapes: expected (N, 5) and (N, 1), got {tuple(m_obs.shape)} and {tuple(m_act.shape)}")
    right = observe(torch.tensor([[1.0, 0.0, 0.0, 0.0]]))                # a cart 1 m right of the centre, pole up
    got = torch.as_tensor(fn(right, torch.zeros(1, 1))[0], dtype=torch.float32)
    assert not torch.allclose(got, right), (
        "that is the cart-pole itself, unreflected: a cart 1 m to the right of the mirror is reflected 1 m to its "
        "left")
    assert abs(float(got[0, 0]) + 1.0) < 1e-6, (
        f"a cart at p = 1 m is reflected at p = -1 m, not {float(got[0, 0]):+.3f}")
    assert abs(float(got[0, 1]) - 1.0) < 1e-6, (
        "the reflection of an upright pole is upright, so cos θ keeps its value: you turned the pole upside down")
    leaning = observe(torch.tensor([[0.0, 0.3, 0.0, 0.0]]))              # θ = 0.3: leaning to the left
    got = torch.as_tensor(fn(leaning, torch.zeros(1, 1))[0], dtype=torch.float32)
    assert torch.allclose(got[0, 1:3], torch.tensor([np.cos(0.3), -np.sin(0.3)], dtype=torch.float32), atol=1e-6), (
        f"a pole leaning to the left (θ = +0.3) is reflected leaning to the right (θ = -0.3): expected cos θ, sin θ = "
        f"({np.cos(0.3):.3f}, {-np.sin(0.3):.3f}), got ({float(got[0, 1]):.3f}, {float(got[0, 2]):.3f})")
    twice = fn(*(torch.as_tensor(x, dtype=torch.float32) for x in fn(obs, commands)))
    assert torch.allclose(torch.as_tensor(twice[0], dtype=torch.float32), obs, atol=1e-6) and torch.allclose(
        torch.as_tensor(twice[1], dtype=torch.float32), commands, atol=1e-6), (
        "reflecting twice must give back the original observations and commands")
    for physics in ({}, {"l": 0.8, "mp": 0.25, "gain": 0.7}):
        stepped = observe(step(states, commands, **physics))                       # step, then reflect
        want = torch.as_tensor(fn(stepped, commands)[0], dtype=torch.float32)
        got = observe(step(state_of(m_obs), m_act, **physics))                     # reflect, then step
        if not torch.allclose(got, want, atol=1e-4):
            if torch.allclose(observe(step(state_of(m_obs), -m_act, **physics)), want, atol=1e-4):
                raise AssertionError("the reflected cart-pole was pushed the wrong way: in the mirror a push to the "
                                     "right is a push to the left")
            names = ["p", "cos θ", "sin θ", "p_dot", "θ_dot"]
            worst = [names[j] for j in range(5) if not torch.allclose(got[:, j], want[:, j], atol=1e-4)]
            raise AssertionError(
                f"after one step, the reflection of the motion and the motion of the reflection differ in {worst}"
                + (f" (physics {physics})" if physics else "") + ": reflect every quantity that changes sign in "
                "the mirror, the rates of change included")
""",
    [r"""Draw the cart-pole and its reflection side by side. For each of the five observed numbers, ask: does the
mirror change it, and how? Then the command.""",
     r"""A reflection swaps left and right. A position along the rail changes sign, and so does a velocity along
it. The pole's lean, measured counter-clockwise from upright, changes sign too, so $\sin\theta$ and $\dot\theta$
flip, while $\cos\theta$, which only says how high the tip is, stays. A force along the rail flips with the
positions.""",
     r"""`obs * torch.tensor([-1.0, 1.0, -1.0, -1.0, -1.0])` and `-action`."""],
    r"""
def cartpole_mirror(obs, action):
    # p, sin θ, p_dot and θ_dot change sign in the mirror; cos θ (how high the tip is) does not; the push flips
    flip = torch.tensor([-1.0, 1.0, -1.0, -1.0, -1.0], dtype=obs.dtype)
    return obs * flip, -action
""", "cartpole_mirror")

# ------------------------------------------------------------------------------------------------------ P14.2
CELLS += practice_cells("P14.2", "Episodes that end inside a rollout", 1, "implement",
    r"""
`ppo_train` logs the return and length of every episode that ends, read from `info["episode_return"]` and
`info["episode_length"]`. Not every vectorised environment keeps such counters (a wrapper may hide them, a real
robot has none), and then the learner counts for itself from what a rollout records. Write
`finished_episodes(rewards, terminated, truncated, running_return, running_length)`.

* **Receives** `rewards`, `terminated`, `truncated`: tensors $(T, N)$ of a rollout, as `ppo_train` collects them.
  An environment whose episode ends at row $t$ is in a new episode from row $t + 1$. `running_return` and
  `running_length`, tensors $(N,)$: the return and the number of steps so far of the episode each environment is
  in when the rollout starts (an episode can begin in an earlier rollout).
* **Returns** `(episodes, running_return, running_length)`. `episodes` is a list with one tuple
  `(env, row, ret, length, failed)` per episode that ends in the rollout: its environment, the row at which it
  ended, the sum of all its rewards (those before the rollout included), its number of steps, and `True` if it
  terminated, `False` if it was truncated. Order them by row, and by environment within a row; use Python numbers
  (`int`, `float`, `bool`). Then the running return and length after the last row, for the next rollout (0 for an
  environment whose episode ended at the last row), as tensors $(N,)$.

Leave the inputs unchanged.
""",
    r"""
def finished_episodes(rewards, terminated, truncated, running_return, running_length):
    # YOUR CODE HERE: return (episodes, running_return, running_length)
    raise NotImplementedError
""",
    r"""
def _tests(fn):
    F_, T_ = False, True
    rewards = torch.tensor([[1.0, 0.5, 2.0], [1.0, 0.5, 2.0], [1.0, 0.5, 2.0], [1.0, 0.5, 2.0], [1.0, 0.5, 2.0]])
    rewards = rewards * torch.tensor([[1.0], [2.0], [3.0], [4.0], [5.0]])          # row t pays (t + 1) times more
    terminated = torch.tensor([[F_, F_, F_], [T_, F_, F_], [F_, F_, F_], [F_, F_, T_], [F_, F_, F_]])
    truncated = torch.tensor([[F_, F_, F_], [F_, F_, F_], [F_, F_, F_], [T_, F_, F_], [F_, F_, T_]])
    running_return, running_length = torch.tensor([10.0, 0.0, 7.0]), torch.tensor([4, 0, 3])
    inputs = (rewards, terminated, truncated, running_return, running_length)
    before = [x.clone() for x in inputs]
    out = fn(*inputs)
    assert out is not None and len(out) == 3, "return three things: (episodes, running_return, running_length)"
    episodes, ret_after, len_after = out
    assert all(torch.equal(a, b) for a, b in zip(before, inputs)), "the inputs were changed in place; build new tensors"
    episodes = [tuple(e) for e in episodes]
    want = [(0, 1, 13.0, 6, True), (0, 3, 7.0, 2, False), (2, 3, 27.0, 7, True), (2, 4, 10.0, 1, False)]
    assert len(episodes) == 4, f"four episodes end in this rollout (environment 0 twice, 2 twice); got {len(episodes)}"
    assert [e[:2] for e in episodes] == [e[:2] for e in want], (
        f"expected the episodes in the order (env, row) {[e[:2] for e in want]}: by row, then by environment; got "
        f"{[tuple(e[:2]) for e in episodes]}")
    assert all(isinstance(e[1], int) and isinstance(e[3], int) and isinstance(e[4], bool) for e in episodes), (
        "use Python numbers in the tuples: int for env, row and length, float for the return, bool for failed")
    first = episodes[0]
    assert not np.isclose(first[2], 3.0), (
        "environment 0's first episode began before this rollout (running_return 10, running_length 4): its "
        "return and length include what it had earned before")
    assert first[3] != 5, (
        "environment 0's first episode had 4 steps before the rollout and 2 in it (rows 0 and 1): length 6, not 5. "
        "The step at which an episode ends is one of its steps")
    assert not np.isclose(episodes[1][2], 20.0), (
        "environment 0's second episode (rows 2 and 3) counted the first one's rewards too: after an episode ends, "
        "the next starts from 0")
    for got, w in zip(episodes, want):
        assert got[0] == w[0] and got[1] == w[1] and np.isclose(got[2], w[2]) and got[3] == w[3] and got[4] == w[4], (
            f"the episode of environment {w[0]} ending at row {w[1]}: expected (return, length, failed) = "
            f"{w[2:]}, got {tuple(got[2:])}")
    ret_after, len_after = torch.as_tensor(ret_after, dtype=torch.float32), torch.as_tensor(len_after)
    assert torch.allclose(ret_after, torch.tensor([5.0, 7.5, 0.0])), (
        f"running return after the rollout: expected [5, 7.5, 0] (environment 0 is one step into a new episode, 1 "
        f"never ended, 2 ended at the last row), got {ret_after.tolist()}")
    assert torch.equal(len_after.long(), torch.tensor([1, 5, 0])), (
        f"running length after the rollout: expected [1, 5, 0], got {len_after.tolist()}")
    term, trunc = torch.zeros(3, 2, dtype=torch.bool), torch.zeros(3, 2, dtype=torch.bool)
    term[0, 1], trunc[2, 0] = True, True                       # environment 1 ends first, environment 0 last
    out = fn(torch.ones(3, 2), term, trunc, torch.zeros(2), torch.zeros(2, dtype=torch.long))
    order = [tuple(e)[:2] for e in out[0]]
    assert order == [(1, 0), (0, 2)], (
        f"environment 1 ends at row 0 and environment 0 at row 2: list them in that order, by row first; got "
        f"(env, row) {order}")
    nothing = fn(torch.ones(3, 2), torch.zeros(3, 2, dtype=torch.bool), torch.zeros(3, 2, dtype=torch.bool),
                 torch.tensor([1.0, 2.0]), torch.tensor([1, 2]))
    assert list(nothing[0]) == [] and torch.allclose(torch.as_tensor(nothing[1], dtype=torch.float32),
                                                       torch.tensor([4.0, 5.0])), (
        "a rollout in which nothing ends: no episodes, and the running returns grow by the rewards")
""",
    [r"""Walk down the rows. Each environment carries a running return and length; what happens to them at a row
where its episode ends, and at the row after?""",
     r"""At every row add the row's rewards and one step to every environment's running counters (the ending step
belongs to the episode it ends). Then, for each environment whose episode ended at that row, record the tuple, and
set its counters to 0 for the new episode.""",
     r"""`ret = running_return.clone(); length = running_length.clone()`; for each row `t`: `ret = ret +
rewards[t]; length = length + 1; ended = terminated[t] | truncated[t]`; append `(i, t, float(ret[i]),
int(length[i]), bool(terminated[t, i]))` for `i in ended.nonzero().flatten().tolist()`; then
`ret = torch.where(ended, torch.zeros_like(ret), ret)` and the same for `length`."""],
    r"""
def finished_episodes(rewards, terminated, truncated, running_return, running_length):
    ret, length, episodes = running_return.clone(), running_length.clone(), []
    for t in range(rewards.shape[0]):
        ret, length = ret + rewards[t], length + 1        # the step at which an episode ends still belongs to it
        ended = terminated[t] | truncated[t]
        for i in ended.nonzero().flatten().tolist():
            episodes.append((i, t, float(ret[i]), int(length[i]), bool(terminated[t, i])))
        ret = torch.where(ended, torch.zeros_like(ret), ret)            # the next row starts a new episode
        length = torch.where(ended, torch.zeros_like(length), length)
    return episodes, ret, length
""", "finished_episodes")

# ------------------------------------------------------------------------------------------------------ P14.3
CELLS += practice_cells("P14.3", "Squash, don't clip", 2, "derive and verify",
    r"""
The PPO of 14.3 lets its Gaussian draw any real number and leaves the clipping to the environment. Many robot
learners squash instead: they draw $u \sim \mathcal N(\mu, \sigma^2)$ and send $a = \tanh(u)$, which always lies
in $(-1, 1)$. Then the policy's log-probability must be that of $a$, not of $u$. Write
`squashed_log_prob(mu, log_std, u)`.

* **Receives** `mu`, a tensor $(B, d)$ of means; `log_std`, a tensor $(d,)$ of log standard deviations (shared by
  the batch); `u`, a tensor $(B, d)$ of samples **before** the squash.
* **Returns** a tensor $(B,)$: the log of the probability density of the action $a = \tanh(u)$, the $d$
  components drawn independently.

It must work in the precision it is given (float32 or float64) and stay finite and accurate for $|u|$ up to 20 in
float32, where $\tanh(u)$ rounds to exactly $\pm 1$: an action at the motor's limit is common once a policy has
learned to push hard. `torch.distributions`' transformed distributions (`TransformedDistribution`, `TanhTransform`)
are switched off while your function runs; `Normal` is fine. The tests check that your density integrates to 1 over
$(-1, 1)$ and compare it with values worked out offline.
""",
    r"""
def squashed_log_prob(mu, log_std, u):
    # YOUR CODE HERE: the log-density of a = tanh(u), shape (B,)
    raise NotImplementedError
""",
    r"""
def _tests(fn):
    off = ["TransformedDistribution", "TanhTransform", "torch.distributions.TransformedDistribution",
           "torch.distributions.transforms.TanhTransform",
           "torch.distributions.transformed_distribution.TransformedDistribution"]
    why = "torch.distributions' transformed distributions are switched off in this task: derive the density yourself"
    def call(*args):
        with switched_off(off, why):
            out = fn(*args)
        assert out is not None, "return the log-densities, one per row"
        return torch.as_tensor(out)
    mu = torch.tensor([[0.3, -0.2], [0.0, 0.5], [-1.0, 1.0], [9.0, -10.5], [19.5, -18.2]])
    log_std = torch.tensor([-0.4, 0.2])
    u = torch.tensor([[0.5, -0.1], [1.5, -2.0], [-3.0, 4.0], [9.0, -11.0], [20.0, -18.0]])
    before = (mu.clone(), log_std.clone(), u.clone())
    got = call(mu, log_std, u)
    assert all(torch.equal(a, b) for a, b in zip(before, (mu, log_std, u))), "the inputs were changed in place"
    assert got.shape == (5,), (f"one log-density per row, shape (5,); got {tuple(got.shape)}"
                               + (": add up the d independent components" if got.shape == (5, 2) else ""))
    gauss = torch.distributions.Normal(mu, log_std.exp()).log_prob(u).sum(-1)       # the density of u alone
    assert not torch.allclose(got[:3], gauss[:3], atol=1e-4), (
        "that is the log-density of u, not of the action a = tanh(u): the squash crowds the probability of large "
        "|u| into a sliver near ±1, and the density of a must account for how much it stretches or squeezes")
    assert torch.isfinite(got).all(), (
        f"{(~torch.isfinite(got)).sum().item()} of the values are inf or nan, at rows "
        f"{(~torch.isfinite(got)).nonzero().flatten().tolist()} "
        "(|u| up to 20 in float32): there tanh(u) is exactly ±1 and 1 - tanh(u)² is 0. Write the log of that factor "
        "without computing tanh(u) first")
    want = torch.tensor([-1.435527, -1.875475, 2.127634, 35.505744, 71.297935])     # worked out offline in float64
    if torch.allclose(got[:3], 2 * gauss[:3] - want[:3], atol=1e-3):
        raise AssertionError("the correction has the wrong sign: dividing a density by |da/du| subtracts log|da/du|")
    assert torch.allclose(got[:3], want[:3], atol=1e-4), (
        f"rows 0 to 2: expected {want[:3].tolist()}, got {got[:3].tolist()}")
    assert torch.allclose(got[3:], want[3:], rtol=1e-4), (
        f"rows 3 and 4 (|u| from 9 to 20): expected {want[3:].tolist()}, got {got[3:].tolist()}: an approximation "
        "such as log(1 - a² + eps) loses accuracy at the motor's limit")
    a = torch.linspace(-1, 1, 200_001, dtype=torch.float64)[1:-1]                    # the action's whole range
    for m, s in ((0.3, -0.7), (-0.8, 0.3)):
        density = call(torch.full((len(a), 1), m, dtype=torch.float64), torch.tensor([s], dtype=torch.float64),
                       torch.atanh(a)[:, None]).exp()
        mass = float((density * (a[1] - a[0])).sum())
        assert abs(mass - 1) < 2e-3, (f"for mu = {m}, log_std = {s} the density of a integrates to {mass:.4f} over "
                                      "(-1, 1), not 1")
    d64 = call(mu.double(), log_std.double(), u.double())
    assert d64.dtype == torch.float64 and torch.allclose(d64, want.double(), atol=1e-5), (
        "in float64 the result should be float64 and agree with the offline values to 1e-5")
""",
    [r"""$a = \tanh(u)$ is a change of variables. How does a density change when the variable is stretched or
squeezed, and by how much does $\tanh$ squeeze near $u = 0$ and near $|u| = 10$?""",
     r"""$\log p(a) = \sum_j \big[\log \mathcal N(u_j; \mu_j, \sigma_j^2) - \log(1 - \tanh^2 u_j)\big]$, since
$da/du = 1 - \tanh^2 u$. In float32 $\tanh(20)$ is exactly 1: rewrite $\log(1 - \tanh^2 u)$ as a function of $u$
that never forms $1 - \tanh^2 u$.""",
     r"""$1 - \tanh^2 u = 4 / (e^u + e^{-u})^2$, so
$\log(1 - \tanh^2 u) = 2(\log 2 - u - \operatorname{softplus}(-2u))$, exact for every $u$; `F.softplus` is
computed stably. The Gaussian part:
`-0.5 * ((u - mu) / log_std.exp())**2 - log_std - 0.5 * math.log(2 * math.pi)`."""],
    r"""
def squashed_log_prob(mu, log_std, u):
    gaussian = -0.5 * ((u - mu) / log_std.exp()) ** 2 - log_std - 0.5 * math.log(2 * math.pi)
    # log|da/du| = log(1 - tanh(u)^2) = 2 (log 2 - u - softplus(-2u)): never forms 1 - tanh^2, so finite at |u| = 20
    log_squeeze = 2 * (math.log(2.0) - u - F.softplus(-2 * u))
    return (gaussian - log_squeeze).sum(-1)
""", "squashed_log_prob")

# ------------------------------------------------------------------------------------------------------ P14.4
CELLS += practice_cells("P14.4", "PPO's gradient, by hand", 2, "derive and verify",
    r"""
`ppo_update` minimises the clipped surrogate

$$L = -\frac{1}{B}\sum_{i=1}^{B}
\min\!\big(r_i \hat A_i,\ \operatorname{clip}(r_i, 1 - \epsilon, 1 + \epsilon)\,\hat A_i\big),
\qquad r_i = \frac{\pi(a_i \mid o_i)}{\pi_\text{old}(a_i \mid o_i)},$$

with $\pi$ the Gaussian of 14.3, $\mathcal N(\mu_i, \operatorname{diag}\sigma^2)$, $\sigma = e^{\texttt{log\_std}}$
shared by all states. Autograd computes its gradient for you. Derive it instead: the formula says exactly which
samples teach the policy something and which teach it nothing. Write
`surrogate_grads(mu, log_std, actions, old_log_probs, advantages, clip)`.

* **Receives** float64 tensors: `mu` $(B, d)$, the policy's means at the batch's states (the gradient with respect
  to them is what flows back into the network); `log_std` $(d,)$; `actions` $(B, d)$, the stored (unclipped)
  actions; `old_log_probs` $(B,)$; `advantages` $(B,)$, used as given (not normalised); and the number `clip`
  ($\epsilon$).
* **Returns** `(grad_mu, grad_log_std)`: $\partial L / \partial \mu$, shape $(B, d)$, and
  $\partial L / \partial\,\texttt{log\_std}$, shape $(d,)$.

Automatic differentiation is switched off while your function runs (`backward`, `torch.autograd`, `torch.func`).
The tests compare your gradients with autograd's afterwards, to about $10^{-8}$, on batches that include samples on
both sides of the clip, with both signs of the advantage, and some within $10^{-7}$ of the clip's edges (no sample
sits exactly on an edge, where $L$ has a kink).
""",
    r"""
def surrogate_grads(mu, log_std, actions, old_log_probs, advantages, clip):
    # YOUR CODE HERE: return (grad_mu (B, d), grad_log_std (d,)), derived by hand
    raise NotImplementedError
""",
    r"""
def _tests(fn):
    Normal = torch.distributions.Normal
    off = ["torch.autograd.grad", "torch.autograd.backward", "torch.Tensor.backward", "torch.func.grad",
           "torch.func.grad_and_value", "torch.func.vjp", "torch.func.jvp", "torch.func.jacrev", "torch.func.jacfwd",
           "torch.func.hessian", "torch.autograd.functional.jacobian", "torch.autograd.functional.vjp",
           "torch.autograd.functional.jvp", "torch.autograd.functional.hessian", "torch.autograd.forward_ad.make_dual"]

    def call(*args):
        with switched_off(off, "automatic differentiation is switched off in this task: derive the gradient"):
            out = fn(*args)
        assert out is not None and len(out) == 2, "return two tensors: (grad_mu, grad_log_std)"
        return tuple(torch.as_tensor(x, dtype=torch.float64) for x in out)

    def autograd(mu, log_std, actions, old, adv, clip, kind="ppo"):        # the judge, and some wrong objectives
        mu, log_std = mu.clone().requires_grad_(), log_std.clone().requires_grad_()
        log_prob = Normal(mu, log_std.exp()).log_prob(actions).sum(-1)
        r = (log_prob - old).exp()
        if kind == "ppo":
            loss = -torch.min(r * adv, r.clamp(1 - clip, 1 + clip) * adv).mean()
        elif kind == "no clip":
            loss = -(r * adv).mean()
        elif kind == "either side":                                        # zero whenever r leaves the band
            loss = -torch.where((r - 1).abs() <= clip, r * adv, r.detach() * adv).mean()
        else:                                                              # "no ratio": log π in place of r
            active = (torch.min(r * adv, r.clamp(1 - clip, 1 + clip) * adv) == r * adv).detach()
            loss = -(active * adv * log_prob).mean()
        loss.backward()
        return mu.grad, log_std.grad

    def batch(ratios, adv, d, seed):
        g = torch.Generator().manual_seed(seed)
        mu = torch.randn(len(ratios), d, generator=g, dtype=torch.float64)
        log_std = 0.4 * torch.randn(d, generator=g, dtype=torch.float64)
        actions = mu + log_std.exp() * torch.randn(len(ratios), d, generator=g, dtype=torch.float64)
        old = Normal(mu, log_std.exp()).log_prob(actions).sum(-1) - torch.log(ratios)   # so that r_i = ratios[i]
        return mu, log_std, actions, old, adv

    near = lambda a, b: torch.allclose(a, b, rtol=1e-7, atol=1e-10)
    ratios = torch.tensor([0.5, 0.7, 0.95, 1.05, 1.3, 1.6, 0.75, 1.25, 1.2 + 1e-7, 0.8 - 1e-7, 1.2 - 1e-7, 0.8 + 1e-7],
                          dtype=torch.float64)
    adv = torch.tensor([1.0, -1.0, 0.5, -0.5, 2.0, -2.0, 1.5, -1.5, 1.0, -1.0, 1.0, -1.0], dtype=torch.float64)
    args = batch(ratios, adv, 2, 0)
    before = [x.clone() for x in args]
    got_mu, got_ls = call(*args, 0.2)
    assert all(torch.equal(a, b) for a, b in zip(before, args)), "the inputs were changed in place"
    assert got_mu.shape == (12, 2) and got_ls.shape == (2,), (
        f"shapes: grad_mu (B, d) = (12, 2) and grad_log_std (d,) = (2,); got {tuple(got_mu.shape)}, "
        f"{tuple(got_ls.shape)}")
    want_mu, want_ls = autograd(*args, 0.2)
    if near(got_mu, -want_mu):
        raise AssertionError("that is the gradient of the objective; L is the loss ppo_update minimises, its negative")
    if near(got_mu, len(ratios) * want_mu):
        raise AssertionError("the gradient is B times too large: L averages over the batch")
    for kind, message in [("no clip", "the clip is missing: a sample whose ratio has passed 1 + ε with a positive "
                                      "advantage (or 1 - ε with a negative one) contributes nothing"),
                          ("either side", "every sample whose ratio left [1 - ε, 1 + ε] was given a zero gradient, but "
                                          "the min keeps the unclipped term on one side: a negative advantage with "
                                          "r > 1 + ε (or a positive one with r < 1 - ε) still pulls"),
                          ("no ratio", "the factor r_i is missing: the gradient of r_i is r_i times the gradient of "
                                       "log π(a_i), not the gradient of log π alone")]:
        wrong_mu, _ = autograd(*args, 0.2, kind)
        if near(got_mu, wrong_mu) and not near(wrong_mu, want_mu):
            raise AssertionError(message)
    if not near(got_mu[8:], want_mu[8:]) and near(got_mu[:8], want_mu[:8]):
        raise AssertionError("right away from the clip's edges, wrong within 1e-7 of them: finite differences step "
                             "across the kink there. Derive the gradient instead")
    assert near(got_mu, want_mu), (f"grad_mu differs from autograd's by up to {(got_mu - want_mu).abs().max():.2e}; "
                                   f"rows {((got_mu - want_mu).abs() > 1e-9).any(1).nonzero().flatten().tolist()}")
    assert near(got_ls, want_ls), (
        f"grad_mu is right but grad_log_std is {got_ls.tolist()}, not {want_ls.tolist()}: how does log N(a; μ, σ) "
        "change with log σ, per dimension?")
    g = torch.Generator().manual_seed(7)
    ratios = torch.exp(0.3 * torch.randn(4096, generator=g, dtype=torch.float64))
    adv = torch.randn(4096, generator=g, dtype=torch.float64)
    args = batch(ratios, adv, 3, 1)
    for clip in (0.1, 0.3):
        got_mu, got_ls = call(*args, clip)
        want_mu, want_ls = autograd(*args, clip)
        assert near(got_mu, want_mu) and near(got_ls, want_ls), (
            f"a random batch of 4096 samples, d = 3, clip {clip}: the gradients differ from autograd's by up to "
            f"{max((got_mu - want_mu).abs().max(), (got_ls - want_ls).abs().max()):.2e}")
""",
    [r"""Two steps of the chain rule: $\partial L / \partial r_i$, which the min and the clip decide, then
$\partial r_i / \partial \mu$ and $\partial r_i / \partial \log\sigma$, which the Gaussian decides. For the first,
ask for each sign of $\hat A_i$ which of the two terms the min picks.""",
     r"""$\partial r_i / \partial\theta = r_i\,\partial \log\pi(a_i) / \partial\theta$, with
$\partial \log\pi / \partial \mu_{ij} = (a_{ij} - \mu_{ij})/\sigma_j^2$ and
$\partial \log\pi / \partial \log\sigma_j = (a_{ij} - \mu_{ij})^2/\sigma_j^2 - 1$. The min keeps $r_i\hat A_i$ (whose
derivative in $r_i$ is $\hat A_i$) unless the ratio has moved past the clip in the direction the advantage
rewards: $r_i > 1 + \epsilon$ with $\hat A_i > 0$, or $r_i < 1 - \epsilon$ with $\hat A_i < 0$; there the term is a
constant.""",
     r"""`log_prob` from the Gaussian formula, `r = (log_prob - old_log_probs).exp()`,
`frozen = ((adv > 0) & (r > 1 + clip)) | ((adv < 0) & (r < 1 - clip))`,
`w = torch.where(frozen, 0, -adv * r) / B`; then `grad_mu = w[:, None] * (actions - mu) / sigma**2` and
`grad_log_std = (w[:, None] * ((actions - mu)**2 / sigma**2 - 1)).sum(0)`."""],
    r"""
def surrogate_grads(mu, log_std, actions, old_log_probs, advantages, clip):
    sigma = log_std.exp()
    z = (actions - mu) / sigma
    log_prob = (-0.5 * z**2 - log_std - 0.5 * math.log(2 * math.pi)).sum(-1)
    r = (log_prob - old_log_probs).exp()
    # the min keeps the constant clipped term once the ratio has moved past the clip in the direction the
    # advantage rewards: those samples teach the policy nothing; the others pull with -A_i * r_i / B on log π
    frozen = ((advantages > 0) & (r > 1 + clip)) | ((advantages < 0) & (r < 1 - clip))
    w = torch.where(frozen, torch.zeros_like(r), -advantages * r) / len(r)
    grad_mu = w[:, None] * z / sigma                                    # d log π / d μ = (a - μ) / σ²
    grad_log_std = (w[:, None] * (z**2 - 1)).sum(0)                     # d log π / d log σ = (a - μ)² / σ² - 1
    return grad_mu, grad_log_std
""", "surrogate_grads")

# ------------------------------------------------------------------------------------------------------ P14.5
CELLS += practice_cells("P14.5", "A collector that teaches the critic the wrong thing", 3, "debug",
    r"""
A colleague replaced the collection step of `ppo_train` by the function below: it runs the policy for `n_steps` in
every environment and returns the rollout PPO learns from, and the observation to continue from. With it, PPO
learns the swing-up far worse than with the library's loop. The batch must hold, for every row $t$ and environment:

* `obs`: the network's input at that step, the observation normalised by `obs_norm`, whose running statistics
  must describe the observations the environment returns (updated with them at every step, before acting, as
  `ppo_train` does);
* `actions`, `log_probs`: the action the Gaussian policy drew and its log-probability (the environment clips the
  command itself);
* `values`: the critic's value of `obs`; `rewards`, `terminated`, `truncated`: what the step returned;
* `next_values`: the critic's value of the state the step reached.

There are **three** bugs. Delete the first line, run the tests, and fix them one by one; the tests report what the
batch holds that it should not, not where the mistake is. Keep the function's structure and signature;
`ppo_train` is not needed (and does not help).
""",
    r"""
@torch.no_grad()
def collect(env, model, obs_norm, obs, n_steps):
    raise NotImplementedError("delete this line, run the tests, then find and fix the three bugs below")
    T, N = n_steps, env.n
    batch = {k: torch.zeros(T, N) for k in ("log_probs", "values", "rewards", "next_values")}
    batch["obs"], batch["actions"] = torch.zeros(T, N, env.obs_dim), torch.zeros(T, N, env.act_dim)
    batch["terminated"], batch["truncated"] = (torch.zeros(T, N, dtype=torch.bool) for _ in range(2))
    for t in range(T):
        x = obs_norm(obs)
        obs_norm.update(x)
        dist = model.dist(x)
        action = dist.sample().clamp(-1.0, 1.0)                    # the motor's limit
        batch["obs"][t], batch["actions"][t] = x, action
        batch["log_probs"][t], batch["values"][t] = dist.log_prob(action).sum(-1), model.value(x)
        obs, batch["rewards"][t], batch["terminated"][t], batch["truncated"][t], info = env.step(action)
    # each step reached the state the next row starts from; the last row reached obs
    batch["next_values"][:-1] = batch["values"][1:]
    batch["next_values"][-1] = model.value(obs_norm(obs))
    return batch, obs
""",
    r"""
def _tests(fn):
    import copy

    class Recorder:                                          # passes everything through and remembers each step
        def __init__(self, env):
            self.env, self.steps = env, []
            self.n, self.obs_dim, self.act_dim, self.device = env.n, env.obs_dim, env.act_dim, env.device

        def reset(self, env_ids=None):
            return self.env.reset(env_ids)

        def step(self, action):
            out = self.env.step(action)
            self.steps.append([x.clone() for x in out[:4]] + [{k: v.clone() for k, v in out[4].items()}])
            return out

    torch.manual_seed(0)
    env = Recorder(BatchedCartPole(64, task="swingup", seed=0, episode_steps=20))
    model, norm = ActorCritic(5, 1), RunningNorm(5)                  # an untrained policy: standard deviation 1
    first = env.reset()
    out = fn(env, model, norm, first, 48)
    assert out is not None and len(out) == 2, "return two things: (batch, obs)"
    batch, last = out
    shapes = {"obs": (48, 64, 5), "actions": (48, 64, 1), "log_probs": (48, 64), "values": (48, 64),
              "rewards": (48, 64), "next_values": (48, 64), "terminated": (48, 64), "truncated": (48, 64)}
    for k, s in shapes.items():
        assert k in batch and tuple(batch[k].shape) == s, f"batch[{k!r}] should have shape {s}"
    seen = torch.cat([first[None], torch.stack([s[0] for s in env.steps[:-1]])])   # what the policy acted on
    flat = seen.reshape(-1, 5)
    if not torch.allclose(norm.mean, flat.mean(0), atol=1e-3) or not torch.allclose(
            norm.var.sqrt(), flat.std(0, unbiased=False), rtol=0.02, atol=1e-3):
        raise AssertionError(
            f"after collecting, obs_norm's statistics do not describe the observations the environment returned: "
            f"for θ_dot its mean is {norm.mean[4]:.3f} and its standard deviation {norm.var[4].sqrt():.3f}, while "
            f"those observations' are {flat[:, 4].mean():.3f} and {flat[:, 4].std(unbiased=False):.3f}")
    at_limit = (batch["actions"].abs() == 1.0).float().mean().item()
    assert at_limit < 0.01, (
        f"{at_limit:.0%} of the stored actions are exactly ±1, but this policy's Gaussian (standard deviation 1) "
        "draws a value of exactly ±1 essentially never: the batch must hold what the policy drew, and its "
        "log-probability")
    dist = model.dist(batch["obs"].reshape(-1, 5))
    assert torch.allclose(batch["log_probs"].reshape(-1), dist.log_prob(batch["actions"].reshape(-1, 1)).sum(-1),
                          atol=1e-4), "log_probs is not the log-probability of the stored actions under the policy"
    assert torch.allclose(batch["values"], model.value(batch["obs"]), atol=1e-5), (
        "values is not the critic's value of obs")
    assert torch.equal(batch["rewards"], torch.stack([s[1] for s in env.steps])) and torch.equal(
        batch["terminated"], torch.stack([s[2] for s in env.steps])) and torch.equal(
        batch["truncated"], torch.stack([s[3] for s in env.steps])), (
        "rewards, terminated, truncated: as the steps returned them")
    assert torch.equal(last, env.steps[-1][0]), "return the observation the last step returned, to continue from"
    # next_values, judged with a trained critic (the shipped swing-up policy) whose values tell the states apart
    trained, trained_norm = hub.load_ppo("cartpole_nominal.pt")[:2]
    env = Recorder(BatchedCartPole(64, task="swingup", seed=1, episode_steps=20))
    trained_norm = copy.deepcopy(trained_norm)
    batch, _ = fn(env, trained, trained_norm, env.reset(), 48)
    ended = torch.stack([s[2] | s[3] for s in env.steps])
    reached = torch.stack([torch.where((s[2] | s[3])[:, None], s[4]["final_obs"], s[0]) for s in env.steps])
    started = torch.stack([s[0] for s in env.steps])                                 # the returned observations
    with torch.no_grad():
        want, fresh = trained.value(trained_norm(reached)), trained.value(trained_norm(started))
    got = batch["next_values"]
    tol = float(0.02 * want.abs().mean())
    assert torch.allclose(got[~ended], want[~ended], atol=tol), (
        "next_values differs from the critic's value of the state the step reached, at steps where nothing ended")
    if not torch.allclose(got[ended], want[ended], atol=tol):
        raise AssertionError(
            f"at the {int(ended.sum())} steps where an episode was cut by the time limit, next_values averages "
            f"{got[ended].mean():.2f}, which is what the critic gives the first states of the new episodes "
            f"({fresh[ended].mean():.2f}), not the states those steps reached ({want[ended].mean():.2f}): the "
            "targets bootstrap a time limit from the wrong state")
""",
    [r"""Fix them in the order the tests report them. For the first: what does `obs_norm` see, and what should its
statistics be the statistics of? For the second: what did the Gaussian actually draw, and which number must PPO's
ratio compare at the first update?""",
     r"""Bug 1: the normaliser is updated with the already normalised observation, so its statistics drift towards
those of normalised data; update it with `obs`. Bug 2: the action is clipped before it is stored and scored; keep
the sample (the environment clips the command). Bug 3: at a row where an episode ended, the next row starts a new
episode, so `values[t + 1]` is the value of a fresh start, not of where the episode got to.""",
     r"""Inside the loop: `obs_norm.update(obs)` then `x = obs_norm(obs)`; `action = dist.sample()`; after the step,
`ended = terminated | truncated` for that row, `reached = torch.where(ended[:, None], info["final_obs"], obs)`, and
`batch["next_values"][t] = model.value(obs_norm(reached))`; drop the two lines after the loop."""],
    r"""
@torch.no_grad()
def collect(env, model, obs_norm, obs, n_steps):
    T, N = n_steps, env.n
    batch = {k: torch.zeros(T, N) for k in ("log_probs", "values", "rewards", "next_values")}
    batch["obs"], batch["actions"] = torch.zeros(T, N, env.obs_dim), torch.zeros(T, N, env.act_dim)
    batch["terminated"], batch["truncated"] = (torch.zeros(T, N, dtype=torch.bool) for _ in range(2))
    for t in range(T):
        obs_norm.update(obs)                                       # bug 1: the statistics of the raw observations
        x = obs_norm(obs)
        dist = model.dist(x)
        action = dist.sample()                                     # bug 2: keep the sample; the environment clips
        batch["obs"][t], batch["actions"][t] = x, action
        batch["log_probs"][t], batch["values"][t] = dist.log_prob(action).sum(-1), model.value(x)
        obs, batch["rewards"][t], batch["terminated"][t], batch["truncated"][t], info = env.step(action)
        # bug 3: where an episode ended, the next row is a new episode; the step reached info["final_obs"]
        ended = batch["terminated"][t] | batch["truncated"][t]
        reached = torch.where(ended[:, None], info["final_obs"], obs)
        batch["next_values"][t] = model.value(obs_norm(reached))
    return batch, obs
""", "collect")

# ------------------------------------------------------------------------------------------------------ P14.6
CELLS += practice_cells("P14.6", "Hold a command for several steps", 3, "implement",
    r"""
A policy often decides more slowly than the robot's own control loop runs: it sends a command, and the robot holds
it for $k$ control steps (as the walker's PD controller of 14.8 holds a target between decisions). With a
vectorised environment that resets itself inside `step`, holding a command for $k$ steps of every environment at
once is subtle: an environment whose episode ends at the second of $k$ steps goes on, in a new episode, with a
command chosen for the old one. Write `repeat_step(env, action, k)`, which behaves like `env.step` for a step $k$
times as long:

* every environment applies `action` (a tensor $(N, 1)$) for $k$ steps of `env`;
* `reward` $(N,)$: the sum of the rewards of those steps that belong to the episode the call started in;
* `terminated`, `truncated` $(N,)$: whether that episode ended during the $k$ steps, and how;
* `info["final_obs"]` $(N, 5)$: for an environment whose episode ended, its observation at the step that ended
  it (anything elsewhere);
* `obs` $(N, 5)$: for an environment whose episode ended, the first observation of a **fresh** episode that has not
  yet taken a step; for the others, the observation after the $k$ steps.

`env` is a `BatchedCartPole`; `env.reset(ids)` starts fresh episodes in the environments `ids` only (a boolean mask
or indices) and returns the observations of all of them. With `k = 1`, `repeat_step` is exactly `env.step`.
""",
    r"""
def repeat_step(env, action, k):
    # YOUR CODE HERE: return (obs, reward, terminated, truncated, {"final_obs": ...})
    raise NotImplementedError
""",
    r"""
def _tests(fn):
    class Recorder:                                          # passes everything through and remembers each step
        def __init__(self, env):
            self.env, self.log = env, []
            self.n, self.obs_dim, self.act_dim, self.device = env.n, env.obs_dim, env.act_dim, env.device

        def reset(self, env_ids=None):
            self.log.append(("reset", env_ids))
            return self.env.reset(env_ids)

        def step(self, action):
            out = self.env.step(action)
            self.log.append(("step", [x.clone() for x in out[:4]] + [{k: v.clone() for k, v in out[4].items()}]))
            return out

    base = BatchedCartPole(48, task="balance", seed=3, episode_steps=6)
    env = Recorder(base)
    env.reset()
    gen = torch.Generator().manual_seed(1)
    checked_end = checked_mid = 0
    for call in range(6):
        action = 2 * torch.rand(48, 1, generator=gen) - 1
        t_before = base.t.clone()
        env.log.clear()
        out = fn(env, action, 4)
        assert out is not None and len(out) == 5, "return five things, as env.step does"
        obs, reward, terminated, truncated, info = out
        steps = [entry[1] for entry in env.log if entry[0] == "step"]
        assert len(steps) == 4, f"k = 4: call env.step four times per call (you called it {len(steps)} times)"
        assert "final_obs" in info, "info needs final_obs"
        for i in range(48):
            first_end = next((j for j, s in enumerate(steps) if s[2][i] or s[3][i]), None)
            upto = 4 if first_end is None else first_end + 1
            want_r = sum(float(s[1][i]) for s in steps[:upto])
            if first_end is None:
                assert not terminated[i] and not truncated[i], (
                    f"environment {i}'s episode did not end during the call, but terminated or truncated is True")
                assert abs(float(reward[i]) - want_r) < 1e-5, (
                    f"environment {i}: reward {float(reward[i])}, expected {want_r}")
                assert int(base.t[i]) == int(t_before[i]) + 4, (
                    f"environment {i}'s episode did not end, but it was reset: reset only the environments whose "
                    "episode ended")
                assert torch.allclose(obs[i], steps[-1][0][i]), (
                    f"environment {i}: obs should be the observation after the 4 steps")
                checked_mid += 1
                continue
            s = steps[first_end]
            assert bool(terminated[i]) == bool(s[2][i]) and bool(truncated[i]) == bool(s[3][i]), (
                f"environment {i}'s episode ended at step {first_end + 1} of 4 ("
                + ("terminated" if s[2][i] else "truncated") + "): the flags must say so even when the later steps "
                "end nothing")
            if abs(float(reward[i]) - sum(float(x[1][i]) for x in steps)) < 1e-5 and abs(
                    sum(float(x[1][i]) for x in steps) - want_r) > 1e-5:
                raise AssertionError(
                    f"environment {i}'s episode ended at step {first_end + 1} of 4, but its reward also counts the "
                    "steps after that, which belong to the next episode")
            assert abs(float(reward[i]) - want_r) < 1e-5, (
                f"environment {i} (its episode ended at step {first_end + 1} of 4): reward {float(reward[i])}, "
                f"expected {want_r}")
            assert torch.allclose(info["final_obs"][i], s[4]["final_obs"][i]), (
                f"environment {i}: final_obs must be its observation at the step that ended the episode (step "
                f"{first_end + 1} of 4), not a later one")
            assert int(base.t[i]) == 0, (
                f"environment {i}'s episode ended at step {first_end + 1} of 4, and the new one has already run "
                f"{int(base.t[i])} step(s) with a command chosen for the old one: start it afresh")
            assert torch.allclose(obs[i], base._observe()[i]), (
                f"environment {i}: obs should be the first observation of its fresh episode")
            checked_end += 1
    assert checked_end >= 20 and checked_mid >= 20, "test data: too few endings (please report this)"
    twin_a, twin_b = BatchedCartPole(48, task="balance", seed=5, episode_steps=6), BatchedCartPole(
        48, task="balance", seed=5, episode_steps=6)
    twin_a.reset(); twin_b.reset()
    for _ in range(8):
        action = 2 * torch.rand(48, 1, generator=gen) - 1
        got, want = fn(twin_a, action, 1), twin_b.step(action)
        assert all(torch.equal(torch.as_tensor(a), b) for a, b in zip(got[:4], want[:4])), (
            "with k = 1, repeat_step must return exactly what env.step returns")
""",
    [r"""Track, per environment, whether its episode has already ended during this call. What should a step that
comes after the end contribute, and what must happen to that environment once the $k$ steps are done? Then check
your answer against the last rule: with $k = 1$, nothing may differ from `env.step`.""",
     r"""Keep a mask `live` of the environments still in the episode the call started in. At each of the $k$ steps
add the reward where `live`, record `final_obs` and the flags where `live` and the step ended something, then
update `live`. An environment that steps while not `live` is running a new episode under the old command: after
the loop, `env.reset` those. One whose episode ended at the last of the $k$ steps already has a fresh episode
(`env.step` reset it); resetting it again would draw another start.""",
     r"""Inside the loop: `obs, r, term, trunc, info = env.step(action)`; `live = ~(terminated | truncated)`;
`stale |= ~live`; `reward += torch.where(live, r, 0)`; `final_obs = torch.where((live & (term | trunc))[:, None],
info["final_obs"], final_obs)`; `terminated |= live & term`; `truncated |= live & trunc`. After it:
`if stale.any(): obs = env.reset(stale)`."""],
    r"""
def repeat_step(env, action, k):
    n = env.n
    reward = torch.zeros(n)
    terminated, truncated = torch.zeros(n, dtype=torch.bool), torch.zeros(n, dtype=torch.bool)
    stale = torch.zeros(n, dtype=torch.bool)        # stepped on into a new episode with the old command
    final_obs = torch.zeros(n, env.obs_dim)
    for _ in range(k):
        live = ~(terminated | truncated)            # still in the episode this call started in
        stale = stale | ~live
        obs, r, term, trunc, info = env.step(action)
        reward = reward + torch.where(live, r, torch.zeros_like(r))
        final_obs = torch.where((live & (term | trunc))[:, None], info["final_obs"], final_obs)
        terminated, truncated = terminated | (live & term), truncated | (live & trunc)
    if stale.any():
        # those new episodes already ran steps with the old command: start them afresh. An episode that ended at
        # the last step was reset by env.step itself, and a second reset would draw another start
        obs = env.reset(stale)
    return obs, reward, terminated, truncated, {"final_obs": final_obs}
""", "repeat_step")
