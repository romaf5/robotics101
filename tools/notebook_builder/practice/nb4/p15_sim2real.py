"""Practice · Part 15 · Sim-to-real: five tasks, from a delay written into the state to one gain that balances every
robot of a family."""
from common import md, code, practice_cells

PART = 15
CELLS = []

CELLS.append(md(r"""
---
# Part 15 · Sim-to-real

**What Part 15 taught** (`04_learning_to_act.ipynb`, Part 15): the **reality gap** is the difference between the
robot a policy was trained on and the one it runs on; "the real robot" there was a cart-pole with other physics
(sim-to-sim): a pole of 0.8 m and 0.25 kg, a motor with 70% of its force, and two control steps of delay. Gaps come
from masses and geometry, friction, actuators, latency and sensing; one-parameter **sweeps** showed cliffs, and the
parameters interact. **Domain randomisation** trains on robots drawn from a range (`Redrawn` draws new physics every
episode, with `env.randomize`). **System identification** fits the simulator to a log of the robot, there by the
cross-entropy method on the one-step prediction error, one fit per possible delay; a log identifies only what the
motion excites. A **teacher** told the physics and a **student** that infers them from its recent history adapt
online.

Conventions, as in Part 15: `BatchedCartPole`'s physics are the cart mass $m_c$ (1 kg), the pole's mass $m_p$ and
length $l$, the motor's **gain** (the force per unit command, as a fraction of 20 N) and its **delay** (control
steps of 0.02 s before a command reaches the motor). The state is $[p, \theta, \dot p, \dot\theta]$, $\theta = 0$
upright. A linear controller here sends the command $a = -K x$ for the state $x$ (`K` of shape $(1, 4)$), and the
cell below gives the cart-pole linearised about upright with $B$ **per unit command** (so the motor's gain scales
it), and Part 8's LQR gain for the nominal robot, in those units.
"""))

CELLS.append(code(r"""
from r101.envs.cartpole import BatchedCartPole, NOMINAL, DEFAULT_RANGES, MAX_DELAY, cartpole_dynamics_torch
from r101.dynamics import cartpole_dynamics, CartPoleParams
from r101.optimal import discretize, linearize, lqr_infinite
torch.set_num_threads(2)
REAL_ROBOT = {"l": 0.8, "mp": 0.25, "gain": 0.7, "delay": 2}                          # Part 15's real robot
TEST_RANGE = {"l": (0.3, 0.9), "mp": (0.05, 0.3), "gain": (0.6, 1.2), "delay": (0, 2)}   # its test range


def cartpole_AB(l=0.5, mp=0.1, gain=1.0, dt=0.02):
    '''The cart-pole (1 kg cart) linearised about upright at rest for one step of dt: (A (4, 4), B (4, 1)), with B
    per unit command, so x_next = A x + B a for a command a that reaches the motor (no delay).'''
    F = discretize(lambda x, u: cartpole_dynamics(x, u[..., 0], CartPoleParams(mc=1.0, mp=mp, l=l)), dt)
    A, B = linearize(F, np.zeros(4), np.zeros(1))
    return A, 20.0 * gain * B


A_NOM, B_NOM = cartpole_AB()
K_NOM, _ = lqr_infinite(A_NOM, B_NOM, np.diag([1.0, 10.0, 0.1, 0.1]), np.array([[0.1]]))   # Part 8's weights
print("K_NOM =", K_NOM.round(3), "(command per unit of [p, θ, p_dot, θ_dot])")
"""))

# ------------------------------------------------------------------------------------------------------ P15.1
CELLS += practice_cells("P15.1", "A delay is part of the state", 1, "implement",
    r"""
A command that reaches the motor `delay` steps late makes the closed loop depend on the commands still in the
pipe, so the state alone no longer determines what happens next. Put the pipe into the state. With
$x_{t+1} = A x_t + B a_{t-d}$ (no command has arrived before the first, so $a_{t-d} = 0$ while $t < d$) and
$a_t = -K x_t$, write `delayed_closed_loop(A, B, K, delay)`.

* **Receives** `A` $(4, 4)$, `B` $(4, 1)$, `K` $(1, 4)$ (NumPy arrays) and the integer `delay` $d \ge 0$.
* **Returns** the matrix $M$, shape $(4 + d, 4 + d)$, of the closed loop $z_{t+1} = M z_t$, where
  $z_t = [x_t, a_{t-1}, \dots, a_{t-d}]$ (in an order of your choice for the commands): the state followed by the
  $d$ commands sent but not yet arrived. With $d = 0$ it is $A - BK$.

The tests run the loop step by step with a pipe of commands and compare the states with yours, from $z_0 = [x_0,
0, \dots, 0]$, for delays 0 to 4. Its spectral radius then tells whether the delayed loop is stable, which P15.2
uses.
""",
    r"""
def delayed_closed_loop(A, B, K, delay):
    # YOUR CODE HERE: return M, (4 + delay, 4 + delay)
    raise NotImplementedError
""",
    r"""
def _tests(fn):
    def simulate(A, B, K, d, x0, steps):                  # the loop itself, with a pipe of commands
        pipe, x, xs = [np.zeros(1)] * d, x0, [x0]
        for _ in range(steps):
            pipe.append(-K @ x)                          # sent now
            x = A @ x + B @ pipe.pop(0)                  # the one sent d steps ago arrives (zeros at first)
            xs.append(x)
        return np.array(xs)

    rng = np.random.default_rng(0)
    for (l, mp, gain), K in [((0.5, 0.1, 1.0), K_NOM), ((0.8, 0.25, 0.7), rng.normal(0, 1, (1, 4)))]:
        A, B = cartpole_AB(l, mp, gain)
        for d in range(5):
            M = fn(A.copy(), B.copy(), K.copy(), d)
            assert M is not None, "return the matrix M"
            M = np.asarray(M, dtype=float)
            assert M.shape == (4 + d, 4 + d), f"delay {d}: M is (4 + d, 4 + d) = {(4 + d, 4 + d)}, got {M.shape}"
            x0 = rng.normal(0, 0.1, 4)
            want = simulate(A, B, K, d, x0, 12)
            z, got = np.r_[x0, np.zeros(d)], [x0]
            for _ in range(12):
                z = M @ z
                got.append(z[:4])
            got = np.array(got)
            if not np.allclose(got, want, atol=1e-10):
                if d > 0 and np.allclose(got, simulate(A, B, K, d - 1, x0, 12), atol=1e-10):
                    raise AssertionError(
                        f"with delay {d} your loop behaves as with delay {d - 1}: the command that reaches the motor "
                        f"at step t was sent {d} steps earlier, so with delay 1 nothing arrives at step 0 "
                        "(x_1 = A x_0)")
                if np.allclose(got, simulate(A, B, -K, d, x0, 12), atol=1e-10):
                    raise AssertionError("the command is a = -K x: the sign of K is turned round")
                first = int(np.argmax(np.abs(got - want).max(1) > 1e-10))
                raise AssertionError(f"delay {d}: the states first differ from the step-by-step loop at step {first}")
""",
    [r"""Write down what each entry of $z_{t+1}$ is in terms of $z_t$: the new state, the command just sent, and the
commands that move one place along the pipe. Each is linear in $z_t$.""",
     r"""With $z_t = [x_t, a_{t-1}, \dots, a_{t-d}]$: $x_{t+1} = A x_t + B a_{t-d}$ reads the last entry;
the new first command is $a_t = -K x_t$; and $a_{t-1}, \dots, a_{t-d+1}$ shift down one place. For $d = 0$ the
command arrives at once: $A - BK$.""",
     r"""`M = np.zeros((4 + d, 4 + d))`; `M[:4, :4] = A`; `M[:4, 4 + d - 1:] = B` (the oldest command);
`M[4, :4] = -K[0]`; and `M[4 + i, 4 + i - 1] = 1` for `i` from 1 to `d - 1`."""],
    r"""
def delayed_closed_loop(A, B, K, delay):
    if delay == 0:
        return A - B @ K                       # the command arrives at once
    d = delay
    M = np.zeros((4 + d, 4 + d))
    M[:4, :4] = A
    M[:4, 4 + d - 1:] = B                      # the oldest command in the pipe, a_{t-d}, reaches the motor now
    M[4, :4] = -K[0]                           # the command sent now, a_t = -K x_t, enters the pipe
    for i in range(1, d):
        M[4 + i, 4 + i - 1] = 1.0              # the others move one place along
    return M
""", "delayed_closed_loop")

# ------------------------------------------------------------------------------------------------------ P15.2
CELLS += practice_cells("P15.2", "The cliffs of a controller, exactly", 2, "measure",
    r"""
15.2 swept a learned policy's success against each parameter and found cliffs. A linear controller's cliffs can be
computed exactly: the delayed closed loop is stable exactly when the spectral radius of its $M$ (P15.1) is below 1.
Write `stable_gains(K, delay, l=0.5, mp=0.1)`.

* **Receives** a gain `K` $(1, 4)$, a `delay` (an integer) and a robot's pole (`l`, `mp`).
* **Returns** `(g_lo, g_hi)`: the smallest and the largest **motor gain** in $[0.05, 5]$ for which the delayed loop
  of that robot is stable, each to within 0.005 (the stable gains form one interval for the cases tested); `None`
  if no gain in $[0.05, 5]$ is stable. Where the interval reaches an end of $[0.05, 5]$, return that end.

Use your `delayed_closed_loop` (P15.1) and `cartpole_AB`. Then read what your numbers say about `K_NOM`: how much
weaker or stronger than its datasheet may the motor be with no delay, with one step, with two, with three; and how a
softer gain trades the strong motor's side for delay.
""",
    r"""
def stable_gains(K, delay, l=0.5, mp=0.1):
    # YOUR CODE HERE: return (g_lo, g_hi), or None
    raise NotImplementedError
""",
    r"""
def _tests(fn):
    import base64, json
    builds_on("P15.1", globals().get("delayed_closed_loop"), fn)
    K_SOFT = np.array([[-0.0276, 1.8942, -0.1235, 0.3776]])          # a softer gain than K_NOM
    cases = [(K_NOM, 0, 0.5, 0.1), (K_NOM, 1, 0.5, 0.1), (K_NOM, 2, 0.5, 0.1), (K_NOM, 3, 0.5, 0.1),
             (K_SOFT, 0, 0.8, 0.25), (K_SOFT, 2, 0.8, 0.25), (K_SOFT, 4, 0.8, 0.25), (K_NOM, 1, 0.8, 0.25)]
    wants = json.loads(base64.b64decode(          # worked out offline, by bisection on the spectral radius to 1e-6
        "W1swLjEzNDgzLCAyLjcxNjY2XSwgWzAuMTQ3OTEsIDEuMTk4MTVdLCBbMC4xNzA4LCAwLjYyNDQ0XSwgbnVsbCwgWzAuNDQwMzcsIDUu"
        "MF0sIFswLjQ3Mjc0LCAzLjc1MzY5XSwgWzAuNTQ5NzIsIDEuNjE0MTZdLCBbMS40MDU0NCwgMi4xNDQyNl1d"))
    for (K, d, l, mp), want in zip(cases, wants):
        got = fn(K.copy(), d, l=l, mp=mp)
        where = f"delay {d}, l = {l}, mp = {mp}" + (", the softer gain" if K is K_SOFT else ", K_NOM")
        if want is None:
            assert got is None, f"{where}: no motor gain in [0.05, 5] gives a stable loop; return None, got {got}"
            continue
        assert got is not None and len(got) == 2, f"{where}: return (g_lo, g_hi), got {got}"
        lo, hi = (float(g) for g in got)
        if abs(lo - want[0]) > 0.005 and abs(lo / 20 - want[0]) < 0.005:
            raise AssertionError(f"{where}: your lower end is 20 times too large: cartpole_AB's B is already per "
                                 "unit command (20 N each); the motor's gain scales it")
        assert abs(lo - want[0]) <= 0.005 and abs(hi - want[1]) <= 0.005, (
            f"{where}: expected about ({want[0]:.3f}, {want[1]:.3f}), got ({lo:.3f}, {hi:.3f})")
""",
    [r"""The motor's gain scales $B$. For one gain, P15.1's matrix and its eigenvalues say stable or not; find where
that verdict changes as the gain runs from 0.05 to 5.""",
     r"""`A, B = cartpole_AB(l, mp, 1.0)`; a gain `g` gives `delayed_closed_loop(A, g * B, K, delay)`. Scan a fine grid
of gains (a few thousand), mark the stable ones (`np.abs(np.linalg.eigvals(M)).max() < 1`), and take the first and
last; bisection between a stable and an unstable neighbour sharpens an end if you want.""",
     r"""`gains = np.linspace(0.05, 5, 4951)` (steps of 0.001); `stable = [rho(g) < 1 for g in gains]`; if none,
`None`; else `(gains[first stable], gains[last stable])`."""],
    r"""
def stable_gains(K, delay, l=0.5, mp=0.1):
    A, B = cartpole_AB(l, mp, 1.0)
    gains = np.linspace(0.05, 5.0, 4951)                      # steps of 0.001, finer than the 0.005 asked for
    # the motor's gain scales B; stable where every eigenvalue of the delayed loop lies inside the unit circle
    stable = np.array([np.abs(np.linalg.eigvals(delayed_closed_loop(A, g * B, K, delay))).max() < 1 for g in gains])
    if not stable.any():
        return None
    return float(gains[stable][0]), float(gains[stable][-1])
""", "stable_gains")

# ------------------------------------------------------------------------------------------------------ P15.3
CELLS += practice_cells("P15.3", "A randomiser that trains for the wrong robots", 2, "debug",
    r"""
A colleague wrote a randomiser to train a policy across a family of robots. `randomised(env, ranges, seed)` wraps a
`BatchedCartPole` and must keep this contract:

* `reset(env_ids=None)` draws new physics for the environments `env_ids` (all by default; a list of indices or a
  boolean mask) and starts their episodes; no other environment's physics change;
* `step(action)` steps every environment, and each one whose episode ended gets new physics for its next episode;
  no other environment's physics change, so a robot never changes in the middle of an episode;
* each parameter is drawn uniformly from its range `(low, high)`, the delay as an integer from `low` to `high`
  inclusive, with the wrapper's own generator (seeded by `seed`); `ranges` is left unchanged.

Policies trained with it do badly on the robots that matter. Delete the first line, run the tests, and fix the
bugs; the tests run the wrapper for 400 steps with random commands and report what they see. Part 15's `Redrawn` is
switched off while they run.
""",
    r"""
def randomised(env, ranges, seed=0):
    raise NotImplementedError("delete this line, run the tests, then find and fix the bugs below")
    gen = torch.Generator().manual_seed(seed)

    def draw(ids):
        '''New physics for the environments ids (a tensor of indices), drawn from ranges.'''
        for name, (low, high) in ranges.items():
            if name == "delay":
                env.delay = env.delay.clone()
                env.delay[ids] = torch.randint(low, high, (len(ids),), generator=gen)
            else:
                env.params[name] = env.params[name].clone()
                env.params[name][ids] = low + (high - low) * torch.rand(len(ids), generator=gen)

    class Randomised:
        n, obs_dim, act_dim, device = env.n, env.obs_dim, env.act_dim, env.device

        def reset(self, env_ids=None):
            draw(torch.arange(env.n))
            return env.reset(env_ids)

        def step(self, action):
            obs, reward, terminated, truncated, info = env.step(action)
            if (terminated | truncated).any():
                draw(torch.arange(env.n))
            return obs, reward, terminated, truncated, info

    return Randomised()
""",
    r"""
def _tests(fn):
    import copy
    env = BatchedCartPole(64, task="balance", seed=4, episode_steps=25)
    ranges = {"l": (0.3, 0.9), "gain": (0.6, 1.2), "delay": (0, 2)}
    saved = copy.deepcopy(ranges)
    physics = lambda: torch.stack([env.params["l"], env.params["gain"], env.delay.float()], dim=1).clone()
    gen = torch.Generator().manual_seed(0)
    with switched_off(["Redrawn", "r101.learn.adapt.Redrawn"],
                      "Redrawn, Part 15's randomiser, is switched off in this task: fix the colleague's"):
        wrapped = fn(env, ranges, seed=0)
        assert wrapped is not None, "return the wrapper"
        wrapped.reset()
        current, drawn, moved_mid, kept = physics(), [physics()], [], 0
        for t in range(400):
            _, _, terminated, truncated, _ = wrapped.step(2 * torch.rand(64, 1, generator=gen) - 1)
            ended, now = terminated | truncated, physics()
            changed = (now != current).any(1)
            moved_mid += [(t, i) for i in (changed & ~ended).nonzero().flatten().tolist()]
            kept += int((ended & (now[:, 0] == current[:, 0])).sum())
            drawn.append(now[ended])
            current = now
        if moved_mid:
            t, i = moved_mid[0]
            raise AssertionError(
                f"environment {i}'s robot changed in the middle of an episode (at step {t + 1}, its episode went on); "
                f"this happened {len(moved_mid)} times in 400 steps. A policy trained so meets robots that change "
                "under it")
        assert kept == 0, (f"{kept} times an episode ended and the next began on the same robot: each new episode "
                           "needs new physics")
        drawn = torch.cat(drawn)
        counts = {d: int((drawn[:, 2] == d).sum()) for d in (0, 1, 2)}
        assert all(0.25 * len(drawn) <= c <= 0.42 * len(drawn) for c in counts.values()), (
            f"over {len(drawn)} drawn robots the delays were {counts}: each of 0, 1 and 2 should come up about a "
            "third of the time")
        l = drawn[:, 0]
        assert l.min() < 0.33 and l.max() > 0.87 and 0.55 < l.mean() < 0.65, (
            f"the pole lengths drawn span {l.min():.2f} to {l.max():.2f} m with mean {l.mean():.2f}: uniform on "
            "(0.3, 0.9) should span nearly all of it, with mean about 0.6")
        before = physics()
        wrapped.reset([0, 1])
        after = physics()
        assert (after[:2] != before[:2]).any(1).all(), "reset([0, 1]) must give environments 0 and 1 new physics"
        assert torch.equal(after[2:], before[2:]), (
            f"reset([0, 1]) changed the physics of {int((after[2:] != before[2:]).any(1).sum())} other environments, "
            "whose episodes go on")
        assert env.t[2:].ne(0).any(), "reset([0, 1]) restarted the episodes of other environments"
    assert ranges == saved, "the ranges dict was changed; leave the caller's dict as it was"
""",
    [r"""Fix them in the order the tests report them. For the first, look at which environments `draw` is given, in
`step` and in `reset`.""",
     r"""`step` draws for every environment whenever any episode ends; draw only for those that ended
(`(terminated | truncated).nonzero().flatten()`). `reset` does the same with `env_ids`. And
`torch.randint(low, high, ...)` never returns `high`.""",
     r"""In `step`: `ended = terminated | truncated; if ended.any(): draw(ended.nonzero().flatten())`. In `reset`:
draw for `env.n` environments when `env_ids` is `None`, else for `torch.as_tensor(env_ids)` (turn a boolean mask
into indices with `.nonzero().flatten()`). For the delay: `torch.randint(low, high + 1, ...)`. (Or let
`env.randomize(ranges, ids)` draw, which does all of this per environment.)"""],
    r"""
def randomised(env, ranges, seed=0):
    gen = torch.Generator().manual_seed(seed)

    def draw(ids):
        '''New physics for the environments ids (a tensor of indices), drawn from ranges.'''
        for name, (low, high) in ranges.items():
            if name == "delay":
                env.delay = env.delay.clone()
                env.delay[ids] = torch.randint(low, high + 1, (len(ids),), generator=gen)   # high is included
            else:
                env.params[name] = env.params[name].clone()
                env.params[name][ids] = low + (high - low) * torch.rand(len(ids), generator=gen)

    def indices(env_ids):
        if env_ids is None:
            return torch.arange(env.n)
        env_ids = torch.as_tensor(env_ids)
        return env_ids.nonzero().flatten() if env_ids.dtype == torch.bool else env_ids.long()

    class Randomised:
        n, obs_dim, act_dim, device = env.n, env.obs_dim, env.act_dim, env.device

        def reset(self, env_ids=None):
            draw(indices(env_ids))                   # only the environments being restarted
            return env.reset(env_ids)

        def step(self, action):
            obs, reward, terminated, truncated, info = env.step(action)
            ended = terminated | truncated
            if ended.any():
                draw(ended.nonzero().flatten())      # only those whose episode ended: the others keep their robot
            return obs, reward, terminated, truncated, info

    return Randomised()
""", "randomised")

# ------------------------------------------------------------------------------------------------------ P15.4
CELLS += practice_cells("P15.4", "Identification by least squares", 3, "derive and verify",
    r"""
Part 15 identified the real robot with the cross-entropy method: hundreds of candidate physics, each tried on every
step of the log, refined thirty times, for each possible delay. There is a much faster way, because the cart-pole's
equations are **linear in well-chosen unknowns**. They are

$$\ddot p = \frac{F + m_p \sin\theta\,(g\cos\theta - l\,\dot\theta^2)}{m_c + m_p\sin^2\theta},\qquad
\ddot\theta = \frac{\cos\theta\;\ddot p + g\sin\theta}{l},\qquad F_t = 20\cdot\text{gain}\cdot
\operatorname{clip}(a_{t-d}, -1, 1),$$

with $m_c$ = 1 kg and $g$ = 9.81 m/s², and the force held over each step of 0.02 s (one RK4 step of
`BatchedCartPole`). Write `identify(states, commands)`.

* **Receives** `states`, a NumPy array $(T + 1, 4)$ of logged states $[p, \theta, \dot p, \dot\theta]$, 0.02 s
  apart, read with sensor noise (standard deviation 0.01 in every component; $\theta$ is not wrapped to
  $(-\pi, \pi]$: it keeps counting past a full turn), and
  `commands` $(T,)$, the commands the policy sent between them, before the motor clipped them.
* **Returns** a dict with `"l"`, `"mp"`, `"gain"` (floats) and `"delay"` (an integer from 0 to 4).

Use **linear least squares**: no iterative search over the physical parameters (trying each delay is fine).
Accelerations are not logged; estimate them from the states. The tests use five-second logs of robots you have not
seen (poles of 0.35 to 1.1 m and 0.05 to 0.3 kg, gains 0.4 to 1.2, delays 0 to 3) under commands that often exceed
the motor's limit, and want $l$ and the gain within 3%, $m_p$ within 15% and the delay exactly; twenty calls must
take under a second in all (Part 15's cross-entropy fit takes about a second per call).
""",
    r"""
def identify(states, commands):
    states, commands = np.asarray(states, dtype=float), np.asarray(commands, dtype=float)
    # YOUR CODE HERE: return {"l": ..., "mp": ..., "gain": ..., "delay": ...}
    raise NotImplementedError
""",
    r"""
def _tests(fn):
    def make_log(l, mp, gain, delay, seed, amplitude=1.2):
        '''Five seconds of a robot with these physics under a chirp of commands plus noise; noisy states.'''
        env = BatchedCartPole(1, task="swingup", seed=seed, episode_steps=10_000, x_limit=100.0)
        env.set_params(l=l, mp=mp, gain=gain, delay=delay)
        env.reset()
        rng = np.random.default_rng(seed)
        t = np.arange(250) * 0.02
        commands = amplitude * np.sin(2 * np.pi * (0.3 * t + 2.7 * t**2 / (2 * t[-1]))) + 0.25 * rng.normal(size=250)
        states = [env.state[0].numpy().astype(float)]
        for u in commands:
            env.step(torch.tensor([[u]], dtype=torch.float32))
            states.append(env.state[0].numpy().astype(float))
        return np.array(states) + 0.01 * rng.normal(size=(251, 4)), commands

    def check(robot, seed, amplitude=1.2):
        states, commands = make_log(*robot, seed, amplitude)
        before = (states.copy(), commands.copy())
        est = fn(states, commands)
        assert np.array_equal(states, before[0]) and np.array_equal(commands, before[1]), "the log was changed in place"
        assert isinstance(est, dict) and {"l", "mp", "gain", "delay"} <= set(est), (
            "return a dict with keys 'l', 'mp', 'gain' and 'delay'")
        l, mp, gain, delay = robot
        errors = {"l": est["l"] / l - 1, "mp": est["mp"] / mp - 1, "gain": est["gain"] / gain - 1}
        ok = abs(errors["l"]) <= 0.03 and abs(errors["mp"]) <= 0.15 and abs(errors["gain"]) <= 0.03
        return est, errors, ok and int(est["delay"]) == delay

    shown = lambda est: ", ".join(f"{k} {float(est[k]):.3f}" for k in ("l", "mp", "gain")) + f", delay {est['delay']}"
    est, errors, ok = check((0.6, 0.15, 0.9, 0), 11, amplitude=0.8)       # within the motor's limit, no delay
    if not ok:
        states, commands = make_log(0.6, 0.15, 0.9, 0, 11, amplitude=0.8)
        early = fn(states, np.append(commands[1:], 0.0))                   # every command one step earlier
        if int(early["delay"]) == 0 and abs(early["l"] / 0.6 - 1) <= 0.03 and abs(early["gain"] / 0.9 - 1) <= 0.03:
            raise AssertionError(
                f"a robot with l 0.6, mp 0.15, gain 0.9 and no delay: you found {shown(est)}, but given every "
                "command one step earlier your fit is right: your force arrives one step late. With delay d the "
                "force during step t comes from the command sent at step t - d")
    assert ok, (f"a robot with l 0.6, mp 0.15, gain 0.9 and no delay, logged under commands that never exceed the "
                f"motor's limit: you found {shown(est)}. Check the equations you fit and how you estimate the "
                "accelerations")
    est, errors, ok = check((0.6, 0.15, 0.9, 0), 12)                       # commands beyond ±1
    if not ok and errors["gain"] < -0.03:
        raise AssertionError(
            f"a log whose commands often exceed ±1 (the same robot as before): you found {shown(est)}, a gain too low "
            f"by {-errors['gain']:.0%}. Two things matter more once the motor saturates: the force your fit assumes "
            "for a command of 1.4, and whether each estimated acceleration is paired with the state at the same "
            "instant")
    assert ok, f"l 0.6, mp 0.15, gain 0.9, no delay, commands beyond ±1: you found {shown(est)}"
    robots = [(0.8, 0.25, 0.7, 2), (0.35, 0.05, 1.2, 1), (1.1, 0.3, 0.4, 3), (0.5, 0.1, 1.0, 0), (0.9, 0.08, 0.55, 2)]
    for robot in robots:
        for seed in (21, 22):
            est, errors, ok = check(robot, seed)
            if int(est["delay"]) == 0 and robot[3] > 0:
                raise AssertionError(f"a robot with {robot[3]} step(s) of delay was identified with none "
                                     f"({shown(est)}): the force at step t comes from the command sent `delay` "
                                     "steps earlier")
            physics = abs(errors["l"]) <= 0.03 and abs(errors["mp"]) <= 0.15 and abs(errors["gain"]) <= 0.03
            if physics and abs(int(est["delay"]) - robot[3]) == 1:
                raise AssertionError(
                    f"robot l {robot[0]}, mp {robot[1]}, gain {robot[2]}, delay {robot[3]} (log {seed}): you found "
                    f"{shown(est)}, right but for one step of delay: your force arrives one step "
                    + ("early" if int(est["delay"]) > robot[3] else "late") + ". With delay d the force during step "
                    "t comes from the command sent at step t - d")
            assert ok, (f"robot l {robot[0]}, mp {robot[1]}, gain {robot[2]}, delay {robot[3]} (log {seed}): you "
                        f"found {shown(est)}")
    logs = [make_log(*robot, 30 + k) for k, robot in enumerate(robots * 4)]
    start = time.perf_counter()
    for states, commands in logs:
        fn(states, commands)
    seconds = time.perf_counter() - start
    assert seconds < 1.0, (f"20 identifications took {seconds:.1f} s; least squares takes milliseconds each: is "
                           "something searching or simulating?")
""",
    [r"""Look at the second equation: which unknown appears, and how? Rearranged, it is one number times something
you can compute from the log. Then the first: once $l$ is known, multiply out the denominator and see which unknowns
remain, and how they enter.""",
     r"""$l\,\ddot\theta = \cos\theta\,\ddot p + g\sin\theta$ fits $l$ (or $1/l$) by least squares. With $l$ known,
$m_c\ddot p = \text{gain}\cdot 20\,\text{clip}(a_{t-d}) + m_p\,[\sin\theta(g\cos\theta - l\dot\theta^2) -
\sin^2\theta\,\ddot p]$ is linear in (gain, $m_p$): two columns, one least-squares solve per delay; keep the delay
whose fit leaves the smallest residual. For the accelerations, difference the logged velocities, and evaluate the
other quantities between the two states, where that difference is centred.""",
     r"""`mid = (states[1:] + states[:-1]) / 2`, `acc = np.diff(states[:, 2:], axis=0) / 0.02`
($\ddot p$, $\ddot\theta$);
`x = cos θ_mid · p̈ + g sin θ_mid`, `l = 1 / ((x @ θ̈) / (x @ x))`; for each `d`, `received = clip(commands)`
shifted by `d` with zeros in front; `X = column_stack([20 * received, sin θ (g cos θ - l θ̇²) - sin²θ · p̈])`;
`coef, res = np.linalg.lstsq(X, p̈)`; keep the `d` with the smallest mean squared residual."""],
    r"""
def identify(states, commands):
    states, commands = np.asarray(states, dtype=float), np.asarray(commands, dtype=float)
    g, dt = 9.81, 0.02
    mid = (states[1:] + states[:-1]) / 2                 # the difference of two states is centred between them
    p_dd, th_dd = (np.diff(states[:, 2:], axis=0) / dt).T
    s, c, th_d = np.sin(mid[:, 1]), np.cos(mid[:, 1]), mid[:, 3]
    x = c * p_dd + g * s                                 # l θ_dd = cos θ p_dd + g sin θ: linear in 1/l
    l = (x @ x) / (x @ th_dd)
    sent = np.clip(commands, -1.0, 1.0)                  # the motor clips what the policy asks for
    best = None
    for d in range(5):
        received = np.concatenate([np.zeros(d), sent[:len(sent) - d]])
        # (mc + mp sin²θ) p_dd = F + mp sinθ (g cosθ - l θ_d²) is linear in (gain, mp) once l is known
        X = np.column_stack([20.0 * received, s * (g * c - l * th_d**2) - s**2 * p_dd])
        coef = np.linalg.lstsq(X, 1.0 * p_dd, rcond=None)[0]
        residual = np.mean((X @ coef - p_dd) ** 2)
        if best is None or residual < best[0]:
            best = (residual, d, coef)
    _, delay, (gain, mp) = best
    return {"l": float(l), "mp": float(mp), "gain": float(gain), "delay": int(delay)}
""", "identify")

# ------------------------------------------------------------------------------------------------------ P15.5
CELLS += practice_cells("P15.5", "One gain for every robot", 3, "implement",
    r"""
`K_NOM` balances the nominal cart-pole but, as P15.2 measured, not a robot whose motor is two steps late at its full
strength, nor one three steps late at any strength. Write `robust_gain(family)`, which returns one gain $K$ $(1, 4)$
with which the linear controller $a = -K x$ balances **every** robot of a family.

* **Receives** `family`, a dict of ranges in the format of `TEST_RANGE`: `"l"`, `"mp"` and `"gain"` as
  `(low, high)`, `"delay"` as integers `(low, high)`, both ends included.
* **Returns** `K`, a NumPy array $(1, 4)$.

The judge has two parts. In simulation: the balance task of `BatchedCartPole` (`task="balance"`: 250 steps from
starts within 0.1 of upright; the episode fails if the pole leans past 0.4 rad or the cart leaves the rail), the
controller reading the simulator's true state `env.state` at every step, its commands clipped by the motor to
$[-1, 1]$ as usual. And on paper: the linearised delayed loop of every robot must be stable (the spectral radius of
P15.1's matrix below 1). Where it is not, the pole or the cart never settles: small errors grow until the motor
saturates, and the robot wobbles or drifts on, or the pole falls later. The tests draw 1000 robots from each of
three families, add the 16 corners of each, and want the pole held for 5 s on at least 99% of them and every one of
them stable. The families are `TEST_RANGE`, long poles on weak, late motors, and a wide family: poles of 0.4 to 1 m
and 0.05 to 0.3 kg, motors of half to one and a half times the datasheet's force, zero to three steps late.

The wide family is hard. We found no LQR gain designed for one of its robots (any corner or its middle, Part 8's
weights, $R$ from 0.1 to 1000) under which all its robots are stable, nor among the softer gains of a grid of LQR
weights on the nominal robot; a search for the $K$ whose **least stable robot is as stable as possible**, judged
by the spectral radii of P15.1's matrices on a grid of the family's robots, finds one. Any method is fair. Your
function has 30 s per family.
""",
    r"""
def robust_gain(family):
    # YOUR CODE HERE: return K, (1, 4)
    raise NotImplementedError
""",
    r"""
def _tests(fn):
    import itertools
    builds_on("P15.1", globals().get("delayed_closed_loop"), fn)

    @torch.no_grad()
    def held(K, robots, seed):
        '''How many robots ({name: tensor (n,)}) a = -K x keeps balanced for 250 steps, and which fell.'''
        n = len(robots["l"])
        env = BatchedCartPole(n, task="balance", seed=seed)
        for name in ("l", "mp", "gain"):
            env.params[name] = robots[name].float().clone()
        env.delay = robots["delay"].long().clone()
        env.reset()
        K = torch.as_tensor(np.asarray(K, dtype=float).reshape(1, 4), dtype=torch.float32)
        fell = torch.zeros(n, dtype=torch.bool)
        for _ in range(env.episode_steps):
            _, _, terminated, _, _ = env.step(-(env.state @ K.T))
            fell |= terminated
        return int((~fell).sum()), fell

    def radii(K, robots):
        '''The spectral radius of each robot's delayed closed loop (P15.1).'''
        K = np.asarray(K, dtype=float).reshape(1, 4)
        return np.array([np.abs(np.linalg.eigvals(delayed_closed_loop(
            *cartpole_AB(float(l), float(mp), float(g)), K, int(d)))).max()
            for l, mp, g, d in zip(robots["l"], robots["mp"], robots["gain"], robots["delay"])])

    def robots_of(family, n, seed):
        g = torch.Generator().manual_seed(seed)
        out = {k: lo + (hi - lo) * torch.rand(n, generator=g) for k, (lo, hi) in family.items() if k != "delay"}
        out["delay"] = torch.randint(family["delay"][0], family["delay"][1] + 1, (n,), generator=g)
        corners = list(itertools.product(*[family[k] for k in ("l", "mp", "gain", "delay")]))
        for j, k in enumerate(("l", "mp", "gain", "delay")):
            out[k] = torch.cat([out[k], torch.tensor([c[j] for c in corners], dtype=out[k].dtype)])
        return out

    LATE_AND_WEAK = {"l": (0.6, 1.2), "mp": (0.1, 0.3), "gain": (0.4, 0.8), "delay": (1, 2)}
    WIDE = {"l": (0.4, 1.0), "mp": (0.05, 0.3), "gain": (0.5, 1.5), "delay": (0, 3)}
    nominal_held, _ = held(K_NOM, robots_of(TEST_RANGE, 1000, 1), 2)
    for name, family in (("TEST_RANGE", TEST_RANGE), ("long poles, weak late motors", LATE_AND_WEAK),
                         ("the wide family", WIDE)):
        start = time.perf_counter()
        K = fn(dict(family))
        seconds = time.perf_counter() - start
        assert K is not None, "return the gain K, (1, 4)"
        K = np.asarray(K, dtype=float)
        assert K.size == 4 and np.all(np.isfinite(K)), f"K is a (1, 4) array of finite numbers, got {K}"
        assert seconds <= 30, f"{name}: robust_gain took {seconds:.0f} s, more than the 30 s allowed"
        robots = robots_of(family, 1000, 3)
        count, fell = held(K, robots, 4)
        rho = radii(K, robots)
        unstable = int((rho >= 1).sum())
        search = (" Every robot is unstable: the search has stopped above 1, while a K whose least stable robot is "
                  "stable exists. Start it elsewhere, or let it run longer" if unstable == 1016 else "")
        if count < 0.99 * 1016:
            j = int(np.flatnonzero(fell.numpy())[0])
            worst = {k: int(v[j]) if k == "delay" else round(float(v[j]), 2) for k, v in robots.items()}
            raise AssertionError(
                f"{name}: your K = {K.round(3).tolist()} held the pole on {count} of 1016 robots, fewer than 99% "
                f"(K_NOM: {nominal_held} on TEST_RANGE); it fell, for example, on the robot {worst}, whose spectral "
                f"radius is {rho[j]:.4f}. On paper {unstable} of the 1016 robots are unstable, the least stable of "
                f"them at {rho.max():.4f}." + search)
        if unstable:
            j = int(np.argmax(rho))
            worst = {k: int(v[j]) if k == "delay" else round(float(v[j]), 2) for k, v in robots.items()}
            raise AssertionError(
                f"{name}: your K = {K.round(3).tolist()} held the pole for 5 s on {count} of 1016 robots, but the "
                f"linearised loop of {unstable} of them is unstable (spectral radius up to {rho.max():.4f}, on the "
                f"robot {worst}): there the pole or the cart never settles, and the pole may fall later." + search)
""",
    [r"""What makes one gain fail on some robots? P15.2 measured it for `K_NOM`: a strong gain tolerates little delay
and little motor weakness. What would a gain that works for the whole family have to give up, and how would you
know you have one without simulating forever?""",
     r"""Score a candidate $K$ on a grid of robots of the family (the ends and middles of each range, every delay):
its worst spectral radius, from P15.1's matrices with `cartpole_AB`. That score is a function of the four numbers
of $K$: minimise it. It has kinks (the worst robot changes), so use an optimiser that needs no gradient, such as
Nelder-Mead (`scipy.optimize.minimize(score, K0, method="Nelder-Mead")`), started from a soft LQR gain; LQR with a
dear command (large $R$) and a light weight on the cart's position gives good starts.""",
     r"""Grid: three lengths, both masses, three gains, every delay. Starts: `lqr_infinite(A_NOM, B_NOM,
np.diag([qp, 10, 0.1, 0.1]), np.array([[R]]))[0]` for `R` in `np.logspace(-1, 3, 9)` and `qp` in
`(0.001, 0.01, 0.1, 1)`; keep the three with the lowest score, run Nelder-Mead from each (`maxiter` a few
thousand), and return the best. Build each delay's matrices once and change only the row of $K$ between scores:
the search then takes about a second."""],
    r"""
def robust_gain(family):
    import itertools
    from scipy.optimize import minimize
    robots = [(cartpole_AB(l, mp, gain), d) for l, mp, gain in itertools.product(
                  np.linspace(*family["l"], 3), family["mp"], np.linspace(*family["gain"], 3))
              for d in range(family["delay"][0], family["delay"][1] + 1)]
    zero = np.zeros((1, 4))
    stacks = {}                                       # each delay's matrices with K = 0, built once
    for (A, B), d in robots:
        stacks.setdefault(d, []).append((delayed_closed_loop(A, B, zero, d), B[:, 0]))

    def worst_radius(k):                              # the least stable robot of the grid decides
        k, worst = np.ravel(k), 0.0
        for d, items in stacks.items():
            M = np.stack([m for m, _ in items])
            if d == 0:
                M = M - np.stack([b for _, b in items])[:, :, None] * k     # A - B K
            else:
                M[:, 4, :4] = -k                      # the command sent now enters the pipe
            worst = max(worst, np.abs(np.linalg.eigvals(M)).max())
        return worst

    # start from the best soft LQR gains, then search K itself: minimise the worst spectral radius over the grid
    # (min-max), with Nelder-Mead, which needs no gradient of this kinked score
    candidates = [lqr_infinite(A_NOM, B_NOM, np.diag([qp, 10.0, 0.1, 0.1]), np.array([[R]]))[0]
                  for R in np.logspace(-1, 3, 9) for qp in (0.001, 0.01, 0.1, 1.0)]
    starts = sorted(candidates, key=worst_radius)[:3]
    best = min((minimize(worst_radius, K.ravel(), method="Nelder-Mead",
                         options={"maxiter": 3000, "xatol": 1e-6, "fatol": 1e-8}) for K in starts),
               key=lambda result: result.fun)
    return best.x.reshape(1, 4)
""", "robust_gain")
