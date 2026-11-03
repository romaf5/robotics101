"""Practice · Part 22 · The map: five tasks on comparing methods honestly, from how many trials a claim needs to the
cost of a TinyVLA decision and an evaluation that lied."""
from common import md, code, practice_cells

PART = 22
CELLS = []

CELLS.append(md(r"""
---
# Part 22 · The map

**What Part 22 taught** (`05_the_frontier.ipynb`, Part 22): every box of the robot loop was filled twice in the course,
once derived and once learned, and the choice is made box by box. On the cart-pole, under one set of rules (Part 5's
equations, 250-step episodes from PPO's starts, **held** meaning the pole within 0.2 rad of upright in each of the last
50 steps and the cart never past ±2.4 m), LQR, an iLQR plan, MPPI, PPO and model-based learning each did their job as
built and failed in their own way on a pole 50% longer; their costs differ in **what they pay before acting** and **what
they pay at every decision**, counted in model steps and arithmetic operations. And one episode, or twenty, says less
than it seems: twenty successes in twenty trials are what a policy that fails one time in seven produces one time in
twenty.

Conventions, as in the main notebook: the cart-pole's state $[p, \theta, \dot p, \dot\theta]$, $\theta = 0$ upright;
forces at most 20 N; one step 0.02 s; `map_step(x, u)` below is Part 5's cart-pole (`u` of shape `(..., 1)`).
"""))

CELLS.append(code(r"""
import math
from r101.geometry import wrap_angle
from r101.dynamics import CartPoleParams, cartpole_dynamics
from r101.optimal import discretize, linearize, lqr_infinite, state_error
from r101.learn.vla import TinyVLA                                                      # Part 22's tools
map_F = discretize(cartpole_dynamics, 0.02)
map_step = lambda x, u: map_F(x, np.asarray(u, dtype=float)[..., 0])      # the cart-pole as built: u (..., 1)
"""))

# ------------------------------------------------------------------------------------------------------ P22.1
CELLS += practice_cells("P22.1", "How many trials?", 1, "derive and verify",
    r"""
22.4 printed the arithmetic of trials: $n$ successes in $n$ trials are what a policy with a true success rate of
$0.05^{1/n}$ produces one time in twenty. Turn it round, for planning an evaluation. You want to claim that a policy's
failure rate is **below** $p$, with confidence $c$: if its failure rate were $p$ or more, a run of $n$ successes in a
row would happen with probability at most $1 - c$. How long a run do you need? Write `trials_needed(failure_rate,
confidence)`.

* **Receives** $p \in (0, 1)$ and $c \in (0, 1)$.
* **Returns** the smallest whole number $n$ of consecutive successes with $(1 - p)^n \le 1 - c$, as an `int`.

Mind the boundaries: when $(1 - p)^n$ equals $1 - c$ exactly, $n$ is enough. The tests include cases where it does,
exactly, in floating point.
""",
    r"""
def trials_needed(failure_rate, confidence):
    # YOUR CODE HERE: return an int
    raise NotImplementedError
""",
    r"""
def _tests(fn):
    cases = [((0.1, 0.99), 44), ((0.05, 0.95), 59), ((0.01, 0.95), 299), ((0.001, 0.99), 4603), ((0.2, 0.5), 4),
             ((0.5, 0.875), 3), ((0.75, 0.984375), 3)]                       # worked out offline
    for (p, c), want in cases:
        got = fn(p, c)
        assert got is not None, "return the number of trials"
        assert isinstance(got, (int, np.integer)) and not isinstance(got, bool), (
            f"return a whole number (an int), got {type(got).__name__} {got!r}")
        if got != want and got == math.ceil(math.log(c) / math.log(1 - p)):
            raise AssertionError(f"p = {p}, c = {c}: you return {got}. A run of n successes must be rare for a bad "
                                 "policy: (1 - p)^n <= 1 - c, with 1 - c the chance you accept of being fooled")
        if got != want and got == math.ceil(math.log(1 - c) / math.log(p)):
            raise AssertionError(f"p = {p}, c = {c}: a run of successes has probability (1 - p)^n, the chance of "
                                 "succeeding n times; p^n is the chance of failing n times")
        assert got == want, f"failure rate {p}, confidence {c}: {want} successes in a row are needed, got {got}"
    got = fn(0.5, 1 - 2.0 ** -29)
    assert got == 29, (f"a policy failing half the time, and 1 - c = 2^-29: (1/2)^29 is exactly 2^-29, so 29 "
                       f"successes are enough; you return {got}. The ratio of the two logarithms comes out "
                       f"{math.log(2.0 ** -29) / math.log(0.5)!r} in floating point: check your n against the "
                       "condition itself, (1 - p)^n <= 1 - c")
""",
    [r"""Take logarithms of $(1 - p)^n \le 1 - c$; mind the direction of the inequality when you divide by a negative
number.""",
     r"""$n \ge \ln(1 - c) / \ln(1 - p)$, so $n$ is that ratio rounded up. A float ratio can land a hair above a whole
number that is exactly right: after rounding up, try $n - 1$ against the condition itself.""",
     r"""`n = math.ceil(math.log(1 - c) / math.log(1 - p))`, then `while n > 1 and (1 - p) ** (n - 1) <= 1 - c: n -= 1`
(and the same check upwards, `while (1 - p) ** n > 1 - c: n += 1`). Return `int(n)`. For a failure rate of 1 in 1,000
at 99% confidence the answer is 4,603 trials, each with a scene laid out by hand."""],
    r"""
def trials_needed(failure_rate, confidence):
    n = math.ceil(math.log(1 - confidence) / math.log(1 - failure_rate))
    # the float ratio can land a hair off a whole number: settle n against the condition itself
    while n > 1 and (1 - failure_rate) ** (n - 1) <= 1 - confidence:
        n -= 1
    while (1 - failure_rate) ** n > 1 - confidence:
        n += 1
    return int(n)
""", "trials_needed")

# ------------------------------------------------------------------------------------------------------ P22.2
CELLS += practice_cells("P22.2", "Is 80 of 80 better than 72 of 80?", 2, "implement",
    r"""
TinyVLA's flow head succeeded in 80 of 80 episodes on its training tasks and the token head in 72 of 80 (Part 19, on
the GPU the checkpoints were built on; 73 of 80 when Part 19 runs on a CPU).
Is the flow head better, or could equally good policies produce that by chance? **Fisher's exact test** answers it.
Suppose both policies had the same success rate. Given the total number of successes, $S$, every way of choosing which
$S$ of the $n_A + n_B$ episodes succeeded is then equally likely, so the number of A's successes follows a
**hypergeometric** distribution:
$P(k) = \binom{n_A}{k}\binom{n_B}{S - k} / \binom{n_A + n_B}{S}$. The one-sided p-value is the probability that A
scores at least as many as it did.

Write `one_sided_p(successes_a, trials_a, successes_b, trials_b)`, returning that probability.

The tests go up to a thousand trials per policy, where a factorial no longer fits in a float, and compare with values
worked out offline to 1e-10 of their size. SciPy has this test in one call, so SciPy is switched off while your
function runs: compute it yourself.
""",
    r"""
def one_sided_p(successes_a, trials_a, successes_b, trials_b):
    # YOUR CODE HERE: return P(A scores at least successes_a | S successes in all)
    raise NotImplementedError
""",
    r"""
def _tests(fn):
    cases = [((80, 80, 72, 80), 0.00325079473091396), ((20, 20, 18, 20), 0.24358974358974358), ((3, 3, 0, 3), 0.05),
             ((0, 10, 5, 10), 1.0), ((6, 40, 5, 40), 0.5), ((73, 80, 72, 80), 0.5),
             ((990, 1000, 980, 1000), 0.048108195543206486)]                     # worked out offline
    for args, want in cases:
        try:
            with no_scipy():
                got = fn(*args)
        except OverflowError as error:
            raise AssertionError(f"{args}: OverflowError ({error}). 2,000! has thousands of digits: Python's integers "
                                 "are exact at any size (math.comb), and floats overflow") from None
        assert got is not None, "return the probability"
        got = float(got)
        assert np.isfinite(got), (
            f"{args}: got {got}: a ratio of huge factorials in floating point overflows; use math.comb")
        if args == (80, 80, 72, 80) and np.isclose(got, 2 * want):
            raise AssertionError("that is the two-sided p-value; the question is one-sided: is A better?")
        if args == (3, 3, 0, 3) and np.isclose(got, 0.0):
            raise AssertionError("3 of 3 against 0 of 3: you return 0, the probability of A scoring MORE than it did; "
                                 "the p-value includes the outcome observed: at least as many")
        if args == (80, 80, 72, 80) and 0 < got < 1e-3:
            raise AssertionError(f"80 of 80 against 72 of 80: {got:.2e} is too small. Is it conditioned on the "
                                 "total number of successes (the hypergeometric), not a binomial with a rate guessed "
                                 "from the data?")
        assert np.isclose(got, want, rtol=1e-10, atol=1e-15), (
            f"{args}: the one-sided p-value is {want!r}, got {got!r}")
""",
    [r"""Sum $P(k)$ over $k$ from A's count up to the most A could have had, $\min(n_A, S)$.""",
     r"""`math.comb(n, k)` is exact at any size (Python's integers do not overflow), and dividing two of them gives a
float only at the end."""],
    r"""
def one_sided_p(successes_a, trials_a, successes_b, trials_b):
    S, N = successes_a + successes_b, trials_a + trials_b
    # hypergeometric tail: A scores at least what it did, given S successes in all (exact integers, any size)
    tail = sum(math.comb(trials_a, k) * math.comb(trials_b, S - k) for k in range(successes_a, min(trials_a, S) + 1))
    return tail / math.comb(N, S)
""", "one_sided_p")

# ------------------------------------------------------------------------------------------------------ P22.3
CELLS += practice_cells("P22.3", "LQR's catch, as built and longer", 2, "measure",
    r"""
22.2 found that LQR's balance "does not notice" a pole 50% longer, from starts 0.1 rad from upright. Measure how far
from upright it can still catch the pole, the **edge of its region of attraction**, as built and on longer poles, with
the gain designed for 0.5 m and with a gain redesigned for the true pole. Write `catch_limits(lengths, redesign)`.

* **Receives** a list of pole lengths (m) and `redesign` (`False`: the gain of 22.2, designed on the 0.5 m model;
  `True`: the same design on a model with the true length).
* **Returns** an array, one number per length: the largest start angle $\theta_0$ on the grid 0.01, 0.02, …, 1.50 rad
  such that every start up to it is held (1.50 if all are, 0.0 if not even 0.01 is).

The rules, as 22.2's: the real system is Part 5's cart-pole with that pole length (`CartPoleParams(l=...)`, the other
parameters as built), one RK4 step of 0.02 s (`discretize`); each start is the pole at angle $\theta_0$, at rest, the
cart at rest at the centre; the controller is 22.2's, $u = -K\,e$ with $e$ = `state_error(x, 0, (1,))`, clipped to
±20 N; an episode is 250 steps, and it is **held** when the pole is within 0.2 rad of upright in each of the last 50
states and the cart is never past ±2.4 m. The gain: `linearize` the model's step at upright with zero force, then
`lqr_infinite` with $Q = \operatorname{diag}(1, 10, 0.1, 0.1)$ and $R = 0.1$.

Then read the two rows: does a longer pole fall into a smaller or a larger basin, and does knowing its length help?
""",
    r"""
def catch_limits(lengths, redesign):
    # YOUR CODE HERE: return one start-angle limit per length
    raise NotImplementedError
""",
    r"""
def _tests(fn):
    got = fn([0.5, 0.75, 1.0], False)
    assert got is not None, "return one limit per length"
    got = np.asarray(got, dtype=float)
    assert got.shape == (3,), f"one number per length: (3,), got {got.shape}"
    want = np.array([0.83, 0.73, 0.57])                                       # measured offline
    if np.allclose(got, [0.83, 0.71, 0.63], atol=1e-9):
        raise AssertionError("those are the limits with the gain redesigned for each pole: with redesign=False the "
                             "gain stays the one designed for 0.5 m")
    if np.all(got >= 1.5):
        raise AssertionError("every start up to 1.5 rad is held: is the force clipped to 20 N, and does a run count as "
                             "held only if the pole is upright in each of the last 50 states?")
    assert np.allclose(got, want, atol=1e-9), (
        f"as built the limits are {want} rad; you return {got}. Check the rules: the gain from the 0.5 m model, "
        "the force clipped to 20 N, 250 steps, the last 50 within 0.2 rad, the cart never past 2.4 m, the grid 0.01 "
        "to 1.50")
    again = np.asarray(fn([0.5, 0.75, 1.0], True), dtype=float)
    assert np.allclose(again, [0.83, 0.71, 0.63], atol=1e-9), (
        f"with the gain redesigned on each true pole the limits are [0.83, 0.71, 0.63]; you return {again}")
    short = np.asarray(fn([0.3, 0.6], False), dtype=float)
    assert np.allclose(short, [0.89, 0.79], atol=1e-9), f"for poles of 0.3 and 0.6 m: [0.89, 0.79], got {short}"
    long_ = np.asarray(fn([1.2, 1.5], False), dtype=float), np.asarray(fn([1.2, 1.5], True), dtype=float)
    assert np.allclose(long_[0], [0.26, 0.02], atol=1e-9) and np.allclose(long_[1], [0.58, 0.51], atol=1e-9), (
        f"for poles of 1.2 and 1.5 m: [0.26, 0.02] with the 0.5 m gain and [0.58, 0.51] redesigned; got {long_[0]} and "
        f"{long_[1]}")
""",
    [r"""Run all 150 start angles at once, as a batch of states `(150, 4)`: the step and the controller both work on
batches. Then the limit is read off the boolean array of held runs.""",
     r"""The gain: `A, B = linearize(step, np.zeros(4), np.zeros(1))` with `step = lambda x, u:
F(x, u[..., 0])` and `F = discretize(lambda x, u: cartpole_dynamics(x, u, CartPoleParams(l=l)), 0.02)`, then `K =
lqr_infinite(A, B, Q, R)[0]`. Each step: `u = np.clip(-state_error(X, np.zeros(4), (1,)) @ K.T, -20, 20)`.""",
     r"""Track `far |= np.abs(X[:, 0]) > 2.4` at every step and keep the last 50 angles;
`held = (np.abs(wrap_angle(last)) < 0.2).all(0) & ~far`; the limit is `np.argmin(held) * 0.01` (or 1.50 if all are
held). Up to a metre, a longer pole is caught from smaller angles and redesigning the gain barely helps (the 20 N motor
and the rail set the edge); beyond it the old gain collapses (a 1.5 m pole only from 0.02 rad) while a redesigned one
still catches half a radian: 22.2's "does not notice" holds only near upright."""],
    r"""
def catch_limits(lengths, redesign):
    def model(l):
        F = discretize(lambda x, u: cartpole_dynamics(x, u, CartPoleParams(l=l)), 0.02)
        return lambda x, u: F(x, np.asarray(u, dtype=float)[..., 0])

    def gain(l):
        A, B = linearize(model(l), np.zeros(4), np.zeros(1))
        return lqr_infinite(A, B, np.diag([1.0, 10.0, 0.1, 0.1]), np.array([[0.1]]))[0]

    angles = np.arange(1, 151) * 0.01
    limits = []
    for l in lengths:
        K, step = gain(l if redesign else 0.5), model(l)     # the controller's model, and the real pole
        X = np.zeros((len(angles), 4))
        X[:, 1] = angles                                     # every start at once, as a batch
        far, last = np.zeros(len(angles), dtype=bool), []
        for t in range(250):
            u = np.clip(-state_error(X, np.zeros(4), (1,)) @ K.T, -20.0, 20.0)
            X = step(X, u)
            far |= np.abs(X[:, 0]) > 2.4                     # the rail, at every step
            if t >= 200:
                last.append(np.abs(wrap_angle(X[:, 1])) < 0.2)
        held = np.all(last, axis=0) & ~far
        limits.append(round(np.argmin(held) * 0.01, 2) if not held.all() else 1.5)
    return np.array(limits)
""", "catch_limits")

# ------------------------------------------------------------------------------------------------------ P22.4
CELLS += practice_cells("P22.4", "The arithmetic of a TinyVLA decision", 3, "derive and verify",
    r"""
22.2 counted what one decision costs, in arithmetic, for each way of balancing the cart-pole. Count it for a VLA.
Write `vla_multiply_adds(config, head, steps=10)`: the number of multiply-adds one call of `TinyVLA.act` performs to
produce **one chunk** for a batch of one, for a TinyVLA built with `TinyVLA(head=head, **config)`.

* **Receives** `config`, a dict of `TinyVLA`'s constructor arguments (those it leaves out take the constructor's
  defaults), `head` (`"flow"` or `"tokens"`), and the flow head's number of Euler steps.
* **Returns** an `int`.

What counts: every convolution (per output number: input channels × kernel height × kernel width), every linear layer
(per row it is applied to: inputs × outputs), and the two matrix products of attention (the scores $q k^\top$ and the
weighted sum of the values: per layer, per query token, per key token, `d_model` each, all heads together). Nothing
else: embeddings, positions, normalisations, softmax, activations, sums and the time features are free. Count what
the code in 19.5 actually computes (`embed`, `backbone` with and without its caches, `token_act`, `flow_act`), not
what it could skip.

The tests compare with counts made by running models of several shapes through a counter. Counting by running the
model is not deriving: `TinyVLA` is switched off while your function runs, and the tests time it on 200 different
shapes.
""",
    r"""
def vla_multiply_adds(config, head, steps=10):
    # YOUR CODE HERE: return an int
    raise NotImplementedError
""",
    r"""
def _tests(fn):
    import time
    shipped = dict(image_size=96, patch=8, d_model=192, n_layers=4, n_heads=4, horizon=8, act_dim=4, n_bins=64,
                   max_text=8)
    small = dict(image_size=32, patch=4, d_model=16, n_layers=1, n_heads=1, horizon=3, act_dim=2, max_text=5)
    mid = dict(image_size=48, patch=8, d_model=32, n_layers=2, n_heads=2, horizon=5, act_dim=3, max_text=7, n_bins=16)
    odd = dict(image_size=40, patch=2, d_model=24, n_layers=2, n_heads=3, horizon=2, act_dim=4, max_text=4, n_bins=8,
               proprio_dim=6)
    counted = {("shipped", "flow", 10): 361184000, ("shipped", "flow", 3): 358202112,
               ("shipped", "tokens", 10): 420265728,
               ("small", "flow", 10): 7297632, ("small", "tokens", 10): 4238496, ("mid", "flow", 3): 13607168,
               ("mid", "tokens", 10): 13073024, ("odd", "flow", 10): 28930064,
               ("odd", "tokens", 10): 26149968}                                 # counted offline by running the models
    configs = dict(shipped=shipped, small=small, mid=mid, odd=odd)
    for (name, head, steps), want in counted.items():
        with switched_off(TinyVLA):
            got = fn(dict(configs[name]), head, steps)
        assert got is not None, "return the number of multiply-adds"
        assert isinstance(got, (int, np.integer)) and not isinstance(got, bool), (
            f"return an int, got {type(got).__name__}")
        where = f"{name} model {configs[name]}, {head} head" + (f", {steps} Euler steps" if head == "flow" else "")
        if head == "flow" and got != want and got == fn(dict(configs[name]), head, steps + 1):
            raise AssertionError(f"{where}: the number of Euler steps changes nothing in your count: each step runs "
                                 "the velocity network once")
        assert got == want, f"{where}: {want:,} multiply-adds, you count {got:,} ({got - want:+,})"
    shapes = [dict(image_size=16 * (2 + i % 3), patch=4 * (1 + i % 2), d_model=16 * (1 + i % 4), n_layers=1 + i % 3,
                   n_heads=1, horizon=2 + i % 5, act_dim=1 + i % 4, max_text=4 + i % 5, n_bins=8 + i % 9)
              for i in range(200)]                                              # 200 different models
    with switched_off(TinyVLA):
        start = time.perf_counter()
        for i, config in enumerate(shapes):
            fn(config, "tokens" if i % 2 else "flow", 1 + i)
        seconds = time.perf_counter() - start
    assert seconds < 0.5, f"200 counts took {seconds:.2f} s: count with formulas, do not run the model"
""",
    [r"""Go through the code in order and write each piece's count as a formula of the config: the convolutional stem
(how big is the image after each stride-2 convolution, padding 1?), the projector and the state layer, one transformer
block for $T_q$ query tokens attending over $T_k$ key tokens, and each head. The prefix has
$G^2$ + `max_text` + 2 tokens, $G$ = `image_size // patch`.""",
     r"""One block, $d$ = `d_model`: the qkv layer $T_q \cdot d \cdot 3d$, attention $2\,T_q T_k d$, the output
projection $T_q d^2$, the MLP $T_q \cdot 8 d^2$ (two layers through $4d$). The flow head: the prefix once
($T_q = T_k = P$), then `steps` passes of the velocity network (its inputs: the chunk's numbers, 64 time features and
$d$). The token head: pass 0 is the prefix; every later pass is **one** new token attending over the cache.""",
     r"""Stem: the stride-2 convolutions take the size $s$ to $\lceil s/2 \rceil$, with channels 3 → 32 → 64 → …, then
one more 3×3 convolution with as many channels in as out; projector $G^2 \cdot c \cdot d$; state
`proprio_dim` $\cdot d$.
Tokens: $\sum_{i=0}^{N-1}$ of a block pass ($T_q = P$ for $i = 0$; else $T_q = 1$, $T_k = P + i$) plus `to_logits`
($d \cdot$ `n_bins`) each, $N$ = `horizon * act_dim`; the last token is never fed back. On the shipped model the flow
head's 10 Euler steps cost about 4 million of its 361 million: the backbone over 154 tokens is the decision."""],
    r"""
def vla_multiply_adds(config, head, steps=10):
    c = dict(image_size=96, patch=8, d_model=192, n_layers=4, n_heads=4, horizon=8, act_dim=4, proprio_dim=4,
             n_bins=64, max_text=8)
    c.update(config)
    d, layers = c["d_model"], c["n_layers"]
    widths = [3] + [32 * 2 ** i for i in range(int(round(math.log2(c["patch"]))))]
    size, macs = c["image_size"], 0
    for c_in, c_out in zip(widths[:-1], widths[1:]):         # stride-2 convolutions, 3 x 3, padding 1
        size = (size + 1) // 2
        macs += size * size * c_out * c_in * 9
    macs += size * size * widths[-1] * widths[-1] * 9          # the last 3 x 3 convolution keeps the size
    G = c["image_size"] // c["patch"]
    macs += G * G * widths[-1] * d + c["proprio_dim"] * d       # projector on every patch, state layer on one token
    P, n = G * G + c["max_text"] + 2, c["horizon"] * c["act_dim"]
    # one pass of the backbone: qkv 3d^2, projection d^2, MLP 8d^2 per query; attention 2 d per (query, key) pair
    block = lambda queries, keys: layers * (12 * queries * d * d + 2 * queries * keys * d)
    if head == "flow":
        velocity = (n + 64 + d) * 512 + 512 * 512 + 512 * n
        return macs + block(P, P) + steps * velocity             # the prefix once, the small network per Euler step
    # the prefix, then one new token per pass over the cache; to_logits on the last token of every pass
    return macs + block(P, P) + sum(block(1, P + i) for i in range(1, n)) + n * d * c["n_bins"]
""", "vla_multiply_adds")

# ------------------------------------------------------------------------------------------------------ P22.5
CELLS.append(code(r"""
map_A, map_B = linearize(map_step, np.zeros(4), np.zeros(1))
MAP_K = lqr_infinite(map_A, map_B, np.diag([1.0, 10.0, 0.1, 0.1]), np.array([[0.1]]))[0]     # 22.2's LQR gain


def map_balance():
    '''LQR's balance, as the controller of one robot: decide(x, t) -> a force (1,) in N.'''
    return lambda x, t: np.clip(-MAP_K @ state_error(x, np.zeros(4), (1,)), -20.0, 20.0)


def map_swing_up(k=100.0, kp=15.0, kd=15.0, catch=0.3):
    '''An energy swing-up, as the controller of one robot: push the cart so that the pole's energy rises towards that
    of upright at rest, keep the cart near the centre (gains kp, kd), and hand over to LQR's balance within `catch`
    rad of upright.'''
    def decide(x, t):
        if abs(wrap_angle(x[1])) < catch:
            return np.clip(-MAP_K @ state_error(x, np.zeros(4), (1,)), -20.0, 20.0)
        energy = 0.5 * 0.1 * 0.25 * x[3] ** 2 + 0.1 * 9.81 * 0.5 * (np.cos(x[1]) - 1)      # 0 upright at rest
        return np.clip(np.array([k * -energy * x[3] * np.cos(x[1]) - kp * x[0] - kd * x[2]]), -20.0, 20.0)
    return decide


def map_starts(n, upright=False, seed=22):
    '''n starts as 22.2 draws them: hanging (or upright) at the centre, at rest, the angle off by up to 0.1 rad and
    the other three numbers by up to 0.05.'''
    centre = np.array([0.0, 0.0 if upright else np.pi, 0.0, 0.0])
    return centre + np.array([0.05, 0.1, 0.05, 0.05]) * np.random.default_rng(seed).uniform(-1, 1, size=(n, 4))
"""))

CELLS += practice_cells("P22.5", "The evaluation that lied", 3, "debug",
    r"""
Comparisons are only as honest as the code that scores them. A colleague wrote a harness that runs several
controllers under 22.2's rules: `evaluate(controllers, system, starts, steps=250, last=50, rail=2.4)`.

* `controllers` is a dict `{name: make}`, where `make()` builds the controller of one robot, `decide(x, t)` → a force
  `(1,)`;
* `system(X, U)` steps a batch of states `(n, 4)` under forces `(n, 1)`, clipped to ±20 N;
* `starts` `(n, 4)` are the states every controller starts from: the same starts for every controller.

It returns `{name: the number of episodes held}`, where an episode is **held** when the pole is within 0.2 rad of
upright in each of its last `last` states (whichever way round it got there: an angle is the same after a whole
turn) and the cart is never past ±`rail` during the episode. To be fast, the harness steps the robots of every
controller together, as one batch, and keeps only the last `last` angles of each robot. The cell above gives two
controllers to try it on, `map_balance` (LQR's balance) and `map_swing_up` (an energy swing-up that hands over to the
balance), and the starts of 22.2 (`map_starts`). The harness's numbers are wrong. Run the tests, then find and fix
every bug.
""",
    r"""
def evaluate(controllers, system, starts, steps=250, last=50, rail=2.4):
    raise NotImplementedError     # delete this line to start debugging the code below
    names, n = list(controllers), len(starts)
    X = np.tile(np.asarray(starts, dtype=float), (len(names), 1))      # every controller's robots, one batch
    robots = [controllers[name]() for _ in range(n) for name in names]  # one controller per robot
    recent = np.full((last, len(X)), np.inf)          # the poles' last `last` angles: a ring buffer
    farthest = np.zeros(len(X))                       # how far the carts have gone from the centre
    for t in range(steps):
        u = np.array([decide(x, t) for decide, x in zip(robots, X)]).reshape(-1, 1)
        X = system(X, np.clip(u, -20.0, 20.0))
        recent[t % last] = X[:, 1] % (2 * np.pi)       # an angle is the same after a whole turn
        farthest = np.maximum(farthest, np.abs(X[:, 0]).max())
    held = np.all(np.abs(recent) < 0.2, axis=0) & (farthest <= rail)
    return {name: int(held[i * n:(i + 1) * n].sum()) for i, name in enumerate(names)}
""",
    r"""
def _tests(fn):
    hanging = map_starts(20)
    got = fn({"swing-up": map_swing_up, "LQR": map_balance}, map_step, hanging.copy(), 250, 50, 2.4)
    assert got is not None and set(got) == {"swing-up", "LQR"}, (
        "return {name: number of episodes held} for every controller")
    if got["LQR"] > 3:
        raise AssertionError(
            f"LQR's balance, which cannot swing a pole up, is counted holding it in {got['LQR']} of 20 episodes that "
            "start hanging; run on its own from those starts, it holds 3 (22.2 found the same)")
    if got["swing-up"] != 20:
        raise AssertionError(
            f"the swing-up is counted holding the pole in {got['swing-up']} of 20 episodes, yet in every one of them "
            "its pole ends within 0.15 rad of upright and stays there for the last 2 s, with the cart within 1.3 m of "
            "the centre (plot the episodes' angles to see it)")
    assert got["LQR"] == 3, f"LQR's balance from hanging holds 3 of 20, got {got['LQR']}"
    alone = fn({"LQR": map_balance}, map_step, hanging.copy(), 250, 50, 2.4)
    assert alone == {"LQR": 3}, f"LQR's balance alone, from the same starts: 3 of 20, got {alone}"
    loose = {"wide swing-up": lambda: map_swing_up(kp=5.0, kd=5.0, catch=0.5)}
    wide = fn(loose, map_step, hanging.copy(), 250, 50, 2.4)
    if wide["wide swing-up"] > 0:
        raise AssertionError(
            f"a swing-up whose cart goes 2.6 to 2.8 m from the centre in every episode (and comes back) is counted "
            f"held in {wide['wide swing-up']} of 20: on 22.2's rail those episodes would have ended at 2.4 m")
    r = np.random.default_rng(5)
    nudged = np.c_[np.zeros(20), r.uniform(0.001, 0.003, 20) * r.choice([-1.0, 1.0], 20), np.zeros((20, 2))]
    idle = fn({"idle": lambda: (lambda x, t: np.zeros(1))}, map_step, nudged, 150, 50, 2.4)
    if idle["idle"] > 0:
        raise AssertionError(
            f"a robot that does nothing, released 0.001 to 0.003 rad from upright, is counted held in {idle['idle']} "
            "of 20 episodes of 150 steps: its pole stays up for about 1.7 s, falls, swings once round and is passing "
            "the top again at the end, upright for its last 21 to 32 states only")
    upright = map_starts(20, upright=True)
    short = fn({"LQR": map_balance}, map_step, upright.copy(), 120, 100, 2.4)
    assert short == {"LQR": 20}, (
        f"from near upright, 120 steps with the last 100 judged: LQR holds 20 of 20, got {short}")
    tight = fn({"swing-up": map_swing_up}, map_step, hanging.copy(), 250, 50, 1.15)
    assert tight == {"swing-up": 7}, (f"with a rail at 1.15 m the swing-up's cart stays on it in 7 of 20 episodes "
                                     f"(rail is an argument); got {tight}")
""",
    [r"""Take the symptoms one by one, and for each ask what the harness saw, not what the controller did. LQR is
counted right when it runs alone and wrong beside the swing-up: which controller drives the robot in row $j$ of the
batch, and which controller's count does row $j$ go to?""",
     r"""`X` holds controller 0's $n$ robots, then controller 1's; `robots` interleaves them (robot 0 of every
controller, then robot 1 of every controller). Once they agree, print the angles in `recent` of an episode the harness
did not count: is $-0.05$ upright, and what does `% (2 * np.pi)` make of it? And look at `farthest` after a run: one
number per robot, or one for all?""",
     r"""Three lines: `robots = [controllers[name]() for name in names for _ in range(n)]`; `recent[t % last] =
wrap_angle(X[:, 1])`, an angle in $[-\pi, \pi)$; and `farthest = np.maximum(farthest, np.abs(X[:, 0]))`, robot by
robot. An evaluation bug of this kind makes one method in a comparison look as good as another, or better than it is:
check the harness on a case whose answer you know before trusting its table."""],
    r"""
def evaluate(controllers, system, starts, steps=250, last=50, rail=2.4):
    names, n = list(controllers), len(starts)
    X = np.tile(np.asarray(starts, dtype=float), (len(names), 1))      # controller 0's n robots, then controller 1's
    robots = [controllers[name]() for name in names for _ in range(n)]  # in the same order as the rows of X
    recent = np.full((last, len(X)), np.inf)
    farthest = np.zeros(len(X))
    for t in range(steps):
        u = np.array([decide(x, t) for decide, x in zip(robots, X)]).reshape(-1, 1)
        X = system(X, np.clip(u, -20.0, 20.0))
        recent[t % last] = wrap_angle(X[:, 1])         # in [-pi, pi): upright is near 0 from either side
        farthest = np.maximum(farthest, np.abs(X[:, 0]))   # robot by robot
    held = np.all(np.abs(recent) < 0.2, axis=0) & (farthest <= rail)
    return {name: int(held[i * n:(i + 1) * n].sum()) for i, name in enumerate(names)}
""", "evaluate")
