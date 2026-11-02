"""Practice · Part 9 · MPC and MPPI: six tasks, from noise that is smooth in time to an arm whose planner must know
where a bouncing ball will be."""
from common import md, code, practice_cells

PART = 9
CELLS = []

CELLS.append(md(r"""
---
# Part 9 · MPC and MPPI

**What Part 9 taught** (`02_physics_and_control.ipynb`, Part 9): an open-loop plan fails as soon as the world
disagrees with it. MPC re-plans from the measured state at every step, applies the first control, and warm-starts
the next plan with the old one shifted (`run_mpc`); re-planning forgives a weak planner. Sampling planners need only
a batched step function and a batched cost: random shooting keeps the best sample, CEM refits a Gaussian to the
elites, MPPI moves its plan by the average of the noise weighted by $w_k \propto \exp(-(J_k - \min J)/\lambda)$
(`mppi_weights`); the effective sample size $1/\sum_k w_k^2$ counts the samples that matter. A cost can be anything
computable, a collision indicator included (9.6). Short predictions corrected by measurement make MPC tolerant of
a wrong model.

Conventions, as in the main notebook: a plan has shape `(H, m)`, a batch of plans `(N, H, m)`, states
`(N, H + 1, n)`; the cart-pole's state is $[p, \theta, \dot p, \dot\theta]$ with $\theta = 0$ upright, time steps of
0.02 s; the kinematic arm of 9.6 has two 1 m links, joint velocities as controls and steps of 0.05 s.
"""))

CELLS.append(code(r"""
from r101.dynamics import CartPoleParams, cartpole_dynamics, rk4_step
from r101.optimal import (discretize, linearize, lqr_infinite, lqr_finite, rollout, quadratic_cost, random_shooting,
                          cem, mppi_weights, mppi)
from r101.kinematics import ik_planar_2link
from r101.geometry import wrap_angle


def arm9_points(Q):
    '''Base, elbow and tip of 9.6's kinematic arm (two 1 m links) for joint angles Q (..., 2): three (..., 2) arrays.'''
    Q = np.asarray(Q, dtype=float)
    a1, a12 = Q[..., 0], Q[..., 0] + Q[..., 1]
    elbow = np.stack([np.cos(a1), np.sin(a1)], axis=-1)
    tip = elbow + np.stack([np.cos(a12), np.sin(a12)], axis=-1)
    return np.zeros_like(elbow), elbow, tip


def segment_distance(a, b, c):
    '''Distance from the points c to the segments from a to b, all (..., 2) and broadcast against each other.'''
    ab = b - a
    s = np.clip(np.sum((c - a) * ab, axis=-1) / np.sum(ab * ab, axis=-1), 0.0, 1.0)
    return np.linalg.norm(a + s[..., None] * ab - c, axis=-1)
"""))

# ------------------------------------------------------------------------------------------------------ P9.1
CELLS += practice_cells("P9.1", "Noise that is smooth in time", 1, "implement",
    r"""
"On a real robot" in 9.7: "Practical MPPI samples noise that is correlated in time." The simplest way: each step's
noise remembers a fraction $\beta$ of the previous step's, the rest is fresh (a first-order autoregressive process),
scaled so that **every step has the same spread** $\sigma$:

$$\varepsilon_0 = \sigma\,\xi_0, \qquad \varepsilon_t = \beta\,\varepsilon_{t-1} + c\,\sigma\,\xi_t, \qquad
\xi_t \sim \mathcal N(0, 1).$$

Choose $c$ so that the standard deviation of $\varepsilon_t$ is $\sigma$ at every $t$, then write
`correlated_noise(rng, n_samples, horizon, m, sigma, beta)`.

* **Receives** a NumPy generator `rng`, the numbers of samples, steps and controls, `sigma` (a number or an `(m,)`
  array: one spread per control) and `beta` in $[0, 1)$.
* **Returns** noise of shape `(n_samples, horizon, m)`, drawn from `rng` only.

With $\beta = 0$ it is the white noise of 9.5. The tests measure spreads and correlations over many samples.
""",
    r"""
def correlated_noise(rng, n_samples, horizon, m, sigma, beta):
    # YOUR CODE HERE
    raise NotImplementedError
""",
    r"""
def _tests(fn):
    rng = np.random.default_rng(0)
    eps = fn(rng, 20000, 12, 2, np.array([1.0, 3.0]), 0.8)
    assert eps is not None, "return the noise, shape (n_samples, horizon, m)"
    eps = np.asarray(eps, dtype=float)
    assert eps.shape == (20000, 12, 2), f"return shape (20000, 12, 2), got {eps.shape}"
    spread = eps.std(axis=0)                                               # (12, 2): one spread per step and control
    if spread[0].max() < 1e-9:
        raise AssertionError("the first step has no noise at all: epsilon_0 = sigma xi_0, not 0")
    if spread[-1, 0] > 1.4:
        raise AssertionError(f"the spread grows along the horizon (to {spread[-1].round(2)} at the last step): the "
                             "fresh part must be scaled down, so that beta^2 + c^2 = 1 keeps the variance at sigma^2")
    assert np.allclose(spread, [1.0, 3.0], rtol=0.03), (
        f"every step must have the spread sigma = (1, 3); the spreads per step are\n{spread.round(3)}")
    for lag in (1, 2, 4):
        corr = np.mean(eps[:, 5, 0] * eps[:, 5 + lag, 0]) / np.mean(eps[:, 5, 0] ** 2)
        assert abs(corr - 0.8**lag) < 0.03, (
            f"steps {lag} apart should be correlated by beta^{lag} = {0.8**lag:.3f}, got {corr:.3f}")
    cross = np.mean(eps[:, 5, 0] * eps[:, 5, 1]) / 3.0
    assert abs(cross) < 0.03, "the two controls' noises must be independent of each other"
    white = np.asarray(fn(np.random.default_rng(1), 20000, 6, 1, 0.5, 0.0), dtype=float)
    assert white.shape == (20000, 6, 1) and np.allclose(white.std(axis=0), 0.5, rtol=0.03), (
        "beta = 0: white noise of spread 0.5")
    assert abs(np.mean(white[:, 2, 0] * white[:, 3, 0])) < 0.01, "beta = 0: neighbouring steps must be uncorrelated"
    a, b = fn(np.random.default_rng(7), 3, 4, 1, 1.0, 0.5), fn(np.random.default_rng(7), 3, 4, 1, 1.0, 0.5)
    assert np.array_equal(np.asarray(a), np.asarray(b)), "draw from rng only, so that a seed reproduces the noise"
    single = [np.asarray(fn(np.random.default_rng(100 + s), 1, 12, 2, np.array([1.0, 3.0]), 0.8), dtype=float)
              for s in range(3000)]                                        # one sample per call, many calls
    assert all(e.shape == (1, 12, 2) and np.all(np.isfinite(e)) for e in single), (
        "n_samples = 1 (a single rollout per call) must work too: return finite noise of shape (1, horizon, m)")
    spread = np.concatenate(single).std(axis=0)
    assert np.allclose(spread, [1.0, 3.0], rtol=0.06), (
        f"one sample per call, over 3000 calls: the spreads per step are\n{spread.round(3)}\nnot sigma = (1, 3). The "
        "scale c must come from beta alone, not from the spread of the batch you drew")
""",
    [r"""If $\varepsilon_{t-1}$ has variance $\sigma^2$ and $\xi_t$ is independent of it, what is the variance of
$\beta\varepsilon_{t-1} + c\,\sigma\xi_t$? Set it equal to $\sigma^2$.""",
     r"""$\beta^2\sigma^2 + c^2\sigma^2 = \sigma^2$ gives $c = \sqrt{1 - \beta^2}$. Draw all the $\xi$ at once,
`xi = rng.standard_normal((n_samples, horizon, m))`, multiply by `sigma` (it broadcasts over the last axis), and
run the recursion along the horizon axis in a loop over $t$."""],
    r"""
def correlated_noise(rng, n_samples, horizon, m, sigma, beta):
    white = np.asarray(sigma) * rng.standard_normal((n_samples, horizon, m))
    eps = np.empty_like(white)
    eps[:, 0] = white[:, 0]
    for t in range(1, horizon):
        # beta^2 + (1 - beta^2) = 1: the variance stays sigma^2 at every step
        eps[:, t] = beta * eps[:, t - 1] + np.sqrt(1 - beta**2) * white[:, t]
    return eps
""", "correlated_noise")

# ------------------------------------------------------------------------------------------------------ P9.2
CELLS += practice_cells("P9.2", "The receding horizon that shrinks", 2, "debug",
    r"""
A colleague rewrote 9.2's loop so that it never shifts arrays at every step: it keeps the current plan and an index
into it, reads the next control from there, and builds a warm start only when it re-plans. In their tests the
planner's horizon shrinks from one plan to the next until the loop crashes, and the first control of every plan is
never used. Two bugs. Delete the first line, run the tests, find and fix both.

* `my_run_mpc(plan, world, x0, U0, steps, replan_every=1)` works like 9.2's `run_mpc`: every `replan_every` steps
  it calls `plan(x, U_warm)` with the **measured** state and a warm start, and gets a plan back; at every step it
  applies the next control of the current plan that has not been applied yet to `world(x, u, t)`. A plan made at
  step $t_0$ supplies its controls 0, 1, 2, ... at $t_0, t_0 + 1, t_0 + 2, \dots$
* The warm start has the horizon $H$ of `U0`, always: the first is `U0`; each later one is the current plan without
  the controls already applied, padded at the end with copies of its last control, or cut, to length $H$. Unlike
  `run_mpc`, the loop must accept a planner that returns a plan of another length than its warm start (one that
  plans further ahead, say, at least `replan_every` controls); most keep the horizon they are given, as `mppi`
  does.
* **Returns** `(X, U_applied)`: the states `(steps + 1, n)` and the controls applied `(steps, m)`.
* It must not change `U0`, nor any array that `plan` returned (a planner may keep it).
""",
    r"""
def my_run_mpc(plan, world, x0, U0, steps, replan_every=1):
    raise NotImplementedError("delete this line, run the tests, then find and fix the two bugs below")
    x, U = np.array(x0, dtype=float), np.array(U0, dtype=float)
    xs, us, i = [x], [], 0                              # i: the next control of the current plan
    for t in range(steps):
        if t % replan_every == 0:
            U = plan(x, U[i:])                          # warm start: the controls not applied yet
            i = 0
        i += 1
        u = U[i]                                        # the next control of the plan
        x = world(x, u, t)
        xs.append(x)
        us.append(u)
    return np.array(xs), np.array(us)
""",
    r"""
def _tests(fn):
    H = 8

    def recording_planner(extra):                       # returns plans `extra` controls longer than its warm start
        calls, returned, copies = [], [], []
        def plan(x, U_warm):
            calls.append((np.array(x, dtype=float), np.array(U_warm, dtype=float)))
            U = (100.0 * len(calls) + np.arange(len(U_warm) + extra))[:, None]   # plan c: 100c, 100c + 1, ...
            returned.append(U)
            copies.append(U.copy())
            return U
        return plan, calls, returned, copies

    world = lambda x, u, t: x + u                                     # the state adds up the controls applied
    for k, extra in ((1, 0), (3, 0), (2, 3)):
        plan, calls, returned, copies = recording_planner(extra)
        U0 = np.full((H, 1), -1.0)
        try:
            out = fn(plan, world, np.zeros(1), U0, 9, replan_every=k)
        except (IndexError, ValueError) as error:
            lengths = [len(warm) for _, warm in calls]
            longer = f" (this planner returns plans {extra} controls longer than their warm starts)" if extra else ""
            raise AssertionError(f"replan_every = {k}: {type(error).__name__} ({error}) after warm starts of {lengths} "
                                 f"controls{longer}: every warm start must have the horizon {H}, padded or cut"
                                 ) from None
        lengths = [len(warm) for _, warm in calls]
        if extra and lengths[1:] and lengths[1] != H:
            raise AssertionError(f"replan_every = {k}: the planner returns plans {extra} controls longer than its "
                                 f"warm start, and the next warm starts had {lengths[1:]} controls; every warm start "
                                 f"has the horizon of U0, {H}: cut it (or pad it) to {H}")
        assert all(n == H for n in lengths), (
            f"replan_every = {k}: the planner was warm-started with {lengths} controls; every warm start has the "
            f"horizon of U0, {H}: pad the controls not yet applied back to {H} with copies of the last one (a planner "
            "keeps the horizon it is given, so without the padding it shrinks at every plan)")
        assert out is not None and len(out) == 2, "return (X, U_applied)"
        X, U_applied = (np.asarray(a, dtype=float) for a in out)
        assert X.shape == (10, 1) and U_applied.shape == (9, 1), (
            f"9 steps: X is (10, 1) and U (9, 1); got {X.shape}, {U_applied.shape}")
        assert len(calls) == len(range(0, 9, k)), (
            f"replan_every = {k}: {len(range(0, 9, k))} plans in 9 steps, got {len(calls)}")
        applied = np.diff(X[:, 0])                                    # what the world really received
        want = np.array([100.0 * (t // k + 1) + t % k for t in range(9)])
        if np.allclose(applied, want + 1):
            raise AssertionError(f"replan_every = {k}: the first control applied after each plan is the plan's control "
                                 "1, not 0: the index moves on before the control is read")
        assert np.allclose(applied, want), (
            f"replan_every = {k}: the world received {applied.astype(int).tolist()}, "
            f"expected {want.astype(int).tolist()} (plan c holds 100c, 100c + 1, ...; between plans the controls must "
            "advance, one per step)")
        assert np.allclose(U_applied[:, 0], applied), (
            f"the logged controls {U_applied[:, 0].astype(int).tolist()} are not the ones the world received")
        assert all(np.array_equal(a, b) for a, b in zip(returned, copies)), (
            "a plan returned by the planner was changed afterwards: build the warm start as a new array")
        assert np.array_equal(U0, np.full((H, 1), -1.0)), "U0 was changed: the loop must not write into its inputs"
        assert np.array_equal(calls[0][1], U0), "the first plan is warm-started with U0"
        for c in range(1, len(calls)):
            prev = copies[c - 1]
            shifted = np.concatenate([prev[k:], np.repeat(prev[-1:], H, axis=0)])[:H]
            assert np.array_equal(calls[c][1], shifted), (
                f"replan_every = {k}: plan {c + 1} was warm-started with {calls[c][1][:, 0].astype(int).tolist()}; "
                f"the previous plan shifted by {k}, padded with its last control or cut to {H}, is "
                f"{shifted[:, 0].astype(int).tolist()}")
            assert np.allclose(calls[c][0], X[c * k]), "the planner must be given the state measured at that step"
""",
    [r"""Delete the first line; the first failure lists the lengths of the warm starts. Follow one plan by hand with
`replan_every = 1`: which of its controls is read at the step it was made, and what does the next call of `plan`
receive?""",
     r"""Bug 1: `U[i:]` drops the applied controls but never pads the warm start back: a planner keeps the horizon it
is given, so every plan is shorter than the last until `U[i]` falls off the end. Keep `H = len(U0)` and pad or
cut it to H: `np.concatenate([U[i:], np.repeat(U[-1:], H, axis=0)])[:H]` (a plan of any length). Bug 2: `i += 1`
comes before `u = U[i]`, so control 0 of each plan is skipped; read the control first, then move the index on."""],
    r"""
def my_run_mpc(plan, world, x0, U0, steps, replan_every=1):
    x, U = np.array(x0, dtype=float), np.array(U0, dtype=float)
    xs, us, i, H = [x], [], 0, len(U)                   # i: the next control of the current plan
    for t in range(steps):
        if t % replan_every == 0:
            warm = np.concatenate([U[i:], np.repeat(U[-1:], H, axis=0)])[:H]   # bug 1: padded or cut to the horizon H
            U = plan(x, warm)
            i = 0
        u = U[i]                                        # bug 2: read the control first ...
        i += 1                                          # ... then move on to the next one
        x = world(x, u, t)
        xs.append(x)
        us.append(u)
    return np.array(xs), np.array(us)
""", "my_run_mpc")

# ------------------------------------------------------------------------------------------------------ P9.3
CELLS += practice_cells("P9.3", "Choose the temperature by how many samples it listens to", 2, "implement",
    r"""
Quiz 9.3 showed that $\lambda$ has the units of the cost: write the cost in other units and a good temperature
becomes a bad one. Practical MPPI therefore often sets $\lambda$ at every update from the samples themselves, so
that the **effective sample size** $1/\sum_k w_k^2$ is a chosen number, say a tenth of the samples.

Write `temperature_for_ess(costs, ess)`.

* **Receives** the costs of $N$ rollouts, shape `(N,)` (any scale; one of them is the smallest), and the target
  effective sample size, $1 < \text{ess} < N$.
* **Returns** the temperature $\lambda > 0$ at which the weights $w_k \propto \exp(-(J_k - \min J)/\lambda)$ have that
  effective sample size, to 0.1 %.

`mppi_weights` is available. The effective sample size grows from 1 to $N$ as $\lambda$ goes from 0 to $\infty$.
The costs may be a thousandth or a million: the search must find its own bracket.
""",
    r"""
def temperature_for_ess(costs, ess):
    costs = np.asarray(costs, dtype=float)
    # YOUR CODE HERE: search lambda
    raise NotImplementedError
""",
    r"""
def _tests(fn):
    def ess_of(costs, lam):
        w = mppi_weights(costs, lam)
        return 1.0 / np.sum(w**2)

    rng = np.random.default_rng(0)
    costs = rng.gamma(2.0, 3.0, 256)
    lam = fn(costs, 25.6)
    assert lam is not None, "return the temperature, one number"
    assert np.ndim(lam) == 0, f"return one number, got shape {np.shape(lam)}"
    lam = float(lam)
    assert lam > 0, f"the temperature must be positive, got {lam}"
    got = ess_of(costs, lam)
    assert abs(got / 25.6 - 1) < 1e-3, (
        f"256 costs of order 6: at lambda = {lam:.5g} the effective sample size is {got:.3f}, not 25.6")
    for scale, n, target in [(1e-3, 100, 10.0), (1e6, 1000, 50.0), (1.0, 32, 1.05), (50.0, 64, 63.5),
                             (1e4, 500, 250.0)]:
        costs = scale * rng.gamma(2.0, 1.0, n) + scale * 7.0                 # shifted: only differences matter
        lam = float(fn(costs, target))
        got = ess_of(costs, lam)
        assert np.isfinite(lam) and lam > 0 and abs(got / target - 1) < 1e-3, (
            f"{n} costs of scale {scale:g}: wanted an effective sample size of {target}, at lambda = {lam:.4g} it is "
            f"{got:.4f}. Does the search widen its bracket until it contains the answer?")
    costs = rng.gamma(2.0, 1.0, 200)
    l1, l2 = float(fn(costs, 20.0)), float(fn(1000.0 * costs, 20.0))
    assert abs(l2 / l1 / 1000.0 - 1) < 5e-3, "costs 1000 times larger need a temperature 1000 times larger"
""",
    [r"""The effective sample size is monotone in $\lambda$, so a bisection finds it. On what scale should $\lambda$
be searched, when it might be $10^{-6}$ or $10^{6}$?""",
     r"""Search $\log\lambda$: start with a bracket such as $[10^{-3}, 10^{3}]$ times the spread of the costs (or any
bracket), widen it by factors of 10 until ESS(lo) < target < ESS(hi), then bisect on $\log\lambda$ until the two
ends agree to $10^{-6}$ (relative)."""],
    r"""
def temperature_for_ess(costs, ess):
    costs = np.asarray(costs, dtype=float)
    size = lambda lam: 1.0 / np.sum(mppi_weights(costs, lam) ** 2)
    scale = max(np.ptp(costs), 1e-300)                 # lambda is compared with differences of the costs
    lo, hi = 1e-3 * scale, 1e3 * scale
    while size(lo) > ess:
        lo /= 10
    while size(hi) < ess:
        hi *= 10
    while hi / lo - 1 > 1e-7:                          # bisect on log(lambda): the answer may be any order of magnitude
        mid = np.sqrt(lo * hi)
        lo, hi = (mid, hi) if size(mid) < ess else (lo, mid)
    return np.sqrt(lo * hi)
""", "temperature_for_ess")

# ------------------------------------------------------------------------------------------------------ P9.4
CELLS += practice_cells("P9.4", "How far a wrong model's predictions drift", 2, "measure",
    r"""
Section 9.7 ended: "Over the full horizon the wrong model's prediction of the pole angle is far off ... Over *one*
step the prediction is close, and one step is all that is ever executed." Measure how the error grows with the
prediction horizon.

A cart-pole (the true one, `CartPoleParams()`) was driven with random forces for 5 s and logged: states `X`
`(T + 1, 4)` and forces `U` `(T, 1)`. A planner's model believes the pole is 50 % heavier and 20 % longer. From every
logged state $x_k$, predict $h$ steps ahead with the model and the logged forces $u_k, \dots, u_{k+h-1}$ (open loop),
and compare the predicted pole angle with the logged $\theta_{k+h}$.

Write `prediction_error(F_model, X, U, horizons)`.

* **Receives** the model's step function `F_model(x, u)` (one RK4 step of 0.02 s; `u` has shape `(1,)`), the logs,
  and a list of horizons (steps).
* **Returns** one number per horizon: the root-mean-square of the pole-angle error, wrapped into $[-\pi, \pi)$
  (`wrap_angle`), over every start $k$ with $k + h \le T$.

The tests hold the true values for the log they make.
""",
    r"""
def prediction_error(F_model, X, U, horizons):
    X, U = np.asarray(X, dtype=float), np.asarray(U, dtype=float)
    # YOUR CODE HERE: one rms angle error per horizon
    raise NotImplementedError
""",
    r"""
def _tests(fn):
    dt = 0.02
    true_F = discretize(lambda x, u: cartpole_dynamics(x, u[..., 0]), dt)
    believed = CartPoleParams(mp=0.15, l=0.6)
    F_model = discretize(lambda x, u: cartpole_dynamics(x, u[..., 0], believed), dt)
    rng = np.random.default_rng(0)
    x, X, U, e = np.array([0.0, np.pi, 0.0, 0.0]), [], [], 0.0
    for k in range(250):                                                   # 5 s of smooth random forces from hanging
        e = 0.9 * e + np.sqrt(1 - 0.81) * 6.0 * rng.normal()
        X.append(x)
        U.append(np.array([e]))
        x = true_F(x, U[-1])
    X, U = np.array(X + [x]), np.array(U)
    horizons = [1, 5, 10, 25, 50]
    got = fn(F_model, X.copy(), U.copy(), horizons)
    assert got is not None, "return one rms error per horizon"
    got = np.asarray(got, dtype=float)
    assert got.shape == (5,), f"five horizons: return five numbers, got shape {got.shape}"
    if np.allclose(got, [1.044975, 1.053437, 1.064308, 1.099047, 1.165154], rtol=1e-4):
        raise AssertionError("every prediction started from X[0]: predict from each logged state x_k, h steps ahead")
    if np.allclose(got, [0.000917, 0.015587, 0.052113, 0.253832, 1.132009], rtol=1e-3):
        raise AssertionError("the forces are one step late: from x_k the first force is u_k = U[k]")
    if np.allclose(got, [0.00052767, 0.01255818, 0.40523805, 1.00309402, 1.5646007], rtol=1e-5):
        raise AssertionError("each angle was wrapped on its own before the difference: two angles just either side of "
                             "pi then differ by almost 2 pi. Wrap the difference of the angles instead")
    if np.allclose(got, [0.00052727, 0.01248097, 0.04640283, 0.24011007, 0.9798801], rtol=1e-5):
        raise AssertionError("one start is missing for every horizon: k runs from 0 to T - h inclusive (k + h <= T), "
                             "T - h + 1 starts")
    if np.allclose(got, [0.00042987, 0.01031119, 0.0388683, 0.20150786, 0.63701809], rtol=1e-5):
        raise AssertionError("that is the mean of the absolute errors; the statement asks for the root-mean-square")
    want = np.array([0.000528, 0.012558, 0.046317, 0.240030, 0.977450])
    assert np.allclose(got, want, rtol=2e-3), (
        f"rms angle errors for horizons {horizons}: expected {want}, got {got.round(6)}")
    assert np.allclose(fn(true_F, X, U, [1, 10]), 0, atol=1e-12), "with the true model every prediction is exact: 0"
""",
    [r"""Write one prediction first: for one horizon $h$ and one start $k$, which state does the model start from,
which forces does it receive, and which logged angle is it compared with? The rest is two loops.""",
     r"""Two loops: over the horizons, and over the start times $k = 0 \dots T - h$ (that is `range(len(U) - h + 1)`).
Each prediction is a short open-loop rollout from the logged state with the logged forces:
`rollout(F_model, X[k], U[k:k + h])` returns the predicted states, and its last row is compared with `X[k + h]`.""",
     r"""For each $h$: `errors = [wrap_angle(rollout(F_model, X[k], U[k:k + h])[-1, 1] - X[k + h, 1]) for k in
range(len(U) - h + 1)]`, then `np.sqrt(np.mean(np.square(errors)))`. Wrap the *difference*: the logged angle grows
past $2\pi$ as the pole spins."""],
    r"""
def prediction_error(F_model, X, U, horizons):
    X, U = np.asarray(X, dtype=float), np.asarray(U, dtype=float)
    out = []
    for h in horizons:
        errors = [wrap_angle(rollout(F_model, X[k], U[k:k + h])[-1, 1] - X[k + h, 1])   # open loop from x_k
                  for k in range(len(U) - h + 1)]
        out.append(np.sqrt(np.mean(np.square(errors))))
    return np.array(out)
""", "prediction_error")

# ------------------------------------------------------------------------------------------------------ P9.5
CELLS += practice_cells("P9.5", "MPPI on a quadratic, exactly", 3, "derive and verify",
    r"""
Section 9.5 read MPPI's weights as a softmax and its update as a maximum-likelihood fit. Make that exact on the one
problem where it can be: a quadratic cost

$$J(U) = \tfrac12 (U - U^*)^\top H\,(U - U^*) + \text{const}, \qquad H \text{ symmetric positive definite},$$

with noise $\varepsilon \sim \mathcal N(0, \sigma^2 I)$ around the current plan $U$ and infinitely many samples. The
update is the weighted mean of the noise,

$$\Delta = \frac{\mathbb E[\varepsilon\, e^{-J(U + \varepsilon)/\lambda}]}
{\mathbb E[e^{-J(U + \varepsilon)/\lambda}]}.$$

Derive it in closed form (the weight times the Gaussian density of $\varepsilon$ is again a Gaussian in
$\varepsilon$: complete the square), then write `mppi_expected_update(H, U_star, U, sigma, lam)`.

* **Receives** `H` (n, n), the optimum `U_star` and the current plan `U` (n each, a plan flattened), `sigma` and the
  temperature `lam` (both positive).
* **Returns** $\Delta$, shape `(n,)`.

Then read off the two limits, which the tests check: $\lambda \to 0$ (where does one update take the plan?) and
$\lambda \to \infty$ (compare with the gradient $\nabla J = H(U - U^*)$: a sampling planner doing gradient descent).
`mppi` and `mppi_weights` are switched off during your call (here and inside `r101`); the tests compare with a Monte
Carlo average of 400 000 samples.
""",
    r"""
def mppi_expected_update(H, U_star, U, sigma, lam):
    # YOUR CODE HERE: a formula
    raise NotImplementedError
""",
    r"""
def _tests(fn):
    import time
    rng = np.random.default_rng(0)
    n = 4
    G = rng.normal(size=(n, n))
    H, U_star, U = G @ G.T + 0.5 * np.eye(n), rng.normal(size=n), rng.normal(size=n)

    def switched_off(call, names, why):                # call() with these functions refused, here and in r101
        import sys
        def refuse(*args, **kwargs):
            raise AssertionError(why)
        space = getattr(fn, "__globals__", globals())
        saved = [(space, n, space[n]) for n in names if n in space]
        saved += [(vars(m), n, getattr(m, n)) for k, m in list(sys.modules.items())
                  if m is not None and k.split(".")[0] == "r101" for n in names if hasattr(m, n)]
        for d, n, _ in saved:
            d[n] = refuse
        try:
            return call()
        finally:
            for d, n, f in reversed(saved):
                d[n] = f

    def call(*args):
        start = time.perf_counter()
        out = switched_off(lambda: fn(*args), ["mppi", "mppi_weights"],
                           "mppi and mppi_weights are switched off in this task: derive the update")
        spent = time.perf_counter() - start
        assert out is not None, "return the update, shape (n,)"
        assert spent < 0.05, f"that took {1000 * spent:.0f} ms: a formula, not a sampler"
        return np.asarray(out, dtype=float)

    for sigma, lam in [(0.5, 1.0), (1.0, 0.1), (0.3, 10.0)]:
        got = call(H, U_star, U, sigma, lam)
        assert got.shape == (n,), f"return shape ({n},), got {got.shape}"
        eps = sigma * rng.standard_normal((400000, n))                     # the Monte Carlo judge
        J = 0.5 * np.einsum("ki,ij,kj->k", U + eps - U_star, H, U + eps - U_star)
        w = mppi_weights(J, lam)
        sampled = w @ eps
        spread = np.sqrt(np.sum(w**2)) * sigma                             # the judge's own noise, roughly
        assert np.allclose(got, sampled, atol=6 * spread + 1e-3), (
            f"sigma = {sigma}, lambda = {lam}: 400 000 samples average to {sampled.round(4)}, you say {got.round(4)}")
    got = call(H, U_star, U, 0.5, 1e-9)
    assert np.allclose(got, U_star - U, atol=1e-6), (
        f"lambda -> 0: the weights pick out the best possible sample, and the update jumps to the optimum, "
        f"U_star - U = {(U_star - U).round(4)}; got {got.round(4)}")
    lam = 1e7
    got = call(H, U_star, U, 0.5, lam)
    grad = H @ (U - U_star)
    assert np.allclose(got * lam / 0.25, -grad, rtol=1e-4), (
        "lambda -> infinity: the update becomes a small step down the gradient, -(sigma^2 / lambda) H (U - U_star)")
    assert np.allclose(call(np.diag([2.0, 0.5]), np.array([1.0, -1.0]), np.zeros(2), 1.0, 1.0), [2 / 3, -1 / 3]), (
        "H = diag(2, 0.5), U_star = (1, -1), U = 0, sigma = lambda = 1: the update is (2/3, -1/3)")
""",
    [r"""Write the weighted density of $\varepsilon$: $\exp\!\big(-\tfrac{|\varepsilon|^2}{2\sigma^2}\big)\,
\exp\!\big(-\tfrac{J(U + \varepsilon)}{\lambda}\big)$. Both exponents are quadratic in $\varepsilon$, so the product
is an unnormalised Gaussian; $\Delta$ is its mean.""",
     r"""With $d = U - U^*$: the exponent is $-\tfrac12 \varepsilon^\top (I/\sigma^2 + H/\lambda)\,\varepsilon -
\varepsilon^\top H d/\lambda$ + const. A Gaussian $\exp(-\tfrac12 \varepsilon^\top A \varepsilon + b^\top \varepsilon)$
has the mean $A^{-1} b$.""",
     r"""$\Delta = (I/\sigma^2 + H/\lambda)^{-1} (-H d/\lambda) = (\sigma^2 H + \lambda I)^{-1}\,\sigma^2 H\,(U^* - U)$:
`np.linalg.solve(sigma**2 * H + lam * np.eye(n), sigma**2 * H @ (U_star - U))`. For $\lambda \to 0$ this is
$U^* - U$; for $\lambda \to \infty$ it is $-(\sigma^2/\lambda)\nabla J$."""],
    r"""
def mppi_expected_update(H, U_star, U, sigma, lam):
    H = np.asarray(H, dtype=float)
    # the Gaussian noise density times exp(-J / lam) is a Gaussian with precision I / sigma^2 + H / lam: its mean
    return np.linalg.solve(sigma**2 * H + lam * np.eye(len(H)), sigma**2 * H @ (np.asarray(U_star) - np.asarray(U)))
""", "mppi_expected_update")

# ------------------------------------------------------------------------------------------------------ P9.6
CELLS += practice_cells("P9.6", "Dodge a bouncing ball", 3, "extend",
    r"""
In 9.6 the obstacle stood still, so the cost of a rollout could check every state against one disc. Now it moves,
and not in a straight line: a disc of radius `radius` whose centre starts at `centre0` with the velocity `velocity`
(m/s) and moves like a billiard ball in the box `box = (x_lo, x_hi, y_lo, y_hi)`: in straight lines, and when the
centre reaches a wall, the velocity's component across that wall changes sign (only the centre bounces; the disc's
edge may cross the walls). A rollout's state $j$ steps ahead must be checked against where the disc **will be**
then. But `mppi` hands the step function and the cost nothing but states and controls. Design the state.

Write `bouncing_obstacle_problem(target, centre0, velocity, radius, box)`, which returns `(step, cost, make_state)`.

* The arm is 9.6's kinematic arm: two 1 m links, joint angles $q$, joint velocities $u$ as controls, steps of
  0.05 s, $q \leftarrow q + 0.05\,u$.
* **The state is yours to design**, with as many entries as you need. `make_state(q)` builds the states at $t = 0$
  from joint angles `q` `(..., 2)`; `step(X, U)` takes states `(..., n)` and controls `(..., 2)` and returns the
  states 0.05 s later, **exactly**: when a bounce falls between two steps, the disc must be where the bounced motion
  puts it at the next step.
* `cost(X, U)` takes `X` `(K, H + 1, n)` and `U` `(K, H, 2)` and returns `(K,)`: the sum over all $H + 1$ states of
  the squared distance from the tip to `target`, plus 0.01 times the sum of the squared controls, plus **100 for
  every state at which the arm (either link) comes within `radius + 0.02` of the disc's centre at that state's own
  time**.
* `arm9_points(Q)` and `segment_distance(a, b, c)` from this Part's first cell give the arm's points and
  point-to-segment distances, batched.

The tests make states only with your `make_state` and move them only with your `step`. They check the reach and
effort terms on a rollout that moves the arm from a pose off the target, then hold the arm still with its tip on
the target and count the states in collision in windows of 21 states, while a disc bounces round the box for 5 s,
off three of its walls, twice between two steps; and they place still discs on the elbow and on the first link.
""",
    r"""
def bouncing_obstacle_problem(target, centre0, velocity, radius, box):
    target, centre0, velocity = (np.asarray(a, dtype=float) for a in (target, centre0, velocity))
    x_lo, x_hi, y_lo, y_hi = box

    def make_state(q):
        # YOUR CODE HERE: states (..., n) at t = 0 from joint angles (..., 2)
        raise NotImplementedError

    def step(X, U):
        # YOUR CODE HERE
        raise NotImplementedError

    def cost(X, U):
        # YOUR CODE HERE
        raise NotImplementedError

    return step, cost, make_state
""",
    r"""
def _tests(fn):
    target = np.array([1.2, 1.2])
    q_hold = ik_planar_2link(target, [1.0, 1.0])                          # the tip on the target
    box = (-1.0, 3.2, 0.7, 2.6)
    out = fn(target, np.array([2.4, 1.6]), np.array([1.4, -0.3]), 0.3, box)
    assert out is not None and len(out) == 3, "return (step, cost, make_state)"
    step, cost, make_state = out
    x0 = make_state(np.array(q_hold))
    assert x0 is not None and np.ndim(x0) == 1, "make_state(q) for one q (2,) returns one state (n,)"
    X3 = make_state(np.zeros((4, 7, 2)))
    n = np.shape(X3)[-1]
    assert np.shape(X3) == (4, 7, n) and np.shape(step(X3, np.ones((4, 7, 2)))) == (4, 7, n), (
        "make_state and step must work on any batch shape: (..., 2) gives (..., n)")

    def rollout_from(q, U):                                               # states only through make_state and step
        X = [make_state(np.array([q]))]
        for u in U[0]:
            X.append(step(X[-1], u[None]))
        return np.stack([np.asarray(s, dtype=float) for s in X], axis=1)

    U = np.zeros((1, 20, 2))                                              # 1. reach and effort, the disc far away
    U[0, :, 1] = 0.4
    far = fn(target, np.array([3.0, 2.5]), np.array([0.0, 0.0]), 0.1, (-5.0, 5.0, -5.0, 5.0))
    step_f, cost_f, make_f = far
    q_start = q_hold + np.array([0.0, -0.3])                            # the tip off the target at the first state
    X = [make_f(np.array([q_start]))]
    for u in U[0]:
        X.append(step_f(X[-1], u[None]))
    X = np.stack([np.asarray(s, dtype=float) for s in X], axis=1)
    q_path = q_start + 0.05 * np.arange(21)[:, None] * np.array([0.0, 0.4])
    want = np.sum((arm9_points(q_path)[2] - target) ** 2) + 0.01 * np.sum(U**2)
    got = float(np.asarray(cost_f(X, U))[0])
    assert np.isclose(got, want), (
        f"the elbow opening at 0.4 rad/s for 1 s from 0.3 rad short of the target, the disc far away: reach plus "
        f"effort is {want:.4f}, your cost {got:.4f}. Does step move the joints by 0.05 u, and does the reach sum all "
        "21 states, the first one included?")

    X = rollout_from(q_hold, np.zeros((1, 100, 2)))                       # 2. the arm still, the disc bouncing for 5 s
    counts = [round(float(np.asarray(cost(X[:, w:w + 21], np.zeros((1, 20, 2))))[0]) / 100)
              for w in (0, 20, 40, 60, 80)]
    if counts == [0, 0, 0, 0, 0]:
        raise AssertionError("no state is ever in collision, yet the disc bounces off the wall x = 3.2 at t = 0.57 s "
                             "and comes back through the arm from t = 1.2 s: does your disc bounce (and move at all)?")
    if counts == [0, 6, 5, 0, 4]:
        raise AssertionError(f"collisions per window {counts}, expected [0, 5, 6, 0, 2]: the disc turned back before "
                             "it reached the wall (the whole step reversed, or the velocity flipped before moving). "
                             "Move it the full step, then fold back only the overshoot past the wall")
    if counts in ([0, 4, 7, 0, 0],):
        raise AssertionError(f"collisions per window {counts}, expected [0, 5, 6, 0, 2]: a bounce fell between two "
                             "steps and the disc ended the step on the wrong side or on the wall. Fold the overshoot "
                             "back: the centre goes as far back into the box as it would have gone past the wall")
    if counts == [0, 5, 6, 0, 15]:
        raise AssertionError(f"collisions per window {counts}, expected [0, 5, 6, 0, 2]: the disc reaches the box's "
                             "floor y = 0.7 at t = 3 s and must bounce off it too (every wall, both components)")
    assert counts == [0, 5, 6, 0, 2], (
        f"the arm held still, the disc bouncing for 5 s: the numbers of states in collision in the windows starting at "
        f"0, 1, 2, 3 and 4 s should be [0, 5, 6, 0, 2]; yours {counts}")
    still = fn(target, arm9_points(q_hold)[1], np.array([0.0, 0.0]), 0.3, (-5.0, 5.0, -5.0, 5.0))   # 3. on the elbow
    X = []
    X.append(still[2](np.array([q_hold])))
    for _ in range(20):
        X.append(still[0](X[-1], np.zeros((1, 2))))
    X = np.stack([np.asarray(s, dtype=float) for s in X], axis=1)
    got = float(np.asarray(still[1](X, np.zeros((1, 20, 2))))[0])
    assert not np.isclose(got, 4200.0), (
        "a disc sitting on the elbow touches both links at every one of the 21 states: 100 per state in collision "
        "(2100), not per link (4200). Count states, not links")
    assert np.isclose(got, 2100.0), f"a disc sitting on the elbow, 21 states all in collision: expected 2100, got {got}"
    middle = arm9_points(q_hold)[1] / 2                                   # 4. a still disc on the first link's middle
    first = fn(target, middle, np.array([0.0, 0.0]), 0.1, (-5.0, 5.0, -5.0, 5.0))
    X = [first[2](np.array([q_hold]))]
    for _ in range(20):
        X.append(first[0](X[-1], np.zeros((1, 2))))
    X = np.stack([np.asarray(s, dtype=float) for s in X], axis=1)
    got = float(np.asarray(first[1](X, np.zeros((1, 20, 2))))[0])
    assert np.isclose(got, 2100.0), (
        f"a small disc sitting on the middle of the first link (base to elbow), 21 states: every one is in collision, "
        f"2100; got {got:.0f}. Either link counts, the first one too")
""",
    [r"""What must a state carry so that `cost` can place the disc, and `step` can move it on? Think of the disc as a
second body that your step function simulates alongside the arm.""",
     r"""Carry the disc in the state, its centre and its velocity: $[q_1, q_2, c_x, c_y, v_x, v_y]$. `make_state`
appends `centre0` and `velocity` to every `q`; `step` moves the joints by $0.05\,u$ and the centre by $0.05\,v$, and
where the new centre has left the box, reflects it back across that wall ($c \leftarrow 2\,\text{wall} - c$) and
flips that component of $v$. (Carrying only the time also works, with the straight-line motion folded into the box,
a triangle wave in each coordinate; the reflection is simpler.)""",
     r"""`make_state`: `np.concatenate([q, np.broadcast_to(np.concatenate([centre0, velocity]), q.shape[:-1] + (4,))],
axis=-1)`. `step`: `Xn = np.array(X, dtype=float)`, `Xn[..., :2] += 0.05 * U`, `Xn[..., 2:4] += 0.05 * Xn[..., 4:]`,
then for each axis `i` with walls `lo, hi`: `over = Xn[..., 2 + i] > hi`, `Xn[..., 2 + i] = np.where(over, 2 * hi -
Xn[..., 2 + i], Xn[..., 2 + i])`, `Xn[..., 4 + i] = np.where(over, -Xn[..., 4 + i], Xn[..., 4 + i])`, and the same
below `lo`. `cost`: the centre of every state is `X[..., 2:4]`."""],
    r"""
def bouncing_obstacle_problem(target, centre0, velocity, radius, box):
    target, centre0, velocity = (np.asarray(a, dtype=float) for a in (target, centre0, velocity))
    x_lo, x_hi, y_lo, y_hi = box

    def make_state(q):                                           # [q1, q2, cx, cy, vx, vy]: the disc rides along
        angles = np.asarray(q, dtype=float)
        disc = np.broadcast_to(np.concatenate([centre0, velocity]), angles.shape[:-1] + (4,))
        return np.concatenate([angles, disc], axis=-1)

    def step(X, U):
        X_next = np.array(X, dtype=float)
        X_next[..., :2] += 0.05 * np.asarray(U)                  # the kinematic arm
        X_next[..., 2:4] += 0.05 * X_next[..., 4:6]              # the disc, in a straight line ...
        for i, (lo, hi) in enumerate([(x_lo, x_hi), (y_lo, y_hi)]):
            c, v = X_next[..., 2 + i], X_next[..., 4 + i]
            past = np.where(c > hi, hi, np.where(c < lo, lo, np.nan))   # the wall it went past, if any
            out = ~np.isnan(past)
            X_next[..., 2 + i] = np.where(out, 2 * np.nan_to_num(past) - c, c)   # ... folded back off the wall
            X_next[..., 4 + i] = np.where(out, -v, v)
        return X_next

    def cost(X, U):
        base, elbow, tip = arm9_points(X[..., :2])
        centre = X[..., 2:4]                                     # where the disc is at each state's own time
        clearance = np.minimum(segment_distance(base, elbow, centre), segment_distance(elbow, tip, centre))
        hits = (clearance < radius + 0.02).sum(axis=-1)
        reach = np.sum((tip - target) ** 2, axis=(-2, -1))
        return reach + 0.01 * np.sum(np.asarray(U) ** 2, axis=(-2, -1)) + 100.0 * hits

    return step, cost, make_state
""", "bouncing_obstacle_problem")
