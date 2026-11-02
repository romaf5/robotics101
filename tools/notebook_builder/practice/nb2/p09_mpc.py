"""Practice · Part 9 · MPC and MPPI: six tasks, from noise that is smooth in time to an arm that dodges a moving
obstacle by putting time into its state."""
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

$$\varepsilon_0 = \sigma\,\xi_0, \qquad \varepsilon_t = \beta\,\varepsilon_{t-1} + c\,\sigma\,\xi_t, \qquad \xi_t \sim \mathcal N(0, 1).$$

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
CELLS += practice_cells("P9.2", "The receding horizon that slips", 2, "debug",
    r"""
A colleague rewrote 9.2's loop. It applies each plan's controls one step late, repeats a control between plans
instead of moving on through the plan, and the controls it logs do not match what the motor did. Two bugs. Delete
the first line, run the tests, find and fix both.

* `my_run_mpc(plan, world, x0, U0, steps, replan_every=1)` behaves as 9.2's `run_mpc`: every `replan_every` steps
  it calls `plan(x, U_warm)` with the **measured** state and the warm start, and gets a plan `(H, m)`; at every step
  it applies the first control of the current plan to `world(x, u, t)` and then shifts the plan by one step (drop
  the first control, repeat the last), so a plan made at step $t_0$ supplies its controls 0, 1, 2, ... at
  $t_0, t_0 + 1, t_0 + 2, \dots$, and the next call of `plan` receives it shifted by `replan_every`.
* **Returns** `(X, U_applied)`: the states `(steps + 1, n)` and the controls applied `(steps, m)`.
* It must not change `U0`, nor any array that `plan` returned (a planner may keep it).
""",
    r"""
def my_run_mpc(plan, world, x0, U0, steps, replan_every=1):
    raise NotImplementedError("delete this line, run the tests, then find and fix the two bugs below")
    x, U = np.asarray(x0, dtype=float), np.asarray(U0, dtype=float)
    xs, us = [x], []
    for t in range(steps):
        if t % replan_every == 0:
            U = plan(x, U)                              # plan from the measured state, warm-started
            U[:-1] = U[1:]                              # the warm start for the next plan: shifted by one step
        u = U[0]                                        # apply the first control
        x = world(x, u, t)
        xs.append(x)
        us.append(u)
    return np.array(xs), np.array(us)
""",
    r"""
def _tests(fn):
    H = 8

    def recording_planner():
        calls, returned, copies = [], [], []
        def plan(x, U_warm):
            calls.append((np.array(x, dtype=float), np.array(U_warm, dtype=float)))
            U = (100.0 * len(calls) + np.arange(H))[:, None]        # plan c holds 100c, 100c + 1, ..., 100c + 7
            returned.append(U)
            copies.append(U.copy())
            return U
        return plan, calls, returned, copies

    world = lambda x, u, t: x + u                                     # the state adds up the controls applied
    for k in (1, 3):
        plan, calls, returned, copies = recording_planner()
        U0 = np.full((H, 1), -1.0)
        out = fn(plan, world, np.zeros(1), U0, 9, replan_every=k)
        assert out is not None and len(out) == 2, "return (X, U_applied)"
        X, U_applied = (np.asarray(a, dtype=float) for a in out)
        assert X.shape == (10, 1) and U_applied.shape == (9, 1), (
            f"9 steps: X is (10, 1) and U (9, 1); got {X.shape}, {U_applied.shape}")
        assert len(calls) == 9 // k, f"replan_every = {k}: {9 // k} plans in 9 steps, got {len(calls)}"
        applied = np.diff(X[:, 0])                                    # what the world really received
        want = np.array([100.0 * (t // k + 1) + t % k for t in range(9)])
        if np.allclose(applied, want + 1):
            raise AssertionError(f"replan_every = {k}: the first control applied after each plan is the plan's control "
                                 "1, not 0: the plan was shifted before its first control was used")
        assert np.allclose(applied, want), (
            f"replan_every = {k}: the world received {applied.astype(int).tolist()}, expected {want.astype(int).tolist()} "
            "(plan c holds 100c, 100c + 1, ...; between plans the controls must advance, one per step)")
        assert np.allclose(U_applied[:, 0], applied), (
            f"the logged controls {U_applied[:, 0].astype(int).tolist()} are not the ones the world received: u is a "
            "view into the plan, and the shift that follows overwrites it")
        assert all(np.array_equal(a, b) for a, b in zip(returned, copies)), (
            "a plan returned by the planner was changed afterwards: shift into a new array, never in place")
        assert np.array_equal(U0, np.full((H, 1), -1.0)), "U0 was changed: the loop must not write into its inputs"
        assert np.array_equal(calls[0][1], U0), "the first plan is warm-started with U0"
        for c in range(1, len(calls)):
            prev = copies[c - 1]
            shifted = np.concatenate([prev[k:], np.repeat(prev[-1:], k, axis=0)])
            assert np.array_equal(calls[c][1], shifted), (
                f"replan_every = {k}: plan {c + 1} was warm-started with {calls[c][1][:, 0].astype(int).tolist()}; "
                f"the previous plan shifted by {k} is {shifted[:, 0].astype(int).tolist()}")
            assert np.allclose(calls[c][0], X[c * k]), "the planner must be given the state measured at that step"
""",
    [r"""Delete the first line; the first failure says what the world received. Follow one plan by hand: it is made at
step $t_0$; which of its controls is applied at $t_0$, and which at $t_0 + 1$? Then look at the line that shifts and
ask when it runs.""",
     r"""Bug 1: the shift sits inside the `if`, right after planning: the plan's control 0 is never used, and between
plans nothing advances. Shift after applying the control, at every step. Bug 2: `U[:-1] = U[1:]` writes into the
planner's array (and `np.asarray` does not copy `U0`), and `u = U[0]` is a view into it, so the shift also rewrites
the logged control. Build a new array: `U = np.concatenate([U[1:], U[-1:]])`."""],
    r"""
def my_run_mpc(plan, world, x0, U0, steps, replan_every=1):
    x, U = np.asarray(x0, dtype=float), np.array(U0, dtype=float)       # a copy: the loop never writes into U0
    xs, us = [x], []
    for t in range(steps):
        if t % replan_every == 0:
            U = plan(x, U)                              # plan from the measured state, warm-started
        u = U[0]                                        # apply the first control of the current plan
        x = world(x, u, t)
        xs.append(x)
        us.append(u)
        U = np.concatenate([U[1:], U[-1:]])             # bugs 1 and 2: shift at every step, into a new array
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
    for scale, n, target in [(1e-3, 100, 10.0), (1e6, 1000, 50.0), (1.0, 32, 1.05), (50.0, 64, 63.5), (1e4, 500, 250.0)]:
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
    want = np.array([0.000528, 0.012558, 0.046317, 0.240030, 0.977450])
    assert np.allclose(got, want, rtol=2e-3), (
        f"rms angle errors for horizons {horizons}: expected {want}, got {got.round(6)}. Wrap the difference of the "
        "angles, not each angle (the pole spins several times in this log)")
    assert np.allclose(fn(true_F, X, U, [1, 10]), 0, atol=1e-12), "with the true model every prediction is exact: 0"
""",
    [r"""Two loops: over the horizons, and over the start times $k = 0 \dots T - h$. Each prediction is a short rollout
from the logged state, with the logged forces. `rollout(F_model, X[k], U[k:k + h])` returns the predicted states.""",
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

$$\Delta = \frac{\mathbb E[\varepsilon\, e^{-J(U + \varepsilon)/\lambda}]}{\mathbb E[e^{-J(U + \varepsilon)/\lambda}]}.$$

Derive it in closed form (the weight times the Gaussian density of $\varepsilon$ is again a Gaussian in
$\varepsilon$: complete the square), then write `mppi_expected_update(H, U_star, U, sigma, lam)`.

* **Receives** `H` (n, n), the optimum `U_star` and the current plan `U` (n each, a plan flattened), `sigma` and the
  temperature `lam` (both positive).
* **Returns** $\Delta$, shape `(n,)`.

Then read off the two limits, which the tests check: $\lambda \to 0$ (where does one update take the plan?) and
$\lambda \to \infty$ (compare with the gradient $\nabla J = H(U - U^*)$: a sampling planner doing gradient descent).
`mppi` and `mppi_weights` are blocked during your call; the tests compare with a Monte Carlo average of 400 000
samples.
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
    kept = {name: globals()[name] for name in ("mppi", "mppi_weights")}

    def blocked(name):
        def refuse(*args, **kwargs):
            raise AssertionError(f"{name} is blocked in this task: derive the update")
        return refuse

    def call(*args):
        globals().update({name: blocked(name) for name in kept})
        try:
            start = time.perf_counter()
            out = fn(*args)
            spent = time.perf_counter() - start
        finally:
            globals().update(kept)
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
CELLS += practice_cells("P9.6", "Dodge a moving obstacle: time in the state", 3, "extend",
    r"""
In 9.6 the obstacle stood still, so the cost of a rollout could check every state against one disc. Now it moves:
its centre is $c(t) = c_0 + v\,t$. A rollout's state at step $j$ must be checked against where the obstacle **will
be** at that state's time, and MPPI's step function and cost receive only states and controls. The fix is to make
time part of the state.

Write `moving_obstacle_problem(target, centre0, velocity, radius)`, which returns `(step, cost)` for `mppi`.

* The state is $x = [q_1, q_2, t]$: 9.6's kinematic arm (two 1 m links) and the time in seconds.
  `step(X, U)` takes states `(..., 3)` and joint velocities `(..., 2)` and returns the next states, one step of
  0.05 s: $q \leftarrow q + 0.05\,u$, $t \leftarrow t + 0.05$.
* `cost(X, U)` takes `X` `(K, H + 1, 3)` and `U` `(K, H, 2)` and returns `(K,)`: the sum over all $H + 1$ states of
  the squared distance from the tip to `target`, plus 0.01 times the sum of the squared controls, plus **100 for
  every state at which the arm (either link) comes within `radius + 0.02` of the obstacle's centre at that state's
  own time**.
* `arm9_points(Q)` and `segment_distance(a, b, c)` from this Part's first cell give the arm's points and
  point-to-segment distances, batched.

The tests check `step` and `cost` on hand-made rollouts, then run `mppi` with them in a receding-horizon loop:
the arm holds its tip on a target while a disc sweeps through it at 1.2 m/s, and must never touch the disc.
""",
    r"""
def moving_obstacle_problem(target, centre0, velocity, radius):
    target, centre0, velocity = (np.asarray(a, dtype=float) for a in (target, centre0, velocity))

    def step(X, U):
        # YOUR CODE HERE
        raise NotImplementedError

    def cost(X, U):
        # YOUR CODE HERE
        raise NotImplementedError

    return step, cost
""",
    r"""
def _tests(fn):
    target = np.array([1.2, 1.2])
    q_hold = ik_planar_2link(target, [1.0, 1.0])                          # the tip on the target
    centre0, velocity, radius = np.array([3.4, 1.2]), np.array([-1.2, 0.0]), 0.3
    out = fn(target, centre0, velocity, radius)
    assert out is not None and len(out) == 2, "return (step, cost)"
    step, cost = out
    X = step(np.array([[0.1, 0.2, 1.0]]), np.array([[2.0, -1.0]]))
    assert X is not None, "step must return the next states"
    assert np.allclose(np.asarray(X), [[0.2, 0.15, 1.05]]), (
        f"from (0.1, 0.2) at t = 1 with u = (2, -1): expected (0.2, 0.15, 1.05), got {np.asarray(X)}")
    X3 = step(np.zeros((4, 7, 3)), np.ones((4, 7, 2)))
    assert np.shape(X3) == (4, 7, 3) and np.allclose(np.asarray(X3)[..., 2], 0.05), (
        "step must work on any batch shape (..., 3)")

    def still(t0, H=20):                                                  # the arm holding its pose, from time t0
        X = np.tile(np.array([*q_hold, 0.0]), (1, H + 1, 1))
        X[..., 2] = t0 + 0.05 * np.arange(H + 1)
        return X, np.zeros((1, H, 2))

    early = float(np.asarray(cost(*still(0.0)))[0])                       # t = 0 ... 1 s: the disc is still far away
    assert np.isfinite(early) and abs(early) < 1e-9, (
        f"the tip on the target, not moving, the disc far away (it reaches the tip at t = 1.83 s): the cost must be 0, "
        f"got {early}")
    passing = float(np.asarray(cost(*still(1.3)))[0])                     # t = 1.3 ... 2.3 s: the disc sweeps through
    if passing < 1:
        raise AssertionError("from t = 1.3 s to 2.3 s the disc passes through the tip, yet the cost is 0: the states "
                             "were checked against the disc where it was at the first state's time (0.6 m away) or at "
                             "t = 0. Check each state against the obstacle at its own time, X[..., 2]")
    assert np.isclose(passing, 1100.0), (
        f"from t = 1.3 s, 21 states 0.05 s apart: the arm (either link) is within radius + 0.02 of the moving centre at "
        f"11 of them (t = 1.60 ... 2.10 s), a cost of 1100; got {passing}")
    X, U = still(0.0)
    U = np.full((1, 20, 2), 0.5)
    assert np.isclose(float(np.asarray(cost(X, U))[0]), 0.01 * 20 * 2 * 0.25), (
        "the control cost is 0.01 times the sum of u^2")
    X[0, :, 1] += 0.3                                                     # bend the elbow: the tip leaves the target
    tip_off = np.sum((arm9_points(X[0, :, :2])[2] - target) ** 2)
    assert np.isclose(float(np.asarray(cost(X, np.zeros((1, 20, 2))))[0]), tip_off), (
        "the reach cost is the squared tip-to-target distance summed over all H + 1 states")

    rng = np.random.default_rng(0)                                        # the closed loop: hold, dodge, come back
    x, plan, xs = np.array([*q_hold, 0.0]), np.zeros((30, 2)), []
    for _ in range(120):
        plan = mppi(step, cost, x, plan, 256, 1.0, 10.0, rng, u_limit=2.0)[0]
        x = np.asarray(step(x, np.clip(plan[0], -2.0, 2.0)), dtype=float)
        xs.append(x)
        plan = np.concatenate([plan[1:], plan[-1:]])
    xs = np.array(xs)
    base, elbow, tip = arm9_points(xs[:, :2])
    centre = centre0 + velocity * xs[:, 2:3]
    gap = np.minimum(segment_distance(base, elbow, centre), segment_distance(elbow, tip, centre)) - radius
    assert gap.min() > 0, (
        f"the arm touched the moving disc (it came {-1000 * gap.min():.0f} mm inside it) at t = {xs[np.argmin(gap), 2]:.2f} s")
    assert np.linalg.norm(tip[-1] - target) < 0.1, (
        f"after 6 s the tip is {np.linalg.norm(tip[-1] - target):.3f} m from the target")
""",
    [r"""`step` copies the state and advances both parts: the joints by $0.05\,u$, the time by 0.05. In `cost`, the
obstacle's centre for every state is $c_0 + v\,t$ with $t$ = `X[..., 2]`: an array of centres shaped like the
states, `(K, H + 1, 2)`.""",
     r"""`centre = centre0 + velocity * X[..., 2:3]` (the `2:3` keeps a last axis to broadcast against the two
coordinates). With `base, elbow, tip = arm9_points(X[..., :2])`, the clearance is the smaller of
`segment_distance(base, elbow, centre)` and `segment_distance(elbow, tip, centre)`; `hits = clearance < radius +
0.02`, and the collision cost is `100 * hits.sum(axis=-1)`.""",
     r"""Reach: `np.sum((tip - target) ** 2, axis=(-2, -1))`; effort: `0.01 * np.sum(U ** 2, axis=(-2, -1))`. In
`step`: `Xn = np.array(X, dtype=float)`, `Xn[..., :2] += 0.05 * U`, `Xn[..., 2] += 0.05`."""],
    r"""
def moving_obstacle_problem(target, centre0, velocity, radius):
    target, centre0, velocity = (np.asarray(a, dtype=float) for a in (target, centre0, velocity))

    def step(X, U):
        X_next = np.array(X, dtype=float)
        X_next[..., :2] += 0.05 * np.asarray(U)                  # the kinematic arm
        X_next[..., 2] += 0.05                                   # and the clock: time is part of the state
        return X_next

    def cost(X, U):
        base, elbow, tip = arm9_points(X[..., :2])
        centre = centre0 + velocity * X[..., 2:3]                # where the obstacle is at each state's own time
        clearance = np.minimum(segment_distance(base, elbow, centre), segment_distance(elbow, tip, centre))
        hits = (clearance < radius + 0.02).sum(axis=-1)
        reach = np.sum((tip - target) ** 2, axis=(-2, -1))
        return reach + 0.01 * np.sum(np.asarray(U) ** 2, axis=(-2, -1)) + 100.0 * hits

    return step, cost
""", "moving_obstacle_problem")
