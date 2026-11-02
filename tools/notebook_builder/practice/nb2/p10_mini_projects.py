"""Practice · mini-projects: a cart-pole swing-up on a short rail by an iLQR with a general cost, caught by LQR in
MuJoCo; and the Panda's arm reaching round a ball with MPPI, its plan run on the simulated robot."""
from common import md, code, practice_cells

PART = "M"
CELLS = []

CELLS.append(md(r"""
---
# Mini-projects

Two projects that combine Parts 5 to 9 of `02_physics_and_control.ipynb`, three steps each. Each step is a task with
its own tests and hints; a later step calls the functions you wrote in the earlier ones, so do them in order (a later
step's tests first check that the earlier steps pass).

* **M1 · A swing-up on a short rail** (Parts 5, 6, 8): Part 8's swing-up drives the cart 0.8 m from where it starts.
  Give the rail only ±0.3 m, as a smooth barrier in the cost, which the iLQR of `r101.optimal` (quadratic costs
  only) cannot express: derive the cost's derivatives, write an iLQR for any smooth cost (with the cost's gradient,
  to show where it stops), and fly its plan on MuJoCo's cart-pole with a pole 50 % heavier than planned, its gains
  and an LQR catch.
* **M2 · Reaching round a ball** (Parts 6 and 9; Part 3's kinematics): the Panda's hand must move 50 cm sideways
  past a ball that sits in the way. Batched forward kinematics that places the arm's collision spheres, a cost that
  charges every sphere near the ball, an MPPI planner whose settings you choose within a compute budget, and the
  controller (PD with gravity compensation) under which the simulated robot follows the plan.
"""))

CELLS.append(code(r"""
from r101.dynamics import CartPoleParams, cartpole_dynamics, mj_bias
from r101.optimal import discretize, linearize, lqr_infinite, rollout, ilqr, mppi
from r101.control import simulate, pd_torque
from r101.robots import load_cartpole, load_panda, panda_spec, panda_chain, PANDA_HOME
from r101.kinematics import fk, numeric_jacobian
from r101.geometry import wrap_angle

# M1: the cart-pole of Part 8 and the rail
M1_DT, M1_STEPS, M1_RAIL = 0.02, 125, 0.3              # step (s), plan length (2.5 s), half-length of the rail (m)
M1_Q, M1_R = np.diag([0.1, 0.1, 0.01, 0.01]), np.array([[0.01]])
M1_QF = np.diag([100.0, 500.0, 10.0, 10.0])            # Part 8's swing-up weights
M1_W, M1_STEEP = 50.0, 30.0                            # the barrier's weight and steepness (1/m)
_m1_F = discretize(cartpole_dynamics, M1_DT)
m1_step = lambda x, u: _m1_F(x, u[..., 0])             # one RK4 step of 20 ms; u has shape (1,)
M1_DOWN = np.array([0.0, np.pi, 0.0, 0.0])             # hanging at rest, the cart at the middle of the rail

# M2: the Panda, its kinematic chain, the ball in the way, and the spheres that stand for the arm
m2_chain = panda_chain(load_panda()[0])
M2_DT, M2_MARGIN = 0.05, 0.01                          # planning step (s); the clearance a plan keeps (m)
M2_TCP_HOME = fk(m2_chain, PANDA_HOME)[1][:3, 3]
M2_TARGET = M2_TCP_HOME + np.array([0.0, 0.50, -0.05])  # 50 cm to the left, 5 cm lower
M2_BALL, M2_BALL_RADIUS = M2_TCP_HOME + np.array([0.0, 0.22, -0.02]), 0.09   # squarely in the way
# The arm as 25 spheres fixed in its frames, fitted offline round its collision meshes (which they contain). One row
# per sphere: [frame, x, y, z, radius], with frame 0-6 the joint frames as fk returns them and 7 the tool frame, and
# the centre (m) in that frame's axes. The tool frame's five are the hand, 20 cm wide along its y axis, and fingers.
M2_SPHERES = np.array([
    [0, 0.000, -0.049, -0.014, 0.093], [0, 0.000, -0.021, -0.121, 0.106],
    [1, 0.000, -0.134, 0.019, 0.098], [1, 0.000, -0.030, 0.047, 0.100],
    [2, 0.086, 0.045, 0.004, 0.081], [2, -0.011, 0.007, -0.093, 0.082], [2, 0.039, 0.026, -0.044, 0.083],
    [3, -0.068, -0.006, 0.028, 0.082], [3, 0.003, 0.014, 0.041, 0.083], [3, -0.064, 0.075, 0.016, 0.096],
    [4, 0.000, 0.075, -0.107, 0.065], [4, 0.000, 0.045, -0.003, 0.064], [4, 0.001, 0.056, -0.205, 0.080],
    [4, -0.001, -0.014, -0.209, 0.082], [4, -0.001, 0.097, -0.006, 0.065],
    [5, -0.001, 0.006, 0.012, 0.072], [5, 0.078, -0.017, 0.006, 0.072], [5, 0.075, 0.048, 0.005, 0.067],
    [6, 0.037, 0.037, 0.079, 0.062], [6, -0.013, -0.013, 0.079, 0.063],
    [7, 0.000, 0.065, -0.077, 0.057], [7, 0.000, 0.000, -0.082, 0.060], [7, 0.000, -0.069, -0.083, 0.061],
    [7, 0.000, 0.000, -0.031, 0.034], [7, 0.000, 0.000, -0.005, 0.030]])
"""))

# ------------------------------------------------------------------------------------------------------ M1
CELLS.append(md(r"""
## M1 · A swing-up on a short rail

The running cost of the swing-up is Part 8's, plus two soft walls at the ends of the rail:

$$\ell(x, u) = \tfrac12 e^\top Q e + \tfrac12 u^\top R u + w\,\big[\operatorname{sp}(\kappa(p - p_\text{rail})) +
\operatorname{sp}(-\kappa(p + p_\text{rail}))\big], \qquad \operatorname{sp}(z) = \log(1 + e^z),$$

with $e = x$ and its angle wrapped into $[-\pi, \pi)$ (the goal is upright at rest at $p = 0$), $Q$ = `M1_Q`,
$R$ = `M1_R`, $w$ = `M1_W`, $\kappa$ = `M1_STEEP`, $p_\text{rail}$ = `M1_RAIL`. The softplus is almost 0 inside the
rail and grows like $w\kappa$ times the distance past a wall. The final cost is $\tfrac12 e_N^\top Q_f e_N$ with
$Q_f$ = `M1_QF`. The model is `m1_step` (one RK4 step of 20 ms of the true cart-pole, `CartPoleParams()`).
"""))

CELLS += practice_cells("M1.1", "The cost and its derivatives", 4, "derive and verify",
    r"""
iLQR needs, at every step of the plan, the cost's gradient and Hessian in $x$ and $u$. For a quadratic cost they are
$Qe$, $Q$, $Ru$, $R$; the barrier adds terms. Derive them on paper and write `rail_cost(x, u)`.

* **Receives** one state `x` (4) and one control `u` (1).
* **Returns** `(l, l_x, l_u, l_xx, l_uu, l_ux)`: the cost (a number), its gradients (4,) and (1,), and its Hessians
  (4, 4), (1, 1) and (1, 4), exactly, from formulas.

The derivative of $\operatorname{sp}(z)$ is the logistic function $\sigma(z) = 1/(1 + e^{-z})$, and
$\sigma'(z) = \sigma(z)(1 - \sigma(z))$. Write $\operatorname{sp}$ as `np.logaddexp(0, z)`, which does not overflow.
The tests compare with finite differences of your own `l`, at states inside the rail, at its walls and beyond them,
and time 300 calls (a formula is fast; finite differences inside the function are not).
""",
    r"""
def rail_cost(x, u):
    x, u = np.asarray(x, dtype=float), np.asarray(u, dtype=float)
    # YOUR CODE HERE: return (l, l_x, l_u, l_xx, l_uu, l_ux)
    raise NotImplementedError
""",
    r"""
def _tests(fn):
    import time
    def parts(x, u):
        out = fn(np.array(x, dtype=float), np.array(u, dtype=float))
        assert out is not None and len(out) == 6, "return (l, l_x, l_u, l_xx, l_uu, l_ux)"
        l, lx, lu, lxx, luu, lux = (np.asarray(a, dtype=float) for a in out)
        assert np.ndim(l) == 0 and lx.shape == (4,) and lu.shape == (1,), (
            f"l is a number, l_x (4,) and l_u (1,); got shapes {np.shape(l)}, {lx.shape}, {lu.shape}")
        assert lxx.shape == (4, 4) and luu.shape == (1, 1) and lux.shape == (1, 4), (
            f"l_xx is (4, 4), l_uu (1, 1) and l_ux (1, 4); got {lxx.shape}, {luu.shape}, {lux.shape}")
        return float(l), lx, lu, lxx, luu, lux

    l = parts([0.0, 0.0, 0.0, 0.0], [0.0])[0]
    assert abs(l - 2 * 50.0 * np.log1p(np.exp(-9.0))) < 1e-12, (
        f"at the goal, with u = 0, only the walls' tails are left: 2 w sp(-9) = {2 * 50 * np.log1p(np.exp(-9)):.6f}; "
        f"got {l}")
    l = parts([0.1, 3.0, 0.0, 0.0], [2.0])[0]
    assert abs(l - 0.594591) < 1e-5, (
        f"at x = (0.1, 3.0, 0, 0), u = 2: expected l = 0.594591 (the angle error is wrap(3.0) = 3.0); got {l:.6f}")
    l = parts([0.0, 3.3, 0.0, 0.0], [0.0])[0]
    if abs(l - 0.5 * 0.1 * 3.3**2 - 2 * 50 * np.log1p(np.exp(-9.0))) < 1e-9:
        raise AssertionError("theta = 3.3 is 2 pi - 3.3 = 2.98 rad from upright the other way: wrap the angle error")
    rng = np.random.default_rng(0)
    states = [[0.0, 2.9, 0.0, 0.0], [0.29, 0.4, -1.0, 2.0], [-0.31, -2.5, 0.7, -3.0], [0.36, 1.0, 0.2, 0.1],
              [-0.45, 0.2, 0.0, 0.0]] + [list(rng.uniform([-0.4, -3, -2, -6], [0.4, 3, 2, 6])) for _ in range(5)]
    for x in states:
        u = rng.uniform(-10, 10, 1)
        l, lx, lu, lxx, luu, lux = parts(x, u)
        z = np.concatenate([x, u])
        f = lambda z: parts(z[:4], z[4:])[0]
        grad = numeric_jacobian(f, z, eps=1e-6).ravel()
        hess = numeric_jacobian(lambda z: np.concatenate(parts(z[:4], z[4:])[1:3]), z, eps=1e-6)
        quadratic_only = M1_Q[0, 0] * x[0]
        if abs(x[0]) > 0.25 and np.isclose(lx[0], quadratic_only, atol=1e-9):
            raise AssertionError(f"x = {np.round(x, 2)}: near a wall l_x[0] has no barrier term")
        assert np.allclose(np.concatenate([lx, lu]), grad, rtol=1e-5, atol=1e-5), (
            f"x = {np.round(x, 3)}, u = {u.round(3)}: (l_x, l_u) = {np.concatenate([lx, lu]).round(4)}, finite "
            f"differences of your l give {grad.round(4)}")
        H = np.block([[lxx, lux.T], [lux, luu]])
        assert np.allclose(H, H.T), "the Hessian must be symmetric"
        assert np.allclose(H, hess, rtol=1e-4, atol=1e-3), (
            f"x = {np.round(x, 3)}: your Hessian's barrier entry l_xx[0, 0] = {lxx[0, 0]:.4f}, finite differences "
            f"{hess[0, 0]:.4f} (the whole Hessian is compared)")
    import sys
    def switched_off(call, names, why):                # call() with these functions refused, here and in r101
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

    def timed():
        start = time.perf_counter()
        for x in states * 30:
            fn(np.array(x), np.array([1.0]))
        return time.perf_counter() - start

    spent = switched_off(timed, ["numeric_jacobian", "linearize"],
                         "numeric_jacobian and linearize are switched off here: derive the derivatives")
    assert spent < 0.15, f"300 calls took {1000 * spent:.0f} ms: derive the derivatives, do not take differences"
""",
    [r"""Split $\ell$ into the quadratic part, which you know from Part 8 (with the wrapped error; the wrap does not
change the derivatives), and the barrier $b(p)$, which depends on $p$ alone. So the barrier touches only
$\ell_x[0]$ and $\ell_{xx}[0, 0]$, and $u$ and $x$ never mix: $\ell_{ux} = 0$.""",
     r"""With $z_+ = \kappa(p - p_\text{rail})$ and $z_- = -\kappa(p + p_\text{rail})$: $b = w(\operatorname{sp}(z_+) +
\operatorname{sp}(z_-))$, $b' = w\kappa(\sigma(z_+) - \sigma(z_-))$, $b'' = w\kappa^2(\sigma(z_+)(1 - \sigma(z_+)) +
\sigma(z_-)(1 - \sigma(z_-)))$ (the chain rule brings out $\kappa$, and $-\kappa$ for $z_-$).""",
     r"""`e = x.copy(); e[1] = wrap_angle(e[1])`; `l = 0.5 * e @ M1_Q @ e + 0.5 * u @ M1_R @ u + b`;
`l_x = M1_Q @ e` with `b'` added to `l_x[0]`; `l_xx = M1_Q.copy()` with `b''` added to `[0, 0]`;
`l_u = M1_R @ u`, `l_uu = M1_R.copy()`, `l_ux = np.zeros((1, 4))`."""],
    r"""
def rail_cost(x, u):
    x, u = np.asarray(x, dtype=float), np.asarray(u, dtype=float)
    e = x.copy()
    e[1] = wrap_angle(e[1])                                # the goal is upright: theta and theta + 2 pi are one pose
    z_hi, z_lo = M1_STEEP * (x[0] - M1_RAIL), -M1_STEEP * (x[0] + M1_RAIL)
    s_hi, s_lo = 1 / (1 + np.exp(-z_hi)), 1 / (1 + np.exp(-z_lo))
    barrier = M1_W * (np.logaddexp(0, z_hi) + np.logaddexp(0, z_lo))
    l = 0.5 * e @ M1_Q @ e + 0.5 * u @ M1_R @ u + barrier
    l_x = M1_Q @ e
    l_x[0] += M1_W * M1_STEEP * (s_hi - s_lo)                     # d sp(z) / dz = sigma(z), and dz/dp = +-kappa
    l_xx = M1_Q.copy()
    l_xx[0, 0] += M1_W * M1_STEEP**2 * (s_hi * (1 - s_hi) + s_lo * (1 - s_lo))
    return l, l_x, M1_R @ u, l_xx, M1_R.copy(), np.zeros((1, 4))
""", "rail_cost")

CELLS += practice_cells("M1.2", "An iLQR for any smooth cost, and where it stops", 4, "implement",
    r"""
Generalise 8.6's iLQR from the quadratic cost to `rail_cost`, and check where it stops. 8.6's backward pass
(`ilqr_backward`) and its gradient (`cost_gradient`) are written for $\tfrac12 e^\top Q e + \tfrac12 u^\top R u$:
derive their general form, for a cost that gives you $\ell_x, \ell_u, \ell_{xx}, \ell_{uu}$ and an $\ell_{ux}$, from
the second-order expansion of the cost-to-go.

Write two functions.

`rail_gradient(x0, U)`, the gradient of the true total cost
$J(U) = \sum_t \ell(x_t, u_t) + \tfrac12 e_N^\top Q_f e_N$ (with $x_{t+1}$ = `m1_step(x_t, u_t)`) with respect to the
controls:

* **Receives** the initial state and a plan `U` (N, 1); **returns** $\partial J/\partial U$, shape (N, 1).
* By the **adjoint** method: one backward sweep of the chain rule along the trajectory (backpropagation through
  time), with `linearize` for $A_t, B_t$ and `rail_cost` for the cost's derivatives. The tests compare it with
  finite differences of $J$ and time it: a sweep takes a few hundredths of a second, finite differences of the
  whole plan a few seconds.

`ilqr_rail(x0, U0, iters)`, the planner:

* **Receives** the initial state, a first plan `U0` (N, 1) and the largest number of iterations.
* Each iteration: linearise `m1_step` along the current trajectory (`linearize`); run your backward pass with `reg`
  added to $Q_{uu}$ (start at `reg = 1e-3`; if $Q_{uu}$ + reg is not positive definite, multiply reg by 10 and
  retry); then the forward pass $u_t = \bar u_t + \alpha k_t + K_t (x_t - \bar x_t)$ on `m1_step`, clipped to
  ±20 N, halving $\alpha$ from 1 up to ten times until the **true** total cost goes down. Accept the first such step
  and divide reg by 10 (not below `1e-6`); if none works, multiply reg by 10. Stop when an accepted step lowers the
  cost by less than `1e-6` of it, or reg exceeds `1e8`.
* **Returns** `(X, U, K)`: the final trajectory (N + 1, 4), its controls (N, 1) and the gains (N, 1, 4) of the last
  backward pass, for $u_t = U_t + K_t(x_t - X_t)$.

The tests swing the pole up from hanging in 2.5 s from a slightly random first plan (`ilqr` and its helpers in
`r101.optimal` are switched off, here and inside `r101`: they know only quadratic costs). The plan must end near
upright with the cart on the rail, at a cost below 6 % of the first plan's, and it must be a **stationary point**:
your `rail_gradient` at the returned plan close to zero, and no small random change of the plan cheaper. They also
check the gradient at a plan whose pole ends past $\pi$, and run three iterations from a pole falling so fast that
the steps ask for more than 20 N. This takes a few seconds.
""",
    r"""
def rail_gradient(x0, U):
    # YOUR CODE HERE: dJ/dU, shape (N, 1), by one backward sweep
    raise NotImplementedError


def ilqr_rail(x0, U0, iters):
    # YOUR CODE HERE: return (X, U, K)
    raise NotImplementedError
""",
    r"""
def _tests(fn):
    import sys, time
    def unwritten(f):                                  # does f, or a function inside it, still raise it?
        codes = [f.__code__]
        while codes:
            c = codes.pop()
            if "NotImplementedError" in c.co_names:
                return True
            codes += [k for k in c.co_consts if hasattr(k, "co_names")]
        return False

    def switched_off(call, names, why):                # call() with these functions refused, here and in r101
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

    def total(U):                                      # the true total cost of a plan, from hanging
        X = rollout(m1_step, M1_DOWN, U)
        e = X[-1].copy()
        e[1] = wrap_angle(e[1])
        return sum(float(rail_cost(x, u)[0]) for x, u in zip(X[:-1], U)) + 0.5 * e @ M1_QF @ e

    builds_on("M1.1", globals().get("rail_cost"), fn)               # your rail_cost first: everything here uses it
    gradient = globals().get("rail_gradient")
    if gradient is None or unwritten(gradient):
        if unwritten(fn):
            raise NotImplementedError
        raise AssertionError("rail_gradient still raises NotImplementedError: write it too, the tests start with it")
    blocked = ["ilqr", "ilqr_backward", "ilqr_forward", "cost_gradient", "ilqr_gain_bound"]
    why = "r101's iLQR and its helpers are switched off here (they know only quadratic costs): write your own"

    U0 = 0.1 * np.random.default_rng(0).normal(size=(M1_STEPS, 1))  # 1. the gradient, at the first plan
    start = time.perf_counter()
    grad = switched_off(lambda: gradient(M1_DOWN.copy(), U0.copy()), blocked, why)
    spent = time.perf_counter() - start
    assert grad is not None, "rail_gradient must return dJ/dU, shape (N, 1)"
    grad = np.asarray(grad, dtype=float)
    assert grad.shape == (M1_STEPS, 1), f"dJ/dU has the shape of U, ({M1_STEPS}, 1); got {grad.shape}"
    rng = np.random.default_rng(1)
    for i in (0, 62, M1_STEPS - 1):                                  # single controls: first, middle and last
        h = np.zeros_like(U0)
        h[i] = 1e-5
        fd = (total(U0 + h) - total(U0 - h)) / 2e-5
        assert np.isclose(grad[i, 0], fd, rtol=1e-4, atol=1e-6), (
            f"dJ/du_{i} at the first plan: finite differences give {fd:.6f}, yours {grad[i, 0]:.6f}"
            + (". The last control moves only x_N: Q_f e_N enters through B" if i == M1_STEPS - 1 else
               ". The sweep carries dJ/dx_{t+1} back through A_t, adding l_x at every step"))
    for _ in range(3):                                               # and random directions through all of them
        v = rng.normal(size=U0.shape)
        fd = (total(U0 + 1e-5 * v) - total(U0 - 1e-5 * v)) / 2e-5
        assert np.isclose(np.sum(grad * v), fd, rtol=1e-4), (
            f"along a random direction v the cost changes at {fd:.5f} per unit; your gradient says "
            f"{np.sum(grad * v):.5f}")
    assert spent < 0.5, (
        f"rail_gradient took {spent:.2f} s: one backward sweep takes hundredths of a second; finite differences of the "
        "whole plan are how the tests check it, not the task")
    U_past = U0 - 1.5                                                # a plan whose pole ends at 3.19 rad, past pi
    g_past = np.asarray(gradient(M1_DOWN.copy(), U_past.copy()), dtype=float)
    h = np.zeros_like(U0)
    h[-1] = 1e-5
    fd = (total(U_past + h) - total(U_past - h)) / 2e-5
    assert np.isclose(g_past[-1, 0], fd, rtol=1e-4, atol=1e-6), (
        f"at a plan whose pole ends at theta = 3.19 rad, past pi, dJ/du_N-1 is {fd:.4f} by finite differences, yours "
        f"{g_past[-1, 0]:.4f}: the final cost wraps the angle error, so the sweep must start from the wrapped e_N")

    try:                                                             # 2. the planner
        out = switched_off(lambda: fn(M1_DOWN.copy(), U0.copy(), 150), blocked, why)
    except NotImplementedError:
        raise AssertionError("rail_gradient passes its tests; ilqr_rail still raises NotImplementedError") from None
    assert out is not None and len(out) == 3, "return (X, U, K)"
    X, U, K = (np.asarray(a, dtype=float) for a in out)
    assert X.shape == (M1_STEPS + 1, 4) and U.shape == (M1_STEPS, 1) and K.shape == (M1_STEPS, 1, 4), (
        f"X is ({M1_STEPS + 1}, 4), U ({M1_STEPS}, 1), K ({M1_STEPS}, 1, 4); got {X.shape}, {U.shape}, {K.shape}")
    assert np.allclose(X, rollout(m1_step, M1_DOWN, U), atol=1e-8), "X must be the trajectory that U produces from x0"
    assert np.all(np.abs(U) <= 20 + 1e-9), "the forces must stay within +-20 N (clip them in the forward pass)"
    start, end = total(U0), total(U)
    assert end <= start, (f"the true cost went up, from {start:.0f} to {end:.0f}: accept a step only when it lowers "
                          "the true total cost (the line search), and otherwise raise reg")
    worst = np.abs(X[:, 0]).max()
    assert worst < M1_RAIL + 0.03, f"the cart reaches {worst:.2f} m: it must stay on the rail (+-{M1_RAIL} m)"
    theta, rate = wrap_angle(X[-1, 1]), X[-1, 3]
    assert abs(theta) < 0.2 and abs(rate) < 1.5, (
        f"the plan ends at theta = {theta:.2f} rad (wrapped), theta_dot = {rate:.2f} rad/s: not near upright. Check "
        "the backward pass: l_x, l_u, l_xx, l_uu and l_ux of the cost at every step, and the feedback in the forward "
        "pass")
    assert np.abs(K[-1]).max() > 0, "K is all zeros: return the gains of the last backward pass"
    x_fall = np.array([0.0, 0.8, 0.5, 2.0])                         # a pole falling fast: the steps want > 20 N
    with np.errstate(all="ignore"):
        fall = switched_off(lambda: fn(x_fall, np.zeros((M1_STEPS, 1)), 3), blocked, why)
    X_fall, U_fall = np.asarray(fall[0], dtype=float), np.asarray(fall[1], dtype=float)
    assert np.all(np.abs(U_fall) <= 20 + 1e-9), (
        f"three iterations from a pole falling fast, x0 = {x_fall}, asked for {np.abs(U_fall).max():.0f} N: clip the "
        "forward pass's forces to +-20 N")
    with np.errstate(all="ignore"):
        assert np.allclose(X_fall, rollout(m1_step, x_fall, U_fall), atol=1e-8), (
            f"three iterations from a pole falling fast, x0 = {x_fall}: the returned X is not the trajectory of the "
            "returned U. Clip the forces inside the forward pass, where the trajectory is made, not afterwards")
    g_end = np.asarray(gradient(M1_DOWN.copy(), U.copy()), dtype=float).ravel()   # 3. a stationary point
    free = np.abs(U.ravel()) < 20 - 1e-6                             # a control at the clip may keep a gradient
    pushing = np.where(U.ravel() >= 20 - 1e-6, np.maximum(g_end, 0), np.minimum(g_end, 0))   # outwards: fine there
    stuck = np.abs(np.where(free, g_end, pushing)).max()
    assert end < 0.06 * start, (
        f"the cost fell only from {start:.0f} to {end:.1f}; a correct iLQR from this plan stops at about 110. The "
        "usual cause is the update of V_x and V_xx: it must put the policy du = k + K dx back into the model (8.6's "
        "step), not keep Q_x and Q_xx alone")
    assert stuck < 0.5, (
        f"the plan stopped where your dJ/du is still up to {stuck:.2f} (at the first plan it was "
        f"{np.abs(grad).max():.0f}): not a stationary point. The backward pass's model of the cost-to-go must be the "
        "true second-order one, or iLQR stops before the minimum")
    for _ in range(10):                                              # no nearby plan is cheaper
        V = np.clip(U + 0.01 * rng.normal(size=U.shape), -20, 20)
        assert total(V) > end - 0.01, (
            f"a random change of 0.01 N in the forces lowers the cost from {end:.3f} to {total(V):.3f}: the plan is "
            "not a minimum")
""",
    [r"""Write the cost-to-go one step back as a function of $(\delta x, \delta u)$, to second order: the cost's own
expansion plus $V$ at the next state, with $\delta x_{t+1} = A\delta x + B\delta u$. Minimise over $\delta u$, then
put the minimiser back in to get the new $V_x$, $V_{xx}$. The gradient is the same sweep at first order, with
nothing minimised.""",
     r"""$Q_x = \ell_x + A^\top V_x$, $Q_u = \ell_u + B^\top V_x$, $Q_{xx} = \ell_{xx} + A^\top V_{xx} A$,
$Q_{uu} = \ell_{uu} + B^\top V_{xx} B$, $Q_{ux} = \ell_{ux} + B^\top V_{xx} A$; $k = -Q_{uu}^{-1} Q_u$,
$K = -Q_{uu}^{-1} Q_{ux}$ (with reg added to $Q_{uu}$). Putting $\delta u = k + K\delta x$ back in gives
$V_x = Q_x + K^\top Q_{uu} k + K^\top Q_u + Q_{ux}^\top k$ and $V_{xx} = Q_{xx} + K^\top Q_{uu} K + K^\top Q_{ux} +
Q_{ux}^\top K$ (symmetrise it). Start from $V_x = Q_f e_N$, $V_{xx} = Q_f$. The adjoint: $\lambda_N = Q_f e_N$, then
backwards $\partial J/\partial u_t = \ell_u + B_t^\top \lambda_{t+1}$ and
$\lambda_t = \ell_x + A_t^\top \lambda_{t+1}$.""",
     r"""Keep the true total cost in a helper (`sum(rail_cost(x, u)[0])` plus `0.5 * e_N @ M1_QF @ e_N`, the final
angle wrapped). Forward pass: `Xn, Un = X.copy(), U.copy()`; for `t`: `Un[t] = np.clip(U[t] + alpha * k[t] + K[t] @
(Xn[t] - X[t]), -20, 20)`, `Xn[t + 1] = m1_step(Xn[t], Un[t])`. In `rail_gradient`: `X = rollout(m1_step, x0, U)`,
`lam = M1_QF @ e_N`, and for `t` from `N - 1` down to 0: `A, B = linearize(m1_step, X[t], U[t])`,
`_, l_x, l_u, *_ = rail_cost(X[t], U[t])`, `grad[t] = l_u + B.T @ lam`, `lam = l_x + A.T @ lam`."""],
    r"""
def rail_gradient(x0, U):
    U = np.asarray(U, dtype=float)
    X = rollout(m1_step, x0, U)
    e = X[-1].copy()
    e[1] = wrap_angle(e[1])
    lam, grad = M1_QF @ e, np.zeros_like(U)            # lam = dJ/dx_N, the final cost's gradient
    for t in range(len(U) - 1, -1, -1):
        A, B = linearize(m1_step, X[t], U[t])
        _, l_x, l_u, _, _, _ = rail_cost(X[t], U[t])
        grad[t] = l_u + B.T @ lam                      # u_t acts now (l_u) and through x_{t+1} (B^T dJ/dx_{t+1})
        lam = l_x + A.T @ lam                          # the chain rule, one step back: dJ/dx_t
    return grad


def ilqr_rail(x0, U0, iters):
    def total(X, U):
        e = X[-1].copy()
        e[1] = wrap_angle(e[1])
        return sum(rail_cost(x, u)[0] for x, u in zip(X[:-1], U)) + 0.5 * e @ M1_QF @ e

    U = np.clip(np.array(U0, dtype=float), -20, 20)
    X = rollout(m1_step, x0, U)
    J, reg = total(X, U), 1e-3
    N, n = len(U), len(x0)
    k, K = np.zeros((N, 1)), np.zeros((N, 1, n))
    for _ in range(iters):
        AB = [linearize(m1_step, x, u) for x, u in zip(X[:-1], U)]
        e = X[-1].copy()
        e[1] = wrap_angle(e[1])
        V_x, V_xx, ok = M1_QF @ e, M1_QF.copy(), True
        k_new, K_new = np.zeros((N, 1)), np.zeros((N, 1, n))
        for t in range(N - 1, -1, -1):
            A, B = AB[t]
            _, l_x, l_u, l_xx, l_uu, l_ux = rail_cost(X[t], U[t])
            # the quadratic model of 8.6, with the cost's own derivatives in place of Q e, R u, Q and R
            Q_x, Q_u = l_x + A.T @ V_x, l_u + B.T @ V_x
            Q_xx, Q_uu, Q_ux = l_xx + A.T @ V_xx @ A, l_uu + B.T @ V_xx @ B, l_ux + B.T @ V_xx @ A
            Q_uu_reg = Q_uu + reg * np.eye(1)
            if np.any(np.linalg.eigvalsh(Q_uu_reg) <= 0):
                ok = False
                break
            k_new[t], K_new[t] = -np.linalg.solve(Q_uu_reg, Q_u), -np.linalg.solve(Q_uu_reg, Q_ux)
            # the minimiser du = k + K dx put back into the model: the cost-to-go one step earlier
            V_x = Q_x + K_new[t].T @ Q_uu @ k_new[t] + K_new[t].T @ Q_u + Q_ux.T @ k_new[t]
            V_xx = Q_xx + K_new[t].T @ Q_uu @ K_new[t] + K_new[t].T @ Q_ux + Q_ux.T @ K_new[t]
            V_xx = (V_xx + V_xx.T) / 2
        if not ok:
            reg *= 10
            if reg > 1e8:
                break
            continue
        k, K = k_new, K_new
        for alpha in 0.5 ** np.arange(10):                  # line search on the true cost
            Xn, Un = X.copy(), U.copy()
            for t in range(N):
                Un[t] = np.clip(U[t] + alpha * k[t] + K[t] @ (Xn[t] - X[t]), -20, 20)
                Xn[t + 1] = m1_step(Xn[t], Un[t])
            Jn = total(Xn, Un)
            if Jn < J:
                break
        if Jn < J:
            done = J - Jn < 1e-6 * J
            X, U, J, reg = Xn, Un, Jn, max(reg / 10, 1e-6)
            if done:
                break
        else:
            reg *= 10
            if reg > 1e8:
                break
    return X, U, K
""", "ilqr_rail")

CELLS += practice_cells("M1.3", "Fly the plan on MuJoCo, and catch it", 4, "implement",
    r"""
The plan was made with the model; the robot is MuJoCo's cart-pole (`load_cartpole`), whose pole is **50 % heavier**
(`CartPoleParams(mp=0.15)`). Play the plan with its gains (8.7), then hand over to LQR, as a digital controller
running every 20 ms on top of MuJoCo's 1 ms physics.

Write `fly_on_mujoco(X, U, K, K_lqr, seconds)`.

* **Receives** the plan of M1.2 (`X`, `U`, `K`), an LQR gain `K_lqr` (1, 4) for $u = -K x$ about upright, and the
  duration `seconds`.
* Build the world with `load_cartpole(CartPoleParams(mp=0.15))` (`data.qpos` is $[p, \theta]$, `data.qvel` the
  rates, `data.ctrl[0]` the force) and start it hanging at rest at the middle of the rail with
  `data.qpos[:] = [0, -np.pi]`: the same pose as the plan's $\theta = +\pi$, a full turn away from it, so every
  angle difference must be wrapped. Every 20 ms (20 physics steps of 1 ms), read the state
  $x = [p, \theta, \dot p, \dot\theta]$ and choose the force: for the first `len(U)` control periods,
  $u_t = U_t + K_t (x - X_t)$, with the angle of $x - X_t$ wrapped into $[-\pi, \pi)$; after that,
  $u = -K_\text{lqr}\,\tilde x$ with $\theta$ wrapped. Clip it to ±20 N and hold it for the 20 physics steps.
* **Returns** the states read at each control period and after the last one, shape
  `(round(seconds / 0.02) + 1, 4)`.

The tests make the plan with your `ilqr_rail` and check that the heavier pole ends upright and still, the cart back
at the middle of the rail, and that it never left the rail.
""",
    r"""
def fly_on_mujoco(X, U, K, K_lqr, seconds):
    # YOUR CODE HERE: return the states, one per control period (and one after the last)
    raise NotImplementedError
""",
    r"""
def _tests(fn):
    def unwritten(f):                                  # does f still raise NotImplementedError itself?
        codes = [f.__code__]
        while codes:
            c = codes.pop()
            if "NotImplementedError" in c.co_names:
                return True
            codes += [k for k in c.co_consts if hasattr(k, "co_names")]
        return False

    if unwritten(fn):
        raise NotImplementedError
    try:
        U0 = 0.1 * np.random.default_rng(0).normal(size=(M1_STEPS, 1))
        X, U, K = (np.asarray(a, dtype=float) for a in ilqr_rail(M1_DOWN.copy(), U0, 150))
        assert abs(wrap_angle(X[-1, 1])) < 0.2 and np.abs(X[:, 0]).max() < M1_RAIL + 0.03
    except NotImplementedError:
        raise AssertionError("M1.2 (or M1.1) is not implemented yet: solve them first") from None
    except Exception as error:
        raise AssertionError(f"M1.2 does not pass yet ({type(error).__name__}): solve it first") from None
    A, B = linearize(m1_step, np.zeros(4), np.zeros(1))
    K_lqr = lqr_infinite(A, B, np.diag([1.0, 10.0, 0.1, 0.1]), np.array([[0.1]]))[0]
    states = fn(X, U, K, K_lqr, 5.0)
    assert states is not None, "return the states, one per control period"
    states = np.asarray(states, dtype=float)
    assert states.shape == (251, 4), f"5 s at 20 ms: return 251 states, got shape {states.shape}"
    assert np.allclose(states[0], [0.0, -np.pi, 0.0, 0.0]), (
        "the first state is the world at rest, hanging at the middle of the rail: qpos = [0, -pi], qvel = 0")
    if np.abs(states[:10, 0]).max() > np.abs(X[:10, 0]).max() + 0.1:
        raise AssertionError("the cart races away from the plan within 0.2 s: the plan starts at theta = +pi and the "
                             "world starts at -pi; the angle of x - X[t] must be wrapped, or the gains see a 2 pi "
                             "error")
    assert np.abs(states[:, 0]).max() < M1_RAIL + 0.05, (
        f"the cart left the rail: it reached {np.abs(states[:, 0]).max():.2f} m")
    final = states[-1].copy()
    final[1] = wrap_angle(final[1])
    assert np.abs(final).max() < 0.05, (
        f"after 5 s the state is {final.round(3)} (angle wrapped): the pole must be caught, upright and still, the "
        "cart back near 0. Are the plan's gains used with the wrapped angle difference, and is LQR given the wrapped "
        "angle?")
    blind = np.asarray(fn(X, U, np.zeros_like(K), K_lqr, 5.0), dtype=float)
    lost = abs(wrap_angle(blind[-1, 1])) > 0.5 or np.abs(blind[:, 0]).max() > M1_RAIL + 0.05
    assert lost, ("called with K = 0 your function still keeps the cart on the rail and catches the pole: during the "
                  "plan the only feedback must be the plan's own gains K (the plan alone does not fit a heavier pole)")
""",
    [r"""One loop over control periods; inside it, a loop of 20 `mujoco.mj_step` calls with `data.ctrl[0]` held. The
state is `np.concatenate([data.qpos, data.qvel])`. The only care needed is the angle: the plan's $\theta$ runs
from $\pi$ to about $0$ or $2\pi$, and MuJoCo's hinge angle can differ from it by full turns.""",
     r"""For period `t < len(U)`: `dx = x - X[t]`, `dx[1] = wrap_angle(dx[1])`, `u = U[t, 0] + K[t, 0] @ dx`; after
the plan: `xw = x.copy()`, `xw[1] = wrap_angle(xw[1])`, `u = -(K_lqr @ xw)[0]`. Then `np.clip(u, -20, 20)`."""],
    r"""
def fly_on_mujoco(X, U, K, K_lqr, seconds):
    model, data = load_cartpole(CartPoleParams(mp=0.15))       # the world: a heavier pole than the plan assumed
    data.qpos[:], data.qvel[:] = [0.0, -np.pi], 0.0                 # hanging, named a full turn from the plan's pi
    states = []
    for t in range(round(seconds / M1_DT)):
        x = np.concatenate([data.qpos, data.qvel])
        states.append(x)
        if t < len(U):
            dx = x - X[t]
            dx[1] = wrap_angle(dx[1])                           # theta and theta + 2 pi are the same pose
            u = U[t, 0] + K[t, 0] @ dx                          # the plan, corrected by its own gains
        else:
            xw = x.copy()
            xw[1] = wrap_angle(xw[1])
            u = -(K_lqr @ xw)[0]                                # the catch: LQR about upright
        data.ctrl[0] = np.clip(u, -20.0, 20.0)
        for _ in range(round(M1_DT / model.opt.timestep)):      # held for 20 physics steps of 1 ms
            mujoco.mj_step(model, data)
    states.append(np.concatenate([data.qpos, data.qvel]))
    return np.array(states)
""", "fly_on_mujoco")

# ------------------------------------------------------------------------------------------------------ M2
CELLS.append(md(r"""
## M2 · Reaching round a ball

The Panda's tool point starts at home and must reach `M2_TARGET`, 50 cm to the left and 5 cm lower. A ball of
radius `M2_BALL_RADIUS` (9 cm) sits at `M2_BALL`, squarely on the straight line between the two. The plan is made
as in 9.6, on a **kinematic** model: the state is the seven joint angles, the control their velocities, one step is
$q \leftarrow q + 0.05\,\dot q$. For collisions the arm is a set of spheres, as GPU planners such as cuRobo model
it: `M2_SPHERES`, 25 spheres fixed in the arm's frames and fitted offline round its collision meshes, the hand's
width included. The meshes lie inside the spheres, so a plan that keeps every sphere off the ball keeps the robot
off it; `M2_MARGIN` (1 cm) more is kept for the controller, which never follows a plan exactly. The real
(simulated) Panda then follows the plan under your controller, and the tests measure its own collision meshes
against the ball.
"""))

CELLS += practice_cells("M2.1", "Forward kinematics for a thousand arms at once", 4, "implement",
    r"""
MPPI simulates every sample over the horizon, and the cost needs the arm's geometry at every state: thousands of
forward kinematics per update. A Python loop over configurations calling `fk` is far too slow. Write the batched
version, and let it place the arm's spheres.

Write `panda_points(chain, Q)`.

* **Receives** the Panda's `chain` and joint angles `Q` of shape `(..., 7)` (any batch shape).
* **Returns** shape `(..., 26, 3)`: the centres of the 25 spheres of `M2_SPHERES` in world coordinates, in the
  table's order, then the tool point.

Follow `fk` (Part 3): $T \leftarrow T\,T_{\text{fixed},i}\,\text{Rot}(\text{axis}_i, q_i)$ is joint frame $i$, and
$T\,T_\text{tip}$ after the last joint is the tool frame; but keep an array of transforms, one per configuration,
and build the rotation for all of them at once (Rodrigues' formula, $R = I + \sin q\,[k]_\times + (1 - \cos q)\,
[k]_\times^2$ for a unit axis $k$). A sphere fixed in a frame with rotation $R_f$ and origin $p_f$, centre $c$ in
that frame's axes, is at $R_f\,c + p_f$ in the world. The tests compare with `fk` and time 4096 configurations:
under 0.2 s.
""",
    r"""
def panda_points(chain, Q):
    Q = np.asarray(Q, dtype=float)
    # YOUR CODE HERE: (..., 26, 3)
    raise NotImplementedError
""",
    r"""
def _tests(fn):
    import time
    def one_by_one(q, shift=0, rotate=True):           # the judge: fk for one configuration, then every sphere
        frames, T_tip = fk(m2_chain, q)
        F = frames + [T_tip]
        place = lambda f, c: (F[f][:3, :3] @ c if rotate else c) + F[f][:3, 3]
        return np.array([place(min(int(s[0]) + shift, 7), s[1:4]) for s in M2_SPHERES] + [T_tip[:3, 3]])

    rng = np.random.default_rng(0)
    lo, hi = m2_chain.lower, m2_chain.upper
    Q = rng.uniform(lo, hi, (6, 7))
    P = fn(m2_chain, Q)
    assert P is not None, "return the points, shape (..., 26, 3)"
    P = np.asarray(P, dtype=float)
    assert P.shape == (6, 26, 3), (
        f"6 configurations: expected shape (6, 26, 3), the 25 sphere centres and the tool point, got {P.shape}")
    for q, points in zip(Q, P):
        want = one_by_one(q)
        if np.allclose(points, one_by_one(q, shift=1), atol=1e-9):
            raise AssertionError("the spheres sit one frame too far down the arm: frame 0 is fk's frames[0], the frame "
                                 "of joint 1 (turned by q_1); frame 7 is the tool frame, T T_tip")
        if np.allclose(points, one_by_one(q, rotate=False), atol=1e-9):
            raise AssertionError("the centres were added to the frames' origins as they are: they are given in the "
                                 "frame's own axes, so turn them with the frame's rotation first, R_f c + p_f")
        assert np.allclose(points, want, atol=1e-9), (
            f"the points differ from fk's by up to {np.abs(points - want).max():.2e} m (worst point "
            f"{np.unravel_index(np.abs(points - want).argmax(), want.shape)[0]}; 25 is the tool point)")
    P2 = np.asarray(fn(m2_chain, Q.reshape(2, 3, 7)), dtype=float)
    assert P2.shape == (2, 3, 26, 3) and np.allclose(P2.reshape(6, 26, 3), P), (
        "a batch of shape (2, 3, 7) gives (2, 3, 26, 3)")
    one = np.asarray(fn(m2_chain, PANDA_HOME), dtype=float)
    assert one.shape == (26, 3), f"one configuration (7,) gives (26, 3), got {one.shape}"
    big = rng.uniform(lo, hi, (4096, 7))
    start = time.perf_counter()
    fn(m2_chain, big)
    spent = time.perf_counter() - start
    assert spent < 0.2, f"4096 configurations took {spent:.2f} s: work on whole arrays, not one configuration at a time"
""",
    [r"""Keep an array `T` of shape `(K, 4, 4)`, one transform per configuration, and walk the seven joints once,
keeping a copy of `T` after each joint and one more for the tool. Matrix products of stacks work with `@`
(`T @ chain.T_fixed[i]` broadcasts the one fixed transform). Only the rotation by $q_i$ differs between
configurations.""",
     r"""Flatten the batch first: `flat = Q.reshape(-1, 7)`. For joint `i` with unit axis `k = chain.axes[i]` and its
skew matrix `S`, `R = np.eye(3) + np.sin(a)[:, None, None] * S + (1 - np.cos(a))[:, None, None] * (S @ S)` with
`a = flat[:, i]`. Put `R` into a stack of 4 × 4 identities and multiply. Stack the eight frames into `F` of shape
`(K, 8, 4, 4)`.""",
     r"""With `f = M2_SPHERES[:, 0].astype(int)` and `c = M2_SPHERES[:, 1:4]`: `Ff = F[:, f]` is `(K, 25, 4, 4)`;
the centres are `np.einsum("ksij,sj->ksi", Ff[..., :3, :3], c) + Ff[..., :3, 3]`. Append the tool point
`F[:, 7, :3, 3]` and `reshape(Q.shape[:-1] + (26, 3))`."""],
    r"""
def panda_points(chain, Q):
    Q = np.asarray(Q, dtype=float)
    flat = Q.reshape(-1, 7)
    T = np.tile(np.eye(4), (len(flat), 1, 1))
    frames = []
    for i in range(7):
        k = chain.axes[i] / np.linalg.norm(chain.axes[i])
        S = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]])
        a = flat[:, i][:, None, None]
        turn = np.tile(np.eye(4), (len(flat), 1, 1))
        turn[:, :3, :3] = np.eye(3) + np.sin(a) * S + (1 - np.cos(a)) * (S @ S)   # Rodrigues, for every configuration
        T = T @ chain.T_fixed[i] @ turn                                          # fk's step, on a stack of transforms
        frames.append(T)
    frames.append(T @ chain.T_tip)
    F = np.stack(frames, axis=1)[:, M2_SPHERES[:, 0].astype(int)]                # (K, 25, 4, 4): each sphere's frame
    centres = np.einsum("ksij,sj->ksi", F[..., :3, :3], M2_SPHERES[:, 1:4]) + F[..., :3, 3]   # R_f c + p_f
    points = np.concatenate([centres, frames[-1][:, None, :3, 3]], axis=1)
    return points.reshape(Q.shape[:-1] + (26, 3))
""", "panda_points")

CELLS += practice_cells("M2.2", "A cost with every sphere in it", 4, "implement",
    r"""
Write the batched cost for MPPI. Write `make_reach_cost(chain, target, centre, radius)`, which returns
`cost(X, U)`.

* `cost` receives the joint angles `X` `(K, H + 1, 7)` and joint velocities `U` `(K, H, 7)` of $K$ rollouts and
  returns `(K,)`, the sum of four terms:
  * reach: $10 \sum_j |p_\text{tcp}(x_j) - \text{target}|^2$ over all $H + 1$ states;
  * effort: $0.01 \sum |u|^2$;
  * collision: 100 for every state at which **any** sphere of `M2_SPHERES` comes within `M2_MARGIN` of the ball:
    sphere $s$, centre $c_s$ and radius $r_s$, clears it by $|c_s - \text{centre}| - r_s - \text{radius}$, and a state
    is in collision if that is below `M2_MARGIN` for one sphere or more;
  * joint limits: 100 for every state with any joint outside `chain.lower` / `chain.upper`.

`panda_points` of M2.1 gives the centres and the tool point. The tests start by running M2.1's tests (solve it
first), then check every term on hand-made rollouts against `fk`, one configuration at a time, and time a batch of
256 rollouts of 16 states: MPPI will call the cost 80 times.
""",
    r"""
def make_reach_cost(chain, target, centre, radius):
    target, centre = np.asarray(target, dtype=float), np.asarray(centre, dtype=float)

    def cost(X, U):
        # YOUR CODE HERE: (K,)
        raise NotImplementedError

    return cost
""",
    r"""
def _tests(fn):
    import time
    def unwritten(f):                                  # does f, or a function inside it, still raise it?
        codes = [f.__code__]
        while codes:
            c = codes.pop()
            if "NotImplementedError" in c.co_names:
                return True
            codes += [k for k in c.co_consts if hasattr(k, "co_names")]
        return False

    if unwritten(fn):                                  # cost, inside make_reach_cost, is still the starter's
        raise NotImplementedError
    builds_on("M2.1", globals().get("panda_points"), fn)            # your panda_points first: the cost stands on it
    cost = fn(m2_chain, M2_TARGET, M2_BALL, M2_BALL_RADIUS)
    assert callable(cost), "make_reach_cost must return cost(X, U)"

    def one_by_one(x, centre=M2_BALL, radius=M2_BALL_RADIUS, margin=M2_MARGIN, radii=True):   # the judge, via fk
        frames, T_tip = fk(m2_chain, x)
        F = frames + [T_tip]
        clear = min(np.linalg.norm(F[int(s[0])][:3, :3] @ s[1:4] + F[int(s[0])][:3, 3] - centre)
                    - (s[4] if radii else 0.0) - radius for s in M2_SPHERES)
        return np.sum((T_tip[:3, 3] - M2_TARGET) ** 2), clear < margin, clear

    def expected(X, U, **kw):
        reach = sum(one_by_one(x, **kw)[0] for x in X)
        hits = sum(one_by_one(x, **kw)[1] for x in X)
        outside = sum(np.any((x < m2_chain.lower) | (x > m2_chain.upper)) for x in X)
        return 10 * reach + 0.01 * np.sum(U ** 2) + 100 * hits + 100 * outside, reach, hits, outside

    rng = np.random.default_rng(1)
    q_near = PANDA_HOME + 0.3 * np.array([0.45, 0.1, 0.0, 0.15, 0.0, 0.0, 0.0])     # 7.5 mm clear: inside the margin
    X = np.stack([np.linspace(PANDA_HOME, PANDA_HOME + rng.uniform(-0.6, 0.6, 7), 6) for _ in range(4)])
    X[1] = np.linspace(PANDA_HOME, PANDA_HOME + np.array([0.45, 0.1, 0.0, 0.15, 0.0, 0.0, 0.0]), 6)   # into the ball
    X[2, 3] = m2_chain.upper + 0.1                                                   # one state beyond the limits
    X[3] = q_near
    U = rng.normal(size=(4, 5, 7))
    got = cost(X, U)
    assert got is not None, "cost must return one number per rollout"
    got = np.asarray(got, dtype=float)
    assert got.shape == (4,), f"4 rollouts: return shape (4,), got {got.shape}"
    assert 0 < one_by_one(q_near)[2] < M2_MARGIN, "(the test's fourth rollout should sit inside the margin)"
    if np.isclose(got[3], expected(X[3], U[3], margin=0.0)[0], rtol=1e-9):
        raise AssertionError("rollout 3 holds the arm 7.5 mm clear of the ball at every state: closer than M2_MARGIN, "
                             "so every state is in collision. Compare the clearance with M2_MARGIN, not with 0")
    if np.isclose(got[1], expected(X[1], U[1], radii=False)[0], rtol=1e-9):
        raise AssertionError("rollout 1: the clearance is measured from each sphere's surface: subtract its radius "
                             "r_s (M2_SPHERES[:, 4]) as well as the ball's")
    for k in range(4):
        want, reach, hits, outside = expected(X[k], U[k])
        assert np.isclose(got[k], want, rtol=1e-9), (
            f"rollout {k}: expected {want:.4f} (reach {10 * reach:.3f}, effort {0.01 * np.sum(U[k] ** 2):.3f}, "
            f"{hits} states in collision, {outside} beyond the limits), got {got[k]:.4f}")
    assert expected(X[1], U[1])[2] > 0, "(the test's second rollout should touch the ball)"
    elbow = fk(m2_chain, PANDA_HOME)[0][3][:3, 3]                       # a big ball round the elbow: many spheres in it
    big = fn(m2_chain, M2_TCP_HOME, elbow, 0.25)
    got = float(np.asarray(big(np.tile(PANDA_HOME, (1, 4, 1)), np.zeros((1, 3, 7))))[0])
    assert np.isclose(got, 400.0), (
        f"the arm at home with a ball of 25 cm round its elbow, 4 states: every state is in collision once, a cost "
        f"of 400 (the tool point is on its target); got {got:.1f}. Count states in collision, not spheres")
    Xb, Ub = PANDA_HOME + 0.3 * rng.normal(size=(256, 16, 7)), rng.normal(size=(256, 15, 7))
    start = time.perf_counter()
    cost(Xb, Ub)
    spent = time.perf_counter() - start
    assert spent < 0.15, (f"256 rollouts of 16 states took {spent:.2f} s; MPPI calls the cost at every step: work on "
                          "whole arrays (panda_points on all of X at once)")
""",
    [r"""Get all the points at once: `P = panda_points(chain, X)` has shape `(K, H + 1, 26, 3)`. The 25 centres are
`P[..., :25, :]` and the tool point is `P[..., 25, :]`; the radii broadcast against the last-but-one axis.""",
     r"""`clear = np.linalg.norm(P[..., :25, :] - centre, axis=-1) - M2_SPHERES[:, 4] - radius` is `(K, H + 1, 25)`;
a state is in collision if `clear.min(axis=-1) < M2_MARGIN`; limits are `((X < chain.lower) |
(X > chain.upper)).any(axis=-1)`. Sum each over the states (axis 1) and weigh."""],
    r"""
def make_reach_cost(chain, target, centre, radius):
    target, centre = np.asarray(target, dtype=float), np.asarray(centre, dtype=float)

    def cost(X, U):
        P = panda_points(chain, X)                                              # (K, H + 1, 26, 3)
        reach = 10 * np.sum((P[..., 25, :] - target) ** 2, axis=(-2, -1))
        effort = 0.01 * np.sum(np.asarray(U) ** 2, axis=(-2, -1))
        clear = np.linalg.norm(P[..., :25, :] - centre, axis=-1) - M2_SPHERES[:, 4] - radius   # every sphere's gap
        hits = (clear.min(axis=-1) < M2_MARGIN).sum(axis=-1)                    # states with any sphere too close
        outside = ((X < chain.lower) | (X > chain.upper)).any(axis=-1).sum(axis=-1)
        return reach + effort + 100 * hits + 100 * outside

    return cost
""", "make_reach_cost")

CELLS += practice_cells("M2.3", "Plan round the ball, then let the robot follow", 4, "implement",
    r"""
Put it together: plan with MPPI in a receding-horizon loop on the kinematic model, then let the simulated Panda
follow the plan under your own controller. Write two functions.

`plan_round_ball(cost, q0, steps, rng)`, the planner (Part 9):

* **Receives** a batched `cost(X, U)` (the tests pass yours from M2.2, for `M2_TARGET` and the ball), the starting
  joint angles `q0`, the number of control `steps` and a generator `rng`.
* At every step: plan from the current configuration with MPPI on the kinematic arm, $q \leftarrow q + 0.05\,u$
  (`mppi` of `r101.optimal`, or your own), apply the first control, with joint speeds within ±1.5 rad/s, and
  warm-start the next plan with the rest (9.2).
* **Your choice:** the number of samples, the horizon, the noise and the temperature (and more than one MPPI update
  per step, if you like), within a **budget of 500 000 arm states** in all: the sum of $K \times (H + 1)$ over every
  call of `cost` (the tests count). Draw every random number from `rng`.
* **Returns** the joint path, shape `(steps + 1, 7)`, starting with `q0`: one configuration every 0.05 s, all within
  the joint limits (`m2_chain.lower`, `m2_chain.upper`).

`make_follower(path)`, the controller (Part 6):

* **Receives** a joint path `(n, 7)`, one configuration every 0.05 s from $t = 0$.
* **Returns** `controller(model, data, t)` for `simulate` on the torque-controlled Panda: seven joint torques, a PD
  with $k_p = 400$ N·m/rad and $k_d = 40$ N·m·s/rad on every joint plus gravity compensation (`mj_bias`), that
  follows the path interpolated linearly between its configurations with the path's velocity fed forward, and
  after the path's end holds its last configuration. (`pd_torque` is imported.)

The tests first let your controller follow a smooth test path: it must stay within 0.004 rad of it and hold the end
within 0.001 rad. They then run your planner with `steps = 80` (4 s, `np.random.default_rng(0)`), count the budget
and check that the plan keeps every sphere off the ball and ends within 3 cm of the target; then they build the
Panda with the ball in its scene and let your controller follow your plan. They measure the distance between the
ball and the robot's own collision meshes with MuJoCo (`mj_geomDistance`): it must stay positive, and the tool point
must end within 3 cm of the target.
""",
    r"""
def plan_round_ball(cost, q0, steps, rng):
    # YOUR CODE HERE: the receding-horizon loop; return the joint path (steps + 1, 7)
    raise NotImplementedError


def make_follower(path):
    path = np.asarray(path, dtype=float)

    def torques(model, data, t):
        # YOUR CODE HERE: seven joint torques
        raise NotImplementedError

    return torques
""",
    r"""
def _tests(fn):
    def unwritten(f):                                  # does f, or a function inside it, still raise it?
        codes = [f.__code__]
        while codes:
            c = codes.pop()
            if "NotImplementedError" in c.co_names:
                return True
            codes += [k for k in c.co_consts if hasattr(k, "co_names")]
        return False

    builds_on("M2.2", globals().get("make_reach_cost"), fn)         # your cost (and panda_points) first
    follower = globals().get("make_follower")
    if follower is None or unwritten(follower):
        if unwritten(fn):
            raise NotImplementedError
        raise AssertionError("make_follower (the controller) still raises NotImplementedError: write it too, the "
                             "tests start with it")
    fmt = lambda a: np.array2string(np.asarray(a), precision=4, suppress_small=True)

    def follow(path, model, data, extra=1.0):          # your controller on the Panda, and the path it was given
        data.qpos[:7] = path[0]
        mujoco.mj_forward(model, data)
        controller = follower(path.copy())
        assert callable(controller), "make_follower must return controller(model, data, t)"
        try:
            log = simulate(model, data, controller, M2_DT * (len(path) - 1) + extra)
        except IndexError as error:
            raise AssertionError(f"your controller raised IndexError ({error}): after the path's last configuration "
                                 "it must hold that configuration, not read past the end of the path") from None
        assert not log["diverged"], f"the simulation diverged under your controller at t = {log['t_diverged']:.3f} s"
        return log

    def min_jerk(t):                                   # the smooth test move, 2 s long, at any time t
        s = np.clip(np.asarray(t) / 2.0, 0.0, 1.0)[..., None]
        return PANDA_HOME + (10 * s**3 - 15 * s**4 + 6 * s**5) * np.array([0.6, 0.3, -0.5, 0.5, 0.6, -0.5, 0.8])

    smooth = min_jerk(M2_DT * np.arange(41))                                # 1. its 41 points, 0.05 s apart
    log = follow(smooth, *load_panda(torque_control=True))
    error, moving = np.abs(log["q"] - min_jerk(log["t"])), log["t"] <= 2.0
    end = np.abs(log["q"][-1] - smooth[-1])
    if end.max() > 0.01 and np.argmax(end) in (1, 3):
        raise AssertionError(f"the arm holds the end {fmt(end)} rad away, sagging most at joints 2 and 4: gravity is "
                             "not compensated (add mj_bias(model, data)[:7])")
    assert end.max() < 1e-3, f"the arm holds the end {fmt(end)} rad from the path's last configuration"
    worst = error[moving].max(axis=0)
    assert worst.max() < 4e-3, (
        f"while it moves the arm strays up to {fmt(worst)} rad from the path (joint by joint). Follow the path "
        "interpolated between its points, and feed its velocity forward: the slope of the segment you are on, "
        "(path[k + 1] - path[k]) / 0.05 (with kd = 40, a missing velocity term lags by kd v / kp)")

    cost, states = make_reach_cost(m2_chain, M2_TARGET, M2_BALL, M2_BALL_RADIUS), [0]

    def counted(X, U):                                 # your cost, counting the arm states it is asked about
        states[0] += int(np.prod(np.shape(X)[:-1]))
        return cost(X, U)

    try:                                                                    # 2. your plan
        path = fn(counted, PANDA_HOME.copy(), 80, np.random.default_rng(0))
    except NotImplementedError:
        raise AssertionError("make_follower passes its tests; plan_round_ball still raises NotImplementedError"
                             ) from None
    assert path is not None, "return the joint path, shape (steps + 1, 7)"
    path = np.asarray(path, dtype=float)
    assert path.shape == (81, 7), f"80 steps: return 81 configurations, got {path.shape}"
    assert np.allclose(path[0], PANDA_HOME), "the path starts at q0"
    assert np.abs(np.diff(path, axis=0)).max() <= 1.5 * M2_DT + 1e-9, "a step of the path is faster than 1.5 rad/s"
    assert np.all((path >= m2_chain.lower - 1e-9) & (path <= m2_chain.upper + 1e-9)), (
        "the path leaves the joint limits")
    assert 0 < states[0] <= 500_000, (
        f"the planner asked the cost about {states[0]:,} arm states; the budget is 500,000 (K (H + 1) summed over "
        "the calls)")
    clear = []
    for q in path:                                                          # the plan's own clearance, sphere by sphere
        frames, T_tip = fk(m2_chain, q)
        F = frames + [T_tip]
        clear.append(min(np.linalg.norm(F[int(r[0])][:3, :3] @ r[1:4] + F[int(r[0])][:3, 3] - M2_BALL) - r[4]
                         for r in M2_SPHERES) - M2_BALL_RADIUS)
    k = int(np.argmin(clear))
    assert clear[k] >= 0, (
        f"the plan itself runs a sphere {-1000 * clear[k]:.0f} mm into the ball at t = {M2_DT * k:.2f} s: the "
        "planner's own model says it collides. Does each step apply the first control of the plan just made, and is "
        "the warm start shifted?")
    planned = np.linalg.norm(fk(m2_chain, path[-1])[1][:3, 3] - M2_TARGET)
    assert planned < 0.15, (
        f"the plan ends {100 * planned:.0f} cm from the target: it does not get there. Is a new plan made from the "
        "current configuration at every step, warm-started with the last one shifted, and the first control applied?")
    assert planned < 0.03, (
        f"the plan ends {100 * planned:.1f} cm from the target. Check that each warm start is the last plan shifted; "
        "then the settings: too warm (a high temperature) and the weights barely choose between samples whose costs "
        "differ by tenths near the target; too cold or too noisy and the plan follows single noisy samples")

    spec = panda_spec(torque_control=True)                                  # 3. the robot follows it, ball in the scene
    spec.worldbody.add_geom(name="ball", type=mujoco.mjtGeom.mjGEOM_SPHERE, pos=M2_BALL, size=[M2_BALL_RADIUS, 0, 0],
                            contype=0, conaffinity=0, rgba=[0.9, 0.3, 0.2, 0.6])
    model = spec.compile()
    log = follow(path, model, mujoco.MjData(model))
    on_sample = np.isclose(log["t"] / M2_DT, np.round(log["t"] / M2_DT), atol=1e-6) & (log["t"] <= M2_DT * 80)
    strayed = np.abs(log["q"][on_sample] - path[np.round(log["t"][on_sample] / M2_DT).astype(int)]).max()
    ball = model.geom("ball").id
    arm = [g for g in range(model.ngeom) if model.geom_contype[g] and model.geom_bodyid[g] > 0]
    probe, closest, when = mujoco.MjData(model), np.inf, 0.0
    for t, q in zip(log["t"][::5], log["q"][::5]):
        probe.qpos[:7] = q
        mujoco.mj_forward(model, probe)
        gap = min(mujoco.mj_geomDistance(model, probe, ball, g, 1.0, None) for g in arm)
        closest, when = (gap, t) if gap < closest else (closest, when)
    assert closest > 0, (
        f"the robot's meshes went {-1000 * closest:.0f} mm into the ball at t = {when:.2f} s, although the plan keeps "
        f"its spheres {1000 * min(clear):.0f} mm clear: your controller strayed from the plan, by up to "
        f"{strayed:.3f} rad at the path's points")
    miss = np.linalg.norm(fk(m2_chain, log["q"][-1])[1][:3, 3] - M2_TARGET)
    assert miss < 0.03, (
        f"the tool point ends {100 * miss:.1f} cm from the target, though the plan ends {100 * planned:.1f} cm from "
        "it: the controller does not hold the path's last configuration")
""",
    [r"""Two independent pieces. The controller needs, at time $t$, where the path is and how fast it moves there;
gravity is the third term. The planner is 9.6's loop on seven joints; the budget decides how many samples times
how long a horizon each of the 80 steps can afford.""",
     r"""Controller: `k = min(int(t / M2_DT), len(path) - 2)`, `s = min(t / M2_DT - k, 1.0)`; `q_des = path[k] + s *
(path[k + 1] - path[k])`, `qd_des = (path[k + 1] - path[k]) / M2_DT` while `t` is before the end, zeros after;
then `pd_torque(data.qpos[:7], data.qvel[:7], q_des, qd_des, 400, 40) + mj_bias(model, data)[:7]`. Planner: the
budget allows 6250 states per step, so 256 samples of a 15-step horizon (16 states) fit. 9.6's temperature of 1 is
too warm here: near the target the samples' costs differ by a few tenths, and a temperature of 1 weighs them almost
alike. Try a temperature of about 0.1 and a noise of about 0.4 rad/s.""",
     r"""`step = lambda Q, U: Q + M2_DT * U`; `U = np.zeros((15, 7))`; each step: `U = mppi(step, cost, q, U, 256,
0.4, 0.1, rng, u_limit=1.5)[0]`, `q = np.clip(q + M2_DT * np.clip(U[0], -1.5, 1.5), m2_chain.lower,
m2_chain.upper)`, append `q`, `U = np.concatenate([U[1:], U[-1:]])`. That is 80 × 256 × 16 = 327,680 states."""],
    r"""
def plan_round_ball(cost, q0, steps, rng):
    step = lambda Q, U: Q + M2_DT * U                                       # the kinematic arm: joint velocities in
    q, U, path = np.array(q0, dtype=float), np.zeros((15, 7)), [np.array(q0, dtype=float)]
    for _ in range(steps):
        # 256 samples x 16 states x 80 steps = 327,680 arm states. A low temperature: near the target the samples'
        # costs differ by tenths, and lambda = 1 would weigh them all alike
        U = mppi(step, cost, q, U, 256, 0.4, 0.1, rng, u_limit=1.5)[0]
        q = np.clip(q + M2_DT * np.clip(U[0], -1.5, 1.5), m2_chain.lower, m2_chain.upper)   # apply the first control
        path.append(q.copy())
        U = np.concatenate([U[1:], U[-1:]])                                 # and warm-start the next plan with the rest
    return np.array(path)


def make_follower(path):
    path = np.asarray(path, dtype=float)
    end = M2_DT * (len(path) - 1)

    def torques(model, data, t):
        k = min(int(t / M2_DT), len(path) - 2)                              # the segment t lies on
        s = min(t / M2_DT - k, 1.0)
        q_des = path[k] + s * (path[k + 1] - path[k])
        qd_des = (path[k + 1] - path[k]) / M2_DT if t < end else np.zeros(7)   # the path's velocity, fed forward
        return pd_torque(data.qpos[:7], data.qvel[:7], q_des, qd_des, 400.0, 40.0) + mj_bias(model, data)[:7]

    return torques
""", "plan_round_ball")
