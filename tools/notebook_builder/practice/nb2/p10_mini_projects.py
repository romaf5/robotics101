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
  only) cannot express: derive the cost's derivatives, write an iLQR for any smooth cost, and fly its plan on
  MuJoCo's cart-pole with a pole 50 % heavier than planned, its gains and an LQR catch.
* **M2 · Reaching round a ball** (Parts 6, 7, 9; Part 3's kinematics): the Panda's hand must move 45 cm sideways
  past a ball that sits in the way. Batched forward kinematics for MPPI, a cost with a collision term for every link,
  and a plan that the simulated robot then follows with a PD controller and gravity compensation.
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

# M2: the Panda, its kinematic chain, and the ball in the way
m2_chain = panda_chain(load_panda()[0])
M2_DT, M2_LINK = 0.05, 0.07                            # planning step (s); the radius of the capsules round the links (m)
M2_TCP_HOME = fk(m2_chain, PANDA_HOME)[1][:3, 3]
M2_TARGET = M2_TCP_HOME + np.array([0.0, 0.45, -0.05])  # 45 cm to the left, 5 cm lower
M2_BALL, M2_BALL_RADIUS = M2_TCP_HOME + np.array([0.0, 0.22, -0.02]), 0.09   # squarely in the way


def m2_segment_distance(a, b, c):
    '''Distance from the points c to the segments from a to b, all (..., 3) and broadcast against each other.'''
    ab = b - a
    s = np.clip(np.sum((c - a) * ab, axis=-1) / np.maximum(np.sum(ab * ab, axis=-1), 1e-12), 0.0, 1.0)
    return np.linalg.norm(a + s[..., None] * ab - c, axis=-1)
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
        f"at the goal, with u = 0, only the walls' tails are left: 2 w sp(-9) = {2 * 50 * np.log1p(np.exp(-9)):.6f}; got {l}")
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
    def refuse(*args, **kwargs):
        raise AssertionError("numeric_jacobian and linearize are blocked here: derive the derivatives")

    kept = {name: globals()[name] for name in ("numeric_jacobian", "linearize")}
    globals().update({name: refuse for name in kept})
    try:
        start = time.perf_counter()
        for x in states * 30:
            fn(np.array(x), np.array([1.0]))
        spent = time.perf_counter() - start
    finally:
        globals().update(kept)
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
    e[1] = wrap_angle(e[1])                                      # the goal is upright: theta and theta + 2 pi are one pose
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

CELLS += practice_cells("M1.2", "An iLQR for any smooth cost", 4, "implement",
    r"""
Generalise 8.6's iLQR from the quadratic cost to `rail_cost`. The backward pass is the same with the cost's own
derivatives in place of $Qe$, $Q$, $Ru$, $R$, and $\ell_{ux}$ added to $Q_{ux}$:

$$Q_x = \ell_x + A^\top V_x,\quad Q_u = \ell_u + B^\top V_x,\quad Q_{xx} = \ell_{xx} + A^\top V_{xx} A,\quad
Q_{uu} = \ell_{uu} + B^\top V_{xx} B,\quad Q_{ux} = \ell_{ux} + B^\top V_{xx} A,$$

starting from $V_x = Q_f e_N$, $V_{xx} = Q_f$; then $k$, $K$ and the updates of $V_x$, $V_{xx}$ exactly as in 8.6.

Write `ilqr_rail(x0, U0, iters)`.

* **Receives** the initial state, a first plan `U0` (N, 1) and the largest number of iterations.
* Each iteration: linearise `m1_step` along the current trajectory (`linearize`), run the backward pass with
  `reg` added to $Q_{uu}$ (start at `reg = 1e-3`; if $Q_{uu}$ + reg is not positive definite, multiply reg by 10 and
  retry), then the forward pass $u_t = \bar u_t + \alpha k_t + K_t (x_t - \bar x_t)$ on `m1_step`, clipped to
  ±20 N, halving $\alpha$ from 1 up to ten times until the **true** total cost (the sum of `rail_cost` over the plan
  plus the final cost) goes down. Accept the first such step and divide reg by 10 (not below `1e-6`); if none
  works, multiply reg by 10. Stop when an accepted step lowers the cost by less than `1e-6` of it, or reg exceeds
  `1e8`.
* **Returns** `(X, U, K)`: the final trajectory (N + 1, 4), its controls (N, 1) and the gains (N, 1, 4) of the last
  backward pass, for $u_t = U_t + K_t(x_t - X_t)$.

The tests swing the pole up from hanging in 2.5 s from a slightly random first plan (`ilqr` of `r101` is blocked:
it knows only quadratic costs), and check that the plan ends near upright with the cart on the rail. This takes a
few seconds.
""",
    r"""
def ilqr_rail(x0, U0, iters):
    # YOUR CODE HERE: return (X, U, K)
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

    try:
        _m1_check_cost()
    except NotImplementedError:
        if unwritten(fn):
            raise
        raise AssertionError("M1.1 (rail_cost) is not implemented yet: solve it first") from None
    except Exception as error:
        raise AssertionError(f"M1.1 does not pass yet ({type(error).__name__}): solve it first") from None
    def refuse(*args, **kwargs):
        raise AssertionError("r101's ilqr is blocked here (it knows only quadratic costs): write your own")

    kept = globals()["ilqr"]
    globals()["ilqr"] = refuse
    try:
        U0 = 0.1 * np.random.default_rng(0).normal(size=(M1_STEPS, 1))
        out = fn(M1_DOWN.copy(), U0.copy(), 150)
    finally:
        globals()["ilqr"] = kept
    assert out is not None and len(out) == 3, "return (X, U, K)"
    X, U, K = (np.asarray(a, dtype=float) for a in out)
    assert X.shape == (M1_STEPS + 1, 4) and U.shape == (M1_STEPS, 1) and K.shape == (M1_STEPS, 1, 4), (
        f"X is ({M1_STEPS + 1}, 4), U ({M1_STEPS}, 1), K ({M1_STEPS}, 1, 4); got {X.shape}, {U.shape}, {K.shape}")
    assert np.allclose(X, rollout(m1_step, M1_DOWN, U), atol=1e-8), "X must be the trajectory that U produces from x0"
    assert np.all(np.abs(U) <= 20 + 1e-9), "the forces must stay within +-20 N (clip them in the forward pass)"
    def total(X, U):
        e = X[-1].copy(); e[1] = wrap_angle(e[1])
        return sum(float(rail_cost(x, u)[0]) for x, u in zip(X[:-1], U)) + 0.5 * e @ M1_QF @ e
    start, end = total(rollout(m1_step, M1_DOWN, U0), U0), total(X, U)
    assert end <= start, (f"the true cost went up, from {start:.0f} to {end:.0f}: accept a step only when it lowers the "
                          "true total cost (the line search), and otherwise raise reg")
    assert end < 0.2 * start, (f"the cost fell only from {start:.0f} to {end:.0f}: check the backward pass (the cost's own "
                               "l_x, l_u, l_xx, l_uu, l_ux at every step) and the feedback term of the forward pass")
    worst = np.abs(X[:, 0]).max()
    assert worst < M1_RAIL + 0.03, f"the cart reaches {worst:.2f} m: it must stay on the rail (+-{M1_RAIL} m)"
    theta, rate = wrap_angle(X[-1, 1]), X[-1, 3]
    assert abs(theta) < 0.2 and abs(rate) < 1.5, (
        f"the plan ends at theta = {theta:.2f} rad (wrapped), theta_dot = {rate:.2f} rad/s: not near upright. Check the "
        "backward pass against 8.6 with l_x, l_u, l_xx, l_uu, l_ux in place of the quadratic terms")
    assert np.abs(K[-1]).max() > 0, "K is all zeros: return the gains of the last backward pass"


def _m1_check_cost():
    '''M1.1's essentials, quickly: raises if rail_cost is missing or wrong.'''
    l, lx, lu, lxx, luu, lux = rail_cost(np.array([0.33, 0.5, 0.1, -0.2]), np.array([1.5]))
    f = lambda z: float(rail_cost(z[:4], z[4:])[0])
    z = np.array([0.33, 0.5, 0.1, -0.2, 1.5])
    assert np.allclose(np.concatenate([lx, lu]), numeric_jacobian(f, z).ravel(), atol=1e-5)
    assert abs(lxx[0, 0] - numeric_jacobian(lambda z: rail_cost(z[:4], z[4:])[1], z)[0, 0]) < 1e-3
""",
    [r"""Copy the structure of 8.6's `ilqr` loop in your head: linearise, backward, forward with a line search,
accept or raise reg, stop test. Only the backward pass changes, and only in where the cost's derivatives come from:
call `rail_cost(X[t], U[t])` at every step of the backward pass.""",
     r"""Keep the true total cost in a helper: `sum(rail_cost(x, u)[0])` over the plan plus `0.5 * e_N @ M1_QF @ e_N`
with the final angle wrapped. The backward pass starts with `V_x = M1_QF @ e_N`, `V_xx = M1_QF`, and in each step
uses `V_x = Q_x + K.T @ Q_uu @ k + K.T @ Q_u + Q_ux.T @ k` and the matching `V_xx` (8.6), symmetrised.""",
     r"""Forward pass: `Xn, Un = X.copy(), U.copy()`; for `t`: `Un[t] = np.clip(U[t] + alpha * k[t] + K[t] @
(Xn[t] - X[t]), -20, 20)`, `Xn[t + 1] = m1_step(Xn[t], Un[t])`. Note that `Xn[t] - X[t]` should have its angle
difference small: both trajectories start at the same x0, so it is."""],
    r"""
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
* Build the world with `load_cartpole(CartPoleParams(mp=0.15))` and start it hanging at rest at the middle of the
  rail (`data.qpos` is $[p, \theta]$, `data.qvel` the rates, `data.ctrl[0]` the force). Its angle sensor names the
  hanging pose $\theta = -\pi$ (the plan calls it $+\pi$: the same pose, a full turn apart), so set
  `data.qpos[:] = [0, -np.pi]`. Every 20 ms (20 physics steps of 1 ms), read the
  state $x = [p, \theta, \dot p, \dot\theta]$ and choose the force: for the first `len(U)` control periods,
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
    K_lqr = lqr_infinite(*linearize(m1_step, np.zeros(4), np.zeros(1)), np.diag([1.0, 10.0, 0.1, 0.1]), np.array([[0.1]]))[0]
    states = fn(X, U, K, K_lqr, 5.0)
    assert states is not None, "return the states, one per control period"
    states = np.asarray(states, dtype=float)
    assert states.shape == (251, 4), f"5 s at 20 ms: return 251 states, got shape {states.shape}"
    assert np.allclose(states[0], [0.0, -np.pi, 0.0, 0.0]), (
        "the first state is the world at rest, hanging (its sensor reads theta = -pi), at the middle of the rail")
    if np.abs(states[:10, 0]).max() > np.abs(X[:10, 0]).max() + 0.1:
        raise AssertionError("the cart races away from the plan within 0.2 s: the plan starts at theta = +pi and the "
                             "sensor reads -pi; the angle of x - X[t] must be wrapped, or the gains see a 2 pi error")
    assert np.abs(states[:, 0]).max() < M1_RAIL + 0.05, (
        f"the cart left the rail: it reached {np.abs(states[:, 0]).max():.2f} m")
    final = states[-1].copy()
    final[1] = wrap_angle(final[1])
    assert np.abs(final).max() < 0.05, (
        f"after 5 s the state is {final.round(3)} (angle wrapped): the pole must be caught, upright and still, the cart "
        "back near 0. Are the plan's gains used with the wrapped angle difference, and is LQR given the wrapped angle?")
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

The Panda's tool point starts at home and must reach `M2_TARGET`, 45 cm to the left and 5 cm lower. A ball of
radius `M2_BALL_RADIUS` (9 cm) sits at `M2_BALL`, squarely on the straight line between the two. The plan is made
as in 9.6, on a **kinematic** model: the state is the seven joint angles, the control their velocities, one step is
$q \leftarrow q + 0.05\,\dot q$. The arm is modelled as a chain of capsules of radius `M2_LINK` (7 cm) round the
segments between consecutive joint-frame origins, the last one ending at the tool point. The plan is then followed
by the simulated Panda, whose real collision meshes are what the tests measure against the ball.
"""))

CELLS += practice_cells("M2.1", "Forward kinematics for a thousand arms at once", 4, "implement",
    r"""
MPPI simulates every sample over the horizon, and each state needs the arm's geometry: thousands of forward
kinematics per update. A Python loop over configurations calling `fk` is far too slow. Write the batched version.

Write `panda_points(chain, Q)`.

* **Receives** the Panda's `chain` and joint angles `Q` of shape `(..., 7)` (any batch shape).
* **Returns** shape `(..., 8, 3)`: the origins of the seven joint frames (as `fk` returns them, in order) and then
  the tool point, in world coordinates.

Follow `fk` (Part 3): $T \leftarrow T\,T_{\text{fixed},i}\,\text{Rot}(\text{axis}_i, q_i)$, but with an array of
transforms, one per configuration, and the rotation built for all of them at once (Rodrigues' formula,
$R = I + \sin q\,[k]_\times + (1 - \cos q)\,[k]_\times^2$ for a unit axis $k$). The tests compare with `fk` and time
4096 configurations: under 0.2 s.
""",
    r"""
def panda_points(chain, Q):
    Q = np.asarray(Q, dtype=float)
    # YOUR CODE HERE: (..., 8, 3)
    raise NotImplementedError
""",
    r"""
def _tests(fn):
    import time
    rng = np.random.default_rng(0)
    lo, hi = m2_chain.lower, m2_chain.upper
    Q = rng.uniform(lo, hi, (6, 7))
    P = fn(m2_chain, Q)
    assert P is not None, "return the points, shape (..., 8, 3)"
    P = np.asarray(P, dtype=float)
    assert P.shape == (6, 8, 3), f"6 configurations: expected shape (6, 8, 3), got {P.shape}"
    for q, points in zip(Q, P):
        frames, T_tip = fk(m2_chain, q)
        want = np.array([F[:3, 3] for F in frames] + [T_tip[:3, 3]])
        if np.allclose(points[:7], want[1:], atol=1e-9):
            raise AssertionError("the points are shifted by one: the first is joint 1's frame origin (fk's frames[0])")
        assert np.allclose(points, want, atol=1e-9), (
            f"the points differ from fk's by up to {np.abs(points - want).max():.2e} m (worst point "
            f"{np.unravel_index(np.abs(points - want).argmax(), want.shape)[0]})")
    P2 = np.asarray(fn(m2_chain, Q.reshape(2, 3, 7)), dtype=float)
    assert P2.shape == (2, 3, 8, 3) and np.allclose(P2.reshape(6, 8, 3), P), (
        "a batch of shape (2, 3, 7) gives (2, 3, 8, 3)")
    one = np.asarray(fn(m2_chain, PANDA_HOME), dtype=float)
    assert one.shape == (8, 3), f"one configuration (7,) gives (8, 3), got {one.shape}"
    big = rng.uniform(lo, hi, (4096, 7))
    start = time.perf_counter()
    fn(m2_chain, big)
    spent = time.perf_counter() - start
    assert spent < 0.2, f"4096 configurations took {spent:.2f} s: work on whole arrays, not one configuration at a time"
""",
    [r"""Keep an array `T` of shape `(K, 4, 4)`, one transform per configuration, and walk the seven joints once.
Matrix products of stacks work with `@` (`T @ chain.T_fixed[i]` broadcasts the one fixed transform). Only the
rotation by $q_i$ differs between configurations.""",
     r"""Flatten the batch first: `flat = Q.reshape(-1, 7)`. For joint `i` with unit axis `k = chain.axes[i]` and its
skew matrix `S`, `R = np.eye(3) + np.sin(a)[:, None, None] * S + (1 - np.cos(a))[:, None, None] * (S @ S)` with
`a = flat[:, i]`. Put `R` into a stack of 4 × 4 identities and multiply.""",
     r"""After each joint, keep `T[:, :3, 3]`; at the end add `(T @ chain.T_tip)[:, :3, 3]`; `np.stack(points,
axis=1).reshape(Q.shape[:-1] + (8, 3))`."""],
    r"""
def panda_points(chain, Q):
    Q = np.asarray(Q, dtype=float)
    flat = Q.reshape(-1, 7)
    T = np.tile(np.eye(4), (len(flat), 1, 1))
    points = []
    for i in range(7):
        k = chain.axes[i] / np.linalg.norm(chain.axes[i])
        S = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]])
        a = flat[:, i][:, None, None]
        turn = np.tile(np.eye(4), (len(flat), 1, 1))
        turn[:, :3, :3] = np.eye(3) + np.sin(a) * S + (1 - np.cos(a)) * (S @ S)   # Rodrigues, for every configuration
        T = T @ chain.T_fixed[i] @ turn                                          # fk's step, on a stack of transforms
        points.append(T[:, :3, 3])
    points.append((T @ chain.T_tip)[:, :3, 3])
    return np.stack(points, axis=1).reshape(Q.shape[:-1] + (8, 3))
""", "panda_points")

CELLS += practice_cells("M2.2", "A cost with every link in it", 4, "implement",
    r"""
Write the batched cost for MPPI. Write `make_reach_cost(chain, target, centre, radius)`, which returns
`cost(X, U)`.

* `cost` receives the joint angles `X` `(K, H + 1, 7)` and joint velocities `U` `(K, H, 7)` of $K$ rollouts and
  returns `(K,)`, the sum of four terms:
  * reach: $10 \sum_j |p_\text{tcp}(x_j) - \text{target}|^2$ over all $H + 1$ states;
  * effort: $0.01 \sum |u|^2$;
  * collision: 100 for every state at which **any** of the seven segments between consecutive points of
    `panda_points` passes within `radius + M2_LINK` of `centre`;
  * joint limits: 100 for every state with any joint outside `chain.lower` / `chain.upper`.
* `m2_segment_distance(a, b, c)` from this section's first cell gives point-to-segment distances, batched.

The tests check every term on hand-made rollouts, against `fk` one configuration at a time.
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
    def unwritten(f):                                  # does f (or a function inside it) still raise NotImplementedError?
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
        P = np.asarray(panda_points(m2_chain, PANDA_HOME), dtype=float)
        assert P.shape == (8, 3) and np.allclose(P[-1], fk(m2_chain, PANDA_HOME)[1][:3, 3])
    except NotImplementedError:
        raise AssertionError("M2.1 is not implemented yet: solve it first") from None
    except Exception as error:
        raise AssertionError(f"M2.1 does not pass yet ({type(error).__name__}): solve it first") from None
    cost = fn(m2_chain, M2_TARGET, M2_BALL, M2_BALL_RADIUS)
    assert callable(cost), "make_reach_cost must return cost(X, U)"

    def one_by_one(x):                                     # the judge: fk for one configuration at a time
        frames, T_tip = fk(m2_chain, x)
        pts = np.array([F[:3, 3] for F in frames] + [T_tip[:3, 3]])
        gap = min(float(m2_segment_distance(a, b, M2_BALL)) for a, b in zip(pts[:-1], pts[1:]))
        return np.sum((pts[-1] - M2_TARGET) ** 2), gap < M2_BALL_RADIUS + M2_LINK

    rng = np.random.default_rng(1)
    q_mid = PANDA_HOME + np.array([0.45, 0.1, 0.0, 0.15, 0.0, 0.0, 0.0])          # the hand near the ball
    X = np.stack([np.linspace(PANDA_HOME, PANDA_HOME + rng.uniform(-0.6, 0.6, 7), 6) for _ in range(3)])
    X[1] = np.linspace(PANDA_HOME, q_mid, 6)
    X[2, 3] = m2_chain.upper + 0.1                                                  # one state beyond the joint limits
    U = rng.normal(size=(3, 5, 7))
    got = cost(X, U)
    assert got is not None, "cost must return one number per rollout"
    got = np.asarray(got, dtype=float)
    assert got.shape == (3,), f"3 rollouts: return shape (3,), got {got.shape}"
    for k in range(3):
        reach = sum(one_by_one(x)[0] for x in X[k])
        hits = sum(one_by_one(x)[1] for x in X[k])
        outside = sum(np.any((x < m2_chain.lower) | (x > m2_chain.upper)) for x in X[k])
        want = 10 * reach + 0.01 * np.sum(U[k] ** 2) + 100 * hits + 100 * outside
        assert np.isclose(got[k], want, rtol=1e-9), (
            f"rollout {k}: expected {want:.4f} (reach {10 * reach:.3f}, effort {0.01 * np.sum(U[k] ** 2):.3f}, "
            f"{hits} states in collision, {outside} beyond the limits), got {got[k]:.4f}")
    assert sum(one_by_one(x)[1] for x in X[1]) > 0, "(the test's second rollout should touch the ball)"
    elbow = fk(m2_chain, PANDA_HOME)[0][3][:3, 3]                       # a big ball round the elbow: several links in it
    big = fn(m2_chain, M2_TCP_HOME, elbow, 0.25)
    still = np.tile(PANDA_HOME, (1, 4, 1))
    got = float(np.asarray(big(still, np.zeros((1, 3, 7))))[0])
    assert np.isclose(got, 400.0), (
        f"the arm at home with a ball of 25 cm round its elbow, 4 states: every state is in collision once, a cost "
        f"of 400 (the tool point is on its target); got {got:.1f}. Count states in collision, not segments")
""",
    [r"""Get all the points at once: `P = panda_points(chain, X)` has shape `(K, H + 1, 8, 3)`. The seven segments
run from `P[..., :-1, :]` to `P[..., 1:, :]`, and the tool point is `P[..., -1, :]`.""",
     r"""`gap = m2_segment_distance(P[..., :-1, :], P[..., 1:, :], centre).min(axis=-1)` is `(K, H + 1)`; collisions
are `gap < radius + M2_LINK`; limits are `((X < chain.lower) | (X > chain.upper)).any(axis=-1)`. Sum each over the
states (axis 1) and weigh."""],
    r"""
def make_reach_cost(chain, target, centre, radius):
    target, centre = np.asarray(target, dtype=float), np.asarray(centre, dtype=float)

    def cost(X, U):
        P = panda_points(chain, X)                                              # (K, H + 1, 8, 3)
        reach = 10 * np.sum((P[..., -1, :] - target) ** 2, axis=(-2, -1))
        effort = 0.01 * np.sum(np.asarray(U) ** 2, axis=(-2, -1))
        gap = m2_segment_distance(P[..., :-1, :], P[..., 1:, :], centre).min(axis=-1)   # the nearest of 7 links
        hits = (gap < radius + M2_LINK).sum(axis=-1)
        outside = ((X < chain.lower) | (X > chain.upper)).any(axis=-1).sum(axis=-1)
        return reach + effort + 100 * hits + 100 * outside

    return cost
""", "make_reach_cost")

CELLS += practice_cells("M2.3", "Plan round the ball, then let the robot follow", 4, "implement",
    r"""
Put it together: MPPI in a receding-horizon loop on the kinematic model, as in 9.6, then the real (simulated) Panda
follows the plan.

Write `plan_round_ball(chain, q0, steps, rng)`.

* **Receives** the chain, the starting joint angles `q0`, the number of control `steps` and a generator `rng`.
* Plan with `mppi(step, cost, q, U_warm, 128, 0.6, 1.0, rng, u_limit=1.5)` at every step (128 samples, noise
  0.6 rad/s, temperature 1, joint speeds within 1.5 rad/s), horizon 15 steps starting from zeros, the kinematic
  step $q \leftarrow q + 0.05\,u$, and `make_reach_cost(chain, M2_TARGET, M2_BALL, M2_BALL_RADIUS)`; apply the first
  control (clipped to ±1.5), shift the warm start (9.2).
* **Returns** the joint path, shape `(steps + 1, 7)`, starting with `q0`: one configuration every 0.05 s.

The tests run `steps = 80` (4 s), then build the Panda with the ball in its scene and let it follow your path with
a PD controller and gravity compensation (Part 6). They measure the distance between the ball and the robot's own
collision meshes with MuJoCo (`mj_geomDistance`): it must stay positive, and the tool point must end within 3 cm
of the target.
""",
    r"""
def plan_round_ball(chain, q0, steps, rng):
    # YOUR CODE HERE: the receding-horizon loop; return the joint path (steps + 1, 7)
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
        cost = make_reach_cost(m2_chain, M2_TARGET, M2_BALL, M2_BALL_RADIUS)
        assert np.shape(cost(np.tile(PANDA_HOME, (2, 3, 1)), np.zeros((2, 2, 7)))) == (2,)
    except NotImplementedError:
        raise AssertionError("M2.2 is not implemented yet: solve it (and M2.1) first") from None
    except Exception as error:
        raise AssertionError(f"M2.2 does not pass yet ({type(error).__name__}): solve it first") from None
    path = fn(m2_chain, PANDA_HOME.copy(), 80, np.random.default_rng(0))
    assert path is not None, "return the joint path, shape (steps + 1, 7)"
    path = np.asarray(path, dtype=float)
    assert path.shape == (81, 7), f"80 steps: return 81 configurations, got {path.shape}"
    assert np.allclose(path[0], PANDA_HOME), "the path starts at q0"
    assert np.abs(np.diff(path, axis=0)).max() <= 1.5 * M2_DT + 1e-9, "a step of the path is faster than 1.5 rad/s"

    spec = panda_spec(torque_control=True)                                  # the robot, with the ball in its scene
    spec.worldbody.add_geom(name="ball", type=mujoco.mjtGeom.mjGEOM_SPHERE, pos=M2_BALL, size=[M2_BALL_RADIUS, 0, 0],
                            contype=0, conaffinity=0, rgba=[0.9, 0.3, 0.2, 0.6])
    model = spec.compile()
    data = mujoco.MjData(model)
    data.qpos[:7] = path[0]
    mujoco.mj_forward(model, data)
    times = M2_DT * np.arange(len(path))
    rates = np.vstack([np.diff(path, axis=0) / M2_DT, np.zeros((1, 7))])

    def follow(model, data, t):                                             # PD along the path, gravity compensated
        k = min(int(t / M2_DT), len(path) - 1)
        q_des = np.array([np.interp(t, times, path[:, i]) for i in range(7)])
        qd_des = rates[k] if t < times[-1] else np.zeros(7)
        return pd_torque(data.qpos[:7], data.qvel[:7], q_des, qd_des, 400.0, 40.0) + mj_bias(model, data)[:7]

    log = simulate(model, data, follow, times[-1] + 1.0)
    assert not log["diverged"], "the robot's simulation diverged while following the path"
    ball = model.geom("ball").id
    arm = [g for g in range(model.ngeom) if model.geom_contype[g] and model.geom_bodyid[g] > 0]
    probe, closest = mujoco.MjData(model), np.inf
    for q in log["q"][::5]:
        probe.qpos[:7] = q
        mujoco.mj_forward(model, probe)
        closest = min(closest, min(mujoco.mj_geomDistance(model, probe, ball, g, 1.0, None) for g in arm))
    assert closest > 0, f"the robot's meshes went {-1000 * closest:.0f} mm into the ball"
    miss = np.linalg.norm(fk(m2_chain, log["q"][-1])[1][:3, 3] - M2_TARGET)
    assert miss < 0.03, f"the tool point ends {100 * miss:.1f} cm from the target"
""",
    [r"""This is 9.6's loop with the arm of M2.1 and the cost of M2.2: a step function for batches,
`lambda Q, U: Q + M2_DT * U`, the cost from `make_reach_cost`, and the receding-horizon loop that keeps a warm start
`U_warm` of shape `(15, 7)`.""",
     r"""Each of the `steps` iterations: `U_warm = mppi(step, cost, q, U_warm, 128, 0.6, 1.0, rng, u_limit=1.5)[0]`,
`q = q + M2_DT * np.clip(U_warm[0], -1.5, 1.5)`, append `q`, and `U_warm = np.concatenate([U_warm[1:],
U_warm[-1:]])`."""],
    r"""
def plan_round_ball(chain, q0, steps, rng):
    step = lambda Q, U: Q + M2_DT * U                                       # the kinematic arm: joint velocities in
    cost = make_reach_cost(chain, M2_TARGET, M2_BALL, M2_BALL_RADIUS)
    q, U_warm, path = np.array(q0, dtype=float), np.zeros((15, 7)), [np.array(q0, dtype=float)]
    for _ in range(steps):
        U_warm = mppi(step, cost, q, U_warm, 128, 0.6, 1.0, rng, u_limit=1.5)[0]
        q = q + M2_DT * np.clip(U_warm[0], -1.5, 1.5)                       # apply the first control only
        path.append(q.copy())
        U_warm = np.concatenate([U_warm[1:], U_warm[-1:]])                  # and warm-start the next plan with the rest
    return np.array(path)
""", "plan_round_ball")
