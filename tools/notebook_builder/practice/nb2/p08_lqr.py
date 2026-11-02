"""Practice · Part 8 · Optimal control, LQR and iLQR: six tasks, from linearising the cart-pole by hand to LQR by
policy iteration and an integral state that parks the cart against a steady push without winding up."""
from common import md, code, practice_cells

PART = 8
CELLS = []

CELLS.append(md(r"""
---
# Part 8 · Optimal control: LQR and iLQR

**What Part 8 taught** (`02_physics_and_control.ipynb`, Part 8): choose a cost, not gains. The cost-to-go
$V_t(x)$ obeys Bellman's equation; for linear dynamics $x_{t+1} = A x_t + B u_t$ and the cost
$\sum \tfrac12(x^\top Q x + u^\top R u) + \tfrac12 x_N^\top Q_f x_N$ it is exactly quadratic,
$V_t = \tfrac12 x^\top P_t x$, and the optimal action is $u = -K_t x$ with $K = (R + B^\top P B)^{-1} B^\top P A$ and
the Riccati recursion $P_\text{prev} = Q + A^\top P (A - BK)$, run backwards from $P_N = Q_f$ (`lqr_finite`); run
to its fixed point it is value iteration (`lqr_infinite`). A nonlinear system is linearised about an equilibrium
(`discretize` makes a step function with one RK4 step, `linearize` takes central differences) and LQR balances the
cart-pole inside a region of attraction. iLQR re-linearises along a trajectory and returns a plan with time-varying
gains.

Conventions, as in the main notebook: the cart-pole's state is $[p, \theta, \dot p, \dot\theta]$, $\theta = 0$
upright, positive counter-clockwise, $u$ the force on the cart (N, positive to the right); a control always has a
trailing axis, shape `(m,)`; time steps of 0.02 s; LQR gains are for $u = -Kx$.
"""))

CELLS.append(code(r"""
from r101.dynamics import CartPoleParams, cartpole_dynamics, rk4_step
from r101.optimal import discretize, linearize, lqr_infinite, lqr_finite, rollout
from r101.kinematics import numeric_jacobian
"""))

# ------------------------------------------------------------------------------------------------------ P8.1
CELLS += practice_cells("P8.1", "Linearise the cart-pole by hand", 1, "derive and verify",
    r"""
Section 8.3 let `linearize` measure the cart-pole's Jacobians with finite differences. Derive them instead: the
**continuous-time** model $\dot x = f(x, u)$ of 5.7 near upright, $\dot x \approx A_c\,x + B_c\,u$ for small
$x$ and $u$.

Write `cartpole_upright_jacobians(params)`.

* **Receives** a `CartPoleParams` (`mc`, `mp`, `l`, `g`).
* **Returns** `(A_c, B_c)`, of shapes `(4, 4)` and `(4, 1)`: the derivatives $\partial f/\partial x$ and
  $\partial f/\partial u$ at $x = 0$, $u = 0$, as formulas in the parameters.

Start from the two accelerations of 5.7 (`cartpole_dynamics`, or the top of `r101/dynamics.py`) and keep only what
is first order in $\theta$, $\dot\theta$ and $u$: $\sin\theta \approx \theta$, $\cos\theta \approx 1$, and a product of
two small quantities is dropped. While your function runs, the tests switch off `cartpole_dynamics`, `linearize`,
`numeric_jacobian`, `discretize` and `rk4_step`, here and inside `r101`: this one is for paper. They then compare
with central differences.
""",
    r"""
def cartpole_upright_jacobians(params=CartPoleParams()):
    mc, mp, l, g = params.mc, params.mp, params.l, params.g
    # YOUR CODE HERE: return (A_c, B_c) from formulas
    raise NotImplementedError
""",
    r"""
def _tests(fn):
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

    cp = CartPoleParams(mc=1.3, mp=0.4, l=0.7, g=9.81)
    out, others = switched_off(
        lambda: (fn(cp), [fn(CartPoleParams(mc=mc, mp=mp, l=l, g=g)) for mc, mp, l, g in
                          [(1.0, 0.1, 0.5, 9.81), (0.5, 2.0, 1.2, 3.7), (2.0, 0.05, 0.3, 9.81)]]),
        ["cartpole_dynamics", "linearize", "numeric_jacobian", "discretize", "rk4_step"],
        "the model and the differentiating tools are switched off in this task: derive the Jacobians on paper")
    assert out is not None and len(out) == 2, "return (A_c, B_c)"
    A, B = (np.asarray(a, dtype=float) for a in out)
    assert A.shape == (4, 4) and B.shape == (4, 1), f"A_c is (4, 4) and B_c is (4, 1); got {A.shape} and {B.shape}"
    assert np.allclose(A[:2], [[0, 0, 1, 0], [0, 0, 0, 1]]), (
        "the first two rows say p_dot and theta_dot are state variables")
    if np.isclose(A[3, 1], 14.0143, rtol=1e-4):
        raise AssertionError("A[3, 1] = g / l is the pendulum on a fixed pivot: on the cart, the pole's lean also "
                             "accelerates the cart, and that feeds back into the pole's angular acceleration")
    if np.isclose(A[2, 1], -3.01846, rtol=1e-4):
        raise AssertionError("A[2, 1] has the wrong sign: a pole leaning left (theta > 0) pushes the cart to the right")
    if np.isclose(B[2, 0], 1 / 1.7, rtol=1e-4):
        raise AssertionError("B[2] = 1 / (mc + mp): near upright the force accelerates the cart alone at first "
                             "(the pole is not dragged sideways yet); the denominator mc + mp sin^2 theta is mc")
    want_A = np.array([[0, 0, 1, 0], [0, 0, 0, 1], [0, 3.018462, 0, 0], [0, 18.326374, 0, 0]])
    want_B = np.array([[0.0], [0.0], [0.769231], [1.098901]])
    assert np.allclose(A, want_A, atol=1e-5), (
        f"mc = 1.3, mp = 0.4, l = 0.7: A_c should be\n{want_A.round(4)}\ngot\n{A.round(4)}")
    assert np.allclose(B, want_B, atol=1e-5), (
        f"mc = 1.3, mp = 0.4, l = 0.7: B_c should be {want_B.ravel().round(4)}, got {B.ravel().round(4)}")
    for (A, B), (mc, mp, l, g) in zip(others, [(1.0, 0.1, 0.5, 9.81), (0.5, 2.0, 1.2, 3.7), (2.0, 0.05, 0.3, 9.81)]):
        params = CartPoleParams(mc=mc, mp=mp, l=l, g=g)
        A_fd = np.stack([(cartpole_dynamics(d, 0.0, params) - cartpole_dynamics(-d, 0.0, params)) / 2e-6
                         for d in 1e-6 * np.eye(4)], axis=1)
        B_fd = (cartpole_dynamics(np.zeros(4), 1e-6, params) - cartpole_dynamics(np.zeros(4), -1e-6, params)) / 2e-6
        B_fd = B_fd[:, None]
        assert np.allclose(A, A_fd, atol=1e-6) and np.allclose(B, B_fd, atol=1e-6), (
            f"mc = {mc}, mp = {mp}, l = {l}, g = {g}: your Jacobians differ from the finite differences "
            f"(A[2:, 1] = {np.asarray(A)[2:, 1].round(4)} against {A_fd[2:, 1].round(4)}, "
            f"B = {np.asarray(B).ravel().round(4)} against {B_fd.ravel().round(4)})")
""",
    [r"""Only the last two rows are interesting: $\ddot p$ and $\ddot\theta$. In
$\ddot p = (u + m_p \sin\theta\,(g\cos\theta - l\dot\theta^2)) / (m_c + m_p\sin^2\theta)$, which pieces survive
when $\theta$, $\dot\theta$ and $u$ are all small? Then put the linear $\ddot p$ into $\ddot\theta$.""",
     r"""To first order $\ddot p \approx (u + m_p g\,\theta)/m_c$ ($\dot\theta^2$ and $\sin^2\theta$ are second order),
and $\ddot\theta = (\cos\theta\,\ddot p + g\sin\theta)/l \approx (\ddot p + g\theta)/l$. Substitute and collect the
coefficients of $\theta$ and of $u$."""],
    r"""
def cartpole_upright_jacobians(params=CartPoleParams()):
    mc, mp, l, g = params.mc, params.mp, params.l, params.g
    A = np.zeros((4, 4))
    A[0, 2] = A[1, 3] = 1.0                            # p_dot and theta_dot are state variables
    A[2, 1] = mp * g / mc                              # p_ddot ~ (u + mp g theta) / mc
    A[3, 1] = g * (mc + mp) / (mc * l)                 # theta_ddot ~ (p_ddot + g theta) / l: the cart's reaction adds
    B = np.array([[0.0], [0.0], [1 / mc], [1 / (mc * l)]])
    return A, B
""", "cartpole_upright_jacobians")

# ------------------------------------------------------------------------------------------------------ P8.2
CELLS += practice_cells("P8.2", "A Riccati recursion with a cross term", 2, "debug",
    r"""
iLQR's backward pass is a Riccati recursion over **time-varying** dynamics $A_t, B_t$ (8.6), and when the cost is
the expansion of a general cost along a trajectory, its weights change with time too and couple state and
control: the stage cost is $\tfrac12\,(x^\top Q_t x + 2\,x^\top N_t u + u^\top R_t u)$. A colleague wrote such a
time-varying LQR, building the gains in a list as the recursion runs backwards, to test it on linear systems
first. Its first gains look like the last ones, and its cost-to-go does not predict the cost. Two bugs. Delete the
first line, run the tests, find and fix both.

* **Receives** `As` (N, n, n) and `Bs` (N, n, m), the dynamics $x_{t+1} = A_t x_t + B_t u_t$ for $t = 0 \dots N-1$;
  the stage weights `Qs` (N, n, n), `Rs` (N, m, m) and `Ns` (N, n, m); the final weight `Qf` (n, n), with the final
  cost $\tfrac12 x_N^\top Q_f x_N$.
* **Returns** `(K, P)`: the gains `K` (N, m, n) of $u_t = -K_t x_t$, in time order, and the cost-to-go matrices
  `P` (N + 1, n, n), $V_t(x) = \tfrac12 x^\top P_t x$, with $P_N = Q_f$.
""",
    r"""
def tv_lqr(As, Bs, Qs, Rs, Ns, Qf):
    raise NotImplementedError("delete this line, run the tests, then find and fix the two bugs below")
    gains, P = [], [np.array(Qf, dtype=float)]
    for A, B, Q, R, N in zip(As[::-1], Bs[::-1], Qs[::-1], Rs[::-1], Ns[::-1]):   # backwards in time
        S = R + B.T @ P[-1] @ B
        K = np.linalg.solve(S, B.T @ P[-1] @ A + N.T)              # the minimising u = -K x of the bracket
        gains.append(K)
        P.append(Q + A.T @ P[-1] @ A - A.T @ P[-1] @ B @ K)        # the cost-to-go one step earlier
    return np.array(gains), np.array(P[::-1])
""",
    r"""
def _tests(fn):
    rng = np.random.default_rng(0)

    def problem(N, n=3, m=2):                          # random dynamics and positive definite stage weights
        As = np.eye(n) + 0.1 * rng.normal(size=(N, n, n))
        Bs = 0.3 * rng.normal(size=(N, n, m))
        G = rng.normal(size=(N, n + m, n + m))
        W = G @ G.transpose(0, 2, 1) / (n + m) + 0.3 * np.eye(n + m)        # [[Q, N], [N^T, R]] > 0 at every step
        return As, Bs, W[:, :n, :n], W[:, n:, n:], W[:, :n, n:], np.diag([5.0, 3.0, 4.0][:n])

    def cost(As, Bs, Qs, Rs, Ns, Qf, x0, U):           # the true cost of the controls U from x0
        x, J = x0, 0.0
        for A, B, Q, R, N, u in zip(As, Bs, Qs, Rs, Ns, U):
            J += 0.5 * (x @ Q @ x + 2 * x @ N @ u + u @ R @ u)
            x = A @ x + B @ u
        return J + 0.5 * x @ Qf @ x

    def run_policy(As, Bs, K, x0):                     # u_t = -K_t x_t, from x0
        U, x = [], x0
        for A, B, Kt in zip(As, Bs, K):
            U.append(-Kt @ x)
            x = A @ x + B @ U[-1]
        return U

    def run(*problem):
        out = fn(*problem)
        assert out is not None and len(out) == 2, "return (K, P)"
        K, P = (np.asarray(a, dtype=float) for a in out)
        N, n, m = len(problem[0]), problem[0].shape[1], problem[1].shape[2]
        assert K.shape == (N, m, n) and P.shape == (N + 1, n, n), (
            f"K must be ({N}, {m}, {n}) and P ({N + 1}, {n}, {n}); got {K.shape} and {P.shape}")
        return K, P

    prob = problem(30)
    K, P = run(*prob)
    assert np.allclose(P[-1], prob[-1]), "P[N] is the final weight Qf"
    x0 = rng.normal(size=3)
    J = cost(*prob, x0, run_policy(prob[0], prob[1], K, x0))
    J_reversed = cost(*prob, x0, run_policy(prob[0], prob[1], K[::-1], x0))
    if J_reversed < J - 1e-9 and np.isclose(0.5 * x0 @ P[0] @ x0, J_reversed, rtol=1e-8):
        raise AssertionError("K is in reverse time order: K[0] is the gain of the last step (the list was filled as "
                             "the recursion ran backwards, and only P was turned round)")
    for trial in range(5):
        x0 = rng.normal(size=3)
        U = run_policy(prob[0], prob[1], K, x0)
        J = cost(*prob, x0, U)
        assert np.isclose(0.5 * x0 @ P[0] @ x0, J, rtol=1e-8), (
            f"1/2 x0^T P[0] x0 = {0.5 * x0 @ P[0] @ x0:.5f}, but running u = -K x from x0 costs {J:.5f}: P is not the "
            "cost-to-go. Put u = -K x back into the bracket of Bellman's equation, the cross term 2 x^T N u "
            "included, and compare with the P line")
        for _ in range(10):                                                # no nearby plan is cheaper
            V = np.array(U) + 0.05 * rng.normal(size=np.shape(U))
            assert cost(*prob, x0, V) >= J - 1e-12, "a slightly different control sequence costs less: not optimal"
    prob = problem(1)                                                      # one step only: one gain, from Qf
    K, P = run(*prob)
    x0 = rng.normal(size=3)
    assert np.isclose(0.5 * x0 @ P[0] @ x0, cost(*prob, x0, [-K[0] @ x0])), "N = 1: P[0] is not the cost-to-go"
""",
    [r"""Delete the first line. For the first failure, write down which step's gain `gains[0]` holds after the loop,
and compare what is done to `gains` and to `P` at the `return`. For the second, redo 8.2's step "put $u = -Kx$ back
into the bracket" with the cross term, and compare with the line that appends to `P`.""",
     r"""Bug 1: the loop runs from $t = N - 1$ down to 0, so `gains` is filled last step first; `P` is turned round
at the end, the gains are not: return `np.array(gains[::-1])`. Bug 2: with the cross term the minimised bracket is
$Q + A^\top P A - (A^\top P B + N)\,K$; the $N$ is missing from the `P` line (the gain line has its $N^\top$)."""],
    r"""
def tv_lqr(As, Bs, Qs, Rs, Ns, Qf):
    gains, P = [], [np.array(Qf, dtype=float)]
    for A, B, Q, R, N in zip(As[::-1], Bs[::-1], Qs[::-1], Rs[::-1], Ns[::-1]):   # backwards in time
        S = R + B.T @ P[-1] @ B
        K = np.linalg.solve(S, B.T @ P[-1] @ A + N.T)              # the minimising u = -K x of the bracket
        gains.append(K)
        P.append(Q + A.T @ P[-1] @ A - (A.T @ P[-1] @ B + N) @ K)  # bug 2: the cross term belongs here too
    return np.array(gains[::-1]), np.array(P[::-1])                # bug 1: the gains were built backwards as well
""", "tv_lqr")

# ------------------------------------------------------------------------------------------------------ P8.3
CELLS += practice_cells("P8.3", "LQR as one big least-squares problem", 2, "implement",
    r"""
Bellman and Riccati are one way to solve the finite-horizon LQR problem. Here is another, which an ML person may
find more natural: the whole trajectory is a **linear function of the stacked controls**, so the cost is a
quadratic in them, and its minimum is the solution of one linear system. No backward pass, no value function.

Write `batch_lqr(A, B, Q, R, Qf, x0, N)`.

* **Receives** the dynamics `A` (n, n), `B` (n, m), the weights `Q`, `R`, `Qf`, the initial state `x0` (n) and the
  horizon `N` (steps).
* **Returns** `(U, H)`: the optimal controls `U`, shape `(N, m)`, for the cost
  $\sum_{t=0}^{N-1} \tfrac12 (x_t^\top Q x_t + u_t^\top R u_t) + \tfrac12 x_N^\top Q_f x_N$ (the cost of $x_0$ is a
  constant, so it does not matter), and the **Hessian** `H` of that cost with respect to the stacked controls
  $(u_0, u_1, \dots, u_{N-1})$, shape `(N m, N m)`: the matrix of the one linear system.

Write $x_{t} = A^t x_0 + \sum_{j<t} A^{t-1-j} B u_j$ for $t = 1 \dots N$, stack those into $X = S_x x_0 + S_u U$,
and set the gradient of the cost with respect to $U$ to zero. `lqr_finite` and `lqr_infinite` are switched off
(here and inside `r101`) while the tests call your function; they compare with the controls of the Riccati
solution, and check `H` against the cost itself: at the optimum the gradient vanishes, so a change $\delta U$ of the
controls raises the cost by exactly $\tfrac12\,\delta U^\top H\,\delta U$.
""",
    r"""
def batch_lqr(A, B, Q, R, Qf, x0, N):
    # YOUR CODE HERE: build S_x and S_u, the stacked weights, and solve one linear system; return (U, H)
    raise NotImplementedError
""",
    r"""
def _tests(fn):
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

    def riccati_controls(A, B, Q, R, Qf, x0, N):        # the judge: the gains of lqr_finite, rolled out
        K, _ = lqr_finite(A, B, Q, R, Qf, N)
        x, U = np.asarray(x0, dtype=float), []
        for t in range(N):
            U.append(-K[t] @ x)
            x = A @ x + B @ U[-1]
        return np.array(U)

    def cost(A, B, Q, R, Qf, x0, U):                   # the true cost of the controls U from x0
        x, J = np.asarray(x0, dtype=float), 0.0
        for u in U:
            J += 0.5 * (x @ Q @ x + u @ R @ u)
            x = A @ x + B @ u
        return J + 0.5 * x @ Qf @ x

    dt = 0.02
    A, B = np.array([[1.0, dt], [0.0, 1.0]]), np.array([[0.5 * dt**2], [dt]])          # 8.2's cart without a pole
    Q, R, Qf = np.diag([1.0, 0.0]), np.array([[0.1]]), np.diag([50.0, 5.0])
    rng = np.random.default_rng(0)
    cases = [(A, B, Q, R, Qf, np.array([1.0, 0.0]), 60)]
    n, m = 3, 2                                                          # a random 3-state, 2-input system
    A3, B3 = np.eye(n) + 0.1 * rng.normal(size=(n, n)), 0.3 * rng.normal(size=(n, m))
    Q3, R3, Qf3 = np.diag([1.0, 2.0, 0.5]), np.diag([0.3, 0.1]), np.diag([4.0, 1.0, 2.0])
    cases += [(A3, B3, Q3, R3, Qf3, rng.normal(size=n), 25), (A3, B3, Q3, R3, Qf3, rng.normal(size=n), 1)]
    for i, (A, B, Q, R, Qf, x0, N) in enumerate(cases):
        out = switched_off(lambda: fn(A, B, Q, R, Qf, x0, N), ["lqr_finite", "lqr_infinite"],
                           "lqr_finite and lqr_infinite are switched off in this task: build the stacked problem")
        assert out is not None and len(out) == 2, "return (U, H)"
        U, H = (np.asarray(a, dtype=float) for a in out)
        m = B.shape[1]
        assert U.shape == (N, m), f"case {i}: return U of shape ({N}, {m}), got {U.shape}"
        assert H.shape == (N * m, N * m), f"case {i}: return H of shape ({N * m}, {N * m}), got {H.shape}"
        want = riccati_controls(A, B, Q, R, Qf, x0, N)
        if not np.allclose(U, want, atol=1e-8):
            if np.allclose(U, riccati_controls(A, B, Q, R, Q, x0, N), atol=1e-8):
                raise AssertionError(f"case {i}: the last state is weighted with Q; it carries the final weight Qf")
            raise AssertionError(f"case {i} (N = {N}): your first controls {U[:3].ravel().round(5)} differ from the "
                                 f"Riccati solution's {want[:3].ravel().round(5)}. Check which controls each x_t "
                                 "depends on (x_t depends on u_0 ... u_{t-1}) and the stacked weights")
        assert np.allclose(H, H.T), f"case {i}: a Hessian is symmetric"
        J = cost(A, B, Q, R, Qf, x0, want)
        for _ in range(3):                                         # the cost rises by 1/2 dU^T H dU, exactly
            dU = rng.normal(size=(N, m))
            rise, said = cost(A, B, Q, R, Qf, x0, want + dU) - J, 0.5 * dU.ravel() @ H @ dU.ravel()
            assert np.isclose(rise, said, rtol=1e-6, atol=1e-9), (
                f"case {i}: a change dU of the optimal controls raises the cost by {rise:.6f}; 1/2 dU^T H dU says "
                f"{said:.6f}. H is the Hessian in the stacked controls (u_0 first, m entries each): S_u^T Qbar S_u "
                "plus the controls' own weight")
""",
    [r"""Stack the states $x_1, \dots, x_N$ into one vector $X$ of length $Nn$ and the controls into $U$ of length
$Nm$. Then $X = S_x x_0 + S_u U$, where block row $t$ of $S_u$ (for $x_{t+1}$) holds $A^{t-j}B$ in block column
$j \le t$ and zeros after it. The cost is then $\tfrac12 X^\top \bar Q X + \tfrac12 U^\top \bar R U$ plus a
constant, with block-diagonal weights.""",
     r"""$\bar Q$ is block-diagonal with $Q$ for $x_1 \dots x_{N-1}$ and $Q_f$ for $x_N$; $\bar R$ is block-diagonal
with $R$ (`np.kron(np.eye(N), R)`). The gradient is $S_u^\top \bar Q (S_x x_0 + S_u U) + \bar R U$, zero at
$U = -(S_u^\top \bar Q S_u + \bar R)^{-1} S_u^\top \bar Q S_x x_0$.""",
     r"""Build `Su = np.zeros((N * n, N * m))` with `Su[t*n:(t+1)*n, j*m:(j+1)*m] = matrix_power(A, t - j) @ B` for
`j <= t`, and `Sx` with block row `t` equal to `matrix_power(A, t + 1)`. Solve with `np.linalg.solve` and
`reshape(N, m)`; the Hessian is the matrix you solved with, `Su.T @ Qbar @ Su + Rbar`."""],
    r"""
def batch_lqr(A, B, Q, R, Qf, x0, N):
    n, m = B.shape
    power = lambda k: np.linalg.matrix_power(A, k)
    Sx = np.vstack([power(t + 1) for t in range(N)])                     # block row t: x_{t+1} from x0
    Su = np.zeros((N * n, N * m))
    for t in range(N):
        for j in range(t + 1):                                           # x_{t+1} depends on u_0 ... u_t
            Su[t * n:(t + 1) * n, j * m:(j + 1) * m] = power(t - j) @ B
    Qbar = np.kron(np.eye(N), Q)
    Qbar[-n:, -n:] = Qf                                                  # the last state carries the final weight
    Rbar = np.kron(np.eye(N), R)
    # the cost is a quadratic in U: set its gradient Su^T Qbar (Sx x0 + Su U) + Rbar U to zero
    H = Su.T @ Qbar @ Su + Rbar
    U = np.linalg.solve(H, -Su.T @ Qbar @ Sx @ np.asarray(x0, dtype=float))
    return U.reshape(N, m), H
""", "batch_lqr")

# ------------------------------------------------------------------------------------------------------ P8.4
CELLS += practice_cells("P8.4", "The steady gain in closed form, and its two limits", 2, "derive and verify",
    r"""
In 8.2 the scalar recursion $k = \frac{a b p}{r + b^2 p}$, $p_\text{prev} = q + a p (a - b k)$ ran backwards until
$p$ stopped changing. Solve for that fixed point on paper instead: it is a root of a quadratic.

Write `scalar_lqr(a, b, q, r)`.

* **Receives** the scalar system $x_{t+1} = a x_t + b u_t$ ($b \ne 0$) and the weights $q > 0$, $r > 0$.
* **Returns** `(k, p)`: the steady gain of $u = -kx$ and the steady cost-to-go curvature, $V(x) = \tfrac12 p x^2$.

No iteration of the recursion and no Riccati solver: the tests time your function, once on a system whose recursion
needs millions of steps to settle and then over a thousand calls, and switch off scipy's Riccati solvers. Then let
the formula tell you two things the recursion hides, and check them: when force is almost free ($r \to 0$), where
does $a - b k$ go? And when force is very dear ($r \to \infty$), what is the cheapest way to keep an *unstable*
system ($|a| > 1$) from running away, and where does $a - bk$ go? The tests check both limits.
""",
    r"""
def scalar_lqr(a, b, q, r):
    # YOUR CODE HERE: the fixed point of the recursion, from a formula
    raise NotImplementedError
""",
    r"""
def _tests(fn):
    import sys, time
    try:
        import scipy.linalg                            # loaded now, so that its Riccati solvers can be switched off
    except ImportError:
        pass

    def without_solvers(thunk):                        # thunk() with scipy's Riccati solvers refused
        def refuse(*args, **kwargs):
            raise AssertionError("scipy's Riccati solvers are switched off in this task: solve the quadratic you "
                                 "derive")
        names = ["solve_discrete_are", "solve_continuous_are"]
        saved = [(vars(m), n, getattr(m, n)) for k, m in list(sys.modules.items())
                 if m is not None and k.split(".")[0] == "scipy" for n in names if hasattr(m, n)]
        for d, n, _ in saved:
            d[n] = refuse
        try:
            return thunk()
        finally:
            for d, n, f in reversed(saved):
                d[n] = f

    def call(*args):
        out = without_solvers(lambda: fn(*args))
        assert out is not None and len(out) == 2, "return (k, p)"
        return float(out[0]), float(out[1])

    k, p = call(1.05, 0.1, 1.0, 0.1)
    if p < 0:
        raise AssertionError("p < 0: that is the other root of the quadratic. The cost-to-go 1/2 p x^2 is a cost, "
                             "never negative: take the positive root")
    assert np.isclose(k, 3.174205, rtol=1e-6), f"8.1's system (a = 1.05, b = 0.1, q = 1, r = 0.1): k is 3.1742, got {k}"
    for a, b, q, r in [(1.05, 0.1, 1.0, 0.1), (0.9, 0.5, 2.0, 3.0), (-1.3, 0.7, 0.5, 2.0), (1.2, -1.0, 1.0, 10.0)]:
        k, p = call(a, b, q, r)
        assert p > 0, f"(a, b, q, r) = {(a, b, q, r)}: p must be positive, got {p}"
        assert np.isclose(k, a * b * p / (r + b * b * p), rtol=1e-9), f"{(a, b, q, r)}: k is not the gain that p gives"
        assert np.isclose(p, q + a * p * (a - b * k), rtol=1e-9), (
            f"{(a, b, q, r)}: p = {p:.6f} is not a fixed point of the recursion (one more step gives "
            f"{q + a * p * (a - b * k):.6f})")
    start = time.perf_counter()
    k, p = call(1.0, 1e-3, 1.0, 1e6)                    # a pole at 1 - 1e-6: the recursion would crawl
    spent = time.perf_counter() - start
    assert spent < 0.05, (
        f"that took {1000 * spent:.0f} ms: no loop, a formula (the recursion needs millions of steps here)")
    start = time.perf_counter()
    without_solvers(lambda: [fn(1.05, 0.1, 1.0, 0.1) for _ in range(1000)])
    spent = time.perf_counter() - start
    assert spent < 0.2, (
        f"1000 calls took {1000 * spent:.0f} ms: the root of the quadratic you derive takes microseconds; a general "
        "Riccati solver is not the derivation this task asks for")
    assert np.isclose(k, 1e-3, rtol=1e-3) and np.isclose(p, q + p * (1.0 - 1e-3 * k), rtol=1e-6), (
        f"a = 1, b = 1e-3, q = 1, r = 1e6: got k = {k}, p = {p}")
    for a, b in [(1.05, 0.1), (0.9, 0.5), (1.6, -0.4)]:                   # force almost free
        k, _ = call(a, b, 1.0, 1e-9)
        assert abs(a - b * k) < 1e-3, (
            f"a = {a}, b = {b}, r -> 0: the closed loop a - b k = {a - b * k:.4f}; with free force LQR cancels the "
            "state in one step (a - b k -> 0, 'deadbeat')")
    for a, b in [(1.05, 0.1), (1.6, -0.4), (-1.3, 0.7)]:                  # force very dear, unstable system
        k, _ = call(a, b, 1.0, 1e9)
        assert abs((a - b * k) - 1 / a) < 1e-3, (
            f"a = {a}, r -> infinity: the closed loop a - b k = {a - b * k:.4f}. The cheapest way to stop an unstable "
            "mode mirrors it inside the unit circle: a - b k -> 1 / a")
    k, _ = call(0.8, 0.5, 1.0, 1e9)
    assert abs(k) < 1e-6, f"a = 0.8 is stable on its own: with very dear force the best gain goes to 0, got {k}"
""",
    [r"""At the fixed point $p_\text{prev} = p$. Put $k$ into the second equation: $p = q + a^2 p - \frac{a^2 b^2
p^2}{r + b^2 p}$. Multiply out by $r + b^2 p$ and you have a quadratic in $p$. Which of its roots is a cost?""",
     r"""$b^2 p^2 + (r - a^2 r - q b^2)\,p - q r = 0$. Its constant term $-qr$ is negative, so the roots have opposite
signs and the positive one is the cost-to-go: $p = \frac{-c + \sqrt{c^2 + 4 b^2 q r}}{2b^2}$ with
$c = r - a^2 r - q b^2$. Then $k = \frac{a b p}{r + b^2 p}$.""",
     r"""For the limits, take $r \to 0$ in $k$ ($p \to q$ stays finite, so $k \to a/b$) and, for $|a| > 1$,
$r \to \infty$: $p$ grows like $r(a^2 - 1)/b^2$, and $a - bk = \frac{a r}{r + b^2 p} \to \frac{a}{a^2} = \frac1a$.
If the formula loses digits when $c \gg 4b^2qr$, write the same root as $p = \frac{2qr}{c + \sqrt{c^2 + 4b^2qr}}$."""],
    r"""
def scalar_lqr(a, b, q, r):
    c = r - a * a * r - q * b * b                          # the fixed point solves b^2 p^2 + c p - q r = 0
    p = 2 * q * r / (c + np.sqrt(c * c + 4 * b * b * q * r))   # its positive root, written without cancellation
    k = a * b * p / (r + b * b * p)
    return k, p
""", "scalar_lqr")

# ------------------------------------------------------------------------------------------------------ P8.5
CELLS += practice_cells("P8.5", "LQR by policy iteration", 3, "implement",
    r"""
Section 8.2 said that `lqr_infinite` is **value iteration**: one Bellman backup after another until $P$ stops
changing. You know the other classic from RL, **policy iteration**: evaluate the current policy exactly, then
improve it greedily, repeat. For LQR both steps are exact, and the method (Hewer's algorithm) converges in a handful
of iterations where value iteration takes hundreds.

Write `lqr_policy_iteration(A, B, Q, R, K0, iters)`.

* **Receives** the discrete dynamics `A` (n, n), `B` (n, m), the weights `Q`, `R`, a **stabilising** first gain
  `K0` (m, n) and the number of improvement steps `iters`.
* **Policy evaluation:** the cost-to-go of the fixed policy $u = -K x$ from $x$, summed over all future steps, is
  $\tfrac12 x^\top P_K x$. Find $P_K$ exactly: it satisfies a linear matrix equation (write Bellman's equation for
  the fixed policy), which you can solve with `np.kron` and `np.linalg.solve`.
* **Policy improvement:** the greedy gain for the cost-to-go $P_K$, the $u$ that minimises 8.2's bracket.
* **Returns** `(Ks, Ps)`: lists of `iters + 1` gains (starting with `K0`) and the `iters + 1` matrices $P$ of those
  gains. Raise `ValueError` if `K0` does not stabilise the system (some eigenvalue of $A - BK_0$ of magnitude 1 or
  more): its cost is infinite.

`lqr_infinite` and `lqr_finite` are switched off during your call (here and inside `r101`). The tests use the
cart-pole of 8.3 and check that every $P$ is the true cost of its gain, that each policy is at least as good as the
one before, and that the gains reach LQR's in a few iterations.
""",
    r"""
def lqr_policy_iteration(A, B, Q, R, K0, iters):
    # YOUR CODE HERE: evaluate, improve, repeat
    raise NotImplementedError
""",
    r"""
def _tests(fn):
    dt = 0.02
    F = discretize(cartpole_dynamics, dt)
    A, B = linearize(lambda x, u: F(x, u[..., 0]), np.zeros(4), np.zeros(1))
    Q, R = np.diag([1.0, 10.0, 0.1, 0.1]), np.array([[0.1]])
    K_lqr, P_lqr = lqr_infinite(A, B, Q, R)
    K0 = lqr_infinite(A, B, np.diag([10.0, 1.0, 1.0, 1.0]), np.array([[5.0]]))[0]   # stabilising, far from optimal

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

    def call(K_start, iters):
        return switched_off(lambda: fn(A, B, Q, R, K_start, iters), ["lqr_infinite", "lqr_finite"],
                            "lqr_infinite and lqr_finite are switched off in this task: evaluate and improve the "
                            "policy yourself")

    out = call(K0, 6)
    assert out is not None and len(out) == 2, "return (Ks, Ps)"
    Ks, Ps = [np.asarray(K, dtype=float) for K in out[0]], [np.asarray(P, dtype=float) for P in out[1]]
    assert len(Ks) == 7 and len(Ps) == 7, (
        f"iters = 6: return 7 gains (K0 first) and their 7 P; got {len(Ks)} and {len(Ps)}")
    assert np.allclose(Ks[0], K0), "the first gain in the list is K0 itself"
    rng = np.random.default_rng(0)
    for i, (K, P) in enumerate(zip(Ks, Ps)):
        assert K.shape == (1, 4) and P.shape == (4, 4), (
            f"gain {i}: K is (1, 4) and P is (4, 4); got {K.shape}, {P.shape}")
        x0 = rng.normal(size=4) * [0.2, 0.1, 0.2, 0.2]
        x, cost = x0.copy(), 0.0
        for _ in range(3000):                                              # run u = -K x for 60 s: the true cost
            u = -K @ x
            cost += 0.5 * (x @ Q @ x + u @ R @ u)
            x = A @ x + B @ u
        assert np.isclose(0.5 * x0 @ P @ x0, cost, rtol=1e-6), (
            f"policy {i}: 1/2 x0^T P x0 = {0.5 * x0 @ P @ x0:.6f}, but running u = -K x for ever costs {cost:.6f}. "
            "P must be the whole future cost of this very policy (its effort u^T R u included), not one Bellman backup")
        if i > 0:
            assert np.linalg.eigvalsh(Ps[i - 1] - P).min() > -1e-8, f"policy {i} is worse than policy {i - 1} somewhere"
    assert np.abs(Ks[-1] - K_lqr).max() < 1e-6, (
        f"after 6 improvements the gain is {Ks[-1].round(4)}, LQR's {K_lqr.round(4)}: is the improvement the greedy "
        "gain for the evaluated P?")
    assert np.abs(Ks[4] - K_lqr).max() < 1e-4, (
        "policy iteration should be within 1e-4 of LQR's gain after 4 improvements")
    K_bad = -K0                                                            # pushes the pole over instead of catching it
    try:
        call(K_bad, 3)
    except np.linalg.LinAlgError:
        raise AssertionError("K0 = -(a stabilising gain) made np.linalg fail; check that K0 stabilises the system "
                             "first, and raise ValueError when it does not") from None
    except ValueError:
        pass
    else:
        raise AssertionError("K0 = -(a stabilising gain) makes the pole fall (A - B K0 has an eigenvalue above 1), so "
                             "its cost is infinite and the P you returned for it means nothing: raise ValueError")
""",
    [r"""For a fixed policy there is no min in Bellman's equation: $V(x) = \tfrac12 x^\top Q x + \tfrac12 u^\top R u
+ V(x_\text{next})$ with $u = -Kx$ and $x_\text{next} = (A - BK)x$. With $V = \tfrac12 x^\top P x$ that is a linear
equation for the matrix $P$.""",
     r"""Evaluation: $P = Q + K^\top R K + A_\text{cl}^\top P A_\text{cl}$ with $A_\text{cl} = A - BK$. Write it as
$\text{vec}(P) - (A_\text{cl}^\top \otimes A_\text{cl}^\top)\,\text{vec}(P) = \text{vec}(Q + K^\top R K)$ (true for
NumPy's row-major `reshape`, as the matrix is symmetric). Improvement: $K = (R + B^\top P B)^{-1} B^\top P A$, as in
8.2.""",
     r"""`Acl = A - B @ K`; `n = len(A)`; `P = np.linalg.solve(np.eye(n * n) - np.kron(Acl.T, Acl.T),
(Q + K.T @ R @ K).reshape(-1)).reshape(n, n)`. Check `np.abs(np.linalg.eigvals(A - B @ K0)).max() >= 1` first.
Loop: evaluate the newest gain, append its P, improve, append the new gain; evaluate the last one too."""],
    r"""
def lqr_policy_iteration(A, B, Q, R, K0, iters):
    n = len(A)
    if np.abs(np.linalg.eigvals(A - B @ K0)).max() >= 1:
        raise ValueError("K0 does not stabilise the system: its cost is infinite")

    def evaluate(K):                                   # Bellman's equation for a fixed policy: linear in P
        Acl = A - B @ K
        return np.linalg.solve(np.eye(n * n) - np.kron(Acl.T, Acl.T), (Q + K.T @ R @ K).reshape(-1)).reshape(n, n)

    Ks, Ps = [np.asarray(K0, dtype=float)], [evaluate(K0)]
    for _ in range(iters):
        P = Ps[-1]
        Ks.append(np.linalg.solve(R + B.T @ P @ B, B.T @ P @ A))      # greedy with respect to the exact cost-to-go
        Ps.append(evaluate(Ks[-1]))
    return Ks, Ps
""", "lqr_policy_iteration")

# ------------------------------------------------------------------------------------------------------ P8.6
CELLS += practice_cells("P8.6", "Integral action that does not wind up", 3, "extend",
    r"""
Push the balanced cart-pole with a constant force $d$ (a slope, a wind, a cable) and LQR still balances it, but the
cart parks in the wrong place: at rest the controller must cancel $d$, and $u = -Kx$ can only do that with a
position error, the sag of Part 6. Part 6's cure was an integral term. Give LQR one, the LQR way: the controller
keeps $z(t) = \int_0^t p(s)\,ds$, the **integral of the cart's position** since it was made, and its gain is designed
by LQR for a system whose state includes $z$, charged in the cost by $\tfrac12 q_\text{int} z^2$. The motor gives
at most `u_max`, and an integral that keeps growing while the force is saturated **winds up** (Part 6): a cart-pole
that was held still away from its mark is thrown over when it is let go.

Write `integral_controller(A, B, Q, R, q_int, dt, u_max)`, which returns `controller(x)`.

* **Receives** the linearised cart-pole `A` (4, 4), `B` (4, 1) of 8.3, one step of `dt` seconds (state
  $[p, \theta, \dot p, \dot\theta]$), the weights `Q` (4, 4) and `R` (1, 1), the weight `q_int`, the step `dt` and
  the motor's limit `u_max` (N).
* **Returns** `controller(x)`, which is called once per step of `dt` with the measured state and returns the force
  (N): the steady LQR law on the state and your integral ($z = 0$ when the controller is made). How $z$ evolves from
  step to step, and what the augmented problem is, is yours to work out. **No wind-up**: while the force the law asks
  for is beyond $\pm$`u_max`, $z$ must not change.

The tests run the **nonlinear** cart-pole under your controller, clipping its force to ±`u_max` = 20 N: pushed by
2 N and by -3 N from a small offset for 15 s, the pole must stay up and the cart must come back to $p = 0$ (plain LQR
parks it 0.7 m away for 2 N); called 400 times at a cart held 1 m off its mark, the force it asks for must pass
±`u_max` and from then on stay exactly the same; held still 1 m off its mark for 8 s with your controller running,
then let go with the 2 N push, it must recover in the same way; and with a smaller `q_int` the integral must act
more slowly.
""",
    r"""
def integral_controller(A, B, Q, R, q_int, dt, u_max):
    # YOUR CODE HERE: design the gain, keep the integral in a closure (as make_pid in P6.2), return controller(x)
    raise NotImplementedError
""",
    r"""
def _tests(fn):
    dt, u_max = 0.02, 20.0
    F = discretize(cartpole_dynamics, dt)
    A, B = linearize(lambda x, u: F(x, u[..., 0]), np.zeros(4), np.zeros(1))
    Q, R = np.diag([1.0, 10.0, 0.1, 0.1]), np.array([[0.1]])

    def make(q_int):
        try:
            controller = fn(A.copy(), B.copy(), Q.copy(), R.copy(), q_int, dt, u_max)
        except ValueError as error:
            raise AssertionError(f"no gain came out ({str(error)[:60]}...): the augmented system cannot be "
                                 "stabilised. Is z the integral of p, the first state, and does the force act on "
                                 "it at all?") from None
        assert callable(controller), "integral_controller must return controller(x)"
        return controller

    def force(controller, x):
        u = controller(np.array(x, dtype=float))
        assert u is not None and np.size(u) == 1, "controller(x) returns the force, one number"
        return float(np.asarray(u, dtype=float).ravel()[0])

    def run(controller, push, x0, seconds, hold=0.0):           # the nonlinear cart-pole, the force clipped
        x, xs = np.array(x0, dtype=float), []
        for _ in range(round(hold / dt)):                        # held still: the controller runs, nothing moves
            force(controller, x)
        with np.errstate(all="ignore"):
            for _ in range(round(seconds / dt)):
                u = float(np.clip(force(controller, x), -u_max, u_max))
                x = rk4_step(lambda x, u: cartpole_dynamics(x, u), x, u + push, dt)
                xs.append(x)
        return np.array(xs)

    for push in (2.0, -3.0):                                     # 1. a steady push
        xs = run(make(2.0), push, (0.3, 0.05, 0.0, 0.0), 15.0)
        assert np.all(np.isfinite(xs)) and np.abs(xs[:, 1]).max() < 0.5, (
            f"push {push} N: the pole falls under your controller. Do the augmented model and the controller agree on "
            "how z grows over one step, and is the force the law's -K_a [x, z]?")
        if abs(xs[-1, 0]) > 0.05 and np.abs(xs[-1, 1:]).max() < 1e-3 and np.abs(xs[-50:, 0] - xs[-1, 0]).max() < 1e-3:
            raise AssertionError(f"push {push} N: the cart parks {xs[-1, 0]:.2f} m away, as plain LQR does: the "
                                 "integral does nothing. Is z charged in the cost, and does the controller keep it "
                                 "between calls?")
        assert np.abs(xs[-1]).max() < 1e-3, (
            f"push {push} N: after 15 s the state is {xs[-1].round(4)}; the integral must bring the cart back to p = 0")
    held = make(2.0)                                             # 2. the rule itself: held at 1 m, 400 calls
    u = np.array([force(held, (1.0, 0.0, 0.0, 0.0)) for _ in range(400)])
    first = int(np.argmax(np.abs(u) > u_max)) if np.any(np.abs(u) > u_max) else None
    rule = ("held at 1 m, the integral must grow while the force asked for is within +-u_max and stop the moment it "
            "is not, so that the force then stays exactly the same: ")
    assert first is not None, rule + f"yours asks for {u[0]:.1f} N at first and {u[-1]:.1f} N after 400 calls"
    later = u[first + 1:]
    assert np.all(later == later[0]), (
        rule + f"yours passes {u_max:.0f} N at call {first + 1} ({u[first]:.2f} N) and then still changes, from "
        f"{later.min():.2f} to {later.max():.2f} N")
    xs = run(make(2.0), 2.0, (1.0, 0.0, 0.0, 0.0), 20.0, hold=8.0)   # 3. held 1 m off for 8 s, then let go
    assert np.all(np.isfinite(xs)) and np.abs(xs[:, 1]).max() < 0.7 and np.abs(xs[-1]).max() < 1e-3, (
        "held still 1 m off its mark for 8 s with your controller running, then let go: "
        + ("the pole falls" if not (np.all(np.isfinite(xs)) and np.abs(xs[:, 1]).max() < 0.7) else
           f"after 20 s the state is {xs[-1].round(3)}")
        + ". While it was held, the force asked for went past 20 N and the integral kept growing (wound up); let go, "
        "that stored integral throws the cart. While the force the law asks for is beyond +-u_max, z must not change")
    drift = []                                                   # 4. the weight q_int sets how fast z acts
    for q_int in (2.0, 0.2):
        controller = make(q_int)
        u = [force(controller, (0.05, 0.0, 0.0, 0.0)) for _ in range(50)]
        drift.append(abs(u[-1] - u[0]))
    assert drift[0] > 1e-3, (
        "at a constant offset of 5 cm the force does not change over 50 calls: where is the integral?")
    assert drift[1] < drift[0], (
        f"at a constant offset the force drifts by {drift[1]:.3f} N in 50 calls with q_int = 0.2 and by "
        f"{drift[0]:.3f} N with q_int = 2: a smaller weight on z must give a weaker integral")
""",
    [r"""Two parts. The design: $z$ is a fifth state, so the model needs a fifth row (in one step of $dt$, how does $z$
change, and does the force enter it?), and LQR must see a reason to drive $z$ to 0. The controller: a closure, as
`make_pid` was in P6.2, that keeps $z$ between calls and decides when not to integrate.""",
     r"""$A_a = \begin{pmatrix} A & 0 \\ dt\, e_1^\top & 1 \end{pmatrix}$ with $e_1 = (1, 0, 0, 0)$,
$B_a = \begin{pmatrix} B \\ 0 \end{pmatrix}$, $Q_a = \text{diag}(Q, q_\text{int})$; the steady gain is what 8.3
computed for the plain cart-pole (`lqr_infinite`). The controller computes $u = -K_a\,[x, z]$, then advances $z$ by
$dt\,p$, unless $|u| >$ `u_max`, when $z$ stays as it is (conditional integration, as in P6.2).""",
     r"""`A_a = np.zeros((5, 5)); A_a[:4, :4] = A; A_a[4, 0], A_a[4, 4] = dt, 1.0`;
`B_a = np.vstack([B, np.zeros((1, 1))])`; `Q_a = np.zeros((5, 5)); Q_a[:4, :4] = Q; Q_a[4, 4] = q_int`;
`K_a = lqr_infinite(A_a, B_a, Q_a, R)[0]`. Inside: `nonlocal z`, `u = float(-(K_a @ np.append(x, z))[0])`,
`if abs(u) <= u_max: z += dt * x[0]`, `return u`."""],
    r"""
def integral_controller(A, B, Q, R, q_int, dt, u_max):
    n = len(A)
    A_a = np.zeros((n + 1, n + 1))
    A_a[:n, :n] = A                                    # the cart-pole itself; z does not move it
    A_a[n, 0], A_a[n, n] = dt, 1.0                     # z grows by dt p in a step: the integral of the cart's position
    B_a = np.vstack([B, np.zeros((1, B.shape[1]))])
    Q_a = np.zeros((n + 1, n + 1))
    Q_a[:n, :n], Q_a[n, n] = Q, q_int                  # charging for z is what makes LQR use it
    K_a = lqr_infinite(A_a, B_a, Q_a, R)[0]
    z = 0.0

    def controller(x):
        nonlocal z
        u = float(-(K_a @ np.append(x, z))[0])
        if abs(u) <= u_max:                            # no wind-up: the integral waits while the motor is saturated
            z += dt * x[0]
        return u

    return controller
""", "integral_controller")
