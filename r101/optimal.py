"""Optimal control in plain NumPy: LQR, iLQR, and sampling-based MPC (random shooting, CEM, MPPI).

Conventions. A discrete-time system is a step function F(x, u) -> x_next. States x have shape (n,) and controls
u always carry a trailing axis of size m, even when m = 1: u has shape (m,), a control sequence U has shape (N, m)
and a batch of K sequences (K, N, m). Unpacking u for the underlying dynamics is the step function's job, e.g. for
the cart-pole, whose force is a scalar:  F1 = lambda x, u: F(x, u[..., 0]).

The samplers (random shooting, CEM, MPPI) call a batched step F_batch(X (K, n), U (K, m)) -> (K, n) once per time
step, and a batched cost(X (K, N+1, n), U (K, N, m)) -> (K,). Their noise level sigma is a scalar or an (m,) array,
and its size sets m. Randomness comes only from the rng argument (np.random.default_rng(seed)).

Feedback signs. The LQR functions return gains for u = -K x. ilqr returns (X, U, info) with info["costs"] (the
initial rollout's cost, then one entry per accepted iteration), info["X_history"] (the matching trajectories),
info["converged"] and info["K"] (N, m, n), the time-varying gains of the iLQR sign convention:
u_t = U[t] + K[t] (x_t - X[t]), with a plus sign, so near the goal info["K"][t] is about minus the LQR gain.

Control limits. ilqr's u_limit clips the controls in the forward pass. That is a simple and common device, not a
box-constrained solver: when the limits are active for long stretches, ilqr may stop short of the constrained
optimum, and it then reports info["converged"] = False rather than claiming an optimum.
"""
# ---------------------------------------------------------------------------------------------------------------
# The cost.  J = Σₜ ½ eₜᵀ Q eₜ + ½ uₜᵀ R uₜ  +  ½ e_Nᵀ Qf e_N   with eₜ = xₜ - x_goal, angles wrapped to [-π, π).
#
# LQR (linear dynamics x' = A x + B u). The cost-to-go from step t is quadratic, Vₜ(x) = ½ xᵀ Pₜ x, so the
# Bellman equation   Vₜ(x) = min_u ½ xᵀQx + ½ uᵀRu + Vₜ₊₁(A x + B u)   is a quadratic in u, minimised by
#   u = -K x,    K = (R + Bᵀ P B)⁻¹ Bᵀ P A                            (P = Pₜ₊₁)
# and substituting u back gives the Riccati recursion, run backwards in time from P_N = Qf:
#   Pₜ = Q + Aᵀ P (A - B K)
# Over an infinite horizon P stops changing; it converges when every unstable mode of A can be controlled.
#
# iLQR (nonlinear F). Around a nominal trajectory (X, U), write x = xₜ + δx, u = uₜ + δu and expand to second
# order. With the value function's gradient V_x and Hessian V_xx at step t+1, and A, B the Jacobians of F:
#   Q_x  = Q eₜ + Aᵀ V_x        Q_u  = R uₜ + Bᵀ V_x
#   Q_xx = Q + Aᵀ V_xx A        Q_uu = R + Bᵀ V_xx B        Q_ux = Bᵀ V_xx A
# Minimising over δu gives δu = k + K δx with k = -Q_uu⁻¹ Q_u and K = -Q_uu⁻¹ Q_ux, and substituting back gives
#   V_x  = Q_x  + Kᵀ Q_uu k + Kᵀ Q_u  + Q_uxᵀ k
#   V_xx = Q_xx + Kᵀ Q_uu K + Kᵀ Q_ux + Q_uxᵀ K
# starting from V_x = Qf e_N, V_xx = Qf. The backward pass adds reg·I to Q_uu (a smaller, safer step); the
# forward pass applies u = uₜ + α k + K (x - xₜ) on the real F and halves α until the cost goes down.
# Stopping. A small decrease of the cost does not show that U is an optimum: regularisation, the line search and
# control clipping can each make a step small with much left to gain. The gradient of the true cost does. The
# adjoint λₜ = dJ/dxₜ gives gₜ = dJ/duₜ backwards in time,
#   λ_N = Qf e_N,    gₜ = R uₜ + Bᵀ λₜ₊₁,    λₜ = Q eₜ + Aᵀ λₜ₊₁,
# and since the curvature of the iLQR model (the Gauss-Newton model of J) in each uₜ is at least R, no step of
# the model gains more than ½ Σₜ gₜᵀ R⁻¹ gₜ, leaving out the components that push a control held at its limit
# further out. iLQR reports converged only when this bound is at most 10 tol·J, and it checks whenever a step
# lowers the cost by less than tol·J or no step size lowers it at all. A failed line search raises reg, and past
# reg = 1e10 iLQR gives up. With limits active for long stretches clipped iLQR may never pass the test: converged
# then stays False (it clips in the forward pass; it is not a box-constrained solver).
#
# MPPI. Sample K perturbed control sequences Uₖ = U + εₖ, roll them out, and average the perturbations with
# weights wₖ ∝ exp(-(Jₖ - min J) / λ): the temperature λ moves from "take the best sample" (λ → 0) to "plain
# average" (λ → ∞).
# ---------------------------------------------------------------------------------------------------------------
import numpy as np

from r101.dynamics import rk4_step
from r101.geometry import wrap_angle

__all__ = ["discretize", "linearize", "lqr_infinite", "lqr_finite", "rollout", "state_error", "quadratic_cost",
           "linearize_trajectory", "ilqr_backward", "ilqr_forward", "cost_gradient", "ilqr_gain_bound", "ilqr",
           "random_shooting", "cem", "mppi_weights", "mppi"]


def discretize(f, dt):
    """Step function F(x, u) = x after one RK4 step of xdot = f(x, u) over dt; batched if f is."""
    return lambda x, u: rk4_step(f, x, u, dt)


def linearize(F, x, u, eps=1e-5):
    """Jacobians A = ∂F/∂x (n, n) and B = ∂F/∂u (n, m) at (x, u), by central differences."""
    x, u = np.asarray(x, dtype=float), np.asarray(u, dtype=float)
    # column j: how the next state changes when we nudge x_j (or u_j) by ±eps
    A = np.stack([(F(x + d, u) - F(x - d, u)) / (2 * eps) for d in eps * np.eye(len(x))], axis=1)
    B = np.stack([(F(x, u + d) - F(x, u - d)) / (2 * eps) for d in eps * np.eye(len(u))], axis=1)
    return A, B


def lqr_infinite(A, B, Q, R, tol=1e-10, max_iters=100000):
    """Infinite-horizon LQR: iterate the Riccati recursion to its fixed point; returns (K, P), control u = -K x."""
    if np.any(np.linalg.eigvalsh((R + R.T) / 2) <= 0):
        raise ValueError("R must be positive definite")
    P = Q
    with np.errstate(over="ignore", invalid="ignore"):  # a diverging P may overflow: we detect it below instead
        for _ in range(max_iters):
            K = np.linalg.solve(R + B.T @ P @ B, B.T @ P @ A)  # best gain when the cost-to-go after the step is P
            P_next = Q + A.T @ P @ (A - B @ K)  # Riccati recursion: the cost-to-go one more step from the end
            if not np.all(np.isfinite(P_next)):
                raise ValueError("Riccati iteration did not converge, because the cost-to-go grew without bound: "
                                 "an unstable mode of A cannot be moved by B, so (A, B) is not stabilisable and no "
                                 "gain exists")
            if np.abs(P_next - P).max() <= tol * (1 + np.abs(P).max()):
                return np.linalg.solve(R + B.T @ P_next @ B, B.T @ P_next @ A), P_next  # fixed point reached
            P = P_next
    raise ValueError(f"Riccati iteration did not converge in {max_iters} iterations: P was still changing. Either a "
                     "mode of A with |eigenvalue| = 1 cannot be moved by B (then no gain stabilises it), or the "
                     "iteration is slow and needs a larger max_iters")


def lqr_finite(A, B, Q, R, Qf, N):
    """Finite-horizon LQR over N steps: gains K (N, m, n), u_t = -K[t] x_t, and cost-to-go matrices P (N+1, n, n)."""
    K, P = np.zeros((N, B.shape[1], A.shape[0])), np.zeros((N + 1,) + A.shape)
    P[N] = Qf  # at the last step only the terminal cost is left
    for t in range(N - 1, -1, -1):  # backwards in time
        K[t] = np.linalg.solve(R + B.T @ P[t + 1] @ B, B.T @ P[t + 1] @ A)  # minimise ½uᵀRu + V_{t+1}(Ax + Bu)
        P[t] = Q + A.T @ P[t + 1] @ (A - B @ K[t])  # Riccati recursion
    return K, P


def rollout(F, x0, U):
    """States X (N+1, n) visited from x0 under controls U (N, m); a batch U (K, N, m) gives X (K, N+1, n)."""
    U = np.asarray(U, dtype=float)
    X = [np.broadcast_to(np.asarray(x0, dtype=float), U.shape[:-2] + np.shape(x0))]  # every sample starts at x0
    for t in range(U.shape[-2]):
        X.append(F(X[-1], U[..., t, :]))
    return np.stack(X, axis=-2)


def state_error(X, x_goal, angle_indices=()):
    """Error e = x - x_goal, with the components listed in angle_indices wrapped to [-π, π)."""
    E = np.array(X, dtype=float) - x_goal
    E[..., list(angle_indices)] = wrap_angle(E[..., list(angle_indices)])  # θ and θ + 2π are the same pose
    return E


def quadratic_cost(X, U, Q, R, Qf, x_goal, angle_indices=()):
    """Σ ½eᵀQe + ½uᵀRu + ½e_NᵀQf e_N of one trajectory, or (K,) costs for a batch X (K, N+1, n), U (K, N, m)."""
    E = state_error(X, x_goal, angle_indices)
    running = 0.5 * np.sum((E[..., :-1, :] @ Q) * E[..., :-1, :], axis=(-2, -1))  # state cost at steps 0..N-1
    effort = 0.5 * np.sum((U @ R) * U, axis=(-2, -1))  # control cost
    final = 0.5 * np.sum((E[..., -1, :] @ Qf) * E[..., -1, :], axis=-1)  # terminal cost
    return running + effort + final


def linearize_trajectory(F, X, U, eps=1e-5):
    """Jacobians A (N, n, n) and B (N, n, m) of F at every step (X[t], U[t]) of a trajectory: the central differences
    of `linearize`, with all the nudged states of all N steps sent through F as one batch."""
    X, U = np.asarray(X, dtype=float)[:-1], np.asarray(U, dtype=float)
    (N, n), m = X.shape, U.shape[1]
    # per step, 2(n + m) rows: x nudged by +eps along each state, then by -eps, then u nudged by +eps, then by -eps
    Xs = np.concatenate([X[:, None] + eps * np.eye(n), X[:, None] - eps * np.eye(n),
                         np.repeat(X[:, None], 2 * m, axis=1)], axis=1)
    Us = np.concatenate([np.repeat(U[:, None], 2 * n, axis=1), U[:, None] + eps * np.eye(m),
                         U[:, None] - eps * np.eye(m)], axis=1)
    try:
        Y = np.asarray(F(Xs.reshape(-1, n), Us.reshape(-1, m)), dtype=float).reshape(N, 2 * (n + m), n)
    except (ValueError, TypeError) as error:
        raise ValueError("linearize_trajectory steps every nudged state at once: F must accept a batch of states "
                         "(K, n) and controls (K, m) and return (K, n), as the planners' step functions do (a linear "
                         "model x -> A x + B u is written x @ A.T + u @ B.T)") from error
    A = (Y[:, :n] - Y[:, n:2 * n]).transpose(0, 2, 1) / (2 * eps)  # column j: the change of F along state j
    B = (Y[:, 2 * n:2 * n + m] - Y[:, 2 * n + m:]).transpose(0, 2, 1) / (2 * eps)
    return A, B


def ilqr_backward(A, B, E, U, Q, R, Qf, reg):
    """iLQR backward pass: feedforward k (N, m) and gains K (N, m, n); None if Q_uu + reg·I is not positive definite."""
    N, m = U.shape
    k, K = np.zeros((N, m)), np.zeros((N, m, E.shape[1]))
    V_x, V_xx = Qf @ E[N], Qf  # value function at the end: gradient and Hessian of the terminal cost
    for t in range(N - 1, -1, -1):
        # quadratic model of (cost now + value after the step) in (δx, δu)
        Q_x, Q_u = Q @ E[t] + A[t].T @ V_x, R @ U[t] + B[t].T @ V_x
        Q_xx, Q_uu, Q_ux = Q + A[t].T @ V_xx @ A[t], R + B[t].T @ V_xx @ B[t], B[t].T @ V_xx @ A[t]
        # minimise over δu: δu = k + K δx, with reg·I added to Q_uu for a shorter, safer step
        Q_uu_reg = Q_uu + reg * np.eye(m)
        if np.any(np.linalg.eigvalsh(Q_uu_reg) <= 0):
            return None  # not a minimum: the caller increases reg
        k[t], K[t] = -np.linalg.solve(Q_uu_reg, Q_u), -np.linalg.solve(Q_uu_reg, Q_ux)
        # value function at step t: put δu = k + K δx back into the quadratic model
        V_x = Q_x + K[t].T @ Q_uu @ k[t] + K[t].T @ Q_u + Q_ux.T @ k[t]
        V_xx = Q_xx + K[t].T @ Q_uu @ K[t] + K[t].T @ Q_ux + Q_ux.T @ K[t]
        V_xx = (V_xx + V_xx.T) / 2  # keep it symmetric despite rounding
    return k, K


def ilqr_forward(F, X, U, k, K, alpha, u_limit=None):
    """iLQR forward pass: roll out u = u_nom + alpha k + K (x - x_nom) on the real F, clipped to ±u_limit."""
    X_new, U_new = np.array(X, dtype=float), np.array(U, dtype=float)
    for t in range(len(U)):
        U_new[t] = U[t] + alpha * k[t] + K[t] @ (X_new[t] - X[t])  # feedforward step plus feedback on the deviation
        if u_limit is not None:
            U_new[t] = np.clip(U_new[t], -u_limit, u_limit)
        X_new[t + 1] = F(X_new[t], U_new[t])
    return X_new, U_new


def cost_gradient(A, B, E, U, Q, R, Qf):
    """Gradient g = dJ/dU (N, m) of the quadratic cost along a trajectory with errors E, by the adjoint, backwards."""
    g = np.zeros(np.shape(U))
    lam = Qf @ E[-1]  # λ_N = dJ/dx_N: only the terminal cost sees the last state
    for t in range(len(U) - 1, -1, -1):
        g[t] = R @ U[t] + B[t].T @ lam  # uₜ costs R uₜ directly and moves xₜ₊₁ by Bₜ
        lam = Q @ E[t] + A[t].T @ lam  # xₜ costs Q eₜ directly and moves xₜ₊₁ by Aₜ
    return g


def ilqr_gain_bound(A, B, E, U, Q, R, Qf, u_limit=None):
    """The most the iLQR model could still gain, ½ Σ gᵀ R⁻¹ g with g = dJ/dU; zero at an optimum, whatever reg is."""
    g = cost_gradient(A, B, E, U, Q, R, Qf)
    if u_limit is not None:  # a control held at its limit cannot follow a gradient that pushes it further out
        g[((U >= u_limit) & (g < 0)) | ((U <= -u_limit) & (g > 0))] = 0  # (an exact bound for diagonal R)
    return 0.5 * np.sum(g * np.linalg.solve(R, g.T).T)  # R is the least curvature any control step can see


def ilqr(F, x0, U0, Q, R, Qf, x_goal, angle_indices=(), iters=100, reg=1e-3, tol=1e-6, u_limit=None):
    """Iterative LQR: improve the controls U0 by linearising, a backward pass and a line-searched forward pass."""
    U = np.array(U0, dtype=float) if u_limit is None else np.clip(U0, -u_limit, u_limit)
    X = rollout(F, x0, U)
    J = quadratic_cost(X, U, Q, R, Qf, x_goal, angle_indices)
    info = {"costs": [J], "X_history": [X], "converged": False, "K": np.zeros(U.shape + (len(X[0]),))}
    A, B = linearize_trajectory(F, X, U)  # 1. linearise the dynamics along the current trajectory
    for _ in range(iters):
        if reg > 1e10:
            break  # the quadratic model failed again and again: give up, not converged
        # 2. backward pass: a local controller from the quadratic model of the cost-to-go
        gains = ilqr_backward(A, B, state_error(X, x_goal, angle_indices), U, Q, R, Qf, reg)
        if gains is None:
            reg *= 10
            continue
        k, K = gains
        # 3. forward pass: try the full step, then halve it until the true cost goes down
        accepted = False
        for alpha in 0.5 ** np.arange(10):
            X_new, U_new = ilqr_forward(F, X, U, k, K, alpha, u_limit)
            J_new = quadratic_cost(X_new, U_new, Q, R, Qf, x_goal, angle_indices)
            if J_new < J:
                accepted = True
                break
        small_step = not accepted or J - J_new < tol * abs(J)  # the cost stood still, or nearly
        # 4. after a success move to the new trajectory, linearise there and trust the model more; else trust it less
        if accepted:  # reg stops at 1e-6, so that after many successes a failed step needs few raises to matter
            X, U, J, reg = X_new, U_new, J_new, max(reg / 10, 1e-6)
            info["costs"].append(J)
            info["X_history"].append(X)
            info["K"] = K
            A, B = linearize_trajectory(F, X, U)
        else:
            reg *= 10
        # 5. are we done? Only if the cost stood still and the gradient says there is nothing left to gain
        if small_step:
            gain_bound = ilqr_gain_bound(A, B, state_error(X, x_goal, angle_indices), U, Q, R, Qf, u_limit)
            # the bound overstates what a step can gain (it assumes the least curvature, R): allow it 10 times tol
            if gain_bound <= 10 * tol * abs(J) + 1e-12:  # (+ 1e-12: a cost of exactly 0 is converged too)
                info["converged"], info["K"] = True, K
                break
    return X, U, info  # info["K"]: feedback gains with a plus sign, u = U[t] + K[t] (x - X[t]); LQR uses u = -K x


def random_shooting(F_batch, cost, x0, horizon, n_samples, sigma, rng, u_limit=None):
    """Random shooting: sample control sequences from N(0, sigma²), roll them all out and keep the cheapest."""
    U = sigma * rng.standard_normal((n_samples, horizon, np.size(sigma)))  # 1. guess n_samples plans
    if u_limit is not None:
        U = np.clip(U, -u_limit, u_limit)
    X = rollout(F_batch, x0, U)  # 2. simulate every plan
    costs = cost(X, U)  # 3. score them
    return U[np.argmin(costs)], {"costs": costs, "X": X, "U": U}  # 4. keep the best


def cem(F_batch, cost, x0, horizon, n_samples, n_elite, iters, sigma, rng, u_limit=None):
    """Cross-entropy method: sample plans, refit a diagonal Gaussian to the n_elite cheapest, repeat; best plan seen."""
    mean = np.zeros((horizon, np.size(sigma)))
    std = sigma * np.ones_like(mean)
    U_best, J_best, history = mean, np.inf, []
    for _ in range(iters):
        U = mean + std * rng.standard_normal((n_samples,) + mean.shape)  # 1. sample from the current Gaussian
        if u_limit is not None:
            U = np.clip(U, -u_limit, u_limit)
        costs = cost(rollout(F_batch, x0, U), U)  # 2. simulate and score every plan
        elite = U[np.argsort(costs)[:n_elite]]  # 3. keep the n_elite cheapest
        mean, std = elite.mean(axis=0), elite.std(axis=0)  # 4. refit the Gaussian to them
        if costs.min() < J_best:
            U_best, J_best = U[np.argmin(costs)], costs.min()
        history.append(J_best)
    return U_best, {"costs": history, "mean": mean, "std": std}


def mppi_weights(costs, lam):
    """Soft-min weights exp(-(c - min c) / lam), normalised; non-finite costs get weight 0 (uniform if all are)."""
    c = np.where(np.isfinite(costs), costs, np.inf)  # a NaN or infinite cost counts as infinitely bad
    if np.all(np.isinf(c)):
        return np.full(len(c), 1 / len(c))
    w = np.exp(-(c - c.min()) / lam)  # subtracting the minimum keeps the best weight at exp(0) = 1: no overflow
    return w / w.sum()


def mppi(F_batch, cost, x0, U_nominal, n_samples, sigma, lam, rng, u_limit=None):
    """One MPPI update: perturb the plan U_nominal (N, m), roll out every sample, average the noise by weight."""
    eps = sigma * rng.standard_normal((n_samples,) + U_nominal.shape)  # 1. noise around the plan
    U = U_nominal + eps
    if u_limit is not None:
        U = np.clip(U, -u_limit, u_limit)
        eps = U - U_nominal  # the perturbations actually applied
    X = rollout(F_batch, x0, U)  # 2. simulate all samples together
    costs = cost(X, U)  # 3. score them
    w = mppi_weights(costs, lam)  # 4. low cost, high weight
    return U_nominal + np.tensordot(w, eps, axes=1), {"costs": costs, "weights": w, "X": X, "U": U}
