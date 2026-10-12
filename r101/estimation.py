"""State estimation in plain NumPy: histogram, Kalman, extended Kalman and particle filters."""
# ---------------------------------------------------------------------------------------------------------------
# Notation. mu, P: mean and covariance of the belief. Linear model  x' = A x + B u + w,  z = H x + v,  with process
# noise w ~ N(0, Q) and measurement noise v ~ N(0, R). Innovation y = z - (predicted z), its covariance S, gain K.
# For the unicycle (r101.envs.unicycle) the motion is non-linear: G = ∂f/∂x and V = ∂f/∂u are its Jacobians with
# respect to the state and the input, and the input noise covariance M enters the state as V M Vᵀ.
#
# Unicycle Jacobians. With dtheta = omega dt, s = sin(dtheta/2) / (dtheta/2), chord c = v dt s and h = theta + dtheta/2,
#   f(x, u) = [x + c cos h,  y + c sin h,  theta + dtheta]
#   G = [[1, 0, -c sin h], [0, 1, c cos h], [0, 0, 1]]
#   ∂c/∂v = dt s,   ∂c/∂omega = v dt² ds/d(dtheta),   ∂h/∂omega = dt / 2,
#   ds/d(dtheta) = (cos(dtheta/2) - s) / dtheta, which tends to -dtheta/12 as dtheta -> 0.
# Range-bearing Jacobian. With (dx, dy) = landmark - (x, y), q = dx² + dy², r = √q:
#   H = [[-dx/r, -dy/r, 0], [dy/q, -dx/q, -1]]
# ---------------------------------------------------------------------------------------------------------------
import numpy as np

from r101.envs.unicycle import range_bearing, unicycle_step
from r101.geometry import wrap_angle

__all__ = ["histogram_predict", "histogram_update", "kf_predict", "kf_update", "unicycle_jacobians",
           "range_bearing_jacobian", "ekf_predict", "ekf_update", "pf_predict", "pf_weights", "systematic_resample",
           "effective_sample_size", "pf_estimate", "nees"]


def histogram_predict(belief, kernel):
    """Histogram filter predict: spread the belief by the motion kernel, wrapping around at the ends (circular)."""
    c = len(kernel) // 2  # kernel[j] is the probability of moving j - c cells
    return sum(p * np.roll(belief, j - c) for j, p in enumerate(kernel))


def histogram_update(belief, likelihood):
    """Histogram filter update: multiply by the measurement likelihood and normalise (Bayes' rule)."""
    posterior = belief * likelihood  # Bayes' rule, up to the normalising constant
    total = posterior.sum()
    if total == 0:  # the measurement contradicts the belief everywhere: start again from a uniform belief
        return np.full(np.shape(belief), 1 / np.size(belief))
    return posterior / total


def kf_predict(mu, P, A, Q, B=None, u=None):
    """Kalman filter predict through the linear model x' = A x + B u + noise of covariance Q."""
    mu = A @ mu if B is None else A @ mu + B @ u  # predict the mean
    P = A @ P @ A.T + Q  # predict the covariance: uncertainty is carried along and grows by Q
    return mu, P


def kf_update(mu, P, z, H, R):
    """Kalman filter update with a measurement z = H x + noise of covariance R; returns (mu, P, K)."""
    y = z - H @ mu  # innovation: what the measurement says that the prediction did not
    S = H @ P @ H.T + R  # innovation covariance
    K = P @ H.T @ np.linalg.inv(S)  # gain: how far to trust the innovation
    mu = mu + K @ y  # correct the mean: move by the fraction K of the innovation
    I_KH = np.eye(len(mu)) - K @ H
    P = I_KH @ P @ I_KH.T + K @ R @ K.T  # Joseph update: stays positive definite despite rounding
    return mu, (P + P.T) / 2, K


def unicycle_jacobians(x, u, dt):
    """Jacobians G = ∂f/∂x (3, 3) and V = ∂f/∂u (3, 2) of the unicycle step f = unicycle_step at (x, u)."""
    v, omega = u
    dtheta = omega * dt
    s = np.sinc(dtheta / (2 * np.pi))  # sin(dtheta/2) / (dtheta/2), equal to 1 when omega = 0
    c, h = v * dt * s, x[2] + dtheta / 2  # chord length and chord direction
    ds = -dtheta / 12 if abs(dtheta) < 1e-6 else (np.cos(dtheta / 2) - s) / dtheta  # ds/d(dtheta), with its limit
    dc_dv, dc_domega = dt * s, v * dt**2 * ds
    G = np.array([[1.0, 0.0, -c * np.sin(h)],
                  [0.0, 1.0, c * np.cos(h)],
                  [0.0, 0.0, 1.0]])
    V = np.array([[dc_dv * np.cos(h), dc_domega * np.cos(h) - c * np.sin(h) * dt / 2],
                  [dc_dv * np.sin(h), dc_domega * np.sin(h) + c * np.cos(h) * dt / 2],
                  [0.0, dt]])
    return G, V


def range_bearing_jacobian(x, landmark):
    """(2, 3) Jacobian H of range_bearing(x, landmark) with respect to the pose x."""
    dx, dy = landmark[0] - x[0], landmark[1] - x[1]
    q = dx**2 + dy**2
    r = np.sqrt(q)
    return np.array([[-dx / r, -dy / r, 0.0],
                     [dy / q, -dx / q, -1.0]])


def ekf_predict(mu, P, u, dt, M):
    """EKF predict for the unicycle; M is the (2, 2) covariance of the noise on the inputs [v, omega]."""
    G, V = unicycle_jacobians(mu, u, dt)  # linearise the motion at the current estimate
    mu = unicycle_step(mu, u, dt)  # predict the mean with the full non-linear model
    P = G @ P @ G.T + V @ M @ V.T  # predict the covariance: the input noise M reaches the state through V
    return mu, P


def ekf_update(mu, P, z, landmark, R):
    """EKF update with one range-bearing measurement z = [range, bearing] of a known landmark."""
    H = range_bearing_jacobian(mu, landmark)  # linearise the measurement at the current estimate
    y = z - range_bearing(mu, landmark)  # innovation
    y[1] = wrap_angle(y[1])  # bearings near ±π: compare directions, not numbers
    S = H @ P @ H.T + R  # innovation covariance
    K = P @ H.T @ np.linalg.inv(S)  # gain
    mu = mu + K @ y  # correct the mean: move by the fraction K of the innovation
    mu[2] = wrap_angle(mu[2])  # the correction can carry the heading across ±π: bring it back into [-π, π)
    I_KH = np.eye(3) - K @ H
    P = I_KH @ P @ I_KH.T + K @ R @ K.T  # Joseph update
    return mu, (P + P.T) / 2


def pf_predict(particles, u, dt, motion_noise, rng):
    """Move every particle (N, 3) with its own noisy copy of u; motion_noise = [sigma_v, sigma_omega]."""
    u_noisy = u + rng.normal(0.0, motion_noise, size=(len(particles), 2))  # sample a different input per particle
    return unicycle_step(particles, u_noisy, dt)


def pf_weights(particles, weights, z, landmark, R, floor=500.0):
    """Weights times each particle's likelihood of z, normalised (worked in log space); returns (weights, depleted)."""
    e = z - range_bearing(particles, landmark)  # (N, 2) residuals
    e[:, 1] = wrap_angle(e[:, 1])  # bearing residuals compare directions
    log_like = -0.5 * np.sum(e @ np.linalg.inv(R) * e, axis=1)  # Gaussian log-likelihood, up to a constant
    if log_like.max() < -floor:  # no particle explains z: the weights would carry no information, so skip it
        return weights, True
    with np.errstate(divide="ignore"):  # a weight of exactly 0 has log -inf and stays 0
        log_w = np.log(weights) + log_like
    w = np.exp(log_w - log_w.max())  # subtract the maximum so the largest is exp(0) = 1: no underflow to all-zero
    return w / w.sum(), False


def systematic_resample(particles, weights, rng):
    """Draw len(weights) particles in proportion to their weights with one random offset and evenly spaced pointers."""
    N = len(weights)
    pointers = (rng.uniform() + np.arange(N)) / N  # N evenly spaced points in [0, 1), all shifted by one random amount
    cumulative = np.cumsum(weights)
    cumulative[-1] = 1.0  # guard against rounding: every pointer must land on a particle
    return particles[np.searchsorted(cumulative, pointers, side="right")]


def effective_sample_size(weights):
    """Effective number of particles 1 / Σ wᵢ²: N for equal weights, 1 when one particle has all the weight."""
    return 1.0 / np.sum(weights**2)


def pf_estimate(particles, weights):
    """Weighted mean pose of the particles, averaging the heading as a direction (circular mean)."""
    x, y = weights @ particles[:, 0], weights @ particles[:, 1]
    theta = np.arctan2(weights @ np.sin(particles[:, 2]), weights @ np.cos(particles[:, 2]))  # mean direction
    return np.array([x, y, wrap_angle(theta)])


def nees(error, P):
    """Normalised estimation error squared eᵀ P⁻¹ e; averages to len(e) when P honestly describes the error."""
    return float(error @ np.linalg.solve(P, error))
