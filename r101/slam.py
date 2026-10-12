"""SLAM in plain NumPy: SE(2) pose graphs optimised by Gauss-Newton, 2-D ICP scan matching and a small EKF-SLAM."""
# ---------------------------------------------------------------------------------------------------------------
# Planar poses. A pose x = [x, y, θ] is the rigid transform (an element of SE(2))
#   T(x) = [[cos θ, -sin θ, x],
#           [sin θ,  cos θ, y],
#           [0,      0,     1]]
# that maps points from the robot's frame into the world. Composition is matrix product, and the pose of j seen
# from i is T(xᵢ)⁻¹ T(xⱼ).
#
# Pose graph. Nodes are the poses x₀ … x_{N-1}; an edge (i, j, z, Ω) says "pose j was measured at z relative to
# pose i, with information matrix Ω" (the inverse of the measurement covariance). The error of an edge is the pose
# left over when the measured motion is undone from the estimated one,
#   e = t2v(T(z)⁻¹ T(xᵢ)⁻¹ T(xⱼ))          (zero when the estimate agrees with the measurement)
# and SLAM's back end minimises   χ² = Σ eᵀ Ω e   over all poses.
#
# Gauss-Newton. Linearise every error around the current poses, e(x + Δ) ≈ e + J Δ, with J nonzero only in the
# columns of xᵢ (block A) and xⱼ (block B). The quadratic model is minimised by   H Δ = -b   with
#   H = Σ Jᵀ Ω J,   b = Σ Jᵀ Ω e.
# H has a nonzero 3×3 block only where two poses share an edge: it is as sparse as the graph.
# Gauge freedom: moving every pose by the same rigid motion leaves every edge error unchanged, so H is singular.
# Holding one pose fixed (deleting its three rows and columns) removes that freedom.
#
# ICP. Given the current guess of the transform, match every source point to its nearest target point, then find
# the rigid motion that best aligns the matched pairs in closed form (Kabsch / Umeyama): centre both sets, take the
# SVD of the 2×2 cross-covariance  U S Vᵀ, and R = V Uᵀ (flipping the last singular vector if det R = -1).
#
# EKF-SLAM. One Gaussian over the robot pose and every landmark: state [x, y, θ, l₀x, l₀y, l₁x, l₁y, …]. Prediction
# moves only the pose; a range-bearing measurement z = [r, β] of landmark k,
#   r = |l_k - p|,   β = atan2(dy, dx) - θ
# either initialises the landmark's slot (first sighting) or corrects the pose and the landmark together.
# ---------------------------------------------------------------------------------------------------------------
from dataclasses import dataclass

import numpy as np

from r101.geometry import wrap_angle

__all__ = ["v2t", "t2v", "relative_pose", "Edge", "edge_error", "graph_error", "connected_poses", "optimize_pose_graph",
           "make_loop", "absolute_trajectory_error", "icp_2d", "ekf_slam_predict", "ekf_slam_update"]


def v2t(v):
    """(3, 3) SE(2) matrix of the pose v = [x, y, theta]."""
    c, s = np.cos(v[2]), np.sin(v[2])
    return np.array([[c, -s, v[0]],
                     [s, c, v[1]],
                     [0.0, 0.0, 1.0]])


def t2v(T):
    """Pose [x, y, theta] of the (3, 3) SE(2) matrix T."""
    return np.array([T[0, 2], T[1, 2], np.arctan2(T[1, 0], T[0, 0])])


def relative_pose(xi, xj):
    """Pose j expressed in the frame of pose i: t2v(T(xi)⁻¹ T(xj))."""
    return t2v(np.linalg.inv(v2t(xi)) @ v2t(xj))


@dataclass
class Edge:
    """A pose-graph edge: pose j measured at z relative to pose i, with (3, 3) information matrix info."""
    i: int
    j: int
    z: np.ndarray
    info: np.ndarray


def edge_error(xi, xj, z):
    """(3,) error of an edge: the motion left over after undoing the measurement z, heading wrapped."""
    e = t2v(np.linalg.inv(v2t(z)) @ np.linalg.inv(v2t(xi)) @ v2t(xj))
    e[2] = wrap_angle(e[2])
    return e


def graph_error(poses, edges):
    """Total weighted squared error χ² = Σ eᵀ Ω e of the pose graph."""
    total = 0.0
    for edge in edges:
        e = edge_error(poses[edge.i], poses[edge.j], edge.z)
        total += e @ edge.info @ e
    return float(total)


def connected_poses(edges, start):
    """Set of pose indices reachable from pose `start` by following edges in either direction."""
    reached, frontier = {start}, [start]
    while frontier:  # graph search: visit each reached pose once and add its unvisited neighbours
        k = frontier.pop()
        for edge in edges:
            for a, b in ((edge.i, edge.j), (edge.j, edge.i)):
                if a == k and b not in reached:
                    reached.add(b)
                    frontier.append(b)
    return reached


def optimize_pose_graph(poses, edges, iters=30, fixed=0, tol=1e-9):
    """Gauss-Newton holding pose `fixed`; Jacobians by central differences of edge_error, with the heading wrapped."""
    poses, N = np.array(poses, dtype=float), len(poses)
    # check the graph is constrained: one pose must fix the gauge, and every pose must be tied to it by edges
    if fixed is None:
        raise ValueError("no pose is fixed")
    if not 0 <= fixed < N:
        raise ValueError("fixed pose index out of range")
    for edge in edges:  # a negative index would silently mean a pose counted from the end
        if not (0 <= edge.i < N and 0 <= edge.j < N):
            raise ValueError(f"edge ({edge.i}, {edge.j}) joins a pose outside 0..{N - 1}")
    used = {k for edge in edges for k in (edge.i, edge.j)}
    reached = connected_poses(edges, fixed)
    for k in range(N):
        if k not in used:
            raise ValueError(f"pose {k} has no edge")
    for k in range(N):
        if k not in reached:
            raise ValueError(f"pose {k} is not connected to the fixed pose")
    chi2, H, eps = [graph_error(poses, edges)], None, 1e-6
    for _ in range(iters):
        H, b = np.zeros((3 * N, 3 * N)), np.zeros(3 * N)
        for edge in edges:
            xi, xj = poses[edge.i], poses[edge.j]
            # residual
            e = edge_error(xi, xj, edge.z)
            # Jacobians: J = [A in the columns of pose i, B in the columns of pose j], by central differences
            J = np.zeros((3, 3 * N))
            for k, d in enumerate(eps * np.eye(3)):
                dA = edge_error(xi + d, xj, edge.z) - edge_error(xi - d, xj, edge.z)
                dB = edge_error(xi, xj + d, edge.z) - edge_error(xi, xj - d, edge.z)
                dA[2], dB[2] = wrap_angle(dA[2]), wrap_angle(dB[2])  # a heading error near ±π must not jump by 2π
                J[:, 3 * edge.i + k] = dA / (2 * eps)
                J[:, 3 * edge.j + k] = dB / (2 * eps)
            # accumulate H and b
            H += J.T @ edge.info @ J
            b += J.T @ edge.info @ e
        # fix the gauge: drop the fixed pose's three rows and columns
        keep = np.array([k for k in range(3 * N) if k // 3 != fixed])
        # solve H Δ = -b for the other poses
        delta = np.zeros(3 * N)
        delta[keep] = np.linalg.solve(H[np.ix_(keep, keep)], -b[keep])
        # update: add the increment and wrap the headings; if the full step raises χ², halve it until it does not
        step = 1.0
        while True:
            new = poses + step * delta.reshape(N, 3)
            new[:, 2] = wrap_angle(new[:, 2])
            new_chi2 = graph_error(new, edges)
            if new_chi2 <= chi2[-1] or step < 1e-6:
                break
            step /= 2
        if new_chi2 > chi2[-1]:  # no step lowers χ²: we are at the minimum (up to rounding)
            break
        poses = new
        chi2.append(new_chi2)
        if chi2[-2] - chi2[-1] <= tol * chi2[-2]:  # converged: the relative decrease is below tol
            break
    return poses, {"chi2": chi2, "H": H, "iters": len(chi2) - 1}


def make_loop(n=40, radius=4.0, odom_noise=(0.03, 0.03, 0.02), closures=None,
              closure_noise=(0.02, 0.02, 0.01), rng=None):
    """A robot driving once round a circle: (truth, odometry, edges); closures=None closes pose 0 to pose n - 1."""
    rng = np.random.default_rng(0) if rng is None else rng
    closures = ((0, n - 1),) if closures is None else closures
    if any(not (0 <= k < n) for pair in closures for k in pair):
        raise ValueError("closure index out of range")
    # ground truth: n poses evenly spaced on the circle, each heading along the tangent
    phi = 2 * np.pi * np.arange(n) / n
    truth = np.column_stack([radius * np.cos(phi), radius * np.sin(phi), wrap_angle(phi + np.pi / 2)])
    # information matrices: inverse noise variances (a large finite value for a noise-free component)
    info_odom = np.diag([1 / s**2 if s > 0 else 1e6 for s in odom_noise])
    info_closure = np.diag([1 / s**2 if s > 0 else 1e6 for s in closure_noise])
    # odometry edges: the true motion between consecutive poses plus noise
    edges = []
    for k in range(n - 1):
        z = relative_pose(truth[k], truth[k + 1]) + np.asarray(odom_noise) * rng.standard_normal(3)
        z[2] = wrap_angle(z[2])
        edges.append(Edge(k, k + 1, z, info_odom))
    # dead reckoning: chain the noisy motions from the true first pose
    odometry = [truth[0]]
    for edge in edges:
        odometry.append(t2v(v2t(odometry[-1]) @ v2t(edge.z)))
    # loop closures: the true relative pose between the listed pairs plus noise
    for i, j in closures:
        z = relative_pose(truth[i], truth[j]) + np.asarray(closure_noise) * rng.standard_normal(3)
        z[2] = wrap_angle(z[2])
        edges.append(Edge(i, j, z, info_closure))
    return truth, np.array(odometry), edges


def absolute_trajectory_error(poses, truth):
    """RMS position error between two trajectories after moving the first estimated pose onto the first true one."""
    T = v2t(truth[0]) @ np.linalg.inv(v2t(poses[0]))  # the rigid motion that aligns the first poses
    aligned = poses[:, :2] @ T[:2, :2].T + T[:2, 2]
    return float(np.sqrt(np.mean(np.sum((aligned - truth[:, :2]) ** 2, axis=1))))


def icp_2d(source, target, iters=30, T0=None):
    """ICP: the (3, 3) T mapping source onto target. A local method: along walls, start T0 within a point spacing.

    info["rmse"][k] is the RMS distance to the nearest target point under the guess after k updates, measured
    before update k + 1: the list lags the returned T by one update (which is negligible once ICP has converged)."""
    T = np.eye(3) if T0 is None else np.array(T0, dtype=float)
    rmse = []
    for _ in range(iters):
        # move the source with the current guess
        moved = source @ T[:2, :2].T + T[:2, 2]
        # match every moved point to its nearest target point (brute force over all pairs)
        d2 = np.sum((moved[:, None, :] - target[None, :, :]) ** 2, axis=2)
        matched = target[np.argmin(d2, axis=1)]
        rmse.append(float(np.sqrt(np.mean(np.min(d2, axis=1)))))  # under the current guess, before this update
        # closed-form rigid alignment of the matched pairs: centre both sets, SVD of the cross-covariance
        mu_s, mu_t = moved.mean(axis=0), matched.mean(axis=0)
        U, _, Vt = np.linalg.svd((moved - mu_s).T @ (matched - mu_t))
        R = Vt.T @ U.T
        if np.linalg.det(R) < 0:  # a reflection, not a rotation: flip the last singular vector
            Vt[-1] *= -1
            R = Vt.T @ U.T
        # accumulate: apply the correction on top of the current guess
        step = np.eye(3)
        step[:2, :2], step[:2, 2] = R, mu_t - R @ mu_s
        T = step @ T
        # stop when the error no longer changes
        if len(rmse) > 1 and abs(rmse[-2] - rmse[-1]) < 1e-12:
            break
    return T, {"rmse": rmse}


def ekf_slam_predict(mu, P, u, dt, M):
    """EKF-SLAM prediction: drive the pose with u = [v, omega] for dt (input noise covariance M); landmarks stay."""
    def move(pose, u):
        # exact unicycle arc: a chord of length v·dt·sinc(ω·dt/2π) along the heading halfway through the turn
        # (np.sinc(x) = sin(πx)/(πx), so ω = 0 gives the straight line of length v·dt)
        chord, mid = u[0] * dt * np.sinc(u[1] * dt / (2 * np.pi)), pose[2] + u[1] * dt / 2
        return np.array([pose[0] + chord * np.cos(mid), pose[1] + chord * np.sin(mid), pose[2] + u[1] * dt])
    # Jacobians of the motion with respect to the pose (G) and the input (V), by central differences
    eps = 1e-6
    G = np.column_stack([(move(mu[:3] + d, u) - move(mu[:3] - d, u)) / (2 * eps) for d in eps * np.eye(3)])
    V = np.column_stack([(move(mu[:3], u + d) - move(mu[:3], u - d)) / (2 * eps) for d in eps * np.eye(2)])
    # mean: only the pose moves
    mu = np.array(mu, dtype=float)
    mu[:3] = move(mu[:3], u)
    mu[2] = wrap_angle(mu[2])
    # covariance: the pose rows and columns go through G, and the input noise enters the pose block
    F = np.eye(len(mu))
    F[:3, :3] = G
    P = F @ P @ F.T
    P[:3, :3] += V @ M @ V.T
    return mu, (P + P.T) / 2


def ekf_slam_update(mu, P, z, index, R, seen):
    """EKF-SLAM update with a range-bearing measurement z = [r, beta] of landmark `index` (noise covariance R)."""
    mu, P, seen = np.array(mu, dtype=float), np.array(P, dtype=float), np.array(seen, dtype=bool)
    j = 3 + 2 * index  # the landmark's slot in the state
    if not seen[index]:
        # first sighting: place the landmark where the measurement says, seen from the current pose
        a = mu[2] + z[1]
        mu[j:j + 2] = mu[:2] + z[0] * np.array([np.cos(a), np.sin(a)])
        # Jacobians of that placement with respect to the pose (Gx) and the measurement (Gz)
        Gx = np.array([[1.0, 0.0, -z[0] * np.sin(a)], [0.0, 1.0, z[0] * np.cos(a)]])
        Gz = np.array([[np.cos(a), -z[0] * np.sin(a)], [np.sin(a), z[0] * np.cos(a)]])
        # covariance: the landmark inherits the pose's uncertainty (and its correlations) plus the measurement noise
        P[j:j + 2, :] = Gx @ P[:3, :]
        P[:, j:j + 2] = P[j:j + 2, :].T
        P[j:j + 2, j:j + 2] = Gx @ P[:3, :3] @ Gx.T + Gz @ R @ Gz.T
        seen[index] = True
        return mu, (P + P.T) / 2, seen
    # predicted measurement: range and bearing from the pose to the landmark
    d = mu[j:j + 2] - mu[:2]
    q = d @ d
    r = np.sqrt(q)
    z_hat = np.array([r, wrap_angle(np.arctan2(d[1], d[0]) - mu[2])])
    # Jacobian H: nonzero only in the pose's and this landmark's columns
    H = np.zeros((2, len(mu)))
    H[:, :3] = [[-d[0] / r, -d[1] / r, 0.0], [d[1] / q, -d[0] / q, -1.0]]
    H[:, j:j + 2] = [[d[0] / r, d[1] / r], [-d[1] / q, d[0] / q]]
    # innovation, with the bearing wrapped
    nu = z - z_hat
    nu[1] = wrap_angle(nu[1])
    # Kalman gain K = P Hᵀ S⁻¹
    S = H @ P @ H.T + R
    K = np.linalg.solve(S, H @ P).T  # S and P are symmetric, so (S⁻¹ H P)ᵀ = P Hᵀ S⁻¹
    # correct the mean, then the covariance in Joseph form (stays symmetric positive semi-definite)
    mu = mu + K @ nu
    mu[2] = wrap_angle(mu[2])
    I_KH = np.eye(len(mu)) - K @ H
    P = I_KH @ P @ I_KH.T + K @ R @ K.T
    return mu, (P + P.T) / 2, seen
