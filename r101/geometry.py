"""Rotations and rigid transforms in plain NumPy: rotation matrices, axis-angle, roll-pitch-yaw, quaternions.

Quaternions are stored as [w, x, y, z] (scalar first), the MuJoCo convention.
"""
import numpy as np

__all__ = ["wrap_angle", "rot2", "rotx", "roty", "rotz", "skew", "exp_so3", "log_so3", "rpy_to_R", "R_to_rpy",
           "quat_from_R", "R_from_quat", "quat_mul", "slerp", "make_T", "inv_T", "transform_points"]


# wrap_angle's result is always in [-π, π) and is the input's direction up to rounding: adding π drops the input's
# last bit near ±π, so a float a few ulps below π can come back as its neighbour, and the float just below π lands
# on +π and comes back as -π, one ulp of direction away (tests/test_dynamics.py checks exactly this).
def wrap_angle(a):
    """Angle(s) a mapped to [-π, π): the same direction, so theta and theta + 2π give the same result."""
    w = (np.asarray(a, dtype=float) + np.pi) % (2 * np.pi) - np.pi
    return np.where(w >= np.pi, w - 2 * np.pi, w)  # rounding can land exactly on +π; that direction is -π


def rot2(theta):
    """2x2 rotation matrix by angle theta (radians)."""
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, -s],
                     [s, c]])


def rotx(a):
    """3x3 rotation matrix about the x axis by angle a."""
    c, s = np.cos(a), np.sin(a)
    return np.array([[1, 0, 0],
                     [0, c, -s],
                     [0, s, c]])


def roty(a):
    """3x3 rotation matrix about the y axis by angle a."""
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0, s],
                     [0, 1, 0],
                     [-s, 0, c]])


def rotz(a):
    """3x3 rotation matrix about the z axis by angle a."""
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0],
                     [s, c, 0],
                     [0, 0, 1]])


def skew(w):
    """3x3 skew-symmetric matrix [w]x, so that skew(w) @ v == np.cross(w, v)."""
    wx, wy, wz = w
    return np.array([[0, -wz, wy],
                     [wz, 0, -wx],
                     [-wy, wx, 0]], dtype=float)


def exp_so3(w):
    """Rotation matrix for the rotation vector w (unit axis times angle in radians)."""
    w = np.asarray(w, dtype=float)
    theta = np.linalg.norm(w)
    if theta < 1e-12:  # no rotation (first-order term kept for tiny angles)
        return np.eye(3) + skew(w)
    K = skew(w / theta)
    # Rodrigues' formula: R = I + sin(θ) K + (1 - cos(θ)) K²
    return np.eye(3) + np.sin(theta) * K + (1 - np.cos(theta)) * K @ K


def log_so3(R):
    """Rotation vector w (axis times angle, angle in [0, π]) such that exp_so3(w) == R."""
    R = np.asarray(R, dtype=float)
    v = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])  # = 2 sin(θ) * axis
    theta = np.arctan2(np.linalg.norm(v) / 2, (np.trace(R) - 1) / 2)  # atan2(sin θ, cos θ)
    if theta < 1e-6:  # small angle: sin(θ) ≈ θ, so w ≈ v / 2
        return v / 2
    if theta > np.pi - 1e-6:  # near π: sin(θ) ≈ 0 and v carries no axis information
        B = ((R + R.T) / 2 + np.eye(3)) / 2  # ≈ axis axisᵀ when θ ≈ π
        i = np.argmax(np.diag(B))  # largest entry gives the best-conditioned column
        axis = B[:, i] / np.sqrt(B[i, i])
        if axis @ v < 0:  # pick the sign that agrees with the (tiny) sin θ part
            axis = -axis
        return theta * axis
    return theta / (2 * np.sin(theta)) * v


def rpy_to_R(roll, pitch, yaw):
    """Rotation matrix R = Rz(yaw) @ Ry(pitch) @ Rx(roll)."""
    return rotz(yaw) @ roty(pitch) @ rotx(roll)


def R_to_rpy(R):
    """Angles [roll, pitch, yaw] with rpy_to_R(roll, pitch, yaw) == R; pitch is in [-π/2, π/2]."""
    R = np.asarray(R, dtype=float)
    cos_pitch = np.hypot(R[0, 0], R[1, 0])
    pitch = np.arctan2(-R[2, 0], cos_pitch)
    if cos_pitch < 1e-9:  # gimbal lock (pitch = ±90°): only roll ∓ yaw is defined, so choose yaw = 0
        return np.array([np.arctan2(-R[1, 2], R[1, 1]), pitch, 0.0])
    roll = np.arctan2(R[2, 1], R[2, 2])
    yaw = np.arctan2(R[1, 0], R[0, 0])
    return np.array([roll, pitch, yaw])


def quat_from_R(R):
    """Unit quaternion [w, x, y, z] (w >= 0) of rotation matrix R."""
    R = np.asarray(R, dtype=float)
    trace = np.trace(R)
    # Use the largest of 4w², 4x², 4y², 4z² as the divisor, so we never divide by a number near zero.
    if trace > max(R[0, 0], R[1, 1], R[2, 2]):
        w = np.sqrt(1 + trace) / 2
        q = [w, (R[2, 1] - R[1, 2]) / (4 * w), (R[0, 2] - R[2, 0]) / (4 * w), (R[1, 0] - R[0, 1]) / (4 * w)]
    elif R[0, 0] >= R[1, 1] and R[0, 0] >= R[2, 2]:
        x = np.sqrt(1 + R[0, 0] - R[1, 1] - R[2, 2]) / 2
        q = [(R[2, 1] - R[1, 2]) / (4 * x), x, (R[0, 1] + R[1, 0]) / (4 * x), (R[0, 2] + R[2, 0]) / (4 * x)]
    elif R[1, 1] >= R[2, 2]:
        y = np.sqrt(1 - R[0, 0] + R[1, 1] - R[2, 2]) / 2
        q = [(R[0, 2] - R[2, 0]) / (4 * y), (R[0, 1] + R[1, 0]) / (4 * y), y, (R[1, 2] + R[2, 1]) / (4 * y)]
    else:
        z = np.sqrt(1 - R[0, 0] - R[1, 1] + R[2, 2]) / 2
        q = [(R[1, 0] - R[0, 1]) / (4 * z), (R[0, 2] + R[2, 0]) / (4 * z), (R[1, 2] + R[2, 1]) / (4 * z), z]
    q = np.array(q) / np.linalg.norm(q)
    return q if q[0] >= 0 else -q  # q and -q are the same rotation; keep w >= 0


def R_from_quat(q):
    """Rotation matrix of quaternion q = [w, x, y, z] (normalised first)."""
    w, x, y, z = np.asarray(q, dtype=float) / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def quat_mul(a, b):
    """Hamilton product a ⊗ b of quaternions [w, x, y, z]; R_from_quat(a ⊗ b) == R_from_quat(a) @ R_from_quat(b)."""
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return np.array([aw * bw - ax * bx - ay * by - az * bz,
                     aw * bx + ax * bw + ay * bz - az * by,
                     aw * by - ax * bz + ay * bw + az * bx,
                     aw * bz + ax * by - ay * bx + az * bw])


def slerp(q0, q1, t):
    """Spherical linear interpolation between unit quaternions [w, x, y, z]: q0 at t=0, q1 at t=1."""
    q0, q1 = np.asarray(q0, dtype=float), np.asarray(q1, dtype=float)
    dot = q0 @ q1
    if dot < 0:  # q1 and -q1 are the same rotation; flip to take the shorter way round
        q1, dot = -q1, -dot
    theta = np.arccos(min(dot, 1.0))  # angle between the two quaternions on the 4D unit sphere
    if theta < 1e-6:  # nearly equal: plain linear interpolation is accurate, then renormalise
        q = (1 - t) * q0 + t * q1
        return q / np.linalg.norm(q)
    return (np.sin((1 - t) * theta) * q0 + np.sin(t * theta) * q1) / np.sin(theta)


def make_T(R, p):
    """4x4 homogeneous transform with rotation R and translation p."""
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = p
    return T


def inv_T(T):
    """Inverse of a rigid transform: rotation Rᵀ and translation -Rᵀ p."""
    R, p = T[:3, :3], T[:3, 3]
    return make_T(R.T, -R.T @ p)


def transform_points(T, pts):
    """Apply T to each row of the (N, 3) array pts: R @ p + t for every point p."""
    pts = np.atleast_2d(np.asarray(pts, dtype=float))
    return pts @ T[:3, :3].T + T[:3, 3]
