"""Forward kinematics, Jacobians and inverse kinematics: a planar arm first, then a serial chain of hinge joints."""
from dataclasses import dataclass

import mujoco
import numpy as np

from r101.geometry import R_from_quat, exp_so3, log_so3, make_T

__all__ = ["fk_planar", "jacobian_planar", "ik_planar_2link", "numeric_jacobian", "Chain", "fk", "jacobian",
           "pose_error", "manipulability", "ik_dls"]


def fk_planar(q, lengths):
    """(n+1, 2) positions of the base, every joint and the tip of a planar arm with joint angles q."""
    points = [np.zeros(2)]
    angle = 0.0
    for q_i, L_i in zip(q, lengths):
        angle += q_i  # each joint angle is relative to the previous link
        points.append(points[-1] + L_i * np.array([np.cos(angle), np.sin(angle)]))
    return np.array(points)


def jacobian_planar(q, lengths):
    """(2, n) Jacobian of the planar arm's tip position with respect to its joint angles."""
    points = fk_planar(q, lengths)
    tip = points[-1]
    J = np.zeros((2, len(q)))
    for i in range(len(q)):
        r = tip - points[i]  # from joint i to the tip
        J[:, i] = [-r[1], r[0]]  # turning joint i moves the tip at right angles to r: z × r
    return J


def ik_planar_2link(target, lengths, elbow=1):
    """Joint angles (2,) that put the tip of a 2-link planar arm at target, or None if it is out of reach."""
    x, y = target
    L1, L2 = lengths
    cos_q2 = (x**2 + y**2 - L1**2 - L2**2) / (2 * L1 * L2)  # law of cosines
    if abs(cos_q2) > 1:
        return None
    q2 = elbow * np.arccos(cos_q2)  # elbow = +1 or -1 picks one of the two mirror solutions
    q1 = np.arctan2(y, x) - np.arctan2(L2 * np.sin(q2), L1 + L2 * np.cos(q2))
    return np.array([q1, q2])


def numeric_jacobian(f, q, eps=1e-6):
    """(m, n) Jacobian of f at q by central differences: column i = (f(q + eps eᵢ) - f(q - eps eᵢ)) / 2eps."""
    q = np.asarray(q, dtype=float)
    m = np.size(f(q))
    J = np.zeros((m, len(q)))
    for i in range(len(q)):
        dq = np.zeros(len(q))
        dq[i] = eps
        J[:, i] = (np.ravel(f(q + dq)) - np.ravel(f(q - dq))) / (2 * eps)
    return J


def _body_offset(model, body, ancestor):
    """4x4 transform from the frame of body `ancestor` to the frame of its descendant `body`."""
    T = np.eye(4)
    b = body
    while b != ancestor:
        if b == 0:
            raise ValueError(f"body {model.body(body).name!r} does not hang below body {model.body(ancestor).name!r}; "
                             "list the joints from base to tip")
        T = make_T(R_from_quat(model.body_quat[b]), model.body_pos[b]) @ T  # parent frame -> frame of b
        b = model.body_parentid[b]
    return T


@dataclass
class Chain:
    """A serial chain of n hinge joints, described by fixed transforms and joint axes."""
    T_fixed: np.ndarray  # (n, 4, 4) previous joint's frame (world for the first) -> this joint's frame at q = 0
    axes: np.ndarray  # (n, 3) each joint's rotation axis in its own frame
    T_tip: np.ndarray  # (4, 4) last joint's frame -> tip frame
    lower: np.ndarray  # (n,) joint lower limits
    upper: np.ndarray  # (n,) joint upper limits

    @classmethod
    def from_mujoco(cls, model, tip_site, joint_names):
        """Chain through the named hinge joints (base to tip) ending at site tip_site, from model data only."""
        T_fixed, axes, lower, upper = [], [], [], []
        prev_body, prev_anchor = 0, np.zeros(3)  # start in the world frame
        for name in joint_names:
            j = model.joint(name).id
            if model.jnt_type[j] != mujoco.mjtJoint.mjJNT_HINGE:
                raise ValueError(f"joint {name!r} is not a hinge joint")
            if model.qpos0[model.jnt_qposadr[j]] != 0:  # MuJoCo would rotate by q - ref, this chain by q
                raise ValueError(f"joint {name!r} has a non-zero reference angle (ref); Chain assumes ref = 0")
            body, anchor = model.jnt_bodyid[j], model.jnt_pos[j]
            # previous joint frame -> previous body -> (any fixed bodies) -> this body -> this joint's anchor
            T = make_T(np.eye(3), -prev_anchor) @ _body_offset(model, body, prev_body) @ make_T(np.eye(3), anchor)
            T_fixed.append(T)
            axes.append(model.jnt_axis[j])
            lo, hi = model.jnt_range[j] if model.jnt_limited[j] else (-np.inf, np.inf)
            lower.append(lo)
            upper.append(hi)
            prev_body, prev_anchor = body, anchor
        s = model.site(tip_site).id
        T_site = make_T(R_from_quat(model.site_quat[s]), model.site_pos[s])  # site in its body's frame
        T_tip = make_T(np.eye(3), -prev_anchor) @ _body_offset(model, model.site_bodyid[s], prev_body) @ T_site
        return cls(np.array(T_fixed), np.array(axes, dtype=float), T_tip, np.array(lower), np.array(upper))


def fk(chain, q):
    """Forward kinematics: (list of the n joint frames in world, 4x4 tip pose in world) at joint angles q."""
    if len(q) != len(chain.axes):  # zip below would silently drop joints or angles
        raise ValueError(f"{len(q)} joint angles given for a chain of {len(chain.axes)} joints")
    T = np.eye(4)
    frames = []
    for T_fixed, axis, q_i in zip(chain.T_fixed, chain.axes, q):
        T = T @ T_fixed @ make_T(exp_so3(axis * q_i), np.zeros(3))  # move to the joint, then turn about its axis
        frames.append(T)
    return frames, T @ chain.T_tip


def jacobian(chain, q):
    """(6, n) geometric Jacobian of the tip in world frame: rows 0-2 linear velocity, rows 3-5 angular velocity."""
    frames, T_tip = fk(chain, q)
    p_tip = T_tip[:3, 3]
    J = np.zeros((6, len(frames)))
    for i, T in enumerate(frames):
        z = T[:3, :3] @ chain.axes[i]  # joint axis in world frame
        J[:3, i] = np.cross(z, p_tip - T[:3, 3])  # tip velocity from turning about z at the joint
        J[3:, i] = z
    return J


def pose_error(T, T_target):
    """(6,) error from pose T to T_target in world frame: position difference, then rotation vector."""
    e_position = T_target[:3, 3] - T[:3, 3]
    e_rotation = log_so3(T_target[:3, :3] @ T[:3, :3].T)  # rotation that takes R to R_target
    return np.concatenate([e_position, e_rotation])


def manipulability(J):
    """Yoshikawa's manipulability sqrt(det(J Jᵀ)): zero at a singularity."""
    # sqrt(det(J Jᵀ)) equals the product of J's singular values, which is accurate even when it is near zero
    return float(np.prod(np.linalg.svd(J, compute_uv=False)))


def ik_dls(chain, T_target, q0, damping=0.05, iters=200, tol=1e-4, step=1.0, q_posture=None, k_posture=0.1,
           max_error=0.2):
    """Damped least-squares IK from q0 towards T_target: (q, info) with joint limits enforced by clipping."""
    q = np.clip(np.asarray(q0, dtype=float), chain.lower, chain.upper)
    history = [q.copy()]
    for k in range(iters + 1):
        e = pose_error(fk(chain, q)[1], T_target)
        error = np.linalg.norm(e)
        if error < tol or k == iters:
            break
        e = e * min(1.0, max_error / error)  # limit the error used per step, so a far target cannot cause a wild step
        J = jacobian(chain, q)
        dq = J.T @ np.linalg.solve(J @ J.T + damping**2 * np.eye(6), e)  # dq = Jᵀ (J Jᵀ + λ² I)⁻¹ e
        if q_posture is not None:  # drift towards q_posture without moving the tip: project into J's null space
            dq += (np.eye(len(q)) - np.linalg.pinv(J) @ J) @ (k_posture * (q_posture - q))
        q = np.clip(q + step * dq, chain.lower, chain.upper)
        history.append(q.copy())
    return q, {"converged": bool(error < tol), "iters": k, "error": float(error), "history": np.array(history)}
