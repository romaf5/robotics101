"""Feedback and task-space control: PID, computed torque, operational-space, null-space and impedance control,
and a loop that runs a torque controller on the Panda in MuJoCo."""
# ---------------------------------------------------------------------------------------------------------------
# Notation. Joint angles q, velocities qd (q̇), accelerations qdd (q̈), joint torques tau (τ); M(q) the mass matrix and
# bias = C(q, q̇) q̇ + g(q) the Coriolis, centrifugal and gravity torques, so that the arm obeys  M q̈ + bias = τ.
# J is the (6, n) geometric Jacobian of the tool: rows 0-2 linear velocity, rows 3-5 angular velocity, both in the
# world frame, so the tool's twist is v = J q̇. Λ (Lambda) is the task-space inertia: the mass the tool feels.
#
# Computed torque. Choose τ = M (q̈_des + kp e + kd ė) + bias with e = q_des - q. Substituting into M q̈ + bias = τ
# and cancelling M gives  ë + kd ė + kp e = 0:  every joint's error behaves like a mass-spring-damper we designed.
#
# Task space. A wrench F (force, then torque) at the tool does work F·v = F·(J q̇) = (Jᵀ F)·q̇, so the joint torques
# that produce it are τ = Jᵀ F. With q̈ = M⁻¹ (τ - bias) the tool's acceleration is a = J q̈ + J̇ q̇, so a wrench F
# gives a = J M⁻¹ Jᵀ F (+ J̇ q̇). Inverting, the tool behaves like a mass Λ = (J M⁻¹ Jᵀ)⁻¹, and F = Λ a commands
# an acceleration a. Near a singularity J M⁻¹ Jᵀ loses rank; adding λ² I keeps Λ finite (as in damped least squares).
#
# Null space. N = I - Jᵀ Λ J M⁻¹ removes from any torque τ₀ the part that would accelerate the tool:
# J M⁻¹ N τ₀ = (J M⁻¹ - J M⁻¹ Jᵀ Λ J M⁻¹) τ₀ = 0 when Λ = (J M⁻¹ Jᵀ)⁻¹. So τ = τ_task + N τ_posture lets the
# elbow move towards a preferred posture without disturbing the tool.
#
# Impedance. τ = Jᵀ (K e - D v) + bias makes the tool feel a spring K pulling it towards the goal pose (e = goal
# minus current, r101.kinematics.pose_error) and a damper D on its twist v. At rest under an external force F the
# spring balances it: K e = -F, so the tool gives way by F / K.
# ---------------------------------------------------------------------------------------------------------------
from dataclasses import dataclass, field

import mujoco
import numpy as np

from r101.geometry import wrap_angle

__all__ = ["PID", "pd_torque", "computed_torque", "task_inertia", "operational_space_torque", "nullspace_projector",
           "impedance_torque", "saturate", "simulate"]


@dataclass
class PID:
    """PID controller u = kp e + ki ∫e dt + kd de/dt on a scalar error, with the integral clamped to ±i_limit."""
    kp: float
    ki: float = 0.0
    kd: float = 0.0
    i_limit: float = np.inf
    integral: float = field(default=0.0, init=False)
    prev_error: float | None = field(default=None, init=False)

    def step(self, error, dt):
        """Control output for the current error, dt seconds after the previous call."""
        self.integral = np.clip(self.integral + error * dt, -self.i_limit, self.i_limit)  # clamped: no wind-up
        derivative = 0.0 if self.prev_error is None else (error - self.prev_error) / dt  # none on the first call
        self.prev_error = error
        return self.kp * error + self.ki * self.integral + self.kd * derivative

    def reset(self):
        """Forget the integral and the previous error."""
        self.integral, self.prev_error = 0.0, None


def pd_torque(q, qd, q_des, qd_des, kp, kd, wrap=False):
    """PD joint torques τ = kp e + kd ė, e = q_des - q; wrap=True only for continuous joints, never for limited ones."""
    e = wrap_angle(q_des - q) if wrap else q_des - q  # wrapped: the short way round, which may cross a joint limit
    return kp * e + kd * (qd_des - qd)


def computed_torque(q, qd, q_des, qd_des, qdd_des, kp, kd, M, bias, wrap=False):
    """Computed torque: cancel the dynamics so each joint error obeys ë + kd ė + kp e = 0 (wrap as in pd_torque)."""
    e, ed = (wrap_angle(q_des - q) if wrap else q_des - q), qd_des - qd
    return M @ (qdd_des + kp * e + kd * ed) + bias  # τ = M (q̈_des + kp e + kd ė) + C q̇ + g


def task_inertia(J, M, damping=1e-4):
    """Task-space inertia Λ = (J M⁻¹ Jᵀ + λ² I)⁻¹, the mass the tool feels; λ = damping keeps it finite."""
    A = J @ np.linalg.solve(M, J.T)  # J M⁻¹ Jᵀ: tool acceleration per unit wrench
    return np.linalg.inv(A + damping**2 * np.eye(len(A)))


def operational_space_torque(J, M, bias, a_task, damping=1e-4):
    """Operational-space control τ = Jᵀ Λ a_task + bias; J̇ q̇ and passive joint forces (damping) not compensated."""
    return J.T @ task_inertia(J, M, damping) @ a_task + bias  # wrench F = Λ a, mapped to joints by Jᵀ; J̇ q̇ ignored


def nullspace_projector(J, M, damping=1e-4):
    """Dynamically consistent null-space projector N = I - Jᵀ Λ J M⁻¹: torques N τ do not accelerate the tool."""
    return np.eye(len(M)) - J.T @ task_inertia(J, M, damping) @ J @ np.linalg.inv(M)


def impedance_torque(J, pose_err, twist, K, D, bias, tau_posture=None, M=None):
    """Impedance control τ = Jᵀ (K e - D v) + bias, plus N τ_posture when tau_posture is given (it needs M for N)."""
    K = np.diag(K) if np.ndim(K) == 1 else K  # (6,) stiffnesses or a full (6, 6) matrix
    D = np.diag(D) if np.ndim(D) == 1 else D
    tau = J.T @ (K @ pose_err - D @ twist) + bias  # spring towards the goal, damper on the twist, gravity cancelled
    if tau_posture is not None:
        if M is None:
            raise ValueError("tau_posture needs the mass matrix M: pass M=... (the null-space projector uses it)")
        tau = tau + nullspace_projector(J, M) @ tau_posture  # posture torques that leave the tool alone
    return tau


def saturate(tau, limit):
    """Torques clipped to [-limit, limit]: a motor cannot deliver more than its limit."""
    return np.clip(tau, -limit, limit)


def simulate(model, data, controller, duration, record_fps=None, camera=None, width=480, height=360, tau_limit=None):
    """Run controller(model, data, t) -> τ (7,) on the Panda's arm motors for duration seconds; return the log.

    With record_fps, frames are rendered from camera: None (the free camera), a camera's name or id, or a
    mujoco.MjvCamera. After a divergence, rebuild the model and data before simulating again: MuJoCo may have reset
    the state."""
    tau_limit = model.actuator_ctrlrange[:7, 1] if tau_limit is None else tau_limit  # the motors' torque limits
    steps_per_frame = max(1, round(1 / (record_fps * model.opt.timestep))) if record_fps else None
    if record_fps:
        from r101.viz import render  # imported here, so that pasting this function needs no other cell
    log, frames, t_diverged = {"t": [], "q": [], "qd": [], "tau": []}, [], None
    previous_handler = mujoco.get_mju_user_warning()
    mujoco.set_mju_user_warning(lambda message: None)  # silence MuJoCo; its warning counters are checked below
    try:
        for k in range(round(duration / model.opt.timestep)):
            # mj_step = mj_step1 + mj_step2. Between the two, data holds kinematics, M and bias forces at the current
            # q, q̇ for the controller to read (with the RK4 integrator mj_step2 would fall back to Euler; the Panda
            # uses implicitfast).
            mujoco.mj_step1(model, data)
            t, q, qd = data.time, data.qpos[:7].copy(), data.qvel[:7].copy()
            if steps_per_frame and k % steps_per_frame == 0:
                frames.append(render(model, data, camera, width, height))
            tau = np.asarray(controller(model, data, t), dtype=float)
            if not np.all(np.isfinite(tau)):  # the controller broke: stop before applying it
                t_diverged = t
                break
            tau = saturate(tau, tau_limit)
            for key, value in zip(["t", "q", "qd", "tau"], [t, q, qd, tau]):
                log[key].append(value)
            data.ctrl[:7] = tau
            warnings = [w.number for w in data.warning]
            mujoco.mj_step2(model, data)  # actuator forces, accelerations, integrate one time step
            # On a huge value MuJoCo warns and resets the state (time back to 0, warning counters cleared and one set)
            reset = [w.number for w in data.warning] != warnings or data.time <= t
            if reset or not np.all(np.isfinite(data.qpos)) or np.abs(data.qvel).max() > 100:
                t_diverged = t + model.opt.timestep
                break
    finally:
        mujoco.set_mju_user_warning(previous_handler)
    return {"t": np.array(log["t"]), "q": np.reshape(log["q"], (-1, 7)), "qd": np.reshape(log["qd"], (-1, 7)),
            "tau": np.reshape(log["tau"], (-1, 7)), "frames": frames, "diverged": t_diverged is not None,
            "t_diverged": t_diverged}
