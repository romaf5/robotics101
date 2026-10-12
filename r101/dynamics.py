"""Dynamics in plain NumPy: integrators, the pendulum, a planar two-link arm and the cart-pole, plus MuJoCo helpers."""
# ---------------------------------------------------------------------------------------------------------------
# Lagrange's method, in three steps: write the kinetic energy T and the potential energy V in the generalised
# coordinates q, form L = T - V, and for every coordinate qᵢ set   d/dt(∂L/∂q̇ᵢ) - ∂L/∂qᵢ = (generalised force)ᵢ.
# For a mechanical system T = ½ q̇ᵀ M(q) q̇, and the equations always take the form   M(q) q̈ + C(q, q̇) q̇ + g(q) = τ
# with g = ∂V/∂q and C q̇ collecting the velocity-product (Coriolis and centrifugal) terms.
# Shorthand: sᵢ = sin qᵢ, cᵢ = cos qᵢ, s₁₂ = sin(q₁ + q₂), c₁₂ = cos(q₁ + q₂).
#
# Pendulum. State [θ, ω], θ = 0 hanging down, positive counter-clockwise; point mass m at distance l, viscous
# damping b at the pivot, input torque u.
#   bob at (l sin θ, -l cos θ)
#   T = ½ m l² ω²                V = m g l (1 - cos θ)          (V = 0 hanging down)
#   m l² θ̈ = u - b ω - m g l sin θ
#
# Planar two-link arm. Joint angles q = [q₁, q₂] as in r101.kinematics.fk_planar (q₂ relative to link 1,
# counter-clockwise), gravity along -y of the arm's plane. Link i has mass mᵢ, length lᵢ, its centre of mass at
# distance lcᵢ from its joint, and inertia Iᵢ about its centre of mass.
#   centre of mass 1:  r₁ = lc₁ (c₁, s₁)                       ṙ₁ = lc₁ q̇₁ (-s₁, c₁)
#   centre of mass 2:  r₂ = l₁ (c₁, s₁) + lc₂ (c₁₂, s₁₂)        ṙ₂ = l₁ q̇₁ (-s₁, c₁) + lc₂ (q̇₁ + q̇₂) (-s₁₂, c₁₂)
#   T = ½ m₁ |ṙ₁|² + ½ I₁ q̇₁² + ½ m₂ |ṙ₂|² + ½ I₂ (q̇₁ + q̇₂)²,   using  |ṙ₂|² = l₁² q̇₁² + lc₂² (q̇₁ + q̇₂)²
#                                                                           + 2 l₁ lc₂ c₂ q̇₁ (q̇₁ + q̇₂)
#   V = m₁ g lc₁ s₁ + m₂ g (l₁ s₁ + lc₂ s₁₂)                     (V = 0 at the height of the base)
#   Reading M off T = ½ q̇ᵀ M q̇:
#     M₁₁ = I₁ + I₂ + m₁ lc₁² + m₂ (l₁² + lc₂² + 2 l₁ lc₂ c₂)
#     M₁₂ = M₂₁ = I₂ + m₂ (lc₂² + l₁ lc₂ c₂)
#     M₂₂ = I₂ + m₂ lc₂²
#   Only M₁₁ and M₁₂ depend on q (through c₂), and ∂M₁₁/∂q₂ = 2 ∂M₁₂/∂q₂ = -2h with h = m₂ l₁ lc₂ s₂. Then
#     C q̇ = Ṁ q̇ - ½ ∂(q̇ᵀ M q̇)/∂q = [-h (2 q̇₁ q̇₂ + q̇₂²),  h q̇₁²]
#     g   = ∂V/∂q = [(m₁ lc₁ + m₂ l₁) g c₁ + m₂ lc₂ g c₁₂,  m₂ lc₂ g c₁₂]
#
# Cart-pole. State [p, θ, ṗ, θ̇]: cart position p, pole angle θ with θ = 0 upright and θ = π hanging down, positive
# counter-clockwise (seen with x pointing right and up pointing up). Cart mass mc on a frictionless rail, point
# mass mp at distance l from the pivot at the cart's centre, input u = horizontal force on the cart.
#   point mass at (p - l sin θ, l cos θ)                velocity (ṗ - l cos θ θ̇, -l sin θ θ̇)
#   T = ½ (mc + mp) ṗ² - mp l cos θ ṗ θ̇ + ½ mp l² θ̇²    V = mp g l cos θ        (V = 0 at the height of the pivot)
#   so M = [[mc + mp, -mp l cos θ], [-mp l cos θ, mp l²]], C q̇ = [mp l sin θ θ̇², 0], g = [0, -mp g l sin θ]:
#     p:  (mc + mp) p̈ - mp l cos θ θ̈ + mp l sin θ θ̇² = u
#     θ:  mp l² θ̈ - mp l cos θ p̈ - mp g l sin θ = 0         =>   θ̈ = (cos θ p̈ + g sin θ) / l
#   Substituting θ̈ into the p equation (and cos² θ = 1 - sin² θ):
#     p̈ = (u + mp sin θ (g cos θ - l θ̇²)) / (mc + mp sin² θ)
# ---------------------------------------------------------------------------------------------------------------
from dataclasses import dataclass

import mujoco
import numpy as np

__all__ = ["euler_step", "rk4_step", "semi_implicit_euler_step",
           "PendulumParams", "pendulum_dynamics", "pendulum_energy",
           "Arm2Params", "arm2_mass_matrix", "arm2_coriolis", "arm2_gravity", "arm2_forward_dynamics",
           "arm2_inverse_dynamics", "arm2_energy",
           "CartPoleParams", "cartpole_dynamics", "cartpole_energy",
           "mj_mass_matrix", "mj_bias"]


def euler_step(f, x, u, dt):
    """One explicit Euler step of xdot = f(x, u): follow the slope at the start for the whole step."""
    return x + dt * f(x, u)


def rk4_step(f, x, u, dt):
    """One classic Runge-Kutta (RK4) step of xdot = f(x, u), with u held constant over the step."""
    k1 = f(x, u)
    k2 = f(x + dt / 2 * k1, u)  # slope at the midpoint, reached with k1
    k3 = f(x + dt / 2 * k2, u)  # slope at the midpoint again, reached with k2
    k4 = f(x + dt * k3, u)  # slope at the end
    return x + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)


def semi_implicit_euler_step(accel, q, v, u, dt):
    """One semi-implicit (symplectic) Euler step: update the velocity first, then the position with the new velocity."""
    v_next = v + dt * accel(q, v, u)
    q_next = q + dt * v_next
    return q_next, v_next


@dataclass
class PendulumParams:
    """A point mass m on a massless rod of length l, with viscous damping b at the pivot."""
    m: float = 1.0  # kg
    l: float = 1.0  # m
    b: float = 0.0  # N·m·s/rad
    g: float = 9.81  # m/s²


def pendulum_dynamics(x, u, p=PendulumParams()):
    """State derivative [θ̇, θ̈] of the pendulum at state x = [θ, ω] (θ = 0 hanging down) with torque u."""
    theta, omega = x
    theta_ddot = (u - p.b * omega - p.m * p.g * p.l * np.sin(theta)) / (p.m * p.l**2)  # m l² θ̈ = u - b ω - m g l sin θ
    return np.array([omega, theta_ddot])


def pendulum_energy(x, p=PendulumParams()):
    """Total energy of the pendulum at x = [θ, ω]: kinetic plus potential, zero at rest hanging down."""
    theta, omega = x
    return 0.5 * p.m * p.l**2 * omega**2 + p.m * p.g * p.l * (1 - np.cos(theta))


@dataclass
class Arm2Params:
    """Planar two-link arm: masses, lengths, joint-to-centre-of-mass distances lc and inertias I about the centre."""
    m1: float = 1.0  # kg
    m2: float = 1.0
    l1: float = 1.0  # m
    l2: float = 1.0
    lc1: float = 0.5  # m, from joint i to the centre of mass of link i
    lc2: float = 0.5
    I1: float = 1 / 12  # kg·m², about the centre of mass (a uniform 1 kg, 1 m rod: m l² / 12)
    I2: float = 1 / 12
    g: float = 9.81  # m/s², along -y of the arm's plane


def arm2_mass_matrix(q, p):
    """(2, 2) mass matrix M(q) of the two-link arm."""
    c2 = np.cos(q[1])
    m11 = p.I1 + p.I2 + p.m1 * p.lc1**2 + p.m2 * (p.l1**2 + p.lc2**2 + 2 * p.l1 * p.lc2 * c2)
    m12 = p.I2 + p.m2 * (p.lc2**2 + p.l1 * p.lc2 * c2)
    m22 = p.I2 + p.m2 * p.lc2**2
    return np.array([[m11, m12],
                     [m12, m22]])


def arm2_coriolis(q, qd, p):
    """(2,) Coriolis and centrifugal torques C(q, q̇) q̇ of the two-link arm."""
    h = p.m2 * p.l1 * p.lc2 * np.sin(q[1])
    return np.array([-h * (2 * qd[0] * qd[1] + qd[1]**2),  # Coriolis (q̇₁ q̇₂) and centrifugal (q̇₂²) terms
                     h * qd[0]**2])  # link 2 feels the centrifugal effect of link 1 turning


def arm2_gravity(q, p):
    """(2,) gravity torques g(q) = ∂V/∂q of the two-link arm."""
    c1, c12 = np.cos(q[0]), np.cos(q[0] + q[1])
    return np.array([(p.m1 * p.lc1 + p.m2 * p.l1) * p.g * c1 + p.m2 * p.lc2 * p.g * c12,
                     p.m2 * p.lc2 * p.g * c12])


def arm2_forward_dynamics(q, qd, tau, p):
    """Joint accelerations q̈ = M⁻¹ (τ - C q̇ - g) produced by the joint torques tau."""
    return np.linalg.solve(arm2_mass_matrix(q, p), tau - arm2_coriolis(q, qd, p) - arm2_gravity(q, p))


def arm2_inverse_dynamics(q, qd, qdd, p):
    """Joint torques τ = M q̈ + C q̇ + g needed for the joint accelerations qdd."""
    return arm2_mass_matrix(q, p) @ qdd + arm2_coriolis(q, qd, p) + arm2_gravity(q, p)


def arm2_energy(q, qd, p):
    """Total energy of the two-link arm: ½ q̇ᵀ M q̇ plus potential energy (zero at the height of the base)."""
    s1, s12 = np.sin(q[0]), np.sin(q[0] + q[1])
    V = p.m1 * p.g * p.lc1 * s1 + p.m2 * p.g * (p.l1 * s1 + p.lc2 * s12)  # heights of the two centres of mass
    return 0.5 * qd @ arm2_mass_matrix(q, p) @ qd + V


@dataclass
class CartPoleParams:
    """Cart of mass mc on a rail, carrying a point mass mp at distance l from the pivot."""
    mc: float = 1.0  # kg
    mp: float = 0.1  # kg
    l: float = 0.5  # m
    g: float = 9.81  # m/s²


def cartpole_dynamics(x, u, params=CartPoleParams()):
    """State derivative of the cart-pole at x = [p, θ, ṗ, θ̇] with force u (one number per state); batched."""
    x, u = np.asarray(x, dtype=float), np.asarray(u, dtype=float)
    if u.ndim >= x.ndim:  # u has the shape of x without its last axis (or broadcasts to it)
        raise ValueError(f"u is one force per state: shape {x.shape[:-1]} for x of shape {x.shape}, got {u.shape}; "
                         "for controls of shape (..., 1) pass u[..., 0]")
    theta, p_dot, theta_dot = x[..., 1], x[..., 2], x[..., 3]  # the cart position x[..., 0] does not enter
    s, c = np.sin(theta), np.cos(theta)
    mc, mp, l, g = params.mc, params.mp, params.l, params.g
    # the two Lagrange equations solved for the accelerations (derivation at the top of the module)
    p_ddot = (u + mp * s * (g * c - l * theta_dot**2)) / (mc + mp * s**2)
    theta_ddot = (c * p_ddot + g * s) / l
    return np.stack([p_dot, theta_dot, p_ddot, theta_ddot], axis=-1)


def cartpole_energy(x, params=CartPoleParams()):
    """Total energy of the cart-pole at x = [p, θ, ṗ, θ̇], zero potential at the pivot height; batched."""
    x = np.asarray(x, dtype=float)
    theta, p_dot, theta_dot = x[..., 1], x[..., 2], x[..., 3]
    mc, mp, l, g = params.mc, params.mp, params.l, params.g
    T = (0.5 * (mc + mp) * p_dot**2 - mp * l * np.cos(theta) * p_dot * theta_dot  # the cross term couples
         + 0.5 * mp * l**2 * theta_dot**2)  # cart and pole: the point mass moves with both
    V = mp * g * l * np.cos(theta)  # highest when upright (θ = 0)
    return T + V


def mj_mass_matrix(model, data):
    """(nv, nv) mass matrix M(q) from MuJoCo at data.qpos; call mujoco.mj_forward(model, data) first."""
    M = np.zeros((model.nv, model.nv))
    mujoco.mj_fullM(model, data, M)  # MuJoCo stores M in a compact sparse form; expand it into the dense M
    return M


def mj_bias(model, data):
    """(nv,) copy of MuJoCo's bias forces C(q, q̇) q̇ + g(q); call mujoco.mj_forward(model, data) first.

    Passive forces such as joint damping are in data.qfrc_passive and are not included."""
    return data.qfrc_bias.copy()
