# Notebook 2 (Physics and Control) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** `02_physics_and_control.ipynb` (Parts 5–9: dynamics and simulation, feedback control, task-space and impedance control, LQR and iLQR, MPC and MPPI) with its five narrated videos, built on the infrastructure and conventions of the notebook 1 plan.

**Architecture:** Three new `r101` modules hold the reusable code: `dynamics.py` (integrators, pendulum, planar two-link arm, cart-pole, MuJoCo helpers), `control.py` (PID, computed torque, task-space, operational-space and impedance control, a torque-control simulation loop) and `optimal.py` (linearisation, LQR, iLQR, random shooting, CEM, MPPI). Hand-derived equations are tested against MuJoCo models built from the same parameters. Parts are written with the Part work order below, in parallel once the library exists.

**Tech Stack:** as in the notebook 1 plan (Python 3.12, NumPy, PyTorch, MuJoCo 3, matplotlib, ManimCE 0.21 with manim-voiceover and Kokoro, pytest).

**Spec:** `docs/superpowers/specs/2026-10-11-robotics101-design.md`

**Depends on:** `docs/superpowers/plans/2026-10-11-foundation-and-notebook-1.md` Tasks 1–7 (environment, `r101` core/quiz/viz/geometry/kinematics/robots, builder, video pipeline, and Part 2 as the worked example).

## Global Constraints

- Everything in the notebook 1 plan's Global Constraints applies unchanged (dependencies, float32 on devices, NumPy for classical linear algebra, GL backend rule, notebook and video size limits, quizzes and exercises per Part, colour roles, narration length and the pronunciation gate, shared-file ownership, commit trailer).
- SI units throughout. Angles in radians. Gravity 9.81 m/s².
- **Pendulum convention:** state `[theta, omega]`, `theta = 0` hanging down, positive counter-clockwise, input = torque at the pivot.
- **Cart-pole convention (used again in Parts 14 and 20):** state `x = [p, theta, p_dot, theta_dot]`, `theta = 0` upright, `theta = pi` hanging down, positive counter-clockwise (the point mass is at `(p - l sin(theta), l cos(theta))`, the same sense as the pendulum and the arm), input `u` = horizontal force on the cart in newtons. The pole is a point mass at distance `l` from the pivot.
- **Planar arm convention:** joint angles as in `r101.kinematics.fk_planar` (relative angles, counter-clockwise), gravity along −y of the arm's plane.
- **Panda torque control:** `load_panda(torque_control=True)` gives motor actuators on the seven arm joints (`ctrl` = joint torque in N·m). Torque limits are `PANDA_TORQUE_LIMITS = [87, 87, 87, 87, 12, 12, 12]`.
- Functions shown in notebooks through `src(...)` follow the rule proven in the notebook 1 plan: short, one-line docstring, and they reference only `np`, `mujoco`, `dataclass`/`field`, functions the notebook defines earlier, and functions of their own module. Each module has a test that `exec`s its `__all__` sources into such a namespace and compares results with the imported module.
- Functions documented as batched broadcast over leading dimensions: `cartpole_dynamics(x[..., 4], u[...])`.
- Default "Run All" of the notebook takes at most about 5 minutes on a laptop CPU; with `R101_FAST=1` under 1 minute.
- Part authors read `.superpowers/sdd/2026-10-11-foundation-and-notebook-1/task-7-report.md`, section "Notes for the next Part authors", and the files `tools/notebook_builder/nb1/sec02_transforms.py` and `tools/manim_scenes/part02_transforms.py`.

## Review Focus

1. **A controller that goes wrong** (a learner raises a gain a hundredfold, or returns NaN). Expected: torques are saturated, so a violent controller yields a finite log; a controller that produces non-finite values stops the run with `diverged=True` and the time; `simulate` never returns NaN arrays or lets MuJoCo print warnings. Test in Task 2.
2. **Angle wrap-around**: a cost or error that treats `theta` and `theta + 2*pi` differently. Expected: `wrap_angle` maps to `[-pi, pi)`, the swing-up cost is identical for both, and joint-space errors of continuous joints use it (`pd_torque(..., wrap=True)`); joints with limits use the plain difference. Tests in Tasks 1, 2 and 3.
3. **A singular Jacobian in task-space control** (arm stretched straight). Expected: `task_inertia` and `operational_space_torque` return finite values through damping. Test in Task 2.
4. **MPPI weights with extreme costs** (all costs equal, or offsets of 1e6, or a very small temperature). Expected: finite weights that sum to 1. Test in Task 3.
5. **LQR on a problem it cannot solve** (uncontrollable unstable pair, or `R` not positive definite). Expected: `ValueError` with a message that names the cause, never a silently wrong gain. Test in Task 3.

---

### Task 1: `r101.dynamics` and the matching MuJoCo models

**Files:**
- Create: `r101/dynamics.py`, `tests/test_dynamics.py`
- Modify: `r101/robots.py` (add `load_arm2`, `load_cartpole`), `r101/geometry.py` (add `wrap_angle` and list it in `__all__`)

**Interfaces:**
- Consumes: `r101.geometry`, `r101.kinematics.fk_planar`.
- Produces (`r101.geometry`): `wrap_angle(a) -> same shape`, mapped to `[-pi, pi)`.
- Produces (`r101.dynamics`, NumPy float64):
  - Integrators for `xdot = f(x, u)`: `euler_step(f, x, u, dt) -> x_next`; `rk4_step(f, x, u, dt) -> x_next`; `semi_implicit_euler_step(accel, q, v, u, dt) -> (q_next, v_next)` where `accel(q, v, u)` returns the acceleration, the velocity is updated first and the position with the new velocity.
  - Pendulum: `@dataclass PendulumParams(m=1.0, l=1.0, b=0.0, g=9.81)`; `pendulum_dynamics(x, u, p=PendulumParams()) -> (2,)`; `pendulum_energy(x, p=PendulumParams()) -> float` (zero at rest hanging down).
  - Planar two-link arm: `@dataclass Arm2Params(m1=1.0, m2=1.0, l1=1.0, l2=1.0, lc1=0.5, lc2=0.5, I1=1/12, I2=1/12, g=9.81)` (`lc` = distance from joint to link centre of mass, `I` = link inertia about its centre of mass); `arm2_mass_matrix(q, p) -> (2,2)`; `arm2_coriolis(q, qd, p) -> (2,)` (the product C(q, q̇) q̇); `arm2_gravity(q, p) -> (2,)`; `arm2_forward_dynamics(q, qd, tau, p) -> (2,)`; `arm2_inverse_dynamics(q, qd, qdd, p) -> (2,)`; `arm2_energy(q, qd, p) -> float`.
  - Cart-pole: `@dataclass CartPoleParams(mc=1.0, mp=0.1, l=0.5, g=9.81)`; `cartpole_dynamics(x, u, p=CartPoleParams()) -> (..., 4)` batched; `cartpole_energy(x, p=CartPoleParams()) -> (...,)`.
  - MuJoCo helpers: `mj_mass_matrix(model, data) -> (nv, nv)`; `mj_bias(model, data) -> (nv,)` (Coriolis, centrifugal and gravity forces, a copy of `data.qfrc_bias`).
- Produces (`r101.robots`): `load_arm2(p=Arm2Params()) -> (model, data)` and `load_cartpole(p=CartPoleParams()) -> (model, data)`, each building its MJCF from the parameters (a string template, explicit `<inertial>` elements, no damping, no armature, no contacts, one motor actuator per actuated joint). Generalised coordinates and signs match the conventions above, so `data.qpos` is `q` (arm) and `[p, theta]` (cart-pole).

- [ ] **Step 1: Write the failing tests** (`tests/test_dynamics.py`)

```python
import mujoco, numpy as np, pytest
from r101.dynamics import *
from r101.geometry import wrap_angle
from r101.robots import load_arm2, load_cartpole
rng = np.random.default_rng(0)

def test_wrap_angle():
    assert np.allclose(wrap_angle(np.array([0.0, np.pi, -np.pi, 3 * np.pi, 2 * np.pi + 0.3])), [0.0, -np.pi, -np.pi, -np.pi, 0.3])

def _error_after_one_second(step, dt):
    f = lambda x, u: np.array([x[1], -x[0]])                 # harmonic oscillator
    x = np.array([1.0, 0.0])
    for _ in range(round(1.0 / dt)):
        x = step(f, x, 0.0, dt)
    return np.linalg.norm(x - np.array([np.cos(1.0), -np.sin(1.0)]))

def test_integrator_orders():
    assert 0.8 < np.log2(_error_after_one_second(euler_step, 0.1) / _error_after_one_second(euler_step, 0.05)) < 1.2
    assert 3.7 < np.log2(_error_after_one_second(rk4_step, 0.1) / _error_after_one_second(rk4_step, 0.05)) < 4.3

def test_euler_gains_energy_and_semi_implicit_does_not():
    p = PendulumParams(); x0 = np.array([1.0, 0.0]); E0 = pendulum_energy(x0, p)
    f = lambda x, u: pendulum_dynamics(x, u, p)
    x = x0.copy()
    for _ in range(2000):
        x = euler_step(f, x, 0.0, 0.01)
    assert pendulum_energy(x, p) > 1.5 * E0
    q, v = 1.0, 0.0
    for _ in range(2000):
        q, v = semi_implicit_euler_step(lambda q, v, u: f(np.array([q, v]), u)[1], q, v, 0.0, 0.01)
    assert abs(pendulum_energy(np.array([q, v]), p) - E0) < 0.05 * E0

def test_pendulum_rest_states_and_damping():
    assert np.allclose(pendulum_dynamics(np.array([0.0, 0.0]), 0.0), 0) and np.allclose(pendulum_dynamics(np.array([np.pi, 0.0]), 0.0), 0, atol=1e-12)
    assert pendulum_dynamics(np.array([0.0, 1.0]), 0.0, PendulumParams(b=0.5))[1] < 0

def test_arm2_matches_mujoco():
    p = Arm2Params(m1=1.3, m2=0.7, l1=0.9, l2=0.6, lc1=0.4, lc2=0.25, I1=0.08, I2=0.03)
    model, data = load_arm2(p)
    for _ in range(10):
        q, qd = rng.uniform(-3, 3, 2), rng.uniform(-2, 2, 2)
        data.qpos[:], data.qvel[:] = q, qd
        mujoco.mj_forward(model, data)
        assert np.allclose(arm2_mass_matrix(q, p), mj_mass_matrix(model, data), atol=1e-8)
        assert np.allclose(arm2_coriolis(q, qd, p) + arm2_gravity(q, p), mj_bias(model, data), atol=1e-8)

def test_arm2_forward_and_inverse_dynamics_agree_and_energy_is_conserved():
    p = Arm2Params()
    q, qd, tau = rng.uniform(-3, 3, 2), rng.uniform(-2, 2, 2), rng.uniform(-5, 5, 2)
    assert np.allclose(arm2_inverse_dynamics(q, qd, arm2_forward_dynamics(q, qd, tau, p), p), tau)
    f = lambda x, u: np.concatenate([x[2:], arm2_forward_dynamics(x[:2], x[2:], u, p)])
    x = np.array([0.3, 0.8, 0.0, 0.0]); E0 = arm2_energy(x[:2], x[2:], p)
    for _ in range(2000):
        x = rk4_step(f, x, np.zeros(2), 1e-3)
    assert abs(arm2_energy(x[:2], x[2:], p) - E0) < 1e-6 * max(1.0, abs(E0))

def test_arm2_mass_matrix_is_symmetric_positive_definite():
    for _ in range(20):
        M = arm2_mass_matrix(rng.uniform(-3, 3, 2), Arm2Params())
        assert np.allclose(M, M.T) and np.all(np.linalg.eigvalsh(M) > 0)

def test_cartpole_matches_mujoco():
    p = CartPoleParams(mc=1.2, mp=0.3, l=0.7)
    model, data = load_cartpole(p)
    for _ in range(10):
        x, u = rng.uniform(-2, 2, 4), rng.uniform(-5, 5)
        data.qpos[:], data.qvel[:], data.ctrl[0] = x[:2], x[2:], u
        mujoco.mj_forward(model, data)
        assert np.allclose(cartpole_dynamics(x, u, p)[2:], data.qacc, atol=1e-8)

def test_cartpole_equilibria_batching_and_energy():
    assert np.allclose(cartpole_dynamics(np.zeros(4), 0.0), 0) and np.allclose(cartpole_dynamics(np.array([0, np.pi, 0, 0.0]), 0.0), 0, atol=1e-12)
    X, U = rng.uniform(-2, 2, (5, 3, 4)), rng.uniform(-5, 5, (5, 3))
    out = cartpole_dynamics(X, U)
    assert out.shape == (5, 3, 4) and np.allclose(out[2, 1], cartpole_dynamics(X[2, 1], U[2, 1]))
    assert cartpole_energy(np.zeros(4)) > cartpole_energy(np.array([0, np.pi, 0, 0.0]))        # upright stores more
    f = lambda x, u: cartpole_dynamics(x, u)
    x = np.array([0.0, 2.5, 0.0, 0.0]); E0 = cartpole_energy(x)
    for _ in range(2000):
        x = rk4_step(f, x, 0.0, 1e-3)
    assert abs(cartpole_energy(x) - E0) < 1e-6
```
Add the pasted-source test in the form used by `tests/test_kinematics.py::test_pasted_sources_run_in_a_namespace_with_only_np_mujoco_and_dataclass`: `exec` the sources of `r101.geometry.__all__`, then `r101.dynamics.__all__`, into a namespace with only `np`, `mujoco`, `dataclass`, `field`, and compare `arm2_mass_matrix`, `cartpole_dynamics` and `rk4_step` with the imported module.

- [ ] **Step 2: Run; they fail** — `.venv/bin/python -m pytest -q tests/test_dynamics.py` → `No module named 'r101.dynamics'`

- [ ] **Step 3: Implement.** Derive the arm and cart-pole equations with Lagrange's method and state the derivation in a module-level comment (kinetic and potential energy, then the resulting M, C, g). The MuJoCo comparison tests are the judge of signs and conventions; do not weaken a tolerance to pass them. `load_arm2` puts the arm in the world x–z plane with hinge axes chosen so that positive `q` is counter-clockwise when viewed with x to the right and z up; `load_cartpole` uses a slide joint along x and a hinge with `theta = 0` upright.

- [ ] **Step 4: Run; they pass** — `.venv/bin/python -m pytest -q tests` (whole suite, pristine).

- [ ] **Step 5: Commit** — `git add r101/dynamics.py r101/robots.py r101/geometry.py tests/test_dynamics.py && git commit -m "Dynamics: integrators, pendulum, two-link arm and cart-pole, checked against MuJoCo"`

---

### Task 2: `r101.control` and torque control of the Panda

**Files:**
- Create: `r101/control.py`, `tests/test_control.py`
- Modify: `r101/robots.py` (`load_panda(torque_control=False)`, `PANDA_TORQUE_LIMITS`)

**Interfaces:**
- Consumes: Task 1 (`arm2_*`, `rk4_step`, `mj_mass_matrix`, `mj_bias`, `wrap_angle`), `r101.kinematics` (`jacobian`, `fk`, `pose_error`, `panda_chain`), `r101.viz.render`.
- Produces (`r101.robots`): `PANDA_TORQUE_LIMITS: (7,)`; `load_panda(torque_control=False) -> (model, data)`; with `True`, the seven arm actuators are motors with `ctrlrange` ± the torque limits and `data.ctrl[:7]` is the joint torque. The gripper actuator is unchanged. The default call behaves exactly as before.
- Produces (`r101.control`):
  - `@dataclass PID(kp, ki=0.0, kd=0.0, i_limit=np.inf)` with `step(error, dt) -> float` (derivative on the error, zero on the first call; integral clamped to ±`i_limit`) and `reset()`.
  - `pd_torque(q, qd, q_des, qd_des, kp, kd, wrap=False) -> (n,)`; the position error is the plain difference by default (joints with limits must not be sent the short way through a limit) and is wrapped by `wrap_angle` with `wrap=True` (continuous joints).
  - `computed_torque(q, qd, q_des, qd_des, qdd_des, kp, kd, M, bias) -> (n,)` = `M (qdd_des + kp e + kd ed) + bias`.
  - `task_inertia(J, M, damping=1e-4) -> (m, m)` = `(J M⁻¹ Jᵀ + damping² I)⁻¹`.
  - `operational_space_torque(J, M, bias, a_task, damping=1e-4) -> (n,)` = `Jᵀ Λ a_task + bias`.
  - `nullspace_projector(J, M, damping=1e-4) -> (n, n)`, the dynamically consistent projector `N = I − Jᵀ Λ J M⁻¹`, so that `τ = τ_task + N τ_posture` leaves the task acceleration unchanged.
  - `impedance_torque(J, pose_err, twist, K, D, bias, tau_posture=None, M=None) -> (n,)` = `Jᵀ (K pose_err − D twist) + bias`, plus `N τ_posture` when both optional arguments are given. `K`, `D`: (6,) or (6,6).
  - `saturate(tau, limit) -> (n,)`.
  - `simulate(model, data, controller, duration, record_fps=None, camera=None, width=480, height=360) -> dict` running torque control in MuJoCo: each step calls `controller(model, data, t) -> tau (7,)`, saturates to `PANDA_TORQUE_LIMITS`, writes `data.ctrl[:7]`, steps. Returns `{"t": (T,), "q": (T,7), "qd": (T,7), "tau": (T,7), "frames": list, "diverged": bool, "t_diverged": float | None}`. It stops at the first non-finite torque or state, or absurd velocity (`|qd| > 100`), keeps only the finite samples recorded before that, and suppresses MuJoCo's warnings.

- [ ] **Step 1: Write the failing tests** (`tests/test_control.py`)

```python
import mujoco, numpy as np, pytest
from r101.control import *
from r101.dynamics import *
from r101.kinematics import fk, jacobian, jacobian_planar, pose_error
from r101.robots import PANDA_HOME, PANDA_TORQUE_LIMITS, load_panda, panda_chain
rng = np.random.default_rng(0)

def test_pid_terms_and_integral_clamp():
    pid = PID(kp=2.0, ki=1.0, kd=0.5, i_limit=0.3)
    assert pid.step(1.0, 0.1) == pytest.approx(2.0 + 0.1)             # no derivative on the first call
    assert pid.step(1.0, 0.1) == pytest.approx(2.0 + 0.2)
    for _ in range(50):
        u = pid.step(1.0, 0.1)
    assert u == pytest.approx(2.0 + 0.3)                               # clamped
    pid.reset(); assert pid.step(0.0, 0.1) == 0.0

def test_pd_torque_wraps_the_angle_error():
    assert pd_torque(np.array([3.1]), np.zeros(1), np.array([-3.1]), np.zeros(1), 10.0, 0.0)[0] == pytest.approx(10.0 * (2 * np.pi - 6.2))

def test_computed_torque_gives_the_designed_error_dynamics_on_the_two_link_arm():
    p, kp, kd = Arm2Params(), 100.0, 20.0                              # critically damped, natural frequency 10 rad/s
    ref = lambda t: (np.array([np.sin(t), 0.5 * np.cos(2 * t)]), np.array([np.cos(t), -np.sin(2 * t)]), np.array([-np.sin(t), -2 * np.cos(2 * t)]))
    x, dt, errs = np.array([0.5, -0.5, 0.0, 0.0]), 1e-3, []
    for k in range(4000):
        t = k * dt; qd_, qdd_, qddd_ = ref(t)
        tau = computed_torque(x[:2], x[2:], qd_, qdd_, qddd_, kp, kd, arm2_mass_matrix(x[:2], p), arm2_coriolis(x[:2], x[2:], p) + arm2_gravity(x[:2], p))
        x = rk4_step(lambda x, u: np.concatenate([x[2:], arm2_forward_dynamics(x[:2], x[2:], u, p)]), x, tau, dt)
        errs.append(np.abs(x[:2] - ref(t + dt)[0]).max())
    assert max(errs[2000:]) < 2e-3

def test_panda_motors_hold_the_pose_with_bias_torques_and_sag_without():
    model, data = load_panda(torque_control=True)
    assert np.allclose(model.actuator_ctrlrange[:7, 1], PANDA_TORQUE_LIMITS)
    hold = simulate(model, data, lambda m, d, t: mj_bias(m, d)[:7] + pd_torque(d.qpos[:7], d.qvel[:7], PANDA_HOME, np.zeros(7), 100.0, 20.0), 2.0)
    assert not hold["diverged"] and np.abs(hold["q"][-1] - PANDA_HOME).max() < 1e-3
    model, data = load_panda(torque_control=True)
    sag = simulate(model, data, lambda m, d, t: pd_torque(d.qpos[:7], d.qvel[:7], PANDA_HOME, np.zeros(7), 100.0, 20.0), 2.0)
    assert np.abs(sag["q"][-1] - PANDA_HOME).max() > 0.01

def test_default_load_panda_is_unchanged():
    model, _ = load_panda()
    assert model.nu == 8 and model.actuator_biastype[0] != mujoco.mjtBias.mjBIAS_NONE

def test_simulate_survives_a_violent_controller_and_reports_a_broken_one(capfd):
    model, data = load_panda(torque_control=True)
    wild = simulate(model, data, lambda m, d, t: 1e6 * (d.qpos[:7] - PANDA_HOME) + 1e5 * d.qvel[:7], 1.0)   # positive feedback
    assert np.all(np.isfinite(wild["q"])) and np.abs(wild["tau"]).max() <= max(PANDA_TORQUE_LIMITS) + 1e-9
    model, data = load_panda(torque_control=True)
    broken = simulate(model, data, lambda m, d, t: np.full(7, np.nan) if t > 0.1 else np.zeros(7), 1.0)
    assert broken["diverged"] and broken["t_diverged"] == pytest.approx(0.1, abs=0.01)
    assert np.all(np.isfinite(broken["q"])) and np.all(np.isfinite(broken["tau"])) and broken["t"][-1] < 0.2
    assert capfd.readouterr().err == ""

def test_task_inertia_and_nullspace_projector():
    model, data = load_panda(torque_control=True); chain = panda_chain(model)
    M, J = mj_mass_matrix(model, data)[:7, :7], jacobian(chain, PANDA_HOME)
    L = task_inertia(J, M)
    assert np.allclose(L, L.T) and np.all(np.linalg.eigvalsh(L) > 0)
    N = nullspace_projector(J, M)
    assert np.allclose(J @ np.linalg.solve(M, N @ rng.normal(size=7)), 0, atol=1e-6)      # no task acceleration

def test_task_space_functions_stay_finite_at_a_singularity():
    J = np.vstack([jacobian_planar([0.3, 0.0], [1, 1]), np.zeros((0, 2))])                # straight arm: rank 1
    M = arm2_mass_matrix(np.array([0.3, 0.0]), Arm2Params())
    assert np.all(np.isfinite(task_inertia(J, M))) and np.all(np.isfinite(operational_space_torque(J, M, np.zeros(2), np.array([1.0, 1.0]))))

def test_impedance_control_displaces_by_force_over_stiffness():
    model, data = load_panda(torque_control=True); chain = panda_chain(model)
    _, T_goal = fk(chain, PANDA_HOME); K, D, F = np.array([400.0] * 3 + [40.0] * 3), np.array([40.0] * 3 + [4.0] * 3), 8.0
    hand = model.body("hand").id
    def ctrl(m, d, t):
        q, qd = d.qpos[:7], d.qvel[:7]; Jq = jacobian(chain, q)
        d.xfrc_applied[hand, 0] = F if t > 0.5 else 0.0                 # push the hand along world x
        return impedance_torque(Jq, pose_error(fk(chain, q)[1], T_goal), Jq @ qd, K, D, mj_bias(m, d)[:7])
    log = simulate(model, data, ctrl, 3.0)
    dx = fk(chain, log["q"][-1])[1][0, 3] - T_goal[0, 3]
    assert not log["diverged"] and dx == pytest.approx(F / K[0], rel=0.15)
```
Add the pasted-source test for `r101.control.__all__` (after geometry, kinematics with `_body_offset`, and dynamics), comparing `computed_torque`, `task_inertia` and `impedance_torque`.

- [ ] **Step 2: Run; they fail** — `.venv/bin/python -m pytest -q tests/test_control.py` → `No module named 'r101.control'`

- [ ] **Step 3: Implement.** `load_panda(torque_control=True)` edits the model through `MjSpec` before compiling: the seven arm actuators become plain motors (gain 1, no bias) with the torque limits as control range. In the impedance test the pose error convention is `pose_error(T_current, T_goal)` from `r101.kinematics` (goal minus current), so `K pose_err` pulls toward the goal; keep the sign consistent with that function rather than redefining it.

- [ ] **Step 4: Run; they pass** — `.venv/bin/python -m pytest -q tests` (whole suite, pristine).

- [ ] **Step 5: Commit** — `git add r101/control.py r101/robots.py tests/test_control.py && git commit -m "Control: PID, computed torque, task-space and impedance control, Panda torque loop"`

---

### Task 3: `r101.optimal` — LQR, iLQR and sampling-based MPC

**Files:**
- Create: `r101/optimal.py`, `tests/test_optimal.py`

**Interfaces:**
- Consumes: Task 1 (`rk4_step`, `cartpole_dynamics`, `CartPoleParams`, `wrap_angle`).
- Produces (`r101.optimal`), where `F(x, u) -> x_next` is a discrete-time step and `F_batch(X (K,n), U (K,m)) -> (K,n)` its batched form:
  - `discretize(f, dt) -> F` using `rk4_step`; works for batched `f`.
  - `linearize(F, x, u, eps=1e-5) -> (A (n,n), B (n,m))` by central differences.
  - `lqr_infinite(A, B, Q, R, tol=1e-10, max_iters=100000) -> (K (m,n), P (n,n))`, control law `u = -K x`. Raises `ValueError("R must be positive definite")` or `ValueError("Riccati iteration did not converge: is (A, B) stabilisable?")`.
  - `lqr_finite(A, B, Q, R, Qf, N) -> (K (N,m,n), P (N+1,n,n))`.
  - `rollout(F, x0, U) -> X (N+1, n)`.
  - `quadratic_cost(X, U, Q, R, Qf, x_goal, angle_indices=()) -> float | (K,)`: `Σ ½ eᵀQe + ½ uᵀRu + ½ e_NᵀQf e_N` with `e = x − x_goal`, the components in `angle_indices` wrapped; accepts one trajectory or a batch `(K, N+1, n)`, `(K, N, m)`.
  - `ilqr(F, x0, U0, Q, R, Qf, x_goal, angle_indices=(), iters=100, reg=1e-3, tol=1e-6, u_limit=None) -> (X, U, info)` with `info = {"costs": list, "X_history": list of (N+1,n), "converged": bool, "K": (N,m,n)}`; finite-difference linearisation, backward pass with regularisation that grows on failure, forward pass with a backtracking line search, `u` clipped to ±`u_limit` in the forward pass.
  - `random_shooting(F_batch, cost, x0, horizon, n_samples, sigma, rng, u_limit=None) -> (U (N,m), info)`, `cem(F_batch, cost, x0, horizon, n_samples, n_elite, iters, sigma, rng, u_limit=None) -> (U, info)` (returns the best sequence seen; `info["costs"]` is the best cost so far after each iteration), `mppi(F_batch, cost, x0, U_nominal, n_samples, sigma, lam, rng, u_limit=None) -> (U_new (N,m), info)` with `cost(X (K,N+1,n), U (K,N,m)) -> (K,)` and `info = {"costs": (K,), "weights": (K,), "X": (K,N+1,n), "U": (K,N,m)}`.
  - `mppi_weights(costs, lam) -> (K,)`: `exp(−(c − min c)/lam)` normalised.

- [ ] **Step 1: Write the failing tests** (`tests/test_optimal.py`)

```python
import numpy as np, pytest
from r101.dynamics import CartPoleParams, cartpole_dynamics
from r101.geometry import wrap_angle
from r101.optimal import *
rng = np.random.default_rng(0)
DT = 0.02
F = discretize(lambda x, u: cartpole_dynamics(x, u), DT)
F1 = lambda x, u: F(x, u[..., 0])                                       # controls carry a trailing axis of size m = 1

def test_linearize_is_exact_for_a_linear_system():
    A0, B0 = rng.normal(size=(3, 3)), rng.normal(size=(3, 2))
    A, B = linearize(lambda x, u: A0 @ x + B0 @ u, rng.normal(size=3), rng.normal(size=2))
    assert np.allclose(A, A0, atol=1e-8) and np.allclose(B, B0, atol=1e-8)

def test_lqr_infinite_solves_the_riccati_equation_and_stabilises():
    A, B = linearize(F1, np.zeros(4), np.zeros(1)); Q, R = np.diag([1.0, 10.0, 0.1, 0.1]), np.array([[0.1]])
    K, P = lqr_infinite(A, B, Q, R)
    residual = Q + A.T @ P @ A - A.T @ P @ B @ np.linalg.solve(R + B.T @ P @ B, B.T @ P @ A) - P
    assert np.abs(residual).max() < 1e-6 and np.abs(np.linalg.eigvals(A - B @ K)).max() < 1
    assert np.abs(np.linalg.eigvals(A)).max() > 1                        # the open loop is unstable

def test_lqr_rejects_problems_it_cannot_solve():
    with pytest.raises(ValueError, match="positive definite"):
        lqr_infinite(np.eye(2), np.ones((2, 1)), np.eye(2), np.array([[0.0]]))
    with pytest.raises(ValueError, match="did not converge"):
        lqr_infinite(np.diag([2.0, 0.5]), np.array([[0.0], [1.0]]), np.eye(2), np.eye(1), max_iters=2000)   # unstable mode not controllable

def test_finite_horizon_gain_approaches_the_infinite_horizon_gain():
    A, B = linearize(F1, np.zeros(4), np.zeros(1)); Q, R = np.eye(4), np.eye(1)
    K_inf, P_inf = lqr_infinite(A, B, Q, R); K, P = lqr_finite(A, B, Q, R, Q, 2000)
    assert np.allclose(P[-1], Q) and np.allclose(K[0], K_inf, atol=1e-6) and K.shape == (2000, 1, 4)

def test_lqr_balances_the_nonlinear_cartpole():
    A, B = linearize(F1, np.zeros(4), np.zeros(1)); K, _ = lqr_infinite(A, B, np.diag([1.0, 10.0, 0.1, 0.1]), np.array([[0.1]]))
    x = np.array([0.0, 0.25, 0.0, 0.0])
    for _ in range(500):
        x = F1(x, -K @ x)
    assert np.abs(x).max() < 1e-2

def test_ilqr_matches_lqr_on_a_linear_problem():
    A, B = np.array([[1.0, 0.1], [0.0, 1.0]]), np.array([[0.005], [0.1]]); Q, R, N = np.eye(2), np.eye(1), 50
    x0 = np.array([1.0, 0.0]); K, P = lqr_finite(A, B, Q, R, Q, N)
    X, U, info = ilqr(lambda x, u: A @ x + B @ u, x0, np.zeros((N, 1)), Q, R, Q, np.zeros(2))
    assert info["costs"][-1] == pytest.approx(0.5 * x0 @ P[0] @ x0, rel=1e-6) and len(info["costs"]) <= 4

def test_ilqr_swings_the_cartpole_up():
    N, x0 = 150, np.array([0.0, np.pi, 0.0, 0.0])
    Q, R, Qf = np.diag([0.1, 0.1, 0.01, 0.01]), np.array([[0.01]]), np.diag([100.0, 500.0, 10.0, 10.0])
    X, U, info = ilqr(F1, x0, 0.1 * rng.normal(size=(N, 1)), Q, R, Qf, np.zeros(4), angle_indices=(1,), iters=200, u_limit=20.0)
    assert abs(wrap_angle(X[-1, 1])) < 0.05 and abs(X[-1, 3]) < 0.3 and np.abs(U).max() <= 20.0 + 1e-9
    assert all(b <= a + 1e-9 for a, b in zip(info["costs"], info["costs"][1:]))                # never gets worse

def test_quadratic_cost_ignores_full_turns():
    Q, R = np.eye(4), np.eye(1); X = np.zeros((1, 3, 4)); X2 = X.copy(); X2[..., 1] += 2 * np.pi
    assert quadratic_cost(X, np.zeros((1, 2, 1)), Q, R, Q, np.zeros(4), (1,)) == pytest.approx(quadratic_cost(X2, np.zeros((1, 2, 1)), Q, R, Q, np.zeros(4), (1,)))

def test_mppi_weights_are_finite_and_favour_low_cost():
    for costs in (np.zeros(8), 1e6 + rng.normal(size=8), np.array([0.0, 1e12, np.inf])):
        for lam in (1e-9, 1.0, 1e9):
            w = mppi_weights(costs, lam)
            assert np.all(np.isfinite(w)) and w.sum() == pytest.approx(1.0) and w.argmax() == costs.argmin()

def test_mppi_swings_up_and_holds_the_cartpole():
    cost = lambda X, U: quadratic_cost(X, U, np.diag([1.0, 10.0, 0.1, 0.1]), np.array([[0.01]]), np.diag([10.0, 100.0, 1.0, 1.0]), np.zeros(4), (1,))
    r, x, U = np.random.default_rng(1), np.array([0.0, np.pi, 0.0, 0.0]), np.zeros((50, 1))
    thetas = []
    for _ in range(400):
        U, _ = mppi(F1, cost, x, U, n_samples=512, sigma=4.0, lam=1.0, rng=r, u_limit=20.0)
        x = F1(x, U[0]); U = np.vstack([U[1:], U[-1:]]); thetas.append(abs(wrap_angle(x[1])))
    assert max(thetas[-50:]) < 0.2

def test_shooting_and_cem_return_no_worse_than_zero_control():
    cost = lambda X, U: quadratic_cost(X, U, np.eye(4), np.eye(1) * 0.01, np.eye(4), np.zeros(4), (1,))
    x0 = np.array([0.0, 0.3, 0.0, 0.0]); zero = cost(rollout(F1, x0, np.zeros((30, 1)))[None], np.zeros((1, 30, 1)))[0]
    U1, _ = random_shooting(F1, cost, x0, 30, 256, 5.0, np.random.default_rng(0)); U2, i2 = cem(F1, cost, x0, 30, 256, 32, 5, 5.0, np.random.default_rng(0))
    c1, c2 = (cost(rollout(F1, x0, U)[None], U[None])[0] for U in (U1, U2))
    assert c1 < zero and c2 < zero
    assert all(b <= a + 1e-9 for a, b in zip(i2["costs"], i2["costs"][1:]))     # best cost so far, one entry per CEM iteration
```
Add the pasted-source test for `r101.optimal.__all__` (after geometry and dynamics), comparing `lqr_infinite` and `mppi_weights`.

- [ ] **Step 2: Run; they fail** — `.venv/bin/python -m pytest -q tests/test_optimal.py` → `No module named 'r101.optimal'`

- [ ] **Step 3: Implement.** If `test_ilqr_swings_the_cartpole_up` or `test_mppi_swings_up_and_holds_the_cartpole` cannot pass with the horizon, weights and sample counts written in the tests, keep the algorithms standard (no task-specific tricks) and change only those hyperparameters in the test, recording in the report what was tried and the final values; the acceptance conditions (final angle, hold, monotone cost) stay. Each of the two tests must run in under 20 seconds.

- [ ] **Step 4: Run; they pass** — `.venv/bin/python -m pytest -q tests` (whole suite, pristine).

- [ ] **Step 5: Commit** — `git add r101/optimal.py tests/test_optimal.py && git commit -m "Optimal control: LQR, iLQR, random shooting, CEM and MPPI"`

---

### Tasks 4–8: Parts 5, 6, 7, 8 and 9 (five independent tasks, run in parallel after Tasks 1–3)

**Files (per Part N):**
- Create: `tools/notebook_builder/nb2/secNN_<slug>.py`, `tools/manim_scenes/partNN_<slug>.py`, `videos/partNN.{mp4,srt,vtt}`
- Slugs: `sec05_dynamics`/`part05_dynamics`, `sec06_feedback`/`part06_feedback`, `sec07_task_space`/`part07_task_space`, `sec08_lqr`/`part08_lqr`, `sec09_mpc`/`part09_mpc`
- Task 4 also creates `tools/notebook_builder/nb2/__init__.py` and `nb2/sec00_setup.py`, and adds notebook 2 to `assemble.NOTEBOOKS` as `2: ("02_physics_and_control.ipynb", ["nb2.sec00_setup", "nb2.sec05_dynamics", "nb2.sec06_feedback", "nb2.sec07_task_space", "nb2.sec08_lqr", "nb2.sec09_mpc"])`.

**Interfaces:**
- Consumes: Tasks 1–3 and everything from the notebook 1 plan.
- Produces: `CELLS`, `PART`, scene class `PartNN`, the three video files.

**Part work order:**

- [ ] Read the spec's row for the Part, the "Notes for the next Part authors" and the two Part 2 files named in Global Constraints.
- [ ] Write the section: header, `video(N)`, then sections that each go intuition → maths → `src(...)` or inline code → experiment → "what to notice"; at least two quizzes, at least one exercise; an "On a real robot" box; takeaways and a bridge to the next Part. The setup cell of notebook 2 imports from `r101` what earlier notebooks taught (`from r101.geometry import *`, `from r101.kinematics import *`), since those functions are not redefined here.
- [ ] Assemble and execute both variants: `.venv/bin/python tools/notebook_builder/assemble.py 2 --out scratch/nb2.ipynb && .venv/bin/python tools/notebook_builder/run_nb.py scratch/nb2.ipynb scratch/nb2.out.ipynb`, then the same with `--solutions`; 0 errors; every exercise prints PASS in the solutions variant; then once more with `--fast --device cpu`.
- [ ] Write the scene: title card, hook question, three or four acts, takeaway, `loop_outro(self, N)`; 450–800 narration words; everything on screen computed with `r101`.
- [ ] Preview render, contact sheet inspected tile by tile, `qa_audio` with 0 flagged clips, `pytest -q tests` pristine, duration 3–5 minutes.
- [ ] Final render (`render.py --final N`); commit the section, the scene and `videos/partNN.*`.

**Part 5 · Dynamics and simulation.** Sections: 5.1 the pendulum from Newton and from Lagrange (`src("dynamics", "PendulumParams", "pendulum_dynamics", "pendulum_energy")`; phase portrait); 5.2 simulation is integration (`src("dynamics", "euler_step", "semi_implicit_euler_step", "rk4_step")`; energy against time for the three integrators; error against step size on log axes); 5.3 the manipulator equation for the two-link arm (`src("dynamics", "Arm2Params", "arm2_mass_matrix", "arm2_coriolis", "arm2_gravity", "arm2_forward_dynamics")`; the mass matrix entries plotted against the elbow angle; a falling arm as a clip); 5.4 checking our equations against MuJoCo (`load_arm2`, `mj_mass_matrix`, `mj_bias`; the same comparison on the Panda's 7 × 7 mass matrix as a heat map); 5.5 inverse dynamics and what the motors must supply (`arm2_inverse_dynamics`; torque needed to hold poses); 5.6 what a physics engine does each step, and contact (a box dropped and slid on a plane in MuJoCo with three friction values; the friction cone); 5.7 the cart-pole (`src("dynamics", "CartPoleParams", "cartpole_dynamics")`; free fall from near upright as a clip) — the system returns in Parts 8, 9, 14 and 20. Quizzes: why explicit Euler gains energy; what the off-diagonal term of M(q) means physically; which terms vanish when the arm is at rest. Exercises: `5.1` `my_rk4_step(f, x, u, dt)`; `5.2` `holding_torque(q, p)` (the torque that holds the arm still, tested against `arm2_gravity`). Video acts: F = ma becomes M(q) q̈ + C + g = τ on the two-link arm; "felt inertia" changing as the arm folds; the phase portrait where Euler spirals out and the semi-implicit step stays on the level set; one simulator step as a pipeline.

**Part 6 · Feedback control.** Sections: 6.1 open loop fails (replay a torque profile on an arm whose mass is 10% off); 6.2 P control on one joint as a spring, PD as a spring and damper (`src("control", "PID")`; step responses for three damping ratios; choosing gains from natural frequency and damping ratio); 6.3 gravity makes the spring sag; the integral term and its windup (`i_limit`); 6.4 gravity compensation, the model-based alternative (`src("control", "pd_torque")`; two-link arm and Panda with `load_panda(torque_control=True)` and `simulate`; hold and move between poses as clips); 6.5 computed torque (`src("control", "computed_torque")`; tracking a fast trajectory with PD + gravity against computed torque; error plots); 6.6 what breaks it: torque limits (`saturate`), a 20 ms delay, sensor noise amplified by the derivative term, a 20% model error. Quizzes: which term removes steady-state error and at what cost; what happens to a critically damped joint when the payload doubles; why derivative gain amplifies noise. Exercises: `6.1` `pd_gains(natural_frequency, damping_ratio, inertia)`; `6.2` `gravity_compensated_pd(q, qd, q_des, kp, kd, gravity)`. Video acts: a virtual spring and damper pulling a joint to its target; three step responses; sag under gravity and its two fixes; computed torque turning the arm into unit masses; the block diagram.

**Part 7 · Task-space and impedance control.** Sections: 7.1 a force at the hand is a torque at the joints (`τ = Jᵀ F` from virtual work; verified by pushing the two-link arm's tip in MuJoCo and reading joint torques); 7.2 Cartesian PD through Jᵀ on the Panda (hand to a target; the path is not a straight line); 7.3 operational-space control (`src("control", "task_inertia", "operational_space_torque")`; the hand now moves in a straight line; the task inertia ellipse); 7.4 redundancy again: a posture task in the null space (`src("control", "nullspace_projector")`; the elbow swings while the hand holds); 7.5 impedance control (`src("control", "impedance_torque")`; push the hand with a force and measure the displacement, F/K; stiff along one axis and soft along another); 7.6 contact: a wall in the scene, a position-controlled arm against an impedance-controlled arm, contact force traces; wiping the table with a force target along the normal and motion along the surface. Quizzes: why Jᵀ and not J⁻¹ maps forces; what low stiffness buys in contact; what the null-space projector guarantees. Exercises: `7.1` `jacobian_transpose_torque(J, F)`; `7.2` `stiffness_for_deflection(force, max_deflection)` followed by running the simulation to check it. Video acts: a force arrow at the hand decomposed into joint torques; a virtual spring from hand to target; stiff against soft contact with force traces; the elbow moving in the null space.

**Part 8 · Optimal control: LQR and iLQR.** Sections: 8.1 from "choose gains" to "choose a cost"; the cost-to-go and Bellman's equation, with the link to value functions in RL; 8.2 the linear-quadratic case solved by hand in one dimension, then the Riccati recursion (`src("optimal", "lqr_finite", "lqr_infinite")`; gains converging backwards in time); 8.3 linearising the cart-pole about upright (`src("optimal", "discretize", "linearize")`; eigenvalues show the instability); 8.4 LQR balances the cart-pole (clip; the effect of Q and R; the cost-to-go as a quadratic bowl over two state dimensions); 8.5 where LQR stops working: the region of attraction measured on a grid of initial angles and velocities; 8.6 iLQR: linearise along a trajectory, backward pass, forward pass with a line search (`src("optimal", "rollout", "quadratic_cost", "ilqr")`; swing-up as a clip; the trajectory after iterations 1, 3, 10 and the last; cost against iteration); 8.7 swing up with iLQR, catch with LQR. Quizzes: what happens to the gain when R is multiplied by 100; why the value function of LQR is quadratic; why iLQR needs a line search. Exercises: `8.1` `riccati_step(A, B, Q, R, P)` returning `(K, P_prev)`; `8.2` `region_of_attraction_edge(K, thetas)` returning the largest initial angle that LQR recovers from. Video acts: gains from a cost; quadratic bowls propagating backwards in time; the cart-pole balancing and where it fails; iLQR iterations bending a trajectory into a swing-up.

**Part 9 · MPC and MPPI.** Sections: 9.1 an open-loop plan meets a disturbance (the iLQR swing-up with a push halfway); 9.2 receding-horizon control: plan, take one step, plan again (iLQR-MPC warm-started from the shifted plan; it recovers from the push); 9.3 planning without gradients: random shooting (`src("optimal", "random_shooting")`); 9.4 CEM refits the sampling distribution (`src("optimal", "cem")`); 9.5 MPPI: a weighted average of noisy rollouts (`src("optimal", "mppi_weights", "mppi")`; the fan of sampled rollouts coloured by cost at one time step; the effect of temperature, samples and horizon as three small sweeps); 9.6 a cost no gradient method likes: the two-link arm reaching round a circular obstacle with a collision indicator in the cost (kinematic arm, joint-velocity inputs); 9.7 planning online against learning a policy offline — the bridge to Part 14, and the note that Part 20 replaces the simulator inside MPPI with a learned model. Quizzes: what the temperature does at its two extremes; why MPC is feedback although each plan is open loop; why the horizon cannot be made arbitrarily short. Exercises: `9.1` `my_mppi_weights(costs, lam)`; `9.2` `shift_plan(U)` for the warm start. Video acts: the horizon window sliding along time; a fan of sampled rollouts coloured by cost, weights collapsing onto the good ones; a push and the recovery; the obstacle case.

---

### Task 9: Notebook 2 integration and push

**Files:**
- Create: `02_physics_and_control.ipynb`
- Modify: `README.md` (mark Parts 5–9 as available)

- [ ] **Step 1:** `.venv/bin/python -m pytest -q tests` including the slow notebook tests (which now cover notebook 2 through `assemble.NOTEBOOKS`): all pass.
- [ ] **Step 2:** `.venv/bin/python tools/notebook_builder/assemble.py 2 && .venv/bin/python tools/notebook_builder/run_nb.py 02_physics_and_control.ipynb 02_physics_and_control.ipynb` → `0 errors`; file under 15 MB; a run with `R101_DEVICE=cpu` and 8 threads takes under 5 minutes.
- [ ] **Step 3:** `.venv/bin/python tools/manim_scenes/render.py --final --jobs 5 5 6 7 8 9 && .venv/bin/python tools/manim_scenes/qa_audio.py 5 6 7 8 9` → five videos, each 3–5 minutes and under 15 MB, with video, audio and subtitle streams; 0 flagged clips.
- [ ] **Step 4:** Update the README table; commit; push `build`; fast-forward and push `main` after the plan's final review.
