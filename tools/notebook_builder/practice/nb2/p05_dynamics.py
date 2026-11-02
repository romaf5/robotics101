"""Practice · Part 5 · Dynamics and simulation: six tasks, from measuring an integrator's order to weighing a payload
from the torques of a moving arm."""
from common import md, code, practice_cells

PART = 5
CELLS = []

CELLS.append(md(r"""
---
# Part 5 · Dynamics and simulation

**What Part 5 taught** (`02_physics_and_control.ipynb`, Part 5): a state $x$ (positions and velocities) and a
model $\dot x = f(x, u)$; Lagrange's recipe (write $T$ and $V$ in the coordinates, then
$\frac{d}{dt}\frac{\partial L}{\partial \dot q_i} - \frac{\partial L}{\partial q_i}$ = the applied force) gives
the manipulator equation $M(q)\ddot q + C(q,\dot q)\dot q + g(q) = \tau$, whose $M$ is the kinetic energy
$T = \tfrac12 \dot q^\top M \dot q$. A simulator integrates the forward dynamics $\ddot q = M^{-1}(\tau - C\dot q - g)$:
explicit Euler gains energy, semi-implicit Euler (velocity first, then position with the new velocity) does not
drift and is MuJoCo's default, RK4 is fourth order. Inverse dynamics, $\tau = M\ddot q + C\dot q + g$, needs no
inverse. MuJoCo agrees with the hand-derived arm and cart-pole to rounding error.

Conventions, as in the main notebook: the pendulum's $\theta = 0$ hangs down; the two-link arm's $q_1$ is measured
from the x axis and $q_2$ from link 1, counter-clockwise, gravity along $-y$; the cart-pole's state is
$[p, \theta, \dot p, \dot\theta]$ with $\theta = 0$ upright and positive counter-clockwise (the point mass at
$(p - l\sin\theta,\ l\cos\theta)$). SI units.
"""))

CELLS.append(code(r"""
from r101.dynamics import (euler_step, rk4_step, semi_implicit_euler_step, PendulumParams, pendulum_dynamics,
                           pendulum_energy, Arm2Params, arm2_mass_matrix, arm2_coriolis, arm2_gravity,
                           arm2_forward_dynamics, arm2_inverse_dynamics, arm2_energy, CartPoleParams,
                           cartpole_dynamics, cartpole_energy, mj_mass_matrix, mj_bias)
from r101.robots import load_arm2, load_cartpole
"""))

# ------------------------------------------------------------------------------------------------------ P5.1
CELLS += practice_cells("P5.1", "The order of an integrator, without the exact answer", 1, "measure",
    r"""
Section 5.2 measured each integrator's order against a reference run with a tiny step. Here is a way that needs no
reference at all, which is what you have when you test a simulator of a system nobody can solve: run the same
simulation with the step `dt`, `dt / 2` and `dt / 4`, and look at how the **differences between the runs** shrink.

Write `measured_order(step, f, x0, dt, seconds)`.

* **Receives** `step`, an integrator with the signature of `euler_step` and `rk4_step`: `step(f, x, u, dt)` returns
  the next state; `f(x, u)`, a model; `x0`, the initial state; the step `dt` and the duration `seconds` (s). The
  input is `u = 0.0` throughout.
* Run three simulations from `x0`: `n = round(seconds / dt)` steps of `dt`, `2 n` steps of `dt / 2` and `4 n` steps
  of `dt / 4`, so that all three end at the same moment. Compare their final states.
* **Returns** the measured order, a number (it should come out close to a whole number for a smooth system and
  small steps: 1 for Euler, 4 for RK4).

The tests also hand your function two integrators the Part never showed, and check that you find their orders.
""",
    r"""
def measured_order(step, f, x0, dt, seconds):
    # YOUR CODE HERE: three runs, two differences, one number
    raise NotImplementedError
""",
    r"""
def _tests(fn):
    pend = PendulumParams()
    f = lambda x, u: pendulum_dynamics(x, u, pend)
    x0 = np.array([1.0, 0.0])

    def heun_step(f, x, u, dt):                       # two integrators the Part did not show
        k1 = f(x, u)
        return x + dt / 2 * (k1 + f(x + dt * k1, u))

    def kutta3_step(f, x, u, dt):
        k1 = f(x, u)
        k2 = f(x + dt / 2 * k1, u)
        return x + dt / 6 * (k1 + 4 * k2 + f(x - dt * k1 + 2 * dt * k2, u))

    got = fn(euler_step, f, x0, 0.002, 2.0)
    assert got is not None, "return the measured order, one number"
    assert np.ndim(got) == 0, f"return one number, got something of shape {np.shape(got)}"
    got = float(got)
    if np.isclose(got, 2.0, atol=0.1):
        raise AssertionError("Euler's order came out near 2, the ratio of the two differences: the order is the power "
                             "of 2 that ratio is, its logarithm in base 2")
    if np.isclose(got, 0.7056, atol=0.03):
        raise AssertionError("the natural logarithm of the ratio: the step is halved, so take the logarithm in base 2")
    if np.isclose(got, 1.5969, atol=0.03):
        raise AssertionError("1.6 for Euler: the run at dt / 4 was used as if it were exact. It has an error of its "
                             "own, half that of the dt / 2 run: compare consecutive runs, (dt, dt / 2) and "
                             "(dt / 2, dt / 4)")
    assert abs(got - 1.0) < 0.1, f"explicit Euler is first order: expected about 1.0, got {got:.3f}"
    for name, step, dt, want in [("Heun's method", heun_step, 0.005, 2),
                                 ("Kutta's third-order method", kutta3_step, 0.02, 3),
                                 ("RK4", rk4_step, 0.02, 4)]:
        got = float(fn(step, f, x0, dt, 2.0))
        assert abs(got - want) < 0.1, f"{name} with dt = {dt}: expected an order of about {want}, got {got:.3f}"
    got = float(fn(rk4_step, f, x0, 0.03, 2.0))       # 2 / 0.03 is not a whole number of steps
    assert abs(got - 4) < 0.15, (
        f"RK4 with dt = 0.03 for 2 s: expected about 4, got {got:.3f}. Do all three runs end at the same moment? "
        "round(seconds / dt) steps of dt, then twice and four times as many of the smaller steps")
""",
    [r"""If the error of a run with step $h$ is about $C h^p$, the difference between the runs with $h$ and $h/2$ is
about $C h^p (1 - 2^{-p})$. Write the same for the runs with $h/2$ and $h/4$ and divide.""",
     r"""The ratio of the two differences is $2^p$, whatever $C$ is. So
$p = \log_2 \frac{|x_h - x_{h/2}|}{|x_{h/2} - x_{h/4}|}$, with $|\cdot|$ the norm of the difference of the final
states (`np.linalg.norm`).""",
     r"""A helper `run(h, steps)` that applies `x = step(f, x, 0.0, h)` `steps` times from `np.array(x0, float)`.
With `n = round(seconds / dt)`: `a, b, c = run(dt, n), run(dt / 2, 2 * n), run(dt / 4, 4 * n)`, then
`np.log2(np.linalg.norm(a - b) / np.linalg.norm(b - c))`."""],
    r"""
def measured_order(step, f, x0, dt, seconds):
    def run(h, steps):
        x = np.array(x0, dtype=float)
        for _ in range(steps):
            x = step(f, x, 0.0, h)
        return x

    n = round(seconds / dt)                                   # the same end time for all three runs
    a, b, c = run(dt, n), run(dt / 2, 2 * n), run(dt / 4, 4 * n)
    # each halving of the step divides the difference between consecutive runs by 2 ** order
    return np.log2(np.linalg.norm(a - b) / np.linalg.norm(b - c))
""", "measured_order")

# ------------------------------------------------------------------------------------------------------ P5.2
CELLS += practice_cells("P5.2", "What the cart-pole keeps", 1, "derive and verify",
    r"""
In 5.7 the cart slid although nothing pushed it, and the common centre of mass stayed put. Behind that is a
conserved quantity. The cart's position $p$ does not appear in the cart-pole's Lagrangian $L = T - V$ (only its
rate $\dot p$ does), so Lagrange's equation for $p$ reads

$$\frac{d}{dt}\,\frac{\partial L}{\partial \dot p} = u .$$

The quantity $\partial L / \partial \dot p$ is the **horizontal momentum** of cart and pole together. Derive it on
paper from the cart-pole's kinetic energy (5.7 and the top of `r101/dynamics.py` give $T$; or read it off the $p$
equation of 5.7, which is its time derivative), then write `cartpole_momentum(x, params)`.

* **Receives** `x`, a state $[p, \theta, \dot p, \dot\theta]$ or a batch of them, shape `(..., 4)`; `params`, a
  `CartPoleParams`.
* **Returns** the horizontal momentum (kg·m/s), one number per state, shape `(...)`.

The tests simulate the cart-pole: with no force the momentum must stay constant, and with a force it must change by
exactly the impulse $\int u\,dt$ the force delivered.
""",
    r"""
def cartpole_momentum(x, params=CartPoleParams()):
    x = np.asarray(x, dtype=float)
    # YOUR CODE HERE
    raise NotImplementedError
""",
    r"""
def _tests(fn):
    cp = CartPoleParams(mc=1.2, mp=0.3, l=0.7)
    x = np.array([0.2, 0.7, 1.3, -2.1])
    got = fn(x, cp)
    assert got is not None, "return the momentum, one number per state"
    assert np.ndim(got) == 0, f"for one state return one number, got shape {np.shape(got)}"
    got = float(got)
    known = {1.6127: "the cross term has the wrong sign: the point mass moves at p_dot - l cos(theta) theta_dot "
                     "horizontally, so the pole's swing subtracts from the cart's motion when cos(theta) > 0",
             1.5600: "that is the cart's momentum alone, mc p_dot: the pole's point mass moves too, and it is "
                     "carried by the cart",
             1.9500: "(mc + mp) p_dot treats the pole's mass as if it moved with the cart; it also swings, with the "
                     "horizontal velocity - l cos(theta) theta_dot relative to the cart",
             2.2341: "a sine where a cosine belongs: the point mass is at p - l sin(theta), so its horizontal "
                     "velocity is p_dot - l cos(theta) theta_dot"}
    for wrong, message in known.items():
        if np.isclose(got, wrong, atol=2e-4):
            raise AssertionError(message)
    assert np.isclose(got, 2.287295, atol=1e-5), f"at x = {x} expected 2.2873 kg m/s, got {got:.5f}"
    try:
        batch = fn(np.stack([x, np.zeros(4), [0.0, 0.0, 0.0, 1.0]]), cp)
    except IndexError as error:
        raise AssertionError(f"a batch of states, shape (3, 4), raised IndexError: {error}. Take the components "
                             "from the last axis, x[..., 1] and so on, so that one state and a batch both work"
                             ) from None
    assert np.shape(batch) == (3,), f"a batch of 3 states: return 3 momenta, got shape {np.shape(batch)}"
    assert np.isclose(np.asarray(batch, dtype=float)[0], got), (
        "the batch's first momentum differs from the single state's")

    dt, f = 1e-3, lambda x, u: cartpole_dynamics(x, u, cp)
    x, start, worst = np.array([0.0, 2.5, 0.4, -3.0]), None, 0.0           # 1. no force: conserved
    for k in range(2000):
        x = rk4_step(f, x, 0.0, dt)
        now = float(fn(x, cp))
        start = now if start is None else start
        worst = max(worst, abs(now - start))
    assert worst < 1e-8, f"with no force the momentum drifted by {worst:.2e} over 2 s of swinging: it is not conserved"
    rng = np.random.default_rng(0)                                 # 2. a force: momentum changes by the impulse
    x, impulse = np.array([0.1, -0.4, 0.0, 1.5]), 0.0
    before = float(fn(x, cp))
    for k in range(1500):
        u = 3.0 * rng.normal()                                              # held constant over each step
        x, impulse = rk4_step(f, x, u, dt), impulse + u * dt
    change = float(fn(x, cp)) - before
    assert abs(change - impulse) < 1e-8, (
        f"a random force delivered an impulse of {impulse:.5f} N s in 1.5 s; the momentum changed by {change:.5f}")
""",
    [r"""Only the kinetic energy depends on $\dot p$. The point mass sits at $(p - l\sin\theta,\ l\cos\theta)$:
differentiate that to get its velocity, then write $T$ = the cart's $\tfrac12 m_c \dot p^2$ plus the point mass's
$\tfrac12 m_p |v|^2$.""",
     r"""$T = \tfrac12 (m_c + m_p)\dot p^2 - m_p l \cos\theta\,\dot p\,\dot\theta + \tfrac12 m_p l^2 \dot\theta^2$.
Differentiate with respect to $\dot p$, treating $\theta$ and $\dot\theta$ as constants. Index the batch with
`x[..., 1]` and `x[..., 3]` and so on."""],
    r"""
def cartpole_momentum(x, params=CartPoleParams()):
    x = np.asarray(x, dtype=float)
    theta, p_dot, theta_dot = x[..., 1], x[..., 2], x[..., 3]
    # dT/d(p_dot): the cart and the point mass move together at p_dot, and the swing adds -l cos(theta) theta_dot
    return (params.mc + params.mp) * p_dot - params.mp * params.l * np.cos(theta) * theta_dot
""", "cartpole_momentum")

# ------------------------------------------------------------------------------------------------------ P5.3
CELLS += practice_cells("P5.3", "The simulator MuJoCo disagrees with", 2, "debug",
    r"""
A colleague wrote a simulator of the two-link arm with semi-implicit Euler, the integrator MuJoCo uses by default
(`mjINT_EULER`), so that the two should agree step for step. They do not: released from rest, its elbow falls the
wrong way, and left to swing the arm gains energy. The function below has **two bugs**. Delete its first line, run
the tests to see the symptoms, then find and fix both.

* **Receives** `q0`, `qd0` (joint angles and velocities, arrays of two), `torque` (a function: `torque(t, q, qd)`
  returns the two joint torques at time `t`, in N·m), `p` (an `Arm2Params`), the step `dt` (s) and the number of
  `steps`.
* **Returns** `(Q, QD)`: the joint angles and velocities at every step, both of shape `(steps + 1, 2)`, starting
  with `q0` and `qd0`.

The tests run MuJoCo's own model of the same arm (`load_arm2`) with the semi-implicit Euler integrator and the
same step, and compare. While your function runs they switch off `arm2_forward_dynamics` and
`semi_implicit_euler_step` (here and inside `r101`): the point is to find what is wrong in these lines.
""",
    r"""
def simulate_arm2(q0, qd0, torque, p, dt, steps):
    raise NotImplementedError("delete this line, run the tests, then find and fix the two bugs below")
    q, qd = np.array(q0, dtype=float), np.array(qd0, dtype=float)
    Q, QD = [q.copy()], [qd.copy()]
    for k in range(steps):
        tau = torque(k * dt, q, qd)
        M = arm2_mass_matrix(q, p)
        bias = arm2_coriolis(q, qd, p) + arm2_gravity(q, p)
        qdd = np.linalg.solve(M, tau) - bias           # forward dynamics: M qdd + bias = tau
        q = q + dt * qd                                # semi-implicit Euler: move the joints,
        qd = qd + dt * qdd                             # then update the velocities
        Q.append(q.copy())
        QD.append(qd.copy())
    return np.array(Q), np.array(QD)
""",
    r"""
def _tests(fn):
    p = Arm2Params(m1=1.2, m2=0.8, l1=0.9, l2=0.7, lc1=0.45, lc2=0.3, I1=0.08, I2=0.04)
    dt = 0.002

    def judge(q0, qd0, torque, steps):                # MuJoCo's semi-implicit Euler, the same arm and step
        model, data = load_arm2(p)
        model.opt.integrator, model.opt.timestep = mujoco.mjtIntegrator.mjINT_EULER, dt
        data.qpos[:], data.qvel[:] = q0, qd0
        Q, QD = [data.qpos.copy()], [data.qvel.copy()]
        for k in range(steps):
            data.ctrl[:] = torque(k * dt, data.qpos.copy(), data.qvel.copy())
            mujoco.mj_step(model, data)
            Q.append(data.qpos.copy())
            QD.append(data.qvel.copy())
        return np.array(Q), np.array(QD)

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

    def run(q0, qd0, torque, steps):
        out = switched_off(lambda: fn(np.array(q0, dtype=float), np.array(qd0, dtype=float), torque, p, dt, steps),
                           ["arm2_forward_dynamics", "semi_implicit_euler_step"],
                           "arm2_forward_dynamics and semi_implicit_euler_step are switched off in this task: find "
                           "what is wrong in the colleague's lines instead")
        assert out is not None and len(out) == 2, "return (Q, QD)"
        Q, QD = (np.asarray(a, dtype=float) for a in out)
        assert Q.shape == QD.shape == (steps + 1, 2), (
            f"{steps} steps: return Q and QD of shape ({steps + 1}, 2), got {Q.shape} and {QD.shape}")
        return Q, QD

    off = lambda t, q, qd: np.zeros(2)
    q0 = [0.4, -0.3]
    Q, QD = run(q0, [0.0, 0.0], off, 1)                                     # 1. one step from rest, motors off
    Qm, QDm = judge(q0, [0.0, 0.0], off, 1)
    assert np.allclose(Q[0], q0) and np.allclose(QD[0], 0), "the first rows must be q0 and qd0"
    assert np.allclose(QD[1], QDm[1], atol=1e-12), (
        f"after one step from rest with the motors off the velocities are {QD[1].round(6)}, MuJoCo's "
        f"{QDm[1].round(6)}. In one step of semi-implicit Euler the velocity gains dt times the acceleration at the "
        "start of the step: is that acceleration right? M qdd = tau - bias is solved for qdd, the whole right-hand "
        "side at once (a torque is not an acceleration)")
    assert not np.allclose(Q[1], q0), (
        "after one step from rest the joints have not moved at all: the position was updated with the velocity from "
        "before the step. Semi-implicit Euler updates the velocity first and moves with the new one")
    assert np.allclose(Q[1], Qm[1], atol=1e-12), f"after one step the angles are {Q[1]}, MuJoCo's {Qm[1]}"

    pd = lambda t, q, qd: 30.0 * (np.array([1.0, 0.5]) * np.sin(2 * t) - q) - 4.0 * qd     # 2. a second of PD control
    Q, QD = run([0.1, 0.2], [0.5, -1.0], pd, 500)
    Qm, QDm = judge([0.1, 0.2], [0.5, -1.0], pd, 500)
    gap = np.abs(Q - Qm).max()
    assert gap < 1e-9, f"under a PD controller for 1 s your angles drift {gap:.2e} rad from MuJoCo's"
    Q, QD = run([-1.2, 0.4], [0.0, 2.0], off, 1500)                          # 3. three seconds of free swinging
    Qm, QDm = judge([-1.2, 0.4], [0.0, 2.0], off, 1500)
    gap = np.abs(Q - Qm).max()
    assert gap < 1e-8, f"swinging freely for 3 s your angles drift {gap:.2e} rad from MuJoCo's"
""",
    [r"""Delete the first line and run the tests: each failure describes a symptom after a single step from rest.
Write out on paper what one step of semi-implicit Euler (5.2) does, starting from the manipulator equation
$M\ddot q + \text{bias} = \tau$, and compare it line by line with the code.""",
     r"""Bug 1: `np.linalg.solve(M, tau) - bias` subtracts a torque from an acceleration; the acceleration is
`np.linalg.solve(M, tau - bias)`. Bug 2: the position moves with the old velocity, which is explicit Euler (it
gains energy, 5.2). Swap the two update lines, so that `qd` is updated first and `q` moves with the new `qd`."""],
    r"""
def simulate_arm2(q0, qd0, torque, p, dt, steps):
    q, qd = np.array(q0, dtype=float), np.array(qd0, dtype=float)
    Q, QD = [q.copy()], [qd.copy()]
    for k in range(steps):
        tau = torque(k * dt, q, qd)
        M = arm2_mass_matrix(q, p)
        bias = arm2_coriolis(q, qd, p) + arm2_gravity(q, p)
        qdd = np.linalg.solve(M, tau - bias)           # bug 1: solve M qdd = tau - bias, the whole right-hand side
        qd = qd + dt * qdd                             # bug 2: semi-implicit Euler updates the velocity first ...
        q = q + dt * qd                                # ... and moves the joints with the new velocity
        Q.append(q.copy())
        QD.append(qd.copy())
    return np.array(Q), np.array(QD)
""", "simulate_arm2")

# ------------------------------------------------------------------------------------------------------ P5.4
CELLS += practice_cells("P5.4", "When explicit Euler blows up", 2, "derive and verify",
    r"""
Quiz 5.1 said there is no step size at which explicit Euler stops gaining energy on an undamped oscillator, and
that a critical step size exists only with damping. Find it. Near hanging, the damped pendulum of 5.1 is the linear
oscillator

$$\ddot\theta + 2\zeta\omega\,\dot\theta + \omega^2\theta = 0, \qquad \omega = \sqrt{g/l},\quad
\zeta = \frac{b}{2 m l^2 \omega},$$

and one explicit Euler step multiplies the state $[\theta, \dot\theta]$ by a fixed 2 × 2 matrix. The simulation
decays when both eigenvalues of that matrix have magnitude below 1 and grows when one is above.

Write `euler_critical_step(omega, zeta)`: the step `dt` (s) at the edge, from a formula you derive on paper. Steps
just below it must decay, steps just above it must grow. Watch out: an overdamped oscillator ($\zeta > 1$) is not
the same case as an underdamped one. For $\zeta = 0$ return 0.

* **Receives** `omega` (rad/s, positive) and `zeta` (zero or positive, no units).
* **Returns** the critical step in seconds, one number.

The tests simulate explicit Euler on the oscillator at 3 % below and 3 % above your step, for several pairs, and
time your function: a formula takes microseconds, a search by simulation does not.
""",
    r"""
def euler_critical_step(omega, zeta):
    # YOUR CODE HERE: a formula, no loop and no simulation
    raise NotImplementedError
""",
    r"""
def _tests(fn):
    def growth(omega, zeta, dt, steps=4000):          # explicit Euler on the oscillator: amplitude late / early
        x, A = np.array([1.0, 0.0]), np.array([[0.0, 1.0], [-omega**2, -2 * zeta * omega]])
        size = []
        for k in range(steps):
            x = x + dt * (A @ x)
            size.append(np.hypot(omega * x[0], x[1]))
        return max(size[-500:]) / max(size[:500])

    import time
    start = time.perf_counter()
    for _ in range(200):
        got = fn(10.0, 0.2)
    spent = time.perf_counter() - start
    assert got is not None, "return the critical step, one number"
    assert spent < 0.05, f"200 calls took {1000 * spent:.0f} ms: derive a formula, no simulation and no search"
    assert np.ndim(got) == 0, f"return one number, got shape {np.shape(got)}"
    got = float(got)
    assert not np.isclose(got, 0.2), (
        "2 / omega is the edge of semi-implicit Euler on an undamped oscillator; explicit Euler's edge depends on the "
        "damping")
    assert not np.isclose(got, 0.02), "half the right step: the edge is where |1 + dt lambda| = 1; solve that carefully"
    assert np.isclose(got, 0.04, rtol=1e-6), f"omega = 10 rad/s, zeta = 0.2: expected 0.04 s, got {got}"
    got = float(fn(5.0, 3.0))
    if np.isclose(got, 1.2, rtol=1e-3):
        raise AssertionError("omega = 5, zeta = 3: the underdamped formula used for an overdamped oscillator. With "
                             "zeta > 1 both eigenvalues of the continuous system are real; the faster one sets the "
                             "limit")
    if np.isclose(got, 2.3313708, rtol=1e-3):
        raise AssertionError("omega = 5, zeta = 3: that is the edge of the slower of the two real modes; the faster "
                             "one goes unstable first")
    assert np.isclose(got, 0.0686291501, rtol=1e-6), f"omega = 5 rad/s, zeta = 3: got {got}"
    assert float(fn(4.0, 0.0)) == 0.0, "zeta = 0: every step size gains energy, so the critical step is 0"
    for omega, zeta in [(10.0, 0.2), (20.0, 0.05), (10.0, 1.0), (5.0, 3.0), (3.0, 1.5), (7.0, 0.7)]:
        dt = float(fn(omega, zeta))
        below, above = growth(omega, zeta, 0.97 * dt), growth(omega, zeta, 1.03 * dt)
        assert below < 1.0, f"omega = {omega}, zeta = {zeta}: at 0.97 of your step the simulation does not decay"
        assert above > 1.0, f"omega = {omega}, zeta = {zeta}: at 1.03 of your step the simulation does not grow"
""",
    [r"""One Euler step is $x \leftarrow (I + dt\,A)\,x$ with
$A = \begin{pmatrix}0 & 1\\ -\omega^2 & -2\zeta\omega\end{pmatrix}$.
If $\lambda$ is an eigenvalue of $A$, then $1 + dt\,\lambda$ is an eigenvalue of $I + dt\,A$. Find $\lambda$, and
ask when $|1 + dt\,\lambda| < 1$.""",
     r"""$\lambda = \omega\,(-\zeta \pm \sqrt{\zeta^2 - 1})$. For $\zeta < 1$ the two are complex conjugates and
$|1 + dt\lambda|^2 = 1 - 2\,dt\,\zeta\omega + dt^2\omega^2$, which is below 1 when $dt < 2\zeta/\omega$. For
$\zeta \ge 1$ they are real and negative, and $|1 + dt\lambda| < 1$ means $dt < 2/|\lambda|$ for each of them.""",
     r"""`if zeta < 1: return 2 * zeta / omega`; otherwise the larger $|\lambda|$ is
$\omega(\zeta + \sqrt{\zeta^2 - 1})$,
so return `2 / (omega * (zeta + np.sqrt(zeta**2 - 1)))`. At $\zeta = 1$ both give $2/\omega$."""],
    r"""
def euler_critical_step(omega, zeta):
    # An Euler step multiplies each mode by 1 + dt lambda, with lambda = omega (-zeta +- sqrt(zeta^2 - 1)).
    if zeta < 1:
        return 2 * zeta / omega                       # complex pair: |1 + dt lambda| = 1 at dt = 2 zeta / omega
    return 2 / (omega * (zeta + np.sqrt(zeta**2 - 1)))            # real pair: the faster mode crosses -1 first
""", "euler_critical_step")

# ------------------------------------------------------------------------------------------------------ P5.5
CELLS += practice_cells("P5.5", "A real pole, on a rail with friction", 3, "extend",
    r"""
The cart-pole of 5.7 carries a point mass on a massless rod and slides without friction. Real ones carry a rod,
and their rails drag. Extend the model, by Lagrange's recipe of 5.3, to:

* a **uniform rod** of mass `mp` and length `L` for the pole, pivoting at its end at the cart's centre: its centre
  of mass is at the middle of the rod, and it has the moment of inertia $m_p L^2 / 12$ about its centre of mass;
* **viscous friction** on the cart: a horizontal force $-b\,\dot p$ that opposes the cart's motion (the pivot has
  none).

Write `rod_cartpole_dynamics(x, u, mc, mp, L, b, g=9.81)` with the conventions of 5.7: the state
$x = [p, \theta, \dot p, \dot\theta]$, $\theta = 0$ upright and positive counter-clockwise, `u` the horizontal force
on the cart (N).

* **Receives** one state `x` (shape `(4,)`), the force `u` (a number), the cart's mass `mc` (kg), the rod's mass
  `mp` (kg) and length `L` (m), the friction coefficient `b` (N·s/m) and gravity `g` (m/s²).
* **Returns** $\dot x$, shape `(4,)`.

Two coupled equations come out, linear in $\ddot p$ and $\ddot\theta$: solve them as a 2 × 2 system
(`np.linalg.solve`) rather than by hand. The tests build the same cart-pole in MuJoCo, from masses, a centre of mass,
an inertia and a joint damping, and compare accelerations at random states; they also time 100 calls of your
function on 100 different cart-poles (your equations take microseconds a call, a MuJoCo model far longer).
""",
    r"""
def rod_cartpole_dynamics(x, u, mc, mp, L, b, g=9.81):
    p, theta, p_dot, theta_dot = np.asarray(x, dtype=float)
    # YOUR CODE HERE: M(theta) [p_ddot, theta_ddot] = rhs, then return [p_dot, theta_dot, p_ddot, theta_ddot]
    raise NotImplementedError
""",
    r"""
def _tests(fn):
    def mujoco_cartpole(mc, mp, L, b, g=9.81):        # the judge: the same system described to MuJoCo
        inertia = mp * L**2 / 12
        xml = f'''
        <mujoco>
          <compiler angle="radian" inertiafromgeom="false"/>
          <option gravity="0 0 {-g}"/>
          <worldbody>
            <body name="cart">
              <joint type="slide" axis="1 0 0" damping="{b}"/>
              <inertial pos="0 0 0" mass="{mc}" diaginertia="0.01 0.01 0.01"/>
              <body name="rod">
                <joint type="hinge" axis="0 -1 0"/>
                <inertial pos="0 0 {L / 2}" mass="{mp}" diaginertia="{inertia} {inertia} 1e-6"/>
              </body>
            </body>
          </worldbody>
        </mujoco>'''
        model = mujoco.MjModel.from_xml_string(xml)
        return model, mujoco.MjData(model)

    def mujoco_xdot(model, data, x, u):
        data.qpos[:], data.qvel[:] = x[:2], x[2:]
        data.qfrc_applied[:] = [u, 0.0]                # the force on the cart, along the slide joint
        mujoco.mj_forward(model, data)
        return np.concatenate([x[2:], data.qacc])

    rng = np.random.default_rng(0)
    mc, mp, L = 1.1, 0.4, 0.8
    x = np.array([0.3, 0.6, -0.4, 1.7])
    got = fn(x, 2.0, mc, mp, L, 0.0)
    assert got is not None, "return x_dot, an array of four numbers"
    got = np.asarray(got, dtype=float)
    assert got.shape == (4,), f"return x_dot of shape (4,), got {got.shape}"
    assert np.allclose(got[:2], x[2:]), "the first two entries of x_dot are the velocities p_dot and theta_dot"
    model, data = mujoco_cartpole(mc, mp, L, 0.0)
    want = mujoco_xdot(model, data, x, 2.0)
    if np.allclose(got, cartpole_dynamics(x, 2.0, CartPoleParams(mc=mc, mp=mp, l=L)), atol=1e-9):
        raise AssertionError("that is the cart-pole of 5.7 with its point mass at the top of the rod; a uniform rod "
                             "has its centre of mass at L / 2 and an inertia of its own")
    if np.allclose(got, cartpole_dynamics(x, 2.0, CartPoleParams(mc=mc, mp=mp, l=L / 2)), atol=1e-9):
        raise AssertionError("a point mass at L / 2: the rod's own moment of inertia about its centre, mp L^2 / 12, "
                             "is missing from the kinetic energy (step 2 of the recipe: 1/2 I omega^2)")
    assert np.allclose(got, want, atol=1e-8), (
        f"without friction, at x = {x} and u = 2 N: MuJoCo's x_dot is {want.round(5)}, yours {got.round(5)}")
    for _ in range(20):
        x, u = rng.uniform([-1, -np.pi, -2, -5], [1, np.pi, 2, 5]), rng.uniform(-10, 10)
        want, got = mujoco_xdot(model, data, x, u), np.asarray(fn(x, u, mc, mp, L, 0.0), dtype=float)
        assert np.allclose(got, want, atol=1e-8), (
            f"without friction, x = {x.round(3)}, u = {u:.2f}: MuJoCo {want.round(5)}, yours {got.round(5)}")

    b = 0.7
    model, data = mujoco_cartpole(mc, mp, L, b)
    x = np.array([0.0, 0.0, 1.0, 0.0])                                      # upright, the cart moving right
    got = np.asarray(fn(x, 0.0, mc, mp, L, b), dtype=float)
    assert got[2] < 0, "the cart moves right with no force: friction must slow it down (p_ddot < 0)"
    assert np.allclose(got, mujoco_xdot(model, data, x, 0.0), atol=1e-8), (
        f"friction b = {b}, upright, cart at 1 m/s: MuJoCo {mujoco_xdot(model, data, x, 0.0).round(5)}, "
        f"yours {got.round(5)}")
    for _ in range(20):
        x, u = rng.uniform([-1, -np.pi, -2, -5], [1, np.pi, 2, 5]), rng.uniform(-10, 10)
        want, got = mujoco_xdot(model, data, x, u), np.asarray(fn(x, u, mc, mp, L, b), dtype=float)
        assert np.allclose(got, want, atol=1e-8), (
            f"with friction, x = {x.round(3)}, u = {u:.2f}: MuJoCo {want.round(5)}, yours {got.round(5)}")
    got = np.asarray(fn(x, u, 2.0, 0.2, 1.2, 0.3, g=3.7), dtype=float)     # other numbers, and Mars' gravity
    model, data = mujoco_cartpole(2.0, 0.2, 1.2, 0.3, g=3.7)
    assert np.allclose(got, mujoco_xdot(model, data, x, u), atol=1e-8), (
        "with mc = 2, mp = 0.2, L = 1.2, b = 0.3, g = 3.7")
    import time
    start = time.perf_counter()
    for k in range(100):                                                    # 100 calls, 100 different cart-poles
        fn(x, u, 1.0 + 0.01 * k, 0.3, 0.7, 0.2)
    spent = time.perf_counter() - start
    assert spent < 0.02, (
        f"100 calls took {1000 * spent:.0f} ms: the model is two equations, solved in microseconds. A MuJoCo model of "
        "the cart-pole is how the tests judge yours, not the task")
""",
    [r"""Follow 5.3's four steps with $q = (p, \theta)$. The rod's centre of mass is at
$(p - \tfrac{L}{2}\sin\theta,\ \tfrac{L}{2}\cos\theta)$; its kinetic energy is $\tfrac12 m_p |v_c|^2$ plus
$\tfrac12 I \dot\theta^2$ with $I = m_p L^2/12$. Friction is a force applied along $p$: it goes on the right-hand
side of the $p$ equation, next to $u$.""",
     r"""With $l_c = L/2$ and $I = m_p L^2/12$, the equations are
$(m_c + m_p)\ddot p - m_p l_c\cos\theta\,\ddot\theta = u - b\dot p - m_p l_c\sin\theta\,\dot\theta^2$ and
$-m_p l_c\cos\theta\,\ddot p + (m_p l_c^2 + I)\,\ddot\theta = m_p g\, l_c \sin\theta$.""",
     r"""Build `M = [[mc + mp, -mp * lc * c], [-mp * lc * c, mp * lc**2 + I]]` and
`rhs = [u - b * p_dot - mp * lc * s * theta_dot**2, mp * g * lc * s]`, solve, and return
`np.array([p_dot, theta_dot, p_ddot, theta_ddot])`."""],
    r"""
def rod_cartpole_dynamics(x, u, mc, mp, L, b, g=9.81):
    p, theta, p_dot, theta_dot = np.asarray(x, dtype=float)
    lc, I = L / 2, mp * L**2 / 12                      # the rod's centre of mass, and its inertia about it
    s, c = np.sin(theta), np.cos(theta)
    # Lagrange: the mass matrix comes from T, the right-hand side holds the force, the friction, the velocity
    # product of d/dt(dT/dp_dot) and gravity's torque about the pivot
    M = np.array([[mc + mp, -mp * lc * c],
                  [-mp * lc * c, mp * lc**2 + I]])     # the rod turns about its pivot: mp lc^2 + I
    rhs = np.array([u - b * p_dot - mp * lc * s * theta_dot**2,
                    mp * g * lc * s])
    p_ddot, theta_ddot = np.linalg.solve(M, rhs)
    return np.array([p_dot, theta_dot, p_ddot, theta_ddot])
""", "rod_cartpole_dynamics")

# ------------------------------------------------------------------------------------------------------ P5.6
CELLS += practice_cells("P5.6", "Weigh the payload by moving it", 3, "implement",
    r"""
"On a real robot" said that robots *identify* their parameters by moving and fitting, and that the manipulator
equation is linear in the masses. Do it for the simplest unknown: the two-link arm picks up an object of unknown
mass, a point mass at its tip, and waves it about. Its joints log, every 10 ms, the angles, velocities,
accelerations and the motor torques, with sensor noise on the torques. Find the mass.

Write `identify_payload(Q, QD, QDD, TAU, p)`.

* **Receives** the logs `Q`, `QD`, `QDD`, `TAU`, each of shape `(T, 2)` (rad, rad/s, rad/s², N·m), and `p`, the
  `Arm2Params` of the arm itself, which is known exactly.
* **Returns** the payload's mass in kg, the least-squares estimate from all the samples.

Two ideas do all the work. What the arm alone needs is `arm2_inverse_dynamics(q, qd, qdd, p)`, so the rest of
each torque is the payload's doing (plus noise). And the payload's share is its mass times something that does not
depend on its mass: find that something, and a mass is one number fitted by least squares through the origin.

The motion is fast, so all three terms of the manipulator equation matter. The tests generate the logs with MuJoCo
(its inverse dynamics of the arm with a mass at the tip), for several payloads.
""",
    r"""
def identify_payload(Q, QD, QDD, TAU, p):
    # YOUR CODE HERE: the payload's mass, in kg
    raise NotImplementedError
""",
    r"""
def _tests(fn):
    p = Arm2Params(m1=1.3, m2=0.9, l1=0.8, l2=0.6, lc1=0.35, lc2=0.25, I1=0.07, I2=0.03)

    def logs(payload, amplitude, rate, seed):          # MuJoCo's inverse dynamics of the arm with a mass at its tip
        xml = f'''
        <mujoco>
          <compiler angle="radian" inertiafromgeom="false"/>
          <option gravity="0 0 {-p.g}"/>
          <default><joint type="hinge" axis="0 -1 0"/></default>
          <worldbody>
            <body name="link1">
              <joint/>
              <inertial pos="{p.lc1} 0 0" mass="{p.m1}" diaginertia="{p.I1} {p.I1} {p.I1}"/>
              <body name="link2" pos="{p.l1} 0 0">
                <joint/>
                <inertial pos="{p.lc2} 0 0" mass="{p.m2}" diaginertia="{p.I2} {p.I2} {p.I2}"/>
                <body name="payload" pos="{p.l2} 0 0">
                  <inertial pos="0 0 0" mass="{payload}" diaginertia="1e-9 1e-9 1e-9"/>
                </body>
              </body>
            </body>
          </worldbody>
        </mujoco>'''
        model = mujoco.MjModel.from_xml_string(xml)
        data, rng, out = mujoco.MjData(model), np.random.default_rng(seed), []
        for t in np.arange(0.0, 3.0, 0.01):
            data.qpos[:] = np.array([0.3, 0.8]) + amplitude * np.sin(rate * t)
            data.qvel[:] = amplitude * rate * np.cos(rate * t)
            data.qacc[:] = -amplitude * rate**2 * np.sin(rate * t)
            mujoco.mj_inverse(model, data)                             # the torques that produce this motion
            out.append((data.qpos.copy(), data.qvel.copy(), data.qacc.copy(),
                        data.qfrc_inverse + 0.2 * rng.normal(size=2)))  # torque sensors with 0.2 N m of noise
        return [np.array(column) for column in zip(*out)]

    fast = (np.array([1.2, 1.5]), np.array([5.0, 7.7]))
    slow = (np.array([0.8, 1.1]), np.array([2.1, 3.3]))
    got = fn(*logs(0.35, *fast, seed=0), p)
    assert got is not None, "return the payload's mass, one number"
    assert np.ndim(got) == 0, f"return one number (kg), got shape {np.shape(got)}"
    got = float(got)
    known = {1.3276: "that is the payload's weight alone, its holding torque of Exercise 5.2. The arm moves fast: "
                     "the payload's inertia and its velocity products are in the torques too",
             0.7658: "the arm's own torques were not taken out: subtract arm2_inverse_dynamics(q, qd, qdd, p) "
                     "from every logged torque first",
             0.36537: "gravity's share of the payload's torque is missing: the 1 kg regressor must hold its weight too",
             0.36648: "the tip's acceleration is J qdd + Jdot qd; J qdd alone misses the centripetal part, which is "
                     "large when the joints move fast"}
    for wrong, message in known.items():
        if np.isclose(got, wrong, atol=4e-4):
            raise AssertionError(message)
    assert abs(got - 0.35) < 0.005, f"a payload of 0.350 kg, fast motion: you estimate {got:.4f} kg"
    got = float(fn(*logs(0.35, *slow, seed=1), p))
    if np.isclose(got, 0.50498, atol=4e-4):
        raise AssertionError("gravity's share of the payload's torque is missing: in a slow motion it is most of it")
    assert abs(got - 0.35) < 0.005, f"a payload of 0.350 kg, slow motion: you estimate {got:.4f} kg"
    for payload, seed in [(0.0, 2), (1.5, 3), (0.08, 4)]:
        got = float(fn(*logs(payload, *fast, seed=seed), p))
        assert abs(got - payload) < 0.005, f"a payload of {payload:.3f} kg: you estimate {got:.4f} kg"
""",
    [r"""Look at Lagrange's recipe for a single point mass: which of $T$ and $V$ grow when its mass doubles? Then ask
what the payload's torques would be if it weighed exactly 1 kg, for the same logged motion.""",
     r"""Every term of $M\ddot q + C\dot q + g$ that the payload adds is proportional to its mass: its torques are $m$
times those of a **1 kg** point mass at the tip. Two ways to get the 1 kg torques: $J^\top(a_\text{tip} + g\,\hat y)$
with the tip's acceleration $a_\text{tip} = J\ddot q + \dot J\dot q$; or notice that a point mass at the tip is a
two-link arm of its own, `Arm2Params(m1=0, m2=1, l1=p.l1, l2=p.l2, lc1=0, lc2=p.l2, I1=0, I2=0, g=p.g)`, whose
`arm2_inverse_dynamics` gives them. Call them $\phi_k$, and the residual $r_k = \tau_k -$
`arm2_inverse_dynamics(q, qd, qdd, p)`.""",
     r"""The model is $r_k \approx m\,\phi_k$ for all samples and both joints. Least squares through the origin:
$m = \sum_k \phi_k \cdot r_k \,/\, \sum_k \phi_k \cdot \phi_k$. Stack $\phi$ and $r$ as `(T, 2)` arrays and use
`(phi * r).sum() / (phi * phi).sum()`."""],
    r"""
def identify_payload(Q, QD, QDD, TAU, p):
    # A point mass at the tip is itself a two-link arm: no first link, its whole mass at distance l2 on link 2.
    unit = Arm2Params(m1=0.0, m2=1.0, l1=p.l1, l2=p.l2, lc1=0.0, lc2=p.l2, I1=0.0, I2=0.0, g=p.g)
    phi = np.array([arm2_inverse_dynamics(q, qd, qdd, unit) for q, qd, qdd in zip(Q, QD, QDD)])  # torque per kg
    residual = np.asarray(TAU) - np.array([arm2_inverse_dynamics(q, qd, qdd, p) for q, qd, qdd in zip(Q, QD, QDD)])
    return (phi * residual).sum() / (phi * phi).sum()          # least squares through the origin: residual = m phi
""", "identify_payload")
