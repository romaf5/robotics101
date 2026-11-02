"""Practice · Part 6 · Feedback control: six tasks, from reading a step response to the fastest move the motors
allow."""
from common import md, code, practice_cells

PART = 6
CELLS = []

CELLS.append(md(r"""
---
# Part 6 · Feedback control

**What Part 6 taught** (`02_physics_and_control.ipynb`, Part 6): open loop fails because the model is never exact.
On a joint of inertia $I$, P is a spring and D a damper: $\tau = k_p e + k_d \dot e$ with $e = q_\text{des} - q$
gives $\omega_n = \sqrt{k_p/I}$ and $\zeta = k_d / (2\sqrt{k_p I})$, critical damping at $\zeta = 1$, settling in
about $6/\omega_n$. Under gravity the spring sags by $g(q)/k_p$; the integral term removes the sag and winds up
when the motor saturates (`PID` clamps it with `i_limit`); gravity compensation adds the model's $g(q)$. Computed
torque, $\tau = M(\ddot q_\text{des} + k_p e + k_d \dot e) + C\dot q + g$, turns every joint into a unit mass on a
spring and damper. Four things limit every real loop: torque limits (the loop opens), delay (keep
$\omega_n \times$ delay well below 1), velocity from differenced encoder readings (noise $\sqrt2\,\sigma/\Delta t$)
and model error. On the Panda, `simulate` calls a controller every 2 ms with `data` holding $M$ and the bias
forces at the current state, and clips its torques to the motors' limits.

Conventions, as in the main notebook: angles in radians, torques in N·m; the pendulum's $q = 0$ hangs down; the
two-link arm's $q_1$ is measured from the x axis and $q_2$ from link 1, gravity along $-y$; the minimum-jerk move
from $q_0$ to $q_1$ in $T$ seconds is $q_0 + (q_1 - q_0)(10s^3 - 15s^4 + 6s^5)$ with $s = t/T$.
"""))

CELLS.append(code(r"""
from r101.dynamics import (rk4_step, PendulumParams, pendulum_dynamics, Arm2Params, arm2_mass_matrix, arm2_coriolis,
                           arm2_gravity, arm2_forward_dynamics, arm2_inverse_dynamics, mj_mass_matrix, mj_bias)
from r101.control import PID, pd_torque, computed_torque, saturate, simulate
from r101.robots import load_panda, PANDA_HOME, PANDA_TORQUE_LIMITS
from r101.kinematics import numeric_jacobian          # notebook 1: a Jacobian by central differences
"""))

# ------------------------------------------------------------------------------------------------------ P6.1
CELLS += practice_cells("P6.1", "Read a step response", 1, "implement",
    r"""
Part 6 judged every controller by two numbers read off its step response: how far it overshoots, and when it has
settled. Write the function that reads them, for a recorded response of any size and either direction.

Write `step_metrics(t, q, q_start, q_target)`.

* **Receives** `t`, the sample times (s, increasing); `q`, the recorded angle at those times (same length); the
  angle `q_start` the step started from and the target `q_target` (different numbers; the step may go down).
* **Returns** `(overshoot, settling_time)`:
  * `overshoot`: how far the response went *beyond* the target, in the direction of the step, as a fraction of the
    step's size $|q_\text{target} - q_\text{start}|$; 0 if it never passed the target;
  * `settling_time`: the first time $t_k$ from which **every** later sample stays within 2 % of the step's size
    of the target; `np.inf` if the last sample is outside that band.
""",
    r"""
def step_metrics(t, q, q_start, q_target):
    t, q = np.asarray(t, dtype=float), np.asarray(q, dtype=float)
    # YOUR CODE HERE: return (overshoot, settling_time)
    raise NotImplementedError
""",
    r"""
def _tests(fn):
    def call(t, q, q_start, q_target):
        out = fn(np.asarray(t, dtype=float), np.asarray(q, dtype=float), q_start, q_target)
        assert out is not None and len(out) == 2, "return (overshoot, settling_time)"
        return float(out[0]), float(out[1])

    t = np.arange(7.0)
    overshoot, settle = call(t, [0.0, 0.6, 0.99, 1.05, 1.01, 0.995, 1.0], 0.0, 1.0)
    assert np.isclose(overshoot, 0.05), f"0 -> 1 peaking at 1.05: the overshoot is 0.05 of the step, got {overshoot}"
    assert settle != 2.0, ("the response entered the 2 % band at t = 2, then left it again at t = 3 (1.05): settled "
                           "means every later sample stays inside, so it settled at t = 4")
    assert settle == 4.0, f"0 -> 1: expected a settling time of 4.0, got {settle}"
    overshoot, settle = call(t, [2.0, 0.5, -1.6, -0.8, -1.05, -1.0, -1.0], 2.0, -1.0)     # a step down, by 3
    assert not np.isclose(overshoot, 0.0), (
        "2 -> -1 dipping to -1.6: it went 0.6 beyond the target, in the direction of the step (downwards). Measure "
        "beyond the target along the step, whichever way the step goes")
    assert not np.isclose(overshoot, 0.6), "the overshoot is a fraction of the step's size (3 here), not an angle"
    assert np.isclose(overshoot, 0.2), f"2 -> -1 dipping to -1.6: expected an overshoot of 0.2, got {overshoot}"
    assert settle == 4.0, f"2 -> -1: the band is +-0.06 around -1; expected a settling time of 4.0, got {settle}"
    overshoot, settle = call(t, [10.0, 10.5, 10.9, 10.95, 10.97, 10.99, 11.0], 10.0, 11.0)
    assert overshoot == 0.0, f"10 -> 11 never passing 11: the overshoot is 0, got {overshoot}"
    assert settle != 1.0, "the band is 2 % of the step's size (1 here, so +-0.02), not 2 % of the target's value"
    assert settle == 5.0, f"10 -> 11: expected a settling time of 5.0, got {settle}"
    overshoot, settle = call(t, [0.0, 0.5, 1.0, 1.0, 1.0, 1.0, 0.9], 0.0, 1.0)
    assert settle == np.inf, f"a response whose last sample is outside the band has not settled: np.inf, got {settle}"

    w, dt = 10.0, 1e-4                                                     # second-order responses, finely sampled
    t = np.arange(0.0, 3.0, dt)
    for zeta in [0.2, 0.5, 0.7]:
        wd = w * np.sqrt(1 - zeta**2)
        q = 1.0 - np.exp(-zeta * w * t) * (np.cos(wd * t) + zeta / np.sqrt(1 - zeta**2) * np.sin(wd * t))
        overshoot, _ = call(t, 0.3 + 0.5 * q, 0.3, 0.8)
        want = np.exp(-np.pi * zeta / np.sqrt(1 - zeta**2))       # the textbook overshoot of a second-order system
        assert np.isclose(overshoot, want, atol=1e-4), (
            f"zeta = {zeta}: expected an overshoot of {want:.4f}, got {overshoot:.4f}")
    q = 1.0 - (1 + w * t) * np.exp(-w * t)                                 # critically damped, omega_n = 10 rad/s
    overshoot, settle = call(t, -q, 0.0, -1.0)
    assert overshoot == 0.0 and abs(settle - 0.5834) < 2e-3, (
        f"critically damped at 10 rad/s (6.2: 'within 2 % after 0.59 s'): expected (0, 0.583), "
        f"got ({overshoot}, {settle:.4f})")
""",
    [r"""Turn every sample into the error along the step: $(q - q_\text{target}) / (q_\text{target} - q_\text{start})$.
It is $-1$ at the start, 0 on the target, positive beyond it, whichever way the step goes. Both numbers are easy
to read off that one array.""",
     r"""Overshoot: `max(0, e.max())` of that normalised error $e$. Settling: find the samples **outside** the band,
`np.abs(e) > 0.02`; the response has settled at the sample just after the last of them (and at `t[0]` if there
is none).""",
     r"""`outside = np.flatnonzero(np.abs(e) > 0.02)`; if `outside.size == 0`: settled at `t[0]`; if
`outside[-1] == len(t) - 1`: `np.inf`; otherwise `t[outside[-1] + 1]`."""],
    r"""
def step_metrics(t, q, q_start, q_target):
    t, q = np.asarray(t, dtype=float), np.asarray(q, dtype=float)
    e = (q - q_target) / (q_target - q_start)          # -1 at the start, 0 on target, > 0 beyond it, either direction
    overshoot = max(0.0, float(e.max()))
    outside = np.flatnonzero(np.abs(e) > 0.02)         # the samples not yet (or no longer) within 2 % of the step
    if outside.size == 0:
        return overshoot, float(t[0])
    if outside[-1] == len(t) - 1:
        return overshoot, np.inf                       # still outside at the end: it has not settled
    return overshoot, float(t[outside[-1] + 1])        # settled from the sample after the last one outside the band
""", "step_metrics")

# ------------------------------------------------------------------------------------------------------ P6.2
CELLS += practice_cells("P6.2", "The anti-wind-up that winds up", 2, "debug",
    r"""
Section 6.3 named a second defence against wind-up besides clamping the integral: freeze it while the output is
saturated. A colleague wrote such a PID, **conditional integration**, as a function that returns a controller.
On the joint of 6.3 with its 6 N·m motor the joint overshoots far past the target. Two bugs. Delete the first line,
run the tests, find and fix both.

* `make_pid(kp, ki, kd, u_max)` returns a function `step(error, dt)` that keeps the integral and the previous
  error between calls and returns the output, clipped to $\pm$`u_max`.
* The output is $u = k_p e + k_i I + k_d \dot e$, with $\dot e$ the rate of change of the error estimated from the
  last two errors (0 on the first call) and $I$ the integral of the error over the *previous* steps.
* **Conditional integration:** after computing $u$, the error is added to the integral ($I \leftarrow I + e\,dt$),
  except when the unclipped $u$ is beyond the limit and the error pushes it further out (the error has the sign
  of $u$). An error that pulls the output back is always integrated.
""",
    r"""
def make_pid(kp, ki, kd, u_max):
    raise NotImplementedError("delete this line, run the tests, then find and fix the two bugs below")
    integral, previous = 0.0, None

    def step(error, dt):
        nonlocal integral, previous
        derivative = 0.0 if previous is None else (previous - error) / dt
        previous = error
        u = kp * error + ki * integral + kd * derivative
        saturated = abs(u) > u_max
        if not (saturated and np.sign(error) != np.sign(u)):      # conditional integration: no wind-up
            integral += error * dt
        return float(np.clip(u, -u_max, u_max))

    return step
""",
    r"""
def _tests(fn):
    pid = fn(0.0, 0.0, 1.0, 100.0)                                         # 1. the derivative term alone
    assert callable(pid), "make_pid must return the step function"
    first = pid(0.0, 0.1)
    assert first is not None and np.isclose(float(first), 0.0), "the first call has no derivative: 0 here"
    got = float(pid(0.5, 0.1))
    assert not np.isclose(got, -5.0), (
        "the error grew by 0.5 in 0.1 s, so its rate is +5 and kd * rate = +5; got -5: the difference is taken the "
        "wrong way round, which turns the damper into an anti-damper")
    assert np.isclose(got, 5.0), f"kd = 1, the error going 0 -> 0.5 in 0.1 s: expected 5, got {got}"
    pid = fn(0.0, 2.0, 0.0, 100.0)                                          # 2. the integral term alone
    outs = [float(pid(1.0, 0.1)) for _ in range(4)]
    assert np.allclose(outs, [0.0, 0.2, 0.4, 0.6]), f"ki = 2, error 1, dt 0.1: expected 0, 0.2, 0.4, 0.6, got {outs}"
    pid = fn(100.0, 0.0, 0.0, 6.0)
    assert np.isclose(float(pid(1.0, 0.01)), 6.0), "the output must be clipped to +-u_max"

    pid = fn(1.0, 1.0, 10.0, 2.0)                                           # 3. saturated against the error's sign
    pid(1.0, 0.1)
    pid(0.5, 0.1)                                                    # kd: the error fell, u = -49 (saturated low)
    got = float(pid(0.5, 0.1))
    assert not np.isclose(got, 0.6), (
        "the derivative drove the output to -u_max while the error was positive: that error pulls the output back "
        "from saturation, and it must be integrated. Freeze only when the error pushes further out (the sign of u)")
    assert np.isclose(got, 0.65), (
        f"kp = ki = 1, kd = 10: errors 1, 0.5, 0.5 at dt 0.1 should end with u = 0.65, got {got}")
    pid = fn(10.0, 5.0, 0.0, 6.0)                                           # 4. saturated for 1 s, then a small error
    for _ in range(100):
        pid(1.0, 0.01)                                                      # kp e = 10 > 6: saturated, pushing outwards
    got = float(pid(-0.1, 0.01))
    assert not np.isclose(got, 4.0), (
        "after a second at saturation the integral holds 1.0: it was integrated while the output was saturated and the "
        "error pushed it further out, the very case conditional integration exists to stop")
    assert np.isclose(got, -1.0), f"after a frozen integral, error -0.1 gives kp e = -1; got {got}"

    joint, target, dt = PendulumParams(m=1.0, l=0.5), np.deg2rad(90.0), 1e-3   # 5. the joint of 6.3, a 6 N m motor
    pid, x, qs = fn(25.0, 40.0, 5.0, 6.0), np.zeros(2), []
    for k in range(4000):
        tau = pid(target - x[0], dt)
        assert abs(tau) <= 6.0 + 1e-9, f"the output {tau:.2f} exceeds u_max = 6"
        x = rk4_step(lambda x, u: pendulum_dynamics(x, u, joint), x, tau, dt)
        qs.append(x[0])
    overshoot, final = np.rad2deg(max(qs) - target), np.rad2deg(abs(qs[-1] - target))
    assert overshoot < 4.0, f"on the joint of 6.3 with a 6 N m motor the joint overshoots by {overshoot:.1f}° (wind-up)"
    assert final < 0.2, f"after 4 s the joint is still {final:.2f}° from the target"
""",
    [r"""Delete the first line; the first failure is about the derivative. For the second bug, follow one case on
paper: the output is saturated at $+u_\text{max}$ and the error is still positive. Should the error be integrated?
What does the `if` decide?""",
     r"""Bug 1: the rate of change of the error is `(error - previous) / dt`; the reversed difference makes the D
term push along the motion. Bug 2: the integral must be frozen when the output is saturated **and the error has
the same sign as $u$**; the condition tests for opposite signs, so it integrates exactly when it should freeze, and
freezes when the error tries to unwind it."""],
    r"""
def make_pid(kp, ki, kd, u_max):
    integral, previous = 0.0, None

    def step(error, dt):
        nonlocal integral, previous
        derivative = 0.0 if previous is None else (error - previous) / dt     # bug 1: newest minus previous
        previous = error
        u = kp * error + ki * integral + kd * derivative
        saturated = abs(u) > u_max
        if not (saturated and np.sign(error) == np.sign(u)):      # bug 2: freeze only when the error pushes further out
            integral += error * dt
        return float(np.clip(u, -u_max, u_max))

    return step
""", "make_pid")

# ------------------------------------------------------------------------------------------------------ P6.3
CELLS += practice_cells("P6.3", "Averaging the velocity: what it buys, what it costs", 2, "derive and verify",
    r"""
Section 6.6 ended: "the standard remedy is to low-pass filter the velocity, which averages over several readings
and therefore *delays* it." Put numbers on the simplest such filter. Encoder readings $q_k$ arrive every $\Delta t$,
each with independent noise of standard deviation $\sigma$. The velocity estimate is the **average of the last
$N$ differences**,

$$\hat v_k = \frac1N \sum_{j=0}^{N-1} \frac{q_{k-j} - q_{k-j-1}}{\Delta t} .$$

Derive on paper, then write `averaged_velocity_stats(sigma, dt, n)`:

* **Receives** `sigma` (rad), `dt` (s), `n` = $N$ (a whole number, at least 1).
* **Returns** `(noise, delay)`: the standard deviation of $\hat v_k$ caused by the noise when the joint moves at a
  constant speed (rad/s), and the estimate's delay in seconds: when the joint accelerates steadily, without noise,
  $\hat v_k$ equals the true velocity at the time $t_k - \text{delay}$.

Before you compute anything: averaging $N$ independent measurements divides their noise by $\sqrt N$. Are these
$N$ differences independent? The tests measure both numbers by simulation, and time your function: two formulas,
no simulation of your own.
""",
    r"""
def averaged_velocity_stats(sigma, dt, n):
    # YOUR CODE HERE: two formulas
    raise NotImplementedError
""",
    r"""
def _tests(fn):
    def estimate(q, dt, n):                            # the filter itself, applied to a whole record of readings
        diffs = np.diff(q, axis=-1) / dt
        return np.stack([diffs[..., k - n:k].mean(axis=-1) for k in range(n, diffs.shape[-1] + 1)], axis=-1)

    import time
    start = time.perf_counter()
    for _ in range(100):
        fn(1e-4, 2e-3, 8)
    spent = time.perf_counter() - start
    assert spent < 0.05, f"100 calls took {1000 * spent:.0f} ms: derive the two formulas, do not simulate"
    rng = np.random.default_rng(0)
    for sigma, dt, n in [(1e-4, 2e-3, 1), (1e-4, 2e-3, 8), (3e-3, 1e-2, 5)]:
        out = fn(sigma, dt, n)
        assert out is not None and len(out) == 2, "return (noise, delay)"
        noise, delay = float(out[0]), float(out[1])
        t = dt * np.arange(400)
        readings = 0.7 * t + sigma * rng.normal(size=(5000, 400))         # a joint at 0.7 rad/s, noisy encoder
        measured_noise = estimate(readings, dt, n)[:, -1].std()
        if n > 1 and np.isclose(noise, np.sqrt(2) * sigma / (np.sqrt(n) * dt), rtol=1e-6):
            raise AssertionError(f"n = {n}: sqrt(n) assumes independent differences; neighbouring differences share "
                                 "a reading, and in the sum most readings cancel: write the sum out")
        assert abs(noise / measured_noise - 1) < 0.03, (
            f"sigma = {sigma}, dt = {dt}, n = {n}: the simulated noise is {measured_noise:.4g} rad/s, "
            f"you predict {noise:.4g}")
        a = 2.0                                                     # a steady acceleration of 2 rad/s^2, no noise
        t = dt * np.arange(200)
        v_hat = estimate(0.5 * a * t**2, dt, n)[-1]
        measured_delay = (a * t[-1] - v_hat) / a                           # v_hat = a (t_k - delay)
        if n > 1 and np.isclose(delay, (n - 1) * dt / 2, rtol=1e-6):
            raise AssertionError(f"n = {n}: (n - 1) dt / 2 is the age of an average of n readings; a difference "
                                 "already describes the middle of its step, half a step ago")
        assert np.isclose(delay, measured_delay, rtol=1e-6), (
            f"dt = {dt}, n = {n}: the estimate equals the true velocity {measured_delay:.4g} s ago; "
            f"you predict {delay:.4g}")
""",
    [r"""Each difference shares a reading with its neighbours. Write the sum $\sum_{j=0}^{N-1}(q_{k-j} - q_{k-j-1})$ out
for $N = 3$ and cancel what cancels: what is left? For the delay, put $q(t) = \tfrac12 a t^2$ into one difference
first: which time's velocity does $(q_k - q_{k-1})/\Delta t$ give?""",
     r"""The sum telescopes: $\hat v_k = (q_k - q_{k-N}) / (N\Delta t)$, so its noise is $\sqrt2\,\sigma/(N\Delta t)$,
$N$ times smaller, not $\sqrt N$. One difference of $\tfrac12 a t^2$ gives exactly $a$ times the midpoint of its
step, $t_k - \Delta t/2$; the telescoped form is one long difference over $N$ steps: its midpoint is
$N\Delta t/2$ back."""],
    r"""
def averaged_velocity_stats(sigma, dt, n):
    # The sum telescopes: v_hat = (q_k - q_{k-n}) / (n dt), one difference of two readings n steps apart.
    noise = np.sqrt(2) * sigma / (n * dt)              # two independent readings: n times quieter, not sqrt(n)
    delay = n * dt / 2                                 # a difference over n steps describes their midpoint
    return noise, delay
""", "averaged_velocity_stats")

# ------------------------------------------------------------------------------------------------------ P6.4
CELLS += practice_cells("P6.4", "How much delay a loop can take", 2, "measure",
    r"""
Section 6.6 gave a rule of thumb: for a critically damped loop the edge of stability is at about
$\omega_n \times \text{delay} = 0.6$. Measure the edge yourself, for any $\omega_n$ and $\zeta$.

The loop is computed torque on one joint, so the error obeys a unit mass on a spring and a damper, except that
the controller sees the error `d` steps late. Simulate it in steps of `dt`: the gains are $k_p = \omega_n^2$ and
$k_d = 2\zeta\omega_n$; at step $k$ the controller computes $a_k = -k_p e_{k-d} - k_d \dot e_{k-d}$ from the
error and its rate $d$ steps ago (before the loop starts, the error has been at its initial value, at rest); and
the joint moves by semi-implicit Euler, $\dot e \leftarrow \dot e + dt\,a_k$, then $e \leftarrow e + dt\,\dot e$.
Start from $e = 1$, $\dot e = 0$.

Write `max_stable_delay(omega_n, zeta, dt=1e-3)`.

* **Receives** the natural frequency (rad/s), the damping ratio and the step `dt` (s).
* **Returns** the largest delay, in seconds (a whole number of steps times `dt`), for which the error dies out.

Simulate long enough to tell slow growth from slow decay: near the edge the loop rings at a frequency close to
$\omega_n$, and a few dozen periods tell. The tests compare with the exact edge, from the eigenvalues of the delayed
loop (a linear map on the last $d + 1$ states). With steps of a millisecond the growth just beyond the edge is so
slow that a simulation may miss it, so a result up to two steps above the edge (and one below) is accepted; with
coarse steps of 4 to 10 ms the edge must be found exactly.
""",
    r"""
def max_stable_delay(omega_n, zeta, dt=1e-3):
    # YOUR CODE HERE: simulate the delayed loop, and search for the edge
    raise NotImplementedError
""",
    r"""
def _tests(fn):
    # the exact edges: the largest delay at which the delayed loop's spectral radius is below 1 (worked out offline)
    fine = {(10.0, 1.0, 1e-3): 0.064, (10.0, 0.5, 1e-3): 0.070, (20.0, 0.7, 1e-3): 0.036, (5.0, 2.0, 1e-3): 0.074,
            (30.0, 1.0, 1e-3): 0.020, (10.0, 1.0, 5e-4): 0.064}
    coarse = {(10.0, 1.0, 0.01): 0.05, (10.0, 0.5, 0.01): 0.06, (20.0, 1.0, 0.004): 0.028}
    got = fn(10.0, 1.0, dt=1e-3)
    assert got is not None, "return the largest stable delay, in seconds"
    assert np.ndim(got) == 0, f"return one number, got shape {np.shape(got)}"
    got = float(got)
    assert not np.isclose(got, 64, atol=2), "that is the delay in steps; return seconds (steps times dt)"
    assert abs(got * 10.0 - 0.64) < 0.1, (
        f"omega_n = 10 rad/s, zeta = 1: the edge is near omega_n x delay = 0.6, a delay of about 0.06 s; "
        f"got {got:.4f} s")
    for (omega_n, zeta, dt), want in coarse.items():
        got = float(fn(omega_n, zeta, dt=dt))
        if np.isclose(got, want + dt):
            raise AssertionError(
                f"omega_n = {omega_n}, zeta = {zeta}, dt = {dt}: the edge is {want:.3f} s; you found one step more, "
                f"{got:.3f} s, where the error grows, slowly. Two usual causes: the controller sees the state one step "
                "too recent (with the newest state last in the history, d steps back is history[-1 - d]), or the test "
                "for decay compares the end of the run with its very start, where the start-up transient is larger "
                "than the slow growth")
        assert abs(got - want) <= 0.5 * dt, (
            f"omega_n = {omega_n}, zeta = {zeta}, dt = {dt}: the edge is exactly {want:.3f} s "
            f"({round(want / dt)} steps), "
            f"you found {got:.4f} s")
    for (omega_n, zeta, dt), want in fine.items():
        got = float(fn(omega_n, zeta, dt=dt))
        assert -1.5 * dt <= got - want <= 2.5 * dt, (
            f"omega_n = {omega_n}, zeta = {zeta}, dt = {dt}: the edge is at {want:.4f} s, you found {got:.4f} s. "
            "Is the run long enough (some 150 / omega_n seconds), and is decay judged on the size of the oscillation, "
            "both e and its rate?")
""",
    [r"""Two questions, one inside the other: for a given delay of `d` steps, does the error die out? And which `d` is
the largest for which it does? Write the first as a function of `d` that you can call for any delay.""",
     r"""`decays(d)` simulates the delayed loop and says whether the oscillation shrinks: keep the past states in a list
and read the one `d` entries back; compare the size of the oscillation, $\max \sqrt{\omega_n^2 e^2 + \dot e^2}$,
late in the run with its size earlier, after the start-up has died away (the last quarter against the second, say),
and run for about $150/\omega_n$ seconds (two dozen periods: near the edge the growth per period is tiny). The loop
is stable for small delays and unstable beyond the edge, so a bisection on the whole number `d` works: double `hi`
until `decays(hi)` is false, then halve the interval `[lo, hi]` until `hi - lo == 1`, and return `lo * dt`.""",
     r"""`history = [(1.0, 0.0)] * (d + 1)`; each step: `e_old, rate_old = history[-1 - d]`,
`a = -kp * e_old - kd * rate_old`, `rate += dt * a`, `e += dt * rate`, `history.append((e, rate))` and record
`np.hypot(omega_n * e, rate)`; decays if the largest recorded size in the last quarter is below the largest in
the second quarter."""],
    r"""
def max_stable_delay(omega_n, zeta, dt=1e-3):
    kp, kd = omega_n**2, 2 * zeta * omega_n
    steps = round(150 / omega_n / dt)                  # about two dozen periods of ringing: enough to see slow growth

    def decays(d):
        e, rate = 1.0, 0.0
        history, size = [(e, rate)] * (d + 1), []
        for _ in range(steps):
            e_old, rate_old = history[-1 - d]          # what the controller sees: the state d steps ago
            rate += dt * (-kp * e_old - kd * rate_old)
            e += dt * rate
            history.append((e, rate))
            size.append(np.hypot(omega_n * e, rate))   # the oscillation's size, whatever its phase
        quarter = len(size) // 4                       # late against middle: the start-up transient is over by then
        return max(size[-quarter:]) < max(size[quarter:2 * quarter])

    lo, hi = 0, 1
    while decays(hi):
        hi *= 2
    while hi - lo > 1:                                 # stable below the edge, unstable above: bisect on the steps
        mid = (lo + hi) // 2
        lo, hi = (mid, hi) if decays(mid) else (lo, mid)
    return lo * dt
""", "max_stable_delay")

# ------------------------------------------------------------------------------------------------------ P6.5
CELLS += practice_cells("P6.5", "Where PD alone comes to rest, if it does", 3, "implement",
    r"""
Section 6.4 held the Panda at home with PD and no gravity term, and it drooped by "$g/k_p$ joint by joint". That
was an estimate: the arm sags, and at the pose where it ends gravity is not the gravity at home. Find the exact
pose where the torques balance, and whether the arm can rest there at all.

At rest $\dot q = 0$ and $\ddot q = 0$, so the motors' $k_p\,(q_\text{des} - q)$ (the damper is silent) must equal
the gravity torques $g(q)$ **at the resting pose**: seven nonlinear equations in seven unknowns. Solve them with
Newton's method, starting from $q_\text{des}$. But a balance is not yet a rest. Near the balance, gravity's torque
changes with the pose too; where leaning further makes it pull harder (an arm held up is an inverted pendulum), it
acts like a spring with a negative stiffness, working against the motors' springs. Decide whether the PD (with any
positive damping) holds the arm at the balance pose, a small push dying out, or the arm falls away from it.

Write `pd_rest_pose(model, data, q_des, kp)`.

* **Receives** the torque-controlled Panda's `model` and `data` (from `load_panda(torque_control=True)`; you may
  change `data`), the target `q_des` (seven joint angles) and the stiffness `kp` (N·m/rad, the same on every joint).
* **Returns** `(q, stable)`: the seven joint angles at which $k_p(q_\text{des} - q) = g(q)$, found by Newton from
  `q_des`; and `stable`, `True` if the arm rests there under $\tau = k_p(q_\text{des} - q) - k_d\dot q$, `False` if
  a small push makes it fall away.

To get $g(q)$: set `data.qpos[:7] = q` and `data.qvel[:] = 0`, call `mujoco.mj_forward(model, data)`, and read
`mj_bias(model, data)[:7]` (at rest, the bias is gravity alone; leave the two fingers where they are). The tests
run `simulate` with that PD controller until the arm is still and compare; with soft PDs, held up, leaning, folded
or twisted, they nudge the arm 0.01 rad from your balance pose and watch it for 6 s under the PD with
$k_d = 20$ N·m·s/rad. The question is about the equations alone: those simulations switch the joint limits and
contacts off. The tests also time your function: each call well under 0.2 s (solve the equations; do not simulate
until the arm is still).
""",
    r"""
def pd_rest_pose(model, data, q_des, kp):
    q_des = np.asarray(q_des, dtype=float)
    # YOUR CODE HERE: solve kp (q_des - q) = g(q) for q, then decide; return (q, stable)
    raise NotImplementedError
""",
    r"""
def _tests(fn):
    import time
    def settle(q_des, kp, kd=20.0, seconds=4.0):       # the judge: PD without gravity compensation, run until still
        model, data = load_panda(torque_control=True)
        data.qpos[:7] = q_des
        mujoco.mj_forward(model, data)
        log = simulate(model, data, lambda m, d, t: pd_torque(d.qpos[:7], d.qvel[:7], q_des, np.zeros(7), kp, kd),
                       seconds)
        assert np.abs(log["qd"][-1]).max() < 1e-4, "(the test's own simulation did not come to rest)"
        return log["q"][-1]

    def call(model, data, q_des, kp):
        start = time.perf_counter()
        out = fn(model, data, np.array(q_des, dtype=float), kp)
        spent = time.perf_counter() - start
        assert out is not None and len(out) == 2, "return (q, stable)"
        q, stable = np.asarray(out[0], dtype=float), out[1]
        assert q.shape == (7,), f"return seven joint angles, got shape {q.shape}"
        assert isinstance(stable, (bool, np.bool_)), f"stable is True or False, got {stable!r}"
        assert spent < 0.2, (f"that call took {spent:.2f} s: solve the equations (Newton converges in a few steps); "
                             "a simulation run until the arm is still is how the tests judge it, not the task")
        return q, bool(stable)

    fmt = lambda a: np.array2string(np.asarray(a), precision=3, suppress_small=True)
    model, data = load_panda(torque_control=True)
    got, stable = call(model, data, PANDA_HOME, 100.0)
    want = settle(PANDA_HOME, 100.0)
    sag = np.rad2deg(want - PANDA_HOME)
    if np.allclose(got, PANDA_HOME):
        raise AssertionError(f"that is the target itself; without gravity compensation the arm sags, by {fmt(sag)}°")
    if np.rad2deg(got - PANDA_HOME)[3] > 5:
        raise AssertionError("the sag has the wrong sign: g(q) is the torque the motors must supply against gravity "
                             "(M qdd + bias = tau), so at rest kp (q_des - q) = g(q)")
    if np.allclose(np.rad2deg(got - PANDA_HOME), [0.0, 2.292, 0.369, -12.618, -0.363, -1.305, 0.0], atol=0.01):
        raise AssertionError("that is q_des - g(q_des) / kp, gravity at the target: the 6.4 estimate. Gravity at the "
                             "pose where the arm ends is different (joint 2 is off by about 1°): iterate")
    error = np.rad2deg(np.abs(got - want)).max()
    assert error < 0.01, (
        f"at home with kp = 100 the arm comes to rest {fmt(sag)}° from the target; "
        f"yours {fmt(np.rad2deg(got - PANDA_HOME))}° "
        f"(largest difference {error:.3f}°)")
    assert stable, "at home with kp = 100 the arm does come to rest there (the simulation settles): stable is True"
    q_reach = np.array([0.9, 0.3, -0.3, -1.3, 0.2, 1.8, 0.3])            # 6.4's pose reaching forward and to the left
    for q_des, kp in [(q_reach, 100.0), (q_reach, 400.0), (PANDA_HOME, 60.0)]:
        got, stable = call(model, data, q_des, kp)
        want = settle(q_des, kp)
        error = np.rad2deg(np.abs(got - want)).max()
        assert error < 0.01, (f"q_des = {fmt(q_des)}, kp = {kp}: the arm rests {fmt(np.rad2deg(want - q_des))}° "
                              f"from the target, you say {fmt(np.rad2deg(got - q_des))}°")
        assert stable, f"q_des = {fmt(q_des)}, kp = {kp}: the arm comes to rest there (the simulation settles): True"

    def nudged(q_des, kp, q):                          # the judge: 0.01 rad off the balance, limits and contacts off
        m2, d2 = load_panda(torque_control=True)
        m2.jnt_limited[:] = 0
        m2.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_CONTACT
        nudge = np.random.default_rng(5).normal(size=7)
        d2.qpos[:7] = q + 0.01 * nudge / np.abs(nudge).max()
        mujoco.mj_forward(m2, d2)
        log = simulate(m2, d2, lambda m, d, t: pd_torque(d.qpos[:7], d.qvel[:7], q_des, np.zeros(7), kp, 20.0), 6.0)
        return np.rad2deg(np.abs(log["q"][-1] - q)).max()  # degrees off the balance after 6 s (0.57 at the start)

    q_up = np.array([0.0, -0.3, 0.0, -0.3, 0.0, 0.3, 0.0])
    q_lean = np.array([0.5, -0.2, 0.3, -0.4, 0.0, 0.5, 0.0])
    q_fold = np.array([0.0, -0.48, 0.0, -2.74, 0.0, 2.69, 0.0])
    q_twist = np.array([0.0, -0.05, 2.31, -1.38, -0.08, 2.66, -0.98])
    cases = [  # q_des, kp, the balance (worked out offline), stable, what the arm does there
        (PANDA_HOME, 25.0, [0.0, -0.60674337, 0.02904556, -3.04329229, -0.01477084, 1.56463537, 0.78401734], True,
         "at home with a soft kp = 25 the arm sags 39° (mostly at the elbow)"),
        (q_lean, 25.0, [0.5, -0.25513298, 0.35471164, -0.44889195, 0.00381231, 0.39728069, 0.00006088], False,
         "the arm held up and leaning, kp = 25"),
        (q_up, 10.0, [0.0, -0.42188418, 0.19659143, -0.91698243, -0.01070196, 0.1446538, -0.00090896], False,
         "the arm held up, kp = 10"),
        (q_fold, 30.0, [0.0, 0.17956574, -0.00496326, -2.96445361, 0.00001186, 2.64950137, -0.00031636], True,
         "the arm folded, kp = 30: it sags 38° and the forearm hangs below the elbow"),
        (q_twist, 23.0, [0.0, 0.65515869, 1.52261684, -2.14308684, -0.07283567, 2.55936696, -0.97939519], False,
         "the arm twisted at joint 3, kp = 23: it sags 45°"),
    ]
    why = {  # the mistake each case exposes, if the answer is wrong
        0: ("Judge the stiffness at the balance, where the arm is, not at q_des: at home kp I + dg/dq has a negative "
            "eigenvalue, 39° lower it has none"),
        1: "Near the balance a displacement dq meets the torque -(kp I + dg/dq) dq: look at its eigenvalues there",
        2: ("Two eigenvalues of kp I + dg/dq are negative there, so its determinant is positive: every eigenvalue "
            "must be positive, not the determinant"),
        3: ("Every eigenvalue of kp I + dg/dq is positive there: where the forearm hangs, gravity's slope is a "
            "positive spring (up to 34 N m/rad) and helps; kp need not exceed the size of dg/dq's eigenvalues, "
            "kp I + dg/dq must be positive definite"),
        4: ("Every diagonal entry of kp I + dg/dq is positive there, so each joint alone would hold, but gravity "
            "couples the joints: one eigenvalue is -17. Judge the eigenvalues, not the diagonal"),
    }
    for k, (q_des, kp, balance, want, where) in enumerate(cases):
        got, stable = call(model, data, q_des, kp)
        if np.abs(got - balance).max() > 1e-5:
            data.qpos[:7], data.qvel[:] = got, 0.0
            mujoco.mj_forward(model, data)
            off = np.abs(kp * (q_des - got) - mj_bias(model, data)[:7]).max()
            raise AssertionError(
                f"{where}: the torques balance at {fmt(balance)}; you return {fmt(got)}, where they miss by "
                f"{off:.3g} N m. Newton from "
                "q_des gets there in a few steps (a fixed-point iteration q = q_des - g(q) / kp diverges where "
                "gravity's slope is steeper than kp)")
        moved = nudged(q_des, kp, got)
        assert (moved < 0.45) if want else (moved > 5), (
            f"(the test's own simulation should {'settle back to' if want else 'fall away from'} this balance; it is "
            f"{moved:.2f}° off after 6 s)")
        assert stable == want, (
            f"{where}: nudged by 0.01 rad from the balance the arm "
            + (f"settles back ({moved:.2f}° off after 6 s): stable is True. " if want else
               f"falls {moved:.0f}° in 6 s: stable is False. ") + why[k])
""",
    [r"""Two parts. Newton on $F(q) = k_p(q_\text{des} - q) - g(q) = 0$ needs the Jacobian of $F$. Stability is a
question about that same matrix at the solution: if the arm is displaced from the balance by a small $\delta q$, which
torque does it feel, to first order, and does that torque push it back?""",
     r"""$J_F = -k_p I - \partial g/\partial q$; get $\partial g/\partial q$ by central differences, one joint at a time
(`numeric_jacobian(gravity, q)` from notebook 1, with a helper `gravity(q)` that sets the state and returns
`mj_bias(model, data)[:7].copy()`). A displacement $\delta q$ meets the torque
$-(k_p I + \partial g/\partial q)\,\delta q$.
$\partial g/\partial q$ is symmetric (it is the Hessian of the potential energy), so the restoring stiffness
$k_p I + \partial g/\partial q$ has real eigenvalues: all positive, every push is resisted and the damping takes the
motion out; one negative, the arm falls along its eigenvector.""",
     r"""`q = q_des.copy()`; repeat 20 times: `F = kp * (q_des - q) - gravity(q)`,
`J = -kp * np.eye(7) - numeric_jacobian(gravity, q)`, `dq = np.linalg.solve(J, -F)`, `q = q + dq`, and `break`
when `np.abs(dq).max() < 1e-12`. Then `G = numeric_jacobian(gravity, q)`,
`stable = bool(np.linalg.eigvalsh(kp * np.eye(7) + (G + G.T) / 2).min() > 0)`."""],
    r"""
def pd_rest_pose(model, data, q_des, kp):
    q_des = np.asarray(q_des, dtype=float)

    def gravity(q, m=model, d=data):                   # g(q): the bias forces at rest
        d.qpos[:7] = q
        d.qvel[:] = 0.0
        mujoco.mj_forward(m, d)
        return mj_bias(m, d)[:7].copy()

    q = q_des.copy()
    for _ in range(20):
        F = kp * (q_des - q) - gravity(q)              # the spring's torque minus what gravity demands at this pose
        J = -kp * np.eye(7) - numeric_jacobian(gravity, q)
        dq = np.linalg.solve(J, -F)                    # Newton: the step that zeroes the linearised F
        q = q + dq
        if np.abs(dq).max() < 1e-12:
            break
    G = numeric_jacobian(gravity, q)
    # a push dq meets -(kp I + dg/dq) dq: gravity's slope is a negative spring where leaning pulls harder
    stable = np.linalg.eigvalsh(kp * np.eye(7) + (G + G.T) / 2).min() > 0
    return q, bool(stable)
""", "pd_rest_pose")

# ------------------------------------------------------------------------------------------------------ P6.6
CELLS += practice_cells("P6.6", "The fastest move the motors allow", 3, "extend",
    r"""
Section 6.6 found that no gain helps when the reference asks for more torque than the motors have, and that the
fix is a slower reference. Find the fastest one. The two-link arm moves from rest at $q_0$ to rest at $q_1$ along
the minimum-jerk profile of 6.1, in a duration $T$ you choose; the torque it needs at every instant is inverse
dynamics along the profile. Each motor $i$ can give at most $\tau_{\max,i}$ in either direction.

Write `fastest_min_jerk(q0, q1, tau_max, p)`.

* **Receives** the start and end poses `q0`, `q1` (two angles each), `tau_max` (two positive limits, N·m) and the
  arm's `Arm2Params` `p`.
* **Returns** the shortest duration $T$ (s) for which the move's torques stay within the limits all the way,
  accurate to 0.1 %; `np.inf` if no duration works.

Look at how the torque depends on $T$: at each point $s = t/T$ of the profile the pose is fixed, the velocities
scale like $1/T$ and the accelerations like $1/T^2$. That tells you whether a longer move always needs less torque,
and when even an infinitely slow move is impossible. Check the whole move on a fine grid of $s$ (a few thousand
points): the peak can sit anywhere. The tests check the torques at your $T$ and just below it, and run computed
torque with saturated motors along the move.
""",
    r"""
def fastest_min_jerk(q0, q1, tau_max, p):
    q0, q1, tau_max = (np.asarray(a, dtype=float) for a in (q0, q1, tau_max))
    # YOUR CODE HERE: the shortest T, or np.inf
    raise NotImplementedError
""",
    r"""
def _tests(fn):
    p = Arm2Params()
    q0, q1 = np.array([-np.pi / 2, 0.0]), np.array([0.3, 1.2])            # 6.1's move: from hanging, raised and bent

    def reference(T, t):                               # the minimum-jerk move: angles, velocities, accelerations
        s = np.clip(t / T, 0.0, 1.0)
        return (q0 + (q1 - q0) * (10 * s**3 - 15 * s**4 + 6 * s**5),
                (q1 - q0) * (30 * s**2 - 60 * s**3 + 30 * s**4) / T,
                (q1 - q0) * (60 * s - 180 * s**2 + 120 * s**3) / T**2)

    def peak(T):                                       # the largest |torque| of each motor along the move
        return np.max([np.abs(arm2_inverse_dynamics(*reference(T, s * T), p)) for s in np.linspace(0, 1, 4001)], axis=0)

    def track(T, tau_max):                             # computed torque with saturated motors, RK4 at 1 ms
        x, worst, dt = np.concatenate([q0, np.zeros(2)]), 0.0, 1e-3
        f = lambda x, tau: np.concatenate([x[2:], arm2_forward_dynamics(x[:2], x[2:], tau, p)])
        for k in range(round(T / dt)):
            q_des, qd_des, qdd_des = reference(T, k * dt)
            tau = computed_torque(x[:2], x[2:], q_des, qd_des, qdd_des, 400.0, 40.0, arm2_mass_matrix(x[:2], p),
                                  arm2_coriolis(x[:2], x[2:], p) + arm2_gravity(x[:2], p))
            x = rk4_step(f, x, saturate(tau, tau_max), dt)
            worst = max(worst, np.abs(x[:2] - reference(T, (k + 1) * dt)[0]).max())
        return np.rad2deg(worst)

    tau_max = np.array([40.0, 15.0])
    got = fn(q0, q1, tau_max, p)
    assert got is not None, "return the shortest duration T in seconds"
    assert np.ndim(got) == 0, f"return one number, got shape {np.shape(got)}"
    T = float(got)
    assert np.isfinite(T) and T > 0, f"this move is possible with motors of 40 and 15 N m; got T = {T}"
    if np.isclose(T, 0.92704, rtol=2e-3):
        raise AssertionError("that duration keeps the inertial and velocity terms within the limits but forgets that "
                             "gravity's torque comes on top of them: check the whole inverse-dynamics torque")
    over = peak(T) / tau_max
    assert over.max() <= 1 + 1e-3, (
        f"at T = {T:.4f} s motor {np.argmax(over) + 1} needs {over.max():.3f} times its limit somewhere along the move"
        + (": was the move checked on a fine enough grid of s?" if over.max() < 1.02 else ""))
    under = peak(0.997 * T) / tau_max
    assert under.max() > 1, f"at 0.997 T = {0.997 * T:.4f} s the move is still within the limits: T is not the shortest"
    assert track(1.005 * T, tau_max) < 0.05, "computed torque with saturated motors cannot follow the move at 1.005 T"
    assert track(0.85 * T, tau_max) > 0.5, "(at 0.85 T the motors should saturate and the arm fall behind)"
    for limits in [[30.0, 10.0], [20.0, 10.0], [60.0, 40.0]]:
        T = float(fn(q0, q1, np.array(limits), p))
        assert np.isfinite(T) and T > 0, f"tau_max = {limits}: the move is possible; got T = {T}"
        assert (peak(T) / limits).max() <= 1 + 1e-3 and (peak(0.997 * T) / limits).max() > 1, (
            f"tau_max = {limits}: T = {T:.4f} s is not the shortest duration within the limits")
    got = float(fn(q0, q1, np.array([10.0, 10.0]), p))
    assert got == np.inf, (
        f"tau_max = (10, 10): holding the arm at q1 already takes {arm2_gravity(q1, p).round(2)} N m, more than the "
        f"shoulder has, so no duration works: return np.inf; got {got}")
    got = float(fn(q0, q1, np.array([16.0, 10.0]), p))
    assert got == np.inf, (
        f"tau_max = (16, 10): both end poses can be held (gravity needs {np.abs(arm2_gravity(q0, p)).round(2)} and "
        f"{np.abs(arm2_gravity(q1, p)).round(2)} N m there), but 60 % of the way along the path, the upper arm near "
        f"horizontal, gravity alone needs 18.3 N m at the shoulder, more than 16: even an infinitely slow move cannot "
        f"hold it there. Check gravity along the whole path, not at its ends; return np.inf; got {got}")
""",
    [r"""Run the same path twice as slowly. At the same point $s$ of the path, what happens to each of the three terms
of $M\ddot q + C\dot q + g$?""",
     r"""Gravity does not change; $M\ddot q$ and $C\dot q$ both scale as $1/T^2$. So $\tau(s) = g(q(s)) + h(s)/T^2$,
with $h$ = the inverse-dynamics torque at $T = 1$ minus gravity. A longer move therefore always needs less torque
(a bisection on $T$ works, with a fine grid of $s$ in every check), and if $|g|$ exceeds a limit anywhere on the
path no $T$ is slow enough. With $x = 1/T^2$, each joint at each point even gives a bound on $x$ directly.""",
     r"""Exactly: on a grid of 4001 values of $s$, compute $g$ and $h$ (inverse dynamics at $T = 1$, minus $g$). If
any $|g_i| > \tau_{\max,i}$ return `np.inf`. For every $h_i > 0$ the bound is $x \le (\tau_{\max,i} - g_i)/h_i$, for
every $h_i < 0$ it is $x \le (-\tau_{\max,i} - g_i)/h_i$. Then $T = 1/\sqrt{\min x}$."""],
    r"""
def fastest_min_jerk(q0, q1, tau_max, p):
    q0, q1, tau_max = (np.asarray(a, dtype=float) for a in (q0, q1, tau_max))
    bounds = []
    for s in np.linspace(0.0, 1.0, 4001):
        b = 10 * s**3 - 15 * s**4 + 6 * s**5                       # the profile at T = 1 s
        q, qd = q0 + (q1 - q0) * b, (q1 - q0) * (30 * s**2 - 60 * s**3 + 30 * s**4)
        qdd = (q1 - q0) * (60 * s - 180 * s**2 + 120 * s**3)
        g = arm2_gravity(q, p)
        h = arm2_inverse_dynamics(q, qd, qdd, p) - g               # inertia and velocity products: they scale as 1/T^2
        if np.any(np.abs(g) > tau_max):
            return np.inf                                          # even an infinitely slow move cannot hold this pose
        for g_i, h_i, limit in zip(g, h, tau_max):
            if h_i > 0:
                bounds.append((limit - g_i) / h_i)                 # g + h x <= limit, with x = 1 / T^2
            elif h_i < 0:
                bounds.append((-limit - g_i) / h_i)                # g + h x >= -limit
    return 1.0 / np.sqrt(min(bounds)) if bounds else 0.0
""", "fastest_min_jerk")
