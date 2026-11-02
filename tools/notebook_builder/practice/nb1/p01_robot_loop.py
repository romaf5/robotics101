"""Practice · Part 1 · The robot loop: six tasks on the loop's disturbances and delays and on configuration space."""
from common import md, code, practice_cells

PART = 1
CELLS = []

CELLS.append(md(r"""
---
# Part 1 · The robot loop

**What Part 1 taught** (`01_geometry.ipynb`, Part 1): a robot is a loop, sense → estimate → plan → control → act.
The loop of 1.1 read noisy joint angles (sense), averaged the last few readings (estimate), followed a straight
line in joint angles (plan), commanded a joint speed of gain × (plan − estimate) (control), and turned the joints
at that speed for one time step (act). Feedback corrects a knock completely, cuts a steady push down to a small
leftover error, and pays for every delay in the loop. Section 1.3: a configuration is a point of configuration
space, a square of joint angles whose edges wrap around (a torus); `wrap_angle` gives an angle its name in
$[-\pi, \pi)$; an obstacle on the table becomes a region of that square.

Conventions, as in the main notebook: angles in radians, positive counter-clockwise; $q_2$ is measured from the
direction of the first link; `dt = 0.01` s, so the loop runs 100 times per second.
"""))

CELLS.append(code(r"""
from r101.geometry import wrap_angle          # Part 1: the name of an angle inside [-pi, pi)
"""))

# ------------------------------------------------------------------------------------------------------ P1.1
CELLS += practice_cells("P1.1", "The short way round", 1, "implement",
    r"""
Both joints of the 2-link arm turn all the way round. Write `short_way_path(q_from, q_to, n)`, a path in
configuration space from `q_from` to the pose `q_to` along which **every joint turns the short way round**,
by at most half a turn.

* **Receives** `q_from` and `q_to`, arrays of joint angles (any number of joints, radians, any values: `q_to`
  may be named with a different number of full turns than the pose it describes), and `n ≥ 2`.
* **Returns** an `(n, d)` array of configurations, one per row: the first row is exactly `q_from`, the last
  row is the same pose as `q_to` (equal up to full turns), and the steps between rows are equal.
* **Do not wrap the rows.** A path whose numbers change smoothly is what a controller can follow; the last row
  may therefore differ from `q_to` by a full turn.

`wrap_angle` is available.
""",
    r"""
def short_way_path(q_from, q_to, n):
    # YOUR CODE HERE: return an (n, d) array, first row q_from, each joint turning by at most half a turn
    raise NotImplementedError
""",
    r"""
def _tests(fn):
    deg = np.deg2rad
    q_from, q_to = deg([170.0, 10.0]), deg([-170.0, 40.0])        # joint 1: 20° through 180°, not 340° the other way
    before = (q_from.copy(), q_to.copy())
    path = fn(q_from, q_to, 5)
    assert path is not None, "return the path, an (n, d) array"
    path = np.asarray(path, dtype=float)
    assert path.shape == (5, 2), f"return one row per configuration, shape (n, d) = (5, 2) here; got {path.shape}"
    assert np.array_equal(q_from, before[0]) and np.array_equal(q_to, before[1]), "the inputs were modified"
    assert np.allclose(path[0], q_from), f"the first row must be q_from, {q_from.round(4)}; got {path[0].round(4)}"
    assert np.allclose(wrap_angle(path[-1] - q_to), 0), (
        f"the last row must be the pose q_to (up to full turns); got {np.rad2deg(path[-1]).round(1)}°")
    turn = np.rad2deg(path[-1] - path[0])
    jumps = np.abs(np.diff(path, axis=0)).max()
    assert jumps < np.pi, (
        f"one step of the path jumps by {np.rad2deg(jumps):.0f}°: the rows were wrapped into [-180°, 180°). Keep the "
        "numbers continuous (only the total turn of each joint is wrapped)")
    assert not np.isclose(turn[0], -340), (
        "joint 1 turns -340°, the long way round: 170° to -170° is 20° counter-clockwise, through 180°. The plain "
        "difference of two angles knows nothing about circles (1.3)")
    assert not np.isclose(turn[0], 340), "joint 1 turns +340°: that is a full turn more than the short way, +20°"
    assert np.allclose(turn, [20.0, 30.0]), f"expected total turns of [20, 30]°, got {turn.round(2)}°"
    assert np.allclose(np.diff(path, axis=0), (path[-1] - path[0]) / 4), "the steps between rows must be equal"

    # The short way can be clockwise: from 10° to 300° (= -60°) is 70° clockwise.
    path = np.asarray(fn(deg([10.0, -100.0, 3.0]), deg([300.0, 100.0, 3.0 + 720.0]), 3), dtype=float)
    assert path.shape == (3, 3), f"three joints, three rows: expected shape (3, 3), got {path.shape}"
    turn = np.rad2deg(path[-1] - path[0])
    assert not np.isclose(turn[0], 290), (
        "joint 1 turns +290° counter-clockwise, where the short way is 70° clockwise: x % (2 * np.pi) is in "
        "[0, 2pi), always counter-clockwise; a turn of at most half a turn either way lies in [-pi, pi)")
    assert np.allclose(turn, [-70.0, -160.0, 0.0]), (
        f"from (10°, -100°, 3°) to (300°, 100°, 723°) the short turns are (-70°, -160°, 0°), got {turn.round(2)}°")
    rng = np.random.default_rng(0)
    for _ in range(20):
        a, b, n = rng.uniform(-10, 10, 4), rng.uniform(-10, 10, 4), int(rng.integers(2, 9))
        path = np.asarray(fn(a, b, n), dtype=float)
        total = path[-1] - path[0]
        assert path.shape == (n, 4) and np.allclose(path[0], a) and np.allclose(wrap_angle(path[-1] - b), 0)
        assert np.all(np.abs(total) <= np.pi + 1e-9), f"a joint turns by {np.rad2deg(np.abs(total).max()):.0f}°"
""",
    [r"""Each joint's turn is the difference of two angles, and section 1.3 ended with a rule for the difference
of two angles of a joint that turns all the way round.""",
     r"""`wrap_angle(q_to - q_from)` is every joint's short turn, in [-π, π). The path is `q_from` plus a growing
fraction of that turn, from 0 to 1; wrap only the turn, never the rows.""",
     r"""`turn = wrap_angle(np.asarray(q_to) - q_from)`, then `np.linspace(q_from, q_from + turn, n)`:
`np.linspace` accepts arrays for its two ends and returns one row per step."""],
    r"""
def short_way_path(q_from, q_to, n):
    q_from = np.asarray(q_from, dtype=float)
    turn = wrap_angle(np.asarray(q_to, dtype=float) - q_from)   # each joint's short turn, in [-pi, pi)
    return np.linspace(q_from, q_from + turn, n)                 # equal steps; the rows stay continuous, unwrapped
""", "short_way_path")

# ------------------------------------------------------------------------------------------------------ P1.2
CELLS += practice_cells("P1.2", "A steady push", 1, "measure",
    r"""
Part 1 found that feedback corrects a knock completely but a **steady push** (a payload, friction, someone
leaning on the arm) only partly. Measure what is left over.

Simulate one joint with the controller of 1.1 and a perfect sensor: the estimate is the true angle $q$, the plan
is a constant goal, the command is `gain * (goal - q)`, and acting turns the joint at the commanded speed **plus**
a steady disturbance `push` (rad/s): $q \leftarrow q + dt\,(\text{command} + \text{push})$. Start on the goal and
run for `seconds` of simulated time.

* **Receives** `gain` (1/s), `push` (rad/s, either sign), and keyword arguments `dt=0.01`, `seconds=10.0`.
* **Returns** `q - goal` after `round(seconds / dt)` steps, in radians (positive means past the goal in the
  direction of a positive push), whether or not the joint has settled by then. After the default 10 s it has.

Once it passes, try a few gains and pushes for the default 10 s: where the joint settles follows a short rule,
and Part 6 removes the offset.
""",
    r"""
def steady_push_offset(gain, push, dt=0.01, seconds=10.0):
    # YOUR CODE HERE: simulate the loop and return q - goal at the end
    raise NotImplementedError
""",
    r"""
def _tests(fn):
    got = fn(8.0, 0.5)
    assert got is not None, "return the offset q - goal, one number"
    got = float(np.asarray(got).squeeze())
    assert not np.isclose(got, 0.0, atol=1e-6), (
        "the joint ends exactly on the goal: is the push added to the joint's speed in the act step?")
    assert not np.isclose(got, -0.0625, rtol=1e-3), (
        "the sign is flipped: return q - goal; a positive push carries the joint past the goal, to a positive offset")
    assert not np.isclose(got, 6.25, rtol=1e-3), (
        "100 times too large: the push is a speed, so it moves the joint by dt * push per step, like the command")
    assert got > 0, f"a positive push must leave the joint past the goal (a positive offset); got {got:.4f}"
    assert np.isclose(got, 0.0625, rtol=1e-4), (
        f"gain 8, push 0.5 rad/s: expected an offset of 0.0625 rad once the joint has settled, got {got:.5f} rad. "
        "Has it run for the whole `seconds` (round(seconds / dt) steps)?")
    # Short runs with other time steps, where the joint has not settled yet (each worked out offline).
    cases = [((4.0, 0.5, 0.01, 0.3), 0.0882677946), ((8.0, -0.3, 0.02, 0.2), -0.0309412039),
             ((2.0, 0.2, 0.005, 1.0), 0.0866020325), ((20.0, 1.0, 0.01, 0.05), 0.033616)]
    for (gain, push, dt, seconds), want in cases:
        got = float(np.asarray(fn(gain, push, dt=dt, seconds=seconds)).squeeze())
        assert not np.isclose(got, -want, rtol=1e-6), (
            f"gain {gain}, push {push}: the sign is lost. A negative push leaves the joint short of the goal, at a "
            "negative offset: return q - goal itself, not its size")
        assert np.isclose(got, want, rtol=1e-6), (
            f"gain {gain}, push {push}, dt {dt}, {seconds} s: after {round(seconds / dt)} steps the joint is "
            f"{want} rad past the goal, not yet settled; you return {got:.6f} rad. Run the loop with this dt for "
            "exactly round(seconds / dt) steps and return where the joint is then")
""",
    [r"""Write the loop of 1.1 for one joint: four lines inside a `for` loop. There is no noise, no estimator and no
plan to follow (the goal is a constant).""",
     r"""Each step: `command = gain * (goal - q)`, then `q = q + dt * (command + push)`. Start at `q = goal`, repeat
`round(seconds / dt)` times, return `q - goal`."""],
    r"""
def steady_push_offset(gain, push, dt=0.01, seconds=10.0):
    goal = q = 0.0                                  # start on the goal (any goal gives the same offset)
    for _ in range(round(seconds / dt)):
        command = gain * (goal - q)                 # control: the proportional controller of 1.1
        q = q + dt * (command + push)               # act: the commanded speed plus the steady push
    return q - goal                                 # it settles where gain * (goal - q) cancels the push: push / gain
""", "steady_push_offset")

# ------------------------------------------------------------------------------------------------------ P1.3
CELLS += practice_cells("P1.3", "The loop that never settles", 2, "debug",
    r"""
A colleague typed the loop of 1.1 from memory. On the 2-link arm, from `q_start = (-30°, 60°)` to
`q_goal = (70°, 50°)`, their arm never comes to rest, and after one call their own `q_start` has changed.
The function below has **two bugs**, each a classic of NumPy code. Delete its first line, run the tests to see
the symptoms, then find and fix both.

* **Receives** `q_start`, `q_goal` (arrays of two joint angles, radians), and keyword arguments: `seconds`, the
  `window` of readings averaged, the controller's `gain`, `dt`, the sensor `noise` (standard deviation, radians)
  and a `seed`.
* **Returns** `(times, history)`: the time of every step, and the true joint angles at every step, one row per
  step. It must not change the arrays passed to it.
""",
    r"""
def run_loop(q_start, q_goal, seconds=4.0, window=5, gain=8.0, dt=0.01, noise=np.deg2rad(2.0), seed=0):
    raise NotImplementedError("delete this line, run the tests, then find and fix the two bugs below")
    rng = np.random.default_rng(seed)
    q_true, readings, times, history = q_start, [], [], []
    for k in range(round(seconds / dt)):
        t = k * dt
        readings.append(q_true + rng.normal(0.0, noise, size=2))     # sense
        q_est = np.mean(readings[-window:])                           # estimate: average the last readings
        s = min(t / 2.0, 1.0)                                         # plan: a straight line in 2 s
        q_plan = (1 - s) * q_start + s * q_goal
        command = gain * (q_plan - q_est)                             # control
        times.append(t)
        history.append(q_true.copy())
        q_true += dt * command                                        # act
    return np.array(times), np.array(history)
""",
    r"""
def _tests(fn):
    q_start, q_goal = np.deg2rad([-30.0, 60.0]), np.deg2rad([70.0, 50.0])
    start_copy = q_start.copy()
    result = fn(q_start, q_goal)
    assert result is not None and len(result) == 2, "return (times, history)"
    times, history = np.asarray(result[0], dtype=float), np.asarray(result[1], dtype=float)
    assert times.shape == (400,) and history.shape == (400, 2), (
        f"4 s at 100 steps per second: expected 400 times and a (400, 2) history, got {times.shape} and {history.shape}")
    assert np.array_equal(q_start, start_copy), (
        f"after one call the caller's q_start reads {np.rad2deg(q_start).round(1)}° instead of "
        f"{np.rad2deg(start_copy).round(1)}°: something writes into the array it was given. Which variable is "
        "q_start under another name?")
    speed = np.rad2deg(history[-1] - history[-101])                  # degrees turned in the last second
    assert not (np.all(np.abs(speed) > 3) and speed[0] * speed[1] < 0), (
        f"after 4 s the joints still turn at {speed.round(1)} °/s, in opposite directions: the controller chases "
        "an error it can never remove. Print q_est inside the loop, and its shape: one estimate per joint?")
    assert np.all(np.abs(speed) < 2), f"after 4 s the arm has not come to rest: it turned by {speed.round(1)}° in the last second"
    final = np.rad2deg(np.abs(history[-50:] - q_goal).max(axis=0))
    assert np.all(final < 2.0), f"the arm settles {final.round(2)}° from the goal; the loop of 1.1 gets within a degree or so"
    assert np.allclose(history[0], q_start), "the first row of the history is where the arm starts, q_start"
    mid = np.rad2deg(history[100])                                    # t = 1 s: halfway along the plan
    assert np.all(np.abs(mid - [20.0, 55.0]) < 8), f"at t = 1 s the arm should be near halfway, (20°, 55°); it is at {mid.round(1)}°"
    t2, h2 = fn(q_goal, q_start, seconds=3.0, window=1, seed=3)       # the other way, other settings
    assert np.asarray(h2).shape == (300, 2) and np.all(np.abs(np.rad2deg(np.asarray(h2)[-1] - q_start)) < 4)
""",
    [r"""Delete the first line and run the tests on the code as given: the first failure names a symptom; fix it and
run them again for the second. To see what goes on, print inside the loop: `q_start` after a few steps, and
`q_est` together with `np.shape(q_est)`.""",
     r"""One bug is NumPy's: `np.mean` of a list of arrays, with no axis, averages every number into one. The other
is Python's: `q_true = q_start` gives the same array a second name, so `q_true += ...` writes into `q_start`, and
the plan, which reads `q_start`, moves with the arm.""",
     r"""`q_est = np.mean(readings[-window:], axis=0)` averages each joint over the readings, and
`q_true = q_start.copy()` (or `q_true = q_true + dt * command`, which builds a new array) stops the writes into
`q_start`."""],
    r"""
def run_loop(q_start, q_goal, seconds=4.0, window=5, gain=8.0, dt=0.01, noise=np.deg2rad(2.0), seed=0):
    rng = np.random.default_rng(seed)
    q_true, readings, times, history = q_start.copy(), [], [], []    # bug 1: a copy, not a second name for q_start
    for k in range(round(seconds / dt)):
        t = k * dt
        readings.append(q_true + rng.normal(0.0, noise, size=2))     # sense
        q_est = np.mean(readings[-window:], axis=0)                   # bug 2: one average per joint (axis 0 = time)
        s = min(t / 2.0, 1.0)                                         # plan: a straight line in 2 s
        q_plan = (1 - s) * q_start + s * q_goal
        command = gain * (q_plan - q_est)                             # control
        times.append(t)
        history.append(q_true.copy())
        q_true += dt * command                                        # act (in place is fine now: q_true is ours)
    return np.array(times), np.array(history)
""", "run_loop")

# ------------------------------------------------------------------------------------------------------ P1.4
CELLS += practice_cells("P1.4", "How far behind the plan?", 2, "derive and verify",
    r"""
During the move of 1.1 the plan ran about 5° ahead of the shoulder. Predict that gap **on paper**, then let the
tests check your formula against the loop itself.

The loop, for one joint and without noise: the plan moves at a constant `speed` (rad/s); the estimate is the
average of the last `window` true angles; the command is `gain * (plan - estimate)`; acting gives
$q \leftarrow q + dt \cdot \text{command}$. After a while the arm moves at the plan's speed and the gap
plan − $q$ stops changing.

* **Receives** `speed` (rad/s), `gain` (1/s), `dt` (s), `window` (a whole number of readings, at least 1).
* **Returns** the steady gap plan − $q$, in radians, from a formula: no loop, no simulation.

The tests simulate the loop for several settings and compare. One question to answer before you write anything:
does the estimator's delay make the gap larger or smaller?
""",
    r"""
def predicted_lag(speed, gain, dt, window):
    # YOUR CODE HERE: a formula in speed, gain, dt and window
    raise NotImplementedError
""",
    r"""
def _tests(fn):
    import time

    def simulated(speed, gain, dt, window, seconds=20.0):        # the loop itself: plan - q at the end
        q, readings = 0.0, []
        for k in range(round(seconds / dt)):
            readings.append(q)                                   # a perfect sensor: the true angle
            q += dt * gain * (speed * k * dt - np.mean(readings[-window:]))
        return speed * k * dt - readings[-1]

    speed, gain, dt, window = np.deg2rad(50.0), 8.0, 0.01, 5     # the shoulder of 1.1: 100° in 2 s
    want = simulated(speed, gain, dt, window)
    got = fn(speed, gain, dt, window)
    assert got is not None, "return the gap, one number in radians"
    got = float(np.asarray(got).squeeze())
    # Particular mistakes, each recognised by the number it gives in this case (worked out offline).
    assert not np.isclose(got, 0.109083078, rtol=1e-6), (
        "that is the gap with a perfect, up-to-date estimate. The estimate is an average of the last 5 readings, "
        "which describes the arm as it was a few steps ago: how many, and what does that do to the command?")
    assert not np.isclose(got, 0.126536371, rtol=1e-6), (
        "the estimator's delay has the wrong sign: an old estimate says the arm is further behind than it is, so "
        "the controller pushes harder and the gap shrinks")
    assert not np.isclose(got, 0.087266463, rtol=1e-6), (
        "close: the delay is half a step too long. The newest of the averaged readings is 0 steps old")
    assert not np.isclose(got, 0.065449847, rtol=1e-6), (
        "the average of the last N readings is not N steps old: it is the average of the ages 0, 1, ..., N - 1")
    assert not np.isclose(got, np.rad2deg(want), rtol=1e-3), "return radians, not degrees"
    assert np.isclose(got, want, rtol=1e-6, atol=1e-9), (
        f"speed 50°/s, gain 8, dt 0.01, window 5: the loop settles {want:.6f} rad behind the plan, you predict {got:.6f}")
    durations = []
    for args in [(0.7, 3.0, 0.02, 9), (1.3, 12.0, 0.005, 1), (0.4, 5.0, 0.01, 15), (-0.9, 6.0, 0.01, 3)]:
        start = time.perf_counter()
        got = float(np.asarray(fn(*args)).squeeze())
        durations.append(time.perf_counter() - start)
        want = simulated(*args)
        assert np.isclose(got, want, rtol=1e-6, atol=1e-9), (
            f"speed, gain, dt, window = {args}: the loop settles {want:.6f} rad behind the plan, you predict {got:.6f}")
    assert min(durations) < 1e-3, (
        f"right, but every call takes {1000 * min(durations):.0f} ms or more: that is the loop, simulated, not a "
        "formula (a formula takes microseconds). Work the steady gap out on paper: the hints start from the steady "
        "state")
""",
    [r"""In the steady state the true angle is a ramp at the plan's speed, a constant gap behind the plan. Two
questions: which command keeps the joint moving at exactly that speed? And what is the average of the last N
samples of a ramp, compared with its newest sample?""",
     r"""The command must equal the speed, so gain × (plan − estimate) = speed. A ramp rises by speed × dt per step,
so the average of its last N samples is the newest one minus speed × dt × (the average of 0, 1, ..., N − 1).""",
     r"""plan − estimate = speed / gain and estimate = q − speed · dt · (N − 1) / 2. Subtract the second from the
first to get plan − q."""],
    r"""
def predicted_lag(speed, gain, dt, window):
    # Steady state: the command equals the plan's speed, so plan - estimate = speed / gain.
    # The estimate averages a ramp over the ages 0 ... window - 1 steps: it trails q by (window - 1) / 2 steps.
    estimator_delay = speed * dt * (window - 1) / 2
    return speed / gain - estimator_delay          # the old estimate makes the controller push harder: a smaller gap
""", "predicted_lag")

# ------------------------------------------------------------------------------------------------------ P1.5
CELLS += practice_cells("P1.5", "An estimate that is not old news", 3, "extend",
    r"""
An average of $N$ readings describes the arm as it was $(N-1)/2$ steps ago (P1.4), which is why the loop of 1.1
overshot with 25 readings and swung wider and wider with 80. But the robot knows what it told its motors. Write
an estimator that **averages the last readings, then adds back how far the arm has moved since each of them**,
computed from the commands it sent. The noise still averages out; the delay is gone.

* **Receives** `readings`, the list of all readings so far (one array of joint angles per step, newest last:
  the true angles plus noise); `commands`, the list of all commands sent so far, **one fewer** than the readings
  (command $k$ was sent after reading $k$ and turned the joints by `dt * commands[k]` before reading $k+1$);
  `window`, the number of readings to average; `dt`.
* **Returns** the estimate of the joint angles now, at the newest reading: an array shaped like a reading.
  With fewer readings than `window`, use all of them, as `np.mean(readings[-window:], axis=0)` does.
* It must not change the lists it is given.

The tests check that without noise the estimate is exactly the newest true angle, whatever the commands were
(with `window = 1` too); that with noise it is as calm as the plain average; and that in the loop of 1.1, with
80 readings, the arm no longer overshoots.
""",
    r"""
def predicting_estimate(readings, commands, window, dt):
    # YOUR CODE HERE
    raise NotImplementedError
""",
    r"""
def _tests(fn):
    dt, window = 0.01, 7
    rng = np.random.default_rng(0)
    # 1. No noise, commands that change at every step: the estimate must be the newest true angle, from step 0 on.
    q, readings, commands = np.array([0.3, -1.2]), [], []
    for k in range(40):
        readings.append(q.copy())
        kept = ([r.copy() for r in readings], [c.copy() for c in commands])
        got = fn(readings, commands, window, dt)
        assert got is not None, "return the estimate, an array shaped like a reading"
        got = np.asarray(got, dtype=float)
        assert got.shape == (2,), f"return one estimate per joint, shape (2,); got {got.shape}"
        assert all(np.array_equal(a, b) for a, b in zip(readings, kept[0])) and len(commands) == len(kept[1]), (
            "the lists of readings or commands were modified")
        m = min(window, len(readings))
        plain = np.mean(readings[-m:], axis=0)
        if k >= 1 and np.allclose(got, plain):
            raise AssertionError(f"step {k}: that is the plain average of the readings, which describes the arm "
                                 "(m - 1) / 2 steps ago. Add back what the commands did since each reading")
        if k >= 2 and np.allclose(got, plain + dt * (m - 1) / 2 * commands[-1]):     # (exact for k = 1: one command)
            raise AssertionError("right while the commands are constant, wrong when they change: adding the newest "
                                 "command times the average delay assumes the arm moved at one speed. Add back what "
                                 "each command since each reading actually did")
        if k >= 1 and np.allclose(got, 2 * plain - q):
            raise AssertionError("the correction has the wrong sign: the arm has moved on since the old readings, "
                                 "by dt times the commands sent after them")
        assert np.allclose(got, q, atol=1e-12), (
            f"step {k} ({len(readings)} readings, window {window}): without noise the estimate must equal the newest "
            f"true angle {q.round(6)}; got {got.round(6)}")
        command = rng.normal(0.0, 1.0, size=2)
        commands.append(command)
        q = q + dt * command

    # 2. One reading averaged: the estimate is that reading, the newest, and no command has been sent since it.
    newest = [np.array([0.1, 0.2]), np.array([0.3, 0.1]), np.array([0.25, 0.4])]
    try:
        got = np.asarray(fn(newest, [np.array([1.0, -1.0]), np.array([0.5, 2.0])], 1, dt), dtype=float)
    except Exception as e:
        raise AssertionError(f"with window = 1 your function raised {type(e).__name__}: {e}. With one reading averaged "
                             "no command has been sent since it, so nothing is added; and mind that commands[-0:] is "
                             "the whole list, not an empty one") from None
    assert np.allclose(got, newest[-1], atol=1e-12), (
        f"with window = 1 the estimate is the newest reading, {newest[-1]}, with nothing added (no command has been "
        f"sent since it); got {got}. Is commands[-(m - 1):] taking every command when m - 1 = 0?")

    # 3. Noise, a resting arm: as calm as the average of `window` readings, not as noisy as one reading.
    sigma, estimates = 0.05, []
    for trial in range(400):
        noisy = [np.array([1.0, 2.0]) + rng.normal(0, sigma, 2) for _ in range(12)]
        estimates.append(np.asarray(fn(noisy, [np.zeros(2)] * 11, window, dt), dtype=float))
    spread = np.std(estimates, axis=0).mean()
    assert spread < 1.3 * sigma / np.sqrt(window), (
        f"at rest the estimate spreads by {spread:.4f} rad, about one reading's noise ({sigma}): average the last "
        f"{window} readings (their spread is {sigma / np.sqrt(window):.4f})")

    # 4. The loop of 1.1 with 80 readings averaged: the plain average swings it wider and wider; this must not.
    q_start, q_goal, noise = np.deg2rad([-30.0, 60.0]), np.deg2rad([70.0, 50.0]), np.deg2rad(2.0)
    loop_rng, q, readings, commands, shoulder = np.random.default_rng(0), q_start.copy(), [], [], []
    for k in range(600):
        s = min(k * dt / 2.0, 1.0)
        readings.append(q + loop_rng.normal(0.0, noise, 2))
        command = 8.0 * ((1 - s) * q_start + s * q_goal - np.asarray(fn(readings, commands, 80, dt), dtype=float))
        commands.append(command)
        q = q + dt * command
        shoulder.append(q[0])
    overshoot = np.rad2deg(max(shoulder) - q_goal[0])
    assert overshoot < 2.0, f"in the loop of 1.1 with 80 readings the shoulder overshoots by {overshoot:.1f}°"
    assert np.all(np.abs(np.rad2deg(q - q_goal)) < 1.5), f"the arm ends {np.rad2deg(q - q_goal).round(2)}° from the goal"
""",
    [r"""Without noise, reading $i$ is the true angle $q_i$, and between reading $j$ and reading $j+1$ the joints
moved by `dt * commands[j]`. So $q_\text{now} - q_i$ is a sum of the commands sent since reading $i$. Correct each
averaged reading by its own sum, then average.""",
     r"""With $m$ readings averaged (`m = min(window, len(readings))`), the reading $j$ steps old needs
$dt\,(u_{k-j} + \dots + u_{k-1})$ added, where $u_{k-1}$ = `commands[-1]` is the newest command. Averaged over
$j = 0, \dots, m-1$: the command sent $j$ steps ago appears in the sums of the $m - j$ readings older than it.""",
     r"""estimate = mean of the last $m$ readings $+ \frac{dt}{m}\sum_{j=1}^{m-1} (m-j)\,u_{k-j}$. In NumPy:
`u = np.asarray(commands[len(commands) - (m - 1):])` holds $u_{k-m+1}, \dots, u_{k-1}$, oldest first, and their
weights are `np.arange(1, m)`, so the sum is `np.arange(1, m) @ u` (skip it when m is 1)."""],
    r"""
def predicting_estimate(readings, commands, window, dt):
    recent = np.asarray(readings[-window:], dtype=float)          # the m newest readings, oldest first
    m = len(recent)
    estimate = recent.mean(axis=0)                                # the plain average: the arm (m - 1) / 2 steps ago
    if m > 1:
        u = np.asarray(commands[len(commands) - (m - 1):], dtype=float)   # the m - 1 commands sent since the oldest
        # the command sent j steps ago moved every reading older than it, m - j of them: weights 1, 2, ..., m - 1
        estimate = estimate + dt / m * (np.arange(1, m) @ u)
    return estimate
""", "predicting_estimate")

# ------------------------------------------------------------------------------------------------------ P1.6
CELLS += practice_cells("P1.6", "Free space on a torus", 3, "implement",
    r"""
In 1.3 a disc's region of configuration space was a wall from top to bottom of the square, and it separated the
start from the goal, yet the arm reached the goal "the other way round", because the left and right edges of the
square are one line. Count the **connected pieces of free configuration space**, with the edges glued as they
are on the torus.

* **Receives** `blocked`, an `(n, n)` array of booleans: entry `[i, j]` is `True` where the arm collides, with
  $q_1$ given by the column `j` and $q_2$ by the row `i`, as in 1.3.
* **Returns** `(labels, count)`: `labels` an `(n, n)` integer array holding −1 on blocked cells and, on free
  cells, the number 0, 1, ..., count − 1 of the free region the cell belongs to (in any order); `count` the
  number of free regions.
* Two free cells are neighbours when they **share a side**, across the edges of the square too: column 0 is next
  to column n − 1, and row 0 to row n − 1. Cells that only touch at a corner are not neighbours (a diagonal step
  would squeeze between two blocked cells).

The last test builds the scene of 1.3 on a 100 × 100 grid (the 2-link arm with links of 1 and 0.8 m and the disc
at (0.6, 0.6)) and asks whether start and goal are in one piece; then it adds a second disc behind the base.
""",
    r"""
def free_components(blocked):
    blocked = np.asarray(blocked, dtype=bool)
    n = blocked.shape[0]
    # YOUR CODE HERE: return (labels, count)
    raise NotImplementedError
""",
    r"""
def _tests(fn):
    def run(blocked):
        result = fn(blocked)
        assert result is not None and len(result) == 2, "return (labels, count)"
        labels, count = np.asarray(result[0]), int(result[1])
        assert labels.shape == blocked.shape, f"labels must have the grid's shape {blocked.shape}, got {labels.shape}"
        assert np.all(labels[blocked] == -1), "blocked cells must be labelled -1"
        assert np.all(labels[~blocked] >= 0), "every free cell needs a label 0, 1, ..., count - 1"
        assert set(np.unique(labels[~blocked])) == set(range(count)), (
            f"count is {count} but the free cells carry the labels {sorted(set(np.unique(labels[~blocked])))[:8]}")
        return labels, count

    n = 12
    labels, count = run(np.zeros((n, n), dtype=bool))
    assert count == 1, f"a grid with nothing blocked is one free region, got {count}"
    wall = np.zeros((n, n), dtype=bool); wall[:, 5] = True             # one column blocked: a wall from top to bottom
    labels, count = run(wall)
    assert count != 2, ("a single wall from top to bottom splits the flat square in two, but on the torus the left "
                        "and right edges are one line: wrap around them (column 0 is next to column n - 1)")
    assert count == 1, f"one wall from top to bottom leaves one free region on the torus, got {count}"
    labels, count = run(wall.T.copy())                                  # one row blocked
    assert count == 1, ("a single wall from left to right leaves one region on the torus: the top and bottom edges "
                        f"are one line too (row 0 is next to row n - 1); got {count}")
    two = wall.copy(); two[:, 9] = True
    labels, count = run(two)
    assert count == 2, f"two walls from top to bottom cut the torus into two bands; got {count} regions"
    assert labels[0, 7] == labels[11, 8] and labels[3, 10] == labels[3, 2] and labels[3, 2] != labels[3, 7], (
        "two walls (columns 5 and 9): columns 6-8 are one band, and columns 10, 11, 0, ..., 4 the other, "
        "joined across the edge")
    diagonals = np.zeros((n, n), dtype=bool)
    for i in range(n):
        diagonals[i, i] = diagonals[i, (i + 6) % n] = True             # two diagonal walls, one cell thick
    labels, count = run(diagonals)
    assert count != 1, ("two diagonal walls one cell thick cut the torus in two, but your regions leak through them: "
                        "cells that only touch at a corner are not neighbours")
    assert count == 2, f"two diagonal walls cut the torus into two bands; got {count}"
    rng = np.random.default_rng(0)
    speckle = rng.random((n, n)) < 0.55
    labels, count = run(speckle)
    for i, j in zip(*np.nonzero(~speckle)):                            # neighbours always share a label
        for di, dj in ((0, 1), (1, 0)):
            a, b = (i + di) % n, (j + dj) % n
            if not speckle[a, b]:
                assert labels[i, j] == labels[a, b], f"free neighbours ({i}, {j}) and ({a}, {b}) got different labels"

    # The scene of 1.3 on a 100 x 100 grid: the arm (1, 0.8) and a disc at (0.6, 0.6) of radius 0.15.
    import math
    m = 100
    angles = [-math.pi + (k + 0.5) * 2 * math.pi / m for k in range(m)]

    def near(ax, ay, bx, by, cx, cy, radius):                    # does the segment a-b come within radius of c?
        s = min(1.0, max(0.0, ((cx - ax) * (bx - ax) + (cy - ay) * (by - ay)) / ((bx - ax) ** 2 + (by - ay) ** 2)))
        return math.hypot(ax + s * (bx - ax) - cx, ay + s * (by - ay) - cy) <= radius

    def touches(q1, q2, discs):                                  # one configuration at a time, links of 1 and 0.8 m
        ex, ey = math.cos(q1), math.sin(q1)
        hx, hy = ex + 0.8 * math.cos(q1 + q2), ey + 0.8 * math.sin(q1 + q2)
        return any(near(0.0, 0.0, ex, ey, cx, cy, r) or near(ex, ey, hx, hy, cx, cy, r) for (cx, cy), r in discs)

    def grid(discs):                                             # row i is q2 = angles[i], column j is q1 = angles[j]
        return np.array([[touches(q1, q2, discs) for q1 in angles] for q2 in angles])

    cell = lambda q: tuple(((wrap_angle(np.asarray(q)) + np.pi) / (2 * np.pi) * m).astype(int)[::-1])  # (row, col)
    start, goal = cell(np.deg2rad([-30.0, 60.0])), cell(np.deg2rad([70.0, 50.0]))
    labels, count = run(grid([((0.6, 0.6), 0.15)]))
    assert labels[start] == labels[goal], (
        "with the disc of 1.3 the start and the goal of 1.1 lie in one free region, reached the other way round")
    labels, count = run(grid([((0.6, 0.6), 0.15), ((-0.7, -0.3), 0.15)]))
    assert labels[start] != labels[goal], (
        "a second disc behind the base, at (-0.7, -0.3), closes the other way round too: start and goal now lie in "
        "different regions")
""",
    [r"""This is a flood fill (breadth-first search, or union-find) on a grid: take a free cell that has no label
yet, give the same label to every free cell you can reach from it, step by step, and repeat with the next new
label. The only twist is who the neighbours are.""",
     r"""The four neighbours of cell $(i, j)$ are $((i \pm 1) \bmod n,\ j)$ and $(i,\ (j \pm 1) \bmod n)$; the
`% n` is what glues the edges of the square together. A Python `while` loop over a list used as a stack is fast
enough for a grid of 200 × 200 cells.""",
     r"""`labels = np.full((n, n), -1)`, `count = 0`; for every free cell whose label is still −1: label it `count`,
put it on a stack, and while the stack is not empty, pop a cell and label and push each of its four neighbours
that is free and still −1; then `count += 1`. Return `labels, count`."""],
    r"""
def free_components(blocked):
    blocked = np.asarray(blocked, dtype=bool)
    n = blocked.shape[0]
    labels, count = np.full(blocked.shape, -1), 0
    for i0, j0 in zip(*np.nonzero(~blocked)):
        if labels[i0, j0] != -1:
            continue                                      # already part of a region found earlier
        labels[i0, j0], stack = count, [(i0, j0)]
        while stack:
            i, j = stack.pop()
            # the four cells that share a side, with % n gluing the edges of the square (the torus)
            for a, b in ((i - 1) % n, j), ((i + 1) % n, j), (i, (j - 1) % n), (i, (j + 1) % n):
                if not blocked[a, b] and labels[a, b] == -1:
                    labels[a, b] = count
                    stack.append((a, b))
        count += 1
    return labels, count
""", "free_components")
