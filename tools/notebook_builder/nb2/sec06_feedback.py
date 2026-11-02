"""Part 6 · Feedback control.

Open loop fails; P and PD on one joint as a spring and a damper; sag under gravity, the integral term and its
wind-up; gravity compensation on the two-link arm and the Panda; computed torque; what breaks a controller.
"""
from common import md, code, src, video, quiz_cells, exercise_cells

PART = 6
CELLS = []

# ------------------------------------------------------------------------------------------------------ header
CELLS.append(md(r"""
---
# Part 6 · Feedback control

Part 5 ended with the arm's equation of motion, $M(q)\,\ddot q + C(q,\dot q)\,\dot q + g(q) = \tau$, and with
inverse dynamics: give it a motion and it returns the joint torques $\tau$ that produce that motion. So moving a
robot looks solved. Plan the motion, compute the torques, send them to the motors.

It does not work, and the reason is not subtle: the equation describes the arm you *modelled*, and the motors
push the arm you *have*. A gripper that weighs a little more than the drawing says, a cable that drags, a joint
with friction: the torques are slightly wrong, nothing notices, and the error grows. The cure is the oldest idea
in control. **Measure where the joint is, compare with where it should be, and push in proportion to the
difference.** That is feedback, and this Part builds it up one term at a time. In the loop of Part 1 it is the
*control* box: the step that turns where the robot should be into the torques its motors apply.

**What you build**

* An open-loop controller, so that you see it fail (6.1).
* P and PD control of one joint, read as a **spring and a damper** on the error; gains chosen from a natural
  frequency and a damping ratio (6.2).
* What gravity does to the spring (it sags), the integral term that removes the sag, and the wind-up it brings (6.3).
* Gravity compensation, the model-based fix, on the two-link arm and on the Panda in MuJoCo (6.4).
* Computed torque, which uses the whole model to turn every joint into the same simple system (6.5).
* The four things that limit every real controller: torque limits, delay, sensor noise and model error (6.6).

**Why it matters later.** The PD controller of this Part never goes away: wherever a robot is given joint
targets, it stays in service underneath. On the arm, a motion planner (Part 10) sends it targets, and so do the
learned pick-and-place policies of Parts 16 to 19, which output a small move of the hand twenty times a second;
Part 4's inverse kinematics turns each move into joint *targets*, and the Panda's joint servos, a PD loop like the
one below, turn the targets into torque at every 2 ms step of the simulator, 500 times a second. Part 14's walker
has a mode that works the same way, and Part 21's humanoid stands on joint PD. (The cart-pole policies and the
walkers that drive their motors directly command forces and torques themselves.) When a robot with a PD loop
underneath overshoots or trembles, the cause is often in these few lines and not in the network.

**Notation.** $q$ is a joint angle and $q_\text{des}$ its target ("desired"); the **error** is
$e = q_\text{des} - q$, positive when the joint has to move in the positive direction. $\tau$ is a joint torque
in N·m. The gains are $k_p$ (N·m per rad), $k_d$ (N·m per rad/s) and $k_i$ (N·m per rad·s). Code works in
radians; the plots show degrees.
"""))

CELLS.append(video(6))

# ------------------------------------------------------------------------------------------------------ 6.1
CELLS.append(md(r"""
## 6.1 Open loop: play back the torques and hope

Take the two-link arm of Part 5 (two links of 1 m and 1 kg each, gravity along $-y$, angles counter-clockwise,
$q_1$ measured from the $x$ axis and $q_2$ from the first link). It hangs straight down at rest,
$q = (-90°, 0°)$, and we want it raised to $q = (17°, 69°)$ in a second and a half.

First a motion to follow. The standard smooth move between two poses is the **minimum-jerk** profile: with
$s = t/T$ running from 0 to 1,

$$q_\text{des}(t) = q_0 + (q_1 - q_0)\,\big(10 s^3 - 15 s^4 + 6 s^5\big),$$

which starts and ends with zero velocity and zero acceleration, so the motors are never asked for a jump.
Then the torques: `arm2_inverse_dynamics` evaluated along that motion. Send those torques to the arm as a
function of time, never looking at the arm. That is **open-loop** control.

The cell replays the same torque profile twice: on the arm the torques were computed for, and on an arm whose
links are 10% heavier.
"""))

CELLS.append(code(r"""
# Part 5 built these in this notebook; importing them lets this Part run on its own after a kernel restart.
from r101.dynamics import (rk4_step, PendulumParams, pendulum_dynamics, Arm2Params, arm2_mass_matrix, arm2_coriolis,
                           arm2_gravity, arm2_forward_dynamics, arm2_inverse_dynamics, mj_mass_matrix, mj_bias)

ARM = Arm2Params()                                   # the arm we have a model of: two 1 kg, 1 m links

def min_jerk(q0, q1, T, t):
    '''Position, velocity and acceleration at time t of the minimum-jerk move from q0 to q1 in T seconds.'''
    s = np.clip(t / T, 0.0, 1.0)
    return (q0 + (q1 - q0) * (10 * s**3 - 15 * s**4 + 6 * s**5),
            (q1 - q0) * (30 * s**2 - 60 * s**3 + 30 * s**4) / T,
            (q1 - q0) * (60 * s - 180 * s**2 + 120 * s**3) / T**2)

def run_arm(controller, q_start, qd_start=np.zeros(2), p_true=ARM, duration=3.0, dt=2e-3):
    '''Simulate the two-link arm with parameters p_true under controller(t, q, qd) -> tau; returns a log.'''
    x = np.concatenate([q_start, qd_start])
    f = lambda x, tau: np.concatenate([x[2:], arm2_forward_dynamics(x[:2], x[2:], tau, p_true)])
    log = {"t": [], "q": [], "qd": [], "tau": []}
    for k in range(round(duration / dt)):
        tau = np.asarray(controller(k * dt, x[:2].copy(), x[2:].copy()), dtype=float)
        for key, value in zip(log, [k * dt, x[:2], x[2:], tau]):
            log[key].append(value)
        x = rk4_step(f, x, tau, dt)                  # the torque is held for one step, as a digital controller holds it
        if np.abs(x[2:]).max() > 100:                # the loop has gone unstable: stop here
            break
    return {key: np.array(value) for key, value in log.items()}
"""))

CELLS.append(code(r"""
Q_START, Q_GOAL, T_MOVE = np.array([-np.pi / 2, 0.0]), np.array([0.3, 1.2]), 1.5

def open_loop(t, q, qd):                             # q and qd are ignored: nothing is measured
    q_des, qd_des, qdd_des = min_jerk(Q_START, Q_GOAL, T_MOVE, t)
    return arm2_inverse_dynamics(q_des, qd_des, qdd_des, ARM)

HEAVY = Arm2Params(m1=1.1, m2=1.1, I1=1.1 / 12, I2=1.1 / 12)        # every link 10% heavier than the model says
runs = {"the modelled arm": run_arm(open_loop, Q_START), "an arm 10% heavier": run_arm(open_loop, Q_START, p_true=HEAVY)}

t = runs["the modelled arm"]["t"]
plan = np.array([min_jerk(Q_START, Q_GOAL, T_MOVE, s)[0] for s in t])
fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
for j, ax in enumerate(axes):
    ax.plot(t, np.rad2deg(plan[:, j]), color=MUTED, ls="--", label="the plan")
    for k, (name, run) in enumerate(runs.items()):
        ax.plot(run["t"], np.rad2deg(run["q"][:, j]), color=PALETTE[k], label=name)
    ax.axvline(T_MOVE, color=GRID, lw=1)
    finish(ax, f"Joint {j + 1}: the same torques, replayed", "time (s)", "angle (degrees)" if j == 0 else None, legend=(j == 0))
plt.tight_layout(); plt.show()

for name, run in runs.items():
    for when in (T_MOVE, 3.0):
        k = min(round(when / 2e-3), len(run["t"]) - 1)
        print(f"{name:19s} at t = {run['t'][k]:.1f} s: error = {np.rad2deg(Q_GOAL - run['q'][k]).round(1) + 0.0} degrees")
"""))

CELLS.append(md(r"""
**What to notice**

* On the arm it was computed for, the torque profile works: the blue curve lies on the plan, and the error
  when the move ends (the vertical line) rounds to zero.
* On the heavier arm the same torques are too small from the first instant. The arm falls behind, arrives short
  with some velocity left, and then nothing holds it: the torque that would hold the modelled arm at the goal does
  not hold this one, so it falls away. A 10% error in the model became an error of tens of degrees, and it is
  still growing when the plot ends.
* Even the perfect replay is not safe. Look at the last printed line for the modelled arm: by $t = 3$ s a small
  error has appeared, from nothing but the rounding of the simulation. A raised arm held by a fixed torque is like
  a pencil balanced on its tip: any error grows, and open loop has no way to see it.

The controller never looked. Everything that follows is about looking.
"""))

# ------------------------------------------------------------------------------------------------------ 6.2
CELLS.append(md(r"""
## 6.2 One joint: a spring, then a spring and a damper

Strip the problem down to one joint with no gravity: a link that swings in a horizontal plane, like a door on
its hinge. If its moment of inertia about the hinge is $I$, Newton's law for rotation is $I\,\ddot q = \tau$.
(This is Part 5's pendulum with $g = 0$, so $I = m l^2$.)

**P control.** The simplest feedback law pushes in proportion to the error:

$$\tau = k_p\,e = k_p\,(q_\text{des} - q).$$

That is exactly the law of a torsional spring of stiffness $k_p$ attached between the joint and its target.
Nothing physical is attached: the motor *imitates* the spring, a thousand times a second. And a spring with a
mass on it does what springs do: $I\,\ddot q = k_p (q_\text{des} - q)$ swings through the target and back, for
ever, at the **natural frequency**

$$\omega_n = \sqrt{k_p / I}\quad\text{(rad/s)}.$$

**PD control.** To stop the swinging, take energy out: add a damper, a torque that opposes velocity,

$$\tau = k_p\,e + k_d\,\dot e .$$

For a target that stands still, $\dot e = -\dot q$, so the second term is $-k_d\,\dot q$: a brake proportional
to speed. Substituting into $I\ddot q = \tau$ (and using $\ddot e = -\ddot q$) gives the equation of the error,

$$I\,\ddot e + k_d\,\dot e + k_p\,e = 0
\qquad\Longleftrightarrow\qquad
\ddot e + 2\zeta\omega_n\,\dot e + \omega_n^2\,e = 0,\qquad
\zeta = \frac{k_d}{2\sqrt{k_p\,I}} .$$

Two numbers describe everything this joint will do. $\omega_n$ sets the **speed** (the time scale is
$1/\omega_n$). The **damping ratio** $\zeta$ (zeta, no units) sets the **shape**:

* $\zeta < 1$, *underdamped*: overshoots and rings;
* $\zeta = 1$, *critically damped*: the fastest approach with no overshoot;
* $\zeta > 1$, *overdamped*: no overshoot, but it creeps.

The course's `PID` class holds all three terms of this Part; with $k_i = 0$ it is the PD law above.
`saturate` is a motor's torque limit, needed from 6.3 on.
"""))

CELLS.append(src("control", "PID", "saturate"))

CELLS.append(md(r"""
`PID.step` estimates $\dot e$ from the last two errors, the way a real controller has to. The helper below
closes the loop around one joint: measure, compute the torque, apply it for one time step, repeat.
"""))

CELLS.append(code(r"""
def run_joint(pid, p, target, duration=2.0, dt=1e-3, limit=np.inf):
    '''Drive one joint (Part 5's pendulum with parameters p) from rest at 0 to `target` with a PID controller.
    Returns the times, the angles, the torques and the controller's integral term (ki times the integral).'''
    pid.reset()
    x, log = np.zeros(2), []
    for k in range(round(duration / dt)):
        tau = float(saturate(pid.step(target - x[0], dt), limit))         # measure, compare, push
        log.append((k * dt, x[0], tau, pid.ki * pid.integral))
        x = rk4_step(lambda x, u: pendulum_dynamics(x, u, p), x, tau, dt)
    return np.array(log).T

def overshoot_and_settling(t, q, target):
    '''Overshoot as a fraction of the step, and the time after which q stays within 2% of the target.'''
    outside = np.abs(q - target) > 0.02 * abs(target)
    return max(0.0, (q.max() - target) / target), (t[outside][-1] if outside.any() else 0.0)

DOOR = PendulumParams(m=1.0, l=0.5, g=0.0)           # no gravity: a 1 kg mass, 0.5 m from a vertical hinge
I_DOOR = DOOR.m * DOOR.l**2                          # 0.25 kg m^2
target, kp = np.deg2rad(60), 25.0

fig, (left, right) = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
t, q, _, _ = run_joint(PID(kp=kp), DOOR, target)
left.plot(t, np.rad2deg(q), color=PALETTE[7])
left.axhline(60, color=MUTED, ls="--", lw=1)
finish(left, "P only: a spring", "time (s)", "angle (degrees)", legend=False)

print(f"kp = {kp} N m/rad on I = {I_DOOR} kg m^2: natural frequency = {np.sqrt(kp / I_DOOR):.0f} rad/s\n")
for k, kd in enumerate([1.0, 5.0, 10.0]):
    zeta = kd / (2 * np.sqrt(kp * I_DOOR))
    t, q, _, _ = run_joint(PID(kp=kp, kd=kd), DOOR, target)
    over, settle = overshoot_and_settling(t, q, target)
    right.plot(t, np.rad2deg(q), color=PALETTE[k], label=f"kd = {kd:g}  (ζ = {zeta:g})")
    print(f"kd = {kd:4.1f}: damping ratio = {zeta:.1f}, overshoot = {100 * over:4.1f}% of the step, within 2% of the target after {settle:.2f} s")
right.axhline(60, color=MUTED, ls="--", lw=1)
finish(right, "PD: a spring and a damper", "time (s)")
plt.tight_layout(); plt.show()
"""))

CELLS.append(md(r"""
**What to notice**

* P alone never settles. The joint swings between 0° and 120°, twice the target, about three times in the two
  seconds shown: the period is $2\pi/\omega_n = 0.63$ s. A simulated spring has nothing to lose energy to.
* The three damped curves share the same spring, so they leave the start identically. The damper decides the
  rest. With $\zeta = 0.2$ the joint overshoots by about half the step and is still ringing near the end of the
  plot. With $\zeta = 1$ it arrives in about 0.6 s without overshooting. With $\zeta = 2$ it also never
  overshoots, and takes more than twice as long: too much brake.
* For a critically damped joint, "within 2% after 0.59 s" with $\omega_n = 10$ rad/s gives a rule worth
  remembering: **settling takes about $6/\omega_n$**.

### Choosing gains

This is how gains are chosen in practice, in the other direction from the cell above. You do not start with
$k_p$ and $k_d$; you start with what you want: "settle in about 0.3 s, without overshoot" means
$\omega_n \approx 20$ rad/s and $\zeta = 1$. Then you solve the two definitions,
$\omega_n = \sqrt{k_p/I}$ and $\zeta = k_d / (2\sqrt{k_p I})$, for the gains. Both depend on the inertia
the joint has to move, which is why a wrist joint and a shoulder joint of the same arm get very different gains.
"""))

CELLS += exercise_cells("6.1",
    r"""
### Exercise 6.1 · Gains from a specification

Implement `pd_gains(natural_frequency, damping_ratio, inertia)`. It receives the natural frequency $\omega_n$
in rad/s, the damping ratio $\zeta$, and the inertia $I$ the joint moves in kg·m², and returns the pair
`(kp, kd)` that gives a joint obeying $I\,\ddot q = \tau$ exactly that behaviour under
$\tau = k_p\,e + k_d\,\dot e$.

Solve $\omega_n = \sqrt{k_p / I}$ and $\zeta = k_d / (2\sqrt{k_p\,I})$ for $k_p$ and $k_d$ on paper first.
""",
    r"""
def pd_gains(natural_frequency, damping_ratio, inertia):
    # YOUR CODE HERE: return (kp, kd)
    raise NotImplementedError
""",
    r"""
def _tests(fn):
    got = fn(10.0, 1.0, 1.0)
    assert got is not None, "return the pair (kp, kd)"
    assert np.shape(got) == (2,), f"return two numbers (kp, kd), got something of shape {np.shape(got)}"
    kp, kd = got
    assert not (np.isclose(kp, 20.0) and np.isclose(kd, 100.0)), "the order is (kp, kd): stiffness first, damping second"
    assert np.isclose(kp, 100.0), f"with inertia 1, kp is the natural frequency squared: expected 100 for 10 rad/s, got {kp}"
    assert np.isclose(kd, 20.0), f"with inertia 1 and damping ratio 1, kd = 2 * 10 = 20, got {kd}"

    kp, kd = fn(8.0, 0.5, 0.25)          # by hand: kp = 0.25 * 8^2 = 16,  kd = 2 * 0.5 * 8 * 0.25 = 2
    assert not np.isclose(kp, 64.0), (
        "kp does not use the inertia: omega_n = sqrt(kp / I), so a heavier joint needs a stiffer spring for the same frequency")
    assert np.isclose(kp, 16.0), f"kp: expected 0.25 * 8^2 = 16, got {kp}"
    assert not np.isclose(kd, 8.0), "kd does not use the inertia: zeta = kd / (2 sqrt(kp I)) gives kd = 2 zeta omega_n I"
    assert not np.isclose(kd, 4.0), "kd = 2 zeta sqrt(kp I), and you have 2 zeta sqrt(kp): the inertia is missing under the root"
    assert not np.isclose(kd, 16.0), "kd grows with the natural frequency, not with its square: kd = 2 zeta omega_n I"
    assert np.isclose(kd, 2.0), f"kd: expected 2 * 0.5 * 8 * 0.25 = 2, got {kd}"

    # the gains must produce the behaviour: simulate the joint and measure the overshoot of a damping ratio of 0.5
    kp, kd = fn(12.0, 0.5, I_DOOR)
    t, q, _, _ = run_joint(PID(kp=kp, kd=kd), DOOR, 1.0)
    over, _ = overshoot_and_settling(t, q, 1.0)
    expected = np.exp(-np.pi * 0.5 / np.sqrt(1 - 0.5**2))          # the overshoot of a second-order system
    assert abs(over - expected) < 0.01, f"simulated overshoot {over:.3f}, expected {expected:.3f} for a damping ratio of 0.5"
""",
    r"""
def pd_gains(natural_frequency, damping_ratio, inertia):
    # omega_n = sqrt(kp / I)          =>  kp = I omega_n^2
    # zeta = kd / (2 sqrt(kp I))      =>  kd = 2 zeta sqrt(kp I) = 2 zeta omega_n I
    kp = inertia * natural_frequency**2
    kd = 2 * damping_ratio * natural_frequency * inertia
    return kp, kd
""", "pd_gains")

CELLS += quiz_cells("6.1",
    "A joint is tuned to be critically damped (ζ = 1) while the arm is empty. The arm then picks up a load that "
    "doubles the inertia the joint has to move. The gains stay as they were. How does the joint respond to a new "
    "target now?",
    ["It is underdamped (ζ ≈ 0.7): slower, with a small overshoot, because ζ falls as the inertia grows",
     "It is still critically damped, only slower: ζ is set by the two gains, and the inertia changes just ω",
     "It is overdamped (ζ ≈ 1.4): the heavier load resists motion, so it creeps to the target without overshoot",
     "Nothing changes: the gains fix the response, and the load only changes how much torque it takes"], "A",
    "ζ = kd / (2 sqrt(kp I)) has the inertia under the root: doubling I divides ζ by sqrt(2), to about 0.71, and "
    "ω = sqrt(kp / I) falls by the same factor. The joint is slower and overshoots by about 4%. The damping ratio "
    "is not a property of the gains alone, which rules out 'still critically damped' and 'nothing changes'. "
    "'Overdamped' has the direction backwards: a heavier load carries more momentum past the target for the same "
    "brake, so the damper is relatively weaker, not stronger. This is why an arm tuned empty rings when it carries "
    "something, and why 6.5 will put the inertia into the control law.", shuffle=3)

# ------------------------------------------------------------------------------------------------------ 6.3
CELLS.append(md(r"""
## 6.3 Gravity makes the spring sag, and the integral term

Now turn the hinge on its side, so that gravity acts on the link. This is Part 5's pendulum again: $q = 0$
hangs straight down, and its equation is $m l^2\,\ddot q = \tau - m g l \sin q$. Ask the PD controller to
hold the link horizontal, $q_\text{des} = 90°$, where gravity pulls hardest.

When the joint has come to rest, $\ddot q = \dot q = 0$, and the equation says the motor torque must equal the
gravity torque, $\tau = m g l \sin q$. But a PD controller at rest can only produce $\tau = k_p\,e$. Torque
requires error:

$$k_p\,e_\text{rest} = m g l \sin q \qquad\Longrightarrow\qquad e_\text{rest} = \frac{m g l \sin q}{k_p}.$$

Hang a weight on a spring and the spring stretches. The joint settles *below* its target by exactly the amount
of stretch that makes the spring carry the weight.
"""))

CELLS.append(code(r"""
LINK = PendulumParams(m=1.0, l=0.5)                  # the same joint with gravity: holding it horizontal takes m g l
target = np.deg2rad(90)
print(f"torque needed to hold the link horizontal: m g l = {LINK.m * LINK.g * LINK.l:.2f} N m\n")

fig, ax = plt.subplots(figsize=(8, 3.4))
for k, kp in enumerate([25.0, 100.0, 400.0]):
    kd = 2 * np.sqrt(kp * I_DOOR)                    # critically damped for every stiffness
    t, q, tau, _ = run_joint(PID(kp=kp, kd=kd), LINK, target, duration=1.5)
    ax.plot(t, np.rad2deg(q), color=PALETTE[k], label=f"kp = {kp:g}")
    predicted = LINK.m * LINK.g * LINK.l * np.sin(q[-1]) / kp
    print(f"kp = {kp:5.0f}: rests {np.rad2deg(target - q[-1]):5.2f}° below the target   "
          f"(m g l sin q / kp = {np.rad2deg(predicted):5.2f}°),  motor torque = {tau[-1]:.2f} N m")
ax.axhline(90, color=MUTED, ls="--", lw=1)
finish(ax, "PD under gravity: the joint rests below its target", "time (s)", "angle (degrees)")
plt.show()
"""))

CELLS.append(md(r"""
**What to notice.** Every run comes to rest short of 90°, by the amount the formula predicts, and in every run
the motor ends up supplying nearly the full gravity torque: the error is what generates it. Multiplying $k_p$
by four divides the sag by four. So one fix is a stiffer spring, and 6.6 shows why that road is closed after a
while. The classical fix is a third term.

### The integral term

Add a torque proportional to the *accumulated* error:

$$\tau = k_p\,e + k_i \int_0^t e\,\mathrm{d}t + k_d\,\dot e .$$

As long as any error remains, the integral keeps growing and pushes harder. The only place the joint can come
to rest is where the integral has stopped changing, which means $e = 0$. At that point the integral term alone
carries the gravity torque. It has *learned* the constant push the joint needs, without a model.
"""))

CELLS.append(code(r"""
fig, (left, right) = plt.subplots(1, 2, figsize=(10, 3.6))
for k, ki in enumerate([0.0, 20.0, 60.0]):
    t, q, tau, integral = run_joint(PID(kp=25.0, ki=ki, kd=5.0), LINK, target, duration=4.0)
    left.plot(t, np.rad2deg(q), color=PALETTE[k], label=f"ki = {ki:g}")
    right.plot(t, integral, color=PALETTE[k], label=f"ki = {ki:g}")
    print(f"ki = {ki:4.0f}: error at the end = {np.rad2deg(target - q[-1]):6.2f}°,  highest point = {np.rad2deg(q.max()):6.1f}°,  "
          f"integral term at the end = {integral[-1]:.2f} N m")
left.axhline(90, color=MUTED, ls="--", lw=1)
right.axhline(LINK.m * LINK.g * LINK.l, color=MUTED, ls="--", lw=1)
finish(left, "PID under gravity", "time (s)", "angle (degrees)")
finish(right, "The integral term (dashed: m g l)", "time (s)", "torque (N m)", legend=False)
plt.tight_layout(); plt.show()
"""))

CELLS.append(md(r"""
**What to notice**

* With $k_i = 0$ the sag from the previous cell is back. With $k_i = 60$ the final error is zero and the
  integral term ends on the dashed line: it supplies the whole gravity torque, and the spring is relaxed.
* The price is on the left. The integral is a *memory* of past error, and the long approach from 0° fills it
  with more than the joint finally needs (on the right, both curves rise above the dashed line). The only way to
  empty it is to spend time on the other side of the target. With $k_i = 60$ that is an overshoot of 18°. With
  $k_i = 20$ the overshoot is small, and the surplus drains so slowly that after four seconds the joint is still
  a tenth of a degree above the target, creeping down.
* Push $k_i$ further and the loop goes unstable. For this joint the limit is $k_i < k_p k_d / I$ (500 here):
  an integrator adds delay to the loop, and too much of it turns the corrections into pushes at the wrong time.

### Wind-up

The overshoot becomes much worse when the motor cannot deliver what the controller asks for. Suppose the motor
saturates at 6 N·m, not much above the 4.9 N·m that holding takes. During the approach the controller asks for more,
the motor gives 6, the joint rises slowly, and all that time the error is being integrated. The integral
**winds up** to a value that no longer has anything to do with gravity. `PID` has the standard defence: `i_limit`
clamps the integral, here so that the integral term can never exceed 1.2 times the gravity torque it is there to
supply.
"""))

CELLS.append(code(r"""
ki, hold = 40.0, LINK.m * LINK.g * LINK.l
cases = {"no torque limit":                       dict(pid=PID(kp=25.0, ki=ki, kd=5.0), limit=np.inf),
         "motor saturates at 6 N m":              dict(pid=PID(kp=25.0, ki=ki, kd=5.0), limit=6.0),
         "saturates at 6 N m, integral clamped":  dict(pid=PID(kp=25.0, ki=ki, kd=5.0, i_limit=1.2 * hold / ki), limit=6.0)}

fig, (left, right) = plt.subplots(1, 2, figsize=(10, 3.6))
for k, (name, case) in enumerate(cases.items()):
    t, q, tau, integral = run_joint(case["pid"], LINK, target, duration=4.0, limit=case["limit"])
    _, settle = overshoot_and_settling(t, q, target)
    left.plot(t, np.rad2deg(q), color=PALETTE[k], label=name)
    right.plot(t, integral, color=PALETTE[k])
    print(f"{name:37s}: highest point = {np.rad2deg(q.max()):5.1f}°,  largest integral term = {integral.max():5.2f} N m,  settled after {settle:.2f} s")
left.axhline(90, color=MUTED, ls="--", lw=1)
right.axhline(hold, color=MUTED, ls="--", lw=1)
finish(left, "Integral wind-up", "time (s)", "angle (degrees)")
finish(right, "The integral term (dashed: m g l)", "time (s)", "torque (N m)", legend=False)
plt.tight_layout(); plt.show()
"""))

CELLS.append(md(r"""
**What to notice.** With the weak motor (orange) the integral term climbs to more than three times the gravity
torque while the joint is still on its way, and the joint then sails 22° past the target before the surplus is
worked off. The clamp (green) changes nothing about the motor; it only stops the controller from remembering
more than it could ever need: its integral term goes flat at 5.9 N·m. The overshoot shrinks to 2° and the joint
settles soonest of the three, sooner even than with a motor of unlimited torque.

Wind-up happens whenever the error persists for a reason the integral cannot fix: a saturated motor, a joint
against its end stop, an arm switched off while the controller keeps running. Every practical PID has an
answer to it (clamping, as here, or freezing the integral while the output is saturated).
"""))

CELLS += quiz_cells("6.2",
    "A PID-controlled joint (no clamp on the integral) is on its way to a target when it meets an obstacle and "
    "stops 2° short. It pushes against the obstacle for ten seconds. Then the obstacle is taken away. "
    "What does the joint do?",
    ["It shoots well past the target: the integral grew all the time the joint was blocked, and drains only "
     "beyond it",
     "It closes the remaining 2° gently: the error is small, so the torque on the joint is small as well",
     "It stays where it is: after ten seconds at rest the derivative term has taken all the energy out",
     "It closes the 2° and stops, because the integral term is reset whenever the error stops changing"], "A",
    "For ten seconds the error was a constant 2°, and the integral term grew the whole time: by the end it is "
    "ki × 2° × 10 s, far more than the proportional term's kp × 2°. When the obstacle goes, that stored torque "
    "is released at once; it can only shrink while the error is negative, that is, beyond the target. "
    "'Closes the remaining 2° gently' describes a PD controller, whose torque depends only on the present error. "
    "The derivative term produces torque from the rate of change of the error, so it is zero at rest and stores "
    "nothing. And "
    "nothing resets an integral by itself; clamps and resets are what a designer adds against exactly this. "
    "On a real arm this is a safety matter: a robot that was blocked can lunge when released.")

# ------------------------------------------------------------------------------------------------------ 6.4
CELLS.append(md(r"""
## 6.4 Gravity compensation: use the model

The integral term discovers the gravity torque by accumulating error. But Part 5 gave us that torque in closed
form: it is the $g(q)$ of the manipulator equation, and `arm2_gravity` computes it for the two-link arm. If we
know it, we can simply add it:

$$\tau = \underbrace{g(q)}_{\text{what the model knows}} + \underbrace{k_p\,e + k_d\,\dot e}_{\text{feedback for the rest}} .$$

Put this into $M\ddot q + C\dot q + g = \tau$ and the two $g$ terms cancel. What is left is an arm in a world
without gravity, pulled by the spring and the damper: no sag, and no integral with its memory. The model term
is called **feedforward**, because it is computed from what we know and not from the error.

One convention, because the sign trips people up. $g(q)$ stands on the *left* of the manipulator equation, so
it is the torque gravity *demands*: to hold still ($\ddot q = \dot q = 0$) the motors must supply $\tau = g(q)$.
The same holds for the pendulum of 6.3, where $g(q) = m g l \sin q$.
"""))

CELLS += exercise_cells("6.2",
    r"""
### Exercise 6.2 · PD with gravity compensation

Implement `gravity_compensated_pd(q, qd, q_des, kp, kd, gravity)` for an arm that should go to the fixed pose
`q_des` and stay there.

* `q`, `qd`: the measured joint angles and velocities (arrays of the same length);
* `q_des`: the target angles, which do not move (so the target's velocity is zero);
* `kp`, `kd`: the gains;
* `gravity`: a *function*; `gravity(q)` returns the gravity torques $g(q)$ of the arm at the angles `q`.

Return the joint torques. There are three terms; think about the sign of each and about *where* the gravity
torque has to be evaluated.
""",
    r"""
def gravity_compensated_pd(q, qd, q_des, kp, kd, gravity):
    # YOUR CODE HERE
    raise NotImplementedError
""",
    r"""
def _tests(fn):
    g = lambda q: arm2_gravity(q, ARM)
    zero_g = lambda q: np.zeros(2)
    q, still = np.array([0.4, -0.9]), np.zeros(2)

    # 1. at the target and at rest, the spring and the damper are silent: only gravity is left
    got = fn(q, still, q, 100.0, 20.0, g)
    assert got is not None, "return the joint torques"
    got = np.asarray(got, dtype=float)
    assert got.shape == (2,), f"return one torque per joint (shape (2,)), got shape {got.shape}"
    assert not np.allclose(got, 0), "at the target and at rest the arm still has to be held up: the gravity term is missing"
    assert not np.allclose(got, -g(q)), (
        "the gravity term has the wrong sign: g(q) is the torque gravity demands (M q'' + C q' + g = tau), so add it")
    assert np.allclose(got, g(q)), f"at the target and at rest the torque should be g(q) = {g(q).round(3)}, got {got.round(3)}"

    # 2. the spring, without gravity: at rest, 0.1 rad short of the target on joint 1
    got = np.asarray(fn(q, still, q + [0.1, 0.0], 100.0, 20.0, zero_g), dtype=float)
    assert not np.allclose(got, [-10.0, 0.0]), "the spring pushes away from the target: the error is q_des - q, not q - q_des"
    assert np.allclose(got, [10.0, 0.0]), f"spring term: expected kp (q_des - q) = [10, 0], got {got.round(3)}"

    # 3. the damper, without gravity: at the target, moving at +0.5 rad/s on joint 2
    got = np.asarray(fn(q, np.array([0.0, 0.5]), q, 100.0, 20.0, zero_g), dtype=float)
    assert not np.allclose(got, [0.0, 10.0]), "the damper pushes along the velocity; it must oppose it: -kd * qd"
    assert not np.allclose(got, 0), "the damper is missing: a joint moving through its target must be braked"
    assert np.allclose(got, [0.0, -10.0]), f"damper term: expected -kd qd = [0, -10], got {got.round(3)}"

    # 4. gravity belongs to the pose the arm is in
    q_des = np.array([1.2, 0.3])
    got = np.asarray(fn(q, still, q_des, 100.0, 20.0, g), dtype=float)
    assert not np.allclose(got, 100.0 * (q_des - q) + g(q_des)), (
        "gravity is evaluated at q_des; the arm is at q, and that is where gravity acts on it")
    assert np.allclose(got, 100.0 * (q_des - q) + g(q)), "all three terms together: kp (q_des - q) - kd qd + gravity(q)"
""",
    r"""
def gravity_compensated_pd(q, qd, q_des, kp, kd, gravity):
    # spring towards the target, damper against the velocity (the target stands still), and the model's gravity
    # torque at the pose the arm is in right now
    return kp * (q_des - q) - kd * qd + gravity(q)
""", "gravity_compensated_pd")

CELLS.append(md(r"""
The package's PD law is `pd_torque`. It also takes a target *velocity* `qd_des`, for targets that move, and
leaves the feedforward to the caller. (`wrap=True` is for joints that can turn all the way round, such as a
wheel: it sends the joint the short way. An arm joint has limits, so it stays `False` here.)
"""))

CELLS.append(src("control", "pd_torque"))

CELLS.append(md(r"""
**On the two-link arm.** Repeat the move of 6.1, now with the loop closed. Three runs: PD alone; PD plus the
model's gravity torque; and the last one again on the arm that is 10% heavier than the model, the arm that
open-loop control dropped.
"""))

CELLS.append(code(r"""
KP, KD = 100.0, 20.0

def pd_only(t, q, qd):
    q_des, qd_des, _ = min_jerk(Q_START, Q_GOAL, T_MOVE, t)
    return pd_torque(q, qd, q_des, qd_des, KP, KD)

def pd_plus_gravity(t, q, qd):
    return pd_only(t, q, qd) + arm2_gravity(q, ARM)              # gravity from the model, at the measured pose

runs = {"PD only": run_arm(pd_only, Q_START),
        "PD + gravity": run_arm(pd_plus_gravity, Q_START),
        "PD + gravity, arm 10% heavier": run_arm(pd_plus_gravity, Q_START, p_true=HEAVY)}

fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
for j, ax in enumerate(axes):
    ax.plot(t_plan := runs["PD only"]["t"], np.rad2deg([min_jerk(Q_START, Q_GOAL, T_MOVE, s)[0][j] for s in t_plan]),
            color=MUTED, ls="--", label="the plan")
    for k, (name, run) in enumerate(runs.items()):
        ax.plot(run["t"], np.rad2deg(run["q"][:, j]), color=PALETTE[k], label=name)
    finish(ax, f"Joint {j + 1}: the move of 6.1, closed loop", "time (s)", "angle (degrees)" if j == 0 else None, legend=(j == 0))
plt.tight_layout(); plt.show()

for name, run in runs.items():
    print(f"{name:30s} error at t = 3 s: {np.rad2deg(Q_GOAL - run['q'][-1]).round(2) + 0.0} degrees")
print(f"\nPD only, predicted: g(q) / kp at the resting pose = {np.rad2deg(arm2_gravity(runs['PD only']['q'][-1], ARM) / KP).round(2)} degrees")
"""))

CELLS.append(md(r"""
**What to notice**

* PD alone rests 9° low at the shoulder (joint 1), which carries both links; the elbow carries little at this
  pose and sags by less than a degree. The resting error is $g(q)/k_p$ joint by joint, as in 6.3: the last
  line predicts it.
* With the gravity term the final error is zero to the two decimals shown. On the way there the arm does not
  stay on the plan: it lags at first and swings past at the end. Gravity is cancelled, but the spring still
  needs error to accelerate the links. That is the subject of 6.5.
* On the heavier arm the gravity term is 10% too small, and the arm still arrives within a degree. The spring
  only has to carry the *part of gravity the model got wrong*, a tenth of what PD alone carries. This is the
  division of labour to remember: **the model does the bulk of the work, and feedback corrects what the model
  misses.** In 6.1 the same model error, with no feedback, dropped the arm.

### On the Panda

The two-link arm lives in our own simulator. The Panda lives in MuJoCo, and the pattern is the same.
`load_panda(torque_control=True)` gives the arm motors that take a torque in N·m (limited to 87 N·m on the four
large joints and 12 N·m on the three wrist joints). `mj_bias` from Part 5 returns MuJoCo's $C\dot q + g$ for all
seven joints at once, so gravity compensation is one function call. `simulate` from the course package runs a
controller on the arm. At every step of 2 ms it does four things:

1. It runs the first half of a MuJoCo step (`mj_step1`), which computes everything that depends on the current
   state. So when the controller is called, `data` already holds the mass matrix and the bias forces at the
   current $q, \dot q$, and the controllers below can call `mj_bias` and `mj_mass_matrix` without the
   `mj_forward` those functions otherwise ask for.
2. It calls `controller(model, data, t)` and clips the seven torques it returns to the motors' limits.
3. It finishes the step (`mj_step2`) with that torque held constant for the whole 2 ms. The controller therefore
   runs at the rate of the physics, 500 Hz, and holds its output in between, as a digital controller does.
4. It logs the time, angles, velocities and torques.

It returns the log as a dictionary: `t`, `q`, `qd`, `tau`, the rendered `frames` when `record_fps` is given (that
is where the clips below come from), and `diverged` with `t_diverged` in case the controller blew up.

First, hold the home pose with the same gains as above, without and with the model term.
"""))

CELLS.append(code(r"""
# two 2 s runs with clips: about 10 to 12 s on the build machine's CPU, under load (a laptop may differ)
from r101.robots import load_panda, PANDA_HOME, PANDA_TORQUE_LIMITS
from r101.control import simulate

PANDA, PANDA_DATA = load_panda(torque_control=True)
ZERO7 = np.zeros(7)

def panda_reset():
    '''Put the Panda back at its home pose, at rest.'''
    mujoco.mj_resetData(PANDA, PANDA_DATA)
    PANDA_DATA.qpos[:7] = PANDA_HOME
    mujoco.mj_forward(PANDA, PANDA_DATA)

def panda_run(controller, duration, **kwargs):
    '''Run controller(model, data, t) -> 7 torques on the Panda, starting from its home pose; returns the log.'''
    panda_reset()
    return simulate(PANDA, PANDA_DATA, controller, duration, **kwargs)

def hold_pd(model, data, t):
    return pd_torque(data.qpos[:7], data.qvel[:7], PANDA_HOME, ZERO7, KP, KD)

def hold_pd_gravity(model, data, t):
    return hold_pd(model, data, t) + mj_bias(model, data)[:7]

fps = scaled(15, 5)
T_HOLD = scaled(2.0, 0.5)                            # seconds simulated (shorter in fast mode)
holding = panda_run(hold_pd_gravity, T_HOLD, record_fps=fps, width=240, height=240)
sagging = panda_run(hold_pd, T_HOLD, record_fps=fps, width=240, height=240)

mujoco.mj_forward(PANDA, PANDA_DATA)                 # PANDA_DATA is at the end of the second run: the sagged pose
gravity_rest = mj_bias(PANDA, PANDA_DATA)[:7]
print(f"PD + gravity, error after {T_HOLD:g} s (degrees):    ", np.rad2deg(PANDA_HOME - holding["q"][-1]).round(1) + 0.0)
print(f"PD only, error after {T_HOLD:g} s (degrees):         ", np.rad2deg(PANDA_HOME - sagging["q"][-1]).round(1) + 0.0)
print("gravity torque at the sagged pose (N m):    ", gravity_rest.round(1) + 0.0)
print("predicted sag, that torque / kp (degrees):  ", np.rad2deg(gravity_rest / KP).round(1) + 0.0)
show_video([np.hstack(pair) for pair in zip(holding["frames"], sagging["frames"])], fps=fps, width=480)
"""))

CELLS.append(md(r"""
**What to notice.** Left, with the model term, the arm does not move at all; right, PD only, it droops as soon
as it is released and hangs low. The sag is $g/k_p$ joint by joint again: the last two printed rows agree with
the second. Joint 4, the elbow, carries the forearm and the hand on a long lever and gives way most, by more
than twelve degrees; joints 1 and 7 turn about vertical axes at this pose, feel no gravity, and do not sag.

**One pair of gains, seven different joints.** We used $k_p = 100$, $k_d = 20$ on every joint. Section 6.2 says
what that means for each one, if we take the diagonal of the mass matrix as "the inertia the joint moves":
"""))

CELLS.append(code(r"""
panda_reset()
inertia = np.diag(mj_mass_matrix(PANDA, PANDA_DATA))[:7]                  # the diagonal of M(q) at the home pose
print("inertia seen by each joint (kg m^2):", inertia.round(2))
print("natural frequency (rad/s):          ", np.sqrt(KP / inertia).round(1))
print("damping ratio:                      ", (KD / (2 * np.sqrt(KP * inertia))).round(2))
"""))

CELLS.append(md(r"""
The wrist joints move a tenth of the inertia the shoulder joints move, so the same gains make them three times
faster and heavily overdamped, while joint 2 is underdamped. And these numbers hold at one pose only: the
inertia changes as the arm folds (Part 5's "felt inertia"). Keep this in mind for 6.5.

**Moving between two poses.** There are two ways to send the arm to a new pose. Change the target in one jump
and let the spring do the rest; or slide the target there along a minimum-jerk profile, as in 6.1, so that the
error stays small the whole way.
"""))

CELLS.append(code(r"""
# two 3 s runs, one clip: about 9 to 10 s on the build machine's CPU, under load (a laptop may differ)
Q_B = np.array([0.9, 0.3, -0.3, -1.3, 0.2, 1.8, 0.3])                    # a pose reaching forward and to the left
T_GLIDE = scaled(2.0, 0.5)                                                # seconds the glide takes (fast mode: less)

def jump(model, data, t):
    return mj_bias(model, data)[:7] + pd_torque(data.qpos[:7], data.qvel[:7], Q_B, ZERO7, KP, KD)

def glide(model, data, t):
    q_des, qd_des, _ = min_jerk(PANDA_HOME, Q_B, T_GLIDE, t)
    return mj_bias(model, data)[:7] + pd_torque(data.qpos[:7], data.qvel[:7], q_des, qd_des, KP, KD)

jumped = panda_run(jump, 1.5 * T_GLIDE)
glided = panda_run(glide, 1.5 * T_GLIDE, record_fps=fps)
for name, log in [("target jumps", jumped), (f"target glides for {T_GLIDE:g} s", glided)]:
    at_limit = (np.abs(log["tau"]) >= PANDA_TORQUE_LIMITS - 1e-9).any(axis=1).sum()
    print(f"{name:22s}: final error = {np.rad2deg(np.abs(Q_B - log['q'][-1]).max()):.2f}°,  top joint speed = {np.abs(log['qd']).max():.1f} rad/s,  "
          f"largest torque = {np.abs(log['tau']).max():.0f} N m,  steps with a motor at its limit: {at_limit}")
show_video(glided["frames"], fps=fps, width=480)
"""))

CELLS.append(md(r"""
**What to notice.** Both arrive. The jump does it by brute force: at the first instant the error is the whole
distance, the spring asks for more torque than the motors have (several of them hit their limits), and the arm
whips across at several radians per second. The glide keeps the target just ahead of the arm, so the same gains
ask for moderate torques and the arm moves the way the clip shows. This is why a robot is never given a distant
target directly: something upstream (a trajectory generator here, a planner in Part 10, a learned policy that
moves the hand in small steps in Parts 16 to 19) feeds the PD loop targets it can follow.
"""))

# ------------------------------------------------------------------------------------------------------ 6.5
CELLS.append(md(r"""
## 6.5 Computed torque: cancel everything the model knows

Gravity compensation cancels one term of the manipulator equation. While the arm moves slowly that is the term
that matters. When it moves fast, the others wake up: accelerating one joint takes a torque that depends on the
pose ($M(q)$ changes), accelerating joint 1 pushes on joint 2 (the off-diagonal entries of $M$), and
velocities produce Coriolis and centrifugal torques ($C\dot q$). To a PD controller with gravity compensation
all of these are disturbances, and its only tool against a disturbance is error.

If the model knows these terms too, cancel them too. Choose

$$\tau = M(q)\,\big(\ddot q_\text{des} + k_p\,e + k_d\,\dot e\big) + C(q,\dot q)\,\dot q + g(q).$$

Substitute into $M\ddot q + C\dot q + g = \tau$. The $C$ and $g$ terms cancel, $M$ can be divided out
(it is always invertible), and what remains is

$$\ddot e + k_d\,\dot e + k_p\,e = 0 \qquad\text{for every joint, separately.}$$

Compare with 6.2. The inertia is gone from the equation: each joint's error behaves like a **unit mass** on our
spring and damper, whatever the arm's pose, speed or load distribution. The gains change their meaning.
They no longer produce torque; they produce *acceleration*, and $M(q)$ converts it into torque. So
$k_p = \omega_n^2$ and $k_d = 2\zeta\omega_n$ directly, the same for a wrist and a shoulder. This is
**computed torque** control (also called inverse-dynamics control, or feedback linearisation: the feedback makes
a nonlinear arm obey a linear equation).
"""))

CELLS.append(src("control", "computed_torque"))

CELLS.append(md(r"""
A fast test on the two-link arm: both joints follow sine waves of different periods, and the arm starts 0.2 rad
(11.5°) away from the reference on both joints. Both controllers get "$k_p = 100$, $k_d = 20$", which for
computed torque means $\omega_n = 10$ rad/s and $\zeta = 1$. Because the error equation is now known exactly,
its solution can be drawn before running anything: from an offset $e_0$ with $\dot e_0 = 0$ (the arm starts with the reference's velocity),
$e(t) = e_0\,(1 + \omega_n t)\,e^{-\omega_n t}$.
"""))

CELLS.append(code(r"""
Q_MID, SWING, RATE = np.array([0.3, 0.8]), np.array([0.5, 0.7]), 2 * np.pi / np.array([1.6, 1.0])

def reference(t):
    '''Target angles, velocities and accelerations: each joint swings about Q_MID on its own sine wave.'''
    return Q_MID + SWING * np.sin(RATE * t), SWING * RATE * np.cos(RATE * t), -SWING * RATE**2 * np.sin(RATE * t)

def pd_gravity_tracker(kp, kd, model=ARM):
    def controller(t, q, qd):
        q_des, qd_des, _ = reference(t)
        return pd_torque(q, qd, q_des, qd_des, kp, kd) + arm2_gravity(q, model)
    return controller

def computed_torque_tracker(kp, kd, model=ARM):
    def controller(t, q, qd):
        bias = arm2_coriolis(q, qd, model) + arm2_gravity(q, model)
        return computed_torque(q, qd, *reference(t), kp, kd, arm2_mass_matrix(q, model), bias)
    return controller

def track(controller, offset=0.0, p_true=ARM, duration=2.5):
    '''Run a tracking controller on the two-link arm, starting `offset` rad behind the reference; adds the error.'''
    log = run_arm(controller, reference(0.0)[0] - offset, reference(0.0)[1], p_true=p_true, duration=duration)
    log["e"] = np.array([reference(t)[0] for t in log["t"]]) - log["q"]
    return log

def worst(log, after=0.0):
    '''Largest tracking error of either joint from time `after` on, in degrees.'''
    return np.rad2deg(np.abs(log["e"][log["t"] >= after]).max())

logs = {"PD + gravity": track(pd_gravity_tracker(100.0, 20.0), offset=0.2),
        "computed torque": track(computed_torque_tracker(100.0, 20.0), offset=0.2)}

fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
for ax, (name, log) in zip(axes, logs.items()):
    for j in range(2):
        ax.plot(log["t"], np.rad2deg(log["e"][:, j]), color=PALETTE[j], label=f"joint {j + 1}")
    finish(ax, f"Tracking error: {name}", "time (s)", "error (degrees)" if name.startswith("PD") else None)
    print(f"{name:16s}: largest error after the first second = {worst(log, after=1.0):6.2f}°,  largest torque = {np.abs(log['tau']).max():.0f} N m")
t = logs["computed torque"]["t"]
axes[1].plot(t, np.rad2deg(0.2 * (1 + 10 * t) * np.exp(-10 * t)), color=INK, ls=":", lw=1.5, label="predicted")
axes[1].legend()
plt.tight_layout(); plt.show()
"""))

CELLS.append(md(r"""
**What to notice**

* With PD and gravity compensation the initial offset decays, and then the error never goes away: it swings by
  more than ten degrees for as long as the arm moves, different on the two joints. It is the stretch of the
  spring under the inertial and Coriolis torques that the controller knows nothing about.
* With computed torque the two joints' errors lie on top of each other and on the dotted curve. Two joints with
  different inertias, coupled to each other, following different motions, behave like two identical unit masses.
  After the transient the error is a tenth of a degree. (It is not exactly zero because the controller runs in
  steps of 2 ms and holds its torque in between, while the arm keeps moving.)

### On the Panda, and a term the model forgot

For the Panda, MuJoCo supplies the model: `mj_mass_matrix` and `mj_bias` from Part 5 (the top-left 7 × 7 block and
the first 7 entries are the arm; the rest are the two fingers). The reference swings all seven joints at once
with a period of 1.5 s.
"""))

CELLS.append(code(r"""
PANDA_SWING = np.array([0.5, 0.4, 0.5, 0.6, 0.6, 0.6, 0.8])               # how far each joint swings from home (rad)

def panda_reference(t, period=1.5):
    w = 2 * np.pi / period
    return (PANDA_HOME + PANDA_SWING * 0.5 * (1 - np.cos(w * t)),           # starts at home, at rest
            PANDA_SWING * 0.5 * w * np.sin(w * t), PANDA_SWING * 0.5 * w**2 * np.cos(w * t))

def panda_pd_gravity(model, data, t):
    q_des, qd_des, _ = panda_reference(t)
    return mj_bias(model, data)[:7] + pd_torque(data.qpos[:7], data.qvel[:7], q_des, qd_des, KP, KD)

def panda_computed_torque(model, data, t):
    return computed_torque(data.qpos[:7], data.qvel[:7], *panda_reference(t), 100.0, 20.0,
                           mj_mass_matrix(model, data)[:7, :7], mj_bias(model, data)[:7])

def panda_computed_torque_damped(model, data, t):                           # the same, with joint damping added to the bias
    bias = mj_bias(model, data)[:7] + model.dof_damping[:7] * data.qvel[:7]   # dof_damping * qvel = -qfrc_passive here
    return computed_torque(data.qpos[:7], data.qvel[:7], *panda_reference(t), 100.0, 20.0,
                           mj_mass_matrix(model, data)[:7, :7], bias)

print("largest tracking error per joint over one period, 1.5 s (degrees)")
for name, controller in [("PD + gravity", panda_pd_gravity), ("computed torque", panda_computed_torque),
                         ("computed torque + damping", panda_computed_torque_damped)]:
    log = panda_run(controller, 1.5)
    error = np.array([panda_reference(t)[0] for t in log["t"]]) - log["q"]
    print(f"  {name:26s}", np.rad2deg(np.abs(error).max(axis=0)).round(2))
panda_reset()
PANDA_DATA.qvel[:7] = 1.0                                                   # every joint at 1 rad/s, to read the passive force
mujoco.mj_forward(PANDA, PANDA_DATA)
print("\njoint damping, model.dof_damping (N m s/rad):  ", PANDA.dof_damping[:7])
print("qfrc_passive with every joint at 1 rad/s (N m): ", PANDA_DATA.qfrc_passive[:7].round(3))
diag_home = np.diag(mj_mass_matrix(PANDA, PANDA_DATA))[:7]
print("armature, model.dof_armature (kg m^2):         ", PANDA.dof_armature[:7])
print("diagonal of the mass matrix at home (kg m^2):  ", diag_home.round(3))
print("the armature's share of that diagonal:         ", (PANDA.dof_armature[:7] / diag_home).round(2))
"""))

CELLS.append(md(r"""
**What to notice**

* Computed torque brings the four large joints from errors of a few degrees to well under one degree. On the
  three wrist joints (the last three numbers) it is *worse* than plain PD.
* The reason is in the printed rows below the table. The simulated Panda has viscous damping in every joint, a
  torque $-d\,\dot q$ that slows it down, as a real gearbox does. MuJoCo's equation of motion is
  $M\ddot q + \texttt{qfrc\_bias} = \texttt{qfrc\_passive} + \texttt{qfrc\_actuator}$ (plus constraint forces).
  The missing term is **joint damping, `model.dof_damping`, a passive force in `qfrc_passive`, not part of
  `qfrc_bias`/`mj_bias`; add `dof_damping * qvel` to the bias**. (`qfrc_passive` also holds joint springs and
  MuJoCo's own gravity compensation, where a model has them; this one has only the damping, as the row with
  every joint at 1 rad/s shows.) For a computed-torque controller that uses `mj_bias` alone, it is an unmodelled
  disturbance.
* Why the wrists? Computed torque multiplies the feedback by $M(q)$. A wrist joint has an inertia of little more
  than 0.1 kg·m², so its feedback is a soft spring of roughly $0.1 \times 100 = 10$ N·m per radian, and a damping
  torque of 1 N·m per rad/s stretches it by degrees. The PD controller's 100 N·m per radian shrugs the same
  torque off.
* That wrist inertia is mostly **armature** (about two thirds at joints 5 and 6, nearly all at joint 7: the last
  row): the inertia of the motor's rotor as the joint feels it through the gearbox, 0.1 kg·m² per joint in this
  model. Armature is *not* a missing term: `mj_fullM`, and so `mj_mass_matrix`, already includes it.
* Put the missing term into the bias (third row of the table) and all seven joints track to a few hundredths of
  a degree.

**Computed torque is exactly as good as the model it cancels with**, and where the model is wrong, its
well-proportioned feedback can be weaker than a crude stiff spring. Real arms have friction that is much harder
to model than this, which is one reason plain PD with gravity compensation remains so common.
"""))

# ------------------------------------------------------------------------------------------------------ 6.6
CELLS.append(md(r"""
## 6.6 What breaks it

Everything so far suggests a recipe: make the spring stiffer and the model better, and the error goes away.
Four facts about real hardware stand between that recipe and a real joint. We take the best controller we
have, computed torque on the two-link arm (a tenth of a degree of error in 6.5), and damage it in four ways.

Each kind of damage sits between the arm and the controller, so each is written as a wrapper around the
controller; the simulator does not change.
"""))

CELLS.append(code(r"""
def with_limit(controller, limit):
    '''The motors deliver at most `limit` N m.'''
    return lambda t, q, qd: saturate(controller(t, q, qd), limit)

def with_delay(controller, steps):
    '''The controller sees the measurements from `steps` time steps ago.'''
    seen = []
    def delayed(t, q, qd):
        seen.append((q, qd))
        return controller(t, *seen[max(0, len(seen) - 1 - steps)])
    return delayed

def with_encoder_noise(controller, sigma, dt=2e-3, seed=0):
    '''The controller sees angles with noise of standard deviation sigma, and velocities obtained by differencing them.'''
    rng, readings = np.random.default_rng(seed), []
    def noisy(t, q, qd):
        readings.append(q + sigma * rng.normal(size=q.shape))
        qd_read = (readings[-1] - readings[-2]) / dt if len(readings) > 1 else qd
        return controller(t, readings[-1], qd_read)
    return noisy

baseline = track(computed_torque_tracker(100.0, 20.0))
print(f"undamaged: largest error = {worst(baseline):.2f}°, largest torque = {np.abs(baseline['tau']).max(axis=0).round(1)} N m")
"""))

CELLS.append(md(r"""
### Torque limits

The reference needs up to about 42 N·m at the shoulder. Give the motors 35.
"""))

CELLS.append(code(r"""
limited = track(with_limit(computed_torque_tracker(100.0, 20.0), 35.0), duration=4.0)

fig, (left, right) = plt.subplots(1, 2, figsize=(10, 3.4))
left.plot(limited["t"], limited["tau"][:, 0], color=PALETTE[7])
left.axhline(35, color=MUTED, ls="--", lw=1)
finish(left, "Shoulder torque, limited to 35 N m", "time (s)", "torque (N m)", legend=False)
right.plot(limited["t"], np.rad2deg(limited["e"][:, 0]), color=PALETTE[0])
finish(right, "Shoulder tracking error", "time (s)", "error (degrees)", legend=False)
plt.tight_layout(); plt.show()

clipped = np.abs(limited["tau"][:, 0]) >= 35.0 - 1e-9
print(f"the shoulder motor is at its limit {100 * clipped.mean():.0f}% of the time; "
      f"largest shoulder error = {np.rad2deg(np.abs(limited['e'][:, 0]).max()):.0f}°")
"""))

CELLS.append(md(r"""
**What to notice.** The error is zero except in two bursts, and each burst starts where the torque reaches the
dashed line. While the torque sits there, the controller's requests no longer reach the arm: for that stretch
the loop is open, and the error grows as in 6.1, however large the gains. The second, longer stretch at the
limit costs far more than the first. When the reference eases off, the loop closes again and the error is
pulled back to zero. No gain fixes this. A saturated motor is a
planning problem: the reference asked for more than the arm can do, and the fix is a slower reference (Part 10
gives its paths a timing under speed and acceleration limits; timing them against torque limits is trajectory
optimisation).

### Delay

Measurements take time to arrive: the encoder is read, sent over a bus, the control law is evaluated, the
command travels back. Suppose that adds up to 20 ms (10 simulation steps), and try three stiffnesses, all
critically damped.
"""))

CELLS.append(code(r"""
fig, ax = plt.subplots(figsize=(8, 3.4))
for k, wn in enumerate([10.0, 20.0, 40.0]):
    log = track(with_delay(computed_torque_tracker(wn**2, 2 * wn), steps=10))
    survived = log["t"][-1] > 2.4
    ax.plot(log["t"], np.rad2deg(log["e"][:, 0]), color=PALETTE[k], label=rf"$\omega_n$ = {wn:g} rad/s")
    if survived:
        shoulder, elbow = np.rad2deg(np.abs(log["e"]).max(axis=0))
        qd_ref = np.array([reference(t)[1] for t in log["t"]])
        lead = -np.sum(log["e"] * qd_ref) / np.sum(qd_ref**2)        # least squares fit of  e = -lead * (reference velocity)
        print(f"natural frequency {wn:2.0f} rad/s (ω_n × delay = {wn * 0.02:.1f}): largest error {shoulder:.1f}° at the shoulder, "
              f"{elbow:.1f}° at the elbow; the arm runs {1000 * lead:.0f} ms ahead of the reference")
    else:
        print(f"natural frequency {wn:2.0f} rad/s (ω_n × delay = {wn * 0.02:.1f}): unstable, stopped at t = {log['t'][-1]:.2f} s")
ax.set_ylim(-25, 25)
finish(ax, "Shoulder tracking error with a 20 ms delay", "time (s)", "error (degrees)")
plt.show()
"""))

CELLS.append(md(r"""
**What to notice**

* The two moderate controllers are stable, and their error has grown from a tenth of a degree to several
  degrees (the plot shows the shoulder; the elbow, which moves faster, is worse). Their curves nearly coincide:
  quadrupling the stiffness no longer helps. The controller is steering the arm it *sees*, which is the arm of
  20 ms ago, onto the reference. So the real arm runs ahead of the reference, by the delay and a little more,
  as the fitted lead in each printed line says. This motion reaches 2 rad/s at the shoulder and 4 rad/s at the
  elbow, so a lead of a few hundredths of a second is an error of a few degrees, whatever the gains.
* The stiffest controller destroys itself: its error grows in swings until the simulation is stopped. A
  controller acting on old information pushes towards where the arm *was*. If the arm's own time scale
  $1/\omega_n$ is long compared with the delay, that is nearly the same place. If it is not, the push arrives
  when the arm is already on its way back, and adds to the swing where it should oppose it.

The rule of thumb: keep $\omega_n \times \text{delay}$ well below 1. Here it is 0.2, 0.4 and 0.8, and for a
critically damped loop like these the edge of stability is at about 0.6. **Delay, not
motor power, is what usually limits how stiff a controller can be**, and it is why control loops run at 1 kHz
on dedicated hardware.

### Sensor noise and the derivative term

A joint has an encoder, which measures angle. Velocity is usually *computed*, by differencing consecutive
readings: $\dot q \approx (q_k - q_{k-1})/\Delta t$. If each reading carries noise of standard deviation
$\sigma$, the difference of two carries $\sqrt 2\,\sigma$, and dividing by a small $\Delta t$ makes it large:

$$\sigma_{\dot q} = \frac{\sqrt 2\,\sigma}{\Delta t}.$$

Take $\sigma = 10^{-4}$ rad (six thousandths of a degree, a good encoder) and $\Delta t = 2$ ms.
"""))

CELLS.append(code(r"""
sigma, dt = 1e-4, 2e-3
noisy = track(with_encoder_noise(computed_torque_tracker(100.0, 20.0), sigma))
print(f"angle noise {sigma:g} rad  ->  velocity noise sqrt(2) sigma / dt = {np.sqrt(2) * sigma / dt:.3f} rad/s")

fig, ax = plt.subplots(figsize=(8, 3.4))
ax.plot(noisy["t"], noisy["tau"][:, 0], color=PALETTE[1], lw=0.8, label="with encoder noise")
ax.plot(baseline["t"], baseline["tau"][:, 0], color=INK, lw=1.5, label="without")
finish(ax, "Shoulder torque command", "time (s)", "torque (N m)")
plt.show()

jitter = lambda log: np.sqrt(np.mean(np.diff(log["tau"][:, 0])**2))
print(f"change of the shoulder torque from one step to the next (rms): {jitter(baseline):.2f} N m without noise, {jitter(noisy):.2f} N m with")
print(f"largest tracking error: {worst(baseline):.2f}° without noise, {worst(noisy):.2f}° with")
"""))

CELLS.append(md(r"""
**What to notice.** The arm hardly cares: its inertia averages the jitter away and the tracking error stays a
fraction of a degree. The motors care. The torque command now jumps by several newton-metres every 2 ms, which
on real hardware is heat, audible buzz, and wear on the gears. The noise enters through the derivative term:
$k_d$ multiplies the velocity noise, so every increase of $k_d$ (which a stiffer, still well-damped controller
needs) amplifies it, and so does every increase of the control rate, through the $\Delta t$ in the denominator.

The standard remedy is to low-pass filter the velocity, which averages over several readings and therefore
*delays* it. Noise and delay are traded against each other, and both push the same way: towards lower gains.

### Model error

Last, the model itself. Tell both tracking controllers that every link is 20% lighter than it is.
"""))

CELLS.append(code(r"""
LIGHT = Arm2Params(m1=0.8, m2=0.8, I1=0.8 / 12, I2=0.8 / 12)             # the model thinks the links weigh 0.8 kg

print("largest tracking error of either joint over the whole run (2.5 s, started on the reference)")
for name, make in [("PD + gravity", pd_gravity_tracker), ("computed torque", computed_torque_tracker)]:
    for kp, kd in [(100.0, 20.0), (400.0, 40.0)]:
        exact, wrong = track(make(kp, kd)), track(make(kp, kd, model=LIGHT))
        print(f"  {name:16s} kp = {kp:3.0f}, kd = {kd:2.0f}:   exact model {worst(exact):5.2f}°   model 20% too light {worst(wrong):5.2f}°")
"""))

CELLS.append(md(r"""
**What to notice**

* Computed torque loses its near-perfect tracking: with a 20% error in the model its error is measured in
  degrees, no longer in tenths. But nothing falls. Its feedback treats the part of the dynamics that the model
  got wrong as a disturbance and holds on, and it still makes about a third of the error of PD with gravity
  compensation at the same gains, because cancelling most of the dynamics leaves the spring much less to do.
* PD with gravity compensation hardly notices the wrong model. Gravity was a small part of what it was fighting
  on this fast motion; the inertial torques it never modelled are the large part.
* Raising the gains fourfold shrinks the error three- to fourfold, for both controllers and both models.

(The rows with $k_p = 100$ are the runs the video shows in its computed-torque act, with the same measure: the
largest error of either joint over the whole 2.5 s.)

That is the whole Part in one table: **feedforward from the model removes most of the error; feedback removes
most of the rest, and it is the part that does not need the model to be right.**
"""))

CELLS += quiz_cells("6.3",
    "A joint's velocity is computed by differencing consecutive encoder readings, and the encoder's noise is the "
    "same for every reading. An engineer raises the control rate from 500 Hz to 2 kHz and changes nothing else "
    "(same gains, no filter). What happens to the noise that the derivative term puts into the torque command?",
    ["About 4 times larger", "About 4 times smaller", "About 2 times larger", "It stays the same"], "A",
    "The velocity estimate is (q_k - q_(k-1)) / dt. The noise in the numerator does not depend on the rate, and "
    "dt went from 2 ms to 0.5 ms, so the velocity noise, and with it kd times that noise, grows fourfold. "
    "'4 times smaller' is the hope that more readings mean less noise. They do not reduce the noise in each "
    "difference; even averaging the four differences per 2 ms only brings it back to the 500 Hz level, and "
    "anything lower needs a longer filter window, which is delay. '2 times larger' is the square-root rule for adding independent noise, which does "
    "not apply to a division by dt. 'The same' is true of the proportional term, which uses the angle "
    "directly. A faster loop reduces delay, but it needs a velocity filter to go with it.", shuffle=1)

# ------------------------------------------------------------------------------------------------------ real robot
CELLS.append(md(r"""
## On a real robot

> **Loops inside loops.** A real joint runs a cascade. Innermost, the motor driver controls *current* (which is
> torque) at tens of kilohertz. Around it sits a joint loop at about 1 kHz, the PD or computed-torque law of this
> Part. Around that, something slower supplies targets: a trajectory generator, a planner, or a learned policy at
> 20 to 50 Hz. Research arms such as the real Panda accept torque commands at 1 kHz, and the robot itself
> compensates gravity and friction: the torque you send is added on top of that, so sending zero makes the arm
> float. The simulated Panda of this Part has no such layer, which is why we add `mj_bias` ourselves. Hobby servos and most industrial arms accept only position targets; the PD loop is inside,
> with gains you may not be able to change.
>
> **PD underneath.** On the arm, the planners and, later, the learned policies (Parts 16 to 19, through Part 4's
> inverse kinematics) only send this loop joint targets, and $\tau = k_p\,(q_\text{target} - q) - k_d\,\dot q$
> turns them into torque (on the Panda, at every 2 ms step of the simulator: 500 times a second). Part 14's walker
> in its PD mode and Part 21's humanoid work the same way; the cart-pole policies and the walkers that drive their
> motors directly have no such layer. The gains are part of the robot the policy experiences: too soft and it
> cannot hold a pose, too stiff and every small error in the policy's output becomes a jolt. Published results for
> legged robots and humanoids list $k_p$ and $k_d$ per joint next to the network architecture, for this reason.
>
> **Derivative on the measurement.** `PID` differentiates the error. If the target jumps, the error jumps, and
> its derivative is a spike (the "derivative kick"). Practical controllers use $-k_d\,\dot q$, the measured
> velocity alone, or feed the target's velocity in separately, as `pd_torque` does with `qd_des`.
>
> **Friction is the model error that never goes away.** Gears have static friction, which holds a joint still
> until the torque exceeds a threshold, and it varies with temperature, load and age. It is the main reason a
> gravity-compensated arm still shows small steady errors, and the main reason an integral term (with a clamp)
> survives in many joint controllers.
>
> **Tuning by hand.** With no model: set $k_i = k_d = 0$, raise $k_p$ until the joint responds briskly and begins
> to overshoot, add $k_d$ until the overshoot is gone, repeat until noise or buzzing appears, then back off. Add
> $k_i$ last, and only if a steady error remains. With a model, compute the gains from $\omega_n$ and $\zeta$ as
> in Exercise 6.1 and keep $\omega_n$ several times below one over the loop's delay.
>
> **Check the sign before the gain.** A feedback loop with the wrong sign is a spring that pushes away from the
> target, and it accelerates until something stops it. On hardware, test every new loop with tiny gains and low
> torque limits first.
"""))

# ------------------------------------------------------------------------------------------------------ takeaways
CELLS.append(md(r"""
## Takeaways

* **Open loop fails** because the model is never exact and nothing corrects the difference. Feedback measures
  the error and pushes against it.
* **P is a spring, D is a damper.** On an inertia $I$: $\omega_n = \sqrt{k_p/I}$ sets the speed,
  $\zeta = k_d/(2\sqrt{k_p I})$ sets the shape, and $\zeta = 1$ is the fastest response without overshoot.
  Both depend on the inertia, so a load changes the tuning.
* **A spring under a constant load sags** by load / $k_p$. Two fixes:

| | Integral term | Gravity compensation |
|---|---|---|
| What it does | accumulates error until the sag is gone | adds the model's $g(q)$ |
| Needs a model | no | yes |
| Cost | overshoot, slower settling, wind-up (clamp it) | as good as the model |

* **Computed torque** cancels $M$, $C$ and $g$ with the model, and every joint's error becomes a unit mass on
  a spring and damper: $\ddot e + k_d \dot e + k_p e = 0$. It is exactly as good as the model.
* **The model does the bulk, feedback does the rest.** Feedforward removes the error you can predict; feedback
  removes the error you cannot, and it is the only part that works when the model is wrong.
* **Stiffer is not free.** Torque limits open the loop, delay turns high gains unstable, and the derivative
  term amplifies sensor noise.

**Next: Part 7, task-space and impedance control.** Every spring in this Part was attached to a *joint*. But
the task is at the hand: reach this point, push with this force, give way when something is in the path. Part 7
attaches the spring to the hand, in Cartesian space, and uses the Jacobian of Part 4 to turn the force it
produces into joint torques.
"""))
