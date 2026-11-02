"""Part 5 · Dynamics and simulation.  From forces to motion: the pendulum, three integrators, the manipulator
equation of the two-link arm checked against MuJoCo, inverse dynamics, one simulator step and contact, the cart-pole."""
from common import md, code, src, video, quiz_cells, exercise_cells

PART = 5
CELLS = []

# ------------------------------------------------------------------------------------------------------ header
CELLS.append(md(r"""
---
# Part 5 · Dynamics and simulation

In notebook 1 a joint angle was something you could simply set: choose $q$, and forward kinematics told you where
the hand is. A real arm does not work like that. Its motors produce **torques**, the links have **mass**, and
what a torque gives you is not a position but an *acceleration*; the position follows later, after the
acceleration has been summed up twice over time. Command the same shoulder torque with the arm stretched out
and with the arm folded (the elbow held still), and it speeds up at very different rates. Switch the motors off and the arm falls.

**Dynamics** is the rule that connects forces to motion. It is the model inside every simulator, and for someone
coming from reinforcement learning it is the part of the environment that `env.step` hides: the transition
function, written out. Every controller in the rest of this notebook either uses this model directly or fights
against it. In the loop of Part 1 this Part works on the thing in the middle that every box leans on, the
**model of the robot**: notebook 1 gave it geometry, and this Part gives it mass and motion.

**What you build**

* The equation of motion of a pendulum, twice: from Newton's law and from Lagrange's energy method.
* Three **integrators** (explicit Euler, semi-implicit Euler, Runge-Kutta 4) that turn an equation of motion into
  a simulation, and a measurement of how wrong each one is.
* The **manipulator equation** $M(q)\,\ddot q + C(q,\dot q)\,\dot q + g(q) = \tau$ for a two-link arm, checked
  term by term against MuJoCo, and the Panda's 7 × 7 mass matrix rebuilt from its bodies.
* **Inverse dynamics**: the torques the motors must supply to hold a pose or follow a motion.
* One step of a physics engine carried out by hand, and what contact and friction add to it.
* The **cart-pole**, which the course then solves five ways on this Part's model: LQR balances it and iLQR swings
  it up (Part 8), and MPPI (Part 9), PPO (Part 14) and planning in a learned model (Part 20) swing it up too.

**Notation.** $q$ is the vector of joint angles (radians), $\dot q$ its rate of change (rad/s), $\ddot q$ the
joint accelerations (rad/s²), and $\tau$ the joint torques (N·m). SI units throughout; gravity is 9.81 m/s².
A **state** is everything needed to predict the future: for a mechanical system, positions *and* velocities.
"""))

CELLS.append(video(5))

# ------------------------------------------------------------------------------------------------------ 5.1
CELLS.append(md(r"""
## 5.1 The pendulum, from Newton and from Lagrange

The simplest robot is one link on one joint: a point mass $m$ on a massless rod of length $l$, turning about a
pivot. Its configuration is one angle $\theta$. **Convention for the pendulum: $\theta = 0$ is hanging straight
down, and positive $\theta$ is counter-clockwise**, so the mass sits at $(l\sin\theta,\ -l\cos\theta)$ in a
frame with x to the right and y up.

**Newton's way.** For rotation about a fixed pivot, $F = ma$ becomes
"moment of inertia × angular acceleration = sum of torques". The moment of inertia of a point mass at distance
$l$ is $m l^2$. Three torques act about the pivot:

* gravity: the weight $mg$ pulls straight down, at a horizontal distance $l\sin\theta$ from the pivot, and it
  always turns the pendulum back towards hanging: $-m g\,l \sin\theta$;
* friction in the bearing, modelled as proportional to the speed: $-b\,\dot\theta$;
* a motor at the pivot: $u$.

$$m l^2\,\ddot\theta \;=\; u \;-\; b\,\dot\theta \;-\; m g\,l \sin\theta .$$

**Lagrange's way.** Newton's method needs every force, including the ones that do no work (the tension in the
rod, and for an arm the forces that hold each joint together). Lagrange's method needs only two scalars, the
kinetic energy $T$ and the potential energy $V$, written in the coordinates you care about:

$$T = \tfrac12\, m\,(l\dot\theta)^2, \qquad V = m g\,l\,(1 - \cos\theta), \qquad L = T - V .$$

($V$ is the weight times the height of the mass above its lowest point.) The recipe: for every coordinate
$q_i$,

$$\frac{d}{dt}\frac{\partial L}{\partial \dot q_i} - \frac{\partial L}{\partial q_i} = \text{(the force or torque applied along } q_i).$$

Here $\partial L/\partial\dot\theta = m l^2\dot\theta$, whose time derivative is $m l^2\ddot\theta$, and
$\partial L/\partial\theta = -m g\,l\sin\theta$. Put the applied torque $u - b\dot\theta$ on the right and the
same equation appears. For one link the two routes are equally short. For two links Newton's route needs the
reaction forces at the elbow, and Lagrange's does not; that is why 5.3 uses Lagrange.

**As a state-space model.** The equation is second order: it gives $\ddot\theta$. Stack the angle and its rate
into a state $x = [\theta,\ \omega]$ with $\omega = \dot\theta$, and it becomes a first-order system
$\dot x = f(x, u)$: the rate of change of the state, as a function of the state and the input. This is the
continuous-time version of the transition function of an MDP, and every model in this notebook has this shape.
"""))

CELLS.append(src("dynamics", "PendulumParams", "pendulum_dynamics", "pendulum_energy"))

CELLS.append(code(r"""
pend = PendulumParams()                                  # 1 kg on a 1 m rod, no friction
for name, x in [("hanging at rest", [0.0, 0.0]), ("horizontal, at rest", [np.pi / 2, 0.0]),
                ("upright, at rest", [np.pi, 0.0]), ("hanging, moving at 2 rad/s", [0.0, 2.0])]:
    d_theta, d_omega = pendulum_dynamics(np.array(x), 0.0, pend).round(3) + 0.0
    print(f"{name:28s} x = [{x[0]:.2f}, {x[1]:.2f}]  ->  x_dot = [{d_theta:.2f}, {d_omega:.2f}]"
          f"     energy = {pendulum_energy(np.array(x), pend):.2f} J")
"""))

CELLS.append(md(r"""
The first number of $\dot x$ is the velocity (copied from the state), the second the angular acceleration. At
rest and horizontal the acceleration is $-g/l$: gravity turns the pendulum back towards $\theta = 0$. Hanging
*and* upright both give $\dot x = 0$: both are equilibria. They differ in what happens next to them, and a
picture shows it.

Draw the state as a point in the plane (angle across, angular velocity up) and $f(x, 0)$ as an arrow at that
point: where the state is heading. This is a **phase portrait**. With no friction and no motor the energy
$T + V$ never changes, so the state must travel along a curve of constant energy; the cell draws those curves
from `pendulum_energy` and the arrows from `pendulum_dynamics`. Nothing has been simulated yet.
"""))

CELLS.append(code(r"""
theta_grid, omega_grid = np.meshgrid(np.linspace(-2 * np.pi, 2 * np.pi, 241), np.linspace(-9, 9, 181))
energy = pendulum_energy([theta_grid, omega_grid], pend)
E_top = pendulum_energy([np.pi, 0.0], pend)              # the energy of standing still, upright

fig, ax = plt.subplots(figsize=(9, 4.4))
ax.contour(theta_grid, omega_grid, energy, levels=E_top * np.array([0.05, 0.25, 0.5, 0.75, 1.5, 2.0]), colors=MUTED,
           linewidths=1)
ax.contour(theta_grid, omega_grid, energy, levels=[E_top], colors=PALETTE[1], linewidths=2)
gt, go = np.meshgrid(np.linspace(-2 * np.pi, 2 * np.pi, 25), np.linspace(-8, 8, 13))
d_theta, d_omega = pendulum_dynamics([gt, go], 0.0, pend)
ax.quiver(gt, go, d_theta, d_omega, color=PALETTE[0], alpha=0.6, width=0.0022)
ax.plot([-2 * np.pi, 0, 2 * np.pi], [0, 0, 0], "o", color=PALETTE[2], label="hanging (stable)")
ax.plot([-np.pi, np.pi], [0, 0], "o", color=PALETTE[7], label="upright (unstable)")
ax.plot([], [], color=PALETTE[1], label="energy of the upright pose")
ax.set_xticks(np.pi * np.arange(-2, 3), ["-2π", "-π", "0", "π", "2π"])
finish(ax, "Phase portrait of the frictionless pendulum: curves of constant energy, arrows f(x, 0)",
       "angle θ (rad)", "angular velocity ω (rad/s)", legend=False)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncols=3)
plt.show()
"""))

CELLS.append(md(r"""
**What to notice**

* Around the green points the curves are closed loops: the pendulum swings back and forth, and the arrows run
  clockwise round the loop (moving at positive $\omega$ increases $\theta$, then gravity slows it down).
* Above and below the orange curve the curves never close: the pendulum has enough energy to go over the top and
  keeps rotating in one direction.
* The orange curve separates the two kinds of motion. It passes through the red points, the upright pose. Arrows
  near a red point lead away from it along one diagonal: the smallest push and the state leaves. A green point is
  an equilibrium you get for free; a red one has to be *held* by feedback. Balancing there is the subject of
  Part 8.
* Every arrow is tangent to the energy curve through its base: $f$ never points across a level curve, because
  energy is conserved. Hold on to that; the next section breaks it.
"""))

# ------------------------------------------------------------------------------------------------------ 5.2
CELLS.append(md(r"""
## 5.2 Simulation is integration

The model gives the arrow $\dot x = f(x, u)$ at any state. A simulation needs the state itself at later times,
$x(t)$. Following the arrows in small steps of length $\Delta t$ is **numerical integration**, and the rule
that takes one step is an **integrator**.

**Explicit Euler** is the obvious rule: assume the arrow does not change during the step.

$$x_{k+1} = x_k + \Delta t\, f(x_k, u_k).$$

**Semi-implicit Euler** changes one detail. Split the state into position $q$ and velocity $v$. Update the
velocity first, then move the position with the *new* velocity:

$$v_{k+1} = v_k + \Delta t\;\ddot q(q_k, v_k, u_k), \qquad q_{k+1} = q_k + \Delta t\; v_{k+1}.$$

It costs exactly the same as explicit Euler: one evaluation of the model per step.
"""))

CELLS.append(src("dynamics", "euler_step", "semi_implicit_euler_step"))

CELLS.append(md(r"""
**Runge-Kutta 4** spends four evaluations of $f$ per step to look at how the arrow changes *during* the step.
With the input $u$ held constant over the step:

$$\begin{aligned}
k_1 &= f(x_k,\ u) && \text{the slope at the start}\\
k_2 &= f\big(x_k + \tfrac{\Delta t}{2}\,k_1,\ u\big) && \text{the slope at the midpoint, reached by following } k_1\\
k_3 &= f\big(x_k + \tfrac{\Delta t}{2}\,k_2,\ u\big) && \text{the slope at the midpoint again, reached by following } k_2\\
k_4 &= f\big(x_k + \Delta t\,k_3,\ u\big) && \text{the slope at the end, reached by following } k_3\\[4pt]
x_{k+1} &= x_k + \tfrac{\Delta t}{6}\,\big(k_1 + 2k_2 + 2k_3 + k_4\big).
\end{aligned}$$

The weights 1, 2, 2, 1 are Simpson's rule for the average slope over the step. You implement this one.
"""))

CELLS += exercise_cells("5.1",
    r"""
### Exercise 5.1 · One Runge-Kutta step

Implement `my_rk4_step(f, x, u, dt)` from the five lines above. `f(x, u)` returns the state derivative as an
array of the same shape as `x`; `u` is passed through to `f` unchanged in all four evaluations.
""",
    r"""
def my_rk4_step(f, x, u, dt):
    k1 = f(x, u)
    # YOUR CODE HERE: k2, k3, k4, then the weighted sum
    raise NotImplementedError
""",
    r"""
def _tests(fn):
    growth = lambda x, u: u * x                                   # x_dot = u x: every stage is easy to do by hand
    h, x0 = 0.5, np.array([2.0])
    got = fn(growth, x0.copy(), 1.0, h)
    assert got is not None, "return the next state"
    got = np.asarray(got, dtype=float)
    assert got.shape == (1,), f"return an array shaped like x, got shape {got.shape}"
    # by hand for x_dot = x, x = 2, h = 0.5: k1 = 2, k2 = 2 + 0.25*2 = 2.5, k3 = 2 + 0.25*2.5 = 2.625,
    # k4 = 2 + 0.5*2.625 = 3.3125; x_next = 2 + (0.5/6) * (2 + 5 + 5.25 + 3.3125) = 3.296875
    assert not np.allclose(got, 3.0), "that is one Euler step, x + dt * k1: use all four slopes"
    assert not np.allclose(got, 3.25), (
        "that equals the midpoint rule, x + dt * k2. Either k3 and k4 are missing from the sum, or they are not built "
        "on the stage before them: k3 is evaluated at x + dt/2 * k2, and k4 at x + dt * k3")
    assert not np.allclose(got, 2 + 0.5 / 6 * (2 + 5 + 5 + 3.25)), (
        "k3 must be evaluated at x + dt/2 * k2 (and k4 at x + dt * k3): each stage follows the slope found just before it")
    assert not np.allclose(got, 2 + 0.5 / 4 * (2 + 2.5 + 2.625 + 3.3125)), (
        "the four slopes are right, but they are averaged with equal weights: the weights are 1, 2, 2, 1, divided by 6")
    assert not np.allclose(got, 2 + 0.5 / 6 * (2 + 2 * 3 + 2 * 3.5 + 3.75)), (
        "k2 and k3 are evaluated a full step ahead: the two middle stages use dt / 2")
    assert not np.allclose(got, 2 + 0.5 / 6 * 2), (
        "only k1 saw the input: pass u to f in every one of the four evaluations (here f(x, u) = u x, and k2, k3 "
        "and k4 came out as zero)")
    assert np.allclose(got, 3.296875), f"x_dot = x from x = 2 with dt = 0.5: expected 3.296875, got {got[0]:.6f}"
    assert np.allclose(fn(growth, x0.copy(), -3.0, 0.1), 2 * (1 - 0.3 + 0.045 - 0.0045 + 0.0003375)), (
        "the result is wrong when u changes: pass u to f in every one of the four evaluations")

    spin = lambda x, u: np.array([x[1], -x[0]])                   # a point going round the unit circle
    x, exact = np.array([1.0, 0.0]), np.array([np.cos(1.0), -np.sin(1.0)])
    errors = []
    for n in (10, 20):
        x = np.array([1.0, 0.0])
        for _ in range(n):
            x = np.asarray(fn(spin, x, 0.0, 1.0 / n), dtype=float)
        assert x.shape == (2,), f"with a two-dimensional state, return shape (2,), got {x.shape}"
        errors.append(np.linalg.norm(x - exact))
    assert errors[0] < 1e-5, f"ten steps round a circle should be accurate to 1e-5, the error is {errors[0]:.1e}"
    assert 12 < errors[0] / errors[1] < 20, (
        f"halving dt should divide the error by about 16 (fourth order); here it divides it by {errors[0] / errors[1]:.1f}")
""",
    r"""
def my_rk4_step(f, x, u, dt):
    k1 = f(x, u)
    k2 = f(x + dt / 2 * k1, u)
    k3 = f(x + dt / 2 * k2, u)
    k4 = f(x + dt * k3, u)
    return x + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
""", "my_rk4_step")

CELLS.append(md(r"""
The package's version, which the rest of the notebook uses:
"""))

CELLS.append(src("dynamics", "rk4_step"))

CELLS.append(md(r"""
Now the experiment. Release the frictionless pendulum from 1 radian (57°) at rest and simulate 10 seconds with
each integrator, all with the same step $\Delta t = 0.02$ s. The true motion is a closed loop in the phase plane,
at constant energy.
"""))

CELLS.append(code(r"""
def pendulum_accel(q, v, u):                              # the acceleration alone, as semi_implicit_euler_step wants it
    return pendulum_dynamics(np.array([q, v]), u, pend)[1]

def simulate_pendulum(method, x0, dt, steps):
    '''(steps + 1, 2) states of the unforced pendulum from x0, with "euler", "semi-implicit" or "rk4".'''
    f = lambda x, u: pendulum_dynamics(x, u, pend)
    xs = [np.array(x0, dtype=float)]
    for _ in range(steps):
        x = xs[-1]
        if method == "euler":
            xs.append(euler_step(f, x, 0.0, dt))
        elif method == "rk4":
            xs.append(rk4_step(f, x, 0.0, dt))
        else:
            xs.append(np.array(semi_implicit_euler_step(pendulum_accel, x[0], x[1], 0.0, dt)))
    return np.array(xs)

x0, dt, seconds = [1.0, 0.0], 0.02, 10.0
METHODS = ["euler", "semi-implicit", "rk4"]
runs = {m: simulate_pendulum(m, x0, dt, int(seconds / dt)) for m in METHODS}
t = dt * np.arange(int(seconds / dt) + 1)

fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4))
for m in METHODS:
    left.plot(*runs[m].T, label=m, lw=1.4)
    right.plot(t, pendulum_energy(runs[m].T, pend), label=m)
left.plot(*x0, "o", color=INK2)
finish(left, "Phase plane: the true path is one closed loop", "angle θ (rad)", "angular velocity ω (rad/s)")
finish(right, "Energy along each simulation", "time (s)", "energy (J)")
plt.tight_layout(); plt.show()

E0 = pendulum_energy(np.array(x0), pend)
print(f"energy at the start: {E0:.3f} J")
for m in METHODS:
    E = pendulum_energy(runs[m].T, pend)
    print(f"{m:14s} energy after {seconds:.0f} s: {E[-1]:7.3f} J    largest deviation on the way: {np.abs(E - E0).max():.2e} J")
"""))

CELLS.append(md(r"""
**What to notice**

* **Explicit Euler spirals outwards.** Its energy grows at every step, and after 10 simulated seconds the
  pendulum has several times the energy it started with (first and second printed lines). Nothing pushed it.
  The reason is in the phase portrait of 5.1: each Euler step moves along the *tangent* to the energy curve, and a
  straight tangent to a closed convex curve lands outside it. Every step lands on a slightly higher curve and
  the errors never cancel.
* **Semi-implicit Euler stays on a closed loop.** Its energy is not exactly constant (the printed deviation is
  about a tenth of a joule), but it wobbles around the true value and does not drift. Using the new velocity for
  the position update makes the step *symplectic*: it preserves phase-plane area exactly, and as a consequence it
  keeps very nearly constant a slightly different energy function, one that lies close to the real one.
* **RK4** is on top of the true loop; its largest energy error (third line) is about a hundred thousand times
  smaller than that of semi-implicit Euler.

Energy tells you whether a simulation is *plausible*. Whether it is *accurate* is a separate question: is the
state at time $t$ where it should be? Measure it: simulate 2 seconds with each method for a range of step sizes
and compare the final state with a reference computed with a very small step.
"""))

CELLS.append(code(r"""
seconds = 2.0
x_reference = simulate_pendulum("rk4", x0, 1e-4, int(seconds / 1e-4))[-1]
step_sizes = np.array([0.1, 0.05, 0.02, 0.01, 0.005, 0.002, 0.001])
errors = {m: np.array([np.linalg.norm(simulate_pendulum(m, x0, h, int(round(seconds / h)))[-1] - x_reference)
                       for h in step_sizes]) for m in METHODS}

fig, ax = plt.subplots(figsize=(7, 4))
for m in METHODS:
    ax.loglog(step_sizes, errors[m], "o-", label=m)
finish(ax, "Error of the state after 2 s", "step size Δt (s)", "distance from the reference state")
plt.show()

for m in METHODS:
    slope = np.polyfit(np.log(step_sizes), np.log(errors[m]), 1)[0]
    print(f"{m:14s} error at Δt = 0.01: {errors[m][3]:.1e}    slope on the log-log plot: {slope:.2f}")
"""))

CELLS.append(md(r"""
**What to notice**

* On log-log axes each method is a straight line, and its slope is its **order**: the error behaves like
  $\Delta t^{\,\text{order}}$. Both Euler variants have slope about 1: halve the step, halve the error. RK4 has
  slope about 4: halve the step and the error drops sixteen-fold.
* Semi-implicit Euler is first order like explicit Euler, yet its line sits far below (compare the two printed
  errors at $\Delta t = 0.01$). Its loop is the right shape; what it gets slightly wrong is how fast it goes round.
* RK4 needs four model evaluations per step, so RK4 at $\Delta t = 0.02$ costs the same as either Euler method
  at $\Delta t = 0.005$. Read the two off the plot: an error of about $10^{-6}$ against about $10^{-1}$ for
  explicit Euler.

So why does MuJoCo use semi-implicit Euler by default? Because robots touch things. A contact switches forces
on and off within one step, which breaks the smoothness that RK4's accuracy relies on, and it forces small steps
anyway (5.6). With small steps, a cheap method whose energy does not drift is the right trade. For smooth systems
without contact (the arm and the cart-pole of this Part, the models used for planning in Parts 8 and 9) RK4 is
the usual choice.
"""))

CELLS += quiz_cells("5.1",
    "A frictionless pendulum is simulated with explicit Euler for 10 seconds and finishes with 4 J more energy than "
    "it started with. You halve the step size (and take twice as many steps) to simulate the same 10 seconds. "
    "Roughly what energy gain do you expect now?",
    ["About 2 J: it still gains at every step, but each step gains a quarter as much and there are twice as many",
     "About 0.25 J: Euler is a first-order method, so halving the step divides the gain per step by sixteen",
     "About 4 J: each step gains half as much as before, and there are twice as many steps, so nothing changes",
     "About 0 J: below a critical step size the explicit Euler method becomes stable and stops gaining energy"], "A",
    "One Euler step overshoots the energy curve by an amount proportional to dt squared (the gap between a curve and "
    "its tangent). Halving dt makes each step's gain four times smaller, and twice as many steps are needed: the "
    "total halves. That is what first order means, and it matches the slope of 1 in the plot. A factor of "
    "sixteen per halving belongs to RK4, a fourth-order method. 'Nothing changes' would be right if the gain "
    "per step were proportional to dt. And there is no step size at which explicit Euler stops gaining energy on "
    "an undamped oscillator: a critical step size exists only when the system has damping. Try it: "
    "simulate_pendulum('euler', x0, 0.01, 1000).")

# ------------------------------------------------------------------------------------------------------ 5.3
CELLS.append(md(r"""
## 5.3 The manipulator equation

Add a second link and the pendulum becomes the planar two-link arm of Part 3, now with mass. The joint angles
are $q = [q_1, q_2]$ as in `fk_planar`: $q_1$ is the angle of link 1 from the x axis, $q_2$ the angle of link 2
*relative to link 1*, both counter-clockwise. The arm lives in a vertical plane and **gravity points along
$-y$**, so $q = [0, 0]$ is the arm stretched out horizontally and $q = [-\pi/2,\ 0]$ is hanging straight down.
Link $i$ has mass $m_i$, length $l_i$, its centre of mass at distance $l_{c,i}$ from its joint, and moment of
inertia $I_i$ about its centre of mass. A motor at each joint supplies a torque $\tau_i$.

**Lagrange's recipe, step by step.** Write $s_1 = \sin q_1$, $c_{12} = \cos(q_1 + q_2)$, and so on.

1. *Where are the centres of mass, and how fast do they move?*
   $r_1 = l_{c1}(c_1, s_1)$ and $r_2 = l_1 (c_1, s_1) + l_{c2}(c_{12}, s_{12})$. Differentiating,
   $|\dot r_1|^2 = l_{c1}^2\dot q_1^2$ and
   $|\dot r_2|^2 = l_1^2\dot q_1^2 + l_{c2}^2(\dot q_1 + \dot q_2)^2 + 2\,l_1 l_{c2}\,c_2\,\dot q_1(\dot q_1 + \dot q_2)$.
   Link 2 turns at the rate $\dot q_1 + \dot q_2$, because $q_2$ is measured from link 1.
2. *Kinetic energy:* each link contributes $\tfrac12 m |\dot r|^2$ (its centre of mass moving) plus
   $\tfrac12 I \omega^2$ (turning about its centre of mass). Collect the result by powers of the joint rates and
   it is a quadratic form,
   $$T = \tfrac12\,\dot q^\top M(q)\,\dot q,\qquad
   M(q) = \begin{pmatrix} I_1 + I_2 + m_1 l_{c1}^2 + m_2\,(l_1^2 + l_{c2}^2 + 2\,l_1 l_{c2}\,c_2) & I_2 + m_2\,(l_{c2}^2 + l_1 l_{c2}\,c_2)\\[2pt]
   I_2 + m_2\,(l_{c2}^2 + l_1 l_{c2}\,c_2) & I_2 + m_2\,l_{c2}^2 \end{pmatrix}.$$
3. *Potential energy:* weight times height of each centre of mass,
   $V = m_1 g\,l_{c1} s_1 + m_2 g\,(l_1 s_1 + l_{c2} s_{12})$.
4. *Apply $\frac{d}{dt}\frac{\partial L}{\partial \dot q} - \frac{\partial L}{\partial q} = \tau$* with
   $L = T - V$. The first term is $\frac{d}{dt}\big(M(q)\,\dot q\big) = M\ddot q + \dot M \dot q$. Everything that
   is left over and contains products of velocities is collected into one vector, written $C(q, \dot q)\,\dot q$;
   the derivative of $V$ is the gravity vector $g(q)$.

The result has the same three-part shape for every robot arm, and it is called the **manipulator equation**:

$$\underbrace{M(q)\,\ddot q}_{\text{inertia}} \;+\; \underbrace{C(q, \dot q)\,\dot q}_{\text{velocity products}} \;+\; \underbrace{g(q)}_{\text{gravity}} \;=\; \tau .$$

* $M(q)$ is the **mass matrix**: symmetric, positive definite, and dependent on the pose. It is the "$m$" of
  $F = ma$, promoted to a matrix.
* $C\dot q$ holds the **centrifugal** terms (proportional to a squared joint rate) and the **Coriolis** terms
  (proportional to a product of two different rates). For this arm, with $h = m_2 l_1 l_{c2} \sin q_2$:
  $C\dot q = \big[-h\,(2\dot q_1\dot q_2 + \dot q_2^2),\ \ h\,\dot q_1^2\big]$.
* $g(q) = \partial V/\partial q$ is the torque gravity demands at each joint:
  $g = \big[(m_1 l_{c1} + m_2 l_1)\,g\,c_1 + m_2 l_{c2}\,g\,c_{12},\ \ m_2 l_{c2}\,g\,c_{12}\big]$.

The pendulum of 5.1 is the one-joint case: $M = ml^2$, no velocity products, $g(\theta) = mgl\sin\theta$.
(A sine there and cosines here only because the pendulum's angle is measured from hanging down and the arm's
from the horizontal x axis.)

Solving for the acceleration gives the **forward dynamics**, the function a simulator integrates:
$\ddot q = M(q)^{-1}\big(\tau - C\dot q - g\big)$.
"""))

CELLS.append(src("dynamics", "Arm2Params", "arm2_mass_matrix", "arm2_coriolis", "arm2_gravity",
                 "arm2_forward_dynamics", "arm2_energy"))

CELLS.append(md(r"""
The first thing to look at is the mass matrix. Its entries depend only on the elbow angle $q_2$ (the shoulder
angle turns the whole arm rigidly, which changes no distances inside it).
"""))

CELLS.append(code(r"""
arm = Arm2Params()                                       # two uniform rods, 1 kg and 1 m each
for name, q2 in [("stretched out, q2 = 0", 0.0), ("elbow at 90°", np.pi / 2), ("folded back, q2 = 180°", np.pi)]:
    print(f"{name}:\n{arm2_mass_matrix([0.0, q2], arm).round(3)}")

elbow = np.linspace(0, np.pi, 181)
Ms = np.array([arm2_mass_matrix([0.0, q2], arm) for q2 in elbow])
fig, ax = plt.subplots(figsize=(7.5, 4))
ax.plot(np.rad2deg(elbow), Ms[:, 0, 0], label="M₁₁: what the shoulder motor has to turn")
ax.plot(np.rad2deg(elbow), Ms[:, 0, 1], label="M₁₂ = M₂₁: the coupling between the joints")
ax.plot(np.rad2deg(elbow), Ms[:, 1, 1], label="M₂₂: what the elbow motor has to turn")
ax.axhline(0, color=MUTED, lw=1)
ax.set_xticks(np.arange(0, 181, 30))
finish(ax, "The entries of the mass matrix as the elbow folds", "elbow angle q₂ (degrees)", "kg·m²")
plt.show()

q2_zero = np.rad2deg(elbow[np.argmin(np.abs(Ms[:, 0, 1]))])
print(f"M11 stretched / M11 folded = {Ms[0, 0, 0] / Ms[-1, 0, 0]:.1f}      M12 crosses zero at q2 = {q2_zero:.0f}°")

print("\nshoulder acceleration (rad/s²) from 1 N·m at the shoulder:")
for name, q2 in [("stretched out", 0.0), ("folded back", np.pi)]:
    M = arm2_mass_matrix([0.0, q2], arm)
    free = np.linalg.solve(M, [1.0, 0.0])
    print(f"  {name:<13}  elbow held stiff, 1 / M11: {1 / M[0, 0]:.3f}      elbow free, first entry of M⁻¹ [1, 0]: "
          f"{free[0]:.3f}  (the elbow then accelerates at {free[1]:+.3f})")
"""))

CELLS.append(md(r"""
**What to notice**

* **$M_{11}$ is the inertia the shoulder motor feels** when the elbow does not bend: the moment of inertia of the
  whole arm about the shoulder. Stretched out, the mass of link 2 is far from the shoulder; folded back, it is
  close. The printed ratio says that, with the elbow held stiff, the same torque accelerates the shoulder four
  times faster when the arm is folded. A controller with fixed gains is tuned for one of these arms and has to
  drive both (Part 6).
* **"Held stiff" matters.** The last two printed lines compare two cases. With the elbow held (by a brake, or
  by a motor that keeps $\ddot q_2 = 0$) the shoulder's acceleration is $\tau_1 / M_{11}$, and it differs four-fold
  between the poses. With the elbow left free to swing, the acceleration is the first entry of $M^{-1}\tau$, the
  coupling takes part, and for this arm the two poses give the *same* number: the free forearm pivots at the
  elbow instead of being dragged along, so the shoulder feels less of it (the printed elbow accelerations differ in
  sign between the poses, so what the forearm does depends on the pose, but what the shoulder feels does not). A single entry of $M$ tells you about one joint only when the others are held.
* **$M_{22}$ is constant**: seen from the elbow, link 2 is the same rod whatever the pose.
* **$M_{12}$ is the coupling.** Read the first row of $M\ddot q = \tau$: the shoulder torque is
  $M_{11}\ddot q_1 + M_{12}\ddot q_2$, so *accelerating the elbow demands torque at the shoulder* even when the
  shoulder is not supposed to move. The coupling is largest with the arm stretched out, shrinks as the elbow
  folds, passes through zero at the printed angle and changes sign beyond it.
"""))

CELLS += quiz_cells("5.2",
    "The two-link arm floats in zero gravity, at rest, with the elbow at 90°, where M = [[1.67, 0.33], [0.33, 0.33]]. "
    "The elbow motor applies a positive (counter-clockwise) torque and the shoulder motor applies none. "
    "What does the shoulder joint do at that instant?",
    ["It accelerates clockwise, opposite to the elbow: with no torque at the shoulder, the elbow motor pushes the "
     "links apart",
     "It stays still: no torque acts at the shoulder, and joint 1 can only be accelerated by its own motor",
     "It accelerates counter-clockwise together with the elbow, dragged along through the positive coupling",
     "It stays still until the elbow has picked up speed, and then the centrifugal term starts to turn it"], "A",
    "Solve M q_ddot = [0, tau2]. The first row says 1.67 a1 + 0.33 a2 = 0, so a1 = -0.2 a2: the shoulder swings back "
    "as the elbow swings forward. This is the reaction you feel when you throw your forearm forward and your upper "
    "arm kicks back: with no outside torque, the elbow motor pushes the two links apart. "
    "'Stays still' would be right if M12 were zero (near q2 = 132° for this arm). 'Together with the elbow' "
    "is what happens beyond that angle, where the coupling is negative. The velocity-product terms are zero at "
    "rest, but the coupling through M acts at once. Check: np.linalg.solve(arm2_mass_matrix([0, np.pi/2], arm), [0, 1]).")

CELLS.append(md(r"""
Now simulate it. Wrap the forward dynamics as a state-space model, with state $x = [q_1, q_2, \dot q_1, \dot q_2]$,
and release the arm from the horizontal pose with the motors off. A two-link arm falling under gravity is a
double pendulum.
"""))

CELLS.append(code(r"""
def arm_derivative(x, tau):
    '''x_dot for the two-link arm; x = [q1, q2, q1_dot, q2_dot], tau = the two joint torques.'''
    return np.concatenate([x[2:], arm2_forward_dynamics(x[:2], x[2:], tau, arm)])

dt, seconds = 0.002, 4.0
xs = [np.zeros(4)]                                       # stretched out horizontally, at rest
for _ in range(int(seconds / dt)):
    xs.append(rk4_step(arm_derivative, xs[-1], np.zeros(2), dt))
xs = np.array(xs)
energies = np.array([arm2_energy(x[:2], x[2:], arm) for x in xs])
print(f"energy at the start {energies[0]:.6f} J, largest deviation during the fall {np.abs(energies - energies[0]).max():.1e} J")
print(f"fastest joint rates reached: {np.abs(xs[:, 2:]).max(axis=0).round(1)} rad/s")

lengths = [arm.l1, arm.l2]
fig, ax = plt.subplots(figsize=(4.8, 4.0))
ax.set(xlim=(-2.2, 2.2), ylim=(-2.3, 1.4), aspect="equal", xticks=[], yticks=[])
ax.set_title("A two-link arm released with its motors off")
trail, = ax.plot([], [], color=PALETTE[3], lw=1)
links, = ax.plot([], [], "o-", color=PALETTE[0], lw=5, markersize=7, markerfacecolor="white")
frames = []
for k in range(0, len(xs), 34):                          # every 34th step: 15 frames per simulated second
    points = fk_planar(xs[k, :2], lengths)
    links.set_data(*points.T)
    tips = np.array([fk_planar(x[:2], lengths)[-1] for x in xs[max(0, k - 400):k + 1:10]])
    trail.set_data(*tips.T)
    frames.append(fig_to_frame(fig))
plt.close(fig)
show_video(frames, fps=15, width=480)
"""))

CELLS.append(md(r"""
**What to notice.** The motion never repeats: the elbow whips round whenever the shoulder slows down, and energy
moves between the two links through the coupling and velocity-product terms. That it is *right* is harder to see
than that it is lively, so the cell prints a check: with no motors and no friction the total energy must stay
constant, and it does, to the printed deviation. An error in any one of $M$, $C$ or $g$ would show up there. The
next section checks the three terms one at a time against an independent implementation.
"""))

# ------------------------------------------------------------------------------------------------------ 5.4
CELLS.append(md(r"""
## 5.4 Checking the equations against MuJoCo

MuJoCo is the physics engine used for every 3-D robot in this course. It never sees a formula like the ones
above. It is given a description of the bodies (masses, inertias, how the joints connect them) and computes $M$
and the other terms numerically, with recursive algorithms that work for any tree of bodies. If its numbers
agree with our hand-derived ones for the same arm, both are very probably right.

`load_arm2(arm)` builds a MuJoCo model of the two-link arm from the same parameters. In MuJoCo,

* `model` holds what never changes (masses, geometry, options), and `data` holds the state and everything
  computed from it: `data.qpos` is $q$, `data.qvel` is $\dot q$, `data.ctrl` the motor commands;
* `mujoco.mj_forward(model, data)` computes everything that follows from the current state, without advancing time;
* the **bias force** `data.qfrc_bias` is MuJoCo's name for $C(q,\dot q)\,\dot q + g(q)$, all the terms that do
  not multiply an acceleration.
"""))

CELLS.append(src("dynamics", "mj_mass_matrix", "mj_bias"))

CELLS.append(code(r"""
from r101.robots import load_arm2, load_panda

model, data = load_arm2(arm)
rng = np.random.default_rng(0)
worst_M = worst_bias = 0.0
for _ in range(100):                                     # a hundred random states
    q, qd = rng.uniform(-np.pi, np.pi, 2), rng.uniform(-3, 3, 2)
    data.qpos[:], data.qvel[:] = q, qd
    mujoco.mj_forward(model, data)
    worst_M = max(worst_M, np.abs(mj_mass_matrix(model, data) - arm2_mass_matrix(q, arm)).max())
    worst_bias = max(worst_bias, np.abs(mj_bias(model, data) - (arm2_coriolis(q, qd, arm) + arm2_gravity(q, arm))).max())

print("the last state:  q =", q.round(2), "  q_dot =", qd.round(2))
print("  M from MuJoCo:\n", mj_mass_matrix(model, data).round(4))
print("  M from our formula:\n", arm2_mass_matrix(q, arm).round(4))
print("  bias from MuJoCo:   ", mj_bias(model, data).round(4))
print("  C q_dot + g, ours:  ", (arm2_coriolis(q, qd, arm) + arm2_gravity(q, arm)).round(4))
print(f"largest difference over 100 states:  M {worst_M:.1e},  bias {worst_bias:.1e}")
"""))

CELLS.append(md(r"""
The two agree to rounding error at every state. The same check on the motion itself: let MuJoCo simulate the
fall of 5.3 (its model of this arm is set to use RK4 with a 1 ms step) and compare with our own simulation.
"""))

CELLS.append(code(r"""
model, data = load_arm2(arm)                             # a fresh arm at q = 0, q_dot = 0: stretched out, at rest
steps_per_ms = round(model.opt.timestep / 1e-3)
x, gap = np.zeros(4), []
for k in range(4000):
    mujoco.mj_step(model, data)                          # MuJoCo advances 1 ms
    x = rk4_step(arm_derivative, x, np.zeros(2), model.opt.timestep)      # so do we
    gap.append(np.abs(data.qpos - x[:2]).max())
for seconds in (1, 2, 4):
    print(f"after {seconds} s the two simulations differ by at most {max(gap[:1000 * seconds]):.1e} rad")
"""))

CELLS.append(md(r"""
**What to notice.** Two independent programs, one from a page of algebra and one from a general algorithm, give
the same trajectory to about fourteen digits. The difference grows with time (compare the three printed values):
the double pendulum is chaotic, so even rounding errors are amplified as it goes, but after four seconds of
tumbling they are still at the level of rounding. From here on the course trusts MuJoCo for arms that are too
large to derive by hand.

### The same structure on a real arm

The Panda has seven joints, so its mass matrix is 7 × 7, and nobody writes it out by hand. But step 2 of the
recipe in 5.3 still says what it is: the kinetic energy of all the bodies, written as $\tfrac12\dot q^\top M \dot q$.
The velocity of a body's centre of mass is $J_v(q)\,\dot q$ and its angular velocity is $J_\omega(q)\,\dot q$,
with the Jacobians of Part 4, so

$$M(q) \;=\; \sum_{\text{bodies } b} \Big( m_b\,J_{v,b}^\top J_{v,b} \;+\; J_{\omega,b}^\top\, I_b\, J_{\omega,b} \Big) \;+\; \text{(rotor inertias on the diagonal)}.$$

The cell builds $M$ from that sum, using MuJoCo only for the Jacobians and the bodies' masses and inertias, and
compares it with the matrix MuJoCo computes with its own algorithm.
"""))

CELLS.append(code(r"""
def mass_matrix_from_bodies(model, data):
    '''M(q) as the sum over bodies of m JvᵀJv + Jwᵀ I Jw, plus the rotor inertias (armature) on the diagonal.'''
    M = np.diag(model.dof_armature).astype(float)
    Jv, Jw = np.zeros((3, model.nv)), np.zeros((3, model.nv))
    for b in range(1, model.nbody):                                  # body 0 is the world
        mujoco.mj_jacBodyCom(model, data, Jv, Jw, b)                 # Jacobians of this body's centre of mass, world axes
        R = data.ximat[b].reshape(3, 3)                              # orientation of the body's principal axes
        I_world = R @ np.diag(model.body_inertia[b]) @ R.T           # its inertia tensor in world axes
        M += model.body_mass[b] * Jv.T @ Jv + Jw.T @ I_world @ Jw
    return M

panda, panda_data = load_panda()                                     # at its home pose: elbow bent
M_home = mj_mass_matrix(panda, panda_data)[:7, :7]                   # the 7 arm joints (the model also has 2 finger joints)
print("sum over bodies == MuJoCo's M:", np.allclose(mass_matrix_from_bodies(panda, panda_data)[:7, :7], M_home))
print("symmetric:", np.allclose(M_home, M_home.T), "   smallest eigenvalue:", np.linalg.eigvalsh(M_home).min().round(3))

panda_data.qpos[:7] = [0, 0.6, 0, -0.4, 0, 1.0, 0]                   # reaching forward, arm nearly straight
mujoco.mj_forward(panda, panda_data)
M_reach = mj_mass_matrix(panda, panda_data)[:7, :7]

fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
for ax, M, name in zip(axes, [M_home, M_reach], ["Home pose (elbow bent)", "Reaching forward"]):
    im = ax.imshow(M, cmap="RdBu_r", vmin=-3.5, vmax=3.5)
    for i in range(7):
        for j in range(7):
            ax.text(j, i, f"{M[i, j].round(1) + 0.0:.1f}", ha="center", va="center", fontsize=8, color=INK2)
    ax.set_xticks(range(7), range(1, 8)); ax.set_yticks(range(7), range(1, 8)); ax.grid(False)
    finish(ax, name, "joint", "joint")
fig.suptitle("The Panda's mass matrix at two poses", x=0.07, ha="left", fontweight="bold")
fig.colorbar(im, ax=axes, label="kg·m²", shrink=0.8)
plt.show()
print("diagonal at home:    ", np.diag(M_home).round(2))
print("diagonal when reaching:", np.diag(M_reach).round(2))
"""))

CELLS.append(md(r"""
**What to notice**

* The sum over bodies reproduces MuJoCo's matrix: the mass matrix is nothing more than kinetic energy written in
  joint coordinates. It is symmetric with positive eigenvalues, as kinetic energy requires (any motion has
  positive energy).
* The large entries are at the top left. Joints 1 to 4 carry the whole arm beyond them; the wrist joints 5 to 7
  carry little, and their diagonal entries are dominated by the rotor inertia of 0.1 kg·m² that the model
  assigns to every joint.
* Reaching forward changes the matrix, exactly as unfolding the elbow did for two links: compare the two printed
  diagonals. Joint 1 (the vertical axis at the base) now has the arm's mass far from its axis, and its inertia
  is about three times what it is at home; joint 2, the shoulder, doubles.
* The off-diagonal entries are not small. Joints 2 and 4 (shoulder and elbow, which bend in the same vertical
  plane at these poses) are strongly coupled, like the two joints of the planar arm, and more strongly when the
  arm reaches out.
"""))

# ------------------------------------------------------------------------------------------------------ 5.5
CELLS.append(md(r"""
## 5.5 Inverse dynamics: what the motors must supply

Forward dynamics answers "given the torques, how does the arm accelerate?" and is what a simulator needs. A
controller needs the opposite question: "**given the motion I want, which torques produce it?**" That is
**inverse dynamics**, and the manipulator equation already answers it. Read from left to right, with $q$,
$\dot q$ and $\ddot q$ given, it *is* the formula for the torque; no matrix has to be inverted:

$$\tau = M(q)\,\ddot q + C(q,\dot q)\,\dot q + g(q).$$
"""))

CELLS.append(src("dynamics", "arm2_inverse_dynamics"))

CELLS.append(md(r"""
The simplest motion to ask for is none: hold a pose. Then $\dot q = 0$ and $\ddot q = 0$, the first two terms
vanish, and the motors must supply exactly the gravity vector, $\tau = g(q)$.
"""))

CELLS.append(code(r"""
still = np.zeros(2)
poses = [("stretched out horizontally", [0.0, 0.0]), ("upper arm horizontal, forearm up", [0.0, np.pi / 2]),
         ("pointing straight up", [np.pi / 2, 0.0]), ("hanging straight down", [-np.pi / 2, 0.0]),
         ("upper arm at 45°, forearm level", [np.pi / 4, -np.pi / 4])]
for name, q in poses:
    tau = arm2_inverse_dynamics(np.array(q), still, still, arm)
    print(f"{name:34s} q = {np.round(q, 2)}   holding torque = {tau.round(2) + 0.0} N·m")

q = np.array([0.4, 0.9])
tau = arm2_inverse_dynamics(q, still, still, arm)
print("\nforward dynamics with the holding torque gives zero acceleration:",
      np.allclose(arm2_forward_dynamics(q, still, tau, arm), 0))
"""))

CELLS.append(md(r"""
**What to notice**

* Stretched out horizontally is the most expensive pose: both centres of mass are as far to the side of the
  joints as they can be, and the shoulder has to supply the largest torque in the table. The torques are positive,
  counter-clockwise: the motors push up against gravity.
* Pointing straight up and hanging straight down both need **zero** torque: the centres of mass are directly
  above or below both joints, so the weight has no lever arm. (One of the two is stable and the other is not, just
  as for the pendulum. Holding torque does not tell you which.)
* With the forearm vertical (second row) the elbow needs no torque, and with the forearm level (last row) it needs
  the same torque as in the first row: the elbow's share depends only on the absolute angle of link 2, $q_1 + q_2$.

For a motion, all three terms take part. The next cell asks for a smooth swing from hanging down to a raised,
bent pose (a "minimum-jerk" profile, which starts and ends at rest), once slowly and once fast, and splits the
shoulder torque into its three parts.
"""))

CELLS.append(code(r"""
q_start, q_end = np.array([-np.pi / 2, 0.0]), np.array([np.pi / 4, np.pi / 2])

def swing(t, duration):
    '''Joint angles, rates and accelerations at time t of a smooth move from q_start to q_end.'''
    s = np.clip(t / duration, 0, 1)
    blend = 10 * s**3 - 15 * s**4 + 6 * s**5                         # goes from 0 to 1 with zero rate and acceleration at both ends
    rate = (30 * s**2 - 60 * s**3 + 30 * s**4) / duration
    accel = (60 * s - 180 * s**2 + 120 * s**3) / duration**2
    return q_start + blend * (q_end - q_start), rate * (q_end - q_start), accel * (q_end - q_start)

fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
for ax, duration in zip(axes, [4.0, 0.8]):
    ts = np.linspace(0, duration, 200)
    parts = {"inertia  M q̈": [], "velocity products  C q̇": [], "gravity  g": []}
    for t in ts:
        q, qd, qdd = swing(t, duration)
        parts["inertia  M q̈"].append((arm2_mass_matrix(q, arm) @ qdd)[0])
        parts["velocity products  C q̇"].append(arm2_coriolis(q, qd, arm)[0])
        parts["gravity  g"].append(arm2_gravity(q, arm)[0])
    for name, values in parts.items():
        ax.plot(ts, values, label=name)
    total = np.sum(list(parts.values()), axis=0)
    ax.plot(ts, total, color=INK2, lw=1.2, ls="--", label="total shoulder torque")
    finish(ax, f"The same swing in {duration} s", "time (s)", "shoulder torque (N·m)", legend=(duration == 4.0))
    print(f"swing in {duration} s: peak |torque| at the shoulder {np.abs(total).max():5.1f} N·m, "
          f"of which inertia {np.abs(parts['inertia  M q̈']).max():5.1f}, "
          f"velocity products {np.abs(parts['velocity products  C q̇']).max():4.1f}, "
          f"gravity {np.abs(parts['gravity  g']).max():4.1f}")
plt.tight_layout(); plt.show()
"""))

CELLS.append(md(r"""
**What to notice**

* **Slow motion is mostly gravity.** In the 4-second swing the total (dashed) stays close to the gravity
  curve; the other two terms are small corrections. This is why a slow robot can be controlled well by
  compensating gravity alone (Part 6).
* **Fast motion is mostly inertia.** Gravity's part is identical in the two panels, because it depends only on
  the poses passed through, not on the speed. Doing the swing five times faster multiplies the accelerations and
  the velocity products by $5^2 = 25$, and the printed peaks show the inertia term taking over. The motor must push
  hard to start the motion and pull back hard to stop it.
* The velocity-product term is invisible in the slow swing, and in the fast one its peak is as large as
  gravity's. A controller that ignores it sees it as a disturbance.
"""))

CELLS += quiz_cells("5.3",
    "A two-link arm is held stretched out horizontally by a clamp, with its motors off. The clamp is released. "
    "At the instant of release, which terms of M(q) q̈ + C(q, q̇) q̇ + g(q) = τ are zero?",
    ["C(q, q̇) q̇ and τ: nothing moves yet and the motors are off; M(q) q̈ and g(q) cancel each other",
     "M(q) q̈ and C(q, q̇) q̇, because nothing is moving yet; gravity is balanced by the joint torques τ",
     "Only τ: gravity has already started the links moving, so there are velocity products from the first instant on",
     "M(q) q̈, C(q, q̇) q̇ and τ; only g(q) is left, and the arm stays at rest until friction gives way"], "A",
    "At release the velocities are zero, so every velocity product is zero, and the motors are off, so τ = 0. "
    "What remains is M q̈ = -g(q): the arm is at rest but it is accelerating, exactly like a ball at the top of its "
    "flight. 'M q̈ and C q̇ are zero and τ balances gravity' describes the arm while a motor holds it still, the "
    "holding-torque case above. Velocity products need velocity, and velocity needs time to build up from an "
    "acceleration, so they are zero at the first instant. And an equation with only g(q) left would read g(q) = 0, "
    "which is false in the horizontal pose.")

CELLS += exercise_cells("5.2",
    r"""
### Exercise 5.2 · Holding torque with a payload

The arm picks something up. Implement `holding_torque(q, p, payload)`: the joint torques (N·m, an array of two
numbers) that hold the two-link arm still at joint angles `q` while it carries a point mass of `payload`
kilograms at its tip. `p` is an `Arm2Params`.

Without a payload the answer is `arm2_gravity(q, p)`, and you may call it. For the payload, go back to step 3
of the recipe in 5.3: write the payload's potential energy (its weight times the height of the *tip*) and
differentiate it with respect to $q_1$ and $q_2$.
""",
    r"""
def holding_torque(q, p, payload):
    # YOUR CODE HERE
    raise NotImplementedError
""",
    r"""
def _tests(fn):
    p = Arm2Params(m1=1.3, m2=0.8, l1=0.9, l2=0.7, lc1=0.4, lc2=0.3)
    rng = np.random.default_rng(1)
    got = fn(np.array([0.3, 0.5]), p, 0.0)
    assert got is not None, "return the two joint torques"
    assert np.shape(got) == (2,), f"return an array of two torques, got shape {np.shape(got)}"
    assert np.allclose(got, arm2_gravity([0.3, 0.5], p)), "with payload = 0 the answer must equal arm2_gravity(q, p)"

    # Stretched out horizontally with 2 kg at the tip: the payload's weight 2 * 9.81 N acts at l1 + l2 = 1.6 m
    # from the shoulder and l2 = 0.7 m from the elbow.
    q, m = np.zeros(2), 2.0
    extra = np.asarray(fn(q, p, m), dtype=float) - arm2_gravity(q, p)
    bent = np.asarray(fn(np.array([0.3, 0.5]), p, m), dtype=float) - arm2_gravity([0.3, 0.5], p)
    assert not (np.allclose(extra, 0) and np.allclose(bent, 0)), (
        "the payload has no effect on your result: add the torque its weight needs")
    assert not np.allclose(extra, 0), (
        "stretched out horizontally the payload needs the most torque, and you add none there. Sines where cosines "
        "belong? The height of the tip is l1 sin(q1) + l2 sin(q1 + q2), and the torque is its derivative")
    assert not np.allclose(extra, [-m * p.g * 1.6, -m * p.g * 0.7]), (
        "the sign is flipped: that is the torque the payload's weight exerts on the joints; the motors must supply the opposite")
    assert not np.allclose(extra, [m * p.g * (p.l1 + p.lc2), m * p.g * p.lc2]), (
        "the payload sits at the tip, a distance l2 from the elbow, not at link 2's centre of mass (lc2)")
    assert not np.allclose(extra, [m * p.g * 0.7, m * p.g * 0.7]) and not np.allclose(extra, [0, m * p.g * 0.7]), (
        "the elbow torque is right, but the shoulder is wrong: seen from the shoulder the payload is at "
        "l1 cos(q1) + l2 cos(q1 + q2), further out than from the elbow")
    assert np.allclose(extra, [m * p.g * 1.6, m * p.g * 0.7]), (
        f"stretched out with 2 kg at the tip the payload needs [{m * p.g * 1.6:.2f}, {m * p.g * 0.7:.2f}] N·m "
        f"on top of arm2_gravity; you add {np.round(extra, 2)}")

    # Any pose: a point mass at the tip is the same as a heavier link 2 with its centre of mass moved outwards.
    for _ in range(20):
        q, m = rng.uniform(-np.pi, np.pi, 2), rng.uniform(0.1, 3.0)
        merged = Arm2Params(m1=p.m1, m2=p.m2 + m, l1=p.l1, l2=p.l2, lc1=p.lc1,
                            lc2=(p.m2 * p.lc2 + m * p.l2) / (p.m2 + m))
        want, got = arm2_gravity(q, merged), np.asarray(fn(q, p, m), dtype=float)
        assert np.allclose(got, want), f"wrong at q = {q.round(2)} with {m:.2f} kg: expected {want.round(3)}, got {got.round(3)}"
""",
    r"""
def holding_torque(q, p, payload):
    # V_payload = payload * g * (height of the tip) = payload * g * (l1 sin q1 + l2 sin(q1 + q2));
    # its derivatives with respect to q1 and q2 are the extra torques.
    c1, c12 = np.cos(q[0]), np.cos(q[0] + q[1])
    extra = payload * p.g * np.array([p.l1 * c1 + p.l2 * c12, p.l2 * c12])
    return arm2_gravity(q, p) + extra
""", "holding_torque")

CELLS.append(md(r"""
Look at what multiplies the payload's weight in the solution: $l_1 c_1 + l_2 c_{12}$ and $l_2 c_{12}$. Those are
the entries of the second row of the tip's Jacobian from Part 4 (`jacobian_planar`), the row for the vertical
direction. That is no accident: a force $F$ at the tip is balanced by joint torques $J^\top F$. Part 7 builds
task-space control on that one fact.
"""))

# ------------------------------------------------------------------------------------------------------ 5.6
CELLS.append(md(r"""
## 5.6 What a physics engine does each step, and contact

Everything is now in place to open up `mujoco.mj_step`, the call behind every `env.step` of a simulated robot.
One step is:

1. **Kinematics.** From `qpos`, compute where every body is (forward kinematics, Part 3).
2. **Inertia and bias forces.** Compute $M(q)$ and the bias force $C\dot q + g$ at the current state, and turn the
   controls `ctrl` into joint torques $\tau$ through the actuator models.
3. **Contact forces.** Find the forces with which touching bodies push on each other. A system that touches
   nothing has none; the second half of this section opens this step up.
4. **Solve** $M\,\ddot q = \tau - (C\dot q + g)$ for the acceleration (plus the contact forces of step 3, if any).
5. **Integrate.** Semi-implicit Euler by default: $\dot q \leftarrow \dot q + \Delta t\,\ddot q$, then
   $q \leftarrow q + \Delta t\,\dot q$ with the new velocity.

The cell lets MuJoCo carry out steps 1 to 3 without advancing time (`mj_forward`; the two-link arm touches
nothing, so step 3 adds no force), carries out steps 4 and 5 by hand with the pieces of this Part, and then lets
MuJoCo take the same step.
"""))

CELLS.append(code(r"""
model, data = load_arm2(arm)
model.opt.integrator = mujoco.mjtIntegrator.mjINT_EULER              # MuJoCo's default integrator (load_arm2 selects RK4)
dt = model.opt.timestep
data.qpos[:], data.qvel[:], data.ctrl[:] = [0.3, 0.9], [1.2, -0.7], [2.0, -1.0]

mujoco.mj_forward(model, data)                                       # steps 1 to 3
M, bias, tau = mj_mass_matrix(model, data), mj_bias(model, data), data.qfrc_actuator.copy()
qdd = np.linalg.solve(M, tau - bias)                                 # step 4
qd_next = data.qvel + dt * qdd                                       # step 5: the velocity first,
q_next = data.qpos + dt * qd_next                                    #         then the position with the new velocity

mujoco.mj_step(model, data)                                          # the real thing
print("joint torques from ctrl:", tau)
print("acceleration, by hand:", qdd.round(4), "   MuJoCo's:", data.qacc.round(4))
print("next q, by hand:      ", q_next.round(6), "   MuJoCo's:", data.qpos.round(6))
print("one step by hand == mj_step:", np.allclose(q_next, data.qpos) and np.allclose(qd_next, data.qvel))
"""))

CELLS.append(md(r"""
One call of `mj_step` is those five lines, for any robot. An RL environment's `step` calls it a few times in a
row with the action held constant, then reads the sensors.

### Contact

A robot that never touches anything is of little use, and touching is where simulation becomes hard. Step 3 has
two stages:

* **Collision detection.** Find the pairs of shapes that touch or overlap, and for each a contact point, a
  normal direction and a penetration depth.
* **Contact forces.** Find forces $f$ at those points that keep the bodies from passing through each other.
  They enter the equation of motion through the contact Jacobian $J_c$ (how joint motion moves the contact
  point), the same $J^\top F$ as at the end of 5.5:
  $$M\,\ddot q + C\dot q + g = \tau + J_c^\top f .$$

What makes this hard is that $f$ is not given by a formula; it is defined by *conditions*:

* the normal force can push but never pull, $f_n \ge 0$, and it is zero unless the bodies touch;
* **Coulomb friction**: the tangential force can be anything up to $\mu f_n$ and no more, where $\mu$ is the
  friction coefficient. While the contact sticks, friction takes whatever value prevents sliding; when sticking
  would need more than $\mu f_n$, the contact slides and friction is exactly $\mu f_n$, opposing the motion.

Drawn in force space, the allowed contact forces fill a cone around the normal, with half-angle
$\arctan\mu$: the **friction cone**. A force inside the cone means sticking; on its surface, sliding.
MuJoCo finds the forces by solving a small convex optimisation problem at every step.

An experiment with the simplest contact there is: a 1 kg box on a floor. Three boxes with friction coefficients
0.1, 0.3 and 0.6 are dropped from 10 cm; once they have settled, each is given a shove of 2 m/s. (To keep the
experiment about friction alone, each box has just two joints, a slide along x and a slide along z, so it cannot
tumble. In the clip the blue box has $\mu = 0.1$, the orange one 0.3 and the green one 0.6.)
"""))

CELLS.append(code(r"""
FRICTIONS = [0.1, 0.3, 0.6]
BOX_COLORS = ["0.16 0.47 0.84", "0.92 0.41 0.20", "0.11 0.69 0.48"]
boxes_xml = "".join(f'''
    <body name="box{i}" pos="0 {0.6 * (1 - i)} 0.15">
      <joint type="slide" axis="1 0 0"/>
      <joint type="slide" axis="0 0 1"/>
      <geom name="box{i}" type="box" size="0.15 0.15 0.05" mass="1" friction="{mu}" rgba="{rgba} 1"/>
    </body>''' for i, (mu, rgba) in enumerate(zip(FRICTIONS, BOX_COLORS)))
world = mujoco.MjModel.from_xml_string(f'''
<mujoco>
  <option timestep="0.002"/>
  <visual><global offwidth="480" offheight="270"/></visual>
  <worldbody>
    <light pos="1 -2 4" dir="0 0.4 -1"/>
    <camera name="side" pos="1.0 -2.6 1.0" xyaxes="1 0 0 0 0.359 0.933" fovy="40"/>
    <geom name="floor" type="plane" size="20 20 0.1" friction="0.01" rgba="0.88 0.88 0.88 1"/>{boxes_xml}
  </worldbody>
</mujoco>''')                                                        # a contact uses the larger friction of its two geoms: the box's
state = mujoco.MjData(world)                                         # qpos = [x, z] of box 0, then of box 1, then of box 2

def contact_force(i):
    '''(normal, tangential) force in newtons that the floor exerts on box i, summed over its contact points.'''
    total, wrench = np.zeros(3), np.zeros(6)
    for c in range(state.ncon):
        if f"box{i}" in (world.geom(state.contact[c].geom1).name, world.geom(state.contact[c].geom2).name):
            mujoco.mj_contactForce(world, state, c, wrench)          # in the contact's own frame: [0] along the normal,
            total += wrench[:3]                                      # [1] and [2] along the floor
    return total[0], np.hypot(total[1], total[2])

drop_t, drop_force, drop_height, frames = [], [], [], []
for k in range(400):                                                 # 0.8 s: fall, land, settle
    mujoco.mj_step(world, state)
    drop_t.append(state.time); drop_force.append(contact_force(0)[0]); drop_height.append(0.10 + state.qpos[1])
    if k % 40 == 0:
        frames.append(render(world, state, camera="side", width=480, height=270))

for i in range(3):
    state.qvel[2 * i] = 2.0                                          # the shove: 2 m/s along x
shove_time = state.time
slide_t, slide_speed, slide_force, hop = [], [], [], np.zeros(3)
for k in range(1200):                                                # 2.4 s of sliding
    mujoco.mj_step(world, state)
    slide_t.append(state.time - shove_time); slide_speed.append(state.qvel[0::2].copy())
    slide_force.append(contact_force(2))                             # the box with μ = 0.6, for the friction cone below
    hop = np.maximum(hop, 0.10 + state.qpos[1::2])                   # the largest gap between each box and the floor
    if k == 0:
        first_step = (*contact_force(2), state.qvel[4], state.qvel[5])     # forces, then its speed along x and along z
    if k % 40 == 0:
        frames.append(render(world, state, camera="side", width=480, height=270))
slide_t, slide_speed, slide_force = np.array(slide_t), np.array(slide_speed), np.array(slide_force)
slid = state.qpos[0::2].copy()                                       # how far each box has slid along x
show_video(frames, fps=12, width=480)
"""))

CELLS.append(code(r"""
fig, (left, right) = plt.subplots(1, 2, figsize=(11, 3.8))
left.plot(drop_t, drop_force, color=PALETTE[7])
left.axhline(9.81, color=MUTED, lw=1, ls="--", label="the box's weight, 9.81 N")
finish(left, "Dropped from 10 cm: the floor's normal force on a box", "time (s)", "normal force (N)")
for i, mu in enumerate(FRICTIONS):
    right.plot(slide_t, slide_speed[:, i], color=PALETTE[i], label=f"μ = {mu}")
    right.plot(slide_t, np.maximum(0, 2.0 - mu * 9.81 * slide_t), color=INK2, lw=1, ls=":")
right.plot([], [], color=INK2, lw=1, ls=":", label="2 − μ g t")
finish(right, "After the shove: speed of the three boxes", "time since the shove (s)", "speed (m/s)")
plt.tight_layout(); plt.show()

landing = drop_t[int(np.argmax(np.array(drop_force) > 0))]
print(f"free fall from 0.10 m should take {np.sqrt(2 * 0.10 / 9.81):.3f} s; first contact at {landing:.3f} s; "
      f"peak normal force {max(drop_force):.0f} N; at rest {drop_force[-1]:.2f} N")
print(f"a box at rest sits {-1e6 * drop_height[-1]:.1f} micrometres inside the floor")
for i, mu in enumerate(FRICTIONS):
    moving = slide_speed[:, i] > 0.2
    decel = -np.polyfit(slide_t[moving], slide_speed[moving, i], 1)[0]
    travelled = slid[i]
    print(f"μ = {mu}: deceleration {decel:.2f} m/s² (μ g = {mu * 9.81:.2f}), slid {travelled:.2f} m "
          f"(v² / 2 μ g = {2.0**2 / (2 * mu * 9.81):.2f} m), largest hop off the floor {1000 * hop[i]:.2f} mm")
fn, ft, vx, vz = first_step
print(f"the first step after the shove, μ = 0.6: normal force {fn:.0f} N, friction {ft:.0f} N = {ft / fn:.2f} × normal; "
      f"after it the box moves at {vx:.2f} m/s along the floor and {vz:.2f} m/s upwards")
"""))

CELLS.append(md(r"""
**What to notice**

* **Landing.** The normal force is zero during the fall, jumps to many times the box's weight when the box
  arrives (the printed peak), and settles at exactly the weight: the floor supplies whatever force keeps the box
  out. The spike lasts a few hundredths of a second, a dozen steps of 2 ms. Forces that change this fast are the
  reason simulations with contact need small steps.
* **Contacts are slightly soft.** At rest the box sits about a micrometre inside the floor (printed). MuJoCo
  deliberately lets contacts give a little, which keeps the problem it solves at each step well behaved.
* **Sliding.** Each box slows down along the dotted prediction, a straight line with slope $\mu g$, and then
  stops dead. While it slides, friction is $\mu f_n = \mu m g$ whatever the speed: the contact force sits on the
  surface of the friction cone. The mass cancels, so the deceleration depends on $\mu$ alone. The printed
  decelerations and distances match $\mu g$ and $v^2 / 2\mu g$.
* **Look closely at the two steeper curves: they are staircases.** The sliding boxes chatter, more so with more
  friction. They hop off the floor by a millimetre or so (the printed hops), fly for a number of steps with no
  friction at all, land and brake hard. On average the result is Coulomb's law; step by step it is an artefact
  of soft contacts and a finite time step, strongest when sliding fast with high friction. A real box on a real
  floor can chatter too, but not like this.
* **The first step shows how it starts** (last printed line). At the instant of the shove the contact suddenly
  has to resist a slip of 2 m/s. In that one step the solver answers with a normal force of about ten times the
  box's weight, and with it ten times the friction, still exactly $\mu$ times the normal force. The box loses a
  visible slice of its speed in 2 ms, which is why the steep curves start below the dotted line, and it is
  thrown upwards: the first hop.

The other half of Coulomb's law is sticking. Push a resting box sideways with a constant force and see whether
it moves.
"""))

CELLS.append(code(r"""
mu, box = FRICTIONS[2], 2                                            # the box with μ = 0.6
limit = mu * 1.0 * 9.81                                              # the largest friction force available: μ m g
pushes = np.linspace(0, 2, 21) * limit
speeds, push_force = [], []
for push in pushes:
    mujoco.mj_resetData(world, state)
    state.qpos[1::2] = -0.10                                         # all boxes lowered onto the floor
    for _ in range(100):
        mujoco.mj_step(world, state)                                 # let the contact settle
    state.xfrc_applied[world.body(f"box{box}").id, 0] = push         # a horizontal force at the box's centre
    forces = []
    for _ in range(500):                                             # 1 second
        mujoco.mj_step(world, state)
        forces.append(contact_force(box))
    speeds.append(state.qvel[2 * box])
    push_force.append(np.mean(forces[-100:], axis=0))                # contact force, averaged over the last 0.2 s
push_force = np.array(push_force)
state.xfrc_applied[:] = 0

fig, ax = plt.subplots(figsize=(7, 3.8))
ax.plot(pushes / limit, speeds, "o-", label="speed after 1 s in MuJoCo")
ax.plot(pushes / limit, np.maximum(0, pushes - limit) / 1.0 * 1.0, color=INK2, lw=1, ls=":", label="Coulomb: (F − μ m g) / m × 1 s")
ax.axvline(1, color=MUTED, lw=1)
finish(ax, "Pushing a resting box: inside and outside the friction cone", "push force / (μ m g)", "speed after 1 s (m/s)")
plt.show()
print(f"push = 0.5 μ m g: speed {speeds[5] * 1000:.2f} mm/s      push = 0.9 μ m g: speed {speeds[9] * 1000:.2f} mm/s"
      f"      push = 1.5 μ m g: speed {speeds[15]:.2f} m/s")
"""))

CELLS.append(md(r"""
**What to notice.** Below the limit $\mu m g$ the box stays where it is: friction matches the push, whatever it
is, and the contact force lies inside the cone. Above the limit friction is stuck at $\mu m g$, the remainder
accelerates the box, and the speed follows the dotted line. The corner at 1 is the surface of the friction cone.

Look closely at the printed speeds below the limit, though: they are small but not zero. The box creeps at a
few millimetres per second. This is the softness of MuJoCo's contact model again: friction is a soft
constraint too, so a steady push buys a small steady slip. It is harmless for a sliding box, and it is one of
the reasons a grasp that holds on a real robot can slowly slip in simulation, or the reverse (Part 15). MuJoCo's
knob for it is the option `noslip_iterations`, an extra solver pass that removes the creep at some cost in time.

Both experiments recorded the contact force itself, so the friction cone can be drawn from measurements. Each
point below is one contact force on the $\mu = 0.6$ box, split into its part along the floor (across) and its
part along the normal (up). The shaded wedge is the cone: every force with tangential part at most $\mu$ times
its normal part.
"""))

CELLS.append(code(r"""
touching = slide_force[:, 0] > 0                                     # steps of the slide in which the box was on the floor
stuck, pushed = pushes < limit, pushes >= limit

fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4))
for ax, top in [(left, 14.0), (right, 1.1 * slide_force[:, 0].max())]:
    ax.fill_betweenx([0, top], [0, 0], [0, mu * top], color=PALETTE[2], alpha=0.12, lw=0)
    ax.plot([0, mu * top], [0, top], color=PALETTE[2], label=f"the cone's surface: tangential = {mu} × normal")
    ax.set(xlim=(0, 0.75 * top), ylim=(0, top))
left.plot(push_force[stuck, 1], push_force[stuck, 0], "o", color=PALETTE[0], label="pushed with less than μ m g: sticking")
left.plot(push_force[pushed, 1], push_force[pushed, 0], "s", color=PALETTE[1], label="pushed with more: sliding")
right.plot(slide_force[touching, 1], slide_force[touching, 0], ".", color=PALETTE[1], label="after the shove: every step on the floor")
finish(left, "Pushed from rest (average over 0.2 s)", "tangential force (N)", "normal force (N)")
finish(right, "Sliding after the shove (single steps)", "tangential force (N)", "normal force (N)")
plt.tight_layout(); plt.show()

ratio = slide_force[touching, 1] / slide_force[touching, 0]
moving = touching & (slide_speed[:, 2] > 0.05)
print(f"sliding after the shove: {touching.sum()} steps in contact; tangential / normal while moving between "
      f"{ratio[moving[touching]].min():.3f} and {ratio[moving[touching]].max():.3f}")
nm = slide_force[moving, 0]
print(f"while moving: {moving.sum()} of {(slide_speed[:, 2] > 0.05).sum()} steps in contact; "
      f"normal force then {nm.min():.1f} to {nm.max():.1f} N ({nm.min() / 9.81:.2f} to {nm.max() / 9.81:.1f} times the weight)")
print("pushed from rest, tangential / normal:", (push_force[:, 1] / push_force[:, 0]).round(2))
"""))

CELLS.append(md(r"""
**What to notice**

* **Left, sticking (blue).** Every blue point has the same normal force, the box's weight, and a tangential force
  that grows with the push: friction takes whatever value holds the box. All of them are inside the wedge, and the
  printed ratios climb from 0 towards 0.6.
* **Left, sliding (orange).** Push harder than $\mu m g$ and the points sit on the surface of the cone: the
  printed ratio is 0.6 for every one of them. They are spread along the surface instead of piling up at one
  point because a sliding box chatters, so its normal force averaged over 0.2 s is not exactly its weight.
* **Right, single steps of the slide.** While the box moves, the ratio is 0.600 at every step (printed), although
  the normal force ranges from about the weight to almost eleven times the weight (the last printed line: the
  box touches the floor in only 39 of the 165 steps it moves, and is in the air, with no force, in the others;
  those steps are not plotted). The chatter moves the contact force up
  and down the surface of the cone and never off it. The points near a normal force of 10 N with little
  tangential force are the box after it has stopped: back inside the cone.
* So MuJoCo's contacts are soft in the normal direction and in the creep seen above, but the cone itself is
  respected exactly: friction never exceeds $\mu$ times the normal force.
"""))

# ------------------------------------------------------------------------------------------------------ 5.7
CELLS.append(md(r"""
## 5.7 The cart-pole

The last system of this Part is the one the course returns to most often. A cart of mass $m_c$ slides on a
horizontal rail; a pole with a point mass $m_p$ at distance $l$ from its pivot swings freely from the cart. The
only input is a horizontal force $u$ on the cart. There is no motor at the pole: it can only be moved by moving
the cart under it, like a broom balanced on a hand. One input, two degrees of freedom: the cart-pole is
**underactuated**, and that is what makes it the standard test of a controller.

> **Convention, different from the pendulum of 5.1.** The cart-pole's state is
> $x = [p,\ \theta,\ \dot p,\ \dot\theta]$: cart position (m), pole angle (rad), and their rates.
> **For the cart-pole, $\theta = 0$ is the pole pointing straight up** and $\theta = \pi$ is hanging down.
> (For the pendulum, $\theta = 0$ was hanging down.) Positive $\theta$ is counter-clockwise in both, seen with
> x to the right, so a pole at a small positive angle leans to the *left*: the mass is at
> $(p - l\sin\theta,\ l\cos\theta)$. The task will be to balance upright, and measuring the angle from there
> makes the goal the state $x = 0$. Parts 8, 9, 14 and 20 all use this state layout.

Lagrange's recipe with the two coordinates $p$ and $\theta$ gives two coupled equations (the derivation is at
the top of `r101/dynamics.py`, by the same recipe as for the arm):

$$(m_c + m_p)\,\ddot p - m_p l\cos\theta\;\ddot\theta + m_p l \sin\theta\;\dot\theta^2 = u, \qquad
m_p l^2\,\ddot\theta - m_p l \cos\theta\;\ddot p - m_p g\,l\sin\theta = 0 .$$

They have the shape of the manipulator equation, with $q = [p, \theta]$,
$M = \begin{pmatrix} m_c + m_p & -m_p l\cos\theta\\ -m_p l\cos\theta & m_p l^2\end{pmatrix}$, and $\tau = [u,\ 0]$:
the zero is the missing motor. `cartpole_dynamics` solves the pair for the two accelerations in closed form.
"""))

CELLS.append(src("dynamics", "CartPoleParams", "cartpole_dynamics", "cartpole_energy"))

CELLS.append(code(r"""
cp = CartPoleParams()                                    # cart 1 kg, pole mass 0.1 kg at 0.5 m
print("upright, at rest:                 x_dot =", cartpole_dynamics([0, 0, 0, 0], 0.0, cp) + 0.0)
print("hanging down, at rest:            x_dot =", cartpole_dynamics([0, np.pi, 0, 0], 0.0, cp).round(6) + 0.0)
print("leaning left by 0.1 rad, at rest: x_dot =", cartpole_dynamics([0, 0.1, 0, 0], 0.0, cp).round(3))
print("upright, pushed right with 1 N:   x_dot =", cartpole_dynamics([0, 0, 0, 0], 1.0, cp).round(3))

states = np.array([[0, 0.1, 0, 0], [0, -0.1, 0, 0], [1.5, 0.1, 0, 0]])           # batched: one state per row
print("three states at once, pole accelerations:", cartpole_dynamics(states, np.zeros(3), cp)[:, 3].round(3))
"""))

CELLS.append(md(r"""
**What to notice**

* Upright and hanging are both equilibria ($\dot x = 0$), as for the pendulum.
* Leaning left ($\theta = +0.1$): the pole's angular acceleration is positive, so the lean *grows*, and the cart
  accelerates in the positive direction, to the right: the falling pole pushes the cart away from under itself.
* Upright with a push to the right: the cart accelerates to the right, and the pole's angular acceleration is
  positive: the pole falls to the left, away from the push, as a broom does when you jerk your hand. To catch a
  pole that leans left, the cart must drive left, under it. That is the whole idea of balancing.
* The function is batched: a mirrored lean gives a mirrored acceleration, and the cart position (third row) does
  not affect the dynamics at all. Parts 9 and 20 use the batching to simulate hundreds of candidate futures at once.

Now let it fall. Start almost upright, at $\theta = 0.05$ rad (about 3°), with no force at all, and integrate
with RK4.
"""))

CELLS.append(code(r"""
dt, seconds = 0.005, 4.0
f = lambda x, u: cartpole_dynamics(x, u, cp)
xs = [np.array([0.0, 0.05, 0.0, 0.0])]
for _ in range(int(seconds / dt)):
    xs.append(rk4_step(f, xs[-1], 0.0, dt))
xs = np.array(xs)

energy = cartpole_energy(xs, cp)
mass_x = xs[:, 0] - cp.l * np.sin(xs[:, 1])                           # x position of the pole's mass
centre = (cp.mc * xs[:, 0] + cp.mp * mass_x) / (cp.mc + cp.mp)        # x position of the common centre of mass
print(f"energy: start {energy[0]:.5f} J, largest deviation {np.abs(energy - energy[0]).max():.1e} J")
print(f"the centre of mass moved sideways by at most {np.abs(centre - centre[0]).max():.1e} m")
print(f"the cart moved between {xs[:, 0].min():.3f} m and {xs[:, 0].max():.3f} m")
print(f"pole angle: largest {xs[:, 1].max():.3f} rad = 2π − {2 * np.pi - xs[:, 1].max():.3f}")

fig, ax = plt.subplots(figsize=(4.8, 3.2))
ax.set(xlim=(-1.2, 1.2), ylim=(-0.75, 0.75), aspect="equal", xticks=[-1, 0, 1], yticks=[])
ax.set_title("Cart-pole released at θ = 0.05 rad, no force")
ax.axhline(0, color=MUTED, lw=1)
cart, = ax.plot([], [], "s", color=PALETTE[0], markersize=22)
pole, = ax.plot([], [], "-", color=INK2, lw=3)
bob, = ax.plot([], [], "o", color=PALETTE[1], markersize=10)
frames = []
for k in range(0, len(xs), 13):                                       # 15 frames per simulated second
    p, theta = xs[k, :2]
    tip = [p - cp.l * np.sin(theta), cp.l * np.cos(theta)]
    cart.set_data([p], [0]); pole.set_data([p, tip[0]], [0, tip[1]]); bob.set_data([tip[0]], [tip[1]])
    frames.append(fig_to_frame(fig))
plt.close(fig)
show_video(frames, fps=15, width=480)
"""))

CELLS.append(md(r"""
**What to notice**

* The pole falls to the left, the side it was leaning to, swings through hanging and climbs up the other side
  almost to upright (the largest angle printed is just short of a full turn, $2\pi$), then falls back the way it
  came. Without friction, energy is conserved, so it returns to the height it was released from, and no higher.
* The cart moves, although nothing pushes it: as the pole swings one way the cart slides the other way. With no
  outside horizontal force the common centre of mass cannot move sideways, and the printed value confirms it.
  The cart is ten times heavier than the pole's mass, so it moves about a tenth as far.
* Energy is conserved to the printed deviation, the same sanity check as for the arm.

One more check, the one from 5.4: MuJoCo has a model of the same cart-pole (`load_cartpole`), built from the same
parameters. Its `qpos` is $[p, \theta]$ with the same conventions.
"""))

CELLS.append(code(r"""
from r101.robots import load_cartpole

cart_model, cart_data = load_cartpole(cp)
cart_data.qpos[:] = [0.0, 0.05]
x, force = np.array([0.0, 0.05, 0.0, 0.0]), lambda t: 2.0 * np.sin(3.0 * t)      # the same force on the cart in both
for k in range(2000):                                                 # 2 seconds at MuJoCo's 1 ms step
    u = force(k * cart_model.opt.timestep)
    cart_data.ctrl[0] = u
    mujoco.mj_step(cart_model, cart_data)
    x = rk4_step(f, x, u, cart_model.opt.timestep)
print("after 2 s with a force on the cart:  ours [p, θ] =", x[:2].round(5), "  MuJoCo's =", cart_data.qpos.round(5))
print("the two agree:", np.allclose(x[:2], cart_data.qpos, atol=1e-6))
"""))

CELLS.append(md(r"""
The model that Part 8 linearises and Part 9 plans through is the function `cartpole_dynamics` you have just read,
and it agrees with MuJoCo. Part 14 trains its policies on the same two equations, rewritten in PyTorch so that
hundreds of cart-poles step at once, and Part 20 learns a model of them from data.
"""))

# ------------------------------------------------------------------------------------------------------ real robot
CELLS.append(md(r"""
## On a real robot

> **The model is never exact.** Masses and centres of mass come from CAD files and are off by a few percent;
> cables, grippers and payloads are often missing altogether. Manufacturers and labs *identify* the parameters by
> moving the robot along exciting trajectories and fitting them: the manipulator equation is linear in the masses
> and inertias, so this is a least-squares problem. Expect a good model to predict torques to within 5% to 10%.
>
> **Friction and gears dominate small robots.** Most arms drive each joint through a gearbox with a ratio of 50
> to 160. A gearbox multiplies the motor's torque by its ratio $N$ and the motor's own rotor inertia by $N^2$,
> which is why the Panda model adds 0.1 kg·m² to every diagonal entry of $M$ (5.4), and it adds friction that
> can eat a tenth of the torque. For a small geared joint the tidy $M\ddot q + C\dot q + g$ of the links is the
> minor part of what the motor feels, which, conveniently, makes the joints nearly independent of each other.
>
> **Nobody derives these by hand.** Beyond two links, $M$, $C$ and $g$ come from recursive algorithms that run
> in time proportional to the number of joints: recursive Newton-Euler for inverse dynamics, the
> composite-rigid-body algorithm for $M$, the articulated-body algorithm for forward dynamics. MuJoCo, Pinocchio
> and Drake implement them; a robot's controller evaluates inverse dynamics at 1 kHz.
>
> **Simulators trade accuracy for speed and robustness.** MuJoCo's default step is 2 ms with semi-implicit
> Euler; contacts are softened so that every step is a well-posed optimisation. Stiff contacts, thin objects and
> large mass ratios need smaller steps. If a simulation explodes, halve the step before anything else. What
> simulation gets wrong about contact and friction is a large part of the **sim-to-real gap** of Part 15.
>
> **Underactuation is the rule.** The cart-pole has fewer motors than degrees of freedom. So does every walking
> robot (nothing actuates the foot's contact with the ground), every drone, and every hand pushing an object.
"""))

# ------------------------------------------------------------------------------------------------------ takeaways
CELLS.append(md(r"""
## Takeaways

* **Dynamics is $F = ma$ in joint coordinates**: $M(q)\,\ddot q + C(q,\dot q)\,\dot q + g(q) = \tau$. Inertia,
  velocity products, gravity; the motors supply the right-hand side.
* **The mass matrix depends on the pose.** With the elbow held stiff, the same shoulder torque accelerates a
  folded arm several times faster than a stretched one. The off-diagonal entries couple the joints.
* Lagrange's recipe gets the equations from two energies. The mass matrix *is* kinetic energy,
  $T = \tfrac12 \dot q^\top M \dot q$.
* **Forward dynamics** ($\tau \to \ddot q$) is what a simulator integrates; **inverse dynamics**
  ($\ddot q \to \tau$) is what a controller evaluates. Holding still costs $\tau = g(q)$.
* **Simulation is integration, and the integrator matters.** Explicit Euler pumps energy in; semi-implicit Euler
  costs the same and does not; RK4 is far more accurate on smooth systems.
* One simulator step: kinematics → $M$ and bias → contact forces → solve for $\ddot q$ → integrate.
  Contact adds forces defined by conditions (no pulling, friction inside a cone), and is where simulators differ
  from reality the most.
* Conventions to carry forward: the pendulum's $\theta = 0$ hangs down; **the cart-pole's state is
  $[p, \theta, \dot p, \dot\theta]$ with $\theta = 0$ upright**, positive counter-clockwise.

**Next: Part 6, feedback control.** You can now compute the torque that *should* produce a motion. Apply it to
an arm whose mass is off by a tenth and it ends up somewhere else, because nothing in a precomputed torque looks
at what the arm is actually doing. Part 6 closes the loop: measure the error, and push against it.
"""))
