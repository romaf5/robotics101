"""Part 7 · Task-space and impedance control.  Forces at the hand through the Jacobian's transpose: Cartesian PD,
operational-space control, a posture in the null space, impedance control, and contact with a rigid surface."""
from common import md, code, src, video, quiz_cells, exercise_cells

PART = 7
CELLS = []

# ------------------------------------------------------------------------------------------------------ header
CELLS.append(md(r"""
---
# Part 7 · Task-space and impedance control

Ask a robot to wipe a table. The controllers of Part 6 work in joint space: give them seven joint angles and they
hold those angles against anything that disturbs them. The table is such a disturbance. If the table stands two
millimetres higher than the robot believes, a stiff joint controller pushes the motors as hard as it takes to
remove those two millimetres, and either the table or the robot gives way. A person wiping a table does not
control the position of the hand along the vertical at all: they press down with a few newtons and move
sideways.

To do the same, the robot needs to be told what to do **at the hand**: which way to move, how hard to push, and
how much to give way when something pushes back. The hand's world is called **task space**, and the bridge to
it is the Jacobian of Part 4. There, $J$ carried joint velocities to the hand's velocity. Here its transpose
carries a force at the hand back to torques at the joints. With that one fact the motors can make the hand
behave like any spring and damper you care to design. In the loop of Part 1 this is still the *control* box, as
in Part 6, now with its targets and its forces at the hand.

**What you build**

* $\tau = J^\top F$: why a force at the hand is a torque at each joint, checked in MuJoCo.
* A spring and a damper attached to the hand (Cartesian PD), which moves the Panda's hand to a target with no
  inverse kinematics.
* Operational-space control, which also cancels the arm's inertia so that the hand moves like a unit mass.
* A second task in the null space: the elbow moves while the hand stays where it is.
* Impedance control: choosing how stiff the hand feels, along each axis, and what that does in contact with a
  rigid surface; then wiping a table with a force target.

**Notation.** $\tau$ are the joint torques (N·m). $F$ is a **wrench** at the hand: a force (N) followed by a torque
(N·m), six numbers, written in the world frame's axes, like the twist $v = J\dot q$ of Part 4 (linear velocity,
then angular velocity). $K$ is a stiffness (N/m for position, N·m/rad for orientation) and $D$ a damping
(N·s/m, N·m·s/rad). The arm obeys the manipulator equation of Part 5, $M(q)\,\ddot q + \text{bias} = \tau$, where
bias collects the Coriolis, centrifugal and gravity torques (plus the joints' friction, which we ignore until
7.3).
"""))

CELLS.append(video(7))

CELLS.append(code(r"""
# What this Part reuses from Parts 5 and 6 (imported, so that the Part also runs on its own after the setup cells).
from r101.dynamics import Arm2Params, arm2_mass_matrix, arm2_gravity, mj_mass_matrix, mj_bias
from r101.control import pd_torque, saturate, simulate
from r101.robots import load_arm2, load_panda, panda_spec, panda_chain, PANDA_HOME, PANDA_TORQUE_LIMITS

CLIP_FPS = scaled(20, 4)                           # frames per second of the clips (fewer in fast mode)
"""))

# ------------------------------------------------------------------------------------------------------ 7.1
CELLS.append(md(r"""
## 7.1 A force at the hand is a torque at the joints

Push on the tip of an arm with a force $F$. Every joint feels it as a torque. How much?

**The lever-arm picture.** For a hinge, torque is force times lever arm: the distance from the joint to the line
along which the force acts. With $r_i$ the vector from joint $i$ to the tip, the torque about joint $i$ of a
planar arm is the 2-D cross product $r_i \times F = r_{i,x} F_y - r_{i,y} F_x$. A joint far from the force's line
feels a lot; a joint that lies on the line feels nothing.

**The energy picture.** Let the joints move at $\dot q$; the tip then moves at $v = J \dot q$. The power the force
delivers at the tip, $F \cdot v$, must equal the power that arrives at the joints, $\tau \cdot \dot q$, because the
links are rigid and store nothing:

$$\tau^\top \dot q \;=\; F^\top v \;=\; F^\top J\, \dot q \quad\text{for every } \dot q
\qquad\Longrightarrow\qquad \boxed{\tau = J^\top F}$$

This argument is called *virtual work*. The two pictures agree: column $i$ of the planar Jacobian is
$\hat z \times r_i = (-r_{i,y},\ r_{i,x})$ (Part 4), and its dot product with $F$ is the cross product above.

Two things to keep straight:

* **Direction of the map.** $J$ takes joint *velocities* to the tip's velocity. $J^\top$ takes a tip *force*
  to joint torques. Velocities go out along the arm, forces come back. No inverse is involved, so the formula
  holds for any number of joints and at singularities too.
* **Sign.** $J^\top F$ is what a force $F$ *applied to the tip* does to the joints. To hold the arm still against
  it, the motors supply $-J^\top F$. To make the tip press on the world with a force $F$, the motors supply
  $+J^\top F$.

The cell below draws the lever arms of a two-link arm and compares the two computations.
"""))

CELLS.append(code(r"""
arm2 = Arm2Params()                                # the two-link arm of Part 5: two links of 1 m, 1 kg each
arm2_lengths = [arm2.l1, arm2.l2]
q_arm2 = np.array([0.6, 0.9])                      # joint angles (radians), counter-clockwise, relative
F = np.array([3.0, -2.0])                          # a force on the tip (newtons), in the plane's x and y axes

points = fk_planar(q_arm2, arm2_lengths)           # base, elbow, tip
tip = points[-1]
J = jacobian_planar(q_arm2, arm2_lengths)

fig, ax = plt.subplots(figsize=(6.4, 4.6))
ax.plot(*points.T, "-o", color=INK2, lw=4, ms=9, mfc="white", mew=2, zorder=3)
along = F / np.linalg.norm(F)
ax.plot(*np.array([tip - 2.6 * along, tip + 1.2 * along]).T, ls="--", color=MUTED, lw=1.2, label="the force's line of action")
ax.annotate("", xy=tip + 0.25 * F, xytext=tip, arrowprops=dict(arrowstyle="-|>", color=PALETTE[7], lw=2.5))
ax.text(*(tip + 0.25 * F + [0.06, -0.02]), "F", color=PALETTE[7], fontsize=13, fontweight="bold")
for i, name in enumerate(["shoulder", "elbow"]):
    foot = tip + ((points[i] - tip) @ along) * along               # the point of the line nearest to joint i
    ax.plot(*np.array([points[i], foot]).T, color=PALETTE[i], lw=2.5,
            label=f"lever arm of the {name}: {np.linalg.norm(points[i] - foot):.2f} m")
ax.set(xlim=(-1.2, 2.4), ylim=(-0.4, 2.2), aspect="equal")
finish(ax, "A force on the tip and its lever arm about each joint", "x (m)", "y (m)")
plt.show()

for i, name in enumerate(["shoulder", "elbow"]):
    r = tip - points[i]
    print(f"{name}: r x F = {r[0] * F[1] - r[1] * F[0]:+.3f} N·m")
print("J.T @ F             =", (J.T @ F).round(3), "N·m")
print(f"|F| = {np.linalg.norm(F):.3f} N, and |F| x lever arm reproduces the sizes of both torques")
"""))

CELLS.append(md(r"""
**What to notice.** The cross product, joint by joint, and `J.T @ F` print the same two numbers. Both torques
are negative (clockwise): seen from either joint, this force pushes the tip clockwise. The shoulder is farther
from the force's line than the elbow, so the same force loads it more.

**Checking against the simulator.** MuJoCo can answer the same question without our Jacobian: `mj_applyFT`
converts a force applied at a point of a body into the generalised forces (here: joint torques) it is equivalent
to. The two-link arm of `load_arm2` lives in the world's x-z plane, so the plane's $(x, y)$ is the world's
$(x, z)$. The second half of the cell is the statics experiment: push on the tip, let the motors supply gravity
compensation minus $J^\top F$, and read the joint accelerations.
"""))

CELLS.append(code(r"""
arm2_model, arm2_data = load_arm2(arm2)
arm2_data.qpos[:] = q_arm2
mujoco.mj_forward(arm2_model, arm2_data)

F_world = np.array([F[0], 0.0, F[1]])                              # the plane's (x, y) is the world's (x, z)
tau_from_push = np.zeros(arm2_model.nv)
mujoco.mj_applyFT(arm2_model, arm2_data, F_world, np.zeros(3), arm2_data.site("tip").xpos, arm2_model.body("link2").id,
                  tau_from_push)
print("joint torques equivalent to the push, from MuJoCo:", tau_from_push.round(3))
print("J.T @ F:                                          ", (J.T @ F).round(3))

arm2_data.qfrc_applied[:] = tau_from_push                          # the push acts on the arm ...
arm2_data.ctrl[:] = arm2_gravity(q_arm2, arm2) - J.T @ F          # ... and the motors hold against gravity and it
mujoco.mj_forward(arm2_model, arm2_data)
print("joint accelerations with the motors holding:      ", arm2_data.qacc.round(9) + 0.0)
"""))

CELLS.append(md(r"""
**What to notice.** MuJoCo's torques equal `J.T @ F`, and with the motors supplying $g(q) - J^\top F$ the arm does
not accelerate: the push is balanced exactly. Nothing in this calculation needed the arm's masses. $J^\top$ is
pure geometry, as $J$ was.
"""))

CELLS += quiz_cells("7.1",
    "A planar arm has two links of 0.5 m. Its shoulder angle is 0 and its elbow is bent by +90°, so the elbow is at "
    "(0.5, 0) and the tip at (0.5, 0.5). Something pushes the tip sideways with 10 N, F = (10, 0). "
    "Which joint torques (shoulder, elbow) is this push equivalent to?",
    ["(-5, -5) N·m", "(-5, 0) N·m", "(5, 5) N·m", "(-7.1, -5) N·m"], "A",
    "The force's line of action is the horizontal line y = 0.5. The shoulder at (0, 0) and the elbow at (0.5, 0) are "
    "both 0.5 m away from it, and the force turns the tip clockwise about either: -0.5 x 10 = -5 N·m for both. "
    "With the formula: J = [[-0.5, -0.5], [0.5, 0]], so J.T @ F = (-5, -5). "
    "(-5, 0) would be right for a downward push of 10 N, whose line passes through the elbow. (5, 5) has the size right and "
    "the sense wrong: positive torques are counter-clockwise, and this push turns the arm clockwise. (-7.1, -5) "
    "uses the shoulder's distance to the tip (0.71 m) where the distance to the force's line is needed. "
    "Check with jacobian_planar([0, np.pi / 2], [0.5, 0.5]).T @ [10, 0].")

CELLS += exercise_cells("7.1",
    r"""
### Exercise 7.1 · Feel a push without a force sensor

Run the map of 7.1 backwards. A torque-controlled arm measures the torque in each joint. Subtract what the model
says the motors need for the motion itself (gravity and so on), and what is left, `tau_ext`, is the joint torque
that something pushing on the hand is causing: $\tau_\text{ext} = J^\top F$. The robot wants to know $F$.

Implement `hand_force_from_torques(J, tau_ext)`. It receives the Jacobian (shape `(m, n)`: `(2, 2)` for the planar
arm, `(6, 7)` for the Panda) and the external joint torques (shape `(n,)`), and returns the force or wrench at the
hand (shape `(m,)`) that explains them best.

For the Panda there are seven equations for six unknowns, and measured torques never fit exactly: return the
least-squares solution. (`np.linalg.lstsq(A, b, rcond=None)[0]` solves $A x \approx b$.)
""",
    r"""
def hand_force_from_torques(J, tau_ext):
    # YOUR CODE HERE: solve J.T @ F = tau_ext for F
    raise NotImplementedError
""",
    r"""
def _tests(fn):
    # Case 1, by hand: the arm of the quiz, links of 0.5 m, q = (0, 90°).  J = [[-0.5, -0.5], [0.5, 0]].
    #   J.T @ F = (-0.5 Fx + 0.5 Fy, -0.5 Fx).  With tau = (1, -2):  Fx = 4, then 0.5 Fy = 1 + 2, Fy = 6.
    J2 = jacobian_planar([0.0, np.pi / 2], [0.5, 0.5])
    tau2 = np.array([1.0, -2.0])
    got = fn(J2, tau2)
    assert got is not None, "return the force at the hand"
    got = np.asarray(got, dtype=float)
    assert got.shape == (2,), f"for the planar arm return two numbers (shape (2,)), got shape {got.shape}"
    assert not np.allclose(got, J2 @ tau2), (
        "that is J @ tau_ext. J maps joint velocities to the hand's velocity; torques and forces are related "
        "by its transpose: solve J.T @ F = tau_ext")
    assert not np.allclose(got, J2.T @ tau2), (
        "that is J.T @ tau_ext, the map from a force to torques applied to something that already is a torque. "
        "Here F is the unknown: solve J.T @ F = tau_ext")
    assert not np.allclose(got, np.linalg.solve(J2, tau2)), (
        "that solves J @ F = tau_ext; the equation to solve is J.T @ F = tau_ext (mind the transpose)")
    assert np.allclose(got, [4.0, 6.0]), f"case 1 (planar arm): expected [4, 6], got {np.round(got, 3)}"

    # Case 2: the Panda's Jacobian at its home pose, a wrench of our choosing, exact torques.
    rng = np.random.default_rng(0)
    J7 = jacobian(panda_chain(load_panda()[0]), PANDA_HOME)
    wrench = np.array([5.0, -3.0, 8.0, 0.4, -0.2, 0.1])
    try:
        got = np.asarray(fn(J7, J7.T @ wrench), dtype=float)
    except np.linalg.LinAlgError as error:
        raise AssertionError("case 2 (Panda): J.T has 7 rows and 6 columns, so it has no inverse and np.linalg.solve "
                             "cannot be used; solve the seven equations in the least-squares sense") from error
    assert got.shape == (6,), f"for the Panda return six numbers (shape (6,)), got shape {got.shape}"
    assert np.allclose(got, wrench, atol=1e-6), f"case 2 (Panda, exact torques): expected {wrench}, got {np.round(got, 3)}"

    # Case 3: the same with noisy torques: seven equations, six unknowns, no exact solution.
    tau_noisy = J7.T @ wrench + 0.05 * rng.normal(size=7)
    got = np.asarray(fn(J7, tau_noisy), dtype=float)
    best = np.linalg.lstsq(J7.T, tau_noisy, rcond=None)[0]
    assert np.allclose(got, best, atol=1e-6), (
        "with noisy torques there is no exact solution: return the least-squares one, "
        "np.linalg.lstsq(J.T, tau_ext, rcond=None)[0]")
""",
    r"""
def hand_force_from_torques(J, tau_ext):
    # tau_ext = J.T @ F: n equations for m unknowns; least squares handles the square case and the redundant arm
    return np.linalg.lstsq(J.T, tau_ext, rcond=None)[0]
""", "hand_force_from_torques")

CELLS.append(md(r"""
This is how arms with torque sensors in their joints (the real Panda is one) notice that they have bumped into
something, and estimate how hard, with no force sensor at the wrist. Near a singularity the estimate loses a
direction: a push along a stretched-out arm loads no joint (its $J^\top F$ is zero), so no joint sensor can see it.
"""))

# ------------------------------------------------------------------------------------------------------ 7.2
CELLS.append(md(r"""
## 7.2 A spring at the hand: Cartesian PD through $J^\top$

If the motors can produce any force at the hand, let that force be the one a spring and a damper would produce,
had someone attached them between the hand and a target:

$$F = K\,e - D\,v, \qquad \tau = J^\top F + \text{bias}.$$

* $e$ is the pose error of Part 4, `pose_error(T, T_goal)`: three numbers of position error (target minus hand,
  metres) and three of orientation error (the rotation vector that turns the hand onto the target, radians), in
  world axes.
* $v = J \dot q$ is the hand's twist, so $-D\,v$ is a damper between the hand and the world.
* The bias term is the gravity (and Coriolis) compensation of Part 6: without it the spring would have to carry
  the arm's weight and the hand would sag.

This is the PD controller of Part 6 with the error measured at the hand instead of at the joints. Notice what
is missing: **no inverse kinematics**. The controller never works out which joint angles put the hand on the
target. It only asks, at every instant, "which way is the target from the hand?", and $J^\top$ turns the pull
into torques.

The robot is the Panda with torque motors (`load_panda(torque_control=True)`, as in Part 6), run by `simulate`,
which calls our controller every 2 ms and clips its torques to the motors' limits. The target is 10 cm in front
of the hand, 20 cm to the side and 10 cm lower, with the same orientation.

The gains: if the hand were a point mass $m$, a spring $K = m\omega^2$ with a damper $D = 2m\omega$ would bring it
to the target without overshoot, at the natural frequency $\omega$ (Part 6). We take $\omega = 7$ rad/s and guess
$m = 4$ kg (and 0.4 kg·m² for turning the hand).
"""))

CELLS.append(code(r"""
model, data = load_panda(torque_control=True)
chain = panda_chain(model)                                         # the kinematic chain of Part 3: fk, jacobian
T_home = fk(chain, PANDA_HOME)[1]                                  # the hand's pose at the start
T_goal = T_home.copy()
T_goal[:3, 3] += [0.10, 0.20, -0.10]

def cartesian_pd(K, D, T_goal):
    '''A controller for simulate: a spring K and a damper D between the hand and T_goal, through J.T.'''
    def controller(model, data, t):
        q, qd = data.qpos[:7], data.qvel[:7]
        J = jacobian(chain, q)
        e = pose_error(fk(chain, q)[1], T_goal)                    # (6,) position error, then rotation vector
        F = K * e - D * (J @ qd)                                   # the wrench of the spring and the damper
        return J.T @ F + mj_bias(model, data)[:7]
    return controller

def hand_path(log, every=10):
    '''(N, 3) positions of the hand along a simulation log.'''
    return np.array([fk(chain, q)[1][:3, 3] for q in log["q"][::every]])

def bend(path, start, goal):
    '''Largest distance (m) of a path from the straight line between start and goal.'''
    along = (goal - start) / np.linalg.norm(goal - start)
    offset = path - start
    return np.linalg.norm(offset - np.outer(offset @ along, along), axis=1).max()

omega, mass = 7.0, np.array([4.0, 4.0, 4.0, 0.4, 0.4, 0.4])        # rad/s; a guess of what the hand weighs (kg, kg·m²)
K = mass * omega**2                                                # N/m for position, N·m/rad for orientation
D = mass * 2 * omega                                               # N·s/m, N·m·s/rad
print("K =", K.round(1), "  D =", D.round(1))
log_pd = simulate(model, data, cartesian_pd(K, D, T_goal), 2.5)
path_pd = hand_path(log_pd)

e_end = pose_error(fk(chain, log_pd["q"][-1])[1], T_goal)
print(f"after 2.5 s: position error {1000 * np.linalg.norm(e_end[:3]):.1f} mm, orientation error {np.rad2deg(np.linalg.norm(e_end[3:])):.2f}°")
print("largest torque asked of each motor, as a fraction of its limit:", (np.abs(log_pd["tau"]).max(axis=0) / PANDA_TORQUE_LIMITS).round(2))
print(f"the hand's path leaves the straight line by up to {100 * bend(path_pd, T_home[:3, 3], T_goal[:3, 3]):.1f} cm")
"""))

CELLS.append(code(r"""
def plot_paths(paths, title):
    '''The hand's path seen from above (x, y) and from the front (y, z), with the straight line to the target.'''
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for ax, (a, b), names in zip(axes, [(1, 0), (1, 2)], [("y (m)", "x (m)"), ("y (m)", "z (m)")]):
        ax.plot([T_home[a, 3], T_goal[a, 3]], [T_home[b, 3], T_goal[b, 3]], ls="--", color=MUTED, label="straight line")
        for k, (name, path) in enumerate(paths.items()):
            ax.plot(path[:, a], path[:, b], color=PALETTE[k], label=name)
        ax.plot(T_home[a, 3], T_home[b, 3], "o", color=INK2)
        ax.plot(T_goal[a, 3], T_goal[b, 3], "*", color=PALETTE[3], ms=14)
        ax.set_aspect("equal")
        finish(ax, None, *names, legend=False)
    axes[0].set_title(title + ": from above")
    axes[1].set_title("from the front")
    axes[1].legend(loc="lower left")
    plt.tight_layout(); plt.show()

plot_paths({"spring at the hand (J.T)": path_pd}, "Hand path")
"""))

CELLS.append(md(r"""
**What to notice.** The hand arrives: the printed position error is a small fraction of a millimetre, and no
motor reached its limit (the fifth, a wrist motor that can give 12 N·m, came closest). But the path (dot to star)
is not the straight line a spring between two points suggests. It bulges to one side by the printed number of
centimetres.

The spring does pull straight at the target. What it pulls on is not a point mass. The hand is the end of a chain
of heavy links, and a chain of links does not accelerate in the direction it is pulled. That inertia is the
largest cause of the bend, though not the only one. The next section measures it, cancels it, and finds the rest.
"""))

# ------------------------------------------------------------------------------------------------------ 7.3
CELLS.append(md(r"""
## 7.3 Operational-space control

**How does the hand respond to a force?** Take the arm at rest and apply a wrench $F$ at the hand. The joints feel
$J^\top F$ and accelerate by $\ddot q = M^{-1} J^\top F$ (the manipulator equation with gravity compensated), so
the hand accelerates by

$$a = J\,\ddot q = \underbrace{J\,M^{-1} J^\top}_{\Lambda^{-1}}\,F .$$

Compare with $a = F/m$ for a point mass. The matrix $\Lambda = (J M^{-1} J^\top)^{-1}$ plays the role of the mass:
it is the **task-space inertia**, the inertia the hand appears to have. It is a matrix, so the hand is heavier in
some directions than in others, and a push generally produces an acceleration that is *not parallel to the push*.
It also changes with the arm's pose.

The two-link arm shows this in the plane. In the cell below, a 1 N force is applied to the tip in every direction
(the grey circle, drawn to the scale 1 N = 0.25 m), and the resulting acceleration of the tip is plotted the same
way (1 m/s² = 0.25 m).
"""))

CELLS.append(code(r"""
fig, axes = plt.subplots(1, 3, figsize=(11, 3.9), sharey=True)
angles = np.linspace(0, 2 * np.pi, 121)
unit_forces = np.stack([np.cos(angles), np.sin(angles)])           # unit forces in every direction, one per column
scale = 0.25
for ax, elbow_deg in zip(axes, [30, 90, 150]):
    q_arm = np.array([np.deg2rad(20), np.deg2rad(elbow_deg)])
    points = fk_planar(q_arm, arm2_lengths)
    J2, M2 = jacobian_planar(q_arm, arm2_lengths), arm2_mass_matrix(q_arm, arm2)
    mobility = J2 @ np.linalg.solve(M2, J2.T)                      # J M⁻¹ Jᵀ: tip acceleration per unit force
    ax.plot(*points.T, "-o", color=INK2, lw=4, ms=8, mfc="white", mew=2)
    ax.plot(*(points[-1][:, None] + scale * unit_forces), color=MUTED, lw=1.2, label="force, 1 N in every direction")
    ax.plot(*(points[-1][:, None] + scale * mobility @ unit_forces), color=PALETTE[3], lw=2.2,
            label="the tip's acceleration")
    push = np.array([0.0, 1.0])                                    # one example: push straight up
    for vec, color in [(push, MUTED), (mobility @ push, PALETTE[3])]:
        ax.annotate("", xy=points[-1] + scale * vec, xytext=points[-1], arrowprops=dict(arrowstyle="-|>", color=color, lw=2))
    felt = [1 / (u @ mobility @ u) for u in np.eye(2)]             # mass felt along x and along y
    ax.set(xlim=(-0.8, 2.6), ylim=(-0.6, 2.3), aspect="equal")
    ax.text(0.97, 0.04, f"the tip feels\n{felt[0]:.1f} kg along x\n{felt[1]:.1f} kg along y", transform=ax.transAxes, ha="right", color=INK2)
    finish(ax, f"elbow at {elbow_deg}°", "x (m)", None, legend=False)
axes[0].set_ylabel("y (m)")
axes[0].legend(loc="upper left")
plt.tight_layout(); plt.show()
"""))

CELLS.append(md(r"""
**What to notice.** A circle of forces becomes an ellipse of accelerations. The tip is easy to accelerate across
the last link (little more than that link has to swing) and hard to accelerate along the arm (the whole arm
has to move). The two arrows show one push, straight up, and the acceleration it causes: they point in different
directions, except when the push happens to lie along an axis of the ellipse. The text in each panel gives the
"mass" the tip seems to have along x and along y, $1 / (u^\top \Lambda^{-1} u)$ for a unit direction $u$: it changes several
fold from pose to pose. A spring that pulls on such a tip does not move it along the line of the pull.

**Cancel it.** The idea is the one behind computed torque in Part 6, moved to the hand. Decide the acceleration
$a$ the hand should have; the wrench that produces it is $F = \Lambda\,a$; send it through $J^\top$:

$$\tau = J^\top \Lambda\, a + \text{bias}, \qquad a = k_p\,e - k_d\,v .$$

If that works, each direction of the hand's error obeys $\ddot e + k_d \dot e + k_p e = 0$, the same unit-mass
spring-damper in every direction and in every pose, so the gains are chosen once, with no guess of a mass:
$k_p = \omega^2$ and $k_d = 2\omega$ give a critically damped response with natural frequency $\omega$. All
components of the error then shrink in proportion, which means the hand travels along the straight line to
the target. This is **operational-space control** (Khatib, 1987). The package's version:
"""))

CELLS.append(src("control", "task_inertia", "operational_space_torque"))

CELLS.append(md(r"""
The `damping` argument does for $\Lambda$ what it did for inverse kinematics in Part 4: near a singularity
$J M^{-1} J^\top$ loses rank and its inverse blows up, and adding $\lambda^2 I$ keeps it finite.

Be clear about what this function does before running it. It implements the law exactly as written above: the
wrench $\Lambda a$, sent through $J^\top$, plus whatever bias torques it is handed. We will hand it `mj_bias`. Two
things are therefore *not* in it, and the experiment below is about them: a term $\dot J \dot q$ that the complete
law has (derived after the run; the package function leaves it out and says so in a comment), and any force
of the model that `mj_bias` does not contain.

First, at the Panda's home pose: how heavy does the hand feel, and in which direction would it start to move
under each controller?
"""))

CELLS.append(code(r"""
model, data = load_panda(torque_control=True)
M = mj_mass_matrix(model, data)[:7, :7]                            # the arm's 7x7 mass matrix (Part 5)
J_home = jacobian(chain, PANDA_HOME)
mobility = J_home @ np.linalg.solve(M, J_home.T)                   # J M⁻¹ Jᵀ, 6x6
for name, u in zip("xyz", np.eye(3)):
    print(f"mass the hand feels along {name}: {1 / (u @ mobility[:3, :3] @ u):.1f} kg")
print(f"(the moving parts of the arm weigh {model.body_subtreemass[model.body('link1').id]:.1f} kg in total)")

def angle_between(a, b):
    return np.rad2deg(np.arccos(a @ b / (np.linalg.norm(a) * np.linalg.norm(b))))

e = pose_error(T_home, T_goal)
a_spring = mobility @ (K * e)                                      # acceleration under the spring of 7.2, at the start
a_osc = mobility @ task_inertia(J_home, M) @ (omega**2 * e)        # acceleration under operational-space control
print(f"\nangle between the hand's first acceleration and the direction to the target:")
print(f"  spring through J.T:        {angle_between(a_spring[:3], e[:3]):.1f}°")
print(f"  operational-space control: {angle_between(a_osc[:3], e[:3]):.1f}°")
"""))

CELLS.append(code(r"""
def operational_space(kp, kd, T_goal):
    '''A controller for simulate: the hand accelerates by kp e - kd v, whatever the arm's inertia.'''
    def controller(model, data, t):
        q, qd = data.qpos[:7], data.qvel[:7]
        J, M = jacobian(chain, q), mj_mass_matrix(model, data)[:7, :7]
        a = kp * pose_error(fk(chain, q)[1], T_goal) - kd * (J @ qd)
        return operational_space_torque(J, M, mj_bias(model, data)[:7], a)
    return controller

model, data = load_panda(torque_control=True)
log_osc = simulate(model, data, operational_space(omega**2, 2 * omega, T_goal), 2.5)   # the same omega as in 7.2
path_osc = hand_path(log_osc)
print("largest torque asked of each motor, as a fraction of its limit:", (np.abs(log_osc["tau"]).max(axis=0) / PANDA_TORQUE_LIMITS).round(2))
for name, path in [("spring through J.T", path_pd), ("operational-space control", path_osc)]:
    print(f"{name:26s} leaves the straight line by up to {100 * bend(path, T_home[:3, 3], T_goal[:3, 3]):.1f} cm")
plot_paths({"spring at the hand (J.T)": path_pd, "operational-space control": path_osc}, "Hand paths")
"""))

CELLS.append(md(r"""
**What to notice.** At the start, the spring of 7.2 accelerates the hand in a direction that is off by the
printed angle, and operational-space control accelerates it straight at the target (0°): at rest, the inertia is
cancelled exactly. But look at the whole motion. The path is different, and it is hardly straighter: both
controllers leave the line by about two centimetres.

So the promise of a straight line was not kept. There are two separate reasons, and they are of different
kinds.

**1. A term of the law that our function leaves out.** The derivation above was for an arm *at rest*. For a moving
arm, differentiate $v = J \dot q$: the hand's acceleration is $a = J \ddot q + \dot J \dot q$. The Jacobian itself
changes as the arm moves, and that contributes an acceleration no torque asked for. The complete
operational-space law accounts for it,

$$\tau = J^\top \Lambda\,(a - \dot J \dot q) + \text{bias},$$

and this is how textbooks state it. The package's `operational_space_torque` drops $\dot J \dot q$ to stay one line
long. This is not a model error: the model is perfect here, the law was incomplete. We can add the term from
outside, by subtracting $\dot J \dot q$ (a finite difference of `jacobian` along the motion) from the acceleration we
ask for.

**2. A force the model has that `mj_bias` does not report.** This Panda model has joint damping,
`model.dof_damping`, 1 N·m·s/rad in every joint: a passive force in `qfrc_passive`, not part of
`qfrc_bias`/`mj_bias`. MuJoCo's equation of motion is
$M\ddot q + \texttt{qfrc\_bias} = \texttt{qfrc\_passive} + \texttt{qfrc\_actuator}$ (plus constraint forces),
and "cancel the bias" cancels only the second term. Section 6.5 found the same for computed torque in joint
space, where the cure is to add `dof_damping * qvel` to the bias.

Here that cure needs one refinement. Adding $D \dot q$ in *every* joint direction would also cancel the damping of
the elbow's spare motion, which no part of this controller looks after: the arm would never come to rest. So we
compensate only the part of the damping torque that reaches the hand, $J^\top \Lambda\, J M^{-1} D \dot q$ (the
wrench that cancels the hand acceleration $J M^{-1} D \dot q$ which the damping causes), and leave the rest of the
damping to do its work. Section 7.4 gives this split a name.
"""))

CELLS.append(code(r"""
def operational_space_full(kp, kd, T_goal):
    '''Operational-space control that also accounts for J̇ q̇ and for the joint damping that reaches the hand.'''
    def controller(model, data, t):
        q, qd = data.qpos[:7], data.qvel[:7]
        J, M = jacobian(chain, q), mj_mass_matrix(model, data)[:7, :7]
        Jdot_qd = (jacobian(chain, q + 1e-6 * qd) - J) @ qd / 1e-6            # J̇ q̇: how J changes along the motion
        a = kp * pose_error(fk(chain, q)[1], T_goal) - kd * (J @ qd) - Jdot_qd
        damping = model.dof_damping[:7] * qd                                  # D q̇: what the joints' damping takes away
        at_hand = J.T @ task_inertia(J, M) @ J @ np.linalg.solve(M, damping)  # Jᵀ Λ J M⁻¹ D q̇: its part that moves the hand
        return operational_space_torque(J, M, mj_bias(model, data)[:7], a) + at_hand
    return controller

model, data = load_panda(torque_control=True)
T_FULL = scaled(5.0, 1.0)                                                      # seconds simulated (fast mode: less)
log_full = simulate(model, data, operational_space_full(omega**2, 2 * omega, T_goal), T_FULL)
path_full = hand_path(log_full)
print(f"with both terms, the hand leaves the straight line by up to {1000 * bend(path_full, T_home[:3, 3], T_goal[:3, 3]):.2f} mm")
for t_check in [T_FULL / 2, T_FULL]:
    k = np.searchsorted(log_full["t"], t_check - 1e-9, side="right") - 1
    print(f"joint speed |q̇| at t = {log_full['t'][k]:.1f} s: {np.linalg.norm(log_full['qd'][k]):.4f} rad/s")
plot_paths({"spring at the hand (J.T)": path_pd, "operational-space control": path_osc,
            "the same, with both terms added": path_full}, "Hand paths")
"""))

CELLS.append(md(r"""
**What to notice.** With the two terms the path is straight to within the printed fraction of a millimetre:
the hand now does move like a unit mass on a spring. And the printed joint speeds show that the whole arm has
come to rest, elbow included, because the damping of the spare motion was left alone. (Try
`+ damping` in place of `+ at_hand`: the hand's path is as straight, and the joints keep drifting for as long
as you simulate.)

Two lessons, one for each cause. First, know what a library function computes: this one leaves out
$\dot J \dot q$, and `mj_bias` is not every force in the model. Second, cancelling dynamics is all or nothing in
its effect: cancelling most of them bought almost nothing here, cancelling all of them bought a straight line.
In simulation everything that reaches the hand can be cancelled. On a real arm the friction, the payload and the link inertias are
known to a few percent, so some bend always remains and the feedback gains have to absorb it.

The spring of 7.2 used no model of the inertia at all, and what it produced was a bent path, not a failure.
That robustness is why the simple law stays in use; it returns in 7.5 under its proper name.
"""))

# ------------------------------------------------------------------------------------------------------ 7.4
CELLS.append(md(r"""
## 7.4 Redundancy again: a posture in the null space

The hand's pose is six numbers and the Panda has seven joints. Part 4 met the consequence for velocities: there
is a one-parameter family of joint motions that leave the hand where it is (the elbow swings around the line
from shoulder to wrist), and the projector $I - J^+ J$ produced them. The controllers of 7.2 and 7.3 say nothing
about that spare motion. Whatever the elbow does is left to the joints' damping, which is why 7.3 took care not
to cancel all of it.

The same idea works for torques. Take any joint torque $\tau_0$, say a PD controller pulling the joints towards
a preferred posture, and remove from it the part that would accelerate the hand:

$$\tau = \tau_\text{task} + N\,\tau_0, \qquad N = I - J^\top \Lambda\, J M^{-1}.$$

Why this $N$: a torque $\tau_0$ accelerates the hand by $J M^{-1} \tau_0$. Applying $N$ first gives
$J M^{-1} N \tau_0 = (J M^{-1} - J M^{-1} J^\top \Lambda\, J M^{-1})\,\tau_0 = 0$, because
$J M^{-1} J^\top \Lambda = I$. The mass matrix appears because the question is about *accelerations*: which
torques leave the hand alone depends on how inertia spreads a torque through the arm. $N$ is called the
dynamically consistent null-space projector. Its complement, $I - N = J^\top \Lambda\, J M^{-1}$, keeps exactly the
part of a torque that does accelerate the hand: 7.3 applied it to the damping torque.
"""))

CELLS.append(src("control", "nullspace_projector"))

CELLS.append(code(r"""
model, data = load_panda(torque_control=True)
M, J_home = mj_mass_matrix(model, data)[:7, :7], jacobian(chain, PANDA_HOME)
N = nullspace_projector(J_home, M)
tau_0 = np.random.default_rng(0).normal(size=7) * 10               # any joint torque at all (N·m)
print("hand acceleration caused by tau_0:    ", (J_home @ np.linalg.solve(M, tau_0)).round(2))
print("hand acceleration caused by N @ tau_0:", (J_home @ np.linalg.solve(M, N @ tau_0)).round(6) + 0.0)
print("N @ N == N (a projector):", np.allclose(N @ N, N, atol=1e-6), "   rank of N:", np.linalg.matrix_rank(N, tol=1e-6))
"""))

CELLS.append(md(r"""
A random torque accelerates the hand by several m/s² and by tens of rad/s²; after projection, by nothing. $N$ has rank 1:
of the seven directions of joint torque, six move the hand, and one is left for anything else.

Now use it. The task: hold the hand at its home pose (operational-space control, as in 7.3). The second task: a
joint PD controller that pulls the arm towards a posture whose first and third joint angles swing back and forth
by 0.8 rad. Run it twice: once with the posture torque projected through $N$, once with it simply added.
"""))

CELLS.append(code(r"""
# 3 s simulated, with a clip: about 11 to 12 s on the build machine's CPU, under load (a laptop may differ)
def hold_hand_swing_elbow(project):
    '''Hold the hand at T_home; pull the joints towards a posture that swings. project: send the pull through N.'''
    def controller(model, data, t):
        q, qd = data.qpos[:7], data.qvel[:7]
        J, M = jacobian(chain, q), mj_mass_matrix(model, data)[:7, :7]
        a = 100.0 * pose_error(fk(chain, q)[1], T_home) - 20.0 * (J @ qd)
        tau_task = operational_space_torque(J, M, mj_bias(model, data)[:7], a)
        swing = 0.8 * np.sin(2 * np.pi * t / 3.0)
        q_posture = PANDA_HOME + swing * np.array([1.0, 0, -1.0, 0, 0, 0, 0])
        tau_posture = pd_torque(q, qd, q_posture, 0.0, 60.0, 10.0)             # the joint PD of Part 6
        return tau_task + (nullspace_projector(J, M) @ tau_posture if project else tau_posture)
    return controller

def free_camera(lookat, distance, azimuth, elevation):
    '''A camera for render and simulate that looks at the point `lookat` from the given distance and angles.'''
    camera = mujoco.MjvCamera()
    camera.lookat[:] = lookat
    camera.distance, camera.azimuth, camera.elevation = distance, azimuth, elevation
    return camera

model, data = load_panda(torque_control=True)
T_NULL = scaled(3.0, 0.75)                                                      # seconds simulated (fast mode: less)
log_null = simulate(model, data, hold_hand_swing_elbow(project=True), T_NULL, record_fps=CLIP_FPS,
                    camera=free_camera([0.2, 0.0, 0.45], 1.25, 160, -12))
show_video(log_null["frames"], fps=CLIP_FPS, width=480)
"""))

CELLS.append(code(r"""
model, data = load_panda(torque_control=True)
log_added = simulate(model, data, hold_hand_swing_elbow(project=False), T_NULL)

fig, ax = plt.subplots(figsize=(8, 3.4))
for k, (name, log) in enumerate([("posture torque projected through N", log_null), ("posture torque simply added", log_added)]):
    drift = np.linalg.norm(hand_path(log, every=5) - T_home[:3, 3], axis=1)
    ax.plot(log["t"][::5], 1000 * drift, color=PALETTE[k], label=name)
    elbow = np.array([fk(chain, q)[0][3][:3, 3] for q in log["q"][::25]])       # the origin of joint 4: the elbow
    print(f"{name:36s}: hand moves by up to {1000 * drift.max():5.1f} mm, while the elbow travels {100 * np.ptp(elbow[:, 1]):.0f} cm sideways")
finish(ax, "How far the hand is from where it should stay", "time (s)", "distance (mm)")
plt.show()
"""))

CELLS.append(md(r"""
**What to notice.** In the clip the elbow sweeps from side to side while the gripper stays where it is. The
numbers: in both runs the elbow travels a similar distance, tens of centimetres. With the posture torque
projected through $N$ the hand moves by a few millimetres; with the torque simply added, the hand is dragged
several times farther, because the posture controller and the hand controller then fight.

The few millimetres that remain with $N$ are honest: $N$ removes the hand's *acceleration* caused by the posture
torque at each instant, with a hand controller that leaves out $\dot J \dot q$ and does not compensate the joint
damping (7.3 again). The moving arm
disturbs the hand a little, and the hand controller's feedback pulls it back.

What is a posture task good for? Keeping the elbow away from obstacles and the joints away from their limits,
holding a comfortable pose for the next motion, and, on a humanoid (Part 21), stacking tasks by priority: feet
first, then balance, then hands, each in the null space of the ones before it.
"""))

CELLS += quiz_cells("7.2",
    "The controller of 7.4, tau = tau_task + N @ tau_0, is moved to an arm with six joints that holds its hand at a "
    "full pose (position and orientation), away from singularities. The posture torque tau_0 is computed as before. "
    "What does the term N @ tau_0 do on this arm?",
    ["Nothing: N is the zero matrix, because with six joints every joint torque accelerates the hand",
     "It moves the elbow as before, only more slowly, because one joint fewer shares the motion",
     "It disturbs the hand, because without a spare joint the projector can no longer separate the two tasks",
     "It passes through unchanged: for a square Jacobian N is the identity, so the posture controller takes over"], "A",
    "With six joints and six task directions J is square and, away from singularities, invertible. Then "
    "Λ = (J M⁻¹ Jᵀ)⁻¹ = J⁻ᵀ M J⁻¹, so Jᵀ Λ J M⁻¹ = I and N = I - I = 0. In words: every joint torque accelerates "
    "the hand, so the projector, whose one promise is that N @ tau_0 gives the hand no acceleration, can let nothing "
    "through. The rank of N is the number of joints minus the number of task directions: 1 on the Panda (the cell "
    "above printed it), 0 here. The posture is not followed more slowly, it is not followed at all; the hand is "
    "not disturbed, which is the point of N; and N is the identity only when there is no task (J with no rows). "
    "Give the arm a smaller task, say position only (three rows), and three directions of the null space come back.",
    shuffle=7)

# ------------------------------------------------------------------------------------------------------ 7.5
CELLS.append(md(r"""
## 7.5 Impedance control: choosing how the hand feels

So far a controller was judged by how well it reaches a target. Change the question: **what happens when
something pushes the hand?** A robot that touches the world needs a good answer to that, and the answer is a
design choice.

Look again at the law of 7.2, $\tau = J^\top (K e - D v) + \text{bias}$. At rest, with an external force
$F_\text{ext}$ on the hand, the forces at the hand must balance: $K e + F_\text{ext} = 0$. So the hand gives way
by

$$\Delta x = \frac{F_\text{ext}}{K}$$

and returns when the force goes away. The hand *is* a spring of stiffness $K$ as far as anything touching it can
tell, and $K$ is a number in the code. $K$ can be a different number along each axis: stiff along one, soft
along another. Controlling this relation between force and motion, instead of the position itself, is called
**impedance control** (Hogan, 1985), and the law is the package's `impedance_torque`. It is the controller of
7.2 with two additions: $K$ and $D$ may be full 6×6 matrices, and a posture torque can be passed in, which is
sent through the null-space projector of 7.4.
"""))

CELLS.append(src("control", "impedance_torque"))

CELLS.append(md(r"""
The experiment: hold the hand at its home pose with a stiffness of 1500 N/m along x, 400 N/m along y and
150 N/m along z. After half a second, push the hand with 6 N along each of the three axes at once
(`data.xfrc_applied` applies an external force to a body) and watch how far it gives way in each direction.

The damping is chosen as in Part 6, $D = 2\zeta\sqrt{K m}$ with $\zeta = 1$, using a round 4 kg for the mass the
hand feels (7.3 printed the real values, which depend on the direction).
"""))

CELLS.append(code(r"""
K_axes = np.array([1500.0, 400.0, 150.0, 40.0, 40.0, 40.0])        # stiff along x, soft along z
D_axes = 2 * np.sqrt(K_axes * np.array([4.0, 4.0, 4.0, 0.1, 0.1, 0.1]))  # critical damping: 4 kg, 0.1 kg·m² in rotation
push = np.array([6.0, 6.0, 6.0])                                   # newtons, along world x, y and z

def impedance_hold(K, D, push, T_goal=T_home, t_push=0.5):
    '''Hold the hand at T_goal with stiffness K and damping D; from t_push on, an external force pushes the hand.'''
    def controller(model, data, t):
        q, qd = data.qpos[:7], data.qvel[:7]
        J = jacobian(chain, q)
        data.xfrc_applied[model.body("hand").id, :3] = push if t >= t_push else 0.0
        return impedance_torque(J, pose_error(fk(chain, q)[1], T_goal), J @ qd, K, D, mj_bias(model, data)[:7])
    return controller

model, data = load_panda(torque_control=True)
log_push = simulate(model, data, impedance_hold(K_axes, D_axes, push), scaled(3.0, 1.5))
moved = hand_path(log_push, every=5) - T_home[:3, 3]

fig, ax = plt.subplots(figsize=(8, 3.6))
for i, name in enumerate("xyz"):
    ax.plot(log_push["t"][::5], 1000 * moved[:, i], color=PALETTE[i], label=f"{name}:  K = {K_axes[i]:.0f} N/m")
    ax.axhline(1000 * push[i] / K_axes[i], color=PALETTE[i], ls="--", lw=1)
ax.axvline(0.5, color=MUTED, lw=1)
finish(ax, "The hand gives way by F / K along each axis (dashed)", "time (s)", "displacement (mm)", legend=False)
ax.legend(loc="center right")
plt.show()
print("displacement at the end (mm):", (1000 * moved[-1]).round(1))
print("F / K (mm):                  ", (1000 * push / K_axes[:3]).round(1))
"""))

CELLS.append(md(r"""
**What to notice.** The same 6 N moves the hand by very different amounts along the three axes, and each
settles on its dashed line: the printed displacements equal $F/K$. Along x the hand feels like a stiff
spring, along z like a soft one, although it is the same arm and the same motors. The softer the axis, the
longer it takes to settle. One caveat about the dynamics: on the way to those lines the hand still has the arm's real, uneven
inertia (this law does not cancel it, 7.3), so the damping ratio differs somewhat between directions. The steady
state does not depend on the inertia at all.
"""))

CELLS += quiz_cells("7.3",
    "A robot believes a table top is at a height of 0.400 m; it really is at 0.405 m. The hand is commanded to "
    "rest exactly on the table as the robot believes it to be, once with a vertical stiffness of 200 N/m and once "
    "with 20 000 N/m (gravity is compensated in both). With how much force does the hand press on the table in "
    "the two cases?",
    ["1 N and 100 N", "0 N and 0 N", "100 N and 1 N", "The arm's weight in both cases"], "A",
    "The target is 5 mm below the real surface, the hand cannot get there, and the spring stays stretched by "
    "5 mm: F = K x 0.005 m, which is 1 N for the soft hand and 100 N for the stiff one. This is what low "
    "stiffness buys in contact: an error in the robot's knowledge of the world becomes a small force instead of "
    "a large one. Zero force would need a target exactly on the real surface; a 5 mm error is small, but a "
    "stiff spring multiplies it. '100 N and 1 N' has it backwards: a stiff spring pushes harder for the same "
    "stretch. The arm's weight never reaches the table, because the bias term holds it up; without gravity "
    "compensation it would.", shuffle=12)

# ------------------------------------------------------------------------------------------------------ 7.6
CELLS.append(md(r"""
## 7.6 Contact

Now the situation from the top of this Part. The scene gets a rigid slab, a table top, under the hand, and the
gripper holds a ball of 2 cm radius as a wiping pad, so that the contact is a single clean point right under
the hand's tool point. A touch sensor on the slab reports the force with which it is being pressed.

Two simplifications, both stated in the code: the slab is frictionless (`condim=1`, a wet table), and the force
is read from a simulated sensor that no real table has. With friction switched on (`condim=3`) the sliding ball
chatters against the slab, hopping on and off it. A lone block pressed down and dragged sideways hops the same
way, so this comes from MuJoCo's soft-contact model (the hops of Part 5.6), not from the arm or from impedance
control, and nothing below depends on it. With real friction $\mu$ the sliding hand would also trail its target,
by $\mu N / K$ for a normal force $N$.
"""))

CELLS.append(code(r"""
BALL = 0.02                                                        # radius of the ball in the gripper (m)

def panda_at_table(top=0.35):
    '''(model, data): the torque-controlled Panda holding a ball, above a rigid slab whose top is at height `top`.'''
    spec = panda_spec(torque_control=True)
    spec.body("hand").add_geom(type=mujoco.mjtGeom.mjGEOM_SPHERE, pos=[0, 0, 0.1034], size=[BALL, 0, 0],
                               mass=0.01, rgba=[0.95, 0.75, 0.1, 1])              # centred on the tool point 'tcp'
    slab = spec.worldbody.add_body(name="slab", pos=[0.45, 0, top - 0.02])
    slab.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.25, 0.3, 0.02], rgba=[0.6, 0.45, 0.3, 1],
                  condim=1, priority=1)                                           # condim=1: no friction
    slab.add_site(name="pad", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.25, 0.3, 0.03], rgba=[0, 0, 0, 0])
    spec.add_sensor(name="press", type=mujoco.mjtSensor.mjSENS_TOUCH, objtype=mujoco.mjtObj.mjOBJ_SITE, objname="pad")
    model = spec.compile()
    data = mujoco.MjData(model)
    data.qpos[:7] = PANDA_HOME
    mujoco.mj_forward(model, data)
    return model, data

def with_force_log(controller, forces):
    '''The same controller, which also appends the touch sensor's reading (N) to the list `forces` at every step.'''
    def wrapped(model, data, t):
        forces.append(data.sensordata[0])                          # the normal force, from the previous time step
        return controller(model, data, t)
    return wrapped

TOP = 0.35
z_touch = TOP + BALL                                               # height of the tool point when the ball touches
table_camera = free_camera([0.40, 0.0, 0.38], 1.25, 90, -15)   # a view from the side
model, data = panda_at_table(TOP)
show = render(model, data, table_camera)
plt.figure(figsize=(4.8, 3.6)); plt.imshow(show); plt.axis("off"); plt.show()
print(f"the tool point is {100 * (T_home[2, 3] - z_touch):.1f} cm above the height at which the ball touches the table")
"""))

CELLS.append(md(r"""
### A target inside the table

**The experiment.** The robot's model of the world is wrong by 3 cm: it believes the table is 3 cm lower than
it is. It lowers the hand at 5 cm/s towards where it thinks the surface is, so its target ends 3 cm *inside* the
real table. Two controllers follow that target:

* **Position control**, the way Part 6 did it: inverse kinematics turns the target poses into joint angles, and a
  stiff joint PD with gravity compensation tracks them.
* **Impedance control** with a soft vertical spring, 300 N/m.
"""))

CELLS.append(code(r"""
def descending_target(t, speed=0.05, start=0.03, depth=0.03):
    '''The hand's target pose: from `start` above the touching height, down at `speed`, to `depth` below it.'''
    T = T_home.copy()
    T[2, 3] = max(z_touch + start - speed * t, z_touch - depth)
    return T

# Inverse kinematics along the descent, each solution starting from the one before (Part 4).
t_way = np.linspace(0.0, 1.2, 25)
q_way = [ik_dls(chain, descending_target(0.0), PANDA_HOME)[0]]
for t in t_way[1:]:
    q_way.append(ik_dls(chain, descending_target(t), q_way[-1])[0])
q_way = np.array(q_way)
q_above = q_way[0]                                                 # joint angles with the ball 3 cm above the table

def position_control(kp, kd):
    '''Joint PD with gravity compensation (Part 6) tracking the joint angles of the descent.'''
    def controller(model, data, t):
        q_des = np.array([np.interp(t, t_way, q_way[:, i]) for i in range(7)])
        return pd_torque(data.qpos[:7], data.qvel[:7], q_des, 0.0, kp, kd) + mj_bias(model, data)[:7]
    return controller

def impedance_control(K, D, target):
    def controller(model, data, t):
        q, qd = data.qpos[:7], data.qvel[:7]
        J = jacobian(chain, q)
        return impedance_torque(J, pose_error(fk(chain, q)[1], target(t)), J @ qd, K, D, mj_bias(model, data)[:7])
    return controller

def run_at_table(controller, duration, top=TOP, **kwargs):
    '''Start with the ball 3 cm above the nominal table height, run the controller, return (log, force trace).'''
    model, data = panda_at_table(top)
    data.qpos[:7] = q_above
    mujoco.mj_forward(model, data)
    forces = []
    log = simulate(model, data, with_force_log(controller, forces), duration, **kwargs)
    return log, np.array(forces)

K_soft = np.array([300.0, 300.0, 300.0, 30.0, 30.0, 30.0])
D_soft = 2 * np.sqrt(K_soft * np.array([4.0, 4.0, 4.0, 0.1, 0.1, 0.1]))
log_stiff, force_stiff = run_at_table(position_control(1000.0, 60.0), 2.0)
log_soft, force_soft = run_at_table(impedance_control(K_soft, D_soft, descending_target), 2.0)
"""))

CELLS.append(code(r"""
fig, ax = plt.subplots(figsize=(8, 3.8))
ax.plot(log_stiff["t"], force_stiff, color=PALETTE[7], label="position control (stiff joint PD)")
ax.plot(log_soft["t"], force_soft, color=PALETTE[0], label="impedance control, 300 N/m")
ax.axvline(0.6, color=MUTED, lw=1)
ax.text(0.61, 0.93 * force_stiff.max(), "the target reaches the surface", color=MUTED, fontsize=9)
finish(ax, "Force on the table while the target moves 3 cm into it", "time (s)", "contact force (N)")
plt.show()

depth = z_touch - descending_target(10.0)[2, 3]                    # how far the final target is inside the table
for name, log, force in [("position control ", log_stiff, force_stiff), ("impedance control", log_soft, force_soft)]:
    sunk = 1000 * (z_touch - fk(chain, log["q"][-1])[1][2, 3])
    print(f"{name}: largest force {force.max():6.1f} N, at the end {force[-1]:6.1f} N, ball pressed {sunk:.2f} mm into the slab,"
          f" motors at their limit {100 * np.mean(np.abs(log['tau']) >= PANDA_TORQUE_LIMITS - 1e-9):.0f}% of the time")
print(f"impedance control, predicted: K x depth = {K_soft[2]:.0f} N/m x {depth:.3f} m = {K_soft[2] * depth:.1f} N")
"""))

CELLS.append(md(r"""
**What to notice.** Both hands stop at the surface (the slab is rigid: MuJoCo lets the ball sink into it by
a fraction of a millimetre). Both traces start with the same short spike: the ball arrives at about 5 cm/s, and
stopping the moving hand takes a force that no controller gain decides. (The soft hand lands later because it
trails its target.) After that, the difference is the force. Under impedance control it climbs gently as the
target sinks and levels off at $K \times \text{depth}$, the printed 9 N: about the weight of a litre of
water, set by a number in the code. Under position control the force rises many times faster and ends many times
higher: the joint PD does not know or care that 3 cm of error cannot be removed, it converts it into as much
torque as its gains say.

A stiff joint controller is also a spring at the hand, just a very hard and oddly shaped one. Joint springs of
stiffness $k_q$ give the hand the compliance $J\,k_q^{-1} J^\top$ (a small joint give $\delta q = \tau / k_q$ moves
the hand by $J\,\delta q$, and $\tau = J^\top F$). The next cell compares that prediction with the experiment.
"""))

CELLS.append(code(r"""
J_end = jacobian(chain, log_stiff["q"][-1])
compliance = J_end @ J_end.T / 1000.0                              # J kq⁻¹ Jᵀ with kq = 1000 N·m/rad in every joint
stretch = fk(chain, log_stiff["q"][-1])[1][2, 3] - descending_target(10.0)[2, 3]   # how far the hand is from its target
print(f"vertical stiffness of the hand under the joint PD, predicted: {1 / compliance[2, 2]:6.0f} N/m")
print(f"measured, final force / distance from the target:             {force_stiff[-1] / stretch:6.0f} N/m")
print(f"the impedance controller's vertical stiffness:                {K_soft[2]:6.0f} N/m")
"""))

CELLS.append(md(r"""
The two numbers for the joint PD agree to within a few percent (the prediction assumes a pure vertical force and
small deflections), and both are roughly ten times the 300 N/m of the impedance controller. "Position control" and
"impedance control" are not two kinds of physics. They are two ends of one dial, and the impedance controller
lets you turn that dial separately for each direction of the hand.
"""))

CELLS += exercise_cells("7.2",
    r"""
### Exercise 7.2 · Pressing into something soft

The slab of this section is rigid, so the force on it was set by the hand's spring alone, $K \times
\text{depth}$. Most things a robot presses on give way too: a sponge, a cushion, a person's arm. Model such a
surface as a spring of its own: pressed in by $\delta$ metres along its normal, it pushes back with $K_s\,\delta$
newtons.

Implement `press_into_soft_surface(K_hand, K_surface, depth)` for the impedance controller of this section,
holding the ball above a horizontal soft surface, once everything has come to rest:

* `K_hand`: the hand's stiffness along world x, y and z, in N/m, shape `(3,)` (the translational part of the
  diagonal of $K$, like `K_soft[:3]`);
* `K_surface`: the surface's stiffness $K_s$ in N/m, one number. Its normal is world +z, and it pushes only
  along its normal (no friction, like the slab);
* `depth`: how far the hand's target lies below the point where the ball first touches the undeformed surface,
  in metres, a positive number.

Return the pair `(force, indentation)`: the force in N with which the ball presses on the surface (positive:
pressing down), and how far the surface is pressed in, in metres (positive). Gravity is compensated, as in the
experiments above.

Draw the two springs, the hand's and the surface's, and ask what they share at rest and what their stretches
add up to. The check then presses the Panda into a table top mounted on a spring and compares.
""",
    r"""
def press_into_soft_surface(K_hand, K_surface, depth):
    # YOUR CODE HERE: return (force, indentation)
    raise NotImplementedError
""",
    r"""
def _tests(fn):
    def call(K_hand, K_surface, depth):
        out = fn(np.array(K_hand, dtype=float), K_surface, depth)
        assert out is not None, "return the pair (force, indentation)"
        assert isinstance(out, (tuple, list)) and len(out) == 2, "return two things: the force, then the indentation"
        force, dent = (np.asarray(o, dtype=float) for o in out)
        assert not (force.shape == (3,) or dent.shape == (3,)), (
            "you returned one value per world axis. K_hand holds three stiffnesses, x, y and z; the surface pushes "
            "along its normal, world z, so only the hand's stiffness along z takes part")
        assert force.shape == () and dent.shape == (), (
            f"return two numbers, got shapes {force.shape} and {dent.shape}")
        return float(force), float(dent)

    # Case 1: the hand 1500, 400 and 300 N/m along x, y, z; a surface of 900 N/m; the target 2 cm deep.
    K_hand, K_s, depth = [1500.0, 400.0, 300.0], 900.0, 0.02
    force, dent = call(K_hand, K_s, depth)
    assert not (np.isclose(force, 0.005) and np.isclose(dent, 4.5)), "the order is (force, indentation)"
    assert not np.isclose(force, -4.5), "the force is positive when the ball presses down on the surface"
    assert not np.isclose(force, 300.0 * depth), (
        "that is K x depth, the force against a rigid table: here the surface gives way too, so the hand stops short "
        "of its target and its spring is stretched by less than the depth")
    assert not np.isclose(force, K_s * depth), (
        "that is the surface pressed in by the whole depth; the hand's spring gives way as well")
    assert not np.isclose(force, (300.0 + K_s) * depth), (
        "the stiffnesses were added, as for two springs side by side. These two are one behind the other: "
        "they carry the same force, and their stretches add up to the depth")
    assert not np.isclose(force, 1500.0 * K_s / (1500.0 + K_s) * depth), (
        "that uses the hand's stiffness along x. The surface's normal is world z: use K_hand[2]")
    assert not np.isclose(force, 400.0 * K_s / (400.0 + K_s) * depth), (
        "that uses the hand's stiffness along y. The surface's normal is world z: use K_hand[2]")
    assert np.isclose(force, 4.5), f"case 1: expected a force of 4.5 N, got {force:.4f} N"
    assert not np.isclose(dent, 0.015), (
        "that is how far the hand stops short of its target, the stretch of the hand's spring; the surface is "
        "pressed in by the rest of the depth")
    assert not np.isclose(dent, depth), "the surface is not pressed in by the whole depth: the hand gives way too"
    assert np.isclose(dent, 0.005), f"case 1: expected an indentation of 5.0 mm, got {1000 * dent:.3f} mm"

    # Case 2: a stiff hand on a soft cushion, and a nearly rigid table.
    force, dent = call([800.0, 900.0, 2000.0], 500.0, 0.03)
    assert np.isclose(force, 12.0) and np.isclose(dent, 0.024), (
        f"case 2 (hand 2000 N/m along z, surface 500 N/m, 3 cm): expected 12 N and 24 mm, got {force:.3f} N and "
        f"{1000 * dent:.3f} mm")
    force, dent = call([300.0, 300.0, 300.0], 1e9, 0.03)
    assert np.isclose(force, 9.0, rtol=1e-4) and dent < 1e-6, (
        "with a nearly rigid surface the answer must come back to the 9 N and the unmoved surface of the slab above")

    # On the robot: the slab of this section mounted on a vertical spring of 900 N/m, and the impedance controller
    # of this section with 300 N/m along z, lowering its target 2 cm below the touching height.
    spec = panda_spec(torque_control=True)
    spec.body("hand").add_geom(type=mujoco.mjtGeom.mjGEOM_SPHERE, pos=[0, 0, 0.1034], size=[BALL, 0, 0],
                               mass=0.01, rgba=[0.95, 0.75, 0.1, 1])
    plate = spec.worldbody.add_body(name="plate", pos=[0.45, 0, TOP - 0.02], gravcomp=1)     # its weight is carried
    plate.add_joint(name="spring", type=mujoco.mjtJoint.mjJNT_SLIDE, axis=[0, 0, 1], stiffness=900.0, damping=20.0)
    plate.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.25, 0.3, 0.02], rgba=[0.6, 0.45, 0.3, 1], condim=1,
                   priority=1, mass=1.0)
    model = spec.compile()
    data = mujoco.MjData(model)
    data.qpos[:7] = q_above                                                 # the ball 3 cm above the plate
    mujoco.mj_forward(model, data)
    K = np.array([1500.0, 400.0, 300.0, 40.0, 40.0, 40.0])
    D = 2 * np.sqrt(K * np.array([4.0, 4.0, 4.0, 0.1, 0.1, 0.1]))
    def controller(model, data, t):
        q, qd = data.qpos[:7], data.qvel[:7]
        J = jacobian(chain, q)
        target = descending_target(t, depth=0.02)
        return impedance_torque(J, pose_error(fk(chain, q)[1], target), J @ qd, K, D, mj_bias(model, data)[:7])
    log = simulate(model, data, controller, 2.5)
    pressed = -data.qpos[model.jnt_qposadr[model.joint("spring").id]]       # how far the plate went down (m)
    predicted_force, predicted_dent = call(K[:3], 900.0, 0.02)
    print(f"on the robot: force {900.0 * pressed:.2f} N, indentation {1000 * pressed:.2f} mm;   "
          f"your prediction: {predicted_force:.2f} N, {1000 * predicted_dent:.2f} mm")
    assert not log["diverged"], "the simulation diverged"
    assert abs(900.0 * pressed - predicted_force) < 0.03 * predicted_force, (
        "the robot's force differs from your prediction by more than 3%")
""",
    r"""
def press_into_soft_surface(K_hand, K_surface, depth):
    # Two springs one behind the other: the same force runs through both, and their stretches add up to the depth.
    #   force = K_z (depth - indentation) = K_surface indentation
    k = K_hand[2]                                                   # the surface pushes along world z
    indentation = k * depth / (k + K_surface)
    return K_surface * indentation, indentation
""", "press_into_soft_surface")

CELLS.append(md(r"""
The two springs act like one spring of stiffness $K_z K_s / (K_z + K_s)$, which is softer than either of them:
a soft hand presses gently on anything, and on a soft surface even a stiff hand cannot press harder than the
surface's own spring allows over the depth. Only against something rigid does the hand's stiffness alone set the
force, as for the slab.
"""))

CELLS.append(md(r"""
### Wiping: a force target along the normal, motion along the surface

For wiping, even a soft spring is the wrong tool along the vertical: the force it produces, $K \times
\text{depth}$, still depends on knowing where the table is. So take the spring away in that one direction and
command the force itself:

* along z: stiffness **zero**, a damper, and a constant downward force of 10 N added to the wrench;
* along x and y: a stiff spring (1500 N/m) to a target that slides 20 cm forwards and back;
* orientation: a spring that keeps the gripper pointing down.

Everything still goes through $J^\top$; the only change is the wrench. (This split, force along the surface's
normal and motion along the surface, is called hybrid force/motion control.)
"""))

CELLS.append(code(r"""
# 4 s simulated, with a clip: about 14 to 16 s on the build machine's CPU, under load (a laptop may differ)
F_PRESS = 10.0                                                     # the force target along the normal (N)

def wipe(model, data, t):
    q, qd = data.qpos[:7], data.qvel[:7]
    J = jacobian(chain, q)
    target = T_home.copy()
    target[0, 3] += 0.10 * (1 - np.cos(2 * np.pi * max(t - 1.0, 0.0) / 3.0))      # from t = 1 s: 20 cm out and back
    K = np.array([1500.0, 1500.0, 0.0, 60.0, 60.0, 60.0])                         # no spring along z
    D = np.array([80.0, 80.0, 200.0, 6.0, 6.0, 6.0])
    tau = impedance_torque(J, pose_error(fk(chain, q)[1], target), J @ qd, K, D, mj_bias(model, data)[:7])
    return tau + J.T @ np.array([0.0, 0.0, -F_PRESS, 0.0, 0.0, 0.0])              # press down with F_PRESS

T_WIPE = scaled(4.0, 2.0)                                          # seconds simulated (shorter in fast mode)
log_wipe, force_wipe = run_at_table(wipe, T_WIPE, record_fps=CLIP_FPS, camera=table_camera)
show_video(log_wipe["frames"], fps=CLIP_FPS, width=480)
"""))

CELLS.append(code(r"""
log_low, force_low = run_at_table(wipe, T_WIPE, top=TOP - 0.02)       # the same controller, the table 2 cm lower

fig, ax = plt.subplots(figsize=(8, 3.6))
ax.plot(log_wipe["t"], force_wipe, color=PALETTE[0], label=f"table top at {TOP:.2f} m")
ax.plot(log_low["t"], force_low, color=PALETTE[1], label=f"table top at {TOP - 0.02:.2f} m")
ax.axhline(F_PRESS, color=MUTED, ls="--", lw=1)
ax.axvline(1.0, color=MUTED, lw=1)
ax.text(1.03, 1.5, "the wiping motion starts", color=MUTED, fontsize=9)
finish(ax, "Contact force while wiping, for two table heights", "time (s)", "contact force (N)")
plt.show()

for name, log, force in [(f"top at {TOP:.2f} m", log_wipe, force_wipe), (f"top at {TOP - 0.02:.2f} m", log_low, force_low)]:
    wiping = log["t"] >= 1.5
    travel = np.ptp(hand_path(log)[:, 0])
    print(f"{name}: touches down at t = {log['t'][np.argmax(force > 0)]:.2f} s; while wiping the force stays between "
          f"{force[wiping].min():.1f} and {force[wiping].max():.1f} N (mean {force[wiping].mean():.1f} N); the hand travels {100 * travel:.0f} cm")
"""))

CELLS.append(md(r"""
**What to notice.** The controller is never told how high the table is. The hand sinks at a steady, damped speed
until the ball lands (later for the lower table), there is a short spike at touch-down, and from then on the
force sits near the 10 N target while the hand slides out and back: the printed range and mean, nearly the same
for both table heights. A position controller would need the table's height to better than a millimetre to do
that: in the first experiment, 3 cm of error cost it the force printed there.

The force is not exactly 10 N while the hand moves. This controller presses with an *open-loop* force: it
commands 10 N through $J^\top$ and never looks at the result, so whatever the model leaves out (the hand's
inertia as it speeds up and slows down, the joints' friction) shows up in the contact force. A real wiping
controller measures the force and corrects for the difference; that feedback loop is one line more, and
the first thing to try if you want to extend this section.
"""))

# ------------------------------------------------------------------------------------------------------ real robot
CELLS.append(md(r"""
## On a real robot

> **Torque-controlled and position-controlled arms.** Everything here assumed that the motors deliver the torque
> you command. Arms built for that (the Franka Panda, the KUKA iiwa) measure the torque in every joint and close
> a fast loop around it, because the gears' friction would otherwise swallow small commands. Most industrial
> arms accept only position or velocity commands. They get compliant behaviour the other way round, by
> **admittance control**: a force sensor at the wrist measures the push, a simulated spring-damper turns it
> into a motion, and the stiff position controller executes that motion. Impedance control measures motion and
> commands force; admittance control measures force and commands motion.
>
> **Stiffness has a ceiling.** In simulation you can type any $K$. On hardware, the delay of the control loop,
> the sensors' noise and the flexibility of the joints limit how stiff a stable virtual spring can be: for a
> Panda at 1 kHz, a few thousand N/m. Very low stiffness has the opposite problem: joint friction and model
> errors that a stiff spring would hide move the hand visibly.
>
> **Contact is where the model is worst.** The straight line of 7.3 needed the model to be right, and so does
> every $F/K$ here. Real controllers identify the payload, compensate friction, and above all keep the
> feedback: measured force, measured position.
>
> **Singularities.** $J^\top$ never fails, but near a singular pose the hand cannot produce force in one direction
> and $\Lambda$ grows without bound. Real controllers damp $\Lambda$ (as `task_inertia` does) and keep the arm away
> from such poses with a posture task. Damping makes $\Lambda$ finite, not small: close to a singular pose the
> damped law still asks for very large torques to move the hand along the direction it can hardly move in, and
> the motors end up at their limits.
>
> **Safety.** A soft hand is what makes it acceptable for people to work next to an arm, and the torque sensors
> that make impedance control possible also detect collisions (Exercise 7.1).
>
> **Where you will meet it again.** In the field, the standard action space for learned manipulation policies is
> a target pose for the hand, a few times per second, handed to a controller of exactly this kind running at
> 500 to 1000 Hz. Libraries: `franka_ros` and `libfranka` ship a Cartesian impedance controller; `robosuite`
> calls its version `OSC_POSE`; Drake and Pinocchio compute $M$, $J$ and the bias terms for any robot. This
> course's own tabletop task (Parts 16 to 19) takes a simpler road: each action moves a target for the hand,
> `ik_dls` of Part 4 turns it into joint angles, and joint position servos track them, a joint PD with the
> gravity torque folded into its target, as in Part 6.
"""))

# ------------------------------------------------------------------------------------------------------ takeaways
CELLS.append(md(r"""
## Takeaways

* **$\tau = J^\top F$.** The Jacobian carries joint velocities out to the hand; its transpose carries forces at the
  hand back to the joints. It needs no inverse, so it works for any number of joints and in any pose.
* A spring and a damper at the hand, $\tau = J^\top(K e - D v) + \text{bias}$, move the hand to a target with no
  inverse kinematics. The path bends, because the hand's apparent inertia $\Lambda = (J M^{-1} J^\top)^{-1}$
  differs from direction to direction.
* **Operational-space control** multiplies the desired acceleration by $\Lambda$ and makes the hand move like a
  unit mass, provided everything is cancelled: the complete law includes $-\dot J \dot q$, and every force of the
  model has to be in the bias (joint damping is not in `mj_bias`).
* Spare joints carry a second task: $\tau = \tau_\text{task} + N \tau_0$ with $N = I - J^\top \Lambda J M^{-1}$ moves
  the elbow without accelerating the hand.
* **Impedance control** is a change of goal: design how the hand responds to forces. At rest it gives way by
  $F/K$, with a $K$ you choose for each axis.
* In contact, stiffness multiplies every error in the robot's knowledge of the world into force. Be stiff where
  you need accuracy and soft, or force-controlled, where you touch.

| Controller | Torque | Needs | Use it for |
|---|---|---|---|
| Joint PD + gravity (Part 6) | $k_p(q_\text{des} - q) - k_d \dot q + g$ | inverse kinematics | free motion to joint targets |
| Cartesian PD / impedance | $J^\top (K e - D v) + \text{bias}$ | $J$ | contact, compliance, safe interaction |
| Operational space | $J^\top \Lambda (k_p e - k_d v - \dot J \dot q) + \text{bias} + \text{joint damping at the hand}$ | $J$, $M$ | accurate, straight hand motion |
| + null-space posture | $\ldots + N \tau_0$ | $J$, $M$ | redundant arms: elbow, joint limits |
| Hybrid force/motion | $J^\top(K e - D v + F_\text{des}) + \text{bias}$, $K = 0$ along the normal | $J$ | wiping, polishing, insertion |

**Next: Part 8, optimal control: LQR and iLQR.** Every controller so far came with numbers that were chosen by
hand: $k_p$ and $k_d$, $K$ and $D$, the posture gains. They worked because each direction could be tuned on its
own, as a spring and a damper. On a system where everything is coupled and there are fewer motors than things to
control (the cart-pole of Part 5), that stops working. Part 8 replaces "choose the gains" by "choose a cost" and
lets the mathematics produce the gains.
"""))
