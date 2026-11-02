"""Part 4 · Jacobians and inverse kinematics.  From "where is the hand?" to "which joint angles put it there?"."""
from common import md, code, src, video, quiz_cells, exercise_cells

PART = 4
CELLS = []

# ------------------------------------------------------------------------------------------------------ header
CELLS.append(md(r"""
---
# Part 4 · Jacobians and inverse kinematics

Forward kinematics (Part 3) answers "the joints are at these angles; where is the hand?". A robot that has to
pick something up needs the question the other way round: "the cup is *there*; which joint angles put the hand
on it?". That is **inverse kinematics** (IK), and it is harder than it looks. Forward kinematics is one formula
with one answer. Inverse kinematics can have two answers, or sixteen, or infinitely many, or none, and for most
arms there is no formula at all.

The tool that makes it tractable is the **Jacobian**: the matrix that says how the hand moves when each joint
moves a little. With it, IK becomes something you already know well from machine learning, an iterative
optimisation: measure the error at the hand, convert it into a small change of the joints, repeat.

**What you build**

* The exact solution for the two-link arm, and why it has two answers.
* The Jacobian of an arm, read as a picture: *column $i$ is the velocity of the hand when joint $i$ alone
  turns*.
* Singularities, where the hand loses a direction of motion, and the manipulability ellipse that shows them
  coming.
* Three ways to run IK as an iteration (Jacobian transpose, pseudo-inverse, damped least squares), and what goes
  wrong with the first two.
* Position-and-orientation IK for the 7-joint Panda, tracing a circle in MuJoCo, and the freedom a seventh joint
  leaves over: the null space.

This is also where a thread of the course starts: **your controller becomes the teacher**. The IK solver of this
Part is what later drives the scripted expert that demonstrates pick-and-place to the learned policies of
Parts 16 to 19.

**Notation.** $q$ is the vector of joint angles (the configuration), in radians, each measured counter-clockwise
from the previous link. $x$ is where the hand is (task space): a position in metres for the planar arm, a full
pose for the Panda. $x = f(q)$ is forward kinematics, $J$ is its Jacobian, and $e$ is the error between where the
hand should be and where it is.
"""))

CELLS.append(video(4))

CELLS.append(md(r"""
This Part stands on Parts 2 and 3. The next cell imports the functions it needs from them, so that the Part also
runs on its own after a kernel restart, and sets up the planar arm used throughout: two links, 1 m and 0.8 m.
"""))

CELLS.append(code(r"""
from r101.geometry import make_T, exp_so3, log_so3, rotz       # Part 2
from r101.kinematics import fk_planar, Chain, fk               # Part 3
from r101.robots import load_panda, panda_chain, PANDA_HOME
from r101.plot2d import draw_planar_arm                         # the planar arm, drawn as in Parts 1 and 3

links = np.array([1.0, 0.8])                                 # link lengths of this Part's planar arm, in metres
TIP = PALETTE[3]                                               # the hand is drawn in yellow, here and in the video
"""))

# ------------------------------------------------------------------------------------------------------ 4.1
CELLS.append(md(r"""
## 4.1 The two-link arm has an exact answer (two of them)

For two links the inverse problem can be solved with school geometry. The base, the elbow and the target form a
triangle whose three sides are known: the two links, $l_1$ and $l_2$, and the distance $d$ from the base to the
target $(x, y)$. The law of cosines gives the angle at the elbow. Written with the joint angle $q_2$ (the
*bend* of the elbow, zero when the arm is straight):

$$d^2 = x^2 + y^2 = l_1^2 + l_2^2 + 2\,l_1 l_2 \cos q_2
\qquad\Longrightarrow\qquad
\cos q_2 = \frac{x^2 + y^2 - l_1^2 - l_2^2}{2\,l_1 l_2}.$$

A cosine does not tell you the sign of its angle, so there are two elbows: $q_2 = \pm\arccos(\ldots)$. For
each, the shoulder angle is the direction of the target minus the angle between the first link and the
base-to-tip line:

$$q_1 = \operatorname{atan2}(y, x) - \operatorname{atan2}\big(l_2 \sin q_2,\ l_1 + l_2 \cos q_2\big).$$

If the right-hand side of the cosine equation is outside $[-1, 1]$, no triangle exists: the target is further
than $l_1 + l_2$ or closer than $|l_1 - l_2|$, and there is no solution.
"""))

CELLS.append(src("kinematics", "ik_planar_2link"))

CELLS.append(code(r"""
target = np.array([1.2, 0.9])
q_plus, q_minus = ik_planar_2link(target, links, elbow=+1), ik_planar_2link(target, links, elbow=-1)
for name, q in [("elbow = +1", q_plus), ("elbow = -1", q_minus)]:
    print(f"{name}:  q = {np.rad2deg(q).round(1)} degrees   ->  fk_planar puts the tip at {fk_planar(q, links)[-1].round(6)}")
print("a target 2.5 m from the base:", ik_planar_2link([2.0, 1.5], links))

fig, ax = plt.subplots(figsize=(5.2, 5.0))
ring = np.linspace(0, 2 * np.pi, 200)
for radius in (links.sum(), abs(links[0] - links[1])):           # the edges of the workspace (Part 3)
    ax.plot(radius * np.cos(ring), radius * np.sin(ring), color=MUTED, lw=1, ls="--")
draw_planar_arm(ax, q_plus, links, PALETTE[0], label="elbow = +1  (q2 > 0)")
draw_planar_arm(ax, q_minus, links, PALETTE[1], label="elbow = -1  (q2 < 0)")
ax.plot(*target, "x", color=INK, ms=11, mew=2.5, zorder=6)
ax.set(xlim=(-1.9, 1.9), ylim=(-1.9, 1.9), aspect="equal")
finish(ax, "One target, two sets of joint angles", "x (m)", "y (m)", legend=False)
ax.legend(loc="lower left")
plt.show()
"""))

CELLS.append(md(r"""
**What to notice**

* Both sets of angles put the tip on the target; forward kinematics confirms it. The two arms are mirror
  images of each other in the line from the base to the target, and the two values of $q_2$ printed above are
  equal and opposite. The shoulder angles are not: $q_1$ has to change to compensate.
* The target at 2.5 m returns `None`. The dashed circles are the edges of the workspace from Part 3: outside
  the outer one (or inside the inner one) there is no answer.
* So even the simplest arm shows the character of the inverse problem: **several answers, or none**. Which of the
  two a robot should use depends on things the formula knows nothing about (where the obstacles are, where the
  arm is now).

The next cell slides the target outwards along a ray and watches the two answers.
"""))

CELLS.append(code(r"""
direction = target / np.linalg.norm(target)
for distance in [1.0, 1.5, 1.75, 1.79, 1.8]:
    q_up, q_down = (ik_planar_2link(distance * direction, links, elbow=s) for s in (+1, -1))
    print(f"target {distance:.2f} m away:   q2 = {np.rad2deg(q_up[1]):6.1f}°  or {np.rad2deg(q_down[1]) + 0.0:6.1f}°")
"""))

CELLS.append(md(r"""
As the target approaches the edge of the workspace at 1.8 m, the two elbows close up, and on the edge they
are the same straight arm. A configuration where two solutions merge into one is special; section 4.3 gives
it a name.

Closed-form solutions like this exist for a few arm designs (most six-joint industrial arms are built so that
one exists). For a general arm there is none, and the rest of this Part builds the method that works for
every arm. It starts from a different question: not "where is the hand?", but "which way does it move?".
"""))

# ------------------------------------------------------------------------------------------------------ 4.2
CELLS.append(md(r"""
## 4.2 Velocity kinematics: the Jacobian

Hold the arm in some pose and turn **only joint 1**, slowly. Everything beyond joint 1 swings around it as
one rigid piece, so the tip moves on a circle centred on joint 1: its velocity is at right angles to the line
$r_1$ from joint 1 to the tip, and its speed is the length of $r_1$ times the joint's rate. Now turn **only
joint 2**: the tip circles joint 2, at right angles to $r_2$, the line from joint 2 to the tip.

Turning a vector $r = (r_x, r_y)$ by a quarter turn counter-clockwise gives $(-r_y, r_x)$. (In 3-D notation
this is $\hat z \times r$: the joint's axis crossed with the lever arm. Section 4.5 uses that form.) So

$$\dot x \;=\; \underbrace{\begin{pmatrix} | & | \\ \hat z \times r_1 & \hat z \times r_2 \\ | & | \end{pmatrix}}_{J(q)}
\begin{pmatrix}\dot q_1 \\ \dot q_2\end{pmatrix}.$$

That matrix is the **Jacobian** of the arm. It is the same object as the Jacobian in calculus,
$J_{ij} = \partial f_i / \partial q_j$ with $f$ the forward kinematics, and the same reading rule as for the
rotation matrices of Part 2 applies: look at the columns. **Column $i$ is the velocity of the tip when joint
$i$ turns at one radian per second and the others hold still.** Its units are metres per radian.

The Jacobian depends on the pose: move the arm and both lever arms change. `jacobian_planar` builds it from
the lever arms, for any number of links. `numeric_jacobian` builds the same matrix with no geometry at all, by
nudging each joint in turn and watching the tip (the finite-difference check you would use on a gradient).
"""))

CELLS.append(src("kinematics", "jacobian_planar", "numeric_jacobian"))

CELLS.append(code(r"""
q = np.deg2rad([30.0, 70.0])
J = jacobian_planar(q, links)
print("J =\n", J.round(3))
print("matches finite differences:", np.allclose(J, numeric_jacobian(lambda x: fk_planar(x, links)[-1], q), atol=1e-6))

fig, ax = plt.subplots(figsize=(5.6, 5.0))
points = draw_planar_arm(ax, q, links)
tip = points[-1]
for i in range(2):
    ax.plot(*np.array([points[i], tip]).T, color=PALETTE[i], lw=1.2, ls="--")              # the lever arm r_i
    ax.annotate("", xy=tip + J[:, i], xytext=tip, arrowprops=dict(arrowstyle="->", color=PALETTE[i], lw=2.5))
    ax.plot([], [], color=PALETTE[i], label=f"column {i + 1} = ({J[0, i]:.2f}, {J[1, i]:.2f}): joint {i + 1} turning alone")
ax.set(xlim=(-1.3, 1.9), ylim=(-0.3, 2.4), aspect="equal")
finish(ax, "The columns of J, drawn at the tip (dashed: the lever arms)", "x (m)", "y (m)", legend=False)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14))
plt.show()
"""))

CELLS.append(md(r"""
Each arrow is at right angles to its dashed lever arm and exactly as long. (The lever arm of joint 2 is the
second link itself.) The arrow of joint 1 is the longer one because joint 1 is further from the tip. Both arrows
point the way a counter-clockwise turn of their joint carries the tip.

A velocity is a statement about an instant. For IK what matters is the version for small *finite* moves:
$\Delta x \approx J\,\Delta q$. The next cell checks how small "small" has to be.
"""))

CELLS.append(code(r"""
def tip_of(q):
    return fk_planar(q, links)[-1]

q = np.deg2rad([30.0, 70.0])                                  # the pose of the figure above
J = jacobian_planar(q, links)

for size in [0.01, 0.1, 0.5]:
    dq = size * np.array([0.8, -0.6])                         # a joint move of `size` radians in total
    actual, predicted = tip_of(q + dq) - tip_of(q), J @ dq
    off = np.linalg.norm(actual - predicted) / np.linalg.norm(actual)
    print(f"|dq| = {size:4.2f} rad:   the tip moves {actual.round(4)},   J dq = {predicted.round(4)},   off by {100 * off:4.1f}%")
"""))

CELLS.append(md(r"""
**What to notice.** For a joint move of 0.01 rad (about half a degree) the linear prediction is right to a
fraction of a percent. The error grows in proportion to the size of the move, and at half a radian the
prediction is visibly wrong. **The Jacobian is a local map**: it describes the arm near one pose, and it has
to be recomputed after every move. Any method built on it must take small steps.
"""))

# ------------------------------------------------------------------------------------------------------ 4.3
CELLS.append(md(r"""
## 4.3 Singularities and the manipulability ellipse

The Jacobian tells you more than two velocities. Ask: *with a fixed budget of joint speed, how fast can the
tip move, and in which directions?* Take every joint velocity of size one, $\lVert \dot q \rVert = 1$ rad/s: a
circle in the plane of $(\dot q_1, \dot q_2)$. A matrix maps a circle to an ellipse, so the tip velocities
$J \dot q$ that this budget can buy form an ellipse. It is called the **manipulability ellipse**.

The singular value decomposition, $J = U\,\Sigma\,V^\top$, describes it exactly: the axes of the ellipse point
along the columns of $U$, and their half-lengths are the singular values $\sigma_1 \ge \sigma_2$. Along the
long axis the tip is fast for little joint motion. Along the short axis it is slow.
"""))

CELLS.append(code(r"""
q = np.deg2rad([30.0, 70.0])
J = jacobian_planar(q, links)
phase = np.linspace(0, 2 * np.pi, 120)
joint_rates = np.stack([np.cos(phase), np.sin(phase)])        # every joint velocity of size 1 rad/s, one per column
tip_rates = J @ joint_rates                                   # the tip velocity each of them produces
U, S, Vt = np.linalg.svd(J)

fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4.6))
left.scatter(*joint_rates, c=phase, cmap="hsv", s=14)
left.set(xlim=(-1.5, 1.5), ylim=(-1.5, 1.5), aspect="equal")
finish(left, "Joint velocities of size 1 rad/s", "rate of joint 1 (rad/s)", "rate of joint 2 (rad/s)")

tip = draw_planar_arm(right, q, links)[-1]
right.scatter(*(tip[:, None] + tip_rates), c=phase, cmap="hsv", s=14, zorder=4)
for i in range(2):
    right.plot(*np.array([tip - S[i] * U[:, i], tip + S[i] * U[:, i]]).T, color=INK, lw=1.2)   # the axes of the ellipse
right.set(xlim=(-1.6, 2.4), ylim=(-0.6, 3.0), aspect="equal")
finish(right, "The tip velocities they produce (m/s), drawn at the tip", "x (m)", "y (m)")
plt.tight_layout(); plt.show()
print("singular values of J:", S.round(3), "  = the half-lengths of the two black axes")
"""))

CELLS.append(md(r"""
Each dot on the left is one way of spending 1 rad/s of joint speed; the dot of the same colour on the right is
the tip velocity it buys. In this pose the tip can move about three and a half times faster along the long
axis than along the short one (the ratio of the two singular values printed above).

Now straighten the elbow and watch the ellipse.
"""))

CELLS.append(code(r"""
fig, ax = plt.subplots(figsize=(4.8, 4.4), dpi=100)
ax.set(xlim=(-0.7, 2.5), ylim=(-0.6, 2.3), aspect="equal")
finish(ax, " ", "x (m)", "y (m)")
fig.subplots_adjust(left=0.16, bottom=0.13)
clip = []
for bend in np.deg2rad(np.r_[np.linspace(110, 0, 34), np.zeros(8)]):           # the elbow straightens, then holds
    for line in ax.get_lines():
        line.remove()                                                           # the previous frame's arm and ellipse
    q = np.array([np.deg2rad(25), bend])
    points, J = draw_planar_arm(ax, q, links), jacobian_planar(q, links)
    ax.plot(*(points[-1][:, None] + 0.35 * J @ joint_rates), color=TIP, lw=2.5)  # drawn at 0.35 of its true size
    s = np.linalg.svd(J, compute_uv=False)
    ax.set_title(f"elbow {np.rad2deg(bend):3.0f}°    σ = {s[0]:.2f}, {s[1]:.2f}")
    clip.append(fig_to_frame(fig))
plt.close(fig)
show_video(clip, fps=12, width=480)
"""))

CELLS.append(md(r"""
As the elbow straightens the ellipse gets thinner, and with the arm fully straight it is a line segment. The
small singular value has reached zero. Both columns of $J$ (both arrows of 4.2) now point the same way, at
right angles to the arm, so **no combination of joint speeds can move the tip along the arm**, inwards or
outwards. This is a **singularity**: a pose where the Jacobian loses rank and the hand loses a direction of
motion.

It is the same event as the gimbal lock of Part 2: there, the map from Euler-angle rates to angular velocity
lost rank when two of its columns lined up. And it is where the two solutions of 4.1 merged.

One number summarises how far a pose is from singular. **Manipulability** is the area of the ellipse up to a
constant: the product of the singular values, which equals $\sqrt{\det(J J^\top)}$.
"""))

CELLS.append(src("kinematics", "manipulability"))

CELLS.append(code(r"""
print("elbow    singular values    manipulability    l1 * l2 * |sin q2|")
for bend_deg in [90, 45, 10, 1, 0]:
    J = jacobian_planar([np.deg2rad(25), np.deg2rad(bend_deg)], links)
    s = np.linalg.svd(J, compute_uv=False)
    print(f"{bend_deg:4d}°    {s[0]:5.3f}, {s[1]:6.4f}     {manipulability(J):8.4f}          {links[0] * links[1] * abs(np.sin(np.deg2rad(bend_deg))):8.4f}")

print("\njoint speeds needed to pull the tip straight back towards the base at 0.1 m/s:")
for bend_deg in [90, 30, 10, 1, 0.1]:
    q = np.array([np.deg2rad(25), np.deg2rad(bend_deg)])
    inwards = -tip_of(q) / np.linalg.norm(tip_of(q))
    rates = np.linalg.solve(jacobian_planar(q, links), 0.1 * inwards)
    print(f"  elbow {bend_deg:5.1f}°:   joint rates = {rates.round(2)} rad/s")
"""))

CELLS.append(md(r"""
**What to notice**

* For the two-link arm the manipulability is exactly $l_1 l_2 \lvert\sin q_2\rvert$ (the last two columns
  agree): largest with the elbow at a right angle, zero when the arm is straight. It does not depend on the
  shoulder angle, which only turns the whole picture.
* The second table is the practical danger. Away from the singularity, pulling the tip back at 0.1 m/s takes
  joint rates of about 0.1 rad/s. With the elbow bent by one degree it takes around ten rad/s, and at a tenth of
  a degree around a hundred, with the two joints racing in opposite directions. A velocity along the vanishing
  direction costs joint speed in proportion to $1/\sigma_2$. A controller that inverts $J$ near a singularity
  commands speeds no motor can deliver.
* The straight arm is singular for a physical reason, not a mathematical accident: at the edge of the
  workspace the tip cannot move outwards (there is no arm left), and to first order it cannot move inwards
  either. Singularities also occur inside the workspace of bigger arms, whenever two joint axes line up.
"""))

CELLS += quiz_cells("4.1",
    "A six-joint arm has a 6×6 Jacobian (three rows of linear and three of angular velocity of the hand). At some "
    "pose, one singular value of J is zero. What does that mean physically?",
    ["Some velocity of the hand is impossible at this pose, whatever the joint speeds",
     "Some joint has reached the end of its range, so its column of the Jacobian has become zero",
     "The hand is at the outer edge of the workspace: a Jacobian only loses rank where the arm is fully stretched",
     "Nothing is lost for the hand: only one combination of joint speeds has become redundant, as on a 7-joint arm"],
    "A",
    "The singular values are the half-lengths of the manipulability ellipsoid. A zero means the ellipsoid is flat: "
    "the hand velocities the arm can produce no longer fill all six dimensions, and the direction along the "
    "missing axis (a translation, a rotation, or a mix) cannot be produced at any joint speed. Joint limits do "
    "not appear in the Jacobian at all: it is a derivative of the forward kinematics, which knows nothing about "
    "ranges. The stretched arm is one singularity, but there are others inside the workspace, wherever two joint "
    "axes line up (a wrist with its first and third axes aligned is the classic one). And for a square 6×6 "
    "matrix, a redundant combination of joint speeds and a lost hand direction come together; only an arm with "
    "more joints than six can have the first without the second, as section 4.6 shows.")

# ------------------------------------------------------------------------------------------------------ 4.4
CELLS.append(md(r"""
## 4.4 Inverse kinematics as iteration

Here is the plan for an arm with no closed-form solution. Start from the pose the arm is in. Measure the error
at the tip,

$$e = x_\text{target} - f(q),$$

which points from where the tip is to where it should be. Find a small joint move $\Delta q$ that moves the tip
along $e$, using $\Delta x \approx J\,\Delta q$. Apply it, recompute everything at the new pose, repeat. All
that is left to choose is how to turn $e$ into $\Delta q$, and there are three classic answers.

**1. Jacobian transpose: gradient descent.** Treat IK as minimising the loss
$L(q) = \tfrac12 \lVert x_\text{target} - f(q) \rVert^2$. By the chain rule its gradient is
$\nabla L = -J^\top e$, so a gradient step is

$$\Delta q = \alpha\,J^\top e .$$

There is a picture as well: entry $i$ of $J^\top e$ is the dot product of column $i$ with the error, so each
joint turns in proportion to how well its arrow from 4.2 lines up with the error. No matrix is inverted, so
nothing can blow up, but it has the weaknesses of plain gradient descent: a step size $\alpha$ to tune, and
slow progress along directions in which the tip is hard to move.

**2. Pseudo-inverse: Newton's method.** Solve the linear model exactly: find $\Delta q$ with
$J\,\Delta q = e$. If $J$ is square and invertible that is $J^{-1} e$; in general it is the pseudo-inverse,
$\Delta q = J^{+} e$, which returns the smallest $\Delta q$ that fits best. This corrects for the shape of the
ellipse: along a singular direction with value $\sigma$ it divides by $\sigma$. That is why it converges in a
handful of steps, and also why it explodes when $\sigma$ approaches zero (the table at the end of 4.3).

**3. Damped least squares: Newton with a penalty on big steps.** Ask for a joint move that fits the error
*and* stays small:

$$\min_{\Delta q}\ \lVert J\,\Delta q - e \rVert^2 + \lambda^2 \lVert \Delta q \rVert^2
\qquad\Longrightarrow\qquad
\Delta q = J^\top \big(J J^\top + \lambda^2 I\big)^{-1} e .$$

If you know ridge regression or weight decay, this is the same formula with the same purpose. (It is also
called the Levenberg–Marquardt step.) Along a singular direction it multiplies the error by
$\sigma / (\sigma^2 + \lambda^2)$ instead of $1/\sigma$:
"""))

CELLS.append(code(r"""
sigma = np.linspace(0.005, 1.0, 400)
fig, ax = plt.subplots(figsize=(7.5, 3.6))
ax.plot(sigma, 1 / sigma, color=PALETTE[1], label="pseudo-inverse: 1/σ")
for k, damping in enumerate([0.1, 0.3]):
    ax.plot(sigma, sigma / (sigma**2 + damping**2), color=PALETTE[2 * k], label=f"damped, λ = {damping}: σ/(σ² + λ²)")
ax.plot(sigma, sigma, color=MUTED, ls="--", label="transpose (α = 1): σ")
ax.set_ylim(0, 8)
finish(ax, "How much joint motion each method asks for, per unit of error", "singular value σ of J", "gain along that direction")
plt.show()
"""))

CELLS.append(md(r"""
Where $\sigma$ is much larger than $\lambda$, the damped curve lies on the pseudo-inverse: far from
singularities the two methods take the same step. Where $\sigma$ is much smaller than $\lambda$, the damped gain
bends over and returns to zero like the transpose's. Its peak, $1/(2\lambda)$ at $\sigma = \lambda$, is a hard
ceiling on the gain: $\lambda$ sets the largest joint motion the method will ever ask for per unit of
error.

Before running the three methods, write the first of them yourself.
"""))

CELLS += exercise_cells("4.1",
    r"""
### Exercise 4.1 · One step of Jacobian-transpose IK

Implement `jacobian_transpose_step(q, target, lengths, alpha)` for a planar arm with any number of links. It
receives the current joint angles `q`, the `target` position of the tip (two numbers), the link `lengths` and the
step size `alpha`, and returns the **new joint angles** after one step $q \leftarrow q + \alpha\,J^\top e$.

`fk_planar` and `jacobian_planar` are available. Mind the direction of the error: it points from the tip to
the target.
""",
    r"""
def jacobian_transpose_step(q, target, lengths, alpha):
    # YOUR CODE HERE
    raise NotImplementedError
""",
    r"""
def _tests(fn):
    # By hand: links of 1 m, q = (0, 90°). The tip is at (1, 1); column 1 of J is (-1, 1), column 2 is (-1, 0).
    #   target (0.5, 1.5):  e = (-0.5, 0.5),  J.T e = (1.0, 0.5),  so with alpha = 0.2 the step is (0.2, 0.1).
    q, L, target, alpha = np.array([0.0, np.pi / 2]), np.array([1.0, 1.0]), np.array([0.5, 1.5]), 0.2
    before = q.copy()
    got = fn(q, target, L, alpha)
    assert got is not None, "return the new joint angles"
    got = np.asarray(got, dtype=float)
    assert got.shape == (2,), f"return one angle per joint (shape (2,) here), got shape {got.shape}"
    assert np.array_equal(q, before), "the input q was modified; return a new array instead"
    assert not np.allclose(got, [0.2, 0.1]), "that is the step alone; return the new joint angles, q + step"
    assert not np.allclose(got, q - [0.2, 0.1]), (
        "the arm moves away from the target: the error must point from the tip to the target, e = target - tip")
    assert not np.allclose(got, q + [1.0, 0.5]), "the step is not scaled by alpha"
    assert not np.allclose(got, q + [0.0, -0.1]), "that is alpha * J @ e; the step uses the transpose, alpha * J.T @ e"
    assert not (np.allclose(got, q + [0.5, 0.0]) or np.allclose(got, q + [0.1, 0.0])), (
        "that is a pseudo-inverse (or solve) step; this exercise asks for the transpose, alpha * J.T @ e")
    try:                                             # the notebook variable `links` used where the argument `lengths` belongs
        other = np.asarray(globals().get("links"), dtype=float)
        mistaken = other.shape == (2,) and bool(np.all(np.isfinite(other))) and not np.allclose(other, L) \
            and np.allclose(got, q + alpha * jacobian_planar(q, other).T @ (target - fk_planar(q, other)[-1]))
    except Exception:                                # `links` missing, a string, ragged, ...: nothing to check
        other, mistaken = None, False
    assert not mistaken, (
        f"the result matches an arm with link lengths {other}, the notebook variable `links`: "
        f"use the `lengths` argument of the function (here {L})")
    assert np.allclose(got, q + [0.2, 0.1]), f"expected {(q + [0.2, 0.1]).round(4)}, got {got.round(4)}"

    # At the target the error is zero, so nothing moves.
    q3, L3 = np.array([0.4, -0.9, 0.7]), np.array([0.5, 0.4, 0.3])
    at_target = np.asarray(fn(q3, fk_planar(q3, L3)[-1], L3, 0.5), dtype=float)
    assert at_target.shape == (3,), "the function must work for any number of links (here three)"
    assert np.allclose(at_target, q3), "with the tip on the target the step must be zero"

    # Repeating the step walks a three-link arm to a reachable target.
    goal = np.array([0.6, 0.5])
    for _ in range(300):
        q3 = np.asarray(fn(q3, goal, L3, 0.5), dtype=float)
    miss = np.linalg.norm(fk_planar(q3, L3)[-1] - goal)
    assert miss < 1e-3, f"after 300 steps the three-link arm is still {miss:.3f} m from a reachable target"
""",
    r"""
def jacobian_transpose_step(q, target, lengths, alpha):
    e = np.asarray(target) - fk_planar(q, lengths)[-1]         # from the tip to the target
    J = jacobian_planar(q, lengths)
    return np.asarray(q, dtype=float) + alpha * J.T @ e        # a gradient step on half the squared error
""", "jacobian_transpose_step")


CELLS.append(md(r"""
Now the three methods side by side, on the planar arm. The loop below is the whole algorithm. One detail in it
is new: the error is shortened to at most 20 cm before it is used. The Jacobian only describes the arm near its
current pose (4.2), so asking it for a 1.5 m move in one step would be asking it about a place it knows nothing
about.
"""))

CELLS.append(code(r"""
def ik_iterate(step, q0, target, iters=40, max_error=0.2):
    '''Repeat q <- q + step(J, e).  Returns the joint angles visited, (iters + 1, 2), and the error before each step.'''
    q, visited, errors = np.array(q0, dtype=float), [np.array(q0, dtype=float)], []
    for _ in range(iters):
        e = target - fk_planar(q, links)[-1]
        errors.append(np.linalg.norm(e))
        e = e * min(1.0, max_error / max(errors[-1], 1e-12))      # ask for at most max_error metres per step
        q = q + step(jacobian_planar(q, links), e)
        visited.append(q.copy())
    return np.array(visited), np.array(errors)

methods = {
    "Jacobian transpose, α = 0.3":   lambda J, e: 0.3 * J.T @ e,
    "pseudo-inverse":                lambda J, e: np.linalg.pinv(J) @ e,
    "damped least squares, λ = 0.1": lambda J, e: J.T @ np.linalg.solve(J @ J.T + 0.1**2 * np.eye(2), e),
    "damped least squares, λ = 0.3": lambda J, e: J.T @ np.linalg.solve(J @ J.T + 0.3**2 * np.eye(2), e),
}
method_colors = [PALETTE[0], PALETTE[1], PALETTE[2], PALETTE[4]]  # pink, not yellow: yellow marks the hand
q0 = np.deg2rad([20.0, 30.0])                                    # where every method starts
"""))

CELLS.append(code(r"""
ordinary_target = np.array([-0.4, 1.1])                          # well inside the workspace
fig, (left, right) = plt.subplots(1, 2, figsize=(10.5, 5.0))
draw_planar_arm(left, q0, links, alpha=0.35)
for k, (name, step) in enumerate(methods.items()):
    visited, errors = ik_iterate(step, q0, ordinary_target)
    tips = np.array([fk_planar(q, links)[-1] for q in visited])
    left.plot(*tips.T, ".-", color=method_colors[k], lw=1.2, ms=5)
    right.semilogy(np.maximum(errors, 1e-16), color=method_colors[k], label=name)
    reached = f"after {np.argmax(errors < 1e-3):2d} steps" if np.any(errors < 1e-3) else "not in 40 steps"
    print(f"{name:31s} error below 1 mm {reached};   error after 40 steps: {np.linalg.norm(ordinary_target - tips[-1]):.1e} m")
draw_planar_arm(left, visited[-1], links)
left.plot(*ordinary_target, "x", color=INK, ms=11, mew=2.5, zorder=6)
left.set(xlim=(-1.4, 2.0), ylim=(-0.4, 2.0), aspect="equal")
finish(left, "Path of the tip (faint: the start)", "x (m)", "y (m)")
finish(right, "Distance to the target", "iteration", "error (m)", legend=False)
fig.legend(*right.get_legend_handles_labels(), loc="lower center", ncol=2)
plt.tight_layout(rect=(0, 0.12, 1, 1)); plt.show()
"""))

CELLS.append(md(r"""
**What to notice**

* For the first eight or nine iterations the three Newton-type methods advance together. The tip starts
  almost two metres from the target, and the 20 cm limit on the error is what paces them: their tip paths on the
  left are nearly straight lines of evenly spaced dots.
* Once the limit no longer binds, the pseudo-inverse drops off a cliff: the number of correct digits roughly
  doubles with each step, the signature of Newton's method. Damped least squares falls along a straight line on
  this logarithmic plot, a constant factor per step, and the line is shallower for the larger $\lambda$. All
  three end at machine precision. **On an ordinary target, damping costs a few iterations and no accuracy.**
* The Jacobian transpose is still 3 cm away after 40 steps, and its tip takes a curved detour. A gradient
  step in joint space is not a straight line for the tip: the joints that move the tip most easily move
  first. A larger $\alpha$ would be faster, up to a point: like any gradient descent it becomes unstable when
  $\alpha\,\sigma_1^2$ exceeds 2, which for this arm (where $\sigma_1$ reaches almost 2) means $\alpha$ of
  about 0.5.
"""))

CELLS.append(code(r"""
from matplotlib.ticker import NullFormatter

unreachable_target = np.array([1.9, 0.6])                        # 2 m from the base: just out of reach (the arm is 1.8 m long)
fig, (left, right) = plt.subplots(1, 2, figsize=(10.5, 4.6))
for k, (name, step) in enumerate(methods.items()):
    visited, errors = ik_iterate(step, q0, unreachable_target)
    biggest_move = np.abs(np.diff(visited, axis=0)).max(axis=1)            # the largest joint move of each step (rad)
    left.semilogy(errors, color=method_colors[k], label=name)
    right.semilogy(np.maximum(biggest_move, 1e-4), color=method_colors[k])
    print(f"{name:31s} error after 40 steps {np.linalg.norm(unreachable_target - fk_planar(visited[-1], links)[-1]):.3f} m;   joint move: "
          f"largest {biggest_move.max():5.2f} rad, in the last step {biggest_move[-1]:.4f} rad")
print(f"the closest the tip can get: {np.linalg.norm(unreachable_target) - links.sum():.3f} m")
finish(left, "Distance to an unreachable target", "iteration", "error (m)", legend=False)
left.set_yticks([0.2, 0.3, 0.5, 1, 2, 4], labels=["0.2", "0.3", "0.5", "1", "2", "4"])    # plain numbers on a log axis
left.yaxis.set_minor_formatter(NullFormatter())                                           # and no labels between them
finish(right, "Largest joint move in each step", "iteration", "radians (drawn no lower than 0.0001)")
fig.legend(*left.get_legend_handles_labels(), loc="lower center", ncol=2)
plt.tight_layout(rect=(0, 0.12, 1, 1)); plt.show()
"""))

CELLS.append(md(r"""
**What to notice**

* Nothing can reach this target. The best any method can do is point the straight arm at it, 0.192 m short,
  and a straight arm is the singularity of 4.3. The target drags every method into the singularity.
* The **pseudo-inverse** falls apart. As the arm straightens it divides by a singular value that is heading
  for zero, and asks for joint moves of up to 17 radians (almost three full turns) in one step. The arm is flung
  across the workspace, the error jumps to several metres, and the cycle starts again. It never settles.
* **Damping with $\lambda = 0.1$** keeps every step below one radian, but the arm is still restless: the error
  hops between about 0.2 and 0.3 m, and the joints are still moving in the last step. Each step overshoots
  through the straight pose, so the elbow keeps flipping from one side to the other. **With $\lambda = 0.3$**
  the arm reaches the closest point in under ten iterations and stops there (its joint move in the last step is
  zero).
* The **transpose** is calm, as promised, and slow: it never moves a joint by more than a tenth of a radian,
  and after 40 steps it is still creeping towards the closest point.

So $\lambda$ is a dial. Small: fast, and twitchy near a singularity. Large: calm, and slower along weak
directions (two more iterations on the ordinary target above). How much damping is enough depends on how large
an error the step is asked to remove at the singularity: with the 20 cm limit used here, the arm settles for
$\lambda$ of about 0.2 and above. Together with that limit, $\lambda$ caps the joint move of any single step at
$\text{max\_error} / (2\lambda)$: here 1 rad for $\lambda = 0.1$ and a third of that for $\lambda = 0.3$.
"""))

CELLS += quiz_cells("4.2",
    "Along a singular direction of J with singular value σ, damped least squares uses the gain σ/(σ² + λ²) where "
    "the pseudo-inverse uses 1/σ. You raise λ. What do you pay for the smaller joint steps?",
    ["Slower progress, but only along directions whose σ is small compared with λ: there each step closes only "
     "part of the error",
     "A permanent offset: the iteration now settles about λ metres away from every target, reachable or not",
     "A uniformly shorter step: every direction is scaled by the same factor 1/(1 + λ²), like a learning rate",
     "Stability: with a larger λ the error can grow from one iteration to the next, even far from a singularity"],
    "A",
    "Compare the two gains: σ/(σ² + λ²) = (1/σ) · σ²/(σ² + λ²). Where σ is much larger than λ the factor is close "
    "to 1 and nothing changes; where σ is comparable to λ or smaller, the step falls short of what the error asks "
    "for, so the error along that direction shrinks slowly. The loss is in speed, and it is not uniform: it is "
    "concentrated in the weak directions. There is no permanent offset at a reachable target away from "
    "singularities: the step is zero only when J.T e is zero, and the iteration keeps closing the gap (you saw it "
    "reach machine precision above). And damping adds stability rather than removing it: it shortens steps.")

# ------------------------------------------------------------------------------------------------------ 4.5
CELLS.append(md(r"""
## 4.5 The Panda: a 6-D Jacobian and pose IK

A hand in space has a position and an orientation, so its velocity has six numbers: a linear velocity $v$ (how
the tool point moves, m/s) and an angular velocity $\omega$ (the axis it spins about times the rate, rad/s, as
in Part 2). Both are written in the world frame here.

The picture from 4.2 carries over joint by joint. Joint $i$ is a hinge: it turns about an axis $\hat z_i$
through a point $p_i$ (both in world coordinates, both read off the joint's frame from forward kinematics).
When it alone turns at 1 rad/s, everything beyond it spins about that axis, so the hand

* spins with $\omega = \hat z_i$, and
* moves with $v = \hat z_i \times (p_\text{hand} - p_i)$: axis crossed with lever arm, the same rule as in the
  plane.

Stack the two and you have column $i$ of the **geometric Jacobian**, a $6 \times n$ matrix:

$$\begin{pmatrix} v \\ \omega \end{pmatrix} = J(q)\,\dot q, \qquad
J = \begin{pmatrix} \hat z_1 \times (p_\text{hand} - p_1) & \cdots & \hat z_n \times (p_\text{hand} - p_n) \\
\hat z_1 & \cdots & \hat z_n \end{pmatrix}.$$

`jacobian` is that formula, one column per joint, with $\hat z_i$ and $p_i$ read off the frames that `fk` returns.
"""))

CELLS.append(src("kinematics", "jacobian"))

CELLS += exercise_cells("4.2",
    r"""
### Exercise 4.2 · The error of a pose

For the planar arm the error was a difference of two positions. The Panda's target is a pose, and the damped step
of 4.4 solves $J\,\Delta q \approx e$ row by row, so the error has to speak the language of $J$'s rows: three
numbers of linear velocity, then three of angular velocity, both in world axes. Put precisely, $e = (v, \omega)$ is
the constant velocity that would carry the hand from its pose to the target pose in one second.

Implement `my_pose_error(T, T_target)`. `T` is the pose of the hand and `T_target` the target pose, both 4×4
transforms in the world frame. Return the six numbers of $e$ as one array, position first. `log_so3` is
available. For the orientation, two questions decide the answer: a turn from which orientation to which, and
written in which axes?
""",
    r"""
def my_pose_error(T, T_target):
    p, R = T[:3, 3], T[:3, :3]                                 # where the hand is, and how it is turned
    p_target, R_target = T_target[:3, 3], T_target[:3, :3]     # where it should be, and how it should be turned
    # YOUR CODE HERE: return six numbers, position first, then orientation
    raise NotImplementedError
""",
    r"""
def _tests(fn):
    from r101.geometry import R_to_rpy
    # Case 1, no rotation, for a readable message: the hand at (0.3, -0.2, 0.5), the target 0.1 m further along x.
    got1 = fn(make_T(np.eye(3), [0.3, -0.2, 0.5]), make_T(np.eye(3), [0.4, -0.2, 0.5]))
    assert got1 is not None, "return the six numbers of the error"
    assert np.shape(got1) == (6,), f"return six numbers (shape (6,)), position first, got shape {np.shape(got1)}"

    # Case 2, general: the hand turned by about 60° about a tilted axis; the target is the same orientation spun
    # further by the rotation vector w about the world's axes, and moved by dp. Spinning at w (in world axes) and
    # moving at dp for one second takes the hand onto the target, so the error is (dp, w).
    R, p = exp_so3([0.3, -0.8, 0.5]), np.array([0.3, -0.2, 0.5])
    w, dp = np.array([0.4, 0.25, -0.6]), np.array([0.15, 0.3, -0.15])
    R_target, p_target = exp_so3(w) @ R, p + dp
    got = np.asarray(fn(make_T(R, p), make_T(R_target, p_target)), dtype=float)
    assert got.shape == (6,), f"return six numbers (shape (6,)), position first, got shape {got.shape}"

    # Particular mistakes first, each recognised by the answer it gives here (all different from one another).
    wrong = {
        "the error points from the target back to the hand: e = target - current, for the position and for the "
        "turn": np.r_[-dp, -w],
        "the position is right, but the turn goes from the target back to the hand's orientation: the error's "
        "turn takes R to R_target": np.r_[dp, -w],
        "the turn is written in the hand's own axes (the axes of frame T). The angular rows of J are in world "
        "axes, so the error's turn must be too (2.3 has the turn between two orientations in either axes)":
        np.r_[dp, R.T @ w],
        "the turn is written in the hand's own axes, and runs from the target back to the hand. J's angular rows "
        "are in world axes, and the turn takes R to R_target": np.r_[dp, -R.T @ w],
        "position and turn are both written in the hand's own axes, as inv_T(T) @ T_target gives them. J's rows "
        "are in world axes": np.r_[R.T @ dp, R.T @ w],
        "the position difference is written in the hand's own axes. J's rows are in world axes: subtract the two "
        "positions as they are": np.r_[R.T @ dp, w],
        "that is the translation of T_target @ inv_T(T), which is not the difference of the two positions (it "
        "also turns p): take p_target - p": np.r_[p_target - R_target @ R.T @ p, w],
        "the six numbers are in the wrong order: position first, then orientation, as the rows of J": np.r_[w, dp],
        "a difference of two rotation vectors is not the turn between the two orientations: rotations do not add "
        "like vectors (2.2). Find the single turn that takes R to R_target":
        np.r_[dp, log_so3(R_target) - log_so3(R)],
        "differences of roll, pitch and yaw are not a rotation vector: Euler-angle rates are not an angular "
        "velocity (2.4). Find the single turn that takes R to R_target":
        np.r_[dp, R_to_rpy(R_target) - R_to_rpy(R)],
        "the turn is in degrees: J's angular rows are radians per second, so the turn is in radians, as log_so3 "
        "returns it": np.r_[dp, np.rad2deg(w)],
    }
    for message, answer in wrong.items():
        assert not np.allclose(got, answer, atol=1e-6), message

    assert np.allclose(got1, [0.1, 0, 0, 0, 0, 0]), (
        f"case 1 (no rotation, the target 0.1 m along x): expected [0.1, 0, 0, 0, 0, 0], got {np.round(got1, 3)}")
    assert np.allclose(got[:3], dp), f"case 2: the position part should be {dp}, got {got[:3].round(3)}"
    assert np.allclose(got[3:], w), f"case 2: the orientation part should be {w}, got {got[3:].round(3)}"
    rng = np.random.default_rng(0)
    for _ in range(5):                               # random poses, turns of up to 150°
        R, p, dp = exp_so3(rng.normal(size=3)), rng.normal(size=3), rng.normal(size=3)
        w = rng.normal(size=3)
        w *= rng.uniform(0.1, 2.6) / np.linalg.norm(w)
        got = np.asarray(fn(make_T(R, p), make_T(exp_so3(w) @ R, p + dp)), dtype=float)
        assert np.allclose(got, np.r_[dp, w]), f"a random pose: expected {np.r_[dp, w].round(3)}, got {got.round(3)}"
""",
    r"""
def my_pose_error(T, T_target):
    p, R = T[:3, 3], T[:3, :3]                                 # where the hand is, and how it is turned
    p_target, R_target = T_target[:3, 3], T_target[:3, :3]     # where it should be, and how it should be turned
    turn = log_so3(R_target @ R.T)       # spinning at `turn` (world axes) for one second takes R to exp_so3(turn) @ R
    return np.concatenate([p_target - p, turn])
""", "my_pose_error")

CELLS.append(md(r"""
The package's `pose_error`, which the solver below uses, is the same few lines. The position part is target minus
current. For the orientation: spinning at a constant $\omega$, in world axes, for one second turns $R$ into
$\exp([\omega]_\times)\,R$ (2.3), so $\omega$ is the rotation vector of $R_\text{target} R^\top$. The turn the
other way round has the opposite sign, and the same turn written in the hand's own axes,
`log_so3(R.T @ R_target)`, has the right length but components that do not match the rows of $J$.
"""))

CELLS.append(src("kinematics", "pose_error"))

CELLS.append(code(r"""
panda_model, panda_data = load_panda()             # the MuJoCo model of the Panda, as in Part 3
panda = panda_chain(panda_model)                   # its seven hinge joints as a Chain, ending at the tool point 'tcp'
q = PANDA_HOME
J = jacobian(panda, q)
print("J has shape", J.shape, "- rows: vx, vy, vz, wx, wy, wz;  columns: joints 1 to 7\n")
print(J.round(2) + 0.0)

J_position = numeric_jacobian(lambda x: fk(panda, x)[1][:3, 3], q)                  # nudge each joint, watch the hand's position
R_now = fk(panda, q)[1][:3, :3]
J_rotation = numeric_jacobian(lambda x: log_so3(fk(panda, x)[1][:3, :3] @ R_now.T), q)   # ... and its small turn, in world axes
print("\ntop three rows match finite differences of the position:    ", np.allclose(J[:3], J_position, atol=1e-6))
print("bottom three rows match finite differences of the orientation:", np.allclose(J[3:], J_rotation, atol=1e-6))

panda_data.qpos[:7] = q; mujoco.mj_forward(panda_model, panda_data)
jac_v, jac_w = np.zeros((3, panda_model.nv)), np.zeros((3, panda_model.nv))
mujoco.mj_jacSite(panda_model, panda_data, jac_v, jac_w, panda_model.site("tcp").id)   # MuJoCo's own Jacobian of the same point
print("all six rows match MuJoCo's mj_jacSite:                       ", np.allclose(J, np.vstack([jac_v, jac_w])[:, :7], atol=1e-6))
"""))

CELLS.append(md(r"""
**What to notice**

* Read column 1. Joint 1 turns about the vertical axis through the base, so its angular part (the bottom three
  entries) is $(0, 0, 1)$. The hand is 0.31 m in front of that axis, so it swings sideways: the linear part
  is $(0, 0.31, 0)$. Axis crossed with lever arm.
* Read column 7. The last joint's axis runs through the tool point and points down (the gripper points down
  in the home pose), so turning it spins the hand in place: angular part $(0, 0, -1)$, linear part zero.
* Three independent computations agree: the geometric construction, finite differences of the forward
  kinematics, and MuJoCo.
"""))

CELLS.append(md(r"""
The solver is the loop of 4.4 with its damped least-squares step and `pose_error`, six error components instead
of two, and three practical additions. Read it line by line:
"""))

CELLS.append(src("kinematics", "ik_dls"))

CELLS.append(md(r"""
* `e * min(1.0, max_error / error)` is the limit on the error used per step, as in `ik_iterate`.
* The `dq = ...` line is the damped least-squares step, with a 6×6 system to solve.
* `np.clip(..., chain.lower, chain.upper)` keeps every joint inside its range. This is the crudest way to
  respect joint limits, and it has a cost that the experiment after next will show.
* The `q_posture` lines are for section 4.6.

One thing is swept under the carpet: the six components of the error mix metres and radians, and the norm adds
them as if they were the same unit. For an arm about a metre long, one radian of orientation error and one metre
of position error are comparable, and it works. For a much smaller or larger robot you would weight the two
parts.

First, one target: from the home pose, move the hand 20 cm forward, 25 cm to the left and 15 cm down, and turn
it by 40° about the vertical.
"""))

CELLS.append(code(r"""
T_home = fk(panda, PANDA_HOME)[1]
T_target = make_T(rotz(np.deg2rad(40)) @ T_home[:3, :3], T_home[:3, 3] + [0.20, 0.25, -0.15])
q_solution, info = ik_dls(panda, T_target, PANDA_HOME)
errors = [np.linalg.norm(pose_error(fk(panda, q)[1], T_target)) for q in info["history"]]
print("converged:", info["converged"], "after", info["iters"], "iterations;  final error", f"{info['error']:.1e}")
print("error before each iteration:", np.array(errors).round(4))
print("joint angles found (degrees):", np.rad2deg(q_solution).round(0) + 0.0)

camera = mujoco.MjvCamera()                                      # a viewpoint for the pictures of this Part
camera.lookat[:], camera.distance, camera.azimuth, camera.elevation = [0.3, 0.0, 0.4], 1.7, 150, -20
fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.7))
for ax, q, title in zip(axes, [PANDA_HOME, q_solution], ["Home pose", "The pose that ik_dls found"]):
    panda_data.qpos[:7] = q; mujoco.mj_forward(panda_model, panda_data)
    ax.imshow(render(panda_model, panda_data, camera=camera)); ax.axis("off"); ax.set_title(title)
plt.tight_layout(); plt.show()
"""))

CELLS.append(md(r"""
**What to notice.** The error starts at 0.78 (metres and radians mixed) and for three iterations falls by 0.2
each time: that is the limit on the error per step. Once the error is below the limit it falls by a roughly
constant factor, about twenty per step: 0.18, then 0.016, then 0.0008, then below the tolerance of 0.0001. That
is the straight line of damped least squares from 4.4 (here with $\lambda = 0.05$), not the digit-doubling of
Newton's method. Six iterations in all, and each one costs a forward-kinematics pass, a Jacobian and a 6×6
linear solve.
"""))

CELLS.append(md(r"""
### How often does it work?

One success proves little. The honest test is many targets. The next cell draws random joint angles inside the
Panda's limits and takes the hand pose they give as the target, so every target is certainly reachable. It then
runs `ik_dls` twice per target: from the home pose, and from a start close to the answer (the answer plus noise
of 0.3 rad per joint).
"""))

CELLS.append(code(r"""
rng = np.random.default_rng(0)
middle, half_range = (panda.upper + panda.lower) / 2, (panda.upper - panda.lower) / 2
n_targets, from_home, from_near, failures = 30, 0, 0, []
for _ in range(n_targets):
    q_answer = middle + 0.8 * rng.uniform(-half_range, half_range)        # the middle 80% of every joint's range
    T_goal = fk(panda, q_answer)[1]
    q_end, info = ik_dls(panda, T_goal, PANDA_HOME)
    from_home += info["converged"]
    if not info["converged"]:
        failures.append((T_goal, bool(np.any((q_end <= panda.lower) | (q_end >= panda.upper)))))
    q_near = np.clip(q_answer + rng.normal(0, 0.3, 7), panda.lower, panda.upper)
    from_near += ik_dls(panda, T_goal, q_near)[1]["converged"]

print(f"from the home pose:        {from_home} of {n_targets} reachable targets solved ({100 * from_home / n_targets:.0f}%)")
print(f"from a start near the goal: {from_near} of {n_targets} solved ({100 * from_near / n_targets:.0f}%)")
print(f"of the {len(failures)} failures from home, {sum(at_limit for _, at_limit in failures)} ended with a joint pressed against its limit")
"""))

CELLS.append(md(r"""
**What to notice**

* From a start near the answer, every target of this sample is solved. From the home pose, roughly three in
  four are. (This is a small sample. Over 600 targets, measured when the package was built: 98% from near the
  goal and 83% from home.)
* Every target here is reachable, so each failure is a failure of the method, not of the arm. Damped least
  squares is a **local** method, like gradient descent on a non-convex loss: where it ends up depends on where
  it starts.
* The last line says how it fails. Nearly always a joint is pressed against its limit: the route from home ran
  into the end of a joint's range, `np.clip` held the joint there, and the other joints could not finish the
  job from that position.

The first remedy is the one you would use for any local optimiser: start again from somewhere else.
"""))

CELLS.append(code(r"""
restart_rng = np.random.default_rng(1)                                     # its own generator: the same line every run
rescued, attempts = 0, []
for T_goal, _ in failures:
    for attempt in range(1, 6):                                            # up to five restarts from random joint angles
        q_random = middle + 0.8 * restart_rng.uniform(-half_range, half_range)
        if ik_dls(panda, T_goal, q_random)[1]["converged"]:
            rescued += 1; attempts.append(attempt)
            break
print(f"{rescued} of the {len(failures)} failed targets solved within five restarts from random joint angles;  restarts needed: {attempts}")
"""))

CELLS.append(md(r"""
Random restarts rescue most of the failed targets: the line above says how many of them within five restarts,
and how many restarts each rescued target needed. (The cell has a random generator of its own, so it prints the
same line every time. With other seeds, five restarts rescued between 6 and 8 of these 8 targets; allowing 20
restarts rescued all 8 for 45 of 50 seeds.) Real IK
solvers do exactly this, usually with several starts running in parallel. The second remedy is to make sure
the start is close, and for a robot that is the normal situation.
"""))

CELLS.append(md(r"""
### Following a path

A robot rarely needs one isolated pose. It needs the hand to follow a path, and that is the easy case for
iterative IK: each waypoint is close to the last, so the previous answer is a start "near the goal". The next
cell moves the hand around a vertical circle of radius 15 cm, keeping its orientation fixed, solving each
waypoint from the solution of the one before. The arm is shown by writing each solution into MuJoCo's joint
positions and rendering; nothing is simulated yet (forces and motors are the subject of notebook 2).
"""))

CELLS.append(code(r"""
# 36 IK solves and frames: about 6 to 10 s on the build machine's CPU, under load (a laptop may differ)
centre, radius = np.array([0.45, 0.0, 0.45]), 0.15
q_path, iterations, q = [], [], PANDA_HOME
for angle in np.linspace(0, 2 * np.pi, 36):
    T_waypoint = T_home.copy()                                             # the home orientation: gripper pointing down
    T_waypoint[:3, 3] = centre + radius * np.array([0.0, np.sin(angle), np.cos(angle)])
    q, info = ik_dls(panda, T_waypoint, q)                                 # start from the previous waypoint's answer
    assert info["converged"]
    q_path.append(q); iterations.append(info["iters"])
q_path = np.array(q_path)
print("iterations per waypoint:", iterations)

clip = []
for q in q_path:
    panda_data.qpos[:7] = q; mujoco.mj_forward(panda_model, panda_data)
    clip.append(render(panda_model, panda_data, camera=camera))
show_video(clip, fps=12, width=480)
"""))

CELLS.append(code(r"""
fig, ax = plt.subplots(figsize=(8, 3.4))
for i in range(7):
    ax.plot(np.rad2deg(q_path[:, i]), label=f"joint {i + 1}")
finish(ax, "The same circle, as seen by the seven joints", "waypoint", "joint angle (degrees)", legend=False)
ax.legend(ncol=7, loc="upper center", bbox_to_anchor=(0.5, -0.22), handlelength=1.2, columnspacing=1.0)
plt.show()
"""))

CELLS.append(md(r"""
**What to notice**

* After the first waypoint, which starts from the home pose, every waypoint is solved in two or three
  iterations. Warm starts make iterative IK cheap and dependable, and that is how it is used in practice.
* A circle for the hand is seven smooth curves for the joints, and none of them looks like a circle. Joints 4
  and 6 (the elbow and the wrist) do most of the work here.
* **This is the teacher taking shape.** The scripted pick-and-place expert of notebook 4 works like this
  cell: a short list of hand positions (above the cube, down, lift, above the zone), computed from the cube's
  true position in the simulator and approached a small step at a time; at every step `ik_dls`, started from the
  joint angles the arm has now, turns the next hand position into joint angles, and those are what the arm is
  told to follow. The policies of Parts 16 to 19 learn by imitating its demonstrations.
"""))

# ------------------------------------------------------------------------------------------------------ 4.6
CELLS.append(md(r"""
## 4.6 Redundancy and the null space

Count the numbers. A hand pose is six constraints (three of position, three of orientation). The Panda has
seven joints. Seven unknowns under six constraints leave one degree of freedom over, and you can feel it on
your own arm, which has seven joints too: put your palm flat on the table and keep it there. Your elbow
can still swing.

In terms of the Jacobian: $J$ is $6 \times 7$, a map from seven joint rates to six hand rates. Such a map
must send some direction to zero. There is a joint velocity $n$ with

$$J\,n = 0:$$

the joints move and the hand does not. The set of all such $n$ is the **null space** of $J$, and motion along
it is called **self-motion**. The SVD of 4.3 hands it over directly: $J$ has seven right singular vectors (the
rows of $V^\top$) and only six singular values, and the seventh vector is $n$.

The next cell walks along it. At each step it moves the joints a little along $n$, then lets `ik_dls` pull the
hand back onto the target (a step along $n$ leaves the hand still only to first order, so tiny drifts have to be
removed). It stops when a joint reaches its limit.
"""))

CELLS.append(code(r"""
def self_motion(q_start, T_hold, sign, step=0.03, max_steps=300):
    '''Joint configurations met while sliding along the null space of J from q_start, the hand held at T_hold.'''
    q, previous, visited = np.array(q_start, dtype=float), None, [np.array(q_start, dtype=float)]
    for _ in range(max_steps):
        n = np.linalg.svd(jacobian(panda, q))[2][-1]                # the right singular vector with no singular value
        n = sign * n if previous is None else n * np.sign(n @ previous)   # an SVD does not fix the sign: keep going the same way
        q_next = q + step * n
        if np.any(q_next < panda.lower) or np.any(q_next > panda.upper):
            break                                                   # a joint has reached its limit
        q, info = ik_dls(panda, T_hold, q_next)                     # remove the small drift of the hand
        previous = n
        visited.append(q.copy())
    return np.array(visited)

n_home = np.linalg.svd(jacobian(panda, PANDA_HOME))[2][-1]
print("null direction at the home pose:", n_home.round(2) + 0.0)
print("J @ n =", (jacobian(panda, PANDA_HOME) @ n_home).round(12) + 0.0)

one_way, other_way = self_motion(PANDA_HOME, T_home, +1), self_motion(PANDA_HOME, T_home, -1)
sweep = np.vstack([other_way[::-1], one_way])                       # from one end, through home, to the other end
hand_poses = np.array([fk(panda, q)[1] for q in sweep])
elbow_path = np.array([fk(panda, q)[0][3][:3, 3] for q in sweep])        # the origin of joint 4's frame: the elbow
print(f"\n{len(sweep)} configurations.  Joint 1 goes from {np.rad2deg(sweep[0, 0]):.0f}° to {np.rad2deg(sweep[-1, 0]):.0f}°;"
      f"  the elbow swings from y = {elbow_path[0, 1]:.2f} m on one side to y = {elbow_path[-1, 1]:.2f} m on the other")
print(f"largest movement of the hand along the way: {1000 * np.abs(hand_poses[:, :3, 3] - T_home[:3, 3]).max():.2f} mm,"
      f"  {np.rad2deg(max(np.linalg.norm(log_so3(T[:3, :3] @ T_home[:3, :3].T)) for T in hand_poses)):.3f}°")
"""))

CELLS.append(code(r"""
# MuJoCo draws every 12th configuration: about 6 to 10 s on the build machine's CPU, under load (a laptop may differ)
there_and_back = np.r_[sweep[::12], sweep[::-12]]                   # every 12th configuration, forwards then backwards
clip = []
for q in there_and_back:
    panda_data.qpos[:7] = q; mujoco.mj_forward(panda_model, panda_data)
    clip.append(render(panda_model, panda_data, camera=camera))
show_video(clip, fps=12, width=480)
"""))

CELLS.append(md(r"""
**What to notice**

* At the home pose the null direction involves joints 1, 3, 5 and 7 only (the other entries are zero), and
  $J\,n$ is zero in all six components.
* Along the sweep joint 1 turns through 250° and the elbow swings from one side of the arm to the other, while
  the hand stays where it is to within a twentieth of a millimetre and a hundredth of a degree. In the clip the
  gripper looks pinned in space while the arm swings around it.
* The configurations of the sweep are samples of a continuous curve of solutions, all for the same hand pose.
  The curve ends where a joint reaches its limit.
"""))

CELLS.append(md(r"""
### Using the spare freedom

A null space is a place to put a second wish that must not disturb the first. Take any joint move $z$ you would
like (towards a comfortable posture, away from a joint limit, away from an obstacle) and remove the part of it
that would move the hand:

$$\Delta q = \underbrace{J^{+} e}_{\text{move the hand}} \;+\; \underbrace{(I - J^{+} J)\,z}_{\text{and nothing else}} .$$

$I - J^{+}J$ is the projector onto the null space: whatever you feed it, $J$ times the result is zero. That
is the `q_posture` branch of `ik_dls`, with $z = k\,(q_\text{posture} - q)$: "while solving for the hand, lean
towards this posture". The cell below starts from the pose that 4.5 found and solves for the home pose of the
hand three times: with no preference, and with a preferred posture taken from either side of the sweep above.
"""))

CELLS.append(code(r"""
J = jacobian(panda, PANDA_HOME)
N = np.eye(7) - np.linalg.pinv(J) @ J                               # the null-space projector at the home pose
z = np.array([1.0, -2.0, 0.5, 3.0, -1.0, 0.7, 2.0])                 # any joint move at all
print("hand velocity of z:           ", (J @ z).round(3))
print("hand velocity of projected z: ", (J @ N @ z).round(12) + 0.0)

quarter = len(sweep) // 4
postures = {"no preference": None, "lean to one side": sweep[quarter], "lean to the other": sweep[-quarter]}
print()
for name, q_posture in postures.items():
    q_found, info = ik_dls(panda, T_home, q_solution, q_posture=q_posture, k_posture=0.5)
    T_found = fk(panda, q_found)[1]
    print(f"{name:18s} converged: {info['converged']};  hand at {T_found[:3, 3].round(3) + 0.0};"
          f"  elbow at y = {fk(panda, q_found)[0][3][1, 3].round(2) + 0.0:5.2f} m;  joint 1 at {np.rad2deg(q_found[0]).round(0) + 0.0:4.0f}°")
"""))

CELLS.append(md(r"""
**What to notice.** The arbitrary joint move $z$ would move the hand in all six components; after projection
its effect on the hand is zero. In the three solves the hand ends at the same position each time, with the
elbow in the middle, on one side, or on the other (joint 1 at about 0°, 66° and −67°). The primary task picked
the curve of solutions; the posture term picked the point on it. This is how a redundant arm is kept away
from its joint limits and in a comfortable pose while its hand does the work.
"""))

CELLS += quiz_cells("4.3",
    "Lock joint 3 of the Panda at a fixed angle, so that six joints remain free. The hand has to hold one given "
    "position and orientation, well inside the workspace. How many joint configurations of the six free joints "
    "do that, in general?",
    ["A finite number, isolated from each other: six equations in six unknowns leave no free parameter",
     "A continuous family: the elbow can still swing while the hand stays where it is",
     "Exactly one, because six equations in six unknowns have a unique solution",
     "None: a full hand pose needs the freedom of all seven joints to be reachable at all"],
    "A",
    "Count: six unknowns under six constraints leave no free parameter, so the solutions are separate points, "
    "not a curve. The swinging elbow of this section needs the seventh joint: it is the one-parameter family that seven "
    "unknowns under six constraints leave, and locking a joint picks out isolated points on that curve. "
    "Six nonlinear equations in six unknowns do not have a unique solution, though: the planar arm of 4.1 already "
    "had two for two equations, and a general six-joint arm can have up to sixteen (elbow up or down, wrist "
    "flipped or not, and so on). And six joints are enough to reach a pose: six-joint arms are the industrial "
    "standard for exactly that reason. In terms of the Jacobian: with joint 3 locked, J loses a column and "
    "becomes 6 x 6, and away from singularities a square Jacobian has no null space.")

# ------------------------------------------------------------------------------------------------------ real robot
CELLS.append(md(r"""
## On a real robot

> **Closed form where it exists.** Most six-joint industrial arms are designed with a "spherical wrist" (the
> last three axes meet in a point) because that makes IK solvable in closed form: position by the first three
> joints, orientation by the last three, up to eight solutions returned in microseconds. Tools such as IKFast
> generate such solvers from a robot description. The Panda has seven joints and offsets at the wrist, so it is
> solved iteratively, as here.
>
> **Iterative solvers are what you built, plus care.** Production solvers (TRAC-IK, the IK in Pinocchio, Drake
> or MoveIt, `mink` for MuJoCo) use the same damped steps. On top they add what the experiment in 4.5 showed is
> needed: restarts from several seeds, joint limits handled inside the optimisation instead of by clipping,
> posture and collision terms in the null space, and a time budget.
>
> **Most of the time nobody solves IK to convergence.** A controller running at 1 kHz takes *one* damped step
> per tick towards a target that is itself moving a little per tick. This "differential IK" is the path
> following of 4.5 at a finer grain, and it is how teleoperation and visual servoing work. Part 7 turns
> the same Jacobian around to control forces at the hand.
>
> **Singularities are planned around.** Near a singularity the joints must move fast for small hand motions,
> and a real controller will hit its velocity limits, slow down, or fault. Motion planners keep paths away from
> them, and the null space is used to keep manipulability up. The other side of the coin: a straight arm can
> carry a large load along its length with little joint torque, which is why you lock your elbows to hold
> something heavy.
>
> **The model is the limit of accuracy.** IK returns joint angles for the arm in the model. Link lengths that
> are off by a millimetre and encoders that are off by a tenth of a degree move the real hand by millimetres,
> so precise tasks close the loop with a camera or a touch sensor instead of trusting kinematics alone.
"""))

# ------------------------------------------------------------------------------------------------------ takeaways
CELLS.append(md(r"""
## Takeaways

* Inverse kinematics asks for joint angles that put the hand at a given pose. It can have several answers,
  none, or a whole family, and only special arms have a formula.
* **The Jacobian is the local linear map from joint velocity to hand velocity. Column $i$ is what joint $i$
  does to the hand when it turns alone**: axis crossed with lever arm, and (in 3-D) the axis itself.
* A **singularity** is a pose where $J$ loses rank: the hand loses a direction, and inverting $J$ asks for
  unbounded joint speeds. The singular values of $J$ are the half-lengths of the manipulability ellipse, and
  they show a singularity coming.
* **IK follows the Jacobian backwards in small steps.**

| Step | Formula | Character |
|---|---|---|
| Jacobian transpose | $\alpha\,J^\top e$ | gradient descent: safe, slow, a step size to tune |
| Pseudo-inverse | $J^{+} e$ | Newton: fast, explodes near singularities |
| Damped least squares | $J^\top (J J^\top + \lambda^2 I)^{-1} e$ | Newton far from singularities, gradient-like near them |

* Iterative IK is a local method: it works nearly always from a nearby start, less often from far away.
  Following a path is the easy case; an isolated far target needs restarts.
* With more joints than the task needs, the **null space** of $J$ holds motions that leave the hand still, and
  the projector $I - J^{+}J$ lets a second objective use them.

**This closes notebook 1.** You can now describe where things are (Part 2), compute where the hand is (Part 3),
and find joint angles that put it where you want (this Part). All of it is geometry: every arm in this
notebook moved because we wrote its joint angles down. A real arm has mass, and its motors produce torques,
not angles.

**Next: notebook 2, physics and control, starting with Part 5, dynamics and simulation.** What torque does it
take to move an arm, and what does the arm do when you apply one?
"""))
