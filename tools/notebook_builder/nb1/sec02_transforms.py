"""Part 2 · Rotations and rigid transforms.

The reference Part: later sections copy its shape.  Order of a Part: header (why, what you build), the video, then
numbered subsections that each go intuition -> maths -> code from the package (`src`) -> a small experiment ->
"what to notice"; quizzes where a misconception is likely; exercises; "On a real robot"; takeaways and a bridge.
"""
from common import md, code, src, video, quiz_cells, exercise_cells

PART = 2
CELLS = []

# ------------------------------------------------------------------------------------------------------ header
CELLS.append(md(r"""
---
# Part 2 · Rotations and rigid transforms

A camera on a robot's wrist reports "there is a cube 30 cm in front of me". The motors need to know where to
move the hand, and their commands are measured from the robot's base. Both statements are about the same cube,
and the numbers in them are completely different. **A position is a list of numbers only once you have said
which coordinate frame it is measured in**, and almost every bug in a first robotics project is a number that
was read in the wrong frame.

This Part builds the machinery for moving numbers between frames. It is the layer under everything else in
the course: forward kinematics (Part 3) is a chain of these transforms, a Jacobian (Part 4) is their derivative,
and perception (Part 13) uses them to bring camera pixels into the robot's frame.

**What you build**

* Rotation matrices in the plane and in space, and the one fact that makes them readable: *the columns of a
  rotation matrix are where the axes land*.
* Why the order of two rotations matters, and the two ways to read a product of rotations.
* Three other ways to write down an orientation, each with its use and its trap: axis-angle (and the exponential
  map), Euler angles (and gimbal lock), quaternions (and slerp).
* Rigid transforms: rotation and translation packed into one 4×4 matrix, so that changing frames is one matrix
  product, and a chain of frames is a chain of products.

**Notation used from here on.** A frame is an origin with three perpendicular unit axes, drawn
<span style="color:#e34948">**x red**</span>, <span style="color:#008300">**y green**</span>,
<span style="color:#2a78d6">**z blue**</span>, in the figures and in the videos. All frames are right-handed and
all angles are in radians unless a degree sign is shown. $p_a$ is the point $p$ measured in frame $a$; in code,
`p_a`. $R_{ab}$ (in code `R_a_b`) is the orientation of frame $b$ as seen from frame $a$, and $T_{ab}$
(`T_a_b`) is its full pose, orientation and position.
"""))

CELLS.append(video(2))

# ------------------------------------------------------------------------------------------------------ 2.1
CELLS.append(md(r"""
## 2.1 Rotations in the plane

Start in two dimensions, where everything can be drawn. Take the frame's two unit axes,
$\hat x = (1, 0)$ and $\hat y = (0, 1)$, and turn them counter-clockwise by an angle $\theta$:

$$\hat x \;\mapsto\; \begin{pmatrix}\cos\theta\\ \sin\theta\end{pmatrix}, \qquad
\hat y \;\mapsto\; \begin{pmatrix}-\sin\theta\\ \cos\theta\end{pmatrix}.$$

A rotation is linear (it keeps straight lines straight and the origin in place), and a linear map is fixed by
what it does to the axes. Write those two images side by side as columns and you have the whole map:

$$R(\theta) = \begin{pmatrix}\cos\theta & -\sin\theta\\ \sin\theta & \cos\theta\end{pmatrix}.$$

So there is nothing to memorise. **The first column is where the x axis lands; the second column is where the
y axis lands.** Any other point $p = (a, b)$ is $a\,\hat x + b\,\hat y$, so it lands at $a$ times the first
column plus $b$ times the second, which is the product $R\,p$.
"""))

CELLS.append(src("geometry", "rot2"))

CELLS.append(code(r"""
from r101.plot3d import XYZ                     # x red, y green, z blue: the axis colours of every figure and video

theta = np.deg2rad(35)
R = rot2(theta)
square = np.array([[0, 0], [1, 0], [1, 1], [0, 1], [0, 0]], dtype=float)    # corners, one per row

fig, (left, right) = plt.subplots(1, 2, figsize=(11.5, 4))
for i, name in enumerate("xy"):
    left.annotate("", xy=np.eye(2)[i], xytext=(0, 0), arrowprops=dict(arrowstyle="->", color=XYZ[i], alpha=0.3, lw=2))
    left.annotate("", xy=R[:, i], xytext=(0, 0), arrowprops=dict(arrowstyle="->", color=XYZ[i], lw=2.5))
    left.text(R[0, i] if i == 0 else -0.06, R[1, i] + 0.08, f"column {i + 1} = ({R[0, i]:.2f}, {R[1, i]:.2f})",
              color=XYZ[i], ha="left" if i == 0 else "right")      # each label on its own side of the y axis
left.set(xlim=(-1.6, 1.6), ylim=(-0.7, 1.6), aspect="equal")
finish(left, "The columns of R(35°): the rotated axes", "x", "y")

right.plot(*square.T, color=MUTED, lw=1.5, label="original")
for k, deg in enumerate([30, 75, 120]):
    turned = square @ rot2(np.deg2rad(deg)).T           # R @ p for every corner p (the corners are rows)
    right.plot(*turned.T, color=PALETTE[k], label=f"rotated {deg}°")
    right.plot(*turned[2], "o", color=PALETTE[k])       # follow one corner
right.plot(*square[2], "o", color=MUTED)
right.set(xlim=(-1.6, 1.6), ylim=(-0.7, 1.6), aspect="equal")
finish(right, "The same matrix moves every point", "x", "y", legend=False)
right.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0))     # beside the axes, off the shapes
plt.tight_layout(); plt.show()
"""))

CELLS.append(md(r"""
The square keeps its shape: side lengths and right angles are unchanged, and only its orientation differs.
That is what "rotation" means, and it shows up as two properties of the matrix that are worth checking once by
hand.
"""))

CELLS.append(code(r"""
R = rot2(np.deg2rad(35))
print("R =\n", R.round(3))
print("\nR.T @ R =\n", (R.T @ R).round(12) + 0.0)          # + 0.0 turns "-0." into "0."
print("\ndet R =", round(np.linalg.det(R), 12))

a, b = 0.4, 1.1
print("\nR(a) R(b) == R(a + b):", np.allclose(rot2(a) @ rot2(b), rot2(a + b)))
print("R(a) R(b) == R(b) R(a):", np.allclose(rot2(a) @ rot2(b), rot2(b) @ rot2(a)))
"""))

CELLS.append(md(r"""
**What to notice**

* $R^\top R = I$. The columns are unit vectors at right angles to each other, because they are the axes of a
  frame. The practical consequence: **the inverse of a rotation is its transpose**. Undoing a rotation costs
  nothing, and never needs `np.linalg.inv`.
* $\det R = +1$. A matrix with perpendicular unit columns and determinant $-1$ is a mirror image, not a rotation.
  The matrices with both properties are called $SO(2)$ in the plane and $SO(3)$ in space
  ("special orthogonal": orthogonal, with determinant one).
* In the plane, rotations add up, $R(a)\,R(b) = R(a+b)$, so the order does not matter. Enjoy that while it
  lasts: it stops being true in three dimensions.
"""))

# ------------------------------------------------------------------------------------------------------ 2.2
CELLS.append(md(r"""
## 2.2 Rotations in 3-D

In space there are three axes to turn about. Turning about $z$ is the planar rotation with the $z$ coordinate
left alone, and the other two follow the same pattern:

$$R_x(a) = \begin{pmatrix}1&0&0\\0&\cos a&-\sin a\\0&\sin a&\cos a\end{pmatrix},\quad
R_y(a) = \begin{pmatrix}\cos a&0&\sin a\\0&1&0\\-\sin a&0&\cos a\end{pmatrix},\quad
R_z(a) = \begin{pmatrix}\cos a&-\sin a&0\\\sin a&\cos a&0\\0&0&1\end{pmatrix}.$$

The positive direction is given by the right-hand rule: point your right thumb along the axis and your fingers
curl the way a positive angle turns. (The sign pattern of $R_y$ looks flipped. It is the same rule: $y$ turns
$z$ towards $x$.)
"""))

CELLS.append(src("geometry", "rotx", "roty", "rotz"))

CELLS.append(md(r"""
Every 3-D rotation, however it was built, is a 3×3 matrix with the two properties from 2.1, and the reading
rule is unchanged: **column 1 is where the x axis lands, column 2 the y axis, column 3 the z axis.**

The next cell draws a rotation as a frame, so the columns can be read off the picture. The 3-D drawing helpers
come from the course package (`r101/plot3d.py`, a page of matplotlib, worth a skim but not the subject here).
"""))

CELLS.append(code(r"""
from r101.plot3d import axes_3d, draw_frame, draw_box, clip_3d      # the course's 3-D drawing helpers

R = rotz(np.deg2rad(40)) @ rotx(np.deg2rad(30))
print("R =\n", R.round(2))

fig = plt.figure(figsize=(5.2, 4.8))
ax = axes_3d(fig, title="Solid: the columns of R.  Faint: the world axes")
draw_frame(ax, alpha=0.25)
draw_frame(ax, R)
for i, name in enumerate("xyz"):
    ax.plot([], [], color=XYZ[i], label=f"{name} axis lands at ({R[0, i]:.2f}, {R[1, i]:.2f}, {R[2, i]:.2f})")
ax.legend(loc="lower left", bbox_to_anchor=(0.0, -0.12))
plt.show()
"""))

CELLS.append(md(r"""
The three positions in the legend are the tips of the three solid arrows, and they are the three columns of
the printed `R`.

A rotation matrix gets used in three ways, and it helps to know which one you are looking at:

1. **As an orientation.** $R_{ab}$ describes frame $b$ from frame $a$: its columns are $b$'s axes, written in
   $a$'s coordinates. "The gripper's orientation in the base frame" is this use.
2. **As a change of coordinates.** The same matrix converts a vector's coordinates from frame $b$ to frame $a$:
   $v_a = R_{ab}\, v_b$. (Check it with $v_b = (1, 0, 0)$, $b$'s own x axis: the product is the first column.)
3. **As a motion.** $R\,v$ is the vector $v$ turned to a new place, everything measured in one fixed frame.
   The square in 2.1 was this use.

The arithmetic is identical in all three; what changes is what the numbers refer to. Subscripts are how
you keep track: in $v_a = R_{ab}\,v_b$ the inner pair of $b$'s meets and cancels.
"""))

# ------------------------------------------------------------------------------------------------------ order
CELLS.append(md(r"""
### Order matters

Take a box and give it two quarter turns, one about the world's x axis and one about the world's z axis. Do it
in both orders and compare. (Try it now with a book or your phone.)
"""))

CELLS.append(code(r"""
quarter = np.pi / 2

def draw(ax, i, s):                                  # s from 0 to 1: the first quarter turn; from 1 to 2: the second
    first, second = quarter * min(s, 1.0), quarter * max(s - 1.0, 0.0)
    R = rotz(second) @ rotx(first) if i == 0 else rotx(second) @ rotz(first)
    draw_box(ax, R); draw_frame(ax, R, length=0.7)

frames = clip_3d(["about x, then about z", "about z, then about x"], draw, np.linspace(0, 2, 60))
show_video(frames, fps=20, width=480)
"""))

CELLS.append(md(r"""
Same two turns, different result: the box ends up standing on a different face. In matrix terms,
$R_z R_x \neq R_x R_z$. Rotations in 3-D **do not commute**, and so a product of rotations needs a reading
rule. There are two, and they describe the same matrix.

Take $R = R_z(a)\,R_x(b)$ acting on a vector, $R\,v = R_z(a)\,\big(R_x(b)\,v\big)$.

* **Fixed axes, read right to left.** The matrix next to the vector acts first, and each rotation is about an
  axis of the world frame, which never moves.
* **Moving axes, read left to right.** Start with the body's frame aligned with the world. Each rotation is
  about an axis of the *body's* frame, which has been carried along by the rotations before it.

The second reading says: turn about $z$ by $a$, then about the body's *new* x axis by $b$. That gives the same
matrix as the first because "turn about the new x axis" is, seen from the world, the matrix
$R_z(a)\,R_x(b)\,R_z(a)^\top$ (undo the first turn, turn about x, redo the first turn). Applying it after
$R_z(a)$ leaves $R_z(a)\,R_x(b)$. The cell below checks this with numbers.
"""))

CELLS.append(code(r"""
a, b = np.deg2rad(90), np.deg2rad(90)
print("Rz Rx =\n", (rotz(a) @ rotx(b)).round(2) + 0.0)
print("Rx Rz =\n", (rotx(b) @ rotz(a)).round(2) + 0.0)

about_new_x = rotz(a) @ rotx(b) @ rotz(a).T          # a turn by b about the body's x axis, after the body turned by Rz(a)
print("\nmoving-axes reading (z, then the new x) equals Rz Rx:", np.allclose(about_new_x @ rotz(a), rotz(a) @ rotx(b)))
"""))

CELLS += quiz_cells("2.1",
    "R = Ry(90°) Rz(90°) is applied to the vector v = (1, 0, 0), with both rotations about the fixed world axes. "
    "Where does v land?",
    ["(0, 1, 0): Rz turns it onto the y axis first, and Ry then leaves the y axis where it is",
     "(0, 0, -1): Ry tips it onto the negative z axis first, and Rz then leaves the z axis where it is",
     "(0, 0, 1): Ry tips it onto the positive z axis first, and Rz then leaves the z axis where it is",
     "(1, 0, 0): the two quarter turns are about perpendicular axes, so they cancel for this vector"], "A",
    "R v = Ry (Rz v): the matrix next to the vector acts first, so with fixed world axes a product is read right "
    "to left. Rz(90°) takes x to y, and a rotation about y does not move the y axis. Reading left to right about "
    "world axes (Ry first) gives (0, 0, -1), which is what the product Rz Ry does: a different rotation. "
    "(0, 0, 1) makes the same mistake and also gets the sign of Ry wrong: y turns z towards x, so x goes to -z. "
    "Turns about perpendicular axes do not cancel; only a turn about the same axis, the other way, undoes one. "
    "This R is a single turn of 120° about the diagonal (1, 1, 1), which takes x to y, y to z and z to x. "
    "Check with (roty(np.pi / 2) @ rotz(np.pi / 2))[:, 0]: the answer is the first column of R.")

# ------------------------------------------------------------------------------------------------------ 2.3
CELLS.append(md(r"""
## 2.3 Axis-angle and the exponential map

A 3×3 matrix has nine numbers, but an orientation has only three degrees of freedom (the six constraints in
$R^\top R = I$ remove the rest). Nine numbers that must satisfy six constraints are awkward to optimise over, to
interpolate, or to output from a neural network. So robotics uses several smaller descriptions of a rotation.
The next three sections cover the ones you will meet, starting with the most geometric.

**Any rotation, however it was composed, is a single turn by some angle $\theta$ about some axis $\hat n$**
(Euler's rotation theorem). Multiply the two together and you have a **rotation vector**
$w = \theta\,\hat n$: three numbers, whose direction is the axis and whose length is the angle.

To turn $w$ into a matrix, think of spinning at a constant rate. A point $p$ on a body that spins about
$\hat n$ at one radian per second has velocity $\dot p = \hat n \times p$: at right angles to both the axis and
the point's position. A cross product with a fixed vector is a linear map, so it can be written as a matrix,
$\hat n \times p = [\hat n]_\times\, p$, where $[\,\cdot\,]_\times$ is the *skew-symmetric* matrix built by
`skew` below. That makes $\dot p = [\hat n]_\times\,p$ a linear differential equation, and its solution after
$\theta$ seconds is a matrix exponential:

$$p(\theta) = \exp\!\big(\theta\,[\hat n]_\times\big)\,p(0) \qquad\Longrightarrow\qquad R = \exp\!\big([w]_\times\big).$$

This is the **exponential map**. Because $[\hat n]_\times^3 = -[\hat n]_\times$, the infinite series collapses
to three terms, known as Rodrigues' formula:

$$R = I + \sin\theta\,[\hat n]_\times + (1 - \cos\theta)\,[\hat n]_\times^2 .$$

`exp_so3` is that formula. `log_so3` is its inverse: from a matrix back to the rotation vector.
"""))

CELLS.append(src("geometry", "skew", "exp_so3", "log_so3"))

CELLS.append(code(r"""
axis = np.array([0.5, -0.5, 0.7]) / np.linalg.norm([0.5, -0.5, 0.7])
w = np.deg2rad(140) * axis                                          # a rotation vector: 140° about a tilted axis
turns = np.array([exp_so3(s * w) for s in np.linspace(0, 1, 60)])   # scale w from zero to its full length

fig = plt.figure(figsize=(5.2, 4.8))
ax = axes_3d(fig, title="One rotation vector, swept from 0 to its full length")
draw_frame(ax, alpha=0.25)
draw_frame(ax, exp_so3(w))
for i in range(3):
    ax.plot(*turns[:, :, i].T, color=XYZ[i], lw=1.2, ls="--")        # the path of the tip of axis i
ax.quiver(0, 0, 0, *(1.4 * axis), color=PALETTE[4], linewidth=3, arrow_length_ratio=0.1)     # pink (yellow is kept for the hand)
ax.text(*(1.55 * axis), "axis", color=PALETTE[4], ha="center")
plt.show()
"""))

CELLS.append(md(r"""
The dashed curves are the paths of the three axis tips as the rotation vector grows from zero to `w`: circular
arcs around the pink axis, from the faint world frame to the solid rotated one. Scaling a rotation vector
scales the angle and keeps the axis. Now three numerical
checks: against `rotz`, against the infinite series, and the round trip through `log_so3`.
"""))

CELLS.append(code(r"""
angle = 0.7
print("exp_so3([0, 0, angle]) == rotz(angle):", np.allclose(exp_so3([0, 0, angle]), rotz(angle)))

K, term, series = skew(w), np.eye(3), np.eye(3)
for n in range(1, 30):                       # exp(K) = I + K + K²/2! + K³/3! + ...
    term = term @ K / n
    series = series + term
print("Rodrigues' formula == the series:     ", np.allclose(exp_so3(w), series))

w_back = log_so3(exp_so3(w))
print("log_so3(exp_so3(w)) == w:             ", np.allclose(w_back, w))
print(f"angle = |w| = {np.rad2deg(np.linalg.norm(w_back)):.1f}°,  axis = w / |w| = {(w_back / np.linalg.norm(w_back)).round(3)}")
"""))

CELLS.append(md(r"""
**What to notice**

* Three numbers, no constraints: any vector in $\mathbb R^3$ is a valid rotation vector. That is why optimisers
  and learned policies often work with small rotation vectors and apply them through `exp_so3`.
* `log_so3` answers the question "what single turn takes me from here to there?". For two orientations
  $R_1, R_2$, the vector `log_so3(R1.T @ R2)` is the turn from one to the other, written in the axes of
  frame 1, and its length is the angle between them. (`log_so3(R2 @ R1.T)` is the same turn written in world
  axes: same length, different components.) Part 4 uses this as the orientation error that inverse kinematics
  drives to zero.
* The price: `log_so3` returns an angle in $[0, \pi]$, so rotation vectors that differ by a full turn are the
  same rotation, and near $\pi$ the axis flips sign abruptly. Rotation vectors are for *small* differences
  between orientations, not for storing an orientation that may wander anywhere.
"""))

# ------------------------------------------------------------------------------------------------------ 2.4
CELLS.append(md(r"""
## 2.4 Euler angles and gimbal lock

The description people reach for first is three angles about three axes. This course uses **roll, pitch, yaw**:

$$R = R_z(\text{yaw})\;R_y(\text{pitch})\;R_x(\text{roll}).$$

Read with fixed axes (right to left): roll about the world's x, then pitch about the world's y, then yaw about the
world's z. Read with moving axes (left to right): yaw about z, then pitch about the body's new y, then roll about
the body's newest x. Euler angles are easy to read ("nose up by ten degrees") and that is their value. There are
a dozen other conventions (other axes, other orders), so numbers called "Euler angles" mean nothing until you know
which one produced them.
"""))

CELLS.append(src("geometry", "rpy_to_R", "R_to_rpy"))

CELLS.append(md(r"""
The trap appears when you ask how the body *turns* as the three angles change. Use the moving-axes reading.
Changing yaw spins the body about the world's z axis. Changing pitch spins it about the y axis after the yaw.
Changing roll spins it about the x axis after yaw and pitch. The body's angular velocity $\omega$ (axis of
spin times rate of spin, as in 2.3), written in world axes, is the sum of the three:

$$\omega \;=\; \underbrace{\begin{pmatrix} | & | & | \\ R_z R_y\,\hat x & R_z\,\hat y & \hat z \\ | & | & | \end{pmatrix}}_{E(\text{pitch},\ \text{yaw})}
\begin{pmatrix}\dot{\text{roll}}\\ \dot{\text{pitch}}\\ \dot{\text{yaw}}\end{pmatrix}.$$

The three columns of $E$ are the three axes the angles turn about, in world coordinates. To be able to turn the body in every
direction, those three axes must span 3-D space. The smallest singular value of $E$ measures how close they
are to failing (zero means the three axes lie in one plane).
"""))

CELLS.append(code(r"""
def euler_rate_map(roll, pitch, yaw):
    '''3x3 matrix E with: angular velocity = E @ [roll rate, pitch rate, yaw rate].'''
    x, y, z = np.eye(3)
    return np.column_stack([rotz(yaw) @ roty(pitch) @ x,     # roll turns about the body's x axis
                            rotz(yaw) @ y,                   # pitch turns about the y axis after the yaw
                            z])                              # yaw turns about the world's z axis

# check E against a finite difference: nudge the angles, read off the small turn with log_so3
# (R_next @ R_now.T, not R_now.T @ R_next: the turn in world axes, the axes E's columns are written in)
rpy, rates, eps = np.array([0.3, 0.5, -0.4]), np.array([0.2, -0.7, 0.4]), 1e-6     # eps: a tiny time step
R_now, R_next = rpy_to_R(*rpy), rpy_to_R(*(rpy + rates * eps))
print("angular velocity, from E:          ", (euler_rate_map(*rpy) @ rates).round(4))
print("angular velocity, by differencing: ", (log_so3(R_next @ R_now.T) / eps).round(4))
"""))

CELLS.append(code(r"""
pitch_deg = np.linspace(-90, 90, 181)
smallest = [np.linalg.svd(euler_rate_map(0.0, np.deg2rad(d), 0.0), compute_uv=False)[-1] for d in pitch_deg]

fig, ax = plt.subplots(figsize=(8, 3.4))
ax.plot(pitch_deg, smallest)
ax.plot([-90, 90], [smallest[0], smallest[-1]], "o", color=PALETTE[7], label="gimbal lock")
ax.set_xticks(np.arange(-90, 91, 30))
finish(ax, "How far the three Euler axes are from lying in one plane", "pitch (degrees)", "smallest singular value of E")
plt.show()

E_lock = euler_rate_map(0.0, np.pi / 2, 0.0)
print("at pitch = 90°:  roll axis =", E_lock[:, 0].round(3), "  yaw axis =", E_lock[:, 2].round(3))
"""))

CELLS.append(md(r"""
At a pitch of ±90° the roll axis has been tipped onto the yaw axis: the two are the same line (with opposite
signs here), the three columns of $E$ lie in a plane, and the smallest singular value is zero. This is **gimbal
lock**. Two consequences, both visible in code:
"""))

CELLS.append(code(r"""
# 1. At the lock, different angle triples give the same orientation: only (roll - yaw) matters.
A = rpy_to_R(np.deg2rad(50), np.pi / 2, np.deg2rad(20))
B = rpy_to_R(np.deg2rad(30), np.pi / 2, np.deg2rad(0))
print("rpy (50°, 90°, 20°) and (30°, 90°, 0°) are the same rotation:", np.allclose(A, B))

# 2. Near the lock, an ordinary slow turn needs enormous angle rates.
omega = np.array([1.0, 0.0, 0.0])                       # spin at 1 rad/s about the world's x axis
for d in [0, 60, 85, 89.9]:
    rates = np.linalg.solve(euler_rate_map(0.0, np.deg2rad(d), 0.0), omega)
    print(f"pitch {d:5.1f}°:  roll, pitch, yaw rates needed = {rates.round(1)}")
"""))

CELLS.append(md(r"""
**What to notice.** At a pitch of 0° the angle rates equal the spin. At 60° they have already doubled, and at
89.9° the same gentle spin of 1 rad/s asks roll and yaw to race at about 573 rad/s each. Both rates have the
same sign; they nearly cancel because the roll axis now points opposite to the yaw axis (the two axes printed
under the plot), and the 1 rad/s is the small difference that is left. A controller or a filter that works in
Euler angles will misbehave there, and a network trained to output them sees a target that jumps. Robots avoid
the problem by keeping Euler angles for *displaying* an orientation to a person and doing the arithmetic in
something else.
"""))

CELLS += quiz_cells("2.2",
    "A drone stores its attitude as roll, pitch and yaw (the convention above) and pitches up to exactly 90°. "
    "What has been lost?",
    ["A degree of freedom of the description: the roll and yaw axes now coincide, so some turns of the body "
     "would need infinite roll and yaw rates",
     "A degree of freedom of the drone: with two axes aligned, its body can no longer physically rotate about the "
     "third direction until it pitches back down",
     "Only uniqueness: several angle triples now describe the same attitude, but every angular velocity still "
     "corresponds to some finite roll, pitch and yaw rates",
     "Orthogonality: the matrix Rz Ry Rx built from the three angles is no longer a valid rotation at 90°, so it "
     "has to be re-normalised"], "A",
    "Gimbal lock is a defect of the three-angle coordinates, not of the rigid body: the drone itself can still "
    "rotate any way it likes. At 90° of pitch the roll and yaw "
    "columns of E are parallel, so E has rank 2: angular velocities outside that plane need unbounded angle rates. "
    "Uniqueness is lost as well (only roll minus yaw matters), but that is not the only loss. The matrix "
    "Rz Ry Rx is a perfectly good rotation at every pitch, and the drone is free to turn; a physical gimbal mount "
    "would bind, a free body does not.")

# ------------------------------------------------------------------------------------------------------ 2.5
CELLS.append(md(r"""
## 2.5 Quaternions

A **unit quaternion** stores the axis-angle description in a form that composes without trigonometry and has
no bad spots. For a turn by $\theta$ about the unit axis $\hat n$,

$$q = \big(w,\ x,\ y,\ z\big) = \Big(\cos\tfrac{\theta}{2},\ \ \sin\tfrac{\theta}{2}\,\hat n\Big), \qquad \lVert q \rVert = 1 .$$

Four numbers with one constraint (unit length). That one constraint is cheap to restore after numerical
drift: divide by the norm. Two rotations compose with the quaternion product `quat_mul`, which matches the
matrix product. And there is no gimbal lock: every orientation has a quaternion, and nearby orientations have
nearby quaternions.

Quaternions appear here as a tool, without their algebra: you need to convert to and from matrices, multiply,
and interpolate. This course stores them as `[w, x, y, z]`, scalar first, as MuJoCo does.
"""))

CELLS.append(src("geometry", "quat_from_R", "R_from_quat", "quat_mul", "slerp"))

CELLS.append(code(r"""
angle, axis = np.deg2rad(90), np.array([0.0, 0.0, 1.0])
q = np.r_[np.cos(angle / 2), np.sin(angle / 2) * axis]
print("quaternion of a 90° turn about z:", q.round(4))
print("R_from_quat(q) == rotz(90°):     ", np.allclose(R_from_quat(q), rotz(angle)))

R_a, R_b = rpy_to_R(0.3, -0.5, 1.2), exp_so3([0.4, 0.1, -0.9])
q_a, q_b = quat_from_R(R_a), quat_from_R(R_b)
print("quat_mul matches the matrix product:", np.allclose(R_from_quat(quat_mul(q_a, q_b)), R_a @ R_b))
print("q and -q give the same matrix:      ", np.allclose(R_from_quat(q), R_from_quat(-q)))
"""))

CELLS.append(md(r"""
The last line is the one oddity to remember: **$q$ and $-q$ are the same rotation.** Every entry of
`R_from_quat` is a product of two components of $q$, so flipping the sign of all four changes nothing. Each
orientation therefore has two quaternions, on opposite sides of the unit sphere in 4-D (a "double cover").
`quat_from_R` picks the one with $w \ge 0$.

### Interpolating orientations: slerp

A robot often needs the orientations *between* two given ones: a smooth hand motion, or a camera pose between
two timestamps. The natural answer is the single turn from one to the other (2.3), carried out at constant
speed. On the unit sphere of quaternions that is the great-circle arc between $q_0$ and $q_1$, and walking it
at constant speed is **spherical linear interpolation**:

$$\text{slerp}(q_0, q_1, t) = \frac{\sin\big((1-t)\,\Omega\big)}{\sin\Omega}\,q_0 + \frac{\sin\big(t\,\Omega\big)}{\sin\Omega}\,q_1,
\qquad \cos\Omega = q_0 \cdot q_1 .$$

`slerp` first flips $q_1$ to $-q_1$ if the two are more than a quarter of the sphere apart, so that it takes the
short way round. Compare it with the obvious alternative, interpolating the three Euler angles linearly. Both
clips below start and end at the same two orientations; the red curve traces the tip of the body's x axis.
"""))

CELLS.append(code(r"""
rpy_0, rpy_1 = np.deg2rad([0, 0, 0]), np.deg2rad([120, 60, 120])
q_0, q_1 = quat_from_R(rpy_to_R(*rpy_0)), quat_from_R(rpy_to_R(*rpy_1))
ts = np.linspace(0, 1, 60)
R_slerp = [R_from_quat(slerp(q_0, q_1, t)) for t in ts]
R_euler = [rpy_to_R(*((1 - t) * rpy_0 + t * rpy_1)) for t in ts]

def draw(ax, i, k):
    Rs = [R_slerp, R_euler][i]
    draw_box(ax, Rs[k]); draw_frame(ax, Rs[k], length=0.9)
    ax.plot(*np.array([0.9 * R[:, 0] for R in Rs[:k + 1]]).T, color=XYZ[0], lw=1.2)     # where the x tip has been

frames = clip_3d(["slerp", "Euler angles, interpolated"], draw, range(len(ts)))
show_video(frames, fps=20, width=480)
"""))

CELLS.append(md(r"""
Both arrive at the same orientation, by different routes: with slerp the body turns about one fixed axis, so
the tip of its x axis draws a circular arc; with interpolated Euler angles the axis of the turn keeps changing
and the tip takes a longer way round. To put a number on it, measure how fast the body is turning at each
moment: the angle between consecutive orientations (`log_so3` again)
divided by the time step.
"""))

CELLS.append(code(r"""
def turn_rate(Rs, ts):
    '''Angular speed along a sequence of orientations, in degrees per unit of t.'''
    angles = [np.linalg.norm(log_so3(R_now.T @ R_next)) for R_now, R_next in zip(Rs, Rs[1:])]
    return np.rad2deg(angles) / np.diff(ts)

mid = (ts[:-1] + ts[1:]) / 2
fig, ax = plt.subplots(figsize=(8, 3.4))
ax.plot(mid, turn_rate(R_slerp, ts), label="slerp")
ax.plot(mid, turn_rate(R_euler, ts), label="Euler angles, interpolated")
ax.set_ylim(0, None)
finish(ax, "How fast the body turns along each path", "t", "angular speed (degrees per unit t)")
plt.show()

direct = np.rad2deg(np.linalg.norm(log_so3(R_slerp[0].T @ R_slerp[-1])))
print(f"angle between the two orientations: {direct:.0f}°")
print(f"total turning along the slerp path: {np.sum(turn_rate(R_slerp, ts) * np.diff(ts)):.0f}°")
print(f"total turning along the Euler path: {np.sum(turn_rate(R_euler, ts) * np.diff(ts)):.0f}°")
"""))

CELLS.append(md(r"""
**What to notice.** Slerp turns at a constant rate and its total turning equals the angle between the two
orientations: it is the shortest path. The Euler path is longer, and it starts about twice as fast as it
ends, even though each of the three angles moves at a constant rate. A hand following it would rush the start
of the motion for no reason. The three Euler angles are not three independent "directions" of
rotation, so a straight line in them is not a straight path for the body.
"""))

CELLS += quiz_cells("2.3",
    "An orientation tracker outputs quaternions [w, x, y, z]. Between two consecutive readings its output goes "
    "from [0.02, 0.71, 0.00, 0.70] to [-0.02, -0.70, 0.00, -0.71]. What did the tracked object do?",
    ["Almost nothing: the second reading is close to the negative of the first, the same rotation",
     "It turned by about 180°: negating the vector part reverses the rotation axis",
     "It went back to where it started: the negative of a quaternion is its inverse rotation",
     "The reading is invalid: negating all four components mirrors the object, which a rigid body cannot do"], "A",
    "R_from_quat is quadratic in q, so q and -q give the same matrix; the tracker simply switched to the other "
    "of the two quaternions for (almost) the same orientation. The inverse rotation is the conjugate "
    "[w, -x, -y, -z], which negates only the vector part: reversing the axis gives a turn by the same angle the "
    "other way round, not a turn by 180°, and here w changed sign as well. Nor can a reading be a mirror image: "
    "R_from_quat of any unit quaternion is a proper rotation. This matters in practice: flip the sign of one "
    "reading before comparing two of them, because averaging, subtracting or "
    "linearly interpolating q and a near -q gives nonsense, and a network regressing quaternions needs a loss "
    "that treats q and -q as equal. slerp handles it with the sign flip on its first lines.")

# ------------------------------------------------------------------------------------------------------ 2.6
CELLS.append(md(r"""
## 2.6 Rigid transforms

A frame has an orientation *and* a position. Suppose frame $b$ sits at position $t$ in frame $a$, with
orientation $R_{ab}$. A point with coordinates $p_b$ in frame $b$ has coordinates

$$p_a = R_{ab}\,p_b + t$$

in frame $a$: first express its direction in $a$'s axes, then add where $b$'s origin is. That is a rotation
followed by a shift, and chaining two of them by hand gets messy quickly. The fix is the same trick as the bias
term in a linear layer: append a 1 to every point, and the rotate-then-shift becomes a single matrix product,

$$\begin{pmatrix} p_a \\ 1 \end{pmatrix} = \underbrace{\begin{pmatrix} R_{ab} & t \\ 0\ 0\ 0 & 1 \end{pmatrix}}_{T_{ab}} \begin{pmatrix} p_b \\ 1 \end{pmatrix}.$$

$T_{ab}$ is a 4×4 **homogeneous transform**, the **pose** of frame $b$ in frame $a$. The set of all of them is
called $SE(3)$. The payoff is composition: if you know the pose of $b$ in $a$ and the pose of $c$ in $b$, then

$$T_{ac} = T_{ab}\,T_{bc},$$

and the reading rule is the one from 2.2: **adjacent subscripts must match, and they cancel.** In code,
`T_a_c = T_a_b @ T_b_c`. If the names do not chain, the product is a bug.
"""))

CELLS.append(src("geometry", "make_T", "transform_points"))

CELLS.append(md(r"""
**A worked chain.** A camera is bolted to a robot's gripper. It sees a cube and reports the cube's position
*in the camera's frame* (cameras measure with z pointing out of the lens). The robot knows where its gripper is
*in the base frame*. The camera's mounting on the gripper was measured once, when the robot was set up.
Where is the cube in the base frame, which is the frame the arm is commanded in?

Three frames, two transforms, one point. Work outwards from the cube, one frame at a time.
"""))

CELLS.append(code(r"""
p_camera = np.array([0.03, -0.02, 0.30])                                  # the cube, as the camera reports it (metres)
T_gripper_camera = make_T(rotz(np.deg2rad(90)), [0.14, 0.00, 0.06])       # how the camera is mounted on the gripper
T_base_gripper = make_T(rpy_to_R(np.pi, 0.0, np.deg2rad(30)), [0.45, 0.10, 0.40])   # gripper pose: pointing down

p_gripper = transform_points(T_gripper_camera, p_camera)[0]               # camera frame -> gripper frame
p_base = transform_points(T_base_gripper, p_gripper)[0]                   # gripper frame -> base frame
print("cube in the camera frame: ", p_camera.round(3))
print("cube in the gripper frame:", p_gripper.round(3))
print("cube in the base frame:   ", p_base.round(3))

T_base_camera = T_base_gripper @ T_gripper_camera                         # or compose first, then apply once
print("\nsame answer from the composed transform:", np.allclose(transform_points(T_base_camera, p_camera)[0], p_base))
"""))

CELLS.append(code(r"""
fig = plt.figure(figsize=(6.2, 5.6))
ax = axes_3d(fig, lim=((0.0, 0.75), (-0.3, 0.45), (0.0, 0.75)), title="Three frames and one cube")
poses = {"base": np.eye(4), "gripper": T_base_gripper, "camera": T_base_camera}
label_at = {"base": [0.0, 0.0, -0.06], "gripper": [-0.09, 0.0, 0.04], "camera": [0.07, 0.0, 0.07]}
for name, T in poses.items():
    draw_frame(ax, T[:3, :3], T[:3, 3], length=0.08)
    ax.text(*(T[:3, 3] + label_at[name]), name, color=INK2, ha="center")
route = np.array([T[:3, 3] for T in poses.values()] + [p_base])           # base -> gripper -> camera -> cube
ax.plot(*route.T, color=MUTED, lw=1.2, ls="--")
ax.scatter(*p_base, color=PALETTE[3], marker="s", s=70, depthshade=False)
ax.text(*(p_base + [0.05, 0.0, -0.01]), "cube", color=INK2)
plt.show()
"""))

CELLS.append(md(r"""
**What to notice.** The gripper's blue z axis points down at the table, and so does the camera's; the cube
sits 30 cm along it. The same cube has three sets of coordinates, one per frame, and none of them is more
"true" than the others. The dashed line is the chain the numbers travelled along: each transform re-expresses
the point one frame closer to the base.

The chain can be walked in the other direction as well: "where is the base, as seen from the gripper?" needs
the **inverse** of a transform. Working that out is the first exercise, and using it is the second.
"""))

# ------------------------------------------------------------------------------------------------------ exercises
CELLS += exercise_cells("2.1",
    r"""
### Exercise 2.1 · Invert a rigid transform

$T_{ab}$ maps coordinates in frame $b$ to coordinates in frame $a$: $p_a = R\,p_b + t$. Its inverse $T_{ba}$
maps them back. `np.linalg.inv` would do it, but it treats $T$ as an arbitrary 4×4 matrix: it is slower, less
accurate, and it hides the structure. Solve $p_a = R\,p_b + t$ for $p_b$ on paper (remember what the inverse of
a rotation is), read off the rotation and the translation of $T_{ba}$, and implement `my_inv_T(T)`.

Return a new 4×4 matrix and leave the input unchanged.
""",
    r"""
def my_inv_T(T):
    R, t = T[:3, :3], T[:3, 3]
    # YOUR CODE HERE: build the inverse from R and t (make_T is available)
    raise NotImplementedError
""",
    r"""
def _tests(fn):
    rng = np.random.default_rng(0)
    transforms = [make_T(exp_so3(rng.normal(size=3)), rng.normal(size=3)) for _ in range(5)]
    expected = [np.linalg.inv(T) for T in transforms]
    def forbidden(*args, **kwargs):
        raise AssertionError("use the structure of T (its rotation and its translation), not np.linalg.inv")
    real_inv, np.linalg.inv = np.linalg.inv, forbidden
    try:
        for T, want in zip(transforms, expected):
            before = T.copy()
            got = fn(T)
            assert got is not None, "return the inverse transform"
            got = np.asarray(got, dtype=float)
            assert got.shape == (4, 4), f"return a 4x4 matrix, got shape {got.shape}"
            assert np.array_equal(T, before), "the input T was modified; build a new matrix instead"
            assert np.allclose(got[3], [0, 0, 0, 1]), "the bottom row of a transform must be [0, 0, 0, 1]"
            assert np.allclose(got[:3, :3], want[:3, :3]), "the rotation block is wrong: the inverse of R is R.T"
            assert not np.allclose(got[:3, 3], -T[:3, 3]), (
                "the rotation is right, but the translation is not just -t: "
                "-t is still written in frame a's axes and must be expressed in frame b's")
            assert np.allclose(got[:3, 3], want[:3, 3]), (
                "the rotation is right but the translation is wrong: solve p_a = R p_b + t for p_b "
                "and read off the constant term")
    finally:
        np.linalg.inv = real_inv
""",
    r"""
def my_inv_T(T):
    R, t = T[:3, :3], T[:3, 3]
    # p_a = R p_b + t   =>   p_b = R.T (p_a - t) = R.T p_a - R.T t
    return make_T(R.T, -R.T @ t)
""", "my_inv_T")

CELLS.append(md(r"""
The package's version, which the rest of the course imports, is the same two lines. With it, a question such as
"where is the robot's base, as seen from the gripper?" has a one-line answer.
"""))

CELLS.append(src("geometry", "inv_T"))

CELLS.append(code(r"""
T_gripper_base = inv_T(T_base_gripper)
print("the base's origin, seen from the gripper:", T_gripper_base[:3, 3].round(3))
print("T_gripper_base @ T_base_gripper is the identity:", np.allclose(T_gripper_base @ T_base_gripper, np.eye(4)))
"""))

CELLS += exercise_cells("2.2",
    r"""
### Exercise 2.2 · Where should the camera see it?

Now run the chain backwards. The robot has been told that a cube sits at `p_base`, a position in its base
frame, and wants to check its calibration: if everything is right, where should the cube show up *in the
camera's frame*?

Implement `cube_in_camera(T_base_gripper, T_gripper_camera, p_base)`. It receives the gripper's pose in the base
frame, the camera's pose in the gripper frame, and the cube's position in the base frame (an array of three
numbers), and returns the cube's position in the camera frame as an array of three numbers.

Write down the transform you need by its subscripts first. `inv_T` and `transform_points` are available.
""",
    r"""
def cube_in_camera(T_base_gripper, T_gripper_camera, p_base):
    # YOUR CODE HERE
    raise NotImplementedError
""",
    r"""
def _tests(fn):
    I = np.eye(3)
    # Case 1: no rotations anywhere, for a readable message. The camera sits at (1, 2, 3) + (0, 0, 0.1) = (1, 2, 3.1)
    #   in the base frame, so the cube at (1.1, 2, 3.6) is at (1.1, 2, 3.6) - (1, 2, 3.1) = (0.1, 0, 0.5) from it.
    #   Without rotations, several different mistakes give the same numbers here, so only the general message
    #   belongs to this case; the named ones are in case 2, where each mistake gives its own answer.
    got1 = fn(make_T(I, [1, 2, 3]), make_T(I, [0, 0, 0.1]), np.array([1.1, 2.0, 3.6]))
    assert got1 is not None, "return the cube's position"
    assert np.shape(got1) == (3,), f"return three numbers (shape (3,)), got shape {np.shape(got1)}"

    # Case 2, by hand.  Gripper: turned 90° about z, at (1, 0.4, 0.2).  Camera on the gripper: turned 90° about x,
    #   at (0.1, 0.2, 0.4).  Quarter turns, not half turns: a 180° turn (alone, or as the product of two turns) equals
    #   its own transpose, and would let "R instead of R.T" pass.
    #   Rz(-90°) sends (x, y, z) to (y, -x, z), and Rx(-90°) sends it to (x, z, -y).
    #   base -> gripper:    (1.2, 0.8, 1.1) - (1, 0.4, 0.2) = (0.2, 0.4, 0.9);      Rz(-90°) of that = (0.4, -0.2, 0.9)
    #   gripper -> camera:  (0.4, -0.2, 0.9) - (0.1, 0.2, 0.4) = (0.3, -0.4, 0.5);  Rx(-90°) of that = (0.3, 0.5, 0.4)
    T_bg, T_gc = make_T(rotz(np.pi / 2), [1, 0.4, 0.2]), make_T(rotx(np.pi / 2), [0.1, 0.2, 0.4])
    got = np.asarray(fn(T_bg, T_gc, np.array([1.2, 0.8, 1.1])), dtype=float)
    assert np.shape(got) == (3,), f"return three numbers (shape (3,)), got shape {np.shape(got)}"

    # Particular mistakes first, each recognised by the answer it produces here (all different from one another),
    # then the general checks.
    #   The two inverses in the wrong order pass case 1 (pure shifts commute):
    #   (1.2, 0.8, 1.1) - (0.1, 0.2, 0.4) = (1.1, 0.6, 0.7); Rx(-90°) -> (1.1, 0.7, -0.6);
    #   - (1, 0.4, 0.2) -> (0.1, 0.3, -0.8); Rz(-90°) -> (0.3, -0.1, -0.8)
    assert not np.allclose(got, [0.3, -0.1, -0.8]), (
        "the two inverses are applied in the wrong order: the inverse of a product reverses it, "
        "inv(A @ B) = inv(B) @ inv(A). Going from base to camera passes through the gripper frame first")
    #   R instead of R.T, also invisible in case 1: the camera sits at (1, 0.4, 0.2) + Rz(90°) (0.1, 0.2, 0.4) =
    #   (0.8, 0.5, 0.6), turned by R = Rz(90°) Rx(90°), which sends (x, y, z) to (z, x, y).  The cube relative to it is
    #   (0.4, 0.3, 0.5); R.T turns that into the right (0.3, 0.5, 0.4), R into (0.5, 0.4, 0.3).
    assert not np.allclose(got, [0.5, 0.4, 0.3]), (
        "the rotation is undone the wrong way: the inverse of a rotation R is its transpose R.T, so T_camera_base "
        "turns by R.T, not by R (inv_T builds it for you)")
    #   stopped at the gripper: the middle result above, (0.4, -0.2, 0.9)
    assert not np.allclose(got, [0.4, -0.2, 0.9]), (
        "that is the cube in the gripper frame: only T_base_gripper was undone. One more step takes it to the camera")
    #   chain run forwards, T_base_camera applied to the point: Rz(90°) Rx(90°) sends (x, y, z) to (z, x, y), so
    #   (z, x, y) of (1.2, 0.8, 1.1) = (1.1, 1.2, 0.8); + (0.8, 0.5, 0.6) = (1.9, 1.7, 1.4)
    assert not np.allclose(got, [1.9, 1.7, 1.4]), (
        "that is the chain run forwards (T_base_gripper @ T_gripper_camera applied to the point). The point is "
        "given in the base frame, so the transform you need is T_camera_base")
    #   right rotation, translation with the wrong sign (R.T p + R.T t instead of R.T p - R.T t), with R as above and
    #   t = (0.8, 0.5, 0.6) the camera's position: R.T sends (a, b, c) to (b, c, a), so R.T p = (0.8, 1.1, 1.2) and
    #   R.T t = (0.5, 0.6, 0.8); the right answer is the difference (0.3, 0.5, 0.4), the wrong one the sum (1.3, 1.7, 2.0)
    assert not np.allclose(got, [1.3, 1.7, 2.0]), (
        "the rotation is right but the translation has the wrong sign: T_camera_base = inv_T(T_base_camera) is "
        "[R.T, -R.T t], not [R.T, +R.T t] (inv_T builds it for you)")

    assert np.allclose(got1, [0.1, 0.0, 0.5]), f"case 1 (no rotations): expected [0.1, 0.0, 0.5], got {np.round(got1, 3)}"
    assert np.allclose(got, [0.3, 0.5, 0.4]), f"case 2 (with rotations): expected [0.3, 0.5, 0.4], got {np.round(got, 3)}"
""",
    r"""
def cube_in_camera(T_base_gripper, T_gripper_camera, p_base):
    T_base_camera = T_base_gripper @ T_gripper_camera          # base <- gripper <- camera
    T_camera_base = inv_T(T_base_camera)                       # the same edge of the tree, walked the other way
    return transform_points(T_camera_base, p_base)[0]
""", "cube_in_camera")

# ------------------------------------------------------------------------------------------------------ real robot
CELLS.append(md(r"""
## On a real robot

> **Transform trees.** A real robot has dozens of frames: every link, every sensor, the tool tip, the table,
> the map. They are kept as a *tree*: each frame stores its pose relative to one parent, and the pose between
> any two frames is the product along the path that joins them, inverting each edge that is walked towards the
> root. This is what ROS's `tf2` does, and what MuJoCo does when it fills `data.xpos` and `data.xmat` for
> every body. You will rarely multiply these matrices by hand again, but when a number looks wrong, the bug is
> nearly always an edge of this tree, and you now know how to check one.
>
> **Conventions will bite you.** Quaternions are `[w, x, y, z]` in MuJoCo and in this course, and
> `[x, y, z, w]` in ROS, SciPy and PyBullet. Both are unit 4-vectors, so the wrong order raises no error; the
> robot just turns the wrong way. "Euler angles" hides twelve axis orders, each in a fixed-axes and a
> moving-axes version. Before using an orientation from any library or dataset, convert one known rotation
> (say, 90° about z) and look at the numbers.
>
> **Calibration is where the error gets in.** The mathematics above is exact; the transforms are not. The
> gripper's pose comes from joint encoders and a model of the arm, and is typically good to a millimetre or a few. The
> camera's mounting, `T_gripper_camera`, has to be *measured* (hand-eye calibration), and a small angular
> error there is multiplied by the distance to whatever the camera looks at, as the cell below shows.
>
> **Libraries.** `scipy.spatial.transform.Rotation` converts between all the representations in this Part;
> Pinocchio, Drake and `spatialmath-python` provide $SE(3)$ types; MuJoCo has `mju_mulQuat`, `mju_quat2Mat`
> and friends.
"""))

CELLS.append(code(r"""
for error_deg in [0.5, 1.0, 2.0]:
    tilt = make_T(exp_so3(np.deg2rad(error_deg) * np.array([1.0, 0.0, 0.0])), np.zeros(3))   # a small mounting error
    p_wrong = transform_points(T_base_gripper @ T_gripper_camera @ tilt, p_camera)[0]
    print(f"camera mounting off by {error_deg:.1f}°  ->  cube misplaced by {1000 * np.linalg.norm(p_wrong - p_base):.1f} mm"
          f"  (it is {100 * np.linalg.norm(p_camera):.0f} cm from the camera)")
"""))

# ------------------------------------------------------------------------------------------------------ takeaways
CELLS.append(md(r"""
## Takeaways

* A position or an orientation is a set of numbers **relative to a frame**. Name the frame in the variable:
  `p_camera`, `T_base_gripper`.
* **The columns of a rotation matrix are where the axes land.** Its inverse is its transpose.
* Rotations in 3-D do not commute. A product reads right to left about fixed axes, or left to right about the
  moving body's axes.
* Four descriptions of an orientation, and what each is for:

| Representation | Numbers | Good for | Watch out for |
|---|---|---|---|
| Rotation matrix | 9 (6 constraints) | transforming points, composing | drifts away from orthogonal under repeated arithmetic |
| Rotation vector (axis × angle) | 3 | small differences, errors, optimisation steps | wraps around at 180° |
| Euler angles (roll, pitch, yaw) | 3 | showing an orientation to a person | gimbal lock; a dozen conventions |
| Unit quaternion | 4 (1 constraint) | storing, composing, interpolating (slerp) | $q$ and $-q$ are the same rotation; `wxyz` or `xyzw`? |

* A rigid transform $T_{ab}$ packs a rotation and a translation into a 4×4 matrix. **Chaining frames is matrix
  multiplication, and the subscripts tell you the order**: $T_{ac} = T_{ab}\,T_{bc}$.

**Next: Part 3, forward kinematics.** A robot arm is a chain of frames, one per link, exactly like
base → gripper → camera above, with one difference: each transform in the chain depends on a joint angle.
Multiply them from the base to the tip and you know where the hand is. That product is forward kinematics.
"""))
