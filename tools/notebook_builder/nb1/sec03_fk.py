"""Part 3 · Forward kinematics.  From joint angles to the pose of the hand: trigonometry for two links, the same
result as a product of transforms, a generic chain read from the Panda's model file and checked against MuJoCo,
and the workspace."""
from common import md, code, src, video, quiz_cells, exercise_cells

PART = 3
CELLS = []

# ------------------------------------------------------------------------------------------------------ header
CELLS.append(md(r"""
---
# Part 3 · Forward kinematics

A robot arm senses and commands one kind of number: **joint angles**. Each motor has an encoder that reports how
far its own joint has turned, and nothing else. But no task is stated in joint angles. "Pick up the cup" is a
statement about where the *hand* is. So the first question to ask of any arm is

> given the joint angles, where is the hand, and which way does it point?

The map that answers it is called **forward kinematics** (FK). "Kinematics" means geometry of motion with no
forces involved; "forward" means from the joints to the hand. It is the robot's model of its own body, and the
rest of this notebook leans on it: Part 4 runs it backwards (from a hand pose to joint angles), and later in the
course the task-space controllers of Part 7, the motion planners of Part 10 and the inverse kinematics under the
learned arm policies of Parts 16 to 19 call it many times a second.

**What you build**

* The hand position of a two-link arm from two right triangles.
* The same answer as a **product of transforms**, one per joint. This is the chain of Part 2 (base → gripper →
  camera) with one change: each transform now depends on a joint angle.
* A general chain: a list of fixed transforms and joint axes, and a few lines of `fk` that work for any serial
  arm. You read the chain of a real 7-joint arm, the Franka Panda, from its model file, and check your forward
  kinematics against the MuJoCo simulator.
* The **workspace**: the set of places the hand can reach.

**Notation.** $q = (q_1, \dots, q_n)$ are the joint angles, in radians, in code `q`. A point of the robot's
**configuration space** (Part 1) is one such list. $T_{\text{base},\,\text{tip}}(q)$, in code `T_base_tip`, is
the pose of the hand's frame in the base frame, in the notation of Part 2. This Part uses a few functions that
Parts 1 and 2 built; the next cell imports them from the course package, so that this Part also runs on its own.
"""))

CELLS.append(video(3))

CELLS.append(code(r"""
from r101.geometry import wrap_angle, rot2, exp_so3, log_so3, R_from_quat, make_T, transform_points   # Parts 1, 2
from r101.plot3d import XYZ, axes_3d, draw_frame                                                      # x red, y green, z blue
from r101.plot2d import draw_planar_arm                                                               # the arm of Part 1's figures
"""))

# ------------------------------------------------------------------------------------------------------ 3.1
CELLS.append(md(r"""
## 3.1 Two links by trigonometry

Take the simplest arm that is still an arm: two rigid links in a plane, of lengths $l_1$ and $l_2$, and two hinge
joints, the *shoulder* at the base and the *elbow* between the links.

Two conventions have to be fixed before any formula, and both are the usual ones:

* **Angles are positive counter-clockwise** (the planar rotation of Part 2).
* **Each joint angle is measured from the previous link.** $q_1$ is the angle of link 1 from the base's x axis.
  $q_2$ is the angle of link 2 *from the direction of link 1*, not from the x axis. This is what the encoder in
  the elbow measures: it sits between the two links and cannot know how the shoulder is turned. $q_2 = 0$ means
  the arm is straight.

Link 1 is the long side of a right triangle, so the elbow is at $(l_1\cos q_1,\ l_1\sin q_1)$. Link 2 is the
long side of a second triangle that starts at the elbow. Its direction, measured from the x axis, is the sum
$q_1 + q_2$. Adding the two triangles gives the hand:

$$x = l_1\cos q_1 + l_2\cos(q_1 + q_2), \qquad y = l_1\sin q_1 + l_2\sin(q_1 + q_2).$$

`fk_planar` is this sum for any number of links: it keeps a running total of the angles and steps along one
link at a time. It returns every joint position on the way, which is what a drawing needs.
"""))

CELLS.append(src("kinematics", "fk_planar"))

CELLS.append(code(r"""
lengths = np.array([1.0, 0.7])                    # l1, l2 in metres
q_arm = np.deg2rad([25.0, 40.0])                  # shoulder, elbow

points = fk_planar(q_arm, lengths)
print("base, elbow, hand (one per row):\n", points.round(3))
x = lengths[0] * np.cos(q_arm[0]) + lengths[1] * np.cos(q_arm[0] + q_arm[1])
y = lengths[0] * np.sin(q_arm[0]) + lengths[1] * np.sin(q_arm[0] + q_arm[1])
print("the formula, typed out:          ", np.round([x, y], 3))


from matplotlib.patches import Arc

fig, (left, right) = plt.subplots(1, 2, figsize=(10.5, 4.2))
base, elbow, hand = draw_planar_arm(left, q_arm, lengths)        # it returns the points it drew
for start, end, k in [(base, elbow, 0), (elbow, hand, 1)]:           # the two right triangles
    left.plot([start[0], end[0], end[0]], [start[1], start[1], end[1]], color=PALETTE[k], lw=1.5, ls="--")
left.plot(*np.array([elbow, elbow + 0.5 * (elbow - base)]).T, color=MUTED, lw=1.2, ls=":")    # link 1, continued
q_deg = np.rad2deg(q_arm)
left.add_patch(Arc(base, 0.7, 0.7, theta1=0, theta2=q_deg[0], color=PALETTE[0], lw=1.5))
left.add_patch(Arc(elbow, 0.5, 0.5, theta1=q_deg[0], theta2=q_deg.sum(), color=PALETTE[1], lw=1.5))
left.text(0.4, 0.06, "$q_1$", color=PALETTE[0])
left.text(elbow[0] + 0.2, elbow[1] + 0.2, "$q_2$", color=PALETTE[1])
left.text(elbow[0] / 2, -0.12, r"$l_1\cos q_1$", color=PALETTE[0], ha="center")
left.text(elbow[0] - 0.04, 0.1, r"$l_1\sin q_1$", color=PALETTE[0], ha="right")
left.text(elbow[0] + 0.04, elbow[1] - 0.12, r"$l_2\cos(q_1+q_2)$", color=PALETTE[1])
left.text(hand[0] + 0.04, (elbow[1] + hand[1]) / 2, r"$l_2\sin(q_1+q_2)$", color=PALETTE[1])
left.set(xlim=(-0.3, 1.95), ylim=(-0.3, 1.35), aspect="equal")
finish(left, "Two triangles, stacked", "x (m)", "y (m)", legend=False)

draw_planar_arm(right, q_arm, lengths, alpha=0.35, label="q = (25°, 40°)")
draw_planar_arm(right, q_arm + np.deg2rad([30, 0]), lengths, color=PALETTE[0], label="shoulder +30°")
draw_planar_arm(right, q_arm + np.deg2rad([0, 30]), lengths, color=PALETTE[1], label="elbow +30°")
right.set(xlim=(-0.45, 1.8), ylim=(-0.3, 1.75), aspect="equal")
finish(right, "Turning one joint at a time", "x (m)", "y (m)", legend=False)
right.legend(loc="upper right")
plt.tight_layout(); plt.show()
"""))

CELLS.append(md(r"""
**What to notice**

* The last row of `fk_planar`'s output is the hand, and it equals the formula typed out by hand.
* On the left, the dotted line continues link 1. The elbow angle $q_2$ is measured from that line, which is why
  the second triangle uses $q_1 + q_2$. Reading $q_2$ from the x axis instead is the classic first mistake, and
  nothing warns you about it: the arm just ends up somewhere else.
* On the right, turning the **shoulder** (blue) swings the whole arm about the base, elbow and hand included.
  Turning the **elbow** (orange) leaves link 1 exactly where it was and moves only what comes after the elbow.
  A joint moves everything between itself and the hand, and nothing between itself and the base. Keep this
  picture; the product of transforms in the next section is this picture written down.

The formula is fine for two links. With three links it has three terms per coordinate, and in three dimensions,
with joint axes pointing in different directions, writing it out by hand stops being practical. The fix is to
stop writing formulas for positions and to multiply transforms instead.
"""))

# ------------------------------------------------------------------------------------------------------ 3.2
CELLS.append(md(r"""
## 3.2 The same result as a product of transforms

Part 2 ended with a chain of frames, base → gripper → camera, and the rule $T_{ac} = T_{ab}\,T_{bc}$. An arm is
such a chain. Attach a frame to every link, so that the frame turns with its link:

* frame $1$ sits at the shoulder, with its x axis along link 1;
* frame $2$ sits at the elbow, with its x axis along link 2;
* the **tip** frame sits at the hand, with the same orientation as frame 2.

In the plane a pose is an angle and a position, and it packs into a 3×3 homogeneous matrix exactly as the 4×4
one of Part 2 did (a 2×2 rotation, a position column, and a bottom row $0\ 0\ 1$):

$$T(\theta, x, y) = \begin{pmatrix}\cos\theta & -\sin\theta & x\\ \sin\theta & \cos\theta & y\\ 0 & 0 & 1\end{pmatrix}.$$

Now describe each frame *from the one before it*:

* frame 1 from the base: same origin, turned by $q_1$. So $T_{\text{base},1} = T(q_1, 0, 0)$.
* frame 2 from frame 1: the elbow is at the end of link 1, which in frame 1 is the point $(l_1, 0)$ whatever the
  shoulder is doing, and it is turned by $q_2$. So $T_{12} = T(q_2, l_1, 0)$.
* the tip from frame 2: at $(l_2, 0)$, not turned. So $T_{2,\text{tip}} = T(0, l_2, 0)$, a constant.

Each transform has a part that is fixed by how the arm was built (a slide along a link) and a part that depends
on one joint angle (a turn). The pose of the hand in the base frame is the product, with the subscripts chaining
as they did in Part 2:

$$T_{\text{base},\text{tip}}(q) = T_{\text{base},1}(q_1)\; T_{12}(q_2)\; T_{2,\text{tip}}.$$
"""))

CELLS.append(code(r"""
def se2(theta, x, y):
    '''3x3 homogeneous transform of the plane: the pose of a frame at (x, y), turned by theta.'''
    T = np.eye(3)
    T[:2, :2] = rot2(theta)
    T[:2, 2] = [x, y]
    return T


l1, l2 = lengths                        # the arm of 3.1, at q_arm
T_base_1 = se2(q_arm[0], 0.0, 0.0)      # frame 1: at the shoulder, turned by q1
T_1_2 = se2(q_arm[1], l1, 0.0)          # frame 2: at the end of link 1, turned by q2 from link 1
T_2_tip = se2(0.0, l2, 0.0)             # the hand: at the end of link 2

T_base_tip = T_base_1 @ T_1_2 @ T_2_tip
print("T_base_tip =\n", T_base_tip.round(3))
print("\nits last column is the hand:   ", T_base_tip[:2, 2].round(3))
print("fk_planar gives the same hand: ", np.allclose(T_base_tip[:2, 2], fk_planar(q_arm, lengths)[-1]))
heading = np.arctan2(T_base_tip[1, 0], T_base_tip[0, 0])
print(f"direction of the hand's x axis: {np.rad2deg(heading):.0f}°   (q1 + q2 = {np.rad2deg(q_arm.sum()):.0f}°)")
"""))

CELLS.append(md(r"""
The product reproduces the trigonometry, and you can see why by multiplying the symbols. Rotations in the plane
add up ($R(q_1)\,R(q_2) = R(q_1 + q_2)$, from 2.1), so

$$T_{\text{base},\text{tip}} = \begin{pmatrix}\cos(q_1{+}q_2) & -\sin(q_1{+}q_2) & l_1\cos q_1 + l_2\cos(q_1{+}q_2)\\
\sin(q_1{+}q_2) & \cos(q_1{+}q_2) & l_1\sin q_1 + l_2\sin(q_1{+}q_2)\\ 0 & 0 & 1\end{pmatrix}.$$

The last column is the formula of 3.1. Nobody had to think about which angles to add: the matrix product did
the bookkeeping. And it delivers more than the formula did:

* **The orientation of the hand**, in the upper-left block. A gripper has to point the right way as well as be
  in the right place.
* **Every frame on the way.** The partial products $T_{\text{base},1}$ and $T_{\text{base},2} =
  T_{\text{base},1}T_{12}$ are the poses of the two links.
* **Any point fixed to any link.** A sensor glued to link 2 has constant coordinates in frame 2. One product
  puts it in the base frame, as the cup was moved from the camera frame in Part 2.
"""))

CELLS.append(code(r"""
T_base_2 = T_base_1 @ T_1_2
sensor_2 = np.array([0.35, 0.12, 1.0])            # a point fixed to link 2, in frame 2, with the 1 appended
sensor_base = (T_base_2 @ sensor_2)[:2]
print("the sensor in the base frame:", sensor_base.round(3))

fig, ax = plt.subplots(figsize=(5.6, 4.6))
draw_planar_arm(ax, q_arm, lengths)
for name, T, offset in [("base", np.eye(3), (0.0, -0.13)), ("frame 1", T_base_1, (-0.38, 0.1)),
                        ("frame 2", T_base_2, (0.1, -0.1)), ("tip", T_base_tip, (0.1, -0.04))]:
    for i in range(2):                            # column i of the rotation block is the frame's axis i
        ax.annotate("", xy=T[:2, 2] + 0.3 * T[:2, i], xytext=T[:2, 2], arrowprops=dict(arrowstyle="->", color=XYZ[i], lw=2.2))
    ax.text(*(T[:2, 2] + offset), name, color=INK2)
ax.plot(*sensor_base, "s", color=PALETTE[2], ms=8)
ax.text(*(sensor_base + [-0.08, 0.07]), "sensor", color=PALETTE[2], ha="right")
ax.set(xlim=(-0.5, 1.75), ylim=(-0.3, 1.5), aspect="equal")
finish(ax, "A frame on every link (x red, y green)", "x (m)", "y (m)", legend=False)
plt.show()
"""))

CELLS.append(md(r"""
**What to notice.** Frame 1's red x axis lies along link 1 and frame 2's along link 2: each frame rides on its
link. The base frame and frame 1 share an origin and differ by the turn $q_1$; frame 2 and the tip frame share
an orientation and differ by the slide $l_2$. The sensor moves with link 2, and its base-frame position came
from the partial product `T_base_2`.

One more reading of the product, which is how the next sections are organised. Read
$T_{\text{base},1}\,T_{12}\,T_{2,\text{tip}}$ **from left to right with moving axes** (2.2): start at the base
frame; turn by $q_1$; slide $l_1$ along the *new* x axis and turn by $q_2$; slide $l_2$ along the newest x axis.
You are walking along the arm, and each step is taken in the frame you have reached. That is why the elbow's
transform never mentions $q_1$: it is written in frame 1, which has already been carried along by the shoulder.
"""))

CELLS += quiz_cells("3.1",
    "A three-joint arm carries a fingertip sensor. A point is measured in the tip frame, p_tip, and moved to the "
    "base frame with p_base = T_base_1 T_1_2 T_2_3 T_3_tip p_tip. Seen as arithmetic on the point's numbers, "
    "which transform acts on them first?",
    ["T_3_tip: the matrix next to the point acts on it first, carrying its numbers from the tip frame into frame 3",
     "T_base_1: the chain is built outward from the base, so the base joint's transform reaches the point first",
     "T_2_3: the joints act before the fixed tip offset, so the joint nearest the tip goes first",
     "Any of them: transforms of one planar arm commute, as the planar rotations of 2.1 did"], "A",
    "A product applied to a point is evaluated from the right: T_3_tip re-expresses the point in frame 3, then "
    "T_2_3 in frame 2, and so on inward to the base, one frame per step, exactly as the cup went camera -> "
    "gripper -> base in Part 2. We *describe* the arm from the base outward (left to right, moving axes), but "
    "the numbers of a point travel from the tip inward (right to left). Both readings are the same matrix. "
    "Joint 1 does carry everything, and that is the reason its transform is the outermost one: it is applied "
    "last, to a point that the other transforms have already placed in frame 1. T_3_tip is a constant, but a "
    "constant factor still acts where it stands: next to the point, so first, before any joint's turn (T_2_3 "
    "comes second). Pure rotations in the plane "
    "commute, but these transforms also slide, and a slide and a turn do not commute: "
    "se2(0.5, 0, 0) @ se2(0, 1, 0) and se2(0, 1, 0) @ se2(0.5, 0, 0) put the origin in different places.")

# ------------------------------------------------------------------------------------------------------ exercise
CELLS += exercise_cells("3.1",
    r"""
### Exercise 3.1 · Joint angles from the link frames

A motion-capture camera follows a marker on every link of a three-link planar arm and reports each link's frame
in the base frame, placed as in 3.2: frame $i$ sits at joint $i$, with its x axis along link $i$. From these
poses, recover the joint angles $q_1, q_2, q_3$, which is what the joints' encoders should read. (Comparing the
two is how an encoder's zero offset is found; the end of this Part shows what an offset costs.)

Implement `joint_angles(frames)`. `frames` holds the three 3×3 poses $T_{\text{base},1}$, $T_{\text{base},2}$
and $T_{\text{base},3}$, as `se2` builds them. Return an array of the three joint angles in radians, each
between −π and π. The link lengths are not given, and not needed.
""",
    r"""
def joint_angles(frames):
    T_base_1, T_base_2, T_base_3 = frames             # the poses of the three link frames, in the base frame
    # YOUR CODE HERE: return np.array([q1, q2, q3]), in radians
    raise NotImplementedError
""",
    r"""
def _tests(fn):
    def frames_of(q, lengths):
        # the link frames of 3.2 for joint angles q, each described from the one before it, in the base frame
        T_base_1 = se2(q[0], 0.0, 0.0)
        T_base_2 = T_base_1 @ se2(q[1], lengths[0], 0.0)
        T_base_3 = T_base_2 @ se2(q[2], lengths[1], 0.0)
        return [T_base_1, T_base_2, T_base_3]

    def run(q, lengths=(0.9, 0.6)):
        got = fn(frames_of(np.asarray(q, dtype=float), lengths))
        assert got is not None, "return the three joint angles"
        assert np.shape(got) == (3,), f"return three numbers (shape (3,)), got shape {np.shape(got)}"
        return np.asarray(got, dtype=float)

    def deg(a):
        return np.rad2deg(a).round(1) + 0.0

    straight = run([0.0, 0.0, 0.0])                   # the arm straight along the base's x axis
    shoulder = run([np.pi / 2, 0.0, 0.0])             # only the shoulder turned, by 90°

    # Particular mistakes first, each recognised by the answer it gives in one general case where they all differ.
    # Link 1 points at 143°, link 2 at 212° = -148°: the links' directions pass ±180°, so wrapping matters.
    q = np.array([2.5, 1.2, -0.4])
    got = run(q)
    assert not np.allclose(got, np.rad2deg(q)), "return radians, not degrees"
    directions = np.array([np.arctan2(T[1, 0], T[0, 0]) for T in frames_of(q, (0.9, 0.6))])
    assert not np.allclose(got, directions), (
        "these are the links' directions, measured from the base's x axis. A joint angle is measured from the "
        "previous link (3.1): joint 2 reads how far link 2 is turned from link 1")
    assert not np.allclose(got, -q), (
        "every angle has the wrong sign: either sin is read from the wrong entry (R[1, 0] is sin q, R[0, 1] is "
        "-sin q), or the turn is measured from link i back to link i-1 instead of from link i-1 to link i")
    assert not np.allclose(got, np.abs(q)), (
        "the wrist's angle lost its sign: arccos(cos q) cannot tell a turn of +q from one of -q; "
        "np.arctan2(sin, cos) can")
    assert not (np.allclose(np.arctan2(np.sin(got), np.cos(got)), q) and not np.allclose(got, q)), (
        f"right up to a full turn (got {deg(got)}°): wrap each angle into -180°..180° (wrap_angle of Part 1)")

    assert np.allclose(straight, 0), f"with the arm straight along the x axis every joint reads 0; got {deg(straight)}°"
    assert np.allclose(shoulder, [np.pi / 2, 0, 0]), (
        f"q = (90°, 0°, 0°) turns the shoulder only; expected [1.571, 0, 0] (radians), got {np.round(shoulder, 3)}")
    assert np.allclose(got, q), f"for q = {deg(q)}° you return {deg(got)}°"
    rng = np.random.default_rng(0)
    for _ in range(5):
        q, lengths = rng.uniform(-3, 3, 3), rng.uniform(0.5, 1.5, 2)
        got = run(q, lengths)
        assert np.allclose(got, q), f"for q = {deg(q)}° you return {deg(got)}°"
""",
    r"""
def joint_angles(frames):
    q, R_prev = [], np.eye(2)                         # start from the base frame's axes
    for T in frames:
        R_rel = R_prev.T @ T[:2, :2]                  # link i's axes seen from link i-1's: the rotation of T_{i-1,i}
        q.append(np.arctan2(R_rel[1, 0], R_rel[0, 0]))   # its angle, between -pi and pi
        R_prev = T[:2, :2]
    return np.array(q)
""", "joint_angles")

CELLS.append(md(r"""
Each joint angle sits in one factor of the product. The pose of frame $i$ seen from frame $i-1$ (frame 0 is
the base), $T_{i-1,i} = T_{\text{base},i-1}^{-1}\,T_{\text{base},i}$, is the factor that joint $i$ contributes
in 3.2, and its rotation is the turn $q_i$ alone. In the plane the turns simply add, so the joint angles are also the
differences of the links' directions, wrapped; `fk_planar` uses the same fact the other way round
(`angle += q_i`). Once the joint axes point in different directions, as on any real arm, the turns no longer
add, and only the product survives. This exercise was easy because every link's frame was given, so each angle could
be read off its own transform; given only the hand's pose, the problem of Part 4, it cannot.
"""))

# ------------------------------------------------------------------------------------------------------ 3.3
CELLS.append(md(r"""
## 3.3 A chain is a list of fixed transforms and joint axes

Look again at what each joint contributed in 3.2: a **fixed transform** (where the joint sits in the previous
link's frame, set when the arm was built) followed by a **turn about the joint's axis** by the joint angle.
Nothing in that recipe is special to the plane. In three dimensions the transforms are the 4×4 matrices of
Part 2, the axis of a hinge is a unit vector $\hat a_i$ written in the joint's own frame, and a turn by $q_i$
about it is the exponential map of 2.3, `exp_so3(axis * q_i)`:

$$T_{\text{base},\text{tip}}(q) \;=\; \underbrace{F_1\,\text{Rot}(\hat a_1, q_1)}_{\text{joint 1}}\;\;
\underbrace{F_2\,\text{Rot}(\hat a_2, q_2)}_{\text{joint 2}}\;\cdots\;
\underbrace{F_n\,\text{Rot}(\hat a_n, q_n)}_{\text{joint } n}\;\;F_{\text{tip}} .$$

$F_i$ is the pose of joint $i$'s frame in joint $i-1$'s frame when $q_i = 0$ (for the first joint: in the world
frame), and $F_{\text{tip}}$ is the pose of the tool in the last joint's frame. So a serial arm with hinge joints
is fully described, as far as geometry goes, by a short table: $n$ fixed transforms, $n$ axes and one tip
transform. That table is the class `Chain` below (it also stores the joint limits), and forward kinematics is
the loop `fk`: start from the identity and multiply on the right, joint by joint.

`Chain.from_mujoco` fills the table from a MuJoCo model, using the small helper `_body_offset`. Skim those
two; `fk` at the bottom is the part to read line by line.
"""))

CELLS.append(src("kinematics", "_body_offset", "Chain", "fk"))

CELLS.append(md(r"""
First, the arm of 3.1 as a `Chain`, built by hand. Its plane is the x-y plane of a 3-D world, so both hinges
turn about z. Joint 1 sits at the world origin (its fixed transform is the identity), joint 2 sits $l_1$ along
the x axis of joint 1's frame, and the tip $l_2$ along the x axis of joint 2's frame.
"""))

CELLS.append(code(r"""
planar_lengths = np.array([1.0, 0.7])             # the arm of 3.1: l1, l2 in metres
q_planar = np.deg2rad([25.0, 40.0])               # shoulder, elbow
l1, l2 = planar_lengths
z_axis = np.array([0.0, 0.0, 1.0])
planar_chain = Chain(T_fixed=np.array([np.eye(4), make_T(np.eye(3), [l1, 0, 0])]),
                     axes=np.array([z_axis, z_axis]),
                     T_tip=make_T(np.eye(3), [l2, 0, 0]),
                     lower=np.full(2, -np.pi), upper=np.full(2, np.pi))

frames, T_tip = fk(planar_chain, q_planar)
print("tip position from the generic fk:", T_tip[:3, 3].round(3))
print("same as fk_planar:               ", np.allclose(T_tip[:2, 3], fk_planar(q_planar, planar_lengths)[-1]))
print("origins of the joint frames:     ", [T[:3, 3].round(3).tolist() for T in frames])
"""))

CELLS.append(md(r"""
The same hand position as in 3.1 and 3.2, now from code that knows nothing about planes or triangles.

### A real arm: the Franka Panda

The arm used for the rest of this course is the **Franka Emika Panda**: seven hinge joints, about 85 cm of
reach, and a two-finger gripper. Its geometry comes with its model file, written in MuJoCo's XML format (MJCF).
The file describes the robot as nested bodies: each `<body>` states its position and orientation *in its
parent body's frame*, and the `<joint>` inside it says how it may move relative to that parent. Here are the
lines for the seven links.
"""))

CELLS.append(code(r"""
from r101.robots import ASSETS, PANDA_HOME, load_panda, panda_chain

for line in (ASSETS / "franka_emika_panda" / "panda.xml").read_text().splitlines():
    if "<joint armature" in line or any(f'name="{kind}{i}"' in line for kind in ("link", "joint") for i in range(1, 8)):
        print(line.rstrip()[6:])
"""))

CELLS.append(md(r"""
How to read it. The first line is a default that every arm joint inherits: the hinge axis is `0 0 1`, the z
axis of the joint's own body frame, and the range is in radians. Each `<body>` gives `pos` (metres) and `quat`
(a quaternion `w x y z`, not normalised here; a missing `pos` or `quat` means zero offset or no rotation).
For example `link2` sits at the same point as `link1` with `quat="1 -1 0 0"`, a quarter turn about x, which is
what makes joint 2's axis perpendicular to joint 1's. Each such line is one fixed transform $F_i$.

`load_panda()` compiles the model (adding a point `tcp`, the *tool centre point* between the fingertips), and
`panda_chain(model)` calls `Chain.from_mujoco` to collect the table. The cell prints it.
"""))

CELLS.append(code(r"""
model, data = load_panda()
chain = panda_chain(model)

print("joint   position of its frame in the          its axis, in the     limits")
print("        previous joint's frame (cm)           previous frame       (degrees)")
for i in range(7):
    F = chain.T_fixed[i]
    offset, axis_prev = 100 * F[:3, 3] + 0.0, (F[:3, :3] @ chain.axes[i]).round(2) + 0.0
    lo, hi = np.rad2deg([chain.lower[i], chain.upper[i]])
    print(f"  {i + 1}     ({offset[0]:6.2f}, {offset[1]:6.2f}, {offset[2]:6.2f})"
          f"             ({axis_prev[0]:4.0f}, {axis_prev[1]:4.0f}, {axis_prev[2]:4.0f})      {lo:5.0f} to {hi:4.0f}")
print("tool centre point in joint 7's frame (cm):", (100 * chain.T_tip[:3, 3]).round(2) + 0.0)
"""))

CELLS.append(md(r"""
**What to notice**

* The offsets are the numbers of the XML file (`0.333`, `-0.316`, `0.0825`, ...) in centimetres. Two of them
  are zero: joints 1 and 2 meet in one point (the shoulder), and so do joints 5 and 6.
* Every axis is z in its own frame, but written in the *previous* joint's frame it is $\pm y$ for joints 2 to 7:
  each joint's axis is perpendicular to the one before it. That alternation (twist, bend, twist, bend, ...) is
  what lets seven hinges move the hand in every direction.
* The limits are not symmetric. Joint 4, the elbow, only bends one way, like yours.

Now the forward kinematics. The Panda's standard "home" configuration has the elbow bent and the gripper
pointing down at the table. `fk` returns the seven joint frames and the pose of the tool.
"""))

CELLS.append(code(r"""
def draw_panda(ax, chain, q, alpha=1.0, frame_length=0.09):
    '''The Panda's skeleton at joint angles q: the joint frames from fk, joined by straight lines.'''
    frames, T_tip = fk(chain, q)
    origins = np.array([np.zeros(3)] + [T[:3, 3] for T in frames] + [T_tip[:3, 3]])
    ax.plot(*origins.T, color=INK2, lw=2.5, alpha=alpha)
    for T in frames:
        draw_frame(ax, T[:3, :3], T[:3, 3], length=frame_length, alpha=alpha)
    ax.scatter(*T_tip[:3, 3], color=PALETTE[3], edgecolor=INK2, s=60, depthshade=False, alpha=alpha)
    return frames, T_tip


frames, T_base_tcp = fk(chain, PANDA_HOME)
print("T_base_tcp at the home configuration =\n", T_base_tcp.round(3) + 0.0)

fig = plt.figure(figsize=(6.0, 5.6))
ax = axes_3d(fig, lim=((-0.45, 0.55), (-0.5, 0.5), (0.0, 1.0)), title="The Panda's seven joint frames at home")
draw_panda(ax, chain, PANDA_HOME)
ax.text(*(T_base_tcp[:3, 3] + [0.05, 0.0, -0.06]), "tcp", color=INK2)
plt.show()
"""))

CELLS.append(md(r"""
**What to notice.** Read the printed matrix with the rules of Part 2. Its last column says the tool centre
point is about 31 cm in front of the base and 49 cm above it. Its third column, where the tool's z axis lands,
is $(0, 0, -1)$: the gripper points straight down. In the figure each blue arrow is a joint axis (z of its
frame). There are seven triads but they sit at five places, because of the two pairs of joints that share an
origin. The dark line joins the frame origins; it is a skeleton, not the shape of the links.

### One joint moves everything after it

In `fk`, joint $i$'s angle enters one factor of the product, and every frame after it is that product
continued. So a change in $q_i$ must move the frames from $i$ on and leave the earlier ones alone, as the
elbow did in 3.1. The cell straightens the Panda's elbow, joint 4, by 0.5 rad and measures what happened to each
frame.
"""))

CELLS.append(code(r"""
q_bent = PANDA_HOME.copy()
q_bent[3] += 0.5                                  # joint 4 (index 3): straighten the elbow by 0.5 rad
frames_home, tip_home = fk(chain, PANDA_HOME)
frames_bent, tip_bent = fk(chain, q_bent)

for name, A, B in zip([f"joint {i} frame" for i in range(1, 8)] + ["tool (tcp)   "],
                      frames_home + [tip_home], frames_bent + [tip_bent]):
    moved = 100 * np.linalg.norm(B[:3, 3] - A[:3, 3])
    turned = np.rad2deg(np.linalg.norm(log_so3(A[:3, :3].T @ B[:3, :3])))
    print(f"{name}:  origin moved {moved:5.1f} cm,  turned {turned:4.1f}°")

fig = plt.figure(figsize=(6.0, 5.6))
ax = axes_3d(fig, lim=((-0.45, 0.55), (-0.5, 0.5), (0.0, 1.0)), title="Home (faint) and joint 4 turned by 0.5 rad")
draw_panda(ax, chain, PANDA_HOME, alpha=0.25)
draw_panda(ax, chain, q_bent)
plt.show()
"""))

CELLS.append(md(r"""
**What to notice.** Frames 1 to 3 did not change at all. Frame 4 turned in place by 0.5 rad (28.6°): its
origin lies on the axis it turns about. Frames 5, 6 and 7 and the tool turned by the same 28.6° *and* moved:
frames 5 and 6, which share an origin, by the same distance, and frame 7 and the tool by more. The further an
origin is from joint 4's axis, the longer the arc it travels. That lever-arm effect, how far the hand moves per
radian of each joint, is the subject of Part 4.
"""))

# ------------------------------------------------------------------------------------------------------ 3.4
CELLS.append(md(r"""
## 3.4 Checking against MuJoCo

Ten lines of `fk` and a table read from a file: is the result right? A simulator has to solve the same
problem to draw the robot and to compute contacts, so MuJoCo has its own forward kinematics, written in C
(`mj_kinematics`). It fills `data.xpos` and `data.xmat` with the pose of every body, and `data.site_xpos` and
`data.site_xmat` with the pose of every site, for whatever joint angles are in `data.qpos`. Two independent
implementations that agree on random inputs are very unlikely to share a mistake.

The test: draw 1,000 random configurations inside the joint limits, compute the pose of the tool centre point
both ways, and keep the largest disagreement.
"""))

CELLS.append(code(r"""
rng = np.random.default_rng(0)
site = model.site("tcp").id
worst_position, worst_rotation = 0.0, 0.0
for _ in range(1000):
    q_random = rng.uniform(chain.lower, chain.upper)
    _, T_ours = fk(chain, q_random)                         # ours
    data.qpos[:7] = q_random
    mujoco.mj_kinematics(model, data)                       # MuJoCo's
    worst_position = max(worst_position, np.linalg.norm(T_ours[:3, 3] - data.site_xpos[site]))
    worst_rotation = max(worst_rotation, np.abs(T_ours[:3, :3] - data.site_xmat[site].reshape(3, 3)).max())

print(f"largest difference in position over 1,000 configurations: {worst_position:.1e} m")
print(f"largest difference in any entry of the rotation matrix:   {worst_rotation:.1e}")
"""))

CELLS.append(md(r"""
**What to notice.** The two agree to about $10^{-15}$, which is the rounding error of 64-bit arithmetic, on
positions of about one metre. The product of transforms *is* what the simulator computes; from here on you can
treat `data.site_xpos` as something you know how to produce yourself.

The agreement also checks the conventions, which is where forward kinematics usually goes wrong: the order of
the fixed transform and the turn, the direction of each axis, the quaternion order `w x y z`, and where each
joint's zero is. Swap any one of them and the error is centimetres, not $10^{-15}$.

And this is the arm those matrices describe, rendered by MuJoCo. The clip turns one joint at a time: joint 1
(the base twist), then joint 4 (the elbow), then joint 6 (the wrist).
"""))

CELLS.append(code(r"""
# 36 frames drawn by MuJoCo: about 6 to 10 s on the build machine's CPU, under load (a laptop may differ)
swing = 0.6 * np.sin(np.linspace(0, 2 * np.pi, 12))         # out, back, the other way, back
clip = []
for joint in [0, 3, 5]:                                     # joints 1, 4 and 6
    for s in swing:
        data.qpos[:7] = PANDA_HOME
        data.qpos[joint] += s
        mujoco.mj_forward(model, data)
        clip.append(render(model, data))
data.qpos[:7] = PANDA_HOME
mujoco.mj_forward(model, data)                              # leave the arm at home
show_video(clip, fps=12, width=480)
"""))

CELLS.append(md(r"""
Joint 1 carries the whole arm round. Joint 4 leaves the upper arm still and swings the forearm and the hand.
Joint 6 moves only the wrist: the last two links and the hand. It is the rule of 3.3 again, on the rendered robot.
"""))

# ------------------------------------------------------------------------------------------------------ 3.5
CELLS.append(md(r"""
## 3.5 The workspace

Forward kinematics answers "where is the hand for *these* angles?". Ask it for *all* angles and you get the
arm's **workspace**: the set of points the hand can reach. It is the first thing to check before giving a robot
a task, because a target outside it has no solution, whatever the controller does.

The direct way to see a workspace is to sample: draw many random configurations, run forward kinematics on
each, and plot where the hand lands. Start with the two-link arm, $l_1 = 1.0$ m and $l_2 = 0.7$ m, first with
joints that can turn all the way round, then with limits like a human arm's (the shoulder between 0° and 180°,
the elbow bending one way only, up to 150°).
"""))

CELLS.append(code(r"""
workspace_lengths = np.array([1.0, 0.7])                                          # l1, l2 (quiz 3.2 swaps them)
l1, l2 = workspace_lengths
q_drawn = np.deg2rad([25.0, 40.0])                                                # the arm drawn on top, as in 3.1
rng = np.random.default_rng(0)
n = 20_000
q_free = rng.uniform(-np.pi, np.pi, size=(n, 2))                                   # both joints turn freely
q_limited = rng.uniform(np.deg2rad([0, 0]), np.deg2rad([180, 150]), size=(n, 2))   # shoulder 0..180°, elbow 0..150°
hands_free = np.array([fk_planar(q_k, workspace_lengths)[-1] for q_k in q_free])
hands_limited = np.array([fk_planar(q_k, workspace_lengths)[-1] for q_k in q_limited])

reach = np.linalg.norm(hands_free, axis=1)                                        # distance of the hand from the base
print(f"free joints: the hand's distance from the base ranges from {reach.min():.3f} m to {reach.max():.3f} m")
print(f"|l1 - l2| = {abs(l1 - l2):.1f} m,   l1 + l2 = {l1 + l2:.1f} m")

fig, axes = plt.subplots(1, 2, figsize=(10.5, 5.0))
circle = np.array([np.cos(np.linspace(0, 2 * np.pi, 200)), np.sin(np.linspace(0, 2 * np.pi, 200))])
for ax, hands, title in [(axes[0], hands_free, "Joints that turn freely"), (axes[1], hands_limited, "With joint limits")]:
    ax.scatter(*hands.T, s=1, color=PALETTE[3], alpha=0.5, rasterized=True)
    for radius in (abs(l1 - l2), l1 + l2):
        ax.plot(*(radius * circle), color=MUTED, lw=1.2, ls="--")
    draw_planar_arm(ax, q_drawn, workspace_lengths)
    ax.set(xlim=(-1.85, 1.85), ylim=(-1.85, 1.85), aspect="equal")
    finish(ax, title, "x (m)", "y (m)", legend=False)
plt.tight_layout(); plt.show()
"""))

CELLS.append(md(r"""
**What to notice**

* With free joints the workspace is a **ring** (an annulus). Its outer edge is the arm stretched straight,
  radius $l_1 + l_2$. Its inner edge is the arm folded back on itself, radius $|l_1 - l_2|$: the hand cannot get
  closer to the base than that, so there is a hole in the middle. The printed distances come within a
  millimetre of the two radii (the dashed circles).
* The samples are uniform in joint space, but the dots are **not uniform in the ring**: they crowd towards
  both edges. Near an edge the arm is almost straight or almost folded, and there a change of the elbow angle
  hardly changes the hand's distance from the base, so many configurations land in a thin band. The edges of
  the workspace are where the arm loses the ability to move its hand in one direction. Part 4 gives this a
  name (a singularity) and a way to measure it.
* Joint limits cut the ring down to a fraction of itself, and its shape stops being obvious. Real arms always
  have limits, which is why workspaces are computed and not guessed.

Away from the edges, every point of the ring is reached by two different configurations (elbow to one side or
to the other). Forward kinematics maps both to the same hand position; undoing that is Part 4's problem.

The same experiment on the Panda, with its real joint limits. Every sample is one call of `fk`, seven matrix
products in Python, so this cell uses only 5,000 configurations, which take about 1 to 2 s on the build machine's
CPU, under load (a laptop may differ).
"""))

CELLS.append(code(r"""
rng = np.random.default_rng(0)
q_samples = rng.uniform(chain.lower, chain.upper, size=(5000, 7))
tcp = np.array([fk(chain, q_k)[1][:3, 3] for q_k in q_samples])

shoulder = chain.T_fixed[0][:3, 3]                           # joints 1 and 2 meet here, 33.3 cm above the base
distance = np.linalg.norm(tcp - shoulder, axis=1)
print(f"the hand's distance from the shoulder ranges from {distance.min():.2f} m to {distance.max():.2f} m")
print(f"height of the hand above the table: from {tcp[:, 2].min():.2f} m to {tcp[:, 2].max():.2f} m")
print(f"samples that put the hand below the table top (z < 0): {100 * np.mean(tcp[:, 2] < 0):.0f}%")

fig, (side, top) = plt.subplots(1, 2, figsize=(10.5, 4.8))
slab = np.abs(tcp[:, 1]) < 0.1                               # side view: a slice 20 cm thick around the plane y = 0
side.scatter(tcp[slab, 0], tcp[slab, 2], s=3, color=PALETTE[3], alpha=0.6, rasterized=True)
side.plot(*np.array([[0, 0], shoulder[[0, 2]]]).T, color=INK2, lw=4, solid_capstyle="round")
side.plot(shoulder[0], shoulder[2], "o", color="white", mec=PALETTE[0], mew=2, ms=9)
side.axhline(0, color=MUTED, lw=1)
side.set(xlim=(-1.1, 1.1), ylim=(-0.6, 1.4), aspect="equal")
finish(side, "Side view: hands within 10 cm of the plane y = 0", "x (m)", "z (m)", legend=False)
top.scatter(tcp[:, 0], tcp[:, 1], s=2, color=PALETTE[3], alpha=0.4, rasterized=True)
top.plot(0, 0, "o", color="white", mec=PALETTE[0], mew=2, ms=9)
top.set(xlim=(-1.1, 1.1), ylim=(-1.1, 1.1), aspect="equal")
finish(top, "Top view: all 5,000 hands", "x (m)", "y (m)", legend=False)
plt.tight_layout(); plt.show()
"""))

CELLS.append(md(r"""
**What to notice.** The Panda's workspace is roughly a ball around its shoulder (the blue ring in the side
view, on top of the base column), a little under a metre in radius. Unlike the planar ring it has no hole: the
smallest printed distance is a couple of centimetres, so with seven joints the hand can be folded back almost
onto the shoulder. (The top view looks denser in the middle mostly because a ball seen from above is deepest
there.)

Some of the samples put the hand below the table (the grey line; the printed percentage). The mathematics does
not know about the table, nor that the arm cannot pass through itself or its own base. Sampling forward
kinematics gives the *kinematic* workspace only; collisions are Part 10's subject.

Two cautions when you read such a cloud. A reachable **position** is not a reachable **pose**: the
outermost points are reached only with the arm stretched out and the hand pointing away from the shoulder, so
the gripper cannot point down at a table there. And reaching a point says nothing about how well the arm can
move or push there. Both come back in Part 4.
"""))

CELLS += quiz_cells("3.2",
    "The two-link arm of this section had l1 = 1.0 m and l2 = 0.7 m, and both joints turned freely. Swap the "
    "links, so that the forearm is the long one: l1 = 0.7 m, l2 = 1.0 m. How does the workspace change?",
    ["It does not: folded, the long forearm overshoots the base by 0.3 m, so the ring still runs from 0.3 m to "
     "1.7 m",
     "The hole closes: the longer forearm can fold back past the base, so the hand covers a full disc of radius 1.7 m",
     "The ring gets thinner: the short upper arm now limits the reach, so the outer radius drops to 1.4 m",
     "The hole grows: the forearm cannot fold back inside the shorter upper arm, so the inner radius becomes 0.7 m"], "A",
    "The hand's distance from the base depends only on the elbow angle: by the law of cosines it runs from "
    "|l1 - l2| (folded) to l1 + l2 (straight), and both expressions are unchanged when the two lengths are "
    "swapped. With the long forearm folded back, the hand overshoots the base by l2 - l1 = 0.3 m, and turning "
    "the shoulder carries that point round a circle of radius 0.3 m: the hole is still there. The hole closes "
    "only when the two links are equal, which is one reason many arms (your own included) have an upper arm and "
    "a forearm of about the same length. The outer radius is always the sum of the lengths, 1.7 m. Check it: "
    "in the sampling cell, set workspace_lengths = np.array([0.7, 1.0]) on its first line and rerun it.")

# ------------------------------------------------------------------------------------------------------ real robot
CELLS.append(md(r"""
## On a real robot

> **Robot description files.** Nobody types the table of 3.3 by hand. A robot ships with a description file,
> URDF in the ROS world or MJCF for MuJoCo, that lists each link's frame in its parent's frame and each joint's
> axis and limits: the `Chain` of this Part, plus masses and shapes. Older textbooks and data sheets use
> **Denavit-Hartenberg (DH) parameters**, a convention that places the frames so that each fixed transform needs
> only four numbers. It describes the same product; the Panda's file follows its frame placement, which is why
> every joint axis above was z.
>
> **The tool matters.** The chain ends at a *tool centre point* that you choose: between the fingertips, at the
> tip of a welding torch, at a camera's lens. Change the gripper and only the last transform, `T_tip`, changes.
> Commanding a robot with the wrong tool transform is a common way to drive it into the table.
>
> **Forward kinematics is cheap and runs all the time.** Seven small matrix products take microseconds in C, so
> a controller recomputes the hand pose at every tick, typically a thousand times a second. Libraries that do it
> for you: Pinocchio, KDL and Drake from a URDF; MuJoCo's `mj_kinematics`.
>
> **The model is exact, the robot is not.** FK is only as good as its inputs. Encoders have a zero offset from
> assembly, links are a fraction of a millimetre off their drawings, and joints and links flex under load. An
> error in a joint angle is multiplied by the distance from that joint to the hand, as the mounting error of the
> camera was in Part 2. Industrial arms are calibrated at the factory for this reason, and precise work closes
> the loop with a camera or with touch instead of trusting FK alone. The cell below puts numbers on it.
"""))

CELLS.append(code(r"""
_, T_base_tcp = fk(chain, PANDA_HOME)                        # the tool at home, as in 3.3
rng = np.random.default_rng(0)
for offset_deg in [0.02, 0.1, 0.5]:
    errors = []
    for _ in range(200):                                     # 200 random arms, each with its own encoder offsets
        offsets = np.deg2rad(offset_deg) * rng.choice([-1.0, 1.0], size=7)
        errors.append(np.linalg.norm(fk(chain, PANDA_HOME + offsets)[1][:3, 3] - T_base_tcp[:3, 3]))
    print(f"every encoder zero off by {offset_deg:4.2f}°  ->  the hand is misplaced by {1000 * np.mean(errors):4.1f} mm on average,"
          f" {1000 * np.max(errors):4.1f} mm at worst")
"""))

CELLS.append(md(r"""
A tenth of a degree per joint, far too small to see, already misplaces the hand by more than a millimetre, and
the error grows in proportion to the offsets.
"""))

# ------------------------------------------------------------------------------------------------------ takeaways
CELLS.append(md(r"""
## Takeaways

* **Forward kinematics** maps joint angles to the pose of the hand. It is a function: one configuration, one
  pose, always computable, with no iteration and no failure cases.
* Joint angles are measured **relative to the previous link**. For a planar arm the turns add up, which gives
  the formula with $\cos(q_1 + q_2)$.
* In general, **FK multiplies one transform per joint, from the base to the tip**: a fixed transform (how the
  arm is built) times a turn about the joint's axis (the joint angle). In code: `T = T @ T_fixed @ Rot(axis, q_i)`.
* A serial arm's geometry is a **table**: fixed transforms, joint axes, a tool transform. It can be read from
  the robot's description file, and our `fk` on that table matches MuJoCo to rounding error.
* **A joint moves everything after it and nothing before it.**
* The **workspace** is the image of forward kinematics over all allowed joint angles: a ring for the two-link
  arm, roughly a ball for the Panda. Samples crowd at its edges, where the arm is stretched or folded.

**Next: Part 4, Jacobians and inverse kinematics.** A task gives the hand's pose and asks for the joint angles:
forward kinematics run backwards. That direction is much harder. There may be two answers (elbow to either
side), infinitely many (seven joints for a six-dimensional pose), or none (a target outside the workspace),
and for most arms there is no formula. The way in is to ask a smaller question first: if each joint moves a
little, how does the hand move? The answer is a matrix, the Jacobian.
"""))
