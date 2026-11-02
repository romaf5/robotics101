"""Practice · Part 3 · Forward kinematics: six tasks, from a tool on the flange to a robot shaped like a tree."""
from common import md, code, practice_cells

PART = 3
CELLS = []

CELLS.append(md(r"""
---
# Part 3 · Forward kinematics

**What Part 3 taught** (`01_geometry.ipynb`, Part 3): forward kinematics multiplies one transform per joint from
the base to the tip, `T = T @ T_fixed @ Rot(axis, q_i)`: a fixed transform (how the arm is built), then a turn
about the joint's axis. A `Chain` is that table (`T_fixed`, `axes`, `T_tip`, joint limits), `fk(chain, q)` returns
the joint frames and the tip pose, and `Chain.from_mujoco` reads the table from a model file whose bodies give
`pos` and `quat` (w x y z) in their parent's frame. The Panda's `fk` matches MuJoCo's `mj_kinematics` to rounding
error. A joint moves everything after it and nothing before it; the workspace is the image of FK over all allowed
angles (a ring for the free 2-link arm, from $|l_1 - l_2|$ to $l_1 + l_2$).

Frames, as in the main notebook: the base frame is the world frame; `T_fixed[i]` is joint $i$'s frame in the
previous joint's frame (after that joint's turn) at $q_i = 0$; every Panda joint turns about the z axis of its
own frame.
"""))

CELLS.append(code(r"""
import mujoco
from r101.geometry import exp_so3, log_so3, rotx, roty, rotz, R_from_quat, quat_from_R, make_T, inv_T
from r101.kinematics import Chain, fk
from r101.robots import ASSETS, PANDA_HOME, PANDA_JOINTS, load_panda, panda_chain      # the Franka Panda
"""))

# ------------------------------------------------------------------------------------------------------ P3.1
CELLS += practice_cells("P3.1", "A new tool", 1, "implement",
    r"""
"The tool matters": change the gripper for a pen, a torch or a camera, and only the end of the chain changes.
Write `with_tool(chain, T_tcp_tool)`, which returns the chain of the same arm ending at the tip of a new tool.

* **Receives** a `Chain` whose tip is the arm's tool centre point (tcp), and `T_tcp_tool`, the pose of the new
  tool's tip in the tcp frame (4×4), as it was measured on the bench.
* **Returns** a **new** `Chain` with the same joints, whose `fk` gives the pose of the new tool's tip in the base
  frame. The chain passed in must not change (other code still uses it).

`Chain(T_fixed, axes, T_tip, lower, upper)` builds a chain; `fk`, `make_T` and the rotations are available.
""",
    r"""
def with_tool(chain, T_tcp_tool):
    # YOUR CODE HERE: return a new Chain
    raise NotImplementedError
""",
    r"""
def _tests(fn):
    model, data = load_panda()
    chain = panda_chain(model)
    kept = [np.copy(a) for a in (chain.T_fixed, chain.axes, chain.T_tip, chain.lower, chain.upper)]
    pen = make_T(roty(0.4) @ rotz(0.3), [0.02, -0.01, 0.12])         # a pen held at an angle in the gripper
    new = fn(chain, pen)
    assert new is not None, "return the new Chain"
    assert isinstance(new, Chain), f"return a Chain, got {type(new).__name__}"
    assert new is not chain, "return a new Chain, not the one you were given"
    assert all(np.array_equal(a, b) for a, b in zip(kept, (chain.T_fixed, chain.axes, chain.T_tip, chain.lower,
                                                            chain.upper))), (
        "the chain you were given has changed: build the new one from copies, or from new arrays")
    T_tcp = fk(chain, PANDA_HOME)[1]
    T_pen = fk(new, PANDA_HOME)[1]
    if np.allclose(T_pen, fk(Chain(chain.T_fixed, chain.axes, pen @ chain.T_tip, chain.lower, chain.upper),
                             PANDA_HOME)[1]):
        raise AssertionError("the tool's transform is on the wrong side of the tip transform: T_tcp_tool is written "
                             "in the tcp frame, so it comes after it: last joint -> tcp -> tool")
    if np.allclose(T_pen, fk(Chain(chain.T_fixed, chain.axes, pen, chain.lower, chain.upper), PANDA_HOME)[1]):
        raise AssertionError("the new tool replaced the old tip transform: T_tcp_tool is measured from the tcp, "
                             "so the chain's last transform still has to get from the last joint to the tcp")
    assert np.allclose(T_pen, T_tcp @ pen), "at the home pose the pen's tip should be at T_base_tcp @ T_tcp_tool"
    rng = np.random.default_rng(0)
    for _ in range(5):
        q = rng.uniform(chain.lower, chain.upper)
        assert np.allclose(fk(new, q)[1], fk(chain, q)[1] @ pen), "wrong at a random configuration"
    assert np.allclose(new.lower, chain.lower) and np.allclose(new.upper, chain.upper), "keep the joint limits"
""",
    [r"""Which single entry of the chain's table describes what is beyond the last joint? Write the pose of the pen's
tip in the last joint's frame as a product of two transforms whose subscripts chain.""",
     r"""The new tip transform is `chain.T_tip @ T_tcp_tool` (last joint → tcp → tool). Build
`Chain(chain.T_fixed.copy(), chain.axes.copy(), new_tip, chain.lower.copy(), chain.upper.copy())`."""],
    r"""
def with_tool(chain, T_tcp_tool):
    T_tip = chain.T_tip @ T_tcp_tool          # last joint -> tcp -> tool tip: the subscripts chain
    return Chain(chain.T_fixed.copy(), chain.axes.copy(), T_tip, chain.lower.copy(), chain.upper.copy())
""", "with_tool")

# ------------------------------------------------------------------------------------------------------ P3.2
CELLS += practice_cells("P3.2", "Which encoder matters most?", 1, "measure",
    r"""
At the end of Part 3 a tenth of a degree of error on every encoder misplaced the Panda's hand by more than a
millimetre. Find out which joints that error comes from. Write `encoder_sensitivity(chain, q, offset_deg=0.1)`.

* **Receives** a `Chain`, a configuration `q`, and an encoder offset in degrees.
* **Returns** an array with one number per joint: how far, **in millimetres**, the chain's tip moves when that
  joint alone reads `offset_deg` more than it should, as the straight-line distance between the tip's two positions
  (its position only, not its orientation).

Measure it with `fk` (`jacobian` is disabled while your function runs). Then look at the numbers for the Panda at
`PANDA_HOME`: which joint is worst, and why does joint 7 cost nothing there?
""",
    r"""
def encoder_sensitivity(chain, q, offset_deg=0.1):
    q = np.asarray(q, dtype=float)
    # YOUR CODE HERE: one distance in millimetres per joint
    raise NotImplementedError
""",
    r"""
def _tests(fn):
    import r101.kinematics as K
    model, data = load_panda()
    chain = panda_chain(model)

    def forbidden(*args, **kwargs):
        raise AssertionError("jacobian is disabled here: measure with fk, one joint at a time")

    def call(*args):                                             # the learner's function, with jacobian disabled
        had, saved = "jacobian" in globals(), (K.jacobian, globals().get("jacobian"))
        K.jacobian = globals()["jacobian"] = forbidden
        try:
            return fn(*args)
        finally:
            K.jacobian = saved[0]
            if had:
                globals()["jacobian"] = saved[1]
            else:
                del globals()["jacobian"]

    got = call(chain, PANDA_HOME)
    assert got is not None, "return one number per joint"
    got = np.asarray(got, dtype=float)
    assert got.shape == (7,), f"return one number per joint, shape (7,); got {got.shape}"
    want = np.array([0.535850169, 0.59937978, 0.568874151, 0.853568107, 0.367185938, 0.398042786, 0.0])  # offline, fk
    assert not np.allclose(got, got[0]), (
        "every joint gives the same number: move one joint at a time, with the others at their true angles")
    assert not np.allclose(got, want * 180 / np.pi, rtol=1e-2), "the offset is in degrees: convert it to radians"
    assert not np.allclose(got, want / 1000, rtol=1e-3), "return millimetres, not metres"
    frames, T_tip = fk(chain, PANDA_HOME)
    to_origin = 1000 * np.deg2rad(0.1) * np.array([np.linalg.norm(T_tip[:3, 3] - T[:3, 3]) for T in frames])
    assert not np.allclose(got, to_origin, rtol=1e-3), (
        "that is the distance from each joint's origin to the hand: the hand moves on a circle around the joint's "
        "axis, so what counts is its distance from that axis. Measure with fk instead")
    if np.isclose(got[-1], 1000 * np.deg2rad(0.1), rtol=1e-3):
        raise AssertionError(f"joint 7 costs {got[-1]:.4f}, 1000 times 0.1° in radians: that is how far the tool turns, "
                             "not how far its tip moves. Measure the tip's position only")
    if got[-1] > 1e-6 and np.isclose(got[0], want[0], rtol=1e-6):
        raise AssertionError(f"joint 1 is right, but joint 7 moves the tip by {got[-1]:.3f} mm, though its axis passes "
                             "through the tool point: the offsets of the joints before it are still in q. Give every "
                             "joint its own copy of q, with that joint's offset alone")
    mm = lambda x: "[" + ", ".join(f"{v:.6f}" for v in x) + "]"             # enough digits to see a difference
    assert np.allclose(got, want, rtol=1e-6, atol=1e-9), (
        f"at PANDA_HOME, 0.1°: the tip moves by {mm(want)} mm, joint by joint; you return {mm(got)} mm")
    q = np.array([0.4, -0.3, 0.8, -1.9, -0.6, 2.1, -0.5])
    want = np.array([5.004194886, 4.280687313, 5.351648181, 4.948126987, 1.19722918, 1.990207868, 0.0])
    got = np.asarray(call(chain, q, 0.5), dtype=float)
    if not np.allclose(got, want, rtol=1e-6, atol=1e-9) and np.allclose(got, want, rtol=1e-4) and \
            np.all(got >= want - 1e-9):
        ppm = 1e6 * np.max((got - want)[want > 0] / want[want > 0])
        raise AssertionError(
            f"at another pose, 0.5°: the tip moves by {mm(want)} mm; you return {mm(got)} mm, about {ppm:.0f} parts "
            "per million more. That is the length of the arc the tip would travel (its distance from the axis times "
            "the angle), or a linear estimate of the move (a Jacobian column times the angle), which is the same: "
            "the tests want the straight-line distance between the tip's two positions that fk gives")
    assert np.allclose(got, want, rtol=1e-6, atol=1e-9), (
        f"at another pose, 0.5°: the tip moves by {mm(want)} mm; you return {mm(got)} mm")
""",
    [r"""An encoder that reads a little too much makes the robot believe a joint is where it is not. Ask `fk` where the
tip is with the true angles, then where it is with one angle wrong, and compare.""",
     r"""For each joint `i`: copy `q`, add the offset (in radians) to joint `i` only, run `fk`, and measure the distance
between the two positions of the tip, in millimetres.""",
     r"""`p0 = fk(chain, q)[1][:3, 3]`; for joint `i`: `q_off = q.copy(); q_off[i] += np.deg2rad(offset_deg)`, and the
answer for `i` is `1000 * np.linalg.norm(fk(chain, q_off)[1][:3, 3] - p0)`. Joint 7 turns about an axis that
passes through the tool point, and a point on the axis does not move."""],
    r"""
def encoder_sensitivity(chain, q, offset_deg=0.1):
    q = np.asarray(q, dtype=float)
    p0 = fk(chain, q)[1][:3, 3]
    moved = []
    for i in range(len(q)):
        q_off = q.copy()
        q_off[i] += np.deg2rad(offset_deg)                          # this joint alone reads a little more
        moved.append(np.linalg.norm(fk(chain, q_off)[1][:3, 3] - p0))
    return 1000 * np.array(moved)                                   # metres -> millimetres
""", "encoder_sensitivity")

# ------------------------------------------------------------------------------------------------------ P3.3
CELLS += practice_cells("P3.3", "The ring of an n-link arm", 2, "derive and verify",
    r"""
Section 3.5 found that the free 2-link arm reaches a ring, from $|l_1 - l_2|$ to $l_1 + l_2$. Work out the ring
of a planar arm with **any number of links**, all joints turning freely, on paper. Then write
`reach_limits(lengths)`.

* **Receives** `lengths`, the link lengths (at least one, all positive, in any order).
* **Returns** `(r_min, r_max)`: the smallest and the largest distance from the base the hand can reach.

The tests sample 100,000 configurations of each arm, check that no hand lands outside your ring, and that the
samples reach its edges. Try your formula on three equal links before you run them: can the hand touch the base?
""",
    r"""
def reach_limits(lengths):
    lengths = np.asarray(lengths, dtype=float)
    # YOUR CODE HERE: return (r_min, r_max)
    raise NotImplementedError
""",
    r"""
def _tests(fn):
    rng = np.random.default_rng(0)

    def sampled(lengths, n=100_000):                              # distances of 100,000 random hands from the base
        q = rng.uniform(-np.pi, np.pi, (n, len(lengths)))
        angles = np.cumsum(q, axis=1)                            # each link's direction: the joint angles add up
        tip = (np.asarray(lengths) * np.stack([np.cos(angles), np.sin(angles)], -1).transpose(2, 0, 1)).sum(-1)
        return np.linalg.norm(tip, axis=0)

    got = fn(np.array([1.0, 0.7]))
    assert got is not None and len(got) == 2, "return (r_min, r_max)"
    r_min, r_max = (float(np.asarray(v).squeeze()) for v in got)
    assert np.isclose(r_min, 0.3) and np.isclose(r_max, 1.7), f"the arm of 3.5 (1.0, 0.7) reaches 0.3 to 1.7 m, got {r_min:.3f} to {r_max:.3f}"
    for lengths in ([0.3, 1.0, 0.4], [0.5, 0.5, 0.5], [1.0, 0.4, 0.3], [2.0, 0.5, 0.5, 0.5], [0.6, 0.6], [0.4, 0.9, 1.6, 0.5], [0.8]):
        r_min, r_max = (float(np.asarray(v).squeeze()) for v in fn(np.array(lengths)))
        reach = sampled(lengths)
        assert r_min >= -1e-12, (f"links {lengths}: r_min = {r_min:.3f}: a distance cannot be negative. When the "
                                 "other links are long enough to fold back past the base, the hand can reach the base itself")
        assert reach.max() <= r_max + 1e-9, f"links {lengths}: a sampled hand lies {reach.max():.3f} m from the base, beyond your r_max {r_max:.3f}"
        assert reach.min() >= r_min - 1e-9, (
            f"links {lengths}: a sampled hand lies {reach.min():.3f} m from the base, inside your r_min {r_min:.3f}. "
            "Does your formula assume that the first link is the longest?")
        assert r_max - reach.max() < 0.01, f"links {lengths}: your r_max {r_max:.3f} is never reached (samples go up to {reach.max():.3f})"
        assert reach.min() - r_min < 0.03, (
            f"links {lengths}: your r_min {r_min:.3f} is never reached (samples come down to {reach.min():.3f}). "
            "Which link decides how close the hand can come?")
""",
    [r"""The outer edge is the arm stretched straight. For the inner edge, ask which link the others have to fold
back against, and whether together they can cancel it.""",
     r"""The hand is the sum of the link vectors. If the longest link is longer than all the others together, the
others can at best point straight back along it, which leaves a gap; if not, the links can close into a polygon
and the hand reaches the base.""",
     r"""`r_max = lengths.sum()` and `r_min = max(0, lengths.max() - (lengths.sum() - lengths.max()))`; for two links
this is $|l_1 - l_2|$ again."""],
    r"""
def reach_limits(lengths):
    lengths = np.asarray(lengths, dtype=float)
    longest, others = lengths.max(), lengths.sum() - lengths.max()
    # The others fold back along the longest link; if they are longer together, the links close into a polygon.
    return max(0.0, longest - others), lengths.sum()
""", "reach_limits")

# ------------------------------------------------------------------------------------------------------ P3.4
CELLS += practice_cells("P3.4", "Reading the robot's file", 2, "debug",
    r"""
Section 3.3 read the Panda's geometry from its MJCF file, where every `<body>` gives `pos` and `quat` in its
parent's frame as strings of numbers. A colleague wrote their own reader of one body's fixed transform, and the
arm they built with it is centimetres off MuJoCo. The function below has **two bugs**; delete its first line,
run the tests and fix both.

* **Receives** the `pos` and `quat` attributes of a body as strings (`"0 -0.316 0"`, `"1 1 0 0"`); either may be
  missing from the file, and then the defaults apply: no offset, no rotation.
* **Returns** the 4×4 transform of the body's frame in its parent's frame.

Read again how 3.3 described the `quat` attribute before you start.
""",
    r"""
def body_transform(pos=None, quat=None):
    raise NotImplementedError("delete this line, run the tests, then find and fix the two bugs below")
    p = np.array([float(v) for v in (pos or "0 0 0").split()])
    x, y, z, w = (float(v) for v in (quat or "0 0 0 1").split())
    R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                  [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                  [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])
    return make_T(R, p)
""",
    r"""
def _tests(fn):
    import xml.etree.ElementTree as ET
    got = fn("0.1 0.2 0.3", None)
    assert got is not None, "return the 4x4 transform"
    got = np.asarray(got, dtype=float)
    assert got.shape == (4, 4), f"return a 4x4 transform, got shape {got.shape}"
    assert np.allclose(got, make_T(np.eye(3), [0.1, 0.2, 0.3])), "pos='0.1 0.2 0.3' and no quat: a pure shift"
    assert np.allclose(fn(None, None), np.eye(4)), "with neither attribute the body sits on its parent: the identity"
    quarter_z = np.asarray(fn(None, "0.7071068 0 0 0.7071068"), dtype=float)
    if np.allclose(quarter_z[:3, :3], rotx(np.pi / 2), atol=1e-6):
        raise AssertionError("quat='0.7071068 0 0 0.7071068' is a quarter turn about z, but you build a quarter "
                             "turn about x. In MJCF, as in MuJoCo and in this course, a quaternion is written "
                             "w x y z: the scalar comes first")
    assert np.allclose(quarter_z[:3, :3], rotz(np.pi / 2), atol=1e-6), (
        f"quat='0.7071068 0 0 0.7071068' is a quarter turn about z; you build {np.round(quarter_z[:3, :3], 3).tolist()}")
    unnormalised = np.asarray(fn(None, "1 1 0 0"), dtype=float)[:3, :3]
    assert np.allclose(unnormalised.T @ unnormalised, np.eye(3), atol=1e-6), (
        "quat='1 1 0 0' gave a matrix that is not a rotation. MJCF does not require unit quaternions (3.3 noted "
        "that the Panda's are not normalised): divide by the norm first, as R_from_quat does")
    assert np.allclose(unnormalised, rotx(np.pi / 2)), "quat='1 1 0 0' is a quarter turn about x"
    # Every body of the Panda's arm, against what MuJoCo's compiler made of the same attributes.
    model, data = load_panda()
    root = ET.parse(str(ASSETS / "franka_emika_panda" / "panda.xml")).getroot()
    for body in root.iter("body"):
        name = body.get("name")
        b = model.body(name).id
        want = make_T(R_from_quat(model.body_quat[b]), model.body_pos[b])
        got = np.asarray(fn(body.get("pos"), body.get("quat")), dtype=float)
        assert np.allclose(got, want, atol=1e-6), (
            f"body {name!r} (pos={body.get('pos')!r}, quat={body.get('quat')!r}): MuJoCo's compiler builds "
            f"{want.round(4).tolist()}, you build {got.round(4).tolist()}")
""",
    [r"""Run the tests on the code as given: the first failing message names a symptom. Then compare the reader with
how 3.3 described the attribute, word by word: the order of the four numbers, and whether they form a unit
vector.""",
     r"""MJCF writes a quaternion `w x y z`, scalar first, and the colleague unpacks it as `x y z w`; the default
"no rotation" has to change with it. And the matrix formula they typed is valid for unit quaternions only, while
the Panda's file writes `quat="1 -1 0 0"`, of length √2.""",
     r"""`w, x, y, z = (float(v) for v in (quat or "1 0 0 0").split())`, then divide all four by their norm before
the formula, or replace the formula by `R_from_quat([w, x, y, z])`, which normalises."""],
    r"""
def body_transform(pos=None, quat=None):
    p = np.array([float(v) for v in (pos or "0 0 0").split()])
    q = np.array([float(v) for v in (quat or "1 0 0 0").split()])    # bug 1: MJCF writes w x y z, scalar first
    return make_T(R_from_quat(q), p)                                  # bug 2: R_from_quat divides by the norm first
""", "body_transform")

# ------------------------------------------------------------------------------------------------------ P3.5
CELLS += practice_cells("P3.5", "A chain from a measured pose", 3, "implement",
    r"""
No model file for this arm, only a calibration report. A laser tracker measured, with the arm held at a known
configuration `q0`, where each joint's axis is: a point on it (`anchors`) and its direction (`axes`), both in
the world frame, and the pose of the tool, `T_tool`. Build a `Chain` from these measurements.

* **Receives** `anchors` and `axes`, `(n, 3)` arrays (world frame, at `q0`; joints from base to tip; the axes are
  unit vectors and point the way a positive angle turns); `T_tool`, the 4×4 tool pose in the world at `q0`;
  `q0`, the joint angles at which everything was measured (as the encoders read them); `lower` and `upper`, the
  joint limits.
* **Returns** a `Chain` whose `fk(chain, q)` gives the tool's pose for **any** `q`, in the same angles as the
  encoders.

Put joint $i$'s frame origin on `anchors[i]` (the tests check that `fk(chain, q0)` puts it there); its
orientation is yours to choose, and one choice makes the job much easier. The tests measure the Panda in MuJoCo,
at `q0 = 0` first, then at `PANDA_HOME`, and compare your chain's `fk` with MuJoCo at random configurations.
""",
    r"""
def chain_from_measurement(anchors, axes, T_tool, q0, lower, upper):
    anchors, axes, q0 = (np.asarray(a, dtype=float) for a in (anchors, axes, q0))
    # YOUR CODE HERE: return Chain(T_fixed, axes_in_own_frames, T_tip, lower, upper)
    raise NotImplementedError
""",
    r"""
def _tests(fn):
    model, data = load_panda()
    joints = [model.joint(name).id for name in PANDA_JOINTS]
    site = model.site("tcp").id

    def measure(q0):                                             # what the laser tracker reports, from MuJoCo
        data.qpos[:7] = q0
        mujoco.mj_kinematics(model, data)
        T_tool = make_T(data.site_xmat[site].reshape(3, 3).copy(), data.site_xpos[site].copy())
        return data.xanchor[joints].copy(), data.xaxis[joints].copy(), T_tool

    def mujoco_tool(q):
        data.qpos[:7] = q
        mujoco.mj_kinematics(model, data)
        return make_T(data.site_xmat[site].reshape(3, 3).copy(), data.site_xpos[site].copy())

    lower, upper = model.jnt_range[joints, 0].copy(), model.jnt_range[joints, 1].copy()
    rng = np.random.default_rng(0)
    for name, q0 in [("q0 = 0", np.zeros(7)), ("q0 = PANDA_HOME", PANDA_HOME)]:
        anchors, axes, T_tool = measure(q0)
        chain = fn(anchors.copy(), axes.copy(), T_tool.copy(), q0.copy(), lower, upper)
        assert chain is not None, "return a Chain"
        assert isinstance(chain, Chain), f"return a Chain, got {type(chain).__name__}"
        frames, T = fk(chain, q0)
        origins = np.array([F[:3, 3] for F in frames])
        frames_at_0, T_at_0 = fk(chain, np.zeros(7))
        if np.any(q0) and np.allclose([F[:3, 3] for F in frames_at_0], anchors, atol=1e-9) and \
                np.allclose(T_at_0, T_tool, atol=1e-9):
            raise AssertionError(f"{name}: your chain is in the measured pose when all its angles are 0, but at the "
                                 "measurement the encoders read q0. Undo the turn by q0 in each fixed transform, so "
                                 "that fk(chain, q0) is the measured pose")
        if np.allclose(origins, np.cumsum(anchors, axis=0), atol=1e-6) and not np.allclose(origins, anchors):
            raise AssertionError(f"{name}: each joint frame sits at the sum of the anchors so far: T_fixed is "
                                 "relative to the previous joint's frame, so it needs the step from the previous "
                                 "anchor, not the anchor's position in the world")
        if np.allclose(chain.T_tip, T_tool) and not np.allclose(T, T_tool):
            raise AssertionError(f"{name}: T_tip is the tool's pose in the world; the chain needs it in the last "
                                 "joint's frame")
        assert np.allclose(origins, anchors, atol=1e-9), (
            f"{name}: at q0 the joint frames must sit on the measured anchors; joint origins are off by up to "
            f"{np.abs(origins - anchors).max():.3f} m")
        assert np.allclose(T, T_tool, atol=1e-9), f"{name}: at q0 the chain's tool must be the measured T_tool"
        for _ in range(5):
            q = rng.uniform(lower, upper)
            err = np.abs(fk(chain, q)[1] - mujoco_tool(q)).max()
            if err > 1e-6 and np.abs(fk(chain, q + q0)[1] - mujoco_tool(q)).max() < 1e-6:
                raise AssertionError(f"{name}: your chain treats the angles as if they were zero at the measurement: "
                                     "at q0 the encoders read q0, not 0. Undo the turn by q0 in each fixed transform")
            assert err < 1e-6, f"{name}: at a random q the tool differs from MuJoCo's by {err:.1e}"
""",
    [r"""Choose every joint frame to have the world's orientation **at the measurement**. Then each fixed transform is
a pure shift from one anchor to the next, and each axis, written in its own frame, is just the measured direction.
What is left is the fact that at the measurement the joints were at `q0`, not at 0.""",
     r"""With those frames, joint $i$'s frame at `q0` seen from joint $i-1$'s is `make_T(I, anchors[i] - anchors[i-1])`
(from the world origin for the first joint), and `fk` builds it as `T_fixed[i] @ Rot(axis_i, q0[i])`. So
`T_fixed[i]` must undo that turn. The tip transform is the tool seen from the last anchor's frame.""",
     r"""`T_fixed[i] = make_T(np.eye(3), anchors[i] - previous) @ make_T(exp_so3(-axes[i] * q0[i]), np.zeros(3))`,
with `previous` the zero vector for the first joint; `axes` unchanged; `T_tip = make_T(np.eye(3), -anchors[-1]) @
T_tool`."""],
    r"""
def chain_from_measurement(anchors, axes, T_tool, q0, lower, upper):
    anchors, axes, q0 = (np.asarray(a, dtype=float) for a in (anchors, axes, q0))
    T_fixed, previous = [], np.zeros(3)
    for anchor, axis, angle in zip(anchors, axes, q0):
        # frames with the world's orientation at q0: a shift from the previous anchor, then undo the turn by q0[i]
        # (fk applies Rot(axis, q_i) after T_fixed, so at q = q0 the frame comes out world-aligned again)
        T_fixed.append(make_T(np.eye(3), anchor - previous) @ make_T(exp_so3(-axis * angle), np.zeros(3)))
        previous = anchor
    T_tip = make_T(np.eye(3), -anchors[-1]) @ np.asarray(T_tool, dtype=float)   # the tool seen from the last frame
    return Chain(np.array(T_fixed), axes.copy(), T_tip, np.array(lower, dtype=float), np.array(upper, dtype=float))
""", "chain_from_measurement")

# ------------------------------------------------------------------------------------------------------ P3.6
CELLS += practice_cells("P3.6", "A robot shaped like a tree", 3, "extend",
    r"""
A serial chain is a special case. A two-armed robot on a lift is a **tree**: the lift carries a torso, and the
torso carries two arms. And the lift is not a hinge but a **slide** joint, which moves along its axis instead of
turning about it. Extend the forward kinematics of 3.3 to both.

* **Receives** `parents`, a list with the index of each joint's parent joint (−1 for a joint mounted on the world);
  `T_fixed`, an `(n, 4, 4)` array: joint $i$'s frame in its parent joint's frame (after the parent's motion) at
  $q_i = 0$, as in `Chain`; `axes`, `(n, 3)`: each joint's axis in its own frame; `kinds`, a list of `"hinge"` or
  `"slide"`; and `q`: angles for hinges (rad) and distances for slides (m).
* **Returns** the list of the n joint frames in the world, after their motion, as `fk` returns them for a chain.
* The joints are listed in the order of the robot's description file, **not** in the order of the tree: a parent
  may come after its child.

The tests build the same robot in MuJoCo and compare every frame.
""",
    r"""
def fk_tree(parents, T_fixed, axes, kinds, q):
    # YOUR CODE HERE: return a list of n 4x4 world poses
    raise NotImplementedError
""",
    r"""
def _tests(fn):
    # A lift (slide along z), a torso that turns, and two 2-joint arms; each entry: (parent, rpy, position, axis, kind)
    robot = [(-1, (0.0, 0.0, 0.3), (0.2, -0.1, 0.5), (0, 0, 1), "slide"),
             (0, (0.0, 0.0, 0.0), (0.0, 0.0, 0.4), (0, 0, 1), "hinge"),
             (1, (0.4, 0.0, 0.0), (0.0, 0.25, 0.3), (0, 1, 0), "hinge"),
             (2, (0.0, 0.3, 0.0), (0.35, 0.0, 0.0), (0, 0, 1), "hinge"),
             (1, (-0.4, 0.0, 0.0), (0.0, -0.25, 0.3), (0, 1, 0), "hinge"),
             (4, (0.0, -0.2, 0.5), (0.35, 0.0, 0.0), (1, 0, 0), "slide")]
    from r101.geometry import rpy_to_R

    def as_mujoco(robot):                                        # the same robot as nested MJCF bodies
        children = {i: [j for j, r in enumerate(robot) if r[0] == i] for i in range(-1, len(robot))}

        def body(i):
            _, rpy, pos, axis, kind = robot[i]
            w, x, y, z = quat_from_R(rpy_to_R(*rpy))
            inner = "".join(body(j) for j in children[i])
            return (f'<body name="b{i}" pos="{pos[0]} {pos[1]} {pos[2]}" quat="{w} {x} {y} {z}">'
                    f'<joint name="j{i}" type="{kind}" axis="{axis[0]} {axis[1]} {axis[2]}"/>'
                    f'<geom size="0.02" mass="1"/>{inner}</body>')
        return mujoco.MjModel.from_xml_string(
            f'<mujoco><worldbody>{"".join(body(i) for i in children[-1])}</worldbody></mujoco>')

    def table(robot, order):
        index = {old: new for new, old in enumerate(order)}
        rows = [robot[i] for i in order]
        parents = [index[r[0]] if r[0] >= 0 else -1 for r in rows]
        T_fixed = np.array([make_T(rpy_to_R(*r[1]), r[2]) for r in rows])
        return parents, T_fixed, np.array([r[3] for r in rows], dtype=float), [r[4] for r in rows]

    model = as_mujoco(robot)
    data = mujoco.MjData(model)

    def mujoco_frames(q):                                        # q in the order of `robot`
        for i, value in enumerate(q):
            data.qpos[model.jnt_qposadr[model.joint(f"j{i}").id]] = value
        mujoco.mj_kinematics(model, data)
        return [make_T(data.xmat[model.body(f"b{i}").id].reshape(3, 3).copy(), data.xpos[model.body(f"b{i}").id].copy())
                for i in range(len(q))]

    def call(*args):
        try:
            result = fn(*args)
        except NotImplementedError:
            raise
        except Exception as e:
            raise AssertionError(f"with parents {args[0]}, fk_tree raised {type(e).__name__}: {e}. Was a parent's "
                                 "frame used before it had been computed?") from None
        assert result is not None, "return the list of joint frames"
        return np.asarray(result, dtype=float)

    q = np.array([0.15, 0.7, -0.5, 1.1, 0.9, 0.08])
    parents, T_fixed, axes, kinds = table(robot, range(6))
    got = call(parents, T_fixed, axes, kinds, q)
    assert got.shape == (6, 4, 4), f"return one 4x4 pose per joint, shape (6, 4, 4); got {got.shape}"
    want = np.array(mujoco_frames(q))
    if np.allclose(got[4], got[3] @ inv_T(want[1]) @ want[4]):              # joint 4 hung on joint 3, not on joint 1
        raise AssertionError("every joint was hung on the joint listed before it, as in a chain. Here each joint "
                             "hangs on parents[i]: joint 4 starts the second arm, from the torso (joint 1)")
    if np.allclose(got[0], T_fixed[0] @ make_T(exp_so3(axes[0] * q[0]), np.zeros(3))):
        raise AssertionError("the lift turned about its axis: a slide joint moves along its axis, by q_i metres")
    if np.allclose(got[5][:3, 3], [0.665160453, -0.081027247, 1.039758499]):  # worked out offline
        raise AssertionError("joint 5 slid along its axis before its fixed transform: the axis is written in the "
                             "joint's own frame, so the motion comes after T_fixed[i] in the product")
    assert np.allclose(got[0], want[0], atol=1e-9), (
        "joint 0, the lift, slides 0.15 m along its own z axis: its frame should be T_fixed[0] followed by that "
        f"shift. Got the origin at {got[0][:3, 3].round(3)}, expected {want[0][:3, 3].round(3)}")
    for i in range(6):
        assert np.allclose(got[i], want[i], atol=1e-9), (
            f"joint {i} (parent {parents[i]}, a {kinds[i]}): its frame differs from MuJoCo's by "
            f"{np.abs(got[i] - want[i]).max():.2e}")
    order = [5, 3, 0, 4, 2, 1]                                   # the same robot, listed in another order
    parents, T_fixed, axes, kinds = table(robot, order)
    got = call(parents, T_fixed, axes, kinds, q[order])
    want = np.array(mujoco_frames(q))[order]
    bad = [i for i in range(6) if not np.allclose(got[i], want[i], atol=1e-9)]
    assert not bad, (f"with the joints listed in another order (parents {parents}), the frames of entries {bad} are "
                     "wrong: a joint's frame needs its parent's frame first, wherever the parent sits in the list")
    rng = np.random.default_rng(0)
    for _ in range(5):
        q = rng.uniform(-1.5, 1.5, 6)
        got = call(*table(robot, range(6)), q)
        assert np.allclose(got, np.array(mujoco_frames(q)), atol=1e-9), "wrong at a random configuration"
""",
    [r"""Each frame is its parent's frame times its own fixed transform times its own motion, exactly as one step of
`fk`. The two new things are where the parent's frame comes from, and what the motion of a slide is.""",
     r"""A slide's motion is the pure translation `make_T(np.eye(3), axis * q_i)`, a hinge's the turn
`make_T(exp_so3(axis * q_i), 0)`, both after `T_fixed[i]`. Because a parent may be listed after its child, compute
frames on demand: a small recursive function that first makes sure the parent's frame is known (and remembers
every frame it has computed).""",
     r"""`world = [None] * n`; `def frame(i)`: if `world[i]` is None, `base = np.eye(4) if parents[i] < 0 else
frame(parents[i])` and `world[i] = base @ T_fixed[i] @ motion(i)`; return `world[i]`. Then
`return [frame(i) for i in range(n)]`."""],
    r"""
def fk_tree(parents, T_fixed, axes, kinds, q):
    n = len(parents)
    world = [None] * n

    def motion(i):
        if kinds[i] == "slide":
            return make_T(np.eye(3), np.asarray(axes[i]) * q[i])           # along the axis, in the joint's own frame
        return make_T(exp_so3(np.asarray(axes[i]) * q[i]), np.zeros(3))  # a hinge: a turn about it

    def frame(i):
        if world[i] is None:                                             # the parent first, wherever it is listed
            base = np.eye(4) if parents[i] < 0 else frame(parents[i])
            world[i] = base @ T_fixed[i] @ motion(i)                     # one step of fk, from the parent's frame
        return world[i]

    return [frame(i) for i in range(n)]
""", "fk_tree")
