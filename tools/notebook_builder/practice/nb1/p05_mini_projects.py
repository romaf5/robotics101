"""Practice · mini-projects: the Panda rebuilt from its data sheet (FK, Jacobian, IK with a report of what cannot be
reached), and a planar arm that plans its way round obstacles in a 3-D configuration space."""
from common import md, code, practice_cells

PART = "M"
CELLS = []

CELLS.append(md(r"""
---
# Mini-projects

Two projects that combine Parts 1 to 4 of `01_geometry.ipynb`, three steps each. Each step is a task with its own
tests and hints; a later step calls the functions you wrote in the earlier ones, so do them in order. A later
step's tests first run the earlier steps' tests again, and say so if one of those does not pass any more.

* **M1 · The Panda from its data sheet** (Parts 2, 3, 4): forward kinematics from a table of four numbers per
  joint, its Jacobian, and an IK that reaches a list of targets and says why it cannot reach the others.
* **M2 · Reaching round obstacles** (Parts 1, 3, 4): the configuration space of a 3-link arm among discs, a
  shortest path through it on a three-dimensional torus, and a joint-space path that takes the hand to a target.
"""))

CELLS.append(code(r"""
import mujoco
from collections import deque
from r101.geometry import exp_so3, log_so3, rotx, roty, rotz, make_T, inv_T, wrap_angle
from r101.kinematics import fk_planar, ik_planar_2link, numeric_jacobian, pose_error
from r101.robots import PANDA_HOME, load_panda
"""))

# ------------------------------------------------------------------------------------------------------ M1
CELLS.append(md(r"""
## M1 · The Panda from its data sheet

Franka's documentation does not ship a MuJoCo file; it describes the arm by a table of **modified
Denavit-Hartenberg parameters** (Craig's convention), the four-number description of a fixed transform that 3.3's
"On a real robot" mentioned. Each row $i$ gives $a_{i-1}$, $d_i$, $\alpha_{i-1}$, and joint $i$'s angle is
$\theta_i = q_i$. Frame $i$ sits on joint $i$, which turns about frame $i$'s **z axis**, and

$$T_{i-1,\,i} \;=\; R_x(\alpha_{i-1})\;\, \text{Trans}_x(a_{i-1})\;\, R_z(\theta_i)\;\, \text{Trans}_z(d_i).$$

Read it with moving axes (2.2): turn about the previous frame's x axis by $\alpha_{i-1}$, slide along that x axis
by $a_{i-1}$, turn about the new z axis by the joint angle, slide along that z axis by $d_i$. The last row
describes the **flange**, where tools are bolted on: it is fixed ($\theta = 0$). Frame 0 is the base, and the
world frame.

| row | $a_{i-1}$ (m) | $d_i$ (m) | $\alpha_{i-1}$ (rad) |
|---|---|---|---|
| joint 1 | 0 | 0.333 | 0 |
| joint 2 | 0 | 0 | −π/2 |
| joint 3 | 0 | 0.316 | π/2 |
| joint 4 | 0.0825 | 0 | π/2 |
| joint 5 | −0.0825 | 0.384 | −π/2 |
| joint 6 | 0 | 0 | π/2 |
| joint 7 | 0.088 | 0 | π/2 |
| flange | 0 | 0.107 | 0 |

The cell below holds it as `PANDA_DH`, one row `(a, d, alpha)` per line. MuJoCo's model of the Panda, which the
tests use as the judge, was never built from this table.
"""))

CELLS.append(code(r"""
PANDA_DH = np.array([[0.0, 0.333, 0.0], [0.0, 0.0, -np.pi / 2], [0.0, 0.316, np.pi / 2], [0.0825, 0.0, np.pi / 2],
                     [-0.0825, 0.384, -np.pi / 2], [0.0, 0.0, np.pi / 2], [0.088, 0.0, np.pi / 2],
                     [0.0, 0.107, 0.0]])                     # rows (a_{i-1}, d_i, alpha_{i-1}); the last is the flange
print(PANDA_DH.round(4))
"""))

CELLS += practice_cells("M1.1", "Forward kinematics from the table", 4, "implement",
    r"""
Write `fk_dh(dh, q)`, the forward kinematics of any arm described by such a table.

* **Receives** `dh`, an `(n + 1, 3)` array of rows `(a, d, alpha)`: n joints, then the flange; and `q`, the n joint
  angles.
* **Returns** `(frames, T_flange)`: the list of the n joint frames in the world (frame $i$ after its joint's turn,
  as `fk` returns them), and the 4×4 pose of the flange.

The tests check a planar arm written as a table against `fk_planar`, then the Panda's seven frames against
MuJoCo's bodies `link1` to `link7`, and the flange against the body `hand` (which sits on the flange, turned by
−45° about its z axis).
""",
    r"""
def fk_dh(dh, q):
    dh, q = np.asarray(dh, dtype=float), np.asarray(q, dtype=float)
    # YOUR CODE HERE: return (frames, T_flange)
    raise NotImplementedError
""",
    r"""
def _tests(fn):
    L = np.array([0.7, 0.5, 0.3])
    planar = np.array([[0.0, 0.0, 0.0], [L[0], 0.0, 0.0], [L[1], 0.0, 0.0], [L[2], 0.0, 0.0]])  # three hinges about z
    q = np.array([0.4, -0.9, 1.3])
    result = fn(planar, q)
    assert result is not None and len(result) == 2, "return (frames, T_flange)"
    frames, T = list(result[0]), np.asarray(result[1], dtype=float)
    assert len(frames) == 3 and T.shape == (4, 4), f"three joints: three frames and a 4x4 flange; got {len(frames)}, {T.shape}"
    points = fk_planar(q, L)
    standard = np.array([[0.696706709, -0.717356091, 0.0, 1.171673161], [0.717356091, 0.696706709, 0.0, 0.238286996],
                         [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]])      # this table read in the standard order
    if np.allclose(T, standard, atol=1e-8):
        raise AssertionError("that is the standard DH order (turn and slide along z first, then along x). The table "
                             "is in the modified convention: Rx(alpha) Trans_x(a) first, then Rz(theta) Trans_z(d)")
    if np.allclose(T[:3, 3], np.r_[points[-2], 0]):
        raise AssertionError("the flange is the last joint's frame: the table's last row is one more fixed transform, "
                             "with theta = 0")
    assert np.allclose([F[:3, 3] for F in frames], np.c_[points[:-1], np.zeros(3)]), (
        "a planar arm written as a table: its joint frames should sit at the joints fk_planar finds")
    assert np.allclose(T[:3, 3], np.r_[points[-1], 0]), f"the planar arm's flange should be at its tip {points[-1].round(3)}"
    assert np.allclose(T[:3, :3], rotz(q.sum())), "the planar arm's flange should be turned by q1 + q2 + q3 about z"
    model, data = load_panda()
    rng = np.random.default_rng(0)
    for _ in range(5):
        q = rng.uniform(model.jnt_range[:7, 0], model.jnt_range[:7, 1])
        data.qpos[:7] = q
        mujoco.mj_kinematics(model, data)
        frames, T = fn(PANDA_DH, q)
        for i in range(7):
            b = model.body(f"link{i + 1}").id
            want = make_T(data.xmat[b].reshape(3, 3), data.xpos[b])
            got = np.asarray(frames[i], dtype=float)
            assert np.allclose(got, want, atol=1e-9), (
                f"the Panda's frame {i + 1} differs from MuJoCo's body link{i + 1} by {np.abs(got - want).max():.2e}"
                + (" (its origin is right but it is turned: is the frame taken after the joint's turn?)"
                   if np.allclose(got[:3, 3], want[:3, 3]) else ""))
        hand = model.body("hand").id
        want = make_T(data.xmat[hand].reshape(3, 3) @ rotz(np.pi / 4), data.xpos[hand])
        assert np.allclose(np.asarray(T, dtype=float), want, atol=1e-9), "the flange differs from MuJoCo's hand body"
""",
    [r"""One row is one fixed transform with the joint's turn inside it, and forward kinematics is the product of the
rows from the base outwards (3.2, 3.3). Build each row's transform from four elementary ones, in the order of the
formula above.""",
     r"""`make_T(rotx(alpha), [a, 0, 0])` is "turn about x by alpha, then slide along the new x by a" (rotation and
translation along the same axis commute); `make_T(rotz(theta), [0, 0, d])` is the z half. Multiply them in that
order onto a running product, starting from the identity. Rows 0 to n − 1 use θ = q[i] and give the n frames;
the last row uses θ = 0 and gives the flange.""",
     r"""`T = np.eye(4)`; for each row `i`: `theta = q[i] if i < len(q) else 0.0`;
`T = T @ make_T(rotx(alpha), [a, 0, 0]) @ make_T(rotz(theta), [0, 0, d])`; append `T` to `frames` for the joint
rows. Return `frames, T`."""],
    r"""
def fk_dh(dh, q):
    dh, q = np.asarray(dh, dtype=float), np.asarray(q, dtype=float)
    T, frames = np.eye(4), []
    for i, (a, d, alpha) in enumerate(dh):
        theta = q[i] if i < len(q) else 0.0                      # the last row is the flange: no joint
        # modified DH: Rx(alpha) Trans_x(a), then Rz(theta) Trans_z(d) (each pair along one axis, so it commutes)
        T = T @ make_T(rotx(alpha), [a, 0.0, 0.0]) @ make_T(rotz(theta), [0.0, 0.0, d])
        if i < len(q):
            frames.append(T)
    return frames, T
""", "fk_dh")

CELLS += practice_cells("M1.2", "Its Jacobian", 4, "implement",
    r"""
Write `jacobian_dh(dh, q)`: the 6×n geometric Jacobian of the **flange**, rows $v$ then $\omega$ in world axes, as
in 4.5, built from the frames of your `fk_dh`.

* **Receives** the table `dh` and joint angles `q`.
* **Returns** the 6×n Jacobian of the flange's origin and orientation.

Mind which axis each joint turns about in this convention, and from which point the lever arm runs. The tests
compare with MuJoCo's own Jacobian of the hand body (`mj_jacBody`) and with finite differences.
""",
    r"""
def jacobian_dh(dh, q):
    frames, T_flange = fk_dh(dh, q)                  # your M1.1
    # YOUR CODE HERE: return the 6 x n Jacobian
    raise NotImplementedError
""",
    r"""
def _tests(fn):
    builds_on("M1.1", globals().get("fk_dh"), fn)                # your fk_dh first: this step stands on it
    model, data = load_panda()
    q = np.array([0.3, -0.5, 0.8, -1.9, 0.4, 1.6, -0.6])
    got = fn(PANDA_DH, q)
    assert got is not None, "return the 6 x 7 Jacobian"
    got = np.asarray(got, dtype=float)
    assert got.shape == (6, 7), f"six rows (v, then omega) and one column per joint: (6, 7); got {got.shape}"
    data.qpos[:7] = q
    mujoco.mj_forward(model, data)
    jv, jw = np.zeros((3, model.nv)), np.zeros((3, model.nv))
    mujoco.mj_jacBody(model, data, jv, jw, model.body("hand").id)
    want = np.vstack([jv, jw])[:, :7]
    frames, T = fk_dh(PANDA_DH, q)
    previous_z = np.column_stack([np.array([0.0, 0.0, 1.0])] + [F[:3, 2] for F in frames[:-1]])
    if np.allclose(got[3:], previous_z, atol=1e-6):
        raise AssertionError("each joint turns about the z axis of the frame before it: that is the standard DH "
                             "convention. In the modified convention joint i turns about the z axis of its own frame i")
    if np.allclose(got[:3], -want[:3], atol=1e-6):
        raise AssertionError("the linear rows have the wrong sign: axis x lever arm, with the lever arm from the joint "
                             "to the flange (z x (p_flange - p_i))")
    last = np.vstack([np.column_stack([np.cross(F[:3, 2], frames[-1][:3, 3] - F[:3, 3]) for F in frames]),
                      np.column_stack([F[:3, 2] for F in frames])])
    if np.allclose(got, last, atol=1e-6):
        raise AssertionError("that is the Jacobian of joint 7's frame; the task asks for the flange, 0.107 m further")
    assert np.allclose(got[3:], want[3:], atol=1e-6), "the angular rows differ from MuJoCo's"
    assert np.allclose(got, want, atol=1e-6), (
        f"the linear rows differ from MuJoCo's by up to {np.abs(got - want)[:3].max():.1e}")
    rng = np.random.default_rng(0)
    for _ in range(3):
        q = rng.uniform(model.jnt_range[:7, 0], model.jnt_range[:7, 1])
        J = np.asarray(fn(PANDA_DH, q), dtype=float)
        J_position = numeric_jacobian(lambda x: fk_dh(PANDA_DH, x)[1][:3, 3], q)
        assert np.allclose(J[:3], J_position, atol=1e-6), "the linear rows differ from finite differences"
""",
    [r"""Column $i$ is the flange's velocity when joint $i$ alone turns at 1 rad/s (4.5): the axis, and the axis crossed
with the lever arm from a point on the axis to the flange. Your `fk_dh` gives you each joint's frame; which of its
axes is the joint's axis here?""",
     r"""In this convention joint $i$ turns about the z axis of frame $i$, `frames[i][:3, 2]`, which passes through the
origin of frame $i$, `frames[i][:3, 3]`. (The standard DH convention would use frame $i-1$; that is the classic
mix-up.) The flange's origin is `T_flange[:3, 3]`.""",
     r"""For each `i`: `z = frames[i][:3, 2]`; `J[:3, i] = np.cross(z, T_flange[:3, 3] - frames[i][:3, 3])`;
`J[3:, i] = z`."""],
    r"""
def jacobian_dh(dh, q):
    frames, T_flange = fk_dh(dh, q)                  # your M1.1
    J = np.zeros((6, len(frames)))
    for i, F in enumerate(frames):
        z = F[:3, 2]                                 # modified DH: joint i turns about the z axis of its own frame i
        J[:3, i] = np.cross(z, T_flange[:3, 3] - F[:3, 3])    # axis x lever arm, from the joint to the flange
        J[3:, i] = z
    return J
""", "jacobian_dh")

CELLS += practice_cells("M1.3", "Reach, or say why not", 4, "implement",
    r"""
A list of target poses for the flange arrives from a planner. Write `reach_report(dh, targets, lower, upper,
q_start, restarts=10, seed=0)`, which tries each one and reports, for every target, **one of four statuses**,
decided in this order:

1. `"out of reach"`: the flange is farther from the **shoulder** than any configuration can put it. The shoulder
   $S$ is where the axes of joints 1 and 2 meet, the origin of frames 1 and 2: `(0, 0, 0.333)`.
2. `"wrong orientation"`: the flange is close enough, but not with that orientation: the **wrist** $W$, where the
   axes of joints 5 and 6 meet (the origin of frames 5 and 6), would have to be farther from $S$ than it can be.
3. `"reached"`: damped least squares, as `ik_dls` does it (λ = 0.05, the error limited to 0.2 per step, at most
   200 iterations, joint limits by clipping, `pose_error` for the error), brings the pose error below 1e-4, from
   `q_start` or from one of up to `restarts` random starts, drawn with `np.random.default_rng(seed)` uniformly from
   the middle 80 % of each joint's range.
4. `"not found"`: none of these.

Two facts you can read off the table with the moving-axes reading of 2.2 (rows 3 to 5 are slides along
perpendicular axes): from $S$ to the origin of frame 4 is a fixed $\sqrt{0.316^2 + 0.0825^2} = 0.3266$ m, and
from there to $W$ a fixed $\sqrt{0.384^2 + 0.0825^2} = 0.3928$ m. And beyond the wrist, $F = W + 0.088\,x_6 + 0.107\,z_7$, where $z_7$ is the flange's z axis and $x_6$, which
joint 7 turns, can be any direction perpendicular to $z_7$.

* **Receives** the table, a list of 4×4 target poses, the joint limits, a start and the restart settings.
* **Returns** a list with one `(status, q)` per target: `q` the joint angles (within the limits) for
  `"reached"`, `None` otherwise.

Use your `fk_dh` and `jacobian_dh`.
""",
    r"""
def reach_report(dh, targets, lower, upper, q_start, restarts=10, seed=0):
    # YOUR CODE HERE: return [(status, q or None) for every target]
    raise NotImplementedError
""",
    r"""
def _tests(fn):
    builds_on("M1.1", globals().get("fk_dh"), fn)                # your fk_dh and jacobian_dh first
    builds_on("M1.2", globals().get("jacobian_dh"), fn)
    model, data = load_panda()
    lower, upper = model.jnt_range[:7, 0].copy(), model.jnt_range[:7, 1].copy()
    shoulder = np.array([0.0, 0.0, 0.333])
    configurations = [[0.507, 0.98, 1.118, -2.148, -0.811, 2.853, -2.007], [1.303, 0.733, -0.13, -1.985, -0.899, 1.221, -0.223],
                      [0.018, 0.132, 2.01, -0.956, 0.496, 3.158, -1.155], [-1.378, 0.278, -1.85, -2.547, 0.06, 1.778, 1.692],
                      [-1.214, -0.322, -2.013, -0.877, -1.402, 1.254, 1.543], [0.04, 0.857, 0.567, -1.063, -1.657, 1.976, 0.032],
                      [1.506, -0.342, 0.398, -2.497, -0.456, 1.4, -1.419], [-1.416, -0.147, -1.056, -1.776, -1.636, 3.102, -1.156]]
    reachable = [fk_dh(PANDA_DH, np.array(c))[1] for c in configurations]   # poses the arm can certainly take

    def radial(distance, azimuth, elevation, pointing):            # a flange pose `distance` from S along a direction
        u = np.array([np.cos(elevation) * np.cos(azimuth), np.cos(elevation) * np.sin(azimuth), np.sin(elevation)])
        z = pointing * u                                             # the flange's z axis: outwards (+1) or inwards (-1)
        x = np.cross(z, [0.0, 0.0, 1.0]); x /= np.linalg.norm(x)
        return make_T(np.column_stack([x, np.cross(z, x), z]), shoulder + distance * u)

    far = [radial(0.90, 0.3, 0.2, 1), radial(1.10, 2.5, -0.4, -1)]
    twisted = [radial(0.80, -0.7, 0.3, -1), radial(0.78, 2.0, -0.2, -1)]        # within reach, pointing back at S
    targets = reachable[:3] + far[:1] + twisted[:1] + reachable[3:] + far[1:] + twisted[1:]
    kinds = ["reached"] * 3 + ["out of reach", "wrong orientation"] + ["reached"] * 5 + ["out of reach", "wrong orientation"]
    result = fn(PANDA_DH, [T.copy() for T in targets], lower, upper, PANDA_HOME.copy())
    assert result is not None and len(result) == len(targets), f"return one (status, q) per target ({len(targets)})"
    statuses = [r[0] for r in result]
    allowed = {"reached", "out of reach", "wrong orientation", "not found"}
    assert set(statuses) <= allowed, f"statuses must be among {sorted(allowed)}; got {sorted(set(statuses) - allowed)}"
    for k, ((status, q), want, T) in enumerate(zip(result, kinds, targets)):
        d = np.linalg.norm(T[:3, 3] - shoulder)
        if want == "out of reach":
            assert status == want, (f"target {k}: the flange {d:.2f} m from the shoulder is farther than the stretched "
                                    f"arm reaches, 0.3266 + 0.3928 + the wrist-to-flange distance; got {status!r}")
        elif want == "wrong orientation":
            assert status != "reached", f"target {k} cannot be reached, yet it is reported reached"
            assert status == want, (f"target {k}: the flange is {d:.2f} m from the shoulder, within reach, but its z axis "
                                    f"points straight back at the shoulder, which puts every possible wrist behind the "
                                    f"flange, more than 0.7194 m from the shoulder; got {status!r}")
        else:
            if status == "wrong orientation":
                raise AssertionError(f"target {k} is reachable (it is the flange of a configuration within the limits), "
                                     "but was reported 'wrong orientation'. The wrist is not on the flange's z axis: "
                                     "joint 7 carries it round a circle of radius 0.088 m centred 0.107 m behind the "
                                     "flange, and the wrist only needs one point of that circle within 0.7194 m of S")
            if status == "out of reach":
                raise AssertionError(f"target {k} is reachable but was reported 'out of reach': the bound is too tight")
            assert status == "reached", (
                f"target {k} is reachable but was reported {status!r}" + (" (it is one that damped least squares misses "
                "from PANDA_HOME: try the random restarts)" if k in (2, 8) else ""))
            q = np.asarray(q, dtype=float)
            assert q.shape == (7,) and np.all(q >= lower - 1e-12) and np.all(q <= upper + 1e-12), (
                f"target {k}: the joint angles of a reached target must lie within the limits")
            err = np.linalg.norm(pose_error(fk_dh(PANDA_DH, q)[1], T))
            assert err < 1e-4, f"target {k} is reported reached, but the flange is off by {err:.1e}"
    for status, q in result:
        assert (q is None) == (status != "reached"), "give q for a reached target and None for the others"
""",
    [r"""The first two statuses are geometry, no IK needed. The flange is at most (S to the origin of frame 4) +
(frame 4 to W) + (W to F) from S, by the triangle inequality. For the orientation: given the flange's pose, where
can the wrist be? Then the closest of those points to S must be within 0.3266 + 0.3928 m of it.""",
     r"""$|W - F| = \sqrt{0.088^2 + 0.107^2}$, so "out of reach" is $|F - S| > 0.3266 + 0.3928 + 0.1385$. The possible
wrists form a circle of radius 0.088 m around $C = F - 0.107\,z_7$, in the plane perpendicular to $z_7$. With
$v = S - C$, $h = v \cdot z_7$ and $\rho = |v - h\,z_7|$, the circle's closest point to $S$ is
$\sqrt{h^2 + (\rho - 0.088)^2}$ away.""",
     r"""For "reached", a helper `solve(T, q0)` with the loop of `ik_dls` on `fk_dh`/`jacobian_dh` returns `(q, ok)`.
Try `q_start`, then `rng = np.random.default_rng(seed)` and up to `restarts` starts
`mid + 0.8 * rng.uniform(-half, half)` with `mid, half = (upper + lower) / 2, (upper - lower) / 2`. Draw the
restarts from one generator for the whole list."""],
    r"""
def reach_report(dh, targets, lower, upper, q_start, restarts=10, seed=0):
    lower, upper = np.asarray(lower, dtype=float), np.asarray(upper, dtype=float)
    S = np.array([0.0, 0.0, 0.333])                                # where joints 1 and 2 meet
    r_sw = np.hypot(0.316, 0.0825) + np.hypot(0.384, 0.0825)       # shoulder -> frame 4 -> wrist, at most in a line
    r_wf = np.hypot(0.088, 0.107)                                  # wrist -> flange: fixed
    restart_rng = np.random.default_rng(seed)                     # one generator for the whole list of targets
    mid, half = (upper + lower) / 2, (upper - lower) / 2

    def solve(T_target, q0, damping=0.05, max_error=0.2, iters=200, tol=1e-4):
        q = np.clip(np.asarray(q0, dtype=float), lower, upper)
        for _ in range(iters + 1):
            e = pose_error(fk_dh(dh, q)[1], T_target)
            error = np.linalg.norm(e)
            if error < tol:
                return q, True
            e = e * min(1.0, max_error / error)
            J = jacobian_dh(dh, q)
            q = np.clip(q + J.T @ np.linalg.solve(J @ J.T + damping**2 * np.eye(6), e), lower, upper)
        return q, False

    report = []
    for T in targets:
        F, z = T[:3, 3], T[:3, 2]
        if np.linalg.norm(F - S) > r_sw + r_wf:
            report.append(("out of reach", None)); continue
        # the wrists that fit this pose: a circle of radius 0.088 round C, in the plane perpendicular to z
        v = S - (F - 0.107 * z)
        h = v @ z
        if np.hypot(h, np.linalg.norm(v - h * z) - 0.088) > r_sw:
            report.append(("wrong orientation", None)); continue
        q, ok = solve(T, q_start)
        for _ in range(restarts if not ok else 0):
            q, ok = solve(T, mid + 0.8 * restart_rng.uniform(-half, half))   # a local method: start again elsewhere
            if ok:
                break
        report.append(("reached", q) if ok else ("not found", None))
    return report
""", "reach_report")

# ------------------------------------------------------------------------------------------------------ M2
CELLS.append(md(r"""
## M2 · Reaching round obstacles

A planar arm with **three** links, 0.5, 0.4 and 0.3 m, works among round obstacles. Its configuration space is
three angles: a cube whose opposite faces are glued together, a three-dimensional torus (1.3 had the square of two
angles). The hand must reach into a gap between two discs, pointing up, from a start on the other side of a third
disc, and the straight line in joint angles from the start to the goal runs through an obstacle. The project:
build the configuration-space obstacle on a grid, find a shortest path through the free cells, and turn it into
a joint-space path that the tests check, densely, against the true discs.

Grid conventions for all three steps: `n` cells per joint, cell `k` centred on the angle
`-np.pi + (k + 0.5) * 2 * np.pi / n`; `blocked[i, j, k]` describes $q_1$ = angle `i`, $q_2$ = angle `j`, $q_3$ = angle
`k` (axis 0 is $q_1$, unlike the image of 1.3); a disc is `((x, y), radius)`.
"""))

CELLS += practice_cells("M2.1", "Configuration space in three dimensions", 4, "extend",
    r"""
Write `cspace_grid_3link(lengths, discs, n, margin)`, the configuration-space obstacle of a 3-link arm on an
n × n × n grid, as 1.3 built it for two links, with three changes: three links, several discs, and a **safety
margin**: a cell is blocked when the arm at the cell's centre comes within `radius + margin` of a disc's centre.
The margin pays for what the grid does not see between two cell centres (M2.3 relies on it).

* **Receives** `lengths` (3), `discs` (a list of `((x, y), radius)`), `n`, `margin` (m).
* **Returns** an `(n, n, n)` boolean array.

It has to be fast: n = 48 is 110,592 arms, so work on whole arrays (as 1.3's grid did) rather than one
configuration at a time; the tests allow 3 seconds.
""",
    r"""
def cspace_grid_3link(lengths, discs, n, margin):
    angles = -np.pi + (np.arange(n) + 0.5) * 2 * np.pi / n        # the cell centres, for every joint
    # YOUR CODE HERE: return an (n, n, n) array of booleans
    raise NotImplementedError
""",
    r"""
def _tests(fn):
    import time
    L = np.array([0.5, 0.4, 0.3])
    discs = [((-0.28, 0.78), 0.08), ((0.28, 0.78), 0.08), ((0.62, 0.25), 0.1)]
    n = 48
    t0 = time.perf_counter()
    blocked = fn(L, discs, n, 0.08)
    seconds = time.perf_counter() - t0
    assert blocked is not None, "return the (n, n, n) array of booleans"
    blocked = np.asarray(blocked)
    assert blocked.shape == (n, n, n) and blocked.dtype == bool, f"return an (n, n, n) boolean array; got {blocked.shape}, {blocked.dtype}"
    assert seconds < 3.0, f"n = 48 took {seconds:.1f} s: work on whole arrays of configurations at once"
    angles = -np.pi + (np.arange(n) + 0.5) * 2 * np.pi / n
    no_margin = np.asarray(fn(L, discs, n, 0.0))
    assert no_margin.sum() < blocked.sum(), (
        "the margin is ignored: margin 0 and margin 0.08 block the same cells. A cell is blocked when the arm comes "
        "within radius + margin of a disc's centre")

    def clearance(q, discs):                                      # sampled densely along the links: a different method
        P = fk_planar(q, L)
        dense = np.concatenate([np.linspace(P[i], P[i + 1], 300) for i in range(3)])
        return min(np.linalg.norm(dense - np.array(c), axis=1).min() - r for c, r in discs)

    rng = np.random.default_rng(0)
    cells = rng.integers(0, n, (400, 3))
    wrong = {"swapped": 0, "edges": 0, "absolute": 0}
    edges = -np.pi + np.arange(n) * 2 * np.pi / n
    errors = []
    for i, j, k in cells:
        q = np.array([angles[i], angles[j], angles[k]])
        c = clearance(q, discs)
        if abs(c - 0.08) < 0.003 or abs(c) < 0.003:
            continue                                              # too close to call by sampling
        if blocked[i, j, k] != (c <= 0.08):
            errors.append((int(i), int(j), int(k)))
            wrong["swapped"] += blocked[j, i, k] == (c <= 0.08)
            wrong["edges"] += (clearance(np.array([edges[i], edges[j], edges[k]]), discs) <= 0.08) == blocked[i, j, k]
            wrong["absolute"] += (clearance(np.r_[q[0], np.diff(q)], discs) <= 0.08) == blocked[i, j, k]
    if errors and wrong["swapped"] == len(errors):
        raise AssertionError("axes 0 and 1 are swapped: blocked[i, j, k] is q1 = angle i, q2 = angle j. "
                             "np.meshgrid needs indexing='ij' for that")
    if errors and wrong["edges"] == len(errors):
        raise AssertionError("the grid uses the cells' edges, -pi + k * 2pi / n; use their centres, -pi + (k + 0.5) * 2pi / n")
    if errors and wrong["absolute"] == len(errors):
        raise AssertionError("the joint angles were used as the links' directions: each is measured from the previous "
                             "link, so the directions are q1, q1 + q2 and q1 + q2 + q3 (3.1)")
    assert not errors, (f"{len(errors)} of {len(cells)} sampled cells are wrong, for example cell {errors[0]}. "
                        "Each link is a segment from one joint to the next, and every disc counts")
    one = np.asarray(fn(L, discs[:1], 16, 0.0))
    assert one.shape == (16, 16, 16) and one.sum() < np.asarray(fn(L, discs, 16, 0.0)).sum(), "every disc must count"
""",
    [r"""1.3's `cspace_obstacle` did this for two links and one disc with `np.meshgrid` and arithmetic on whole arrays.
Build the four points of every arm (base, two joints, hand) as arrays of shape (n, n, n, 2), then test each of the
three links against each disc, all cells at once.""",
     r"""`q1, q2, q3 = np.meshgrid(angles, angles, angles, indexing="ij")`. The links point along q1, q1 + q2 and
q1 + q2 + q3. For a segment from `a` to `b` (arrays (n, n, n, 2)) and a centre `c`: `s = ((c - a) * (b - a)).sum(-1) /
((b - a) * (b - a)).sum(-1)`, clipped to [0, 1], and the distance is the norm of `a + s[..., None] * (b - a) - c` over
the last axis.""",
     r"""Start with `blocked = np.zeros(q1.shape, dtype=bool)` and for every disc and every link do
`blocked |= distance <= radius + margin`."""],
    r"""
def cspace_grid_3link(lengths, discs, n, margin):
    angles = -np.pi + (np.arange(n) + 0.5) * 2 * np.pi / n        # the cell centres, for every joint
    q1, q2, q3 = np.meshgrid(angles, angles, angles, indexing="ij")
    points = [np.zeros(q1.shape + (2,))]                           # base, joint 2, joint 3, hand: (n, n, n, 2) each
    for length, heading in zip(lengths, (q1, q1 + q2, q1 + q2 + q3)):   # the links' directions add up
        points.append(points[-1] + length * np.stack([np.cos(heading), np.sin(heading)], axis=-1))
    blocked = np.zeros(q1.shape, dtype=bool)
    for center, radius in discs:
        c = np.asarray(center, dtype=float)
        for a, b in zip(points[:-1], points[1:]):                  # every link against every disc, all cells at once
            ab = b - a
            s = np.clip(((c - a) * ab).sum(-1) / (ab * ab).sum(-1), 0.0, 1.0)
            blocked |= np.linalg.norm(a + s[..., None] * ab - c, axis=-1) <= radius + margin
    return blocked
""", "cspace_grid_3link")

CELLS += practice_cells("M2.2", "A shortest path on a 3-D torus", 4, "implement",
    r"""
Write `torus_path(blocked, start, goal)`: a **shortest** path of free cells from `start` to `goal`, moving one
cell at a time along one axis (six neighbours, the faces of a cube), with every axis wrapping round as on the torus
of P1.6.

* **Receives** an `(n1, n2, n3)` boolean grid, and two cells, each three integers.
* **Returns** the list of cells from `start` to `goal`, both included, each a tuple of three ints, with the fewest
  steps; or `None` if the goal cannot be reached (or either end is blocked).

Breadth-first search finds a shortest path in a grid where every step costs the same; Part 10 does better.
""",
    r"""
def torus_path(blocked, start, goal):
    blocked = np.asarray(blocked, dtype=bool)
    # YOUR CODE HERE: return a list of (i, j, k) tuples, or None
    raise NotImplementedError
""",
    r"""
def _tests(fn):
    def check_path(path, blocked, start, goal):
        assert path is not None, f"a path from {start} to {goal} exists"
        path = [tuple(int(v) for v in c) for c in path]
        if path and path[0] == tuple(goal) and path[-1] == tuple(start) and start != goal:
            raise AssertionError("the path runs from the goal to the start: return it from start to goal")
        assert path[0] == tuple(start) and path[-1] == tuple(goal), "the path must start at start and end at goal"
        for a, b in zip(path, path[1:]):
            steps = [min((x - y) % n, (y - x) % n) for x, y, n in zip(a, b, blocked.shape)]
            assert sorted(steps) == [0, 0, 1], (
                f"{a} -> {b} is not a step to one of the six neighbours: one axis changes by one cell (wrapping round), "
                "the other two stay. No diagonal moves")
            assert not blocked[b], f"the path goes through the blocked cell {b}"
        return path

    empty = np.zeros((6, 6, 6), dtype=bool)
    path = fn(empty, (0, 0, 0), (5, 0, 0))
    path = check_path(path, empty, (0, 0, 0), (5, 0, 0))
    assert len(path) != 6, "from (0, 0, 0) to (5, 0, 0) on a 6-cell axis is one step across the edge: wrap every axis"
    assert len(path) == 2, f"from (0, 0, 0) to (5, 0, 0) is one step on the torus; your path has {len(path) - 1}"
    path = check_path(fn(empty, (0, 0, 0), (3, 3, 3)), empty, (0, 0, 0), (3, 3, 3))
    assert len(path) == 10, f"from (0, 0, 0) to (3, 3, 3) on an empty 6 x 6 x 6 torus takes 9 steps; yours takes {len(path) - 1}"
    assert [tuple(int(v) for v in c) for c in fn(empty, (2, 3, 4), (2, 3, 4))] == [(2, 3, 4)], "from a cell to itself: [start]"
    walls = np.zeros((8, 8, 8), dtype=bool)
    walls[3] = True; walls[3, 0, 0] = False                         # a wall with one hole ...
    walls[6] = True                                                # ... and a wall without, so no way round
    path = check_path(fn(walls, (1, 4, 4), (5, 4, 4)), walls, (1, 4, 4), (5, 4, 4))
    assert (3, 0, 0) in path, "the only way from (1, 4, 4) to (5, 4, 4) is through the hole at (3, 0, 0)"
    assert len(path) == 21, (f"the shortest way through the hole takes 20 steps; yours takes {len(path) - 1}. A "
                             "breadth-first search (a queue, collections.deque) finds a shortest path; a depth-first one does not")
    boxed = np.zeros((8, 8, 8), dtype=bool)
    boxed[1:4, 1:4, 1:4] = True; boxed[2, 2, 2] = False            # a free cell sealed inside a blocked box
    assert fn(boxed, (2, 2, 2), (6, 6, 6)) is None, "a start sealed in a box has no path: return None"
    assert fn(boxed, (6, 6, 6), (1, 1, 1)) is None, "a blocked goal: return None"
    rng = np.random.default_rng(3)
    maze = rng.random((10, 10, 10)) < 0.3
    maze[0, 0, 0] = maze[5, 5, 5] = False
    path = fn(maze, (0, 0, 0), (5, 5, 5))
    if path is not None:
        check_path(path, maze, (0, 0, 0), (5, 5, 5))
        assert len(path) == 16, f"in this random maze the shortest path takes 15 steps; yours takes {len(path) - 1}"
    else:
        raise AssertionError("in the random maze of the tests a path from (0, 0, 0) to (5, 5, 5) exists")
""",
    [r"""Breadth-first search: keep a queue of cells to visit, and for every cell you reach remember the cell you came
from. When the goal comes off the queue, walk those parents back to the start. The neighbours wrap as in P1.6, on
three axes now.""",
     r"""`parent = {start: None}`, `queue = deque([start])`. Pop from the left; for each of the six neighbours (one axis
± 1, taken modulo that axis's size) that is free and not in `parent`, set its parent and append it. A cell enters
`parent` once, the first time it is seen, which is what makes the path shortest.""",
     r"""When you pop the goal: `path = []`; `while c is not None: path.append(c); c = parent[c]`; return
`path[::-1]`. If the queue runs empty first, return `None`; check first that neither end is blocked."""],
    r"""
def torus_path(blocked, start, goal):
    blocked = np.asarray(blocked, dtype=bool)
    start, goal = tuple(int(v) for v in start), tuple(int(v) for v in goal)
    if blocked[start] or blocked[goal]:
        return None
    parent, queue = {start: None}, deque([start])
    while queue:
        cell = queue.popleft()                       # first in, first out: cells come off in order of distance
        if cell == goal:
            path = []
            while cell is not None:                  # walk the parents back to the start
                path.append(cell)
                cell = parent[cell]
            return path[::-1]
        for axis in range(3):
            for step in (-1, 1):
                nb = list(cell)
                nb[axis] = (nb[axis] + step) % blocked.shape[axis]      # every axis wraps: the torus
                nb = tuple(nb)
                if nb not in parent and not blocked[nb]:
                    parent[nb] = cell
                    queue.append(nb)
    return None
""", "torus_path")

CELLS += practice_cells("M2.3", "From a target to a joint path", 4, "implement",
    r"""
Put it together. Write `reach_around(target, phi, lengths, discs, q_start, n=48, margin=0.08)`, which returns a
collision-free path in joint angles that takes the arm from `q_start` to a configuration with its hand on
`target`, pointing along `phi` (the direction of the last link, as in P4.1).

1. **Goals**: both closed-form answers (the wrist at `target - l3 (cos phi, sin phi)`, then `ik_planar_2link` with
   `elbow = ±1`, then $q_3 = \varphi - q_1 - q_2$).
2. **Plan**: the grid of M2.1, and the path of M2.2 from the cell of `q_start` to the cell of each goal; keep the
   **shorter** path. The cell of an angle is `int((wrap_angle(a) + pi) / (2 pi) * n)`.
3. **Return** an `(m, 3)` array: `q_start`, then the centre of every cell of the path (both ends included), then the
   exact goal configuration, with the angles **unwrapped** so that consecutive rows differ by small steps (P1.1:
   add up the wrapped differences). `None` if no goal can be reached.

The tests interpolate between consecutive rows twenty times and check every configuration against the true discs,
without the margin.
""",
    r"""
def reach_around(target, phi, lengths, discs, q_start, n=48, margin=0.08):
    target, lengths, q_start = (np.asarray(v, dtype=float) for v in (target, lengths, q_start))
    angles = -np.pi + (np.arange(n) + 0.5) * 2 * np.pi / n
    # YOUR CODE HERE: use cspace_grid_3link (M2.1) and torus_path (M2.2)
    raise NotImplementedError
""",
    r"""
def _tests(fn):
    builds_on("M2.1", globals().get("cspace_grid_3link"), fn)    # your grid and your search first
    builds_on("M2.2", globals().get("torus_path"), fn)
    L = np.array([0.5, 0.4, 0.3])
    discs = [((-0.28, 0.78), 0.08), ((0.28, 0.78), 0.08), ((0.62, 0.25), 0.1)]
    q_start, target, phi, n = np.array([-0.5, 0.5, 0.4]), np.array([0.0, 0.85]), np.pi / 2, 48

    def touches(q):
        P = fk_planar(q, L)
        for center, radius in discs:
            c = np.asarray(center)
            for a, b in zip(P[:-1], P[1:]):
                s = np.clip((c - a) @ (b - a) / ((b - a) @ (b - a)), 0, 1)
                if np.linalg.norm(a + s * (b - a) - c) <= radius:
                    return True
        return False

    path = fn(target, phi, L, discs, q_start)
    assert path is not None, "a collision-free path to the target exists: return it"
    path = np.asarray(path, dtype=float)
    assert path.ndim == 2 and path.shape[1] == 3, f"return an (m, 3) array of configurations; got shape {path.shape}"
    assert np.allclose(path[0], q_start), "the path starts at q_start"
    tip, direction = fk_planar(path[-1], L)[-1], np.sum(path[-1])
    assert np.allclose(tip, target, atol=1e-9), f"the path ends with the hand at {tip.round(3)}, not on the target {target}"
    assert np.isclose(wrap_angle(direction - phi), 0, atol=1e-9), "the path ends with the hand pointing along phi"
    step = np.abs(np.diff(path, axis=0)).max()
    assert step < 2 * np.pi / n + 1e-9, (
        f"two consecutive rows differ by {np.rad2deg(step):.0f}° in one joint: unwrap the angles (add up the wrapped "
        "differences), so that every step is at most one cell")
    for k, (a, b) in enumerate(zip(path[:-1], path[1:])):
        for s in np.linspace(0, 1, 21):
            q = (1 - s) * a + s * b
            assert not touches(q), (f"between rows {k} and {k + 1} the arm touches a disc: are the cell centres right, "
                                    "and is the grid built with the margin?")
    assert len(path) >= 59, (f"your path has {len(path)} rows, fewer than the shortest plan on the grid of M2.1 with "
                             "its margin (57 cells, plus q_start and the goal): was the grid built without the margin? "
                             "Without it a plan can pass closer to a disc than the grid sees between cell centres")
    assert len(path) == 59, (f"the shorter of the two plans visits 57 cells, so the path has 57 + 2 rows; yours has "
                             f"{len(path)}. Plan to both goals and keep the shorter")
    assert fn(target, phi, L, discs + [((0.0, 0.85), 0.05)], q_start) is None, (
        "with a disc on the target itself no goal is free: return None")
""",
    [r"""Three pieces you have: the closed-form goals of P4.1 (and `ik_planar_2link`), the grid of M2.1 and the
search of M2.2. Write the conversions between them: a configuration to its cell, and a list of cells back to
angles.""",
     r"""Goals: for `elbow in (1, -1)`, `q12 = ik_planar_2link(wrist, lengths[:2], elbow)`, skip `None`, goal =
`wrap_angle([q12[0], q12[1], phi - q12.sum()])`. Plan to each goal's cell with `torus_path` and keep the shorter
non-`None` path. The rows are then `[q_start] + [angles[list(c)] for c in path] + [goal]`.""",
     r"""Unwrapping: `out = [rows[0]]`; for every next row `r`, `out.append(out[-1] + wrap_angle(r - out[-1]))`;
`return np.array(out)`. The last row still has its hand on the target: a full turn of a joint changes nothing."""],
    r"""
def reach_around(target, phi, lengths, discs, q_start, n=48, margin=0.08):
    target, lengths, q_start = (np.asarray(v, dtype=float) for v in (target, lengths, q_start))
    angles = -np.pi + (np.arange(n) + 0.5) * 2 * np.pi / n
    cell = lambda q: tuple(int(v) for v in (wrap_angle(q) + np.pi) / (2 * np.pi) * n)
    blocked = cspace_grid_3link(lengths, discs, n, margin)              # M2.1
    wrist = target - lengths[2] * np.array([np.cos(phi), np.sin(phi)])
    best = None
    for elbow in (1, -1):                                               # both closed-form goals (P4.1)
        q12 = ik_planar_2link(wrist, lengths[:2], elbow)
        if q12 is None:
            continue
        goal = wrap_angle(np.array([q12[0], q12[1], phi - q12.sum()]))
        cells = torus_path(blocked, cell(q_start), cell(goal))          # M2.2
        if cells is not None and (best is None or len(cells) < len(best[0])):
            best = (cells, goal)
    if best is None:
        return None
    cells, goal = best
    rows = [q_start] + [angles[list(c)] for c in cells] + [goal]
    out = [rows[0]]
    for r in rows[1:]:
        out.append(out[-1] + wrap_angle(r - out[-1]))                   # unwrapped: every step is the short one (P1.1)
    return np.array(out)
""", "reach_around")
