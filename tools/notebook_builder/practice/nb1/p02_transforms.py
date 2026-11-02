"""Practice · Part 2 · Rotations and rigid transforms: six tasks, from checking a rotation to a transform tree."""
from common import md, code, practice_cells

PART = 2
CELLS = []

CELLS.append(md(r"""
---
# Part 2 · Rotations and rigid transforms

**What Part 2 taught** (`01_geometry.ipynb`, Part 2): a rotation matrix has orthonormal columns and determinant
+1, and its columns are where the axes land. A product of rotations reads right to left about fixed axes, or left
to right about the moving body's axes. A rotation vector $w$ (axis × angle) becomes a matrix with `exp_so3` and
comes back with `log_so3`; roll-pitch-yaw angles lock at a pitch of ±90°, where the map $E$ from angle rates to
angular velocity loses rank; quaternions `[w, x, y, z]` compose with `quat_mul`, and $q$ and $-q$ are the same
rotation. A rigid transform $T_{ab}$ is the pose of frame $b$ in frame $a$; `T_a_c = T_a_b @ T_b_c`, and the
inverse is `inv_T`.

Notation, as in the main notebook: `R_a_b` and `T_a_b` are the orientation and the pose of frame $b$ seen from
frame $a$; $p_a$ is a point in frame $a$'s coordinates. All frames are right-handed.
"""))

CELLS.append(code(r"""
from r101.geometry import (rot2, rotx, roty, rotz, skew, exp_so3, log_so3, rpy_to_R, R_to_rpy, quat_from_R,
                           R_from_quat, quat_mul, slerp, make_T, inv_T, transform_points)       # Part 2's tools
"""))

# ------------------------------------------------------------------------------------------------------ P2.1
CELLS += practice_cells("P2.1", "Is it a rotation?", 1, "implement",
    r"""
Matrices that claim to be rotations arrive from files, from other people's code and from long chains of
floating-point products. Write `is_rotation(M, tol=1e-6)`, which says whether `M` is a 3-D rotation matrix.

* **Receives** `M`, anything array-like, and a tolerance `tol`.
* **Returns** `True` if `M` is 3×3 and both properties of a rotation hold to within `tol` (entry by entry),
  `False` otherwise, including for arrays of the wrong shape. It never raises.
""",
    r"""
def is_rotation(M, tol=1e-6):
    M = np.asarray(M, dtype=float)
    # YOUR CODE HERE: return True or False
    raise NotImplementedError
""",
    r"""
def _tests(fn):
    R = exp_so3([0.4, -1.1, 0.7])
    got = fn(R)
    assert got is not None, "return True or False"
    assert isinstance(got, (bool, np.bool_)), f"return True or False, got {type(got).__name__}"
    assert got, "a rotation built by exp_so3 was rejected"
    assert fn(np.eye(3)) and fn(rotx(2.0) @ rotz(-0.3)), "the identity and a product of rotations are rotations"
    noisy = R + 1e-9 * np.random.default_rng(0).normal(size=(3, 3))
    assert fn(noisy), ("a rotation with rounding errors of 1e-9 was rejected: floating-point products are never exact, "
                       "compare with the tolerance (np.allclose(..., atol=tol))")
    mirror = R @ np.diag([1.0, 1.0, -1.0])
    assert not fn(mirror), ("a mirror image (one axis flipped) was accepted: its columns are perpendicular unit "
                            "vectors, but its determinant is -1 (2.1)")
    assert not fn(-R), "-R was accepted: for a 3x3 matrix its determinant is -1, a mirror image"
    shear = np.array([[1.0, 0.3, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    assert not fn(shear), ("a shear with determinant 1 was accepted: a determinant of 1 alone does not make a "
                           "rotation, the columns must also be perpendicular unit vectors (R.T @ R = I)")
    assert not fn(1.01 * R), "a rotation scaled by 1.01 was accepted: its columns are not unit vectors"
    leaning = np.array([[1.0, 0.6, 0.0], [0.0, 0.8, 0.0], [0.0, 0.0, 1.0]])
    assert not fn(leaning), ("columns of length 1 that are not perpendicular were accepted: unit columns are not "
                             "enough, check R.T @ R = I")
    assert not fn(R + 1e-3), "a matrix 1e-3 away from a rotation was accepted with tol = 1e-6"
    assert fn(R + 1e-3, tol=1e-2), "with tol = 1e-2 a matrix 1e-3 away from a rotation is close enough"
    for bad in (rot2(0.3), np.eye(4), np.ones(3), [[1, 0, 0], [0, 1, 0]]):
        try:
            answer = fn(bad)
        except Exception as e:
            raise AssertionError(f"an array of shape {np.shape(bad)} must return False, not raise {type(e).__name__}")
        assert answer is False or answer is np.False_, f"an array of shape {np.shape(bad)} is not a 3-D rotation"
""",
    [r"""Section 2.1 named the two properties that make a matrix with perpendicular unit columns a rotation rather
than a mirror image. Check both, and check the shape before anything else.""",
     r"""`M.shape == (3, 3)` first (return `False` otherwise); then `np.allclose(M.T @ M, np.eye(3), atol=tol)`
and `abs(np.linalg.det(M) - 1) <= tol`. Return a plain `bool(...)`."""],
    r"""
def is_rotation(M, tol=1e-6):
    M = np.asarray(M, dtype=float)
    if M.shape != (3, 3):
        return False                                             # not even the right shape: no need to look further
    orthonormal = np.allclose(M.T @ M, np.eye(3), rtol=0, atol=tol)   # perpendicular unit columns
    return bool(orthonormal and abs(np.linalg.det(M) - 1.0) <= tol)   # and det +1: a turn, not a mirror image
""", "is_rotation")

# ------------------------------------------------------------------------------------------------------ P2.2
CELLS += practice_cells("P2.2", "Point the camera", 2, "implement",
    r"""
A simulator, a renderer or a robot needs a camera's orientation from where it is and what it looks at. Write
`look_at(eye, target, up)`, returning `R_world_camera` for a camera at `eye` looking at `target`.

The camera convention of 2.6 and of most vision code: the camera's **z axis points out of the lens** (from `eye`
towards `target`), its **x axis points to the right** of the image, and its **y axis points down** the image.
"Right" and "down" are fixed by `up`, the world's vertical: x is horizontal (perpendicular to `up`) and y has a
negative component along `up`.

* **Receives** `eye`, `target` (3 numbers each, world frame) and `up` (default the world's z axis).
* **Returns** the 3×3 rotation `R_world_camera`: its columns are the camera's x, y and z axes, written in world
  coordinates.
* If the camera looks straight along `up` or straight against it, no "right" exists: raise a `ValueError`.
""",
    r"""
def look_at(eye, target, up=(0.0, 0.0, 1.0)):
    eye, target, up = (np.asarray(v, dtype=float) for v in (eye, target, up))
    # YOUR CODE HERE: return R_world_camera, a 3x3 rotation
    raise NotImplementedError
""",
    r"""
def _tests(fn):
    eye, target = np.array([0.0, 0.0, 1.0]), np.array([1.0, 1.0, 1.0])    # level, looking along (1, 1, 0)
    R = fn(eye, target)
    assert R is not None, "return the 3x3 rotation R_world_camera"
    R = np.asarray(R, dtype=float)
    assert R.shape == (3, 3), f"return a 3x3 matrix, got shape {R.shape}"
    assert not np.any(np.isnan(R)), "the result contains NaN"
    view = (target - eye) / np.linalg.norm(target - eye)
    if np.allclose(R[2], view) and not np.allclose(R[:, 2], view):
        raise AssertionError("the camera's axes are the rows of your matrix: in R_world_camera they are the "
                             "columns (2.2: the columns are where the camera's axes land in world coordinates)")
    assert np.allclose(R.T @ R, np.eye(3), atol=1e-9), (
        "the columns are not perpendicular unit vectors: normalise every axis you build from a cross product")
    assert np.linalg.det(R) > 0, (
        "the frame is left-handed (determinant -1): with x and z right, y = z × x; the other order mirrors it")
    assert not np.allclose(R[:, 2], -view), "z points from the target back to the eye: it must point out of the lens"
    assert np.allclose(R[:, 2], view), f"z must point from eye to target, {view.round(3)}; got {R[:, 2].round(3)}"
    assert abs(R[:, 0] @ [0, 0, 1]) < 1e-9, "x must be horizontal (perpendicular to up)"
    assert not (R[:, 1] @ [0, 0, 1] > 0), (
        "the image is upside down: y points up (and x to the left). Swap the order of one cross product")
    assert np.allclose(R, np.column_stack([[1, -1, 0] / np.sqrt(2), [0, 0, -1], view])), (
        "looking along (1, 1, 0) from (0, 0, 1): x should be (1, -1, 0)/sqrt(2), the right-hand side, and y (0, 0, -1)")
    # Seen from the camera: the target at the centre of the image, a point above it in the upper half (y < 0).
    p = transform_points(inv_T(make_T(R, eye)), np.array([target, target + [0, 0, 0.2], target + [0.1, -0.1, 0]]))
    assert np.allclose(p[0, :2], 0) and p[0, 2] > 0 and p[1, 1] < 0 and p[2, 0] > 0
    rng = np.random.default_rng(0)
    for _ in range(10):
        eye, target, up = rng.normal(size=3), rng.normal(size=3), rng.normal(size=3)
        R = np.asarray(fn(eye, target, up), dtype=float)
        assert np.allclose(np.linalg.norm(R, axis=0), 1, atol=1e-9), (
            f"for a random view the columns have lengths {np.linalg.norm(R, axis=0).round(3)}: the cross product of "
            "two unit vectors has the length of the sine of their angle, so normalise it")
        assert np.allclose(R.T @ R, np.eye(3), atol=1e-9) and np.linalg.det(R) > 0, "not a rotation for a random view"
        assert np.allclose(R[:, 2], (target - eye) / np.linalg.norm(target - eye)), "z does not point at the target"
        assert abs(R[:, 0] @ up) < 1e-9 and R[:, 1] @ up < 0, "x must be perpendicular to up, and y point against it"
    for eye, target in [([0, 0, 2.0], [0, 0, 0.0]), ([0, 0, 0.0], [0, 0, 3.0])]:
        try:
            R = fn(np.array(eye), np.array(target))
        except ValueError:
            continue
        raise AssertionError(f"looking straight along up, from {eye} to {target}, no 'right' exists: raise "
                             f"ValueError instead of returning {np.round(R, 3).tolist()}")
""",
    [r"""Build the matrix from its columns (2.2): you know which way each of the camera's axes must point in world
coordinates, so find the three vectors and stack them as columns.""",
     r"""z is the unit vector from `eye` to `target`. x is perpendicular to both z and `up` (horizontal, across the
view), so it is a cross product of the two, normalised; one of the two orders points right. y then completes a
right-handed frame (x × y = z).""",
     r"""`z = (target - eye) / norm`, `x = np.cross(z, up)`, normalised (raise `ValueError` when its norm is tiny),
`y = np.cross(z, x)`, and `np.column_stack([x, y, z])`. Check with a camera looking along the world's y axis
with z up: its right is the world's +x."""],
    r"""
def look_at(eye, target, up=(0.0, 0.0, 1.0)):
    eye, target, up = (np.asarray(v, dtype=float) for v in (eye, target, up))
    z = (target - eye) / np.linalg.norm(target - eye)            # out of the lens
    x = np.cross(z, up)                                          # horizontal and across the view: the image's right
    if np.linalg.norm(x) < 1e-9:
        raise ValueError("the camera looks along up: there is no 'right'")
    x /= np.linalg.norm(x)
    y = np.cross(z, x)                                           # completes a right-handed frame: down the image
    return np.column_stack([x, y, z])                            # the camera's axes, as columns, in world coordinates
""", "look_at")

# ------------------------------------------------------------------------------------------------------ P2.3
CELLS += practice_cells("P2.3", "Average of noisy orientations", 2, "implement",
    r"""
A tracker reports the orientation of a motionless object fifty times, as unit quaternions `[w, x, y, z]`, each
with a little noise. Like the tracker of quiz 2.3, it sometimes reports $-q$ instead of $q$. Write
`average_quaternion(qs)`, the orientation that best summarises the readings.

* **Receives** `qs`, an `(N, 4)` array of unit quaternions, all describing orientations within a few degrees of
  each other, with arbitrary signs.
* **Returns** a unit quaternion (shape `(4,)`) with $w \ge 0$, within about a degree of the true orientation
  when the readings scatter by a few degrees around it. Flipping the sign of any reading must not change it.

The tests include an object turned by almost 180°, where rotation vectors and the sign of $w$ both misbehave.
""",
    r"""
def average_quaternion(qs):
    qs = np.asarray(qs, dtype=float)
    # YOUR CODE HERE: return a unit quaternion [w, x, y, z] with w >= 0
    raise NotImplementedError
""",
    r"""
def _tests(fn):
    rng = np.random.default_rng(0)

    def readings(R_true, n=50, noise_deg=2.0, flip=0.5):
        out = []
        for _ in range(n):
            q = quat_from_R(exp_so3(rng.normal(0, np.deg2rad(noise_deg), 3)) @ R_true)
            out.append(-q if rng.random() < flip else q)
        return np.array(out)

    def angle_deg(q, R):                                         # how far quaternion q is from rotation R
        return np.rad2deg(np.linalg.norm(log_so3(R_from_quat(q) @ R.T)))

    R_true = exp_so3([0.3, -0.7, 0.4])
    q_one = quat_from_R(R_true)
    got = fn(np.array([q_one]))
    assert got is not None, "return a unit quaternion, shape (4,)"
    got = np.asarray(got, dtype=float)
    assert got.shape == (4,), f"return one quaternion, shape (4,); got {got.shape}"
    assert np.allclose(got, q_one), "the average of one reading is that reading (with w >= 0)"
    assert np.allclose(fn(np.array([-q_one, -q_one])), q_one), "return the quaternion with w >= 0: q, not -q"
    a, b = quat_from_R(rotz(0.5)), quat_from_R(rotz(-0.5))
    got = np.asarray(fn(np.array([a, b])), dtype=float)
    assert np.isclose(np.linalg.norm(got), 1.0), (
        f"return a unit quaternion; yours has norm {np.linalg.norm(got):.4f} (an average of unit vectors is shorter)")
    assert np.allclose(got, [1, 0, 0, 0]), "readings of +0.5 rad and -0.5 rad about z average to no turn at all"
    assert np.allclose(fn(np.array([a, -b])), [1, 0, 0, 0]), (
        "the same two readings, the second given as -q, must still average to no turn at all: q and -q cancel in a "
        "plain sum, so make the readings agree in sign first")

    qs = readings(R_true)
    got = np.asarray(fn(qs), dtype=float)
    assert np.isclose(np.linalg.norm(got), 1.0), f"return a unit quaternion; its norm is {np.linalg.norm(got):.4f}"
    plain = qs.mean(axis=0) / np.linalg.norm(qs.mean(axis=0))
    assert not np.allclose(got, plain) or angle_deg(plain, R_true) < 1, (
        "that is the plain average of the readings, but some of them are -q: q and -q cancel out in a sum. Make "
        "the readings agree in sign first")
    err = angle_deg(got, R_true)
    assert err < 1.0, f"the average is {err:.1f}° from the true orientation (the readings scatter by 2°)"
    flipped = qs * np.where(rng.random(len(qs)) < 0.5, -1, 1)[:, None]
    assert np.allclose(fn(flipped), got), "flipping the signs of some readings changed the answer"

    R_half = exp_so3(np.deg2rad(179.0) * np.array([0.6, 0.0, 0.8]))     # nearly half a turn: w is close to 0
    qs = readings(R_half, noise_deg=3.0, flip=0.0)
    got = np.asarray(fn(qs), dtype=float)
    err = angle_deg(got, R_half)
    if err > 3:
        logs = np.array([log_so3(R_from_quat(q)) for q in qs]).mean(axis=0)
        if angle_deg(quat_from_R(exp_so3(logs)), R_half) > 3 and np.allclose(got, quat_from_R(exp_so3(logs))):
            raise AssertionError("an average of rotation vectors breaks down near 180°: there the axis flips sign "
                                 "from one reading to the next (2.3). Average the quaternions instead")
        raise AssertionError(
            f"for an object turned by 179° the average is {err:.0f}° off. Near 180° w is close to 0 and changes sign "
            "between readings of the same orientation, so making every w >= 0 does not make two readings agree: "
            "flip each reading to agree with one reference reading (dot product >= 0)")
    assert got[0] >= 0, "return the quaternion with w >= 0"
""",
    [r"""Quiz 2.3: $q$ and $-q$ are the same rotation. A plain average of readings with mixed signs adds vectors
that point in opposite directions on the 4-D sphere, and they cancel.""",
     r"""Choose one reading as the reference; flip every reading whose dot product with the reference is negative;
then average the four components and normalise. Making every $w \ge 0$ is not the same thing: near a half turn
two readings of one orientation can have $w$ of opposite signs.""",
     r"""`ref = qs[0]`, `aligned = qs * np.where(qs @ ref < 0, -1.0, 1.0)[:, None]`, `m = aligned.mean(axis=0)`,
`m /= np.linalg.norm(m)`, and return `m if m[0] >= 0 else -m`."""],
    r"""
def average_quaternion(qs):
    qs = np.asarray(qs, dtype=float)
    aligned = qs * np.where(qs @ qs[0] < 0, -1.0, 1.0)[:, None]   # each reading flipped to agree with the first
    m = aligned.mean(axis=0)
    m /= np.linalg.norm(m)                                        # back onto the unit sphere
    return m if m[0] >= 0 else -m                                 # of q and -q, the one with w >= 0
""", "average_quaternion")

# ------------------------------------------------------------------------------------------------------ P2.4
CELLS += practice_cells("P2.4", "The drifting gyroscope", 2, "debug",
    r"""
A gyroscope bolted to a drone measures its angular velocity $\omega$ **in the drone's own axes**, a hundred times
per second. Integrating the readings gives the drone's orientation `R_world_body`. The function below was meant
to do it, but on a test flight its orientation turned about the wrong axes, and after a minute its matrix was
no longer a rotation. Delete its first line, run the tests, and fix its **two bugs**.

* **Receives** `R0`, the starting orientation (3×3, world frame); `omegas`, an `(N, 3)` array of gyro readings
  (rad/s, body axes), each held for one time step; `dt` (s).
* **Returns** the orientation after the N steps, a 3×3 rotation. It must not change `R0`.
""",
    r"""
def integrate_gyro(R0, omegas, dt):
    raise NotImplementedError("delete this line, run the tests, then find and fix the two bugs below")
    R = np.array(R0, dtype=float)
    for w in omegas:                              # w: the angular velocity the gyro measured, in body axes (rad/s)
        R = (np.eye(3) + skew(w * dt)) @ R        # turn by w * dt for one time step
    return R
""",
    r"""
def _tests(fn):
    R0 = rotz(np.pi / 2)                                       # the drone's x axis points along the world's y axis
    before = R0.copy()
    got = fn(R0, np.tile([1.0, 0.0, 0.0], (100, 1)), 0.01)     # 1 s spinning at 1 rad/s about its own x axis
    assert got is not None, "return the orientation, a 3x3 matrix"
    got = np.asarray(got, dtype=float)
    assert got.shape == (3, 3), f"return a 3x3 matrix, got shape {got.shape}"
    assert np.array_equal(R0, before), "R0 was modified"
    about_world_x = rotx(1.0) @ R0
    about_body_x = exp_so3([0.0, 1.0, 0.0]) @ R0                # its own x axis is the world's y: turn about that
    assert np.abs(got - about_world_x).max() > 0.1 or np.abs(got - about_body_x).max() < 0.1, (
        "the drone turned about the world's x axis, but the gyro measures in the drone's own axes, and its x axis "
        "points along the world's y. A turn about the body's axes goes on the other side of the product (2.2: "
        "moving axes, read left to right)")
    drift = np.abs(got.T @ got - np.eye(3)).max()
    assert drift < 1e-9 or np.abs(got - about_body_x).max() > 1e-2, (
        f"the orientation is right to about 1%, but R.T @ R differs from I by {drift:.1e}: a step I + skew(w dt) is "
        "a rotation only to first order, and the error builds up step after step")
    assert np.abs(got - about_body_x).max() < 1e-9, (
        f"after 1 s at 1 rad/s about its own x axis the orientation should be exp_so3([0, 1, 0]) @ R0; it is off by "
        f"{np.abs(got - about_body_x).max():.1e}")
    rng = np.random.default_rng(0)
    omegas = rng.normal(0.0, 2.0, (6000, 3))                   # a minute of tumbling at 100 Hz
    R = np.asarray(fn(np.eye(3), omegas, 0.01), dtype=float)
    drift = np.abs(R.T @ R - np.eye(3)).max()
    assert drift < 1e-9, (
        f"after a minute R.T @ R differs from I by {drift:.1e}: the matrix is no longer a rotation. A step "
        "I + skew(w dt) is a rotation only to first order: its columns grow a little at every step")
    expected = np.array([[-0.831820034, -0.501567456, -0.237708893], [0.479846443, -0.865085613, 0.146199433],
                         [-0.278967421, 0.007547851, 0.960270903]])
    seq = np.array([[0.3, -1.2, 2.0], [1.5, 0.4, -0.7], [-0.6, 2.2, 0.9]]).repeat(50, axis=0)  # three half-second turns
    got = np.asarray(fn(rpy_to_R(0.2, -0.4, 1.0), seq, 0.01), dtype=float)
    assert np.abs(got - expected).max() < 1e-6, (
        f"three different turns in a row from rpy (0.2, -0.4, 1.0): off by {np.abs(got - expected).max():.1e}")
""",
    [r"""Two symptoms, two bugs. One is about which side of the product the small turn goes on; the other is about
whether the small turn is a rotation at all.""",
     r"""The gyro measures about the body's own axes, and 2.2 says a product read left to right is a sequence of
turns about the moving body's axes: a turn about the body's axes multiplies on the right, `R @ step`. And
`I + skew(w * dt)` is only approximately a rotation: each step stretches its columns by
$\sqrt{1 + |\omega\,dt|^2}$.""",
     r"""`R = R @ exp_so3(w * dt)`: Rodrigues' formula turns by exactly $|\omega|\,dt$ about $\omega$, so the product
stays a rotation to rounding error, and it is applied in the body's axes."""],
    r"""
def integrate_gyro(R0, omegas, dt):
    R = np.array(R0, dtype=float)
    for w in omegas:                              # w: the angular velocity the gyro measured, in body axes (rad/s)
        R = R @ exp_so3(w * dt)                   # an exact turn (Rodrigues), on the right: about the body's axes
    return R
""", "integrate_gyro")

# ------------------------------------------------------------------------------------------------------ P2.5
CELLS += practice_cells("P2.5", "Another convention, another lock", 3, "derive and verify",
    r"""
Section 2.4 derived the map $E$ from roll-pitch-yaw rates to angular velocity for $R = R_z\,R_y\,R_x$. Many
arm controllers and aerospace tools use the other order, $R = R_x(a)\,R_y(b)\,R_z(c)$: read with moving axes, turn
about x by $a$, then about the new y by $b$, then about the newest z by $c$. Derive its $E$ on paper and implement
it: `xyz_rate_map(a, b, c)` returns the 3×3 matrix with

$$\omega = E(a, b, c)\,\begin{pmatrix}\dot a\\ \dot b\\ \dot c\end{pmatrix}, \qquad \omega \text{ in world axes.}$$

The tests check your $E$ against finite differences of $R$ (the method of 2.4), then look for the angle at which
this convention locks. Before you run them, say where you expect the lock.
""",
    r"""
def xyz_rate_map(a, b, c):
    # YOUR CODE HERE: the 3x3 matrix E, one column per angle rate
    raise NotImplementedError
""",
    r"""
def _tests(fn):
    def R_xyz(angles):
        a, b, c = angles
        return rotx(a) @ roty(b) @ rotz(c)

    def omega_by_differences(angles, rates, eps=1e-7):           # 2.4's check: nudge the angles, read off the turn
        return log_so3(R_xyz(angles + eps * rates) @ R_xyz(angles).T) / eps

    angles, rates = np.array([0.4, -0.7, 1.1]), np.array([0.3, 0.8, -0.5])
    E = fn(*angles)
    assert E is not None, "return the 3x3 matrix E"
    E = np.asarray(E, dtype=float)
    assert E.shape == (3, 3), f"return a 3x3 matrix, got shape {E.shape}"
    want = omega_by_differences(angles, rates)
    a, b, c = angles
    # 2.4's convention R = Rz(yaw) Ry(pitch) Rx(roll), differentiated the same way, with these angles in either role
    zyx = [log_so3(rpy_to_R(*(r + 1e-7 * rr)) @ rpy_to_R(*r).T) / 1e-7
           for r, rr in [(angles, rates), (angles[::-1], rates[::-1])]]
    if any(np.allclose(E @ rates, w, atol=1e-5) for w in zyx):
        raise AssertionError("that is the map of 2.4, for R = Rz Ry Rx. This convention turns about x first, then "
                             "y, then z: the columns change accordingly")
    if np.allclose(E @ rates, R_xyz(angles).T @ want, atol=1e-6):
        raise AssertionError("that is the angular velocity in the body's own axes. Return it in world axes, the "
                             "axes in which 2.4 wrote omega")
    if np.allclose(E @ rates, [0.596681892, 0.994709171, -0.352233153], atol=1e-6) or \
            np.allclose(E @ rates, [0.446107322, 1.087065772, -0.382421094], atol=1e-6):     # worked out offline
        raise AssertionError("the axes are carried along by the wrong rotations: the axis the angle b turns about "
                             "has been moved by the turn before it in the product, Rx(a), and the axis of c by both "
                             "turns before it, in the order they appear")
    if np.allclose(E.T @ rates, want, atol=1e-6) and not np.allclose(E @ rates, want, atol=1e-6):
        raise AssertionError("E is transposed: its columns are the axes the three angles turn about, one per angle")
    assert np.allclose(E @ rates, want, atol=1e-6), (
        f"at angles {angles} with rates {rates}, finite differences give omega = {want.round(4)}, E gives "
        f"{(E @ rates).round(4)}")
    rng = np.random.default_rng(0)
    for _ in range(10):
        angles, rates = rng.uniform(-3, 3, 3), rng.normal(size=3)
        assert np.allclose(np.asarray(fn(*angles), dtype=float) @ rates, omega_by_differences(angles, rates),
                           atol=1e-5), f"wrong at angles {angles.round(2)}"
    smallest = lambda *angles: np.linalg.svd(np.asarray(fn(*angles), dtype=float), compute_uv=False)[-1]
    assert np.isclose(smallest(0.3, 0.0, -0.4), 1.0), "with b = 0 the three axes are perpendicular: E is a rotation"
    for b in (np.pi / 2, -np.pi / 2):
        assert smallest(0.3, b, -0.4) < 1e-9, "E should lose rank somewhere: you will find where in the hints"
""",
    [r"""Use the moving-axes reading of 2.4: changing one angle spins the body about the axis that angle turns
about, and that axis has been carried along by the turns that stand before it in the product.""",
     r"""Changing $a$ spins the body about the world's x axis (nothing stands before $R_x(a)$). Changing $b$ spins it
about the y axis after the first turn, $R_x(a)\,\hat y$. Changing $c$ spins it about the z axis after the first
two turns. $\omega$ is the sum of the three rates times their axes, so those axes are the columns of $E$.""",
     r"""`E = np.column_stack([x, rotx(a) @ y, rotx(a) @ roty(b) @ z])` with `x, y, z = np.eye(3)`. It locks where
the third column falls onto the first: $R_y(b)\,\hat z = \hat x$ at $b = \pm 90°$, the middle angle, as for
roll-pitch-yaw."""],
    r"""
def xyz_rate_map(a, b, c):
    x, y, z = np.eye(3)
    # each angle turns about its own axis as the turns before it in Rx(a) Ry(b) Rz(c) have carried that axis
    return np.column_stack([x,                          # a: the world's x axis
                            rotx(a) @ y,                # b: the y axis after the turn by a
                            rotx(a) @ roty(b) @ z])     # c: the z axis after both (locks at b = +-90°: z lands on x)
""", "xyz_rate_map")

# ------------------------------------------------------------------------------------------------------ P2.6
CELLS += practice_cells("P2.6", "A transform tree", 3, "extend",
    r"""
"On a real robot" in Part 2 described the **transform tree** that ROS's `tf2` keeps: every frame stores its pose
in one parent frame, and the pose between any two frames is a product along the path that joins them, inverting
each edge walked towards the root. Write the lookup.

* **Receives** `tree`, a dict that maps each frame's name to `(parent name, T_parent_frame)`, the 4×4 pose of the
  frame in its parent; the root, `"world"`, has no entry. Then `target` and `source`, two frame names.
* **Returns** `T_target_source`, the pose of frame `source` in frame `target`: it maps coordinates in `source`
  to coordinates in `target`. It works for any two frames of the tree, on one branch or on different branches,
  and for a frame and itself.
* A name that is not in the tree raises a `KeyError`. The tree must not be modified.

`inv_T` and `make_T` are available.
""",
    r"""
def lookup(tree, target, source):
    # YOUR CODE HERE: return T_target_source, a 4x4 transform
    raise NotImplementedError
""",
    r"""
def _tests(fn):
    T = lambda rpy, p: make_T(rpy_to_R(*rpy), p)
    tree = {"base": ("world", T([0.0, 0.0, 0.6], [0.5, -0.2, 0.0])),        # a robot standing in the room
            "link1": ("base", T([0.3, 0.0, -0.4], [0.0, 0.0, 0.33])),
            "camera": ("link1", T([-0.7, 0.2, 0.1], [0.1, 0.05, 0.4])),
            "lidar": ("base", T([0.0, 0.25, 0.0], [0.2, 0.0, 0.1])),
            "table": ("world", T([0.0, 0.0, -0.3], [1.2, 0.4, 0.0])),        # furniture
            "cube": ("table", T([0.1, -0.2, 0.9], [0.1, -0.3, 0.75]))}
    kept = {k: (p, M.copy()) for k, (p, M) in tree.items()}

    def call(target, source):
        try:
            result = fn(tree, target, source)
        except NotImplementedError:
            raise
        except Exception as e:
            raise AssertionError(f"lookup(tree, {target!r}, {source!r}) raised {type(e).__name__}: {e}. The path "
                                 "between two frames may go up to the root and down again") from None
        assert result is not None, "return T_target_source, a 4x4 transform"
        return np.asarray(result, dtype=float)

    got = call("base", "link1")
    assert got.shape == (4, 4), f"return a 4x4 transform, got shape {got.shape}"
    assert all(tree[k][0] == p and np.array_equal(tree[k][1], M) for k, (p, M) in kept.items()) and \
        set(tree) == set(kept), "the tree was modified"
    T_wb, T_bl = tree["base"][1], tree["link1"][1]
    if np.allclose(got, inv_T(T_bl)):
        raise AssertionError("lookup(tree, 'base', 'link1') must be the stored pose of link1 in base, T_base_link1; "
                             "you returned its inverse. The result maps coordinates in source to target")
    if np.allclose(got, inv_T(T_wb) @ T_bl @ T_wb):
        raise AssertionError("the edges are multiplied in the wrong order as you walk up: T_world_link1 is "
                             "T_world_base @ T_base_link1, the parent's edge on the left")
    if np.allclose(got, T_wb @ T_wb @ T_bl):
        raise AssertionError("the target's pose must be inverted: T_target_source = inv(T_world_target) @ "
                             "T_world_source, so that the subscripts chain")
    assert np.allclose(got, T_bl), "lookup(tree, 'base', 'link1') must be the stored edge T_base_link1"
    assert np.allclose(call("camera", "camera"), np.eye(4)), "a frame seen from itself is the identity"
    assert np.allclose(call("world", "camera"), T_wb @ T_bl @ tree["camera"][1]), (
        "the camera in the world: the stored edges from the world down to the camera, multiplied in that order")
    assert np.allclose(call("camera", "world"), inv_T(T_wb @ T_bl @ tree["camera"][1])), (
        "the world seen from the camera: walking from the camera up to the root inverts every edge")
    # Different branches: where is the cube's corner (0.05, 0.05, 0.05) in the camera's frame?
    corner = np.array([0.05, 0.05, 0.05])
    in_world = transform_points(tree["table"][1] @ tree["cube"][1], corner)[0]
    in_camera = transform_points(inv_T(T_wb @ T_bl @ tree["camera"][1]), in_world)[0]
    got = call("camera", "cube")
    if np.allclose(transform_points(inv_T(got), corner)[0], in_camera):
        raise AssertionError("for frames on different branches you return T_source_target: the result must map "
                             "coordinates in source (the cube) to coordinates in target (the camera)")
    assert np.allclose(transform_points(got, corner)[0], in_camera), (
        f"the cube's corner should be at {in_camera.round(4)} in the camera's frame; your transform puts it at "
        f"{transform_points(got, corner)[0].round(4)}")
    names = ["world"] + list(tree)
    rng = np.random.default_rng(0)
    for _ in range(25):
        a, b, c = rng.choice(names, 3)
        assert np.allclose(call(a, b) @ call(b, c), call(a, c)), f"T_{a}_{b} @ T_{b}_{c} != T_{a}_{c}"
    for name in ("gripper", "World"):
        try:
            fn(tree, "camera", name)
        except KeyError:
            continue
        raise AssertionError(f"a frame that is not in the tree ({name!r}) must raise a KeyError")
""",
    [r"""Every frame has exactly one path up to the root. If you knew each frame's pose in the root's frame,
`T_world_frame`, any pair would follow from the two rules of 2.6: chain matching subscripts, invert to walk an
edge the other way.""",
     r"""`T_world_x` is the product of the stored edges along the path from the root down to `x`: walk up from `x`
through its parents and multiply each `T_parent_child` on the left of what you have so far. Then
`T_target_source = inv_T(T_world_target) @ T_world_source`.""",
     r"""A helper `pose_in_world(x)`: `T = np.eye(4)`; while `x != "world"`: `parent, T_parent_x = tree[x]`
(a `KeyError` for an unknown name comes for free), `T = T_parent_x @ T`, `x = parent`; return `T`. Then return
`inv_T(pose_in_world(target)) @ pose_in_world(source)`."""],
    r"""
def lookup(tree, target, source):
    def pose_in_world(frame):
        T = np.eye(4)
        while frame != "world":
            parent, T_parent_frame = tree[frame]      # an unknown name raises KeyError here
            T = T_parent_frame @ T                    # one edge further up: T_world_frame = ... @ T_parent_frame @ ...
            frame = parent
        return T
    # down from the target to the root (inverted), then from the root up to the source: T_target_world @ T_world_source
    return inv_T(pose_in_world(target)) @ pose_in_world(source)
""", "lookup")
