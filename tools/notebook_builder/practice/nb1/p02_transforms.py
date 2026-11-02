"""Practice · Part 2 · Rotations and rigid transforms: six tasks, from checking a rotation to a transform tree in
time."""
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
angular velocity loses rank; quaternions `[w, x, y, z]` compose with `quat_mul`, $q$ and $-q$ are the same
rotation, and `slerp(q0, q1, s)` turns from one orientation to another at a steady rate. A rigid transform $T_{ab}$
is the pose of frame $b$ in frame $a$; `T_a_c = T_a_b @ T_b_c`, and the inverse is `inv_T`.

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
    eps = 1e-3                                                  # unit columns, 1e-3 rad off perpendicular
    slightly = np.array([[1.0, eps, 0.0], [0.0, np.sqrt(1 - eps**2), 0.0], [0.0, 0.0, 1.0]])
    assert not fn(slightly), (
        "unit columns 0.001 rad off perpendicular were accepted with tol = 1e-6: their determinant is 1 - 5e-7, "
        "within the tolerance, but R.T @ R has 0.001 off the diagonal. Check R.T @ R = I entry by entry")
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

The camera convention of most vision code (2.6 used its z axis): the camera's **z axis points out of the lens**
(from `eye` towards `target`), its **x axis points to the right** of the image, and its **y axis points down** the
image.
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
CELLS += practice_cells("P2.3", "The drifting gyroscope", 2, "debug",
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

# ------------------------------------------------------------------------------------------------------ P2.4
CELLS += practice_cells("P2.4", "How fast does the error shrink?", 2, "measure",
    r"""
Even once P2.3 is fixed, integrating a gyroscope is not exact: each reading is held for a whole time step while
the true rate keeps changing. A smaller step makes a smaller error, and **how much** smaller is the integrator's
**order**: halve the step, and a method of order $p$ divides its error by $2^p$. Measure the order of three
integrators on a flight whose true orientation is known. Write
`integration_orders(orientation, body_rate, seconds=2.0, dt=0.02)`.

* **Receives** `orientation(t)`, a function that returns the true orientation `R_world_body` at time t (where
  every integrator starts: `orientation(0)`); `body_rate(t)`, a function that returns the gyro's reading at any time
  t, the exact angular velocity in body axes (rad/s); and the keyword arguments `seconds` and `dt`.
* **Integrates** with each of three integrators and each of two step sizes, `h = dt` and `h = dt / 2`:
  `round(seconds / h)` steps from `orientation(0)`, step k at time $t_k = k\,h$, each step applied in the body's
  axes as in P2.3:
  1. **first order**: `R @ (np.eye(3) + skew(w * h))`, with `w = body_rate(t_k)`;
  2. **exact turn**: `R @ exp_so3(w * h)`, with `w = body_rate(t_k)`;
  3. **exact turn, read in the middle**: `R @ exp_so3(w * h)`, with `w = body_rate(t_k + h / 2)`.

  The error of a run is the largest absolute entry of `R - orientation(seconds)` at its end.
* **Returns** the three measured orders, $\log_2\big(\text{error}(dt) / \text{error}(dt/2)\big)$, one per
  integrator in that order, as an array.

Guess the three numbers before you run the tests (they use a body spinning about its own x axis while the spin
itself is carried round the world's z axis). Then: which buys more accuracy at the same step, the exact turn of
`exp_so3`, or reading the gyro in the middle of the step?
""",
    r"""
def integration_orders(orientation, body_rate, seconds=2.0, dt=0.02):
    # YOUR CODE HERE: return the three measured orders, an array of three numbers
    raise NotImplementedError
""",
    r"""
def _tests(fn):
    def flight(a, b):                       # a spin b about the body's own axes, carried round by a spin a in the world
        a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
        return (lambda t: exp_so3(a * t) @ exp_so3(b * t)), (lambda t: exp_so3(b * t).T @ a + b)

    orientation, body_rate = flight([0.0, 0.0, 1.5], [2.0, 0.0, 0.0])
    got = fn(orientation, body_rate, seconds=2.0, dt=0.02)
    assert got is not None, "return the three measured orders, an array of three numbers"
    got = np.asarray(got, dtype=float)
    assert got.shape == (3,), f"return one order per integrator, shape (3,); got {got.shape}"
    want = np.array([1.04128632, 0.98687804, 1.99998047])                  # measured offline, as the statement says
    if np.allclose(got, np.round(got)) and np.allclose(got, want, atol=0.05):
        raise AssertionError(f"{got} are the orders a textbook gives; the task is to measure them, and measured "
                             "orders are not whole numbers")
    if np.all(got < 0):
        raise AssertionError(f"the orders come out negative, {got.round(3)}: the ratio is upside down. The order is "
                             "log2(error(dt) / error(dt / 2)), the larger error over the smaller")
    if np.allclose(got, want * np.log(2), atol=2e-3):
        raise AssertionError("use log2: one halving of the step is one factor of 2 in the error per order, so the "
                             "order is a logarithm in base 2 (np.log2), not the natural logarithm")
    if np.all(np.abs(got) < 0.3):
        raise AssertionError(f"the errors do not shrink as the step halves (orders {got.round(3)}). Is every step "
                             "applied in the body's axes, R @ step, as in P2.3? Do both runs cover the same `seconds`?")
    if not np.allclose(got, want, atol=1e-6) and np.allclose(got, want, atol=0.05):
        raise AssertionError(
            f"close to the expected {want.round(5)}, but not the same measurement (you return {got.round(5)}). Check "
            "it against the statement: round(seconds / h) steps from orientation(0), the gyro read at k * h (at "
            "k * h + h / 2 for the third), and the error the largest absolute entry of R - orientation(seconds)")
    assert np.allclose(got, want, atol=1e-6), (
        f"for this flight the three measured orders are {want.round(5)}; you return {got.round(5)}")
    orientation, body_rate = flight([0.3, -0.8, 1.2], [1.1, 0.4, -0.6])     # another flight, other settings
    got = np.asarray(fn(orientation, body_rate, seconds=3.0, dt=0.05), dtype=float)
    want = np.array([1.04717374, 0.99799416, 2.00018769])
    assert np.allclose(got, want, atol=1e-6), (
        f"another flight, 3 s with dt = 0.05: the measured orders are {want.round(5)}; you return {got.round(5)}. Do "
        "you use the `seconds` and `dt` you are given?")
""",
    [r"""Six runs: three integrators, two step sizes. Write one helper that integrates the whole flight with one
integrator and one step size and returns its error at the end; each order is then the base-2 logarithm of a ratio
of two of its results.""",
     r"""In the helper: `R = orientation(0.0)`, then `round(seconds / h)` steps, step k reading the gyro at
`t = k * h` (at `k * h + h / 2` for the third integrator) and turning on the right, `R = R @ ...`, as in P2.3; the
error is `np.abs(R - orientation(seconds)).max()`. Expect orders near 1, 1 and 2, but not exactly those: they are
measured.""",
     r"""The three steps fit in lambdas, for example `lambda R, t, h: R @ exp_so3(body_rate(t + h / 2) * h)` for the
third; then `np.array([np.log2(error(step, dt) / error(step, dt / 2)) for step in steps])`. What the numbers say:
the exact turn keeps `R` a rotation and removes the error of $I + [\omega h]_\times$, but a reading held for a whole
step while the rate changes is still a first-order error; reading in the middle of the step cancels it, and at the
same step its error is a hundred times smaller. A gyro integrator gains more from *when* it samples than from how
exactly it turns."""],
    r"""
def integration_orders(orientation, body_rate, seconds=2.0, dt=0.02):
    steps = [lambda R, t, h: R @ (np.eye(3) + skew(body_rate(t) * h)),   # first order: not even a rotation
             lambda R, t, h: R @ exp_so3(body_rate(t) * h),               # exact turn, the reading held from t
             lambda R, t, h: R @ exp_so3(body_rate(t + h / 2) * h)]       # exact turn, read in the middle of the step

    def error(step, h):
        R = np.array(orientation(0.0), dtype=float)
        for k in range(round(seconds / h)):
            R = step(R, k * h, h)
        return np.abs(R - orientation(seconds)).max()

    # order p: halving the step divides the error by 2**p, so p = log2(error(dt) / error(dt / 2))
    return np.array([np.log2(error(step, dt) / error(step, dt / 2)) for step in steps])
""", "integration_orders")

# ------------------------------------------------------------------------------------------------------ P2.5
CELLS += practice_cells("P2.5", "Twelve conventions, two kinds of lock", 3, "derive and verify",
    r"""
Section 2.4 derived the map $E$ from angle rates to angular velocity for one convention, $R = R_z R_y R_x$, and
found its lock at a pitch of ±90°; "On a real robot" warned that "Euler angles" hide twelve axis orders. Derive
$E$ for **all twelve** on paper, and find where each of them locks.

An order is three letters such as `"zyx"`, `"xyz"` or `"zxz"`, and the rotation it describes is
$R = R_{o_1}(a)\,R_{o_2}(b)\,R_{o_3}(c)$: for `"zyx"`, $R_z(a)\,R_y(b)\,R_x(c)$, the roll-pitch-yaw of 2.4 with
a = yaw, b = pitch, c = roll. Read with moving axes: turn about $o_1$ by a, then about the new $o_2$ by b, then
about the newest $o_3$ by c. Two letters in a row are never the same (that would be one turn), which leaves six
orders of three different letters (Tait-Bryan angles, roll-pitch-yaw among them) and six whose first and last
letters are the same (proper Euler angles, such as `"zxz"`).

* `euler_rate_map(order, angles)` **receives** an order and the angles (a, b, c) in radians, and **returns**
  the 3×3 matrix $E$ with $\omega = E\,(\dot a, \dot b, \dot c)$, $\omega$ in world axes. An order that is not
  three of the letters x, y, z with no two in a row the same raises a `ValueError`.
* `lock_angles(order)`, in the same cell, **returns** the values of the middle angle b in $[-\pi, \pi)$ at which
  $E$ loses rank, sorted.

The tests check $E$ against finite differences of $R$ (the method of 2.4) for every order. While your functions
run, `log_so3` is disabled and the tests watch the rotations `euler_rate_map` builds (`rotx` and the like, by
whatever name it calls them): a derivation turns by a, b and c themselves, a difference by nudged angles such as
a + 1e-7. Derive $E$, do not difference $R$. Before you run them, guess where `"zxz"` locks.
""",
    r"""
def euler_rate_map(order, angles):
    a, b, c = angles
    # YOUR CODE HERE: the 3x3 matrix E for R = R_order[0](a) @ R_order[1](b) @ R_order[2](c), one column per angle
    raise NotImplementedError


def lock_angles(order):
    # YOUR CODE HERE: the middle angles b in [-pi, pi) at which E loses rank, sorted
    raise NotImplementedError
""",
    r"""
def _tests(fn):
    import sys
    import r101.geometry as G
    TURN = {"x": rotx, "y": roty, "z": rotz}
    ORDERS = ["xyz", "xzy", "yxz", "yzx", "zxy", "zyx", "xyx", "xzx", "yxy", "yzy", "zxz", "zyz"]

    def R_of(order, angles):                                     # R = R_o1(a) @ R_o2(b) @ R_o3(c)
        R = np.eye(3)
        for letter, angle in zip(order, angles):
            R = R @ TURN[letter](angle)
        return R

    def omega_by_differences(order, angles, rates, eps=1e-7):   # 2.4's check: nudge the angles, read off the turn
        return log_so3(R_of(order, angles + eps * rates) @ R_of(order, angles).T) / eps

    def forbidden(*args, **kwargs):
        raise AssertionError("log_so3 is disabled while your functions run: derive E from the axes the three "
                             "angles turn about, instead of differencing R")

    # The rotation builders of r101 and the names of what they turn by: rotx's a, exp_so3's w, ...
    builders = {G.rotx.__code__: ("a",), G.roty.__code__: ("a",), G.rotz.__code__: ("a",), G.exp_so3.__code__: ("w",),
                G.rpy_to_R.__code__: ("roll", "pitch", "yaw"), G.R_from_quat.__code__: ("q",)}
    built, log_code = {"nudged": 0, "first": None, "log_so3": 0}, G.log_so3.__code__
    given = []                             # a, b, c while euler_rate_map runs; empty while lock_angles runs

    def turns(frame):                      # the angles the rotation being built turns by (complex for a complex step)
        values = [np.asarray(frame.f_locals[name]) for name in builders[frame.f_code]]
        if any(np.iscomplexobj(x) and np.any(x.imag != 0) for x in values):
            return [complex(np.ravel(values[0])[0])]
        values = [np.asarray(x.real, dtype=float).ravel() for x in values]
        if frame.f_code is G.exp_so3.__code__:
            return [np.linalg.norm(values[0])]
        if frame.f_code is G.R_from_quat.__code__:
            return [2 * np.arctan2(np.linalg.norm(values[0][1:]), abs(values[0][0]))]
        return list(np.concatenate(values))

    def nudged(frame):                     # the first angle that is none of +-a, +-b, +-c (mod 2 pi) and the given
        try:                               # angle nearest to it, or None: a derivation turns by a, b and c themselves
            g = np.asarray(given, dtype=float)
            for x in turns(frame):
                off = np.minimum(np.abs((np.real(x) - g + np.pi) % (2 * np.pi) - np.pi),
                                 np.abs((np.real(x) + g + np.pi) % (2 * np.pi) - np.pi))
                if np.iscomplexobj(x) or not np.any(off <= 1e-12):
                    return x, int(np.argmin(off))
        except Exception:                  # an argument that is no angle: rotx and the like will say so themselves
            pass
        return None

    def tally(frame, event, arg):          # a rotation built or log_so3 called by your code (not r101), by any name
        if event == "call" and frame.f_back is not None and \
                not frame.f_back.f_globals.get("__name__", "").startswith("r101"):
            if frame.f_code in builders and len(given):
                where = nudged(frame)
                if where is not None:
                    built["nudged"] += 1
                    built["first"] = built["first"] or where
            elif frame.f_code is log_code:
                built["log_so3"] += 1

    def call(f, *args):                    # the learner's function, log_so3 disabled, the rotations it builds watched
        had, saved = "log_so3" in globals(), (G.log_so3, globals().get("log_so3"))
        G.log_so3 = globals()["log_so3"] = forbidden
        built.update(nudged=0, first=None, log_so3=0)
        given[:] = np.asarray(args[1], dtype=float).ravel() if f is fn else []
        profile = sys.getprofile()
        sys.setprofile(tally)
        try:
            result = f(*args)
        finally:
            sys.setprofile(profile)
            given.clear()
            G.log_so3 = saved[0]
            if had:
                globals()["log_so3"] = saved[1]
            else:
                del globals()["log_so3"]
        if built["log_so3"]:
            raise AssertionError("log_so3 is disabled while your functions run, by any name: derive E from the axes "
                                 "the three angles turn about, instead of differencing R")
        if built["nudged"] >= 3:
            x, k = built["first"]
            raise AssertionError(
                f"euler_rate_map built {built['nudged']} rotations at angles other than the a, b, c it was given (the "
                f"first turns by {x:.12g}, where {'abc'[k]} = {args[1][k]:.12g}): that is differencing R, not a "
                "derivation, which turns by a, b and c themselves")
        return result

    order, angles, rates = "yzx", np.array([0.4, -0.7, 1.1]), np.array([0.3, 0.8, -0.5])
    E = call(fn, order, angles)
    assert E is not None, "return the 3x3 matrix E"
    E = np.asarray(E, dtype=float)
    assert E.shape == (3, 3), f"return a 3x3 matrix, got shape {E.shape}"
    want = omega_by_differences(order, angles, rates)
    for other in ORDERS:                                         # the map of another order, the angles in either role
        if other == order:
            continue
        if any(np.allclose(E @ rates, omega_by_differences(other, a, r), atol=1e-5)
               for a, r in ((angles, rates), (angles[::-1], rates[::-1]))):
            if other == "zyx":
                raise AssertionError("that is the map of 2.4, roll-pitch-yaw ('zyx'), whatever the order: the "
                                     "columns follow the letters of `order`")
            if other == order[::-1]:
                raise AssertionError(f"that is the map of the letters read from the right, R = R_{order[2]}(c) "
                                     f"R_{order[1]}(b) R_{order[0]}(a). In R_{order[0]}(a) R_{order[1]}(b) "
                                     f"R_{order[2]}(c), read with moving axes, the first letter turns first, about the "
                                     "world's own axis")
            raise AssertionError(f"that is the map of the order {other!r}, not of {order!r}: the first letter turns "
                                 "first, about the world's own axis, and each column follows its letter")
    if np.allclose(E @ rates, R_of(order, angles).T @ want, atol=1e-6):
        raise AssertionError("that is the angular velocity in the body's own axes. Return it in world axes, the "
                             "axes in which 2.4 wrote omega")
    if np.allclose(E @ rates, [-0.04069848, 0.59668189, 0.93155797], atol=1e-6):     # worked out offline
        raise AssertionError("the axis of c is carried along by the two turns before it in the wrong order: in "
                             "R_o1(a) R_o2(b), the turn by a acts last on what the turn by b has moved")
    if np.allclose(E @ rates, [-0.07088642, 0.62210884, 0.7368488], atol=1e-6):      # worked out offline
        raise AssertionError("the axis of c must be carried along by both turns before it in the product, not only "
                             "by the one just before it")
    if np.allclose(E.T @ rates, want, atol=1e-6) and not np.allclose(E @ rates, want, atol=1e-6):
        raise AssertionError("E is transposed: its columns are the axes the three angles turn about, one per angle")
    assert np.allclose(E @ rates, want, atol=1e-6), (
        f"order {order!r} at angles {angles} with rates {rates}: finite differences give omega = {want.round(4)}, "
        f"E gives {(E @ rates).round(4)}")
    rng = np.random.default_rng(0)
    for order in ORDERS:
        for _ in range(2):
            angles, rates = rng.uniform(-3, 3, 3), rng.normal(size=3)
            got = np.asarray(call(fn, order, angles), dtype=float)
            assert np.allclose(got @ rates, omega_by_differences(order, angles, rates), atol=1e-5), (
                f"order {order!r}: E is wrong at the angles {angles.round(2)}")
    for bad in ("xxy", "zyy", "xyw", "xy", "zyxz"):
        try:
            call(fn, bad, np.zeros(3))
        except ValueError:
            continue
        except Exception as e:
            raise AssertionError(f"order {bad!r}: raise ValueError, not {type(e).__name__}: {e}") from None
        raise AssertionError(f"{bad!r} is not one of the twelve orders: raise ValueError")

    locks = globals().get("lock_angles")
    try:
        if locks is None:
            raise NotImplementedError
        call(locks, "zyx")
    except NotImplementedError:
        raise AssertionError("euler_rate_map passes. Now write lock_angles(order), in the same cell") from None
    wrap = lambda x: (np.asarray(x, dtype=float) + np.pi) % (2 * np.pi) - np.pi
    for order in ORDERS:
        got = np.sort(wrap(np.ravel(call(locks, order))))
        proper = order[0] == order[2]
        want = np.array([-np.pi, 0.0]) if proper else np.array([-np.pi / 2, np.pi / 2])
        if got.shape == want.shape and np.allclose(got, np.sort(wrap(np.rad2deg(want)))):
            raise AssertionError("return the angles in radians")
        if proper and np.allclose(got, [-np.pi / 2, np.pi / 2]):
            raise AssertionError(f"{order!r} has the same first and last letter: at b = ±90° its third axis stands "
                                 "perpendicular to the first, and E is fine there. Where does the turn by b carry "
                                 "the third letter's axis onto the first letter's?")
        if not proper and np.allclose(got, [-np.pi, 0.0]):
            raise AssertionError(f"{order!r} has three different letters: at b = 0 its three axes are perpendicular "
                                 "and E is a rotation")
        assert got.shape == want.shape and np.allclose(got, want, atol=1e-9), (
            f"order {order!r}: E loses rank at {len(want)} values of b in [-pi, pi); you return {got.round(4)}")
""",
    [r"""The sentence of 2.4 works for any letters: changing one angle spins the body about that angle's axis, as the
turns standing before it in the product have carried that axis. So $E$ has one column per angle, built the same
way for every order. For the locks: $E$ loses rank when its columns stop spanning space, so look for two columns
that can become parallel.""",
     r"""The columns are $\hat e_{o_1}$, $R_{o_1}(a)\,\hat e_{o_2}$ and $R_{o_1}(a)\,R_{o_2}(b)\,\hat e_{o_3}$. The
middle one is perpendicular to the other two at every angle (check it), so $E$ locks exactly where the third
column falls onto the first, which is where $R_{o_2}(b)\,\hat e_{o_3} = \pm\hat e_{o_1}$. Solve that once for
$o_3 \ne o_1$ and once for $o_3 = o_1$.""",
     r"""With `turn = {"x": rotx, "y": roty, "z": rotz}` and `axis = dict(zip("xyz", np.eye(3)))`:
`R1, R2 = turn[order[0]](a), turn[order[1]](b)` and
`np.column_stack([axis[order[0]], R1 @ axis[order[1]], R1 @ R2 @ axis[order[2]]])`. Locks: with different first
and last letters, $R_{o_2}(b)$ turns $\hat e_{o_3}$ onto $\pm\hat e_{o_1}$ at $b = \pm\pi/2$; with the same letter,
$\hat e_{o_3}$ is $\hat e_{o_1}$ already and stays on it at $b = 0$ and $b = \pi$, named $-\pi$."""],
    r"""
def euler_rate_map(order, angles):
    if len(order) != 3 or not set(order) <= set("xyz") or order[0] == order[1] or order[1] == order[2]:
        raise ValueError(f"{order!r} is not one of the twelve orders: three of x, y, z, never two in a row the same")
    turn, axis = {"x": rotx, "y": roty, "z": rotz}, dict(zip("xyz", np.eye(3)))
    a, b, c = angles
    R1, R2 = turn[order[0]](a), turn[order[1]](b)
    # each angle turns about its letter's axis as the turns before it in the product have carried that axis
    return np.column_stack([axis[order[0]], R1 @ axis[order[1]], R1 @ R2 @ axis[order[2]]])


def lock_angles(order):
    # The middle column is perpendicular to the others, so E locks where R_o2(b) turns the third axis onto the first:
    # at b = +-90° when the first and last letters differ, at 0 and 180° (named -180°) when they are the same.
    return [-np.pi, 0.0] if order[0] == order[2] else [-np.pi / 2, np.pi / 2]
""", "euler_rate_map")

# ------------------------------------------------------------------------------------------------------ P2.6
CELLS += practice_cells("P2.6", "A transform tree in time", 3, "extend",
    r"""
"On a real robot" in Part 2 described the **transform tree** that ROS's `tf2` keeps: every frame stores its pose in
one parent frame, and the pose between two frames is the product along the path that joins them. On a robot that
moves, `tf2` keeps each edge as a **list of stamped poses**, as they arrive from the joints and from the
localisation, each at its own rate; and a lookup asks for the pose between two frames **at a time t**. Write that
lookup.

* **Receives** `tree`, a dict that maps each frame's name to `(parent name, stamped)`, where `stamped` is a list of
  `(time, T_parent_frame)` pairs in increasing order of time (seconds, 4×4 poses); the root, `"world"`, has no
  entry. Then `target` and `source`, two frame names, and the time `t`.
* **Returns** `T_target_source` at time `t`, the pose of `source` in `target` (it maps coordinates in `source` to
  coordinates in `target`). Every edge on the path is taken at `t`: at a stamp, the pose stored there; between two
  stamps, the pose in between, its position moving along the straight line and its orientation along the slerp path
  (the shorter way round), both by the fraction of the interval that `t` has covered. An edge with a **single
  stamp is static**, valid at every time.
* **Only the edges between the two frames count**: the path goes up from each frame to the first frame both reach,
  not necessarily to the root.
* **Raises** a `ValueError` whose message names the frame when `t` lies before the first or after the last stamp of
  an edge on the path (`tf2`'s extrapolation error: it never guesses beyond its data), and a `KeyError` for a frame
  that is not in the tree. The tree must not be modified.

`slerp`, `quat_from_R`, `R_from_quat`, `make_T` and `inv_T` are available.
""",
    r"""
def lookup(tree, target, source, t):
    # YOUR CODE HERE: return T_target_source at time t, a 4x4 transform
    raise NotImplementedError
""",
    r"""
def _tests(fn):
    import copy
    axis = np.array([0.0, 0.6, 0.8])
    cube_axis = np.array([0.3, -0.2, 0.9]) / np.linalg.norm([0.3, -0.2, 0.9])
    # Each moving edge is a known motion (a steady turn about a fixed axis, a steady shift) recorded at its own rate.
    motion = {"base": lambda t: make_T(rotz(0.6 + 0.8 * t), [0.5 + 0.3 * t, -0.2 + 0.1 * t, 0.0]),
              "link1": lambda t: make_T(exp_so3(axis * (0.3 + 1.2 * t)) @ rpy_to_R(0.3, 0.0, -0.4), [0.0, 0.0, 0.33]),
              "camera": lambda t: make_T(rpy_to_R(-0.7, 0.2, 0.1), [0.1, 0.05, 0.4]),
              "lidar": lambda t: make_T(rpy_to_R(0.0, 0.25, 0.0), [0.2, 0.0, 0.1]),
              "table": lambda t: make_T(rpy_to_R(0.0, 0.0, -0.3), [1.2, 0.4, 0.0]),
              "cube": lambda t: make_T(exp_so3(cube_axis * 0.7 * t) @ rpy_to_R(0.1, -0.2, 0.9),
                                       [0.1 + 0.05 * t, -0.3, 0.75]),
              "wheel": lambda t: make_T(rotx(np.pi / 2) @ rotz(2.0 * t), [0.0, 0.25, 0.1])}   # 2 rad/s on its axle
    stamps = {"base": [k / 10 for k in range(21)], "link1": [k / 20 for k in range(61)], "camera": [0.0],
              "lidar": [0.0], "table": [0.0], "cube": [0.5 + k / 4 for k in range(5)],      # 10 Hz, 20 Hz, 4 Hz
              "wheel": [k / 10 for k in range(21)]}                                         # 10 Hz
    parents = {"base": "world", "link1": "base", "camera": "link1", "lidar": "base", "table": "world", "cube": "table",
               "wheel": "base"}
    tree = {f: (parents[f], [(float(s), motion[f](s)) for s in stamps[f]]) for f in parents}
    kept = copy.deepcopy(tree)

    def true_pose(frame, t):                                   # T_world_frame from the motions themselves
        T = np.eye(4)
        while frame != "world":
            T, frame = motion[frame](t) @ T, parents[frame]
        return T

    def truth(target, source, t):
        return inv_T(true_pose(target, t)) @ true_pose(source, t)

    def call(target, source, t):
        try:
            result = fn(tree, target, source, t)
        except NotImplementedError:
            raise
        except ValueError as e:
            raise AssertionError(f"lookup(tree, {target!r}, {source!r}, {t}) raised ValueError: {e}. Every edge on "
                                 "that path covers t: a static edge (one stamp) is valid at every time, and an edge "
                                 "that is not between the two frames does not count") from None
        except Exception as e:
            raise AssertionError(f"lookup(tree, {target!r}, {source!r}, {t}) raised {type(e).__name__}: {e}") from None
        assert result is not None, "return T_target_source, a 4x4 transform"
        return np.asarray(result, dtype=float)

    # 1. At t = 1.0 every edge sits on a stamp: the walk of the tree alone.
    got = call("base", "link1", 1.0)
    assert got.shape == (4, 4), f"return a 4x4 transform, got shape {got.shape}"
    assert all(kept[f][0] == tree[f][0] and len(kept[f][1]) == len(tree[f][1]) and
               all(a == c and np.array_equal(b, d) for (a, b), (c, d) in zip(kept[f][1], tree[f][1]))
               for f in kept) and set(tree) == set(kept), "the tree was modified"
    T_bl = motion["link1"](1.0)
    if np.allclose(got, inv_T(T_bl)):
        raise AssertionError("lookup(tree, 'base', 'link1', 1.0) must be the stored pose of link1 in base at 1 s, "
                             "T_base_link1; you returned its inverse. The result maps coordinates in source to target")
    if np.allclose(got, motion["link1"](0.0)):
        raise AssertionError("lookup(tree, 'base', 'link1', 1.0) returned link1's first stamp, the pose at 0 s: take "
                             "every edge at the time t you are given")
    assert np.allclose(got, T_bl), (
        f"t = 1.0 is a stamp of every moving edge, so lookup(tree, 'base', 'link1', 1.0) must be the pose stored for "
        f"link1 at 1 s; yours is off by {np.abs(got - T_bl).max():.1e}. At a stamp the interpolation gives that "
        "stamp's pose, whichever of the two intervals around it you use")
    T_wb, T_lc = motion["base"](1.0), motion["camera"](1.0)
    got = call("world", "camera", 1.0)
    if np.allclose(got, T_lc @ T_bl @ T_wb):
        raise AssertionError("the edges are multiplied in the wrong order as you walk up: T_world_camera is "
                             "T_world_base @ T_base_link1 @ T_link1_camera, the parent's edge on the left")
    assert np.allclose(got, T_wb @ T_bl @ T_lc), (
        "the camera in the world at 1 s: the stored edges from the world down to the camera, in that order")
    got = call("camera", "lidar", 1.0)
    if np.allclose(got, T_bl @ T_lc @ motion["lidar"](1.0)):
        raise AssertionError("the target's side of the path must be inverted: T_camera_lidar = inv(T_base_camera) @ "
                             "T_base_lidar, so that the subscripts chain")
    assert np.allclose(got, truth("camera", "lidar", 1.0)), "the lidar seen from the camera at 1 s is wrong"
    assert np.allclose(call("camera", "camera", 1.0), np.eye(4)), "a frame seen from itself is the identity"
    corner = np.array([0.05, 0.05, 0.05])                      # the cube's corner, in the camera's frame
    got = call("camera", "cube", 1.0)
    want = transform_points(truth("camera", "cube", 1.0), corner)[0]
    if np.allclose(transform_points(inv_T(got), corner)[0], want):
        raise AssertionError("for frames on different branches you return T_source_target: the result must map "
                             "coordinates in source (the cube) to coordinates in target (the camera)")
    assert np.allclose(transform_points(got, corner)[0], want), (
        f"at 1 s the cube's corner should be at {want.round(4)} in the camera's frame; yours puts it at "
        f"{transform_points(got, corner)[0].round(4)}")

    # 2. Between stamps. One edge first: the cube, between its stamps at 1.25 and 1.5 s.
    got = call("table", "cube", 1.31)
    want = motion["cube"](1.31)
    R = got[:3, :3]
    if not np.allclose(R.T @ R, np.eye(3), atol=1e-9):
        raise AssertionError(f"at t = 1.31 the cube's orientation is not a rotation (R.T @ R differs from I by "
                             f"{np.abs(R.T @ R - np.eye(3)).max():.1e}): matrices interpolated entry by entry shrink. "
                             "Interpolate the orientation along the slerp path of its quaternions")
    if np.allclose(got, motion["cube"](1.25)) or np.allclose(got, motion["cube"](1.5)):
        raise AssertionError("at t = 1.31 the cube's edge holds the pose of one of its stamps (1.25 or 1.5 s): "
                             "between two stamps an edge moves on, so interpolate it")
    moved = np.linalg.norm(got[:3, 3] - want[:3, 3])
    turned = np.rad2deg(np.linalg.norm(log_so3(R @ want[:3, :3].T)))
    if moved < 1e-9 and 1e-7 < turned < 1.0:
        raise AssertionError(f"at t = 1.31 the cube's position is right and its orientation off by {turned:.4f}°: is "
                             "it the slerp of the two stamps' quaternions? A normalised straight line between them is "
                             "close, but turns at a changing rate")
    assert moved < 1e-9 and turned < 1e-7, (
        f"at t = 1.31 the cube's pose in the table's frame is off by {1000 * moved:.3f} mm and {turned:.4f}°. Check "
        "the fraction of the interval between the two stamps around t that t has covered (0.24 here), and that the "
        "position and the orientation both move by it")
    # The wheel turns through half a turn between its stamps at 1.5 and 1.6 s, where quat_from_R (which keeps w >= 0)
    # flips the sign of its quaternion: the quaternions of these two stamps have a negative dot product.
    got = call("base", "wheel", 1.53)
    want = motion["wheel"](1.53)
    turned = np.rad2deg(np.linalg.norm(log_so3(got[:3, :3] @ want[:3, :3].T)))
    if abs(turned - 108.0) < 0.5:
        raise AssertionError(
            f"at t = 1.53 the wheel's orientation is off by {turned:.1f}°, 360° times the fraction 0.3 that t has "
            "covered: the interpolation went the long way round. Between its stamps at 1.5 and 1.6 s the wheel turns "
            "through the half turn, where quat_from_R, which keeps w >= 0, flips the sign of the quaternion, so the "
            "two stamps' quaternions have a negative dot product. q and -q are the same rotation: flip one of them "
            "when their dot product is negative, as the slerp of Part 2 does")
    assert np.allclose(got, want, atol=1e-9), (
        f"at t = 1.53 the wheel's pose in the base's frame is off by up to {np.abs(got - want).max():.1e} (its "
        f"orientation by {turned:.4f}°): between 1.5 and 1.6 s it turns about its axle at a steady rate")

    # Then whole paths: base between 1.3 and 1.4 s, link1 between 1.35 and 1.4 s, the cube between 1.25 and 1.5 s.
    t = 1.37
    got = call("world", "camera", t)
    R = got[:3, :3]
    if not np.allclose(R.T @ R, np.eye(3), atol=1e-9):
        raise AssertionError(f"at t = {t} the orientation is not a rotation (R.T @ R differs from I by "
                             f"{np.abs(R.T @ R - np.eye(3)).max():.1e}): matrices interpolated entry by entry shrink. "
                             "Interpolate the orientation along the slerp path of its quaternions")
    want = truth("world", "camera", t)
    moved = np.linalg.norm(got[:3, 3] - want[:3, 3])
    turned = np.rad2deg(np.linalg.norm(log_so3(R @ want[:3, :3].T)))
    assert moved < 1e-9 and turned < 1e-7, (
        f"at t = {t} the camera's pose in the world is off by {1000 * moved:.3f} mm and {turned:.4f}°. Check the "
        "fraction of the interval between the two stamps around t that t has covered, and that the position and the "
        "orientation both move by it")
    for target, source in (("camera", "world"), ("camera", "cube"), ("lidar", "cube"), ("cube", "link1")):
        assert np.allclose(call(target, source, t), truth(target, source, t), atol=1e-9), (
            f"lookup(tree, {target!r}, {source!r}, {t}) is wrong")
    for t in (0.0, 2.0):                                       # the first and the last stamp are still known
        assert np.allclose(call("world", "base", t), motion["base"](t)), f"at t = {t}, a stamp of base, it is wrong"
    assert np.allclose(call("cube", "table", 0.5), inv_T(motion["cube"](0.5))), "at the cube's first stamp, 0.5 s"

    # 3. Static edges, and only the edges on the path.
    assert np.allclose(call("base", "lidar", 7.0), motion["lidar"](0.0)), (
        "the lidar's edge has one stamp: it is static, the same at every time")
    assert np.allclose(call("camera", "lidar", 2.5), truth("camera", "lidar", 2.5)), (
        "lookup(tree, 'camera', 'lidar', 2.5): the path is camera -> link1 -> base -> lidar")
    assert np.allclose(call("camera", "base", 0.2), inv_T(motion["link1"](0.2) @ T_lc))
    for target, source, t, edges in (("world", "base", 2.5, ["base"]), ("camera", "cube", 0.2, ["cube"]),
                                     ("cube", "world", 1.6, ["cube"]), ("camera", "lidar", 3.2, ["link1"]),
                                     ("world", "camera", -0.1, ["link1", "base"])):
        try:
            fn(tree, target, source, t)
        except ValueError as e:
            assert any(edge in str(e) for edge in edges), (
                f"lookup(tree, {target!r}, {source!r}, {t}) raised ValueError, but its message ({str(e)!r}) does not "
                f"name the frame whose edge has no data then ({' or '.join(map(repr, edges))})")
            continue
        except NotImplementedError:
            raise
        except Exception as e:
            raise AssertionError(f"lookup(tree, {target!r}, {source!r}, {t}): raise ValueError, not "
                                 f"{type(e).__name__}: {e}") from None
        raise AssertionError(f"lookup(tree, {target!r}, {source!r}, {t}): the edge of {edges[0]!r} has no data at "
                             f"t = {t} s, so the lookup must raise ValueError instead of extrapolating")
    for name in ("gripper", "World"):
        try:
            fn(tree, "camera", name, 1.0)
        except KeyError:
            continue
        except NotImplementedError:
            raise
        except Exception as e:
            raise AssertionError(f"a frame that is not in the tree ({name!r}) must raise KeyError, not "
                                 f"{type(e).__name__}") from None
        raise AssertionError(f"a frame that is not in the tree ({name!r}) must raise a KeyError")
    rng = np.random.default_rng(0)
    names = ["world"] + list(tree)
    for _ in range(20):
        a, b, c = rng.choice(names, 3)
        t = float(rng.uniform(0.5, 1.5))
        assert np.allclose(call(a, b, t) @ call(b, c, t), call(a, c, t)), (
            f"T_{a}_{b} @ T_{b}_{c} != T_{a}_{c} at t = {t:.3f}")
    assert all(kept[f][0] == tree[f][0] and all(np.array_equal(b, d) for (_, b), (_, d) in zip(kept[f][1], tree[f][1]))
               for f in kept), "the tree was modified"
""",
    [r"""Two things are new on top of a walk up the tree: every edge is now a function of time, and only the edges
between the two frames count. Write a helper for one edge's pose at `t` first, and think about where the walks
up from `target` and from `source` should stop.""",
     r"""One edge at `t`: a single stamp is the pose itself; otherwise take the two stamps $t_0 \le t \le t_1$ around
`t` and $s = (t - t_0) / (t_1 - t_0)$; the position is `(1 - s) * p0 + s * p1`, the orientation
`R_from_quat(slerp(quat_from_R(R0), quat_from_R(R1), s))`, and a `t` outside the stamps raises `ValueError`.
`slerp` goes the shorter way round: $\mathbf q$ and $-\mathbf q$ are the same rotation, so when the two quaternions
have a negative dot product it flips one of them (a slerp of your own must do the same). For the path, list the
frames from each frame up to the root: the first frame of the source's list that is also in the target's list is
where both walks stop.""",
     r"""`T_up(frame, stop)`: `T = np.eye(4)`; while `frame != stop`: `parent, stamped = tree[frame]`,
`T = pose_at(frame, stamped) @ T`, `frame = parent`; return `T`. The answer is
`inv_T(T_up(target, shared)) @ T_up(source, shared)`. To find the stamps around `t`,
`np.searchsorted(times, t)` is the index of the first stamp at or after `t`."""],
    r"""
def lookup(tree, target, source, t):
    def pose_at(frame, stamped):                                       # the edge of `frame` at time t
        if len(stamped) == 1:
            return stamped[0][1]                                       # one stamp: a static edge, valid at every time
        times = [stamp for stamp, _ in stamped]
        if not times[0] <= t <= times[-1]:
            raise ValueError(f"the edge of {frame!r} is known from {times[0]} s to {times[-1]} s, not at {t} s")
        k = max(1, int(np.searchsorted(times, t)))                     # the stamps k - 1 and k lie around t
        (t0, T0), (t1, T1) = stamped[k - 1], stamped[k]
        s = (t - t0) / (t1 - t0)                                       # the fraction of the interval t has covered
        R = R_from_quat(slerp(quat_from_R(T0[:3, :3]), quat_from_R(T1[:3, :3]), s))
        return make_T(R, (1 - s) * T0[:3, 3] + s * T1[:3, 3])          # slerp for the turn, a line for the shift

    def up(frame):                                                     # the frame, its parent, ..., "world"
        frames = [frame]
        while frame != "world":
            frame = tree[frame][0]                                     # an unknown name raises KeyError here
            frames.append(frame)
        return frames

    def T_up(frame, stop):                                             # T_stop_frame, from the edges between them
        T = np.eye(4)
        while frame != stop:
            parent, stamped = tree[frame]
            T = pose_at(frame, stamped) @ T
            frame = parent
        return T

    above_target = up(target)
    shared = next(frame for frame in up(source) if frame in above_target)   # where the two walks meet
    return inv_T(T_up(target, shared)) @ T_up(source, shared)
""", "lookup")
