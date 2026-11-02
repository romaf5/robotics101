"""Practice · Part 11 · State estimation: six tasks, from fusing two sensors to an EKF that works out which landmark
it is looking at."""
from common import md, code, practice_cells

PART = 11
CELLS = []

CELLS.append(md(r"""
---
# Part 11 · State estimation

**What Part 11 taught** (`03_planning_and_estimation.ipynb`, Part 11): a robot keeps a **belief**, and every filter
maintains it with two steps, **predict** (the belief shifts and widens) and **update** (it is multiplied by the
likelihood of the measurement and narrows). For Gaussians, predict adds variances and update adds precisions;
the Kalman filter is `kf_predict` ($\mu \leftarrow A\mu + Bu$, $P \leftarrow APA^\top + Q$) and `kf_update`
(innovation $y = z - H\mu$, $S = HPH^\top + R$, gain $K = PH^\top S^{-1}$). The **EKF** runs the same equations
on the Jacobians of a non-linear model, here the unicycle (`unicycle_step`, pose $(x, y, \theta)$, input
$(v, \omega)$) and its range-bearing sensor (`range_bearing`, `range_bearing_jacobian`). **NEES** $e^\top P^{-1} e$
checks a filter's honesty against the truth, and the squared Mahalanobis distance of the innovation
$y^\top S^{-1} y$ (NIS) checks it without the truth and **gates** outliers (9.21 for two components, 1%). A
**particle filter** moves every particle with its own noise (`pf_predict`), weights it by the likelihood
(`pf_weights`), and resamples (`systematic_resample`) when the effective sample size falls under $N/2$.

Conventions, as in the main notebook: headings in radians, counter-clockwise from the world's x axis; a bearing is
relative to the robot's heading, positive to the left, and every difference of angles is wrapped with
`wrap_angle`. The world is the 10 m × 10 m room with the six `LANDMARKS`.
"""))

CELLS.append(code(r"""
from r101.geometry import wrap_angle
from r101.kinematics import numeric_jacobian
from r101.estimation import (kf_predict, kf_update, ekf_predict, ekf_update, unicycle_jacobians,
                             range_bearing_jacobian, pf_weights, systematic_resample, effective_sample_size,
                             pf_estimate, nees)
from r101.envs.unicycle import unicycle_step, range_bearing, LANDMARKS, drive, observe, figure_eight

def offset_range_bearing(x, landmark, offset):
    '''Range and bearing [r, phi] of a landmark seen by a sensor mounted at `offset` = (a, b) in the robot's frame
    (a metres forward, b to the left), facing the way the robot faces.'''
    c, s = np.cos(x[2]), np.sin(x[2])
    dx, dy = landmark[0] - x[0], landmark[1] - x[1]
    d = np.array([c * dx + s * dy - offset[0], -s * dx + c * dy - offset[1]])     # the landmark in the sensor's frame
    return np.array([np.hypot(d[0], d[1]), np.arctan2(d[1], d[0])])

print("tools: kf_predict, kf_update, ekf_predict, ekf_update, pf_weights, systematic_resample, ... offset_range_bearing")
"""))

# ------------------------------------------------------------------------------------------------------ P11.1
CELLS += practice_cells("P11.1", "Two sensors that disagree", 1, "implement",
    r"""
A robot's position is measured by several independent sensors at once: a GPS that is good to a metre in every
direction, an ultra-wideband beacon that measures well along one axis only, a camera that sees a marker. Each
reports a position $z_i$ with its own covariance $R_i$, and the covariances are **full matrices**, not single
numbers. Write `fuse(zs, Rs)`, the single Gaussian that combines all of them: the product of the Gaussians
$\mathcal N(z_i, R_i)$ (Exercise 11.1, with matrices).

* **Receives** `zs`, a list of measurements (arrays of length $m$), and `Rs`, a list of their $m \times m$
  covariance matrices (symmetric, positive definite), in the same order. One measurement or many.
* **Returns** `(z, R)`: the fused mean (length $m$) and its covariance ($m \times m$).

The tests also compare your answer with `kf_update` run once per sensor, a different route to the same Gaussian;
`kf_predict` and `kf_update` are switched off while your function runs.
""",
    r"""
def fuse(zs, Rs):
    # YOUR CODE HERE: return (z, R)
    raise NotImplementedError
""",
    r"""
def _tests(fn):
    import r101.estimation as estimation
    def refuse(*args, **kwargs):
        raise AssertionError("kf_predict and kf_update are switched off while fuse runs: combine the Gaussians directly")

    def run(zs, Rs):
        zs, Rs = [np.array(z, dtype=float) for z in zs], [np.array(R, dtype=float) for R in Rs]
        kept = ([z.copy() for z in zs], [R.copy() for R in Rs])
        space = getattr(fn, "__globals__", globals())                 # the namespace the function looks names up in
        saved = space.get("kf_update"), space.get("kf_predict"), estimation.kf_update, estimation.kf_predict
        space["kf_update"] = space["kf_predict"] = estimation.kf_update = estimation.kf_predict = refuse
        try:
            out = fn(zs, Rs)
        finally:
            space["kf_update"], space["kf_predict"], estimation.kf_update, estimation.kf_predict = saved
        assert out is not None and len(out) == 2, "return a pair (z, R)"
        z, R = np.asarray(out[0], dtype=float), np.asarray(out[1], dtype=float)
        m = len(zs[0])
        assert z.shape == (m,) and R.shape == (m, m), f"shapes: expected z ({m},) and R ({m}, {m}), got {z.shape} and {R.shape}"
        assert all(np.array_equal(a, b) for a, b in zip(zs + Rs, kept[0] + kept[1])), "an input array was modified"
        return z, R

    z, R = run([[0.0, 0.0], [2.0, 2.0]], [np.eye(2), np.eye(2)])
    assert np.all(np.isfinite(z)) and np.all(np.isfinite(R)), (
        "the result is not finite: the precision of a covariance is its matrix inverse np.linalg.inv(R), not 1 / R, "
        "which divides by the zeros off the diagonal")
    assert not np.allclose(R, 2 * np.eye(2)), (
        "two sensors with covariance I gave R = 2 I: either the covariances were added (the rule for a sum of two "
        "random quantities: predict), or this is the sum of the precisions, not yet inverted. Two measurements of the "
        "same thing add their precisions: R = (R1⁻¹ + R2⁻¹)⁻¹")
    assert not np.allclose(R, np.eye(2)), "two equally good sensors must make you more certain than either: R halves"
    assert np.allclose(R, np.eye(2) / 2) and np.allclose(z, [1.0, 1.0]), "two equal sensors: the mean half-way, R halved"
    gps_x, gps_y = [1.0, 5.0], [3.0, 2.0]                           # one sensor is sharp in x, the other in y
    R_x, R_y = np.diag([0.01, 4.0]), np.diag([4.0, 0.01])
    z, R = run([gps_x, gps_y], [R_x, R_y])
    if np.allclose(z, [2.0, 3.5]):
        raise AssertionError("that is the plain average of the two readings. Each must count in proportion to its "
                             "precision R⁻¹, and here each sensor is precise along a different axis")
    if np.allclose(z, [2.995, 4.993], atol=2e-3):
        raise AssertionError("the weights are the wrong way round: each reading was weighted by its covariance. A "
                             "reading counts in proportion to its precision R⁻¹, so the sharp sensor dominates")
    assert np.allclose(z, [1.00499, 2.00748], atol=1e-5), (
        f"the x-sharp sensor says x = 1, the y-sharp one y = 2: expected about (1.005, 2.007), got {z.round(4)}")
    assert np.allclose(np.diag(R), 1 / 100.25), f"the fused variances are 1 / (100 + 0.25) in both x and y, got {np.diag(R)}"
    correlated = [np.array([[1.0, 0.9], [0.9, 1.0]]), np.array([[1.0, -0.9], [-0.9, 1.0]])]   # two tilted ellipses
    z, R = run([[0.0, 0.0], [1.0, 0.0]], correlated)
    mu, P, _ = kf_update(np.zeros(2), correlated[0], np.array([1.0, 0.0]), np.eye(2), correlated[1])
    if np.allclose(R, np.diag([0.5, 0.5])) or not np.allclose(R, P, atol=1e-9):
        raise AssertionError(f"two tilted error ellipses (correlations +0.9 and -0.9): expected R =\n{P.round(4)}\ngot\n"
                             f"{R.round(4)}\nA precision is the matrix inverse np.linalg.inv(R), not 1 / R entry by entry")
    assert np.allclose(z, mu), f"two tilted error ellipses: expected z = {mu.round(4)}, got {z.round(4)}"
    rng = np.random.default_rng(0)
    for m, count in [(3, 4), (2, 1)]:
        zs = [rng.normal(size=m) for _ in range(count)]
        Rs = [(lambda L: L @ L.T + 0.1 * np.eye(m))(rng.normal(size=(m, m))) for _ in range(count)]
        z, R = run(zs, Rs)
        mu, P = zs[0], Rs[0]
        for zi, Ri in zip(zs[1:], Rs[1:]):                           # the Kalman route: one update per sensor
            mu, P, _ = kf_update(mu, P, zi, np.eye(m), Ri)
        assert np.allclose(z, mu) and np.allclose(R, P), f"{count} sensors of dimension {m}: the result differs from kf_update's"
""",
    [r"""Exercise 11.1 did this in one dimension. What added up there when two Gaussians were multiplied, and how was
the mean weighted? What is the matrix version of that quantity?""",
     r"""In 1-D the precisions $1/v_i$ add, and the mean is the precision-weighted average. With matrices the
precision is the inverse covariance $R_i^{-1}$, and the same two sentences hold:
$R = \big(\sum_i R_i^{-1}\big)^{-1}$ and $z = R \sum_i R_i^{-1} z_i$. The inverse is `np.linalg.inv`, a matrix
inverse: `1 / R` would invert each entry, which is wrong as soon as an ellipse is tilted."""],
    r"""
def fuse(zs, Rs):
    precisions = [np.linalg.inv(np.asarray(R, dtype=float)) for R in Rs]
    R = np.linalg.inv(sum(precisions))                                   # precisions add (matrix inverses, not 1 / R)
    z = R @ sum(W @ np.asarray(zi, dtype=float) for W, zi in zip(precisions, zs))   # each reading weighted by R_i⁻¹
    return z, R
""", "fuse")

# ------------------------------------------------------------------------------------------------------ P11.2
CELLS += practice_cells("P11.2", "A sensor that is not at the centre", 2, "derive and verify",
    r"""
The robot's range-bearing sensor is not at the point the filter tracks: it is bolted `offset` = $(a, b)$ in front
of and to the left of the robot's centre (in the robot's frame), facing forward. `offset_range_bearing(x,
landmark, offset)` (in the cell above) is its measurement model: the landmark is first written in the sensor's
frame, $d = R(\theta)^\top (l - p) - (a, b)$, then $z = (|d|, \operatorname{atan2}(d_y, d_x))$.

Derive the $2 \times 3$ Jacobian $H = \partial z / \partial (x, y, \theta)$ on paper and write
`offset_sensor_jacobian(x, landmark, offset)`, with a formula (no finite differences inside).

* **Receives** a pose `x = [x, y, theta]`, a `landmark` $(l_x, l_y)$ and the `offset` $(a, b)$.
* **Returns** $H$, a `(2, 3)` array: rows range and bearing, columns $x$, $y$, $\theta$.

Before you start: should the offset change the column of $\theta$? Turn on the spot and think about where a
sensor 30 cm in front of the centre goes. `numeric_jacobian` (Part 4's central differences) is there for you to
check against while you work; the tests compare with it, and switch it off (and count the calls of
`offset_range_bearing`) while your function runs.
""",
    r"""
def offset_sensor_jacobian(x, landmark, offset):
    # YOUR CODE HERE: a (2, 3) array, from a formula
    raise NotImplementedError
""",
    r"""
def _tests(fn):
    import r101.kinematics as kinematics
    def refuse(*args, **kwargs):
        raise AssertionError("numeric_jacobian is switched off here: derive H on paper and write the formula")
    calls, space = [], getattr(fn, "__globals__", globals())        # the namespace the function looks names up in
    model = offset_range_bearing

    def run(x, landmark, offset):
        saved = space.get("numeric_jacobian"), kinematics.numeric_jacobian, space.get("offset_range_bearing")
        space["numeric_jacobian"] = kinematics.numeric_jacobian = refuse
        space["offset_range_bearing"] = lambda *a: calls.append(1) or model(*a)
        try:
            H = fn(np.array(x, dtype=float), np.array(landmark, dtype=float), np.array(offset, dtype=float))
        finally:
            space["numeric_jacobian"], kinematics.numeric_jacobian, space["offset_range_bearing"] = saved
        assert len(calls) <= 1, (f"offset_range_bearing was called {len(calls)} times for one Jacobian: that is finite "
                                 "differences. Derive H on paper and write the formula")
        calls.clear()
        assert H is not None, "return the Jacobian, a (2, 3) array"
        H = np.asarray(H, dtype=float)
        assert H.shape == (2, 3), f"two measurements (range, bearing) by three pose components: (2, 3), got {H.shape}"
        return H

    x, landmark = np.array([1.0, 2.0, 0.6]), np.array([4.0, 5.0])
    offset = np.array([0.3, -0.1])
    H = run(x, landmark, offset)
    want = numeric_jacobian(lambda p: offset_range_bearing(p, landmark, offset), x)
    if np.allclose(H, range_bearing_jacobian(x, landmark), atol=1e-6):
        raise AssertionError("that is the Jacobian for a sensor at the centre. When the robot turns, a sensor 30 cm in "
                             "front of the centre moves sideways, so its range and bearing change with theta in a "
                             "way that depends on the offset")
    assert np.allclose(H[:, :2], want[:, :2], atol=1e-6), (
        f"the x and y columns differ from finite differences:\nexpected\n{want[:, :2].round(5)}\ngot\n{H[:, :2].round(5)}")
    if np.allclose(H[:, 2], -want[:, 2], atol=1e-6):
        raise AssertionError("the theta column has the wrong sign: d = R(theta)ᵀ (l - p) - offset, and the derivative of "
                             "R(theta)ᵀ is [[-sin, cos], [-cos, -sin]]")
    assert np.allclose(H[:, 2], want[:, 2], atol=1e-6), (
        f"the theta column differs from finite differences: expected {want[:, 2].round(5)}, got {H[:, 2].round(5)}")
    H = run(x, landmark, [0.0, 0.0])
    assert np.allclose(H, range_bearing_jacobian(x, landmark), atol=1e-9), (
        "with no offset the sensor is at the centre, and H must be Part 11's range_bearing_jacobian")
    rng = np.random.default_rng(0)
    for _ in range(20):
        x = np.r_[rng.uniform(0, 10, 2), rng.uniform(-np.pi, np.pi)]
        landmark = rng.uniform(0, 10, 2)
        if np.linalg.norm(landmark - x[:2]) < 1.0:
            continue
        offset = rng.uniform(-0.4, 0.4, 2)
        H, want = run(x, landmark, offset), numeric_jacobian(lambda p: offset_range_bearing(p, landmark, offset), x)
        assert np.allclose(H, want, atol=1e-6), (
            f"pose {x.round(2)}, landmark {landmark.round(2)}, offset {offset.round(2)}: H differs from finite "
            f"differences by {np.abs(H - want).max():.1e}")
""",
    [r"""Use the chain rule through $d$: $H = \frac{\partial z}{\partial d}\,\frac{\partial d}{\partial x}$. The first
factor is the range-bearing Jacobian of a point $d$ seen from the origin (2×2); the second says how the
landmark's position in the sensor's frame changes with the pose (2×3).""",
     r"""$\partial(|d|, \operatorname{atan2}(d_y, d_x))/\partial d = \begin{pmatrix} d_x/r & d_y/r \\ -d_y/r^2 & d_x/r^2
\end{pmatrix}$. With $c, s = \cos\theta, \sin\theta$ and $(\Delta_x, \Delta_y) = l - p$: $d_x = c\Delta_x + s\Delta_y
- a$ and $d_y = -s\Delta_x + c\Delta_y - b$. Differentiate each by $x$, $y$ and $\theta$.""",
     r"""$\partial d/\partial(x, y, \theta) = \begin{pmatrix} -c & -s & -s\Delta_x + c\Delta_y \\ s & -c & -c\Delta_x -
s\Delta_y \end{pmatrix}$, and $H$ is the product of the two matrices. (The offset enters through $d$ in the first
factor: the $\theta$ column of the product is $(d_y + b, -(d_x + a))$ pushed through it.)"""],
    r"""
def offset_sensor_jacobian(x, landmark, offset):
    cos_t, sin_t = np.cos(x[2]), np.sin(x[2])
    lx, ly = landmark[0] - x[0], landmark[1] - x[1]
    d = np.array([cos_t * lx + sin_t * ly - offset[0], -sin_t * lx + cos_t * ly - offset[1]])   # in the sensor frame
    q = d @ d
    r = np.sqrt(q)
    dz_dd = np.array([[d[0] / r, d[1] / r],                                     # range-bearing of the point d
                      [-d[1] / q, d[0] / q]])
    dd_dx = np.array([[-cos_t, -sin_t, -sin_t * lx + cos_t * ly],               # how d moves with the pose
                      [sin_t, -cos_t, -cos_t * lx - sin_t * ly]])
    return dz_dd @ dd_dx                                                        # the chain rule
""", "offset_sensor_jacobian")

# ------------------------------------------------------------------------------------------------------ P11.3
CELLS += practice_cells("P11.3", "The tracker that runs ahead", 2, "debug",
    r"""
A colleague's Kalman filter tracks a person walking across a room from a camera that reports their position.
The state is $(x, y, v_x, v_y)$ with a constant-velocity model and random accelerations, and the camera reads
$(x, y)$. The filter is wrong in two ways that only show in the numbers: its covariance stops being a covariance,
and on a person walking at constant speed it settles a step *ahead* of them. The function has **two bugs**.
Delete its first line, run the tests, then find and fix both.

* **Receives** the readings `zs` (one row $(x, y)$ per step), `dt`, the acceleration noise `sigma_a` (m/s²), the
  camera noise `sigma_z` (m), and the first belief `mu0`, `P0`.
* **Returns** `(means, covs)`: the belief after each step's update, shapes `(T, 4)` and `(T, 4, 4)`. Each step is
  one predict, then one update with that step's reading. The tests compare with `kf_predict` and `kf_update`,
  which are switched off while your function runs.
""",
    r"""
def track(zs, dt, sigma_a, sigma_z, mu0, P0):
    raise NotImplementedError("delete this line, run the tests, then find and fix the two bugs below")
    A = np.eye(4)
    A[0, 2] = A[1, 3] = dt                                         # positions advance by velocity times dt
    G = np.array([[dt**2 / 2, 0.0], [0.0, dt**2 / 2], [dt, 0.0], [0.0, dt]])
    Q = sigma_a**2 * G @ G.T                                       # random accelerations held for one step
    H = np.eye(2, 4)                                               # the camera reads x and y
    R = sigma_z**2 * np.eye(2)
    mu, P = np.array(mu0, dtype=float), np.array(P0, dtype=float)
    means, covs = [], []
    for z in zs:
        y = z - H @ mu                                             # innovation
        mu = A @ mu                                                # predict
        P = A @ P @ A + Q
        S = H @ P @ H.T + R                                        # update
        K = P @ H.T @ np.linalg.inv(S)
        mu = mu + K @ y
        P = (np.eye(4) - K @ H) @ P
        means.append(mu)
        covs.append(P)
    return np.array(means), np.array(covs)
""",
    r"""
def _tests(fn):
    dt, sigma_a, sigma_z = 0.1, 0.5, 0.3
    walker = np.array([0.0, 0.0, 1.0, 0.5])                          # 1 m/s along x, 0.5 m/s along y
    truth = np.array([walker + np.r_[k * dt * walker[2:], 0.0, 0.0] for k in range(1, 201)])
    mu0, P0 = walker.copy(), np.diag([1e-4] * 4)
    import r101.estimation as estimation
    def refuse(*args, **kwargs):
        raise AssertionError("kf_predict and kf_update are switched off while track runs: fix the colleague's code")
    space = getattr(fn, "__globals__", globals())                     # the namespace the function looks names up in
    def call(*args):
        saved = space.get("kf_update"), space.get("kf_predict"), estimation.kf_update, estimation.kf_predict
        space["kf_update"] = space["kf_predict"] = estimation.kf_update = estimation.kf_predict = refuse
        try:
            return fn(*args)
        finally:
            space["kf_update"], space["kf_predict"], estimation.kf_update, estimation.kf_predict = saved
    result = call(truth[:, :2].copy(), dt, sigma_a, sigma_z, mu0.copy(), P0.copy())
    assert result is not None and len(result) == 2, "return (means, covs)"
    means, covs = np.asarray(result[0], dtype=float), np.asarray(result[1], dtype=float)
    assert means.shape == (200, 4) and covs.shape == (200, 4, 4), (
        f"200 readings: means (200, 4) and covs (200, 4, 4), got {means.shape} and {covs.shape}")
    for k, P in enumerate(covs[:5]):
        if not np.allclose(P, P.T, atol=1e-12):
            raise AssertionError(
                f"after step {k + 1} the covariance is not symmetric (P[0, 2] = {P[0, 2]:.5f}, P[2, 0] = {P[2, 0]:.5f}): "
                "a covariance carried through the model A must stay symmetric. Which product of the predict step "
                "is not symmetric for a matrix A that is not?")
        assert np.all(np.linalg.eigvalsh((P + P.T) / 2) > 0), f"after step {k + 1} the covariance is not positive definite"
    offset = means[-1, :2] - truth[-1, :2]
    if np.allclose(offset, dt * walker[2:], atol=1e-3):
        raise AssertionError(
            f"a walker at a constant (1, 0.5) m/s, perfect readings, a perfect first belief: the estimate settles "
            f"{offset.round(3)} m away from them, exactly one step ahead. Compare the reading with the mean it is "
            "meant to correct: which mean is it, the one from before the predict or after?")
    assert np.allclose(means[-1], truth[-1], atol=1e-6), (
        f"with perfect readings of a walker at constant speed the estimate must stay on them; it ends at "
        f"{means[-1].round(4)}, the truth is {truth[-1].round(4)}")
    rng = np.random.default_rng(0)                                   # a noisy walk: compare with the package's filter
    A = np.eye(4); A[0, 2] = A[1, 3] = dt
    G = np.array([[dt**2 / 2, 0.0], [0.0, dt**2 / 2], [dt, 0.0], [0.0, dt]])
    x, zs = np.array([0.0, 0.0, 1.0, 0.5]), []
    for _ in range(150):
        x = A @ x + G @ rng.normal(0.0, sigma_a, 2)
        zs.append(x[:2] + rng.normal(0.0, sigma_z, 2))
    zs = np.array(zs)
    means, covs = (np.asarray(a, dtype=float) for a in call(zs.copy(), dt, sigma_a, sigma_z, np.zeros(4), np.diag([1.0, 1.0, 4.0, 4.0])))
    mu, P = np.zeros(4), np.diag([1.0, 1.0, 4.0, 4.0])
    for k, z in enumerate(zs):
        mu, P = kf_predict(mu, P, A, sigma_a**2 * G @ G.T)
        mu, P, _ = kf_update(mu, P, z, np.eye(2, 4), sigma_z**2 * np.eye(2))
        assert np.allclose(covs[k], P, atol=1e-8), (
            f"on a noisy walk, the covariance after step {k + 1} differs from kf_predict followed by kf_update:\n"
            f"{covs[k].round(5)}\ninstead of\n{P.round(5)}\nThe predict step is P <- A P Aᵀ + Q, exactly")
        assert np.allclose(means[k], mu, atol=1e-8), (
            f"on a noisy walk, the mean after step {k + 1} differs from kf_predict followed by kf_update: "
            f"{means[k].round(4)} instead of {mu.round(4)}")
""",
    [r"""Delete the first line and run the tests. The first message is about the covariance: write out the predict
step of 11.2 and compare it, symbol by symbol, with the code. The second is about the order of the steps: which
mean does the update correct?""",
     r"""Bug 1: `A @ P @ A` should be `A @ P @ A.T`; A is not symmetric (it has $dt$ above the diagonal only), so the
product without the transpose is not even symmetric. Bug 2: the innovation is computed before the predict, so it
compares the reading with last step's mean and adds the motion of this step a second time.""",
     r"""Move `y = z - H @ mu` below the predict (after `mu = A @ mu` and the new `P`), and write
`P = A @ P @ A.T + Q`."""],
    r"""
def track(zs, dt, sigma_a, sigma_z, mu0, P0):
    A = np.eye(4)
    A[0, 2] = A[1, 3] = dt                                         # positions advance by velocity times dt
    G = np.array([[dt**2 / 2, 0.0], [0.0, dt**2 / 2], [dt, 0.0], [0.0, dt]])
    Q = sigma_a**2 * G @ G.T                                       # random accelerations held for one step
    H = np.eye(2, 4)                                               # the camera reads x and y
    R = sigma_z**2 * np.eye(2)
    mu, P = np.array(mu0, dtype=float), np.array(P0, dtype=float)
    means, covs = [], []
    for z in zs:
        mu = A @ mu                                                # predict
        P = A @ P @ A.T + Q                                        # bug 1: A P Aᵀ, the covariance of A x
        y = z - H @ mu                                             # bug 2: the innovation of the predicted mean
        S = H @ P @ H.T + R                                        # update
        K = P @ H.T @ np.linalg.inv(S)
        mu = mu + K @ y
        P = (np.eye(4) - K @ H) @ P
        means.append(mu)
        covs.append(P)
    return np.array(means), np.array(covs)
""", "track")

# ------------------------------------------------------------------------------------------------------ P11.4
CELLS += practice_cells("P11.4", "The particles that stopped resampling", 3, "debug",
    r"""
A colleague's particle filter tracks the unicycle of 11.4 from a known start, and loses it within half a
minute. Its weights are computed with `pf_weights` and its estimate with `pf_estimate`, both correct; the loop
around them has **two bugs**, and the second shows only once the first is fixed. Delete the first line, run
the tests, then find and fix both.

* **Receives** the initial `particles` (an `(N, 3)` array of poses), the commands `U` (one $(v, \omega)$ per step),
  the readings `Z` (for each step, a list of `(landmark index, z)` pairs as `observe` returns them), the
  `landmarks`, `dt`, the filter's `motion_noise` $(\sigma_v, \sigma_\omega)$, the measurement covariance `R` and a
  generator `rng`.
* **Returns** `(estimates, particles, weights)`: the estimate after each step (`(T, 3)`), and the final cloud
  and weights. It must not modify the array of particles it is given.
* Each step: move every particle with its own noisy copy of the command, weight by every reading, take the
  estimate, and resample (weights reset to $1/N$) when the effective sample size is below $N/2$.
""",
    r"""
def run_particle_filter(particles, U, Z, landmarks, dt, motion_noise, R, rng):
    raise NotImplementedError("delete this line, run the tests, then find and fix the two bugs below")
    N = len(particles)
    particles, weights = particles.copy(), np.full(N, 1.0 / N)
    estimates = []
    for u, readings in zip(U, Z):
        u_noisy = u + rng.normal(0.0, motion_noise)                   # predict: the wheels slip
        particles = unicycle_step(particles, u_noisy, dt)
        for index, z in readings:                                     # update: one reading at a time
            weights, _ = pf_weights(particles, weights, z, landmarks[index], R)
        estimates.append(pf_estimate(particles, weights))
        if effective_sample_size(weights) < N / 2:                    # resample when the weight sits on a few
            systematic_resample(particles, weights, rng)
            weights = np.full(N, 1.0 / N)
    return np.array(estimates), particles, weights
""",
    r"""
def _tests(fn):
    dt, steps, x0 = 0.1, 300, np.array([5.0, 5.0, 0.0])
    U = figure_eight(steps, dt)
    world = np.random.default_rng(7)
    X = drive(x0, U, dt, np.array([0.1, 0.1]), world)                  # the true robot, slipping
    Z = [observe(X[k + 1], LANDMARKS, np.array([0.1, 0.03]), world, max_range=3.0) for k in range(steps)]
    particles = x0 + np.random.default_rng(3).normal(0.0, [0.05, 0.05, 0.03], size=(1000, 3))
    kept = particles.copy()
    result = fn(particles, U, Z, LANDMARKS, dt, np.array([0.2, 0.2]), np.diag([0.2, 0.06]) ** 2, np.random.default_rng(1))
    assert result is not None and len(result) == 3, "return (estimates, particles, weights)"
    estimates, cloud, weights = (np.asarray(a, dtype=float) for a in result)
    assert np.array_equal(particles, kept), "the particles passed in were modified: work on a copy"
    assert estimates.shape == (steps, 3), f"one estimate per step: shape ({steps}, 3), got {estimates.shape}"
    assert cloud.shape == (1000, 3) and weights.shape == (1000,), "return the final (N, 3) cloud and its N weights"
    assert np.isclose(weights.sum(), 1.0), "the weights must sum to 1"
    error = np.linalg.norm(estimates[:, :2] - X[1:, :2], axis=1)
    spread = np.sqrt(weights @ np.sum((cloud[:, :2] - estimates[-1, :2]) ** 2, axis=1))
    distinct = len(np.unique(cloud, axis=0))
    if effective_sample_size(weights) < 5:
        raise AssertionError(
            f"at the end the effective sample size is {effective_sample_size(weights):.1f} of 1000: nearly all the weight "
            "sits on one or two particles. Resample (and reset the weights to 1/N) whenever it drops below N / 2")
    if spread > 0.3:
        raise AssertionError(
            f"after 30 s the cloud is spread over {spread:.2f} m (weighted rms distance from its mean) although "
            f"landmarks were in view most of the time; the estimate is {error[-1]:.2f} m off. The weights are reset "
            "to 1/N at every resampling: are the particles actually replaced by the resampled set?")
    if spread < 0.005 or distinct < 50:
        raise AssertionError(
            f"the cloud has collapsed to {distinct} distinct poses, {spread * 1000:.1f} mm across, and the estimate is "
            f"{error[-1]:.2f} m off: resampling copies particles, and only the motion noise of the predict step can "
            "spread the copies apart again. Does every particle get its own draw of the noise?")
    assert error[-100:].mean() < 0.1, (
        f"over the last 10 s the estimate is {error[-100:].mean():.2f} m off on average; a working filter stays within "
        "a few centimetres here")
""",
    [r"""Delete the first line and run the tests: the first message describes the cloud. Print, after the resampling
line, whether `particles` has changed (`np.unique(particles, axis=0)` counts distinct poses: after a resampling
there should be far fewer than N).""",
     r"""Bug 1: `systematic_resample` returns a new array and the code throws it away, so the weights are reset to
$1/N$ without the particles being replaced: every resampling forgets what the measurements said. Bug 2 shows once
that is fixed: `rng.normal(0.0, motion_noise)` draws **one** noise for the whole cloud, so the copies made by
resampling move together for ever.""",
     r"""`particles = systematic_resample(particles, weights, rng)`, and
`u_noisy = u + rng.normal(0.0, motion_noise, size=(N, 2))` (one row of noise per particle; `unicycle_step` is
batched over the rows)."""],
    r"""
def run_particle_filter(particles, U, Z, landmarks, dt, motion_noise, R, rng):
    N = len(particles)
    particles, weights = particles.copy(), np.full(N, 1.0 / N)
    estimates = []
    for u, readings in zip(U, Z):
        u_noisy = u + rng.normal(0.0, motion_noise, size=(N, 2))      # bug 2: every particle its own noise
        particles = unicycle_step(particles, u_noisy, dt)
        for index, z in readings:
            weights, _ = pf_weights(particles, weights, z, landmarks[index], R)
        estimates.append(pf_estimate(particles, weights))
        if effective_sample_size(weights) < N / 2:
            particles = systematic_resample(particles, weights, rng)  # bug 1: keep the resampled set
            weights = np.full(N, 1.0 / N)
    return np.array(estimates), particles, weights
""", "run_particle_filter")

# ------------------------------------------------------------------------------------------------------ P11.5
CELLS += practice_cells("P11.5", "Sigma points instead of a tangent", 3, "implement",
    r"""
11.5 showed the EKF's banana: pushed through a curved model, a Gaussian's mean and covariance cannot be read off
a tangent. "On a real robot" mentioned the alternative, the **unscented transform**: push a handful of carefully
chosen points through the true function and measure the mean and covariance of what comes out. For a belief
$\mathcal N(\mu, P)$ in $n$ dimensions and a parameter $\kappa$ (with $n + \kappa > 0$), the $2n + 1$ **sigma
points** are

$$\mathcal X_0 = \mu, \qquad \mathcal X_{\pm i} = \mu \pm \text{(column } i \text{ of } L), \qquad L L^\top = (n + \kappa)\,P,$$

with weights $W_0 = \kappa / (n + \kappa)$ and $W_{\pm i} = 1 / (2(n + \kappa))$. Push each through $f$, then the
weighted mean of the outputs is the estimate of the mean, and their weighted spread about it the covariance.
Write `unscented_transform(f, mu, P, kappa)`.

* **Receives** `f`, a function from a vector of length $n$ to a vector of length $m$ (call it once per sigma
  point); `mu` (length $n$); `P` ($n \times n$, symmetric positive definite); and `kappa`.
* **Returns** `(mean, cov)`, of lengths $m$ and $m \times m$.

The tests check that it is exact for linear functions, that it gets the mean and variance of $x^2$ right, and that
on the banana it lands where the robots really are.
""",
    r"""
def unscented_transform(f, mu, P, kappa):
    mu, P = np.asarray(mu, dtype=float), np.asarray(P, dtype=float)
    # YOUR CODE HERE: return (mean, cov)
    raise NotImplementedError
""",
    r"""
def _tests(fn):
    def run(f, mu, P, kappa):
        out = fn(f, np.array(mu, dtype=float), np.array(P, dtype=float), kappa)
        assert out is not None and len(out) == 2, "return a pair (mean, cov)"
        mean, cov = np.atleast_1d(np.asarray(out[0], dtype=float)), np.atleast_2d(np.asarray(out[1], dtype=float))
        return mean, cov

    rng = np.random.default_rng(0)
    A, b = rng.normal(size=(2, 3)), np.array([0.5, -1.0])
    L0 = rng.normal(size=(3, 3)); P = L0 @ L0.T + 0.2 * np.eye(3)            # strongly correlated
    mu = np.array([1.0, -2.0, 0.5])
    mean, cov = run(lambda x: A @ x + b, mu, P, 1.0)
    assert mean.shape == (2,) and cov.shape == (2, 2), f"f has 2 outputs: mean (2,) and cov (2, 2), got {mean.shape}, {cov.shape}"
    if not (np.all(np.isfinite(mean)) and np.all(np.isfinite(cov))):
        raise AssertionError("the result is not finite. np.sqrt(P) takes the square root of each entry, and P has "
                             "negative entries; the sigma points need a matrix square root L with "
                             "L Lᵀ = (n + kappa) P: np.linalg.cholesky")
    if not np.allclose(mean, A @ mu + b):
        raise AssertionError(f"for a linear f the mean must be f(mu) = {(A @ mu + b).round(4)}, got {mean.round(4)}. Do "
                             "the 2n + 1 weights sum to 1?")
    if np.allclose(cov, A @ (np.sqrt(np.abs(P)) @ np.sqrt(np.abs(P)).T) @ A.T, atol=1e-6) or not np.all(np.isfinite(cov)):
        raise AssertionError("the sigma points were built with np.sqrt(P), the square root of each entry. They need a "
                             "matrix square root L with L Lᵀ = (n + kappa) P: np.linalg.cholesky")
    Lc = np.linalg.cholesky(4 * P)
    if np.allclose(cov, A @ (Lc.T @ Lc) @ A.T / 4, atol=1e-6):
        raise AssertionError("the sigma points are the rows of the Cholesky factor; they must be its columns "
                             "(L Lᵀ = (n + kappa) P is a sum over the columns of L)")
    if np.allclose(cov, A @ P @ A.T / 4, atol=1e-6):
        raise AssertionError("the covariance comes out (n + kappa) = 4 times too small: the sigma points sit at "
                             "mu ± the columns of L with L Lᵀ = (n + kappa) P, not of the Cholesky factor of P")
    assert np.allclose(cov, A @ P @ A.T), f"for a linear f the covariance must be A P Aᵀ =\n{(A @ P @ A.T).round(4)}\ngot\n{cov.round(4)}"
    for kappa in (0.5, 2.0):
        mean, cov = run(lambda x: A @ x + b, mu, P, kappa)
        assert np.allclose(mean, A @ mu + b) and np.allclose(cov, A @ P @ A.T), f"kappa = {kappa}: a linear f must come out exact"
    mean, cov = run(lambda x: x ** 2, [1.5], [[0.4]], 2.0)                    # x ~ N(1.5, 0.4), f(x) = x²
    assert np.isclose(mean[0], 1.5 ** 2 + 0.4), (
        f"the mean of x² for x ~ N(1.5, 0.4) is mu² + sigma² = 2.65, got {mean[0]:.4f}"
        + (" (that is f(mu), the EKF's answer)" if np.isclose(mean[0], 2.25) else ""))
    assert np.isclose(cov[0, 0], 4 * 1.5 ** 2 * 0.4 + 2 * 0.4 ** 2), (
        f"with n = 1 and kappa = 2 the variance of x² comes out exact too: 4 mu² sigma² + 2 sigma⁴ = 3.92, got {cov[0, 0]:.4f}")

    def drive_straight(x):                                                    # 11.5's banana: 3 m ahead, unsure of the heading
        for _ in range(30):
            x = unicycle_step(x, np.array([1.0, 0.0]), 0.1)
        return x[:2]
    mu, P = np.zeros(3), np.diag([1e-4, 1e-4, 1.0])
    mean, cov = run(drive_straight, mu, P, 0.0)
    robots = np.random.default_rng(1).multivariate_normal(mu, P, size=20000)
    ends = 3.0 * np.column_stack([np.cos(robots[:, 2]), np.sin(robots[:, 2])]) + robots[:, :2]
    true_mean, ekf_mean = ends.mean(axis=0), drive_straight(mu)
    assert np.linalg.norm(mean - true_mean) < 0.1 * np.linalg.norm(ekf_mean - true_mean), (
        f"on the banana the true mean is {true_mean.round(2)} (the EKF says {ekf_mean.round(2)}); yours is {mean.round(2)}")
    J = numeric_jacobian(drive_straight, mu)                                  # the EKF's covariance, J P Jᵀ
    true_cov = np.cov(ends.T)
    assert np.linalg.norm(cov - true_cov) < 0.5 * np.linalg.norm(J @ P @ J.T - true_cov), (
        f"on the banana the covariance of where the robots end is\n{true_cov.round(2)}\n(the EKF says\n"
        f"{(J @ P @ J.T).round(2)});\nyours is\n{cov.round(2)}")
""",
    [r"""The statement already gives the points and the weights. What is missing is a *matrix* square root, and a
way to measure the mean and the spread of a weighted set of output vectors. NumPy has a square root for symmetric
positive definite matrices; which one?""",
     r"""`L = np.linalg.cholesky((n + kappa) * P)`; the points are `mu`, then `mu + L[:, i]` and `mu - L[:, i]` for
each `i` (columns, not rows). Weights `kappa / (n + kappa)` for the first and `1 / (2 * (n + kappa))` for the
others: they sum to 1.""",
     r"""`Y = np.array([f(x) for x in points])` (shape $(2n + 1, m)$), `mean = W @ Y`, `D = Y - mean`,
`cov = (W[:, None] * D).T @ D`."""],
    r"""
def unscented_transform(f, mu, P, kappa):
    mu, P = np.asarray(mu, dtype=float), np.asarray(P, dtype=float)
    n = len(mu)
    L = np.linalg.cholesky((n + kappa) * P)                    # L Lᵀ = (n + kappa) P: the columns are the offsets
    points = [mu] + [mu + L[:, i] for i in range(n)] + [mu - L[:, i] for i in range(n)]
    W = np.r_[kappa / (n + kappa), np.full(2 * n, 1.0 / (2 * (n + kappa)))]
    Y = np.array([np.atleast_1d(f(x)) for x in points])        # push every point through the true function
    mean = W @ Y
    D = Y - mean
    return mean, (W[:, None] * D).T @ D                        # weighted spread of the outputs about their mean
""", "unscented_transform")

# ------------------------------------------------------------------------------------------------------ P11.6
CELLS += practice_cells("P11.6", "Which landmark was that?", 3, "extend",
    r"""
In Part 11 every reading came labelled with its landmark's index. A real sensor says "something at 2.3 m, 40° to
the left", and the filter has to decide which landmark that is, or that it is none of them (a person, a
reflection). The standard answer reuses the innovation test of 11.5: try every landmark, and take the one with
the **smallest squared Mahalanobis distance** of the innovation, $d^2 = y^\top S^{-1} y$, provided it is below
the gate. Write `associate_and_update(mu, P, readings, landmarks, R, gate=9.21)`.

* **Receives** the belief `mu`, `P` (pose and covariance), a list of unlabelled `readings` (each a range-bearing
  pair $z$), the `landmarks` (an `(L, 2)` array), the measurement covariance `R` and the `gate`.
* For each reading **in order**: compute $d^2$ against every landmark with the current belief (the bearing of the
  innovation wrapped); if the smallest is at most `gate`, update the belief with `ekf_update` for that landmark;
  otherwise drop the reading. The next reading uses the updated belief.
* **Returns** `(mu, P, matches)`: the final belief and, for every reading, the index of the landmark it was matched
  to, or `-1` if it was dropped.

The tests include a case where the nearest landmark in plain distance is the wrong one, and a full run round the
figure-eight with clutter mixed into the readings, where at least 97% of the real readings must find their landmark
(at most 1% a wrong one), at most a tenth of the clutter may be accepted, and the position error must stay small.
""",
    r"""
def associate_and_update(mu, P, readings, landmarks, R, gate=9.21):
    # YOUR CODE HERE: return (mu, P, matches)
    raise NotImplementedError
""",
    r"""
def _tests(fn):
    R = np.diag([0.1, 0.03]) ** 2
    def run(mu, P, readings, landmarks, gate=9.21):
        out = fn(np.array(mu, dtype=float), np.array(P, dtype=float), [np.array(z, dtype=float) for z in readings],
                 np.array(landmarks, dtype=float), R, gate)
        assert out is not None and len(out) == 3, "return (mu, P, matches)"
        mu, P, matches = np.asarray(out[0], dtype=float), np.asarray(out[1], dtype=float), [int(m) for m in out[2]]
        assert mu.shape == (3,) and P.shape == (3, 3), "the belief keeps its shapes: mu (3,), P (3, 3)"
        assert len(matches) == len(readings), "one match (a landmark index or -1) per reading"
        return mu, P, matches

    pose, P_small = np.array([5.0, 5.0, 0.3]), np.diag([1e-4, 1e-4, 1e-5])
    mu, P, matches = run(pose, P_small, [], LANDMARKS)
    assert matches == [] and np.allclose(mu, pose) and np.allclose(P, P_small), "no readings: no matches, the belief unchanged"
    z = range_bearing(pose, LANDMARKS[2])
    mu, P, matches = run(pose, P_small, [z], LANDMARKS)
    assert matches == [2], f"a reading taken of landmark 2 from the believed pose must match landmark 2, got {matches}"
    mu, P, matches = run(pose, P_small, [[1.0, 2.5]], LANDMARKS)
    assert matches == [-1], f"a reading 1 m away at 143°, where no landmark is, must be dropped (-1), got {matches}"
    assert np.allclose(mu, pose) and np.allclose(P, P_small), "a dropped reading must not change the belief"
    # Metres against radians: the reading is 0.05 m (half a sigma) off landmark A's range and 0.04 rad (1.3 sigma)
    # off landmark B's bearing. B is nearer in plain numbers; A is far more likely.
    origin = np.array([0.0, 0.0, 0.0])
    A, B = np.array([3.0, 0.0]), 3.05 * np.array([np.cos(0.04), np.sin(0.04)])
    mu, P, matches = run(origin, P_small, [[3.05, 0.0]], [B, A])
    if matches == [0]:
        raise AssertionError("the reading was matched to the landmark nearest in plain distance, |z - h| over metres and "
                             "radians together. Units of noise are what make an innovation small or large: compare "
                             "d² = yᵀ S⁻¹ y")
    assert matches == [1], f"the reading (3.05 m, 0 rad) fits landmark A = (3, 0) best, got {matches}"
    # Behind the robot: the measured and the predicted bearing lie on opposite sides of the seam at ±pi.
    behind = np.array([-3.0, -0.02])
    z = range_bearing(np.array([0.0, 0.0, 0.03]), behind)
    mu, P, matches = run(origin, np.diag([1e-4, 1e-4, 1e-3]), [z], [behind, [3.0, 3.0]])
    if matches == [-1]:
        raise AssertionError(f"a reading of the landmark straight behind the robot (bearing {z[1]:+.3f}, predicted "
                             f"{range_bearing(origin, behind)[1]:+.3f}) was dropped: wrap the bearing of the innovation")
    assert matches == [0], f"the landmark behind the robot must match, got {matches}"
    # A belief unsure of its heading (0.3 rad): a reading 0.4 rad off the predicted bearing is unsurprising.
    unsure = np.diag([1e-4, 1e-4, 0.09])
    mu, P, matches = run(origin, unsure, [range_bearing(np.array([0.0, 0.0, -0.4]), [3.0, 0.0])], [[3.0, 0.0]])
    if matches == [-1]:
        raise AssertionError("a reading 0.4 rad off the predicted bearing was dropped, though the belief's heading is "
                             "uncertain by 0.3 rad: S = H P Hᵀ + R includes the belief's own uncertainty, not only the "
                             "sensor's")
    assert matches == [0], f"the only landmark must match, got {matches}"
    # The first reading moves the belief 1 m; only then is the second one unambiguous.
    C, A2, B2 = [0.0, 3.0], [3.0, 0.5], [3.0, -0.5]
    truth = np.array([0.0, -1.0, 0.0])
    readings = [range_bearing(truth, C), range_bearing(truth, B2)]
    mu, P, matches = run(origin, np.diag([1.0, 1.0, 1e-4]), readings, [C, A2, B2])
    if matches == [0, 1]:
        raise AssertionError("the second reading (of landmark 2) was matched to landmark 1, which is what it looks like "
                             "from the belief before the first update. Update with each accepted reading, then score "
                             "the next one with the new belief")
    assert matches == [0, 2], f"expected matches [0, 2], got {matches}"

    dt, steps, x0 = 0.1, 330, np.array([5.0, 5.0, 0.0])           # three circles of the figure-eight, with clutter
    U, world = figure_eight(steps, dt), np.random.default_rng(4)
    X = drive(x0, U, dt, np.array([0.1, 0.1]), world)
    mu, P = x0.copy(), np.diag([0.01, 0.01, 0.01])
    right = wrong = clutter_kept = clutter = total = 0
    errors = []
    for k in range(steps):
        mu, P = ekf_predict(mu, P, U[k], dt, np.diag([0.1, 0.1]) ** 2)
        seen = observe(X[k + 1], LANDMARKS, np.array([0.1, 0.03]), world, max_range=3.0)
        readings, labels = [z for _, z in seen], [i for i, _ in seen]
        if world.random() < 0.3:                                      # clutter: a reading of no landmark
            readings.append(np.array([world.uniform(0.5, 3.0), world.uniform(-np.pi, np.pi)]))
            labels.append(-1)
        order = world.permutation(len(readings))                      # readings arrive in no particular order
        mu, P, matches = run(mu, P, [readings[i] for i in order], LANDMARKS)
        for i, m in zip(order, matches):
            if labels[i] >= 0:
                total += 1; right += m == labels[i]; wrong += m not in (labels[i], -1)
            else:
                clutter += 1; clutter_kept += m != -1
        errors.append(np.linalg.norm(mu[:2] - X[k + 1, :2]))
    assert wrong <= 0.01 * total, f"{wrong} of {total} real readings were matched to the wrong landmark"
    assert right >= 0.97 * total, f"only {right} of {total} real readings were matched to their landmark"
    assert clutter_kept <= 0.1 * clutter, f"{clutter_kept} of {clutter} clutter readings were accepted as landmarks"
    assert np.mean(errors) < 0.15, f"the position error averages {np.mean(errors):.2f} m over the run; it should stay small"
""",
    [r"""Everything $d^2$ needs is something `ekf_update` computes before it moves the estimate. Which of its lines,
for one reading and one candidate landmark?""",
     r"""For one reading and one landmark: the predicted measurement `range_bearing(mu, landmark)`, the innovation
(bearing wrapped), the Jacobian `range_bearing_jacobian(mu, landmark)` and $S = H P H^\top + R$. Score every
landmark, keep the best.""",
     r"""Loop over the readings; inside, `d2 = [y @ np.linalg.solve(S, y) for each landmark]`, `j = argmin(d2)`; if
`d2[j] <= gate`: `mu, P = ekf_update(mu, P, z, landmarks[j], R)` and record `j`, else record `-1`. The next
reading is scored with the updated `mu` and `P`. (A plain `np.linalg.norm(z - range_bearing(mu, landmark))`
would add metres to radians.)"""],
    r"""
def associate_and_update(mu, P, readings, landmarks, R, gate=9.21):
    mu, P = np.array(mu, dtype=float), np.array(P, dtype=float)
    matches = []
    for z in readings:
        d2 = []
        for landmark in landmarks:                             # score this reading against every landmark
            y = z - range_bearing(mu, landmark)
            y[1] = wrap_angle(y[1])                            # bearings near ±pi: compare directions
            H = range_bearing_jacobian(mu, landmark)
            S = H @ P @ H.T + R
            d2.append(y @ np.linalg.solve(S, y))               # squared Mahalanobis distance: noise units, not metres
        j = int(np.argmin(d2))
        if d2[j] <= gate:
            mu, P = ekf_update(mu, P, z, landmarks[j], R)      # the next reading is scored with the new belief
            matches.append(j)
        else:
            matches.append(-1)                                 # explained by no landmark: clutter
    return mu, P, matches
""", "associate_and_update")
