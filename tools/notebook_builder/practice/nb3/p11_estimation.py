"""Practice · Part 11 · State estimation: six tasks, from a grid posterior with correlated readings to an unscented
Kalman filter."""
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

print("tools: kf_predict, kf_update, ekf_predict, ekf_update, pf_weights, systematic_resample, ... "
      "offset_range_bearing")
"""))

# ------------------------------------------------------------------------------------------------------ P11.1
CELLS += practice_cells("P11.1", "One clock for all the beacons", 1, "implement",
    r"""
A robot finds itself with ultra-wideband (UWB) radios: it measures its range to $M$ beacons at known positions.
Each range has its own noise, of standard deviation $\sigma$. But a range is a time of flight, and the robot's clock
is off by an unknown amount, which adds **the same** error $b \sim \mathcal N(0, s^2)$ (in metres) to every range
of a reading at once. The $M$ errors are not independent: the covariance of the vector of ranges is

$$\Sigma = \sigma^2 I + s^2\, \mathbf 1 \mathbf 1^\top \qquad (\mathbf 1 \text{ a column of } M \text{ ones}).$$

Compute the robot's belief over a grid of positions, as 11.1's histogram filter would, from a uniform prior and one
set of readings with this joint Gaussian likelihood. Write `grid_posterior(xs, ys, beacons, ranges, sigma, shared)`.

* **Receives** the grid's coordinates `xs` (length $A$) and `ys` (length $B$), the `(M, 2)` `beacons`, the `M`
  `ranges` read, `sigma` and `shared` ($s \ge 0$), all in metres.
* **Returns** an `(A, B)` array: the posterior probability of each grid position `(xs[a], ys[b])`, summing to 1.
* With a dozen sharp readings, the likelihood of a position far from the truth underflows to 0 in ordinary floats,
  and so can every position's: work in logarithms.

The tests check the shape of the belief against numbers worked out offline, including the two easy mistakes: the
readings treated as independent, and the clock's error treated as one more independent noise per range.
""",
    r"""
def grid_posterior(xs, ys, beacons, ranges, sigma, shared):
    xs, ys, beacons, ranges = (np.asarray(a, dtype=float) for a in (xs, ys, beacons, ranges))
    # YOUR CODE HERE: an (len(xs), len(ys)) array that sums to 1
    raise NotImplementedError
""",
    r"""
def _tests(fn):
    def run(xs, ys, beacons, ranges, sigma, shared):
        args = [np.array(a, dtype=float) for a in (xs, ys, beacons, ranges)]
        kept = [a.copy() for a in args]
        out = fn(*args, sigma, shared)
        assert out is not None, "return the posterior, an array of shape (len(xs), len(ys))"
        out = np.asarray(out, dtype=float)
        assert out.shape == (len(xs), len(ys)), (
            f"one probability per grid position: {(len(xs), len(ys))}, got {out.shape}")
        assert all(np.array_equal(a, b) for a, b in zip(args, kept)), "an input array was modified"
        assert np.all(np.isfinite(out)), (
            "the posterior is not finite: with sharp readings every likelihood underflowed to 0, and 0 / 0 is nan. "
            "Work with log-likelihoods, and subtract the largest before exponentiating")
        assert np.all(out >= 0) and np.isclose(out.sum(), 1.0), "a posterior is non-negative and sums to 1"
        return out

    xs, ys = np.linspace(0.0, 6.0, 61), np.linspace(0.0, 4.0, 41)       # a 6 m x 4 m room, every 10 cm
    def summary(p):                                                     # the belief's mean and spread, x and y
        px, py = p.sum(axis=1), p.sum(axis=0)                           # its marginals over x and over y
        mx, my = px @ xs, py @ ys
        return np.array([mx, my, np.sqrt(px @ (xs - mx) ** 2), np.sqrt(py @ (ys - my) ** 2)])

    beacons = [[0.0, 0.0], [6.0, 0.0], [6.0, 4.0], [0.0, 4.0], [3.0, 4.0]]
    clean = [2.73258, 3.92601, 4.54217, 3.52131, 2.68258]               # ranges from (2.3, 1.4), with noise
    got = summary(run(xs, ys, beacons, clean, 0.05, 0.0))
    assert np.allclose(got, [2.31004, 1.39574, 0.03009, 0.02180], atol=1e-4), (
        "no clock error: the belief's mean and spread (x, y, std of x, std of y) should be (2.31004, 1.39574, "
        f"0.03009, 0.02180), worked out offline; got {got.round(5)}")
    late = [r + 0.2 for r in clean]                                     # the same reading, the clock 0.2 m late
    got = summary(run(xs, ys, beacons, late, 0.05, 0.15))
    if np.allclose(got, [2.30254, 1.24336, 0.01646, 0.04963], atol=1e-3):
        raise AssertionError("with a clock error of 0.15 m the belief came out sharp and in the wrong place: the "
                             "readings were treated as independent. Their errors share the clock's offset: "
                             "Σ = σ² I + s² 1 1ᵀ")
    if np.allclose(got, [2.31429, 1.24535, 0.09730, 0.11227], atol=1e-3):
        raise AssertionError("with a clock error of 0.15 m the belief came out vague: the clock's error was added to "
                             "each range as an independent noise (s² on the diagonal only). It is one error shared by "
                             "every range, so it belongs in every entry of Σ: s² 1 1ᵀ")
    assert np.allclose(got, [2.31213, 1.39568, 0.03269, 0.02541], atol=1e-4), (
        "a clock 0.2 m late, shared = 0.15: the belief's mean and spread should be (2.31213, 1.39568, 0.03269, "
        f"0.02541), worked out offline; got {got.round(5)}")
    near = summary(run(xs, ys, beacons, [r + 0.2 for r in clean], 0.05, 3.0))
    far = summary(run(xs, ys, beacons, [r + 1.2 for r in clean], 0.05, 3.0))
    assert np.allclose(near[:2], far[:2], atol=0.01), (
        f"with a clock error of 3 m, adding 1 m to every range moved the belief's mean from {near[:2].round(3)} to "
        f"{far[:2].round(3)}: when one error is shared by all the readings, mostly their differences tell where "
        "the robot is, and a common offset should hardly matter")
    sharp = run(np.linspace(0.0, 6.0, 121), np.linspace(0.0, 4.0, 81), beacons, clean, 0.001, 0.0)   # 1 mm sensors
    assert sharp.max() > 0.5, "with 1 mm sensors nearly all of the belief sits in one cell"
""",
    [r"""The readings form one vector whose error is Gaussian with covariance Σ. What is the log-likelihood of such a
vector, up to a constant? You met its main term as the NIS of 11.5.""",
     r"""At grid position $p$ the residual vector is $e = z - h(p)$, with $h(p)$ the distances from $p$ to every beacon,
and $\log p(z \mid p) = -\tfrac12\, e^\top \Sigma^{-1} e$ plus a constant that is the same everywhere. With
`np.meshgrid(xs, ys, indexing="ij")` the residuals of all positions are one `(A, B, M)` array.""",
     r"""`Sigma = sigma**2 * np.eye(M) + shared**2 * np.ones((M, M))`; `q = np.einsum("abm,mn,abn->ab", E,
np.linalg.inv(Sigma), E)`; `log_p = -q / 2`; then `p = np.exp(log_p - log_p.max())` and `p / p.sum()`."""],
    r"""
def grid_posterior(xs, ys, beacons, ranges, sigma, shared):
    xs, ys, beacons, ranges = (np.asarray(a, dtype=float) for a in (xs, ys, beacons, ranges))
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    E = ranges - np.hypot(beacons[:, 0] - X[..., None], beacons[:, 1] - Y[..., None])   # (A, B, M) residuals
    M = len(ranges)
    S_inv = np.linalg.inv(sigma ** 2 * np.eye(M) + shared ** 2 * np.ones((M, M)))      # one clock: correlated
    log_like = -0.5 * np.einsum("abm,mn,abn->ab", E, S_inv, E)       # the joint Gaussian, up to a constant
    p = np.exp(log_like - log_like.max())                            # in logs: sharp readings underflow otherwise
    return p / p.sum()
""", "grid_posterior")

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
        "the x and y columns differ from finite "
        f"differences:\nexpected\n{want[:, :2].round(5)}\ngot\n{H[:, :2].round(5)}")
    if np.allclose(H[:, 2], -want[:, 2], atol=1e-6):
        raise AssertionError("the theta column has the wrong sign: d = R(theta)ᵀ (l - p) - offset, and the "
                             "derivative of R(theta)ᵀ is [[-sin, cos], [-cos, -sin]]")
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
                f"after step {k + 1} the covariance is not symmetric (P[0, 2] = {P[0, 2]:.5f}, P[2, 0] = "
                f"{P[2, 0]:.5f}): a covariance carried through the model A must stay symmetric. Which product of the "
                "predict step is not symmetric for a matrix A that is not?")
        assert np.all(np.linalg.eigvalsh((P + P.T) / 2) > 0), (
            f"after step {k + 1} the covariance is not positive definite")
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
    out = call(zs.copy(), dt, sigma_a, sigma_z, np.zeros(4), np.diag([1.0, 1.0, 4.0, 4.0]))
    means, covs = (np.asarray(a, dtype=float) for a in out)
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
CELLS += practice_cells("P11.4", "Which landmark was that?", 2, "extend",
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
    assert matches == [] and np.allclose(mu, pose) and np.allclose(P, P_small), (
        "no readings: no matches, the belief unchanged")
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
        raise AssertionError("the reading was matched to the landmark nearest in plain distance, |z - h| over metres "
                             "and radians together. Units of noise are what make an innovation small or large: "
                             "compare d² = yᵀ S⁻¹ y")
    assert matches == [1], f"the reading (3.05 m, 0 rad) fits landmark A = (3, 0) best, got {matches}"
    # Behind the robot: the measured and the predicted bearing lie on opposite sides of the seam at ±pi.
    behind = np.array([-3.0, -0.02])
    z = range_bearing(np.array([0.0, 0.0, 0.03]), behind)
    mu, P, matches = run(origin, np.diag([1e-4, 1e-4, 1e-3]), [z], [behind, [3.0, 3.0]])
    if matches == [-1]:
        raise AssertionError(f"a reading of the landmark straight behind the robot (bearing {z[1]:+.3f}, predicted "
                             f"{range_bearing(origin, behind)[1]:+.3f}) was dropped: wrap the bearing of the "
                             "innovation")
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
        raise AssertionError("the second reading (of landmark 2) was matched to landmark 1, which is what it looks "
                             "like from the belief before the first update. Update with each accepted reading, then "
                             "score the next one with the new belief")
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
    assert np.mean(errors) < 0.15, (
        f"the position error averages {np.mean(errors):.2f} m over the run; it should stay small")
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

# ------------------------------------------------------------------------------------------------------ P11.5
CELLS += practice_cells("P11.5", "The particles that stopped resampling", 3, "debug",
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
    result = fn(particles, U, Z, LANDMARKS, dt, np.array([0.2, 0.2]), np.diag([0.2, 0.06]) ** 2,
                np.random.default_rng(1))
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
            f"at the end the effective sample size is {effective_sample_size(weights):.1f} of 1000: nearly all the "
            "weight sits on one or two particles. Resample (and reset the weights to 1/N) whenever it drops below N "
            "/ 2")
    if spread > 0.3:
        raise AssertionError(
            f"after 30 s the cloud is spread over {spread:.2f} m (weighted rms distance from its mean), although "
            f"landmarks were in view most of the time, and the estimate is {error[-1]:.2f} m off: the readings do "
            "not keep the cloud narrow. Print the spread and the number of distinct particles just before and just "
            "after each resampling")
    if spread < 0.005 or distinct < 50:
        raise AssertionError(
            f"the cloud has collapsed to {distinct} distinct poses, {spread * 1000:.1f} mm across, and the estimate "
            f"is {error[-1]:.2f} m off. Print the number of distinct particles, len(np.unique(particles, axis=0)), "
            "after each predict")
    assert error[-100:].mean() < 0.1, (
        f"over the last 10 s the estimate is {error[-100:].mean():.2f} m off on average; a working filter stays within "
        "a few centimetres here")
    sharp = [[(4, range_bearing(X[1], LANDMARKS[4]))]]                  # one step, one reading sharp enough to resample
    out = fn(particles, U[:1], sharp, LANDMARKS, dt, np.array([0.2, 0.2]), np.diag([0.01, 0.003]) ** 2,
             np.random.default_rng(2))
    assert np.allclose(np.asarray(out[2], dtype=float), 1.0 / 1000), (
        "one step with a reading sharp enough to force a resampling: the weights after it must all be 1/N. A copy "
        "made by resampling stands for the weight it was drawn with; keeping its old weight too counts the reading "
        "twice")
""",
    [r"""Delete the first line and run the tests: the first message describes the cloud. Print, before and after the
resampling line, the number of distinct poses, `len(np.unique(particles, axis=0))`: after a resampling there should
be far fewer than N. Are the particles actually replaced by the resampled set?""",
     r"""Bug 1: `systematic_resample` returns a new array and the code throws it away, so the weights are reset to
$1/N$ without the particles being replaced: every resampling forgets what the measurements said. Bug 2 shows once
that is fixed, as a cloud that collapses: does every particle get its own draw of the noise?
`rng.normal(0.0, motion_noise)` draws **one** noise for the whole cloud, so the copies made by resampling move
together for ever.""",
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

# ------------------------------------------------------------------------------------------------------ P11.6
CELLS += practice_cells("P11.6", "An unscented Kalman filter", 3, "implement",
    r"""
11.5 showed the EKF's banana: pushed through a curved model, a Gaussian's mean and covariance cannot be read off a
tangent, and the EKF ends up sure of the wrong thing. "On a real robot" named the filter that needs no Jacobians,
the **unscented Kalman filter**. It describes a belief $\mathcal N(\mu, P)$ in $n$ dimensions by $2n + 1$
**sigma points**,

$$\mathcal X_0 = \mu, \qquad \mathcal X_{\pm i} = \mu \pm \text{(column } i \text{ of } L), \qquad
L L^\top = (n + \kappa)\,P,$$

with weights $W_0 = \kappa / (n + \kappa)$ and $W_{\pm i} = 1 / (2(n + \kappa))$, pushes them through the true
models, and measures from what comes out every quantity the Kalman filter needs: the predicted mean and covariance,
the predicted measurement and its covariance ($S$, with $R$ added), and, in place of $P H^\top$, the
**cross-covariance** between the state and the measurement. Write one step of it for Part 11's robot:
`ukf_step(mu, P, u, readings, landmarks, dt, M, R, kappa)`.

* **Receives** the belief `mu`, `P`; the command `u` $= (v, \omega)$, held for `dt`; the step's `readings`, a list
  of `(landmark index, z)` pairs as `observe` returns them; the `landmarks`; `M`, the 2×2 covariance of the noise
  on the command (as `ekf_predict` takes it); the measurement covariance `R`; and `kappa` ≥ 0.
* **Predict**: the command's noise is uncertainty to push through `unicycle_step` too, so the sigma points are
  those of the five numbers (pose, noise on $v$, noise on $\omega$), with mean $(\mu, 0, 0)$ and covariance
  $\begin{pmatrix} P & 0 \\ 0 & M \end{pmatrix}$.
* **Update** with each reading in turn, with fresh sigma points ($n = 3$) of the belief so far.
* **Returns** `(mu, P)` after the step, the heading wrapped to $[-\pi, \pi)$.

Headings and bearings are angles: where they straddle $\pm\pi$, their mean is not the mean of the numbers, and every
difference of two of them must be wrapped. The tests put the heading and a bearing on that seam, compare with the
EKF where the models are nearly linear and the two filters must agree, and end with 11.5's banana: 30 steps of
0.1 m straight ahead with the heading uncertain by 0.5 rad, against 20,000 simulated robots. There the EKF's mean
position is 35 cm from theirs and the NEES of its position averages about 1,500; yours must come within 5 cm of
their mean, with that NEES under 50. (No filter that keeps one Gaussian brings it down to the honest 2 here: step
after step, the curvature of the banana is lost.) `ekf_predict` and `ekf_update` are switched off while your
function runs.
""",
    r"""
def ukf_step(mu, P, u, readings, landmarks, dt, M, R, kappa):
    mu, P = np.asarray(mu, dtype=float), np.asarray(P, dtype=float)
    # YOUR CODE HERE: return (mu, P) after the predict and the updates
    raise NotImplementedError
""",
    r"""
def _tests(fn):
    import r101.estimation as estimation
    def refuse(*args, **kwargs):
        raise AssertionError("ekf_predict and ekf_update are switched off while ukf_step runs: no Jacobians here")
    space = getattr(fn, "__globals__", globals())                     # the namespace the function looks names up in
    R = np.diag([0.1, 0.03]) ** 2

    def run(mu, P, u, readings, landmarks, M, kappa):
        saved = space.get("ekf_predict"), space.get("ekf_update"), estimation.ekf_predict, estimation.ekf_update
        space["ekf_predict"] = space["ekf_update"] = estimation.ekf_predict = estimation.ekf_update = refuse
        try:
            out = fn(np.array(mu, dtype=float), np.array(P, dtype=float), np.array(u, dtype=float),
                     [(i, np.array(z, dtype=float)) for i, z in readings], np.array(landmarks, dtype=float), 0.1,
                     np.array(M, dtype=float), R.copy(), kappa)
        finally:
            space["ekf_predict"], space["ekf_update"], estimation.ekf_predict, estimation.ekf_update = saved
        assert out is not None and len(out) == 2, "return (mu, P)"
        mu, P = np.asarray(out[0], dtype=float), np.asarray(out[1], dtype=float)
        assert mu.shape == (3,) and P.shape == (3, 3), f"mu (3,) and P (3, 3), got {mu.shape} and {P.shape}"
        return mu, P

    close = lambda A, B, rel: np.abs(A - B).max() <= rel * np.abs(B).max()   # covariances, to their scale
    still, tiny = [0.0, 0.0], np.diag([1e-12, 1e-12])                  # standing still, (almost) no command noise
    P0 = np.array([[0.04, 0.01, 0.002], [0.01, 0.09, -0.003], [0.002, -0.003, 0.01]])
    mu, P = run([1.0, 2.0, 0.5], P0, still, [], LANDMARKS, tiny, 1.0)
    if not (np.all(np.isfinite(mu)) and np.all(np.isfinite(P))):
        raise AssertionError("the result is not finite. np.sqrt(P) takes the square root of each entry, and P has "
                             "negative entries; the sigma points need a matrix square root L with L Lᵀ = (n + kappa) "
                             "P: np.linalg.cholesky")
    L0 = np.linalg.cholesky(P0)
    if np.allclose(P, L0.T @ L0, atol=1e-6):
        raise AssertionError("standing still, the covariance came back as Lᵀ L: the sigma points are the rows of the "
                             "Cholesky factor; they must be its columns (L Lᵀ is a sum over the columns of L)")
    if np.allclose(P * 6, P0, atol=1e-6):
        raise AssertionError("standing still, the covariance came back n + kappa = 6 times too small: the sigma points "
                             "sit at mu ± the columns of L with L Lᵀ = (n + kappa) P, not of the Cholesky factor of P")
    assert np.allclose(mu, [1.0, 2.0, 0.5], atol=1e-9) and np.allclose(P, P0, atol=1e-9), (
        f"a robot standing still, with no readings, keeps its belief; got mu {mu.round(4)} and P\n{P.round(5)}\n"
        "(do the 2n + 1 weights sum to 1, and is the covariance the weighted spread about the new mean?)")

    seam = np.pi - 0.02                                                 # the heading just short of the seam
    P1 = np.diag([0.01, 0.01, 0.09])
    mu, P = run([1.0, 2.0, seam], P1, still, [], LANDMARKS, tiny, 1.0)
    if abs(wrap_angle(mu[2] - seam)) > 0.1:
        raise AssertionError(f"a heading of {seam:.3f} rad, uncertain by 0.3 rad, standing still: the mean heading "
                             f"came out {mu[2]:.3f}. The sigma points' headings lie on both sides of ±pi, and the "
                             "mean of the numbers is not their mean direction: average the unit vectors (cos, sin)")
    if P[2, 2] > 1.0:
        raise AssertionError(f"on the seam the heading's variance came out {P[2, 2]:.2f} rad²: a sigma point's heading "
                             "minus the mean heading must be wrapped before it is squared")
    assert abs(wrap_angle(mu[2] - seam)) < 1e-9 and np.allclose(P, P1, atol=1e-9), (
        f"standing still on the seam the belief must not change; got mu {mu.round(4)} and P\n{P.round(5)}")

    mu0, P2 = np.array([2.0, 3.0, 0.4]), np.diag([1e-4, 1e-4, 1e-4])
    u, M = np.array([1.0, 0.5]), np.diag([0.02, 0.03]) ** 2
    mu, P = run(mu0, P2, u, [], LANDMARKS, M, 1.0)                       # driving, nearly linear: the EKF agrees
    mu_e, P_e = ekf_predict(mu0, P2, u, 0.1, M)
    G, _ = unicycle_jacobians(mu0, u, 0.1)
    if np.allclose(P, G @ P2 @ G.T, rtol=0.02):
        raise AssertionError("the predicted covariance has no trace of the command's noise M: draw the sigma points "
                             "of the five numbers (pose, noise on v and omega) and add each point's noise to u")
    assert np.allclose(mu, mu_e, atol=1e-4) and close(P, P_e, 1e-3), (
        f"one step of driving, nearly linear: the predict must agree with the EKF's, mu {mu_e.round(5)} and P\n"
        f"{P_e.round(7)}\ngot mu {mu.round(5)} and P\n{P.round(7)}")

    small = np.diag([4e-4, 4e-4, 1e-4])
    for x, landmark, where in [([2.0, 3.0, 0.4], [5.0, 4.0], "ahead"),
                               ([5.0, 5.0, 0.01], [2.0, 5.02], "straight behind")]:
        x, landmark = np.array(x), np.array(landmark)
        z = range_bearing(x + [0.01, -0.015, 0.008], landmark) + [0.02, -0.01]
        z[1] = wrap_angle(z[1])
        mu, P = run(x, small, still, [(0, z)], [landmark], tiny, 1.0)
        mu_e, P_e = ekf_update(x, small, z, landmark, R)
        if where == "straight behind" and np.abs(wrap_angle(mu - mu_e)).max() > 1e-3:
            raise AssertionError(f"a landmark straight behind the robot (bearing {z[1]:+.3f}): the update moved the "
                                 f"belief to {mu.round(3)}, the EKF to {mu_e.round(3)}. The sigma points' predicted "
                                 "bearings lie on both sides of ±pi: their mean is a mean direction, and both the "
                                 "innovation and each point's bearing residual must be wrapped")
        assert np.abs(wrap_angle(mu - mu_e)).max() < 1e-4 and close(P, P_e, 1e-3), (
            f"one reading of a landmark {where}, nearly linear: the update must agree with the EKF's, mu "
            f"{mu_e.round(5)} and P\n{P_e.round(7)}\ngot mu {mu.round(5)} and P\n{P.round(7)}"
            + ("\n(Is the gain the cross-covariance times S⁻¹, and P reduced by K S Kᵀ?)" if not np.allclose(mu, x) else
               "\n(The belief did not move: is the reading used at all?)"))

    x, P3 = np.array([4.0, 4.0, -2.9]), np.diag([0.01, 0.01, 0.004])     # two readings, one after the other
    truth = x + [0.05, -0.04, 0.03]
    readings = [(0, wrap_angle(range_bearing(truth, LANDMARKS[0]) + [0.03, 0.01])),
                (3, range_bearing(truth, LANDMARKS[3]))]
    mu, P = run(x, P3, still, readings, LANDMARKS, tiny, 1.0)
    mu_e, P_e = x, P3
    for i, z in readings:
        mu_e, P_e = ekf_update(mu_e, P_e, z, LANDMARKS[i], R)
    assert np.abs(wrap_angle(mu - mu_e)).max() < 3e-3 and close(P, P_e, 5e-3), (
        f"two readings in one step: expected about mu {mu_e.round(4)} (the EKF's), got {mu.round(4)}. Update with "
        "each reading in turn, with fresh sigma points of the belief after the previous one")

    # 11.5's banana: 3 m straight ahead, the heading uncertain by 0.5 rad, against 20,000 simulated robots.
    mu_u, P_u = np.zeros(3), np.diag([1e-4, 1e-4, 0.25])
    M, go = np.diag([0.02, 0.02]) ** 2, np.array([1.0, 0.0])
    for _ in range(30):
        mu_u, P_u = run(mu_u, P_u, go, [], LANDMARKS, M, 0.0)
    mu_e, P_e = np.zeros(3), np.diag([1e-4, 1e-4, 0.25])
    for _ in range(30):
        mu_e, P_e = ekf_predict(mu_e, P_e, go, 0.1, M)
    rng = np.random.default_rng(1)
    robots = rng.multivariate_normal(np.zeros(3), np.diag([1e-4, 1e-4, 0.25]), size=20000)
    for _ in range(30):
        robots = unicycle_step(robots, go + rng.normal(0.0, [0.02, 0.02], (20000, 2)), 0.1)
    def nees_mean(m, C):                                               # over the positions (x, y)
        e = robots[:, :2] - m[:2]
        return float(np.mean(np.einsum("ni,ij,nj->n", e, np.linalg.inv(C[:2, :2]), e)))
    where, ours, theirs = robots[:, :2].mean(axis=0), nees_mean(mu_u, P_u), nees_mean(mu_e, P_e)
    assert np.linalg.norm(mu_u[:2] - where) < 0.05, (
        f"the banana: the robots end on average at {where.round(3)}; your belief's mean is {mu_u[:2].round(3)}, the "
        f"EKF's {mu_e[:2].round(3)}. The predicted mean is the weighted mean of the sigma points after the motion, "
        "not the motion of the mean")
    assert ours < 50, (
        f"the banana: the NEES of your belief's position averages {ours:.1f} over 20,000 robots (the EKF's: "
        f"{theirs:.0f}; under 50 is expected): the predicted covariance is too small somewhere. Is it the weighted "
        "spread of the moved sigma points about the new mean?")
""",
    [r"""Write it as two uses of one small tool: from a mean and a covariance, the sigma points and their weights;
from points pushed through a model, their weighted mean and the weighted spread about it. The predict uses it on the
motion, each update on the measurement; the angles need care in the second half of the tool.""",
     r"""Predict: `X` = sigma points of $(\mu, 0, 0)$ and the 5×5 block covariance; `Y = unicycle_step(X[:, :3], u +
X[:, 3:], dt)`; the new mean is the weighted mean of `Y` with the heading averaged as a direction, `atan2(W @ sin, W @
cos)`; the new $P = \sum_i W_i\, d_i d_i^\top$ with $d_i = Y_i - \mu$, its heading entry wrapped. Update: points `X` of
the belief, `Z` their predicted readings, $\hat z$ their weighted mean (bearing as a direction); with the wrapped
residuals $d^x_i$ and $d^z_i$: $S = \sum W_i d^z_i d^{z\top}_i + R$ and $C = \sum W_i d^x_i d^{z\top}_i$.""",
     r"""Then $K = C S^{-1}$, $\mu \leftarrow \mu + K\,\mathrm{wrap}(z - \hat z)$ (wrap the bearing of the innovation),
$P \leftarrow P - K S K^\top$, and wrap $\mu$'s heading. Sigma points as rows:
`L = np.linalg.cholesky((n + kappa) * C)`, `np.vstack([m, m + L.T, m - L.T])`; weights
`np.r_[kappa / (n + kappa), np.full(2 * n, 0.5 / (n + kappa))]`."""],
    r"""
def ukf_step(mu, P, u, readings, landmarks, dt, M, R, kappa):
    def sigma_points(m, C):                                    # 2n + 1 points (rows) and their weights
        n = len(m)
        L = np.linalg.cholesky((n + kappa) * C)                # L Lᵀ = (n + kappa) C: the offsets are its columns
        return np.vstack([m, m + L.T, m - L.T]), np.r_[kappa / (n + kappa), np.full(2 * n, 0.5 / (n + kappa))]

    def mean_and_spread(Y, W, angle):                          # column `angle` of Y holds an angle
        m = W @ Y
        m[angle] = np.arctan2(W @ np.sin(Y[:, angle]), W @ np.cos(Y[:, angle]))   # the mean direction
        D = Y - m
        D[:, angle] = wrap_angle(D[:, angle])                  # differences of angles, wrapped
        return m, D

    mu, P = np.asarray(mu, dtype=float), np.asarray(P, dtype=float)
    X, W = sigma_points(np.r_[mu, 0.0, 0.0], np.block([[P, np.zeros((3, 2))], [np.zeros((2, 3)), M]]))
    mu, D = mean_and_spread(unicycle_step(X[:, :3], u + X[:, 3:], dt), W, 2)   # the command's noise rides along
    P = (W[:, None] * D).T @ D
    for index, z in readings:                                  # one reading at a time, fresh points each time
        X, W = sigma_points(mu, P)
        z_hat, Dz = mean_and_spread(range_bearing(X, landmarks[index]), W, 1)
        Dx = X - mu
        Dx[:, 2] = wrap_angle(Dx[:, 2])
        S = (W[:, None] * Dz).T @ Dz + R
        C = (W[:, None] * Dx).T @ Dz                           # state against measurement: in place of P Hᵀ
        K = C @ np.linalg.inv(S)
        y = z - z_hat
        y[1] = wrap_angle(y[1])
        mu = mu + K @ y
        mu[2] = wrap_angle(mu[2])
        P = P - K @ S @ K.T
        P = (P + P.T) / 2
    return mu, P
""", "ukf_step")
