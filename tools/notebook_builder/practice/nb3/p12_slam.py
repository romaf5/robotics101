"""Practice · Part 12 · SLAM: six tasks, from the sparsity pattern of the information matrix to point-to-line ICP."""
from common import md, code, practice_cells

PART = 12
CELLS = []

CELLS.append(md(r"""
---
# Part 12 · SLAM

**What Part 12 taught** (`03_planning_and_estimation.ipynb`, Part 12): SLAM makes the **whole trajectory** the
unknown. A pose $x = (x, y, \theta)$ is the transform $T(x)$ (`v2t`, `t2v`), and pose $j$ seen from pose $i$ is
$T(x_i)^{-1}T(x_j)$ (`relative_pose`). An edge `Edge(i, j, z, info)` says "pose $j$ was measured at $z$ from pose
$i$", its error is $e = \text{t2v}(T(z)^{-1}T(x_i)^{-1}T(x_j))$ (`edge_error`), and the back end minimises
$\chi^2 = \sum e^\top \Omega e$ (`graph_error`) by **Gauss–Newton**: linearise every error ($A$ in the columns of
pose $i$, $B$ in those of pose $j$), solve $H\Delta = -b$ with one pose held fixed (`optimize_pose_graph`, whose
Jacobians are central differences). Odometry alone leaves every spring at rest; a **loop closure** pulls the loop
shut, and a wrong one wrecks it. $H$ has a nonzero block only where two poses share an edge. The front end aligns
two scans with **ICP** (`icp_2d(source, target)` returns the $T$ with $p_\text{target} = T\,p_\text{source}$): match
each point to its nearest neighbour, solve the best rigid motion in closed form (SVD), repeat.

Conventions, as in the main notebook: positions in metres, headings in radians counter-clockwise; the robot's own
frame has x forward and y to the left; `make_loop` drives once round a circle of radius 4 m in 40 poses, and its
edge list holds the 39 odometry edges first, then the loop closures.
"""))

CELLS.append(code(r"""
from r101.geometry import wrap_angle
from r101.kinematics import numeric_jacobian
from r101.slam import (v2t, t2v, relative_pose, Edge, edge_error, graph_error, optimize_pose_graph, make_loop,
                       absolute_trajectory_error, icp_2d)

ROOM = np.array([[0, 0], [6, 0], [6, 2.5], [3.5, 2.5], [3.5, 4], [0, 4]], dtype=float)   # 12.6's L-shaped room

def lidar_scan(pose, rng, n_rays=180, noise=0.01, room=ROOM):
    '''12.6's scanner: (n_rays, 2) points where rays from `pose` hit the walls, in the robot's frame (x forward,
    y left).'''
    bearings = np.linspace(-np.pi, np.pi, n_rays, endpoint=False)
    d = np.column_stack([np.cos(pose[2] + bearings), np.sin(pose[2] + bearings)])
    ranges = np.full(n_rays, np.inf)
    for p, q in zip(room, np.roll(room, -1, axis=0)):
        w, to_p = q - p, p - pose[:2]
        cross = d[:, 0] * w[1] - d[:, 1] * w[0]
        cross = np.where(np.abs(cross) < 1e-12, np.nan, cross)
        r = (to_p[0] * w[1] - to_p[1] * w[0]) / cross
        s = (to_p[0] * d[:, 1] - to_p[1] * d[:, 0]) / cross
        ranges = np.where((r > 0) & (s >= 0) & (s <= 1) & (r < ranges), r, ranges)
    ranges = ranges + noise * rng.standard_normal(n_rays)
    return np.column_stack([ranges * np.cos(bearings), ranges * np.sin(bearings)])

print("tools: v2t, t2v, relative_pose, Edge, edge_error, graph_error, optimize_pose_graph, make_loop, icp_2d, "
      "lidar_scan")
"""))

# ------------------------------------------------------------------------------------------------------ P12.1
CELLS += practice_cells("P12.1", "Where H is not zero", 1, "implement",
    r"""
12.5 said that a block of $H$ is nonzero only where two poses share an edge, so the matrix has the shape of the
graph. Predict that shape without building $H$: write `information_pattern(edges, N)`.

* **Receives** a list of `Edge` objects (only their `i` and `j` matter) and the number of poses `N`.
* **Returns** an `(N, N)` boolean array: entry `[a, b]` is `True` exactly when the 3×3 block of $H$ in the rows of
  pose $a$ and the columns of pose $b$ is nonzero, for any noise and any poses. A pose that no edge touches has an
  all-zero row and column.

The tests compare with the $H$ that `optimize_pose_graph` builds, which is switched off while your function runs.
Once it passes, count: how many blocks does a chain of $N$ poses with one loop closure have?
""",
    r"""
def information_pattern(edges, N):
    # YOUR CODE HERE: an (N, N) boolean array
    raise NotImplementedError
""",
    r"""
def _tests(fn):
    import r101.slam as slam
    def refuse(*args, **kwargs):
        raise AssertionError("optimize_pose_graph is switched off here: the pattern follows from the edges alone")

    def run(edges, N):
        space = getattr(fn, "__globals__", globals())               # the namespace the function looks names up in
        saved = space.get("optimize_pose_graph"), slam.optimize_pose_graph
        space["optimize_pose_graph"] = slam.optimize_pose_graph = refuse
        try:
            pattern = fn(list(edges), N)
        finally:
            space["optimize_pose_graph"], slam.optimize_pose_graph = saved
        assert pattern is not None, "return an (N, N) boolean array"
        pattern = np.asarray(pattern)
        assert pattern.shape == (N, N), f"one entry per pair of poses: shape ({N}, {N}), got {pattern.shape}"
        return pattern.astype(bool)

    def blocks_of_H(poses, edges):                                  # the nonzero 3 x 3 blocks of Gauss-Newton's H
        H = optimize_pose_graph(poses, edges, iters=1)[1]["H"]
        N = len(poses)
        return np.abs(H).reshape(N, 3, N, 3).sum(axis=(1, 3)) > 1e-9

    truth, odom, edges = make_loop(n=12, closures=((0, 11), (3, 8)), rng=np.random.default_rng(0))
    pattern = run(edges, 12)
    want = blocks_of_H(odom, edges)
    if not np.any(np.diag(pattern)):
        raise AssertionError("no diagonal block is set: an edge (i, j) writes Aᵀ Ω A into the block (i, i) and Bᵀ Ω B "
                             "into (j, j), as well as the two blocks between them")
    if np.array_equal(pattern, np.triu(want)):
        raise AssertionError("only the blocks above the diagonal are set: H is symmetric, and the edge (i, j) writes "
                             "the block (j, i) too")
    assert np.array_equal(pattern, want), (
        f"a loop of 12 poses with closures (0, 11) and (3, 8): blocks set where H has none: "
        f"{[tuple(map(int, p)) for p in np.argwhere(pattern & ~want)][:6]}, blocks missing: "
        f"{[tuple(map(int, p)) for p in np.argwhere(want & ~pattern)][:6]}")
    pairs = [(0, 1), (1, 2), (2, 0), (3, 4), (4, 3), (1, 2), (5, 1)]  # a repeated edge, a reversed one; 6 and 7 unused
    pattern = run([Edge(i, j, np.zeros(3), np.eye(3)) for i, j in pairs], 8)
    want = np.array([[1, 1, 1, 0, 0, 0, 0, 0],                       # worked out by hand
                     [1, 1, 1, 0, 0, 1, 0, 0],
                     [1, 1, 1, 0, 0, 0, 0, 0],
                     [0, 0, 0, 1, 1, 0, 0, 0],
                     [0, 0, 0, 1, 1, 0, 0, 0],
                     [0, 1, 0, 0, 0, 1, 0, 0],
                     [0, 0, 0, 0, 0, 0, 0, 0],
                     [0, 0, 0, 0, 0, 0, 0, 0]], dtype=bool)
    if pattern[6, 6] or pattern[7, 7]:
        raise AssertionError("poses 6 and 7 have no edge, yet their diagonal blocks are set: a pose that no edge "
                             "touches has an all-zero row and column of H")
    assert np.array_equal(pattern, want), (
        f"the edges {pairs} (one repeated, one reversed): expected the "
        f"pattern\n{want.astype(int)}\ngot\n{pattern.astype(int)}")
""",
    [r"""Write out what one edge contributes: $J^\top \Omega J$, where $J$ is nonzero only in the columns of pose $i$
(the block $A$) and pose $j$ (the block $B$). Which blocks of the product can be nonzero?""",
     r"""$J^\top \Omega J$ has the blocks $A^\top \Omega A$ at $(i, i)$, $A^\top \Omega B$ at $(i, j)$, $B^\top \Omega
A$ at $(j, i)$ and $B^\top \Omega B$ at $(j, j)$, and nothing else. $H$ is the sum over the edges, so start from all
`False` and set those four entries for every edge."""],
    r"""
def information_pattern(edges, N):
    pattern = np.zeros((N, N), dtype=bool)
    for e in edges:
        # J has blocks only in the columns of poses i and j, so Jᵀ Ω J writes (i, i), (i, j), (j, i) and (j, j)
        pattern[e.i, e.i] = pattern[e.j, e.j] = pattern[e.i, e.j] = pattern[e.j, e.i] = True
    return pattern
""", "information_pattern")

# ------------------------------------------------------------------------------------------------------ P12.2
CELLS += practice_cells("P12.2", "The Jacobians Gauss-Newton needs", 2, "derive and verify",
    r"""
`optimize_pose_graph` gets its Jacobians by central differences: twelve evaluations of `edge_error` per edge per
step. Real back ends use the closed form. Derive it: with $R_i, t_i$ the rotation and position of pose $i$ (and the
same for $j$ and for the measurement $z$), multiply out $T(z)^{-1}T(x_i)^{-1}T(x_j)$ and read off

$$e_{xy} = R_z^\top\big(R_i^\top (t_j - t_i) - t_z\big), \qquad e_\theta = \theta_j - \theta_i - \theta_z .$$

Then differentiate by the three numbers of pose $i$ and of pose $j$, and write `edge_jacobians(xi, xj, z)`.

* **Receives** the poses `xi`, `xj` and the measurement `z`, each `[x, y, theta]`.
* **Returns** `(A, B)`: the 3×3 Jacobians $A = \partial e / \partial x_i$ and $B = \partial e / \partial x_j$, rows
  $(e_x, e_y, e_\theta)$, columns $(x, y, \theta)$.

The tests compare with finite differences of `edge_error`; `numeric_jacobian` is switched off and `edge_error`
counted while your function runs.
""",
    r"""
def edge_jacobians(xi, xj, z):
    # YOUR CODE HERE: return (A, B), two 3 x 3 arrays, from a formula
    raise NotImplementedError
""",
    r"""
def _tests(fn):
    import r101.kinematics as kinematics
    def refuse(*args, **kwargs):
        raise AssertionError("numeric_jacobian is switched off here: derive A and B on paper and write the formulas")
    calls, space = [], getattr(fn, "__globals__", globals())         # the namespace the function looks names up in
    error = edge_error

    def run(xi, xj, z):
        saved = space.get("numeric_jacobian"), kinematics.numeric_jacobian, space.get("edge_error")
        space["numeric_jacobian"] = kinematics.numeric_jacobian = refuse
        space["edge_error"] = lambda *a: calls.append(1) or error(*a)
        try:
            out = fn(np.array(xi, dtype=float), np.array(xj, dtype=float), np.array(z, dtype=float))
        finally:
            space["numeric_jacobian"], kinematics.numeric_jacobian, space["edge_error"] = saved
        assert len(calls) <= 1, (f"edge_error was called {len(calls)} times for one pair of Jacobians: that is finite "
                                 "differences. Derive A and B and write them out")
        calls.clear()
        assert out is not None and len(out) == 2, "return a pair (A, B)"
        A, B = np.asarray(out[0], dtype=float), np.asarray(out[1], dtype=float)
        assert A.shape == (3, 3) and B.shape == (3, 3), f"A and B are 3 x 3, got {A.shape} and {B.shape}"
        return A, B

    def by_differences(xi, xj, z):
        A = numeric_jacobian(lambda x: error(x, xj, z), xi)
        B = numeric_jacobian(lambda x: error(xi, x, z), xj)
        return A, B

    xi, xj, z = np.array([1.0, 2.0, 0.4]), np.array([2.5, 2.8, 1.1]), np.array([1.6, 0.3, 0.65])
    A, B = run(xi, xj, z)
    A_fd, B_fd = by_differences(xi, xj, z)
    if np.allclose(A[:2, :2], -np.eye(2), atol=1e-6):
        raise AssertionError("A's position block is -I: the error is measured in the axes of z and of pose i, so the "
                             "position block is -R_zᵀ R_iᵀ, not -I")
    if np.allclose(B, -A_fd, atol=1e-6):
        raise AssertionError("B = -A: true for the position block, but the heading of pose i also turns the axes in "
                             "which t_j - t_i is measured, and that column has no counterpart in B")
    assert np.allclose(B, B_fd, atol=1e-6), (
        f"B differs from finite differences:\nexpected\n{B_fd.round(5)}\ngot\n{B.round(5)}")
    if np.allclose(A[:, :2], A_fd[:, :2], atol=1e-6) and np.allclose(A[:2, 2], -A_fd[:2, 2], atol=1e-6):
        raise AssertionError("the theta column of A has the wrong sign: the derivative of R_iᵀ = [[c, s], [-s, c]] by "
                             "theta_i is [[-s, c], [-c, -s]]")
    assert np.allclose(A, A_fd, atol=1e-6), (
        f"A differs from finite differences:\nexpected\n{A_fd.round(5)}\ngot\n{A.round(5)}")
    rng = np.random.default_rng(0)
    for _ in range(20):
        xi, xj, z = rng.uniform(-3, 3, 3), rng.uniform(-3, 3, 3), rng.uniform(-3, 3, 3)
        (A, B), (A_fd, B_fd) = run(xi, xj, z), by_differences(xi, xj, z)
        assert np.allclose(A, A_fd, atol=1e-6) and np.allclose(B, B_fd, atol=1e-6), (
            f"xi = {xi.round(2)}, xj = {xj.round(2)}, z = {z.round(2)}: the Jacobians differ from finite differences")
    truth, odom, edges = make_loop(n=10, rng=np.random.default_rng(2))      # the H of one Gauss-Newton step
    H = np.zeros((30, 30))
    for e in edges:
        A, B = run(odom[e.i], odom[e.j], e.z)
        J = np.zeros((3, 30)); J[:, 3 * e.i:3 * e.i + 3] = A; J[:, 3 * e.j:3 * e.j + 3] = B
        H += J.T @ e.info @ J
    assert np.allclose(H, optimize_pose_graph(odom, edges, iters=1)[1]["H"], rtol=1e-5, atol=1e-3), (
        "H assembled from your Jacobians differs from the one optimize_pose_graph builds")
""",
    [r"""$B$ is the easy one: $x_j$ enters only through $t_j$ (linearly) and $\theta_j$. In $A$, $\theta_i$ appears in
two places: in $e_\theta$, and inside $R_i^\top$, which turns the vector $t_j - t_i$.""",
     r"""With $c, s = \cos\theta_i, \sin\theta_i$: $R_i^\top = \begin{pmatrix} c & s \\ -s & c \end{pmatrix}$, and its
derivative by $\theta_i$ is $\begin{pmatrix} -s & c \\ -c & -s \end{pmatrix}$. Then
$\partial e_{xy}/\partial t_i = -R_z^\top R_i^\top$, $\partial e_{xy}/\partial t_j = R_z^\top R_i^\top$, and
$\partial e_\theta / \partial\theta_i = -1$, $\partial e_\theta/\partial\theta_j = +1$.""",
     r"""$A = \begin{pmatrix} -R_z^\top R_i^\top & R_z^\top \frac{dR_i^\top}{d\theta_i}(t_j - t_i) \\ 0 \;\; 0 & -1
\end{pmatrix}$, $B = \begin{pmatrix} R_z^\top R_i^\top & 0 \\ 0 \;\; 0 & 1 \end{pmatrix}$: fill a `np.zeros((3, 3))`
block by block. (The wrap of $e_\theta$ does not change its derivative.)"""],
    r"""
def edge_jacobians(xi, xj, z):
    c, s = np.cos(xi[2]), np.sin(xi[2])
    Ri_T = np.array([[c, s], [-s, c]])                         # R_iᵀ
    dRi_T = np.array([[-s, c], [-c, -s]])                      # its derivative by theta_i
    Rz_T = np.array([[np.cos(z[2]), np.sin(z[2])], [-np.sin(z[2]), np.cos(z[2])]])
    A, B = np.zeros((3, 3)), np.zeros((3, 3))
    A[:2, :2] = -Rz_T @ Ri_T                                   # moving pose i shifts e the other way, in z's axes
    A[:2, 2] = Rz_T @ dRi_T @ (xj[:2] - xi[:2])                # turning pose i turns the axes t_j - t_i is measured in
    A[2, 2] = -1.0
    B[:2, :2] = Rz_T @ Ri_T
    B[2, 2] = 1.0
    return A, B
""", "edge_jacobians")

# ------------------------------------------------------------------------------------------------------ P12.3
CELLS += practice_cells("P12.3", "The scan matcher that turns the wrong way", 2, "debug",
    r"""
A colleague wrote their own ICP for the plane. Instead of an SVD they use the closed form that only 2-D allows:
with both point sets centred, the best rotation angle is the atan2 of the summed cross products and the summed dot
products of the pairs (source point, target point); and they keep the guess as three numbers $(x, y, \theta)$. It
turns everything the wrong way: a scan and a copy of itself turned by a few degrees end up further apart than they
started. Once that is fixed it aligns copies perfectly, shifted or turned, but on two real scans of the L-shaped
room it lands a quarter of a metre from the truth. The function has **two bugs**, and the second shows only once
the first is fixed. Delete its first line, run the tests, then find and fix both.

* **Receives** `source` and `target`, two scans (`(n, 2)` arrays of points, each in its robot's frame), and `iters`.
* **Returns** the 3×3 transform $T$ with $p_\text{target} \approx T\,p_\text{source}$, as `icp_2d` does.

The tests compare with the truth. `icp_2d` is switched off while your function runs: the colleague's code is what
you fix.
""",
    r"""
def match_scans(source, target, iters=40):
    raise NotImplementedError("delete this line, run the tests, then find and fix the two bugs below")
    x, y, th = 0.0, 0.0, 0.0                                          # the guess, as three numbers
    centre_t = target.mean(axis=0)                                    # (the target never moves)
    for _ in range(iters):
        c, s = np.cos(th), np.sin(th)
        moved = source @ np.array([[c, -s], [s, c]]).T + [x, y]       # the source under the guess
        d2 = np.sum((moved[:, None, :] - target[None, :, :]) ** 2, axis=2)
        partner = target[np.argmin(d2, axis=1)]                       # each moved point's nearest target point
        centre_s = moved.mean(axis=0)
        a, b = moved - centre_s, partner - centre_t                   # both sets centred
        dth = np.arctan2(np.sum(a[:, 1] * b[:, 0] - a[:, 0] * b[:, 1]), np.sum(a * b))   # the best turn, 2-D
        c, s = np.cos(dth), np.sin(dth)
        R = np.array([[c, -s], [s, c]])
        x, y = R @ [x, y] + centre_t - R @ centre_s                   # the correction on top of the guess
        th = th + dth
    return v2t([x, y, th])
""",
    r"""
def _tests(fn):
    import r101.slam as slam
    def refuse(*args, **kwargs):
        raise AssertionError("icp_2d is switched off while match_scans runs: fix the colleague's code")
    space = getattr(fn, "__globals__", globals())                     # the namespace the function looks names up in

    def run(source, target, iters=40):
        saved = space.get("icp_2d"), slam.icp_2d
        space["icp_2d"] = slam.icp_2d = refuse
        try:
            T = fn(source.copy(), target.copy(), iters)
        finally:
            space["icp_2d"], slam.icp_2d = saved
        assert T is not None, "return the 3 x 3 transform"
        T = np.asarray(T, dtype=float)
        assert T.shape == (3, 3), f"return a 3 x 3 transform, got shape {T.shape}"
        return T

    def wrong_by(T, T_true):
        z, z_true = t2v(T), t2v(T_true)
        return 1000 * np.linalg.norm(z[:2] - z_true[:2]), np.rad2deg(abs(wrap_angle(z[2] - z_true[2])))

    rng = np.random.default_rng(0)
    pose_i, pose_j = np.array([1.5, 1.2, 0.2]), np.array([1.9, 1.4, 0.35])        # 12.6's two poses
    scan_i, scan_j = lidar_scan(pose_i, rng), lidar_scan(pose_j, rng)
    shifted = scan_i + np.array([0.06, -0.04])                                  # an exact copy, shifted
    T_turn = v2t([0.05, 0.02, 0.15])
    mm, deg = wrong_by(run(scan_i @ T_turn[:2, :2].T + T_turn[:2, 2], scan_i), np.linalg.inv(T_turn))
    if mm > 5 or deg > 0.2:
        raise AssertionError(f"a scan and a copy of it turned by 0.15 rad (8.6°) and shifted: the result is "
                             f"{mm:.0f} mm and {deg:.1f}° off. With matches this easy the step itself is the "
                             "suspect: print th after every iteration. Does it move towards -0.15 or away from it?")
    mm, deg = wrong_by(run(shifted, scan_i), v2t([-0.06, 0.04, 0.0]))
    assert mm < 5 and deg < 0.2, f"a copy shifted by 7 cm: the result is {mm:.0f} mm and {deg:.2f}° off"
    mm, deg = wrong_by(run(scan_j, scan_i), v2t(relative_pose(pose_i, pose_j)))
    if mm > 50:
        raise AssertionError(f"two real scans of the room, taken 0.45 m apart: the result is {mm:.0f} mm and "
                             f"{deg:.1f}° from the true relative pose, although copies align. Real scans see "
                             "different stretches of wall, so the points that are matched are not the whole of "
                             "either scan: which points does each of the two centres average?")
    assert mm < 15 and deg < 0.3, (
        f"two real scans: {mm:.0f} mm and {deg:.2f}° from the true relative pose (ICP gets ~1 cm)")
    for seed, pose_k in [(1, np.array([1.7, 1.0, 0.0])), (2, np.array([1.3, 1.5, 0.5]))]:
        scan_k = lidar_scan(pose_k, np.random.default_rng(seed))
        mm, deg = wrong_by(run(scan_k, scan_i), v2t(relative_pose(pose_i, pose_k)))
        assert mm < 20 and deg < 0.5, f"scans from {pose_i} and {pose_k}: {mm:.0f} mm and {deg:.2f}° from the truth"
""",
    [r"""Delete the first line and run the tests; read the first message. Then make a test of your own: a scan and a
copy of it turned by 0.1 rad, and print `th` after every iteration. Which way does it go, and which way should it?""",
     r"""Bug 1: the angle that turns the centred source points $a$ onto their partners $b$ is
$\operatorname{atan2}\big(\sum (a_x b_y - a_y b_x), \sum a \cdot b\big)$; the code has $b \times a$ in place of
$a \times b$, the opposite turn. Bug 2 shows on real scans: `centre_t` is the centre of the whole target scan, but
the step aligns the moved points with their partners, so it needs the partners' centre, which changes every
iteration.""",
     r"""`dth = np.arctan2(np.sum(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]), np.sum(a * b))`, and inside the loop
`centre_t = partner.mean(axis=0)`, before `a, b` are formed (it is used for the translation too)."""],
    r"""
def match_scans(source, target, iters=40):
    x, y, th = 0.0, 0.0, 0.0                                          # the guess, as three numbers
    for _ in range(iters):
        c, s = np.cos(th), np.sin(th)
        moved = source @ np.array([[c, -s], [s, c]]).T + [x, y]       # the source under the guess
        d2 = np.sum((moved[:, None, :] - target[None, :, :]) ** 2, axis=2)
        partner = target[np.argmin(d2, axis=1)]                       # each moved point's nearest target point
        centre_s, centre_t = moved.mean(axis=0), partner.mean(axis=0)  # bug 2: the partners' centre, every time
        a, b = moved - centre_s, partner - centre_t                   # both sets centred
        dth = np.arctan2(np.sum(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]), np.sum(a * b))   # bug 1: a x b
        c, s = np.cos(dth), np.sin(dth)
        R = np.array([[c, -s], [s, c]])
        x, y = R @ [x, y] + centre_t - R @ centre_s                   # the correction on top of the guess
        th = th + dth
    return v2t([x, y, th])
""", "match_scans")

# ------------------------------------------------------------------------------------------------------ P12.4
CELLS += practice_cells("P12.4", "Is the noise model honest?", 2, "measure",
    r"""
12.3 noted that the energy left at the minimum, $\chi^2_\text{min}$, came out "of the order" of the number of
error components that cannot be fitted away. That is no accident: if the information matrices are the true
inverse noise covariances, $\chi^2_\text{min}$ averages to the **degrees of freedom**, (number of edges × 3) −
(number of free pose numbers), the least-squares cousin of NEES and NIS. Measure it, for an honest noise model and
for a dishonest one.

Write `chi2_at_minimum(odom_scale, seeds)`.

* For each seed `s` in `range(seeds)`: build `make_loop(n=40, closures=((0, 39), (0, 20), (10, 30), (5, 35)),
  rng=np.random.default_rng(s))` (its default noise levels), multiply the information matrix of each of the **39
  odometry edges** (the first 39 of the list) by `odom_scale` (the closures keep theirs), optimise with
  `optimize_pose_graph` from the dead-reckoned poses with its default settings, and record the final $\chi^2$
  (`info["chi2"][-1]`).
* **Returns** `(mean_chi2, dof)`: the average of the recorded values, and the degrees of freedom of this graph (one
  pose is held fixed).

`odom_scale = 4` claims the odometer is twice as precise as it is; `0.25`, half as precise. Do not modify the edges
of `make_loop` in place (build new `Edge` objects).
""",
    r"""
def chi2_at_minimum(odom_scale, seeds):
    # YOUR CODE HERE: return (mean_chi2, dof)
    raise NotImplementedError
""",
    r"""
def _tests(fn):
    import base64, json
    # The numbers measured offline (10 seeds each), kept encoded as the hints are: the experiment is yours to run.
    # They are decoded only to say what it should have given, if yours gives otherwise.
    want = json.loads(base64.b64decode(
        "eyIxLjAiOiAxMS44NDcsICI0LjAiOiA0MS45NzQ4LCAiMC4yNSI6IDMuMDg1NSwgImRvZiI6IDEyfQ==").decode())
    for scale in (1.0, 4.0, 0.25):
        out = fn(scale, 10)
        assert out is not None and len(out) == 2, "return (mean_chi2, dof)"
        mean_chi2, dof = float(out[0]), out[1]
        assert dof == want["dof"], (
            f"the degrees of freedom of this graph are {want['dof']}, got {dof}: the error components of all the "
            "edges, minus the numbers the optimiser may move (pose 0 is held fixed)")
        expected = want[str(scale)]
        if scale == 1.0 and abs(mean_chi2 - expected) < 1.5 and not np.isclose(mean_chi2, expected, rtol=1e-3):
            raise AssertionError(f"odom_scale 1: {mean_chi2:.3f}, close to but not the {expected} the experiment "
                                 "gives: is every run built with its own np.random.default_rng(seed), from seed 0?")
        assert np.isclose(mean_chi2, expected, rtol=1e-3), (
            f"odom_scale {scale}: the mean of chi² at the minimum over 10 seeds is {expected} for the experiment as "
            f"specified, got {mean_chi2:.4f}. Scale only the 39 odometry edges, start from the dead-reckoned poses, "
            "and record info['chi2'][-1]")
""",
    [r"""Each seed is one experiment: build the loop, change only what the noise model claims about the odometer,
optimise, and keep the energy that is left. The degrees of freedom are a count, not a measurement: how many error
components are there, and how many numbers can the optimiser move?""",
     r"""`truth, odom, edges = make_loop(...)`; `scaled = [Edge(e.i, e.j, e.z, e.info * (odom_scale if k < 39 else 1.0))
for k, e in enumerate(edges)]`; `poses, info = optimize_pose_graph(odom, scaled)`; keep `info["chi2"][-1]`. The
degrees of freedom: `3 * len(edges) - 3 * 39`."""],
    r"""
def chi2_at_minimum(odom_scale, seeds):
    closures = ((0, 39), (0, 20), (10, 30), (5, 35))
    values = []
    for s in range(seeds):
        truth, odom, edges = make_loop(n=40, closures=closures, rng=np.random.default_rng(s))
        # claim a different precision for the odometry only: new Edge objects, the originals untouched
        scaled = [Edge(e.i, e.j, e.z, e.info * (odom_scale if k < 39 else 1.0)) for k, e in enumerate(edges)]
        poses, info = optimize_pose_graph(odom, scaled)
        values.append(info["chi2"][-1])
    dof = 3 * len(edges) - 3 * (len(odom) - 1)       # error components minus free numbers (pose 0 is held fixed)
    return float(np.mean(values)), dof
""", "chi2_at_minimum")

# ------------------------------------------------------------------------------------------------------ P12.5
CELLS += practice_cells("P12.5", "A cost that stops believing", 2, "extend",
    r"""
12.4's wrong loop closure bent the whole map, because a squared cost lets one edge with a huge error pull as hard
as it likes. A **robust cost** caps that pull. The Cauchy cost replaces each edge's $\chi^2_k = e_k^\top \Omega_k
e_k$ by $c^2 \log(1 + \chi^2_k / c^2)$: the same for small errors, growing only logarithmically for large ones.
Gauss-Newton can minimise it by **iteratively reweighted least squares**: at the current poses, give each edge the
weight

$$w_k = \frac{1}{1 + \chi^2_k / c^2},$$

optimise the ordinary weighted problem (each $\Omega_k$ multiplied by $w_k$) for a few steps, recompute the
weights at the new poses, and repeat. Write `robust_optimize(poses, edges, c=3.0, rounds=10, iters=10)`.

* **Receives** starting `poses` (`(N, 3)`), the `edges`, the scale `c` (in units of standard deviations), the number
  of reweighting `rounds`, and the Gauss-Newton `iters` per round.
* Each round: weights from the current poses, then `optimize_pose_graph(poses, weighted_edges, iters=iters)` from
  the current poses (pose 0 held fixed, as by default).
* **Returns** `(poses, weights)`: the final poses and the weights of the last round, one per edge in the order given.
  Do not modify the edges you are given.

The tests use 12.4's scene, the loop of 12.1 with its true closure and the wrong one between poses 8 and 39, and
a second lap: the map must end within 0.2 m of the truth (RMS), the wrong closure with a weight near 0, and every
good edge with most of its weight. They also run a single round from the true poses, whose weights they compare
with the formula's.
""",
    r"""
def robust_optimize(poses, edges, c=3.0, rounds=10, iters=10):
    poses = np.array(poses, dtype=float)
    # YOUR CODE HERE: return (poses, weights)
    raise NotImplementedError
""",
    r"""
def _tests(fn):
    def run(poses, edges, rounds=10, iters=10):
        kept = [(e.i, e.j, e.z.copy(), e.info.copy()) for e in edges]
        out = fn(poses.copy(), list(edges), c=3.0, rounds=rounds, iters=iters)
        assert out is not None and len(out) == 2, "return (poses, weights)"
        result, weights = np.asarray(out[0], dtype=float), np.asarray(out[1], dtype=float)
        assert result.shape == poses.shape, f"return the poses, shape {poses.shape}, got {result.shape}"
        assert weights.shape == (len(edges),), f"one weight per edge: shape ({len(edges)},), got {weights.shape}"
        assert all(e.i == i and e.j == j and np.array_equal(e.z, z) and np.array_equal(e.info, info)
                   for e, (i, j, z, info) in zip(edges, kept)), "the edges were modified: build weighted copies"
        assert np.allclose(result[0], poses[0]), "pose 0 is held fixed"
        return result, weights

    truth, odom, edges = make_loop(rng=np.random.default_rng(0))          # 12.4's scene
    closure = edges[39]
    bad = Edge(8, 39, closure.z.copy(), closure.info)
    _, first = run(truth, edges + [bad], rounds=1, iters=1)               # one round: the weights at these poses
    picked = first[[4, 13, 15, 39]]
    if np.allclose(picked, [0.29982, 0.32940, 0.33087, 0.53610], atol=1e-4):
        raise AssertionError("one round from the true poses: the weights of edges 4, 13, 15 and 39 came out "
                             "1 / (1 + chi² / c). chi² is a squared error in units of standard deviations, and so is "
                             "c², the square of the scale: w = 1 / (1 + chi² / c²)")
    if np.allclose(picked, [0.99385, 0.97624, 0.96922, 0.99812], atol=1e-4):
        raise AssertionError("one round from the true poses: the weights you return are those of the poses after the "
                             "round's optimisation. Return the weights the round used, computed at the poses it "
                             "started from")
    assert np.allclose(picked, [0.56229, 0.59573, 0.59733, 0.77613], atol=1e-4), (
        "one round from the true poses: the weights of edges 4, 13, 15 and 39 are (0.5623, 0.5957, 0.5973, 0.7761) "
        f"there (worked out offline), got {picked.round(4)}. Is each weight 1 / (1 + chi²_k / c²), with chi²_k of "
        "edge k at the poses the round starts from?")
    plain = absolute_trajectory_error(optimize_pose_graph(odom.copy(), edges + [bad])[0], truth)
    good = absolute_trajectory_error(optimize_pose_graph(odom.copy(), edges)[0], truth)
    poses, weights = run(odom, edges + [bad])
    error = absolute_trajectory_error(poses, truth)
    if weights[39] < 0.1 and weights[40] < 0.1 and error > 0.3:
        raise AssertionError(
            f"both loop closures ended with tiny weights ({weights[39]:.3f}, {weights[40]:.4f}) and the map is "
            f"{error:.2f} m off. At the dead-reckoned poses both closures disagree violently with the odometry: "
            "weights computed once, there, silence both. Recompute them at the poses of every round")
    if error > 0.3 and weights[40] > 0.1:
        raise AssertionError(
            f"the wrong closure keeps a weight of {weights[40]:.2f} and the map is {error:.2f} m off (plain least "
            f"squares: {plain:.2f} m). The weight must fall like 1 / (1 + chi² / c²): a large error, a weight near "
            "zero")
    assert error < 0.2, (f"with the wrong closure the map is {error:.2f} m off (plain least squares {plain:.2f} m, the "
                         f"correct graph {good:.2f} m)")
    assert weights[40] < 0.01, (
        f"the wrong closure (the last edge) should end with a weight near 0, got {weights[40]:.3f}")
    assert weights[39] > 0.5, f"the true closure (edge 39) should keep most of its weight, got {weights[39]:.3f}"
    assert weights[:39].min() > 0.5, "the odometry edges are all good: none should lose most of its weight"
    poses, weights = run(odom, edges)                                      # no outlier: as good as plain least squares
    assert absolute_trajectory_error(poses, truth) < good + 0.01, (
        "without an outlier the robust cost must do as well as least squares")
    truth, odom, edges = make_loop(rng=np.random.default_rng(3))           # another lap, another wrong closure
    bad = Edge(20, 39, edges[39].z.copy(), edges[39].info)
    poses, weights = run(odom, edges + [bad])
    assert absolute_trajectory_error(poses, truth) < 0.25 and weights[40] < 0.01, (
        f"a second lap with a wrong closure between poses 20 and 39: the map is "
        f"{absolute_trajectory_error(poses, truth):.2f} m off, the wrong edge's weight {weights[40]:.3f}")
""",
    [r"""The optimiser already does the inner work: it minimises a weighted sum of squares for whatever information
matrices it is given. Your function is the loop around it that decides those matrices, and the question is
where (at which poses) each round's weights must be computed.""",
     r"""One round: `chi2 = [e @ edge.info @ e for every edge, with e = edge_error(poses[i], poses[j], z)]`,
`w = 1 / (1 + chi2 / c**2)`, `weighted = [Edge(e.i, e.j, e.z, wk * e.info) ...]`, then
`poses, _ = optimize_pose_graph(poses, weighted, iters=iters)`. Repeat `rounds` times; the weights must come from
the poses of the round, not from the start.""",
     r"""Watch the two closures over the rounds: at the dead-reckoned poses both are stretched, the wrong one far more,
so the true one keeps a little more weight; each round the true closure's error shrinks and its weight comes back,
while the wrong one's grows. Return the last round's `np.array(w)`."""],
    r"""
def robust_optimize(poses, edges, c=3.0, rounds=10, iters=10):
    poses = np.array(poses, dtype=float)
    for _ in range(rounds):
        chi2 = np.array([edge_error(poses[e.i], poses[e.j], e.z) @ e.info @ edge_error(poses[e.i], poses[e.j], e.z)
                         for e in edges])
        weights = 1.0 / (1.0 + chi2 / c ** 2)           # the Cauchy weight: near 1 for small errors, 0 for huge
        weighted = [Edge(e.i, e.j, e.z, w * e.info) for e, w in zip(edges, weights)]
        poses, _ = optimize_pose_graph(poses, weighted, iters=iters)   # weights recomputed at these poses next round
    return poses, weights
""", "robust_optimize")

# ------------------------------------------------------------------------------------------------------ P12.6
CELLS += practice_cells("P12.6", "Point-to-line ICP", 3, "implement",
    r"""
12.6 noted that `icp_2d` leaves a centimetre of error even on good scans, because the two scans hit the walls at
different points, so no alignment puts every point *on* its nearest neighbour, and "point-to-line" ICP is what
practical scan matchers do. Build it. Each target point $q$ gets a **normal** $n$ (perpendicular to the wall
through it), and a source point $p$ matched to $q$ counts only its distance **to the wall**, $n \cdot (p - q)$:
sliding along a wall costs nothing. Write `icp_point_to_line(source, target, iters=20, T0=None,
max_distance=0.25)`.

* **Normals**: estimate each target point's from its neighbours in the target scan (for example: the direction of
  least spread of its 7 nearest target points, itself included). The sign does not matter.
* **Each iteration**: move the source by the current $T$; match each moved point $p$ to its nearest target point
  $q$; keep the pairs with $|p - q| <$ `max_distance` (points seen in one scan only have no partner); find the small
  motion $(t_x, t_y, \delta\theta)$ that minimises $\sum \big(n \cdot (p + t + \delta\theta\, p^\perp - q)\big)^2$
  with $p^\perp = (-p_y, p_x)$ (the motion of a point under a small turn about the origin); apply it on top of the
  current guess, `T = v2t([tx, ty, dtheta]) @ T`; stop early when it is below $10^{-9}$.
* **Returns** `(T, info)`: $T$ with $p_\text{target} \approx T\,p_\text{source}$, as for `icp_2d`, and
  `info["rmse"]`, the root mean square point-to-line distance of the kept pairs at each iteration.

The tests compare with the truth on 12.6's scans and with `icp_2d` on the same scans (point-to-line should be
several times more accurate), add a person who walks past the source scan only, start one case from a rough
guess, and end in a straight corridor, where sliding along the walls cannot be measured at all: the three
unknowns are then not all determined, and your solver must still return a step (`np.linalg.lstsq` returns the
smallest one; the normal equations would be singular).
""",
    r"""
def icp_point_to_line(source, target, iters=20, T0=None, max_distance=0.25):
    T = np.eye(3) if T0 is None else np.array(T0, dtype=float)
    # YOUR CODE HERE: return (T, {"rmse": [...]})
    raise NotImplementedError
""",
    r"""
def _tests(fn):
    def run(source, target, **kwargs):
        out = fn(source.copy(), target.copy(), **kwargs)
        assert out is not None and len(out) == 2, "return (T, info)"
        T = np.asarray(out[0], dtype=float)
        assert T.shape == (3, 3), f"return a 3 x 3 transform, got shape {T.shape}"
        assert np.allclose(T[:2, :2] @ T[:2, :2].T, np.eye(2), atol=1e-9) and np.allclose(T[2], [0, 0, 1]), (
            "T must be a rigid transform: build each step with v2t and multiply")
        return T, out[1]

    def wrong_by(T, T_true):
        z, z_true = t2v(T), t2v(T_true)
        return 1000 * np.linalg.norm(z[:2] - z_true[:2]), np.rad2deg(abs(wrap_angle(z[2] - z_true[2])))

    pose_i, pose_j = np.array([1.5, 1.2, 0.2]), np.array([1.9, 1.4, 0.35])
    for noise in (0.0, 0.01):
        rng = np.random.default_rng(0)
        scan_i, scan_j = lidar_scan(pose_i, rng, noise=noise), lidar_scan(pose_j, rng, noise=noise)
        T_true = v2t(relative_pose(pose_i, pose_j))
        T, info = run(scan_j, scan_i, iters=20, T0=None, max_distance=0.25)
        mm, deg = wrong_by(T, T_true)
        mm_p2p, deg_p2p = wrong_by(icp_2d(scan_j, scan_i, iters=50)[0], T_true)
        if mm > 200:
            raise AssertionError(f"noise {noise}: the result is {mm:.0f} mm and {deg:.1f}° off. Print info['rmse'] "
                                 "over the iterations: if it grows, the step goes the wrong way (the sign of the "
                                 "right-hand side of the least squares, or the order T = step @ T)")
        assert len(info["rmse"]) >= 2 and info["rmse"][-1] < info["rmse"][0], (
            "info['rmse'] holds one point-to-line rms distance per iteration, and it falls as the scans align")
        assert mm < 3 and deg < 0.05, (
            f"noise {noise}: point-to-line ICP is {mm:.1f} mm and {deg:.3f}° off; point-to-point gets {mm_p2p:.1f} mm "
            f"and {deg_p2p:.3f}°, and point-to-line should do several times better (under 3 mm and 0.05°)")
    # Someone walks past when the source scan is taken: 30 points of a person, 1 m ahead, with no partner in the target.
    rng = np.random.default_rng(5)
    scan_i, scan_j = lidar_scan(pose_i, rng), lidar_scan(pose_j, rng)
    angle = np.linspace(-np.pi / 2, np.pi / 2, 30) + np.pi
    person = np.array([1.0, 0.3]) + 0.15 * np.column_stack([np.cos(angle), np.sin(angle)])
    T_alone, _ = run(scan_j, scan_i, iters=20, T0=None, max_distance=0.25)
    T, info = run(np.vstack([scan_j, person]), scan_i, iters=20, T0=None, max_distance=0.25)
    mm, deg = wrong_by(T, T_alone)
    assert mm < 1 and deg < 0.02, (
        f"a person in the source scan only moves the result by {mm:.1f} mm and {deg:.3f}°: the person's points have no "
        "partner in the target, and pairs farther apart than max_distance must be left out")
    # A turn of 90 degrees from a rough guess, as 12.6's front end would get from odometry.
    pose_k = np.array([1.9, 1.4, pose_i[2] + np.pi / 2])
    scan_k = lidar_scan(pose_k, np.random.default_rng(90))
    z_true = relative_pose(pose_i, pose_k)
    T, info = run(scan_k, scan_i, iters=30, T0=v2t(z_true + [0.15, -0.10, 0.2]), max_distance=0.25)
    mm, deg = wrong_by(T, v2t(z_true))
    assert mm < 5 and deg < 0.1, (f"a 90° turn, from a guess 18 cm and 0.2 rad off: {mm:.1f} mm and {deg:.2f}° off. "
                                  "(The small motion is found for points already moved by T: is it applied on top of "
                                  "the guess, T = step @ T?)")
    # Two walls of a corridor only: sliding along them is free, but the guess is kept along the corridor.
    corridor = np.vstack([np.column_stack([np.linspace(-3, 3, 120), np.full(120, 1.0)]),
                          np.column_stack([np.linspace(-3, 3, 120), np.full(120, -1.0)])])
    T_shift = v2t([0.0, 0.05, 0.02])
    moved = corridor[::2] @ T_shift[:2, :2].T + T_shift[:2, 2]
    try:
        T, info = run(moved, corridor, iters=20, T0=None, max_distance=0.25)
    except np.linalg.LinAlgError as error:
        raise AssertionError(f"in a straight corridor the solver failed ({error}): sliding along the walls changes no "
                             "residual, so the three unknowns are not all determined. np.linalg.lstsq still returns "
                             "the smallest step that fits") from None
    z = t2v(T)
    assert abs(z[1] + 0.05 * np.cos(0.02)) < 0.003 and abs(z[2] + 0.02) < 0.002, (
        "in a corridor the sideways shift and the turn are measurable: expected about (?, -0.05, -0.02), got "
        f"{z.round(3)}")
""",
    [r"""Two pieces are new compared with `icp_2d`: a normal per target point, and a step that is a small linear least
squares problem in three unknowns instead of an SVD. For the step, write the residual of one pair after a small
motion, and notice that it is linear in $(t_x, t_y, \delta\theta)$.""",
     r"""Normals: for target point $k$, take its 7 nearest target points, subtract their mean, and the last right
singular vector of that 7×2 matrix is the direction of least spread. Residual after the step:
$n \cdot (p - q) + n_x t_x + n_y t_y + \delta\theta\,(n_y p_x - n_x p_y)$. Stack one row
$[n_x, n_y, n_y p_x - n_x p_y]$ per kept pair into $A$ and $r_k = n \cdot (p - q)$ into $r$.""",
     r"""Solve `delta = np.linalg.lstsq(A, -r, rcond=None)[0]`, then `T = v2t(delta) @ T`; record
`np.sqrt(np.mean(r ** 2))`; stop when `np.abs(delta).max() < 1e-9`. Matching: `d2 = ((moved[:, None] -
target[None]) ** 2).sum(-1)`, `k = d2.argmin(axis=1)`, keep `np.sqrt(d2[np.arange(n), k]) < max_distance`."""],
    r"""
def icp_point_to_line(source, target, iters=20, T0=None, max_distance=0.25):
    T = np.eye(3) if T0 is None else np.array(T0, dtype=float)
    d2 = np.sum((target[:, None] - target[None]) ** 2, axis=2)
    normals = np.zeros_like(target)
    for k, near in enumerate(np.argsort(d2, axis=1)[:, :7]):           # each target point and its 6 nearest neighbours
        spread = target[near] - target[near].mean(axis=0)
        normals[k] = np.linalg.svd(spread, full_matrices=False)[2][-1]  # least spread: the wall's normal
    rmse = []
    for _ in range(iters):
        moved = (T[:2, :2] @ source.T).T + T[:2, 2]                    # the source under the current guess
        d2 = np.sum((moved[:, None] - target[None]) ** 2, axis=2)
        k = np.argmin(d2, axis=1)
        keep = np.sqrt(d2[np.arange(len(moved)), k]) < max_distance  # points seen in one scan only have no partner
        p, q, n = moved[keep], target[k[keep]], normals[k[keep]]
        r = np.sum(n * (p - q), axis=1)                                 # distances to the walls
        rmse.append(float(np.sqrt(np.mean(r ** 2))))
        A = np.column_stack([n[:, 0], n[:, 1], n[:, 1] * p[:, 0] - n[:, 0] * p[:, 1]])   # d r / d(tx, ty, dtheta)
        delta = np.linalg.lstsq(A, -r, rcond=None)[0]                   # the small motion that zeroes them best
        T = v2t(delta) @ T
        if np.abs(delta).max() < 1e-9:
            break
    return T, {"rmse": rmse}
""", "icp_point_to_line")
