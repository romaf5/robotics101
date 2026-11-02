"""Practice · Part 13 · Perception: six tasks, from depth against range to a camera's pose from known points and a
box pose that survives a noisy sensor."""
from common import md, code, practice_cells

PART = 13
CELLS = []

CELLS.append(md(r"""
---
# Part 13 · Perception

**What Part 13 taught** (`03_planning_and_estimation.ipynb`, Part 13): a camera is a **projection**,
$u = f_x\,x/z + c_x$, $v = f_y\,y/z + c_y$, in the computer-vision frame (x right, y down, z forward); the intrinsics
$K$ hold $f$ and the principal point, and pixel $(c, r)$ is centred at $(c + 0.5, r + 0.5)$. The extrinsics
$T_{wc}$ (`T_world_cam`) put the camera in the world, and `project(K, T_world_cam, points)` goes from world points to
pixels and depths. A depth image holds $z$ along the viewing axis (not the distance along the ray), and
**back-projection** inverts the projection: `backproject(K, depth)` gives camera-frame points and their pixels,
`depth_to_world` world points. **RANSAC** (`ransac_plane`) finds the table by consensus, `euclidean_clusters`
separates the objects, and `box_pose_from_points` gives a box's top face, fragile under noise because it keeps only
the points within 2 mm of the highest. Two views give depth by triangulation.

Conventions, as in the main notebook: the world's z points up and the table is $z = 0$; depths and positions in
metres; image arrays are indexed `image[row, column]` = `image[v, u]`. The last setup cell defined a **synthetic
depth camera**: `render_depth_boxes` ray-casts a floor and some boxes for any $K$ and camera pose, `camera_looking`
builds a camera pose from where it is and where it looks, and `K_CAM`, `T_OVERHEAD` are Part 13's overhead camera.
"""))

CELLS.append(code(r"""
from r101.geometry import make_T, inv_T, rotx, rotz, transform_points
from r101.perception import (camera_intrinsics, project, backproject, depth_to_world, ransac_plane,
                             euclidean_clusters, box_pose_from_points)

print("tools: project, backproject, depth_to_world, ransac_plane, euclidean_clusters, box_pose_from_points, "
      "camera_looking, render_depth_boxes, K_CAM, T_OVERHEAD")
"""))

# ------------------------------------------------------------------------------------------------------ P13.1
CELLS += practice_cells("P13.1", "Depth is not range", 1, "implement",
    r"""
13.3 warned that a depth image holds $z$, the distance along the viewing axis, while a laser scanner reports the
**range**, the distance along the ray, and that mixing them bends flat walls into bowls. Convert one into the
other: write `depth_to_range(depth, K)`.

* **Receives** a depth image `depth` (an `(H, W)` array, metres; `np.inf` or 0 where there is no reading) and the
  intrinsics `K` (do not assume $f_x = f_y$ or a centred principal point).
* **Returns** an array of the same shape: at each pixel, the distance from the lens to the point it sees, along
  that pixel's ray through its **centre**; `np.inf` and 0 stay as they are.

`backproject` and `depth_to_world` are switched off while your function runs: work it out from the pinhole model.
""",
    r"""
def depth_to_range(depth, K):
    depth = np.asarray(depth, dtype=float)
    # YOUR CODE HERE: an array shaped like depth
    raise NotImplementedError
""",
    r"""
def _tests(fn):
    import r101.perception as perception
    def refuse(*args, **kwargs):
        raise AssertionError("backproject and depth_to_world are switched off here: use the pinhole model directly")

    def run(depth, K):
        space = getattr(fn, "__globals__", globals())               # the namespace the function looks names up in
        names = ("backproject", "depth_to_world")
        saved = [space.get(n) for n in names] + [getattr(perception, n) for n in names]
        for n in names:
            space[n] = refuse
            setattr(perception, n, refuse)
        try:
            out = fn(depth.copy(), K.copy())
        finally:
            for n, a, b in zip(names, saved[:2], saved[2:]):
                space[n] = a
                setattr(perception, n, b)
        assert out is not None, "return the range image, an array shaped like depth"
        out = np.asarray(out, dtype=float)
        assert out.shape == depth.shape, f"return an array of the image's shape {depth.shape}, got {out.shape}"
        return out

    K = np.array([[100.0, 0.0, 4.0], [0.0, 80.0, 3.0], [0.0, 0.0, 1.0]])   # a tiny camera: 8 columns, 6 rows
    flat = np.full((6, 8), 2.0)                                     # a wall facing the camera, 2 m away
    got = run(flat, K)
    pixel = got[1, 5]                                               # row 1, column 5: numbers worked out by hand
    if np.isclose(pixel, 1.9994237, atol=1e-6):
        raise AssertionError("the range came out shorter than the depth: a ray that leaves the axis travels further "
                             "than z to reach the same depth, so the range is z times a factor >= 1")
    if np.isclose(pixel, 2.0007249, atol=1e-6):
        raise AssertionError("pixel (row 1, column 5) came out 2.0007249 m away, along the ray through its corner. "
                             "Each pixel's ray goes through its centre: u = column + 0.5, v = row + 0.5")
    if np.isclose(pixel, 2.0016009, atol=1e-6):
        raise AssertionError("rows and columns are swapped: u counts columns (axis 1 of the image) and goes with fx "
                             "and cx; v counts rows (axis 0) and goes with fy and cy")
    if np.isclose(pixel, 2.0004499, atol=1e-6):
        raise AssertionError("fx was used for both axes: this camera has fx = 100 and fy = 80 (K[1, 1])")
    assert np.isclose(pixel, 2.0005765, atol=1e-6), (
        f"pixel (row 1, column 5) of a wall 2 m away is 2.0005765 m away, got {pixel:.7f}")
    assert np.isclose(got[0, 0], 2.0022004, atol=1e-6), (
        f"pixel (row 0, column 0) is 2.0022004 m away, got {got[0, 0]:.7f}")
    assert np.isclose(got[3, 4], 2.0000641, atol=1e-6), (
        f"pixel (row 3, column 4), half a pixel from the axis, is 2.0000641 m away, got {got[3, 4]:.7f}")
    assert np.all(got >= flat), "a range is never shorter than the depth"
    assert np.isclose(got[5, 7], 2.0022004, atol=1e-6), (
        f"pixel (row 5, column 7) is 2.0022004 m away, got {got[5, 7]:.7f}")
    holes = flat.copy(); holes[1, 2] = np.inf; holes[4, 6] = 0.0
    got = run(holes, K)
    assert np.isinf(got[1, 2]) and got[4, 6] == 0.0, "np.inf (nothing in view) and 0 (no reading) must stay as they are"
    assert not np.any(np.isnan(got)), "no NaN in the result"
    depth = render_depth_boxes(K_CAM, T_OVERHEAD, 640, 480, [(0.5, -0.1, 0.3, 0.06, 0.04, 0.05)])
    got = run(depth, K_CAM)
    for pixel, want in [((0, 0), 1.423330), ((479, 639), 1.423330), ((300, 100), 1.341344), ((275, 391), 1.254955)]:
        assert np.isclose(got[pixel], want, atol=1e-5), (                 # numbers worked out offline
            f"the overhead camera's image of a box: pixel {pixel} (row, column) sees a point {want} m away, "
            f"got {got[pixel]:.6f}")
""",
    [r"""A pixel's ray passes through the point $(x/z, y/z, 1)$ at depth 1. How long is the ray from the lens to there,
and how does that length scale when the depth is $z$ instead of 1?""",
     r"""For the pixel in row $r$, column $c$: $x/z = (c + 0.5 - c_x)/f_x$ and $y/z = (r + 0.5 - c_y)/f_y$, so
the range is $z\sqrt{1 + (x/z)^2 + (y/z)^2}$. Build the two ratios for the whole image with
`rows, cols = np.indices(depth.shape)`.""",
     r"""`factor = np.sqrt(1 + ((cols + 0.5 - K[0, 2]) / K[0, 0]) ** 2 + ((rows + 0.5 - K[1, 2]) / K[1, 1]) ** 2)`, then
`depth * factor`: infinity times a factor is still infinity, and 0 stays 0."""],
    r"""
def depth_to_range(depth, K):
    depth = np.asarray(depth, dtype=float)
    rows, cols = np.indices(depth.shape)
    x = (cols + 0.5 - K[0, 2]) / K[0, 0]                    # x / z of each pixel's ray (through the pixel's centre)
    y = (rows + 0.5 - K[1, 2]) / K[1, 1]                    # y / z
    return depth * np.sqrt(1.0 + x ** 2 + y ** 2)           # the ray's length per unit of depth, times the depth
""", "depth_to_range")

# ------------------------------------------------------------------------------------------------------ P13.2
CELLS += practice_cells("P13.2", "How high is the camera?", 2, "derive and verify",
    r"""
A camera on a mobile robot sees mostly floor. Fit a plane to the floor's points **in the camera's own frame** and
you can read off where the camera is relative to the floor, without any calibration target: its height, how far
it is pitched down, and how far it is rolled. Robots re-check their camera mounting this way.

The camera is posed as `camera_looking(position, yaw, pitch, roll)` builds it: level and looking horizontally,
then pitched down by `pitch` about its own x axis, then rolled by `roll` about its optical axis. Work out on paper
what the floor's upward normal is in the camera's frame as a function of the pitch and the roll, invert that, and
write `camera_height_and_tilt(n, d)`.

* **Receives** the floor's plane in the camera frame, $n \cdot p + d = 0$ with $|n| = 1$, exactly as a fit returns
  it: **either** of its two normals may come back.
* **Returns** `(height, pitch, roll)`: the camera's height above the floor (m, positive), and the pitch and roll
  (rad) that `camera_looking` would need to reproduce the camera's orientation relative to the floor, with pitch in
  $(-\pi/2, \pi/2)$ and roll in $(-\pi, \pi]$.

The yaw cannot be recovered from a flat floor (turning about the vertical changes nothing the camera sees of it).
The tests end with the whole chain: a rendered depth image, `backproject`, `ransac_plane`, your function.
""",
    r"""
def camera_height_and_tilt(n, d):
    n = np.asarray(n, dtype=float)
    # YOUR CODE HERE: return (height, pitch, roll)
    raise NotImplementedError
""",
    r"""
def _tests(fn):
    def run(n, d):
        out = fn(np.array(n, dtype=float), float(d))
        assert out is not None and len(out) == 3, "return (height, pitch, roll)"
        return tuple(float(v) for v in out)

    def floor_plane(T):                                             # the plane z = 0, written in the camera's frame
        return T[:3, :3].T @ np.array([0.0, 0.0, 1.0]), float(T[2, 3])

    T = camera_looking([0.0, 0.0, 1.2], 0.3, np.deg2rad(25), 0.0)
    n, d = floor_plane(T)
    h, pitch, roll = run(n, d)
    if np.isclose(h, 1.2) and np.isclose(pitch, np.deg2rad(65), atol=1e-6):
        raise AssertionError("a pitch of 65° for a camera pitched down by 25°: that is the angle between the optical "
                             "axis and the floor's normal; the pitch is measured from the horizontal")
    if np.isclose(h, 1.2) and np.isclose(pitch, -np.deg2rad(25), atol=1e-6):
        raise AssertionError("the pitch has the wrong sign: camera_looking's pitch is positive when the camera looks "
                             "down")
    assert np.isclose(h, 1.2) and np.isclose(pitch, np.deg2rad(25)) and np.isclose(roll, 0.0, atol=1e-9), (
        f"a camera 1.2 m up, pitched down 25°, not rolled: expected (1.2, {np.deg2rad(25):.4f}, 0), got "
        f"({h:.4f}, {pitch:.4f}, {roll:.4f})")
    h2, pitch2, roll2 = run(-n, -d)                                 # the same plane, the other normal
    if h2 < 0 or not np.isclose(pitch2, pitch):
        raise AssertionError(f"with the plane's other normal (-n, -d) the answer changed to ({h2:.3f}, {pitch2:.3f}, "
                             f"{roll2:.3f}): a fit may return either normal. Pick the one that points from the floor "
                             "towards the camera (the camera is at p = 0: which sign of d puts it on that side?)")
    assert np.isclose(h2, 1.2) and np.isclose(roll2, 0.0, atol=1e-9), "the other normal must give the same answer"
    rng = np.random.default_rng(0)
    for _ in range(30):
        height, pitch, roll = rng.uniform(0.3, 2.0), rng.uniform(-1.3, 1.3), rng.uniform(-np.pi, np.pi)
        T = camera_looking(rng.uniform(-1, 1, 3) * [1, 1, 0] + [0, 0, height], rng.uniform(-np.pi, np.pi), pitch, roll)
        n, d = floor_plane(T)
        sign = rng.choice([-1.0, 1.0])
        got = run(sign * n, sign * d)
        if np.isclose(got[0], height) and np.isclose(got[1], pitch) and np.isclose(got[2], -roll):
            raise AssertionError("the roll has the wrong sign (check it with a camera rolled by +0.5 rad)")
        assert np.allclose(got, (height, pitch, roll), atol=1e-6), (
            f"height {height:.3f}, pitch {pitch:.3f}, roll {roll:.3f}: got {np.round(got, 3)}")
    K = camera_intrinsics(np.deg2rad(45), 320, 240)                  # the whole chain, from a depth image
    T = camera_looking([0.2, -0.4, 0.9], 0.7, np.deg2rad(35), np.deg2rad(-4))
    depth = render_depth_boxes(K, T, 320, 240, [(1.2, 0.3, 0.2, 0.3, 0.2, 0.25)])
    depth = depth + np.random.default_rng(1).normal(0.0, 0.002, depth.shape)
    points, _ = backproject(K, depth)                                # camera frame: no extrinsics needed
    n, d, _ = ransac_plane(points, 200, 0.006, np.random.default_rng(2))
    h, pitch, roll = run(n, d)
    assert abs(h - 0.9) < 0.003 and abs(np.rad2deg(pitch) - 35) < 0.3 and abs(np.rad2deg(roll) + 4) < 0.3, (
        f"from a noisy depth image with a box in view: expected (0.9 m, 35°, -4°), got ({h:.3f} m, "
        f"{np.rad2deg(pitch):.1f}°, {np.rad2deg(roll):.1f}°)")
""",
    [r"""The floor's upward normal is the world's $z$ axis; in the camera's frame it is $R^\top (0, 0, 1)$ with $R$ the
camera's orientation. Multiply out what `camera_looking` builds (the yaw drops out) and you get a unit vector in
terms of pitch and roll alone. And $d$: what is $n \cdot p + d$ at the camera itself, $p = 0$?""",
     r"""With the yaw gone, $R^\top (0, 0, 1) = R_z(\text{roll})^\top R_x(-\text{pitch})^\top \text{LEVEL}^\top (0, 0,
1)$. $\text{LEVEL}^\top (0, 0, 1) = (0, -1, 0)$ (the floor is "down" for a level camera). Applying the two rotations
gives $n_\text{up} = (-\cos\varphi \sin\psi,\; -\cos\varphi \cos\psi,\; -\sin\varphi)$. For the upward normal
$d$ is the height (positive); if $d < 0$, flip both $n$ and $d$.""",
     r"""After the flip: `height = d`, `pitch = np.arcsin(-n[2])`, `roll = np.arctan2(-n[0], -n[1])`."""],
    r"""
def camera_height_and_tilt(n, d):
    n = np.asarray(n, dtype=float)
    if d < 0:                                    # a fit may return either normal: take the one pointing to the camera
        n, d = -n, -d
    # the upward normal in the camera frame is (-cos(pitch) sin(roll), -cos(pitch) cos(roll), -sin(pitch))
    pitch = np.arcsin(np.clip(-n[2], -1.0, 1.0))
    roll = np.arctan2(-n[0], -n[1])
    return d, pitch, roll                        # the camera, at p = 0, is n · 0 + d = d above the floor
""", "camera_height_and_tilt")

# ------------------------------------------------------------------------------------------------------ P13.3
CELLS += practice_cells("P13.3", "A real sensor's depth image", 2, "debug",
    r"""
Real depth cameras do not return metres and infinities: they return `uint16` images in **millimetres**, with **0**
where they have no reading (a shiny surface, a shadow next to an edge) and **65535** where the surface is beyond
their range. A colleague adapted 13.3's back-projection to such a sensor, working on the flattened image. On the
robot's camera there is a blob of points at the camera itself, and once that is fixed the table comes out tilted
instead of flat. The function has **two bugs**, and the second shows only once the first is fixed. Delete its
first line, run the tests, then find and fix both.

* **Receives** `depth_mm` (an `(H, W)` `uint16` array: millimetres, 0 = no reading, 65535 = beyond range), `K` and
  `T_world_cam`.
* **Returns** the `(M, 3)` world points of the pixels that have a reading, in the order of the pixels row by row.

`backproject` and `depth_to_world` are switched off while it runs: the colleague's code is what you fix.
""",
    r"""
def cloud_from_sensor(depth_mm, K, T_world_cam):
    raise NotImplementedError("delete this line, run the tests, then find and fix the two bugs below")
    H, W = depth_mm.shape
    flat = depth_mm.ravel()
    idx = np.flatnonzero(flat < 65535)                             # 65535: beyond the sensor's range
    rows, cols = np.unravel_index(idx, (H, W))                     # each kept pixel's row and column
    z = flat[idx] / 1000.0                                         # millimetres -> metres
    x = (cols + 0.5 - K[0, 2]) * z / K[0, 0]                       # through the pixel's centre
    y = (rows + 0.5 - K[1, 2]) * z / K[1, 1]
    cam = np.column_stack([x, y, z])                               # one point per row, in the camera frame
    return cam @ T_world_cam[:3, :3] + T_world_cam[:3, 3]          # into the world
""",
    r"""
def _tests(fn):
    import r101.perception as perception
    def refuse(*args, **kwargs):
        raise AssertionError("backproject and depth_to_world are switched off here: fix the colleague's code")

    def run(depth_mm, K, T):
        space = getattr(fn, "__globals__", globals())               # the namespace the function looks names up in
        names = ("backproject", "depth_to_world")
        saved = [space.get(n) for n in names] + [getattr(perception, n) for n in names]
        for n in names:
            space[n] = refuse
            setattr(perception, n, refuse)
        try:
            points = fn(depth_mm.copy(), K, T)
        finally:
            for n, a, b in zip(names, saved[:2], saved[2:]):
                space[n] = a
                setattr(perception, n, b)
        assert points is not None, "return the (M, 3) world points"
        return np.asarray(points, dtype=float)

    box = (0.48, -0.12, 0.4, 0.08, 0.05, 0.06)                        # one box on the table, 6 cm tall
    T_cam = camera_looking([1.0, 0.0, 0.9], np.pi, np.deg2rad(50))      # a camera looking back at the table, 50° down
    depth = render_depth_boxes(K_CAM, T_cam, 640, 480, [box])
    depth_mm = np.round(depth * 1000).astype(np.uint16)
    rng = np.random.default_rng(0)
    depth_mm[rng.random(depth_mm.shape) < 0.05] = 0                   # 5% of the pixels without a reading
    depth_mm[100:140, 500:560] = 0                                    # and a patch the sensor cannot see
    depth_mm[0:24, 0:80] = 65535                                      # and a corner it reports as beyond range
    points = run(depth_mm, K_CAM, T_cam)
    assert points.ndim == 2 and points.shape[1] == 3, f"return an (M, 3) array, got shape {points.shape}"
    assert np.all(np.isfinite(points)), (
        f"{np.sum(~np.all(np.isfinite(points), axis=1))} points are nan or inf: drop the pixels without a reading "
        "(0) or beyond range (65535) from the cloud; do not keep them as nan or inf")
    far = np.linalg.norm(points - T_cam[:3, 3], axis=1).max()
    assert far < 60, (f"points come out {far:.1f} m from the camera: 65535 is the sensor's 'beyond range', not a "
                      "distance")
    assert far < 20, f"points come out up to {far:.0f} m away: the image holds millimetres, and the cloud is in metres"
    at_camera = np.linalg.norm(points - T_cam[:3, 3], axis=1) < 0.01
    if at_camera.any():
        raise AssertionError(f"{at_camera.sum()} points sit at the camera itself: a pixel without a reading holds 0, "
                             "and 0 mm back-projects to the lens. Which values of the image does the colleague's "
                             "test let through?")
    assert len(points) == 287802, (
        f"287802 pixels have a reading (counted offline); you returned {len(points)} points")
    table = points[np.linalg.norm(points[:, :2] - box[:2], axis=1) > 0.1]       # well away from the box
    if np.abs(table[:, 2]).max() > 0.002:
        raise AssertionError(f"the table is not flat: its points range from z = {table[:, 2].min():.3f} to "
                             f"{table[:, 2].max():.3f} m. Take one pixel through by hand: its point in the camera "
                             "frame first (is it right?), then in the world")
    top = points[points[:, 2] > 0.055]
    assert np.allclose(top[:, :2].mean(axis=0), box[:2], atol=0.003), (
        f"the top of the box comes out centred at {top[:, :2].mean(axis=0).round(3)}, it stands at {box[:2]}")
    for k, want in [(0, [-0.284146, -0.405097, -0.000166]), (143901, [0.250801, -0.179763, 0.000021]),
                    (-1, [0.579564, 0.342439, -0.000403])]:                # worked out offline
        assert np.allclose(points[k], want, atol=1e-5), (
            f"point {k} should be {want} (worked out offline), got {points[k].round(6)}: is each pixel "
            "back-projected through its centre, and do the points come in the order of the pixels, row by row?")
""",
    [r"""Delete the first line and run the tests: the first message is about points at the camera. Which values of
the image does `idx` keep? The second is about the table: take one pixel through by hand, its point in the camera
frame first, then in the world.""",
     r"""Bug 1: only 65535 is dropped; a 0, no reading, back-projects to depth 0, the lens itself. Bug 2: for points
stored as rows, $p_\text{world} = R\,p_\text{cam} + t$ becomes `cam @ R.T + t`; `cam @ R` turns them by $R^\top$,
the other way.""",
     r"""`idx = np.flatnonzero((flat > 0) & (flat < 65535))`, and
`return cam @ T_world_cam[:3, :3].T + T_world_cam[:3, 3]`."""],
    r"""
def cloud_from_sensor(depth_mm, K, T_world_cam):
    H, W = depth_mm.shape
    flat = depth_mm.ravel()
    idx = np.flatnonzero((flat > 0) & (flat < 65535))              # bug 1: 0 is no reading, 65535 beyond range
    rows, cols = np.unravel_index(idx, (H, W))                     # each kept pixel's row and column
    z = flat[idx] / 1000.0                                         # millimetres -> metres
    x = (cols + 0.5 - K[0, 2]) * z / K[0, 0]                       # through the pixel's centre
    y = (rows + 0.5 - K[1, 2]) * z / K[1, 1]
    cam = np.column_stack([x, y, z])                               # one point per row, in the camera frame
    return cam @ T_world_cam[:3, :3].T + T_world_cam[:3, 3]        # bug 2: rows times Rᵀ, which is R p per point
""", "cloud_from_sensor")

# ------------------------------------------------------------------------------------------------------ P13.4
CELLS += practice_cells("P13.4", "Which way does the surface face?", 2, "implement",
    r"""
A grasp planner wants more than points: it wants to know which way each surface faces (a top face is where a
gripper coming from above can land; a steep side is not). A depth image is **organised**: neighbouring pixels see
neighbouring points, so the normal at a pixel follows from its neighbours without any search. Write
`depth_normals(depth, K)`.

* **Receives** a depth image (`(H, W)`, metres, `np.inf` or 0 where there is no reading) and `K`.
* **Returns** an `(H, W, 3)` array of **unit normals in the camera frame**, each turned to face the camera
  ($n \cdot p < 0$ for the point $p$ the pixel sees), and `np.nan` in all three components at pixels where it cannot
  be computed: the image's outer border, and any pixel whose four neighbours (left, right, above, below) or itself
  lack a reading.
* Back-project first; the normal is perpendicular to the two vectors from the left neighbour's point to the right
  one's and from the upper neighbour's point to the lower one's.

The tests use a floor seen from above, the same floor seen by a camera pitched slightly up, a sphere and a box,
whose normals are known exactly, and expect a 640 × 480 image to take well under a second (no loop over the
pixels).
""",
    r"""
def depth_normals(depth, K):
    depth = np.asarray(depth, dtype=float)
    # YOUR CODE HERE: an (H, W, 3) array
    raise NotImplementedError
""",
    r"""
def _tests(fn):
    def run(depth, K):
        out = fn(depth.copy(), K)
        assert out is not None, "return an (H, W, 3) array of normals"
        out = np.asarray(out, dtype=float)
        assert out.shape == depth.shape + (3,), f"one normal per pixel: shape {depth.shape + (3,)}, got {out.shape}"
        return out

    K = camera_intrinsics(np.deg2rad(50), 160, 120)
    T = camera_looking([0.0, 0.0, 1.0], 0.0, np.deg2rad(40))                 # looking down at a floor, at 40°
    depth = render_depth_boxes(K, T, 160, 120)
    normals = run(depth, K)
    up = T[:3, :3].T @ np.array([0.0, 0.0, 1.0])                              # the floor's normal, in the camera frame
    inner = normals[1:-1, 1:-1].reshape(-1, 3)
    assert np.all(np.isnan(normals[0])) and np.all(np.isnan(normals[-1])) and np.all(np.isnan(normals[:, 0])), (
        "the outer border of the image has no neighbour on one side: its normals are np.nan")
    assert not np.isnan(inner).any(), "every inner pixel of a floor that fills the image has a normal"
    if np.allclose(inner, -up, atol=1e-6):
        raise AssertionError("the normals point into the floor, away from the camera: turn each one so that n · p < 0")
    assert np.allclose(np.linalg.norm(inner, axis=1), 1.0), "return unit normals"
    assert np.allclose(inner, up, atol=1e-6), (
        f"a flat floor seen at 40°: every normal must be the floor's, {up.round(3)} in camera axes; got for example "
        f"{inner[len(inner) // 2].round(3)}. (Differences of depth values between pixels are not tangent vectors of "
        "the surface: back-project the pixels to points first)")
    # The camera pitched 5° up: the floor fills the lower half, and its normal has a positive z in camera axes.
    T_up = camera_looking([0.0, 0.0, 1.0], 0.0, np.deg2rad(-5))
    depth = render_depth_boxes(K, T_up, 160, 120)
    normals = run(depth, K)
    seen, pixels = backproject(K, depth)                                      # the points, and their (column, row)
    n = normals[pixels[:, 1], pixels[:, 0]]
    has = ~np.isnan(n[:, 0])
    assert has.sum() > 3000, "the floor fills the lower half of the image: its inner pixels have normals"
    facing = np.sum(n[has] * seen[has], axis=1)
    if np.all(facing > 0):
        raise AssertionError("with the camera pitched 5° up, every normal points away from it (n · p > 0). Here the "
                             "floor's normal has a positive z in camera axes, so the sign of n_z does not say which "
                             "way a normal faces: turn each normal so that n · p < 0")
    assert np.all(facing < 0), "every normal must face the camera: n · p < 0 for the point p its pixel sees"
    assert np.allclose(n[has], T_up[:3, :3].T @ np.array([0.0, 0.0, 1.0]), atol=1e-6), (
        "the floor seen by a camera pitched 5° up: every normal must be the floor's upward normal, in camera axes")
    # A sphere of radius 0.3 m, 1 m in front of the camera: its normals point away from its centre.
    K = camera_intrinsics(np.deg2rad(40), 120, 120)
    rays = backproject(K, np.ones((120, 120)))[0].reshape(120, 120, 3)       # each pixel's ray, at depth 1
    centre, radius = np.array([0.05, -0.02, 1.0]), 0.3
    a, b = np.sum(rays ** 2, axis=-1), -2 * rays @ centre
    disc = b ** 2 - 4 * a * (centre @ centre - radius ** 2)
    with np.errstate(invalid="ignore"):
        depth = np.where(disc > 0, (-b - np.sqrt(np.maximum(disc, 0))) / (2 * a), np.inf)
    normals = run(depth, K)
    has = ~np.isnan(normals[..., 0])
    assert not has[~np.isfinite(depth)].any(), "a pixel without a reading has no normal (np.nan)"
    hole = np.isfinite(depth) & ~(np.roll(np.isfinite(depth), 1, 0) & np.roll(np.isfinite(depth), -1, 0)
                                  & np.roll(np.isfinite(depth), 1, 1) & np.roll(np.isfinite(depth), -1, 1))
    assert not has[hole].any(), "a pixel next to one without a reading has no normal (np.nan)"
    points = rays * depth[..., None]
    radial = (points - centre) / radius
    inside = has & (np.sum(radial * rays / np.linalg.norm(rays, axis=-1, keepdims=True), axis=-1) < -0.5)  # facing us
    assert inside.sum() > 2000, "the sphere's face towards the camera should have normals"
    angle = np.rad2deg(np.arccos(np.clip(np.sum(normals[inside] * radial[inside], axis=-1), -1, 1)))
    assert np.median(angle) < 1.0 and angle.max() < 5.0, (
        f"on a sphere the normals point away from its centre: they are off by {np.median(angle):.2f}° (median), "
        f"{angle.max():.1f}° at worst")
    big = render_depth_boxes(K_CAM, T_OVERHEAD, 640, 480, [(0.55, 0.0, 0.3, 0.1, 0.08, 0.05)])
    t0 = time.perf_counter()
    normals = run(big, K_CAM)
    assert time.perf_counter() - t0 < 2.0, "a 640 x 480 image should take well under a second: avoid a loop over pixels"
    top = normals[225:255, 305:335].reshape(-1, 3)                             # the box's top face, seen from above
    assert np.allclose(top, [0, 0, -1], atol=1e-6), "the top of a box under the overhead camera faces straight up at it"
""",
    [r"""An organised cloud keeps the image's layout. If every pixel's 3-D point sat at the same `[row, column]` of an
array, where would the points of its left, right, upper and lower neighbours be?""",
     r"""Back-project every pixel into an `(H, W, 3)` array `P` of camera-frame points (`backproject` drops pixels; do
it yourself, with `np.indices`). The neighbours' points are `P` shifted by one pixel: `du = P[1:-1, 2:] - P[1:-1, :-2]`
and `dv = P[2:, 1:-1] - P[:-2, 1:-1]` for the inner pixels; `n = np.cross(du, dv)`, divided by its length. Missing
readings give infinities or zeros in `P`: mark those pixels and their neighbours invalid.""",
     r"""Orientation: `flip = np.sum(n * P_inner, axis=-1) > 0`, `n[flip] *= -1`. Start from
`out = np.full((H, W, 3), np.nan)` and fill `out[1:-1, 1:-1]` where the pixel and its four neighbours are all
valid (`valid = np.isfinite(depth) & (depth > 0)`, and the same shifts of it)."""],
    r"""
def depth_normals(depth, K):
    depth = np.asarray(depth, dtype=float)
    H, W = depth.shape
    valid = np.isfinite(depth) & (depth > 0)
    rows, cols = np.indices(depth.shape)
    z = np.where(valid, depth, 1.0)                                  # placeholder depth for the invalid pixels
    P = np.stack([(cols + 0.5 - K[0, 2]) * z / K[0, 0], (rows + 0.5 - K[1, 2]) * z / K[1, 1], z], axis=-1)
    du = P[1:-1, 2:] - P[1:-1, :-2]                                   # left neighbour -> right neighbour
    dv = P[2:, 1:-1] - P[:-2, 1:-1]                                   # upper neighbour -> lower neighbour
    n = np.cross(du, dv)                                              # perpendicular to the surface
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    n[np.sum(n * P[1:-1, 1:-1], axis=-1) > 0] *= -1                   # turn each normal to face the camera
    ok = valid[1:-1, 1:-1] & valid[1:-1, 2:] & valid[1:-1, :-2] & valid[2:, 1:-1] & valid[:-2, 1:-1]
    out = np.full((H, W, 3), np.nan)
    out[1:-1, 1:-1][ok] = n[ok]
    return out
""", "depth_normals")

# ------------------------------------------------------------------------------------------------------ P13.5
CELLS += practice_cells("P13.5", "A box pose that survives the noise", 2, "extend",
    r"""
13.5 ended on a weakness: `box_pose_from_points` builds the top face from the points within 2 mm of the
**highest** point, so with a millimetre or two of depth noise it keeps a handful of lucky points, reads the height
too high and the outline wrong. It also assumed cubes. Write a version that holds up: fit the top face's plane
**robustly** (`ransac_plane` on the cluster: the top face is the largest flat patch an overhead camera sees),
keep its inliers, and find the **minimum-area rectangle** around them in the horizontal plane. Write
`robust_top_pose(points, threshold, rng)`.

* **Receives** the points of one box's cluster (world frame, z up, as `euclidean_clusters` returns them), the
  inlier `threshold` for the plane (m), and a generator `rng` for `ransac_plane` (200 iterations).
* **Returns** `(T_world_top, size)`: the 4×4 pose of the top face's centre, its z axis up and its x axis along the
  face's **longer** side, and `size = (length, width)` of the face (m, length ≥ width). The height of the pose is
  the mean height of the top face's inliers.

The yaw is defined only up to a half turn (a rectangle looks the same turned by 180°), and for a square face up
to a quarter turn; the tests allow for that. They render boxes of different sizes under the overhead camera, add
depth noise of 2 mm, and expect every centre within 1.5 mm, every yaw within 2°, every side within 3 mm and the
heights unbiased (on average within 0.5 mm), where `box_pose_from_points` is off by millimetres.
""",
    r"""
def robust_top_pose(points, threshold, rng):
    points = np.asarray(points, dtype=float)
    # YOUR CODE HERE: return (T_world_top, (length, width))
    raise NotImplementedError
""",
    r"""
def _tests(fn):
    boxes = [(0.50, -0.15, 0.4, 0.06, 0.04, 0.05), (0.60, 0.12, -0.3, 0.09, 0.05, 0.03),
             (0.42, 0.06, 1.2, 0.05, 0.05, 0.07)]
    clean = render_depth_boxes(K_CAM, T_OVERHEAD, 640, 480, boxes)
    noise_rng, errors, theirs = np.random.default_rng(0), [], []
    for trial in range(3):
        depth = clean + noise_rng.normal(0.0, 0.002, clean.shape)
        points = depth_to_world(K_CAM, T_OVERHEAD, depth)
        above = points[points[:, 2] > 0.008]
        clusters = euclidean_clusters(above, 0.015, 50)
        assert len(clusters) == 3, "(the test should find three clusters)"
        for members in clusters:
            cluster = above[members]
            out = fn(cluster.copy(), 0.006, np.random.default_rng(trial))
            assert out is not None and len(out) == 2, "return (T_world_top, (length, width))"
            T, size = np.asarray(out[0], dtype=float), np.asarray(out[1], dtype=float)
            assert T.shape == (4, 4) and size.shape == (2,), "return a 4 x 4 pose and a pair (length, width)"
            assert np.allclose(T[:3, 2], [0, 0, 1], atol=1e-6) and np.isclose(np.linalg.det(T[:3, :3]), 1.0), (
                "the pose's z axis points up and its rotation is a proper rotation (a turn about z)")
            assert size[0] >= size[1] - 1e-12, "size is (length, width), the longer side first"
            k = int(np.argmin([np.hypot(b[0] - T[0, 3], b[1] - T[1, 3]) for b in boxes]))
            cx, cy, yaw, lx, ly, lz = boxes[k]
            length, width = max(lx, ly), min(lx, ly)
            yaw_long = yaw if lx >= ly else yaw + np.pi / 2
            turn = np.pi / 2 if np.isclose(lx, ly) else np.pi              # the face's symmetry
            estimated_yaw = np.arctan2(T[1, 0], T[0, 0])
            yaw_error = abs((estimated_yaw - yaw_long + turn / 2) % turn - turn / 2)
            errors.append((1000 * np.hypot(T[0, 3] - cx, T[1, 3] - cy), 1000 * (T[2, 3] - lz),
                           np.rad2deg(yaw_error), 1000 * abs(size[0] - length), 1000 * abs(size[1] - width), k))
            T_lib = box_pose_from_points(cluster)
            theirs.append((1000 * np.hypot(T_lib[0, 3] - cx, T_lib[1, 3] - cy), 1000 * (T_lib[2, 3] - lz)))
    e, lib = np.array(errors), np.array(theirs)
    where, height, yaw_err, length_err, width_err = e[:, 0], e[:, 1], e[:, 2], e[:, 3], e[:, 4]
    if np.mean(height) > 1.5:
        raise AssertionError(f"the top faces read {np.mean(height):.1f} mm too high on average: that is the bias of "
                             "the highest points. Take the height as the mean of the plane's inliers")
    assert np.abs(np.mean(height)) < 0.5, f"the height of the top faces is off by {np.mean(height):+.2f} mm on average"
    if np.median(yaw_err) > 20:
        raise AssertionError(f"the yaw is off by {np.median(yaw_err):.0f}° (median): is the x axis along the longer "
                             "side?")
    assert where.max() < 1.5, (f"the centre of a top face is up to {where.max():.1f} mm off (box_pose_from_points: "
                               f"{lib[:, 0].max():.1f} mm)")
    assert yaw_err.max() < 2.0, f"the yaw is up to {yaw_err.max():.1f}° off"
    assert length_err.max() < 3.0 and width_err.max() < 3.0, (
        f"the size of a top face is up to {max(length_err.max(), width_err.max()):.1f} mm off")
""",
    [r"""Two stages: which points are the top face, and which rectangle do they fill. For the first, think about what
`ransac_plane` returns for a cluster that is mostly top face, plus slivers of the sides; for the second, Part 13's
`box_pose_from_points` already searches yaws for the smallest rectangle.""",
     r"""`n, d, inliers = ransac_plane(points, 200, threshold, rng)`; `top = points[inliers]`; the height is
`top[:, 2].mean()`. Then for yaws from 0° to 90° in small steps (a quarter of a degree), turn the inliers' $(x, y)$
by $-\text{yaw}$ and measure the area of their axis-aligned bounding box; keep the smallest.""",
     r"""At the best yaw $\alpha$, with $a = \cos\alpha\,x + \sin\alpha\,y$ and $b = -\sin\alpha\,x + \cos\alpha\,y$:
the centre is the middle of the $a$ and $b$ ranges, turned back by $+\alpha$; the sides are `np.ptp(a)` and `np.ptp(b)`.
If the $b$ side is the longer, add 90° to the yaw and swap the two sides. Return `make_T(rotz(yaw), [x, y, z])`."""],
    r"""
def robust_top_pose(points, threshold, rng):
    points = np.asarray(points, dtype=float)
    n, d, inliers = ransac_plane(points, 200, threshold, rng)   # the largest flat patch: the top face
    top = points[inliers]
    z = top[:, 2].mean()                                       # all of the face's points, not the highest few
    best = None
    for yaw in np.deg2rad(np.arange(0.0, 90.0, 0.25)):         # a rectangle repeats every quarter turn
        a = np.cos(yaw) * top[:, 0] + np.sin(yaw) * top[:, 1]
        b = -np.sin(yaw) * top[:, 0] + np.cos(yaw) * top[:, 1]
        area = np.ptp(a) * np.ptp(b)
        if best is None or area < best[0]:
            best = (area, yaw, (a.min() + a.max()) / 2, (b.min() + b.max()) / 2, np.ptp(a), np.ptp(b))
    _, yaw, a_mid, b_mid, side_a, side_b = best
    centre = rotz(yaw)[:2, :2] @ [a_mid, b_mid]               # the rectangle's centre, back in world axes
    if side_b > side_a:                                        # x along the longer side
        yaw, side_a, side_b = yaw + np.pi / 2, side_b, side_a
    return make_T(rotz(yaw), [centre[0], centre[1], z]), (side_a, side_b)
""", "robust_top_pose")

# ------------------------------------------------------------------------------------------------------ P13.6
CELLS += practice_cells("P13.6", "Where is the camera? Ask the points", 3, "implement",
    r"""
13.6 showed that a degree of error in $T_{wc}$ is two centimetres on the table, and "On a real robot" said that
$T_{wc}$ is measured by showing the camera points whose world positions are known. Do it: from $N \ge 6$ known
world points (not all in one plane) and the pixels where the camera sees them, recover the camera's pose. This is
the **direct linear transform**: each correspondence gives two equations that are linear in the twelve entries of
the projection matrix $P = K [R \mid t]$ (with $[R \mid t] = T_{cw}$, world to camera); solve them up to scale with
an SVD, then take $K$ back out and turn the result into a rigid transform. Write
`camera_pose_from_points(K, points_world, uv)`.

* **Receives** the intrinsics `K`, the `(N, 3)` world points and the `(N, 2)` pixels `(u, v)` where they are seen
  (with noise, in the second half of the tests).
* **Returns** `T_world_cam`, the 4×4 pose of the camera in the world (computer-vision axes), with an exact rotation
  (orthonormal, determinant +1), as `project` takes it.

Three things to get right after the SVD: the solution is only defined up to a scale **and a sign**, the 3×3 block
it gives is a rotation only up to noise, and the matrix you have maps world to camera, not the other way. The DLT
minimises an algebraic error, not the distance in pixels: with half a pixel of noise it lands about a centimetre
from the truth here, which the tests allow. (Real calibration tools then refine the pose by Gauss-Newton on the
reprojection error, as Part 12 refined poses; try it once the DLT passes.)
""",
    r"""
def camera_pose_from_points(K, points_world, uv):
    points_world, uv = np.asarray(points_world, dtype=float), np.asarray(uv, dtype=float)
    # YOUR CODE HERE: return T_world_cam, a 4 x 4 rigid transform
    raise NotImplementedError
""",
    r"""
def _tests(fn):
    def run(K, points, uv):
        T = fn(K, points.copy(), uv.copy())
        assert T is not None, "return T_world_cam, a 4 x 4 transform"
        T = np.asarray(T, dtype=float)
        assert T.shape == (4, 4), f"return a 4 x 4 transform, got shape {T.shape}"
        return T

    def wrong_by(T, T_true):
        angle = np.rad2deg(np.arccos(np.clip((np.trace(T[:3, :3].T @ T_true[:3, :3]) - 1) / 2, -1, 1)))
        return 1000 * np.linalg.norm(T[:3, 3] - T_true[:3, 3]), angle

    K = camera_intrinsics(np.deg2rad(55), 640, 480)
    T_true = camera_looking([1.6, 0.1, 1.15], np.pi + 0.05, np.deg2rad(38), np.deg2rad(3))   # like Part 13's "front"
    rng = np.random.default_rng(0)
    points = np.column_stack([rng.uniform(0.25, 0.85, 12), rng.uniform(-0.3, 0.3, 12), rng.uniform(0.0, 0.4, 12)])
    uv, depth = project(K, T_true, points)
    assert np.all(depth > 0) and np.all((uv > 0) & (uv < [640, 480])), "(the test's points must be in view)"
    T = run(K, points, uv)
    R = T[:3, :3]
    if np.allclose(T, inv_T(T_true), atol=1e-4):
        raise AssertionError("that is T_cam_world, the transform from world to camera, which the projection matrix "
                             "holds. Return its inverse, the camera's pose in the world")
    assert np.allclose(R @ R.T, np.eye(3), atol=1e-6) and np.isclose(np.linalg.det(R), 1.0, atol=1e-6), (
        f"the rotation part must be a rotation: R Rᵀ = I and det R = +1 (det = {np.linalg.det(R):.4f}). The SVD's "
        "solution is defined up to a scale and a sign: fix both")
    _, depth_back = project(K, T, points)
    if np.all(depth_back < 0):
        raise AssertionError("with your pose every point is behind the camera: the SVD's solution has the wrong sign")
    mm, deg = wrong_by(T, T_true)
    assert mm < 1e-3 and deg < 1e-5, (
        f"noise-free pixels: the pose should be exact; it is {mm:.3f} mm and {deg:.5f}° off")
    for seed, sigma in [(1, 0.5), (2, 1.0)]:                                  # half a pixel, then a pixel of noise
        noise_rng = np.random.default_rng(seed)
        points = np.column_stack([noise_rng.uniform(0.25, 0.85, 40), noise_rng.uniform(-0.3, 0.3, 40),
                                  noise_rng.uniform(0.0, 0.4, 40)])
        uv, _ = project(K, T_true, points)
        T = run(K, points, uv + noise_rng.normal(0.0, sigma, uv.shape))
        R = T[:3, :3]
        assert np.allclose(R @ R.T, np.eye(3), atol=1e-6) and np.isclose(np.linalg.det(R), 1.0, atol=1e-6), (
            "with noisy pixels the DLT's 3 x 3 block is not exactly a rotation: replace it by the nearest rotation "
            "(the SVD U S Vᵀ of the block gives U Vᵀ)")
        mm, deg = wrong_by(T, T_true)
        assert mm < 60 * sigma and deg < 1.6 * sigma, (
            f"40 points, {sigma} pixel of noise: the pose is {mm:.1f} mm and {deg:.2f}° off (the DLT gets about 13 mm "
            "and 0.35° per half pixel here)")
""",
    [r"""Write one correspondence with its unknown scale, $\lambda\,(u, v, 1)^\top = P\,(X, Y, Z, 1)^\top$, and get rid
of $\lambda$ (it is the third row). What is left is linear in the entries of $P$. Which unit vector comes closest to
solving a homogeneous system $A p = 0$?""",
     r"""Two equations per point, stacked into a $2N \times 12$ matrix $A$ with $A\,\text{vec}(P) = 0$; the unit
$\text{vec}(P)$ that minimises $|A p|$ is the last right singular vector of $A$. Rows, with $X_h = (X, Y, Z, 1)$:
$[X_h, 0, -u X_h]$ and $[0, X_h, -v X_h]$ (three blocks of four).""",
     r"""$P$ = the last row of $V^\top$ from `np.linalg.svd(A)`, reshaped to 3×4; $M = K^{-1} P = s\,[R \mid t]$. Divide
$M$ by $s$ with `s = np.cbrt(np.linalg.det(M[:, :3]))` (the sign comes along: det R must be +1), take the
nearest rotation `U @ Vt` from `np.linalg.svd(M[:, :3] / s)`, keep `t = M[:, 3] / s`, and return
`inv_T(make_T(R, t))`."""],
    r"""
def camera_pose_from_points(K, points_world, uv):
    points_world, uv = np.asarray(points_world, dtype=float), np.asarray(uv, dtype=float)
    X = np.column_stack([points_world, np.ones(len(points_world))])     # homogeneous world points
    zero = np.zeros_like(X)
    A = np.vstack([np.hstack([X, zero, -uv[:, :1] * X]),                 # u (P3 X) = P1 X
                   np.hstack([zero, X, -uv[:, 1:] * X])])                # v (P3 X) = P2 X
    P = np.linalg.svd(A)[2][-1].reshape(3, 4)                            # A vec(P) = 0: the last right singular vector
    M = np.linalg.inv(K) @ P                                             # = s [R | t], s unknown in size and sign
    s = np.cbrt(np.linalg.det(M[:, :3]))                                 # det R = 1 fixes both the size and the sign
    U, _, Vt = np.linalg.svd(M[:, :3] / s)
    R = U @ Vt                                                           # the nearest rotation to the noisy block
    return inv_T(make_T(R, M[:, 3] / s))                                 # [R | t] maps world to camera: invert it
""", "camera_pose_from_points")
