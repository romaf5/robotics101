"""Practice · mini-projects: a robot that localises among look-alike beacons and drives round two walls to a goal
(Parts 10 and 11), and a grasp chosen from a depth image (Parts 13 and 10)."""
from common import md, code, practice_cells

PART = "M"
CELLS = []

CELLS.append(md(r"""
---
# Mini-projects

Two projects that combine the Parts of `03_planning_and_estimation.ipynb`, of three steps and two. Each step is a
task with its own tests and hints; a later step calls the functions you wrote in the earlier ones (M1.3 those of
M1.1 and M1.2, M2.2 that of M2.1), so do them in order. Its tests first run the earlier steps' tests again, and say
so if one of those does not pass any more.

* **M1 · Lost among look-alike beacons** (Parts 10 and 11): a robot is switched on somewhere in a room with two
  walls in it. Its radio beacons all look the same, so a reading says "a beacon at 2.3 m, 40° to the left" and
  never which one. Weight particles by such readings, plan a path for a round robot, and close the whole loop:
  localise, plan, drive, arrive.
* **M2 · A grasp from a depth image** (Parts 13 and 10): find the boxes on a table in an overhead depth image,
  measure each one, and choose a top grasp for the gripper whose fingers fit and touch no other box.
"""))

CELLS.append(code(r"""
from r101.geometry import wrap_angle, make_T, rotz
from r101.planning import astar
from r101.envs.unicycle import unicycle_step, range_bearing
from r101.estimation import pf_predict, systematic_resample, effective_sample_size, pf_estimate
from r101.perception import depth_to_world, ransac_plane, euclidean_clusters, box_pose_from_points

CELL = 0.1                                   # M1's map: 10 m x 10 m in cells of 10 cm
OCCUPIED = np.zeros((100, 100), dtype=bool)  # [i, j]: the cell whose centre is ((i + 0.5), (j + 0.5)) * CELL
OCCUPIED[0, :] = OCCUPIED[-1, :] = OCCUPIED[:, 0] = OCCUPIED[:, -1] = True   # the room's walls
OCCUPIED[28:34, :62] = True                  # a wall from the bottom: x from 2.8 to 3.4 m, y up to 6.2 m
OCCUPIED[63:68, 35:] = True                  # a wall from the top: x from 6.3 to 6.8 m, y from 3.5 m
BEACONS = np.array([[9.2, 7.7], [9.5, 9.4], [8.5, 2.4], [5.0, 9.3], [8.8, 5.0], [4.0, 0.9], [3.9, 7.8],
                    [5.0, 1.7], [3.7, 5.8], [1.0, 8.3], [2.4, 1.6]])   # irregular: no two places look quite alike
ROBOT_RADIUS, DT, BEACON_RANGE = 0.2, 0.1, 5.5
BEACON_NOISE, SLIP = np.array([0.1, 0.03]), np.array([0.05, 0.05])   # std of [range, bearing] and of [v, omega]

def robot_collides(x):
    '''True if the round robot (radius ROBOT_RADIUS) centred at x[:2] overlaps an occupied cell (or leaves the
    map).'''
    lo = np.floor((np.asarray(x[:2]) - ROBOT_RADIUS) / CELL).astype(int)
    hi = np.floor((np.asarray(x[:2]) + ROBOT_RADIUS) / CELL).astype(int)
    if np.any(lo < 0) or np.any(hi >= 100):
        return True
    for i in range(lo[0], hi[0] + 1):
        for j in range(lo[1], hi[1] + 1):
            if OCCUPIED[i, j]:
                nearest = np.clip(x[:2], [i * CELL, j * CELL], [(i + 1) * CELL, (j + 1) * CELL])   # of the cell
                if np.hypot(*(nearest - x[:2])) < ROBOT_RADIUS:
                    return True
    return False

def beacon_world(start, seed):
    '''The robot, simulated: (step, truth). step(u) drives the true robot one DT with the command u = [v, omega]
    (clipped to |v| <= 0.5 m/s, |omega| <= 1 rad/s; the wheels slip), stops it if it would hit a wall, and returns
    the readings [range, bearing] of every beacon within BEACON_RANGE, unlabelled and shuffled. truth() is for the
    tests only: the true poses so far (the start first), and the steps (1, 2, ...) at which the robot bumped.'''
    rng, poses, bumps = np.random.default_rng(seed), [np.array(start, dtype=float)], []
    def step(u):
        u = np.clip(np.asarray(u, dtype=float), [-0.5, -1.0], [0.5, 1.0])
        new = unicycle_step(poses[-1], u + rng.normal(0.0, SLIP), DT)
        if robot_collides(new):
            new = poses[-1].copy()
            bumps.append(len(poses))
        poses.append(new)
        readings = [range_bearing(new, b) + rng.normal(0.0, BEACON_NOISE) for b in BEACONS
                    if np.hypot(*(b - new[:2])) <= BEACON_RANGE]
        return [np.array([z[0], wrap_angle(z[1])]) for z in (readings[k] for k in rng.permutation(len(readings)))]
    return step, lambda: (np.array(poses), list(bumps))

print("M1: OCCUPIED, CELL, BEACONS, ROBOT_RADIUS, robot_collides, beacon_world")
"""))

# ------------------------------------------------------------------------------------------------------ M1
CELLS.append(md(r"""
## M1 · Lost among look-alike beacons

The room is 10 m × 10 m, mapped as `OCCUPIED` in cells of 10 cm (`[i, j]` is the cell whose centre is at
$((i + 0.5)\,\text{CELL}, (j + 0.5)\,\text{CELL})$: `i` along x, `j` along y). Two walls split it into an S: one
rises from the bottom (x from 2.8 to 3.4 m, up to y = 6.2 m), one hangs from the top (x from 6.3 to 6.8 m, down to
y = 3.5 m). Eleven radio beacons stand at `BEACONS`, spread irregularly: wherever the robot stands, at least three
are within `BEACON_RANGE`, and no two places see quite the same pattern of them. Walls do not block them. The robot
is Part 11's unicycle, round, of radius `ROBOT_RADIUS`; every `DT` it gets the range and bearing of each beacon
within `BEACON_RANGE`, with noise `BEACON_NOISE`, **without the beacon's name**.

`beacon_world(start, seed)` simulates it: it returns `step(u)`, the only thing a robot program may use, and a
`truth()` that the tests keep to themselves.
"""))

CELLS += practice_cells("M1.1", "Weights from anonymous readings", 4, "implement",
    r"""
With labelled landmarks, `pf_weights` scored a reading against *its* landmark. Here a reading could be any
beacon, so its likelihood at a particle is the average over the beacons it might be:

$$p(z \mid x) = \frac{1}{M}\sum_{j=1}^{M} \mathcal N\big(z;\ h_j(x),\ R\big),$$

where $h_j(x)$ = `range_bearing(x, BEACONS[j])` and the bearing part of $z - h_j(x)$ is wrapped. Readings are
independent, so the likelihood of all of one step's readings is the product over them. Write
`beacon_weights(particles, weights, readings, beacons, R)`.

* **Receives** `particles` (`(N, 3)` poses), their `weights` (`(N,)`, summing to 1), the step's `readings` (a list of
  `[range, bearing]`, possibly empty), the `(M, 2)` `beacons` and the `(2, 2)` measurement covariance `R`.
* **Returns** the new weights: old weights times the likelihood of all the readings, normalised to sum to 1.
* Work in log space: with a few readings and a thousand particles the products underflow to 0 in ordinary floats.
  (The constant factors of the Gaussians cancel in the normalisation.)
""",
    r"""
def beacon_weights(particles, weights, readings, beacons, R):
    particles, weights = np.asarray(particles, dtype=float), np.asarray(weights, dtype=float)
    # YOUR CODE HERE: the new weights, (N,), summing to 1
    raise NotImplementedError
""",
    r"""
def _tests(fn):
    R = np.diag([0.2, 0.06]) ** 2
    def run(particles, weights, readings, beacons=BEACONS):
        out = fn(np.array(particles, dtype=float), np.array(weights, dtype=float),
                 [np.array(z, dtype=float) for z in readings],
                 np.array(beacons, dtype=float), R)
        assert out is not None, "return the new weights"
        out = np.asarray(out, dtype=float)
        assert out.shape == (len(particles),), f"one weight per particle: shape ({len(particles)},), got {out.shape}"
        assert np.all(np.isfinite(out)), (
            "some weights are not finite: with readings that no particle explains well, the likelihoods underflow. "
            "Add logarithms, subtract the largest before exponentiating")
        assert np.isclose(out.sum(), 1.0) and np.all(out >= 0), "the weights must be non-negative and sum to 1"
        return out

    rng = np.random.default_rng(0)
    particles = np.column_stack([rng.uniform(0, 10, 50), rng.uniform(0, 10, 50), rng.uniform(-np.pi, np.pi, 50)])
    prior = rng.dirichlet(np.ones(50))
    assert np.allclose(run(particles, prior, []), prior), "no readings: the weights do not change"
    truth = np.array([4.0, 6.0, 0.5])
    readings = [range_bearing(truth, BEACONS[j]) for j in (6, 3, 0)]
    cloud = np.vstack([truth, particles])
    w = run(cloud, np.full(51, 1 / 51), readings)
    assert np.argmax(w) == 0, "the particle at the true pose explains the readings best: it must get the largest weight"
    shuffled = run(cloud, np.full(51, 1 / 51), readings[::-1], BEACONS[::-1])
    assert np.allclose(w, shuffled), "the order of the readings and of the beacons must not matter"
    # Anonymity: a reading of beacon 6 from one particle looks exactly like a reading of beacon 1 from another.
    a = np.array([4.0, 4.0, 0.0])
    z = range_bearing(a, BEACONS[6])
    b = np.r_[BEACONS[1] - (BEACONS[6] - a[:2]), 0.0]                 # beacon 1 seen from b as beacon 6 from a
    w = run([a, b], [0.5, 0.5], [z])
    if w[0] > 0.9:
        raise AssertionError("a reading that is exactly beacon 6 seen from particle A, and exactly beacon 1 seen "
                             "from particle B, gave A almost all the weight: the beacons have no names, so every "
                             "beacon must be considered for every reading")
    assert np.isclose(w[0], w[1], rtol=1e-3), (
        f"both particles explain the reading equally well: equal weights, got {w.round(4)}")
    # Numbers worked out offline. Particle A sees both beacons one sigma from the reading; particle B sees one of
    # them one sigma away, the other about 2.2 sigma.
    pair = np.array([[2.2, 0.0], 2.0 * np.array([np.cos(0.06), np.sin(0.06)])])
    w = run([[0.0, 0.0, 0.0], [2.2, -2.2, np.pi / 2]], [0.5, 0.5], [[2.0, 0.0]], pair)
    if np.allclose(w, [0.5, 0.5], atol=2e-3):
        raise AssertionError("each reading was scored against its best beacon only (a maximum): the likelihood is the "
                             "average over all the beacons it might be, and two beacons explain it at particle A")
    assert np.allclose(w, [0.63549, 0.36451], atol=1e-4), (
        f"one reading (2 m, 0 rad), two beacons, two particles: expected (0.6355, 0.3645), got {w.round(4)}")
    w = run([[0.0, 0.0, 0.0], [2.2, -2.2, np.pi / 2]], [0.2, 0.8], [[2.0, 0.0]], pair)
    assert np.allclose(w, [0.30355, 0.69645], atol=1e-4), (
        f"the same with prior weights (0.2, 0.8): the old weights multiply the likelihood; expected (0.3035, 0.6965), "
        f"got {w.round(4)}")
    behind = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.2]])            # a beacon straight behind: bearings near ±pi
    w = run(behind, [0.5, 0.5], [[3.0, wrap_angle(np.pi - 0.02)]], [[-3.0, -0.05]])
    assert w[0] > 0.9, "a beacon straight behind the robot: wrap the bearing part of the innovation"
    run(particles, prior, [[50.0, 0.0], [60.0, 1.0]])                 # readings no particle explains: still finite
""",
    [r"""This is `pf_weights` with one more sum inside: for each reading, a likelihood per (particle, beacon) pair,
summed over the beacons. Shapes help: residuals for all particles and beacons at once are an `(N, M, 2)` array.""",
     r"""`h = range_bearing(particles[:, None, :], beacons.T)` has shape `(N, M, 2)` (the function broadcasts the
beacons' x and y against the particles); it is the same for every reading of the step, so compute it once. For one
reading, `e = z - h` with `e[..., 1]` wrapped; the log of each Gaussian is `-0.5 * np.sum((e @ R_inv) * e, axis=-1)`,
and the log of the sum over the beacons is a log-sum-exp over axis 1.""",
     r"""Log-sum-exp safely: `m = a.max(axis=1, keepdims=True)`, `m[:, 0] + np.log(np.exp(a - m).sum(axis=1))`. Add
these over the readings to `np.log(weights)` (ignore the divide-by-zero warning for weights of exactly 0), subtract
the maximum, exponentiate, normalise. (M1.3 calls this function for thousands of particles at every step: keep it
vectorised.)"""],
    r"""
def beacon_weights(particles, weights, readings, beacons, R):
    particles, weights = np.asarray(particles, dtype=float), np.asarray(weights, dtype=float)
    R_inv = np.linalg.inv(R)
    with np.errstate(divide="ignore"):
        log_w = np.log(weights)
    h = range_bearing(particles[:, None, :], np.asarray(beacons, dtype=float).T)   # (N, M, 2): every pair, once
    for z in readings:
        e_r, e_b = z[0] - h[..., 0], wrap_angle(z[1] - h[..., 1])  # residuals of every (particle, beacon) pair
        a = -0.5 * (R_inv[0, 0] * e_r ** 2 + 2 * R_inv[0, 1] * e_r * e_b + R_inv[1, 1] * e_b ** 2)   # log Gaussian
        m = a.max(axis=1, keepdims=True)
        log_w = log_w + m[:, 0] + np.log(np.exp(a - m).sum(axis=1))    # log of the sum over the beacons: log-sum-exp
    w = np.exp(log_w - log_w.max())
    return w / w.sum()
""", "beacon_weights")

CELLS += practice_cells("M1.2", "A path for a round robot", 4, "implement",
    r"""
Plan for the robot's centre, as in P10.1: on the map inflated by the robot's radius, the centre point may go
wherever a cell is free. Then make the path something a unicycle can drive: A\*'s cells are 10 cm apart and
follow eight directions; keep only the waypoints where the path has to turn. Write
`plan_path(occupied, start, goal, radius, cell=CELL)`.

1. Inflate `occupied` by `radius / cell` cells, by P10.1's rule (a cell is blocked if its centre is within the
   radius of an occupied cell's centre). Write the inflation here again; Part 10's cell is not assumed to have run.
2. Run `astar` (eight moves) from the cell of `start` to the cell of `goal`; the cell of a point $(x, y)$ is
   $(\lfloor x/\text{cell} \rfloor, \lfloor y/\text{cell} \rfloor)$. If either is blocked or there is no path,
   return `None`.
3. Turn the cells into their centres in metres, and replace the first and last by `start` and `goal` themselves.
4. **Shorten**: from the first waypoint, jump to the farthest later waypoint that it can see (the straight segment
   between them, checked at points at most `cell / 4` apart, stays in free cells of the inflated map), and repeat
   from there.

* **Receives** the map, `start` and `goal` (positions $(x, y)$ in metres), the `radius` (m) and the cell size.
* **Returns** a `(k, 2)` array of waypoints in metres from `start` to `goal`, or `None`.

The tests plan across the room with a radius of 0.4 m (they expect only the turning points, at most 10
waypoints, and a path that keeps the radius from every occupied cell's centre, give or take the cell's
half-diagonal), through a door that a robot fits or does not fit, and, for a robot of radius 0.05 m, past two posts
of a single cell each, which a shortcut checked at points farther apart than `cell / 4` can step over.
""",
    r"""
def plan_path(occupied, start, goal, radius, cell=CELL):
    occupied = np.asarray(occupied, dtype=bool)
    start, goal = np.asarray(start, dtype=float), np.asarray(goal, dtype=float)
    # YOUR CODE HERE: a (k, 2) array of waypoints, or None
    raise NotImplementedError
""",
    r"""
def _tests(fn):
    centres = (np.argwhere(OCCUPIED) + 0.5) * CELL                    # the centres of the occupied cells
    def clearance(path, spacing=0.01):                                # the smallest distance from the path to them
        dense = np.vstack([np.linspace(a, b, max(2, int(np.ceil(np.linalg.norm(b - a) / spacing)) + 1))
                           for a, b in zip(path[:-1], path[1:])])
        return min(np.min(np.linalg.norm(centres - p, axis=1)) for p in dense[::3])

    def run(start, goal, radius):
        out = fn(OCCUPIED.copy(), np.array(start, dtype=float), np.array(goal, dtype=float), radius, CELL)
        return out if out is None else np.asarray(out, dtype=float)

    path = run([1.5, 1.5], [8.5, 1.5], 0.4)
    assert path is not None, "a path exists from (1.5, 1.5) to (8.5, 1.5): up past the first wall, down past the second"
    assert path.ndim == 2 and path.shape[1] == 2, f"return a (k, 2) array of waypoints, got shape {path.shape}"
    assert np.allclose(path[0], [1.5, 1.5]) and np.allclose(path[-1], [8.5, 1.5]), (
        "the path starts at start and ends at goal")
    gap = clearance(path)
    if gap < 0.4 - 0.08:
        raise AssertionError(f"the path passes {gap:.2f} m from the centre of an occupied cell, with a radius of 0.4 "
                             "m: is the map inflated by radius / cell cells, and is every shortcut checked on the "
                             "inflated map at points at most cell / 4 apart?")
    assert len(path) <= 10, f"{len(path)} waypoints: after shortening, the path should only keep its turning points"
    length = np.sum(np.linalg.norm(np.diff(path, axis=0), axis=1))
    assert length < 14.0, f"the path is {length:.2f} m long; shortened, it is 13.72 m (worked out offline)"
    assert length > 13.2, f"the path is {length:.2f} m long: shorter than any path that keeps 0.4 m from the walls"
    path = run([2.0, 8.0], [2.5, 7.0], 0.3)
    assert path is not None and len(path) == 2, "with nothing in the way, the shortened path is the straight segment"
    assert run([3.3, 3.0], [8.0, 8.0], 0.2) is None, "a start inside a wall: no path (None)"
    door = np.zeros((40, 40), dtype=bool)                             # a 4 m room, a wall across it with a 50 cm door
    door[0, :] = door[-1, :] = door[:, 0] = door[:, -1] = True
    door[19:21, :] = True; door[19:21, 18:23] = False
    path = fn(door.copy(), np.array([1.0, 1.0]), np.array([3.0, 3.0]), 0.2, CELL)
    assert path is not None, "a robot of radius 0.2 m fits through a door 50 cm wide (use the map you are given)"
    assert fn(door.copy(), np.array([1.0, 1.0]), np.array([3.0, 3.0]), 0.31, CELL) is None, (
        "a robot of radius 0.31 m does not fit through a door 50 cm wide: no path (None)")
    posts = np.zeros((20, 20), dtype=bool)                            # a free 2 m room with two posts of one cell
    posts[6, 9] = posts[13, 10] = True
    for start, goal in [((0.82, 1.84), (1.72, 0.41)), ((1.09, 0.48), (0.26, 1.46)), ((1.46, 0.98), (0.85, 1.66))]:
        path = fn(posts.copy(), np.array(start), np.array(goal), 0.05, CELL)   # 0.05 m: half a cell, no growth
        assert path is not None, f"from {start} to {goal} past two posts: a path exists"
        path = np.asarray(path, dtype=float)
        dense = np.vstack([np.linspace(a, b, int(np.ceil(np.linalg.norm(b - a) / 0.001)) + 1)
                           for a, b in zip(path[:-1], path[1:])])            # every millimetre of the path
        for i, j in np.argwhere(posts):
            through = np.all(np.abs(dense - (np.array([i, j]) + 0.5) * CELL) < 0.03, axis=1)   # the post's middle
            assert not through.any(), (
                f"from {start} to {goal} the path runs straight through the post in cell ({i}, {j}): a shortcut "
                "checked at points farther apart than cell / 4 = 2.5 cm can step over a single cell")
""",
    [r"""Four small pieces, each of which you have met: a disc-shaped dilation of a grid, `astar`, a conversion between
cells and metres, and a visibility test along a segment. Write and check them one at a time.""",
     r"""Inflation: OR shifted copies of the grid for every offset $(di, dj)$ with $di^2 + dj^2 \le (r /
\text{cell})^2$, without wrapping. Visibility of a segment $a \to b$: `n = int(np.ceil(np.linalg.norm(b - a) / (cell /
4)))`, points `a + s (b - a)` for `s` in `np.linspace(0, 1, n + 1)`, each converted to its cell and looked up in the
inflated map.""",
     r"""Shortening: `keep = [0]`; while `keep[-1]` is not the last index, take the largest `j > keep[-1]` whose segment
from `points[keep[-1]]` is visible (`j = keep[-1] + 1` always is: neighbouring cells), and append it. Return
`points[keep]`."""],
    r"""
def plan_path(occupied, start, goal, radius, cell=CELL):
    occupied = np.asarray(occupied, dtype=bool)
    start, goal = np.asarray(start, dtype=float), np.asarray(goal, dtype=float)
    n_i, n_j = occupied.shape
    r = radius / cell
    blocked = occupied.copy()
    for di in range(-int(r), int(r) + 1):                     # P10.1: grow every obstacle by the robot's radius
        for dj in range(-int(r), int(r) + 1):
            if di * di + dj * dj <= r * r:
                blocked[max(0, di):n_i - max(0, -di), max(0, dj):n_j - max(0, -dj)] |= \
                    occupied[max(0, -di):n_i - max(0, di), max(0, -dj):n_j - max(0, dj)]
    cell_of = lambda p: tuple(int(k) for k in np.floor(p / cell))
    s, g = cell_of(start), cell_of(goal)
    if not (0 <= s[0] < n_i and 0 <= s[1] < n_j and 0 <= g[0] < n_i and 0 <= g[1] < n_j) or blocked[s] or blocked[g]:
        return None
    cells, _ = astar(blocked, s, g)
    if cells is None:
        return None
    points = (np.array(cells, dtype=float) + 0.5) * cell
    points[0], points[-1] = start, goal

    def visible(a, b):                                         # the segment stays in free cells of the grown map
        n = max(1, int(np.ceil(np.linalg.norm(b - a) / (cell / 4))))
        return not any(blocked[cell_of(a + t * (b - a))] for t in np.linspace(0.0, 1.0, n + 1))
    keep = [0]
    while keep[-1] < len(points) - 1:                          # jump to the farthest waypoint in sight, then repeat
        i = keep[-1]
        keep.append(next(j for j in range(len(points) - 1, i, -1) if j == i + 1 or visible(points[i], points[j])))
    return points[keep]
""", "plan_path")

CELLS += practice_cells("M1.3", "Wake up, find yourself, go", 4, "implement",
    r"""
Now the whole loop of Part 1, with every box filled by something you wrote. Write
`go_to_goal(step, goal, rng, max_steps=900)`, a robot program that gets the robot from wherever it is to `goal`.

* **Receives** `step` (from `beacon_world`: each call sends one command `[v, omega]` and returns that step's
  readings; this is the only contact with the world), the `goal` $(x, y)$ in metres, a generator `rng` for the
  filter, and `max_steps`, the most calls of `step` you may make.
* **Returns** the array of your pose estimates, one per call of `step` (`(T, 3)`).
* **Success**, judged by the true poses, from three starts the tests choose, twice each (other noise in the world
  and another `rng`): the robot ends within 0.3 m of the goal, never bumps into a wall, and the last estimate is
  within 0.2 m of the true pose.

The robot knows `OCCUPIED`, `BEACONS`, `BEACON_RANGE`, `ROBOT_RADIUS`, `DT`, `BEACON_NOISE` and `SLIP`, not where it
starts. A plan that works (it reached the goal in all of 220 runs from 23 starts):

1. **Localise.** A particle filter: Part 11's predict (`pf_predict`), your `beacon_weights`,
   `systematic_resample` when the effective sample size drops under N/2. Start it with **20,000 particles**, uniform
   over the free part of the room and over all headings. That many are needed: the true pose is one small spot
   among all positions and headings, and with a few thousand particles now and then none lands near it, so the
   cloud settles on a place that only looks similar. The filter assumes more noise than the world has, three times
   `BEACON_NOISE` and twice `SLIP` (a filter that trusts its readings too much locks onto the first place that fits
   them), and a particle where the robot cannot stand (its disc would overlap a wall) gets weight 0. Look the
   particles up in a grid of where the robot may stand, the map grown by `ROBOT_RADIUS`: `robot_collides`, one
   particle at a time, takes a third of a second per step for 20,000 of them. **Spin on the spot** (the beacons
   are seen all round, so turning costs nothing) until the cloud is tight: its weighted rms distance from the
   estimate under 0.15 m, after at least 20 steps. While it spins, give every particle a little extra noise of its
   own at each step (2 cm, 0.02 rad): a cloud that stands still cannot otherwise creep from a place that is nearly
   right to the right one.
2. **Plan once**, from the estimate, with your `plan_path` and a radius of 0.4 m, which leaves room for the
   estimate's error (if the robot stands too close to a wall for that, try a smaller radius, above
   `ROBOT_RADIUS`). From here on 1,000 particles are plenty, and much faster: draw them from the cloud in
   proportion to the weights, and stop the extra noise.
3. **Follow** the waypoints, filtering all the while: turn towards the next one, drive when roughly facing it,
   move on to the next one within 0.2 m, stop within 0.1 m of the goal.
""",
    r"""
def go_to_goal(step, goal, rng, max_steps=900):
    # YOUR CODE HERE: return the (T, 3) array of pose estimates
    raise NotImplementedError
""",
    r"""
def _tests(fn):
    builds_on("M1.1", globals().get("beacon_weights"), fn)          # your weights and your planner first
    builds_on("M1.2", globals().get("plan_path"), fn)
    goal = np.array([8.5, 1.5])
    for start, seed in [((1.5, 1.5, 0.3), 0), ((5.0, 8.0, -2.0), 1), ((8.5, 8.0, 2.5), 2),
                        ((1.5, 1.5, 0.3), 3), ((5.0, 8.0, -2.0), 4), ((8.5, 8.0, 2.5), 5)]:
        step, truth = beacon_world(start, seed)
        calls = [0]
        def counted(u):
            calls[0] += 1
            assert calls[0] <= 900, "more than max_steps = 900 calls of step"
            return step(u)
        estimates = fn(counted, goal.copy(), np.random.default_rng(seed), max_steps=900)
        assert estimates is not None, "return the array of pose estimates, one per call of step"
        estimates = np.asarray(estimates, dtype=float)
        poses, bumps = truth()
        n, run = calls[0], f"start {start}, seed {seed}"
        assert estimates.shape == (n, 3), f"one estimate per call of step: ({n}, 3), got {estimates.shape}"
        off = np.hypot(*(estimates[:, :2] - poses[1:, :2]).T)          # estimate t against the pose after step t
        away = np.flatnonzero(np.hypot(*(poses[1:, :2] - poses[0, :2]).T) > 0.3)   # (slip alone drifts less)
        if len(away) and off[away[0]] > 0.5:                          # it set off from the wrong place
            k = away[0]
            where = (f"{run}: the robot set off (step {k + 1}) believing it stood at {estimates[k, :2].round(2)}, "
                     f"{off[k]:.1f} m from where it stood ({poses[k + 1, :2].round(2)})")
            if off[k] < 1.5:
                raise AssertionError(
                    f"{where}: the cloud settled on a place nearby that nearly fits the readings. A cloud that "
                    "stands still cannot creep to the right place without a little extra noise of its own at each "
                    "step of the spin (the statement's 2 cm and 0.02 rad). And was it tight when the robot set "
                    "off? Print its spread every 10 steps of the spin")
            raise AssertionError(
                f"{where}: the cloud settled on a look-alike place, one that sees almost the same pattern of "
                "beacons. To see it happen, scatter the particles every 10 steps of the spin "
                "(plt.scatter(particles[:, 0], particles[:, 1], s=1)): several clusters, and the wrong one wins. "
                "With too few particles at the start none lands near the true pose (the statement's 20,000 do)")
        if bumps:
            k = bumps[0]
            if off[k - 1] > 0.15:
                then = f" (it was {off[away[0]]:.2f} m off when the robot set off)" if len(away) else ""
                raise AssertionError(
                    f"{run}: the robot hit a wall at step {k}, when your estimate was {off[k - 1]:.2f} m from the "
                    f"truth{then}: the filter lost the robot while it drove. Does the predict move every particle "
                    "with the command you sent, plus noise of its own, larger than SLIP?")
            raise AssertionError(
                f"{run}: the robot hit a wall at step {k}, although your estimate was only {off[k - 1]:.2f} m "
                "off: the path, or the way it is followed, comes too close to the wall. Plan with a radius that "
                "leaves room for the estimate's error (0.4 m), and turn towards a waypoint before driving to it")
        miss = np.hypot(*(poses[-1, :2] - goal))
        if miss >= 0.3:
            if not len(away):
                raise AssertionError(
                    f"{run}: the robot never left its start in {n} steps. Did the cloud ever become tight enough "
                    "to plan (print its spread every 10 steps of the spin), and does plan_path find a path from "
                    "the estimate (print what it returns)?")
            if np.hypot(*(estimates[-1, :2] - goal)) < 0.3:
                raise AssertionError(
                    f"{run}: your estimate says the robot reached the goal, but it stopped {miss:.2f} m from it: "
                    f"the estimate drifted {off[-1]:.2f} m from the truth while the robot drove. Does the filter "
                    "assume more noise than the world has (the statement's 3 x BEACON_NOISE and 2 x SLIP), and does "
                    "it keep enough particles while driving (1,000)?")
            raise AssertionError(
                f"{run}: the robot stopped {miss:.2f} m from the goal after {n} steps"
                + (" (all of them: is it too slow, or circling round a waypoint it cannot reach?)" if n == 900
                   else " (your program returned early)"))
        assert off[-1] < 0.2, (
            f"{run}: the robot arrived, but the last estimate is {off[-1]:.2f} m from it. Does the filter assume more "
            "noise than the world has (the statement's 3 x BEACON_NOISE and 2 x SLIP), and does it keep enough "
            "particles while driving (1,000)?")
""",
    [r"""Write it as three phases in one loop over the steps: localise (spin, filter), plan (once), follow (drive,
filter). Get each to work on its own first: run the spin and print the cloud's spread every ten steps (and plot
the particles once or twice), then plan from the estimate and print the waypoints.""",
     r"""Free centres: the map grown by `ROBOT_RADIUS` (P10.1's rule, in cells) tells you where a particle may be;
draw the first particles from its free cells, uniform within each cell, and look particles up in it (far faster
than calling `robot_collides` for thousands). Filter: `particles = unicycle_step(particles, u + rng.normal(0,
2 * SLIP, (N, 2)), DT)`; weights times the lookup (0 in a wall), then `beacon_weights(particles, weights, readings,
BEACONS, np.diag((3 * BEACON_NOISE) ** 2))`; resample when `effective_sample_size(weights) < N / 2`. While
spinning, also `particles = particles + rng.normal(0, 0.02, (N, 3))` after the predict. Spread: the weighted rms
distance from `pf_estimate`.""",
     r"""When the spread is under 0.15 m: `keep = rng.choice(N, 1000, p=weights)`, `particles = particles[keep]`,
equal weights, then plan. Follow: with the next waypoint `w`, `e = wrap_angle(atan2(w_y - y, w_x - x) - theta)`,
command `[0.4 * max(0, cos(e)) if abs(e) < 0.6 else 0, clip(2 e, -1, 1)]`; move to the next waypoint within 0.2 m,
stop within 0.1 m of the goal."""],
    r"""
def go_to_goal(step, goal, rng, max_steps=900):
    n_i, n_j = OCCUPIED.shape
    r = ROBOT_RADIUS / CELL + 0.71                             # the map grown by the robot's radius and half a cell's
    free = ~OCCUPIED                                           # diagonal: where a robot's centre may be
    for di in range(-int(r), int(r) + 1):
        for dj in range(-int(r), int(r) + 1):
            if di * di + dj * dj <= r * r:                     # P10.1's shifted slices: nothing wraps round the map
                free[max(0, di):n_i - max(0, -di), max(0, dj):n_j - max(0, -dj)] &= \
                    ~OCCUPIED[max(0, -di):n_i - max(0, di), max(0, -dj):n_j - max(0, dj)]
    inside = lambda p: free[np.clip((p[:, 0] / CELL).astype(int), 0, n_i - 1),
                            np.clip((p[:, 1] / CELL).astype(int), 0, n_j - 1)]
    N = 20000                                                  # enough that some particle starts near the true pose
    pick = np.argwhere(free)[rng.integers(np.count_nonzero(free), size=N)]
    particles = np.column_stack([(pick + rng.uniform(0, 1, (N, 2))) * CELL, rng.uniform(-np.pi, np.pi, N)])
    weights, R_filter = np.full(N, 1.0 / N), np.diag((3 * BEACON_NOISE) ** 2)    # trust the readings less
    estimates, path, k, u = [], None, 1, np.array([0.0, 0.8])
    for _ in range(max_steps):
        readings = step(u)
        particles = unicycle_step(particles, u + rng.normal(0.0, 2 * SLIP, (N, 2)), DT)        # predict
        if path is None:
            particles = particles + rng.normal(0.0, [0.02, 0.02, 0.02], (N, 3))                # creep while spinning
        weights = weights * inside(particles)                                                   # no robot in a wall
        weights = beacon_weights(particles, weights / weights.sum(), readings, BEACONS, R_filter)  # update
        x = pf_estimate(particles, weights)
        estimates.append(x)
        if effective_sample_size(weights) < 0.5 * N:                                           # resample
            particles, weights = systematic_resample(particles, weights, rng), np.full(N, 1.0 / N)
        if path is None:                                                                        # localise: spin
            spread = np.sqrt(weights @ np.sum((particles[:, :2] - x[:2]) ** 2, axis=1))
            if spread < 0.15 and len(estimates) > 20:
                keep = rng.choice(N, 1000, p=weights)                                          # 1000 are plenty now
                particles, weights, N = particles[keep], np.full(1000, 1e-3), 1000
                for radius in (0.4, 0.35, 0.3, 0.25):                                          # room for the error
                    path = plan_path(OCCUPIED, x[:2], goal, radius)
                    if path is not None:
                        break
                k = 1
            continue
        if np.hypot(*(goal - x[:2])) < 0.1:
            break                                                                               # arrived
        while k < len(path) - 1 and np.hypot(*(path[k] - x[:2])) < 0.2:
            k += 1                                                                              # next waypoint
        e = wrap_angle(np.arctan2(path[k][1] - x[1], path[k][0] - x[0]) - x[2])
        u = np.array([0.4 * max(0.0, np.cos(e)) if abs(e) < 0.6 else 0.0, np.clip(2.0 * e, -1.0, 1.0)])   # follow
    return np.array(estimates)
""", "go_to_goal")

# ------------------------------------------------------------------------------------------------------ M2
CELLS.append(md(r"""
## M2 · A grasp from a depth image

The overhead camera of Part 13 (`K_CAM`, `T_OVERHEAD`, from the setup cells) looks down at a table with boxes of
different sizes on it, and `render_depth_boxes` gives its depth image. The gripper is the Panda's: two fingers
that close along the hand's y axis, at most `OPENING` = 8 cm apart, each finger a block `FINGER` = (2 cm wide,
1 cm thick); a top grasp has the hand's z axis pointing straight down.
"""))

CELLS.append(code(r"""
OPENING, FINGER = 0.08, (0.02, 0.01)            # the gripper: widest opening; a finger's width and thickness (m)
print("M2: OPENING, FINGER; and from the setup cells K_CAM, T_OVERHEAD, render_depth_boxes")
"""))

CELLS += practice_cells("M2.1", "Every box on the table", 4, "implement",
    r"""
Write `detect_boxes(depth, K, T_world_cam, rng)`: from one depth image, every box on the table, measured.

* Back-project the whole image to world points; find the table with `ransac_plane` (on a random sample of about
  20,000 points, 100 iterations, a 4 mm threshold); keep the points more than 8 mm above it; cluster them with
  `euclidean_clusters` (1.5 cm, at least 50 points); for each cluster find the top face's pose and size robustly,
  as in P13.5 (write it here again, or copy yours).
* **Returns** a list with one dict per box, `{"T": T_world_top, "size": (length, width), "height": h}`: the top face's
  pose (z up, x along the longer side), its size, and the box's height above the table plane (m).

The tests render four boxes with 1 mm of depth noise and expect every centre within 2 mm, every height within
2 mm, every side within 3 mm and every yaw within 2° of the truth; then two boxes on a table that stands 2 cm
higher (its plane is z = 0.02).
""",
    r"""
def detect_boxes(depth, K, T_world_cam, rng):
    # YOUR CODE HERE: a list of {"T": ..., "size": (length, width), "height": h}
    raise NotImplementedError
""",
    r"""
def _tests(fn):
    boxes = [(0.48, -0.20, 0.3, 0.06, 0.03, 0.05), (0.62, -0.05, -0.5, 0.10, 0.05, 0.04),
             (0.45, 0.10, 0.9, 0.05, 0.05, 0.08), (0.66, 0.18, 0.0, 0.12, 0.09, 0.03)]
    depth = render_depth_boxes(K_CAM, T_OVERHEAD, 640, 480, boxes)
    depth = depth + np.random.default_rng(3).normal(0, 0.001, (480, 640))
    found = fn(depth, K_CAM, T_OVERHEAD, np.random.default_rng(0))
    assert found is not None, "return a list of dicts, one per box"
    assert len(found) == 4, f"four boxes stand on the table; found {len(found)}"
    for box in found:
        assert set(box) >= {"T", "size", "height"}, "each box is a dict with 'T', 'size' and 'height'"
    for cx, cy, yaw, lx, ly, lz in boxes:
        box = min(found, key=lambda b: np.hypot(b["T"][0, 3] - cx, b["T"][1, 3] - cy))
        T, size = np.asarray(box["T"], dtype=float), np.asarray(box["size"], dtype=float)
        where = 1000 * np.hypot(T[0, 3] - cx, T[1, 3] - cy)
        assert where < 2.0, f"the box at ({cx}, {cy}): its top face's centre is {where:.1f} mm off"
        assert abs(box["height"] - lz) < 0.002, (
            f"the box at ({cx}, {cy}) is {lz} m tall, measured {box['height']:.4f} m")
        assert np.allclose(sorted(size, reverse=True), [max(lx, ly), min(lx, ly)], atol=0.003), (
            f"the box at ({cx}, {cy}) has a top face of {max(lx, ly)} x {min(lx, ly)} m, measured {np.round(size, 4)}")
        assert size[0] >= size[1], "size is (length, width), the longer first"
        long_axis = yaw if lx >= ly else yaw + np.pi / 2
        turn = np.pi / 2 if np.isclose(lx, ly) else np.pi
        err = abs((np.arctan2(T[1, 0], T[0, 0]) - long_axis + turn / 2) % turn - turn / 2)
        assert np.rad2deg(err) < 2.0, (
            f"the box at ({cx}, {cy}): the x axis must lie along the longer side (off by {np.rad2deg(err):.1f}°)")
    raised = [(0.50, -0.10, 0.6, 0.07, 0.04, 0.06), (0.62, 0.12, -0.2, 0.05, 0.05, 0.04)]   # a table at z = 0.02
    depth = render_depth_boxes(K_CAM, T_OVERHEAD, 640, 480, raised, floor_z=0.02)
    depth = depth + np.random.default_rng(4).normal(0, 0.001, (480, 640))
    found = fn(depth, K_CAM, T_OVERHEAD, np.random.default_rng(1))
    assert found is not None and len(found) == 2, (
        f"two boxes stand on the raised table; found {None if found is None else len(found)}. Is the table cut off by "
        "the plane RANSAC found, or by a height above z = 0?")
    for cx, cy, yaw, lx, ly, lz in raised:
        box = min(found, key=lambda b: np.hypot(b["T"][0, 3] - cx, b["T"][1, 3] - cy))
        if abs(box["height"] - (lz + 0.02)) < 0.002:
            raise AssertionError(f"on a table 2 cm above z = 0, the box at ({cx}, {cy}) measured {box['height']:.3f} m "
                                 f"tall, not {lz}: that is its top face's height above z = 0. Measure it from the "
                                 "table's plane, which RANSAC found")
        assert abs(box["height"] - lz) < 0.002, (
            f"on the raised table, the box at ({cx}, {cy}) is {lz} m tall, measured {box['height']:.4f} m")
        assert abs(box["T"][2, 3] - (0.02 + lz)) < 0.002, (
            "the top face's pose is in the world frame: its z is the table's height plus the box's")
""",
    [r"""This is 13.5's `detect_cubes` without the colours, with P13.5's top face, and with the height measured from the
plane instead of assumed. Do the steps in order and check each one's output (how many points, how many clusters).""",
     r"""`points = depth_to_world(K, T_world_cam, depth)`; `sample = points[rng.choice(len(points), 20000,
replace=False)]`; `n, d, _ = ransac_plane(sample, 100, 0.004, rng)`; `above = points[points @ n + d > 0.008]`; then
`euclidean_clusters(above, 0.015, 50)`. For a cluster with top pose `T`: `height = T[:3, 3] @ n + d`."""],
    r"""
def detect_boxes(depth, K, T_world_cam, rng):
    def top_face(points):                                   # P13.5: robust plane, then the smallest rectangle
        _, _, inliers = ransac_plane(points, 200, 0.006, rng)
        top = points[inliers]
        best = None
        for yaw in np.deg2rad(np.arange(0.0, 90.0, 0.25)):
            a = np.cos(yaw) * top[:, 0] + np.sin(yaw) * top[:, 1]
            b = -np.sin(yaw) * top[:, 0] + np.cos(yaw) * top[:, 1]
            if best is None or np.ptp(a) * np.ptp(b) < best[0]:
                best = (np.ptp(a) * np.ptp(b), yaw, (a.min() + a.max()) / 2, (b.min() + b.max()) / 2,
                        np.ptp(a), np.ptp(b))
        _, yaw, a_mid, b_mid, side_a, side_b = best
        centre = rotz(yaw)[:2, :2] @ [a_mid, b_mid]
        if side_b > side_a:
            yaw, side_a, side_b = yaw + np.pi / 2, side_b, side_a
        return make_T(rotz(yaw), [centre[0], centre[1], top[:, 2].mean()]), (side_a, side_b)

    points = depth_to_world(K, T_world_cam, depth)
    sample = points[rng.choice(len(points), min(20000, len(points)), replace=False)]
    n, d, _ = ransac_plane(sample, 100, 0.004, rng)        # the table
    above = points[points @ n + d > 0.008]
    found = []
    for members in euclidean_clusters(above, 0.015, 50):    # one cluster per box
        T, size = top_face(above[members])
        found.append({"T": T, "size": size, "height": float(T[:3, 3] @ n + d)})   # measured from the table's plane
    return found
""", "detect_boxes")

CELLS += practice_cells("M2.2", "A grasp whose fingers fit", 4, "implement",
    r"""
Choose how to pick up box `k`. A top grasp closes the fingers across the box, along one of its two horizontal
axes; there are two candidates, across the width or across the length. A candidate is **possible** if that side is
at most `OPENING - 2 * clearance` long (the fingers open `clearance` beyond the box on each side), and **free** if
neither finger, lowered on its side, overlaps another box. Write
`choose_grasp(boxes, k, clearance=0.005)`.

* **Receives** a list of boxes as `detect_boxes` returns them (`"T"`, `"size"`, `"height"`), the index `k` of the
  box to pick, and the `clearance`.
* A finger, seen from above, is a rectangle `FINGER[1]` thick along the closing axis and `FINGER[0]` wide across it,
  centred on the box's centre line, its inner face `clearance` from the box's side. It overlaps another box when its
  rectangle and that box's top-face rectangle overlap (both are rectangles at any angle: use the separating-axis
  test).
* Prefer the narrower side if it is possible and free, else the other one.
* **Returns** `T_world_hand`, a 4×4 pose: the hand's z axis straight down, its y axis along the closing direction,
  its origin above the box's centre at half the box's height (the fingertips' level, on a table at z = 0), or
  `None` if neither candidate is possible and free.

The last test runs the whole chain: a rendered depth image, your `detect_boxes`, then your function.
""",
    r"""
def choose_grasp(boxes, k, clearance=0.005):
    # YOUR CODE HERE: a 4 x 4 hand pose, or None
    raise NotImplementedError
""",
    r"""
def _tests(fn):
    builds_on("M2.1", globals().get("detect_boxes"), fn)            # the last case uses your detect_boxes
    choose = fn
    fn = lambda boxes, k: choose(boxes, k, clearance=0.005)           # the clearance of the statement, every time

    def box(x, y, yaw, length, width, height):
        return {"T": make_T(rotz(yaw), [x, y, height]), "size": (length, width), "height": height}

    def check_pose(T, b):
        T = np.asarray(T, dtype=float)
        assert T.shape == (4, 4), "return a 4 x 4 hand pose"
        R = T[:3, :3]
        assert np.allclose(R @ R.T, np.eye(3), atol=1e-9) and np.isclose(np.linalg.det(R), 1.0), (
            "the hand's rotation must be a rotation")
        assert np.allclose(R[:, 2], [0, 0, -1], atol=1e-9), "a top grasp: the hand's z axis points straight down"
        assert np.allclose(T[:2, 3], b["T"][:2, 3]) and np.isclose(T[2, 3], b["height"] / 2), (
            "the hand's origin is above the box's centre, at half its height")
        return R[:, 1]                                                  # the closing direction

    lone = box(0.5, 0.0, 0.4, 0.07, 0.04, 0.05)
    T = fn([lone], 0)
    assert T is not None, "a lone box 4 cm wide can be grasped across its width"
    y = check_pose(T, lone)
    width_axis = rotz(0.4)[:, 1]
    if abs(y @ rotz(0.4)[:, 0]) > 0.99:
        raise AssertionError("the fingers close along the box's length (7 cm); the narrower side (4 cm) comes first")
    assert abs(y @ width_axis) > 0.999, "the fingers must close across the width, along the box's own y axis"
    big = box(0.5, 0.0, 0.0, 0.09, 0.075, 0.05)                         # 7.5 cm > 8 cm - 2 x 0.5 cm: too wide
    assert fn([big], 0) is None, "a box 7.5 cm wide does not fit in an opening of 8 cm with 5 mm on each side: None"
    snug = box(0.5, 0.0, 0.0, 0.09, 0.07, 0.05)
    assert fn([snug], 0) is not None, "a box 7 cm wide fits exactly (8 cm - 2 x 0.5 cm): grasp it"
    # A neighbour where one finger of the width grasp would go: 2.5 cm beside the box's long side.
    target = box(0.5, 0.0, 0.0, 0.06, 0.04, 0.05)
    beside = box(0.5, 0.02 + 0.025 + 0.02, 0.0, 0.10, 0.04, 0.05)      # its near side 2.5 cm from the target's
    T = fn([target, beside], 0)
    assert T is not None and abs(check_pose(T, target) @ [0, 1, 0]) > 0.999, (
        "a neighbour 2.5 cm beside the long side leaves room for a finger (which reaches 0.5 to 1.5 cm beyond it): "
        "grasp across the width")
    tight = box(0.5, 0.02 + 0.012 + 0.02, 0.0, 0.06, 0.04, 0.05)        # 1.2 cm gap: the finger (to 1.5 cm) hits it
    T = fn([target, tight], 0)
    assert T is not None, "the width grasp is blocked, but the length grasp (6 cm) is possible and free"
    y = check_pose(T, target)
    if abs(y @ [0, 1, 0]) > 0.99:
        raise AssertionError("a finger of the width grasp would overlap the box 1.2 cm away (the finger reaches from "
                             "0.5 to 1.5 cm beyond the side): the fingers must close along the length instead")
    assert abs(y @ [1, 0, 0]) > 0.999, "with the width blocked, close the fingers along the length"
    diamond = box(0.53, 0.05, np.pi / 4, 0.04, 0.04, 0.05)               # a square turned by 45°, near the finger
    T = fn([target, diamond], 0)
    if T is not None and abs(check_pose(T, target) @ [1, 0, 0]) > 0.999:
        raise AssertionError("a square neighbour turned by 45° blocked the width grasp: its bounding box overlaps "
                             "the finger, the square itself does not (it is 3.5 cm from the finger's corner in |dx| "
                             "+ |dy|, and reaches 2.8 cm). Test the rectangles themselves: the separating-axis test")
    assert T is not None and abs(check_pose(T, target) @ [0, 1, 0]) > 0.999, (
        "the turned square leaves the width grasp free: close across the width")
    blocked_both = [target, tight, box(0.5 + 0.03 + 0.012 + 0.02, 0.0, 0.0, 0.04, 0.10, 0.05)]
    assert fn(blocked_both, 0) is None, "both grasps are blocked by neighbours: None"
    other = box(0.7, 0.2, 0.4, 0.07, 0.04, 0.05)
    T = fn([target, tight, other], 2)                                    # picking another box of the list
    assert T is not None and np.allclose(np.asarray(T)[:2, 3], other["T"][:2, 3]), "grasp box k of the list"
    scene = [(0.45, -0.15, 0.5, 0.07, 0.04, 0.05), (0.65, 0.15, -0.3, 0.12, 0.09, 0.03)]   # the whole chain
    depth = render_depth_boxes(K_CAM, T_OVERHEAD, 640, 480, scene)
    depth = depth + np.random.default_rng(5).normal(0, 0.001, (480, 640))
    found = detect_boxes(depth, K_CAM, T_OVERHEAD, np.random.default_rng(2))
    near = int(np.argmin([np.hypot(b["T"][0, 3] - 0.45, b["T"][1, 3] + 0.15) for b in found]))
    T = fn(found, near)
    assert T is not None, "the chain: the 7 x 4 cm box detected in the image can be grasped across its width"
    T = np.asarray(T, dtype=float)
    assert np.allclose(T[:3, 3], [0.45, -0.15, 0.025], atol=0.003), (
        "the chain: the hand should be above (0.45, -0.15) at 2.5 cm, half the box's height; it is at "
        f"{T[:3, 3].round(3)}")
    assert abs(T[:3, 1] @ np.r_[rotz(0.5)[:2, 1], 0.0]) > 0.999, "the chain: close the fingers across the box's width"
    assert fn(found, 1 - near) is None, "the chain: the 12 x 9 cm box is wider than the opening on both sides: None"
""",
    [r"""Two candidates, two tests each. The geometry is easiest in the target box's own frame (its x along the length,
y along the width): there the fingers of a candidate are axis-aligned rectangles whose centres you can write down,
and only the neighbours need turning.""",
     r"""Closing across the width (along the box's y): the fingers' centres are at $\pm(w/2 + c + t/2)$ along y, each of
size $t$ along y and $W$ along x (FINGER = (W, t)). Two rectangles (centre, unit axes, half-sizes) do not overlap
if, along one of the four axes (two per rectangle), the distance between the centres projected on that axis exceeds
the sum of their half-extents projected on it.""",
     r"""Projected half-extent of a rectangle with axes $a_1, a_2$ and half-sizes $h_1, h_2$ on a unit axis $n$:
$h_1 |a_1 \cdot n| + h_2 |a_2 \cdot n|$. The hand: $z = (0, 0, -1)$, $y$ = the closing axis (a horizontal unit
vector), $x = y \times z$; `make_T(np.column_stack([x, y, z]), [cx, cy, height / 2])`."""],
    r"""
def choose_grasp(boxes, k, clearance=0.005):
    def rectangle(T, size):                                    # a top face: centre, axes (columns), half-sizes
        return T[:2, 3], T[:2, :2], np.array(size) / 2

    def overlap(r1, r2):                                       # the separating-axis test for two rectangles
        (c1, A1, h1), (c2, A2, h2) = r1, r2
        for n in np.column_stack([A1, A2]).T:
            if abs((c2 - c1) @ n) > h1 @ np.abs(A1.T @ n) + h2 @ np.abs(A2.T @ n):
                return False                                   # a gap along this axis: no overlap
        return True

    target = boxes[k]
    T, (length, width) = np.asarray(target["T"], dtype=float), target["size"]
    others = [rectangle(np.asarray(b["T"], dtype=float), b["size"]) for i, b in enumerate(boxes) if i != k]
    candidates = [(T[:3, 1], width), (T[:3, 0], length)]       # close across the width (along y) first, then the length
    for axis, span in sorted(candidates, key=lambda c: c[1]):
        if span > OPENING - 2 * clearance:
            continue                                           # the box does not fit between the open fingers
        axis = axis / np.linalg.norm(axis)
        across = np.array([-axis[1], axis[0]])
        A = np.column_stack([axis[:2], across])                # finger axes: thickness along the closing axis
        fingers = [(T[:2, 3] + side * (span / 2 + clearance + FINGER[1] / 2) * axis[:2], A,
                    np.array([FINGER[1], FINGER[0]]) / 2) for side in (-1, 1)]
        if any(overlap(f, o) for f in fingers for o in others):
            continue                                           # a finger would land on a neighbour
        z = np.array([0.0, 0.0, -1.0])
        y = np.array([axis[0], axis[1], 0.0])
        return make_T(np.column_stack([np.cross(y, z), y, z]), [T[0, 3], T[1, 3], target["height"] / 2])
    return None
""", "choose_grasp")
