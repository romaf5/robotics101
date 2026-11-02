"""Practice · Part 10 · Motion planning: six tasks, from the configuration space of a round robot to informed
sampling for RRT*."""
from common import md, code, practice_cells

PART = 10
CELLS = []

CELLS.append(md(r"""
---
# Part 10 · Motion planning

**What Part 10 taught** (`03_planning_and_estimation.ipynb`, Part 10): planning is search in **configuration
space**, where the whole robot is one point and an obstacle becomes the set of configurations that touch it. On
a grid, **A\*** orders its queue by $f = g + h$; an **admissible** heuristic (one that never overestimates the
cost still to go, like the octile distance with straight steps of 1 and diagonal steps of $\sqrt 2$) keeps the
path optimal, and `weight` > 1 trades optimality for speed. Grids die beyond three or four joints, so sampling
planners see the world only through `is_free(q)`: **PRM** joins free samples to their $k$ nearest by free edges
(`edge_free` checks points at most `step` apart) and answers queries with Dijkstra; **RRT** steers its nearest
node one step towards a random sample; **RRT-Connect** grows two trees that reach for each other; **RRT\*** picks
the cheapest parent within a radius and rewires, and its path tends to the optimum. A path is then shortcut, given
a margin, and timed.

Conventions, as in the main notebook: grid cells are `(i, j)` index pairs, a straight step costs 1 and a diagonal
step $\sqrt 2$, and a diagonal step may not squeeze between two occupied cells. The two-link arm has links of 1.0
and 0.8 m and two discs `[centre x, centre y, radius]`; its configurations are joint angles in radians.
"""))

CELLS.append(code(r"""
import heapq
from r101.planning import astar, edge_free, path_length, prm, prm_query, rrt, rrt_connect, shortcut

LENGTHS = [1.0, 0.8]                                          # the two-link arm of Part 10 and its two discs
OBSTACLES = np.array([[1.2, 0.9, 0.30], [-0.9, 1.2, 0.25]])
Q_START, Q_GOAL = np.array([-0.5, 0.5]), np.array([2.8, -0.8])
DISCS = OBSTACLES.tolist()

def arm_free(q):
    '''True if the two-link arm at q touches no disc (Part 10's is_free, in plain floats); counts its calls.'''
    arm_free.calls += 1
    x1, y1 = LENGTHS[0] * math.cos(q[0]), LENGTHS[0] * math.sin(q[0])
    x2, y2 = x1 + LENGTHS[1] * math.cos(q[0] + q[1]), y1 + LENGTHS[1] * math.sin(q[0] + q[1])
    for ax_, ay_, bx_, by_ in ((0.0, 0.0, x1, y1), (x1, y1, x2, y2)):
        dx, dy = bx_ - ax_, by_ - ay_
        for cx, cy, r in DISCS:
            s = min(1.0, max(0.0, ((cx - ax_) * dx + (cy - ay_) * dy) / (dx * dx + dy * dy)))
            if math.hypot(cx - ax_ - s * dx, cy - ay_ - s * dy) < r:
                return False
    return True
arm_free.calls = 0

def arm_sample(rng):
    '''A configuration drawn uniformly from the box [-pi, pi) x [-pi, pi).'''
    return rng.uniform(-np.pi, np.pi, 2)

print("tools: astar, edge_free, path_length, prm, prm_query, rrt, rrt_connect, shortcut; arm_free, arm_sample")
"""))

# ------------------------------------------------------------------------------------------------------ P10.1
CELLS += practice_cells("P10.1", "The configuration space of a round robot", 1, "implement",
    r"""
A round vacuum robot of radius $r$ drives on an occupancy grid. Its configuration is the position of its centre,
so its configuration space is the grid itself, and an occupied cell forbids every centre position within $r$ of
it: the C-space obstacle is the map with every obstacle **grown by the robot's radius**. Plan for the centre
point on the grown map, and the round robot never touches anything. Write `inflate(occupied, radius)`.

* **Receives** `occupied`, an `(n_i, n_j)` array of booleans (`True` = occupied), and `radius` ≥ 0, in cells (it
  need not be a whole number).
* **Returns** a new boolean array of the same shape, `True` at every cell $(i, j)$ whose distance from the centre
  of some occupied cell $(k, l)$ is at most `radius`: $(i - k)^2 + (j - l)^2 \le r^2$.
* The map has edges: nothing outside it is an obstacle, and nothing wraps round from one side to the other. Do
  not modify `occupied`.
""",
    r"""
def inflate(occupied, radius):
    occupied = np.asarray(occupied, dtype=bool)
    # YOUR CODE HERE: return a new boolean grid
    raise NotImplementedError
""",
    r"""
def _tests(fn):
    def run(occupied, radius):
        before = occupied.copy()
        grown = fn(occupied, radius)
        assert grown is not None, "return the inflated grid, an array of booleans shaped like occupied"
        grown = np.asarray(grown)
        assert grown.shape == occupied.shape, f"return a grid of the map's shape {occupied.shape}, got {grown.shape}"
        assert np.array_equal(occupied, before), "the input grid was modified: build a new one"
        return grown.astype(bool)

    one = np.zeros((15, 15), dtype=bool); one[7, 7] = True              # a single occupied cell in the middle
    grown = run(one, 2.0)
    if grown.sum() == 25:
        raise AssertionError("a single cell grew into a 5 x 5 square: that bounds each coordinate separately. The "
                             "robot reaches every cell whose centre is within the radius: (i - k)² + (j - l)² <= r²")
    if grown.sum() == 9:
        raise AssertionError("radius 2 grew a single cell into 9 cells: a cell exactly 2 away, such as (7, 9), is "
                             "within reach of the robot's edge too. Compare with <=, not <")
    assert grown.sum() == 13, f"radius 2 grows one cell into 13 (a disc of lattice points), got {grown.sum()}"
    grown = run(one, 2.5)
    if grown.sum() == 13:
        raise AssertionError("radius 2.5 grew a single cell into 13 cells, the disc of radius 2: (7 + 2, 7 + 1) is "
                             "sqrt(5) = 2.24 away and must be in. Is the radius rounded down to a whole number "
                             "before the comparison (compare di² + dj² with 2.5², not 2²), or is the distance the "
                             "Manhattan one, |di| + |dj|, where the disc needs the Euclidean one?")
    ii, jj = np.indices(one.shape)
    assert np.array_equal(grown, (ii - 7) ** 2 + (jj - 7) ** 2 <= 6.25), (
        f"radius 2.5 around (7, 7): expected the 21 cells with (i-7)² + (j-7)² <= 6.25, got {grown.sum()} cells")
    assert run(one, 1.5).sum() == 9, (
        "radius 1.5 reaches the eight neighbours of a cell (the diagonal ones are sqrt(2) away)")
    assert np.array_equal(run(one, 0.0), one), "radius 0 changes nothing"
    edge = np.zeros((12, 12), dtype=bool); edge[0, 5] = True; edge[6, 11] = True
    grown = run(edge, 2.0)
    if grown[11, 5] or grown[10, 5] or grown[6, 0]:
        raise AssertionError("an obstacle on one edge of the map grew onto the opposite edge: np.roll wraps round. The "
                             "map is not a torus; cells outside it are simply not there")
    assert grown[2, 5] and grown[0, 3] and grown[6, 9] and grown[8, 11] and not grown[3, 5], (
        "an obstacle on the edge of the map grows inwards and along the edge, as far as the radius")

    rng = np.random.default_rng(0)                                     # a room with walls and furniture
    room = np.zeros((60, 80), dtype=bool)
    room[0, :] = room[-1, :] = room[:, 0] = room[:, -1] = True
    room[20:40, 30:33] = True; room[45:50, 50:70] = True
    room |= rng.random(room.shape) < 0.01
    radius = 3.2
    grown = run(room, radius)
    cells = np.argwhere(room)
    for i, j in rng.integers(0, [60, 80], size=(300, 2)):              # the definition, cell by cell
        near = np.min((cells[:, 0] - i) ** 2 + (cells[:, 1] - j) ** 2) <= radius ** 2
        assert grown[i, j] == near, (
            f"cell ({i}, {j}) is {'within' if near else 'farther than'} {radius} of an occupied cell, "
            f"but your grid says {grown[i, j]}")
    assert np.all(grown[room]), "every occupied cell stays occupied"
""",
    [r"""Each occupied cell stamps a disc of radius $r$ onto the result. Which offsets $(di, dj)$ belong to that disc?
There are only a few of them, and they are the same for every occupied cell.""",
     r"""Loop over the offsets with $di^2 + dj^2 \le r^2$ (both from $-\lfloor r \rfloor$ to $\lfloor r \rfloor$). For
each, OR into the result a copy of `occupied` shifted by $(di, dj)$, without wrapping: the shift moves cell $(i, j)$ to
$(i + di, j + dj)$, and what falls off the map is dropped.""",
     r"""For a shift $di \ge 0$ the source rows are `0 : n - di` and the destination rows `di : n`; for $di < 0$ they
are `-di : n` and `0 : n + di`. In one expression: source `max(0, -di) : n - max(0, di)`, destination
`max(0, di) : n - max(0, -di)`, and the same for the columns. Start from `out = occupied.copy()`."""],
    r"""
def inflate(occupied, radius):
    occupied = np.asarray(occupied, dtype=bool)
    out = occupied.copy()
    n_i, n_j = occupied.shape
    r = int(np.floor(radius))
    for di in range(-r, r + 1):
        for dj in range(-r, r + 1):
            if di * di + dj * dj > radius * radius:
                continue                              # the disc: only offsets within the robot's radius
            # occupied[i, j] marks out[i + di, j + dj]; rows and columns shifted off the map are dropped (no wrap)
            src = occupied[max(0, -di):n_i - max(0, di), max(0, -dj):n_j - max(0, dj)]
            out[max(0, di):n_i - max(0, -di), max(0, dj):n_j - max(0, -dj)] |= src
    return out
""", "inflate")

# ------------------------------------------------------------------------------------------------------ P10.2
CELLS += practice_cells("P10.2", "The cost-to-go map", 2, "implement",
    r"""
A\* is optimal when its heuristic never overestimates the cost still to go. To *check* a heuristic, you need that
cost itself for every cell: the **cost-to-go map**, the cost of the cheapest path from each cell to the goal. One
run of Dijkstra's algorithm **started at the goal** and run until the queue is empty computes all of it at once
(with these moves, the cheapest path from a cell to the goal costs what the cheapest path from the goal to the
cell does). Write `cost_to_go(occupied, goal, diagonal=True)`.

* **Receives** the grid `occupied`, the goal cell `goal = (i, j)`, and `diagonal` (`True`: eight moves, a diagonal
  step costs $\sqrt 2$ and may not squeeze between two occupied cells; `False`: the four straight moves only).
* **Returns** a float array shaped like the grid: 0 at the goal, the cost of the cheapest path to the goal at every
  free cell that can reach it, and `np.inf` at occupied cells and at free cells that cannot. If the goal itself is
  occupied, every entry is `np.inf`.
* The moves are those of `astar`, so for any cell `c` the result must equal `astar(occupied, c, goal)[1]["cost"]`;
  the tests compare with it. `astar` itself is switched off while your function runs: one search per cell would be
  the slow way round. `heapq` is imported. Do not modify `occupied`.

Once it passes, use it: is the Manhattan distance admissible with eight moves? The Euclidean distance? Twice the
octile distance? `h <= cost_to_go(...)` everywhere answers each in one line.
""",
    r"""
def cost_to_go(occupied, goal, diagonal=True):
    occupied = np.asarray(occupied, dtype=bool)
    # YOUR CODE HERE: Dijkstra from the goal over the whole grid
    raise NotImplementedError
""",
    r"""
def _tests(fn):
    import r101.planning as planning
    def refuse(*args, **kwargs):
        raise AssertionError("astar is switched off while cost_to_go runs: one Dijkstra from the goal computes every "
                             "cell's cost at once")

    def run(occupied, goal, diagonal=True):
        before = occupied.copy()
        space = getattr(fn, "__globals__", globals())                 # the namespace the function looks names up in
        saved = space.get("astar"), planning.astar
        space["astar"] = planning.astar = refuse
        try:
            cost = fn(occupied, goal, diagonal)
        finally:
            space["astar"], planning.astar = saved
        assert cost is not None, "return the cost-to-go map, a float array shaped like the grid"
        cost = np.asarray(cost, dtype=float)
        assert cost.shape == occupied.shape, f"return an array of the grid's shape {occupied.shape}, got {cost.shape}"
        assert np.array_equal(occupied, before), "the grid was modified"
        return cost

    empty = np.zeros((9, 9), dtype=bool)
    cost = run(empty, (4, 4))
    assert cost[4, 4] == 0, f"the goal costs 0 to reach from itself, got {cost[4, 4]}"
    if np.isclose(cost[1, 1], 3.0):
        raise AssertionError("on an empty grid (1, 1) is three diagonal steps from (4, 4): each costs sqrt(2), not 1. "
                             "Is this a breadth-first search, counting steps?")
    if np.isclose(cost[1, 1], 6.0):
        raise AssertionError("(1, 1) costs 6 from (4, 4): only straight steps were used. With diagonal=True a "
                             "diagonal step is allowed and costs sqrt(2)")
    assert np.isclose(cost[1, 1], 3 * np.sqrt(2)), (
        f"(1, 1) is 3 diagonal steps from (4, 4): 4.243, got {cost[1, 1]:.3f}")
    assert np.isclose(cost[0, 6], 2 + 2 * np.sqrt(2)), (
        f"(0, 6) is 2 diagonal and 2 straight steps from (4, 4): 4.828, got {cost[0, 6]:.3f}")
    assert np.isclose(run(empty, (4, 4), diagonal=False)[1, 1], 6.0), (
        "with diagonal=False, (1, 1) is 6 straight steps away")

    corner = np.zeros((3, 3), dtype=bool); corner[0, 1] = True        # the diagonal (1, 1) -> (0, 0) cuts a corner
    cost = run(corner, (0, 0))
    if np.isclose(cost[1, 1], np.sqrt(2)):
        raise AssertionError("(1, 1) reached (0, 0) by one diagonal step past the occupied cell (0, 1): a diagonal "
                             "step may not cut the corner of an occupied cell (both cells beside it must be free)")
    assert np.isclose(cost[1, 1], 2.0), (
        f"with (0, 1) occupied, (1, 1) reaches (0, 0) by two straight steps: 2, got {cost[1, 1]}")
    walled = np.zeros((5, 5), dtype=bool); walled[:, 2] = True
    cost = run(walled, (2, 0))
    assert np.all(np.isinf(cost[:, 2])), "occupied cells cannot reach the goal: their entry is np.inf"
    assert np.all(np.isinf(cost[:, 3:])), "cells cut off from the goal by a wall cannot reach it: np.inf"
    assert np.all(np.isfinite(cost[:, :2])), "every free cell on the goal's side of the wall has a finite cost"
    walled[2, 0] = True
    assert np.all(np.isinf(run(walled, (2, 0)))), "an occupied goal cannot be reached from anywhere: every entry np.inf"

    rng = np.random.default_rng(1)
    for diagonal in (True, False):
        maze = rng.random((40, 40)) < 0.28
        free = np.argwhere(~maze)
        goal = tuple(free[len(free) // 2])
        cost = run(maze, goal, diagonal)
        goal = tuple(int(v) for v in goal)
        for cell in free[rng.choice(len(free), 25, replace=False)]:
            cell = tuple(int(v) for v in cell)
            want = astar(maze, cell, goal, diagonal=diagonal)[1]["cost"]
            got = cost[cell]
            assert np.isclose(got, want) or (np.isinf(got) and np.isinf(want)), (
                f"diagonal={diagonal}: cell {cell} costs {want:.4f} to reach the goal {goal} (astar), your map "
                f"says {got:.4f}" + (" (a cell's cost is final only when the cell comes off the heap: until then a "
                "cheaper route may still turn up, and must replace the one recorded)" if got > want else ""))
""",
    [r"""Dijkstra's flood of 10.2 settles cells in order of their cost from where it started, and it stopped only
because it had reached the goal. Where should this flood start, and when should it stop?""",
     r"""Keep `cost = np.full(shape, np.inf)`, set `cost[goal] = 0` and push `(0.0, goal)` on a heap. Pop the cheapest
entry; skip it if its cost is larger than `cost[cell]` (an outdated entry). Offer each neighbour the route through
the cell: if `c + step_cost < cost[nxt]`, store it and push it.""",
     r"""Neighbour `nxt = (i + di, j + dj)` must be on the grid and free; a diagonal step (`di and dj` both nonzero)
also needs `occupied[nxt[0], j]` and `occupied[i, nxt[1]]` free, and costs `np.sqrt(2)`. If `occupied[goal]`,
return the all-inf array straight away."""],
    r"""
def cost_to_go(occupied, goal, diagonal=True):
    occupied = np.asarray(occupied, dtype=bool)
    n_i, n_j = occupied.shape
    cost = np.full(occupied.shape, np.inf)
    goal = tuple(goal)
    if occupied[goal]:
        return cost
    steps = [(1, 0), (-1, 0), (0, 1), (0, -1)] + ([(1, 1), (1, -1), (-1, 1), (-1, -1)] if diagonal else [])
    cost[goal], frontier = 0.0, [(0.0, goal)]
    while frontier:                                   # Dijkstra from the goal, until every reachable cell is final
        c, (i, j) = heapq.heappop(frontier)
        if c > cost[i, j]:
            continue                                  # an outdated entry: this cell was reached more cheaply since
        for di, dj in steps:
            a, b = i + di, j + dj
            if not (0 <= a < n_i and 0 <= b < n_j) or occupied[a, b]:
                continue
            if di and dj and (occupied[a, j] or occupied[i, b]):
                continue                              # no diagonal step past the corner of an occupied cell
            new = c + (np.sqrt(2) if di and dj else 1.0)
            if new < cost[a, b]:
                cost[a, b] = new
                heapq.heappush(frontier, (new, (a, b)))
    return cost
""", "cost_to_go")

# ------------------------------------------------------------------------------------------------------ P10.3
CELLS += practice_cells("P10.3", "The tree that grew as a chain", 2, "debug",
    r"""
A colleague wrote an RRT with plain loops ("easier to read than NumPy", they say). On the test world (a point robot
in the unit square, and a thin wall in the middle, 1.05 cm thick, from $y = 0$ to $y = 0.7$, with the way round
above it) its tree does not branch: it grows as one long chain. Once that is fixed, the paths it finds cross the
wall, which a plot shows at once. The function has **two bugs**, and the second shows only once the first is
fixed. Delete its first line, run the tests to see the symptoms, then find and fix both.

* **Receives** `start`, `goal`, `sample(rng)`, `is_free(q)`, the `step_size` of the tree, `max_iters`, a generator
  `rng` and the `goal_bias`, as the package's `rrt`.
* **Returns** `(path, info)`: the path as an array of configurations from `start` to `goal` (or `None`), and
  `info` with the tree's `"nodes"` and `"parent"` arrays and the number of `"iters"`.
* Every segment of the tree, and so of the path, must be free, checked at points at most 1 cm apart, both ends
  included (as `edge_free(..., step=0.01)` checks it). The tests measure exactly how far each segment runs inside
  the wall and refuse any run longer than 1 cm, which no such check can let through.

`rrt`, `rrt_connect` and `rrt_star` are switched off while your function runs: the colleague's code is what you
fix.
""",
    r"""
def plan_rrt(start, goal, sample, is_free, step_size, max_iters, rng, goal_bias=0.05):
    raise NotImplementedError("delete this line, run the tests, then find and fix the two bugs below")
    start, goal = np.asarray(start, dtype=float), np.asarray(goal, dtype=float)
    nodes, parent = [start], [-1]

    def nearest(q):                                               # the node closest to q, by a plain loop
        best_k, best_d = 0, math.inf
        for k, node in enumerate(nodes):
            d = math.dist(node, q)
            if d < best_d:
                best_k = k
        return best_k

    def segment_free(a, b):                                       # the branch from a to b: its ends and its middle
        return all(is_free(a + s * (b - a)) for s in (0.0, 0.5, 1.0))

    for it in range(1, max_iters + 1):
        target = goal if rng.random() < goal_bias else sample(rng)
        k = nearest(target)
        gap = math.dist(nodes[k], target)
        q_new = target if gap <= step_size else nodes[k] + step_size * (target - nodes[k]) / gap
        if not segment_free(nodes[k], q_new):
            continue
        nodes.append(q_new)
        parent.append(k)
        if math.dist(q_new, goal) <= step_size and segment_free(q_new, goal):
            nodes.append(goal)
            parent.append(len(nodes) - 2)
            path = [len(nodes) - 1]
            while parent[path[-1]] >= 0:
                path.append(parent[path[-1]])
            return np.array(nodes)[path[::-1]], {"nodes": np.array(nodes), "parent": np.array(parent), "iters": it}
    return None, {"nodes": np.array(nodes), "parent": np.array(parent), "iters": max_iters}
""",
    r"""
def _tests(fn):
    import r101.planning as planning
    x0, x1 = 0.49475, 0.50525                          # the wall: x from x0 to x1 (1.05 cm), y up to 0.7
    def is_free(q):                                    # the unit square, less the wall
        x, y = q
        return 0 <= x <= 1 and 0 <= y <= 1 and not (x0 <= x <= x1 and y <= 0.7)
    def inside(a, b):                                  # how long a stretch of the segment a-b lies in the wall, exactly
        t0, t1, d = 0.0, 1.0, b - a
        for p, dp, lo, hi in ((a[0], d[0], x0, x1), (a[1], d[1], -1.0, 0.7)):
            if abs(dp) < 1e-15:
                if not lo <= p <= hi:
                    return 0.0
                continue
            u, v = (lo - p) / dp, (hi - p) / dp
            t0, t1 = max(t0, min(u, v)), min(t1, max(u, v))
        return max(0.0, t1 - t0) * float(np.linalg.norm(d))
    def refuse(*args, **kwargs):
        raise AssertionError("rrt, rrt_connect and rrt_star are switched off while plan_rrt runs: fix the "
                             "colleague's code")
    space = getattr(fn, "__globals__", globals())                     # the namespace the function looks names up in
    names = ("rrt", "rrt_connect", "rrt_star")
    def call(*args, **kwargs):
        saved = [space.get(n) for n in names] + [getattr(planning, n) for n in names]
        for n in names:
            space[n] = refuse
            setattr(planning, n, refuse)
        try:
            return fn(*args, **kwargs)
        finally:
            for n, a, b in zip(names, saved[:3], saved[3:]):
                space[n] = a
                setattr(planning, n, b)
    sample = lambda rng: rng.uniform(0, 1, 2)
    start, goal = np.array([0.2, 0.2]), np.array([0.8, 0.2])
    for seed in range(4):
        result = call(start.copy(), goal.copy(), sample, is_free, 0.1, 4000, np.random.default_rng(seed),
                      goal_bias=0.05)
        assert result is not None and len(result) == 2, "return (path, info)"
        path, info = result
        nodes, parent = np.asarray(info["nodes"], dtype=float), np.asarray(info["parent"])
        if len(nodes) > 20 and np.all(parent[1:-1] == np.arange(len(nodes) - 2)):
            raise AssertionError(
                f"seed {seed}: each of the {len(nodes) - 1} nodes hangs off the node added just before it: the tree "
                "is one long chain, a random walk, and not a tree. Print, for a few iterations, the index nearest() "
                "returns and the distances it compares")
        if path is None:
            far = np.linalg.norm(nodes - start, axis=1).max()
            raise AssertionError(f"seed {seed}: no path in 4000 iterations; the tree reached {far:.2f} from the start")
        path = np.asarray(path, dtype=float)
        assert np.allclose(path[0], start) and np.allclose(path[-1], goal), (
            "the path must begin at start and end at goal (one row per configuration)")
        steps = np.linalg.norm(np.diff(path, axis=0), axis=1)
        assert np.all(steps <= 0.1 + 1e-9), (
            f"a step of the path is {steps.max():.3f} long; the tree's steps are at most 0.1")
        for a, b in zip(path[:-1], path[1:]):
            if inside(a, b) > 0.01:
                raise AssertionError(
                    f"seed {seed}: the path crosses the wall between {a.round(4)} and {b.round(4)}: "
                    f"{1000 * inside(a, b):.1f} mm of that segment lie inside it. Both ends are free, the segment "
                    "between them is not. How many points of a branch does the colleague's check look at, how far "
                    "apart are they, and how thick is the wall?")
        for k, q in enumerate(nodes):
            assert is_free(q), (f"seed {seed}: node {k} at {q.round(4)} lies inside the wall: a branch is checked with "
                                "both of its ends")
        for k in range(1, len(nodes)):
            assert 0 <= parent[k] < k, f"seed {seed}: node {k} has parent {parent[k]}: a parent comes before its node"
            run = inside(nodes[parent[k]], nodes[k])
            assert run <= 0.01, (
                f"seed {seed}: the branch from node {parent[k]} to node {k} runs {1000 * run:.1f} mm inside the wall: "
                "a check whose points are more than 1 cm apart can step over that much")
        assert path[:, 1].max() > 0.7, "to get round the wall the path must pass above y = 0.7"
    # Every sample at (0.5, 0.3), inside the wall and one step from the start: no branch may join the tree.
    _, info = call(np.array([0.4, 0.3]), goal.copy(), lambda rng: np.array([0.5, 0.3]), is_free, 0.1, 20,
                   np.random.default_rng(9), goal_bias=0.0)
    nodes = np.asarray(info["nodes"], dtype=float)
    assert all(is_free(q) for q in nodes), (
        "every sample at (0.5, 0.3), inside the wall, 10 cm from the start (0.4, 0.3): a branch from the start to it "
        "joined the tree. The end of a branch must be checked as well as the points between")
""",
    [r"""Delete the first line and run the tests: the first message describes the shape of the tree. Print, for a
few iterations, the index `nearest()` returns and the distances it compared on the way: is it the closest node?""",
     r"""Bug 1: `nearest()` never lowers `best_d`, so every node beats infinity and the last one wins: each new node
grows from the newest. Bug 2 shows once that is fixed: `segment_free` looks at 3 points of a 10 cm branch, 5 cm
apart, and a wall 1.05 cm thick fits between them.""",
     r"""Add `best_d = d` beside `best_k = k`. Make `segment_free` look at points at most 1 cm apart, both ends
included: `return edge_free(a, b, is_free, step=0.01)`."""],
    r"""
def plan_rrt(start, goal, sample, is_free, step_size, max_iters, rng, goal_bias=0.05):
    start, goal = np.asarray(start, dtype=float), np.asarray(goal, dtype=float)
    nodes, parent = [start], [-1]

    def nearest(q):                                               # the node closest to q, by a plain loop
        best_k, best_d = 0, math.inf
        for k, node in enumerate(nodes):
            d = math.dist(node, q)
            if d < best_d:
                best_k, best_d = k, d                             # bug 1: remember the distance to beat
        return best_k

    def segment_free(a, b):                                       # bug 2: points at most 1 cm apart, not 3 points
        return edge_free(a, b, is_free, step=0.01)

    for it in range(1, max_iters + 1):
        target = goal if rng.random() < goal_bias else sample(rng)
        k = nearest(target)
        gap = math.dist(nodes[k], target)
        q_new = target if gap <= step_size else nodes[k] + step_size * (target - nodes[k]) / gap
        if not segment_free(nodes[k], q_new):
            continue
        nodes.append(q_new)
        parent.append(k)
        if math.dist(q_new, goal) <= step_size and segment_free(q_new, goal):
            nodes.append(goal)
            parent.append(len(nodes) - 2)
            path = [len(nodes) - 1]
            while parent[path[-1]] >= 0:
                path.append(parent[path[-1]])
            return np.array(nodes)[path[::-1]], {"nodes": np.array(nodes), "parent": np.array(parent), "iters": it}
    return None, {"nodes": np.array(nodes), "parent": np.array(parent), "iters": max_iters}
""", "plan_rrt")

# ------------------------------------------------------------------------------------------------------ P10.4
CELLS += practice_cells("P10.4", "How narrow is too narrow?", 2, "measure",
    r"""
10.8 claimed that what makes a problem hard for a sampling planner is not the number of dimensions but how
narrow the passages are. Measure it. The world: a point robot in the unit square $[0, 1]^2$, a wall that fills
$0.4 \le x \le 0.6$ except for a **corridor** of width $w$ through it, $0.8 - w/2 \le y \le 0.8 + w/2$. The robot
goes from `(0.1, 0.2)` to `(0.9, 0.2)`, so it must find the corridor and thread it.

Write `success_rates(planner, widths, seeds, budget)`.

* **Receives** a planner with the signature of the package's `rrt` and `rrt_connect` (`planner(start, goal,
  sample, is_free, step_size, max_iters, rng, step=...)`), a list of corridor `widths`, a number of `seeds` and an
  iteration `budget`.
* For each width, run the planner once per seed `s` in `range(seeds)` with `step_size=0.05`,
  `max_iters=budget`, `rng=np.random.default_rng(s)` and `step=0.005` (the edge check's resolution), with
  `sample(rng) = rng.uniform(0, 1, 2)`. A run succeeds if it returns a path.
* **Returns** an array with one number per width: the fraction of runs that succeeded.

The tests run both planners on four widths. Once it passes, look at where each one breaks down, and try a
larger budget.
""",
    r"""
def success_rates(planner, widths, seeds, budget):
    # YOUR CODE HERE: one success fraction per width
    raise NotImplementedError
""",
    r"""
def _tests(fn):
    import base64, json
    widths = [0.08, 0.04, 0.02, 0.01]
    # The fractions measured offline (10 seeds, 600 iterations), kept encoded as the hints are: the experiment is
    # yours to run. They are decoded only to say what the experiment should have given, if yours gives otherwise.
    want = json.loads(base64.b64decode(
        "eyJycnQiOiBbMS4wLCAxLjAsIDAuNCwgMC4xXSwgInJydF9jb25uZWN0IjogWzEuMCwgMC45LCAwLjgsIDAuN119").decode())
    calls = []
    def counting(planner):
        def wrapped(*args, **kwargs):
            calls.append(kwargs.get("step"))
            return planner(*args, **kwargs)
        return wrapped
    for planner in (rrt, rrt_connect):
        calls.clear()
        got = fn(counting(planner), widths, 10, 600)
        assert got is not None, "return one success fraction per width"
        got = np.asarray(got, dtype=float)
        assert got.shape == (4,), f"four widths, four fractions: shape (4,), got {got.shape}"
        assert len(calls) == 40, f"10 seeds x 4 widths is 40 runs of the planner; it was called {len(calls)} times"
        assert all(s == 0.005 for s in calls), "pass step=0.005 to the planner: its edge check must not jump the wall"
        assert np.all((0 <= got) & (got <= 1)), f"fractions lie between 0 and 1, got {got}"
        name = planner.__name__
        if not np.allclose(got, want[name]):
            hint = (" (Does each run get its own generator, np.random.default_rng(seed)? One generator shared by all "
                    "the runs makes every run but the first start from a different state.)")
            raise AssertionError(f"{name}: success fractions {got} for widths {widths}; the experiment as specified "
                                 f"gives {want[name]}. Check the corridor (centred on y = 0.8), the wall "
                                 f"(0.4 <= x <= 0.6), start, goal and step_size.{hint}")
""",
    [r"""The experiment is two loops around one call of the planner, one over the widths and one over the seeds. Of
the planner's arguments, which one has to change with the width, and which one must be new for every run?""",
     r"""For each width, write `is_free` for that width: inside the square, and not in the wall unless inside the
corridor (a function defined inside the loop over the widths, or one that builds `is_free` for a given `w`, keeps
the width it was made with). Then `wins = 0`; for `s in range(seeds)`: `path, _ = planner(start, goal, sample,
is_free, 0.05, budget, np.random.default_rng(s), step=0.005)`; count the runs where `path is not None`. The fraction
is `wins / seeds`.""",
     r"""`is_free(q)` is `0 <= x <= 1 and 0 <= y <= 1 and not (0.4 <= x <= 0.6 and not (0.8 - w/2 <= y <= 0.8 + w/2))`.
Return `np.array(fractions)`."""],
    r"""
def success_rates(planner, widths, seeds, budget):
    start, goal = np.array([0.1, 0.2]), np.array([0.9, 0.2])
    sample = lambda rng: rng.uniform(0.0, 1.0, 2)                  # uniform in the unit square
    fractions = []
    for w in widths:
        def is_free(q, w=w):                          # the wall, with its corridor of width w around y = 0.8
            x, y = q
            in_wall = 0.4 <= x <= 0.6 and not (0.8 - w / 2 <= y <= 0.8 + w / 2)
            return 0 <= x <= 1 and 0 <= y <= 1 and not in_wall
        wins = sum(planner(start, goal, sample, is_free, 0.05, budget, np.random.default_rng(s), step=0.005)[0]
                   is not None for s in range(seeds))
        fractions.append(wins / seeds)
    return np.array(fractions)
""", "success_rates")

# ------------------------------------------------------------------------------------------------------ P10.5
CELLS += practice_cells("P10.5", "Check only what you use: lazy PRM", 3, "extend",
    r"""
Building a PRM checks every edge of the roadmap, and almost all of them are never on any path. "On a real robot"
mentioned the fix: check edges **lazily**. Search the roadmap as if every edge were free; check only the edges of
the path found; if one collides, delete it and search again; stop when a path survives its own check. The answer
is the shortest path among the free edges, exactly what checking everything first would give, for a fraction of
the collision checks. Write `lazy_shortest_path(points, edges, s, g, is_free, step=0.05)`.

* **Receives** `points`, an `(n, d)` array of free configurations; `edges`, a list of candidate pairs `(i, j)`,
  none of them checked yet; the indices `s` and `g` of the start and the goal in `points`; `is_free`; and the
  `step` for `edge_free`. An edge costs the distance between its two points.
* **Returns** `(path, info)`: the path as an `(m, d)` array whose rows are rows of `points`, from `points[s]` to
  `points[g]` (or `None` if no path of free edges exists), and `info` with `"cost"` (the path's length, `np.inf` without
  a path) and `"checked"`, the list of the edges you checked, each once, as pairs `(i, j)` with `i < j`.
* Check an edge at most once (remember the verdict) and only when it lies on a path you are about to return.

The tests use the two-link arm of Part 10 (`arm_free`, which counts its calls) and compare with the eager answer;
they expect well under a quarter of the edges, and of the eager collision checks, to be spent.
""",
    r"""
def lazy_shortest_path(points, edges, s, g, is_free, step=0.05):
    # YOUR CODE HERE: return (path or None, {"cost": ..., "checked": [...]})
    raise NotImplementedError
""",
    r"""
def _tests(fn):
    rng = np.random.default_rng(0)
    nodes = []
    while len(nodes) < 160:                                            # free samples, as prm draws them
        q = arm_sample(rng)
        if arm_free(q):
            nodes.append(q)
    points = np.vstack([nodes, Q_START, Q_GOAL])
    s, g = len(points) - 2, len(points) - 1
    edges = set()
    for i in range(len(points)):                                      # each point joined to its 8 nearest
        for j in np.argsort(np.linalg.norm(points - points[i], axis=1))[1:9]:
            edges.add((min(i, int(j)), max(i, int(j))))
    edges = sorted(edges)
    free_edges = [e for e in edges if edge_free(points[e[0]], points[e[1]], arm_free)]
    eager_path, eager = prm_query(points, free_edges, points[s], points[g], arm_free, k=1)   # check everything first
    arm_free.calls = 0
    result = fn(points.copy(), list(edges), s, g, arm_free, step=0.05)
    calls = arm_free.calls
    assert result is not None and len(result) == 2, "return (path, info)"
    path, info = result
    assert path is not None, ("a path of free edges exists between start and goal; your search returned None. "
                              "(Deleting more than the one edge that collides can cut every route)")
    path = np.asarray(path, dtype=float)
    checked = [tuple(int(k) for k in e) for e in info["checked"]]
    assert np.allclose(path[0], points[s]) and np.allclose(path[-1], points[g]), (
        "the path runs from points[s] to points[g]")
    index = {tuple(p): k for k, p in enumerate(points)}
    walk = [index.get(tuple(p)) for p in path]
    assert None not in walk, "every point of the path must be one of `points`"
    used = [(min(a, b), max(a, b)) for a, b in zip(walk[:-1], walk[1:])]
    assert all(e in set(edges) for e in used), "the path may only use candidate edges"
    for e in used:
        if not edge_free(points[e[0]], points[e[1]], arm_free):
            raise AssertionError(f"edge {e} of the returned path collides: every edge of a path must be checked "
                                 "before the path is returned, and a colliding edge deleted before searching again")
    assert all(e in checked for e in used), "every edge of the returned path must have been checked (and listed)"
    assert len(checked) == len(set(checked)), (
        "an edge appears twice in info['checked']: remember the verdict of every edge you check, and never check it "
        "again")
    assert all(i < j for i, j in checked) and set(checked) <= set(edges), (
        "list checked edges as candidate pairs (i, j), i < j")
    once = sum(int(np.ceil(np.linalg.norm(points[i] - points[j]) / 0.05)) + 1 for i, j in checked)
    assert calls <= once, (
        f"{calls} collision checks, but the {len(checked)} edges you list cost at most {once} if each is checked "
        "once: some edge was checked again in a later round. Remember every verdict and look it up before checking")
    if len(checked) == len(edges):
        raise AssertionError(f"all {len(edges)} candidate edges were checked: that is the eager PRM. Check an edge "
                             "only when it lies on the shortest path of the edges not yet known to collide")
    got_cost = path_length(path)
    assert np.isclose(info["cost"], got_cost), (
        f"info['cost'] ({info['cost']:.4f}) must be the path's length ({got_cost:.4f})")
    if got_cost > eager["cost"] + 1e-9:
        raise AssertionError(f"your path is {got_cost:.4f} rad long; the shortest path of free edges is "
                             f"{eager['cost']:.4f}. When a path fails its check, delete only the edge that collides "
                             "and search again")
    assert np.isclose(got_cost, eager["cost"]), (
        f"the shortest path of free edges is {eager['cost']:.4f} long, got {got_cost:.4f}")
    assert len(checked) < 0.25 * len(edges), (
        f"{len(checked)} of {len(edges)} edges checked: the lazy search should need well under a quarter of them")
    eager_calls = sum(int(np.ceil(np.linalg.norm(points[i] - points[j]) / 0.05)) + 1 for i, j in edges)
    assert calls < 0.25 * eager_calls, f"{calls} collision checks, against {eager_calls} for checking every edge"
    # No path: cut the goal off by keeping only the edges that avoid it.
    cut = [e for e in edges if g not in e]
    path, info = fn(points.copy(), cut, s, g, arm_free, step=0.05)
    assert path is None and np.isinf(info["cost"]), (
        "with no edge at the goal there is no path: return None and cost inf")
""",
    [r"""Two ingredients: a shortest-path search that can be told to ignore some edges, and a memory of the edges
already judged. Which edges must have been checked before you may return a path, and what should happen to the
search when one of them fails?""",
     r"""The search is Dijkstra's algorithm on the candidate graph minus the edges known to collide (`prm_query`'s
search, on a graph you build yourself). Around it, a loop: search, walk back along the parents to get the path's
edges, check those not yet checked, and either return or delete a colliding edge and search again.""",
     r"""Keep a dictionary `verdict[(i, j)]` for the edges checked so far. A round: Dijkstra from `s` over the edges
whose verdict is not `False`; if `g` is unreachable, return `None`. Otherwise walk the path's edges from the start;
for each edge without a verdict, check it with `edge_free(points[i], points[j], is_free, step)` and store the
result; at the first edge whose verdict is `False`, start the next round. Dijkstra on `neighbours[i] = [(j, length),
...]` (built once): `cost = {s: 0}`, `parent = {s: None}`, a heap of `(cost, node)`, skip outdated entries, relax
only edges whose `verdict.get(pair)` is not `False`. `info["checked"]` is `list(verdict)`."""],
    r"""
def lazy_shortest_path(points, edges, s, g, is_free, step=0.05):
    points = np.array(points, dtype=float)
    neighbours = {i: [] for i in range(len(points))}
    for i, j in edges:
        length = float(np.linalg.norm(points[i] - points[j]))
        neighbours[i].append((j, length))
        neighbours[j].append((i, length))
    verdict = {}                                      # (i, j) -> free or not, for the edges checked so far
    while True:
        cost, parent, frontier = {s: 0.0}, {s: None}, [(0.0, s)]
        while frontier:                               # Dijkstra over every edge not yet known to collide
            c, i = heapq.heappop(frontier)
            if c > cost[i]:
                continue
            for j, length in neighbours[i]:
                if verdict.get((min(i, j), max(i, j))) is False:
                    continue
                if c + length < cost.get(j, np.inf):
                    cost[j], parent[j] = c + length, i
                    heapq.heappush(frontier, (cost[j], j))
        if g not in cost:
            return None, {"cost": np.inf, "checked": list(verdict)}
        walk = [g]
        while parent[walk[-1]] is not None:
            walk.append(parent[walk[-1]])
        walk = walk[::-1]
        blocked = False
        for a, b in zip(walk[:-1], walk[1:]):         # check only the edges of this path, each at most once
            pair = (min(a, b), max(a, b))
            if pair not in verdict:
                verdict[pair] = edge_free(points[a], points[b], is_free, step)
            if not verdict[pair]:
                blocked = True                        # this edge is gone; search again without it
                break
        if not blocked:
            return points[walk], {"cost": float(cost[g]), "checked": list(verdict)}
""", "lazy_shortest_path")

# ------------------------------------------------------------------------------------------------------ P10.6
CELLS += practice_cells("P10.6", "Sampling where it can still help", 3, "derive and verify",
    r"""
Once RRT\* has a path of length $c_\text{best}$, a sample $x$ can only shorten it if a path through $x$ could be
shorter: $|x - x_\text{start}| + |x - x_\text{goal}| < c_\text{best}$. That set is an **ellipse** (in $d$
dimensions, an ellipsoid of revolution) with the start and the goal as its foci. *Informed RRT\** draws its samples
uniformly from it instead of from the whole box, and the region shrinks with every improvement.

Work out the ellipsoid on paper (its centre, its long axis and the length of its semi-axes from $c_\text{best}$
and $c_\text{min} = |x_\text{goal} - x_\text{start}|$), and how to draw points **uniformly** in a unit ball of
dimension $d$; then write `informed_samples(start, goal, c_best, n, rng)`.

* **Receives** `start` and `goal` (arrays of length $d \ge 2$, different points), `c_best` ≥ $c_\text{min}$, the
  number of samples `n` and a generator `rng`.
* **Returns** an `(n, d)` array of points drawn uniformly from the set
  $\{x : |x - x_\text{start}| + |x - x_\text{goal}| \le c_\text{best}\}$.

A uniform ball is the trap: a direction drawn uniformly and a radius drawn uniformly from $[0, 1]$ do not give
it. The tests check that every point is inside, and that the points fill the inside evenly, in 2, 3, 7 and 12
dimensions; the 100,000 points in 12 dimensions must take well under a second (drawing from a box around the set
and keeping the points that fall inside would need about 3,000 draws per point there).
""",
    r"""
def informed_samples(start, goal, c_best, n, rng):
    start, goal = np.asarray(start, dtype=float), np.asarray(goal, dtype=float)
    # YOUR CODE HERE: an (n, d) array
    raise NotImplementedError
""",
    r"""
def _tests(fn):
    def run(start, goal, c_best, n, seed):
        start, goal = np.asarray(start, dtype=float), np.asarray(goal, dtype=float)
        kept = (start.copy(), goal.copy())
        x = fn(start, goal, c_best, n, np.random.default_rng(seed))
        assert x is not None, "return the samples, an (n, d) array"
        x = np.asarray(x, dtype=float)
        assert x.shape == (n, len(start)), (
            f"return {n} points of dimension {len(start)}: shape {(n, len(start))}, got {x.shape}")
        assert np.array_equal(start, kept[0]) and np.array_equal(goal, kept[1]), "start or goal was modified"
        return x

    # Each case: start, goal, c_best, an inner level c_q, and numbers measured offline on 4 million uniform samples:
    # the fraction of the set with |x - start| + |x - goal| <= c_q, the mean squared offsets from the centre along the
    # start-goal axis and across it, and the fraction within c_best / 4 of the centre along that axis. ("radius" is
    # the first fraction when the radius is drawn uniformly instead.)
    cases = [([1.0, 2.0], [4.0, 6.0], 7.0, 6.0, 0.5803, 0.7592, 3.0625, 1.5000, 0.6091),
             ([0.5, -1.0, 2.0], [2.0, 0.5, 1.0], None, None, 0.4135, 0.7407, 0.4648, 0.3796, 0.6873),
             ([0.1, 0.4, -0.3, 1.0, 0.0, 0.7, -1.2], [1.0, -0.5, 0.2, 0.3, 0.9, 0.0, -0.4], None, None,
              0.0903, 0.7060, 0.2019, 0.4946, 0.8585),
             ([0.25, 0.79, 0.55, -0.55, -0.4, 0.75, -0.99, 0.64, 0.59, -0.06, -0.39, -0.44],
              [-0.49, -0.11, 0.01, 0.11, 0.99, 0.59, 0.24, 0.98, -0.57, -0.68, 0.23, -0.91], None, None,
              0.0135, 0.6963, 0.2416, 1.0852, 0.9423)]
    for start, goal, c_best, c_q, inner, radius, along2, across2, middle in cases:
        start, goal = np.array(start), np.array(goal)
        c_min = np.linalg.norm(goal - start)
        c_best, c_q, d = c_best or 1.3 * c_min, c_q or 1.15 * c_min, len(start)
        t0 = time.perf_counter()
        x = run(start, goal, c_best, 100000, d)
        took = time.perf_counter() - t0
        assert took < 1.0, (
            f"d = {d}: 100,000 points took {took:.1f} s. Two things make it this slow: a Python loop over the "
            "points (draw all of them at once, as arrays), or drawing from a box and keeping the points inside the "
            "set, which needs ever more draws as d grows (about 3,000 per point in 12 dimensions: draw from the "
            "unit ball directly, then stretch, turn and shift it)")
        total = np.linalg.norm(x - start, axis=1) + np.linalg.norm(x - goal, axis=1)
        offset = x - (start + goal) / 2
        along = offset @ (goal - start) / c_min
        outside = total > c_best * (1 + 1e-9)
        if outside.any():
            if np.abs(along[outside]).max() > c_best / 2:
                raise AssertionError(
                    f"d = {d}: {outside.mean():.0%} of the points lie outside the set, beyond the ends of its long "
                    "axis. On the long axis |x - start| + |x - goal| is twice the distance from the centre to the "
                    "end. (Is the long axis turned to point from start to goal?)")
            raise AssertionError(
                f"d = {d}: {outside.mean():.0%} of the points lie outside the set, too far from its long axis. At the "
                "end of a short axis both focal distances are equal. (Is the long axis turned to point from start to "
                "goal?)")
        assert np.abs(offset.mean(axis=0)).max() < 0.03, (
            f"d = {d}: the points are not centred half-way between start and goal")
        fraction = np.mean(total <= c_q)
        if abs(fraction - radius) < 0.02:
            raise AssertionError(
                f"d = {d}: {fraction:.0%} of the points lie in the inner part of the set, where a uniform sample puts "
                f"{inner:.0%}: the radius was drawn uniformly from [0, 1], which crowds the points towards the centre. "
                f"In a ball of dimension {d} the volume within radius r grows like r^{d}")
        assert abs(fraction - inner) < 0.01, (
            f"d = {d}: the points do not fill the set evenly: a fraction {fraction:.3f} lies in the inner part "
            f"|x - start| + |x - goal| <= {c_q:.3f}, where a uniform sample puts {inner:.3f}")
        got = np.mean(along ** 2), np.mean(np.sum(offset ** 2, axis=1) - along ** 2)
        assert abs(got[0] / along2 - 1) < 0.02 and abs(got[1] / across2 - 1) < 0.02, (
            f"d = {d}: the spread of the points along the start-goal axis and across it is {np.round(got, 4)}, where a "
            f"uniform sample of the set gives ({along2}, {across2})")
        assert abs(np.mean(np.abs(along) <= c_best / 4) - middle) < 0.006, (
            f"d = {d}: {np.mean(np.abs(along) <= c_best / 4):.3f} of the points lie within c_best / 4 of the centre "
            f"along the start-goal axis, where a uniform sample puts {middle}: the directions are not uniform (a "
            "direction is uniform when it is a standard normal vector divided by its length)")
    x = run([0.0, 0.0], [2.0, 0.0], 2.0 + 1e-9, 200, 1)
    assert np.all(np.abs(x[:, 1]) < 1e-3) and np.all((x[:, 0] > -1e-6) & (x[:, 0] < 2 + 1e-6)), (
        "with c_best = c_min the set is the segment from start to goal")
""",
    [r"""On the long axis, $|x - x_s| + |x - x_g|$ is the distance between the two ends of the ellipse, so the
semi-major axis is $a = c_\text{best} / 2$. At the end of the short axis the two distances are equal, $c_\text{best}/2$
each, and the foci are $c_\text{min}/2$ from the centre: Pythagoras gives the short semi-axis. For the ball: what
fraction of a $d$-ball's volume lies within radius $\rho$?""",
     r"""Semi-axes $a = c_\text{best}/2$ along $e_1 = (x_g - x_s)/c_\text{min}$, and $b = \sqrt{c_\text{best}^2 -
c_\text{min}^2}/2$ along every direction perpendicular to it. In the ball the fraction within $\rho$ is $\rho^d$,
so draw $U$ uniform in $[0, 1]$ and take $\rho = U^{1/d}$; a uniform direction is a standard normal vector divided
by its length. Then stretch by the semi-axes, turn $e_1$ onto the start-goal direction, and shift to the centre
$(x_s + x_g)/2$.""",
     r"""Unit-ball points: `v = rng.normal(size=(n, d))`, `v /= norm(v, axis=1, keepdims=True)`,
`ball = v * rng.uniform(size=(n, 1)) ** (1 / d)`. A rotation whose first column is $e_1$: QR of
`np.column_stack([e1, np.eye(d)[:, :d-1]])` (flip the first column if it came out as $-e_1$). Then
`x = centre + (ball * radii) @ C.T` with `radii = [a, b, ..., b]`."""],
    r"""
def informed_samples(start, goal, c_best, n, rng):
    start, goal = np.asarray(start, dtype=float), np.asarray(goal, dtype=float)
    d, c_min = len(start), np.linalg.norm(goal - start)
    e1 = (goal - start) / c_min
    C = np.linalg.qr(np.column_stack([e1, np.eye(d)[:, :d - 1]]))[0]   # an orthonormal basis whose first axis is +-e1
    C[:, 0] = e1                                                        # (QR may flip its sign)
    radii = np.r_[c_best / 2, np.full(d - 1, np.sqrt(max(c_best ** 2 - c_min ** 2, 0.0)) / 2)]
    v = rng.normal(size=(n, d))
    v /= np.linalg.norm(v, axis=1, keepdims=True)                       # uniform directions
    ball = v * rng.uniform(size=(n, 1)) ** (1 / d)                      # radius U^(1/d): the volume within r is r^d
    return (start + goal) / 2 + (ball * radii) @ C.T                    # stretch, turn onto start -> goal, shift
""", "informed_samples")
