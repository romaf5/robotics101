"""Part 10 · Motion planning.  Configuration space, grid search with A*, sampling planners (PRM, RRT, RRT-Connect,
RRT*), and the steps from a path to a motion a controller can track: on the two-link arm, then on the Panda."""
from common import md, code, src, video, quiz_cells, exercise_cells

PART = 10
CELLS = []

# ------------------------------------------------------------------------------------------------------ header
CELLS.append(md(r"""
---
# Part 10 · Motion planning

Notebook 2 ended with two ways of moving an arm. Part 6's computed torque follows whatever reference it is given:
tell the two-link arm below to go from its blue posture to its green one, and it will, straight through the two
discs in its way. Part 9's MPPI did choose a motion, and found its way round one obstacle, but only locally: it
tries variations of its current plan and moves the plan towards the ones that cost less. In a cluttered room no
small variation may get through, and MPPI cannot tell a hard problem from an impossible one. Part 9 closed on
the question that remains: "is there a route at all?". Answering it takes a **global search over the postures
the arm can take**, and that is this Part, **motion planning**: the *plan* box of the loop of Part 1, filled
with a search where Part 9 put a local optimiser.

You already know how to search a graph. What is new in robotics is *what the graph is a graph of*. A robot is
not a point: it is a chain of links, and every one of them can hit something. The idea that untangles this is
more than forty years old and still carries the whole subject: stop looking at the room, and look at the space of joint
angles instead. There the entire robot is one point, and planning becomes the problem you know: get a point
from here to there without touching the forbidden regions.

**What you build**

* The **configuration space** of a two-link arm, and the picture this Part turns on: a round obstacle in the
  room becomes a strange curved region in joint space.
* **A\*** on a grid of that space, and Dijkstra's algorithm as the same search without a compass.
* The reason grids stop working beyond three or four joints, in one table.
* **Sampling planners**, which never build the map: a roadmap (**PRM**), a tree (**RRT**), two trees
  (**RRT-Connect**), and a tree that keeps improving (**RRT\***).
* The last steps before a controller can take over: shortcutting a path, giving it a timing, and tracking it
  with the computed-torque controller of Part 6.
* The same pipeline on the seven-joint Panda, with MuJoCo's collision detection as the only description of
  the world.

**Notation.** A **configuration** $q$ is the list of joint angles: everything needed to say where every part of
the robot is. For the planar arm, $q = (q_1, q_2)$ in radians: $q_1$ is the angle of link 1, counter-clockwise
from the x axis, and $q_2$ is the angle of link 2 *relative to link 1*, as in Part 3. Both are kept in
$[-\pi, \pi)$. Obstacles in the plane are discs, stored one per row as `[centre x, centre y, radius]` in metres.
"""))

CELLS.append(video(10))

# ------------------------------------------------------------------------------------------------------ 10.1
CELLS.append(md(r"""
## 10.1 Planning is search in configuration space

Here is the problem for most of this Part: a two-link arm, two discs it must not touch, a start posture and a
goal posture. The obvious first try is to turn both joints steadily from their start angles to their goal
angles. The cell draws nine postures along that motion.
"""))

CELLS.append(code(r"""
LENGTHS = [1.0, 0.8]                                       # the two link lengths (m)
OBSTACLES = np.array([[1.2, 0.9, 0.30],                    # discs, one per row: centre x, centre y, radius (m)
                      [-0.9, 1.2, 0.25]])
Q_START, Q_GOAL = np.array([-0.5, 0.5]), np.array([2.8, -0.8])     # two configurations (q1, q2), in radians
DISC_COLORS = [PALETTE[1], PALETTE[6]]                     # orange and purple, here and in every later figure
RED, BLUE, GREEN = PALETTE[7], PALETTE[0], PALETTE[5]

def draw_workspace(ax, title=None):
    '''The room the arm lives in: the two discs and the arm's base.'''
    for (cx, cy, r), colour in zip(OBSTACLES, DISC_COLORS):
        ax.add_patch(plt.Circle((cx, cy), r, color=colour, lw=0))
    ax.plot(0, 0, "s", color=INK2, ms=8)
    ax.set(xlim=(-1.95, 1.95), ylim=(-1.95, 1.95), aspect="equal")
    finish(ax, title, "x (m)", "y (m)", legend=False)

def draw_arm(ax, q, color=INK2, **style):
    '''The arm at configuration q, as a line through its base, elbow and tip; returns the line.'''
    return ax.plot(*fk_planar(q, LENGTHS).T, "-o", color=color, lw=3, ms=5, **style)[0]

fig, ax = plt.subplots(figsize=(5, 5))
draw_workspace(ax, "Turn both joints steadily from start to goal")
for s in np.linspace(0, 1, 9)[1:-1]:
    q = Q_START + s * (Q_GOAL - Q_START)                   # a straight line in joint angles
    draw_arm(ax, q, color=MUTED, alpha=0.6)
draw_arm(ax, Q_START, color=BLUE, label="start"); draw_arm(ax, Q_GOAL, color=GREEN, label="goal")
ax.legend(loc="lower left"); plt.show()
"""))

CELLS.append(md(r"""
On the way, the arm sweeps straight through both discs (look at the grey postures whose second link crosses
one). So the plain motion fails, and it is not obvious from this picture
what to do instead. Swing the other way round? Fold the elbow first? Every candidate motion would have to be
checked posture by posture, link by link. The room is the wrong place to think.

**The change of viewpoint.** The arm's posture is fixed by two numbers, $(q_1, q_2)$. Draw a second picture
whose axes are those two numbers. In it the *whole arm is a single point*, and a motion of the arm is a curve.
This is the **configuration space**, or C-space. Its dimension is the number of joints, not the dimension of
the room.

The discs need translating too. A configuration is forbidden if the arm, placed in that posture, touches a
disc. So ask the question of every point of the new picture and colour in the ones that fail. The set of
forbidden configurations is called the **C-space obstacle**. Two functions do the work: a geometric test for one
posture, and a loop over a grid of postures.

The test: each link is a line segment. For each disc, find the point of the segment closest to the disc's centre
(project the centre onto the segment's line and clamp to the two ends) and compare that distance with the
radius.
"""))

CELLS.append(src("planning", "arm_collides", "cspace_grid"))

CELLS.append(code(r"""
from matplotlib.colors import to_rgb

GRID_N = 120                                               # grid cells per joint: 360° / 120 = 3° each
BLOBS = [cspace_grid(LENGTHS, OBSTACLES[k:k + 1], n=GRID_N) for k in range(2)]  # one map per disc, to colour them apart
OCCUPIED = BLOBS[0] | BLOBS[1]                             # [i, j] is True if q = (-pi + i * 3°, -pi + j * 3°) collides

CSPACE_RGB = np.ones((GRID_N, GRID_N, 3))                  # the map as a picture: white where the arm is free
for blob, colour in zip(BLOBS, DISC_COLORS):
    CSPACE_RGB[blob] = to_rgb(colour)
HALF = np.pi / GRID_N                                      # half a cell: cell i is centred on -pi + 2 pi i / GRID_N
EXTENT = (-np.pi - HALF, np.pi - HALF, -np.pi - HALF, np.pi - HALF)

def draw_cspace(ax, title=None, image=CSPACE_RGB):
    '''The configuration space: q1 across, q2 up, each C-space obstacle in the colour of its disc; returns the image.'''
    im = ax.imshow(image.transpose(1, 0, 2), origin="lower", extent=EXTENT, interpolation="nearest")
    ax.set(xlim=(-np.pi, np.pi), ylim=(-np.pi, np.pi), aspect="equal")
    ax.grid(False)
    finish(ax, title, "q1 (rad)", "q2 (rad)", legend=False)
    return im

fig, (left, right) = plt.subplots(1, 2, figsize=(10.5, 5))
draw_workspace(left, "The room: two links among discs")
draw_arm(left, Q_START, color=BLUE, label="start"); draw_arm(left, Q_GOAL, color=GREEN, label="goal")
left.legend(loc="lower left")
draw_cspace(right, "Configuration space: a point among stripes")
right.plot(*np.array([Q_START, Q_GOAL]).T, "--", color=MUTED, lw=1.5, label="the steady motion")
right.plot(*Q_START, "o", color=BLUE, ms=9, label="start"); right.plot(*Q_GOAL, "o", color=GREEN, ms=9, label="goal")
right.legend(loc="lower left"); plt.tight_layout(); plt.show()
print(f"{OCCUPIED.sum()} of {GRID_N * GRID_N} configurations collide ({100 * OCCUPIED.mean():.1f}%)")
print(f"shoulder angles q1 at which every elbow angle q2 collides: {OCCUPIED.all(axis=1).sum()} of {GRID_N}")
"""))

CELLS.append(md(r"""
Both pictures show the same problem. On the left it is a jointed arm among discs. On the right it is a point
among two curved stripes, and the question "how should the arm move?" has become "draw a curve from the blue
point to the green point that stays on white". The steady motion from the first figure is the dashed straight
line, and you can see where it goes wrong: it cuts through the orange stripe and then the purple one.

The stripes look nothing like discs, and that is the point of this Part. A C-space obstacle is not the
obstacle. It is the set of *postures* that touch the obstacle, and it takes its shape from the arm's kinematics.
The next cell moves the arm along the dashed line, showing both pictures at once. Watch the arm turn red exactly
while the point is inside a stripe.
"""))

CELLS.append(code(r"""
def replay(path, title, n_frames=scaled(45, 12)):
    '''Frames of a clip: the arm (left) and its configuration (right) moving along a C-space path (m, 2); fewer
    frames in fast mode.'''
    path = np.asarray(path, dtype=float)
    along = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]      # path length at each waypoint
    s = np.linspace(0, along[-1], n_frames)
    qs = np.column_stack([np.interp(s, along, path[:, k]) for k in range(2)])         # evenly spaced along the path
    fig, (left, right) = plt.subplots(1, 2, figsize=(6.4, 3.5), dpi=75)               # one figure for the whole clip
    draw_workspace(left, title); draw_cspace(right, "configuration space")
    right.plot(*path.T, color=MUTED, lw=1)
    arm = draw_arm(left, qs[0])
    trail, = right.plot([], [], color=BLUE, lw=2)
    dot, = right.plot([], [], "o", ms=7)
    plt.tight_layout()
    frames = []
    for k, q in enumerate(qs):
        colour = RED if arm_collides(q, LENGTHS, OBSTACLES) else BLUE
        arm.set_data(*fk_planar(q, LENGTHS).T); arm.set_color(colour)
        trail.set_data(*qs[:k + 1].T); dot.set_data([q[0]], [q[1]]); dot.set_color(colour)
        frames.append(fig_to_frame(fig))
    plt.close(fig)
    return frames + [frames[-1]] * 12

show_video(replay([Q_START, Q_GOAL], "the steady motion"), fps=15, width=480)
"""))

CELLS.append(md(r"""
**What to notice**

* Each stripe is in the colour of the disc that causes it. Only link 2 can reach these discs (both are more
  than one link length from the base), so for every direction of link 1 there is a short range of elbow angles
  that puts link 2 through a disc. As $q_1$ grows, that range slides: the stripe is slanted and curved.
* The free space is *connected*: the white region reaches from the blue point to the green one. But the path has
  to leave the straight line and go round the end of a stripe, which in the room means folding or stretching
  the elbow at the right moment.
* Nothing in the right-hand picture is special to arms. Any planner that can move a point among obstacles in
  this picture plans for the arm. That is the plan for the rest of the Part.
* One warning about the picture's edges. An angle of $-\pi$ and an angle of $+\pi$ are the same posture, so
  the left edge is glued to the right edge and the bottom to the top: the true space is the surface of a torus.
  A real joint usually has limits and cannot turn all the way round, so most planners treat the picture as a
  plain box, and so do the sampling planners below. The grid search can be told to use the wrap-around.
"""))

CELLS += quiz_cells("10.1",
    "A third disc of radius 0.2 is placed at (0.5, 0.5), which link 1 (length 1.0) can reach. In the map above, "
    "with q1 across and q2 up, what does this disc add?",
    ["A band that runs through every value of q2, over an interval of q1, as link 1 itself can hit the disc",
     "A round blob the size of the disc, centred on the configuration that puts the tip on its centre",
     "One more slanted stripe like the other two, only wider because the disc is nearer to the base",
     "A band that runs through every value of q1, over an interval of q2, because the elbow must stay clear"], "A",
    "While link 1 itself crosses the disc, the arm collides whatever the elbow does. Link 1 touches the disc when "
    "its direction is within about 16° of the disc's direction (45°), so every configuration with q1 in that "
    "interval is forbidden: a band from the bottom of the map to the top. This is the wall of Part 1's section "
    "1.3, whose disc was also within reach of link 1. (Link 2 adds bulges on both sides of it: Part 1's hooks.) "
    "A round blob is what a point robot would see; an arm is not a point in the room. A slanted stripe is "
    "what a disc makes when only link 2 can reach it. And a band over an interval of q2 would mean that some "
    "elbow angles collide for every direction of link 1, which is what a ring around the base would do. Note "
    "the consequence: the band cuts the box in two, and only the wrap-around at ±π still joins the halves.")

CELLS.append(md(r"""
**Why Part 1's picture looked different.** In Part 1 (section 1.3) a single disc became *a wall with two hooks*;
here the discs became stripes. The difference is where the discs are. Part 1's disc was within reach of link 1.
While link 1 lies across a disc, no elbow angle helps, so for a band of shoulder angles every value of $q_2$
collides: a wall from the bottom of the map to the top, like the band in the quiz above. The hooks were the
postures in which link 1 is clear but link 2 reaches the disc. The discs of this Part are out of link 1's reach
(every point of them is more than 1.0 m, the length of link 1, from the base), so link 1 is never the one in
the way, and what is left of Part 1's picture is the hooks. Here they are the slanted stripes: no shoulder angle
collides for every elbow angle (the last line printed under the map).
"""))

# ------------------------------------------------------------------------------------------------------ 10.2
CELLS.append(md(r"""
## 10.2 Grid search: Dijkstra and A\*

The map above is already a graph. Every white cell is a node, joined to its eight neighbours; a step sideways
or up costs 1 (cell width), a diagonal step costs $\sqrt 2$. Finding the shortest path on a graph with positive
edge costs is **Dijkstra's algorithm**: keep a priority queue of cells ordered by $g$, the cost of the cheapest
known route from the start; pop the cheapest cell, mark it done ("expand" it), and offer each neighbour a route
through it. Cells come out of the queue in order of their distance from the start, so the search floods outwards
like water, in all directions, until the flood reaches the goal.

That is wasteful when you know where the goal is. **A\*** changes one thing: the queue is ordered by

$$f(\text{cell}) = g(\text{cell}) + h(\text{cell}),$$

where the **heuristic** $h$ is an estimate of the cost still to go from that cell to the goal. A cell that is
cheap to reach but leads away from the goal now waits; cells on the way to the goal go first. If $h$ never
*overestimates* the true remaining cost (it is then called **admissible**), A\* still returns a shortest path.
With $h = 0$ it is Dijkstra's algorithm.

The best cheap estimate is the true cost on an empty grid, where nothing is in the way. Working that out is
the first exercise.
"""))

CELLS += exercise_cells("10.1",
    r"""
### Exercise 10.1 · The octile distance

On a grid where a straight step costs 1 and a diagonal step costs $\sqrt 2$, what does the cheapest path between
two cells cost when no cell is occupied? Implement `octile_distance(a, b)` for two cells `a = (i, j)` and
`b = (k, l)`.

Think of the two cells as the corners of a rectangle that is $d_i$ cells wide and $d_j$ cells tall. Each diagonal
step makes progress along both sides at once. How many diagonal steps are worth taking, and how many straight
steps are left over?
""",
    r"""
def octile_distance(a, b):
    di, dj = abs(a[0] - b[0]), abs(a[1] - b[1])
    # YOUR CODE HERE: the cost of the cheapest path made of straight steps (cost 1) and diagonal steps (cost sqrt(2))
    raise NotImplementedError
""",
    r"""
def _tests(fn):
    got = fn((2, 3), (2, 3))
    assert got is not None, "return the cost (a number)"
    assert np.isclose(got, 0.0), f"a cell is at distance 0 from itself, got {got}"
    assert np.isclose(fn((0, 0), (5, 0)), 5.0), f"five straight steps cost 5, got {fn((0, 0), (5, 0))}"
    assert np.isclose(fn((0, 0), (0, 4)), 4.0), f"four straight steps in the other direction cost 4, got {fn((0, 0), (0, 4))}"
    got = fn((0, 0), (3, 3))
    assert not np.isclose(got, 6.0), (
        "that is the Manhattan distance di + dj: the cost when diagonal steps are not allowed. "
        "Three diagonal steps reach (3, 3) for 3 * sqrt(2)")
    assert not np.isclose(got, 3.0), (
        "that is max(di, dj): the number of steps, counting a diagonal step as 1. A diagonal step costs sqrt(2)")
    assert np.isclose(got, 3 * np.sqrt(2)), f"(0, 0) to (3, 3) is three diagonal steps, 3 * sqrt(2) = 4.243, got {got}"
    got = fn((1, 1), (8, 3))                               # 7 across, 2 up: two diagonal steps and five straight ones
    assert not np.isclose(got, np.hypot(7, 2)), (
        "that is the straight-line (Euclidean) distance. The path must follow grid steps: "
        "for 7 across and 2 up, two diagonal steps and five straight ones")
    assert np.isclose(got, 5 + 2 * np.sqrt(2)), f"(1, 1) to (8, 3): expected 5 + 2 * sqrt(2) = 7.828, got {got}"
    assert np.isclose(fn((8, 3), (1, 1)), got), "the distance from b to a must equal the distance from a to b"
    assert np.isclose(fn((0, 9), (2, 0)), 7 + 2 * np.sqrt(2)), "check the case where dj is larger than di"
""",
    r"""
def octile_distance(a, b):
    di, dj = abs(a[0] - b[0]), abs(a[1] - b[1])
    # min(di, dj) diagonal steps use up the shorter side; the rest of the longer side is straight steps.
    return np.sqrt(2) * min(di, dj) + (max(di, dj) - min(di, dj))
""", "octile_distance")

CELLS.append(md(r"""
The package's `astar` uses this distance as its heuristic (written as $\max + (\sqrt 2 - 1)\min$, the same
number). It is admissible: obstacles can only make the true path longer than the empty-grid path. The whole
search is below. Read the loop once; it is the textbook algorithm with three robot-specific details: a diagonal
step may not squeeze between two occupied cells, `wrap=True` glues opposite edges of the grid together, and
`weight` multiplies the heuristic (0 gives Dijkstra, 1 gives A\*).
"""))

CELLS.append(code(r"""
import heapq                 # the priority queue that astar and prm_query use
"""))

CELLS.append(src("planning", "astar"))

CELLS.append(code(r"""
def to_cell(q):
    '''Grid cell (i, j) nearest to the configuration q.'''
    return tuple(int(c) for c in np.round((np.asarray(q) + np.pi) / (2 * np.pi / GRID_N)).astype(int) % GRID_N)

def to_q(cells):
    '''Configurations (m, 2) at the centres of grid cells (m, 2).'''
    return -np.pi + 2 * np.pi * np.asarray(cells, dtype=float) / GRID_N

CELL = 2 * np.pi / GRID_N                                  # the width of one cell, in radians
start_cell, goal_cell = to_cell(Q_START), to_cell(Q_GOAL)
searches = {"Dijkstra (weight 0)": astar(OCCUPIED, start_cell, goal_cell, weight=0.0),
            "A* (weight 1)": astar(OCCUPIED, start_cell, goal_cell),
            "A*, heuristic doubled (weight 2)": astar(OCCUPIED, start_cell, goal_cell, weight=2.0)}
print(f"free cells in the map: {(~OCCUPIED).sum()}")
for name, (path, info) in searches.items():
    print(f"{name:34s} expanded {len(info['expanded']):6d} cells,  path cost {info['cost'] * CELL:.3f} rad")
"""))

CELLS.append(code(r"""
def expansion_clip(names, per_frame=scaled(350, 1400)):
    '''Frames of a clip: the cells each search has expanded so far, the same number of expansions per frame (more
    per frame, so fewer frames, in fast mode).'''
    fig, axes = plt.subplots(1, len(names), figsize=(6.4, 3.5), dpi=75)
    images, ranks = [], []
    for ax, name in zip(axes, names):
        expanded = np.array(searches[name][1]["expanded"])
        rank = np.full((GRID_N, GRID_N), np.inf)
        rank[expanded[:, 0], expanded[:, 1]] = np.arange(len(expanded))       # when each cell was expanded
        images.append(draw_cspace(ax, name.split(" (")[0])); ranks.append(rank)
        ax.plot(*Q_START, "o", color=BLUE); ax.plot(*Q_GOAL, "o", color=GREEN)
    plt.tight_layout()
    flood = 0.6 * np.ones(3) + 0.4 * np.array(to_rgb(BLUE))                    # light blue: an expanded cell
    frames, total = [], max(int(np.isfinite(r).sum()) for r in ranks)
    for m in range(0, total + per_frame, per_frame):
        for ax, im, rank, name in zip(axes, images, ranks, names):
            picture = CSPACE_RGB.copy()
            picture[rank < m] = flood
            im.set_data(picture.transpose(1, 0, 2))
            if m >= np.isfinite(rank).sum() and not ax.lines[2:]:              # this search is done: draw its path once
                ax.plot(*to_q(searches[name][0]).T, color=INK, lw=2)
        frames.append(fig_to_frame(fig))
    plt.close(fig)
    return frames + [frames[-1]] * 20

show_video(expansion_clip(["Dijkstra (weight 0)", "A* (weight 1)"]), fps=20, width=480)
"""))

CELLS.append(md(r"""
**What to notice**

* Dijkstra's flood spreads evenly around the start until it swallows the goal: by then it has expanded
  nearly every free cell of the map (compare its count with the number of free cells printed above). A\* is
  pulled towards the goal and leaves most of the map untouched.
* Both paths have the **same cost**. The heuristic changed the order of the work, not the answer. That is the
  guarantee an admissible heuristic buys. They are not the same path, though: on a grid many routes tie for the
  shortest, so equal cost does not mean the same cells, and which of the tied routes a search returns depends
  on the order in which it expanded the cells.
* Doubling the heuristic makes it overestimate. The search becomes greedier and expands far fewer cells again,
  and the printed cost is now slightly higher: the guarantee is gone. This trade (a little optimality for a lot
  of speed) is used on purpose in practice, under the name weighted A\*.
* The path hugs the stripes, clearing them by a single cell. A shortest path always grazes the obstacles. Keep
  that in mind for 10.7, where a real controller has to follow it.

Now hand the path back to the arm. Each cell of the path is a configuration, so the path is a list of postures.
"""))

CELLS.append(code(r"""
astar_path = to_q(searches["A* (weight 1)"][0])            # the cells of the path, as joint angles
print("every posture on the path is free:", not any(arm_collides(q, LENGTHS, OBSTACLES) for q in astar_path))
show_video(replay(astar_path, "the A* path"), fps=15, width=480)
"""))

CELLS.append(code(r"""
path, info = astar(OCCUPIED, start_cell, goal_cell, wrap=True)
print(f"with the edges glued together: expanded {len(info['expanded'])} cells, path cost {info['cost'] * CELL:.3f} rad")
print("first and last cells:", path[0], path[-1], f" cells whose q1 index is 0 or {GRID_N - 1}:",
      sum(c[0] in (0, GRID_N - 1) for c in path))
"""))

CELLS.append(md(r"""
The arm in the clip goes the long way round. It first bends its elbow the other way, so that link 2 slips past
*below* the orange disc and then the purple one, and only then straightens towards the goal: in the map, the
path dives under the lower ends of both stripes. The last cell shows what the box hides. With `wrap=True` the
search may step off the left edge of the map and come back on the right, and it finds a much shorter path that
way: link 1 turns *clockwise* from the start, through the negative x axis ($q_1 = \pm\pi$), and reaches the
goal from the side where no stripe is in the way. Whether that motion is allowed depends on the robot. A joint with a cable running through it cannot keep
turning. From here on the box is treated as having walls, as if both joints had limits at $\pm\pi$.
Note what
that rules out: Part 1's only free route was of exactly this kind, through $\pm\pi$, because its wall cut the
box in two, so in a box with walls Part 1's problem has no solution at all. A planner therefore has to be told
each joint's real limits: walls where the joint has end stops, the wrap-around where it can turn freely.
"""))

CELLS += quiz_cells("10.2",
    "A grid allows the same eight moves as above (straight steps cost 1, diagonal steps cost √2). Someone runs A* "
    "with the Manhattan distance |di| + |dj| as the heuristic. What can happen?",
    ["It can return a path longer than the shortest, as on diagonal moves the estimate exceeds the true cost",
     "Nothing changes in the result; it only expands more cells than the octile distance would, like Dijkstra",
     "It can fail to find a path that exists, as cells with a large estimate never leave the queue",
     "It returns the shortest path that uses no diagonal steps, since that is what the estimate measures"], "A",
    "With diagonal moves, a cell at (3, 3) is 3√2 ≈ 4.24 away, but the Manhattan distance says 6: the heuristic "
    "overestimates, so it is not admissible, and A* may commit to a path before a cheaper one has been "
    "considered. It behaves like the weight-2 search above: usually fewer expansions, sometimes a worse path. "
    "'Same result, more expansions' describes a heuristic that underestimates too much (in the limit h = 0, "
    "Dijkstra). A* with any finite heuristic still empties the queue eventually, so it finds a path if one "
    "exists. And the heuristic only orders the queue; it does not restrict which moves the path may use. On a "
    "four-move grid, where the Manhattan distance is the true empty-grid cost, it would be the right choice.")

# ------------------------------------------------------------------------------------------------------ 10.3
CELLS.append(md(r"""
## 10.3 Why grids die

A\* on a grid is complete (if a path exists at this resolution, it is found) and optimal (on the grid). For a
robot with two joints there is little reason to use anything else. The trouble is in the first step, the one
this section took for granted: *building the map*. The grid has $n^d$ cells for $d$ joints at $n$ cells per
joint, and every cell needs a collision check before the search can start.
"""))

CELLS.append(code(r"""
q_test = np.random.default_rng(0).uniform(-np.pi, np.pi, (2000, 2))
t0 = time.perf_counter()
for q in q_test:
    arm_collides(q, LENGTHS, OBSTACLES)
per_check = (time.perf_counter() - t0) / len(q_test)        # seconds per collision check on this machine

def human(seconds):
    for unit, size in [("years", 3.156e7), ("days", 86400), ("hours", 3600), ("minutes", 60)]:
        if seconds >= size:
            return f"{seconds / size:,.0f} {unit}"
    return f"{seconds:.1f} seconds"

UNITS = {"kB": 1e3, "MB": 1e6, "GB": 1e9, "TB": 1e12}
print(f"one collision check takes about {1e6 * per_check:.0f} microseconds here;  {GRID_N} cells per joint (3°)\n")
print(f"{'joints':>6} {'cells':>12} {'memory at 1 bit per cell':>26} {'time to check every cell':>28}")
for joints in [2, 3, 6, 7]:
    cells = float(GRID_N) ** joints
    size = cells / 8                                        # bytes
    unit = next(u for u in ["TB", "GB", "MB", "kB"] if size >= UNITS[u] or u == "kB")
    print(f"{joints:>6} {cells:>12.1e} {f'{size / UNITS[unit]:,.0f} {unit}':>26} {human(cells * per_check):>28}")
"""))

CELLS.append(md(r"""
**What to notice.** Two joints: a couple of kilobytes and a moment's work. Three joints: still fine. Six joints,
an ordinary industrial arm: hundreds of gigabytes, and years of collision checking before the search can even
start. The seven-joint Panda multiplies both by another 120. A coarser grid does not rescue it: at 10° per cell the seven-joint map still has
$36^7 \approx 8 \times 10^{10}$ cells, and a 10° step of a shoulder joint moves the hand by many centimetres.
This is the same curse of dimensionality that rules out tabular methods in reinforcement learning, and the way
out is the same too: **stop enumerating the space and sample it.**

The planners in the rest of this Part never build a map. They see the world through one function,
`is_free(q)`, which answers for a single configuration, and they call it only where they need to.
"""))

# ------------------------------------------------------------------------------------------------------ 10.4
CELLS.append(md(r"""
## 10.4 Sampling a roadmap: PRM

The first sampling planner keeps the idea of a graph and drops the grid. A **probabilistic roadmap** (PRM)
is built in two steps:

1. **Sample.** Draw configurations at random and keep the free ones. These are the nodes.
2. **Connect.** Join each node to its $k$ nearest neighbours, keeping an edge only if the straight segment
   between the two configurations is free.

The result is a network of roads through free space. To answer a query, join the start and the goal to their
nearest nodes and run Dijkstra's algorithm on the roadmap.

"The segment is free" hides the one approximation every sampling planner makes. A segment contains infinitely
many configurations, so `edge_free` checks a finite number of them, at most `step` apart, and trusts the gaps.
An obstacle thinner than the gap could be missed.

Planners call `is_free` tens of thousands of times, and NumPy is slow on arrays of two numbers. So the next
cell rewrites `arm_collides` for this arm in plain floats (the same closest-point test, line for line),
counts its calls, and checks that it agrees with the original. The optional `margin` treats every disc as that
much larger; it is used in 10.7.
"""))

CELLS.append(code(r"""
DISCS = OBSTACLES.tolist()

def is_free(q, margin=0.0):
    '''True if the two-link arm at q stays more than `margin` clear of every disc: arm_collides, in plain floats.'''
    is_free.calls += 1
    x1, y1 = LENGTHS[0] * math.cos(q[0]), LENGTHS[0] * math.sin(q[0])                             # the elbow
    x2, y2 = x1 + LENGTHS[1] * math.cos(q[0] + q[1]), y1 + LENGTHS[1] * math.sin(q[0] + q[1])     # the tip
    for ax_, ay_, bx_, by_ in ((0.0, 0.0, x1, y1), (x1, y1, x2, y2)):                             # link 1, link 2
        dx, dy = bx_ - ax_, by_ - ay_
        for cx, cy, r in DISCS:
            s = min(1.0, max(0.0, ((cx - ax_) * dx + (cy - ay_) * dy) / (dx * dx + dy * dy)))     # closest point on the link
            if math.hypot(cx - ax_ - s * dx, cy - ay_ - s * dy) < r + margin:
                return False
    return True

is_free.calls = 0

def sample(rng):
    '''A configuration drawn uniformly from the box [-pi, pi) x [-pi, pi).'''
    return rng.uniform(-np.pi, np.pi, 2)

print("is_free agrees with arm_collides on 2000 random configurations:",
      all(is_free(q) == (not arm_collides(q, LENGTHS, OBSTACLES)) for q in q_test))
t0 = time.perf_counter()
for q in q_test:
    is_free(q)
print(f"and takes {1e6 * (time.perf_counter() - t0) / len(q_test):.0f} microseconds per call instead of {1e6 * per_check:.0f}")
"""))

CELLS.append(src("planning", "edge_free", "path_length", "prm", "prm_query"))

CELLS.append(code(r"""
from matplotlib.collections import LineCollection

def draw_edges(ax, segments, color=MUTED, lw=0.6, **style):
    '''Many line segments at once (a roadmap's edges or a tree's branches); returns the collection.'''
    return ax.add_collection(LineCollection(segments, colors=color, linewidths=lw, **style))

is_free.calls = 0
prm_nodes, prm_edges = prm(sample, is_free, n_nodes=200, k=8, rng=np.random.default_rng(0))
checks_build = is_free.calls
prm_path, info = prm_query(prm_nodes, prm_edges, Q_START, Q_GOAL, is_free)
checks_query = is_free.calls - checks_build
print(f"roadmap: {len(prm_nodes)} nodes, {len(prm_edges)} edges, built with {checks_build} collision checks "
      f"(the grid needed {GRID_N * GRID_N})")
print(f"query:   {checks_query} more checks, a path of {len(prm_path)} waypoints, length {info['cost']:.2f} rad "
      f"(the A* path: {searches['A* (weight 1)'][1]['cost'] * CELL:.2f} rad)")

other_start, other_goal = np.array([-2.5, -2.0]), np.array([1.0, 2.5])
is_free.calls = 0
other_path, other_info = prm_query(prm_nodes, prm_edges, other_start, other_goal, is_free)
print(f"a second query on the same roadmap: {is_free.calls} checks, length {other_info['cost']:.2f} rad")

fig, ax = plt.subplots(figsize=(5.4, 5.4))
draw_cspace(ax, "A probabilistic roadmap, and two queries answered on it")
draw_edges(ax, [prm_nodes[[i, j]] for i, j in prm_edges])
ax.plot(*prm_nodes.T, ".", color=INK2, ms=3)
ax.plot(*prm_path.T, color=BLUE, lw=2.5, label="start to goal")
ax.plot(*other_path.T, color=PALETTE[4], lw=2.5, label="a second query")
ax.plot(*Q_START, "o", color=BLUE, ms=9); ax.plot(*Q_GOAL, "o", color=GREEN, ms=9)
ax.legend(loc="lower left"); plt.show()
"""))

CELLS.append(md(r"""
**What to notice**

* No edge crosses a stripe, although the planner never saw the stripes: the picture behind the roadmap is drawn
  from the grid of 10.1 only so that *you* can check the result. All the planner had was `is_free`.
* Building the roadmap took about as many collision checks as the grid did here, because in two dimensions a
  grid is cheap. The difference is how the cost grows: the grid's count is fixed by the dimension ($n^d$), the
  roadmap's by the number of nodes and edges you ask for.
* The roadmap is paid for once. The second query cost a few hundred checks, to join its two ends to the roads. That is PRM's use case: a fixed
  workcell and many queries.
* The paths are jagged and longer than the grid's optimum: they follow roads that were laid down at random.
  Every sampling planner has this flaw, and 10.7 repairs it.

A roadmap covers the whole space, including regions no query will ever visit. When there is *one* query and
the scene may change before the next, it is cheaper to explore outwards from the start, and only as far as
needed.
"""))

# ------------------------------------------------------------------------------------------------------ 10.5
CELLS.append(md(r"""
## 10.5 Growing a tree: RRT and RRT-Connect

A **rapidly-exploring random tree** (RRT) grows a tree of free configurations rooted at the start. One
iteration:

1. Draw a random configuration $q_\text{rand}$ (it does not have to be free, or reachable).
2. Find the tree node nearest to it, $q_\text{near}$.
3. **Steer**: take one step of limited length from $q_\text{near}$ towards $q_\text{rand}$, giving $q_\text{new}$.
4. If the segment from $q_\text{near}$ to $q_\text{new}$ is free, add $q_\text{new}$ to the tree with
   $q_\text{near}$ as its parent.

Stop when a new node lands within one step of the goal and can be joined to it. The path is read off by
walking from the goal back along the parents.

The random configuration is never added to the tree. It only chooses *which node grows, and in which
direction*. That is the whole trick, and the reason is geometric. A node gets chosen when the sample falls
closer to it than to any other node, so the chance that a node grows is proportional to the size of the region
of space it is nearest to (its *Voronoi region*). Nodes on the edge of the tree, facing unexplored space, own
huge regions; nodes in the crowded interior own slivers. The tree is therefore pulled outwards, into whatever
is still empty, without anyone telling it where the empty space is.

Step 3 is the second exercise.
"""))

CELLS += exercise_cells("10.2",
    r"""
### Exercise 10.2 · Steer

Implement `steer(q_from, q_to, step_size)`: the configuration reached by moving from `q_from` straight towards
`q_to`, by at most `step_size` (a distance in joint space, in radians). If `q_to` is closer than `step_size`,
arrive at `q_to` exactly: a planner that overshoots its target can never connect to a goal.

Both configurations are NumPy arrays of the same length (2 for the planar arm, 7 for the Panda). Return a new
array.
""",
    r"""
def steer(q_from, q_to, step_size):
    # YOUR CODE HERE
    raise NotImplementedError
""",
    r"""
def _tests(fn):
    a, b = np.array([0.0, 0.0]), np.array([3.0, 4.0])                    # 5 apart
    a_before, b_before = a.copy(), b.copy()
    got = fn(a, b, 2.0)
    assert got is not None, "return the new configuration"
    got = np.asarray(got, dtype=float)
    assert got.shape == (2,), f"return an array like q_from (shape (2,)), got shape {got.shape}"
    assert np.array_equal(a, a_before) and np.array_equal(b, b_before), "the inputs were modified; return a new array"
    assert not np.allclose(got, b), "the target is 5 away and step_size is 2: stop after a step of length 2"
    assert not np.allclose(got, [2.0, 2.0]), (
        "limit the length of the step as a whole, not each joint separately: "
        "the step must point straight at q_to")
    assert not np.allclose(got, [6.0, 8.0]), (
        "step_size is a distance, not a multiple of (q_to - q_from): divide the direction by its length first")
    assert np.isclose(np.linalg.norm(got - a), 2.0), f"the step should have length step_size = 2, got {np.linalg.norm(got - a):.3f}"
    assert np.allclose(got, [1.2, 1.6]), f"expected [1.2, 1.6] (two fifths of the way), got {np.round(got, 3)}"
    near = fn(a, np.array([0.3, 0.4]), 1.0)                              # only 0.5 away
    assert not np.allclose(near, [0.6, 0.8]), (
        "q_to is closer than step_size, but the step went past it: when the target is within reach, return it")
    assert np.allclose(near, [0.3, 0.4]), f"a target within step_size must be reached exactly, got {np.round(near, 3)}"
    same = np.asarray(fn(b, b.copy(), 1.0), dtype=float)
    assert np.all(np.isfinite(same)), "q_from == q_to gave NaN: do not divide by a distance of zero"
    assert np.allclose(same, b), "when q_from == q_to the result is that same configuration"
    assert np.allclose(fn(np.array([1.0, 1.0]), np.array([1.0, -2.0]), 2.0), [1.0, -1.0]), (
        "start from q_from, not from the origin: expected [1, -1] for a step of 2 from [1, 1] towards [1, -2]")
    c, d = np.arange(7.0), np.arange(7.0) + 2.0                          # 7 joints, 2 * sqrt(7) apart
    far = np.asarray(fn(c, d, 0.5), dtype=float)
    assert far.shape == (7,) and np.isclose(np.linalg.norm(far - c), 0.5), "it must work for any number of joints"
""",
    r"""
def steer(q_from, q_to, step_size):
    q_from, q_to = np.asarray(q_from, dtype=float), np.asarray(q_to, dtype=float)
    distance = np.linalg.norm(q_to - q_from)
    if distance <= step_size:                       # within reach (this also covers distance == 0)
        return q_to.copy()
    return q_from + step_size * (q_to - q_from) / distance
""", "steer")

CELLS.append(md(r"""
`rrt` below has your `steer` on its line marked "steer". It adds one practical detail, the **goal bias**: with
a small probability the "random" configuration is the goal itself, which pulls the tree towards the goal when
nothing is in the way.

**RRT-Connect** is the variant most arms run. It grows two trees, one from the start and one from the goal.
In each iteration one tree takes an ordinary RRT step; then the *other* tree tries to reach the new node,
taking step after step straight towards it until it arrives or hits something. Then the two swap roles. When
a reach succeeds, the trees have met and the path runs root to root.
"""))

CELLS.append(src("planning", "rrt", "rrt_connect"))

CELLS.append(code(r"""
STEP = 0.3                                                 # the longest step a tree takes (rad)
rrt_path, rrt_info = rrt(Q_START, Q_GOAL, sample, is_free, STEP, 5000, np.random.default_rng(0))
con_path, con_info = rrt_connect(Q_START, Q_GOAL, sample, is_free, STEP, 5000, np.random.default_rng(0))
print(f"RRT:         {rrt_info['iters']:4d} iterations, {len(rrt_info['nodes']):4d} nodes, path length {path_length(rrt_path):.2f} rad")
print(f"RRT-Connect: {con_info['iters']:4d} iterations, {sum(len(t['nodes']) for t in con_info['trees']):4d} nodes, "
      f"path length {path_length(con_path):.2f} rad")

def branches(tree):
    '''A tree's edges as segments, in the order its nodes were added (node 0 is the root and has none).'''
    return [tree["nodes"][[k, tree["parent"][k]]] for k in range(1, len(tree["nodes"]))]

def growth_clip(connect_per_frame=scaled(2, 8), rrt_per_frame=scaled(20, 80)):
    '''Frames of a clip: both planners' trees, gaining the same number of nodes per frame: `connect_per_frame` per
    frame until RRT-Connect is done, so that its two trees can be seen taking turns, then `rrt_per_frame` per frame
    for the RRT (four times as many per frame in fast mode).'''
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 3.5), dpi=75)
    draw_cspace(axes[0], "RRT"); draw_cspace(axes[1], "RRT-Connect")
    start_tree, goal_tree = (branches(t) for t in con_info["trees"])
    m = min(len(start_tree), len(goal_tree))               # show the two trees taking turns, then the rest of the larger
    both = [seg for pair in zip(start_tree, goal_tree) for seg in pair] + start_tree[m:] + goal_tree[m:]
    colours = [BLUE, GREEN] * m + [BLUE] * (len(start_tree) - m) + [GREEN] * (len(goal_tree) - m)
    plans = [(branches(rrt_info), [BLUE] * len(rrt_info["nodes"]), rrt_path), (both, colours, con_path)]
    drawn = [draw_edges(ax, [], lw=0.9) for ax in axes]
    for ax in axes:
        ax.plot(*Q_START, "o", color=BLUE); ax.plot(*Q_GOAL, "o", color=GREEN)
    plt.tight_layout()
    frames = []
    switch = len(both) + connect_per_frame                 # by this many branches RRT-Connect is done: speed up
    for m in [*range(0, switch, connect_per_frame), *range(switch, len(plans[0][0]) + rrt_per_frame, rrt_per_frame)]:
        for ax, lines, (segments, colour, path) in zip(axes, drawn, plans):
            lines.set_segments(segments[:m]); lines.set_color(colour[:m])
            if m >= len(segments) and len(ax.lines) == 2:                        # this planner is done: draw its path once
                ax.plot(*path.T, color=INK, lw=2)
        frames.append(fig_to_frame(fig))
    plt.close(fig)
    return frames + [frames[-1]] * 20

show_video(growth_clip(), fps=20, width=480)
"""))

CELLS.append(md(r"""
On the left, one tree spreads from the start until it has filled most of the box; only then does a branch get
round the second stripe and reach the goal, which sits in a pocket behind it. On the right, the blue tree grows
from the start and the green tree from the goal, taking turns, and they are done while the single tree is still
young. (Both sides gain the same number of branches per frame. The clip runs slowly until the two trees meet,
then ten times faster.) One run proves little about a randomised algorithm, so repeat both over twenty random seeds.
"""))

CELLS.append(code(r"""
SEEDS = scaled(20, 3)
is_free.calls = 0
rrt_runs = [rrt(Q_START, Q_GOAL, sample, is_free, STEP, 5000, np.random.default_rng(seed)) for seed in range(SEEDS)]
rrt_checks = is_free.calls / SEEDS
"""))

CELLS.append(code(r"""
is_free.calls = 0
con_runs = [rrt_connect(Q_START, Q_GOAL, sample, is_free, STEP, 5000, np.random.default_rng(seed)) for seed in range(SEEDS)]
con_checks = is_free.calls / SEEDS

fig, ax = plt.subplots(figsize=(8, 3.2))
for row, (name, runs) in enumerate([("RRT-Connect", con_runs), ("RRT", rrt_runs)]):
    iters = np.array([info["iters"] for _, info in runs])
    ax.plot(iters, np.full(len(iters), row), "o", color=PALETTE[row], alpha=0.6)
    ax.plot(np.median(iters), row, "|", color=INK, ms=26, mew=2.5)
ax.set_yticks([0, 1]); ax.set_yticklabels(["RRT-Connect", "RRT"]); ax.set_ylim(-0.6, 1.6)
finish(ax, f"Iterations until a path is found, {SEEDS} seeds each (bar: the median)", "iterations")
plt.show()

print(f"{'':12s} solved   iterations: median   fewest   most   collision checks per run   mean path length (rad)")
for name, runs, checks in [("RRT", rrt_runs, rrt_checks), ("RRT-Connect", con_runs, con_checks)]:
    iters = [info["iters"] for _, info in runs]
    lengths = [path_length(path) for path, _ in runs]
    solved = f"{sum(path is not None for path, _ in runs)}/{SEEDS}"
    print(f"{name:12s} {solved:>6s} {np.median(iters):20.0f} {min(iters):8d} {max(iters):6d} {checks:26.0f}"
          f" {np.mean(lengths):24.2f}")
"""))

CELLS.append(md(r"""
**What to notice**

* Both planners solve the problem on every seed, but the numbers of iterations are spread widely: the slowest
  RRT run takes several times as long as the fastest. A sampling planner has a *distribution* of running times,
  and it is only **probabilistically complete**: if a path exists, the chance of having found it tends to one as
  the iterations grow, with no promise for any fixed budget. If no path exists, it cannot tell you so; it runs
  out of iterations (the planners here then return `None` and say why in `info["reason"]`).
* RRT-Connect needs several times fewer iterations and collision checks than RRT on this problem (compare the
  two rows of the table). The goal sits in a pocket behind a stripe: hard to find from outside, easy to leave from
  inside. A second tree rooted at the goal needs only a few branches to leave the pocket (the green ones in the
  clip), and the greedy "reach" covers open space in long strides.
* Neither path is short. Compare the mean lengths with the A\* path of 10.2: the trees found *a* way, with
  detours frozen in from the random order in which they happened to grow.
"""))

CELLS += quiz_cells("10.3",
    "An RRT has 50 nodes: 49 crowded into one corner of a large empty square, and one that an early lucky step "
    "left alone near the centre. The next sample is drawn uniformly from the square. Which node will most "
    "probably be the one that grows?",
    ["The lone node: most of the square is nearer to it than to any other node",
     "One of the 49: a node is picked uniformly at random, so the crowd wins by weight of numbers",
     "The node nearest the goal: every iteration extends the branch that has come closest to it so far",
     "The newest node: the tree keeps extending its latest branch until that branch is blocked"], "A",
    "RRT does not pick a node; it picks a point of space and extends whichever node is nearest to that point. "
    "The lone node is the nearest node for most of the square (its Voronoi region is most of the square), so "
    "it is chosen with about that probability, and the tree grows where it is sparse. Picking a node uniformly "
    "at random is the naive random tree, and it does what the option says: it thickens the crowd and hardly "
    "explores. Extending the node nearest the goal is what happens only on the few iterations where the goal "
    "bias fires. Extending the newest node is depth-first search, which has no pull towards empty space.", shuffle=2)

# ------------------------------------------------------------------------------------------------------ 10.6
CELLS.append(md(r"""
## 10.6 RRT\*: rewiring towards the optimum

An RRT's path is poor for a structural reason: once a node has a parent, it keeps it for ever, even when the
tree later grows a much better way to reach that node. More iterations add branches; they never repair old
ones. **RRT\*** adds two steps to each iteration, both local to a ball of some radius around the new node:

* **Choose the best parent.** Do not simply attach $q_\text{new}$ to the nearest node. Among all tree nodes
  within the radius, attach it to the one that gives the cheapest route *from the start* (the neighbour's cost
  plus the length of the connecting segment), provided that segment is free.
* **Rewire.** Then ask each neighbour the reverse question: would *you* be reached more cheaply through
  $q_\text{new}$? If so, and the segment is free, the neighbour drops its parent and adopts $q_\text{new}$.

Every node stores its cost from the start, so both questions are a comparison of two numbers. And RRT\* does
not stop at the first path: every further sample is a chance to shorten routes all over the tree.
"""))

CELLS.append(src("planning", "rrt_star"))

CELLS.append(code(r"""
ITERS = scaled(2000, 1100)
is_free.calls = 0
star_path, star_info = rrt_star(Q_START, Q_GOAL, sample, is_free, STEP, ITERS, np.random.default_rng(0), radius=0.8)
star_checks = is_free.calls / ITERS
is_free.calls = 0
rrt(Q_START, Q_GOAL, sample, is_free, STEP, 5000, np.random.default_rng(0))       # the run of 10.5 again, to count its checks
rrt_checks_each = is_free.calls / rrt_info["iters"]
best = np.array(star_info["best_cost"])                    # length of the best path after each iteration (inf before the first)
first = int(np.argmax(np.isfinite(best)))
print(f"RRT  (seed 0): first path at iteration {rrt_info['iters']}, length {path_length(rrt_path):.2f} rad, and it stops there")
print(f"RRT* (seed 0): first path at iteration {first + 1}, length {best[first]:.2f} rad; "
      f"after {ITERS} iterations {best[-1]:.2f} rad")
print(f"the A* path on the 3° grid, for comparison: {searches['A* (weight 1)'][1]['cost'] * CELL:.2f} rad")
print(f"collision checks per iteration: RRT {rrt_checks_each:.1f}, RRT* {star_checks:.1f}")

fig, axes = plt.subplots(1, 2, figsize=(10.5, 5))
for ax, tree, path, name in [(axes[0], rrt_info, rrt_path, f"RRT: {len(rrt_info['nodes'])} nodes"),
                             (axes[1], star_info, star_path, f"RRT*: {len(star_info['nodes'])} nodes")]:
    draw_cspace(ax, name)
    draw_edges(ax, branches(tree), color=INK2)
    ax.plot(*path.T, color=BLUE, lw=2.5)
    ax.plot(*Q_START, "o", color=BLUE, ms=9); ax.plot(*Q_GOAL, "o", color=GREEN, ms=9)
plt.tight_layout(); plt.show()
"""))

CELLS.append(code(r"""
fig, ax = plt.subplots(figsize=(8, 3.4))
ax.plot(np.arange(1, ITERS + 1), best, label="RRT*: best path so far")
ax.axhline(path_length(rrt_path), color=PALETTE[1], ls="--", label="RRT: its one path")
ax.axhline(searches["A* (weight 1)"][1]["cost"] * CELL, color=MUTED, ls=":", label="A* on the 3° grid")
ax.set_xlim(0, ITERS)
finish(ax, "RRT* keeps shortening its path", "iteration", "path length (rad)")
plt.show()
"""))

CELLS.append(md(r"""
**What to notice**

* The two trees were grown from the same random numbers, and both found their first path at the same
  iteration (the first two printed lines). They differ in their *edges*. The RRT is a tangle of short random branches. The RRT\* tree is a
  fan of nearly straight lines out of the start, bending only where it has to pass the end of a stripe: each
  node is connected by the cheapest route found so far.
* RRT\*'s *first* path is already much shorter than the RRT's, thanks to the choice of parent, and the curve
  then steps down as later samples rewire the route. It ends a few percent above the grid's optimum. Given more
  iterations it passes below it (try 3000), because the tree's edges may point in any direction while grid
  steps are limited to eight.
* This is **asymptotic optimality**: the path length tends to the optimum as the iterations go to infinity.
  It is a statement about a limit. The curve flattens, and the last few percent are slow.
* The price is in the loop you just read: for every sample, a search for neighbours within the radius and an
  extra collision-checked segment for each candidate parent and each rewiring. The last printed line counts
  it: RRT\* spends several times as many collision checks per iteration as RRT, on top of the neighbour search.
"""))

CELLS += quiz_cells("10.4",
    "A planner must be chosen for a robot that re-plans whenever a person steps into its workcell, and has "
    "50 milliseconds to do it. Someone proposes RRT* because 'it is the optimal one'. What is the "
    "strongest objection?",
    ["Its optimality is a limit; in a small budget it costs more per sample and gains little",
     "RRT* is not probabilistically complete: rewiring can disconnect the goal and leave no path",
     "RRT* needs a grid over the configuration space for its neighbour search, too big for seven joints",
     "RRT* only works for a nearby goal, because its rewiring radius limits how far the tree reaches"], "A",
    "RRT* trades computation for path quality: each sample pays for a neighbour search and extra edge checks, "
    "and the promise of optimality only says where the path length is heading as time goes to infinity. With "
    "50 ms, the budget goes to finding any path quickly (RRT-Connect) and tidying it afterwards (10.7). "
    "Rewiring never disconnects anything: a node changes parent only when the new edge is free and cheaper, so "
    "RRT* keeps RRT's probabilistic completeness. Its neighbour search is over the tree's nodes, not over a "
    "grid. And the radius limits which nodes are reconsidered, not how far the tree spreads.", shuffle=3)

# ------------------------------------------------------------------------------------------------------ 10.7
CELLS.append(md(r"""
## 10.7 From path to motion

A planner's output is a list of configurations. Three things stand between that list and a moving robot.

**1. The path is needlessly long.** The cheap repair is **shortcutting**: pick two waypoints at random; if the
straight segment between them is free, throw away everything in between. Repeat. By the triangle inequality the
path can only get shorter. This is why RRT-Connect followed by shortcutting, not RRT\*, is the everyday
choice: finding *a* path fast and then straightening it usually beats searching for a good path directly.

**2. The path grazes obstacles.** A shortest path touches the obstacles it goes round, and no controller tracks
perfectly. So plan with a **margin**: treat every obstacle as a few centimetres larger than it is. The cell
below plans with `is_free(q, margin=0.05)`.

**3. The path has no clock.** A controller needs a reference $q_\text{des}(t)$, with velocities a motor can
deliver. **Time parametrisation** assigns the clock. The simplest scheme is a trapezoid in speed: writing $s$
for the distance travelled along the path (in radians of joint space), accelerate at $a_\max$ until the speed
$\dot s$ reaches $v_\max$, cruise, and brake at $a_\max$ so as to stop exactly at the end. Position along the
path is the integral of that speed, and the joint velocity is the speed times the direction of the current
segment.
"""))

CELLS.append(src("planning", "shortcut", "time_parametrize"))

CELLS.append(code(r"""
MARGIN = 0.05                                              # plan as if every disc were 5 cm larger (m)

def is_safe(q):
    return is_free(q, margin=MARGIN)

raw_path, _ = rrt_connect(Q_START, Q_GOAL, sample, is_safe, STEP, 5000, np.random.default_rng(0))
short_path = shortcut(raw_path, is_safe, iters=200, rng=np.random.default_rng(0))
print(f"RRT-Connect:    {len(raw_path):2d} waypoints, length {path_length(raw_path):.2f} rad")
print(f"after shortcut: {len(short_path):2d} waypoints, length {path_length(short_path):.2f} rad")

CONTROL_DT = 0.001                                         # the controller's time step (s)
t_ref, q_ref, qd_ref = time_parametrize(short_path, v_max=1.5, a_max=3.0, dt=CONTROL_DT)
print(f"timed: {t_ref[-1]:.2f} s at up to 1.5 rad/s along the path")
speed = np.linalg.norm(qd_ref, axis=1)                     # the speed along the path (rad/s)
accel = np.abs(np.diff(speed)) / CONTROL_DT                 # how fast that speed changes (rad/s²)
print(f"speed along the path: peak {speed.max():.3f} rad/s, within v_max = 1.5: {speed.max() <= 1.5 + 1e-9}")
print(f"each joint's speed: peak {abs(qd_ref).max():.3f} rad/s, within 1.5: {abs(qd_ref).max() <= 1.5 + 1e-9}")
print(f"acceleration along the path: peak {accel.max():.3f} rad/s², within a_max = 3.0: {accel.max() <= 3.0 + 1e-6}")

fig, (left, right) = plt.subplots(1, 2, figsize=(10.5, 4.2))
draw_cspace(left, "Before and after shortcutting")
left.plot(*raw_path.T, "-o", color=MUTED, ms=3, label="RRT-Connect")
left.plot(*short_path.T, "-o", color=BLUE, lw=2.5, label="after shortcut")
left.legend(loc="lower left")
right.plot(t_ref, np.linalg.norm(qd_ref, axis=1), color=INK, label="speed along the path")
right.plot(t_ref, qd_ref[:, 0], label="joint 1 velocity"); right.plot(t_ref, qd_ref[:, 1], label="joint 2 velocity")
finish(right, "The timed path: a trapezoid in speed", "time (s)", "rad/s")
plt.tight_layout(); plt.show()
"""))

CELLS.append(md(r"""
**What to notice.** Shortcutting removed most of the waypoints and some of the length; what is left is three
straight segments. It is not the shortest path, since a shortcut can only join waypoints the tree happened to
have, but it is simple. The black speed profile is the trapezoid, and the first and last of the lines printed
under the timing check it: the speed along the path never exceeds $v_\max$, and it never changes faster than $a_\max$.
The joint velocities are that speed split between the joints according to the direction of the segment, so
they **jump** at each waypoint, where the direction changes while the speed stays the same. A jump in velocity
is an infinite acceleration, which no motor can produce. The controller will show what that costs.

**Tracking it.** The plant is the two-link arm of Part 5 in MuJoCo (a vertical plane, with gravity along $-y$),
and the controller is Part 6's computed torque: cancel the arm's dynamics with the model, then apply PD gains to
the error. The reference is $q_\text{des}(t)$ and $\dot q_\text{des}(t)$ from the timed path, with the
feed-forward acceleration left at zero.
"""))

CELLS.append(code(r"""
from r101.control import computed_torque
from r101.dynamics import Arm2Params, arm2_mass_matrix, arm2_coriolis, arm2_gravity

params = Arm2Params(l1=LENGTHS[0], l2=LENGTHS[1], lc2=LENGTHS[1] / 2, I2=LENGTHS[1]**2 / 12)   # link 2: a 0.8 m rod
arm_model, arm_data = load_arm2(params)
assert np.isclose(arm_model.opt.timestep, CONTROL_DT)
arm_data.qpos[:] = Q_START
q_log, tau_log = [], []
for k in range(len(t_ref) + 500):                          # the timed path, then half a second holding the goal
    i = min(k, len(t_ref) - 1)
    mujoco.mj_step1(arm_model, arm_data)                   # positions and velocities are current; no torque applied yet
    q, qd = arm_data.qpos.copy(), arm_data.qvel.copy()
    M = arm2_mass_matrix(q, params)
    bias = arm2_coriolis(q, qd, params) + arm2_gravity(q, params)
    tau = computed_torque(q, qd, q_ref[i], qd_ref[i], np.zeros(2), kp=100.0, kd=20.0, M=M, bias=bias)
    arm_data.ctrl[:] = tau
    mujoco.mj_step2(arm_model, arm_data)                   # apply the torque and integrate one time step
    q_log.append(q); tau_log.append(tau)
q_log, tau_log = np.array(q_log), np.array(tau_log)

def clearance(q):
    '''Distance (m) from the arm at q to the nearest disc; negative if it overlaps one.'''
    points, gaps = fk_planar(q, LENGTHS), []
    for a, b in zip(points[:-1], points[1:]):
        s = np.clip((OBSTACLES[:, :2] - a) @ (b - a) / ((b - a) @ (b - a)), 0.0, 1.0)
        gaps.append(np.linalg.norm(OBSTACLES[:, :2] - (a + s[:, None] * (b - a)), axis=1) - OBSTACLES[:, 2])
    return float(np.min(gaps))

error = np.linalg.norm(q_log[:len(t_ref)] - q_ref, axis=1)
corner_times = [t_ref[np.argmin(np.linalg.norm(q_ref - w, axis=1))] for w in short_path[1:-1]]
print(f"largest tracking error: {error.max():.3f} rad, at t = {t_ref[error.argmax()]:.2f} s "
      f"(the path's corners are passed at t = {', '.join(f'{t:.2f}' for t in corner_times)} s)")
print(f"error at the end, after settling: {np.linalg.norm(q_log[-1] - Q_GOAL):.4f} rad")
tip_gap = [np.linalg.norm(fk_planar(a, LENGTHS)[-1] - fk_planar(b, LENGTHS)[-1]) for a, b in zip(q_log[:len(t_ref):10], q_ref[::10])]
print(f"largest distance between the planned and the driven tip: {max(tip_gap):.3f} m")
print(f"closest approach to a disc:  planned {min(clearance(q) for q in q_ref[::10]):.3f} m,  "
      f"driven {min(clearance(q) for q in q_log[::10]):.3f} m  (margin {MARGIN} m)")

fig, ax = plt.subplots(figsize=(8, 3.2))
ax.plot(t_ref, error, label="tracking error")
for t in corner_times:
    ax.axvline(t, color=MUTED, ls=":", lw=1.2)
finish(ax, "Tracking error along the timed path (dotted: the path's corners)", "time (s)", "error (rad)")
plt.show()
"""))

CELLS.append(code(r"""
show_video(replay(q_log[::20], "driven by computed torque"), fps=15, width=480)
"""))

CELLS.append(md(r"""
**What to notice**

* The arm goes from start to goal in a few seconds without touching a disc, driven by torques: planner, timing
  and controller form a complete chain.
* The tracking error is not spread evenly. The two tall bumps start exactly at the dotted lines: each corner
  asks for a jump in joint velocity, the arm cannot jump, and the PD terms need a few tenths of a second to
  pull it back onto the reference (in the clip, the blue trail rounds the corners of the grey path). The two
  low bumps at the very start and end are the speeding up and the braking, where the reference accelerates and
  the controller was given no feed-forward acceleration. In between, and after settling, the error is close
  to zero.
* Now the last two printed lines. At its worst the driven tip is several centimetres away from where the plan
  said it would be: *more* than the margin. Yet the closest approach to a disc came out the same as planned.
  That is luck: the large errors happen just after the corners, and in this path the corners are not where the
  arm passes the discs. Another path, and the same error would eat the margin. **The margin has to cover the
  controller's error**, or the reference has to be made easier to track (slower, or with rounded corners). A
  planner and a controller that know nothing about each other are a classic source of trouble.

Smoother references (rounding the corners with splines, or computing the fastest timing that respects each
joint's velocity and torque limits) are the business of trajectory optimisation, which Part 8 touched from the
control side.
"""))

# ------------------------------------------------------------------------------------------------------ 10.8
CELLS.append(md(r"""
## 10.8 Seven joints

Now the Panda. Its configuration space has seven dimensions: no picture, no grid (10.3). Nothing in
`rrt_connect`, `shortcut` or `time_parametrize` assumed two dimensions, so the pipeline carries over. Only the
two problem-specific functions change:

* `sample` draws seven joint angles between the joint limits.
* `is_free` asks MuJoCo. Put the arm in the configuration, run the forward pass (`mj_forward`), and look at the
  list of contacts that MuJoCo's collision detection found among the robot's links, the floor and the
  obstacle. No contacts: free. The planner never learns what shape anything is.

The scene is the Panda with a wall-like box in front of it, 30 cm wide and 30 cm tall. The box gets a contact
`margin` of 3 cm, which makes MuJoCo report a "contact" as soon as anything comes within 3 cm of it: the safety
margin of 10.7, supplied by the simulator. (Its `gap` of the same size keeps those early contacts from
producing forces when the scene is simulated.)

The task: move the hand from one side of the box to the other. The two end configurations come from Part 4's
inverse kinematics, asked for a hand pose pointing down, 10 cm above the floor, 30 cm to either side.
"""))

CELLS.append(code(r"""
spec = panda_spec()                                        # the Panda scene of notebook 1, not compiled yet
spec.worldbody.add_geom(name="box", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.15, 0.03, 0.15], pos=[0.5, 0.0, 0.15],
                        rgba=[0.92, 0.41, 0.2, 1.0], margin=0.03, gap=0.03)      # size: half-lengths along x, y, z (m)
for material in spec.materials:
    material.reflectance = 0.0                             # a matte floor and no shadows: quicker to draw
for light in spec.lights:
    light.castshadow = False
panda = spec.compile()
panda_data = mujoco.MjData(panda)
chain = panda_chain(panda)                                 # the kinematic chain of Part 3, for inverse kinematics

def set_arm(q):
    '''Put the Panda's arm at joint angles q (fingers open, at rest) and update everything that depends on it.'''
    panda_data.qpos[:7], panda_data.qpos[7:9], panda_data.qvel[:] = q, 0.04, 0.0
    mujoco.mj_forward(panda, panda_data)

def panda_free(q):
    '''True if the arm at q is within its joint limits and MuJoCo finds no contact (the box's margin included).'''
    panda_free.calls += 1
    if np.any(q < chain.lower) or np.any(q > chain.upper):
        return False
    set_arm(q)
    return panda_data.ncon == 0

panda_free.calls = 0

def panda_sample(rng):
    return rng.uniform(chain.lower, chain.upper)           # seven joint angles between the joint limits

hand_down = rpy_to_R(np.pi, 0.0, 0.0)                      # the hand's z axis pointing at the floor
q_a, info_a = ik_dls(chain, make_T(hand_down, [0.5, -0.3, 0.10]), PANDA_HOME)
q_b, info_b = ik_dls(chain, make_T(hand_down, [0.5, 0.3, 0.10]), PANDA_HOME)
print("inverse kinematics converged for both hand poses:", info_a["converged"] and info_b["converged"])
print("both end configurations are free:", panda_free(q_a) and panda_free(q_b))
line = [panda_free(q_a + s * (q_b - q_a)) for s in np.linspace(0, 1, 41)]
print(f"the straight line between them in joint space: {41 - sum(line)} of 41 configurations collide")
rng = np.random.default_rng(0)
print(f"share of random configurations that are free: {100 * np.mean([panda_free(panda_sample(rng)) for _ in range(1000)]):.0f}%")

camera = mujoco.MjvCamera()                                # a free camera: in front of the robot, to its right, looking down
camera.lookat[:], camera.distance, camera.azimuth, camera.elevation = [0.35, 0.0, 0.3], 1.9, 150, -25
set_arm(q_a); picture_a = render(panda, panda_data, camera)
set_arm(q_b); picture_b = render(panda, panda_data, camera)
fig, axes = plt.subplots(1, 2, figsize=(10, 3.9))
for ax, picture, name in zip(axes, [picture_a, picture_b], ["start", "goal"]):
    ax.imshow(picture); ax.axis("off"); ax.set_title(name)
plt.tight_layout(); plt.show()
"""))

CELLS.append(code(r"""
panda_free.calls = 0
t0 = time.perf_counter()
panda_raw, panda_info = rrt_connect(q_a, q_b, panda_sample, panda_free, step_size=0.5, max_iters=3000,
                                    rng=np.random.default_rng(0))
panda_path = shortcut(panda_raw, panda_free, iters=100, rng=np.random.default_rng(0))
seconds = time.perf_counter() - t0
print(f"RRT-Connect in 7 dimensions: {panda_info['iters']} iterations, "
      f"{sum(len(t['nodes']) for t in panda_info['trees'])} nodes in the two trees")
print(f"path: {len(panda_raw)} waypoints, {path_length(panda_raw):.2f} rad;  "
      f"after shortcut: {len(panda_path)} waypoints, {path_length(panda_path):.2f} rad")
print(f"planning and shortcutting together: {panda_free.calls} collision checks, {seconds:.2f} s")

hand_id = panda.body("hand").id
runs, heights, past_end = [], [], 0
for seed in range(scaled(20, 3)):
    raw, info = rrt_connect(q_a, q_b, panda_sample, panda_free, 0.5, 3000, np.random.default_rng(seed))
    runs.append(info["iters"])
    seed_path = shortcut(raw, panda_free, iters=100, rng=np.random.default_rng(seed))
    dense = np.concatenate([np.linspace(a, b, 30, endpoint=False) for a, b in zip(seed_path[:-1], seed_path[1:])]
                           + [seed_path[-1:]])              # about 30 postures per segment
    hand = []
    for q in dense:
        set_arm(q)
        hand.append(panda_data.xpos[hand_id].copy())
    hand = np.array(hand)
    k = np.flatnonzero(np.sign(hand[:-1, 1]) != np.sign(hand[1:, 1]))[0]     # where the hand passes the box's plane y = 0
    s = hand[k, 1] / (hand[k, 1] - hand[k + 1, 1])
    crossing = hand[k] + s * (hand[k + 1] - hand[k])
    heights.append(crossing[2])
    past_end += crossing[0] > 0.65                          # beyond the box's far end (x = 0.5 + 0.15)
print(f"iterations over {len(runs)} seeds: median {np.median(runs):.0f}, from {min(runs)} to {max(runs)}")
print(f"the hand crosses the box's plane between {min(heights) * 100:.0f} and {max(heights) * 100:.0f} cm above the floor "
      f"(box top: 30 cm), over {len(heights)} seeds")
print(f"seeds whose hand crosses beyond the box's far end in x: {past_end}")
"""))

CELLS.append(md(r"""
**What to notice.** Compare these counts with the two-joint problem of 10.5. Seven dimensions, and RRT-Connect
needs *fewer* iterations than it did in the plane, under a thousand collision checks (shortcutting included)
instead of a grid of $120^7$, and a fraction of a second. What makes a planning problem hard for a sampling planner is not the number
of dimensions. It is how narrow the passages are that the path must thread. The two-joint goal sat in a
pocket; here most of the space is free (see the share printed above) and the box is easy to get round once
the arm is allowed to lift. The curse of dimensionality hit the *map*, and sampling does not build one.

The last step is the same as in 10.7: give the path a clock and hand it to a controller. The Panda in this
scene is driven the way most arms are, by a position servo on each joint (the model's own, a PD loop like
Part 6's): the controller's input `ctrl` is the desired joint angle, so executing the plan means feeding it
$q_\text{des}(t)$ step by step while the simulation runs.
"""))

CELLS.append(code(r"""
t_p, q_p, _ = time_parametrize(panda_path, v_max=1.0, a_max=2.0, dt=panda.opt.timestep)
set_arm(q_a)
panda_data.ctrl[:7], panda_data.ctrl[7] = q_a, 255          # the servos hold the start; the gripper stays open
frames, lag, closest = [], [], np.inf
FRAME_EVERY = scaled(40, 160)                               # steps between frames (fewer frames in fast mode)
for k in range(len(t_p) + 150):                             # the timed path, then 0.3 s holding the goal
    q_des = q_p[min(k, len(t_p) - 1)]
    panda_data.ctrl[:7] = q_des
    mujoco.mj_step(panda, panda_data)
    lag.append(np.linalg.norm(panda_data.qpos[:7] - q_des))
    if panda_data.ncon:                                     # a contact within the 3 cm margin: how close did it get?
        closest = min(closest, panda_data.contact.dist.min())
    if k % FRAME_EVERY == 0:                                # one frame every 0.08 s
        frames.append(render(panda, panda_data, camera))
print(f"the motion takes {t_p[-1]:.1f} s;  largest lag behind the reference: {max(lag):.3f} rad;  at the end: {lag[-1]:.3f} rad")
print("anything within the 3 cm margin during the motion:", "no" if np.isinf(closest) else f"yes, closest {closest:.3f} m")
show_video(frames + [frames[-1]] * 10, fps=12.5, width=480)
"""))

CELLS.append(md(r"""
The arm lifts its hand over the box and sets it down on the other side. Nobody told it to go *over*: the
planner found some path through seven-dimensional free space, the shortcut straightened it, and going over is
what came out. Another seed gives another path, but not another way round: the planning cell's last two lines
took the seeds above through the same pipeline, and on every one the hand passed the plane of the box higher than
the box's 30 cm (read the lowest height off the first of them). The seeds counted on the last line cross over
the box's far corner, the others over the box itself. None went under.

The servo lags behind the moving reference (the printed lag) and catches up at the end, and the last line says
whether the lag ever ate into the margin. That is the argument of 10.7 again, on a real robot's model.

**Where the planner sits in the rest of the course.** Look at what this section assembled: a goal given as a
*hand pose*, turned into joint angles by Part 4's inverse kinematics, joined to the start by a collision-free
path, timed, and tracked by a low-level PD loop. The planner is the piece you add **when something is in the
way**. When nothing is, you can do without it: the scripted pick-and-place expert of notebook 4 works on an
uncluttered table, so it gets by with a handful of hand-written waypoints (hover, descend, close, lift, carry,
lower, open) computed from the simulator's true state and turned into joint commands by inverse kinematics,
with no planner at all. The learned policies of notebook 4 go one step further and have to produce their
motion with neither an explicit planner nor a map.
"""))

# ------------------------------------------------------------------------------------------------------ real robot
CELLS.append(md(r"""
## On a real robot

> **Collision checking is the cost.** A planner's running time is almost entirely collision checks: you
> measured a few to tens of microseconds each here, and a plan needs hundreds to many thousands. Real systems
> approximate each link by a few spheres or capsules, keep distance fields of the scene, check edges lazily
> (only on the path that is about to be returned), and increasingly run thousands of checks in parallel on a
> GPU. The `step` of `edge_free` is a real risk: a segment is only as safe as the spacing of its checks, so
> thin obstacles call for continuous collision checking or a margin wider than the gap.
>
> **The world model comes from sensors.** Here the obstacles were known exactly. On a robot they come from
> depth cameras (Part 13), with noise, holes and things the camera cannot see behind. Planners therefore run
> with margins, and re-plan when the scene changes.
>
> **Paths are post-processed.** Shortcutting is the minimum. Production pipelines smooth the path with
> splines and then compute a time-optimal timing that respects every joint's velocity, acceleration and
> torque limits (the standard algorithm is TOPP-RA), instead of one speed limit along the path.
>
> **Planning by optimisation.** A second family of planners starts from a guess (often the straight line)
> and pushes it out of collision by gradient descent on a cost (CHOMP, TrajOpt, and GPU versions that
> optimise hundreds of guesses at once). They return smooth motions quickly but can get stuck in a local
> minimum; sampling planners explore globally but return jagged paths. Real stacks combine them, and Parts 8
> and 9 are the control-side relatives of that idea.
>
> **Libraries.** OMPL implements the planners of this Part and dozens more; MoveIt wraps it for ROS arms
> with collision checking and time parametrisation; Drake and cuRobo cover the optimisation side.
"""))

# ------------------------------------------------------------------------------------------------------ takeaways
CELLS.append(md(r"""
## Takeaways

* **Plan in configuration space.** There the robot is a point, whatever its shape, and an obstacle becomes the
  set of postures that touch it: a region whose shape comes from the robot's kinematics, not from the
  obstacle's outline.
* On a grid of that space, **A\*** finds a shortest path, and an admissible heuristic makes it expand far
  fewer cells than Dijkstra's algorithm without changing the answer.
* **Grids die with dimension**: $n^d$ cells. Beyond three or four joints, sample.
* Sampling planners see the world only through `is_free(q)`:

| Planner | Idea | Good for | Watch out for |
|---|---|---|---|
| A\* on a grid | search every cell in order of cost + estimate | 2 or 3 dimensions; optimal at the grid's resolution | $n^d$ cells |
| PRM | random nodes joined to near neighbours, reused | many queries in a fixed scene | paid up front; jagged paths |
| RRT | a tree pulled towards unexplored space | one query, from scratch | detours; goals in pockets |
| RRT-Connect | two trees, each reaching for the other | the default for arms | paths need shortcutting |
| RRT\* | best parent and rewiring | when path length matters and time allows | more work per sample; optimal only in the limit |

* A path is not a motion. **Shortcut** it, plan with a **margin** that covers the controller's error, give it
  a **timing**, and track it.
* A planner is what you add when something is in the way. On an uncluttered table, hand-written waypoints and
  inverse kinematics are enough, and that is all the scripted expert of notebook 4 uses.

**Next: Part 11, state estimation.** Every planner in this Part was handed the robot's configuration and the
obstacles' positions as exact numbers. A real robot has neither: it has sensors that are noisy, late and
partial. Before a robot can plan, it has to *estimate* where it is, and say how sure it is. That is the
"estimate" box of the loop, and it starts with a robot that knows nothing but its own uncertainty.
"""))
