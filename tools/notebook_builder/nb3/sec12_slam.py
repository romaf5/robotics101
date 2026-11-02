"""Part 12 · SLAM.  A trajectory as the unknown: pose graphs, loop closures, ICP and a small EKF-SLAM."""
from common import md, code, src, video, quiz_cells, exercise_cells

PART = 12
CELLS = []

# ------------------------------------------------------------------------------------------------------ header
CELLS.append(md(r"""
---
# Part 12 · SLAM

A robot vacuum is switched on in a flat it has never seen. To clean every room once it needs a map, and to draw
a map it has to know where it was standing when it saw each wall. But the only way it can know where it is
standing is by recognising walls on the map. In Part 11 the robot escaped this circle because somebody handed
it the landmark positions. **This Part takes the map away.** Estimating the robot's path and the map at the
same time, from the same noisy measurements, is called **SLAM**: simultaneous localisation and mapping.

The idea that makes it work is a change of unknown. A filter asks "where am I *now*?" and forgets the past.
SLAM asks "what was my **whole trajectory**?" and treats every pose the robot ever had as a variable. Each
measurement then becomes a constraint between two of those poses, and the best trajectory is the one that
violates the constraints least: a nonlinear least-squares problem, solved by linearising and solving a linear
system, again and again (the Gauss–Newton method, which 12.3 derives).

**What you build**

* Dead reckoning round a loop, and the drift that makes it useless on its own.
* A **pose graph**: poses as nodes, measurements as springs between them, and the energy $\chi^2$ stored in
  the springs.
* Gauss–Newton on that graph, and the picture this Part is built around: one **loop closure** pulling a
  drifted loop shut.
* What a wrong loop closure does, and the test that keeps it out.
* Why the problem stays cheap as the map grows: the sparsity of the information matrix.
* Where the springs come from: aligning two laser scans with **ICP**, including the case where it fails.
* The filtering view of the same problem: a small **EKF-SLAM** with the map inside the state.

**Notation.** The robot moves in the plane. A pose is $x = (x, y, \theta)$ in the world frame: position in
metres, heading $\theta$ in radians, counter-clockwise from the world's x axis (the convention of Part 11). The
robot's own frame has **x pointing forward and y to its left**. $T(x)$ is the pose as a 3×3 rigid transform,
the planar version of Part 2's 4×4 matrices. Poses along the path are numbered $x_0, x_1, \dots$; a measurement
between poses $i$ and $j$ is $z_{ij}$, and $\Omega_{ij}$ is its **information matrix**, the inverse of its
noise covariance (large $\Omega$ means a precise measurement).
"""))

CELLS.append(video(12))

# ------------------------------------------------------------------------------------------------------ 12.1
CELLS.append(md(r"""
## 12.1 The chicken-and-egg problem, and dead reckoning

Take the map away from the robot of Part 11 and what is left is **odometry**: wheel encoders (or an inertial
sensor, or the difference between two camera images) that report *how the robot moved since a moment ago*. Not
where it is; only the step it just took, measured in its own frame: "0.6 m forward, 1 cm to the left, turned
9° left".

A step of that kind is a relative pose, and Part 2's machinery handles it. Write a pose $x = (x, y, \theta)$ as
the transform that takes coordinates in the robot's frame to world coordinates,

$$T(x) = \begin{pmatrix}\cos\theta & -\sin\theta & x\\ \sin\theta & \cos\theta & y\\ 0 & 0 & 1\end{pmatrix}.$$

Then "pose $j$ as seen from pose $i$" is the chain world → $i$ walked backwards, then world → $j$ forwards:
$T(x_i)^{-1}\,T(x_j)$. The three functions below convert between the two forms and compute that relative pose.
"""))

CELLS.append(src("slam", "v2t", "t2v", "relative_pose"))

CELLS.append(code(r"""
a = np.array([2.0, 1.0, np.pi / 2])            # the robot at (2, 1), facing along the world's +y axis
b = np.array([2.0, 3.0, np.pi])                # a moment later: at (2, 3), facing along the world's -x axis
print("pose b, seen from pose a:", relative_pose(a, b).round(3) + 0.0)
print("pose a, seen from pose b:", relative_pose(b, a).round(3) + 0.0)
"""))

CELLS.append(md(r"""
Read the first line in the robot's frame at `a` (x forward, y left). The robot at `a` faces +y, and `b` is
2 m further along +y: 2 m *forward*, nothing sideways, and turned a quarter turn to the left. The world
coordinates of `a` and `b` differ by $(0, 2)$; the relative pose says $(2, 0)$, because it is written in the
axes of the robot, which is the only frame an odometer has. The second line is the same step seen from the
other end, and it is not the first with the signs flipped: seen from `b`, which faces −x, pose `a` is 2 m to
the left.

**Dead reckoning** is the opposite operation: start from a known pose and chain the measured steps, one after
the other. The first exercise writes that chaining step out.
"""))

CELLS += exercise_cells("12.1",
    r"""
### Exercise 12.1 · Compose two planar poses

The robot is at pose `a = [x, y, theta]` (world frame). Its odometer reports the step `b = [dx, dy, dtheta]`,
measured in the robot's own frame at `a`: `dx` forward, `dy` to the left, then a turn by `dtheta`. Implement
`compose(a, b)`, the robot's new pose in the world frame.

Write it with `np.cos` and `np.sin` directly, without building matrices: this is the line a wheel-odometry
loop runs a thousand times a second. Wrap the new heading with `wrap_angle` (from `r101.geometry`, already imported; it maps an angle to
$[-\pi, \pi)$).
""",
    r"""
def compose(a, b):
    # YOUR CODE HERE: the step b is written in the robot's frame at a; return the new pose as an array of three
    raise NotImplementedError
""",
    r"""
def _tests(fn):
    a, b = np.array([2.0, 1.0, np.pi / 2]), np.array([1.0, 0.5, 0.3])
    got = fn(a.copy(), b.copy())
    assert got is not None, "return the new pose"
    got = np.asarray(got, dtype=float)
    assert got.shape == (3,), f"return three numbers [x, y, theta], got shape {got.shape}"
    # by hand: facing +y, 1 m forward is +1 in y and 0.5 m to the left is -0.5 in x:  (2 - 0.5, 1 + 1, pi/2 + 0.3)
    want = np.array([1.5, 2.0, np.pi / 2 + 0.3])
    assert not np.allclose(got[:2], [3.0, 1.5]), (
        "the position is a + b added component by component, but the step b is written in the robot's frame: "
        "rotate (dx, dy) by a's heading before adding it")
    assert not np.allclose(got[:2], a[:2] + [np.cos(b[2]) * b[0] - np.sin(b[2]) * b[1], np.sin(b[2]) * b[0] + np.cos(b[2]) * b[1]]), (
        "the step was rotated by its own turn b[2]; it has to be rotated by the robot's heading a[2], "
        "the direction the robot faced when it took the step")
    assert not np.allclose(got[:2], [1.0 + np.cos(0.3) * 2.0 - np.sin(0.3) * 1.0, 0.5 + np.sin(0.3) * 2.0 + np.cos(0.3) * 1.0]), (
        "that is b followed by a. Composition does not commute: a is the pose, b the step taken from it")
    assert not np.allclose(got[:2], [2.5, 0.0]), (
        "the step was rotated the wrong way round (by -a[2], the transpose of the rotation). The robot's x axis in "
        "world axes is (cos, sin) of its heading and its y axis is (-sin, cos)")
    new = a[2] + b[2]
    assert not np.allclose(got[:2], a[:2] + [np.cos(new) * b[0] - np.sin(new) * b[1], np.sin(new) * b[0] + np.cos(new) * b[1]]), (
        "the step was rotated by the new heading a[2] + b[2]. (dx, dy) is measured in the frame the robot had "
        "before it turned: rotate by a[2] only")
    assert np.allclose(got[:2], want[:2]), f"position: expected {want[:2]}, got {got[:2].round(3)}"
    assert np.isclose(np.cos(got[2] - want[2]), 1.0), f"heading: expected {want[2]:.3f}, got {got[2]:.3f}"
    # a heading that crosses pi must come back wrapped
    got = np.asarray(fn(np.array([0.0, 0.0, 3.0]), np.array([0.0, 0.0, 0.5])), dtype=float)
    assert np.isclose(np.cos(got[2] - 3.5), 1.0), "heading: the two turns add"
    assert -np.pi <= got[2] < np.pi, f"heading {got[2]:.3f} is outside [-pi, pi): wrap it with wrap_angle"
    # agreement with the matrix form on random poses
    rng = np.random.default_rng(0)
    for _ in range(20):
        a, b = rng.uniform(-3, 3, 3), rng.uniform(-3, 3, 3)
        want = t2v(v2t(a) @ v2t(b))
        got = np.asarray(fn(a, b), dtype=float)
        assert np.allclose(got[:2], want[:2]) and np.isclose(np.cos(got[2] - want[2]), 1.0), (
            f"compose({a.round(2)}, {b.round(2)}): expected {want.round(3)}, got {got.round(3)}")
""",
    r"""
def compose(a, b):
    c, s = np.cos(a[2]), np.sin(a[2])
    # rotate the step into world axes (the robot's x axis is (c, s), its y axis is (-s, c)), then add it
    return np.array([a[0] + c * b[0] - s * b[1],
                     a[1] + s * b[0] + c * b[1],
                     wrap_angle(a[2] + b[2])])
""", "compose")

CELLS.append(md(r"""
In matrix form the same step is `t2v(v2t(a) @ v2t(b))`: the product $T(a)\,T(b)$ of Part 2, with the
subscripts chaining as world ← robot at `a` ← robot after the step.

**A robot drives one lap.** `make_loop` (in `r101/slam.py`; it is a data generator, short enough to read)
sets up the experiment this Part keeps returning to. A robot drives once round a circle of radius 4 m, and
its true pose is recorded at 40 evenly spaced moments. Between consecutive poses it measures its own motion
with noise of standard deviation 3 cm forward, 3 cm sideways and 0.02 rad (about 1.1°) in heading, per step
of 0.63 m. It returns the true poses, the dead-reckoned poses (the measured steps chained from the true first
pose) and the list of measurements.
"""))

CELLS.append(code(r"""
from r101.slam import make_loop, absolute_trajectory_error

truth, odom, edges = make_loop(rng=np.random.default_rng(0))
n = len(truth)
odom_edges = edges[:n - 1]                       # the n - 1 odometry measurements (one more edge is kept for 12.2)

print(f"{n} poses, {len(odom_edges)} odometry measurements")
print("true motion over the first step:", relative_pose(truth[0], truth[1]).round(3))
print("measured motion over that step: ", odom_edges[0].z.round(3))
drift = np.linalg.norm(odom[:, :2] - truth[:, :2], axis=1)
print("\nposition error of dead reckoning after 10, 20, 30, 39 steps (m):", drift[[10, 20, 30, 39]].round(2))
print("the last pose seen from the first, in truth:      ", relative_pose(truth[0], truth[-1]).round(2))
print("the last pose seen from the first, dead-reckoned: ", relative_pose(odom[0], odom[-1]).round(2))
"""))

CELLS.append(code(r"""
def draw_path(ax, poses, color, label, **kw):
    '''A trajectory: a line through the pose positions, a dot per pose, a square on the first pose.'''
    ax.plot(poses[:, 0], poses[:, 1], marker="o", color=color, ms=3, label=label, **kw)
    ax.plot(poses[0, 0], poses[0, 1], "s", color=color, ms=7)

fig, (left, right) = plt.subplots(1, 2, figsize=(10.5, 4.4))
draw_path(left, truth, MUTED, "true path", lw=1.2, ls="--")
draw_path(left, odom, PALETTE[1], "dead reckoning")
left.annotate("start", truth[0, :2], xytext=(8, -4), textcoords="offset points", color=INK2)
left.annotate("true end", truth[-1, :2], xytext=(8, -12), textcoords="offset points", color=MUTED)
left.annotate("dead-reckoned end", odom[-1, :2], xytext=(-14, 12), textcoords="offset points", color=PALETTE[1], ha="right")
left.set_aspect("equal")
finish(left, "One lap: the true path and the chained odometry", "x (m)", "y (m)", legend=False)
left.legend(loc="center")

right.plot(drift, color=PALETTE[1])
finish(right, "Dead reckoning: position error along the lap", "pose index", "distance from the true position (m)")
plt.tight_layout(); plt.show()
"""))

CELLS.append(md(r"""
**What to notice**

* The measured step differs from the true one by a few centimetres and a fraction of a degree. No single step
  is bad.
* The error grows anyway, and faster as the lap goes on (right panel), because **a heading error is
  multiplied by every metre driven afterwards**: once the robot believes it faces a slightly wrong way, each
  later step is laid down in a slightly wrong direction. Nothing in dead reckoning ever pulls the estimate
  back. This is the drift of 11.4 again, with the steps measured instead of commanded.
* The last two printed lines are the heart of the problem. In truth the robot ends its lap 0.63 m short of its
  start (the first number, x in the first pose's frame, is negative: the last pose is *behind* the first,
  which faces along the direction of travel). Dead reckoning puts the last pose well *ahead* of the first.
  The robot has returned to where it began and its own estimate does not know it.

This is why localisation and mapping are coupled. Anything the robot adds to a map from these poses (a wall
seen at step 38, say) inherits their error, and a map with a metre of error in it is no use for finding the
poses again. The way out starts with a change of viewpoint: stop asking where the robot is now, and ask what
the whole path was.
"""))

# ------------------------------------------------------------------------------------------------------ 12.2
CELLS.append(md(r"""
## 12.2 Poses as nodes, measurements as springs

Make every pose an unknown: $x_0, x_1, \dots, x_{N-1}$, three numbers each. A measurement no longer *moves*
an estimate, as it does in a filter. It becomes a statement about two of the unknowns:

> "pose $j$, seen from pose $i$, is at $z_{ij}$, give or take the noise $\Omega_{ij}^{-1}$."

Draw each pose as a node and each such statement as an edge between two nodes: this is a **pose graph**.
A guess at all the poses can be checked against every edge. The check: take the relative pose the guess
implies, $T(x_i)^{-1}T(x_j)$, and undo the measured one from it. What is left over is the edge's **error**,

$$e_{ij} \;=\; \text{t2v}\!\Big(T(z_{ij})^{-1}\;T(x_i)^{-1}\,T(x_j)\Big),$$

a small pose (two position components and a heading, written in the axes of where the measurement says pose
$j$ should be) that is zero exactly when the guess agrees with the measurement.

**The spring picture.** Think of each edge as a spring between two nodes, whose *rest shape* is the measured
relative pose $z_{ij}$. The error $e_{ij}$ is how far the spring is stretched, the information matrix
$\Omega_{ij}$ is its stiffness (a precise measurement is a stiff spring), and the energy stored in it is
$e_{ij}^\top \Omega_{ij}\, e_{ij}$, the multi-dimensional $k\,x^2$. The total over all edges,

$$\chi^2(x_0, \dots, x_{N-1}) \;=\; \sum_{(i,j)} e_{ij}^\top\, \Omega_{ij}\, e_{ij},$$

is the energy of the whole network, and SLAM's task is to find the poses that minimise it. This is not only
an analogy. If the measurement noise is Gaussian, $\chi^2$ is minus twice the log-likelihood of the
measurements (up to a constant), so **the least-energy configuration is the most probable trajectory**.
"""))

CELLS.append(src("slam", "Edge", "edge_error", "graph_error"))

CELLS += exercise_cells("12.2",
    r"""
### Exercise 12.2 · From a path to its odometry edges

Go the other way from dead reckoning. You are given a trajectory `poses`, an array with one row
`[x, y, theta]` per pose (world frame), and one information matrix `info`. Implement
`odometry_edges(poses, info)`: the list of `Edge` objects that an ideal, noise-free odometer would have
produced along that trajectory, one edge from each pose to the next, in order, all with the information
matrix `info`.

`Edge(i, j, z, info)` and `relative_pose` are defined above.
""",
    r"""
def odometry_edges(poses, info):
    # YOUR CODE HERE: return a list of Edge objects
    raise NotImplementedError
""",
    r"""
def _tests(fn):
    poses = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, np.pi / 2], [1.0, 2.0, 3.0], [0.0, 2.2, -3.0], [-1.0, 2.0, -1.5]])
    info = np.diag([100.0, 100.0, 400.0])
    got = fn(poses.copy(), info)
    assert got is not None, "return the list of edges"
    assert len(got) == len(poses) - 1, f"{len(poses)} poses are joined by {len(poses) - 1} edges, got {len(got)}"
    assert all(hasattr(e, "i") and hasattr(e, "j") and hasattr(e, "z") and hasattr(e, "info") for e in got), (
        "every element must be an Edge(i, j, z, info)")
    assert [(e.i, e.j) for e in got] == [(k, k + 1) for k in range(len(poses) - 1)], (
        f"edge k must join pose k to pose k + 1, in order; got the pairs {[(e.i, e.j) for e in got]}")
    assert all(np.shape(e.z) == (3,) for e in got), "each measurement z is a relative pose: three numbers"
    assert all(np.allclose(e.info, info) for e in got), "every edge carries the information matrix `info`"
    z1 = np.asarray(got[1].z, dtype=float)       # from (1, 0) facing +y to (1, 2): 2 m forward, turned by 3 - pi/2
    assert not np.allclose(z1[:2], [0.0, 2.0]), (
        "z is the difference of the two poses in world axes. An odometer measures in the robot's frame: "
        "seen from pose 1 (facing +y), pose 2 is 2 m forward, so z starts with (2, 0). Use relative_pose")
    assert not np.allclose(z1[:2], relative_pose(poses[2], poses[1])[:2]), (
        "the edges point backwards: z is pose i seen from pose j. It must be pose j seen from pose i")
    assert np.allclose(z1[:2], [2.0, 0.0]), f"edge 1: expected z to start with (2, 0), got {z1[:2].round(3)}"
    z2 = np.asarray(got[2].z, dtype=float)       # headings 3.0 -> -3.0: the short way round is a turn of 2 pi - 6
    assert abs(z2[2]) < np.pi + 1e-9 and np.isclose(np.cos(z2[2] - (2 * np.pi - 6.0)), 1.0), (
        f"edge 2: the heading goes from 3.0 to -3.0 rad, a turn of {2 * np.pi - 6.0:.3f} rad through pi, "
        f"got {z2[2]:.3f}")
    assert graph_error(poses, got) < 1e-18, "the trajectory itself must satisfy its own odometry edges exactly"
""",
    r"""
def odometry_edges(poses, info):
    return [Edge(k, k + 1, relative_pose(poses[k], poses[k + 1]), info) for k in range(len(poses) - 1)]
""", "odometry_edges")

CELLS.append(md(r"""
Dead reckoning turns a list of steps into a path; `odometry_edges` turns a path back into its steps. So a
dead-reckoned path and the odometry measurements it was built from are the same information in two forms, and
the next cell checks the consequence with the loop of 12.1.

It also brings in the one measurement held back so far. At the end of its lap the robot recognises the place
it started from and measures its last pose relative to its first (12.6 shows how such a measurement is made).
That measurement is an edge between pose 0 and pose 39: two nodes that are far apart along the path and close
together in space. An edge of this kind is called a **loop closure**.
"""))

CELLS.append(code(r"""
closure = edges[n - 1]                            # the last edge of make_loop: pose 39 measured from pose 0
print(f"loop closure: pose {closure.j} seen from pose {closure.i}, z = {closure.z.round(3)}")
print(f"stiffness of an odometry spring (diagonal of its information matrix): {np.diag(odom_edges[0].info).round(0)}")
print(f"stiffness of the loop-closure spring:                                 {np.diag(closure.info).round(0)}")

print("\nenergy of the 39 odometry springs")
print(f"   at the dead-reckoned poses: {graph_error(odom, odom_edges):.6f}")
print(f"   at the true poses:          {graph_error(truth, odom_edges):.1f}")

e = edge_error(odom[closure.i], odom[closure.j], closure.z)
print("\nthe loop-closure spring at the dead-reckoned poses")
print(f"   stretched by {e[:2].round(2)} m and {e[2]:.2f} rad,   energy {e @ closure.info @ e:.0f}")
print(f"energy of all 40 springs:  dead-reckoned poses {graph_error(odom, edges):.0f},  true poses {graph_error(truth, edges):.1f}")
"""))

CELLS.append(code(r"""
fig, ax = plt.subplots(figsize=(5.6, 5.0))
draw_path(ax, truth, MUTED, "true path", lw=1.0, ls="--")
draw_path(ax, odom, PALETTE[1], "dead reckoning: 39 odometry springs, all at rest")
wants = t2v(v2t(odom[closure.i]) @ v2t(closure.z))            # where the closure says pose 39 is, given pose 0
ax.plot([odom[-1, 0], wants[0]], [odom[-1, 1], wants[1]], color=PALETTE[7], lw=2.5, label="the loop-closure spring, stretched")
ax.plot(*wants[:2], "x", color=PALETTE[7], ms=9, mew=2.5)
ax.annotate("where the loop closure\nsays pose 39 is", wants[:2], xytext=(0.6, -1.6), color=PALETTE[7], ha="center",
            va="center", arrowprops=dict(arrowstyle="-", color=PALETTE[7], lw=1, shrinkB=6))
ax.set_aspect("equal")
finish(ax, "The pose graph before optimisation", "x (m)", "y (m)", legend=False)
ax.legend(loc="center", bbox_to_anchor=(0.5, 0.62), fontsize=8)
plt.show()
"""))

CELLS.append(md(r"""
**What to notice**

* The stiffnesses are $1/\sigma^2$: a noise of 3 cm gives $1/0.03^2 \approx 1111$ per square metre. The
  loop-closure spring is stiffer than an odometry spring because its measurement is more precise.
* At the dead-reckoned poses the 39 odometry springs store **no energy at all**. They cannot: those poses
  were built by chaining exactly these measurements. At the *true* poses the same springs store more, because
  the measurements are noisy and the truth does not agree with them exactly. Judged by odometry alone, the
  drifted path is the best possible explanation of the data, and it is better than the truth.
* The loop-closure spring is the only one that disagrees with the drifted path, and it disagrees violently:
  it is stretched by more than a metre (the red line), and it alone stores thousands of units of energy.
* With all 40 springs counted, the true poses have far lower energy than the dead-reckoned ones. So a
  lower-energy configuration exists, and it should look much more like the truth. Finding it is an
  optimisation over $39 \times 3 = 117$ numbers.
"""))

CELLS += quiz_cells("12.1",
    "A delivery robot has two odometers: wheel encoders, and a camera that measures each step from the change "
    "between two images. Both report every step, with similar noise, so its pose graph has two springs between "
    "each pair of consecutive poses. It drives 200 m down a corridor and never sees the same place twice. You "
    "start at the path dead-reckoned from the wheels alone, hold the first pose, and find the poses of least "
    "energy. What happens to the path?",
    ["It moves to a compromise between the two chains: the drift shrinks, but it is still there at the end",
     "Nothing: the path was built from the wheel readings, so every spring is at rest, with no energy to lose",
     "The drift goes, as when the loop was closed: each sensor's error is now exposed by the other sensor",
     "It follows the camera's chain: for each step the minimum keeps one measurement and drops the other"], "A",
    "The wheel-built path leaves the wheel springs at rest, but the camera springs between the same poses "
    "disagree with it, so there is energy to lose. Each step is now measured twice, and the minimum puts it at "
    "the information-weighted average of its two measurements: the noise of a step shrinks (for two equal, "
    "independent sensors the variance halves, so the standard deviation is divided by √2, which makes it about "
    "29 % smaller), and so, on average, does the drift. It does not go away, because nothing ties a late pose to an "
    "early one except the chain itself: the averaged steps still accumulate. Only a measurement between distant "
    "poses, a loop closure, can cancel accumulated error. 'Nothing' is the right answer for a single chain, "
    "which has exactly one measurement per step and nothing to reconcile. A sum of squares never picks one of "
    "two measurements; it averages them.")

# ------------------------------------------------------------------------------------------------------ 12.3
CELLS.append(md(r"""
## 12.3 Finding the least-energy configuration: Gauss–Newton

$\chi^2$ is a sum of squared errors, and the errors are smooth functions of the poses. The standard tool for
that is the **Gauss–Newton** method: replace every error by its linear approximation around the current guess,
solve the linear least-squares problem that results, move there, and repeat. (The damped least-squares inverse
kinematics of Part 4 took steps of this kind, with a damping term added.) The unknown here is one long vector
$x = (x_0, \dots, x_{N-1})$ holding the whole trajectory, $3N$ numbers.

**One step.** Linearise every edge error around the current poses, $e_{ij}(x + \Delta) \approx e_{ij} + J_{ij}\,\Delta$.
An edge involves two poses only, so its Jacobian $J_{ij}$, a $3 \times 3N$ matrix, is zero except for two
3×3 blocks: $A_{ij}$ in the columns of pose $i$ and $B_{ij}$ in the columns of pose $j$. Substituting into
$\chi^2$ gives a quadratic in $\Delta$,

$$\chi^2(x + \Delta) \;\approx\; \sum e_{ij}^\top\Omega_{ij}\,e_{ij} \;+\; 2\,b^\top \Delta \;+\; \Delta^\top H\,\Delta,
\qquad H = \sum J_{ij}^\top\,\Omega_{ij}\,J_{ij}, \quad b = \sum J_{ij}^\top\,\Omega_{ij}\,e_{ij},$$

whose minimum is where the gradient vanishes: **$H\,\Delta = -b$**. Solve this linear system, add $\Delta$ to
the poses (wrapping the headings), and repeat. $H$ is the **information matrix** of the whole trajectory;
12.5 looks at its structure. (In Part 11, $H$ was the measurement Jacobian. Both uses of the letter are
traditional, and in this Part $H$ is always the information matrix; 12.4 shows where the two meet.)

**One thing to fix first.** Pick up the entire network of springs and move it somewhere else, or turn it: no
spring changes length. $\chi^2$ therefore cannot tell *where* the trajectory is in the world, only what shape
it has; $H$ is singular and the linear system has no unique solution. This is called the **gauge freedom**.
The standard cure is to declare one pose known. `optimize_pose_graph` holds pose `fixed` (the first pose by
default) by deleting its three rows and columns from the system.

`optimize_pose_graph` below is the whole back end. The two helpers above it only refuse a graph that cannot be
solved: no pose held fixed, or a pose that no chain of edges ties to the fixed one. Its Jacobians are central
differences of `edge_error` (real libraries use the closed form; the result is the same), and it halves the
step if a full step would raise $\chi^2$.
"""))

CELLS.append(src("slam", "connected_poses", "check_graph", "optimize_pose_graph"))

CELLS.append(code(r"""
optimized, info_all = optimize_pose_graph(odom.copy(), edges)     # start from dead reckoning; all 40 edges

print("chi-squared after each Gauss-Newton step:", np.round(info_all["chi2"], 2))
print(f"\nposition error (RMS over the lap):  dead reckoning {absolute_trajectory_error(odom, truth):.2f} m"
      f"  ->  optimised {absolute_trajectory_error(optimized, truth):.2f} m")
print("chi-squared of the true poses, for comparison:", round(graph_error(truth, edges), 1))
print("the first pose did not move:", np.allclose(optimized[0], odom[0]))

fig, ax = plt.subplots(figsize=(6.4, 3.0))
ax.semilogy(info_all["chi2"], "-o")
ax.set_xticks(range(len(info_all["chi2"])))
finish(ax, "Energy after each Gauss-Newton step (log scale)", "Gauss-Newton step", "chi-squared")
plt.show()
"""))

CELLS.append(md(r"""
Watch it happen. The clip shows the dead-reckoned graph, then the loop-closure spring appearing (red,
stretched from pose 39 to where the measurement says pose 39 should be), then the Gauss–Newton steps. The
optimiser jumps from one iterate to the next; the clip moves the poses in a straight line between
consecutive iterates so that the eye can follow.
"""))

CELLS.append(code(r"""
iterates = [optimize_pose_graph(odom.copy(), edges, iters=k)[0] for k in range(4)]     # the poses after 0, 1, 2, 3 steps

fig, ax = plt.subplots(figsize=(4.8, 4.8), dpi=100)
ax.plot(truth[:, 0], truth[:, 1], "--", color=MUTED, lw=1.0)
path, = ax.plot([], [], "-o", color=PALETTE[0], ms=3)
spring, = ax.plot([], [], color=PALETTE[7], lw=2.5)
ax.plot(*truth[0, :2], "s", color=INK2, ms=7)
ax.set(xlim=(-5.2, 5.6), ylim=(-5.4, 5.4), aspect="equal")
ax.axis("off")
caption = ax.text(-5.0, 5.0, "", color=INK, fontsize=11, fontweight="bold")

def frame(poses, text, with_spring=True):
    path.set_data(poses[:, 0], poses[:, 1])
    wants = t2v(v2t(poses[closure.i]) @ v2t(closure.z))
    spring.set_data(*([[poses[-1, 0], wants[0]], [poses[-1, 1], wants[1]]] if with_spring else [[], []]))
    caption.set_text(text)
    return fig_to_frame(fig)

frames = [frame(odom, "odometry only: every spring at rest", with_spring=False)] * 15
frames += [frame(odom, f"a loop closure appears   chi² = {graph_error(odom, edges):.0f}")] * 15
for k in range(3):
    n_frames = scaled(30, 8) if k == 0 else 5                    # fewer frames in fast mode
    for s in np.linspace(0, 1, n_frames):
        frames.append(frame((1 - s) * iterates[k] + s * iterates[k + 1], f"Gauss-Newton step {k + 1}"))
frames += [frame(iterates[3], f"relaxed   chi² = {graph_error(iterates[3], edges):.1f}")] * 25
plt.close(fig)
show_video(frames, fps=20, width=480)
"""))

CELLS.append(code(r"""
fig, (left, right) = plt.subplots(1, 2, figsize=(10.5, 4.4))
draw_path(left, truth, MUTED, "true path", lw=1.2, ls="--")
draw_path(left, odom, PALETTE[1], "dead reckoning", lw=1.2, alpha=0.6)
draw_path(left, optimized, PALETTE[0], "optimised pose graph")
left.set_aspect("equal")
finish(left, "Before and after the optimisation", "x (m)", "y (m)", legend=False)
left.legend(loc="center")

right.plot(np.linalg.norm(odom[:, :2] - truth[:, :2], axis=1), color=PALETTE[1], label="dead reckoning")
right.plot(np.linalg.norm(optimized[:, :2] - truth[:, :2], axis=1), color=PALETTE[0], label="optimised pose graph")
finish(right, "Position error of every pose", "pose index", "distance from the true position (m)")
plt.tight_layout(); plt.show()

moved = np.linalg.norm(optimized[:, :2] - odom[:, :2], axis=1)
print("how far the optimiser moved poses 5, 10, 20, 30, 39 (m):", moved[[5, 10, 20, 30, 39]].round(2))
"""))

CELLS.append(md(r"""
**What to notice**

* **The loop snaps shut.** One measurement between two poses changed the estimate of *every* pose on the
  lap. The optimiser moved pose 39 the most and the early poses hardly at all, yet no pose was moved "by
  hand": the correction is spread along the chain by the odometry springs, each giving a little.
* The first Gauss–Newton step does almost all of the work: the plot drops by more than two orders of magnitude
  in one step and is flat from the second step on (the same numbers are printed above it). For errors as small as these the problem is close to quadratic, which is
  the case Gauss–Newton solves in one step. (Large heading errors make it harder; 12.4 has an example.)
* The energy does not go to zero, and it should not. With noisy measurements no trajectory satisfies all 40
  springs at once. There are $40 \times 3 = 120$ error components and $39 \times 3 = 117$ free numbers, which
  leaves 3 components that cannot be fitted away; noise of the stated size makes the minimum come out at
  about that many units, give or take a few. The printed minimum is of that order.
* The optimised path is **not the truth** either (its error is printed, and plotted on the right). It is the
  trajectory that best explains the measurements, and it ends up with a *lower* $\chi^2$ than the true
  trajectory has. An optimiser can only be as good as its measurements; what it removed is the part of the
  error that the measurements could expose.
"""))

# ------------------------------------------------------------------------------------------------------ 12.4
CELLS.append(md(r"""
## 12.4 The loop closure does the work, for better and for worse

Two experiments on the same graph. First take the loop closure away again; then add a second one that is
wrong.

**Without the loop closure** there are 39 springs, all at rest, and nothing to do:
"""))

CELLS.append(code(r"""
without, info_odom = optimize_pose_graph(odom.copy(), odom_edges)
print("Gauss-Newton steps taken with odometry edges only:", info_odom["iters"])
print("largest change in any pose coordinate:", np.abs(without - odom).max())
print(f"position error: {absolute_trajectory_error(without, truth):.2f} m (dead reckoning: {absolute_trajectory_error(odom, truth):.2f} m)")
"""))

CELLS.append(md(r"""
The optimiser returns the dead-reckoned path untouched. Optimisation creates no information: it can only
reconcile measurements that disagree, and a chain of odometry never disagrees with itself. **All of the
improvement in 12.3 came from one edge.** That is the good news about loop closures, and it is also the
danger. An edge with that much leverage does that much damage when it is wrong.

**A wrong loop closure.** Recognising a place is done by matching what the sensors see now against what they
saw before, and places can look alike: two corridors, two identical doors. Suppose that at the end of the lap
the front end *also* believes it recognises the surroundings of pose 8, and reports, with the same confidence
as the real closure, that pose 39 sits just behind pose 8. In truth the two are metres apart (the cell prints
the distance).
"""))

CELLS.append(code(r"""
bad = Edge(8, 39, closure.z.copy(), closure.info)                 # "pose 39 seen from pose 8 looks like pose 39 seen from pose 0"
print(f"true distance between poses {bad.i} and {bad.j}: {np.linalg.norm(truth[bad.i, :2] - truth[bad.j, :2]):.2f} m;"
      f"  the bad edge claims {np.linalg.norm(bad.z[:2]):.2f} m")

corrupted, info_bad = optimize_pose_graph(odom.copy(), edges + [bad])
print(f"\nGauss-Newton steps: {info_bad['iters']},  chi-squared {info_bad['chi2'][0]:.0f} -> {info_bad['chi2'][-1]:.0f}")
print(f"position error: {absolute_trajectory_error(corrupted, truth):.2f} m   (dead reckoning {absolute_trajectory_error(odom, truth):.2f} m,"
      f" correct graph {absolute_trajectory_error(optimized, truth):.2f} m)")

def edge_energies(poses, edge_list):
    '''Energy stored in each spring, in the order of the list.'''
    errors = [edge_error(poses[e.i], poses[e.j], e.z) for e in edge_list]
    return np.array([err @ e.info @ err for err, e in zip(errors, edge_list)])

energy = edge_energies(corrupted, edges + [bad])
print(f"\nenergy left in the true loop closure: {energy[n - 1]:.0f},  in the wrong one: {energy[n]:.0f}")
print(f"largest energy in an odometry spring: {energy[:n - 1].max():.0f} (edge {energy[:n - 1].argmax()})")
"""))

CELLS.append(code(r"""
fig, (left, right) = plt.subplots(1, 2, figsize=(10.5, 4.4))
draw_path(left, truth, MUTED, "true path", lw=1.2, ls="--")
draw_path(left, corrupted, PALETTE[7], "optimised with the wrong closure")
left.plot(corrupted[[bad.i, bad.j], 0], corrupted[[bad.i, bad.j], 1], color=INK, lw=2.5, label="the wrong edge (poses 8 and 39)")
left.set_aspect("equal")
finish(left, "One wrong loop closure", "x (m)", "y (m)", legend=False)
left.legend(loc="center", fontsize=8)

colors = [PALETTE[1]] * (n - 1) + [PALETTE[0], PALETTE[7]]
right.bar(range(n + 1), energy, color=colors)
for color, name in [(PALETTE[1], "odometry edges"), (PALETTE[0], "the true loop closure (edge 39)"),
                    (PALETTE[7], "the wrong loop closure (edge 40)")]:
    right.plot([], [], "s", color=color, label=name)
finish(right, "Where the energy sits after optimisation", "edge index", "energy of the spring")
plt.tight_layout(); plt.show()
"""))

CELLS.append(md(r"""
**What to notice**

* The map is wrecked: the position error is several times *worse than dead reckoning*, which is to say worse
  than not optimising at all. Least squares has no notion of a measurement being wrong, only of it being
  noisy, and an error of metres under a noise model of centimetres counts enormously. To bring poses 8 and 39
  together, the optimiser crushed the first eight steps of the lap, five metres of driving, into the short
  stretch next to the start, and shrank the rest of the loop to match.
* **After the optimisation you cannot tell which edge was the liar.** The two loop closures are left with
  nearly the same energy, and the springs with the *most* energy are odometry edges that were perfectly
  good (the bars at the left: edges 0 to 7, the stretch of path between the two contradictory closures). A
  squared error
  spreads a large disagreement over as many edges as it can. "Optimise, then delete the edge with the
  largest residual" would throw away the wrong thing.
* It also took many more Gauss–Newton steps than the correct graph did: the starting point is far from the
  minimum, and the problem is no longer nearly quadratic.

**Keeping a wrong closure out.** The time to catch a bad loop closure is *before* it enters the graph, by
asking whether it is believable given what the graph already knows. Dead reckoning has drifted, so a true
closure will not agree with the current estimate either; the question is whether it disagrees by more than the
drift can explain. That needs the uncertainty of the current estimate, and Gauss–Newton has already computed
it: $H$ is the information matrix of the trajectory, so $H^{-1}$ (with the fixed pose removed) is its
covariance. Pushing that covariance through the candidate edge's Jacobian $J$ gives the covariance of the
edge's error,

$$S = J\,H^{-1}J^\top + \Omega^{-1}, \qquad d^2 = e^\top S^{-1} e .$$

$d^2$ is the **squared Mahalanobis distance** of Part 11 (section 11.5, "Checking without the truth: the
innovation test"): the error measured in units of its own standard deviation (for a single number it would be
$(e/\sigma)^2$). For a true closure it follows a chi-squared distribution with 3 degrees of freedom, one per
component of the edge error, which stays below 11.3 in 99% of cases (Part 11's gate was 9.2 because a range and
a bearing are two components). A candidate far above that is rejected. This is the innovation test with which
Part 11's Kalman filter gated a measurement before its update, applied to a candidate edge: $e$ plays the part
of the innovation, $J$ the part of Part 11's measurement Jacobian $H$, and $H^{-1}$ the part of $P$, so $S$ is
again the innovation's covariance.

The cell below inverts the whole of $H$, which is fine for 40 poses. A real system never forms that inverse
(12.5 shows why); it recovers only the few covariance blocks the candidate edge needs from the sparse
factorisation it already has.
"""))

CELLS.append(code(r"""
def closure_gate(poses, H, candidate, fixed=0):
    '''Squared Mahalanobis distance of a candidate edge's error under the graph's own uncertainty.'''
    N = len(poses)
    keep = np.array([k for k in range(3 * N) if k // 3 != fixed])
    cov = np.zeros((3 * N, 3 * N))
    cov[np.ix_(keep, keep)] = np.linalg.inv(H[np.ix_(keep, keep)])           # covariance of every pose (fixed pose: zero)
    xi, xj, eps = poses[candidate.i], poses[candidate.j], 1e-6
    J = np.zeros((3, 3 * N))                                                 # Jacobian of the edge error, by differences
    for k, d in enumerate(eps * np.eye(3)):
        J[:, 3 * candidate.i + k] = (edge_error(xi + d, xj, candidate.z) - edge_error(xi - d, xj, candidate.z)) / (2 * eps)
        J[:, 3 * candidate.j + k] = (edge_error(xi, xj + d, candidate.z) - edge_error(xi, xj - d, candidate.z)) / (2 * eps)
    S = J @ cov @ J.T + np.linalg.inv(candidate.info)                        # drift of the estimate + noise of the measurement
    e = edge_error(xi, xj, candidate.z)
    return float(e @ np.linalg.solve(S, e))

H_odom = info_odom["H"]                                                      # the graph before any closure: odometry only
for name, candidate in [("true closure  (0, 39)", closure), ("wrong closure (8, 39)", bad)]:
    e = edge_error(odom[candidate.i], odom[candidate.j], candidate.z)
    print(f"{name}:  disagrees with dead reckoning by {np.linalg.norm(e[:2]):.2f} m,"
          f"  d² = {closure_gate(odom, H_odom, candidate):8.1f}   (accept below 11.3)")
"""))

CELLS.append(md(r"""
**What to notice.** Both candidates disagree with the dead-reckoned poses by more than a metre, so the size of
the disagreement alone cannot separate them. Measured against how far 39 steps of odometry can have drifted,
the true closure is an ordinary event and passes the gate, and the wrong one lands many times beyond the
threshold (compare the two printed values of d²). Real systems stack several defences of this kind: a gate like this one, a check that several
closures agree with each other, and **robust cost functions** (Huber, Cauchy, switchable constraints) that
stop growing quadratically for large errors, so that a bad edge that slips through loses its leverage.
"""))

CELLS += quiz_cells("12.2",
    "Two corridors of an office look alike. At pose 300 the front end matches the laser scan to pose 40, which is "
    "in the other corridor 12 m away, and adds a confident edge saying the two poses coincide. Every other edge is "
    "correct, and the cost is the plain sum of squares. What does the optimised map look like?",
    ["Bent over a long stretch: many good edges are strained to bring the two places together",
     "Right except near poses 40 and 300: the bad edge strains only its own two nodes and their neighbours",
     "Unchanged: one edge against hundreds of correct ones is outvoted, and the poses stay where they were",
     "Right, with one very large residual left on the bad edge, which is how the optimiser flags an outlier"], "A",
    "A squared cost makes one error of 12 m far more expensive than many errors of a few centimetres, so the "
    "minimum spreads the disagreement along every chain of edges that joins the two poses: the map bends over "
    "hundreds of poses, and the bad edge itself ends up with a modest residual. A spring network has no "
    "'local' damage, because each node is held only by its neighbours. Outvoting is what a robust cost does "
    "(its penalty stops growing for large errors); a plain sum of squares never ignores an edge. For the same "
    "reason the largest residuals are often on good edges, which is why outliers are gated before they enter "
    "the graph.")

# ------------------------------------------------------------------------------------------------------ 12.5
CELLS.append(md(r"""
## 12.5 Sparsity: why SLAM scales

The linear system $H\,\Delta = -b$ has $3N$ unknowns. A robot that stores a pose every half metre has
thousands of poses after an hour, and solving a general linear system costs the cube of its size. SLAM would
be hopeless if $H$ were an arbitrary matrix. It is not.

$H = \sum J_{ij}^\top \Omega_{ij} J_{ij}$, and $J_{ij}$ is zero outside the columns of poses $i$ and $j$. So
one edge writes into exactly four 3×3 blocks of $H$: the two diagonal blocks $(i, i)$ and $(j, j)$ and the
two off-diagonal blocks $(i, j)$ and $(j, i)$. **A block of $H$ is nonzero only where two poses share an
edge.** $H$ has the same pattern as the graph.
"""))

CELLS.append(code(r"""
H = info_all["H"]                                           # from 12.3: 40 poses, 39 odometry edges, 1 loop closure
blocks = np.abs(H).reshape(n, 3, n, 3).sum(axis=(1, 3)) > 1e-9          # which 3x3 blocks are nonzero
keep = np.arange(3, 3 * n)                                  # drop the fixed pose, as the solver does
covariance = np.linalg.inv(H[np.ix_(keep, keep)])

fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4.6))
left.imshow(blocks, cmap="Greys", vmin=0, vmax=1.4, interpolation="nearest")
left.grid(False)
finish(left, f"H: {blocks.sum()} of {n * n} blocks are nonzero", "pose j", "pose i")
right.imshow(np.log10(np.abs(covariance) + 1e-12), cmap="Greys", interpolation="nearest")
right.grid(False)
finish(right, "Its inverse, the covariance: dense", "row (pose 1 to 39, three per pose)", "")
plt.tight_layout(); plt.show()

print("fraction of nonzero entries in the covariance:", round(float((np.abs(covariance) > 1e-12).mean()), 3))
print("\n poses   nonzero blocks   all blocks   filled")
for N in [40, 80, 160]:
    _, odom_N, edges_N = make_loop(n=N, rng=np.random.default_rng(0))
    H_N = optimize_pose_graph(odom_N, edges_N, iters=1)[1]["H"]
    nonzero = int((np.abs(H_N).reshape(N, 3, N, 3).sum(axis=(1, 3)) > 1e-9).sum())
    print(f"{N:6d} {nonzero:16d} {N * N:12d} {100 * nonzero / (N * N):8.2f}%")
"""))

CELLS.append(md(r"""
**What to notice**

* The left picture is the graph, drawn as a matrix. The band along the diagonal is the odometry chain: each
  pose is tied to the one before and the one after. The two isolated dots in the far corners are the loop
  closure, the edge between pose 0 and pose 39.
* The count follows from the rule: one diagonal block per pose and two off-diagonal blocks per edge, so
  $N + 2 \times (\text{edges})$. The number of nonzero blocks grows in proportion to the number of poses,
  while the matrix grows with its square (the table).
* The right picture is the reason to work with $H$ and never with its inverse. The covariance is completely
  full (shown on a log scale; darker is larger): every pose is correlated with every other one, because an error early in the chain shifts
  everything after it. The *information* is local, the *uncertainty* is global. 12.7 meets this dense matrix
  again.

For teaching, `optimize_pose_graph` stores $H$ as a full array and calls `np.linalg.solve`, which ignores all
of this and costs the cube of the size. Real back ends (g2o, Ceres, GTSAM) store only the nonzero blocks and
factorise $H$ with a sparse Cholesky decomposition. For a chain the cost is then proportional to $N$; each
loop closure adds some "fill-in" that a good ordering of the variables keeps small. This is why a pose graph
with a hundred thousand poses is optimised in seconds, and it is the main reason modern SLAM is formulated as
a graph.
"""))

CELLS += quiz_cells("12.3",
    "A robot drives a chain of 100 poses (99 odometry edges, no loop closure). One landmark is in view from every "
    "pose, and its position (x, y) is added to the graph as one more unknown, with an edge from each pose to it. "
    "H now has one more row and one more column of blocks, for the landmark. What does H look like?",
    ["Still sparse: the chain's band, plus a full row and a full column of blocks for the landmark",
     "Full: every pose is now linked to every other pose through the landmark they all saw",
     "The chain's band, plus one diagonal block for the landmark: its edges reach no second pose",
     "The chain's band, plus two blocks in the far corners, as for a loop closure between the ends"], "A",
    "The rule of 12.5 does not care what the unknowns are: a block of H is nonzero only on the diagonal or where "
    "two unknowns share an edge. The landmark shares an edge with every pose, so its row and its column of blocks "
    "are full; two poses still share an edge only if they are consecutive, so between poses there is only the "
    "band. That is an arrow-shaped matrix with 101 + 2 × (99 + 100) = 499 nonzero blocks out of 101 × 101 = "
    "10,201, about 5 %. 'Full' describes the covariance, the inverse of H, "
    "as in 12.5; it is also what the poses' part of H becomes if the landmark is solved for first and eliminated, "
    "since every pair of poses is then linked through it. One diagonal block is all that a measurement of the "
    "landmark on its own (a surveyed position, say) would add: an edge with one end writes only on the diagonal. "
    "And two corner blocks are what a single loop closure between the first and the last pose writes; a landmark "
    "seen from every pose is joined to each of them, not only to the ends.")

# ------------------------------------------------------------------------------------------------------ 12.6
CELLS.append(md(r"""
## 12.6 Where edges come from: scan matching with ICP

So far the edges were handed over ready-made. On a robot, the part of the system that produces them is called
the **front end** (the optimiser is the **back end**). A common front end for a robot with a laser scanner
(a LiDAR, which measures the distance to the nearest surface along many directions) works like this: take the
scans recorded at two poses, find the rigid motion that lays one scan on top of the other, and that motion
*is* the relative pose of the two poses, an edge. Between consecutive poses this gives odometry that does not
depend on the wheels; between a new pose and an old one, it gives a loop closure.

**A simulated scanner.** The cell below puts the robot in an L-shaped room and casts 180 rays, one every 2°.
Each ray returns the distance to the first wall it hits, with 1 cm of noise. The scan is the list of hit
points, **in the robot's own frame**: the robot does not know where it is, only what it sees from there.
"""))

CELLS.append(code(r"""
ROOM = np.array([[0, 0], [6, 0], [6, 2.5], [3.5, 2.5], [3.5, 4], [0, 4]], dtype=float)   # corners of an L-shaped room (m)

def lidar_scan(pose, rng, n_rays=180, noise=0.01, room=ROOM):
    '''(n_rays, 2) points where rays from `pose` hit the walls, in the robot's frame (x forward, y left).'''
    bearings = np.linspace(-np.pi, np.pi, n_rays, endpoint=False)         # ray directions relative to the heading
    d = np.column_stack([np.cos(pose[2] + bearings), np.sin(pose[2] + bearings)])    # the same directions in world axes
    ranges = np.full(n_rays, np.inf)
    for p, q in zip(room, np.roll(room, -1, axis=0)):                     # one wall from corner p to corner q
        w, to_p = q - p, p - pose[:2]
        cross = d[:, 0] * w[1] - d[:, 1] * w[0]                           # zero for a ray parallel to the wall
        cross = np.where(np.abs(cross) < 1e-12, np.nan, cross)
        r = (to_p[0] * w[1] - to_p[1] * w[0]) / cross                     # distance along the ray to the wall's line
        s = (to_p[0] * d[:, 1] - to_p[1] * d[:, 0]) / cross               # where on the wall (0 at p, 1 at q)
        hit = (r > 0) & (s >= 0) & (s <= 1)
        ranges = np.where(hit & (r < ranges), r, ranges)                  # keep the nearest wall
    ranges = ranges + noise * rng.standard_normal(n_rays)
    return np.column_stack([ranges * np.cos(bearings), ranges * np.sin(bearings)])

rng = np.random.default_rng(0)
pose_i, pose_j = np.array([1.5, 1.2, 0.2]), np.array([1.9, 1.4, 0.35])    # two poses of the robot, 0.45 m apart
scan_i, scan_j = lidar_scan(pose_i, rng), lidar_scan(pose_j, rng)

fig, (left, right) = plt.subplots(1, 2, figsize=(10.5, 4.0))
left.plot(*np.vstack([ROOM, ROOM[:1]]).T, color=MUTED, lw=1.2)
for pose, scan, color, name in [(pose_i, scan_i, PALETTE[0], "pose i"), (pose_j, scan_j, PALETTE[1], "pose j")]:
    left.plot(*pose[:2], "o", color=color, label=name)
    left.plot([pose[0], pose[0] + 0.5 * np.cos(pose[2])], [pose[1], pose[1] + 0.5 * np.sin(pose[2])], color=color)
    right.plot(*scan.T, ".", color=color, ms=4, label=f"scan taken at {name}")
left.set_aspect("equal"); right.set_aspect("equal")
right.plot(0, 0, "+", color=INK, ms=12)
finish(left, "The room and the two poses (world frame)", "x (m)", "y (m)")
finish(right, "What the robot has: two scans, each in its own frame", "forward (m)", "left (m)")
plt.tight_layout(); plt.show()
"""))

CELLS.append(md(r"""
On the right, both scans are drawn around the same origin (the cross), because each is measured from where
the robot stood. They show the same room, shifted and turned against each other by the robot's motion. The
task: find the transform that moves the orange points onto the blue ones.

If we knew which orange point corresponds to which blue point, this would be a closed-form problem (the
best rigid motion between matched point sets comes from one singular value decomposition; the comment block
at the top of `r101/slam.py` has the recipe). We do not know the correspondences. **Iterative closest point**
(ICP) guesses them and improves the guess:

1. match every source point to the *nearest* target point, given the current transform;
2. compute the best rigid motion for those matches in closed form, and apply it;
3. repeat until nothing changes.

Nearest is usually not the true partner at first, but the matches are right on average in which way to move,
and each step makes the next round of matches better.
"""))

CELLS.append(src("slam", "icp_2d"))

CELLS.append(md(r"""
**Which way round?** `icp_2d(source, target)` returns the $T$ with $p_{\text{target}} = T\,p_{\text{source}}$.
Take the scan from pose $j$ as the source and the scan from pose $i$ as the target. Then $T$ converts
coordinates in frame $j$ to coordinates in frame $i$, which is $T(x_i)^{-1}T(x_j)$: exactly the relative pose
`relative_pose(x_i, x_j)` that an edge from $i$ to $j$ stores.
"""))

CELLS.append(code(r"""
T_icp, icp_info = icp_2d(scan_j, scan_i, iters=50)
z_icp, z_true = t2v(T_icp), relative_pose(pose_i, pose_j)
print("true relative pose (j seen from i):", z_true.round(3))
print("ICP's estimate:                    ", z_icp.round(3))
print(f"error: {1000 * np.linalg.norm(z_icp[:2] - z_true[:2]):.0f} mm, {np.rad2deg(abs(z_icp[2] - z_true[2])):.2f}°"
      f"   after {len(icp_info['rmse'])} iterations")
print(f"distance to the nearest target point (RMS): {icp_info['rmse'][0]:.3f} m at the start, {icp_info['rmse'][-1]:.3f} m at the end")

guesses = [icp_2d(scan_j, scan_i, iters=k)[0] for k in range(len(icp_info["rmse"]))]      # the transform after k iterations
fig, ax = plt.subplots(figsize=(4.8, 4.0), dpi=100)
ax.plot(*scan_i.T, ".", color=PALETTE[0], ms=4)
moving, = ax.plot([], [], ".", color=PALETTE[1], ms=4)
ax.set(xlim=(-3.0, 5.4), ylim=(-3.0, 3.6), aspect="equal", xticks=[], yticks=[])
ax.grid(False)
frames = []
for k, T_k in enumerate(guesses):
    moving.set_data(*(scan_j @ T_k[:2, :2].T + T_k[:2, 2]).T)
    ax.set_title(f"ICP iteration {k}")
    frames += [fig_to_frame(fig)] * (12 if k == 0 else 4)
frames += [frames[-1]] * 20
plt.close(fig)
show_video(frames, fps=20, width=480)
"""))

CELLS.append(md(r"""
**What to notice.** From a standing start (no initial guess), ICP recovers the robot's motion to about a
centimetre and a fraction of a degree: a measurement good enough to be an edge. The remaining distance between
the scans does not reach zero, and not only because of the noise: the two scans sample the walls at
*different* points, so even a perfect alignment leaves each point a little way from its nearest neighbour.
(Matching each point to the nearest *line* through the target points, "point-to-line" ICP, removes most of
that effect and is what practical scan matchers do.)

**ICP is a local method.** Nearest-neighbour matching only makes sense when the scans already roughly
overlap. Keep the two positions and let the robot turn more between the scans:
"""))

CELLS.append(code(r"""
def true_partners(source, target, T, T_true, tol=0.3):
    '''Fraction of source points whose nearest target point (under T) is within tol of where the point really belongs.'''
    moved, belongs = source @ T[:2, :2].T + T[:2, 2], source @ T_true[:2, :2].T + T_true[:2, 2]
    nearest = target[np.argmin(np.sum((moved[:, None, :] - target[None, :, :]) ** 2, axis=2), axis=1)]
    return np.mean(np.linalg.norm(nearest - belongs, axis=1) < tol)

print(f"the robot moves {np.linalg.norm(pose_j[:2] - pose_i[:2]):.2f} m between the scans in every row (to where pose j was); only the turn changes")
print("                                                        final RMS   matched to the true partner")
print("true turn   ICP's turn   ICP's shift   position error   distance      at first   at the end")
results = {}
for turn_deg in [10, 30, 60, 90, 120, 180]:
    pose_k = np.array([1.9, 1.4, pose_i[2] + np.deg2rad(turn_deg)])
    scan_k = lidar_scan(pose_k, np.random.default_rng(turn_deg))
    T_k, info_k = icp_2d(scan_k, scan_i, iters=50)
    z_k, z_true_k = t2v(T_k), relative_pose(pose_i, pose_k)
    results[turn_deg] = (scan_k, T_k, z_true_k)
    first, last = true_partners(scan_k, scan_i, np.eye(3), v2t(z_true_k)), true_partners(scan_k, scan_i, T_k, v2t(z_true_k))
    print(f"{turn_deg:8d}° {np.rad2deg(z_k[2]):11.1f}° {np.linalg.norm(z_k[:2]):11.2f} m"
          f" {np.linalg.norm(z_k[:2] - z_true_k[:2]):14.3f} m {info_k['rmse'][-1]:8.3f} m {100 * first:12.0f}% {100 * last:11.0f}%")

scan_k, T_fail, z_true_k = results[90]
T_seeded, info_seeded = icp_2d(scan_k, scan_i, iters=50, T0=v2t(z_true_k + [0.15, -0.10, 0.20]))   # a rough guess, e.g. from odometry
z_seeded = t2v(T_seeded)
print(f"\nthe 90° case again, started from a rough guess (15 cm, 10 cm and 0.2 rad off):"
      f" error {1000 * np.linalg.norm(z_seeded[:2] - z_true_k[:2]):.0f} mm, {np.rad2deg(abs(wrap_angle(z_seeded[2] - z_true_k[2]))):.2f}°")

fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8))
for ax, T_k, title in [(axes[0], T_fail, "Turned 90°, no initial guess: a wrong fit"), (axes[1], T_seeded, "The same scans, started from a rough guess")]:
    ax.plot(*scan_i.T, ".", color=PALETTE[0], ms=4, label="target scan")
    ax.plot(*(scan_k @ T_k[:2, :2].T + T_k[:2, 2]).T, ".", color=PALETTE[1], ms=4, label="source scan after ICP")
    ax.set_aspect("equal")
    finish(ax, title, "forward (m)", "left (m)", legend=False)
axes[1].legend(loc="center")
plt.tight_layout(); plt.show()
"""))

CELLS.append(md(r"""
**What to notice**

* Up to a turn of 60° ICP finds the motion to within a centimetre. Look at the "at first" column for those
  rows: at 30° and 60° almost none of the first matches join a point to its true partner (within 30 cm of where it belongs),
  and it works anyway. Wrong matches are harmless as long as they still agree, on average, about which way to
  move, and each step then makes the next matches better; by the end every point has its true partner.
* From 90° on they no longer agree. The "ICP's turn" and "ICP's shift" columns show what happened: where the
  robot turned by a quarter turn or more, ICP turned the scan by only 6.5° to 13.5° (clockwise), and it slid
  the scan by 1.40 to 2.55 m, where the robot moved 0.45 m. From the identity each wall was paired with the
  wrong wall; following those pairs, ICP barely turned the scan but slid it far, and settled into a local
  minimum with the scan in a wrong overlap and not one point matched to its true partner (last column, and
  the left picture). ICP never increases its error, so it cannot climb out.
* The final RMS distance gives the failure away here (compare that column for the good and the bad rows), and
  real systems do check it. It is not a reliable alarm: in a symmetric or repetitive place a
  wrong fit can be as tight as the right one. That is exactly how the wrong loop closure of 12.4 is born.
* With a rough initial guess `T0` the same pair of scans aligns correctly. This is the division of labour in
  a real front end: odometry (or the current pose estimate) supplies the guess, and ICP refines it. For
  consecutive scans the guess is always good. For a loop closure it is not, since the estimate has drifted,
  which is why loop closures are the edges that need the gate.
"""))

# ------------------------------------------------------------------------------------------------------ 12.7
CELLS.append(md(r"""
## 12.7 The filtering view: EKF-SLAM

Before pose graphs, SLAM was done with the filter of Part 11, and the idea is worth seeing because it shows
the same structure from the other side. Keep the EKF, with its range-and-bearing sensor, and **move the map
into the state**:

$$\mu = \big(\underbrace{x,\ y,\ \theta}_{\text{robot}},\ \underbrace{l_{0x},\ l_{0y}}_{\text{landmark 0}},\ \dots,\ l_{5x},\ l_{5y}\big),$$

one Gaussian over the robot's pose *and* every landmark position, with one big covariance matrix $P$. The
filter starts knowing its own pose exactly (that fixes the gauge, as holding pose 0 did) and knowing nothing
about the landmarks.

* **Predict:** the robot moves, the landmarks do not. Only the pose part of $\mu$ changes, and the motion
  noise enters only the pose block of $P$.
* **First sighting of a landmark:** place it where the measurement says, seen from the current pose estimate.
  Its uncertainty is the measurement's noise *plus the robot's own uncertainty at that moment*, and it is
  born correlated with the robot's pose.
* **Later sightings:** the usual EKF update. The measurement depends on the pose and on that one landmark, so
  it corrects both, and through the correlations in $P$ it also corrects every landmark seen earlier.

`ekf_slam_predict` and `ekf_slam_update` in `r101/slam.py` implement these three cases; they are Part 11's
`ekf_predict` and `ekf_update` with a longer state. The experiment: the unicycle of Part 11 drives three
circles of its figure-eight (left, right, left: one and a half figure-eights) among the six landmarks, of
which it is now told nothing, and it sees a landmark only within 4 m.
"""))

CELLS.append(code(r"""
from r101.slam import ekf_slam_predict, ekf_slam_update
from r101.envs.unicycle import LANDMARKS, unicycle_step, drive, observe, figure_eight

rng = np.random.default_rng(0)
dt, steps = 0.1, 330                                               # three circles of the figure-eight (11 s each)
motion_noise, meas_noise = np.array([0.15, 0.10]), np.array([0.10, 0.03])   # std of [v, omega] and of [range, bearing]
M_noise, R_noise = np.diag(motion_noise ** 2), np.diag(meas_noise ** 2)
commands = figure_eight(steps, dt)
x0 = np.array([5.0, 5.0, 0.0])
true_path = drive(x0, commands, dt, motion_noise, rng)             # what the robot really did

L = len(LANDMARKS)
mu_slam, P_slam, seen = np.zeros(3 + 2 * L), np.zeros((3 + 2 * L, 3 + 2 * L)), np.zeros(L, dtype=bool)
mu_slam[:3] = x0                                                   # the start pose is known exactly; the landmarks are not
dead, estimate, snapshots = [x0], [x0], {}
for k, u in enumerate(commands):
    dead.append(unicycle_step(dead[-1], u, dt))                    # dead reckoning: the commands, with no correction
    mu_slam, P_slam = ekf_slam_predict(mu_slam, P_slam, u, dt, M_noise)
    for index, z in observe(true_path[k + 1], LANDMARKS, meas_noise, rng, max_range=4.0):
        mu_slam, P_slam, seen = ekf_slam_update(mu_slam, P_slam, z, index, R_noise, seen)
    estimate.append(mu_slam[:3].copy())
    if k + 1 in (1, 30, steps):
        snapshots[k + 1] = (P_slam.copy(), seen.copy())
dead, estimate = np.array(dead), np.array(estimate)

landmark_error = np.linalg.norm(mu_slam[3:].reshape(L, 2) - LANDMARKS, axis=1)
print("landmarks seen:", int(seen.sum()), "of", L)
print("error of each estimated landmark position (m):", landmark_error.round(2))
print(f"robot position error, mean over the run:  EKF-SLAM {np.linalg.norm(estimate[:, :2] - true_path[:, :2], axis=1).mean():.2f} m,"
      f"  dead reckoning {np.linalg.norm(dead[:, :2] - true_path[:, :2], axis=1).mean():.2f} m")
"""))

CELLS.append(code(r"""
fig, ax = plt.subplots(figsize=(7.6, 5.0))
ax.plot(*true_path[:, :2].T, "--", color=MUTED, lw=1.2, label="true path")
ax.plot(*dead[:, :2].T, color=PALETTE[1], lw=1.2, alpha=0.7, label="dead reckoning")
ax.plot(*estimate[:, :2].T, color=PALETTE[0], lw=1.5, label="EKF-SLAM estimate")
ax.plot(*LANDMARKS.T, "*", color=MUTED, ms=13, label="true landmarks")
ax.plot(*mu_slam[3:].reshape(L, 2).T, "+", color=PALETTE[0], ms=10, mew=2, label="estimated landmarks")
for i, landmark in enumerate(LANDMARKS):
    ax.annotate(f"l{i}", landmark, xytext=(8, 6), textcoords="offset points", color=INK2)
ax.set(xlim=(0, 10), ylim=(0, 10), aspect="equal")
finish(ax, "EKF-SLAM: a path and a map from nothing", "x (m)", "y (m)", legend=False)
ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5))
plt.tight_layout(); plt.show()
landmark_sigma = np.sqrt(np.diag(P_slam)[3:]).reshape(L, 2)       # one row per landmark: the sigma of its x and y
print("standard deviation the filter reports for landmarks l0 to l5 (m)")
print("  of x:", landmark_sigma[:, 0].round(3))
print("  of y:", landmark_sigma[:, 1].round(3))
"""))

CELLS.append(code(r"""
names = ["x", "y", "θ"] + [f"l{i}{c}" for i in range(L) for c in "xy"]
fig, axes = plt.subplots(1, 3, figsize=(12, 4.2))
for ax, (step, (P_k, seen_k)) in zip(axes, snapshots.items()):
    sigma = np.sqrt(np.diag(P_k))
    sigma[sigma == 0] = 1.0                                        # rows of landmarks not yet seen stay zero
    ax.imshow(np.abs(P_k / np.outer(sigma, sigma)), cmap="Greys", vmin=0, vmax=1, interpolation="nearest")
    ax.set_xticks(range(len(names))); ax.set_xticklabels(names, fontsize=7, rotation=90)
    ax.set_yticks(range(len(names))); ax.set_yticklabels(names, fontsize=7)
    ax.grid(False)
    finish(ax, f"step {step}: landmarks seen: {int(seen_k.sum())}")
fig.suptitle("Correlation between the entries of the EKF-SLAM state (white 0, black 1)", x=0.02, ha="left", fontsize=11)
plt.tight_layout(); plt.show()

P_final, _ = snapshots[steps]
print("nonzero entries of P at the three snapshots:", [int((np.abs(P_k) > 1e-12).sum()) for P_k, _ in snapshots.values()],
      "of", P_final.size)
"""))

CELLS.append(md(r"""
**What to notice**

* With no map given, the filter ends with a map: the estimated landmarks sit close to the true ones (the
  printed errors), and the robot's own position error stays far below dead reckoning's. Each time the robot
  comes round and sees an old landmark again, that is a loop closure in filter form.
* **The covariance matrix fills in.** At the first step only the robot and the landmarks it can see are
  related. By the end every entry is nonzero: every landmark is correlated with the robot *and with every
  other landmark*, even pairs that were never visible together (landmarks 0 and 2 sit in opposite corners,
  more than 8 m apart, and the sensor reaches 4 m). They are linked through the robot, whose
  uncertain pose was the reference for each of them.
* Those correlations are the map's memory of how it was built, and the filter needs them: they are what lets
  one sighting of an old landmark improve all the others. They are also the cost. $P$ has
  $(3 + 2L)^2$ entries and every update touches all of them, so the filter's work grows with the *square* of
  the map. A few hundred landmarks is the practical limit.

Put this beside 12.5. EKF-SLAM carries the dense matrix, the covariance. The graph carries its inverse, the
information matrix, which is sparse because it records only who was measured against whom. The filter also
linearises each measurement once, at the estimate of the moment, and can never revisit that choice; the graph
keeps the measurements and relinearises them all at every Gauss–Newton step. These two differences are why
the field moved from filters to graphs for anything larger than a room.
"""))

# ------------------------------------------------------------------------------------------------------ 12.8
CELLS.append(md(r"""
## 12.8 The landscape

What you built is the skeleton of every SLAM system; real ones differ in the sensor, in what the map is made
of, and in how much is learned. A short, dated map of the field (as of 2026; each year is that of the
peer-reviewed publication, which for some systems is a year after the preprint):

| Family | What the edges and the map are | Landmarks |
|---|---|---|
| **Factor graphs** | The general form of 12.2: any variables (poses, landmarks, velocities, sensor biases, calibration) and any measurements between them, with sparse and incremental solvers | g2o (2011), iSAM2 (2012) and GTSAM, the library that implements it, Ceres Solver |
| **Feature-based visual SLAM** | Corner features matched between camera images; the map is a sparse cloud of 3-D points; the optimisation over camera poses and points is called *bundle adjustment* | PTAM (2007), ORB-SLAM (2015), ORB-SLAM3 (2021) |
| **LiDAR odometry and mapping** | Scan matching as in 12.6, in 3-D and usually fused with an inertial sensor; the map is a point cloud or a voxel grid | Cartographer (2016, 2-D and 3-D), LOAM (2014), LIO-SAM (2020), FAST-LIO2 (2022), KISS-ICP (2023) |
| **Learned front ends** | A network predicts the correspondences, the depth or the point maps; a classical optimiser (often differentiable) still does the geometry | DROID-SLAM (2021), DUSt3R (2024), MASt3R-SLAM (2025), VGGT (2025) |
| **Dense and neural maps** | The map is a model that can render images, and is fitted to the camera frames while the camera is tracked against it | KinectFusion (2011), iMAP (2021), NICE-SLAM (2022), 3-D Gaussian splatting (2023) and SLAM built on it: SplaTAM, MonoGS (2024) |

Two things have stayed the same through all of it. The back end is still sparse nonlinear least squares over
a graph, the method of 12.3. And the hard part is still the front end: deciding which measurement belongs to
which place, and refusing the ones that are wrong.
"""))

# ------------------------------------------------------------------------------------------------------ real robot
CELLS.append(md(r"""
## On a real robot

> **Data association is the real problem.** In this Part every edge came labelled with the two poses it
> joins. A robot has to work that out: which earlier place is this, if any? Systems search for candidates
> with place-recognition descriptors (bag-of-words on image features, Scan Context for LiDAR, learned
> embeddings), verify the geometry with a scan or feature match, gate the result as in 12.4, and still wrap
> every loop closure in a robust cost.
>
> **Not every pose is kept.** A graph with a node per sensor reading would grow by thousands of poses a
> minute. Real systems keep **keyframes** (a new node only after the robot has moved or turned enough), and
> long-running ones marginalise or sparsify old parts of the graph.
>
> **Odometry is better than wheels.** Wheels slip. Production systems fuse an inertial measurement unit with
> the camera or the LiDAR (visual-inertial or LiDAR-inertial odometry). Good systems drift by around 1% of the
> distance travelled, the best LiDAR-inertial ones by less. They still drift: without loop closures, or an absolute reference such as GPS, the
> error grows without bound.
>
> **The information matrices matter.** The optimiser trusts each edge exactly as much as its $\Omega$ says. A
> scan matcher that reports the same confident $\Omega$ in a long featureless corridor (where it cannot
> measure motion along the corridor at all) will bend the map. Good front ends estimate $\Omega$ from the
> geometry of the match.
>
> **Timing and calibration.** A camera frame stamped 20 ms late on a robot turning at 1 rad/s is a heading
> error of more than a degree, on every frame. Sensor-to-sensor transforms (Part 2) and clock offsets are
> calibrated before anything else is tuned, and are sometimes added to the graph as unknowns.
>
> **What to use.** For a wheeled robot with a 2-D LiDAR under ROS 2: `slam_toolbox` or Cartographer. For
> cameras: ORB-SLAM3 or a visual-inertial system such as VINS-Fusion. To build your own back end: GTSAM or
> Ceres. A manipulator bolted to a table, like the Panda in this course, needs none of this, because its
> base does not move: its localisation problem is the camera calibration of Part 13.
"""))

# ------------------------------------------------------------------------------------------------------ takeaways
CELLS.append(md(r"""
## Takeaways

* Odometry measures steps, and chaining steps **drifts**: a small heading error is multiplied by all the
  distance driven after it. Without a map, nothing pulls the estimate back.
* SLAM makes the **whole trajectory** the unknown. Each measurement is a spring between two poses; its rest
  shape is the measurement, its stiffness the information matrix, and the total energy $\chi^2$ is minimised
  by Gauss–Newton with one pose held fixed.
* Odometry alone leaves every spring at rest, so optimisation changes nothing. A **loop closure** is the
  measurement that disagrees with the drift, and one of them corrects the entire loop.
* The same leverage makes a wrong loop closure destructive, and after optimisation its error is spread over
  good edges. Outliers are **gated** against the estimate's uncertainty before they enter, and robust costs
  limit the ones that slip through.
* The information matrix has a nonzero block only where two poses share an edge. That **sparsity** is why
  graphs with very many poses are solvable. The covariance, which EKF-SLAM carries, is dense.
* Edges come from a **front end**. ICP aligns two scans by alternating nearest-neighbour matching with a
  closed-form fit; it is accurate near the answer and wrong far from it, and its residual gives the failure
  away only sometimes.

**Next: Part 13, perception.** The scanner in this Part returned clean points on walls, and the landmarks of
Part 11 came with their names attached. Real measurements start as pixels. Part 13 opens the *sense* box of the
loop: how a camera turns the world into an image, how a depth image turns back into 3-D points, and how to
find a table and the cubes on it in that cloud, well enough for the arm to reach for one.
"""))
