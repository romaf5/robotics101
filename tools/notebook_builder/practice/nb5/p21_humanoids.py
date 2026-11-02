"""Practice · Part 21 · Humanoids and whole-body control: six tasks, from the orbital energy to forces in friction
cones and a balance controller that cheats."""
from common import md, code, practice_cells

PART = 21
CELLS = []

CELLS.append(md(r"""
---
# Part 21 · Humanoids and whole-body control

**What Part 21 taught** (`05_the_frontier.ipynb`, Part 21): only the floor moves a humanoid's centre of mass (COM),
and its push acts at the **zero-moment point** (ZMP) $p$, which can only lie inside the **support polygon** of the feet
on the ground. With the COM at a constant height $z_c$, each horizontal axis obeys the **linear inverted pendulum**,
$\ddot x = \omega^2 (x - p)$ with $\omega = \sqrt{g/z_c}$; for a constant $p$, `lipm_exact` gives its closed-form
solution. The **capture point** $\xi = x + \dot x/\omega$ obeys $\dot\xi = \omega(\xi - p)$: put the ZMP on it and the
COM comes to rest above it; if it leaves the foot, step. Read the other way, $p = x - (z_c/g)\,\ddot x$. A push $J$
(N·s) gives a robot of mass $m$ a speed $J/m$. Real whole-body controllers solve a quadratic programme with the contact
forces inside **friction cones**. The G1 (`load_g1`) weighs 33 kg and stands on four contact spheres per sole.

Conventions, as in the main notebook: $x$ forward, $y$ to the robot's left, $z$ up, the floor at $z = 0$; $g$ = 9.81
m/s² unless a task passes another; positions in metres, forces in newtons, impulses in N·s.
"""))

CELLS.append(code(r"""
import mujoco
from r101.robots import load_g1
from r101.walking import capture_point, lipm_exact, support_margin, support_polygon      # Part 21's tools
"""))

# ------------------------------------------------------------------------------------------------------ P21.1
CELLS += practice_cells("P21.1", "Over the foot, or back?", 1, "derive and verify",
    r"""
A walking robot's COM must **vault over** its stance foot: it starts behind the ZMP, moving forward, slows down as it
climbs towards the point above the foot (the pendulum runs away from $p$, so it brakes while it approaches) and
speeds up again once past. Whether it gets over depends on one number. Multiply the LIPM's equation by $\dot x$ and
integrate: something is conserved. Work out what, then write `speed_over_foot(x0, v0, p, z_c, g=9.81)`.

* **Receives** the COM's position `x0` (m) and velocity `v0` (m/s) along one axis, a constant ZMP `p` and the COM
  height `z_c`.
* **Returns** the COM's speed (m/s, never negative) at the moment it is exactly above `p`, or `0.0` if it never gets
  there.

Mind the three ways of never getting there. The tests compare with simulations of the pendulum; `lipm_exact` and
`capture_point` are switched off while your function runs, and 10,000 calls must take under half a second.
""",
    r"""
def speed_over_foot(x0, v0, p, z_c, g=9.81):
    # YOUR CODE HERE: return a speed (m/s), 0.0 if the COM never gets above p
    raise NotImplementedError
""",
    r"""
def _tests(fn):
    import time
    cases = [((-0.05, 0.3, 0.0, 0.8), 0.2436057265336757, "behind the foot, fast enough"),
             ((0.1, -0.5, 0.0, 0.8), 0.35689634349485844, "ahead of the foot, moving back fast enough"),
             ((0.0, -0.2, 0.0, 0.8), 0.2, "already above the foot"),
             ((-0.1, 0.3, 0.0, 0.8), 0.0, "behind the foot, too slow: it stops short and falls back"),
             ((0.05, 0.3, 0.0, 0.8), 0.0, "ahead of the foot and moving away from it"),
             ((0.3, 0.1, 0.25, 0.8), 0.0, "ahead of the foot, moving away"),
             ((-0.2, 0.0, 0.0, 0.8), 0.0, "at rest beside the foot"),
             ((-0.05, 0.3, 0.0, 0.8, 3.71), 0.28001116049186325, "the same push on Mars, g = 3.71")]   # simulated
    with switched_off(lipm_exact, capture_point):
        for args, want, story in cases:
            got = fn(*args)
            assert got is not None, "return a speed in m/s"
            got = float(got)
            assert np.isfinite(got), (f"{story} {args}: got {got}. A negative 'energy' means it never gets there: "
                                      "return 0.0 instead of a square root of a negative number")
            hanging = np.sqrt(args[1] ** 2 + 9.81 / args[3] * (args[0] - args[2]) ** 2)    # a hanging pendulum's
            if want > 0 and args[0] != args[2] and np.isclose(got, hanging):
                raise AssertionError(f"{story} {args}: the COM speeds up on its way to the foot in your answer. "
                                     "That is a hanging pendulum's energy; this one stands on its pivot: "
                                     "v^2 - w^2 (x - p)^2")
            if want == 0.0 and got > 0 and args[1] * (args[2] - args[0]) <= 0:
                raise AssertionError(f"{story} {args}: you return {got:.3f} m/s, but it is moving away from the "
                                     "foot (or not moving), and the pendulum only pushes it further away: it never "
                                     "gets there")
            if want == 0.0 and got > 0:
                raise AssertionError(f"{story} {args}: you return {got:.3f} m/s, but it is too slow: it stops short of "
                                     "the point above the foot and falls back")
            assert np.isclose(got, want, rtol=1e-9, atol=1e-12), (
                f"{story} {args}: the speed over the foot is {want:.9f} m/s, got {got:.9f}")
        w = np.sqrt(9.81 / 0.8)
        edge = float(fn(-0.1, 0.1 * w, 0.0, 0.8))
        assert edge < 1e-6, (f"exactly enough energy to reach the foot ({edge:.2e} m/s): it creeps towards the point "
                             "above the foot forever without reaching it; the speed there is 0")
        start = time.perf_counter()
        for i in range(10_000):
            fn(-0.05 - 1e-5 * i, 0.3, 0.0, 0.8)
        seconds = time.perf_counter() - start
    assert seconds < 0.5, f"10,000 calls took {seconds:.2f} s: use the conserved quantity, do not simulate the pendulum"
""",
    [r"""$\ddot x\,\dot x = \omega^2 (x - p)\,\dot x$ is the time derivative of something on each side. Integrate both
from the start to the moment $x = p$.""",
     r"""$E = \tfrac12 \dot x^2 - \tfrac12 \omega^2 (x - p)^2$ (the **orbital energy**) stays constant. At $x = p$ it is
$\tfrac12 \dot x^2$, so the speed there is $\sqrt{2E}$, when $E > 0$ and the COM is heading towards $p$.""",
     r"""Return $|v_0|$ if $x_0 = p$; $0$ if $v_0 (p - x_0) \le 0$ (moving away, or at rest); otherwise
$\sqrt{v_0^2 - \omega^2 (x_0 - p)^2}$ if that is positive, and $0$ if not (it stops short; at exactly $0$ it creeps
towards $p$ forever)."""],
    r"""
def speed_over_foot(x0, v0, p, z_c, g=9.81):
    w2 = g / z_c
    if x0 == p:
        return abs(v0)
    if v0 * (p - x0) <= 0:                         # at rest, or moving away: the pendulum only pushes it further away
        return 0.0
    energy = v0 ** 2 - w2 * (x0 - p) ** 2          # twice the orbital energy, conserved along the LIPM
    return float(np.sqrt(energy)) if energy > 0 else 0.0
""", "speed_over_foot")

# ------------------------------------------------------------------------------------------------------ P21.2
CELLS += practice_cells("P21.2", "The ZMP with a foot on a step", 2, "derive and verify",
    r"""
21.1 found the ZMP as the average of the contact points weighted by their vertical forces. That holds when every
contact point is on the floor plane. Put one foot on a step, or let the contacts push sideways at a height, and it no
longer does. The ZMP is defined by the moments: it is the point $p$ **on the plane $z = 0$** about which the moment of
all the contact forces has no horizontal component (only a turn about the vertical is left). Derive where that point
is, then write `zmp_on_floor(points, forces)`.

* **Receives** `points` `(k, 3)`, where each contact touches (m, any heights), and `forces` `(k, 3)`, the force the
  ground or the step puts on the robot there (N, any directions).
* **Returns** the ZMP `(x, y)`, an array `(2,)`, or `None` if the contacts do not push the robot up at all (their
  vertical forces add up to zero or less).
""",
    r"""
def zmp_on_floor(points, forces):
    points, forces = np.asarray(points, dtype=float), np.asarray(forces, dtype=float)
    # YOUR CODE HERE: return np.array([px, py]), or None
    raise NotImplementedError
""",
    r"""
def _tests(fn):
    def check(points, forces, p):                   # the definition: no horizontal moment about (px, py, 0)
        r = points - np.array([p[0], p[1], 0.0])
        return np.cross(r, forces).sum(0)[:2]

    flat = np.array([[-0.05, 0.12, 0.0], [0.11, 0.12, 0.0], [-0.05, -0.12, 0.0], [0.11, -0.12, 0.0]])
    push = np.array([[3.0, 1.0, 90.0], [-2.0, 0.5, 70.0], [1.0, -1.5, 60.0], [0.5, 2.0, 107.0]])
    got = fn(flat, push)
    assert got is not None, "return the ZMP (x, y)"
    got = np.asarray(got, dtype=float)
    assert got.shape == (2,), f"return the point on the floor as (x, y), shape (2,), got {got.shape}"
    weighted = (flat[:, :2] * push[:, 2:]).sum(0) / push[:, 2].sum()
    assert np.allclose(got, weighted, atol=1e-12), ("all four contacts on the floor: the ZMP is the average of the "
                                                    "points weighted by their vertical forces (21.1)")
    stair = np.array([[-0.05, 0.12, 0.0], [0.11, 0.12, 0.0], [0.25, -0.12, 0.15], [0.41, -0.12, 0.15]])
    lean = np.array([[6.0, -1.0, 120.0], [4.0, 2.0, 95.0], [-25.0, 8.0, 60.0], [-20.0, 6.0, 52.0]])
    got = np.asarray(fn(stair, lean), dtype=float)
    weighted = (stair[:, :2] * lean[:, 2:]).sum(0) / lean[:, 2].sum()
    if np.allclose(got, weighted, atol=1e-9):
        raise AssertionError("the right foot is on a step 15 cm up and pushed back by friction: the average weighted "
                             "by vertical forces is not the ZMP any more. Take moments about a point (px, py, 0): the "
                             "horizontal forces at a height have a lever arm too")
    if np.allclose(check(stair, lean, 2 * weighted - got), 0.0, atol=1e-9):
        raise AssertionError("the horizontal forces at a height enter with the wrong sign: write out the cross product "
                             "(r_i - p) x f_i component by component")
    assert np.allclose(check(stair, lean, got), 0.0, atol=1e-9), (
        f"about your point {got.round(4)} the contact forces still have a horizontal moment of "
        f"{check(stair, lean, got).round(3)} N·m: set both horizontal components of the total moment to zero")
    assert np.allclose(got, [0.1453211009, 0.0313761468], atol=1e-9), "the ZMP with a foot on the step is wrong"
    pulled = lean.copy()
    pulled[:, 2] = [-50.0, 10.0, 15.0, 20.0]                         # the vertical forces add up to -5 N
    assert fn(stair, pulled) is None, ("vertical forces that add up to less than zero do not hold the robot up: return "
                                       "None (and none of your formula's divisions by their sum)")
    one = fn(np.array([[0.2, -0.1, 0.0]]), np.array([[0.0, 0.0, 300.0]]))
    assert np.allclose(np.asarray(one, dtype=float), [0.2, -0.1]), (
        "a single contact on the floor: the ZMP is that point")
""",
    [r"""Write the moment about $q = (q_x, q_y, 0)$: $\sum_i (r_i - q) \times f_i$. Its $x$ and $y$ components are
linear in $q_x$ and $q_y$; set both to zero.""",
     r"""The $x$ component of $(r - q) \times f$ is $(r_y - q_y) f_z - r_z f_y$, and the $y$ component is
$r_z f_x - (r_x - q_x) f_z$. Summed over the contacts and set to zero, each gives one coordinate of $q$ divided by
$\sum f_z$.""",
     r"""$q_x = \sum_i (x_i f_{z,i} - z_i f_{x,i}) / \sum_i f_{z,i}$ and $q_y = \sum_i (y_i f_{z,i} - z_i f_{y,i}) /
\sum_i f_{z,i}$. With every $z_i = 0$ this is 21.1's weighted average."""],
    r"""
def zmp_on_floor(points, forces):
    points, forces = np.asarray(points, dtype=float), np.asarray(forces, dtype=float)
    fz = forces[:, 2].sum()
    if fz <= 0:                                    # nothing pushes the robot up: there is no ZMP
        return None
    x, y, z = points.T
    # no horizontal moment about (px, py, 0): the forces at a height have a lever arm z as well
    px = (x * forces[:, 2] - z * forces[:, 0]).sum() / fz
    py = (y * forces[:, 2] - z * forces[:, 1]).sum() / fz
    return np.array([px, py])
""", "zmp_on_floor")

# ------------------------------------------------------------------------------------------------------ P21.3
CELLS += practice_cells("P21.3", "The G1's push bound in every direction", 2, "measure",
    r"""
21.4 worked out the capture point's bound on a push forward and backward: $J_\text{max} = m\,\omega\,d$, with $d$
how far the COM is from the edge of the support, along the push. Measure it in every direction for the G1 standing in
its keyframe. Write `push_bounds(n_directions)`.

* **Receives** the number of directions: direction $k$ is the angle $2\pi k / n$ from the robot's forward axis,
  counter-clockwise seen from above (towards its left).
* **Returns** an array `(n,)` of the largest impulse (N·s) in each direction that the ankles could still catch, by
  the capture point's bound.

Read everything off the model: `model, data = load_g1()` puts the robot in its standing keyframe; $m$ is its total mass
(`model.body_subtreemass[0]`), the COM is `data.subtree_com[0]`, its height gives $\omega$. The support polygon is the
convex hull of the two soles, each sole being the rectangle (aligned with $x$ and $y$) that just contains its four
contact spheres: the sphere geoms of the body `"left_ankle_roll_link"` (and `"right_..."`), centres
`data.geom_xpos`, radii `model.geom_size[:, 0]`. $d$ is the distance from the COM's point on the floor to the
polygon's boundary **along the direction of the push**. `support_polygon` builds such a hull; `support_margin` gives
the distance to the nearest edge, which is not $d$.

Then look at the numbers: where is the G1 strongest, and where weakest?
""",
    r"""
def push_bounds(n_directions):
    model, data = load_g1()
    # YOUR CODE HERE: return the (n_directions,) bounds in N·s
    raise NotImplementedError
""",
    r"""
def _tests(fn):
    got = fn(16)
    assert got is not None, "return one bound per direction"
    got = np.asarray(got, dtype=float)
    assert got.shape == (16,), f"one number per direction: (16,), got {got.shape}"
    want = np.array([15.280984, 16.540018, 21.610574, 20.849073, 19.262032, 19.121748, 10.348615, 7.920487,
                     7.317576, 7.920487, 10.348615, 19.121748, 19.282688, 20.871431, 21.610574, 16.540018])  # offline
    m, w = 33.341142, 3.765544
    if np.allclose(got, want / (m * w), rtol=1e-4):
        raise AssertionError("those are distances in metres: the bound is the impulse m * omega * d, in N·s")
    if np.allclose(got, got[0]) or np.ptp(got) < 1.0:
        raise AssertionError("every direction gives (nearly) the same bound: d is the distance to the polygon's edge "
                             "along the direction of the push, not the distance to the nearest edge")
    if got[4] < 0.8 * want[4] and got[12] < 0.8 * want[12]:
        raise AssertionError(f"sideways your bounds are {got[4]:.1f} and {got[12]:.1f} N·s, far below "
                             f"{want[4]:.1f}: is the support polygon the hull of both soles, not one foot?")
    mirror = np.r_[want[:1], want[:0:-1]]
    if np.allclose(got, mirror, rtol=1e-5):
        raise AssertionError("your directions turn clockwise: direction k is 2 pi k / n counter-clockwise seen "
                             "from above, from forward towards the robot's left (+y). The robot is almost "
                             "symmetric, so only the last digits tell")
    assert np.allclose(got, want, rtol=1e-5), (
        f"the bounds differ from the ones measured offline: forward {want[0]:.2f}, to the left {want[4]:.2f}, "
        f"backward {want[8]:.2f} N·s; you return {got[0]:.2f}, {got[4]:.2f}, {got[8]:.2f}. Check the soles (sphere "
        "centres plus their radius), the mass (the whole robot) and omega (from the COM's height)")
    eight = np.asarray(fn(8), dtype=float)
    assert np.allclose(eight, want[::2], rtol=1e-5), "with 8 directions, direction k is at 2 pi k / 8"
""",
    [r"""Three pieces: the robot's numbers ($m$, the COM, $\omega$); the polygon (eight rectangle corners, then a
hull); and, per direction, how far a ray from the COM's point on the floor travels before it leaves the polygon.""",
     r"""The sphere geoms of a sole: `np.flatnonzero((model.geom_bodyid == body) & (model.geom_type ==
mujoco.mjtGeom.mjGEOM_SPHERE))`. A sole's rectangle runs from `xy.min(0) - r` to `xy.max(0) + r`. `support_polygon`
takes the rectangles' centres and one size `(length, width)`: both soles are the same size.""",
     r"""For a ray $c + s\,u$ ($s > 0$) and an edge $a + t\,(b - a)$ ($0 \le t \le 1$), solve the 2×2 system
$s\,u - t\,(b - a) = a - c$; the smallest positive $s$ over the edges is $d$. Then $J = m\,\omega\,d$."""],
    r"""
def push_bounds(n_directions):
    model, data = load_g1()
    m, com = model.body_subtreemass[0], data.subtree_com[0]
    w = np.sqrt(9.81 / com[2])
    centres, sizes = [], []
    for side in ("left", "right"):
        body = model.body(f"{side}_ankle_roll_link").id
        pads = np.flatnonzero((model.geom_bodyid == body) & (model.geom_type == mujoco.mjtGeom.mjGEOM_SPHERE))
        xy, r = data.geom_xpos[pads, :2], model.geom_size[pads, 0].max()
        low, high = xy.min(0) - r, xy.max(0) + r              # the sole: its spheres' footprint, rounded out
        centres.append((low + high) / 2)
        sizes.append(high - low)
    hull = support_polygon(np.array(centres), sizes[0])
    bounds = []
    for k in range(n_directions):
        u = np.array([np.cos(2 * np.pi * k / n_directions), np.sin(2 * np.pi * k / n_directions)])
        d = np.inf
        for a, b in zip(hull, np.roll(hull, -1, axis=0)):    # where the ray from the COM leaves each edge
            M = np.column_stack([u, a - b])
            if abs(np.linalg.det(M)) > 1e-12:
                s, t = np.linalg.solve(M, a - com[:2])
                if s > 0 and -1e-9 <= t <= 1 + 1e-9:
                    d = min(d, s)
        bounds.append(m * w * d)                              # J = m omega d: the capture point reaches the edge
    return np.array(bounds)
""", "push_bounds")

# ------------------------------------------------------------------------------------------------------ P21.4
CELLS += practice_cells("P21.4", "Walking planned backwards", 3, "derive and verify",
    r"""
21.3 planned a walk with preview control: LQR, a summed error, gains 1.6 s into the future. There is a shorter way,
the one many walking controllers use today. Let the ZMP sit at the centre of footstep $i$ for the whole of step $i$
(`step_time` seconds each, the transfer between feet instantaneous) for $i = 0, \ldots, n - 2$, and on the last
footstep from then on: the robot stops there, standing on that foot. From a given COM position at $t = 0$, only one
COM velocity makes the COM come to rest above the last footstep instead of running away: every other one diverges
(21.2). Find it, with the capture point, without simulating.

Write `dcm_walk(footsteps, step_time, z_c, com0, g=9.81)`.

* **Receives** `footsteps` `(n, 2)`, the ZMP's points $(x, y)$ in order, the step duration, the COM height and the
  COM's position `com0` `(2,)` at $t = 0$.
* **Returns** `(v0, xi)`: the COM velocity `(2,)` at $t = 0$, and `(n, 2)`, the capture point at the moment the ZMP
  arrives on each footstep ($t = i \cdot$ `step_time`).

The tests run the pendulum from your $v_0$ through the walk and check that the COM ends at rest above the last
footstep. `lipm_exact` and `capture_point` are switched off, and 1,000 calls must take under half a second: a
search over $v_0$ that simulates the walk at every try does not fit.
""",
    r"""
def dcm_walk(footsteps, step_time, z_c, com0, g=9.81):
    footsteps, com0 = np.asarray(footsteps, dtype=float), np.asarray(com0, dtype=float)
    # YOUR CODE HERE: return (v0, xi)
    raise NotImplementedError
""",
    r"""
def _tests(fn):
    import time

    def walk(footsteps, step_time, z_c, com0, v0, settle=3.0, g=9.81):    # the pendulum, exactly, step by step
        w = np.sqrt(g / z_c)
        x, v = np.array(com0, dtype=float), np.array(v0, dtype=float)
        for i, p in enumerate(np.asarray(footsteps, dtype=float)):
            T = step_time if i < len(footsteps) - 1 else settle
            c, s = np.cosh(w * T), np.sinh(w * T)
            x, v = p + (x - p) * c + v / w * s, w * (x - p) * s + v * c
        return x, v

    steps = np.array([[0.0, 0.1], [0.2, -0.1], [0.4, 0.1], [0.6, -0.1], [0.8, 0.1], [0.8, -0.1]])
    with switched_off(lipm_exact, capture_point):
        got = fn(steps, 0.6, 0.7, np.array([0.0, 0.0]))
        assert got is not None and len(got) == 2, "return the pair (v0, xi)"
        v0, xi = (np.asarray(a, dtype=float) for a in got)
        assert v0.shape == (2,) and xi.shape == (6, 2), f"v0 is (2,) and xi (n, 2) = (6, 2); got {v0.shape}, {xi.shape}"
        if np.allclose(v0, 0.0):
            raise AssertionError("v0 = 0: a COM at rest at the origin, with the ZMP on the first footstep, falls away "
                                 "from it. The walk needs the COM already moving; work backwards from where it "
                                 "must end")
        x_end, v_end = walk(steps, 0.6, 0.7, [0.0, 0.0], v0)
        assert np.allclose(xi[-1], steps[-1]), ("the robot stops on the last footstep: the capture point must end "
                                                "exactly there, for the COM to come to rest above it")
        if np.linalg.norm(x_end - steps[-1]) > 1e-3:
            forward = np.empty_like(xi)
            forward[0] = xi[0]
            w = np.sqrt(9.81 / 0.7)
            for i in range(len(steps) - 1):
                forward[i + 1] = steps[i] + (forward[i] - steps[i]) * np.exp(w * 0.6)
            consistent = np.allclose(forward, xi, atol=1e-9)
            raise AssertionError(
                f"from your v0 = {v0.round(4)} the COM ends {100 * np.linalg.norm(x_end - steps[-1]):.1f} cm from the "
                f"last footstep, still moving at {np.linalg.norm(v_end):.2f} m/s: it ran away."
                + (" Your capture points follow each other as the walk does, so the first one is the culprit: going "
                   "forwards, any error grows by exp(omega T) every step. Start from the end, where you know it"
                   if consistent else " Is the capture point at each step's start the one that lands exactly on the "
                   "next step's start, under xi_dot = omega (xi - p)?"))
        assert np.linalg.norm(v_end) < 1e-3, (
            f"the COM ends above the last footstep but still moving at {np.linalg.norm(v_end):.4f} m/s")
        starts = [[0.023662, 0.080863], [0.223637, -0.080866], [0.4234, 0.080841], [0.621161, -0.081078],
                  [0.8, 0.078839], [0.8, -0.1]]                                          # worked out offline
        assert np.allclose(xi, starts, atol=2e-6), "the capture points at the steps' starts are wrong"
        assert np.allclose(v0 / np.sqrt(9.81 / 0.7) + [0.0, 0.0], xi[0]), "v0 and xi[0] disagree: xi = x + v / omega"
        one = fn(np.array([[0.3, -0.05]]), 0.5, 0.8, np.array([0.25, 0.0]))
        assert np.allclose(np.asarray(one[0], dtype=float), np.sqrt(9.81 / 0.8) * np.array([0.05, -0.05])), (
            "one footstep only: the robot stands on it from the start, and its capture point must be there at once")
        mars = fn(steps, 0.6, 0.7, np.array([0.05, -0.02]), g=3.71)
        x_end, v_end = walk(steps, 0.6, 0.7, [0.05, -0.02], mars[0], g=3.71)
        assert np.linalg.norm(x_end - steps[-1]) < 1e-3, (
            "another g (3.71) and another start: the COM does not end above the last footstep")
        start = time.perf_counter()
        for i in range(1000):
            fn(steps, 0.6, 0.7, np.array([0.0, 1e-5 * i]))
        seconds = time.perf_counter() - start
    assert seconds < 0.5, f"1,000 calls took {seconds:.2f} s: work it out backwards in closed form, do not search"
""",
    [r"""Use the capture point: with the ZMP fixed on footstep $i$, $\dot\xi = \omega(\xi - p_i)$ has a closed-form
solution over one step. Where must $\xi$ be at the very end, for the COM to stop above the last footstep?""",
     r"""$\xi(t) = p_i + (\xi_0 - p_i)\,e^{\omega t}$ during step $i$. Turn it round: if $\xi$ must be
$\xi_\text{end}$ at the end of step $i$, it was $p_i + (\xi_\text{end} - p_i)\,e^{-\omega T}$ at its start. The last
footstep needs $\xi = p_{n-1}$ when the ZMP arrives there.""",
     r"""`xi[-1] = footsteps[-1]`; for `i` from `n - 2` down to 0: `xi[i] = footsteps[i] + (xi[i + 1] - footsteps[i]) *
np.exp(-w * step_time)`. Then $v_0 = \omega\,(\xi_0 - x_0)$, from $\xi = x + \dot x/\omega$. Going backwards the errors
shrink by $e^{-\omega T}$ per step; going forwards they would grow by $e^{\omega T}$. Look at your $v_0$: the walk
starts with the COM already moving, which a robot standing still cannot do; preview control's lead-in of 1.6 s
(21.3) is what gets it moving."""],
    r"""
def dcm_walk(footsteps, step_time, z_c, com0, g=9.81):
    footsteps, com0 = np.asarray(footsteps, dtype=float), np.asarray(com0, dtype=float)
    w = np.sqrt(g / z_c)
    xi = np.empty_like(footsteps)
    xi[-1] = footsteps[-1]                          # to stop above the last footstep, xi must arrive exactly on it
    for i in range(len(footsteps) - 2, -1, -1):     # backwards: xi_end = p + (xi_start - p) e^(w T), turned round
        xi[i] = footsteps[i] + (xi[i + 1] - footsteps[i]) * np.exp(-w * step_time)
    return w * (xi[0] - com0), xi                   # xi = x + v / w at t = 0
""", "dcm_walk")

# ------------------------------------------------------------------------------------------------------ P21.5
CELLS += practice_cells("P21.5", "Forces the floor can give", 3, "extend",
    r"""
21.5 ended with the quadratic programme of real whole-body controllers: joint accelerations, torques and **contact
forces** together, the forces inside friction cones. Here is its contact half. A robot stands on contact points on a
flat floor; its controller wants the COM to accelerate by $\ddot c$, without starting to spin. Which forces must the
floor give, and can it?

Write `floor_forces(points, mu, mass, com, com_acc, g=9.81)`.

* **Receives** `points` `(k, 3)` on the floor ($z = 0$), the friction coefficient `mu`, the robot's mass, the COM
  `(3,)` and the wanted COM acceleration `(3,)` (m/s², z up).
* **Returns** forces `(k, 3)`, one per contact point, that the floor can give, or `None` if no such forces exist.

"Can give" means: each force pushes ($f_z \ge 0$) and lies inside the friction pyramid $|f_x| \le \mu f_z$,
$|f_y| \le \mu f_z$; together they give the robot the acceleration (Newton: $\sum_i f_i = m(\ddot c + g\,\hat z)$) and
no angular acceleration (their moment about the COM, $\sum_i (r_i - c) \times f_i$, is zero). The tests check forces
to 1e-6 of the robot's weight, and check `None` on wishes the floor cannot meet. NumPy and torch only (SciPy is not a
dependency of the course); each call under half a second.
""",
    r"""
def floor_forces(points, mu, mass, com, com_acc, g=9.81):
    points, com, com_acc = (np.asarray(a, dtype=float) for a in (points, com, com_acc))
    # YOUR CODE HERE: return the (k, 3) forces, or None
    raise NotImplementedError
""",
    r"""
def _tests(fn):
    import time
    left = np.array([[x, y, 0.0] for x in (-0.045, 0.115) for y in (0.09, 0.15)])
    soles = np.r_[left, left * [1.0, -1.0, 1.0]]                  # two soles, four contact points each
    m, com = 33.3, np.array([0.0, 0.0, 0.7])
    weight = m * 9.81
    cases = [("standing still", [0.0, 0.0, 0.0], 0.8, True),
             ("accelerating forward at 0.5 m/s²", [0.5, 0.0, 0.0], 0.8, True),
             ("accelerating backward at 1 m/s²", [-1.0, 0.0, 0.0], 0.8, True),
             ("to the side at 1.5 m/s², mu = 0.8", [0.0, 1.5, 0.0], 0.8, True),
             ("falling freely", [0.0, 0.0, -9.81], 0.8, True),
             ("forward at 1.5 m/s²", [1.5, 0.0, 0.0], 0.8, False),
             ("to the side at 1.5 m/s², mu = 0.1", [0.0, 1.5, 0.0], 0.1, False),
             ("down at 12 m/s², faster than falling", [0.0, 0.0, -12.0], 0.8, False)]
    for story, acc, mu, possible in cases:
        start = time.perf_counter()
        got = fn(soles.copy(), mu, m, com.copy(), np.array(acc))
        seconds = time.perf_counter() - start
        assert seconds < 0.5, f"{story}: one call took {seconds:.2f} s"
        zmp = com[:2] - com[2] * np.array(acc[:2]) / (9.81 + acc[2]) if acc[2] > -9.81 else None
        if not possible:
            if got is None:
                continue
            f = np.asarray(got, dtype=float)
            net = f.sum(0) - m * (np.array(acc) + [0.0, 0.0, 9.81])
            if np.abs(net).max() > 1e-6 * weight:
                raise AssertionError(f"{story}: your forces do not give the wanted acceleration (off by "
                                     f"{np.abs(net).max():.1f} N), and none can: return None")
            if f[:, 2].min() < -1e-6 * weight:
                raise AssertionError(f"{story}: one of your forces pulls the robot down (f_z = {f[:, 2].min():.1f} "
                                     "N): the floor can only push. No pushing forces give this acceleration: return "
                                     "None")
            slip = np.maximum(np.abs(f[:, 0]), np.abs(f[:, 1])) - mu * f[:, 2]
            if slip.max() > 1e-6 * weight:
                raise AssertionError(f"{story}: one of your forces pushes sideways by more than mu = {mu} times "
                                     f"its vertical part (by {slip.max():.1f} N): that contact would slip. Return None "
                                     "when the friction cones cannot give the wanted force")
            raise AssertionError(f"{story}: you returned forces, but no forces the floor can give produce this; check "
                                 "your forces against all four conditions")
        assert got is not None, (f"{story}: forces exist (the ZMP the wish asks for, {np.round(zmp, 3)}, lies inside "
                                 "the soles, and friction is enough), but you returned None")
        f = np.asarray(got, dtype=float)
        assert f.shape == (8, 3), f"{story}: one force per contact point, (8, 3); got {f.shape}"
        net = f.sum(0) - m * (np.array(acc) + [0.0, 0.0, 9.81])
        assert np.abs(net).max() <= 1e-6 * weight, (
            f"{story}: the forces add up to {f.sum(0).round(2)} N, Newton wants "
            f"{(m * (np.array(acc) + [0, 0, 9.81])).round(2)}")
        moment = np.cross(soles - com, f).sum(0)
        assert np.abs(moment).max() <= 1e-6 * weight, (
            f"{story}: about the COM the forces have a moment of {moment.round(3)} N·m: the robot would start to spin. "
            "Set the moment of the forces about the COM to zero as well")
        assert f[:, 2].min() >= -1e-6 * weight, f"{story}: a force pulls the robot down (f_z = {f[:, 2].min():.2f} N)"
        slip = np.maximum(np.abs(f[:, 0]), np.abs(f[:, 1])) - mu * f[:, 2]
        assert slip.max() <= 1e-6 * weight, (f"{story}: a contact pushes sideways by more than mu times its vertical "
                                             f"force (by {slip.max():.2f} N): it would slip")
""",
    [r"""Each force must lie in a pyramid with four edges, $(\pm\mu, 0, 1)$ and $(0, \pm\mu, 1)$: every force in it is a
combination of the edges with **non-negative** weights. Write the six equations (force and moment) in those weights.""",
     r"""With weights $\lambda \ge 0$ (four per contact), the six equations are $W\lambda = w$, where each column of $W$
is an edge $e$ stacked on its moment $(r_i - c) \times e$, and $w = (m(\ddot c + g\hat z), 0, 0, 0)$. The floor can
give the forces exactly when $\min_{\lambda \ge 0} \lVert W\lambda - w\rVert$ is zero: a non-negative least-squares
problem.""",
     r"""Lawson and Hanson's active-set method solves it in a few lines: start with all weights zero (all "fixed at the
bound"); repeatedly free the weight whose gradient $W^\top(w - W\lambda)$ is largest and positive, solve least squares
on the free weights, and if any comes out non-positive, step back along the segment until the first one hits zero and
fix it again. Stop when no fixed weight has a positive gradient. Scale $W$ and $w$ (by the weight $mg$, say), and call
the residual zero when it is below 1e-7 of that scale."""],
    r"""
def floor_forces(points, mu, mass, com, com_acc, g=9.81):
    points, com, com_acc = (np.asarray(a, dtype=float) for a in (points, com, com_acc))
    edges = np.array([[mu, 0.0, 1.0], [-mu, 0.0, 1.0], [0.0, mu, 1.0], [0.0, -mu, 1.0]])   # the friction pyramid
    # a column per (contact, edge): the force along the edge, and its moment about the COM
    W = np.array([np.r_[e, np.cross(p - com, e)] for p in points for e in edges]).T          # (6, 4k)
    want = np.r_[mass * (com_acc + [0.0, 0.0, g]), 0.0, 0.0, 0.0]
    scale = np.linalg.norm(want) + mass * g
    A, b = W / scale, want / scale

    # non-negative least squares (Lawson-Hanson): min |A lam - b| with lam >= 0
    n = A.shape[1]
    lam, free = np.zeros(n), np.zeros(n, dtype=bool)
    for _ in range(10 * n):
        gradient = A.T @ (b - A @ lam)
        if free.all() or gradient[~free].max() <= 1e-12:
            break
        free[np.argmax(np.where(free, -np.inf, gradient))] = True
        while True:
            z = np.zeros(n)
            z[free] = np.linalg.lstsq(A[:, free], b, rcond=None)[0]
            if z[free].min() > 0:
                lam = z
                break
            bad = free & (z <= 0)
            lam = lam + np.min(lam[bad] / (lam[bad] - z[bad])) * (z - lam)   # back along the segment to the bound
            free &= lam > 1e-14
            lam[~free] = 0.0
    if np.linalg.norm(A @ lam - b) > 1e-7:          # no non-negative weights reach the wish: the floor cannot
        return None
    return lam.reshape(len(points), 4) @ edges
""", "floor_forces")

# ------------------------------------------------------------------------------------------------------ P21.6
CELLS += practice_cells("P21.6", "The balance controller that cheats", 3, "debug",
    r"""
A colleague wrote a simulation of the ankle strategy for the linear inverted pendulum, to find out which pushes a
robot standing on one sole (from `heel` to `toe` along $x$) can absorb without stepping. Its controller is the
capture-point feedback that many humanoids use: measure the capture point $\xi$, and ask for the ZMP
$p = \xi + k(\xi - c)/\omega$, with $c$ the sole's centre, so that $\dot\xi = -k(\xi - c)$ and the capture point
returns to the centre; the floor can only give a ZMP inside the sole. The robot measures only the COM's position, at
every tick of its 500 Hz loop, and differentiates it for the velocity.

`balance(x0, v0, heel, toe, z_c, k=4.0, dt=0.002, seconds=3.0, g=9.81)` starts the COM at `x0` with the push's
velocity `v0` and returns `(xs, ps, fell)`: the COM's positions and the ZMPs, one per tick, and whether the COM left
the sole. By 21.2, the robot must recover from exactly the pushes whose capture point lies on the sole. It does not.
Run the tests, then find and fix what is wrong. The physics of the pendulum may be stepped with the explicit Euler
step as written (a 2 ms step is small enough).
""",
    r"""
SENSOR_PERIOD = 0.01           # the IMU board's period, in seconds

def balance(x0, v0, heel, toe, z_c, k=4.0, dt=0.002, seconds=3.0, g=9.81):
    raise NotImplementedError     # delete this line to start debugging the code below
    w = np.sqrt(g / z_c)
    centre = (heel + toe) / 2
    x, v, x_last = x0, v0, x0 - v0 * dt      # the reading one tick before the push ended
    xs, ps = [], []
    for _ in range(round(seconds / dt)):
        v_meas = (x - x_last) / SENSOR_PERIOD                # the velocity, from two position readings
        x_last = x
        xi = x + v_meas / w                                  # the measured capture point
        p_wish = xi + k * (xi - centre) / w                  # capture-point feedback
        p = min(max(p_wish, heel), toe)                      # the floor can only push inside the sole
        acceleration = w ** 2 * (x - p_wish)                 # the linear inverted pendulum
        x, v = x + dt * v, v + dt * acceleration
        xs.append(x)
        ps.append(p)
        if x > toe or x < heel:
            return np.array(xs), np.array(ps), True
    return np.array(xs), np.array(ps), False
""",
    r"""
def _tests(fn):
    heel, toe, z_c = -0.06, 0.12, 0.7
    w, centre = np.sqrt(9.81 / z_c), 0.03
    push = lambda frac: frac * (toe - centre) * w        # the speed that puts the capture point frac of the way
    got = fn(centre, push(0.5), heel, toe, z_c, 4.0, 0.002, 3.0)           # every setting passed: none is yours
    assert got is not None and len(got) == 3, "return (xs, ps, fell)"
    xs, ps, fell = np.asarray(got[0], dtype=float), np.asarray(got[1], dtype=float), bool(got[2])
    assert len(xs) == len(ps) == 1500 or fell, "one position and one ZMP per tick: 3 s at 2 ms is 1,500 ticks"
    assert not fell, "a push whose capture point lies halfway to the toes knocks the robot over; it should be absorbed"
    swing = np.ptp(xs[-500:])
    if swing > 1e-3 or abs(xs[-1] - centre) > 1e-3:
        raise AssertionError(
            f"a push whose capture point lies halfway to the toes: 3 s later the COM still swings by "
            f"{100 * swing:.1f} cm over the last second and is {100 * abs(xs[-1] - centre):.1f} cm from the sole's "
            "centre. Capture-point feedback with k = 4 should have brought it to rest above the centre within a second "
            "or so")
    for frac in (0.9, 0.97):
        xs, ps, fell = fn(centre, push(frac), heel, toe, z_c, 4.0, 0.002, 3.0)
        assert not fell, (f"a push whose capture point lies {100 * frac:.0f}% of the way to the toes knocks the robot "
                          "over: with the ZMP at the toes the capture point stops there and comes back, so this push "
                          "can be absorbed")
        assert abs(np.asarray(xs)[-1] - centre) < 1e-3, (
            f"after a push to {100 * frac:.0f}% the COM does not come to rest above the centre")
    for frac in (1.03, 1.5, 3.0):
        xs, ps, fell = fn(centre, push(frac), heel, toe, z_c, 4.0, 0.002, 3.0)
        ps = np.asarray(ps, dtype=float)
        assert ps.min() >= heel - 1e-12 and ps.max() <= toe + 1e-12, (
            "a ZMP outside the sole: the floor cannot push there")
        assert fell, (f"the robot survives a push whose capture point lies {frac:.2f} times as far as the toes. By "
                      "21.2 no ZMP inside the sole can stop that: the capture point runs away from the toes. What made "
                      "the simulated robot stay up?")
    xs, ps, fell = fn(centre, -push(0.8) * (centre - heel) / (toe - centre), heel, toe, z_c, 4.0, 0.002, 3.0)
    assert not fell and abs(np.asarray(xs)[-1] - centre) < 1e-3, (
        "a push backwards, 80% of the way to the heel, must be absorbed")
""",
    [r"""Take the symptoms one at a time, and for each ask what the controller **believes**: print, for the first few
ticks after the push, the true velocity `v`, the measured one and the capture point it computes. Is the push seen at
its true size?""",
     r"""The loop runs every `dt` = 2 ms, and each reading is differenced with the one before it, 2 ms earlier; the
division is by something else. Once the velocity is right, the robot survives everything, even pushes that 21.2 says
cannot be survived: look at which ZMP moves the simulated COM, and which one the floor can give.""",
     r"""Two lines: `v_meas = (x - x_last) / dt`, and `acceleration = w ** 2 * (x - p)` with the clipped `p`. A
simulation that lets the controller's wish act instead of what the floor can do will always look better than the
robot it is meant to predict."""],
    r"""
SENSOR_PERIOD = 0.01           # the IMU board's period, in seconds (not the control loop's)

def balance(x0, v0, heel, toe, z_c, k=4.0, dt=0.002, seconds=3.0, g=9.81):
    w = np.sqrt(g / z_c)
    centre = (heel + toe) / 2
    x, v, x_last = x0, v0, x0 - v0 * dt
    xs, ps = [], []
    for _ in range(round(seconds / dt)):
        v_meas = (x - x_last) / dt                           # readings one control tick apart: divide by dt
        x_last = x
        xi = x + v_meas / w
        p_wish = xi + k * (xi - centre) / w
        p = min(max(p_wish, heel), toe)
        acceleration = w ** 2 * (x - p)                      # the ZMP the floor can give moves the COM, not the wish
        x, v = x + dt * v, v + dt * acceleration
        xs.append(x)
        ps.append(p)
        if x > toe or x < heel:
            return np.array(xs), np.array(ps), True
    return np.array(xs), np.array(ps), False
""", "balance")
