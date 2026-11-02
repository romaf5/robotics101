"""Practice · Part 4 · Jacobians and inverse kinematics: six tasks, from closed-form IK within joint limits to an
elbow kept clear of an obstacle through the null space."""
from common import md, code, practice_cells

PART = 4
CELLS = []

CELLS.append(md(r"""
---
# Part 4 · Jacobians and inverse kinematics

**What Part 4 taught** (`01_geometry.ipynb`, Part 4): the 2-link arm has two closed-form solutions,
`ik_planar_2link(target, lengths, elbow=±1)`, or none outside its ring. The Jacobian $J(q)$ maps joint velocities
to hand velocities, column $i$ being what joint $i$ alone does to the hand (axis × lever arm, then the axis, for
the 6×n geometric `jacobian`, rows $v$ then $\omega$, world axes); it is a local map. Its singular values are the
half-lengths of the manipulability ellipse, and their product is the manipulability, $l_1 l_2 |\sin q_2|$ for
two links. IK iterates $q \leftarrow q + \Delta q$ with the damped least-squares step
$\Delta q = J^\top (J J^\top + \lambda^2 I)^{-1} e$, `pose_error` gives $e$ for a pose, and `ik_dls` adds a
limit on the error per step and joint limits by clipping. With seven joints for a six-number pose, the null-space
projector $I - J^{+}J$ moves the joints without moving the hand.

Conventions, as in the main notebook: joint angles in radians, measured counter-clockwise from the previous link;
`numeric_jacobian(f, q)` builds a Jacobian by central differences.
"""))

CELLS.append(code(r"""
from r101.geometry import exp_so3, log_so3, rotx, roty, rotz, rpy_to_R, R_to_rpy, make_T, wrap_angle
from r101.kinematics import (fk_planar, jacobian_planar, ik_planar_2link, numeric_jacobian, Chain, fk, jacobian,
                             pose_error, manipulability, ik_dls)
from r101.robots import PANDA_HOME, load_panda, panda_chain
"""))

# ------------------------------------------------------------------------------------------------------ P4.1
CELLS += practice_cells("P4.1", "Both answers, within the limits", 1, "implement",
    r"""
`ik_planar_2link` returns one of the two answers of 4.1, chosen by `elbow`, and knows nothing about joint limits.
A real arm has them. Write `ik_2link_within_limits(target, lengths, lower, upper)`, which returns **every**
answer the arm can actually use.

* **Receives** `target` (x, y), `lengths` (l1, l2), and the joint limits `lower`, `upper` (two numbers each, radians,
  `lower[i] <= upper[i]`; a range may lie anywhere, for instance from π to 3π).
* **Returns** a list of joint-angle arrays (0, 1 or 2 of them), each putting the tip on the target and each
  **named within the limits**: an angle and that angle plus a full turn are the same direction, and the limits
  decide which name is meant. When the two answers are the same configuration (the target on the edge of the
  workspace), list it once. An unreachable target gives an empty list.
""",
    r"""
def ik_2link_within_limits(target, lengths, lower, upper):
    # YOUR CODE HERE: return a list of arrays
    raise NotImplementedError
""",
    r"""
def _tests(fn):
    deg, L = np.deg2rad, np.array([1.0, 0.8])

    def run(target, lower, upper):
        got = fn(np.array(target, dtype=float), L, np.array(lower, dtype=float), np.array(upper, dtype=float))
        assert got is not None, "return a list of joint-angle arrays (an empty list when there is no answer)"
        got = [np.asarray(q, dtype=float) for q in got]
        for q in got:
            assert q.shape == (2,), f"each answer is two joint angles, got shape {q.shape}"
            assert np.allclose(fk_planar(q, L)[-1], target, atol=1e-9), (
                f"the answer {np.rad2deg(q).round(1)}° puts the tip at {fk_planar(q, L)[-1].round(3)}, not on the target {target}")
        return got

    target = [1.2, 0.9]
    free = run(target, [-np.pi, -np.pi], [np.pi, np.pi])
    assert len(free) == 2, f"with free joints a target inside the ring has two answers; got {len(free)}"
    assert not np.allclose(free[0], free[1]), "the two answers must be different configurations"
    elbow_one_way = run(target, [-np.pi, deg(0)], [np.pi, deg(150)])          # a human elbow: it bends one way
    assert len(elbow_one_way) == 1 and elbow_one_way[0][1] > 0, (
        f"with the elbow limited to 0..150°, only the answer that bends it positively is allowed; got "
        f"{[np.rad2deg(q).round(1).tolist() for q in elbow_one_way]}")
    q_up, q_down = ik_planar_2link(np.array(target), L, 1), ik_planar_2link(np.array(target), L, -1)
    shoulder = run(target, [deg(0), -np.pi], [deg(45), np.pi])            # the answers have q1 = 7.3° and 66.4°
    assert len(shoulder) == 1 and np.allclose(shoulder[0], q_up), (
        f"with the shoulder limited to 0..45° only one answer is allowed; got {[np.rad2deg(q).round(1).tolist() for q in shoulder]}")
    far = run([2.5, 0.0], [-np.pi, -np.pi], [np.pi, np.pi])
    assert far == [], "a target 2.5 m away is out of reach: return an empty list"
    # A shoulder whose range is named from 180° to 540°: the answer at -30° is named 330° there.
    target = fk_planar(deg([-30.0, 70.0]), L)[-1]
    got = run(target, [np.pi, -np.pi], [3 * np.pi, np.pi])
    names = [np.rad2deg(q).round(1).tolist() for q in got]
    assert len(got) == 2, f"both answers are allowed, once each is named within the shoulder's range 180..540°; got {names}"
    for q in got:
        assert np.pi - 1e-9 <= q[0] <= 3 * np.pi + 1e-9, (
            f"the shoulder angle {np.rad2deg(q[0]):.1f}° lies outside its range 180..540°: name it within the "
            "limits by adding or subtracting full turns")
    # On the edge of the workspace the two answers are one straight arm (lengths and target exact in binary).
    edge = fn(np.array([1.5, 0.0]), np.array([1.0, 0.5]), np.array([-np.pi, -np.pi]), np.array([np.pi, np.pi]))
    assert edge is not None and len(edge) == 1, (
        f"links (1, 0.5) and the target (1.5, 0) on the outer edge: the two answers coincide (a straight arm), so "
        f"list it once; got {None if edge is None else len(edge)}")
    narrow = run(target, [deg(-35), deg(65)], [deg(-25), deg(75)])
    assert len(narrow) == 1 and np.allclose(narrow[0], deg([-30.0, 70.0])), (
        f"limits around (-30°, 70°) allow that answer only; got {[np.rad2deg(q).round(1).tolist() for q in narrow]}")
    none = run(target, [deg(-20), -np.pi], [deg(20), np.pi])
    assert none == [], (f"with the shoulder limited to -20..20° neither answer is allowed; got "
                        f"{[np.rad2deg(q).round(1).tolist() for q in none]}")
""",
    [r"""`ik_planar_2link` gives both candidates (`elbow=+1` and `elbow=-1`). What is left is to decide, for each
candidate and each joint, whether some name of that angle (plus or minus whole turns) lies within the limits.""",
     r"""For a joint with limits `[lo, hi]`, the smallest name of angle `a` at or above `lo` is
`lo + (a - lo) % (2 * np.pi)`; the angle is allowed if that name is at most `hi`. Keep a candidate if both
joints are allowed, and skip one that equals a candidate you already kept.""",
     r"""Loop over `elbow in (1, -1)`; `q = ik_planar_2link(target, lengths, elbow)`; skip `None`; `named = lower +
(q - lower) % (2 * np.pi)`; keep it if `np.all(named <= upper)` and no kept answer `np.allclose` it."""],
    r"""
def ik_2link_within_limits(target, lengths, lower, upper):
    lower, upper = np.asarray(lower, dtype=float), np.asarray(upper, dtype=float)
    answers = []
    for elbow in (1, -1):
        q = ik_planar_2link(np.asarray(target, dtype=float), lengths, elbow)
        if q is None:
            return []                                         # out of reach: neither elbow helps
        named = lower + (q - lower) % (2 * np.pi)             # the smallest name of each angle at or above its limit
        if np.all(named <= upper) and not any(np.allclose(named, a) for a in answers):
            answers.append(named)
    return answers
""", "ik_2link_within_limits")

# ------------------------------------------------------------------------------------------------------ P4.2
CELLS += practice_cells("P4.2", "Three links, and the hand's direction", 2, "extend",
    r"""
A third link makes the planar arm redundant for a position, but not for a position **and** a direction of the
hand: three numbers for three joints. Extend the closed form of 4.1 to it. Write
`ik_planar_3link(target, phi, lengths, elbow=1)`.

* **Receives** `target` (x, y) for the tip, `phi` the direction of the last link measured from the base's x axis
  (radians, so the hand's direction is $q_1 + q_2 + q_3$), `lengths` (l1, l2, l3), and `elbow` (±1, as in
  `ik_planar_2link`, for the sign of $q_2$).
* **Returns** the joint angles (3,), each in $[-\pi, \pi)$, or `None` when no configuration reaches the target
  with that direction.

`ik_planar_2link` and `wrap_angle` are available. The tests check the tip and the hand's direction with
`fk_planar`, both elbows, and a point the hand can reach, but not pointing every way.
""",
    r"""
def ik_planar_3link(target, phi, lengths, elbow=1):
    target, lengths = np.asarray(target, dtype=float), np.asarray(lengths, dtype=float)
    # YOUR CODE HERE: return np.array([q1, q2, q3]) or None
    raise NotImplementedError
""",
    r"""
def _tests(fn):
    L = np.array([1.0, 0.8, 0.4])

    def direction(q):                                            # the last link's direction, from the x axis
        return float(np.sum(q))

    target, phi = np.array([1.1, 0.9]), np.deg2rad(30.0)
    got = fn(target, phi, L)
    assert got is not None, "this target can be reached with the hand at 30°: return the joint angles"
    got = np.asarray(got, dtype=float)
    assert got.shape == (3,), f"return three joint angles, got shape {got.shape}"
    tip = fk_planar(got, L)[-1]
    two_link = ik_planar_2link(target, L[:2], 1)
    if two_link is not None and np.allclose(got[:2], two_link):
        raise AssertionError("the first two joints put the end of link 2 on the target: the target is for the tip, "
                             "at the end of link 3. Find where link 3 must start (the wrist) first")
    wrist = target - L[2] * np.array([np.cos(phi), np.sin(phi)])
    wrong_wrist = ik_planar_2link(target + L[2] * np.array([np.cos(phi), np.sin(phi)]), L[:2], 1)
    if wrong_wrist is not None and np.allclose(got[:2], wrong_wrist):
        raise AssertionError("the wrist is on the wrong side: link 3 points along phi from the wrist to the tip, so "
                             "the wrist is the tip minus l3 times the direction")
    if np.isclose(got[2], phi) and not np.isclose(wrap_angle(direction(got) - phi), 0):
        raise AssertionError("q3 is the direction of link 3 from the x axis, but a joint angle is measured from the "
                             "previous link (3.1): q3 = phi - q1 - q2")
    assert np.allclose(fk_planar(got, L)[2], wrist), f"the wrist (end of link 2) should be at {wrist.round(3)}"
    assert np.allclose(tip, target, atol=1e-9), f"the tip lands at {tip.round(4)}, not on the target {target}"
    assert np.isclose(wrap_angle(direction(got) - phi), 0, atol=1e-9), (
        f"the hand points at {np.rad2deg(direction(got)):.1f}°, not at 30°")
    other = np.asarray(fn(target, phi, L, elbow=-1), dtype=float)
    assert np.allclose(fk_planar(other, L)[-1], target) and other[1] < 0 < got[1], (
        "elbow = +1 and -1 must give the two answers, with q2 > 0 and q2 < 0")
    rng = np.random.default_rng(0)
    for _ in range(10):
        q = rng.uniform(-np.pi, np.pi, 3)
        tip, phi = fk_planar(q, L)[-1], direction(q)
        for e in (1, -1):
            got = fn(tip, phi, L, elbow=e)
            assert got is not None, f"a reachable target and direction (from q = {np.rad2deg(q).round(0)}°) got None"
            got = np.asarray(got, dtype=float)
            assert np.all((got >= -np.pi) & (got < np.pi)), (
                f"each angle must lie in [-180°, 180°); got {np.rad2deg(got).round(1)}°: wrap them")
            assert np.allclose(fk_planar(got, L)[-1], tip, atol=1e-9) and np.isclose(wrap_angle(direction(got) - phi), 0)
    # 2.1 m away (the arm is 2.2 m long): reachable with the hand pointing outwards, not pointing back at the base.
    far = np.array([2.1, 0.0])
    assert fn(far, 0.0, L) is not None, "2.1 m along x with the hand pointing outwards (phi = 0) is reachable"
    assert fn(far, np.pi, L) is None, (
        "2.1 m along x with the hand pointing back at the base puts the wrist 2.5 m away, out of the first two "
        "links' reach: return None")
""",
    [r"""Fixing the hand's direction fixes link 3 entirely once you know where the tip is. Where must link 3 start?
From there on, the first two links are the 2-link problem of 4.1.""",
     r"""The wrist (the end of link 2) is at `target - l3 * (cos phi, sin phi)`. `ik_planar_2link(wrist, (l1, l2),
elbow)` gives $q_1, q_2$, or `None`; and since the angles add up in the plane, $q_3$ is what is left of
$\varphi$.""",
     r"""`q12 = ik_planar_2link(wrist, lengths[:2], elbow)`; return `None` if it is; otherwise
`wrap_angle(np.array([q12[0], q12[1], phi - q12[0] - q12[1]]))`."""],
    r"""
def ik_planar_3link(target, phi, lengths, elbow=1):
    target, lengths = np.asarray(target, dtype=float), np.asarray(lengths, dtype=float)
    wrist = target - lengths[2] * np.array([np.cos(phi), np.sin(phi)])   # link 3 ends on the target, pointing along phi
    q12 = ik_planar_2link(wrist, lengths[:2], elbow)                     # the 2-link problem of 4.1, for the wrist
    if q12 is None:
        return None
    return wrap_angle(np.array([q12[0], q12[1], phi - q12[0] - q12[1]]))  # the angles add up: q3 is what is left
""", "ik_planar_3link")

# ------------------------------------------------------------------------------------------------------ P4.3
CELLS += practice_cells("P4.3", "An IK that is slow, then lost", 2, "debug",
    r"""
A colleague wrote damped least-squares IK for the **position** of the Panda's hand only (orientation free), to
move the gripper above a cube. It never reaches its targets, and when a first fix makes it work, it takes several
times as many iterations as it should. The function below has **two bugs**. Delete its first line, run the tests,
and fix them.

* **Receives** a `Chain`, `p_target` (3 numbers, world frame), a start `q0`, and keyword arguments: the damping,
  the number of iterations allowed, the tolerance on the position error (m).
* **Returns** `(q, converged)`: the joint angles reached (within the joint limits) and whether the error fell below
  `tol`. It must not change `q0`.

The tests time it in iterations: the damped step of 4.4, done right, reaches every target here in about five.
""",
    r"""
def reach_position(chain, p_target, q0, damping=0.05, iters=10, tol=1e-5):
    raise NotImplementedError("delete this line, run the tests, then find and fix the two bugs below")
    q = np.clip(np.asarray(q0, dtype=float), chain.lower, chain.upper)
    J = jacobian(chain, q)[3:]                                     # the three rows that describe the hand's position
    for k in range(iters):
        e = p_target - fk(chain, q)[1][:3, 3]                      # from the hand to the target
        if np.linalg.norm(e) < tol:
            return q, True
        dq = J.T @ np.linalg.solve(J @ J.T + damping**2 * np.eye(3), e)
        q = np.clip(q + dq, chain.lower, chain.upper)
    return q, bool(np.linalg.norm(p_target - fk(chain, q)[1][:3, 3]) < tol)
""",
    r"""
def _tests(fn):
    model, data = load_panda()
    chain = panda_chain(model)
    p_home = fk(chain, PANDA_HOME)[1][:3, 3]
    q0 = PANDA_HOME.copy()
    result = fn(chain, p_home + [0.05, 0.02, -0.03], q0)
    assert result is not None and len(result) == 2, "return (q, converged)"
    q, ok = np.asarray(result[0], dtype=float), result[1]
    assert np.array_equal(q0, PANDA_HOME), "q0 was modified"
    near_error = np.linalg.norm(fk(chain, q)[1][:3, 3] - (p_home + [0.05, 0.02, -0.03]))
    assert near_error < 0.05, (
        f"for a target 6 cm from the hand, the hand ends {100 * near_error:.0f} cm from it: the IK makes things worse. "
        "Which rows of the 6 x 7 Jacobian describe how the hand's position moves (4.5)?")
    assert ok and near_error < 1e-5, f"a target 6 cm away is not reached in 10 iterations (error {near_error:.1e} m)"
    for offset in ([0.15, 0.2, -0.1], [-0.1, -0.3, 0.15], [0.2, -0.25, -0.2]):
        target = p_home + offset
        q, ok = fn(chain, target, PANDA_HOME)
        err = np.linalg.norm(fk(chain, np.asarray(q, dtype=float))[1][:3, 3] - target)
        slow, _ = fn(chain, target, PANDA_HOME, iters=100)
        slow_err = np.linalg.norm(fk(chain, np.asarray(slow, dtype=float))[1][:3, 3] - target)
        assert ok or slow_err > 1e-5, (
            f"a target {100 * np.linalg.norm(offset):.0f} cm away is reached, but not in 10 iterations (error after 10: "
            f"{err:.1e} m). The step uses a Jacobian: does it describe the arm where it is now, or where it started?")
        assert ok and err < 1e-5, f"a target {100 * np.linalg.norm(offset):.0f} cm away is not reached (error {err:.1e} m)"
        assert np.all(q >= chain.lower) and np.all(q <= chain.upper), "the answer violates a joint limit"
    rng = np.random.default_rng(0)
    for _ in range(10):
        q_goal = np.clip(PANDA_HOME + rng.uniform(-0.6, 0.6, 7), chain.lower, chain.upper)
        target = fk(chain, q_goal)[1][:3, 3]
        q, ok = fn(chain, target, PANDA_HOME)
        assert ok, f"a reachable target {100 * np.linalg.norm(target - p_home):.0f} cm from home is not reached"
""",
    [r"""Delete the first line and run the tests: the first failure is that the hand does not even approach a target
6 cm away. Look at the Jacobian the code builds. What do its six rows mean, in order (4.5)?""",
     r"""Rows 0-2 of `jacobian` are the hand's linear velocity, rows 3-5 its angular velocity: the code takes the
wrong three. Once that is fixed, the IK works but slowly: the Jacobian is computed once, at the start, and 4.2
showed it is a local map that changes as the arm moves.""",
     r"""`J = jacobian(chain, q)[:3]`, and move that line inside the loop, after the error is computed, so that every
step uses the Jacobian of the current pose."""],
    r"""
def reach_position(chain, p_target, q0, damping=0.05, iters=10, tol=1e-5):
    q = np.clip(np.asarray(q0, dtype=float), chain.lower, chain.upper)
    for k in range(iters):
        e = p_target - fk(chain, q)[1][:3, 3]                      # from the hand to the target
        if np.linalg.norm(e) < tol:
            return q, True
        J = jacobian(chain, q)[:3]       # bug 1: rows 0-2 (linear velocity); bug 2: recomputed at every pose (4.2)
        dq = J.T @ np.linalg.solve(J @ J.T + damping**2 * np.eye(3), e)
        q = np.clip(q + dq, chain.lower, chain.upper)
    return q, bool(np.linalg.norm(p_target - fk(chain, q)[1][:3, 3]) < tol)
""", "reach_position")

# ------------------------------------------------------------------------------------------------------ P4.4
CELLS += practice_cells("P4.4", "The Jacobian of roll, pitch and yaw", 3, "derive and verify",
    r"""
A teleoperation interface sends the hand's target as a position and **roll, pitch, yaw** (the convention of
2.4, $R = R_z(\text{yaw})\,R_y(\text{pitch})\,R_x(\text{roll})$), and wants to know how fast those six numbers
change with the joints. That matrix is the **analytic Jacobian**: the derivative of $(p, \text{roll}, \text{pitch},
\text{yaw})$ with respect to $q$. Its top three rows are the geometric Jacobian's; its bottom three are not
$\omega$. Derive how to get them from `jacobian` and the rate map $E$ of 2.4, then write
`analytic_jacobian(chain, q)`.

* **Receives** a `Chain` and joint angles `q`.
* **Returns** the 6×n matrix whose rows are the rates of x, y, z, roll, pitch and yaw (as `R_to_rpy` names them)
  per unit of each joint's rate.

The tests compare it with finite differences of `R_to_rpy(fk(...))` on the Panda. `numeric_jacobian` is disabled
while your function runs: derive it. Afterwards, compare the two Jacobians near a pitch of 90°.
""",
    r"""
def analytic_jacobian(chain, q):
    q = np.asarray(q, dtype=float)
    J = jacobian(chain, q)                          # the geometric Jacobian: rows v (3), then omega (3), world axes
    # YOUR CODE HERE: return the 6 x n analytic Jacobian
    raise NotImplementedError
""",
    r"""
def _tests(fn):
    import r101.kinematics as K
    model, data = load_panda()
    chain = panda_chain(model)
    q = np.array([-0.6, 0.6, 0.2, -1.6, 1.1, 0.8, 1.2])             # the hand at roll -66°, pitch 59°, yaw 47°

    def pose_numbers(x):
        T = fk(chain, x)[1]
        return np.concatenate([T[:3, 3], R_to_rpy(T[:3, :3])])

    want = numeric_jacobian(pose_numbers, q)

    def forbidden(*args, **kwargs):
        raise AssertionError("numeric_jacobian is disabled here: derive the analytic Jacobian from jacobian and E")

    saved, K.numeric_jacobian = K.numeric_jacobian, forbidden
    globals_saved = globals().get("numeric_jacobian")
    globals()["numeric_jacobian"] = forbidden
    try:
        got = fn(chain, q)
    finally:
        K.numeric_jacobian = saved
        globals()["numeric_jacobian"] = globals_saved
    assert got is not None, "return the 6 x n analytic Jacobian"
    got = np.asarray(got, dtype=float)
    assert got.shape == (6, 7), f"return one row per pose number and one column per joint, (6, 7); got {got.shape}"
    J = jacobian(chain, q)
    assert np.allclose(got[:3], J[:3], atol=1e-6), "the top three rows are the hand position's, as in jacobian"
    # The rows of rpy rates are some 3 x 3 matrix times the rows of omega: A from the finite differences, M from yours.
    A = want[3:] @ np.linalg.pinv(J[3:])
    M = got[3:] @ np.linalg.pinv(J[3:])
    R = fk(chain, q)[1][:3, :3]
    if np.allclose(M, np.eye(3), atol=1e-6):
        raise AssertionError("rows 3-5 are the angular velocity omega of the geometric Jacobian. Roll, pitch and yaw "
                             "change at other rates: 2.4's E maps their rates to omega, so you need the other way")
    if np.allclose(M, np.linalg.inv(A), atol=1e-5):
        raise AssertionError("E maps the angle rates to omega (2.4): to go from omega to the angle rates, solve with "
                             "E (np.linalg.solve(E, ...)) instead of multiplying by it")
    if np.allclose(M, A @ R.T, atol=1e-5):
        raise AssertionError("omega was turned into the hand's own axes first: E, like the geometric Jacobian, works "
                             "in world axes")
    if np.allclose(M, A[::-1], atol=1e-5):
        raise AssertionError("the rows are in the wrong order: roll, then pitch, then yaw, as R_to_rpy returns them")
    assert np.allclose(got[3:], want[3:], atol=1e-5), (
        f"rows 3-5 differ from finite differences of R_to_rpy by up to {np.abs(got[3:] - want[3:]).max():.1e}")
    for q in ([0.3, -0.2, 0.4, -1.9, 0.6, 1.4, -0.7], [-1.0, 0.2, -0.3, -2.4, -0.4, 2.1, 0.9]):
        q = np.array(q)
        r = R_to_rpy(fk(chain, q)[1][:3, :3])
        if np.all(np.abs(r[[0, 2]]) < 2.8):                           # away from the +-180° seam of roll and yaw
            assert np.allclose(fn(chain, q), numeric_jacobian(pose_numbers, q), atol=1e-5), "wrong at another pose"
""",
    [r"""Rows 3-5 of `jacobian` give $\omega$, the hand's angular velocity in world axes. Section 2.4 had the matrix
that links $\omega$ to the rates of roll, pitch and yaw, and which way round it goes.""",
     r"""$\omega = E\,(\dot{\text{roll}}, \dot{\text{pitch}}, \dot{\text{yaw}})$ with $E = [\,R_z R_y\,\hat x,\ R_z\,\hat y,
\ \hat z\,]$ evaluated at the hand's current angles (`R_to_rpy` of its rotation). With $\omega = J_\omega\,\dot q$,
the angle rates are $E^{-1} J_\omega\,\dot q$.""",
     r"""`roll, pitch, yaw = R_to_rpy(fk(chain, q)[1][:3, :3])`; build `E` with `np.column_stack`; return
`np.vstack([J[:3], np.linalg.solve(E, J[3:])])`. Near a pitch of 90° E is nearly singular, and the bottom rows blow
up: the reason controllers use the geometric Jacobian."""],
    r"""
def analytic_jacobian(chain, q):
    q = np.asarray(q, dtype=float)
    J = jacobian(chain, q)                          # the geometric Jacobian: rows v (3), then omega (3), world axes
    roll, pitch, yaw = R_to_rpy(fk(chain, q)[1][:3, :3])
    x, y, z = np.eye(3)
    E = np.column_stack([rotz(yaw) @ roty(pitch) @ x, rotz(yaw) @ y, z])   # 2.4: omega = E @ (rpy rates)
    return np.vstack([J[:3], np.linalg.solve(E, J[3:])])                    # so the rpy rates are E^-1 @ omega
""", "analytic_jacobian")

# ------------------------------------------------------------------------------------------------------ P4.5
CELLS += practice_cells("P4.5", "How much area does the arm cover?", 3, "derive and verify",
    r"""
In 4.3 the manipulability of the 2-link arm was the area of its ellipse up to a constant: a small patch of joint
space $dq_1\,dq_2$ is carried to a patch of the plane of area $|\det J|\,dq_1\,dq_2$. Add the patches up and you
have the **area of the workspace**, joint limits included. Derive it in closed form for the 2-link arm, then write
`workspace_area(lengths, q1_range, q2_range)`.

* **Receives** `lengths` (l1, l2); `q1_range = (a, b)` with $b - a \le 2\pi$; `q2_range = (c, d)` with
  $0 \le c < d \le \pi$ (one side of the elbow only, so that no point of the plane is reached twice).
* **Returns** the area, in m², of the set of points the tip reaches.

The tests estimate each area by throwing 400,000 random points and checking which the arm can reach (with the
closed form of 4.1). The same fact explains the crowding of 3.5: uniform samples of joint space land with a
density proportional to $1/|\det J|$, densest where the arm is stretched or folded.
""",
    r"""
def workspace_area(lengths, q1_range, q2_range):
    (l1, l2), (a, b), (c, d) = lengths, q1_range, q2_range
    # YOUR CODE HERE: a formula
    raise NotImplementedError
""",
    r"""
def _tests(fn):
    rng = np.random.default_rng(0)

    def monte_carlo(lengths, q1_range, q2_range, n=400_000):    # the share of random points the arm can reach
        l1, l2 = lengths
        R = l1 + l2
        p = rng.uniform(-R, R, (n, 2))
        cos_q2 = (np.sum(p**2, axis=1) - l1**2 - l2**2) / (2 * l1 * l2)
        inside = np.abs(cos_q2) <= 1
        q2 = np.arccos(np.clip(cos_q2, -1, 1))                  # the elbow on the side 0..pi: one answer per point
        q1 = np.arctan2(p[:, 1], p[:, 0]) - np.arctan2(l2 * np.sin(q2), l1 + l2 * np.cos(q2))
        a, b = q1_range
        q1 = a + (q1 - a) % (2 * np.pi)                          # named within the shoulder's range, if possible
        ok = inside & (q2 >= q2_range[0]) & (q2 <= q2_range[1]) & (q1 <= b)
        return ok.mean() * (2 * R) ** 2

    got = fn((1.0, 0.8), (0.0, np.pi / 2), (np.pi / 3, 2.5))
    assert got is not None, "return the area, one number in square metres"
    cases = [((1.0, 0.8), (0.0, np.pi / 2), (np.pi / 3, 2.5)), ((0.6, 1.1), (-2.0, 1.5), (0.2, 1.2)),
             ((1.0, 0.5), (-np.pi, np.pi), (0.5, 2.0)), ((0.9, 0.9), (0.3, 2.3), (0.0, np.pi))]
    # Particular mistakes, each recognised by the area it gives in each case (worked out offline):
    # the whole ring between the two radii, sines where the integral has cosines, the middle patch times the range.
    wrong = [(6.540261158, -0.336217342, 1.788230567), (2.561578142, 1.694084134, 1.488142858),
             (None, 1.350482366, 4.471984663), (10.178760198, 0.0, 5.089380099)]
    for (lengths, q1_range, q2_range), (ring, sines, middle) in zip(cases, wrong):
        got = float(np.asarray(fn(lengths, q1_range, q2_range)).squeeze())
        if ring is not None and np.isclose(got, ring):
            raise AssertionError("that is the whole ring between the two radii: the shoulder's range covers only part "
                                 "of a turn")
        if np.isclose(got, sines) and not np.isclose(sines, 0.0):
            raise AssertionError("the patch area grows with |det J| = l1 l2 |sin q2|: integrate the sine over q2, "
                                 "and mind what the integral of a sine is")
        if np.isclose(got, middle):
            raise AssertionError("that is the patch area at the middle of the range times the range: |det J| changes "
                                 "across the range, so integrate it")
    got = float(np.asarray(fn((1.0, 0.8), (-np.pi, np.pi), (0.0, np.pi))).squeeze())
    ring = np.pi * (1.8**2 - 0.2**2)
    assert np.isclose(got, ring, rtol=1e-9), (
        f"with free joints the tip covers the ring from 0.2 to 1.8 m, of area {ring:.4f} m²; got {got:.4f}")
    for lengths, q1_range, q2_range in cases:
        got = float(np.asarray(fn(lengths, q1_range, q2_range)).squeeze())
        estimate = monte_carlo(lengths, q1_range, q2_range)
        assert abs(got - estimate) < 0.015 * estimate, (
            f"lengths {lengths}, q1 in {np.round(q1_range, 2)}, q2 in {np.round(q2_range, 2)}: random points estimate "
            f"{estimate:.4f} m², you return {got:.4f} m²")
""",
    [r"""The area is $\int\!\!\int |\det J|\,dq_1\,dq_2$ over the joint ranges, because every point is reached once
(one side of the elbow). What is $\det J$ for the 2-link arm? (4.3 printed its absolute value next to the
manipulability.)""",
     r"""$|\det J| = l_1 l_2 |\sin q_2|$, which does not depend on $q_1$. So the double integral is the shoulder's
range times $l_1 l_2 \int_c^d \sin q_2\,dq_2$.""",
     r"""$\int_c^d \sin q_2\,dq_2 = \cos c - \cos d$, so the area is $(b - a)\,l_1 l_2\,(\cos c - \cos d)$. For free
joints, $2\pi \cdot l_1 l_2 \cdot 2 = \pi\big((l_1+l_2)^2 - (l_1-l_2)^2\big)$: the ring."""],
    r"""
def workspace_area(lengths, q1_range, q2_range):
    (l1, l2), (a, b), (c, d) = lengths, q1_range, q2_range
    # area = integral of |det J| = l1 l2 sin(q2) over the ranges (each point is reached once: one side of the elbow)
    return (b - a) * l1 * l2 * (np.cos(c) - np.cos(d))
""", "workspace_area")

# ------------------------------------------------------------------------------------------------------ P4.6
CELLS += practice_cells("P4.6", "Keep the elbow clear", 3, "extend",
    r"""
Section 4.6 used the Panda's spare degree of freedom to lean towards a posture. Use it for something a robot
needs every day: **keep the elbow away from an obstacle while the hand holds still**. Write
`elbow_clear(chain, q, T_hold, obstacle, steps=40, gain=0.2)`.

* **Receives** a 7-joint `Chain`, a start `q` with the hand at the pose `T_hold`, the `obstacle` (a point, world
  frame), the number of `steps`, and a `gain`.
* At every step: take the joint move that increases the elbow's distance from the obstacle fastest, scaled by
  `gain`; keep only what does not move the hand; correct the small drift of the hand; apply. The **elbow** is the
  origin of joint 4's frame, `fk(chain, q)[0][3][:3, 3]`. Stop early if a step would take a joint past its limit.
* **Returns** the configurations visited, an array of shape `(k + 1, 7)` starting with `q`.

The tests put an obstacle 12 cm from the Panda's elbow at home and require that the hand stays within 0.5 mm
and 0.05° of `T_hold` at every configuration, and that the elbow ends at least 10 cm further away.
""",
    r"""
def elbow_clear(chain, q, T_hold, obstacle, steps=40, gain=0.2):
    q = np.array(q, dtype=float)
    visited = [q.copy()]
    # YOUR CODE HERE: up to `steps` steps; append each new configuration to visited
    raise NotImplementedError
""",
    r"""
def _tests(fn):
    model, data = load_panda()
    chain = panda_chain(model)
    T_home = fk(chain, PANDA_HOME)[1]
    elbow = lambda q: fk(chain, q)[0][3][:3, 3]
    for offset in ([0.0, 0.12, 0.0], [0.05, -0.1, 0.05]):
        obstacle = elbow(PANDA_HOME) + offset
        got = fn(chain, PANDA_HOME, T_home, obstacle)
        assert got is not None, "return the configurations visited, an array of shape (k + 1, 7)"
        got = np.asarray(got, dtype=float)
        assert got.ndim == 2 and got.shape[1] == 7 and len(got) >= 2, f"return a (k + 1, 7) array; got shape {got.shape}"
        assert np.allclose(got[0], PANDA_HOME), "the first configuration is the start q"
        assert np.all(got >= chain.lower - 1e-12) and np.all(got <= chain.upper + 1e-12), "a joint went past its limit"
        moved = np.array([np.linalg.norm(fk(chain, x)[1][:3, 3] - T_home[:3, 3]) for x in got])
        turned = np.array([np.linalg.norm(log_so3(fk(chain, x)[1][:3, :3] @ T_home[:3, :3].T)) for x in got])
        dist = np.array([np.linalg.norm(elbow(x) - obstacle) for x in got])
        if dist[-1] < dist[0]:
            raise AssertionError(f"the elbow moved towards the obstacle ({dist[0]:.3f} m -> {dist[-1]:.3f} m): the "
                                 "gradient of the distance points away from it, (p_elbow - obstacle) / distance")
        if moved.max() > 2e-3 and turned.max() > np.deg2rad(0.3):
            raise AssertionError(f"the hand moved by up to {1000 * moved.max():.1f} mm and turned by "
                                 f"{np.rad2deg(turned.max()):.2f}°: the elbow's joint move has to be projected into "
                                 "the null space of the hand's Jacobian, (I - J+ J) z, so that it moves nothing at the hand")
        if turned.max() > np.deg2rad(0.05) and moved.max() < 5e-4:
            raise AssertionError(f"the hand's position held but its orientation turned by {np.rad2deg(turned.max()):.2f}°: "
                                 "the null space must be that of the full 6 x 7 Jacobian, position and orientation")
        assert moved.max() < 5e-4 and turned.max() < np.deg2rad(0.05), (
            f"the hand drifted by up to {1000 * moved.max():.2f} mm and {np.rad2deg(turned.max()):.3f}°: a null-space "
            "step holds the hand still only to first order. At every step add the correction of 4.6, J+ e with "
            "e = pose_error(hand, T_hold)")
        assert dist[-1] > dist[0] + 0.1, (
            f"the elbow ends only {100 * (dist[-1] - dist[0]):.1f} cm further from the obstacle (required: 10 cm)")
""",
    [r"""Three pieces, each from 4.6 or 4.4: a wish for the joints (move the elbow away), a projection that removes
the part of the wish that would move the hand, and a correction that pulls the hand back where it drifted. The
wish is a gradient: of the elbow's distance from the obstacle, with respect to $q$.""",
     r"""With $J_e$ the 3×7 Jacobian of the elbow point (`numeric_jacobian(lambda x: fk(chain, x)[0][3][:3, 3], q)`)
and $d = p_e - o$, the gradient of $|d|$ is $J_e^\top d / |d|$. With $J$ the hand's 6×7 `jacobian`,
$N = I - J^{+}J$ (`np.linalg.pinv`) removes what moves the hand, and $J^{+} e$, with
$e$ = `pose_error(fk(chain, q)[1], T_hold)`, removes the drift.""",
     r"""Each step: `dq = N @ (gain * grad) + np.linalg.pinv(J) @ e`; `q_next = q + dq`; stop (`break`) if any
joint of `q_next` is outside `chain.lower`/`chain.upper`; otherwise `q = q_next` and append it. Return
`np.array(visited)`."""],
    r"""
def elbow_clear(chain, q, T_hold, obstacle, steps=40, gain=0.2):
    q = np.array(q, dtype=float)
    visited = [q.copy()]
    elbow = lambda x: fk(chain, x)[0][3][:3, 3]                     # the origin of joint 4's frame
    for _ in range(steps):
        J = jacobian(chain, q)                                      # the hand: 6 x 7
        J_pinv = np.linalg.pinv(J)
        d = elbow(q) - obstacle
        grad = numeric_jacobian(elbow, q).T @ d / np.linalg.norm(d)  # the joint move that pushes the elbow away fastest
        e = pose_error(fk(chain, q)[1], T_hold)
        # the wish, projected so that it moves nothing at the hand, plus the correction of the hand's drift
        dq = (np.eye(len(q)) - J_pinv @ J) @ (gain * grad) + J_pinv @ e
        q_next = q + dq
        if np.any(q_next < chain.lower) or np.any(q_next > chain.upper):
            break                                                   # clipping would break the null space: stop
        q = q_next
        visited.append(q.copy())
    return np.array(visited)
""", "elbow_clear")
