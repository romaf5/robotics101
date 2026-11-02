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
from r101.geometry import exp_so3, log_so3, rotx, roty, rotz, make_T, wrap_angle, quat_from_R, quat_mul
from r101.kinematics import (fk_planar, jacobian_planar, ik_planar_2link, numeric_jacobian, Chain, fk, jacobian,
                             pose_error, manipulability, ik_dls)
from r101.robots import PANDA_HOME, load_panda, panda_chain
"""))

# ------------------------------------------------------------------------------------------------------ P4.1
CELLS += practice_cells("P4.1", "Three links, and the hand's direction", 1, "extend",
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
    assert got is not None, (
        "this target can be reached with the hand at 30°: return the joint angles. (Where is the wrist: link 3 points "
        "along phi from the wrist to the tip?)")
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

# ------------------------------------------------------------------------------------------------------ P4.2
CELLS += practice_cells("P4.2", "Both answers, within the limits", 2, "implement",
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

The tests time it in iterations, passing `iters=10` and counting the calls of `fk`: the damped step of 4.4, done
right, reaches every target here in about five. Keep the signature as it is.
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
    import inspect
    import r101.kinematics as K
    model, data = load_panda()
    chain = panda_chain(model)
    p_home = fk(chain, PANDA_HOME)[1][:3, 3]
    iters = inspect.signature(fn).parameters.get("iters")
    assert iters is not None and iters.default == 10, (
        "keep the signature as it was given, iters=10 included: the bugs are elsewhere, and the tests count the IK's "
        "iterations")
    calls = [0]

    def counted_fk(*args, **kwargs):
        calls[0] += 1
        return K.fk(*args, **kwargs)

    def run(target, start, iters=10):                           # every call says how many iterations it allows
        had, saved = "fk" in globals(), globals().get("fk")
        calls[0] = 0
        globals()["fk"] = counted_fk
        try:
            result = fn(chain, target, start, iters=iters)
        finally:
            if had:
                globals()["fk"] = saved
            else:
                del globals()["fk"]
        assert result is not None and len(result) == 2, "return (q, converged)"
        assert calls[0] <= 2 * iters + 2, (
            f"with iters={iters} your function evaluated fk {calls[0]} times, more than twice per iteration allowed: "
            "keep to `iters` iterations (one fk per iteration does it), the bugs are elsewhere")
        return np.asarray(result[0], dtype=float), result[1]

    q0 = PANDA_HOME.copy()
    q, ok = run(p_home + [0.05, 0.02, -0.03], q0)
    assert np.array_equal(q0, PANDA_HOME), "q0 was modified"
    near_error = np.linalg.norm(fk(chain, q)[1][:3, 3] - (p_home + [0.05, 0.02, -0.03]))
    assert near_error < 0.05, (
        f"for a target 6 cm from the hand, the hand ends {100 * near_error:.0f} cm from it: the IK makes things worse. "
        "Which rows of the 6 x 7 Jacobian describe how the hand's position moves (4.5)?")
    assert ok and near_error < 1e-5, f"a target 6 cm away is not reached in 10 iterations (error {near_error:.1e} m)"
    for offset in ([0.15, 0.2, -0.1], [-0.1, -0.3, 0.15], [0.2, -0.25, -0.2]):
        target = p_home + offset
        q, ok = run(target, PANDA_HOME)
        err = np.linalg.norm(fk(chain, q)[1][:3, 3] - target)
        slow, _ = run(target, PANDA_HOME, iters=100)
        slow_err = np.linalg.norm(fk(chain, slow)[1][:3, 3] - target)
        assert ok or slow_err > 1e-5, (
            f"a target {100 * np.linalg.norm(offset):.0f} cm away is reached, but not in 10 iterations (error after 10: "
            f"{err:.1e} m). The step uses a Jacobian: does it describe the arm where it is now, or where it started?")
        assert ok and err < 1e-5, f"a target {100 * np.linalg.norm(offset):.0f} cm away is not reached (error {err:.1e} m)"
        assert np.all(q >= chain.lower) and np.all(q <= chain.upper), "the answer violates a joint limit"
    rng = np.random.default_rng(0)
    for _ in range(10):
        q_goal = np.clip(PANDA_HOME + rng.uniform(-0.6, 0.6, 7), chain.lower, chain.upper)
        target = fk(chain, q_goal)[1][:3, 3]
        q, ok = run(target, PANDA_HOME)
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
CELLS += practice_cells("P4.4", "The rate of the hand's quaternion", 3, "derive and verify",
    r"""
An orientation filter, a trajectory optimiser or a network that predicts orientations works with the hand's
**quaternion**, and needs its derivative with respect to the joints: a 4×n matrix that `jacobian` does not give and
Part 4 never wrote. Derive it on paper from the geometric Jacobian, then write `quaternion_jacobian(chain, q)`.

* **Receives** a `Chain` and joint angles `q`.
* **Returns** the 4×n matrix $\partial \mathbf q / \partial q$ of the hand's quaternion
  $\mathbf q$ = `quat_from_R(fk(chain, q)[1][:3, :3])` (`[w, x, y, z]`, with $w \ge 0$): column $i$ is the rate of
  its four numbers when joint $i$ alone turns at 1 rad/s.

What you have: rows 3-5 of `jacobian` give the hand's angular velocity $\omega$, in world axes; a small turn by the
rotation vector $\delta$, in world axes, takes the orientation $R$ to $\exp(\delta)\,R$ (2.3); the quaternion of a
turn by the angle $\theta$ about the unit axis $\hat u$ is $[\cos\frac{\theta}{2},\ \sin\frac{\theta}{2}\,\hat u]$,
and `quat_mul` composes quaternions.

The tests compare your matrix with finite differences of the quaternion on the Panda. They disable
`numeric_jacobian` and watch your code, by whatever name it calls the tools, for the marks of a difference: `fk` at
joint angles a small step away from `q`, `quat_from_R` of an orientation a small turn away from the hand's, `exp_so3`
more than three times by angles other than the joint angles. Derive it. One of their poses holds the hand at a pitch
of 90°, where roll, pitch and yaw lock (2.4): see whether anything goes wrong there.
""",
    r"""
def quaternion_jacobian(chain, q):
    q = np.asarray(q, dtype=float)
    J = jacobian(chain, q)                          # the geometric Jacobian: rows v (3), then omega (3), world axes
    # YOUR CODE HERE: return the 4 x n Jacobian of the hand's quaternion
    raise NotImplementedError
""",
    r"""
def _tests(fn):
    import sys
    import r101.kinematics as K, r101.geometry as G
    model, data = load_panda()
    chain = panda_chain(model)
    hand_quat = lambda x: quat_from_R(fk(chain, x)[1][:3, :3])
    poses = [np.array([-0.6, 0.6, 0.2, -1.6, 1.1, 0.8, 1.2]), np.array([0.3, -0.2, 0.4, -1.9, 0.6, 1.4, -0.7]),
             np.array([0.305136, -0.774945, 0.223602, -2.688224, -2.075276, 2.609613, -0.041575])]  # pitch 90°
    wants = [numeric_jacobian(hand_quat, q) for q in poses]     # finite differences, before your function runs
    watched = {K.fk.__code__: "fk", G.quat_from_R.__code__: "quat_from_R", G.exp_so3.__code__: "exp_so3",
               K.numeric_jacobian.__code__: "numeric_jacobian"}
    count, first, here = dict.fromkeys(watched.values(), 0), {}, {}     # here: q and the hand's R while yours runs

    def stepped(name, frame):              # fk at joint angles a small step from q: how far, joint by joint (mod 2 pi);
        try:                               # quat_from_R of an R a small turn from the hand's: by what angle; else None
            if name == "fk":
                x = np.asarray(frame.f_locals["q"], dtype=float)
                off = np.abs((x - here["q"] + np.pi) % (2 * np.pi) - np.pi)
                return off if 1e-12 < off.max() < 0.5 else None    # not q itself, and near enough to difference
            M, R = np.asarray(frame.f_locals["R"], dtype=float), here["R"]
            if min(np.abs(M - R).max(), np.abs(M - R.T).max()) <= 1e-12:
                return None                # the hand's own orientation, or its inverse
            turn = 2 * np.arcsin(min(1.0, np.linalg.norm(M - R) / np.sqrt(8)))
            return turn if turn < 0.5 else None        # only a small turn away from the hand's makes a difference
        except Exception:                  # no joint angles or no 3 x 3 matrix: fk and quat_from_R will say so
            return None

    def joint_turn(frame):                 # exp_so3 turning by a joint angle itself (mod 2 pi, either sign), as fk
        try:                               # rebuilt by hand does; a complex angle never is one
            w = np.asarray(frame.f_locals["w"])
            if np.iscomplexobj(w) and np.any(w.imag != 0):
                return False
            x, g = np.linalg.norm(np.asarray(w.real, dtype=float)), here["q"]
            off = np.minimum(np.abs((x - g + np.pi) % (2 * np.pi) - np.pi),
                             np.abs((x + g + np.pi) % (2 * np.pi) - np.pi))
            return bool(np.any(off <= 1e-12))
        except Exception:                  # no rotation vector: counted, as every other exp_so3 call
            return False

    def tally(frame, event, arg):          # a call of a watched tool made by your code (not inside r101), any name
        if event == "call" and frame.f_code in watched and frame.f_back is not None and \
                not frame.f_back.f_globals.get("__name__", "").startswith("r101"):
            name = watched[frame.f_code]
            if name in ("fk", "quat_from_R"):
                away = stepped(name, frame)
                if away is None:
                    return                 # fk at q, quat_from_R of the hand's orientation: no difference there
                first.setdefault(name, away)
            elif name == "exp_so3" and joint_turn(frame):
                return                     # a turn by one of the joint angles: fk's own step, not a difference
            count[name] += 1

    def forbidden(*args, **kwargs):
        raise AssertionError("numeric_jacobian is disabled here: derive the quaternion's rate from jacobian's omega")

    def call(q):                                          # your function, numeric_jacobian disabled, its calls watched
        had, saved = "numeric_jacobian" in globals(), (K.numeric_jacobian, globals().get("numeric_jacobian"))
        K.numeric_jacobian = globals()["numeric_jacobian"] = forbidden
        count.update(dict.fromkeys(count, 0))
        first.clear()
        here.update(q=np.asarray(q, dtype=float), R=K.fk(chain, q)[1][:3, :3])
        profile = sys.getprofile()
        sys.setprofile(tally)
        try:
            return fn(chain, q)
        finally:
            sys.setprofile(profile)
            K.numeric_jacobian = saved[0]
            if had:
                globals()["numeric_jacobian"] = saved[1]
            else:
                del globals()["numeric_jacobian"]

    got = call(poses[0])
    assert got is not None, "return the 4 x n matrix"
    got = np.asarray(got, dtype=float)
    assert got.shape == (4, 7), f"four rows (w, x, y, z) and one column per joint: (4, 7); got {got.shape}"
    if count["numeric_jacobian"]:
        raise AssertionError("numeric_jacobian is disabled here, by any name: derive the quaternion's rate from "
                             "jacobian's omega")
    many = lambda n, thing: f"a {thing}" if n == 1 else f"{n} {thing}s"
    over = []                                             # only the tools that look like a difference, each once
    if count["fk"]:
        off = first["fk"]
        moved = np.flatnonzero(off > 1e-12)
        how = (f"joint {moved[0] + 1} moved by {off[moved[0]]:.0e}" if len(moved) == 1 else
               f"{len(moved)} joints moved, by up to {off.max():.0e}")
        over.append(f"called fk at {many(count['fk'], 'configuration')} a small step away from the q it was given "
                    f"(the first with {how})")
    if count["quat_from_R"]:
        over.append(f"took quat_from_R of {many(count['quat_from_R'], 'orientation')} a small turn away from the "
                    f"hand's (the first {first['quat_from_R']:.0e} rad away)")
    if count["exp_so3"] > 3:
        over.append(f"called exp_so3 {count['exp_so3']} times by angles other than the joint angles")
    if over:
        raise AssertionError(f"your function {', '.join(over[:-1]) + ' and ' if len(over) > 1 else ''}{over[-1]}: "
                             "that suggests finite differences, a small step and a difference quotient, not a "
                             "derivation. One fk at q, for the hand's quaternion, and one jacobian, for omega, are "
                             "all it needs")
    want = wants[0]
    if np.allclose(got, 2 * want, atol=1e-5):
        raise AssertionError("twice too large: a quaternion holds half the angle it turns by, so its rate is half "
                             "of what the angle's rate alone would suggest")
    # Particular mistakes, each recognised by the first column it gives at this pose (worked out offline).
    if np.allclose(got[:, 0], [-0.268793366, 0.096630465, 0.29887147, 0.281226819], atol=1e-6):
        raise AssertionError("omega multiplies the quaternion on the wrong side: omega in world axes, like the turn "
                             "exp(delta) R, goes on the left, [0, omega] (x) q; on the right it would have to be "
                             "written in the hand's own axes")
    if np.allclose(got[:, 0], [-0.039208635, 0.148039949, 0.135164441, 0.157036741], atol=1e-6):
        raise AssertionError("that uses rows 0-2 of jacobian, the hand's linear velocity: the turn is rows 3-5, omega")
    q_hand = hand_quat(poses[0])
    if np.abs(q_hand @ got).max() > 1e-6:
        raise AssertionError(f"q stays a unit quaternion as the joints turn, so its rate must be perpendicular to it: "
                             f"q . column is up to {np.abs(q_hand @ got).max():.1e} for yours")
    assert np.allclose(got, want, atol=1e-6), (
        f"your matrix differs from finite differences of the hand's quaternion by up to {np.abs(got - want).max():.1e}")
    for q, want, where in zip(poses[1:], wants[1:], ["at another pose", "with the hand at a pitch of 90°"]):
        got = np.asarray(call(q), dtype=float)
        assert np.allclose(got, want, atol=1e-6), (
            f"{where} your matrix differs from finite differences by up to {np.abs(got - want).max():.1e}")
""",
    [r"""Follow one small turn: over a short time $dt$ the hand turns by $\delta = \omega\,dt$, from $R$ to
$\exp(\delta)\,R$. Write the quaternion after the turn as a product of two quaternions, expand it to first order in
$dt$, and read off the rate of $\mathbf q$ for a given $\omega$. With $\omega = J_\omega\,\dot q$ that rate becomes a
matrix.""",
     r"""`quat_mul` composes as the matrices do: `R_from_quat(quat_mul(a, b))` is `R_from_quat(a) @ R_from_quat(b)`.
So the turn written on the left, $\exp(\delta)\,R$, takes $\mathbf q$ to
$[\cos\frac{|\delta|}{2},\ \sin\frac{|\delta|}{2}\,\hat\delta] \otimes \mathbf q$, the turn's quaternion on the left
too. To first order that quaternion is $[1,\ \delta/2]$, so
$\mathbf q(t + dt) = [1,\ \omega\,dt/2] \otimes \mathbf q$.""",
     r"""Hence $\dot{\mathbf q} = \tfrac12\,[0, \omega] \otimes \mathbf q$, with $\omega$ in world axes on the left (in
the hand's own axes it would stand on the right). Column $i$ uses the $\omega$ of joint $i$ alone, column $i$ of
`jacobian(chain, q)[3:]`: `q_hand = quat_from_R(fk(chain, q)[1][:3, :3])`, then
`np.column_stack([0.5 * quat_mul(np.r_[0.0, w], q_hand) for w in J[3:].T])`. Every column is perpendicular to
`q_hand`, as it must be for a quaternion that stays on the unit sphere, and nothing blows up at a pitch of 90°:
unlike the rates of roll, pitch and yaw, a quaternion's rate has no singular pose."""],
    r"""
def quaternion_jacobian(chain, q):
    q = np.asarray(q, dtype=float)
    J = jacobian(chain, q)                          # the geometric Jacobian: rows v (3), then omega (3), world axes
    q_hand = quat_from_R(fk(chain, q)[1][:3, :3])
    # a small world-axes turn delta is [1, delta / 2] (x) q to first order, so dq/dt = 1/2 [0, omega] (x) q
    return np.column_stack([0.5 * quat_mul(np.r_[0.0, w], q_hand) for w in J[3:].T])
""", "quaternion_jacobian")

# ------------------------------------------------------------------------------------------------------ P4.5
CELLS += practice_cells("P4.5", "How much area does the arm cover?", 3, "derive and verify",
    r"""
In 4.3 the manipulability of the 2-link arm was the area of its ellipse up to a constant: a small patch of joint
space $dq_1\,dq_2$ is carried to a patch of the plane of area $|\det J|\,dq_1\,dq_2$. Adding the patches up gives the
area of the workspace, **as long as no point is reached twice**. Here the elbow may bend both ways: its range may
cross 0, and then many points are reached by two configurations, one per side of the elbow. Derive the area of the
set of points the tip reaches, every point counted once, and write `workspace_area(lengths, q1_range, q2_range)`.

* **Receives** `lengths` (l1, l2); `q1_range = (a, b)` with $0 < b - a \le 2\pi$; `q2_range = (c, d)` with
  $-\pi \le c < d \le \pi$, of either sign (the elbow may bend one way, the other, or both).
* **Returns** the area, in m², of the set of points the tip reaches, every point once however many configurations
  reach it.

The tests compare with areas worked out offline to twelve digits and require six (`rtol=1e-6`): a Monte Carlo
estimate cannot get there, so integrate, with NumPy alone. Check your derivation with a few thousand random points
of your own first, if you like. The same Jacobian explains the crowding of 3.5: uniform samples of joint space land
with a density proportional to $1/|\det J|$, densest where the arm is stretched or folded.
""",
    r"""
def workspace_area(lengths, q1_range, q2_range):
    (l1, l2), (a, b), (c, d) = lengths, q1_range, q2_range
    # YOUR CODE HERE: the area in m², every point counted once
    raise NotImplementedError
""",
    r"""
def _tests(fn):
    # Each case: (lengths, q1_range, q2_range), its area, then the areas that particular mistakes give (offline).
    cases = [(((1.0, 0.8), (0.0, np.pi / 2), (np.pi / 3, 2.5)), 1.635065289547, {}),      # one side of the elbow
             (((1.0, 0.8), (0.0, np.pi / 2), (-2.5, -np.pi / 3)), 1.635065289547, {}),    # the other side
             (((1.0, 0.8), (0.0, 1.2), (-1.0, 1.0)), 0.654081283413, {"double": 0.8826195727, "one": 0.4413097864}),
             (((0.6, 1.1), (-2.0, 1.5), (-0.6, 2.2)), 3.728973577867, {"double": 4.0729123104, "one": 3.6694375809}),
             (((0.7, 1.2), (0.5, 2.0), (-2.8, 0.4)), 2.469510634571, {"double": 2.5466632968, "one": 2.4472001492}),
             (((1.0, 0.8), (0.0, 1.0), (-np.pi, np.pi)), 3.036610303382, {"double": 3.2, "one": 1.6}),
             (((0.9, 0.9), (0.3, 5.8), (-3.0, 2.5)), 9.945133802063,
              {"double": 16.8895113796, "one": 8.8654165724, "circle": 10.9724948306}),
             (((1.0, 0.5), (-np.pi, np.pi), (-0.5, 2.0)), 4.448956498101,
              {"double": 4.8335422223, "circle": 4.462425236}),
             # The second link the longer one, the elbow bent far both ways: beta passes 90°, and the two arcs overlap
             # on the far side of the circle (the second with a shoulder range wider than half a turn, across ±180°).
             (((0.5, 1.0), (0.0, 2.0), (-3.0, 3.0)), 3.619995261509,
              {"double": 3.9799849932, "one": 1.9899924966, "line": 3.6595873191, "atan": 2.6075482997}),
             (((0.6, 1.1), (2.2, 6.0), (-2.9, 2.6)), 7.189733543618,
              {"double": 9.6002400716, "one": 4.9431630782, "line": 7.2018713702, "circle": 7.4892959272,
               "atan": 6.1414694541})]

    def close_but_not_six_digits(got, want, where):              # what an answer near the right one usually means
        off = abs(got / want - 1)
        if 1e-6 < off < 1e-4:
            raise AssertionError(
                f"{where}: {got:.8f} m² against {want:.8f}, off by {off:.0e}: close, but no estimate gets this near, "
                "so the integral itself is off. If you split it at |c| and |d|, look at the split points: there a "
                "mask such as (c <= t) & (t <= d), evaluated point by point, takes the value of the neighbouring "
                "piece. Decide once per piece, at its middle, which sides of the elbow count. If you did not split "
                "the integral, do: L jumps at |c| and |d|")
        if 1e-4 <= off < 0.02:
            raise AssertionError(f"{where}: {got:.6f} m² is within {100 * off:.2f}% of the area, {want:.6f} m², "
                                 "but the tests want six digits. An estimate (random points, a coarse grid) cannot get "
                                 "there: integrate, as finely as it takes, and split the integral where a side of the "
                                 "elbow starts or stops")

    got = fn(*cases[0][0])
    assert got is not None, "return the area, one number in square metres"
    got = float(np.asarray(got).squeeze())
    # One side of the elbow: the integral of |det J| (worked out offline: the ring between the two radii, sines where
    # the integral has cosines, the patch at the middle of the range times the range).
    if np.isclose(got, np.pi * (1.8**2 - 0.2**2)):
        raise AssertionError("that is the whole workspace of the free arm, the ring from |l1 - l2| to l1 + l2: the "
                             "joint ranges cut it down to a part of it")
    if np.isclose(got, 6.540261158):
        raise AssertionError("that is the whole ring between the two radii the elbow's range reaches: the "
                             "shoulder's range covers only part of a turn")
    if np.isclose(got, -0.336217342):
        raise AssertionError("the patch area grows with |det J| = l1 l2 |sin q2|: integrate the sine over q2, and "
                             "mind what the integral of a sine is")
    if np.isclose(got, 1.788230567):
        raise AssertionError("that is the patch area at the middle of the range times the range: |det J| changes "
                             "across the range, so integrate it")
    close_but_not_six_digits(got, cases[0][1], "links (1, 0.8), q1 in [0, 90°], q2 in [60°, 143°]")
    assert np.isclose(got, cases[0][1], rtol=1e-6), (
        f"links (1, 0.8), q1 in [0, 90°], q2 in [60°, 143°], one side of the elbow: the tip covers "
        f"{cases[0][1]:.6f} m²; you return {got:.6f}")
    for (args, want, mistakes) in cases[1:]:
        got = float(np.asarray(fn(*args)).squeeze())
        (l1, l2), (a, b), (c, d) = args
        where = f"links ({l1:g}, {l2:g}), q1 in [{a:.3g}, {b:.3g}], q2 in [{c:.3g}, {d:.3g}]"
        # A mistake is recognised to 1e-4: integrated by trapezoids, a jump inside a piece moves it by about 1e-5.
        made = lambda mistake: mistake in mistakes and np.isclose(got, mistakes[mistake], rtol=1e-4)
        if np.isclose(got, -want, rtol=1e-4):
            raise AssertionError(f"{where}: the area comes out negative. With the elbow bent the other way, q2 < 0, "
                                 "the patches still have the area |det J| = l1 l2 |sin q2|, never a negative one")
        if made("double"):
            raise AssertionError(f"{where}: that is the integral of |det J| over the joint ranges, which counts twice "
                                 "every point both sides of the elbow reach: q2 = +t and q2 = -t put the tip at the "
                                 "same distance from the base")
        if made("one"):
            raise AssertionError(f"{where}: that counts one side of the elbow only. At a distance both sides reach, "
                                 "the two sides cover two arcs, turned one way and the other")
        if made("circle"):
            raise AssertionError(f"{where}: two arcs on a circle never cover more than the whole circle: at some "
                                 "distances they overlap all the way round")
        if made("line"):
            raise AssertionError(
                f"{where}: you return {got:.6f} m², the tip covers {want:.6f}. With the second link the longer one "
                "and the elbow bent far, beta passes 90°, and the two arcs overlap on the far side of the circle: "
                "their starts are 2 beta apart one way round and 2 pi - 2 beta the other, and here the other way is "
                "the shorter. An overlap counted on one side only, as if the arcs lay on a line, misses it: count "
                "the gaps between them on both sides of the full turn")
        if made("atan"):
            raise AssertionError(
                f"{where}: you return {got:.6f} m², the tip covers {want:.6f}. Past 90° (here l1 + l2 cos t < 0) "
                "np.arctan of the ratio gives beta - pi, so the offset 2 beta between the arcs comes out negative "
                "and is never wrapped round the circle: take beta from np.arctan2, or wrap the offset into "
                "[0, 2 pi)")
        close_but_not_six_digits(got, want, where)
        assert np.isclose(got, want, rtol=1e-6), f"{where}: the tip covers {want:.6f} m²; you return {got:.6f}"
    got = float(np.asarray(fn((1.0, 0.8), (-np.pi, np.pi), (-np.pi, np.pi))).squeeze())
    ring = np.pi * (1.8**2 - 0.2**2)
    assert np.isclose(got, ring, rtol=1e-6), (
        f"with free joints the tip covers the ring from 0.2 to 1.8 m, of area {ring:.4f} m² (every point of it reached "
        f"twice); got {got:.4f}")
""",
    [r"""Think in polar coordinates round the base. At a given distance from the base, which configurations put
the tip there, and which angles round the base do they cover? The area is then an integral over the distance.""",
     r"""$q_2 = +t$ and $q_2 = -t$ put the tip at the same distance $r(t)$, at the polar angles $q_1 + \beta(t)$ and
$q_1 - \beta(t)$, with $\beta$ the angle between the first link and the line from the base to the tip. So at that
distance the tip covers one arc of angle $w = b - a$, or two such arcs turned by $\pm\beta$, and the area is
$\int L\,r\,dr$ with $L$ the angle covered. From $r^2 = l_1^2 + l_2^2 + 2 l_1 l_2 \cos t$,
$r\,dr = -l_1 l_2 \sin t\,dt$: the $|\det J|$ of 4.3 again.""",
     r"""The area is $l_1 l_2 \int_0^\pi L(t) \sin t\,dt$, and $L$ jumps where a side of the elbow starts or stops,
at $t = |c|$ and $t = |d|$: split $[0, \pi]$ there. On each piece, decide **once, at its middle** $t_m$, which sides
count ($q_2 = +t$ if $c \le t_m \le d$, $q_2 = -t$ if $c \le -t_m \le d$), not point by point: at a split point
itself a mask such as `(c <= t) & (t <= d)` can take the neighbouring piece's value, which moves the result in the
sixth digit. Then $L = 0$ if no side counts, $w$ if one does, and if both do the union of two arcs of length $w$
whose starts lie $\Delta = 2\beta$ (mod $2\pi$) apart, which leave the gaps $\max(0, \Delta - w)$ and
$\max(0, 2\pi - \Delta - w)$ of the full turn, with `beta = np.arctan2(l2 * np.sin(t), l1 + l2 * np.cos(t))`.
Integrate each piece with `np.trapezoid(L * np.sin(t), t)` on `t = np.linspace(lo, hi, 100_001)`, good to about
ten digits. With one side of the elbow only ($0 \le c < d$), $L = w$ and the area is
$(b - a)\,l_1 l_2\,(\cos c - \cos d)$."""],
    r"""
def workspace_area(lengths, q1_range, q2_range):
    (l1, l2), (a, b), (c, d) = lengths, q1_range, q2_range
    w, total = b - a, 0.0                                         # w: the angle of the arc one side of the elbow covers
    edges = sorted({0.0, np.pi, min(np.pi, abs(c)), min(np.pi, abs(d))})   # where a side of the elbow starts or stops
    for lo, hi in zip(edges[:-1], edges[1:]):
        mid = (lo + hi) / 2
        plus, minus = c <= mid <= d, c <= -mid <= d               # is q2 = +t, or q2 = -t, within the elbow's range?
        if hi <= lo or not (plus or minus):
            continue
        t = np.linspace(lo, hi, 100_001)                          # t = |q2|: both signs reach the same distance r(t)
        if plus and minus:
            # two arcs of angle w turned by +-beta: their starts are delta = 2 beta apart round the circle
            delta = (2 * np.arctan2(l2 * np.sin(t), l1 + l2 * np.cos(t))) % (2 * np.pi)
            covered = 2 * np.pi - np.maximum(0, delta - w) - np.maximum(0, 2 * np.pi - delta - w)
        else:
            covered = np.full_like(t, w)
        # the area: the angle covered at distance r, times r dr = l1 l2 sin t dt (the |det J| of 4.3)
        total += np.trapezoid(covered * np.sin(t), t)
    return l1 * l2 * total
""", "workspace_area")

# ------------------------------------------------------------------------------------------------------ P4.6
CELLS += practice_cells("P4.6", "Keep the elbow clear", 3, "extend",
    r"""
Section 4.6 used the Panda's spare degree of freedom to lean towards a posture. Use it for something a robot
needs every day: **keep the elbow away from an obstacle while the hand holds still**. Write
`elbow_clear(chain, q, T_hold, obstacle, steps=40, gain=0.2)`.

* **Receives** a 7-joint `Chain`, a start `q` with the hand at the pose `T_hold`, the `obstacle` (a point, world
  frame), the number of `steps`, and a `gain`.
* At every step: take `gain` times the joint move that increases the elbow's distance from the obstacle fastest,
  the gradient of that distance, $J_e^\top d / |d|$, with $d$ = elbow − obstacle and $J_e$ the 3×7 Jacobian of the
  elbow point (the gradient of the distance itself: not of its square, and not scaled to unit length); keep only
  what does not move the hand; correct the small drift of the hand; apply. The **elbow** is the origin of joint
  4's frame, `fk(chain, q)[0][3][:3, 3]`.
* **Stop**, without taking it, at the first step that would take a joint past its limit (clipping the joints
  instead would move the hand).
* **Returns** the configurations visited, an array of shape `(k + 1, 7)` starting with `q`.

The tests put an obstacle 12 cm from the Panda's elbow at home and require that the hand stays within 0.5 mm
and 0.05° of `T_hold` at every configuration, that the first step has the length the rule above gives (at home the
hand's null space is a single direction, so a step there can be wrong only in its length or its sign), and that
the elbow ends at least 10 cm further away. Then they put the obstacle on the other side of the elbow and start far
along the motion it causes, where joint 2 soon runs into its limit.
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

    def run(start, T_hold, obstacle):                            # 40 steps of gain 0.2, said every time
        got = fn(chain, start, T_hold, obstacle, steps=40, gain=0.2)
        assert got is not None, "return the configurations visited, an array of shape (k + 1, 7)"
        got = np.asarray(got, dtype=float)
        assert got.ndim == 2 and got.shape[1] == 7 and len(got) >= 2, f"return a (k + 1, 7) array; got shape {got.shape}"
        assert np.allclose(got[0], start), "the first configuration is the start q"
        on_limit = (np.isclose(got[1:], chain.lower, rtol=0, atol=1e-12)
                    | np.isclose(got[1:], chain.upper, rtol=0, atol=1e-12))
        if on_limit.any():
            raise AssertionError("a joint sits exactly on its limit: that is clipping. A clipped step leaves the null "
                                 "space and moves the hand; stop instead, before the step that would cross the limit")
        assert np.all(got >= chain.lower - 1e-12) and np.all(got <= chain.upper + 1e-12), (
            "a joint went past its limit: stop at the first step that would take one there, without taking it")
        return got

    def hand_held(got, T_hold):
        moved = np.array([np.linalg.norm(fk(chain, x)[1][:3, 3] - T_hold[:3, 3]) for x in got])
        turned = np.array([np.linalg.norm(log_so3(fk(chain, x)[1][:3, :3] @ T_hold[:3, :3].T)) for x in got])
        if moved.max() > 2e-3 and turned.max() > np.deg2rad(0.3):
            raise AssertionError(f"the hand moved by up to {1000 * moved.max():.1f} mm and turned by "
                                 f"{np.rad2deg(turned.max()):.2f}°: the elbow's joint move has to be projected into "
                                 "the null space of the hand's Jacobian, (I - J+ J) z, so that it moves nothing at the hand")
        if turned.max() > np.deg2rad(0.05) and moved.max() < 5e-4:
            raise AssertionError(f"the hand's position held but its orientation turned by {np.rad2deg(turned.max()):.2f}°: "
                                 "the null space must be that of the full 6 x 7 Jacobian, position and orientation")
        if moved.max() >= 5e-4 or turned.max() >= np.deg2rad(0.05):
            drift = np.array([np.linalg.norm(pose_error(fk(chain, x)[1], T_hold)) for x in got])
            k = len(drift)
            if k >= 8 and drift[-1] > 3 * drift[k // 4] and drift[k // 4] < drift[k // 2] < drift[3 * k // 4]:
                raise AssertionError(
                    f"the hand drifted by up to {1000 * moved.max():.2f} mm and {np.rad2deg(turned.max()):.3f}°, more "
                    "at every step: a null-space step holds the hand still only to first order, and its error builds "
                    "up. At every step add the correction of 4.6, J+ e with e = pose_error(hand, T_hold)")
            raise AssertionError(
                f"the hand drifted by up to {1000 * moved.max():.2f} mm and {np.rad2deg(turned.max()):.3f}°, though "
                "the drift does not build up (a correction is there): the steps are too large for the hand to hold "
                "still. Is each step gain times J_e.T d / |d|, the gradient of the distance itself, neither squared "
                "nor normalised? And is the projection exact, I - J+ J with np.linalg.pinv, without damping? A damped "
                "inverse lets part of every step reach the hand")

    for offset, first in (([0.0, 0.12, 0.0], 0.031503249), ([0.05, -0.1, 0.05], 0.025722295)):
        obstacle = elbow(PANDA_HOME) + offset                   # first: the length of the first step (offline)
        got = run(PANDA_HOME, T_home, obstacle)
        dist = np.array([np.linalg.norm(elbow(x) - obstacle) for x in got])
        if dist[-1] < dist[0]:
            raise AssertionError(f"the elbow moved towards the obstacle ({dist[0]:.3f} m -> {dist[-1]:.3f} m): the "
                                 "gradient of the distance points away from it, J_e.T (p_elbow - obstacle) / distance")
        hand_held(got, T_home)
        assert len(got) == 41, (
            f"it stopped after {len(got) - 1} of the 40 steps, though no joint comes within 0.7 rad of a limit here: "
            "stop only at a step that would take a joint past one")
        further = f"the elbow ends {100 * (dist[-1] - dist[0]):.1f} cm further from the obstacle"
        ratio = np.linalg.norm(got[1] - got[0]) / first
        if np.isclose(ratio, 2 * dist[0], rtol=0.01):
            raise AssertionError(f"{further}, and your first step is {ratio:.2f} times as long as it should be: "
                                 f"2 |d|, with |d| = {dist[0]:.2f} m. That is the gradient of the squared distance, "
                                 "2 J_e.T d; take the gradient of the distance itself, J_e.T d / |d|")
        assert np.isclose(ratio, 1, rtol=0.01), (
            f"{further}, and your first step from home is {ratio:.2f} times as long as the step of the statement (at "
            "home the hand's null space is a single direction, so only the length differs). Is the elbow the "
            "origin of joint 4's frame, fk(chain, q)[0][3][:3, 3] (the frames counted from 0), and each step gain "
            "times J_e.T d / |d|, neither squared nor normalised?")
        assert dist[-1] > dist[0] + 0.1, (
            f"{further} (required: 10 cm), though your first step is the right one: work out J_e, d, the null space "
            "and the drift afresh at every step, at the configuration reached")

    # The obstacle 12 cm on the other side of the elbow at home, and a start 110 steps into the motion it causes:
    # joint 2 is 0.08 rad from its lower limit there, and heading for it.
    start = np.array([-2.02, -1.68, 0.52, -2.19, 0.88, 0.70, -0.55])
    T_start = fk(chain, start)[1]
    got = run(start, T_start, elbow(PANDA_HOME) + [0.0, -0.12, 0.0])
    hand_held(got, T_start)
    margin = np.minimum(got[-1] - chain.lower, chain.upper - got[-1]).min()
    assert len(got) < 41, (
        "joint 2 reaches its lower limit within these 40 steps, yet every step was taken and none crosses it: does "
        "the step move the elbow as the statement says?")
    assert margin < 0.01, (
        f"it stopped after {len(got) - 1} steps with every joint at least {margin:.3f} rad from its limits: stop only "
        "at the step that would take a joint past one")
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
