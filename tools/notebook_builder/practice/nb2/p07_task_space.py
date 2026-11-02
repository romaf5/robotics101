"""Practice · Part 7 · Task-space and impedance control: six tasks, from the torques that hold a tool to a wiping
controller that closes its force loop."""
from common import md, code, practice_cells

PART = 7
CELLS = []

CELLS.append(md(r"""
---
# Part 7 · Task-space and impedance control

**What Part 7 taught** (`02_physics_and_control.ipynb`, Part 7): a wrench $F$ at the hand (force, then torque, world
axes) is the joint torque $\tau = J^\top F$; to make the hand *apply* $F$ the motors supply $+J^\top F$, to hold
still against it $-J^\top F$. Cartesian PD, $\tau = J^\top(K e - D v) + \text{bias}$ with $e$ = `pose_error` and
$v = J\dot q$, needs no IK but bends the path, because the hand's inertia is $\Lambda = (J M^{-1} J^\top)^{-1}$.
Operational-space control, $\tau = J^\top \Lambda (a - \dot J \dot q) + \text{bias}$, makes the hand a unit mass when
everything is cancelled. $N = I - J^\top \Lambda J M^{-1}$ keeps a posture torque from accelerating the hand.
Impedance control chooses $K$ per axis: at rest the hand gives way by $F/K$. In contact, a force target along the
normal (stiffness 0 there) wipes a table whose height the robot does not know.

Conventions, as in the main notebook: the Panda's `panda_chain` ends at the tool point `tcp`, whose frame is the
hand's; `jacobian(chain, q)` is 6 × 7, linear rows first, world axes; `mj_bias` is $C\dot q + g$ without joint
damping; `simulate(model, data, controller, seconds)` calls `controller(model, data, t)` every 2 ms. The planar
arm's angles are counter-clockwise, $q_2$ relative to link 1.
"""))

CELLS.append(code(r"""
from r101.dynamics import (rk4_step, Arm2Params, arm2_mass_matrix, arm2_coriolis, arm2_gravity, arm2_forward_dynamics,
                           mj_mass_matrix, mj_bias)
from r101.control import (task_inertia, operational_space_torque, nullspace_projector, impedance_torque, saturate,
                          simulate)
from r101.robots import load_panda, panda_spec, panda_chain, PANDA_HOME
from r101.kinematics import fk_planar, jacobian_planar, fk, jacobian, pose_error, ik_dls
from r101.geometry import rotx, roty, rotz

WIPE_BALL = 0.02                                       # the ball the Panda holds as a wiping pad (m), as in 7.6


def wiping_scene(top=0.35):
    '''(model, data): 7.6's table. The torque-controlled Panda holds a ball centred on its tool point, above a
    frictionless slab whose top is at height `top`; data.sensordata[0] is the slab's touch sensor (N, >= 0).'''
    spec = panda_spec(torque_control=True)
    spec.body("hand").add_geom(type=mujoco.mjtGeom.mjGEOM_SPHERE, pos=[0, 0, 0.1034], size=[WIPE_BALL, 0, 0],
                               mass=0.01, rgba=[0.95, 0.75, 0.1, 1])
    slab = spec.worldbody.add_body(name="slab", pos=[0.45, 0, top - 0.02])
    slab.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.25, 0.3, 0.02], rgba=[0.6, 0.45, 0.3, 1], condim=1,
                  priority=1)
    slab.add_site(name="pad", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.25, 0.3, 0.03], rgba=[0, 0, 0, 0])
    spec.add_sensor(name="press", type=mujoco.mjtSensor.mjSENS_TOUCH, objtype=mujoco.mjtObj.mjOBJ_SITE, objname="pad")
    model = spec.compile()
    data = mujoco.MjData(model)
    data.qpos[:7] = PANDA_HOME
    mujoco.mj_forward(model, data)
    return model, data
"""))

# ------------------------------------------------------------------------------------------------------ P7.1
CELLS += practice_cells("P7.1", "How hard can the tip push?", 1, "derive and verify",
    r"""
A planar arm lies flat on a table (no gravity in its plane) and presses its tip against a wall. Each motor $i$ can
deliver at most $\tau_{\max,i}$ in either direction. How large a force can the tip apply in a given direction?

Derive it from 7.1, then write `max_push(q, lengths, tau_max, direction)`.

* **Receives** the joint angles `q` and link `lengths` of a planar arm with any number of links (as `fk_planar`),
  `tau_max` (one positive limit per joint, N·m) and `direction`, any nonzero 2-vector: only its direction counts.
* **Returns** the largest force magnitude $f$ (N) such that the tip can apply $f$ times the unit vector along
  `direction`; `np.inf` if no joint has to work for it at all.

The tests check that at your $f$ every motor is within its limit and one is exactly at it, at several poses,
directions and arms, and what a stretched arm does when it pushes along itself.
""",
    r"""
def max_push(q, lengths, tau_max, direction):
    # YOUR CODE HERE: a formula in J, tau_max and the direction
    raise NotImplementedError
""",
    r"""
def _tests(fn):
    q, L, tau_max = np.array([0.4, 1.1]), np.array([0.6, 0.5]), np.array([20.0, 8.0])
    u = np.array([1.0, -1.0])                                              # not a unit vector on purpose
    got = fn(q, L, tau_max, u)
    assert got is not None, "return the largest force, one number"
    assert np.ndim(got) == 0, f"return one number, got shape {np.shape(got)}"
    got = float(got)
    if np.isclose(got, 14.9780, rtol=1e-4):
        raise AssertionError("the direction (1, -1) has length 1.414: normalise it, only its direction counts")
    if np.isclose(got, 20.4722, rtol=1e-4):
        raise AssertionError("that uses J u; a force maps to torques through the transpose, tau = J^T F")
    assert np.isclose(got, 21.1821, rtol=1e-4), (
        f"q = {q}, L = {L}, tau_max = {tau_max}, direction (1, -1): expected 21.182 N, got {got:.4f}")
    rng = np.random.default_rng(0)
    for n in (2, 3, 4):
        for _ in range(10):
            q, L = rng.uniform(-2.5, 2.5, n), rng.uniform(0.2, 0.8, n)
            tau_max, u = rng.uniform(2.0, 30.0, n), rng.normal(size=2)
            f = float(fn(q, L, tau_max, u))
            tau = jacobian_planar(q, L).T @ (f * u / np.linalg.norm(u))
            assert np.all(np.abs(tau) <= tau_max * (1 + 1e-9)), (
                f"{n} links: at your f = {f:.3f} N some motor needs more than its limit: "
                f"{np.abs(tau).round(3)} > {tau_max.round(3)}")
            assert np.isclose((np.abs(tau) / tau_max).max(), 1.0), (
                f"{n} links: at your f = {f:.3f} N no motor is at its limit, so the tip could push harder "
                f"(the most loaded uses {(np.abs(tau) / tau_max).max():.3f} of its limit)")
    got = float(fn(np.zeros(3), np.array([0.5, 0.4, 0.3]), np.array([5.0, 5.0, 5.0]), np.array([2.0, 0.0])))
    assert got == np.inf, (
        f"a stretched arm pushing along itself: no joint feels the push (J^T F = 0), the links carry it; "
        f"return np.inf, got {got}")
""",
    [r"""A force $F$ at the tip needs the joint torques $\tau = J^\top F$, and $F = f\,\hat u$, so every torque is
proportional to $f$. Which joint runs out first?""",
     r"""With $c = J^\top \hat u$ (one number per joint, the torque per newton), joint $i$ allows
$f \le \tau_{\max,i} / |c_i|$. The tip can push with the smallest of these; joints with $c_i = 0$ allow any $f$.""",
     r"""`u = direction / np.linalg.norm(direction)`, `c = np.abs(jacobian_planar(q, lengths).T @ u)`; return
`np.inf` if `np.all(c < 1e-12)`, else the minimum of `tau_max[c > 1e-12] / c[c > 1e-12]`."""],
    r"""
def max_push(q, lengths, tau_max, direction):
    u = np.asarray(direction, dtype=float) / np.linalg.norm(direction)
    per_newton = np.abs(jacobian_planar(q, lengths).T @ u)    # tau = J^T F: each joint's torque per newton of push
    working = per_newton > 1e-12
    if not np.any(working):
        return np.inf                                         # the links carry the push; no motor feels it
    return float(np.min(np.asarray(tau_max)[working] / per_newton[working]))   # the first motor to reach its limit
""", "max_push")

# ------------------------------------------------------------------------------------------------------ P7.2
CELLS += practice_cells("P7.2", "The torques that hold a tool", 2, "implement",
    r"""
The Panda picks up a tool of mass $m$ whose centre of mass is not at the tool point: it sits at the offset
$r$ from `tcp`, given **in the hand's frame** (the tool turns with the hand). The robot's gravity compensation,
`mj_bias`, knows nothing about the tool. Which extra joint torques must the motors supply to hold it still?

Write `tool_holding_torques(chain, q, mass, r_hand)`.

* **Receives** `chain` (the Panda's `panda_chain`, ending at `tcp`), the joint angles `q` (7), the tool's `mass`
  (kg) and `r_hand`, the offset of its centre of mass from `tcp` in the hand's frame (3, metres). Gravity is
  9.81 m/s² along world $-z$.
* **Returns** the seven extra joint torques (N·m) the motors must add to hold the arm and the tool at rest.

The tool's weight is a force at a point that is not `tcp`; `jacobian(chain, q)` describes motion *at* `tcp`. The
tests attach the tool to MuJoCo's Panda and compare its bias forces with and without it, and time 20 calls of your
function with 20 different tools (under half a second: a formula takes milliseconds, a MuJoCo model of the tool
built at every call takes seconds).
""",
    r"""
def tool_holding_torques(chain, q, mass, r_hand):
    # YOUR CODE HERE: the wrench at tcp that the tool's weight is equivalent to, then the joint torques
    raise NotImplementedError
""",
    r"""
def _tests(fn):
    def with_tool(mass, r_hand):                       # the judge: MuJoCo's Panda with the tool welded to its hand
        spec = panda_spec(torque_control=True)
        tool = spec.body("hand").add_body(name="tool", pos=np.array([0.0, 0.0, 0.1034]) + r_hand)
        tool.explicitinertial, tool.mass, tool.ipos, tool.inertia = True, mass, [0, 0, 0], [1e-6] * 3
        model = spec.compile()
        return model, mujoco.MjData(model)

    def extra_bias(model, data, base, base_data, q):   # what the tool adds to the gravity torques at rest
        for m, d in ((model, data), (base, base_data)):
            d.qpos[:7], d.qvel[:] = q, 0.0
            mujoco.mj_forward(m, d)
        return data.qfrc_bias[:7] - base_data.qfrc_bias[:7]

    base, base_data = load_panda(torque_control=True)
    chain = panda_chain(base)
    mass, r_hand = 1.7, np.array([0.03, -0.02, 0.05])
    model, data = with_tool(mass, r_hand)
    rng = np.random.default_rng(0)
    q = rng.uniform(base.jnt_range[:7, 0], base.jnt_range[:7, 1])
    got = fn(chain, q, mass, r_hand.copy())
    assert got is not None, "return the seven extra joint torques"
    got = np.asarray(got, dtype=float)
    assert got.shape == (7,), f"return seven torques, got shape {got.shape}"
    want = extra_bias(model, data, base, base_data, q)
    if np.allclose(got, -want, atol=1e-6):
        raise AssertionError("the sign is flipped: those are the torques the tool's weight applies; the motors must "
                             "supply the opposite to hold it (to hold still against a wrench F, -J^T F)")
    at_tcp = extra_bias(*with_tool(mass, np.zeros(3)), base, base_data, q)
    if np.allclose(got, at_tcp, atol=1e-6):
        raise AssertionError("that is the tool with its centre of mass on tcp: the offset turns the weight into a "
                             "force AND a moment about tcp (r x f), and the moment needs the angular rows of J")
    reversed_moment = extra_bias(*with_tool(mass, -r_hand), base, base_data, q)
    if np.allclose(got, reversed_moment, atol=1e-6):
        raise AssertionError("the moment has the wrong sign: a force f acting at the lever arm r has the moment r x f "
                             "(f x r is its opposite)")
    R = fk(chain, q)[1][:3, :3]
    unrotated = extra_bias(*with_tool(mass, R.T @ r_hand), base, base_data, q)
    if np.allclose(got, unrotated, atol=1e-6):
        raise AssertionError("r_hand was used as if it were in world axes: it is given in the hand's frame, so turn "
                             "it into the world with the hand's rotation before taking the cross product")
    assert np.allclose(got, want, atol=1e-6), (
        f"MuJoCo needs {want.round(3)} N m more with the tool; you say {got.round(3)}")
    for _ in range(5):
        mass, r_hand = rng.uniform(0.2, 3.0), rng.uniform(-0.08, 0.08, 3)
        q = rng.uniform(base.jnt_range[:7, 0], base.jnt_range[:7, 1])
        model, data = with_tool(mass, r_hand)
        want, got = extra_bias(model, data, base, base_data, q), np.asarray(fn(chain, q, mass, r_hand), dtype=float)
        assert np.allclose(got, want, atol=1e-6), (
            f"a {mass:.2f} kg tool at {r_hand.round(3)}: MuJoCo {want.round(3)}, you {got.round(3)}")
    import time
    start = time.perf_counter()
    for k in range(20):                                                     # 20 calls, 20 different tools
        fn(chain, q, 0.5 + 0.1 * k, np.array([0.01 * k, -0.02, 0.05]))
    spent = time.perf_counter() - start
    assert spent < 0.5, (
        f"20 calls took {spent:.1f} s, where the weight as a wrench at tcp, through J^T, takes about 10 ms. If your "
        "function builds a MuJoCo model of the tool, as the tests' judge does, that is the slow part: the judge is "
        "how the tests check you, not the task")
""",
    [r"""Replace the tool by what it does at `tcp`: a force (its weight) and a moment about `tcp` (the weight acting on
the lever arm from `tcp` to the centre of mass). Six numbers, the wrench the tool applies to the hand. Then 7.1's
rule for holding still against a wrench.""",
     r"""With $R$ the hand's rotation (`fk(chain, q)[1][:3, :3]`), the lever arm in world axes is $R\,r$; the
weight is $f = (0, 0, -m g)$; the wrench at `tcp` is $w = (f,\ (R r) \times f)$. The motors supply
$\tau = -J^\top w$."""],
    r"""
def tool_holding_torques(chain, q, mass, r_hand):
    T = fk(chain, q)[1]
    f = np.array([0.0, 0.0, -mass * 9.81])                   # the tool's weight, a force in world axes
    lever = T[:3, :3] @ np.asarray(r_hand, dtype=float)      # tcp -> centre of mass, turned into world axes
    wrench = np.concatenate([f, np.cross(lever, f)])         # the weight moved to tcp: a force and a moment
    return -jacobian(chain, q).T @ wrench                    # to hold still against a wrench w, supply -J^T w
""", "tool_holding_torques")

# ------------------------------------------------------------------------------------------------------ P7.3
CELLS += practice_cells("P7.3", "The posture that pushes the hand", 2, "debug",
    r"""
A colleague combined operational-space control of the hand's **position** (the three linear rows of $J$) with a
posture task, and wrote it the way Khatib's papers do, through the **dynamically consistent inverse** of $J$,
$\bar J = M^{-1} J^\top \Lambda$, which satisfies $J \bar J = I$. The hand accelerates as asked while the posture
torque is zero; with a posture torque, the elbow drags the hand along. Two bugs, both in the null-space part (one of
them in $\bar J$, which the function also returns). Delete the first line, run the tests, find and fix both. (The
package's `task_inertia`, `operational_space_torque` and `nullspace_projector` are switched off, here and inside
`r101`, while the tests call your function.)

* **Receives** the hand's position Jacobian `J` (3 × n), the mass matrix `M` (n × n), the hand acceleration wanted
  `a_task` (3) and a posture torque `tau_posture` (n).
* **Returns** `(tau, J_bar)`: the torque $J^\top \Lambda\, a_\text{task} + N \tau_\text{posture}$ (the caller adds
  the bias), with which the hand must accelerate by exactly `a_task` at rest, the posture torque must not
  accelerate the hand at all, and a posture torque that already leaves the hand alone must pass through unchanged;
  and the dynamically consistent inverse $\bar J$ (n × 3), which the tests check too.
""",
    r"""
def osc_with_posture(J, M, a_task, tau_posture):
    raise NotImplementedError("delete this line, run the tests, then find and fix the two bugs below")
    M_inv = np.linalg.inv(M)
    Lambda = np.linalg.inv(J @ M_inv @ J.T)                   # the hand's inertia, 3 x 3
    J_bar = J.T @ Lambda                                      # the dynamically consistent inverse of J
    N = np.eye(len(M)) - J_bar @ J                            # the projector for the posture torque
    return J.T @ Lambda @ a_task + N @ tau_posture, J_bar
""",
    r"""
def _tests(fn):
    import sys
    def switched_off(call, names, why):                # call() with these functions refused, here and in r101
        def refuse(*args, **kwargs):
            raise AssertionError(why)
        space = getattr(fn, "__globals__", globals())
        saved = [(space, n, space[n]) for n in names if n in space]
        saved += [(vars(m), n, getattr(m, n)) for k, m in list(sys.modules.items())
                  if m is not None and k.split(".")[0] == "r101" for n in names if hasattr(m, n)]
        for d, n, _ in saved:
            d[n] = refuse
        try:
            return call()
        finally:
            for d, n, f in reversed(saved):
                d[n] = f

    def call(J, M, a, tau):
        out = switched_off(lambda: fn(J, M, a, tau),
                           ["task_inertia", "operational_space_torque", "nullspace_projector"],
                           "the package's operational-space functions are switched off here: fix the lines instead")
        assert out is not None and len(out) == 2, "return (tau, J_bar)"
        tau, J_bar = (np.asarray(a, dtype=float) for a in out)
        assert tau.shape == (len(M),), f"return {len(M)} torques, got shape {tau.shape}"
        assert J_bar.shape == (len(M), len(J)), f"J_bar is ({len(M)}, {len(J)}), got shape {J_bar.shape}"
        return tau, J_bar

    model, data = load_panda(torque_control=True)
    chain = panda_chain(model)
    rng = np.random.default_rng(1)
    for trial in range(4):
        q = PANDA_HOME + rng.uniform(-0.4, 0.4, 7)
        data.qpos[:7] = q
        data.qvel[:] = 0.0
        mujoco.mj_forward(model, data)
        M, J = mj_mass_matrix(model, data)[:7, :7], jacobian(chain, q)[:3]
        a_task = rng.normal(size=3)
        tau, J_bar = call(J, M, a_task, np.zeros(7))
        assert np.allclose(J @ J_bar, np.eye(3), atol=1e-6), (
            f"pose {trial}: J J_bar must be the identity (J_bar is an inverse of J); yours gives\n"
            f"{(J @ J_bar).round(3)}\nJ_bar = M^-1 J^T Lambda: the inverse inertia comes first")
        free = np.linalg.svd(J)[2][3:]                                  # joint motions that do not move the hand
        assert np.allclose(free @ M @ J_bar, 0, atol=1e-6), (
            f"pose {trial}: your J_bar is an inverse of J, but not the dynamically consistent one: the joint motion "
            "it gives must have no part along the null space of J in the metric of M (free^T M J_bar = 0), which is "
            "what M^-1 J^T Lambda does and the pseudo-inverse does not")
        hand = J @ np.linalg.solve(M, tau)                              # the hand's acceleration at rest
        assert np.allclose(hand, a_task, atol=1e-6), (
            f"pose {trial}: with no posture torque the hand accelerates by {hand.round(3)}, not by a_task "
            f"{a_task.round(3)}: Lambda = (J M^-1 J^T)^-1 and the task torque J^T Lambda a_task were right as given")
        N = np.stack([call(J, M, np.zeros(3), e)[0] for e in np.eye(7)], axis=1)   # your projector, column by column
        leak = J @ np.linalg.solve(M, N)                                # what posture torques do to the hand
        if np.abs(leak).max() > 1e-6:
            if np.abs(J @ np.linalg.solve(M, N.T)).max() < 1e-6:
                raise AssertionError(
                    f"pose {trial}: a posture torque accelerates the hand (by up to {np.abs(leak).max():.3f} per N m), "
                    "but the transpose of your N would not. I - J_bar J is the projector for joint velocities "
                    "(J (I - J_bar J) qd = 0); a torque needs the projector N with J M^-1 N = 0, its transpose")
            if np.allclose(N, N.T, atol=1e-9):
                raise AssertionError(
                    f"pose {trial}: a posture torque accelerates the hand (by up to {np.abs(leak).max():.3f} per N m), "
                    "and your N is symmetric. With an arm whose inertia M is not a multiple of I, the null-space "
                    "projector for torques is not symmetric: check J_bar against its definition, M^-1 J^T Lambda")
            raise AssertionError(f"pose {trial}: a posture torque accelerates the hand by up to "
                                 f"{np.abs(leak).max():.3f} per N m: N must satisfy J M^-1 N = 0")
        unmoving = rng.normal(size=7)                                   # a torque that already leaves the hand alone
        unmoving -= J.T @ np.linalg.solve(J @ np.linalg.solve(M, J.T), J @ np.linalg.solve(M, unmoving))
        passed = call(J, M, np.zeros(3), unmoving)[0]
        assert np.allclose(passed, unmoving, atol=1e-6), (
            f"pose {trial}: a posture torque that does not move the hand (J M^-1 tau = 0) must pass through N "
            f"unchanged; it came out {np.abs(passed - unmoving).max():.3f} N m different")
        both = call(J, M, a_task, 5 * rng.normal(size=7))[0]
        assert np.allclose(J @ np.linalg.solve(M, both), a_task, atol=1e-6), (
            "with both terms the hand must still accelerate by exactly a_task")
""",
    [r"""Delete the first line; the hand part passes, the posture part fails. A torque $\tau$ accelerates the hand at
rest by $J M^{-1} \tau$, so the posture torque is harmless when $J M^{-1} N = 0$. Multiply out $J M^{-1} N$ for the
colleague's $N$, and check the claim $J \bar J = I$ for their $\bar J$.""",
     r"""Bug 1: $\bar J$ is $M^{-1} J^\top \Lambda$; the colleague dropped the $M^{-1}$, and then $J \bar J = J J^\top
\Lambda \ne I$. Bug 2: $I - \bar J J$ is the null-space projector for joint *velocities* ($J(I - \bar J J)\dot q = 0$);
torques need its transpose, $N = I - J^\top \bar J^\top$. Check: $J M^{-1} (I - J^\top \Lambda J M^{-1}) =
J M^{-1} - J M^{-1} = 0$."""],
    r"""
def osc_with_posture(J, M, a_task, tau_posture):
    M_inv = np.linalg.inv(M)
    Lambda = np.linalg.inv(J @ M_inv @ J.T)                   # the hand's inertia, 3 x 3
    J_bar = M_inv @ J.T @ Lambda                              # bug 1: weighted by the inverse inertia, J J_bar = I
    N = np.eye(len(M)) - J.T @ J_bar.T                        # bug 2: on torques, the transpose of I - J_bar J
    return J.T @ Lambda @ a_task + N @ tau_posture, J_bar
""", "osc_with_posture")

# ------------------------------------------------------------------------------------------------------ P7.4
CELLS += practice_cells("P7.4", "Stiff across the tool, soft along it", 2, "extend",
    r"""
In 7.5 the stiffness was set along the world's axes. A tool cares about its own axes: a screwdriver should give way
along its shaft and hold firm across it, whichever way the hand points. Write the stiffness matrix for that.

Write `tool_frame_stiffness(R, k_lin, k_rot)`.

* **Receives** `R`, the hand's rotation (3 × 3, the columns are the hand's axes in world coordinates); `k_lin`,
  the three translational stiffnesses along the hand's x, y and z axes (N/m); `k_rot`, the three rotational
  stiffnesses about them (N·m/rad).
* **Returns** the 6 × 6 stiffness $K$ in **world** axes, for `impedance_torque` with `pose_error` (world axes,
  position first): a displacement of the hand along its own axis $i$ by $\delta$ must be resisted by the force
  `k_lin[i]` $\delta$ along that same axis, and likewise for rotations.

The tests check $K$ against displacements along the hand's axes, then hold the Panda's hand with impedance control
and push it at the tool point with a constant force in MuJoCo: at rest it must give way by $K^{-1} F$.
""",
    r"""
def tool_frame_stiffness(R, k_lin, k_rot):
    # YOUR CODE HERE: a (6, 6) matrix in world axes
    raise NotImplementedError
""",
    r"""
def _tests(fn):
    R = rotz(0.7) @ rotx(-2.4) @ roty(0.3)                                 # a hand turned every which way
    k_lin, k_rot = np.array([2000.0, 1500.0, 100.0]), np.array([80.0, 60.0, 10.0])
    K = fn(R, k_lin, k_rot)
    assert K is not None, "return the 6 x 6 stiffness"
    K = np.asarray(K, dtype=float)
    assert K.shape == (6, 6), f"return a (6, 6) matrix, got {K.shape}"
    assert np.allclose(K, K.T), "a stiffness matrix is symmetric"
    if np.allclose(K, np.diag(np.concatenate([k_lin, k_rot]))):
        raise AssertionError("that is the stiffness along the world's axes; the hand's axes are the columns of R")
    if all(np.allclose(K[:3, :3] @ R[i], k_lin[i] * R[i]) for i in range(3)):
        raise AssertionError("R and its transpose are swapped: the stiffness acts along the rows of R, not along the "
                             "hand's axes (its columns). A world vector d has hand coordinates R^T d")
    for i in range(3):
        axis = R[:, i]
        force = K[:3, :3] @ axis
        assert np.allclose(force, k_lin[i] * axis), (
            f"displaced by 1 m along the hand's axis {'xyz'[i]}, the hand must be pushed back along that axis with "
            f"{k_lin[i]:g} N; the force is {force.round(2)}, the axis {axis.round(3)}")
        assert np.allclose(K[3:, 3:] @ axis, k_rot[i] * axis), (
            f"turned by 1 rad about the hand's axis {'xyz'[i]}, the hand must be turned back with {k_rot[i]:g} N m "
            f"about that axis; the torque is {(K[3:, 3:] @ axis).round(2)}. The rotation block needs the same change "
            "of axes")
    assert np.allclose(K[:3, 3:], 0) and np.allclose(K[3:, :3], 0), "position and rotation do not couple here"

    model, data = load_panda(torque_control=True)                         # the Panda, pushed at its tool point
    chain = panda_chain(model)
    T_goal = fk(chain, PANDA_HOME)[1]
    k_lin, k_rot = np.array([3000.0, 300.0, 150.0]), np.array([150.0, 150.0, 150.0])
    K = np.asarray(fn(T_goal[:3, :3], k_lin, k_rot), dtype=float)
    mass = np.array([4.0, 4.0, 4.0, 0.1, 0.1, 0.1])
    D = np.zeros((6, 6))
    D[:3, :3] = T_goal[:3, :3] @ np.diag(2 * np.sqrt(k_lin * mass[:3])) @ T_goal[:3, :3].T
    D[3:, 3:] = T_goal[:3, :3] @ np.diag(2 * np.sqrt(k_rot * mass[3:])) @ T_goal[:3, :3].T
    push, tcp, hand = np.array([5.0, -4.0, 3.0]), model.site("tcp").id, model.body("hand").id

    def hold_and_push(model, data, t):
        q = data.qpos[:7]
        qd = data.qvel[:7]
        J = jacobian(chain, q)
        data.qfrc_applied[:] = 0.0
        if t > 0.3:                                                       # a constant push, applied at the tool point
            mujoco.mj_applyFT(model, data, push, np.zeros(3), data.site_xpos[tcp], hand, data.qfrc_applied)
        return impedance_torque(J, pose_error(fk(chain, q)[1], T_goal), J @ qd, K, D, mj_bias(model, data)[:7])

    log = simulate(model, data, hold_and_push, 2.0)
    assert not log["diverged"], "the impedance controller blew up with this stiffness"
    moved = np.mean([fk(chain, q)[1][:3, 3] for q in log["q"][-50:]], axis=0) - T_goal[:3, 3]
    expected = np.linalg.solve(K[:3, :3], push)
    assert np.allclose(moved, expected, atol=0.1 * np.abs(expected).max()), (
        f"pushed with {push} N at the tool point, the hand moved {(1000 * moved).round(1)} mm; K^-1 F says "
        f"{(1000 * expected).round(1)} mm")
""",
    [r"""In the hand's own axes the stiffness is simply diagonal. The question is how to express a matrix that maps
displacements to forces in another set of axes. A world vector $d$ has the hand coordinates $R^\top d$.""",
     r"""Take a world displacement $d$: in hand coordinates it is $R^\top d$, the force in hand coordinates is
$\mathrm{diag}(k)\,R^\top d$, and back in world axes $R\,\mathrm{diag}(k)\,R^\top d$. The same for rotations; the two
blocks sit on the diagonal of $K$."""],
    r"""
def tool_frame_stiffness(R, k_lin, k_rot):
    R = np.asarray(R, dtype=float)
    K = np.zeros((6, 6))
    K[:3, :3] = R @ np.diag(k_lin) @ R.T          # world -> hand axes, diagonal stiffness there, back to world axes
    K[3:, 3:] = R @ np.diag(k_rot) @ R.T
    return K
""", "tool_frame_stiffness")

# ------------------------------------------------------------------------------------------------------ P7.5
CELLS += practice_cells("P7.5", "A straight line, exactly", 3, "implement",
    r"""
Section 7.3 found that operational-space control keeps its promise of a straight line only when *everything* is in
the law, $\dot J \dot q$ included, and measured $\dot J \dot q$ by finite differences on the Panda. On the planar
two-link arm you can have it in closed form. Make its tip a unit mass on a spring, exactly:

$$\ddot x = k_p\,(x_\text{goal} - x) - k_d\,\dot x .$$

Write `exact_osc(q, qd, x_goal, kp, kd, p)`.

* **Receives** the joint angles `q` and velocities `qd` (2 each), the tip's target `x_goal` (2, metres), the gains
  `kp` (1/s²) and `kd` (1/s), and the arm's `Arm2Params` `p` (the arm lives in our own simulator: no joint
  damping, gravity along $-y$).
* **Returns** the two joint torques (N·m).

Derive $\dot J \dot q$ for the tip on paper (differentiate the tip's velocity $J(q)\dot q$ in time, or the tip's
position twice). The tests run the arm in closed loop with your controller inside every RK4 stage, and compare the
tip with the critically damped curve $x_\text{goal} - (1 + \omega t)\,e^{-\omega t}\,(x_\text{goal} - x_0)$: they
must agree to a micrometre.
""",
    r"""
def exact_osc(q, qd, x_goal, kp, kd, p):
    q, qd = np.asarray(q, dtype=float), np.asarray(qd, dtype=float)
    # YOUR CODE HERE: tau = J^T Lambda (a - Jdot qd) + C qd + g
    raise NotImplementedError
""",
    r"""
def _tests(fn):
    p = Arm2Params(m1=1.2, m2=0.8, l1=0.9, l2=0.7, lc1=0.45, lc2=0.3, I1=0.08, I2=0.04)
    L, w, dt = [p.l1, p.l2], 8.0, 1e-3

    def closed_loop(q0, x_goal, seconds=1.5):         # the controller inside every stage of RK4: no hold between steps
        def f(x, _):
            tau = np.asarray(fn(x[:2], x[2:], x_goal, w**2, 2 * w, p), dtype=float)
            return np.concatenate([x[2:], arm2_forward_dynamics(x[:2], x[2:], tau, p)])
        x, tips = np.concatenate([q0, np.zeros(2)]), [fk_planar(q0, L)[-1]]
        with np.errstate(all="ignore"):
            for _ in range(round(seconds / dt)):
                x = rk4_step(f, x, None, dt)
                tips.append(fk_planar(x[:2], L)[-1])
        tips = np.array(tips)
        t = dt * np.arange(len(tips))
        ideal = x_goal - np.outer((1 + w * t) * np.exp(-w * t), x_goal - tips[0])
        start, d = tips[0], x_goal - tips[0]
        side = np.abs((tips - start) @ np.array([-d[1], d[0]]) / np.linalg.norm(d))
        return np.abs(tips - ideal).max(), side.max()

    q0, x_goal = np.array([0.3, 1.2]), np.array([-0.4, 1.1])
    tau = fn(q0, np.zeros(2), x_goal, w**2, 2 * w, p)
    assert tau is not None, "return the two joint torques"
    assert np.shape(tau) == (2,), f"return two torques, got shape {np.shape(tau)}"
    error, side = closed_loop(q0, x_goal)
    if not np.isfinite(error):
        raise AssertionError("the arm blew up: the task-space inertia is the inverse of J M^-1 J^T (M inverted)")
    known = {0.12619: "the tip leaves the straight line by 13 cm: J qdd = a - Jdot qd, so Jdot qd must be subtracted "
                      "from the acceleration you ask for (it is missing)",
             0.24084: "the tip leaves the straight line by 24 cm: Jdot qd has the wrong sign, it must be subtracted",
             0.07486: "the tip leaves the straight line by 7 cm: the velocity products C qd are part of the bias to "
                      "cancel, not only gravity"}
    for wrong, message in known.items():
        if np.isclose(side, wrong, rtol=2e-3):
            raise AssertionError(message)
    assert error < 1e-6, (
        f"the tip strays {1000 * error:.3f} mm from the unit mass's curve (and {1000 * side:.3f} mm from the straight "
        "line); everything must be cancelled: J, Lambda, Jdot qd and the bias")
    for q0, x_goal in [(np.array([-0.5, 1.8]), np.array([0.9, 0.5])), (np.array([1.4, -1.0]), np.array([0.2, -0.6]))]:
        error, side = closed_loop(q0, x_goal)
        assert error < 1e-6, (
            f"from q0 = {q0} to {x_goal}: the tip strays {1000 * error:.3f} mm from the unit mass's curve")
""",
    [r"""The law is 7.3's, with every term exact: $\tau = J^\top \Lambda\,(a - \dot J\dot q) + C\dot q + g$, where
$a$ is the acceleration you want. The only new piece is $\dot J\dot q$: the tip's acceleration when $\ddot q = 0$,
from the joints' motion alone.""",
     r"""The tip is $x = l_1(c_1, s_1) + l_2(c_{12}, s_{12})$. Differentiate twice with $\ddot q = 0$: each link
end swinging at its absolute rate gives a centripetal acceleration pointing back along the link,
$\dot J\dot q = -\big[l_1 c_1 \dot q_1^2 + l_2 c_{12}(\dot q_1 + \dot q_2)^2,\ \
l_1 s_1 \dot q_1^2 + l_2 s_{12}(\dot q_1 + \dot q_2)^2\big]$.""",
     r"""`J = jacobian_planar(q, [p.l1, p.l2])`, `x = fk_planar(q, [p.l1, p.l2])[-1]`,
`a = kp * (x_goal - x) - kd * (J @ qd)`, `Lambda = np.linalg.inv(J @ np.linalg.solve(M, J.T))`, then
`J.T @ Lambda @ (a - jdot_qd) + arm2_coriolis(q, qd, p) + arm2_gravity(q, p)`."""],
    r"""
def exact_osc(q, qd, x_goal, kp, kd, p):
    q, qd = np.asarray(q, dtype=float), np.asarray(qd, dtype=float)
    L = [p.l1, p.l2]
    J, M = jacobian_planar(q, L), arm2_mass_matrix(q, p)
    x = fk_planar(q, L)[-1]
    a = kp * (x_goal - x) - kd * (J @ qd)                     # the unit mass's acceleration
    w1, w12 = qd[0], qd[0] + qd[1]                            # the absolute rates of the two links
    jdot_qd = -np.array([p.l1 * np.cos(q[0]) * w1**2 + p.l2 * np.cos(q[0] + q[1]) * w12**2,
                         p.l1 * np.sin(q[0]) * w1**2 + p.l2 * np.sin(q[0] + q[1]) * w12**2])   # centripetal terms
    Lambda = np.linalg.inv(J @ np.linalg.solve(M, J.T))
    # ask for a - Jdot qd from J qdd, so that the tip's whole acceleration J qdd + Jdot qd is a
    return J.T @ Lambda @ (a - jdot_qd) + arm2_coriolis(q, qd, p) + arm2_gravity(q, p)
""", "exact_osc")

# ------------------------------------------------------------------------------------------------------ P7.6
CELLS += practice_cells("P7.6", "Close the force loop", 3, "extend",
    r"""
The wiping controller of 7.6 pressed with an open-loop 10 N and "never looks at the result"; the section ended:
"A real wiping controller measures the force and corrects for the difference; that feedback loop is one line more,
and the first thing to try if you want to extend this section." Do it, with a PI loop on the measured force, and
keep it from winding up (Part 6).

Write `force_wiping_controller(chain, T_start, f_des, kf, ki)`, which returns a controller for `simulate`.

* **Receives** the Panda's `chain`, the tool point's starting pose `T_start` (4 × 4, above the table), the force
  target `f_des` (N, pressing down) and the gains `kf` (no units) and `ki` (1/s).
* **Returns** `controller(model, data, t)` → seven joint torques, for the scene `wiping_scene` of this Part's first
  cell, whose `data.sensordata[0]` is the measured contact force (N, zero when not touching).
* **Motion along the table**, as in 7.6: the target pose is `T_start` with its x moved by
  $0.10\,(1 - \cos(2\pi (t - 1) / 2))$ m from $t = 1$ s on (out 20 cm and back in 2 s), and the impedance law
  `impedance_torque(J, pose_error(T, target), J @ qd, K, D, mj_bias(model, data)[:7])` with
  `K = [1500, 1500, 0, 60, 60, 60]` and `D = [80, 80, 200, 6, 6, 6]` (no spring along z).
* **Force along z**: add `J.T @ [0, 0, -F, 0, 0, 0]` with
  $F = f_\text{des} + k_f\,(f_\text{des} - f_\text{meas}) + k_i \int (f_\text{des} - f_\text{meas})\,dt$, the
  integral advancing by `model.opt.timestep` per call.
* **No wind-up**: before the ball touches, the measured force is zero; the integral must not change then (it keeps
  its value whenever nothing touches), or the hand arrives with a slam.

The tests first call your controller in contact, then 500 times out of contact, then in contact again, against a
controller that never left the table (the integral must keep its value in the air); then they wipe with
`f_des = 10`, first with zero gains (which must reproduce 7.6's open-loop controller), then with `kf = 1`,
`ki = 50`, on two table heights, and judge the force while the hand slides and the spike when it lands.
""",
    r"""
def force_wiping_controller(chain, T_start, f_des, kf, ki):
    # YOUR CODE HERE: keep the integral between calls (a closure, as in P6.2), return controller(model, data, t)
    raise NotImplementedError
""",
    r"""
def _tests(fn):
    def wipe(top, kf, ki):
        model, data = wiping_scene(top)
        chain = panda_chain(model)
        T_start = fk(chain, PANDA_HOME)[1]
        T_start[2, 3] = 0.35 + WIPE_BALL + 0.03                            # 3 cm above where the ball touches at 0.35
        data.qpos[:7] = ik_dls(chain, T_start, PANDA_HOME)[0]
        mujoco.mj_forward(model, data)
        controller, forces = fn(chain, T_start.copy(), 10.0, kf, ki), []
        assert callable(controller), "force_wiping_controller must return controller(model, data, t)"

        def logged(model, data, t):
            forces.append(data.sensordata[0])
            return controller(model, data, t)

        log = simulate(model, data, logged, 3.0)
        t, forces = log["t"], np.array(forces)
        sliding = (t > 1.2) & (t < 3.0)
        return forces[t < 1.0].max(), forces[sliding].mean(), np.sqrt(np.mean((forces[sliding] - 10.0) ** 2))

    model, data = wiping_scene(0.35)                                       # 1. no wind-up in the air, called directly
    chain = panda_chain(model)
    T_start = fk(chain, PANDA_HOME)[1]
    lifted, stayed = fn(chain, T_start.copy(), 10.0, 1.0, 50.0), fn(chain, T_start.copy(), 10.0, 1.0, 50.0)
    assert callable(lifted), "force_wiping_controller must return controller(model, data, t)"
    for k in range(100):                                                   # both: 0.2 s pressed at 14 N
        data.sensordata[0] = 14.0
        lifted(model, data, 0.002 * k)
        stayed(model, data, 0.002 * k)
    for k in range(500):                                                   # one of them: then 1 s in the air
        data.sensordata[0] = 0.0
        lifted(model, data, 0.2 + 0.002 * k)
    data.sensordata[0] = 4.0                                               # both touch again, at the same moment
    after_air, without = np.asarray(lifted(model, data, 1.2)), np.asarray(stayed(model, data, 1.2))
    assert np.allclose(after_air, without, atol=1e-9), (
        f"0.2 s in contact, then 1 s in the air, then contact again: the output differs by "
        f"{np.abs(after_air - without).max():.3f} N m from a controller that never left the table, so the integral "
        "moved while nothing touched (it grew, was clamped, or was reset). It must keep its value in the air")
    landing, mean, rms = wipe(0.35, 0.0, 0.0)                              # 2. the wipes
    assert mean > 1.0, ("with zero gains the hand never presses on the table: the force must point down (-z), and "
                        "nothing else may hold the hand up (no spring along z: K[2] = 0, as in the statement)")
    assert abs(mean - 11.43) < 0.1 and abs(rms - 2.28) < 0.1, (
        f"with kf = ki = 0 this is 7.6's open-loop wiper: a mean of 11.4 N and an rms error of 2.3 N while sliding; "
        f"yours gives {mean:.2f} N and {rms:.2f} N. Check the motion and the impedance gains against the statement")
    for top in (0.35, 0.33):
        landing, mean, rms = wipe(top, 1.0, 50.0)
        assert mean > 1.0 and rms < 50, (
            f"table at {top} m: the force loop has the wrong sign. A force below the target must make the hand press "
            "harder: F = f_des + kf (f_des - f_meas) + ...")
        assert landing < 80, (
            f"table at {top} m: the ball lands with {landing:.0f} N. The integral wound up while the hand was in the "
            "air (no contact, so the error was f_des the whole way down): integrate only while touching")
        assert abs(mean - 10.0) < 0.1 and rms < 0.4, (
            f"table at {top} m, kf = 1, ki = 50: while sliding the force averages {mean:.2f} N with an rms error of "
            f"{rms:.2f} N; a PI loop holds 10.0 N within about 0.2 N")
""",
    [r"""A controller that remembers something between calls is a closure, as `make_pid` was in P6.2: the outer
function sets up the integral, the inner `controller(model, data, t)` reads and updates it (`nonlocal`). Start
from 7.6's `wipe` and add the force error.""",
     r"""Each call: `f_meas = data.sensordata[0]`, `error = f_des - f_meas`; if `f_meas > 0` (touching) add
`error * model.opt.timestep` to the integral; `F = f_des + kf * error + ki * integral`; return the impedance torque
plus `J.T @ np.array([0, 0, -F, 0, 0, 0])`."""],
    r"""
def force_wiping_controller(chain, T_start, f_des, kf, ki):
    K = np.array([1500.0, 1500.0, 0.0, 60.0, 60.0, 60.0])            # no spring along z: the force rules there
    D = np.array([80.0, 80.0, 200.0, 6.0, 6.0, 6.0])
    integral = 0.0

    def controller(model, data, t):
        nonlocal integral
        q, qd = data.qpos[:7], data.qvel[:7]
        J = jacobian(chain, q)
        target = np.array(T_start, dtype=float)
        target[0, 3] += 0.10 * (1 - np.cos(2 * np.pi * max(t - 1.0, 0.0) / 2.0))
        tau = impedance_torque(J, pose_error(fk(chain, q)[1], target), J @ qd, K, D, mj_bias(model, data)[:7])
        f_meas = data.sensordata[0]
        error = f_des - f_meas
        if f_meas > 0:                                # integrate only in contact: in the air the error says nothing
            integral += error * model.opt.timestep
        F = f_des + kf * error + ki * integral        # press harder when the table pushes back less than wanted
        return tau + J.T @ np.array([0.0, 0.0, -F, 0.0, 0.0, 0.0])

    return controller
""", "force_wiping_controller")
