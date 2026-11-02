"""Balance and walking: the linear inverted pendulum, the capture point, preview control of the zero-moment point,
support polygons, and a standing-and-push experiment on a humanoid in MuJoCo."""
# ---------------------------------------------------------------------------------------------------------------
# Pushing on the ground. A legged robot is not bolted down: the only things that move its body as a whole are
# gravity and the contact forces at its feet. Their total acts at one point on the ground, the zero-moment point
# (ZMP) p, the centre of pressure under the feet. The feet can only push, never pull, so p always lies inside the
# support polygon, the convex hull of the parts of the feet touching the ground.
#
# The linear inverted pendulum. Keep the centre of mass at a constant height z_c above the floor. Taking moments
# about p, the horizontal motion along each axis (x and y separately) obeys
#   ẍ = (g / z_c) (x - p) = ω² (x - p),        ω = √(g / z_c)
# The body falls away from p, faster the further it is from it. For a constant p, starting at x₀ with velocity v₀:
#   x(t) = p + (x₀ - p) cosh ωt + (v₀ / ω) sinh ωt,        ẋ(t) = ω (x₀ - p) sinh ωt + v₀ cosh ωt
#
# The capture point ξ = x + ẋ / ω obeys ξ̇ = ω (ξ - p). Put p on ξ and ξ stands still while the body slows to rest
# above it; put p anywhere else and ξ runs away from p exponentially. A robot can come to a stop without taking a
# step only while ξ stays inside its support polygon: a push that gives the body a velocity v moves ξ by v / ω.
#
# The cart-table model (Kajita et al., 2003). Read the same equation the other way round, p = x - (z_c / g) ẍ: the
# ZMP is an output of the body's motion. Choose the state x = [x, ẋ, ẍ] and the jerk u = x⃛ as the input, held
# constant over each time step dt. Then
#   x_{k+1} = A x_k + B u_k,        p_k = C x_k
#   A = [[1, dt, dt²/2], [0, 1, dt], [0, 0, 1]],    B = [dt³/6, dt²/2, dt]ᵀ,    C = [1, 0, -z_c / g]
#
# Preview control with integral action (Katayama et al., 1985; Kajita et al., 2003). A walk is planned as a
# reference p_ref for the ZMP (over the stance foot, then over the next one), known N steps ahead. Work with
# increments Δx_k = x_k - x_{k-1}, Δu_k = u_k - u_{k-1} and the tracking error e_k = p_k - p_ref,k (metres).
# The augmented state z_k = [e_k, Δx_k] (4 numbers) obeys
#   z_{k+1} = Ã z_k + B̃ Δu_k - Ĩ Δp_ref,k+1,    Ã = [[1, C A], [0, A]],   B̃ = [C B; B],   Ĩ = [1, 0, 0, 0]ᵀ
# Minimise Σ Qe e_k² + R Δu_k². LQR on (Ã, B̃) with Q̃ = diag(Qe, 0, 0, 0) gives the Riccati solution P̃ and the
# gain K̃ = [Ki, Kx]. The future reference changes are a disturbance known in advance; the cost-to-go picks up a
# term linear in them, and minimising over Δu gives the feed-forward
#   Δu_k = -K̃ z_k - Σ_{j=1..N} Gp_j Δp_ref,k+j,        Gp_j = -(R + B̃ᵀP̃B̃)⁻¹ B̃ᵀ ((Ã - B̃K̃)ᵀ)^(j-1) P̃ Ĩ
# so Gp_1 = -Ki. Adding up the increments gives the controller in its usual form:
#   u_k = -Ki s_k - Kx x_k - Σ_{j=1..N} Gp_j p_ref,k+j,        s_k = s_{k-1} + e_k   (the summed error)
# Signs and units: u is the jerk in m/s³, e = p - p_ref and x in metres; Ki > 0 (per metre of summed error, one
# sample at a time), Kx = [1/s³, 1/s², 1/s], Gp_j ≤ 0 in 1/s³, so a reference ahead pulls the body towards it.
# For z_c = 0.8 m, dt = 0.01 s, Qe = 1, R = 1e-6 the preview gains peak 0.04 s ahead and fall below 1% of their peak
# 1.36 s ahead. The body moves before the reference does.
#
# Where the summed error starts. Adding up increments throws away a constant, and the usual form only matches the
# increment form if that constant is right. At rest above p_ref (x = [p, 0, 0], e = 0, a flat reference ahead) the
# jerk must be zero, which asks Ki s = -(Kx[0] + Σ Gp_j) p. The infinite preview sum would make Kx[0] + Σ Gp_j = 0,
# but cutting it at N steps leaves a remainder (112 at N = 160 for the values above, 0.025 at N = 400), and that
# remainder multiplies the absolute position: starting from s = 0 a plan 2 m from the origin begins with an 18 cm
# swing of the ZMP. So preview_control starts s at -(Kx x₀ + Σ Gp_j p_ref,j) / Ki, which makes standing still above
# the first reference point an equilibrium wherever the plan is; the integral action then does the rest.
#
# A walk starts from standing: zmp_reference keeps the ZMP between the first two footprints for start = 1.6 s,
# one preview horizon, before the first shift, so the controller sees the whole first move coming. With a lead-in
# of 0.2 s it sees the move too late to prepare and the ZMP swings 13 cm, outside the feet; from about 1.2 s on the
# start leaves no trace (the largest error, 4.6 mm, then comes from the walk itself).
# ---------------------------------------------------------------------------------------------------------------
import mujoco
import numpy as np

from r101.optimal import lqr_infinite

__all__ = ["lipm_matrices", "lipm_exact", "capture_point", "footsteps", "zmp_reference", "stance_feet",
           "support_polygon", "support_margin", "in_support", "preview_gains", "preview_control", "stand"]


def lipm_matrices(z_c, dt, g=9.81):
    """Cart-table model: A (3, 3), B (3, 1), C (1, 3) for the state [x, ẋ, ẍ], input jerk and output the ZMP."""
    A = np.array([[1, dt, dt**2 / 2],  # constant jerk over dt: exact integration of x⃛ = u
                  [0, 1, dt],
                  [0, 0, 1]])
    B = np.array([[dt**3 / 6], [dt**2 / 2], [dt]])
    C = np.array([[1, 0, -z_c / g]])  # p = x - (z_c / g) ẍ
    return A, B, C


def lipm_exact(x0, v0, zmp, z_c, t, g=9.81):
    """Closed-form centre of mass position and velocity at time t (scalar or array) for a constant ZMP."""
    w = np.sqrt(g / z_c)  # ω = √(g / z_c): how fast the pendulum falls
    x = zmp + (x0 - zmp) * np.cosh(w * t) + v0 / w * np.sinh(w * t)  # solution of ẍ = ω² (x - p)
    v = w * (x0 - zmp) * np.sinh(w * t) + v0 * np.cosh(w * t)
    return x, v


def capture_point(x, v, z_c, g=9.81):
    """Capture point ξ = x + ẋ / ω: put the ZMP there and the centre of mass comes to rest above it."""
    return x + v / np.sqrt(g / z_c)


def footsteps(n, step_length, step_width):
    """(n, 2) footstep positions of a straight walk: step k at x = k·step_length, left (+y) and right in turn."""
    k = np.arange(n)
    return np.stack([k * step_length, np.where(k % 2 == 0, step_width / 2, -step_width / 2)], axis=1)


def zmp_reference(steps, step_time, double_support, dt, start=1.6):
    """(T, 2) ZMP reference: start seconds standing, then over each stance foot, moving on in double support."""
    if len(steps) < 2:
        raise ValueError(f"a walk needs at least two footsteps (it starts standing on the first two); got {len(steps)}")
    if not dt > 0:
        raise ValueError(f"dt must be positive; got {dt}")
    if not 0 < double_support < step_time:
        raise ValueError(f"double_support must lie strictly between 0 and step_time ({step_time} s); got {double_support}")
    if not start >= double_support:
        raise ValueError(f"start ({start} s) must be at least double_support ({double_support} s): the first shift "
                         "onto a foot happens during the last double support of the standing phase")
    n_double = round(double_support / dt)
    s = (np.arange(n_double) / n_double)[:, None]  # 0 → 1 across a double support: the ZMP slides linearly
    mid = (steps[0] + steps[1]) / 2  # standing on the first two footprints, weight between them
    ref = [np.repeat(mid[None], round((start - double_support) / dt), axis=0), mid + s * (steps[0] - mid)]
    for k in range(len(steps)):
        nxt = steps[min(k + 1, len(steps) - 1)]  # the last step has no next foot: the ZMP stays where it is
        ref.append(np.repeat(steps[k][None], round((step_time - double_support) / dt), axis=0))  # single support
        ref.append(steps[k] + s * (nxt - steps[k]))  # double support: from this foot to the next
    return np.concatenate(ref)


def stance_feet(steps, step_time, double_support, t, start=1.6):
    """Positions of the feet on the ground at time t of the walk planned by zmp_reference: one foot, or two."""
    if t < start - 1e-9:
        return steps[:2]  # still standing on the first two footprints
    t = t - start
    k = min(int((t + 1e-9) // step_time), len(steps) - 1)  # the step under way (1e-9 s absorbs rounding in t = i·dt)
    in_double = t - k * step_time > step_time - double_support + 1e-9 and k + 1 < len(steps)
    return steps[k:k + 2] if in_double else steps[k:k + 1]


def support_polygon(foot_xy, foot_size):
    """Counter-clockwise corners of the convex hull of rectangular feet foot_size = (length, width) at foot_xy."""
    half = np.asarray(foot_size) / 2
    corners = np.concatenate([np.atleast_2d(foot_xy) + half * s for s in ([1, 1], [-1, 1], [-1, -1], [1, -1])])
    points, hull = sorted(map(tuple, corners)), []
    for sweep in (points, points[::-1]):  # monotone chain: the lower hull left to right, the upper right to left
        chain = []
        for p in sweep:
            # drop the last corner while it makes a clockwise (or straight) turn: cross product of the two edges ≤ 0
            while len(chain) >= 2 and ((chain[-1][0] - chain[-2][0]) * (p[1] - chain[-2][1])
                                       - (chain[-1][1] - chain[-2][1]) * (p[0] - chain[-2][0])) <= 0:
                chain.pop()
            chain.append(p)
        hull += chain[:-1]  # each chain's last corner starts the other chain
    return np.array(hull)


def support_margin(point, polygon):
    """Distance from point to the nearest edge of a convex counter-clockwise polygon: positive inside."""
    d, r = np.roll(polygon, -1, axis=0) - polygon, point - polygon  # each edge, and the point seen from its start
    return np.min((d[:, 0] * r[:, 1] - d[:, 1] * r[:, 0]) / np.linalg.norm(d, axis=1))  # cross product / length


def in_support(zmp_xy, foot_xy, foot_size):
    """True if the ZMP lies in the support polygon of the feet at foot_xy ((2,) for one foot, (k, 2) for several)."""
    return bool(support_margin(zmp_xy, support_polygon(foot_xy, foot_size)) >= 0)


def preview_gains(A, B, C, Qe, R, horizon):
    """Preview controller u_k = -Ki Σe - Kx x_k - Σ_j Gp[j-1] p_ref[k+j]: gains Ki, Kx (1, n), Gp (horizon,)."""
    n = len(A)
    # 1. the augmented system z = [e, Δx], driven by the increment of the input Δu
    A_aug = np.block([[np.eye(1), C @ A], [np.zeros((n, 1)), A]])
    B_aug = np.vstack([C @ B, B])
    I_aug = np.eye(n + 1, 1)  # Ĩ = [1, 0, ..., 0]ᵀ: a change of the reference enters through the error
    # 2. LQR with cost Qe e² + R Δu²: K̃ = [Ki, Kx]
    Q_aug = np.zeros((n + 1, n + 1))
    Q_aug[0, 0] = Qe
    K, P = lqr_infinite(A_aug, B_aug, Q_aug, np.array([[R]]))
    # 3. preview gains Gp_j = -(R + B̃ᵀP̃B̃)⁻¹ B̃ᵀ ((Ã - B̃K̃)ᵀ)^(j-1) P̃ Ĩ: a future change seen through the closed loop
    S = np.linalg.solve(R + B_aug.T @ P @ B_aug, B_aug.T)
    X, Gp = P @ I_aug, np.zeros(horizon)
    for j in range(horizon):
        Gp[j] = -(S @ X).item()
        X = (A_aug - B_aug @ K).T @ X
    return K[0, 0], K[:, 1:], Gp


def preview_control(zmp_ref, z_c, dt, horizon=160, Qe=1.0, R=1e-6):
    """Move the centre of mass (one axis) so the ZMP follows zmp_ref (T,), looking horizon steps ahead."""
    A, B, C = lipm_matrices(z_c, dt)
    Ki, Kx, Gp = preview_gains(A, B, C, Qe, R, horizon)
    ref = np.concatenate([zmp_ref, np.full(horizon, zmp_ref[-1])])  # beyond the plan the ZMP stays at its last point
    x = np.array([zmp_ref[0], 0.0, 0.0])  # start at rest above the first reference point
    # the summed error that makes this start an equilibrium (u = 0 while the reference ahead stays flat); see the top
    e_sum = -((Kx @ x).item() + Gp @ ref[1:1 + horizon]) / Ki
    com, zmp, jerk = [], [], []
    for k in range(len(zmp_ref)):
        p = (C @ x).item()  # the ZMP now: p = x - (z_c / g) ẍ
        e_sum += p - ref[k]  # summed tracking error (the integral action)
        u = -Ki * e_sum - (Kx @ x).item() - Gp @ ref[k + 1:k + 1 + horizon]  # feedback, then preview of the plan
        com.append(x)
        zmp.append(p)
        jerk.append(u)
        x = A @ x + B[:, 0] * u
    return {"com": np.array(com), "zmp": np.array(zmp), "jerk": np.array(jerk)}


def stand(model, data, duration, kp, kd, push=None, record_fps=None, camera="track", width=480, height=360):
    """Hold the starting pose with joint PD torques; push = (time, impulse_xyz in N·s) on the torso for 0.1 s.

    Logs the torso's height, tilt (rad from vertical) and horizontal position. The robot has fallen, and the run
    stops, when the torso drops below 60% of its starting height or the simulation diverges ("diverged" is then set
    too). A fall can come seconds after a push (the joints spring back and tip the robot over its heels), so a push
    counts as survived only if the robot is still up 5 s after it: run with duration = push time + 5 s.
    """
    joints = model.actuator_trnid[:, 0]  # actuator i drives joint joints[i]; ctrl is its torque (r101.robots.load_g1)
    qadr, vadr = model.jnt_qposadr[joints], model.jnt_dofadr[joints]
    q_des, torso = data.qpos[qadr].copy(), model.body("torso_link").id  # the pose to hold is the one we start in
    z0, dt = data.xpos[torso, 2], model.opt.timestep
    k_push, n_push = (round(push[0] / dt), round(0.1 / dt)) if push is not None else (-1, 0)
    force = np.asarray(push[1], dtype=float) / (n_push * dt) if push is not None else np.zeros(3)  # F = J / 0.1 s
    steps_per_frame = max(1, round(1 / (record_fps * dt))) if record_fps else None
    if record_fps:
        from r101.viz import render  # imported here, so that pasting this function needs no other cell
    log, frames, t_fell, diverged = {"t": [], "height": [], "tilt": [], "xy": []}, [], None, False
    previous_handler = mujoco.get_mju_user_warning()
    mujoco.set_mju_user_warning(lambda message: None)  # silence MuJoCo while the robot may be crashing into the floor
    try:
        for k in range(round(duration / dt)):
            # 1. log the torso: height, tilt of its z axis from vertical, horizontal position; stop once it has fallen
            for key, value in zip(log, [data.time, data.xpos[torso, 2],
                                        np.arccos(np.clip(data.xmat[torso, 8], -1, 1)), data.xpos[torso, :2].copy()]):
                log[key].append(value)
            if steps_per_frame and k % steps_per_frame == 0:
                frames.append(render(model, data, camera, width, height))
            if data.xpos[torso, 2] < 0.6 * z0:
                t_fell = data.time
                break
            # 2. joint PD torques towards the standing pose, clipped to what the motors can give
            tau = kp * (q_des - data.qpos[qadr]) - kd * data.qvel[vadr]
            data.ctrl[:] = np.clip(tau, model.actuator_ctrlrange[:, 0], model.actuator_ctrlrange[:, 1])
            # 3. the push: a constant horizontal force on the torso for 0.1 s, so that its time integral is the impulse
            data.xfrc_applied[torso, :3] = force if k_push <= k < k_push + n_push else 0
            t = data.time
            mujoco.mj_step(model, data)
            # 4. a diverged step (MuJoCo resets the state on a huge value) ends the run without logging the bad state
            if data.time <= t or not np.all(np.isfinite(data.qpos)) or np.abs(data.qvel).max() > 1e3:
                t_fell, diverged = t + dt, True
                break
    finally:
        mujoco.set_mju_user_warning(previous_handler)
        data.xfrc_applied[torso] = 0  # leave no force behind in data
    return {"t": np.array(log["t"]), "height": np.array(log["height"]), "tilt": np.array(log["tilt"]),
            "xy": np.reshape(log["xy"], (-1, 2)), "fell": t_fell is not None, "t_fell": t_fell, "diverged": diverged,
            "frames": frames}
