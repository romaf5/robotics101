"""Part 21 - humanoids and whole-body control.

Hook: the G1 on its two small feet, the floor pushing up on them and a shove at its torso; what decides whether it
stays up?
Act 1: the G1 shrinks into its centre of mass over a foot, an inverted pendulum on the zero-moment point; it falls
away exponentially; the capture point, its position plus its speed over omega, says at the instant of a shove whether
the ankles can stop the body or a step is needed; the G1's measured push thresholds against the capture point's
bound, and the rebound that topples it backwards.
Act 2: walking as a plan for the zero-moment point, footprint to footprint, and the centre of mass weaving between
them, the push always inside the feet on the ground; then a reach with the whole body: asked for the hands only, the
G1 leans its centre of mass past its toes; with the centre of mass held first, its hips go back.
Act 3: a reference walk drawn as a see-through white ghost (as the notebook's renderer draws it), the tracking
reward's four terms, the learned walker following its ghost;
started from standing it lurches after it.
Act 4: two rates: while a slow model thinks, the capture point runs away exponentially; the measured TinyVLA times and
two published systems' rates against the shove that can still be caught; a slow model handing its targets to a fast
controller that ticks in between.

Everything drawn is computed by r101 when the scene renders (the G1 in MuJoCo, push thresholds by bisection, the
rebound fall, the whole-body reach, the linear inverted pendulum, preview control of a ten-step walk, the shipped
tracking policy's rollouts, the TinyVLA files' stored times).  The facts the narration states in words are asserted.
"""
from style import *
import mujoco
import torch
from r101.robots import load_g1, g1_info
from r101.viz import render
from r101.control import nullspace_projector
from r101.geometry import log_so3
from r101.walking import (lipm_exact, capture_point, footsteps, zmp_reference, preview_control, stance_feet,
                          support_polygon, support_margin, stand)
from r101.learn import hub
from r101.envs.walker import VecWalker, TrackingWalker, make_tracking_walker, load_tracking

torch.set_num_threads(1)

# ---- the G1: facts, a picture, and the push thresholds of the notebook's 21.4
G1, _G1_DATA = load_g1()
G1.light_castshadow[:] = False      # the software renderer draws stray shadow-map streaks; no shadows in any picture
G1_FACTS = g1_info(G1)
ZC = G1_FACTS["com_height"]
OMEGA = np.sqrt(9.81 / ZC)
MASS = G1_FACTS["mass"]


def g1_fresh():
    data = mujoco.MjData(G1)
    mujoco.mj_resetDataKeyframe(G1, data, G1.key("stand").id)
    data.ctrl[:] = 0
    mujoco.mj_forward(G1, data)
    return data


_d = g1_fresh()
_foot = G1.body("left_ankle_roll_link").id
_pads = np.flatnonzero((G1.geom_bodyid == _foot) & (G1.geom_type == mujoco.mjtGeom.mjGEOM_SPHERE))
_r = G1.geom_size[_pads, 0].max()
TOE = G1_FACTS["com_to_toe"]                                              # m ahead of the COM
HEEL = _d.subtree_com[1, 0] - (_d.geom_xpos[_pads, 0].min() - _r)          # m behind it
PIC_W, PIC_H = 480, 360                                                   # the pictures of camera 'track'
G1_PICTURE = np.dstack([render(G1, g1_fresh(), "track", PIC_W, PIC_H), np.full((PIC_H, PIC_W), 255, np.uint8)])


def g1_pixel(data, point):
    """(column, row) of a world point in a picture of camera 'track' (PIC_W x PIC_H) of the state `data`."""
    cam = G1.camera("track").id
    c = data.cam_xmat[cam].reshape(3, 3).T @ (np.asarray(point, dtype=float) - data.cam_xpos[cam])
    f = PIC_H / 2 / np.tan(np.radians(G1.cam_fovy[cam]) / 2)                 # the camera looks along its -z axis
    return np.array([PIC_W / 2 + f * c[0] / -c[2], PIC_H / 2 - f * c[1] / -c[2]])


def on_picture(image, pixel):
    """The screen point of a pixel of a camera picture shown as the ImageMobject `image`."""
    s = image.height / PIC_H
    return image.get_center() + np.array([(pixel[0] - PIC_W / 2) * s, -(pixel[1] - PIC_H / 2) * s, 0.0])


_all_pads = np.flatnonzero(np.isin(G1.geom_bodyid, [G1.body(f"{s}_ankle_roll_link").id for s in ("left", "right")])
                           & (G1.geom_type == mujoco.mjtGeom.mjGEOM_SPHERE))
_sole_points = _d.geom_xpos[_all_pads] - [0.0, 0.0, _r]                    # where the soles touch the floor
SOLE_PIXELS = np.array([g1_pixel(_d, p) for p in _sole_points])           # (8, 2)
TORSO_PIXEL = g1_pixel(_d, _d.xipos[G1.body("torso_link").id])             # where the notebook's push lands


def largest_push(kd, steps=12, high=16.0):
    low = 0.0
    for _ in range(steps):
        mid = (low + high) / 2
        log = stand(G1, g1_fresh(), 5.5, 300.0, kd, push=(0.5, [mid, 0.0, 0.0]))
        low, high = (low, mid) if log["fell"] else (mid, high)
    return low


BOUND = MASS * OMEGA * TOE                                                # the capture point's bound, N s
PD_PUSH = largest_push(5.0)
DAMPED_PUSH = largest_push(np.where(np.arange(G1.nu) < 15, 20.0, 5.0))
assert round(BOUND) == 15                                                 # "fifteen newton seconds"
assert round(PD_PUSH) == 5 and round(DAMPED_PUSH) == 9                    # "survives only five", "brings it to nine"

# the rebound: a shove a little above the largest survived, filmed by the camera that follows the robot
REBOUND_J, REBOUND_FPS = 5.5, 12
_rebound = g1_fresh()
REBOUND = stand(G1, _rebound, 5.5, 300.0, 5.0, push=(0.5, [REBOUND_J, 0.0, 0.0]), record_fps=REBOUND_FPS)
_every = round(1 / (REBOUND_FPS * G1.opt.timestep))                      # simulation steps per film frame
REBOUND_FRAME_DT = _every * G1.opt.timestep                               # s of simulation per frame
_torso_x = REBOUND["xy"][:, 0] - REBOUND["xy"][0, 0]
assert PD_PUSH < REBOUND_J and REBOUND["fell"]                            # just above what it survives, it falls
assert _torso_x.max() > 0.03 and _torso_x[-1] < 0                         # "springs back and falls backwards"
# stand() stops at its fall criterion (the torso below 60 % of its height), with the body in mid-air; the same joint
# PD runs on, filmed at the same rate, until the body lies still on the floor
_joints = G1.actuator_trnid[:, 0]
_qadr, _vadr = G1.jnt_qposadr[_joints], G1.jnt_dofadr[_joints]
_q_hold = g1_fresh().qpos[_qadr].copy()
REBOUND_FRAMES = list(REBOUND["frames"])
_k_stop = len(REBOUND["t"]) - 1                                           # the step at which stand() stopped
for _k in range(_k_stop, _k_stop + round(2.0 / G1.opt.timestep)):
    if _k % _every == 0 and _k > _k_stop:                                 # stand() filmed the steps before
        REBOUND_FRAMES.append(render(G1, _rebound, "track", PIC_W, PIC_H))
        if np.abs(_rebound.qvel).max() < 0.05:
            break
    _tau = 300.0 * (_q_hold - _rebound.qpos[_qadr]) - 5.0 * _rebound.qvel[_vadr]
    _rebound.ctrl[:] = np.clip(_tau, G1.actuator_ctrlrange[:, 0], G1.actuator_ctrlrange[:, 1])
    mujoco.mj_step(G1, _rebound)
assert np.abs(_rebound.qvel).max() < 0.05 and _rebound.xpos[G1.body("torso_link").id, 2] < 0.15   # lying still

# ---- act 1: the pendulum
T_FALL = np.arccosh(0.2 / 0.01) / OMEGA
assert 0.9 < T_FALL < 1.1                                                 # "one centimetre ahead becomes twenty in about a second"
FALL_T = np.linspace(0, 1.2, 241)
FALL_X = lipm_exact(0.01, 0.0, 0.0, ZC, FALL_T)[0]                        # metres ahead of the ZMP
SHOVE_T = np.linspace(0, 1.6, 321)
SHOVES = {}
for ratio in (1.0, 1.25):
    v0 = ratio * TOE * OMEGA
    SHOVES[ratio] = lipm_exact(0.0, v0, TOE, ZC, SHOVE_T)                  # ZMP held at the toes from the shove on
assert abs(SHOVES[1.0][0][-1] - TOE) < 0.002 and SHOVES[1.25][0][-1] > 2 * TOE   # rests above the toes / runs away
assert abs(SHOVES[1.0][1][-1]) < 0.01                                     # "glides to rest"

# ---- act 2: the ten-step walk of the notebook's 21.3, with the G1's COM height and soles
SOLE = (0.18, 0.07)
STEPS = footsteps(10, 0.2, 0.2)
REF = zmp_reference(STEPS, 0.8, 0.2, 0.01)
_walk = [preview_control(REF[:, a], ZC, 0.01) for a in (0, 1)]
COM_PATH = np.stack([w["com"][:, 0] for w in _walk], axis=1)
ZMP_PATH = np.stack([w["zmp"] for w in _walk], axis=1)
WALK_T = 0.01 * np.arange(len(REF))
MARGIN = min(support_margin(ZMP_PATH[k], support_polygon(stance_feet(STEPS, 0.8, 0.2, WALK_T[k]), SOLE))
             for k in range(len(REF)))
assert 0.025 < MARGIN < 0.035                                             # "with three centimetres to spare"

# ---- act 2, the reach: the notebook's 21.5 whole-body solve (feet, then COM, then wrists, then posture)
FEET_IDS = [G1.body(f"{side}_ankle_roll_link").id for side in ("left", "right")]
WRIST_IDS = [G1.body(f"{side}_wrist_yaw_link").id for side in ("left", "right")]
REACH_GOALS = np.array([[0.5, 0.2, 0.75], [0.5, -0.2, 0.75]])             # both wrists, 0.5 m ahead, 0.75 m up


def g1_ready(knee=0.6):
    """The G1 standing with its knees bent by `knee` (hips and ankles by -knee / 2), soles on the floor."""
    data = g1_fresh()
    sole_z = data.xpos[FEET_IDS[0], 2]
    for side in ("left", "right"):
        for joint, angle in [("hip_pitch", -knee / 2), ("knee", knee), ("ankle_pitch", -knee / 2)]:
            data.qpos[G1.jnt_qposadr[G1.joint(f"{side}_{joint}_joint").id]] = angle
    mujoco.mj_kinematics(G1, data)
    data.qpos[2] -= data.xpos[FEET_IDS[0], 2] - sole_z
    mujoco.mj_forward(G1, data)
    return data


def damped_pinv(J, damping=1e-3):
    return J.T @ np.linalg.inv(J @ J.T + damping**2 * np.eye(len(J)))


def reach(goals, balance, steps=200, k_posture=0.05):
    """The notebook's wbc_reach, keeping every step's qpos: (steps + 1, nq)."""
    data, nv = g1_ready(), G1.nv
    q, q_start = data.qpos.copy(), data.qpos.copy()
    low, high = G1.jnt_range[1:].T
    soles = [(data.xpos[b].copy(), data.xmat[b].reshape(3, 3).copy()) for b in FEET_IDS]
    com_goal = data.subtree_com[1, :2].copy()
    path = [q.copy()]
    for _ in range(steps):
        data.qpos[:] = q
        mujoco.mj_kinematics(G1, data)
        mujoco.mj_comPos(G1, data)
        J1, e1 = [], []
        for b, (p_goal, R_goal) in zip(FEET_IDS, soles):                     # task 1: soles stay put
            jp, jr = np.zeros((3, nv)), np.zeros((3, nv))
            mujoco.mj_jacBody(G1, data, jp, jr, b)
            J1 += [jp, jr]
            e1 += [p_goal - data.xpos[b], log_so3(R_goal @ data.xmat[b].reshape(3, 3).T)]
        if balance:                                                          # task 1: the COM over its start
            jc = np.zeros((3, nv))
            mujoco.mj_jacSubtreeCom(G1, data, jc, 1)
            J1.append(jc[:2])
            e1.append(com_goal - data.subtree_com[1, :2])
        J1, e1 = np.vstack(J1), np.concatenate(e1)
        J2 = np.zeros((6, nv))                                               # task 2: both wrists
        for i, b in enumerate(WRIST_IDS):
            mujoco.mj_jacBody(G1, data, J2[3 * i:3 * i + 3], None, b)
        e2 = (np.asarray(goals) - data.xpos[WRIST_IDS]).ravel()
        e2 *= min(1.0, 0.05 / max(np.linalg.norm(e2), 1e-12))
        posture = np.r_[np.zeros(6), k_posture * (q_start[7:] - q[7:])]
        free = np.ones(nv)
        for _ in range(4):
            A1, A2 = J1 * free, J2 * free
            dq1 = damped_pinv(A1) @ e1
            N1 = nullspace_projector(A1, np.eye(nv))
            dq = dq1 + N1 @ damped_pinv(A2 @ N1, 0.05) @ (e2 - A2 @ dq1)
            dq += nullspace_projector(np.vstack([A1, A2]), np.eye(nv)) @ (free * posture)
            pushed = np.r_[np.zeros(6, bool), ((q[7:] <= low) & (dq[6:] < 0)) | ((q[7:] >= high) & (dq[6:] > 0))]
            if not pushed.any():
                break
            free[pushed] = 0.0
        mujoco.mj_integratePos(G1, q, dq, 1.0)
        q[7:] = np.clip(q[7:], low, high)
        path.append(q.copy())
    return np.array(path)


BODY_CHAIN = ("left_ankle_roll_link", "left_knee_link", "left_hip_pitch_link", "left_shoulder_pitch_link",
              "left_elbow_link", "left_wrist_yaw_link")


def reach_figure(q):
    """The G1 seen from its side at configuration q: (x, z) in metres of the ankle, knee, hip, shoulder, elbow and
    wrist of its left side, the centre of its head, its COM, and the soles' heel and toe."""
    data = mujoco.MjData(G1)
    data.qpos[:] = q
    mujoco.mj_kinematics(G1, data)
    mujoco.mj_comPos(G1, data)
    joints = np.array([data.xpos[G1.body(name).id][[0, 2]] for name in BODY_CHAIN])
    trunk = joints[3] - joints[2]
    head = joints[3] + 0.16 * trunk / np.linalg.norm(trunk)
    pads = data.geom_xpos[_pads][:, 0]
    return {"joints": joints, "head": head, "com": data.subtree_com[1][[0, 2]],
            "sole": np.array([pads.min() - _r, pads.max() + _r])}


REACH = {}
for _balance in (False, True):
    _path = reach(REACH_GOALS, _balance)
    _figures = [reach_figure(q) for q in _path]
    _moved = np.r_[0.0, np.cumsum([np.abs(b["joints"] - a["joints"]).sum() for a, b in zip(_figures, _figures[1:])])]
    _picked = np.searchsorted(_moved, np.linspace(0, _moved[-1], 61))  # frames evenly spread over the motion
    REACH[_balance] = [_figures[min(k, len(_figures) - 1)] for k in _picked]
    _hold = mujoco.MjData(G1)
    _hold.qpos[:] = _path[-1]
    mujoco.mj_forward(G1, _hold)
    REACH[_balance, "fell"] = stand(G1, _hold, 3.0, 300.0, 5.0)["fell"]
_lean, _hips = REACH[False][-1], REACH[True][-1]
REACH_PAST_TOES = _lean["com"][0] - _lean["sole"][1]                      # m, the COM beyond the toes
assert REACH_PAST_TOES > 0.05 and REACH[False, "fell"]                   # "until its centre of mass is past the toes"
assert _hips["sole"][0] < _hips["com"][0] < _hips["sole"][1] and not REACH[True, "fell"]   # held over the feet
assert _hips["joints"][2, 0] < REACH[True][0]["joints"][2, 0] - 0.1     # "the hips go back"

# ---- act 3: the tracking walker (the notebook's 21.6)
_model, _norm, TRACK_CONFIG, TRACK_METRICS, TRACK_REF = load_tracking()   # the policy and its motion, checked
assert round(100 * TRACK_METRICS["track_reward"]) == 98 and TRACK_METRICS["lost"] == 0   # "ninety eight percent", "never loses"
assert TRACK_CONFIG["total_steps"] == 5_000_000                           # "five million steps"


def act(obs):
    with torch.no_grad():
        return _model.act(_norm(torch.as_tensor(obs, dtype=torch.float32)), deterministic=True)[0].numpy()


SEGMENTS = ("torso", "right_thigh", "right_shin", "right_foot", "left_thigh", "left_shin", "left_foot")


def segments(model, data):
    """(7, 2, 2): each capsule's two end points (x, z) in metres."""
    out = []
    for name in SEGMENTS:
        g = model.geom(name).id
        axis, half = data.geom_xmat[g].reshape(3, 3)[:, 2], model.geom_size[g, 1]
        c = data.geom_xpos[g]
        out.append([(c - half * axis)[[0, 2]], (c + half * axis)[[0, 2]]])
    return np.array(out)


def ghost_segments(env):
    g = mujoco.MjData(env.models[0])
    g.qpos[:] = env.reference_pose(env.phase[0])
    g.qpos[0] = env.datas[0].qpos[0]                                     # the ghost's torso at the walker's x
    mujoco.mj_kinematics(env.models[0], g)
    return segments(env.models[0], g)


def record(env, steps, skip=0):
    obs = env.reset()
    for _ in range(skip):
        obs = env.step(act(obs))[0]
    walker, ghost, terms, x = [], [], [], []
    for _ in range(steps):
        walker.append(segments(env.models[0], env.datas[0])); ghost.append(ghost_segments(env))
        x.append(env.datas[0].qpos[0])
        obs, _, terminated, _, _ = env.step(act(obs))
        terms.append([env.last_terms[k][0] for k in ("pose", "speed", "height", "rates")])
        if terminated[0]:
            return None
    return {"walker": np.array(walker), "ghost": np.array(ghost), "terms": np.array(terms), "x": np.array(x)}


TRACKING = record(make_tracking_walker(TRACK_CONFIG, TRACK_REF, 1, seed=8675309), 300, skip=500)


class StandingStart(TrackingWalker):
    def _reset(self, i):
        VecWalker._reset(self, i)                                        # Part 14's standing pose, a random phase


for _seed in range(20):
    STANDING = record(StandingStart(1, TRACK_REF, max_pose_error=np.inf, seed=_seed), 250)
    if STANDING is not None:
        break
_env = StandingStart(32, TRACK_REF, max_pose_error=np.inf, seed=31)
_obs, _alive, _fell = _env.reset(), np.ones(32, dtype=bool), 0
for _ in range(600):
    _obs, _, _term, _trunc, _ = _env.step(act(_obs))
    _fell += int((_alive & _term).sum())
    _alive &= ~(_term | _trunc)
FELL_SHARE = _fell / 32
assert 0.2 <= FELL_SHARE <= 0.35                                          # "about a quarter of the walkers fall"

# ---- act 4: two rates
_VLA_METRICS = hub.load_checkpoint("tinyvla_flow.pt")["metrics"]
VLA_FLOW_CPU = _VLA_METRICS["inference"]["cpu"]["seconds"]
assert 0.015 < VLA_FLOW_CPU < 0.025                                       # "about twenty milliseconds"
_MEASURED_ON = _VLA_METRICS["inference_measured_on"]["cpu"]
assert "build machine's CPU" in _MEASURED_ON and "with 1 thread" in _MEASURED_ON
#   "on one CPU thread of the computer that trained it" (on screen: "one CPU thread, where it was trained")
assert 0.05 < 1 - np.exp(-OMEGA * VLA_FLOW_CPU) < 0.1                     # "nearly a tenth of the shove"
RATES = [(f"joint PD, {1000 * G1.opt.timestep:.0f} ms", G1.opt.timestep),
         (f"Part 19's model, {1000 * VLA_FLOW_CPU:.0f} ms", VLA_FLOW_CPU),
         ("large model, 10 Hz", 0.1), ("large model, 7 Hz", 1 / 7)]
CAUGHT = [BOUND * np.exp(-OMEGA * wait) for _, wait in RATES]
assert 0.29 < 1 - np.exp(-OMEGA * 0.1) < 0.34 and 1 - np.exp(-OMEGA / 7) > 0.34   # "lose about a third, or more"
assert 1 / 7 / G1.opt.timestep > 50                                       # "hundreds of times a second", in between

S1 = 5.5                                                                  # act 1: units per metre
FLOOR_1 = -2.2
X1 = -4.0                                                                 # where the COM starts, on screen
MARK_Y = FLOOR_1 - 0.62                                                   # the capture point's track, below the tags
V_SCALE = 1.6                                                             # act 1: screen units per m/s of speed


def p1(x, z=0.0):
    return np.array([X1 + S1 * x, FLOOR_1 + S1 * z, 0.0])


def pendulum(x, p, xi=None, v=0.0, body=1.0, marker=1.0):
    """The COM at x over the ZMP at p (metres, along x), moving at v (m/s), with the capture point xi drawn when
    given; body and marker are the opacities of the moving body (strut, push, COM, speed) and of the marker."""
    com, zmp = p1(x, ZC), p1(p)
    strut = Line(zmp, com, color=INK, stroke_width=4)
    push = Arrow(zmp, zmp + 0.42 * (com - zmp) / np.linalg.norm(com - zmp), buff=0, color=F_C, stroke_width=6,
                 max_tip_length_to_length_ratio=0.3)
    mark = Triangle(color=X_C, fill_opacity=1).scale(0.11).move_to([p1(xi if xi is not None else 0.0)[0], MARK_Y, 0])
    mark.set_opacity(1.0 if xi is not None else 0.0)
    length = V_SCALE * v
    speed = Arrow(com + 0.16 * RIGHT, com + (0.16 + max(length, 0.05)) * RIGHT, buff=0, color=INK, stroke_width=5,
                  max_tip_length_to_length_ratio=0.35)
    speed.set_opacity(1.0 if length > 0.08 else 0.0)
    com_dot = Dot(com, radius=0.16, color=INK)
    if body < 1.0:
        strut.set_stroke(opacity=body)
        for m in (push, com_dot):
            m.set_opacity(body)
        speed.set_opacity(body if length > 0.08 else 0.0)
    if marker < 1.0:
        mark.set_opacity(marker if xi is not None else 0.0)
    return VGroup(strut, push, com_dot, Dot(zmp, radius=0.1, color=F_C), mark, speed)


S3, FLOOR_3, X3 = 2.9, -2.8, -3.5                                         # act 3: the walker's scale and place
GHOST_OPACITY = 0.5
GHOST_GREY = interpolate_color(BG_C, INK, GHOST_OPACITY)                  # how the ghost looks over the black stage


def stick(segs, x0, color, width, opacity=1.0):
    """The walker as seven lines (torso, then each leg's thigh, shin and foot), the left leg drawn first, behind."""
    lines = VGroup()
    for k in (4, 5, 6, 0, 1, 2, 3):
        a, b = segs[k]
        lines.add(Line([X3 + S3 * (a[0] - x0), FLOOR_3 + S3 * a[1], 0], [X3 + S3 * (b[0] - x0), FLOOR_3 + S3 * b[1], 0],
                       color=color, stroke_width=width, stroke_opacity=opacity * (0.7 if k > 3 else 1.0)))
    return lines


S_R, FLOOR_R = 2.6, -2.5                                                  # act 2's reach: units per metre, floor


def reach_drawing(fig, x_base):
    """One frame of the side view of a reach: the body, its COM with a plumb line to the floor, and the soles."""
    def at(p):
        return np.array([x_base + S_R * p[0], FLOOR_R + S_R * p[1], 0.0])
    j = fig["joints"]
    sole = Line(at([fig["sole"][0], 0.0]) + 0.05 * UP, at([fig["sole"][1], 0.0]) + 0.05 * UP, color=MUTED,
                stroke_width=10)
    body = VGroup(*[Line(at(j[k]), at(j[k + 1]), color=INK, stroke_width=6) for k in (0, 1, 2, 3, 4)])
    head = Circle(radius=0.07 * S_R, color=INK, stroke_width=6).move_to(at(fig["head"]))
    com = Dot(at(fig["com"]), radius=0.12, color=INK)
    plumb = DashedVMobject(Line(at(fig["com"]), at([fig["com"][0], 0.0])), num_dashes=14).set_stroke(INK, width=3)
    foot_of = Dot(at([fig["com"][0], 0.0]), radius=0.07, color=INK)
    past = max(fig["sole"][0] - fig["com"][0], fig["com"][0] - fig["sole"][1], 0.0)   # m outside the sole
    ring = Circle(radius=0.17, color=EMPH, stroke_width=4).move_to(foot_of)  # lit as the COM leaves the sole
    ring.set_stroke(opacity=min(1.0, past / 0.03))
    return VGroup(sole, body, head, plumb, foot_of, com, ring)


class Part21(R101Scene):
    def construct(self):
        title_card(self, 21)
        self.hook()
        self.balance()
        self.walking()
        self.tracking()
        self.two_rates()
        end_act(self)
        with self.say("Balance is a race against an exponential: keep the capture point inside the feet, and act "
                      "in time.") as tr:
            takeaway(self, "Keep the capture point inside the feet, in time", keep=[self.header],
                     hold=max(2.0, tr.duration - 1.2))
        with self.say("In the loop, this part filled planning and control: a plan for where the floor pushes, and a "
                      "fast controller that keeps it. Next, the map of the whole course."):
            loop_outro(self, 21)

    # ------------------------------------------------------------------------------------------------ hook
    def hook(self):
        picture = ImageMobject(G1_PICTURE).scale_to_fit_height(4.6).move_to([-3.2, -0.4, 0])
        frame = SurroundingRectangle(picture, buff=0, color=MUTED, stroke_width=2)
        soles = [on_picture(picture, p) for p in SOLE_PIXELS]
        low, high = np.min(soles, axis=0), np.max(soles, axis=0)
        feet = RoundedRectangle(corner_radius=0.12, width=high[0] - low[0] + 0.5, height=high[1] - low[1] + 0.4,
                                color=EMPH, stroke_width=4).move_to((low + high) / 2)
        floor_push = VGroup(*[Arrow(p + 0.75 * DOWN, p + 0.08 * DOWN, buff=0, color=F_C, stroke_width=6,
                                    max_tip_length_to_length_ratio=0.3)
                              for p in (np.array([low[0] + 0.1, low[1], 0]), np.array([high[0] - 0.1, low[1], 0]))])
        torso = on_picture(picture, TORSO_PIXEL)
        shove = Arrow(torso + 1.6 * LEFT, torso + 0.25 * LEFT, buff=0, color=F_C, stroke_width=8,
                      max_tip_length_to_length_ratio=0.25)
        question = VGroup(T("Shove a humanoid.", size=36, color=LIT_C),
                          T("What decides whether", size=36, color=LIT_C),
                          T("it stays up?", size=36, color=LIT_C)).arrange(DOWN, aligned_edge=LEFT, buff=0.2)
        question.move_to([3.4, 0.2, 0])
        with self.say("A humanoid stands on two small feet, and the only thing it can push on is the floor.") as tr:
            self.play(FadeIn(picture), Create(frame), run_time=1.2)
            self.play(Create(feet), run_time=1.0)
            self.wait(max(0.1, tr.get_remaining_duration() - 1.4))
            self.play(LaggedStart(*[GrowArrow(a) for a in floor_push], lag_ratio=0.3), run_time=1.4)
        with self.say("So when something shoves it, what decides whether it stays up?") as tr:
            self.play(FadeOut(feet), GrowArrow(shove), run_time=1.0)
            self.wait(max(0.1, tr.get_remaining_duration() - 1.5))
            self.play(FadeIn(question, shift=0.2 * UP), run_time=1.5)
        self.wait(1.2)
        self.hook_picture = Group(picture, frame)
        end_act(self, keep=[picture, frame])

    # ------------------------------------------------------------------------------------------------ act 1
    def balance(self):
        floor = Line([-6.4, FLOOR_1, 0], [-1.0, FLOOR_1, 0], color=MUTED, stroke_width=3)
        foot = Rectangle(width=S1 * (TOE + HEEL), height=0.16, color=MUTED, fill_color=MUTED, fill_opacity=0.5,
                         stroke_width=2)
        foot.move_to(p1((TOE - HEEL) / 2) + 0.08 * UP)
        body = pendulum(0.0, 0.0)
        com_tag = label("centre of mass", size=28, color=INK).next_to(body[2], RIGHT, buff=0.3)
        zmp_tag = label("zero-moment point", size=26, color=F_C).move_to([p1((TOE - HEEL) / 2)[0], MARK_Y - 0.45, 0])
        with self.say("Keep only what decides it. All the mass at one point, the centre of mass, high above the "
                      "foot.") as tr:
            self.play(FadeOut(self.hook_picture, target_position=body[2].get_center(), scale=0.04),
                      FadeIn(body[2], scale=0.3), run_time=2.2)
            self.remove(*self.hook_picture)
            self.play(FadeIn(com_tag), Create(floor), FadeIn(foot), run_time=1.2)
            self.wait(max(0.1, tr.get_remaining_duration()))
        with self.say("The floor pushes back along a strut, from one point under the foot: the zero moment "
                      "point.") as tr:
            self.play(Create(body[0]), GrowArrow(body[1]), FadeIn(body[3]), run_time=1.8)
            self.wait(max(0.1, tr.get_remaining_duration() - 1.2))
            self.play(FadeIn(zmp_tag), Indicate(body[3], color=F_C, scale_factor=1.6), run_time=1.2)
        self.add(body)
        toe_tag = label("toes", size=26).next_to(p1(TOE), DOWN, buff=0.12).shift(0.3 * RIGHT)
        heel_tag = label("heel", size=26).next_to(p1(-HEEL), DOWN, buff=0.12).shift(0.3 * LEFT)
        with self.say("The floor can only push, so that point never leaves the foot."):
            self.play(Indicate(foot, color=EMPH, scale_factor=1.05), FadeIn(toe_tag), FadeIn(heel_tag), run_time=1.6)

        axes = Axes(x_range=[0, 1.2, 0.4], y_range=[0, 25, 5], x_length=5.0, y_length=3.4, tips=False,
                    axis_config={"color": MUTED, "include_numbers": True, "font_size": 26}).move_to([3.4, 0.0, 0])
        ax_x = label("time (s)", size=26).next_to(axes.x_axis, DOWN, buff=0.45)
        ax_y = label("ahead of the ZMP (cm)", size=26).next_to(axes, UP, buff=0.25)
        top = np.searchsorted(FALL_X, 0.25)                                # where the curve leaves the axes' top
        t_top = np.interp(0.25, FALL_X, FALL_T)
        curve_t, curve_x = np.r_[FALL_T[:top], t_top], np.r_[FALL_X[:top], 0.25]
        curve = VMobject()

        def falling(alpha):
            k = max(1, int(alpha * (len(FALL_T) - 1)))
            shown = max(2, np.searchsorted(curve_t, FALL_T[k], side="right"))
            line = axes.plot_line_graph(curve_t[:shown], 100 * curve_x[:shown], add_vertex_dots=False,
                                        line_color=INK, stroke_width=4)
            return VGroup(pendulum(min(FALL_X[k], 0.6), 0.0), line)

        moving = VGroup(pendulum(0.01, 0.0), curve)
        self.remove(body)
        self.add(moving)
        with self.say("And the centre of mass falls away from it, faster the further it is. One centimetre ahead "
                      "becomes twenty in about a second.") as tr:
            self.play(FadeOut(com_tag), Create(axes), FadeIn(ax_x), FadeIn(ax_y), run_time=1.2)
            self.play(rebuild(moving, falling, rate_func=linear), run_time=max(1.5, tr.get_remaining_duration()))
        self.wait(0.5)

        # the capture point: the shove's state, the COM at 0 moving at v0, the ZMP still under it
        v0 = TOE * OMEGA
        rest = pendulum(0.0, 0.0)
        moving_on = pendulum(0.0, 0.0, v=v0)
        speed_tag = label("speed", size=26, color=INK).next_to(moving_on[5], UP, buff=0.12)
        at_position = pendulum(0.0, 0.0, xi=0.0, v=v0)
        ahead = pendulum(0.0, 0.0, xi=capture_point(0.0, v0, ZC), v=v0)
        formula = VGroup(MathTex(r"\text{capture point}", font_size=40, color=X_C),
                         MathTex(r"= \text{position} + \text{speed} / \omega", font_size=40, color=INK)
                         ).arrange(RIGHT, buff=0.15)
        omega_note = MathTex(r"\omega = \sqrt{g / \text{height}}", font_size=34, color=MUTED)
        formula_group = VGroup(formula, omega_note).arrange(DOWN, buff=0.25).move_to([2.9, 0.4, 0])
        xi_tag = label("capture point", size=26, color=X_C).next_to(ahead[4], RIGHT, buff=0.2)
        with self.say("Now give the centre of mass a speed. Add to its position that speed, divided by a rate set "
                      "by the height. That point is the capture point.") as tr:
            self.play(FadeOut(axes), FadeOut(ax_x), FadeOut(ax_y), FadeOut(moving), FadeIn(rest), run_time=1.0)
            self.play(rest.animate.become(moving_on), FadeIn(speed_tag), run_time=0.8)
            self.play(rest.animate.become(at_position), FadeIn(formula[0]), run_time=0.8)
            self.play(rest.animate.become(ahead), FadeIn(formula[1]), FadeIn(omega_note), run_time=2.0)
            self.wait(max(0.1, tr.get_remaining_duration() - 1.2))
            self.play(FadeIn(xi_tag), Indicate(rest[4], color=X_C, scale_factor=1.6), run_time=1.2)

        def shove(ratio, zmp_from=TOE):
            """A shove's motion; a runaway fades out as it leaves the stage (the marker past 0.7 m, the body from
            0.35 m) and ends where the body reaches 0.7 m."""
            x_path, v_path = SHOVES[ratio]
            xi_path = capture_point(x_path, v_path, ZC)
            last = min(len(SHOVE_T) - 1, int(np.searchsorted(x_path, 0.7)))

            def build(alpha):
                k = int(alpha * last)
                return pendulum(x_path[k], zmp_from, xi=xi_path[k], v=min(v_path[k], 1.2),
                                body=np.clip((0.7 - x_path[k]) / 0.35, 0.0, 1.0),
                                marker=np.clip((xi_path[last] - xi_path[k]) / (xi_path[last] - 0.7), 0.0, 1.0)
                                if xi_path[last] > 0.7 else 1.0)
            return build

        start_1 = shove(1.0)(0.0)
        with self.say("Push the floor from there, and the body glides to rest above it.") as tr:
            self.play(FadeOut(speed_tag), rest.animate.become(start_1), run_time=1.0)
            self.play(rebuild(rest, shove(1.0), rate_func=linear), run_time=max(2.0, tr.get_remaining_duration()))

        verdicts = VGroup(VGroup(label("capture point at or behind the toes:", size=26, color=INK),
                                 label("the ankles stop the body", size=26, color=INK)),
                          VGroup(label("capture point beyond the toes:", size=26, color=EMPH),
                                 label("only a step can stop it", size=26, color=EMPH)))
        for verdict in verdicts:
            verdict.arrange(DOWN, aligned_edge=LEFT, buff=0.1)
        verdicts.arrange(DOWN, aligned_edge=LEFT, buff=0.35).move_to([0.5, -1.6, 0], aligned_edge=LEFT)
        with self.say("If the capture point stays at or behind the toes, the ankles can stop the body. A harder "
                      "shove puts it beyond them, and then nothing can, except a step.") as tr:
            self.play(FadeIn(verdicts[0][0]), Indicate(rest[4], color=X_C, scale_factor=1.6), run_time=1.4)
            self.play(FadeIn(verdicts[0][1]), Indicate(foot, color=EMPH, scale_factor=1.05), run_time=1.4)
            self.wait(max(0.1, tr.get_remaining_duration() - 4.0))
            self.play(rest.animate.become(pendulum(0.0, 0.0)), FadeOut(xi_tag), run_time=0.6)
            self.play(rebuild(rest, shove(1.25), rate_func=linear), run_time=2.6)
            self.play(FadeIn(verdicts[1]), run_time=0.8)
        self.wait(1.5)

        # the G1's numbers
        bars = VGroup()
        rows = [("capture point bound", BOUND, 0.25), ("joint PD, damped legs", DAMPED_PUSH, 0.75),
                ("joint PD", PD_PUSH, 0.75)]
        for k, (name, value, fill) in enumerate(rows):
            y = 1.0 - 1.1 * k
            bar = Rectangle(width=0.18 * value, height=0.45, color=F_C, fill_color=F_C, fill_opacity=fill,
                            stroke_width=2).move_to([1.8 + 0.09 * value, y, 0])
            name_tag = label(name, size=26, color=INK)
            bars.add(VGroup(name_tag.move_to([1.6 - name_tag.width / 2, y, 0]), bar,
                            label(f"{value:.1f} N·s", size=26, color=INK).next_to(bar, RIGHT, buff=0.15)))
        heading = label("largest forward shove: bound and measured", size=28, color=INK).move_to([2.6, 2.3, 0])
        film = ImageMobject(G1_PICTURE).scale_to_fit_height(3.0).move_to([-4.25, -0.45, 0])
        rgba = [np.dstack([f, np.full(f.shape[:2], 255, np.uint8)]) for f in REBOUND_FRAMES]
        torso = on_picture(film, TORSO_PIXEL)
        push_arrow = Arrow(torso + 1.1 * LEFT, torso + 0.15 * LEFT, buff=0, color=F_C, stroke_width=7,
                           max_tip_length_to_length_ratio=0.3).set_opacity(0.0)
        film_tag = label(f"shoved forward with {REBOUND_J:.1f} N·s", size=26, color=INK).next_to(film, DOWN, buff=0.2)
        fall_tag = label("it falls backwards", size=26, color=INK).next_to(film_tag, DOWN, buff=0.12)
        t_push = 0.5

        def play_film(group, alpha):
            image, arrow = group
            k = min(len(rgba) - 1, int(alpha * (len(rgba) - 1) + 0.5))
            image.pixel_array = rgba[k]
            image.orig_alpha_pixel_array = rgba[k][:, :, 3].copy()
            arrow.set_opacity(1.0 if t_push - 0.05 <= k * REBOUND_FRAME_DT <= t_push + 0.25 else 0.0)

        with self.say("For the robot of this part, the capture point allows a shove of fifteen newton seconds.") as tr:
            self.play(*[FadeOut(m) for m in (rest, verdicts, floor, foot, zmp_tag, toe_tag, heel_tag, formula_group)],
                      run_time=0.8)
            self.play(FadeIn(film), FadeIn(heading), FadeIn(bars[0]), run_time=1.4)
            self.wait(max(0.1, tr.get_remaining_duration()))
        with self.say("Its simple joint controller survives only five.") as tr:
            self.play(FadeIn(bars[2]), run_time=1.2)
            self.wait(max(0.1, tr.get_remaining_duration()))
        self.add(push_arrow)
        with self.say("Just above that, the joints act like springs: the body springs back and falls backwards over "
                      "its heels.") as tr:
            self.play(FadeIn(film_tag), run_time=0.6)
            self.play(UpdateFromAlphaFunc(Group(film, push_arrow), play_film), rate_func=linear,
                      run_time=max(2.0, tr.get_remaining_duration() - 0.8))
            self.play(FadeIn(fall_tag), run_time=0.8)
        with self.say("More damping in the legs brings it to nine.") as tr:
            self.play(FadeIn(bars[1]), run_time=1.2)
            self.wait(max(0.1, tr.get_remaining_duration()))
        self.wait(1.0)
        end_act(self)

    # ------------------------------------------------------------------------------------------------ act 2
    def walking(self):
        s, ox, oy = 5.6, -5.6, 0.7

        def q(xy):
            return np.array([ox + s * xy[0], oy + s * xy[1], 0.0])

        prints = VGroup(*[Rectangle(width=s * SOLE[0], height=s * SOLE[1], color=MUTED, fill_color=MUTED,
                                    fill_opacity=0.35, stroke_width=2).move_to(q(f)) for f in STEPS])
        plan = DashedVMobject(VMobject().set_points_as_corners([q(p) for p in REF[::5]]), num_dashes=120)
        plan.set_stroke(REF_C, width=3)

        def sample(kind):
            if kind == "prints":
                return Rectangle(width=0.5, height=0.2, color=MUTED, fill_color=MUTED, fill_opacity=0.35,
                                 stroke_width=2)
            if kind == "plan":
                return DashedLine(ORIGIN, 0.6 * RIGHT, color=REF_C, stroke_width=3, dash_length=0.08)
            return Line(ORIGIN, 0.6 * RIGHT, color=F_C if kind == "zmp" else INK, stroke_width=3 if kind == "zmp" else 4)

        keys = VGroup(*[VGroup(sample(kind), label(text, size=26, color=color)).arrange(RIGHT, buff=0.2)
                        for kind, text, color in [("prints", "footprints, seen from above", MUTED),
                                                  ("plan", "plan for the push (ZMP)", REF_C),
                                                  ("zmp", "the push, realised", F_C),
                                                  ("com", "centre of mass", INK)]])
        keys.arrange(DOWN, aligned_edge=LEFT, buff=0.18).move_to([-3.0, -2.1, 0])
        with self.say("Walking moves the support from foot to foot. So plan where the floor must push: over one foot, "
                      "sliding to the next, step after step.") as tr:
            self.play(LaggedStart(*[FadeIn(p) for p in prints], lag_ratio=0.15), FadeIn(keys[0]), run_time=2.0)
            self.play(Create(plan, rate_func=linear), FadeIn(keys[1]), run_time=max(2.0, tr.get_remaining_duration()))

        def walk(alpha):
            k = max(2, int(alpha * (len(WALK_T) - 1)))
            lit = VGroup(*[Rectangle(width=s * SOLE[0], height=s * SOLE[1], color=EMPH, stroke_width=4).move_to(q(f))
                           for f in stance_feet(STEPS, 0.8, 0.2, WALK_T[k])])
            if len(lit) == 1:
                lit.add(lit[0].copy().set_stroke(opacity=0))                 # the same structure on every frame
            com = VMobject().set_points_as_corners([q(p) for p in COM_PATH[:k + 1:3]] + [q(COM_PATH[k])])
            zmp = VMobject().set_points_as_corners([q(p) for p in ZMP_PATH[:k + 1:3]] + [q(ZMP_PATH[k])])
            com.set_stroke(INK, width=4)
            zmp.set_stroke(F_C, width=3)
            return VGroup(lit, zmp, com, Dot(q(ZMP_PATH[k]), radius=0.09, color=F_C),
                          Dot(q(COM_PATH[k]), radius=0.12, color=INK))

        trace = walk(0.0)
        self.add(trace)
        with self.say("Then find a motion of the body whose push follows that plan. It must lean towards the next "
                      "foot before it gets there, so the controller reads the plan more than a second ahead.") as tr:
            self.play(FadeIn(keys[2:]), run_time=0.8)
            self.play(rebuild(trace, walk, rate_func=linear), run_time=max(4.0, tr.get_remaining_duration()))
        spare = label(f"the push stays at least {100 * MARGIN:.1f} cm inside the feet", size=28,
                      color=INK).move_to([0.6, 2.5, 0])
        with self.say("The centre of mass weaves gently between the footprints, and the push stays inside the feet, "
                      "with three centimetres to spare.") as tr:
            self.play(Indicate(trace[2], color=EMPH, scale_factor=1.0), run_time=2.2)
            self.play(Indicate(trace[1], color=EMPH, scale_factor=1.0), FadeIn(spare), run_time=1.8)
            self.wait(max(0.1, tr.get_remaining_duration()))
        self.wait(0.5)

        # the same rule when the robot reaches: the notebook's 21.5, seen from the side
        bases = {False: -4.4, True: 1.9}
        figures = {b: reach_drawing(REACH[b][0], x) for b, x in bases.items()}
        floors = VGroup(*[Line([x - 1.7, FLOOR_R, 0], [x + 2.3, FLOOR_R, 0], color=MUTED, stroke_width=3)
                          for x in bases.values()])
        goals = VGroup(*[VGroup(Line(UP, DOWN), Line(LEFT, RIGHT)).set_stroke(X_C, 4).scale(0.15).move_to(
            [x + S_R * REACH_GOALS[0, 0], FLOOR_R + S_R * REACH_GOALS[0, 2], 0]) for x in bases.values()])
        titles = VGroup(label("hands only", size=28, color=INK).move_to([bases[False] + 0.5, 2.1, 0]),
                        label("centre of mass first, then hands", size=28, color=INK).move_to([bases[True] + 0.5, 2.1, 0]))
        goal_tag = label("hands' target", size=26, color=X_C).next_to(goals[0], RIGHT, buff=0.2)
        past = label(f"centre of mass {100 * REACH_PAST_TOES:.0f} cm past the toes", size=26, color=EMPH)
        past.move_to([bases[False] + 0.7, FLOOR_R - 0.55, 0])
        over = label("centre of mass over the feet", size=26, color=INK).move_to([bases[True] + 0.5, FLOOR_R - 0.55, 0])
        with self.say("The same rule decides how a humanoid reaches. Ask only for the hands, and the body leans "
                      "forward until its centre of mass is past the toes.") as tr:
            self.play(*[FadeOut(m) for m in (prints, plan, trace, keys, spare)], run_time=0.8)
            self.play(FadeIn(floors), FadeIn(figures[False]), FadeIn(figures[True]), FadeIn(titles), FadeIn(goals),
                      FadeIn(goal_tag), run_time=1.2)
            self.play(rebuild(figures[False], lambda a: reach_drawing(REACH[False][int(a * (len(REACH[False]) - 1))],
                                                                     bases[False]), rate_func=smooth),
                      run_time=max(2.0, tr.get_remaining_duration() - 0.8))
            self.play(FadeIn(past), run_time=0.8)
        hips = figures[True]
        hip_end = np.array([bases[True] + S_R * REACH[True][-1]["joints"][2, 0], FLOOR_R + S_R * REACH[True][-1]["joints"][2, 1], 0])
        hips_arrow = Arrow(hip_end + 0.75 * LEFT + 0.8 * UP, hip_end + 0.12 * LEFT + 0.1 * UP, buff=0, color=EMPH,
                           stroke_width=5, max_tip_length_to_length_ratio=0.3)
        hips_tag = label("the hips go back", size=26, color=EMPH).next_to(hips_arrow.get_start(), UP, buff=0.1)
        with self.say("Hold the centre of mass first, and the hips go back by themselves.") as tr:
            self.play(rebuild(hips, lambda a: reach_drawing(REACH[True][int(a * (len(REACH[True]) - 1))],
                                                           bases[True]), rate_func=smooth),
                      run_time=max(2.0, tr.get_remaining_duration() - 1.0))
            self.play(FadeIn(over), GrowArrow(hips_arrow), FadeIn(hips_tag), run_time=1.0)
        self.wait(1.0)
        end_act(self)

    # ------------------------------------------------------------------------------------------------ act 3
    def tracking(self):
        floor = Line([-6.4, FLOOR_3, 0], [-0.8, FLOOR_3, 0], color=MUTED, stroke_width=3)

        def scene_at(run, k):
            x0 = run["x"][k]
            ticks = VGroup(*[Line([X3 + S3 * (m - x0), FLOOR_3, 0], [X3 + S3 * (m - x0), FLOOR_3 - 0.15, 0],
                                  color=MUTED, stroke_width=2)
                             for m in np.arange(np.floor(x0) - 2, np.floor(x0) + 3, 0.25)
                             if -6.3 < X3 + S3 * (m - x0) < -0.9][:16])
            while len(ticks) < 16:
                ticks.add(Line(ORIGIN, ORIGIN, stroke_opacity=0))
            return VGroup(ticks, stick(run["walker"][k], x0, LEARN_C, 9),
                          stick(run["ghost"][k], x0, INK, 18, opacity=GHOST_OPACITY))      # see-through, in front

        weights = (0.6, 0.2, 0.1, 0.1)
        names = ("pose", "speed", "height", "rates")
        unit = 5.0                                                        # bar units per unit of reward

        def bars_at(values):
            group = VGroup()
            for k, (w, v) in enumerate(zip(weights, values)):
                x = 1.2 + 1.25 * k
                group.add(Rectangle(width=0.7, height=max(0.01, unit * v), color=INK, fill_color=INK,
                                    fill_opacity=0.6, stroke_width=0).move_to([x, -2.4 + unit * v / 2, 0]))
            return group

        frames = VGroup()
        for k, (w, name) in enumerate(zip(weights, names)):
            x = 1.2 + 1.25 * k
            frames.add(DashedVMobject(Rectangle(width=0.7, height=unit * w).move_to([x, -2.4 + unit * w / 2, 0]),
                                      num_dashes=24).set_stroke(MUTED, width=2))
            frames.add(label(name, size=26).move_to([x, -2.75, 0]))
            frames.add(label(f"{w:g}", size=26).move_to([x, -2.4 + unit * w + 0.3, 0]))
        heading = label("reward this step, against each weight", size=26).move_to([3.1, 1.6, 0])
        walker = scene_at(TRACKING, 0)
        bars = bars_at(TRACKING["terms"][0])
        ghost_tag = label("the reference: a see-through ghost", size=26, color=GHOST_GREY).move_to([-3.6, 2.6, 0])
        walker_tag = label("the learned walker", size=26, color=LEARN_C).move_to([-3.6, 2.1, 0])
        with self.say("Many of today's learned controllers learn something simpler: to follow a motion. Here, a walk "
                      "is drawn as a see-through ghost, and the walker is paid at every step for being where the ghost "
                      "is.") as tr:
            self.play(Create(floor), FadeIn(walker), FadeIn(ghost_tag), FadeIn(walker_tag), run_time=1.5)
            self.play(UpdateFromAlphaFunc(walker, lambda m, a: m.become(scene_at(TRACKING, int(a * 149)))),
                      rate_func=linear, run_time=max(2.0, tr.get_remaining_duration()))

        def both(alpha, start=150, n=150):
            k = start + int(alpha * (n - 1))
            return VGroup(scene_at(TRACKING, k), bars_at(TRACKING["terms"][k]))

        live = VGroup(walker, bars)
        with self.say("Four terms, each an exponential of an error. The pose weighs most. Each is bounded and never "
                      "negative, so staying alive always pays.") as tr:
            self.play(FadeIn(frames), FadeIn(heading), FadeIn(bars), run_time=1.2)
            self.play(rebuild(live, both, rate_func=linear), run_time=max(2.0, tr.get_remaining_duration()))
        result = VGroup(label(f"{TRACK_CONFIG['total_steps']:,} steps of PPO (Part 14)", size=26),
                        label(f"{TRACK_METRICS['track_reward']:.3f} of a possible 1 per step", size=26),
                        label(f"lost the ghost in {100 * TRACK_METRICS['lost']:.0f}% of episodes", size=26))
        result.arrange(DOWN, aligned_edge=LEFT, buff=0.15).move_to([3.1, 2.5, 0])
        with self.say("Episodes start anywhere along the motion, and end as soon as the walker loses it. After five "
                      "million steps of the reinforcement learning of part fourteen, it earns ninety eight percent of "
                      "the possible reward, and never loses its ghost.") as tr:
            self.play(FadeOut(heading), run_time=0.5)
            self.play(rebuild(live, lambda a: both(a, start=0, n=300), rate_func=linear),
                      run_time=max(2.0, tr.get_remaining_duration() - 1.4))
            self.play(FadeIn(result), run_time=1.2)
        self.wait(0.5)

        standing_tag = label(f"from standing: {round(32 * FELL_SHARE)} of 32 walkers fell", size=26,
                             color=INK).move_to([3.1, 2.5, 0])
        start_scene = scene_at(STANDING, 0)

        def stand_up(alpha):
            k = int(alpha * (len(STANDING["x"]) - 1))
            return VGroup(scene_at(STANDING, k), bars_at(STANDING["terms"][k]))

        with self.say("But it knows the motion only from inside. Started from standing, it lurches after its ghost, "
                      "and about a quarter of the walkers fall.") as tr:
            self.play(live.animate.become(VGroup(start_scene, bars_at(STANDING["terms"][0]))), FadeOut(result),
                      run_time=0.8)
            self.play(rebuild(live, stand_up, rate_func=linear), run_time=max(3.0, tr.get_remaining_duration() - 1.0))
            self.play(FadeIn(standing_tag), run_time=1.0)
        self.wait(0.5)
        real = VGroup(label("real humanoids:", size=28, color=INK),
                      label("hours of human motion capture", size=26),
                      label("mapped onto the robot's own body", size=26),
                      label("physics randomised in simulation", size=26)).arrange(DOWN, aligned_edge=LEFT, buff=0.15)
        real.move_to([3.1, 2.3, 0])
        with self.say("Real humanoids learn this way from hours of human motion capture, mapped onto their own "
                      "bodies, with the physics randomised in simulation.") as tr:
            self.play(FadeOut(standing_tag), live.animate.become(both(0.0, start=0, n=300)), run_time=0.6)
            self.play(LaggedStart(*[FadeIn(r) for r in real], lag_ratio=0.5),
                      rebuild(live, lambda a: both(a, start=0, n=300), rate_func=linear),
                      run_time=max(1.5, tr.duration - 1.0))
        self.wait(1.0)
        end_act(self)

    # ------------------------------------------------------------------------------------------------ act 4
    def two_rates(self):
        x0, x1, horizon = -5.7, -0.8, 0.2                                 # the time axis: 0 to 0.2 s after a shove

        def tx(t):
            return x0 + (x1 - x0) * t / horizon

        rows = [([f"fast controller, every {1000 * G1.opt.timestep:.0f} ms"], G1.opt.timestep, INK, 2.55),
                ([f"Part 19's model, every {1000 * VLA_FLOW_CPU:.0f} ms", "one CPU thread, where it was trained"],
                 VLA_FLOW_CPU, LEARN_C, 1.45),
                (["a large model, 7 times a second"], 1 / 7, LEARN_C, 0.5)]
        lanes = VGroup()
        for lines, period, color, y in rows:
            ticks = VGroup(*[Line([tx(t), y - 0.13, 0], [tx(t), y + 0.13, 0], color=color,
                                  stroke_width=2 if period < 0.01 else 4)
                             for t in np.arange(0, horizon + 1e-9, period)])
            tag = VGroup(*[label(line, size=26, color=color) for line in lines]).arrange(DOWN, aligned_edge=LEFT,
                                                                                        buff=0.08)
            lanes.add(VGroup(tag.move_to([x0, y + 0.2, 0], aligned_edge=DL), ticks))

        growth = Axes(x_range=[0, horizon, 0.05], y_range=[1, 2.2, 0.5], x_length=x1 - x0, y_length=2.3, tips=False,
                      axis_config={"color": MUTED})
        growth.shift(np.array([x0, -2.45, 0]) - growth.c2p(0, 1))
        numbers = VGroup(*[label(f"{t:g}", size=26).next_to(growth.c2p(t, 1), DOWN, buff=0.15)
                           for t in (0, 0.05, 0.1, 0.15, 0.2)])
        factors = VGroup(*[label(f"×{v:g}", size=26).next_to(growth.c2p(0, v), LEFT, buff=0.12) for v in (1, 1.5, 2)])
        axis_tag = label("time after a shove (s)", size=26).next_to(numbers, DOWN, buff=0.12)
        y_tag = label("capture point", size=26, color=X_C).move_to(growth.c2p(0.07, 2.2) + 0.25 * DOWN)
        plot = VGroup(growth, numbers, factors, axis_tag)
        sweep_t = np.linspace(0, horizon, 201)
        curve = VMobject()

        def runaway(alpha):
            k = max(2, int(alpha * (len(sweep_t) - 1)) + 1)
            line = VMobject().set_points_as_corners([growth.c2p(t, np.exp(OMEGA * t)) for t in sweep_t[:k]])
            line.set_stroke(X_C, width=4)
            return VGroup(line, Dot(growth.c2p(sweep_t[k - 1], np.exp(OMEGA * sweep_t[k - 1])), radius=0.07,
                                    color=X_C))

        def answer_mark(lane, period):
            """Where a lane's first answer meets the curve: a dashed drop from the lane, a dot, and the factor read
            off at the right of the plot (a dashed line under the curve leads to it)."""
            point = growth.c2p(period, np.exp(OMEGA * period))
            gaps = [(rows[k][3] - 0.15, rows[k][3] + 0.55) for k in range(lane + 1, len(rows))]   # lanes it passes
            ends = [rows[lane][3] - 0.15, *[y for gap in gaps for y in gap[::-1]], point[1]]
            drop = VGroup(*[DashedLine([tx(period), top, 0], [tx(period), bottom, 0], color=rows[lane][2],
                                       stroke_width=2, dash_length=0.08)
                            for top, bottom in zip(ends[::2], ends[1::2])])
            tag = label(f"×{np.exp(OMEGA * period):.2f}", size=26, color=X_C)
            tag.move_to([x1 + 0.2 + tag.width / 2, point[1], 0])
            lead = DashedLine(point + 0.1 * RIGHT, [x1 + 0.1, point[1], 0], color=X_C, stroke_width=2, dash_length=0.08)
            return VGroup(drop, Dot(point, radius=0.07, color=X_C), lead, tag)

        marks = [answer_mark(1, VLA_FLOW_CPU), answer_mark(2, 1 / 7)]
        with self.say("Could the model of part nineteen, which reads the camera and the instruction, also keep a "
                      "humanoid upright?") as tr:
            self.play(FadeIn(plot), FadeIn(lanes[0][0]), FadeIn(lanes[1][0]), run_time=1.2)
            self.play(Create(lanes[0][1], lag_ratio=1.0), Create(lanes[1][1], lag_ratio=1.0), rate_func=linear,
                      run_time=max(1.5, tr.get_remaining_duration()))

        bars = VGroup()
        for k, ((name, wait), caught) in enumerate(zip(RATES, CAUGHT)):
            y = 1.95 - 0.8 * k
            bar = Rectangle(width=0.1 * caught, height=0.4, color=F_C, fill_color=F_C, fill_opacity=0.75,
                            stroke_width=0).move_to([4.05 + 0.05 * caught, y, 0])
            name_tag = label(name, size=26, color=INK)
            bars.add(VGroup(name_tag.move_to([3.9 - name_tag.width / 2, y, 0]), bar,
                            label(f"{caught:.1f}", size=26, color=INK).next_to(bar, RIGHT, buff=0.12)))
        bars_head = label("largest shove still caught (N·s)", size=28, color=INK).move_to([3.3, 2.75, 0])
        self.add(curve)
        with self.say("While it thinks, the capture point runs away, exponentially.") as tr:
            self.play(FadeIn(y_tag), run_time=0.6)
            self.play(rebuild(curve, runaway, rate_func=linear), run_time=max(1.5, tr.get_remaining_duration() - 1.0))
            self.play(FadeIn(marks[0]), run_time=1.0)
        with self.say("That model answers in about twenty milliseconds on one CPU thread of the computer that "
                      "trained it, which already costs nearly a tenth of the shove the robot could take.") as tr:
            def until(fraction):
                """Wait until `fraction` of the line has been spoken (read off the clip's word timings)."""
                self.wait(max(0.1, fraction * tr.duration - (tr.duration - tr.get_remaining_duration())))

            self.play(Indicate(lanes[1][0][0], color=LEARN_C, scale_factor=1.1), run_time=1.4)   # "twenty milliseconds"
            until(0.27)                                                                         # "on one CPU thread"
            self.play(Indicate(lanes[1][0][1], color=LEARN_C, scale_factor=1.1), run_time=2.0)
            until(0.58)                                                                         # "which already costs"
            self.play(Indicate(marks[0][3], color=X_C, scale_factor=1.5), run_time=1.4)
            self.wait(max(0.1, tr.get_remaining_duration() - 3.0))
            self.play(FadeIn(bars_head), FadeIn(bars[0][0]), GrowFromEdge(bars[0][1], LEFT), FadeIn(bars[0][2]),
                      run_time=1.2)
            self.play(FadeIn(bars[1][0]), GrowFromEdge(bars[1][1], LEFT), FadeIn(bars[1][2]), run_time=1.8)
        with self.say("The large models of two published humanoids answer seven to ten times a second, and lose about "
                      "a third, or more.") as tr:
            self.play(FadeIn(lanes[2]), run_time=1.0)
            self.play(FadeIn(marks[1]), run_time=1.0)
            self.play(*[anim for bar in bars[2:] for anim in (FadeIn(bar[0]), GrowFromEdge(bar[1], LEFT), FadeIn(bar[2]))],
                      run_time=max(1.2, tr.get_remaining_duration()))

        # the two loops: a slow model hands its targets to a fast controller that ticks in between
        fast_box = RoundedRectangle(corner_radius=0.15, width=4.2, height=1.45, color=INK, stroke_width=3)
        fast_box.move_to([4.0, 1.75, 0])
        slow_box = RoundedRectangle(corner_radius=0.15, width=4.2, height=1.45, color=LEARN_C, stroke_width=3)
        slow_box.move_to([4.0, -1.75, 0])
        fast_text = VGroup(label("fast controller", size=28, color=INK), label("keeps the robot upright", size=26),
                           label(f"every {1000 * G1.opt.timestep:.0f} ms", size=26)).arrange(DOWN, buff=0.08)
        fast_text.move_to(fast_box)
        slow_text = VGroup(label("slow model", size=28, color=LEARN_C), label("decides what to do", size=26),
                           label("7 to 10 times a second", size=26)).arrange(DOWN, buff=0.08).move_to(slow_box)
        handover = Arrow(slow_box.get_top(), fast_box.get_bottom(), buff=0.1, color=LEARN_C, stroke_width=5,
                         max_tip_length_to_length_ratio=0.12)
        handover_tag = label("targets: a chunk of actions", size=26, color=LEARN_C).next_to(handover, LEFT, buff=0.2)
        slow_period, fast_period = 1 / 7, G1.opt.timestep
        travel = 0.03                                                     # s of the sweep a handover takes to arrive

        def two_loops(t):
            """The stage at time t of the sweep: the cursor on the lanes, a chunk on its way, the fast steps."""
            cursor = VGroup(*[Line([tx(t), rows[k][3] - 0.2, 0], [tx(t), rows[k][3] + 0.18, 0], color=EMPH,
                                   stroke_width=4) for k in (0, 2)])          # on the fast and the slow lane
            sent = np.floor(t / slow_period + 1e-9) * slow_period         # the slow model's last answer
            frac = (t - sent) / travel
            chunk = Dot(interpolate(handover.get_start(), handover.get_end(), min(frac, 1.0)), radius=0.12,
                        color=LEARN_C).set_opacity(1.0 if frac < 1.0 else 0.0)
            count = label(f"steps since the last targets: {int((t - sent) / fast_period + 1e-9)}", size=26,
                          color=INK).next_to(fast_box, UP, buff=0.15)
            return VGroup(cursor, chunk, count)

        loop_state = two_loops(0.0)
        with self.say("So humanoids run two loops. A slow model decides what to do, a few times a second, and hands "
                      "its targets to a fast controller.") as tr:
            self.play(*[FadeOut(m) for m in (bars, bars_head)],
                      *[m.animate.fade(0.7) for m in (lanes[1], plot, curve, y_tag, *marks)], run_time=0.8)
            self.play(Create(slow_box), FadeIn(slow_text), run_time=1.2)
            self.play(Create(fast_box), FadeIn(fast_text), GrowArrow(handover), FadeIn(handover_tag), run_time=1.2)
            self.add(loop_state)
            self.play(rebuild(loop_state, lambda a: two_loops(0.1 * a), rate_func=linear),
                      run_time=max(1.5, tr.get_remaining_duration()))
        with self.say("The fast one keeps the robot upright in between, hundreds of times a second.") as tr:
            self.play(rebuild(loop_state, lambda a: two_loops(0.1 + 0.1 * a), rate_func=linear),
                      run_time=max(1.5, tr.get_remaining_duration()))
        self.wait(1.0)
        end_act(self)
