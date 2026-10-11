"""The Panda tabletop: a Franka Panda at a table with coloured cubes, target zones and three cameras, and PickPlace.

Layout and conventions (world frame, metres):
- The table surface is the plane z = 0 (the Menagerie floor, given a plain light matte material) and the Panda's
  base sits at the origin, facing +x. The work area in front of it spans about x in [0.2, 0.9], y in [-0.45, 0.45].
- Cubes are CUBE_SIZE on a side, 0.05 kg, free-jointed bodies named "cube_<colour>" resting on the table. Cubes
  and fingers use a stiff contact (GRASP_SOLREF) and the gripper squeezes GRIP_GAIN times the Menagerie default,
  so that a grasped cube stays put in the hand.
- Zones are flat visual-only discs (radius ZONE_RADIUS, 1 mm thick, no collisions) named "zone_<colour>".
- Camera "overhead" hangs at (0.55, 0, 1.3) looking straight down, fovy 30 degrees, image up along world +x
  (image right along world -y); it sees x in [0.2, 0.9], y within +-0.46 at the table and never the arm's base.
- Camera "front" looks back at the arm from the +x side and above (pose in make_tabletop's docstring).
- Lighting is one shadowless light straight above the work area plus a dim headlight, tuned so cube colours stay
  saturated in renders and nothing but the arm, cubes and zones stands out against the table.
- Camera "agent" is the policy's view: a long-lens view from the +x side (pose in make_tabletop's docstring),
  square, in which a cube stays at least 9 pixels wide at 96 x 96 anywhere in the layout rectangle.
- The arm's position actuators are set to hold arm_q and the gripper is open, so stepping keeps the arm still.

PickPlace wraps the scene as an episodic task: "put the <cube> cube in the <zone> zone", with hand-displacement
actions turned into joint targets by the course's own damped-least-squares inverse kinematics.
"""
import numpy as np

from r101 import viz  # noqa: F401  (chooses MUJOCO_GL before mujoco is first imported)
import mujoco

from r101.kinematics import fk, ik_dls
from r101.robots import ASSETS, PANDA_HOME, panda_chain

__all__ = ["CUBE_SIZE", "CUBE_RGBA", "ZONE_RGBA", "ZONE_RADIUS", "PANDA_ASIDE",
           "make_tabletop", "cube_pose", "set_cube_pose", "zone_position",
           "CUBE_COLOURS", "ZONE_COLOURS", "TASKS", "instruction", "STATE_DIM", "PROPRIO", "ACTION_STEP",
           "WORKSPACE_LOW", "WORKSPACE_HIGH", "LAYOUT_LOW", "LAYOUT_HIGH", "TABLE_LOW", "TABLE_HIGH",
           "LEASH", "SUCCESS_RADIUS", "sample_layout", "PickPlace"]

CUBE_SIZE = 0.04
CUBE_MASS = 0.05
GRASP_SOLREF = [0.004, 1.0]  # contact time constant (s) and damping ratio for cubes and fingers
GRIP_GAIN = 4.0
ZONE_RADIUS = 0.06
ZONE_THICKNESS = 0.001  # the disc spans z in [0, 1 mm]: above the table, so the two never z-fight in a render
CUBE_RGBA = {"red": (0.85, 0.08, 0.08, 1.0), "green": (0.10, 0.70, 0.15, 1.0), "blue": (0.10, 0.25, 0.90, 1.0)}
ZONE_RGBA = {"yellow": (0.95, 0.80, 0.10, 1.0), "purple": (0.55, 0.20, 0.70, 1.0)}
TABLE_RGBA = (0.78, 0.76, 0.72, 1.0)  # light warm grey: far from every cube and zone colour
PANDA_ASIDE = PANDA_HOME.copy()
PANDA_ASIDE[0] = -np.pi / 2  # first joint swung a quarter turn: the arm leaves the overhead camera's view

FRONT_CAMERA_POS = np.array([1.60, 0.0, 1.15])
FRONT_CAMERA_TARGET = np.array([0.30, 0.0, 0.30])
FRONT_CAMERA_FOVY = 55.0
AGENT_CAMERA_TARGET = np.array([0.44, 0.0, 0.0])
AGENT_CAMERA_POS = AGENT_CAMERA_TARGET + 4.0 * np.array([np.cos(np.radians(38.0)), 0.0, np.sin(np.radians(38.0))])
AGENT_CAMERA_FOVY = 5.8

CUBE_COLOURS = list(CUBE_RGBA)  # red, green, blue: the order of cubes in a layout and of cube indices in a task
ZONE_COLOURS = list(ZONE_RGBA)  # yellow, purple
TASKS = [(cube, zone) for cube in CUBE_COLOURS for zone in ZONE_COLOURS]
STATE_DIM = 15
PROPRIO = slice(0, 4)  # the part of the state the robot senses about itself: hand position and gripper opening
ACTION_STEP = 0.02  # metres the commanded hand position moves per control step for an action component of 1
WORKSPACE_LOW = np.array([0.25, -0.40, 0.012])  # box the commanded hand position is kept in; at its floor the
WORKSPACE_HIGH = np.array([0.80, 0.40, 0.60])   # fingertips (9 mm below the hand point) are 3 mm above the table
LEASH = 0.08  # metres the commanded position may lead the true hand; at full speed the hand trails by 3 to 6 cm
LAYOUT_LOW = np.array([0.35, -0.16])  # cubes and zones start with their centres in this rectangle of the table
LAYOUT_HIGH = np.array([0.70, 0.16])
TABLE_LOW = np.array([0.20, -0.42])  # the table top; a cube whose centre leaves it has left the table. In y it
TABLE_HIGH = np.array([0.90, 0.42])  # ends 2 cm beyond the hand's box: a cube out there cannot be picked up again
SUCCESS_RADIUS = 0.04  # the cube's centre must come to rest this close to the zone's centre
MIN_SPACING = 0.10  # between cube centres: the open gripper is 13 cm wide outside, so 8 cm would not leave it room
MIN_CUBE_ZONE = 0.11  # between a cube and a zone centre: no cube starts on a zone, and a placed cube has room
MIN_ZONE_SPACING = 0.14  # between zone centres: the discs (radius 6 cm) never overlap
IK_ITERS = 3  # damped-least-squares steps per control step; the target is at most a few centimetres away
ZONE_MARGIN = 0.03  # zone centres stay this far inside the layout rectangle so that the agent camera sees the discs


def _look_at_xyaxes(pos, target):
    """MuJoCo xyaxes (image right, image up) for a camera at pos looking at target with world z up."""
    forward = np.asarray(target, float) - np.asarray(pos, float)
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, [0.0, 0.0, 1.0])
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)
    return np.concatenate([right, up])


def _check_colours(entries, palette, kind):
    """Raise ValueError for a colour missing from palette or listed twice."""
    seen = set()
    for colour, _ in entries:
        if colour not in palette:
            raise ValueError(f"unknown {kind} colour {colour!r}; choose from {sorted(palette)}")
        if colour in seen:
            raise ValueError(f"duplicate {kind} colour {colour!r}; each colour may appear once")
        seen.add(colour)


def make_tabletop(cubes=(("red", (0.5, -0.15)), ("green", (0.55, 0.0)), ("blue", (0.45, 0.15))),
                  zones=(("yellow", (0.65, -0.2)), ("purple", (0.65, 0.2))), arm_q=PANDA_HOME):
    """(model, data) for the tabletop with the Panda at arm_q, the given (colour, (x, y)) cubes and zones.

    Camera "front" sits at FRONT_CAMERA_POS = (1.6, 0, 1.15), 0.7 m beyond the far edge of the work area, and looks
    back at FRONT_CAMERA_TARGET = (0.3, 0, 0.3), pitched about 33 degrees down, fovy 55 degrees, world y = 0 down
    the middle of the image and world +y to the right. At 4:3 it shows the whole work area (its outer edge x = 0.9
    along the bottom), the zones and the arm at PANDA_HOME, with the base at the back; the horizon stays out of view.

    Camera "agent" sits 4 m from AGENT_CAMERA_TARGET = (0.44, 0, 0) on the +x side, 38 degrees above the table,
    with a 5.8 degree lens: a nearly parallel projection 0.4 m across, so a cube is about the same size wherever
    it is (9 to 10 pixels wide at 96 x 96). Like "front" it looks back at the arm with world +y to the right. Its
    square image shows the layout rectangle LAYOUT_LOW..LAYOUT_HIGH in its lower two thirds, with the zones, and
    the gripper from the front (fingers left and right of the cube) when it works above the rectangle.
    """
    _check_colours(cubes, CUBE_RGBA, "cube")
    _check_colours(zones, ZONE_RGBA, "zone")
    arm_q = np.asarray(arm_q, dtype=float).reshape(7)

    # The same spec-building lines as r101.robots.load_panda (repeated here so that file stays untouched).
    spec = mujoco.MjSpec.from_file(str(ASSETS / "franka_emika_panda" / "scene.xml"))
    spec.body("hand").add_site(name="tcp", pos=[0, 0, 0.1034])  # tool centre point, 10.34 cm beyond the hand

    # Grasp-friendly contact: elliptic friction cones with a high impedance ratio keep held objects from slipping.
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    spec.option.impratio = 10
    for key in list(spec.keys):  # the Menagerie "home" keyframe has no room for the cubes' joints
        spec.delete(key)

    # The Menagerie floor (a plane at z = 0) becomes the table: a plain matte colour instead of the checker.
    spec.add_material(name="table", rgba=TABLE_RGBA, specular=0.0, shininess=0.0, reflectance=0.0)
    spec.geom("floor").material = "table"

    # Lighting: the Menagerie's two lights and headlight add up to over twice full brightness and wash every colour
    # out to white, and their shadows (the arm's, swung aside, included) clutter the overhead view. Replace them with
    # one shadowless light straight above the work area plus a dimmer headlight; together they sum to about 1.
    for light in list(spec.lights):
        spec.delete(light)
    spec.visual.headlight.ambient = [0.15, 0.15, 0.15]
    spec.visual.headlight.diffuse = [0.25, 0.25, 0.25]
    world = spec.worldbody
    world.add_light(name="work_light", pos=[0.55, 0.0, 2.0], dir=[0, 0, -1], type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL,
                    diffuse=[0.6, 0.6, 0.6], specular=[0.1, 0.1, 0.1], castshadow=False)
    overhead = world.add_camera(name="overhead", pos=[0.55, 0.0, 1.3], fovy=30.0)
    overhead.alt.type = mujoco.mjtOrientation.mjORIENTATION_XYAXES
    overhead.alt.xyaxes = [0, -1, 0, 1, 0, 0]  # image right = world -y, image up = world +x, looking along world -z
    front = world.add_camera(name="front", pos=FRONT_CAMERA_POS, fovy=FRONT_CAMERA_FOVY)
    front.alt.type = mujoco.mjtOrientation.mjORIENTATION_XYAXES
    front.alt.xyaxes = _look_at_xyaxes(FRONT_CAMERA_POS, FRONT_CAMERA_TARGET)
    agent = world.add_camera(name="agent", pos=AGENT_CAMERA_POS, fovy=AGENT_CAMERA_FOVY)
    agent.alt.type = mujoco.mjtOrientation.mjORIENTATION_XYAXES
    agent.alt.xyaxes = _look_at_xyaxes(AGENT_CAMERA_POS, AGENT_CAMERA_TARGET)

    for colour, (x, y) in zones:
        world.add_geom(name=f"zone_{colour}", type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                       size=[ZONE_RADIUS, ZONE_THICKNESS / 2, 0], pos=[x, y, ZONE_THICKNESS / 2],
                       rgba=ZONE_RGBA[colour], contype=0, conaffinity=0)
    for colour, (x, y) in cubes:
        body = world.add_body(name=f"cube_{colour}", pos=[x, y, CUBE_SIZE / 2])
        body.add_freejoint(name=f"cube_{colour}")
        body.add_geom(name=f"cube_{colour}", type=mujoco.mjtGeom.mjGEOM_BOX, size=[CUBE_SIZE / 2] * 3,
                      mass=CUBE_MASS, rgba=CUBE_RGBA[colour], condim=4, friction=[1.0, 0.005, 0.0001],
                      solref=GRASP_SOLREF)

    # Grasping. MuJoCo's contacts are soft: friction lets a held object creep at a speed proportional to the contact's
    # time constant, and with the default 20 ms a cube slid out of the fingers during a lift. The cubes and the
    # finger geoms get the stiffest time constant the 2 ms timestep allows, and the gripper squeezes GRIP_GAIN times
    # harder than the Menagerie default (about 4 N instead of 1 N per finger on a 4 cm cube).
    for finger in ("left_finger", "right_finger"):
        for geom in spec.body(finger).geoms:
            geom.solref = GRASP_SOLREF
    gripper = spec.actuators[7]
    gripper.gainprm[0] *= GRIP_GAIN
    gripper.biasprm[1] *= GRIP_GAIN
    gripper.biasprm[2] *= np.sqrt(GRIP_GAIN)  # damping grows with the square root, keeping the damping ratio

    model = spec.compile()
    data = mujoco.MjData(model)
    data.qpos[:7] = arm_q
    data.qpos[7:9] = 0.04            # fingers open
    data.ctrl[:7] = arm_q            # position actuators hold the arm where it was put
    data.ctrl[7] = 255               # gripper actuator: fully open
    mujoco.mj_forward(model, data)
    return model, data


def _cube_body(model, colour):
    """Body id of the cube of this colour; ValueError if the scene has none."""
    try:
        return model.body(f"cube_{colour}").id
    except KeyError:
        raise ValueError(f"the scene has no {colour!r} cube") from None


def cube_pose(model, data, colour):
    """World pose of the cube of this colour as a 4x4 homogeneous transform."""
    b = _cube_body(model, colour)
    T = np.eye(4)
    T[:3, :3] = data.xmat[b].reshape(3, 3)
    T[:3, 3] = data.xpos[b]
    return T


def set_cube_pose(model, data, colour, xy, yaw=0.0):
    """Put the cube on the table at xy turned by yaw about z, at rest, and run mj_forward."""
    joint = model.body_jntadr[_cube_body(model, colour)]
    qadr, vadr = model.jnt_qposadr[joint], model.jnt_dofadr[joint]
    data.qpos[qadr:qadr + 3] = [xy[0], xy[1], CUBE_SIZE / 2]
    data.qpos[qadr + 3:qadr + 7] = [np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)]
    data.qvel[vadr:vadr + 6] = 0.0
    mujoco.mj_forward(model, data)


def zone_position(model, colour):
    """World position (3,) of the centre of the zone of this colour, on the table surface (z = 0)."""
    try:
        pos = model.geom(f"zone_{colour}").pos.copy()
    except KeyError:
        raise ValueError(f"the scene has no {colour!r} zone") from None
    pos[2] = 0.0
    return pos


def instruction(task):
    """The sentence for a task (cube colour, zone colour): "put the red cube in the yellow zone"."""
    cube, zone = task
    return f"put the {cube} cube in the {zone} zone"


def sample_layout(rng):
    """Random layout (5, 3): rows red, green, blue cube then yellow, purple zone; columns x, y, yaw (0 for zones).

    Centres are uniform in LAYOUT_LOW..LAYOUT_HIGH (zones ZONE_MARGIN further in), redrawn until cubes are at least
    MIN_SPACING apart, every cube is at least MIN_CUBE_ZONE from every zone and the zones MIN_ZONE_SPACING apart.
    A cube's yaw is uniform in [0, 90) degrees, which covers every orientation of a square.
    """
    n_cubes = len(CUBE_COLOURS)
    while True:
        cubes = rng.uniform(LAYOUT_LOW, LAYOUT_HIGH, size=(n_cubes, 2))
        zones = rng.uniform(LAYOUT_LOW + ZONE_MARGIN, LAYOUT_HIGH - ZONE_MARGIN, size=(len(ZONE_COLOURS), 2))
        cube_gaps = np.linalg.norm(cubes[:, None] - cubes[None], axis=2)[np.triu_indices(n_cubes, 1)]
        cube_zone_gaps = np.linalg.norm(cubes[:, None] - zones[None], axis=2)
        if (cube_gaps.min() >= MIN_SPACING and cube_zone_gaps.min() >= MIN_CUBE_ZONE
                and np.linalg.norm(zones[0] - zones[1]) >= MIN_ZONE_SPACING):
            break
    layout = np.zeros((n_cubes + len(ZONE_COLOURS), 3))
    layout[:n_cubes, :2], layout[n_cubes:, :2] = cubes, zones
    layout[:n_cubes, 2] = rng.uniform(0.0, np.pi / 2, size=n_cubes)
    return layout


class PickPlace:
    """Pick-and-place on the tabletop: the Panda must put the cube named in the task in the zone named in the task.

    Observation: a dict with "state" (STATE_DIM,) float32 = [hand position (3), gripper opening in metres (1),
    target cube position (3), target zone x, y (2), the other two cubes' positions in colour order (6)], "task"
    (cube colour, zone colour) and "instruction" (the sentence); with image_size=S also "image", the "agent"
    camera's view as (S, S, 3) uint8.
    Action: [dx, dy, dz, grip], each clipped to [-1, 1]. The first three move the commanded hand position by up to
    ACTION_STEP = 2 cm per control step (control_hz = 20 steps a second) inside the box WORKSPACE_LOW..WORKSPACE_HIGH
    and never more than LEASH = 8 cm ahead of the true hand, which trails its command; grip > 0 closes the gripper,
    otherwise it opens. The hand points straight down throughout.
    Success: the target cube rests on the table with its centre within SUCCESS_RADIUS = 4 cm of the target zone's
    centre and the gripper is open. The reward is 1 on the step success is first reached and 0 otherwise.
    Termination: step returns done=True on success (reason "success"), when any cube's centre leaves the table top
    TABLE_LOW..TABLE_HIGH (reason "cube left the table"), or after max_steps steps (reason "time limit"); info is
    {"success": bool, "reason": str} with reason "" while the episode runs.
    """

    def __init__(self, control_hz=20, max_steps=200, image_size=None, seed=0):
        self.model, self.data = make_tabletop()
        self.control_hz, self.max_steps, self.image_size = control_hz, max_steps, image_size
        self._substeps = max(1, round(1.0 / (control_hz * self.model.opt.timestep)))  # physics steps per control step
        self._chain = panda_chain(self.model)
        self._T_down = fk(self._chain, PANDA_HOME)[1]  # the hand's pose at PANDA_HOME: pointing straight down
        self._kp = self.model.actuator_gainprm[:7, 0].copy()  # stiffness of the seven joint position servos
        self._tcp = self.model.site("tcp").id
        self._cube_qadr = {c: self.model.jnt_qposadr[self.model.body_jntadr[_cube_body(self.model, c)]]
                           for c in CUBE_COLOURS}
        self._cube_vadr = {c: self.model.jnt_dofadr[self.model.body_jntadr[_cube_body(self.model, c)]]
                           for c in CUBE_COLOURS}
        self._rng = np.random.default_rng(seed)
        self.reset()

    def reset(self, seed=None, task=None, layout=None):
        """Start an episode and return its first observation.

        seed makes the random layout and task reproducible (without it the generator made from the constructor's
        seed carries on); task and layout, when given, replace the random ones. layout is as in sample_layout.
        """
        rng = self._rng if seed is None else np.random.default_rng(seed)
        random_layout = sample_layout(rng)  # always drawn, so a given seed means the same layout for any task
        random_task = TASKS[rng.integers(len(TASKS))]
        if task is not None and tuple(task) not in TASKS:
            raise ValueError(f"unknown task {task!r}; choose one of {TASKS}")
        self.task = random_task if task is None else tuple(task)
        self.layout = random_layout if layout is None else np.array(layout, dtype=float).reshape(5, 3)

        model, data = self.model, self.data
        mujoco.mj_resetData(model, data)
        data.qpos[:7] = PANDA_HOME
        data.qpos[7:9] = 0.04
        self._place_objects()
        mujoco.mj_forward(model, data)
        self.hand_target = data.site_xpos[self._tcp].copy()  # the commanded hand position starts where the hand is
        self.gripper_closed = False
        data.ctrl[:7] = PANDA_HOME + data.qfrc_bias[:7] / self._kp
        data.ctrl[7] = 255
        self.steps, self._done, self._success, self._reason = 0, False, False, ""
        return self._obs()

    def _place_objects(self):
        """Write self.layout into the simulator: cube poses at rest on the table and the zone markers' positions."""
        n = len(CUBE_COLOURS)
        for colour, (x, y, yaw) in zip(CUBE_COLOURS, self.layout[:n]):
            q, v = self._cube_qadr[colour], self._cube_vadr[colour]
            self.data.qpos[q:q + 7] = [x, y, CUBE_SIZE / 2, np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)]
            self.data.qvel[v:v + 6] = 0.0
        for colour, (x, y, _) in zip(ZONE_COLOURS, self.layout[n:]):
            self.model.geom(f"zone_{colour}").pos[:2] = [x, y]

    def hand_position(self):
        """True position (3,) of the hand point (the "tcp" site between the fingertips)."""
        return self.data.site_xpos[self._tcp].copy()

    def gripper_opening(self):
        """Distance between the two finger pads in metres: 0.08 fully open, 0 fully closed."""
        return float(self.data.qpos[7] + self.data.qpos[8])

    def cube_position(self, colour):
        """True position (3,) of the centre of the cube of this colour."""
        q = self._cube_qadr[colour]
        return self.data.qpos[q:q + 3].copy()

    def zone_xy(self, colour=None):
        """Centre (2,) of the zone of this colour on the table; the task's zone when colour is None."""
        return self.layout[len(CUBE_COLOURS) + ZONE_COLOURS.index(self.task[1] if colour is None else colour), :2].copy()

    def is_success(self):
        """True when the target cube rests on the table within SUCCESS_RADIUS of the target zone, gripper open."""
        cube = self.cube_position(self.task[0])
        v = self._cube_vadr[self.task[0]]
        resting = abs(cube[2] - CUBE_SIZE / 2) < 0.004 and np.linalg.norm(self.data.qvel[v:v + 3]) < 0.02
        released = not self.gripper_closed and self.gripper_opening() > 1.5 * CUBE_SIZE  # wider than the cube's diagonal
        return bool(resting and released and np.linalg.norm(cube[:2] - self.zone_xy()) < SUCCESS_RADIUS)

    def _obs(self):
        others = [self.cube_position(c) for c in CUBE_COLOURS if c != self.task[0]]
        state = np.concatenate([self.hand_position(), [self.gripper_opening()], self.cube_position(self.task[0]),
                                self.zone_xy(), *others]).astype(np.float32)
        obs = {"state": state, "task": self.task, "instruction": instruction(self.task)}
        if self.image_size is not None:
            obs["image"] = self.render("agent", self.image_size, self.image_size)
        return obs

    def step(self, action):
        """Apply one action for one control period: (obs, reward, done, info). See the class docstring."""
        model, data = self.model, self.data
        action = np.nan_to_num(np.asarray(action, dtype=float).reshape(4), nan=0.0, posinf=1.0, neginf=-1.0)
        action = np.clip(action, -1.0, 1.0)

        # 1. Move the commanded hand position, inside the workspace box.
        #    It may lead the true hand by LEASH at most, so it cannot run away when the hand is blocked or a corner
        #    of the box is out of the arm's reach.
        ahead = self.hand_target + ACTION_STEP * action[:3] - data.site_xpos[self._tcp]
        ahead *= min(1.0, LEASH / max(np.linalg.norm(ahead), 1e-9))
        self.hand_target = np.clip(data.site_xpos[self._tcp] + ahead, WORKSPACE_LOW, WORKSPACE_HIGH)
        self.gripper_closed = bool(action[3] > 0)
        # 2. Inverse kinematics from the current joint angles: hand at the commanded position, pointing down.
        T_target = self._T_down.copy()
        T_target[:3, 3] = self.hand_target
        q_target, _ = ik_dls(self._chain, T_target, data.qpos[:7], iters=IK_ITERS, q_posture=PANDA_HOME)
        # 3. Joint targets for the position servos. A servo pushes with kp (target - q), so under gravity it would
        #    settle a little short; adding (gravity and Coriolis torque) / kp to the target cancels that.
        data.ctrl[:7] = q_target + data.qfrc_bias[:7] / self._kp
        data.ctrl[7] = 0 if self.gripper_closed else 255
        # 4. Advance the simulator by one control period.
        for _ in range(self._substeps):
            mujoco.mj_step(model, data)
        mujoco.mj_forward(model, data)  # positions, contacts and bias forces for the state just reached

        reward = 0.0
        if not self._done:
            self.steps += 1
            cubes = np.array([self.cube_position(c) for c in CUBE_COLOURS])
            if np.any(cubes[:, :2] < TABLE_LOW) or np.any(cubes[:, :2] > TABLE_HIGH) or np.any(cubes[:, 2] < -0.01):
                self._done, self._reason = True, "cube left the table"
            elif self.is_success():
                self._done, self._success, self._reason, reward = True, True, "success", 1.0
            elif self.steps >= self.max_steps:
                self._done, self._reason = True, "time limit"
        return self._obs(), reward, self._done, {"success": self._success, "reason": self._reason}

    def snapshot(self):
        """Everything needed to continue the episode identically later, in this or another PickPlace, as a dict."""
        state = np.zeros(mujoco.mj_stateSize(self.model, mujoco.mjtState.mjSTATE_INTEGRATION))
        mujoco.mj_getState(self.model, self.data, state, mujoco.mjtState.mjSTATE_INTEGRATION)
        return {"sim": state, "hand_target": self.hand_target.copy(), "gripper_closed": self.gripper_closed,
                "task": self.task, "layout": self.layout.copy(), "steps": self.steps, "done": self._done,
                "success": self._success, "reason": self._reason}

    def restore(self, snapshot):
        """Return to a state saved by snapshot(): simulator state, commanded hand position, task and bookkeeping."""
        self.task, self.layout = tuple(snapshot["task"]), np.array(snapshot["layout"], dtype=float)
        self._place_objects()  # the zone markers live in the model, not in the simulator state
        mujoco.mj_setState(self.model, self.data, np.asarray(snapshot["sim"], dtype=float),
                           mujoco.mjtState.mjSTATE_INTEGRATION)
        mujoco.mj_forward(self.model, self.data)
        self.hand_target = np.array(snapshot["hand_target"], dtype=float)
        self.gripper_closed = bool(snapshot["gripper_closed"])
        self.steps, self._done = int(snapshot["steps"]), bool(snapshot["done"])
        self._success, self._reason = bool(snapshot["success"]), str(snapshot["reason"])

    def render(self, camera="front", width=480, height=360):
        """(height, width, 3) uint8 image of the current state from camera "front", "overhead" or "agent"."""
        return viz.render(self.model, self.data, camera=camera, width=width, height=height)
