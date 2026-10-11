"""The Panda tabletop: a Franka Panda at a table with coloured cubes, target zones and two cameras.

Layout and conventions (world frame, metres):
- The table surface is the plane z = 0 (the Menagerie floor, given a plain light matte material) and the Panda's
  base sits at the origin, facing +x. The work area in front of it spans about x in [0.2, 0.9], y in [-0.45, 0.45].
- Cubes are CUBE_SIZE on a side, 0.05 kg, free-jointed bodies named "cube_<colour>" resting on the table.
- Zones are flat visual-only discs (radius ZONE_RADIUS, 1 mm thick, no collisions) named "zone_<colour>".
- Camera "overhead" hangs at (0.55, 0, 1.3) looking straight down, fovy 30 degrees, image up along world +x
  (image right along world -y); it sees x in [0.2, 0.9], y within +-0.46 at the table and never the arm's base.
- Camera "front" looks back at the arm from the +x side and above (pose in make_tabletop's docstring).
- Lighting is one shadowless light straight above the work area plus a dim headlight, tuned so cube colours stay
  saturated in renders and nothing but the arm, cubes and zones stands out against the table.
- The arm's position actuators are set to hold arm_q and the gripper is open, so stepping keeps the arm still.
"""
import numpy as np

from r101 import viz  # noqa: F401  (chooses MUJOCO_GL before mujoco is first imported)
import mujoco

from r101.robots import ASSETS, PANDA_HOME

__all__ = ["CUBE_SIZE", "CUBE_RGBA", "ZONE_RGBA", "ZONE_RADIUS", "PANDA_ASIDE",
           "make_tabletop", "cube_pose", "set_cube_pose", "zone_position"]

CUBE_SIZE = 0.04
CUBE_MASS = 0.05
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

    for colour, (x, y) in zones:
        world.add_geom(name=f"zone_{colour}", type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                       size=[ZONE_RADIUS, ZONE_THICKNESS / 2, 0], pos=[x, y, ZONE_THICKNESS / 2],
                       rgba=ZONE_RGBA[colour], contype=0, conaffinity=0)
    for colour, (x, y) in cubes:
        body = world.add_body(name=f"cube_{colour}", pos=[x, y, CUBE_SIZE / 2])
        body.add_freejoint(name=f"cube_{colour}")
        body.add_geom(name=f"cube_{colour}", type=mujoco.mjtGeom.mjGEOM_BOX, size=[CUBE_SIZE / 2] * 3,
                      mass=CUBE_MASS, rgba=CUBE_RGBA[colour], condim=4, friction=[1.0, 0.005, 0.0001])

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
