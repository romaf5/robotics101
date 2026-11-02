"""Part 13 - perception.

Hook: the arm needs three numbers, the camera gives a grid of pixels.  Act 1: the pinhole camera from the side, the
two similar triangles, and a point sliding along its ray without its pixel moving.  Act 2: one row of a real depth
image pushed out along its rays into a profile of the table and the cubes.  Act 3: the whole image as a cloud, and
the camera -> world transform that puts it in the robot's frame.  Act 4: RANSAC votes for the table, the clusters
that remain, and a pose for each.  Act 5: the arm picks up the cube it was shown, the error against the simulator's
truth, and what one degree of calibration error costs.

Every image, point and number on screen is rendered by MuJoCo or computed by r101.perception when the scene renders
(the reach is simulated then too).  The facts that the narration states in words are asserted.
"""
from style import *
import mujoco
from r101 import viz
from r101.envs.tabletop import CUBE_RGBA, CUBE_SIZE, PANDA_ASIDE, cube_pose, make_tabletop, set_cube_pose
from r101.geometry import inv_T, make_T, rotx, transform_points
from r101.kinematics import ik_dls
from r101.perception import (backproject, box_pose_from_points, camera_intrinsics, camera_pose, depth_to_world,
                             euclidean_clusters, project, ransac_plane)
from r101.robots import PANDA_HOME, panda_chain

W, H = 640, 480
THRESHOLD = 0.004                           # metres from the plane within which a point counts as table
RED_YAW, BLUE_YAW = np.deg2rad(25), np.deg2rad(-15)


def overhead(model, data):
    """(K, T_world_cam, rgb, depth) of the overhead camera as it is now."""
    K = camera_intrinsics(np.deg2rad(model.cam_fovy[model.camera("overhead").id]), W, H)
    return (K, camera_pose(model, data, "overhead"), viz.render(model, data, camera="overhead", width=W, height=H),
            viz.render_depth(model, data, camera="overhead", width=W, height=H))


def detect(depth, rgb, K, T_world_cam, seed=0):
    """The notebook's chain: {colour: pose of the top face in the world} from one RGB-D image."""
    rng = np.random.default_rng(seed)
    points = depth_to_world(K, T_world_cam, depth)
    normal, d, _ = ransac_plane(points[rng.choice(len(points), 20000, replace=False)], 100, THRESHOLD, rng)
    above = points[points @ normal + d > THRESHOLD]
    found = {}
    for members in euclidean_clusters(above, 0.015, 50):
        T_world_top = box_pose_from_points(above[members])
        uv, _ = project(K, T_world_cam, T_world_top[:3, 3][None])
        column, row = np.floor(uv[0]).astype(int)
        name = min(CUBE_RGBA, key=lambda c: np.linalg.norm(np.array(CUBE_RGBA[c][:3]) - rgb[row, column] / 255))
        found[name] = T_world_top
    return found


def top_face(T, half=CUBE_SIZE / 2, lift=0.0):
    """World corners (4, 3) of a square of half-width `half` in the x-y plane of pose T, raised by `lift` along its z."""
    return transform_points(T, np.array([[sx * half, sy * half, lift] for sx, sy in [(-1, -1), (1, -1), (1, 1), (-1, 1)]]))


# ---- the scene of the notebook: three cubes, the overhead camera 1.3 m above the table (hook and Act 5)
def notebook_scene():
    model, data = make_tabletop(arm_q=PANDA_ASIDE)
    set_cube_pose(model, data, "red", (0.52, -0.17), yaw=RED_YAW)
    set_cube_pose(model, data, "blue", (0.42, 0.16), yaw=BLUE_YAW)
    return model, data


MODEL, DATA = notebook_scene()
K, T_WORLD_CAM, RGB, DEPTH = overhead(MODEL, DATA)
assert np.allclose(T_WORLD_CAM[:3, 2], [0, 0, -1])                 # the camera's z axis points straight down at the table
FOUND = detect(DEPTH, RGB, K, T_WORLD_CAM)
T_RED_TRUE = cube_pose(MODEL, DATA, "red")
TOP_TRUE = (T_RED_TRUE @ [0, 0, CUBE_SIZE / 2, 1])[:3]              # the true centre of the red cube's top face
ERROR_MM = 1000 * np.linalg.norm(FOUND["red"][:3, 3] - TOP_TRUE)
assert sorted(FOUND) == ["blue", "green", "red"] and 0.01 < ERROR_MM < 0.1      # "a few hundredths of a millimetre"
TILT_DEG = 1.0
FOUND_TILTED = detect(DEPTH, RGB, K, T_WORLD_CAM @ make_T(rotx(np.deg2rad(TILT_DEG)), np.zeros(3)))
SHIFT_MM = 1000 * np.linalg.norm(FOUND_TILTED["red"][:3, 3] - TOP_TRUE)
assert 20 < SHIFT_MM < 24                                           # "one degree ... two centimetres"

# ---- a closer view for Acts 2 to 4: three cubes in a row, the same camera lowered to 40 cm with a wider lens
DEMO_MODEL, DEMO_DATA = make_tabletop(cubes=(("red", (0.55, -0.17)), ("green", (0.55, 0.0)), ("blue", (0.55, 0.17))),
                                      zones=(), arm_q=PANDA_ASIDE)
set_cube_pose(DEMO_MODEL, DEMO_DATA, "red", (0.55, -0.17), yaw=RED_YAW)
set_cube_pose(DEMO_MODEL, DEMO_DATA, "blue", (0.55, 0.17), yaw=BLUE_YAW)
_cam = DEMO_MODEL.camera("overhead").id
DEMO_MODEL.cam_pos[_cam], DEMO_MODEL.cam_fovy[_cam] = [0.55, 0.0, 0.40], 60.0
mujoco.mj_forward(DEMO_MODEL, DEMO_DATA)
KD, TD, RGB_D, DEPTH_D = overhead(DEMO_MODEL, DEMO_DATA)
FOUND_D = detect(DEPTH_D, RGB_D, KD, TD)
assert sorted(FOUND_D) == ["blue", "green", "red"]                  # "one cluster for each cube"


def sampled(depth, rows, cols):
    """Camera-frame points and (column, row) pixels of the depth image at the given rows x columns only."""
    only = np.full(depth.shape, np.inf, dtype=np.float32)
    only[np.ix_(rows, cols)] = depth[np.ix_(rows, cols)]
    return backproject(KD, only)


ROW = H // 2                                                        # the image row through the three cubes
ROW_CAM, ROW_PIX = sampled(DEPTH_D, [ROW], np.arange(3, W, 6))      # one row, every sixth pixel: camera frame
ROW_WORLD = transform_points(TD, ROW_CAM)
ROW_RGB = RGB_D[ROW_PIX[:, 1], ROW_PIX[:, 0]]
ROW_TABLE = ROW_WORLD[:, 2] < THRESHOLD                             # which points of the row are table
ROW_CLUSTERS = euclidean_clusters(ROW_WORLD[~ROW_TABLE], 0.015, 3)
assert len(ROW_CLUSTERS) == 3                                       # "the flat table, and three cubes standing on it"
def grid(step):
    """World points and colours of the depth image sampled every `step` pixels in both directions."""
    p_cam, pix = sampled(DEPTH_D, np.arange(step // 2, H, step), np.arange(step // 2, W, step))
    return transform_points(TD, p_cam), RGB_D[pix[:, 1], pix[:, 0]]


# The cloud that is drawn: the table every 12th pixel, then the cubes every 5th (drawn last, so on top).
(_coarse, _coarse_rgb), (_fine, _fine_rgb) = grid(12), grid(5)
GRID_WORLD = np.concatenate([_coarse[_coarse[:, 2] < THRESHOLD], _fine[_fine[:, 2] > THRESHOLD]])
GRID_RGB = np.concatenate([_coarse_rgb[_coarse[:, 2] < THRESHOLD], _fine_rgb[_fine[:, 2] > THRESHOLD]])
P_WORLD = FOUND_D["red"][:3, 3]                                     # one point followed through the change of frame
P_CAM = transform_points(inv_T(TD), P_WORLD)[0]
assert np.allclose(transform_points(TD, P_CAM)[0], P_WORLD)


def votes(i, j):
    """2-D RANSAC step in the slice: the line through points i and j of the row, and which points lie within THRESHOLD."""
    a, b = ROW_WORLD[i, 1:], ROW_WORLD[j, 1:]                        # (y, z): the slice is a plane of constant x
    normal = np.array([-(b - a)[1], (b - a)[0]]) / np.linalg.norm(b - a)
    return np.abs((ROW_WORLD[:, 1:] - a) @ normal) < THRESHOLD


_table, _cubes = np.nonzero(ROW_TABLE)[0], np.nonzero(~ROW_TABLE)[0]
_green_top = min(_cubes, key=lambda i: abs(ROW_WORLD[i, 1]) + abs(ROW_WORLD[i, 2] - CUBE_SIZE))    # on the middle cube's top
SAMPLE_BAD = (_table[np.argmax(ROW_WORLD[_table, 1])], _green_top)   # a table point at one end, and a point of a cube
SAMPLE_GOOD = (_table[len(_table) // 5], _table[-len(_table) // 5])  # two table points
VOTES_BAD, VOTES_GOOD = votes(*SAMPLE_BAD), votes(*SAMPLE_GOOD)
assert VOTES_BAD.sum() < 0.25 * VOTES_GOOD.sum()                     # "a tilted plane, and few votes"
assert VOTES_GOOD.sum() == ROW_TABLE.sum() > 0.7 * len(ROW_WORLD)    # "almost every point agrees": exactly the table

# ---- Act 1: a pinhole camera seen from the side, with a lens wide enough that the drawing is to scale
F_M, HALF_M = 0.5, 0.45                                              # image plane 0.5 m from the hole, 0.9 m tall (drawn)
K1 = camera_intrinsics(2 * np.arctan(HALF_M / F_M), W, H)
Z_A, Y_A = 1.6, 0.6                                                  # the point: 1.6 m in front, 0.6 m below the axis


def pixel_row(z, y):
    """Image row v of the point at depth z and height y below the optical axis (camera frame), from r101's project."""
    uv, _ = project(K1, np.eye(4), np.array([[0.0, y, z]]))
    return uv[0, 1]


assert np.isclose(pixel_row(2 * Z_A, 2 * Y_A), pixel_row(Z_A, Y_A))                              # along the ray: same pixel
assert np.isclose(pixel_row(2 * Z_A, Y_A) - K1[1, 2], (pixel_row(Z_A, Y_A) - K1[1, 2]) / 2)      # twice as far: halfway


def reach():
    """The arm picking up the red cube from the detected pose: cropped front-camera frames (RGBA) and the lift in metres."""
    model, data = notebook_scene()
    chain, kp = panda_chain(model), model.actuator_gainprm[:7, 0].copy()
    hand = lambda h: FOUND["red"] @ make_T(rotx(np.pi), [0.0, 0.0, h])           # world <- top face <- hand, palm down
    q_hover, info_hover = ik_dls(chain, hand(0.10), PANDA_ASIDE, q_posture=PANDA_HOME)
    q_grasp, info_grasp = ik_dls(chain, hand(-0.012), q_hover, q_posture=PANDA_HOME)
    assert info_hover["converged"] and info_grasp["converged"]
    frames, z0 = [], cube_pose(model, data, "red")[2, 3]
    for q_from, q_to, seconds, grip in [(PANDA_ASIDE, q_hover, 1.6, 255), (q_hover, q_grasp, 0.9, 255),
                                        (q_grasp, q_grasp, 0.5, 0), (q_grasp, q_hover, 1.0, 0), (q_hover, q_hover, 0.4, 0)]:
        steps = int(seconds / model.opt.timestep)
        for k in range(steps):
            s = (k + 1) / steps
            s = 3 * s ** 2 - 2 * s ** 3
            data.ctrl[:7] = q_from + s * (q_to - q_from) + data.qfrc_bias[:7] / kp
            data.ctrl[7] = grip
            mujoco.mj_step(model, data)
            if k % 25 == 0:
                rgb = viz.render(model, data, camera="front", width=W, height=H)[170:410, 140:460]     # the work area
                frames.append(np.dstack([rgb, np.full(rgb.shape[:2], 255, dtype=np.uint8)]))
    return frames, cube_pose(model, data, "red")[2, 3] - z0


def vec(p, places=2):
    """A point as on-screen text: (0.05, −0.04, 0.60)."""
    return "(" + ", ".join(f"{v + 0.0:.{places}f}".replace("-", "−") for v in np.round(p, places)) + ")"


def dashed(a, b, color=X_C, stroke_width=3):
    return DashedLine(a, b, color=color, stroke_width=stroke_width, dash_length=0.12)


def picture(array, height):
    """A rendered image as a mobject `height` units tall, with hard pixel edges."""
    image = ImageMobject(array)
    image.set_resampling_algorithm(RESAMPLING_ALGORITHMS["nearest"])
    image.scale_to_fit_height(height)
    return image


def on_picture(image, uv, size=(W, H)):
    """Screen position of pixel coordinates uv = (u, v) on a picture that shows an image of `size` (width, height)."""
    return image.get_corner(UL) + RIGHT * image.width * uv[0] / size[0] + DOWN * image.height * uv[1] / size[1]


def pixel_colour(rgb):
    return rgb_to_color(np.asarray(rgb, dtype=float) / 255)


class Part13(R101Scene):
    def construct(self):
        title_card(self, 13)
        self.hook()
        self.pinhole()
        self.depth_act()
        self.frame_act()
        self.table_act()
        self.reach_act()
        self.calibration_act()
        end_act(self)                                  # clear first: no word of the takeaway plays over the old stage
        with self.say("A camera turns the world into rays. Depth turns the rays back into points, and one rigid "
                      "transform puts those points in the robot's frame.") as tr:
            takeaway(self, "Pixels are rays. Depth and one transform make them places.", keep=[self.header],
                     hold=max(2.0, tr.duration - 1.2))
        with self.say("Perception is the sense box of the loop, and it completes the classical robot. In the next "
                      "notebook, robots start to learn."):
            loop_outro(self, 13)

    # ------------------------------------------------------------------------------------- hook
    def hook(self):
        image = picture(RGB, 4.4).move_to([-3.3, -0.2, 0])
        corners, _ = project(K, T_WORLD_CAM, top_face(T_RED_TRUE, lift=CUBE_SIZE / 2))
        marks = [on_picture(image, uv) for uv in corners]
        box = SurroundingRectangle(VGroup(*[Dot(m, radius=0.01) for m in marks]), color=EMPH, buff=0.14, stroke_width=3)
        needs = VGroup(T("the arm needs", size=30, color=MUTED), T("(x, y, z)", size=52, color=X_C),
                       T("in metres, from the robot's base", size=28, color=MUTED)).arrange(DOWN, buff=0.18)
        gives = VGroup(T("the camera gives", size=30, color=MUTED), T(f"{W} × {H} pixels", size=44)).arrange(DOWN, buff=0.18)
        needs.move_to([3.6, 1.2, 0])
        gives.move_to([3.6, -1.1, 0])
        with self.say("A robot arm is about to pick up the red cube. To move there, it needs the cube's position: "
                      "three numbers, in metres, measured from its own base.") as tr:
            self.play(FadeIn(image), run_time=1.2)
            self.play(Create(box), run_time=1.0)
            self.wait(max(0.1, tr.get_remaining_duration() - 4.5))
            self.play(FadeIn(needs, shift=0.2 * UP), run_time=1.2)
            self.play(Indicate(needs[1], color=X_C, scale_factor=1.15), run_time=1.5)
        question = fit(T("How does a picture become a place?", size=40, color=LIT_C), 5.8).move_to([3.6, -2.9, 0])  # to x = 6.5
        with self.say("What its camera gives it is this: a flat grid of coloured pixels. Nothing in a pixel says how "
                      "far away anything is. So how does a picture become a place?") as tr:
            self.play(FadeIn(gives, shift=0.2 * UP), run_time=1.0)
            self.play(Indicate(image, color=INK, scale_factor=1.03), run_time=1.5)
            self.wait(max(0.1, tr.get_remaining_duration() - 2.6))
            self.play(Write(question), run_time=1.6)
        self.wait(0.6)
        end_act(self)

    # ------------------------------------------------------------------------------------- act 1: the pinhole
    def pinhole(self):
        O, s = np.array([-5.4, 1.2, 0]), 2.9                   # the pinhole on screen, and units per metre

        def S(z, y):
            """Screen position of the point at depth z, height y below the axis: z runs right, y runs down."""
            return O + s * np.array([z, -y, 0])

        axis = DashedLine(O, S(4.05, 0), color=FAINT, stroke_width=2, dash_length=0.1)
        hole = Dot(O, radius=0.09, color=INK)
        hole_tag = label("pinhole", size=26).next_to(hole, DOWN, buff=0.25).shift(0.35 * LEFT)
        plane = Line(S(F_M, -HALF_M), S(F_M, HALF_M), color=INK, stroke_width=5)
        plane_tag = label("image plane", size=26).next_to(plane, DOWN, buff=0.2)

        def moving(z, y):
            """The ray, the point and its spot on the image plane."""
            return VGroup(Line(O, S(z, y), color=MUTED, stroke_width=3), Dot(S(z, y), radius=0.13, color=X_C),
                          Square(0.2, color=EMPH, fill_opacity=1, stroke_width=0).move_to(S(F_M, F_M * y / z)))

        scene_point = moving(Z_A, Y_A)
        with self.say("Start with the simplest camera there is: a dark box with a pinhole. Every point of the scene "
                      "is seen along a straight line through the hole, and that line crosses the image plane at "
                      "one spot.") as tr:
            self.play(FadeIn(hole), FadeIn(hole_tag), Create(axis), run_time=1.2)
            self.play(Create(plane), FadeIn(plane_tag), run_time=1.2)
            self.wait(max(0.1, tr.get_remaining_duration() - 6.5))
            self.play(FadeIn(scene_point[1], scale=2), run_time=1.0)
            self.play(Create(scene_point[0]), run_time=1.8)
            self.play(FadeIn(scene_point[2], scale=2), run_time=0.8)
            self.play(Indicate(scene_point[2], color=EMPH, scale_factor=1.6), run_time=1.2)

        big = Polygon(O, S(Z_A, 0), S(Z_A, Y_A), color=MUTED, stroke_width=2).set_fill(MUTED, 0.18)
        small = Polygon(O, S(F_M, 0), S(F_M, F_M * Y_A / Z_A), color=EMPH, stroke_width=2).set_fill(EMPH, 0.45)
        tags = VGroup(MathTex("z", font_size=40).next_to(Line(O, S(Z_A, 0)).point_from_proportion(0.72), UP, buff=0.15),
                      MathTex("y", font_size=40).next_to(Line(S(Z_A, 0), S(Z_A, Y_A)), RIGHT, buff=0.15),
                      MathTex("f", font_size=40, color=EMPH).next_to(Line(O, S(F_M, 0)), UP, buff=0.15).shift(0.25 * RIGHT),
                      MathTex("y'", font_size=32, color=EMPH).move_to(S(F_M, 0) + np.array([0.24, -0.25, 0])))
        formula = MathTex("y'", "=", "f", r"\cdot", r"\frac{y}{z}", font_size=60).move_to([1.2, 2.6, 0])
        formula[0].set_color(EMPH)
        formula[2].set_color(EMPH)
        with self.say("From the side, that makes two triangles of the same shape. So the spot's height on the image "
                      "is the focal length, times the point's height, divided by its depth.") as tr:
            self.play(FadeIn(big), FadeIn(tags[:2]), run_time=1.3)
            self.play(FadeIn(small), FadeIn(tags[2:]), run_time=1.3)
            self.wait(max(0.1, tr.get_remaining_duration() - 6.0))
            self.play(Write(formula), run_time=2.0)
            self.play(Indicate(formula[2], color=EMPH), Indicate(tags[2], color=EMPH), run_time=1.1)
            self.play(Indicate(formula[4][0], color=INK), Indicate(tags[1], color=INK), run_time=1.1)
            self.play(Indicate(formula[4][2], color=INK), Indicate(tags[0], color=INK), run_time=1.1)

        depth_row = VGroup(T("depth", size=32, color=MUTED), DecimalNumber(Z_A, num_decimal_places=2, font_size=46),
                           T("m", size=32, color=MUTED)).arrange(RIGHT, buff=0.25)
        pixel = VGroup(T("pixel row", size=32, color=MUTED), Integer(round(pixel_row(Z_A, Y_A)), font_size=46)).arrange(RIGHT, buff=0.25)
        depth_row.move_to([4.6, 3.0, 0])
        pixel.move_to([4.6, 2.3, 0])

        def slide(start, end, **kw):
            """Move the point from (z, y) = start to end, with the ray, the spot and the two read-outs following."""
            (z0, y0), (z1, y1) = start, end

            def update(m, alpha):
                z, y = z0 + alpha * (z1 - z0), y0 + alpha * (y1 - y0)
                m.become(moving(z, y))
                depth_row[1].set_value(z).next_to(depth_row[0], RIGHT, buff=0.25)
                depth_row[2].next_to(depth_row[1], RIGHT, buff=0.25)
                pixel[1].set_value(round(pixel_row(z, y))).next_to(pixel[0], RIGHT, buff=0.25)

            return UpdateFromAlphaFunc(scene_point, update, **kw)

        with self.say("The division is perspective. Push the point back to twice the depth, and its image moves "
                      "halfway to the centre.") as tr:
            self.play(FadeOut(big), FadeOut(small), FadeOut(tags), FadeIn(depth_row), FadeIn(pixel), run_time=1.0)
            self.play(Indicate(formula[4], color=EMPH), run_time=1.2)
            self.play(slide((Z_A, Y_A), (2 * Z_A, Y_A)), run_time=max(2.0, tr.get_remaining_duration() - 0.3))
        ray = Line(O, S(2.55 * Z_A, 2.55 * Y_A), color=EMPH, stroke_width=6).set_z_index(-1)     # under the point
        ray_tag = T("one pixel = one ray", size=36, color=EMPH).move_to([-1.9, -1.6, 0])
        with self.say("But slide the point along its own ray, and the image does not move at all. A pixel is not a "
                      "point in space. It is a whole ray, and the camera has thrown away how far along it the "
                      "point was.") as tr:
            self.play(slide((2 * Z_A, Y_A), (Z_A, Y_A)), run_time=1.2)
            self.play(slide((Z_A, Y_A), (2 * Z_A, 2 * Y_A)), run_time=2.4)
            self.play(Indicate(pixel[1], color=EMPH, scale_factor=1.3), run_time=1.0)
            self.play(slide((2 * Z_A, 2 * Y_A), (0.75 * Z_A, 0.75 * Y_A)), run_time=2.0)
            self.play(Create(ray), Write(ray_tag), run_time=1.5)
            self.play(slide((0.75 * Z_A, 0.75 * Y_A), (2.2 * Z_A, 2.2 * Y_A)), run_time=max(1.5, tr.get_remaining_duration() - 1.6))
            self.play(Indicate(depth_row[1], color=EMPH, scale_factor=1.3), run_time=1.3)
        end_act(self)

    # ------------------------------------------------------------------------------------- act 2: depth
    def depth_act(self):
        cam, s = np.array([-2.5, 2.6, 0]), 12.0                # the camera on screen, and units per metre
        z_strip = 0.11                                         # depth at which the row of pixels is drawn

        def S(p_cam):
            """Screen position of a camera-frame point in the slice: x (image right) runs right, depth runs down."""
            return cam + s * np.array([p_cam[0], -p_cam[2], 0])

        on_strip = ROW_CAM * (z_strip / ROW_CAM[:, 2:3])       # each point pulled back along its ray to the strip
        width = s * z_strip * 6 / KD[0, 0]                     # six pixels wide, as drawn at that depth
        strip = VGroup(*[Rectangle(width=width * 1.05, height=0.16, stroke_width=0).set_fill(pixel_colour(c), 1).move_to(S(p))
                         for p, c in zip(on_strip, ROW_RGB)])
        hole = Dot(cam, radius=0.09, color=INK)
        cam_tag = label(f"camera, {100 * TD[2, 3]:.0f} cm above the table", size=26).next_to(hole, UP, buff=0.15)
        assert np.isclose(TD[2, 3], 0.40)                      # "forty centimetres above three cubes"
        rays = VGroup(*[Line(cam, S(p * (0.43 / p[2])), color=FAINT, stroke_width=1.5) for p in ROW_CAM[2::5]])

        inset = picture(RGB_D, 2.6).move_to([4.5, 1.7, 0])
        row_line = Line(on_picture(inset, (0, ROW)), on_picture(inset, (W, ROW)), color=EMPH, stroke_width=4)
        inset_tag = label("one row of the image", size=28, color=EMPH).next_to(inset, DOWN, buff=0.2)

        with self.say("A depth camera keeps that missing number. Bring the camera close, forty centimetres above "
                      "three cubes, and take one row of pixels from its image. Each pixel is a ray leaving the "
                      "camera.") as tr:
            self.play(FadeIn(hole), run_time=1.0)
            self.play(FadeIn(inset), run_time=1.0)
            self.wait(max(0.1, tr.get_remaining_duration() - 9.7))
            self.play(FadeIn(cam_tag, shift=0.15 * DOWN), run_time=1.2)               # "bring the camera close"
            self.wait(max(0.1, tr.get_remaining_duration() - 8.1))
            self.play(Indicate(cam_tag, color=EMPH, scale_factor=1.15), run_time=1.4)  # "forty centimetres above"
            self.wait(max(0.1, tr.get_remaining_duration() - 6.0))
            self.play(Create(row_line), FadeIn(inset_tag), run_time=1.0)
            self.play(TransformFromCopy(row_line, strip), run_time=1.8)
            self.wait(max(0.1, tr.get_remaining_duration() - 2.0))
            self.play(LaggedStart(*[Create(r) for r in rays], lag_ratio=0.05), run_time=2.0)

        def dots(alpha):
            """The row's points, a fraction alpha of the way from the strip out to their measured depth."""
            return VGroup(*[Dot(S(a + alpha * (b - a)), radius=0.04, color=pixel_colour(c))
                            for a, b, c in zip(on_strip, ROW_CAM, ROW_RGB)])

        cloud = dots(0.0)
        i_table, i_cube = SAMPLE_BAD                            # a table point at the edge and a point on the middle cube
        readings = VGroup()
        for i, side in [(i_table, DOWN), (i_cube, UP)]:
            reading = T(f"depth {ROW_CAM[i, 2]:.2f} m", size=28)
            readings.add(reading.next_to(S(ROW_CAM[i]), side, buff=0.25))
        readings[0].shift(0.9 * RIGHT)                          # under the table's edge, inside the safe area
        readings[1].shift(1.45 * RIGHT + 0.1 * UP)              # clear of the camera's axis, which runs through this cube
        readings[1].add(Line(readings[1].get_corner(DL) + 0.05 * DOWN, S(ROW_CAM[i_cube]) + 0.1 * UP, color=MUTED, stroke_width=2))
        assert np.isclose(ROW_CAM[i_table, 2] - ROW_CAM[i_cube, 2], CUBE_SIZE, atol=1e-3)
        # Depth is measured along the camera's axis: the axis, a tick on every drawn ray at its measured depth, and a
        # ruler beside the fan from the camera's level down to the table's depth.
        z_table = ROW_CAM[i_table, 2]
        axis = DashedLine(cam, S([0, 0, 0.43]), color=MUTED, stroke_width=3, dash_length=0.1)
        ticks = VGroup(*[Line(S(p) + 0.09 * LEFT, S(p) + 0.09 * RIGHT, color=EMPH, stroke_width=4) for p in ROW_CAM[2::5]])
        x_ruler = 0.34                                          # metres to the right of the axis: clear of the fan
        ruler = DoubleArrow(S([x_ruler, 0, 0]), S([x_ruler, 0, z_table]), buff=0, color=EMPH, stroke_width=3, tip_length=0.2)
        guides = VGroup(DashedLine(cam, S([x_ruler, 0, 0]), color=FAINT, stroke_width=2, dash_length=0.08),
                        DashedLine(S(ROW_CAM[np.argmax(ROW_CAM[:, 0])]), S([x_ruler, 0, z_table]), color=FAINT, stroke_width=2, dash_length=0.08))
        ruler_tag = VGroup(T("depth:", size=28, color=EMPH), T("along the camera's axis", size=28, color=EMPH))
        ruler_tag.arrange(DOWN, buff=0.12, aligned_edge=LEFT).next_to(ruler, RIGHT, buff=0.25).shift(1.2 * DOWN)
        with self.say("And for each pixel, the depth image says how far out along the camera's axis the surface "
                      "was. Push every pixel out along its ray until it reaches its depth, and the row turns into "
                      "a profile of the scene: the flat table, and three cubes standing on it.") as tr:
            self.add(cloud)
            self.play(Create(axis), run_time=1.0)
            self.play(Create(guides), GrowFromCenter(ruler), FadeIn(ruler_tag), run_time=1.4)
            self.play(LaggedStart(*[FadeIn(t, scale=2) for t in ticks], lag_ratio=0.08), run_time=2.2)
            self.wait(max(0.1, tr.get_remaining_duration() - 9.5))
            # The ticks fade as the points arrive on them, so that none is left drawn over a point.
            self.play(rebuild(cloud, dots), FadeOut(ticks, rate_func=lambda t: smooth(max(0.0, (t - 0.6) / 0.4))),
                      run_time=3.5)
            self.play(FadeIn(readings[0]), run_time=0.8)
            self.play(FadeIn(readings[1]), run_time=0.8)
            self.play(LaggedStart(*[Indicate(VGroup(*[cloud[k] for k in _cubes[c]]), color=INK, scale_factor=1.25)
                                    for c in ROW_CLUSTERS], lag_ratio=0.4), run_time=max(1.5, tr.get_remaining_duration()))
        self.wait(0.5)
        end_act(self)

    # ------------------------------------------------------------------------------------- act 3: the change of frame
    def frame_act(self):
        centre, s = np.array([0.6, -2.1, 0]), 9.0              # where the table point under the camera is drawn

        def at(p_world):
            return centre + s * proj(np.asarray(p_world) - [TD[0, 3], TD[1, 3], 0.0])

        cloud = VGroup(*[Dot(at(p), radius=0.03, color=pixel_colour(c)) for p, c in zip(GRID_WORLD, GRID_RGB)])
        cam_frame = triad(TD[:3, :3], length=0.95, labels=True).shift(at(TD[:3, 3]))
        cam_tag = label("camera", size=28, color=INK).next_to(at(TD[:3, 3]), UP, buff=0.25)
        with self.say("Do that for every row, and the image becomes a cloud of points in three dimensions.") as tr:
            self.play(FadeIn(cam_frame.axes), FadeIn(cam_tag), run_time=1.0)
            self.play(FadeIn(cloud, lag_ratio=0.002), run_time=max(2.0, tr.get_remaining_duration() - 0.3))

        point = Dot(at(P_WORLD), radius=0.08, color=X_C)
        ray = dashed(at(TD[:3, 3]), at(P_WORLD))
        from_cam = VGroup(T("measured from the camera", size=28, color=MUTED), T(vec(P_CAM), size=38, color=X_C)).arrange(DOWN, buff=0.15)
        from_cam.move_to([-3.6, 1.9, 0])
        # The triad is seen from the side, so its arrows do not point where the words say on screen: the camera's
        # image beside it carries x (right) and y (down) as the image's own axes, and z is drawn on along the view.
        shot = picture(RGB_D, 1.8).move_to([-4.6, -0.2, 0])
        corner = shot.get_corner(UL) + 0.15 * (LEFT + UP)
        image_axes = VGroup(*[Arrow(corner, corner + d, buff=0, color=AXIS_COLORS[i], stroke_width=5, tip_length=0.2,
                                    max_tip_length_to_length_ratio=0.35, max_stroke_width_to_length_ratio=12)
                              for i, d in enumerate([1.2 * RIGHT, 1.2 * DOWN])])
        image_letters = VGroup(T("x", size=26, color=AXIS_COLORS[0], slant=ITALIC).next_to(image_axes[0], RIGHT, buff=0.12),
                               T("y", size=26, color=AXIS_COLORS[1], slant=ITALIC).next_to(image_axes[1], DOWN, buff=0.12))
        shot_tag = label("the camera's image", size=26).next_to(shot, DOWN, buff=0.2)
        z_dir = normalize(cam_frame.axes[2].get_end() - cam_frame.axes[2].get_start())
        view = DashedLine(cam_frame.axes[2].get_end() + 0.5 * z_dir, cam_frame.axes[2].get_end() + 1.5 * z_dir,
                          color=AXIS_COLORS[2], stroke_width=3, dash_length=0.1)      # past the letter z, above the cloud
        with self.say("These points are measured from the camera: x to the right of the image, y down, and z "
                      "straight out of the lens.") as tr:
            self.play(FadeIn(point, scale=2), Create(ray), FadeIn(from_cam), run_time=1.5)
            self.play(FadeIn(cam_frame.labels), FadeIn(shot), FadeIn(shot_tag), run_time=0.6)
            along = [[GrowArrow(image_axes[0]), FadeIn(image_letters[0])],
                     [GrowArrow(image_axes[1]), FadeIn(image_letters[1])],
                     [Create(view)]]
            for i in range(3):
                self.play(Indicate(cam_frame.axes[i], color=AXIS_COLORS[i], scale_factor=1.25),
                          Indicate(cam_frame.labels[i], color=AXIS_COLORS[i], scale_factor=1.6), *along[i],
                          run_time=max(0.9, tr.get_remaining_duration() / (3 - i)))

        world = triad(np.eye(3), length=0.95, labels=True).shift(at([0, 0, 0]))
        world_tag = label("the robot's base", size=28, color=INK).next_to(at([0, 0, 0]), DOWN, buff=0.3)
        along = normalize(at(TD[:3, 3]) - at([0, 0, 0]))     # the arrow stops short of both triads and their letters
        link = Arrow(at([0, 0, 0]) + 1.5 * along, at(TD[:3, 3]) - 1.5 * along, buff=0, color=INK, stroke_width=3, tip_length=0.22)
        link_name = MathTex(r"T_{\text{world}\,\text{cam}}", font_size=40).move_to(link.get_center() + np.array([-0.95, 0.5, 0]))
        equation = MathTex(r"p_{\text{world}}", "=", r"T_{\text{world}\,\text{cam}}", r"\;p_{\text{cam}}", font_size=46)
        equation.move_to([4.1, 2.7, 0])                                 # it ends at x = 6.52
        from_base = VGroup(T("measured from the base", size=28, color=MUTED), T(vec(P_WORLD), size=38, color=X_C)).arrange(DOWN, buff=0.15)
        from_base.move_to([4.1, 1.3, 0])
        ray_base = dashed(at([0, 0, 0]), at(P_WORLD))
        with self.say("The arm needs them measured from its base. Between the two frames is one rigid transform "
                      "from part two: the pose of the camera in the world. Multiply every point by it, and each "
                      "pixel now has a position in the robot's own frame.") as tr:
            # The image's place is wanted by the base's triad: it goes first, and the triad comes in after it.
            self.play(FadeOut(Group(shot, shot_tag, image_axes, image_letters, view), rate_func=lambda t: smooth(min(1.0, t / 0.4))),
                      *[FadeIn(m, rate_func=lambda t: smooth(max(0.0, (t - 0.4) / 0.6))) for m in (world, world_tag)],
                      run_time=1.2)
            self.wait(max(0.1, tr.get_remaining_duration() - 10.5))
            self.play(GrowArrow(link), FadeIn(link_name), run_time=1.5)
            self.wait(max(0.1, tr.get_remaining_duration() - 6.5))
            self.play(Write(equation), run_time=1.8)
            self.play(Create(ray_base), TransformFromCopy(from_cam[1], from_base[1]), FadeIn(from_base[0]), run_time=1.8)
            self.play(Indicate(from_base[1], color=X_C, scale_factor=1.12), run_time=1.2)
        self.wait(0.8)
        end_act(self)

    # ------------------------------------------------------------------------------------- act 4: the table, the cubes
    def table_act(self):
        origin, s = np.array([0.0, -2.3, 0]), 16.0             # the table point under the camera, and units per metre

        def S(p_world):
            """Screen position in the slice: world -y (image right) runs right, world z runs up."""
            return origin + s * np.array([-p_world[1], p_world[2], 0])

        dots = VGroup(*[Dot(S(p), radius=0.05, color=INK) for p in ROW_WORLD])
        n = len(ROW_WORLD)
        tally = VGroup(T("points that agree:", size=34, color=MUTED), Integer(0, font_size=50), T(f"of {n}", size=34, color=MUTED))
        tally.arrange(RIGHT, buff=0.3).move_to([0, 2.2, 0])

        def candidate(sample, votes_for, colour):
            """Rings on the two sampled points, the line through them across the picture, and the points that agree."""
            a, b = S(ROW_WORLD[sample[0]]), S(ROW_WORLD[sample[1]])
            direction = (b - a) / np.linalg.norm(b - a)
            direction = direction if direction[0] > 0 else -direction
            line = Line(a + direction * (-5.6 - a[0]) / direction[0], a + direction * (5.6 - a[0]) / direction[0],
                        color=colour, stroke_width=3)
            rings = VGroup(*[Circle(radius=0.17, color=colour, stroke_width=4).move_to(p) for p in (a, b)])
            return rings, line, VGroup(*[dots[k] for k in np.nonzero(votes_for)[0]])

        def vote(sample, votes_for, colour, run_time):
            rings, line, agree = candidate(sample, votes_for, colour)
            self.play(Create(rings), run_time=0.8)
            self.play(Create(line), run_time=1.0)
            self.play(agree.animate.set_color(colour),
                      UpdateFromAlphaFunc(tally[1], lambda m, al: m.set_value(round(al * votes_for.sum())).next_to(tally[0], RIGHT, buff=0.3)),
                      tally[2].animate.next_to(tally[0], RIGHT, buff=0.3 + 0.3 + Integer(int(votes_for.sum()), font_size=50).width),
                      run_time=run_time)
            return VGroup(rings, line), agree

        with self.say("A cloud is only points. Nothing in it says table, or cube. So find the table first. Pick a "
                      "few points at random, lay a plane through them, and count how many other points agree.") as tr:
            self.play(LaggedStart(*[FadeIn(d) for d in dots], lag_ratio=0.01), run_time=2.0)
            self.wait(max(0.1, tr.get_remaining_duration() - 5.6))
            self.play(FadeIn(tally), run_time=0.8)
            bad, bad_agree = vote(SAMPLE_BAD, VOTES_BAD, EMPH, 1.5)
        name = T("RANSAC", size=44, color=EMPH).move_to([0, 3.0, 0])
        with self.say("A sample that touches a cube gives a tilted plane, and few votes. A sample on the table "
                      "gives the table, and almost every point agrees. This is RANSAC: the points that belong to "
                      "something else never get a vote.") as tr:
            self.play(Indicate(tally[1], color=EMPH, scale_factor=1.3), run_time=1.5)
            self.wait(max(0.1, tr.get_remaining_duration() - 9.6))
            self.play(FadeOut(bad), bad_agree.animate.set_color(INK), run_time=0.8)
            good, good_agree = vote(SAMPLE_GOOD, VOTES_GOOD, EST_C, 1.8)
            self.play(Indicate(tally[1], color=EST_C, scale_factor=1.3), run_time=1.2)
            self.play(Write(name), run_time=1.0)
            rest = VGroup(*[dots[k] for k in _cubes])
            self.play(Indicate(rest, color=INK, scale_factor=1.15), run_time=max(1.0, tr.get_remaining_duration()))

        v0, rows = 170, 140                                     # the band of the image that holds the three cubes
        image = picture(RGB_D[v0:v0 + rows], 2.3).move_to([0, 1.3, 0])
        marks = VGroup()
        for T_world_top in FOUND_D.values():                    # each estimated top-face frame, projected into the image
            uv, _ = project(KD, TD, transform_points(T_world_top, 0.04 * np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]])))
            o, x_tip, y_tip = [on_picture(image, p - [0, v0], (W, rows)) for p in uv]
            marks.add(VGroup(Arrow(o, x_tip, buff=0, color=AXIS_COLORS[0], stroke_width=7, tip_length=0.2, max_tip_length_to_length_ratio=0.5),
                             Arrow(o, y_tip, buff=0, color=AXIS_COLORS[1], stroke_width=7, tip_length=0.2, max_tip_length_to_length_ratio=0.5),
                             Dot(o, radius=0.08, color=INK)))
        boxes = VGroup(*[SurroundingRectangle(VGroup(*[dots[k] for k in _cubes[c]]), color=EST_C, buff=0.12, stroke_width=3)
                         for c in ROW_CLUSTERS])
        with self.say("Remove the table, and what is left falls into separate clusters, one for each cube. Fit a "
                      "box to each cluster, and you have its position and its angle.") as tr:
            self.play(FadeOut(good), FadeOut(good_agree), FadeOut(tally), FadeOut(name), run_time=1.2)
            self.play(LaggedStart(*[Create(b) for b in boxes], lag_ratio=0.4),
                      *[dots[k].animate.set_color(EST_C) for k in _cubes], run_time=2.0)
            self.wait(max(0.1, tr.get_remaining_duration() - 4.2))
            self.play(FadeIn(image), run_time=1.0)
            self.play(LaggedStart(*[FadeIn(m, scale=1.5) for m in marks], lag_ratio=0.3), run_time=1.6)
        self.wait(1.0)
        end_act(self)

    # ------------------------------------------------------------------------------------- act 5: the reach
    def reach_act(self):
        frames, lift = reach()
        assert lift > 0.08                                      # "the arm goes to the cube and picks it up"
        film = picture(frames[0], 4.5).move_to([-3.3, -0.3, 0])
        last = len(frames) - 1

        def show(m, alpha):
            m.pixel_array = frames[int(round(alpha * last))]

        est = VGroup(T("from one depth image", size=28, color=EST_C), T(vec(FOUND["red"][:3, 3], 3), size=34, color=EST_C)).arrange(DOWN, buff=0.15)
        truth = VGroup(T("the simulator's truth", size=28, color=REF_C), T(vec(TOP_TRUE, 3), size=34, color=REF_C)).arrange(DOWN, buff=0.15)
        error = VGroup(T("error", size=32, color=MUTED), T(f"{ERROR_MM:.2f} mm", size=46)).arrange(RIGHT, buff=0.35)
        est.move_to([3.5, 1.6, 0])
        truth.move_to([3.5, 0.1, 0])
        error.move_to([3.5, -1.5, 0])
        with self.say("Now close the loop. Hand that pose to inverse kinematics, and the arm goes to the cube and "
                      "picks it up. Nobody told it where the cube was. It was shown a picture.") as tr:
            self.play(FadeIn(film), FadeIn(est), run_time=1.2)
            self.play(UpdateFromAlphaFunc(film, show, rate_func=linear), run_time=max(4.0, tr.get_remaining_duration() - 0.2))
        with self.say("Compared with the simulator's ground truth, the estimate is off by a few hundredths of a "
                      "millimetre. That is too good to be true for a real camera: a simulated depth image has no "
                      "noise.") as tr:
            self.play(FadeIn(truth, shift=0.2 * UP), run_time=1.2)
            self.wait(max(0.1, tr.get_remaining_duration() - 8.5))
            self.play(FadeIn(error, shift=0.2 * UP), run_time=1.0)
            self.play(Indicate(error[1], color=EMPH, scale_factor=1.2), run_time=1.5)
        end_act(self)

    def calibration_act(self):
        u0, v0, w, h = 372, 204, 136, 102                       # the window of the overhead image around the red cube
        crop = picture(RGB[v0:v0 + h, u0:u0 + w], 4.5).move_to([-3.3, -0.3, 0])

        def outline(T_world_top, colour):
            uv, _ = project(K, T_WORLD_CAM, top_face(T_world_top))
            return Polygon(*[on_picture(crop, p - [u0, v0], (w, h)) for p in uv], color=colour, stroke_width=5)

        true_box = outline(T_RED_TRUE @ make_T(np.eye(3), [0, 0, CUBE_SIZE / 2]), REF_C)       # the true top face
        wrong_box = outline(FOUND_TILTED["red"], EST_C)                                         # the estimate with the tilted pose
        # The estimate lands above the cube in this picture, so its label goes above the picture and the cube's below,
        # each joined to its outline by a thin leader line.
        wrong_tag = label("where the arm would go", size=28, color=EST_C).next_to(crop, UP, buff=0.25)
        true_tag = label("where the cube is", size=28, color=REF_C).next_to(crop, DOWN, buff=0.25)
        assert wrong_box.get_center()[1] > true_box.get_center()[1]
        wrong_tag.set_x(wrong_box.get_x())
        true_tag.set_x(true_box.get_x())
        wrong_lead = Line(wrong_tag.get_bottom() + 0.06 * DOWN, wrong_box.get_top(), color=EST_C, stroke_width=2)
        true_lead = Line(true_tag.get_top() + 0.06 * UP, true_box.get_bottom(), color=REF_C, stroke_width=2)
        cause = VGroup(T("camera pose wrong by", size=32, color=MUTED), T(f"{TILT_DEG:.0f}°", size=52)).arrange(DOWN, buff=0.2)
        effect = VGroup(T("the cube is misplaced by", size=32, color=MUTED), T(f"{SHIFT_MM:.0f} mm", size=52, color=EMPH)).arrange(DOWN, buff=0.2)
        cause.move_to([3.5, 1.3, 0])
        effect.move_to([3.5, -1.2, 0])
        with self.say("On a real robot, the weak link is knowing exactly where the camera is. Tilt the camera's "
                      "pose by one degree, and the cube lands two centimetres away from where it really is.") as tr:
            self.play(FadeIn(crop), run_time=1.0)
            self.play(Create(true_box), FadeIn(true_tag), Create(true_lead), run_time=1.2)
            self.wait(max(0.1, tr.get_remaining_duration() - 6.2))
            self.play(FadeIn(cause, shift=0.2 * UP), run_time=1.0)
            self.play(TransformFromCopy(true_box, wrong_box), run_time=1.6)
            self.play(FadeIn(wrong_tag), Create(wrong_lead), run_time=0.8)
            self.play(FadeIn(effect, shift=0.2 * UP), run_time=1.0)
            self.play(Indicate(effect[1], color=EMPH, scale_factor=1.15), run_time=1.2)
        self.wait(1.0)
