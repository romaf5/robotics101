"""Part 13 · Perception.  From a depth image to the pose of a cube, and the arm picking up what the camera saw.

The pinhole camera (intrinsics), where the camera is (extrinsics, two axis conventions), depth images and
back-projection to a point cloud in the world frame, RANSAC for the table, clustering and a box pose for the cubes,
the reach that closes the loop, triangulation from two views, and what learned perception adds.
"""
from common import md, code, src, video, quiz_cells, exercise_cells

PART = 13
CELLS = []

# ------------------------------------------------------------------------------------------------------ header
CELLS.append(md(r"""
---
# Part 13 · Perception

Parts 11 and 12 treated a measurement as a number that arrives with some noise: a range, a bearing, a position.
This Part opens the sensor and asks where such numbers come from. A robot arm stands at a table with three
cubes on it. A camera hangs above the table. The arm's controller (Parts 4 and 6) can put the hand at any pose
you give it, written in the frame of the robot's base. The camera gives a grid of pixels. **Between the two there
is a gap: nothing in an image says where anything is, in metres, in the robot's frame.** Closing that gap with
geometry is this Part.

You already know what a convolutional network does with an image. What is probably new is the geometry of how
the image was formed, and that geometry is what lets a robot act on what it sees. It is also short: one
formula with a division in it, and the rigid transforms of Part 2.

**What you build**

* The **pinhole camera**: how a point in space becomes a pixel, the matrix $K$ that holds the lens (the
  *intrinsics*), and exactly what the projection throws away.
* The **camera's pose** (the *extrinsics*), with the axis convention that trips everyone once.
* **Depth images**, and the inverse of the projection: from pixels back to a **point cloud** in the robot's frame.
* **RANSAC** to find the table in the cloud, clustering to separate the cubes, and a pose for each cube,
  checked against the simulator's ground truth to the millimetre.
* **The loop, closed**: the arm picks up a cube whose position it was never told, only shown.
* Two views instead of a depth sensor (triangulation), and what learned perception adds to all of this.

**Notation.** As in Part 2, $p_a$ is a point measured in frame $a$ and $T_{ab}$ is the pose of frame $b$ seen
from frame $a$, so that $p_a = T_{ab}\,p_b$. Two frames matter here: the world frame $w$ (the table surface is
$z = 0$ and the robot's base is at the origin, so "world" and "base" are the same frame in this Part) and the
camera frame $c$. In code: `p_world`, `p_cam`, `T_world_cam`. A pixel is $(u, v)$: $u$ counts columns to the
right, $v$ counts rows downwards, as in an image array `image[v, u]`.
"""))

CELLS.append(video(13))

# ------------------------------------------------------------------------------------------------------ 13.1
CELLS.append(md(r"""
## 13.1 A camera is a projection

Make a small hole in the side of a dark box. Light from every point of the scene travels in a straight line
through the hole and lands on the back wall, where it paints an (upside-down) image. That is a camera. A lens
only gathers more light; the geometry is that of the hole.

Give the camera its own frame, with the origin at the hole. **The convention of computer vision, used throughout
this Part: $x$ points to the right of the image, $y$ points down, and $z$ points forward, out of the lens.** It
is right-handed, and it is chosen so that $x$ and $y$ run the same way as columns and rows.

To avoid the upside-down image, draw the image plane *in front* of the hole instead of behind it, at a
distance $f$, the **focal length**. The image is the same, the right way up. A point at $(x, y, z)$ in the camera
frame is seen along the straight line from the origin to the point. Where does that line cross the image plane?
Look at it from the side: two triangles with the same angle at the hole, one with sides $y$ and $z$, one with
sides $y'$ and $f$. They are similar, so

$$\frac{y'}{f} = \frac{y}{z} \qquad\Longrightarrow\qquad y' = f\,\frac{y}{z}, \qquad\text{and in the same way}\qquad x' = f\,\frac{x}{z}.$$

**That division by $z$ is the whole of perspective.** Twice as far means half as large.
"""))

CELLS.append(code(r"""
f = 0.5                                                  # focal length of this drawing: the image plane is at z = f
A, B, C = np.array([1.5, 0.45]), np.array([3.0, 0.90]), np.array([3.0, 0.45])     # three points, as (z, y)

fig, ax = plt.subplots(figsize=(9, 3.6))
ax.axhline(0, color=MUTED, lw=1, ls="--")                # the optical axis: the camera's z axis
ax.plot([f, f], [-0.25, 1.05], color=INK2, lw=2.5)       # the image plane, seen edge-on
ax.fill([0, A[0], A[0]], [0, 0, A[1]], color=PALETTE[0], alpha=0.12)             # the large triangle: sides y and z
ax.fill([0, f, f], [0, 0, f * A[1] / A[0]], color=PALETTE[0], alpha=0.45)        # the small one: sides y' and f
for point, name, colour in [(A, "A", PALETTE[0]), (B, "B", PALETTE[1]), (C, "C", PALETTE[2])]:
    ax.plot([0, point[0]], [0, point[1]], color=colour, lw=1.5)                  # the ray from the point to the hole
    ax.plot(*point, "o", color=colour, ms=9)
    ax.text(point[0] + 0.06, point[1] + 0.02, name, color=colour, fontweight="bold", va="center")
    ax.plot(f, f * point[1] / point[0], "s", color=colour, ms=7 if name != "B" else 4)
ax.plot(0, 0, "o", color=INK, ms=7)
ax.text(-0.04, -0.09, "pinhole", ha="center"); ax.text(f, -0.33, "image plane", ha="center")
ax.text(3.35, -0.02, "z (forward)", color=MUTED, va="bottom", ha="right")
ax.set(xlim=(-0.3, 3.4), ylim=(-0.42, 1.12)); ax.invert_yaxis(); ax.set_aspect("equal")
finish(ax, "Seen from the side: every point slides along its ray onto the image plane", "z  (m)", "y  (m), pointing down")
plt.show()
for name, (z, y) in [("A", A), ("B", B), ("C", C)]:
    print(f"{name}: y = {y:.2f} m at z = {z:.1f} m   ->   y' = f y / z = {f * y / z:.3f} m on the image plane")
"""))

CELLS.append(md(r"""
**What to notice.** A and B lie on the same ray, B twice as far from the hole and twice as far below the axis.
They land on the same spot of the image plane (the two squares coincide): **the image cannot tell them apart**.
C is as far below the axis as A but twice as far away, and lands half as far from the centre of the image.

### From metres to pixels

A sensor does not report metres on an image plane; it reports a column and a row. Two more facts about the
camera convert one into the other. Measure the focal length in *pixel widths* (so $f$ becomes a number of
pixels), and note where the optical axis pierces the image, the **principal point** $(c_x, c_y)$, close to the
centre of the image. Then

$$u = f\,\frac{x}{z} + c_x, \qquad v = f\,\frac{y}{z} + c_y .$$

Pack the three numbers into a matrix and the two formulas become one product followed by one division:

$$z\begin{pmatrix}u\\v\\1\end{pmatrix} = \underbrace{\begin{pmatrix} f & 0 & c_x\\ 0 & f & c_y\\ 0 & 0 & 1\end{pmatrix}}_{K}\begin{pmatrix}x\\y\\z\end{pmatrix}.$$

$K$ is the **intrinsic matrix**: everything about the camera that does not change when you move it. A
manufacturer rarely quotes $f$ in pixels; it quotes a **field of view**, the full angle the image spans. Half
the image height, $H/2$ pixels, subtends half the vertical field of view, so $f = (H/2)/\tan(\text{fovy}/2)$:
similar triangles once more.

One detail that costs half a pixel if ignored: in this course $(u, v) = (0, 0)$ is the top-left *corner* of the
top-left pixel, so the centre of the pixel in column $c$, row $r$ is at $(c + 0.5,\ r + 0.5)$, and the principal
point of a centred lens is exactly $(W/2, H/2)$.
"""))

CELLS.append(src("perception", "camera_intrinsics"))

CELLS.append(code(r"""
WIDTH, HEIGHT = 640, 480                                 # the image size used in the whole Part
K_cam = camera_intrinsics(np.deg2rad(30), WIDTH, HEIGHT)  # a lens with a 30° vertical field of view
print("K =\n", K_cam.round(1))

def pinhole(K, p_cam):
    '''Pixel (u, v) of the point p_cam = (x, y, z), given in the camera frame.'''
    u, v, w = K @ p_cam                                  # w is z: the last row of K is (0, 0, 1)
    return np.array([u, v]) / w

a = np.array([0.10, 0.05, 1.0])
for name, p_cam in [("a", a), ("2 a (same ray, twice as far)", 2 * a), ("a pushed back to z = 2", np.array([0.10, 0.05, 2.0]))]:
    print(f"{name:30s} p_cam = {p_cam}  ->  pixel {pinhole(K_cam, p_cam).round(1)}")
print(f"\na 4 cm cube seen from 1.26 m is {K_cam[0, 0] * 0.04 / 1.26:.1f} pixels wide")
"""))

CELLS.append(md(r"""
**What to notice**

* The focal length is about 896 *pixels*, and the principal point is the middle of the 640 × 480 image.
* `a` and `2 a` give the same pixel. A pixel does not correspond to a point; it corresponds to a whole **ray**.
  This is the one piece of information a camera destroys, and the rest of this Part is about getting it back.
* Pushing the point back to twice the depth halves its offset from the principal point (from 89.6 and 44.8
  pixels to 44.8 and 22.4).
* The last line is a number to remember for later: the cubes of this Part will be about 28 pixels wide, so one
  pixel is about 1.4 mm on a cube.
"""))

CELLS += exercise_cells("13.1",
    r"""
### Exercise 13.1 · The ray behind a pixel

Run the projection backwards as far as it will go. Given the intrinsics `K` and a pixel `uv = (u, v)`, return
the **direction of the ray** that the pixel looks along: a unit vector in the camera frame (x right, y down,
z forward). Every point that the camera could be seeing at that pixel is a positive multiple of this vector.

Solve $u = f_x\,x/z + c_x$ and $v = f_y\,y/z + c_y$ for $x/z$ and $y/z$; that gives a point on the ray at
$z = 1$; then scale it to length one. Read $f_x, f_y, c_x, c_y$ from `K` (do not assume that $f_x = f_y$).
""",
    r"""
def pixel_to_ray(K, uv):
    # YOUR CODE HERE
    raise NotImplementedError
""",
    r"""
def _tests(fn):
    K = np.array([[100.0, 0, 50], [0, 100.0, 40], [0, 0, 1]])
    got = fn(K, np.array([50.0, 40.0]))
    assert got is not None, "return the direction as an array of three numbers"
    got = np.asarray(got, dtype=float)
    assert got.shape == (3,), f"return three numbers (shape (3,)), got shape {got.shape}"
    assert np.allclose(got, [0, 0, 1]), (
        f"the principal point (cx, cy) looks straight along the optical axis, (0, 0, 1); got {got.round(3) + 0.0}. "
        "Subtract cx and cy before dividing by the focal length")

    # A pixel 100 columns right of the principal point, with f = 100: x / z = 1, so the ray is (1, 0, 1) / sqrt(2).
    got = np.asarray(fn(K, np.array([150.0, 40.0])), dtype=float)
    assert not np.allclose(got, [1, 0, 1]), "the direction is right, but it is not a unit vector: divide by its length"
    assert np.isclose(np.linalg.norm(got), 1), f"return a unit vector; this one has length {np.linalg.norm(got):.3f}"
    assert np.allclose(got, np.array([1, 0, 1]) / np.sqrt(2)), f"pixel (150, 40): expected (0.707, 0, 0.707), got {got.round(3)}"

    # A pixel 100 rows below the principal point: y points down, so the ray is (0, 1, 1) / sqrt(2).
    got = np.asarray(fn(K, np.array([50.0, 140.0])), dtype=float)
    assert not np.allclose(got, np.array([0, -1, 1]) / np.sqrt(2)), (
        "a pixel below the centre of the image has a ray with positive y: the camera's y axis points down, as rows do")
    assert np.allclose(got, np.array([0, 1, 1]) / np.sqrt(2)), f"pixel (50, 140): expected (0, 0.707, 0.707), got {got.round(3)}"

    # Different focal lengths along the two axes: fx = 200, fy = 100.  Pixel (250, 140): x / z = 1, y / z = 1.
    K2 = np.array([[200.0, 0, 50], [0, 100.0, 40], [0, 0, 1]])
    got = np.asarray(fn(K2, np.array([250.0, 140.0])), dtype=float)
    assert np.allclose(got, np.ones(3) / np.sqrt(3)), (
        f"with fx = 200 and fy = 100, pixel (250, 140) looks along (1, 1, 1) / sqrt(3); got {got.round(3) + 0.0}. "
        "Use K[0, 0] for x and K[1, 1] for y")

    # Any point along the returned ray must project back onto the pixel.
    rng = np.random.default_rng(0)
    for uv in rng.uniform(0, 80, size=(5, 2)):
        p = 3.7 * np.asarray(fn(K2, uv), dtype=float)
        assert np.allclose((K2 @ p)[:2] / p[2], uv), f"a point on the ray of pixel {uv.round(1)} does not project back to it"
""",
    r"""
def pixel_to_ray(K, uv):
    x = (uv[0] - K[0, 2]) / K[0, 0]          # x / z, from u = fx x / z + cx
    y = (uv[1] - K[1, 2]) / K[1, 1]          # y / z, from v = fy y / z + cy
    ray = np.array([x, y, 1.0])              # the point of the ray at z = 1
    return ray / np.linalg.norm(ray)
""", "pixel_to_ray")

# ------------------------------------------------------------------------------------------------------ 13.2
CELLS.append(md(r"""
## 13.2 Where the camera is

The pinhole formula wants the point in the *camera's* frame. The robot's world is described in the *world*
frame. Between them is one rigid transform, exactly the kind that Part 2 chained from a camera through a gripper
to a base: $T_{wc}$, the pose of the camera in the world (`T_world_cam`), called the camera's **extrinsics**.
A world point reaches a pixel in two steps:

$$p_c = T_{wc}^{-1}\,p_w \quad\text{(world frame} \to \text{camera frame)}, \qquad
z\,(u, v, 1)^\top = K\,p_c \quad\text{(camera frame} \to \text{pixel)}.$$

First, the scene. The course's tabletop is a Panda arm at a table with three cubes, two coloured zones and
three fixed cameras. Two cameras are used here: `overhead` hangs 1.3 m above the table and looks straight down;
`front` looks back at the arm from the far side of the table. The arm starts swung to the side
(`PANDA_ASIDE`), out of the overhead camera's view. Two of the cubes are turned by a few degrees, to make the
problem honest.
"""))

CELLS.append(code(r"""
from r101.envs.tabletop import make_tabletop, set_cube_pose, cube_pose, PANDA_ASIDE, CUBE_SIZE, CUBE_RGBA

model, data = make_tabletop(arm_q=PANDA_ASIDE)
set_cube_pose(model, data, "red", (0.52, -0.17), yaw=np.deg2rad(25))
set_cube_pose(model, data, "blue", (0.42, 0.16), yaw=np.deg2rad(-15))

rgb = render(model, data, camera="overhead", width=WIDTH, height=HEIGHT)   # (H, W, 3) uint8
rgb_front = render(model, data, camera="front", width=WIDTH, height=HEIGHT)
fig, axes = plt.subplots(1, 2, figsize=(10, 3.9))
for ax, image, title in zip(axes, [rgb, rgb_front], ['camera "overhead"', 'camera "front"']):
    ax.imshow(image); ax.grid(False); ax.set_xticks([0, WIDTH]); ax.set_yticks([0, HEIGHT])
    finish(ax, title, "u (columns)", "v (rows)")
plt.tight_layout(); plt.show()
"""))

CELLS.append(md(r"""
These two images are all the robot will be given. Where the cubes are is stored in the simulator, and it will
be used only to *check* the answers.

MuJoCo knows each camera's position and orientation. One trap sits here, and it is the camera's version of the
quaternion-order trap of Part 2. **There are two conventions for a camera's axes.** Graphics software (OpenGL,
MuJoCo, Blender) has the camera look along its *negative* $z$ axis, with $y$ up. Computer vision (OpenCV, ROS's
optical frames, this course) has it look along *positive* $z$, with $y$ down. Both have $x$ to the right. They
differ by a half turn about the $x$ axis, which flips $y$ and $z$: a valid rotation, so nothing fails loudly when
the two are confused; the cloud just comes out mirrored behind the camera. `camera_pose` is the one place in the
course that converts.
"""))

CELLS.append(src("perception", "camera_pose"))

CELLS.append(code(r"""
from r101.plot3d import axes_3d, draw_frame, XYZ

T_world_cam = camera_pose(model, data, "overhead")
T_world_front = camera_pose(model, data, "front")
print("T_world_cam (overhead) =\n", T_world_cam.round(3) + 0.0)

fig = plt.figure(figsize=(6.4, 5.4))
ax = axes_3d(fig, lim=((-0.3, 1.7), (-1.0, 1.0), (0.0, 1.5)), title="World frame and the two camera frames (z blue: the viewing direction)")
table = np.array([[0.2, -0.45, 0], [0.9, -0.45, 0], [0.9, 0.45, 0], [0.2, 0.45, 0], [0.2, -0.45, 0]])
ax.plot(*table.T, color=MUTED, lw=1.5)
for colour in CUBE_RGBA:
    ax.scatter(*cube_pose(model, data, colour)[:3, 3], color=CUBE_RGBA[colour][:3], marker="s", s=30, depthshade=False)
for name, T, offset in [("world", np.eye(4), [-0.05, -0.2, 0.05]), ("overhead", T_world_cam, [0.0, 0.12, 0.1]),
                        ("front", T_world_front, [0.0, 0.15, 0.1])]:
    draw_frame(ax, T[:3, :3], T[:3, 3], length=0.3)
    ax.text(*(T[:3, 3] + offset), name, color=INK2, ha="center")
plt.show()
"""))

CELLS.append(md(r"""
**What to notice.** Read the matrix with Part 2's rule: *the columns of a rotation are where the axes land*.

* The last column is the camera's position: $(0.55, 0, 1.3)$, above the middle of the work area.
* The third column is the camera's $z$ axis in world coordinates: $(0, 0, -1)$. The camera looks straight down,
  and in the figure both cameras' blue arrows point at the table.
* The first column says image-right is the world's $-y$; the second says image-down is the world's $-x$. So
  in the overhead image the robot's base is beyond the *bottom* edge, and "forward for the robot" is up.

With the pose in hand, the full projection is two lines. `project` is the pinhole formula of 13.1 with the
change of frame in front of it.
"""))

CELLS.append(src("perception", "project"))

CELLS.append(md(r"""
A test worth running whenever a camera is set up: take points whose world positions are known, project them, and
draw them on the image. If the intrinsics, the pose or the axis convention is wrong, the dots miss. Here the
known points are the eight corners of each cube (from the simulator's ground truth), and the test is run on
both cameras.
"""))

CELLS.append(code(r"""
K_front = camera_intrinsics(np.deg2rad(model.cam_fovy[model.camera("front").id]), WIDTH, HEIGHT)  # a wider lens: its own K
signs = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
corners_cube = signs * CUBE_SIZE / 2                                     # the 8 corners, in the cube's own frame

fig, axes = plt.subplots(1, 2, figsize=(10, 3.9))
for ax, image, K_view, T_view, window in [(axes[0], rgb, K_cam, T_world_cam, (360, 520, 320, 200)),
                                           (axes[1], rgb_front, K_front, T_world_front, (228, 308, 377, 317))]:
    ax.imshow(image); ax.grid(False)
    for colour in CUBE_RGBA:
        corners_world = transform_points(cube_pose(model, data, colour), corners_cube)     # cube frame -> world
        uv, depth_of_corner = project(K_view, T_view, corners_world)                        # world -> pixels
        ax.plot(*uv.T, "o", mfc="none", mec="black", ms=7, mew=1.3)
    ax.set(xlim=window[:2], ylim=window[2:])                             # zoom in on the red cube
finish(axes[0], "overhead: projected corners of the red cube", "u", "v")
finish(axes[1], "front: projected corners of the red cube", "u", "v")
plt.tight_layout(); plt.show()

top_red = cube_pose(model, data, "red") @ np.array([0, 0, CUBE_SIZE / 2, 1])              # centre of its top face
uv, depth_of_top = project(K_cam, T_world_cam, top_red[None, :3])
print(f"red cube, centre of the top face: world {top_red[:3].round(3)} -> pixel {uv[0].round(1)}, depth {depth_of_top[0]:.3f} m")
print("colour of the image at that pixel (r, g, b):", rgb[int(uv[0, 1]), int(uv[0, 0])])
"""))

CELLS.append(md(r"""
**What to notice.** The circles sit on the cube's corners in both views, including the corners of the bottom
face that the cube itself hides: projection is pure geometry and knows nothing about what blocks what. In the
overhead view each corner appears twice, a few pixels apart: once for the top face and once for the bottom
face, which is 4 cm further from the camera. Perspective pulls the further corners towards the centre of the
image (up and to the left of this cube), and that is the side on which a thin sliver of the cube's dark flank
shows. The pixel under the
projected centre of the top face is red, and its depth is the camera's height minus the cube's:
$1.3 - 0.04 = 1.26$ m.

Notice also what `project` returned without being asked to: **the depth of each point**. An ordinary camera
computes it implicitly and then throws it away.
"""))

CELLS += quiz_cells("13.1",
    "A camera with known K and known pose looks at a table whose plane is also known. It sees a coin lying on the "
    "table at pixel (u, v). There is one image and no depth sensor. Can the coin's 3-D position be found?",
    ["Yes: intersect the pixel's ray with the known plane of the table, which supplies the missing depth",
     "No: a single image never fixes depth, whatever else is known about the scene",
     "Only if the camera looks straight down, because only then is depth the same for the whole table",
     "Only up to scale: the ray gives the direction, and the coin's real diameter is needed for the distance"], "A",
    "A pixel fixes a ray (Exercise 13.1), and a ray meets a plane in exactly one point: one extra piece of knowledge "
    "about the scene replaces the lost depth. This is how many industrial tabletop systems work with a plain "
    "camera. 'A single image never fixes depth' is true only when nothing else is known. The camera does not "
    "need to look straight down: for a tilted camera the depth varies over the table, and the intersection still "
    "exists. The coin's diameter would be another route to the same answer (known size gives distance), but it is "
    "not needed here.")

# ------------------------------------------------------------------------------------------------------ 13.3
CELLS.append(md(r"""
## 13.3 Depth undoes the projection

A **depth camera** keeps the number that an ordinary camera throws away. For every pixel it reports $z$, in
metres. Real ones measure it with a projected infrared pattern, with two lenses (13.7) or by timing light
pulses; a simulator simply reads it from the renderer. An image with colour *and* depth is called **RGB-D**.

`render_depth` gives the overhead camera's depth image.
"""))

CELLS.append(code(r"""
from r101.viz import render_depth

depth = render_depth(model, data, camera="overhead", width=WIDTH, height=HEIGHT)  # (H, W) float32, metres
fig, ax = plt.subplots(figsize=(6.2, 3.9))
shown = ax.imshow(depth, cmap="viridis_r", vmin=1.25, vmax=1.30); ax.grid(False)
fig.colorbar(shown, ax=ax, label="depth (m)")
finish(ax, "The overhead camera's depth image", "u", "v")
plt.show()

print(f"depth at the centre of the image (on the green cube): {depth[HEIGHT // 2, WIDTH // 2]:.3f} m")
print(f"depth of the table at the centre-left of the image:   {depth[HEIGHT // 2, 5]:.3f} m")
print(f"depth of the table in the corner of the image:        {depth[0, 0]:.3f} m")
to_corner = depth[0, 0] * np.linalg.norm([(0.5 - K_cam[0, 2]) / K_cam[0, 0], (0.5 - K_cam[1, 2]) / K_cam[1, 1], 1.0])
print(f"distance from the lens to that corner, along the ray:  {to_corner:.3f} m")
"""))

CELLS.append(md(r"""
**What to notice.** The cubes are 4 cm nearer than the table. The two zones are faint ghosts: they are flat
discs a millimetre thick, obvious to the colour camera and almost invisible to depth. The table reads 1.300 m
at the left edge of the image *and* in its corner, although that corner of the table is 12 cm further from
the lens along its ray (the last line).

**Depth is $z$, the distance along the viewing axis, not the distance along the ray.** Every point of a plane
facing the camera has the same depth. (A laser scanner, like the one in Part 12, reports the other quantity,
range along the ray. Mixing the two up bends flat walls into bowls.) With depth defined this way, undoing the
projection is one line of algebra per coordinate:

$$u = f\,\frac{x}{z} + c_x \;\;\Longrightarrow\;\; x = \frac{(u - c_x)\,z}{f}, \qquad\qquad y = \frac{(v - c_y)\,z}{f}.$$

A pixel and its depth give a point $(x, y, z)$ in the camera frame; this is called **back-projection**. One
more step, $p_w = T_{wc}\,p_c$, and the point is in the robot's world. Try that for a single pixel before
looking at the package's version for a whole image.
"""))

CELLS += exercise_cells("13.2",
    r"""
### Exercise 13.2 · One pixel, into the world

Implement `pixel_to_world(K, T_world_cam, uv, z)`. It receives the intrinsics, the camera's pose in the world
(computer-vision convention), one pixel `uv = (u, v)` and the depth `z` that the depth image holds at that pixel,
and returns the 3-D point in the **world** frame, as an array of three numbers.

Two steps: back-project into the camera frame, then change frame. Write the transform you need by its
subscripts first. `transform_points` is available.
""",
    r"""
def pixel_to_world(K, T_world_cam, uv, z):
    # YOUR CODE HERE
    raise NotImplementedError
""",
    r"""
def _tests(fn):
    K = np.array([[100.0, 0, 50], [0, 100.0, 40], [0, 0, 1]])
    # A camera 2 m above the point (1, 0, 0), looking straight down, turned so that
    #   image right (camera x) = world +y,   image down (camera y) = world +x,   forward (camera z) = world -z.
    T = make_T(rotz(np.pi / 2) @ rotx(np.pi), [1.0, 0.0, 2.0])
    # so that a camera-frame point (xc, yc, zc) is the world point (1 + yc, xc, 2 - zc).

    got = fn(K, T, np.array([50.0, 40.0]), 2.0)
    assert got is not None, "return the world point"
    got = np.asarray(got, dtype=float)
    assert got.shape == (3,), f"return three numbers (shape (3,)), got shape {got.shape}"
    assert not np.allclose(got, [0, 0, 2]), "that is the point in the camera frame; apply T_world_cam to it"
    assert not np.allclose(got, T[:3, :3] @ [0, 0, 2.0]), (
        "the point was rotated into the world's axes but not shifted: add the camera's position (apply the whole "
        "4x4 transform, for instance with transform_points)")
    assert not np.allclose(got, transform_points(inv_T(T), [0, 0, 2.0])[0]), (
        "that used the inverse transform. T_world_cam maps camera coordinates to world coordinates: p_world = T_world_cam p_cam")
    assert np.allclose(got, [1, 0, 0]), (
        f"the principal point at depth 2 is the spot straight below the camera, (1, 0, 0); got {got.round(3) + 0.0}")

    # Pixel (150, 40): 100 columns right of the principal point, f = 100, depth 2  ->  camera (2, 0, 2)  ->  world (1, 2, 0).
    uv = np.array([150.0, 40.0])
    got = np.asarray(fn(K, T, uv, 2.0), dtype=float)
    cam = np.array([2.0, 0.0, 2.0])
    along_ray = 2.0 * cam / np.linalg.norm(cam)                      # the mistake: a point 2 m along the ray
    assert not np.allclose(got, transform_points(T, along_ray)[0]), (
        "depth is the distance along the viewing axis (the z coordinate), not the distance along the ray: "
        "the point is (x/z, y/z, 1) times z, with no normalisation")
    assert not np.allclose(got, cam), "that is the point in the camera frame; apply T_world_cam to it"
    assert not np.allclose(got, transform_points(inv_T(T), cam)[0]), (
        "that used the inverse transform. T_world_cam maps camera coordinates to world coordinates: p_world = T_world_cam p_cam")
    assert np.allclose(got, [1, 2, 0]), f"pixel (150, 40) at depth 2: expected (1, 2, 0), got {got.round(3)}"

    # Pixel (50, 140): 100 rows below the principal point  ->  camera (0, 2, 2)  ->  world (3, 0, 0).
    got = np.asarray(fn(K, T, np.array([50.0, 140.0]), 2.0), dtype=float)
    assert np.allclose(got, [3, 0, 0]), f"pixel (50, 140) at depth 2: expected (3, 0, 0), got {got.round(3)}"

    # A second camera, at the same place but looking straight up and turned a quarter turn: its rotation matrix is
    # not symmetric, so a transposed rotation shows.  Camera (xc, yc, zc) is the world point (1 - yc, xc, 2 + zc).
    # Pixel (150, 90) at depth 1: camera (1, 0.5, 1)  ->  world (0.5, 1, 3).
    T_up, cam = make_T(rotz(np.pi / 2), [1.0, 0.0, 2.0]), np.array([1.0, 0.5, 1.0])
    got = np.asarray(fn(K, T_up, np.array([150.0, 90.0]), 1.0), dtype=float)
    assert not np.allclose(got, T_up[:3, :3].T @ cam + T_up[:3, 3]), (
        "the rotation was applied transposed (R.T @ p + t). T_world_cam turns camera coordinates into world "
        "coordinates with R itself: p_world = R p_cam + t")
    assert np.allclose(got, [0.5, 1, 3]), f"second camera, pixel (150, 90) at depth 1: expected (0.5, 1, 3), got {got.round(3) + 0.0}"

    # Pixel (100, 90) at depth 0.5: camera (0.25, 0.25, 0.5)  ->  world (1.25, 0.25, 1.5).
    got = np.asarray(fn(K, T, np.array([100.0, 90.0]), 0.5), dtype=float)
    assert np.allclose(got, [1.25, 0.25, 1.5]), f"pixel (100, 90) at depth 0.5: expected (1.25, 0.25, 1.5), got {got.round(3)}"
""",
    r"""
def pixel_to_world(K, T_world_cam, uv, z):
    x = (uv[0] - K[0, 2]) * z / K[0, 0]                  # invert u = fx x / z + cx
    y = (uv[1] - K[1, 2]) * z / K[1, 1]                  # invert v = fy y / z + cy
    p_cam = np.array([x, y, z])                          # the point in the camera frame
    return transform_points(T_world_cam, p_cam)[0]       # p_world = T_world_cam p_cam
""", "pixel_to_world")

CELLS.append(md(r"""
The package does the same for every pixel of a depth image at once. `backproject` skips pixels with no
measurement (a real sensor leaves holes; the simulator returns infinity where nothing is in view) and uses each
pixel's *centre*, the half pixel of 13.1.
"""))

CELLS.append(src("perception", "backproject", "depth_to_world"))

CELLS.append(code(r"""
points_cam, pixels = backproject(K_cam, depth)                # camera frame; pixels[i] = (column, row) of point i
points = transform_points(T_world_cam, points_cam)            # world frame: these two lines are depth_to_world
colours = rgb[pixels[:, 1], pixels[:, 0]] / 255               # the colour image, sampled at the same pixels
print(f"{len(points)} points, one per pixel of the {WIDTH} x {HEIGHT} depth image")
print("same as depth_to_world:", np.allclose(points, depth_to_world(K_cam, T_world_cam, depth)))
print("lowest and highest point: z =", points[:, 2].min().round(4), "and", points[:, 2].max().round(4), "m")
print("spacing of neighbouring points on the table:", (1000 * np.linalg.norm(points[1] - points[0])).round(2), "mm")

keep = (np.arange(len(points)) % 7 == 0) | (points[:, 2] > 0.005)     # draw a seventh of the table, and all of the cubes
fig = plt.figure(figsize=(7.5, 4.6))
ax = axes_3d(fig, lim=((0.25, 0.85), (-0.42, 0.42), (0.0, 0.25)), title="The depth image as a point cloud in the world frame")
ax.view_init(elev=28, azim=-150)
ax.scatter(*points[keep].T, c=colours[keep], s=2, depthshade=False)
plt.show()
"""))

CELLS.append(md(r"""
**What to notice.** The flat image has become a 3-D object, in the robot's coordinates: the table is the sheet
of points at $z = 0$ (the lowest point is at zero to within a fraction of a millimetre), and the cubes stand
4 cm above it, each carrying the colour of its pixels. Each cube is only a **shell**: a top face and a sliver
of one side. A depth camera sees surfaces, and only those that face it. Nothing is known about the hidden
faces, and the white patch beside each cube is a hole in the table: the part that the cube hides from the
camera. Every object in a depth image casts such a shadow.

The cloud is still only points. Nothing in it says "table" or "cube". The next two sections put that structure
back, with geometry alone.
"""))

# ------------------------------------------------------------------------------------------------------ 13.4
CELLS.append(md(r"""
## 13.4 Finding the table

Almost every point of the cloud belongs to the table, and the table is a plane. A plane is the set of points
$p$ with

$$n \cdot p + d = 0, \qquad \lVert n \rVert = 1,$$

where $n$ is the unit normal, and for any other point $n \cdot p + d$ is its signed distance from the plane
(its height above the table, if $n$ points up). Find $n$ and $d$, and "what is on the table" becomes "which
points are more than a few millimetres above the plane".

The fit you would reach for first is least squares: the plane that minimises the sum of squared distances to
*all* points. But the cloud is not all table. The points of the cubes are not noise around the plane; they are
a different object, and least squares has no way to know. It lets them pull the plane towards themselves.

**RANSAC** (random sample consensus) turns the fit round. Instead of fitting to all the points and hoping the
wrong ones average out, it

1. picks the *smallest* set of points that defines the model, at random: for a plane, three points;
2. counts how many of all the points lie within a threshold of that plane (the **inliers**, the consensus);
3. repeats, and keeps the candidate with the most inliers;
4. finally refits by least squares to the inliers of the winner only.

A sample that includes a point of a cube gives a tilted plane with few inliers, and loses. A sample of three
table points gives the table, and wins. The outliers never get a vote.
"""))

CELLS.append(src("perception", "ransac_plane"))

CELLS.append(code(r"""
threshold = 0.004                                             # 4 mm: a point this close to the plane counts as table
with Timer("RANSAC on every point"):
    normal, d, on_table = ransac_plane(points, 100, threshold, np.random.default_rng(0))
print(f"plane: normal = {normal.round(3) + 0.0} (tilted {np.rad2deg(np.arccos(normal[2])):.3f}° from vertical), d = {1000 * d:.3f} mm")
print(f"inliers: {on_table.sum()} of {len(points)} points ({100 * on_table.mean():.1f}%)")

left = rgb.copy()
left[pixels[on_table, 1], pixels[on_table, 0]] = 255          # paint the table's pixels white
fig, ax = plt.subplots(figsize=(5.6, 3.9))
ax.imshow(left); ax.grid(False)
finish(ax, "What is left when the plane's inliers are removed", "u", "v")
plt.show()
"""))

CELLS.append(md(r"""
**What to notice.** The normal is $(0, 0, 1)$ to within a hundredth of a degree and $d$ is zero to a hundredth
of a millimetre: RANSAC has found
the plane $z = 0$ without being told that the table is horizontal or where it is. About 99% of the points are
inliers, and what remains in the image is the three cubes and nothing else. The two zones are gone too: a disc
1 mm thick is within the 4 mm threshold, so to this pipeline it *is* table.

How many random samples are enough? If a fraction $w$ of the points are inliers, three random points are all
inliers with probability $w^3$, and the chance that $N$ samples in a row all fail is $(1 - w^3)^N$. Solve for
the $N$ that gives a 99.9% chance of at least one clean sample:
"""))

CELLS.append(code(r"""
for w in [0.99, 0.7, 0.5, 0.2]:
    N = np.log(1 - 0.999) / np.log(1 - w ** 3)
    print(f"inlier fraction {w:4.2f}:  a sample of 3 is clean with probability {w ** 3:5.3f}  ->  {int(np.ceil(N)):4d} samples for 99.9%")
"""))

CELLS.append(md(r"""
Even with half the cloud belonging to something else, 52 samples are enough; the 100 used above are generous
for this scene. The cost is elsewhere: every candidate is scored against *every* point. The standard remedy is
to thin the cloud first. `voxel_downsample` divides space into small cubes (voxels) and keeps one point per
occupied voxel, the mean of the points inside it.
"""))

CELLS.append(src("perception", "voxel_downsample"))

CELLS.append(code(r"""
with Timer("thinning the cloud"):
    thin = voxel_downsample(points, 0.01)                     # one point per occupied 1 cm cube
with Timer("RANSAC on the thinned cloud"):
    normal_thin, d_thin, _ = ransac_plane(thin, 100, threshold, np.random.default_rng(0))
print(f"{len(points)} points -> {len(thin)} points")
print(f"plane from the thinned cloud: normal = {normal_thin.round(3) + 0.0}, d = {1000 * d_thin:.3f} mm")
print(f"angle between the two normals: {np.rad2deg(np.arccos(min(1.0, normal @ normal_thin))):.4f}°")
"""))

CELLS.append(md(r"""
The same plane from about one point in fifty, and the fit itself now takes almost no time. The thinning is not
free. Compare the printed timings: the thinning takes about as long as the fit on all the points did (on some
machines longer), so for this single plane fit little or nothing is gained. It pays when several later steps
reuse the thinned cloud. Its other merit is an even density: a depth camera puts more points on each
square centimetre of a near surface than of a far one, and one point per voxel takes that bias out of every
vote that follows. Where only the vote matters, a random subset of the points is cheaper still, and the
complete pipeline in 13.5 does that.

### Why not just least squares?

Now the comparison promised above. `fit_plane` below is the least-squares plane through *all* the points it is
given (it is the refinement step at the end of `ransac_plane`, without the selection before it). Try it on two
clouds: the overhead cloud, where the only things that are not table are three small cubes, and the cloud of
the `front` camera in a second copy of the scene with the arm in its home pose, where the arm is in view.
"""))

CELLS.append(code(r"""
def fit_plane(points):
    '''Least-squares plane through all the points: unit normal n (pointing up) and offset d, with n · p + d = 0.'''
    centroid = points.mean(axis=0)
    n = np.linalg.svd(points - centroid, full_matrices=False)[2][-1]      # the direction of least spread
    n = n if n[2] >= 0 else -n
    return n, -n @ centroid

def height_at(n, d, x, y):
    '''z of the plane n · p + d = 0 above the point (x, y) of the table.'''
    return -(n[0] * x + n[1] * y + d) / n[2]

model_home, data_home = make_tabletop()                       # the same scene, default cube poses, arm at PANDA_HOME
depth_front = render_depth(model_home, data_home, camera="front", width=WIDTH // 2, height=HEIGHT // 2)
K_front_small = camera_intrinsics(np.deg2rad(model_home.cam_fovy[model_home.camera("front").id]), WIDTH // 2, HEIGHT // 2)
points_front = depth_to_world(K_front_small, camera_pose(model_home, data_home, "front"), depth_front)

fits = {}
print(f"{'':21s}   points that     height of the fitted plane under the green cube (mm)")
print(f"{'':21s}   are not table   least squares   RANSAC")
for name, cloud in [("overhead, cubes only", points), ("front, arm in view", points_front)]:
    not_table = (cloud[:, 2] > threshold).mean()              # judged with the true table, z = 0, for this comparison only
    n_ls, d_ls = fit_plane(cloud)
    n_rs, d_rs, _ = ransac_plane(voxel_downsample(cloud, 0.01), 100, threshold, np.random.default_rng(0))
    fits[name] = (n_ls, d_ls, n_rs, d_rs)
    print(f"{name:21s} {100 * not_table:14.1f}% {1000 * height_at(n_ls, d_ls, 0.55, 0.0):15.2f}"
          f" {1000 * height_at(n_rs, d_rs, 0.55, 0.0):8.2f}")
"""))

CELLS.append(code(r"""
n_ls, d_ls, n_rs, d_rs = fits["front, arm in view"]
strip = points_front[(np.abs(points_front[:, 1]) < 0.03) & (points_front[:, 0] > 0.3) & (points_front[:, 0] < 0.8)]
xs = np.array([0.3, 0.8])
fig, ax = plt.subplots(figsize=(8.5, 3.2))
ax.plot(xs, 1000 * height_at(n_rs, d_rs, xs, 0.0), color=PALETTE[2], lw=5, alpha=0.45, label="RANSAC plane")
ax.plot(xs, 1000 * height_at(n_ls, d_ls, xs, 0.0), color=PALETTE[7], label="least-squares plane")
ax.plot(strip[:, 0], 1000 * strip[:, 2], ".", color=INK, ms=5, label="points of the front camera's cloud with |y| < 3 cm")
ax.set_ylim(-8, 68)
finish(ax, "A slice through the green cube, seen from the side (heights magnified)", "world x (m)", "world z (mm)", legend=False)
ax.legend(loc="upper left", ncol=3)
plt.show()
"""))

CELLS.append(md(r"""
**What to notice**

* In the overhead cloud less than 1% of the points are cubes, and least squares is wrong by less than half a
  millimetre. Honesty first: *in this scene a plain least-squares fit would have worked.* A table with three
  small cubes on it is nearly all table. The size of the error can be predicted: the least-squares plane
  passes through the centroid of the points, so outliers lift it by about their fraction times their height,
  here $0.009 \times 40$ mm $\approx 0.4$ mm.
* In the front camera's cloud the arm and the cubes are only about 3% of the points, but the arm's points are
  tens of centimetres above the table, and squared distances make far points count for much more than their
  number. The same estimate, a fraction of 0.03 times a typical height of half a metre, gives a centimetre or
  two, and the fit tilts as well. The least-squares plane floats about 2 cm above the table: in the slice it passes through the middle of the
  4 cm cube. A threshold above that plane would cut every cube in half. RANSAC, on the same points, is still
  at zero.
* The difference is what an outlier costs. In least squares each point pulls with a force that grows with its
  distance. In RANSAC a point is either within the threshold or it is not, and a point far away counts for
  nothing. That is the idea to keep: **when part of the data belongs to a different model, bound what a single
  point can contribute.** You met the same problem in 12.4, where one wrong loop closure bent a
  whole map.
"""))

CELLS += quiz_cells("13.2",
    "A depth camera looks down at a warehouse floor. A large crate with a flat top, 50 cm high, covers 30% of the "
    "points. One plane is fitted with RANSAC (samples of 3 points, a 2 cm threshold, 100 iterations). What comes back?",
    ["The floor: its plane collects the most inliers, since 70% of the points lie within 2 cm of that plane",
     "A plane between the floor and the top of the crate, pulled 30% of the way up by the crate's points",
     "Nothing reliable: with 30% outliers most samples of 3 points hold an outlier, so RANSAC breaks down",
     "The top of the crate: it is nearer the camera, so its points are denser and are sampled more often"], "A",
    "The floor holds 70% of the points, so its plane has the largest consensus; the top of the crate is also a "
    "plane, but with 30%. A plane 'pulled part of the way up' is what least squares returns: in RANSAC a point "
    "outside the threshold contributes nothing. It is true that most samples contain an outlier (a sample is clean "
    "with probability 0.7 cubed, about 0.34), but RANSAC needs only one clean sample, and 100 tries make that "
    "certain. Nearer surfaces do get more pixels per square metre, but here the crate still covers only 30% of the "
    "points, which is what counts. (If the crate covered 60% of them, RANSAC would return the crate's top: it "
    "finds the largest plane, not 'the floor'.)")

# ------------------------------------------------------------------------------------------------------ 13.5
CELLS.append(md(r"""
## 13.5 Finding the objects

Remove the table and what is left are the points that stand above it. They still form one unstructured array.
Two more steps turn them into objects with poses.

**Clustering.** Objects on a table are separated by gaps. So group the points by distance: two points belong
to the same object if they are closer than some radius, or if a chain of such neighbours joins them.
`euclidean_clusters` grows each group outwards from a seed point until nothing more is within reach. (It sorts
the points into voxels first, so that finding a point's neighbours means looking in 27 voxels and not at every
other point.) Groups with fewer than `min_points` points are dropped as specks.

**A pose per cluster.** Seen from above, a box shows its top face: a rectangle of points at one height.
`box_pose_from_points` takes the highest points of the cluster as the top face, tries every yaw from 0° to 89°,
and keeps the one whose bounding rectangle is smallest; that rectangle's centre and yaw, and the height of the
top face, are the pose. It returns the pose of the **top face**, $T_{w\,\text{top}}$: the part of the object the
camera actually saw, and the part a gripper coming from above approaches.
"""))

CELLS.append(src("perception", "euclidean_clusters", "box_pose_from_points"))

CELLS.append(code(r"""
height = points @ normal + d                                  # signed distance of every point from the table
above = points[height > threshold]                            # what stands on the table
clusters = euclidean_clusters(above, 0.015, 50)               # neighbours within 1.5 cm; at least 50 points
print(f"{len(above)} points above the table, in {len(clusters)} clusters of sizes {[len(c) for c in clusters]}")

def colour_name(pixel):
    '''Which cube colour an (r, g, b) pixel is nearest to.'''
    return min(CUBE_RGBA, key=lambda name: np.linalg.norm(np.array(CUBE_RGBA[name][:3]) - pixel / 255))

def quarter_turn_difference(a, b):
    '''Difference of two yaw angles for a square, which looks the same after any quarter turn: in (-45°, 45°].'''
    return (a - b + np.pi / 4) % (np.pi / 2) - np.pi / 4

found = {}
for members in clusters:
    T_world_top = box_pose_from_points(above[members])        # pose of the top face
    uv, _ = project(K_cam, T_world_cam, T_world_top[:3, 3][None]) # where is that in the image?
    column, row = np.floor(uv[0]).astype(int)
    found[colour_name(rgb[row, column])] = T_world_top        # the image names the cluster

def xyz(p):
    return "(" + ", ".join(f"{v + 0.0:7.4f}" for v in np.round(p, 4)) + ")"

print("\ncube    estimated top face (m)        true top face (m)             error     yaw: estimated, true, error")
for name, T_world_top in sorted(found.items()):
    T_true = cube_pose(model, data, name)                     # the simulator's ground truth: the cube's centre
    top_true = (T_true @ [0, 0, CUBE_SIZE / 2, 1])[:3]
    yaw, yaw_true = np.arctan2(T_world_top[1, 0], T_world_top[0, 0]), np.arctan2(T_true[1, 0], T_true[0, 0])
    print(f"{name:6s}  {xyz(T_world_top[:3, 3])}   {xyz(top_true)}   {1000 * np.linalg.norm(T_world_top[:3, 3] - top_true):5.2f} mm"
          f"   {np.rad2deg(yaw):5.1f}°  {np.rad2deg(yaw_true):5.1f}°  {abs(np.rad2deg(quarter_turn_difference(yaw, yaw_true))):4.1f}°")
"""))

CELLS.append(code(r"""
fig, ax = plt.subplots(figsize=(6.4, 4.4))
ax.imshow(rgb); ax.grid(False)
for name, T_world_top in found.items():
    axes_world = transform_points(T_world_top, 0.035 * np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]]))   # origin, x tip, y tip
    uv, _ = project(K_cam, T_world_cam, axes_world)
    for tip, colour in [(uv[1], XYZ[0]), (uv[2], XYZ[1])]:
        ax.annotate("", xy=tip, xytext=uv[0], arrowprops=dict(arrowstyle="->", color="white", lw=3.5))
        ax.annotate("", xy=tip, xytext=uv[0], arrowprops=dict(arrowstyle="->", color=colour, lw=1.8))
    ax.text(uv[0, 0], uv[0, 1] - 28, name, ha="center", color=INK, fontweight="bold")
ax.set(xlim=(130, 520), ylim=(380, 130))
finish(ax, "Estimated top-face frames, projected back into the image (x red, y green)", "u", "v")
plt.show()
"""))

CELLS.append(md(r"""
**What to notice**

* Three clusters, each named by the colour of the image under it, and each top face located to a few hundredths
  of a millimetre. The chain from a depth image to object poses is complete, and it used nothing but the
  pinhole formula, one rigid transform and two pieces of counting.
* The estimated $z$ is 0.04 m: the *top* of a cube. The cube's centre of mass is half its height lower, and the
  height needs no model of the cube: it is the distance from the top face down to the plane found in 13.4.
* The blue cube's yaw comes out as 75° where the simulator says −15°. Both are right. A square looks the same
  after a quarter turn, so its yaw is only defined up to multiples of 90°, and the last column, which compares
  the angles with that in mind, shows no error. (For a gripper it makes no difference either.) Symmetry of this
  kind is a recurring nuisance in pose estimation: a learned estimator trained to regress "the" yaw of a square
  would be punished for a correct answer.
* The projected frames show the image and the world agreeing with each other: the red x axis of each frame
  points along one edge of its cube. Remember from 13.2 that the world's $x$ is *up* in this image.

### How good is this, really?

An error of a hundredth of a millimetre should make you suspicious, and it should: the simulator's depth is
exact. A real depth camera at this distance is noisy by a millimetre or more per pixel. To see what that does,
first collect the whole chain into one function, then feed it depth images with noise added.

The noise model is the simplest one: **Gaussian noise of standard deviation $\sigma$, added independently to
every depth pixel.** (A real sensor is less kind: its noise grows with $z^2$, see 13.7, and neighbouring
pixels err together.) Each level is tried on four noisy images, which gives twelve cube poses; the horizontal
error and the error in height are reported separately, because they behave differently.
"""))

CELLS.append(code(r"""
def detect_cubes(depth, rgb, K, T_world_cam, rng, threshold=0.004):
    '''The whole chain: {colour name: 4x4 pose of the top face in the world} from one RGB-D image.'''
    points = depth_to_world(K, T_world_cam, depth)                                    # pixels -> world (13.3)
    sample = points[rng.choice(len(points), 20000, replace=False)]                    # enough points for the vote
    normal, d, _ = ransac_plane(sample, 100, threshold, rng)                          # the table (13.4)
    above = points[points @ normal + d > threshold]                                   # what stands on it
    found = {}
    for members in euclidean_clusters(above, 0.015, 50):                              # one cluster per object
        T_world_top = box_pose_from_points(above[members])
        uv, _ = project(K, T_world_cam, T_world_top[:3, 3][None])
        column, row = np.floor(uv[0]).astype(int)
        found[colour_name(rgb[row, column])] = T_world_top
    return found

def cube_errors(found):
    '''Per cube: (horizontal error in mm, height error in mm with its sign, yaw error in degrees) against the truth.'''
    errors = []
    for name, T_world_top in found.items():
        T_true = cube_pose(model, data, name)
        top_true = (T_true @ [0, 0, CUBE_SIZE / 2, 1])[:3]
        yaw, yaw_true = np.arctan2(T_world_top[1, 0], T_world_top[0, 0]), np.arctan2(T_true[1, 0], T_true[0, 0])
        errors.append((1000 * np.linalg.norm(T_world_top[:2, 3] - top_true[:2]), 1000 * (T_world_top[2, 3] - top_true[2]),
                       abs(np.rad2deg(quarter_turn_difference(yaw, yaw_true)))))
    return errors

rng = np.random.default_rng(1)
print("noise   cubes found      horizontal error (mm)   height error (mm)                  yaw error (°)")
print(" (mm)   in each image    median      worst       average   in sigma   too high   median   worst")
for sigma in [0.0005, 0.001, 0.002]:                          # standard deviation of the depth noise, metres
    errors, n_found = [], []
    for trial in range(4):                                    # four noisy images per level: 12 cube poses
        noisy = depth + rng.normal(0, sigma, depth.shape).astype(np.float32)
        found_noisy = detect_cubes(noisy, rgb, K_cam, T_world_cam, rng, threshold=max(0.004, 3 * sigma))
        errors += cube_errors(found_noisy); n_found.append(len(found_noisy))
    horizontal, height_error, yaw_error = np.array(errors).T
    too_high = f"{(height_error > 0).sum()} of {len(height_error)}"
    print(f"{1000 * sigma:5.1f}   {str(n_found):15s} {np.median(horizontal):7.2f} {horizontal.max():10.2f}"
          f" {height_error.mean():+13.2f} {height_error.mean() / (1000 * sigma):+10.1f} {too_high:>10s}"
          f" {np.median(yaw_error):8.1f} {yaw_error.max():7.1f}")
"""))

CELLS.append(md(r"""
**What to notice.** The plane fit and the clustering survive every level: three cubes are found in every image.
The poses do not survive as well, and their height and their outline fail in different ways.

* **Height: a bias.** On average the top face reads too *high*: by a fraction of a millimetre at the lowest
  noise level, by about 1.7 σ at one millimetre, and by more than two σ at two millimetres (the height columns).
  The "too high" column says how many of the twelve poses read high: all twelve, at every level of this run, so
  this is not scatter. (The claim is about the average, not about every single pose.) `box_pose_from_points`
  takes "the points within 2 mm of the highest one" and averages their heights. With noise, those are the
  points whose noise happened to push them up: the mean of the upper tail of the noise, which lies above the
  true surface.
* **Outline: usually fine, occasionally far off.** The horizontal position and the yaw come from the smallest
  rectangle around those same points. At one millimetre of noise the *median* horizontal error is still a
  fraction of a millimetre and the median yaw error is zero, but the worst of the twelve poses is a centimetre
  off, with a yaw wrong by 25° (for a square, 45° is as wrong as a yaw can be). Now and then only a few points
  fall within 2 mm of the highest one, and a rectangle around a few points has no reason to line up with the
  cube. At two millimetres that is no longer the exception: the median errors are several millimetres and
  several degrees.



It is the lesson of 13.4 again, one level up: *an estimator built on an extreme value is fragile.* Real
systems fit the top face robustly (RANSAC once more, on each cluster), average several depth frames, or align a
model of the object to all of its points with the ICP of Part 12. The geometry of this Part stays the same; the
estimators around it get more careful.
"""))

# ------------------------------------------------------------------------------------------------------ 13.6
CELLS.append(md(r"""
## 13.6 Closing the loop: reach for what you saw

Everything is now in place for something the course has not done before. In every earlier Part, a target was a
number typed into a cell. Now the target comes out of an image.

The plan, in the notation of Part 2. Perception gives $T_{w\,\text{top}}$, the pose of the red cube's top face
in the world. The hand should come from above, with its fingers on either side of the cube. Describe that pose
*relative to the top face*: turned upside down (a half turn about $x$, so that the hand's $z$ axis, which points
out of the palm, points down at the cube) and at some height $h$ along the top face's $z$ axis,

$$T_{\text{top}\,\text{hand}} = \begin{pmatrix} R_x(\pi) & (0, 0, h)^\top \\ 0 & 1\end{pmatrix}, \qquad
T_{w\,\text{hand}} = T_{w\,\text{top}}\;T_{\text{top}\,\text{hand}} .$$

The subscripts chain as they must, and the estimated yaw rides along inside $T_{w\,\text{top}}$: the fingers
come down parallel to the cube's faces, not across its corners. Two such poses are needed: one hovering 10 cm
above the cube, and one with the hand point 12 mm *below* the top face, so that the fingertips (which reach
9 mm beyond the hand point) are level with the middle of the cube. Inverse kinematics (`ik_dls`, Part 4) turns each pose into joint angles.
"""))

CELLS.append(code(r"""
detected = detect_cubes(depth, rgb, K_cam, T_world_cam, np.random.default_rng(0))  # perception: one RGB-D image in, poses out
T_world_red_top = detected["red"]
print("perception says the red cube's top face is at", T_world_red_top[:3, 3].round(4))

def hand_pose_above(T_world_top, h):
    '''Hand pose for a grasp from above: palm down, fingers parallel to the faces, hand point h above the top face.'''
    T_top_hand = make_T(rotx(np.pi), [0.0, 0.0, h])
    return T_world_top @ T_top_hand                                            # world <- top face <- hand

arm_chain = panda_chain(model)
q_hover, info_hover = ik_dls(arm_chain, hand_pose_above(T_world_red_top, 0.10), PANDA_ASIDE, q_posture=PANDA_HOME)
q_grasp, info_grasp = ik_dls(arm_chain, hand_pose_above(T_world_red_top, -0.012), q_hover, q_posture=PANDA_HOME)
for name, info in [("hover", info_hover), ("grasp", info_grasp)]:
    print(f"IK for the {name} pose: converged = {info['converged']} after {info['iters']} iterations, pose error {info['error']:.1e}")
"""))

CELLS.append(md(r"""
Now move. The Panda in this scene has a position servo on every joint (the PD control of Part 6, inside
MuJoCo), so moving the arm means sliding the servo targets smoothly from one set of joint angles to the next.
`move` does that along a smooth ramp, adds the gravity torque that the servo would otherwise sag under, and
records the `front` camera's view.
"""))

CELLS.append(code(r"""
import copy

kp = model.actuator_gainprm[:7, 0].copy()                      # stiffness of the seven joint servos
REACH_FRAME_STEPS = scaled(25, 100)                            # steps between recorded frames (fewer in fast mode)
tcp = model.site("tcp").id                                     # the hand point, between the fingertips
# The arm moves in a copy of the scene: `data` keeps the cubes where the camera saw them, for the cells above that
# check against their true poses. (Copying an MjData copies the whole simulation, so re-running this cell starts
# the reach again from there.)
reach_data, clip = copy.copy(data), []

def move(q_from, q_to, seconds, gripper_open=True):
    '''Slide the joint targets from q_from to q_to over `seconds`, stepping the simulator; record 20 frames a second.'''
    steps = int(seconds / model.opt.timestep)
    for k in range(steps):
        s = (k + 1) / steps
        s = 3 * s ** 2 - 2 * s ** 3                            # smooth start and stop
        reach_data.ctrl[:7] = q_from + s * (q_to - q_from) + reach_data.qfrc_bias[:7] / kp  # target, gravity compensated
        reach_data.ctrl[7] = 255 if gripper_open else 0
        mujoco.mj_step(model, reach_data)
        if k % REACH_FRAME_STEPS == 0:                         # 25 steps of 2 ms: 20 frames a second
            clip.append(render(model, reach_data, camera="front", width=WIDTH, height=HEIGHT)[170:410, 140:460])  # the work area

z_before = cube_pose(model, reach_data, "red")[2, 3]
move(PANDA_ASIDE, q_hover, 1.6)                                # swing over the cube
move(q_hover, q_grasp, 0.9)                                    # descend
true_centre = cube_pose(model, reach_data, "red")[:3, 3]
print("hand point after the descent:", reach_data.site_xpos[tcp].round(4), f"  (its target height was {1000 * (T_world_red_top[2, 3] - 0.012):.0f} mm)")
print("true centre of the red cube: ", true_centre.round(4))
print(f"horizontal distance between them: {1000 * np.linalg.norm(reach_data.site_xpos[tcp][:2] - true_centre[:2]):.1f} mm")
after_descent, clip_descent = copy.copy(reach_data), list(clip)   # a snapshot of the simulation and of the frames so far
"""))

CELLS.append(code(r"""
# Start again from the moment the fingers reached the cube, so that re-running this cell repeats the same grasp.
reach_data, clip = copy.copy(after_descent), list(clip_descent)
move(q_grasp, q_grasp, 0.5, gripper_open=False)                # close the fingers
move(q_grasp, q_hover, 1.0, gripper_open=False)                # lift
move(q_hover, q_hover, 0.4, gripper_open=False)                # hold
print(f"the red cube has been lifted by {100 * (cube_pose(model, reach_data, 'red')[2, 3] - z_before):.1f} cm")
show_video(clip, fps=20, width=480)
"""))

CELLS.append(md(r"""
**What to notice.** The hand comes down over the red cube with its fingers on either side, closes, and lifts
it. The hand point ends within a millimetre or so of the cube's true centre horizontally (the remainder is
the servo's tracking error, not perception's), and the cube rises about 11 cm with the hand. Vertically the
hand is less exact: when the descent ends it is still about 6 mm above its target height. The joint servos
lag behind a moving target, as every proportional controller of Part 6 did, and `move` does not wait for them
to settle. The fingers are long enough for that not to matter here.

Trace what happened, because **this is the whole loop of Part 1, run with real parts for the first time**:
*sense* (an RGB-D image), *estimate* (plane, clusters, a pose in the world frame), *plan* (two hand poses and
the joint angles for them), *control* (joint servos tracking a ramp), *act*. At no point was the arm told where
the cube was.

Keep this plan in mind (hover, descend, close, lift), because you will meet it again. The scripted expert that
generates the demonstrations in notebook 4 follows hand-written waypoints of the same kind, turned into joint
commands by the same inverse kinematics of Part 4 (`ik_dls`), and carries on to a zone (carry, lower, open). It
differs from the pipeline here in two respects. It reads the cubes' true positions from the simulator instead of
estimating them from a camera image: it uses no camera and no perception (and no motion planner either). And it
reads them again at every control step, instead of once before it moves. The policies trained on its
demonstrations see only their inputs: in notebook 4 the simulator still hands them the true state, as a short
list of numbers, and in Part 19 a camera image takes its place (with a sentence and the hand's own state), from
which the network has to work out where the cubes are.

One thing the reach above did not do is look again. The camera took one picture, and the arm then moved with
its eyes shut ("look, then move"). And look at what the overhead camera sees now:
"""))

CELLS.append(code(r"""
fig, ax = plt.subplots(figsize=(5.6, 3.9))
ax.imshow(render(model, reach_data, camera="overhead", width=WIDTH, height=HEIGHT)); ax.grid(False)
finish(ax, "The overhead camera's view with the arm at work", "u", "v")
plt.show()
"""))

CELLS.append(md(r"""
The arm hides the very thing it is working on. A fixed camera is blocked by the robot exactly when the view
matters most, which is one reason real robots also carry a camera on the wrist, as in Part 2's example.

### What a small calibration error costs

The reach was only as good as $T_{wc}$. Suppose the camera was mounted with a tilt of one degree that the
calibration file does not know about. The depth image is the same, since the camera is where it is; but the
software back-projects with the wrong pose. Simulate that by handing the pipeline a `T_world_cam` that is off by
a small rotation about the camera's $x$ axis.
"""))

CELLS.append(code(r"""
true_top = detected["red"][:3, 3]
for tilt_deg in [0.5, 1.0, 2.0]:
    T_believed = T_world_cam @ make_T(rotx(np.deg2rad(tilt_deg)), np.zeros(3))      # what the calibration file says
    shifted = detect_cubes(depth, rgb, K_cam, T_believed, np.random.default_rng(0))["red"][:3, 3]
    print(f"camera pose wrong by {tilt_deg:.1f}°:  red cube placed {1000 * np.linalg.norm(shifted - true_top):5.1f} mm away"
          f"   (depth x tan(angle) = {1000 * 1.26 * np.tan(np.deg2rad(tilt_deg)):.1f} mm)")
print(f"\nfor scale: the open gripper leaves {1000 * (0.08 - CUBE_SIZE) / 2:.0f} mm of clearance on each side of a cube")
"""))

CELLS.append(md(r"""
**What to notice.** The whole scene shifts sideways by the distance to the camera times the tangent of the
angle: the lever arm of Part 2's closing cell, 1.26 m long. One degree moves the cube by 22 mm, which is more
than the 20 mm of clearance the gripper has: the fingers would come down on top of the cube. Nothing inside the
pipeline can notice, because the plane is still flat, the clusters are still three, and every cube moves
together. The plane fit does carry a hint (its normal tilts by the same angle away from vertical), and real
systems use such hints, but the honest fix is calibration: measure $T_{wc}$ by showing the camera something
whose position the robot already knows, such as its own gripper.
"""))

CELLS += quiz_cells("13.3",
    "A camera hangs 2 m above a workbench, looking straight down. Its true position is 5 mm to the side of the "
    "position in the calibration file; its orientation and its depth readings are exact. How far from the truth "
    "does the pipeline place an object on the bench, and how does that change with the object's distance from "
    "the camera?",
    ["About 5 mm, whatever the distance: a sideways shift moves every back-projected point by the same vector",
     "More, the further the object: the 5 mm offset is multiplied by the distance, as a tilt's error is",
     "Less, the further the object: perspective divides the shift by the distance, so far points barely move",
     "Nothing: the depth is exact, and RANSAC finds the bench again, so positions measured from it are right"], "A",
    "Back-projection computes p_w = T_wc p_c. With the right orientation and exact depth, p_c is right, and a wrong "
    "camera position adds the same 5 mm to every point, near or far: the whole cloud, bench and objects, slides "
    "sideways by the error. A tilt is different: it swings every ray about the lens, so a point at distance z moves "
    "by z tan(angle), the 22 mm per degree of the cell above. That error grows with the distance, which is why "
    "angles are the delicate part of a calibration. What shrinks with the distance is the shift in the image: a "
    "camera moved sideways by b sees a point at depth z move by f b / z pixels (13.7 builds on this), but the "
    "back-projected point is still off by the full 5 mm. And RANSAC does find the bench again, and heights above it "
    "come out right, but a plane says nothing about where along it the objects are.", shuffle=5)

# ------------------------------------------------------------------------------------------------------ 13.7
CELLS.append(md(r"""
## 13.7 Without a depth sensor: two views

A depth camera is not the only way to get back the lost coordinate. One pixel gives a ray (Exercise 13.1). A
second camera, somewhere else, sees the same point along a *different* ray, and two rays from two known places
meet in one point. This is **triangulation**, the way surveyors measure, and the way your two eyes do.

In algebra: each view gives two equations, $u = f x/z + c_x$ and $v = f y/z + c_y$, where $(x, y, z)$ is the
unknown world point moved into that camera's frame. Multiply through by $z$ and each equation is *linear* in the
world point. Two views give four linear equations for three unknowns, and `triangulate` solves them in the
least-squares sense with an SVD.
"""))

CELLS.append(src("perception", "triangulate"))

CELLS.append(md(r"""
To try it, take the picture from 13.2 again and then a second one after sliding the overhead camera sideways:
the distance between the two positions is the **baseline**. (A camera that moves and a pair of cameras are the
same thing to this geometry.) No depth image is used. The red cube's top face is found in each picture by
its colour, and the centre of those pixels stands in for "the same point, seen twice".
"""))

CELLS.append(code(r"""
def red_centre(image):
    '''Centre (u, v) of the bright red pixels: the lit top face of the red cube.'''
    r, g, b = (image[..., i].astype(int) for i in range(3))
    rows, columns = np.nonzero((r > 200) & (g < 90) & (b < 90))
    return np.array([columns.mean() + 0.5, rows.mean() + 0.5])        # + 0.5: pixel centres

model_two, data_two = make_tabletop(arm_q=PANDA_ASIDE)                # a fresh copy of the scene (the first one's arm is busy)
set_cube_pose(model_two, data_two, "red", (0.52, -0.17), yaw=np.deg2rad(25))
set_cube_pose(model_two, data_two, "blue", (0.42, 0.16), yaw=np.deg2rad(-15))
cam = model_two.camera("overhead").id
home = model_two.cam_pos[cam].copy()
red_top_true = (cube_pose(model_two, data_two, "red") @ [0, 0, CUBE_SIZE / 2, 1])[:3]

T_1 = camera_pose(model_two, data_two, "overhead")
uv_1 = red_centre(render(model_two, data_two, camera="overhead", width=WIDTH, height=HEIGHT))
print("red cube, true centre of the top face:", red_top_true.round(4), "\n")
print("baseline   the cube moved in the image   triangulated (m)            error in x, y, z (mm)")
for baseline in [0.02, 0.05, 0.10, 0.20, 0.40]:
    model_two.cam_pos[cam] = home + [0.0, -baseline, 0.0]             # slide the camera along the world's -y
    mujoco.mj_forward(model_two, data_two)
    T_2 = camera_pose(model_two, data_two, "overhead")
    uv_2 = red_centre(render(model_two, data_two, camera="overhead", width=WIDTH, height=HEIGHT))
    p = triangulate(K_cam, T_1, T_2, uv_1, uv_2)
    error = (1000 * (p - red_top_true)).round(1) + 0.0                # + 0.0: no "-0.0"
    print(f"{100 * baseline:5.0f} cm {uv_2[0] - uv_1[0]:19.1f} pixels       ({p[0]:.4f}, {p[1]:.4f}, {p[2]:.4f})"
          f"   {error[0]:5.1f} {error[1]:5.1f} {error[2]:5.1f}")
model_two.cam_pos[cam] = home; mujoco.mj_forward(model_two, data_two)  # put the camera back
"""))

CELLS.append(md(r"""
**What to notice.** Two colour images and no depth sensor give the cube's position to a fraction of a
millimetre, once the baseline is 5 cm or more. (That is far better than a single pixel, 1.4 mm on the cube,
would suggest: the centre of several hundred pixels of a face is known to a few hundredths of a pixel.) The horizontal error is small for every baseline. The error in
$z$, the depth, is the one that depends on it: more than two millimetres for the shortest baseline, a tenth of
that for the others.

The reason is in the second column. When the camera slides sideways by a baseline $b$, a point at depth $z$
shifts in the image the other way (hence the minus signs) by the **disparity**

$$\delta = \frac{f\,b}{z} \qquad\Longrightarrow\qquad z = \frac{f\,b}{\delta}, \qquad
\Delta z \approx \frac{z^2}{f\,b}\,\Delta\delta .$$

Depth is read off a shift in pixels. If the shift itself is uncertain by a fraction of a pixel, the depth is
uncertain by that fraction times $z^2/(f b)$: **the error grows with the square of the distance and shrinks with
the baseline.** The next cell checks this law with many noisy trials: the true pixel positions with half a
pixel of random error added to each.
"""))

CELLS.append(code(r"""
rng = np.random.default_rng(0)
baselines = np.array([0.02, 0.05, 0.1, 0.2, 0.4, 0.8])
z, f_pixels, pixel_noise = T_1[2, 3] - red_top_true[2], K_cam[0, 0], 0.5
depth_rms = []
for b in baselines:
    T_2 = T_1.copy(); T_2[1, 3] -= b                                 # the second camera, b to the side
    uv_a, _ = project(K_cam, T_1, red_top_true[None]); uv_b, _ = project(K_cam, T_2, red_top_true[None])
    errors = [triangulate(K_cam, T_1, T_2, uv_a[0] + rng.normal(0, pixel_noise, 2), uv_b[0] + rng.normal(0, pixel_noise, 2)) - red_top_true
              for _ in range(300)]
    depth_rms.append(1000 * np.sqrt(np.mean(np.square(errors)[:, 2])))
predicted = 1000 * z ** 2 / (f_pixels * baselines) * np.sqrt(2) * pixel_noise     # two noisy pixels: sqrt(2) x 0.5 in the disparity

fig, ax = plt.subplots(figsize=(7, 3.4))
ax.loglog(100 * baselines, predicted, color=MUTED, label=r"$z^2 / (f\,b)$ × disparity noise")
ax.loglog(100 * baselines, depth_rms, "o", color=PALETTE[0], label="triangulation, 300 noisy trials each")
ax.set_xticks(100 * baselines, [f"{100 * b:g}" for b in baselines]); ax.set_yticks([2, 5, 10, 20, 50], ["2", "5", "10", "20", "50"])
ax.minorticks_off()
finish(ax, "Depth error of two-view triangulation, 1.26 m from the cameras", "baseline (cm)", "depth error, r.m.s. (mm)")
plt.show()
print("baseline (cm):          ", (100 * baselines).round(0))
print("measured depth error (mm):", np.round(depth_rms, 1))
print("predicted (mm):           ", predicted.round(1))
"""))

CELLS.append(md(r"""
**What to notice.** The measured points lie on the predicted line: double the baseline, halve the depth error.
With a 2 cm baseline, half a pixel of noise costs about 6 cm of depth at this distance, more than a cube; with
40 cm it costs about 3 mm. (The rendered pair above did some twenty times better at 2 cm only because its
"pixel" was the centre of a whole face, with an error of hundredths of a pixel and not half a pixel. A single
matched corner or texture patch is good to a fraction of a pixel at best.) This is why stereo cameras for long range are wide, why your own depth
perception (a 6.5 cm baseline) fades beyond a few metres, and why the common "active stereo" depth cameras,
which are a stereo pair with a short baseline and a pattern projector, get noisier with the *square* of the
distance.

What this cell skipped is the hard part of stereo: **correspondence**, deciding which pixel in the second image
shows the same point as a pixel in the first. A cube of a unique colour made that trivial. In general it is a
matching problem, and matching is exactly what learned features are good at, which leads to the last section.
"""))

# ------------------------------------------------------------------------------------------------------ 13.8
CELLS.append(md(r"""
## 13.8 What learned perception adds

The pipeline of this Part worked because the scene was kind: a flat table, objects that are boxes, colours that
name them, a sensor without noise. Its geometry is exact and will stay in use; its *recognition* is brittle. A
transparent glass has no depth, a pile of objects has no gaps to cluster on, and "the mug with the chipped
handle" is not a colour. Learned models have taken over those parts. A map of where, as of 2026 (as in 12.8,
each year is that of the peer-reviewed publication, which for some is a year after the preprint):

* **Pretrained visual features.** Self-supervised and language-supervised image encoders (the DINO family, with
  DINOv2 in 2024; CLIP in 2021 and SigLIP in 2023) give per-patch features that already separate objects and
  parts and that match across viewpoints. Robot policies and perception modules start from them instead of
  from pixels.
* **Open-vocabulary detection and segmentation.** Detectors that take the class as text (OWL-ViT, 2022;
  Grounding DINO, 2024) and promptable segmenters (Segment Anything, 2023; SAM 2 for video, 2025) replace
  "cluster the points above the plane" with "give me the mask of *the red mug*". The mask then selects pixels,
  and their depth is back-projected exactly as in 13.3.
* **Object pose from a model or a few pictures.** Estimators such as FoundationPose (2024) return the full
  6-D pose of an object never seen in training, given its CAD model or a few reference images, and track it
  through occlusion. That is `box_pose_from_points` for any shape.
* **Depth from one image.** Monocular depth networks (MiDaS, 2020; Depth Anything, 2024) estimate dense depth
  from a single RGB image, from learned priors about how the world looks. What a single image leaves open in
  13.1 is still open, so the scale of such depth has to be learned or anchored; the newer "metric" versions
  are typically 5% to 20% off on scenes they have not seen, which at one metre is centimetres, not
  millimetres.
* **Learned stereo and 3-D reconstruction.** Networks solve the correspondence problem of 13.7 (RAFT-Stereo,
  2021; FoundationStereo, 2025), and models such as DUSt3R (2024) and VGGT (2025) output point clouds *and*
  camera poses directly from a handful of uncalibrated images.

And then there is the option of not having a perception module at all. **A vision-language-action model (RT-2,
2023; OpenVLA, 2024; π0, 2025) maps camera images and an instruction straight to motor commands**, with no
explicit point cloud, plane or pose in between. Whatever such a policy needs to know about where things are, it
has to learn from data and keep in its activations. Notebook 4 builds the policy machinery on low-dimensional
state, and Part 19 (notebook 5) builds a small model of this kind that takes camera images. The trade is the one you know from the rest of machine learning: an explicit pipeline is
inspectable and exact where its assumptions hold (you could measure every stage of this one against the
truth), and fails abruptly where they do not; an end-to-end policy degrades more gracefully and is much harder
to check. Current systems often mix the two, and whichever they choose, the cameras they look through are still
described by a $K$ and a $T_{wc}$.
"""))

# ------------------------------------------------------------------------------------------------------ real robot
CELLS.append(md(r"""
## On a real robot

> **Intrinsics are measured, not computed.** `camera_intrinsics` works for a simulated lens. A real lens has
> a principal point a few pixels off-centre, slightly different $f_x$ and $f_y$, and **distortion**: straight
> lines bow, more so towards the edges and with wide-angle lenses. All of it is estimated together by showing the
> camera a checkerboard of known size from many angles (OpenCV's `calibrateCamera`); images are then
> "undistorted" so that the pinhole model holds.
>
> **Extrinsics are the fragile part.** Finding $T_{wc}$ is called *hand-eye calibration*: the robot moves a
> marker that it holds (or moves the camera, if the camera is on the wrist) through many known poses, and the
> transform is solved from what the camera saw. 13.6 showed the stakes: a degree is centimetres. Cameras get
> bumped; good systems re-check their calibration routinely.
>
> **Depth sensors have characters.** Structured-light and stereo depth is noisy in proportion to $z^2$ (13.7),
> has holes at shiny, dark, transparent and thin things and in the shadow next to every edge, and smears depth
> across object boundaries ("flying pixels"). Time-of-flight sensors suffer from multi-path reflections in
> corners. Every pipeline starts by filtering: drop invalid pixels, crop to the workspace, remove isolated
> points.
>
> **Time is a coordinate too.** An image describes the world when it was *taken*, typically 30 to 100 ms before
> the controller uses it. For a moving camera or a moving object, the transform must be the one from that
> instant. Transform trees (Part 2) are stamped with time for this reason.
>
> **Libraries.** OpenCV (calibration, projection, `solvePnP`, stereo), Open3D and PCL (point clouds: voxel
> filters, RANSAC planes, clustering, ICP: every function of this Part has a tuned equivalent), and ROS's
> `image_geometry` and `tf2` for the bookkeeping.
"""))

# ------------------------------------------------------------------------------------------------------ takeaways
CELLS.append(md(r"""
## Takeaways

* A camera is a **projection**: $u = f\,x/z + c_x$, $v = f\,y/z + c_y$. The division by $z$ is perspective, and
  it is where depth is lost: **a pixel is a ray, not a point.**
* A camera is described by its **intrinsics** $K$ (the lens: focal length in pixels, principal point) and its
  **extrinsics** $T_{wc}$ (where it is). Check both, and the axis convention (computer vision: $x$ right,
  $y$ down, $z$ forward), by projecting known points onto an image.
* **Depth** is $z$ along the viewing axis. With it, back-projection inverts the camera, and $p_w = T_{wc}\,p_c$
  puts every pixel into the robot's frame: a **point cloud**.
* **RANSAC** fits a model to the part of the data that agrees with it and gives the rest no vote. Use it
  whenever some of the data belongs to something else.
* Plane, clusters, a pose per cluster: a few dozen lines took a depth image to the pose of a cube, to within
  a millimetre of the simulator's truth, and the arm picked the cube up. That chain was only as accurate as
  its calibration: an error of one degree in the camera's pose was two centimetres on the table.
* Without a depth sensor, **two views** recover depth by triangulation, with an error that grows as
  $z^2/(f\,b)$.

| Step | Function | What it needs to be told |
|---|---|---|
| point → pixel | `project` | $K$, $T_{wc}$ |
| pixel + depth → point | `backproject`, `depth_to_world` | $K$, $T_{wc}$ |
| the table | `ransac_plane` | a distance threshold |
| the objects | `euclidean_clusters` | a gap size, a minimum size |
| a pose | `box_pose_from_points` | that the object is a box seen from above |
| depth from two views | `triangulate` | both poses, and which pixels correspond |

**This closes notebook 3, and with it the classical half of the course.** You can now model a robot
(Parts 2 to 5), control it (6 to 9), plan for it (10), estimate its state and its map (11 and 12) and perceive
its surroundings (13): every box of the loop from Part 1 has an explicit, inspectable algorithm in it, and each
of those algorithms needed someone to write down a model first.

**Next: notebook 4, learning to act, starting with Part 14, RL for robots.** There the models are no longer
written down. A policy is trained in many simulated robots at once, and later policies copy a scripted
expert. Throughout notebook 4 they act on a low-dimensional state; later in the course (Part 19) policies take
camera images directly. The loop stays; what fills its boxes changes.
"""))
