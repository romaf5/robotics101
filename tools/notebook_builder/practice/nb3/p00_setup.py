"""Practice notebook 3 · setup: what the notebook is, how its tasks, hints and solutions work, and the imports."""
from common import setup_cells, code

PART = None

CELLS = setup_cells("Robotics 101 · Practice 3 · Planning and estimation", r"""
**Coding tasks for Parts 10 to 13**, the companion of `03_planning_and_estimation.ipynb`. Each task asks for one
function, and the cell under it tests that function. There are no quizzes and no videos here, only code to
write, and more of it than the main notebook's exercises, and harder.

| Part | Tasks | What they practise |
|---|---|---|
| 10. Motion planning | P10.1 to P10.6 | C-space of a round robot, cost-to-go maps, a broken RRT, narrow passages, lazy PRM, informed sampling |
| 11. State estimation | P11.1 to P11.6 | readings that share an error, a Jacobian for an offset sensor, a broken Kalman filter, data association, a broken particle filter, an unscented Kalman filter |
| 12. SLAM | P12.1 to P12.6 | the sparsity of H, closed-form edge Jacobians, a broken ICP, chi-squared as a check, robust costs, point-to-line ICP |
| 13. Perception | P13.1 to P13.6 | depth and range, a camera's height from the floor, a broken back-projection, surface normals, a robust box pose, a camera pose from points |
| Mini-projects | M1.1 to M2.2 | a robot that localises among look-alike beacons and drives to a goal; a grasp chosen from a depth image |

### How the tasks work

* **Difficulty.** ★ warm-up (one idea, a few lines), ★★ standard (an algorithm of the Part, from scratch), ★★★
  hard (a variant the Part did not show, a derivation to check numerically, a failure to diagnose), ★★★★ a
  mini-project that combines the Parts. Within each Part the tasks go from ★ to ★★★.
* **Kind.** *implement* (write it from scratch), *debug* (a broken function with a realistic bug: find it and
  fix it), *extend* (a method of the Part generalised), *derive and verify* (work a formula out on paper, then
  let the tests check it against a simulation or finite differences), *measure* (an experiment whose answer is
  a number).
* **Each task is three cells and a help line.** The statement says what the function receives and returns, in
  which units and frames. The starter raises `NotImplementedError` until you replace its body. The check cell
  holds the tests, in plain sight: run it after every attempt; it prints `PASS`, or what is wrong, often naming
  the mistake. A debug task's starter holds the broken code behind a first line that you delete.
* **Help, when you ask for it.** Under each check cell, a commented line `# hint('P10.3')`: uncomment it and run
  the cell for the first hint, run it again for the next one. There are two or three per task, from a nudge to
  nearly the recipe; `hint('P10.3', 2)` shows hint 2 again. `solution('P10.3')` prints a reference solution with
  its key line explained. Hints and solutions are stored encoded, so nothing gives itself away by accident.
  Being stuck for ten minutes is part of the exercise; being stuck for an hour is what the hints are for.
* **Every Part stands alone.** Run the four setup cells below, then any Part: each starts with a reminder of
  what its main section taught and a cell of imports and helpers. The functions of the course package (`r101`)
  are fair to use as tools wherever a task is not about them, and the statement says which ones are available (a
  few tests switch off the one function that would do the task for you).

To see every task solved, build the solutions variant: `python tools/notebook_builder/assemble.py 3 --practice
--solutions` writes `03_planning_and_estimation_practice.solutions.ipynb` beside this notebook (git ignores it) and
leaves this one, your working copy, as it is.
""")

CELLS.append(code(r"""
from r101.geometry import *          # Part 2: rotations and transforms, and wrap_angle from Part 1
from r101.kinematics import *        # Parts 3 and 4: fk_planar, numeric_jacobian, ik_dls, ...
print("ready: r101.geometry and r101.kinematics imported")
"""))

CELLS.append(code(r"""
# A synthetic depth camera, for Part 13 and the mini-projects: a floor and boxes, ray-cast for any camera.
from r101.geometry import make_T, rotx, rotz
from r101.perception import camera_intrinsics, backproject

LEVEL = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])    # camera axes in the world: forward = +x

def camera_looking(position, yaw, pitch, roll=0.0):
    '''T_world_cam (computer-vision axes) of a camera at `position` that looks horizontally along the world
    direction `yaw` (rad, about z), then pitched down by `pitch` (about its own x axis) and rolled by `roll` (about
    its own optical axis): R = Rz(yaw) LEVEL Rx(-pitch) Rz(roll).'''
    return make_T(rotz(yaw) @ LEVEL @ rotx(-pitch) @ rotz(roll), position)

def render_depth_boxes(K, T_world_cam, width, height, boxes=(), floor_z=0.0):
    '''Depth image (height, width), metres along the viewing axis, np.inf where nothing is hit: the plane
    z = floor_z and boxes standing on it, each (cx, cy, yaw, lx, ly, lz): centre of its base, yaw about z, full
    sizes.'''
    rays, _ = backproject(K, np.ones((height, width)))            # every pixel's ray, at depth 1, row by row
    d, o = rays @ T_world_cam[:3, :3].T, T_world_cam[:3, 3]        # a ray's camera z is 1: its parameter is the depth
    with np.errstate(divide="ignore", invalid="ignore"):
        depth = (floor_z - o[2]) / d[:, 2]
    depth = np.where(depth > 0, depth, np.inf)
    for cx, cy, yaw, lx, ly, lz in boxes:                           # slabs: where a ray enters and leaves each box
        to_box = rotz(yaw).T
        ob, db = to_box @ (o - np.array([cx, cy, floor_z])), d @ to_box.T
        lo, hi = np.array([-lx / 2, -ly / 2, 0.0]), np.array([lx / 2, ly / 2, lz])
        with np.errstate(divide="ignore", invalid="ignore"):
            t1, t2 = (lo - ob) / db, (hi - ob) / db
        near, far = np.nanmax(np.minimum(t1, t2), axis=1), np.nanmin(np.maximum(t1, t2), axis=1)
        depth = np.where((near <= far) & (near > 0) & (near < depth), near, depth)
    return depth.reshape(height, width)

K_CAM = camera_intrinsics(np.deg2rad(30), 640, 480)                 # the overhead camera of Part 13
T_OVERHEAD = make_T(np.array([[0.0, -1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, -1.0]]), [0.55, 0.0, 1.3])
print("ready: camera_looking, render_depth_boxes, K_CAM, T_OVERHEAD")
"""))
