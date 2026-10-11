# Notebook 3 (Planning and Estimation) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** `03_planning_and_estimation.ipynb` (Parts 10–13: motion planning, state estimation, SLAM, perception) with its four narrated videos.

**Architecture:** Four new `r101` modules hold the reusable code: `planning.py` (configuration-space grids, A*, PRM, RRT, RRT-Connect, RRT*, smoothing, time parametrisation), `estimation.py` (histogram, Kalman, extended Kalman and particle filters), `slam.py` (SE(2) pose graphs, Gauss–Newton, 2-D ICP, a small EKF-SLAM) and `perception.py` (pinhole camera, depth back-projection, plane fitting, clustering, pose from points). Two environments are introduced: a unicycle robot in a 2-D world with landmarks, and the first version of the Panda tabletop scene with cubes and cameras, which notebooks 4 and 5 reuse. `r101.viz` gains depth rendering.

**Tech Stack:** as in the notebook 1 plan.

**Spec:** `docs/superpowers/specs/2026-10-11-robotics101-design.md`

**Depends on:** the notebook 1 plan, Tasks 1–7. Part 10 also uses `r101.control` from the notebook 2 plan (Task 2) to execute a planned path.

## Global Constraints

- Everything in the notebook 1 plan's Global Constraints applies unchanged.
- SI units, radians. Planar poses are `[x, y, theta]` with `theta` counter-clockwise from the x axis; unicycle inputs are `[v, omega]`.
- **Configuration-space convention for the two-link arm:** both angles in `[-pi, pi)`; grids index `occupied[i, j]` with `q1 = -pi + 2*pi*i/n`, `q2 = -pi + 2*pi*j/n`. Sampling planners treat the space as a box (no wrap-around); A* on the grid supports `wrap=True`.
- **Obstacles** in the plane are circles, stored as an array of rows `[cx, cy, r]`.
- **Camera convention:** all camera transforms returned by `r101.perception` use the computer-vision frame (x right, y down, z forward into the scene). MuJoCo's own camera frame (x right, y up, looking along −z) is converted in exactly one place, `camera_pose`.
- **Tabletop convention:** the table surface is the plane z = 0 of the world frame, the Panda's base is at the origin, cubes are 0.04 m on a side, named by colour (`"red"`, `"green"`, `"blue"`), cameras are named `"overhead"` and `"front"`.
- Covariances are kept symmetric (`P = (P + Pᵀ)/2` after each update); angle innovations and angle means are wrapped with `r101.geometry.wrap_angle` (added by the notebook 2 plan, Task 1; if it is not yet merged, this plan's first task to need it adds the identical function).
- Functions shown through `src(...)` follow the pasted-source rule, and each module has the pasted-source test.
- Default "Run All" of the notebook takes at most about 5 minutes on a laptop CPU; with `R101_FAST=1` under 1 minute.
- Part authors read `.superpowers/sdd/2026-10-11-foundation-and-notebook-1/task-7-report.md`, section "Notes for the next Part authors", and the Part 2 section and scene files.

## Review Focus

1. **A planning query with no answer** (start or goal in collision, or the goal walled off). Expected: every planner returns `None` for the path with `info["reason"]` saying which, within its iteration budget; no exception, no endless loop. Tests in Task 2.
2. **Headings near ±π** in the filters. Expected: innovations and the particle mean are wrapped, so a robot facing `pi - 0.05` with a measurement implying `-pi + 0.05` is corrected by 0.1 rad, not by 6.18. Tests in Task 3.
3. **Particle depletion** (a measurement so unlikely under every particle that the weights carry no information). Expected: the weights are left unchanged and the function reports it; no NaN. Test in Task 3.
4. **Invalid depth pixels** (background beyond the far plane, zeros). Expected: back-projection drops them; plane fitting on fewer than three valid points raises `ValueError` naming the problem. Tests in Task 5.
5. **An under-constrained pose graph** (a node with no edge, or no fixed pose). Expected: `optimize_pose_graph` raises `ValueError` naming the node or the missing gauge, never a `LinAlgError` or a silently wrong map. Test in Task 4.

---

### Task 1: Depth rendering and the tabletop scene

**Files:**
- Create: `r101/envs/__init__.py` (exactly `"""Simulated environments used across the notebooks."""`), `r101/envs/tabletop.py`, `tests/test_tabletop.py`
- Modify: `r101/viz.py` (add `render_depth`; this infrastructure task is the one permitted to edit the shared file), `tests/test_viz.py`

**Interfaces:**
- Consumes: `r101.robots.load_panda` internals (the `MjSpec` route with the `tcp` site), `r101.viz.render`.
- Produces (`r101.viz`): `render_depth(model, data, camera=None, width=480, height=360) -> np.ndarray` (H, W) float32, metric distance along the camera's viewing axis in metres; pixels with nothing in view hold `np.inf`. It reuses the renderer cache (a depth renderer is cached under its own key).
- Produces (`r101.envs.tabletop`): `CUBE_SIZE = 0.04`; `CUBE_RGBA: dict[str, tuple]` for `"red"`, `"green"`, `"blue"`; `ZONE_RGBA: dict[str, tuple]` for `"yellow"`, `"purple"`; `PANDA_ASIDE: (7,)` = `PANDA_HOME` with the first joint at `-pi/2`, which swings the arm out of the overhead camera's view (at home the hand hangs over the work area and hides it); `make_tabletop(cubes=(("red", (0.5, -0.15)), ("green", (0.55, 0.0)), ("blue", (0.45, 0.15))), zones=(("yellow", (0.65, -0.2)), ("purple", (0.65, 0.2))), arm_q=PANDA_HOME) -> (model, data)`: the Panda at `arm_q` with the `tcp` site, one free-jointed cube body per entry named `cube_<colour>` resting on z = 0, one flat visual-only disc per zone named `zone_<colour>` (radius 0.06), cameras `overhead` (at (0.55, 0, 1.3) looking straight down, `fovy` 30 degrees, image "up" along world +x, so the view covers about x from 0.2 to 0.9 and y within ±0.46 and excludes the robot's base) and `front` (oblique, from the +x side looking back at the arm, the whole work area and the arm in view), and a light; `cube_pose(model, data, colour) -> (4,4)`; `set_cube_pose(model, data, colour, xy, yaw=0.0) -> None` (also zeroes that cube's velocity and calls `mj_forward`); `zone_position(model, colour) -> (3,)`.

- [ ] **Step 1: Write the failing tests**

`tests/test_viz.py` (append):
```python
def test_render_depth_measures_distance_to_a_plane_and_marks_empty_pixels():
    import mujoco
    xml = '''<mujoco><worldbody><light pos="0 0 3"/>
      <geom type="box" size="0.2 0.2 0.01" pos="0 0 0"/>
      <camera name="top" pos="0 0 1.5" xyaxes="1 0 0 0 1 0" fovy="45"/></worldbody></mujoco>'''
    m = mujoco.MjModel.from_xml_string(xml); d = mujoco.MjData(m); mujoco.mj_forward(m, d)
    depth = viz.render_depth(m, d, camera="top", width=160, height=120)
    assert depth.shape == (120, 160) and depth.dtype == np.float32
    assert depth[60, 80] == pytest.approx(1.5 - 0.01, abs=2e-3)            # the box's top face under the camera
    assert np.isinf(depth[0, 0])                                           # nothing in the corner
```
`tests/test_tabletop.py`:
```python
import mujoco, numpy as np, pytest
from r101 import viz
from r101.envs.tabletop import CUBE_SIZE, PANDA_ASIDE, cube_pose, make_tabletop, set_cube_pose, zone_position
from r101.robots import PANDA_HOME

def test_scene_contents_and_resting_cubes():
    model, data = make_tabletop()
    for name in ("cube_red", "cube_green", "cube_blue"):
        assert model.body(name).id > 0
    for cam in ("overhead", "front"):
        assert model.camera(cam).id >= 0
    assert model.site("tcp").id >= 0 and np.allclose(data.qpos[:7], PANDA_HOME)
    z0 = cube_pose(model, data, "red")[2, 3]
    for _ in range(500):
        mujoco.mj_step(model, data)
    T = cube_pose(model, data, "red")
    assert T[2, 3] == pytest.approx(CUBE_SIZE / 2, abs=2e-3) and abs(T[2, 3] - z0) < 2e-3      # resting on z = 0, not sinking or bouncing
    assert np.allclose(T[:2, 3], [0.5, -0.15], atol=2e-3)

def test_set_cube_pose_and_zone_position():
    model, data = make_tabletop()
    set_cube_pose(model, data, "green", (0.4, 0.1), yaw=0.5)
    T = cube_pose(model, data, "green")
    assert np.allclose(T[:2, 3], [0.4, 0.1]) and np.arctan2(T[1, 0], T[0, 0]) == pytest.approx(0.5)
    assert np.allclose(zone_position(model, "yellow")[:2], [0.65, -0.2])

def test_overhead_camera_sees_every_cube_and_the_table_at_the_right_depth():
    model, data = make_tabletop(arm_q=PANDA_ASIDE)
    rgb = viz.render(model, data, camera="overhead", width=320, height=240)
    depth = viz.render_depth(model, data, camera="overhead", width=320, height=240)
    cam_height = data.cam_xpos[model.camera("overhead").id][2]
    finite = depth[np.isfinite(depth)]
    assert np.median(finite) == pytest.approx(cam_height, abs=0.01)                             # mostly table
    assert finite.min() == pytest.approx(cam_height - CUBE_SIZE, abs=0.005)                      # the cube tops are the nearest thing: no arm in view
    r, g, b = (rgb[..., i].astype(int) for i in range(3))
    assert ((r > 150) & (g < 90) & (b < 90)).sum() > 20 and ((g > 150) & (r < 90) & (b < 90)).sum() > 20 and ((b > 150) & (r < 90) & (g < 90)).sum() > 20

def test_zones_do_not_collide_and_custom_layouts_work():
    model, data = make_tabletop(cubes=(("red", (0.65, -0.2)),), zones=(("yellow", (0.65, -0.2)),))
    for _ in range(300):
        mujoco.mj_step(model, data)
    assert cube_pose(model, data, "red")[2, 3] == pytest.approx(CUBE_SIZE / 2, abs=2e-3)        # sits on the table, through the zone marker
    with pytest.raises(ValueError, match="unknown cube colour"):
        make_tabletop(cubes=(("pink", (0.5, 0.0)),))
```

- [ ] **Step 2: Run; they fail** — `.venv/bin/python -m pytest -q tests/test_tabletop.py tests/test_viz.py` → import error and `AttributeError: render_depth`

- [ ] **Step 3: Implement.** `render_depth` enables depth rendering on a cached `mujoco.Renderer`, converts MuJoCo's values to metres along the viewing axis (check what the installed version returns: recent versions return metric depth directly), and replaces values at or beyond the far clipping distance (`model.vis.map.zfar * model.stat.extent`) with `inf`. `make_tabletop` builds its `MjSpec` the way `load_panda` does (repeat those few lines here with a comment; do not edit `r101/robots.py`, which two tasks of the notebook 2 plan are changing at the same time — torque control for the tabletop arrives with the notebook 4 plan), adds a table-sized visual plane only if the Menagerie scene's floor is not already at z = 0, and gives the cubes mass 0.05 kg and friction that lets a parallel gripper hold them (notebook 4 will grasp them). Cube colours are saturated enough for the colour-count test above.

- [ ] **Step 4: Run; they pass** — `.venv/bin/python -m pytest -q tests` (whole suite, pristine).

- [ ] **Step 5: Commit** — `git add r101/envs r101/viz.py tests/test_tabletop.py tests/test_viz.py && git commit -m "Depth rendering and the Panda tabletop scene with cubes, zones and cameras"`

---

### Task 2: `r101.planning`

**Files:**
- Create: `r101/planning.py`, `tests/test_planning.py`

**Interfaces:**
- Consumes: `r101.kinematics.fk_planar`.
- Produces, with `is_free(q) -> bool` a point collision check and `sample(rng) -> q` a sampler:
  - `arm_collides(q, lengths, obstacles, margin=0.0) -> bool` (any link segment closer than `r + margin` to an obstacle centre).
  - `cspace_grid(lengths, obstacles, n=180) -> (n, n) bool` for a two-link arm.
  - `astar(occupied, start, goal, diagonal=True, wrap=False, weight=1.0) -> (path | None, info)`: cells as `(i, j)` tuples; `weight=0` is Dijkstra, `weight=1` A* with the octile (or Manhattan when `diagonal=False`) heuristic; `info = {"expanded": list of cells in expansion order, "cost": float, "reason": str | None}`.
  - `edge_free(q_a, q_b, is_free, step=0.05) -> bool` (checks interpolated points no farther apart than `step`, endpoints included).
  - `path_length(path) -> float`.
  - `prm(sample, is_free, n_nodes, k, rng, step=0.05) -> (nodes (n,d), edges list[(i, j)])`; `prm_query(nodes, edges, start, goal, is_free, k=10, step=0.05) -> (path (m,d) | None, info)`.
  - `rrt(start, goal, sample, is_free, step_size, max_iters, rng, goal_bias=0.05, step=0.05) -> (path | None, info)` with `info = {"nodes": (n,d), "parent": (n,), "iters": int, "reason": str | None}`.
  - `rrt_connect(start, goal, sample, is_free, step_size, max_iters, rng, step=0.05) -> (path | None, info)` with `info["trees"] = (tree_a, tree_b)`, each `{"nodes", "parent"}`.
  - `rrt_star(start, goal, sample, is_free, step_size, max_iters, rng, radius, goal_bias=0.05, step=0.05) -> (path | None, info)` with `info` as for `rrt` plus `"cost": (n,)` and `"best_cost": list` (cost of the best path found so far after each iteration, `inf` before the first).
  - `shortcut(path, is_free, iters, rng, step=0.05) -> path` (never longer than its input, endpoints kept).
  - `time_parametrize(path, v_max, a_max, dt) -> (t (T,), q (T,d), qd (T,d))`: a trapezoidal speed profile along the path's arc length; starts and ends at rest; `|qd|` (Euclidean norm) never exceeds `v_max`.
  - Paths are arrays `(m, d)` from start to goal inclusive.

- [ ] **Step 1: Write the failing tests** (`tests/test_planning.py`)

```python
import numpy as np, pytest
from r101.planning import *
L = [1.0, 0.8]; OBS = np.array([[1.2, 0.9, 0.3], [-0.9, 1.2, 0.25]])     # both beyond link 1's reach: blobs in C-space, not walls
is_free = lambda q: not arm_collides(q, L, OBS)
box_sample = lambda rng: rng.uniform(-np.pi, np.pi, 2)
START, GOAL = np.array([-0.5, 0.5]), np.array([2.8, -0.8])              # the straight line between them crosses the first obstacle

def check_path(path, start=START, goal=GOAL, free=is_free):
    assert np.allclose(path[0], start) and np.allclose(path[-1], goal)
    assert all(edge_free(a, b, free) for a, b in zip(path, path[1:]))

def test_arm_collides_and_margin():
    assert arm_collides([np.arctan2(0.9, 1.2), 0.0], L, OBS) and not arm_collides([-1.0, 0.0], L, OBS)
    assert is_free(START) and is_free(GOAL) and not edge_free(START, GOAL, is_free)
    tip_near = np.array([[1.8 + 0.31, 0.0, 0.3]])                         # 0.01 beyond the straight arm's tip
    assert not arm_collides([0.0, 0.0], L, tip_near) and arm_collides([0.0, 0.0], L, tip_near, margin=0.02)

def test_cspace_grid_matches_point_checks():
    grid = cspace_grid(L, OBS, n=90); rng = np.random.default_rng(0)
    assert grid.shape == (90, 90) and 0.02 < grid.mean() < 0.6
    for i, j in rng.integers(0, 90, (50, 2)):
        assert grid[i, j] == arm_collides([-np.pi + 2 * np.pi * i / 90, -np.pi + 2 * np.pi * j / 90], L, OBS)

def test_astar_is_optimal_and_expands_fewer_cells_than_dijkstra():
    occ = np.zeros((40, 40), bool); occ[20, 5:35] = True
    p_a, i_a = astar(occ, (5, 20), (35, 20)); p_d, i_d = astar(occ, (5, 20), (35, 20), weight=0.0)
    assert p_a[0] == (5, 20) and p_a[-1] == (35, 20) and not any(occ[c] for c in p_a)
    assert i_a["cost"] == pytest.approx(i_d["cost"]) and len(i_a["expanded"]) < len(i_d["expanded"])
    assert all(max(abs(a[0] - b[0]), abs(a[1] - b[1])) == 1 for a, b in zip(p_a, p_a[1:]))

def test_astar_wraps_when_asked_and_reports_impossible_queries():
    occ = np.zeros((20, 20), bool); occ[10, :] = True                     # a full wall: only the wrap-around edge connects the halves
    path, info = astar(occ, (2, 5), (18, 5))
    assert path is None and info["reason"] == "no path"
    path, _ = astar(occ, (2, 5), (18, 5), wrap=True)
    assert path is not None and len(path) <= 6
    assert astar(occ, (10, 5), (18, 5))[1]["reason"] == "start in collision" and astar(occ, (2, 5), (10, 5))[1]["reason"] == "goal in collision"

def test_prm_finds_a_valid_path():
    rng = np.random.default_rng(0); nodes, edges = prm(box_sample, is_free, 300, 8, rng)
    assert all(is_free(q) for q in nodes) and all(edge_free(nodes[i], nodes[j], is_free) for i, j in edges[:50])
    path, _ = prm_query(nodes, edges, START, GOAL, is_free); check_path(path)

@pytest.mark.parametrize("planner", ["rrt", "rrt_connect", "rrt_star"])
def test_tree_planners_find_valid_paths(planner):
    rng = np.random.default_rng(1)
    if planner == "rrt":
        path, info = rrt(START, GOAL, box_sample, is_free, 0.3, 5000, rng)
    elif planner == "rrt_connect":
        path, info = rrt_connect(START, GOAL, box_sample, is_free, 0.3, 5000, rng)
    else:
        path, info = rrt_star(START, GOAL, box_sample, is_free, 0.3, 3000, rng, radius=0.8)
    check_path(path)

def test_rrt_star_improves_with_time_and_beats_rrt():
    p1, _ = rrt(START, GOAL, box_sample, is_free, 0.3, 5000, np.random.default_rng(2))
    p2, info = rrt_star(START, GOAL, box_sample, is_free, 0.3, 3000, np.random.default_rng(2), radius=0.8)
    best = [c for c in info["best_cost"] if np.isfinite(c)]
    assert all(b <= a + 1e-9 for a, b in zip(best, best[1:])) and best[-1] < best[0]
    assert path_length(p2) < path_length(p1)

def test_planners_report_impossible_queries_without_hanging():
    wall = lambda q: abs(q[0]) > 0.2                                       # a slab across the whole space
    a, b, bad = np.array([-1.0, 0.0]), np.array([1.0, 0.0]), np.array([0.0, 0.0])
    for plan in (lambda: rrt(a, b, box_sample, wall, 0.3, 300, np.random.default_rng(0)),
                 lambda: rrt_connect(a, b, box_sample, wall, 0.3, 300, np.random.default_rng(0)),
                 lambda: rrt_star(a, b, box_sample, wall, 0.3, 300, np.random.default_rng(0), radius=0.8)):
        path, info = plan(); assert path is None and info["reason"] == "iteration budget exhausted"
    assert rrt(bad, b, box_sample, wall, 0.3, 300, np.random.default_rng(0))[1]["reason"] == "start in collision"
    assert rrt(a, bad, box_sample, wall, 0.3, 300, np.random.default_rng(0))[1]["reason"] == "goal in collision"

def test_shortcut_never_lengthens_and_keeps_the_path_valid():
    path, _ = rrt(START, GOAL, box_sample, is_free, 0.3, 5000, np.random.default_rng(3))
    short = shortcut(path, is_free, 200, np.random.default_rng(0))
    check_path(short); assert path_length(short) < path_length(path)

def test_time_parametrize_respects_limits_and_ends_at_rest():
    path = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 2.0]])
    t, q, qd = time_parametrize(path, v_max=0.5, a_max=1.0, dt=0.01)
    speed = np.linalg.norm(qd, axis=1)
    assert np.allclose(q[0], path[0]) and np.allclose(q[-1], path[-1], atol=1e-3) and speed.max() <= 0.5 + 1e-6
    assert speed[0] == pytest.approx(0, abs=1e-6) and speed[-1] == pytest.approx(0, abs=0.02)
    assert np.abs(np.diff(speed)).max() / 0.01 <= 1.0 + 1e-6 and t[-1] == pytest.approx(3.0 / 0.5 + 0.5 / 1.0, abs=0.05)
    assert np.allclose(np.diff(t), 0.01)
```
Add the pasted-source test for `r101.planning.__all__` (after geometry and kinematics), comparing `astar` on a small grid and `rrt` with a fixed seed.

- [ ] **Step 2: Run; they fail** — `.venv/bin/python -m pytest -q tests/test_planning.py` → `No module named 'r101.planning'`

- [ ] **Step 3: Implement.** Keep each planner a single readable function (nearest neighbours by brute force with NumPy; `heapq` for A*). If a seeded tree-planner test cannot pass with the budgets written above, change only the iteration budget or seed in that test and report the measured success rate over 20 seeds; a planner that succeeds on fewer than 18 of 20 seeds within 5000 iterations on this problem has a bug.

- [ ] **Step 4: Run; they pass** — `.venv/bin/python -m pytest -q tests` (pristine; `tests/test_planning.py` under 30 seconds).

- [ ] **Step 5: Commit** — `git add r101/planning.py tests/test_planning.py && git commit -m "Planning: C-space grids, A*, PRM, RRT, RRT-Connect, RRT*, smoothing, time parametrisation"`

---

### Task 3: The unicycle world and `r101.estimation`

**Files:**
- Create: `r101/envs/__init__.py` (exactly `"""Simulated environments used across the notebooks."""`, identical to Task 1's), `r101/envs/unicycle.py`, `r101/estimation.py`, `tests/test_estimation.py`

**Interfaces:**
- Consumes: `r101.geometry.wrap_angle`.
- Produces (`r101.envs.unicycle`): `unicycle_step(x, u, dt) -> (..., 3)` batched, exact arc integration with the straight-line limit for small `omega`; `range_bearing(x, landmark) -> (..., 2)` as `[range, bearing]` with the bearing wrapped; `LANDMARKS: (6, 2)` a default layout inside a 10 m × 10 m world; `drive(x0, U (T,2), dt, motion_noise, rng) -> X (T+1, 3)` (noise standard deviations `[sigma_v, sigma_omega]` added to the inputs); `observe(x, landmarks, meas_noise, rng, max_range=np.inf) -> list[(index, z (2,))]`; `figure_eight(T, dt) -> U (T, 2)`, a test input sequence that stays inside the world.
- Produces (`r101.estimation`):
  - `histogram_predict(belief, kernel) -> belief` (circular convolution; `kernel` odd-length, sums to 1); `histogram_update(belief, likelihood) -> belief` (normalised; uniform if the product is all zero).
  - `kf_predict(mu, P, A, Q, B=None, u=None) -> (mu, P)`; `kf_update(mu, P, z, H, R) -> (mu, P, K)` (Joseph form).
  - `unicycle_jacobians(x, u, dt) -> (G (3,3), V (3,2))` (state and input Jacobians of `unicycle_step`); `range_bearing_jacobian(x, landmark) -> (2,3)`.
  - `ekf_predict(mu, P, u, dt, M) -> (mu, P)` with `M` the (2,2) input-noise covariance mapped through `V`; `ekf_update(mu, P, z, landmark, R) -> (mu, P)`.
  - `pf_predict(particles (N,3), u, dt, motion_noise, rng) -> particles`; `pf_weights(particles, weights, z, landmark, R, floor=500.0) -> (weights (N,), depleted bool)` (multiplies in the measurement likelihood in log space and normalises; when even the best particle's log-likelihood is below `-floor`, the measurement is treated as unusable: the weights are returned unchanged with `depleted=True`); `systematic_resample(particles, weights, rng) -> particles`; `effective_sample_size(weights) -> float`; `pf_estimate(particles, weights) -> (3,)` (weighted mean, circular mean for the heading).
  - `nees(error, P) -> float` with heading errors wrapped by the caller.

- [ ] **Step 1: Write the failing tests** (`tests/test_estimation.py`)

```python
import numpy as np, pytest
from r101.envs.unicycle import LANDMARKS, drive, figure_eight, observe, range_bearing, unicycle_step
from r101.estimation import *
from r101.geometry import wrap_angle
from r101.kinematics import numeric_jacobian
rng = np.random.default_rng(0)

def test_unicycle_step_arc_straight_limit_and_batching():
    assert np.allclose(unicycle_step(np.zeros(3), np.array([1.0, np.pi / 2]), 1.0), [2 / np.pi, 2 / np.pi, np.pi / 2])   # quarter circle of radius 2/pi
    assert np.allclose(unicycle_step(np.zeros(3), np.array([1.0, 0.0]), 2.0), [2.0, 0.0, 0.0])
    assert np.allclose(unicycle_step(np.zeros(3), np.array([1.0, 1e-9]), 2.0), [2.0, 0.0, 0.0], atol=1e-6)
    X, U = rng.normal(size=(4, 3)), rng.normal(size=(4, 2))
    assert np.allclose(unicycle_step(X, U, 0.1)[2], unicycle_step(X[2], U[2], 0.1))

def test_jacobians_match_finite_differences():
    x, u, lm = np.array([1.0, 2.0, 0.7]), np.array([0.8, 0.3]), np.array([4.0, 5.0])
    G, V = unicycle_jacobians(x, u, 0.1)
    assert np.allclose(G, numeric_jacobian(lambda s: unicycle_step(s, u, 0.1), x), atol=1e-6)
    assert np.allclose(V, numeric_jacobian(lambda c: unicycle_step(x, c, 0.1), u), atol=1e-6)
    assert np.allclose(range_bearing_jacobian(x, lm), numeric_jacobian(lambda s: range_bearing(s, lm), x), atol=1e-6)

def test_histogram_filter_normalises_spreads_and_sharpens():
    b = np.zeros(20); b[5] = 1.0
    b2 = histogram_predict(b, np.array([0.1, 0.8, 0.1]))
    assert b2.sum() == pytest.approx(1) and b2[5] == pytest.approx(0.8) and b2[4] == pytest.approx(0.1)
    assert histogram_predict(np.eye(20)[0], np.array([0.1, 0.8, 0.1]))[19] == pytest.approx(0.1)        # circular
    like = np.full(20, 0.1); like[6] = 0.9
    b3 = histogram_update(b2, like); assert b3.sum() == pytest.approx(1) and b3[6] > b2[6]
    assert np.allclose(histogram_update(b, np.eye(20)[9]), 1 / 20)                                      # contradiction: back to uniform

def test_kalman_filter_equals_batch_least_squares():
    A, H = np.array([[1.0, 0.1], [0.0, 1.0]]), np.array([[1.0, 0.0]])
    Q, R, P0, mu0 = np.diag([1e-4, 1e-2]), np.array([[0.04]]), np.eye(2), np.zeros(2)
    x = np.array([0.3, -0.2]); zs = []
    for _ in range(15):
        x = A @ x + rng.multivariate_normal(np.zeros(2), Q); zs.append(H @ x + rng.normal(0, 0.2, 1))
    mu, P = mu0, P0
    for z in zs:
        mu, P = kf_predict(mu, P, A, Q); mu, P, K = kf_update(mu, P, z, H, R)
    # batch: maximise the joint Gaussian over the whole trajectory x_0..x_15, read off the last state
    n, T = 2, len(zs); Hbig = np.zeros(((T + 1) * n, (T + 1) * n)); g = np.zeros((T + 1) * n)
    Hbig[:n, :n] += np.linalg.inv(P0); g[:n] += np.linalg.inv(P0) @ mu0
    Qi, Ri = np.linalg.inv(Q), np.linalg.inv(R)
    for k in range(T):
        a, b = slice(k * n, (k + 1) * n), slice((k + 1) * n, (k + 2) * n)
        Hbig[a, a] += A.T @ Qi @ A; Hbig[a, b] -= A.T @ Qi; Hbig[b, a] -= Qi @ A; Hbig[b, b] += Qi + H.T @ Ri @ H
        g[b] += H.T @ Ri @ zs[k]
    cov = np.linalg.inv(Hbig); est = cov @ g
    assert np.allclose(mu, est[-n:], atol=1e-8) and np.allclose(P, cov[-n:, -n:], atol=1e-8)
    assert np.allclose(P, P.T) and K.shape == (2, 1)

def test_ekf_tracks_the_robot_and_is_roughly_consistent():
    r = np.random.default_rng(1); dt, U = 0.1, figure_eight(400, 0.1)
    X = drive(np.array([5.0, 5.0, 0.0]), U, dt, np.array([0.05, 0.03]), r)
    mu, P = X[0] + np.array([0.3, -0.3, 0.1]), np.diag([0.2, 0.2, 0.05]); M, R = np.diag([0.05, 0.03]) ** 2, np.diag([0.1, 0.03]) ** 2
    scores = []
    for k in range(400):
        mu, P = ekf_predict(mu, P, U[k], dt, M)
        for idx, z in observe(X[k + 1], LANDMARKS, np.array([0.1, 0.03]), r):
            mu, P = ekf_update(mu, P, z, LANDMARKS[idx], R)
        e = mu - X[k + 1]; e[2] = wrap_angle(e[2]); scores.append(nees(e, P))
    assert np.linalg.norm(mu[:2] - X[-1, :2]) < 0.15 and 0.5 < np.mean(scores[50:]) < 8.0 and np.allclose(P, P.T)

def test_ekf_update_wraps_the_bearing_innovation():
    lm = np.array([-5.0, 0.0]); x_true = np.array([0.0, 0.0, 0.1]); mu = np.array([0.0, 0.0, -0.1])   # the landmark is straight behind
    z = range_bearing(x_true, lm)                                                                        # bearing near +pi from one, -pi from the other
    mu2, _ = ekf_update(mu, np.diag([1e-6, 1e-6, 0.1]), z, lm, np.diag([0.01, 0.01]))
    assert abs(wrap_angle(mu2[2] - 0.1)) < 0.05

def test_particle_filter_localises_from_a_uniform_prior():
    r = np.random.default_rng(2); dt, U = 0.1, figure_eight(300, 0.1)
    X = drive(np.array([5.0, 5.0, 0.0]), U, dt, np.array([0.05, 0.03]), r)
    N = 2000; particles = np.column_stack([r.uniform(0, 10, N), r.uniform(0, 10, N), r.uniform(-np.pi, np.pi, N)]); w = np.full(N, 1 / N)
    for k in range(300):
        particles = pf_predict(particles, U[k], dt, np.array([0.1, 0.06]), r)
        for idx, z in observe(X[k + 1], LANDMARKS, np.array([0.1, 0.03]), r):
            w, _ = pf_weights(particles, w, z, LANDMARKS[idx], np.diag([0.2, 0.06]) ** 2)
        if effective_sample_size(w) < N / 2:
            particles, w = systematic_resample(particles, w, r), np.full(N, 1 / N)
    est = pf_estimate(particles, w)
    assert np.linalg.norm(est[:2] - X[-1, :2]) < 0.3 and abs(wrap_angle(est[2] - X[-1, 2])) < 0.2

def test_particle_helpers_handle_depletion_wrap_and_resampling():
    p = np.array([[0.0, 0.0, np.pi - 0.05], [0.0, 0.0, -np.pi + 0.05]]); w = np.array([0.5, 0.5])
    assert abs(abs(pf_estimate(p, w)[2]) - np.pi) < 1e-6                                                 # circular mean, not zero
    w2, depleted = pf_weights(np.zeros((5, 3)), np.full(5, 0.2), np.array([1e6, 0.0]), np.array([1.0, 0.0]), np.diag([1e-6, 1e-6]))
    assert depleted and np.allclose(w2, 0.2)
    q = systematic_resample(np.arange(12.0).reshape(4, 3), np.array([0.0, 0.0, 1.0, 0.0]), np.random.default_rng(0))
    assert np.allclose(q, np.arange(12.0).reshape(4, 3)[2]) and effective_sample_size(np.array([0.25] * 4)) == pytest.approx(4.0)
```
Add the pasted-source test for `r101.estimation.__all__` (after geometry, kinematics and the functions of `r101.envs.unicycle`), comparing `kf_update` and `ekf_update`.

- [ ] **Step 2: Run; they fail** — `.venv/bin/python -m pytest -q tests/test_estimation.py` → import errors

- [ ] **Step 3: Implement.** If `wrap_angle` is not yet in `r101/geometry.py`, add it there exactly as: `def wrap_angle(a): """The angle a mapped to [-pi, pi).""" return (np.asarray(a) + np.pi) % (2 * np.pi) - np.pi` and to `__all__`. If a seeded filter test misses its bound, do not widen the bound: check the filter (noise mapped through the right Jacobian, wrapped innovations, Joseph update), and only if the filter is right change the seed and report the error over 10 seeds.

- [ ] **Step 4: Run; they pass** — `.venv/bin/python -m pytest -q tests` (pristine).

- [ ] **Step 5: Commit** — `git add r101/envs r101/estimation.py r101/geometry.py tests/test_estimation.py && git commit -m "Estimation: unicycle world, histogram, Kalman, extended Kalman and particle filters"`

---

### Task 4: `r101.slam`

**Files:**
- Create: `r101/slam.py`, `tests/test_slam.py`

**Interfaces:**
- Consumes: `r101.geometry.wrap_angle`.
- Produces:
  - `v2t(v) -> (3,3)` and `t2v(T) -> (3,)` between `[x, y, theta]` and SE(2) matrices; `relative_pose(xi, xj) -> (3,)` (pose j expressed in the frame of pose i).
  - `@dataclass Edge(i: int, j: int, z: np.ndarray, info: np.ndarray)`: measured `relative_pose(x_i, x_j)` and its (3,3) information matrix.
  - `edge_error(xi, xj, z) -> (3,)` = `t2v(inv(v2t(z)) @ inv(v2t(xi)) @ v2t(xj))`, heading wrapped.
  - `graph_error(poses (N,3), edges) -> float` = `Σ eᵀ Ω e`.
  - `optimize_pose_graph(poses, edges, iters=30, fixed=0, tol=1e-9) -> (poses, info)` by Gauss–Newton with the pose `fixed` held; `info = {"chi2": list, "H": (3N,3N) of the last iteration before the gauge row/columns are removed, "iters": int}`. Raises `ValueError("pose <k> has no edge")` and `ValueError("no pose is fixed")` (when `fixed is None`).
  - `make_loop(n=40, radius=4.0, odom_noise=(0.03, 0.03, 0.02), closures=None, closure_noise=(0.02, 0.02, 0.01), rng=None) -> (truth (n,3), odometry (n,3), edges list[Edge])`: a robot driving once round a circle; `odometry` is the dead-reckoned trajectory from noisy relative motions; `edges` holds the n−1 odometry edges and the loop closures (`closures=None` means one closure between the first and the last pose).
  - `absolute_trajectory_error(poses, truth) -> float` (RMS position error after aligning the first pose).
  - `icp_2d(source (n,2), target (m,2), iters=30, T0=None) -> (T (3,3), info)` mapping source onto target, nearest neighbours by brute force, alignment by SVD; `info = {"rmse": list}`.
  - `ekf_slam_predict(mu, P, u, dt, M) -> (mu, P)` and `ekf_slam_update(mu, P, z, index, R, seen) -> (mu, P, seen)` for the state `[x, y, theta, l0x, l0y, l1x, l1y, …]` with a fixed number of landmark slots; a landmark's slot is initialised from its first measurement.

- [ ] **Step 1: Write the failing tests** (`tests/test_slam.py`)

```python
import numpy as np, pytest
from r101.slam import *
rng = np.random.default_rng(0)

def test_se2_helpers_round_trip_and_compose():
    a, b = np.array([1.0, 2.0, 0.5]), np.array([-0.3, 0.8, -2.0])
    assert np.allclose(t2v(v2t(a)), a) and np.allclose(v2t(a) @ v2t(relative_pose(a, b)), v2t(b))
    assert np.allclose(edge_error(a, b, relative_pose(a, b)), 0, atol=1e-12)

def test_a_consistent_graph_has_zero_error_and_is_left_alone():
    truth, _, edges = make_loop(odom_noise=(0, 0, 0), closure_noise=(0, 0, 0), rng=np.random.default_rng(0))
    assert graph_error(truth, edges) < 1e-18
    poses, info = optimize_pose_graph(truth.copy(), edges)
    assert np.allclose(poses, truth, atol=1e-9)

def test_loop_closure_pulls_the_drifted_map_into_shape():
    truth, odom, edges = make_loop(rng=np.random.default_rng(1))
    before = absolute_trajectory_error(odom, truth)
    poses, info = optimize_pose_graph(odom.copy(), edges)
    assert absolute_trajectory_error(poses, truth) < 0.5 * before and info["chi2"][-1] < 0.1 * info["chi2"][0]
    assert all(b <= a * (1 + 1e-6) + 1e-12 for a, b in zip(info["chi2"], info["chi2"][1:]))
    assert np.allclose(poses[0], odom[0])                                  # the fixed pose did not move
    without, _ = optimize_pose_graph(odom.copy(), edges[:-1])              # odometry alone: nothing to correct
    assert np.allclose(without, odom, atol=1e-6)

def test_information_matrix_is_sparse_like_the_graph():
    _, odom, edges = make_loop(n=20, closures=((0, 19),), rng=np.random.default_rng(2))
    _, info = optimize_pose_graph(odom.copy(), edges, iters=1)
    blocks = np.abs(info["H"]).reshape(20, 3, 20, 3).sum(axis=(1, 3)) > 1e-12
    expected = np.eye(20, dtype=bool) | np.eye(20, k=1, dtype=bool) | np.eye(20, k=-1, dtype=bool)
    expected[0, 19] = expected[19, 0] = True
    assert np.array_equal(blocks, expected)

def test_under_constrained_graphs_are_rejected():
    _, odom, edges = make_loop(n=10, closures=(), rng=np.random.default_rng(0))
    with pytest.raises(ValueError, match="pose 9 has no edge"):
        optimize_pose_graph(odom.copy(), [e for e in edges if 9 not in (e.i, e.j)])
    with pytest.raises(ValueError, match="no pose is fixed"):
        optimize_pose_graph(odom.copy(), edges, fixed=None)

def test_icp_recovers_a_known_transform():
    t = np.linspace(0, 1, 60); target = np.concatenate([np.column_stack([3 * t, 0 * t]), np.column_stack([0 * t, 2 * t]), np.column_stack([3 * t, 2 + 0.3 * np.sin(6 * t)])])
    T_true = v2t(np.array([0.2, -0.1, 0.15])); source = (np.linalg.inv(T_true) @ np.column_stack([target, np.ones(len(target))]).T).T[:, :2]
    T, info = icp_2d(source, target, iters=50)
    assert np.allclose(T, T_true, atol=1e-6) and info["rmse"][-1] < 1e-8 and info["rmse"][-1] <= info["rmse"][0]

def test_ekf_slam_initialises_landmarks_and_correlates_them_with_the_pose():
    n_l = 2; mu = np.zeros(3 + 2 * n_l); P = np.zeros((7, 7)); P[:3, :3] = np.diag([0.01, 0.01, 0.005]); seen = np.zeros(n_l, bool)
    lm = np.array([3.0, 1.0]); z = np.array([np.hypot(3, 1), np.arctan2(1, 3)]); R = np.diag([0.05, 0.02]) ** 2
    mu, P, seen = ekf_slam_update(mu, P, z, 0, R, seen)
    assert seen[0] and not seen[1] and np.allclose(mu[3:5], lm, atol=1e-9)
    assert np.abs(P[:3, 3:5]).max() > 1e-4                                 # the landmark inherits the pose's uncertainty
    first = np.trace(P[3:5, 3:5])
    mu, P = ekf_slam_predict(mu, P, np.array([0.5, 0.1]), 0.1, np.diag([0.05, 0.03]) ** 2)
    assert np.trace(P[3:5, 3:5]) == pytest.approx(first)                   # landmarks do not move
    for _ in range(5):
        from r101.envs.unicycle import range_bearing
        mu, P, seen = ekf_slam_update(mu, P, range_bearing(mu[:3], lm), 0, R, seen)
    assert np.trace(P[3:5, 3:5]) < first and np.allclose(P, P.T)
```
The EKF-SLAM test imports `range_bearing` from `r101.envs.unicycle` (Task 3). If Task 3 is not merged when this task runs, define the two-line `range_bearing` inside the test instead and note it in the report. Add the pasted-source test for `r101.slam.__all__`, comparing `optimize_pose_graph` and `icp_2d`.

- [ ] **Step 2: Run; they fail** — `.venv/bin/python -m pytest -q tests/test_slam.py` → `No module named 'r101.slam'`

- [ ] **Step 3: Implement.** Jacobians of `edge_error` may be analytic or numeric; state which in the docstring and keep `optimize_pose_graph` readable (assemble H and b edge by edge, drop the fixed pose's rows and columns, solve, add the increment, wrap headings). If the seeded loop-closure test misses its factor of 0.5, measure the ratio of trajectory error after to before over 10 seeds: the median must be below 0.5 (otherwise the optimiser is wrong); then use a seed near the median and report the ten ratios. ICP is a local method: if it does not converge exactly from the identity on the test data, check the implementation first, and only then halve the true transform in the test.

- [ ] **Step 4: Run; they pass** — `.venv/bin/python -m pytest -q tests` (pristine).

- [ ] **Step 5: Commit** — `git add r101/slam.py tests/test_slam.py && git commit -m "SLAM: SE(2) pose graphs with Gauss-Newton, 2-D ICP and a small EKF-SLAM"`

---

### Task 5: `r101.perception`

**Files:**
- Create: `r101/perception.py`, `tests/test_perception.py`

**Interfaces:**
- Consumes: Task 1 (`render_depth`, `make_tabletop`, `cube_pose`), `r101.geometry` (`make_T`, `inv_T`, `transform_points`).
- Produces:
  - `camera_intrinsics(fovy, width, height) -> K (3,3)` (vertical field of view in radians, square pixels, principal point at the image centre).
  - `camera_pose(model, data, camera) -> T_world_cam (4,4)` in the computer-vision frame.
  - `project(K, T_world_cam, points_world (N,3)) -> (uv (N,2), depth (N,))` (pixel coordinates x right, y down; depth along the viewing axis; points behind the camera get negative depth).
  - `backproject(K, depth (H,W)) -> (points_cam (M,3), pixels (M,2))` for the finite, positive depths only.
  - `depth_to_world(K, T_world_cam, depth) -> (M,3)`.
  - `voxel_downsample(points, voxel) -> (M',3)` (one point per occupied voxel: the mean).
  - `ransac_plane(points, iters, threshold, rng) -> (normal (3,), d float, inliers bool (N,))` with the plane `normal · p + d = 0`, unit normal, oriented so its z component is non-negative. Raises `ValueError("need at least 3 points to fit a plane")`.
  - `euclidean_clusters(points, radius, min_points) -> list[np.ndarray]` of index arrays, largest first.
  - `box_pose_from_points(points) -> T (4,4)`: the yaw of the minimum-area bounding rectangle of the points' horizontal projection (searched over 0 to 90 degrees in 1-degree steps; principal axes are useless for a square footprint), the centre of that rectangle, and the height of the object's top (computed from the highest points, so it does not depend on how much of the side faces is visible); the rectangle is fitted to the points near the top. The pose is that of the top face: the object's centre is half its height lower. z axis up.
  - `triangulate(K, T_world_cam_1, T_world_cam_2, uv1, uv2) -> (3,)` by the linear method.

- [ ] **Step 1: Write the failing tests** (`tests/test_perception.py`)

```python
import mujoco, numpy as np, pytest
from r101 import viz
from r101.envs.tabletop import CUBE_SIZE, PANDA_ASIDE, cube_pose, make_tabletop, set_cube_pose
from r101.geometry import make_T, rotx, transform_points
from r101.perception import *
rng = np.random.default_rng(0)
W, H = 320, 240

@pytest.fixture(scope="module")
def scene():
    model, data = make_tabletop(arm_q=PANDA_ASIDE)                          # arm swung out of the overhead view
    cam = model.camera("overhead").id
    return model, data, camera_intrinsics(np.deg2rad(model.cam_fovy[cam]), W, H), camera_pose(model, data, "overhead")

def test_intrinsics_and_projection_round_trip():
    K = camera_intrinsics(np.deg2rad(60), W, H)
    assert K[0, 0] == pytest.approx(K[1, 1]) and K[1, 1] == pytest.approx(H / 2 / np.tan(np.deg2rad(30))) and np.allclose(K[:2, 2], [W / 2, H / 2])
    T = make_T(rotx(np.pi), [0.2, -0.1, 2.0])                               # a camera 2 m up, looking down
    pts = np.column_stack([rng.uniform(-0.5, 0.5, 20), rng.uniform(-0.5, 0.5, 20), rng.uniform(0, 0.3, 20)])
    uv, depth = project(K, T, pts)
    assert np.all(depth > 0)
    cam = np.column_stack([(uv[:, 0] - K[0, 2]) / K[0, 0] * depth, (uv[:, 1] - K[1, 2]) / K[1, 1] * depth, depth])
    assert np.allclose(transform_points(T, cam), pts, atol=1e-9)

def test_camera_pose_convention_against_a_rendered_image(scene):
    model, data, K, T = scene
    centre = cube_pose(model, data, "red")[:3, 3] + [0, 0, CUBE_SIZE / 2]   # top face centre
    uv, depth = project(K, T, centre[None])
    rgb = viz.render(model, data, camera="overhead", width=W, height=H); dimg = viz.render_depth(model, data, camera="overhead", width=W, height=H)
    u, v = np.round(uv[0]).astype(int)
    assert rgb[v, u, 0] > 150 and rgb[v, u, 1] < 90                          # that pixel is red
    assert dimg[v, u] == pytest.approx(depth[0], abs=3e-3)

def test_backprojection_recovers_the_table_and_the_cubes(scene):
    model, data, K, T = scene
    depth = viz.render_depth(model, data, camera="overhead", width=W, height=H)
    pts = depth_to_world(K, T, depth)
    normal, d, inliers = ransac_plane(pts, 200, 0.004, np.random.default_rng(0))
    assert abs(normal[2]) > 0.999 and abs(d) < 0.003 and inliers.mean() > 0.6           # the table is z = 0
    above = pts[(~inliers) & (pts[:, 2] > 0.01) & (pts[:, 2] < 0.08)]
    clusters = euclidean_clusters(above, 0.015, 20)
    assert len(clusters) == 3
    centres = np.array([box_pose_from_points(above[c])[:3, 3] for c in clusters])
    for colour in ("red", "green", "blue"):
        truth = cube_pose(model, data, colour)[:3, 3]
        assert np.linalg.norm(centres[:, :2] - truth[:2], axis=1).min() < 0.006

def test_box_yaw_is_recovered(scene):
    model, data, K, T = scene
    set_cube_pose(model, data, "red", (0.5, -0.15), yaw=0.4)
    K2 = camera_intrinsics(np.deg2rad(model.cam_fovy[model.camera("overhead").id]), 640, 480)    # finer image: the cube is about 28 pixels wide
    pts = depth_to_world(K2, T, viz.render_depth(model, data, camera="overhead", width=640, height=480))
    near = pts[(np.linalg.norm(pts[:, :2] - [0.5, -0.15], axis=1) < 0.04) & (pts[:, 2] > 0.02)]
    Tb = box_pose_from_points(near); yaw = np.arctan2(Tb[1, 0], Tb[0, 0])
    assert min(abs(((yaw - 0.4) + np.pi / 4) % (np.pi / 2) - np.pi / 4), 1.0) < 0.12      # a square's yaw is defined modulo 90 degrees
    set_cube_pose(model, data, "red", (0.5, -0.15), yaw=0.0)

def test_invalid_depth_and_degenerate_inputs():
    K = camera_intrinsics(np.deg2rad(60), 4, 4)
    depth = np.full((4, 4), np.inf, np.float32); depth[1, 2] = 2.0; depth[0, 0] = 0.0
    pts, pix = backproject(K, depth)
    assert pts.shape == (1, 3) and np.allclose(pix, [[2, 1]]) and pts[0, 2] == pytest.approx(2.0)
    with pytest.raises(ValueError, match="at least 3 points"):
        ransac_plane(pts, 10, 0.01, np.random.default_rng(0))
    assert euclidean_clusters(np.zeros((0, 3)), 0.02, 5) == []

def test_voxel_downsample_and_clusters():
    a, b = rng.normal(0, 0.005, (200, 3)), rng.normal(0, 0.005, (80, 3)) + [0.3, 0, 0]
    pts = np.concatenate([a, b]); small = voxel_downsample(pts, 0.01)
    assert len(small) < len(pts) and np.allclose(small.mean(0), pts.mean(0), atol=0.02)
    clusters = euclidean_clusters(pts, 0.03, 10)
    assert [len(c) for c in clusters] == [200, 80]

def test_triangulation_from_two_views():
    K = camera_intrinsics(np.deg2rad(60), W, H); p = np.array([0.1, -0.2, 0.3])
    T1, T2 = make_T(rotx(np.pi), [0.0, 0.0, 2.0]), make_T(rotx(np.pi) @ rotx(0.3), [0.0, 0.6, 1.9])
    uv1, _ = project(K, T1, p[None]); uv2, _ = project(K, T2, p[None])
    assert np.allclose(triangulate(K, T1, T2, uv1[0], uv2[0]), p, atol=1e-8)
```
Add the pasted-source test for `r101.perception.__all__` (after geometry), comparing `project` and `ransac_plane` with a fixed seed.

- [ ] **Step 2: Run; they fail** — `.venv/bin/python -m pytest -q tests/test_perception.py` → `No module named 'r101.perception'`

- [ ] **Step 3: Implement.** `camera_pose` reads `data.cam_xpos` and `data.cam_xmat` and applies the one fixed rotation from MuJoCo's camera frame to the computer-vision frame. `euclidean_clusters` may use a voxel hash or brute-force region growing, written in NumPy without SciPy; it must handle about 5,000 points in under a second. The overhead camera sees only the cubes' top faces, so `box_pose_from_points` must not assume it has points on the sides.

- [ ] **Step 4: Run; they pass** — `.venv/bin/python -m pytest -q tests` (pristine).

- [ ] **Step 5: Commit** — `git add r101/perception.py tests/test_perception.py && git commit -m "Perception: pinhole camera, depth back-projection, plane fitting, clustering, pose from points"`

---

### Task 6: Notebook 3 scaffolding

**Files:**
- Create: `tools/notebook_builder/nb3/__init__.py`, `tools/notebook_builder/nb3/sec00_setup.py`
- Modify: `tools/notebook_builder/assemble.py` (`NOTEBOOKS[3] = ("03_planning_and_estimation.ipynb", ["nb3.sec00_setup", "nb3.sec10_planning", "nb3.sec11_estimation", "nb3.sec12_slam", "nb3.sec13_perception"])`), `tests/test_builder.py` (the Part-contract test skips a notebook that has no Part section yet, with `pytest.skip("notebook N has no Part yet")`, and still fails for a notebook that has Parts missing a video, quizzes or an exercise)

- [ ] **Step 1:** Write `sec00_setup.py` with `PART = None` and `CELLS = setup_cells("Robotics 101 · Notebook 3 · Planning and estimation", <intro: the notebook's Part table, how to use it, what it reuses from notebooks 1 and 2>) + [code cell importing what earlier notebooks taught: `from r101.geometry import *`, `from r101.kinematics import *`, and `from r101.robots import *`]`.
- [ ] **Step 2:** `.venv/bin/python -m pytest -q tests/test_builder.py` → pass, with notebook 3 skipped by the Part-contract test; `.venv/bin/python tools/notebook_builder/assemble.py 3 --out scratch/nb3.ipynb && .venv/bin/python tools/notebook_builder/run_nb.py scratch/nb3.ipynb scratch/nb3.out.ipynb` → `0 errors`.
- [ ] **Step 3: Commit** — `git add tools/notebook_builder tests/test_builder.py && git commit -m "Notebook 3 scaffolding"`

---

### Tasks 7–10: Parts 10, 11, 12 and 13 (four independent tasks, run in parallel after Tasks 1–6)

**Files (per Part N):**
- Create: `tools/notebook_builder/nb3/secNN_<slug>.py`, `tools/manim_scenes/partNN_<slug>.py`, `videos/partNN.{mp4,srt,vtt}`
- Slugs: `sec10_planning`/`part10_planning`, `sec11_estimation`/`part11_estimation`, `sec12_slam`/`part12_slam`, `sec13_perception`/`part13_perception`

**Interfaces:**
- Consumes: Tasks 1–6, the notebook 1 plan, and for Part 10 `r101.control` from the notebook 2 plan.
- Produces: `CELLS`, `PART`, scene class `PartNN`, the three video files.

**Part work order:**

- [ ] Read the spec's row for the Part, the "Notes for the next Part authors" and the two Part 2 files named in Global Constraints.
- [ ] Write the section: header, `video(N)`, then sections that each go intuition → maths → `src(...)` or inline code → experiment → "what to notice"; at least two quizzes, at least one exercise; an "On a real robot" box; takeaways and a bridge to the next Part.
- [ ] Assemble and execute both variants: `.venv/bin/python tools/notebook_builder/assemble.py 3 --out scratch/nb3.ipynb && .venv/bin/python tools/notebook_builder/run_nb.py scratch/nb3.ipynb scratch/nb3.out.ipynb`, then the same with `--solutions`; 0 errors; every exercise prints PASS in the solutions variant; then once more with `--fast --device cpu`.
- [ ] Write the scene: title card, hook question, three or four acts, takeaway, `loop_outro(self, N)`; 450–800 narration words; everything on screen computed with `r101`.
- [ ] Preview render, contact sheet inspected tile by tile, `qa_audio` with 0 flagged clips, `pytest -q tests` pristine, duration 3–5 minutes.
- [ ] Final render (`render.py --final N`); commit the section, the scene and `videos/partNN.*`.

**Part 10 · Motion planning.** Sections: 10.1 planning is search in configuration space (recall Part 1; `src("planning", "arm_collides", "cspace_grid")`; workspace and C-space side by side for the two-obstacle scene); 10.2 grid search: Dijkstra and A* (`src("planning", "astar")`; expansion order as a clip; cells expanded with and without the heuristic; the path replayed by the arm); 10.3 why grids die: cells against dimension, a table for 2, 3, 6 and 7 joints; 10.4 sampling a roadmap: PRM (`src("planning", "edge_free", "prm", "prm_query")`); 10.5 growing a tree: RRT and RRT-Connect (`src("planning", "rrt", "rrt_connect")`; tree growth as a clip; iterations to success over 20 seeds for both); 10.6 RRT*: rewiring toward the optimum (`src("planning", "rrt_star")`; best cost against iterations; the tree straightening); 10.7 from path to motion: `src("planning", "shortcut", "time_parametrize")`, then tracking the timed path with `computed_torque` on the two-link arm; 10.8 seven joints: RRT-Connect for the Panda reaching over a box on the tabletop, with MuJoCo's collision detection as `is_free` (set `qpos`, `mj_forward`, check contacts), shown as a rendered clip. Quizzes: what A*'s heuristic must satisfy to stay optimal; why RRT explores large empty regions first; what RRT* trades for its shorter paths. Exercises: `10.1` `octile_distance(a, b)`; `10.2` `steer(q_from, q_to, step_size)`. Video acts: the workspace obstacle and its configuration-space blob; an A* wavefront; why grids die; an RRT growing and RRT* rewiring; the arm replaying the path.

**Part 11 · State estimation.** Sections: 11.1 a robot never knows its state, only a belief; the Bayes filter as predict then update, on a ring corridor with doors (`src("estimation", "histogram_predict", "histogram_update")`; belief bars over five steps); 11.2 Gaussians make it cheap: the Kalman filter derived as a product of two Gaussians in one dimension, then in matrix form (`src("estimation", "kf_predict", "kf_update")`; tracking a cart from noisy position readings; the gain settling); 11.3 what the gain means: sweep the measurement noise and plot the steady-state gain; 11.4 the unicycle and its sensor (`unicycle_step`, `range_bearing`; dead reckoning drifting); 11.5 the extended Kalman filter (`src("estimation", "unicycle_jacobians", "range_bearing_jacobian", "ekf_predict", "ekf_update")`; covariance ellipses along the figure-eight; error against the 2-sigma bound; NEES); 11.6 when Gaussians fail: global localisation with a particle filter (`src("estimation", "pf_predict", "pf_weights", "systematic_resample", "pf_estimate")`; particles collapsing as a clip; the kidnapped robot and what resampling loses); 11.7 choosing a filter: a comparison table. Quizzes: what happens to the gain as the sensor gets worse; why the EKF can become overconfident; what particle depletion is. Exercises: `11.1` `gaussian_product(mu1, var1, mu2, var2)`; `11.2` `my_kf_update(mu, P, z, H, R)`. Video acts: a belief shifting and widening, then sharpening; the Kalman gain as a dial between model and sensor; a covariance ellipse breathing along a path; particles collapsing onto the robot.

**Part 12 · SLAM.** Sections: 12.1 the chicken-and-egg problem: a map needs poses, poses need a map; dead reckoning round a loop (`make_loop`; the drifted trajectory against the truth); 12.2 poses as nodes, measurements as springs (`src("slam", "v2t", "t2v", "relative_pose", "Edge", "edge_error", "graph_error")`); 12.3 solving for the least-energy configuration: Gauss–Newton (`src("slam", "optimize_pose_graph")`; the graph relaxing as a clip; chi-squared against iteration; error before and after); 12.4 the loop closure does the work: optimise with and without it; the effect of a wrong loop closure and why real systems reject outliers; 12.5 sparsity: the information matrix as an image, and why SLAM scales; 12.6 where edges come from: scan matching with ICP (`src("slam", "icp_2d")`; two scans of a room aligning as a clip; where ICP fails from a bad start); 12.7 the filtering view: a small EKF-SLAM (`ekf_slam_predict`, `ekf_slam_update` used, not shown in full; the covariance matrix filling in with pose-landmark correlations); 12.8 the landscape, dated: ORB-SLAM, factor graphs and GTSAM, LiDAR odometry, learned front ends, Gaussian-splatting maps. Quizzes: why odometry alone cannot be improved by optimisation; what one wrong loop closure does; why the information matrix is sparse. Exercises: `12.1` `compose(a, b)` for planar poses; `12.2` `odometry_edges(poses, info)` building the chain of edges. Video acts: drift accumulating round a loop; the spring network; a loop-closure edge appearing and the graph relaxing; the sparsity pattern.

**Part 13 · Perception.** Sections: 13.1 a camera is a projection (`src("perception", "camera_intrinsics", "project")`; similar triangles; projecting the tabletop's cube corners onto the rendered image); 13.2 where the camera is (`src("perception", "camera_pose")`; the frame chain world → camera from Part 2; the two conventions for camera axes); 13.3 depth undoes the projection (`render_depth`; `src("perception", "backproject", "depth_to_world")`; the point cloud of the tabletop as a 3-D scatter coloured by the image); 13.4 finding the table (`src("perception", "ransac_plane")`; inliers and outliers; why least squares alone fails with the cubes present); 13.5 finding the objects (`src("perception", "voxel_downsample", "euclidean_clusters", "box_pose_from_points")`; cluster the horizontal projection of the points above the table, since tabletop objects are separated horizontally and a cube seen off-axis shows a strip of its side faces that 3-D clustering can split off; estimated against true cube poses, remembering that the reported pose is the top face; assigning colours by sampling the image at each cluster's projection); 13.6 closing the loop: with the arm swung aside (`PANDA_ASIDE`) so the camera can see, detect the red cube, solve IK for a pose above it with `ik_dls`, and move the arm there (rendered clip from the front camera) — the first time perception drives action; 13.7 without a depth sensor: two views and `triangulate`; error against baseline; 13.8 what learned perception adds, dated: pretrained vision backbones, open-vocabulary detectors, foundation pose estimators, and why vision-language-action models skip the explicit pipeline. Quizzes: what information a single image loses; why RANSAC tolerates the cubes; what a calibration error in the camera pose does to the reach. Exercises: `13.1` `pixel_to_ray(K, uv)`; `13.2` `my_backproject(K, depth)` for one pixel array. Video acts: rays through a pinhole and similar triangles; depth pixels lifting into a cloud; the camera-to-world chain; a plane fit leaving the objects; the arm reaching for what it saw.

---

### Task 11: Notebook 3 integration and push

**Files:**
- Create: `03_planning_and_estimation.ipynb`
- Modify: `README.md` (mark Parts 10–13 as available)

- [ ] **Step 1:** `.venv/bin/python -m pytest -q tests` including the slow notebook tests: all pass.
- [ ] **Step 2:** `.venv/bin/python tools/notebook_builder/assemble.py 3 && .venv/bin/python tools/notebook_builder/run_nb.py 03_planning_and_estimation.ipynb 03_planning_and_estimation.ipynb` → `0 errors`; file under 15 MB; a CPU run takes under 5 minutes.
- [ ] **Step 3:** `.venv/bin/python tools/manim_scenes/render.py --final --jobs 4 10 11 12 13 && .venv/bin/python tools/manim_scenes/qa_audio.py 10 11 12 13` → four videos, each 3–5 minutes and under 15 MB, with video, audio and subtitle streams; 0 flagged clips.
- [ ] **Step 4:** Update the README table; commit; push `build`; fast-forward and push `main` after the plan's final review.
