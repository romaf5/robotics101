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
    u, v = np.floor(uv[0]).astype(int)                                      # pixel (c, r) covers [c, c+1) x [r, r+1)
    assert rgb[v, u, 0] > 150 and rgb[v, u, 1] < 90                          # that pixel is red
    assert dimg[v, u] == pytest.approx(depth[0], abs=3e-3)

@pytest.fixture(scope="module", params=[(320, 240), (640, 480)], ids=["320x240", "640x480"])
def above_table(scene, request):
    """Points of the default scene that stand on the table, seen by the overhead camera at this resolution."""
    model, data, _, T = scene
    w, h = request.param
    K = camera_intrinsics(np.deg2rad(model.cam_fovy[model.camera("overhead").id]), w, h)
    pts = depth_to_world(K, T, viz.render_depth(model, data, camera="overhead", width=w, height=h))
    normal, d, inliers = ransac_plane(pts, 200, 0.004, np.random.default_rng(0))
    assert abs(normal[2]) > 0.999 and abs(d) < 0.003 and inliers.mean() > 0.6           # the table is z = 0
    return pts[(~inliers) & (pts[:, 2] > 0.01) & (pts[:, 2] < 0.08)]

def test_clustering_the_horizontal_projection_finds_the_three_cubes(above_table):
    # Tabletop objects stand apart horizontally, and a side-face sliver is within a pixel of its top face's edge.
    assert len(euclidean_clusters(above_table * [1, 1, 0], 0.015, 20)) == 3

@pytest.mark.parametrize("flatten, min_points", [(False, 50), (True, 20)], ids=["3d", "xy"])
def test_box_pose_is_the_top_face_whatever_the_resolution_and_clustering(scene, above_table, flatten, min_points):
    model, data, _, _ = scene
    clusters = euclidean_clusters(above_table * [1, 1, 0] if flatten else above_table, 0.015, min_points)
    assert len(clusters) == 3
    tops = np.array([box_pose_from_points(above_table[c])[:3, 3] for c in clusters])
    assert np.allclose(tops[:, 2], CUBE_SIZE, atol=0.002)                     # the top of the cube, not mid-height
    for colour in ("red", "green", "blue"):
        truth = cube_pose(model, data, colour)[:3, 3]
        assert np.linalg.norm(tops[:, :2] - truth[:2], axis=1).min() < 0.006

def test_backprojection_recovers_the_table_and_the_cubes(scene):
    model, data, K, T = scene
    depth = viz.render_depth(model, data, camera="overhead", width=W, height=H)
    pts = depth_to_world(K, T, depth)
    normal, d, inliers = ransac_plane(pts, 200, 0.004, np.random.default_rng(0))
    assert abs(normal[2]) > 0.999 and abs(d) < 0.003 and inliers.mean() > 0.6           # the table is z = 0
    above = pts[(~inliers) & (pts[:, 2] > 0.01) & (pts[:, 2] < 0.08)]
    # Off-axis cubes also show a sliver of side face: one pixel row or column, about 2 cm below the top face, so
    # more than 0.015 m from it (29 points beside the red cube). A cube's top face is about 196 points: keep >= 50.
    clusters = euclidean_clusters(above, 0.015, 50)
    assert len(clusters) == 3
    centres = np.array([box_pose_from_points(above[c])[:3, 3] for c in clusters])
    for colour in ("red", "green", "blue"):
        truth = cube_pose(model, data, colour)[:3, 3]
        assert np.linalg.norm(centres[:, :2] - truth[:2], axis=1).min() < 0.006

def test_box_yaw_is_recovered(scene):
    model, data, K, T = scene
    set_cube_pose(model, data, "red", (0.5, -0.15), yaw=0.4)
    try:
        K2 = camera_intrinsics(np.deg2rad(model.cam_fovy[model.camera("overhead").id]), 640, 480)    # finer image: the cube is about 28 pixels wide
        pts = depth_to_world(K2, T, viz.render_depth(model, data, camera="overhead", width=640, height=480))
        near = pts[(np.linalg.norm(pts[:, :2] - [0.5, -0.15], axis=1) < 0.04) & (pts[:, 2] > 0.02)]
        Tb = box_pose_from_points(near); yaw = np.arctan2(Tb[1, 0], Tb[0, 0])
        assert min(abs(((yaw - 0.4) + np.pi / 4) % (np.pi / 2) - np.pi / 4), 1.0) < 0.12      # a square's yaw is defined modulo 90 degrees
    finally:
        set_cube_pose(model, data, "red", (0.5, -0.15), yaw=0.0)            # the other tests expect the default scene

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
    # one point per voxel evens out the density, so compare each blob's mean, not the whole cloud's (200 vs 80 points);
    # within half a voxel (measured: at most 2.7 mm over eight seeds)
    assert len(small) < len(pts) and np.allclose(small[small[:, 0] < 0.15].mean(0), a.mean(0), atol=0.005)
    assert np.allclose(small[small[:, 0] >= 0.15].mean(0), b.mean(0), atol=0.005)
    two = voxel_downsample(np.array([[0.001, 0.002, 0.003], [0.005, 0.006, 0.009], [0.5, 0.5, 0.5]]), 0.01)
    assert np.allclose(sorted(two.tolist()), [[0.003, 0.004, 0.006], [0.5, 0.5, 0.5]])           # the mean per voxel
    clusters = euclidean_clusters(pts, 0.03, 10)
    assert [len(c) for c in clusters] == [200, 80]

def test_a_point_on_the_camera_plane_has_no_pixel():
    import warnings
    K, T = camera_intrinsics(np.deg2rad(60), W, H), make_T(rotx(np.pi), [0.2, -0.1, 2.0])     # 2 m up, looking down
    points = np.array([[0.2, -0.1, 0.5], [0.5, 0.3, 2.0], [0.0, 0.0, 2.0]])          # in front; two on the camera plane
    with warnings.catch_warnings():
        warnings.simplefilter("error")                                       # no division-by-zero warning either
        uv, depth = project(K, T, points)
    assert depth == pytest.approx([1.5, 0.0, 0.0]) and np.all(np.isfinite(uv[0]))
    assert np.all(np.isnan(uv[1:]))                                          # no pixel: nan, as the docstring says
    assert "nan" in project.__doc__


def test_box_pose_with_one_stray_high_point_falls_back_to_all_the_points():
    # Documented behaviour, not robustness: fewer than 3 points within 2 mm of the highest one make
    # box_pose_from_points fit all the points, stray point included.
    top = np.column_stack([rng.uniform(-0.02, 0.02, (100, 2)), np.full(100, 0.04)])
    assert box_pose_from_points(top)[2, 3] == pytest.approx(0.04)
    stray = np.concatenate([top, [[0.0, 0.0, 0.07]]])                     # one point 3 cm above the top face
    T_stray = box_pose_from_points(stray)
    assert T_stray[2, 3] == pytest.approx(stray[:, 2].mean())                 # the mean height of all 101 points
    assert T_stray[2, 3] > 0.04 + 1e-4                                       # so the top reads too high
    assert "stray" in box_pose_from_points.__doc__


def test_triangulation_from_two_views():
    K = camera_intrinsics(np.deg2rad(60), W, H); p = np.array([0.1, -0.2, 0.3])
    T1, T2 = make_T(rotx(np.pi), [0.0, 0.0, 2.0]), make_T(rotx(np.pi) @ rotx(0.3), [0.0, 0.6, 1.9])
    uv1, _ = project(K, T1, p[None]); uv2, _ = project(K, T2, p[None])
    assert np.allclose(triangulate(K, T1, T2, uv1[0], uv2[0]), p, atol=1e-8)

def _same(a, b):
    """True when two results (arrays, numbers, or tuples and lists of them) are equal to rounding."""
    if isinstance(a, (tuple, list)):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    return np.shape(a) == np.shape(b) and np.allclose(a, b)

def test_pasted_sources_run_in_a_namespace_with_only_np_mujoco_and_dataclass(scene):
    # The notebooks paste these functions' source into cells: they must not need any other module-level name.
    import inspect
    from dataclasses import dataclass, field
    import r101.geometry as geometry, r101.perception as perception
    namespace = {"np": np, "mujoco": mujoco, "dataclass": dataclass, "field": field}
    for obj in [getattr(geometry, n) for n in geometry.__all__] + [getattr(perception, n) for n in perception.__all__]:
        exec(inspect.getsource(obj), namespace)
    model, data, _, _ = scene
    K = camera_intrinsics(np.deg2rad(45), W, H); T = make_T(rotx(np.pi), [0.1, 0.2, 1.5])
    depth = np.full((6, 8), np.inf); depth[2:5, 1:7] = rng.uniform(1.0, 2.0, (3, 6))
    plane = np.column_stack([rng.uniform(-1, 1, (300, 2)), rng.normal(0, 0.002, 300)])
    cloud = np.concatenate([plane, rng.uniform(-1, 1, (60, 3))])
    box = np.column_stack([rng.uniform(-0.02, 0.02, (100, 2)), np.full(100, 0.04)])
    calls = {"camera_intrinsics": (np.deg2rad(45), W, H), "camera_pose": (model, data, "front"),
             "project": (K, T, rng.uniform(-0.3, 0.3, (50, 3))), "backproject": (K, depth),
             "depth_to_world": (K, T, depth), "voxel_downsample": (cloud, 0.1),
             "ransac_plane": (cloud, 50, 0.01, "rng"), "euclidean_clusters": (cloud, 0.2, 5),
             "box_pose_from_points": (box,),
             "triangulate": (K, T, make_T(rotx(np.pi) @ rotx(0.3), [0.0, 0.6, 1.4]), [150.0, 100.0], [170.0, 130.0])}
    assert set(calls) == set(perception.__all__)                              # every public function, once
    for name, args in calls.items():
        fresh = lambda: [np.random.default_rng(3) if isinstance(a, str) and a == "rng" else a for a in args]  # same seed
        assert _same(namespace[name](*fresh()), getattr(perception, name)(*fresh())), name
