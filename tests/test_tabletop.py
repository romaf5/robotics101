import mujoco, numpy as np, pytest
from r101 import viz
from r101.envs.tabletop import CUBE_SIZE, PANDA_ASIDE, cube_pose, make_tabletop, set_cube_pose, zone_position
from r101.robots import PANDA_HOME

def test_scene_contents_and_resting_cubes():
    model, data = make_tabletop()
    for name in ("cube_red", "cube_green", "cube_blue"):
        assert model.body(name).id > 0
    for cam in ("overhead", "front", "agent"):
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
