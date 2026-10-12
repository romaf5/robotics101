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

def test_astar_refuses_a_start_or_goal_outside_the_grid():
    occ = np.zeros((10, 12), bool)
    for start, goal, name in [((10, 3), (2, 2), "start"), ((2, 2), (3, 12), "goal"), ((-1, 3), (2, 2), "start"),
                              ((2, 2), (4, -2), "goal")]:
        for wrap in (False, True):                                          # a negative index must not wrap silently
            with pytest.raises(ValueError, match=f"{name} .* is outside the 10 x 12 grid"):
                astar(occ, start, goal, wrap=wrap)

def test_prm_query_reports_a_start_or_goal_in_collision():
    rng = np.random.default_rng(0); nodes, edges = prm(box_sample, is_free, 100, 8, rng)
    inside = np.array([np.arctan2(0.9, 1.2), 0.0])                          # link 1 through the first obstacle
    assert not is_free(inside)
    path, info = prm_query(nodes, edges, inside, GOAL, is_free)
    assert path is None and info["reason"] == "start in collision"
    path, info = prm_query(nodes, edges, START, inside, is_free)
    assert path is None and info["reason"] == "goal in collision"

def test_an_empty_roadmap_answers_no_path_or_the_direct_edge():
    wall = lambda q: abs(q[0]) > 0.2                                       # a slab across the whole space
    in_the_wall = lambda rng: rng.uniform(-0.2, 0.2, 2)                    # every sample lands in it
    nodes, edges = prm(in_the_wall, wall, 20, 5, np.random.default_rng(0))
    assert len(nodes) == 0 and edges == []
    path, info = prm_query(nodes, edges, np.array([-1.0, 0.0]), np.array([1.0, 0.0]), wall)
    assert path is None and info["reason"] == "no path"
    path, info = prm_query(nodes, edges, np.array([-1.0, 0.0]), np.array([-0.5, 0.3]), wall)   # both on one side
    assert np.allclose(path, [[-1.0, 0.0], [-0.5, 0.3]]) and info["cost"] == pytest.approx(np.hypot(0.5, 0.3))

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

def test_pasted_sources_run_in_a_namespace_with_only_np_mujoco_dataclass_and_heapq():
    # The notebooks paste these functions' source into cells: they must not need any other module-level name.
    import heapq, inspect, mujoco
    from dataclasses import dataclass, field
    import r101.geometry as geometry, r101.kinematics as kinematics, r101.planning as planning
    namespace = {"np": np, "mujoco": mujoco, "dataclass": dataclass, "field": field, "heapq": heapq}
    objects = [getattr(geometry, n) for n in geometry.__all__] + [kinematics._body_offset]
    objects += [getattr(kinematics, n) for n in kinematics.__all__] + [getattr(planning, n) for n in planning.__all__]
    for obj in objects:
        exec(inspect.getsource(obj), namespace)
    occ = np.zeros((12, 12), bool); occ[6, 2:10] = True
    for kwargs in ({}, {"diagonal": False}, {"wrap": True}, {"weight": 0.0}):
        assert namespace["astar"](occ, (2, 6), (10, 6), **kwargs) == astar(occ, (2, 6), (10, 6), **kwargs)
    pasted_free = lambda q: not namespace["arm_collides"](q, L, OBS)
    p_pasted, _ = namespace["rrt"](START, GOAL, box_sample, pasted_free, 0.3, 5000, np.random.default_rng(1))
    p_module, _ = rrt(START, GOAL, box_sample, is_free, 0.3, 5000, np.random.default_rng(1))
    assert np.array_equal(p_pasted, p_module)

def test_rrt_connect_and_rrt_star_report_a_start_or_goal_in_collision():
    inside = np.array([np.arctan2(0.9, 1.2), 0.0])                          # link 1 through the first obstacle
    assert not is_free(inside)
    for plan in (lambda a, b: rrt_connect(a, b, box_sample, is_free, 0.3, 300, np.random.default_rng(0)),
                 lambda a, b: rrt_star(a, b, box_sample, is_free, 0.3, 300, np.random.default_rng(0), radius=0.8)):
        path, info = plan(inside, GOAL)
        assert path is None and info["reason"] == "start in collision"
        path, info = plan(START, inside)
        assert path is None and info["reason"] == "goal in collision"

def test_a_point_is_never_its_own_neighbour_even_when_another_point_coincides_with_it():
    # Two nodes at the same place: each must be joined to the other, never to itself (an argsort that is sliced from
    # 1 assumes the point itself sorts first, which a tie at distance 0 does not guarantee).
    duplicates = iter([np.array([-1.0, -2.0])] * 2 + [np.array([-2.0, -2.0]), np.array([-1.5, -2.5])])
    nodes, edges = prm(lambda rng: next(duplicates), is_free, 4, 1, np.random.default_rng(0))
    assert len(nodes) == 4 and all(i != j for i, j in edges) and (0, 1) in edges
    # A start that coincides with a roadmap node is joined to that node (k = 1: its only neighbour), not to itself.
    path, info = prm_query(nodes, edges, nodes[3].copy(), nodes[2].copy(), is_free, k=1)
    assert path is not None and info["cost"] == pytest.approx(np.linalg.norm(nodes[3] - nodes[2]))
