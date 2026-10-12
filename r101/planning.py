"""Motion planning: collision checks for a planar arm, configuration-space grids, A*, PRM, RRT, RRT-Connect, RRT*,
path shortcutting and time parametrisation."""
import heapq

import numpy as np

from r101.kinematics import fk_planar

__all__ = ["arm_collides", "cspace_grid", "astar", "edge_free", "path_length", "prm", "prm_query", "rrt",
           "rrt_connect", "rrt_star", "shortcut", "time_parametrize"]


def arm_collides(q, lengths, obstacles, margin=0.0):
    """True if any link of the planar arm at joint angles q comes closer than r + margin to a circle [cx, cy, r]."""
    points = fk_planar(q, lengths)
    obstacles = np.asarray(obstacles, dtype=float).reshape(-1, 3)
    centres, radii = obstacles[:, :2], obstacles[:, 2]
    for a, b in zip(points[:-1], points[1:]):  # each link is the segment from one joint to the next
        ab = b - a
        # position along the link (0 at a, 1 at b) of the point closest to each centre, kept on the segment
        s = np.clip((centres - a) @ ab / max(ab @ ab, 1e-12), 0.0, 1.0)
        closest = a + s[:, None] * ab
        if np.any(np.linalg.norm(centres - closest, axis=1) < radii + margin):
            return True
    return False


def cspace_grid(lengths, obstacles, n=180):
    """(n, n) bool grid of the two-link arm's C-space: [i, j] is True if q = (-pi + 2pi i/n, -pi + 2pi j/n) collides."""
    angles = -np.pi + 2 * np.pi * np.arange(n) / n
    occupied = np.zeros((n, n), dtype=bool)
    for i, q1 in enumerate(angles):
        for j, q2 in enumerate(angles):
            occupied[i, j] = arm_collides([q1, q2], lengths, obstacles)
    return occupied


def astar(occupied, start, goal, diagonal=True, wrap=False, weight=1.0):
    """Cheapest path between grid cells (i, j) through free cells; a diagonal step needs both cells beside it free."""
    n_i, n_j = occupied.shape
    start, goal = tuple(start), tuple(goal)
    for name, cell in (("start", start), ("goal", goal)):  # a negative index would wrap round silently: refuse it
        if not (0 <= cell[0] < n_i and 0 <= cell[1] < n_j):
            raise ValueError(f"{name} {cell} is outside the {n_i} x {n_j} grid")
    info = {"expanded": [], "cost": float("inf"), "reason": None}
    if occupied[start] or occupied[goal]:
        info["reason"] = "start in collision" if occupied[start] else "goal in collision"
        return None, info
    steps = [(1, 0), (-1, 0), (0, 1), (0, -1)] + ([(1, 1), (1, -1), (-1, 1), (-1, -1)] if diagonal else [])

    def h(cell):  # weight x (octile or Manhattan) distance to the goal; with weight 0 the search is Dijkstra's
        di, dj = abs(cell[0] - goal[0]), abs(cell[1] - goal[1])
        if wrap:  # going round the other way may be shorter
            di, dj = min(di, n_i - di), min(dj, n_j - dj)
        return weight * (max(di, dj) + (np.sqrt(2) - 1) * min(di, dj) if diagonal else di + dj)

    g, parent, closed = {start: 0.0}, {start: None}, set()  # g: cheapest known cost from the start
    frontier = [(h(start), start)]  # a heap of (f = g + h, cell): the cell with the smallest f comes out first
    while frontier:
        _, cell = heapq.heappop(frontier)
        if cell in closed:
            continue  # an outdated entry: this cell was already expanded at a lower cost
        closed.add(cell)
        info["expanded"].append(cell)
        if cell == goal:
            path = [goal]
            while parent[path[-1]] is not None:  # walk back along the parents to the start
                path.append(parent[path[-1]])
            info["cost"] = float(g[goal])
            return path[::-1], info
        for di, dj in steps:
            nxt = ((cell[0] + di) % n_i, (cell[1] + dj) % n_j) if wrap else (cell[0] + di, cell[1] + dj)
            if not (0 <= nxt[0] < n_i and 0 <= nxt[1] < n_j) or occupied[nxt]:
                continue
            if di and dj and (occupied[nxt[0], cell[1]] or occupied[cell[0], nxt[1]]):
                continue  # a diagonal step may not cut the corner of an occupied cell
            g_new = g[cell] + (np.sqrt(2) if di and dj else 1.0)
            if g_new < g.get(nxt, np.inf):  # a cheaper way to reach nxt: record it and queue nxt
                g[nxt], parent[nxt] = g_new, cell
                heapq.heappush(frontier, (g_new + h(nxt), nxt))
    info["reason"] = "no path"
    return None, info


def edge_free(q_a, q_b, is_free, step=0.05):
    """True if the straight segment from q_a to q_b is free, checked at points at most step apart, ends included."""
    q_a, q_b = np.asarray(q_a, dtype=float), np.asarray(q_b, dtype=float)
    n = max(1, int(np.ceil(np.linalg.norm(q_b - q_a) / step)))  # number of intervals between checked points
    return all(is_free(q_a + s * (q_b - q_a)) for s in np.linspace(0.0, 1.0, n + 1))


def path_length(path):
    """Total length of a path (m, d): the sum of its straight segments."""
    return float(np.sum(np.linalg.norm(np.diff(path, axis=0), axis=1)))


def prm(sample, is_free, n_nodes, k, rng, step=0.05):
    """Probabilistic roadmap: (nodes (n, d), edges [(i, j)]) of free samples, each joined to its k nearest if free."""
    nodes = []
    for _ in range(100 * n_nodes):  # rejection sampling, capped so that a space with no free room cannot hang
        q = sample(rng)
        if is_free(q):
            nodes.append(q)
        if len(nodes) == n_nodes:
            break
    nodes = np.array(nodes, dtype=float)
    edges, tried = [], set()
    for i in range(len(nodes)):
        order = np.argsort(np.linalg.norm(nodes - nodes[i], axis=1))
        for j in order[order != i][:k]:  # the k nearest, skipping the node itself (wherever a tie at 0 puts it)
            pair = (min(i, int(j)), max(i, int(j)))
            if pair not in tried:  # each pair is checked once, whichever of the two found the other
                tried.add(pair)
                if edge_free(nodes[i], nodes[j], is_free, step):
                    edges.append(pair)
    return nodes, edges


def prm_query(nodes, edges, start, goal, is_free, k=10, step=0.05):
    """Shortest roadmap path (m, d) from start to goal: join both to their k nearest nodes, then run Dijkstra."""
    info = {"cost": float("inf"), "reason": None}
    if not is_free(start) or not is_free(goal):
        info["reason"] = "start in collision" if not is_free(start) else "goal in collision"
        return None, info
    points = np.vstack([np.reshape(nodes, (-1, len(start))), start, goal])  # a roadmap with no node has shape (0,)
    s, g = len(nodes), len(nodes) + 1  # indices of the start and the goal in points
    edges = list(edges)
    for new in (s, g):  # join the start and the goal to their k nearest points by free edges
        order = np.argsort(np.linalg.norm(points - points[new], axis=1))
        nearest = order[order != new][:k]  # skip the point itself, even if another point lies on it
        edges += [(new, int(j)) for j in nearest if edge_free(points[new], points[j], is_free, step)]
    neighbours = {i: [] for i in range(len(points))}
    for i, j in edges:
        length = np.linalg.norm(points[i] - points[j])
        neighbours[i].append((j, length))
        neighbours[j].append((i, length))
    cost, parent, frontier = {s: 0.0}, {s: -1}, [(0.0, s)]  # Dijkstra: always expand the cheapest node first
    while frontier:
        c, i = heapq.heappop(frontier)
        if c > cost[i]:
            continue  # an outdated entry: i was reached more cheaply since
        for j, length in neighbours[i]:
            if c + length < cost.get(j, np.inf):
                cost[j], parent[j] = c + length, i
                heapq.heappush(frontier, (cost[j], j))
    if g not in cost:
        info["reason"] = "no path"
        return None, info
    path = [g]
    while parent[path[-1]] >= 0:  # walk back along the parents to the start
        path.append(parent[path[-1]])
    info["cost"] = float(cost[g])
    return points[path[::-1]], info


def rrt(start, goal, sample, is_free, step_size, max_iters, rng, goal_bias=0.05, step=0.05):
    """Rapidly-exploring random tree from start: grows a step towards random samples until it can reach the goal."""
    start, goal = np.asarray(start, dtype=float), np.asarray(goal, dtype=float)
    nodes = np.zeros((max_iters + 2, len(start)))  # room for the start, one node per iteration and the goal
    parent = np.full(max_iters + 2, -1)  # parent[i]: index of node i's parent; -1 for the root
    nodes[0], n = start, 1
    info = {"nodes": nodes[:1], "parent": parent[:1], "iters": 0, "reason": None}
    if not is_free(start) or not is_free(goal):
        info["reason"] = "start in collision" if not is_free(start) else "goal in collision"
        return None, info
    for it in range(1, max_iters + 1):
        target = goal if rng.random() < goal_bias else sample(rng)  # goal bias: now and then aim at the goal itself
        near = np.argmin(np.linalg.norm(nodes[:n] - target, axis=1))  # nearest node, by brute force
        d = np.linalg.norm(target - nodes[near])
        q_new = target if d <= step_size else nodes[near] + step_size * (target - nodes[near]) / d  # steer
        if not edge_free(nodes[near], q_new, is_free, step):
            continue  # the step runs into an obstacle: discard this sample
        nodes[n], parent[n], n = q_new, near, n + 1
        if np.linalg.norm(goal - q_new) <= step_size and edge_free(q_new, goal, is_free, step):
            if np.any(q_new != goal):  # join the goal to the tree, unless the new node already is the goal
                nodes[n], parent[n], n = goal, n - 1, n + 1
            path = [n - 1]
            while parent[path[-1]] >= 0:  # walk back along the parents to the start
                path.append(parent[path[-1]])
            info.update(nodes=nodes[:n], parent=parent[:n], iters=it)
            return nodes[path[::-1]], info
    info.update(nodes=nodes[:n], parent=parent[:n], iters=max_iters, reason="iteration budget exhausted")
    return None, info


def rrt_connect(start, goal, sample, is_free, step_size, max_iters, rng, step=0.05):
    """RRT-Connect: trees from start and goal grow in turn; the other tree then reaches straight for each new node."""
    start, goal = np.asarray(start, dtype=float), np.asarray(goal, dtype=float)
    trees = [{"nodes": np.zeros((max_iters + 1, len(start))), "parent": np.full(max_iters + 1, -1), "n": 1}
             for _ in range(2)]
    trees[0]["nodes"][0], trees[1]["nodes"][0] = start, goal  # tree 0 grows from the start, tree 1 from the goal

    def extend(tree, target):  # one step of at most step_size from the nearest node towards target: new index or -1
        nodes, n = tree["nodes"], tree["n"]
        near = np.argmin(np.linalg.norm(nodes[:n] - target, axis=1))
        d = np.linalg.norm(target - nodes[near])
        q_new = target if d <= step_size else nodes[near] + step_size * (target - nodes[near]) / d
        if not edge_free(nodes[near], q_new, is_free, step):
            return -1
        if n == len(nodes):  # the preallocated arrays are full: double them
            tree["nodes"] = np.vstack([nodes, np.zeros_like(nodes)])
            tree["parent"] = np.concatenate([tree["parent"], np.full(n, -1)])
        tree["nodes"][n], tree["parent"][n], tree["n"] = q_new, near, n + 1
        return n

    def branch(tree, i):  # nodes from node i back to the tree's root
        walk = [i]
        while tree["parent"][walk[-1]] >= 0:
            walk.append(tree["parent"][walk[-1]])
        return tree["nodes"][walk]

    if not is_free(start) or not is_free(goal):
        roots = tuple({"nodes": t["nodes"][:1], "parent": t["parent"][:1]} for t in trees)
        return None, {"trees": roots, "iters": 0,
                      "reason": "start in collision" if not is_free(start) else "goal in collision"}
    path, it = None, 0
    a, b = trees  # a grows towards the sample, b tries to connect to a's new node; they swap roles every iteration
    while path is None and it < max_iters:
        it += 1
        i_a = extend(a, sample(rng))
        if i_a >= 0:
            q_new = a["nodes"][i_a]
            i_b = extend(b, q_new)
            # connect: b keeps stepping towards q_new until blocked or there (extend lands exactly on a near target)
            while i_b >= 0 and np.any(b["nodes"][i_b] != q_new):
                i_b = extend(b, q_new)
            if i_b >= 0:  # the trees meet at q_new: root of a ... q_new ... root of b
                path = np.vstack([branch(a, i_a)[::-1], branch(b, i_b)[1:]])
                path = path if a is trees[0] else path[::-1]  # always report it from start to goal
        a, b = b, a
    info = {"trees": tuple({"nodes": t["nodes"][:t["n"]], "parent": t["parent"][:t["n"]]} for t in trees),
            "iters": it, "reason": None if path is not None else "iteration budget exhausted"}
    return path, info


def rrt_star(start, goal, sample, is_free, step_size, max_iters, rng, radius, goal_bias=0.05, step=0.05):
    """RRT*: an RRT whose new node takes the cheapest parent within radius, then offers neighbours a cheaper route."""
    start, goal = np.asarray(start, dtype=float), np.asarray(goal, dtype=float)
    nodes = np.zeros((max_iters + 2, len(start)))  # room for the start, one node per iteration and the goal
    parent = np.full(max_iters + 2, -1)  # parent[i]: index of node i's parent; -1 for the root
    cost = np.zeros(max_iters + 2)  # cost[i]: length of the tree path from the start to node i, always kept exact
    nodes[0], n, i_goal = start, 1, -1  # i_goal: the goal's index once the tree has reached it
    info = {"nodes": nodes[:1], "parent": parent[:1], "cost": cost[:1], "iters": 0, "reason": None, "best_cost": []}
    if not is_free(start) or not is_free(goal):
        info["reason"] = "start in collision" if not is_free(start) else "goal in collision"
        return None, info
    for _ in range(max_iters):  # unlike RRT, keep going after the first path: the extra time buys shorter paths
        target = goal if rng.random() < goal_bias else sample(rng)
        near = np.argmin(np.linalg.norm(nodes[:n] - target, axis=1))
        d = np.linalg.norm(target - nodes[near])
        q_new = target if d <= step_size else nodes[near] + step_size * (target - nodes[near]) / d
        if d > 0 and edge_free(nodes[near], q_new, is_free, step):  # d = 0: the target already is a node
            dist = np.linalg.norm(nodes[:n] - q_new, axis=1)
            nearby = np.flatnonzero(dist <= radius)
            via = cost[:n] + dist  # cost of reaching q_new through each node
            best = near  # its edge is known to be free; try cheaper neighbours, cheapest first, until one is free
            for j in nearby[np.argsort(via[nearby])]:
                if via[j] >= via[near]:
                    break
                if edge_free(nodes[j], q_new, is_free, step):
                    best = j
                    break
            nodes[n], parent[n], cost[n] = q_new, best, via[best]
            new, n = n, n + 1
            # rewire: a neighbour that is cheaper to reach through the new node makes the new node its parent
            for j in nearby:
                if cost[new] + dist[j] < cost[j] - 1e-9 and edge_free(q_new, nodes[j], is_free, step):
                    drop = cost[j] - (cost[new] + dist[j])
                    parent[j] = new
                    subtree = [j]
                    for k in subtree:  # j and all its descendants get cheaper by the same amount (eager update)
                        cost[k] -= drop
                        subtree.extend(np.flatnonzero(parent[:n] == k))  # the loop also visits these children
            if i_goal < 0 and np.linalg.norm(goal - q_new) <= step_size and edge_free(q_new, goal, is_free, step):
                i_goal = new
                if np.any(q_new != goal):  # join the goal as a child of the new node; from then on it can be rewired
                    nodes[n], parent[n], cost[n] = goal, new, cost[new] + np.linalg.norm(goal - q_new)
                    i_goal, n = n, n + 1
        info["best_cost"].append(float(cost[i_goal]) if i_goal >= 0 else np.inf)
    info.update(nodes=nodes[:n], parent=parent[:n], cost=cost[:n], iters=max_iters)
    if i_goal < 0:
        info["reason"] = "iteration budget exhausted"
        return None, info
    path = [i_goal]
    while parent[path[-1]] >= 0:  # walk back along the parents to the start
        path.append(parent[path[-1]])
    return nodes[path[::-1]], info


def shortcut(path, is_free, iters, rng, step=0.05):
    """Shorten a path: pick two waypoints at random; if the straight edge joining them is free, drop those between."""
    path = np.asarray(path, dtype=float)
    for _ in range(iters):
        if len(path) < 3:
            break  # a single edge cannot get any shorter
        i, j = np.sort(rng.choice(len(path), 2, replace=False))
        if j - i > 1 and edge_free(path[i], path[j], is_free, step):
            path = np.vstack([path[:i + 1], path[j:]])  # by the triangle inequality this never adds length
    return path


def time_parametrize(path, v_max, a_max, dt):
    """Follow a path with a trapezoidal speed profile in arc length: (t (T,), q (T, d), qd (T, d)), at rest at ends."""
    path = np.asarray(path, dtype=float)
    seg = np.linalg.norm(np.diff(path, axis=0), axis=1)
    path, seg = path[np.r_[True, seg > 0]], seg[seg > 0]  # drop repeated waypoints: they have no direction
    if len(seg) == 0:  # a path that stays in one place
        return np.zeros(1), path[:1], np.zeros((1, path.shape[1]))
    knots = np.r_[0.0, np.cumsum(seg)]  # arc length at each waypoint
    S = knots[-1]
    v = min(v_max, np.sqrt(S * a_max))  # peak speed: v_max, or less if the path is too short to reach it (triangle)
    t_acc = v / a_max  # time to speed up, and again to slow down; together they cover a distance v * t_acc
    T = 2 * t_acc + (S - v * t_acc) / v  # the cruise at speed v covers the rest
    t = dt * np.arange(int(np.ceil(T / dt - 1e-9)) + 1)  # every dt, from 0 to the first sample at or after T
    tc = np.minimum(t, T)  # samples after T stay at the goal
    speed = np.minimum(np.minimum(a_max * tc, v), a_max * (T - tc))  # ramp up, cruise, ramp down
    s = np.where(tc < t_acc, 0.5 * a_max * tc**2,  # arc length travelled: the integral of the speed
                 np.where(tc <= T - t_acc, v * (tc - t_acc / 2), S - 0.5 * a_max * (T - tc)**2))
    q = np.stack([np.interp(s, knots, path[:, k]) for k in range(path.shape[1])], axis=1)
    i = np.clip(np.searchsorted(knots, s, side="right") - 1, 0, len(seg) - 1)  # the segment each sample lies on
    qd = speed[:, None] * (np.diff(path, axis=0) / seg[:, None])[i]  # speed times that segment's unit direction
    return t, q, qd
