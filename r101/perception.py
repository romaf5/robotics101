"""Perception in plain NumPy: the pinhole camera, depth images to point clouds, plane fitting, clustering, box poses."""
# ---------------------------------------------------------------------------------------------------------------
# Camera frame. Every camera transform here uses the computer-vision frame: x right, y down, z forward (out of the
# lens, into the scene). T_world_cam maps points from that frame into the world. MuJoCo's own camera frame has
# x right, y up and looks along -z; camera_pose is the one place that converts between the two.
#
# Pixels. u counts columns to the right and v counts rows downwards (row 0 is the top of a rendered image). The
# origin is the top-left CORNER of the top-left pixel, so pixel (column c, row r) covers [c, c+1) x [r, r+1) and its
# centre is at (c + 0.5, r + 0.5). With this choice the principal point of a centred lens is exactly (W/2, H/2).
#
# Pinhole model. A point (x, y, z) in the camera frame, z > 0 in front of the lens, lands at
#   u = fx x / z + cx,      v = fy y / z + cy,      i.e.  z [u, v, 1]ᵀ = K [x, y, z]ᵀ,   K = [[fx, 0, cx],
#                                                                                           [0, fy, cy],
#                                                                                           [0,  0,  1]]
# Square pixels give fx = fy = f, and a vertical field of view fovy spans H pixels: f = (H / 2) / tan(fovy / 2).
#
# Depth. A depth image holds z, the distance along the viewing axis (not along the ray), in metres; np.inf or 0
# means "no measurement". Back-projection inverts the pinhole model: x = (u - cx) z / fx, y = (v - cy) z / fy.
#
# Planes. A plane is n · p + d = 0 with |n| = 1; |n · p + d| is the distance of p from it.
# ---------------------------------------------------------------------------------------------------------------
import numpy as np

from r101.geometry import inv_T, make_T, rotz, transform_points

__all__ = ["camera_intrinsics", "camera_pose", "project", "backproject", "depth_to_world", "voxel_downsample",
           "ransac_plane", "euclidean_clusters", "box_pose_from_points", "triangulate"]


def camera_intrinsics(fovy, width, height):
    """(3, 3) intrinsics K for vertical field of view fovy (rad), square pixels, pixel origin at the top-left corner."""
    f = height / 2 / np.tan(fovy / 2)  # half the image height subtends half the field of view
    return np.array([[f, 0, width / 2],  # principal point at the image centre: (W/2, H/2) with corner origin
                     [0, f, height / 2],
                     [0, 0, 1]])


def camera_pose(model, data, camera):
    """(4, 4) T_world_cam of a MuJoCo camera (name or id) in the computer-vision frame; call mj_forward first."""
    cam = model.camera(camera).id
    R_world_mj = data.cam_xmat[cam].reshape(3, 3)  # columns: MuJoCo camera x (right), y (up), z (backwards)
    # Computer-vision frame: same x (right), flipped y (down) and flipped z (forward, the way the camera looks).
    R_mj_cv = np.diag([1.0, -1.0, -1.0])
    return make_T(R_world_mj @ R_mj_cv, data.cam_xpos[cam])


def project(K, T_world_cam, points_world):
    """Pixel coordinates (N, 2) as (u right, v down) and depths (N,) of world points; behind the camera depth < 0,
    and a point on the camera plane (depth 0) has no pixel: its u and v are nan."""
    p = transform_points(inv_T(T_world_cam), points_world)  # world -> camera frame (x right, y down, z forward)
    depth = p[:, 2]  # distance along the viewing axis
    with np.errstate(divide="ignore", invalid="ignore"):  # depth 0 gives x / 0: set to nan below
        uv = (p @ K.T)[:, :2] / depth[:, None]  # K p = z [u, v, 1]: divide by z (behind the camera, z < 0: check depth)
    uv[depth == 0] = np.nan  # on the camera plane: the ray to the point is parallel to the image, which it never meets
    return uv, depth


def backproject(K, depth):
    """Camera-frame points (M, 3) and their pixels (M, 2) as (column, row) for the finite, positive depths only."""
    rows, cols = np.nonzero(np.isfinite(depth) & (depth > 0))  # drop the background (inf) and missing values (0)
    z = depth[rows, cols].astype(float)
    u, v = cols + 0.5, rows + 0.5  # each pixel's ray goes through its centre (pixel origin at the top-left corner)
    x = (u - K[0, 2]) * z / K[0, 0]  # invert u = fx x / z + cx
    y = (v - K[1, 2]) * z / K[1, 1]  # invert v = fy y / z + cy (y points down)
    return np.column_stack([x, y, z]), np.column_stack([cols, rows])


def depth_to_world(K, T_world_cam, depth):
    """Point cloud (M, 3) in the world frame from a depth image (metres along the viewing axis)."""
    points_cam, _ = backproject(K, depth)
    return transform_points(T_world_cam, points_cam)  # camera frame (computer-vision convention) -> world


def voxel_downsample(points, voxel):
    """One point per occupied cube of side voxel: the mean of the points that fall into it."""
    keys = np.floor(points / voxel).astype(int)  # integer voxel index of every point
    _, which, counts = np.unique(keys, axis=0, return_inverse=True, return_counts=True)  # which[i]: voxel of point i
    sums = np.zeros((len(counts), 3))
    np.add.at(sums, which.ravel(), points)  # add each point to its voxel's sum
    return sums / counts[:, None]


def ransac_plane(points, iters, threshold, rng):
    """Plane n · p + d = 0 (unit n, n_z >= 0) with the most points closer than threshold, and the inlier mask."""
    if len(points) < 3:
        raise ValueError("need at least 3 points to fit a plane")
    best = None
    for _ in range(iters):
        a, b, c = points[rng.choice(len(points), 3, replace=False)]  # the smallest sample that defines a plane
        n = np.cross(b - a, c - a)
        if np.linalg.norm(n) < 1e-12:  # the three points are on a line: no plane, draw again
            continue
        n = n / np.linalg.norm(n)
        inliers = np.abs(points @ n - n @ a) < threshold  # distance of every point from the plane through a
        if best is None or inliers.sum() > best.sum():
            best = inliers
    if best is None:
        raise ValueError("every sample of 3 points was on a line: the points do not define a plane")
    # Refine: least-squares plane through all inliers (normal = direction of least spread, from the SVD).
    centroid = points[best].mean(axis=0)
    n = np.linalg.svd(points[best] - centroid, full_matrices=False)[2][-1]  # (reduced SVD: skip the huge U)
    n = n if n[2] >= 0 else -n  # a plane has two normals; pick the one pointing up
    d = -n @ centroid
    return n, d, np.abs(points @ n + d) < threshold  # inliers of the refined plane


def euclidean_clusters(points, radius, min_points):
    """Index arrays of the groups of points chained by neighbours within radius: min_points or more, largest first."""
    # Voxel hash: cubes of side radius, so every neighbour of a point is in its own voxel or one of the 26 around it.
    keys = [tuple(k) for k in np.floor(points / radius).astype(int).tolist()]
    voxels = {}
    for i, k in enumerate(keys):
        voxels.setdefault(k, []).append(i)
    voxels = {k: np.array(v) for k, v in voxels.items()}
    around = [(dx, dy, dz) for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1)]
    label = np.full(len(points), -1)  # -1: not yet in a cluster
    clusters = []
    for seed in range(len(points)):
        if label[seed] >= 0:
            continue
        label[seed] = len(clusters)
        members, frontier = [seed], [seed]
        while frontier:  # region growing: add every unlabelled point within radius of a member
            i = frontier.pop()
            x, y, z = keys[i]
            near = np.concatenate([voxels.get((x + dx, y + dy, z + dz), np.zeros(0, int)) for dx, dy, dz in around])
            near = near[label[near] < 0]
            near = near[np.linalg.norm(points[near] - points[i], axis=1) < radius]
            label[near] = label[seed]
            members += near.tolist()
            frontier += near.tolist()
        clusters.append(np.array(members))
    return sorted([c for c in clusters if len(c) >= min_points], key=len, reverse=True)  # drop the small specks


def box_pose_from_points(points):
    """(4, 4) centre and yaw of the object's top face, z axis up; its centre of mass is half its height lower.
    Not robust to stray points: one or two more than 2 mm above the top make it fit all the points (the top then
    reads too high), and three or more close together are taken for the top."""
    # The top: points within 2 mm of the highest one. Slivers of side face, seen at an angle, lie lower and are left
    # out, so they shift neither the height nor the rectangle. (Fewer than 3 such points: use them all.)
    top = points[points[:, 2] > points[:, 2].max() - 0.002]
    top = top if len(top) >= 3 else points
    z = top[:, 2].mean()  # the top's height: the mean of those points, not the single highest
    yaws = np.deg2rad(np.arange(90))  # a rectangle repeats every 90 degrees, so 0 to 89 covers every yaw
    c, s = np.cos(yaws)[:, None], np.sin(yaws)[:, None]
    x, y = top[:, 0], top[:, 1]
    a, b = c * x + s * y, -s * x + c * y  # (90, N): the points in a frame turned by each yaw
    k = np.argmin(np.ptp(a, axis=1) * np.ptp(b, axis=1))  # the yaw whose axis-aligned rectangle is smallest
    a_mid, b_mid = (a[k].min() + a[k].max()) / 2, (b[k].min() + b[k].max()) / 2  # rectangle centre, turned frame
    centre_xy = rotz(yaws[k])[:2, :2] @ [a_mid, b_mid]  # back to the world frame
    return make_T(rotz(yaws[k]), [centre_xy[0], centre_xy[1], z])


def triangulate(K, T_world_cam_1, T_world_cam_2, uv1, uv2):
    """World point (3,) seen at pixel uv1 by camera 1 and uv2 by camera 2, by the linear (DLT) method."""
    P1 = K @ inv_T(T_world_cam_1)[:3]  # (3, 4) projection matrices: world point -> z [u, v, 1]
    P2 = K @ inv_T(T_world_cam_2)[:3]
    # Each view gives two linear equations in the homogeneous point X: u (P[2] X) = P[0] X, v (P[2] X) = P[1] X.
    A = np.array([uv1[0] * P1[2] - P1[0], uv1[1] * P1[2] - P1[1],
                  uv2[0] * P2[2] - P2[0], uv2[1] * P2[2] - P2[1]])
    X = np.linalg.svd(A)[2][-1]  # the X with A X closest to 0 (exactly 0 without noise), |X| = 1
    return X[:3] / X[3]  # homogeneous -> ordinary coordinates
