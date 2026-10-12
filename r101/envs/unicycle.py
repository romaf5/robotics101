"""A unicycle robot in a 10 m x 10 m world with point landmarks it measures by range and bearing."""
# ---------------------------------------------------------------------------------------------------------------
# Pose x = [x, y, theta], theta counter-clockwise from the x axis; input u = [v, omega] (forward speed, turn rate).
# Held for dt, a constant input drives the robot along an arc that turns by dtheta = omega dt. The straight line
# from the start of the arc to its end (the chord) has length  v dt sin(dtheta/2) / (dtheta/2)  and points along
# the average heading theta + dtheta/2. As omega -> 0 the factor sin(a)/a -> 1 and the arc becomes a straight
# line of length v dt; np.sinc(a / pi) = sin(a) / a computes the factor with that limit built in.
#
# A landmark at (lx, ly) is measured as  range = |(lx - x, ly - y)|  and  bearing = atan2(ly - y, lx - x) - theta,
# the direction of the landmark seen from the robot, wrapped to [-pi, pi).
# ---------------------------------------------------------------------------------------------------------------
import numpy as np

from r101.geometry import wrap_angle

__all__ = ["unicycle_step", "range_bearing", "LANDMARKS", "drive", "observe", "figure_eight"]

# A default layout of six landmarks inside the 10 m x 10 m world [0, 10] x [0, 10].
LANDMARKS = np.array([[2.0, 2.0], [8.0, 2.0], [8.0, 8.0], [2.0, 8.0], [5.0, 1.0], [5.0, 9.0]])


def unicycle_step(x, u, dt):
    """Pose [x, y, theta] after driving u = [v, omega] for dt along the exact arc; batched over leading dimensions."""
    x, u = np.asarray(x, dtype=float), np.asarray(u, dtype=float)
    theta, v, omega = x[..., 2], u[..., 0], u[..., 1]
    dtheta = omega * dt
    chord = v * dt * np.sinc(dtheta / (2 * np.pi))  # v dt sin(dtheta/2) / (dtheta/2): exactly v dt when omega = 0
    heading = theta + dtheta / 2  # the chord points halfway between the start and end headings
    return np.stack([x[..., 0] + chord * np.cos(heading),
                     x[..., 1] + chord * np.sin(heading),
                     wrap_angle(theta + dtheta)], axis=-1)


def range_bearing(x, landmark):
    """Range and bearing [r, phi] from pose(s) x to a landmark, phi relative to the heading and wrapped; batched."""
    x = np.asarray(x, dtype=float)
    dx, dy = landmark[0] - x[..., 0], landmark[1] - x[..., 1]
    return np.stack([np.hypot(dx, dy), wrap_angle(np.arctan2(dy, dx) - x[..., 2])], axis=-1)


def drive(x0, U, dt, motion_noise, rng):
    """(T+1, 3) poses from x0 under the inputs U (T, 2), each disturbed by noise of std [sigma_v, sigma_omega]."""
    X = [np.asarray(x0, dtype=float)]
    for u in U:
        u_actual = u + rng.normal(0.0, motion_noise)  # the wheels never do exactly what they are told
        X.append(unicycle_step(X[-1], u_actual, dt))
    return np.array(X)


def observe(x, landmarks, meas_noise, rng, max_range=np.inf):
    """Noisy measurements [(index, z)], z = [range, bearing], of the landmarks within max_range of the pose x."""
    measurements = []
    for i, landmark in enumerate(landmarks):
        z = range_bearing(x, landmark)
        if z[0] <= max_range:
            z = z + rng.normal(0.0, meas_noise)  # noise std [sigma_range, sigma_bearing]
            z[1] = wrap_angle(z[1])
            measurements.append((i, z))
    return measurements


def figure_eight(T, dt, radius=1.75):
    """(T, 2) inputs [v, omega] that, from the centre heading 0, loop left then right around two circles of radius."""
    n = round(2 * np.pi * radius / dt)  # steps for one loop at about 1 m/s
    omega = 2 * np.pi / (n * dt)  # turn rate that closes a loop in exactly n steps
    v = radius * omega  # speed that makes the loop's radius v / omega equal to radius
    left = (np.arange(T) // n) % 2 == 0  # alternate loops: left (counter-clockwise), then right
    return np.column_stack([np.full(T, v), np.where(left, omega, -omega)])
