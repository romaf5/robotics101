"""Part 11 - state estimation.

Hook: a robot that only counts its wheel turns drifts away from where it thinks it is.  Act 1: a belief over the
cells of a corridor with doors; a measurement sharpens it, a move shifts and blurs it.  Act 2: the belief as a bell
curve; predict, update, and the Kalman gain as a dial between the prediction and the sensor.  Act 3: an extended
Kalman filter on a robot that measures range and bearing to landmarks; its uncertainty ellipse grows while no
landmark is in range and shrinks when one is.  Act 4: a particle filter that starts with no idea: a uniform cloud,
a ring after one landmark, one place after two.

Everything drawn is computed by r101.estimation and r101.envs.unicycle when the scene renders, and the facts the
narration states in words are asserted below.
"""
from style import *
from r101.envs.unicycle import LANDMARKS, drive, figure_eight, observe, range_bearing
from r101.estimation import (histogram_predict, histogram_update, kf_predict, kf_update, ekf_predict, ekf_update,
                             pf_predict, pf_weights, systematic_resample, effective_sample_size, pf_estimate)

DT = 0.1
X0 = np.array([5.0, 5.0, 0.0])
MEAS_NOISE = np.array([0.1, 0.03])                      # range (m) and bearing (rad)
SENSOR_RANGE = 3.0

# ---- Hook: the driven path against the path the commands alone predict (dead reckoning)
U_HOOK = figure_eight(440, DT)
X_HOOK = drive(X0, U_HOOK, DT, np.array([0.1, 0.1]), np.random.default_rng(3))
X_DEAD = drive(X0, U_HOOK, DT, np.zeros(2), np.random.default_rng(0))
DRIFT = np.linalg.norm(X_HOOK[:, :2] - X_DEAD[:, :2], axis=1)
K_GAP = int(DRIFT.argmax())                             # the hook stops where the two are furthest apart
assert DRIFT[K_GAP] > 1.0 and K_GAP > 200               # "the small errors add up"

# ---- Act 1: the corridor
N_CELLS = 20
DOORS = np.zeros(N_CELLS, dtype=bool)
DOORS[[1, 4, 5, 12]] = True
MOVE = np.array([0.0, 0.0, 0.1, 0.8, 0.1])              # stay 0.1, one cell 0.8, two cells 0.1


def door_likelihood(z):
    return np.where(DOORS == z, 0.9, 0.1)


B = [np.full(N_CELLS, 1 / N_CELLS)]                     # uniform
B.append(histogram_update(B[-1], door_likelihood(True)))    # the robot is in cell 4: "door"
B.append(histogram_predict(B[-1], MOVE))                    # it moves to cell 5
B.append(histogram_update(B[-1], door_likelihood(True)))    # "door" again
B.append(histogram_predict(B[-1], MOVE))                    # it moves to cell 6
B.append(histogram_update(B[-1], door_likelihood(False)))   # "wall"
ROBOT_CELLS = [4, 4, 5, 5, 6, 6]
assert np.allclose(B[1][DOORS], B[1][DOORS][0]) and B[1][DOORS][0] > 5 * B[1][~DOORS].max()   # "rises at every door"
assert B[2].max() < B[1].max()                                                            # "it also spreads out"
assert B[3].argmax() == 5 and B[3][5] > 3 * np.sort(B[3])[-2]                             # "that one grows"
assert DOORS[5] and not DOORS[[2, 6, 13]].any()                    # only one of the four shifted peaks is on a door
assert B[5].argmax() == 6

# ---- Act 2: one predict and one update of a 1-D Kalman filter, then the sensor noise swept
ONE = np.array([[1.0]])
MU_0, P_0 = np.array([-2.4]), np.array([[0.5**2]])
MU_PRED, P_PRED = kf_predict(MU_0, P_0, ONE, np.array([[0.75]]), B=ONE, u=np.array([2.2]))
Z_KF, SIGMA_Z = np.array([2.0]), 0.7
SIGMA_SHARP, SIGMA_POOR = 0.3, 3.5


def fuse(sigma_z):
    """Posterior mean, variance and gain (three floats) for a reading Z_KF with noise sigma_z."""
    mu, P, K = kf_update(MU_PRED, P_PRED, Z_KF, ONE, np.array([[sigma_z**2]]))
    return float(mu[0]), float(P[0, 0]), float(K[0, 0])


assert P_PRED[0, 0] > P_0[0, 0]                                             # "it gets wider"
assert fuse(SIGMA_Z)[1] < min(P_PRED[0, 0], SIGMA_Z**2)                     # "narrower than both"
assert MU_PRED[0] < fuse(SIGMA_Z)[0] < Z_KF[0]                              # "between the prediction and the measurement"
assert fuse(SIGMA_SHARP)[2] > 0.9 and fuse(SIGMA_POOR)[2] < 0.1             # "near one", "near zero"

# ---- Act 3: an EKF round one figure-eight, with a sensor that reaches 2.5 m
EKF_RANGE = 2.5
EKF_STEPS = 220
U_EKF = figure_eight(EKF_STEPS, DT)
EKF_MOTION = np.array([0.2, 0.3])
_rng = np.random.default_rng(3)
X_EKF = drive(X0, U_EKF, DT, EKF_MOTION, _rng)
Z_EKF = [observe(X_EKF[k + 1], LANDMARKS, MEAS_NOISE, _rng, max_range=EKF_RANGE) for k in range(EKF_STEPS)]
_mu, _P = X0.copy(), np.diag([0.01, 0.01, 0.01])
EKF_MU, EKF_P = [], []
for _k in range(EKF_STEPS):
    _mu, _P = ekf_predict(_mu, _P, U_EKF[_k], DT, np.diag(EKF_MOTION**2))
    for _i, _z in Z_EKF[_k]:
        _mu, _P = ekf_update(_mu, _P, _z, LANDMARKS[_i], np.diag(MEAS_NOISE**2))
    EKF_MU.append(_mu)
    EKF_P.append(_P)
EKF_MU, EKF_P = np.array(EKF_MU), np.array(EKF_P)
EKF_SEEN = np.array([len(z) for z in Z_EKF])
EKF_SIGMA = np.sqrt(EKF_P[:, 0, 0] + EKF_P[:, 1, 1])
_blind = np.flatnonzero((EKF_SEEN[1:-1] == 0) & (EKF_SEEN[2:] > 0)) + 1     # last step of each stretch with nothing in view
assert len(_blind) >= 2 and all(EKF_SIGMA[k] > 2 * EKF_SIGMA[k + 3] for k in _blind)   # "grows", then "it shrinks"
assert np.linalg.norm(EKF_MU[:, :2] - X_EKF[1:, :2], axis=1).max() < 0.5
K_EXAMPLE = max((k for k in range(15, EKF_STEPS) if Z_EKF[k] and 0.7 < abs(Z_EKF[k][0][1][1]) < 1.4),
                key=lambda k: Z_EKF[k][0][1][0])         # a far landmark well off to one side: a clear range and bearing
assert Z_EKF[K_EXAMPLE][0][1][0] > 1.8
TANGENT_FROM = K_EXAMPLE + 1 - 45                       # the straight line rides the last 45 steps of the curve up to the robot
_chords = X_EKF[TANGENT_FROM + 1:K_EXAMPLE + 2, :2] - X_EKF[TANGENT_FROM - 1:K_EXAMPLE, :2]
_off = np.arctan2(_chords[:, 1], _chords[:, 0]) - X_EKF[TANGENT_FROM:K_EXAMPLE + 1, 2]
assert np.abs((_off + np.pi) % TAU - np.pi).max() < 0.05      # the heading at each pose is the drawn curve's tangent there
assert np.ptp(np.unwrap(X_EKF[TANGENT_FROM:K_EXAMPLE + 2, 2])) > 2.0     # and over those steps the curve turns a lot

# ---- Act 4: a particle filter from a uniform belief
PF_STEPS, PF_N, PF_SHOW = 70, 30000, 600
U_PF = figure_eight(PF_STEPS, DT)
_rng = np.random.default_rng(3)
X_PF = drive(X0, U_PF, DT, np.array([0.1, 0.1]), _rng)
Z_PF = [observe(X_PF[k + 1], LANDMARKS, MEAS_NOISE, _rng, max_range=SENSOR_RANGE) for k in range(PF_STEPS)]
PF_SEEN = np.array([len(z) for z in Z_PF])
_rng = np.random.default_rng(0)
_p = np.column_stack([_rng.uniform(0, 10, PF_N), _rng.uniform(0, 10, PF_N), _rng.uniform(-np.pi, np.pi, PF_N)])
_w = np.full(PF_N, 1 / PF_N)
CLOUDS, PF_ERR, PF_SPREAD = [_p[::PF_N // PF_SHOW, :2].copy()], [], []
for _k in range(PF_STEPS):
    _p = pf_predict(_p, U_PF[_k], DT, np.array([0.2, 0.2]), _rng)
    for _i, _z in Z_PF[_k]:
        _w, _ = pf_weights(_p, _w, _z, LANDMARKS[_i], np.diag((2 * MEAS_NOISE) ** 2))
    _est = pf_estimate(_p, _w)
    PF_ERR.append(np.linalg.norm(_est[:2] - X_PF[_k + 1, :2]))
    if effective_sample_size(_w) < PF_N / 2:
        _p, _w = systematic_resample(_p, _w, _rng), np.full(PF_N, 1 / PF_N)
    CLOUDS.append(_p[::PF_N // PF_SHOW, :2].copy())
    PF_SPREAD.append(np.sqrt(np.sum((CLOUDS[-1] - CLOUDS[-1].mean(axis=0)) ** 2, axis=1).mean()))
K_ONE = int(np.argmax(PF_SEEN > 0))                      # the first step with a landmark in view
K_TWO = int(np.argmax(PF_SEEN > 1))                      # the first step with two
K_RING = K_TWO - 2                                       # where the video pauses on the ring
_lm = LANDMARKS[Z_PF[K_RING][0][0]]
_radial = np.abs(np.linalg.norm(CLOUDS[K_RING + 1] - _lm, axis=1) - np.linalg.norm(X_PF[K_RING + 1, :2] - _lm))
assert 0 < K_ONE < K_RING and PF_SEEN[K_ONE:K_TWO].max() == 1
assert PF_SPREAD[K_ONE - 1] > 3.0                                           # still spread over the room
assert np.median(_radial) < 0.5 and PF_SPREAD[K_RING] > 0.8                 # "a ring of possible places"
assert PF_SPREAD[-1] < 0.3 and PF_ERR[-1] < 0.3                             # "collapses onto the robot"


# ---------------------------------------------------------------------------------------------------- drawing helpers
def room(origin, s):
    """The 10 m square room drawn `s` scene units per metre, centred on `origin`, and the map `at` from metres."""
    def at(p):
        return origin + s * np.array([p[0] - 5.0, p[1] - 5.0, 0.0])

    wall = Square(side_length=10 * s, color=FAINT, stroke_width=2).move_to(origin)
    return wall, at


def stars(at):
    return VGroup(*[Star(n=5, outer_radius=0.17, color=INK, fill_opacity=1, stroke_width=0).move_to(at(l))
                    for l in LANDMARKS])


def robot_glyph(pos, theta, color, r=0.15, hollow=False):
    """A round robot with a tick for its heading."""
    body = Circle(radius=r, color=color, stroke_width=3).move_to(pos)
    body.set_fill(BG_C if hollow else color, 0 if hollow else 1)
    nose = Line(pos, pos + 2.0 * r * np.array([np.cos(theta), np.sin(theta), 0.0]), color=color, stroke_width=4)
    return VGroup(body, nose)


def polyline(points, color, width=3):
    m = VMobject(color=color, stroke_width=width)
    m.set_points_as_corners([np.asarray(p, float) for p in points])
    return m


def sight_lines(at, pose, measurements):
    """One line per landmark from the robot; only those being measured are visible."""
    seen = {i for i, _ in measurements}
    return VGroup(*[Line(at(pose), at(l), color=INK, stroke_width=2).set_stroke(opacity=0.8 if i in seen else 0.0)
                    for i, l in enumerate(LANDMARKS)])


class Part11(R101Scene):
    def construct(self):
        title_card(self, 11)
        self.hook()
        self.corridor()
        self.kalman()
        self.gain()
        self.ekf()
        self.particles()
        end_act(self)
        with self.say("A robot never knows where it is. It predicts, which widens its belief, and it measures, "
                      "which narrows it again.") as tr:
            takeaway(self, "Predict widens the belief. Measure narrows it.", keep=[self.header],
                     hold=max(2.0, tr.duration - 1.2))
        with self.say("Estimation turns raw sensing into something a planner can use. But all of this assumed a "
                      "map. In the next part, the robot has to build the map as well."):
            loop_outro(self, 11)

    # ------------------------------------------------------------------------------------- hook
    def hook(self):
        origin, s = np.array([-3.0, -0.3, 0.0]), 0.62
        wall, at = room(origin, s)

        def stage(k):
            k = max(int(k), 1)
            return VGroup(polyline([at(p) for p in X_DEAD[:k + 1]], EST_C), polyline([at(p) for p in X_HOOK[:k + 1]], REF_C),
                          robot_glyph(at(X_DEAD[k]), X_DEAD[k, 2], EST_C), robot_glyph(at(X_HOOK[k]), X_HOOK[k, 2], REF_C))

        drawn = stage(1)
        rows = VGroup(*[VGroup(Dot(radius=0.13, color=c), T(text, size=32, color=c)).arrange(RIGHT, buff=0.25)
                        for c, text in [(REF_C, "where the robot is"), (EST_C, "where it thinks it is")]])
        rows.arrange(DOWN, buff=0.4, aligned_edge=LEFT).move_to([3.5, 1.6, 0])
        with self.say("So far, apart from a simple average in part one, every controller in this course was told "
                      "exactly where the robot is. A real robot is told nothing. It can count its own wheel turns, "
                      "but wheels slip, and the small errors add up.") as tr:
            self.play(FadeIn(wall), FadeIn(drawn), FadeIn(rows[0]), run_time=1.2)
            k_mid = int(0.35 * K_GAP)
            self.play(rebuild(drawn, lambda al: stage(1 + al * (k_mid - 1)), rate_func=linear),
                      run_time=max(2.0, tr.get_remaining_duration() - 10.0))
            self.play(FadeIn(rows[1]), run_time=0.6)
            self.play(rebuild(drawn, lambda al: stage(k_mid + al * (K_GAP - k_mid)), rate_func=linear),
                      run_time=max(2.0, tr.get_remaining_duration()))
        a, b = at(X_HOOK[K_GAP]), at(X_DEAD[K_GAP])
        gap = DoubleArrow(a, b, buff=0.2, color=EMPH, stroke_width=4, tip_length=0.18)
        gap_tag = T(f"{DRIFT[K_GAP]:.1f} m apart", size=30, color=EMPH).next_to(rows, DOWN, buff=0.6)
        question = fit(T("How can a robot know where it is?", size=38, color=LIT_C), 5.8).next_to(gap_tag, DOWN, buff=0.9)
        with self.say("A little later, the robot is here, and it thinks it is there. So how can a robot know "
                      "where it is?") as tr:
            self.play(Indicate(drawn[3], color=INK, scale_factor=1.6), run_time=1.2)
            self.play(Indicate(drawn[2], color=INK, scale_factor=1.6), run_time=1.2)
            self.play(GrowFromCenter(gap), FadeIn(gap_tag), run_time=0.8)
            self.wait(max(0.1, tr.get_remaining_duration() - 2.2))
            self.play(Write(question), run_time=1.5)
        self.wait(0.8)
        end_act(self)

    # ------------------------------------------------------------------------------------- act 1: a belief in a corridor
    def corridor(self):
        W, y_cell, base, S = 0.6, -2.75, -2.3, 7.0

        def cx(i):
            return (i - (N_CELLS - 1) / 2) * W

        cells = VGroup()
        for i in range(N_CELLS):
            c = Square(side_length=0.92 * W).move_to([cx(i), y_cell, 0])
            c.set_stroke(EMPH if DOORS[i] else FAINT, 2).set_fill(EMPH if DOORS[i] else FAINT, 0.6 if DOORS[i] else 0.3)
            cells.add(c)
        key = VGroup(Square(side_length=0.35).set_stroke(EMPH, 2).set_fill(EMPH, 0.6), T("door", size=28, color=EMPH))
        key.arrange(RIGHT, buff=0.2).move_to([5.4, 3.0, 0])

        def bars(b):
            g = VGroup()
            for i, p in enumerate(b):
                h = max(S * p, 0.03)
                g.add(Rectangle(width=0.42, height=h).set_stroke(width=0).set_fill(EST_C, 0.95).move_to([cx(i), base + h / 2, 0]))
            return g

        def blend(b0, b1, **kw):
            return rebuild(belief, lambda al: bars((1 - al) * b0 + al * b1), **kw)

        def slid(b, al):
            """The bars of b moved `al` of a cell to the right.  The corridor is a loop, so the part of the last bar
            that passes the right end comes back in at the left end; nothing is drawn outside the corridor."""
            g, left, right = VGroup(), cx(0) - W / 2, cx(N_CELLS - 1) + W / 2
            for i, p in enumerate(list(b) + [b[-1]]):              # one extra bar: the last one, re-entering
                h = max(S * p, 0.03)
                c = cx(i if i < N_CELLS else -1) + al * W
                lo, hi = max(c - 0.21, left), min(c + 0.21, right)
                g.add(Rectangle(width=max(hi - lo, 1e-3), height=h).set_stroke(width=0)
                      .set_fill(EST_C, 0.95 if hi - lo > 0.01 else 0.0).move_to([(lo + hi) / 2, base + h / 2, 0]))
            return g

        def move(b, run_time):
            """The robot moves one cell to the right, and the belief b slides with it, round the loop."""
            moving = slid(b, 0.0)
            belief.set_fill(opacity=0.0)                             # hidden, not removed: its bars may be on stage on their own
            self.add(moving)
            self.play(robot.animate.shift(W * RIGHT), rebuild(moving, lambda al: slid(b, al)), run_time=run_time)
            belief.become(bars(np.roll(b, 1)))                       # the slid bars, back in the 20-bar structure
            self.remove(moving)

        belief = bars(B[0])
        robot = Dot([cx(ROBOT_CELLS[0]), y_cell, 0], radius=0.16, color=INK)
        belief_tag = T("belief", size=30, color=EST_C).move_to([-5.5, -0.4, 0])
        caption = {k: fit(T(text, size=36, color=EMPH), 9.0).move_to([0, 2.4, 0]) for k, text in
                   [("update", "update: multiply by what the sensor says"), ("predict", "predict: shift, and blur"),
                    ("both", "moving blurs the belief, measuring sharpens it")]}
        says = {z: T(f"sensor: {'door' if z else 'wall'}", size=34).move_to([0, 1.5, 0]) for z in (True, False)}

        with self.say("The honest answer is that it cannot know. It can only hold a belief: a probability for every "
                      "place it might be. Here is a robot in a corridor with four doors. At first, it could be "
                      "anywhere.") as tr:
            self.play(FadeIn(cells), FadeIn(key), run_time=1.0)
            self.wait(max(0.1, tr.get_remaining_duration() - 9.0))
            self.play(LaggedStart(*[GrowFromEdge(r, DOWN) for r in belief], lag_ratio=0.03), FadeIn(belief_tag), run_time=2.0)
            self.wait(max(0.1, tr.get_remaining_duration() - 5.5))
            self.play(FadeIn(robot, scale=2), run_time=0.8)
            self.play(LaggedStart(*[Indicate(cells[i], color=EMPH, scale_factor=1.3) for i in np.flatnonzero(DOORS)],
                                  lag_ratio=0.25), run_time=1.8)
        with self.say("Its sensor says: door. So the belief rises at every door, and falls everywhere else. This "
                      "is the update step: multiply by how well each place explains the measurement.") as tr:
            self.play(FadeIn(says[True], shift=0.2 * UP), run_time=0.8)
            self.wait(0.6)
            self.play(blend(B[0], B[1]), run_time=2.5)
            self.wait(max(0.1, tr.get_remaining_duration() - 4.5))
            self.play(FadeIn(caption["update"]), run_time=1.0)
        with self.say("Then the robot moves one cell to the right. The belief moves with it, and because wheels "
                      "slip, it also spreads out. This is the predict step.") as tr:
            self.play(FadeOut(says[True]), FadeOut(caption["update"]), run_time=0.5)
            move(B[1], 2.0)
            self.wait(max(0.1, tr.get_remaining_duration() - 5.0))
            self.play(blend(np.roll(B[1], 1), B[2]), run_time=2.2)
            self.play(FadeIn(caption["predict"]), run_time=0.8)
        with self.say("It senses a door again. Only one of the four peaks has moved onto a door, and that one "
                      "grows. Moving blurs the belief, measuring sharpens it. Every estimator in robotics repeats "
                      "these two steps.") as tr:
            self.play(FadeOut(caption["predict"]), FadeIn(says[True], shift=0.2 * UP), run_time=0.8)
            self.wait(0.8)
            self.play(blend(B[2], B[3]), run_time=2.5)
            self.play(Indicate(belief[5], color=INK, scale_factor=1.1), run_time=1.0)
            self.wait(max(0.1, tr.get_remaining_duration() - 6.6))
            self.play(FadeOut(says[True]), FadeIn(caption["both"]), run_time=0.8)
            move(B[3], 1.2)
            self.play(blend(np.roll(B[3], 1), B[4]), run_time=1.2)
            self.play(FadeIn(says[False]), run_time=0.5)
            self.play(blend(B[4], B[5]), run_time=1.5)
        self.wait(0.6)
        end_act(self)

    # ------------------------------------------------------------------------------------- act 2: the Kalman filter
    AX_Y, HS = -1.9, 2.6                                 # height of the position axis, and scene units per unit of density

    def bell(self, mu, var, color, fill=0.0, width=4):
        """A bell curve of mean `mu` and variance `var` standing on the position axis."""
        sd = np.sqrt(var)
        xs = np.clip(np.linspace(mu - 4 * sd, mu + 4 * sd, 81), -6.4, 6.4)
        pdf = np.exp(-(xs - mu) ** 2 / (2 * var)) / np.sqrt(2 * np.pi * var)
        curve = polyline([[x, self.AX_Y + self.HS * p, 0] for x, p in zip(xs, pdf)], color, width)
        return curve.set_fill(color, fill)

    def kalman(self):
        axis = Line([-6.4, self.AX_Y, 0], [6.4, self.AX_Y, 0], color=MUTED, stroke_width=2)
        axis_tag = T("position", size=26, color=MUTED).move_to([5.7, self.AX_Y - 0.35, 0])
        belief = self.bell(MU_0[0], P_0[0, 0], EST_C, fill=0.35)
        center = Dot([MU_0[0], self.AX_Y, 0], radius=0.09, color=EST_C)
        center_tag = T("centre", size=28, color=EST_C).next_to(center, DOWN, buff=0.2)
        half = self.AX_Y + self.HS * 0.6 / np.sqrt(2 * np.pi * P_0[0, 0])       # the curve's height one sigma out
        sd0 = np.sqrt(P_0[0, 0])
        width = DoubleArrow([MU_0[0] - sd0, half, 0], [MU_0[0] + sd0, half, 0], buff=0, color=INK, stroke_width=3, tip_length=0.15)
        width_tag = T("width", size=28).next_to(width, UP, buff=0.9)
        cells = VGroup(*[Rectangle(width=0.3, height=max(5.0 * q, 0.03)).set_stroke(width=0).set_fill(EST_C, 0.95)
                         .move_to([MU_0[0] + 0.4 * (i - 6), self.AX_Y + max(5.0 * q, 0.03) / 2, 0]) for i, q in enumerate(B[5])])
        count = T(f"{N_CELLS} numbers", size=34, color=MUTED).move_to([2.6, 0.2, 0])       # clear of the curve's own labels
        two = T("2 numbers", size=34, color=MUTED).move_to(count)
        with self.say("Storing a probability for every place is expensive. So assume the belief is a bell curve, and "
                      "only two numbers are needed: where its centre is, and how wide it is.") as tr:
            self.play(FadeIn(axis), FadeIn(axis_tag), FadeIn(cells), FadeIn(count), run_time=1.0)
            self.wait(max(0.1, tr.get_remaining_duration() - 8.0))
            self.play(FadeOut(cells), FadeOut(count), FadeIn(belief), FadeIn(two), run_time=1.5)
            self.wait(max(0.1, tr.get_remaining_duration() - 4.0))
            self.play(FadeIn(center, scale=2), FadeIn(center_tag), run_time=1.0)
            self.wait(max(0.1, tr.get_remaining_duration() - 1.6))
            self.play(GrowFromCenter(width), FadeIn(width_tag), run_time=1.0)

        predict_tag = T("predict", size=38, color=EMPH).move_to([-4.6, 2.3, 0])
        with self.say("Predict: the robot moves, so the curve shifts, and it gets wider.") as tr:
            self.play(FadeOut(VGroup(center, center_tag, width, width_tag, two)), FadeIn(predict_tag), run_time=0.8)
            self.play(rebuild(belief, lambda al: self.bell((1 - al) * MU_0[0] + al * MU_PRED[0], P_0[0, 0], EST_C, fill=0.35)),
                      run_time=1.6)
            self.play(rebuild(belief, lambda al: self.bell(MU_PRED[0], (1 - al) * P_0[0, 0] + al * P_PRED[0, 0], EST_C, fill=0.35)),
                      run_time=max(1.0, tr.get_remaining_duration()))

        mu_post, var_post, _ = fuse(SIGMA_Z)
        sensor = self.bell(Z_KF[0], SIGMA_Z**2, INK)
        sensor_tag = T("sensor", size=30).move_to([Z_KF[0] + 1.5, self.AX_Y + self.HS * 0.57 + 0.1, 0])
        prediction = self.bell(MU_PRED[0], P_PRED[0, 0], EST_C, width=3).set_stroke(opacity=0.55)
        prediction_tag = T("prediction", size=30, color=EST_C).move_to([MU_PRED[0] - 1.9, self.AX_Y + 1.05, 0])
        posterior = self.bell(mu_post, var_post, EST_C, fill=0.5)
        update_tag = T("update", size=38, color=EMPH).move_to(predict_tag)
        name = T("the Kalman filter", size=40, color=EMPH).move_to([-3.9, 1.3, 0])
        with self.say("Update: the sensor reports a position, with its own uncertainty. Multiply the two curves, "
                      "and the result is again a bell curve, narrower than both. This is the Kalman filter.") as tr:
            self.play(FadeOut(predict_tag), FadeIn(update_tag), run_time=0.6)
            self.play(Create(sensor), FadeIn(sensor_tag), run_time=1.5)
            self.wait(max(0.1, tr.get_remaining_duration() - 7.0))
            self.add(prediction)
            self.play(belief.animate.set_fill(opacity=0.0).set_stroke(opacity=0.0), FadeIn(prediction_tag),
                      FadeIn(posterior), run_time=2.0)
            self.remove(belief)
            self.wait(max(0.1, tr.get_remaining_duration() - 1.8))
            self.play(Write(name), run_time=1.2)
        self.kf = dict(sensor=sensor, sensor_tag=sensor_tag, posterior=posterior, name=name, update_tag=update_tag,
                       prediction_tag=prediction_tag)

    def gain(self):
        kf = self.kf
        y_gauge = self.AX_Y - 0.5
        a, b = MU_PRED[0], Z_KF[0]
        gauge = VGroup(Line([a, y_gauge, 0], [b, y_gauge, 0], color=INK, stroke_width=3),
                       *[Line([x, y_gauge - 0.12, 0], [x, y_gauge + 0.12, 0], color=INK, stroke_width=3) for x in (a, b)],
                       *[DashedLine([x, self.AX_Y, 0], [x, y_gauge + 0.12, 0], color=MUTED, stroke_width=2) for x in (a, b)])
        ends = VGroup(T("prediction", size=28, color=EST_C).move_to([a - 0.15, y_gauge - 0.5, 0], aligned_edge=RIGHT),
                      T("sensor", size=28).move_to([b + 0.15, y_gauge - 0.5, 0], aligned_edge=LEFT))

        def pointer(mu):
            return Triangle(color=EMPH).set_fill(EMPH, 1).scale(0.14).move_to([mu, y_gauge - 0.22, 0])

        def live(sigma_z):
            mu, var, _ = fuse(sigma_z)
            return VGroup(self.bell(Z_KF[0], sigma_z**2, INK), self.bell(mu, var, EST_C, fill=0.5), pointer(mu))

        group = VGroup(kf["sensor"], kf["posterior"], pointer(fuse(SIGMA_Z)[0]))
        readout = VGroup(T("Kalman gain", size=34, color=EMPH), DecimalNumber(fuse(SIGMA_Z)[2], num_decimal_places=2, font_size=56, color=EMPH))
        readout.arrange(DOWN, buff=0.25).move_to([-4.3, 1.6, 0])

        def sweep(s0, s1, run_time):
            sig = lambda al: np.exp((1 - al) * np.log(s0) + al * np.log(s1))
            self.play(rebuild(group, lambda al: live(sig(al))),
                      UpdateFromAlphaFunc(readout[1], lambda m, al: m.set_value(fuse(sig(al))[2]).next_to(readout[0], DOWN, buff=0.25)),
                      run_time=run_time)

        with self.say("Where does the new centre land? Between the prediction and the measurement, and how far "
                      "across is a single number, the Kalman gain. With a precise sensor the gain is near one, and "
                      "the estimate jumps to the measurement. With a poor sensor it is near zero, and the estimate "
                      "stays with the prediction. The gain is a dial for trust.") as tr:
            self.play(FadeOut(kf["name"]), FadeOut(kf["update_tag"]), FadeOut(kf["sensor_tag"]),
                      FadeOut(kf["prediction_tag"]), run_time=0.6)              # the gauge's ends carry the two names
            self.play(Create(gauge), FadeIn(ends), FadeIn(group[2], scale=2), run_time=1.6)
            self.wait(max(0.1, tr.get_remaining_duration() - 17.5))
            self.play(FadeIn(readout), run_time=1.0)
            self.wait(max(0.1, tr.get_remaining_duration() - 15.0))
            sweep(SIGMA_Z, SIGMA_SHARP, 3.0)
            self.wait(max(0.1, tr.get_remaining_duration() - 9.5))
            sweep(SIGMA_SHARP, SIGMA_POOR, 4.5)
            self.wait(max(0.1, tr.get_remaining_duration() - 2.6))
            sweep(SIGMA_POOR, SIGMA_Z, 2.0)
        self.wait(0.6)
        end_act(self)

    # ------------------------------------------------------------------------------------- act 3: the extended Kalman filter
    def ekf(self):
        origin, s = np.array([-3.0, -0.3, 0.0]), 0.62
        wall, at = room(origin, s)
        marks = stars(at)
        circle = np.column_stack([np.cos(np.linspace(0, TAU, 41)), np.sin(np.linspace(0, TAU, 41))])
        fine_circle = np.column_stack([np.cos(np.linspace(0, TAU, 91)), np.sin(np.linspace(0, TAU, 91))])

        def ellipse(mean, cov, n_sigma=3.0):
            values, vectors = np.linalg.eigh(cov)
            pts = mean + n_sigma * circle @ (vectors * np.sqrt(values)).T
            return polyline([at(p) for p in pts], EST_C, 3).set_fill(EST_C, 0.3)

        def stage(k):
            k = int(k)
            pose = X_EKF[k + 1]
            # the sensor's reach, cut off at the walls (no landmark lies outside the room, and the stage ends there)
            reach = polyline([at(p) for p in np.clip(pose[:2] + EKF_RANGE * fine_circle, 0.0, 10.0)], FAINT, 2)
            return VGroup(reach, polyline([at(p) for p in X_EKF[:k + 2]], REF_C, 2), sight_lines(at, pose, Z_EKF[k]),
                          robot_glyph(at(pose), pose[2], REF_C, r=0.08), ellipse(EKF_MU[k, :2], EKF_P[k, :2, :2]),
                          Dot(at(EKF_MU[k]), radius=0.04, color=EST_C))

        # the sensor, drawn once at a step where a landmark is clearly off to one side
        k = K_EXAMPLE
        pose, (index, z) = X_EKF[k + 1], Z_EKF[k][0]
        p, lm = at(pose), at(LANDMARKS[index])
        ahead = np.array([np.cos(pose[2]), np.sin(pose[2]), 0.0])
        example = VGroup(polyline([at(q) for q in X_EKF[:k + 2]], REF_C, 2), robot_glyph(p, pose[2], REF_C, r=0.13))
        ray = Line(p, lm, color=INK, stroke_width=3)
        heading = DashedLine(p, p + 1.1 * ahead, color=MUTED, stroke_width=3)
        true_bearing = range_bearing(pose, LANDMARKS[index])[1]
        arc = Arc(radius=0.6, start_angle=pose[2], angle=true_bearing, arc_center=p, color=EMPH, stroke_width=4)
        mid = pose[2] + true_bearing / 2
        out = pose[2] - 0.5 * np.sign(true_bearing)             # just outside the wedge, on the heading's side
        bearing_tag = T("bearing", size=28, color=EMPH).move_to(p + 1.15 * np.array([np.cos(out), np.sin(out), 0.0]))
        side = np.array([-(lm - p)[1], (lm - p)[0], 0.0]) / np.linalg.norm(lm - p) * np.sign(true_bearing)
        range_tag = T("range", size=28).move_to(p + 0.55 * (lm - p) + 0.4 * side)
        notes = VGroup(T("the motion: an arc", size=32), T("the sensor: range and bearing", size=32),
                       T("extended Kalman filter:", size=34, color=EMPH),
                       VGroup(T("straighten each step,", size=30, color=EMPH), T("then predict and update", size=30, color=EMPH))
                       .arrange(DOWN, buff=0.15))
        notes.arrange(DOWN, buff=0.4).move_to([3.55, 0.4, 0])

        def tangent(j):
            """The straight line touching the drawn curve at pose j: through it, along the heading there."""
            j = int(round(j))
            q, d = at(X_EKF[j]), np.array([np.cos(X_EKF[j, 2]), np.sin(X_EKF[j, 2]), 0.0])
            return VGroup(Line(q - 0.8 * d, q + 0.8 * d, color=EMPH, stroke_width=4), Dot(q, radius=0.06, color=EMPH))

        straight = tangent(TANGENT_FROM)
        with self.say("A real robot drives in curves, and its sensor measures the distance and the direction to "
                      "landmarks. Nothing here is a straight line. So the extended Kalman filter approximates each "
                      "step by a straight line, and then does exactly the same thing.") as tr:
            self.play(FadeIn(wall), FadeIn(marks), FadeIn(example), FadeIn(notes[0]), run_time=1.5)
            self.wait(max(0.1, tr.get_remaining_duration() - 13.0))
            self.play(Create(ray), FadeIn(range_tag), run_time=1.2)
            self.play(Create(heading), Create(arc), FadeIn(bearing_tag), FadeIn(notes[1]), run_time=1.4)
            self.wait(max(0.1, tr.get_remaining_duration() - 8.9))
            # "Nothing here is a straight line": the curve, then the range and bearing, in turn
            self.play(ShowPassingFlash(example[0].copy().set_stroke(EMPH, width=6), time_width=0.4),
                      Indicate(notes[0], color=EMPH, scale_factor=1.08), run_time=1.0)
            self.play(*[Indicate(m, color=EMPH, scale_factor=1.15) for m in (range_tag, bearing_tag, arc)],
                      Indicate(notes[1], color=EMPH, scale_factor=1.04), run_time=1.0)   # 1.04: its right end stays at x <= 6.53
            self.wait(max(0.1, tr.get_remaining_duration() - 6.9))
            self.play(FadeIn(notes[2]), run_time=0.8)
            self.wait(max(0.1, tr.get_remaining_duration() - 5.6))
            # "approximates each step by a straight line": the tangent rides the curve, step by step, to the robot,
            # where it lies along the dashed heading
            self.play(FadeIn(straight), run_time=0.4)
            self.bring_to_back(straight)
            self.play(rebuild(straight, lambda al: tangent(TANGENT_FROM + al * (K_EXAMPLE + 1 - TANGENT_FROM))),
                      run_time=2.4)
            self.wait(max(0.1, tr.get_remaining_duration() - 2.7))
            self.play(FadeIn(notes[3]), run_time=1.0)
        rows = VGroup(VGroup(T("landmarks in range", size=32, color=MUTED), Integer(0, font_size=52)).arrange(DOWN, buff=0.2),
                      VGroup(T("position uncertainty", size=32, color=MUTED),
                             VGroup(DecimalNumber(EKF_SIGMA[0], num_decimal_places=2, font_size=52, color=EST_C),
                                    T("m", size=36, color=EST_C)).arrange(RIGHT, buff=0.15)).arrange(DOWN, buff=0.2))
        rows.arrange(DOWN, buff=0.9).move_to([3.55, 0.3, 0])
        drawn = stage(0)

        def numbers(m, al):
            k = int(al * (EKF_STEPS - 1))
            rows[0][1].set_value(EKF_SEEN[k]).next_to(rows[0][0], DOWN, buff=0.2)
            rows[1][1][0].set_value(EKF_SIGMA[k])
            rows[1][1].arrange(RIGHT, buff=0.15).next_to(rows[1][0], DOWN, buff=0.2)

        with self.say("Watch the ellipse: it is where the filter believes the robot is. With no landmark in range, "
                      "the robot can only predict, and the ellipse grows. The moment a landmark comes into range, "
                      "it shrinks. The belief breathes.") as tr:
            self.play(FadeOut(VGroup(example, ray, heading, arc, bearing_tag, range_tag, notes, straight)), run_time=0.6)
            self.play(FadeIn(drawn), FadeIn(rows), run_time=0.8)
            self.play(rebuild(drawn, lambda al: stage(al * (EKF_STEPS - 1)), rate_func=linear),
                      UpdateFromAlphaFunc(rows, numbers, rate_func=linear), run_time=max(8.0, tr.get_remaining_duration() + 1.5))
        self.wait(0.6)
        end_act(self)

    # ------------------------------------------------------------------------------------- act 4: particles
    def particles(self):
        origin, s = np.array([-3.0, -0.3, 0.0]), 0.62
        wall, at = room(origin, s)
        marks = stars(at)

        def stage(k):
            k = int(round(k))
            pose = X_PF[k]
            inside = np.all((CLOUDS[k] > 0.0) & (CLOUDS[k] < 10.0), axis=1)       # particles that left the room are not drawn
            dots = VGroup(*[Dot(at(q), radius=0.03, color=EST_C, fill_opacity=0.85 if ok else 0.0)
                            for q, ok in zip(CLOUDS[k], inside)])
            return VGroup(dots, sight_lines(at, pose, Z_PF[k - 1] if k > 0 else []), robot_glyph(at(pose), pose[2], REF_C, r=0.17, hollow=True))

        drawn = stage(0)
        lost = T("?", size=48, color=EMPH).next_to(drawn[2], UP, buff=0.2)
        notes = VGroup(T("particles:", size=34, color=EST_C), T("thousands of guesses of the pose", size=30, color=EST_C))
        notes.arrange(DOWN, buff=0.2).move_to([3.55, 2.0, 0])
        seen = VGroup(T("landmarks in range", size=32, color=MUTED), Integer(0, font_size=52)).arrange(DOWN, buff=0.2)
        seen.move_to([3.55, 0.2, 0])
        stage_tags = [fit(T(text, size=34, color=EMPH), 5.6).move_to([3.55, -1.6, 0])
                      for text in ("one landmark: a ring of places", "two landmarks: one place")]

        def run(k0, k1, run_time, *also):
            self.play(rebuild(drawn, lambda al: stage(k0 + al * (k1 - k0)), rate_func=linear),
                      UpdateFromAlphaFunc(seen[1], lambda m, al: m.set_value(PF_SEEN[max(int(round(k0 + al * (k1 - k0))) - 1, 0)])
                                          .next_to(seen[0], DOWN, buff=0.2), rate_func=linear), *also, run_time=run_time)

        # the reason for particles: a bell curve has one peak, and a belief can be a ring
        base_line = Line([1.0, 0.6, 0], [3.4, 0.6, 0], color=MUTED, stroke_width=2)
        peak = polyline([[2.2 + x, 0.6 + 1.5 * np.exp(-x**2 / (2 * 0.3**2)), 0] for x in np.linspace(-1.1, 1.1, 61)], EST_C, 4)
        ring = VGroup(*[Dot([5.0 + 0.8 * np.cos(a), 1.3 + 0.8 * np.sin(a), 0], radius=0.05, color=EST_C)
                        for a in np.linspace(0, TAU, 36, endpoint=False)])
        shapes = VGroup(VGroup(base_line, peak, T("one peak", size=30, color=EST_C).next_to(base_line, DOWN, buff=0.3)),
                        VGroup(ring, T("a ring", size=30, color=EST_C).next_to(ring, DOWN, buff=0.3)))
        shapes[1][1].set_y(shapes[0][2].get_y())

        with self.say("A bell curve has one peak, so it cannot take the shape of a ring. A cloud of samples can "
                      "take any shape. Here the robot wakes up with no idea where it is, and its belief is "
                      "thousands of guesses, called particles, spread over the whole room.") as tr:
            def until(fraction):                       # wait until about this fraction of the line has been spoken
                self.wait(max(0.1, tr.get_remaining_duration() - (1 - fraction) * tr.duration))

            self.play(FadeIn(wall), FadeIn(marks), FadeIn(drawn[2]), FadeIn(shapes[0]), run_time=1.2)
            until(0.2)
            self.play(LaggedStart(*[FadeIn(d, scale=2) for d in ring], lag_ratio=0.03), FadeIn(shapes[1][1]), run_time=1.2)
            until(0.33)
            self.play(Indicate(ring, color=EST_C, scale_factor=1.15), run_time=1.2)
            until(0.48)
            self.play(FadeOut(shapes), FadeIn(lost, shift=0.2 * UP), run_time=0.8)
            self.wait(max(0.1, tr.get_remaining_duration() - 4.2))
            self.play(LaggedStart(*[FadeIn(d) for d in drawn[0]], lag_ratio=0.004), FadeIn(notes), FadeOut(lost), run_time=3.0)
        self.add(drawn)
        with self.say("Every particle moves as the robot moves. When a landmark is seen, the particles that explain "
                      "the measurement survive and are copied, and the others die. One landmark leaves a ring of "
                      "possible places.") as tr:
            self.play(FadeIn(seen), run_time=0.5)
            run(0, K_ONE, 3.2)
            self.wait(max(0.1, tr.get_remaining_duration() - 6.5))
            run(K_ONE, K_RING + 1, 3.5)
            self.play(FadeIn(stage_tags[0]), run_time=0.8)
        with self.say("A second landmark, and the cloud collapses onto the robot. This is a particle filter.") as tr:
            run(K_RING + 1, K_TWO + 1, 0.7)                      # stage K_TWO + 1: the second landmark is measured
            quick = lambda t: smooth(min(1.0, 3.0 * t))         # the tags swap in the first half second of the run
            run(K_TWO + 1, K_TWO + 4, 1.5, FadeOut(stage_tags[0], rate_func=quick), FadeIn(stage_tags[1], rate_func=quick))
            run(K_TWO + 4, PF_STEPS, max(2.0, tr.get_remaining_duration() + 1.0))
        self.wait(0.8)
