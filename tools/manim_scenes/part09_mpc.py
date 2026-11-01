"""Part 9 - MPC and MPPI.

Hook: the iLQR plan of Part 8 played back, then played back with a nudge it cannot notice.  Act 1: the horizon
window sliding along time, a new plan from every measured state.  Act 2: one MPPI update, as a fan of sampled
futures coloured by cost, whose weights collapse onto the good ones as the temperature falls.  Act 3: MPPI on the
cart-pole: swing up, hold, a hard push, and the recovery.  Act 4: an arm and an obstacle with "touching costs 100"
in the cost: a gradient method with a line search stalls in front of the obstacle, MPPI goes round.

Everything drawn is simulated with r101.optimal when the scene renders, and the facts the narration states in words
are asserted below.
"""
from style import *
from r101.dynamics import CartPoleParams, cartpole_dynamics
from r101.geometry import wrap_angle
from r101.optimal import discretize, rollout, quadratic_cost, ilqr, mppi, mppi_weights

# ---- the cart-pole (Part 5's convention: theta = 0 upright, pi hanging; the bob is at (p - l sin, l cos))
DT, U_MAX, POLE = 0.02, 20.0, CartPoleParams().l
_RK4 = discretize(cartpole_dynamics, DT)


def step(X, U):
    """States (..., 4) and forces (..., 1) -> the states one time step later: the only thing the planners need."""
    return _RK4(X, U[..., 0])


def from_upright(X):
    return np.abs(wrap_angle(np.asarray(X)[..., 1]))


X_HANG, GOAL = np.array([0.0, np.pi, 0.0, 0.0]), np.zeros(4)

# ---- hook: the open-loop plan, with and without a nudge
N_PLAN, NUDGE, NUDGE_AT, PUSH_LEN = 100, 2.0, 40, 10
X_PLAN, U_PLAN, _ = ilqr(step, X_HANG, 0.1 * np.random.default_rng(0).normal(size=(N_PLAN, 1)),
                         np.diag([0.1, 0.1, 0.01, 0.01]), np.array([[0.01]]), np.diag([100.0, 500.0, 10.0, 10.0]), GOAL,
                         angle_indices=(1,), iters=200, u_limit=U_MAX)
N_OPEN = N_PLAN
X_OPEN = [X_HANG]
for _t in range(N_OPEN):                                        # the same forces; the world adds a nudge
    _u = (U_PLAN[_t] if _t < N_PLAN else np.zeros(1)) + (NUDGE if NUDGE_AT <= _t < NUDGE_AT + PUSH_LEN else 0.0)
    X_OPEN.append(step(X_OPEN[-1], _u))
X_OPEN = np.array(X_OPEN)
assert from_upright(X_PLAN[-1]) < 0.05                          # "play it back, and it works"
assert from_upright(X_OPEN[N_PLAN]) > 1.0                       # "the pole misses"
assert NUDGE < 0.25 * np.abs(U_PLAN).max()                      # "a small nudge": well below the plan's own forces

# ---- acts 1 and 3: MPPI in the receding-horizon loop, with a hard push while it balances
H, N, SIGMA, LAM = 50, 256, 4.0, 1.0                           # the notebook's settings and its run (9.5); N sampled plans
PUSH, PUSH_AT, N_RUN, T_FAN = 20.0, 160, 275, 18
T_WARM = 14                                                     # act 1 shows the warm start made at this step


def cost(X, U):
    return quadratic_cost(X, U, np.diag([1.0, 10.0, 0.1, 0.1]), np.array([[0.01]]), np.diag([10.0, 100.0, 1.0, 1.0]),
                          GOAL, (1,))


_rng, _x, _U = np.random.default_rng(1), X_HANG, np.zeros((H, 1))
X_RUN, PRED, U_BEFORE, U_AFTER = [_x], [], [], []
for _t in range(N_RUN + 1):
    U_BEFORE.append(_U)
    _U, _ = mppi(step, cost, _x, _U, N, SIGMA, LAM, _rng, u_limit=U_MAX)          # plan from the measured state
    U_AFTER.append(_U)
    PRED.append(from_upright(rollout(step, _x, _U)))                               # what this plan expects
    if _t < N_RUN:
        _x = step(_x, _U[0] + (PUSH if PUSH_AT <= _t < PUSH_AT + PUSH_LEN else 0.0))  # apply the first control only
        X_RUN.append(_x)
        _U = np.vstack([_U[1:], _U[-1:]])                                          # shift: the warm start
X_RUN, PRED = np.array(X_RUN), np.array(PRED)
ANG = from_upright(X_RUN)
assert ANG[100:PUSH_AT + 1].max() < 0.2                         # "swings the pole up and holds it"
assert PRED[PUSH_AT - 1].max() < 0.2                            # "the plan before the push expected the pole to stay up"
assert ANG[PUSH_AT:].max() > 1.5                                # "the world did something else"
assert ANG[-10:].max() < 0.25                                   # "swing up again"
assert np.array_equal(U_BEFORE[T_WARM + 1][:-1], U_AFTER[T_WARM][1:])   # "shifted by one step, it is the starting guess"
assert np.array_equal(U_BEFORE[T_WARM + 1][-1], U_AFTER[T_WARM][-1])    # the far end: the last force, repeated
BACK_UP = PUSH_AT + PUSH_LEN + int(np.argmax(ANG[PUSH_AT + PUSH_LEN:] < 0.2))   # the step the pole is near upright again
assert ANG[PUSH_AT + PUSH_LEN:BACK_UP].max() > 1.5              # it gets there by a second swing-up
FALLING = PUSH_AT + PUSH_LEN + int(np.argmax(ANG[PUSH_AT + PUSH_LEN:] > 2.0))   # the fall, shown up to 2 rad under "something else"
assert np.all(np.diff(ANG[PUSH_AT + PUSH_LEN:FALLING + 1]) > 0) and FALLING < BACK_UP   # still falling there

# ---- act 2: one MPPI update at one state of that run
X_NOW, U_NOM = X_RUN[T_FAN], U_BEFORE[T_FAN]
U_NEW, FAN = mppi(step, cost, X_NOW, U_NOM, N, SIGMA, LAM, np.random.default_rng(2), u_limit=U_MAX)
EPS = FAN["U"] - U_NOM
N_SHOWN = 64
SHOWN = np.argsort(FAN["costs"])[np.linspace(0, N - 1, N_SHOWN).astype(int)][::-1]     # expensive first, cheapest on top
GOODNESS = 1 - (FAN["costs"] - FAN["costs"].min()) / np.ptp(FAN["costs"])              # 1 = cheapest sample
LAM_HOT = 10000.0


def counted(lam):
    """Effective number of samples at temperature lam: 1 / sum of squared weights."""
    return 1.0 / np.sum(mppi_weights(FAN["costs"], lam) ** 2)


assert N >= 200                                                 # "hundreds of copies"
assert counted(LAM_HOT) > 0.95 * N and counted(LAM) < 10        # "the weight collapses onto the few best samples"

# ---- act 4: a kinematic two-link arm, an obstacle, and a cost with a collision indicator in it
ARM_L, ARM_DT, QD_MAX, HIT_COST = np.array([1.0, 1.0]), 0.05, 2.0, 100.0
OBSTACLE, RADIUS = np.array([1.25, 0.75]), 0.3
TARGET, Q_START = np.array([0.3, 1.6]), np.array([-0.3, 0.5])


def arm_step(Q, U):
    return Q + ARM_DT * U


def arm_points(Q):
    a, b = Q[..., 0], Q[..., 0] + Q[..., 1]
    elbow = ARM_L[0] * np.stack([np.cos(a), np.sin(a)], axis=-1)
    return elbow, elbow + ARM_L[1] * np.stack([np.cos(b), np.sin(b)], axis=-1)


def _segment_distance(a, b, c):
    ab = b - a
    s = np.clip(np.sum((c - a) * ab, axis=-1) / np.sum(ab * ab, axis=-1), 0.0, 1.0)
    return np.linalg.norm(a + s[..., None] * ab - c, axis=-1)


def collides(Q):
    elbow, tip = arm_points(Q)
    return (_segment_distance(np.zeros(2), elbow, OBSTACLE) < RADIUS) | (_segment_distance(elbow, tip, OBSTACLE) < RADIUS)


def reach_cost(X, U):
    d2 = np.sum((arm_points(X)[1] - TARGET) ** 2, axis=-1)
    return d2[..., :-1].sum(-1) + 10 * d2[..., -1] + HIT_COST * collides(X).sum(-1) + 0.01 * np.sum(U**2, axis=(-2, -1))


def _gradient(U, eps=1e-4):
    D = eps * np.eye(U.size).reshape(U.size, *U.shape)
    J = reach_cost(rollout(arm_step, Q_START, np.concatenate([U + D, U - D])), np.concatenate([U + D, U - D]))
    return ((J[:U.size] - J[U.size:]) / (2 * eps)).reshape(U.shape)


def _plan_cost(U):
    return reach_cost(rollout(arm_step, Q_START, U), U)


def _clearance(Q):
    """Smallest distance from either link to the obstacle's edge, over a trajectory."""
    elbow, tip = arm_points(Q)
    return min(_segment_distance(np.zeros(2), elbow, OBSTACLE).min(), _segment_distance(elbow, tip, OBSTACLE).min()) - RADIUS


_U, GD_STEPS, GD_STALLED = np.zeros((80, 2)), 0, False
for _ in range(200):                                            # gradient descent on the whole plan, same cost (notebook 9.6)
    _g = _gradient(_U)                                          # the slope of the true cost
    for _alpha in 0.01 * 0.5 ** np.arange(30):                  # backtracking: try a step, then ever smaller ones
        _try = np.clip(_U - _alpha * _g, -QD_MAX, QD_MAX)
        if _plan_cost(_try) < _plan_cost(_U) - 1e-4 * _alpha * np.sum(_g * _g):   # accept if the cost falls enough
            break
    else:                                                       # no step size lowers the cost: the method stops
        GD_STALLED = True
        break
    _U, GD_STEPS = _try, GD_STEPS + 1
Q_GD = rollout(arm_step, Q_START, _U)
_rng, _q, _U, Q_MPPI = np.random.default_rng(0), Q_START, np.zeros((30, 2)), [Q_START]
for _ in range(120):
    _U, _ = mppi(arm_step, reach_cost, _q, _U, 256, 1.0, 10.0, _rng, u_limit=QD_MAX)
    _q = arm_step(_q, _U[0])
    Q_MPPI.append(_q)
    _U = np.vstack([_U[1:], _U[-1:]])
Q_MPPI = np.array(Q_MPPI)
HITS_GD, HITS_MPPI = np.cumsum(collides(Q_GD)), np.cumsum(collides(Q_MPPI))
_miss = lambda Q: np.linalg.norm(arm_points(Q[-1])[1] - TARGET)
GD_MISS = _miss(Q_GD)
assert GD_STALLED and GD_STEPS < 20                             # "and there it stops"
assert HITS_GD[-1] == 0 and _clearance(Q_GD) < 1e-3             # "until the arm reaches the edge of the obstacle" (and never enters it)
assert GD_MISS > 1.0                                            # "far from the star"
assert HITS_MPPI[-1] == 0 and _miss(Q_MPPI) < 0.1               # "slips past, and reaches the star"


# --------------------------------------------------------------------------------------------------- drawing
def polyline(points, color=INK, stroke_width=4, opacity=1.0):
    return VMobject(color=color, stroke_width=stroke_width, stroke_opacity=opacity).set_points_as_corners(points)


def until(scene, tr, t):
    """Wait until `t` seconds into the clip that `tr` tracks (the times of the words named beside each call were
    read off the cached clips with Whisper)."""
    gap = t - (tr.duration - tr.get_remaining_duration())
    if gap > 1 / 30:
        scene.wait(gap)


def in_turn(t0, t1, total):
    """Rate function for one of several highlights played in a single `play` of length `total`: there and back
    between `t0` and `t1` seconds into it, at rest before and after."""
    return lambda a: there_and_back(float(np.clip((a * total - t0) / (t1 - t0), 0.0, 1.0)))


NUDGE_ARROW = (np.array([-0.6, 0.42, 0.0]), np.array([0.25, 0.42, 0.0]))      # the hook's nudge: just above the cart


def cartpole(x, origin, s, push=False, above=False):
    """The cart-pole at state x: cart, pole, bob and (visible only with `push`) an arrow shoving the cart to the
    right, drawn on its left; with `above` the arrow is a short one just above the cart (clear of a bob that hangs
    to the left and of whatever lies ahead of the cart)."""
    c = origin + s * x[0] * RIGHT
    tip = c + s * POLE * np.array([-np.sin(x[1]), np.cos(x[1]), 0.0])
    cart = RoundedRectangle(corner_radius=0.06, width=0.7, height=0.36).set_fill(FAINT, 1).set_stroke(LINK_C, 3).move_to(c)
    pole = Line(c, tip, color=Q_C, stroke_width=7)
    bob = Dot(tip, radius=0.13, color=Q_C)
    ends = (c + NUDGE_ARROW[0], c + NUDGE_ARROW[1]) if above else (c + 1.6 * LEFT, c + 0.4 * LEFT)
    shove = Arrow(*ends, buff=0, color=F_C, stroke_width=7, tip_length=0.25, max_tip_length_to_length_ratio=0.3,
                  max_stroke_width_to_length_ratio=6.0 / np.linalg.norm(ends[1] - ends[0]))    # 6 wide, long or short
    shove.set_opacity(1.0 if push else 0.0)
    return VGroup(shove, pole, cart, bob)


def track(origin, half):
    return Line(origin + half * LEFT, origin + half * RIGHT, color=MUTED, stroke_width=3)


class Timeline:
    """Axes for "angle from upright against time": `at(t, angle)` gives the screen point."""

    def __init__(self, corner, width, height, t0, t1):
        self.corner, self.w, self.h, self.t0, self.t1 = np.array(corner, float), width, height, t0, t1
        x_axis = Line(self.at(t0, 0), self.at(t1, 0), color=MUTED, stroke_width=3)
        y_axis = Line(self.at(t0, 0), self.at(t0, np.pi), color=MUTED, stroke_width=3)
        top = DashedLine(self.at(t0, np.pi), self.at(t1, np.pi), color=FAINT, stroke_width=2)
        tags = VGroup(label("hanging", size=26).next_to(self.at(t0, np.pi), LEFT, buff=0.2),
                      label("upright", size=26).next_to(self.at(t0, 0), LEFT, buff=0.2),
                      label("time", size=26).next_to(self.at(t1, 0), DOWN, buff=0.2).shift(0.4 * LEFT))
        self.frame = VGroup(x_axis, y_axis, top, tags)

    def at(self, t, angle):
        return self.corner + np.array([self.w * (t - self.t0) / (self.t1 - self.t0), self.h * angle / np.pi, 0.0])

    def state(self, k, k0=0):
        """What is known at step k: the past (blue), now (dot), the horizon window and the plan's prediction (dots)."""
        k = int(round(k))
        past = polyline([self.at(j * DT, ANG[j]) for j in range(k0, max(k, k0 + 1) + 1)], color=Q_C, stroke_width=6)
        window = Rectangle(width=self.w * H * DT / (self.t1 - self.t0), height=self.h, stroke_width=2, color=EMPH)
        window.set_fill(EMPH, 0.13).move_to(self.at((k + H / 2) * DT, np.pi / 2))
        pred = VGroup(*[Dot(self.at((k + j) * DT, PRED[k][j]), radius=0.04, color=INK) for j in range(2, H + 1, 2)])
        now = Dot(self.at(k * DT, ANG[k]), radius=0.1, color=INK)
        return VGroup(window, past, pred, now)


class Part09(R101Scene):
    def construct(self):
        title_card(self, 9)
        self.hook()
        self.horizon()
        self.sampling()
        self.push()
        self.obstacle()
        end_act(self)
        with self.say("Plan a short way ahead, act on the first step, and look again: re-planning turns even rough "
                      "guesses into a controller.") as tr:
            self.takeaway_over_window(tr)
        with self.say("That fills in planning and control in the loop, and it closes notebook 2. Next, we plan "
                      "paths through a cluttered world."):
            outro = loop_outro(self, 9)        # the shared helper returns 6 s in, already past "we plan paths"
            self.play(outro[1].boxes["plan"].animate(rate_func=there_and_back).scale(1.15), run_time=1.2)

    # ------------------------------------------------------------------------------------- takeaway
    def takeaway_over_window(self, tr):
        """The takeaway line above act 1's horizon window, sliding again along the swing-up: the window and the
        plan's prediction come in with "plan a short way ahead", and the window slides from "act on the first
        step" on.  Timed like `takeaway`: in for 1 s, out for 1 s, gone 0.8 s after the narration ends."""
        text = fit(T("Plan a little, act a little, look, and plan again.", size=36, color=LIT_C)).move_to([0, 2.3, 0])
        tl = Timeline([-2.6, -2.6, 0], 6.6, 3.2, 0.0, (100 + H) * DT + 0.1)
        view = tl.state(0)
        self.play(FadeIn(text, shift=0.2 * UP), FadeIn(tl.frame), FadeIn(view), run_time=1.0)
        until(self, tr, 1.7)                                                           # "act on the first step"
        self.play(rebuild(view, lambda al: tl.state(al * 100), rate_func=linear),
                  run_time=max(3.0, tr.get_remaining_duration() - 0.2))
        self.play(FadeOut(text), FadeOut(tl.frame), FadeOut(view), run_time=1.0)
        self.remove(text, tl.frame, view)

    # ------------------------------------------------------------------------------------- hook
    def hook(self):
        origin = np.array([0.0, 0.2, 0.0])
        s = min(2.4, 5.0 / max(np.abs(X_PLAN[:, 0]).max(), np.abs(X_OPEN[:, 0]).max()))
        rail = track(origin, 6.0)
        pole = cartpole(X_PLAN[0], origin, s)

        # the plan, drawn as what it is: one force per time step
        left, base, width, gain = -3.5, -2.1, 7.0, 0.7 / np.abs(U_PLAN).max()
        bar_x = lambda t: left + width * (t + 0.5) / N_PLAN
        bars = VGroup(*[Line([bar_x(t), base, 0], [bar_x(t), base + gain * U_PLAN[t, 0], 0], color=F_C, stroke_width=4)
                        for t in range(N_PLAN)])
        zero = Line([left, base, 0], [left + width, base, 0], color=MUTED, stroke_width=2)
        bars_tag = label("the plan: one force for every time step", size=28).move_to([0, base - 1.05, 0])
        cursor = Line([bar_x(0), base - 0.75, 0], [bar_x(0), base + 0.75, 0], color=INK, stroke_width=3)

        def play_back(X, steps, run_time, nudge=False):
            return [rebuild(pole, lambda al: cartpole(X[int(round(al * steps))], origin, s, above=True,
                                                      push=nudge and NUDGE_AT <= int(round(al * steps)) < NUDGE_AT + PUSH_LEN),
                            rate_func=linear, run_time=run_time),
                    UpdateFromAlphaFunc(cursor, lambda m, al: m.set_x(bar_x(min(al * steps, N_PLAN - 1))), rate_func=linear,
                                        run_time=run_time)]

        with self.say("In the last part, iLQR gave us a plan: a list of forces that swings the pole up. Play it back, "
                      "and it works.") as tr:
            self.play(FadeIn(rail), FadeIn(pole), run_time=0.8)
            self.play(Create(zero), LaggedStart(*[Create(b) for b in bars], lag_ratio=0.02), FadeIn(bars_tag), run_time=1.6)
            self.add(cursor)
            self.play(*play_back(X_PLAN, N_PLAN, max(3.0, tr.get_remaining_duration() - 0.3)))
        goal = cartpole(X_PLAN[-1], origin, s).set_color(FAINT)      # where the plan ended, left as a ghost
        goal[0].set_opacity(0)
        goal_tag = label("where the plan ends", size=26).next_to(goal[3], UP, buff=0.2)
        nudge_tag = label(f"a nudge of {NUDGE:.0f} N", size=28, color=F_C)
        nudge_tag.next_to(origin + s * X_OPEN[NUDGE_AT, 0] * RIGHT + NUDGE_ARROW[0], LEFT, buff=0.3)   # left of the arrow's tail, above the bob's path
        with self.say("Now play it again, and this time give the cart a small nudge on the way. The plan cannot "
                      "notice. It keeps pushing as if nothing had happened, and the pole misses.") as tr:
            self.add(goal)
            self.bring_to_back(goal)
            self.play(pole.animate.become(cartpole(X_OPEN[0], origin, s)), cursor.animate.set_x(bar_x(0)),
                      FadeIn(goal_tag), run_time=0.8)
            total = max(6.0, tr.get_remaining_duration() - 0.2)
            first = total * NUDGE_AT / N_OPEN
            self.play(*play_back(X_OPEN[:NUDGE_AT + 1], NUDGE_AT, first))
            self.add(nudge_tag)
            rest = X_OPEN[NUDGE_AT:]
            self.play(rebuild(pole, lambda al: cartpole(rest[int(round(al * (N_OPEN - NUDGE_AT)))], origin, s, above=True,
                                                        push=int(round(al * (N_OPEN - NUDGE_AT))) < PUSH_LEN),
                              rate_func=linear),
                      UpdateFromAlphaFunc(cursor, lambda m, al: m.set_x(bar_x(min(NUDGE_AT + al * (N_OPEN - NUDGE_AT), N_PLAN - 1))),
                                          rate_func=linear), run_time=total - first)
        question = fit(T("What should a robot do when the world disagrees with its plan?", size=40, color=LIT_C), 12.5)
        question.move_to([0, 2.75, 0])
        with self.say("So what should a robot do when the world disagrees with its plan?") as tr:
            self.play(Write(question), run_time=2.0)
            self.wait(max(0.1, tr.get_remaining_duration()))
        self.wait(0.6)
        end_act(self)

    # ------------------------------------------------------------------------------------- act 1: the sliding window
    def horizon(self):
        tl = Timeline([-5.05, -2.2, 0], 6.6, 4.2, 0.0, (100 + H) * DT + 0.1)
        view = tl.state(0)
        now_tag = label("now", size=28, color=INK).next_to(view[3], UP, buff=0.2)
        window_tag = T("the horizon", size=30, color=EMPH).next_to(view[0], DOWN, buff=0.2)
        steps = VGroup(T("1.  measure the state", size=32), T("2.  plan over the horizon", size=32),
                       T("3.  apply the first control", size=32), T("and again", size=32, color=MUTED))
        fit(steps.arrange(DOWN, buff=0.45, aligned_edge=LEFT), 4.5).move_to([4.25, 0.3, 0])

        def slide(k0, k1, **kw):
            return rebuild(view, lambda al: tl.state(k0 + al * (k1 - k0)), rate_func=linear, **kw)

        with self.say("The answer is to stop trusting the plan. Measure where you are. Then plan only a short way "
                      "ahead: this window is the horizon.") as tr:
            self.play(FadeIn(tl.frame), run_time=1.0)
            self.wait(max(0.1, tr.get_remaining_duration() - 6.3))
            self.play(FadeIn(view[3], scale=2), FadeIn(now_tag), FadeIn(steps[0]), run_time=1.2)
            self.wait(0.8)
            self.play(FadeIn(view[0]), FadeIn(window_tag), LaggedStart(*[FadeIn(d) for d in view[2]], lag_ratio=0.05),
                      FadeIn(steps[1]), run_time=2.2)
            self.add(view)
        with self.say("Apply the first control of that plan, and throw the rest away. Then measure again, and plan "
                      "again, from the state you are really in.") as tr:
            self.play(FadeOut(now_tag), FadeOut(window_tag), FadeIn(steps[2]), run_time=0.8)
            for k in range(3):                                   # three single steps, slowly: act, measure, re-plan
                self.play(slide(k, k + 1), run_time=0.7)
                self.wait(0.5)
            self.play(FadeIn(steps[3]), slide(3, T_WARM), run_time=max(2.0, tr.get_remaining_duration()))

        # the warm start: the plan just made, as one force per step; its first force is used, the rest move up one.
        # Only its first HEAD and last TAIL steps are drawn, with the middle elided, so that the bars are wide enough
        # for the shift by one step to be seen.
        HEAD, TAIL, GAP = 14, 4, 1.6                              # bars at each end, and the gap between them, in slots
        strip_left, strip_right = 1.8, 6.5
        dx = (strip_right - strip_left) / (HEAD + GAP + TAIL)     # one step of the plan
        slot_x = lambda i: strip_left + dx * (i + 0.5 + (GAP if i >= HEAD else 0))     # slots 0..HEAD-1, then the tail's
        U_old, U_warm = U_AFTER[T_WARM][:, 0], U_BEFORE[T_WARM + 1][:, 0]
        shown = np.r_[U_old[:HEAD + 1], U_old[H - TAIL:]]
        gain = 1.1 / U_MAX                                        # a force of 20 N is a bar 1.1 tall
        strip_label = label("the plan: one force per step", size=26).move_to([(strip_left + strip_right) / 2, -1.5, 0])
        strip_y = strip_label.get_bottom()[1] - 0.2 - gain * max(0.0, shown.max())     # the bars' zero line
        bottom = strip_y - gain * max(0.0, -shown.min())

        def bar(u, i):
            return Rectangle(width=0.62 * dx, height=max(gain * abs(u), 1e-3), stroke_width=0).set_fill(F_C, 1).move_to(
                [slot_x(i), strip_y + gain * u / 2, 0])

        head = VGroup(*[bar(U_old[j], j) for j in range(HEAD)])                      # steps 0 .. HEAD-1
        tail = VGroup(*[bar(U_old[H - TAIL + i], HEAD + i) for i in range(TAIL)])    # steps H-TAIL .. H-1
        incoming = bar(U_old[HEAD], HEAD - 1)                     # step HEAD, out of the elided middle into the last head slot
        warm_end = bar(U_warm[-1], HEAD + TAIL - 1)               # the far end of the warm start: the last force, repeated
        strip = VGroup(Line([strip_left, strip_y, 0], [strip_left + dx * HEAD, strip_y, 0], color=MUTED, stroke_width=2),
                       Line([strip_left + dx * (HEAD + GAP), strip_y, 0], [strip_right, strip_y, 0], color=MUTED, stroke_width=2),
                       VGroup(*[Dot([strip_left + dx * (HEAD + GAP / 2) + 0.14 * d, strip_y, 0], radius=0.035, color=MUTED)
                                for d in (-1, 0, 1)]),
                       strip_label)
        used_tag = label("applied", size=26).next_to([strip_left, bottom, 0], DOWN, buff=0.15, aligned_edge=LEFT)
        end_tag = label("repeated", size=26).next_to([strip_right, bottom, 0], DOWN, buff=0.15, aligned_edge=RIGHT)
        assert used_tag.get_bottom()[1] > -3.5 and strip_label.get_top()[1] < steps.get_bottom()[1] - 0.25   # safe area, air
        with self.say("And the old plan is not wasted: shifted by one step, it is the starting guess for the next "
                      "one.") as tr:
            self.play(FadeIn(strip), FadeIn(head), FadeIn(tail), run_time=0.8)
            self.play(head[0].animate.set_fill(INK), FadeIn(used_tag), run_time=0.5)     # the force that is applied
            self.play(FadeOut(head[0], shift=0.3 * DOWN), *[b.animate.shift(dx * LEFT) for b in head[1:]],
                      FadeIn(incoming, shift=dx * LEFT), FadeOut(tail[0], shift=dx * LEFT),
                      *[b.animate.shift(dx * LEFT) for b in tail[1:]], run_time=1.2)
            self.play(FadeIn(warm_end), FadeIn(end_tag), run_time=0.8)                    # in place: a negative bar stays below zero
            self.play(slide(T_WARM, 40), run_time=max(1.5, tr.get_remaining_duration()))
        old = VGroup(*head[1:], incoming, *tail[1:])              # what is left on the strip: the warm start but its end
        name = T("model-predictive control (MPC)", size=38, color=EMPH).move_to([0.6, -3.15, 0])
        with self.say("The window slides forward with time. Each plan on its own is open loop. But every plan "
                      "starts from a fresh measurement, and that makes the whole thing feedback. This is model "
                      "predictive control, MPC for short.") as tr:
            self.play(FadeOut(strip), *[FadeOut(b) for b in old], FadeOut(warm_end), FadeOut(used_tag),
                      FadeOut(end_tag), run_time=0.6)
            self.play(slide(40, 100), run_time=max(4.0, tr.get_remaining_duration() - 3.6))
            self.play(Indicate(steps[0], color=EMPH, scale_factor=1.08), run_time=1.4)
            self.play(Write(name), run_time=1.6)
        self.wait(0.8)
        end_act(self)

    # ------------------------------------------------------------------------------------- act 2: one MPPI update
    def sampling(self):
        tl = Timeline([-5.05, -2.5, 0], 5.6, 4.6, 0.0, H * DT)
        ahead = label("time ahead", size=26).next_to(tl.at(H * DT, 0), DOWN, buff=0.2).shift(0.7 * LEFT)
        frame = VGroup(*tl.frame[:3], tl.frame[3][0], tl.frame[3][1], ahead)
        times = DT * np.arange(H + 1)
        curve = lambda X, **kw: polyline([tl.at(t, a) for t, a in zip(times, from_upright(X))], **kw)
        nominal = curve(rollout(step, X_NOW, U_NOM), color=INK, stroke_width=6)
        nominal_tag = label("the current plan", size=28, color=INK).move_to(tl.at(0.68, 2.3))
        shade = lambda k: interpolate_color(FAINT, EMPH, GOODNESS[k] ** 2)

        def fan(lam=None, coloured=True):
            """The shown samples; with `lam`, each one's opacity and width follow its MPPI weight."""
            w = np.ones(N) if lam is None else mppi_weights(FAN["costs"], lam) / mppi_weights(FAN["costs"], lam).max()
            return VGroup(*[curve(FAN["X"][k], color=shade(k) if coloured else MUTED, stroke_width=1.5 + 3.5 * w[k] * (lam is not None),
                                  opacity=0.07 + 0.93 * w[k]) for k in SHOWN])

        samples = fan(coloured=False)
        copies_tag = T(f"{N} noisy copies of the plan", size=32).move_to([3.7, 2.4, 0])
        box = VGroup(T("next states  =  step(states, controls)", size=28, color=EMPH),
                     label(f"{N} states in, {N} states out, in one call", size=26)).arrange(DOWN, buff=0.2)
        fit(box, 5.4).move_to([3.7, 1.2, 0])                   # the plot ends at x = 0.4; this column is 1.0 to 6.4

        with self.say("Planning at every step has to be fast. So here is a planner that is almost embarrassingly "
                      "simple. Take the current plan, and make hundreds of copies, each with random noise added to "
                      "its forces.") as tr:
            self.play(Create(VGroup(*frame[:3])), LaggedStart(*[FadeIn(m) for m in frame[3:]], lag_ratio=0.3),
                      run_time=1.4)                                                    # "planning at every step has to be fast"
            until(self, tr, 2.8)                                                       # "so here is a planner ..."
            self.play(Create(nominal), run_time=3.0)
            until(self, tr, 6.6)                                                       # "take the current plan"
            self.play(FadeIn(nominal_tag), Indicate(nominal, color=EMPH, scale_factor=1.0), run_time=1.0)
            self.wait(max(0.1, tr.get_remaining_duration() - 4.8))                    # "and make hundreds of copies"
            self.play(FadeOut(nominal_tag), FadeIn(copies_tag), run_time=0.6)
            self.play(LaggedStart(*[Create(c) for c in samples], lag_ratio=0.03), run_time=3.6)
        with self.say("Simulate every copy with the model. All that takes is one function, which steps a whole batch "
                      "of states forward at once.") as tr:
            self.play(FadeIn(box, shift=0.2 * UP), run_time=1.2)
            self.play(Indicate(box[0], color=INK, scale_factor=1.05), run_time=max(1.0, tr.get_remaining_duration() - 0.3))
        legend = VGroup(VGroup(Line(ORIGIN, 0.7 * RIGHT, color=EMPH, stroke_width=6), label("cheap", size=28, color=INK)).arrange(RIGHT, buff=0.2),
                        VGroup(Line(ORIGIN, 0.7 * RIGHT, color=FAINT, stroke_width=6), label("expensive", size=28, color=INK)).arrange(RIGHT, buff=0.2))
        legend.arrange(RIGHT, buff=0.6).move_to([3.7, 0.0, 0])
        with self.say("Score each future with the cost. The bright ones are cheap.") as tr:
            self.play(samples.animate.become(fan()), FadeIn(legend), run_time=1.5)
            self.wait(max(0.1, tr.get_remaining_duration()))

        rule = MathTex(r"\text{weight} \;\propto\; \exp\!\left(-\,\frac{\text{cost}}{\text{temperature}}\right)", font_size=40)
        fit(rule, 5.3).move_to([3.7, -0.85, 0])                 # full-size words: no exponent smaller than the text
        knob = Line([2.0, -2.1, 0], [5.4, -2.1, 0], color=MUTED, stroke_width=4)
        knob_tags = VGroup(label("cold", size=26).next_to(knob, LEFT, buff=0.2), label("hot", size=26).next_to(knob, RIGHT, buff=0.2))
        knob_name = label("temperature", size=28, color=INK).next_to(knob, UP, buff=0.25)
        handle = Dot(knob.get_end(), radius=0.13, color=EMPH)
        count = VGroup(label("samples that count:", size=28, color=INK), Integer(int(round(counted(LAM_HOT))), font_size=44, color=EMPH))
        count.arrange(RIGHT, buff=0.3).move_to([3.5, -3.0, 0])
        lam_at = lambda al: LAM_HOT * (LAM / LAM_HOT) ** al       # the temperature falls on a log scale
        with self.say("Now give each copy a weight. The cheaper its future, the larger its weight, and a number "
                      "called the temperature sets how sharply the weights fall off. Turn it down, and the weight "
                      "collapses onto the few best samples.") as tr:
            self.play(FadeOut(box), FadeOut(copies_tag), Write(rule), run_time=1.6)
            self.play(samples.animate.become(fan(LAM_HOT)), FadeIn(knob), FadeIn(knob_tags), FadeIn(knob_name), FadeIn(handle),
                      FadeIn(count), run_time=1.4)
            self.wait(max(0.1, tr.get_remaining_duration() - 6.5))
            self.play(rebuild(samples, lambda al: fan(lam_at(al)), rate_func=linear),
                      UpdateFromAlphaFunc(handle, lambda m, al: m.move_to(knob.point_from_proportion(1 - al)), rate_func=linear),
                      UpdateFromAlphaFunc(count[1], lambda m, al: m.set_value(int(round(counted(lam_at(al)))))
                                          .next_to(count[0], RIGHT, buff=0.3), rate_func=linear), run_time=5.5)
        with self.say("If you come from reinforcement learning, you have seen this before: it is a softmax over "
                      "returns.") as tr:
            self.play(Indicate(rule, color=EMPH, scale_factor=1.05), run_time=max(1.0, tr.get_remaining_duration() - 0.2))
        updated = curve(rollout(step, X_NOW, U_NEW), color=INK, stroke_width=6)
        name = T("MPPI", size=44, color=EMPH).move_to([-2.2, 2.95, 0])
        new_tag = fit(label("the new plan: the weighted average", size=28, color=INK), 6.5).next_to(name, RIGHT, buff=0.5)
        with self.say("The new plan is the weighted average of all the copies. Sample, weigh, average, and repeat at "
                      "every step. That is MPPI.") as tr:
            self.play(nominal.animate.set_stroke(MUTED, 3, 0.6), run_time=0.6)
            self.play(Create(updated), FadeIn(new_tag), run_time=2.0)
            until(self, tr, 3.7)                          # "sample, weigh, average": the samples, the rule, the new plan
            self.play(samples.animate(rate_func=in_turn(0.0, 0.8, 1.8)).set_stroke(opacity=0.8),
                      Indicate(rule, color=EMPH, scale_factor=1.05, rate_func=in_turn(0.35, 1.15, 1.8)),
                      Indicate(updated, color=EMPH, scale_factor=1.0, rate_func=in_turn(0.95, 1.8, 1.8)),
                      Indicate(new_tag, color=EMPH, scale_factor=1.08, rate_func=in_turn(0.95, 1.8, 1.8)), run_time=1.8)
            self.wait(max(0.1, tr.get_remaining_duration() - 2.0))                    # "that is MPPI"
            self.play(Write(name), run_time=1.2)
        self.wait(0.8)
        end_act(self)

    # ------------------------------------------------------------------------------------- act 3: the push
    def push(self):
        origin = np.array([0.0, 1.5, 0.0])
        s = min(2.0, 5.2 / np.abs(X_RUN[:, 0]).max())
        rail = track(origin, 6.2)
        pushed = lambda k: PUSH_AT <= k < PUSH_AT + PUSH_LEN
        pole = cartpole(X_RUN[0], origin, s)
        tl = Timeline([-5.0, -2.85, 0], 11.0, 2.3, 0.0, (N_RUN + H) * DT)
        view = tl.state(0)
        band = Rectangle(width=tl.w * PUSH_LEN * DT / (tl.t1 - tl.t0), height=tl.h, stroke_width=0).set_fill(F_C, 0.45)
        band.move_to(tl.at((PUSH_AT + PUSH_LEN / 2) * DT, np.pi / 2))
        band_tag = label(f"a push of {PUSH:.0f} N", size=28, color=F_C).next_to(band, UP, buff=0.15)
        ghost = VGroup(*[Dot(tl.at((PUSH_AT - 1 + j) * DT, PRED[PUSH_AT - 1][j]), radius=0.045, color=EMPH) for j in range(2, H + 1, 2)])
        ghost_tag = label("what the plan expected", size=26, color=EMPH).next_to(ghost, DOWN, buff=0.2)

        def run(k0, k1, run_time):
            at = lambda al: int(round(k0 + al * (k1 - k0)))
            self.play(rebuild(pole, lambda al: cartpole(X_RUN[at(al)], origin, s, push=pushed(at(al))), rate_func=linear),
                      rebuild(view, lambda al: tl.state(at(al)), rate_func=linear), run_time=run_time)

        with self.say("Here it is on the cart-pole, starting from a plan of all zeros. It swings the pole up, and "
                      "holds it.") as tr:
            self.play(FadeIn(rail), FadeIn(pole), FadeIn(tl.frame), FadeIn(view), run_time=1.0)
            run(0, PUSH_AT - 12, max(4.0, tr.get_remaining_duration()))
        with self.say("Now a hard shove. The plan made just before the push expected the pole to stay up. The "
                      "world did something else.") as tr:
            run(PUSH_AT - 12, PUSH_AT - 1, 0.8)
            self.play(FadeIn(band), FadeIn(band_tag), run_time=0.5)
            run(PUSH_AT - 1, PUSH_AT + PUSH_LEN, 1.4)
            self.play(FadeIn(ghost), FadeIn(ghost_tag), run_time=0.8)
            run(PUSH_AT + PUSH_LEN, FALLING, max(0.5, tr.get_remaining_duration()))            # the first steps of the fall
        with self.say("There is no recovery mode. The next plan simply starts from where the pole really is. And "
                      "from there, the best thing to do is to swing up again.") as tr:
            run(FALLING, BACK_UP, max(5.0, tr.get_remaining_duration() - 1.5))                 # the rest of the fall, the swing-up
            run(BACK_UP, N_RUN, 1.5)                                                           # then it holds again
        self.wait(1.0)
        end_act(self)

    # ------------------------------------------------------------------------------------- act 4: the obstacle
    def obstacle(self):
        s = 1.6
        bases = [np.array([-5.2, -1.3, 0.0]), np.array([1.6, -1.3, 0.0])]
        runs, hits = [Q_GD, Q_MPPI], [HITS_GD, HITS_MPPI]
        names = ["following the gradient", "MPPI"]

        def world(base):
            p = lambda xy: base + s * np.array([xy[0], xy[1], 0.0])
            rock = Circle(radius=s * RADIUS).set_fill(MUTED, 0.45).set_stroke(MUTED, 3).move_to(p(OBSTACLE))
            star = Star(n=5, outer_radius=0.24).set_fill(X_C, 1).set_stroke(X_C, 1).move_to(p(TARGET))
            return VGroup(rock, star), p

        def arm(i, k):
            """Station i at step k of its run: the arm (its links orange while it touches the obstacle) and the tip's trail."""
            Q, (_, p) = runs[i], worlds[i]
            k = int(round(k))
            a = planar_arm(Q[k], ARM_L, base=bases[i], scale=s)
            if collides(Q[k]):
                a.links.set_color(EMPH)
            trail = polyline([p(t) for t in arm_points(Q[:max(k, 1) + 1])[1]], color=X_C, stroke_width=3,
                             opacity=1.0 if k > 0 else 0.0)      # no trail before the run starts
            return VGroup(trail, a)

        worlds = [world(b) for b in bases]
        arms = [arm(i, 0) for i in range(2)]
        titles = [T(n, size=34).move_to(b + np.array([1.5, 4.05, 0])) for n, b in zip(names, bases)]
        counters = []
        for b in bases:
            row = VGroup(label("steps in contact:", size=28, color=INK), Integer(0, font_size=44, color=EMPH)).arrange(RIGHT, buff=0.3)
            counters.append(row.move_to(b + np.array([1.5, 3.35, 0])))
        cost_line = VGroup(T("cost  =  (distance to the star)²  +  effort", size=30),       # reach_cost, as in the notebook's 9.6
                           T(f"+  {HIT_COST:.0f} for every step in contact", size=30, color=EMPH))
        fit(cost_line.arrange(RIGHT, buff=0.3), 12.8).move_to([0, -3.1, 0])

        # the collision term on its own: a step, with nothing in between
        o, half, h = np.array([-0.6, 2.25, 0.0]), 2.0, 0.9
        jump = VGroup(Line(o + [-half, -h / 2, 0], o + [half, -h / 2, 0], color=MUTED, stroke_width=3),
                      Line(o + [-half, h / 2, 0], o + [0, h / 2, 0], color=EMPH, stroke_width=6),
                      Line(o + [0, -h / 2, 0], o + [half, -h / 2, 0], color=EMPH, stroke_width=6),
                      DashedLine(o + [0, -h / 2, 0], o + [0, h / 2, 0], color=EMPH, stroke_width=3))
        jump.add(label(f"{HIT_COST:.0f}", size=26).next_to(jump[1], LEFT, buff=0.2),
                 label("0", size=26).next_to(jump[2], RIGHT, buff=0.2),
                 label("touching", size=26).next_to(o + [-half / 2, -h / 2, 0], DOWN, buff=0.15),
                 label("not touching", size=26).next_to(o + [half / 2, -h / 2, 0], DOWN, buff=0.15),
                 label("cost of one step", size=28, color=INK).next_to(o + [0, h / 2, 0], UP, buff=0.25))
        stall_tag = label(f"stopped {GD_MISS:.1f} m from the star", size=28, color=INK).move_to(bases[0] + np.array([1.5, -1.05, 0]))

        def sweep(i, run_time):
            last = len(runs[i]) - 1
            self.play(rebuild(arms[i], lambda al: arm(i, al * last), rate_func=linear),
                      UpdateFromAlphaFunc(counters[i][1], lambda m, al: m.set_value(hits[i][int(round(al * last))])
                                          .next_to(counters[i][0], RIGHT, buff=0.3), rate_func=linear), run_time=run_time)

        with self.say("Sampling has one more advantage. This arm must reach the star, and the cost adds a large "
                      "penalty for every moment it touches the obstacle. Touching or not touching: there is no "
                      "slope in between.") as tr:
            self.play(*[FadeIn(w[0]) for w in worlds], *[FadeIn(a) for a in arms], run_time=1.2)
            until(self, tr, 2.6)                                                       # "this arm must reach the star"
            self.play(*[Indicate(w[0][1], color=X_C, scale_factor=1.6) for w in worlds], run_time=1.2)
            until(self, tr, 4.4)                                                       # "and the cost"
            self.play(FadeIn(cost_line[0]), run_time=0.8)
            self.play(FadeIn(cost_line[1]), run_time=0.8)                              # "adds a large penalty"
            until(self, tr, 6.6)                                                       # "every moment it touches the obstacle"
            self.play(*[Indicate(w[0][0], color=EMPH, scale_factor=1.15) for w in worlds], run_time=1.4)
            until(self, tr, 9.0)
            self.play(FadeIn(jump), run_time=1.0)                                      # "touching or not touching"
            self.wait(max(0.1, tr.get_remaining_duration()))
        with self.say("A gradient method feels only slopes. It follows the distance to the star until the arm reaches "
                      "the edge of the obstacle. Any useful step closer would cost a hundred, and no slope points round, so there it "
                      "stops.") as tr:
            self.play(FadeOut(jump), run_time=0.6)
            self.play(FadeIn(titles[0]), FadeIn(counters[0]), run_time=0.8)
            sweep(0, max(3.0, tr.get_remaining_duration() - 2.2))
            self.play(FadeIn(stall_tag), run_time=0.8)
            self.wait(max(0.1, tr.get_remaining_duration()))
        with self.say("MPPI does not need a slope. Some of its samples collide and some do not, and the ones that do "
                      "not are cheaper. So the arm folds, slips past, and reaches the star.") as tr:
            self.play(FadeIn(titles[1]), FadeIn(counters[1]), run_time=0.8)
            sweep(1, max(5.0, tr.get_remaining_duration() - 0.2))
        self.wait(1.0)
