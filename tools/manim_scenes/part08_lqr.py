"""Part 8 - optimal control: LQR and iLQR.

Hook: the cart-pole falls, and a feedback law for it needs four gains.  Act 1: say what you want as a cost; two
costs give two controllers, each with computed gains.  Act 2: the cost-to-go as a bowl, stepped backwards in time
with Bellman's equation until the bowl and the gain stop changing; the same recursion on the cart-pole's four
gains.  Act 3: LQR balancing the real cart-pole, failing from a large lean, and the map of starts it recovers
from.  Act 4: iLQR bending a do-nothing plan into a swing-up, which LQR then catches.

Everything drawn is computed by r101.dynamics and r101.optimal when the scene renders.  The facts the narration
states in words are asserted below, so the script cannot drift from the mathematics.
"""
from style import *
from r101.dynamics import CartPoleParams, cartpole_dynamics
from r101.optimal import discretize, linearize, lqr_finite, lqr_infinite, state_error, ilqr

DT, U_MAX = 0.02, 20.0                       # control step (s) and the motor's force limit (N), as in the notebook
POLE = CartPoleParams().l                    # pole length (m)
_F = discretize(cartpole_dynamics, DT)


def STEP(x, u):
    """One step of the cart-pole; controls carry a trailing axis of size 1."""
    return _F(x, u[..., 0])


def closed_loop(K, x0, steps):
    """The nonlinear cart-pole under u = -K x clipped to the force limit; x0 (4,) or a batch (G, 4)."""
    X, U = [np.asarray(x0, dtype=float)], []
    for _ in range(steps):
        U.append(np.clip(-X[-1] @ K.T, -U_MAX, U_MAX))
        X.append(STEP(X[-1], U[-1]))
    return np.stack(X, axis=-2), np.stack(U, axis=-2)


def lean(theta0):
    """A start at rest at the origin with the pole leaning by theta0 (radians)."""
    return np.array([0.0, theta0, 0.0, 0.0])


# ---- Hook: free fall from a small lean
X_FALL = closed_loop(np.zeros((1, 4)), lean(np.deg2rad(2.0)), 75)[0]
T_FALL = DT * np.argmax(np.abs(X_FALL[:, 1]) > np.pi / 2)
assert 0.7 < T_FALL < 1.3                                         # "falls over in about a second"
N_FALL = int(np.argmax(np.abs(X_FALL[:, 1]) > np.deg2rad(115)))   # the fall is shown until the pole is well past horizontal

# ---- Act 1 and Act 3: LQR about upright
A_UP, B_UP = linearize(STEP, np.zeros(4), np.zeros(1))
Q_BAL = np.diag([1.0, 10.0, 0.1, 0.1])
R_CHEAP, R_MID, R_DEAR = 0.01, 0.1, 1.0
K_CHEAP, K_LQR, K_DEAR = (lqr_infinite(A_UP, B_UP, Q_BAL, np.array([[r]]))[0] for r in (R_CHEAP, R_MID, R_DEAR))
X_CHEAP, U_CHEAP = closed_loop(K_CHEAP, lean(0.25), 225)
X_DEAR, U_DEAR = closed_loop(K_DEAR, lean(0.25), 225)


def settled(X):
    """Seconds until the cart is back within 5 cm of the origin for good."""
    return DT * (np.nonzero(np.abs(X[:, 0]) > 0.05)[0].max() + 1)


assert np.abs(U_CHEAP).max() > 2 * np.abs(U_DEAR).max()           # cheap force: "it pushes hard"
assert settled(X_CHEAP) < 0.6 * settled(X_DEAR)                   # "and is done quickly"; dear force: "gentle and slow"

# ---- Act 2: the scalar problem of the notebook, x' = a x + b u, cost ½ (q x² + r u²), stepped back from the end
A1, B1, Q1, R1 = np.array([[1.05]]), np.array([[0.1]]), np.array([[1.0]]), np.array([[0.1]])
N1 = 20
K1, P1 = lqr_finite(A1, B1, Q1, R1, Q1, N1)
BACK = [0, 1, 2, 3, 5, 10, 20]                                    # steps before the end at which a bowl is drawn
CURV = [P1[N1 - n, 0, 0] for n in BACK]                           # curvature of each bowl
GAIN = [K1[N1 - n, 0, 0] for n in BACK[1:]]                       # the gain of the step that leads to each bowl
assert all(b > a for a, b in zip(CURV, CURV[1:]))                 # "a little steeper"
assert CURV[-1] - CURV[-2] < 0.01 * CURV[-1] and GAIN[-1] - GAIN[-2] < 0.01 * GAIN[-1]   # "stops changing"

N4 = 400
K4, _ = lqr_finite(A_UP, B_UP, Q_BAL, np.array([[R_MID]]), Q_BAL, N4)
assert np.abs(K4[0] - K_LQR).max() < 0.02                     # stepped back far enough, the gains are LQR's

# ---- Act 3: how far the linear model can be trusted (the free fall of the notebook's 8.3), then two starts and the map
_real = _lin = lean(np.deg2rad(1.0))
ANGLE_GOOD = None
while ANGLE_GOOD is None:
    _real, _lin = STEP(_real, np.zeros(1)), A_UP @ _lin
    if abs(_lin[1] - _real[1]) > 0.01 * abs(_real[1]):
        ANGLE_GOOD = _real[1]                                     # the pole's angle when the two first differ by 1 %
LEAN_OK = 0.25                                                    # the notebook's balance experiment (8.4), in radians
LEAN_OK_DEG = np.rad2deg(LEAN_OK)
assert LEAN_OK == 0.25 and round(LEAN_OK_DEG) == 14              # "a quarter of a radian, about fourteen degrees"
assert LEAN_OK < ANGLE_GOOD < np.deg2rad(60)                      # that lean is inside, sixty degrees is outside

X_OK, U_OK = closed_loop(K_LQR, lean(LEAN_OK), 175)
X_BAD, U_BAD = closed_loop(K_LQR, lean(np.deg2rad(60.0)), 150)
assert np.abs(X_OK[-1]).max() < 0.05 and np.abs(X_BAD[-1, 1]) > np.pi      # a quarter of a radian: back; sixty: lost
N_BAD = int(np.argmax(np.abs(X_BAD[:, 0]) > 1.05))               # show the failure until the cart leaves the rail drawn

ANGLES, RATES = np.deg2rad(np.linspace(-90, 90, 61)), np.linspace(-6, 6, 61)
_TH, _RATE = np.meshgrid(ANGLES, RATES)
_ends = closed_loop(K_LQR, np.stack([0 * _TH, _TH, 0 * _TH, _RATE], axis=-1).reshape(-1, 4), 500)[0][:, -1]
RECOVERED = (np.abs(_ends).max(axis=1) < 0.05).reshape(_TH.shape)          # [rate, angle]
BAND = [np.nonzero(col)[0] for col in RECOVERED.T]                          # recovered rate indices, per angle
assert all(len(b) > 0 and b[-1] - b[0] + 1 == len(b) for b in BAND)         # one band: "inside ... outside"

# ---- Act 4: iLQR swing-up from the plan "do nothing", then the LQR catch
N_SWING = 100
X_DOWN, X_GOAL = np.array([0.0, np.pi, 0.0, 0.0]), np.zeros(4)
X_SWING, U_SWING, INFO = ilqr(STEP, X_DOWN, np.zeros((N_SWING, 1)), np.diag([0.1, 0.1, 0.01, 0.01]), np.array([[0.01]]),
                              np.diag([100.0, 500.0, 10.0, 10.0]), X_GOAL, angle_indices=(1,), iters=200, tol=1e-3, u_limit=U_MAX)
COSTS, HISTORY = np.array(INFO["costs"]), INFO["X_history"]
assert INFO["converged"] and np.all(np.diff(COSTS) <= 0)
assert abs(np.rad2deg(state_error(X_SWING[-1], X_GOAL, (1,))[1])) < 2            # "the pole arrives upright"
assert np.abs(X_SWING[:, 0]).max() > 0.5 and abs(X_SWING[-1, 0]) < 0.05          # "drive away" and come back
_x, X_CATCH, U_CATCH = X_SWING[-1], [X_SWING[-1]], []
for _ in range(150):
    U_CATCH.append(np.clip(-K_LQR @ state_error(_x, X_GOAL, (1,)), -U_MAX, U_MAX))
    _x = STEP(_x, U_CATCH[-1])
    X_CATCH.append(_x)
X_CATCH, U_CATCH = np.array(X_CATCH), np.array(U_CATCH)
assert np.abs(state_error(X_CATCH, X_GOAL, (1,))[:, 1]).max() < np.deg2rad(3)    # "LQR takes over and holds"
THETA_DEG = [np.rad2deg(X[:, 1]) for X in HISTORY]                               # pole angle along every accepted plan
assert min(t.min() for t in THETA_DEG) > -30 and max(t.max() for t in THETA_DEG) < 400   # all fit the plot drawn


def cartpole(x, u, origin, s, drop=0.2):
    """The cart-pole at state x, drawn at `s` scene units per metre around `origin` (where p = 0 on the rail).
    The red bar, `drop` metres below the rail, is the force u (25 N per metre), starting under the cart."""
    c = origin + s * x[0] * RIGHT
    tip = c + s * POLE * np.array([-np.sin(x[1]), np.cos(x[1]), 0.0])           # positive theta leans to the left
    cart = RoundedRectangle(width=0.34 * s, height=0.15 * s, corner_radius=0.03 * s).move_to(c)
    cart.set_fill(FAINT, 1).set_stroke(MUTED, 2)
    pole = Line(c, tip, color=LINK_C, stroke_width=6)
    start = c + drop * s * DOWN
    bar = Line(start, start + (s * float(u) / 25 + 1e-3) * RIGHT, color=F_C, stroke_width=9)
    return VGroup(bar, cart, pole, Dot(c, radius=0.05, color=INK), Dot(tip, radius=0.12, color=Q_C))


def rail(origin, s, half=1.25):
    """The rail, `half` metres to each side of `origin`, with a tick at p = 0."""
    return VGroup(Line(origin + s * half * LEFT, origin + s * half * RIGHT, color=MUTED, stroke_width=2),
                  Line(origin + 0.1 * UP, origin + 0.1 * DOWN, color=MUTED, stroke_width=2))


def play_rollout(scene, mob, X, U, origin, s, run_time, drop=0.2, also=()):
    """Animate `mob` (from `cartpole`) along the states X and forces U at constant speed."""
    last = len(U)

    def build(alpha):
        i = int(round(alpha * last))
        return cartpole(X[i], U[min(i, last - 1), 0], origin, s, drop)

    scene.play(rebuild(mob, build, rate_func=linear), *also, run_time=run_time)


def bowl(curvature, centre, half_width=0.62, unit=0.45, color=INK):
    """The parabola ½ c x² for x in [-1.5, 1.5], drawn around `centre` (its lowest point), with a faint base line."""
    xs = np.linspace(-1.5, 1.5, 41)
    curve = VMobject(color=color, stroke_width=4)
    curve.set_points_smoothly([centre + np.array([half_width * x / 1.5, unit * 0.5 * curvature * x * x, 0]) for x in xs])
    base = Line(centre + half_width * LEFT, centre + half_width * RIGHT, color=FAINT, stroke_width=2)
    return VGroup(base, curve)


class Part08(R101Scene):
    def construct(self):
        title_card(self, 8)
        self.hook()
        self.cost()
        self.two_costs()
        self.cost_to_go()
        self.backwards()
        self.four_gains()
        self.balance()
        self.region()
        self.iterate()
        self.swing_up()
        end_act(self)
        with self.say("State the cost, and the controller is computed: exactly when the model is linear, and by "
                      "repeated linearisation when it is not.") as tr:
            self.takeaway_over_recap(tr)
        with self.say("LQR and iLQR turn a model and a cost into a plan and a controller. Next, we re-plan at every "
                      "step, and the plan becomes feedback."):
            loop_outro(self, 8)

    # ------------------------------------------------------------------------------------- hook
    def hook(self):
        o, s = np.array([-3.3, -1.3, 0]), 2.6
        track = rail(o, s, half=1.0)
        cp = cartpole(X_FALL[0], 0.0, o, s)
        with self.say("This is the cart-pole. A pole balanced on a cart, and one motor that pushes the cart left or "
                      "right. Let go, and the pole falls over in about a second.") as tr:
            self.play(FadeIn(track), FadeIn(cp), run_time=1.2)
            push = Arrow(o + 0.55 * DOWN + 0.2 * RIGHT, o + 0.55 * DOWN + 1.5 * RIGHT, buff=0, color=F_C, stroke_width=6)
            pull = Arrow(o + 0.55 * DOWN + 0.2 * LEFT, o + 0.55 * DOWN + 1.5 * LEFT, buff=0, color=F_C, stroke_width=6)
            self.wait(max(0.1, tr.get_remaining_duration() - 7.6))
            self.play(GrowArrow(pull), run_time=0.7)
            self.play(FadeOut(pull), GrowArrow(push), run_time=0.7)
            self.play(FadeOut(push), run_time=0.4)
            self.wait(max(0.1, tr.get_remaining_duration() - 3.2))
            play_rollout(self, cp, X_FALL[:N_FALL + 1], np.zeros((N_FALL, 1)), o, s, run_time=2.6)

        names = ["cart position", "pole angle", "cart speed", "pole spin"]
        rows = VGroup(*[VGroup(T(n, size=32), T("× gain", size=30, color=MUTED), T("?", size=40, color=EMPH))
                        .arrange(RIGHT, buff=0.3) for n in names])
        rows.arrange(DOWN, buff=0.38, aligned_edge=RIGHT).move_to([3.0, 0.6, 0])   # the question under them ends at 6.45
        question = T("Who chooses the four gains?", size=40, color=LIT_C).next_to(rows, DOWN, buff=0.7)
        with self.say("To keep it up, the motor must react to four numbers: where the cart is, how far the pole "
                      "leans, and how fast each is changing. That takes four gains. In part six we tuned two by hand. "
                      "Who chooses four?") as tr:
            self.play(rebuild(cp, lambda al: cartpole(X_FALL[0], 0.0, o, s)), run_time=0.6)
            for r in rows:
                self.play(FadeIn(r[0], shift=0.2 * LEFT), run_time=1.1)
            self.wait(max(0.1, tr.get_remaining_duration() - 6.3))
            self.play(LaggedStart(*[FadeIn(VGroup(r[1], r[2])) for r in rows], lag_ratio=0.3), run_time=2.0)
            self.wait(max(0.1, tr.get_remaining_duration() - 1.6))
            self.play(Write(question), run_time=1.4)
        self.wait(0.6)
        end_act(self)

    # ------------------------------------------------------------------------------------- act 1: a cost
    def cost(self):
        eq = MathTex(r"\text{cost}", "=", r"\sum_{\text{steps}}", r"\Big(", r"\tfrac12\,x^{\top} Q\,x", "+",
                     r"\tfrac12\,u^{\top} R\,u", r"\Big)", font_size=60).move_to([0, 0.7, 0])
        eq[6].set_color(F_C)
        far = Brace(eq[4], DOWN, buff=0.2, color=MUTED)
        hard = Brace(eq[6], DOWN, buff=0.2, color=MUTED)
        far_tag = T("how far the state is\nfrom the goal", size=30, line_spacing=0.8).next_to(far, DOWN, buff=0.2)
        hard_tag = T("how hard the\nmotor pushes", size=30, color=F_C, line_spacing=0.8).next_to(hard, DOWN, buff=0.2)
        far_tag.shift(0.9 * LEFT)
        hard_tag.shift(0.9 * RIGHT)
        with self.say("Change the question. Do not say how to react. Say what you want, as a cost: at every step, add "
                      "up how far the state is from the goal, and how hard the motor pushes.") as tr:
            self.wait(2.6)
            self.play(Write(VGroup(*eq[:4], eq[7])), run_time=2.0)
            self.wait(max(0.1, tr.get_remaining_duration() - 5.6))
            self.play(FadeIn(eq[4]), GrowFromCenter(far), FadeIn(far_tag), run_time=1.4)
            self.wait(max(0.1, tr.get_remaining_duration() - 2.6))
            self.play(FadeIn(VGroup(eq[5], eq[6])), GrowFromCenter(hard), FadeIn(hard_tag), run_time=1.4)
        self.wait(0.5)
        end_act(self)

    def two_costs(self):
        s = 2.0
        origins = [np.array([-2.9, 1.25, 0]), np.array([-2.9, -1.95, 0])]
        runs = [(X_CHEAP, U_CHEAP, K_CHEAP, R_CHEAP, "force is cheap"), (X_DEAR, U_DEAR, K_DEAR, R_DEAR, "force is expensive")]
        tracks = [rail(o, s, half=1.2) for o in origins]
        cps = [cartpole(X[0], 0.0, o, s) for o, (X, *_) in zip(origins, runs)]
        panels = []
        for o, (X, U, K, r, name) in zip(origins, runs):
            head = VGroup(T(name, size=34, color=EMPH), MathTex(rf"R = {r:g}", font_size=40)).arrange(RIGHT, buff=0.5)
            row = num_matrix(K, places=1, size=36, cell=(1.25, 0.7))
            lhs = T("gains", size=30, color=MUTED)
            line = VGroup(lhs, row).arrange(RIGHT, buff=0.3)
            peak = T(f"largest push: {np.abs(U).max():.0f} newtons", size=30, color=F_C)
            panels.append(VGroup(head, peak, line).arrange(DOWN, buff=0.28).move_to([3.3, o[1] + 0.3, 0]))
        with self.say("The controller that makes this total as small as possible is called LQR. Make force cheap, "
                      "and it pushes hard and is done quickly. Make force expensive, and it is gentle and slow. "
                      "Either way the four gains are computed, not tuned.") as tr:
            self.play(*[FadeIn(m) for m in (*tracks, *cps)], run_time=1.0)
            self.play(FadeIn(panels[0][0]), FadeIn(panels[1][0]), run_time=1.0)
            self.wait(max(0.1, tr.get_remaining_duration() - 10.8))
            last = len(U_CHEAP)

            def both(alpha):
                i = int(round(alpha * last))
                return VGroup(*[cartpole(X[i], U[min(i, last - 1), 0], o, s) for o, (X, U, *_) in zip(origins, runs)])

            pair = VGroup(*cps)
            self.play(rebuild(pair, both, rate_func=linear), FadeIn(panels[0][1]), FadeIn(panels[1][1]), run_time=6.5)
            self.wait(max(0.1, tr.get_remaining_duration() - 3.2))
            self.play(FadeIn(panels[0][2]), FadeIn(panels[1][2]), run_time=1.2)
            self.play(Indicate(panels[0][2][1], color=EMPH, scale_factor=1.06),
                      Indicate(panels[1][2][1], color=EMPH, scale_factor=1.06), run_time=1.6)
        self.wait(0.6)
        end_act(self)

    # ------------------------------------------------------------------------------------- act 2: bowls, backwards
    def cost_to_go(self):
        pairs = [("reinforcement learning", "here"), ("reward, to collect", "cost, to pay"),
                 ("value function", "cost to go")]
        rows = VGroup()
        for k, (left, right) in enumerate(pairs):
            style = dict(size=30, color=MUTED) if k == 0 else dict(size=40)
            row = VGroup(T(left, **style), T(right, **{**style, "color": EMPH if k == 2 else style.get("color", INK)}))
            row[0].move_to([-0.7, 0, 0], aligned_edge=RIGHT)
            row[1].move_to([0.7, 0, 0], aligned_edge=LEFT)
            rows.add(row)
        for k, row in enumerate(rows):
            row.shift((2.3 - 1.0 * k) * UP)
        line = Line([-6.0, -2.0, 0], [6.0, -2.0, 0], color=MUTED, stroke_width=3)
        now = VGroup(Line([-3.5, -1.8, 0], [-3.5, -2.2, 0], color=INK, stroke_width=4), T("now", size=28).move_to([-3.5, -2.55, 0]))
        end = VGroup(Line([5.0, -1.8, 0], [5.0, -2.2, 0], color=INK, stroke_width=4), T("the end", size=28).move_to([5.0, -2.55, 0]))
        ahead = Brace(Line([-3.5, -1.75, 0], [5.0, -1.75, 0]), UP, buff=0.05, color=EMPH)
        ahead_tag = T("the total cost still ahead, acting as well as possible", size=28, color=EMPH).next_to(ahead, UP, buff=0.12)
        with self.say("Computed how? With an idea you know from reinforcement learning: a value function. Here it is "
                      "the cost to go: the total cost still ahead, if you act as well as possible from now on.") as tr:
            self.wait(0.8)
            self.play(FadeIn(rows[0]), FadeIn(rows[1]), run_time=1.4)
            self.play(FadeIn(rows[2][0]), run_time=1.0)
            self.wait(max(0.1, tr.get_remaining_duration() - 7.4))
            self.play(TransformFromCopy(rows[2][0], rows[2][1]), run_time=1.2)
            self.play(Create(line), FadeIn(now), FadeIn(end), run_time=1.4)
            self.play(GrowFromCenter(ahead), FadeIn(ahead_tag), run_time=1.4)
        self.wait(0.8)
        end_act(self)

    def backwards(self):
        xs = [5.3 - 1.75 * k for k in range(len(BACK))]
        base_y = -0.75
        bowls = [bowl(c, np.array([x, base_y, 0])) for c, x in zip(CURV, xs)]
        steps = [T("the end" if n == 0 else f"{n} before", size=26, color=MUTED).move_to([x, -1.25, 0])
                 for n, x in zip(BACK, xs)]
        gains = [T(f"{g:.2f}", size=30, color=EMPH).move_to([x, -2.05, 0]) for g, x in zip(GAIN, xs[1:])]
        gain_cap = T("the best push  =  − gain × state", size=30, color=EMPH).move_to([-0.9, -2.75, 0])
        bellman = MathTex(r"V_t(x)", "=", r"\min_u\,\Big[", r"\text{cost of this step}", "+", r"V_{t+1}(\text{where you land})",
                          r"\Big]", font_size=44).move_to([0.4, 2.75, 0])
        hops = [CurvedArrow(np.array([a - 0.25, 1.75, 0]), np.array([b + 0.25, 1.75, 0]), angle=0.9, color=MUTED,
                            stroke_width=3, tip_length=0.18) for a, b in zip(xs, xs[1:])]
        with self.say("At the last step it is simply the final cost: a bowl over the state. One step earlier, "
                      "Bellman's equation: pay for this step, land in the bowl of the next, and choose the push that "
                      "makes the sum smallest.") as tr:
            self.play(Create(bowls[0]), FadeIn(steps[0]), run_time=1.6)
            self.wait(max(0.1, tr.get_remaining_duration() - 9.2))
            self.play(Write(VGroup(bellman[0], bellman[1], bellman[2], bellman[6])), run_time=1.6)
            self.play(FadeIn(bellman[3]), run_time=1.0)
            self.play(FadeIn(bellman[4]), FadeIn(bellman[5]), Indicate(bowls[0][1], color=EMPH, scale_factor=1.1), run_time=1.6)
            self.wait(max(0.1, tr.get_remaining_duration() - 2.4))
            self.play(Create(hops[0]), Create(bowls[1]), FadeIn(steps[1]), run_time=2.0)
        with self.say("When the dynamics are linear and the cost is quadratic, the result is again a bowl, a little "
                      "steeper. And the best push is a gain times the state. So step back again, and again. Soon the "
                      "bowl stops changing, and so does the gain.") as tr:
            self.play(Indicate(bowls[1][1], color=EMPH, scale_factor=1.1), run_time=1.6)
            self.wait(max(0.1, tr.get_remaining_duration() - 10.6))
            self.play(FadeIn(gains[0]), FadeIn(gain_cap), run_time=1.4)
            self.wait(max(0.1, tr.get_remaining_duration() - 7.6))
            for k in range(2, len(BACK)):
                self.play(Create(hops[k - 1]), Create(bowls[k]), FadeIn(steps[k]), FadeIn(gains[k - 1]), run_time=0.9)
            self.wait(max(0.1, tr.get_remaining_duration() - 1.8))
            self.play(Indicate(VGroup(bowls[-2][1], bowls[-1][1]), color=EMPH, scale_factor=1.08),
                      Indicate(VGroup(gains[-2], gains[-1]), color=INK, scale_factor=1.15), run_time=1.6)
        self.wait(0.6)
        end_act(self)

    def four_gains(self):
        row = num_matrix(K4[-1], places=1, size=48, cell=(1.9, 1.0)).move_to([0.7, 0.9, 0])
        lhs = T("gains", size=34, color=MUTED).next_to(row, LEFT, buff=0.4)
        heads = VGroup(*[T(n, size=26, color=MUTED, line_spacing=0.8).move_to(row.slots[k].get_center() + 1.15 * UP)
                         for k, n in enumerate(["cart\nposition", "pole\nangle", "cart\nspeed", "pole\nspin"])])
        x_end, x_far, y = 5.0, -5.0, -1.5
        line = Line([x_far, y, 0], [x_end, y, 0], color=MUTED, stroke_width=3)
        end = VGroup(Line([x_end, y + 0.2, 0], [x_end, y - 0.2, 0], color=INK, stroke_width=4),
                     T("the end", size=28).move_to([x_end, y - 0.55, 0]))
        marker = Dot([x_end + (x_far - x_end) / N4, y, 0], radius=0.13, color=EMPH)
        count = VGroup(T("steps before the end:", size=30, color=MUTED), Integer(1, font_size=44)).arrange(RIGHT, buff=0.3)
        count.move_to([-0.6, -2.6, 0])
        live = VGroup(marker, row, count)                             # everything step_back changes, animated as one
        exact = T("no samples, no training: exact for the linear model", size=32, color=EMPH).move_to([0.7, -0.5, 0])

        def step_back(mob, alpha):
            n = int(round(alpha ** 2 * (N4 - 1))) + 1                # slow near the end, where the gains still change
            row.set_values(K4[N4 - n])
            marker.move_to([x_end + (x_far - x_end) * n / N4, y, 0])
            count[1].set_value(n).next_to(count[0], RIGHT, buff=0.3)

        with self.say("The cart-pole works the same way, with a four-dimensional bowl. Near upright its dynamics "
                      "are almost linear, and the recursion returns all four gains. No samples and no training: for "
                      "the linear model, the value function is exact.") as tr:
            self.play(FadeIn(row), FadeIn(lhs), FadeIn(heads), Create(line), FadeIn(end), FadeIn(marker), FadeIn(count),
                      run_time=1.5)
            self.wait(max(0.1, tr.get_remaining_duration() - 10.0))
            self.play(UpdateFromAlphaFunc(live, step_back, rate_func=linear), run_time=6.0)
            self.wait(max(0.1, tr.get_remaining_duration() - 2.6))
            self.play(Write(exact), run_time=1.6)
        self.wait(0.8)
        end_act(self)

    # ------------------------------------------------------------------------------------- act 3: balance, and its limit
    def balance(self):
        o, s = np.array([0.0, -0.9, 0]), 2.2
        track = rail(o, s, half=1.2)
        cp = cartpole(X_OK[0], 0.0, o, s)
        tag = T(f"start: {LEAN_OK:g} rad ({LEAN_OK_DEG:.0f}°)", size=32).move_to([o[0], 1.9, 0])
        force = VGroup(Line(ORIGIN, 0.6 * RIGHT, color=F_C, stroke_width=9), T("force", size=28, color=F_C)).arrange(RIGHT, buff=0.2)
        force.move_to([o[0], -2.3, 0])
        with self.say("Put those gains on the real cart-pole. From a lean of a quarter of a radian, about "
                      "fourteen degrees, the cart drives under the pole and brings it back.") as tr:
            self.play(FadeIn(track), FadeIn(cp), FadeIn(tag), FadeIn(force), run_time=1.2)
            self.wait(max(0.1, tr.get_remaining_duration() - 4.6))
            play_rollout(self, cp, X_OK, U_OK, o, s, run_time=4.6)
        bad_tag = T("start: 60°", size=32).move_to(tag)
        wedge = Sector(radius=s * POLE * 1.25, start_angle=PI / 2 - ANGLE_GOOD, angle=2 * ANGLE_GOOD, arc_center=o,
                       color=EMPH, fill_opacity=0.22, stroke_width=0)
        wedge_tag = T("the linear model is right only near upright", size=30, color=EMPH).move_to([o[0], -2.9, 0])
        limit = T("the motor's limit: 20 newtons", size=28, color=F_C).move_to([o[0], -2.9, 0])
        with self.say("But the gains came from a linear model, which is only right near upright, and the motor has "
                      "a limit. Start at sixty degrees, and the pole is lost.") as tr:
            self.play(FadeIn(wedge), FadeIn(wedge_tag), FadeOut(tag), run_time=1.2)
            self.wait(1.4)
            self.play(rebuild(cp, lambda al: cartpole(X_BAD[0], 0.0, o, s)), FadeIn(bad_tag), run_time=1.2)
            self.wait(max(0.1, tr.get_remaining_duration() - 6.4))
            self.play(FadeOut(wedge), FadeOut(wedge_tag), run_time=0.4)      # the wedge belongs to the pivot, which is about to move
            self.play(FadeIn(limit), run_time=0.8)
            self.wait(max(0.1, tr.get_remaining_duration() - 4.0))
            play_rollout(self, cp, X_BAD[:N_BAD + 1], U_BAD[:N_BAD], o, s, run_time=3.4)
        self.play(*[FadeOut(m) for m in (cp, bad_tag, limit, force, track)], run_time=0.6)

    def region(self):
        o, s = np.array([-3.35, -0.2, 0]), 2.2
        track = rail(o, s, half=1.2)
        c, hw, hh = np.array([3.45, -0.35, 0]), 2.5, 2.0

        def at(angle, rate):
            return c + np.array([hw * angle / (np.pi / 2), hh * rate / 6.0, 0])

        frame = Rectangle(width=2 * hw, height=2 * hh, color=MUTED, stroke_width=2).move_to(c).set_fill(FAINT, 0.35)
        lower = [at(a, RATES[b[0]]) for a, b in zip(ANGLES, BAND)]
        upper = [at(a, RATES[b[-1]]) for a, b in zip(ANGLES, BAND)]
        band = Polygon(*lower, *upper[::-1], color=Q_C, stroke_width=2).set_fill(Q_C, 0.55)
        x_cap = T("starting lean", size=28, color=MUTED).move_to(c + (hh + 0.75) * DOWN)
        y_cap = T("starting spin", size=28, color=MUTED).rotate(PI / 2).move_to(c + (hw + 0.45) * LEFT)
        ticks = VGroup(*[T(f"{d}°".replace("-", "−"), size=26, color=MUTED).move_to(at(np.deg2rad(d), 0) + (hh + 0.3) * DOWN)
                         for d in (-90, 0, 90)])
        cross = VGroup(Line(at(-np.pi / 2, 0), at(np.pi / 2, 0)), Line(at(0, -6), at(0, 6))).set_stroke(MUTED, 1.5)
        dots = VGroup(Dot(at(LEAN_OK, 0), radius=0.07, color=INK), Dot(at(np.deg2rad(60), 0), radius=0.07, color=INK))
        dot_tags = VGroup(T(f"{LEAN_OK_DEG:.0f}°", size=26).next_to(dots[0], UP, buff=0.12), T("60°", size=26).next_to(dots[1], UP, buff=0.12))
        wins = T("recovers", size=30, color=INK).move_to(at(np.deg2rad(-38), 1.9))
        loses = T("falls", size=30, color=MUTED).move_to(at(np.deg2rad(52), 4.6))
        far = VGroup(T("hanging down: 180°", size=28, color=EMPH),
                     Arrow(ORIGIN, 0.9 * RIGHT, buff=0, color=EMPH, stroke_width=5, tip_length=0.2)).arrange(RIGHT, buff=0.2)
        far.move_to([c[0] + 0.3, c[1] + hh + 0.45, 0])
        hang = cartpole(X_DOWN, 0.0, o, s)
        with self.say("Try every starting lean and every starting spin. Inside this band the controller wins; "
                      "outside it loses. And a pole hanging straight down is far outside.") as tr:
            self.play(FadeIn(frame), Create(cross), FadeIn(x_cap), FadeIn(y_cap), FadeIn(ticks), run_time=1.4)
            self.play(FadeIn(band), run_time=1.4)
            self.play(FadeIn(dots), FadeIn(dot_tags), FadeIn(wins), FadeIn(loses), run_time=1.2)
            self.wait(max(0.1, tr.get_remaining_duration() - 3.4))
            self.play(FadeIn(track), FadeIn(hang), FadeIn(far, shift=0.3 * RIGHT), run_time=1.4)
        self.wait(1.0)
        end_act(self)

    # ------------------------------------------------------------------------------------- act 4: iLQR
    def iterate(self):
        x0, x1, y0, y1 = -5.7, -0.5, -2.6, 1.6                         # the plot: 0 to 2 seconds, 0 to 360 degrees

        def at(t, deg):
            return np.array([x0 + (x1 - x0) * t / (DT * N_SWING), y0 + (y1 - y0) * deg / 360.0, 0])

        times = DT * np.arange(N_SWING + 1)

        def curve(i):
            path = VMobject(color=Q_C, stroke_width=5)
            path.set_points_as_corners([at(t, d) for t, d in zip(times, THETA_DEG[i])])
            return path

        axis = VGroup(Line(at(0, 0), at(2.0, 0)), Line(at(0, 0), at(0, 360))).set_stroke(MUTED, 2)
        guides = VGroup(*[DashedLine(at(0, d), at(2.0, d), color=FAINT, stroke_width=2, dash_length=0.1) for d in (180, 360)])
        names = VGroup(T("upright", size=26, color=MUTED).next_to(at(2.0, 360), RIGHT, buff=0.15),
                       T("hanging down", size=26, color=MUTED).next_to(at(2.0, 180), RIGHT, buff=0.15),
                       T("upright", size=26, color=MUTED).next_to(at(2.0, 0), RIGHT, buff=0.15))
        t_cap = T("time: two seconds", size=26, color=MUTED).next_to(axis[0], DOWN, buff=0.2)
        y_cap = T("pole angle", size=26, color=MUTED).rotate(PI / 2).next_to(axis[1], LEFT, buff=0.2)
        plan = curve(0)
        recipe = VGroup(*[T(text, size=30) for text in ("1   linearise along the plan", "2   backward recursion",
                                                        "3   roll out on the real system")])
        recipe.arrange(DOWN, buff=0.35, aligned_edge=LEFT)
        fit(recipe, 4.3).move_to([3.9, 2.2, 0])                # its loop arrow ends at x = 6.49
        with self.say("To swing up from there, plan a whole trajectory. Start with any plan, even doing nothing. "
                      "Linearise the dynamics along it, step by step, run the same backward recursion, and roll the "
                      "result out on the real system.") as tr:
            self.play(Create(axis), FadeIn(guides), FadeIn(names), FadeIn(t_cap), FadeIn(y_cap), run_time=1.6)
            self.wait(max(0.1, tr.get_remaining_duration() - 11.0))
            self.play(Create(plan), run_time=1.6)
            self.wait(max(0.1, tr.get_remaining_duration() - 7.4))
            self.play(FadeIn(recipe[0], shift=0.2 * LEFT), run_time=1.0)
            self.wait(max(0.1, tr.get_remaining_duration() - 4.2))
            self.play(FadeIn(recipe[1], shift=0.2 * LEFT), run_time=1.0)
            self.wait(max(0.1, tr.get_remaining_duration() - 2.0))
            self.play(FadeIn(recipe[2], shift=0.2 * LEFT), run_time=1.0)

        last = len(THETA_DEG) - 1
        it_row = VGroup(T("pass", size=32, color=MUTED), Integer(0, font_size=48)).arrange(RIGHT, buff=0.35)
        cost_row = VGroup(T("cost", size=32, color=MUTED), DecimalNumber(COSTS[0], num_decimal_places=0, font_size=48, group_with_commas=False))
        cost_row.arrange(RIGHT, buff=0.35)
        it_row.move_to([4.0, -0.6, 0])
        cost_row.move_to([4.0, -1.5, 0])
        loop = CurvedArrow(recipe.get_corner(DR) + 0.15 * RIGHT, recipe.get_corner(UR) + 0.15 * RIGHT, angle=1.4,
                           color=EMPH, stroke_width=4, tip_length=0.2)

        def index(alpha):
            return int(round(last * alpha ** 2.2))                     # linger on the first passes, where the plan changes most

        with self.say("That gives a better plan. Repeat. This is iterative LQR, or iLQR: each pass bends the "
                      "trajectory further, until the pole arrives upright with the time it was given.") as tr:
            self.play(FadeIn(it_row), FadeIn(cost_row), run_time=0.8)
            self.play(rebuild(plan, lambda al: curve(1)), it_row[1].animate.set_value(1),
                      cost_row[1].animate.set_value(COSTS[1]), run_time=1.2)
            self.play(Create(loop), run_time=0.8)

            def numbers(mob, alpha):
                it_row[1].set_value(max(1, index(alpha))).next_to(it_row[0], RIGHT, buff=0.35)
                cost_row[1].set_value(COSTS[max(1, index(alpha))]).next_to(cost_row[0], RIGHT, buff=0.35)

            self.play(rebuild(plan, lambda al: curve(max(1, index(al))), rate_func=linear),
                      UpdateFromAlphaFunc(VGroup(it_row, cost_row), numbers, rate_func=linear),
                      run_time=max(4.0, tr.get_remaining_duration() - 1.0))
        self.wait(1.0)
        end_act(self)

    def swing_up(self):
        o, s = np.array([0.0, -0.7, 0]), 2.6
        track = rail(o, s, half=1.3)
        cp = cartpole(X_SWING[0], 0.0, o, s, drop=0.68)
        who = T("the iLQR plan", size=36, color=EMPH).move_to([0, 2.6, 0])
        then = T("LQR holds", size=36, color=EMPH).move_to(who)
        force = VGroup(Line(ORIGIN, 0.6 * RIGHT, color=F_C, stroke_width=9), T("force", size=28, color=F_C)).arrange(RIGHT, buff=0.2)
        force.move_to([-5.2, -2.47, 0])
        with self.say("Here is the plan it found. Drive away, brake hard, and let the pole swing up over the top. "
                      "Nobody told it to wind up first. And at the top, LQR takes over and holds.") as tr:
            self.play(FadeIn(track), FadeIn(cp), FadeIn(who), FadeIn(force), run_time=1.2)
            self.wait(0.6)
            play_rollout(self, cp, X_SWING, U_SWING, o, s, run_time=6.0, drop=0.68)
            self.wait(max(0.1, tr.get_remaining_duration() - 3.4))
            self.play(FadeOut(who), run_time=0.3)
            self.play(FadeIn(then), run_time=0.3)
            play_rollout(self, cp, X_CATCH, U_CATCH, o, s, run_time=3.0, drop=0.68)
        self.wait(0.8)

    # ------------------------------------------------------------------------------------- takeaway
    def takeaway_over_recap(self, tr):
        """The takeaway line above the two controllers of this Part at work again: LQR catching the lean of a quarter
        of a radian ("exactly when the model is linear"), then the iLQR swing-up ("by repeated linearisation when it
        is not").  Timed like `takeaway`: in for 1 s, out for 1 s, gone 0.8 s after the narration ends."""
        o, s, drop = np.array([0.0, -0.75, 0]), 2.2, 0.68
        text = fit(T("State the cost. The controller is computed.", size=36, color=LIT_C)).move_to([0, 1.9, 0])
        track = rail(o, s, half=1.3)
        cp = cartpole(X_OK[0], 0.0, o, s, drop)
        hang = cartpole(X_SWING[0], 0.0, o, s, drop)
        self.play(FadeIn(text, shift=0.2 * UP), FadeIn(track), FadeIn(cp), run_time=1.0)
        self.wait(0.2)
        play_rollout(self, cp, X_OK, U_OK, o, s, run_time=3.4, drop=drop)
        self.wait(max(0.1, tr.get_remaining_duration() - 3.4))
        self.play(FadeOut(cp), FadeIn(hang), run_time=0.6)
        play_rollout(self, hang, X_SWING, U_SWING, o, s, run_time=2.6, drop=drop)
        self.play(FadeOut(text), FadeOut(track), FadeOut(hang), run_time=1.0)
