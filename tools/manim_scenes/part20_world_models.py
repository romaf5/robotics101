"""Part 20 - world models.

Hook: the cart-pole's derived equations dissolve; a real rollout and an imagined one start together and part.
Act 1: records of (state, push, next state) train five networks; one step ahead they are excellent, but fed their own
guesses the five imagined poles fan out, and the drift after one second is hundreds of times the one-step error.
Act 2: MPPI's fan of imagined futures inside a dream bubble; the real cart-pole swings up through the learned model.
Act 3: with scarce data the members' disagreement lights up off the data; a penalty on it shrinks the gap between
what a plan expects and what it does; and disagreement cannot see a changed world.  Act 4: the loop that learns
while it acts, and real steps on a logarithmic axis against PPO's.  Act 5: a latent model dreams camera frames.

Everything drawn is computed by r101 when the scene renders (an ensemble trained on the CPU, MPPI through it, the
model-based loop, one PPO run, the shipped latent model).  The facts the narration states in words are asserted.
"""
from style import *
from r101.dynamics import CartPoleParams, cartpole_dynamics
from r101.optimal import discretize, rollout, mppi
from r101.geometry import wrap_angle
from r101.envs.cartpole import BatchedCartPole
from r101.learn import worldmodel as wm
from r101.learn.ppo import ppo_train
from r101.learn.worldmodel import (DynamicsEnsemble, train_ensemble, model_step_fn, collect, swingup_cost, mbrl_swingup,
                                   render_cartpole, trajectories, imagine, estimate_angle, load_worldmodel, to_device)

torch = wm.torch                              # the torch the library uses (no import of its own: scenes import r101)
DT, U_MAX = 0.02, 20.0
POLE = CartPoleParams().l
_F = discretize(cartpole_dynamics, DT)


def STEP(x, u):
    """One real step of the cart-pole; controls carry a trailing axis of size 1."""
    return _F(x, u[..., 0])


X_DOWN = np.array([0.0, np.pi, 0.0, 0.0])
BOX_LOW, BOX_HIGH = np.array([-2.4, -np.pi, -3.0, -8.0]), np.array([2.4, np.pi, 3.0, 8.0])


def box_transitions(n, seed):
    r = np.random.default_rng(seed)
    x, u = r.uniform(BOX_LOW, BOX_HIGH, size=(n, 4)), r.uniform(-U_MAX, U_MAX, size=(n, 1))
    return {"x": x, "u": u, "x_next": STEP(x, u)}


def fit_ensemble(data, grad_steps, seed=0):
    torch.manual_seed(seed)
    model = DynamicsEnsemble()
    train_ensemble(model, data, int(np.ceil(grad_steps * 256 / len(data["x"]))), seed=seed, device="cpu")
    return model


# ---- Act 1: the ensemble of the notebook's 20.1, its one-step error, an imagined rollout, the drift over 100 starts
torch.set_num_threads(4)
BOX = box_transitions(20_000, 0)
ENSEMBLE = fit_ensemble(BOX, 3200)
_test = box_transitions(2000, 1)
with torch.no_grad():
    _mean = ENSEMBLE.predict(to_device(_test["x"], "cpu"), to_device(_test["u"], "cpu"))[0].double().numpy()
PCT = 100 * np.abs(_mean - _test["x_next"]).mean(0) / np.abs(_test["x_next"] - _test["x"]).mean(0)
assert PCT.max() < 1.0                                            # "well under one percent of the change"
RECORDS = [(BOX["x"][i], BOX["u"][i, 0], BOX["x_next"][i]) for i in range(3)]

X0_LEAN = np.array([0.0, 0.2, 0.0, 0.0])
U_LEAN = np.random.default_rng(2).uniform(-U_MAX, U_MAX, size=(100, 1))
REAL_LEAN = rollout(STEP, X0_LEAN, U_LEAN)
MEMBERS = np.stack([rollout(model_step_fn(ENSEMBLE, member=e), X0_LEAN, U_LEAN) for e in range(5)])
_DEV = np.abs(MEMBERS[:, :, 1] - REAL_LEAN[None, :, 1]).max(0)
assert _DEV[:26].max() < 0.1 and _DEV[50] > 0.3                  # "for half a second, they move as one", then not
assert np.ptp(MEMBERS[:, -1, 1]) > 2 * np.pi                      # "no longer agree on which way" (over a full turn)
FAR = int(np.argmax(np.abs(MEMBERS[:, -1, 1] - REAL_LEAN[-1, 1])))                 # the member that ends furthest away


def _rollouts(step, X0, U):
    X = [X0]
    for t in range(U.shape[1]):
        X.append(step(X[-1], U[:, t]))
    return np.stack(X, axis=1)


def _distance(A, B):
    d = A[:, 1:] - B[:, 1:]
    return np.hypot(d[..., 0], wrap_angle(d[..., 1]))


_r = np.random.default_rng(0)
_X0, _U50 = _r.uniform(BOX_LOW / 2, BOX_HIGH / 2, size=(100, 4)), _r.uniform(-U_MAX, U_MAX, size=(100, 50, 1))
DRIFT = np.median(_distance(_rollouts(model_step_fn(ENSEMBLE), _X0, _U50), _rollouts(STEP, _X0, _U50)), axis=0)
GROWTH = DRIFT[-1] / DRIFT[0]
assert 150 < GROWTH < 300                                         # "about two hundred times"

# ---- Act 2: receding-horizon MPPI through the learned model, and through the true dynamics
torch.set_num_threads(1)


def mpc_run(step_fn, steps, record_at=None):
    rng, plan, X, U, info_at = np.random.default_rng(0), np.zeros((30, 1)), [X_DOWN.copy()], [], None
    for k in range(steps):
        plan, info = mppi(step_fn, swingup_cost, X[-1], plan, n_samples=256, sigma=4.0, lam=1.0, rng=rng, u_limit=U_MAX)
        if k == record_at:
            info_at = dict(info, plan=plan.copy(), x=X[-1].copy())
        U.append(plan[0].copy())
        plan = np.vstack([plan[1:], plan[-1:]])
        X.append(STEP(X[-1], U[-1]))
    return np.array(X), np.array(U), info_at


def held(X):
    up = np.abs(wrap_angle(X[1:, 1])) < 0.3
    return len(up) if up.all() else int(np.argmin(up[::-1]))


X_MODEL, U_MODEL, FAN = mpc_run(model_step_fn(ENSEMBLE, "cpu"), 150, record_at=20)
X_TRUE, U_TRUE, _ = mpc_run(STEP, 150)
assert held(X_MODEL) >= 100 and held(X_TRUE) >= 100                # "swings up and stays up, as with the equations"
IMAGINED_STEPS = 256 * 30
assert IMAGINED_STEPS == 7680                                     # "seven thousand six hundred and eighty"
FAN_PLAN = rollout(model_step_fn(ENSEMBLE, "cpu"), FAN["x"], FAN["plan"])
FAN_REAL = rollout(STEP, FAN["x"], FAN["plan"])

# ---- Act 3: one episode of random pushes from hanging; disagreement; the penalty; a changed world
torch.set_num_threads(4)
SCARCE_DATA = collect(STEP, lambda x, r: r.uniform(-U_MAX, U_MAX, size=1), X_DOWN, 200, np.random.default_rng(0))
SCARCE = fit_ensemble(SCARCE_DATA, 400)
ANGLES, RATES = np.linspace(-np.pi, np.pi, 48), np.linspace(-15, 15, 30)
_A, _R = np.meshgrid(ANGLES, RATES)
with torch.no_grad():
    DISAGREE = SCARCE.predict(to_device(np.stack([0 * _A, _A, 0 * _A, _R], -1).reshape(-1, 4), "cpu"),
                              torch.zeros(_A.size, 1))[1].numpy().reshape(_A.shape)
assert DISAGREE[15, 24] > 5 * min(DISAGREE[15, 0], DISAGREE[15, -1])   # upright at rest: lit; hanging at rest: dark
torch.set_num_threads(1)


def mean_gap(weight, steps=70):
    rng, seen, mean_step = np.random.default_rng(0), [], model_step_fn(SCARCE, "cpu")
    F_model = model_step_fn(SCARCE, "cpu", disagreement=seen)

    def cost(X, U):
        c = swingup_cost(X, U) + weight * np.sum(seen, axis=0)
        seen.clear()
        return c

    x, plan, gaps = X_DOWN.copy(), np.zeros((30, 1)), []
    for _ in range(steps):
        plan, _ = mppi(F_model, cost, x, plan, n_samples=256, sigma=4.0, lam=1.0, rng=rng, u_limit=U_MAX)
        gaps.append(np.abs(wrap_angle(rollout(mean_step, x, plan)[:, 1] - rollout(STEP, x, plan)[:, 1])).max())
        x = STEP(x, plan[0])
        plan = np.vstack([plan[1:], plan[-1:]])
    return float(np.mean(gaps))


WEIGHTS = (0.0, 10.0, 100.0)
GAPS = [mean_gap(w) for w in WEIGHTS]
assert GAPS[0] > GAPS[1] > GAPS[2] and 3 < GAPS[0] / GAPS[2] < 5   # "shrinks about fourfold"

_long = discretize(lambda x, u: cartpole_dynamics(x, u, CartPoleParams(l=1.5 * POLE)), DT)


def disagreement_and_error(true_step):
    x, u = SCARCE_DATA["x"], SCARCE_DATA["u"]
    with torch.no_grad():
        mean, d = SCARCE.predict(to_device(x, "cpu"), to_device(u, "cpu"))
    err = (np.abs(mean.double().numpy() - true_step(x, u)) / SCARCE.out_std.double().numpy()).max(-1)
    return float(np.median(d.numpy())), float(np.median(err))


D_SAME, E_SAME = disagreement_and_error(STEP)
D_LONG, E_LONG = disagreement_and_error(lambda x, u: _long(x, u[..., 0]))
assert D_SAME == D_LONG and E_LONG > 10 * D_LONG                  # "agree exactly as before, while all are wrong"

# ---- Act 4: learning while acting (seed 0), and PPO on the parallel cart-poles of Part 14 (seed 0)
_, MB_LOG = mbrl_swingup(STEP, 15, seed=0, stop_when_upright=50)
MB_STEPS = MB_LOG["real_steps"][-1]
assert MB_STEPS == 600 and MB_LOG["upright_steps"][1] == 0 and MB_LOG["upright_steps"][-1] >= 150
#   "the first planned attempt fails ... after six hundred real steps, twelve seconds, the pole swings up and stays up"
assert np.isclose(MB_STEPS * DT, 12.0)
torch.set_num_threads(4)
_, _, _PPO_LOG = ppo_train(BatchedCartPole(256, "cpu", "swingup", seed=0), 1_500_000, lr=1e-3, seed=0)
_ret = np.nan_to_num(np.array(_PPO_LOG["return"]), nan=0.0)
PPO_STEPS = int(np.array(_PPO_LOG["steps"])[np.argmax(_ret > 180)])
assert (_ret > 180).any() and 5e5 < PPO_STEPS < 2e6               # "about a million"

# ---- Act 5: the shipped latent model imagines a held-out sequence (the first of the notebook's 20.7)
LATENT = load_worldmodel(str(pathlib.Path(__file__).resolve().parents[2] / "checkpoints" / "latent_cartpole.pt")).eval()
SEQ = trajectories(STEP, 1, 21, np.random.default_rng(7))
SEQ_X = SEQ["x"][0]
DREAM = imagine(LATENT, render_cartpole(torch.tensor(SEQ_X[:2])), SEQ["u"][0, 1:21]).numpy()
DREAM_KS = [1, 5, 10, 20]
DREAM_THETA = estimate_angle(torch.tensor(DREAM[[k - 1 for k in DREAM_KS]]))[0]
TRUE_THETA = wrap_angle(SEQ_X[[1 + k for k in DREAM_KS], 1])
assert np.abs(wrap_angle(DREAM_THETA - TRUE_THETA)).max() < 0.2   # "swings to the right angle, past a second ahead"
assert 0.08 * DREAM_KS[-1] > 1.0
TRUE_FRAMES = render_cartpole(torch.tensor(SEQ_X[[1 + k for k in DREAM_KS]])).numpy()
INPUT_FRAMES = render_cartpole(torch.tensor(SEQ_X[:2])).numpy()
assert LATENT.config["latent"] == 32                              # "thirty two numbers"


# ------------------------------------------------------------------------------------------------ drawing helpers
def num(v, places=2):
    """A number as on-screen text with a real minus sign."""
    return f"{v + 0.0:.{places}f}".replace("-", "−")


def cartpole(x, u, origin, s, pole=LINK_C, tip=Q_C, cart=FAINT, edge=MUTED, opacity=1.0):
    """The cart-pole at state x (s scene units per metre around `origin`, where p = 0); the red bar is the force."""
    c = origin + s * x[0] * RIGHT
    end = c + s * POLE * np.array([-np.sin(x[1]), np.cos(x[1]), 0.0])           # positive theta leans to the left
    body = RoundedRectangle(width=0.34 * s, height=0.15 * s, corner_radius=0.03 * s).move_to(c)
    body.set_fill(cart, opacity).set_stroke(edge, 2, opacity)
    start = c + 0.2 * s * DOWN
    bar = Line(start, start + (s * float(u) / 25 + 1e-3) * RIGHT, color=F_C, stroke_width=9).set_opacity(opacity)
    return VGroup(bar, body, Line(c, end, color=pole, stroke_width=6).set_opacity(opacity),
                  Dot(c, radius=0.05, color=INK).set_opacity(opacity), Dot(end, radius=0.12, color=tip).set_opacity(opacity))


def ghost(x, origin, s):
    """An imagined cart-pole: the same drawing in the learned-component colour, half transparent, no force bar."""
    return cartpole(x, 0.0, origin, s, pole=LEARN_C, tip=LEARN_C, cart=BG_C, edge=LEARN_C, opacity=0.8)


def rail(origin, s, half):
    return VGroup(Line(origin + s * half * LEFT, origin + s * half * RIGHT, color=MUTED, stroke_width=2),
                  Line(origin + 0.1 * UP, origin + 0.1 * DOWN, color=MUTED, stroke_width=2))


def picture(gray, height):
    """A grey image in [0, 1] as a mobject `height` units tall, with hard pixel edges."""
    g = (np.clip(gray, 0, 1) * 255).astype(np.uint8)
    image = ImageMobject(np.dstack([g, g, g, np.full_like(g, 255)]))
    image.set_resampling_algorithm(RESAMPLING_ALGORITHMS["nearest"])
    image.scale_to_fit_height(height)
    return image


def curve(points, color, width=3, opacity=1.0):
    path = VMobject(color=color, stroke_width=width, stroke_opacity=opacity)
    path.set_points_as_corners(points)
    return path


class Part20(R101Scene):
    def construct(self):
        title_card(self, 20)
        self.hook()
        self.records()
        self.compound()
        self.dream()
        self.disagreement()
        self.learn_while_acting()
        self.pixels()
        end_act(self)
        with self.say("A robot can practise inside a model it learned, as long as it stays near its data.") as tr:
            takeaway(self, "Learn the model, plan inside it, stay near the data.", keep=[self.header],
                     hold=max(2.0, tr.duration - 1.2))
        with self.say("A world model fills the model box of the loop, learned from data instead of derived. Next, "
                      "robots with legs: humanoids and whole-body control."):
            loop_outro(self, 20)

    # ------------------------------------------------------------------------------------- hook
    def hook(self):
        o, s = np.array([-3.4, -1.2, 0]), 2.4
        track = rail(o, s, half=1.2)
        real = cartpole(REAL_LEAN[0], U_LEAN[0, 0], o, s)
        eqs = VGroup(MathTex(r"\ddot p = \frac{u + m_p \sin\theta\,(g\cos\theta - l\,\dot\theta^2)}{m_c + m_p \sin^2\theta}",
                             font_size=40),
                     MathTex(r"\ddot\theta = \frac{\cos\theta\,\ddot p + g\sin\theta}{l}", font_size=40))
        eqs.arrange(DOWN, buff=0.5)
        fit(eqs, 5.6).move_to([3.5, 0.3, 0])
        tag = label("derived by hand in Part 5", size=28).next_to(eqs, DOWN, buff=0.45)
        unknown = T("?", size=140, color=EMPH).move_to(eqs)
        with self.say("Every cart-pole in this course came with its equations, derived by hand in Part five.") as tr:
            self.play(FadeIn(track), FadeIn(real), run_time=1.0)
            self.play(Write(eqs), run_time=2.2)
            self.play(FadeIn(tag), run_time=max(0.6, tr.get_remaining_duration()))
        with self.say("Most robots do not. Nobody writes down the equations of a towel, a soft gripper, or a worn "
                      "gearbox.") as tr:
            self.wait(1.2)
            self.play(FadeOut(eqs), FadeOut(tag), FadeIn(unknown, scale=0.6), run_time=1.6)
            self.wait(max(0.1, tr.get_remaining_duration()))
        dream = ghost(MEMBERS[FAR, 0], o, s)
        names = VGroup(label("real", size=28, color=REF_C), label("imagined", size=28, color=LEARN_C))
        names.arrange(RIGHT, buff=0.6).next_to(track, DOWN, buff=0.8)
        last = len(U_LEAN)

        def both(alpha):
            i = int(round(alpha * last))
            return VGroup(ghost(MEMBERS[FAR, i], o, s), cartpole(REAL_LEAN[i], U_LEAN[min(i, last - 1), 0], o, s))

        pair = VGroup(dream, real)
        with self.say("So let the robot learn its physics from what it sees, and then plan inside what it learned. "
                      "That is a world model.") as tr:
            self.play(FadeOut(unknown), run_time=0.8)
            self.remove(real)
            self.add(pair)
            self.play(FadeIn(names), run_time=0.8)
            self.wait(max(0.1, tr.get_remaining_duration() - 4.5))
            self.play(rebuild(pair, both, rate_func=linear), run_time=4.5)
        question = T("How far can a robot trust what it imagines?", size=40, color=LIT_C).move_to([3.0, 1.6, 0])
        fit(question, 6.4)
        with self.say("Real and imagined start as one, then part. How far can a robot trust what it "
                      "imagines?") as tr:
            self.play(Indicate(pair[0], color=LEARN_C, scale_factor=1.05), run_time=1.6)
            self.wait(max(0.1, tr.get_remaining_duration() - 1.6))
            self.play(Write(question), run_time=1.6)
        self.wait(0.8)
        end_act(self)

    # ------------------------------------------------------------------------------------- act 1: records and a model
    def records(self):
        def vec(x):
            return "(" + ", ".join(num(v) for v in x) + ")"

        rows = VGroup()
        for x, u, xn in RECORDS:
            rows.add(VGroup(T(vec(x), size=28), T(f"{num(u, 1)} N", size=28, color=F_C), T("→", size=28, color=MUTED),
                            T(vec(xn), size=28, color=REF_C)).arrange(RIGHT, buff=0.35))
        heads = VGroup(label("state  (p, θ, ṗ, θ̇)", size=26), label("push", size=26, color=F_C),
                       label("20 ms later", size=26, color=REF_C))
        rows.arrange(DOWN, buff=0.3, aligned_edge=LEFT).move_to([0, 1.75, 0])
        for h, i in zip(heads, (0, 1, 3)):
            h.next_to(rows[0][i], UP, buff=0.3)
        count = T(f"{len(BOX['x']):,} records".replace(",", " "), size=34).next_to(rows, DOWN, buff=0.35)

        with self.say("Start by recording what happens: a state, a push, and the state twenty milliseconds "
                      "later.") as tr:
            self.play(FadeIn(heads), run_time=0.8)
            self.play(LaggedStart(*[FadeIn(r, shift=0.2 * DOWN) for r in rows], lag_ratio=0.4),
                      run_time=max(1.5, tr.get_remaining_duration() - 0.2))
        nets = VGroup(*[RoundedRectangle(corner_radius=0.12, width=2.2, height=0.42).set_fill(LEARN_C, 0.25)
                        .set_stroke(LEARN_C, 3) for _ in range(5)]).arrange(DOWN, buff=0.1).move_to([0, -1.75, 0])
        net_tag = label("five small networks", size=28, color=LEARN_C).next_to(nets, RIGHT, buff=0.35)
        inp = T("state, push", size=30).next_to(nets, LEFT, buff=1.4)
        out = T("change of state", size=30).next_to(nets, RIGHT, buff=1.4).shift(0.0 * UP)
        net_tag.next_to(nets, DOWN, buff=0.2)
        arrows = VGroup(Arrow(inp.get_right(), nets.get_left(), buff=0.15, color=MUTED, stroke_width=3),
                        Arrow(nets.get_right(), out.get_left(), buff=0.15, color=MUTED, stroke_width=3))
        with self.say("Twenty thousand such records train five small networks. Each one sees the state and the "
                      "push, and predicts how the state will change.") as tr:
            self.play(FadeIn(count), run_time=0.8)
            self.play(LaggedStart(*[FadeIn(n) for n in nets], lag_ratio=0.2), FadeIn(net_tag), run_time=1.6)
            self.wait(max(0.1, tr.get_remaining_duration() - 2.4))
            self.play(FadeIn(inp), GrowArrow(arrows[0]), run_time=1.0)
            self.play(GrowArrow(arrows[1]), FadeIn(out), run_time=1.0)
        end_act(self)

        names = ["cart position", "pole angle", "cart speed", "pole speed"]
        table = VGroup(*[VGroup(T(n, size=32), T(f"{num(p)} %", size=40, color=LEARN_C)).arrange(RIGHT, buff=0.6)
                         for n, p in zip(names, PCT)])
        for row in table:
            row[0].move_to([-0.5, 0, 0], aligned_edge=RIGHT)
            row[1].move_to([0.5, 0, 0], aligned_edge=LEFT)
        table.arrange(DOWN, buff=0.35, center=False)
        for row in table:
            row.shift((-0.5 - row[0].get_right()[0]) * RIGHT)
        table.move_to([0.4, -0.3, 0])
        head = T("one step ahead: error as a share of the change", size=34).next_to(table, UP, buff=0.6)
        with self.say("One step ahead, they are excellent. Their error is well under one percent of the change "
                      "itself.") as tr:
            self.play(FadeIn(head), run_time=1.0)
            self.play(LaggedStart(*[FadeIn(r) for r in table], lag_ratio=0.3), run_time=max(1.5, tr.get_remaining_duration()))
        self.wait(0.6)
        end_act(self)

    def compound(self):
        pivot, L = np.array([-3.6, -0.4, 0]), 2.2
        ring = DashedVMobject(Circle(radius=L, color=FAINT, stroke_width=2).move_to(pivot), num_dashes=60)

        def poles(i):
            g = VGroup()
            for e in range(5):
                th = MEMBERS[e, i, 1]
                g.add(Line(pivot, pivot + L * np.array([-np.sin(th), np.cos(th), 0]), color=LEARN_C, stroke_width=4)
                      .set_opacity(0.75))
            th = REAL_LEAN[i, 1]
            g.add(DashedLine(pivot, pivot + L * np.array([-np.sin(th), np.cos(th), 0]), color=REF_C, stroke_width=5,
                             dash_length=0.12))
            g.add(Dot(pivot, radius=0.08, color=INK))
            return g

        fan = poles(0)
        clock = VGroup(T("t =", size=32), DecimalNumber(0, num_decimal_places=2, font_size=40), T("s", size=32))
        clock.arrange(RIGHT, buff=0.15).move_to([-3.6, 2.6, 0])
        key = VGroup(VGroup(Line(ORIGIN, 0.6 * RIGHT, color=LEARN_C, stroke_width=4), label("imagined, one per network", size=26)).arrange(RIGHT, buff=0.2),
                     VGroup(DashedLine(ORIGIN, 0.6 * RIGHT, color=REF_C, stroke_width=5, dash_length=0.12), label("real", size=26)).arrange(RIGHT, buff=0.2))
        key.arrange(DOWN, aligned_edge=LEFT, buff=0.2).move_to([-3.6, -3.05, 0])
        last = len(U_LEAN)
        with self.say("But a planner asks about many steps ahead, and then the model has to be fed its own "
                      "guesses.") as tr:
            self.play(Create(ring), FadeIn(fan), FadeIn(key), FadeIn(clock), run_time=1.4)
            self.wait(max(0.1, tr.get_remaining_duration()))

        def advance(start, stop, run_time):
            def upd(m, al):
                i = int(round(start + al * (stop - start)))
                m.become(VGroup(poles(i), clock.copy()))
                m[1][1].set_value(i * DT).next_to(m[1][0], RIGHT, buff=0.15)
                m[1][2].next_to(m[1][1], RIGHT, buff=0.15)
            group = VGroup(fan, clock)
            self.play(UpdateFromAlphaFunc(group, upd, rate_func=linear), run_time=run_time)

        with self.say("For half a second, the five imagined poles and the real one move as one. Then the pole falls, "
                      "and the networks no longer agree on which way.") as tr:
            advance(0, 25, max(2.0, tr.get_remaining_duration() * 0.4))
            advance(25, last, max(2.0, tr.get_remaining_duration()))

        # drift against the horizon, on logarithmic axes (log10 of steps and of distance)
        # x: log10 of the steps; y: log10 of the distance, drawn shifted up by 5 so that the x axis lies at 10^-5
        axes = Axes(x_range=[0, 1.8, 1], y_range=[0, 3.5, 1], x_length=5.4, y_length=4.2, tips=False,
                    axis_config={"color": MUTED, "stroke_width": 2})
        axes.move_to([3.4, -0.1, 0])
        P = lambda a, v: axes.c2p(a, v + 5)                                  # (log10 steps, log10 distance) -> screen
        xt = VGroup(*[MathTex(f"{v}", font_size=30, color=MUTED).next_to(P(np.log10(v), -5), DOWN, buff=0.15)
                      for v in (1, 10, 50)])
        yt = VGroup(*[MathTex(f"10^{{{k}}}", font_size=30, color=MUTED).next_to(P(0, k), LEFT, buff=0.15)
                      for k in (-4, -3, -2)])
        x_name = label("steps ahead", size=26).next_to(xt, DOWN, buff=0.12)
        y_name = label("drift from the real rollout", size=26).next_to(axes, UP, buff=0.2)
        steps = np.arange(1, 51)
        model_line = curve([P(a, b) for a, b in zip(np.log10(steps), np.log10(DRIFT))], LEARN_C, 5)
        guide = DashedVMobject(curve([P(a, b) for a, b in zip(np.log10(steps), np.log10(DRIFT[0] * steps))],
                                     MUTED, 3), num_dashes=30)
        key_start = P(0.5, -4.55)                                            # empty corner, below both curves
        guide_tag = VGroup(DashedLine(key_start, key_start + 0.5 * RIGHT, color=MUTED, stroke_width=3, dash_length=0.08),
                           label("if errors just added up", size=26))
        guide_tag[1].next_to(guide_tag[0], RIGHT, buff=0.15)
        ratio = T(f"{GROWTH:.0f} ×", size=48, color=EMPH).move_to(P(0.55, -1.75))
        ratio_tag = label("the one-step error", size=26, color=EMPH).next_to(ratio, DOWN, buff=0.1)
        with self.say("Over a hundred starts, the drift after one second is about two hundred times the error of a "
                      "single step. Small errors in speed pile up in the angle, step after step.") as tr:
            self.play(FadeOut(key), Create(axes), FadeIn(xt), FadeIn(yt), FadeIn(x_name), FadeIn(y_name), run_time=1.4)
            self.play(Create(model_line), run_time=2.4)
            self.play(FadeIn(ratio), FadeIn(ratio_tag), run_time=1.0)
            self.wait(max(0.1, tr.get_remaining_duration() - 1.6))
            self.play(Create(guide), FadeIn(guide_tag), run_time=1.6)
        self.wait(0.8)
        end_act(self)

    # ------------------------------------------------------------------------------------- act 2: planning in a dream
    def dream(self):
        o, s = np.array([-4.6, -1.3, 0]), 1.6
        track = rail(o, s, half=1.2)
        cp = cartpole(FAN["x"], 0.0, o, s)
        bubble = Ellipse(width=7.6, height=5.0, color=LEARN_C, stroke_width=3).move_to([2.6, 0.1, 0])
        bubble = DashedVMobject(bubble, num_dashes=60)
        puffs = VGroup(*[Circle(radius=r, color=LEARN_C, stroke_width=3).move_to(p)
                         for r, p in [(0.12, [-3.5, -0.2, 0]), (0.18, [-2.9, 0.1, 0]), (0.25, [-2.15, 0.35, 0])]])
        axes = Axes(x_range=[0, 0.6, 0.2], y_range=[0, 120, 30], x_length=5.2, y_length=3.1, tips=False,
                    axis_config={"color": MUTED, "stroke_width": 2}).move_to([2.7, -0.15, 0])
        x_name = label("seconds ahead", size=26).next_to(axes, DOWN, buff=0.15)
        y_name = label("angle from upright", size=26).next_to(axes, UP, buff=0.15)
        ticks = VGroup(*[MathTex(t, font_size=28, color=MUTED).next_to(axes.c2p(0, v), LEFT, buff=0.12)
                         for t, v in ((r"90^\circ", 90),)],
                       *[MathTex(t, font_size=28, color=MUTED).next_to(axes.c2p(v, 0), DOWN, buff=0.12)
                         for t, v in (("0.6", 0.6),)])
        tt = DT * np.arange(FAN["X"].shape[1])
        off = lambda X: np.minimum(np.abs(np.rad2deg(wrap_angle(X[..., 1]))), 120)
        w = FAN["weights"] / FAN["weights"].max()
        order = np.argsort(w)
        futures = VGroup(*[curve([axes.c2p(t, a) for t, a in zip(tt, off(FAN["X"][k]))], LEARN_C, 1.5, 0.25)
                           for k in order])
        weighted = VGroup(*[curve([axes.c2p(t, a) for t, a in zip(tt, off(FAN["X"][k]))], LEARN_C, 1.5,
                                  0.03 + 0.8 * w[k]) for k in order])
        plan = curve([axes.c2p(t, a) for t, a in zip(tt, off(FAN_PLAN))], LEARN_C, 6)
        real = DashedVMobject(curve([axes.c2p(t, a) for t, a in zip(tt, off(FAN_REAL))], REF_C, 4), num_dashes=24)
        with self.say("Planning is Part nine's method, unchanged. At every step, sample a few hundred pushes for the "
                      "next moment, and imagine each one inside the learned model.") as tr:
            self.play(FadeIn(track), FadeIn(cp), run_time=0.8)
            self.play(LaggedStart(*[FadeIn(p) for p in puffs], lag_ratio=0.3), Create(bubble), run_time=1.6)
            self.play(Create(axes), FadeIn(ticks), FadeIn(x_name), FadeIn(y_name), run_time=1.0)
            self.wait(max(0.1, tr.get_remaining_duration() - 3.0))
            self.play(LaggedStart(*[Create(f) for f in futures], lag_ratio=0.005), run_time=3.0)
        with self.say("Weight the cheap futures most, average them, make one real push, then look again and plan "
                      "again.") as tr:
            self.play(Transform(futures, weighted), run_time=1.6)
            self.play(Create(plan), run_time=1.2)
            self.wait(max(0.1, tr.get_remaining_duration() - 1.4))
            self.play(Create(real), run_time=1.4)
        end_act(self)

        o, s = np.array([-2.6, -0.9, 0]), 2.0
        track = rail(o, s, half=1.6)
        mob = cartpole(X_MODEL[0], U_MODEL[0, 0], o, s)
        tag = label("planning through the learned model", size=30, color=LEARN_C).move_to([-2.6, 2.4, 0])
        cost = VGroup(T(f"{256} futures × {30} steps", size=34),
                      T(f"= {IMAGINED_STEPS:,} imagined steps".replace(",", " "), size=34, color=LEARN_C),
                      label("per decision, through five networks", size=28)).arrange(DOWN, buff=0.2)
        cost.move_to([3.7, -0.6, 0])
        last = len(U_MODEL)
        with self.say("Through the learned model, the real pole swings up and stays up, just as with the true "
                      "equations. The price is computation: every decision imagines seven thousand six hundred and "
                      "eighty steps through five networks.") as tr:
            self.play(FadeIn(track), FadeIn(mob), FadeIn(tag), run_time=0.8)
            self.play(rebuild(mob, lambda al: cartpole(X_MODEL[int(round(al * last))],
                                                       U_MODEL[min(int(round(al * last)), last - 1), 0], o, s),
                              rate_func=linear), run_time=5.0)
            self.wait(max(0.1, tr.get_remaining_duration() - 1.6))
            self.play(FadeIn(cost, shift=0.2 * UP), run_time=1.6)
        self.wait(0.8)
        end_act(self)

    # ------------------------------------------------------------------------------------- act 3: disagreement
    def disagreement(self):
        W, H, c = 7.2, 4.2, np.array([0.3, -0.35, 0])
        nx, ny = len(ANGLES), len(RATES)
        cw, ch = W / nx, H / ny
        lo, hi = np.log10(DISAGREE.min()), np.log10(DISAGREE.max())
        v = (np.log10(DISAGREE) - lo) / (hi - lo)                          # 0 darkest, 1 brightest
        rgba = np.zeros(v.shape + (4,), dtype=np.uint8)
        rgba[..., :3] = (255 * color_to_rgb(LEARN_C)).astype(np.uint8)
        rgba[..., 3] = (255 * (0.04 + 0.9 * v)).astype(np.uint8)
        cells = ImageMobject(rgba[::-1])                                   # image rows run downwards; speeds upwards
        cells.stretch_to_fit_width(W).stretch_to_fit_height(H).move_to(c)
        frame = Rectangle(width=W, height=H, color=MUTED, stroke_width=2).move_to(c)

        def at(theta, rate):
            return c + np.array([theta / np.pi * W / 2, rate / 15 * H / 2, 0])

        dots = VGroup(*[Dot(at(wrap_angle(x[1]), x[3]), radius=0.035, color=REF_C)
                        for x in SCARCE_DATA["x"] if abs(x[3]) < 15])
        ticks = VGroup(*[label(t, size=26).next_to(at(a, -15), DOWN, buff=0.15)
                         for t, a in (("hanging", -np.pi + 0.35), ("upright", 0.0), ("hanging", np.pi - 0.35))])
        x_name = label("pole angle", size=28).next_to(ticks, DOWN, buff=0.12)
        y_name = label("pole speed", size=28).rotate(PI / 2).next_to(frame, LEFT, buff=0.3)
        title = T("what the model has seen", size=34).next_to(frame, UP, buff=0.3)
        with self.say("With little data there is a catch. Here the model has seen only four seconds of random "
                      "pushes, starting from hanging.") as tr:
            self.play(Create(frame), FadeIn(ticks), FadeIn(x_name), FadeIn(y_name), FadeIn(title), run_time=1.2)
            self.play(LaggedStart(*[FadeIn(d) for d in dots], lag_ratio=0.01), run_time=max(1.5, tr.get_remaining_duration()))
        title2 = T("where the five networks disagree", size=34, color=LEARN_C).move_to(title)
        with self.say("Where the data are dense, the five networks agree. Away from the data, each one guesses in its "
                      "own way, and their disagreement lights up.") as tr:
            self.wait(max(0.1, tr.get_remaining_duration() * 0.35))
            self.add(cells, dots)                                    # the map under the dots
            self.play(FadeIn(cells), Transform(title, title2), run_time=max(2.0, tr.get_remaining_duration()))
        self.wait(0.6)

        mapgroup = Group(cells, frame, dots, ticks, x_name, y_name, title)
        bars_axes_y0 = -2.3
        xs = [2.3, 3.9, 5.5]
        scale = 3.6 / GAPS[0]
        bars = VGroup(*[Rectangle(width=0.9, height=max(g * scale, 0.02), stroke_width=0)
                        .set_fill(LEARN_C, 0.8).move_to([x, bars_axes_y0 + g * scale / 2, 0]) for x, g in zip(xs, GAPS)])
        values = VGroup(*[T(f"{num(g)} rad", size=26).next_to(b, UP, buff=0.12) for g, b in zip(GAPS, bars)])
        names = VGroup(*[label(n, size=26).move_to([x, bars_axes_y0 - 0.35, 0])
                         for n, x in zip(("none", "10", "100"), xs)])
        base = Line([1.7, bars_axes_y0, 0], [6.1, bars_axes_y0, 0], color=MUTED, stroke_width=2)
        weight_name = label("weight of the disagreement in the cost", size=26).move_to([3.9, bars_axes_y0 - 0.8, 0])
        bar_title = VGroup(T("what the plan expects", size=30), T("against what it does", size=30)).arrange(DOWN, buff=0.1)
        bar_title.move_to([3.9, 2.6, 0])
        with self.say("A planner searching through such a model finds the places where it is wrong in the planner's "
                      "favour, and believes them. Add the disagreement to the cost, and the planner keeps to futures "
                      "the model can vouch for.") as tr:
            self.play(mapgroup.animate.scale(0.62).move_to([-3.2, 0.0, 0]), run_time=1.4)
            self.play(FadeIn(bar_title), Create(base), FadeIn(weight_name), FadeIn(names[0]), GrowFromEdge(bars[0], DOWN), FadeIn(values[0]),
                      run_time=1.4)
            self.wait(max(0.1, tr.get_remaining_duration() - 2.6))
            self.play(*[GrowFromEdge(b, DOWN) for b in bars[1:]], *[FadeIn(m) for m in (*names[1:], *values[1:])],
                      run_time=2.6)
        with self.say("The gap between what a plan expects and what it actually does shrinks about four times.") as tr:
            self.play(Indicate(values[0], color=EMPH), Indicate(values[2], color=EMPH), run_time=max(1.5, tr.duration - 0.5))
        end_act(self)

        y0, scale = -1.9, 3.6 / E_LONG
        groups = [("disagreement", D_SAME, D_LONG, -3.0), ("actual error", E_SAME, E_LONG, 2.6)]
        mobs = VGroup()
        for name, a, b, x in groups:
            ba = Rectangle(width=1.0, height=max(a * scale, 0.03), stroke_width=0).set_fill(REF_C, 0.8)
            bb = Rectangle(width=1.0, height=max(b * scale, 0.03), stroke_width=0).set_fill(EMPH, 0.9)
            ba.move_to([x - 0.75, y0 + ba.height / 2, 0])
            bb.move_to([x + 0.75, y0 + bb.height / 2, 0])
            va, vb = T(num(a, 3), size=26).next_to(ba, UP, buff=0.12), T(num(b, 3), size=26).next_to(bb, UP, buff=0.12)
            head = T(name, size=34).move_to([x, 2.4, 0])
            base = Line([x - 1.6, y0, 0], [x + 1.6, y0, 0], color=MUTED, stroke_width=2)
            mobs.add(VGroup(head, base, ba, bb, va, vb))
        key = VGroup(VGroup(Square(0.3, stroke_width=0).set_fill(REF_C, 0.8), label("the pole it learned on", size=26)).arrange(RIGHT, buff=0.2),
                     VGroup(Square(0.3, stroke_width=0).set_fill(EMPH, 0.9), label("a pole half as long again", size=26)).arrange(RIGHT, buff=0.2))
        key.arrange(RIGHT, buff=0.8).move_to([0, -2.75, 0])
        with self.say("One warning. Disagreement looks only at the inputs. Make the real pole half as long again, and "
                      "the five networks agree exactly as before, while all of them are wrong.") as tr:
            self.play(FadeIn(mobs[0][:3]), FadeIn(mobs[0][4]), FadeIn(key[0]), FadeIn(mobs[1][:3]), FadeIn(mobs[1][4]),
                      run_time=1.6)
            self.wait(max(0.1, tr.get_remaining_duration() - 5.0))
            self.play(FadeIn(key[1]), GrowFromEdge(mobs[0][3], DOWN), FadeIn(mobs[0][5]), run_time=1.6)
            self.play(GrowFromEdge(mobs[1][3], DOWN), FadeIn(mobs[1][5]), run_time=1.6)
            self.play(Indicate(mobs[1][3], color=EMPH, scale_factor=1.05), run_time=1.4)
        self.wait(0.8)
        end_act(self)

    # ------------------------------------------------------------------------------------- act 4: learn while acting
    def learn_while_acting(self):
        centre, rx, ry = np.array([-4.0, -0.3, 0]), 1.7, 1.6
        nodes = [("plan through\nthe model", 90, LEARN_C), ("act on\nthe robot", 0, INK), ("add to\nthe data", -90, REF_C),
                 ("retrain\nthe model", 180, LEARN_C)]
        boxes = VGroup()
        for text, ang, col in nodes:
            t = T(text, size=28, color=col, line_spacing=0.8)
            boxes.add(t.move_to(centre + np.array([rx * np.cos(ang * DEGREES), ry * np.sin(ang * DEGREES), 0])))
        arrows = VGroup(*[CurvedArrow(_edge(boxes[k], boxes[(k + 1) % 4]), _edge(boxes[(k + 1) % 4], boxes[k]),
                                      angle=-PI / 3, color=MUTED, stroke_width=3, tip_length=0.18) for k in range(4)])
        with self.say("Now let the robot learn while it acts. Plan with the current model, act, add what happened to "
                      "the data, retrain, and repeat.") as tr:
            self.play(FadeIn(boxes[0]), run_time=0.8)
            for k in range(3):
                self.play(Create(arrows[k]), FadeIn(boxes[k + 1]), run_time=max(0.8, (tr.get_remaining_duration() - 0.3) / (4 - k)))
            self.play(Create(arrows[3]), run_time=max(0.8, tr.get_remaining_duration() - 0.2))
        rows = VGroup()
        for e, (steps, up) in enumerate(zip(MB_LOG["real_steps"], MB_LOG["upright_steps"])):
            what = "random pushes" if e == 0 else ("held upright" if up >= 50 else "falls")
            rows.add(VGroup(T(f"episode {e}", size=30), T(what, size=30, color=EMPH if up >= 50 else MUTED),
                            T(f"{steps} real steps", size=28, color=MUTED)).arrange(RIGHT, buff=0.4))
        rows.arrange(DOWN, buff=0.45, aligned_edge=LEFT).move_to([3.0, 0.2, 0])
        total = T(f"{MB_STEPS} real steps = {MB_STEPS * DT:.0f} seconds", size=34, color=EMPH).next_to(rows, DOWN, buff=0.6)
        with self.say("The first planned attempt fails, because the model is wrong exactly where the plan goes. Its "
                      "data fix that. After six hundred real steps, twelve seconds of the robot's life, the pole "
                      "swings up and stays up.") as tr:
            self.play(FadeIn(rows[0]), run_time=0.8)
            self.play(FadeIn(rows[1]), run_time=0.8)
            self.wait(max(0.1, tr.get_remaining_duration() - 4.0))
            self.play(FadeIn(rows[2]), run_time=1.0)
            self.play(Write(total), run_time=1.4)
        end_act(self)

        y = -0.4
        axis = Line([-6.0, y, 0], [6.0, y, 0], color=MUTED, stroke_width=3)
        lo, hi = 2.0, 7.0
        at = lambda n: np.array([-6.0 + 12.0 * (np.log10(n) - lo) / (hi - lo), y, 0])
        ticks = VGroup(*[VGroup(Line(at(10 ** k) + 0.1 * UP, at(10 ** k) + 0.1 * DOWN, color=MUTED, stroke_width=3),
                                MathTex(f"10^{{{k}}}", font_size=34, color=MUTED).next_to(at(10 ** k), DOWN, buff=0.25))
                         for k in range(2, 8)])
        axis_name = label("real interactions (logarithmic)", size=28).move_to([0, -2.6, 0])
        mb = VGroup(Dot(at(MB_STEPS), radius=0.16, color=LEARN_C),
                    T("model-based", size=32, color=LEARN_C), T(f"{MB_STEPS} steps", size=30))
        mb[1].next_to(mb[0], UP, buff=0.5)
        mb[2].next_to(mb[1], UP, buff=0.15)
        ppo = VGroup(Square(0.3, stroke_width=0).set_fill(INK, 1).move_to(at(PPO_STEPS)),
                     T("PPO, Part 14", size=32), T(f"{PPO_STEPS:,} steps".replace(",", " "), size=30))
        ppo[1].next_to(ppo[0], UP, buff=0.5)
        ppo[2].next_to(ppo[1], UP, buff=0.15)
        ppo_note = label("a rail and a different reward", size=26).next_to(ppo[0], DOWN, buff=0.85)
        with self.say("Model-free reinforcement learning, the method of Part fourteen, needed about a million real "
                      "steps for the same swing-up.") as tr:
            self.play(Create(axis), FadeIn(ticks), FadeIn(axis_name), FadeIn(mb), run_time=1.2)
            self.wait(max(0.1, tr.get_remaining_duration() - 3.6))
            self.play(FadeIn(ppo), run_time=1.2)
            self.play(FadeIn(ppo_note), Indicate(ppo[0], color=INK, scale_factor=1.4), run_time=max(1.0, tr.get_remaining_duration()))
        trade = T("A model turns real interactions into computation.", size=36, color=EMPH).move_to([0, 2.6, 0])
        fit(trade, 12.5)
        with self.say("That is the trade. A model turns real interactions into computation: worth it when "
                      "interactions are expensive, as they are on real hardware.") as tr:
            self.play(Write(trade), run_time=1.8)
            self.wait(max(0.1, tr.get_remaining_duration()))
        self.wait(0.6)
        end_act(self)

    # ------------------------------------------------------------------------------------- act 5: from pixels
    def pixels(self):
        h, y_true, y_dream = 1.55, 1.15, -1.55

        def framed(gray, height, at):
            img = picture(gray, height).move_to(at)
            return Group(img, Rectangle(width=height, height=height, color=MUTED, stroke_width=1.5).move_to(at))

        inputs = Group(framed(INPUT_FRAMES[0], 1.2, [-5.7, y_dream + 0.68, 0]),
                       framed(INPUT_FRAMES[1], 1.2, [-5.7, y_dream - 0.68, 0]))
        in_tag = label("two frames", size=26).next_to(inputs, UP, buff=0.15)
        z = VGroup(*[Rectangle(width=0.14, height=0.14, stroke_width=1, color=LEARN_C)
                     .set_fill(LEARN_C, 0.2 + 0.6 * ((k * 7) % 11) / 10) for k in range(32)])
        z.arrange_in_grid(8, 4, buff=0.04).move_to([-3.85, y_dream, 0])
        z_tag = label("32 numbers", size=26, color=LEARN_C).next_to(z, UP, buff=0.15)
        a1 = Arrow(inputs.get_right(), z.get_left(), buff=0.12, color=MUTED, stroke_width=3)
        xs = [-1.9, 0.2, 2.3, 4.4]
        true_row = Group(*[framed(f, h, [x, y_true, 0]) for f, x in zip(TRUE_FRAMES, xs)])
        dream_row = Group(*[framed(DREAM[k - 1], h, [x, y_dream, 0]) for k, x in zip(DREAM_KS, xs)])
        a2 = Arrow(z.get_right(), dream_row[0].get_left(), buff=0.12, color=MUTED, stroke_width=3)
        when = VGroup(*[label(f"{0.08 * k:.2f} s ahead", size=26).next_to(f, UP, buff=0.12)
                        for k, f in zip(DREAM_KS, true_row)])
        true_tags = VGroup(*[T(f"θ = {num(t)}", size=26, color=REF_C).next_to(f, DOWN, buff=0.1)
                             for t, f in zip(TRUE_THETA, true_row)])
        dream_tags = VGroup(*[T(f"θ ≈ {num(t)}", size=26, color=LEARN_C).next_to(f, DOWN, buff=0.1)
                              for t, f in zip(DREAM_THETA, dream_row)])
        row_names = VGroup(label("camera", size=26, color=REF_C).next_to(true_row, RIGHT, buff=0.2),
                           label("dream", size=26, color=LEARN_C).next_to(dream_row, RIGHT, buff=0.2))
        with self.say("The same idea works from a camera. Encode two frames into thirty two numbers, step those "
                      "numbers forward, and draw what the model expects to see.") as tr:
            self.play(FadeIn(inputs), FadeIn(in_tag), run_time=1.0)
            self.play(GrowArrow(a1), FadeIn(z), FadeIn(z_tag), run_time=1.2)
            self.wait(max(0.1, tr.get_remaining_duration() - 2.6))
            self.play(GrowArrow(a2), LaggedStart(*[FadeIn(f) for f in dream_row], lag_ratio=0.3), FadeIn(row_names[1]),
                      run_time=2.6)
        with self.say("Next to the real frames, the dreamed pole is blurred, but it swings to the right angle, more "
                      "than a second into the future.") as tr:
            self.play(LaggedStart(*[FadeIn(f) for f in true_row], lag_ratio=0.2), FadeIn(when), FadeIn(row_names[0]),
                      run_time=1.6)
            self.wait(max(0.1, tr.get_remaining_duration() - 2.0))
            self.play(FadeIn(true_tags), FadeIn(dream_tags), run_time=2.0)
        self.wait(1.0)
        end_act(self)


def _edge(a, b):
    """The point where the line from a's centre towards b's centre leaves a's bounding box, a little outside."""
    d = b.get_center() - a.get_center()
    d = d / np.linalg.norm(d)
    tx = a.width / 2 / abs(d[0]) if abs(d[0]) > 1e-9 else np.inf
    ty = a.height / 2 / abs(d[1]) if abs(d[1]) > 1e-9 else np.inf
    return a.get_center() + d * (min(tx, ty) + 0.15)
