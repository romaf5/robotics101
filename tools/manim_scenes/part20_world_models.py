"""Part 20 - world models.

Hook: the cart-pole's derived equations dissolve; a real rollout and an imagined one start together and part.
Act 1: records of (state, push, next state) train five networks; one step ahead they are excellent, but fed their own
guesses the five imagined poles fan out, and the drift after one second is hundreds of times the one-step error.
Act 2: MPPI's fan of imagined futures inside a dream bubble; the real cart-pole swings up through the learned model.
Act 3: with scarce data the members' disagreement lights up off the data; a penalty on it shrinks the gap between
what a plan expects and what it does; and disagreement cannot see a changed world.  Act 4: the loop that learns
while it acts, and real steps on a logarithmic axis against PPO's.  Act 5: a latent model dreams camera frames.

Everything drawn is computed by r101 when the scene renders (an ensemble trained on the CPU, MPPI through it, the
model-based loop, five PPO runs, the shipped latent model).  The facts the narration states in words are asserted.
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
    """Mean gap (rad) between the plan as imagined and as carried out, and the real steps within 0.3 rad of upright."""
    rng, seen, mean_step = np.random.default_rng(0), [], model_step_fn(SCARCE, "cpu")
    F_model = model_step_fn(SCARCE, "cpu", disagreement=seen)

    def cost(X, U):
        c = swingup_cost(X, U) + weight * np.sum(seen, axis=0)
        seen.clear()
        return c

    x, plan, gaps, X = X_DOWN.copy(), np.zeros((30, 1)), [], [X_DOWN.copy()]
    for _ in range(steps):
        plan, _ = mppi(F_model, cost, x, plan, n_samples=256, sigma=4.0, lam=1.0, rng=rng, u_limit=U_MAX)
        gaps.append(np.abs(wrap_angle(rollout(mean_step, x, plan)[:, 1] - rollout(STEP, x, plan)[:, 1])).max())
        x = STEP(x, plan[0])
        plan = np.vstack([plan[1:], plan[-1:]])
        X.append(x)
    return float(np.mean(gaps)), int(np.sum(np.abs(wrap_angle(np.array(X)[:, 1])) < 0.3))


WEIGHTS, GAP_STEPS = (0.0, 10.0, 100.0), 70
GAPS, UPRIGHT = zip(*[mean_gap(w, GAP_STEPS) for w in WEIGHTS])
assert GAPS[0] > GAPS[1] > GAPS[2] and 3 < GAPS[0] / GAPS[2] < 5   # "shrinks about fourfold"
assert max(UPRIGHT[1:]) <= UPRIGHT[0]                             # "but the real pole spends no more time upright"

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

# ---- Act 4: learning while acting (five seeds, every real state kept), and PPO on Part 14's parallel cart-poles
def mbrl_run(seed):
    """The notebook's 20.6 loop for one seed, with a log of every real state and force: (log, states, forces)."""
    visited, pushes = [], []

    def real_robot(x, u):
        visited.append(STEP(x, u))
        pushes.append(np.array(u, dtype=float).reshape(1))
        return visited[-1]

    _, log = mbrl_swingup(real_robot, 15, seed=seed, stop_when_upright=50)
    return log, np.array(visited), np.array(pushes)


MB_RUNS = [mbrl_run(s) for s in range(5)]
MB_LOG, _VISITED, _PUSHES = MB_RUNS[0]
MB_STEPS = MB_LOG["real_steps"][-1]
assert MB_STEPS == 600 and MB_LOG["upright_steps"][1] == 0 and MB_LOG["upright_steps"][-1] >= 150
#   "the first planned attempt fails ... after six hundred real steps, twelve seconds, the pole swings up and stays up"
assert np.isclose(MB_STEPS * DT, 12.0)
EPISODES = [(np.vstack([X_DOWN, _VISITED[200 * e:200 * (e + 1)]]), _PUSHES[200 * e:200 * (e + 1)]) for e in (1, 2)]
MB_STEPS5 = np.array([log["real_steps"][-1] for log, _, _ in MB_RUNS])
MB_FAR = np.array([np.abs(X[-200:, 0]).max() for _, X, _ in MB_RUNS])   # farthest from p = 0 in the held episode
OFF_RAIL = MB_FAR > 2.4
assert OFF_RAIL.sum() == 3                       # "in three of the five runs it went past where the rail would stop it"
torch.set_num_threads(4)
PPO_STEPS5 = []
for _s in range(5):
    _, _, _PPO_LOG = ppo_train(BatchedCartPole(256, "cpu", "swingup", seed=_s), 1_500_000, lr=1e-3, seed=_s)
    _ret = np.nan_to_num(np.array(_PPO_LOG["return"]), nan=0.0)
    assert (_ret > 180).any()
    PPO_STEPS5.append(int(np.array(_PPO_LOG["steps"])[np.argmax(_ret > 180)]))
PPO_STEPS5 = np.array(PPO_STEPS5)
assert np.all((5e5 < PPO_STEPS5) & (PPO_STEPS5 < 2e6))           # "about a million"
RATIO = np.median(PPO_STEPS5) / np.median(MB_STEPS5)
assert round(np.log10(RATIO)) == 3                                # "three orders of magnitude more"

# ---- Act 5: the shipped latent model imagines a held-out sequence (the first of the notebook's 20.7)
LATENT = load_worldmodel(str(pathlib.Path(__file__).resolve().parents[2] / "checkpoints" / "latent_cartpole.pt")).eval()
torch.set_num_threads(4)
HELD_OUT = trajectories(STEP, 100, 21, np.random.default_rng(7))  # the notebook's 100 test sequences of 20.7
_dreams = torch.stack([imagine(LATENT, render_cartpole(torch.tensor(HELD_OUT["x"][i, :2])), HELD_OUT["u"][i, 1:21])
                       for i in range(100)])                      # (100, 20, 64, 64): latent steps 1..20
_theta_hat = estimate_angle(_dreams.reshape(-1, 64, 64))[0].reshape(100, 20)
ERR_KS = np.arange(2, 21)
_rows = np.array([wm.angle_errors(_theta_hat[:, k - 1], HELD_OUT, steps=k)[:3] for k in ERR_KS])
ERR_DREAM, ERR_GUESS = _rows[:, 0], _rows[:, 1:].min(1)          # the dream, and the better guess without dynamics
EARLY, LATE = 0.08 * ERR_KS <= 1.0, 0.08 * ERR_KS >= 1.28        # the first second; the last third of a second
ERR_EARLY, ERR_LATE = ERR_DREAM[EARLY].mean(), ERR_DREAM[LATE].mean()
assert ERR_EARLY < 0.35 and ERR_EARLY < ERR_GUESS[EARLY].mean() / 3  # "close to the right angle for about a second"
assert ERR_LATE > 1.5 * ERR_EARLY                                   # "and then it drifts"
assert np.all(ERR_DREAM < ERR_GUESS)
SEQ_X, SEQ_U = HELD_OUT["x"][0], HELD_OUT["u"][0]                 # the first test sequence, as in the notebook's strip
DREAM = _dreams[0].numpy()
DREAM_KS = [1, 5, 10, 20]
DREAM_THETA = _theta_hat[0, [k - 1 for k in DREAM_KS]]
TRUE_THETA = wrap_angle(SEQ_X[[1 + k for k in DREAM_KS], 1])
TRUE_FRAMES = render_cartpole(torch.tensor(SEQ_X[[1 + k for k in DREAM_KS]])).numpy()
INPUT_FRAMES = render_cartpole(torch.tensor(SEQ_X[:2])).numpy()
with torch.no_grad():                                             # the 32 numbers at every latent step, for the picture
    _z = [LATENT.encode(torch.tensor(INPUT_FRAMES)[None])]
    for _u in SEQ_U[1:21]:
        _z.append(LATENT.step(_z[-1], torch.tensor(_u, dtype=torch.float32)[None]))
Z_STEPS = torch.cat(_z).numpy()                                   # (21, 32)
assert LATENT.config["latent"] == 32                              # "thirty two numbers"


# ------------------------------------------------------------------------------------------------ drawing helpers
def num(v, places=2):
    """A number as on-screen text with a real minus sign."""
    return f"{round(float(v), places) + 0.0:.{places}f}".replace("-", "−")         # never "−0.0"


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


def follow(x, u, origin, s, half):
    """The cart-pole seen by a camera that follows the cart: the cart stays at `origin`, the rail's metre marks slide
    past within ±half metres, and a readout gives the cart's position p.  The same structure for every state."""
    p = x[0]
    track = Line(origin + s * half * LEFT, origin + s * half * RIGHT, color=MUTED, stroke_width=2)
    marks = VGroup()
    for j in range(-3, 4):                                      # metre marks around the cart; those out of view hidden
        d = np.floor(p) + j - p
        marks.add(Line(origin + s * d * RIGHT + 0.12 * UP, origin + s * d * RIGHT + 0.12 * DOWN, color=MUTED,
                       stroke_width=2).set_opacity(1.0 if abs(d) <= half else 0.0))
    body = cartpole(np.array([0.0, x[1], x[2], x[3]]), u, origin, s)
    readout = label(f"cart at p = {num(p, 1)} m", size=28).move_to(origin + 1.35 * DOWN + 0.2 * LEFT, aligned_edge=LEFT)
    return VGroup(track, marks, body, readout)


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

    def wait_until(self, tr, fraction):
        """Wait until `fraction` of the narration line `tr` has been spoken (at least a tenth of a second)."""
        self.wait(max(0.1, fraction * tr.duration - (tr.duration - tr.get_remaining_duration())))

    @staticmethod
    def where(tr, phrase):
        """The fraction of the narration line `tr` spoken when `phrase` begins (by characters)."""
        text = tr.data["input_text"]
        assert phrase in text, (phrase, text)
        return text.index(phrase) / len(text)

    # ------------------------------------------------------------------------------------- hook
    def hook(self):
        o, s = np.array([-3.4, -1.2, 0]), 2.4
        track = rail(o, s, half=1.2)
        real = cartpole(REAL_LEAN[0], 0.0, o, s)[1:]                    # no force bar: it would cross the dream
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
        # a key in the empty corner above the track, so that no label sits next to the wrong pole once they part
        key = VGroup(*[VGroup(VGroup(Line(ORIGIN, 0.5 * UP, color=c, stroke_width=6), Dot(0.5 * UP, radius=0.1, color=d)),
                              label(t, size=28, color=tc)).arrange(RIGHT, buff=0.25)
                       for c, d, t, tc in ((LINK_C, Q_C, "real", REF_C), (LEARN_C, LEARN_C, "imagined", LEARN_C))])
        key.arrange(RIGHT, buff=0.7).move_to([-3.4, 1.9, 0])
        last = len(U_LEAN)

        def both(alpha):
            i = int(round(alpha * last))
            return VGroup(ghost(MEMBERS[FAR, i], o, s)[1:], cartpole(REAL_LEAN[i], 0.0, o, s)[1:])

        pair = VGroup(dream[1:], real)
        with self.say("So let the robot learn its physics from what it sees, and then plan inside what it learned. "
                      "That is a world model.") as tr:
            self.play(FadeOut(unknown), FadeIn(key[0]), run_time=1.0)
            self.wait(max(0.1, tr.duration * 0.45 - 1.0))
            self.play(FadeIn(pair[0]), FadeIn(key[1]), run_time=1.2)    # "plan inside what it learned"
            self.remove(real, pair[0])
            self.add(pair)
            self.play(Indicate(pair[0], color=LEARN_C, scale_factor=1.05), run_time=1.4)
            self.wait(max(0.1, tr.get_remaining_duration()))
        question = T("How far can a robot trust what it imagines?", size=40, color=LIT_C).move_to([3.0, 1.6, 0])
        fit(question, 6.4)
        with self.say("Real and imagined start as one, then part. How far can a robot trust what it "
                      "imagines?") as tr:
            self.play(rebuild(pair, both, rate_func=linear), run_time=tr.duration * 0.5)   # "start as one, then part"
            self.play(Write(question), run_time=max(1.2, tr.get_remaining_duration()))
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
        table = VGroup(*[VGroup(T(n, size=32), T(f"{num(p)}%", size=40, color=LEARN_C)).arrange(RIGHT, buff=0.6)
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

        def advance(start, stop, run_time):
            def upd(m, al):
                i = int(round(start + al * (stop - start)))
                m.become(VGroup(poles(i), clock.copy()))
                m[1][1].set_value(i * DT).next_to(m[1][0], RIGHT, buff=0.15)
                m[1][2].next_to(m[1][1], RIGHT, buff=0.15)
            group = VGroup(fan, clock)
            self.play(UpdateFromAlphaFunc(group, upd, rate_func=linear), run_time=run_time)

        first = 8                                    # the dial starts as the model is "fed its own guesses"
        with self.say("But a planner asks about many steps ahead, and then the model has to be fed its own "
                      "guesses.") as tr:
            self.play(Create(ring), FadeIn(fan), FadeIn(key), FadeIn(clock), run_time=1.4)
            self.wait(max(0.1, tr.duration * 0.45 - 1.4))
            advance(0, first, max(1.0, tr.get_remaining_duration()))

        with self.say("For half a second, the five imagined poles and the real one move as one. Then the pole falls, "
                      "and the networks no longer agree on which way.") as tr:
            advance(first, 25, max(2.0, tr.get_remaining_duration() * 0.4))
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
        # one step's error times the number of steps: a straight line on log-log axes, drawn out to step 50
        guide = DashedLine(P(0, np.log10(DRIFT[0])), P(np.log10(50), np.log10(50 * DRIFT[0])), color=MUTED,
                           stroke_width=3, dash_length=0.12)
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
        # the bubble leaves room for the tick labels inside its dashed outline (|x| <= 6.6)
        bubble = Ellipse(width=8.3, height=5.8, color=LEARN_C, stroke_width=3).move_to([2.4, 0.0, 0])   # to x = 6.55
        bubble = DashedVMobject(bubble, num_dashes=64)
        puffs = VGroup(*[Circle(radius=r, color=LEARN_C, stroke_width=3).move_to(p)
                         for r, p in [(0.1, [-3.6, -0.3, 0]), (0.16, [-3.05, 0.0, 0]), (0.22, [-2.45, 0.25, 0])]])
        axes = Axes(x_range=[0, 0.6, 0.2], y_range=[0, 120, 30], x_length=4.8, y_length=3.0, tips=False,
                    axis_config={"color": MUTED, "stroke_width": 2}).move_to([2.5, -0.05, 0])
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
            # "sample a few hundred pushes ... and imagine each one": the futures are drawn while that is said
            self.play(LaggedStart(*[Create(f) for f in futures], lag_ratio=0.005),
                      run_time=max(3.0, tr.get_remaining_duration()))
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
        cost.move_to([3.55, 0.9, 0])
        last = len(U_MODEL)
        with self.say("Through the learned model, the real pole swings up and stays up, just as with the true "
                      "equations. The price is computation: every decision imagines seven thousand six hundred and "
                      "eighty steps through five networks.") as tr:
            self.play(FadeIn(track), FadeIn(mob), FadeIn(tag), run_time=0.8)
            self.play(rebuild(mob, lambda al: cartpole(X_MODEL[int(round(al * last))],
                                                       U_MODEL[min(int(round(al * last)), last - 1), 0], o, s),
                              rate_func=linear), run_time=5.0)
            # the card is built as "the price is computation: ... seven thousand six hundred and eighty steps
            # through five networks" is said (at about 46, 67 and 87 % of the line)
            self.wait_until(tr, 0.46)
            self.play(FadeIn(cost[0], shift=0.2 * UP), run_time=1.0)
            self.wait_until(tr, 0.67)
            self.play(FadeIn(cost[1], shift=0.2 * UP), run_time=1.0)
            self.wait_until(tr, 0.87)
            self.play(FadeIn(cost[2], shift=0.2 * UP), run_time=1.0)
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
        # a key for the shading: the same colour and opacity ramp as the map, bright (disagree) at the top
        ramp = np.zeros((64, 1, 4), dtype=np.uint8)
        ramp[..., :3] = (255 * color_to_rgb(LEARN_C)).astype(np.uint8)
        ramp[:, 0, 3] = (255 * (0.04 + 0.9 * np.linspace(1, 0, 64))).astype(np.uint8)
        bar = ImageMobject(ramp).stretch_to_fit_width(0.35).stretch_to_fit_height(2.4).move_to([4.45, c[1], 0])
        shade_key = Group(bar, Rectangle(width=0.35, height=2.4, color=MUTED, stroke_width=1.5).move_to(bar),
                          label("disagree", size=26).next_to(bar, RIGHT, buff=0.15).align_to(bar, UP),
                          label("agree", size=26).next_to(bar, RIGHT, buff=0.15).align_to(bar, DOWN))
        with self.say("Where the data are dense, the five networks agree. Away from the data, each one guesses in its "
                      "own way, and their disagreement lights up.") as tr:
            self.wait(max(0.1, tr.get_remaining_duration() * 0.35))
            self.add(cells, dots)                                    # the map under the dots
            self.play(FadeIn(cells), FadeIn(shade_key), Transform(title, title2),
                      run_time=max(2.0, tr.get_remaining_duration()))
        self.wait(0.6)

        mapgroup = Group(cells, frame, dots, ticks, x_name, y_name, title)
        y0, xs = -1.6, [2.3, 3.9, 5.5]
        scale = 3.0 / GAPS[0]
        bars = VGroup(*[Rectangle(width=0.9, height=max(g * scale, 0.02), stroke_width=0)
                        .set_fill(LEARN_C, 0.8).move_to([x, y0 + g * scale / 2, 0]) for x, g in zip(xs, GAPS)])
        values = VGroup(*[T(f"{num(g)} rad", size=26).next_to(b, UP, buff=0.12) for g, b in zip(GAPS, bars)])
        names = VGroup(*[label(n, size=26).move_to([x, y0 - 0.35, 0]) for n, x in zip(("none", "10", "100"), xs)])
        ups = VGroup(*[T(f"{n}", size=28).move_to([x, y0 - 1.25, 0]) for n, x in zip(UPRIGHT, xs)])
        base = Line([1.75, y0, 0], [6.05, y0, 0], color=MUTED, stroke_width=2)
        # row names on the left of their rows, inside the safe area and clear of the shrunken map (right edge -1.0)
        weight_name = VGroup(label("weight on", size=26), label("disagreement", size=26)).arrange(DOWN, buff=0.06)
        weight_name.next_to([1.6, y0 - 0.35, 0], LEFT, buff=0).align_to([1.6, 0, 0], RIGHT)
        up_name = VGroup(label("steps upright,", size=26), label(f"of {GAP_STEPS}", size=26)).arrange(DOWN, buff=0.06)
        up_name.next_to([1.6, y0 - 1.25, 0], LEFT, buff=0).align_to([1.6, 0, 0], RIGHT)
        bar_title = VGroup(T("what the plan expects", size=30), T("against what it does", size=30)).arrange(DOWN, buff=0.1)
        bar_title.move_to([3.9, 2.6, 0])
        with self.say("A planner searching through such a model finds the places where it is wrong in the planner's "
                      "favour, and believes them. Add the disagreement to the cost, and the planner keeps to futures "
                      "the model can vouch for.") as tr:
            self.play(mapgroup.animate.scale(0.62).move_to([-3.2, 0.0, 0]), FadeOut(shade_key), run_time=1.4)
            self.remove(shade_key)
            self.play(FadeIn(bar_title), Create(base), FadeIn(weight_name), FadeIn(names[0]), run_time=1.0)
            self.play(GrowFromEdge(bars[0], DOWN), run_time=2.4)          # "... and believes them"
            self.play(FadeIn(values[0]), run_time=0.6)
            self.wait_until(tr, 0.5)                                       # "Add the disagreement to the cost"
            for k in (1, 2):
                self.play(GrowFromEdge(bars[k], DOWN), FadeIn(names[k]), run_time=1.6)
                self.play(FadeIn(values[k]), run_time=0.5)
            self.wait(max(0.1, tr.get_remaining_duration()))
        with self.say("The gap between what a plan expects and what it actually does shrinks about four times, but "
                      "the real pole spends no more time upright.") as tr:
            self.play(Indicate(values[0], color=EMPH), Indicate(values[2], color=EMPH), run_time=2.0)
            self.wait_until(tr, 0.55)                                      # "but the real pole ..."
            self.play(FadeIn(up_name), FadeIn(ups), run_time=1.2)
            self.play(Indicate(ups, color=EMPH, scale_factor=1.1), run_time=max(1.0, tr.get_remaining_duration()))
        self.wait(0.6)
        end_act(self)

        y0, scale = -1.9, 3.2 / E_LONG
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
        mobs[1][0].align_to(mobs[0][0], UP)                  # the same baseline for both titles (both have ascenders)
        key = VGroup(VGroup(Square(0.3, stroke_width=0).set_fill(REF_C, 0.8), label("the pole it learned on", size=26)).arrange(RIGHT, buff=0.2),
                     VGroup(Square(0.3, stroke_width=0).set_fill(EMPH, 0.9), label("a pole half as long again", size=26)).arrange(RIGHT, buff=0.2))
        key.arrange(RIGHT, buff=0.8).move_to([0, -2.75, 0])
        with self.say("One warning. Disagreement looks only at the inputs. Make the real pole half as long again, and "
                      "the five networks agree exactly as before, while all of them are wrong.") as tr:
            self.play(FadeIn(mobs[0][:3]), FadeIn(mobs[0][4]), FadeIn(key[0]), FadeIn(mobs[1][:3]), FadeIn(mobs[1][4]),
                      run_time=1.6)
            self.play(Indicate(mobs[0][0], color=EMPH, scale_factor=1.1), run_time=1.0)   # "Disagreement looks only ..."
            self.wait_until(tr, self.where(tr, "Make the real pole"))
            self.play(FadeIn(key[1]), run_time=1.0)                                       # the longer pole is named
            self.wait(max(0.1, tr.get_remaining_duration() - 5.0))
            self.play(GrowFromEdge(mobs[0][3], DOWN), FadeIn(mobs[0][5]), run_time=1.6)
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
        rows.arrange(DOWN, buff=0.35, aligned_edge=LEFT).move_to([2.75, 2.05, 0])
        total = T(f"{MB_STEPS} real steps = {MB_STEPS * DT:.0f} seconds", size=34, color=EMPH).move_to([2.9, -3.0, 0])
        o, s, half = np.array([2.9, -0.9, 0]), 1.5, 1.8
        (X1, U1), (X2, U2) = EPISODES

        def replay(X, U):
            return lambda al: follow(X[int(round(al * len(U)))], U[min(int(round(al * len(U))), len(U) - 1), 0], o, s, half)

        clip = follow(X1[0], U1[0, 0], o, s, half)
        clip_title = label("episode 1", size=28).move_to([0.6, -2.25, 0], aligned_edge=LEFT)
        clip_title2 = label("episode 2", size=28).move_to(clip_title, aligned_edge=LEFT)
        with self.say("The first planned attempt fails, because the model is wrong exactly where the plan goes. Its "
                      "data fix that. After six hundred real steps, twelve seconds of the robot's life, the pole "
                      "swings up and stays up.") as tr:
            self.play(FadeIn(rows[0]), run_time=0.6)
            self.play(FadeIn(rows[1]), FadeIn(clip), FadeIn(clip_title), run_time=0.8)
            self.play(rebuild(clip, replay(X1, U1), rate_func=linear), run_time=4.0)     # four seconds of the robot's life
            clip.become(follow(X2[0], U2[0, 0], o, s, half))
            self.play(FadeIn(rows[2]), ReplacementTransform(clip_title, clip_title2), run_time=0.8)   # "Its data fix that"
            self.wait_until(tr, 0.52)                                                          # "After six hundred ..."
            self.play(rebuild(clip, replay(X2, U2), rate_func=linear, run_time=4.6), FadeIn(total, run_time=1.6))
            self.wait(max(0.1, tr.get_remaining_duration()))
        end_act(self)

        y = -0.4
        axis = Line([-6.0, y, 0], [6.0, y, 0], color=MUTED, stroke_width=3)
        lo, hi = 2.0, 7.0
        at = lambda n: np.array([-6.0 + 12.0 * (np.log10(n) - lo) / (hi - lo), y, 0])
        ticks = VGroup(*[VGroup(Line(at(10 ** k) + 0.1 * UP, at(10 ** k) + 0.1 * DOWN, color=MUTED, stroke_width=3),
                                MathTex(f"10^{{{k}}}", font_size=34, color=MUTED).next_to(at(10 ** k), DOWN, buff=0.25))
                         for k in range(2, 8)])
        axis_name = label("real interactions (logarithmic)", size=28).move_to([0, -1.45, 0])
        lift = lambda i: (0.2 + 0.24 * i) * UP                      # the five seeds stacked above the axis
        mb_dots = VGroup(*[Dot(at(n) + lift(i), radius=0.1, color=LEARN_C) for i, n in enumerate(MB_STEPS5)])
        mb = VGroup(mb_dots, T("model-based, this Part", size=30, color=LEARN_C),
                    T(f"{MB_STEPS5.min()} to {MB_STEPS5.max()} steps", size=28))
        mb[1].move_to([at(np.median(MB_STEPS5))[0], 1.3, 0])
        mb[2].next_to(mb[1], UP, buff=0.15)
        ppo_dots = VGroup(*[Square(0.2, stroke_width=0).set_fill(INK, 1).move_to(at(n) + lift(i))
                            for i, n in enumerate(PPO_STEPS5)])
        rng_text = f"{PPO_STEPS5.min():,} to {PPO_STEPS5.max():,} steps".replace(",", " ")
        ppo = VGroup(ppo_dots, T("PPO, Part 14", size=30), T(rng_text, size=28))
        ppo[1].move_to([at(np.median(PPO_STEPS5))[0], 1.3, 0])
        ppo[2].next_to(ppo[1], UP, buff=0.15)
        for g in (mb, ppo):                                         # keep the labels inside the safe area
            for t in g[1:]:
                t.shift(max(0.0, t.get_right()[0] - 6.4) * LEFT + max(0.0, -6.4 - t.get_left()[0]) * RIGHT)
        gap = DoubleArrow(at(np.median(MB_STEPS5)) + 0.65 * UP + 0.5 * RIGHT, at(np.median(PPO_STEPS5)) + 0.65 * UP + 0.5 * LEFT,
                          color=EMPH, stroke_width=3, buff=0, tip_length=0.2)
        gap_tag = MathTex(rf"\approx 10^{{{round(np.log10(RATIO))}}}\times", font_size=40, color=EMPH).next_to(gap, UP, buff=0.12)
        hollow = VGroup(*[Dot(d.get_center(), radius=0.1, color=LEARN_C).set_fill(BG_C, 1).set_stroke(LEARN_C, 3)
                          for d, off in zip(mb_dots, OFF_RAIL) if off])
        mb_note = label("hollow: the cart went past ±2.4 m", size=26, color=LEARN_C).move_to([at(np.median(MB_STEPS5))[0], -2.0, 0])
        ppo_note = label("a rail at ±2.4 m and a different reward", size=26).move_to([at(np.median(PPO_STEPS5))[0], -2.0, 0])
        for t in (mb_note, ppo_note):
            t.shift(max(0.0, t.get_right()[0] - 6.4) * LEFT + max(0.0, -6.4 - t.get_left()[0]) * RIGHT)
        with self.say("Model-free reinforcement learning, the method of Part fourteen, needed about a million real "
                      "steps: three orders of magnitude more.") as tr:
            self.play(Create(axis), FadeIn(ticks), FadeIn(axis_name), FadeIn(mb), run_time=1.2)
            self.wait_until(tr, 0.3)
            self.play(LaggedStart(*[FadeIn(d, scale=0.5) for d in ppo_dots], lag_ratio=0.2), FadeIn(ppo[1:]), run_time=1.6)
            self.wait_until(tr, 0.62)                                                          # "three orders of magnitude"
            self.play(GrowFromCenter(gap), FadeIn(gap_tag), run_time=max(1.0, tr.get_remaining_duration()))
        with self.say("But its task was harder. Our cart had no rail, and in three of the five runs it went past where "
                      "the rail would have stopped it.") as tr:
            self.play(FadeIn(ppo_note), Indicate(ppo_dots, color=INK, scale_factor=1.2), run_time=1.6)
            self.wait_until(tr, 0.45)                                                          # "in three of the five"
            self.play(FadeIn(hollow), FadeIn(mb_note), run_time=1.4)
            self.play(Indicate(hollow, color=LEARN_C, scale_factor=1.4), run_time=max(1.0, tr.get_remaining_duration()))
        # one text, so that all three parts share one baseline; its letters are split into the three parts
        whole = T("A model turns real interactions into computation.", size=36, color=EMPH)
        glyphs = list(whole.submobjects)
        assert len(glyphs) == 11 + 16 + 16, len(glyphs)                     # the letters, without the spaces
        trade = VGroup(VGroup(*glyphs[:11]), VGroup(*glyphs[11:27]), VGroup(*glyphs[27:]))
        whole.move_to([0, 2.65, 0])
        worth = label("worth it when interactions are expensive: on real hardware", size=30, color=INK).move_to([0, -2.85, 0])
        with self.say("That is the trade. A model turns real interactions into computation: worth it when "
                      "interactions are expensive, as they are on real hardware.") as tr:
            self.wait_until(tr, 0.12)                                                          # "A model turns ..."
            self.play(FadeIn(trade[0]), run_time=0.8)
            self.play(FadeIn(trade[1]), Indicate(mb_dots, color=LEARN_C, scale_factor=1.3), run_time=1.2)
            self.play(FadeIn(trade[2]), run_time=1.0)
            self.wait_until(tr, 0.55)                                                          # "worth it when ..."
            self.play(FadeIn(worth, shift=0.2 * UP), run_time=1.6)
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
        in_tag = label("two frames", size=26).next_to(inputs, DOWN, buff=0.15)   # below, so that "pole angle" has the margin to itself
        zv = (Z_STEPS - Z_STEPS.min(0)) / (np.ptp(Z_STEPS, axis=0) + 1e-9)   # each of the 32 numbers scaled to [0, 1]

        def zgrid(k):                                       # the latent state after k latent steps, as 32 shaded cells
            g = VGroup(*[Rectangle(width=0.14, height=0.14, stroke_width=1, color=LEARN_C).set_fill(LEARN_C, 0.1 + 0.8 * v)
                         for v in zv[k]])
            return g.arrange_in_grid(8, 4, buff=0.04).move_to([-3.85, y_dream, 0])

        z = zgrid(0)
        z_tag = label("32 numbers", size=26, color=LEARN_C).next_to(z, UP, buff=0.15)
        a1 = Arrow(inputs.get_right(), z.get_left(), buff=0.12, color=MUTED, stroke_width=3)
        xs = [-1.9, 0.2, 2.3, 4.4]
        true_row = Group(*[framed(f, h, [x, y_true, 0]) for f, x in zip(TRUE_FRAMES, xs)])
        dream_row = Group(*[framed(DREAM[k - 1], h, [x, y_dream, 0]) for k, x in zip(DREAM_KS, xs)])
        slots = VGroup(*[f[1].copy() for f in dream_row])  # the dream's empty frames, filled as the steps reach them
        a2 = Arrow(z.get_right(), dream_row[0].get_left(), buff=0.12, color=MUTED, stroke_width=3)
        when = VGroup(*[label(f"+{0.08 * k:.2f} s", size=26).next_to(f, UP, buff=0.12)
                        for k, f in zip(DREAM_KS, true_row)])
        # the pole angle read off each frame (no Greek letter: the text font has none), with its unit
        true_tags = VGroup(*[T(f"{num(t)} rad", size=26, color=REF_C).next_to(f, DOWN, buff=0.1)
                             for t, f in zip(TRUE_THETA, true_row)])
        dream_tags = VGroup(*[T(f"{num(t)} rad", size=26, color=LEARN_C).next_to(f, DOWN, buff=0.1)
                              for t, f in zip(DREAM_THETA, dream_row)])
        angle_name = label("pole angle", size=26).next_to(true_tags[0], LEFT, buff=0.3)
        row_names = VGroup(label("camera", size=26, color=REF_C).next_to(true_row, RIGHT, buff=0.2),
                           label("dream", size=26, color=LEARN_C).next_to(dream_row, RIGHT, buff=0.2))
        with self.say("The same idea works from a camera. Encode two frames into thirty two numbers, step those "
                      "numbers forward, and draw what the model expects to see.") as tr:
            self.play(FadeIn(inputs), FadeIn(in_tag), run_time=1.0)
            self.play(GrowArrow(a1), FadeIn(z), FadeIn(z_tag), run_time=1.2)
            self.wait_until(tr, 0.45)                                       # "step those numbers forward"
            self.play(GrowArrow(a2), LaggedStart(*[Create(sl) for sl in slots], lag_ratio=0.4), FadeIn(row_names[1]),
                      rebuild(z, lambda al: zgrid(int(round(al * DREAM_KS[-1]))), rate_func=linear), run_time=3.0)
            self.play(LaggedStart(*[FadeIn(f[0]) for f in dream_row], lag_ratio=0.3),   # "draw what the model expects"
                      run_time=max(1.6, tr.get_remaining_duration()))
            self.remove(slots, *[f[0] for f in dream_row])
            self.add(dream_row)
        with self.say("Next to the real frames, the dreamed pole is blurred.") as tr:
            self.play(LaggedStart(*[FadeIn(f) for f in true_row], lag_ratio=0.2), FadeIn(when), FadeIn(row_names[0]),
                      run_time=1.6)
            self.play(FadeIn(angle_name), FadeIn(true_tags), FadeIn(dream_tags), run_time=max(1.0, tr.get_remaining_duration()))
        self.wait(1.0)

        axes = Axes(x_range=[0, 1.6, 0.4], y_range=[0, 1.6, 0.4], x_length=8.4, y_length=4.2, tips=False,
                    axis_config={"color": MUTED, "stroke_width": 2}).move_to([-0.4, -0.45, 0])
        x_ticks = VGroup(*[label(f"{v:.1f}", size=26).next_to(axes.c2p(v, 0), DOWN, buff=0.12) for v in (0.4, 0.8, 1.2, 1.6)])
        y_ticks = VGroup(*[label(f"{v:.1f}", size=26).next_to(axes.c2p(0, v), LEFT, buff=0.12) for v in (0.4, 0.8, 1.2, 1.6)])
        x_name = label("seconds imagined ahead", size=28).next_to(x_ticks, DOWN, buff=0.12)
        y_name = label("mean angle error (rad)", size=28).rotate(PI / 2).next_to(y_ticks, LEFT, buff=0.15)
        ts = 0.08 * ERR_KS
        dream_line = curve([axes.c2p(t, e) for t, e in zip(ts, ERR_DREAM)], LEARN_C, 5)
        dream_dots = VGroup(*[Dot(axes.c2p(t, e), radius=0.05, color=LEARN_C) for t, e in zip(ts, ERR_DREAM)])
        guess_line = DashedVMobject(curve([axes.c2p(t, e) for t, e in zip(ts, ERR_GUESS)], REF_C, 3), num_dashes=40)
        key = VGroup(VGroup(Line(ORIGIN, 0.6 * RIGHT, color=LEARN_C, stroke_width=5), label("the dream", size=26, color=LEARN_C)).arrange(RIGHT, buff=0.2),
                     VGroup(DashedLine(ORIGIN, 0.6 * RIGHT, color=REF_C, stroke_width=3, dash_length=0.1),
                            label("the better guess that ignores the dynamics", size=26)).arrange(RIGHT, buff=0.2))
        key.arrange(DOWN, aligned_edge=LEFT, buff=0.15).next_to(axes.c2p(1.6, 1.6), DOWN + LEFT, buff=0).shift(0.95 * UP)
        marks = VGroup()                              # the average error over the first second and over the last third
        for sel, e in ((EARLY, ERR_EARLY), (LATE, ERR_LATE)):
            seg = Line(axes.c2p(ts[sel][0], e), axes.c2p(ts[sel][-1], e), color=EMPH, stroke_width=4)
            marks.add(VGroup(seg, T(f"mean {num(e)} rad", size=28, color=EMPH)))
        # labels clear of both curves: the first above its segment, between the dream's peaks and the guess; the
        # second beyond the end of the axes
        marks[0][1].next_to(marks[0][0], UP, buff=0.4).align_to(marks[0][0], LEFT).shift(0.6 * LEFT)
        marks[1][1].next_to(marks[1][0], RIGHT, buff=0.15)
        frames_now = [m for m in self.mobjects if m is not self.header]
        with self.say("Over a hundred test sequences, it stays close to the right angle for about a second, and then "
                      "it drifts.") as tr:
            self.play(*[FadeOut(m) for m in frames_now], run_time=0.8)
            self.remove(*frames_now)
            self.play(Create(axes), FadeIn(x_ticks), FadeIn(y_ticks), FadeIn(x_name), FadeIn(y_name), FadeIn(key), run_time=1.0)
            self.play(Create(guess_line), Create(dream_line), FadeIn(dream_dots), run_time=2.0)
            self.wait_until(tr, 0.62)                                        # "and then it drifts"
            self.play(LaggedStart(*[FadeIn(m, shift=0.1 * UP) for m in marks], lag_ratio=0.5),
                      run_time=max(1.2, tr.get_remaining_duration()))
        self.wait(1.0)
        end_act(self)


def _edge(a, b):
    """The point where the line from a's centre towards b's centre leaves a's bounding box, a little outside."""
    d = b.get_center() - a.get_center()
    d = d / np.linalg.norm(d)
    tx = a.width / 2 / abs(d[0]) if abs(d[0]) > 1e-9 else np.inf
    ty = a.height / 2 / abs(d[1]) if abs(d[1]) > 1e-9 else np.inf
    return a.get_center() + d * (min(tx, ty) + 0.15)
