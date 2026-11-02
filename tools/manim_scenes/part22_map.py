"""Part 22 - the map.

Hook: the loop of Part 1, every box dark, and the question every new robot asks: derive it, or learn it?
Act 1: the loop fills Part by Part (a white tally square for a Part that derived its box, a purple one for a Part that
learned it); every box but act is filled both ways; learned systems merge boxes (plan and control for the policies of
notebook 4, four boxes for the vision-language-action model).
Act 2: one task, several solutions.  On an axis from "derive" to "learn", what each swing-up method (and LQR's
balance) pays before acting (steps) and at every decision (arithmetic operations, counted as the notebook counts
them); then the pole 50 % longer than every method assumed: four cart-poles fail in three different ways, with a mark
at each cart's farthest point and PPO's falls counted; then each method's fix, with its price, and all four hold the
long pole.
Act 3: a timeline of milestones, derived ones on the left, learned ones on the right, overlapping in time.
Act 4: what is still unsolved, six cards, each where the course met it.

Everything shown is computed by r101 when the scene renders, with the notebook's own settings (section 22.2): the
counting cart-pole, Part 8's LQR and iLQR, Part 9's MPPI, the shipped PPO policies, Part 20's model-based learner.
The facts the narration states in words are asserted.
"""
from style import *
from voice import spoken
from r101.dynamics import CartPoleParams, cartpole_dynamics, rk4_step
from r101.envs.cartpole import cartpole_dynamics_torch
from r101.optimal import discretize, linearize, lqr_infinite, ilqr, mppi, state_error
from r101.geometry import wrap_angle
from r101.learn import hub
from r101.learn import worldmodel as wm
from r101.learn.worldmodel import mbrl_swingup, model_step_fn, swingup_cost

torch = wm.torch                              # the torch the library uses (scenes import r101, not torch)
torch.set_num_threads(1)                      # as the notebook: one thread for the small networks
DT, U_MAX, RAIL, STEPS = 0.02, 20.0, 2.4, 250
UPRIGHT = np.zeros(4)                         # the goal state: upright at the centre, at rest


class Cart:
    """Part 5's cart-pole with pole length l, one RK4 step of 0.02 s; counts the states it steps (the notebook's
    MapCartPole)."""

    def __init__(self, l=0.5):
        self.l, self.count = l, 0
        self.F = discretize(lambda x, u: cartpole_dynamics(x, u, CartPoleParams(l=l)), DT)

    def __call__(self, x, u):
        x = np.asarray(x, dtype=float)
        self.count += int(np.prod(x.shape[:-1]))
        return self.F(x, np.asarray(u, dtype=float)[..., 0])


def starts(n, upright=False, seed=22):
    r = np.random.default_rng(seed)
    centre = np.array([0.0, 0.0 if upright else np.pi, 0.0, 0.0])
    return centre + np.array([0.05, 0.1, 0.05, 0.05]) * r.uniform(-1, 1, size=(n, 4))


def run(make, system, x0):
    """One episode of 250 steps from x0: states (251, 4), forces (250,), held (pole within 0.2 rad for the last 50
    states and the cart never past 2.4 m), angle held, farthest |p| (the notebook's map_run for one start)."""
    decide, X, U = make(), [np.array(x0, dtype=float)], []
    for t in range(STEPS):
        u = np.clip(np.asarray(decide(X[-1], t), dtype=float).reshape(1), -U_MAX, U_MAX)
        U.append(u[0])
        X.append(system(X[-1], u))
    X = np.array(X)
    angle = bool((np.abs(wrap_angle(X[-50:, 1])) < 0.2).all())
    return {"X": X, "U": np.array(U), "angle": angle, "held": angle and bool((np.abs(X[:, 0]) <= RAIL).all()),
            "far": float(np.abs(X[:, 0]).max())}


def lqr_make(K):
    return lambda: (lambda x, t: -K @ state_error(x, UPRIGHT, (1,)))


def ilqr_make(plan, K):
    X, U, info = plan
    def make():
        def decide(x, t):
            if t < len(U):
                return U[t] + info["K"][t] @ state_error(x, X[t], (1,))
            return -K @ state_error(x, UPRIGHT, (1,))
        return decide
    return make


def mppi_make(model, horizon=50, seed=1):
    def make():
        rng, plan = np.random.default_rng(seed), np.zeros((horizon, 1))
        def decide(x, t):
            nonlocal plan
            plan = mppi(model, swingup_cost, x, plan, 256, 4.0, 1.0, rng, u_limit=U_MAX)[0]
            u, plan = plan[0].copy(), np.vstack([plan[1:], plan[-1:]])
            return u
        return decide
    return make


def policy_make(loaded):
    model, norm = loaded[0], loaded[1]
    def make():
        def decide(x, t):
            obs = torch.tensor([[x[0], np.cos(x[1]), np.sin(x[1]), x[2], x[3]]], dtype=torch.float32)
            return U_MAX * model.act(norm(obs), deterministic=True)[0][0].double().numpy()
        return decide
    return make


def ilqr_plan(model):
    model.count = 0
    plan = ilqr(model, np.array([0.0, np.pi, 0.0, 0.0]), np.zeros((100, 1)), np.diag([0.1, 0.1, 0.01, 0.01]),
                np.array([[0.01]]), np.diag([100.0, 500.0, 10.0, 10.0]), UPRIGHT, angle_indices=(1,), iters=200,
                tol=1e-3, u_limit=U_MAX)
    return plan, model.count


def learn(l, horizon=30):
    model, log = mbrl_swingup(Cart(l), 15, steps_per_episode=STEPS, seed=0, stop_when_upright=50, horizon=horizon)
    return model, log["real_steps"][-1]


class Counted:
    """A step function F(X, U) that counts the states it steps (the notebook's MapCounted)."""

    def __init__(self, step):
        self.step, self.count = step, 0

    def __call__(self, X, U):
        self.count += len(np.atleast_2d(X))
        return self.step(X, U)


class Ops(torch.overrides.TorchFunctionMode):
    """While active, counts torch's arithmetic: one operation for every number that an add, subtract, multiply,
    divide, power, sine or cosine produces (the notebook's MapOps)."""
    ARITHMETIC = {"add", "sub", "mul", "div", "pow", "sin", "cos"}

    def __init__(self):
        super().__init__()
        self.ops = 0

    def __torch_function__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        if getattr(func, "__name__", "").strip("_") in self.ARITHMETIC:
            self.ops += out.numel()
        return out


def falls(X):
    """falls[k]: how often the pole has fallen in states 0..k, a fall being a pass below the horizontal after the
    pole was within 0.3 rad of upright."""
    up, n, out = False, 0, []
    for a in np.abs(wrap_angle(X[:, 1])):
        if a < 0.3:
            up = True
        elif up and a > np.pi / 2:
            up, n = False, n + 1
        out.append(n)
    return np.array(out)


def farthest(X):
    """farthest[k]: the cart position p, among states 0..k, farthest from the centre."""
    p, at = X[:, 0], np.zeros(len(X), dtype=int)
    for k in range(1, len(p)):
        at[k] = k if abs(p[k]) >= abs(p[at[k - 1]]) else at[k - 1]
    return p[at]


def until(scene, tr, phrase, at, lead=0.0):
    """Wait until `at` seconds into the clip that `tr` tracks, less `lead`: `at` is when `phrase` (which must be in
    the line) begins, read off the cached clip with Whisper (scratch word timings, as Part 9 does)."""
    assert spoken(phrase) in tr.data["input_text"], phrase
    gap = at - lead - (tr.duration - tr.get_remaining_duration())
    if gap > 1 / 30:
        scene.wait(gap)


# ---- Act 1: the boxes each Part fills (style.LOOP, the same as Part 1's table) and how
HOW = {p: "derived" if p <= 13 else "learned" if p <= 20 else "both" for p in range(2, 22)}
FILLED = {box: [p for p in range(2, 22) if box in LOOP[p]] for box in ("sense", "estimate", "plan", "control", "model")}
assert [p for p in FILLED["model"] if HOW[p] == "derived"] == [2, 3, 4, 5] and FILLED["model"][-1] == 20
assert all(any(HOW[p] != "learned" for p in ps) and any(HOW[p] != "derived" for p in ps) for ps in FILLED.values())
assert not any("act" in LOOP[p] for p in range(2, 22))                 # "every box but act" is filled both ways
assert LOOP[19] == {"sense", "estimate", "plan", "control"} and all(LOOP[p] == {"plan", "control"} for p in range(14, 19))

# ---- Act 2: what each method pays (the notebook's 22.2, the pole as built)
NOMINAL, LONG = Cart(0.5), Cart(0.75)
X0, X0_UP = starts(1)[0], starts(1, upright=True)[0]
_model = Cart(0.5)
K = lqr_infinite(*linearize(_model, UPRIGHT, np.zeros(1)), np.diag([1.0, 10.0, 0.1, 0.1]), np.array([[0.1]]))[0]
LQR_STEPS = _model.count
PLAN, PLAN_STEPS = ilqr_plan(Cart(0.5))
_model = Cart(0.5)
_plan, _ = mppi(_model, swingup_cost, X0, np.zeros((50, 1)), 256, 4.0, 1.0, np.random.default_rng(1), u_limit=U_MAX)
MPPI_STEPS = _model.count
PPO, DR = hub.load_ppo("cartpole_swingup.pt"), hub.load_ppo("cartpole_dr.pt")
PPO_STEPS, DR_STEPS = PPO[3]["training_steps"][-1], DR[3]["training_steps"][-1]
LEARNED, MBRL_STEPS = learn(0.5)
_imagined = Counted(model_step_fn(LEARNED, "cpu"))                         # one decision of the learner, counted
mppi(_imagined, swingup_cost, X0, np.zeros((30, 1)), 256, 4.0, 1.0, np.random.default_rng(0), u_limit=U_MAX)
_p = CartPoleParams(l=0.5)
_x, _u = torch.tensor([[0.1, 3.0, 0.2, -0.3]], dtype=torch.float64), torch.tensor([5.0], dtype=torch.float64)
with Ops() as _ops:                                                        # one model step: RK4 on Part 5's equations
    _step = rk4_step(lambda x, u: cartpole_dynamics_torch(x, u, _p.mc, _p.mp, _p.l, _p.g), _x, _u, DT)
assert np.allclose(_step.numpy(), Cart(0.5)(np.array([[0.1, 3.0, 0.2, -0.3]]), np.array([[5.0]])))
STEP_OPS = _ops.ops
# arithmetic operations per decision, a network's multiply-add counted as one (the notebook's table)
PER_DECISION = {"LQR": K.size, "iLQR": PLAN[2]["K"][0].size, "MPPI": MPPI_STEPS * STEP_OPS,
                "model": _imagined.count * sum(layer.weight.numel() for layer in LEARNED.layers),
                "PPO": sum(m.weight.numel() for m in PPO[0].actor if isinstance(m, torch.nn.Linear))}
assert LQR_STEPS == 10 and 40_000 < PLAN_STEPS < 60_000
assert PER_DECISION["LQR"] == PER_DECISION["iLQR"] == 4                     # "just four multiply-adds"
assert MPPI_STEPS == 12_800                                                # "almost thirteen thousand model steps"
assert 1.45e6 < PER_DECISION["MPPI"] < 1.6e6                               # "about one and a half million operations"
assert 1.45e6 < PPO_STEPS < 1.55e6                                         # "one and a half million simulated steps"
assert 4.4e3 < PER_DECISION["PPO"] < 4.6e3                                 # "about four and a half thousand"
assert MBRL_STEPS == 500                                                   # "five hundred real steps"
assert 6.5e8 < PER_DECISION["model"] < 7e8                                 # "almost seven hundred million operations"
assert PER_DECISION["model"] == max(PER_DECISION.values())                 # "the most of all"

AS_BUILT = {"iLQR": run(ilqr_make(PLAN, K), NOMINAL, X0), "MPPI": run(mppi_make(Cart(0.5)), NOMINAL, X0),
            "PPO": run(policy_make(PPO), NOMINAL, X0),
            "model": run(mppi_make(model_step_fn(LEARNED, "cpu"), horizon=30, seed=0), NOMINAL, X0)}
assert all(r["held"] for r in AS_BUILT.values())                            # "on the pole as built, all four hold it"

# ---- the pole 50 % longer, every method as designed for 0.5 m, and the fixes
LONG_RUNS = {"iLQR": run(ilqr_make(PLAN, K), LONG, X0), "MPPI": run(mppi_make(Cart(0.5)), LONG, X0),
             "PPO": run(policy_make(PPO), LONG, X0),
             "model": run(mppi_make(model_step_fn(LEARNED, "cpu"), horizon=30, seed=0), LONG, X0)}
assert not LONG_RUNS["iLQR"]["angle"] and LONG_RUNS["iLQR"]["far"] > 10    # "chases the pole off the track"
assert not LONG_RUNS["PPO"]["angle"] and LONG_RUNS["PPO"]["far"] < RAIL      # "the pole falls again and again"
for name in ("MPPI", "model"):                                             # "keep the pole up ... past the end of the rail"
    assert LONG_RUNS[name]["angle"] and not LONG_RUNS[name]["held"] and LONG_RUNS[name]["far"] > RAIL
LQR_LONG = run(lqr_make(K), LONG, X0_UP)
assert LQR_LONG["held"]                                                    # "LQR's balance does not even notice"

_true = Cart(0.75)
PLAN_LONG, _ = ilqr_plan(_true)
K_LONG = lqr_infinite(*linearize(_true, UPRIGHT, np.zeros(1)), np.diag([1.0, 10.0, 0.1, 0.1]), np.array([[0.1]]))[0]
RELEARNED, RELEARN_STEPS = learn(0.75, horizon=50)
FIXED = {"iLQR": run(ilqr_make(PLAN_LONG, K_LONG), LONG, X0), "MPPI": run(mppi_make(Cart(0.75)), LONG, X0),
         "PPO": run(policy_make(DR), LONG, X0),
         "model": run(mppi_make(model_step_fn(RELEARNED, "cpu"), horizon=50, seed=0), LONG, X0)}
assert all(r["held"] for r in FIXED.values())                               # "all four hold the long pole"
for group in (AS_BUILT, LONG_RUNS, FIXED):                                 # the marks and the count of falls
    for r in group.values():
        r["falls"], r["farthest"] = falls(r["X"]), farthest(r["X"])
assert LONG_RUNS["PPO"]["falls"][-1] >= 2                                  # "falls again and again"
assert all(abs(r["farthest"][-1]) < RAIL and r["falls"][-1] == 0 for r in FIXED.values())   # "inside the rail"
assert DR_STEPS > 2 * PPO_STEPS                                            # "more than twice the steps"
assert RELEARN_STEPS == 750                                                # "seven hundred and fifty real steps"

# ---- Act 3: milestones, each confirmed by web lookup (the notebook's reading list, 22.6)
MILESTONES = [(1960, "Kalman filter", "derived"), (1968, "A* search", "derived"), (1985, "impedance control", "derived"),
              (1998, "rapidly-exploring random trees", "derived"), (2004, "iterative LQR", "derived"),
              (2011, "DAgger", "learned"), (2012, "MuJoCo", "derived"), (2016, "MPPI", "derived"),
              (2017, "PPO; domain randomisation", "learned"), (2018, "world models", "learned"),
              (2021, "walking learned in minutes", "learned"), (2023, "ACT, diffusion policy, RT-2", "learned"),
              (2024, "π0", "learned")]
assert [y for y, _, _ in MILESTONES] == sorted(y for y, _, _ in MILESTONES)   # in order of the years

# ---- Act 4: two numbers from the course's own files and arithmetic
HELD_OUT = hub.load_checkpoint("tinyvla_flow.pt")["metrics"]["held_out_success"]
TWENTY = 0.05 ** (1 / 20)                     # the true rate that gives 20 successes in 20 trials one time in twenty
assert HELD_OUT < 0.2 and 0.85 < TWENTY < 0.87

# ---- layout of act 1: the loop, scaled, with tally squares under its boxes
LOOP_SCALE, LOOP_SHIFT = 0.8, 0.25 * UP
SQ = 0.17                                     # side of a tally square


def tally(how):
    """A tally square: white for a Part that derived its box, purple for one that learned it, white edged with
    purple for one that did both."""
    s = Square(side_length=SQ)
    if how == "derived":
        return s.set_fill(INK, 1).set_stroke(INK, 0)
    if how == "learned":
        return s.set_fill(LEARN_C, 1).set_stroke(LEARN_C, 0)
    return s.set_fill(INK, 1).set_stroke(LEARN_C, 4)


# ---- layout of act 2's stations: four cart-poles, s units per metre of track, the pole drawn 1.6 units per metre
STATIONS = {k: np.array([x, 0.2, 0]) for k, x in zip(("iLQR", "MPPI", "PPO", "model"), (-4.95, -1.65, 1.65, 4.95))}
NAMES = {"iLQR": "iLQR plan + LQR", "MPPI": "MPPI", "PPO": "PPO", "model": "model-based"}
S, POLE_DRAWN, SHOWN = 0.35, 1.6, 4.0         # scene units per metre; per metre of pole; |p| shown at most (m)


def cartpole(x, u, origin, length):
    """The cart-pole at state x on the station at `origin`, its pole `length` metres long; hidden past |p| = 4 m."""
    seen = 1.0 if abs(x[0]) <= SHOWN else 0.0
    c = origin + S * float(np.clip(x[0], -SHOWN, SHOWN)) * RIGHT
    end = c + POLE_DRAWN * length * np.array([-np.sin(x[1]), np.cos(x[1]), 0.0])   # positive theta leans to the left
    body = RoundedRectangle(width=0.3, height=0.14, corner_radius=0.03).move_to(c)
    body.set_fill(FAINT, seen).set_stroke(MUTED, 2, seen)
    start = c + 0.16 * DOWN
    bar = Line(start, start + (0.6 * float(u) / 20 + 1e-3) * RIGHT, color=F_C, stroke_width=7).set_opacity(seen)
    return VGroup(bar, body, Line(c, end, color=LINK_C, stroke_width=5).set_opacity(seen),
                  Dot(end, radius=0.09, color=Q_C).set_opacity(seen))


def track(origin):
    """The track (to 4 m either side) and the rail's two ends at 2.4 m."""
    line = Line(origin + S * SHOWN * LEFT, origin + S * SHOWN * RIGHT, color=MUTED, stroke_width=2)
    ends = VGroup(*[Line(origin + S * RAIL * side + 0.18 * UP, origin + S * RAIL * side + 0.18 * DOWN, color=EMPH,
                         stroke_width=6) for side in (LEFT, RIGHT)])
    return VGroup(line, ends)


def far_mark(p, origin, opacity=1.0):
    """A small triangle under the track, pointing up at the cart position p (shown at most 4 m out)."""
    at = origin + S * float(np.clip(p, -SHOWN, SHOWN)) * RIGHT + 0.36 * DOWN
    return Triangle(fill_color=INK, fill_opacity=opacity, stroke_width=0).scale(0.1).move_to(at)


def mark(ok, at):
    """A tick (ok) or a cross, about 0.3 units across, centred at `at`."""
    if ok:
        return VMobject(color=INK, stroke_width=6).set_points_as_corners(
            [at + np.array([-0.15, 0.0, 0]), at + np.array([-0.04, -0.12, 0]), at + np.array([0.16, 0.14, 0])])
    return VGroup(Line(at + np.array([-0.13, -0.13, 0]), at + np.array([0.13, 0.13, 0]), color=EMPH, stroke_width=6),
                  Line(at + np.array([-0.13, 0.13, 0]), at + np.array([0.13, -0.13, 0]), color=EMPH, stroke_width=6))


def compact(n):
    """1,507,328 -> "1.5 M", 48,100 -> "48 k", 12,800 -> "12.8 k", 7,680 -> "7.7 k", 500 -> "500"."""
    if n >= 1e6:
        return f"{n / 1e6:.1f} M"
    if n >= 1e3:
        return f"{n / 1e3:.0f} k" if n >= 2e4 else f"{n / 1e3:.1f} k"
    return f"{n:,.0f}"


class Part22(R101Scene):
    def construct(self):
        title_card(self, 22)
        self.hook()
        self.the_map()
        self.what_they_pay()
        self.longer_pole()
        self.timeline()
        self.unsolved()
        end_act(self)
        with self.say("Classical methods give precision and guarantees where you can write the model. Learning fills "
                      "in where you cannot.") as tr:
            takeaway(self, "Derive where you can model; learn where you cannot.", keep=[self.header],
                     hold=max(2.0, tr.duration - 1.2))
        with self.say("Every box of the loop is lit now, and the loop is yours. Pick a robot, decide box by box what "
                      "to derive and what to learn, and build it."):
            loop_outro(self, 22)

    # ------------------------------------------------------------------------------------- hook
    def hook(self):
        D = loop_diagram().scale(0.8).shift(0.4 * UP)
        question = T("Derive it, or learn it?", size=46, color=LIT_C).move_to([0, -2.85, 0])
        sources = VGroup(T("from equations", size=36, color=INK).move_to([-3.6, -2.85, 0]),
                         T("from data", size=36, color=LEARN_C).move_to([3.6, -2.85, 0]))
        with self.say("Twenty-one parts ago, this course drew a loop: sense, estimate, plan, control, act. Every part "
                      "since then has built one of its boxes.") as tr:
            self.play(FadeIn(D), run_time=1.4)
            self.wait(1.2)
            self.play(LaggedStart(*[Indicate(D.boxes[k], color=LIT_C, scale_factor=1.12) for k in LOOP_BOXES],
                                  lag_ratio=0.3), run_time=3.4)
            self.wait(max(0.1, tr.get_remaining_duration() - 1.8))
            self.play(Indicate(VGroup(*[D.boxes[k] for k in LOOP_BOXES], D.model), color=LIT_C, scale_factor=1.06),
                      run_time=1.8)
        with self.say("Some from equations, some from data. So for your next robot, which boxes should you derive, "
                      "and which should you learn?") as tr:
            self.play(FadeIn(sources[0], shift=0.2 * UP), run_time=0.9)
            until(self, tr, "some from data", 1.24)
            self.play(FadeIn(sources[1], shift=0.2 * UP), run_time=0.9)
            until(self, tr, "So for your next robot", 2.24)
            self.play(Indicate(VGroup(*[D.boxes[k] for k in LOOP_BOXES], D.model), color=LIT_C, scale_factor=1.06),
                      run_time=1.4)
            until(self, tr, "which boxes should you derive", 4.00, lead=0.3)
            self.play(FadeOut(sources), run_time=0.5)
            self.play(Write(question), run_time=1.5)
        self.wait(0.8)
        end_act(self)

    # ------------------------------------------------------------------------------------- act 1: the map
    def the_map(self):
        D = loop_diagram().scale(LOOP_SCALE).shift(LOOP_SHIFT)
        # an opaque backing under every box, so that the bands of merged boxes pass behind them and never cross a
        # box's name (the boxes' own fill is translucent)
        backs = VGroup(*[D.boxes[k].box.copy().set_fill(BG_C, 1).set_stroke(width=0) for k in (*LOOP_BOXES, "model")])
        backs.set_z_index(-1)
        strip = part_strip(22).move_to([0, -3.05, 0])
        squares = {}                                             # (box, Part) -> its tally square, in its final place
        for box, parts in FILLED.items():                         # derived (and both) on one row, learned below
            rows = [[p for p in parts if HOW[p] != "learned"], [p for p in parts if HOW[p] == "learned"]]
            grid = VGroup(*[VGroup(*[tally(HOW[p]) for p in row]).arrange(RIGHT, buff=0.05) for row in rows])
            grid.arrange(DOWN, buff=0.06)
            side = {"estimate": LEFT, "control": RIGHT}.get(box, DOWN)    # clear of the arrows between the boxes
            grid.next_to(D.boxes[box], side, buff=0.12)
            for row, drawn in zip(rows, grid):
                for p, sq in zip(row, drawn):
                    squares[box, p] = sq
        legend = VGroup(*[VGroup(tally(how), label(name, size=26, color=INK)).arrange(RIGHT, buff=0.15)
                          for how, name in (("derived", "derived"), ("learned", "learned"), ("both", "both"))])
        legend.arrange(DOWN, aligned_edge=LEFT, buff=0.16).move_to([5.35, -2.05, 0])
        caption = VMobject()

        def introduce(p, run_time):
            """Part p: its dot on the strip, its name, its boxes flashing, and a tally square beside each."""
            nonlocal caption
            new = T(f"Part {p} · {PARTS[p - 1]}", size=30)
            # centred, unless that brings it within 0.6 of the legend on its row (Part 21's long title)
            new.move_to([min(0.0, legend.get_left()[0] - 0.6 - new.width / 2), -2.45, 0])
            dot = strip[p - 1].copy().set_color(LEARN_C if HOW[p] == "learned" else INK)
            if HOW[p] == "both":
                dot.set_stroke(LEARN_C, 4)
            boxes = [D.boxes[b] for b in sorted(LOOP[p])]
            self.play(FadeOut(caption), run_time=0.15)
            self.play(FadeIn(new), Transform(strip[p - 1], dot),
                      *[Indicate(b, color=LIT_C, scale_factor=1.08) for b in boxes],
                      *[FadeIn(squares[b, p], scale=1.6) for b in LOOP[p]], run_time=max(0.35, run_time - 0.15))
            caption = new

        with self.say("Here is the loop again, with a square beside a box for every part that filled it. First the "
                      "model in the middle was derived: transforms, kinematics and dynamics.") as tr:
            self.add(backs)
            self.play(FadeIn(D), FadeIn(strip), run_time=1.2)
            self.play(Indicate(strip[21], color=LIT_C, scale_factor=1.5), run_time=0.8)
            until(self, tr, "with a square beside a box", 1.32)
            self.play(FadeIn(legend, shift=0.2 * LEFT), run_time=0.8)
            self.play(Indicate(VGroup(*[row[0] for row in legend]), color=EMPH, scale_factor=1.4), run_time=1.2)
            until(self, tr, "First the model", 4.84)
            for p in range(2, 6):
                introduce(p, max(0.5, (tr.get_remaining_duration() - 0.1) / (6 - p)))
        with self.say("Then control, planning, estimation and sensing were derived, each from a model someone "
                      "wrote down.") as tr:
            for p in range(6, 14):
                introduce(p, max(0.5, (tr.get_remaining_duration() - 0.3) / (14 - p)))
        with self.say("From part fourteen on, networks learned them instead: policies for plan and control, a model "
                      "that reads pixels and words, a model of the world in the middle, and part twenty-one did "
                      "both.") as tr:
            for p in range(14, 22):
                introduce(p, max(0.5, (tr.get_remaining_duration() - 0.3) / (22 - p)))
        self.play(FadeOut(caption), run_time=0.4)
        lit_rows = VGroup(*[squares[k] for k in squares])
        with self.say("Every box but act, which is the motors and the world, has now been built both ways. Deriving "
                      "or learning is not one choice for a robot. It is a choice for each box.") as tr:
            self.play(Indicate(D.boxes["act"], color=EMPH, scale_factor=1.12), run_time=1.4)
            until(self, tr, "has now been built both ways", 3.50)
            self.play(Indicate(lit_rows, color=EMPH, scale_factor=1.15), run_time=1.8)
            until(self, tr, "Deriving or learning", 5.84)
            self.play(LaggedStart(*[Indicate(D.boxes[k], color=LIT_C, scale_factor=1.12) for k in FILLED],
                                  lag_ratio=0.5), run_time=max(2.0, tr.get_remaining_duration() - 0.1))

        rx, ry, c = 4.4 * LOOP_SCALE, 2.35 * LOOP_SCALE, LOOP_SHIFT

        def band(a0, a1):
            """A wide purple band along the ring from angle a0 down to a1 (degrees): boxes fused into one network.
            It runs behind the boxes' opaque backings, so it shows between the boxes it joins."""
            pts = [c + np.array([rx * np.cos(np.deg2rad(a)), ry * np.sin(np.deg2rad(a)), 0])
                   for a in np.linspace(a0, a1, 60)]
            ribbon = VMobject(stroke_color=LEARN_C, stroke_width=46, stroke_opacity=0.45).set_points_smoothly(pts)
            return ribbon.set_z_index(-2)

        policy = band(90, 30)
        vla = band(210, 30)
        tag_policy = T("one network: Parts 14 to 18", size=28, color=LEARN_C).move_to([3.55, 2.85, 0])
        tag_vla = T("one network: Part 19", size=28, color=LEARN_C).move_to([-3.45, 2.85, 0])
        with self.say("And learned systems merge boxes. A policy trained by reinforcement or by imitation is plan and "
                      "control in one network.") as tr:
            self.play(Create(policy), run_time=1.6)
            until(self, tr, "A policy trained", 2.74)
            self.play(FadeIn(tag_policy), run_time=0.8)
            until(self, tr, "is plan", 5.60)
            self.play(Indicate(D.boxes["plan"], color=LEARN_C, scale_factor=1.12), run_time=0.9)
            until(self, tr, "control in one network", 6.66)
            self.play(Indicate(D.boxes["control"], color=LEARN_C, scale_factor=1.12), run_time=0.9)
            self.play(Indicate(tag_policy, color=LEARN_C, scale_factor=1.1), run_time=0.9)
            self.wait(max(0.1, tr.get_remaining_duration()))
        with self.say("A vision-language-action model fuses four boxes, from the camera to the motor command.") as tr:
            self.play(FadeOut(policy), FadeOut(tag_policy), run_time=0.6)
            self.play(Create(vla), FadeIn(tag_vla), run_time=max(1.0, tr.get_remaining_duration() - 0.2))
        self.wait(0.8)
        end_act(self)

    # ------------------------------------------------------------------------------------- act 2: one task
    def what_they_pay(self):
        axis_y, base = -2.95, -2.25
        axis = DoubleArrow([-6.3, axis_y, 0], [6.3, axis_y, 0], buff=0, color=MUTED, stroke_width=3, tip_length=0.2)
        ends = VGroup(T("derive", size=30, color=INK).next_to(axis.get_start(), DOWN, buff=0.1).shift(0.55 * RIGHT),
                      T("learn", size=30, color=LEARN_C).next_to(axis.get_end(), DOWN, buff=0.1).shift(0.5 * LEFT))
        xs = [-4.3, -2.15, 0.0, 2.15, 4.3]
        keys = ["LQR", "iLQR", "MPPI", "model", "PPO"]
        names = ["LQR", "iLQR", "MPPI", "model-based", "PPO"]
        name_row = VGroup(*[T(n, size=30, color=LEARN_C if i >= 3 else INK).move_to([x, base - 0.3, 0])
                            for i, (n, x) in enumerate(zip(names, xs))])
        decade = 0.4                                             # scene units per factor of ten
        before = [LQR_STEPS, PLAN_STEPS, 0, MBRL_STEPS, PPO_STEPS]
        during = [PER_DECISION[k] for k in keys]
        before_note = ["model", "model", "", "real", "simulated"]

        def bars(values, dx, colour, notes=None):
            g = VGroup()
            for i, (v, x) in enumerate(zip(values, xs)):
                h = decade * np.log10(v) if v > 0 else 0.0
                bar = Rectangle(width=0.45, height=max(h, 1e-3)).set_stroke(width=0)
                bar.set_fill(colour, 0.85 if v > 0 else 0.0)
                bar.move_to([x + dx, base + h / 2, 0])
                text = compact(v) if v > 0 else "0"
                num = label(text, size=26, color=INK).next_to(bar, UP, buff=0.1)
                if notes and notes[i]:
                    num = VGroup(num, label(notes[i], size=26, color=colour)).arrange(UP, buff=0.06)
                    num.next_to(bar, UP, buff=0.1)
                g.add(VGroup(bar, num))
            return g

        grey = bars(before, -0.42, REF_C, before_note)
        orange = bars(during, 0.42, EMPH)
        key = VGroup(VGroup(Square(0.22).set_fill(REF_C, 0.85).set_stroke(width=0),
                            label("paid before acting: steps", size=28, color=INK)).arrange(RIGHT, buff=0.15),
                     VGroup(Square(0.22).set_fill(EMPH, 0.85).set_stroke(width=0),
                            label("paid at every decision: operations", size=28, color=INK)).arrange(RIGHT, buff=0.15))
        key.arrange(DOWN, aligned_edge=LEFT, buff=0.15).move_to([2.6, 2.7, 0])
        scale_note = label("bar heights on a log scale", size=26).move_to([-3.6, 2.5, 0])

        # the task itself: the cart-pole swinging up (MPPI's run on the pole as built), drawn twice the stations' size
        icon_at, big, run = np.array([0.0, -0.1, 0.0]), 2.0, AS_BUILT["MPPI"]
        icon_track = Line(icon_at + big * S * 2.0 * LEFT, icon_at + big * S * 2.0 * RIGHT, color=MUTED, stroke_width=2)

        def drawn(k):
            return cartpole(run["X"][k], run["U"][min(k, STEPS - 1)], icon_at, 0.5).scale(big, about_point=icon_at)

        icon = drawn(0)
        with self.say("Now one task, the cart-pole swing-up, solved four ways, with LQR's balance beside them.") as tr:
            self.play(FadeIn(icon_track), FadeIn(icon), run_time=0.6)
            self.play(rebuild(icon, lambda a: drawn(int(round(a * 2.0 / DT))), rate_func=linear), run_time=2.0)
            until(self, tr, "solved four ways", 2.58, lead=0.2)
            self.play(LaggedStart(*[FadeIn(name_row[i], shift=0.2 * UP) for i in (1, 2, 3, 4)], lag_ratio=0.35),
                      run_time=1.2)
            until(self, tr, "with LQR's balance", 3.78)
            self.play(FadeIn(name_row[0], shift=0.2 * UP), Indicate(icon, color=EMPH, scale_factor=1.15),
                      run_time=1.0)
        with self.say("Put them on one axis, from derived to learned, and count what each one pays.") as tr:
            self.play(GrowFromCenter(axis), FadeIn(ends), run_time=1.2)
            until(self, tr, "and count what each one pays", 3.04, lead=0.2)
            self.play(FadeOut(icon), FadeOut(icon_track), FadeIn(key), FadeIn(scale_note), run_time=1.0)
        with self.say("LQR and iLQR pay once, in model steps, and then decide with just four multiply-adds.") as tr:
            self.play(*[GrowFromEdge(grey[i], DOWN) for i in (0, 1)], run_time=1.6)
            until(self, tr, "in model steps", 3.02)
            self.play(*[Indicate(grey[i][1], color=REF_C, scale_factor=1.3) for i in (0, 1)], run_time=0.9)
            until(self, tr, "and then decide", 4.26, lead=0.2)
            self.play(*[GrowFromEdge(orange[i], DOWN) for i in (0, 1)], run_time=1.0)
            self.play(*[Indicate(orange[i][1], color=EMPH, scale_factor=1.5) for i in (0, 1)], run_time=1.0)
        with self.say("MPPI is the opposite. It pays nothing in advance, and at every decision it rolls out almost "
                      "thirteen thousand model steps: about one and a half million operations.") as tr:
            self.play(Indicate(name_row[2], color=EMPH, scale_factor=1.2), run_time=0.9)
            until(self, tr, "It pays nothing in advance", 2.64)
            self.play(FadeIn(grey[2], scale=2.0), Indicate(key[0], color=REF_C, scale_factor=1.08), run_time=1.0)
            self.play(Circumscribe(grey[2][1], color=REF_C, buff=0.12), run_time=1.0)
            until(self, tr, "and at every decision", 4.40)
            self.play(Indicate(key[1], color=EMPH, scale_factor=1.08), run_time=1.0)
            until(self, tr, "almost thirteen thousand", 6.06, lead=0.2)
            self.play(GrowFromEdge(orange[2], DOWN), run_time=1.4)
            until(self, tr, "about one and a half million", 8.94)
            self.play(Indicate(orange[2][1], color=EMPH, scale_factor=1.4), run_time=1.2)
        with self.say("PPO paid one and a half million simulated steps before its first good decision, then one small "
                      "network call per decision, about four and a half thousand operations.") as tr:
            self.play(Indicate(name_row[4], color=LEARN_C, scale_factor=1.2), run_time=0.9)
            until(self, tr, "one and a half million simulated", 1.42, lead=0.3)
            self.play(GrowFromEdge(grey[4], DOWN), run_time=1.4)
            self.play(Indicate(grey[4][1], color=REF_C, scale_factor=1.3), run_time=1.0)
            until(self, tr, "then one small network call", 5.76, lead=0.2)
            self.play(GrowFromEdge(orange[4], DOWN), run_time=1.2)
            until(self, tr, "about four and a half thousand", 8.40)
            self.play(Indicate(orange[4][1], color=EMPH, scale_factor=1.4), run_time=1.2)
        with self.say("The model-based learner needed only five hundred real steps, the only method that never used "
                      "equations or a simulator.") as tr:
            self.play(GrowFromEdge(grey[3], DOWN), run_time=1.4)
            self.play(Indicate(grey[3][1], color=REF_C, scale_factor=1.3), run_time=1.2)
            until(self, tr, "the only method", 4.08, lead=0.2)
            self.play(Indicate(name_row[3], color=LEARN_C, scale_factor=1.2), run_time=1.4)
        with self.say("But it pays at every decision instead: almost seven hundred million operations, the most of "
                      "all.") as tr:
            self.play(GrowFromEdge(orange[3][0], DOWN), run_time=1.6)                # the label would sweep past
            self.play(FadeIn(orange[3][1], shift=0.1 * DOWN), run_time=0.5)          # PPO's while it grew
            until(self, tr, "almost seven hundred million", 2.94, lead=0.1)
            self.play(Indicate(orange[3][1], color=EMPH, scale_factor=1.3), run_time=1.2)
            until(self, tr, "the most of all", 5.44)
            self.play(Indicate(orange[3][0], color=INK, scale_factor=1.0), run_time=1.0)
            self.wait(max(0.1, tr.get_remaining_duration()))
        self.wait(0.8)
        end_act(self)

    def longer_pole(self):
        titles = {k: T(NAMES[k], size=28, color=LEARN_C if k in ("PPO", "model") else INK).move_to(o + 1.75 * UP)
                  for k, o in STATIONS.items()}
        tracks = VGroup(*[track(o) for o in STATIONS.values()])
        force_key = VGroup(Line(ORIGIN, 0.45 * RIGHT, color=F_C, stroke_width=7),
                           label("force on the cart", size=26, color=INK)).arrange(RIGHT, buff=0.15)
        force_key.move_to([4.6, 2.75, 0])

        def frame(runs, length, k, shown=1.0):
            """Step k of `runs`: the four cart-poles (poles `length` metres long), the clock, a mark under each
            track at its cart's farthest point so far, and PPO's falls so far (the last two at opacity `shown`)."""
            poles = VGroup(*[cartpole(runs[s]["X"][k], runs[s]["U"][min(k, STEPS - 1)], o, length)
                             for s, o in STATIONS.items()])
            clock = label(f"t = {k * DT:.1f} s", size=28, color=INK).move_to([0, 2.75, 0])
            marks = VGroup(*[far_mark(runs[s]["farthest"][k], o, shown) for s, o in STATIONS.items()])
            fell = label(f"falls: {runs['PPO']['falls'][k]}", size=26, color=INK).set_opacity(shown)
            return VGroup(poles, clock, marks, fell.next_to(titles["PPO"], RIGHT, buff=0.3))

        stage = frame(AS_BUILT, 0.5, 0, shown=0.0)

        def play_runs(runs, seconds, length=0.75):
            return rebuild(stage, lambda a: frame(runs, length, int(round(a * STEPS))), rate_func=linear,
                           run_time=seconds)

        rail_tag = label("ends of the rail", size=26, color=EMPH).move_to(STATIONS["iLQR"] + 0.55 * UP)
        with self.say("On the pole as built, all four swing it up and hold it.") as tr:
            self.play(FadeIn(tracks), *[FadeIn(t) for t in titles.values()], FadeIn(stage), FadeIn(force_key),
                      run_time=1.0)
            self.play(rebuild(stage, lambda a: frame(AS_BUILT, 0.5, int(round(a * STEPS)), shown=0.0),
                              rate_func=linear, run_time=max(3.0, tr.get_remaining_duration() - 0.1)))
        self.wait(0.5)
        self.play(FadeOut(stage), run_time=0.5)
        stage.become(frame(LONG_RUNS, 0.5, 0, shown=0.0))
        with self.say("Now make the pole half as long again, and keep every method as it was designed.") as tr:
            self.play(FadeIn(stage), FadeIn(rail_tag), Indicate(tracks[0][1], color=EMPH, scale_factor=1.3),
                      run_time=1.2)
            self.wait(max(0.1, tr.get_remaining_duration() - 1.6))
            self.play(rebuild(stage, lambda a: frame(LONG_RUNS, 0.5 + 0.25 * a, 0, shown=0.0)), run_time=1.6)
        self.play(FadeOut(rail_tag), run_time=0.3)
        with self.say("Here are their first five seconds, with a mark under each track at the farthest point its "
                      "cart has reached.") as tr:
            self.play(rebuild(stage, lambda a: frame(LONG_RUNS, 0.75, 0, shown=a)), run_time=0.8)
            self.play(play_runs(LONG_RUNS, max(5.5, tr.get_remaining_duration())))

        def tag(k, ok, text):
            """A tick or a cross and a line or two of text, left-aligned against it, under station k."""
            lines = VGroup(*[label(t, size=26, color=INK if ok else EMPH) for t in text.split("\n")])
            lines.arrange(DOWN, buff=0.08, aligned_edge=LEFT)
            return VGroup(mark(ok, ORIGIN), lines).arrange(RIGHT, buff=0.15, aligned_edge=UP).move_to(
                STATIONS[k] + 1.85 * DOWN)

        marks, fell = stage[2], stage[3]
        outcome = {"iLQR": "off the track", "MPPI": "pole up,\npast the rail", "PPO": "the pole falls",
                   "model": "pole up,\npast the rail"}
        tags = {k: tag(k, False, outcome[k]) for k in STATIONS}
        with self.say("The fixed plan cannot follow this pole, and its cart chases it off the track.") as tr:
            self.play(Indicate(titles["iLQR"], color=EMPH, scale_factor=1.0),
                      Indicate(tracks[0], color=EMPH, scale_factor=1.05), run_time=1.2)
            until(self, tr, "chases it off the track", 3.00, lead=0.2)
            self.play(Indicate(marks[0], color=EMPH, scale_factor=2.0), FadeIn(tags["iLQR"]), run_time=1.2)
        with self.say("PPO's policy is past its cliff, and its pole falls again and again.") as tr:
            self.play(LaggedStart(Indicate(titles["PPO"], color=EMPH, scale_factor=1.15),
                                  Indicate(VGroup(tracks[2], stage[0][2]), color=EMPH, scale_factor=1.05),
                                  lag_ratio=0.5), run_time=2.0)
            until(self, tr, "falls again and again", 3.28, lead=0.2)
            self.play(Indicate(fell, color=EMPH, scale_factor=1.2), FadeIn(tags["PPO"]), run_time=1.2)
        with self.say("The two planners keep the pole up, because they plan again from what they measure, but their "
                      "carts run past the end of the rail.") as tr:
            self.play(LaggedStart(*[Indicate(VGroup(titles[k], stage[0][i][2:]), color=EMPH, scale_factor=1.1)
                                    for k, i in (("MPPI", 1), ("model", 3))], lag_ratio=0.6), run_time=3.0)
            until(self, tr, "but their carts", 4.56, lead=0.2)
            self.play(*[Indicate(marks[i], color=EMPH, scale_factor=2.0) for i in (1, 3)],
                      *[Indicate(tracks[i][1], color=EMPH, scale_factor=1.3) for i in (1, 3)], run_time=1.2)
            self.play(FadeIn(tags["MPPI"]), FadeIn(tags["model"]), run_time=0.8)
        self.wait(0.6)

        fixes = {"iLQR": "measure the pole,\nplan again", "MPPI": "the true model",
                 "PPO": f"many poles:\n{compact(DR_STEPS)} steps", "model": f"learn again:\n{RELEARN_STEPS} real steps"}
        fix_tags = VGroup(*[tag(k, True, fixes[k]) for k in STATIONS])
        with self.say("Each failure has a fix, at its own price. Measure the pole and plan again. Give MPPI the true "
                      "model. Train PPO on poles of many lengths, at more than twice the steps. Or let the learner "
                      "learn again, from seven hundred and fifty real steps, with a longer look ahead.") as tr:
            self.play(*[FadeOut(t) for t in tags.values()], run_time=0.5)
            self.play(LaggedStart(*[FadeIn(t) for t in fix_tags], lag_ratio=0.8),
                      run_time=max(4.0, tr.get_remaining_duration() - 0.3))
        with self.say("And all four hold the long pole, inside the rail.") as tr:
            self.play(play_runs(FIXED, max(5.0, tr.get_remaining_duration())))
        self.wait(1.0)
        end_act(self)

    # ------------------------------------------------------------------------------------- act 3: the timeline
    def timeline(self):
        top, gap = 2.7, 0.49
        spine = Line([0, top + 0.3, 0], [0, top - gap * (len(MILESTONES) - 1) - 0.3, 0], color=FAINT, stroke_width=3)
        rows = VGroup()
        for i, (year, what, how) in enumerate(MILESTONES):
            y = top - gap * i
            colour = INK if how == "derived" else LEARN_C
            dot = Dot([0, y, 0], radius=0.07, color=colour)
            year_tag = label(str(year), size=26, color=MUTED)
            name = (MathTex(r"\pi_0", font_size=40, color=colour) if what == "π0"   # the model's name, typeset
                    else T(what, size=28, color=colour))
            if how == "derived":
                year_tag.next_to(dot, RIGHT, buff=0.2)
                name.next_to(dot, LEFT, buff=0.25)
            else:
                year_tag.next_to(dot, LEFT, buff=0.2)
                name.next_to(dot, RIGHT, buff=0.25)
            rows.add(VGroup(dot, year_tag, name))
        heads = VGroup(T("derived", size=30, color=INK).move_to([-2.6, top + 0.55, 0]),
                       T("learned", size=30, color=LEARN_C).move_to([2.6, top + 0.55, 0]))
        assert top + 0.55 + 0.2 < 3.5 and top - gap * (len(MILESTONES) - 1) - 0.2 > -3.5
        derived = [r for r, m in zip(rows, MILESTONES) if m[2] == "derived"]
        dagger = next(r for r, m in zip(rows, MILESTONES) if m[1] == "DAgger")
        mujoco = next(r for r, m in zip(rows, MILESTONES) if m[1] == "MuJoCo")
        later = [r for r, m in zip(rows, MILESTONES) if m[2] == "learned" and m[1] != "DAgger"]
        with self.say("The field moved the same way. For half a century its milestones were mostly derived: the "
                      "Kalman filter, A star search, impedance control, random trees, iterative LQR, fast simulators, "
                      "MPPI.") as tr:
            self.play(Create(spine), FadeIn(heads), run_time=1.0)
            until(self, tr, "For half a century", 2.18, lead=0.2)
            self.play(LaggedStart(*[FadeIn(r, shift=0.15 * DOWN) for r in derived], lag_ratio=0.6),
                      run_time=max(3.0, tr.get_remaining_duration() - 0.2))
        with self.say("Learning from demonstrations was there too, as DAgger in twenty eleven.") as tr:
            self.play(Indicate(heads[1], color=LEARN_C, scale_factor=1.2), run_time=1.0)
            until(self, tr, "as DAgger", 2.80, lead=0.3)
            self.play(FadeIn(dagger, shift=0.15 * DOWN), run_time=0.8)
            self.play(Indicate(dagger, color=LEARN_C, scale_factor=1.15), run_time=1.0)
        with self.say("Then simulation became cheap, and learning took over: policies trained in simulation, world "
                      "models, walking learned in minutes, and in twenty twenty-three, chunked and diffusion policies "
                      "and models that read words.") as tr:
            self.play(Indicate(mujoco, color=EMPH, scale_factor=1.15), run_time=1.2)      # a fast simulator, 2012
            until(self, tr, "learning took over", 2.32)
            self.play(Indicate(heads[1], color=LEARN_C, scale_factor=1.2), run_time=1.0)
            until(self, tr, "policies trained in simulation", 4.24, lead=0.3)
            self.play(LaggedStart(*[FadeIn(r, shift=0.15 * DOWN) for r in later], lag_ratio=0.6),
                      run_time=max(3.0, tr.get_remaining_duration() - 0.2))
        self.wait(1.0)
        end_act(self)

    # ------------------------------------------------------------------------------------- act 4: unsolved
    def unsolved(self):
        cards = [("data at scale", "TinyVLA on unseen", f"pairs: {HELD_OUT:.2f} success"),
                 ("dexterity and touch", "a parallel gripper,", "simple friction"),
                 ("long horizons", "errors compound", "with time"),
                 ("reliability", "cliffs just past", "the training data"),
                 ("evaluation", "20 of 20 successes fit", f"a true rate of {TWENTY:.2f}"),
                 ("safety", "guarantees came", "only from models")]
        group = VGroup()
        for i, (title, *lines) in enumerate(cards):
            box = RoundedRectangle(width=4.1, height=1.75, corner_radius=0.15).set_fill(FAINT, 0.25).set_stroke(MUTED, 2)
            text = VGroup(*[label(line, size=26, color=MUTED) for line in lines]).arrange(DOWN, buff=0.08)
            g = VGroup(box, T(title, size=30, color=INK).move_to(box.get_center() + 0.45 * UP),
                       text.move_to(box.get_center() + 0.22 * DOWN))
            assert text.width < 3.8
            g.move_to([-4.35 + 4.35 * (i % 3), 0.85 - 2.05 * (i // 3), 0])
            group.add(g)
        head = T("still open", size=36, color=EMPH).move_to([0, 2.65, 0])
        with self.say("Six problems are still open, and the course met every one of them: robot data at scale, hands "
                      "that feel what they touch, and long tasks, where errors compound.") as tr:
            self.play(FadeIn(head), run_time=0.8)
            self.play(LaggedStart(*[FadeIn(g, shift=0.2 * UP) for g in group[:3]], lag_ratio=0.7),
                      run_time=max(3.0, tr.get_remaining_duration() - 0.2))
        with self.say("Reliability outside the training data; evaluation, where twenty successes in twenty trials "
                      "still prove little; and safety, where only the derived controllers came with any "
                      "guarantee.") as tr:
            self.play(LaggedStart(*[FadeIn(g, shift=0.2 * UP) for g in group[3:]], lag_ratio=0.8),
                      run_time=max(3.0, tr.get_remaining_duration() - 0.2))
        self.wait(1.0)
        end_act(self)
