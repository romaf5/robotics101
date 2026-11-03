"""Practice · mini-projects: a pendulum swung up through a model learned from a few hundred real steps; a humanoid
pushed, planning the steps that stop it and recovering on a robot that is not quite its model."""
from common import md, code, practice_cells

PART = "M"
CELLS = []

CELLS.append(md(r"""
---
# Mini-projects

Two projects that combine the Parts of `05_the_frontier.ipynb`, two steps each. Each step is a task with its own
tests and hints; the second step of a project calls the function you wrote in the first, so do them in order. The
second step's tests first run the first step's tests again, and say so if those do not pass any more.

* **M1 · A model learned in half a minute** (Parts 20 and 22, with Part 9's MPPI): an ensemble that learns a
  pendulum's dynamics from a few hundred real steps, then a loop that learns while it acts until it can swing the
  pendulum up and hold it, on a budget of real interactions.
* **M2 · Pushed** (Part 21, with 21.7's two rates): the footsteps that stop a pushed humanoid, planned on the linear
  inverted pendulum, then the recovery itself, on a robot whose centre of mass is lower than the planner thinks.
"""))

# ------------------------------------------------------------------------------------------------------ M1
CELLS.append(md(r"""
## M1 · A model learned in half a minute

The robot: a pendulum, 1 kg at the end of a 1 m rod, with a motor at the pivot that gives at most 4 N·m. Gravity's
torque on the horizontal pole is 9.8 N·m, so the motor cannot lift it straight up: it must swing it up, pumping, as
the cart-pole did. The state is $[\theta, \dot\theta]$ with $\theta = 0$ **upright** and $\pi$ hanging (as the
cart-pole's pole); the action is the torque, `(1,)` in N·m; one step is 50 ms. `RealPendulum` below is the real
robot: each call steps a batch of states and **counts** the states it stepped as real interactions, and a robot made
with a budget refuses to go beyond it. A real robot does not come with its equations: your code may use the pendulum
only by **calling** such a robot, never through its equations (the tests switch them off while your functions run)
or the robot's insides.
"""))

CELLS.append(code(r"""
from r101.geometry import wrap_angle
from r101.optimal import discretize, mppi, mppi_weights, rollout
from r101.learn.worldmodel import EnsembleLinear
PEND_DT, PEND_U_MAX = 0.05, 4.0                           # 20 steps a second; the motor's largest torque (N·m)


def pendulum_dynamics(x, u):
    '''The pendulum's equations, for the real robot only: theta_ddot = g sin(theta) - 0.1 theta_dot + u (1 kg, 1 m).'''
    x, u = np.asarray(x, dtype=float), np.asarray(u, dtype=float)
    return np.stack([x[..., 1], 9.81 * np.sin(x[..., 0]) - 0.1 * x[..., 1] + u], axis=-1)


pendulum_F = discretize(pendulum_dynamics, PEND_DT)


class BudgetSpent(RuntimeError):
    '''What a RealPendulum raises when a call would take it beyond its budget of real steps.'''


def _real_pendulum(physics):                      # the robot's physics stay in here, out of reach
    class RealPendulum:
        '''The real robot: robot(X, U) steps states (..., 2) under torques (..., 1), clipped to the motor's limit, by
        50 ms. Every state stepped counts as one real interaction (robot.calls, and RealPendulum.total over every
        robot made); with a budget, a call that would go beyond it raises BudgetSpent (a RuntimeError).'''
        total = 0
        __slots__ = ("calls", "budget")

        def __init__(self, budget=None):
            self.calls, self.budget = 0, budget

        def __call__(self, x, u):
            x = np.asarray(x, dtype=float)
            n = int(np.prod(x.shape[:-1]))
            if self.budget is not None and self.calls + n > self.budget:
                raise BudgetSpent(f"this robot's budget of {self.budget} real steps is spent")
            self.calls += n
            RealPendulum.total += n
            return physics(x, np.clip(np.asarray(u, dtype=float)[..., 0], -PEND_U_MAX, PEND_U_MAX))
    return RealPendulum


RealPendulum = _real_pendulum(discretize(pendulum_dynamics, PEND_DT))


def pendulum_cost(X, U):
    '''The swing-up cost of plans X (..., H + 1, 2), U (..., H, 1): the wrapped angle squared and a little speed and
    torque, summed over the steps; low when the pendulum is upright and still.'''
    return (wrap_angle(X[..., 1:, 0]) ** 2 + 0.1 * X[..., 1:, 1] ** 2).sum(-1) + 0.01 * (U[..., 0] ** 2).sum(-1)


def pendulum_random_data(robot, n, seed):
    '''n transitions of random torques from hanging, on the robot given.'''
    r, x, rows = np.random.default_rng(seed), np.array([np.pi, 0.0]), []
    for _ in range(n):
        u = r.uniform(-PEND_U_MAX, PEND_U_MAX, size=1)
        x_next = robot(x, u)
        rows.append((x, u, x_next))
        x = x_next
    return {key: np.array([row[i] for row in rows]) for i, key in enumerate(("x", "u", "x_next"))}
"""))

CELLS += practice_cells("M1.1", "An ensemble of the pendulum", 4, "implement",
    r"""
Write `fit_pendulum(data, seed)`: an ensemble that learns the pendulum's dynamics from transitions, Part 20's way, on
a new robot. `DynamicsEnsemble` and `featurize` are built for the cart-pole's four numbers; this robot has two.

* **Receives** transitions `{"x" (N, 2), "u" (N, 1), "x_next" (N, 2)}` and a seed for every random draw.
* **Returns** a function `step(X, U)` that takes states `(K, 2)` and torques `(K, 1)` (NumPy) and returns every
  member's prediction of the next states, an array `(E, K, 2)` with E ≥ 3.

The tests give it 300 transitions of random torques from hanging (`pendulum_random_data`), then ask: that the
members' mean predicts 300 fresh transitions of the same kind with an error of the pole's speed below a tenth of its
typical change in a step; that the members disagree at least 5 times more upright at rest (which random torques never
reach) than hanging at rest; that the pendulum at $\theta = \pi + 0.2$ and at $-\pi + 0.2$, the same pole, gets the same
predicted change; and that training takes under 15 seconds.
""",
    r"""
def fit_pendulum(data, seed):
    # YOUR CODE HERE: train E >= 3 members, then return step(X, U) -> (E, K, 2)
    raise NotImplementedError
""",
    r"""
def _tests(fn):
    import time
    data = pendulum_random_data(RealPendulum(), 300, seed=1)
    with switched_off(pendulum_dynamics, pendulum_F):
        start = time.perf_counter()
        step = fn({k: v.copy() for k, v in data.items()}, 0)
        seconds = time.perf_counter() - start
    assert step is not None and callable(step), "return the function step(X, U)"
    assert seconds < 15, f"training took {seconds:.1f} s: keep it under 15 s (a smaller network, fewer steps)"
    fresh = pendulum_random_data(RealPendulum(), 300, seed=2)
    got = step(fresh["x"], fresh["u"])
    assert got is not None, "step returns every member's next states"
    got = np.asarray(got.detach() if torch.is_tensor(got) else got, dtype=float)
    assert got.ndim == 3 and got.shape[1:] == (300, 2), f"step returns (E, K, 2): got {got.shape}"
    assert got.shape[0] >= 3, f"an ensemble of at least 3 members, got {got.shape[0]}"
    assert np.all(np.isfinite(got)), "the predictions contain NaN or inf"
    change = fresh["x_next"] - fresh["x"]
    error = np.abs(got.mean(0) - fresh["x_next"])[:, 1].mean() / np.abs(change[:, 1]).mean()
    if error > 0.9:
        raise AssertionError(f"the members' mean is off by {error:.2f} of the typical change of the pole's speed: is "
                             "the next state the state plus the predicted change, in physical units?")
    assert error < 0.1, (f"on fresh transitions the members' mean is off by {error:.3f} of the typical change of the "
                         "pole's speed in a step: normalise inputs and targets, predict the change, and train longer")
    a = np.array([[np.pi + 0.2, 0.5], [-np.pi + 0.2, 0.5]])
    seam = np.asarray(step(a, np.array([[1.0], [1.0]])), dtype=float) - a
    if np.allclose(np.abs(seam[:, 0, 0] - seam[:, 1, 0]), 2 * np.pi, atol=0.05):
        raise AssertionError("for the pole at theta = pi + 0.2 and at -pi + 0.2, the same pole, your members predict "
                             "the same next angle, a whole turn from one of them: predict the change of the state, and "
                             "add it to the state")
    assert np.allclose(seam[:, 0], seam[:, 1], atol=1e-5), (
        "the pendulum at theta = pi + 0.2 and at -pi + 0.2 is the same pole, yet your members predict different "
        "changes: give the network the angle as a point on the circle (cos, sin), as featurize does")
    rest = np.array([[0.0, 0.0], [np.pi, 0.0]])
    preds = np.asarray(step(rest, np.zeros((2, 1))), dtype=float)
    spread = preds.std(axis=0).max(axis=1)                           # upright, hanging
    assert spread[0] > 0, "the members agree exactly everywhere: give each its own random start and its own resample"
    assert spread[0] >= 5 * spread[1], (
        f"upright at rest, which the data never reached, the members disagree only "
        f"{spread[0] / max(spread[1], 1e-12):.1f} times more than hanging at rest: does each member start from its own "
        "random weights and learn from its own bootstrap resample?")
""",
    [r"""Part 20's recipe on two numbers: inputs $[\cos\theta, \sin\theta, \dot\theta, u]$, target the change
$x_{t+1} - x_t$, both normalised by the data's mean and spread, E members each with its own initial weights and its
own bootstrap resample.""",
     r"""`EnsembleLinear(E, 4, 64)`, `(E, 64, 64)`, `(E, 64, 2)` with SiLU between them hold E members in one tensor. A
bootstrap index per member: `torch.randint(N, (E, N), generator=g)`; a mini-batch per member:
`boot.gather(1, torch.randint(N, (E, 128), generator=g))`. A few hundred to a thousand Adam steps are enough for 300
transitions.""",
     r"""`step(X, U)`: features of the query, normalised, `.expand(E, -1, -1)` so that every member sees them,
through the network, un-normalised, plus `X`. Return `(E, K, 2)` as a NumPy array."""],
    r"""
def fit_pendulum(data, seed):
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    x, u, x_next = (np.asarray(data[k], dtype=float) for k in ("x", "u", "x_next"))
    feats = lambda x, u: np.stack([np.cos(x[..., 0]), np.sin(x[..., 0]), x[..., 1], u[..., 0]], axis=-1)
    X, Y = feats(x, u), x_next - x                          # the angle as a point on the circle; learn the change
    mx, sx, my, sy = X.mean(0), X.std(0) + 1e-6, Y.mean(0), Y.std(0) + 1e-9
    Xn = torch.tensor((X - mx) / sx, dtype=torch.float32)
    Yn = torch.tensor((Y - my) / sy, dtype=torch.float32)
    E, N = 5, len(X)
    layers = nn.ModuleList([EnsembleLinear(E, 4, 64), EnsembleLinear(E, 64, 64), EnsembleLinear(E, 64, 2)])

    def net(h):
        for layer in layers[:-1]:
            h = F.silu(layer(h))
        return layers[-1](h)

    opt = torch.optim.Adam(layers.parameters(), lr=2e-3)
    boot = torch.randint(N, (E, N), generator=gen)           # each member learns from its own bootstrap resample
    for _ in range(800):
        rows = boot.gather(1, torch.randint(N, (E, 128), generator=gen))
        loss = ((net(Xn[rows]) - Yn[rows]) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()

    def step(Xq, Uq):
        Xq, Uq = np.asarray(Xq, dtype=float), np.asarray(Uq, dtype=float)
        h = torch.tensor((feats(Xq, Uq) - mx) / sx, dtype=torch.float32).expand(E, -1, -1)
        with torch.no_grad():
            return Xq + net(h).double().numpy() * sy + my     # every member's next state, in physical units
    return step
""", "fit_pendulum")

CELLS += practice_cells("M1.2", "Swing it up on a budget", 4, "implement",
    r"""
Now learn while acting, as 20.6 did for the cart-pole, on this robot and a **budget**. Write `swing_up(robot, budget,
seed)`, which interacts with the real pendulum `robot` (a `RealPendulum` made with that budget) for at most `budget`
real steps, learns from what it sees with your `fit_pendulum`, and returns a **controller** `act(x)` → a torque `(1,)`
that swings the pendulum up from hanging and holds it.

The tests give you 600 real steps (30 seconds of the robot's life) and a seed; then they run your controller, fixed
(it may plan, but it learns nothing more), from hanging for 10 seconds on a fresh robot, and ask that the pendulum is
within 0.2 rad of upright in each of the last 3 seconds. The robot is your only way to the pendulum: the equations are
switched off while `swing_up` runs, the robot keeps its physics to itself, and another `RealPendulum` of your own
would be found out, since the tests count every real step any robot makes. They also count your calls of
`fit_pendulum` and the calls of the models it returns: learning must spend at least a third of the budget and fit at
least twice (it learns while it acts), and the controller must decide through a model that `fit_pendulum` returned.

How you explore, plan and learn is yours. Part 20's loop works: some random torques first, then episodes from
hanging in which MPPI plans through the model (Part 9's `mppi` takes any batched step: the members' mean is one; the
cost is `pendulum_cost`), refitting on all the data after each. The whole check, learning and test, must take under
two minutes.
""",
    r"""
def swing_up(robot, budget, seed):
    # YOUR CODE HERE: learn within the budget, then return act(x) -> torque (1,)
    raise NotImplementedError
""",
    r"""
def _tests(fn):
    import time
    builds_on("M1.1", globals().get("fit_pendulum"), fn)          # your fit_pendulum first: this step stands on it
    learn, models = globals()["fit_pendulum"], []

    def counted_fit(data, seed):                         # your fit_pendulum, with its calls and its models' counted
        step, record = learn(data, seed), {"calls": 0}
        models.append(record)

        def counted_step(X, U):
            record["calls"] += 1
            return step(X, U)
        return counted_step

    robot, before = RealPendulum(budget=600), RealPendulum.total
    start = time.perf_counter()
    globals()["fit_pendulum"] = counted_fit
    try:
        with switched_off(pendulum_dynamics, pendulum_F):
            act = fn(robot, 600, 3)
    except BudgetSpent as error:
        raise AssertionError(f"learning went beyond the budget: {error}. Count the real steps you spend "
                             "(robot.calls) and stop exploring before the budget runs out") from None
    except AttributeError as error:
        if getattr(error, "obj", None) is not robot:      # an honest bug of the learner's own, reported as it is
            raise
        raise AssertionError(f"{error}: the robot keeps its insides to itself; your code may only call it, "
                             "robot(X, U)") from None
    finally:
        globals()["fit_pendulum"] = learn
    assert act is not None and callable(act), "return the controller act(x)"
    spent = RealPendulum.total - before
    assert spent <= 600, (f"{spent} real steps were taken while learning, by your robot and others: the budget is 600, "
                          "and a RealPendulum of your own is real steps too")
    assert spent >= 200 and len(models) >= 2, (
        f"learning spent {spent} real steps and called fit_pendulum {len(models)} time(s): learn while acting, "
        "with at least a third of the budget (200 steps) and at least two fits, each on the data so far")
    judge, x, angles = RealPendulum(), np.array([np.pi, 0.0]), []
    consulted = sum(record["calls"] for record in models)
    with switched_off(pendulum_dynamics, pendulum_F):
        for _ in range(200):                                       # 10 s from hanging, the controller fixed
            x = judge(x, np.asarray(act(x.copy()), dtype=float).reshape(1))
            angles.append(x[0])
    seconds = time.perf_counter() - start
    assert sum(record["calls"] for record in models) > consulted, (
        "while your controller ran, it never called a model that your fit_pendulum returned: it must decide through "
        "what was learned (plan through the model, as MPPI does)")
    off = np.abs(wrap_angle(np.array(angles)))
    assert np.all(off[-60:] < 0.2), (
        f"from hanging, your controller's pendulum is within 0.2 rad of upright in {np.sum(off[-60:] < 0.2)} of the "
        f"last 60 steps (it ends {off[-1]:.2f} rad from upright; it came within 0.2 rad of upright "
        f"{'at ' + str(round(0.05 * np.argmax(off < 0.2), 2)) + ' s' if (off < 0.2).any() else 'never'}). Does the "
        "model know the states the swing-up goes through? Each planned episode adds data where the plan goes; refit "
        "on all of it before the next")
    assert seconds < 120, (f"learning and the 10-second test took {seconds:.0f} s: keep the whole check under two "
                           "minutes (fewer MPPI samples, a shorter horizon)")
""",
    [r"""Three ingredients: data (start with random torques, a hundred steps or so), a model (`fit_pendulum` on all
the data so far), and a planner through the model. Then alternate: an episode from hanging with the planner, the new
data added, the model refitted. Keep count of `robot.calls` against the budget.""",
     r"""A planner: `mean_step = lambda X, U: model(X, U).mean(0)`; at every step `plan, _ = mppi(mean_step,
pendulum_cost, x, plan, 200, 1.5, 1.0, rng, u_limit=PEND_U_MAX)`, act `plan[0]`, then shift the plan by one step for the
next call (a horizon of about 25 steps, 1.25 s, sees a whole pump of the swing). Wrap it as a closure that keeps its
plan between calls.""",
     r"""Episodes of 120 steps (6 s) leave room for four or five of them after 100 random steps; stop early once an
episode ends with the pendulum held for its last 2 s. Return a fresh planner over a model fitted on everything. A run
like this holds the pendulum after 200 to 600 real steps: half a minute of the robot's time."""],
    r"""
def swing_up(robot, budget, seed):
    rng = np.random.default_rng(seed)
    data = {"x": [], "u": [], "x_next": []}

    def episode(policy, steps):                          # from hanging, on the real robot; every step is recorded
        x = np.array([np.pi, 0.0])
        for _ in range(steps):
            u = np.asarray(policy(x), dtype=float).reshape(1)
            x_next = robot(x, u)
            for key, value in zip(("x", "u", "x_next"), (x, u, x_next)):
                data[key].append(value)
            x = x_next
        return np.array(data["x_next"][-steps:])

    def planner(model):                                  # MPPI through the members' mean, its plan kept between calls
        mean_step, state = (lambda X, U: model(X, U).mean(0)), {"plan": np.zeros((25, 1))}

        def act(x):
            plan, _ = mppi(mean_step, pendulum_cost, x, state["plan"], 200, 1.5, 1.0, rng, u_limit=PEND_U_MAX)
            state["plan"] = np.vstack([plan[1:], plan[-1:]])          # the warm start for the next decision
            return plan[0].copy()
        return act

    fitted = lambda k: fit_pendulum({key: np.array(value) for key, value in data.items()}, seed + k)
    episode(lambda x: rng.uniform(-PEND_U_MAX, PEND_U_MAX, size=1), 100)
    k = 0
    while robot.calls + 120 <= budget:                   # learn while acting: plan, act, add the data, refit
        states = episode(planner(fitted(k)), 120)
        k += 1
        if np.all(np.abs(wrap_angle(states[-40:, 0])) < 0.2):
            break
    return planner(fitted(100))
""", "swing_up")

# ------------------------------------------------------------------------------------------------------ M2
CELLS.append(md(r"""
## M2 · Pushed

A humanoid is walking and stands, for the moment, on its **left** foot, centred at $(0, 0.1)$ m, its COM right above
it at rest, when a push gives the COM a velocity $v$. If the capture point $\xi = c + v/\omega$ (21.2) is still on the
sole, the ankles stop it; otherwise it must step, maybe several times. The model, the linear inverted pendulum in both
horizontal directions, with these rules (the cell below holds the numbers and three small helpers):

* the COM height is `Z_C` = 0.7 m, so $\omega$ = `OMEGA`; a sole is a rectangle `FOOT` = 20 × 8 cm, aligned with the
  axes, centred on its foot's position;
* a step takes `SWING` = 0.3 s, from the moment it is decided until the foot is down; during it, the ankle holds the
  ZMP at the point of the stance sole **nearest to the capture point** at the step's start (`sole_nearest`), the best it
  can do to slow the capture point down;
* the feet alternate (after the left foot, the right one steps, then the left...) and a foot can only land in reach of
  the stance foot: its centre at most 0.40 m behind and 0.60 m ahead of the stance foot's, and between 0.12 and 0.60 m
  to the side, outwards (the right foot to the right of the left one, never crossing): `reach_box(stance, side)` gives
  that rectangle for the foot that steps next, when `side` is the stance foot;
* the robot is **captured** when the capture point lies on the stance sole (`in_sole`): from then on its ankles alone
  can bring it to rest.
"""))

CELLS.append(code(r"""
Z_C, OMEGA = 0.7, np.sqrt(9.81 / 0.7)                       # the planner's COM height (m), and omega (1/s)
FOOT, SWING = np.array([0.20, 0.08]), 0.3                   # a sole's length and width (m); a step's duration (s)
REACH_X, REACH_Y = (-0.40, 0.60), (0.12, 0.60)              # where the next foot may land, from the stance foot (m)


def in_sole(point, centre):
    '''Whether a point (2,) lies on the sole centred at centre (2,).'''
    return bool(np.all(np.abs(np.asarray(point, dtype=float) - centre) <= FOOT / 2 + 1e-9))


def sole_nearest(point, centre):
    '''The point of the sole centred at centre nearest to point: where the ankle puts the ZMP.'''
    return np.clip(np.asarray(point, dtype=float), centre - FOOT / 2, centre + FOOT / 2)


def reach_box(stance, side):
    '''(low, high): the corners of the rectangle where the next foot's centre may land, when the stance foot, at
    stance (2,), is the `side` ("left" or "right") one; the next foot is the other one.'''
    out = 1.0 if side == "right" else -1.0                  # after a right stance the left foot steps, to +y
    y = sorted([stance[1] + out * REACH_Y[0], stance[1] + out * REACH_Y[1]])
    return np.array([stance[0] + REACH_X[0], y[0]]), np.array([stance[0] + REACH_X[1], y[1]])
"""))

CELLS += practice_cells("M2.1", "The fewest steps that stop a push", 4, "implement",
    r"""
Write `capture_steps(com, vel, stance, side, max_steps=3)`: the footsteps that capture the robot under the rules
above, **as few as possible**.

* **Receives** the COM's position `com` `(2,)` and velocity `vel` `(2,)` just after the push, the stance foot's centre
  `stance` `(2,)`, which foot it is (`side`, `"left"` or `"right"`), and the most steps allowed.
* **Returns** an array `(k, 2)` of the centres where the stepping feet land, in order (the other foot first, then
  alternating), with $k$ the smallest number of steps that captures the robot, `0` (an empty `(0, 2)` array) if it is
  captured already; or `None` if no plan of at most `max_steps` steps captures it.

Two questions carry the whole task: what the capture point does during a step, with the ZMP fixed at one point
(21.2), and where a foot should land when it cannot capture the robot by itself, so that the steps after it can. The
tests simulate your plans under the rules, and compare the number of steps with the fewest that a search over
footstep grids found (fewer, if you find a valid plan with fewer, is fine). Each call must take under 5 seconds: a grid
of 13 × 13 candidate places for each earlier foot is fine enough, and is quick.
""",
    r"""
def capture_steps(com, vel, stance, side, max_steps=3):
    com, vel, stance = (np.asarray(a, dtype=float) for a in (com, vel, stance))
    # YOUR CODE HERE: return the (k, 2) footsteps, or None
    raise NotImplementedError
""",
    r"""
def _tests(fn):
    import time

    def simulate(com, vel, stance, side, steps):         # the rules above, for one plan: (captured, the final miss)
        c, v, stance = np.array(com, dtype=float), np.array(vel, dtype=float), np.asarray(stance, dtype=float)
        ch, sh = np.cosh(OMEGA * SWING), np.sinh(OMEGA * SWING)
        for k, foot in enumerate(steps):
            box = reach_box(stance, side)
            if np.any(foot < box[0] - 1e-9) or np.any(foot > box[1] + 1e-9):
                return False, (f"step {k + 1} lands at {foot.round(3)}, out of reach of the stance foot at "
                               f"{stance.round(3)}")
            zmp = sole_nearest(c + v / OMEGA, stance)       # the pendulum through the step, the ZMP held there
            c, v = zmp + (c - zmp) * ch + v / OMEGA * sh, OMEGA * (c - zmp) * sh + v * ch
            stance, side = foot, "right" if side == "left" else "left"
        xi = c + v / OMEGA
        miss = np.linalg.norm(xi - sole_nearest(xi, stance))
        return in_sole(xi, stance), f"the capture point ends {100 * miss:.1f} cm off the last sole"

    com, stance = np.array([0.0, 0.1]), np.array([0.0, 0.1])
    cases = [((0.2, 0.0), 0), ((0.3, 0.1), 0), ((0.0, -0.6), 1), ((0.4, -0.4), 1), ((1.0, -0.6), 1),
             ((-0.4, -0.4), 1), ((0.8, 0.0), 2), ((-0.6, 0.0), 2), ((0.0, 0.2), 2), ((1.24, -0.23), 2),
             ((0.0, -0.9), 3), ((1.4, 0.0), 3), ((0.0, 0.4), None), ((1.6, 0.0), None),
             ((0.5, 0.4), None)]                        # (push, the fewest steps) found offline by a grid search
    for push, fewest in cases:
        vel = np.array(push, dtype=float)
        start = time.perf_counter()
        got = fn(com.copy(), vel.copy(), stance.copy(), "left")
        seconds = time.perf_counter() - start
        where = f"a push of {vel} m/s on the left foot"
        assert seconds < 5.0, f"{where}: the plan took {seconds:.1f} s: at most 5 s per call"
        if fewest is None:
            if got is not None:
                got = np.asarray(got, dtype=float).reshape(-1, 2)
                ok, why = simulate(com, vel, stance, "left", got)
                assert ok and len(got) <= 3, (f"{where}: no plan of at most 3 steps captures the robot, and yours does "
                                              f"not either ({why if not ok else f'{len(got)} steps'}): return None")
            continue
        assert got is not None, f"{where}: {fewest} step(s) capture the robot; you returned None"
        got = np.asarray(got, dtype=float)
        assert got.ndim == 2 and got.shape[1] == 2, (
            f"{where}: return an array (k, 2) of footsteps, got shape {got.shape}")
        ok, why = simulate(com, vel, stance, "left", got)
        assert ok, f"{where}: your {len(got)}-step plan does not capture the robot: {why}"
        assert len(got) <= fewest, (f"{where}: your plan captures the robot in {len(got)} steps, but {fewest} "
                                    f"{'is' if fewest == 1 else 'are'} enough. Is the reachable point nearest the "
                                    "capture point always the best place for a foot that will not be the last?")
    two = [push for push, fewest in cases if fewest == 2][0]
    assert fn(com.copy(), np.array(two, dtype=float), stance.copy(), "left", max_steps=1) is None, (
        "max_steps is an argument: a push that needs two steps, with max_steps=1, gets None")
    on_right = np.array([0.0, -0.1])
    right = fn(on_right.copy(), np.array([0.6, 0.3]), on_right.copy(), "right")
    assert right is not None and simulate(on_right, np.array([0.6, 0.3]), on_right, "right",
                                          np.asarray(right, dtype=float))[0], (
        "standing on the right foot at (0, -0.1), pushed forward and to the left: one step captures the robot, the "
        "left foot landing to the left of the right one")
""",
    [r"""During a step the ZMP is fixed at $p$, so the capture point moves as $\xi(t) = p + (\xi_0 - p)\,e^{\omega t}$:
at touchdown it is $p + (\xi_0 - p)\,e^{\omega\,\mathrm{SWING}}$, whatever the foot does. The foot only decides where
the next sole is. For the last step the best place is clear; what about a step that cannot capture the robot itself?""",
     r"""The last foot captures the robot exactly when the point of its reach rectangle nearest to the touchdown
capture point (`np.clip(xi, low, high)`) puts that point on its sole. An earlier foot decides two things for the next
step: where its ZMP can be, and where the next reach rectangle lies. The nearest point is a good first try, but not
always the best: search, fewest steps first, over a grid of candidate places in the rectangle.""",
     r"""A recursive `plan(xi, stance, side, left)`: compute the touchdown capture point; if the nearest reachable foot
captures it, return `[that foot]`; if `left == 1`, return None; else try the nearest point and then a grid of, say,
13 × 13 places in the reach rectangle as this foot, recursing with `left - 1` from it. Call it with `left` = 1, 2, 3 in
turn and return the first plan found. A push straight forward needs two steps here: the right foot cannot land under a
capture point that stays on the left foot's line."""],
    r"""
def capture_steps(com, vel, stance, side, max_steps=3):
    com, vel, stance = (np.asarray(a, dtype=float) for a in (com, vel, stance))
    xi = com + vel / OMEGA
    if in_sole(xi, stance):
        return np.zeros((0, 2))

    def plan(xi, stance, side, left):                     # a plan of at most `left` steps from here, or None
        p = sole_nearest(xi, stance)                      # the ankle's best: the ZMP nearest the capture point
        xi = p + (xi - p) * np.exp(OMEGA * SWING)         # the capture point at touchdown, wherever the foot lands
        low, high = reach_box(stance, side)
        nearest = np.clip(xi, low, high)
        if in_sole(xi, nearest):                          # the last foot: the nearest reachable place decides
            return [nearest]
        if left == 1:
            return None
        other = "right" if side == "left" else "left"
        grid = [np.array([x, y]) for x in np.linspace(low[0], high[0], 13) for y in np.linspace(low[1], high[1], 13)]
        for foot in [nearest] + grid:                     # an earlier foot: the nearest place is not always the best
            rest = plan(xi, foot, other, left - 1)
            if rest is not None:
                return [foot] + rest
        return None

    for k in range(1, max_steps + 1):                     # the fewest steps first
        found = plan(xi, stance, side, k)
        if found is not None:
            return np.array(found)
    return None
""", "capture_steps")

CELLS.append(code(r"""
class PushedRobot:
    '''The real robot of M2.2: the same two-dimensional linear inverted pendulum, but its COM is 0.63 m high, not the
    0.7 m the planner assumes, so its capture point runs away faster than the plan expects. It stands on its left foot
    at (0, 0.1), its COM above it, and is pushed at t = 0 to the velocity `push`.

    robot.com, robot.vel: what its sensors measure (exact); robot.stance, robot.side: the stance foot; robot.t: time
    (s); robot.steps: steps taken, the last landing at robot.landed (s); robot.fallen: True once the COM is more than
    0.6 m from the stance foot (robot.fell: when).
    robot.stand(zmp_of, seconds) and robot.swing(zmp_of, foot) run it in ticks of 2 ms, with the ZMP that
    zmp_of(com, vel) asks for clipped onto the stance sole; swing() puts the free foot down after SWING seconds at
    `foot`, which must be within reach (else ValueError).'''

    def __init__(self, push, z_true=0.63, dt=0.002):
        self.omega, self.dt = np.sqrt(9.81 / z_true), dt
        self.com, self.vel = np.array([0.0, 0.1]), np.array(push, dtype=float)
        self.stance, self.side, self.t, self.steps, self.fallen = np.array([0.0, 0.1]), "left", 0.0, 0, False
        self.landed, self.fell = 0.0, None

    def _tick(self, zmp):
        p = sole_nearest(np.asarray(zmp, dtype=float), self.stance)
        c, s = np.cosh(self.omega * self.dt), np.sinh(self.omega * self.dt)     # exact for a ZMP held over a tick
        self.com, self.vel = (p + (self.com - p) * c + self.vel / self.omega * s,
                              self.omega * (self.com - p) * s + self.vel * c)
        self.t += self.dt
        if not self.fallen and np.linalg.norm(self.com - self.stance) > 0.6:
            self.fallen, self.fell = True, self.t

    def stand(self, zmp_of, seconds):
        for _ in range(int(round(seconds / self.dt))):
            if not self.fallen:
                self._tick(zmp_of(self.com.copy(), self.vel.copy()))

    def swing(self, zmp_of, foot):
        low, high = reach_box(self.stance, self.side)
        foot = np.asarray(foot, dtype=float)
        if np.any(foot < low - 1e-9) or np.any(foot > high + 1e-9):
            raise ValueError(f"a foot at {foot.round(3)} is out of reach of the stance foot at {self.stance.round(3)}")
        for _ in range(int(round(SWING / self.dt))):
            if not self.fallen:
                self._tick(zmp_of(self.com.copy(), self.vel.copy()))
        self.stance, self.side, self.steps = foot.copy(), "right" if self.side == "left" else "left", self.steps + 1
        self.landed = self.t
"""))

CELLS += practice_cells("M2.2", "Recover on a robot that is not the model", 4, "implement",
    r"""
A plan is a prediction; the robot is the judge. `PushedRobot` (above) is the robot of M2.1's story with one difference:
its COM is 0.63 m high, not 0.7 m, so after the push its capture point runs away faster than your plan assumes.
Write `recover(robot)`, which brings a pushed robot to rest with your `capture_steps`.

* **Receives** a `PushedRobot` just after its push.
* **Returns** nothing: it drives the robot with `robot.swing(...)` and `robot.stand(...)`.

The tests push robots in several directions and ask that, when `recover` returns, the robot has not fallen, its COM is
at rest (slower than 1 cm/s) over its stance sole, and at most 5 s of its time have passed. Think about what the
robot's two rates of 21.7 suggest: the plan is made slowly, once per step; the ZMP is set fast, at every tick, from
what the robot measures. A plan executed blindly, made with the wrong height, can leave the capture point beyond the
last foot.
""",
    r"""
def recover(robot):
    # YOUR CODE HERE: drive the robot to rest with capture_steps, robot.swing and robot.stand
    raise NotImplementedError
""",
    r"""
def _tests(fn):
    builds_on("M2.1", globals().get("capture_steps"), fn)        # your capture_steps first: this step stands on it
    for push in [(0.4, 0.0), (0.0, -0.6), (0.0, 0.2), (0.0, -0.9), (1.4, 0.0), (1.24, -0.23), (-0.3, -0.2),
                 (0.9, -0.2)]:
        robot = PushedRobot(push)
        planned = capture_steps(robot.com.copy(), robot.vel.copy(), robot.stance.copy(), "left")
        try:
            fn(robot)
        except ValueError as error:
            raise AssertionError(f"push {push} m/s: {error}") from None
        where = f"push {push} m/s (the plan at the push: {len(planned)} step(s))"
        assert not robot.fallen, (
            f"{where}: the robot fell at t = {robot.fell:.2f} s, after {robot.steps} step(s) (the last touchdown at "
            f"{robot.landed:.2f} s). Its capture point runs away faster than the planner's model says: plan again from "
            "what the robot measures after every touchdown, keep stepping while no plan captures it, and keep the ZMP "
            "on the capture point in every tick (the robot clips it onto the sole), during steps and while standing")
        assert robot.t <= 5.0 + 1e-9, f"{where}: recovery took {robot.t:.2f} s of the robot's time: at most 5 s"
        speed = np.linalg.norm(robot.vel)
        assert in_sole(robot.com, robot.stance) and speed < 0.01, (
            f"{where}: when recover returned, the COM was {'over' if in_sole(robot.com, robot.stance) else 'not over'} "
            f"the stance sole and moving at {100 * speed:.1f} cm/s. After the last step, keep the ZMP working (stand) "
            "until the COM is at rest above the sole")
""",
    [r"""Two loops at two rates. The slow one: at the push and after each touchdown, plan with `capture_steps` from the
robot's measured `com` and `vel`, and take only the **first** step of the plan. The fast one: inside each step, the ZMP
function the robot calls every tick.""",
     r"""During a step, aim the ZMP at the capture point, `lambda com, vel: com + vel / OMEGA` (the robot clips it onto
the sole, which is the ankle rule). Once a plan says zero steps, stand: capture-point feedback towards the sole's
centre, $p = \xi + k(\xi - c)/\omega$ with $k$ about 3, for a second or three.""",
     r"""`for _ in range(6): plan = capture_steps(robot.com, robot.vel, robot.stance, robot.side)`; stop when
`len(plan) == 0`; when the robot has drifted so far that no plan of three steps is left (`None`), still take the best
single step there is (the reachable place nearest the touchdown capture point); else `robot.swing(aim, plan[0])`.
Then `robot.stand(lambda com, vel: com + vel / OMEGA + 3 * (com + vel / OMEGA - robot.stance) / OMEGA, 3.0)`. The
capture point uses the planner's OMEGA, a little wrong, and the feedback absorbs the difference."""],
    r"""
def recover(robot):
    aim = lambda com, vel: com + vel / OMEGA                     # the ZMP on the capture point: the robot clips it
    for _ in range(6):                                           # slow loop: plan from what the robot measures
        plan = capture_steps(robot.com, robot.vel, robot.stance, robot.side)
        if (plan is not None and len(plan) == 0) or robot.fallen:
            break
        if plan is None:                                         # beyond a 3-step plan: still the best single step
            xi = robot.com + robot.vel / OMEGA
            p = sole_nearest(xi, robot.stance)
            plan = [np.clip(p + (xi - p) * np.exp(OMEGA * SWING), *reach_box(robot.stance, robot.side))]
        robot.swing(aim, plan[0])                                # only the first step: the next plan sees what happened
    centre = robot.stance.copy()
    # fast loop on the last sole: capture-point feedback brings the COM to rest above its centre
    robot.stand(lambda com, vel: com + vel / OMEGA + 3.0 * (com + vel / OMEGA - centre) / OMEGA, 3.0)
""", "recover")
