"""Part 22 · The map.  The loop with every Part placed; the cart-pole swing-up by four methods (and LQR's balance) on
one table, as built and with a pole 50% longer; a decision guide; what is unsolved; where to go next; a reading list;
the final quiz."""
from common import md, code, src, video, quiz_cells, exercise_cells

PART = 22
CELLS = []

# ------------------------------------------------------------------------------------------------------ header
CELLS.append(md(r"""
---
# Part 22 · The map

Part 1 drew a loop, **sense → estimate → plan → control → act**, with a model of the robot in the middle, and
promised that every later Part would rebuild one piece of it. Twenty Parts later every piece has been built, most of
them twice: once **derived**, from equations someone wrote down (notebooks 1 to 3), and once **learned**, from
simulated trials, demonstrations or the robot's own data (notebooks 4 and 5). This last Part steps back and asks the
question a robotics engineer faces on every new project: for this robot and this task, which piece should be derived
and which learned?

The answer is not a slogan. It depends on what you have (a model, a simulator, demonstrations), what you can afford
(real interactions, computation on the robot), and what you must promise (a guarantee). So the Part puts numbers on
it, on the one task the course solved several times.

**What you build**

* The map: the loop with every Part placed, and which boxes today's systems merge into one network.
* One table, computed here, for the cart-pole: the swing-up by iLQR, MPPI, PPO and model-based learning, plus LQR's
  balance, under one definition of success, with what each method needs, what it costs before and during acting, and
  what happens when the pole is 50% longer than the method assumed.
* A decision guide, written as a function in the exercise.
* What is still unsolved, where to go next (a first robot, the frameworks), a reading list by Part, and the final quiz
  of the course.
"""))

CELLS.append(video(22))

# ------------------------------------------------------------------------------------------------------ 22.1
CELLS.append(md(r"""
## 22.1 The loop again, with every box filled

Part 1's table (section 1.4) gave each Part its box. The next cell puts the Parts into the boxes and marks each by
how it fills its box: **derived** (written from a model: Parts 2 to 13) or **learned** (fitted to data: Parts 14 to
20). Part 21 does both: its walking pattern is derived from the linear inverted pendulum, and its tracking controller
is learned. Parts 1 and 22 touch every box and are left out. The act box stays empty, as it did in Part 1: it is the
motors and the world, which a simulator played for us.
"""))

CELLS.append(code(r"""
MAP_BOXES = {2: "model", 3: "model", 4: "model", 5: "model", 6: "control", 7: "control", 8: "plan control",
             9: "plan control", 10: "plan", 11: "estimate", 12: "estimate", 13: "sense", 14: "plan control",
             15: "plan control", 16: "plan control", 17: "plan control", 18: "plan control",
             19: "sense estimate plan control", 20: "model", 21: "plan control"}      # Part 1's table, section 1.4
MAP_HOW = {p: "derived" if p <= 13 else "learned" if p <= 20 else "both" for p in MAP_BOXES}
MAP_RING = {"sense": -150, "estimate": 150, "plan": 90, "control": 30, "act": -30}  # degrees around the ring
MAP_COLOURS = {"derived": PALETTE[0], "learned": PALETTE[6], "both": PALETTE[1]}

def map_parts_in(box):
    '''The Parts that fill `box`, as {"derived": [...], "learned": [...], "both": [...]}.'''
    found = {"derived": [], "learned": [], "both": []}
    for p, boxes in MAP_BOXES.items():
        if box in boxes.split():
            found[MAP_HOW[p]].append(p)
    return found

def map_runs(parts):
    '''"6-9" for [6, 7, 8, 9], "11, 12" for [11, 12]: runs of three or more consecutive Parts shortened.'''
    out, i = [], 0
    while i < len(parts):
        j = i
        while j + 1 < len(parts) and parts[j + 1] == parts[j] + 1:
            j += 1
        out += [f"{parts[i]}-{parts[j]}"] if j - i >= 2 else [str(p) for p in parts[i:j + 1]]
        i = j + 1
    return ", ".join(out)

fig, ax = plt.subplots(figsize=(10, 6.0))
ax.set(xlim=(-6.2, 6.2), ylim=(-3.5, 3.5), aspect="equal"); ax.axis("off")
spots = {k: (4.4 * np.cos(np.deg2rad(a)), 2.35 * np.sin(np.deg2rad(a))) for k, a in MAP_RING.items()}
spots["model"], spots["world"] = (0.0, 0.0), (0.0, -2.75)
map_patches = {}                                                        # each box's outline, where its arrows end
for box, (x, y) in spots.items():
    if box == "world":
        ax.text(x, y, "the world", ha="center", va="center", fontsize=11, style="italic", color=INK2)
        map_patches[box] = ax.add_patch(plt.Rectangle((x - 0.8, y - 0.25), 1.6, 0.5, fc="none", ec="none"))
        continue
    width = 3.4 if box == "model" else 2.6
    map_patches[box] = ax.add_patch(plt.matplotlib.patches.FancyBboxPatch(
        (x - width / 2, y - 0.72), width, 1.44, boxstyle="round,pad=0.05,rounding_size=0.2", fc=GRID, ec=MUTED, lw=1.2))
    ax.text(x, y + 0.42, "model of the robot" if box == "model" else box, ha="center", va="center", fontsize=12,
            weight="bold", color=INK)
    parts = map_parts_in(box)
    lines = [(map_runs(parts[how]), MAP_COLOURS[how]) for how in ("derived", "both", "learned") if parts[how]]
    if not lines:
        lines = [("no Part:", INK2), ("the motors", INK2)]
    for i, (text, colour) in enumerate(lines):                       # one line per kind, derived first
        ax.text(x, y + 0.05 - 0.32 * i, text, ha="center", va="center", fontsize=10, color=colour, weight="bold")
order = ["sense", "estimate", "plan", "control", "act", "world"]
for a, b in zip(order, order[1:] + order[:1]):                      # from box edge to box edge
    ax.annotate("", xy=spots[b], xytext=spots[a],
                arrowprops=dict(arrowstyle="->", color=MUTED, lw=1.2, connectionstyle="arc3,rad=-0.25",
                                patchA=map_patches[a], patchB=map_patches[b], shrinkA=4, shrinkB=4))
for how, colour in MAP_COLOURS.items():
    ax.plot([], [], "s", color=colour, label={"derived": "derived (Parts 2-13)", "learned": "learned (Parts 14-20)",
                                               "both": "both (Part 21)"}[how])
ax.legend(loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.0))
ax.set_title("The robot loop, with the Parts that filled each box")
plt.show()

for box in ["sense", "estimate", "plan", "control", "model"]:
    parts = map_parts_in(box)
    print(f"{box:9s} derived: {str(parts['derived'] + parts['both']):24s} learned: {parts['learned'] + parts['both']}")
"""))

CELLS.append(md(r"""
**What to notice.** Every box but act has been filled both ways (the printed lines: each box has a derived Part and
a learned one). The model in the middle was derived four times, from transforms to dynamics (Parts 2 to 5), and
learned once (Part 20). Sensing was derived once, as camera geometry (Part 13), and learned once, inside the
vision-language-action model (Part 19), which is also the only learned Part that fills sense and estimate at all: the
policies of notebook 4 were handed the simulator's state. So "classical against learned" is not a choice made once
for a robot: it is made box by box.

### Which boxes today's systems merge

The classical stack keeps the boxes apart, each with its own code and its own inputs and outputs that an engineer can
log and test. Learned systems merge neighbouring boxes into one network, trained end to end. The patterns the course
built small copies of:

| System (where the course built a small one) | Merged into one learned piece | Still separate |
|---|---|---|
| Classical arm cell: camera, filter, planner, controller (Parts 3 to 13) | nothing | every box, each with its own model |
| Reinforcement-learning policy (Parts 14, 15) | plan and control, from the state | where the state comes from |
| Imitation policy: cloning, chunks, diffusion (Parts 16 to 18) | plan and control, from the state | where the state comes from; inverse kinematics and the joints' position servos (on the tabletop) |
| Vision-language-action model (Part 19) | sense, estimate, plan and control, from pixels and words | inverse kinematics and the joints' position servos |
| World-model agent (Part 20) | the model in the middle, learned; planning goes through it | the planner (MPPI), or a policy trained inside the model |
| Humanoid with two rates (Part 21) | a slow model that reads the scene and the instruction | a fast controller that keeps the balance, a hundred times a second or more |

Two things recur. Under every learned arm policy of the course a fast, simple feedback loop kept running: the joints'
position servos, Part 6's PD law with gravity compensation, which the simulator runs at every physics step. Part
21's fast controller plays the same role for balance. No large network answers fast enough to hold a joint between
its answers, so it moves the fast loop's set point instead. And the more boxes a network merges, the more data it
needs to cover everything the separate boxes used to handle, and the harder it is to say which box failed when it
does.
"""))

CELLS += quiz_cells("22.1",
    "A quadrotor's learned policy sends a new command, how fast to roll, pitch and yaw and how much total thrust, "
    "50 times a second. What keeps the craft stable in the 20 ms between its answers, and why does the network not "
    "do it itself?",
    ["An onboard rate loop that reads the gyroscope about a thousand times a second: only a loop that fast catches a "
     "tip in between",
     "The network's last command, held: a quadrotor hovers stably on its own, so a fixed thrust keeps it level until "
     "the next answer",
     "The mixer: it turns each commanded rate and thrust into the four motor speeds that produce them, from the "
     "frame's geometry alone",
     "The network's chunk of future commands: a chunk already anticipates the motion, so replaying it needs no "
     "feedback"], "A",
    "The layering of 22.1: a fast, simple feedback loop does the holding, and the network moves its set point. The "
    "flight controller compares the rates the gyroscope measures with the commanded ones and corrects the motors "
    "hundreds to thousands of times a second (Part 6's feedback, a PD or PID law); the policy changes the commanded "
    "rates 50 times a second. A quadrotor does not hover stably on "
    "its own: in 20 ms a gust or a slightly weaker propeller starts it tipping, and a held command does nothing about "
    "it. The mixer is to a quadrotor what inverse kinematics is to an arm, geometry that turns a command into "
    "settings for the actuators with no feedback on what really happened. And a chunk is still a list of commands; "
    "replayed with no feedback, it would be open loop.")

# ------------------------------------------------------------------------------------------------------ 22.2
CELLS.append(md(r"""
## 22.2 One task, several solutions

The cart-pole swing-up appeared four times: as an iLQR plan caught by LQR (Part 8), with MPPI re-planning at every
step (Part 9), as a PPO policy (Part 14) and with MPPI planning through a learned model (Part 20). LQR itself only
balances: Part 8 used it to catch the pole once iLQR had brought it up. So the "five ways" of the course are four
swing-ups and one balance, and LQR enters the table on its own task, starting near upright.

Comparing them means first making the rules the same. Part 20 warned that its task was easier than PPO's: PPO's
environment has a **rail** that ends the episode when the cart passes ±2.4 m, while Part 20's "held" looked at the
angle only, and its cart sometimes ended tens of metres away. Here every method runs under one set of rules:

* **The real system** is Part 5's cart-pole (one RK4 step of 0.02 s, forces of at most 20 N), the same equations that
  PPO's batched environment steps.
* **An episode** is 250 steps (5 s) from hanging, starting as PPO's environment starts (the angle within 0.1 rad of
  hanging, the other three numbers within 0.05).
* **Held** means: the pole within 0.2 rad of upright in each of the last 50 steps, *and* the cart never past ±2.4 m
  (Part 14's definition). Because several methods were built with a cost that cares far more about the angle than
  about the cart's position, the table also counts "angle held", which ignores the rail.
* **The perturbation**: the real pole is 0.75 m long instead of 0.5 m (50% longer; same mass), while every method
  keeps what it was designed or trained with, for 0.5 m. Then each method gets the fix that suits it.
* **Costs** are counted, not timed: model steps (one state moved forward by 0.02 s) and real or simulated
  interactions before acting, and the work of one decision. Times per decision are measured too, on this machine,
  now; another machine gives other times.

Each method keeps its own Part's settings. The next cell builds the real system (two of them: as built and with the
long pole), which also counts every state it steps, so that it can serve as a method's model and have its use
measured.
"""))

CELLS.append(code(r"""
from r101.learn import hub
from r101.learn.worldmodel import mbrl_swingup, model_step_fn, swingup_cost

MAP_THREADS = torch.get_num_threads()                     # restored at the end of 22.2
MAP_DT, MAP_U_MAX, MAP_RAIL = 0.02, 20.0, 2.4              # step (s), largest force (N), PPO's rail (m)
MAP_UP = np.zeros(4)                                       # upright at the centre, at rest
MAP_STEPS = scaled(250, 30)                                # one episode: 5 s
MAP_LAST = min(50, MAP_STEPS)                              # held: each of the last 50 states within 0.2 rad of upright


class MapCartPole:
    '''Part 5's cart-pole with pole length l (m): one RK4 step of 0.02 s for states (..., 4) and forces (..., 1) in
    newtons. It counts the states it has stepped (a batch of K states counts K).'''

    def __init__(self, l=0.5):
        self.l, self.count = l, 0
        self.F = discretize(lambda x, u: cartpole_dynamics(x, u, CartPoleParams(l=l)), MAP_DT)

    def __call__(self, x, u):
        x = np.asarray(x, dtype=float)
        self.count += int(np.prod(x.shape[:-1]))
        return self.F(x, np.asarray(u, dtype=float)[..., 0])


def map_starts(n, upright=False, seed=22):
    '''n starts as PPO's environment draws them: hanging (or upright) at the centre at rest, the angle off by up to
    0.1 rad and the other three numbers by up to 0.05.'''
    r = np.random.default_rng(seed)
    centre = np.array([0.0, 0.0 if upright else np.pi, 0.0, 0.0])
    return centre + np.array([0.05, 0.1, 0.05, 0.05]) * r.uniform(-1, 1, size=(n, 4))


def map_run(make, system, X0, steps=MAP_STEPS):
    '''One episode on `system` from each start in X0, every robot with its own controller make() -> decide(x, t), a
    force (1,) in N. Returns the states (n, steps + 1, 4); "held" (the pole within 0.2 rad of upright for the last
    MAP_LAST states and the cart never past ±2.4 m), "angle" (the angle part alone), "far" (the largest |p|), and
    "ms", the mean time of one decision.'''
    deciders = [make() for _ in X0]
    X, spent = [np.array(X0, dtype=float)], 0.0
    for t in range(steps):
        start = time.perf_counter()
        u = np.array([decide(x, t) for decide, x in zip(deciders, X[-1])]).reshape(len(X0), 1)
        spent += time.perf_counter() - start
        X.append(system(X[-1], np.clip(u, -MAP_U_MAX, MAP_U_MAX)))
    X = np.stack(X, axis=1)
    angle = (np.abs(wrap_angle(X[:, -MAP_LAST:, 1])) < 0.2).all(1)
    return {"X": X, "held": angle & (np.abs(X[:, :, 0]) <= MAP_RAIL).all(1), "angle": angle,
            "far": np.abs(X[:, :, 0]).max(1), "ms": 1e3 * spent / (steps * len(X0))}


def map_count(r):
    '''"held k of n (angle k' of n)" for a result of map_run.'''
    return f"held {r['held'].sum():2d} of {len(r['held'])} (angle {r['angle'].sum():2d} of {len(r['held'])})"


map_nominal, map_long = MapCartPole(0.5), MapCartPole(0.75)        # the real system as built, and with the long pole
map_hang = np.array([0.0, np.pi, 0.0, 0.0])
print("from hanging at rest, pushed right with 20 N for one step:")
print("   pole 0.50 m:", map_nominal(map_hang, np.array([20.0])).round(4))
print("   pole 0.75 m:", map_long(map_hang, np.array([20.0])).round(4))
"""))

CELLS.append(md(r"""
Under the same push the longer pole turns more slowly: its angular speed after one step, the last number, is smaller.
That small difference is all the methods below have to cope with.

**LQR (Part 8)** needs the linearisation at upright: ten model steps (a central difference in each of the four
state components and the force), then one Riccati solve. It is run on its own task, from 20 starts near upright, and
once more from hanging, where its linear model is wrong.
"""))

CELLS.append(code(r"""
torch.set_num_threads(1)                                  # one thread: the small networks below are fastest that way
map_n = scaled(20, 2)
map_model = MapCartPole(0.5)                              # the model each method is given: the pole as built
MAP_K = lqr_infinite(*linearize(map_model, MAP_UP, np.zeros(1)), np.diag([1.0, 10.0, 0.1, 0.1]),
                     np.array([[0.1]]))[0]
map_lqr_steps = map_model.count


def map_lqr(K):
    '''Part 8's balance controller, u = -K x with the angle error wrapped, as a controller factory for map_run.'''
    return lambda: (lambda x, t: -K @ state_error(x, MAP_UP, (1,)))


map_lqr_runs = {"balance, pole as built": map_run(map_lqr(MAP_K), map_nominal, map_starts(map_n, upright=True)),
                "balance, pole 50% longer": map_run(map_lqr(MAP_K), map_long, map_starts(map_n, upright=True)),
                "from hanging, pole as built": map_run(map_lqr(MAP_K), map_nominal, map_starts(map_n))}
print(f"LQR: {map_lqr_steps} model steps before acting (the linearisation), gain K = {(MAP_K.round(2) + 0.0).ravel()}")
for name, r in map_lqr_runs.items():
    print(f"   {name:28s} {map_count(r)}, cart at most {r['far'].max():5.2f} m from the centre, "
          f"{1e3 * r['ms']:.0f} µs per decision")
"""))

CELLS.append(md(r"""
**iLQR (Part 8)** plans once: 100 forces (2 s) from hanging at rest, with Part 8's weights, followed by the plan's own
feedback gains around it and, after the plan ends, the LQR catch. On the long pole it is run as designed, then
re-planned on the true model (and the catch re-designed), which is what an engineer who has measured the new pole
would do.
"""))

CELLS.append(code(r"""
def map_ilqr_plan(model):
    '''Part 8's swing-up plan on `model`: 100 steps from hanging at rest. Returns (X, U, info), the model steps used and
    the seconds.'''
    model.count, start = 0, time.perf_counter()
    plan = ilqr(model, np.array([0.0, np.pi, 0.0, 0.0]), np.zeros((100, 1)), np.diag([0.1, 0.1, 0.01, 0.01]),
                np.array([[0.01]]), np.diag([100.0, 500.0, 10.0, 10.0]), MAP_UP, angle_indices=(1,),
                iters=scaled(200, 5), tol=1e-3, u_limit=MAP_U_MAX)
    return plan, model.count, time.perf_counter() - start


def map_ilqr(plan, K):
    '''The plan with its own gains for its 100 steps (iLQR's sign: plus K), then LQR with gain K (minus K).'''
    X, U, info = plan
    def make():
        def decide(x, t):
            if t < len(U):
                return U[t] + info["K"][t] @ state_error(x, X[t], (1,))
            return -K @ state_error(x, MAP_UP, (1,))
        return decide
    return make


print("iLQR: two plans of 2 s, on the pole as built and on the long pole: about 3 to 5 s on the build machine's CPU, under load (a laptop may differ)")
map_plan, map_plan_steps, map_plan_seconds = map_ilqr_plan(MapCartPole(0.5))
map_true_model = MapCartPole(0.75)                        # the long pole, measured and modelled
map_plan_long, map_plan_long_steps, _ = map_ilqr_plan(map_true_model)
MAP_K_LONG = lqr_infinite(*linearize(map_true_model, MAP_UP, np.zeros(1)), np.diag([1.0, 10.0, 0.1, 0.1]),
                          np.array([[0.1]]))[0]
map_ilqr_runs = {"pole as built": map_run(map_ilqr(map_plan, MAP_K), map_nominal, map_starts(map_n)),
                 "pole 50% longer, plan for 0.5 m": map_run(map_ilqr(map_plan, MAP_K), map_long, map_starts(map_n)),
                 "pole 50% longer, re-planned": map_run(map_ilqr(map_plan_long, MAP_K_LONG), map_long,
                                                         map_starts(map_n))}
print(f"   plan for 0.5 m: {len(map_plan[2]['costs']) - 1} iterations, converged {map_plan[2]['converged']}, "
      f"{map_plan_steps:,} model steps ({map_plan_seconds:.1f} s)")
print(f"   re-plan for 0.75 m: {len(map_plan_long[2]['costs']) - 1} iterations, converged "
      f"{map_plan_long[2]['converged']}, {map_plan_long_steps:,} model steps")
for name, r in map_ilqr_runs.items():
    print(f"   {name:34s} {map_count(r)}, cart at most {r['far'].max():6.2f} m from the centre")
"""))

CELLS.append(md(r"""
**MPPI (Part 9)** has no plan to keep: at every decision it samples 256 force sequences of 50 steps (1 s) around its
current plan, rolls every one through its model, and averages them by cost, with Part 9's settings (noise 4 N,
temperature 1) and the swing-up cost of Parts 9 and 20. It takes a few seconds per episode, so it gets three. A last
line repeats the true-model run with the shorter horizon that Part 20's learning loop plans with, 30 steps (0.6 s),
because the model-based learner below plans that way.
"""))

CELLS.append(code(r"""
def map_mppi(model, horizon=50, seed=1):
    '''Part 9's MPPI in its receding-horizon loop through `model`: one update per decision from the measured state,
    then the plan shifted by one step as the next warm start; zeros at the start.'''
    samples = scaled(256, 32)
    def make():
        rng, plan = np.random.default_rng(seed), np.zeros((horizon, 1))
        def decide(x, t):
            nonlocal plan
            plan = mppi(model, swingup_cost, x, plan, samples, 4.0, 1.0, rng, u_limit=MAP_U_MAX)[0]
            u, plan = plan[0].copy(), np.vstack([plan[1:], plan[-1:]])
            return u
        return decide
    return make


map_m = scaled(3, 1)
print(f"MPPI: four settings, {map_m} episode{'s' if map_m > 1 else ''} each: about 20 s on the build machine's CPU, under load (a laptop may differ)")
map_model, map_true_model = MapCartPole(0.5), MapCartPole(0.75)
map_mppi_runs = {"pole as built": map_run(map_mppi(map_model), map_nominal, map_starts(map_m)),
                 "pole 50% longer, model for 0.5 m": map_run(map_mppi(map_model), map_long, map_starts(map_m)),
                 "pole 50% longer, true model": map_run(map_mppi(map_true_model), map_long, map_starts(map_m)),
                 "pole 50% longer, true model, 0.6 s": map_run(map_mppi(map_true_model, horizon=30), map_long,
                                                                 map_starts(map_m))}
map_mppi_per_decision = map_model.count / (2 * map_m * MAP_STEPS)   # the first two runs used map_model
for name, r in map_mppi_runs.items():
    print(f"   {name:38s} {map_count(r)}, cart at most {r['far'].max():5.2f} m, {r['ms']:4.1f} ms per decision")
print(f"   model steps per decision: {map_mppi_per_decision:,.0f}")
"""))

CELLS.append(md(r"""
A model step and a network call are not the same amount of work, so to put every method's decision in one unit the
next cell counts arithmetic. It runs one model step, Part 5's equations as PPO's environment writes them in torch
inside the library's RK4 step, while torch counts every number that an addition, subtraction, multiplication,
division, power, sine or cosine produces. A network is counted in multiply-adds, one per weight. The model step's
additions and multiplications are counted separately, so a network's multiply-add would be two of them: counting it
as one flatters the networks by up to a factor of two and changes no ranking. MPPI's scoring of each rolled-out
state (the cost) is left out as well.
"""))

CELLS.append(code(r"""
from r101.envs.cartpole import cartpole_dynamics_torch


class MapOps(torch.overrides.TorchFunctionMode):
    '''While active, counts torch's arithmetic: one operation for every number that an add, subtract, multiply,
    divide, power, sine or cosine produces (indexing and stacking are free).'''
    ARITHMETIC = {"add", "sub", "mul", "div", "pow", "sin", "cos"}

    def __init__(self):
        super().__init__()
        self.ops = 0

    def __torch_function__(self, func, types, args=(), kwargs=None):
        # torch calls this for every torch function applied to tensors inside the `with` block, operators included
        out = func(*args, **(kwargs or {}))
        # an operator with the number first (1 - x, 3 / x) arrives as __rsub__ or __rdiv__: strip both to "sub", "div"
        name = getattr(func, "__name__", "").strip("_")
        if name in self.ARITHMETIC or (name[:1] == "r" and name[1:] in self.ARITHMETIC):
            self.ops += out.numel()
        return out


map_params = CartPoleParams(l=0.5)
map_x = torch.tensor([[0.1, 3.0, 0.2, -0.3]], dtype=torch.float64)          # any state and force will do
map_u = torch.tensor([5.0], dtype=torch.float64)
with MapOps() as map_ops:
    map_x_next = rk4_step(lambda x, u: cartpole_dynamics_torch(x, u, map_params.mc, map_params.mp, map_params.l,
                                                                map_params.g), map_x, map_u, MAP_DT)
map_step_ops = map_ops.ops
print(f"one model step: {map_step_ops} arithmetic operations; the same next state as the NumPy model's step:",
      np.allclose(map_x_next.numpy(), MapCartPole(0.5)(map_x.numpy(), map_u.numpy()[:, None])))
print(f"MPPI, one decision: {map_mppi_per_decision:,.0f} model steps x {map_step_ops} = "
      f"{map_mppi_per_decision * map_step_ops:,.0f} operations")
"""))

CELLS.append(md(r"""
**PPO (Part 14)** is loaded from `cartpole_swingup.pt`, trained on the pole as built. Its fix for the long pole is
not a new model but a different training: `cartpole_dr.pt` was trained by Part 15 with the pole length (and the pole
mass, the motor's strength and a delay) drawn at random every episode, so that a pole of 0.75 m is one of the many
it practised on. Both decide from the observation $[p, \cos\theta, \sin\theta, \dot p, \dot\theta]$, with the mean
action.
"""))

CELLS.append(code(r"""
print(f"PPO: two policies, each on both poles, {map_n} episodes each: about 5 to 10 s on the build machine's CPU, under load (a laptop may differ)")
map_ppo = hub.load_ppo("cartpole_swingup.pt")            # (network, normaliser, config, metrics)
map_dr = hub.load_ppo("cartpole_dr.pt")


def map_policy(loaded):
    '''A loaded PPO policy as the controller of one robot: the observation from the state, then the mean action
    in N.'''
    model, norm = loaded[0], loaded[1]
    def make():
        def decide(x, t):
            obs = torch.tensor([[x[0], np.cos(x[1]), np.sin(x[1]), x[2], x[3]]], dtype=torch.float32)
            return MAP_U_MAX * model.act(norm(obs), deterministic=True)[0][0].double().numpy()
        return decide
    return make


map_ppo_runs = {"pole as built": map_run(map_policy(map_ppo), map_nominal, map_starts(map_n)),
                "pole 50% longer": map_run(map_policy(map_ppo), map_long, map_starts(map_n)),
                "randomised policy, as built": map_run(map_policy(map_dr), map_nominal, map_starts(map_n)),
                "randomised policy, 50% longer": map_run(map_policy(map_dr), map_long, map_starts(map_n))}
map_ppo_steps, map_dr_steps = map_ppo[3]["training_steps"][-1], map_dr[3]["training_steps"][-1]
map_actor_mults = sum(m.weight.numel() for m in map_ppo[0].actor if isinstance(m, nn.Linear))
print(f"PPO: {map_ppo_steps:,} simulated steps of training (stored in cartpole_swingup.pt); randomised: "
      f"{map_dr_steps:,}, with pole lengths drawn from {map_dr[2]['ranges']['l']} m")
print(f"   one decision: one call of a {map_ppo[2]['obs_dim']}-{'-'.join(map(str, map_ppo[2]['hidden']))}-1 network, "
      f"{map_actor_mults:,} multiply-adds")
for name, r in map_ppo_runs.items():
    print(f"   {name:32s} {map_count(r)}, cart at most {r['far'].max():5.2f} m, {r['ms']:.2f} ms per decision")
"""))

CELLS.append(md(r"""
**Model-based learning (Part 20)** starts with no model at all. `mbrl_swingup` acts on the real system, learns an
ensemble of five networks from what it saw, plans through it with MPPI (256 samples, a horizon of 30 steps), and
repeats, stopping at the first episode whose last 50 steps are within 0.3 rad of upright (Part 20's criterion, angle
only). Here its episodes are 250 steps long, like everyone else's. The model it ends with is then tested like the
other methods, on a fresh episode under this section's rules.
"""))

CELLS.append(code(r"""
class MapCounted:
    '''A step function F(X, U) that counts the states it steps.'''

    def __init__(self, step):
        self.step, self.count = step, 0

    def __call__(self, X, U):
        self.count += len(np.atleast_2d(X))
        return self.step(X, U)


def map_mbrl(l, seed=0, horizon=30):
    '''Part 20's learning loop on the real cart-pole with pole length l. Returns the learned ensemble, the real steps
    it used and where the cart ended each of its episodes (m).'''
    model, log = mbrl_swingup(MapCartPole(l), scaled(15, 2), steps_per_episode=MAP_STEPS, seed=seed,
                              stop_when_upright=50 if not FAST else None, horizon=horizon)
    return model, log["real_steps"][-1], [round(p, 1) for p in log["final_p"]]


print("model-based learning on the pole as built, then one test episode: about 25 to 30 s on the build machine's CPU, under load (a laptop may differ)")
start = time.perf_counter()
map_learned, map_mbrl_steps, map_mbrl_ends = map_mbrl(0.5)
map_learned_step = MapCounted(model_step_fn(map_learned, "cpu"))
map_mbrl_runs = {"pole as built": map_run(map_mppi(map_learned_step, horizon=30, seed=0), map_nominal, map_starts(1))}
map_imagined = map_learned_step.count / MAP_STEPS
map_ensemble_mults = sum(layer.weight.numel() for layer in map_learned.layers)        # all five members
print(f"   learned from {map_mbrl_steps} real steps; while it learned, its episodes ended with the cart at p = "
      f"{map_mbrl_ends} m")
print(f"   test episode {map_count(map_mbrl_runs['pole as built'])}, cart at most "
      f"{map_mbrl_runs['pole as built']['far'].max():.2f} m ({time.perf_counter() - start:.0f} s in all)")
print(f"   one decision: {map_imagined:,.0f} imagined steps, each through 5 networks: "
      f"{map_imagined * map_ensemble_mults / 1e6:,.0f} million multiply-adds, "
      f"{map_mbrl_runs['pole as built']['ms']:.0f} ms")
"""))

CELLS.append(md(r"""
On the long pole the learner has two options. It can keep its model, learned on the pole as built, and plan with
it (a model is an assumption too); or it can do what it does best and learn again, from scratch, on the robot it now
has. The MPPI cell above already found that even the true model, planned 0.6 s ahead, takes this pole's cart past
the rail, so the second learning run plans with Part 9's horizon of 1 s (a table a few cells below shows both
horizons over five seeds).
"""))

CELLS.append(code(r"""
print("the long pole: the old model, then learning again with a 1 s horizon: about 70 to 80 s on the build machine's CPU, under load (a laptop may differ)")
start = time.perf_counter()
map_mbrl_runs["pole 50% longer, model for 0.5 m"] = map_run(
    map_mppi(MapCounted(model_step_fn(map_learned, "cpu")), horizon=30, seed=0), map_long, map_starts(1))
map_relearned, map_relearn_steps, _ = map_mbrl(0.75, horizon=50)
map_mbrl_runs["pole 50% longer, learned again, 1 s"] = map_run(
    map_mppi(MapCounted(model_step_fn(map_relearned, "cpu")), horizon=50, seed=0), map_long, map_starts(1))
print(f"   learning again used {map_relearn_steps} real steps ({time.perf_counter() - start:.0f} s in all)")
for name, r in map_mbrl_runs.items():
    print(f"   {name:38s} {map_count(r)}, cart at most {r['far'].max():5.2f} m, {r['ms']:3.0f} ms per decision")
"""))

CELLS.append(md(r"""
All of it on one table: what each method needs, what it pays before acting and at every decision, and what it did.
"""))

CELLS.append(code(r"""
map_cost_rows = [  # method, what it needs, paid before acting, operations per decision, ms per decision
    ("LQR (Part 8)", "equations, linearised", f"{map_lqr_steps} model steps", MAP_K.size,        # its 1 x 4 gain
     map_lqr_runs["balance, pole as built"]["ms"]),
    ("iLQR plan + LQR (Part 8)", "equations and derivatives", f"{map_plan_steps:,} model steps",
     map_plan[2]["K"][0].size, map_ilqr_runs["pole as built"]["ms"]),                     # the plan's 1 x 4 gains
    ("MPPI (Part 9)", "a fast model, on board", "nothing", map_mppi_per_decision * map_step_ops,
     map_mppi_runs["pole as built"]["ms"]),
    ("PPO (Part 14)", "a simulator, for training", f"{map_ppo_steps:,} sim. steps", map_actor_mults,
     map_ppo_runs["pole as built"]["ms"]),
    ("model-based (Part 20)", "nothing but the robot", f"{map_mbrl_steps} real steps",
     map_imagined * map_ensemble_mults, map_mbrl_runs["pole as built"]["ms"])]
map_ops_text = lambda n: f"{n:,.0f}" if n < 1e6 else f"{n / 1e6:,.1f} million"
print(f"{'method':26s}{'needs':28s}{'before acting':22s}{'ops per decision':>18s}{'ms':>8s}")
for name, needs, before, ops, ms in map_cost_rows:
    print(f"{name:26s}{needs:28s}{before:22s}{map_ops_text(ops):>18s}{ms:8.2f}")
print("(ops: the arithmetic operations of the gain, the network or the model steps; a network's multiply-add counts\n"
      " as one, the model step's additions and multiplications as one each, which flatters the networks by up to two;\n"
      " the sampling, the weighting and the scoring of the rolled-out states of the two MPPI planners are left out)")

map_fixes = [  # method, as built, long pole as designed, the fix, long pole after the fix
    ("LQR, balance", map_lqr_runs["balance, pole as built"], map_lqr_runs["balance, pole 50% longer"],
     "none needed", None),
    ("iLQR plan + LQR", map_ilqr_runs["pole as built"], map_ilqr_runs["pole 50% longer, plan for 0.5 m"],
     "re-plan, true model", map_ilqr_runs["pole 50% longer, re-planned"]),
    ("MPPI", map_mppi_runs["pole as built"], map_mppi_runs["pole 50% longer, model for 0.5 m"], "true model",
     map_mppi_runs["pole 50% longer, true model"]),
    ("PPO", map_ppo_runs["pole as built"], map_ppo_runs["pole 50% longer"], "randomised training",
     map_ppo_runs["randomised policy, 50% longer"]),
    ("model-based", map_mbrl_runs["pole as built"], map_mbrl_runs["pole 50% longer, model for 0.5 m"],
     "learn again, 1 s", map_mbrl_runs["pole 50% longer, learned again, 1 s"])]
short = lambda r: f"{r['held'].sum()}/{len(r['held'])} ({r['angle'].sum()}/{len(r['held'])})"
print(f"\nheld of episodes (angle held of episodes, ignoring the rail)")
print(f"{'method':18s}{'pole as built':>15s}{'pole 50% longer':>18s}   {'the fix':26s}{'after it':>14s}")
for name, built, longer, fix, after in map_fixes:
    print(f"{name:18s}{short(built):>15s}{short(longer):>18s}   {fix:26s}{short(after) if after else '':>14s}")
control = map_mppi_runs["pole 50% longer, true model, 0.6 s"]
print(f"{'':18s}{'':15s}{'':18s}   {'(MPPI, true model, 0.6 s)':26s}{short(control):>14s}")
"""))

CELLS.append(code(r"""
fig, axes = plt.subplots(2, 2, figsize=(11, 5.6), sharex=True, sharey="row")
shown = [("iLQR plan + LQR", map_ilqr_runs, ["pole as built", "pole 50% longer, plan for 0.5 m"], PALETTE[0]),
         ("MPPI", map_mppi_runs, ["pole as built", "pole 50% longer, model for 0.5 m"], PALETTE[2]),
         ("PPO", map_ppo_runs, ["pole as built", "pole 50% longer"], PALETTE[1]),
         ("model-based", map_mbrl_runs, ["pole as built", "pole 50% longer, model for 0.5 m"], PALETTE[6])]
t = MAP_DT * np.arange(MAP_STEPS + 1)
for col, title in enumerate(["the pole as built", "the pole 50% longer, each method as designed for 0.5 m"]):
    for name, runs, keys, colour in shown:
        X = runs[keys[col]]["X"][0]                                       # the first episode
        axes[0, col].plot(t, np.rad2deg(np.abs(wrap_angle(X[:, 1]))), color=colour, lw=1.4, label=name)
        axes[1, col].plot(t, X[:, 0], color=colour, lw=1.4)
    axes[0, col].axhline(np.rad2deg(0.2), color=MUTED, lw=1, ls=":", label="0.2 rad: held" if col == 0 else None)
    for side in (-MAP_RAIL, MAP_RAIL):
        axes[1, col].axhline(side, color=PALETTE[7], lw=1, ls="--")
    axes[1, col].set_ylim(-6, 6)
    finish(axes[0, col], title, None, "degrees from upright" if col == 0 else None, legend=False)
    finish(axes[1, col], None, "time (s)", "cart position p (m)" if col == 0 else None, legend=False)
axes[0, 0].legend(loc="upper right", fontsize=8)
axes[1, 1].text(0.1, MAP_RAIL + 0.3, "PPO's rail, ±2.4 m (red dashes)", color=PALETTE[7], fontsize=8)
plt.tight_layout(); plt.show()
"""))

CELLS.append(md(r"""
**What to notice**

* **Where the cost is paid.** Read the first table's "before acting" and "ops per decision" columns as a trade. LQR
  and the iLQR plan pay once, in model steps, and then decide with four multiply-adds. MPPI pays nothing in advance
  and thousands of model steps at every decision, over a million operations. PPO paid over a million and a half
  simulated steps before its first useful decision, then one small network call, a few thousand multiply-adds. The
  model-based learner used a few hundred *real* steps, the only method that never needed equations or a simulator,
  and pays with the most computation per decision, hundreds of times MPPI's: it imagines fewer steps than MPPI
  simulates, but each goes through five networks instead of one RK4 step of the equations. Here its decisions take
  longer than the 20 ms between two of them (the last column), so on a robot it would fall behind unless its
  computer were faster.
* **As built, every method does its job** (the "pole as built" column): the derived methods because their model is
  exact, the learned ones because they were trained or fitted on this very system.
* **The long pole sorts them.** LQR's balance does not notice: a longer pole falls more slowly, and the old gains
  still catch it. The iLQR plan fails in every episode: it is a fixed list of forces, its gains only correct small
  deviations around a trajectory that this pole cannot follow, and the cart ends up chasing the pole down the track
  (almost a hundred metres, in the printed iLQR lines). PPO fails too, differently: its cart stays near the middle
  but the pole is never held (Part 15's cliff in pole length; 0.75 m is past it). The two methods that re-plan from
  the measured state at every step, MPPI and the model-based learner, keep the pole up with the wrong model (every
  "angle" count is full) but drive the cart past the rail: each new plan corrects the angle, and the cost they plan
  with cares little about where the cart goes.
* **Every fix has a price, and a different one.** The derived methods need the new pole *measured* (system
  identification, Part 15); re-planning then costs one more plan's worth of model steps (here 6,600, because this
  plan converged in fewer iterations than the first: the printed iLQR lines) and no data. MPPI only needs the true
  model swapped in. PPO's fix needs no measurement at all, but it was paid for in advance: more than twice the
  training steps, over a whole family of poles. The model-based learner measures by acting, learning again from a few
  hundred real steps; but first it needed a longer horizon. MPPI with the *true* model, planning 0.6 s ahead as Part
  20's learner does, also takes the cart past the rail (the last line of the second table): the longer pole swings
  more slowly and needs a longer look ahead. A method carries assumptions beyond its model.
* In the figure, the right-hand column shows the three kinds of failure: the iLQR plan's cart leaving the plot, PPO's
  pole falling again and again with its cart in the middle, and the two planners' poles held while their carts dip
  past the dashed rail.
* One episode, or three, is little evidence (22.4 says how little). The next cell shows the model-based learner
  over five seeds.
"""))

CELLS.append(code(r"""
def map_mbrl_trial(seed):
    '''One seed of the model-based learner, as in the cells above: (real steps, held, angle held, farthest |p|) on the
    pole as built; then on the long pole (held, angle, farthest) with the old model; then learning again with a 0.6 s
    and with a 1 s horizon: (real steps, held, angle, farthest) each.'''
    out, start = [], map_starts(1)
    model, steps, _ = map_mbrl(0.5, seed)
    r = map_run(map_mppi(model_step_fn(model, "cpu"), horizon=30, seed=seed), map_nominal, start)
    out.append((steps, bool(r["held"][0]), bool(r["angle"][0]), round(float(r["far"][0]), 2)))
    r = map_run(map_mppi(model_step_fn(model, "cpu"), horizon=30, seed=seed), map_long, start)
    out.append((bool(r["held"][0]), bool(r["angle"][0]), round(float(r["far"][0]), 2)))
    for horizon in (30, 50):
        model, steps, _ = map_mbrl(0.75, seed, horizon=horizon)
        r = map_run(map_mppi(model_step_fn(model, "cpu"), horizon=horizon, seed=seed), map_long, start)
        out.append((steps, bool(r["held"][0]), bool(r["angle"][0]), round(float(r["far"][0]), 2)))
    return out


MAP_MBRL_MEASURED = {  # seed: the output of map_mbrl_trial(seed), measured with this code when this Part was written
    0: [(500, True, True, 1.74), (False, True, 3.68), (500, False, True, 11.52), (750, True, True, 1.98)],
    1: [(750, True, True, 1.44), (False, True, 4.87), (750, False, True, 3.34), (750, True, True, 2.01)],
    2: [(750, True, True, 1.51), (False, True, 5.6), (750, False, True, 5.74), (750, True, True, 2.08)],
    3: [(750, True, True, 1.53), (False, True, 5.19), (750, False, True, 5.24), (750, True, True, 2.01)],
    4: [(750, False, True, 4.0), (False, True, 8.33), (750, False, True, 3.85), (750, True, True, 1.99)]}
map_stored = "(stored; fast mode does not recompute them)" if TRAIN else "(stored; TRAIN = True recomputes them)"
if TRAIN and not FAST:
    print("five seeds of model-based learning, four runs each: about 15 minutes on the build machine's CPU, under load (a laptop may differ)")
    MAP_MBRL_MEASURED, map_stored = {seed: map_mbrl_trial(seed) for seed in range(5)}, "(recomputed just now)"
yes = lambda b: "yes" if b else "no"
cols = lambda steps, held, angle, far: ((f"{steps:>6}" if steps != "" else "")
                                        + f"{yes(held):>5s}{yes(angle):>6s}{far:7.2f} m")
print(f"model-based learning, five seeds {map_stored}")
print(f"{'':5s}{'pole as built':>27s}{'long pole, old model':>27s}{'learn again, 0.6 s':>29s}{'learn again, 1 s':>29s}")
print(f"{'seed':5s}" + f"{'steps held angle   cart':>27s}" + f"{'held angle   cart':>27s}"
      + 2 * f"{'steps held angle   cart':>29s}")
for seed, (built, old, again, again_1s) in MAP_MBRL_MEASURED.items():
    print(f"{seed:<5d}{cols(*built):>27s}{cols('', *old):>27s}{cols(*again):>29s}{cols(*again_1s):>29s}")
if not FAST:
    live = [(map_mbrl_steps, round(float(map_mbrl_runs["pole as built"]["far"][0]), 2)),
            (map_relearn_steps, round(float(map_mbrl_runs["pole 50% longer, learned again, 1 s"]["far"][0]), 2))]
    print("seed 0, stored against this notebook's live runs (real steps, farthest |p|): as built",
          (MAP_MBRL_MEASURED[0][0][0], MAP_MBRL_MEASURED[0][0][3]), live[0], "| learned again, 1 s",
          (MAP_MBRL_MEASURED[0][3][0], MAP_MBRL_MEASURED[0][3][3]), live[1])
torch.set_num_threads(MAP_THREADS)                       # the last cell of this Part that runs a network: as before
"""))

CELLS.append(md(r"""
**What to notice.** The single live run was not luck, and neither were its failures. As built, the learned model
held the pole on the rail in four seeds of five; in the fifth the angle was held and the cart crossed the rail. With
the old model on the long pole the angle was held and the cart crossed the rail in every seed, and learning again
with the 0.6 s horizon did not change that. Learning again with a 1 s horizon held the long pole on the rail in every
seed, after a few hundred real steps (the last column), though with the cart close to the rail's end. Seed 0 is this
notebook's live run, and the last printed line checks that it reproduces exactly.
"""))

CELLS += quiz_cells("22.2",
    "Three controllers were built for a robot arm that carries a 1 kg tool: a trajectory optimised offline and played "
    "with its time-varying feedback gains, an MPC that re-plans every 20 ms with the 1 kg model, and a policy trained "
    "in simulation with the 1 kg tool only. The tool is swapped for a 1.5 kg one and nothing is changed. Which is "
    "most likely to degrade gracefully instead of failing outright?",
    ["The MPC: it starts every plan from the measured state, so the model's error is corrected 50 times a second",
     "The optimised trajectory: its feedback gains correct any deviation from the plan, all along its length",
     "The trained policy: it learned from millions of trials, so it has seen states far from any one plan",
     "All three equally: each one measures the state and corrects itself, so a heavier tool affects all of them alike"], "A",
    "Re-planning from the measured state at every step is feedback on the whole task, with a wrong model: each plan "
    "is off, but only its first command is used before the next measurement. Degrading is not succeeding, though: an "
    "MPC keeps what its cost weighs most and drifts in what it weighs little. In 22.2 MPPI with the 0.5 m model kept "
    "the 0.75 m pole up but let the cart cross the rail, which 22.2's rule counts as a failure. The optimised "
    "trajectory's gains are a local linear correction around one planned path; an error that pushes the arm out of "
    "that tube is not corrected, and in 22.2 the plan for 0.5 m failed in every episode. The policy saw millions of "
    "states, but all of them with the 1 kg tool: its experience covers one physics, and in 22.2 the policy trained on "
    "one pole length failed on the other. All three use feedback, but of very different reach.")

# ------------------------------------------------------------------------------------------------------ 22.3
CELLS.append(md(r"""
## 22.3 When to derive and when to learn

The cart-pole table and the twenty Parts before it support a short guide. Each row is a situation, the method the
course would reach for first, and the reason, with the place where the course measured it.

| Situation | Reach for | Because |
|---|---|---|
| You can write the equations, the motion is smooth, and one state must be held (balance, hover) | **LQR** | One Riccati solve, optimal on the model, with a region of attraction you can compute (Part 8); in 22.2 it shrugged off a pole 50% longer |
| The same, but a whole motion is needed and computation on board is scarce | **Trajectory optimisation** (iLQR) with its feedback gains | Planned once, a few multiplications per decision (22.2); as good as the model and no better: the long pole broke it |
| A model you can simulate fast, a cost you can write (even a non-differentiable one), disturbances, and computation on board | **MPC**, sampling-based (MPPI) or gradient-based | Re-plans from the measured state at every step, so model errors are corrected as they appear (Part 9; 22.2's angle counts) |
| Obstacles in configuration space | A **sampling planner** (PRM, RRT) and a tracking controller | Grids die with the number of joints; random samples do not (Parts 1, 10) |
| A fast simulator of a contact-rich task (legs, feet, fingers), decisions needed within milliseconds | **Reinforcement learning in simulation**, with randomisation | Needs samples, not derivatives, so contact is no obstacle; pays up front and then decides in one network call (Parts 14, 15, 21; 22.2) |
| Demonstrations of a task that is hard to write as a cost (manipulation, many objects, instructions) | **Imitation**: cloning with DAgger, chunks, diffusion or flow; a vision-language-action model for many tasks | The demonstrations are the specification; no reward and no simulator needed (Parts 16 to 19) |
| No model and no equations to identify one from (a soft or unknown mechanism), no demonstrations, and real interactions are expensive | **Model-based learning** | Hundreds of real steps instead of millions, paid for in computation per decision (Part 20; 22.2) |
| You must promise something (stay in a region, respect a limit) | A **model you trust** and a derived controller with its certificate; no model yet: **identify one first** | The certificates of the course (a region of attraction, Part 8) all came from a model; no learned component came with one (Parts 15, 16, 20) |

Real systems combine the rows: a learned policy on top of a fast PD loop (22.1), a learned residual that corrects a
derived model (Part 20's "On a real robot"), a policy trained in simulation and made robust by randomising what was
never measured (Part 15). The shortest summary of the table is the one this Part's video ends with: derive where you
can write the model, learn where you cannot.
"""))

CELLS += exercise_cells("22.1",
    r"""
### Exercise 22.1 · The guide as a function

Write `pick_method(has_model, has_demos, needs_guarantee, contact_rich)`, four yes-or-no answers about a project:

* `has_model`: you have equations (or a simulator built from them) accurate enough to predict the robot's motion
  (where nothing must be promised, False means that nobody can write the equations either: a mechanism you can write
  equations for is identified first, Part 15, and then has a model);
* `has_demos`: you have demonstrations of the task, from a person or a scripted expert;
* `needs_guarantee`: you must promise a property in advance (stay in a region, never pass a limit);
* `contact_rich`: the task is made of making and breaking contact (feet, fingers, objects pushed and grasped).

Return the method the guide above reaches for first, as one of the five strings in `MAP_METHODS` (next cell). When
more than one row of the guide seems to apply, the reasons in its last column decide which comes first. Among them: a
simulator is a model too; demonstrations specify a task more cheaply than a reward does; a guarantee can only come
from a model; and a model you trust, of smooth dynamics, needs no data at all.
""",
    r"""
MAP_METHODS = ("optimal control", "identify a model, then optimal control", "imitation learning",
               "RL in simulation", "model-based RL")

def pick_method(has_model, has_demos, needs_guarantee, contact_rich):
    # YOUR CODE HERE: return one of MAP_METHODS
    raise NotImplementedError
""",
    r"""
def _tests(fn):
    methods = ("optimal control", "identify a model, then optimal control", "imitation learning",
               "RL in simulation", "model-based RL")
    cases = [  # (has_model, has_demos, needs_guarantee, contact_rich), what the guide reaches for, the situation
        ((True, False, True, False), "optimal control",
         "a balancing robot with derived equations that must provably stay upright"),
        ((False, True, True, False), "identify a model, then optimal control",
         "a crane with no model but logs of an operator, which must provably never swing its load past a limit"),
        ((True, False, False, False), "optimal control", "a cart-pole swing-up with Part 5's equations"),
        ((False, True, False, True), "imitation learning",
         "pick-and-place with teleoperated demonstrations and no simulator"),
        ((True, False, False, True), "RL in simulation", "a walking robot with a simulator and no demonstrations"),
        ((False, False, False, False), "model-based RL",
         "a soft gripper's silicone finger, driven by air pressure, that must curl to commanded angles in free air: "
         "nobody can write the equations of its deformation, and there are no demonstrations")]
    for args, want, situation in cases:
        got = fn(*args)
        assert got is not None, "return one of the strings in MAP_METHODS"
        assert got in methods, f"return one of the strings in MAP_METHODS exactly, got {got!r}"
        name = (f"{situation} (has_model={args[0]}, has_demos={args[1]}, needs_guarantee={args[2]}, "
                f"contact_rich={args[3]})")
        if got == want:
            continue
        if args == (False, True, True, False) and got == "imitation learning":
            raise AssertionError(f"{name}: demonstrations show what an expert did, not what the policy will do in "
                                 "states the expert never visited (Part 16): no guarantee comes from them. Identify a "
                                 "model first (Part 15), then derive a controller with its certificate")
        if args == (False, True, True, False) and got == "model-based RL":
            raise AssertionError(f"{name}: a learned model comes with no certificate, and its disagreement cannot "
                                 "even see a changed world (Part 20). Identify a physical model first (Part 15), "
                                 "then derive")
        if args == (False, True, True, False) and got == "optimal control":
            raise AssertionError(f"{name}: there is no model to optimise against yet: identify one first")
        if args[0] and want == "optimal control" and got == "identify a model, then optimal control":
            raise AssertionError(f"{name}: you already have a model you trust: derive with it, there is nothing left "
                                 "to identify")
        if args[2] and args[0] and got != "optimal control":
            raise AssertionError(f"{name}: a guarantee comes from a model you trust and a derived controller (Part 8's "
                                 "region of attraction); none of the learned components of the course came with one")
        if args == (True, False, False, False) and got in ("RL in simulation", "model-based RL"):
            raise AssertionError(f"{name}: with smooth dynamics and equations you trust, deriving needs no data: in "
                                 "22.2 iLQR and MPPI held the pole with no interactions, PPO after 1.5 million")
        if args == (True, False, False, True) and got == "optimal control":
            raise AssertionError(f"{name}: contact makes the dynamics non-smooth and their derivatives uninformative "
                                 "(Part 8, On a real robot), and a sampling planner would have to simulate the "
                                 "contacts thousands of times at every decision. RL pays for its samples in advance, "
                                 "in the simulator, and then decides with one network call: Parts 14 and 21 learned "
                                 "walking that way")
        if args == (True, False, False, True) and got == "identify a model, then optimal control":
            raise AssertionError(f"{name}: the simulator already is a model; what stands in the way of deriving is "
                                 "the contact, not a missing model. Learn in the simulator (Parts 14 and 21)")
        if args == (False, False, False, False) and got == "identify a model, then optimal control":
            raise AssertionError(f"{name}: identification fits the parameters of equations you can write (Part 15); "
                                 "here there are none to write, so learn the model from data (Part 20)")
        if args == (False, False, False, False) and got == "RL in simulation":
            raise AssertionError(f"{name}: with no model there is no simulator, so RL's million-odd steps would all be "
                                 "real ones. Learn a model from a few hundred real steps instead (Part 20)")
        if args == (False, False, False, False) and got == "optimal control":
            raise AssertionError(f"{name}: there is no model to optimise against, and no equations to write one "
                                 "from: learn it from data (Part 20)")
        if args == (True, False, False, True) and got == "model-based RL":
            raise AssertionError(f"{name}: the simulator already is a model, and a fast one: learning another model "
                                 "from real steps would throw it away. Learn the policy in the simulator (Parts 14 "
                                 "and 21)")
        if args == (True, False, False, True) and got == "imitation learning":
            raise AssertionError(f"{name}: there are no demonstrations to imitate; the simulator can supply the "
                                 "experience instead (Parts 14 and 21)")
        if args == (False, False, False, False) and got == "imitation learning":
            raise AssertionError(f"{name}: there are no demonstrations to imitate")
        if args == (False, True, False, True) and got in ("RL in simulation", "model-based RL"):
            raise AssertionError(f"{name}: the demonstrations already specify the task, with no reward to write and no "
                                 "simulator to build: imitate them (Parts 16 to 19)")
        if args == (False, True, False, True) and got in ("optimal control", "identify a model, then optimal control"):
            raise AssertionError(f"{name}: contact is where derived models are weakest (Part 8, On a real robot), and "
                                 "the demonstrations already specify the task: imitate them (Parts 16 to 19)")
        raise AssertionError(f"{name}: the guide reaches for {want!r}, got {got!r}")
""",
    r"""
MAP_METHODS = ("optimal control", "identify a model, then optimal control", "imitation learning",
               "RL in simulation", "model-based RL")

def pick_method(has_model, has_demos, needs_guarantee, contact_rich):
    if needs_guarantee:                          # a certificate needs a model you trust, so get one first
        return "optimal control" if has_model else "identify a model, then optimal control"
    if has_model and not contact_rich:           # smooth and known: derive, no data needed
        return "optimal control"
    if has_demos:                                # demonstrations specify the task without a reward or a simulator
        return "imitation learning"
    if has_model:                                # contact-rich, but a simulator exists: learn inside it
        return "RL in simulation"
    return "model-based RL"                      # nothing but the robot: learn a model from few real steps
""", "pick_method")

# ------------------------------------------------------------------------------------------------------ 22.4
CELLS.append(md(r"""
## 22.4 What is still unsolved

The learned methods of the course worked on a cart-pole, a planar walker and a tabletop with three cubes. Six
problems stand between those and a robot that does chores in a stranger's kitchen, and the course touched each of
them. The
next cell prints three pieces of the course's own evidence, read from the shipped files, and one piece of
arithmetic.
"""))

CELLS.append(code(r"""
map_curve = hub.load_checkpoint("pick_bc_curve.pt")["metrics"]
print(f"cloning pick-and-place (Part 16), mean success over {len(map_curve['seeds'])} training seeds, by number of "
      "demonstrations:", ", ".join(f"{n}: {s:.2f}" for n, s in zip(map_curve["sizes"], map_curve["mean_success"])))
map_device = {"cuda": "GPU", "cpu": "CPU"}
for head in ("flow", "tokens"):
    m = hub.load_checkpoint(f"tinyvla_{head}.pt")["metrics"]
    trained = list(m["attention_on_image"]["share"])              # the file measured attention on the training tasks
    unseen = [task for task in m["per_task"] if task not in trained]
    cpu = m["cpu_reevaluation"]["final_seeds"]                      # the same weights evaluated again on the CPU
    n_seen, n_unseen = m["episodes_per_task"] * len(trained), m["episodes_per_task"] * len(unseen)
    print(f"TinyVLA, {head} head (Part 19): {m['demonstrations']:,} demonstrations of the {len(trained)} training "
          f"tasks;\n   on the build machine's {map_device[m['evaluation_device']['device']]} it succeeded in "
          f"{round(m['success'] * n_seen)} of {n_seen} episodes on them and {round(m['held_out_success'] * n_unseen)} "
          f"of {n_unseen} on the {len(unseen)} combinations it never saw; on its CPU, {round(cpu['success'] * n_seen)} "
          f"of {n_seen} and {round(cpu['held_out_success'] * n_unseen)} of {n_unseen}")
print(f"model-based learning (22.2): while it learned, its cart ended episodes at p = {map_mbrl_ends} m")
print()
for n in (3, 20, 100, 1000):                              # n successes in n trials happen with probability p ** n
    print(f"{n:5d} successes in {n:4d} trials: what a policy with a true success rate of {0.05 ** (1 / n):.3f} "
          "produces one time in twenty")
"""))

CELLS.append(md(r"""
**Data at scale.** Cloning one pick-and-place policy went from almost nothing with ten or twenty demonstrations to
most layouts with three hundred (the first printed line), and the small vision-language-action model, with 2,400
demonstrations of four tasks, solved those tasks and rarely the two combinations it never saw (the next two lines).
Large models close part of that gap by pretraining on images and text from the web, which give the words meaning
before any robot data arrives (Part 19). But robot data, motions with the forces and the camera views that go with
them, is still collected one teleoperated episode at a time, on one kind of robot. How to get it cheaply (simulation,
videos of people, low-cost teleoperation) and how to use one robot's data on another are open.

**Dexterous and tactile manipulation.** The course's hand was a parallel gripper closing on cubes, its contacts
simulated with simple friction; force appeared only as a hand pressing on a table (Part 7). Human hands use
many fingers and touch, and feel a slip before the eye could see it. Contact is also where the tools of the course
were weakest: it makes the dynamics non-smooth and their derivatives uninformative (Part 8), and it is hard to
simulate faithfully, which widens the reality gap of Part 15. Hands with many fingers, tactile sensors that are
robust and cheap, and simulators that predict contact well enough to train in are all research.

**Long horizons.** Every task here lasted seconds. Errors compound with time, in a cloned policy (Part 16) as in an
imagined rollout (Part 20), and action chunks (Part 17) only shorten the stretch over which they compound. Tidying a
room is hundreds of such tasks in a row, where an early mistake must be noticed and repaired, and where the plan is
made of words ("clear the table, then wipe it") as much as of motions. Joining a slow model that reasons about the
task with fast controllers (Part 21's two rates) is an open design problem.

**Reliability beyond the demonstrations.** A cloned policy fails in states the expert never visited (Part 16), a
trained policy falls off a cliff a little outside its training range (Part 15, and PPO on the long pole in 22.2),
and an ensemble's disagreement cannot see that the world has changed (Part 20). A robot in a home meets something
new every day. Learned systems that degrade gracefully, and that notice when they are out of their depth, are open.

**Evaluation.** The last printed lines are the arithmetic of trials. Twenty successes in twenty trials are what a
policy that fails one time in seven produces one time in twenty; 22.2's "3 of 3" says even less. Telling a policy
that fails once in a hundred from one that fails once in a thousand takes thousands of trials, and on a real robot
each one needs a scene laid out again by hand. This is why the course reported spreads over seeds (Parts 14, 18 and
21 and 22.2 show how much one seed can mislead). Benchmarks for real robots that are cheap and reproducible do not
exist yet, and benchmarks in simulation inherit the reality gap.

**Safety.** The derived controllers came with statements about where they work (Part 8's region of attraction); none
of the learned ones did. The model-based learner drove the cart metres from the centre while it learned (the printed
line above); on a real robot the end of the rail is a crash, and in a home it is a person. Certificates for learned
controllers, exploration that is safe by construction, and systems that stop when they are unsure (Part 1's watchdog
is the simplest version) are open problems, and the reason why the robots that work beside people today are mostly
slow, padded or fenced off.
"""))

# ------------------------------------------------------------------------------------------------------ 22.5
CELLS.append(md(r"""
## 22.5 Where to go next

### A first real robot

Two kinds of kit teach the two halves of the course. (No prices: they change faster than this notebook.)

* **A low-cost arm kit with a leader arm**, such as the open-source SO-101, designed by TheRobotStudio with Hugging
  Face: two small arms of six servo motors each, with 3D-printed parts. You move the leader by hand and the follower
  copies it. That is teleoperation, and it records demonstrations: with the LeRobot library (below) you can record a
  dataset, train ACT or a diffusion policy on it and run it, which is Parts 16 to 18 on real hardware. What it
  teaches that simulation did not: calibration (the same reading must mean the same angle on both arms), backlash and
  servo dead bands, a camera's lighting and latency, and how many demonstrations a real task takes.
* **A quadruped development kit**: a small open-source one such as the Stanford Pupper (twelve actuated joints,
  2.1 kg, designed for education and as a benchmark platform), or the developer version of a commercial quadruped such
  as Unitree's Go2 EDU, whose software kit gives your own code its twelve joint motors. What it teaches: Parts 14 and
  15 for real (a walking policy trained in simulation, randomised, deployed), PD control at every joint (Part 6),
  and state estimation for a body that has an inertial sensor and no sensor of where it is (Part 11).

### The frameworks each Part grows into

The course built every mechanism by hand so that none of these would be a black box. Each is checked against its
own page (November 2026):

| Framework | What it is | Grows out of |
|---|---|---|
| **Pinocchio** | C++ library with Python bindings: rigid-body kinematics and dynamics algorithms and their analytical derivatives | Parts 3 to 5, 7, 8 |
| **Drake** | "Model-based design and verification for robotics" (C++ and Python): multibody simulation with contact and friction, mathematical programming for planning and control | Parts 5, 8, 9 |
| **MoveIt** with **OMPL** | MoveIt: motion planning, manipulation and kinematics framework for ROS 2 (inverse kinematics, collision checking, grasping); OMPL: the library of sampling-based planners (PRM, RRT and many more) that is its default planner | Parts 4, 10 |
| **GTSAM** | C++ library for sensor fusion with factor graphs: estimation and SLAM as least squares over a graph | Parts 11, 12 |
| **Isaac Lab** | NVIDIA's framework for robot learning (reinforcement learning, learning from demonstrations) with GPU-accelerated physics, built on Isaac Sim | Parts 14, 15 |
| **MuJoCo Playground** | Open-source robot learning environments on MJX (MuJoCo on the GPU): quadrupeds, humanoids, dexterous hands and arms, for reinforcement learning and sim-to-real transfer (Zakka et al., 2025) | Parts 14, 15, 21 |
| **LeRobot** | Hugging Face's PyTorch library of models, datasets and tools for real robots: ACT, diffusion policies, π0 and SmolVLA, and support for low-cost hardware such as the SO-101 | Parts 16 to 19 |
| **ROS 2** | The Robot Operating System, redesigned for production robots (Macenski et al., 2022): the boxes of the loop run as separate processes that exchange messages | Part 1's loop, and every Part |

None of them is needed to understand robotics, and all of them are needed to build a robot without writing every
line yourself.
"""))

# ------------------------------------------------------------------------------------------------------ 22.6
CELLS.append(md(r"""
## 22.6 Reading list

One or two places to go deeper for each Part, written in November 2026. Every entry was checked by web lookup (title,
first author and year) against its arXiv listing or its publisher's record, and a book against its publisher's
listing. Entries that could not be confirmed were left out.

| Part | Title | Authors, year | Where |
|---|---|---|---|
| 1 to 4, 7 | Modern Robotics: Mechanics, Planning, and Control | Lynch and Park, 2017 | Cambridge University Press (a free preprint is on the authors' page) |
| 2 | A micro Lie theory for state estimation in robotics | Solà et al., 2018 | arXiv:1812.01537 |
| 5 | Rigid Body Dynamics Algorithms | Featherstone, 2008 | Springer |
| 5 | MuJoCo: A physics engine for model-based control | Todorov, Erez and Tassa, 2012 | IROS 2012 |
| 6 | Feedback Systems: An Introduction for Scientists and Engineers | Åström and Murray, 2008 | Princeton University Press (an electronic edition is on the authors' page) |
| 7 | A unified approach for motion and force control of robot manipulators: The operational space formulation | Khatib, 1987 | IEEE Journal of Robotics and Automation |
| 7 | Impedance Control: An Approach to Manipulation (Parts I to III) | Hogan, 1985 | Journal of Dynamic Systems, Measurement, and Control |
| 8 | Iterative linear quadratic regulator design for nonlinear biological movement systems | Li and Todorov, 2004 | ICINCO 2004 |
| 9 | Aggressive driving with model predictive path integral control | Williams et al., 2016 | ICRA 2016 |
| 10 | A Formal Basis for the Heuristic Determination of Minimum Cost Paths (A*) | Hart, Nilsson and Raphael, 1968 | IEEE Transactions on Systems Science and Cybernetics |
| 10 | Probabilistic roadmaps for path planning in high-dimensional configuration spaces | Kavraki et al., 1996 | IEEE Transactions on Robotics and Automation |
| 10 | Rapidly-exploring random trees: A new tool for path planning | LaValle, 1998 | Technical report 98-11, Iowa State University |
| 10 | Sampling-based Algorithms for Optimal Motion Planning (RRT*) | Karaman and Frazzoli, 2011 | International Journal of Robotics Research; arXiv:1105.1186 |
| 11 | A New Approach to Linear Filtering and Prediction Problems | Kalman, 1960 | Journal of Basic Engineering |
| 11 | Probabilistic Robotics | Thrun, Burgard and Fox, 2005 | MIT Press |
| 12 | A Tutorial on Graph-Based SLAM | Grisetti et al., 2010 | IEEE Intelligent Transportation Systems Magazine |
| 12 | Past, Present, and Future of Simultaneous Localization And Mapping: Towards the Robust-Perception Age | Cadena et al., 2016 | IEEE Transactions on Robotics; arXiv:1606.05830 |
| 13 | Multiple View Geometry in Computer Vision (second edition) | Hartley and Zisserman, 2004 | Cambridge University Press |
| 13 | Random sample consensus: a paradigm for model fitting with applications to image analysis and automated cartography | Fischler and Bolles, 1981 | Communications of the ACM |
| 14 | Proximal Policy Optimization Algorithms | Schulman et al., 2017 | arXiv:1707.06347 |
| 14 | Learning to Walk in Minutes Using Massively Parallel Deep Reinforcement Learning | Rudin et al., 2021 | CoRL 2021; arXiv:2109.11978 |
| 15 | Domain Randomization for Transferring Deep Neural Networks from Simulation to the Real World | Tobin et al., 2017 | IROS 2017; arXiv:1703.06907 |
| 15 | RMA: Rapid Motor Adaptation for Legged Robots | Kumar et al., 2021 | RSS 2021; arXiv:2107.04034 |
| 16 | A Reduction of Imitation Learning and Structured Prediction to No-Regret Online Learning (DAgger) | Ross, Gordon and Bagnell, 2011 | AISTATS 2011; arXiv:1011.0686 |
| 17 | Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware (ACT) | Zhao et al., 2023 | arXiv:2304.13705 |
| 18 | Denoising Diffusion Probabilistic Models | Ho, Jain and Abbeel, 2020 | arXiv:2006.11239 |
| 18 | Flow Matching for Generative Modeling | Lipman et al., 2022 | arXiv:2210.02747 |
| 18 | Diffusion Policy: Visuomotor Policy Learning via Action Diffusion | Chi et al., 2023 | RSS 2023; arXiv:2303.04137 |
| 19 | RT-2: Vision-Language-Action Models Transfer Web Knowledge to Robotic Control | Brohan et al., 2023 | arXiv:2307.15818 |
| 19 | OpenVLA: An Open-Source Vision-Language-Action Model | Kim et al., 2024 | arXiv:2406.09246 |
| 19 | π0: A Vision-Language-Action Flow Model for General Robot Control | Black et al., 2024 | RSS 2025; arXiv:2410.24164 |
| 20 | World Models | Ha and Schmidhuber, 2018 | arXiv:1803.10122 |
| 20 | Deep Reinforcement Learning in a Handful of Trials using Probabilistic Dynamics Models (PETS) | Chua et al., 2018 | NeurIPS 2018; arXiv:1805.12114 |
| 20 | Mastering Diverse Domains through World Models (DreamerV3) | Hafner et al., 2023 | arXiv:2301.04104 |
| 21 | Biped walking pattern generation by using preview control of zero-moment point | Kajita et al., 2003 | ICRA 2003 |
| 21 | DeepMimic: Example-Guided Deep Reinforcement Learning of Physics-Based Character Skills | Peng et al., 2018 | arXiv:1804.02717 |
| 22 | A Tour of Reinforcement Learning: The View from Continuous Control | Recht, 2018 | arXiv:1806.09460 |
| 22 | Robot Operating System 2: Design, Architecture, and Uses In The Wild | Macenski et al., 2022 | Science Robotics |
| 22 | MuJoCo Playground | Zakka et al., 2025 | arXiv:2502.08844 |

Recht's tour is the closest thing to this Part in one paper: a machine-learning reader's view of where learning
helps control and where the classical tools already win. The landscape tables of Parts 19, 20 and 21 list the
current systems of their fields, with dates.

## 22.7 The final quiz

Twelve questions, two or three from each notebook, each on an idea that the Parts built and used again. None asks for
a number. Then `score()` counts every quiz of this notebook that you have solved in this session.
"""))

CELLS += quiz_cells("22.3",
    "A camera bolted to a robot's wrist sees a cup and reports its position in the camera's own frame. To send the "
    "hand there, the position is needed in the robot's base frame. What else must be known?",
    ["The camera's pose in the base frame: the wrist's pose from forward kinematics, chained with the camera's mounting",
     "Nothing else: a position is the same three numbers in every frame; only orientations change between frames",
     "The camera's intrinsic matrix K, which converts the cup's position from the camera's frame into the base frame",
     "The cup's own orientation: without it only the translation between the two frames can be found, not their rotation"], "A",
    "Coordinates belong to a frame. p_base = T_base_wrist T_wrist_cam p_cam: the first transform is Part 3's forward "
    "kinematics at the current joint angles, the second a fixed calibration (Part 13's extrinsics), chained as Part "
    "2 taught. A position does change between frames: the rotation and the translation both act on it. K maps camera "
    "coordinates to pixels and plays no part between two 3-D frames. And the rotation between the frames is the "
    "robot's business, known from its joints and its calibration; the cup's own orientation does not enter.")

CELLS += quiz_cells("22.4",
    "Why do motion planners for a robot arm search in configuration space, where the arm is a point, rather than "
    "among the obstacles in the workspace?",
    ["The arm in collision becomes a point inside a forbidden region, so one test per configuration tells if it is "
     "free",
     "The workspace has more dimensions than configuration space, so planning is faster where there are fewer "
     "coordinates",
     "Obstacles become convex in configuration space, so a straight line between two free configurations is always "
     "free",
     "The shortest path in configuration space is also the shortest path of the hand, so the plan is best in both "
     "spaces"], "A",
    "Part 1 turned an arm among obstacles into a point in a square and a disc on the table into a forbidden region, and "
    "Part 10 planned there: the arm's shape is folded into the region, so planning steers a point. The workspace has "
    "two or three dimensions and a seven-joint arm's configuration space seven: more coordinates, not fewer. Part 1's "
    "disc became a wall with two hooks, nothing like a convex blob, and the straight plan crossed it. And a straight "
    "line in joint angles moves the hand along a curve (Part 1's first loop), so short in one space is not short in "
    "the other.", shuffle=1)

CELLS += quiz_cells("22.5",
    "A joint under PD control holds a heavy tool and sags 2° below its target. The proportional gain is doubled. What "
    "happens to the sag, and what removes it?",
    ["It about halves but stays; adding the model's gravity torque to the command removes it without stiffening",
     "It disappears: with a large enough gain, the error that the spring needs to hold the weight becomes zero",
     "It stays as it is: the proportional term acts on the error's speed, and a joint at rest has none of it",
     "It about halves; doubling the derivative gain too removes the rest, as damping also pushes against gravity"], "A",
    "At rest the PD law's only torque is the gain times the error, so the joint settles where that torque equals the "
    "weight's: doubling the gain about halves the sag, and no finite gain makes it zero. The model removes it: compute "
    "the gravity torque (Part 5) and add it to the command, and the spring has nothing left to hold (Part 6); an "
    "integral term also removes it, more slowly. The proportional term acts on the error itself; it is the derivative "
    "term that acts on its speed, and damping produces no torque when nothing moves.")

CELLS += quiz_cells("22.6",
    "An LQR gain balances a cart-pole well near upright, with forces limited to 20 N. From which starting states can it "
    "still fail, although the gain is optimal for the problem it was computed for?",
    ["From states far from upright: there the linear model is wrong, or the clipped force cannot catch the pole",
     "From none: an optimal gain minimises the cost from every start, so it also catches the pole from every one",
     "Only from starts with the cart far from the centre, since the gain weighs the angle ten times more than that",
     "Only from starts with a fast pole, since the gain multiplies the angle and the position but not the speeds"], "A",
    "The gain is optimal for the linearised problem, which knows nothing of the force limit. Far from upright the "
    "linear model is wrong (Part 8), and a force the gain asks for may be clipped: the starts from which it still "
    "works form its region of attraction, and outside it the optimal gain fails. In 22.2 the same LQR, started from "
    "hanging, held only a few episodes, by luck. Optimality is a statement about a model. The gain multiplies all "
    "four components, speeds included, and the weights in Q decide how it trades them, not where the linear model is "
    "valid.", shuffle=5)

CELLS += quiz_cells("22.7",
    "MPC computes an open-loop plan at every step: a list of forces that does not look at the state. Why is the "
    "controller as a whole closed loop?",
    ["Each plan starts from the newly measured state, and only its first force is applied before the next is made",
     "Each plan is applied in full, and the error measured at its end is added as a penalty to the next plan's cost",
     "Its sampled rollouts include random noise, which acts as feedback on the disturbances of the real system",
     "Its cost penalises the distance from the goal, which pulls the state back towards it as a spring would do"], "A",
    "Receding horizon (Part 9): plan from where you are, apply one step, measure, plan again. The measurement enters "
    "as the next plan's starting state, and that is the feedback; start from the predicted state instead and the loop "
    "is open again. Applying whole plans would close the loop once per plan, and a penalty on an error is not a "
    "correction of it. Sampling noise explores possible plans; it is not driven by the measured error. A cost on the "
    "distance to the goal shapes each plan, but without a new measurement no plan ever learns where the state really "
    "is.")

CELLS += quiz_cells("22.8",
    "A robot maps a long loop of corridor by odometry alone, and the map does not close: its last pose is 2 m from its "
    "first. One correct loop-closure edge is added and the pose graph is optimised. What happens?",
    ["The 2 m error is spread along the whole loop: every pose moves a little, and the end meets the start",
     "Only the last pose moves, by 2 m, because all earlier poses already agree with their odometry edges",
     "Nothing changes: one edge against hundreds of odometry edges carries too little weight to matter",
     "The loop shrinks evenly towards its centre, since the new edge pulls its two ends together like a string"], "A",
    "A pose graph is a network of springs (Part 12): the closure edge pulls the two ends together, and least squares "
    "shares the strain among all the odometry springs, each stretched a little, rather than one stretched by 2 m. "
    "Moving only the last pose would leave the last odometry edge 2 m wrong, a far larger energy than many small "
    "errors. One confident edge does move the whole graph, which is also why a wrong one can wreck a map. And the "
    "correction follows the loop's springs; nothing in the cost asks for an even shrink.", shuffle=2)

CELLS += quiz_cells("22.9",
    "A robot's belief about its position is one sharp peak. It drives 5 m on slippery wheels and senses nothing on the "
    "way. What does its filter's predict step do to the belief?",
    ["It moves the peak 5 m and widens it: motion adds uncertainty, and only a measurement can sharpen it",
     "It moves the peak 5 m and keeps it sharp, because the command that was sent to the wheels is known exactly",
     "It leaves the peak where it was, because a belief changes only when a new measurement arrives",
     "It splits the peak into several, one for each of the ways the wheels might have slipped on the way"], "A",
    "Belief is prediction times measurement (Part 11). The predict step moves the belief by the motion model and "
    "blurs it by the motion noise, so with no measurement the peak travels and spreads; only an update, multiplying by "
    "a likelihood, can sharpen it. Knowing the command is not knowing the motion: slippery wheels turn the same "
    "command into different displacements. The belief does change without a measurement: prediction is half of every "
    "filter. Splitting happens when the measurements are ambiguous (two doors that look alike), not from continuous "
    "noise in the motion.", shuffle=1)

CELLS += quiz_cells("22.10",
    "PPO learned the cart-pole swing-up from scratch in under a minute of computer time. Why would the same training "
    "be impractical on the real cart-pole?",
    ["It needs over a million steps of 20 ms each, which a simulator runs in parallel and a robot one by one",
     "Its updates need the gradient of the dynamics, which a simulator can provide and a real robot cannot",
     "A real cart-pole has no reward function, so PPO would have nothing at all to maximise during training",
     "A real robot's state is never known exactly, and PPO's advantages are undefined when states are noisy"], "A",
    "RL works for robots because simulation is cheap (Part 14): the swing-up took 1.5 million steps, which 256 "
    "simulated cart-poles ran together in under a minute of computer time; one real cart-pole at 50 steps a second "
    "would need more than eight hours of swinging, with someone resetting it after every fall. PPO is model-free: it "
    "needs samples, never derivatives of the dynamics. A reward can be computed on a real robot from its sensors (an angle, a "
    "position). Noisy states make learning harder, but advantages are still well defined.")

CELLS += quiz_cells("22.11",
    "A policy cloned from expert demonstrations starts well, then drifts and fails half-way through the task. What "
    "causes the drift, and what does DAgger add?",
    ["Small errors take it to states the expert never visited; DAgger has the expert label the states it reaches",
     "The network is too small for the demonstrations; DAgger adds capacity by training a new network each round",
     "The demonstrations are noisy; DAgger removes the noise by asking the expert to repeat every demonstration",
     "The expert was not optimal; DAgger replaces its labels with ones from a reward, so the policy can surpass it"], "A",
    "Compounding error (Part 16): the policy is trained on the expert's states, and its own small mistakes take it to "
    "states nobody demonstrated, where its mistakes are larger, so it drifts further. DAgger runs the policy, asks the "
    "expert what it would have done in the states the policy actually visits, and adds those labels to the data. It "
    "trains the same kind of network on more relevant data, not a bigger one. It does not repeat or clean "
    "demonstrations, and it never uses a reward: its labels are still the expert's.", shuffle=3)

CELLS += quiz_cells("22.12",
    "Demonstrations steer round a post, half of them on the left and half on the right, with nothing in the "
    "observation that says which. A network trained on them by mean squared error predicts the next 16 actions at "
    "once, and the robot executes all 16 before it looks again. What fixes this policy?",
    ["A generative policy, with a latent as in ACT or denoising as in diffusion, that samples a side instead of "
     "averaging",
     "A larger network trained for longer, which can fit both sides of the post exactly instead of only their "
     "average",
     "More demonstrations, so that the mean of the two sides is estimated precisely and the policy learns it "
     "reliably",
     "Temporal ensembling of the network's predictions, which smooths the motion so that the robot never has to "
     "commit to a side"], "A",
    "The squared-error minimiser is the mean of the demonstrated chunks, and the mean of a left plan and a right plan "
    "goes through the post; executed for 16 steps without looking, nothing corrects it (Part 17's chunk regression). "
    "A policy that re-decides at every step was saved by feedback in Part 17: a state a hair off the centre line "
    "tipped its next prediction to that side. The averaging bites when actions are committed in chunks. A bigger "
    "network or more data only estimates that mean better. A model of the whole distribution can return one mode: "
    "ACT's latent chooses a side (Part 17), and a diffusion or flow policy starts from noise and follows a learned "
    "field to one of the sides (Part 18). Temporal ensembling averages overlapping chunks; averaging plans for "
    "different sides is the original problem again.", shuffle=2)

CELLS += quiz_cells("22.13",
    "A small vision-language-action model trained from scratch fails on cube and zone combinations it never saw, "
    "although it saw every colour word. Why do large models pretrained on web data do better?",
    ["Pretraining ties words like 'red' to how red things look before any robot data, so new pairs reuse "
     "known concepts",
     "A larger model memorises more pairs, so the held-out combinations are likelier to be among the ones it has "
     "stored",
     "Web pretraining teaches the action head to move faster, so its chunks finish before the policy drifts off "
     "course",
     "Large models use binned action tokens instead of a flow head, and tokens generalise to new pairs by "
     "construction"], "A",
    "Part 19's held-out failure is compositional: a model that must itself tie 'red' to the red cube learned the "
    "pairs it was shown, while a baseline handed the target directly generalised. Pretraining on images and text gives "
    "the words meanings grounded in pictures before any robot data, so a new pair is a new combination of known "
    "concepts. Held-out pairs are by definition not in the data, so no amount of memorising stores them. Pretraining "
    "is about what the inputs mean, not about speed. And in Part 19 both heads, tokens and flow, failed the held-out "
    "pairs.")

CELLS += quiz_cells("22.14",
    "Learned humanoid controllers are often trained to track recorded human motion rather than with a reward for "
    "walking forward alone. What does the reference motion give them?",
    ["A target for every joint at every instant, which a short reward cannot express and tracking makes dense",
     "The human's joint torques, which can be copied to the robot's motors so that no learning is needed at all",
     "A substitute for simulation: the recording shows every state the policy will meet, so no trials are needed",
     "A guarantee of balance: a motion that a person performed is feasible for any robot that tracks it closely"], "A",
    "The reward is the specification (Part 14): speed alone gives leaps, and even a six-term walking reward gave a "
    "limp without a symmetry prior. A reference says what the body should do at every moment, and a tracking reward "
    "scores the match at every step (Part 21, where the reference was the walker's own gait, slowed down). Motion "
    "capture records positions, not torques, and a robot's masses differ from a person's, so the motion must be "
    "retargeted and the torques found by learning. The policy still learns by trials in simulation, millions of "
    "them. And a person's motion is feasible for a person's body; a robot with other limits may not be able to "
    "follow it.", shuffle=5)

CELLS.append(code(r"""
score()
"""))

# ------------------------------------------------------------------------------------------------------ real robot
CELLS.append(md(r"""
## On a real robot

> **The table weighs differently on hardware.** In 22.2 a model step and a real step cost the same: both were one
> call of a function. On a robot a model step costs microseconds and a real step costs 20 ms of the robot's life,
> wear on its motors, and a person ready to catch it. That is why the "before acting" column decides most real
> projects: methods that need millions of steps need a simulator, and a simulator needs a model.
>
> **The rail is real.** 22.2 counted a cart past ±2.4 m as a failure; on a real cart-pole it is a crash into the end
> stop. Planners on hardware put limits into the cost or as constraints (MPC with state constraints), and learned
> policies are trained with the limits in their simulator, as PPO's was.
>
> **Measuring the pole is cheap.** A 50% error in a length is the kind of error that an afternoon of system
> identification removes (Part 15). Most real controllers are derived from a model that was measured, then made
> robust to what was not: re-planning (MPC), randomisation (Part 15), or a learned correction on top.
>
> **Start with the fast loop.** Whatever is learned on top, the first thing that runs on a new robot is a joint-level
> PD loop with limits and a watchdog (Parts 1 and 6): the loop the course's learned arm policies sent their targets
> to (22.1), as did the walker in its PD mode (Part 14).
"""))

# ------------------------------------------------------------------------------------------------------ takeaways
CELLS.append(md(r"""
## Takeaways

* Every box of the loop can be **derived** from a model or **learned** from data, and the course did both for every
  box but act. Modern systems merge boxes into networks, and keep a fast feedback loop underneath.
* On one task, the methods differ less in whether they succeed than in **what they need and when they pay**: a model
  and its derivatives (LQR, iLQR), a model to simulate at every step (MPPI), a simulator and millions of trials
  before acting (PPO), or a few hundred real steps and heavy computation at every decision (model-based learning).
* A **wrong assumption** separates them: re-planning from the measured state degrades gracefully, a fixed plan and a
  policy trained on one system fall off a cliff, and each has its own fix with its own price (measure and re-derive,
  randomise in training, learn again). Planners carry assumptions beyond their model, such as a horizon.
* **Derive where you can write the model; learn where you cannot.** Guarantees come from models; demonstrations are
  the cheapest specification of a task that is hard to write down; a simulator turns trials into computation.
* Data, dexterity, long horizons, reliability, evaluation and safety are **open**, and every one of them was visible
  in a cart-pole or a tabletop somewhere in this course.

**This is the end of the course.** You have built every box of the loop at least once, run it, broken it and fixed it,
from a two-link arm in Part 1 to a model that reads a sentence. The loop is yours now: pick a robot, a real one or
one in MuJoCo, decide box by box what to derive and what to learn, and build it.
"""))
