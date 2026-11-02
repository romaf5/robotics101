"""Part 15 - sim-to-real.

Hook: the swing-up policy of Part 14 in its simulator and on "the real robot" (a longer, heavier pole, a weaker motor,
two steps of delay), drawn from the same rollouts, and the question whether a policy trained in simulation works on
the robot.  Act 1: one parameter at a time, the policy's success falls off a cliff (pole length, delay); the real
robot sits past both.  Act 2: domain randomisation: the training region grows from the nominal robot until the real
robot is inside it; the cliffs flatten; the cost on the nominal robot, as a tendency with exceptions over seeds.
Act 3: system identification: five seconds of the failed run, the one-step prediction error per delay, the physics
recovered.  Act 4: a teacher told the physics and a student that reads them from its last 16 steps; the student's
estimate converging; the wide family over seeds.  Act 5: the walker of Part 14 on two steps of delay (rendered), the
stored table of falls, the cost, and the corner that uniform sampling almost never draws.  Takeaway, then the loop
with plan and control lit.

Every number on screen is computed at render time from the shipped checkpoints (rollouts, sweeps, the fit, the
student's estimates, the walker's episodes) or read from their stored metrics.  The facts the narration states in
words are asserted below.
"""
from style import *
import torch
from r101.learn import hub
from r101.learn.adapt import Student, ppo_policy, upright_rate
from r101.envs.cartpole import BatchedCartPole, DEFAULT_RANGES, NOMINAL, cartpole_dynamics_torch
from r101.envs.walker import WalkerParams, make_walker

torch.set_num_threads(2)
POLE_SEED = 12345                                  # the evaluation seed of every shipped cart-pole metric
REAL = {"l": 0.8, "mp": 0.25, "gain": 0.7, "delay": 2}
TEST_RANGE = {"l": (0.3, 0.9), "mp": (0.05, 0.3), "gain": (0.6, 1.2), "delay": (0, 2)}
WIDE = {"l": (0.3, 1.2), "mp": (0.05, 0.3), "gain": (0.3, 1.5), "delay": (0, 2)}
LONG_WEAK = {"l": 1.0, "mp": 0.25, "gain": 0.6, "delay": 2}


def envs(n, robot=None, family=None, seed=POLE_SEED):
    env = BatchedCartPole(n, seed=seed)
    if robot:
        env.set_params(**robot)
    if family:
        env.randomize(family)
    return env


def share(policy, env):
    return upright_rate(env, policy).mean().item()


@torch.no_grad()
def rollout(policy, env, steps=249):
    obs = env.reset()
    states, commands = [env.state[0].clone()], []
    for _ in range(steps):
        action = policy(obs, env)
        obs, *_ = env.step(action)
        states.append(env.state[0].clone())
        commands.append(float(action[0, 0].clamp(-1, 1)))
    return torch.stack(states).numpy(), np.array(commands)


_nm, _nn, _, NOM_M = hub.load_ppo("cartpole_nominal.pt")
NOMINAL_POLICY = ppo_policy(_nm, _nn)
_dm, _dn, _, DR_M = hub.load_ppo("cartpole_dr.pt")
DR_POLICY = ppo_policy(_dm, _dn)

# ---- Hook: the same policy in its simulator and on the real robot
SIM_X, SIM_U = rollout(NOMINAL_POLICY, envs(1))
REAL_X, REAL_U = rollout(NOMINAL_POLICY, envs(1, REAL))
SIM_SHARE, REAL_SHARE = share(NOMINAL_POLICY, envs(100)), share(NOMINAL_POLICY, envs(100, REAL))
assert SIM_SHARE == 1.0 and REAL_SHARE == 0.0                    # "in every episode", "in none"
assert NOM_M["upright"] == 1.0 and NOM_M["real"] == 0.0           # the stored values agree
REAL_TURNS = abs(REAL_X[-1, 1] - REAL_X[0, 1]) / (2 * np.pi)
assert REAL_TURNS > 3                                             # "the pole goes round and round"
assert abs(np.arctan2(np.sin(SIM_X[-1, 1]), np.cos(SIM_X[-1, 1]))) < 0.2   # the simulated pole ends upright

# ---- Act 1: one parameter at a time
L_VALUES = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
D_VALUES = [0, 1, 2, 3]
L_NOM = [share(NOMINAL_POLICY, envs(100, {"l": v})) for v in L_VALUES]
D_NOM = [share(NOMINAL_POLICY, envs(100, {"delay": v})) for v in D_VALUES]
assert min(L_NOM[1:5]) >= 0.95 and max(L_NOM[5:]) == 0.0         # "fine up to 0.7 m, none from 0.8 m"
assert D_NOM[0] == D_NOM[1] == 1.0 and D_NOM[2] < 0.1             # "one step of delay is harmless; two are fatal"

# ---- Act 2: domain randomisation
L_DR = [share(DR_POLICY, envs(100, {"l": v})) for v in L_VALUES]
D_DR = [share(DR_POLICY, envs(100, {"delay": v})) for v in D_VALUES]
assert min(L_DR) == 1.0 and D_DR[:3] == [1.0, 1.0, 1.0]           # "the cliffs are gone" (inside the range)
assert DR_M["real"] == 1.0                                        # "it holds the real robot"
NOM_RUNS, DR_RUNS = NOM_M["seed_runs"], DR_M["seed_runs"]
NOM_TIMES, DR_TIMES = np.array(NOM_RUNS["upright_time"]), np.array(DR_RUNS["upright_time"])
assert NOM_M["effort"] > 1.8 * DR_M["effort"]                     # "pushes about half as hard"
assert max(DR_RUNS["effort"]) < min(NOM_RUNS["effort"])           # "every randomised seed pushes more gently"
assert DR_TIMES.mean() > NOM_TIMES.mean() + 10                    # "later on average"
assert NOM_TIMES.min() <= DR_TIMES.min() <= NOM_TIMES.max()       # "one was as fast as the policies trained in
#                                                                   the simulator": within their spread

# ---- Act 3: system identification from five seconds of the failed run
_states, _commands = rollout(NOMINAL_POLICY, envs(1, REAL, seed=2024))
_noise = torch.Generator().manual_seed(2024)
LOG_X = torch.as_tensor(_states) + 0.01 * torch.randn(_states.shape, generator=_noise)
LOG_U = torch.as_tensor(_commands, dtype=torch.float32)          # clipped commands: the motor clips them anyway


def one_step_error(candidates, states, commands, delay):
    l, mp, gain = candidates[:, 0:1], candidates[:, 1:2], candidates[:, 2:3]
    sent = commands.clamp(-1.0, 1.0)
    received = torch.cat([torch.zeros(delay), sent[:len(sent) - delay]])
    force = received[None] * 20.0 * gain
    x = states[None, :-1].expand(len(candidates), -1, -1)
    f = lambda x: cartpole_dynamics_torch(x, force, NOMINAL["mc"], mp, l)
    k1 = f(x); k2 = f(x + 0.01 * k1); k3 = f(x + 0.01 * k2); k4 = f(x + 0.02 * k3)
    predicted = x + 0.02 / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    sigma = (states[1:] - states[:-1]).std(0)
    return (((predicted - states[None, 1:]) / sigma) ** 2).mean((1, 2))


def fit_physics(states, commands, delay, iterations=30, population=64, elite=8, seed=0):
    rng = torch.Generator().manual_seed(seed)
    low, high = torch.tensor([0.2, 0.02, 0.2]), torch.tensor([1.5, 0.5, 2.0])
    mean, std = (low + high) / 2, (high - low) / 2
    for _ in range(iterations):
        candidates = (mean + std * torch.randn(population, 3, generator=rng)).clamp(low, high)
        best = candidates[one_step_error(candidates, states, commands, delay).argsort()[:elite]]
        mean, std = best.mean(0), best.std(0) + 1e-4
    return mean, one_step_error(mean[None], states, commands, delay).item()


FITS = {d: fit_physics(LOG_X, LOG_U, d) for d in range(5)}
BEST_DELAY = min(FITS, key=lambda d: FITS[d][1])
FOUND = FITS[BEST_DELAY][0].tolist()
assert BEST_DELAY == REAL["delay"]                                # "the right delay gives the smallest error"
assert all(abs(f - t) < 0.005 for f, t in zip(FOUND, (REAL["l"], REAL["mp"], REAL["gain"])))   # "a few thousandths"
assert all(FITS[d][1] > 1.5 * FITS[BEST_DELAY][1] for d in FITS if d != BEST_DELAY)

# ---- Act 4: teacher and student on the wide family
_tm, _tn, _, TEACHER_M = hub.load_ppo("cartpole_teacher.pt")
_wm, _wn, _, WIDE_M = hub.load_ppo("cartpole_dr_wide.pt")
_est, _, STUDENT_M = hub.load_student("cartpole_student.pt", "cartpole_teacher.pt")
_mid = torch.tensor([(DEFAULT_RANGES[k][0] + DEFAULT_RANGES[k][1]) / 2 for k in ("mc", "mp", "l", "gain", "delay")])
_half = torch.tensor([(DEFAULT_RANGES[k][1] - DEFAULT_RANGES[k][0]) / 2 for k in ("mc", "mp", "l", "gain", "delay")])
with torch.no_grad():
    _env, _student = envs(100, LONG_WEAK), Student(_tm, _tn, _est, 100)
    _obs, _est_trace = _env.reset(), []
    _student.reset()
    for _ in range(100):                                          # the first two seconds
        _obs, *_ = _env.step(_student(_obs, _env))
        _est_trace.append((_student.estimate * _half + _mid).mean(0))
EST = torch.stack(_est_trace).numpy()                             # (100, 5): mean estimate per step, physical units
EST_GAIN, EST_L = EST[:, 3], EST[:, 2]
assert abs(EST_GAIN[4] - LONG_WEAK["gain"]) < 0.05                # the gain "within a tenth of a second"
assert abs(EST_L[12] - LONG_WEAK["l"]) < 0.05                     # the length "within a quarter of a second"
TEACHER_SEEDS, WIDE_SEEDS = TEACHER_M["seed_runs"]["wide"], WIDE_M["seed_runs"]["wide"]
STUDENT_SEEDS = STUDENT_M["seed_runs"]["wide"]
assert TEACHER_M["seed_runs"]["seeds"] == WIDE_M["seed_runs"]["seeds"] == STUDENT_M["seed_runs"]["seeds"] == [0, 1, 2]
MARGINS = [t - w for t, w in zip(TEACHER_SEEDS, WIDE_SEEDS)]
assert min(MARGINS) > 0.07 and sorted(MARGINS)[1] > 0.40          # "on every seed: seven and a half points on one,
assert abs(min(MARGINS) - 0.075) < 1e-6                           #  over forty on the other two"
assert max(t - s for t, s in zip(TEACHER_SEEDS, STUDENT_SEEDS)) < 0.07   # "the student within a few points"
assert min(WIDE_SEEDS) < 0.4 and max(WIDE_SEEDS) > 0.75           # "from about a third to three quarters"

# ---- Act 5: the walker of Part 14 (stored table; two episodes rendered)
WALKERS = {who: hub.load_ppo(f"walker_{who}.pt") for who in ("nominal", "dr")}
TABLE = {row: {who: {**v, "falls": round(v["falls"], 2)} for who, v in policies.items()}   # shares of 100 episodes
         for row, policies in WALKERS["dr"][3]["perturbations"].items()}
_single = ["mass x1.15", "friction x0.75", "motors x0.9", "delay 1 step"]
assert max(TABLE[r]["nominal"]["falls"] for r in _single) <= 0.01  # "already copes with any single change"
assert all(TABLE[r]["randomised"]["falls"] == 0 for r in _single)
_d2 = TABLE["delay 2 steps"]
assert _d2["nominal"]["falls"] == 0.99 and _d2["randomised"]["falls"] == 0   # "ninety nine in a hundred, none"
_comb = TABLE["combined (mass x1.15, friction x0.75, motors x0.9)"]
assert _comb["nominal"]["falls"] == 1.0 and 0.4 < _comb["randomised"]["falls"] < 0.55   # "every time, about half"
_cot = TABLE["nominal world"]
COT_RISE = _cot["randomised"]["cot_no_fall"] / _cot["nominal"]["cot_no_fall"] - 1
assert 0.08 < COT_RISE < 0.12                                     # "about ten percent more energy per metre"
CORNER = 0.1 ** 3                                                 # all three in the worst tenth of their ranges
_rng = np.random.default_rng(0)
_draws = [WalkerParams.sample(_rng) for _ in range(100_000)]
assert abs(np.mean([p.mass_scale >= 1.12 and p.friction <= 0.76 and p.motor_scale <= 0.92 for p in _draws])
           - CORNER) < 0.0005                                     # "one draw in a thousand"
assert abs(np.mean([p.delay == 2 for p in _draws]) - 1 / 3) < 0.01  # "delay 2: 1 in 3"


@torch.no_grad()
def film_walker(who, params, steps=600, every=10, size=(320, 240)):
    """Frames of walker 0 of 8 (the table's first starting state), and the step at which it fell (-1: it did not)."""
    model, norm, config, _ = WALKERS[who]
    env = make_walker(config, 8, seed=WALKERS["dr"][3]["eval_seed"], params=params)
    obs, running, fell, frames = env.reset(), np.ones(8, bool), -1, []
    for t in range(steps):
        if t % every == 0:
            frames.append(env.render(0, *size) if running[0] else frames[-1])
        action = model.act(norm(torch.as_tensor(obs, dtype=torch.float32)), deterministic=True)[0].numpy()
        obs, _, terminated, truncated, _ = env.step(np.clip(action, -1, 1))
        if running[0] and terminated[0]:
            fell = t
        running &= ~(terminated | truncated)
    return frames, fell


WALK_NOM, FELL_NOM = film_walker("nominal", WalkerParams(delay=2))
WALK_DR, FELL_DR = film_walker("dr", WalkerParams(delay=2))
assert 0 <= FELL_NOM < 300 and FELL_DR == -1                      # the filmed nominal walker falls; the other walks


def pct(x):
    return f"{100 * x:.0f}%"


def inside(*mobs):
    """Assert that every mobject lies in the safe area (|x| <= 6.6, |y| <= 3.5)."""
    for m in mobs:
        assert m.get_left()[0] >= -6.6 and m.get_right()[0] <= 6.6, (m, m.get_left(), m.get_right())
        assert m.get_bottom()[1] >= -3.5 and m.get_top()[1] <= 3.5, (m, m.get_bottom(), m.get_top())
    return mobs[0]


# ------------------------------------------------------------------------------------------------- drawing helpers
def cartpole(p, theta, length, rail_y, scale=1.3, half_rail=2.9, u=None, x0=-1.8):
    """A cart-pole seen from the front: the rail (at height rail_y, centred at x0), the cart at p (m), the pole of
    `length` (m) at angle theta (0 up, positive counter-clockwise), and with u the command as a bar under the cart."""
    cx = x0 + scale * p
    rail = Line([x0 - half_rail, rail_y, 0], [x0 + half_rail, rail_y, 0], color=MUTED, stroke_width=2)
    cart = Rectangle(width=0.5, height=0.26).set_fill(LINK_C, 0.5).set_stroke(LINK_C, 2).move_to([cx, rail_y, 0])
    tip = np.array([cx - scale * length * np.sin(theta), rail_y + scale * length * np.cos(theta), 0])
    pole = Line([cx, rail_y, 0], tip, color=LINK_C, stroke_width=5)
    bob = Dot(tip, radius=0.08, color=INK)
    bar = Line([cx, rail_y - 0.3, 0], [cx + 0.6 * (u or 0.0) + 1e-3, rail_y - 0.3, 0], color=F_C, stroke_width=6)
    return VGroup(rail, cart, pole, bob, bar)


def picture(array, height):
    image = ImageMobject(np.dstack([array, np.full(array.shape[:2], 255, np.uint8)]))
    image.scale_to_fit_height(height)
    return image


def block(text, color=INK, width=2.6, height=0.8, size=28):
    frame = RoundedRectangle(corner_radius=0.12, width=width, height=height).set_stroke(color, 3).set_fill(color, 0.12)
    return VGroup(frame, fit(T(text, size=size, color=color), width - 0.3).move_to(frame))


def success_axes(x_range, x_length, title, centre, ticks, unit, shift=0.0):
    """Axes of success (0 to 1) against a parameter, with the parameter's tick labels and a title.  A range that
    contains 0 would put the vertical axis through x = 0 (Manim crosses the axes at the origin), on top of a data
    point there: such a parameter is plotted at value + shift, with x_range given in shifted units."""
    ax = Axes(x_range=x_range, y_range=[0, 1.0, 0.5], x_length=x_length, y_length=2.6, tips=False,
              axis_config={"color": MUTED, "stroke_width": 2, "include_ticks": False}).move_to(centre)
    assert not x_range[0] <= 0 <= x_range[1], "shift the parameter so that the range excludes 0"
    xt = VGroup(*[T(f"{v:g}", size=26, color=MUTED).next_to(ax.c2p(v + shift, 0), DOWN, buff=0.12) for v in ticks])
    yt = VGroup(*[T(s, size=26, color=MUTED).next_to(ax.c2p(x_range[0], v), LEFT, buff=0.12)
                  for v, s in ((0, "0"), (1, "1"))])
    name = T(title, size=30).next_to(ax, UP, buff=0.25)
    unit_tag = label(unit, size=26).next_to(xt, DOWN, buff=0.12)
    g = VGroup(ax, xt, yt, name, unit_tag)
    g.ax, g.x_shift = ax, shift                    # not g.shift: that would hide Mobject.shift
    return g


def curve(axes, xs, ys, color, width=4):
    pts = [axes.ax.c2p(x + axes.x_shift, y) for x, y in zip(xs, ys)]
    return VGroup(VMobject(stroke_color=color, stroke_width=width).set_points_as_corners(pts),
                  *[Dot(p, radius=0.07, color=color) for p in pts])


class Part15(R101Scene):
    def construct(self):
        title_card(self, 15)
        self.hook()
        self.cliffs()
        self.randomise()
        self.identify()
        self.teacher_student()
        self.walker()
        end_act(self)
        with self.say("A policy trained for one simulator fails on the robot it was not trained for. Train it for "
                      "every robot it might meet, or let it find out which robot it is on.") as tr:
            takeaway(self, "Train for every robot it might meet, or find out which.", keep=[self.header],
                     hold=max(2.0, tr.duration - 1.2))
        with self.say("These policies fill the plan and control boxes, handed the state by the simulator. Next, a "
                      "robot learns from demonstrations instead of a reward."):
            loop_outro(self, 15)

    def until(self, tr, fraction):
        """Wait until about `fraction` of the current narration line has been spoken."""
        elapsed = tr.duration - tr.get_remaining_duration()
        if fraction * tr.duration - elapsed > 0.05:
            self.wait(fraction * tr.duration - elapsed)

    # ------------------------------------------------------------------------------------- hook
    def hook(self):
        sim_y, real_y = 1.35, -1.25
        build = lambda X, U, y, length, alpha: cartpole(
            X[min(int(alpha * (len(X) - 1)), len(X) - 1), 0], X[min(int(alpha * (len(X) - 1)), len(X) - 1), 1],
            length, y, u=U[min(int(alpha * (len(U) - 1)), len(U) - 1)])
        sim = build(SIM_X, SIM_U, sim_y, NOMINAL["l"], 0.0)
        real = build(REAL_X, REAL_U, real_y, REAL["l"], 0.0)
        sim_tag = VGroup(T("simulator", size=30), label("pole 0.5 m, 0.1 kg", size=26),
                         label("full motor, no delay", size=26))
        real_tag = VGroup(T("the real robot", size=30, color=EMPH), label("pole 0.8 m, 0.25 kg", size=26),
                          label("motor at 70%, 2 steps late", size=26))
        for tag, y in ((sim_tag, sim_y), (real_tag, real_y)):
            tag.arrange(DOWN, aligned_edge=LEFT, buff=0.08)
            tag.move_to([1.6, y + 0.45, 0], aligned_edge=LEFT)
        policy = label("the same policy, trained in the simulator (Part 14)", size=28).move_to([-1.8, 2.75, 0])
        with self.say("Part fourteen trained this policy to swing the pole up and hold it, in a simulator. Here it "
                      "is twice: in that simulator, and on the real robot, whose pole is longer and heavier, whose "
                      "motor is weaker, and whose commands arrive two steps late.") as tr:
            self.play(FadeIn(sim), FadeIn(real), FadeIn(policy), run_time=1.0)
            self.play(FadeIn(sim_tag), run_time=0.8)
            self.until(tr, 0.45)
            self.play(FadeIn(real_tag[0]), run_time=0.8)
            self.until(tr, 0.6)
            self.play(FadeIn(real_tag[1]), Indicate(real[2], color=EMPH, scale_factor=1.15), run_time=1.2)  # "pole"
            self.until(tr, 0.75)
            self.play(FadeIn(real_tag[2]), Indicate(real[4], color=EMPH, scale_factor=1.5), run_time=1.2)   # "motor"
            self.wait(max(0.1, tr.get_remaining_duration()))
        sim_score = T(f"held: {round(100 * SIM_SHARE)} of 100 episodes", size=28).next_to(sim_tag, DOWN, buff=0.2)
        sim_score.align_to(sim_tag, LEFT)
        real_score = T(f"held: {round(100 * REAL_SHARE)} of 100 episodes", size=28, color=EMPH)
        real_score.next_to(real_tag, DOWN, buff=0.2).align_to(real_tag, LEFT)
        with self.say("In the simulator it swings the pole up every time. On the real robot it never holds it: "
                      "the pole goes round and round.") as tr:
            self.play(rebuild(sim, lambda a: build(SIM_X, SIM_U, sim_y, NOMINAL["l"], a)),
                      rebuild(real, lambda a: build(REAL_X, REAL_U, real_y, REAL["l"], a)),
                      run_time=5.0, rate_func=linear)
            self.play(FadeIn(sim_score), FadeIn(real_score), run_time=0.8)
            self.wait(max(0.1, tr.get_remaining_duration()))
        question = fit(T("Will a policy trained in simulation work on the robot?", size=36, color=LIT_C), 12.0)
        question.move_to([0, -3.0, 0])
        inside(sim, real, sim_tag, real_tag, question, policy)
        with self.say("Every simulator is wrong about its robot in some way. When does that matter, and what can a "
                      "policy do about it?") as tr:
            self.wait(max(0.1, tr.get_remaining_duration() - 1.6))
            self.play(Write(question), run_time=1.5)
        self.wait(0.6)
        end_act(self)

    # ------------------------------------------------------------------------------------- act 1: cliffs
    def cliffs(self):
        l_axes = success_axes([0.25, 1.05, 0.1], 5.0, "pole length", [-3.2, -0.2, 0], [0.3, 0.5, 0.8, 1.0], "metres")
        d_axes = success_axes([0.2, 3.8, 1], 3.6, "command delay", [3.4, -0.2, 0], D_VALUES, "control steps",
                              shift=0.5)
        y_tag = label("success", size=26).rotate(PI / 2).next_to(l_axes.ax.y_axis, LEFT, buff=0.55)
        real_l = DashedLine(l_axes.ax.c2p(REAL["l"], 0), l_axes.ax.c2p(REAL["l"], 1.0), color=EMPH, stroke_width=3)
        x_real = REAL["delay"] + d_axes.x_shift
        real_d = DashedLine(d_axes.ax.c2p(x_real, 0), d_axes.ax.c2p(x_real, 1.0), color=EMPH, stroke_width=3)
        robot_tag = label("the real robot", size=26, color=EMPH)
        robot_tag.next_to(real_d.get_end(), RIGHT, buff=0.12).align_to(real_d, UP)
        robot_tag_l = label("the real robot", size=26, color=EMPH)
        robot_tag_l.next_to(real_l.get_end(), RIGHT, buff=0.12).align_to(real_l, UP)
        nom_l, nom_d = curve(l_axes, L_VALUES, L_NOM, MUTED), curve(d_axes, D_VALUES, D_NOM, MUTED)
        inside(l_axes, d_axes, y_tag, robot_tag, robot_tag_l)
        with self.say("Which difference is to blame? Change one thing at a time, keep the rest as in the simulator, "
                      "and measure how often the policy holds the pole.") as tr:
            self.play(FadeIn(l_axes), FadeIn(y_tag), FadeIn(d_axes), run_time=1.2)
            self.until(tr, 0.3)                                                  # "change one thing at a time"
            self.play(Indicate(l_axes[3], color=EMPH, scale_factor=1.15), run_time=1.0)
            self.play(Indicate(d_axes[3], color=EMPH, scale_factor=1.15), run_time=1.0)
            self.until(tr, 0.75)                                                 # "how often the policy holds"
            self.play(Indicate(y_tag, color=EMPH, scale_factor=1.3), run_time=1.0)
            self.wait(max(0.1, tr.get_remaining_duration()))
        with self.say("Longer poles: success stays near one up to point seven metres, then drops to zero at point "
                      "eight. It is not a slope. It is a cliff.") as tr:
            self.play(Create(nom_l[0]), LaggedStart(*[FadeIn(d) for d in nom_l[1:]], lag_ratio=0.3),
                      run_time=max(1.0, tr.get_remaining_duration() - 1.8))
            self.play(Indicate(VGroup(nom_l[5], nom_l[6]), color=EMPH, scale_factor=1.6), run_time=1.5)
        with self.say("Delay: one step is harmless; two steps are fatal. And the real robot sits past both cliffs "
                      "at once.") as tr:
            self.play(Create(nom_d[0]), LaggedStart(*[FadeIn(d) for d in nom_d[1:]], lag_ratio=0.3), run_time=1.8)
            self.until(tr, 0.55)
            self.play(Create(real_l), FadeIn(robot_tag_l), Create(real_d), FadeIn(robot_tag), run_time=1.2)
        self.wait(1.0)
        self.l_axes, self.nom_l, self.d_axes, self.nom_d = l_axes, nom_l, d_axes, nom_d
        end_act(self)

    # ------------------------------------------------------------------------------------- act 2: randomisation
    def randomise(self):
        plane = Axes(x_range=[0.2, 1.1, 0.1], y_range=[0.4, 1.4, 0.1], x_length=4.6, y_length=4.2, tips=False,
                     axis_config={"color": MUTED, "stroke_width": 2, "include_ticks": False}).move_to([-3.0, -0.1, 0])
        xt = VGroup(*[T(f"{v:g}", size=26, color=MUTED).next_to(plane.c2p(v, 0.4), DOWN, buff=0.12)
                      for v in (0.3, 0.5, 0.8, 1.0)])
        yt = VGroup(*[T(f"{v:g}", size=26, color=MUTED).next_to(plane.c2p(0.2, v), LEFT, buff=0.12)
                      for v in (0.6, 1.0, 1.2)])
        x_tag = label("pole length (m)", size=26).next_to(xt, DOWN, buff=0.1)
        y_tag = label("motor strength", size=26).rotate(PI / 2).next_to(yt, LEFT, buff=0.15)
        nominal = Dot(plane.c2p(NOMINAL["l"], NOMINAL["gain"]), radius=0.1, color=REF_C)
        nominal_tag = label("simulator", size=26, color=REF_C).move_to(plane.c2p(0.42, 1.32))   # above the region
        nominal_lead = Line(nominal_tag.get_bottom() + 0.05 * DOWN, nominal.get_center() + 0.12 * UP,
                            color=REF_C, stroke_width=1.5)
        real = Dot(plane.c2p(REAL["l"], REAL["gain"]), radius=0.1, color=EMPH)
        real_tag = label("real robot", size=26, color=EMPH).move_to(plane.c2p(0.95, 0.5), aligned_edge=LEFT)
        real_lead = Line(real.get_center() + 0.1 * normalize(real_tag.get_left() - real.get_center()),
                         real_tag.get_left() + 0.05 * LEFT, color=EMPH, stroke_width=1.5)
        nominal_tag, real_tag = VGroup(nominal_tag, nominal_lead), VGroup(real_tag, real_lead)
        title = T("training robots", size=30).next_to(plane, UP, buff=0.55)

        def region(alpha):
            lo_l = NOMINAL["l"] + alpha * (TEST_RANGE["l"][0] - NOMINAL["l"])
            hi_l = NOMINAL["l"] + alpha * (TEST_RANGE["l"][1] - NOMINAL["l"]) + 1e-3
            lo_g = NOMINAL["gain"] + alpha * (TEST_RANGE["gain"][0] - NOMINAL["gain"])
            hi_g = NOMINAL["gain"] + alpha * (TEST_RANGE["gain"][1] - NOMINAL["gain"]) + 1e-3
            corners = [plane.c2p(lo_l, lo_g), plane.c2p(hi_l, lo_g), plane.c2p(hi_l, hi_g), plane.c2p(lo_l, hi_g)]
            return Polygon(*corners).set_fill(LEARN_C, 0.25).set_stroke(LEARN_C, 2)

        area = region(0.0)
        draws = VGroup(*[Dot(plane.c2p(l, g), radius=0.035, color=LEARN_C) for l, g in zip(
            np.random.default_rng(1).uniform(*TEST_RANGE["l"], 60), np.random.default_rng(2).uniform(*TEST_RANGE["gain"], 60))])
        inside(VGroup(plane, xt, yt, x_tag, y_tag, title, real_tag, nominal_tag))
        with self.say("The first remedy: if you do not know the robot exactly, train on every robot it might be. "
                      "Domain randomisation draws new physics for every training episode.") as tr:
            self.play(FadeIn(VGroup(plane, xt, yt, x_tag, y_tag, title)), FadeIn(nominal), FadeIn(nominal_tag),
                      FadeIn(real), FadeIn(real_tag), run_time=1.2)
            self.add(area)
            self.until(tr, 0.5)
            self.play(rebuild(area, region), run_time=2.5)
            self.play(LaggedStart(*[FadeIn(d, scale=0.5) for d in draws], lag_ratio=0.03), run_time=1.5)
        l_axes = success_axes([0.25, 1.05, 0.1], 4.6, "success against pole length", [3.6, 1.25, 0],
                              [0.3, 0.5, 0.8, 1.0], "metres")
        nom_l, dr_l = curve(l_axes, L_VALUES, L_NOM, MUTED), curve(l_axes, L_VALUES, L_DR, LEARN_C)
        keys = VGroup(VGroup(Line(ORIGIN, 0.5 * RIGHT, color=MUTED, stroke_width=4), label("trained in the simulator", size=26)),
                      VGroup(Line(ORIGIN, 0.5 * RIGHT, color=LEARN_C, stroke_width=4),
                             label("randomised", size=26, color=LEARN_C)))
        for k in keys:
            k.arrange(RIGHT, buff=0.15)
        keys.arrange(DOWN, aligned_edge=LEFT, buff=0.12).next_to(l_axes, DOWN, buff=0.2).align_to(l_axes, LEFT)
        inside(l_axes, keys)
        with self.say("The real robot is now inside what the policy trained on, though never singled out. The cliffs "
                      "inside that range are gone, and the real robot is held in every episode.") as tr:
            self.play(Indicate(real, color=EMPH, scale_factor=1.8), run_time=1.0)
            self.play(FadeIn(l_axes), FadeIn(nom_l), FadeIn(keys), run_time=1.0)
            self.until(tr, 0.45)
            self.play(Create(dr_l[0]), LaggedStart(*[FadeIn(d) for d in dr_l[1:]], lag_ratio=0.2), run_time=1.6)
        # the cost on the nominal robot, over seeds: a row of dots per training
        line = NumberLine(x_range=[40, 100, 10], length=4.6, color=MUTED, include_numbers=False)
        line.move_to([3.6, -2.45, 0])
        nums = VGroup(*[T(f"{v}", size=26, color=MUTED).next_to(line.n2p(v), DOWN, buff=0.12) for v in (40, 60, 80, 100)])
        cost_tag = label("steps to swing up, simulator's robot", size=26).next_to(nums, DOWN, buff=0.1)
        nom_dots = VGroup(*[Dot(line.n2p(t) + 0.32 * UP, radius=0.08, color=MUTED) for t in NOM_TIMES])
        dr_dots = VGroup(*[Dot(line.n2p(t) + 0.62 * UP, radius=0.08, color=LEARN_C) for t in DR_TIMES])
        inside(line, nums, cost_tag, nom_dots, dr_dots)
        with self.say("The price, on the simulator's own robot: the randomised policy pushes about half as hard, "
                      "and on average it swings up later. Not on every training seed, though: one was as fast as "
                      "the policies trained in the simulator.") as tr:
            self.play(FadeIn(line), FadeIn(nums), FadeIn(cost_tag), run_time=1.0)
            self.play(LaggedStart(*[FadeIn(d) for d in nom_dots], lag_ratio=0.2), run_time=1.0)
            self.until(tr, 0.45)
            self.play(LaggedStart(*[FadeIn(d) for d in dr_dots], lag_ratio=0.2), run_time=1.4)
            self.until(tr, 0.78)
            fastest = dr_dots[int(np.argmin(DR_TIMES))]
            self.play(Indicate(fastest, color=EMPH, scale_factor=2.0), run_time=1.2)
        self.wait(1.0)
        end_act(self)

    # ------------------------------------------------------------------------------------- act 3: identification
    def identify(self):
        log = block("5 s of the failed run", EMPH, width=3.6, height=0.8).move_to([-4.3, 1.6, 0])
        sim = block("simulator, guessed physics", INK, width=4.2, height=0.8).move_to([0.2, 1.6, 0])
        err = block("one-step error", INK, width=3.0, height=0.8).move_to([4.6, 1.6, 0])
        arrows = VGroup(Arrow(log.get_right(), sim.get_left(), buff=0.1, color=MUTED, stroke_width=3),
                        Arrow(sim.get_right(), err.get_left(), buff=0.1, color=MUTED, stroke_width=3))
        with self.say("The second remedy: measure the robot. Take five seconds of the failed run. From every logged "
                      "state, let the simulator, with guessed physics, predict the next one, and search for the "
                      "physics with the smallest error.") as tr:
            self.play(FadeIn(log), run_time=0.8)
            self.until(tr, 0.4)
            self.play(GrowArrow(arrows[0]), FadeIn(sim), run_time=1.0)
            self.until(tr, 0.7)
            self.play(GrowArrow(arrows[1]), FadeIn(err), run_time=1.0)
        top = max(e for _, e in FITS.values())
        bars = VGroup()
        for d, (_, e) in FITS.items():
            h = 2.2 * e / top
            bar = Rectangle(width=0.6, height=h).set_fill(EMPH if d == BEST_DELAY else MUTED, 0.7).set_stroke(width=0)
            bar.move_to([-5.0 + 0.9 * d, -2.4 + h / 2, 0])
            bars.add(bar)
        base = Line([-5.5, -2.4, 0], [-0.9, -2.4, 0], color=MUTED, stroke_width=2)
        ticks = VGroup(*[T(str(d), size=26, color=MUTED).next_to(bars[d], DOWN, buff=0.12).set_y(-2.65)
                         for d in FITS])
        bars_tag = label("delay tried (steps)", size=26).next_to(ticks, DOWN, buff=0.1)
        bars_title = T("error of the best fit", size=28).move_to([-3.2, 0.35, 0])
        rows = [("pole length", f"{FOUND[0]:.3f} m", f"{REAL['l']:.3f} m"),
                ("pole mass", f"{FOUND[1]:.3f} kg", f"{REAL['mp']:.3f} kg"),
                ("motor", f"{FOUND[2]:.3f}", f"{REAL['gain']:.3f}"),
                ("delay", f"{BEST_DELAY} steps", f"{REAL['delay']} steps")]
        table = VGroup(*[VGroup(T(a, size=28), T(b, size=28, color=EST_C), T(c, size=28, color=REF_C))
                         for a, b, c in rows])
        columns = (0.6, 4.05, 5.6)                                       # left edge of the names; centres of values
        for k, r in enumerate(table):
            y = -0.75 - 0.55 * k
            r[0].move_to([columns[0], y, 0], aligned_edge=LEFT)
            r[1].move_to([columns[1], y, 0])
            r[2].move_to([columns[2], y, 0])
        head = VGroup(T("found", size=26, color=EST_C).move_to([columns[1], -0.2, 0]),
                      T("true", size=26, color=REF_C).move_to([columns[2], -0.2, 0]))
        assert table[0][0].get_right()[0] < table[0][1].get_left()[0] - 0.3      # names clear of the values
        inside(bars, ticks, bars_tag, bars_title, table, head)
        with self.say("The delay is a whole number, so try each one. The right delay gives by far the smallest error, "
                      "and with it the pole's length and mass and the motor's strength come back to within a few "
                      "thousandths.") as tr:
            self.play(FadeIn(base), FadeIn(bars_title), FadeIn(ticks), FadeIn(bars_tag),
                      LaggedStart(*[GrowFromEdge(b, DOWN) for b in bars], lag_ratio=0.2), run_time=2.0)
            self.play(Indicate(bars[BEST_DELAY], color=EMPH, scale_factor=1.2), run_time=1.0)
            self.until(tr, 0.5)
            self.play(FadeIn(head), LaggedStart(*[FadeIn(r) for r in table], lag_ratio=0.3), run_time=2.0)
        self.wait(1.0)
        end_act(self)

    # ------------------------------------------------------------------------------------- act 4: teacher, student
    def teacher_student(self):
        hist = VGroup(*[Rectangle(width=1.4, height=0.12).set_fill(INK, 0.15 + 0.03 * k).set_stroke(MUTED, 1)
                        for k in range(16)]).arrange(DOWN, buff=0.03).move_to([-5.2, 0.6, 0])
        hist_tag = VGroup(label("last 16 steps:", size=26), label("seen and sent", size=26))
        hist_tag.arrange(DOWN, buff=0.08).next_to(hist, DOWN, buff=0.2)
        student = block("student", LEARN_C, width=2.0, height=0.8).move_to([-2.6, 0.6, 0])
        estimate = block("pole, motor, delay", EST_C, width=3.0, height=0.8).move_to([0.6, 0.6, 0])
        teacher = block("teacher", LEARN_C, width=2.0, height=0.8).move_to([3.7, 0.6, 0])
        push = block("push", F_C, width=1.3, height=0.8).move_to([5.75, 0.6, 0])
        state = label("the state", size=26).move_to([3.7, 2.2, 0])
        arrows = VGroup(Arrow(hist.get_right(), student.get_left(), buff=0.1, color=MUTED, stroke_width=3),
                        Arrow(student.get_right(), estimate.get_left(), buff=0.1, color=MUTED, stroke_width=3),
                        Arrow(estimate.get_right(), teacher.get_left(), buff=0.1, color=MUTED, stroke_width=3),
                        Arrow(teacher.get_right(), push.get_left(), buff=0.08, color=MUTED, stroke_width=3),
                        Arrow(state.get_bottom(), teacher.get_top(), buff=0.1, color=MUTED, stroke_width=3))
        truth = label("in training: the true physics", size=26, color=REF_C).next_to(estimate, UP, buff=0.35)
        inside(hist, hist_tag, student, estimate, teacher, push, state, truth)
        with self.say("The third remedy: let the policy find out which robot it is on. First a teacher is trained "
                      "across many robots, told each one's physics.") as tr:
            self.play(FadeIn(teacher), FadeIn(state), GrowArrow(arrows[4]), FadeIn(push), GrowArrow(arrows[3]),
                      run_time=1.2)
            self.until(tr, 0.6)
            self.play(FadeIn(truth), FadeIn(estimate), GrowArrow(arrows[2]), run_time=1.2)
        with self.say("A real robot does not say what its physics are, but its recent past does. A student network "
                      "reads the last sixteen steps and estimates them, and the teacher acts on the estimate.") as tr:
            self.play(FadeOut(truth), FadeIn(hist), FadeIn(hist_tag), run_time=1.0)
            self.until(tr, 0.45)
            self.play(GrowArrow(arrows[0]), FadeIn(student), GrowArrow(arrows[1]), run_time=1.2)
            self.play(Indicate(estimate, color=EST_C, scale_factor=1.08), run_time=1.0)
        diagram = VGroup(hist, hist_tag, student, estimate, teacher, push, state, arrows)
        # the estimate converging: gain and length on a robot with a 1 m pole, 60 % motor, two steps late
        t = 0.02 * np.arange(1, len(EST) + 1)
        plots = VGroup()
        for k, (name, values, true, rng_) in enumerate([("motor", EST_GAIN, LONG_WEAK["gain"], WIDE["gain"]),
                                                        ("pole length (m)", EST_L, LONG_WEAK["l"], WIDE["l"])]):
            ax = Axes(x_range=[0, 2.0, 0.5], y_range=[rng_[0], rng_[1], 0.3], x_length=4.2, y_length=2.0, tips=False,
                      axis_config={"color": MUTED, "stroke_width": 2, "include_ticks": False})
            ax.move_to([-3.4 + 6.4 * k, -2.0, 0])
            line = DashedLine(ax.c2p(0, true), ax.c2p(2.0, true), color=REF_C, stroke_width=2)
            est = ax.plot_line_graph(t, values, add_vertex_dots=False, line_color=EST_C, stroke_width=4)
            name_tag = label(name, size=26).next_to(ax, UP, buff=0.12).align_to(ax, RIGHT)   # clear of the history's tag
            t_tags = VGroup(*[T(s, size=26, color=MUTED).next_to(ax.c2p(v, rng_[0]), DOWN, buff=0.1)
                              for v, s in ((0, "0"), (2.0, "2 s"))],
                            T(f"{true:g}", size=26, color=REF_C).next_to(ax.c2p(0, true), LEFT, buff=0.12))
            plots.add(VGroup(ax, line, est, name_tag, t_tags))
        inside(plots)
        with self.say("On a robot with a long pole and a weak, late motor, the student reads the motor's strength "
                      "within a tenth of a second and the pole's length within a quarter, during the first hard "
                      "pushes.") as tr:
            self.play(diagram.animate.shift(0.85 * UP), run_time=1.0)
            self.play(*[FadeIn(VGroup(p[0], p[1], p[3], p[4])) for p in plots], run_time=0.8)
            self.play(*[Create(p[2]) for p in plots], run_time=max(1.0, tr.get_remaining_duration() - 0.3))
        self.wait(0.5)
        end_act(self)
        # the wide family, over seeds
        ax = Axes(x_range=[0, 3, 1], y_range=[0, 1.0, 0.5], x_length=7.2, y_length=3.6, tips=False,
                  axis_config={"color": MUTED, "stroke_width": 2, "include_ticks": False}).move_to([-1.0, -0.4, 0])
        groups = [("randomised", WIDE_SEEDS, MUTED), ("teacher", TEACHER_SEEDS, LEARN_C), ("student", STUDENT_SEEDS, EST_C)]
        bars = VGroup()
        for g, (name, values, colour) in enumerate(groups):
            for s, v in enumerate(values):
                x = 0.5 + s + (g - 1) * 0.26
                bar = Rectangle(width=0.22, height=ax.y_length * v).set_fill(colour, 0.85).set_stroke(width=0)
                bar.move_to(ax.c2p(x, 0), aligned_edge=DOWN)
                bars.add(bar)
        seed_tags = VGroup(*[T(f"seed {s}", size=26, color=MUTED).next_to(ax.c2p(0.5 + s, 0), DOWN, buff=0.15)
                             for s in range(3)])
        y_ticks = VGroup(*[T(s, size=26, color=MUTED).next_to(ax.c2p(0, v), LEFT, buff=0.12) for v, s in ((0, "0"), (1, "1"))])
        keys = VGroup(*[VGroup(Square(0.25).set_fill(c, 0.85).set_stroke(width=0), label(n, size=26, color=c))
                        .arrange(RIGHT, buff=0.15) for n, _, c in groups]).arrange(DOWN, aligned_edge=LEFT, buff=0.2)
        keys.move_to([3.1, 0.6, 0], aligned_edge=LEFT)
        title = T("success on 400 robots of a much wider family", size=30).next_to(ax, UP, buff=0.3)
        family = VGroup(label("motors ×0.3 to ×1.5", size=26), label("poles 0.3 to 1.2 m", size=26))
        family.arrange(DOWN, aligned_edge=LEFT, buff=0.1).next_to(keys, DOWN, buff=0.4).align_to(keys, LEFT)
        inside(ax, bars, seed_tags, y_ticks, keys, title, family)
        with self.say("On a much wider family of robots, three trainings of each: the teacher beat randomisation on "
                      "every seed, by seven and a half points on one and over forty on the other two, and the "
                      "student came within a few points of its teacher. Randomisation alone was a lottery.") as tr:
            self.play(FadeIn(ax), FadeIn(title), FadeIn(seed_tags), FadeIn(y_ticks), FadeIn(keys), FadeIn(family),
                      run_time=1.0)
            self.play(LaggedStart(*[GrowFromEdge(b, DOWN) for b in bars[3:6]], lag_ratio=0.2), run_time=1.0)
            self.play(LaggedStart(*[GrowFromEdge(b, DOWN) for b in bars[0:3]], lag_ratio=0.2), run_time=1.0)
            self.until(tr, 0.62)
            self.play(LaggedStart(*[GrowFromEdge(b, DOWN) for b in bars[6:9]], lag_ratio=0.2), run_time=1.0)
            self.until(tr, 0.85)
            self.play(Indicate(bars[0:3], color=EMPH, scale_factor=1.05), run_time=1.2)
        self.wait(1.0)
        end_act(self)

    # ------------------------------------------------------------------------------------- act 5: the walker
    def walker(self):
        height = 2.6
        left = picture(WALK_NOM[0], height).move_to([-3.3, 1.2, 0])
        right = picture(WALK_DR[0], height).move_to([3.3, 1.2, 0])
        left_tag = label("trained in the nominal world", size=26).next_to(left, UP, buff=0.12)
        right_tag = label("randomised", size=26, color=LEARN_C).next_to(right, UP, buff=0.12)
        robot = label("both robots: commands two steps (16 ms) late", size=26).move_to([0, -0.35, 0])
        ranges = VGroup(label("mass ×0.85 to ×1.15", size=26, color=LEARN_C),
                        label("friction 0.7 to 1.3", size=26, color=LEARN_C),
                        label("motors ×0.9 to ×1.1", size=26, color=LEARN_C),
                        label("delay 0 to 2 steps", size=26, color=LEARN_C)).arrange(DOWN, buff=0.12)
        ranges.next_to(right, DOWN, buff=0.3)                            # under the randomised walker
        inside(left, right, left_tag, right_tag, robot, ranges)
        with self.say("The same story on legs. Part fourteen's walker was trained in the nominal world; a copy of it "
                      "was trained further on randomised mass, friction, motors and delay. Give both two steps of "
                      "delay.") as tr:
            self.play(FadeIn(left), FadeIn(left_tag), run_time=1.0)
            self.until(tr, 0.35)                                         # "a copy of it was trained further"
            self.play(FadeIn(right), FadeIn(right_tag), run_time=1.0)
            self.play(LaggedStart(*[FadeIn(r, shift=0.1 * RIGHT) for r in ranges], lag_ratio=0.3), run_time=1.6)
            self.until(tr, 0.8)
            self.play(FadeOut(ranges), FadeIn(robot), run_time=0.8)
            self.wait(max(0.1, tr.get_remaining_duration()))
        frames = min(len(WALK_NOM), len(WALK_DR))
        with self.say("The original stumbles and falls. The randomised one walks on.") as tr:
            span = max(3.0, tr.get_remaining_duration())
            for k in range(1, frames):
                new_left = picture(WALK_NOM[k], height).move_to(left)
                new_right = picture(WALK_DR[k], height).move_to(right)
                self.remove(left, right)
                self.add(new_left, new_right)
                left, right = new_left, new_right
                self.wait(span / (frames - 1))
        rows = [("one change at a time (worst)", max(TABLE[r]["nominal"]["falls"] for r in _single),
                 max(TABLE[r]["randomised"]["falls"] for r in _single)),
                ("two steps of delay", _d2["nominal"]["falls"], _d2["randomised"]["falls"]),
                ("heavier, slipperier, weaker", _comb["nominal"]["falls"], _comb["randomised"]["falls"])]
        table = VGroup()
        for name, a, b in rows:
            row = VGroup(T(name, size=28), T(pct(a), size=28, color=MUTED), T(pct(b), size=28, color=LEARN_C))
            table.add(row)
        columns = (0.5, 2.5)                                             # x of the two columns of falls
        for k, r in enumerate(table):
            y = -1.75 - 0.5 * k
            r[0].move_to([-6.2, y, 0], aligned_edge=LEFT)
            r[1].move_to([columns[0], y, 0])
            r[2].move_to([columns[1], y, 0])
        head = VGroup(label("falls in 100 episodes", size=26).move_to([sum(columns) / 2, -0.85, 0]),
                      label("original", size=26).move_to([columns[0], -1.25, 0]),
                      label("randomised", size=26, color=LEARN_C).move_to([columns[1], -1.25, 0]))
        cost = VGroup(label("energy per metre", size=26, color=EMPH),
                      label(f"+{100 * COT_RISE:.0f}%", size=26, color=EMPH)).arrange(DOWN, buff=0.1)
        cost.move_to([3.85, -2.25, 0], aligned_edge=LEFT)
        inside(table, head, cost)
        with self.say("Over a hundred episodes each: with two steps of delay the original falls in ninety nine, the "
                      "randomised one in none. On the heavier, slipperier, weaker robot, every time against about "
                      "half.") as tr:
            self.play(FadeOut(robot), FadeIn(head), FadeIn(table[1]), run_time=1.0)
            self.until(tr, 0.55)
            self.play(FadeIn(table[2]), run_time=1.0)
        with self.say("On any single change it bought nothing: the original already coped. The price was about ten "
                      "percent more energy per metre.") as tr:
            self.play(FadeIn(table[0]), run_time=1.0)
            self.until(tr, 0.6)
            self.play(FadeIn(cost), run_time=1.0)
        drawn = VGroup(label("drawn in training:", size=26), label("delay 2: 1 in 3", size=26, color=EMPH),
                       label("corner: 1 in 1,000", size=26, color=EMPH)).arrange(DOWN, aligned_edge=LEFT, buff=0.1)
        drawn.move_to([3.6, -2.25, 0], aligned_edge=LEFT)
        inside(drawn)
        with self.say("That hard robot lies inside the training ranges, but a random draw lands in that corner about "
                      "once in a thousand. Randomisation makes a policy robust to what it often meets.") as tr:
            self.play(Indicate(table[2], color=EMPH, scale_factor=1.05), run_time=1.2)
            self.play(FadeOut(cost), FadeIn(drawn[0]), FadeIn(drawn[2]), run_time=1.0)      # "once in a thousand"
            self.until(tr, 0.7)                                                             # "what it often meets"
            self.play(FadeIn(drawn[1]), Indicate(table[1], color=EMPH, scale_factor=1.05), run_time=1.2)
            self.wait(max(0.1, tr.get_remaining_duration()))
        self.wait(0.6)
        end_act(self)
