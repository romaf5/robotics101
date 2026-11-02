"""Part 14 - RL for robots.

Hook: Part 9's MPPI simulated 256 futures before every decision, with the equations in hand; take them away and give
the robot only a score: can trial and error teach it?  Act 1: 128 of the 256 cart-poles of training, practising
with one policy, stepped together; the swing-up reward; test runs of the policy after 100,000 steps of PPO (every
cart drives off its rail), after 300,000 (the poles spin) and after 1.5 million (every pole swings up once and
stays).  Act 2: one round of PPO (collect, advantages, update) and the rule for episode ends: after a failure the
future is worth zero, after a time limit the value of the state reached stands in for it; the value targets of both,
computed by GAE.  Act 3: the walker and the
reward as its specification: velocity only (a bounding run on a stiff leg), the walking reward alone, the walking
reward with a symmetry loss in training (a walk), and where the walk's reward goes.  Act 4: PD targets instead of
torques: a cheaper walk with lower feet, but not a smoother one.  Takeaway, then the loop with plan and control lit.

Every picture and number is computed at render time: the cart-pole is trained here with the notebook's settings
(PPO, 256 environments, seed 0, two threads), the walkers are the shipped checkpoints, run and rendered by MuJoCo, and
their measures are read from the files or measured here.  The facts the narration states in words are asserted below.
"""
from style import *
import copy
import torch
from r101.envs.cartpole import BatchedCartPole
from r101.learn import hub
from r101.learn.ppo import ActorCritic, RunningNorm, gae, ppo_train
from r101.learn.adapt import ppo_policy
from r101.dynamics import cartpole_dynamics
from r101.optimal import discretize, mppi, quadratic_cost
from r101.envs.walker import VecWalker, make_walker

torch.set_num_threads(2)                               # as the notebook: seeded runs depend a little on the threads

# ---- Hook: Part 9's MPPI (256 samples, a horizon of 1 s, noise 4 N, temperature 1) a third of a second into a
# swing-up from hanging, and the 256 futures it samples for its next decision
_F = discretize(cartpole_dynamics, 0.02)
_step = lambda x, u: _F(x, u[..., 0])
_upright = np.zeros(4)
_cost = lambda X, U: quadratic_cost(X, U, np.diag([1.0, 10.0, 0.1, 0.1]), np.array([[0.01]]),
                                    np.diag([10.0, 100.0, 1.0, 1.0]), _upright, angle_indices=(1,))
X_NOW, _plan, _rng = np.array([0.0, np.pi, 0.0, 0.0]), np.zeros((50, 1)), np.random.default_rng(1)
for _ in range(18):                                    # the receding-horizon loop of Part 9, 18 steps of 0.02 s
    _plan = mppi(_step, _cost, X_NOW, _plan, 256, 4.0, 1.0, _rng, u_limit=20.0)[0]
    X_NOW, _plan = _step(X_NOW, _plan[0]), np.vstack([_plan[1:], _plan[-1:]])
_, FAN = mppi(_step, _cost, X_NOW, _plan, 256, 4.0, 1.0, np.random.default_rng(2), u_limit=20.0)
FUTURES = FAN["X"]                                     # (256, 51, 4)
assert FUTURES.shape == (256, 51, 4)                   # "two hundred and fifty six futures" of 50 steps of 0.02 s
POLE = 0.5                                             # m, the pole length of every cart-pole here


# ---- Act 1: train the swing-up as the notebook does, keeping the policy at 100,000 and 300,000 steps, and the
# first seconds of what the first `show` of the copies in training did (their observations [p, cos, sin])
class Snapshots:
    """A vectorised environment that passes every call through, keeps copies of the policy at the given steps, and
    records the observations of its first `show` environments over the first `keep` steps (and the reset before)."""

    def __init__(self, env, model, obs_norm, at, keep=0, show=0):
        self.env, self.model, self.obs_norm, self.at = env, model, obs_norm, sorted(at)
        self.steps, self.saved = 0, []
        self.keep, self.show, self.practice = keep, show, []

    def __getattr__(self, name):
        return getattr(self.env, name)

    def reset(self, env_ids=None):
        obs = self.env.reset(env_ids)
        if not self.practice and self.keep:
            self.practice.append(obs[:self.show, :3].clone())
        return obs

    def step(self, action):
        while self.at and self.steps >= self.at[0]:
            self.saved.append((self.steps, copy.deepcopy(self.model), copy.deepcopy(self.obs_norm)))
            self.at.pop(0)
        self.steps += self.env.n
        out = self.env.step(action)
        if len(self.practice) <= self.keep:     # what the copies do while they practise (a reset one starts again)
            self.practice.append(out[0][:self.show, :3].clone())
        return out


torch.manual_seed(0)
np.random.seed(0)
import random  # noqa: E402
random.seed(0)                                         # seed_everything(0), as the notebook's cell
N_GRID = 128                                           # "a hundred and twenty eight of them"
_model, _norm = ActorCritic(5, 1), RunningNorm(5)
_env = Snapshots(BatchedCartPole(256, task="swingup", seed=0), _model, _norm, [100_000, 300_000], keep=500,
                 show=N_GRID)
_model, _norm, SWING_LOG = ppo_train(_env, 1_500_000, lr=1e-3, seed=0, model=_model, obs_norm=_norm)
STAGES = [(s, m, n) for s, m, n in _env.saved] + [(SWING_LOG["steps"][-1], _model, _norm)]
PRACTICE = torch.stack(_env.practice).numpy()          # (501, 128, 3): the first 10 s of 128 of the 256 copies
assert PRACTICE.shape == (501, N_GRID, 3) and _env.n == 256    # "128 of the 256 copies in training"


@torch.no_grad()
def swing_trace(model, obs_norm, n=N_GRID, seed=12345):
    """Observations (251, n, 5) of one episode in each of n hanging cart-poles under the mean action, each frozen
    once its cart has left the rail; also whether it left the rail, whether it was held up for the last 50 steps,
    and the turns its pole made (as the notebook's swingup_report)."""
    env = BatchedCartPole(n, task="swingup", seed=seed)
    obs = env.reset()
    policy = ppo_policy(model, obs_norm)
    trace, crashed, left_at = [obs], torch.zeros(n, dtype=torch.bool), np.full(n, -1)
    for t in range(env.episode_steps):
        obs, _, terminated, truncated, info = env.step(policy(obs, env))
        reached = torch.where((terminated | truncated)[:, None], info["final_obs"], obs)
        trace.append(torch.where(crashed[:, None], trace[-1], reached))
        left_at[(terminated & ~crashed).numpy()] = t + 1
        crashed |= terminated
    trace = torch.stack(trace).numpy()
    angle = np.arctan2(trace[..., 2], trace[..., 1])
    held = (np.abs(angle[-50:]) < 0.2).all(0) & ~crashed.numpy()
    turns = np.abs(np.unwrap(angle, axis=0)[-1] - angle[0]) / (2 * np.pi)
    return {"trace": trace, "crashed": crashed.numpy(), "held": held, "turns": turns, "left_at": left_at}


TRACES = [swing_trace(m, n) for _, m, n in STAGES]
assert [s for s, _, _ in STAGES][:2] == [100_096, 300_032]          # the first rollouts at or past 100k and 300k
assert TRACES[0]["crashed"].all()                                    # "every cart drives off the end of its rail"
LEFT_A = TRACES[0]["left_at"]                                        # the step at which each cart left its rail
assert LEFT_A.max() - LEFT_A.min() <= 10 and LEFT_A.max() <= 95      # all within 0.2 s: shown in one half-speed run
assert not TRACES[1]["crashed"].any() and np.median(TRACES[1]["turns"]) >= 3   # "the poles spin round and round"
assert TRACES[2]["held"].all() and np.allclose(np.median(TRACES[2]["turns"]), 0.5, atol=0.05)   # "swings up once"
assert SWING_LOG["steps"][-1] >= 1_500_000                           # "one and a half million steps"

# ---- Act 2: value targets of a reward of 1 per step, gamma 0.9, an exact critic (V = 10), an end every fifth step
_ones, _exact = torch.ones(10, 1), torch.full((10, 1), 10.0)
_ends = torch.zeros(10, 1, dtype=torch.bool)
_ends[4::5] = True
CLOCK = gae(_ones, _exact, _exact, torch.zeros_like(_ends), _ends, gamma=0.9, lam=1.0)[1][:, 0].numpy()
FAIL = gae(_ones, _exact, _exact, _ends, torch.zeros_like(_ends), gamma=0.9, lam=1.0)[1][:, 0].numpy()
assert np.allclose(CLOCK, 10.0)                                      # "here ten when cut by the clock"
assert np.isclose(FAIL[4], 1.0) and np.isclose(FAIL.min(), 1.0)      # "as little as one when ... in failure"

# ---- Act 3 and 4: the walkers, their stored measures, and frames rendered here
WALK = hub.load_ppo("walker_nominal.pt")
FAST = hub.load_ppo("walker_velocity_only.pt")
PD = hub.load_ppo("walker_pd.pt")
LIMP = hub.load_ppo("walker_no_symmetry.pt")
W_M, V_M, P_M, L_M = WALK[3], FAST[3], PD[3], LIMP[3]
assert 3.5 < V_M["speed"] < 4.5 and V_M["flight"] > 0.5             # "about four metres a second, in the air most"
assert V_M["reach_right"] < 0 and V_M["step_ratio"] < 0.1            # "one leg a stiff pole"
assert WALK[2]["command_speed"] == 1.2                                # "a speed of one point two metres a second"
assert W_M["step_ratio"] >= 0.8 and min(W_M["reach_right"], W_M["reach_left"]) > 0   # "both legs walk"
assert 0.6 < P_M["cot"] / W_M["cot"] < 0.72                           # "about two thirds of the energy per metre"
assert P_M["clearance"] < 0.06 < W_M["clearance"]                     # "the feet barely lifting"
assert P_M["torque_change"] > W_M["torque_change"]                    # "its torques change more"
assert WALK[2]["ppo"]["mirror_coef"] > 0 and FAST[2]["ppo"]["mirror_coef"] == 0
W_WEIGHTS, V_WEIGHTS = WALK[2]["reward_weights"], FAST[2]["reward_weights"]
TERMS = ("forward", "speed", "alive", "effort", "flight", "upright", "clock")
PENALTY_TERMS = ("effort", "flight", "upright")                       # terms the reward subtracts
assert [TERMS[k] for k in (1, 2, 3, 5, 6)] == ["speed", "alive", "effort", "upright", "clock"]   # the rows named
_terms = VecWalker(1, reward_weights=W_WEIGHTS).reward(np.ones(1), np.ones(1, bool), np.full(1, 0.3),
                                                      np.full((1, 6), 20.0), np.zeros((1, 2), bool), np.zeros(1))[1]
assert all((_terms[k][0] < 0) == (k in PENALTY_TERMS) for k in TERMS if W_WEIGHTS[k])   # the dials' minus signs


def walker_frames(policy, seconds=3.2, start=150, every=5, size=(560, 296)):
    """Frames of one walker (the evaluation starts' first) under the deterministic policy, every `every` control
    steps from step `start` (5 steps of 8 ms: 25 frames a second is real time); and whether it fell meanwhile."""
    model, obs_norm, config = policy[:3]
    env = make_walker(config, 1, seed=777_777)
    obs, frames, fell = env.reset(), [], False
    for t in range(start + int(round(seconds / env.dt))):
        obs, _, terminated, _, _ = env.step(model.act(obs_norm(torch.as_tensor(obs)), deterministic=True)[0].numpy())
        fell |= bool(terminated[0])
        if t >= start and (t - start) % every == 0:
            frames.append(env.render(0, *size))
    return frames, fell


FRAMES = {name: walker_frames(p) for name, p in [("fast", FAST), ("walk", WALK), ("pd", PD), ("limp", LIMP)]}
assert 1.0 < L_M["speed"] < 1.4                                        # "it walks at the right speed"
assert L_M["step_ratio"] < 0.5 and L_M["no_fall"] >= 0.9               # "but it limps: one leg does the stepping"
assert min(L_M["reach_right"], L_M["reach_left"]) < 0                  # "the other foot never gets ahead of the hip"
assert LIMP[2]["ppo"]["mirror_coef"] == 0 and LIMP[2]["reward_weights"] == W_WEIGHTS   # "that reward alone"
assert not any(fell for _, fell in FRAMES.values())                   # every clip shows a walker that stays up


def term_shares(policy, n=20, seed=777_777):
    """Each weighted reward term summed over one episode in each of n walkers, as a share of the total return."""
    model, obs_norm, config = policy[:3]
    env = make_walker(config, n, seed=seed)
    obs, running, sums = env.reset(), np.ones(n, dtype=bool), {}
    for _ in range(config["episode_steps"]):
        obs, _, terminated, truncated, _ = env.step(
            model.act(obs_norm(torch.as_tensor(obs)), deterministic=True)[0].numpy())
        for k, v in env.last_terms.items():
            sums[k] = sums.get(k, 0.0) + float(v[running].sum())
        running &= ~(terminated | truncated)
    total = sum(sums.values())
    return {k: v / total for k, v in sums.items()}


SHARES = term_shares(WALK)
PENALTIES = SHARES["effort"] + SHARES["flight"] + SHARES["upright"]
assert 0.6 < SHARES["speed"] < 0.72                                    # "two thirds of this walk's reward"
assert SHARES["alive"] + SHARES["clock"] > 0.3                         # "staying up and the clock pay most of the rest"
assert -0.02 < PENALTIES < -0.005                                      # "the penalties together cost about one percent"


def pct(x):
    return f"{100 * x:.0f}%"


def signed(x, places):
    """x with its sign, a true minus sign for a negative number: +67, \u22121.2."""
    return f"{x:+.{places}f}".replace("-", "\u2212")


def inside(*mobs):
    """Assert that every mobject lies in the safe area (|x| <= 6.6, |y| <= 3.5)."""
    for m in mobs:
        assert m.get_left()[0] >= -6.6 and m.get_right()[0] <= 6.6, (m, m.get_left(), m.get_right())
        assert m.get_bottom()[1] >= -3.5 and m.get_top()[1] <= 3.5, (m, m.get_bottom(), m.get_top())
    return mobs[0]


# ------------------------------------------------------------------------------------------------- drawing helpers
def cartpole(p, cos_t, sin_t, at, scale, color=LINK_C, pole_color=Q_C, width=4, opacity=1.0):
    """A cart-pole drawn at screen point `at` (the rail's centre), `scale` screen units per metre: a cart and a pole
    (theta = 0 upright, positive leaning to the left)."""
    base = np.asarray(at, dtype=float) + np.array([scale * p, 0, 0])
    cart = Line(base + [-0.15 * scale, 0, 0], base + [0.15 * scale, 0, 0], color=color, stroke_width=3 * width,
                stroke_opacity=opacity)
    tip = base + scale * POLE * np.array([-sin_t, cos_t, 0])
    pole = Line(base, tip, color=pole_color, stroke_width=width, stroke_opacity=opacity)
    return VGroup(cart, pole)


def picture(array, height):
    image = ImageMobject(array)
    image.scale_to_fit_height(height)
    return image


def player(frames, height):
    """An image that shows frames[k]; `show(m, alpha)` picks the frame for a fraction alpha of the clip."""
    rgba = [np.dstack([f, np.full(f.shape[:2], 255, np.uint8)]) for f in frames]
    image = picture(rgba[0], height)

    def show(m, alpha):
        k = min(len(rgba) - 1, int(alpha * (len(rgba) - 1) + 0.5))
        m.pixel_array = rgba[k]
        m.orig_alpha_pixel_array = rgba[k][:, :, 3].copy()
    image.show = show
    image.frames = len(rgba)
    return image


def keep_playing(image, fps=25):
    """Give a player an updater that runs its clip on in real time, round and round, under whatever else plays (and
    through waits); remove it with image.clear_updaters()."""
    image.clock = 0.0

    def tick(m, dt):
        m.clock += dt
        m.show(m, (m.clock * fps) % (m.frames - 1) / (m.frames - 1))
    image.add_updater(tick)
    return image


def block(text, color=INK, width=3.0, height=0.9, size=30):
    frame = RoundedRectangle(corner_radius=0.12, width=width, height=height).set_stroke(color, 3).set_fill(color, 0.12)
    return VGroup(frame, fit(T(text, size=size, color=color), width - 0.3).move_to(frame))


def dials(weights, at, length=2.6, color=EMPH):
    """The reward's weights as horizontal bars (upright's 5.0 the longest), with their names and values; the weights of
    the three penalties (the reward subtracts their terms) in the penalty colour and with a minus sign."""
    rows = VGroup()
    for i, name in enumerate(TERMS):
        y = at[1] - 0.48 * i
        w = float(weights.get(name, 0.0))
        cost = w and name in PENALTY_TERMS
        tag = T(name, size=28, color=INK if w else MUTED).move_to([at[0], y, 0], aligned_edge=RIGHT)
        bar = Rectangle(width=max(0.02, length * w / 5.0), height=0.28, stroke_width=0)
        bar.set_fill((F_C if cost else color) if w else FAINT, 0.9).move_to([at[0] + 0.2, y, 0], aligned_edge=LEFT)
        value = T(f"\u2212{w:g}" if cost else f"{w:g}", size=26, color=INK if w else MUTED)
        value.next_to(bar, RIGHT, buff=0.15)
        rows.add(VGroup(tag, bar, value))
    return rows


class Part14(R101Scene):
    def construct(self):
        title_card(self, 14)
        self.hook()
        self.practice()
        self.loop()
        self.reward()
        self.pd_targets()
        end_act(self)
        with self.say("Reinforcement learning works for robots because simulation is cheap. And the robot does "
                      "exactly what its reward and its training ask for, nothing more.") as tr:
            takeaway(self, "The robot does what reward and training ask, no more.", keep=[self.header],
                     hold=max(2.0, tr.duration - 1.2))
        with self.say("These policies fill the plan and control boxes, handed the simulator's true state. Next: what "
                      "happens when the real robot is not the simulator."):
            loop_outro(self, 14)

    def until(self, tr, fraction):
        """Wait until about `fraction` of the current narration line has been spoken (by its word count)."""
        elapsed = tr.duration - tr.get_remaining_duration()
        if fraction * tr.duration - elapsed > 0.05:
            self.wait(fraction * tr.duration - elapsed)

    # ------------------------------------------------------------------------------------------------- hook
    def hook(self):
        tip_x = FUTURES[..., 0] - POLE * np.sin(FUTURES[..., 1])         # m: where the tips go, and the carts
        lo, hi = min(tip_x.min(), FUTURES[..., 0].min()) - 0.2, max(tip_x.max(), FUTURES[..., 0].max()) + 0.2
        scale = min(2.0, 6.8 / (hi - lo))                                # the fan fits in x from -6.3 to 0.5
        at = np.array([-2.9 - scale * (lo + hi) / 2, -0.4, 0])
        rail = Line(at + [scale * lo, 0, 0], at + [scale * hi, 0, 0], color=MUTED, stroke_width=3)
        hanging = cartpole(X_NOW[0], np.cos(X_NOW[1]), np.sin(X_NOW[1]), at, scale, width=6)
        tips = VGroup(*[VMobject(stroke_color=EST_C, stroke_width=1.5, stroke_opacity=0.45).set_points_as_corners(
            [at + scale * np.array([x[0] - POLE * np.sin(x[1]), POLE * np.cos(x[1]), 0]) for x in path])
            for path in FUTURES[::4]])                 # where the pole's tip goes in 64 of the 256 futures
        words = VGroup(T("256 simulated futures", size=36, color=EST_C), T("of one second each,", size=32),
                       T("before every decision", size=32)).arrange(DOWN, buff=0.2).move_to([3.6, 0.6, 0])
        inside(rail, words, tips)
        with self.say("Part nine swung this pole upright by simulating two hundred and fifty six futures before every "
                      "single decision, with the equations of motion in hand.") as tr:
            self.play(Create(rail), FadeIn(hanging), run_time=1.2)
            self.play(LaggedStart(*[Create(t) for t in tips], lag_ratio=0.02), FadeIn(words[0]), run_time=2.5)
            self.play(FadeIn(words[1:]), run_time=1.0)
            self.wait(max(0.1, tr.get_remaining_duration()))
        score = VGroup(T("no equations", size=34, color=MUTED), T("a score at every step", size=34, color=INK),
                       T("and many tries", size=34, color=INK)).arrange(DOWN, buff=0.2).move_to(words)
        question = fit(T("Can a score alone teach a robot to act?", size=40, color=LIT_C)).move_to([0, -2.6, 0])
        inside(question)
        with self.say("Now take the equations away. The robot only gets a score at every step, and tries again and "
                      "again. Can trial and error alone teach it to act?") as tr:
            self.play(FadeOut(tips), ReplacementTransform(words, score), run_time=1.5)
            self.until(tr, 0.65)
            self.play(Write(question), run_time=1.5)
        self.wait(1.0)
        end_act(self)

    # ------------------------------------------------------------------------------------------------- act 1
    def practice(self):
        cols, rows, cell_w, cell_h = 16, 8, 0.78, 0.62
        centres = [np.array([(k % cols - (cols - 1) / 2) * cell_w, 1.3 - (k // cols) * cell_h, 0])
                   for k in range(N_GRID)]
        half = 0.32                                                       # each small rail stands for the whole rail

        def grid(t):
            """The 128 copies after t steps of training, each on its own small rail (+-2.4 m drawn as +-0.32; the
            cart and pole drawn larger than that, at 0.6 units per metre, so that they show)."""
            return VGroup(*[VGroup(Line(c + [-half, 0, 0], c + [half, 0, 0], color=FAINT, stroke_width=1.5),
                                   cartpole(o[0] * half / 2.4 / 0.6, o[1], o[2], c, 0.6, width=2))
                            for c, o in zip(centres, PRACTICE[t])])

        small = grid(0)
        count = T("128 of the 256 copies in training: one policy, stepped together", size=32).move_to([0, 2.6, 0])
        inside(small, count)
        with self.say("Trial and error needs a lot of trials, so the robot practises in simulation, in many copies at "
                      "once. Here are a hundred and twenty eight of them, all running one policy.") as tr:
            self.play(LaggedStart(*[FadeIn(s) for s in small], lag_ratio=0.01), FadeIn(count), run_time=2.5)
            run = tr.get_remaining_duration()                             # the first seconds of training, real time
            steps = int(round(run / 0.02))
            assert steps < len(PRACTICE), (steps, len(PRACTICE))
            self.play(UpdateFromAlphaFunc(small, lambda m, a: m.become(grid(int(round(a * steps))))),
                      rate_func=linear, run_time=run)

        at, scale = np.array([0.0, -1.2, 0]), 2.0                        # one rail for all of them: 2.4 m = 4.8 units
        extent = max(float(np.abs(t["trace"][..., 0]).max()) for t in TRACES) + POLE   # m: the farthest cart or pole
        assert scale * extent <= 6.6                                     # carts that left the rail stay in view
        rail = VGroup(Line(at + [-2.4 * scale, 0, 0], at + [2.4 * scale, 0, 0], color=MUTED, stroke_width=3),
                      *[Line(at + [s * 2.4 * scale, -0.15, 0], at + [s * 2.4 * scale, 0.15, 0], color=MUTED,
                             stroke_width=3) for s in (-1, 1)])
        rail_tag = label("test runs, without exploration noise: all 128 on one rail; grey: left the rail",
                         size=26).move_to([0, -2.95, 0])
        formula = MathTex(r"r = 0.04 + 0.96 \cdot \text{upright} \cdot \text{centred} \cdot \text{gentle}",
                          font_size=40).move_to([0, 2.55, 0])
        floor = label("never below 0.04", size=28, color=EMPH).next_to(formula, DOWN, buff=0.2)
        inside(rail, rail_tag, formula)

        def overlay(stage, k):
            tr_, crashed = TRACES[stage]["trace"], TRACES[stage]["crashed"]
            return VGroup(*[cartpole(*tr_[k, i, :3], at, scale, width=2.5,
                                     pole_color=MUTED if (crashed[i] and abs(tr_[k, i, 0]) > 2.4) else Q_C,
                                     opacity=0.35) for i in range(N_GRID)])

        shown = overlay(0, 0)
        with self.say("The score is high when the pole is up and the cart is near the middle, and never below a small "
                      "floor.") as tr:
            self.play(FadeOut(count), ReplacementTransform(small, shown), Create(rail), run_time=2.0)
            self.play(Write(formula), FadeIn(rail_tag), run_time=1.5)          # the tag once the grid has gone
            self.play(FadeIn(floor), run_time=max(0.6, tr.get_remaining_duration()))
        def stage(k, tag, tr, steps=250, speed=1.0, start=0.0, extra=()):
            """Show the test runs of stage k under its tag: their first `steps` control steps of 0.02 s, played at
            `speed` times real time from about the fraction `start` of the narration line."""
            stage_tag = VGroup(T(tag, size=32, color=LEARN_C),
                               label("real time" if speed == 1 else "half speed", size=26))
            stage_tag.arrange(DOWN, buff=0.15).move_to([4.6, 0.75, 0])
            assert speed in (0.5, 1.0) and inside(stage_tag)
            self.play(*extra, FadeIn(stage_tag), shown.animate.become(overlay(k, 0)), run_time=0.8)
            self.until(tr, start)
            self.play(UpdateFromAlphaFunc(shown, lambda m, a: m.become(overlay(k, int(round(a * steps))))),
                      rate_func=linear, run_time=0.02 * steps / speed)
            self.wait(max(0.1, tr.get_remaining_duration()))
            return stage_tag

        with self.say("After a hundred thousand steps of training, the policy has learned that pushing hard swings the "
                      "pole, and every cart drives off the end of its rail.") as tr:
            # at half speed, from the start of the episodes until just after the last cart has left its rail, timed
            # so that the carts leave on "every cart drives off" (about 0.75 of the line)
            off = 0.02 * float(np.median(LEFT_A)) / 0.5
            tag = stage(0, f"after {STAGES[0][0]:,} steps", tr, steps=int(LEFT_A.max()) + 5, speed=0.5,
                        start=0.75 - off / tr.duration, extra=[FadeOut(VGroup(formula, floor))])
        self.play(FadeOut(tag), run_time=0.4)
        with self.say("After three hundred thousand, the carts stay on, and the poles spin round and round. Each turn "
                      "passes the top and earns a little. It is a trap: better than anything so far, and far from the "
                      "goal.") as tr:
            tag = stage(1, f"after {STAGES[1][0]:,} steps", tr, speed=0.5)          # the whole episode, half speed
        self.play(FadeOut(tag), run_time=0.4)
        with self.say("After one and a half million steps, every pole swings up once and stays there. No one told it "
                      "how.") as tr:
            tag = stage(2, f"after {STAGES[2][0]:,} steps", tr)
        self.wait(0.6)
        end_act(self)

    # ------------------------------------------------------------------------------------------------- act 2
    def loop(self):
        collect = block("collect", LEARN_C).move_to([-4.2, 0.4, 0])
        score = block("advantages", LEARN_C).move_to([0.0, 1.8, 0])
        update = block("update", LEARN_C).move_to([4.2, 0.4, 0])
        notes = VGroup(label("32 steps of 256 copies", size=28).next_to(collect, DOWN, buff=0.25),
                       label("backwards through each episode", size=28).next_to(score, UP, buff=0.25),
                       label("a few epochs, clipped", size=28).next_to(update, DOWN, buff=0.25))
        arrows = VGroup(CurvedArrow(collect.get_top() + [0.3, 0.05, 0], score.get_left() + [-0.05, 0, 0], angle=-0.6,
                                    color=MUTED),
                        CurvedArrow(score.get_right() + [0.05, 0, 0], update.get_top() + [-0.3, 0.05, 0], angle=-0.6,
                                    color=MUTED),
                        CurvedArrow(update.get_bottom() + [0, -1.0, 0], collect.get_bottom() + [0, -1.0, 0],
                                    angle=-0.5, color=MUTED))         # below the two notes
        inside(collect, update, notes)
        with self.say("Each round of training has three steps. Collect: every copy runs the current policy for thirty "
                      "two steps.") as tr:
            self.play(FadeIn(VGroup(collect, score, update)), run_time=1.0)
            self.until(tr, 0.45)
            self.play(Indicate(collect, color=EMPH), FadeIn(notes[0]), run_time=1.2)
        with self.say("Score: for every step, how much better than expected did things go? That is the advantage, "
                      "summed backwards through each episode.") as tr:
            self.play(Create(arrows[0]), Indicate(score, color=EMPH), run_time=1.5)
            self.play(FadeIn(notes[1]), run_time=max(0.6, tr.get_remaining_duration()))
        with self.say("Update: nudge the policy towards the better actions, but not too far, which is what PPO's "
                      "clipping is for. Then collect again with the new policy.") as tr:
            self.play(Create(arrows[1]), Indicate(update, color=EMPH), FadeIn(notes[2]), run_time=1.5)
            self.until(tr, 0.36)                                     # "but not too far": the clipped epochs
            self.play(Indicate(notes[2], color=EMPH, scale_factor=1.1), run_time=1.5)
            self.until(tr, 0.75)
            self.play(Create(arrows[2]), Indicate(collect, color=EMPH), run_time=1.5)
        self.wait(0.6)
        end_act(self)

        size, gap = 0.82, 0.12
        x0 = -(10 * size + 9 * gap) / 2 + size / 2

        def row(values, y, tag, end_color, end_text):
            boxes = VGroup(*[Square(size, color=MUTED, stroke_width=2).move_to([x0 + k * (size + gap), y, 0])
                             for k in range(10)])
            rewards = VGroup(*[T("1", size=28, color=MUTED).move_to(b) for b in boxes])
            cut = VGroup(*[DashedLine(boxes[k].get_right() + [gap / 2, 0.55, 0],
                                      boxes[k].get_right() + [gap / 2, -0.55, 0], color=end_color, stroke_width=4)
                           for k in (4, 9)])                                 # an end after every fifth step
            name = T(tag, size=30).next_to(boxes, UP, buff=0.8).align_to(boxes, LEFT)   # above the end's label
            end = label(end_text, size=26, color=end_color).next_to(cut[0], UP, buff=0.12)
            targets = VGroup(*[T(f"{v:.1f}" if v < 9.95 else "10", size=28, color=EST_C).next_to(b, DOWN, buff=0.15)
                               for v, b in zip(values, boxes)])
            return boxes, rewards, cut, name, end, targets

        top = row(CLOCK, 1.3, "episodes cut by the clock every 5 steps", MUTED, "time limit")
        bottom = row(FAIL, -1.6, "episodes ended by a failure every 5 steps", F_C, "failure")
        key = VGroup(label("in each square: the reward of the step", size=26),
                     label("below it: its value target (gamma 0.9, an exact critic)", size=26))
        key.arrange(DOWN, buff=0.1).move_to([0, -3.05, 0])
        inside(*top[:3], *bottom[:3], key)
        with self.say("One detail matters on robots. An episode can end because the robot failed, or only because the "
                      "clock ran out.") as tr:
            self.play(FadeIn(VGroup(*top[:2], top[3])), FadeIn(VGroup(*bottom[:2], bottom[3])), run_time=1.2)
            self.until(tr, 0.5)
            self.play(Create(bottom[2]), FadeIn(bottom[4]), run_time=1.0)
            self.play(Create(top[2]), FadeIn(top[4]), run_time=1.0)
        with self.say("After a failure, nothing follows: the future is worth zero. After a time limit, the robot would "
                      "have gone on earning, so the value of the state it reached stands in for the future.") as tr:
            self.play(Indicate(bottom[4], color=F_C, scale_factor=1.3), run_time=1.5)
            self.until(tr, 0.4)
            self.play(Indicate(top[4], color=EMPH, scale_factor=1.3), run_time=1.5)
            self.play(FadeIn(key), run_time=max(0.6, tr.get_remaining_duration()))
        with self.say("Get this wrong, and identical states get different targets: here ten when cut by the clock, and "
                      "as little as one when the same steps end in failure.") as tr:
            self.play(LaggedStart(*[FadeIn(t, shift=0.1 * DOWN) for t in top[5]], lag_ratio=0.1), run_time=2.0)
            self.until(tr, 0.6)
            self.play(LaggedStart(*[FadeIn(t, shift=0.1 * DOWN) for t in bottom[5]], lag_ratio=0.1), run_time=2.0)
            self.play(*[Circumscribe(bottom[5][k], color=F_C, buff=0.08) for k in (4, 9)],
                      run_time=max(0.8, tr.get_remaining_duration()))
        self.wait(1.0)
        end_act(self)

    # ------------------------------------------------------------------------------------------------- act 3
    def reward(self):
        where, height = np.array([-3.0, 0.75, 0]), 3.3
        def clip_tag(*lines):
            """Short lines under the clip: what it is and what was measured."""
            tag = VGroup(*[T(line, size=30) for line in lines]).arrange(DOWN, buff=0.12)
            return tag.next_to(where + [0, -height / 2, 0], DOWN, buff=0.25)
        dial_at = np.array([2.4, 2.3, 0])
        heading = T("reward weights", size=30, color=MUTED).move_to([3.4, 2.95, 0])
        dial = dials(V_WEIGHTS, dial_at)
        fast = player(FRAMES["fast"][0], height).move_to(where)
        fast_stats = clip_tag(f"speed only: {V_M['speed']:.1f} m/s", f"in the air {pct(V_M['flight'])} of the time")
        inside(heading, dial, fast, fast_stats)
        with self.say("The reward is the specification. This walker, simulated in MuJoCo, has six motors and is trained "
                      "with the same PPO.") as tr:
            self.play(FadeIn(fast), FadeIn(heading), FadeIn(dial), run_time=1.2)
            self.play(UpdateFromAlphaFunc(fast, fast.show), rate_func=linear, run_time=3.2)
            self.wait(max(0.1, tr.get_remaining_duration()))
        with self.say("Pay it for forward speed and nothing else, and it learns exactly that: a bounding run at about "
                      "four metres a second, in the air most of the time, one leg a stiff pole.") as tr:
            self.play(Indicate(dial[0], color=EMPH, scale_factor=1.1), FadeIn(fast_stats), run_time=1.2)
            self.play(UpdateFromAlphaFunc(fast, fast.show), rate_func=linear, run_time=3.2)
            self.play(UpdateFromAlphaFunc(fast, fast.show), rate_func=linear,
                      run_time=max(1.0, tr.get_remaining_duration()))
        walk_dial = dials(W_WEIGHTS, dial_at)
        command = label(f"speed term: best at {WALK[2]['command_speed']} m/s", size=28).move_to([3.4, -1.2, 0])
        inside(walk_dial, command)
        with self.say("Ask instead for a speed of one point two metres a second, for staying up, little effort, an "
                      "upright body, and feet in time with a clock.") as tr:
            self.play(FadeOut(fast_stats), FadeOut(fast), dial.animate.become(walk_dial), run_time=2.5)
            self.play(FadeIn(command), Indicate(dial[1][0], color=EMPH), run_time=1.2)      # the speed term
            for k, at in ((2, 0.44), (3, 0.555), (5, 0.65), (6, 0.8)):  # staying up, effort, upright, the clock
                self.until(tr, at)
                self.play(Indicate(dial[k][0], color=EMPH), run_time=0.7)
            self.wait(max(0.1, tr.get_remaining_duration()))
        limp = player(FRAMES["limp"][0], height).move_to(where)
        limp_stats = clip_tag("the walking reward alone", f"steps {L_M['step_length_right']:.2f} m and "
                              f"{L_M['step_length_left']:.2f} m")
        inside(limp, limp_stats)
        with self.say("Trained on that reward alone, it walks at the right speed, but it limps: one leg does the "
                      "stepping, and the other foot never gets ahead of the hip.") as tr:
            self.play(FadeIn(limp), FadeIn(limp_stats), run_time=0.8)
            self.play(UpdateFromAlphaFunc(limp, limp.show), rate_func=linear, run_time=3.2)
            self.play(UpdateFromAlphaFunc(limp, limp.show), rate_func=linear,
                      run_time=max(1.0, tr.get_remaining_duration()))
        before = Group(limp, limp_stats)
        walk = player(FRAMES["walk"][0], height).move_to(where)
        walk_stats = clip_tag("and the symmetry loss", f"steps {W_M['step_length_right']:.2f} m and "
                              f"{W_M['step_length_left']:.2f} m")
        prior = VGroup(T("symmetry loss, in training only:", size=28, color=LEARN_C),
                       MathTex(r"\mu(\text{mirror}(o))", r"\approx", r"\text{mirror}(\mu(o))", font_size=38,
                               color=LEARN_C))                       # its two sides, [1][0] and [1][2]
        prior.arrange(DOWN, buff=0.15).move_to([3.4, -2.3, 0])
        inside(walk_stats, prior)
        with self.say("Nothing in the reward says the two legs should share the work equally. A symmetry loss in "
                      "training says it: in the mirrored state, act as the mirror image of what you do now. With it, "
                      "both legs walk.") as tr:
            keep_playing(limp)                                       # the limp walks on under the first sentences
            self.play(FadeIn(prior), run_time=1.2)
            self.until(tr, 0.5)                                      # "in the mirrored state"
            self.play(Indicate(prior[1][0], color=EMPH, scale_factor=1.15), run_time=1.2)
            self.until(tr, 0.66)                                     # "the mirror image of what you do now"
            self.play(Indicate(prior[1][2], color=EMPH, scale_factor=1.15), run_time=1.2)
            self.until(tr, 0.84)                                     # "With it, both legs walk"
            limp.clear_updaters()
            self.play(FadeOut(before), FadeIn(walk), FadeIn(walk_stats), run_time=0.8)
            self.play(UpdateFromAlphaFunc(walk, walk.show), rate_func=linear,
                      run_time=max(1.5, tr.get_remaining_duration()))
        self.play(UpdateFromAlphaFunc(walk, walk.show), rate_func=linear, run_time=3.2)
        end_act(self)

        names = [("speed", SHARES["speed"]), ("alive", SHARES["alive"]), ("clock", SHARES["clock"]),
                 ("three penalties", PENALTIES)]
        chart, zero = VGroup(), -2.4                                   # the bars start at x = zero
        for i, (name, share) in enumerate(names):
            y, length = 1.3 - 0.9 * i, max(0.04, 8.0 * abs(share))
            bar = Rectangle(width=length, height=0.5, stroke_width=0).set_fill(EMPH if share > 0 else F_C, 0.9)
            bar.move_to([zero, y, 0], aligned_edge=LEFT if share > 0 else RIGHT)
            tag = T(name, size=32).move_to([zero - 0.3 - (0 if share > 0 else length), y, 0], aligned_edge=RIGHT)
            value = T(f"{signed(100 * share, 0 if abs(share) >= 0.015 else 1)}%", size=30)
            value.move_to([zero + (length if share > 0 else 0) + 0.25, y, 0], aligned_edge=LEFT)
            chart.add(VGroup(tag, bar, value))
        title = T("where the walk's reward goes (20 episodes)", size=32).move_to([0, 2.5, 0])
        inside(title, chart)
        with self.say("Two thirds of this walk's reward is the speed term. Staying up and the clock pay most of the "
                      "rest, and the penalties together cost about one percent.") as tr:
            self.play(FadeIn(title), run_time=0.8)
            for k, part in enumerate(chart):
                self.play(GrowFromEdge(part[1], LEFT if k < 3 else RIGHT), FadeIn(part[0]), FadeIn(part[2]),
                          run_time=max(0.6, (tr.get_remaining_duration() - 0.3) / (4 - k)) if k < 3 else 0.8)
            self.wait(max(0.1, tr.get_remaining_duration()))
        self.wait(1.0)
        end_act(self)

    # ------------------------------------------------------------------------------------------------- act 4
    def pd_targets(self):
        height = 2.6
        left = player(FRAMES["walk"][0], height).move_to([-3.3, 0.7, 0])
        right = player(FRAMES["pd"][0], height).move_to([3.3, 0.7, 0])
        tags = VGroup(T("torques", size=32).next_to(left, UP, buff=0.2),
                      T("targets for a PD controller", size=32).next_to(right, UP, buff=0.2))

        def stats(m, x):
            return VGroup(label(f"cost of transport {m['cot']:.2f}", size=28, color=INK),
                          label(f"swing clearance {100 * m['clearance']:.0f} cm", size=28, color=INK),
                          label(f"torque change per step {m['torque_change']:.4f}", size=28, color=INK)
                          ).arrange(DOWN, buff=0.15).move_to([x, -1.75, 0])
        left_stats, right_stats = stats(W_M, -3.3), stats(P_M, 3.3)
        inside(left, right, tags, left_stats, right_stats)
        with self.say("One more choice: what the action means. Instead of torques, the policy can send target angles "
                      "to a PD controller, as in part six.") as tr:
            self.play(FadeIn(left), FadeIn(tags[0]), run_time=1.0)
            self.until(tr, 0.4)
            self.play(FadeIn(right), FadeIn(tags[1]), run_time=1.0)
            self.play(UpdateFromAlphaFunc(left, left.show), UpdateFromAlphaFunc(right, right.show), rate_func=linear,
                      run_time=max(1.5, tr.get_remaining_duration()))
        with self.say("Same reward, same training. The walk comes out lower and cheaper: about two thirds of the energy "
                      "per metre, with the feet barely lifting.") as tr:
            self.play(FadeIn(left_stats[:2]), FadeIn(right_stats[:2]), run_time=1.0)
            self.play(UpdateFromAlphaFunc(left, left.show), UpdateFromAlphaFunc(right, right.show), rate_func=linear,
                      run_time=3.2)
            self.play(Indicate(VGroup(right_stats[0], right_stats[1]), color=EMPH, scale_factor=1.05),
                      run_time=max(0.8, tr.get_remaining_duration()))
        with self.say("But by our measures it is not smoother: its torques change more from one step to the "
                      "next.") as tr:
            self.play(FadeIn(left_stats[2]), FadeIn(right_stats[2]), run_time=1.0)
            self.play(Indicate(right_stats[2], color=EMPH, scale_factor=1.05),
                      run_time=max(0.8, tr.get_remaining_duration()))
        self.wait(1.0)
        end_act(self)
