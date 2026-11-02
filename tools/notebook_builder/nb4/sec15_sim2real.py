"""Part 15 · Sim-to-real.

The reality gap measured on the swing-up policy of Part 14 ("the real robot" is a cart-pole with other physics:
sim-to-sim), where gaps come from and the performance cliffs of one-parameter sweeps, domain randomisation trained
live and what it costs, system identification by CEM on the one-step prediction error and what a log can and cannot
identify, a teacher told the physics and a student that infers them from its last 16 steps on a wider family of
robots, and a checklist for a real deployment.
"""
from common import md, code, src, video, quiz_cells, exercise_cells

PART = 15
CELLS = []

# ------------------------------------------------------------------------------------------------------ header
CELLS.append(md(r"""
---
# Part 15 · Sim-to-real

In Part 14 PPO learned to swing the cart-pole up and hold it, in under a minute of training on a CPU. Now build
the robot. The pole you cut is longer and heavier than the one in the simulator, the motor delivers less force
than its datasheet says, and each command reaches the motor two control steps late because it passes through a
driver. Nothing about this robot is exotic; each difference is one you could plausibly miss. The policy that swung
up in every simulated episode now whirls the pole round and round and never holds it. **The difference between
the robot a policy was trained on and the robot it runs on is the reality gap**, and closing it decides whether
learned control works outside a simulator.

This Part has no hardware. "The real robot" is a second simulator with different physics, which the policy never
saw. That is how sim-to-real methods are developed and tested before they touch a robot (it is often called
*sim-to-sim*): you know the truth, so you can measure what each method gets right.

**What you build**

* The gap, measured: the nominal policy on the real robot, and sweeps of each physical parameter that show where
  it falls off a cliff.
* Domain randomisation, trained live: one policy for every robot in a range, and what that robustness costs.
* System identification: the simulator fitted to five seconds of the real robot's log, and what such a log can and
  cannot pin down.
* A teacher that is told the physics and a student that infers them from its last 16 steps, compared with
  randomisation on a much wider family of robots.
* The same story on legs: Part 14's walker and a randomised version of it, on heavier, slipperier, weaker and
  delayed robots.
* A checklist for a real deployment.

**Notation.** The cart-pole of Parts 5, 8 and 14: state $[p, \theta, \dot p, \dot\theta]$, with $p$ the cart
position in metres and $\theta$ the pole angle in radians, $\theta = 0$ upright, positive counter-clockwise. Its
physics: cart mass $m_c$ (1 kg, the same on every robot here), a point mass $m_p$ at the end of a pole of length
$l$, a motor **gain** (the force it really produces per unit of command, as a fraction of the 20 N the simulator
assumes) and a **delay** (how many control steps of 0.02 s a command takes to reach the motor). The policy sees
$[p, \cos\theta, \sin\theta, \dot p, \dot\theta]$ and sends one command in $[-1, 1]$ every 0.02 s.
"""))

CELLS.append(video(15))

CELLS.append(code(r"""
# Part 15 uses the batched cart-pole of Part 14 and the policies trained on it (shipped in checkpoints/).
from r101.learn import hub                                   # the shipped checkpoints
from r101.envs.cartpole import BatchedCartPole, NOMINAL, DEFAULT_RANGES, MAX_DELAY, cartpole_dynamics_torch
from r101.learn.ppo import ppo_train
torch.set_num_threads(2)     # 2 threads, the setting every cart-pole checkpoint was built with (each stores `threads`)

# Everything in this Part runs on the CPU. With 256 environments a step is a few small tensor operations; Part 14's
# throughput plot shows where a GPU starts to pay off (on the build machine's CUDA GPU, only at tens of thousands of
# environments).
REAL_ROBOT = {"l": 0.8, "mp": 0.25, "gain": 0.7, "delay": 2}                    # what we actually built
TEST_RANGE = {"l": (0.3, 0.9), "mp": (0.05, 0.3), "gain": (0.6, 1.2), "delay": (0, 2)}   # contains the real robot
POLE_SEED = 12345            # every evaluation draws its starting states (and any random physics) from this seed
print("nominal physics:", NOMINAL)
print("the real robot: ", REAL_ROBOT)
"""))

# ------------------------------------------------------------------------------------------------------ 15.1
CELLS.append(md(r"""
## 15.1 The reality gap, made concrete

The swing-up policy of Part 14 ships as `cartpole_nominal.pt`. (It has the same weights as
`cartpole_swingup.pt`; this file also stores the measurements of this Part. With `TRAIN = True` the cell below
trains it again with the file's settings.) It was trained on the nominal
physics only: a pole of 0.5 m carrying 0.1 kg, a motor that delivers what it is told, and no delay. The real robot
differs in four ways at once: the pole is 0.8 m and 0.25 kg, the motor delivers 70% of the commanded force, and
each command acts two steps (40 ms) late.

A policy here is a function `policy(obs, env) -> action`; `ppo_policy` wraps a trained PPO network as one (its
deterministic action, the mean of the Gaussian). Success is measured as the training registry that built the
checkpoints (`tools/train/nb4.py`) measured it: one 5-second episode (250 steps) per environment, and an episode
**succeeds** if the pole is within 0.2 rad of upright for each
of its last 50 steps (the last second) and the cart never left the rail. `upright_rate` scores many environments
at once.
"""))

CELLS.append(src("learn.adapt", "ppo_policy", "upright_rate"))

CELLS.append(code(r"""
def pole_envs(n, robot=None, family=None, seed=POLE_SEED):
    '''n swing-up cart-poles, each with the physics `robot` (a dict; what it leaves out is nominal), or each with
    physics drawn at random from `family` (a dict of ranges). Starts, and drawn physics, come from `seed`.'''
    env = BatchedCartPole(n, seed=seed, episode_steps=scaled(250, 60))   # fast mode: too short to judge a policy
    if robot:
        env.set_params(**robot)
    if family:
        env.randomize(family)
    return env


def upright_share(policy, env):
    '''Share of env's cart-poles in which `policy` swings the pole up and holds it (upright_rate, averaged).'''
    return upright_rate(env, policy).mean().item()


@torch.no_grad()
def pole_rollout(policy, env, steps=None):
    '''Run `policy` from fresh starts; returns the states (steps + 1, N, 4) and the commands it sent (steps, N),
    before the motor clips them. The default, one step less than an episode (249 of 250), stays inside one episode,
    so no environment restarts on the way unless its cart leaves the rail.'''
    steps = env.episode_steps - 1 if steps is None else steps
    obs = env.reset()
    if hasattr(policy, "reset"):
        policy.reset()
    states, commands = [env.state.clone()], []
    for _ in range(steps):
        action = policy(obs, env)
        obs, *_ = env.step(action)
        states.append(env.state.clone())
        commands.append(action[:, 0].clone())
    return torch.stack(states), torch.stack(commands)


nominal_model, nominal_norm, nominal_config, nominal_metrics = hub.load_ppo("cartpole_nominal.pt")
print("cartpole_nominal.pt:", {k: nominal_config[k] for k in ("n_envs", "total_steps", "lr", "seed")})
if TRAIN:
    nominal_steps = scaled(nominal_config["total_steps"], 65_536)
    print(f"TRAIN: PPO on {nominal_steps:,} steps of {nominal_config['n_envs']} nominal cart-poles (the shipped run's "
          f"training: {nominal_metrics['train_wall_seconds']:.0f} s of wall time on {nominal_metrics['threads']} "
          "threads, measured on the build machine under load; a laptop may differ)")
    torch.set_num_threads(nominal_metrics["threads"])
    start = time.perf_counter()
    nominal_model, nominal_norm, _ = ppo_train(BatchedCartPole(nominal_config["n_envs"], seed=nominal_config["seed"]),
                                               nominal_steps, lr=nominal_config["lr"], seed=nominal_config["seed"])
    same = (hub.policy_fingerprint(nominal_model, nominal_norm)
            == hub.fingerprint(hub.load_checkpoint("cartpole_nominal.pt")["state_dict"]))
    print(f"trained in {time.perf_counter() - start:.0f} s; " + (
        f"a shortened run (fast mode: {nominal_steps:,} steps), so other weights than the shipped file's"
        if nominal_steps != nominal_config["total_steps"] else "the weights are identical to the shipped file's"
        if same else "the weights differ from the shipped file's (another machine, thread count or library build: "
        "in effect another training seed)"))
nominal_policy = ppo_policy(nominal_model, nominal_norm)
print(f"stored in the shipped file (100 episodes each): upright share {nominal_metrics['upright']:.2f} on the "
      f"nominal simulator, {nominal_metrics['real']:.2f} on the real robot\n")
nominal_runs = {}
for name, robot in [("nominal simulator", None), ("the real robot", REAL_ROBOT)]:
    states, commands = pole_rollout(nominal_policy, pole_envs(100, robot))
    nominal_runs[name] = (states, commands)
    angle = torch.atan2(torch.sin(states[..., 1]), torch.cos(states[..., 1]))        # wrapped to (-pi, pi]
    turns = (states[-1, :, 1] - states[0, :, 1]).abs() / (2 * np.pi)                   # net turns of the pole
    print(f"{name:18s}: upright share {upright_share(nominal_policy, pole_envs(100, robot)):.2f}; pole within 0.2 rad "
          f"of upright in {(angle.abs() < 0.2).float().mean():.0%} of the steps; net turns of the pole in "
          f"{0.02 * len(commands):.0f} s {turns.mean():.1f}; commands beyond the motor's limit of 1: "
          f"{(commands.abs() > 1).float().mean():.0%}")
"""))

CELLS.append(code(r"""
def pole_clip(runs, every=3):
    '''Frames of cart-poles drawn one above the other. runs: (states (T + 1, 4), commands (T,), pole length, title)
    each; one frame every `every` steps (3 steps at 17 frames a second is real time). The bar under each cart is
    the command, clipped to [-1, 1] as the motor clips it.'''
    fig, axes = plt.subplots(len(runs), 1, figsize=(4.8, 2.5 * len(runs)))
    artists = []
    for ax, (states, commands, length, title) in zip(np.atleast_1d(axes), runs):
        ax.set(xlim=(-2.2, 2.2), ylim=(-1.0, 1.0), aspect="equal", yticks=[])
        ax.grid(False)
        ax.set_title(title, fontsize=9)
        ax.plot([-2.2, 2.2], [0, 0], color=MUTED, lw=1)                               # the rail
        cart, = ax.plot([], [], color=INK2, lw=9, solid_capstyle="butt")
        pole, = ax.plot([], [], color=PALETTE[0], lw=3, marker="o", markevery=[1], markersize=8)
        bar, = ax.plot([], [], color=PALETTE[7], lw=4, solid_capstyle="butt")
        clock = ax.text(-2.1, 0.8, "", color=INK2, fontsize=8)
        artists.append((states, commands, length, cart, pole, bar, clock))
    axes[-1].set_xlabel("cart position p (m)")
    fig.tight_layout()
    frames = []
    for t in range(0, len(runs[0][0]), every):
        for states, commands, length, cart, pole, bar, clock in artists:
            p, theta = float(states[t, 0]), float(states[t, 1])
            cart.set_data([p - 0.15, p + 0.15], [0, 0])
            pole.set_data([p, p - length * np.sin(theta)], [0, length * np.cos(theta)])   # theta > 0 leans left
            u = float(commands[min(t, len(commands) - 1)].clamp(-1, 1))
            bar.set_data([p, p + 0.5 * u], [-0.85, -0.85])                               # 0.5 m of bar = full push
            clock.set_text(f"t = {0.02 * t:.1f} s")
        frames.append(fig_to_frame(fig))
    plt.close(fig)
    return frames


print("drawing 84 frames: about 3 to 6 s on the build machine's CPU, under load (a laptop may differ)")
sim_states, sim_commands = nominal_runs["nominal simulator"]
real_states, real_commands = nominal_runs["the real robot"]
show_video(pole_clip([(sim_states[:, 0], sim_commands[:, 0], NOMINAL["l"],
                       "simulator: l 0.5 m, mp 0.1 kg, gain 1, delay 0"),
                      (real_states[:, 0], real_commands[:, 0], REAL_ROBOT["l"],
                       "real robot: l 0.8 m, mp 0.25 kg, gain 0.7, delay 2")]), fps=17, width=480)
"""))

CELLS.append(md(r"""
**What to notice**

* In the simulator it was trained in, the policy swings the pole up and holds it in every episode; on the real
  robot in none (the stored and the live shares agree). The live rollouts say how: on the real robot the pole is
  hardly ever near upright, and it turns over and over, several full turns in five seconds, against the half turn
  (hanging to upright) of a swing-up.
* The policy asks for more than the motor can give in most steps on the real robot (the last printed number), so
  the motor clips it (the red bar under each cart in the clip is the command, clipped). In the clip the policy keeps
  pushing the real robot's pole round, and with its commands arriving late it never catches the pole as it passes
  the top.

The policy did nothing wrong for the robot it was trained on. Which of the four differences is to blame?
"""))

# ------------------------------------------------------------------------------------------------------ 15.2
CELLS.append(md(r"""
## 15.2 Where gaps come from

Every simulator leaves out or gets wrong something about the robot. The usual sources, and what this cart-pole can
represent of each:

| Source of the gap | On a real robot | In this cart-pole |
|---|---|---|
| Mass and geometry | link lengths, a battery or payload, the position of the centre of mass | $m_c$, $m_p$, $l$ |
| Friction and contact | joint friction, wheel slip, feet on the ground, deformable surfaces | not modelled: the rail is frictionless |
| Actuators | motor constants, gearbox losses, saturation, battery voltage | `gain` (the force per unit command) and the clip at $\pm 1$ |
| Latency | communication, filtering, computation, the driver's own control loop | `delay`, 0 to 4 control steps |
| Sensing | noise, bias, quantisation, filtered (and so late) velocity estimates | `obs_noise`, Gaussian noise added to every observation |

The quickest way to see which differences matter is a **sweep**: change one parameter at a time, keep the others at
their values on a base robot (the nominal one, usually), and measure success at each value. Two details make the
comparison fair. Every value must face **the same starting states**, so that a difference between two values comes
from the parameter and not from the luck of the starts. And a parameter that is swept must take its value whatever
the base robot says about it.
"""))

CELLS += exercise_cells("15.1",
    r"""
### Exercise 15.1 · Sweep one parameter

Implement `sweep(policy, name, values, base=None, episodes=100, seed=POLE_SEED)`. For each value in `values`, run
`policy` on `episodes` cart-poles whose parameter `name` (one of `"l"`, `"mp"`, `"gain"`, `"delay"`) equals that
value, and whose other parameters are those of the dict `base` (the nominal robot when `base` is `None`; anything
`base` leaves out is nominal too). Return a NumPy array with the success share for each value, in order.

* Every value must be evaluated on the same starting states: those of a cart-pole built with `seed`.
* Score with `upright_rate` (above), which returns 1.0 for each episode that held the pole and 0.0 otherwise.
* Leave `base` unchanged: the caller may pass `REAL_ROBOT` itself.
""",
    r"""
def sweep(policy, name, values, base=None, episodes=100, seed=POLE_SEED):
    # YOUR CODE HERE
    raise NotImplementedError
""",
    r"""
def _tests(fn):
    print("the tests run your sweep and the reference on short evaluations: about 5 seconds")

    def share(robot, env=None):
        env = env or BatchedCartPole(20, seed=7)
        env.set_params(**robot)
        return upright_rate(env, nominal_policy).mean().item()

    out = fn(nominal_policy, "l", [0.5, 0.8], episodes=20, seed=7)
    assert out is not None and len(out) == 2, "return one success share per value (an array of length len(values))"
    out = np.asarray(out, dtype=float)
    assert not np.any(out > 1), (f"got {out}: return the share of episodes that succeeded (the mean of "
                                 "upright_rate), not their number")
    want = np.array([share({"l": 0.5}), share({"l": 0.8})])
    assert not (out[0] == out[1] and want[0] != want[1]), (
        f"both values give {out[0]:.2f}: is the swept parameter set on the environment (env.set_params)?")
    assert np.allclose(out, want), f"sweep of l over [0.5, 0.8] from the nominal robot: expected {want}, got {out}"

    base = dict(REAL_ROBOT)
    twice = np.asarray(fn(nominal_policy, "l", [0.4, 0.4], base=base, episodes=20, seed=7), dtype=float)
    assert base == REAL_ROBOT, "sweep changed the dict passed as base: build a new dict ({**base, name: value})"
    assert twice[0] == twice[1], (
        f"the same value twice gave {twice}: the two runs saw different starting states. Build a fresh "
        "BatchedCartPole(episodes, seed=seed) for each value instead of reusing one, whose generator moves on")

    got = float(twice[0])                                            # l = 0.4 on the real robot
    want_base = share({**REAL_ROBOT, "l": 0.4})
    assert not (got == share({**REAL_ROBOT, "l": 0.4}, BatchedCartPole(20, seed=POLE_SEED)) != want_base), (
        "the cart-poles were built with POLE_SEED instead of the `seed` argument")
    assert not (got == share({**REAL_ROBOT, "l": 0.4}, BatchedCartPole(100, seed=7)) != want_base), (
        "the cart-poles were built with 100 environments instead of the `episodes` argument")
    ignored, overruled = share({"l": 0.4}), share(REAL_ROBOT)
    assert not (got == ignored != want_base), (
        "the result is that of the nominal robot with l = 0.4: the other parameters must come from base")
    assert not (got == overruled != want_base), (
        "the result is that of the base robot itself: base's own value of the swept parameter overrode the value "
        "being swept. Apply base first, then the swept value")
    assert got == want_base, (f"l = 0.4 on the real robot (its other parameters kept): expected {want_base:.2f}, "
                              f"got {got:.2f}")
    many = np.asarray(fn(nominal_policy, "gain", [0.4, 0.6, 1.0], episodes=20, seed=3), dtype=float)
    want_many = np.array([share({"gain": g}, BatchedCartPole(20, seed=3)) for g in (0.4, 0.6, 1.0)])
    assert np.allclose(many, want_many), (f"sweep of gain over [0.4, 0.6, 1.0] with seed 3: expected {want_many}, "
                                          f"got {many}; is `seed` passed on to the environments?")
    delays = np.asarray(fn(nominal_policy, "delay", [1, 2], episodes=20, seed=7), dtype=float)
    want_delays, undelayed = np.array([share({"delay": d}) for d in (1, 2)]), share({})
    assert not (np.all(delays == undelayed) and not np.allclose(want_delays, undelayed)), (
        f"both delays give {undelayed:.2f}, the share with no delay at all: the delay is not in env.params (it is "
        "env.delay); set every parameter, the delay included, with env.set_params(delay=...)")

    def drawn(d):                                                    # the value set through env.randomize instead
        env = BatchedCartPole(20, seed=7)
        env.randomize({"delay": (d, d)})
        return upright_rate(env, nominal_policy).mean().item()

    via_randomize = np.array([drawn(d) for d in (1, 2)])
    assert not (np.allclose(delays, via_randomize) and not np.allclose(via_randomize, want_delays)), (
        "env.randomize draws from the environment's generator, so the starting states are no longer those of a "
        "cart-pole built with `seed`: set the swept value with env.set_params instead")
    assert np.allclose(delays, want_delays), f"sweep of delay over [1, 2]: expected {want_delays}, got {delays}"
""",
    r"""
def sweep(policy, name, values, base=None, episodes=100, seed=POLE_SEED):
    shares = []
    for value in values:
        env = BatchedCartPole(episodes, seed=seed)          # a fresh generator: the same starts for every value
        env.set_params(**{**(base or {}), name: value})     # the base robot first, then the swept value
        shares.append(upright_rate(env, policy).mean().item())
    return np.array(shares)
""", "sweep")

CELLS.append(md(r"""
The cells below use the notebook's own version, `success_sweep`: the reference solution under another name (so
that re-running the exercise cell never replaces it), building its cart-poles with `pole_envs`. Sweeping the four
parameters at 24 values with 100 episodes each takes about 6 to 8 s on the build machine's CPU, under load (a
laptop may differ). The shaded band of each panel is the test range, the robots that 15.3 trains on; it contains
the real robot (red line).
"""))

CELLS.append(code(r"""
def success_sweep(policy, name, values, base=None, episodes=100, seed=POLE_SEED):
    '''Success share of `policy` at each value of parameter `name`, the others those of `base` (nominal if None);
    every value on the same starting states.'''
    return np.array([upright_share(policy, pole_envs(episodes, {**(base or {}), name: value}, seed=seed))
                     for value in values])


SWEEP_VALUES = {"l": [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0], "mp": [0.05, 0.1, 0.2, 0.3, 0.4],
                "gain": [0.4, 0.6, 0.8, 1.0, 1.2, 1.4], "delay": [0, 1, 2, 3]}
SWEEP_UNITS = {"l": "pole length l (m)", "mp": "pole mass mp (kg)", "gain": "motor gain",
               "delay": "delay (steps of 0.02 s)"}


def plot_sweeps(curves):
    '''One panel per parameter: success against the parameter for each (shares by parameter, label, colour).'''
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.2), sharey=True)
    for ax, name in zip(axes, SWEEP_VALUES):
        ax.axvspan(*TEST_RANGE[name], color=GRID, alpha=0.6, lw=0)
        ax.axvline(NOMINAL[name], color=MUTED, lw=1, ls=":")
        ax.axvline(REAL_ROBOT[name], color=PALETTE[7], lw=1.2, alpha=0.7)
        for shares, label, colour in curves:
            ax.plot(SWEEP_VALUES[name], shares[name], "o-", color=colour, label=label)
        ax.set_ylim(-0.05, 1.05)
        finish(ax, None, SWEEP_UNITS[name], "success" if ax is axes[0] else None, legend=False)
    axes[0].legend(loc="lower left", fontsize=8)
    fig.suptitle("One parameter at a time, the others nominal "
                 "(shaded: the test range; dotted: nominal; red: the real robot)", fontsize=10)
    plt.tight_layout(); plt.show()


print("24 evaluations of 100 episodes: about 6 to 8 s on the build machine's CPU, under load (a laptop may differ)")
nominal_sweeps = {name: success_sweep(nominal_policy, name, values) for name, values in SWEEP_VALUES.items()}
plot_sweeps([(nominal_sweeps, "nominal policy", PALETTE[0])])
for name, values in SWEEP_VALUES.items():
    print(f"{name:5s}: " + "  ".join(f"{v:g} -> {s:.2f}" for v, s in zip(values, nominal_sweeps[name])))
"""))

CELLS.append(md(r"""
**What to notice**

* The policy is fine over a band around each nominal value and then falls off a **cliff**, between two
  neighbouring points of the sweep. A longer pole is the sharpest: success stays near 1 up to 0.7 m and is zero
  from 0.8 m on (a much shorter pole, 0.3 m, costs some episodes too). One step of delay is harmless; two are
  fatal. A motor much weaker than nominal (gain 0.4) is fatal as well, but the test range of the gain lies above
  that cliff.
* The pole mass does not matter at all over the values swept.
* The real robot's pole length and its delay each sit past a cliff. So is the real robot simply the sum of its
  sweep points, and would it be enough to fix one of the two? Sweeps around the nominal robot change one parameter
  while the others are nominal; the next cell sweeps around the real robot instead, and then tries the long pole
  with only some of the real robot's other differences.
"""))

CELLS.append(code(r"""
print("13 evaluations of 100 episodes: about 3 to 5 s on the build machine's CPU, under load (a laptop may differ)")
for name, values in [("delay", [0, 1, 2]), ("l", [0.3, 0.4, 0.5, 0.8]), ("gain", [0.7, 1.0])]:
    shares = success_sweep(nominal_policy, name, values, base=REAL_ROBOT)
    print(f"the real robot with only {name:5s} changed: "
          + "  ".join(f"{v:g} -> {s:.2f}" for v, s in zip(values, shares)))
print()
for robot in [{"l": 0.8}, {"l": 0.8, "gain": 0.7}, {"l": 0.8, "mp": 0.25}, {"l": 0.8, "mp": 0.25, "gain": 0.7}]:
    print(f"no delay, {str(robot):38s} upright share {upright_share(nominal_policy, pole_envs(100, robot)):.2f}")
"""))

CELLS.append(md(r"""
**What to notice.** Remove only the delay from the real robot and the nominal policy succeeds in most episodes,
although the pole is still 0.8 m long, a length that is fatal when everything else is nominal. The long pole
alone fails, the long pole with the weaker motor fails, the long pole with the heavier pole mostly fails, and the
long pole with both succeeds: the parameters **interact**, and no simple story about one of them explains it. In
the other direction, with the delay in place, a pole of 0.3 m saves the policy and 0.5 m, the length it was trained
for, does not. A sweep tells you where the cliffs are around one robot; it does not add up to a prediction for
another. That is why the training and the tests below also draw all the parameters together, at random from a
range (the "test range" share).
"""))

# ------------------------------------------------------------------------------------------------------ 15.3
CELLS.append(md(r"""
## 15.3 Domain randomisation

If you do not know the robot's physics exactly, train on all the physics it might have. **Domain randomisation**
draws new physical parameters for every training episode from a range wide enough to contain reality. Tobin and
colleagues used it to transfer object detectors trained on rendered images to real cameras (*Domain Randomization
for Transferring Deep Neural Networks from Simulation to the Real World*, IROS 2017); Peng and colleagues
randomised dynamics (link masses, damping, friction, latency and more) to transfer a pushing policy to a real arm
(*Sim-to-Real Transfer of Robotic Control with Dynamics Randomization*, ICRA 2018). Their policy was recurrent, so
it could also infer the dynamics from its recent history, an idea 15.5 returns to; the policies here see only the
current state.

The policy sees the same five numbers as before, never the physics. Within one episode it is on one robot; across
episodes it meets them all, and it cannot tell which one it is on. So it has to find, for each state, an action that
works on every robot of the range. `Redrawn` wraps the batched cart-pole so that every episode, in every one of
the 256 environments, starts on a robot drawn uniformly from the test range: pole length 0.3 to 0.9 m, pole mass
0.05 to 0.3 kg, gain 0.6 to 1.2, delay 0, 1 or 2 steps. The real robot lies inside it, but it is never singled out.
"""))

CELLS.append(src("learn.adapt", "Redrawn"))

CELLS.append(md(r"""
Training is Part 14's `ppo_train` unchanged, with the shipped file's settings: 256 environments, learning rate
$10^{-3}$, 4,000,000 steps (against 1,500,000 for the nominal policy, since the randomised task is harder), seed 2.
This is the longest cell of the Part: about 60 to 75 s on the build machine's CPU, under load (a laptop may differ).
"""))

CELLS.append(code(r"""
dr_file = hub.load_checkpoint("cartpole_dr.pt")
dr_config, dr_stored = dr_file["config"], dr_file["metrics"]
dr_steps = scaled(dr_config["total_steps"], 65_536)
torch.set_num_threads(2)
print(f"PPO on {dr_steps:,} steps of 256 randomised cart-poles: "
      + ("about 60 to 75 s on the build machine's CPU, under load (a laptop may differ)" if not FAST
         else "a few seconds (fast mode)")
      + f"; the shipped run's training took {dr_stored['train_wall_seconds']:.0f} s of wall time there, on 2 threads, "
        "under load")
start = time.perf_counter()
dr_model, dr_norm, dr_log = ppo_train(Redrawn(BatchedCartPole(dr_config["n_envs"], seed=dr_config["seed"]), TEST_RANGE),
                                      dr_steps, lr=dr_config["lr"], seed=dr_config["seed"])
print(f"trained in {time.perf_counter() - start:.0f} s")
same = hub.policy_fingerprint(dr_model, dr_norm) == hub.fingerprint(dr_file["state_dict"])
if dr_steps != dr_config["total_steps"]:
    print(f"a shortened run (fast mode: {dr_steps:,} steps), so other weights than the shipped cartpole_dr.pt")
else:
    print("the weights are identical to the shipped cartpole_dr.pt" if same else
          "the weights differ from the shipped cartpole_dr.pt (another machine, thread count or library build: in "
          "effect another training seed)")
dr_policy = ppo_policy(dr_model, dr_norm)

fig, ax = plt.subplots(figsize=(8, 3.2))
ax.plot(np.asarray(nominal_metrics["training_steps"]) / 1e6, nominal_metrics["training_return"], color=PALETTE[0],
        label="nominal policy (stored training log): the nominal robot only")
ax.plot(np.asarray(dr_log["steps"]) / 1e6, dr_log["return"], color=PALETTE[2],
        label="randomised (this run): a new robot every episode")
finish(ax, "Training return per episode (at most 250)", "environment steps (millions)", "return")
plt.tight_layout(); plt.show()
"""))

CELLS.append(code(r"""
print(f"{'':28s}{'nominal robot':>15s}{'real robot':>12s}{'test range':>12s}")
for name, policy, stored in [("nominal policy", nominal_policy, nominal_metrics),
                             ("randomised policy (this run)", dr_policy, None),
                             ("randomised, stored", None, dr_stored)]:
    if policy is not None:
        row = [upright_share(policy, pole_envs(100)), upright_share(policy, pole_envs(100, REAL_ROBOT)),
               upright_share(policy, pole_envs(200, family=TEST_RANGE))]
    else:
        row = [stored["upright"], stored["real"], stored["range"]]
    print(f"{name:28s}" + "".join(f"{v:{w}.3f}" for v, w in zip(row, (15, 12, 12))))
print("(test range: 200 robots with all four parameters drawn together from the range, one episode each)")
"""))

CELLS.append(md(r"""
Now the sweeps of 15.2 again, for the randomised policy beside the nominal one. They run to values outside the
range it was trained on, to see what happens there (about 6 to 8 s on the build machine's CPU, under load; a
laptop may differ).
"""))

CELLS.append(code(r"""
print("24 evaluations of 100 episodes: about 6 to 8 s on the build machine's CPU, under load (a laptop may differ)")
dr_sweeps = {name: success_sweep(dr_policy, name, values) for name, values in SWEEP_VALUES.items()}
plot_sweeps([(nominal_sweeps, "nominal policy", PALETTE[0]), (dr_sweeps, "randomised policy", PALETTE[2])])
for name, values in SWEEP_VALUES.items():
    print(f"randomised {name:5s}: " + "  ".join(f"{v:g} -> {s:.2f}" for v, s in zip(values, dr_sweeps[name])))
"""))

CELLS.append(md(r"""
**What to notice**

* The randomised policy holds the real robot and almost every robot of the test range drawn at random, where the
  nominal policy holds fewer than half (the table). In the sweeps its cliffs are gone inside the shaded range, and
  some lie well beyond it: a 1 m pole is fine.
* Not every cliff moves far. Beyond the range it was trained on the randomised policy is on its own again: three
  steps of delay, one more than it ever met, cost it about half its episodes (the delay panel).
* Its training return climbs more slowly and ends lower than the nominal policy's, as it should: many of its robots
  (long poles, weak motors, delays) are harder, and the return is averaged over all of them.

**What does robustness cost?** At the nominal robot both policies succeed every time, so success cannot show a
cost. Two finer measures can: how long the swing-up takes (steps of 0.02 s before the final hold begins) and how
hard the policy pushes (the mean squared command, clipped to $[-1, 1]$), over 200 episodes on the nominal robot.
"""))

CELLS.append(code(r"""
@torch.no_grad()
def swingup_cost(policy, env, hold=50, tol=0.2):
    '''Over one episode per environment: the mean number of steps before the final hold begins (the pole within tol
    rad of upright from then to the end), over the episodes that held for at least `hold` steps and never left the
    rail; and the mean squared command, clipped to [-1, 1], over every step of every episode.'''
    obs = env.reset()
    up, effort = [], torch.zeros(env.n)
    failed = torch.zeros(env.n, dtype=torch.bool)
    for _ in range(env.episode_steps):
        action = policy(obs, env).clamp(-1.0, 1.0)
        obs, _, terminated, truncated, info = env.step(action)
        reached = torch.where((terminated | truncated)[:, None], info["final_obs"], obs)
        up.append(torch.atan2(reached[:, 2], reached[:, 1]).abs() < tol)
        failed = failed | terminated
        effort = effort + action[:, 0] ** 2
    held = torch.stack(up).flip(0).int().cumprod(0).sum(0)              # steps at the end with the pole up throughout
    ok = (held >= hold) & ~failed
    return (env.episode_steps - held[ok]).float().mean().item(), (effort / env.episode_steps).mean().item()


print(f"{'on the nominal robot, 200 episodes':36s}{'time to upright':>17s}{'effort':>9s}")
for name, policy, stored in [("nominal policy", nominal_policy, nominal_metrics),
                             ("randomised policy (this run)", dr_policy, dr_stored)]:
    steps_up, effort = swingup_cost(policy, pole_envs(200))
    print(f"{name:36s}{steps_up:9.1f} steps{effort:9.3f}")
    print(f"{'   stored in its file':36s}{stored['upright_time']:9.1f} steps{stored['effort']:9.3f}")
"""))

CELLS.append(md(r"""
One training run is one draw of a random process. When the checkpoints were built, the same two trainings were
repeated with other seeds (three for the nominal policy, five for the randomised one) and measured the same way;
each file stores them as `metrics["seed_runs"]`, with the seed it ships and where the values come from. The next
cell prints them.
"""))

CELLS.append(code(r"""
for name, runs in [("nominal", nominal_metrics["seed_runs"]), ("randomised", dr_stored["seed_runs"])]:
    command = runs["source"].split(": ", 1)[1].split(" (")[0].split("runs ", 1)[1]     # nb4.py <entry> --seed ...
    print(f"{name:10s} seeds {runs['seeds']} (the file ships seed {runs['shipped']}; source: {command}, when the "
          "checkpoints were built)")
    for key, label in [("real", "real robot"), ("range", "test range"), ("upright_time", "time to upright"),
                       ("effort", "effort")]:
        print(f"   {label:16s} {' / '.join(f'{v:g}' for v in runs[key])}   (mean {np.mean(runs[key]):.3g})")
"""))

CELLS.append(md(r"""
**What to notice**

* On the nominal robot the randomised policy of this run pushes about half as hard as the nominal one and takes
  longer to get the pole up (the live numbers, which match the stored ones when the weights are the shipped
  file's). It plays safe: an action has to work for a 0.3 m pole and a 0.9 m one, with or without delay, and such
  an action is in general not the fastest for any one of them.
* Over the seeds, every randomised policy pushes more gently than every nominal one, and on average it swings up
  later, but **not on every seed**: one randomised seed is as fast as the nominal policies. Robustness *can* cost
  performance at the nominal point; it is a tendency with exceptions, not a law.
* Randomisation is itself random. One of the five randomised seeds fails the real robot entirely and scores clearly
  lower on the test range. If the run above differs from the shipped file, it is effectively another seed, and its
  numbers may land anywhere in this spread.
"""))

CELLS += quiz_cells("15.1",
    "A drone's landing policy, a feed-forward network that sees only the current state, is trained with its payload "
    "drawn anew from 0 to 2 kg every episode, instead of only the 0.5 kg it usually carries. With 0.5 kg on board it "
    "lands as reliably as a policy trained at 0.5 kg alone, but descends more slowly. What is the most likely reason?",
    ["It cannot tell the payload from the current state, so it takes actions that are safe for every payload in "
     "the range, and those are not the fastest for 0.5 kg",
     "Spreading the same number of updates over many payloads leaves it undertrained at 0.5 kg, and a longer run "
     "would make it exactly as fast as the policy trained there",
     "Randomisation also adds noise to its observations, and it descends slowly to average that noise out over "
     "several control steps before it trusts a reading",
     "It has learned to identify the payload from how the drone responds, and it descends slowly at first to "
     "gather that information before it commits to a descent"], "A",
    "The current state looks the same whatever the payload, so the policy must choose one action per state for all "
    "payloads from 0 to 2 kg; an action that never overshoots with 2 kg and still lands with nothing on board is "
    "conservative for 0.5 kg. That is the price of robustness, and in 15.3 every randomised cart-pole policy pushed "
    "more gently than every nominal one and swung up later on average (though not on every seed). More training can "
    "help a little, but it cannot remove a compromise forced by not knowing the payload. Randomising the dynamics "
    "does not add sensor noise. And gathering information over time needs memory, which a feed-forward policy of the "
    "current state does not have (the student of 15.5 has it).")

# ------------------------------------------------------------------------------------------------------ 15.4
CELLS.append(md(r"""
## 15.4 System identification: fit the simulator to the robot

Randomisation accepts that the physics are unknown. The other classical answer is to **measure** them: run the
real robot, log what it did, and adjust the simulator's parameters until it reproduces the log. This is **system
identification**. Then you can train or tune a controller in the identified simulator, or simply ask it what a
policy will do before you risk the robot.

You already have a log: the failed deployment of 15.1. Record five seconds of it on one robot. The robot logs what
its sensors read, the state plus a little noise (standard deviation 0.01 in every component, in metres, radians and
their rates; the angle counts full turns, as an encoder does), and the commands the policy sent, before the motor
clipped them.
"""))

CELLS.append(code(r"""
def robot_log(policy, seed=2024, noise=0.01):
    '''Five seconds of one real robot run by `policy`: the logged states (250, 4), with sensor noise of standard
    deviation `noise`, and the 249 commands sent between them.'''
    states, commands = pole_rollout(policy, pole_envs(1, REAL_ROBOT, seed=seed))
    sensor = torch.Generator().manual_seed(seed)
    return states[:, 0] + noise * torch.randn(states[:, 0].shape, generator=sensor), commands[:, 0]


log_states, log_commands = robot_log(nominal_policy)
print(f"logged {len(log_states)} states and {len(log_commands)} commands over {0.02 * len(log_commands):.2f} s")
print("first states:\n", log_states[:3].numpy().round(3) + 0.0)
print("first commands:", log_commands[:6].numpy().round(2) + 0.0,
      f"... largest |command| {log_commands.abs().max():.2f}")
"""))

CELLS.append(md(r"""
**The one-step prediction error.** Take each logged state $x_t$, step the simulator once from it with a candidate
set of physics $\phi = (l, m_p, \text{gain})$ and the command the motor actually received at that step, and compare
the prediction with the next logged state $x_{t+1}$:

$$ E(\phi) = \frac{1}{4T} \sum_{t=0}^{T-1} \sum_{i=1}^{4}
   \left( \frac{f_\phi(x_t, u_t)_i - x_{t+1, i}}{\sigma_i} \right)^2 , $$

where $f_\phi$ is one RK4 step of 0.02 s of the cart-pole with physics $\phi$, $u_t$ is the force on the cart at
step $t$, and $\sigma_i$ is the standard deviation, over the log, of component $i$'s one-step change (so that
metres, radians and their rates weigh alike). Why one step, and not a whole replay of the log? Because the
prediction always restarts from the real state, errors cannot compound: a pole that whirls, as this one does, makes
two simulators with nearly the same physics drift apart within seconds (the replay at the end of this section shows
it), and the comparison would measure the drift instead of the physics. And because every transition is
independent, the error of many candidates on all transitions is one batched computation.

The delay is an integer, so it is not part of $\phi$: fit $\phi$ once for each possible delay and keep the delay
whose fit has the smallest error.
"""))

CELLS += exercise_cells("15.2",
    r"""
### Exercise 15.2 · The one-step prediction error

Implement `prediction_error(candidates, states, commands, delay)`:

* `candidates` is a tensor $(K, 3)$: $K$ guesses of `[l, mp, gain]`;
* `states` is a tensor $(T + 1, 4)$ of logged states and `commands` a tensor $(T,)$ of the commands sent, one
  between each pair of states, exactly as the policy sent them;
* `delay` is the number of control steps a command takes to reach the motor (an `int`).

Return a tensor $(K,)$: $E(\phi)$ above for each candidate. You need to reproduce what the robot does with a
command: read `BatchedCartPole.step` (in `r101/envs/cartpole.py`) for how the motor treats it. The cart's mass is
known, `NOMINAL["mc"]` (1 kg); the force per unit command is 20 N times the gain; a step is 0.02 s;
`cartpole_dynamics_torch(x, u, mc, mp, l)` gives the state derivative and broadcasts over leading dimensions. Use
$\sigma$ = `(states[1:] - states[:-1]).std(0)`. Evaluate all candidates on all transitions without a Python loop
over time.
""",
    r"""
def prediction_error(candidates, states, commands, delay):
    # YOUR CODE HERE
    raise NotImplementedError
""",
    r"""
def _tests(fn):
    def reference(candidates, states, commands, delay, clip=True, shift=1, gain=True, rk4=True, scale=True):
        l, mp, g = candidates[:, 0:1], candidates[:, 1:2], candidates[:, 2:3]
        a = commands.clamp(-1, 1) if clip else commands
        d = shift * delay
        if d > 0:
            a = torch.cat([torch.zeros(d), a[:len(a) - d]])
        elif d < 0:
            a = torch.cat([a[-d:], torch.zeros(-d)])
        force = a[None] * 20.0 * (g if gain else 1.0)
        x = states[None, :-1].expand(len(candidates), -1, -1)
        f = lambda x: cartpole_dynamics_torch(x, force, 1.0, mp, l)
        k1 = f(x)
        if rk4:
            k2 = f(x + 0.01 * k1); k3 = f(x + 0.01 * k2); k4 = f(x + 0.02 * k3)
            nxt = x + 0.02 / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        else:
            nxt = x + 0.02 * k1
        sigma = (states[1:] - states[:-1]).std(0) if scale else torch.ones(4)
        return (((nxt - states[None, 1:]) / sigma) ** 2).mean((1, 2))

    env = BatchedCartPole(1, seed=7)                                       # a log of a robot with known physics
    env.set_params(l=0.65, mp=0.15, gain=0.85, delay=1)
    env.reset()
    t = torch.arange(150) * 0.02
    commands = 1.3 * torch.cos(2 * np.pi * 1.3 * t) + 0.4 * torch.cos(2 * np.pi * 2.9 * t)   # beyond +-1 at times
    states = [env.state[0].clone()]
    for u in commands:
        _, _, ended, cut, _ = env.step(u.view(1, 1))
        assert not (ended | cut).any(), "test data: the cart left the rail (please report this)"
        states.append(env.state[0].clone())
    states = torch.stack(states)
    candidates = torch.tensor([[0.65, 0.15, 0.85], [0.5, 0.1, 1.0], [0.8, 0.25, 0.7]])
    before = (candidates.clone(), states.clone(), commands.clone())
    out = fn(candidates, states, commands, 1)
    assert out is not None, "return the error of each candidate"
    out = torch.as_tensor(out, dtype=torch.float32).reshape(-1)
    assert out.shape == (3,), f"expected one error per candidate, shape (3,); got {tuple(out.shape)}"
    assert all(torch.equal(a, b) for a, b in zip(before, (candidates, states, commands))), (
        "the inputs were modified; build new tensors instead")
    assert torch.isfinite(out).all() and (out >= 0).all(), f"errors must be finite and non-negative, got {out}"
    named = [(dict(clip=False), "the commands were not clipped: the motor cannot push beyond +-1, whatever the "
                                "policy asked for (BatchedCartPole.step clamps them)"),
             (dict(shift=0), "the delay was ignored: the motor at step t receives the command sent `delay` steps "
                             "earlier (and nothing before the first command arrives)"),
             (dict(shift=-1), "the delay goes the wrong way: at step t the motor receives commands[t - delay], a "
                              "command from the past, not commands[t + delay]"),
             (dict(gain=False), "the force is 20 N per unit command times the gain: the gain is missing"),
             (dict(rk4=False), "one Euler step is not what the simulator does: use one RK4 step with the force "
                               "held over the step, as BatchedCartPole.step does"),
             (dict(scale=False), "the squared errors are not divided by sigma, the std of each component's one-step "
                                 "change over the log")]
    right = reference(candidates, states, commands, 1)
    for options, message in named:
        wrong = reference(candidates, states, commands, 1, **options)
        if torch.allclose(out, wrong, rtol=1e-3, atol=1e-7) and not torch.allclose(wrong, right, rtol=1e-3, atol=1e-7):
            raise AssertionError(message)
    assert not torch.allclose(out, right * 4 * len(commands), rtol=1e-3, atol=1e-7), (
        "the squared errors were summed: E is their mean, over the T transitions and the 4 components")
    assert out[0] < 1e-6, (f"at the true physics and delay the prediction should match the log (error {out[0]:.2e}); "
                           "check which command reaches the motor, the force and the integration step")
    assert torch.allclose(out, right, rtol=1e-3, atol=1e-7), f"expected errors {right.numpy()}, got {out.numpy()}"
    for delay in (0, 2):
        assert torch.allclose(torch.as_tensor(fn(candidates, states, commands, delay)).reshape(-1),
                              reference(candidates, states, commands, delay), rtol=1e-3, atol=1e-7), (
            f"correct for delay 1 but not for delay {delay}: does the shift of the commands follow `delay`?")
""",
    r"""
def prediction_error(candidates, states, commands, delay):
    l, mp, gain = candidates[:, 0:1], candidates[:, 1:2], candidates[:, 2:3]      # (K, 1) each: broadcast over time
    sent = commands.clamp(-1.0, 1.0)                                             # the motor clips every command
    received = torch.cat([torch.zeros(delay), sent[:len(sent) - delay]])          # step t gets commands[t - delay]
    force = received[None] * 20.0 * gain                                          # (K, T)
    x = states[None, :-1].expand(len(candidates), -1, -1)                 # every logged state, for every candidate
    f = lambda x: cartpole_dynamics_torch(x, force, NOMINAL["mc"], mp, l)
    k1 = f(x); k2 = f(x + 0.01 * k1); k3 = f(x + 0.01 * k2); k4 = f(x + 0.02 * k3)  # one RK4 step of 0.02 s
    predicted = x + 0.02 / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    sigma = (states[1:] - states[:-1]).std(0)
    return (((predicted - states[None, 1:]) / sigma) ** 2).mean((1, 2))
""", "prediction_error")

CELLS.append(md(r"""
The notebook's version, `one_step_error`, is the reference solution. To minimise it, use the **cross-entropy
method** of Part 9, now over three physical parameters instead of a plan of commands: sample 64 candidates from a
Gaussian, keep the 8 with the smallest error, refit the Gaussian to them, and repeat 30 times. It starts from a
generous box, a pole of 0.2 to 1.5 m, 0.02 to 0.5 kg and a gain of 0.2 to 2, and is run once for each delay from 0
to 4 steps.
"""))

CELLS.append(code(r"""
def one_step_error(candidates, states, commands, delay):
    '''E(phi) for each row [l, mp, gain] of candidates (K, 3), on the log (states (T + 1, 4), commands (T,)).'''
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


PHYSICS_BOX = torch.tensor([[0.2, 0.02, 0.2], [1.5, 0.5, 2.0]])        # lower and upper bounds of [l, mp, gain]


def fit_physics(states, commands, delay, iterations=30, population=64, elite=8, seed=0):
    '''CEM on one_step_error over [l, mp, gain] within PHYSICS_BOX; returns (the final mean, its error).'''
    rng = torch.Generator().manual_seed(seed)
    low, high = PHYSICS_BOX
    mean, std = (low + high) / 2, (high - low) / 2
    for _ in range(iterations):
        candidates = (mean + std * torch.randn(population, 3, generator=rng)).clamp(low, high)
        best = candidates[one_step_error(candidates, states, commands, delay).argsort()[:elite]]
        mean, std = best.mean(0), best.std(0) + 1e-4                      # the floor keeps the search alive
    return mean, one_step_error(mean[None], states, commands, delay).item()


start = time.perf_counter()
fits = {d: fit_physics(log_states, log_commands, d) for d in range(MAX_DELAY + 1)}
print(f"{'delay':>5s}{'l (m)':>8s}{'mp (kg)':>9s}{'gain':>7s}{'error':>9s}")
for d, (phi, error) in fits.items():
    print(f"{d:5d}{phi[0]:8.3f}{phi[1]:9.3f}{phi[2]:7.3f}{error:9.4f}")
best_delay = min(fits, key=lambda d: fits[d][1])
identified_robot = {"l": fits[best_delay][0][0].item(), "mp": fits[best_delay][0][1].item(),
                    "gain": fits[best_delay][0][2].item(), "delay": best_delay}
print("\nidentified: " + ", ".join(f"{k} {v:.3f}" if k != "delay" else f"delay {v}"
                                  for k, v in identified_robot.items()) + f"   ({time.perf_counter() - start:.1f} s)")
print("true:       " + ", ".join(f"{k} {v:g}" for k, v in REAL_ROBOT.items()))
"""))

CELLS.append(md(r"""
**What to notice**

* With the right delay the fit recovers all three parameters to within a few thousandths, the pole mass included,
  from five seconds of a failed run with noisy sensors.
* With a wrong delay the fit still returns plausible-looking numbers, a longer pole and a weaker motor for delay 0,
  but its error is larger: the model cannot reproduce a delayed robot with any undelayed physics, and its
  parameters bend to make up for the missing delay as best they can. Comparing the errors across delays picks the
  right one. This is the general danger of identification: a model with the wrong structure gives confident,
  wrong parameters, and only its error says something is missing.

Why did it work so well? Because this log is unusually **informative**: the pole whirls round, the cart rushes back
and forth and the motor saturates, so every parameter leaves a strong mark on the motion. How sharply the data pin
a parameter down shows in the error along that parameter alone, with the others at their true values. The next
cell draws it for this log and for a very different one: the last 2.5 seconds of the randomised policy's run on the
real robot, when it holds the pole balanced with small corrections.
"""))

CELLS.append(code(r"""
dr_log_states, dr_log_commands = robot_log(dr_policy)
half_log = len(dr_log_commands) // 2 + 1
quiet_states, quiet_commands = dr_log_states[half_log:], dr_log_commands[half_log:]  # the last 2.5 s: balanced
quiet_angle = torch.atan2(torch.sin(quiet_states[:, 1]), torch.cos(quiet_states[:, 1])).abs().max()
print(f"the balanced segment: the pole stays within {quiet_angle:.2f} rad of upright; largest |command| "
      f"{quiet_commands.abs().max():.2f}")
truth = torch.tensor([REAL_ROBOT["l"], REAL_ROBOT["mp"], REAL_ROBOT["gain"]])
factors = torch.linspace(0.5, 1.5, 41)                                               # each parameter from 50 to 150%
logs = [("whirling (nominal policy, 5 s)", log_states, log_commands, PALETTE[0]),
        ("balanced (randomised policy, last 2.5 s)", quiet_states, quiet_commands, PALETTE[2])]
fig, axes = plt.subplots(1, 3, figsize=(12, 3.3), sharey=True)
for i, (ax, label) in enumerate(zip(axes, ["pole length l", "pole mass mp", "motor gain"])):
    for name, states, commands, colour in logs:
        candidates = truth.repeat(len(factors), 1)
        candidates[:, i] = truth[i] * factors
        error = one_step_error(candidates, states, commands, REAL_ROBOT["delay"])
        ax.plot(100 * factors, error - error.min(), color=colour, label=name)
    finish(ax, label, "value, as % of the true one", "rise of the error" if i == 0 else None, legend=False)
axes[0].legend(fontsize=8, loc="upper center")
plt.tight_layout(); plt.show()
true_delay = REAL_ROBOT["delay"]
for name, states, commands, _ in logs:
    at_truth = one_step_error(truth[None], states, commands, true_delay).item()
    rise = []
    for i in range(3):
        moved = truth.clone()
        moved[i] *= 1.2
        rise.append(one_step_error(moved[None], states, commands, true_delay).item() - at_truth)
    print(f"{name:42s} rise of the error at +20%:  l {rise[0]:.4f}   mp {rise[1]:.4f}   gain {rise[2]:.4f}")
quiet_fits = {d: fit_physics(quiet_states, quiet_commands, d) for d in range(MAX_DELAY + 1)}
quiet_delay = min(quiet_fits, key=lambda d: quiet_fits[d][1])
phi, error = quiet_fits[quiet_delay]
quiet_at_truth = one_step_error(truth[None], quiet_states, quiet_commands, true_delay).item()
print(f"fitted to the balanced log: delay {quiet_delay}, l {phi[0]:.3f}, mp {phi[1]:.3f}, gain {phi[2]:.3f} "
      f"(error {error:.4f}; at the truth {quiet_at_truth:.4f})")
"""))

CELLS.append(md(r"""
**What to notice**

* On the whirling log the error has a clear minimum at the truth along every parameter. Along the pole mass it
  rises least (the printed rises at +20%): even here the mass is the parameter the data say least about. The
  pole's pull on the cart is small next to the inertia of the cart itself, four times heavier than this pole.
* On the balanced log the curves are much flatter, and along the pole length the error does not even have its
  minimum at the truth: it keeps falling towards longer poles. A pole held upright with small pushes hardly reveals
  how long or heavy it is, or how strong the motor is, and with that little motion the sensor noise counts for as
  much as the physics. The fit there runs to the edges of its box (the longest, lightest pole allowed) with the
  wrong delay, and its error is *smaller* than the truth's: the data cannot tell them apart. What a log can
  identify depends on how much the robot moved while it was recorded.

That is why identification experiments **excite** the robot on purpose: chirps, steps, swings, motions large
enough for every parameter to matter, within what is safe. (A failed deployment is an excellent experiment, if the
robot survives it.)

Is the identified simulator any good? Two checks. First, replay the logged commands open loop, without the policy,
from the log's first state, in the nominal simulator and in the identified one. Second, ask the identified
simulator the question that matters, what each policy will do on the robot, and compare with the real robot's
answer.
"""))

CELLS.append(code(r"""
@torch.no_grad()
def replay(robot, start, commands):
    '''States (T + 1, 4) of one cart-pole with physics `robot`, started at `start` and fed `commands`, open loop.'''
    env = pole_envs(1, robot)
    env.reset()
    env.state = start[None].clone()
    states = [env.state[0].clone()]
    for u in commands:
        env.step(u.view(1, 1))
        states.append(env.state[0].clone())
    return torch.stack(states)


time_axis = 0.02 * np.arange(len(log_states))
fig, ax = plt.subplots(figsize=(10, 3.2))
ax.plot(time_axis, log_states[:, 1], color=INK2, lw=2.5, alpha=0.5, label="the real robot's log")
for name, robot, colour in [("nominal simulator", None, PALETTE[0]),
                            ("identified simulator", identified_robot, PALETTE[2])]:
    replayed = replay(robot, log_states[0], log_commands)
    ax.plot(time_axis, replayed[:, 1], color=colour, lw=1.3, label=name)
    apart = np.flatnonzero((replayed[:, 1] - log_states[:, 1]).abs() > 0.5)
    print(f"{name:21s} first more than 0.5 rad from the log after {time_axis[apart[0]]:.2f} s" if len(apart)
          else f"{name:21s} within 0.5 rad of the log throughout")
finish(ax, "The logged commands replayed open loop: pole angle (counting full turns)", "time (s)", "theta (rad)")
plt.tight_layout(); plt.show()

print(f"{'upright share, 100 episodes':30s}{'nominal sim':>13s}{'identified sim':>16s}{'real robot':>12s}")
for name, policy in [("nominal policy", nominal_policy), ("randomised policy", dr_policy)]:
    print(f"{name:30s}" + "".join(f"{upright_share(policy, pole_envs(100, robot)):{w}.2f}"
                                  for robot, w in [(None, 13), (identified_robot, 16), (REAL_ROBOT, 12)]))
"""))

CELLS.append(md(r"""
**What to notice.** Fed the same commands, the nominal simulator's pole is more than half a radian from the log
within a fifth of a second, and by the end it has turned back the other way; the identified simulator's stays
within half a radian for almost three seconds (the printed times). A whirling pole is chaotic, and the replay
starts from a noisy reading of the first state, so even a near-perfect model drifts apart eventually; that is why
the fit used one-step errors. And the identified simulator predicts the real robot's verdict on both policies, where
the nominal simulator was wrong about the nominal policy.

From here you could also train a policy in the identified simulator, for this robot alone (Part 14's swing-up with
`set_params(**identified_robot)`). This Part does not test that, and it is no sure thing: a single fixed robot, here
one with a long pole, a weak motor and a delay, can be a harder target to train for than a range of robots. The quiz
below asks when identifying is the better plan. Identification and
randomisation are not rivals: practice combines them, identifying what can be measured (Hwangbo and colleagues even
learned a model of the real actuators from their logs: *Learning agile and dynamic motor skills for legged robots*,
Science Robotics 2019) and randomising what cannot, around the identified values instead of around a datasheet.
Tan and colleagues did both to make a simulated quadruped's gaits work on the real Minitaur (*Sim-to-Real: Learning
Agile Locomotion For Quadruped Robots*, RSS 2018).
"""))

CELLS += quiz_cells("15.2",
    "You must deploy a learned swing-up controller in four situations. In which is identifying the physics, and "
    "training for them, the better plan than randomising over a range?",
    ["One robot in a lab whose physics stay fixed, and which can be logged while pushed hard enough to make every "
     "parameter matter",
     "A fleet of a hundred robots built to one design, each with its own manufacturing tolerances, worn parts and "
     "a battery that ages",
     "A robot whose payload changes from one task to the next and is not known until the robot has started moving",
     "A robot that may only be logged while balancing, with small corrective pushes near upright, never swinging the "
     "pole far"], "A",
    "Identification pays when there is one set of physics to find, it stays put, and the data can reveal it: then a "
    "policy can be checked, and tuned or trained, for that robot instead of compromising across a range (15.3 showed "
    "what the compromise costs). Training for it is not guaranteed to be easy, though: a single fixed robot can be a "
    "harder target than a range, and this Part does not test it. A fleet has many sets of physics; identifying each "
    "robot and training a policy for each is costly, and "
    "one randomised policy covers them all. A payload that changes between tasks makes any identified value stale: "
    "that calls for randomisation, or for estimating the physics online (15.5). And a log of a balanced pole cannot "
    "pin the parameters down: in 15.4 the error hardly rose away from the true values on such a log, and the fit "
    "went astray.")

# ------------------------------------------------------------------------------------------------------ 15.5
CELLS.append(md(r"""
## 15.5 Adapt online: a teacher and a student

There is a third way between "one policy for all robots" and "measure the robot first": let the policy find out,
while it runs, which robot it is on. It works in two stages.

1. **The teacher** is trained across randomised physics like the randomised policy, with one difference: it is
   *told* the physics of its robot, as extra inputs. Knowing the pole length, the motor's gain and the delay, it need
   not play safe; it can act for the robot it is on. In a simulator the physics are known, so this is free.
2. On a real robot nobody tells you the physics, but the recent past does: how far the cart moved after a push says
   how strong the motor is, how long the push took to show says how late it arrives, how fast the pole swings says
   how long it is. **The student** is a network that reads the last 16 (observation, command) pairs and estimates
   the teacher's extra inputs. At run time the frozen teacher acts on the student's estimate.

The idea comes from privileged learning (Chen and colleagues, *Learning by Cheating*, CoRL 2019, for driving), and
it has become a common way for legged robots to cross the gap: Lee and colleagues trained a teacher that sees the
terrain and its contacts and a student that imitates it from proprioceptive history (*Learning Quadrupedal
Locomotion over Challenging Terrain*, Science Robotics 2020); RMA (Kumar, Fu, Pathak and Malik, *RMA: Rapid Motor
Adaptation for Legged Robots*, RSS 2021) estimates a compact encoding of the physics from the last half second of
states and actions. The cart-pole student is a simpler relative of RMA's: it estimates the physical quantities
themselves.

**A harder family of robots.** On the test range there is nothing left to win: the randomised policy already holds
the real robot and almost every robot drawn from the range. So this section uses a much wider family: the gain
from 0.3 to 1.5 (a factor of five between the weakest and the strongest motor), the pole from 0.3 to 1.2 m, the
same masses and delays. A policy that cannot tell a weak motor from a strong one must now choose one command per
state for both; a weak motor needs full pushes to pump the pole up, and on a strong one the same pushes overshoot.
"""))

CELLS.append(code(r"""
WIDE_FAMILY = {"l": (0.3, 1.2), "mp": (0.05, 0.3), "gain": (0.3, 1.5), "delay": (0, 2)}
print("wide family:", WIDE_FAMILY)
for name, policy in [("nominal policy", nominal_policy), ("randomised over the test range (15.3)", dr_policy)]:
    print(f"{name:40s} upright share on 400 robots drawn from the wide family: "
          f"{upright_share(policy, pole_envs(400, family=WIDE_FAMILY)):.3f}")
print(f"{'   (randomised, stored in cartpole_dr.pt)':40s} {dr_stored['wide']:.3f}")
"""))

CELLS.append(md(r"""
The teacher is `ppo_train` with `extra_obs=lambda e: e.privileged()`, on `Redrawn` over the wide family, for
4,000,000 steps. `privileged()` returns $[m_c, m_p, l, \text{gain}, \text{delay}]$, each scaled so that the ends of
the cart-pole's default ranges (`DEFAULT_RANGES`; for $l$, $m_p$, the gain and the delay these are the *test*
range) map to $-1$ and $1$. On the wide family the values therefore reach about $\pm 2$; nothing clips them, and
the network takes them as they are. That is as many steps as the randomised policy of 15.3, more than this
notebook trains live a second time, so the teacher is loaded from `cartpole_teacher.pt` (with `TRAIN = True` the
cell trains it again). For comparison, `cartpole_dr_wide.pt` is a policy randomised over the same wide family and
*not* told the physics, trained for twice the teacher's budget, 8,000,000 steps.
"""))

CELLS.append(code(r"""
teacher_model, teacher_norm, teacher_config, teacher_metrics = hub.load_ppo("cartpole_teacher.pt")
wide_model, wide_norm, wide_config, wide_metrics = hub.load_ppo("cartpole_dr_wide.pt")
if TRAIN:
    torch.set_num_threads(2)
    for label, config, stored in [("teacher", teacher_config, teacher_metrics),
                                  ("wide randomised", wide_config, wide_metrics)]:
        print(f"TRAIN: the {label}, {scaled(config['total_steps'], 65_536):,} steps (the shipped run's training: "
              f"{stored['train_wall_seconds'] / 60:.1f} minutes of wall time on 2 threads, measured on the build "
              "machine under load; a laptop may differ)")
    extra = lambda e: e.privileged()
    teacher_model, teacher_norm, _ = ppo_train(
        Redrawn(BatchedCartPole(teacher_config["n_envs"], seed=teacher_config["seed"]), WIDE_FAMILY),
        scaled(teacher_config["total_steps"], 65_536), lr=teacher_config["lr"], seed=teacher_config["seed"],
        extra_obs=extra)
    wide_model, wide_norm, _ = ppo_train(
        Redrawn(BatchedCartPole(wide_config["n_envs"], seed=wide_config["seed"]), WIDE_FAMILY),
        scaled(wide_config["total_steps"], 65_536), lr=wide_config["lr"], seed=wide_config["seed"])
teacher_policy = ppo_policy(teacher_model, teacher_norm, lambda e: e.privileged())
wide_policy = ppo_policy(wide_model, wide_norm)
print("teacher:", {k: teacher_config[k] for k in ("total_steps", "extra_obs", "seed")},
      "| extra inputs", teacher_config["extra_dim"])
print(f"stored, 400 robots of the wide family: teacher {teacher_metrics['wide']:.4f}, wide randomised "
      f"{wide_metrics['wide']:.4f}")


def told(physics):
    '''The teacher acting as if every robot had the nominal physics with the parameters in `physics` changed.'''
    claimed = pole_envs(1, physics).privileged()                  # (1, 5): the same claim for every robot
    return ppo_policy(teacher_model, teacher_norm, lambda e: claimed.expand(e.n, -1))


print(f"\non the real robot (100 episodes): the teacher told the real physics "
      f"{upright_share(teacher_policy, pole_envs(100, REAL_ROBOT)):.2f}; told the nominal physics "
      f"{upright_share(told({}), pole_envs(100, REAL_ROBOT)):.2f}")
"""))

CELLS.append(md(r"""
**What to notice.** The teacher holds the real robot when it is told the truth, and fails it every time when it is
told the nominal physics: it really uses its extra inputs, so it is only as good as what it is told. On a real
robot something must supply them. That is the student's job.

The student's pieces: `History` keeps the last 16 normalised observations, each with the command sent just before
it; `Estimator` is a plain network from the flattened history to the five privileged numbers; `Student` puts the
frozen teacher behind it. One design choice: the physics do not change within an episode, so every guess is
evidence about the same five numbers, and once the history is full (16 steps, 0.32 s) the student acts on the
**mean of its guesses** since then instead of the latest one. The library's reasoning: the latest guess moves with every
wobble of the pole, the teacher's pushes move with the guess, and the history the next guess reads moves with the
pushes, a loop that could keep a wobble going; the mean cuts it. Whether that matters for this student is measured
below.
"""))

CELLS.append(src("learn.adapt", "History", "Estimator", "Student"))

CELLS.append(md(r"""
**How the student is trained.** The obvious way is regression: run the teacher on the true physics, record (history,
physics) pairs, fit. The risk is the one Part 16 meets in imitation learning: at run time the teacher acts on the
student's estimate, not on the truth, so the student's own small errors can lead into states that the teacher, with
perfect knowledge, never visited, and no history in the data looks like them. DAgger is the guard against that: from
the second iteration on, the teacher acts on the *student's* estimate, and the student learns from the states its
own mistakes lead to, labelled with the true physics. This is how RMA trains its adaptation module (on rollouts
that use its own estimates), and it is what `train_student` does by default (`act_on_estimate=True`). The data of
every iteration are kept and fitted together, and the iterate that scores best on held-out robots (never the test
robots) is returned. Whether the guard was needed here is a question the stored seed runs answer, after the code.
"""))

CELLS.append(src("learn.adapt", "train_student"))

CELLS.append(code(r"""
student_file = hub.load_checkpoint("cartpole_student.pt")
student_config, student_stored = student_file["config"], student_file["metrics"]
print("cartpole_student.pt:",
      {k: student_config[k] for k in ("iterations", "horizon", "hidden", "keep", "act_on_estimate")})
print(f"stored, 400 robots of the wide family: {student_stored['wide']:.4f} (its training: "
      f"{student_stored['train_wall_seconds'] / 60:.1f} minutes of wall time on 2 threads, measured on the build "
      "machine under load)")
if TRAIN:
    print(f"TRAIN: the student, {scaled(student_config['iterations'], 2)} iterations of 256 episodes, "
          "on the teacher above (the shipped run's training: "
          f"{student_stored['train_wall_seconds'] / 60:.1f} minutes of wall time on 2 threads, measured on the "
          "build machine under load; a laptop may differ)")
    torch.set_num_threads(2)
    n_valid = scaled(student_config["validate_episodes"], 8)
    student_estimator, student_log = train_student(
        BatchedCartPole(student_config["n_envs"], seed=student_config["seed"]), teacher_model, teacher_norm,
        WIDE_FAMILY,
        iterations=scaled(student_config["iterations"], 2), horizon=student_config["horizon"],
        hidden=tuple(student_config["hidden"]), lr=student_config["lr"], keep=student_config["keep"],
        steps_per_iteration=scaled(student_config["steps_per_iteration"], 4), batch_size=student_config["batch_size"],
        seed=student_config["seed"], validate_every=student_config["validate_every"],
        validate=lambda e: upright_share(Student(teacher_model, teacher_norm, e, n_valid),
                                         pole_envs(n_valid, family=WIDE_FAMILY, seed=student_config["valid_seed"])))
    student_scores, student_best = student_log["valid"], student_log["best"]
else:
    student_estimator, _, _ = hub.load_student("cartpole_student.pt", "cartpole_teacher.pt")   # refuses another teacher
    student_scores, student_best = student_stored["valid"], student_stored["best"]
print(f"scores on held-out robots every {student_config['validate_every']} iterations:",
      [round(v, 3) for v in student_scores], "-> iterate", student_best, "kept")


def student_policy(n, average=True):
    '''A student for n environments, the frozen teacher acting on its estimate (on its latest guess if not average).'''
    return Student(teacher_model, teacher_norm, student_estimator, n, average=average)
"""))

CELLS.append(md(r"""
Was DAgger needed? When the checkpoints were built, the student was trained on three seeds, each on the teacher of
its own seed, and the same three were trained again with `act_on_estimate=False`: plain regression on the teacher's
own episodes, everything else equal. Both are stored in `cartpole_student.pt`'s `seed_runs`.
"""))

CELLS.append(code(r"""
dagger_runs = student_stored["seed_runs"]
regression_runs = dagger_runs["regression_only"]
print("act_on_estimate in the control:", regression_runs["settings"]["act_on_estimate"],
      "| same teachers as the DAgger students:", regression_runs["teachers"] == dagger_runs["teachers"])
print(f"{'seeds ' + str(dagger_runs['seeds']):28s}{'wide family (400)':>26s}{'real robot':>22s}"
      f"{'1 m pole, gain 0.6, delay 2':>32s}")
for name, runs in [("DAgger (shipped: seed 0)", dagger_runs), ("plain regression", regression_runs)]:
    print(f"{name:28s}" + "".join(f"{' / '.join(f'{v:.3g}' for v in runs[key]):>{w}s}"
                                  for key, w in (("wide", 26), ("real", 22), ("real2", 32))))
"""))

CELLS.append(md(r"""
**What to notice.** On these three seeds, plain regression is not worse than DAgger: on the wide family it is
ahead on two seeds and behind on one, by at most a few points; on the 1 m, weak, delayed robot it is ahead on every
seed; both hold the real robot almost always. So DAgger bought nothing measurable here, and why is not measured.
That is not a reason to drop it in general: it guards against a failure (the student's errors leading somewhere the
data never went) that this task did not provoke on these seeds, and systems that adapt richer robots, RMA among
them, train this way. What was measured here cannot tell which of the two your robot needs; trying both can.
"""))

CELLS.append(md(r"""
Watch the student work out a robot from the wide family that the step-one policies never met: a 1 m pole of
0.25 kg, a motor with 60% of the nominal force, and two steps of delay. The next cell runs it in 100 episodes,
records its guess at every step and the mean it acts on, and converts both from the scaled privileged numbers back
to physical units.
"""))

CELLS.append(code(r"""
LONG_WEAK = {"l": 1.0, "mp": 0.25, "gain": 0.6, "delay": 2}
mid = torch.tensor([(DEFAULT_RANGES[k][0] + DEFAULT_RANGES[k][1]) / 2 for k in ("mc", "mp", "l", "gain", "delay")])
half = torch.tensor([(DEFAULT_RANGES[k][1] - DEFAULT_RANGES[k][0]) / 2 for k in ("mc", "mp", "l", "gain", "delay")])
with torch.no_grad():
    env, student = pole_envs(100, LONG_WEAK), student_policy(100)
    obs, guesses, estimates, angles = env.reset(), [], [], []
    student.reset()
    for _ in range(env.episode_steps - 1):
        obs, *_ = env.step(student(obs, env))
        guesses.append(student.guess * half + mid)                    # physical units, (100, 5)
        estimates.append(student.estimate * half + mid)
        angles.append(torch.atan2(obs[:, 2], obs[:, 1]).abs())
guesses, estimates, angles = torch.stack(guesses), torch.stack(estimates), torch.stack(angles)    # (T, 100, ...)
seconds = 0.02 * np.arange(1, len(guesses) + 1)
up_by = (angles < 0.2).float().mean(1)                                # share of episodes with the pole up, per step
fig, axes = plt.subplots(1, 4, figsize=(14, 3.2))
for ax, (k, i, unit) in zip(axes, [("gain", 3, ""), ("delay", 4, " (steps)"), ("l", 2, " (m)"), ("mp", 1, " (kg)")]):
    ax.axhline(LONG_WEAK[k], color=INK, lw=1, ls="--", label="true value")
    ax.plot(seconds, guesses[:, :, i].mean(1), color=PALETTE[1], lw=1, label="latest guess (mean over episodes)")
    ax.plot(seconds, estimates[:, :, i].mean(1), color=PALETTE[0], lw=2, label="the estimate it acts on")
    ax.axvline(0.32, color=MUTED, lw=0.8, ls=":")
    lo, hi = WIDE_FAMILY[k]
    ax.set_ylim(lo - 0.1 * (hi - lo), hi + 0.1 * (hi - lo))
    finish(ax, k + unit, "time (s)", None, legend=False)
axes[0].legend(fontsize=7, loc="upper right")
fig.suptitle("The student on a 1 m pole, gain 0.6, delay 2 "
             "(y-axis: the wide family's range; dotted: the history is full)", fontsize=10)
plt.tight_layout(); plt.show()
shown = [s for s in (2, 4, 8, 12, 16, 32, 64, 128, 248) if s < len(guesses)]        # after s + 1 control steps
print("time (s):".ljust(29) + "".join(f"{seconds[s]:7.2f}" for s in shown))
for k, i in [("gain", 3), ("delay", 4), ("l", 2), ("mp", 1)]:
    for name, values in [("guess", guesses), ("estimate", estimates)]:
        print(f"{k:5s} {name:8s} (true {LONG_WEAK[k]:g}):".ljust(29)
              + "".join(f"{values[s, :, i].mean():7.2f}" for s in shown))
print("pole up (share of episodes):".ljust(29) + "".join(f"{up_by[s]:7.2f}" for s in shown))
"""))

CELLS.append(md(r"""
**What to notice**

* The motor gain and the delay are read within a handful of steps, about a tenth of a second, during the first
  hard pushes of the swing-up. The pole length takes a little longer, about a quarter of a second.
* The pole mass is never found: the estimate the student acts on stays between 0.17 and 0.20 kg, near the middle
  of its range (0.175 kg), against a true 0.25. As in 15.4, the mass barely changes how the cart answers a push,
  and 16 steps are far too few to see it.
* Once the pole is up (the last row: from about 2.5 s on), the pushes are small and the history says little; the
  latest guesses of the length and the delay drift away from the truth, the delay below one step. The mean the
  student acts on drifts more slowly, since it remembers the informative steps of the swing-up.

Does averaging help? The next cell runs the shipped student both ways, on its latest guess at every step and on
the mean, on 400 robots of the wide family and on the robot above, each with two different sets of starting states
and robots (evaluation seeds 12345 and 777), since one draw can mislead.
"""))

CELLS.append(code(r"""
print("12 evaluations of 100 or 400 episodes: about 4 to 7 s on the build machine's CPU, under load "
      "(a laptop may differ)")
pole_seeds = (POLE_SEED, 777)
print(f"{'evaluation seeds ' + ' / '.join(map(str, pole_seeds)):32s}{'wide family (400)':>22s}"
      f"{'1 m pole, gain 0.6, delay 2':>30s}")
rows = [("student on its latest guess", lambda n: student_policy(n, average=False)),
        ("student on its mean estimate", lambda n: student_policy(n, average=True)),
        ("teacher told the truth", lambda n: teacher_policy)]
for label, make in rows:
    wide = [upright_share(make(400), pole_envs(400, family=WIDE_FAMILY, seed=s)) for s in pole_seeds]
    long_weak = [upright_share(make(100), pole_envs(100, LONG_WEAK, seed=s)) for s in pole_seeds]
    print(f"{label:32s}{' / '.join(f'{v:.3f}' for v in wide):>22s}{' / '.join(f'{v:.2f}' for v in long_weak):>30s}")
"""))

CELLS.append(md(r"""
**What to notice.** On the long, weak robot the mean holds the pole more often than the latest guess with both
evaluation seeds. On the wide family as a whole the two are within a few points of each other, and which is ahead
depends on the draw. So for this student, averaging matters on some robots and not measurably on the family as a
whole. Either way, the student comes close to the teacher that is told the truth.

Now the comparison this section was built for: the four policies on the wide family. The bars are the policies
above (the shipped files, unless `TRAIN` is set) on 400 robots drawn from the wide family. One run of a training is
one draw, so the dots add every training seed measured when the checkpoints were built, the shipped one among them
(each file's `seed_runs`; the policy randomised over the test range was measured on the wide family for its shipped
seed only).
"""))

CELLS.append(code(r"""
policies_15 = {"randomised over the test range": (dr_policy, dr_stored),
               "randomised over the wide family": (wide_policy, wide_metrics),
               "teacher (told the physics)": (teacher_policy, teacher_metrics),
               "student (infers them)": (None, student_stored)}
fig, (left, right) = plt.subplots(1, 2, figsize=(13, 3.8), gridspec_kw={"width_ratios": [1.1, 1]})
colours = [PALETTE[2], PALETTE[3], PALETTE[6], PALETTE[4]]          # blue stays the nominal policy's colour
for x, (name, colour) in enumerate(zip(policies_15, colours)):
    policy, stored = policies_15[name]
    live = upright_share(policy if policy is not None else student_policy(400), pole_envs(400, family=WIDE_FAMILY))
    left.bar(x, live, color=colour, alpha=0.75)
    runs = stored["seed_runs"]
    seeds, values = (runs["seeds"], runs["wide"]) if "wide" in runs else ([runs["shipped"]], [stored["wide"]])
    left.plot(np.full(len(values), x) + np.linspace(-0.15, 0.15, len(values)), values, "o", color=INK, ms=4,
              label="one training seed (stored)" if x == 1 else None)
    print(f"{name:32s} this notebook {live:.4f}   stored {stored['wide']:.4f}   seeds {seeds}: "
          + " / ".join(f"{v:g}" for v in values))
    right.plot([0.3, 0.4, 0.6, 0.8, 1.0, 1.2, 1.5], stored["wide_sweep"]["gain"], "o-", color=colour, label=name)
teacher_runs, wide_runs = teacher_metrics["seed_runs"], wide_metrics["seed_runs"]
half_budget = wide_runs["half_budget"]
print(f"randomised over the wide family with half the budget ({half_budget['settings']['total_steps']:,} steps), "
      f"seeds {half_budget['seeds']}: " + " / ".join(f"{v:g}" for v in half_budget["wide"]))
assert teacher_runs["seeds"] == wide_runs["seeds"]
print(f"teacher minus randomised over the wide family, seeds {teacher_runs['seeds']}: "
      + " / ".join(f"{100 * (t - w):+.1f}" for t, w in zip(teacher_runs["wide"], wide_runs["wide"])) + " points")
left.set_xticks(range(4), [n.replace(" (", "\n(").replace(" over", "\nover") for n in policies_15], fontsize=8)
left.set_ylim(0, 1.02)
finish(left, "400 robots of the wide family (bars: the policies above)", None, "success", legend=False)
left.legend(fontsize=8, loc="lower left")
right.axvspan(*TEST_RANGE["gain"], color=GRID, alpha=0.6, lw=0, label="shaded: the test range")
right.set_ylim(-0.03, 1.03)
finish(right, "Motor gain alone, the rest nominal (stored, 100 episodes each)", "motor gain", "success", legend=False)
right.legend(fontsize=8, loc="lower right")
plt.tight_layout(); plt.show()
print("\nnamed robots of the wide family, stored (100 episodes each; the rest nominal; rand. test and rand. wide: "
      "randomised over the test range and over the wide family):")
print(f"{'':36s}" + "".join(f"{h:>13s}" for h in ("rand. test", "rand. wide", "teacher", "student")))
for robot in dr_stored["robots"]:
    print(f"{robot:36s}" + "".join(f"{policies_15[n][1]['robots'][robot]:13.2f}" for n in policies_15))
"""))

CELLS.append(md(r"""
**What to notice**

* On every seed trained, the teacher beats the policy randomised over the same family, by 7.5 to 45.5 points (the
  printed differences), and it is far more consistent from seed to seed. Randomised training over a family this
  wide is a lottery: the same recipe gave anything from about a third to three quarters, and with half the budget
  from almost nothing to two thirds; doubling the budget did not make it reliable. That unreliability is itself the
  lesson. When one policy must compromise between a 0.3 and a 1.5 gain, how well it compromises depends on where
  training happens to settle.
* The student, which is never told anything, comes within a few points of its own teacher on every seed.
* The step-one policy, randomised over the narrower test range, does well here too, better than the shipped policy
  randomised over the wide family itself (one seed of it was measured). No fixed policy is hopeless; what knowing,
  or inferring, the physics bought here is consistency and some points, not a different league.
* Single robots are noisy examples, not rankings: in the table each of the four does badly on some robot (the
  teacher on the real robot given a strong motor), and the gain sweep separates them only at its weak end,
  where the policy randomised over the wide family collapses and the student holds on.
"""))

CELLS += quiz_cells("15.3",
    "A student network reads a drone's last 16 steps of motion and motor commands, and estimates two things: the "
    "mass of the camera it carries (0 to 30 g on a 1.5 kg drone) and its motors' thrust gain (0.6 to 1.4 of the "
    "datasheet value). After a fifth of a second of hard climbing, what is the most likely outcome?",
    ["It reads the thrust gain well and the camera's mass hardly at all: over their ranges the gain changes the "
     "response to a command far more",
     "It reads both equally well, because each is a single constant that does not change during the flight and so "
     "can be averaged over the steps",
     "It reads the camera's mass better, because a mass is fixed at assembly while a thrust gain also moves with "
     "the battery's voltage",
     "It reads neither from motion alone: only a sensor that measures each quantity directly, such as a scale or a "
     "thrust stand, can tell them"], "A",
    "A history can only reveal what changes the robot's response to its commands, in proportion to how much it "
    "changes it. 30 g on 1.5 kg changes the drone's acceleration by about 2%; a thrust gain between 0.6 and 1.4 "
    "changes it by up to 40% either way. The cart-pole's student read the motor gain within about a tenth of a second "
    "and never the pole mass, whose pull on the cart is small next to the cart's own inertia. Being constant within a "
    "flight makes a quantity worth averaging, but averaging cannot reveal what the data do not contain. That a thrust "
    "gain also drifts with the battery's voltage is a reason to keep estimating it over a long flight; it does not "
    "make it harder to read in a fifth of a second. And inferring physics from motion is exactly what the student and "
    "the system identification of 15.4 do.")

# ------------------------------------------------------------------------------------------------------ 15.6
CELLS.append(md(r"""
## 15.6 The same story on legs

Back to the planar walker of Part 14: a torso on two legs in MuJoCo, six joints driven by torques, a control step of
8 ms. `walker_nominal.pt` is Part 14's walking policy, trained in the nominal world. `walker_dr.pt` continues its
training (3,000,000 more steps) with randomised physics: every 1,000 control steps (the length of an episode) each
walker draws, taking it at its next reset, a mass scale from ×0.85 to ×1.15 (every body), a friction coefficient
from 0.7 to 1.3 (floor and feet), a motor strength from ×0.9 to ×1.1, a command delay of 0, 1 or 2 control steps,
and sensor noise of standard deviation 0 to 0.02.

How the two compare was measured when the files were built, on the same 100 starting states for every robot and
both policies: 1,800 walks of 8 seconds, too many to repeat here, so the table is stored in `walker_dr.pt` and
printed below (`python tools/train/nb4.py walker_dr` rebuilds the file and measures the table again). With
`TRAIN = True` the next cell runs the fine-tune again, from `walker_nominal.pt` (Part 14's walker, loaded as shipped)
with the settings stored in `walker_dr.pt`; the measurements printed below stay those of the shipped file.
A **fall** is an episode that ends before its 8 seconds because the torso dropped or tipped too far; the cost of
transport (energy per metre and per unit of weight) is that of the episodes that did not fall.
"""))

CELLS.append(code(r"""
from r101.envs.walker import make_walker, WalkerParams, DEFAULT_RANGES as WALKER_RANGES, TorchEnv, VecWalker
walker_files_15 = {who: hub.load_ppo(f"walker_{who}.pt") for who in ("nominal", "dr")}   # (model, norm, config, metrics)
walker_dr_config, walker_dr_metrics = walker_files_15["dr"][2], walker_files_15["dr"][3]
print("walker_dr.pt:", {k: walker_dr_config[k] for k in ("init", "total_steps", "redraw_every", "seed")})
print("ranges:", walker_dr_config["ranges"])


class RedrawnWalkers15(TorchEnv):
    '''The walkers seen through tensors, with new physics drawn from `ranges` for every walker every `every` control
    steps (each walker takes its draw at its next reset): the fine-tune's environment, as the registry trains it.'''

    def __init__(self, env, ranges, every, seed):
        super().__init__(env, "cpu")
        self.ranges, self.every, self.rng, self.calls = ranges, every, np.random.default_rng(seed + 1), 0
        env.randomize(ranges, self.rng)
        env.reset()

    def step(self, action):
        out = super().step(action)
        self.calls += 1
        if self.calls % self.every == 0:
            self.env.randomize(self.ranges, self.rng)
        return out


if TRAIN:
    walker_dr_steps = scaled(walker_dr_config["total_steps"], 8_192)
    print(f"TRAIN: fine-tuning {walker_dr_config['init']} for {walker_dr_steps:,} steps of randomised walkers (the "
          f"shipped run's training: {walker_dr_metrics['train_seconds'] / 60:.0f} minutes of wall time on one thread, "
          "measured on the build machine under load; a laptop may differ)")
    torch.set_num_threads(1)                                        # as the shipped walker files were trained
    start = time.perf_counter()
    tuned_model, tuned_norm, _, _ = hub.load_ppo(walker_dr_config["init"])   # a fresh copy: training changes it
    with torch.no_grad():                                           # a trained policy's noise has shrunk: give it
        tuned_model.log_std.fill_(float(np.log(walker_dr_config["init_std"])))   # room to explore again
    tuned_model, tuned_norm, _ = ppo_train(
        RedrawnWalkers15(make_walker(walker_dr_config, walker_dr_config["n_envs"], seed=walker_dr_config["seed"]),
                         walker_dr_config["ranges"], walker_dr_config["redraw_every"], walker_dr_config["seed"]),
        walker_dr_steps, seed=walker_dr_config["seed"], model=tuned_model, obs_norm=tuned_norm,
        mirror=(VecWalker.mirror_obs, VecWalker.mirror_action) if walker_dr_config["ppo"]["mirror_coef"] else None,
        **walker_dr_config["ppo"])
    torch.set_num_threads(2)
    walker_files_15["dr"] = (tuned_model, tuned_norm, walker_dr_config, walker_dr_metrics)
    print(f"trained in {time.perf_counter() - start:.0f} s. The clip below runs this policy; every measurement printed "
          "in this section (and the table) is the shipped walker_dr.pt's, measured on that file")
for who, (_, _, _, m) in walker_files_15.items():
    print(f"walker_{who}.pt, nominal world (100 episodes): speed {m['speed']:.2f} m/s, no fall {m['no_fall']:.0%}, "
          f"cost of transport {m['cot']:.3f}")
world = walker_dr_metrics["randomised_world"]
print(f"walker_dr.pt on {world['episodes']} robots drawn from its training ranges: no fall {world['no_fall']:.0%}")
"""))

CELLS.append(code(r"""
table_15 = walker_dr_metrics["perturbations"]
print(f"{'robot (the rest nominal)':52s}{'nominal policy':>26s}{'randomised policy':>26s}")
print(f"{'':52s}" + "   falls  speed    CoT" * 2)
for robot, row in table_15.items():
    print(f"{robot:52s}" + "".join(f"{r['falls']:8.0%}{r['speed']:7.2f}{r['cot_no_fall']:7.3f}".replace("nan", "  —")
                                   for r in (row["nominal"], row["randomised"])))
print(f"(100 episodes per robot and policy; speed in m/s until the episode ended; CoT of the episodes that did not fall)")

fig, ax = plt.subplots(figsize=(9.5, 4.4))
y = np.arange(len(table_15))
for k, (who, colour) in enumerate([("nominal", PALETTE[0]), ("randomised", PALETTE[2])]):
    falls = [row[who]["falls"] for row in table_15.values()]
    ax.barh(y + (-0.2 if k == 0 else 0.2), falls, height=0.38, color=colour, label=f"{who} policy")
    for yy, f in zip(y + (-0.2 if k == 0 else 0.2), falls):
        ax.text(f + 0.01, yy, f"{f:.0%}", va="center", fontsize=7, color=INK2)
ax.set_yticks(y, list(table_15), fontsize=8)
ax.invert_yaxis()
ax.set_xlim(0, 1.08)
finish(ax, "Falls of the walker, 100 episodes per robot", "share of episodes that fell", None, legend=False)
ax.legend(loc="upper right", fontsize=8)
plt.tight_layout(); plt.show()
"""))

CELLS.append(md(r"""
**What to notice**

* **The nominal world.** Neither policy falls and both walk at the commanded 1.20 m/s; the randomised one spends
  about 10% more energy per metre (cost of transport 0.548 against 0.500). That is what the randomisation cost.
* **One change at a time** (a 15% heavier body, friction 0.75, motors 10% weaker, one step of delay): the nominal
  policy already copes, falling in at most 1% of the episodes. The randomised one falls in none, so on single
  changes it bought next to nothing in falls (there was next to nothing to buy). It keeps its speed (1.20 to
  1.21 m/s, where the nominal policy speeds up to 1.25 to 1.29 under the heavier body, the weaker motors and the
  delay) and, with one step of delay, it spends far less energy (0.577 against 0.798).
* **Two steps of delay** (16 ms): the nominal policy falls in 99% of the episodes, the randomised one in none. This
  is where randomisation made the difference, as the cart-pole's delay cliff in 15.2 would suggest.
* **The three physical changes together** (heavier, slipperier, weaker): the nominal policy falls every time, the
  randomised one in about half the episodes (47%). It is better, but it does not walk this robot reliably, although
  every one of its values lies inside the ranges it was trained on. (With one step of delay added as well it falls
  in 27%: less, not more. That was measured, not explained, and it does not make that robot easier in general.)
* **Beyond the ranges** (×1.3, friction 0.5, ×0.8) both policies fall every time.

Why does a robot *inside* the training ranges still trip the randomised policy? Because uniform sampling almost
never draws it.
"""))

CELLS.append(code(r"""
rng = np.random.default_rng(0)
draws = [WalkerParams.sample(rng) for _ in range(100_000)]          # the fine-tune's own sampler, 100,000 robots
(m_lo, m_hi), (f_lo, f_hi), (s_lo, s_hi) = (WALKER_RANGES[k] for k in ("mass_scale", "friction", "motor_scale"))
heavy, slippery, weak = m_hi - 0.1 * (m_hi - m_lo), f_lo + 0.1 * (f_hi - f_lo), s_lo + 0.1 * (s_hi - s_lo)
corner = np.mean([p.mass_scale >= heavy and p.friction <= slippery and p.motor_scale <= weak for p in draws])
print(f"the worst tenth of each range: mass scale >= {heavy:.3f}, friction <= {slippery:.2f}, motor scale <= {weak:.2f}")
print(f"share of the draws with all three in their worst tenth: {corner:.2%} (0.1 cubed = {0.1 ** 3:.1%})")
print(f"share of the draws with two steps of delay: {np.mean([p.delay == 2 for p in draws]):.1%}")
episodes = walker_dr_config["total_steps"] // walker_dr_config["redraw_every"]
print(f"the fine-tune drew a new robot every {walker_dr_config['redraw_every']:,} steps of each walker: "
      f"{episodes:,} robots in {walker_dr_config['total_steps']:,} steps, so about {episodes * 0.1 ** 3:.0f} "
      "in that corner")
"""))

CELLS.append(md(r"""
**What to notice.** The combined robot sits in the corner where all three physical parameters are near their worst
at once: one draw in a thousand. In its whole fine-tune the randomised walker met a robot like it only a handful of
times, while it met a delay of two steps in about a third of its episodes. Randomisation makes a policy robust to
what it *often* meets. Corners need wider ranges (whose own corner then needs covering), sampling that favours hard
draws, or curricula that widen the ranges as the policy improves (OpenAI's automatic domain randomisation, below).

A clip of the first of the table's 100 episodes, on two robots: two steps of delay, and the three physical changes
together. A panel marks the moment its walker falls, if it falls while filmed; the cell also says how each filmed
episode ended and counts falls over the first 8 episodes, so that one episode is not read as the rule.
"""))

CELLS.append(code(r"""
WALKER_ROBOTS_15 = {"delay 2 steps": WalkerParams(delay=2),
                    "heavier, slipperier, weaker": WalkerParams(mass_scale=1.15, friction=0.75, motor_scale=0.9)}


@torch.no_grad()
def walk_15(who, params, n=8, steps=1000, film_steps=600, film_every=10, size=(240, 180)):
    '''Run walker_<who>.pt on n walkers with `params`, from the first n starting states of the table, for one episode
    of `steps` control steps; returns the step at which each fell (-1: it did not) and frames of walker 0 every
    `film_every` steps during the first `film_steps` (after a fall, its last frame repeated).'''
    model, norm, config, _ = walker_files_15[who]
    env = make_walker(config, n, seed=walker_dr_metrics["eval_seed"], params=params)
    obs, running, fell_at, frames = env.reset(), np.ones(n, bool), np.full(n, -1), []
    for t in range(steps):
        if t < film_steps and t % film_every == 0:
            frames.append(env.render(0, *size) if running[0] else frames[-1])
        action = model.act(norm(torch.as_tensor(obs, dtype=torch.float32)), deterministic=True)[0].numpy()
        obs, _, terminated, truncated, _ = env.step(np.clip(action, -1, 1))
        fell_at[running & terminated] = t
        running &= ~(terminated | truncated)
    return fell_at, frames


print("4 runs of 8 walkers for 8 s, 240 frames: about 10 to 14 s on the build machine's CPU, under load "
      "(a laptop may differ)")
panels, panel_falls = {}, {}
for robot, params in WALKER_ROBOTS_15.items():
    for who in ("nominal", "dr"):
        fell_at, frames = walk_15(who, params, steps=scaled(1000, 100), film_steps=scaled(600, 100), film_every=10)
        panels[robot, who], panel_falls[robot, who] = frames, fell_at[0]
        name = "nominal" if who == "nominal" else "randomised"
        print(f"{robot:28s} {name:10s} policy: fell in {np.sum(fell_at >= 0)} of 8 episodes; episode 1 (filmed) "
              + (f"fell after {0.008 * (fell_at[0] + 1):.1f} s" if fell_at[0] >= 0 else "walked to the end"))

fig, axes = plt.subplots(2, 2, figsize=(4.8, 3.9))
images, fall_tags = {}, {}
for (robot, who), ax in zip(panels, axes.flat):
    images[robot, who] = ax.imshow(panels[robot, who][0])
    ax.text(0.03, 0.95, robot, transform=ax.transAxes, va="top", fontsize=8, color="white",
            bbox=dict(facecolor="black", alpha=0.55, edgecolor="none", pad=2))   # the robot, inside its panel
    fall_tags[robot, who] = ax.text(0.03, 0.05, f"fell after {0.008 * (panel_falls[robot, who] + 1):.1f} s",
                                    transform=ax.transAxes, va="bottom", fontsize=8, color="white", visible=False,
                                    bbox=dict(facecolor=PALETTE[7], alpha=0.8, edgecolor="none", pad=2))
    ax.axis("off")
for ax, who in zip(axes[0], ("nominal policy", "randomised policy")):
    ax.set_title(who, fontsize=10)
fig.tight_layout()
clip_frames = []
for t in range(len(panels[next(iter(panels))])):
    for key, image in images.items():
        image.set_data(panels[key][t])
        fall_tags[key].set_visible(0 <= panel_falls[key] < 10 * t)        # frame t shows control step 10 t
    clip_frames.append(fig_to_frame(fig))
plt.close(fig)
show_video(clip_frames, fps=12, width=480)
"""))

CELLS.append(md(r"""
**What to notice.** With two steps of delay, the nominal walker stumbles and falls within its first seconds while
the randomised one walks on, as in every one of the 8 episodes. On the heavier, slipperier, weaker robot the
nominal walker hurries (the table's 1.82 m/s against its usual 1.20) until it falls; the randomised one walks this
first episode to the end, but the count printed above it says it falls in about half of them, as the table does.
"""))

# ------------------------------------------------------------------------------------------------------ 15.7
CELLS.append(md(r"""
## 15.7 A checklist for a real deployment

The methods above close the gap in the physics. A deployment meets a few more gaps, and each item below is one that
a policy trained in simulation will meet on hardware.

* **Limits.** Clip every command to what the actuator can do (the cart-pole's motor does it for you) and, on a real
  arm or leg, limit how fast commands may change; a policy trained without limits may rely on bang-bang commands
  that a real motor or gearbox does not survive for long.
* **Smoothing is latency.** A low-pass filter on the commands removes jitter but adds lag, and lag is a gap of its
  own: the policy was trained on a robot that obeyed at once (or with the delays it was randomised over).
* **Sensor noise.** Real velocities are differentiated and filtered encoder readings. Add noise, and filtering lag,
  to the simulated observations in training, at a level measured on the robot.
* **Measure the latency.** Send a step command and time the first visible response in the log; or identify the
  delay as 15.4 did, by comparing the fits of several delays.
* **A safe fallback.** Watch the state against limits (the cart near the end of its rail, the pole spinning) and
  hand control to a simple safe controller (brake the cart, cut the motor) when it leaves them. A learned policy
  outside the states it was trained on can do anything.

Two of these can be measured here: observation noise (`env.obs_noise`, Gaussian noise on all five observations)
and a smoothing filter on the commands, $a_t^{\text{sent}} = \alpha\, a_t + (1 - \alpha)\, a_{t-1}^{\text{sent}}$,
for the policy you would deploy, the randomised one, on the nominal and the real robot. Neither was in its
training.
"""))

CELLS.append(code(r"""
class Smoothed:
    '''policy with its commands low-pass filtered: sent = alpha * new + (1 - alpha) * previous sent.'''

    def __init__(self, policy, alpha):
        self.policy, self.alpha, self.sent = policy, alpha, None

    def reset(self, ids=None):
        if self.sent is None or ids is None:
            self.sent = None
        else:
            self.sent = self.sent.clone()
            self.sent[ids] = 0.0

    def __call__(self, obs, env):
        new = self.policy(obs, env).clamp(-1.0, 1.0)
        self.sent = new if self.sent is None else self.alpha * new + (1 - self.alpha) * self.sent
        return self.sent


def noisy_envs(robot, noise):
    env = pole_envs(100, robot)
    env.obs_noise = noise
    return env


print("14 evaluations of 100 episodes: about 3 to 5 s on the build machine's CPU, under load (a laptop may differ)")
print("randomised policy, 100 episodes each" + "".join(f"{h:>15s}" for h in ("nominal robot", "real robot")))
for noise in (0.0, 0.04, 0.06, 0.08):
    print(f"   observation noise {noise:<17g}" + "".join(f"{upright_share(dr_policy, noisy_envs(robot, noise)):15.2f}"
                                                    for robot in (None, REAL_ROBOT)))
for alpha in (1.0, 0.5, 0.3):
    shares = [upright_share(Smoothed(dr_policy, alpha), pole_envs(100, robot)) for robot in (None, REAL_ROBOT)]
    print(f"   smoothing alpha {alpha:<19g}" + "".join(f"{s:15.2f}" for s in shares))
"""))

CELLS.append(md(r"""
**What to notice**

* The randomised policy shrugs off a little sensor noise and then falls off another cliff: on the nominal robot
  success drops from nearly all episodes to about a third between noise 0.06 and 0.08. On the real robot it falls
  earlier: the gaps add up, and a robot that is harder for the policy leaves it less margin for noise.
* Light smoothing is harmless; heavy smoothing ($\alpha = 0.3$) still holds the nominal robot but loses the real
  one, whose two steps of delay plus the filter's lag are more than the policy was trained for. A filter is a
  delay.

Both cures are the same as before: put the noise, the filter and the measured latency into the simulator, and
randomise them in training.
"""))

# ------------------------------------------------------------------------------------------------------ real robot
CELLS.append(md(r"""
## On a real robot: how legged robots cross the gap today

> Legged robots are where these ideas are used most, because a walking policy is hard to write by hand and easy
> to break on hardware. The recipe that has emerged combines everything in this Part. The list below names a few
> papers that shaped it (one of them on a robot hand); it was written in November 2026, and the field moves fast.
>
> | Year | Work | What it added |
> |---|---|---|
> | 2018 | Tan et al., *Sim-to-Real: Learning Agile Locomotion For Quadruped Robots* (RSS) | identification (an actuator model, simulated latency) plus randomised physics, on the Minitaur |
> | 2019 | Hwangbo et al., *Learning agile and dynamic motor skills for legged robots* (Science Robotics) | an actuator network, learned from the real robot's logs, inside the simulator (ANYmal) |
> | 2019 | OpenAI et al., *Solving Rubik's Cube with a Robot Hand* (arXiv) | automatic domain randomisation: the ranges widen as the policy masters them |
> | 2020 | Lee et al., *Learning Quadrupedal Locomotion over Challenging Terrain* (Science Robotics) | a teacher told the terrain and contacts, a student that imitates it from proprioceptive history |
> | 2021 | Kumar et al., *RMA: Rapid Motor Adaptation for Legged Robots* (RSS) | a compact estimate of the physics from the last half second, trained on the student's own rollouts |
> | 2021 | Rudin et al., *Learning to Walk in Minutes Using Massively Parallel Deep Reinforcement Learning* (CoRL) | thousands of simulated robots on one GPU: a walking policy trained in minutes |
> | 2022 | Miki et al., *Learning robust perceptive locomotion for quadrupedal robots in the wild* (Science Robotics) | a teacher and a student whose recurrent belief encoder weighs noisy terrain heights against proprioception; an hour-long hike in the Alps (ANYmal) |
>
> The common pattern: a simulator made as faithful as identification allows (especially the actuators and the
> latency), randomisation over what remains unknown, often a teacher with privileged information distilled into a
> student that reads its history, and the PD loops of Part 6 underneath, running much faster than the policy.
"""))

# ------------------------------------------------------------------------------------------------------ takeaways
CELLS.append(md(r"""
## Takeaways

* **The reality gap is a cliff, not a slope.** The nominal swing-up policy holds the pole in every simulated
  episode and in none on a robot with a longer pole and a two-step delay. One-parameter sweeps find the cliffs;
  parameters interact, so test on robots with all parameters drawn together too.
* **Domain randomisation** trains one policy for every robot in a range. It fixed the real robot, flattened the
  cliffs inside the range (not always beyond it), and pushed more gently and, on average, more slowly on the
  nominal robot: robustness can cost performance, as a tendency with exceptions. And the training is itself a draw:
  seeds differ.
* **System identification** fits the simulator to a log by minimising the one-step prediction error. It recovered
  the real robot's physics from five seconds of a failed run, and nothing much from a log of a balanced pole: what
  can be identified depends on how much the robot moved. A wrong model structure (the wrong delay) gives
  confident, wrong parameters; compare the errors.
* **A teacher told the physics and a student that infers them** from its last 16 steps, on a much wider family of
  robots, beat randomisation over that same family on every seed trained, and far more consistently. The student
  was trained with DAgger, as RMA trains its estimator; on these seeds plain regression on the teacher's own
  episodes did as well. It reads only what moves the robot: the gain and the delay within a tenth of a second, the
  length soon after, the pole mass never.
* **On legs**, randomisation bought robustness to delay (two steps: 99% falls against none) and to combinations of
  changes (100% against 47%), next to nothing on single changes the nominal walker already survived, for about
  10% more energy per metre. A corner inside its own ranges, drawn about once in a thousand robots, still fells it
  in about half the episodes.
* In the loop of Part 1 these policies fill **plan** and **control**, as in Part 14: they are handed the state (14.1).

**Next: Part 16, imitation: behaviour cloning and DAgger.** Everything so far learned from a reward. Part 16
learns from demonstrations instead, with a scripted expert built on Part 4's inverse kinematics as the teacher,
and meets on its home ground the compounding error that DAgger, the student's training here, was built to guard
against.
"""))
