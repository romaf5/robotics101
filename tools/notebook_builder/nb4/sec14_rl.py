"""Part 14 · RL for robots.

What changes when the agent is a robot (observations, actions, time limits, a reward you write); thousands of
cart-poles stepped at once in PyTorch and what that buys on each device; continuous-action PPO in a page, with an
exercise on value targets under time limits; balance and swing-up trained live, watched at three stages of training;
the cart-pole four ways so far (LQR, iLQR, MPPI, PPO): what each needs and what each costs at run time; a walking
robot from a checkpoint; the reward as the specification (velocity only, the walking reward alone, the walking reward
with a symmetry loss), the reward's term shares and an exercise on an energy term; torques against PD targets.
"""
from common import md, code, src, video, quiz_cells, exercise_cells, measured

PART = 14
CELLS = []

# ------------------------------------------------------------------------------------------------------ header
CELLS.append(md(r"""
---
# Part 14 · RL for robots

Part 9 swung the cart-pole up and held it there with MPPI. It worked without a single derivative, but look at
what it did for every decision, fifty times a second: it simulated 256 possible futures of one second each with the
equations of Part 5, and kept a weighted average. That needs the equations, and it needs the time to run them while
the robot moves. For a cart-pole both are cheap. For a legged robot, whose feet strike the ground and slip, the
equations are hard to write down well and expensive to simulate inside a 20-millisecond control period.

**Reinforcement learning moves that cost from run time to training time.** Let the robot try things, score every
try with a reward, and adjust a policy, a network from what the robot observes to what it does, until the score is
high. The policy needs no equations and no derivatives, and once it is trained a decision is one forward pass of a
small network. The price is experience: millions of tries, far too many for a real robot to make one at a time.
So robots learn in simulation, with many copies running at once, and that is where this Part starts.

You know RL well, PPO included. This Part is about what changes when the agent is a robot: the observations are
physical quantities, the actions are real numbers, an episode can end because the robot failed or only because the
clock ran out, and the reward is something you write yourself.

**What you build**

* A cart-pole that steps tens of thousands of copies at once in PyTorch, and a measurement of what that buys on
  your machine's CPU and GPU.
* PPO for continuous actions, read in one page: a Gaussian policy, vectorised rollouts, normalised observations,
  and value targets that tell a failure from a time limit (which you implement).
* A swing-up learned from its reward alone, live, in under a minute, watched at three stages of its training: what
  it learns first is not what anyone wanted.
* The same cart-pole done four ways so far (LQR, iLQR, MPPI, PPO): what each needs, and what each costs at run time.
* A walking robot trained with the same PPO, and what its specification decides: paid for speed alone it bounds on a
  stiff leg; the walk takes the walking reward and a symmetry loss in training.
* An energy term for a reward (which you write), and the walker driven by torques against PD targets.

**Notation.** The cart-pole is the one of Parts 5, 8 and 9: state $x = [p, \theta, \dot p, \dot\theta]$, with the
cart position $p$ in metres (positive to the right) and the pole angle $\theta$ in radians, $\theta = 0$ upright and
positive counter-clockwise (a positive $\theta$ leans the pole to the left). In RL terms, $o_t$ is the observation
at step $t$, $a_t$ the action, $r_t$ the reward, $\gamma$ the discount, $\pi(a \mid o)$ the policy and $V(o)$ the
critic's estimate of the value of an observation. The angle owns the letter $\theta$ here, so the network's weights
get no letter.
"""))

CELLS.append(video(14))

CELLS.append(code(r"""
# Part 14 uses the batched cart-pole of r101.envs, the PPO of r101.learn (shown below) and one shipped checkpoint.
import copy, inspect
from r101.envs.cartpole import BatchedCartPole
from r101.learn import hub                         # the shipped checkpoints, loaded with clear errors if one is missing
from r101.learn.adapt import ppo_policy            # (obs, env) -> the deterministic action of a PPO network
torch.set_num_threads(2)    # Part 14 trains with 2 threads, as the training registry did
"""))

# ------------------------------------------------------------------------------------------------------ 14.1
CELLS.append(md(r"""
## 14.1 What changes when the agent is a robot

The loop is the one you know: observe, act, collect a reward, repeat. What changes is what each word stands for.

| | In the games and language tasks of an RL course | On a robot |
|---|---|---|
| observation | pixels, tokens, a cell of a grid | physical quantities with units: metres, radians, metres per second |
| action | one of a few choices | real numbers: a force or torque for each motor, or a target position for a motor's own controller |
| time | a step is a move | a step is a control period, here 0.02 s: 50 decisions a second |
| episode end | the game is over | the robot failed (it fell, it left its workspace), **or** we stopped the clock |
| reward | the score of the game | written by you, and the only description of the task the learner ever gets |

**The cart-pole as a learning problem.** `BatchedCartPole` is the cart-pole of Part 5 with these choices:

* **Observation**, five numbers: $o = [p,\ \cos\theta,\ \sin\theta,\ \dot p,\ \dot\theta]$. The angle goes in as its
  cosine and sine because $\theta$ and $\theta + 2\pi$ are the same pose. As a raw number the angle either keeps
  growing while the pole turns (upright is 0, $2\pi$, $4\pi$, ...) or, wrapped, jumps by $2\pi$ as the pole passes
  straight down; either way a network would see very different inputs for one pose.
* **Action**, one number $a \in [-1, 1]$: the force on the cart is $20\,a$ newtons. A larger command is clipped to
  $\pm 1$ by the environment, so whatever a network outputs, the motor stays within its limit.
* **Episode**: 250 steps (5 s). It **terminates** if the cart leaves the rail ($|p| > 2.4$ m): a failure. It is
  **truncated** when the 250 steps are up: nobody failed, we just stopped watching. 14.3 shows why a learner must
  treat the two differently.
* **Reward** for the swing-up, per step:

$$r = 0.04 + 0.96 \cdot \frac{1 + \cos\theta}{2} \cdot \max\!\Big(0,\ 1 - \big(\tfrac{p}{2.4}\big)^2\Big)
\cdot \big(1 - 0.001\,a^2\big).$$

The three factors after 0.96 are "how upright" (1 upright, 0 hanging), "how central" (1 at the middle of the rail,
0 at its ends) and "how gentle" (a full push costs 0.1%). Each lies between 0 and 1, so every step
earns between 0.04 and 1, and the best possible return is 250.

Here are two cart-poles with fixed commands, stepped together: one is left alone, the other is pushed to the right
at full force. `step` returns five things for every environment at once: the next observation, the reward, whether
the episode terminated, whether it was truncated, and an `info` dict.
"""))

CELLS.append(code(r"""
pair = BatchedCartPole(2, task="swingup", seed=0)                  # two cart-poles, each starting hanging down
obs = pair.reset()
print("first observations [p, cos θ, sin θ, p_dot, θ_dot]: hanging (cos θ near -1), slightly disturbed")
print(obs.numpy().round(3) + 0.0)
pair_commands = torch.tensor([[0.0], [1.0]])                       # no push; 20 N to the right at every step
pair_names = ["no push", "full force right"]
ended = torch.zeros(2, dtype=torch.bool)
for step in range(pair.episode_steps):
    obs, reward, terminated, truncated, info = pair.step(pair_commands)
    for i in ((terminated | truncated) & ~ended).nonzero().flatten().tolist():
        how = "terminated: off the rail" if terminated[i] else "truncated: time is up"
        print(f"\n{pair_names[i]}: {how} after {int(info['episode_length'][i])} steps, return {info['episode_return'][i]:.2f}")
        print(f"   info['final_obs'] (the last state of that episode): p = {info['final_obs'][i, 0]:+.2f} m, "
              f"cos θ = {info['final_obs'][i, 1]:+.2f}")
        print(f"   the returned obs (already the next episode):        p = {obs[i, 0]:+.2f} m, cos θ = {obs[i, 1]:+.2f}")
    ended |= terminated | truncated
"""))

CELLS.append(md(r"""
**What to notice**

* All the environments step together, and each one that ends **resets itself inside `step`**. The observation
  returned for it is already the first one of its next episode, so the last state of the old episode is handed back
  separately, in `info["final_obs"]`. That is the contract every vectorised environment in this notebook follows,
  and 14.3 needs `final_obs` for exactly one thing.
* The cart pushed at full force leaves the rail within about half a second: termination. The one left alone hangs
  for all 250 steps and is truncated. Its return is the floor of 0.04 a step, over 250 steps (plus a trace from the
  small swing it starts with).

**A reward that paid for failing.** The first version of this environment used the textbook reward
$\cos\theta - 0.01\,p^2 - 0.001\,a^2$: $+1$ upright, $-1$ hanging. It looks harmless, and it made PPO learn to drive
off the rail. The next cell scores the same two behaviours under both rewards.
"""))

CELLS.append(code(r"""
def first_reward(reached, command):
    '''The swing-up reward this environment had first, from the observation a step reached:
    cos θ - 0.01 p² - 0.001 a².'''
    return reached[:, 1] - 0.01 * reached[:, 0] ** 2 - 0.001 * command[:, 0] ** 2


pair = BatchedCartPole(2, task="swingup", seed=0)
obs, ended = pair.reset(), torch.zeros(2, dtype=torch.bool)
returns = {"this reward": torch.zeros(2), "the first reward": torch.zeros(2)}
lengths = torch.zeros(2)
for step in range(pair.episode_steps):
    obs, reward, terminated, truncated, info = pair.step(pair_commands)
    reached = torch.where((terminated | truncated)[:, None], info["final_obs"], obs)   # the state this step reached
    live = (~ended).float()                                         # count each environment's first episode only
    returns["this reward"] += live * reward
    returns["the first reward"] += live * first_reward(reached, pair_commands)
    lengths += live
    ended |= terminated | truncated
print(f"{'':18s}{'steps':>7s}{'return, this reward':>22s}{'return, the first reward':>27s}")
for i, name in enumerate(pair_names):
    print(f"{name:18s}{lengths[i]:7.0f}{returns['this reward'][i]:22.1f}{returns['the first reward'][i]:27.1f}")
"""))

CELLS.append(md(r"""
**What to notice.** Under the first reward, hanging still for five seconds scores far below zero and driving off
the rail scores much less badly. An untrained policy mostly hangs, and the cheapest improvement it can find is to
end the episode sooner: it learns to crash. Nothing was wrong with PPO; the reward said that the robot's
existence was a cost, and the robot found the way out. (14.3 shows how a learner sees a crash: after a termination
the future is worth exactly nothing, which beats a future of negative rewards.) The reward is the whole
specification of the task, loopholes included; 14.7 comes back to that on a walking robot.

The reward this notebook uses never goes below 0.04, so **every step on the rail earns something, and an episode
that ends early forfeits at least 0.04 for every step it did not run**. Under it, hanging still now beats driving
straight off. Be precise about what that promises. It does not say that every behaviour that crashes earns less than
every behaviour that stays on the rail: a crash that first swings the pole high collects more on the way than
hanging still collects in five seconds. 14.4 shows PPO finding exactly such a behaviour, early in its training,
before it finds something better.

**Where the policy sits.** In the loop of Part 1, a policy trained here fills **plan** and **control**: from the
state it decides the force directly, with no plan at run time. It does not sense or estimate anything: it is handed
the simulator's true state, as every policy of this notebook is (policies that read camera images come in Part 19).
On this cart-pole the action is the force itself, what Part 8's LQR computed. Most learned policies on real robots
output something else: a **target position** for each joint, which a PD controller (Part 6) running at a much higher
rate turns into torques. 14.8 compares the two kinds of action on a walking robot.
"""))

# ------------------------------------------------------------------------------------------------------ 14.2
CELLS.append(md(r"""
## 14.2 Thousands of robots at once

PPO learns **on-policy**: every update is computed from experience collected with the current policy, and then that
experience is thrown away. A swing-up takes about a million and a half steps of it. Collected one step at a time,
every step needs at least two calls: one of the policy network, for the action (and the critic's value), and one of
the simulator. The next cell times exactly that loop, for one cart-pole and the untrained network of 14.3:
"""))

CELLS.append(code(r"""
@torch.no_grad()
def one_at_a_time14(seconds, repeats=3):
    '''Seconds per step of a learner that collects one step at a time: a call of the untrained policy network of 14.3
    (action, log-probability, value), then a step of one cart-pole; the best of `repeats` timings of `seconds` each.'''
    from r101.learn.ppo import ActorCritic                  # the network 14.3 shows: two hidden layers of 64 units
    env, net = BatchedCartPole(1, task="swingup", seed=0), ActorCritic(5, 1)
    obs, best = env.reset(), float("inf")
    for _ in range(repeats):
        steps, start = 0, time.perf_counter()
        while time.perf_counter() - start < seconds:
            action, log_prob, value = net.act(obs)          # one call of the network
            obs, *_ = env.step(action)                      # one step of the simulator
            steps += 1
        best = min(best, (time.perf_counter() - start) / steps)
    return best


torch.set_num_threads(2)                                    # as in the training below
one14 = one_at_a_time14(0.5 if not FAST else 0.05)
print(f"one cart-pole, a network call and a simulator step at a time: {1e3 * one14:.2f} ms per step")
print(f"the swing-up's 1.5 million steps at that rate: {1.5e6 * one14 / 60:.0f} minutes")
"""))

CELLS.append(md(r"""
Most of that time goes into making the calls, not into arithmetic: a step of one cart-pole is a few dozen operations
on four numbers, and the network has two small hidden layers. (The throughput measurement below shows it for the
simulator: a step of 256 cart-poles costs a small multiple of a step of one.) So make every call do more work. The
physics of a thousand cart-poles is the same arithmetic on a thousand numbers: write the equations of motion with
tensor operations, give every quantity one entry per environment, and all of them advance in one call (one call of
the network, likewise, acts for all of them, as 14.3's rollouts do):
"""))

CELLS.append(src("envs.cartpole", "cartpole_dynamics_torch"))

CELLS.append(code(r"""
rng = np.random.default_rng(0)
n = 4096
states = rng.uniform([-2, -np.pi, -3, -8], [2, np.pi, 3, 8], size=(n, 4))       # random [p, θ, p_dot, θ_dot]
forces, pole_masses, pole_lengths = rng.uniform(-20, 20, n), rng.uniform(0.05, 0.3, n), rng.uniform(0.3, 0.9, n)
as_t = lambda a: torch.tensor(a, dtype=torch.float32)

start = time.perf_counter()
batched = cartpole_dynamics_torch(as_t(states), as_t(forces), torch.ones(n), as_t(pole_masses), as_t(pole_lengths))
one_call = time.perf_counter() - start
start = time.perf_counter()
one_by_one = np.array([cartpole_dynamics(states[i], forces[i], CartPoleParams(mp=pole_masses[i], l=pole_lengths[i]))
                       for i in range(n)])                                       # Part 5's model, one cart-pole at a time
loop = time.perf_counter() - start
print(f"{n} cart-poles, each with its own pole: one torch call {1e3 * one_call:.2f} ms, "
      f"{n} calls of Part 5's NumPy model {1e3 * loop:.0f} ms")
print("the two agree to float32 precision:", np.allclose(batched.numpy(), one_by_one, rtol=1e-4, atol=1e-4))
"""))

CELLS.append(md(r"""
`BatchedCartPole` wraps this in an environment: an RK4 step of 0.02 s, the reward and the two kinds of ending, and
the automatic reset of 14.1. Every environment has its own physical parameters (pole length, masses, motor strength
and delay), which Part 15 will vary; here they are all the nominal ones. Its `step` method, as the package defines
it, is printed by the next cell (the whole class is in `r101/envs/cartpole.py`):
"""))

CELLS.append(code(r"""
print(inspect.getsource(BatchedCartPole.step))
"""))

CELLS.append(md(r"""
Three things in it are what make it fast. There is no loop over the environments anywhere: each line works on all
$N$ at once. The environments that ended are found with a single `nonzero()`, the only point in a step at which
Python has to wait for a GPU to finish its work, and only those are reset. And nothing is created per environment: the force, the
reward and the masks are one tensor each.

How much does that buy, and on which device? The next cell steps $N$ cart-poles with random commands for a tenth of
a second (three times, keeping the best) at each of several sizes, on the CPU and, if this machine has one, on its
GPU (`DEVICE`, from the setup cell). For comparison it also draws, as a dashed line, a measurement made when this
environment was built, on a desktop CUDA GPU under WSL2 (Windows' Linux layer, where launching work on the GPU is
slow); that line is not measured on your machine.
"""))

CELLS.append(measured(code(r"""
def synchronise(device):
    '''Wait until the device has finished its queued work: a GPU runs asynchronously, and a timing must include it.'''
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


def steps_per_second(n, device, seconds=0.1, repeats=3):
    '''Cart-pole steps per second (n environments, random commands) on device: the best of `repeats` timings of about
    `seconds` each (the best, because other programs running on the machine can only slow a timing down).'''
    env = BatchedCartPole(n, device=device)
    for _ in range(5):                                          # warm up: a GPU's first steps include one-off set-up
        env.step(2 * torch.rand(n, 1, device=device) - 1)
    best = 0.0
    for _ in range(repeats):
        synchronise(device)
        steps, start = 0, time.perf_counter()
        while time.perf_counter() - start < seconds:
            env.step(2 * torch.rand(n, 1, device=device) - 1)
            steps += 1
        synchronise(device)
        best = max(best, n * steps / (time.perf_counter() - start))
    return best


torch.set_num_threads(2)                                    # as in the training below (the label of the CPU curve)
SIZES_14 = [1, 4, 16, 64, 256, 1024, 4096, 16384, 65536] if not FAST else [1, 256, 4096]
DEVICES_14 = [torch.device("cpu")] + ([DEVICE] if DEVICE.type != "cpu" else [])
CUDA_REFERENCE_14 = {1: 297, 16: 4_414, 256: 48_119, 4096: 806_661, 65536: 15_377_662}   # steps/s, see the text
TIMING_14 = 0.1 if not FAST else 0.01                                                        # seconds per timing
print(f"timing {len(SIZES_14)} sizes on {', '.join(d.type for d in DEVICES_14)}: about "
      f"{3 * len(SIZES_14) * len(DEVICES_14) * TIMING_14 + 1:.0f} s")
throughput_14 = {d.type: [steps_per_second(n, d, TIMING_14) for n in SIZES_14] for d in DEVICES_14}

fig, ax = plt.subplots(figsize=(8.5, 4.2))
for (name, rates), colour in zip(throughput_14.items(), PALETTE):
    ax.plot(SIZES_14, rates, "o-", color=colour, label=f"{name}, measured here" + (" (2 threads)" if name == "cpu" else ""))
ax.plot(list(CUDA_REFERENCE_14), list(CUDA_REFERENCE_14.values()), "s--", color=MUTED,
        label="a desktop CUDA GPU under WSL2 (slow kernel launches),\nmeasured when the environment was built")
ax.axvline(256, color=INK2, lw=1, ls=":")
ax.text(256 * 1.15, 3e2, "256: the size PPO\ntrains with in 14.4", color=INK2, fontsize=9)
ax.set(xscale="log", yscale="log")
finish(ax, "Cart-pole steps per second against the number of environments", "environments stepped together",
       "environment steps per second", legend=False)
ax.legend(loc="upper left", fontsize=9)
plt.tight_layout(); plt.show()

print(f"{'environments':>12s}" + "".join(f"{name:>14s}" for name in throughput_14) + f"{'CUDA (built)':>14s}")
for k, n in enumerate(SIZES_14):
    print(f"{n:12,d}" + "".join(f"{rates[k]:14,.0f}" for rates in throughput_14.values())
          + (f"{CUDA_REFERENCE_14[n]:14,d}" if n in CUDA_REFERENCE_14 else ""))
cpu_rates = dict(zip(SIZES_14, throughput_14["cpu"]))
print(f"\non the CPU, one step of 256 environments takes {256 / cpu_rates[256] / (1 / cpu_rates[1]):.1f} times as "
      f"long as one step of a single environment, for 256 times the experience")
"""), figures=True))

CELLS.append(md(r"""
**What to notice**

* On the CPU the curve climbs almost in proportion to $N$ at first: stepping 256 cart-poles takes a small multiple
  of the time of stepping one (the last printed line), for 256 times the experience, because a step's cost is
  mostly the fixed overhead of calling a few dozen tensor operations, not the arithmetic. Further right the
  arithmetic itself begins to count and the curve bends over.
* A GPU pays a larger fixed cost per step: every tensor operation is a separate launch of a small program on the
  GPU (about 85 per step, counted when the environment was built), and launching costs more than the arithmetic of a
  few hundred cart-poles. On the machine of the dashed curve the GPU is **slower** than the CPU at small $N$, by a
  large factor, and it overtakes only at tens of thousands of environments, where it finally has enough work per
  launch. If your machine has a GPU (on a Mac, `mps`), its own measured curve says where it crosses: compare it with
  the CPU's at 256 and at the right-hand end.
* That is why GPU simulators run thousands of robots at once: a GPU needs that much work per launch to pay for its
  launches. For the sizes trained in this Part the CPU is at least as fast in the measurements above (check your own
  GPU's curve at 256, if the plot has one), and the networks are small (two hidden layers of 64 units), the same
  kind of light work per operation as the cart-pole's step. **So every training run in this Part uses the CPU**
  (`BatchedCartPole(..., device="cpu")`, the default), whatever `DEVICE` says.
"""))

CELLS += quiz_cells("14.1",
    "A friend's PPO for a quadruped trains on one simulated robot at a time and takes a day. They propose a policy "
    "network four times wider. You propose stepping 512 copies of the simulation together, on the same machine. "
    "Why is yours the change that helps?",
    ["PPO is short of fresh experience, not of capacity: copies multiply the samples per second, a wider network only "
     "slows each step",
     "A wider network overfits the old experience that PPO keeps in its replay buffer, while 512 fresh copies keep "
     "that buffer current",
     "With 512 copies every update averages so many episodes that PPO no longer needs a critic to estimate the "
     "advantages",
     "The 512 copies explore 512 different versions of the physics, so the policy generalises to the real robot "
     "for free"], "A",
    "PPO is on-policy: each update uses experience from the current policy and then discards it, so its speed is "
    "set by how fast fresh experience arrives. Stepping copies together multiplies that rate almost for free "
    "(14.2's plot: hundreds of copies cost little more per step than one), and the batch of each update holds many "
    "independent episodes instead of one long correlated stretch. A wider network adds capacity, which is not what "
    "is missing (a small network already holds a good policy, as 14.4 shows for the cart-pole), and it makes every "
    "step slower. PPO keeps no replay buffer; that worry belongs to off-policy methods such as DQN or SAC. Many "
    "episodes per update lower the variance, but advantages still need a baseline, and truncated episodes still "
    "need a value to bootstrap from. And copies share the same physics unless you randomise it on purpose, which "
    "is Part 15's subject, not what made training faster.")

# ------------------------------------------------------------------------------------------------------ 14.3
CELLS.append(md(r"""
## 14.3 PPO for continuous actions, in a page

The algorithm is the PPO you know (Schulman, Wolski, Dhariwal, Radford and Klimov, *Proximal Policy Optimization
Algorithms*, arXiv 2017): collect experience with the current policy, estimate how much better than expected each
action was (the advantage), and take a few epochs of gradient steps on the clipped surrogate, which stops the new
policy from moving far from the one that collected the data. Four things are new when the agent is a robot, and
`r101/learn/ppo.py` is short enough to read in full:

1. **A Gaussian policy.** The action is a vector of real numbers. The network outputs the mean $\mu(o)$ of a
   Gaussian, and its standard deviation is a separate learned parameter, the same for every observation; an action
   is a sample $a \sim \mathcal N(\mu(o), \sigma^2)$, and the log-probability of a vector of actions is the sum of
   the log-probabilities of its components.
2. **Vectorised rollouts.** One rollout is a block of $T \times N$ transitions: $T$ steps of $N$ environments. An
   episode can end in any column at any row, and the next row of that column is a new episode.
3. **Normalised observations.** A cart position of a metre and an angular velocity of fifteen radians a second are
   both ordinary values, and the network should see both on one scale.
4. **Two ways to end.** A failure and a time limit are different things to a value function (below).

First the network and the normaliser:
"""))

CELLS.append(src("learn.ppo", "RunningNorm", "_mlp", "ActorCritic"))

CELLS.append(code(r"""
seed_everything(0)
fresh, fresh_norm = ActorCritic(5, 1), RunningNorm(5)              # an untrained policy, as PPO starts
probe = BatchedCartPole(256, task="swingup", seed=1)
obs, seen, clipped = probe.reset(), [], []
for _ in range(probe.episode_steps):                              # one episode of 256 cart-poles under it
    fresh_norm.update(obs)                                         # the statistics move during training only
    action, log_prob, value = fresh.act(fresh_norm(obs))
    seen.append(obs)
    clipped.append(action.abs() > 1)
    obs, *_ = probe.step(action)
seen = torch.cat(seen)
print(f"{len(seen):,} observations of the untrained policy; standard deviation of each column:")
for name, raw, normed in zip(["p", "cos θ", "sin θ", "p_dot", "θ_dot"], seen.std(0), fresh_norm(seen).std(0)):
    print(f"   {name:6s} raw {raw:5.2f}    normalised {normed:5.2f}")
d = fresh.dist(fresh_norm(obs))
print(f"\nthe untrained policy: |mean action| at most {d.mean.abs().max():.3f}, standard deviation "
      f"{d.stddev[0, 0]:.2f}; {torch.cat(clipped).float().mean():.0%} of its samples lay outside [-1, 1] and were "
      "clipped by the environment")
"""))

CELLS.append(md(r"""
**What to notice**

* Even under an untrained policy the raw columns differ in spread by a large factor (compare the angular velocity
  with the cosine). After `RunningNorm` every column has a spread near 1. The statistics are updated from every
  batch the policy collects in training, frozen afterwards, and stored with the policy: an observation at run time
  must be scaled with the numbers the network was trained with.
* The untrained policy's mean action is almost exactly 0 (the last layer starts with weights 100 times smaller than
  usual), and its standard deviation is 1: it explores the whole range of forces, and about a third of its samples
  fall outside $[-1, 1]$. The environment clips them; the policy is not told. PPO keeps the log-probability of the
  **unclipped** sample, because that is what was drawn from the Gaussian: clipping inside the policy would put a
  point mass at $\pm 1$, which a density cannot describe.

**A failure against a time limit.** The critic learns $V(o)$, the expected discounted return from $o$, from targets
built out of the rewards that followed in the rollout. Where the rollout contains what came next, the target uses
it. Where it does not, one of two things happened:

* the episode **terminated**: the robot failed. Nothing comes after a failure, so the future is worth exactly 0;
* the episode was **truncated**: the clock ran out. The robot did not fail; had we kept watching, it would have
  gone on earning. The time limit belongs to how we collect data, not to the task, and the observation does not
  even contain the clock. The future is unknown, not zero, and the best stand-in for it is the critic's own estimate
  of the state the robot reached. That is the one thing `info["final_obs"]` of 14.1 is for: it is the state reached,
  while the returned observation already belongs to the next episode.

The same holds where the rollout itself stops: `ppo_train` collects 32 steps at a time from each environment, and
most columns stop in the middle of an episode. Treating a time limit as a failure is a classic bug (Pardo, Tavakoli,
Levdik and Kormushev, *Time Limits in Reinforcement Learning*, ICML 2018): the critic is then taught that states
near the limit are worth less, from observations that cannot show how near the limit is.
"""))

CELLS += exercise_cells("14.1",
    r"""
### Exercise 14.1 · Value targets when episodes end two ways

Implement `discounted_returns_with_timeouts(rewards, next_values, terminated, truncated, gamma)`. Each argument but
`gamma` is a tensor of shape `(T, N)`: a rollout as `ppo_train` collects it, $T$ steps of $N$ environments, column
$i$ for environment $i$. A column can hold the end of one episode and the start of the next, since an environment
that ends resets itself and carries on.

* `rewards[t, i]`: the reward of step $t$.
* `terminated[t, i]` and `truncated[t, i]` (booleans): step $t$ ended its episode, by a failure or by the time limit.
* `next_values[t, i]`: the critic's estimate of the value of the state that step $t$ reached (for a step that ended
  an episode, the value of `info["final_obs"]`).

Return a tensor of shape `(T, N)` holding, for every step, the discounted return of the rest of its episode,
$r_t + \gamma r_{t+1} + \gamma^2 r_{t+2} + \dots$, with only the rewards of that same episode. Wherever the rollout
does not contain what an episode would still have earned, use the critic's estimate for the missing part, discounted
like the rewards it stands for; after a failure nothing is missing. Leave the arguments unchanged.
""",
    r"""
def discounted_returns_with_timeouts(rewards, next_values, terminated, truncated, gamma):
    # YOUR CODE HERE
    raise NotImplementedError
""",
    r"""
def _tests(fn):
    as_out = lambda out: torch.as_tensor(np.asarray(out, dtype=np.float64))
    # one environment, no episode end inside the rollout; the critic estimates 10 after the last step
    none = torch.zeros(3, 1, dtype=torch.bool)
    out = fn(torch.tensor([[1.0], [2.0], [3.0]]), torch.tensor([[7.0], [5.0], [10.0]]), none, none, 0.5)
    assert out is not None, "return the tensor of returns"
    out = as_out(out)
    assert out.shape == (3, 1), f"the returns need the shape of rewards, (3, 1), not {tuple(out.shape)}"
    assert torch.allclose(out[:, 0], torch.tensor([4.0, 6.0, 8.0], dtype=torch.float64), atol=1e-5), (
        f"one environment, rewards 1, 2, 3, gamma 0.5 and no end in the rollout: expected 1 + 0.5*2 + 0.25*3 + "
        f"0.125*10 = 4, then 6, then 8, got {out[:, 0].tolist()}")

    # four environments, six steps; failures and time limits at different rows
    r = torch.tensor([[0.5, 1.0, 0.2, 0.8], [0.3, 0.6, 0.9, 0.4], [0.7, 0.2, 0.5, 1.2],
                      [0.1, 0.9, 0.3, 0.6], [1.1, 0.4, 0.8, 0.2], [0.6, 0.7, 0.1, 0.9]])
    v = torch.tensor([[3.0, 5.0, 6.5, 2.5], [4.0, 4.5, 2.0, 3.5], [2.5, 6.0, 3.0, 4.2],
                      [5.5, 3.2, 4.4, 2.8], [6.0, 2.6, 5.2, 3.9], [3.4, 4.8, 2.2, 7.0]])
    term, trunc = torch.zeros(6, 4, dtype=torch.bool), torch.zeros(6, 4, dtype=torch.bool)
    term[1, 0] = term[5, 2] = term[2, 3] = True                    # failures
    trunc[4, 0] = trunc[0, 2] = trunc[5, 3] = True                 # time limits
    before = [x.clone() for x in (r, v, term, trunc)]
    out = as_out(fn(r, v, term, trunc, 0.9))
    assert all(torch.equal(a, b) for a, b in zip(before, (r, v, term, trunc))), (
        "an argument was changed in place: build a new tensor for the returns")
    assert out.shape == (6, 4), f"the returns need the shape of rewards, (6, 4), not {tuple(out.shape)}"
    near = lambda a, b: abs(float(a) - float(b)) < 1e-4
    g = 0.9
    assert not near(out[4, 0], r[4, 0]) or not near(out[0, 2], r[0, 2]), (
        "at a time limit you added nothing after the reward, as if the robot had failed. A time limit is not a "
        "failure: what the episode would still have earned is estimated by next_values at that step")
    assert not near(out[1, 0], r[1, 0] + g * v[1, 0]), (
        "at a failure (terminated) you added the critic's estimate: after a failure nothing follows, the future is "
        "worth 0")
    assert not near(out[5, 1], r[5, 1]), (
        "environment 1 never ends in this rollout, but its episode goes on after the last row: what follows the last "
        "step is missing from the rollout, so estimate it with next_values there too")
    assert not near(out[5, 1], r[5, 1] + v[5, 1]), (
        "the estimate stands for rewards from the next step on, so it is discounted by gamma, like them")
    assert not near(out[0, 1], r[0, 1] + g * v[0, 1]), (
        "you used the critic's estimate at a step whose episode goes on inside the rollout (a one-step target). "
        "Inside an episode, add the discounted return of the next row instead; the estimate replaces only what the "
        "rollout does not contain")
    assert not near(out[2, 3], r[2, 3] + g * out[3, 3]), (
        "the episode of environment 3 failed at step 2, and its next row starts a new episode: the rewards of that "
        "new episode do not belong to the old one")
    assert not near(out[4, 0], r[4, 0] + g * out[5, 0]), (
        "environment 0 reached its time limit at step 4, and its next row already belongs to a new episode (the "
        "environment reset itself): bootstrap from next_values at step 4, not from the next row's return")
    expected = torch.tensor([[0.77, 5.5848, 6.05, 2.132], [0.3, 5.0942, 2.2418, 1.48], [6.055, 4.9936, 1.4909, 1.2],
                             [5.95, 5.3262, 1.101, 6.612], [6.5, 4.918, 0.89, 6.68], [3.66, 5.02, 0.1, 7.2]],
                            dtype=torch.float64)
    bad = (out - expected).abs() > 1e-3
    assert not bad.any(), (f"the returns differ from the expected ones at (step, environment) "
                           f"{[tuple(x) for x in bad.nonzero().tolist()]}; expected {expected.tolist()}, got {out.tolist()}")
""",
    r"""
def discounted_returns_with_timeouts(rewards, next_values, terminated, truncated, gamma):
    returns = torch.zeros_like(rewards)
    future = next_values[-1]                       # after the last row: not in the rollout, so the critic's estimate
    for t in reversed(range(rewards.shape[0])):
        future = torch.where(truncated[t], next_values[t], future)               # time limit: estimate what follows
        future = torch.where(terminated[t], torch.zeros_like(future), future)   # failure: nothing follows
        returns[t] = rewards[t] + gamma * future
        future = returns[t]                        # the step before, in the same episode, continues from here
    return returns
""", "discounted_returns_with_timeouts")

CELLS.append(md(r"""
The package's `gae` (generalised advantage estimation: Schulman, Moritz, Levine, Jordan and Abbeel,
*High-Dimensional Continuous Control Using Generalized Advantage Estimation*, arXiv 2015) does the same backwards
sweep with one more knob, $\lambda$. Instead of summing rewards, it sums the one-step errors of the critic,
$\delta_t = r_t + \gamma V_{\text{next}} - V(o_t)$, with weights $(\gamma\lambda)^k$, and returns the advantages
and the value targets (advantage plus $V(o_t)$). With $\lambda = 1$ the critic's values of consecutive states cancel
in pairs, and the value targets are exactly the returns of the exercise; a smaller $\lambda$ leans more on the
critic, with less noise and more bias. `ppo_train` uses $\lambda = 0.95$. The two endings are handled in its first
lines, with `torch.where`, so that whatever `next_values` holds at a failure (even a NaN) cannot leak in.
"""))

CELLS.append(src("learn.ppo", "gae"))

CELLS.append(code(r"""
steps = 20
ones = torch.ones(steps, 1)                                    # a reward of 1 at every step
exact = torch.full((steps, 1), 10.0)                           # 1 / (1 - 0.9): the true value of a reward of 1 forever
every_fifth = torch.zeros(steps, 1, dtype=torch.bool)
every_fifth[4::5] = True                                       # an episode ends at every fifth step
never = torch.zeros_like(every_fifth)
_, by_time_limit = gae(ones, exact, exact, never, every_fifth, gamma=0.9, lam=1.0)
_, by_failure = gae(ones, exact, exact, every_fifth, never, gamma=0.9, lam=1.0)
print("reward 1 per step, gamma 0.9, the critic exact (V = 10), an episode ending every fifth step; value targets:")
print("   episodes cut by the time limit:", by_time_limit[:10, 0].numpy().round(3))
print("   episodes ended by a failure:   ", by_failure[:10, 0].numpy().round(3))
"""))

CELLS.append(md(r"""
**What to notice.** Cut by the time limit, every target is 10, the true value of the task, at the first step of an
episode and at the last alike: nothing about the limit leaks into what the critic is taught. Ended by a failure,
the targets fall to 1 as the end approaches ($1 + 0.9 + 0.81 + \dots$ for the steps that remain), which is right
for a failure and would be wrong for a time limit: the same observation would be given a target of 10 or of 1
depending on a clock the critic cannot see.

The update itself is the clipped surrogate of the PPO paper, with two differences. The first is the distribution:
`model.dist` returns independent Gaussians and the log-probability of an action vector is summed over its
components. The second is optional and off by default: given `mirror_action`, the `if mirror_action is not None`
lines, just before the optimiser step, add a **symmetry loss**, which asks the policy to act in the mirror image of a
state as the mirror image of what it does in the state itself (Yu, Turk and Liu, *Learning Symmetric and Low-energy
Locomotion*, SIGGRAPH 2018). The cart-pole never uses it; the walker of 14.6 does, and 14.7 shows why. Advantages
are normalised over the batch, so the size of a step does not depend on the scale of the rewards, and the entropy
bonus is 0 by default.
"""))

CELLS.append(src("learn.ppo", "ppo_update"))

CELLS.append(md(r"""
And the whole loop, which reads top to bottom as four numbered steps: **1.** collect 32 steps from every environment
with the current policy, **2.** advantages and targets with `gae`, **3.** four epochs of `ppo_update` on the
flattened batch, **4.** log the episodes that finished. The line to find is
`reached = torch.where(ended[:, None], info["final_obs"], next_obs)`: the state each environment reached, whose
value is the bootstrap of a time limit. The lines about `mirror` belong to the symmetry loss: with `mirror` given (a
pair of functions that mirror observations and actions), each rollout also stores the network inputs of the
mirrored states; with the default `mirror=None` they do nothing. `evaluate` runs a trained policy without
exploration noise (its mean action) and without updating the normaliser.
"""))

CELLS.append(src("learn.ppo", "_inputs", "_n_envs", "ppo_train", "evaluate"))

CELLS += quiz_cells("14.2",
    "A robot arm learns to keep a tray level. Every episode is cut after 10 s, a good policy never tips the tray, and "
    "the observation holds no clock. Your PPO code treats the 10 s cut as a failure: there it takes the future as worth "
    "nothing. What does that do to learning?",
    ["The same observation gets a high target early in an episode and a low one just before the cut, so the critic "
     "fits a blur and the advantages fill with noise",
     "Nothing that matters: the cut comes 500 steps after the start, and with gamma 0.99 rewards that far ahead are "
     "discounted to almost nothing",
     "The policy learns to tip the tray just before the cut, because tipping and reaching the cut are then worth the "
     "same to it",
     "The critic overrates the last states of every episode, because it now bootstraps from the first state of the "
     "next episode"], "A",
    "Taking the future as 0 at the cut gives the last step a target of its reward alone, the step before a target of "
    "two rewards, and so on: a state's target depends on how much time is left, which the observation does not show. "
    "The critic is fit to targets it cannot tell apart and learns their average, and its errors become noise (and a "
    "bias against whatever states happen to come late) in every advantage. Bootstrapping from the value of "
    "info['final_obs'] takes the clock out of the targets. The discount does not save it: it is the steps just "
    "before the cut that lose their whole future, not some distant sliver. The policy has no reason to tip the tray: "
    "the rewards are positive, and tipping earlier only forfeits them. Bootstrapping from the next episode's first "
    "state is a different bug, the one ppo_train avoids by reading info['final_obs'] instead of the returned "
    "observation.")

# ------------------------------------------------------------------------------------------------------ 14.4
CELLS.append(md(r"""
## 14.4 Balance in seconds, swing-up in under a minute

**Balance** first: the pole starts within 0.1 rad of upright, the reward is 1 for every step it stays within 0.4 rad,
and an episode that lasts 250 steps has done everything asked. With 256 cart-poles and 32 steps each per round,
200,000 steps are only 25 rounds of collecting and updating, so the learning rate is raised from PPO's usual
$3\cdot10^{-4}$ to $2\cdot10^{-3}$ to make each round count (the setting the tests of `r101.learn.ppo` use).
"""))

CELLS.append(code(r"""
def balance14_run(seed):
    '''PPO on the balance task with one training seed; prints its time and how long the pole stays up in 256 new
    episodes, and returns (network, normaliser, log).'''
    start = time.perf_counter()
    model, norm, log = ppo_train(BatchedCartPole(256, task="balance", seed=seed), scaled(200_000), lr=2e-3, seed=seed)
    seconds = time.perf_counter() - start
    length = evaluate(BatchedCartPole(256, task="balance", seed=12345), model, norm, 256)["length"]
    print(f"seed {seed}: trained in {seconds:.1f} s ({log['steps'][-1]:,} steps, {-(-log['steps'][-1] // (256 * 32))} "
          f"rounds); in 256 new episodes the pole stays up for {length:.1f} of 250 steps on average")
    return model, norm, log


torch.set_num_threads(2)                     # a seeded run's numbers depend a little on the thread count
print(f"balance: {scaled(200_000):,} steps of 256 cart-poles on the CPU, for each of three training seeds; "
      + ("about 3 to 5 s each on the build machine's CPU, under load (a laptop may differ)" if not FAST
         else "a second or two each (fast mode)"))
balance14 = [balance14_run(seed) for seed in range(3)]           # (network, normaliser, log) of each training seed
"""))

CELLS.append(md(r"""
**What to notice.** Seconds of training give a policy that keeps the pole up for all or nearly all of the 250 steps,
on average over 256 new episodes (an episode ends early only if the pole leans past 0.4 rad or the cart leaves the
rail). The seeds do not all end in the same place, though: with only 25 rounds, one seed can stop short of the full
250 steps where the others reach it (the printed lines). One seed's number is not a result.
"""))

CELLS.append(md(r"""
**Swing-up.** Now the task of 14.1, from hanging down, with the reward of 14.1 and nothing else: no demonstration, no
model, no hint of how to get the pole up. The setting is the one the training registry ships
(`cartpole_swingup.pt`): 256 cart-poles, 1.5 million steps, a learning rate of $10^{-3}$, everything else PPO's
defaults.

To watch the policy at three stages of its training, the environment is wrapped in `PolicySnapshots`, which passes
every call through and keeps a copy of the network before training starts and as training passes 100,000 and
300,000 steps. (For that it needs
to hold the network, so the cell creates it and hands it to `ppo_train`, which then trains it in place.)
"""))

CELLS.append(code(r"""
class PolicySnapshots:
    '''A vectorised environment that passes every call through to `env` and, each time training has taken the next
    number of steps in `at`, keeps a copy of the policy being trained (its network and its normaliser).'''

    def __init__(self, env, model, obs_norm, at):
        self.env, self.model, self.obs_norm, self.at = env, model, obs_norm, sorted(at)
        self.steps, self.saved = 0, []                    # saved: [(steps taken, copy of the network, of the normaliser)]

    def __getattr__(self, name):                          # n, obs_dim, act_dim, device, ...: those of env
        return getattr(self.env, name)

    def reset(self, env_ids=None):
        return self.env.reset(env_ids)

    def step(self, action):
        while self.at and self.steps >= self.at[0]:
            self.saved.append((self.steps, copy.deepcopy(self.model), copy.deepcopy(self.obs_norm)))
            self.at.pop(0)
        self.steps += self.env.n
        return self.env.step(action)
"""))

CELLS.append(code(r"""
torch.set_num_threads(2)                     # a seeded run's numbers depend a little on the thread count
swing14_steps = scaled(1_500_000)
print(f"swing-up: {swing14_steps:,} steps of 256 cart-poles on the CPU; "
      + ("about 20 to 30 s on the build machine's CPU, under load (a laptop may differ)" if not FAST
         else "a few seconds (fast mode)"))
seed_everything(0)
swing14_model, swing14_norm = ActorCritic(5, 1), RunningNorm(5)
swing14_env = PolicySnapshots(BatchedCartPole(256, task="swingup", seed=0), swing14_model, swing14_norm,
                              at=[0, scaled(100_000), scaled(300_000)])
start = time.perf_counter()
swing14_model, swing14_norm, swing14_log = ppo_train(swing14_env, swing14_steps, lr=1e-3, seed=0,
                                                     model=swing14_model, obs_norm=swing14_norm)
swing14_seconds = time.perf_counter() - start
print(f"trained in {swing14_seconds:.0f} s; training return of the last episodes: {swing14_log['return'][-1]:.1f} of 250")
"""))

CELLS.append(md(r"""
`swingup_report` scores a policy the way the training registry does: one episode of 250 steps from each of 100
hanging starts (always the same starts, drawn with seed 12345), with the mean action. An episode counts as **held**
if the pole is within 0.2 rad of upright for each of its last 50 steps and the cart never left the rail. It also
counts the episodes that left the rail and the turns the pole made.
"""))

CELLS.append(code(r"""
@torch.no_grad()
def swingup_report(policy, n=100, seed=12345):
    '''One episode of 250 steps in each of n hanging cart-poles under policy(obs, env) -> action. Returns the mean
    return, the share held (the pole within 0.2 rad of upright for each of the last 50 steps, the cart never off the
    rail), the share that left the rail, the median number of turns of the pole, and the observations (251, n, 5),
    each frozen at its last one once its cart has left the rail.'''
    env = BatchedCartPole(n, task="swingup", seed=seed)
    obs = env.reset()
    trace, crashed, total = [obs], torch.zeros(n, dtype=torch.bool), torch.zeros(n)
    for t in range(env.episode_steps):
        obs, reward, terminated, truncated, info = env.step(policy(obs, env))
        reached = torch.where((terminated | truncated)[:, None], info["final_obs"], obs)   # the state this step reached
        total += torch.where(crashed, 0.0, reward)                                          # the first episode only
        trace.append(torch.where(crashed[:, None], trace[-1], reached))
        crashed |= terminated
    trace = torch.stack(trace)
    angle = torch.atan2(trace[..., 2], trace[..., 1])                                       # θ from cos θ and sin θ
    held = (angle[-50:].abs() < 0.2).all(0) & ~crashed
    turns = np.abs(np.unwrap(angle.numpy(), axis=0)[-1] - angle[0].numpy()) / (2 * np.pi)
    return {"return": total.mean().item(), "held": held.float().mean().item(), "crashed": crashed.float().mean().item(),
            "turns": float(np.median(turns)), "trace": trace.numpy()}


swing14_stages = [(steps, model, norm) for steps, model, norm in swing14_env.saved] + [
    (swing14_log["steps"][-1], swing14_model, swing14_norm)]
swing14_reports = [swingup_report(ppo_policy(model, norm)) for _, model, norm in swing14_stages]
print(f"{'after steps':>12s}{'return':>9s}{'held':>7s}{'left the rail':>15s}{'median turns':>14s}{'policy std':>12s}")
for (steps, model, _), rep in zip(swing14_stages, swing14_reports):
    print(f"{steps:12,d}{rep['return']:9.1f}{rep['held']:7.2f}{rep['crashed']:15.2f}{rep['turns']:14.1f}"
          f"{model.log_std.exp().item():12.2f}")

shipped = hub.load_ppo("cartpole_swingup.pt")
shipped_metrics = shipped[3]
print(f"\nthe shipped cartpole_swingup.pt (the same setting, training seed {shipped[2]['seed']}), as stored: "
      f"return {shipped_metrics['return']:.1f}, held {shipped_metrics['upright']:.2f}, trained in "
      f"{shipped_metrics['train_wall_seconds']:.0f} s on {shipped_metrics['threads']} threads (wall time on the "
      f"machine that built it, under load)")

fig, ax = plt.subplots(figsize=(9, 3.8))
millions = lambda steps: np.array(steps) / 1e6
ax.plot(millions(swing14_log["steps"]), swing14_log["return"], "o-", color=PALETTE[0], label="this run")
ax.plot(millions(shipped_metrics["training_steps"]), shipped_metrics["training_return"], "s--", color=MUTED,
        label=f"cartpole_swingup.pt (seed {shipped[2]['seed']}), stored")
for (steps, _, _), name in zip(swing14_stages[1:3], ["A", "B"]):
    ax.axvline(steps / 1e6, color=INK2, lw=1, ls=":")
    ax.text(steps / 1e6, 238, f" {name}", color=INK2, fontsize=9)
ax.set_ylim(0, 255)
finish(ax, "Swing-up: mean return of the training episodes", "environment steps (millions)", "return (of at most 250)")
ax.legend(loc="lower right")
plt.tight_layout(); plt.show()
"""))

CELLS.append(md(r"""
The rows of the table are the untrained network, the two snapshots (A and B in the plot) and the end of training.
Here are the first 16 of the 100 evaluation episodes of the last three, each group drawn on one rail; a cart-pole
that left the rail stays where it left, its pole drawn grey.
"""))

CELLS.append(code(r"""
def cartpole_strip(traces, titles, every=3, length=0.5):
    '''Frames of groups of cart-poles, one panel per group, all the cart-poles of a group drawn on one rail: traces
    are observation arrays (T + 1, n, 5) as swingup_report returns them; every 3 steps at 17 frames a second is real
    time. The pole of a cart beyond the end of the rail (it terminated there) is drawn grey.'''
    fig, axes = plt.subplots(len(traces), 1, figsize=(4.8, 1.3 * len(traces)))
    groups = []
    for ax, trace, title in zip(axes, traces, titles):
        ax.set(xlim=(-3.0, 3.0), ylim=(-0.58, 0.58), aspect="equal", xticks=[], yticks=[])
        ax.grid(False)
        for side in ax.spines.values():
            side.set_visible(False)
        ax.plot([-2.4, 2.4], [0, 0], color=MUTED, lw=1)                                  # the rail and its two ends
        ax.plot([-2.4, -2.4, np.nan, 2.4, 2.4], [-0.08, 0.08, np.nan, -0.08, 0.08], color=MUTED, lw=1)
        ax.set_title(title, fontsize=9, loc="left")
        carts = [ax.plot([], [], color=INK2, lw=5, alpha=0.45, solid_capstyle="butt")[0] for _ in trace[0]]
        poles = [ax.plot([], [], color=PALETTE[0], lw=1.6, alpha=0.6)[0] for _ in trace[0]]
        groups.append((trace, carts, poles))
    clock = axes[0].text(3.0, 0.62, "", ha="right", va="bottom", color=INK2, fontsize=9)
    fig.tight_layout()
    frames = []
    for t in range(0, len(traces[0]), every):
        for trace, carts, poles in groups:
            for (p, cos_t, sin_t, *_), cart, pole in zip(trace[t], carts, poles):
                cart.set_data([p - 0.15, p + 0.15], [0, 0])
                pole.set_data([p, p - length * sin_t], [0, length * cos_t])      # θ > 0 leans the pole to the left
                pole.set_color(MUTED if abs(p) > 2.4 else PALETTE[0])
        clock.set_text(f"t = {0.02 * t:.1f} s")
        frames.append(fig_to_frame(fig))
    plt.close(fig)
    return frames


stage_names = ["A: after", "B: after", "after all"]
show_video(cartpole_strip([rep["trace"][:, :16] for rep in swing14_reports[1:]],
                          [f"{name} {steps:,} steps" for name, (steps, _, _) in zip(stage_names, swing14_stages[1:])],
                          every=3 if not FAST else 12), fps=17, width=480)
"""))

CELLS.append(md(r"""
**What to notice**

* **A, about 100,000 steps in: it drives off the rail.** The policy has learned that pushing hard swings the pole,
  and a swing collects reward on the way up: its return is already well above the untrained network's, yet every
  episode, or nearly every one, ends with the cart beyond the end of the rail (the "left the rail" column). This is
  the case 14.1 warned about. The 0.04 floor makes every crash forfeit the steps it did not run, but it does not
  make every crash worse than hanging still, and a swing that ends off the rail beats hanging for five seconds.
* **B, about 300,000 steps in: it spins.** The carts stay near the middle and the poles go round and round, several
  turns in five seconds (the "median turns" column). Every turn passes through upright and collects a little reward,
  and a return near half the maximum is better than anything the policy has found so far: a local optimum, **the
  spinning optimum**. In the plot, B sits where the fast early climb stops at about 100; for a while the return
  creeps up slowly, and the policy keeps spinning. To get past that it has to discover something new, braking the
  pole at the top and balancing it there.
* **At the end: one swing, then it holds.** The cart runs to one side, brakes, and comes back under the pole, which
  arrives upright half a turn from where it hung, within about a second, and stays there, in every episode or nearly
  every one (the "held" column). It is the shape of Part 8's iLQR swing-up, found here from the reward alone. The
  policy's standard deviation has shrunk as it grew sure of what to do (the last column); nothing told it to.
* The stored curve of the shipped file, another training seed, rises the same way and slows at the same height,
  for a shorter stretch. When this Part was written, three more training seeds were run with the same snapshots:
  in all of them every episode left the rail at 100,000 steps, the pole spun at 300,000 steps, and every episode
  was held at the end.

**The textbook settings stay stuck.** The two settings that differ from PPO's usual defaults were found by a sweep
when the PPO code was built: 256 environments rather than 1,024 (for the same number of steps, four times as many
updates) and a learning rate of $10^{-3}$ rather than $3\cdot10^{-4}$. With the textbook values (1,024 environments,
$3\cdot10^{-4}$, 3 million steps) the run never leaves the spinning optimum: measured when this Part was written, it
ended with a return of 118, no episode held, and the pole making about fourteen turns in five seconds. To try it,
change three numbers in the training cell (256 to 1024, `1_500_000` to `3_000_000`, `1e-3` to `3e-4`); the run
collects twice the steps of the one above.
"""))

CELLS += quiz_cells("14.3",
    "A reaching task: every step the reward is minus the hand's distance to the target, and an episode terminates "
    "early if the arm touches the table. Early in training PPO learns to slap the table at once. What makes that "
    "pay?",
    ["Every step costs reward, so an early end stops the losses; while the arm cannot yet reach, ending at once is "
     "the best return it has found",
     "The critic bootstraps from the state at the table, and that state is worth a lot because the hand there is "
     "close to the target it reaches for",
     "The discount makes later steps worth less, so the policy grabs what it can collect quickly instead of the "
     "larger sum later on",
     "Touching the table counts as a time limit, so its future is bootstrapped from the critic and the policy is "
     "never punished for it"], "A",
    "With a negative reward at every step, a long episode is a long list of costs, and a termination ends the list: "
    "after a failure the future is worth exactly 0, which is more than a future of negative rewards. Until the "
    "policy has learned to reach, the shortest episode is the best one it can find, which is what the first reward "
    "of 14.1 did to the cart-pole. The fixes: make every step on the task earn something (the 0.04 floor of 14.1), "
    "or make failing cost more than the losses it avoids. At a termination nothing is bootstrapped, so the value of "
    "the table state plays no part. The discount does not create the trap: there is no larger sum later on, only "
    "costs, and with no discount at all the early end would pay even more. And the episode terminates at the table; "
    "a time limit would bootstrap from the critic and remove the incentive to slap rather than create it.")

# ------------------------------------------------------------------------------------------------------ 14.5
CELLS.append(md(r"""
## 14.5 One cart-pole, four controllers so far

The cart-pole has now been controlled four ways: Part 8 balanced it with LQR and swung it up with an iLQR plan
caught by LQR, Part 9 swung it up with MPPI, and this Part learned a policy. (A fifth comes in Part 20: MPPI on a
model learned from data. Part 22 puts all five side by side, on data, compute and robustness.) This section takes a
first look at two of those columns: what each method needs before it can act, and what each decision costs while it
acts. Everything is run here, on the same cart-pole and from the same starts as `swingup_report`, with the settings
of Parts 8 and 9.

The three classical controllers use Part 8's model: Part 5's equations, one RK4 step of 0.02 s, the step the
environment takes. Wrapped in `CountedModel`, it also counts how many states it has stepped.
"""))

CELLS.append(code(r"""
class CountedModel:
    '''Part 8's cart-pole model F(x, u): one RK4 step of 0.02 s of Part 5's equations, for states (..., 4) and forces
    (..., 1) in newtons. It counts the states it has stepped (a batch of K states counts K).'''

    def __init__(self, dt=0.02):
        self.F, self.count = discretize(cartpole_dynamics, dt), 0

    def __call__(self, x, u):
        x = np.asarray(x, dtype=float)
        self.count += int(np.prod(x.shape[:-1]))
        return self.F(x, np.asarray(u, dtype=float)[..., 0])


cart14, upright14 = CountedModel(), np.zeros(4)
A14, B14 = linearize(cart14, upright14, np.zeros(1))
K14_lqr, _ = lqr_infinite(A14, B14, np.diag([1.0, 10.0, 0.1, 0.1]), np.array([[0.1]]))      # Part 8's balance weights
lqr14_model_steps = cart14.count
print(f"LQR: linearised at upright with {lqr14_model_steps} model steps; gains K = {K14_lqr.round(2)}")

cart14.count = 0
print("iLQR: a 2-second swing-up from hanging at rest, with Part 8's weights; a few seconds")
start = time.perf_counter()
X14_plan, U14_plan, plan14 = ilqr(cart14, np.array([0.0, np.pi, 0.0, 0.0]), np.zeros((100, 1)),
                                  np.diag([0.1, 0.1, 0.01, 0.01]), np.array([[0.01]]),
                                  np.diag([100.0, 500.0, 10.0, 10.0]), upright14, angle_indices=(1,),
                                  iters=scaled(200, 5), tol=1e-3, u_limit=20.0)
ilqr14_model_steps = cart14.count
print(f"   {len(plan14['costs']) - 1} iterations in {time.perf_counter() - start:.1f} s, converged: "
      f"{plan14['converged']}, {ilqr14_model_steps:,} model steps")
"""))

CELLS.append(md(r"""
Each controller becomes a function `decide(x, t)` that gives one robot's force in newtons from its true state
$x = [p, \theta, \dot p, \dot\theta]$ at step $t$ of its episode, and `run14` plays an episode of 250 steps for each
of $n$ robots, timing every decision on its own (a real robot runs one copy of its controller, so the time of one
decision is what counts):
"""))

CELLS.append(code(r"""
def lqr14_decide(x, t):
    '''Part 8's balance controller: u = -K x, with the angle error wrapped to [-π, π).'''
    return -K14_lqr @ state_error(x, upright14, (1,))


def ilqr14_decide(x, t):
    '''Part 8's swing-up: the iLQR plan with its own feedback gains for its 100 steps (iLQR's sign, plus K), then LQR.'''
    if t < len(U14_plan):
        return U14_plan[t] + plan14["K"][t] @ state_error(x, X14_plan[t], (1,))
    return lqr14_decide(x, t)


mppi14_cost = lambda X, U: quadratic_cost(X, U, np.diag([1.0, 10.0, 0.1, 0.1]), np.array([[0.01]]),
                                          np.diag([10.0, 100.0, 1.0, 1.0]), upright14, angle_indices=(1,))

def mppi14_decider(samples=256, horizon=50, seed=1):
    '''Part 9's MPPI in its receding-horizon loop (noise 4 N, temperature 1, a horizon of 1 s): one update from the
    measured state per decision, then the plan shifted by one step as the next warm start; zeros at the start.'''
    rng, plan = np.random.default_rng(seed), np.zeros((horizon, 1))
    def decide(x, t):
        nonlocal plan
        plan = mppi(cart14, mppi14_cost, x, plan, samples, 4.0, 1.0, rng, u_limit=20.0)[0]
        u, plan = plan[0].copy(), np.vstack([plan[1:], plan[-1:]])
        return u
    return decide


def ppo14_decider(model, obs_norm):
    '''A PPO policy as the controller of one robot: the observation built from the state, then the mean action, in N.'''
    def decide(x, t):
        obs = torch.tensor([[x[0], np.cos(x[1]), np.sin(x[1]), x[2], x[3]]], dtype=torch.float32)
        return 20.0 * model.act(obs_norm(obs), deterministic=True)[0][0].numpy()
    return decide


def run14(make_decider, n, task="swingup", seed=12345):
    '''One episode of 250 steps for each of n cart-poles (the starts of swingup_report); every robot has its own
    decider, make_decider(). Returns the share of successes (swing-up: held, as in swingup_report; balance: the pole
    never fell), the mean return of the first episodes, and the mean wall time of one decision in seconds.'''
    env = BatchedCartPole(n, task=task, seed=seed)
    env.reset()
    deciders = [make_decider() for _ in range(n)]
    failed, held, total, spent = torch.zeros(n, dtype=torch.bool), torch.ones(n, dtype=torch.bool), torch.zeros(n), 0.0
    steps = scaled(env.episode_steps, 25)
    for t in range(steps):
        states = env.state.numpy().astype(float)                  # the simulator's true state, as the policies get it
        start = time.perf_counter()
        forces = np.array([decide(x, t) for decide, x in zip(deciders, states)]).reshape(n, 1)
        spent += time.perf_counter() - start
        obs, reward, terminated, truncated, info = env.step(torch.tensor(forces / 20.0, dtype=torch.float32))
        reached = torch.where((terminated | truncated)[:, None], info["final_obs"], obs)
        total += torch.where(failed, 0.0, reward)
        if t >= steps - 50:
            held &= torch.atan2(reached[:, 2], reached[:, 1]).abs() < 0.2
        failed |= terminated
    success = ~failed if task == "balance" else held & ~failed
    return {"success": success.float().mean().item(), "episodes": n, "return": total.mean().item(),
            "decision_ms": 1e3 * spent / (steps * n)}


n14 = scaled(20, 2)
print(f"{n14} episodes each for LQR, the iLQR plan and the PPO policies (all three balance seeds): about 5 to 8 s on "
      "the build machine's CPU, under load (a laptop may differ)")
balance14_runs = [run14(lambda: ppo14_decider(model, norm), n14, "balance") for model, norm, _ in balance14]
ppo14_balance = {"success": np.mean([r["success"] for r in balance14_runs]), "episodes": n14 * len(balance14_runs),
                 "return": np.mean([r["return"] for r in balance14_runs]),
                 "decision_ms": np.mean([r["decision_ms"] for r in balance14_runs])}      # the three seeds pooled
print("PPO balance, episodes in which the pole never fell, seed by seed:",
      ", ".join(f"seed {seed}: {round(r['success'] * n14)} of {n14}" for seed, r in enumerate(balance14_runs)))
ppo14_swingup = run14(lambda: ppo14_decider(swing14_model, swing14_norm), n14)
rows14 = [  # (controller, task, model steps before acting, model steps per decision, result of run14)
    ("LQR (Part 8)", "balance", lqr14_model_steps, 0, run14(lambda: lqr14_decide, n14, "balance")),
    (f"PPO (14.4), {len(balance14)} seeds", "balance", balance14[0][2]["steps"][-1], 0, ppo14_balance),
    ("iLQR plan + LQR (Part 8)", "swing-up", ilqr14_model_steps, 0, run14(lambda: ilqr14_decide, n14)),
    ("PPO (14.4)", "swing-up", swing14_log["steps"][-1], 0, ppo14_swingup),
]
"""))

CELLS.append(code(r"""
mppi14_samples, mppi14_episodes = scaled(256, 32), scaled(2, 1)
print(f"MPPI: {mppi14_episodes} episodes, {mppi14_samples} sampled futures of 50 steps per decision; "
      + ("about 4 to 6 s on the build machine's CPU, under load (a laptop may differ)" if not FAST
         else "a second (fast mode)"))
cart14.count, start = 0, time.perf_counter()
mppi14_result = run14(lambda: mppi14_decider(mppi14_samples), mppi14_episodes)
mppi14_per_decision = cart14.count / (mppi14_episodes * scaled(250, 25))
print(f"   done in {time.perf_counter() - start:.1f} s")
table14 = rows14[:3] + [("MPPI (Part 9)", "swing-up", 0, mppi14_per_decision, mppi14_result)] + rows14[3:]

print(f"\n{'':25s}{'task':>9s}{'model steps':>15s}{'model steps':>14s}{'time per':>12s}{'succeeded':>11s}{'mean':>8s}")
print(f"{'':25s}{'':>9s}{'before acting':>15s}{'per decision':>14s}{'decision':>12s}{'':>11s}{'return':>8s}")
for name, task, before, per, r in table14:
    succeeded = f"{round(r['success'] * r['episodes'])} of {r['episodes']}"
    print(f"{name:25s}{task:>9s}{before:15,.0f}{per:14,.0f}{r['decision_ms']:9.3f} ms{succeeded:>11s}{r['return']:8.1f}")

hours = lambda model_steps: model_steps * 0.02 / 3600                     # a model step is 0.02 s of cart-pole time
print(f"\nPPO's swing-up training simulated {hours(swing14_log['steps'][-1]):.1f} hours of cart-pole time; MPPI "
      f"simulates {hours(250 * mppi14_per_decision):.1f} hours of it in every 5-second episode")
print(f"one MPPI decision takes {mppi14_result['decision_ms']:.1f} ms here, of the 20 ms between two decisions; "
      f"one decision of the PPO network takes {ppo14_swingup['decision_ms']:.2f} ms")
"""))

CELLS.append(md(r"""
**What to notice**

* **Where the cost is paid.** PPO used over a million and a half model steps before its first useful decision,
  hours of simulated cart-pole time, and none afterwards. MPPI used none in advance and 12,800 for every single
  decision: in one five-second episode it simulates more cart-pole time than PPO needed to learn the swing-up. LQR
  needed ten model steps, the linearisation, and the iLQR plan tens of thousands, once. Reinforcement learning is
  the extreme case of paying up front.
* **The cost of a decision.** LQR and the iLQR plan's feedback are a few multiplications; their printed times are
  mostly Python's overhead. The PPO network takes a fraction of a millisecond. MPPI, in NumPy, takes milliseconds:
  a sizeable fraction of the 20 ms between two decisions (the last printed line). On a real robot it needs a fast
  implementation, often on a GPU, because the time spent planning is time by which every decision comes late.
* **What each needs.** LQR and iLQR need the equations of motion and their derivatives. MPPI needs a model it can
  simulate quickly, at run time, on the robot. PPO needs a simulator during training only; at run time it needs
  nothing but its weights and the normaliser's statistics.
* **Did they do the job?** The "succeeded" column: on the swing-up every controller held every episode it was given
  (MPPI was given only two, being slow). On balance, LQR, designed on the exact model, held every episode; the PPO
  balance policies, after seconds of training, let the pole fall before the end in some of theirs, all or most of
  them from the seed that stopped short in 14.4 (the line printed seed by seed). The swing-up returns differ partly
  because only PPO maximises this reward: the others minimise quadratic costs of their own.
* **What this test does not ask.** Every controller was run on the very model it was designed or trained with.
  iLQR's plan was computed for one start and meets the others through its feedback gains; MPPI re-plans from
  wherever it is; the policy learned from thousands of episodes, every one of them on this same cart-pole. Which of
  them survives a heavier pole, a weaker motor or a delay is the question of Part 15.
"""))

# ------------------------------------------------------------------------------------------------------ 14.6
CELLS.append(md(r"""
## 14.6 A walking robot

The cart-pole had one motor and five numbers to look at. The walker of this notebook (`r101/envs/walker.py`, the
MuJoCo model `assets/walker2d.xml`) is a torso on two legs, each a thigh, a shin and a foot, moving in a vertical
plane: it can walk forwards, fall forwards or backwards, but not sideways. Six motors drive the two hips, knees and
ankles. In the pictures it walks to the right, and its right leg, nearer the camera, is orange.

* **Observation**, 19 numbers: the torso's height and pitch (positive when it leans forward), the six joint angles,
  the nine velocities (forward, vertical, pitch rate and the six joint rates), and a **gait clock**: the sine and
  cosine of a phase that goes round once every 0.8 s. The clock is a metronome the policy can step in time with,
  and one term of the reward (14.7) asks it to: the right foot on the floor in the first half of each cycle, the left
  in the second.
* **Action**, six numbers in $[-1, 1]$: each motor's torque as a fraction of its limit (100 N m at the hips and
  knees, 50 N m at the ankles). 14.8 replaces them by targets for a PD controller.
* **Time**: a control step is 8 ms (125 decisions a second), four physics steps of 2 ms. An episode **terminates**
  if the torso's centre leaves the heights 0.8 to 2 m or the torso leans more than 1 rad (it fell), and is
  **truncated** after 1,000 steps (8 s).
* **Simulation**: MuJoCo, on the CPU, one walker after another in a Python loop (`VecWalker` follows the same
  vectorised contract as the cart-pole, with NumPy arrays, and `TorchEnv` hands them to `ppo_train` as tensors).

The policy is PPO from 14.3, unchanged, on 64 walkers at once: rounds of 64 steps from each, 10 epochs of 32
minibatches, a learning rate of $3\cdot10^{-4}$, 3 million steps, and the symmetry loss that 14.7 explains. The
shipped run took 22 minutes on one CPU thread of the machine that built it, under load (the next cell prints the time
stored in the file): too long for this notebook, so the policy is loaded from `checkpoints/walker_nominal.pt`. With
`TRAIN = True` the next cell trains it here instead, with the settings stored in that file. (Outside the notebook,
`python tools/train/nb4.py walker_nominal` rebuilds the file itself, as every walker file of this notebook.)
"""))

CELLS.append(code(r"""
from r101.envs.walker import VecWalker, TorchEnv, make_walker, record_gait, gait_measures
WALKER14_EVAL = 777_777      # the start states of every stored walker measurement (100 episodes)


def walker14_policy(model, obs_norm):
    '''The deterministic policy (the mean action) as a function of a VecWalker's NumPy observations.'''
    return lambda obs: model.act(obs_norm(torch.as_tensor(obs)), deterministic=True)[0].numpy()


def walker14(name):
    '''(model, obs_norm, config, metrics) of the walker policy checkpoints/<name>.pt, with the gait measures stored
    in it (gait_measures over 100 episodes from the starts WALKER14_EVAL). With TRAIN the policy is trained here
    instead, from scratch with the settings stored in the file (PPO on its walkers, one CPU thread, as the file was
    built), and measured again on scaled(100, 4) episodes.'''
    model, obs_norm, config, metrics = hub.load_ppo(f"{name}.pt")
    if TRAIN:
        ppo, steps = dict(config["ppo"]), scaled(config["total_steps"])
        hidden = tuple(ppo.pop("hidden"))
        mirror = (VecWalker.mirror_obs, VecWalker.mirror_action) if ppo["mirror_coef"] else None
        print(f"TRAIN: {name}, {steps:,} steps of {config['n_envs']} walkers on one CPU thread; the shipped run took "
              f"{metrics['train_seconds'] / 60:.0f} minutes on the machine that built it (one thread, under load)")
        torch.set_num_threads(1)
        start = time.perf_counter()
        env = TorchEnv(make_walker(config, config["n_envs"], seed=config["seed"]), "cpu")
        model, obs_norm, _ = ppo_train(env, steps, seed=config["seed"], hidden=hidden, mirror=mirror, **ppo)
        torch.set_num_threads(2)
        print(f"   trained in {(time.perf_counter() - start) / 60:.1f} minutes; measuring it on {scaled(100, 4)} episodes")
        walkers = make_walker(config, scaled(100, 4), seed=WALKER14_EVAL)
        config = {**config, "total_steps": steps}                  # what was trained here
        metrics = {**gait_measures(record_gait(walkers, walker14_policy(model, obs_norm))), "episodes": scaled(100, 4),
                   "source": "measured here, after training here"}
    else:
        metrics = {**metrics, "source": f"stored in {name}.pt"}
    return model, obs_norm, config, metrics


def walker14_unmeasured(metrics):
    '''Why gait_measures left numbers of metrics NaN (or the cost of transport inf), as a sentence; "" when it left
    none. Every measure counts only the steps after the first second of each episode; a step length or a swing
    needs a foot to land after it, and the period and the mirror errors need a foot to land twice in one episode.'''
    if np.isnan(metrics["speed"]):
        why = ["the walker fell within the first second of every episode measured, and the gait measures count only "
               "the steps after it, so there is no speed and no distance to divide the energy by"]
    else:
        why = []
        if not metrics["speed"] > 0:
            why.append("after its first second the walker did not move forward, so there is no distance to divide "
                       "the energy by")
        landings = ("step_length_right", "step_length_left", "period", "clearance", "mirror_hip", "mirror_knee",
                    "mirror_ankle")
        if np.isnan([metrics[key] for key in landings]).any():
            why.append("the steps and swings are measured where a foot lands, the period and the mirror errors "
                       "between two landings of one foot; after its first second the walker's feet did not land "
                       "often enough")
    if not why:
        return ""
    return "; ".join(why) + (" (fast mode trained it here for a twentieth of the shipped run's steps: too few to learn "
                             "to walk)" if TRAIN and FAST else "")


torch.set_num_threads(2)
walk14 = walker14("walker_nominal")
walk14_config, walk14_metrics = walk14[2], walk14[3]
print(f"walker_nominal: {walk14_config['total_steps']:,} steps of PPO, training seed {walk14_config['seed']}, "
      f"{walk14_config['action_mode']} actions, symmetry loss {walk14_config['ppo']['mirror_coef']}; measures over "
      f"{walk14_metrics['episodes']} episodes of 8 s ({walk14_metrics['source']}):")
print(f"   speed {walk14_metrics['speed']:.2f} m/s (commanded {walk14_config['command_speed']}), no fall in "
      f"{walk14_metrics['no_fall']:.0%} of the episodes, one step of each foot every {walk14_metrics['period']:.2f} s")
print(f"   steps: right foot {walk14_metrics['step_length_right']:.2f} m, left foot {walk14_metrics['step_length_left']:.2f} m; "
      f"some foot on the floor {1 - walk14_metrics['flight']:.2%} of the time")
if walker14_unmeasured(walk14_metrics):
    print(f"   nan: {walker14_unmeasured(walk14_metrics)}")
if not TRAIN:                                    # (with TRAIN, walker14 printed it before training)
    print(f"the shipped file's training run took {hub.load_checkpoint('walker_nominal.pt')['metrics']['train_seconds'] / 60:.0f} "
          f"minutes on one CPU thread (wall time on the machine that built it, under load)")
"""))

CELLS.append(md(r"""
A walk is a pattern in time, so look at it as one before watching it. The next cell runs one episode and draws a
**gait diagram**: for each foot, a bar wherever it is on the floor, over three cycles of the clock, with the knee
angles below.
"""))

CELLS.append(code(r"""
def gait_record14(policy_tuple, seed=WALKER14_EVAL, n=1):
    '''record_gait of the deterministic policy of (model, obs_norm, config, ...) over one episode in each of n
    walkers started with seed.'''
    model, obs_norm, config = policy_tuple[:3]
    return record_gait(make_walker(config, n, seed=seed), walker14_policy(model, obs_norm))


rec14 = gait_record14(walk14)
t14 = rec14["dt"] * np.arange(1, len(rec14["alive"]) + 1)          # s, the time after each control step
window = (t14 >= 2.0) & (t14 < 4.4)                                  # three gait cycles, after the start-up
fig, (feet, knees) = plt.subplots(2, 1, figsize=(10, 4.2), sharex=True, gridspec_kw={"height_ratios": [1, 1.6]})
for j, (name, colour) in enumerate([("right foot", PALETTE[1]), ("left foot", PALETTE[0])]):
    down = rec14["contact"][:, 0, j] & window
    feet.fill_between(t14, j - 0.35, j + 0.35, where=down, color=colour, step="pre", lw=0)
    knees.plot(t14[window], rec14["joints"][window, 0, 1 + 3 * j], color=colour, label=f"{name.split()[0]} knee")
feet.set(yticks=[0, 1], yticklabels=["right foot", "left foot"], ylim=(-0.6, 1.6))
feet.grid(False)
finish(feet, "Gait diagram of walker_nominal: a bar where the foot is on the floor", None, None, legend=False)
finish(knees, None, "time (s)", "knee angle (rad)", legend=False)
knees.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0))
plt.tight_layout(); plt.show()
both = (rec14["contact"][:, 0].all(-1) & window).sum() / window.sum()
print(f"in these 2.4 s both feet are down {both:.0%} of the time, neither {(~rec14['contact'][:, 0].any(-1) & window).sum() / window.sum():.0%}")
"""))

CELLS.append(code(r"""
def label_strip14(text, width):
    '''A strip of `width` pixels with `text` on it, as an image, to put above a panel of a clip.'''
    fig = plt.figure(figsize=(width / 100, 0.26))
    fig.text(0.01, 0.5, text, va="center", fontsize=9, color=INK)
    strip = fig_to_frame(fig)
    plt.close(fig)
    return strip


def walker_clip14(policies, labels, seed=WALKER14_EVAL, start=150, seconds=2.4, every=5, size=(360, 190)):
    '''Frames of one walker per policy ((model, obs_norm, config, ...) tuples), stacked as panels under their labels,
    rendered every `every` control steps from step `start` on (5 steps of 8 ms at 25 frames a second is real time).
    Every walker starts from the same state (seed). Prints where one fell (its next episode is then shown).'''
    walkers = [make_walker(p[2], 1, seed=seed) for p in policies]
    acts = [walker14_policy(p[0], p[1]) for p in policies]
    obs = [w.reset() for w in walkers]
    strips = [label_strip14(label, size[0]) for label in labels]
    frames = []
    for t in range(start + int(round(seconds / walkers[0].dt))):
        for k, (w, act) in enumerate(zip(walkers, acts)):
            obs[k], _, fell, _, _ = w.step(act(obs[k]))
            if fell[0]:
                print(f"{labels[k]}: fell at step {t + 1}")
        if t >= start and (t - start) % every == 0:
            frames.append(np.concatenate([np.concatenate([s, w.render(0, *size)]) for s, w in zip(strips, walkers)]))
    return frames


every14 = 5 if not FAST else 25                                    # control steps between two frames
print(f"{len(range(0, int(round(2.4 / 0.008)), every14))} frames, each rendered by MuJoCo: about 1 to 2 s on the "
      "build machine's CPU, under load (a laptop may differ)")
show_video(walker_clip14([walk14], ["walker_nominal, real time"], every=every14), fps=125 // every14, width=360)
"""))

CELLS.append(md(r"""
**What to notice**

* The gait diagram is a walk. The feet take turns, each on the floor for a little more than half of every 0.8 s
  cycle; at each change of foot there is a short stretch with both down (the printed share), and almost never a
  moment with neither. Each knee folds, to about 1.2 rad, while its foot is in the air, and stays much straighter
  while the foot carries the body.
* In the clip the legs scissor past each other, the torso stays upright, and the walker keeps the commanded
  1.2 m/s. The stored measures say the same over 100 episodes: steps of about 0.4 m with each foot, no fall.
* None of this was written down as a motion. Where it comes from is the subject of the next section.
"""))

# ------------------------------------------------------------------------------------------------------ 14.7
CELLS.append(md(r"""
## 14.7 The reward is the specification

Nobody told the walker how to walk. It was told what to be paid for, and everything about its gait comes from that
and from the training. The quickest way to see it is to change what it is paid for. Here is the reward, as the
package defines it, one term per line; the weights are `VecWalker.REWARD_WEIGHTS`.
"""))

CELLS.append(code(r"""
print(inspect.getsource(VecWalker.reward))
print("weights of the walking specification:", VecWalker.REWARD_WEIGHTS)
"""))

CELLS.append(md(r"""
Three policies were trained on the same robot with the same PPO (their numbers of steps are printed under the
table):

1. **Velocity only**: the `forward` term alone, every metre per second pays, without limit
   (`walker_velocity_only.pt`). It is the forward term of the standard MuJoCo walker benchmark (Gymnasium's `Walker2d`), without
   that benchmark's bonus for staying up and its small cost of control.
2. **The walking reward alone**: the six terms above, with their weights (`walker_no_symmetry.pt`).
3. **The walking reward and a symmetry loss in training**: the same reward, and PPO's optional symmetry loss of 14.3
   switched on (`walker_nominal.pt`, the walker of 14.6).

The table holds the gait measures stored in each file (100 episodes of 8 s from the same starts; measured after the
first second). **step ratio** is the shorter step over the longer (1: both feet step equally far); **reach** is how
far each foot gets ahead of the hip (negative: it never passes the hip); **mirror error** is how differently the two
knees move, half a gait cycle apart (0 when each leg does what the other did); **CoT**, the cost of transport, is
the mechanical energy the motors spend per metre, divided by the robot's weight (dimensionless: lower is cheaper).
"""))

CELLS.append(code(r"""
fast14, limp14 = walker14("walker_velocity_only"), walker14("walker_no_symmetry")
gaits14 = [("velocity only", fast14), ("walking reward alone", limp14), ("walking reward + symmetry", walk14)]

columns = [("speed m/s", lambda m: f"{m['speed']:.2f}"), ("flight", lambda m: f"{m['flight']:.0%}"),
           ("steps R / L m", lambda m: f"{m['step_length_right']:.2f} / {m['step_length_left']:.2f}"),
           ("step ratio", lambda m: f"{m['step_ratio']:.2f}"),
           ("reach R / L m", lambda m: f"{m['reach_right']:+.2f} / {m['reach_left']:+.2f}"),
           ("mirror knee", lambda m: f"{m['mirror_knee']:.2f}"), ("CoT", lambda m: f"{m['cot']:.2f}"),
           ("no fall", lambda m: f"{m['no_fall']:.0%}")]
print(f"{'':27s}" + "".join(f"{name:>15s}" for name, _ in columns))
for name, policy in gaits14:
    print(f"{name:27s}" + "".join(f"{show(policy[3]):>15s}" for _, show in columns))
if any(walker14_unmeasured(policy[3]) for _, policy in gaits14):
    print("where the table shows nan or inf:")
    for name, policy in gaits14:
        if walker14_unmeasured(policy[3]):
            print(f"   {name}: {walker14_unmeasured(policy[3])}")
print()
for name, policy in gaits14:
    print(f"{name:27s} {policy[2]['total_steps']:,} steps of PPO, symmetry loss {policy[2]['ppo']['mirror_coef']}, "
          f"return {policy[3]['return']:,.0f} (under the reward it was trained with)")
print(f"(the table's measures: {fast14[3]['source']}, {limp14[3]['source']}, {walk14[3]['source']})")
fresh = hub.load_checkpoint("walker_velocity_only.pt")["metrics"]["fresh_starts"]   # the shipped policy, other starts
print(f"the shipped velocity-only policy from {fresh['episodes']} other starts: falls in {1 - fresh['no_fall']:.1%} of "
      f"the episodes ({', '.join(f'{1 - v:.0%}' for v in fresh['no_fall_by_start'])} for each set of "
      f"{fresh['episodes'] // len(fresh['no_fall_by_start'])})")
"""))

CELLS.append(code(r"""
print(f"{len(range(0, int(round(2.4 / 0.008)), every14))} frames of {len(gaits14)} walkers, each rendered by MuJoCo: "
      "about 4 to 5 s on the build machine's CPU, under load (a laptop may differ)")
show_video(walker_clip14([policy for _, policy in gaits14],
                         [f"{name}: {policy[3]['speed']:.1f} m/s, real time" if np.isfinite(policy[3]["speed"])
                          else f"{name}, real time" for name, policy in gaits14],
                         every=every14), fps=125 // every14, width=360)
"""))

CELLS.append(md(r"""
**What to notice**

* **Velocity only: a bounding run.** About 4.2 m/s, more than three times the walk's speed, in the air most of the
  time, at a cost of transport more than six times the walk's. One leg is a stiff pole: the right foot's steps are a
  centimetre long, it never gets ahead of the hip (a negative reach), and the two knees move nothing alike (a mirror
  error above 1 rad, against 0.05 for the walk). It falls in about a quarter of its episodes (the last line under
  the table, over 300 episodes from other starts). All of it is what was asked for: every metre per second paid,
  nothing else counted, and a fall only ends the payments.
* **The walking reward alone: a limp.** It keeps the commanded speed and does not fall, with a foot always down,
  but one leg does the stepping. One foot's steps are about three times as long as the other's (the step ratio),
  the left foot never gets ahead of the hip (its reach is negative), and the two knees move differently (a mirror
  error more than ten times the walk's). Yet its return is only about 2% below the symmetric walk's (the lines
  under the table): the reward hardly tells the two gaits apart.
* **The walking reward and the symmetry loss: the walk of 14.6.** The commanded speed, a foot always down, equal
  steps, both feet ahead of the hip in turn, a mirror error of a few hundredths of a radian, and a sixth of the
  bounding run's cost of transport.
"""))

CELLS.append(md(r"""
**The symmetry loss.** The robot is mirror-symmetric: swap the two legs' angles and rates, move the clock on by half a
period, and you have the state of the same robot with its legs relabelled. A walk in which the legs take turns
should then act in that mirrored state exactly as the mirror image of how it acts in the state itself. The symmetry
loss asks for that, during training only:

$$L_{\text{sym}} = c \cdot \big\lVert\, \mu\big(\text{mirror}(o)\big) - \text{mirror}\big(\mu(o)\big) \big\rVert^2,
\qquad c = 4,$$

where $\mu(o)$ is the policy's mean action, averaged over the states of each minibatch and added to PPO's loss
(the lines of `ppo_update` with `mirror_action`). It is not a reward: it pays nothing, it never enters a return or an
advantage, and it is gone once the policy is trained. It is a **prior on the policy**: of all the gaits the reward
pays about equally for, prefer the one whose two legs mirror each other. The two mirror maps are short:
"""))

CELLS.append(code(r"""
print(inspect.getsource(VecWalker.mirror_obs))
print(inspect.getsource(VecWalker.mirror_action))
"""))

CELLS.append(md(r"""
So the walk of 14.6 is specified by **the reward and a symmetry prior in training**: the reward fixes the speed, the
timing, the effort and the posture, and the prior fixes how the two legs share the work. Where does the reward's
weight actually go? The next cell runs the walk for 20 episodes and adds up each term of the reward separately.
"""))

CELLS.append(code(r"""
def reward_terms14(policy_tuple, n=scaled(20, 2), seed=WALKER14_EVAL):
    '''Each weighted term of the reward summed over one episode (until it ends) in each of n walkers, as {name: mean
    per episode}, and the number of steps, under the deterministic policy of (model, obs_norm, config, ...).'''
    model, obs_norm, config = policy_tuple[:3]
    env, act = make_walker(config, n, seed=seed), walker14_policy(model, obs_norm)
    obs, running, sums, steps = env.reset(), np.ones(n, dtype=bool), {}, 0
    for _ in range(config["episode_steps"]):
        obs, _, terminated, truncated, _ = env.step(act(obs))
        for name, value in env.last_terms.items():
            sums[name] = sums.get(name, 0.0) + float(value[running].sum())
        steps += running.sum()
        running &= ~(terminated | truncated)
    return {name: total / n for name, total in sums.items()}, steps / n


print(f"{scaled(20, 2)} episodes of the walk: a few seconds")
terms14, steps14 = reward_terms14(walk14)
total14 = sum(terms14.values())
print(f"{'term':10s}{'weight':>8s}{'per episode':>13s}{'per step':>10s}{'share of the return':>21s}")
for name, value in sorted(terms14.items(), key=lambda kv: -abs(kv[1])):
    if VecWalker.REWARD_WEIGHTS[name]:
        print(f"{name:10s}{VecWalker.REWARD_WEIGHTS[name]:8.1f}{value:13.1f}{value / steps14:10.3f}{value / total14:21.1%}")
print(f"{'return':10s}{'':8s}{total14:13.1f}{total14 / steps14:10.3f}   ({steps14:.0f} steps per episode on average)")
"""))

CELLS.append(md(r"""
**What to notice**

* Two thirds of the walk's return is the speed term: close to its best of 2 per step, because the walker holds the
  commanded speed. Staying up pays its 0.5 at every step. The clock is the mean over the two feet of +1, 0 or −1, so
  it can pay from −0.5 to +0.5 per step, and the walk earns nearly all of the +0.5.
* The three penalties together cost about 1% of the return (effort the most). A small share at the end of
  training does not tell how much a term mattered during training: a penalty the final policy hardly pays may be one
  it learned to avoid. Only training without it can say, as the comparison with and without the symmetry loss did.
"""))

CELLS.append(md(r"""
The exercise below works on the walk's own motors. The next cell runs the same 20 episodes again and records, after
every control step, the torque of each of the six motors and the angular velocity of its joint, and the reward the
step earned.
"""))

CELLS.append(code(r"""
def motors14_record(policy_tuple, n=scaled(20, 2), seed=WALKER14_EVAL):
    '''The six motors' torques (N m) and their joints' angular velocities (rad/s) after every control step of one
    episode in each of n walkers under the deterministic policy of (model, obs_norm, config, ...): the steps after
    which the episode still runs, as record_gait counts them, as two arrays (steps, 6), and the reward each of those
    steps earned, (steps,); with the control step dt (s) and the walker's mass (kg).'''
    model, obs_norm, config = policy_tuple[:3]
    env, act = make_walker(config, n, seed=seed), walker14_policy(model, obs_norm)
    obs, running, torque, rate, earned = env.reset(), np.ones(n, dtype=bool), [], [], []
    for _ in range(config["episode_steps"]):
        obs, reward, terminated, truncated, _ = env.step(act(obs))
        running &= ~(terminated | truncated)              # an ended episode has been reset: record nothing more of it
        torque += [d.qfrc_actuator[3:].copy() for d, on in zip(env.datas, running) if on]
        rate += [d.qvel[3:].copy() for d, on in zip(env.datas, running) if on]
        earned += [r for r, on in zip(reward, running) if on]
    return {"torque": np.array(torque), "rate": np.array(rate), "reward": np.array(earned), "dt": env.dt,
            "mass": env.models[0].body_subtreemass[1]}


print(f"{scaled(20, 2)} episodes of the walk, recorded: a few seconds")
motors14 = motors14_record(walk14)
print(f"motors14: torque (N m) and rate (rad/s), arrays of shape {motors14['torque'].shape}, one row per control "
      f"step of {1000 * motors14['dt']:.0f} ms, and the reward of each of those steps")
"""))

CELLS += exercise_cells("14.2",
    r"""
### Exercise 14.2 · An energy term, and its weight

The effort term charges squared torques. A different and common choice charges **energy**. A joint that turns at an
angular velocity $\dot q$ (rad/s) under a motor torque $\tau$ (N m) exchanges mechanical power $\tau\,\dot q$ (W)
with its motor: positive when the motor drives the joint, negative when the motor brakes it. An electric motor
spends energy in both cases (none of it is stored back here).

Implement two functions.

* `energy_penalty(torque, joint_rate, dt, weight)`: the reward term that charges `weight`, a positive number per
  joule, for every joule the six motors spend in a control step of `dt` seconds. `torque` and `joint_rate` are NumPy
  arrays of shape `(N, 6)`, one row per walker (or per recorded step), in N m and rad/s. Return the term of each row,
  an array of shape `(N,)`.
* `energy_weight(torque, joint_rate, dt, terms, steps, share)`: the weight at which that term, added to the reward
  at every control step, takes `share` of the return: a positive fraction such as 0.1, which the table above would
  print as −10.0%. Count the share as the table counts a penalty's: the term over the whole return, this term
  included. The other arguments describe a set of episodes, as the cells above describe the walk's: `torque` and
  `joint_rate` hold every control step recorded in them, one row per step, and `dt` is the control step (as in
  `motors14`); `terms` holds each term of the reward per episode, on average, and `steps` the number of control
  steps per episode, on average (as `terms14` and `steps14`). Return one number.

The tests check `energy_penalty` on three made-up walkers, then `energy_weight` on a made-up record whose energy and
return are known, and on the walk of 14.6. The cell after the exercise puts both functions to work on that walk.
""",
    r"""
def energy_penalty(torque, joint_rate, dt, weight):
    # YOUR CODE HERE
    raise NotImplementedError


def energy_weight(torque, joint_rate, dt, terms, steps, share):
    # YOUR CODE HERE
    raise NotImplementedError
""",
    r"""
def _tests(fns):
    energy_penalty, energy_weight = fns
    torque = np.array([[50.0, -20.0, 10.0, -40.0, 30.0, 5.0],
                       [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                       [12.0, 8.0, -6.0, 25.0, -15.0, 9.0]])           # N m
    rate = np.array([[2.0, 1.5, -3.0, -1.0, -0.5, 4.0],
                     [1.0, -2.0, 3.0, -4.0, 5.0, -6.0],
                     [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]])                  # rad/s
    before = torque.copy(), rate.copy()
    out = energy_penalty(torque, rate, 0.008, 0.5)
    assert out is not None, "return the array of penalties"
    out = np.asarray(out, dtype=float)
    assert np.array_equal(torque, before[0]) and np.array_equal(rate, before[1]), "the inputs were changed in place"
    assert out.shape == (3,), (f"one number per walker: the shape should be (3,), not {out.shape}; sum over the six "
                               "joints, not over the walkers")
    assert np.all(np.isfinite(out)), "the penalty must be finite"
    assert abs(out[1]) < 1e-12, "a walker whose motors give no torque spends no energy: its penalty is 0"
    assert abs(out[2]) < 1e-12, (
        "a walker whose joints do not move does no work, however hard its motors hold: its penalty is 0. (Squared "
        "torque, the effort term's request, would not be 0 here; energy is torque times angular velocity, over the "
        "step)")
    assert out[0] <= 0, ("a penalty can only lower the reward: return minus weight times the energy (yours is "
                         f"{out[0]:+.4f})")
    driving = rate.copy()
    driving[0, [1, 2, 4]] *= -1          # the first walker's three braking joints turned round: now every motor drives
    assert np.isclose(np.asarray(energy_penalty(torque, driving, 0.008, 0.5), dtype=float)[0], out[0]), (
        "your term does not charge a braking joint (torque and rate of opposite signs) as it charges a driving one: "
        "the first walker's term changed when its three braking joints were turned round to drive at the same "
        "speeds. A motor spends energy when it brakes too: take the absolute value of each joint's power before "
        "adding them up")
    quarter = np.asarray(energy_penalty(torque, rate, 0.002, 0.5), dtype=float)
    assert not np.isclose(quarter[0], out[0]), (
        "that is power (W) times the weight, not energy: your term stays the same when the control step dt is a "
        "quarter as long. Multiply by dt for the energy of one control step (J)")
    assert np.isclose(out[0], -0.94), (f"expected -0.94 for the first walker (its motors spend 1.88 J in the 8 ms "
                                       f"step, and the weight is 0.5 per joule); got {out[0]:.4f}")
    out2 = np.asarray(energy_penalty(torque, rate, 0.008, 1.5), dtype=float)
    assert np.isclose(out2[0], 3 * out[0]), "the penalty should grow in proportion to the weight"
    assert np.isclose(quarter[0], out[0] / 4), "the energy of a step grows in proportion to its length dt"

    # energy_weight on a made-up record: four episodes of 150 control steps of 10 ms, recorded as motors14 is (the 149
    # steps after which each episode still runs: the step that ends an episode is not recorded), with the motors at
    # steps of four kinds. Its motors spend 1.2 J in a control step on average, 180 J over an episode's 150 steps (the
    # unrecorded step counts as an average one), and an episode returns 360 without the energy term.
    kinds_t = np.array([[40.0, -24.0, 15.0, 30.0, -20.0, 12.0], [-6.0, 7.0, 4.0, 8.0, 16.0, -5.5],
                        [30.0, 25.0, -14.0, -20.0, 11.0, 8.0], [-14.0, 20.0, 6.5, -18.0, 3.5, -4.0]])    # N m
    kinds_q = np.array([[1.6, 1.5, 2.0, -0.8, -1.4, -1.5], [1.5, 2.0, -1.5, 1.5, -0.5, -2.0],
                        [1.5, 0.8, 2.5, 0.8, 2.0, -1.5], [1.5, -0.5, 2.0, -0.5, -2.0, -2.5]])           # rad/s
    torque, rate = np.tile(kinds_t, (149, 1)), np.tile(kinds_q, (149, 1))
    terms = {"forward": 240.0, "alive": 75.0, "clock": 60.0, "effort": -9.0, "flight": -1.5, "upright": -4.5}

    def weight(*args):
        w = energy_weight(*args)
        assert w is not None, "energy_weight: return the weight"
        assert not isinstance(w, (tuple, list, dict)) and np.ndim(w) == 0, (
            f"energy_weight: return one number, the weight (yours: {type(w).__name__}"
            + (f" of shape {np.shape(w)})" if hasattr(w, "shape") else ")"))
        w = float(w)
        assert np.isfinite(w), f"energy_weight: the weight must be a finite number, not {w}"
        assert w > 0, (f"energy_weight: the weight is a positive number per joule; energy_penalty puts in the minus "
                       f"sign (yours is {w:+.4f})")
        return w

    before = torque.copy(), rate.copy(), dict(terms)
    w = weight(torque, rate, 0.01, terms, 150.0, 0.25)
    assert np.array_equal(torque, before[0]) and np.array_equal(rate, before[1]) and terms == before[2], (
        "energy_weight: the inputs were changed in place")
    twice = weight(np.concatenate([torque, torque]), np.concatenate([rate, rate]), 0.01, terms, 150.0, 0.25) / w
    stronger = weight(2 * torque, rate, 0.01, terms, 150.0, 0.25) / w      # every torque doubled
    quick = weight(torque, rate, 0.005, terms, 150.0, 0.25) / w            # the same motions, control steps of 5 ms
    longer = weight(torque, rate, 0.01, terms, 300.0, 0.25) / w            # the same return, episodes of 300 steps
    near = lambda a, b: np.isclose(a, b, rtol=1e-4)
    assert not (near(stronger, 0.5) and near(twice, 0.5) and near(quick, 2)), (
        "energy_weight: given the same record twice (the same motors at every step, twice as many rows), your weight "
        "halves. You used the energy of the whole record, which holds every recorded step of several episodes, or "
        "divided the return of one episode by the rows of the whole record. The term is paid at every control step "
        "and the terms are counted per episode: compare energy and return on the same footing")
    assert not (near(stronger, 0.5) and near(twice, 1) and near(longer, 0.5) and near(quick, 1)), (
        "energy_weight: with control steps half as long (the same torques and joint rates, so every step spends half "
        "the energy, for the same return per step), your weight stays the same, where the same share takes twice the "
        "weight. You compared the energy per second (the power) with the return per control step, or turned the "
        "weight into one per joule per second: the term is paid at every control step, like the other terms")
    assert not (near(stronger, 0.5) and near(twice, 1) and near(longer, 0.5) and near(quick, 4)), (
        "energy_weight: with control steps half as long (every step spends half the energy, for the same return per "
        "step), your weight grows four times, where the same share takes twice the weight: it holds an extra factor "
        "of 1 / dt. You turned the return into a return per second and compared it with the energy of a control step "
        "(count both over the same stretch of time), or multiplied the energy by dt twice (the joules of a control "
        "step are its power times dt, once)")
    assert not (near(stronger, 0.5) and near(twice, 1) and near(quick, 2) and near(longer, 1)), (
        "energy_weight: with the same return per episode spread over twice as many control steps (each step then "
        "earns half as much, and spends the same energy), your weight stays the same, where the same share takes half "
        "the weight. You compared the return of a whole episode (terms holds each term per episode) with the energy of "
        "one control step")
    assert not (near(stronger, 0.5) and near(twice, 1) and near(quick, 2) and near(longer, 0.25)), (
        "energy_weight: with the same return per episode spread over twice as many control steps, your weight falls "
        "to a quarter, where the same share takes half the weight. You compared the energy of a whole episode with "
        "the return of one control step: count both over the same stretch of time")
    cost = w * 180.0                     # what your term costs in an episode of the made-up record
    assert not near(cost / 360.0, 0.25), (
        "energy_weight: at your weight the term costs a quarter of the return without it. But adding the term lowers "
        "the return, and the share is of the return it is part of (as in the table above: every term over the sum of "
        "all of them, this one included)")
    assert not near(cost / (360.0 + cost), 0.25), (
        "energy_weight: you added the term's cost to the return. A penalty lowers the return: with the term in it, "
        "the return is the return without it minus what the term costs")
    assert near(cost / (360.0 - cost), 0.25), (
        f"energy_weight on the made-up record (an episode returns 360 without the term, and its motors spend 1.2 J "
        f"in a control step on average, 180 J over an episode's 150 steps: the step that ends an episode is not "
        f"recorded, as in motors14, and counts as an average one), asked for a quarter: expected 0.4 per joule (the "
        f"term then costs 72 per episode, a quarter of the 288 left of the return), got {w:.4f}")
    assert near(twice, 1), (f"energy_weight: the same record given twice (the same motors at every step, twice as "
                            f"many rows) should give the same weight; yours went from {w:.4f} to {w * twice:.4f}")
    assert near(stronger, 0.5), (
        f"energy_weight: with every torque doubled (twice the energy at every step, for the same return), the same "
        f"share takes half the weight; yours went from {w:.4f} to {w * stronger:.4f}")
    assert near(quick, 2), (
        f"energy_weight: with control steps half as long (the same torques and joint rates: every step spends half "
        f"the energy, for the same return per step), the same share takes twice the weight; yours went from {w:.4f} "
        f"to {w * quick:.4f}")
    assert near(longer, 0.5), (
        f"energy_weight: with the same return per episode over twice as many control steps (each step earns half as "
        f"much, and spends the same energy), the same share takes half the weight; yours went from {w:.4f} to "
        f"{w * longer:.4f}")

    # on the walk of 14.6 (motors14, terms14, steps14), and on a record as long with the made-up motors under the
    # walk's control step and rewards: the same share of the same return costs the same, whichever motors pay it
    walk_t, walk_q, walk_dt = motors14["torque"], motors14["rate"], motors14["dt"]
    other_t, other_q = np.resize(kinds_t, walk_t.shape), np.resize(kinds_q, walk_q.shape)
    for share in (0.02, 0.25):
        w_walk = weight(walk_t, walk_q, walk_dt, terms14, steps14, share)
        w_other = weight(other_t, other_q, walk_dt, terms14, steps14, share)
        paid = -np.asarray(energy_penalty(walk_t, walk_q, walk_dt, w_walk), dtype=float).sum()
        paid_other = -np.asarray(energy_penalty(other_t, other_q, walk_dt, w_other), dtype=float).sum()
        assert np.isclose(paid, paid_other, rtol=1e-4), (
            f"on the walk of 14.6, asked for {share:.0%}: the walk's motors and the made-up ones, under the walk's "
            f"control step and rewards, should pay the same for the same share of the same return. At your weights "
            f"({w_walk:.4g} and {w_other:.4g} per joule) your term costs {paid:.2f} over the walk's {len(walk_t):,} "
            f"recorded steps and {paid_other:.2f} over as many steps of the made-up motors")
""",
    r"""
def energy_penalty(torque, joint_rate, dt, weight):
    power = np.abs(torque * joint_rate).sum(axis=1)       # W: what the six motors deliver or absorb, both cost
    return -weight * power * dt                           # J per control step, as a penalty


def energy_weight(torque, joint_rate, dt, terms, steps, share):
    joules = -np.mean(energy_penalty(torque, joint_rate, dt, 1.0))   # J per control step, over the recorded steps
    reward = sum(terms.values()) / steps                             # the return per control step, without the term
    # the term costs w * joules per step, and the return per step becomes reward - w * joules; asking that
    # w * joules = share * (reward - w * joules):
    return share * reward / (joules * (1 + share))
""", "(energy_penalty, energy_weight)")

CELLS.append(md(r"""
Now both functions on the walk of 14.6: the term your `energy_penalty` gives at a weight of 1 per joule, and the
weights your `energy_weight` gives for three shares of the return, with the share each one then takes over the
recorded steps (against the reward those steps earned, which `motors14` keeps).
"""))

CELLS.append(code(r"""
try:                                                         # your two functions, on the walk
    energy14 = np.asarray(energy_penalty(motors14["torque"], motors14["rate"], motors14["dt"], 1.0), dtype=float)
    joules14 = -energy14.mean()                              # J the motors spend per control step, on average
    watts14 = joules14 / motors14["dt"]
    print(f"your energy_penalty on the {len(energy14):,} recorded steps, at a weight of 1 per joule: from "
          f"{energy14.min():+.3f} to {energy14.max():+.3f} per step, {energy14.mean():+.3f} on average")
    print(f"   the motors spend {joules14:.2f} J per control step, {watts14:.0f} W; " + (
          f"for the walker's {motors14['mass']:.1f} kg at {walk14_metrics['speed']:.2f} m/s that is a cost of "
          f"transport of {watts14 / (motors14['mass'] * 9.81 * walk14_metrics['speed']):.2f} (over the steps after "
          f"the first second, {walk14_metrics['source']}: {walk14_metrics['cot']:.2f})" if walk14_metrics["speed"] > 0
          else f"no cost of transport: {walker14_unmeasured(walk14_metrics)}"))
    earned14 = motors14["reward"].sum()                      # the walk's reward over the recorded steps
    print(f"\nover these {len(energy14):,} steps the walk earns {earned14:,.1f} without an energy term")
    off14 = False                                            # does a printed share miss the one asked for?
    for share14 in (0.01, 0.1, 0.4):
        weight14 = energy_weight(motors14["torque"], motors14["rate"], motors14["dt"], terms14, steps14, share14)
        term14 = np.asarray(energy_penalty(motors14["torque"], motors14["rate"], motors14["dt"], weight14),
                            dtype=float).sum()               # your term over the same steps
        print(f"your energy_weight for {share14:.0%}: {weight14:.4f} per joule; the term then costs {-term14:,.1f} "
              f"over these steps, {term14 / (earned14 + term14):+.1%} of the return")
        off14 |= f"{term14 / (earned14 + term14):+.1%}" != f"{-share14:+.1%}"
    if off14:
        print("(the shares over the recorded steps miss the ones asked for: these episodes end in falls, the record "
              "leaves out the step that ends each episode, and a fall earns less than an average step, while the "
              "return the weight is asked about counts it)")
except NotImplementedError:
    print("(solve Exercise 14.2 and re-run this cell: it runs your energy_penalty and energy_weight on the walk)")
"""))

CELLS.append(md(r"""
**What to notice** (once both functions are written)

* **Sign and scale.** The term is negative at every step (the printed range): it can only cost. At a weight of 1 per
  joule it averages about −1 per step, because the motors of the walk spend on the order of a joule per control
  step. Divided by the robot's weight and its speed, that power is the cost of transport: over every step of the
  episode it comes out a little above the stored value, which leaves out the first second, when the walker starts
  from standing.
* **The weight decides what the term means.** A hundredth of the return takes a weight of about 0.025 per joule, a
  tenth about 0.23, two fifths about 0.72, at which saving energy would compete with keeping the speed. The share
  is not proportional to the weight, because the term lowers the very return it is a share of. And the units are
  part of the specification: a weight per joule written for a 23 kg walker means something else on a 50 kg robot,
  and at another control rate, where a step lasts another time while the other terms are still paid per step.
* The effort term the walker uses charges squared torque instead. The two are not the same request: squared torque
  also costs a motor that holds a joint still under load, which does no work, while energy costs only motion under
  torque. Which one to charge is a choice the reward makes for you if you do not.
"""))

CELLS += quiz_cells("14.4",
    "A robot dog is trained with one reward: its forward speed at every step. It learns to fling itself forward in "
    "long leaps, fast, and falls in a good share of its episodes. Which change asks for what was actually wanted?",
    ["Pay for a commanded speed instead of any speed, and add terms for what a gait must respect: staying up, effort "
     "and posture",
     "Keep the reward and train for much longer: with enough experience PPO finds the gait an engineer had in mind",
     "Keep paying for speed without a limit, and add a large penalty for falling, so the dog still tries its hardest",
     "Lower the discount factor, so that the dog stops planning far ahead and takes small, careful steps instead"],
    "A",
    "The reward is the specification: PPO maximises what it is paid for, and anything the reward leaves out is free. "
    "Paid for every extra metre per second, the fastest motion that sometimes stays up wins, and that is a leap, not "
    "a walk (the velocity-only walker of 14.7 bounds at about 4 m/s on a stiff leg). Asking for a speed (a term that "
    "peaks at the commanded one) and charging effort and a tilted body describe the gait itself. Training longer "
    "makes the leap better, not different. A fall penalty alone treats one symptom: every extra metre per second "
    "still pays, so the fastest gait that stays up still wins. A smaller discount shortens how far ahead the dog "
    "values reward; it does not say what a step should look like.")

CELLS += quiz_cells("14.5",
    "Trained on the walking reward alone (speed near 1.2 m/s, stay up, little effort, a foot always down, upright, "
    "each foot down in its half of the clock), the walker limps: one leg takes long steps, the other short ones that "
    "never carry its foot ahead of the hip. Why did the clock term not make the two legs equal?",
    ["It pays for when each foot is on the floor, and a leg that hardly swings can be on the floor at the right "
     "times too",
     "The two legs of the model are built differently, so the policy leans on the stronger one and lets the other "
     "one trail",
     "The observation does not say which joints belong to which leg, so the policy cannot give the legs their own "
     "roles",
     "PPO clips every update, so once one leg leads the stepping the clip stops the other leg from ever catching up"],
    "A",
    "Each term measures what it measures. The clock looks at contacts: is each foot on the floor in its own half of "
    "the cycle, and off it in the middle of its swing? A leg that only shuffles, or stays straight and pivots, can "
    "meet that timing while the other leg does the stepping, and the speed, effort, posture and flight terms do not "
    "care which leg carries the motion. So the limp and the symmetric walk earn about the same (14.7's returns "
    "differ by about 2%), and the return gives PPO hardly any reason to prefer one. The legs are not built differently: the model is mirror-symmetric, which is exactly "
    "what the symmetry loss uses. The observation lists the right and the left leg's angles and rates separately. "
    "And the clip limits how far one update moves the policy, not where many updates can take it; what the symmetric "
    "walk needed was not more updates but something that prefers it, the symmetry loss.",
    shuffle=1)

# ------------------------------------------------------------------------------------------------------ 14.8
CELLS.append(md(r"""
## 14.8 Torques or PD targets

So far the policy has commanded torques: $a$ is each motor's torque as a fraction of its limit, held for 8 ms. Most
learned policies on real legged robots do something else: they output a **target angle** for each joint, and a PD
controller (Part 6), running much faster than the policy, turns the target into torque. The walker has that mode too
(`action_mode="pd"`):

$$q_{\text{target}} = q_{\text{centre}} + s \cdot a, \qquad
\tau = \operatorname{clip}\!\big(K_p\,(q_{\text{target}} - q) - K_d\,\dot q,\ \pm\tau_{\max}\big),$$

with $K_p$ = 200, 200, 150 N m/rad and $K_d$ = 10, 10, 5 N m s/rad for hip, knee and ankle. MuJoCo evaluates the PD
law at every physics step (500 times a second); the policy sets the targets 125 times a second. The centre
$q_{\text{centre}}$ is a slight crouch with the feet flat, and the scale $s$ keeps every target inside its joint's
range: the knee's target, for example, can go from −0.08 to 0.88 rad. In this mode the policy plans joint targets
and the PD controller of Part 6 controls; the cart-pole and the torque walkers have no PD layer. `walker_pd.pt` was
trained with the same reward, symmetry loss and PPO as `walker_nominal.pt`, in PD mode. The stored measures side by
side:
"""))

CELLS.append(code(r"""
pd14 = walker14("walker_pd")
rows = [("speed (m/s)", "speed", "{:.2f}"), ("cost of transport", "cot", "{:.3f}"),
        ("swing clearance (cm)", "clearance", "{:.1f}"), ("both feet down", "double", "{:.0%}"),
        ("largest mirror error (rad)", None, "{:.3f}"), ("hip height (m)", "hip_height", "{:.2f}"),
        ("action change per step", "action_change", "{:.4f}"), ("torque change per step", "torque_change", "{:.4f}"),
        ("no fall", "no_fall", "{:.0%}")]
print(f"{'':28s}{'torques (walker_nominal)':>26s}{'PD targets (walker_pd)':>24s}")
for label, key, form in rows:
    value = lambda m: (max(m["mirror_hip"], m["mirror_knee"], m["mirror_ankle"]) if key is None
                       else 100 * m[key] if key == "clearance" else m[key])
    print(f"{label:28s}{form.format(value(walk14[3])):>26s}{form.format(value(pd14[3])):>24s}")
if walker14_unmeasured(walk14[3]) or walker14_unmeasured(pd14[3]):
    print("where the table shows nan or inf:")
    for title, policy in [("torques (walker_nominal)", walk14), ("PD targets (walker_pd)", pd14)]:
        if walker14_unmeasured(policy[3]):
            print(f"   {title}: {walker14_unmeasured(policy[3])}")
"""))

CELLS.append(md(r"""
The two smoothness rows are `gait_measures`' **action change** (the squared change of the six commands from one
control step to the next, summed) and **torque change** (the same for the torques, each as a fraction of its limit).
In torque mode the command is the torque, so the two are equal. To see what they measure, the next cell records one
episode of each policy and draws the right knee over two gait cycles: its angle (and, for the PD policy, the target
it was given), and the knee torque.
"""))

CELLS.append(code(r"""
fig, axes = plt.subplots(2, 2, figsize=(11, 5.2), sharex=True, sharey="row")
for col, (title, policy) in enumerate([("torques (walker_nominal)", walk14), ("PD targets (walker_pd)", pd14)]):
    rec = gait_record14(policy)
    t = rec["dt"] * np.arange(1, len(rec["alive"]) + 1)
    w = (t >= 3.0) & (t < 4.6)                                          # two gait cycles
    angle, top, bottom = rec["joints"][:, 0, 1], axes[0, col], axes[1, col]
    top.plot(t[w], angle[w], color=PALETTE[1], label="knee angle")
    if policy[2]["action_mode"] == "pd":
        target = VecWalker.PD_CENTRE[1] + VecWalker.ACTION_SCALE[1] * rec["action"][:, 0, 1]
        top.plot(t[w], target[w], color=INK2, lw=1.2, ls="--", label="its target")
    bottom.plot(t[w], rec["torque"][w, 0, 1], color=PALETTE[2], lw=1.4)
    finish(top, title, None, "right knee (rad)" if col == 0 else None)
    finish(bottom, None, "time (s)", "knee torque / limit" if col == 0 else None)
    m = gait_measures(rec)
    print(f"{title:26s} this episode: action change {m['action_change']:.4f}, torque change {m['torque_change']:.4f}, "
          f"swing clearance {100 * m['clearance']:.1f} cm")
    if walker14_unmeasured(m):
        print(f"{'':26s} nan: {walker14_unmeasured(m)}")
plt.tight_layout(); plt.show()
"""))

CELLS.append(md(r"""
**What to notice**

* **The PD walk is cheaper**: its cost of transport is about two thirds of the torque walk's. Its feet stay lower
  (swing clearance of a few centimetres against about 13), it spends far less time on both feet, its hips ride a
  little lower, and its legs mirror each other more closely.
* **The figure shows one reason for the low swing.** The PD knee follows its target a little behind it, and the
  target can never ask for more than 0.88 rad of knee bend: the box of targets was chosen by hand. The torque walk
  folds the same knee to about 1.2 rad. A PD action space is a prior too, like the symmetry loss: it decides which
  motions are easy to ask for.
* **It is not smoother by these measures.** From one control step to the next its commands change more than the
  torque policy's, and its torques change more still (the two rows of the table, and the line printed for this
  episode). In the figure, each sudden drop of the knee's target is followed at once by a large torque spike: a
  PD servo turns a quick change of target into an immediate change of torque, $K_p$ times the change. Smoother
  commands are one reason often given for PD targets; on this walker, measured, it does not hold. What PD targets
  bought here is energy, and a gait kept inside a box of joint angles.
"""))

# ------------------------------------------------------------------------------------------------------ real robot
CELLS.append(md(r"""
## On a real robot

> **Simulation first.** The walker's 3 million training steps are, at 8 ms each, almost seven hours of walking and
> falling. Nobody trains a walking policy from scratch on hardware: policies
> are trained in simulation, today often on GPU simulators that step thousands of robots at once (the right-hand
> end of 14.2's plot), and then moved to the robot. Whether the move works is Part 15's question.
>
> **PD underneath, at a higher rate.** On real legged robots the split of 14.8 is the usual one: the policy sends
> joint targets a few tens of times a second, and each motor's driver closes its PD loop hundreds or thousands of
> times a second (here 125 Hz over 500 Hz).
>
> **Rewards with many terms.** Real locomotion rewards hold many terms: tracking a commanded velocity, torque or
> energy, how fast the commands change, foot clearance, joint limits, the body's orientation. Each term is a line of
> the specification and each weight a judgement, and a missing line is a loophole, as 14.1 and 14.7 showed. Priors
> that are not rewards (a mirror-symmetry loss, a box of joint targets, a gait clock) carry part of the specification
> too.
>
> **The state is not handed over.** A real robot estimates the state these policies were handed (14.1) from joint
> encoders and an inertial sensor (Part 11), with noise and delay, and the next Part asks what that does to a
> policy.
"""))

# ------------------------------------------------------------------------------------------------------ takeaways
CELLS.append(md(r"""
## Takeaways

* **RL for robots runs on simulated experience**, many robots at once. Stepping copies together multiplies the
  experience per second; on the machine measured when the environment was built, a GPU paid off only at tens of
  thousands of copies, and the small runs here train on the CPU.
* **Continuous-action PPO** is the PPO you know with a Gaussian policy, normalised observations and vectorised
  rollouts, plus one rule that matters on robots: bootstrap at a time limit, not at a failure.
* **Training goes through stages**: the swing-up first learned to crash off the rail with a swing (which the reward's
  floor does not forbid), then to spin the pole, then to swing it up once and hold it.
* **RL pays up front**: over a million simulated steps before the first good decision, then one small network call
  per decision; MPPI pays thousands of model steps at every decision.
* **The reward is the specification, together with the priors of training.** Paid for speed alone, the walker bounds
  on a stiff leg. The walk needed the walking reward and a symmetry loss.
* **Torques or PD targets**: on this walker the PD policy walks more cheaply with lower feet, but by the measures
  here not more smoothly.
* In the loop of Part 1, these policies fill **plan** and **control**, handed the simulator's true state (14.1).

**Next: Part 15, sim-to-real.** Every policy of this Part was tested on the very simulator it was trained in. A real
robot is never that simulator: its pole is heavier than the model says, its motor weaker, its commands arrive late.
Part 15 measures what that does to these policies, and what it takes to train one that survives it.
"""))
