"""Part 14 · RL for robots.

What changes when the agent is a robot (observations, actions, time limits, a reward you write); thousands of
cart-poles stepped at once in PyTorch and what that buys on each device; continuous-action PPO in a page, with an
exercise on value targets under time limits; balance and swing-up trained live, watched at three stages of training;
the cart-pole four ways so far (LQR, iLQR, MPPI, PPO): what each needs and what each costs at run time.
"""
from common import md, code, src, video, quiz_cells, exercise_cells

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
* Then, from 14.6 on, a walking robot.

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
torch.set_num_threads(2)    # the training registry found 2 threads the fastest for these runs, and trained with 2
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
0 at its ends) and "how gentle" (a full push costs a tenth of a per cent). Each lies between 0 and 1, so every step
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

**Where the policy sits.** In the loop of Part 1, a policy trained here takes over **plan** and **control**: from the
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
experience is thrown away. A swing-up takes about a million and a half steps of it. Stepped one at a time in Python,
one cart-pole manages a few thousand steps a second at best (the first row of the measurement below gives your
machine's number); at two thousand a second, the simulation alone would take twelve and a half minutes.

But the physics of a thousand cart-poles is the same arithmetic on a thousand numbers. Write the equations of
motion with tensor operations, give every quantity one entry per environment, and all of them advance in one call:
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
GPU (`DEVICE`, from the setup cell). For comparison it also draws, as a dashed line, a measurement made on a desktop
NVIDIA GPU when this environment was built; that line is not measured on your machine.
"""))

CELLS.append(code(r"""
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
        label="a desktop CUDA GPU, measured when the environment was built")
ax.axvline(256, color=INK2, lw=1, ls=":")
ax.text(256 * 1.15, 3e2, "256: the size\nPPO trains with below", color=INK2, fontsize=9)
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
"""))

CELLS.append(md(r"""
**What to notice**

* On the CPU the curve climbs almost in proportion to $N$ at first: stepping 256 cart-poles takes a small multiple
  of the time of stepping one (the last printed line), for 256 times the experience, because a step's cost is
  mostly the fixed overhead of calling a few dozen tensor operations, not the arithmetic. Further right the
  arithmetic itself begins to count and the curve bends over.
* A GPU pays a larger fixed cost per step: every tensor operation is a separate launch of a small program on the
  GPU (about 85 per step, counted when the environment was built), and launching costs more than the arithmetic of a
  few hundred cart-poles. So at small $N$ the GPU is **slower** than the CPU, by a large factor on the dashed curve,
  and it overtakes only at tens of thousands of environments, where it finally has enough work per launch. If your
  machine has a GPU (on a Mac, `mps`), compare its measured curve with the CPU's at 256 and at the right-hand end.
* That is why GPU simulators run thousands of robots at once: their advantage exists only at that scale. For the
  sizes trained in this Part the CPU is at least as fast in the measurements above (check your own GPU's curve at
  256, if the plot has one), and the networks (two hidden layers of 64 units) are too small to gain from a GPU
  either; when the PPO code of this notebook was built, a whole swing-up training ran several times slower on a
  desktop GPU than on its CPU. **So every training run in this Part uses the CPU**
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

The update itself is the clipped surrogate of the PPO paper. Only the distribution is new: `model.dist` returns
independent Gaussians and the log-probability of an action vector is summed over its components. Advantages are
normalised over the batch, so the size of a step does not depend on the scale of the rewards, and the entropy bonus
is 0 by default.
"""))

CELLS.append(src("learn.ppo", "ppo_update"))

CELLS.append(md(r"""
And the whole loop, which reads top to bottom as four numbered steps: **1.** collect 32 steps from every environment
with the current policy, **2.** advantages and targets with `gae`, **3.** four epochs of `ppo_update` on the
flattened batch, **4.** log the episodes that finished. The line to find is
`reached = torch.where(ended[:, None], info["final_obs"], next_obs)`: the state each environment reached, whose
value is the bootstrap of a time limit. `evaluate` runs a trained policy without exploration noise (its mean action)
and without updating the normaliser.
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
      + ("5 to 10 s each on a laptop" if not FAST else "a second or two each (fast mode)"))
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
      + ("30 seconds to a minute on a laptop" if not FAST else "a few seconds (fast mode)"))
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
      f"{shipped_metrics['train_wall_seconds']:.0f} s on {shipped_metrics['threads']} threads")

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
change three numbers in the training cell (256 to 1024, `1_500_000` to `3_000_000`, `1e-3` to `3e-4`); the run takes
about twice as long as the one above.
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
print(f"{n14} episodes each for LQR, the iLQR plan and the PPO policies (all three balance seeds): a few seconds")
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
      + ("5 to 10 seconds" if not FAST else "a second (fast mode)"))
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
