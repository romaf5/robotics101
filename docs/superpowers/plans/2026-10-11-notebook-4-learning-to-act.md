# Notebook 4 (Learning to Act) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** `04_learning_to_act.ipynb` (Parts 14–18: RL for robots, sim-to-real, behaviour cloning and DAgger, action chunking and ACT, diffusion and flow-matching policies) with its five narrated videos, the environments and learning code they need, and the trained checkpoints and demonstration data they load.

**Architecture:** Learning code lives in `r101/learn/` (PPO, behaviour cloning and DAgger, ACT, diffusion and flow matching) and is the same code whether a notebook cell trains live or `tools/train/` produces a shipped checkpoint. Three environments carry the Parts: a batched PyTorch cart-pole with per-environment physics (thousands in parallel on any device; RL and sim-to-real train live on a laptop), a planar walker in MuJoCo (locomotion, shipped checkpoints), and pick-and-place on the Panda tabletop driven by end-effector deltas, with a scripted expert built from the course's own inverse kinematics. A 2-D reaching task with two ways round an obstacle makes multimodality visible in seconds: its demonstrations share a stem and fork late, so a policy that must commit to a plan (a predicted chunk of actions) averages the two and collides, while a single-step policy is saved by feedback.

**Tech Stack:** as in the notebook 1 plan, with PyTorch doing real work for the first time.

**Spec:** `docs/superpowers/specs/2026-10-11-robotics101-design.md`

**Depends on:** the notebook 1 plan (Tasks 1–7), the notebook 2 plan (Tasks 1–3: `r101.dynamics`, `r101.control`, `r101.optimal`), and the notebook 3 plan (Task 1: `r101.envs.tabletop`, depth rendering).

## Global Constraints

- Everything in the notebook 1 plan's Global Constraints applies unchanged.
- **Devices.** Networks and the batched cart-pole run on `pick_device()` unless a cell says otherwise; every tensor on a device is float32. Code must run on `cuda`, `mps` and `cpu`: no float64 tensors on a device, no in-place operations on leaf tensors that MPS rejects, seeds through `seed_everything` and explicit `torch.Generator`s. Tests run on CPU; one test per learning module also runs on CUDA when available.
- **Laptop budget.** A training run that takes under about two minutes on a laptop CPU trains live in the notebook. Anything longer has `TRAIN = False` by default and loads a checkpoint. With `R101_FAST=1` every training loop shrinks through `r101.core.scaled`, and quality assertions are skipped.
- **Checkpoints.** `checkpoints/<name>.pt` holds `{"state_dict", "config", "metrics"}` with only tensors and plain Python containers, saved with `torch.save` and loaded with `torch.load(path, map_location="cpu", weights_only=True)`. Each file is under 5 MB; the notebook's checkpoints total under 60 MB. Demonstration sets are `checkpoints/<name>.npz` (compressed), each under 20 MB, and never contain images (images are re-rendered from stored states).
- **Training scripts.** `tools/train/nb4.py <name> [--fast] [--device D] [--seed S]` is the only writer of `checkpoints/` for this notebook. Each entry calls the same `r101.learn` function the notebook shows, is deterministic for a given seed and device type, prints its metric, and refuses to write a checkpoint that misses the entry's threshold. `tools/train/nb4.py all` rebuilds everything; `tools/train/README.md` lists every entry with its metric, threshold and run time.
- **Cart-pole convention** as in the notebook 2 plan: state `[p, theta, p_dot, theta_dot]`, `theta = 0` upright, positive counter-clockwise. The learning environment's observation is `[p, cos(theta), sin(theta), p_dot, theta_dot]`; its action is one number in `[-1, 1]` scaled by `max_force`.
- **Vectorised environment contract** (cart-pole and walker): `reset() -> obs (N, obs_dim)`; `step(action (N, act_dim)) -> (obs, reward (N,), terminated (N,), truncated (N,), info)`; an environment that terminates or is truncated resets itself inside `step`, and the returned `obs` for it is the first observation of the new episode while `info["final_obs"]` holds the last observation of the old one. `terminated` means failure (bootstrap with zero); `truncated` means the time limit (bootstrap with the value of `final_obs`).
- **Pick-and-place convention.** Actions are `[dx, dy, dz, grip]` in `[-1, 1]`: the first three move the commanded hand position by up to 2 cm per control step (20 Hz), `grip > 0` closes the gripper. The gripper points straight down throughout. Success means the target cube rests on the table with its centre within 4 cm of the target zone's centre and the gripper open. A task is a pair (cube colour, zone colour) and has the instruction `"put the <cube> cube in the <zone> zone"`. As built (Task 4): layouts are sampled in x 0.35–0.70, y ±0.16 (the `agent` camera's view at 96 × 96 with a cube at least 9 pixels wide) with at least 10 cm between cubes, 11 cm from a cube to a zone and 14 cm between zones, and are not uniform over that rectangle (rejection sampling crowds the edges); an episode ends the moment success is reached, when the fingers have opened, so demonstrations contain no retreat and run about 55–95 steps; the commanded hand position is kept within 8 cm of the true hand; replaying a stored episode needs its task as well as its seed or layout; the expert reads the true simulator state, including the gripper command and finger velocities, which are not in the 15-number `state`; it assumes the target cube stands on the table.
- Functions shown through `src(...)` follow the pasted-source rule; the notebook namespace for this notebook also holds `torch`, `nn` and `F`. Network classes may be shown whole.
- Default "Run All" of the notebook takes at most about 12 minutes on a laptop CPU; with `R101_FAST=1` under 2 minutes.
- Part authors read `.superpowers/sdd/2026-10-11-foundation-and-notebook-1/task-7-report.md`, section "Notes for the next Part authors", and the Part 2 section and scene files.

## Review Focus

1. **A learner on a MacBook flips `TRAIN = True`.** Expected: every training cell runs on MPS or CPU without a device or dtype error and prints its expected duration first; nothing assumes CUDA. Tests: each `r101.learn` module's training function runs a few steps under `device="cpu"`, and a parametrised device test covers `cuda` and `mps` when present (Tasks 2, 6, 7, 8).
2. **A checkpoint is missing or stale** (a fresh clone with git-lfs-style placeholders, or a file from an older config). Expected: loading raises one clear error naming the file and the command that regenerates it; a config mismatch is reported, not silently loaded. Test in Task 9.
3. **Time-limit bootstrapping.** Expected: PPO treats truncation and termination differently; a test with a reward of 1 per step and a short time limit recovers the infinite-horizon value, not the truncated one. Test in Task 2.
4. **Actions outside `[-1, 1]`** from an untrained or diverging policy. Expected: every environment clips them and stays finite; the pick-and-place hand target stays inside its workspace box. Tests in Tasks 1, 3, 4.
5. **An episode in which the policy never grasps, or knocks the cube off the table.** Expected: the pick-and-place environment ends at its step limit with `success=False`, cubes that leave the table end the episode, and evaluation code counts both as failures without hanging. Test in Task 4.

---

### Task 1: Batched cart-pole environment

**Files:**
- Create: `r101/envs/cartpole.py`, `tests/test_cartpole_env.py`

**Interfaces:**
- Consumes: `r101.dynamics.cartpole_dynamics`, `CartPoleParams`, `rk4_step` (as the NumPy reference in tests).
- Produces:
  - `cartpole_dynamics_torch(x, u, mc, mp, l, g=9.81) -> (N, 4)` with `x (N, 4)`, `u (N,)` and per-environment parameter tensors `(N,)`.
  - `class BatchedCartPole(n_envs, device="cpu", task="swingup", dt=0.02, max_force=20.0, episode_steps=250, x_limit=2.4, seed=0)` with attributes `state (N, 4)`, `params: dict[str, Tensor (N,)]` for `"mc"`, `"mp"`, `"l"`, `"gain"` (actuator strength multiplier, default 1), `delay (N,)` long (control steps of action latency, default 0, at most 4), `obs_noise` float; `obs_dim = 5`, `act_dim = 1`.
  - `reset(env_ids=None) -> obs`; `step(action) -> (obs, reward, terminated, truncated, info)` following the vectorised contract; integration by RK4.
  - `task="swingup"`: starts hanging (`theta = pi` ± 0.1), reward `0.04 + 0.96 · (1 + cos(theta))/2 · max(0, 1 − (p/x_limit)²) · (1 − 0.001 a²)`, which lies in `[0.04, 1]` (as built after review: every step on the rail earns something, so ending an episode never pays; the first version, `cos(theta) − 0.01 p² − 0.001 a²`, made driving off the rail better than hanging); `task="balance"`: starts within ±0.1 rad of upright, reward 1 per step, also terminates when `|theta| > 0.4`. Both terminate when `|p| > x_limit`.
  - `randomize(ranges: dict[str, tuple[float, float]], env_ids=None)`: draws the named parameters uniformly per environment (`"delay"` as integers); `privileged() -> (N, 5)`: `[mc, mp, l, gain, delay]`, each scaled to roughly `[-1, 1]` over the default ranges `DEFAULT_RANGES`.
  - `set_params(**values)`: the same value for every environment (used to build "the real robot").

- [ ] **Step 1: Write the failing tests.** Required cases, each a test:
  - The torch dynamics match `r101.dynamics.cartpole_dynamics` on 100 random states and inputs with random per-environment parameters (float32, tolerance 1e-4).
  - Twenty RK4 steps of the environment match twenty `rk4_step`s of the NumPy model from the same state with the same force (tolerance 1e-3).
  - The vectorised contract: an environment pushed past `x_limit` returns `terminated=True`, a fresh observation, and its last observation in `info["final_obs"]`; one that reaches `episode_steps` returns `truncated=True` and not `terminated`.
  - Actions of ±100 are clipped: the state stays finite and equals the result for ±1.
  - `randomize` gives different parameters per environment inside the ranges and changes the dynamics; `set_params` makes them equal; `privileged()` has shape `(N, 5)` and lies in about `[-1.5, 1.5]`.
  - `delay=2` applies an action two steps late (compare with an undelayed environment fed the shifted sequence).
  - Seeding: two environments built with the same seed produce identical rollouts; `reset(env_ids)` resets only those.
  - Device: the same test body runs on `cuda` when available and gives results within 1e-4 of the CPU ones.
- [ ] **Step 2: Run; they fail** — `.venv/bin/python -m pytest -q tests/test_cartpole_env.py` → import error
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run; they pass** — `.venv/bin/python -m pytest -q tests` (pristine).
- [ ] **Step 5: Commit** — `git add r101/envs/cartpole.py tests/test_cartpole_env.py && git commit -m "Batched PyTorch cart-pole with per-environment physics"`

---

### Task 2: PPO for continuous control

**Files:**
- Create: `r101/learn/__init__.py` (exactly `"""Learning algorithms built in the notebooks: PPO, imitation, ACT, diffusion."""`), `r101/learn/ppo.py`, `tests/test_ppo.py`

**Interfaces:**
- Consumes: Task 1.
- Produces:
  - `class RunningNorm(dim, device)`: `update(x)`, `__call__(x)` (normalise, clip to ±10), `state_dict()` / `load_state_dict()`.
  - `class ActorCritic(obs_dim, act_dim, hidden=(64, 64))`: `nn.Module` with a tanh MLP for the action mean, a state-independent `log_std` parameter, and a separate tanh MLP for the value; `dist(obs) -> torch.distributions.Normal`; `value(obs) -> (N,)`; `act(obs, deterministic=False) -> (action, log_prob, value)`.
  - `gae(rewards, values, next_values, terminated, truncated, gamma, lam) -> (advantages, returns)` on tensors `(T, N)`: bootstraps from `next_values` on truncation and from zero on termination, and never propagates the advantage across an episode boundary.
  - `ppo_update(model, optimizer, batch, clip=0.2, epochs=4, minibatches=4, vf_coef=0.5, ent_coef=0.0, max_grad_norm=0.5) -> dict` of mean statistics (`"policy_loss"`, `"value_loss"`, `"entropy"`, `"approx_kl"`, `"clip_fraction"`).
  - `ppo_train(env, total_steps, n_steps=32, gamma=0.99, lam=0.95, lr=3e-4, hidden=(64, 64), seed=0, log_every=10, model=None, obs_norm=None, extra_obs=None, **update_kwargs) -> (model, obs_norm, log)` with `log = {"steps": [...], "return": [...], "length": [...], plus the update statistics}` (returns are means over episodes finished since the last log entry). `extra_obs(env) -> (N, k)` is concatenated to the observation (the teacher's privileged input in Part 15).
  - `evaluate(env, model, obs_norm, episodes, deterministic=True, extra_obs=None) -> dict` with `"return"` and `"length"` means over that many finished episodes.
  - `save_policy(path, model, obs_norm, config, metrics)` and `load_policy(path, device="cpu") -> (model, obs_norm, config, metrics)` in the checkpoint format; `load_policy` raises `FileNotFoundError` with the regeneration command when the file is missing.

- [ ] **Step 1: Write the failing tests.** Required cases:
  - `gae` against a hand-computed example of three steps and two environments, one terminating and one truncated at step 2 (values given, expected advantages written out).
  - Time-limit bootstrapping (Review Focus 3): with reward 1 every step, `gamma=0.9`, a perfect value function `V = 10` and truncation every 5 steps, returns are 10 everywhere; with termination in place of truncation they are the finite geometric sums.
  - `ActorCritic.act` shapes, log-probability consistent with `dist`, deterministic action equals the mean.
  - `ppo_update` moves the policy toward higher-advantage actions on a synthetic batch (advantage positive for positive actions; the mean rises) and reports finite statistics.
  - Learning: `ppo_train` on `BatchedCartPole(256, task="balance")` for 200,000 steps reaches a mean episode length above 200 of 250 (seeded; under 30 seconds on CPU).
  - Learning, marked `slow`: on `task="swingup"` with 256 environments, `lr=1e-3` and 1,500,000 steps (as built: at the textbook settings of 1024 environments and `lr=3e-4` PPO settles into spinning the pole, return about 120) the deterministic policy's mean return exceeds 200 of a possible 250 and the pole is within 0.2 rad of upright for the last 50 steps of at least 90% of 100 evaluation episodes.
  - `save_policy` / `load_policy` round trip gives identical actions; loading a missing file raises with the command in the message; the file loads with `weights_only=True`.
  - Device (Review Focus 1): 2,000 training steps run without error on `cpu`, and on `cuda` and `mps` when available.
- [ ] **Step 2: Run; they fail.**
- [ ] **Step 3: Implement.** Observation normalisation statistics update during training only. Keep `ppo_train` a readable loop: collect `n_steps` from every environment, compute advantages with `gae`, call `ppo_update`, log. If the slow swing-up test misses its threshold, tune only PPO's hyperparameters in the test call (number of environments, `n_steps`, learning rate, entropy coefficient, total steps up to 6,000,000) and record the tried settings; the acceptance condition stays.
- [ ] **Step 4: Run; they pass** — `.venv/bin/python -m pytest -q tests -m "not slow"` pristine, then the slow test.
- [ ] **Step 5: Commit** — `git add r101/learn tests/test_ppo.py && git commit -m "PPO for continuous control with vectorised environments"`

---

### Task 3: Planar walker and its policies

**Files:**
- Create: `assets/walker2d.xml`, `r101/envs/walker.py`, `tests/test_walker.py`

**Interfaces:**
- Consumes: Task 2, `r101.viz.render`.
- Produces:
  - `assets/walker2d.xml`: a planar biped written for this course (torso, two thighs, two shins, two feet as capsules; a root with slide x, slide z and hinge y; six actuated hinge joints with motor actuators and gear; a tracking camera named `track`; a flat floor; timestep 0.002).
  - `@dataclass WalkerParams(mass_scale=1.0, friction=1.0, motor_scale=1.0, delay=0, obs_noise=0.0)`.
  - `class VecWalker(n_envs, params=None, frame_skip=4, episode_steps=1000, reward_weights=None, action_mode="torque", seed=0)`: `params` is `None`, one `WalkerParams`, or a list of `n_envs` of them; `obs_dim = 17` (joint and root positions without x, then velocities clipped to ±10), `act_dim = 6`; follows the vectorised contract with NumPy arrays; terminates when the torso height or pitch leaves a healthy range. `reward_weights` defaults to `{"forward": 1.0, "alive": 1.0, "control": 1e-3}`; reward is their weighted sum of forward velocity, an alive bonus and the squared action. `action_mode="pd"` treats the action as joint-angle targets around a nominal standing pose, tracked by a PD law at the physics rate.
  - `randomize(ranges, rng)`; `privileged() -> (N, 4)`; `render(index=0, width=480, height=360) -> image`; `x_position() -> (N,)`.
  - `class TorchEnv(env, device)`: adapts a NumPy vectorised environment to tensors on a device for `ppo_train`.
- Produces (through `tools/train/nb4.py`, written in Task 9; this task provides the training functions it calls and trains the first version of each checkpoint): `walker_nominal`, `walker_velocity_only` (reward: forward term only), `walker_pd` (PD action mode), `walker_dr` (trained with randomised parameters).

- [ ] **Step 1: Write the failing tests.** Required cases: the model loads with 9 degrees of freedom and 6 actuators; the standing initial pose is healthy and falls only slowly with zero action (alive for at least 20 control steps); determinism with a seed; the vectorised contract (termination and truncation, `final_obs`); clipped actions and a finite state under random actions of size 100; `mass_scale`, `friction` and `motor_scale` change the compiled model as claimed (total mass; floor friction; actuator gear); `delay` shifts actions; `action_mode="pd"` holds the standing pose with zero action for 200 control steps; `TorchEnv` returns float32 tensors on the device; `render` returns an image in which the walker is visible (not all one colour).
- [ ] **Step 2: Run; they fail.**
- [ ] **Step 3: Implement the environment; tests pass.**
- [ ] **Step 4: Train the four policies** with `ppo_train` (32–64 environments, up to 5,000,000 steps each; use both GPUs or many CPU threads for the four runs in parallel). Acceptance, measured over 20 deterministic evaluation episodes of 1,000 steps in the nominal environment: `walker_nominal`, `walker_pd` and `walker_dr` travel at least 5 m on average without falling in at least 80% of episodes; `walker_velocity_only` only needs to make forward progress (its odd gait is the lesson). Look at a rendered clip of each and describe the gait in the report. If no setting reaches the threshold within the step budget, report the best result and the settings tried rather than lowering the bar silently.
- [ ] **Step 5: Commit** the environment, tests, the training function, and the four checkpoints with their metrics.

---

### Task 4: Pick-and-place environment and scripted expert

**Files:**
- Modify: `r101/envs/tabletop.py` (add the `agent` camera and `PickPlace`), `tests/test_tabletop.py`
- Create: `r101/expert.py`, `tests/test_pickplace.py`

**Interfaces:**
- Consumes: `make_tabletop`, `cube_pose`, `set_cube_pose`, `zone_position`, `r101.kinematics` (`fk`, `jacobian`, `ik_dls`, `panda_chain`), `r101.viz.render`.
- Produces (`r101.envs.tabletop`):
  - Camera `agent`: a view of the work area in which a cube is at least 9 pixels wide in a 96 × 96 image, with the zones and the gripper visible while it works.
  - `TASKS: list[tuple[str, str]]`, all six (cube colour, zone colour) pairs; `instruction(task) -> str`.
  - `class PickPlace(control_hz=20, max_steps=200, image_size=None, seed=0)`: `reset(seed=None, task=None, layout=None) -> obs`; `step(action) -> (obs, reward, done, info)` with `info = {"success": bool, "reason": str}`; `obs = {"state": (STATE_DIM,) float32, "task": (cube, zone), "instruction": str}` plus `"image": (S, S, 3) uint8` when `image_size` is set. `state` is `[hand position (3), gripper opening (1), target cube position (3), target zone xy (2), the other two cubes' positions (6)]`, `STATE_DIM = 15`; `PROPRIO = slice(0, 4)`.
  - Random layouts place the three cubes and two zones in the work area with at least 8 cm between any two objects and no cube starting inside a zone; `layout` fixes them.
  - `snapshot() -> dict` and `restore(snapshot)` (full simulator state, for DAgger queries and for re-rendering stored episodes); `render(camera="front", width=480, height=360)`.
  - The reward is 1 on the step success is first reached and 0 otherwise.
- Produces (`r101.expert`):
  - `class PickPlaceExpert(noise=0.0, seed=0)`: `reset()`; `act(env) -> action (4,)` from the simulator's true state: above the cube, down, close, lift, above the zone, down, open, up. With `noise > 0` it perturbs waypoints and speed so that demonstrations vary.
  - `collect_pick_demos(n, seed=0, noise=0.3, tasks=TASKS) -> dict` of arrays: `"state" (M, 15)`, `"action" (M, 4)`, `"episode" (M,)`, `"step" (M,)`, `"task" (E, 2)` as indices, `"seed" (E,)`, `"layout" (E, …)`; only successful episodes are kept and the number attempted is reported.
  - `relabel(env) -> action`: the expert's action for the environment's current state (for DAgger).

- [ ] **Step 1: Write the failing tests.** Required cases: the hand follows a commanded straight-line move within 5 mm; the commanded position stays inside the workspace box under 200 steps of action `[1, 1, 1, 0]`; actions of size 100 are clipped (Review Focus 4); the gripper closes on a cube and lifts it 10 cm without dropping it for 2 seconds; random layouts respect the spacing rule over 100 seeds; `reset(seed)` is reproducible; `snapshot`/`restore` reproduce the next 20 states exactly; a cube pushed off the table ends the episode with `success=False` and `reason="cube left the table"`; a policy that never moves ends at `max_steps` with `success=False` (Review Focus 5); success is detected only after release; the `agent` image has the right shape and a cube of at least 9 pixels; **the expert succeeds on at least 95 of 100 random episodes across all six tasks**, and with `noise=0.3` on at least 90 of 100.
- [ ] **Step 2: Run; they fail.**
- [ ] **Step 3: Implement.** Inside `step`, the commanded hand position moves by the clipped action, a few iterations of `ik_dls` from the current joint angles (with a posture term toward `PANDA_HOME` and the hand pointing down) give joint targets for the Panda's position actuators, and the simulator advances one control period. Tune contact and gripper settings in `make_tabletop` if cubes slip.
- [ ] **Step 4: If grasping cannot reach the expert thresholds within half a day of work,** switch the task to pushing as the spec provides: the hand stays at table height with the gripper closed, the expert moves behind the cube and pushes it into the zone, success is unchanged except that no release is needed, and the action's fourth component is ignored. Say so in the report; every later task works with either.
- [ ] **Step 5: Run the whole suite (pristine) and commit.**

---

### Task 5: The 2-D reaching task with two ways round

**Files:**
- Create: `r101/envs/reach2d.py`, `tests/test_reach2d.py`

**Interfaces:**
- Produces: `START`, `GOAL`, `OBSTACLE` (centre and radius) in the unit square; `class Reach2D(max_steps=80, dt=0.05, seed=0)` with `reset(seed=None) -> obs (4,)` (`[x, y, goal_x, goal_y]`, start jittered by ±0.03), `step(action (2,))` (a velocity, clipped to norm 1) `-> (obs, reward, done, info)` with `info = {"success", "collided", "side"}` (`side` is −1 or +1 for passing left or right of the obstacle); `expert_path(side, rng, wobble=0.02) -> (T, 2)` and `collect_reach_demos(n, seed=0, sides=(-1, 1)) -> dict` with `"obs" (M, 4)`, `"action" (M, 2)`, `"episode" (M,)`, `"side" (E,)`; `rollout(policy_fn, episodes, seed=0) -> dict` with success rate, collision rate and the sides taken; `draw(ax)` and `draw_paths(ax, paths, **kw)` for figures.

- [ ] **Step 1: Write the failing tests.** Required cases: expert demonstrations succeed 100% and split between the two sides in the requested proportion; the mean of a left and a right demonstration's first-phase actions points into the obstacle (this is what makes MSE cloning fail); a straight-up policy collides; `rollout` with the expert replayed open-loop succeeds; determinism with a seed; action clipping.
- [ ] **Steps 2–5:** fail, implement, pass, commit — `git commit -m "2-D reaching task with two homotopy classes"`

---

### Task 6: Behaviour cloning and DAgger

**Files:**
- Create: `r101/learn/bc.py`, `tests/test_bc.py`

**Interfaces:**
- Consumes: Tasks 4 and 5.
- Produces: `class Normalizer` (`fit(x)`, `__call__`, `inverse`, state dict); `class MLPPolicy(obs_dim, act_dim, hidden=(256, 256))`; `bc_train(obs, act, epochs, batch_size=256, lr=1e-3, hidden=(256, 256), device=None, seed=0, loss="mse") -> (policy_fn, model, normalizers, log)` where `policy_fn(obs_array) -> action_array` runs on NumPy inputs; `evaluate_reach(policy_fn, episodes, seed=0) -> dict`; `evaluate_pick(policy_fn, episodes, seed=0, tasks=TASKS, record=False) -> dict` with `"success"`, per-task success and optionally frames; `dagger(env_fn, expert, obs, act, rounds, episodes_per_round, epochs, beta=0.5, seed=0, **bc_kwargs) -> (policy_fn, log)` (each round rolls out a mixture of expert and learner actions, labels every visited state with the expert, aggregates and retrains; `log` has the success rate and dataset size per round); `save_bc` / `load_bc` in the checkpoint format.

- [ ] **Step 1: Write the failing tests.** Required cases: `Normalizer` round trip and constant-column safety; `bc_train` fits a linear map to 1e-3; on single-sided `Reach2D` demonstrations (left only) BC succeeds at least 90%; on two-sided demonstrations single-step BC also succeeds at least 90% (feedback lets it re-decide every step, so a small offset tips it to one side at the fork), while its predicted action on the stem just below the fork is the mean of the two modes (a lateral component near zero where the demonstrations' next actions go strongly left or right); on pick-and-place, BC from 200 demonstrations beats BC from 20 by at least 15 points of success; DAgger from 20 demonstrations for 4 rounds beats BC on those 20 demonstrations by at least 15 points (marked `slow`); checkpoints round-trip; the device test.
- [ ] **Steps 2–5:** fail, implement, pass, commit — `git commit -m "Behaviour cloning and DAgger"`

---

### Task 7: Action chunking and ACT

**Files:**
- Create: `r101/learn/act.py`, `tests/test_act.py`

**Interfaces:**
- Consumes: Tasks 4–6.
- Produces: `make_chunks(obs, act, episode, horizon) -> (obs (M, d), chunks (M, H, a), pad_mask (M, H))` (chunks that run past an episode's end are padded with the last action and masked); `class ChunkMLP(obs_dim, act_dim, horizon)` (chunking without a latent, for the ablation); `class ACT(obs_dim, act_dim, horizon, d_model=128, n_heads=4, n_layers=2, latent_dim=16)` with a transformer encoder over `[CLS, obs, action chunk]` giving the posterior mean and log-variance, a transformer decoder with learned position queries conditioned on the observation and `z`, `forward(obs, chunk=None, pad_mask=None) -> (pred (B, H, a), mu, logvar)` (prior `z = 0` when `chunk` is `None`), and `sample(obs, z=None)`; `act_loss(pred, chunk, pad_mask, mu, logvar, beta=10.0) -> (loss, parts)` (L1 on unpadded steps plus `beta` × KL); `act_train(obs, act, episode, horizon, epochs, ..., use_latent=True, device=None, seed=0) -> (model, normalizers, log)`; `class ChunkExecutor(policy_chunk_fn, horizon, mode="receding", execute=8, ensemble_k=0.01)` with `reset()` and `__call__(obs) -> action` (`"receding"` re-plans every `execute` steps; `"ensemble"` re-plans every step and averages overlapping predictions with exponential weights); `save_act` / `load_act`.

- [ ] **Step 1: Write the failing tests.** Required cases: `make_chunks` shapes, padding and masks at episode ends; `ACT.forward` shapes with and without the chunk, and gradients reach every parameter group; `act_loss` ignores padded steps; with `beta = 0` the model overfits 32 chunks to L1 below 0.01; `ChunkExecutor` in both modes calls the policy the expected number of times and, with a constant chunk, returns that chunk's actions in order; on two-sided `Reach2D` demonstrations `ChunkMLP` (no latent, horizon 16, each chunk executed open-loop) collides in at least 60% of episodes, because a chunk predicted before the fork is the mean of a left plan and a right plan; on left-only demonstrations the same `ChunkMLP` succeeds at least 90%; ACT reaches at least 85% success on the two-sided data, takes both sides across random `z` and seeds (each at least 20% of the time), and beats `ChunkMLP` by at least 30 points (marked `slow`; under 3 minutes on CPU); checkpoints round-trip; the device test.
- [ ] **Steps 2–5:** fail, implement, pass, commit — `git commit -m "Action chunking and ACT"`

---

### Task 8: Diffusion and flow-matching policies

**Files:**
- Create: `r101/learn/diffusion.py`, `tests/test_diffusion.py`

**Interfaces:**
- Consumes: Tasks 4–7 (`make_chunks`, `ChunkExecutor`, normalisers).
- Produces: `cosine_schedule(T) -> dict` of tensors (`"alpha_bar"`, `"beta"`, …); `time_embedding(t, dim) -> (B, dim)` (sinusoidal); `class Denoiser(x_dim, cond_dim, hidden=256, n_blocks=3, time_dim=64)` (residual MLP blocks, each modulated by the time and condition embedding; `cond_dim = 0` for unconditional toys); `ddpm_loss(model, x0, cond, schedule) -> loss` (noise prediction); `ddpm_sample(model, cond, shape, schedule, generator=None) -> x`; `ddim_sample(model, cond, shape, schedule, steps, generator=None) -> x`; `flow_loss(model, x1, cond) -> loss` (linear path from noise `x0` to data `x1`, target velocity `x1 − x0`, `t` uniform); `flow_sample(model, cond, shape, steps, generator=None, return_path=False) -> x`; `toy_dataset(name, n, rng) -> (n, 2)` for `"two_moons"`, `"ring"` (eight Gaussians) and `"two_modes"`; `generative_train(kind, x, cond, steps, ..., device=None, seed=0) -> (model, log)` for `kind in ("ddpm", "flow")`; `policy_train(kind, obs, act, episode, horizon, steps, ...) -> (model, normalizers, extras, log)`; `make_chunk_policy(kind, model, normalizers, extras, sample_steps, device) -> chunk_fn(obs) -> (H, a)`; `save_generative` / `load_generative`.

- [ ] **Step 1: Write the failing tests.** Required cases: the schedule's `alpha_bar` is monotone from near 1 to near 0; `ddpm_loss` and `flow_loss` are finite with correct shapes and reach every parameter; for a Gaussian data distribution with a hand-written optimal velocity field, `flow_sample` with 50 Euler steps transports noise to the data mean and standard deviation within 5%; after training on `"ring"`, at least 90% of 2,000 samples from each of DDPM (100 steps), DDIM (20 steps) and flow (20 steps) lie within three standard deviations of one of the eight modes and every mode receives at least 5% of them (marked `slow` if over 30 seconds); on two-sided `Reach2D` demonstrations the diffusion policy and the flow policy each reach at least 85% success and use both sides (marked `slow`); samplers are reproducible given a generator; checkpoints round-trip; the device test.
- [ ] **Steps 2–5:** fail, implement, pass, commit — `git commit -m "Diffusion and flow-matching: toys and policies"`

---

### Task 9: Training registry, demonstrations and checkpoints

**Files:**
- Create: `tools/train/nb4.py`, `tools/train/README.md`, `checkpoints/*.pt`, `checkpoints/*.npz`, `tests/test_checkpoints.py`
- Create: `r101/learn/hub.py` with `checkpoint_path(name) -> Path` and `require(name) -> Path` (raises `FileNotFoundError("checkpoints/<name> is missing; rebuild it with: python tools/train/nb4.py <entry>")`), and `check_config(config, expected: dict)` (raises `ValueError` naming the differing keys).

**Registry entries** (name → output → metric → threshold):

| Entry | Output | Metric | Threshold |
|---|---|---|---|
| `cartpole_swingup` | `cartpole_swingup.pt` | upright for the last 50 steps, share of 100 episodes | ≥ 0.9 |
| `cartpole_nominal`, `cartpole_dr`, `cartpole_teacher`, `cartpole_student` | four `.pt` files | as above in the nominal simulator; for `dr`, `teacher`, `student` also across the test range of Part 15 | ≥ 0.9 nominal; ≥ 0.7 mean across the range for the three robust ones; `cartpole_nominal` below 0.5 somewhere in the range |
| `walker_nominal`, `walker_velocity_only`, `walker_pd`, `walker_dr` | four `.pt` files | distance in 1,000 steps; share not fallen | Task 3's thresholds |
| `pick_demos` | `pick_demos.npz` (300 episodes, noise 0.3) | share of attempted episodes that succeeded | ≥ 0.9 |
| `reach_demos` | `reach_demos.npz` (200 episodes, two sides) | success | 1.0 |
| `pick_bc_20`, `pick_bc_300`, `pick_dagger` | three `.pt` files | success on 100 episodes | `bc_300` ≥ `bc_20` + 0.15; `dagger` ≥ `bc_20` + 0.15 |
| `reach_bc`, `reach_chunk`, `reach_act`, `reach_diffusion`, `reach_flow` | five `.pt` files | success; share taking each side | `reach_bc` ≥ 0.9 (single-step feedback survives the fork); `reach_chunk` ≤ 0.4 (the averaged plan collides); `act`, `diffusion`, `flow` ≥ 0.85 with both sides ≥ 0.2 |
| `pick_act`, `pick_diffusion`, `pick_flow` | three `.pt` files | success on 100 episodes | each ≥ `pick_bc_300` − 0.05, and at least one ≥ 0.8 |

Part 15's test range: `l` from 0.3 to 0.9 (nominal 0.5), `mp` from 0.05 to 0.3, `gain` from 0.6 to 1.2, `delay` 0 to 2; "the real robot" is `l = 0.8, mp = 0.25, gain = 0.7, delay = 2`. The teacher is `ppo_train` with `extra_obs=env.privileged`; the student is a network mapping the last 16 (observation, action) pairs to the teacher's privileged input, trained by regression on rollouts of the teacher, and evaluated by feeding its estimate to the frozen teacher.

- [ ] **Step 1: Write `tests/test_checkpoints.py`:** every registry output exists, loads with `weights_only=True`, is under its size limit, and carries `config` and `metrics` with the metric at or above its threshold; `require` on a missing name raises the message above; `check_config` reports differing keys (Review Focus 2); `tools/train/nb4.py --fast cartpole_swingup --out <tmp>` runs end to end in under a minute without writing into `checkpoints/`.
- [ ] **Step 2: Implement the registry and `r101/learn/hub.py`; add the student-estimator training function to `r101/learn/ppo.py` or a small `r101/learn/adapt.py` with tests (shapes, regression error falling, checkpoint round trip).**
- [ ] **Step 3: Run every entry** (in parallel across CPU cores and both GPUs). For an entry that misses its threshold, tune within its training function's documented hyperparameters and record what was tried; if a threshold proves wrong rather than hard, say so in the report with the numbers instead of changing it silently.
- [ ] **Step 4: Write `tools/train/README.md`** with the table above filled in with measured metrics and run times on this machine (GPU and CPU).
- [ ] **Step 5: Run the whole suite; commit code, README and checkpoints.**

---

### Task 10: Notebook 4 scaffolding

**Files:**
- Create: `tools/notebook_builder/nb4/__init__.py`, `nb4/sec00_setup.py`
- Modify: `tools/notebook_builder/assemble.py` (`NOTEBOOKS[4] = ("04_learning_to_act.ipynb", ["nb4.sec00_setup", "nb4.sec14_rl", "nb4.sec15_sim2real", "nb4.sec16_imitation", "nb4.sec17_act", "nb4.sec18_diffusion"])`)

- [ ] `sec00_setup.py`: the shared setup cells, then a cell importing what earlier notebooks taught (`from r101.geometry import *`, `from r101.kinematics import *`, `from r101.dynamics import *`, `from r101.optimal import *`), `import torch.nn as nn`, `import torch.nn.functional as F`, and a cell that defines `TRAIN = False` with one paragraph explaining it, the fast flag and where checkpoints come from. Assemble and execute the empty notebook: 0 errors. Commit.

---

### Tasks 11–15: Parts 14, 15, 16, 17 and 18 (five independent tasks, run in parallel after Tasks 1–10)

**Files (per Part N):**
- Create: `tools/notebook_builder/nb4/secNN_<slug>.py`, `tools/manim_scenes/partNN_<slug>.py`, `videos/partNN.{mp4,srt,vtt}`
- Slugs: `sec14_rl`/`part14_rl`, `sec15_sim2real`/`part15_sim2real`, `sec16_imitation`/`part16_imitation`, `sec17_act`/`part17_act`, `sec18_diffusion`/`part18_diffusion`

**Part work order:** as in the notebook 2 plan (read the spec row, the Part 2 files and the notes; write the section with at least two quizzes and one exercise; assemble and execute both variants, then with `--fast --device cpu`; write the scene; preview, contact sheet, audio check, tests, duration; final render; commit), with one addition for this notebook: every training cell follows the `TRAIN` rule in Global Constraints, prints the expected time before a long run, and after loading a checkpoint prints the metric stored in it.

**Part 14 · RL for robots.** Sections: 14.1 what changes when the agent is a robot: observations, torques or targets as actions, episodes with time limits, a PD loop underneath (recall Parts 6 and 9; where RL sits in the loop); 14.2 thousands of robots at once (`src("envs.cartpole", "cartpole_dynamics_torch")`, `BatchedCartPole`; steps per second against the number of environments on each available device as a plot — the place where the GPU earns its keep); 14.3 PPO for continuous actions in a page (`src("learn.ppo", "ActorCritic", "gae", "ppo_update")` and the training loop; what is new against the discrete PPO of the RL course: a Gaussian policy, vectorised rollouts, observation normalisation, truncation against termination); 14.4 balance in seconds, swing-up in about a minute, trained live (learning curve; a strip of 16 environments as a clip at three stages of training); 14.5 the same task five ways so far: a first look at the comparison Part 22 completes (LQR, iLQR, MPPI, PPO: interactions needed, compute at run time); 14.6 a walking robot (`VecWalker`; the checkpointed policy as a clip; `TRAIN = True` retrains in a few minutes); 14.7 the reward is the specification: the velocity-only gait against the shaped one, as two clips and a table of energy and speed; 14.8 torques against PD targets (the two policies' action traces and smoothness). Quizzes: why truncation must bootstrap; why parallel simulation helps PPO more than a bigger network would; what the velocity-only reward forgot. Exercises: `14.1` `discounted_returns_with_timeouts(rewards, values, terminated, truncated, gamma)`; `14.2` add an energy penalty term to a reward function and check its sign and scale. Video acts: a grid of thousands of cart-poles learning; the rollout, advantage, update loop; reward dials changing the gait; where RL sits in the loop.

**Part 15 · Sim-to-real.** Sections: 15.1 the reality gap, made concrete: the nominal swing-up policy on "the real robot" (longer, heavier pole, weaker and delayed motor) fails, shown as a clip and a number; 15.2 where gaps come from (a table: mass and geometry, friction and contact, actuators, latency, sensing) and a sweep of each parameter with the nominal policy: performance cliffs; 15.3 domain randomisation (`randomize`; train across the range live in about two minutes; the same sweeps, now flat but lower at the nominal point: robustness costs performance); 15.4 system identification: fit the simulator to data (collect 5 seconds from "the real robot", fit `l`, `mp`, `gain` by minimising one-step prediction error with CEM; recovered against true values; retrain or evaluate in the identified simulator); 15.5 adapt online, teacher and student: a teacher that sees the physics (`extra_obs=env.privileged`), then a student that infers it from its last 16 steps of history, trained by regression (the estimate converging within an episode as a plot; the four policies across the range as one figure); 15.6 the same story on legs: the walker's nominal and randomised policies on a heavier, slipperier, weaker robot, as clips and a bar chart; 15.7 a checklist for a real deployment (action smoothing and limits, observation noise, latency measurement, a safe fallback) and how legged robots ship today. Quizzes: why randomisation lowers nominal performance; what the student can and cannot infer from a history; when system identification beats randomisation. Exercises: `15.1` `sweep(policy, name, values)` returning success per value; `15.2` write the loss for the one-step prediction error used in identification. Video acts: a performance cliff as one parameter leaves its training value; randomisation widening the training distribution until reality is inside it; the teacher and student diagram with the history encoder; the walker on a different robot.

**Part 16 · Imitation: behaviour cloning and DAgger.** Sections: 16.1 when a reward is hard to write but a demonstration is easy; the expert built from Parts 4 and 10's tools (`PickPlaceExpert`; one demonstration as a clip with its action traces); 16.2 the dataset (what a step stores; 300 demonstrations as `pick_demos.npz`; normalisation); 16.3 behaviour cloning is supervised learning (`src("learn.bc", "MLPPolicy")`, the training loop; success against number of demonstrations: 10, 20, 50, 100, 300); 16.4 why it fails: compounding error on the 2-D task (the demonstrations as a tube; the learner's distance from the nearest demonstration against time; success against horizon); 16.5 noise in the demonstrations helps (clean against noisy expert data at equal size: recovery behaviour); 16.6 DAgger: ask the expert where the learner goes (`src("learn.bc", "dagger")`; success per round from 20 starting demonstrations, against plain cloning with the same number of labels); 16.7 what the action means: absolute targets against deltas, joint space against hand space, and why normalisation matters, as a small table from quick runs; 16.8 failure cases as clips. Quizzes: why test error under the expert's distribution misleads; what DAgger needs that plain cloning does not; why a delta action is easier to learn here. Exercises: `16.1` `split_by_episode(data, fraction)` (a split by step leaks); `16.2` `dagger_mixture(expert_action, learner_action, beta, rng)`. Video acts: demonstrations as a narrow tube; the learner drifting out; DAgger's labels funnelling it back; the arm doing the task.

**Part 17 · Action chunking and ACT.** Sections: 17.1 two ways round: demonstrations that share a stem and fork late; at the fork the data's next actions are two-peaked and a regression model predicts their mean (figure); the single-step policy of Part 16 still gets through, because feedback lets it re-decide every step and a hair's offset tips it to one side — it fails by compounding error, not by averaging; 17.2 predict a chunk (`src("learn.act", "make_chunks", "ChunkMLP")`; fewer decisions, less compounding error, time for a slow network) — and now the mean is fatal: a chunk predicted before the fork is the average of a left plan and a right plan and runs into the obstacle (clip; collision rate against chunk length; the same model trained on one side only succeeds); 17.3 executing chunks: open loop, receding horizon, temporal ensembling (`src("learn.act", "ChunkExecutor")`; smoothness and reactivity against the number of executed steps, with a mid-episode push); 17.4 a latent for the style: the CVAE (`src("learn.act", "ACT", "act_loss")`; what the encoder sees in training and why `z = 0` works at test time; sampled `z` choosing a side, as paths coloured by `z`); 17.5 ablations as one table: single step, chunk, chunk with ensembling, ACT; 17.6 ACT on pick-and-place (success, and action smoothness against plain cloning); 17.7 latency: a robot keeps moving while the network thinks; how chunks hide inference time, and the idea of real-time chunking. Quizzes: why the mean of two good actions can be a bad action; what the KL weight trades; why ensembling smooths but slows reactions. Exercises: `17.1` `ensemble_weights(n, k)`; `17.2` `pad_chunk(actions, start, horizon)` returning the chunk and its mask. Video acts: two modes round an obstacle and their fatal mean; overlapping chunks with ensembling weights; the latent choosing a mode; the encoder and decoder diagram.

**Part 18 · Diffusion and flow-matching policies.** Sections: 18.1 a different way to represent many answers: learn to turn noise into data (the ring of Gaussians; what a regression model does with it); 18.2 diffusion in four cells: the forward process, the noise-prediction loss, the reverse sampler (`src("learn.diffusion", "cosine_schedule", "Denoiser", "ddpm_loss", "ddpm_sample")`; samples at reverse steps 100, 60, 30, 0); 18.3 fewer steps: DDIM (`ddim_sample`; quality against steps); 18.4 flow matching: straight paths and a velocity field (`src("learn.diffusion", "flow_loss", "flow_sample")`; the learned field as arrows; sample paths against diffusion's; quality against Euler steps); 18.5 condition on what the robot sees: a diffusion policy and a flow policy on the two-ways-round task (denoising a chunk as a clip; both sides covered; success); 18.6 the four policies on pick-and-place: cloning, ACT, diffusion, flow — success, inference time per action, steps of sampling (one table, one figure); 18.7 what the big systems use and why, dated (Diffusion Policy; flow-matching action heads in vision-language-action models — the bridge to Part 19). Quizzes: why predicting noise is a regression problem with a unique answer although the data are multimodal; what straight paths buy at sampling time; why a policy samples a chunk and not one action. Exercises: `18.1` `add_noise(x0, t, schedule, noise)`; `18.2` `euler_integrate(velocity_fn, x0, steps)`. Video acts: noise flowing into several modes; noisy action chunks denoising into paths on both sides of the obstacle; curved diffusion paths against straight flow paths; the comparison table.

---

### Task 16: Notebook 4 integration and push

**Files:**
- Create: `04_learning_to_act.ipynb`
- Modify: `README.md` (mark Parts 14–18 as available; add the training section: `TRAIN`, checkpoints, `tools/train/nb4.py`)

- [ ] **Step 1:** `.venv/bin/python -m pytest -q tests` including slow tests: all pass.
- [ ] **Step 2:** Assemble and execute the notebook on CUDA: 0 errors; under 15 MB. Run it again with `R101_DEVICE=cpu` and 8 threads: under 12 minutes. Run it once with `TRAIN = True` forced through an environment variable `R101_TRAIN=1` (added to the setup cell for this purpose) on CUDA to prove every training path still works end to end; this run's outputs are not committed.
- [ ] **Step 3:** Final renders of Parts 14–18 and the audio check: five videos, each 3–5 minutes and under 15 MB; 0 flagged clips.
- [ ] **Step 4:** Update the README; commit; push `build`; fast-forward and push `main` after the plan's final review.
