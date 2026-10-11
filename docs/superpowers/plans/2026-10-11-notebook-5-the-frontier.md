# Notebook 5 (The Frontier) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** `05_the_frontier.ipynb` (Parts 19–22: vision-language-action models, world models, humanoids and whole-body control, and the map of the course) with its four narrated videos, the code and checkpoints behind them, and the final pass over the whole course.

**Architecture:** Four pieces of new code. `r101/learn/vla.py` builds a small vision-language-action model from scratch — image patches, instruction words and the hand's state as tokens in one transformer, with two interchangeable action heads (discrete action tokens decoded one at a time, and a flow-matching head that denoises a chunk) — trained on the pick-and-place demonstrations of notebook 4, with images re-rendered from stored states. `r101/learn/worldmodel.py` learns the cart-pole's dynamics as an ensemble and plans through it with the MPPI of Part 9, then learns a latent model from pixels. `r101/walking.py` holds the classical balance model (linear inverted pendulum, zero-moment point, preview control). The planar walker gains a motion-tracking task trained with the PPO of Part 14. The Unitree G1 model is vendored for inspection and a standing experiment.

**Tech Stack:** as in the notebook 4 plan.

**Spec:** `docs/superpowers/specs/2026-10-11-robotics101-design.md`

**Depends on:** the plans for notebooks 1–4. Task 1 needs notebook 4's Tasks 4 and 8 (pick-and-place, flow matching); Task 2 needs notebook 4's Task 1 and notebook 2's Task 3 (batched cart-pole, MPPI); Task 3 needs notebook 2's Task 3 (LQR); Task 4 needs notebook 4's Tasks 2 and 3 (PPO, walker).

## Global Constraints

- Everything in the notebook 1 plan's Global Constraints applies, and the notebook 4 plan's rules for devices, the laptop budget, checkpoints (`{"state_dict", "config", "metrics"}`, `weights_only=True`, each under 5 MB except the two vision-language-action checkpoints, which may be up to 25 MB each), demonstration sets and training scripts apply unchanged. This notebook's registry is `tools/train/nb5.py`, with the same command-line interface and the same rule that a checkpoint missing its threshold is not written.
- **Images** for the vision-language-action model are 96 × 96 RGB from the `agent` camera, re-rendered by replaying stored demonstration episodes (seed, layout and actions), never stored in the repository. Pixel values are scaled to `[0, 1]` float32.
- **Instructions** are the six sentences `"put the <cube> cube in the <zone> zone"`; the tokenizer is word-level over that vocabulary plus padding.
- **Held-out tasks** for compositional generalisation: (red, purple) and (blue, yellow). Training uses the other four pairs, so every colour word and every zone word is seen in training, but red is never paired with purple and blue never with yellow.
- **Honest reporting.** Where a small model trained from scratch falls short (held-out instructions, long imagined rollouts, a humanoid's push recovery), the notebook reports the measured number and says why; no threshold in this plan asks for success on the held-out tasks.
- **Dated landscape tables.** Parts 19–21 each end with a table of current systems. Every row carries a year, and every paper named in the notebook or in Part 22's reading list is checked by web lookup while writing: title, first author and year confirmed from the paper's own page or its arXiv listing. Anything that cannot be confirmed is left out.
- Default "Run All" of the notebook takes at most about 12 minutes on a laptop CPU; with `R101_FAST=1` under 2 minutes.
- Part authors read `docs/authoring-a-part.md` and the Part 2 section and scene files.

## Review Focus

1. **A learner on a MacBook runs the vision-language-action cells.** Expected: loading the checkpoint and running one evaluation episode works on MPS and on CPU in under a minute; `TRAIN = True` prints an honest time estimate first. Test: the model's forward pass, loss and one optimiser step run on `cpu`, and on `cuda` and `mps` when present (Task 1).
2. **An instruction outside the vocabulary** ("put the orange cube in the yellow zone", different word order, capital letters). Expected: the tokenizer lower-cases, raises `ValueError` naming the unknown word, and the notebook's "try your own instruction" cell catches it with a sentence. Test in Task 1.
3. **Planning through a model where it has no data.** Expected: the ensemble's disagreement is exposed and rises on states far from the training data; the planner's cost can penalise it; a test shows disagreement on out-of-distribution states exceeds in-distribution by a clear factor. Test in Task 2.
4. **Autoregressive decoding that goes wrong** (a token decoded outside the action range, or a NaN in the flow integration). Expected: decoded actions are always finite and inside `[-1, 1]`. Tests in Task 1.
5. **The humanoid falls during the standing experiment.** Expected: the experiment ends cleanly when the torso drops below a height threshold and reports the time, never running on with a fallen robot or printing simulator warnings. Test in Task 3.

---

### Task 1: A small vision-language-action model

**Files:**
- Create: `r101/learn/vla.py`, `tests/test_vla.py`

**Interfaces:**
- Consumes: `r101.envs.tabletop.PickPlace`, `TASKS`, `instruction`; `r101.expert.collect_pick_demos`; `r101.learn.diffusion` (`time_embedding`, flow-matching loss and sampler patterns); `r101.learn.act.ChunkExecutor`.
- Produces:
  - `VOCAB: list[str]`; `tokenize(text, max_len=8) -> (max_len,) int64` (lower-cases, pads, raises `ValueError(f"unknown word {w!r}; the vocabulary is ...")`).
  - `ActionTokenizer(n_bins=64, low=-1.0, high=1.0)`: `encode(actions (..., a)) -> int64`, `decode(tokens) -> float32` (bin centres; round trip within half a bin width; out-of-range inputs clipped).
  - `dct_matrix(n) -> (n, n)` (orthonormal DCT-II) and `compress_chunk(chunk (H, a), keep) -> (coefficients, reconstruction)` for the frequency-space tokenization demonstration.
  - `render_episodes(demos, indices, image_size=96) -> dict` with `"image" (M, S, S, 3) uint8`, `"proprio" (M, 4)`, `"action" (M, 4)`, `"episode" (M,)`, `"task" (M, 2)`: replays the listed episodes in `PickPlace` and renders each step.
  - `class TinyVLA(nn.Module)` with `__init__(image_size=96, patch=8, d_model=192, n_layers=4, n_heads=4, horizon=8, act_dim=4, proprio_dim=4, head="flow", n_bins=64, max_text=8)`; `prefix(image, text, proprio) -> (B, P, d)` (patch tokens from a small convolutional stem, word tokens, one state token, position and type embeddings, through the transformer); `loss(image, text, proprio, chunk, pad_mask) -> scalar`; `act(image, text, proprio, generator=None, steps=10) -> (B, H, a)` in `[-1, 1]`; `attention_to_patches(image, text, proprio) -> (B, G, G)` (how much the action read-out attends to each image patch, averaged over heads in the last layer, with `G = image_size // patch`).
    - `head="tokens"`: action tokens for the chunk (`H × a` of them) are appended to the prefix and decoded causally, one token at a time, with cross-entropy on the next token.
    - `head="flow"`: a velocity network takes the noisy chunk, the time and the pooled prefix and is trained with flow matching; `act` integrates it with `steps` Euler steps.
  - `vla_train(data, head, steps, batch_size=128, lr=3e-4, tasks=None, augment=True, device=None, seed=0, **model_kwargs) -> (model, log)` (random shifts of up to 4 pixels as augmentation; `tasks` restricts training to the listed (cube, zone) pairs).
  - `evaluate_vla(model, episodes_per_task, tasks, seed=0, device=None, execute=4, record=False) -> dict` with per-task success, overall success and optionally frames.
  - `save_vla` / `load_vla` in the checkpoint format.

- [ ] **Step 1: Write the failing tests.** Required cases: `tokenize` on each of the six instructions, case-insensitivity, the unknown-word error (Review Focus 2); `ActionTokenizer` round trip, clipping and bin count; `dct_matrix` is orthonormal and `compress_chunk` with all coefficients kept reconstructs exactly while keeping few of them reconstructs a smooth chunk within 5%; `render_episodes` reproduces stored proprioception within 1e-5 (the replay is exact) and returns images of the right shape that differ between two tasks' final frames; for each head: `prefix` shape, a finite `loss`, gradients reaching the stem, the transformer and the head, `act` output finite and inside `[-1, 1]` with the right shape (Review Focus 4), `attention_to_patches` non-negative and summing to 1 over patches; overfitting: each head drives the loss on 64 fixed samples down by a factor of 10 in 300 steps; the device test (Review Focus 1); checkpoint round trip gives identical actions for a fixed generator.
- [ ] **Step 2: Run; they fail.**
- [ ] **Step 3: Implement.** Keep the model small enough to read in one sitting: the stem, the token assembly and each head are each a short method with comments naming the corresponding piece of a full-scale system (vision encoder, language tokens, action tokens, action expert).
- [ ] **Step 4: Train both heads** on 600 demonstrations of the four training tasks (about 150 per task; images rendered once and held in memory) and measure, on 20 episodes per task: success on the four training tasks and on the two held-out tasks; a state-only baseline (the same demonstrations, `r101.learn.bc` on the state vector) for reference; inference time per chunk on CPU and GPU. Acceptance: at least one head reaches a mean success of 0.6 on the training tasks; attention maps for "red" and "green" instructions put their largest weight on different patches in at least 80% of 50 test scenes. If no setting reaches 0.6 within a training budget of 30 minutes on one GPU, report the best result, what was tried (more demonstrations, a larger stem, lower resolution of the token grid, a longer chunk), and what limits it.
- [ ] **Step 5: Run the whole suite (pristine) and commit** code, tests and the two checkpoints `tinyvla_flow.pt` and `tinyvla_tokens.pt`.

---

### Task 2: Learned world models for the cart-pole

**Files:**
- Create: `r101/learn/worldmodel.py`, `tests/test_worldmodel.py`

**Interfaces:**
- Consumes: `r101.envs.cartpole.BatchedCartPole` and `cartpole_dynamics_torch`; `r101.optimal.mppi`, `quadratic_cost`; `r101.geometry.wrap_angle`.
- Produces:
  - `featurize(x) -> (..., 5)`: `[p, cos(theta), sin(theta), p_dot, theta_dot]` for states `(..., 4)`.
  - `class DynamicsEnsemble(nn.Module)` with `__init__(n_models=5, hidden=128, state_dim=4, act_dim=1)`; `forward(x, u) -> (E, ..., 4)` next states from every member (each predicts the change in state from `featurize(x)` and `u`, with input and target normalisation stored as buffers); `predict(x, u) -> (mean (..., 4), disagreement (...,))` where disagreement is the largest standard deviation across members over the state components, in normalised units.
  - `collect(env_step, policy, x0, steps, rng) -> dict` of `"x", "u", "x_next"` for a single real system given as `env_step(x, u) -> x_next` (NumPy), so that "real interactions" are counted exactly.
  - `train_ensemble(model, data, epochs, batch_size=256, lr=1e-3, seed=0, device=None) -> log` (each member sees its own bootstrap resample).
  - `model_step_fn(model, device=None, member="mean") -> F_batch(X, U) -> X_next` in NumPy, for `r101.optimal.mppi`; `member="sample"` picks a random member per rollout.
  - `open_loop_error(model, x0, U, true_step) -> (H,)` position-and-angle error of an imagined rollout against the truth at each step.
  - `mbrl_swingup(true_step, episodes, steps_per_episode=200, seed=0, uncertainty_weight=0.0, **mppi_kwargs) -> (model, log)`: the loop of collecting with MPPI through the current model, adding to the data set and retraining; `log` has the real steps used, each episode's return and upright time.
  - `render_cartpole(x, size=64) -> (..., size, size) float32`: a drawn image of the cart and pole (no simulator), batched in torch.
  - `class LatentModel(nn.Module)` with `__init__(latent=32, size=64, act_dim=1)`: `encode(frames (B, 2, S, S)) -> z`, `step(z, u) -> z_next`, `decode(z) -> (B, 1, S, S)`, `reward(z) -> (B,)`; `latent_train(model, data, steps, horizon=5, ...) -> log` (multi-step latent prediction, reconstruction and reward losses); `imagine(model, frames, U) -> decoded frames (H, S, S)`.
  - `save_worldmodel` / `load_worldmodel`.

- [ ] **Step 1: Write the failing tests.** Required cases: `featurize` shape and values; the ensemble's members differ after initialisation and agree with the true dynamics to 1e-2 per step after training on 20,000 random transitions; disagreement on states far outside the data (speeds of 30) is at least five times that on held-out in-distribution states (Review Focus 3); `model_step_fn` works with `r101.optimal.mppi` (shapes, NumPy in and out); `open_loop_error` grows with the horizon; `mbrl_swingup` holds the pole within 0.3 rad for the last 50 steps of an episode after at most 3,000 real steps (marked `slow`; under 3 minutes on CPU); `render_cartpole` draws the pole at the right angle (the brightest pixels lie along the expected line); the latent model's five-step prediction error is below that of repeating the last frame after training (marked `slow`); the device test; checkpoint round trip.
- [ ] **Step 2: Run; they fail.**
- [ ] **Step 3: Implement.** If `mbrl_swingup` cannot reach its bar within 3,000 real steps, tune the planner and the model within the function's arguments and record what was tried; if the bar is wrong, report the measured number of steps instead of changing it silently.
- [ ] **Step 4: Run the whole suite (pristine) and commit.**

---

### Task 3: Balance: the linear inverted pendulum, and the G1

**Files:**
- Create: `r101/walking.py`, `tests/test_walking.py`, `assets/unitree_g1/` (vendored from MuJoCo Menagerie with its licence and a `SOURCE.md`)
- Modify: `r101/robots.py` (`load_g1`)

**Interfaces:**
- Consumes: `r101.optimal.lqr_infinite`; `r101.viz.render`.
- Produces (`r101.walking`):
  - `lipm_matrices(z_c, dt, g=9.81) -> (A (3,3), B (3,1), C (1,3))` for the state `[x, x_dot, x_ddot]`, input jerk and output zero-moment point `x − (z_c / g) x_ddot`.
  - `lipm_exact(x0, v0, zmp, z_c, t, g=9.81) -> (x, v)`: the closed-form motion of the centre of mass for a constant zero-moment point.
  - `capture_point(x, v, z_c, g=9.81) -> float`.
  - `footsteps(n, step_length, step_width) -> (n, 2)` and `zmp_reference(steps, step_time, double_support, dt) -> (T, 2)` (the zero-moment point held over the stance foot and moved during double support).
  - `preview_gains(A, B, C, Qe, R, horizon) -> (Ki, Kx (1,3), Gp (horizon,))` (preview control of the zero-moment point with integral action) and `preview_control(zmp_ref (T,), z_c, dt, horizon=160, Qe=1.0, R=1e-6) -> dict` with `"com" (T, 3)` and `"zmp" (T,)` for one axis.
  - `in_support(zmp_xy, foot_xy, foot_size) -> bool`.
- Produces (`r101.robots`): `load_g1() -> (model, data)` in its standing keyframe; `g1_info(model) -> dict` (counts of joints, actuated joints, bodies; total mass; height), computed from the model, not typed in.
- Produces (`r101.walking`): `stand(model, data, duration, kp, kd, push=None, record_fps=None) -> dict`: holds the standing pose with joint PD torques computed in Python; `push = (time, impulse_xyz)` applies a force to the torso for 0.1 s; returns the torso height and tilt over time, `"fell": bool`, `"t_fell"`, and frames. It stops when the torso drops below 60% of its starting height, with simulator warnings suppressed (Review Focus 5).

- [ ] **Step 1: Write the failing tests.** Required cases: `lipm_exact` against numerical integration; `capture_point` is where the centre of mass comes to rest when the zero-moment point is placed there; `zmp_reference` holds over each stance foot and has the right length; `preview_control` tracks a step reference in the zero-moment point with error under 1 cm after the transient and moves the centre of mass before the reference steps (anticipation); over a ten-step plan the realised zero-moment point stays inside the support polygon; `load_g1` loads, `g1_info` matches the model, and the robot's feet are on the floor; `stand` keeps the G1 up for 5 seconds without a push; a large push makes it fall and the run stops with `fell=True` and nothing on stderr; a small push is survived.
- [ ] **Step 2: Run; they fail.**
- [ ] **Step 3: Implement.** Vendor the G1 as the Panda was vendored (model and mesh files, licence, `SOURCE.md` with the upstream commit). If plain joint PD cannot keep the G1 standing for 5 seconds, try higher gains at the ankles and hips and gravity compensation from `mj_bias` before reporting it; the fallback is to run the standing and push experiment on the planar walker and keep the G1 for inspection and rendering only.
- [ ] **Step 4: Run the whole suite (pristine) and commit.**

---

### Task 4: Motion tracking on the planar walker

**Files:**
- Modify: `r101/envs/walker.py` (add `TrackingWalker`), `tests/test_walker.py`
- Create: `checkpoints/walker_reference.npz`

**Interfaces:**
- Consumes: `VecWalker`, `TorchEnv`, `ppo_train`, the `walker_nominal` checkpoint.
- Produces: `record_reference(policy, steps, slow=1.5) -> dict` with joint angles, torso height and pitch, and forward speed over one or more gait cycles of the given policy, resampled to play `slow` times slower; `class TrackingWalker(VecWalker)` whose observation adds the phase of the reference (`sin`, `cos`) and whose reward is `0.6 exp(−2 Σ(q − q_ref)²) + 0.2 exp(−10 (v − v_ref)²) + 0.1 exp(−40 (z − z_ref)²) + 0.1 exp(−0.1 Σ(q_dot − q_dot_ref)²)`, with early termination when the pose error exceeds a threshold and reference-state initialisation (episodes start at a random phase of the reference); `reference_pose(phase) -> qpos` for drawing the ghost.

- [ ] **Step 1: Write the failing tests** (contract, reward equals 1 when the state matches the reference exactly, phase advances and wraps, reference-state initialisation covers all phases, termination on large error). **Step 2: fail. Step 3: implement.**
- [ ] **Step 4: Train `walker_track`** (PPO, up to 5,000,000 steps). Acceptance over 20 episodes: mean tracking reward per step at least 0.6, forward speed within 20% of the reference's, no fall in at least 80% of episodes. Look at a clip with the reference drawn as a ghost; describe it.
- [ ] **Step 5: Commit** code, tests, the reference file and the checkpoint.

---

### Task 5: Training registry and checkpoints

**Files:**
- Create: `tools/train/nb5.py`, extend `tools/train/README.md`, extend `tests/test_checkpoints.py`

| Entry | Output | Metric | Threshold |
|---|---|---|---|
| `tinyvla_flow`, `tinyvla_tokens` | two `.pt` files | mean success on the four training tasks; success on the two held-out tasks (reported) | at least one ≥ 0.6 on training tasks |
| `wm_ensemble` | `wm_ensemble.pt` | one-step error; real steps to a held swing-up | error ≤ 1e-2; ≤ 3,000 steps |
| `wm_latent` | `wm_latent.pt` | five-step prediction error against the repeat-last-frame baseline | below the baseline |
| `walker_track` | `walker_track.pt`, `walker_reference.npz` | Task 4's metrics | Task 4's thresholds |

- [ ] Register the entries (each calling the training function of its module), run them, fill in the README table with measured metrics and times, extend the checkpoint tests, run the suite, commit.

---

### Task 6: Notebook 5 scaffolding

- [ ] `tools/notebook_builder/nb5/__init__.py`, `nb5/sec00_setup.py` (shared setup cells; imports of what earlier notebooks taught; the `TRAIN` switch as in notebook 4), and `NOTEBOOKS[5] = ("05_the_frontier.ipynb", ["nb5.sec00_setup", "nb5.sec19_vla", "nb5.sec20_world_models", "nb5.sec21_humanoids", "nb5.sec22_map"])`. Assemble and execute the empty notebook: 0 errors. Commit.

---

### Tasks 7–10: Parts 19, 20, 21 and 22

**Files (per Part N):** `tools/notebook_builder/nb5/secNN_<slug>.py`, `tools/manim_scenes/partNN_<slug>.py`, `videos/partNN.{mp4,srt,vtt}`; slugs `sec19_vla`/`part19_vla`, `sec20_world_models`/`part20_world_models`, `sec21_humanoids`/`part21_humanoids`, `sec22_map`/`part22_map`.

**Part work order:** as in the notebook 4 plan, with the `TRAIN` rule, and with every paper or system named checked by web lookup as Global Constraints require.

**Part 19 · Vision-language-action models.** Sections: 19.1 from a policy per task to one model told what to do; the task as images plus a sentence (three frames of an episode with its instruction; why the state vector of Part 16 is cheating); 19.2 everything is a token (`src("learn.vla", "tokenize", "ActionTokenizer")`; an image cut into patches; the hand's state as one token; what the sequence looks like); 19.3 actions as words: discrete action tokens decoded one at a time, as RT-2 and OpenVLA do (the bins; one decoded chunk token by token; why it is slow and coarse) and compressing a chunk in frequency space, the idea behind FAST (`src("learn.vla", "dct_matrix", "compress_chunk")`; coefficients kept against reconstruction error); 19.4 actions as a flow: an action expert that denoises a chunk conditioned on what the transformer saw, as in π0 (reuse Part 18's flow matching; steps against quality); 19.5 the model in one cell (`src("learn.vla", "TinyVLA")`, read with the anatomy in mind: vision encoder, language tokens, state token, backbone, action head); 19.6 results: both heads on the four training tasks, per task; the state-only policy for reference; inference time; clips of success and failure; 19.7 does it understand the sentence: the same scene with different instructions (it goes to a different cube); attention from the action read-out onto the image for "red" and "green"; a "try your own instruction" cell; 19.8 what it has not learned: the two held-out combinations, with the measured number, and why large models do better (pretraining on web images and text gives the words meaning before any robot data; many tasks and robots); 19.9 the landscape, dated, as a table: architecture, action representation, training data and what each added (RT-1, RT-2, Octo, OpenVLA, π0 and its successors, GR00T N1, Gemini Robotics, SmolVLA, Helix), then fine-tuning, co-training, action chunks at inference and reinforcement-learning fine-tuning in a paragraph each. Quizzes: what the action tokenizer trades with more bins; why a flow head produces a whole chunk in a few steps while token decoding needs one pass per token; why held-out combinations are harder than held-out positions. Exercises: `19.1` `bin_actions(a, n_bins)` and its inverse; `19.2` `count_tokens(image_size, patch, text_len, horizon, act_dim, head)` for both heads. Video acts: an image, a sentence and a hand state becoming one row of tokens; the transformer; action tokens un-binned into a gripper path next to a flow head denoising a chunk; the same scene with two instructions; pretraining as the missing ingredient.

**Part 20 · World models.** Sections: 20.1 a model you learn instead of derive: one-step prediction for the cart-pole (`src("learn.worldmodel", "featurize", "DynamicsEnsemble")`; predicted against true next state); 20.2 errors compound (`open_loop_error`; imagined against real rollouts over 50 steps for models trained on 1,000, 5,000 and 20,000 transitions); 20.3 knowing what you do not know: ensemble disagreement on and off the data (a heat map over angle and speed); 20.4 plan through the model: Part 9's MPPI with `model_step_fn` in place of the simulator (`src("learn.worldmodel", "model_step_fn")`; the swing-up); 20.5 learn while acting: the loop of `mbrl_swingup` (return against real steps; a few thousand steps against the millions PPO used in Part 14, on one plot with a logarithmic axis; what was paid instead: computation at every step); 20.6 penalising uncertainty (with and without the disagreement term, when data are scarce); 20.7 from pixels: a latent model (`render_cartpole`; `src("learn.worldmodel", "LatentModel")`; imagined frames against true frames at steps 1, 5, 10, 20; where it blurs); 20.8 acting in imagination: how Dreamer trains a policy inside the model and how TD-MPC plans in latent space (explained with one small demonstration: MPPI in the latent space on the reward head, with its measured result whatever it is); 20.9 the landscape, dated: Dreamer V3, TD-MPC2, DayDreamer, and video world models as simulators and data engines (Genie 3, Cosmos, V-JEPA 2), with what each is used for in robotics. Quizzes: why multi-step error grows faster than one-step error suggests; what disagreement measures and what it misses; why planning with a model is more sample-efficient and when it is worse. Exercises: `20.1` `rollout_model(step_fn, x0, U)`; `20.2` add the uncertainty penalty to a cost function. Video acts: a real rollout and an imagined one diverging; the MPPI fan inside a "dream" bubble; ensemble disagreement lighting up off the data; real steps against return for model-based and model-free learning.

**Part 21 · Humanoids and whole-body control.** Sections: 21.1 why legs are hard: a floating base, more joints than you can command independently, and contact as the only way to push on the world (`load_g1`, `g1_info`; a rendered frame; the degrees of freedom counted); 21.2 balance in one equation: the linear inverted pendulum and the zero-moment point (`src("walking", "lipm_matrices", "lipm_exact", "capture_point")`; the centre of mass falling away from the zero-moment point; the capture point as where to step); 21.3 walking as a plan for the zero-moment point (`src("walking", "footsteps", "zmp_reference", "preview_gains", "preview_control")`; the centre of mass weaving between the feet; anticipation; the realised zero-moment point inside the support polygon); 21.4 standing a real model (`stand` on the G1: holding the pose; pushes of increasing size; the largest push survived against the capture-point prediction; what stepping would add); 21.5 many tasks at once: whole-body control as prioritised tasks, shown with Part 7's null-space projector on two tasks, and stated as the quadratic programme real controllers solve; 21.6 learning it: tracking a reference motion (`TrackingWalker`; the reward term by term; the tracking policy with the reference as a ghost; the same recipe with human motion capture, retargeting, domain randomisation from Part 15 and a real robot); 21.7 two rates: a slow model that understands the scene and the instruction feeding a fast controller that keeps the robot upright, with the arithmetic of latency (the vision-language-action model of Part 19 at a few hertz, the controller at hundreds); 21.8 the landscape, dated: motion-tracking controllers (DeepMimic, AMP, BeyondMimic, ASAP, HOVER), two-rate humanoid models (GR00T N1, Helix), and how teleoperation supplies the data. Quizzes: why the zero-moment point must stay inside the support polygon; what the capture point tells you after a push; why a tracking reward uses exponentials of errors. Exercises: `21.1` `zmp_from_com(x, x_ddot, z_c)`; `21.2` `tracking_reward(q, q_ref, v, v_ref)` with the given weights. Video acts: an inverted pendulum becoming a centre of mass over a foot; the zero-moment point inside the support polygon and the centre of mass weaving between footsteps; a reference ghost and the tracking character; a slow planner feeding a fast controller.

**Part 22 · The map.** Sections: 22.1 the loop again, with every box filled (the diagram of Part 1; each Part placed; which boxes each modern system merges); 22.2 one task, five solutions: the cart-pole swing-up by LQR with iLQR, MPPI, PPO and model-based learning, on one table computed in the notebook — model needed, real interactions used, computation per decision, behaviour when the pole is 50% longer than assumed (each method re-run on the perturbed system); 22.3 a decision guide: when to derive and when to learn (a table of situations against methods, with the reason in one line each); 22.4 what is still unsolved (data at scale, dexterous and tactile manipulation, long-horizon reasoning, reliability beyond demonstrations, evaluation, safety), a paragraph each, tied to where the course touched it; 22.5 where to go next: a first real robot (what a low-cost arm kit and a quadruped development kit teach, without prices), and the frameworks each Part grows into (Pinocchio, Drake, MoveIt and OMPL, GTSAM, Isaac Lab, MuJoCo Playground, LeRobot, ROS 2); 22.6 reading list by Part, each entry verified; 22.7 the final quiz: twelve questions across the five notebooks, then `score()`. Exercise: `22.1` `pick_method(has_model, has_demos, needs_guarantee, contact_rich)` returning a recommendation the guide supports, tested on six cases. Video acts: the loop assembling Part by Part; the five solutions on one axis from "derive" to "learn"; a timeline of milestones; what is unsolved; the last frame hands the loop back to the learner.

---

### Task 11: Notebook 5 integration and the final pass over the course

**Files:** `05_the_frontier.ipynb`; `README.md`; `.github/workflows/mac-smoke.yml`

- [ ] **Step 1:** All tests including slow ones pass. Assemble and execute notebook 5 on CUDA (0 errors, under 15 MB), on CPU with 8 threads (under 12 minutes), and once with `R101_TRAIN=1` on CUDA (outputs not committed).
- [ ] **Step 2:** Final renders of Parts 19–22 and the audio check.
- [ ] **Step 3: Whole-course pass.** Re-execute all five notebooks from a fresh clone of the repository in a temporary directory with a fresh virtualenv built from `requirements.txt` alone (this is what the learner will do): 0 errors, with no network access after `pip install`. Check: every Part has its video, at least two quizzes and one exercise; total video duration and size; repository size; every checkpoint the notebooks name exists; `python -m r101.doctor` passes.
- [ ] **Step 4: macOS.** The smoke workflow executes all five notebooks with `R101_FAST=1` on the Apple Silicon runner on CPU and, if the runner exposes it, on MPS; the README states what was verified on macOS and what was not.
- [ ] **Step 5: README** final version: what the course is, the table of all 22 Parts, setup on a Mac and on Linux, devices, `TRAIN` and checkpoints, captions, regenerating notebooks, videos and checkpoints, licences of vendored models, the voice and how to change it, known limits (the honest numbers from Parts 19–21).
- [ ] **Step 6:** Commit; push `build`; fast-forward and push `main` after the plan's final review.
