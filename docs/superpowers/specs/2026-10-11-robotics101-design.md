# Robotics 101: from a two-link arm to vision-language-action models

## Goal

A self-study robotics course in the style of `~/workdir/rl-from-bandits-to-grpo`: every algorithm is built from
scratch in NumPy or PyTorch, run, plotted and quizzed. It climbs from rigid transforms to the 2026 frontier
(vision-language-action models, world models, humanoids). Each of its 22 Parts opens with a narrated,
3Blue1Brown-style Manim lesson.

The learner knows machine learning and RL well and is new to robotics. They will study on a MacBook alone while
travelling, so the course must run on Apple Silicon and work offline from a clone.

**Success criteria**

- Five notebooks, 22 Parts, committed with executed outputs. Every notebook runs top to bottom with zero errors on
  CUDA and on CPU. The MPS path is exercised on a macOS runner (see "Devices").
- Default "Run All" of any one notebook takes at most about 12 minutes on a laptop CPU (measured here with
  `R101_DEVICE=cpu` and 8 threads). Heavy training loads a
  shipped checkpoint unless the learner opts in to retrain.
- 22 narrated videos in `videos/partNN.mp4` (1080p30, H.264 + AAC, 3–5 minutes each, about 85 minutes in total),
  with subtitles, playable inline in local Jupyter.
- Every Part has at least two quizzes and at least one coding exercise with tests and a hidden reference solution.
  Every reference solution passes its own tests.
- A fresh clone needs no network access after `pip install`: robot models, checkpoints, demonstration data and
  videos are in the repo.
- Private GitHub repository `romaf5/robotics101`.

**Non-goals**

- Real hardware, ROS 2, Isaac Lab, JAX/MJX. They do not run (or run badly) on a Mac, and frameworks hide the
  mechanisms the course is meant to teach. Part 22 says where to go next for each.
- Google Colab support. Videos and MuJoCo rendering target local Jupyter.
- State-of-the-art results. Models are small enough to train in minutes; the point is the mechanism.

## Curriculum

| Notebook | Part | Topic |
|---|---|---|
| `01_geometry.ipynb` | 1 | The robot loop and the map of the stack |
| | 2 | Rotations and rigid transforms |
| | 3 | Forward kinematics |
| | 4 | Jacobians and inverse kinematics |
| `02_physics_and_control.ipynb` | 5 | Dynamics and simulation |
| | 6 | Feedback control: PID, gravity compensation, computed torque |
| | 7 | Task-space and impedance control |
| | 8 | Optimal control: LQR and iLQR |
| | 9 | MPC and MPPI |
| `03_planning_and_estimation.ipynb` | 10 | Motion planning: A*, PRM, RRT, RRT* |
| | 11 | State estimation: Bayes, Kalman, EKF, particle filters |
| | 12 | SLAM |
| | 13 | Perception: cameras, depth, point clouds |
| `04_learning_to_act.ipynb` | 14 | RL for robots |
| | 15 | Sim-to-real |
| | 16 | Imitation: behaviour cloning and DAgger |
| | 17 | Action chunking and ACT |
| | 18 | Diffusion and flow-matching policies |
| `05_the_frontier.ipynb` | 19 | Vision-language-action models |
| | 20 | World models |
| | 21 | Humanoids and whole-body control |
| | 22 | The map: comparison, decision guide, reading list, final quiz |

### Threads that tie the Parts together

- **The loop.** Part 1 draws sense → estimate → plan → control → act. Every later Part fills one box, and every
  video ends on that diagram with its box lit.
- **Cart-pole, five ways.** On the model Part 5 derives: LQR balance and iLQR swing-up (8), MPPI (9), PPO (14),
  planning in a learned model (20). Part 22 compares the four swing-ups and LQR's balance on data, compute and
  robustness. (Amended 2026-11-02 to match Part 22's count: Part 5 derives the model and does not solve the task.)
- **Your controller becomes the teacher.** The inverse kinematics of Part 4 drives the scripted expert that
  generates the demonstrations for Parts 16–19: hand-written waypoints (hover, descend, close, lift, carry, lower,
  open) computed from the simulator's true state and turned into joint commands by `ik_dls`. (As built, the expert
  does not use Part 10's planner, since the tabletop is uncluttered; a planner is what you add when something is in
  the way. Amended 2026-10-11 to match the code.)
- **PD underneath.** The PD loop of Part 6 stays in service underneath wherever a robot is given joint targets: on
  the arm, its planners send them, and so do the learned arm policies of Parts 16–19 (through Part 4's inverse
  kinematics and the Panda's joint position servos, at every 2 ms physics step: 500 times a second); the walker in
  its PD mode (Part 14) and the G1 humanoid (Part 21) rely on it too; the cart-pole policies and the torque walkers
  command forces and torques themselves. Part 7's task-space controllers command torques through Jᵀ, with no joint
  PD under them. (Amended 2026-11-02 to match the code.)

### The robots

| Robot | Implementation | Used in |
|---|---|---|
| Planar 2-link and n-link arm | NumPy + matplotlib | 1–7, 10 |
| Pendulum, cart-pole | NumPy; a batched PyTorch version for parallel simulation | 5, 8, 9, 14, 20 |
| Unicycle mobile robot in a 2-D map | NumPy | 10–12 |
| Franka Panda, 7 joints + gripper | MuJoCo, model vendored from MuJoCo Menagerie | 3–7, 13, 16–19 |
| Planar walker (biped) | MuJoCo, own MJCF | 14, 15, 21 |
| Unitree G1 humanoid | MuJoCo, vendored from Menagerie | 21 |

The tabletop task for Parts 16–19 is "put the named cube in the named zone" with the Panda. If stable grasping
costs more than half a day of tuning, the task becomes pushing the cube into the zone; everything downstream is
unchanged.

**Stretch goals**, attempted only after all required content is finished: a shipped Unitree Go2 quadruped walking
policy for Part 15, and a shipped G1 walking policy for Part 21.

## What each Part builds and what its video shows

| Part | You build | Video: the one intuition | Key animation |
|---|---|---|---|
| 1 Robot loop | A sense-plan-act loop for a 2-link arm; configuration space versus task space; degrees of freedom | A robot is a loop from sensor readings to motor torques; its configuration is the smallest set of numbers that pins down its pose | The loop diagram builds up; the arm's two angles become a point in a square; a workspace obstacle morphs into a blob in configuration space |
| 2 Transforms | SO(2), SO(3), axis-angle, quaternions and slerp, SE(3), frame chains, gimbal lock | The columns of a rotation matrix are where the axes land; composing transforms chains frames, and order matters | Axes rotating with the matrix columns tracking them; two rotations in both orders; a world → base → gripper → object chain |
| 3 Forward kinematics | FK by trigonometry, then as a product of transforms; a generic chain; own FK for the Panda matching MuJoCo to 1e-6 | FK multiplies one transform per joint, base to tip | Frames stacking along the arm; one joint moving everything downstream; the workspace being swept |
| 4 Jacobians, IK | Analytic 2-link IK; geometric Jacobian with a finite-difference check; singularities and the manipulability ellipse; transpose, pseudo-inverse and damped least-squares IK; null-space posture; 6-D pose IK on the Panda | The Jacobian is the local linear map from joint velocity to hand velocity; IK follows it backwards in small steps | Wiggling each joint draws a Jacobian column; the ellipse collapsing at a singularity; IK iterations converging, with damping taming the blow-up |
| 5 Dynamics | Pendulum by Newton and Lagrange; Euler, semi-implicit Euler and RK4 with energy plots; the manipulator equation for the 2-link arm checked against MuJoCo's mass matrix and bias forces; cart-pole; what a simulator does per step; contact and friction | Dynamics is F = ma in joint space; simulation integrates it in small steps, and the integrator matters | Phase portrait where Euler spirals out and the symplectic step stays on the level set; "felt inertia" changing as the arm folds; the per-step pipeline of a physics engine |
| 6 Feedback control | P, PD, PID on one joint; damping ratio; sag under gravity fixed by an integral term or gravity compensation; joint-space tracking on the Panda; computed torque; limits, delay, noise, model error | Feedback is a spring and a damper on the error; a model cancels what the spring cannot | A virtual spring-damper pulling a joint to target; step responses for three damping ratios; sag and its two fixes |
| 7 Task-space control | Cartesian PD through Jᵀ; operational-space control; null-space posture; impedance control; position versus impedance control in contact with a wall; wiping a table with a force target | Jᵀ turns a force at the hand into joint torques, so the hand can be made to behave like a spring | A hand force decomposed into joint torques; a virtual spring from hand to target; stiff versus soft contact with force traces |
| 8 LQR, iLQR | Riccati recursion from the Bellman equation; LQR balance of the cart-pole and its region of attraction; iLQR swing-up with line search and regularisation | With linear dynamics and quadratic cost the value function is a quadratic bowl and the optimal controller a gain matrix; iLQR re-linearises along the trajectory | Quadratic bowls propagating backwards in time; iLQR iterations bending a trajectory into a swing-up |
| 9 MPC, MPPI | Receding-horizon control under disturbances; random shooting, CEM and MPPI with batched rollouts; swing-up and an arm reaching round an obstacle with a non-differentiable cost | Plan a short horizon, take one step, plan again; MPPI averages random action sequences, weighted by how well they did | A fan of sampled rollouts coloured by cost; weights collapsing onto the good ones; a push and the recovery |
| 10 Planning | Configuration-space obstacles; A*; PRM; RRT, RRT-Connect, RRT*; shortcut smoothing and time parametrisation; executing the plan with the Part 6 controller | Planning is search in configuration space, where the robot is a point; grids die with dimension, so sample | The workspace obstacle and its configuration-space blob; an A* wavefront; an RRT growing; RRT* rewiring; the arm replaying the path |
| 11 Estimation | Histogram Bayes filter in a corridor; Kalman filter as a product of Gaussians; EKF for the unicycle with range-bearing landmarks; particle filter with a kidnapped robot | Belief is prediction times measurement; the Kalman gain says how much to trust the sensor over the model | A 1-D belief shifting and widening, then sharpening; a covariance ellipse breathing along a path; particles collapsing |
| 12 SLAM | Why localisation and mapping are coupled; small EKF-SLAM; pose-graph SLAM by Gauss–Newton on SE(2) with loop closures; a 2-D ICP front end | SLAM is a network of springs between poses and landmarks; loop closure is the spring that snaps the map into shape | Odometry drifting round a loop; a loop-closure edge appears and the graph relaxes; the sparsity pattern |
| 13 Perception | Pinhole model, intrinsics and extrinsics; RGB-D from a MuJoCo camera; back-projection to a point cloud in the world frame; RANSAC table removal; cube pose; reaching the detected cube with IK | A camera is a projection that throws depth away; depth or a second view inverts it, and Part 2's transforms put the points in the robot's frame | Rays through a pinhole; depth pixels lifting into a cloud; the camera → world chain; a plane fit leaving the object |
| 14 RL for robots | Batched PyTorch cart-pole with thousands of parallel environments; continuous-action PPO with GAE; throughput against number of environments on each device; a walking planar biped; reward-shaping experiments; torques versus PD targets | RL works for robots because simulation is cheap; the reward terms are the specification, and the robot does what you reward | A grid of thousands of cart-poles learning; the rollout → advantage → update loop; reward dials changing the gait |
| 15 Sim-to-real | The reality gap shown sim-to-sim (mass, friction, motor strength, latency, noise); domain randomisation; system identification; teacher–student with a history encoder (RMA-style) | A policy overfits its simulator; randomise it so reality is one more sample, or let the policy infer the physics from its recent history | A performance cliff as a parameter leaves its training value; randomisation widening the distribution; the teacher → student diagram |
| 16 Imitation | Scripted expert and dataset format; behaviour cloning; compounding error measured over time; noise injection; DAgger; action representations and normalisation | Small mistakes take the learner to states the expert never visited; DAgger asks the expert what to do there | Demonstrations as a narrow tube; the learner drifting out of it; DAgger labels funnelling it back |
| 17 ACT | Multimodal demonstrations where an MSE policy averages the modes and crashes; action chunks; temporal ensembling; ACT (CVAE + transformer); ablations | Predicting a chunk commits to one mode and shortens the horizon over which errors compound | Two modes round an obstacle and their fatal mean; overlapping chunks with ensembling weights; the latent choosing a mode |
| 18 Diffusion, flow | DDPM and flow matching on a 2-D toy; a conditional diffusion policy and a flow policy on the multimodal task; few-step sampling; a comparison of BC, ACT, diffusion and flow | Learn to denoise actions: start from noise and follow a learned field to a sample from the demonstrations | Noise particles flowing into several modes; noisy action chunks denoising into paths on both sides of the obstacle; curved diffusion paths versus straight flow paths |
| 19 VLAs | The anatomy of a VLA; action tokens by binning, and frequency-space compression (FAST) on a toy; a flow-matching action head; TinyVLA (small ViT + text + transformer) with both heads, trained on language-conditioned tabletop demonstrations; held-out instruction combinations; attention maps; the model landscape | A VLA is a language model whose vocabulary includes motor commands; web pretraining gives it concepts and robot data teaches it to act | Image patches and words becoming tokens and passing through a transformer; action tokens un-binned into a gripper path; the two head types side by side |
| 20 World models | An ensemble dynamics model of the cart-pole; compounding model error; Part 9's MPPI on the learned model; sample efficiency against PPO; a small latent model from pixels and its imagined rollouts; the model landscape | A robot that can predict can practise in its head; model errors compound, so keep horizons short and uncertainty visible | Real and imagined rollouts diverging; the MPPI fan inside a "dream" bubble; ensemble disagreement as uncertainty |
| 21 Humanoids | Floating base and underactuation; centre of mass, support polygon, ZMP; linear inverted pendulum with preview control and footsteps; the G1 in MuJoCo standing under PD and being pushed; a motion-tracking reward (DeepMimic-style) on the planar walker; the mocap → retarget → track → deploy pipeline; two-rate architectures | A humanoid can only push on the world through its feet; balance means steering contact forces, and learned controllers get there by tracking human motion in simulation | An inverted pendulum becoming a centre of mass over a foot; the ZMP inside the support polygon; a reference ghost and the tracking character; a slow planner feeding a fast controller |
| 22 The map | The full stack with every Part placed; cart-pole five ways; a classical-versus-learned decision guide; open problems; what to buy and which frameworks to graduate to; reading list; final quiz | Classical methods give precision and guarantees where you have a model; learning fills in where you cannot write one | The stack assembling Part by Part; a model-based ↔ learned axis; a timeline of milestones |

Parts 19–21 each include a short, dated "landscape" table of current systems (for example RT-2, OpenVLA, π0 and
its successors, GR00T, Gemini Robotics, SmolVLA; Dreamer V3, TD-MPC2, Genie 3, Cosmos, V-JEPA 2). Every paper in
the Part 22 reading list is checked by web lookup at build time; nothing is cited from memory alone.

## Layout

```
01_geometry.ipynb … 05_the_frontier.ipynb     executed, with outputs
r101/                         shared package, importable from the repo root
  core.py                     pick_device, seed_everything, plot style, Timer, FAST flag
  quiz.py                     quiz / answer / check / solution / score (hashed answers, as in the RL course)
  viz.py                      MuJoCo GL setup and rendering, matplotlib-to-frames, show_video
  doctor.py                   `python -m r101.doctor`: environment self-check
  geometry.py kinematics.py dynamics.py control.py optimal.py planning.py estimation.py
  envs/                       planar arm, cart-pole (NumPy and batched torch), unicycle, tabletop, walker
  expert.py                   scripted demonstrator (IK + planner)
  learn/                      PPO, BC, ACT, diffusion/flow, TinyVLA, world model
assets/                       MJCF models with their licence files
checkpoints/                  small .pt weights and .npz demonstration sets
videos/partNN.mp4 .srt .vtt
tools/notebook_builder/       common.py, assemble.py, run_nb.py, nb1/ … nb5/ with one secNN_*.py per Part
tools/manim_scenes/           style.py, voice.py, render.py, preview.py, qa_audio.py, script.py, partNN_*.py
tools/train/                  scripts that produce everything in checkpoints/
tests/
.github/workflows/mac-smoke.yml
docs/superpowers/specs/, plans/
README.md  requirements.txt  requirements-dev.txt
```

### Units and their boundaries

- **`r101` is the single source of truth for code that more than one notebook uses.** The notebook that teaches
  an algorithm shows its source through a builder helper, `src("kinematics", "ik_dls")`, which copies the function
  text from the package into a code cell. Later notebooks import it. The taught code and the reused code therefore
  cannot drift, and the tests cover both. Code used by one Part only is written directly in that Part's section file.
- **Notebook builder**, carried over from the RL course: `secNN_*.py` files export `CELLS`; `assemble.py N`
  builds notebook N (with `--solutions` for the variant with exercises filled in); `run_nb.py` executes it.
  `common.py` gains `src(...)` and a `video(n)` cell that also carries the subtitle track.
- **Scenes** import only `style`, `numpy` and `r101`. Any number or curve on screen is computed by `r101` code
  (for example, the IK animation runs the real `ik_dls`), so videos cannot disagree with the notebooks.
- **`style.py` and `voice.py`** are the only places that define colours, fonts, the title card, the loop-diagram
  outro, narration helpers and the pronunciation map. Scenes do not hard-code colours.
- **`tools/train/`** scripts are the only writers of `checkpoints/`. Each is deterministic given a seed and prints
  the metric that its notebook cell quotes.

### Notebook conventions

Each Part follows one template: header and motivation, the video, then intuition → maths → code in small cells →
experiment → "what to notice"; quizzes and exercises along the way; an "On a real robot" box (what changes on
hardware, which libraries do this for you); takeaways and a bridge to the next Part.

- **Training cells.** A run that takes under about two minutes on a laptop always trains live. Anything longer
  starts with `TRAIN = False`, which loads the checkpoint; `TRAIN = True` retrains and prints the expected time.
- **`R101_FAST=1`** shrinks every training loop so tests can execute all notebooks in a few minutes.
- **Display.** Simulations and 2-D animations go through one helper, `show_video(frames, fps)`, which embeds a
  small H.264 clip. `imageio-ffmpeg` bundles its own ffmpeg, so the Mac needs nothing from Homebrew. Each notebook
  stays under about 15 MB.

## Devices

- `pick_device()` returns `cuda`, else `mps`, else `cpu`; `R101_DEVICE` overrides it. `PYTORCH_ENABLE_MPS_FALLBACK=1`
  is set before PyTorch is imported, so an operator missing on MPS falls back to the CPU instead of failing.
- All tensors on a device are float32 (MPS has no float64). Linear algebra for the classical Parts stays in NumPy.
- Physics runs on the CPU in MuJoCo on both platforms. The GPU is used for networks and for the batched PyTorch
  cart-pole of Part 14, which is where the notebook measures throughput on each device.
- For networks too small to benefit from a GPU, the notebook picks the CPU and says why.
- MuJoCo rendering: CGL on macOS; on Linux without a display, `MUJOCO_GL=egl` is set before import.
- **Verification.** CUDA and CPU are tested locally. MPS cannot be tested locally, so
  `.github/workflows/mac-smoke.yml` runs on an Apple Silicon runner: the unit tests, a short training step on MPS,
  a MuJoCo render, and all five notebooks with `R101_FAST=1`. It triggers manually and on pushes that touch code,
  not videos, because macOS minutes on a private repository count tenfold against the free quota. If the runner
  turns out not to expose MPS, the README will say so plainly and `python -m r101.doctor` becomes the check to run
  on the MacBook.

## Videos

- **Pipeline:** ManimCE with `manim-voiceover`, as in `~/workdir/headsup-poker-video`. Animation timing follows the
  audio. `with self.say("…"):` speaks a line and writes its subtitle.
- **Voice:** Kokoro (local neural TTS, open weights) through a custom speech service, cached per Part. The first
  milestone delivers 20-second samples of three voices so the choice is made before most videos are rendered. The
  service is one class, so ElevenLabs or OpenAI can replace it without touching scenes. If Kokoro cannot be
  installed, the gTTS service from the poker video is the fallback.
- **Pronunciation map:** written form for subtitles, spoken form for the voice ("SE(3)" → "S E three", "RRT*" →
  "R R T star", "MuJoCo" → "moo jo co").
- **Structure:** title card → a question as the hook → three or four acts → one-line takeaway → the loop diagram
  with this Part's box lit. Narration is 450–800 words per Part.
- **Look:** dark background, the 3b1b palette, serif text, as in the earlier videos. Fixed colour roles: joint
  angles and configuration = blue, task space and the end effector = yellow, forces and torques = red, estimates
  and beliefs = teal, learned components = purple, ground truth and reference = grey.
- **Subtitles:** `partNN.srt` beside each video, a soft subtitle track inside the mp4, and `partNN.vtt` referenced
  from the notebook's `<video>` element so captions can be switched on in Jupyter.
- **Size:** at most about 15 MB per Part, about 300 MB in total, committed with plain git (no LFS) so a clone is
  complete. Preview renders stay in the ignored `media/` directory; a final render is committed once per Part.

## Testing and review

- **Maths:** FK against MuJoCo; Jacobians against finite differences; IK convergence; mass matrix and bias forces
  against MuJoCo; energy behaviour of the integrators; Riccati residual and closed-loop stability; collision-free
  plans; the Kalman filter against batch least squares; pose-graph error falling after optimisation; the batched
  torch cart-pole against the NumPy one.
- **Learning code:** shapes, loss decreasing on a fixed batch, the action tokeniser round trip, the flow sampler.
  Training scripts assert a success threshold before writing a checkpoint.
- **Notebooks:** every notebook assembles; every Part has its video cell, at least two quizzes and one exercise;
  the `--solutions` variant executes with every `check(...)` passing; every notebook executes with `R101_FAST=1`
  on CPU with no error cells. The committed notebooks come from a full run on CUDA, also with no error cells.
- **Videos:** a contact sheet per Part is inspected for overlaps, clipping, leftover objects and text off-screen;
  each narration clip is transcribed with Whisper and compared with its text (similarity at least 0.8); each
  video's duration is checked against the 3–5 minute target; each Part's scene file declares its `PartNN` scene.

## Delivery plan

1. **Foundation and notebook 1.** Repository, private GitHub remote, `r101` core, builder, video pipeline, voice
   samples, then Parts 1–4 with their videos. Pushed as soon as it is done so the look and the voice can be judged;
   work continues unless redirected.
2. **Notebooks 2 and 3** (Parts 5–13), which depend only on notebook 1.
3. **Environments, expert, checkpoints,** then **notebook 4** (Parts 14–18).
4. **Notebook 5** (Parts 19–22).
5. **Final pass:** full executions on CUDA and CPU, the macOS smoke run, reading-list verification, README, push.
6. **Stretch goals,** if time remains.

After step 1 fixes the conventions with a reference Part, Parts are built by parallel subagents, one per Part,
each producing the `r101` module, tests, notebook section and scene. Shared files (`style.py`, `voice.py`,
`common.py`, `r101/core.py`, `r101/viz.py`, `r101/quiz.py`) have one owner and are not edited by Part agents.
Every Part is reviewed (executed section, contact sheet, audio check) before it is accepted.

## Assumptions to verify in step 1

| Assumption | If it fails |
|---|---|
| Kokoro installs and runs on Python 3.12 under WSL | gTTS service from the poker video |
| MuJoCo renders headless under WSL through EGL | OSMesa, or software rendering through Mesa |
| JupyterLab keeps the `<track>` element in a Markdown cell | Captions through the mp4's soft track and the `.srt` file only |
| GitHub's Apple Silicon runners expose MPS and can create a MuJoCo GL context | Smoke test covers macOS on CPU; MPS is checked with `r101.doctor` on the MacBook |
| Menagerie's Panda and G1 licences allow vendoring | Download script with a cached copy; own primitive-geometry arm for the Panda |

## Rejected approaches

- **One notebook**, as in the RL course. With 22 Parts, a simulator and training cells, a single file would be slow
  to run, and a failure in an early Part would block every later one.
- **Building on Isaac Lab, MJX, ROS 2 or LeRobot.** Isaac does not run on macOS, JAX has no usable Metal backend,
  and ROS 2 on macOS is fragile. The frameworks also hide what the course is for. They are covered as "where to go
  next".
- **Self-contained notebooks that redefine earlier code.** The scripted expert alone needs IK, a planner and the
  tabletop environment; copying those into three notebooks invites drift. The `src(...)` helper keeps one copy.
- **Videos outside git** (LFS or release assets). Either adds a step and a quota between a clone and a working
  course on a laptop.
- **Short silent clips**, as in the RL course. The request is for narrated lessons that explain each Part fully.
