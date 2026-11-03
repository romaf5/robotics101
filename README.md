# Robotics 101: from a two-link arm to vision-language-action models

A self-study robotics course for someone who knows machine learning and is new to robotics. Every algorithm is
built from scratch in NumPy or PyTorch, run, plotted and quizzed, from rigid transforms up to today's learned
robot policies. Each Part opens with a narrated lesson video, then works through the idea in small code cells
with quizzes and coding exercises along the way. It is made for a laptop, an Apple Silicon MacBook or a Linux
machine, and needs no GPU: every notebook runs on the CPU, and what would take longer than a minute or two to train
ships as a checkpoint. After `pip install` a clone needs no network: the robot models, the checkpoints and the
videos are in the repository.

## The course

Five notebooks, 22 Parts. Every Part has its lesson video, at least two quizzes and at least one coding exercise:
84 quiz questions (twelve of them the final quiz of Part 22) and 41 exercises in all, and 85 minutes of video.

| Notebook | Part | Title | Video |
|---|---|---|---|
| `01_geometry.ipynb` | 1 | The robot loop | 3:44 |
| | 2 | Rotations and rigid transforms | 3:58 |
| | 3 | Forward kinematics | 3:45 |
| | 4 | Jacobians and inverse kinematics | 3:37 |
| `02_physics_and_control.ipynb` | 5 | Dynamics and simulation | 4:04 |
| | 6 | Feedback control | 3:32 |
| | 7 | Task-space and impedance control | 3:31 |
| | 8 | Optimal control: LQR and iLQR | 3:27 |
| | 9 | MPC and MPPI | 3:19 |
| `03_planning_and_estimation.ipynb` | 10 | Motion planning | 4:12 |
| | 11 | State estimation | 3:28 |
| | 12 | SLAM | 3:25 |
| | 13 | Perception | 3:33 |
| `04_learning_to_act.ipynb` | 14 | RL for robots | 4:00 |
| | 15 | Sim-to-real | 4:20 |
| | 16 | Imitation: behaviour cloning and DAgger | 3:57 |
| | 17 | Action chunking and ACT | 4:41 |
| | 18 | Diffusion and flow-matching policies | 4:12 |
| `05_the_frontier.ipynb` | 19 | Vision-language-action models | 3:29 |
| | 20 | World models | 4:12 |
| | 21 | Humanoids and whole-body control | 4:06 |
| | 22 | The map | 4:29 |

All five notebooks are complete and committed with their outputs, so you can read before you run. Five practice
notebooks, one beside each, add harder coding tasks for every Part ("How to study" below).

## Setup

You need Python 3.12 and git. Clone the repository with its latest version only, since its history holds every
earlier render of every video (a full clone's git data is about 660 MB, against 293 MB for the latest version):

```bash
git clone --depth 1 https://github.com/romaf5/robotics101.git && cd robotics101
```

Then, from inside its folder:

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m r101.doctor && jupyter lab
```

These lines are the same on a Mac and on Linux. They create a virtual environment in `.venv/`, install the packages
the course needs (NumPy, Matplotlib, PyTorch, MuJoCo, imageio with its own ffmpeg, JupyterLab and its Python
kernel), run the environment check, and open JupyterLab in your browser. Open `01_geometry.ipynb` there. Next time,
only `source .venv/bin/activate && jupyter lab` is needed.

This clone takes about 680 MB of disk: 293 MB of git data and 386 MB of files, 267 MB of them the videos. On Linux
`.venv/` adds about 6.2 GB, half of it NVIDIA's CUDA libraries, which PyTorch's Linux package brings with it (the
course does not need them); PyTorch's Mac package has none.

The notebooks never install anything themselves. If a notebook's import cell (its third cell) prints that it
cannot import a package, the notebook is running on a Python other than the course's `.venv`: in JupyterLab,
quit and start it again with `source .venv/bin/activate && jupyter lab`; in VS Code, choose the kernel with
"Select Kernel" (top right), then "Python Environments", then `.venv`. Restart the kernel and run the notebook
again; `python -m r101.doctor` in a terminal checks the environment.

On Debian and Ubuntu, `python3 -m venv` needs the `python3-venv` package (`sudo apt install python3-venv`).

On a Mac, `python3 --version` may print an older Python (the one that comes with Apple's command-line tools).
Install 3.12 from python.org or with `brew install python@3.12`, and start the first line with `python3.12 -m venv
.venv` instead; inside the activated environment `python` is then 3.12.

`python -m r101.doctor` prints the Python, PyTorch and MuJoCo versions and the device it chose, fits a small
network on that device, renders one MuJoCo frame and encodes a short video. It ends with `OK`, or names the
check that failed (with a one-line hint when a package cannot be imported or rendering fails) and exits with
status 1. Run it first whenever something looks wrong.

## How to study

* **Go in order**: notebook 1, then 2, 3, 4, 5. Each Part builds on the ones before it.
* **Watch the lesson first.** Each Part starts with a cell `lesson(N)`; run it and the video plays in the
  notebook. Then read and run the cells below it, top to bottom.
* **Quizzes**: a cell that starts with `register_quiz(...)` prints a question; replace the `?` in the
  `answer(...)` cell under it with your letter and run it. A right answer reveals the explanation.
* **Exercises**: you implement a function in the cell that raises `NotImplementedError`; the cell after it runs
  the tests and prints `PASS` or what went wrong. `solution('N.M')` (commented out in that cell) prints the
  reference solution. To build a whole notebook with every solution filled in, for example notebook 1:
  `python tools/notebook_builder/assemble.py 1 --solutions --out 01_geometry.solutions.ipynb`. Build it in the
  repository folder, beside `videos/`, so that its lesson cells find the videos; git ignores `*.solutions.ipynb`.
* **Practice notebooks**: after a main notebook, or while you work through it, its companion `0N_<name>_practice.ipynb`
  has coding tasks only, harder than the main exercises: five or six per Part, from ★ (warm-up) to ★★★ (hard), then two
  mini-projects whose steps (★★★★) combine the Parts. Each task has a kind: implement, debug (a broken function to fix),
  extend, derive and verify (a formula on paper, checked numerically), or measure. All five are complete.

  | Practice notebook | Parts | Tasks |
  |---|---|---|
  | `01_geometry_practice.ipynb` | 1 to 4 | 30: 24 for the Parts, 6 mini-project steps |
  | `02_physics_and_control_practice.ipynb` | 5 to 9 | 36: 30 for the Parts, 6 mini-project steps |
  | `03_planning_and_estimation_practice.ipynb` | 10 to 13 | 29: 24 for the Parts, 5 mini-project steps |
  | `04_learning_to_act_practice.ipynb` | 14 to 18 | 32: 28 for the Parts, 4 mini-project steps |
  | `05_the_frontier_practice.ipynb` | 19 to 22 | 26: 22 for the Parts, 4 mini-project steps |

  The mini-projects: a Panda built from its data sheet, and a planar arm that plans its reach around obstacles (practice
  1); a cart-pole swung up on a short rail with your own iLQR and flown in MuJoCo, and the Panda's reach planned round a
  ball with MPPI under a compute budget, then followed by the simulated robot under your own controller (practice 2); a
  robot lost among look-alike beacons that finds itself and drives to a goal, and a grasp chosen from a depth image
  (practice 3); a flow-matching chunk policy that goes round an obstacle on both sides where a regressor averages the
  two into a collision, and a balance policy found by random search that holds on a wide family of randomised cart-poles
  (practice 4); a pendulum swung up through a model learned from a few hundred real steps, and a pushed humanoid
  stepping to a stop on a robot that is not quite its model (practice 5).

  Every Part opens with a reminder of what its main section taught and runs on its own after the setup cells. As in
  the main notebooks, you fill in the cell that raises `NotImplementedError` and run the check cell under it; its
  tests are in plain sight and often name the mistake they caught. A later step of a mini-project first runs the
  tests of the steps it builds on, and names the earlier step if one of those does not pass.
* **Hints and solutions in the practice notebooks**: under each check cell, a commented line `# hint('P1.3')`.
  Uncomment it and run the cell for the first hint; run it again for the next one. There are two or three per
  task, from a nudge to nearly the recipe, and `hint('P1.3', 2)` shows hint 2 again. After the last hint,
  `solution('P1.3')` prints a reference solution with its key line explained. Hints and solutions are stored
  encoded, so none of them can be read by accident. To see every task solved,
  `python tools/notebook_builder/assemble.py 1 --practice --solutions` writes
  `01_geometry_practice.solutions.ipynb` (git ignores it) and leaves your working copy as it is.
* **A quick pass**: `R101_FAST=1 jupyter lab` shrinks every training loop so that a notebook runs through in a
  minute or two; numbers that come from training then no longer match the text. In notebook 2 it also shortens the
  simulated runs and the sample counts (the Panda's runs, the MPPI and random-shooting loops), so lines such as
  "error after 0.5 s" and the MPPI tables print other numbers than the text discusses, and some sentences no
  longer fit them.
* **Captions**: the CC button on the video (after running its cell), or `videos/partNN.srt`.

## How long the notebooks take

On 2 November 2026 the course was cloned afresh (`git clone --depth 1`), given a new virtual environment from
`requirements.txt` alone (before its versions were pinned: it installed PyTorch 2.15.0 and MuJoCo 3.17.0), cut off from
the network after `pip install`, and every notebook was executed top to bottom with `run_nb.py ... --device cpu`, as
`Kernel -> Restart & Run All` does, with 0 errors. These are its times, on the CPU of the machine that built the course
(an AMD Ryzen Threadripper 3970X, 32 cores shared with other work; 8 threads, `OMP_NUM_THREADS=8`; the load is the
1-minute load average during the run), beside those of the runs that produced the committed outputs, on the same machine
under more load. A laptop was not measured and may differ.

| Notebook | Fresh clone | Load | Committed run | Load | Slowest cells (fresh clone) |
|---|---|---|---|---|---|
| 1 Geometry | 42 s | 2.5 to 2.8 | 44 s | 11.8 | MuJoCo clips of Parts 3, 4: 6 s each |
| 2 Physics and control | 1 min 57 s | 2.8 to 5.6 | 2 min 1 s | 12.9 to 16.8 | Panda runs of Parts 6, 7: 9 to 15 s |
| 3 Planning and estimation | 47 s | 2.9 to 3.4 | 52 s | 13.5 to 14.2 | none over 5 s |
| 4 Learning to act | 6 min 14 s | 2.9 to 4.3 | 6 min 54 s | 10.6 to 17.9 | Part 15's live cart-pole: 58 s |
| 5 The frontier | 5 min 36 s | 2.6 to 7.0 | 5 min 44 s | 8.9 to 13.4 | Part 22's long pole: 69 s |

| Practice notebook | As committed | Load | Solutions variant | Load |
|---|---|---|---|---|
| 1 Geometry | 6 s | 5.7 | 10 s, all 30 tasks PASS | 6.0 |
| 2 Physics and control | 6 s | 5.2 | 44 s, all 36 tasks PASS | 5.8 to 6.1 |
| 3 Planning and estimation | 5 s | 5.4 | 29 s, all 29 tasks PASS | 5.6 |
| 4 Learning to act (not in the fresh clone: run on 3 November) | 18 s | 1.5 | 156 s, all 32 tasks PASS | 1.5 to 2.2 |
| 5 The frontier (not in the fresh clone: run on 3 November) | 5 s | 2.3 | 28 s, all 26 tasks PASS | 2.1 to 3.3 |

A practice notebook as committed runs every check cell against your empty starters, so each task reports "not
implemented yet"; its solutions variant (`assemble.py N --practice --solutions`) solves and checks every task.
Inside the main notebooks, every cell that takes more than a few seconds says beforehand how long it took on the
build machine, as a comment or a printed line ("about 60 to 75 s on the build machine's CPU, under load (a laptop
may differ)").

## On a MacBook

* Run `python -m r101.doctor` first.
* Nothing in notebooks 1 to 4 needs a GPU. Notebooks 1 to 3 use NumPy and MuJoCo, which run on the CPU. Notebook 4's
  networks and batched simulations are small enough that most of its cells run on the CPU whichever device PyTorch
  picks (Part 14 measures, on your machine, where a GPU starts to pay); only Part 16's cloning networks train on
  the chosen device.
* Notebook 5 needs no GPU either: every cell runs its networks on the CPU whichever device PyTorch picks, and only
  retraining Part 20's latent model (`TRAIN = True`) uses the chosen device. Part 19's two TinyVLA models and Part
  20's latent model were trained on a GPU (see "Training" below); Part 19 prints its models' success rates on that
  GPU and on a CPU side by side.
* PyTorch code picks Apple's GPU (`mps`) automatically when it is there. To choose, start Jupyter with
  `R101_DEVICE=mps jupyter lab` or `R101_DEVICE=cpu jupyter lab`. The setup cell of every notebook prints the
  device it uses. The committed outputs were made on the CPU; on `mps`, Part 16's cloning networks train on Apple's
  GPU and may print slightly different numbers, while `R101_DEVICE=cpu` runs everything on the CPU, as there.
* MuJoCo renders through macOS's own OpenGL. There is no environment variable to set; if you have set
  `MUJOCO_GL` yourself, unset it. On a Mac that offers no hardware-accelerated OpenGL (a virtual machine, some
  remote sessions) the course falls back by itself to Apple's software renderer, which draws the same pictures more
  slowly, and the doctor's "render" line says so; on a MacBook's own screen you should not see that note.
* Apart from Python itself, nothing comes from Homebrew: the video encoder (ffmpeg) is inside the
  `imageio-ffmpeg` package.
* The macOS check, `.github/workflows/mac-smoke.yml`, runs on GitHub's Apple Silicon runner and only when you start it
  by hand: from the repository's Actions tab ("Run workflow"), or with `gh workflow run mac-smoke.yml` (add `-f
  long=true` for the long job). Its quick job (limit 30 minutes, always run) is the doctor, a line that prints whether
  PyTorch sees MPS, and the quick test command of "Tests" below; its long job (limit 90 minutes, only when the input
  `long` is true, false by default) executes every main and practice notebook top to bottom in fast mode (`R101_FAST=1`)
  on the CPU, and notebooks 4 and 5 once more on the Apple GPU (`mps`) when PyTorch sees it. It does not run on every
  push because macOS minutes count tenfold on a private repository.
* What it showed on 3 November 2026 (macOS 15 on Apple silicon, the pinned PyTorch 2.14.1 and MuJoCo 3.15.0): the long
  job executed every main notebook and the practice notebooks of 1 to 3 (those of 4 and 5 came later and have not run on
  a Mac) top to bottom in fast mode on the CPU with 0 errors (notebook 1 in 51 s, 2 in 35 s, 3 in 20 s, 4 in 50 s, 5 in
  65 s; the practice notebooks of 1 to 3 in 13, 3 and 3 s), and notebooks 4 and 5 again on the Apple GPU (`mps`), with 0
  errors, in 57 and 60 s; the whole job took seven and a half minutes. The quick job's doctor chose `mps` and its
  training step converged there, and the quick tests passed (987 passed, 5 skipped, in 4 minutes 22 seconds), after one
  test was corrected: a walker reference re-recorded by simulation differs in its last bits on Apple silicon, so the
  test now asks only that the policy and its reference belong together there. GitHub's Mac is a virtual machine without
  accelerated OpenGL, so MuJoCo rendered there through the software fallback. What it did not show: a run in normal mode
  (fast mode shortens the live training cells), and a MacBook's own speed. `python -m r101.doctor` on your own MacBook
  remains the check of your machine.

## Devices

`r101.core.pick_device()` returns `cuda` if an NVIDIA GPU is available, else `mps` on an Apple Silicon Mac, else
`cpu`. The environment variable `R101_DEVICE` (`cuda`, `mps` or `cpu`) overrides the choice; asking for a device
that is not there is an error that says so. The first code cell of every notebook sets
`PYTORCH_ENABLE_MPS_FALLBACK=1` before PyTorch is imported (`r101.core` and the doctor do the same), so an
operation that MPS lacks runs on the CPU instead of failing: the result is the same, it is only slower. Tensors
on a device are float32 (MPS has no float64); the classical Parts do their linear algebra in NumPy in float64.
Physics always runs on the CPU in MuJoCo.

MuJoCo rendering on Linux without a display uses EGL: `r101.viz` sets `MUJOCO_GL=egl` before MuJoCo is imported,
unless you have set `MUJOCO_GL` yourself (your value wins; `osmesa` is a software fallback if its library is
installed). On macOS nothing is set.

## Training: `TRAIN`, checkpoints and `R101_FAST`

Training that takes a minute or two runs live in the notebook. Longer training, which notebooks 4 and 5 need, is
done ahead of time with the same code by a training registry in `tools/train/`, and ships in `checkpoints/`.
Notebook 4's 26 files (16.5 MB in all: the cart-pole, walker, reaching and pick-and-place policies, two
demonstration sets, and the measurements its Parts print) are written by `tools/train/nb4.py`; notebook 5's five
files (19.2 MB: Part 19's two TinyVLA models, Part 20's latent world model, and Part 21's tracking walker with its
reference motion) by `tools/train/nb5.py`. No other script writes there. `tools/train/README.md` lists every entry
with its metric, threshold, seeds and run time. A missing file's error names the command that rebuilds it.
Notebooks 4 and 5 have the cell that chooses, `TRAIN = ...` near their top: `False`, the default, loads the
checkpoints, and `True` retrains instead (each retraining cell says what it retrains). Starting Jupyter with
`R101_TRAIN=1` makes it `True`.

How long retraining takes was measured only on the machine that built the files, an AMD Ryzen Threadripper 3970X
shared with other work (2 threads for most entries of notebook 4, 1 for the walkers), and its load decided the
times: rebuilding a file there took up to about twice as long as the build before it. The files store those wall
times and the retraining cells quote them before they start; read them as rough sizes, not as what your machine
will take. On that machine, under load, training one of notebook 4's shipped policies took from seconds (cloning
on the reaching task) to minutes (the cart-pole policies up to 5, the diffusion and flow policies up to 4, DAgger
11), and 12 to 22 minutes for each walker and 18 for ACT on pick-and-place. The two entries that only measure,
`pick_bc_curve` (success against the number of demonstrations) and `pick_size_control`, train 20 and 16 networks
and took over half an hour each with their evaluations. Notebook 4 with `TRAIN = True` has been run end to end only
in fast mode (`R101_TRAIN=1 R101_FAST=1`), which checks that every retraining path runs.

Notebook 5's files were built on the same machine, and their times are wall times too. The tracking walker took 26
minutes on one CPU thread (5 million PPO steps). The other three were trained on that machine's GPU, an NVIDIA
GeForce RTX 3090 shared with other jobs: 21 and 15 minutes for TinyVLA's flow and token heads (24,000 gradient steps
each, on about 168,000 camera frames rendered from 2,400 demonstrations; the rendering is not included), and 6
minutes for the latent world model (3,000 gradient steps). TinyVLA is not retrained inside the notebook, whose cell
prints the `nb5.py` command instead: on that machine's CPU, with 8 threads and under load, a gradient step took
about 1.7 s for the flow head and 2.3 s for the token head, about 11 and 15 hours for a model. With `TRAIN = True`
notebook 5 retrains the latent model (on the chosen device) and the tracking walker, and recomputes the five-seed
tables of Parts 20 and 22. It has been run end to end only in fast mode, which checks the two retraining paths but
skips the two tables.

`R101_FAST=1`, independently, shrinks every training loop and rollout to a few steps. It is meant for checking
that every cell runs (the tests use it), not for learning from the results.

## Videos and captions

Each Part's lesson is `videos/partNN.mp4` (1080p, H.264 and AAC, 3:19 to 4:41 long, each under 15 MB; 85 minutes
and 267 MB for the 22), with its captions beside it as `partNN.srt` and `partNN.vtt` and also inside the mp4 as a
soft subtitle track. The table in "The course" gives each video's length.

The `lesson(N)` cell embeds the video by its relative path, `videos/partNN.mp4`, with the `.vtt` file as its
caption track. It plays inline in JupyterLab started from the repository folder, after you run the cell.
GitHub's notebook preview does not play it, and other notebook front ends may not load a local video; in those
cases open `videos/partNN.mp4` in any video player (QuickTime and VLC show the built-in captions).

## Regenerating notebooks, videos and checkpoints

The notebooks are generated from one Python file per Part in `tools/notebook_builder/nbN/` (see
`tools/notebook_builder/README.md`). The section files contain the quiz answers and the exercise solutions in
plain text, so do not read them before you have done the quizzes.

```bash
python tools/notebook_builder/assemble.py 1                                 # 01_geometry.ipynb, without outputs
python tools/notebook_builder/assemble.py 1 --out 01_geometry.fresh.ipynb   # the same, another name (git ignores it)
python tools/notebook_builder/assemble.py 1 --solutions --out 01_geometry.solutions.ipynb   # the solutions filled in
python tools/notebook_builder/run_nb.py 01_geometry.ipynb 01_geometry.ipynb # execute it and keep the outputs
python tools/notebook_builder/run_nb.py 01_geometry.ipynb 01_geometry.ipynb --fast --device cpu   # quick, on the CPU
```

**`assemble.py 1` replaces `01_geometry.ipynb`**, which is also your working copy: your answers and your own
cells in it are lost; `assemble.py 2` to `assemble.py 5` replace `02_physics_and_control.ipynb`,
`03_planning_and_estimation.ipynb`, `04_learning_to_act.ipynb` and `05_the_frontier.ipynb` in the same way. To keep
a build apart from your copy, give `--out` another name, still in the repository folder so that the relative video
paths of the lesson cells work. `run_nb.py` prints the number of cells that raised an error and exits with status 1
if there were any.

The practice notebooks are generated the same way, from one file per Part (and one for the mini-projects) in
`tools/notebook_builder/practice/nbN/`. Those files hold the hints and the solutions in plain text: do not read
them before you have tried the tasks.

```bash
python tools/notebook_builder/assemble.py 1 --practice               # 01_geometry_practice.ipynb, without outputs
python tools/notebook_builder/assemble.py 1 --practice --solutions   # every task solved, in its .solutions.ipynb
python tools/notebook_builder/run_nb.py 01_geometry_practice.ipynb 01_geometry_practice.ipynb   # execute, keep outputs
```

**`assemble.py 1 --practice` replaces `01_geometry_practice.ipynb`**, your working copy of the tasks, as
`assemble.py 1` replaces `01_geometry.ipynb`; give `--out` another name to keep your solutions. With
`--solutions` and no `--out` it writes `01_geometry_practice.solutions.ipynb` instead, which git ignores, and
leaves your working copy alone.

The checkpoints are rebuilt by the two training registries, which `tools/train/README.md` describes entry by entry:

```bash
python tools/train/nb4.py                   # list notebook 4's entries
python tools/train/nb4.py cartpole_dr       # rebuild one file into checkpoints/ (refused if it misses a threshold)
python tools/train/nb4.py cartpole_dr --out /tmp/try --seed 3   # another seed, somewhere else
python tools/train/nb5.py walker_track      # notebook 5's tracking walker and its reference motion
```

The videos are Manim scenes in `tools/manim_scenes/` with a local text-to-speech voice. Rendering them needs the
development packages (`pip install -r requirements-dev.txt`), LaTeX and a few system libraries; it has been set
up on Linux only. `tools/manim_scenes/README.md` lists what to install and the commands; the final render of
Part 3, for example, is `python tools/manim_scenes/render.py --final 3`.

### Tests

The test runner, pytest, is listed in `requirements-dev.txt`, but that file also installs the video tools
(Manim, the Kokoro voice, faster-whisper and PyAV), which only the video tests and rendering need. To run the
tests, `pip install pytest` is enough (the times are from the fresh clone of 2 November 2026, on the build
machine's CPU under load, with 4 threads for the quick run and 8 for the long tests):

```bash
pip install pytest
python -m pytest -q tests -m "not slow and not video"   # the quick run, about 8 minutes
python -m pytest -q tests -m "slow and not video"       # only the long tests, about 40 minutes
```

The long tests execute every notebook in both variants in fast mode on the CPU and check that every exercise
passes when the solutions are filled in, and re-run every code cell of notebooks 1 to 5 alone after Run All and
check that it prints and draws what it did the first time (`tests/test_notebooks.py`); they run every practice
notebook too, whose solutions variant must pass every task and whose learner variant must report every task not
implemented. The other long tests train or run the library code of later Parts (behaviour cloning, ACT, diffusion,
PPO, the tracking walker, TinyVLA, the world models, the pick-and-place expert) and rebuild the policies that
notebook 4 trains live, checking their thresholds. The tests marked `video` check the video pipeline and need
`pip install -r requirements-dev.txt`; `python -m pytest -q tests`, with no `-m`, runs every test, those included.

## The voice

The narration uses the Kokoro voice `af_heart`. Samples of about fifteen seconds of three voices are in
`docs/voice_samples/` (`af_heart.mp3`, `am_michael.mp3`, `bm_george.mp3`). To switch, set `VOICE` in
`tools/manim_scenes/voice.py` to another Kokoro voice and render the videos again.

## Licences of the vendored models

Two of the robot models in `assets/` are copied unmodified from Google DeepMind's MuJoCo Menagerie; each of their
folders has a `SOURCE.md` that names the upstream commit and a `LICENSE` file that holds the licence.

* `assets/franka_emika_panda/`: the Franka Emika Panda, Apache License 2.0.
* `assets/unitree_g1/`: the Unitree G1 humanoid, BSD 3-Clause licence (Unitree Robotics).

The third, `assets/walker2d.xml` (the planar walker of Parts 14 and 15), is not vendored: it was written for this
course.

## Known limits

* **One machine measured the times.** Every run time in this README and in the notebooks, apart from the macOS
  job's, comes from the computer that built the course (an AMD Ryzen Threadripper 3970X shared with other work), on
  its CPU unless a GPU is named. No laptop was measured; a laptop may differ.
* **The Mac is checked in fast mode.** On GitHub's Apple-silicon runner every main notebook and practice notebooks 1 to
  3 ran top to bottom in fast mode with 0 errors, on the CPU and, for notebooks 4 and 5, on the Apple GPU; the quick
  tests passed ("On a MacBook"). No notebook has been run on a Mac in normal mode, and no MacBook was timed.
* **Every notebook run reported here used the CPU** (`--device cpu`). With an NVIDIA GPU, PyTorch picks `cuda`
  for the few cells that use the chosen device (Part 16's cloning networks, and Part 20's latent model when it is
  retrained); the rest runs on the CPU there too.
* **Package versions are pinned** in `requirements.txt` to those that produced the committed outputs (PyTorch 2.14.1,
  MuJoCo 3.15.0, NumPy 2.5.4, Matplotlib 3.11.2, imageio 2.38.1, imageio-ffmpeg 0.6.0); wheels exist for Apple Silicon
  and Linux on Python 3.12. Newer releases work too: the fresh clone of 2 November 2026, made before the pins, installed
  PyTorch 2.15.0 and MuJoCo 3.17.0, and its outputs matched the committed ones but for the measured times and Part 16,
  where a few pick-and-place episodes ended a millimetre or two elsewhere under the newer MuJoCo (the networks' outputs
  were the same bit for bit), which changed one printed distance (4.3 cm for 4.4), two counts by one, and three figures
  and a clip slightly; the text quotes none of them. The doctor prints the versions you have.
* **Notebook 5 builds the frontier small, and its numbers say where that falls short.**
  * Part 19: TinyVLA, trained from scratch on 2,400 demonstrations of four sentences, solves those four tasks from
    camera images and words: the flow head in all 80 evaluation episodes, the token head at a rate of 0.900 on the
    GPU it was evaluated on and 0.912 on a CPU, and between 0.825 and 0.912 over three sets of 80 layouts. It fails
    the two sentences it never saw (success 0.150 for the flow head, 0.125 for the token head), as does a
    state-based policy that must tie the colour words to the cubes itself (0.000). One training run of the flow
    head, with the images shifted by up to four pixels instead of one, never learned to use the image; one run per
    setting cannot tell a better setting from a luckier run. Retraining TinyVLA takes a GPU in practice ("Training"
    above).
  * Part 20: learning a model while acting held the cart-pole up after 400 to 800 real steps, about three orders of
    magnitude fewer than PPO's in Part 14, but on an easier version of the task (no rail; in three of five runs the
    cart went past where PPO's rail would have ended the episode), and for tens of milliseconds of computation per
    decision against a fraction of a millisecond for PPO's network. The latent model learned from pixels imagines
    blurred frames and stays close to the right angle, on average, for about a second.
  * Part 21: the Unitree G1 only stands. On joint PD it survives a forward push of about 5 N·s, against the 15 that
    the capture point allows; walking is planned on the linear inverted pendulum, not run on the G1; the learned
    motion tracking runs on Part 14's planar walker, and follows its reference only at the tempo it was trained on.
* **Practice notebooks 4 and 5** are not in this version.
* **The videos** have a synthetic voice (Kokoro) and were rendered on Linux, the only system their tools were set up
  on.

## Layout

```
01_geometry.ipynb                  notebook 1, executed
02_physics_and_control.ipynb       notebook 2, executed
03_planning_and_estimation.ipynb   notebook 3, executed
04_learning_to_act.ipynb           notebook 4, executed (TRAIN = False: it loads checkpoints/)
05_the_frontier.ipynb              notebook 5, executed (TRAIN = False: it loads checkpoints/)
01_geometry_practice.ipynb         coding tasks for Parts 1 to 4, with hints
02_physics_and_control_practice.ipynb
                                   coding tasks for Parts 5 to 9, with hints
03_planning_and_estimation_practice.ipynb
                                   coding tasks for Parts 10 to 13, with hints
04_learning_to_act_practice.ipynb  coding tasks for Parts 14 to 18, with hints
05_the_frontier_practice.ipynb     coding tasks for Parts 19 to 22, with hints
r101/                              the package the notebooks import (python -m r101.doctor checks the setup)
assets/                            robot models (MJCF): two from MuJoCo Menagerie, the course's walker
checkpoints/                       small pre-trained weights and demonstration sets, with their measurements
videos/                            partNN.mp4 with .srt and .vtt captions
tools/notebook_builder/            a section file per Part (practice/: the practice notebooks'), assemble.py, run_nb.py
tools/manim_scenes/                the video scenes, the voice and the render tools
tools/train/                       the training registries that write checkpoints/ (nb4.py, nb5.py), their scripts
tests/                             pytest suite
docs/                              voice samples, the authoring guide, the design and plans
.github/workflows/mac-smoke.yml    the macOS check, started by hand
```
