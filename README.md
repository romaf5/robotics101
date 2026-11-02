# Robotics 101: from a two-link arm to vision-language-action models

A self-study robotics course for someone who knows machine learning and is new to robotics. Every algorithm is
built from scratch in NumPy or PyTorch, run, plotted and quizzed, from rigid transforms up to today's learned
robot policies. Each Part opens with a narrated lesson video, then works through the idea in small code cells
with quizzes and coding exercises along the way. Everything runs on a laptop: an Apple Silicon MacBook, or Linux
with or without an NVIDIA GPU. After `pip install` a clone needs no network: the robot models and videos are in
the repository.

## What is finished

**All five notebooks (Parts 1 to 22) are complete**: `01_geometry.ipynb`, `02_physics_and_control.ipynb`,
`03_planning_and_estimation.ipynb`, `04_learning_to_act.ipynb` and `05_the_frontier.ipynb` are committed with their
outputs, and every Part has its narrated video.

| Notebook | Part | Topic | State |
|---|---|---|---|
| `01_geometry.ipynb` | 1 | The robot loop and the map of the stack | complete |
| | 2 | Rotations and rigid transforms | complete |
| | 3 | Forward kinematics | complete |
| | 4 | Jacobians and inverse kinematics | complete |
| `02_physics_and_control.ipynb` | 5 | Dynamics and simulation | complete |
| | 6 | Feedback control: PID, gravity compensation, computed torque | complete |
| | 7 | Task-space and impedance control | complete |
| | 8 | Optimal control: LQR and iLQR | complete |
| | 9 | MPC and MPPI | complete |
| `03_planning_and_estimation.ipynb` | 10 | Motion planning: A*, PRM, RRT, RRT* | complete |
| | 11 | State estimation: Bayes, Kalman, EKF, particle filters | complete |
| | 12 | SLAM | complete |
| | 13 | Perception: cameras, depth, point clouds | complete |
| `04_learning_to_act.ipynb` | 14 | RL for robots | complete |
| | 15 | Sim-to-real | complete |
| | 16 | Imitation learning: behaviour cloning and DAgger | complete |
| | 17 | Action chunking and ACT | complete |
| | 18 | Diffusion and flow-matching policies | complete |
| `05_the_frontier.ipynb` | 19 | Vision-language-action models | complete |
| | 20 | World models | complete |
| | 21 | Humanoids and whole-body control | complete |
| | 22 | The map: comparison, decision guide, reading list, final quiz | complete |

## Setup

You need Python 3.12 and git. Clone the repository with its latest version only, since its history holds every
earlier render of every video (hundreds of megabytes you do not need):

```bash
git clone --depth 1 https://github.com/romaf5/robotics101.git && cd robotics101
```

Then, from inside its folder:

```bash
python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt && python -m r101.doctor && jupyter lab
```

This is the same on a Mac and on Linux. It creates a virtual environment in `.venv/`, installs the packages the
course needs (NumPy, Matplotlib, PyTorch, MuJoCo, imageio with its own ffmpeg, JupyterLab and its Python kernel),
runs the environment check, and opens JupyterLab in your browser. Open `01_geometry.ipynb` there. Next time,
only `source .venv/bin/activate && jupyter lab` is needed.

The notebooks never install anything themselves. If a notebook's import cell (its third cell) prints that it
cannot import a package, the notebook is running on a Python other than the course's `.venv`: in JupyterLab,
quit and start it again with `source .venv/bin/activate && jupyter lab`; in VS Code, choose the kernel with
"Select Kernel" (top right), then "Python Environments", then `.venv`. Restart the kernel and run the notebook
again; `python -m r101.doctor` in a terminal checks the environment.

On Debian and Ubuntu, `python3 -m venv` needs the `python3-venv` package (`sudo apt install python3-venv`).

On a Mac, `python3 --version` may print an older Python (the one that comes with Apple's command-line tools).
Install 3.12 from python.org or with `brew install python@3.12`, and start the line with `python3.12 -m venv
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
* **Practice notebooks**: after a main notebook (or while you work through it), its companion
  `0N_<name>_practice.ipynb` has coding tasks only, five or six per Part and harder than the main exercises, plus
  two mini-projects that combine the Parts. So far there are three: `01_geometry_practice.ipynb` for Parts 1 to 4,
  `02_physics_and_control_practice.ipynb` for Parts 5 to 9 (its mini-projects swing a cart-pole up on a short rail
  with your own iLQR and fly the plan in MuJoCo, and plan the Panda's reach round a ball with MPPI under a compute
  budget before the simulated robot follows the plan under your own controller), and
  `03_planning_and_estimation_practice.ipynb` for Parts 10 to 13. Those of notebooks 4 and 5 follow.
  Each task is marked ★ (warm-up) to ★★★ (hard), or ★★★★ for a step of a mini-project, and has a kind: implement,
  debug (a broken function to fix), extend, derive and verify (a formula on paper, checked numerically), or
  measure. Every Part opens with a reminder of what its main section taught and runs on its own after the setup
  cells. As in the main notebooks, you fill in the cell that raises `NotImplementedError` and run the check cell
  under it; its tests are in plain sight and often name the mistake they caught. A later step of a mini-project
  first runs the tests of the steps it builds on, and names the earlier step if one of those does not pass.
* **Hints and solutions in the practice notebooks**: under each check cell, a commented line `# hint('P1.3')`.
  Uncomment it and run the cell for the first hint; run it again for the next one. There are two or three per
  task, from a nudge to nearly the recipe, and `hint('P1.3', 2)` shows hint 2 again. After the last hint,
  `solution('P1.3')` prints a reference solution with its key line explained. Hints and solutions are stored
  encoded, so none of them can be read by accident. To see every task solved,
  `python tools/notebook_builder/assemble.py 1 --practice --solutions` writes
  `01_geometry_practice.solutions.ipynb` (git ignores it) and leaves your working copy as it is.
* **A quick pass**: `R101_FAST=1 jupyter lab` shrinks every training loop so a notebook runs through in a few
  minutes; numbers that come from training then no longer match the text. In notebook 2 it also shortens the
  simulated runs and the sample counts (the Panda's runs, the MPPI and random-shooting loops), so lines such as
  "error after 0.5 s" and the MPPI tables print other numbers than the text discusses, and some sentences no
  longer fit them.
* **Captions**: the CC button on the video (after running its cell), or `videos/partNN.srt`.

The committed `01_geometry.ipynb` already shows every output, figure and clip, so you can read before you run. Running
it top to bottom took 47 seconds on 4 CPU threads of a desktop computer; the slowest cells are the ones that render
short video clips. `01_geometry_practice.ipynb` takes 5 seconds as committed (every task reports "not implemented yet"),
and its solutions variant, with all 30 tasks solved and checked, about 10 seconds.
`02_physics_and_control_practice.ipynb` takes 6 seconds as committed, and its solutions variant, with all 36 tasks
solved and checked, about 40 seconds. `03_planning_and_estimation_practice.ipynb` takes 5 seconds as committed, and its
solutions variant, with all 29 tasks solved and checked, about 30 seconds, nearly half of it in the last step of the
first mini-project, whose tests drive the robot to its goal six times. Notebook 2 took 158 seconds on the same computer,
while it was busy with other work; about half of that time goes to rendering its clips, and the four slowest cells are
the Panda's clips, drawn by MuJoCo's software renderer. Notebook 4 took 6 minutes 51 seconds on the CPU of the same
computer (8 threads, at a load average of 6 to 9 from other work; 6 minutes 18 seconds at a load of 4 to 6 when it was
first committed); its slowest cells train policies live, the longest Part 15's randomised cart-pole (61 and 68 seconds
in those two runs). In fast mode (`R101_FAST=1`) it took 70 seconds. A laptop was not measured.

Notebook 5 took 5 minutes 53 seconds on the CPU of the same computer (8 threads, at a load average of 8 to 11 from
other work; 5 minutes 54 and 5 minutes 57 seconds in two earlier rebuilds of 2026-11-02 at loads 6 to 13): Part 19
about a minute and a half, Part 20 the same, Part 21 about 35 seconds and Part 22 a little over two minutes. Its
slowest cells run learning and planning live: Part 22's model-based learner on the longer pole (about 75 seconds)
and Part 19's eight closed-loop episodes of the two TinyVLA heads (about 35 seconds). In fast mode it took 90
seconds. A laptop was not measured.

## On a MacBook

* Run `python -m r101.doctor` first.
* Nothing in notebooks 1 to 4 needs a GPU. Notebooks 1 to 3 use NumPy and MuJoCo, which run on the CPU. Notebook 4's
  networks and batched simulations are small enough that most of its cells run on the CPU whichever device PyTorch
  picks (Part 14 measures, on your machine, where a GPU starts to pay); only Part 16's cloning networks train on
  the chosen device. Notebook 4 has not been run on a Mac yet.
* Notebook 5 needs no GPU either: every cell runs its networks on the CPU whichever device PyTorch picks, and only
  retraining Part 20's latent model (`TRAIN = True`) uses the chosen device. Two of its shipped models were trained
  on a GPU (see "Training" below); Part 19 prints its models' success rates on that GPU and on a CPU side by side.
  Notebook 5 has not been run on a Mac yet.
* PyTorch code picks Apple's GPU (`mps`) automatically when it is there. To choose, start Jupyter with
  `R101_DEVICE=mps jupyter lab` or `R101_DEVICE=cpu jupyter lab`. The setup cell of every notebook prints the
  device it uses.
* MuJoCo renders through macOS's own OpenGL. There is no environment variable to set; if you have set
  `MUJOCO_GL` yourself, unset it. On a Mac that offers no hardware-accelerated OpenGL (a virtual machine, some
  remote sessions) the course falls back by itself to Apple's software renderer, which draws the same pictures more
  slowly, and the doctor's "render" line says so; on a MacBook's own screen you should not see that note.
* Apart from Python itself, nothing comes from Homebrew: the video encoder (ffmpeg) is inside the
  `imageio-ffmpeg` package.
* The macOS check, `.github/workflows/mac-smoke.yml`, runs on GitHub's Apple Silicon runner and only when you start
  it by hand: from the repository's Actions tab ("Run workflow"), or with `gh workflow run mac-smoke.yml`
  (add `-f long=true` for the long job). Its quick job (limit 30 minutes, always run) is the doctor, a line that
  prints whether PyTorch sees MPS, and the quick test command of "Tests" below; its long job (limit 60 minutes,
  only when the input `long` is true, false by default) is the long tests command, which executes every notebook.
  It does not run on every push because macOS minutes count tenfold on a private repository.
* What the quick job showed when it was last run (12 October 2026, macOS 15 on Apple silicon, PyTorch 2.14.1,
  MuJoCo 3.15.0): PyTorch saw MPS, the doctor chose the `mps` device and its training step converged there, and
  the quick tests passed (649 passed, 7 skipped, in 3 minutes 28 seconds; the whole job took four and a half
  minutes). GitHub's Mac is a virtual machine without accelerated OpenGL, so MuJoCo rendered there through the
  software fallback. What it did not show: the tests run their PyTorch code on the CPU, so the only thing that ran
  on the Apple GPU was the doctor's small network; and the long job, which executes every notebook, has not been
  run on a Mac yet. `python -m r101.doctor` on your own MacBook remains the check of your machine.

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

## Training: `TRAIN` and `R101_FAST`

Training that takes a minute or two runs live in the notebook. Longer training, which notebooks 4 and 5 need, is
done ahead of time with the same code by a training registry in `tools/train/`, and ships in `checkpoints/`.
Notebook 4's 26 files (16.5 MB in all: the cart-pole, walker, reaching and pick-and-place policies, two
demonstration sets, and the measurements its Parts print) are written by `tools/train/nb4.py`; notebook 5's five
files (19.2 MB: Part 19's two TinyVLA models, Part 20's latent world model, and Part 21's tracking walker with its
reference motion) by `tools/train/nb5.py`. No other script writes there. `tools/train/README.md` lists every entry
with its metric, threshold, seeds and run time. A missing file's error names the command that rebuilds it. Notebooks
4 and 5 have the cell that chooses, `TRAIN = ...` near their top: `False`, the default, loads the checkpoints, and `True`
retrains instead (each retraining cell says what it retrains). Starting Jupyter with `R101_TRAIN=1` makes it
`True`.

How long retraining takes was measured only on the machine that built the files, an AMD Ryzen Threadripper 3970X
shared with other work (2 threads for most entries, 1 for the walkers), and its load decided the times: rebuilding
a file there took up to about twice as long as the build before it. The files store those wall times and the
retraining cells quote them before they start; read them as rough sizes, not as what your machine will take. On
that machine, under load, training one of notebook 4's shipped policies took from seconds (cloning on the reaching
task) to minutes (the cart-pole policies up to 5, the diffusion and flow policies up to 4, DAgger 11), and 12 to 22
minutes for each walker and 18 for ACT on pick-and-place. The two entries that only measure, `pick_bc_curve`
(success against the number of demonstrations) and `pick_size_control`, train 20 and 16 networks and took over
half an hour each with their evaluations. A laptop was not measured. Notebook 4 with `TRAIN = True` has been run
end to end only in fast mode (`R101_TRAIN=1 R101_FAST=1`), which checks that every retraining path runs.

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

Each Part's lesson is `videos/partNN.mp4` (1080p, H.264 and AAC, 3 to 5 minutes, under 15 MB), with its
captions beside it as `partNN.srt` and `partNN.vtt` and also inside the mp4 as a soft subtitle track. Parts 1 to
4 are about 15 minutes in all.

The `lesson(N)` cell embeds the video by its relative path, `videos/partNN.mp4`, with the `.vtt` file as its
caption track. It plays inline in JupyterLab started from the repository folder, after you run the cell.
GitHub's notebook preview does not play it, and other notebook front ends may not load a local video; in those
cases open `videos/partNN.mp4` in any video player (QuickTime and VLC show the built-in captions).

## Regenerating notebooks and videos

The notebooks are generated from one Python file per Part in `tools/notebook_builder/nbN/` (see
`tools/notebook_builder/README.md`). The section files contain the quiz answers and the exercise solutions in
plain text, so do not read them before you have done the quizzes.

```bash
python tools/notebook_builder/assemble.py 1                                     # 01_geometry.ipynb, without outputs
python tools/notebook_builder/assemble.py 1 --out 01_geometry.fresh.ipynb       # the same, under another name (git ignores *.fresh.ipynb)
python tools/notebook_builder/assemble.py 1 --solutions --out 01_geometry.solutions.ipynb   # with the solutions filled in
python tools/notebook_builder/run_nb.py 01_geometry.ipynb 01_geometry.ipynb     # execute it and keep the outputs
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
python tools/notebook_builder/assemble.py 1 --practice                          # 01_geometry_practice.ipynb, without outputs
python tools/notebook_builder/assemble.py 1 --practice --solutions               # every task solved: 01_geometry_practice.solutions.ipynb
python tools/notebook_builder/run_nb.py 01_geometry_practice.ipynb 01_geometry_practice.ipynb   # execute it and keep the outputs
```

**`assemble.py 1 --practice` replaces `01_geometry_practice.ipynb`**, your working copy of the tasks, as
`assemble.py 1` replaces `01_geometry.ipynb`; give `--out` another name to keep your solutions. With
`--solutions` and no `--out` it writes `01_geometry_practice.solutions.ipynb` instead, which git ignores, and
leaves your working copy alone.

The videos are Manim scenes in `tools/manim_scenes/` with a local text-to-speech voice. Rendering them needs the
development packages (`pip install -r requirements-dev.txt`), LaTeX and a few system libraries; it has been set
up on Linux only. `tools/manim_scenes/README.md` lists what to install and the commands; the final render of
Part 3, for example, is `python tools/manim_scenes/render.py --final 3`.

### Tests

The test runner, pytest, is listed in `requirements-dev.txt`, but that file also installs the video tools
(Manim, the Kokoro voice, faster-whisper and PyAV), which only the video tests and rendering need. To run the
tests, `pip install pytest` is enough (the times are for 4 CPU threads of a desktop computer):

```bash
pip install pytest
python -m pytest -q tests -m "not slow and not video"   # the quick run, about 4 minutes
python -m pytest -q tests -m "slow and not video"       # only the long tests, about 20 minutes
```

The long tests execute every notebook in both variants in fast mode on the CPU and check that every exercise
passes when the solutions are filled in, and re-run every code cell of notebooks 1 to 5 alone after Run All and
check that it prints and draws what it did the first time (`tests/test_notebooks.py`); they run every practice
notebook too, whose solutions variant must pass every task and whose learner variant must report every task not
implemented. The other long tests train or run the library code of later Parts (behaviour cloning, PPO, the world
models, the pick-and-place expert). The tests marked `video` check the video pipeline and need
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

## Layout

```
01_geometry.ipynb                  notebook 1, executed
02_physics_and_control.ipynb       notebook 2, executed
03_planning_and_estimation.ipynb   notebook 3, executed
04_learning_to_act.ipynb           notebook 4, executed (TRAIN = False: it loads checkpoints/)
05_the_frontier.ipynb              notebook 5, executed (TRAIN = False: it loads checkpoints/)
01_geometry_practice.ipynb         coding tasks for Parts 1 to 4, with hints (those of notebooks 4 and 5 to follow)
02_physics_and_control_practice.ipynb
                                   coding tasks for Parts 5 to 9, with hints
03_planning_and_estimation_practice.ipynb
                                   coding tasks for Parts 10 to 13, with hints
r101/                              the shared package the notebooks import (python -m r101.doctor is the environment check)
assets/                            robot models (MJCF): two from MuJoCo Menagerie with their licences, the course's walker
checkpoints/                       small pre-trained weights and demonstration sets, with their measurements
videos/                            partNN.mp4 with .srt and .vtt captions
tools/notebook_builder/            one section file per Part (practice/: the practice notebooks'), assemble.py and run_nb.py
tools/manim_scenes/                the video scenes, the voice and the render tools
tools/train/                       the scripts that write checkpoints/
tests/                             pytest suite
docs/                              voice samples, the authoring guide, the design and plans
```
