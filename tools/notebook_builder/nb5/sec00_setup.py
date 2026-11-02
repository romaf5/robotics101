from common import setup_cells, code, md

PART = None

CELLS = setup_cells("Robotics 101 · Notebook 5 · The frontier", r"""
**Where the field is now, built small enough to run on a CPU.** This notebook takes the ideas of the first four to
today's research frontier: one model that reads a camera image and a sentence and outputs actions, a robot that
learns a model of its world and plans inside it, and the balance and whole-body control behind humanoids. The last
Part puts every Part of the course on one map. You implement each idea, watch it run, and test yourself along the
way.

| Part | What you build |
|---|---|
| 19. Vision-language-action models | Images, words and the hand's state as tokens; actions as binned tokens decoded one at a time, and a chunk compressed in frequency space; a flow-matching action head; TinyVLA, a small VLA trained on language-conditioned pick-and-place, measured against state-based baselines and on two instructions it never saw |
| 20. World models | An ensemble dynamics model of the cart-pole; compounding error; disagreement as "not seen this"; planning through the learned model with MPPI, a penalty on uncertainty, and a loop that learns while it acts; a latent model from pixels and a planner in its latent space |
| 21. Humanoids and whole-body control | The Unitree G1's floating base; the linear inverted pendulum, the zero-moment point and the capture point; preview control and footsteps; the G1 standing on joint PD and being pushed; tasks with priorities; motion tracking on Part 14's walker; the two rates of a humanoid |
| 22. The map | The loop with every Part placed; the cart-pole swing-up four ways and LQR's balance under one set of rules, as built and with a longer pole; when to derive and when to learn; what is unsolved; where to go next; a reading list; the final quiz |

### How to use this notebook

* **Run it top to bottom.** `Kernel -> Restart & Run All` runs on a CPU in minutes: what takes longer to train
  ships as checkpoints (see below). The times a cell announces before it runs were measured on the CPU this
  notebook was built on, under load; a laptop may differ. Each Part also runs on its own after the setup cells,
  since it imports what it uses from `r101`, but the Parts build on each other's ideas: Part 19 gives notebook 4's
  pick-and-place task a camera and a sentence instead of the simulator's state, Part 20 solves the cart-pole of
  notebooks 2 and 4 a fifth way, Part 21 trains Part 14's walker to track a motion and asks whether a model like
  Part 19's could answer fast enough to keep a humanoid upright, and Part 22 puts the cart-pole's methods side by
  side. Read them in order.
* **No GPU needed.** `DEVICE`, printed by the setup cells below, is an NVIDIA GPU (`cuda`) if PyTorch finds one,
  else Apple's GPU (`mps`), else the CPU (start Jupyter with `R101_DEVICE=cpu` to force the CPU). Every cell of this
  notebook runs its networks on the CPU whatever `DEVICE` says; only Part 20's latent model, when you retrain it
  (`TRAIN = True`, below), trains on `DEVICE`. Two of the shipped models were trained on the GPU of the machine
  that built the checkpoints, Part 19's TinyVLA and Part 20's latent model; here they are loaded and run on the
  CPU, and Part 19 prints its models' success rates on that machine's GPU and on its CPU side by side.
* **Watch the lesson, then read the code.** Each Part opens with a narrated video (run its cell; captions
  included). The prose explains *why*, the code shows *how*. Code cells copied from the `r101` package are the
  same code the training scripts use.
* **Test your knowledge.** Cells that start with `register_quiz(...)` ask a question; type your answer into
  the `answer(...)` cell below it. Exercises ask you to implement a function; `check(...)` runs the tests
  and `solution(...)` reveals a reference implementation.

This notebook builds on all four before it: Part 19 finds where the cubes fall in its image with Part 13's pinhole
model, Part 20 plans with Part 9's MPPI, Part 21 solves preview control with Part 8's LQR and its tasks with Part 7's
projector, Part 22 runs Part 8's LQR and iLQR again, and Parts 19, 21 and 22 load notebook 4's tasks and policies.
The next cell imports notebooks 1 and 2's code from `r101` instead of defining it again.
""") + [
    code('''
    # Notebooks 1 and 2 built these (transforms, kinematics, dynamics, optimal control); import them, not redefine them.
    from r101.geometry import *
    from r101.kinematics import *
    from r101.dynamics import *
    from r101.optimal import *
    import torch.nn as nn
    import torch.nn.functional as F
    '''),
    md(r"""
    ### Training here, or loading a checkpoint

    Some models train live, in the cell that shows them, in seconds to a minute or two: Part 20's dynamics ensembles
    and its learning loop, and Part 22's model-based learner. The others were trained ahead of time with the same
    code you read here, by the training registry `tools/train/nb5.py`, and ship as checkpoints in `checkpoints/`
    together with the measurements the Parts print from them: Part 19's two TinyVLA models and Part 20's latent
    model, trained on a GPU, and Part 21's tracking walker, trained on a CPU, all on the machine that built the
    checkpoints. Parts 21 and 22 also read files of notebook 4 (its walkers, its cart-pole policies and a cloning
    curve). With `TRAIN = False` (the default) the notebook loads them. Set `TRAIN = True` in the next cell (or start Jupyter with `R101_TRAIN=1`) to
    retrain the latent model and the tracking walker yourself instead, and to recompute the five-seed tables of
    Parts 20 and 22. Before it starts, each such cell prints what it does and how long to expect, from runs on the
    machine that built the checkpoints, a shared machine under load: a rough guide to yours rather than a promise.
    TinyVLA is not retrained inside the notebook (24,000 gradient steps on about 168,000 rendered camera frames); its
    cell prints the command that rebuilds it.

    Independently, `R101_FAST=1` shrinks every training loop and rollout to a few steps, for a quick check that
    every cell runs; the numbers the cells print then no longer match the text.
    """),
    code('''
    TRAIN = os.environ.get("R101_TRAIN", "0") == "1"   # set to True to retrain instead of loading checkpoints
    '''),
]
