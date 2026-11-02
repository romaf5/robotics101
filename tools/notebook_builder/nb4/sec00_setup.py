from common import setup_cells, code, md

PART = None

CELLS = setup_cells("Robotics 101 · Notebook 4 · Learning to act", r"""
**When you cannot write the controller down, learn it.** This notebook trains policies: by trial and error in
many simulated robots at once, across the gap between simulation and reality, and from demonstrations, up to the
action-chunking and diffusion policies behind today's robot foundation models. You implement each idea, watch it
run, and test yourself along the way.

| Part | What you build |
|---|---|
| 14. RL for robots | A batched PyTorch cart-pole; continuous-action PPO with GAE, trained live to balance and swing up; a planar walker and what its reward specifies; torques against PD targets |
| 15. Sim-to-real | The reality gap, measured sim-to-sim; domain randomisation; system identification; a teacher and a student that adapts online; the walker on other robots |
| 16. Imitation: behaviour cloning and DAgger | A scripted pick-and-place expert; behaviour cloning; compounding error; DAgger |
| 17. Action chunking and ACT | Demonstrations that fork; action chunks; open loop, receding horizon and temporal ensembling; ACT (a CVAE with a transformer) |
| 18. Diffusion and flow-matching policies | DDPM, DDIM and flow matching on a 2-D toy; diffusion and flow chunk policies; cloning, ACT, diffusion and flow compared on pick-and-place |

### How to use this notebook

* **Run it top to bottom.** `Kernel -> Restart & Run All` runs on a CPU in minutes: what takes longer to train
  ships as checkpoints (see below). The times a cell announces before it runs were measured on the CPU this
  notebook was built on, under load; a laptop may differ. Each Part also runs on its own after the setup cells,
  since it imports what it uses from `r101`, but the Parts build on each other's ideas: Part 15 takes Part 14's
  swing-up policy to a robot it was not trained on, Part 17 starts from the stall that ends Part 16, and Part 18
  from the fork of Part 17. Read them in order.
* **No GPU needed.** `DEVICE`, printed by the setup cells below, is an NVIDIA GPU (`cuda`) if PyTorch finds one,
  else Apple's GPU (`mps`), else the CPU (start Jupyter with `R101_DEVICE=cpu` to force the CPU). The simulations
  and networks here are small, and a GPU pays for its launch overhead only with far more work per call (14.2
  measures where it starts to pay, if your machine has one). So most cells run on the CPU whatever `DEVICE` says;
  Part 16's cloning networks train on `DEVICE`.
* **Watch the lesson, then read the code.** Each Part opens with a narrated video (run its cell; captions
  included). The prose explains *why*, the code shows *how*. Code cells copied from the `r101` package are the
  same code the training scripts use.
* **Test your knowledge.** Cells that start with `register_quiz(...)` ask a question; type your answer into
  the `answer(...)` cell below it. Exercises ask you to implement a function; `check(...)` runs the tests
  and `solution(...)` reveals a reference implementation.

This notebook builds on notebooks 1 and 2: Part 14 compares PPO with notebook 2's LQR, iLQR and MPPI, and the
pick-and-place task of Parts 16 to 18 moves the arm with the inverse kinematics of Part 4. The next cell imports
that code from `r101` instead of defining it again.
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

    Some policies train live, in the cell that shows them, in seconds to a minute or two. The others were trained
    ahead of time with the same code you read here, by the training registry `tools/train/nb4.py`, and ship as
    small checkpoints in `checkpoints/` together with the measurements the Parts print from them. With `TRAIN = False`
    (the default) the notebook loads them. Set `TRAIN = True` in the next cell (or start Jupyter with
    `R101_TRAIN=1`) to retrain them yourself instead. Before it starts, each such cell prints what it retrains and
    how long to expect. Most quote how long the shipped run took: a wall time measured on the machine that built
    the checkpoints, a shared CPU under load, so a rough guide to your machine rather than a promise.

    Independently, `R101_FAST=1` shrinks every training loop and rollout to a few steps, for a quick check that
    every cell runs; the numbers the cells print then no longer match the text.
    """),
    code('''
    TRAIN = os.environ.get("R101_TRAIN", "0") == "1"   # set to True to retrain instead of loading checkpoints
    '''),
]
