from common import setup_cells, code, md

PART = None

CELLS = setup_cells("Robotics 101 · Notebook 5 · The frontier", r"""
**Where the field is now, built small enough to run on a laptop.** This notebook takes the ideas of the first
four to today's research frontier: one model that reads a camera image and a sentence and outputs actions, a
robot that learns a model of its world and plans inside it, and the balance and whole-body control behind
humanoids. The last Part puts every Part of the course on one map. You implement each idea, watch it run, and
test yourself along the way.

| Part | What you build |
|---|---|
| 19. Vision-language-action models | Images, words and actions as tokens; binned and frequency-compressed action tokens; a flow-matching action head; a small VLA trained on language-conditioned pick-and-place |
| 20. World models | An ensemble dynamics model of the cart-pole; compounding error; planning through the learned model; a latent model from pixels |
| 21. Humanoids and whole-body control | The linear inverted pendulum and the zero-moment point; preview control and footsteps; the Unitree G1 standing and being pushed; motion tracking |
| 22. The map | The whole loop with every Part placed; the cart-pole five ways; when to derive and when to learn; where to go next; the final quiz |

### How to use this notebook

* **Run it top to bottom.** Every Part reuses helpers from the Parts before it. `Kernel -> Restart & Run All`
  loads the pre-trained checkpoints and runs on a laptop CPU; a GPU (CUDA or Apple's MPS) speeds up retraining.
* **Watch the lesson, then read the code.** Each Part opens with a narrated video (run its cell; captions
  included). The prose explains *why*, the code shows *how*. Code cells copied from the `r101` package are the
  same code the training scripts use.
* **Test your knowledge.** Cells that start with `register_quiz(...)` ask a question; type your answer into
  the `answer(...)` cell below it. Exercises ask you to implement a function; `check(...)` runs the tests
  and `solution(...)` reveals a reference implementation.

This notebook reuses what notebooks 1 and 2 built (geometry, kinematics, dynamics, optimal control) by
importing it from `r101` (next cell) instead of defining it again.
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

    Some models in this notebook take minutes to hours to train. That training was done ahead of time with the
    same code you read here, and its results ship as small checkpoints in `checkpoints/`. With `TRAIN = False`
    (the default) the notebook loads them, so it runs top to bottom in minutes. Set `TRAIN = True` in the next cell
    (or start Jupyter with `R101_TRAIN=1`) to retrain everything yourself instead: each training cell prints how
    long it expects to take before it starts. Independently, `R101_FAST=1` shrinks every training loop and
    rollout to a few steps, for a quick check that every cell runs.
    """),
    code('''
    TRAIN = os.environ.get("R101_TRAIN", "0") == "1"   # set to True to retrain instead of loading checkpoints
    '''),
]
