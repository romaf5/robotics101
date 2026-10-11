from common import setup_cells, code, md

PART = None

CELLS = setup_cells("Robotics 101 · Notebook 4 · Learning to act", r"""
**When you cannot write the controller down, learn it.** This notebook trains policies: by trial and error in
thousands of simulated robots at once, across the gap between simulation and reality, and from demonstrations,
up to the action-chunking and diffusion policies behind today's robot foundation models. You implement each
idea, watch it run, and test yourself along the way.

| Part | What you build |
|---|---|
| 14. RL for robots | A batched PyTorch cart-pole; continuous-action PPO with GAE; a walking planar biped; reward shaping |
| 15. Sim-to-real | The reality gap, sim-to-sim; domain randomisation; system identification; a teacher–student policy |
| 16. Imitation learning | A scripted expert; behaviour cloning; compounding error; DAgger |
| 17. Action chunking and ACT | Multimodal demonstrations; action chunks; temporal ensembling; ACT (a CVAE with a transformer) |
| 18. Diffusion and flow-matching policies | DDPM and flow matching on 2-D toys; diffusion and flow policies; BC, ACT, diffusion and flow compared |

### How to use this notebook

* **Run it top to bottom.** Every Part reuses helpers from the Parts before it. `Kernel -> Restart & Run All`
  loads the pre-trained checkpoints and runs on a laptop CPU; a GPU (CUDA or Apple's MPS) speeds up retraining.
* **Watch the lesson, then read the code.** Each Part opens with a narrated video (run its cell; captions
  included). The prose explains *why*, the code shows *how*. Code cells copied from the `r101` package are the
  same code the training scripts use.
* **Test your knowledge.** Cells that start with `register_quiz(...)` ask a question; type your answer into
  the `answer(...)` cell below it. Exercises ask you to implement a function; `check(...)` runs the tests
  and `solution(...)` reveals a reference implementation.

This notebook reuses notebook 1's geometry and kinematics and notebook 2's dynamics and optimal control by
importing them from `r101` (next cell) instead of defining them again.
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

    Some policies in this notebook take minutes to hours to train. That training was done ahead of time with the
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
