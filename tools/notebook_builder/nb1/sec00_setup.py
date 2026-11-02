from common import setup_cells

PART = None

CELLS = setup_cells("Robotics 101 · Notebook 1 · Geometry", r"""
**A hands-on, build-it-yourself course in robotics.** This first notebook builds the geometry every later
notebook relies on: where things are, how they move, and how to make a robot arm go where you want.
You implement each idea, watch it run in MuJoCo, and test yourself along the way.

| Part | What you build | Robot |
|---|---|---|
| 1. The robot loop | Sense, estimate, plan, control, act; configuration space | 2-link arm |
| 2. Rotations and rigid transforms | Rotation matrices, homogeneous transforms, frames | Frames in space |
| 3. Forward kinematics | From joint angles to the hand pose, checked against MuJoCo | 2-link arm, Panda |
| 4. Jacobians and inverse kinematics | Jacobian, singularities, damped least squares, null space | 2-link arm, Panda |

### How to use this notebook

* **Run it top to bottom.** `Kernel -> Restart & Run All` runs the whole notebook in about a minute on the CPU it
  was built on, under load (a laptop may differ). Each Part also runs on its own after the setup cells, since it
  imports what it uses from `r101`, but the Parts build on each other's ideas: Part 3 chains Part 2's rigid
  transforms into forward kinematics, and Part 4 runs forward kinematics backwards. Read them in order.
* **Watch the lesson, then read the code.** Each Part opens with a narrated video (run its cell; captions
  included). The prose explains *why*, the code shows *how*. Code cells copied from the `r101` package are the
  same code later notebooks import.
* **Test your knowledge.** Cells that start with `register_quiz(...)` ask a question; type your answer into
  the `answer(...)` cell below it. Exercises ask you to implement a function; `check(...)` runs the tests
  and `solution(...)` reveals a reference implementation.
""")
