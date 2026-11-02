from common import setup_cells, code

PART = None

CELLS = setup_cells("Robotics 101 · Notebook 2 · Physics and control", r"""
**From where things are to how they move, and how to make them move the way you want.** Notebook 1 described a
robot's geometry; this notebook gives it mass and inertia, simulates it, and closes the loop with controllers,
from a PID on one joint to model-predictive control. You implement each idea, watch it run in MuJoCo, and test
yourself along the way.

| Part | What you build |
|---|---|
| 5. Dynamics and simulation | Pendulum by Newton and Lagrange; Euler, semi-implicit Euler and RK4; the 2-link arm's manipulator equation checked against MuJoCo; the cart-pole |
| 6. Feedback control | P, PD and PID on one joint; damping ratio; gravity compensation; computed torque on the Panda |
| 7. Task-space and impedance control | Cartesian PD through Jᵀ; operational-space control; null-space posture; impedance control in contact with a table |
| 8. Optimal control: LQR and iLQR | The Riccati recursion; LQR balance of the cart-pole; iLQR swing-up with line search and regularisation |
| 9. MPC and MPPI | Receding-horizon control under disturbances; random shooting, CEM and MPPI with batched rollouts |

### How to use this notebook

* **Run it top to bottom.** `Kernel -> Restart & Run All` runs the whole notebook in about two minutes on the CPU it
  was built on, under load (a laptop may differ). Each Part also runs on its own after the setup cells, since it
  imports what it uses from `r101`, but the Parts build on each other's ideas: Part 6 controls the arms whose
  dynamics Part 5 derives, Part 7 moves Part 6's springs from the joints to the hand, Part 8 computes the gains
  for Part 5's cart-pole instead of choosing them, and Part 9 keeps re-planning Part 8's swing-up while the
  cart-pole moves. Read them in order.
* **Watch the lesson, then read the code.** Each Part opens with a narrated video (run its cell; captions
  included). The prose explains *why*, the code shows *how*. Code cells copied from the `r101` package are the
  same code later notebooks import.
* **Test your knowledge.** Cells that start with `register_quiz(...)` ask a question; type your answer into
  the `answer(...)` cell below it. Exercises ask you to implement a function; `check(...)` runs the tests
  and `solution(...)` reveals a reference implementation.

This notebook reuses notebook 1's rotations, transforms, forward kinematics and Jacobians by importing them from
`r101` (next cell) instead of defining them again.
""") + [
    code('''
    # Notebook 1 built these (rotations, transforms, forward kinematics, Jacobians, IK); import them, not redefine them.
    from r101.geometry import *
    from r101.kinematics import *
    '''),
]
