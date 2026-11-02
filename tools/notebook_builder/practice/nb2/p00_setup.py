"""Practice notebook 2 · setup: what the notebook is, how its tasks, hints and solutions work, and the imports."""
from common import setup_cells, code

PART = None

CELLS = setup_cells("Robotics 101 · Practice 2 · Physics and control", r"""
**Coding tasks for Parts 5 to 9**, the companion of `02_physics_and_control.ipynb`. Each task asks for one
function (two steps of the mini-projects ask for two), and the cell under it tests it. There are no quizzes and no
videos here, only code to write, and more of it than the main notebook's exercises, and harder.

| Part | Tasks | What they practise |
|---|---|---|
| 5. Dynamics and simulation | P5.1 to P5.6 | integrators and their limits, Lagrange on new systems, a payload weighed |
| 6. Feedback control | P6.1 to P6.6 | step responses, wind-up, noise and delay, PD's rest, moves within torque limits |
| 7. Task-space control | P7.1 to P7.6 | $J^\top F$, null spaces, a tool's stiffness, exact OSC, force feedback |
| 8. LQR and iLQR | P8.1 to P8.6 | linearising by hand, Riccati, least squares, policy iteration, no-wind-up integral |
| 9. MPC and MPPI | P9.1 to P9.6 | correlated noise, receding horizons, temperature, MPPI exactly, a bouncing ball |
| Mini-projects | M1.1 to M2.3 | a swing-up on a short rail, flown in MuJoCo; the Panda's plan round a ball, followed |

### How the tasks work

* **Difficulty.** ★ warm-up (one idea, a few lines), ★★ standard (an algorithm of the Part, from scratch), ★★★
  hard (a variant the Part did not show, a derivation to check numerically, a failure to diagnose), ★★★★ a
  mini-project that combines the Parts. Within each Part the tasks go from ★ to ★★★.
* **Kind.** *implement* (write it from scratch), *debug* (a broken function with a realistic bug: find it and
  fix it), *extend* (a method of the Part generalised), *derive and verify* (work a formula out on paper, then
  let the tests check it against a simulation or finite differences), *measure* (an experiment whose answer is
  a number).
* **Each task is three cells and a help line.** The statement says what the function receives and returns, in
  which units and frames. The starter raises `NotImplementedError` until you replace its body. The check cell
  holds the tests, in plain sight: run it after every attempt; it prints `PASS`, or what is wrong, often naming
  the mistake. A debug task's starter holds the broken code behind a first line that you delete.
* **Help, when you ask for it.** Under each check cell, a commented line `# hint('P5.3')`: uncomment it and run
  the cell for the first hint, run it again for the next one. There are two or three per task, from a nudge to
  nearly the recipe; `hint('P5.3', 2)` shows hint 2 again. `solution('P5.3')` prints a reference solution with
  its key line explained. Hints and solutions are stored encoded, so nothing gives itself away by accident.
  Being stuck for ten minutes is part of the exercise; being stuck for an hour is what the hints are for.
* **Every Part stands alone.** Run the setup cells below, then any Part: each starts with a reminder of what its
  main section taught and a cell of imports. The functions of the course package (`r101`) are fair to use as
  tools wherever a task is not about them, and the statement says which ones are available (a few tests switch
  off the functions that would do the task for you, here and inside `r101`).
* **Some tests simulate.** A check cell that runs MuJoCo or a planner in a loop takes a few seconds; none takes
  more than about ten.

To see every task solved, build the solutions variant: `python tools/notebook_builder/assemble.py 2 --practice
--solutions` writes `02_physics_and_control_practice.solutions.ipynb` beside this notebook (git ignores it) and
leaves this one, your working copy, as it is.
""")

CELLS.append(code(r"""
from r101.geometry import *          # notebook 1: rotations, transforms, wrap_angle
from r101.kinematics import *        # notebook 1: fk_planar, jacobian_planar, Chain, fk, jacobian, pose_error, ...
print("ready: r101.geometry and r101.kinematics imported; each Part imports the rest of what it uses")
"""))
