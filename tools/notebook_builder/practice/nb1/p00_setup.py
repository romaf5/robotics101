"""Practice notebook 1 · setup: what the notebook is, how its tasks, hints and solutions work, and the imports."""
from common import setup_cells, code

PART = None

CELLS = setup_cells("Robotics 101 · Practice 1 · Geometry", r"""
**Coding tasks for Parts 1 to 4**, the companion of `01_geometry.ipynb`. Each task asks for one function, and
the cell under it tests that function. There are no quizzes and no videos here, only code to write, and more of
it than the main notebook's exercises, and harder.

| Part | Tasks | What they practise |
|---|---|---|
| 1. The robot loop | P1.1 to P1.6 | the loop, its delays and disturbances, configuration space on a torus |
| 2. Rotations and rigid transforms | P2.1 to P2.6 | rotations, a camera's frame, gyroscopes, Euler orders, trees in time |
| 3. Forward kinematics | P3.1 to P3.6 | tools, encoder errors, workspaces, model files, chains and trees |
| 4. Jacobians and inverse kinematics | P4.1 to P4.6 | closed-form IK, debugging IK, quaternion rates, areas, the null space |
| Mini-projects | M1.1 to M2.3 | a Panda built from its data sheet; a planar arm that plans around obstacles |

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
* **Help, when you ask for it.** Under each check cell, a commented line `# hint('P1.3')`: uncomment it and run
  the cell for the first hint, run it again for the next one. There are two or three per task, from a nudge to
  nearly the recipe; `hint('P1.3', 2)` shows hint 2 again. `solution('P1.3')` prints a reference solution with
  its key line explained. Hints and solutions are stored encoded, so nothing gives itself away by accident.
  Being stuck for ten minutes is part of the exercise; being stuck for an hour is what the hints are for.
* **Every Part stands alone.** Run the setup cells below, then any Part: each starts with a reminder of what its
  main section taught and a cell of imports. The functions of the course package (`r101`) are fair to use as
  tools wherever a task is not about them, and the statement says which ones are available (a few tests switch
  off the one function that would do the task for you).

To see every task solved, build the solutions variant: `python tools/notebook_builder/assemble.py 1 --practice
--solutions` writes `01_geometry_practice.solutions.ipynb` beside this notebook (git ignores it) and leaves this
one, your working copy, as it is.
""")

CELLS.append(code(r"""
from r101.geometry import *          # Part 2: rotations, quaternions, transforms (and wrap_angle from Part 1)
from r101.kinematics import *        # Parts 3 and 4: fk_planar, Chain, fk, jacobian, ik_dls, ...
print("ready: r101.geometry and r101.kinematics imported")
"""))
