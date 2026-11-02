from common import setup_cells, code

PART = None

CELLS = setup_cells("Robotics 101 · Notebook 3 · Planning and estimation", r"""
**Deciding where to go, and knowing where you are.** A controller follows a path; this notebook finds the path,
then turns to the other half of autonomy: estimating the robot's state and its map from noisy sensors, and
seeing the world through a depth camera. You implement each idea, watch it run, and test yourself along the way.

The four Parts walk the loop of Part 1 backwards from *control*, where notebook 2 stopped: *plan* (Part 10),
then *estimate* (Parts 11 and 12), then *sense* (Part 13). Each Part takes away something the one before was
handed: the planner is given the robot's state, the filters of Part 11 a map, SLAM its measurements as ready-made
numbers, and Part 13 starts from pixels.

| Part | What you build |
|---|---|
| 10. Motion planning | Configuration-space obstacles; A*; PRM; RRT, RRT-Connect and RRT*; smoothing and time parametrisation |
| 11. State estimation | A histogram Bayes filter; the Kalman filter; an EKF for a unicycle with landmarks; a particle filter |
| 12. SLAM | A small EKF-SLAM; pose-graph SLAM by Gauss–Newton on SE(2) with loop closures; a 2-D ICP front end |
| 13. Perception | The pinhole camera; RGB-D from MuJoCo; a point cloud in the world frame; RANSAC table removal; cube pose and a reach |

### How to use this notebook

* **Run it top to bottom.** `Kernel -> Restart & Run All` runs the whole notebook in about a minute on the CPU it
  was built on, under load (a laptop may differ). Each Part also runs on its own after the setup cells, since it
  imports what it uses from `r101`, but each Part takes away something the one before was handed (above). Read
  them in order.
* **Watch the lesson, then read the code.** Each Part opens with a narrated video (run its cell; captions
  included). The prose explains *why*, the code shows *how*. Code cells copied from the `r101` package show its
  code exactly as the package defines it (Part 19, in notebook 5, uses Part 13's camera model from there).
* **Test your knowledge.** Cells that start with `register_quiz(...)` ask a question; type your answer into
  the `answer(...)` cell below it. Exercises ask you to implement a function; `check(...)` runs the tests
  and `solution(...)` reveals a reference implementation.

This notebook reuses notebook 1's transforms and kinematics and the robot models (the Panda, the 2-link arm) by
importing them from `r101` (next cell) instead of defining them again.
""") + [
    code('''
    # Notebook 1 built these (transforms, kinematics, the Panda and arm loaders); import them, not redefine them.
    from r101.geometry import *
    from r101.kinematics import *
    from r101.robots import *
    '''),
]
