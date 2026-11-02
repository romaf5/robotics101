# Practice notebooks: design (2026-11-01)

## Why

The learner, after starting notebook 1: "i really enjoyed challenges but there are too few of them for me. we should
have way more coding challenges to learn better for the topic that i've learned ... it should be a separate
0x_<name_of_topic>_practice.ipynb and having coding tasks, more, more complicated (with hints if i can't solve)".
The main notebooks have two exercises per Part. Each main notebook gets a companion of coding tasks only.

## What

| Main notebook | Practice notebook | Parts |
|---|---|---|
| `01_geometry.ipynb` | `01_geometry_practice.ipynb` | 1-4 |
| `02_physics_and_control.ipynb` | `02_physics_and_control_practice.ipynb` | 5-9 |
| `03_planning_and_estimation.ipynb` | `03_planning_and_estimation_practice.ipynb` | 10-13 |
| `04_learning_to_act.ipynb` | `04_learning_to_act_practice.ipynb` | 14-18 |
| `05_the_frontier.ipynb` | `05_the_frontier_practice.ipynb` | 19-22 |

- **Coding tasks only**, no quizzes. About five or six per Part (20-30 per notebook), ordered by difficulty within
  each Part — ★ warm-up (one idea, a few lines), ★★ standard (an algorithm from the Part, from scratch), ★★★ hard (a
  variant the Part did not show, a derivation checked numerically, a failure to diagnose) — and one or two
  **mini-projects** per notebook that combine its Parts (★★★★).
- **Kinds of task**, mixed in every Part: implement from scratch; *debug* (a broken implementation with a realistic
  bug to find and fix); *extend* (a method of the Part generalised: a joint type, a dimension, a constraint); *derive
  and verify* (a formula derived on paper, then checked against finite differences or a simulation); *measure*
  (an experiment whose answer is a number the learner computes and the test checks against the library).
- **Never a copy of the main notebook**: no task repeats a main exercise or can be answered by transcribing a cell of
  the main notebook or of the practice notebook itself; the tests check properties and values, not printed formulas.
- **Help on request**, hidden until asked: each task has two or three **progressive hints** (`hint('P1.3')` prints the
  next hint each time it is called; `hint('P1.3', 2)` prints hint 2), from a nudge to a near-recipe, and a full
  **reference solution** (`solution('P1.3')`) that explains its key line in a comment. Hints and solutions are stored
  base64-encoded, as the main notebooks' solutions are.
- **Tests that teach**: each task's tests catch the common mistakes with a message naming the mistake, as the main
  exercises do; a wrong solution never passes silently. Task ids are `P<part>.<k>` (e.g. `P3.4`), distinct from the
  main exercises' `<part>.<k>`.
- **Self-contained**: a practice notebook imports what it needs from `r101` (the library code the main notebooks
  taught is fair to use as a tool where a task is not about it) and never depends on names bound in the main notebook.
  Each Part's tasks start with a one-paragraph reminder of what the Part taught and a pointer to its main section.
- **Runs on a laptop**: the solutions variant executes in a few minutes on a CPU; `R101_FAST=1` shrinks any training
  or simulation; no GPU needed; no videos.

## How it is built

- Sources: `tools/notebook_builder/practice/nb<N>/p<PP>_<slug>.py` (one file per Part, plus the mini-projects), using
  `practice_cells(...)` in `tools/notebook_builder/common.py` (task markdown with its difficulty, starter, check cell
  with tests, hints and solution registered).
- `r101/quiz.py` gains `register_hints(eid, hints_b64)` and `hint(eid, level=None)`.
- `assemble.py N --practice` builds `0N_<name>_practice.ipynb` (and `--practice --solutions` the filled-in variant).
- Tests: the builder test covers the practice notebooks; the solutions variant of every practice notebook executes
  with every task PASS; the learner variant executes with every task "not implemented yet"; a test checks that every
  task has at least two hints and a solution, that no hint or solution is readable in plain text in the notebook, and
  that task ids are unique.
- Each practice notebook is committed executed (learner variant), reviewed like a Part (a reviewer solves a sample of
  tasks, runs wrong solutions against the tests, checks the difficulty curve and that no task can be copied).

## Order

Notebooks 1-3 are final: their practice notebooks are built now, notebook 1's first as a pilot for the learner to try
(difficulty and hint style adjusted from their feedback), then 2 and 3 in parallel. The practice notebooks of 4 and 5
follow once those notebooks are complete.
