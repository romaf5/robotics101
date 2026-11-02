# Notebook builder

Each notebook is generated from per-Part section files (`nb1/secNN_*.py`) so it can be edited and
regenerated cleanly. Sections export `CELLS` and `PART`; `src("module", "name", ...)` copies function source
out of the `r101` package so the code a notebook teaches is the code later notebooks import.
`video(n)` is a code cell calling `lesson(n)` rather than Markdown, because JupyterLab's Markdown sanitiser strips
the `src` of the `<track>` element (so captions never load), while the output of a code cell the learner has run is
not sanitised. `measured(code(...))` marks a cell that measures this machine's speed (steps per second, milliseconds
per call), whose printed numbers differ on every run; with `figures=True` its figures are marked too. The re-run test
in `tests/test_notebooks.py` then compares that cell's printed words with every number masked, and its marked
figures by their number only. Keep a measurement in a cell of its own, apart from results that do not depend on the
clock; a cell whose only live values are times with a unit ("0.31 s") needs no mark (`docs/authoring-a-part.md`).

The executed notebooks 1 to 4 in the repository root must be fresh assemblies of their sections (a test in
`tests/test_builder.py` compares them): after editing a section, assemble the notebook and execute it again.

**Spoiler warning:** the section files contain the quiz answer keys and exercise solutions in plain text.
Don't read them if you want to take the quizzes honestly.

```bash
python tools/notebook_builder/assemble.py 1                                     # build 01_geometry.ipynb in the repo root (no outputs)
python tools/notebook_builder/assemble.py 1 --solutions --out 01_geometry.solutions.ipynb   # variant with reference solutions
python tools/notebook_builder/run_nb.py 01_geometry.ipynb 01_geometry.ipynb --fast --device cpu   # execute in place
```

`run_nb.py` exits with status 1 if any cell raised, after writing the executed notebook.

## Practice notebooks

`assemble.py N --practice` builds `0N_<name>_practice.ipynb` from `practice/nbN/p*.py`, in the order of the file
names: a setup section (`PART = None`), one file per Part (`PART = P`) and one for the mini-projects
(`PART = "M"`). Every task is the four cells of `practice_cells(tid, title, stars, kind, task, starter, tests,
hints, solution, fn_name)` in `common.py`: the statement (id `P<part>.<k>` or `M<project>.<step>`, ★ to ★★★★, and a
kind from `PRACTICE_KINDS`), a starter that raises `NotImplementedError`, a check cell (the tests in plain sight,
then the solution and two or three hints base64-encoded, registered with `register_exercise` and
`register_hints`), and a commented help cell with `hint(tid)` and `solution(tid)`. `practice_cells` refuses a task
that breaks those rules. `--solutions` fills in the reference solutions, as for a main notebook; without `--out`
it writes `0N_<name>_practice.solutions.ipynb` (git ignores it), never the learner's `0N_<name>_practice.ipynb`.

```bash
python tools/notebook_builder/assemble.py 1 --practice                                   # 01_geometry_practice.ipynb
python tools/notebook_builder/assemble.py 1 --practice --solutions --out scratch/p1.sol.ipynb   # every task solved
```

`tests/test_practice.py` checks every practice notebook: two or three hints and a solution per task, unique ids,
five or six tasks per Part from ★ to ★★★ of at least three kinds, a reminder at the start of each Part, no hint,
no sentence of a hint and no line of a solution readable in plain text (in the build or in the committed notebook,
white space and case ignored, so that reflowed text is found too), and that the committed notebook is the
learner variant, executed. `tests/test_notebooks.py` (slow) executes both variants.

Writing tasks: test values and properties, never a formula of the answer. Where a named-mistake guard needs the
answer a mistake gives, hard-code that number (worked out offline) instead of writing the wrong formula, which
would be one sign away from the right one. Run each task's tests against several wrong solutions before trusting
their messages, and wrap calls of the learner's function so that its `NotImplementedError` is re-raised: `check`
needs it to report "not implemented yet". Pass every argument that has a default (iterations, gains) explicitly,
or a changed default passes the tests; switch off, during the learner's call, the library function that would do
the task (P3.2 disables `jacobian`, P4.4 `numeric_jacobian`), and count calls or time them where a pasted
simulation or finite differences would pass a derivation. A step of a mini-project starts its tests with
`builds_on(earlier_id, earlier_function, fn)` (in `r101.quiz`): it re-runs the earlier step's tests, silently,
and names that step when they fail, instead of blaming the step's own code.
