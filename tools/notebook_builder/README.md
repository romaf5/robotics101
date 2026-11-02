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
