# Notebook builder

Each notebook is generated from per-Part section files (`nb1/secNN_*.py`) so it can be edited and
regenerated cleanly. Sections export `CELLS` and `PART`; `src("module", "name", ...)` copies function source
out of the `r101` package so the code a notebook teaches is the code later notebooks import.
`video(n)` is a code cell calling `lesson(n)` rather than Markdown, because JupyterLab's Markdown sanitiser strips
the `src` of the `<track>` element (so captions never load), while the output of a code cell the learner has run is
not sanitised.

**Spoiler warning:** the section files contain the quiz answer keys and exercise solutions in plain text.
Don't read them if you want to take the quizzes honestly.

```bash
python tools/notebook_builder/assemble.py 1                                     # build 01_geometry.ipynb in the repo root (no outputs)
python tools/notebook_builder/assemble.py 1 --solutions --out 01_geometry.solutions.ipynb   # variant with reference solutions
python tools/notebook_builder/run_nb.py 01_geometry.ipynb 01_geometry.ipynb --fast --device cpu   # execute in place
```

`run_nb.py` exits with status 1 if any cell raised, after writing the executed notebook.
