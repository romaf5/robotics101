"""Cell constructors shared by all notebook sections."""
import base64, hashlib, importlib, inspect, textwrap
from nbformat.v4 import new_markdown_cell, new_code_cell


def _clean(src):
    return textwrap.dedent(src).strip("\n")


def md(src):
    return new_markdown_cell(_clean(src))


def code(src):
    return new_code_cell(_clean(src))


def _b64(s):
    return base64.b64encode(_clean(s).encode()).decode()


_SHORT_OPTION = 30   # a quiz whose options are all this short (numbers, names) gives nothing away by their lengths


def quiz_cells(qid, question, options, correct, explanation, shuffle=0):
    """Two cells: one registers+prints the question, one is the learner's answer slot.
    Options are shuffled deterministically per question, so the correct letter varies; shuffle=1, 2, ... picks another
    order, for a notebook whose correct answers pile up on one letter.  Because of the shuffle an explanation must
    name an option by what it says, never by its place ("the second option") or its letter.

    tests/test_quizzes.py holds the rules a quiz must meet (the correct option does not stand out by its length,
    either way; over a notebook neither its length nor its letter marks it; no explanation points at a place)."""
    import random
    perm = list(range(len(options)))
    random.Random(f"shuffle-{qid}" + (f"-{shuffle}" if shuffle else "")).shuffle(perm)
    options = [options[i] for i in perm]
    correct = "ABCD"[perm.index("ABCD".index(correct.upper()))]
    h = hashlib.sha256(f"{qid}:{correct.upper()}".encode()).hexdigest()
    src = (
        f"register_quiz({qid!r},\n"
        f"    {_clean(question)!r},\n"
        f"    {options!r},\n"
        f"    {h!r},\n"
        f"    {_b64(explanation)!r})\n"
        f"quiz({qid!r})"
    )
    ans = f"answer({qid!r}, '?')   # <- replace '?' with A, B, C or D and run"
    return [code(src), code(ans)]


def exercise_cells(eid, task, starter, tests, solution, fn_name):
    """Markdown task, starter cell, and a check cell (tests visible, solution encoded)."""
    check_src = (
        f"register_exercise({eid!r}, {_b64(solution)!r})\n\n"
        f"{_clean(tests)}\n\n"
        f"check({eid!r}, {fn_name}, _tests)\n"
        f"# solution({eid!r})   # <- uncomment to reveal the reference solution"
    )
    starter_cell = code(starter)
    starter_cell.metadata["exercise_solution"] = _b64(solution)
    return [md(task), starter_cell, code(check_src)]


def src(module, *names):
    """Code cell holding the source of r101.<module>.<name>, exactly as the package defines it."""
    mod = importlib.import_module(f"r101.{module}")
    for n in names:
        if not hasattr(mod, n):
            there = sorted(k for k, v in vars(mod).items() if not k.startswith("__") and inspect.isfunction(v)
                           or inspect.isclass(v) and v.__module__ == mod.__name__)
            raise AttributeError(f"src: r101.{module} has no {n!r}; its functions and classes are: {', '.join(there)}")
    cell = code("\n\n\n".join(inspect.getsource(getattr(mod, n)).rstrip() for n in names))
    cell.metadata["r101_src"] = {"module": module, "names": list(names)}
    return cell


def measured(cell, figures=False):
    """`cell`, a code cell that measures this machine's speed (steps per second, milliseconds per call), marked as
    such in its metadata: what it prints, and with `figures=True` what it draws, differs on every run.  The re-run
    test (tests/test_notebooks.py) still runs it and compares its printed words with every number masked and, with
    `figures=True`, only the number of figures it draws; its other outputs are compared as any cell's.  A cell whose
    only live values are times with a unit ("0.31 s", "12 ms") needs no mark: the test masks those in every cell
    that reads a clock."""
    cell.metadata["measurement"] = ["text", "figures"] if figures else ["text"]
    return cell


def video(n):
    """Narrated lesson for Part n with its subtitle track: a code cell calling r101.viz.lesson(n).  A code cell
    because JupyterLab's Markdown sanitiser strips <track src>, while the output of a cell the learner ran is not
    sanitised.  The notebook lives next to videos/."""
    cell = code(f"lesson({n})")
    cell.metadata["companion_video"] = n
    return cell


ROOT_CELL = '''
import os, sys, pathlib
# Before PyTorch loads (next cell): an operation Apple's GPU (MPS) lacks then runs on the CPU, slower, instead of failing.
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

# Find the course folder (the one that contains r101/) and work from there.
ROOT = next((p for p in [pathlib.Path.cwd(), *pathlib.Path.cwd().parents] if (p / "r101" / "__init__.py").exists()), None)
assert ROOT is not None, "Open this notebook from inside the robotics101 folder (the one that contains r101/)."
os.chdir(ROOT); sys.path.insert(0, str(ROOT))
'''

IMPORT_CELL = '''
import importlib.util, sys
missing = [p for p in ["numpy", "matplotlib", "torch", "mujoco", "imageio", "imageio_ffmpeg"] if importlib.util.find_spec(p) is None]
if missing:                                  # the wrong kernel: say which one to choose, and install nothing
    print(f"This kernel cannot import {', '.join(missing)}: it runs {sys.executable},\\n"
          "probably not the course's environment (.venv).\\n"
          "JupyterLab: quit it, then start it from the course folder with: source .venv/bin/activate && jupyter lab\\n"
          "VS Code: Select Kernel (top right) -> Python Environments -> .venv\\n"
          "Then restart the kernel and run the notebook again. In a terminal, python -m r101.doctor checks the setup.")
    raise ModuleNotFoundError("the notebook runs on the wrong kernel: choose the .venv kernel (see above)")

import math, time
import numpy as np
import matplotlib.pyplot as plt
import torch
from r101.core import *
from r101.core import FAST, PALETTE, INK, INK2, MUTED, GRID, AXIS
from r101.quiz import *
from r101.viz import render, show_video, fig_to_frame, lesson
# Keep r101.viz above mujoco: importing it selects the MuJoCo GL backend, which mujoco reads when it first loads.
from dataclasses import dataclass, field
import mujoco
use_style(); seed_everything(0)
DEVICE = pick_device()
print("device:", DEVICE, "| torch", torch.__version__, "| fast mode" if FAST else "")
'''


def setup_cells(title, intro_md):
    return [md(f"# {title}\n\n{_clean(intro_md)}"), code(ROOT_CELL), code(IMPORT_CELL)]
