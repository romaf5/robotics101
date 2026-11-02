"""Practice notebook 5 · setup: what the notebook is, how its tasks, hints and solutions work, and the imports."""
from common import setup_cells, code

PART = None

CELLS = setup_cells("Robotics 101 · Practice 5 · The frontier", r"""
**Coding tasks for Parts 19 to 22**, the companion of `05_the_frontier.ipynb`. Each task asks for one function, and
the cell under it tests that function. There are no quizzes and no videos here, only code to write, and more of
it than the main notebook's exercises, and harder.

| Part | Tasks | What they practise |
|---|---|---|
| 19. Vision-language-action models | P19.1 to P19.6 | reading a token's distribution, quantised commands in a loop, chunks as frequency tokens, which word moves the arm, the velocity a perfect flow head learns, beam search over action tokens |
| 20. World models | P20.1 to P20.5 | a change across the angle's seam, what a latent knows, planning with every member's future, noise against ignorance, two logs that lie |
| 21. Humanoids and whole-body control | P21.1 to P21.6 | the orbital energy, the ZMP with a foot on a step, the G1's push bound in every direction, walking planned backwards with a rolling foot, forces in friction cones, pushes that should fall |
| 22. The map | P22.1 to P22.5 | how many trials, comparing two success rates, LQR's catch on a longer pole, the arithmetic of a TinyVLA decision, an evaluation that lied |
| Mini-projects | M1.1 to M2.2 | a pendulum swung up through a model learned from a few hundred real steps; a humanoid pushed, stepping to a stop |

### How the tasks work

* **Difficulty.** ★ warm-up (one idea, a few lines), ★★ standard (an algorithm of the Part, from scratch), ★★★
  hard (a variant the Part did not show, a derivation to check numerically, a failure to diagnose), ★★★★ a
  mini-project that combines the Parts. Within each Part the tasks go from ★ to ★★★.
* **Kind.** *implement* (write it from scratch), *debug* (a broken function with a realistic bug: find it and
  fix it), *extend* (a method of the Part generalised), *derive and verify* (work a formula out on paper, then
  let the tests check it against a simulation or exact numbers), *measure* (an experiment whose answer is a
  number).
* **Each task is three cells and a help line.** The statement says what the function receives and returns, in
  which units and frames. The starter raises `NotImplementedError` until you replace its body. The check cell
  holds the tests, in plain sight: run it after every attempt; it prints `PASS`, or what is wrong, often naming
  the mistake. A debug task's starter holds the broken code behind a first line that you delete.
* **Help, when you ask for it.** Under each check cell, a commented line `# hint('P19.3')`: uncomment it and run
  the cell for the first hint, run it again for the next one. There are two or three per task, from a nudge to
  nearly the recipe; `hint('P19.3', 2)` shows hint 2 again. `solution('P19.3')` prints a reference solution with
  its key line explained. Hints and solutions are stored encoded, so nothing gives itself away by accident.
  Being stuck for ten minutes is part of the exercise; being stuck for an hour is what the hints are for.
* **Every Part stands alone.** Run the setup cells below, then any Part: each starts with a reminder of what its
  main section taught and a cell of imports. The functions of the course package (`r101`) are fair to use as
  tools wherever a task is not about them, and the statement says which ones are available. Where one function
  of the package would do the task for you, the tests switch it off while your function runs (they replace it, in
  its module and under any name this notebook gave it, with one that refuses), and the statement says so. In the
  same way SciPy is switched off in the two tasks whose algorithm one SciPy call would replace.
* **CPU only, seconds per task.** The tasks that train a network train small ones, with the seeds the statement
  gives, in seconds; the shipped checkpoints of notebook 5 (TinyVLA, the latent model) are loaded, never retrained.
  Most check cells finish within a few seconds on a laptop; the one that learns while it acts (M1.2) takes about
  half a minute, and its limit is two.

To see every task solved, build the solutions variant: `python tools/notebook_builder/assemble.py 5 --practice
--solutions` writes `05_the_frontier_practice.solutions.ipynb` beside this notebook (git ignores it) and leaves this
one, your working copy, as it is.
""")

CELLS.append(code(r"""
import sys
import torch.nn as nn
import torch.nn.functional as F
torch.set_num_threads(min(4, torch.get_num_threads()))   # small networks: a few threads are as fast as many


class switched_off:
    '''`with switched_off(f, g): ...`: while the block runs, each of the package's functions f, g refuses to run. It is
    replaced in its module and under every name this notebook bound to it, so that `from r101... import f` inside
    your function gets the refusal too. The tests use it so that one call to r101 cannot do a task for you.'''

    def __init__(self, *functions):
        self.functions, self.names = functions, sys._getframe(1).f_globals    # the notebook's names

    def __enter__(self):
        self.saved = []
        for f in self.functions:
            known = [name for name, value in self.names.items() if value is f]     # its name in this notebook
            def refuse(*args, _name=known[0] if known else f.__name__, **kwargs):
                raise AssertionError(f"{_name} is switched off while your function runs (the statement says so): "
                                     "write that part yourself")
            for where in (sys.modules[f.__module__].__dict__, self.names):
                for name, value in list(where.items()):
                    if value is f:
                        self.saved.append((where, name, f))
                        where[name] = refuse
        return self

    def __exit__(self, *exc):
        for where, name, f in self.saved:
            where[name] = f
        return False


class no_scipy:
    '''`with no_scipy(): ...`: SciPy refuses while the block runs. An `import scipy...` fails, and every name this
    notebook bound to SciPy (a module, a function, a distribution) refuses to be used. Two tasks whose whole point is
    the algorithm (P21.5, P22.2) use it, and their statements say so.'''

    def __init__(self):
        self.names = sys._getframe(1).f_globals

    @staticmethod
    def _from_scipy(value):
        try:
            name = str(value.__name__ if isinstance(value, type(sys)) else
                       getattr(value, "__module__", None) or type(value).__module__)
        except Exception:
            return False
        return name == "scipy" or name.startswith("scipy.")

    def __enter__(self):
        message = ("SciPy is switched off while your function runs (the statement says so): write the algorithm "
                   "yourself, with NumPy")

        class Refused:
            def __getattr__(self, name):
                raise AssertionError(message)

            def __call__(self, *args, **kwargs):
                raise AssertionError(message)

        self.modules = {name: module for name, module in sys.modules.items()
                        if name == "scipy" or name.startswith("scipy.")}
        for name in list(self.modules) + ["scipy"]:
            sys.modules[name] = None                      # `import scipy...` now raises ImportError
        self.saved = [(name, value) for name, value in list(self.names.items())
                      if not name.startswith("__") and self._from_scipy(value)]
        for name, _ in self.saved:
            self.names[name] = Refused()
        self.message = message
        return self

    def __exit__(self, kind, error, trace):
        sys.modules.pop("scipy", None)
        for name in list(sys.modules):
            if name.startswith("scipy.") and sys.modules[name] is None:
                del sys.modules[name]
        sys.modules.update(self.modules)
        for name, value in self.saved:
            self.names[name] = value
        if kind is not None and issubclass(kind, ImportError) and "scipy" in str(error):
            raise AssertionError(self.message) from None
        return False


print("ready: torch threads", torch.get_num_threads())
"""))
