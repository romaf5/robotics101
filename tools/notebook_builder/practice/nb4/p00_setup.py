"""Practice notebook 4 · setup: what the notebook is, how its tasks, hints and solutions work, the imports, and the
helper the tests use to switch off the package's own version of a task while the learner's function runs."""
from common import setup_cells, code

PART = None

CELLS = setup_cells("Robotics 101 · Practice 4 · Learning to act", r"""
**Coding tasks for Parts 14 to 18**, the companion of `04_learning_to_act.ipynb`. Each task asks for one
function, and the cell under it tests that function. There are no quizzes and no videos here, only code to write,
and more of it than the main notebook's exercises, and harder.

| Part | Tasks | What they practise |
|---|---|---|
| 14. RL for robots | P14.1 to P14.6 | a mirror symmetry, episodes in a batched rollout, squashed actions, PPO's gradient by hand, a collector's λ-returns debugged, holding a command for several steps |
| 15. Sim-to-real | P15.1 to P15.5 | a delay as part of the state, a controller's cliffs computed exactly, a randomiser's bugs, identification by least squares, one gain for every robot |
| 16. Imitation | P16.1 to P16.6 | distance to the demonstrations, demonstrations that show recoveries, how much noise to inject, a DAgger's bugs, teach and repeat, DAgger on a budget of labels |
| 17. Chunking and ACT | P17.1 to P17.5 | checking plans before running them, latency, an ensembler's bugs, ensembling that respects the modes, a conditional VAE |
| 18. Diffusion and flow | P18.1 to P18.6 | $\varepsilon$, $x_0$ and $v$; the DDPM posterior; DDIM with $\eta$; Heun's method; the exact field of a mixture; one step where the teacher needs fifty |
| Mini-projects | M1.1 to M2.2 | two ways round from scratch; random search on a thousand cart-poles, one robot and then a family |

### How the tasks work

* **Difficulty.** ★ warm-up (one idea, a few lines), ★★ standard (an algorithm of the Part, from scratch), ★★★
  hard (a variant the Part did not show, a derivation to check numerically, a failure to diagnose), ★★★★ a
  mini-project that combines the Parts. Within each Part the tasks go from ★ to ★★★.
* **Kind.** *implement* (write it from scratch), *debug* (a broken function with realistic bugs: find them and
  fix them), *extend* (a method of the Part generalised), *derive and verify* (work a formula out on paper, then
  let the tests check it against a simulation or automatic differentiation), *measure* (an experiment whose answer
  is a number).
* **Each task is three cells and a help line.** The statement says what the function receives and returns, in
  which units and shapes. The starter raises `NotImplementedError` until you replace its body. The check cell
  holds the tests, in plain sight: run it after every attempt; it prints `PASS`, or what is wrong, often naming
  the mistake. A debug task's starter holds the broken code behind a first line that you delete.
* **Help, when you ask for it.** Under each check cell, a commented line `# hint('P14.3')`: uncomment it and run
  the cell for the first hint, run it again for the next one. There are two or three per task, from a nudge to
  nearly the recipe; `hint('P14.3', 2)` shows hint 2 again. `solution('P14.3')` prints a reference solution with
  its key line explained. Hints and solutions are stored encoded, so nothing gives itself away by accident.
  Being stuck for ten minutes is part of the exercise; being stuck for an hour is what the hints are for.
* **Every Part stands alone.** Run the setup cells below, then any Part: each starts with a reminder of what its
  main section taught and a cell of imports. The functions of the course package (`r101`) are fair to use as
  tools wherever a task is not about them. Where the package has its own working version of what a task asks
  for, the tests switch it off while your function runs (`switched_off`, defined below), and the statement says so.
* **Some tests train.** A check cell that trains a network or runs a search says so; with the reference solutions
  the slowest takes about forty seconds on the CPU this notebook was built on, and the others a few seconds at most.
  The tests judge the outcome with margins that a correct solution clears whatever its own random draws, and the
  time limits a few of them set leave room for a slower computer than that.

To see every task solved, build the solutions variant: `python tools/notebook_builder/assemble.py 4 --practice
--solutions` writes `04_learning_to_act_practice.solutions.ipynb` beside this notebook (git ignores it) and leaves
this one, your working copy, as it is.
""")

CELLS.append(code(r"""
import contextlib, importlib, inspect, sys
import torch.nn as nn
import torch.nn.functional as F
torch.set_num_threads(2)     # as notebook 4: its networks are small, and two threads are the setting it was built with


@contextlib.contextmanager
def switched_off(names, why):
    '''While the block runs, every function or class named in `names` refuses to be called and raises an
    AssertionError saying `why`: under its name in this notebook and in every module of r101 that has it. A
    dotted name ("torch.autograd.grad", "torch.Tensor.backward") is switched off on its module or class. The
    tests use it so that a task cannot be passed by calling the package's own version of what it asks for.'''
    class Refused:                         # calling it, using an attribute of it, or computing with it, raises
        def __call__(self, *args, **kwargs):
            raise AssertionError(why)

        def __getattr__(self, attribute):
            if attribute.startswith("__"):
                raise AttributeError(f"{attribute}: {why}")
            raise AssertionError(why)
    for op in ("getitem", "iter", "array", "neg", "pos", "abs", "add", "radd", "sub", "rsub", "mul", "rmul", "matmul",
               "rmatmul", "truediv", "rtruediv", "pow", "float", "int", "index"):     # a switched-off array or number
        setattr(Refused, f"__{op}__", Refused.__call__)
    refuse = Refused()
    saved = []                                                  # (owner, name, original), restored afterwards
    for name in names:
        if "." in name:
            parts = name.split(".")
            for cut in range(len(parts) - 1, 0, -1):            # the longest prefix that is a module
                try:
                    owner = importlib.import_module(".".join(parts[:cut]))
                    break
                except ImportError:
                    continue
            for part in parts[cut:-1]:
                owner = getattr(owner, part)
            saved.append((owner, parts[-1], getattr(owner, parts[-1])))
            continue
        if name in globals():
            saved.append((globals(), name, globals()[name]))
        saved += [(module, name, getattr(module, name)) for key, module in list(sys.modules.items())
                  if module is not None and key.split(".")[0] == "r101" and hasattr(module, name)]
    for owner, name, _ in saved:
        if isinstance(owner, dict):
            owner[name] = refuse
        else:
            setattr(owner, name, refuse)
    try:
        yield
    finally:
        for owner, name, original in reversed(saved):
            if isinstance(owner, dict):
                owner[name] = original
            else:
                setattr(owner, name, original)


print("ready: torch.nn as nn, torch.nn.functional as F, switched_off; each Part imports the rest of what it uses")
"""))
