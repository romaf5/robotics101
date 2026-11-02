"""Assemble a notebook from its section modules.
Usage: python assemble.py N [--practice] [--solutions] [--out PATH]

--practice builds the notebook's practice companion, 0N_<name>_practice.ipynb, from the files
practice/nbN/p*.py (in the order of their names); --solutions fills in the reference solutions of either.
Without --out, --practice --solutions writes 0N_<name>_practice.solutions.ipynb (git ignores it), never the
learner's working copy of the tasks."""
import argparse, base64, copy, importlib, pathlib, sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
for _p in (str(pathlib.Path(__file__).resolve().parent), str(ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import nbformat

NOTEBOOKS = {
    1: ("01_geometry.ipynb", ["nb1.sec00_setup", "nb1.sec01_robot_loop", "nb1.sec02_transforms",
                              "nb1.sec03_fk", "nb1.sec04_ik"]),
    2: ("02_physics_and_control.ipynb", ["nb2.sec00_setup", "nb2.sec05_dynamics", "nb2.sec06_feedback",
                                         "nb2.sec07_task_space", "nb2.sec08_lqr", "nb2.sec09_mpc"]),
    3: ("03_planning_and_estimation.ipynb", ["nb3.sec00_setup", "nb3.sec10_planning", "nb3.sec11_estimation",
                                             "nb3.sec12_slam", "nb3.sec13_perception"]),
    4: ("04_learning_to_act.ipynb", ["nb4.sec00_setup", "nb4.sec14_rl", "nb4.sec15_sim2real", "nb4.sec16_imitation",
                                     "nb4.sec17_act", "nb4.sec18_diffusion"]),
    5: ("05_the_frontier.ipynb", ["nb5.sec00_setup", "nb5.sec19_vla", "nb5.sec20_world_models",
                                  "nb5.sec21_humanoids", "nb5.sec22_map"]),
}

PRACTICE = pathlib.Path(__file__).resolve().parent / "practice"


def practice_filename(n):
    """The practice notebook of notebook n: 01_geometry.ipynb -> 01_geometry_practice.ipynb."""
    return NOTEBOOKS[n][0].replace(".ipynb", "_practice.ipynb")


def default_output(n, practice=False, solutions=False):
    """The file assemble.py writes without --out: the notebook's own file; for a practice notebook's solutions
    variant 0N_<name>_practice.solutions.ipynb, so that it never replaces the copy the learner works in."""
    if not practice:
        return NOTEBOOKS[n][0]
    return practice_filename(n).replace(".ipynb", ".solutions.ipynb") if solutions else practice_filename(n)


def practice_sections(n):
    """Module names of the sections of practice notebook n, practice/nbN/p*.py in the order of their file names
    (empty while notebook n has no practice notebook)."""
    return [f"practice.nb{n}.{p.stem}" for p in sorted((PRACTICE / f"nb{n}").glob("p*.py"))]


def practice_notebooks():
    """The notebooks that have a practice notebook."""
    return [n for n in sorted(NOTEBOOKS) if practice_sections(n)]


def build(n, out=None, solutions=False, practice=False):
    if practice:
        sections = practice_sections(n)
        if not sections:
            raise ValueError(f"no practice notebook for notebook {n} yet: {PRACTICE / f'nb{n}'} has no p*.py")
    else:
        sections = NOTEBOOKS[n][1]
    nb = nbformat.v4.new_notebook()
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    nb.metadata["language_info"] = {"name": "python"}
    for name in sections:
        try:
            mod = importlib.import_module(name)
        except ModuleNotFoundError as e:
            if e.name != name:          # a real missing dependency inside the section: do not hide it
                raise
            print("skipping missing section", name); continue
        part = getattr(mod, "PART", None)
        for c in mod.CELLS:
            c = copy.deepcopy(c)        # never mutate the module's cells
            if part is not None:
                c.metadata["part"] = part
            if solutions and "exercise_solution" in c.metadata:
                c.source = base64.b64decode(c.metadata["exercise_solution"]).decode()
            c.metadata.pop("exercise_solution", None)
            nb.cells.append(c)
    if out is not None:
        nbformat.write(nb, str(out))
    return nb


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("n", type=int, choices=sorted(NOTEBOOKS))
    ap.add_argument("--practice", action="store_true", help="build the notebook's practice notebook of coding tasks")
    ap.add_argument("--solutions", action="store_true", help="fill in the reference solutions")
    ap.add_argument("--out", default=None, help="output path (default: the notebook's file in the repo root; "
                    "for --practice --solutions, 0N_<name>_practice.solutions.ipynb)")
    a = ap.parse_args()
    if a.practice and not practice_sections(a.n):
        ap.error(f"notebook {a.n} has no practice notebook yet; these do: {practice_notebooks()}")
    out = pathlib.Path(a.out) if a.out else ROOT / default_output(a.n, a.practice, a.solutions)
    nb = build(a.n, out, solutions=a.solutions, practice=a.practice)
    print(f"wrote {out} with {len(nb.cells)} cells")
