"""Assemble a notebook from its section modules.
Usage: python assemble.py N [--solutions] [--out PATH]"""
import argparse, base64, copy, importlib, pathlib, sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
for _p in (str(pathlib.Path(__file__).resolve().parent), str(ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import nbformat

NOTEBOOKS = {
    1: ("01_geometry.ipynb", ["nb1.sec00_setup", "nb1.sec01_robot_loop", "nb1.sec02_transforms",
                              "nb1.sec03_fk", "nb1.sec04_ik"]),
}


def build(n, out=None, solutions=False):
    filename, sections = NOTEBOOKS[n]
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
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("n", type=int, choices=sorted(NOTEBOOKS))
    ap.add_argument("--solutions", action="store_true", help="fill in the reference solutions")
    ap.add_argument("--out", default=None, help="output path (default: the notebook's file in the repo root)")
    a = ap.parse_args()
    out = pathlib.Path(a.out) if a.out else ROOT / NOTEBOOKS[a.n][0]
    nb = build(a.n, out, solutions=a.solutions)
    print(f"wrote {out} with {len(nb.cells)} cells")
