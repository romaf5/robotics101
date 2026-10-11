import base64, os, pathlib, subprocess, sys
import nbformat, pytest
import common, assemble

REPO = pathlib.Path(__file__).resolve().parents[1]
RUN_NB = REPO / "tools" / "notebook_builder" / "run_nb.py"


def test_src_copies_package_source():
    cell = common.src("core", "scaled", "seed_everything")
    assert "def scaled(n, fast=None):" in cell.source and "def seed_everything(seed=0):" in cell.source
    assert cell.metadata["r101_src"] == {"module": "core", "names": ["scaled", "seed_everything"]}


def test_video_cell_has_subtitle_track():
    # A code cell, not Markdown: JupyterLab's Markdown sanitiser strips <track src>, cell outputs are not sanitised.
    c = common.video(3)
    assert c.cell_type == "code" and c.source == "lesson(3)" and c.metadata["companion_video"] == 3
    assert "lesson" in common.IMPORT_CELL.split("from r101.viz import ")[1].splitlines()[0]


def test_quiz_cells_shuffle_but_stay_correct():
    import hashlib
    q, a = common.quiz_cells("t.1", "2+2?", ["3", "4", "5", "6"], "B", "because")
    letter = next(L for L in "ABCD" if hashlib.sha256(f"t.1:{L}".encode()).hexdigest() in q.source)
    opts = eval(q.source.split("\n")[2].rstrip(","))
    assert opts["ABCD".index(letter)] == "4"


def test_setup_cell_finds_root_from_a_subdirectory(tmp_path, monkeypatch):
    cells = common.setup_cells("T", "intro")
    root_cell = cells[1]                                   # [title, root finder, imports]
    sub = assemble.ROOT / "tools"; monkeypatch.chdir(sub)
    ns = {}; exec(root_cell.source, ns); assert ns["ROOT"] == assemble.ROOT
    monkeypatch.chdir(tmp_path)
    with pytest.raises(AssertionError, match="robotics101 folder"):
        exec(root_cell.source, {})


def test_import_cell_orders_viz_before_mujoco():
    s = common.IMPORT_CELL
    assert s.index("from r101.viz import") < s.index("import mujoco\n")
    assert "from dataclasses import dataclass, field" in s


def test_solutions_variant_swaps_starters():
    cells = common.exercise_cells("e", "task", "def f(x):\n    raise NotImplementedError", "def _tests(f): assert f(1) == 1", "def f(x):\n    return x", "f")
    assert base64.b64decode(cells[1].metadata["exercise_solution"]).decode() == "def f(x):\n    return x"


def test_build_twice_is_identical_and_does_not_mutate_sections():
    a, b = assemble.build(1), assemble.build(1)
    assert [(c.source, dict(c.metadata)) for c in a.cells] == [(c.source, dict(c.metadata)) for c in b.cells]
    import nb1.sec00_setup as s0
    assert all("part" not in c.metadata for c in s0.CELLS)


def test_build_tags_parts_and_handles_solutions(monkeypatch, tmp_path):
    import types
    ex = common.exercise_cells("e", "task", "starter", "def _tests(f): pass", "solution_src", "f")
    mod = types.ModuleType("nb1.sec_fake"); mod.CELLS = ex; mod.PART = 7
    monkeypatch.setitem(sys.modules, "nb1.sec_fake", mod)
    monkeypatch.setitem(assemble.NOTEBOOKS, 99, ("99.ipynb", ["nb1.sec_fake"]))
    plain = assemble.build(99)
    assert all(c.metadata["part"] == 7 and "exercise_solution" not in c.metadata for c in plain.cells)
    assert plain.cells[1].source == "starter"
    out = tmp_path / "s.ipynb"
    sol = assemble.build(99, out=out, solutions=True)
    assert sol.cells[1].source == "solution_src" and out.exists()
    assert "exercise_solution" in ex[1].metadata and ex[1].source == "starter"   # module cells untouched


@pytest.mark.parametrize("n", [1])
def test_every_part_has_video_quizzes_and_exercise(n):
    assert n in assemble.NOTEBOOKS
    nb = assemble.build(n)
    parts = {}
    for c in nb.cells:
        p = c.metadata.get("part")
        if p is None: continue
        d = parts.setdefault(p, dict(video=0, quiz=0, ex=0))
        d["video"] += "companion_video" in c.metadata
        d["quiz"] += c.source.startswith("register_quiz(")
        d["ex"] += c.source.startswith("register_exercise(")
    assert parts, "notebook has no Parts"
    for p, d in parts.items():
        assert d["video"] == 1 and d["quiz"] >= 2 and d["ex"] >= 1, (p, d)


def _run_nb(src, dst, *flags):
    env = {k: v for k, v in os.environ.items() if k not in ("R101_FAST", "R101_DEVICE")}
    return subprocess.run([sys.executable, str(RUN_NB), str(src), str(dst), *flags],
                          capture_output=True, text=True, env=env, cwd=src.parent)


def _stdout(nb):
    return "".join(o.get("text", "") for c in nb.cells if c.cell_type == "code" for o in c.outputs)


def test_run_nb_exports_env_and_runs_in_repo_root(tmp_path):
    nb = nbformat.v4.new_notebook()
    nb.cells.append(nbformat.v4.new_code_cell(
        'import os\nprint(os.environ.get("R101_FAST"))\nprint(os.environ.get("R101_DEVICE"))\nprint(os.getcwd())'))
    src, dst = tmp_path / "in.ipynb", tmp_path / "out.ipynb"
    nbformat.write(nb, str(src))
    r = _run_nb(src, dst, "--fast", "--device", "cpu")
    assert r.returncode == 0, r.stdout + r.stderr
    assert _stdout(nbformat.read(str(dst), as_version=4)).split() == ["1", "cpu", str(REPO)]


def test_run_nb_exits_1_but_saves_notebook_on_error(tmp_path):
    nb = nbformat.v4.new_notebook()
    nb.cells.append(nbformat.v4.new_code_cell('raise ValueError("boom")'))
    src, dst = tmp_path / "in.ipynb", tmp_path / "out.ipynb"
    nbformat.write(nb, str(src))
    r = _run_nb(src, dst)
    assert r.returncode == 1, r.stdout + r.stderr
    out = nbformat.read(str(dst), as_version=4)
    assert any(o.output_type == "error" and o.ename == "ValueError" for o in out.cells[0].outputs)
