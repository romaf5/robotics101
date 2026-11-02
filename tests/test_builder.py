import base64, os, pathlib, subprocess, sys
import nbformat, pytest
import common, assemble

REPO = pathlib.Path(__file__).resolve().parents[1]
RUN_NB = REPO / "tools" / "notebook_builder" / "run_nb.py"


def test_src_copies_package_source():
    cell = common.src("core", "scaled", "seed_everything")
    assert "def scaled(n, fast=None):" in cell.source and "def seed_everything(seed=0):" in cell.source
    assert cell.metadata["r101_src"] == {"module": "core", "names": ["scaled", "seed_everything"]}


def test_video_cell_calls_lesson():
    # A code cell, not Markdown: JupyterLab's Markdown sanitiser strips <track src>, cell outputs are not sanitised.
    c = common.video(3)
    assert c.cell_type == "code" and c.source == "lesson(3)" and c.metadata["companion_video"] == 3
    assert "lesson" in common.IMPORT_CELL.split("from r101.viz import ")[1].splitlines()[0]


def _register_quiz_args(source):
    """The literal arguments of the register_quiz(...) call in a quiz cell, however the call is laid out."""
    import ast
    call = next(n for n in ast.walk(ast.parse(source))
                if isinstance(n, ast.Call) and getattr(n.func, "id", None) == "register_quiz")
    return [ast.literal_eval(a) for a in call.args]


def test_quiz_cells_shuffle_but_stay_correct():
    import hashlib
    options = ["3", "4", "5", "6, with a comma,\nand a line break"]       # nothing in an option may confuse the test
    for qid in ("t.1", "t.2", "t.3"):
        q, a = common.quiz_cells(qid, "2+2?", options, "B", "because")
        _, question, opts, answer_hash, _ = _register_quiz_args(q.source)
        assert question == "2+2?" and sorted(opts) == sorted(options)
        letter = next(L for L in "ABCD" if hashlib.sha256(f"{qid}:{L}".encode()).hexdigest() == answer_hash)
        assert opts["ABCD".index(letter)] == "4"


def test_src_names_the_module_the_name_and_what_is_there():
    with pytest.raises(AttributeError, match=r"r101\.geometry has no 'rot3'.*rot2.*rotx"):
        common.src("geometry", "rot2", "rot3")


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


def test_import_cell_never_installs_anything():
    s = common.IMPORT_CELL
    assert "pip" not in s and "subprocess" not in s and "check_call" not in s


def test_import_cell_on_the_wrong_kernel_says_which_kernel_to_choose(monkeypatch, capsys):
    # A kernel without the course's packages (VS Code or JupyterLab on another Python): plain instructions, then one
    # short error that stops Run All, and nothing installed.
    import importlib.util, subprocess
    real = importlib.util.find_spec
    monkeypatch.setattr(importlib.util, "find_spec", lambda name, *a: None if name in ("torch", "mujoco") else real(name, *a))
    monkeypatch.setattr(subprocess, "check_call", lambda *a, **k: pytest.fail("the import cell tried to install"))
    with pytest.raises(ModuleNotFoundError) as error:
        exec(common.IMPORT_CELL, {})
    out = capsys.readouterr().out
    assert "torch, mujoco" in out and sys.executable in out
    for words in ("kernel", ".venv", "JupyterLab", "VS Code", "python -m r101.doctor"):
        assert words in out, words
    assert len(out.strip().splitlines()) <= 6
    assert "kernel" in str(error.value) and len(str(error.value)) < 120


MPS_FALLBACK = 'os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")'


@pytest.mark.parametrize("n", sorted(assemble.NOTEBOOKS))
def test_every_notebook_sets_the_mps_fallback_before_it_first_imports_torch(n):
    # PyTorch reads PYTORCH_ENABLE_MPS_FALLBACK when it loads, so the line must run before the first `import torch`.
    lines = [line.strip() for c in assemble.build(n).cells if c.cell_type == "code" for line in c.source.splitlines()]
    first_torch = next(i for i, line in enumerate(lines) if line.startswith(("import torch", "from torch")))
    assert MPS_FALLBACK in lines, f"notebook {n} never sets PYTORCH_ENABLE_MPS_FALLBACK"
    assert lines.index(MPS_FALLBACK) < first_torch, f"notebook {n} imports torch before it sets the MPS fallback"


def test_solutions_variant_swaps_starters():
    cells = common.exercise_cells("e", "task", "def f(x):\n    raise NotImplementedError", "def _tests(f): assert f(1) == 1", "def f(x):\n    return x", "f")
    assert base64.b64decode(cells[1].metadata["exercise_solution"]).decode() == "def f(x):\n    return x"


def test_build_twice_is_identical_and_does_not_mutate_sections():
    a, b = assemble.build(1), assemble.build(1)
    assert [(c.source, dict(c.metadata)) for c in a.cells] == [(c.source, dict(c.metadata)) for c in b.cells]
    import nb1.sec00_setup as s0
    assert all("part" not in c.metadata for c in s0.CELLS)


@pytest.mark.parametrize("n", sorted(assemble.NOTEBOOKS))
def test_committed_notebook_is_a_fresh_assembly_of_its_sections(n):
    """The executed notebook in the repository is what its section files build today: the same cells, sources and
    metadata (apart from the execution timings nbclient adds). After editing a section, assemble and execute the
    notebook again (README, "Regenerating notebooks, videos and checkpoints")."""
    name = assemble.NOTEBOOKS[n][0]
    committed, fresh = nbformat.read(REPO / name, as_version=4).cells, assemble.build(n).cells
    counts = (len(committed), len(fresh))
    assert counts[0] == counts[1], f"{name} has {counts[0]} cells, its sections build {counts[1]}: rebuild it"
    differ = [i for i, (c, f) in enumerate(zip(committed, fresh))
              if c.cell_type != f.cell_type or c.source != f.source
              or {k: v for k, v in c.metadata.items() if k != "execution"} != dict(f.metadata)]
    assert not differ, f"{name}: cells that differ from a fresh assembly: {differ}; rebuild it"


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


def _fake_section(monkeypatch, name, part, cells):
    import types
    mod = types.ModuleType(name); mod.CELLS = cells; mod.PART = part
    monkeypatch.setitem(sys.modules, name, mod)


def test_part_contract_skips_only_notebooks_without_parts(monkeypatch):
    quiz = common.quiz_cells("f.1", "q?", ["a", "b", "c", "d"], "A", "e")
    monkeypatch.setitem(assemble.NOTEBOOKS, 98, ("98.ipynb", ["nb1.sec00_setup", "nb1.sec98_not_written"]))
    with pytest.raises(pytest.skip.Exception, match="notebook 98 has no Part yet"):
        _check_part_contract(98)
    _fake_section(monkeypatch, "nb1.sec97_thin", 97, [common.video(97), *quiz])     # one quiz, no exercise
    monkeypatch.setitem(assemble.NOTEBOOKS, 97, ("97.ipynb", ["nb1.sec00_setup", "nb1.sec97_thin",
                                                              "nb1.sec97_not_written"]))
    with pytest.raises(AssertionError):
        _check_part_contract(97)
    _fake_section(monkeypatch, "nb1.sec96_untagged", None, [common.video(96)])     # a Part section without PART
    monkeypatch.setitem(assemble.NOTEBOOKS, 96, ("96.ipynb", ["nb1.sec00_setup", "nb1.sec96_untagged"]))
    with pytest.raises(AssertionError, match="no Parts"):
        _check_part_contract(96)
    _check_part_contract(1)                     # notebook 1 has Parts: checked, not skipped


@pytest.mark.parametrize("n", [2, 3, 4, 5])
def test_notebook_shells_open_with_setup_and_earlier_imports(n):
    cells = assemble.build(n).cells
    assert cells[0].source.startswith(f"# Robotics 101 · Notebook {n} · ") and "| Part | What you build |" in cells[0].source
    assert "from r101.geometry import *\nfrom r101.kinematics import *" in cells[3].source
    if n in (4, 5):   # the setup section ends with the TRAIN cell (the Parts' cells follow it and carry a "part" tag)
        setup = [c for c in cells if c.metadata.get("part") is None]
        assert setup[-1].source.startswith('TRAIN = os.environ.get("R101_TRAIN", "0") == "1"')


@pytest.mark.parametrize("n", sorted(assemble.NOTEBOOKS))
def test_every_part_has_video_quizzes_and_exercise(n):
    _check_part_contract(n)


def _section_exists(name):
    import importlib.util
    return name in sys.modules or importlib.util.find_spec(name) is not None


def _check_part_contract(n):
    """Every Part of notebook n has one video cell, two quizzes and an exercise.  Skipped while none of the
    notebook's Part sections (everything but its setup section) has been written."""
    assert n in assemble.NOTEBOOKS
    if not any(_section_exists(s) for s in assemble.NOTEBOOKS[n][1] if not s.endswith(".sec00_setup")):
        pytest.skip(f"notebook {n} has no Part yet")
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
    # The kernel's "running over TCP without encryption" warning is noise for a learner following the README.
    assert "without encryption" not in r.stderr, r.stderr


def test_run_nb_exits_1_but_saves_notebook_on_error(tmp_path):
    nb = nbformat.v4.new_notebook()
    nb.cells.append(nbformat.v4.new_code_cell('raise ValueError("boom")'))
    src, dst = tmp_path / "in.ipynb", tmp_path / "out.ipynb"
    nbformat.write(nb, str(src))
    r = _run_nb(src, dst)
    assert r.returncode == 1, r.stdout + r.stderr
    assert "--- ERROR in cell 0: ValueError: boom" in r.stdout and ", 1 errors, saved " in r.stdout, r.stdout
    out = nbformat.read(str(dst), as_version=4)
    assert any(o.output_type == "error" and o.ename == "ValueError" for o in out.cells[0].outputs)


def test_run_nb_saves_what_ran_and_exits_1_when_the_kernel_dies(tmp_path):
    nb = nbformat.v4.new_notebook()
    nb.cells += [nbformat.v4.new_code_cell('print("before")'), nbformat.v4.new_code_cell("import os; os._exit(1)"),
                 nbformat.v4.new_code_cell('print("never")')]
    src, dst = tmp_path / "in.ipynb", tmp_path / "out.ipynb"
    nbformat.write(nb, str(src))
    r = _run_nb(src, dst)
    assert r.returncode == 1, r.stdout + r.stderr
    assert "execution stopped" in r.stdout and "DeadKernelError" in r.stdout and "saved" in r.stdout, r.stdout
    out = nbformat.read(str(dst), as_version=4)
    assert _stdout(out).split() == ["before"]


def test_quiz_shuffle_picks_another_order_and_the_default_order_is_unchanged():
    # The rules a quiz must meet (lengths, letters, explanations) are checked on the assembled notebooks in
    # tests/test_quizzes.py; quiz_cells itself only builds the cells.
    options = ["the right one, long enough to count", "a wrong one, long enough to count too",
               "another wrong one of that size", "and a last wrong one of that size"]
    shown = lambda cells: cells[0].source.split("\n")[2]             # the line that holds the options as displayed
    quiz = lambda **kw: common.quiz_cells("q.5", "?", options, "A", "e", **kw)
    assert shown(quiz()) == shown(quiz(shuffle=0)) and len(quiz()) == 2
    assert len({shown(quiz(shuffle=n)) for n in range(6)}) > 2       # a way out when one letter is keyed too often
    assert len(common.quiz_cells("q.7", "2+2?", ["3", "4", "5", "6"], "B", "e")) == 2


# ------------------------------------------------------------------------------------------- practice notebooks
def _practice_task(**kw):
    args = dict(tid="P1.3", title="A task", stars=2, kind="debug", task="Do the thing.",
                starter="def f(x):\n    raise NotImplementedError",
                tests="def _tests(f):\n    assert f(1) == 1, 'f(1) should be 1'",
                hints=["first nudge", "nearly the recipe"],
                solution="def f(x):\n    return x          # the key line, explained", fn_name="f")
    args.update(kw)
    return common.practice_cells(**args)


def _call_args(source, name):
    import ast
    call = next(n for n in ast.walk(ast.parse(source)) if isinstance(n, ast.Call) and getattr(n.func, "id", None) == name)
    return [ast.literal_eval(a) for a in call.args]


def test_practice_cells_are_statement_starter_check_and_help():
    cells = _practice_task()
    assert [c.cell_type for c in cells] == ["markdown", "code", "code", "code"]
    statement, starter, check, help_cell = cells
    assert "P1.3" in statement.source and "A task" in statement.source and "★★" in statement.source
    assert "★★★" not in statement.source and "debug" in statement.source and "Do the thing." in statement.source
    assert starter.source == "def f(x):\n    raise NotImplementedError"
    assert base64.b64decode(starter.metadata["exercise_solution"]).decode().startswith("def f(x):\n    return x")
    # The check cell: solution and hints encoded, tests visible, then the check itself.
    tid, sol = _call_args(check.source, "register_exercise")
    tid2, hints = _call_args(check.source, "register_hints")
    assert tid == tid2 == "P1.3" and base64.b64decode(sol).decode().startswith("def f(x):")
    assert [base64.b64decode(h).decode() for h in hints] == ["first nudge", "nearly the recipe"]
    assert "def _tests(f):" in check.source and check.source.rstrip().endswith("check('P1.3', f, _tests)")
    for text in ("first nudge", "nearly the recipe", "return x"):
        assert text not in check.source and text not in help_cell.source
    # The help cell runs nothing as built: every line is a comment that names the calls.
    assert all(line.startswith("#") for line in help_cell.source.splitlines())
    assert "hint('P1.3')" in help_cell.source and "solution('P1.3')" in help_cell.source
    assert all(c.metadata["practice"]["task"] == "P1.3" for c in cells)
    assert [c.metadata["practice"]["role"] for c in cells] == ["statement", "starter", "check", "help"]
    assert cells[0].metadata["practice"]["stars"] == 2 and cells[0].metadata["practice"]["kind"] == "debug"


@pytest.mark.parametrize("bad, match", [
    (dict(stars=5), "stars"), (dict(stars=0), "stars"), (dict(kind="puzzle"), "kind"),
    (dict(hints=["only one"]), "two or three hints"), (dict(hints=["a", "b", "c", "d"]), "two or three hints"),
    (dict(starter="def f(x):\n    pass"), "NotImplementedError"),
    (dict(solution="def g(x):\n    return x  # g"), "def f"),
    (dict(solution="def f(x):\n    return x"), "comment"),
    (dict(tests="def check_it(f):\n    pass"), "_tests"),
    (dict(tid="1.3"), "id"),
])
def test_practice_cells_refuse_a_task_that_breaks_the_rules(bad, match):
    with pytest.raises(ValueError, match=match):
        _practice_task(**bad)


def test_practice_task_ids_have_the_two_shapes():
    for tid in ("P1.3", "P12.6", "M1.2"):
        _practice_task(tid=tid)


def test_practice_notebook_is_named_after_its_main_notebook():
    assert assemble.practice_filename(1) == "01_geometry_practice.ipynb"
    assert assemble.practice_filename(3) == "03_planning_and_estimation_practice.ipynb"
    assert 1 in assemble.practice_notebooks()
    assert all(name.startswith("practice.nb1.p") for name in assemble.practice_sections(1))
    assert assemble.practice_sections(1) == sorted(assemble.practice_sections(1))


def test_build_practice_swaps_starters_only_in_the_solutions_variant(monkeypatch, tmp_path):
    task = _practice_task()
    _fake_section(monkeypatch, "practice.nb99.p01_fake", 1, task)
    monkeypatch.setitem(assemble.NOTEBOOKS, 99, ("99_fake.ipynb", []))
    monkeypatch.setattr(assemble, "practice_sections", lambda n: ["practice.nb99.p01_fake"] if n == 99 else [])
    plain = assemble.build(99, practice=True)
    assert plain.cells[1].source == "def f(x):\n    raise NotImplementedError"
    assert all("exercise_solution" not in c.metadata and c.metadata["part"] == 1 for c in plain.cells)
    out = tmp_path / "p.ipynb"
    sol = assemble.build(99, out=out, solutions=True, practice=True)
    assert sol.cells[1].source.startswith("def f(x):\n    return x") and out.exists()
    assert task[1].source.startswith("def f(x):\n    raise")              # module cells untouched
    with pytest.raises(ValueError, match="no practice notebook"):
        assemble.build(98, practice=True)


def test_assemble_command_line_writes_the_practice_notebook(tmp_path):
    out = tmp_path / "practice.ipynb"
    r = subprocess.run([sys.executable, str(REPO / "tools/notebook_builder/assemble.py"), "1", "--practice",
                        "--out", str(out)], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    nb = nbformat.read(str(out), as_version=4)
    assert any(c.metadata.get("practice", {}).get("role") == "starter" for c in nb.cells)
    assert f"wrote {out} with {len(nb.cells)} cells" in r.stdout


def test_the_solutions_variant_of_a_practice_notebook_never_replaces_the_learners_copy():
    # Without --out, `assemble.py 1 --practice --solutions` writes a file git ignores, not 01_geometry_practice.ipynb.
    import fnmatch
    assert assemble.default_output(1, practice=True) == "01_geometry_practice.ipynb"
    assert assemble.default_output(1, practice=True, solutions=True) == "01_geometry_practice.solutions.ipynb"
    assert assemble.default_output(1) == assemble.default_output(1, solutions=True) == "01_geometry.ipynb"  # as before
    ignored = [line.strip() for line in (REPO / ".gitignore").read_text().splitlines()]
    assert any(fnmatch.fnmatch("01_geometry_practice.solutions.ipynb", pattern) for pattern in ignored)
    r = subprocess.run([sys.executable, str(REPO / "tools/notebook_builder/assemble.py"), "--help"],
                       capture_output=True, text=True)
    assert "practice.solutions.ipynb" in " ".join(r.stdout.split())
