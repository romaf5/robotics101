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


LONG = "a wrong statement that is long enough to matter here"   # 52 characters
TIE = "a second wrong statement, just as long as the first."   # 52 characters too, a different string


def test_quiz_is_refused_when_the_correct_option_is_the_longest():
    with pytest.raises(ValueError, match=r"quiz 'q\.1'.*correct option"):
        common.quiz_cells("q.1", "?", [LONG + " and then some more", LONG, LONG, LONG], "A", "e")
    with pytest.raises(ValueError, match=r"quiz 'q\.2'"):                 # whichever letter is the correct one
        common.quiz_cells("q.2", "?", [LONG, LONG, LONG + " and then some more", LONG], "C", "e")


def test_quiz_is_refused_when_the_correct_option_ties_or_nearly_ties_the_longest():
    assert len(TIE) == len(LONG) and TIE != LONG
    with pytest.raises(ValueError, match=r"q\.3.*\(52 characters\).*longest wrong option \(52\)"):   # a tie
        common.quiz_cells("q.3", "?", [LONG, TIE, LONG[:30], LONG[:30]], "A", "e")
    with pytest.raises(ValueError, match="q.4"):
        common.quiz_cells("q.4", "?", [LONG[:-4], LONG, LONG[:30], LONG[:30]], "A", "e")     # 4 shorter: too close
    assert len(common.quiz_cells("q.5", "?", [LONG[:-6], LONG, LONG[:30], LONG[:30]], "A", "e")) == 2   # 6 shorter


def test_quiz_wrong_options_are_found_by_position_not_identity():
    # The same string object as the correct option, repeated as a wrong one, is still a wrong option of 52 characters.
    with pytest.raises(ValueError, match=r"q\.3b.*\(52 characters\).*longest wrong option \(52\)"):
        common.quiz_cells("q.3b", "?", [LONG, LONG, LONG[:30], LONG[:30]], "A", "e")


def test_quiz_length_rule_boundary_is_exactly_5_characters():
    # "The correct option must be at least 5 characters shorter than the longest wrong option."
    assert len(common.quiz_cells("q.8", "?", [LONG[:-5], LONG, LONG[:30], LONG[:30]], "A", "e")) == 2   # 5 shorter
    with pytest.raises(ValueError, match=r"q\.9.*\(48 characters\) must be at least 5 characters shorter than the "
                                         r"longest wrong option \(52\)"):
        common.quiz_cells("q.9", "?", [LONG[:-4], LONG, LONG[:30], LONG[:30]], "A", "e")     # 4 shorter


def test_normal_and_short_option_quizzes_build():
    assert len(common.quiz_cells("q.6", "?", ["short and right", LONG, LONG[:40], LONG[:45]], "A", "e")) == 2
    assert len(common.quiz_cells("q.7", "2+2?", ["3", "4", "5", "6"], "B", "e")) == 2   # numbers: length is no hint
