"""Every registered notebook, in both variants, executes in fast mode on the CPU with no error cell; it has one
check cell per exercise of its sections (at least one if it has a Part), and in the solutions variant every one
prints PASS."""
import importlib, subprocess, sys
import nbformat, pytest
import assemble, common


def _exercise_checks(nb):
    """The check cell of each exercise (common.exercise_cells starts it with register_exercise), one per exercise."""
    return [c for c in nb.cells if c.cell_type == "code" and c.source.startswith("register_exercise(")]


def _text(cell):
    return "".join(o.get("text", "") for o in cell.get("outputs", []))


def _exercises_in_sections(n):
    """(number of exercises, whether the notebook has a Part), counted in the section modules themselves: each
    exercise's starter cell carries its solution in metadata there (assemble.build removes it)."""
    count, has_part = 0, False
    for name in assemble.NOTEBOOKS[n][1]:
        try:
            mod = importlib.import_module(name)
        except ModuleNotFoundError as e:
            if e.name != name:
                raise
            continue                                       # a Part not written yet, as assemble.build skips it
        has_part |= getattr(mod, "PART", None) is not None
        count += sum("exercise_solution" in c.metadata for c in mod.CELLS)
    return count, has_part


def _assert_every_exercise_checked(nb, n_exercises, has_part, solutions):
    checks = _exercise_checks(nb)
    if has_part:
        assert n_exercises >= 1, "a notebook with a Part has at least one exercise"
    assert len(checks) == n_exercises, f"found {len(checks)} exercise check cells for {n_exercises} exercises"
    if solutions:
        failed = [_text(c)[-300:] for c in checks if "PASS - all tests passed" not in _text(c)]
        assert not failed, f"{len(failed)} of {len(checks)} exercises did not pass: {failed}"


def _fake_executed(outputs):
    nb = nbformat.v4.new_notebook()
    for i, out in enumerate(outputs):
        cell = nbformat.v4.new_code_cell(f"register_exercise('x.{i}', '')\ncheck('x.{i}', f, _tests)")
        cell.outputs = [nbformat.v4.new_output("stream", name="stdout", text=out)]
        nb.cells.append(cell)
    return nb


def test_the_exercise_check_cannot_pass_vacuously():
    passing = "[x] PASS - all tests passed.\n"
    _assert_every_exercise_checked(_fake_executed([passing, passing]), 2, True, solutions=True)
    with pytest.raises(AssertionError, match="found 0 exercise check cells for 2 exercises"):
        _assert_every_exercise_checked(_fake_executed([]), 2, True, solutions=True)
    with pytest.raises(AssertionError, match="1 of 2 exercises did not pass"):
        _assert_every_exercise_checked(_fake_executed([passing, "[x] FAIL: no\n"]), 2, True, solutions=True)
    with pytest.raises(AssertionError, match="at least one exercise"):
        _assert_every_exercise_checked(_fake_executed([]), 0, True, solutions=False)
    _assert_every_exercise_checked(_fake_executed([]), 0, False, solutions=False)    # a notebook with no Part yet


def test_exercises_are_counted_from_the_sections_and_match_the_check_cells():
    assert _exercises_in_sections(1) == (6, True)
    for n in assemble.NOTEBOOKS:
        count, has_part = _exercises_in_sections(n)
        assert len(_exercise_checks(assemble.build(n))) == count and (count >= 1 or not has_part), n
    exercise = common.exercise_cells("e", "task", "starter", "def _tests(f): pass", "solution", "f")
    assert sum("exercise_solution" in c.metadata for c in exercise) == 1     # one marked cell per exercise


@pytest.mark.slow
@pytest.mark.parametrize("n", sorted(assemble.NOTEBOOKS))
@pytest.mark.parametrize("solutions", [False, True])
def test_notebook_runs_clean_in_fast_mode_on_cpu(n, solutions, tmp_path):
    src, dst = tmp_path / "nb.ipynb", tmp_path / "out.ipynb"
    assemble.build(n, out=str(src), solutions=solutions)
    r = subprocess.run([sys.executable, str(assemble.ROOT / "tools/notebook_builder/run_nb.py"), str(src), str(dst),
                        "--fast", "--device", "cpu"], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-1000:]
    _assert_every_exercise_checked(nbformat.read(str(dst), as_version=4), *_exercises_in_sections(n), solutions)
