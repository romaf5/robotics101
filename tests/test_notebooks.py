"""Every registered notebook, in both variants, executes in fast mode on the CPU with no error cell; it has one
check cell per exercise of its sections (at least one if it has a Part), and in the solutions variant every one
prints PASS."""
import importlib, re, subprocess, sys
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


def _rerun_notebook(n, parts, fast=False):
    """Notebook n run top to bottom on the CPU, then every code cell of `parts` re-run alone, in the namespace Run All
    left (restored before every cell).  Returns (all cells, [(index of the cell re-run, its executed copy)])."""
    import copy, os
    from nbclient import NotebookClient
    nb = assemble.build(n)
    n_first = len(nb.cells)
    targets = [i for p in parts for i, c in enumerate(nb.cells[:n_first])
               if c.cell_type == "code" and c.metadata.get("part") == p]

    def rerun(i):
        c = copy.deepcopy(nb.cells[i])
        c.metadata["rerun_of"] = i
        return c

    restore = "globals().update(_after_run_all)"
    extra = [nbformat.v4.new_code_cell("_after_run_all = dict(globals())")]
    for i in targets:                                    # each cell alone, as if it were the first one re-run
        extra += [nbformat.v4.new_code_cell(restore), rerun(i)]
    nb.cells += extra
    for k, c in enumerate(nb.cells):
        c["id"] = f"cell-{k}"                            # the copies would repeat their originals' ids
    env = {"R101_DEVICE": "cpu", "R101_FAST": "1" if fast else None}      # the kernel inherits them
    old = {key: os.environ.get(key) for key in env}
    for key, value in env.items():
        os.environ.pop(key, None) if value is None else os.environ.update({key: value})
    try:
        NotebookClient(nb, timeout=600, kernel_name="python3", allow_errors=True,
                       resources={"metadata": {"path": str(assemble.ROOT)}},
                       extra_arguments=["--IPKernelApp.log_level=ERROR"]).execute()
    finally:
        for key, value in old.items():
            os.environ.pop(key, None) if value is None else os.environ.update({key: value})
    return nb.cells, [(c.metadata["rerun_of"], c) for c in nb.cells[n_first:] if "rerun_of" in c.metadata]


def _outputs(cell, kind):
    if kind == "text":
        return "".join(o.get("text", "") for o in cell.outputs if o.output_type == "stream")
    return [o.data.get(kind) for o in cell.outputs if "data" in o and kind in o.data]


_TIME = re.compile(r"\d+(?:\.\d+)?(?:e[-+]?\d+)?\s?(?:ms|s|sec|seconds|minutes|min)\b|\d+(?:\.\d+)?\s?x real time")


def _without_times(text):
    """`text` with each time value (a number and its unit, or "N x real time") replaced by "#": the one thing a cell
    that times itself prints differently on every run."""
    return _TIME.sub("#", text)


def test_a_time_is_masked_and_a_count_a_cost_and_a_state_are_not():
    assert _without_times("solved in 1.52 s (3.4x real time)") == "solved in # (#)"
    assert _without_times("12800 model steps in 40 ms") == "12800 model steps in #"
    line = "7 iterations, cost 123.45 -> 6.78e+01, converged True, x = [0.01 -0.2 3.14 0.]; 2 steps, u max 19.9 N"
    assert _without_times(line) == line            # "2 steps" and "19.9 N" are not times


def _assert_cells_can_be_rerun_after_run_all(n, parts, fast=False):
    cells, reruns = _rerun_notebook(n, parts, fast)
    n_code = sum(c.cell_type == "code" and c.metadata.get("part") in parts and "rerun_of" not in c.metadata
                 for c in cells)
    assert n_code > 50 and len(reruns) == n_code
    errors = [(i, o.ename, o.evalue) for i, c in reruns for o in c.outputs if o.output_type == "error"]
    assert not errors, f"re-running cells of Parts {parts} after Run All raised: {errors}"

    def same(i, c, kind):
        a, b = _outputs(c, kind), _outputs(cells[i], kind)
        return _without_times(a) == _without_times(b) if kind == "text" else a == b

    changed = [(i, kind) for i, c in reruns for kind in ("text", "image/png", "text/html")
               if not same(i, c, kind)
               # MuJoCo draws the first frames of a new renderer a few colour levels apart from later ones (GL
               # warm-up), so a clip MuJoCo renders is compared by its printed output and its figures only
               and not (kind == "text/html" and ("render(" in cells[i].source or "record_fps" in cells[i].source))]
    assert not changed, f"re-run cells whose output differs from the first run (cell, output): {changed}"


@pytest.mark.slow
def test_notebook_1_cells_of_earlier_parts_can_be_rerun_after_run_all():
    # A learner goes back after Run All and re-runs a cell of an earlier Part (quiz 1.1 invites exactly that). The
    # static check of the same property is tests/test_cross_part_names.py; this one executes it.
    _assert_cells_can_be_rerun_after_run_all(1, parts=(1, 2, 3))


@pytest.mark.slow
def test_notebook_2_cells_of_every_part_can_be_rerun_after_run_all():
    # As for notebook 1, and for the last Part too: a cell must also survive what the later cells of its own Part
    # did (a MuJoCo state stepped further, a name bound again). Fast mode: the names and the order are the same.
    _assert_cells_can_be_rerun_after_run_all(2, parts=(5, 6, 7, 8, 9), fast=True)
