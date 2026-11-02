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


# ------------------------------------------------------------------------------------------- practice notebooks
def _practice_checks(nb):
    """The check cell of each task of a practice notebook (common.practice_cells tags it), one per task."""
    return [c for c in nb.cells if c.metadata.get("practice", {}).get("role") == "check"]


def _tasks_in_practice_sections(n):
    """The number of tasks of practice notebook n, counted in its section modules (one starter cell per task)."""
    return sum(c.metadata.get("practice", {}).get("role") == "starter"
               for name in assemble.practice_sections(n) for c in importlib.import_module(name).CELLS)


def _assert_every_task_reported(nb, n_tasks, solutions):
    """Every task's check printed PASS (solutions variant) or "not implemented yet" (learner variant)."""
    checks = _practice_checks(nb)
    assert n_tasks >= 1, "a practice notebook has at least one task"
    assert len(checks) == n_tasks, f"found {len(checks)} task check cells for {n_tasks} tasks"
    want = "PASS - all tests passed" if solutions else "not implemented yet"
    off = [(c.metadata["practice"]["task"], _text(c)[-300:]) for c in checks if want not in _text(c)]
    assert not off, f"{len(off)} of {len(checks)} tasks did not print {want!r}: {off}"


def _fake_practice(outputs):
    nb = nbformat.v4.new_notebook()
    for i, out in enumerate(outputs):
        cell = nbformat.v4.new_code_cell(f"check('P1.{i}', f, _tests)")
        cell.metadata["practice"] = {"task": f"P1.{i}", "role": "check"}
        cell.outputs = [nbformat.v4.new_output("stream", name="stdout", text=out)]
        nb.cells.append(cell)
    return nb


def test_the_practice_check_cannot_pass_vacuously():
    passing, todo = "[P1.0] PASS - all tests passed.\n", "[P1.1] not implemented yet. Fill in the cell above.\n"
    _assert_every_task_reported(_fake_practice([passing, passing]), 2, solutions=True)
    _assert_every_task_reported(_fake_practice([todo, todo]), 2, solutions=False)
    with pytest.raises(AssertionError, match="found 1 task check cells for 2 tasks"):
        _assert_every_task_reported(_fake_practice([passing]), 2, solutions=True)
    with pytest.raises(AssertionError, match="1 of 2 tasks did not print 'PASS"):
        _assert_every_task_reported(_fake_practice([passing, "[P1.1] FAIL: no\n"]), 2, solutions=True)
    with pytest.raises(AssertionError, match="1 of 2 tasks did not print 'not implemented yet'"):
        _assert_every_task_reported(_fake_practice([todo, "[P1.1] ERROR: NameError\n"]), 2, solutions=False)
    with pytest.raises(AssertionError, match="at least one task"):
        _assert_every_task_reported(_fake_practice([]), 0, solutions=False)
    assert all(_tasks_in_practice_sections(n) == len(_practice_checks(assemble.build(n, practice=True)))
               for n in assemble.practice_notebooks())


@pytest.mark.slow
@pytest.mark.parametrize("n", assemble.practice_notebooks())
@pytest.mark.parametrize("solutions", [False, True])
def test_practice_notebook_runs_clean_in_fast_mode_on_cpu(n, solutions, tmp_path):
    # The solutions variant passes every task; the learner variant, as committed, reports every task not implemented.
    src, dst = tmp_path / "practice.ipynb", tmp_path / "out.ipynb"
    assemble.build(n, out=str(src), solutions=solutions, practice=True)
    r = subprocess.run([sys.executable, str(assemble.ROOT / "tools/notebook_builder/run_nb.py"), str(src), str(dst),
                        "--fast", "--device", "cpu"], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-1000:]
    _assert_every_task_reported(nbformat.read(str(dst), as_version=4), _tasks_in_practice_sections(n), solutions)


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


# What a cell that reads a clock prints differently on every run: a number with a unit of time ("0.05 s",
# "66 microseconds", "1,200 years"), "N x real time", and the one number Part 10's timing cell prints without its unit
# ("... per call instead of 66").
_TIME = re.compile(r"\d[\d,]*(?:\.\d+)?(?:e[-+]?\d+)?\s?"
                   r"(?:µs|us|ms|microseconds?|sec|seconds?|min|minutes?|hours?|days?|years?|s)\b"
                   r"|\d+(?:\.\d+)?\s?x real time|(?<=instead of )\d+")
_CLOCK = re.compile(r"perf_counter|time\.time\(\)|process_time|Timer\(|timeit")


def _without_times(text):
    """`text` with each time value replaced by "#" and runs of blanks by one (columns are padded to a time's width)."""
    return re.sub(r"[ \t]+", " ", _TIME.sub("#", text))


def _timed_helpers(cells):
    """Names of the functions and classes that code cells define and that read a clock, directly or by calling one of
    the others (Part 22's map_run times every decision; the cells that call it print those times)."""
    import ast
    bodies = {}
    for c in cells:
        if c.cell_type != "code":
            continue
        try:
            tree = ast.parse(c.source)
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                bodies[node.name] = ast.get_source_segment(c.source, node) or ""
    timed = {name for name, body in bodies.items() if _CLOCK.search(body)}
    while True:                                          # a helper that calls a timed helper is timed too
        more = {name for name, body in bodies.items() if name not in timed and _calls(body, timed)}
        if not more:
            return frozenset(timed)
        timed |= more


def _calls(source, names):
    """Whether `source` calls one of `names`."""
    return any(re.search(rf"\b{re.escape(name)}\s*\(", source) for name in names)


def _printed(cell, source, timed=frozenset()):
    """What `cell` printed, as the re-run test compares it: whole, unless `source` reads a clock, directly or through
    one of the notebook's `timed` helpers (_timed_helpers); then its time values are masked and everything else is
    still compared.  (A simulated "settles after 1.2 s" in a cell that reads no clock is a result, and is compared.)"""
    text = _outputs(cell, "text")
    return _without_times(text) if _CLOCK.search(source) or _calls(source, timed) else text


def test_a_time_is_masked_and_a_count_a_cost_and_a_state_are_not():
    assert _without_times("solved in 1.52 s (3.4x real time)") == "solved in # (#)"
    assert _without_times("12800 model steps in 40 ms") == "12800 model steps in #"
    assert _without_times("1,200 years;  8 microseconds per call instead of 66") == "#; # per call instead of #"
    line = "7 iterations, cost 123.45 -> 6.78e+01, converged True, x = [0.01 -0.2 3.14 0.]; 2 steps, u max 19.9 N"
    assert _without_times(line) == line            # "2 steps" and "19.9 N" are not times


def test_only_a_cell_that_reads_a_clock_has_its_times_masked():
    said = lambda text: [nbformat.v4.new_output("stream", text=text)]
    timed = nbformat.v4.new_code_cell("t0 = time.perf_counter()", outputs=said("took 0.31 s, cost 4.2\n"))
    plain = nbformat.v4.new_code_cell("print(settle)", outputs=said("settles after 1.2 s\n"))
    assert _printed(timed, timed.source) == "took #, cost 4.2\n"
    assert _printed(plain, plain.source) == "settles after 1.2 s\n"


def test_a_cell_that_reads_a_clock_through_a_helper_has_its_times_masked_too():
    said = lambda text: [nbformat.v4.new_output("stream", text=text)]
    cells = [nbformat.v4.new_code_cell("def run(x):\n    start = time.perf_counter()\n    return x, time.perf_counter() - start"),
             nbformat.v4.new_code_cell("def trial(x):\n    return run(x)[0]"),          # timed through run
             nbformat.v4.new_code_cell("def plan(x):\n    return 2 * x"),               # reads no clock
             nbformat.v4.new_markdown_cell("run(x) in prose defines nothing")]
    assert _timed_helpers(cells) == {"run", "trial"}
    via_helper = nbformat.v4.new_code_cell("r = trial(3)", outputs=said("held 20 of 20, 12 µs per decision\n"))
    planned = nbformat.v4.new_code_cell("p = plan(3)", outputs=said("held 20 of 20, 12 µs per decision\n"))
    assert _printed(via_helper, via_helper.source, _timed_helpers(cells)) == "held 20 of 20, # per decision\n"
    assert _printed(planned, planned.source, _timed_helpers(cells)) == "held 20 of 20, 12 µs per decision\n"
    named = nbformat.v4.new_code_cell("runs = {}", outputs=said("took 0.31 s\n"))   # "run" without a call: not timed
    assert _printed(named, named.source, _timed_helpers(cells)) == "took 0.31 s\n"


def _nearly_the_same_picture(png_a, png_b, levels=24, share=0.01):
    """Two base64 PNGs of one size in which fewer than `share` of the pixels differ by more than `levels` (of 255) in
    any channel.  MuJoCo draws the first frames of a new renderer a few colour levels apart from later ones (GL
    warm-up: many pixels move by one or two levels), so a figure of rendered frames is never equal byte for byte;
    a robot drawn in another pose moves far more pixels by far more."""
    import base64, io
    import numpy as np
    from PIL import Image
    a, b = (np.asarray(Image.open(io.BytesIO(base64.b64decode(x))).convert("RGB"), dtype=np.int16)
            for x in (png_a, png_b))
    return a.shape == b.shape and float((np.abs(a - b).max(axis=2) > levels).mean()) < share


def test_rendered_pictures_are_compared_with_a_tolerance_for_the_renderers_warm_up():
    import base64, io
    import numpy as np
    from PIL import Image

    def png(array):
        buffer = io.BytesIO()
        Image.fromarray(array).save(buffer, format="PNG")
        return base64.b64encode(buffer.getvalue()).decode()
    rng = np.random.default_rng(0)
    frame = rng.integers(40, 200, (60, 80, 3)).astype(np.uint8)
    warm = (frame.astype(int) + rng.integers(-2, 3, frame.shape)).astype(np.uint8)   # every pixel a level or two off
    moved = frame.copy()
    moved[20:40, 30:50] = 255 - moved[20:40, 30:50]                                  # an object somewhere else
    assert _nearly_the_same_picture(png(frame), png(warm))
    assert not _nearly_the_same_picture(png(frame), png(moved))
    assert not _nearly_the_same_picture(png(frame), png(frame[:, :70]))


# A measurement cell (common.measured: steps per second, milliseconds per call, a figure of them) prints, and may draw,
# what this machine's speed decides, numbers without a unit of time among them. Its printed words are compared with
# every number masked, and the figures it marks as measured by their number; anything else it shows is compared as
# any cell's. The mark is in the cell's own metadata, set in its section file, so no other cell is exempted.
_NUMBER = re.compile(r"\d[\d,]*(?:\.\d+)?(?:e[-+]?\d+)?")
_MEASURED = {"text": "text", "figures": "image/png"}          # what common.measured marks -> the output it covers


def _without_numbers(text):
    """`text` with each number replaced by "#" and runs of blanks by one."""
    return re.sub(r"[ \t]+", " ", _NUMBER.sub("#", text))


def _same_output(first, again, kind, timed=frozenset()):
    """Whether `again`, cell `first` run once more, shows the same output of `kind` ("text", "image/png" or
    "text/html") as `first` did; `timed` names the notebook's helpers that read a clock (_timed_helpers)."""
    if kind in {_MEASURED[what] for what in first.metadata.get("measurement", [])}:
        if kind == "text":
            return _without_numbers(_outputs(again, kind)) == _without_numbers(_outputs(first, kind))
        return len(_outputs(again, kind)) == len(_outputs(first, kind))
    if kind == "text":
        return _printed(again, first.source, timed) == _printed(first, first.source, timed)
    a, b = _outputs(again, kind), _outputs(first, kind)
    if kind == "image/png" and "render(" in first.source:             # a figure that shows frames MuJoCo rendered
        return len(a) == len(b) and all(_nearly_the_same_picture(x, y) for x, y in zip(a, b))
    return a == b


def test_a_measurement_cell_is_compared_by_its_words_and_the_number_of_its_measured_figures():
    def cell(text, figures=1, measured=None):
        outputs = [nbformat.v4.new_output("stream", text=text)] + [
            nbformat.v4.new_output("display_data", data={"image/png": text}) for _ in range(figures)]
        c = nbformat.v4.new_code_cell("t0 = time.perf_counter()\nprint(rate)", outputs=outputs)
        return c if measured is None else common.measured(c, figures=measured)
    with_figure, text_only = cell("256: 48,119 steps/s\n", measured=True), cell("256: 48,119 steps/s\n", measured=False)
    assert with_figure.metadata["measurement"] == ["text", "figures"] and text_only.metadata["measurement"] == ["text"]
    faster = cell("256: 151,304.5 steps/s\n")
    assert _same_output(with_figure, faster, "text") and _same_output(with_figure, faster, "image/png")
    assert not _same_output(with_figure, cell("256: 151,304 steps per second\n"), "text")   # the words still count
    assert not _same_output(with_figure, cell("256: 48,119 steps/s\n", figures=0), "image/png")   # and the figures'
    assert _same_output(text_only, faster, "text") and not _same_output(text_only, faster, "image/png")
    unmarked = cell("256: 48,119 steps/s\n")
    assert not _same_output(unmarked, faster, "text") and not _same_output(unmarked, faster, "image/png")


@pytest.mark.parametrize("n", sorted(assemble.NOTEBOOKS))
def test_a_cell_marked_as_a_measurement_reads_a_clock(n):
    marked = [(i, c) for i, c in enumerate(assemble.build(n).cells) if "measurement" in c.metadata]
    wrong = [i for i, c in marked if not _CLOCK.search(c.source) or not c.metadata["measurement"]
             or not set(c.metadata["measurement"]) <= set(_MEASURED)]
    assert not wrong, f"notebook {n}: cells marked as measurements that read no clock or mark nothing known: {wrong}"


def _assert_cells_can_be_rerun_after_run_all(n, parts, fast=False):
    cells, reruns = _rerun_notebook(n, parts, fast)
    n_code = sum(c.cell_type == "code" and c.metadata.get("part") in parts and "rerun_of" not in c.metadata
                 for c in cells)
    assert n_code > 50 and len(reruns) == n_code
    errors = [(i, o.ename, o.evalue) for i, c in reruns for o in c.outputs if o.output_type == "error"]
    assert not errors, f"re-running cells of Parts {parts} after Run All raised: {errors}"

    timed = _timed_helpers(cells)
    changed = [(i, kind) for i, c in reruns for kind in ("text", "image/png", "text/html")
               if not _same_output(cells[i], c, kind, timed)
               # MuJoCo draws the first frames of a new renderer a few colour levels apart from later ones (GL
               # warm-up), so a clip MuJoCo renders is compared by its printed output and its figures only
               and not (kind == "text/html" and ("render(" in cells[i].source or "record_fps" in cells[i].source))]
    assert not changed, f"re-run cells whose output differs from the first run (cell, output): {changed}"


@pytest.mark.slow
@pytest.mark.parametrize("n, parts, fast", [(1, (1, 2, 3, 4), False), (2, (5, 6, 7, 8, 9), True),
                                            (3, (10, 11, 12, 13), False), (4, (14, 15, 16, 17, 18), True),
                                            (5, (19, 20, 21, 22), True)])
def test_every_code_cell_can_be_rerun_alone_after_run_all(n, parts, fast):
    # A learner goes back after Run All and re-runs one cell (quiz 1.1 invites exactly that): it must not fail, and it
    # must print and draw what it did the first time, whatever the later cells of its own Part and the other Parts
    # did since (a name bound again, a MuJoCo state stepped further, a random generator advanced). The static checks
    # of names are in tests/test_cross_part_names.py; this one executes every code cell of every Part. Notebooks 2,
    # 4 and 5 run in fast mode (the names and the order of their cells are the same, and notebook 2's Panda
    # simulations and notebook 4's and 5's live training are long: re-run in normal mode at their integrations,
    # notebook 4 took 12.5 minutes and notebook 5 12.3 minutes, and both passed). A cell that measures this machine's
    # speed is marked in its section (common.measured); a time printed with its unit is masked in a cell that reads a
    # clock, itself or through a helper another cell defines (_timed_helpers).
    _assert_cells_can_be_rerun_after_run_all(n, parts, fast)
