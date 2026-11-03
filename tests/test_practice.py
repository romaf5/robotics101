"""The practice notebooks (tools/notebook_builder/practice/nbN/): every task has its hints and its solution, hidden;
task ids are unique; each Part has five or six tasks that go from easy to hard and mix kinds; and the committed
notebook is the learner variant of the sources, executed.  tests/test_notebooks.py executes both variants."""
import ast, base64, re
import nbformat, pytest
import assemble, common

PRACTICE = assemble.practice_notebooks()


def _call(source, name):
    """The literal arguments of the first call of `name` in a cell's source."""
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Call) and getattr(node.func, "id", None) == name:
            return [ast.literal_eval(a) if not isinstance(a, ast.Name) else a.id for a in node.args]
    return None


def _dec(b64):
    return base64.b64decode(b64).decode()


def tasks(nb):
    """{task id: dict(cells by role, stars, kind, part, solution, hints, fn)} for every task of a notebook."""
    found = {}
    for c in nb.cells:
        meta = c.metadata.get("practice")
        if meta is None:
            continue
        t = found.setdefault(meta["task"], dict(stars=meta["stars"], kind=meta["kind"], part=c.metadata.get("part"),
                                                 cells={}))
        assert meta["role"] not in t["cells"], f"task {meta['task']} has two {meta['role']} cells: ids must be unique"
        t["cells"][meta["role"]] = c
    for tid, t in found.items():
        check = t["cells"]["check"].source
        _, solution = _call(check, "register_exercise")
        _, hints = _call(check, "register_hints")
        checked_id, fn, tests = _call(check, "check")
        assert checked_id == tid and tests == "_tests", (tid, checked_id, tests)
        t.update(solution=_dec(solution), hints=[_dec(h) for h in hints], fn=fn)
    return found


def _ids_in_order(nb):
    return [c.metadata["practice"]["task"] for c in nb.cells if c.metadata.get("practice", {}).get("role") == "check"]


def test_tasks_are_read_back_from_the_cells_a_learner_sees():
    cells = common.practice_cells("P2.1", "t", 1, "measure", "task", "def f():\n    raise NotImplementedError",
                                  "def _tests(f):\n    pass", ["a nudge", "a recipe"], "def f():\n    return 1  # one", "f")
    nb = nbformat.v4.new_notebook()
    nb.cells = cells
    t = tasks(nb)["P2.1"]
    assert t["hints"] == ["a nudge", "a recipe"] and t["solution"] == "def f():\n    return 1  # one" and t["fn"] == "f"
    assert t["stars"] == 1 and t["kind"] == "measure" and set(t["cells"]) == {"statement", "starter", "check", "help"}


@pytest.mark.parametrize("n", PRACTICE)
def test_every_task_has_two_or_three_hints_and_a_solution_that_defines_its_function(n):
    for tid, t in tasks(assemble.build(n, practice=True)).items():
        assert set(t["cells"]) == {"statement", "starter", "check", "help"}, (tid, set(t["cells"]))
        assert 2 <= len(t["hints"]) <= 3 and all(len(h) > 20 for h in t["hints"]), tid
        assert re.search(rf"^def {t['fn']}\(", t["solution"], re.M), f"{tid}: the solution does not define {t['fn']}"
        assert re.search(rf"^def {t['fn']}\(", t["cells"]["starter"].source, re.M), tid
        assert "raise NotImplementedError" in t["cells"]["starter"].source, tid


@pytest.mark.parametrize("n", PRACTICE)
def test_task_ids_are_unique_well_formed_and_not_those_of_the_main_exercises(n):
    nb = assemble.build(n, practice=True)
    ids = _ids_in_order(nb)
    assert len(ids) == len(set(ids)), [i for i in ids if ids.count(i) > 1]
    main = {_call(c.source, "register_exercise")[0] for c in assemble.build(n).cells
            if c.cell_type == "code" and c.source.startswith("register_exercise(")}
    assert not set(ids) & main
    for tid, t in tasks(nb).items():
        if t["part"] == "M":
            assert re.fullmatch(r"M\d+\.\d+", tid), tid
        else:
            assert re.fullmatch(rf"P{t['part']}\.\d+", tid), f"{tid} sits in Part {t['part']}"
    starter_names = [t["fn"] for t in tasks(nb).values()]
    assert len(starter_names) == len(set(starter_names)), "two tasks ask for a function of the same name"


@pytest.mark.parametrize("n", PRACTICE)
def test_each_part_has_five_or_six_tasks_from_easy_to_hard_of_mixed_kinds(n):
    nb = assemble.build(n, practice=True)
    by_part = {}
    for tid in _ids_in_order(nb):
        t = tasks(nb)[tid]
        by_part.setdefault(t["part"], []).append((tid, t["stars"], t["kind"]))
    projects = by_part.pop("M", [])
    assert by_part, "no Part has tasks"
    for part, items in by_part.items():
        stars = [s for _, s, _ in items]
        assert 5 <= len(items) <= 6, f"Part {part} has {len(items)} tasks"
        assert stars == sorted(stars) and stars[0] == 1 and stars[-1] == 3, f"Part {part}: stars {stars}"
        assert [tid for tid, _, _ in items] == [f"P{part}.{k}" for k in range(1, len(items) + 1)], items
        assert len({kind for _, _, kind in items}) >= 3, f"Part {part} mixes too few kinds: {items}"
    assert projects and all(s == 4 for _, s, _ in projects), "one or two mini-projects of ★★★★"
    assert 1 <= len({tid.split(".")[0] for tid, _, _ in projects}) <= 2
    kinds = {kind for items in by_part.values() for _, _, kind in items}
    assert kinds == set(common.PRACTICE_KINDS), f"kinds never used: {set(common.PRACTICE_KINDS) - kinds}"


@pytest.mark.parametrize("n", PRACTICE)
def test_each_part_opens_with_a_reminder_that_points_to_its_main_section(n):
    nb, main = assemble.build(n, practice=True), assemble.NOTEBOOKS[n][0]
    first = {}
    for c in nb.cells:
        first.setdefault(c.metadata.get("part"), c)
    for part, c in first.items():
        if part is None:
            continue
        assert c.cell_type == "markdown" and main in c.source, f"Part {part} does not open with a pointer to {main}"
        if part != "M":
            assert f"Part {part}" in c.source


def _visible_text(nb):
    """Everything a learner can read in a notebook without running a hint or solution: sources and outputs."""
    parts = []
    for c in nb.cells:
        parts.append(c.source)
        for o in c.get("outputs", []):
            parts.append(o.get("text", "") if isinstance(o.get("text", ""), str) else "".join(o["text"]))
            for value in o.get("data", {}).values():
                parts.append(value if isinstance(value, str) else str(value))
    return "\n".join(parts)


def _flat(text):
    """Text with every run of white space (newlines included) made one space, in lower case: a hint reflowed into
    another cell, a sentence of it quoted after a colon, or a line of code re-indented, reads the same."""
    return " ".join(text.split()).lower()


def _hidden_lines(t):
    """The lines of a task's solution that its starter does not already show, long enough to give something away:
    each whole, and its code without the comment at its end (white space flattened)."""
    starter = t["cells"]["starter"].source.splitlines()
    shown = {_flat(line) for line in starter} | {_flat(line.split("  #")[0]) for line in starter}
    lines = set()
    for line in t["solution"].splitlines():
        for part in (_flat(line), _flat(line.split("  #")[0])):
            if len(part) >= 30 and part not in shown:
                lines.add(part)
    return sorted(lines)


def _hint_sentences(h):
    """The sentences of a hint long enough to give something away, white space flattened."""
    return [s for s in re.split(r"(?<=[.;:?!])\s+", _flat(h)) if len(s) >= 40]


def _assert_nothing_readable(nb, all_tasks, where):
    text = _flat(_visible_text(nb))
    for tid, t in all_tasks.items():
        for k, h in enumerate(t["hints"], 1):
            assert _flat(h) not in text, f"{where}: hint {k} of {tid} is readable in plain text"
            for sentence in _hint_sentences(h):
                assert sentence not in text, f"{where}: a sentence of hint {k} of {tid} is readable: {sentence!r}"
        assert _flat(t["solution"]) not in text, f"{where}: the solution of {tid} is readable in plain text"
        for line in _hidden_lines(t):
            assert line not in text, f"{where}: a line of the solution of {tid} is readable in plain text: {line!r}"


@pytest.mark.parametrize("n", PRACTICE)
def test_no_hint_or_solution_is_readable_in_plain_text(n):
    nb = assemble.build(n, practice=True)
    all_tasks = tasks(nb)
    _assert_nothing_readable(nb, all_tasks, "the learner variant")
    committed = assemble.ROOT / assemble.practice_filename(n)
    _assert_nothing_readable(nbformat.read(str(committed), as_version=4), all_tasks, committed.name)


def test_a_solution_line_shown_anywhere_in_the_notebook_is_found():
    cells = common.practice_cells("P1.1", "t", 1, "implement", "Use `x = np.cumsum(angles_of_the_links)`.",
                                  "def f():\n    raise NotImplementedError", "def _tests(f):\n    pass",
                                  ["first hint of this task", "second hint of this task"],
                                  "def f():\n    x = np.cumsum(angles_of_the_links)   # the angles add up\n    return x", "f")
    nb = nbformat.v4.new_notebook(cells=cells)
    with pytest.raises(AssertionError, match="a line of the solution of P1.1"):
        _assert_nothing_readable(nb, tasks(nb), "test")
    nb.cells[0].source = "Use the running sum of the angles."
    _assert_nothing_readable(nb, tasks(nb), "test")
    nb.cells.append(nbformat.v4.new_code_cell("print('first hint of this task')"))
    with pytest.raises(AssertionError, match="hint 1 of P1.1"):
        _assert_nothing_readable(nb, tasks(nb), "test")


def test_a_hint_or_a_solution_line_reflowed_into_another_cell_is_found():
    # Copied text rarely keeps its line breaks: a hint pasted as one line, or one sentence of it, is still a leak.
    hint = ("The four neighbours of a cell are one step up, down, left and right.\nThe `% n` glues the edges of\n"
            "the square together, so the grid becomes a torus.")
    cells = common.practice_cells("P1.1", "t", 1, "implement", "Count the regions.",
                                  "def f():\n    raise NotImplementedError", "def _tests(f):\n    pass",
                                  [hint, "second hint of this task"],
                                  "def f():\n    for a, b in ((i - 1) % n, j), ((i + 1) % n, j):   # the four cells\n"
                                  "        pass", "f")
    nb = nbformat.v4.new_notebook(cells=cells)
    _assert_nothing_readable(nb, tasks(nb), "test")
    nb.cells.append(nbformat.v4.new_markdown_cell(" ".join(hint.split())))       # the whole hint, as one line
    with pytest.raises(AssertionError, match="hint 1 of P1.1"):
        _assert_nothing_readable(nb, tasks(nb), "test")
    nb.cells[-1].source = "Remember: the `% n` glues the edges of the\nsquare together, so the grid becomes a torus."
    with pytest.raises(AssertionError, match="a sentence of hint 1 of P1.1"):
        _assert_nothing_readable(nb, tasks(nb), "test")
    nb.cells[-1].source = "for a, b in ((i - 1) % n,   j),\n    ((i + 1) % n, j):"            # re-indented code
    with pytest.raises(AssertionError, match="a line of the solution of P1.1"):
        _assert_nothing_readable(nb, tasks(nb), "test")


def test_practice_4_switches_the_package_off_and_back_on():
    # Practice notebook 4's setup defines switched_off, which its tests use so that a task cannot be passed by
    # calling the package's own version of it: the name refuses inside the block, in the notebook's namespace, on
    # every module of r101 that has it and, for a dotted name, on its module or class; everything is restored after.
    import torch
    import r101.learn.ppo as ppo
    setup = next(c.source for c in assemble.build(4, practice=True).cells
                 if c.cell_type == "code" and "def switched_off" in c.source)
    space = {"torch": torch}
    exec(setup, space)
    space["gae"] = ppo.gae
    gae, backward = ppo.gae, torch.Tensor.backward
    with space["switched_off"](["gae", "torch.Tensor.backward", "not_defined_anywhere"], "off in this task"):
        with pytest.raises(AssertionError, match="off in this task"):
            space["gae"]()
        with pytest.raises(AssertionError, match="off in this task"):
            ppo.gae()
        from r101.learn.ppo import gae as imported_inside
        with pytest.raises(AssertionError, match="off in this task"):
            imported_inside()
        with pytest.raises(AssertionError, match="off in this task"):
            torch.ones(1, requires_grad=True).sum().backward()
    assert ppo.gae is gae and space["gae"] is gae and torch.Tensor.backward is backward
    with pytest.raises(ValueError):
        with space["switched_off"](["gae"], "off"):
            raise ValueError("an error inside the block")
    assert ppo.gae is gae, "restored even when the block raises"
    # an object switched off refuses its attributes too (autograd's engine is reached through one), but not the
    # dunders that introspection asks for
    from torch.autograd.variable import Variable
    engine = Variable._execution_engine
    with space["switched_off"](["torch.autograd.variable.Variable._execution_engine"], "off in this task"):
        with pytest.raises(AssertionError, match="off in this task"):
            Variable._execution_engine.run_backward
        assert not hasattr(Variable._execution_engine, "__wrapped__")
    assert Variable._execution_engine is engine
    # and a switched-off value (an array of gains, say) refuses to be indexed or computed with
    space["K_NOM"] = [1.0, 2.0]
    with space["switched_off"](["K_NOM"], "off in this task"):
        with pytest.raises(AssertionError, match="off in this task"):
            space["K_NOM"][0]
        with pytest.raises(AssertionError, match="off in this task"):
            -space["K_NOM"]
    assert space["K_NOM"] == [1.0, 2.0]


@pytest.mark.parametrize("n", PRACTICE)
def test_the_committed_practice_notebook_is_the_learner_variant_executed(n):
    path = assemble.ROOT / assemble.practice_filename(n)
    assert path.exists(), f"{path.name} is not committed: build it with assemble.py {n} --practice and execute it"
    committed, built = nbformat.read(str(path), as_version=4), assemble.build(n, practice=True)
    assert [c.source for c in committed.cells] == [c.source for c in built.cells], (
        f"{path.name} is out of date: rebuild it with assemble.py {n} --practice and execute it with run_nb.py")
    code_cells = [c for c in committed.cells if c.cell_type == "code"]
    assert all(c.get("execution_count") for c in code_cells), f"{path.name} is not executed"
    assert not [o for c in code_cells for o in c.outputs if o.output_type == "error"], f"{path.name} has errors"
    checks = [c for c in code_cells if c.metadata.get("practice", {}).get("role") == "check"]
    for c in checks:
        tid = c.metadata["practice"]["task"]
        assert f"[{tid}] not implemented yet" in "".join(o.get("text", "") for o in c.outputs), tid


def test_practice_notebook_5_covers_parts_19_to_22_and_two_mini_projects():
    # Notebook 5's practice companion: Parts 19 to 22 (Part 22, the synthesis, with five tasks), then M1 and M2.
    assert assemble.practice_filename(5) == "05_the_frontier_practice.ipynb"
    assert 5 in assemble.practice_notebooks()
    nb = assemble.build(5, practice=True)
    found = tasks(nb)
    by_part = {}
    for tid in _ids_in_order(nb):
        by_part.setdefault(found[tid]["part"], []).append(tid)
    assert list(by_part) == [19, 20, 21, 22, "M"], list(by_part)
    assert [len(by_part[p]) for p in (19, 20, 21, 22)] == [6, 5, 6, 5]
    assert by_part["M"] == ["M1.1", "M1.2", "M2.1", "M2.2"]
    for part in (19, 20, 21):                    # at least two hard tasks in each of the frontier's Parts
        assert sum(found[tid]["stars"] == 3 for tid in by_part[part]) >= 2, part
