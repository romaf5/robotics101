"""All Parts of a notebook share one kernel namespace, and a learner re-runs earlier cells to experiment.  A cell that
reads a module-level name some earlier cell bound breaks, or quietly prints something else, when a later Part has
rebound that name in the meantime.  This module finds such cells statically, for every notebook.

What a cell *reads*: walking its statements in execution order, every name it loads before assigning it itself;
the free names of any lambda or comprehension, when the statement runs; and, when a statement loads the name of a
function or class defined by this cell or an earlier one (a call, or passing it on), every global that function
reads when it runs, followed through the functions it in turn uses, less what this cell has assigned by then.  The
body of a function a cell defines counts as read by that cell as well, less the names the cell assigned before the
definition.  Loop and scratch names that a cell assigns before it reads them (`fig`, `ax`, `i`) are therefore not
reads.

What *rebinds* a name: a later Part's cell that binds it to a different object.  Two imports of one module
attribute bind the same object, and so does a `src(...)` cell, whose function is the package's source pasted
verbatim; any other binding (an assignment, a `def`, a `for` target) is a new object.
"""
import ast, importlib
import pytest
import assemble, common


def _star_names(module):
    try:
        mod = importlib.import_module(module)
    except Exception:                       # cannot import it here: no names known
        return []
    return list(getattr(mod, "__all__", [n for n in vars(mod) if not n.startswith("_")]))


def _import_identity(module, attr=None):
    """The object an import binds, as an identity: imports of the same object compare equal."""
    try:
        obj = importlib.import_module(module)
        if attr is not None:
            obj = getattr(obj, attr)
        return ("object", id(obj))
    except Exception:
        return ("import", module, attr)


def _targets(node):
    """Names bound by an assignment target."""
    if isinstance(node, ast.Name):
        return [node.id]
    if isinstance(node, (ast.Tuple, ast.List)):
        return [n for elt in node.elts for n in _targets(elt)]
    if isinstance(node, ast.Starred):
        return _targets(node.value)
    return []                               # attribute or subscript: a mutation, not a binding


class _Scope(ast.NodeVisitor):
    """Free names of a function, lambda, comprehension or class body: loads not bound inside it."""

    def __init__(self):
        self.loads, self.stores, self.globals_, self.nested = set(), set(), set(), set()

    def visit_Name(self, node):
        (self.loads if isinstance(node.ctx, ast.Load) else self.stores).add(node.id)

    def visit_Global(self, node):
        self.globals_.update(node.names)

    visit_Nonlocal = visit_Global

    def _function(self, node):
        self.stores.add(node.name)
        for d in node.decorator_list + node.args.defaults + [d for d in node.args.kw_defaults if d is not None]:
            self.visit(d)
        self.nested |= free_names(node)

    visit_FunctionDef = visit_AsyncFunctionDef = _function

    def visit_ClassDef(self, node):
        self.stores.add(node.name)
        for d in node.decorator_list + node.bases + [k.value for k in node.keywords]:
            self.visit(d)
        self.nested |= free_names(node)

    def visit_Lambda(self, node):
        for d in node.args.defaults + [d for d in node.args.kw_defaults if d is not None]:
            self.visit(d)
        self.nested |= free_names(node)

    def _comprehension(self, node):
        self.nested |= free_names(node)

    visit_ListComp = visit_SetComp = visit_GeneratorExp = visit_DictComp = _comprehension

    def visit_Import(self, node):
        for a in node.names:
            self.stores.add((a.asname or a.name).split(".")[0])

    visit_ImportFrom = visit_Import

    def visit_ExceptHandler(self, node):
        if node.name:
            self.stores.add(node.name)
        self.generic_visit(node)


def _arg_names(args):
    every = args.posonlyargs + args.args + args.kwonlyargs + [a for a in (args.vararg, args.kwarg) if a]
    return {a.arg for a in every}


def free_names(node):
    """Global names that the body of a function, lambda, class or comprehension reads when it runs."""
    scope = _Scope()
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
        bound = _arg_names(node.args)
        for stmt in (node.body if isinstance(node.body, list) else [node.body]):
            scope.visit(stmt)
    elif isinstance(node, ast.ClassDef):
        bound = set()
        for stmt in node.body:
            scope.visit(stmt)
        scope.stores -= {s.name for s in node.body if isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef))} - scope.loads
    else:                                   # a comprehension: its targets are its own
        bound = set()
        for gen in node.generators:
            scope.visit(gen.iter)
            bound |= set(_targets(gen.target))
            for cond in gen.ifs:
                scope.visit(cond)
        for part in ([node.key, node.value] if isinstance(node, ast.DictComp) else [node.elt]):
            scope.visit(part)
    local = (bound | scope.stores) - scope.globals_
    return (scope.loads | scope.nested) - local


class _Cell:
    """Execution-order walk of one cell's top-level statements."""

    def __init__(self, functions):
        self.functions = functions          # name -> free names, for every function or class defined so far
        self.assigned, self.reads, self.bound, self.defined = set(), set(), {}, {}

    def _uses(self, names):
        """Names loaded by a statement: read unless assigned already; a known function also reads its globals."""
        seen, todo = set(), list(names)
        while todo:
            n = todo.pop()
            if n in seen:
                continue
            seen.add(n)
            if n not in self.assigned:
                self.reads.add(n)
            if n in self.functions:
                todo += self.functions[n]

    def _bind(self, names, identity):
        for n in names:
            self.assigned.add(n)
            self.bound[n] = identity

    def expression(self, node):
        if node is None:
            return
        scope = _Scope()
        scope.visit(node)
        self._uses(scope.loads | scope.nested)

    def _target_loads(self, target):
        """An attribute or subscript target (data.qpos[:7] = q) reads the object it changes."""
        if isinstance(target, (ast.Tuple, ast.List)):
            for elt in target.elts:
                self._target_loads(elt)
        elif isinstance(target, ast.Starred):
            self._target_loads(target.value)
        elif not isinstance(target, ast.Name):
            self.expression(target)

    def statement(self, node, cell_identity):
        new = lambda: cell_identity
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            for d in node.decorator_list:
                self.expression(d)
            if isinstance(node, ast.ClassDef):
                for b in node.bases + [k.value for k in node.keywords]:
                    self.expression(b)
            else:
                for d in node.args.defaults + [d for d in node.args.kw_defaults if d is not None]:
                    self.expression(d)
            free = free_names(node)
            self.reads |= free - self.assigned - {node.name}
            self.functions[node.name] = free
            self.defined[node.name] = free
            self._bind([node.name], new())
        elif isinstance(node, ast.Assign):
            self.expression(node.value)
            for t in node.targets:
                self._target_loads(t)
                self._bind(_targets(t), new())
                for n in _targets(t):
                    self.functions.pop(n, None)
        elif isinstance(node, (ast.AugAssign, ast.AnnAssign)):
            if isinstance(node, ast.AugAssign) and isinstance(node.target, ast.Name):
                self._uses({node.target.id})
            self.expression(node.value)
            self._target_loads(node.target)
            self._bind(_targets(node.target), new())
        elif isinstance(node, (ast.For, ast.AsyncFor)):
            self.expression(node.iter)
            self._target_loads(node.target)
            self._bind(_targets(node.target), new())
            for s in node.body + node.orelse:
                self.statement(s, cell_identity)
        elif isinstance(node, (ast.While, ast.If)):
            self.expression(node.test)
            for s in node.body + node.orelse:
                self.statement(s, cell_identity)
        elif isinstance(node, (ast.With, ast.AsyncWith)):
            for item in node.items:
                self.expression(item.context_expr)
                if item.optional_vars is not None:
                    self._bind(_targets(item.optional_vars), new())
            for s in node.body:
                self.statement(s, cell_identity)
        elif isinstance(node, ast.Try):
            for s in node.body:
                self.statement(s, cell_identity)
            for h in node.handlers:
                self.expression(h.type)
                for s in h.body:
                    self.statement(s, cell_identity)
            for s in node.orelse + node.finalbody:
                self.statement(s, cell_identity)
        elif isinstance(node, ast.Import):
            for a in node.names:
                if a.asname:
                    self._bind([a.asname], _import_identity(a.name))
                else:
                    self._bind([a.name.split(".")[0]], _import_identity(a.name.split(".")[0]))
        elif isinstance(node, ast.ImportFrom):
            module = "." * node.level + (node.module or "")
            for a in node.names:
                if a.name == "*":
                    for n in _star_names(module):
                        self._bind([n], _import_identity(module, n))
                        self.functions.pop(n, None)
                else:
                    self._bind([a.asname or a.name], _import_identity(module, a.name))
                    self.functions.pop(a.asname or a.name, None)
        elif isinstance(node, ast.Delete):
            for t in node.targets:
                if not isinstance(t, ast.Name):
                    self.expression(t)
        else:                               # expressions, return, raise, assert, pass, ...
            self.expression(node)


def _parse(source):
    # IPython magics and shell escapes are not Python; the notebooks have none, but do not choke on one
    lines = ["pass" if line.lstrip().startswith(("%", "!")) else line for line in source.splitlines()]
    return ast.parse("\n".join(lines))


def _walk(cells):
    """reads [(cell index, part, name, (index, identity, part) of the binding it sees)] and history [(cell index,
    part, name, identity)] of every binding, in execution order."""
    functions, latest, history = {}, {}, []        # latest: name -> (cell index, identity, part)
    reads = []
    for i, c in enumerate(cells):
        if c.cell_type != "code":
            continue
        part = c.metadata.get("part") or 0
        walk = _Cell(functions)
        for stmt in _parse(c.source).body:
            walk.statement(stmt, ("cell", i))
        src_meta = c.metadata.get("r101_src")
        if src_meta:                        # a src(...) cell: the package's own functions, pasted verbatim
            for n in src_meta["names"]:
                walk.bound[n] = _import_identity(f"r101.{src_meta['module']}", n)
        for n in sorted(walk.reads):
            if n in latest:
                reads.append((i, part, n, latest[n]))
        for n, identity in walk.bound.items():
            latest[n] = (i, identity, part)
            history.append((i, part, n, identity))
    return reads, history


def collisions(cells):
    """[(cell index, name, index of the cell that bound it, index of the later Part's cell that rebinds it)].

    cells: notebook cells (with metadata "part"; setup cells have none and count as Part 0)."""
    reads, history = _walk(cells)
    found = []
    for i, part, n, (j, identity, _) in reads:
        later = next((k for k, p, m, ident in history if m == n and p > part and k > i and ident != identity), None)
        if later is not None:
            found.append((i, n, j, later))
    return found


def hazards(cells):
    """Stricter than collisions: [(cell index, name, index of the cell that bound it, index of a cell that binds it
    to another object)] where that other cell belongs to another Part (earlier or later, not the setup), or is a
    later cell of the same Part.  Re-running cells in some order (an earlier Part's cell, then this one; or this
    one after Run All, when a later cell of its Part has bound the name again) then makes the cell read the other
    object."""
    reads, history = _walk(cells)
    found = []
    for i, part, n, (j, identity, _) in reads:
        other = next((k for k, p, m, ident in history if m == n and ident != identity
                      and ((p != part and p != 0) or (p == part and k > i))), None)
        if other is not None:
            found.append((i, n, j, other))
    return found


def _describe(cells, found):
    part = lambda k: cells[k].metadata.get("part") or "setup"
    return "\n".join(f"cell [{i}] (Part {part(i)}) reads {n!r}, bound in cell [{j}] (Part {part(j)}), rebound in "
                     f"cell [{k}] (Part {part(k)})" for i, n, j, k in found)


# ------------------------------------------------------------------------------------------- the analysis itself
def _cells(*sources_and_parts):
    out = []
    for source, part in sources_and_parts:
        c = common.code(source)
        if part is not None:
            c.metadata["part"] = part
        out.append(c)
    return out


def test_a_module_level_read_rebound_by_a_later_part_is_found():
    cells = _cells(("lengths = [1, 2]", 1), ("print(lengths)", 1), ("lengths = 'no'", 2))
    assert collisions(cells) == [(1, "lengths", 0, 2)]


def test_a_name_the_cell_assigns_first_is_not_a_read():
    cells = _cells(("fig = 1", 1), ("fig = 2\nprint(fig)\nfor i in range(3):\n    print(i)", 1), ("fig = 3\ni = 0", 2))
    assert collisions(cells) == []


def test_a_rebinding_within_the_same_part_or_by_an_earlier_one_is_not_a_collision():
    cells = _cells(("dt = 0.1", 1), ("dt = 0.2", 2), ("print(dt)", 2), ("dt = 0.3", 2))
    assert collisions(cells) == []


def test_globals_read_by_a_function_count_where_it_runs():
    cells = _cells(("dt = 0.1\ndef step(x):\n    return x + dt", 1),          # assigns dt before defining: no read
                   ("def run():\n    return helper(1)\ndef helper(x):\n    return step(x)", 1),
                   ("print(run())", 1),                                        # run -> helper -> step -> dt
                   ("dt = 1e-6", 2))
    assert collisions(cells) == [(2, "dt", 0, 3)]


def test_the_body_of_a_function_a_cell_defines_is_read_by_that_cell():
    cells = _cells(("q_goal = [1, 2]", 1), ("def plan(t):\n    return t * q_goal[0]", 1), ("q_goal = [7] * 7", 4))
    assert collisions(cells) == [(1, "q_goal", 0, 2)]


def test_a_redefined_function_is_a_rebinding():
    cells = _cells(("def draw_arm(ax, q):\n    pass", 1), ("draw_arm(None, 1)", 1),
                   ("def draw_arm(ax, q, lengths):\n    pass", 3))
    assert collisions(cells) == [(1, "draw_arm", 0, 2)]


def test_lambdas_comprehensions_and_parameters():
    cells = _cells(("k = 2\nn = 3", 1),
                   ("f = lambda x: x * k\nys = [y * n for y in range(4)]\ndef g(n, y=1):\n    return n + y", 1),
                   ("k = 0\nn = 0\ny = 0", 2))
    assert collisions(cells) == [(1, "k", 0, 2), (1, "n", 0, 2)]


def test_imports_of_one_object_and_pasted_package_source_are_not_rebindings():
    pasted = common.src("geometry", "wrap_angle")
    pasted.metadata["part"] = 1
    cells = [*_cells(("import numpy as np", None)), pasted,
             *_cells(("print(wrap_angle(np.pi))", 1), ("from r101.geometry import wrap_angle\nimport numpy as np", 3))]
    assert collisions(cells) == []
    cells.append(_cells(("def wrap_angle(a):\n    return a", 4))[0])
    assert collisions(cells) == [(2, "wrap_angle", 1, 4)]


def test_hazards_also_see_earlier_parts_and_later_cells_of_the_same_part():
    cells = _cells(("dt = 0.1", 1), ("dt = 0.2", 2), ("print(dt)", 2))           # Part 1's cell, then this one
    assert collisions(cells) == [] and hazards(cells) == [(2, "dt", 1, 0)]
    cells = _cells(("J = [[1, 0]]", 7), ("print(J)", 7), ("J = [[0] * 7] * 6", 7))   # re-run alone after Run All
    assert collisions(cells) == [] and hazards(cells) == [(1, "J", 0, 2)]
    cells = _cells(("x = 0", None), ("x = 1", 1), ("x = 2", 1), ("print(x)", 1), ("y = 3\nprint(y)", 2))
    assert hazards(cells) == []                    # the setup and an earlier cell of the same Part bind it too: fine


# ------------------------------------------------------------------------------------------- the notebooks
_KNOWN = {}     # {notebook: reason} for a notebook that is known to fail and waits for its fix (none at present)


@pytest.mark.parametrize("n", [pytest.param(n, marks=pytest.mark.xfail(strict=True, reason=_KNOWN[n]))
                               if n in _KNOWN else n for n in sorted(assemble.NOTEBOOKS)])
def test_no_cell_reads_a_name_that_a_later_part_rebinds(n):
    cells = assemble.build(n).cells
    found = collisions(cells)
    assert not found, (f"notebook {n}: {len(found)} cells read a module-level name that a later Part rebinds. "
                       "Give Part-local globals Part-specific names, or pass them as arguments:\n"
                       + _describe(cells, found))


# Notebooks held to hazards() as well: every assembled notebook, each of which has had every one removed (notebook
# 1 in the fix round after its final review). A notebook joins this list when it is assembled.
_STRICT = [1, 2, 3, 4, 5]


@pytest.mark.parametrize("n", _STRICT)
def test_no_cell_reads_a_name_that_another_part_or_a_later_cell_of_its_part_binds(n):
    cells = assemble.build(n).cells
    found = hazards(cells)
    assert not found, (f"notebook {n}: {len(found)} cells read a module-level name that another Part, or a later cell "
                       "of their own Part, binds to another object:\n"
                       + _describe(cells, found).replace("rebound in", "also bound in"))


@pytest.mark.parametrize("n", assemble.practice_notebooks())
def test_no_cell_of_a_practice_notebook_reads_a_name_that_another_cell_binds(n):
    # A learner jumps between the tasks of a practice notebook and re-runs them in any order: the stricter rule.
    # Its mini-projects are tagged "M" and come after the Parts: number them after the last Part.
    cells = assemble.build(n, practice=True).cells
    last = max(c.metadata["part"] for c in cells if isinstance(c.metadata.get("part"), int))
    for c in cells:
        if c.metadata.get("part") is not None and not isinstance(c.metadata["part"], int):
            c.metadata["part"] = last + 1
    found = collisions(cells) + hazards(cells)
    assert not found, (f"practice notebook {n}: {len(found)} cells read a module-level name that another Part, or a "
                       "later cell of their own Part, binds to another object:\n"
                       + _describe(cells, found).replace("rebound in", "also bound in"))
