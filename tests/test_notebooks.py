"""Every registered notebook, in both variants, executes in fast mode on the CPU with no error cell; in the
solutions variant every exercise's check prints PASS."""
import subprocess, sys
import nbformat, pytest
import assemble
pytestmark = pytest.mark.slow


def _exercise_checks(nb):
    """The check cell of each exercise (common.exercise_cells starts it with register_exercise), one per exercise."""
    return [c for c in nb.cells if c.cell_type == "code" and c.source.startswith("register_exercise(")]


def _text(cell):
    return "".join(o.get("text", "") for o in cell.get("outputs", []))


@pytest.mark.parametrize("n", sorted(assemble.NOTEBOOKS))
@pytest.mark.parametrize("solutions", [False, True])
def test_notebook_runs_clean_in_fast_mode_on_cpu(n, solutions, tmp_path):
    src, dst = tmp_path / "nb.ipynb", tmp_path / "out.ipynb"
    assemble.build(n, out=str(src), solutions=solutions)
    r = subprocess.run([sys.executable, str(assemble.ROOT / "tools/notebook_builder/run_nb.py"), str(src), str(dst),
                        "--fast", "--device", "cpu"], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-1000:]
    if solutions:
        checks = _exercise_checks(nbformat.read(str(dst), as_version=4))
        failed = [_text(c)[-300:] for c in checks if "PASS - all tests passed" not in _text(c)]
        assert not failed, f"{len(failed)} of {len(checks)} exercises did not pass: {failed}"
