import base64, hashlib
import pytest
from r101 import quiz as Q

@pytest.fixture(autouse=True)
def fresh():
    Q._QUIZ.clear(); Q._EX.clear(); Q._SCORE.update(correct=0, attempted=0)
    h = hashlib.sha256(b"q1:B").hexdigest()
    Q.register_quiz("q1", "2+2?", ["3", "4", "5", "6"], h, base64.b64encode(b"because").decode())

@pytest.mark.parametrize("choice", ["b", " B ", "B"])
def test_correct_variants(choice, capsys):
    Q.answer("q1", choice); assert "Correct" in capsys.readouterr().out

@pytest.mark.parametrize("choice", ["", "AB", "E", None, 3])
def test_bad_input_never_raises(choice, capsys):
    Q.answer("q1", choice); assert "single letter" in capsys.readouterr().out and Q._SCORE["attempted"] == 0

@pytest.mark.parametrize("choice", ["?", " ? "])
def test_the_unanswered_placeholder_asks_for_an_answer(choice, capsys):
    # The answer cell is built as answer(qid, '?'): its output must read well live and in a pre-executed notebook.
    Q.answer("q1", choice)
    assert capsys.readouterr().out.strip() == "Your turn: replace ? with A, B, C or D, then run this cell."
    assert Q._SCORE["attempted"] == 0

def test_a_wrong_letter_says_not_quite_and_counts_an_attempt(capsys):
    Q.answer("q1", "c")
    out = capsys.readouterr().out
    assert out.startswith("Not quite (C).") and "because" not in out
    assert Q._SCORE == {"correct": 0, "attempted": 1} and not Q._QUIZ["q1"]["solved"]

@pytest.mark.parametrize("call", [lambda: Q.answer("9.9", "A"), lambda: Q.quiz("9.9"), lambda: Q.solution("9.9")],
                         ids=["answer", "quiz", "solution"])
def test_an_id_whose_cell_was_not_run_asks_for_that_cell(call, capsys):
    # After a kernel restart the answer cell can run before its question cell: say so, do not raise a KeyError.
    call()
    out = capsys.readouterr().out
    assert "'9.9'" in out and "Run the" in out and "cell above first" in out
    assert Q._SCORE["attempted"] == 0

def test_score_counts_a_question_once():
    Q.answer("q1", "B"); Q.answer("q1", "B"); assert Q._SCORE["correct"] == 1

def test_check_reports_pass_fail_and_missing(capsys):
    Q.register_exercise("e1", base64.b64encode(b"def f(x): return x").decode())
    def tests(fn): assert fn(2) == 2, "f(2) should be 2"
    Q.check("e1", lambda x: x, tests); assert "PASS" in capsys.readouterr().out
    Q.check("e1", lambda x: 0, tests); assert "FAIL: f(2) should be 2" in capsys.readouterr().out
    Q.check("e1", None, tests); assert "not implemented" in capsys.readouterr().out


# ------------------------------------------------------------------------------------------- hints (practice notebooks)
def _b64(text):
    return base64.b64encode(text.encode()).decode()


@pytest.fixture
def three_hints():
    Q._HINTS.clear()
    Q.register_hints("P1.3", [_b64("nudge"), _b64("closer"), _b64("near-recipe")])
    yield
    Q._HINTS.clear()


def test_each_hint_call_reveals_the_next_hint_then_points_to_the_solution(three_hints, capsys):
    outs = []
    for _ in range(5):
        Q.hint("P1.3")
        outs.append(capsys.readouterr().out)
    assert "Hint 1 of 3" in outs[0] and "nudge" in outs[0] and "closer" not in outs[0]
    assert "Hint 2 of 3" in outs[1] and "closer" in outs[1] and "nudge" not in outs[1]
    assert "Hint 3 of 3" in outs[2] and "near-recipe" in outs[2]
    assert "solution('P1.3')" in outs[2]                           # the last hint says what comes after it
    for out in outs[3:]:                                           # past the last hint: no hint text, the way out
        assert "nudge" not in out and "closer" not in out and "near-recipe" not in out
        assert "solution('P1.3')" in out and "hint('P1.3', 2)" in out


def test_a_level_prints_that_hint_and_the_next_call_continues_after_it(three_hints, capsys):
    Q.hint("P1.3", 2)
    out = capsys.readouterr().out
    assert "Hint 2 of 3" in out and "closer" in out and "nudge" not in out
    Q.hint("P1.3")
    assert "Hint 3 of 3" in capsys.readouterr().out
    Q.hint("P1.3", 1)                                              # going back to an earlier one is allowed ...
    assert "nudge" in capsys.readouterr().out
    Q.hint("P1.3")                                                 # ... and does not rewind the progress
    out = capsys.readouterr().out
    assert "near-recipe" not in out and "solution('P1.3')" in out


@pytest.mark.parametrize("level", [0, 4, -1, "two", 1.5, [2], True])
def test_a_bad_level_never_raises_and_says_which_levels_exist(three_hints, capsys, level):
    Q.hint("P1.3", level)
    out = capsys.readouterr().out
    assert "1 to 3" in out and "nudge" not in out and "closer" not in out


def test_registering_the_same_hints_again_keeps_the_progress(three_hints, capsys):
    # The check cell registers the hints and is re-run after every edit: that must not rewind the hints.
    Q.hint("P1.3"); capsys.readouterr()
    Q.register_hints("P1.3", [_b64("nudge"), _b64("closer"), _b64("near-recipe")])
    Q.hint("P1.3")
    assert "Hint 2 of 3" in capsys.readouterr().out
    Q.register_hints("P1.3", [_b64("new nudge"), _b64("new closer")])  # changed hints (a rebuilt notebook): start again
    Q.hint("P1.3")
    out = capsys.readouterr().out
    assert "Hint 1 of 2" in out and "new nudge" in out


def test_a_hint_for_a_task_whose_check_cell_was_not_run_asks_for_that_cell(capsys):
    Q._HINTS.clear()
    Q.hint("P9.9")
    out = capsys.readouterr().out
    assert "'P9.9'" in out and "Run the" in out and "cell above first" in out


def test_check_points_to_the_hints_of_a_task_that_has_them(three_hints, capsys):
    Q.register_exercise("P1.3", _b64("def f(x): return x"))
    def tests(fn): assert fn(2) == 2, "f(2) should be 2"
    Q.check("P1.3", None, tests)
    out = capsys.readouterr().out
    assert "not implemented" in out and "hint('P1.3')" in out
    Q.check("P1.3", lambda x: 0, tests)
    out = capsys.readouterr().out
    assert "FAIL: f(2) should be 2" in out and "hint('P1.3')" in out
    Q.check("P1.3", lambda x: x, tests)
    assert "hint" not in capsys.readouterr().out                    # a pass needs no help
    Q.register_exercise("e1", _b64("def f(x): return x"))           # an exercise of a main notebook: no hints, as before
    Q.check("e1", None, tests)
    assert "hint" not in capsys.readouterr().out


def test_in_a_notebook_a_hint_is_shown_as_markdown_so_its_maths_renders(monkeypatch, capsys):
    # Hints are written like the notebook's text (code in backticks, maths in $...$); in a Jupyter kernel they are
    # displayed as Markdown, anywhere else (a terminal, these tests) printed as they are.
    import IPython, IPython.display
    Q._HINTS.clear()
    Q.register_hints("P2.5", [_b64("Turn about $R_x(a)\\,\\hat y$ first."), _b64("Then `np.column_stack`.")])
    shown = []
    kernel = type("Kernel", (), {"config": {"IPKernelApp": {}}})()
    monkeypatch.setattr(IPython, "get_ipython", lambda: kernel)
    monkeypatch.setattr(IPython.display, "display", lambda obj: shown.append(obj))
    Q.hint("P2.5")
    assert len(shown) == 1 and isinstance(shown[0], IPython.display.Markdown)
    assert "Hint 1 of 2 for P2.5" in shown[0].data and "$R_x(a)\\,\\hat y$" in shown[0].data
    assert capsys.readouterr().out == ""
    terminal = type("Terminal", (), {"config": {"TerminalIPythonApp": {}}})()
    monkeypatch.setattr(IPython, "get_ipython", lambda: terminal)
    Q.hint("P2.5")
    assert len(shown) == 1 and "Hint 2 of 2 for P2.5" in capsys.readouterr().out
    Q._HINTS.clear()
