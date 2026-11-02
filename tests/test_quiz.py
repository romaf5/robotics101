import base64, hashlib, re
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


# ------------------------------------------------------------------------------------------- printed width of a quiz
_LONG_QUESTION = ("A depth camera looks down at a warehouse floor. A large crate with a flat top, 50 cm high, covers "
                  "30% of the points. One plane is fitted with RANSAC (samples of 3 points, a 2 cm threshold, "
                  "plenty of samples). Which plane does it return, the pick-and-place table's or the crate's?")
_LONG_OPTION = ("Nothing reliable: with 30% outliers most samples of 3 points hold an outlier, so RANSAC breaks down "
                "and returns whichever plane the last lucky sample happened to fit")


def _words(lines):
    return " ".join(lines).split()


def test_a_short_quiz_prints_as_it_always_did(capsys):
    Q.quiz("q1")
    assert capsys.readouterr().out == ("QUIZ q1: 2+2?\n\n   A)  3\n   B)  4\n   C)  5\n   D)  6\n\n"
                                       "-> put your choice in the answer('q1', ...) cell below and run it.\n")


def test_a_long_question_and_its_options_print_wrapped_at_about_100_characters(capsys):
    # One long line per question made the learner scroll sideways (or the notebook wrap it at the window's edge, in
    # the middle of a word); the printed quiz is wrapped instead, every word kept and in its order.
    options = ["The floor", _LONG_OPTION, "The top of the crate", "A plane between the two"]
    Q.register_quiz("q2", _LONG_QUESTION, options, "0" * 64, _b64("because"))
    Q.quiz("q2")
    lines = capsys.readouterr().out.splitlines()
    assert max(map(len, lines)) <= Q.WIDTH == 100
    blank = lines.index("")
    assert lines[0].startswith("QUIZ q2: A depth camera") and blank > 1                # the question, over 2+ lines
    assert _words(lines[:blank]) == ["QUIZ", "q2:"] + _LONG_QUESTION.split()
    assert "pick-and-place" in _words(lines[:blank])                                 # no word split at a hyphen
    letters = [i for i, line in enumerate(lines) if re.match(r"   [A-D]\)  \S", line)]
    assert [lines[i][3] for i in letters] == list("ABCD")
    text_at = len("   A)  ")                                                         # where an option's text starts
    for k, (start, end) in enumerate(zip(letters, letters[1:] + [lines.index("", blank + 1)])):
        block = lines[start:end]
        for line in block[1:]:                                       # a hanging indent: under the option's text
            assert len(line) - len(line.lstrip()) == text_at, line
        assert _words(block) == [f"{'ABCD'[k]})"] + options[k].split()
    assert [end - start for start, end in zip(letters, letters[1:])] == [1, 2, 1]   # only the long option wraps
    assert lines[-1] == "-> put your choice in the answer('q2', ...) cell below and run it."


def test_the_explanation_of_a_correct_answer_prints_wrapped_and_keeps_its_line_breaks(capsys):
    explanation = _LONG_QUESTION + "\n" + _LONG_OPTION
    Q.register_quiz("q3", "?", ["a", "b", "c", "d"], hashlib.sha256(b"q3:C").hexdigest(), _b64(explanation))
    Q.answer("q3", "C")
    lines = capsys.readouterr().out.splitlines()
    assert lines[0].startswith("Correct!  A depth camera") and max(map(len, lines)) <= Q.WIDTH
    first = next(i for i, line in enumerate(lines) if line.startswith("Nothing reliable"))   # the line break kept
    assert _words(lines[:first]) == ["Correct!"] + _LONG_QUESTION.split()
    assert _words(lines[first:]) == _LONG_OPTION.split()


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


@pytest.mark.parametrize("eid", [["P1.3"], ("P1.3",), 13, None, {"P1.3": 1}, b"P1.3"])
def test_a_task_id_that_is_not_a_string_never_raises_and_shows_how_to_write_one(three_hints, capsys, eid):
    Q.hint(eid)
    out = capsys.readouterr().out
    assert "hint('P1.3')" in out and "in quotes" in out and "nudge" not in out


def test_hint_without_a_task_id_says_how_to_call_it(three_hints, capsys):
    Q.hint()
    assert "hint('P1.3')" in capsys.readouterr().out


@pytest.mark.parametrize("eid, written", [("p1.3", "P1.3"), (" P1.3 ", "P1.3"), ("m2.1", "M2.1")])
def test_a_mistyped_task_id_is_named_with_the_way_to_write_it(three_hints, capsys, eid, written):
    # Not "run the check cell above first", which misleads when the check cell ran and the id was mistyped.
    Q.hint(eid)
    out = capsys.readouterr().out
    assert f"no task {eid!r}: ids look like {written!r}" in out and "Run the" not in out and "nudge" not in out


@pytest.mark.parametrize("eid", ["4.2", "P1", "hint 1", ""])
def test_a_string_that_is_no_task_id_at_all_gets_the_shape_of_one(three_hints, capsys, eid):
    Q.hint(eid)
    out = capsys.readouterr().out
    assert f"no task {eid!r}" in out and "'P1.3'" in out and "'M1.2'" in out and "Run the" not in out


def test_a_numpy_integer_level_is_a_level(three_hints, capsys):
    import numpy as np
    Q.hint("P1.3", np.int64(2))
    out = capsys.readouterr().out
    assert "Hint 2 of 3" in out and "closer" in out
    Q.hint("P1.3", np.float64(2.0))                                # not a whole-number type: the list of levels
    assert "1 to 3" in capsys.readouterr().out


# ------------------------------------------------------------------- solution: the same handling of ids as hint
@pytest.fixture
def practice_solutions():
    for tid in ("P1.3", "M2.1"):
        Q.register_exercise(tid, _b64(f"the solution of {tid}"))


@pytest.fixture
def main_solutions():
    for tid in ("4.1", "4.2"):
        Q.register_exercise(tid, _b64(f"the solution of {tid}"))


def test_solution_prints_the_solution_of_a_registered_id(practice_solutions, main_solutions, capsys):
    Q.solution("M2.1")
    assert capsys.readouterr().out.strip() == "the solution of M2.1"
    Q.solution("4.2")
    assert capsys.readouterr().out.strip() == "the solution of 4.2"


@pytest.mark.parametrize("more, named", [((3,), {}), ((3, 4), {}), (("all",), {}), ((), {"level": 2})])
def test_solution_with_a_level_prints_the_solution_and_says_it_has_none(main_solutions, capsys, more, named):
    # solution('4.2', 3), typed by analogy with hint('P1.3', 3): the whole solution, after a one-line note.
    Q.solution("4.2", *more, **named)
    out = capsys.readouterr().out.splitlines()
    assert out == ["A solution has no levels: solution('4.2') prints all of it.", "the solution of 4.2"]


def test_solution_with_a_level_names_the_hint_with_that_level_in_a_practice_notebook(practice_solutions, three_hints,
                                                                                      capsys):
    Q.solution("P1.3", 3)
    out = capsys.readouterr().out.splitlines()
    assert out == ["A solution has no levels: solution('P1.3') prints all of it; hint('P1.3', 3) shows hint 3.",
                   "the solution of P1.3"]


@pytest.mark.parametrize("eid", ["p1.3", "P9.9", None, ["P1.3"]])
def test_solution_with_a_level_and_a_bad_id_never_raises_and_says_what_to_type(practice_solutions, capsys, eid):
    Q.solution(eid, 2)
    out = capsys.readouterr().out
    assert out.startswith("A solution has no levels: solution takes only the id.\n")
    assert ("Try solution('P1.3')" in out or "Run the check cell" in out or "solution('M2.1')" in out)
    assert "the solution of P1.3" not in out and "the solution of M2.1" not in out       # no solution printed


@pytest.mark.parametrize("eid", [["P1.3"], ("P1.3",), {"P1.3": 1}, 13, 1.3, b"P1.3", None])
def test_solution_of_an_id_that_is_not_a_string_never_raises_and_shows_how_to_write_one(practice_solutions, capsys,
                                                                                          eid):
    Q.solution(eid)
    out = capsys.readouterr().out
    assert "solution('M2.1')" in out and "a task id in quotes" in out
    assert "Run the" not in out and "the solution of" not in out


def test_solution_without_an_id_says_how_to_call_it_in_the_words_of_the_notebook(main_solutions, capsys):
    Q.solution()
    out = capsys.readouterr().out
    assert out.startswith("solution() needs an exercise id in quotes, such as solution('4.2')") and "Run the" not in out


@pytest.mark.parametrize("eid, written", [("p1.3", "P1.3"), (" P1.3 ", "P1.3"), ("m2.1", "M2.1"), ("P1.3\n", "P1.3")])
def test_a_mistyped_id_of_a_solution_is_named_with_the_way_to_write_it(practice_solutions, capsys, eid, written):
    # Not "run the check cell above first", which misleads when the check cell ran and the id was mistyped.
    Q.solution(eid)
    out = capsys.readouterr().out
    assert f"no task {eid!r}: ids look like {written!r}. Try solution({written!r})." in out
    assert "Run the" not in out and "the solution of" not in out


@pytest.mark.parametrize("eid, meant", [("1.3", "P1.3"), (" 2.1", "M2.1"), ("p1.3", "P1.3")])
def test_an_id_without_its_letter_is_named_with_the_task_it_most_likely_means(practice_solutions, capsys, eid,
                                                                              meant):
    # In a practice notebook '1.3' is no exercise of a main notebook: the task of this session it can only mean.
    Q.solution(eid)
    out = capsys.readouterr().out
    assert f"no task {eid!r}: ids look like {meant!r}. Try solution({meant!r})." in out and "Run the" not in out


def test_a_hint_asked_for_without_the_letter_of_the_task_is_named_too(three_hints, capsys):
    Q.hint("1.3")
    out = capsys.readouterr().out
    assert "no task '1.3': ids look like 'P1.3'. Try hint('P1.3')." in out and "nudge" not in out


def test_a_mistyped_id_of_an_exercise_of_a_main_notebook_is_named_too(main_solutions, capsys):
    Q.solution(" 4.2")
    out = capsys.readouterr().out
    assert "no exercise ' 4.2': ids look like '4.2'. Try solution('4.2')." in out and "Run the" not in out


@pytest.mark.parametrize("eid", ["4.2", "P1", "solution", ""])
def test_a_string_that_is_no_id_of_a_practice_task_gets_the_shape_of_one(practice_solutions, capsys, eid):
    Q.solution(eid)
    out = capsys.readouterr().out
    assert f"no task {eid!r}" in out and "'P1.3'" in out and "'M1.2'" in out and "Run the" not in out
    assert "Exercise 4.2" not in out                  # this session has run practice tasks only


@pytest.mark.parametrize("eid", ["P1", "4", "ex 4.2"])
def test_a_string_that_is_no_id_of_an_exercise_gets_the_shape_of_one(main_solutions, capsys, eid):
    Q.solution(eid)
    out = capsys.readouterr().out
    assert f"no exercise {eid!r}: ids look like '4.2'" in out and "Run the" not in out


@pytest.mark.parametrize("eid", ["P9.9", "M9.1"])
def test_a_well_formed_id_not_registered_yet_asks_for_its_check_cell(practice_solutions, capsys, eid):
    Q.solution(eid)
    out = capsys.readouterr().out
    assert out.startswith("Run the check cell above first:") and repr(eid) in out


def test_after_a_kernel_restart_any_id_shape_is_named(capsys):
    # No exercise is registered yet, so the notebook is unknown: both shapes of id are named.
    Q.solution("foo")
    out = capsys.readouterr().out
    assert "'P1.3'" in out and "'4.2'" in out and "Run the" not in out


# ------------------------------------------------------------------------------------------- builds_on (mini-projects)
@pytest.fixture
def earlier_task_checked(capsys):
    Q._CHECKED.clear()
    def tests_m11(f):
        print("M1.1's tests print nothing a later step should show")
        assert f(2) == 4, "f(2) should be 4"
    Q.check("M1.1", lambda x: 2 * x, tests_m11)
    capsys.readouterr()
    yield
    Q._CHECKED.clear()


def _later_step_done(x):
    return x


def _later_step_untouched(x):
    raise NotImplementedError


def _earlier_untouched(x):
    raise NotImplementedError


def test_builds_on_lets_a_later_step_run_once_the_earlier_one_passes(earlier_task_checked, capsys):
    assert Q.builds_on("M1.1", lambda x: 2 * x, _later_step_done) is None
    assert capsys.readouterr().out == ""                             # the earlier tests run silently


def test_builds_on_names_the_earlier_step_when_it_fails_or_is_not_written(earlier_task_checked):
    with pytest.raises(AssertionError, match="builds on M1.1, which does not pass its own tests yet: solve M1.1 first"):
        Q.builds_on("M1.1", lambda x: x, _later_step_done)
    with pytest.raises(AssertionError, match="builds on M1.1, which is not solved yet: solve M1.1 first"):
        Q.builds_on("M1.1", _earlier_untouched, _later_step_done)
    with pytest.raises(AssertionError, match="which is not solved yet"):
        Q.builds_on("M1.1", None, _later_step_done)                   # the earlier cell never ran: no function yet
    with pytest.raises(AssertionError, match="run the check cell of M9.1 first"):
        Q.builds_on("M9.1", lambda x: x, _later_step_done)            # an earlier task never checked in this session


def test_builds_on_leaves_an_untouched_step_not_implemented(earlier_task_checked):
    # The learner variant as built: neither step is written, and the later one must say "not implemented yet" (its
    # own call says so once the earlier step passes).
    assert Q.builds_on("M1.1", lambda x: 2 * x, _later_step_untouched) is None
    for earlier in (lambda x: x, _earlier_untouched, None):
        with pytest.raises(NotImplementedError):
            Q.builds_on("M1.1", earlier, _later_step_untouched)
    with pytest.raises(NotImplementedError):
        Q.builds_on("M9.1", lambda x: x, _later_step_untouched)


def _later_step_untouched_closure(path):
    def follow(t):
        raise NotImplementedError
    return follow


def _later_step_done_closure(path):
    def follow(t):
        return path[t]
    return follow


def test_builds_on_sees_a_starter_that_raises_inside_a_function_it_returns(earlier_task_checked):
    # A starter that builds a closure names NotImplementedError only in the nested function's code: still untouched.
    for earlier in (lambda x: x, _earlier_untouched, None):
        with pytest.raises(NotImplementedError):
            Q.builds_on("M1.1", earlier, _later_step_untouched_closure)
    with pytest.raises(AssertionError, match="which does not pass its own tests yet"):
        Q.builds_on("M1.1", lambda x: x, _later_step_done_closure)


def test_check_of_a_later_step_reports_the_earlier_step_it_builds_on(earlier_task_checked, capsys):
    earlier = {"fn": lambda x: x}                                     # M1.1 as the learner left it: wrong

    def tests_m12(fn):
        Q.builds_on("M1.1", earlier["fn"], fn)
        assert fn(3) == 3, "f(3) should be 3"

    Q.check("M1.2", _later_step_done, tests_m12)
    assert "[M1.2] FAIL: this step builds on M1.1" in capsys.readouterr().out
    Q.check("M1.2", _later_step_untouched, tests_m12)
    assert "[M1.2] not implemented yet" in capsys.readouterr().out
    earlier["fn"] = lambda x: 2 * x                                   # M1.1 fixed: the step is judged on its own
    Q.check("M1.2", _later_step_done, tests_m12)
    assert "[M1.2] PASS" in capsys.readouterr().out
