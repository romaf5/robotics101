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
