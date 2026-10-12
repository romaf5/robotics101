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

def test_score_counts_a_question_once():
    Q.answer("q1", "B"); Q.answer("q1", "B"); assert Q._SCORE["correct"] == 1

def test_check_reports_pass_fail_and_missing(capsys):
    Q.register_exercise("e1", base64.b64encode(b"def f(x): return x").decode())
    def tests(fn): assert fn(2) == 2, "f(2) should be 2"
    Q.check("e1", lambda x: x, tests); assert "PASS" in capsys.readouterr().out
    Q.check("e1", lambda x: 0, tests); assert "FAIL: f(2) should be 2" in capsys.readouterr().out
    Q.check("e1", None, tests); assert "not implemented" in capsys.readouterr().out
