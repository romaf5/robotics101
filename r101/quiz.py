"""Quiz and exercise framework (answers are hashed so you can't peek by accident)."""
import base64
import hashlib

__all__ = ["register_quiz", "quiz", "answer", "score", "register_exercise", "check", "solution"]

_QUIZ, _EX, _SCORE = {}, {}, {"correct": 0, "attempted": 0}


def _dec(b64):
    """Decode a base64 string to text."""
    return base64.b64decode(b64.encode()).decode()


def register_quiz(qid, question, options, answer_hash, explanation_b64):
    """Store a question with the sha256 of its answer and a base64 explanation."""
    _QUIZ[qid] = dict(q=question, opts=options, h=answer_hash, e=explanation_b64, solved=False)


def _missing(qid, table, kind):
    """True, after saying what to do, if `qid` was never registered (its cell has not run in this kernel)."""
    if qid in table:
        return False
    print(f"Run the {kind} cell above first: {kind} {qid!r} is not known yet in this session "
          f"(a kernel restart forgets every cell that ran before it).")
    return True


def quiz(qid):
    """Print a question and its lettered options."""
    if _missing(qid, _QUIZ, "question"):
        return
    q = _QUIZ[qid]
    print(f"QUIZ {qid}: {q['q']}\n")
    for letter, opt in zip("ABCD", q["opts"]):
        print(f"   {letter})  {opt}")
    print(f"\n-> put your choice in the answer('{qid}', ...) cell below and run it.")


def answer(qid, choice):
    """Check a letter choice; loose input (case, spaces) is fine and bad input never raises."""
    if _missing(qid, _QUIZ, "question"):
        return
    q = _QUIZ[qid]
    choice = str(choice).strip().upper() if isinstance(choice, str) else ""
    if choice == "?":                                       # the answer cell as built, not answered yet
        print("Your turn: replace ? with A, B, C or D, then run this cell."); return
    if len(choice) != 1 or choice not in "ABCD":
        print("Type a single letter: A, B, C or D."); return
    _SCORE["attempted"] += 1
    ok = hashlib.sha256(f"{qid}:{choice}".encode()).hexdigest() == q["h"]
    if ok:
        if not q["solved"]:
            _SCORE["correct"] += 1
        q["solved"] = True
        print(f"Correct!  {_dec(q['e'])}")
    else:
        print(f"Not quite ({choice}). Think about it once more, then re-run. "
              f"Hint is in the explanation once you get it right.")


def score():
    """Print how many registered questions are solved."""
    print(f"quiz score: {_SCORE['correct']} solved / {len(_QUIZ)} registered "
          f"({_SCORE['attempted']} attempts)")


def register_exercise(eid, solution_b64):
    """Store the base64 reference solution of an exercise."""
    _EX[eid] = dict(sol=solution_b64)


def check(eid, fn, tests):
    """Run `tests(fn)` and report PASS, FAIL (assertion message), ERROR or not implemented."""
    try:
        if fn is None:
            raise NotImplementedError
        tests(fn)
    except NotImplementedError:
        print(f"[{eid}] not implemented yet. Fill in the cell above (or run solution('{eid}')).")
    except AssertionError as e:
        print(f"[{eid}] FAIL: {e}")
    except Exception as e:
        print(f"[{eid}] ERROR: {type(e).__name__}: {e}")
    else:
        print(f"[{eid}] PASS - all tests passed.")


def solution(eid):
    """Print the reference solution."""
    if _missing(eid, _EX, "exercise"):
        return
    print(_dec(_EX[eid]["sol"]))
