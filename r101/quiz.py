"""Quiz and exercise framework (answers are hashed so you can't peek by accident).

The tasks of the practice notebooks also have progressive hints: hint(eid) prints the next one each time it is
called, hint(eid, k) prints hint k, and after the last hint solution(eid) prints the reference solution.  A step of
a mini-project that builds on an earlier task starts its tests with builds_on(...), which re-runs that task's tests
first, so that a mistake in the earlier step is reported as such."""
import base64
import contextlib
import hashlib
import io
import numbers
import re

__all__ = ["register_quiz", "quiz", "answer", "score", "register_exercise", "check", "solution", "register_hints",
           "hint", "builds_on"]

_QUIZ, _EX, _SCORE, _HINTS = {}, {}, {"correct": 0, "attempted": 0}, {}
_CHECKED = {}               # task id -> the tests its check cell ran most recently in this session (for builds_on)
_TASK_ID = re.compile(r"[PM]\d+\.\d+")       # P<part>.<k> for a Part's task, M<project>.<step> for a mini-project


def _dec(b64):
    """Decode a base64 string to text."""
    return base64.b64decode(b64.encode()).decode()


def register_quiz(qid, question, options, answer_hash, explanation_b64):
    """Store a question with the sha256 of its answer and a base64 explanation."""
    _QUIZ[qid] = dict(q=question, opts=options, h=answer_hash, e=explanation_b64, solved=False)


def _missing(qid, table, kind):
    """True, after saying what to do, if `qid` was never registered (its cell has not run in this kernel)."""
    if isinstance(qid, str) and qid in table:      # a list or another unhashable value is simply not known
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
    """Run `tests(fn)` and report PASS, FAIL (assertion message), ERROR or not implemented.  For a task with hints
    (in a practice notebook), every report but a PASS also says how to ask for one."""
    stuck = f"  (stuck? hint('{eid}'))" if eid in _HINTS else ""
    _CHECKED[eid] = tests
    try:
        if fn is None:
            raise NotImplementedError
        tests(fn)
    except NotImplementedError:
        if stuck:
            print(f"[{eid}] not implemented yet. Fill in the cell above (stuck? hint('{eid}'), or solution('{eid}')).")
        else:
            print(f"[{eid}] not implemented yet. Fill in the cell above (or run solution('{eid}')).")
    except AssertionError as e:
        print(f"[{eid}] FAIL: {e}{stuck}")
    except Exception as e:
        print(f"[{eid}] ERROR: {type(e).__name__}: {e}{stuck}")
    else:
        print(f"[{eid}] PASS - all tests passed.")


def solution(eid):
    """Print the reference solution."""
    if _missing(eid, _EX, "exercise"):
        return
    print(_dec(_EX[eid]["sol"]))


def register_hints(eid, hints_b64):
    """Store the base64 hints of a practice task, from a nudge to a near-recipe.  Registering the same hints again
    (the check cell that does it is re-run after every edit) keeps the learner's place in them."""
    hints = list(hints_b64)
    if eid in _HINTS and _HINTS[eid]["hints"] == hints:
        return
    _HINTS[eid] = dict(hints=hints, shown=0)


def hint(eid=None, level=None):
    """Print the next hint of task `eid` (one more on each call), or hint number `level`.  Bad input never raises:
    an id that is missing, not a string, or not written like one ('p1.1' for 'P1.1'), and a level that is not a
    whole number from 1 to the number of hints are answered with what to type instead."""
    if not isinstance(eid, str):
        print(f"hint takes a task id in quotes, such as hint('P1.3'); got {eid!r}.")
        return
    if eid not in _HINTS:
        written = eid.strip().upper()
        if not _TASK_ID.fullmatch(eid) and _TASK_ID.fullmatch(written):
            print(f"no task {eid!r}: ids look like {written!r}. Try hint({written!r}).")
        elif not _TASK_ID.fullmatch(eid):
            print(f"no task {eid!r}: ids look like 'P1.3' (task 3 of Part 1) or 'M1.2' (step 2 of mini-project 1), "
                  f"as in the title of each task.")
        else:
            print(f"Run the check cell above first: the hints of task {eid!r} are not known yet in this session "
                  f"(a kernel restart forgets every cell that ran before it).")
        return
    h = _HINTS[eid]
    n = len(h["hints"])
    if level is None:
        if h["shown"] >= n:
            print(f"No more hints for {eid}: you have seen all {n}. hint('{eid}', 2) shows hint 2 again; "
                  f"solution('{eid}') prints the reference solution.")
            return
        level = h["shown"] + 1
    elif isinstance(level, bool) or not isinstance(level, numbers.Integral) or not 1 <= level <= n:
        print(f"{eid} has {n} hints, numbered 1 to {n}: hint('{eid}') prints the next one, "
              f"hint('{eid}', 1) the first.")
        return
    level = int(level)                             # a NumPy integer (from a loop over np.arange) works as well
    h["shown"] = max(h["shown"], level)
    after = (f"That was the last hint; solution('{eid}') prints the reference solution." if level == n
             else f"Run hint('{eid}') again for the next one.")
    _show(f"Hint {level} of {n} for {eid}:\n\n{_dec(h['hints'][level - 1])}\n\n({after})")


def builds_on(eid, earlier_fn, fn):
    """The first line of the tests of a step that builds on the earlier task `eid` (a mini-project's M1.2 on M1.1):
    run that task's tests, silently, against `earlier_fn`, the learner's current function of that task.  If they do
    not pass, the step's own tests would blame the step's code for a mistake made earlier; instead this raises an
    AssertionError that names the earlier task.  While `fn`, the step's own function, is still its starter (it still
    raises NotImplementedError), the step reports "not implemented yet" instead, as an untouched task does."""
    untouched = "NotImplementedError" in getattr(getattr(fn, "__code__", None), "co_names", ("NotImplementedError",))
    tests = _CHECKED.get(eid)
    if tests is None:
        if untouched:
            raise NotImplementedError
        raise AssertionError(f"this step builds on {eid}: run the check cell of {eid} first (this session has not "
                             f"run it yet), then this one again")
    try:
        if earlier_fn is None:
            raise NotImplementedError
        with contextlib.redirect_stdout(io.StringIO()):
            tests(earlier_fn)
    except NotImplementedError:
        if untouched:
            raise NotImplementedError from None
        raise AssertionError(f"this step builds on {eid}, which is not solved yet: solve {eid} first, then run this "
                             f"cell again") from None
    except Exception:
        if untouched:
            raise NotImplementedError from None
        raise AssertionError(f"this step builds on {eid}, which does not pass its own tests yet: solve {eid} first "
                             f"(its check cell says what is wrong), then run this cell again") from None


def _show(text):
    """Markdown in a Jupyter kernel, where hints read like the notebook's own text (code in backticks, maths in
    $...$); plain text anywhere else."""
    try:
        import IPython
        from IPython import display
        shell = IPython.get_ipython()
        if shell is not None and "IPKernelApp" in shell.config:
            display.display(display.Markdown(text))
            return
    except ImportError:
        pass
    print(text)
