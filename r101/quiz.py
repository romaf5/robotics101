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
import textwrap

__all__ = ["register_quiz", "quiz", "answer", "score", "register_exercise", "check", "solution", "register_hints",
           "hint", "builds_on"]

_QUIZ, _EX, _SCORE, _HINTS = {}, {}, {"correct": 0, "attempted": 0}, {}
_CHECKED = {}               # task id -> the tests its check cell ran most recently in this session (for builds_on)
_TASK_ID = re.compile(r"[PM]\d+\.\d+")       # P<part>.<k> for a Part's task, M<project>.<step> for a mini-project
_EXERCISE_ID = re.compile(r"\d+\.\d+")       # <part>.<k> for an exercise of a main notebook
WIDTH = 100                 # characters a printed line of a quiz takes at most (a longer word gets a line of its own)


def _dec(b64):
    """Decode a base64 string to text."""
    return base64.b64decode(b64.encode()).decode()


def _wrap(text, first="", rest=""):
    """`text` as lines of at most WIDTH characters: the first starts with `first`, the others with `rest` (a hanging
    indent).  A line break written in the text is kept; words are never split, not even at a hyphen."""
    lines = []
    for k, line in enumerate(str(text).split("\n")):
        lead = first if k == 0 else rest
        lines.append(textwrap.fill(line, WIDTH, initial_indent=lead, subsequent_indent=rest, break_long_words=False,
                                   break_on_hyphens=False) if line.strip() else lead.rstrip())
    return "\n".join(lines)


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
    """Print a question and its lettered options, wrapped at WIDTH characters (an option's later lines indented under
    its text)."""
    if _missing(qid, _QUIZ, "question"):
        return
    q = _QUIZ[qid]
    print(_wrap(f"QUIZ {qid}: {q['q']}") + "\n")
    for letter, opt in zip("ABCD", q["opts"]):
        print(_wrap(opt, first=f"   {letter})  ", rest=" " * 7))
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
        print(_wrap(f"Correct!  {_dec(q['e'])}"))
    else:
        print(_wrap(f"Not quite ({choice}). Think about it once more, then re-run. "
                    f"Hint is in the explanation once you get it right."))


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


def solution(eid=None, *more, **named):
    """Print the reference solution of exercise or task `eid`.  Bad input never raises: an id that is missing, not a
    string, or not written like one is answered as hint() answers it.  Anything after the id (solution('P2.5', 3),
    typed by analogy with hint('P2.5', 3)) is ignored, with a one-line note that a solution has no levels."""
    if more or named:
        shown = eid if isinstance(eid, str) and eid in _EX else None
        levels = f"; hint({shown!r}, 3) shows hint 3" if shown in _HINTS else ""
        print(f"A solution has no levels: solution({shown!r}) prints all of it{levels}." if shown else
              "A solution has no levels: solution takes only the id.")
    if _known(eid, _EX, "solution"):
        print(_dec(_EX[eid]["sol"]))


def _known(eid, table, call):
    """True if `eid` is registered in `table`, the solutions (`call` 'solution') or the hints ('hint').  Otherwise
    False, after saying what to type instead: how to call it when `eid` is not a string, the id it most likely means
    when it is mistyped ('p1.3' for 'P1.3'), the shape of an id when it is none, and to run the check cell first
    only when the id is well formed but not registered yet.  Never raises.  Hints exist for the practice tasks only;
    solutions also for the exercises of the main notebooks ('4.2'), unless this session has run practice tasks only."""
    if isinstance(eid, str) and eid in table:
        return True
    ids = [k for k in table if isinstance(k, str)]
    practice = any(_TASK_ID.fullmatch(k) for k in ids)
    main = any(_EXERCISE_ID.fullmatch(k) for k in ids)
    exercises = call == "solution" and (main or not practice)        # may '4.2' be an id in this session?
    is_id = lambda s: bool(_TASK_ID.fullmatch(s) or exercises and _EXERCISE_ID.fullmatch(s))
    noun = lambda s: "exercise" if _EXERCISE_ID.fullmatch(s) else "task"
    example = ids[-1] if ids else "P1.3"                             # the task registered last, if any
    if not isinstance(eid, str):
        kind = noun(example)
        if eid is None:
            print(f"{call}() needs {'an' if kind == 'exercise' else 'a'} {kind} id in quotes, such as "
                  f"{call}({example!r}): the id is in the title of each {kind}.")
        else:
            print(f"{call} takes {'an' if kind == 'exercise' else 'a'} {kind} id in quotes, such as "
                  f"{call}({example!r}); got {eid!r}.")
        return False
    written = eid.strip().upper()
    meant = next((p + written for p in ("", "P", "M") if p + written in table), None)   # '2.5' for 'P2.5' too
    if meant is None and written != eid and is_id(written):
        meant = written
    task_ids = "'P1.3' (task 3 of Part 1) or 'M1.2' (step 2 of mini-project 1)"
    if meant is not None:
        print(f"no {noun(meant)} {eid!r}: ids look like {meant!r}. Try {call}({meant!r}).")
    elif is_id(eid):
        known = (f"the hints of task {eid!r} are" if call == "hint" else f"the solution of {noun(eid)} {eid!r} is")
        print(f"Run the check cell above first: {known} not known yet in this session (a kernel restart forgets "
              f"every cell that ran before it).")
    elif exercises and main and not practice:
        print(f"no exercise {eid!r}: ids look like '4.2', as in the title of each exercise (Exercise 4.2).")
    elif exercises:
        print(f"no task {eid!r}: ids look like {task_ids} in a practice notebook, '4.2' (Exercise 4.2) in a main "
              f"one, as in the title of each task.")
    else:
        print(f"no task {eid!r}: ids look like {task_ids}, as in the title of each task.")
    return False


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
    if not _known(eid, _HINTS, "hint"):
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


def _raises_not_implemented(code):
    """Whether a starter's code object names NotImplementedError, in its own body or in a function defined inside it
    (a starter that returns a closure, `def make_follower(path): def follow(...): raise NotImplementedError`).  No
    code object (a builtin, a callable instance) counts as untouched, as before."""
    if code is None:
        return True
    return "NotImplementedError" in code.co_names or any(
        _raises_not_implemented(c) for c in code.co_consts if hasattr(c, "co_names"))


def builds_on(eid, earlier_fn, fn):
    """The first line of the tests of a step that builds on the earlier task `eid` (a mini-project's M1.2 on M1.1):
    run that task's tests, silently, against `earlier_fn`, the learner's current function of that task.  If they do
    not pass, the step's own tests would blame the step's code for a mistake made earlier; instead this raises an
    AssertionError that names the earlier task.  While `fn`, the step's own function, is still its starter (it still
    raises NotImplementedError), the step reports "not implemented yet" instead, as an untouched task does."""
    untouched = _raises_not_implemented(getattr(fn, "__code__", None))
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
