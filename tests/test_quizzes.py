"""A learner must not be able to answer a quiz without reading it, and its explanation must point at the right
options.  The rules, for every assembled notebook:

- one quiz: the correct option is at most 20 % shorter than the shortest wrong option and at most 20 % longer than
  the longest (a quiz whose options are all short, such as numbers, is exempt: there length is no hint);
- one quiz: the explanation names no option by its place or its letter (the builder shuffles the options);
- a notebook: the correct option is strictly the shortest, or strictly the longest, in at most two quizzes of five,
  and no letter is the answer more often than that.
"""
import ast
import base64
import hashlib
import math
import re

import pytest

import assemble
from common import _SHORT_OPTION, quiz_cells

MARGIN = 0.2
BY_PLACE = re.compile(r"\b(?:first|second|third|fourth|last)\s+(?:option|answer|choice)s?\b"
                      r"|\b(?:option|answer|choice)s?\s+\(?[A-D]\b", re.IGNORECASE)


def quizzes(cells):
    """[(quiz id, options as the learner sees them, index of the correct one, explanation)], read from the cells."""
    found = []
    for cell in cells:
        if cell.cell_type == "code" and cell.source.startswith("register_quiz("):
            qid, _, options, digest, coded = [ast.literal_eval(a) for a in ast.parse(cell.source).body[0].value.args]
            keyed = [i for i in range(len(options))
                     if hashlib.sha256(f"{qid}:{'ABCD'[i]}".encode()).hexdigest() == digest]
            assert len(keyed) == 1, qid
            found.append((qid, options, keyed[0], base64.b64decode(coded).decode()))
    return found


def _wrong_lengths(options, k):
    return [len(o) for i, o in enumerate(options) if i != k]


def problems(found):
    """One line for every quiz that breaks a rule for a single quiz."""
    lines = []
    for qid, options, k, explanation in found:
        wrong, right = _wrong_lengths(options, k), len(options[k])
        low, high = math.ceil((1 - MARGIN) * min(wrong)), math.floor((1 + MARGIN) * max(wrong))
        if max(map(len, options)) > _SHORT_OPTION and not low <= right <= high:
            lines.append(f"quiz {qid}: the correct option ({right} characters) stands out by its length; the wrong "
                         f"options have {min(wrong)} to {max(wrong)}, so it must have {low} to {high}")
        place = BY_PLACE.search(explanation)
        if place:
            lines.append(f"quiz {qid}: the explanation names an option by its place or letter ({place.group(0)!r}), "
                         "but the options are shuffled: quote what the option says")
    return lines


def tells(found):
    """(prose quizzes, those whose answer is strictly the shortest option, strictly the longest, {letter: count})."""
    prose = [(options, k) for _, options, k, _ in found if max(map(len, options)) > _SHORT_OPTION]
    shortest = sum(len(options[k]) < min(_wrong_lengths(options, k)) for options, k in prose)
    longest = sum(len(options[k]) > max(_wrong_lengths(options, k)) for options, k in prose)
    return len(prose), shortest, longest, {c: sum(k == i for _, _, k, _ in found) for i, c in enumerate("ABCD")}


def most(n):
    """How many of n quizzes may share one tell: two in five, never fewer than two (chance alone gives one in four)."""
    return max(2, math.ceil(0.4 * n))


def _quiz(qid, options, explanation="because"):
    return quiz_cells(qid, "?", options, "A", explanation)


def test_quizzes_are_read_back_from_the_cells_a_learner_sees():
    a, b, c, d = "x" * 40, "y" * 50, "z" * 60, "w" * 45
    found = quizzes(_quiz("t.1", [a, b, c, d]) + _quiz("t.2", [c, b, a, d]) + _quiz("t.3", ["2", "1", "3", "4"], "why"))
    assert [(qid, options[k], why) for qid, options, k, why in found] == [
        ("t.1", a, "because"), ("t.2", c, "because"), ("t.3", "2", "why")]
    assert tells(found)[:3] == (2, 1, 1) and sum(tells(found)[3].values()) == 3
    assert most(3) == 2 and most(11) == 5 and most(15) == 6


def test_a_correct_option_may_lie_20_per_cent_outside_the_wrong_ones_and_no_further():
    wrong = ["y" * 52, "z" * 45, "w" * 50]                           # so the correct one may have 36 to 62 characters
    for n in (36, 45, 52, 62):
        assert problems(quizzes(_quiz(f"t.{n}", ["x" * n] + wrong))) == []
    for n in (35, 63):
        assert f"({n} characters) stands out" in problems(quizzes(_quiz(f"t.{n}", ["x" * n] + wrong)))[0]
    assert problems(quizzes(_quiz("t.0", ["4", "3", "5", "6"]))) == []        # numbers: length is no hint


def test_an_explanation_that_points_at_a_place_or_a_letter_is_found():
    options = ["x" * 40, "y" * 50, "z" * 60, "w" * 45]
    for bad in ("That rules out the second and fourth options.", "The second option describes a PD controller.",
                "Option B forgets gravity.", "The last answer is true of a spring."):
        assert "by its place or letter" in problems(quizzes(_quiz("t.9", options, bad)))[0], bad
    for good in ("'Still critically damped' forgets that the inertia doubled.", "The second term of B(q) is zero."):
        assert problems(quizzes(_quiz("t.9", options, good))) == [], good


_KNOWN = {      # notebooks written under the earlier rule ("never the longest"), whose quizzes are being rewritten
    1: "the correct option is the shortest in most quizzes of notebook 1 (a fix round after its final review)",
    2: "the correct option is the shortest in most quizzes of notebook 2 (its final-review fix round)",
    3: "the correct option is the shortest in all prose quizzes of notebook 3 (its final-review fix round)",
}


@pytest.mark.parametrize("n", [pytest.param(n, marks=pytest.mark.xfail(strict=True, reason=_KNOWN[n]))
                               if n in _KNOWN else n for n in sorted(assemble.NOTEBOOKS)])
def test_no_quiz_of_the_notebook_can_be_answered_without_reading_it(n):
    found = quizzes(assemble.build(n).cells)
    assert not problems(found), f"notebook {n}:\n" + "\n".join(problems(found))
    prose, shortest, longest, letters = tells(found)
    assert shortest <= most(prose), f"notebook {n}: the correct option is the shortest in {shortest} of {prose} quizzes"
    assert longest <= most(prose), f"notebook {n}: the correct option is the longest in {longest} of {prose} quizzes"
    if len(found) >= 8:
        assert max(letters.values()) <= most(len(found)), (
            f"notebook {n}: one letter is the answer too often ({letters}); give some quizzes shuffle=1")
