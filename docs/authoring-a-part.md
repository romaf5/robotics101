# Authoring a Part

Every Part is a notebook section and a narrated video. Read this file, then the two reference files, and copy
their shape:

- `tools/notebook_builder/nb1/sec02_transforms.py` (the section)
- `tools/manim_scenes/part02_transforms.py` (the scene)

Also useful: `tools/notebook_builder/README.md`, `tools/manim_scenes/README.md`, and the docstrings in
`tools/manim_scenes/style.py` and `r101/plot3d.py`.

## Commands

Run from the repository root with the project's Python. `N` is the notebook number, `P` the Part number.

```bash
# notebook: assemble and execute both variants (0 errors twice; the count = number of exercises in the notebook)
.venv/bin/python tools/notebook_builder/assemble.py N --out scratch/nbN.ipynb
.venv/bin/python tools/notebook_builder/run_nb.py scratch/nbN.ipynb scratch/nbN.out.ipynb
.venv/bin/python tools/notebook_builder/assemble.py N --solutions --out scratch/nbN.sol.ipynb
.venv/bin/python tools/notebook_builder/run_nb.py scratch/nbN.sol.ipynb scratch/nbN.sol.out.ipynb
grep -c "PASS - all tests passed" scratch/nbN.sol.out.ipynb

# video: iterate on the 480p preview
.venv/bin/python tools/manim_scenes/script.py P                 # narration with word counts -> media/script.md
.venv/bin/python tools/manim_scenes/render.py P                 # 480p15 preview (add --timeout SECONDS to cap it)
.venv/bin/python tools/manim_scenes/preview.py P                # 32-frame sheet of the preview -> media/previews/partPP.png
.venv/bin/python tools/manim_scenes/preview.py P --frames 16 --start 60 --end 120   # one minute, closer -> partPP_60-120.png
.venv/bin/python tools/manim_scenes/qa_audio.py P               # must report 0 flagged

# video: the final render, and the sheets you review and report on
.venv/bin/python tools/manim_scenes/render.py --final P         # 1080p30 -> videos/partPP.mp4 + .srt + .vtt
.venv/bin/python tools/manim_scenes/preview.py --final P        # sheet of videos/partPP.mp4 -> media/previews/partPP_final.png
.venv/bin/python tools/manim_scenes/preview.py --final P --frames 16 --start 60 --end 120   # -> partPP_final_60-120.png
ffprobe -v error -show_entries stream=codec_type,codec_name:format=duration,size -of compact videos/partPP.mp4

# tests: the quick run (everything except the tests marked slow; authors have the development packages installed,
# so the learner's quick run in the README, which also excludes the video tests, is a smaller one)
.venv/bin/python -m pytest -q tests -m "not slow"
```

The tests marked `slow` run `render.render` end to end on two small scenes that fail on purpose, and run the
pick-and-place expert for a hundred episodes; the quick run leaves them out and takes a few minutes. The slow
`tests/test_notebooks.py` executes every notebook, both variants, in fast mode on the CPU; while writing a Part,
the two `run_nb.py` commands above (normal mode) are the check to run. Every contact sheet goes to
`media/previews/`, which git ignores; nothing is written beside the videos, so `git add videos` stages only the
mp4, srt and vtt.

A frame at full resolution, for checking a detail:
`ffmpeg -ss 198 -i videos/partPP.mp4 -frames:v 1 -vf scale=1280:-1 scratch/frame.png`.

`render.py` never hangs. If the scene raises, it prints `part P: FAILED (<reason>; see <log>)` with the end of the
traceback and exits non-zero; `<log>` is the full path of `media/logs/partPP.log`, or of
`media/logs/partPP_final.log` for a final render. A Part that runs past its time limit (`--timeout
SECONDS`, default 1800 for a preview and 3600 for a final) is killed and reported the same way. A second render of
the same Part at the same quality is refused while one is running, so do not start a preview twice; a preview and a
final of the same Part may run together.

## Notebook section

### Skeleton

```python
"""Part P · Title.  One line on what the Part builds."""
from common import md, code, src, video, quiz_cells, exercise_cells

PART = P
CELLS = []

CELLS.append(md(r"""
---
# Part P · Title

Why this matters, with one concrete situation. **What you build**: a short list. Notation, if any is new.
"""))
CELLS.append(video(P))

CELLS.append(md(r"""## P.1 First idea ... intuition, then the maths"""))
CELLS.append(src("module", "function"))                 # the package's code, defined in the notebook
CELLS.append(code(r"""...one small experiment that calls it and prints or plots..."""))
CELLS.append(md(r"""**What to notice** ... only what the output above shows"""))
CELLS += quiz_cells("P.1", "question", ["correct", "wrong", "wrong", "wrong"], "A", "explanation")
CELLS += exercise_cells("P.1", task_md, starter, tests, solution, "function_name")
CELLS.append(md(r"""## On a real robot ..."""))
CELLS.append(md(r"""## Takeaways ... **Next: Part P+1** ..."""))
```

### Rules

- **Order of a Part:** header and motivation, `video(P)`, numbered subsections, "On a real robot", takeaways and a
  bridge to the next Part. At least two quizzes and one exercise.
- **The video cell is `video(P)`.** It produces a code cell that calls `lesson(P)`, which plays
  `videos/partPP.mp4` with captions and shows a "not here yet" note until the final render exists, so the
  notebook executes before the video is made. Do not write video HTML yourself.
- **Shape of a subsection:** why and the maths in Markdown, then `src(...)`, then one small experiment cell, then
  "**What to notice**".
- **Write "what to notice" after reading the output.** Check every number in it against the printed output, and
  every sign and direction too ("opposite", "larger", "first"). Prefer pointing at printed values over retyping them.
- **Every Part must run after a kernel restart with only the notebook's setup cells.** Do not use a helper that
  another Part's cell defines. Code shared by several Parts lives in the `r101` package: algorithms shown with
  `src(...)`, plotting helpers imported in the cell that uses them (`from r101.plot3d import axes_3d, draw_frame`).
  Add a plotting helper that more than one Part needs to `r101/plot3d.py` (3-D) or `r101/plot2d.py` (2-D, such
  as `draw_planar_arm`), with a test. Such modules must not import torch or mujoco.
- **A cell may not depend on a module-level name that another Part's cells rebind; give Part-local globals
  Part-specific names, or pass them as arguments.** All Parts of a notebook share one kernel, and a learner goes
  back after Run All and re-runs an earlier cell: if a later Part has rebound `dt`, `lengths`, `q_start` or a
  helper such as `draw_arm`, that cell fails far from the cause or quietly prints something else. A name a
  cell assigns before it reads it (`fig`, `ax`, a loop variable) is safe; a name it reads from an earlier cell,
  directly or inside a function it calls, must belong to its own Part (`arm_lengths`, `q_arm`, `panda_model`).
  Imports of one package object and `src(...)` cells bind the same function every time, so they are no
  rebinding. `tests/test_cross_part_names.py` checks it statically: for every notebook, that no cell reads a name
  that a later Part rebinds; and for the notebooks in its `_STRICT` list (a notebook joins when it is assembled),
  the stricter rule that no cell reads a name that another Part, or a later cell of its own Part, binds to
  another object. Write a new Part to the stricter rule.
- **Cells are small and fast.** One idea per cell, each under about 5 seconds.
- **Mark a cell that measures this machine's speed.** A cell that times something prints different numbers on every
  run. Print a time with its unit ("0.31 s", "12 ms per call"): the re-run test masks those in any cell that reads
  a clock, itself or through a function that an earlier cell defines (Part 22's `map_run` times every decision),
  and nothing needs marking. A cell whose live numbers have no unit of time (steps per second, a column
  of milliseconds under a header, "3.4 times as long") or whose figure plots them is a measurement: build it as
  `measured(code(...))` from `common`, with `figures=True` when its figure is measured too (Part 14's throughput
  plot). The re-run test then compares its printed words with every number masked and the number of its measured
  figures; everything else it shows, and every other cell, stays compared in full. Keep the measurement in a cell
  of its own, apart from results that do not depend on the clock, so that the mark covers no more than it must.
- **Print checks as sentences:** `print("R(a) R(b) == R(a + b):", np.allclose(...))`.
- **No "-0." in printed arrays:** write `.round(2) + 0.0`.
- **Say which frame a vector is written in** whenever it could be either (world axes or body axes), in one clause.
- **Figures show one thing each.** Use `PALETTE` and `finish`; coordinate axes are x red, y green, z blue
  (`r101.plot3d.XYZ`). In 3-D do not put text at arrow tips; use a legend with coloured proxies or offsets chosen
  by hand. Check that the thing you want to show is not edge-on to the view. Look at every figure you produce.
- **Clips:** build frames with `r101.plot3d.clip_3d` (or your own loop with `fig_to_frame`, creating the figure
  once and closing it) and show them with `show_video(frames, fps=20, width=480)`: at most 480 px wide, 3 to 5
  seconds. Creating a matplotlib 3-D figure costs more than drawing it, so never create one per frame.
- **Quizzes:** four options, each wrong one a statement that is true in a neighbouring situation. Write the correct
  option first as "A" (the builder shuffles, so an explanation names an option by what it says, never by its
  place or letter). The correct option must not stand out by its length, either way: advice and reasons go in the
  explanation (which should also say why each tempting option fails), and a wrong option is written with as much
  care, and as many words, as the right one. `tests/test_quizzes.py` checks the assembled notebook: in a quiz the
  correct option may be at most 20 % shorter than the shortest wrong option and at most 20 % longer than the
  longest (a quiz whose four options are all 30 characters or fewer, numbers say, is exempt); over the notebook it
  may be the shortest, or the longest, in at most two quizzes of five, and one letter may be the answer no more
  often than that (`quiz_cells(..., shuffle=1)` gives a quiz another order). Do not ask about the exact example
  the preceding paragraph just worked: change the axes, the numbers or the direction so that the rule has to be
  applied.
- **Exercises:** a starter that raises `NotImplementedError`, tests in a function named `_tests`, a reference
  solution. The exercise must not be answerable by copying a worked cell above it (change the direction, the
  unknown or the frame), nor by transcribing a formula its own text prints: let it need an idea of the Part, and
  let the exercises of a notebook get harder as it goes. If a package function is the answer, show it with `src`
  after the exercise, not before, and give the learner's function another name (`my_inv_T`, `my_pose_error`), so
  that re-running the exercise never replaces the package's function that later cells use.
  Order the assertions from the most basic failure to the most specific. Add assertions that recognise a
  particular wrong answer and name the mistake, each guarded so that it fires only for that mistake, with a general
  message last. Test data must not be special where a wrong formula would coincide with the right one: in the case
  meant to tell them apart, no identity, symmetric or 180-degree rotations and no zero or equal components. (A
  simpler first case without rotations, for readable messages, is allowed only if none of its named messages can
  fire for a different mistake: put the named-mistake guards on the case with general data and leave the simple
  case its general message, as in Exercise 2.2.) Run the tests against two or three wrong solutions before trusting
  the messages, among them the transposed, negated and swapped variants of the solution.
- **The video must not give away a quiz answer.**

## Scene

### Skeleton

```python
"""Part P - title.  One line per act."""
from style import *                                    # first: it also puts the repository on sys.path
from r101.module import thing

VALUE = thing(...)                                     # everything shown is computed by r101 at render time
assert np.isclose(VALUE, 120)                          # every fact the narration states in words is asserted


class PartPP(R101Scene):
    def construct(self):
        title_card(self, P)                            # also stores self.header
        self.hook()
        self.first_act()
        end_act(self)                                  # clear the stage before the takeaway is spoken
        with self.say("The takeaway, as a full sentence.") as tr:
            takeaway(self, "The takeaway, under 60 characters.", keep=[self.header],
                     hold=max(2.0, tr.duration - 1.2))
        with self.say("One line that places the Part in the loop and points to the next one."):
            loop_outro(self, P)

    def first_act(self):
        thing_on_screen = ...
        with self.say("A line of narration, as a string literal.") as tr:
            self.play(FadeIn(thing_on_screen), run_time=1.2)
            self.wait(max(0.1, tr.get_remaining_duration() - 2.0))
            self.play(..., run_time=2.0)               # what the last clause talks about
        end_act(self)                                  # last line of every act; keeps the header
```

### Rules

- **Structure:** title card, a question as the hook, three or four acts, a one-line takeaway, the loop outro.
  450 to 800 narration words, 3 to 5 minutes. One method per act; `end_act(self)` as its last line. Do not define a
  method named `clear` (Manim has one with a different meaning).
- **Narration** is plain spoken English in string literals: no symbols, no Greek letters, numbers in words. An
  acronym missing from `PRONUNCIATION` is added there. `tests/test_scenes.py` enforces this.
- **Captions** (`.srt`, `.vtt` and the mp4's subtitle track) are the narration as written, except that a Part named
  by its number is captioned as the notebook writes it: say "from part two" and the caption reads "from Part 2"
  (`voice.caption`). A generic "part" ("in the next part") stays as it is.
- **Pictures explain, narration points.** Never leave a narration clause without its picture for more than about
  4 seconds. If the narration says "these numbers encode X", show the encoding. Split a long line into two
  `say` blocks when its halves need different stages.
- **Keeping narration and animation in step:** inside `with self.say(...) as tr:` play what belongs to the first
  clause, then `self.wait(max(0.1, tr.get_remaining_duration() - X))`, where X is the run time of what belongs to
  the last clause, then play that. A line lasts about its word count divided by 2.7, in seconds.
- **Takeaway:** end the act first, then start the takeaway's `say`, so no word plays over the old stage. Keep the
  on-screen takeaway under about 60 characters; the spoken sentence may be longer.
- **Colours** come from `style.py` only:
  - role colours for physical quantities (`Q_C`, `X_C`, `F_C`, `EST_C`, `LEARN_C`, `REF_C`) and `AXIS_COLORS` for
    the axes of a triad;
  - `INK` for ordinary text and lines (never `WHITE`), `MUTED` and `FAINT` for secondary things;
  - `EMPH` for emphasis that is not a physical quantity (a key sentence, a highlight box, "this arrow");
  - yellow means task space (`X_C`). Use `LIT_C` only for the hook question, the takeaway and the lit loop box.
- **Numbers on screen are computed**, formatted from `r101` results; none is typed.
- **Animating anything computed:** `rebuild(mob, lambda alpha: build(alpha))`. Do not `Transform` between two
  rotated shapes; they shear. `build` must return the same structure on every frame. After `rebuild`, mobject
  handles (`.axes`, `.edges`) stay valid, but NumPy handles (`.corners`, `.joints`) are stale: recompute them.
- **Numbers that change:** `num_matrix(...)` with `.set_values(M)`; `Integer` or `DecimalNumber` with `.set_value`.
  - Copying a `num_matrix` is safe. Its bounding box is exactly what is drawn, so `next_to` and `arrange` leave
    the gap you ask for, for column and row vectors too.
  - To box part of a matrix use `m.block(rows, cols)`. By default the box is inset by 0.12 of a cell height:
    clear of the brackets by that much, with twice that between two neighbouring blocks.
  - Never size a `SurroundingRectangle` or place a tag from a number that will change. Size it from the matrix
    cells (`block`) or from the widest value the entry will show (a minus sign adds width).
  - Do not `FadeIn` or `Transform` a mobject while an updater rewrites its digits: fade in first, add the updater
    after.
  - An updater runs only on a mobject that is in the scene: `self.add` the mobject that carries it.
  - After `set_value`, re-anchor the number (`.next_to(label, RIGHT)`); `set_values` does this itself.
- **One animation, several things changing:** for each `play`, Manim paints once, into a static background,
  every mobject that comes before the first moving one in the scene's drawing order, and redraws only the rest on
  each frame. Moving are the mobjects the animations are built on (with their submobjects), anything that has an
  updater or contains one, foreground mobjects, and everything drawn after the first of these. A mobject changed
  only from inside another mobject's update function (`row.set_values(...)`, `counter.set_value(...)`,
  `figure.become(...)` inside an `UpdateFromAlphaFunc` or a `rebuild` built on something else) is not seen as
  moving, and if it was added before the first moving one it stays frozen until the animation ends. Build the
  animation on one `VGroup` holding everything that changes, so that nothing depends on the order of `add` calls,
  and check frames from the middle of every such animation.
- **`always_redraw` and intro animations do not mix:** grow a static copy, then swap in the live mobject.
- **3-D:** no `ThreeDScene`. Build with `triad`, `box3d`, `ring3d`, `path3d` at the origin and `.shift(o)` to a
  screen position; `proj` sends +y up and to the right, so leave room there. A 3-D helper that other Parts could
  use goes into `style.py` with a docstring and a test.
- **Layout:**
  - The safe area is |x| ≤ 6.6, |y| ≤ 3.5, and it applies to matrices and caption rows too. The header occupies
    the top-left corner.
  - Body text 30 to 40, large numbers 44 to 52, small tags 26 to 28; nothing smaller than 26.
  - Anything centred at x = c with width w must satisfy |c| + w/2 ≤ 6.6 (and the same in y with 3.5). Work it
    out before placing a panel. Two layouts from the reference: a 2×2 matrix with cells 1.9 wide (3.8 in all)
    centred at x = 4.2 reaches 6.1; a 4×4 matrix with cells 1.4 wide (5.6 in all) centred at x = 3.6 reaches 6.4,
    so its "T =" has to go on the left. Two side-by-side 3-D stations sit at x = −3.9 and x = +2.9.
  - A label sits next to the thing it names. If it cannot, draw a thin leader line. A label near two things reads
    as naming the nearer one.
  - When the last thing to appear in an act matters, `self.wait(1.0)` before `end_act`.
- **Tests that build mobjects** go in `tests/test_scenes.py`, where a module fixture points Manim's caches at a
  temporary directory; a new test module that builds mobjects needs the same fixture, or it writes into `media/`.

## Review checklist before you report

Notebook

1. Both variants execute with 0 errors; every exercise prints PASS in the solutions variant; every code cell takes
   under about 5 seconds.
2. You have read every output and looked at every figure and at several frames of every clip.
3. Every sentence in every "what to notice" matches the output above it: numbers, signs, directions.
4. The Part runs with only the setup cells before it (search the section for names it does not define or import).
   `python -m pytest -q tests/test_cross_part_names.py` passes: no cell reads a name that a later Part rebinds
   (the test lists each cell, name and rebinding cell). Every assembled notebook has two checks: the static test
   of names (`tests/test_cross_part_names.py`, with the stricter rule for the notebooks in `_STRICT`) and an
   executed re-run test over all its Parts
   (`tests/test_notebooks.py::test_every_code_cell_can_be_rerun_alone_after_run_all`, slow: after Run All it
   re-runs every code cell alone and expects no error and the same printed text and figures; only the time
   values of a cell that reads a clock (itself or through a function the notebook defines) are masked, a cell
   marked `measured(...)` has every number it prints masked and its measured figures counted, and a clip that
   MuJoCo renders is not compared byte for byte, because a renderer's first frames differ by a few colour
   levels). The static test cannot see one
   rule, so check it by hand: a cell must not continue mutable state that another cell left behind (a
   simulation's data, a list it appends to, a random generator advanced elsewhere); a cell that needs such state
   restores it from a snapshot first, and a cell that draws random numbers creates its own generator.
5. After any edit to a section, assemble and execute its notebook again and commit it: `tests/test_builder.py`
   checks that every committed notebook has exactly the cells, sources and metadata its sections build today.
6. No quiz gives its answer away by the length of an option or by its letter (`tests/test_quizzes.py` over the
   assembled notebook); no quiz repeats the example just worked; no exercise can be answered by copying a cell
   above it. The exercise tests were run against wrong solutions.

Video

7. `script.py` shows 450 to 800 words; `qa_audio.py` reports 0 flagged; duration is between 3:00 and 5:00.
8. The sheets you review and report on come from the committed final video: after the final render, delete the
   old sheets and make an overview and fine sheets covering the whole video (16 frames per minute) with
   `preview.py --final`. Sheets of a preview are for iterating only.
9. Go through the sheets tile by tile with the script beside you: overlapping text; anything outside the safe
   area; leftovers from the previous act; a triad that reads left-handed; a stretch of more than about 4 seconds
   where the narration has no picture; a label that sits nearer to something else than to what it names.
10. Wherever text meets a box, a bracket or an arrow, look at a 720p (or larger) frame from the final video: a
    480-pixel tile hides a line through a digit. Look also at frames from the middle of every animation whose update
    function changes more than one mobject: nothing in them may stay frozen.
11. Yellow appears only on task-space quantities, the hook question, the takeaway and the lit loop box.
12. `videos/partPP.mp4` (under 15 MB; video, audio and subtitle streams), `.srt` and `.vtt` exist.

Everything

13. `.venv/bin/python -m pytest -q tests -m "not slow"` passes with no warnings (authors have the development packages
    installed; the learner's quick run in the README also excludes the `video` tests).
14. Shared files (`r101/core.py`, `r101/quiz.py`, `r101/viz.py`, `common.py`, `voice.py` apart from
    `PRONUNCIATION`) are unchanged; anything you need in them is in your report.
