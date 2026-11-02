import ast, pathlib, pytest
pytestmark = pytest.mark.video
SCENES = pathlib.Path(__file__).resolve().parents[1] / "tools" / "manim_scenes"


@pytest.fixture(autouse=True, scope="module")
def _manim_media_in_tmp(tmp_path_factory):
    """In-process Tex and Text (num_matrix, labels) cache under Manim's media_dir, ./media by default.  Keep them out
    of the repository's media/: its Tex/ holds per-scene folders (R101Scene.setup), and on a cache miss Manim's Tex
    clean-up unlinks every non-SVG entry there and fails on those folders."""
    from manim import config
    old = config.media_dir
    config.media_dir = str(tmp_path_factory.mktemp("manim_media"))
    yield
    config.media_dir = old

def narration(path):
    out = []
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr in ("say", "narrate") and node.args:
            a = node.args[0]
            assert isinstance(a, ast.Constant) and isinstance(a.value, str), f"{path.name}:{node.lineno} narration must be a string literal"
            out.append((node.lineno, " ".join(a.value.split())))
    return sorted(out)

def test_spoken_uses_longest_match():
    import voice
    assert voice.spoken("SE(3) and RRT* in MuJoCo") == "S E three and R R T star in moo jo co"

def test_spoken_respects_word_boundaries():
    import voice
    assert voice.spoken("a PDF file") == "a PDF file"
    assert voice.spoken("the URL") == "the URL"
    assert voice.spoken("PD control") == "P D control"
    assert voice.spoken("an A* search, 50% of the time") == "an A star search, 50 percent of the time"

def test_unreadable_flags_symbols_and_unknown_acronyms():
    import voice
    assert voice.unreadable("torque τ grows") == ["τ"]
    assert voice.unreadable("the XYZQ method") == ["XYZQ"]
    assert voice.unreadable("PID and IK on a 7-DoF arm, 3 times.") == []

def test_spoken_expands_plurals_and_possessives():
    import voice
    assert voice.spoken("VLAs") == "V L As"
    assert voice.spoken("two VLAs and GPUs, three PIDs") == "two V L As and G P Us, three P I Ds"
    assert voice.spoken("the GPU's memory") == "the G P U's memory"
    assert voice.spoken("RRTs and RRT* trees") == "R R Ts and R R T star trees"
    assert voice.spoken("one DoF, six DoFs") == "one degrees of freedom, six degrees of freedom"
    assert voice.spoken("the CoM and two CoMs") == "the center of mass and two centers of mass"
    assert voice.spoken("e.g. 50% vs. A*") == "for example 50 percent versus A star"  # symbol-ending keys unchanged
    assert voice.spoken("LiDAR, an IMU, URDF and MJCF") == "lie dar, an I M U, U R D F and M J C F"
    assert voice.spoken("the PDFs") == "the PDFs"  # still no match inside a longer word

def test_unreadable_flags_plural_acronyms():
    import voice
    assert voice.unreadable("the XYZs") == ["XYZs"]
    assert voice.unreadable("the XYZ's output") == ["XYZ"]
    assert voice.unreadable("two VLAs, the GPU's memory, PIDs and DoFs") == []

def test_unreadable_flags_arrows_and_operators():
    import voice
    assert voice.unreadable("sense -> estimate") == ["->"]
    assert voice.unreadable("plan <- goal => act") == ["<-", "=>"]
    assert voice.unreadable("x^2 + y = 3") == ["+", "=", "^"]
    assert voice.unreadable("the optimum q* and x_t") == ["*", "_"]
    assert voice.unreadable("A* and RRT* search, a 7-DoF arm") == []
    assert voice.unreadable("PID and IK on a 7-DoF arm, 3 times.") == []

def test_unreadable_uses_the_same_word_boundaries():
    import voice
    assert voice.unreadable("a PDF file") == ["PDF"]
    assert voice.unreadable("the URL") == ["URL"]
    assert voice.unreadable("PD control") == []

NUMBER_WORDS = ("one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen "
                "seventeen eighteen nineteen twenty").split()


@pytest.mark.parametrize("n", range(1, 23))
def test_caption_writes_a_numbered_part_as_the_notebook_does(n):
    import voice
    words = NUMBER_WORDS[n - 1] if n <= 20 else f"twenty-{NUMBER_WORDS[n - 21]}"
    for w in {words, words.replace("-", " ")}:                              # with and without the hyphen
        assert voice.caption(f"In part {w}, the arm moved.") == f"In Part {n}, the arm moved."
        assert voice.caption(f"Part {w} showed it") == f"Part {n} showed it"
        assert voice.caption(f"like the one from part {w}.") == f"like the one from Part {n}."


def test_caption_leaves_every_other_part_alone():
    import voice
    for text in ["In the next part, we chain them.", "Each part ahead rebuilds one piece.", "the moving part",
                 "the error has six parts.", "apart from a simple average in part", "a part one-sided",
                 "part twenty three", "part of one arm", "the parts one by one", "particle one"]:
        assert voice.caption(text) == text
    assert voice.caption("apart from a simple average in part one, every controller") == \
        "apart from a simple average in Part 1, every controller"
    assert voice.caption("In part six we tuned two by hand. In part four, the Jacobian") == \
        "In Part 6 we tuned two by hand. In Part 4, the Jacobian"


def test_say_speaks_the_line_and_captions_it():
    import contextlib, voice
    seen = {}

    class Fake:
        @contextlib.contextmanager
        def voiceover(self, text, subcaption):
            seen.update(text=text, subcaption=subcaption)
            yield "tracker"

    with voice.R101Scene.say(Fake(), "Like the PD   controller from part six.") as tr:
        assert tr == "tracker"
    assert seen == {"text": "Like the P D controller from part six.",                     # the voice: unchanged
                    "subcaption": "Like the PD controller from Part 6."}


def test_importing_the_tools_loads_no_tts():
    import sys, voice, render
    assert voice.KokoroService._pipe is None and "kokoro" not in sys.modules

def test_style_contract():
    import numpy as np, style
    assert len(style.PARTS) == 22 and set(style.LOOP) == set(range(1, 23))
    d = style.loop_diagram({"control", "model"})
    assert set(d.boxes) == {"sense", "estimate", "plan", "control", "act", "model"}
    assert d.boxes["control"].lit and d.boxes["model"].lit and not d.boxes["plan"].lit
    assert all(lit <= set(d.boxes) for lit in style.LOOP.values())
    assert np.allclose(style.proj([1, 2, 3]), [1 + 0.9, 3 + 0.6, 0])

def test_loop_diagram_boxes_pad_their_text_alike():
    import numpy as np, style
    d = style.loop_diagram(set(style.LOOP[3]))
    pad = {k: (b.box.width - b.text.width) / 2 for k, b in d.boxes.items()}
    tightest = min(pad[k] for k in style.LOOP_BOXES)                       # "estimate", the widest word
    assert pad["model"] >= 0.95 * tightest, pad                            # not squeezed against its border
    for k in style.LOOP_BOXES:                                             # and clear of every other box
        a, b = d.boxes[k].box, d.model.box
        assert a.get_left()[0] > b.get_right()[0] or a.get_right()[0] < b.get_left()[0] or \
            a.get_bottom()[1] > b.get_top()[1] or a.get_top()[1] < b.get_bottom()[1]
    assert d.width <= 13.2 and d.height <= 7.0                             # still inside the safe area

def test_proj_draws_right_handed_frames():
    import numpy as np, style
    x, y, z = (style.proj(e)[:2] for e in np.eye(3))
    assert x[0] > 0 and abs(x[1]) < 1e-9          # x points right
    assert z[1] > 0 and abs(z[0]) < 1e-9          # z points up
    assert y[0] > 0 and y[1] > 0                  # +y recedes: up and to the right
    assert x[0] * z[1] - x[1] * z[0] > 0          # 2-D cross product of projected x and z is positive

@pytest.mark.parametrize("n", [1, 2, 3, 4])
def test_planar_arm_joints(n):
    import numpy as np, style
    arm = style.planar_arm([np.pi / 2] + [0.0] * (n - 1), [1.0] * n, base=[1, 0, 0])
    assert arm.joints.shape == (n + 1, 3)
    assert np.allclose(arm.joints, [[1, k, 0] for k in range(n + 1)])
    assert np.allclose(arm.joints[-1], arm.ee.get_center())
    assert len(arm.points) == 0                   # .points is Manim's own (empty for a VGroup), not the joints
    arm.shift([0, -1, 0]); arm.get_center()       # bounding box works for any number of links

@pytest.mark.parametrize("n", [1, 3])
def test_arm_to_moves_rigidly_and_updates_joints(n):
    import numpy as np, style
    L = [1.0, 0.8, 0.6][:n]
    q0, q1 = np.zeros(n), np.linspace(1.2, -0.5, n)
    arm = style.planar_arm(q0, L, base=[-2, -1, 0], scale=0.5).shift([1, 1, 0])
    anim = style.arm_to(arm, q1)
    anim.interpolate_mobject(0.5)
    links = [np.linalg.norm(l.get_end() - l.get_start()) for l in arm.links]
    assert np.allclose(links, 0.5 * np.array(L))  # no stretching mid-move
    anim.interpolate_mobject(1.0)
    expected = style.planar_arm(q1, L, base=[-1, 0, 0], scale=0.5).joints
    assert np.allclose(arm.q, q1) and np.allclose(arm.joints, expected)
    assert np.allclose(arm.ee.get_center(), expected[-1])

def test_contact_sheet_frames_cover_the_whole_video():
    import preview
    idx = preview.frame_indices(268, 15.0, 32)                # a 17.9 s preview at 15 fps
    assert len(idx) == 32 and idx[-1] == 267 and 0 < idx[0] <= 15   # first tile within 1 s, last = final frame
    idx = preview.frame_indices(3600, 15.0, 32)               # 4 minutes: still 32 tiles, ending on the last frame
    assert len(idx) == 32 and idx[-1] == 3599 and idx[0] == 15
    idx = preview.frame_indices(3600, 15.0, 8, start=60, end=120)
    assert len(idx) == 8 and idx[0] > 900 and idx[-1] == 1800

def test_srt_to_vtt():
    import render
    vtt = render.srt_to_vtt("1\n00:00:01,500 --> 00:00:02,250\nhello\n")
    assert vtt.startswith("WEBVTT\n\n") and "00:00:01.500 --> 00:00:02.250" in vtt

@pytest.mark.parametrize("path", sorted(SCENES.glob("part[0-9][0-9]_*.py")), ids=lambda p: p.name)
def test_scene_file_contract(path):
    import voice
    n = int(path.name[4:6]); src = path.read_text()
    assert f"class Part{n:02d}(" in src
    lines = narration(path)
    bad = [(ln, voice.unreadable(t)) for ln, t in lines if voice.unreadable(t)]
    assert not bad, f"narration the voice cannot read: {bad}"
    if n > 0:
        words = sum(len(t.split()) for _, t in lines)
        assert 450 <= words <= 800, f"{path.name}: {words} narration words"
        assert "loop_outro(self" in src and "title_card(self" in src

def test_box3d_ring3d_path3d_are_projected_3d_shapes():
    import numpy as np, style
    from r101.geometry import rotz
    box = style.box3d(rotz(np.pi / 2), p=[1, 0, 0], size=(2, 1, 0.5))
    assert len(box.edges) == 12 and box.corners.shape == (8, 3)
    assert np.allclose(np.abs(box.corners - [1, 0, 0]).max(axis=0), [0.5, 1, 0.25])   # x and y extents swapped by the turn
    ends = {tuple(np.round(e.get_start(), 6)) for e in box.edges} | {tuple(np.round(e.get_end(), 6)) for e in box.edges}
    assert ends == {tuple(np.round(style.proj(c), 6)) for c in box.corners}
    ring = style.ring3d([0, 0, 2], radius=1.5, p=[0, 0, 1])                          # horizontal circle at height 1
    pts = np.array(ring.get_anchors())
    assert np.allclose(ring.get_center(), style.proj([0, 0, 1]), atol=1e-2)
    assert np.isclose(pts[:, 1].max() - pts[:, 1].min(), 2 * 1.5 * 0.30, atol=0.01)  # screen height: the y diameter, receding
    assert np.allclose(pts[0], pts[-1])                                              # closed
    arc = style.ring3d([0, 0, 1], radius=1.0, angle=np.pi / 2, start=[1, 0, 0])
    assert np.allclose(arc.get_start(), style.proj([1, 0, 0])) and np.allclose(arc.get_end(), style.proj([0, 1, 0]))
    path = style.path3d([[0, 0, 0], [1, 0, 0], [1, 1, 1]])
    assert np.allclose(path.get_start(), 0) and np.allclose(path.get_end(), style.proj([1, 1, 1]))

def test_num_matrix_updates_in_place(tex_tmp):
    import numpy as np, style
    m = style.num_matrix(np.eye(2), places=2, colors=style.AXIS_COLORS[:2]).shift([2, 1, 0])
    assert len(m.entries) == 2 and len(m.entries[0]) == 2 and len(m.columns) == 2
    centre = m.entries[1][0].get_center().copy()
    m.set_values([[0.5, -0.25], [-1e-9, 3.0]])
    assert m.entries[0][1].get_value() == -0.25
    assert m.entries[1][0].get_value() == 0 and not np.signbit(m.entries[1][0].get_value())   # no "-0.00" on screen
    assert np.allclose(m.entries[1][0].get_center()[1], centre[1], atol=0.05)                # stays in its slot
    assert m.entries[0][0].get_x() < m.entries[0][1].get_x() and m.entries[0][0].get_y() > m.entries[1][0].get_y()

def test_rebuild_replaces_the_mobject_every_frame():
    import numpy as np, style
    dot = style.Dot([0, 0, 0])
    anim = style.rebuild(dot, lambda a: style.Dot([2 * a, 0, 0]), rate_func=style.linear)
    anim.interpolate_mobject(0.25)
    assert np.allclose(dot.get_center(), [0.5, 0, 0])

@pytest.fixture
def tex_tmp(tmp_path, monkeypatch):
    """Compile TeX for new digit strings into a temporary directory, not into the repository's media/ cache."""
    import style
    monkeypatch.setattr(style.config, "tex_dir", str(tmp_path / "Tex"))

def test_num_matrix_copy_is_independent(tex_tmp):
    import numpy as np, style
    m = style.num_matrix(np.eye(2))
    c = m.copy()
    c.set_values([[5, 6], [7, 8]])
    assert [[e.get_value() for e in row] for row in m.entries] == [[1, 0], [0, 1]]
    assert [[e.get_value() for e in row] for row in c.entries] == [[5, 6], [7, 8]]
    assert isinstance(m, style.NumMatrix) and c.entries[0][0] is not m.entries[0][0]

def test_num_matrix_block_is_sized_from_the_slots_not_the_digits(tex_tmp):
    import numpy as np, style
    m = style.num_matrix(np.zeros((4, 4)), cell=(1.4, 0.8)).shift([1, -0.5, 0])
    wide = m.block(range(3), range(3), buff=0)
    assert np.isclose(wide.width, 3 * 1.4) and np.isclose(wide.height, 3 * 0.8)
    col = m.block(range(3), [3], buff=-0.05)
    assert np.isclose(col.width, 1.4 - 0.1) and np.isclose(col.get_left()[0], wide.get_right()[0] + 0.05)
    assert np.allclose(wide.get_center(), (m.slots[0].get_center() + m.slots[10].get_center()) / 2)
    before = (wide.width, wide.get_center().copy())
    m.set_values(-np.pi * np.ones((4, 4)))                     # wider digits: a block built now is the same
    again = m.block(range(3), range(3), buff=0)
    assert np.isclose(again.width, before[0]) and np.allclose(again.get_center(), before[1])
    m.scale(0.5)
    assert np.isclose(m.block([0], [0], buff=0).width, 0.7)            # follows the matrix when it is scaled

def test_end_act_keeps_the_header_and_what_is_named():
    import style
    scene = style.Scene()
    scene.header, kept, gone = style.Dot(), style.Dot(), style.Dot()
    scene.add(scene.header, kept, gone)
    played = []
    scene.play = lambda *a, **k: played.append(a)
    style.end_act(scene, keep=[kept])
    assert scene.header in scene.mobjects and kept in scene.mobjects and gone not in scene.mobjects and len(played) == 1

def test_emphasis_colour_is_not_a_role_colour():
    import style
    roles = [style.Q_C, style.X_C, style.F_C, style.EST_C, style.LEARN_C, style.REF_C, *style.AXIS_COLORS]
    assert style.EMPH not in roles and style.INK == style.WHITE and style.LIT_C == style.X_C

# ------------------------------------------------------------------------------------- render.py never hangs

TRACEBACK_TEXT = ("╭──────── Traceback (most recent call last) ────────╮\n"
                  "│ part98_fail.py:9 in construct                     │\n"
                  "╰───────────────────────────────────────────────────╯\n"
                  "RuntimeError: deliberate failure\n")


def test_log_watch_flags_a_traceback_followed_by_silence(tmp_path):
    import render
    log = tmp_path / "part98.log"
    log.write_text("Animation 0: 50%\n")
    w = render.LogWatch(log, stall=30)
    assert w.check(0) is None
    with open(log, "a") as f:
        f.write("Animation 0: 100%\n")
    assert w.check(100) is None and w.check(400) is None    # quiet without a traceback: left to the timeout
    with open(log, "a") as f:
        f.write("Animation 1 ... Trace")                     # the marker split across two reads
    assert w.check(401) is None
    with open(log, "a") as f:
        f.write(TRACEBACK_TEXT[TRACEBACK_TEXT.index("back (most"):])
    assert w.check(402) is None and w.check(431) is None     # 29 s of silence after the traceback
    with open(log, "a") as f:
        f.write("still writing\n")                           # output after the traceback restarts the clock
    assert w.check(432) is None and w.check(461) is None
    assert w.check(462) == "traceback, then no output for 30 s"


def test_traceback_tail_shows_the_end_of_the_last_traceback(tmp_path):
    import render
    log = tmp_path / "part98.log"
    log.write_text("lots of progress\n" * 50 + TRACEBACK_TEXT + "\n\n")
    tail = render.traceback_tail(log, lines=2)
    assert tail == ["╰───────────────────────────────────────────────────╯", "RuntimeError: deliberate failure"]
    log.write_text("no traceback here\nlast line\n")
    assert render.traceback_tail(log, lines=1) == ["last line"]


def test_log_watch_ignores_an_early_traceback_followed_by_progress(tmp_path):
    import render
    log = tmp_path / "part98.log"
    log.write_text("Animation 0: 100%\n" + TRACEBACK_TEXT)          # a traceback Manim logged and carried on from
    w = render.LogWatch(log, stall=30)
    assert w.check(0) is None
    with open(log, "a") as f:
        f.write("Animation 1: 100%  INFO Partial movie file written\n" * 1000)   # ~50 KB of progress after it
    assert w.check(1) is None and w.check(100) is None and w.check(1000) is None   # a quiet stretch: not armed
    with open(log, "a") as f:
        f.write(TRACEBACK_TEXT)                                      # a fresh traceback at the end of the log
    assert w.check(1001) is None and w.check(1030) is None
    assert w.check(1031) == "traceback, then no output for 30 s"


def hang_bound(timeout):
    """The wall-clock limit for a process test whose job has `timeout` seconds: the timeout, render.kill_group's
    grace between SIGTERM and SIGKILL, and 20 s to spare.  These tests run on loaded machines, so a wall-clock
    assertion only catches a hang; none in this file is tighter than this."""
    import inspect, render
    return timeout + inspect.signature(render.kill_group).parameters["grace"].default + 20


def _running(pid):
    """False once `pid` runs nothing: it does not exist, or (Linux) it is a zombie whose killed parent has not been
    reaped yet.  The process can disappear between any two of these calls; whichever call notices it says so."""
    import os, sys
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False                                                # no such process
    except PermissionError:
        pass                                                        # exists, owned by someone else
    if sys.platform.startswith("linux"):
        try:
            stat = pathlib.Path(f"/proc/{pid}/stat").read_text()
        except (FileNotFoundError, ProcessLookupError):
            return False                                            # reaped before or during the read
        fields = stat.rpartition(")")[2].split()
        if not fields or fields[0] == "Z":
            return False                                            # an empty read (reaped mid-read) or a zombie
    return True


def _gone(pid, wait=30.0):
    """True once `pid` runs nothing (see `_running`), checked every 0.2 s for up to `wait` seconds; it has been
    killed already, so it should take none."""
    import time
    deadline = time.monotonic() + wait
    while _running(pid):
        if time.monotonic() > deadline:
            return False
        time.sleep(0.2)
    return True


def test_run_manim_kills_the_whole_process_group_on_timeout(tmp_path):
    import re, sys, time, render
    code = ("import subprocess, time; p = subprocess.Popen(['sleep', '600']); print('CHILD PID', p.pid, flush=True); "
            "time.sleep(600)")
    log = tmp_path / "x.log"
    t0 = time.monotonic()
    # 20 s: two Python start-ups (the parent-death launcher, then the script) must print before the group is killed,
    # even on a machine under heavy load.
    assert render.run_manim([sys.executable, "-c", code], log, timeout=20) == "timed out after 20 s"
    assert time.monotonic() - t0 < hang_bound(20)
    text = log.read_text()
    assert "CHILD PID" in text, f"the job was killed before it started its child; its log:\n{text}"
    assert _gone(int(re.search(r"CHILD PID (\d+)", text).group(1)))
    assert render.run_manim([sys.executable, "-c", "print('done')"], log, timeout=60) is None
    assert render.run_manim([sys.executable, "-c", "raise SystemExit(3)"], log, timeout=60) == "exit code 3"


# A stand-in for render.py's main: run_all on two worker threads, the job a "Manim" that prints its PID and sleeps.
BATCH_SCRIPT = '''
import sys
sys.path.insert(0, sys.argv[1])
import render
log = sys.argv[2]
render.run_all([1], lambda n: (n, render.run_manim(["sh", "-c", "echo MANIM PID $$; exec sleep 123"], log, 600)), 2)
'''


def _start_batch(tmp_path, script=BATCH_SCRIPT):
    import re, subprocess, sys, time
    log = tmp_path / "batch.log"
    proc = subprocess.Popen([sys.executable, "-c", script, str(SCENES), str(log)],
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    deadline = time.monotonic() + 60                 # a Python start-up and an import of render, under load
    while time.monotonic() < deadline:
        m = re.search(r"MANIM PID (\d+)", log.read_text()) if log.exists() else None
        if m:
            return proc, int(m.group(1))
        time.sleep(0.1)
    proc.kill()
    raise AssertionError("the batch never started its job: " + proc.communicate()[1])


@pytest.mark.parametrize("sig", ["SIGTERM", "SIGHUP"])
def test_render_py_takes_its_jobs_down_when_it_is_terminated(tmp_path, sig):
    import signal
    proc, manim = _start_batch(tmp_path)
    proc.send_signal(getattr(signal, sig))
    _, err = proc.communicate(timeout=30)
    assert proc.returncode == 128 + getattr(signal, sig), err
    assert f"stopped by {sig}" in err
    assert _gone(manim)


# The same, with a worker that takes 30 s to return once its Manim is gone: the pool's shutdown waits for it.
SLOW_BATCH_SCRIPT = '''
import sys, time
sys.path.insert(0, sys.argv[1])
import render
log = sys.argv[2]

def job(n):
    reason = render.run_manim(["sh", "-c", "echo MANIM PID $$; exec sleep 123"], log, 600)
    time.sleep(30)
    return n, reason

render.run_all([1], job, 2)
'''


# Two signals of the same kind sent back to back can reach the process as one (the kernel keeps one pending signal
# of a kind), so the cases that cannot wait for the "stopped by" line send different signals; Python runs pending
# handlers in the order of the signal numbers, so for those either signal may count as the first.
@pytest.mark.parametrize("first, second, delay", [
    ("SIGTERM", "SIGHUP", 0.0),              # back to back: the second lands while the first is being handled
    ("SIGHUP", "SIGTERM", 0.0),
    ("SIGTERM", "SIGHUP", 0.005),
    ("SIGHUP", "SIGTERM", 0.05),
    ("SIGTERM", "SIGTERM", None),            # after the "stopped by" line has been read
    ("SIGHUP", "SIGHUP", None),
    ("SIGTERM", "SIGHUP", None),             # either signal as the second; the status is the first one's
    ("SIGHUP", "SIGTERM", None),
])
def test_a_second_signal_during_the_shutdown_exits_quietly(tmp_path, first, second, delay):
    """Whenever the second signal lands (a handler can run inside a print, inside a lock), render.py leaves at once
    with the first signal's status, no traceback, no job left.  The pool waits 30 s for the slow worker otherwise."""
    import signal, time
    proc, manim = _start_batch(tmp_path, SLOW_BATCH_SCRIPT)
    proc.send_signal(getattr(signal, first))
    head = ""
    if delay is None:
        head = proc.stderr.readline()               # printed once the jobs are killed, before the pool shuts down
        assert f"stopped by {first}" in head, head
    elif delay:
        time.sleep(delay)
    t0 = time.monotonic()
    proc.send_signal(getattr(signal, second))
    try:
        _, err = proc.communicate(timeout=25)
    except Exception:
        proc.kill()
        proc.communicate()
        raise
    err = head + err
    assert time.monotonic() - t0 < 15, err          # at once, not after the worker's 30 s
    statuses = {128 + getattr(signal, first)} | ({128 + getattr(signal, second)} if delay is not None else set())
    assert proc.returncode in statuses, (proc.returncode, err)
    assert "Traceback" not in err and "RuntimeError" not in err, err
    assert _gone(manim)


# The interleaving behind a rare failure of the back-to-back cases above (SIGHUP then SIGTERM with no delay, once,
# under load): CPython runs a pending signal's handler at the next check of pending signals, and one such check is
# at the entry of any Python function, so a second signal that lands just as the first handler is called runs its
# handler nested there, before the first handler's first line. A profile hook raises the second signal at exactly
# that moment, every time.
NESTED_BATCH_SCRIPT = '''
import signal, sys, time
sys.path.insert(0, sys.argv[1])
import render
log = sys.argv[2]

def job(n):
    reason = render.run_manim(["sh", "-c", "echo MANIM PID $$; exec sleep 123"], log, 600)
    time.sleep(30)
    return n, reason

def second_signal_at_entry(frame, event, arg):
    if event == "call" and frame.f_code is render._stop.__code__:
        sys.setprofile(None)
        signal.raise_signal(signal.SECOND)

sys.setprofile(second_signal_at_entry)            # the main thread, where Python runs signal handlers
render.run_all([1], job, 2)
'''


@pytest.mark.xfail(strict=True, reason="render.py's _stop raises Stopped, so a second signal's handler run nested at "
                   "its entry aborts it unrecorded: the two signals count as one and render.py waits for its workers "
                   "(the fix, a handler that only records, is proposed in the notebook 4 integration report)")
@pytest.mark.parametrize("first, second", [("SIGHUP", "SIGTERM"), ("SIGTERM", "SIGHUP")])
def test_a_second_signal_whose_handler_runs_at_the_entry_of_the_first_still_counts(tmp_path, first, second):
    """The second signal's handler runs before the first one's has done anything: render.py must still see two
    signals and leave at once, quietly, with either status, its job gone; not count one and wait 30 s for the worker."""
    import signal
    proc, manim = _start_batch(tmp_path, NESTED_BATCH_SCRIPT.replace("SECOND", second))
    proc.send_signal(getattr(signal, first))
    try:
        _, err = proc.communicate(timeout=15)       # at once, not after the worker's 30 s
    except Exception:
        proc.kill()
        _, err = proc.communicate()
        raise AssertionError(f"render.py did not exit within 15 s of the two signals: {err}")
    assert proc.returncode in {128 + getattr(signal, first), 128 + getattr(signal, second)}, (proc.returncode, err)
    assert "Traceback" not in err and "RuntimeError" not in err, err
    assert _gone(manim)


@pytest.mark.skipif(not __import__("sys").platform.startswith("linux"), reason="parent-death signal is Linux-only")
def test_render_py_takes_its_jobs_down_when_it_is_killed(tmp_path):
    proc, manim = _start_batch(tmp_path)
    proc.kill()                                     # SIGKILL: no handler runs; the jobs' parent-death signal fires
    proc.communicate(timeout=30)
    assert _gone(manim)


def test_part_lock_refuses_a_live_holder_and_takes_over_a_stale_one(tmp_path):
    import os, subprocess, sys, render
    lock = tmp_path / "logs" / "part98.lock"
    holder = subprocess.Popen([sys.executable, "-c", "import sys, time; sys.path.insert(0, sys.argv[1]); import render; "
                               "render.acquire_lock(sys.argv[2]); print('locked', flush=True); time.sleep(600)",
                               str(SCENES), str(lock)], stdout=subprocess.PIPE, text=True)
    try:
        assert holder.stdout.readline().strip() == "locked"
        with pytest.raises(render.LockBusy) as busy:
            render.acquire_lock(lock)                 # a second start while the first runs is refused
        assert busy.value.pid == holder.pid and lock.read_text() == str(holder.pid)
    finally:
        holder.kill(); holder.wait()
    assert lock.read_text() == str(holder.pid)        # the holder died without cleaning up: a stale lock
    fd = render.acquire_lock(lock)                    # ... is taken over
    assert lock.read_text() == str(os.getpid())
    with pytest.raises(render.LockBusy):
        render.acquire_lock(lock)                     # the same Part twice in one batch is refused too
    render.release_lock(lock, fd)
    assert not lock.exists()


def test_render_refuses_a_part_that_is_already_rendering(tmp_path, capsys):
    import subprocess, sys, render
    lock = tmp_path / "logs" / "part98.lock"
    holder = subprocess.Popen([sys.executable, "-c", "import sys, time; sys.path.insert(0, sys.argv[1]); import render; "
                               "render.acquire_lock(sys.argv[2]); print('locked', flush=True); time.sleep(600)",
                               str(SCENES), str(lock)], stdout=subprocess.PIPE, text=True)
    try:
        assert holder.stdout.readline().strip() == "locked"
        assert render.render(98, path=tmp_path / "part98_x.py", media=tmp_path) == (98, None)
    finally:
        holder.kill(); holder.wait()
    out = capsys.readouterr().out
    assert f"part 98: FAILED (another preview render of part 98 is running, PID {holder.pid}; see {lock})" in out
    assert not (tmp_path / "logs" / "part98.log").exists()       # Manim was never started


SAY_THEN_FAIL = '''
from style import *


class Part98(R101Scene):
    def construct(self):
        with self.say("This scene is about to fail."):
            self.play(rebuild(Dot(), self.dot_at), run_time=1)   # raises mid-play, with a partial movie open

    def dot_at(self, alpha):
        if alpha > 0.5:
            raise RuntimeError("deliberate failure inside a play")
        return Dot([alpha, 0, 0])
'''

SAY_THEN_HANG = '''
import subprocess, threading
from style import *


class Part98(R101Scene):
    def construct(self):
        child = subprocess.Popen(["sleep", "600"])
        print(f"CHILD PID {child.pid}", flush=True)
        threading.Thread(target=threading.Event().wait, name="never-ends").start()   # non-daemon: blocks exit
        with self.say("This scene is about to fail."):
            self.play(FadeIn(Dot()))
        raise RuntimeError("deliberate failure after the narration")
'''


@pytest.fixture(scope="module")
def render_media(tmp_path_factory):
    return tmp_path_factory.mktemp("media")    # shared, so the second scene reuses the first one's voice clip


@pytest.mark.slow
def test_a_scene_that_raises_inside_a_play_exits_and_is_reported(tmp_path, render_media, capsys):
    # The hang seen on Part 2: manim-voiceover's trailing wait opened a second encoder over the open one.
    import time, render
    scene = tmp_path / "part98_fail.py"
    scene.write_text(SAY_THEN_FAIL)
    t0 = time.monotonic()
    assert render.render(98, path=scene, media=render_media, timeout=180) == (98, None)
    assert time.monotonic() - t0 < hang_bound(180)
    # The property: Manim exits by itself after the traceback ("exit code 1"), instead of being killed by the stall
    # rule or the timeout, which would be reported with those reasons.
    out = capsys.readouterr().out
    assert f"part 98: FAILED (exit code 1; see {render_media / 'logs' / 'part98.log'})" in out
    assert "RuntimeError: deliberate failure inside a play" in out


@pytest.mark.slow
def test_a_scene_that_hangs_after_a_traceback_is_killed(tmp_path, render_media, capsys):
    import re, time, render
    scene = tmp_path / "part98_hang.py"
    scene.write_text(SAY_THEN_HANG)
    t0 = time.monotonic()
    assert render.render(98, path=scene, media=render_media, timeout=300) == (98, None)
    assert time.time() - (render_media / "logs" / "part98.log").stat().st_mtime > 29   # it waited out the stall rule
    assert time.monotonic() - t0 < hang_bound(300)
    out = capsys.readouterr().out
    assert "part 98: FAILED (traceback, then no output for 30 s; see" in out      # killed by the stall rule
    assert "RuntimeError: deliberate failure after the narration" in out
    log = (render_media / "logs" / "part98.log").read_text()
    assert _gone(int(re.search(r"CHILD PID (\d+)", log).group(1)))

@pytest.mark.parametrize("shape", [(2, 1), (3, 1), (1, 3), (1, 1), (4, 4)])
def test_num_matrix_bounding_box_is_what_is_drawn(shape):
    import numpy as np, style
    m = style.num_matrix(np.zeros(shape), places=2, size=44).shift([1, 2, 0])
    drawn = style.VGroup(m.brackets, *[e for row in m.entries for e in row])
    assert abs(m.width - drawn.width) < 1e-6 and abs(m.height - drawn.height) < 1e-6
    assert np.allclose(m.get_center(), drawn.get_center(), atol=1e-6)

def test_next_to_a_column_vector_leaves_the_requested_gap():
    import numpy as np, style
    v = style.num_matrix([[1.2], [0.5]], places=1, size=44)
    eq = style.Dot().next_to(v, style.RIGHT, buff=0.3)
    assert np.isclose(eq.get_left()[0] - v.brackets.get_right()[0], 0.3)

def test_num_matrix_block_survives_scale_copy_and_animate():
    import numpy as np, style
    m = style.num_matrix(np.zeros((3, 1)), cell=(1.4, 0.8))
    assert np.allclose(m.cell, (1.4, 0.8))
    c = m.copy().scale(0.5).shift([3, 0, 0])
    assert np.allclose(c.cell, (0.7, 0.4)) and np.allclose(m.cell, (1.4, 0.8))
    full = c.block(range(3), [0], buff=0)
    assert np.isclose(full.width, 0.7) and np.isclose(full.height, 1.2) and np.allclose(full.get_center(), c.slots[1].get_center())
    anim = m.animate.scale(2).build()                         # the mobject is interpolated, not re-scaled by a method
    anim.begin(); anim.interpolate(1.0); anim.finish()
    assert np.allclose(m.cell, (2.8, 1.6))
    row = style.num_matrix(np.zeros((1, 3)), cell=(1.0, 0.6)).scale(3)
    assert np.allclose(row.cell, (3.0, 1.8))

def test_num_matrix_block_default_margin_keeps_boxes_apart_and_inside_the_brackets():
    import numpy as np, style
    m = style.num_matrix(np.zeros((4, 4)), size=44)
    w, h = m.cell
    left, right = m.block(range(3), range(3)), m.block(range(3), [3])
    margin = 0.12 * h
    assert np.isclose(left.get_left()[0] - m.brackets.get_left()[0], margin)        # clear of the bracket's vertical
    assert np.isclose(m.brackets.get_right()[0] - right.get_right()[0], margin)
    assert np.isclose(right.get_left()[0] - left.get_right()[0], 2 * margin)         # two blocks never touch
    assert margin * 1280 / 14.222 > 8                                                # more than 8 px in a 1280-px frame
    widest = max(e.width for row in style.num_matrix(-0.57 * np.ones((1, 1)), size=44).entries for e in row)
    assert w - 2 * margin > widest + 0.1                                              # and still clear of "-0.57"

def test_preview_output_paths(tmp_path):
    import preview
    from render import MEDIA, VIDEOS, part_files, preview_path
    sheets = MEDIA / "previews"
    assert preview.target("2") == (preview_path(part_files()[2]), sheets / "part02.png")
    assert preview.target("2", start=60, end=120) == (preview_path(part_files()[2]), sheets / "part02_60-120.png")
    assert preview.target("2", final=True) == (VIDEOS / "part02.mp4", sheets / "part02_final.png")
    assert preview.target("2", final=True, start=180) == (VIDEOS / "part02.mp4", sheets / "part02_final_180-0.png")
    clip = tmp_path / "somewhere" / "clip.mp4"                # a video named by path: the sheet still goes to media/previews
    assert preview.target(str(clip)) == (clip, sheets / "clip_file.png")
    assert preview.target(str(clip), end=5) == (clip, sheets / "clip_file_0-5.png")
    # ... with "_file" in its name, so that naming a Part's own video never overwrites that Part's sheets
    assert preview.target("videos/part02.mp4") == (pathlib.Path("videos/part02.mp4"), sheets / "part02_file.png")
    assert preview.target("videos/part02.mp4", start=60, end=120)[1] == sheets / "part02_file_60-120.png"
    with pytest.raises(SystemExit, match="--final takes Part numbers"):
        preview.target(str(clip), final=True)


def test_script_py_help_prints_usage():
    import subprocess, sys
    r = subprocess.run([sys.executable, str(SCENES / "script.py"), "--help"], capture_output=True, text=True,
                       cwd=SCENES, timeout=120)
    assert r.returncode == 0, r.stderr
    assert r.stdout.startswith("usage: script.py") and "Part numbers" in r.stdout

def test_preview_sheet_of_a_video_is_written_where_asked(tmp_path):
    import subprocess, preview
    clip = tmp_path / "v" / "clip.mp4"; clip.parent.mkdir()
    subprocess.run(["ffmpeg", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc=duration=2:size=320x180:rate=15",
                    "-pix_fmt", "yuv420p", str(clip)], check=True, stdin=subprocess.DEVNULL)
    out = preview.sheet(clip, tmp_path / "sheets" / "clip.png", frames=4)
    assert out.exists() and sorted(p.name for p in clip.parent.iterdir()) == ["clip.mp4"]   # nothing beside the video
