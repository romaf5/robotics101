# Foundation and Notebook 1 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A private GitHub repository with the course infrastructure (shared package, notebook builder, narrated-video pipeline) and the finished first notebook, `01_geometry.ipynb` (Parts 1–4), with its four narrated videos.

**Architecture:** A small package `r101/` holds every piece of code that more than one notebook uses. Notebooks are assembled from per-Part section files; a `src(...)` helper copies function source from `r101` into teaching cells, so taught code and reused code are one copy. Videos are ManimCE scenes narrated through `manim-voiceover` with a local Kokoro voice; scenes compute what they draw with `r101`.

**Tech Stack:** Python 3.12 · NumPy · PyTorch · MuJoCo 3 · matplotlib · imageio-ffmpeg · nbformat/nbclient · pytest · ManimCE 0.21 · manim-voiceover 0.4.0 · Kokoro 0.9.4 · faster-whisper · GitHub Actions (macOS runner)

**Spec:** `docs/superpowers/specs/2026-10-11-robotics101-design.md`

**Scope:** This is the plan for delivery step 1 of the spec. Notebooks 2–5 each get their own plan, written from the Part work order in Task 8 once this plan has fixed the conventions.

**How content tasks are specified:** Infrastructure tasks give complete code or an exact port (source file plus the changes). Content tasks (a notebook section, a scene) give the cell outline, quiz and exercise definitions, storyboard, interfaces and acceptance commands; the prose and the animation code are written during the task.

## Global Constraints

- Python 3.12. One virtualenv at `.venv/`. No `scipy`, no `gymnasium`, no JAX.
- Runtime dependencies (the Mac needs only these): `numpy>=2.0`, `matplotlib>=3.8`, `torch>=2.4`, `mujoco>=3.2`, `imageio>=2.34`, `imageio-ffmpeg>=0.5`, `jupyterlab>=4.2`, `ipykernel>=6.29`.
- All tensors placed on a device are float32. Classical linear algebra stays in NumPy (float64).
- `PYTORCH_ENABLE_MPS_FALLBACK=1` is set before PyTorch is imported. `R101_DEVICE` overrides device choice. `R101_FAST=1` shrinks training loops.
- On Linux, `MUJOCO_GL=egl` is set before `mujoco` is imported unless the variable is already set. On macOS it is never set.
- Each notebook stays under about 15 MB. Each video is 1080p30, H.264 + AAC, 3–5 minutes, at most about 15 MB.
- Every Part: its video cell, at least two quizzes, at least one exercise whose reference solution passes its own tests.
- Scenes import only `style`, `numpy` and `r101`, and never hard-code colours. Colour roles: configuration = blue, task space and end effector = yellow, forces and torques = red, estimates = teal, learned components = purple, ground truth and reference = grey.
- Narration: 450–800 words per Part. Written form goes to subtitles, spoken form to the voice, through the pronunciation map.
- Shared files have one owner and are not edited by Part tasks: `r101/core.py`, `r101/quiz.py`, `r101/viz.py`, `tools/notebook_builder/common.py`, `tools/manim_scenes/style.py`, `tools/manim_scenes/voice.py`. A Part task that needs a new shared helper reports it instead.
- Commits end with `Co-Authored-By: Claude Fable 5.1 <noreply@anthropic.com>`.

## Review Focus

1. **Notebook opened from another working directory** (VS Code with the workspace root elsewhere). Expected: the first cell finds the repository root and changes into it, or stops with one sentence saying which folder to open. Test in Task 4.
2. **Frames that H.264 cannot encode**: an empty list, odd width or height, float images in 0–1. Expected: `show_video` pads to even dimensions and converts floats; an empty list raises `ValueError` naming the problem. Test in Task 3.
3. **Quiz answers typed loosely**: `'b'`, `' B '`, `'?'`, `''`, `'AB'`, `None`, and a correct answer submitted twice. Expected: a friendly message, never an exception, and the score counts a question once. Test in Task 2.
4. **Narration the voice cannot read**: Greek letters, arrows, or an all-capitals acronym missing from the pronunciation map. Expected: the scene test fails and names the line. Test in Task 5.
5. **GL backend forced where it should not be**: `MUJOCO_GL` already set by the user, or macOS. Expected: the user's value wins; nothing is set on macOS. Test in Task 3.

---

### Task 1: Environment, assumption checks, private repository

**Files:**
- Create: `requirements.txt`, `requirements-dev.txt`, `pytest.ini`, `assets/franka_emika_panda/` (vendored), `docs/voice_samples/*.mp3`, `scratch/` (ignored)

**Interfaces:**
- Produces: `.venv/` with all dependencies; `assets/franka_emika_panda/{panda.xml,scene.xml,hand.xml,assets/,LICENSE}`; the remote `origin` = `https://github.com/romaf5/robotics101` (private).

- [ ] **Step 1: Write the requirement files**

`requirements.txt`:
```
numpy>=2.0
matplotlib>=3.8
torch>=2.4
mujoco>=3.2
imageio>=2.34
imageio-ffmpeg>=0.5
jupyterlab>=4.2
ipykernel>=6.29
```
`requirements-dev.txt`:
```
-r requirements.txt
nbformat
nbclient
pytest
manim==0.21.*
manim-voiceover==0.4.0
kokoro==0.9.4
soundfile
faster-whisper
```
`pytest.ini`:
```
[pytest]
testpaths = tests
markers =
    slow: executes whole notebooks
    video: needs the dev dependencies (manim, kokoro)
```

- [ ] **Step 2: Create the virtualenv**

Run: `python3 -m venv .venv && .venv/bin/pip install -q -U pip && .venv/bin/pip install -q -r requirements-dev.txt`
Expected: exits 0. If the resolver cannot satisfy `kokoro` and `manim` together, install `kokoro soundfile` into a second venv `.venv-tts/` and note it; Task 5 then makes the speech service call `.venv-tts/bin/python tools/manim_scenes/tts_cli.py`.

- [ ] **Step 3: Check Kokoro** (assumption 1)

Run a scratch script that builds `KPipeline(lang_code="a")`, speaks "The Jacobian maps joint velocities to the velocity of the hand." with voices `af_heart`, `am_michael`, `bm_george`, and writes `docs/voice_samples/<voice>.mp3` (about 20 seconds each, using a three-sentence sample).
Expected: three mp3 files, each transcribed by faster-whisper `small.en` with similarity ≥ 0.9 to the text. On failure: fall back to the gTTS service in `~/workdir/headsup-poker-video/voice.py` and record that in the README.

- [ ] **Step 4: Check headless MuJoCo rendering** (assumption 2)

Run: `MUJOCO_GL=egl .venv/bin/python -c "import mujoco,numpy as np; m=mujoco.MjModel.from_xml_string('<mujoco><worldbody><light pos=\"0 0 3\"/><geom type=\"sphere\" size=\".2\" rgba=\"1 0 0 1\"/></worldbody></mujoco>'); d=mujoco.MjData(m); mujoco.mj_forward(m,d); r=mujoco.Renderer(m,240,320); r.update_scene(d); print(r.render().std()>1)"`
Expected: `True`. On failure: `sudo apt-get install -y libosmesa6` and use `MUJOCO_GL=osmesa`; change the Linux default in Task 3 to match.

- [ ] **Step 5: Vendor the Panda**

Download `franka_emika_panda` from `google-deepmind/mujoco_menagerie` (files `panda.xml`, `hand.xml`, `scene.xml`, `LICENSE`, `assets/`) into `assets/franka_emika_panda/`. Verify: `mujoco.MjModel.from_xml_path("assets/franka_emika_panda/scene.xml")` loads and `model.nq == 9`.

- [ ] **Step 6: Create the private repository and push**

Run: `gh repo create robotics101 --private --source . --remote origin && git add -A && git commit -m "Environment, vendored Panda, voice samples" && git push -u origin main`
Expected: `gh repo view romaf5/robotics101 --json visibility` prints `PRIVATE`.

---

### Task 2: `r101` core, quiz framework, doctor

**Files:**
- Create: `r101/__init__.py`, `r101/core.py`, `r101/quiz.py`, `r101/doctor.py`
- Test: `tests/conftest.py`, `tests/test_core.py`, `tests/test_quiz.py`

**Interfaces:**
- Produces (`r101.core`): `FAST: bool`; `pick_device(prefer: str | None = None) -> torch.device`; `seed_everything(seed: int = 0) -> None`; `scaled(n: int, fast: int | None = None) -> int`; `use_style() -> None`; `PALETTE, INK, INK2, MUTED, GRID, AXIS`; `smooth(x, k=10)`; `plot_runs(ax, runs, label=None, color=None, k=1, x=None)`; `finish(ax, title=None, xlabel=None, ylabel=None, legend=True)`; `Timer(name)`.
- Produces (`r101.quiz`): `register_quiz(qid, question, options, answer_hash, explanation_b64)`, `quiz(qid)`, `answer(qid, choice)`, `score()`, `register_exercise(eid, solution_b64)`, `check(eid, fn, tests)`, `solution(eid)`.
- Produces: `python -m r101.doctor` exits 0 when the environment works.

- [ ] **Step 1: Write the failing tests**

`tests/conftest.py`:
```python
import pathlib, sys
ROOT = pathlib.Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "tools" / "notebook_builder", ROOT / "tools" / "manim_scenes"):
    sys.path.insert(0, str(p))
```
`tests/test_core.py`:
```python
import os, subprocess, sys
import pytest, torch
from r101 import core

def test_mps_fallback_is_set_before_torch():
    code = "import r101.core, os; print(os.environ['PYTORCH_ENABLE_MPS_FALLBACK'])"
    env = {k: v for k, v in os.environ.items() if k != "PYTORCH_ENABLE_MPS_FALLBACK"}
    assert subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env).stdout.strip() == "1"

def test_pick_device_order(monkeypatch):
    monkeypatch.delenv("R101_DEVICE", raising=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    assert core.pick_device().type == "mps"
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    assert core.pick_device().type == "cpu"

def test_pick_device_override_and_unavailable(monkeypatch):
    monkeypatch.setenv("R101_DEVICE", "cpu")
    assert core.pick_device().type == "cpu"
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="not available"):
        core.pick_device("mps")

def test_scaled(monkeypatch):
    monkeypatch.setattr(core, "FAST", False); assert core.scaled(1000) == 1000
    monkeypatch.setattr(core, "FAST", True); assert core.scaled(1000) == 50 and core.scaled(1000, fast=7) == 7 and core.scaled(3) == 1

def test_smooth_keeps_length():
    assert len(core.smooth(list(range(25)), 10)) == 25
```
`tests/test_quiz.py`:
```python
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

@pytest.mark.parametrize("choice", ["?", "", "AB", None, 3])
def test_bad_input_never_raises(choice, capsys):
    Q.answer("q1", choice); assert "single letter" in capsys.readouterr().out and Q._SCORE["attempted"] == 0

def test_score_counts_a_question_once():
    Q.answer("q1", "B"); Q.answer("q1", "B"); assert Q._SCORE["correct"] == 1

def test_check_reports_pass_fail_and_missing(capsys):
    Q.register_exercise("e1", base64.b64encode(b"def f(x): return x").decode())
    def tests(fn): assert fn(2) == 2, "f(2) should be 2"
    Q.check("e1", lambda x: x, tests); assert "PASS" in capsys.readouterr().out
    Q.check("e1", lambda x: 0, tests); assert "FAIL: f(2) should be 2" in capsys.readouterr().out
    Q.check("e1", None, tests); assert "not implemented" in capsys.readouterr().out
```

- [ ] **Step 2: Run the tests; they fail**

Run: `.venv/bin/python -m pytest -q tests/test_core.py tests/test_quiz.py`
Expected: collection error, `No module named 'r101'`.

- [ ] **Step 3: Implement**

`r101/core.py`:
```python
"""Device choice, seeding, plot style and small utilities shared by every notebook."""
import os
import random
import time

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")  # before torch: ops missing on MPS fall back to CPU

import matplotlib as mpl
import numpy as np
import torch

FAST = os.environ.get("R101_FAST", "0") == "1"  # tests set this to shrink every training loop

PALETTE = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#4a3aa7", "#e34948"]
INK, INK2, MUTED, GRID, AXIS = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"


def pick_device(prefer=None):
    """cuda, else mps, else cpu. `prefer` or the R101_DEVICE environment variable overrides the choice."""
    name = prefer or os.environ.get("R101_DEVICE")
    available = {"cuda": torch.cuda.is_available(), "mps": torch.backends.mps.is_available(), "cpu": True}
    if name:
        dev = torch.device(name)
        if not available.get(dev.type, False):
            raise RuntimeError(f"device {name!r} was requested but {dev.type} is not available here")
        return dev
    return torch.device(next(k for k in ("cuda", "mps", "cpu") if available[k]))


def seed_everything(seed=0):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)


def scaled(n, fast=None):
    """`n` normally; in FAST mode `fast` (default n // 20, at least 1)."""
    if not FAST:
        return n
    return fast if fast is not None else max(1, n // 20)
```
followed by `use_style()` (the `mpl.rcParams.update({...})` block from `~/workdir/rl-from-bandits-to-grpo/tools/notebook_builder/sec0_setup.py`, wrapped in a function), and `smooth`, `plot_runs`, `finish`, `Timer` copied unchanged from the same file.

`r101/quiz.py`: the quiz and exercise framework from the same `sec0_setup.py` (`_QUIZ`, `_EX`, `_SCORE`, `register_quiz`, `quiz`, `answer`, `score`, `register_exercise`, `check`, `solution`), with one change in `answer`: normalise with `choice = str(choice).strip().upper() if isinstance(choice, str) else ""`, and return before counting an attempt when `len(choice) != 1 or choice not in "ABCD"`.

`r101/doctor.py`: prints Python, platform, torch and mujoco versions and `pick_device()`; fits a 2-layer MLP to `y = sin(x)` for 200 Adam steps on the device and checks the loss fell by 10×; renders one MuJoCo frame through `r101.viz.render` (added in Task 3; until then this check is skipped with a message); encodes a 10-frame clip with `imageio`. Prints `OK` or the failing check and exits 0 or 1. With `R101_EXPECT_MPS=1` it fails unless the device is `mps`.

- [ ] **Step 4: Run the tests; they pass**

Run: `.venv/bin/python -m pytest -q tests/test_core.py tests/test_quiz.py && .venv/bin/python -m r101.doctor`
Expected: all pass; doctor prints `OK`.

- [ ] **Step 5: Commit** — `git add r101 tests && git commit -m "r101 core, quiz framework, doctor"`

---

### Task 3: `r101.viz` — rendering and inline video

**Files:**
- Create: `r101/viz.py`
- Test: `tests/test_viz.py`

**Interfaces:**
- Produces: `setup_mujoco_gl() -> str | None` (called at import of `r101.viz`, before `mujoco`); `render(model, data, camera=None, width=480, height=360) -> np.ndarray` (H, W, 3) uint8; `fig_to_frame(fig) -> np.ndarray`; `encode_mp4(frames, fps=30) -> bytes`; `save_video(frames, path, fps=30) -> None`; `show_video(frames, fps=30, width=480)` returning an `IPython.display.HTML` with the clip embedded as base64.

- [ ] **Step 1: Write the failing tests**

```python
import numpy as np, pytest
from r101 import viz

def test_gl_backend_rules(monkeypatch):
    monkeypatch.delenv("MUJOCO_GL", raising=False); monkeypatch.setattr(viz.sys, "platform", "linux")
    assert viz.setup_mujoco_gl() == "egl"
    monkeypatch.setenv("MUJOCO_GL", "osmesa"); assert viz.setup_mujoco_gl() == "osmesa"       # the user's value wins
    monkeypatch.delenv("MUJOCO_GL", raising=False); monkeypatch.setattr(viz.sys, "platform", "darwin")
    assert viz.setup_mujoco_gl() is None and "MUJOCO_GL" not in viz.os.environ

def test_encode_pads_odd_sizes_and_accepts_floats():
    frames = [np.random.rand(33, 47, 3) for _ in range(5)]                                    # odd size, float 0..1
    assert viz.encode_mp4(frames, fps=10)[4:8] == b"ftyp"

def test_empty_frames_raise():
    with pytest.raises(ValueError, match="no frames"):
        viz.encode_mp4([])

def test_show_video_embeds_mp4():
    html = viz.show_video([np.zeros((32, 32, 3), np.uint8)] * 3, fps=5).data
    assert "<video" in html and "data:video/mp4;base64," in html

def test_render_returns_image():
    import mujoco
    m = mujoco.MjModel.from_xml_string('<mujoco><worldbody><light pos="0 0 3"/><geom type="sphere" size=".2" rgba="1 0 0 1"/></worldbody></mujoco>')
    d = mujoco.MjData(m); mujoco.mj_forward(m, d)
    img = viz.render(m, d, width=160, height=120)
    assert img.shape == (120, 160, 3) and img.dtype == np.uint8 and img.std() > 1
```

- [ ] **Step 2: Run; they fail** — `.venv/bin/python -m pytest -q tests/test_viz.py` → `No module named 'r101.viz'`

- [ ] **Step 3: Implement `r101/viz.py`**

```python
"""MuJoCo rendering and inline video for the notebooks."""
import base64, io, os, sys

import numpy as np


def setup_mujoco_gl():
    """Headless Linux needs MUJOCO_GL chosen before mujoco is imported. A value the user set wins; macOS needs none."""
    if "MUJOCO_GL" in os.environ:
        return os.environ["MUJOCO_GL"]
    if sys.platform.startswith("linux"):
        os.environ["MUJOCO_GL"] = "egl"
        return "egl"
    return None


setup_mujoco_gl()
_RENDERERS = {}


def render(model, data, camera=None, width=480, height=360):
    import mujoco
    key = (id(model), width, height)
    if key not in _RENDERERS:
        _RENDERERS[key] = mujoco.Renderer(model, height, width)
    r = _RENDERERS[key]
    r.update_scene(data, camera=camera if camera is not None else -1)
    return r.render().copy()


def fig_to_frame(fig):
    fig.canvas.draw()
    return np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()


def _prepare(frames):
    if len(frames) == 0:
        raise ValueError("no frames to encode")
    out = []
    for f in frames:
        f = np.asarray(f)
        if f.dtype != np.uint8:
            f = (np.clip(f, 0, 1) * 255).astype(np.uint8)
        h, w = f.shape[:2]
        out.append(np.pad(f[..., :3], ((0, h % 2), (0, w % 2), (0, 0)), mode="edge"))   # H.264 needs even sizes
    return out


def encode_mp4(frames, fps=30):
    import imageio.v3 as iio
    buf = io.BytesIO()
    iio.imwrite(buf, np.stack(_prepare(frames)), extension=".mp4", fps=fps, codec="libx264",
                macro_block_size=1, output_params=["-pix_fmt", "yuv420p", "-crf", "28", "-movflags", "+faststart"])
    return buf.getvalue()


def save_video(frames, path, fps=30):
    with open(path, "wb") as f:
        f.write(encode_mp4(frames, fps))


def show_video(frames, fps=30, width=480):
    from IPython.display import HTML
    b64 = base64.b64encode(encode_mp4(frames, fps)).decode()
    return HTML(f'<video controls loop width="{width}" src="data:video/mp4;base64,{b64}"></video>')
```
If `imageio.v3` cannot write mp4 to a `BytesIO` with the pyav-less ffmpeg plugin, write to a `tempfile.NamedTemporaryFile(suffix=".mp4")` with `imageio.get_writer(path, fps=fps, codec="libx264", macro_block_size=1, ...)` and read the bytes back; the tests stay the same.

- [ ] **Step 4: Run; they pass** — `.venv/bin/python -m pytest -q tests/test_viz.py && .venv/bin/python -m r101.doctor`
- [ ] **Step 5: Commit** — `git commit -am "r101.viz: MuJoCo rendering and inline video"` (after `git add r101/viz.py tests/test_viz.py`)

---

### Task 4: Notebook builder

**Files:**
- Create: `tools/notebook_builder/common.py`, `assemble.py`, `run_nb.py`, `nb1/__init__.py`, `nb1/sec00_setup.py`, `README.md`
- Test: `tests/test_builder.py`

**Interfaces:**
- Produces (`common`): `md(src)`, `code(src)`, `quiz_cells(qid, question, options, correct, explanation) -> [cell, cell]`, `exercise_cells(eid, task, starter, tests, solution, fn_name) -> [cell, cell, cell]`, `src(module, *names) -> cell`, `video(n) -> cell`, `setup_cells(title, intro_md) -> [cells]`.
- Produces (`assemble`): `NOTEBOOKS: dict[int, tuple[str, list[str]]]`; `build(n, out=None, solutions=False) -> nbformat.NotebookNode`; CLI `assemble.py N [--solutions] [--out PATH]`.
- Produces (`run_nb`): CLI `run_nb.py SRC DST [--fast] [--device NAME]`, exit code 1 if any cell errored.
- Section modules export `CELLS: list` and `PART: int | None`.

- [ ] **Step 1: Write the failing tests**

```python
import base64, nbformat, pytest
import common, assemble

def test_src_copies_package_source():
    cell = common.src("core", "scaled", "seed_everything")
    assert "def scaled(n, fast=None):" in cell.source and "def seed_everything(seed=0):" in cell.source
    assert cell.metadata["r101_src"] == {"module": "core", "names": ["scaled", "seed_everything"]}

def test_video_cell_has_subtitle_track():
    c = common.video(3)
    assert 'src="videos/part03.mp4"' in c.source and 'src="videos/part03.vtt"' in c.source and c.metadata["companion_video"] == 3

def test_quiz_cells_shuffle_but_stay_correct():
    import hashlib
    q, a = common.quiz_cells("t.1", "2+2?", ["3", "4", "5", "6"], "B", "because")
    letter = next(L for L in "ABCD" if hashlib.sha256(f"t.1:{L}".encode()).hexdigest() in q.source)
    opts = eval(q.source.split("\n")[2].rstrip(","))
    assert opts["ABCD".index(letter)] == "4"

def test_setup_cell_finds_root_from_a_subdirectory(tmp_path, monkeypatch):
    cells = common.setup_cells("T", "intro")
    root_cell = cells[1]                                   # [title, root finder, imports]
    sub = assemble.ROOT / "tools"; monkeypatch.chdir(sub)
    ns = {}; exec(root_cell.source, ns); assert ns["ROOT"] == assemble.ROOT
    monkeypatch.chdir(tmp_path)
    with pytest.raises(AssertionError, match="robotics101 folder"):
        exec(root_cell.source, {})

def test_solutions_variant_swaps_starters():
    cells = common.exercise_cells("e", "task", "def f(x):\n    raise NotImplementedError", "def _tests(f): assert f(1) == 1", "def f(x):\n    return x", "f")
    assert base64.b64decode(cells[1].metadata["exercise_solution"]).decode() == "def f(x):\n    return x"

@pytest.mark.parametrize("n", sorted(assemble.NOTEBOOKS))
def test_every_part_has_video_quizzes_and_exercise(n):
    nb = assemble.build(n)
    parts = {}
    for c in nb.cells:
        p = c.metadata.get("part")
        if p is None: continue
        d = parts.setdefault(p, dict(video=0, quiz=0, ex=0))
        d["video"] += "companion_video" in c.metadata
        d["quiz"] += c.source.startswith("register_quiz(")
        d["ex"] += c.source.startswith("register_exercise(")
    assert parts, "notebook has no Parts"
    for p, d in parts.items():
        assert d["video"] == 1 and d["quiz"] >= 2 and d["ex"] >= 1, (p, d)
```

- [ ] **Step 2: Run; they fail** — `.venv/bin/python -m pytest -q tests/test_builder.py` → `No module named 'common'`

- [ ] **Step 3: Implement**

`common.py`: copy `_clean`, `md`, `code`, `_b64`, `quiz_cells`, `exercise_cells` from `~/workdir/rl-from-bandits-to-grpo/tools/notebook_builder/common.py`, then add:
```python
import importlib, inspect

def src(module, *names):
    """Code cell holding the source of r101.<module>.<name>, exactly as the package defines it."""
    mod = importlib.import_module(f"r101.{module}")
    cell = code("\n\n\n".join(inspect.getsource(getattr(mod, n)).rstrip() for n in names))
    cell.metadata["r101_src"] = {"module": module, "names": list(names)}
    return cell


def video(n):
    cell = md(f'<video src="videos/part{n:02d}.mp4" controls width="100%">'
              f'<track src="videos/part{n:02d}.vtt" kind="subtitles" srclang="en" label="English"></video>\n\n'
              f'*Narrated lesson for Part {n}. Captions: the CC button, or `videos/part{n:02d}.srt`.*')
    cell.metadata["companion_video"] = n
    return cell


ROOT_CELL = '''
# Find the course folder (the one that contains r101/) and work from there.
import os, sys, pathlib
ROOT = next((p for p in [pathlib.Path.cwd(), *pathlib.Path.cwd().parents] if (p / "r101" / "__init__.py").exists()), None)
assert ROOT is not None, "Open this notebook from inside the robotics101 folder (the one that contains r101/)."
os.chdir(ROOT); sys.path.insert(0, str(ROOT))
'''

IMPORT_CELL = '''
import importlib.util, subprocess
missing = [p for p in ["numpy", "matplotlib", "torch", "mujoco", "imageio", "imageio_ffmpeg"] if importlib.util.find_spec(p) is None]
if missing:
    print("installing", missing); subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "-r", "requirements.txt"])

import math, time
import numpy as np
import matplotlib.pyplot as plt
import torch
from r101.core import *
from r101.core import FAST, PALETTE, INK, INK2, MUTED, GRID, AXIS
from r101.quiz import *
from r101.viz import render, show_video, fig_to_frame
use_style(); seed_everything(0)
DEVICE = pick_device()
print("device:", DEVICE, "| torch", torch.__version__, "| fast mode" if FAST else "")
'''

def setup_cells(title, intro_md):
    return [md(f"# {title}\n\n{_clean(intro_md)}"), code(ROOT_CELL), code(IMPORT_CELL)]
```
`r101/core.py` and `r101/quiz.py` gain `__all__` lists naming exactly the public functions in the Task 2 interface block, so `import *` is well defined.

`assemble.py`: `ROOT = pathlib.Path(__file__).resolve().parents[2]`; `NOTEBOOKS = {1: ("01_geometry.ipynb", ["nb1.sec00_setup", "nb1.sec01_robot_loop", "nb1.sec02_transforms", "nb1.sec03_fk", "nb1.sec04_ik"])}`; `build(n, out=None, solutions=False)` imports each section that exists (missing ones are skipped with a printed note), tags every cell with `metadata["part"] = module.PART` when `PART` is not `None`, swaps in `exercise_solution` when `solutions`, removes that metadata key otherwise, writes to `out` when given, and returns the notebook. The CLI writes to `ROOT / filename` unless `--out` is given.

`run_nb.py`: port of the RL course's file with `cwd=ROOT` (via `resources={"metadata": {"path": str(ROOT)}}`), `--fast` exporting `R101_FAST=1` and `--device` exporting `R101_DEVICE` before the kernel starts, and `sys.exit(1 if n_err else 0)`.

`nb1/sec00_setup.py`: `PART = None`; `CELLS = setup_cells("Robotics 101 · Notebook 1 · Geometry", <intro with the notebook's Part table and "how to use">)`.

`README.md` in the builder folder: the commands above and the spoiler warning from the RL course.

- [ ] **Step 4: Run; they pass** — `.venv/bin/python -m pytest -q tests/test_builder.py`
Expected: all pass except `test_every_part_has_video_quizzes_and_exercise[1]`, which fails with "notebook has no Parts" until Task 7 adds the first Part. Mark it `xfail(strict=True)` now and remove the mark in Task 7.

- [ ] **Step 5: Commit** — `git add tools/notebook_builder tests/test_builder.py r101 && git commit -m "Notebook builder with src() and subtitle-aware video cells"`

---

### Task 5: Video pipeline

**Files:**
- Create: `tools/manim_scenes/voice.py`, `style.py`, `render.py`, `preview.py`, `qa_audio.py`, `script.py`, `part00_smoke.py`, `README.md`
- Test: `tests/test_scenes.py`

**Interfaces:**
- Produces (`voice`): `VOICE: str`, `SPEED: float`, `PRONUNCIATION: dict[str, str]`, `spoken(text) -> str`, `unreadable(text) -> list[str]`, `KokoroService(SpeechService)`, `R101Scene(VoiceoverScene)` with `say(text)` (context manager yielding the tracker) and `narrate(text, *animations, lag=0.0, **play_kwargs)`.
- Produces (`style`): colour roles `Q_C` (configuration, blue), `X_C` (task space, yellow), `F_C` (force, red), `EST_C` (estimate, teal), `LEARN_C` (learned, purple), `REF_C` (reference, grey), `MUTED`, `FAINT`; `PARTS: list[str]` (22 titles); `LOOP: dict[int, set[str]]` (which loop boxes each Part lights); `T(text, size=32, color=WHITE, **kw)`; `fit(mob, max_width=13.0)`; `label(text, size=24, color=MUTED)`; `title_card(scene, n) -> header`; `loop_diagram(lit=()) -> VGroup`; `loop_outro(scene, n)`; `takeaway(scene, text, keep=())`; `clear_act(scene, keep=())`; `planar_arm(q, lengths, base=ORIGIN, scale=1.0) -> VGroup` with attribute `.points` (joint positions); `proj(p3) -> np.ndarray` and `triad(R, p=ORIGIN, length=1.0) -> VGroup` for drawing 3-D frames in a fixed oblique projection.
- Produces (`render`): CLI `render.py [--final] [--jobs N] 2 4 | all`; final renders write `videos/partNN.mp4` (soft subtitle track, faststart), `videos/partNN.srt`, `videos/partNN.vtt`. `srt_to_vtt(text) -> str`.
- Produces: `preview.py N [--frames 32]` → `media/previews/partNN.png`; `qa_audio.py N... [--threshold 0.8]`; `script.py [N...]` → `media/script.md` with word counts.

- [ ] **Step 1: Write the failing tests**

```python
import ast, pathlib, pytest
pytestmark = pytest.mark.video
SCENES = pathlib.Path(__file__).resolve().parents[1] / "tools" / "manim_scenes"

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

def test_unreadable_flags_symbols_and_unknown_acronyms():
    import voice
    assert voice.unreadable("torque τ grows") == ["τ"]
    assert voice.unreadable("the XYZQ method") == ["XYZQ"]
    assert voice.unreadable("PID and IK on a 7-DoF arm, 3 times.") == []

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
```

- [ ] **Step 2: Run; they fail** — `.venv/bin/python -m pytest -q tests/test_scenes.py` → `No module named 'voice'`

- [ ] **Step 3: Implement `voice.py`**

Port `~/workdir/headsup-poker-video/voice.py` (structure of `spoken`, the service class, `say`, `narrate`) with these changes:
```python
VOICE, SPEED = "af_heart", 1.0     # changed once the samples from Task 1 have been heard
PRONUNCIATION = {
    "SE(3)": "S E three", "SO(3)": "S O three", "SE(2)": "S E two", "SO(2)": "S O two",
    "RRT*": "R R T star", "A*": "A star", "RRT": "R R T", "PRM": "P R M",
    "MuJoCo": "moo jo co", "DoF": "degrees of freedom", "IK": "I K", "FK": "F K",
    "PID": "P I D", "PD": "P D", "LQR": "L Q R", "iLQR": "i L Q R", "MPC": "M P C", "MPPI": "M P P I",
    "EKF": "E K F", "SLAM": "slam", "ICP": "I C P", "RGB-D": "R G B D", "RANSAC": "ran sack",
    "PPO": "P P O", "GAE": "G A E", "RL": "R L", "BC": "B C", "DAgger": "dagger", "ACT": "A C T", "CVAE": "C V A E",
    "DDPM": "D D P M", "VLA": "V L A", "ViT": "V I T", "GPU": "G P U", "CPU": "C P U", "ZMP": "Z M P",
    "3-D": "three D", "2-D": "two D", "6-D": "six D", "vs.": "versus", "e.g.": "for example", "i.e.": "that is",
    "≈": "about", "×": "times", "%": " percent",
}
_ACRONYM = re.compile(r"\b[A-Z][A-Z0-9]{1,}\b")


def unreadable(text):
    """Things in a narration line the voice would garble: non-ASCII symbols and acronyms missing from the map."""
    rest = _PATTERN.sub(" ", text)
    return sorted(set(re.findall(r"[^\x00-\x7F’‘“”–—]", rest)) | set(_ACRONYM.findall(rest)))


class KokoroService(SpeechService):
    """Kokoro (local neural TTS). One mp3 per distinct text, cached by manim-voiceover."""
    _pipe = None

    def __init__(self, voice=VOICE, speed=SPEED, **kwargs):
        initialize_speech_service(self, kwargs)   # same call the poker video's service makes
        self.voice, self.speed = voice, speed

    def generate_from_text(self, text, cache_dir=None, path=None, **kwargs):
        import numpy as np, soundfile as sf
        cache_dir = Path(cache_dir or self.cache_dir)
        input_text = remove_bookmarks(text)
        input_data = {"input_text": input_text, "service": "kokoro", "voice": self.voice, "speed": self.speed}
        final = f"{self.get_audio_basename(input_data)}.mp3"
        if not (cache_dir / final).exists():
            if KokoroService._pipe is None:
                from kokoro import KPipeline
                KokoroService._pipe = KPipeline(lang_code="a")
            audio = np.concatenate([np.asarray(a) for _, _, a in KokoroService._pipe(input_text, voice=self.voice, speed=self.speed)])
            wav = cache_dir / f"{final}.wav"
            sf.write(str(wav), audio, 24000)
            subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(wav), "-c:a", "libmp3lame", "-q:a", "2",
                            str(cache_dir / final)], check=True)
            wav.unlink()
        return {"input_text": text, "input_data": input_data, "original_audio": final}
```
`R101Scene.setup` uses `media/voiceovers/<scene class name lower>/` as the cache, as the poker video does. `say` passes `spoken(text)` to the voice and `text` to the subtitle.

- [ ] **Step 4: Implement `style.py`, `render.py`, `preview.py`, `qa_audio.py`, `script.py`**

- `style.py`: port `T`, `fit`, `label`, `takeaway`, `clear_act` from the poker video's `style.py`. New: the colour roles and `PARTS`; `LOOP = {1: {"sense","estimate","plan","control","act","model"}, 2: {"model"}, 3: {"model"}, 4: {"model"}, 5: {"model"}, 6: {"control"}, 7: {"control"}, 8: {"plan","control"}, 9: {"plan","control"}, 10: {"plan"}, 11: {"estimate"}, 12: {"estimate"}, 13: {"sense"}, 14: {"plan","control"}, 15: {"plan","control"}, 16: {"sense","estimate","plan","control"}, 17: {"sense","estimate","plan","control"}, 18: {"sense","estimate","plan","control"}, 19: {"sense","estimate","plan","control"}, 20: {"model"}, 21: {"plan","control"}, 22: {"sense","estimate","plan","control","act","model"}}`; `loop_diagram(lit)` draws five rounded boxes (sense, estimate, plan, control, act) on a ring with arrows, "the world" closing the ring, and "model of the robot" in the centre, lit boxes in yellow and the rest grey; `title_card(scene, n)` shows "Part n" and `PARTS[n-1]` and leaves a small header top-left; `loop_outro(scene, n)` clears the scene, fades in `loop_diagram(LOOP[n])` with the Part title, and holds 3 seconds; `planar_arm`, `proj`, `triad` as in the interface block (`proj` uses a fixed oblique camera: `x' = x - 0.45 y`, `y' = z - 0.30 y`).
- `render.py`: port the poker video's `render.py` (parallel per-part renders, separate voiceover caches, logs in `media/logs/`). Scene files are `partNN_*.py`, scene classes `PartNN`. On `--final`: copy the `.srt`; write `.vtt` with `srt_to_vtt`; remux `ffmpeg -i in.mp4 -i partNN.srt -map 0:v -map 0:a -map 1 -c:v copy -c:a copy -c:s mov_text -metadata:s:s:0 language=eng -movflags +faststart videos/partNN.mp4`; if the file is over 15 MB, re-encode the video stream with `-c:v libx264 -crf 24 -preset slow`.
- `preview.py`, `qa_audio.py`, `script.py`: ports of the poker video's files with `ch` → `part` naming, the whisper model loaded from the main venv, and `WPM = 160`.
- `part00_smoke.py`: `class Part00(R101Scene)` that says two sentences (one containing "SE(3)" and "MuJoCo"), draws `planar_arm`, a `triad` and `loop_diagram({"control"})`. About 15 seconds.

- [ ] **Step 5: Run the tests and the smoke scene**

Run: `.venv/bin/python -m pytest -q tests/test_scenes.py && .venv/bin/python tools/manim_scenes/render.py 0 && .venv/bin/python tools/manim_scenes/preview.py 0 && .venv/bin/python tools/manim_scenes/qa_audio.py 0`
Expected: tests pass; `media/videos/part00_smoke/480p15/Part00.mp4` exists with an audio stream (`ffprobe` shows `aac`); the contact sheet shows the arm, the triad and the diagram without overlap; `qa_audio` reports 0 flagged clips.

- [ ] **Step 6: Commit** — `git add tools/manim_scenes tests/test_scenes.py && git commit -m "Narrated video pipeline: Kokoro voice, style helpers, render and QA tools"`

---

### Task 6: Notebook 1 library — geometry, kinematics, Panda loader

**Files:**
- Create: `r101/geometry.py`, `r101/kinematics.py`, `r101/robots.py`
- Test: `tests/test_geometry.py`, `tests/test_kinematics.py`

**Interfaces:**
- Produces (`r101.geometry`, all NumPy float64): `rot2(theta) -> (2,2)`; `rotx(a)`, `roty(a)`, `rotz(a) -> (3,3)`; `skew(w) -> (3,3)`; `exp_so3(w) -> (3,3)`; `log_so3(R) -> (3,)`; `rpy_to_R(roll, pitch, yaw) -> (3,3)` (R = Rz(yaw) Ry(pitch) Rx(roll)); `R_to_rpy(R) -> (3,)`; `quat_from_R(R) -> (4,)` as `[w, x, y, z]` with `w >= 0`; `R_from_quat(q) -> (3,3)`; `quat_mul(a, b) -> (4,)`; `slerp(q0, q1, t) -> (4,)`; `make_T(R, p) -> (4,4)`; `inv_T(T) -> (4,4)`; `transform_points(T, pts) -> (N,3)`.
- Produces (`r101.kinematics`): `fk_planar(q, lengths) -> (n+1, 2)` joint positions from base to tip; `jacobian_planar(q, lengths) -> (2, n)`; `ik_planar_2link(target, lengths, elbow=1) -> (2,) | None`; `numeric_jacobian(f, q, eps=1e-6) -> (m, n)`; `@dataclass Chain` with `T_fixed: (n,4,4)` (transform from the previous joint frame to this joint's frame at zero angle), `axes: (n,3)` (joint axis in its own frame), `T_tip: (4,4)`, `lower, upper: (n,)`; `Chain.from_mujoco(model, tip_site: str, joint_names: list[str]) -> Chain`; `fk(chain, q) -> (list of n (4,4) joint frames, T_tip_world (4,4))`; `jacobian(chain, q) -> (6, n)` rows = linear then angular, world frame; `pose_error(T, T_target) -> (6,)` position error then `log_so3` orientation error, world frame; `manipulability(J) -> float`; `ik_dls(chain, T_target, q0, damping=0.05, iters=200, tol=1e-4, step=1.0, q_posture=None, k_posture=0.1) -> (q, info)` with `info = {"converged": bool, "iters": int, "error": float, "history": (k, n)}`, joint limits enforced by clipping.
- Produces (`r101.robots`): `ASSETS: pathlib.Path`; `PANDA_HOME: (7,)` = `[0, -0.785, 0, -2.356, 0, 1.571, 0.785]`; `PANDA_JOINTS: list[str]` = `joint1 … joint7`; `load_panda() -> (model, data)` (loads `assets/franka_emika_panda/scene.xml` through `MjSpec` and attaches a site named `tcp` to the `hand` body at `[0, 0, 0.1034]`); `panda_chain(model) -> Chain` ending at that site.

- [ ] **Step 1: Write the failing tests**

`tests/test_geometry.py`:
```python
import numpy as np, pytest
from r101.geometry import *
rng = np.random.default_rng(0)

def rand_R(): return exp_so3(rng.normal(size=3))

def test_rotations_are_orthonormal_with_det_one():
    for R in (rotx(0.3), roty(-1.2), rotz(2.0), rand_R()):
        assert np.allclose(R.T @ R, np.eye(3)) and np.isclose(np.linalg.det(R), 1)

def test_columns_are_rotated_axes():
    assert np.allclose(rotz(np.pi / 2)[:, 0], [0, 1, 0]) and np.allclose(rotx(np.pi / 2)[:, 1], [0, 0, 1])

def test_rotations_do_not_commute():
    assert not np.allclose(rotx(0.5) @ rotz(0.5), rotz(0.5) @ rotx(0.5))

def test_exp_log_round_trip_including_small_and_near_pi():
    for w in (np.zeros(3), 1e-9 * np.ones(3), np.array([0.3, -0.2, 0.9]), (np.pi - 1e-4) * np.array([0, 0, 1.0])):
        assert np.allclose(log_so3(exp_so3(w)), w, atol=1e-6)

def test_exp_matches_axis_rotations():
    assert np.allclose(exp_so3([0, 0, 0.7]), rotz(0.7)) and np.allclose(exp_so3([0.4, 0, 0]), rotx(0.4))

def test_rpy_round_trip_and_gimbal_lock_still_reconstructs():
    for rpy in ([0.1, -0.4, 2.0], [0.3, np.pi / 2, 0.2]):
        assert np.allclose(rpy_to_R(*R_to_rpy(rpy_to_R(*rpy))), rpy_to_R(*rpy), atol=1e-9)

def test_quaternion_round_trip_product_and_sign():
    A, B = rand_R(), rand_R()
    assert np.allclose(R_from_quat(quat_from_R(A)), A) and quat_from_R(A)[0] >= 0
    assert np.allclose(R_from_quat(quat_mul(quat_from_R(A), quat_from_R(B))), A @ B)
    assert np.allclose(R_from_quat(-quat_from_R(A)), A)

def test_slerp_endpoints_halfway_and_shortest_path():
    q0, q1 = quat_from_R(np.eye(3)), quat_from_R(rotz(1.0))
    assert np.allclose(slerp(q0, q1, 0), q0) and np.allclose(slerp(q0, q1, 1), q1)
    assert np.allclose(R_from_quat(slerp(q0, q1, 0.5)), rotz(0.5))
    assert np.allclose(R_from_quat(slerp(q0, -q1, 0.5)), rotz(0.5))
    assert np.allclose(slerp(q0, q0, 0.3), q0)

def test_transforms_invert_and_compose():
    T = make_T(rand_R(), rng.normal(size=3)); pts = rng.normal(size=(5, 3))
    assert np.allclose(inv_T(T) @ T, np.eye(4)) and np.allclose(inv_T(T), np.linalg.inv(T))
    assert np.allclose(transform_points(inv_T(T), transform_points(T, pts)), pts)
```
`tests/test_kinematics.py`:
```python
import mujoco, numpy as np, pytest
from r101.geometry import make_T, rotx
from r101.kinematics import *
from r101.robots import PANDA_HOME, PANDA_JOINTS, load_panda, panda_chain
rng = np.random.default_rng(0)

def test_fk_planar_known_poses():
    assert np.allclose(fk_planar([0, 0], [1, 1])[-1], [2, 0])
    assert np.allclose(fk_planar([np.pi / 2, -np.pi / 2], [1, 1]), [[0, 0], [0, 1], [1, 1]])

def test_planar_jacobian_matches_finite_differences():
    for n in (2, 3, 5):
        q, L = rng.uniform(-2, 2, n), rng.uniform(0.5, 1.5, n)
        assert np.allclose(jacobian_planar(q, L), numeric_jacobian(lambda x: fk_planar(x, L)[-1], q), atol=1e-6)

def test_planar_ik_both_elbows_and_unreachable():
    L, target = [1.0, 0.8], np.array([0.9, 0.7])
    qa, qb = ik_planar_2link(target, L, elbow=1), ik_planar_2link(target, L, elbow=-1)
    assert np.allclose(fk_planar(qa, L)[-1], target) and np.allclose(fk_planar(qb, L)[-1], target) and not np.allclose(qa, qb)
    assert ik_planar_2link([5, 0], L) is None

@pytest.fixture(scope="module")
def panda():
    model, data = load_panda(); return model, data, panda_chain(model)

def test_panda_fk_matches_mujoco(panda):
    model, data, chain = panda
    for _ in range(20):
        q = rng.uniform(chain.lower, chain.upper)
        data.qpos[:7] = q; mujoco.mj_forward(model, data)
        site = model.site("tcp").id
        _, T = fk(chain, q)
        assert np.allclose(T[:3, 3], data.site_xpos[site], atol=1e-6)
        assert np.allclose(T[:3, :3], data.site_xmat[site].reshape(3, 3), atol=1e-6)

def test_panda_jacobian_matches_mujoco_and_finite_differences(panda):
    model, data, chain = panda
    q = rng.uniform(chain.lower, chain.upper)
    data.qpos[:7] = q; mujoco.mj_forward(model, data)
    jp, jr = np.zeros((3, model.nv)), np.zeros((3, model.nv))
    mujoco.mj_jacSite(model, data, jp, jr, model.site("tcp").id)
    J = jacobian(chain, q)
    assert np.allclose(J[:3], jp[:, :7], atol=1e-6) and np.allclose(J[3:], jr[:, :7], atol=1e-6)
    assert np.allclose(J[:3], numeric_jacobian(lambda x: fk(chain, x)[1][:3, 3], q), atol=1e-5)

def test_ik_dls_reaches_reachable_poses_within_limits(panda):
    _, _, chain = panda
    for _ in range(10):
        _, T_goal = fk(chain, rng.uniform(chain.lower * 0.8, chain.upper * 0.8))
        q, info = ik_dls(chain, T_goal, PANDA_HOME)
        assert info["converged"] and info["error"] < 1e-4, info["error"]
        assert np.all(q >= chain.lower - 1e-9) and np.all(q <= chain.upper + 1e-9)

def test_ik_dls_stays_finite_for_an_unreachable_pose(panda):
    _, _, chain = panda
    q, info = ik_dls(chain, make_T(rotx(np.pi), [3.0, 0, 0.5]), PANDA_HOME)
    assert not info["converged"] and np.all(np.isfinite(q))

def test_manipulability_vanishes_when_the_planar_arm_is_straight():
    assert manipulability(jacobian_planar([0.3, 0.0], [1, 1])) < 1e-9 < manipulability(jacobian_planar([0.3, 1.2], [1, 1]))
```

- [ ] **Step 2: Run; they fail** — `.venv/bin/python -m pytest -q tests/test_geometry.py tests/test_kinematics.py` → import errors

- [ ] **Step 3: Implement the three modules**

Rules that follow from `src(...)`: every function is short (at most about 25 lines), has a one-line docstring, uses only `np` and other functions of the same module, and reads well in a notebook cell. `log_so3` handles the small-angle case (return the vee of `(R - Rᵀ)/2`) and the near-π case (axis from the largest diagonal entry of `(R + I)/2`). `slerp` flips `q1` when the dot product is negative and falls back to normalised linear interpolation when the angle is below `1e-6`. `Chain.from_mujoco` walks from each named joint's body to the previous one with `model.body_pos`, `model.body_quat`, `model.jnt_pos`, `model.jnt_axis`. `ik_dls` iterates `dq = Jᵀ (J Jᵀ + λ² I)⁻¹ e + (I − J⁺J) k (q_posture − q)` and clips to the limits.

- [ ] **Step 4: Run; they pass** — same command, all pass.
- [ ] **Step 5: Commit** — `git add r101 tests && git commit -m "Geometry, kinematics and Panda loader with tests against MuJoCo"`

---

### Task 7: Part 2 (rotations and rigid transforms) — the reference Part

**Files:**
- Create: `tools/notebook_builder/nb1/sec02_transforms.py`, `tools/manim_scenes/part02_transforms.py`
- Modify: `tests/test_builder.py` (remove the `xfail` mark), `tools/manim_scenes/style.py` (helpers this scene proves necessary)

**Interfaces:**
- Consumes: everything from Tasks 2–6.
- Produces: `sec02_transforms.CELLS`, `PART = 2`; scene class `Part02`; the conventions Task 8 copies.

- [ ] **Step 1: Write the section file**, cells in this order:
  1. Header (`---\n# Part 2 · Rotations and rigid transforms`): why every sensor reading and motor command lives in a frame; what the Part builds.
  2. `video(2)`.
  3. **2.1 Rotations in the plane**: `src("geometry", "rot2")`; plot a square rotated by three angles; check `RᵀR = I`, `det R = 1`.
  4. **2.2 Rotations in 3-D**: `src("geometry", "rotx", "roty", "rotz")`; 3-D quiver showing that the columns of `R` are the rotated axes.
  5. **Order matters**: rotate a box by `Rz Rx` and by `Rx Rz`, side by side, as a short `show_video` clip; fixed-frame versus moving-frame reading of a product. Quiz `2.1`: "R = Rz(90°) Rx(90°) is applied to a vector. Read as rotations about the fixed world axes, which happens first?" (answer: about x).
  6. **2.3 Axis-angle and the exponential map**: `src("geometry", "skew", "exp_so3", "log_so3")`; plot of a rotation swept along one axis; numerical check against `rotz`.
  7. **2.4 Euler angles and gimbal lock**: `src("geometry", "rpy_to_R", "R_to_rpy")`; plot of the smallest singular value of the Euler-rate map against pitch, dropping to zero at 90°. Quiz `2.2` on what is lost at gimbal lock (a degree of freedom of the parameterisation, not of the robot).
  8. **2.5 Quaternions**: `src("geometry", "quat_from_R", "R_from_quat", "quat_mul", "slerp")`; clip comparing slerp with linear interpolation of Euler angles between two orientations; `q` and `−q` are the same rotation. Quiz `2.3` on the double cover.
  9. **2.6 Rigid transforms**: `src("geometry", "make_T", "inv_T", "transform_points")`; worked chain: the camera sees a cube at a point in the camera frame; the camera is mounted on the gripper; where is the cube in the base frame? Figure of the three frames.
  10. Exercise `2.1` `my_inv_T(T)`: invert a transform without `np.linalg.inv`; tests compare with `np.linalg.inv` on five random transforms and check that the input is not modified.
  11. Exercise `2.2` `cube_in_base(T_base_gripper, T_gripper_camera, p_camera)`: tests use two hand-computed cases.
  12. **On a real robot**: transform trees, `wxyz` versus `xyzw` conventions, where calibration error enters.
  13. Takeaways and the bridge to Part 3.

- [ ] **Step 2: Assemble and execute**

Run: `.venv/bin/python tools/notebook_builder/assemble.py 1 --out scratch/nb1.ipynb && .venv/bin/python tools/notebook_builder/run_nb.py scratch/nb1.ipynb scratch/nb1.out.ipynb && .venv/bin/python tools/notebook_builder/assemble.py 1 --solutions --out scratch/nb1.sol.ipynb && .venv/bin/python tools/notebook_builder/run_nb.py scratch/nb1.sol.ipynb scratch/nb1.sol.out.ipynb && grep -c "PASS - all tests passed" scratch/nb1.sol.out.ipynb`
Expected: `0 errors` twice; the count equals the number of exercises (2).

- [ ] **Step 3: Write the scene** `Part02(R101Scene)`, 550–700 narration words:
  - Title card.
  - Hook: one cup, three sets of coordinates (world, robot base, camera). "Which numbers are the cup?"
  - Act 1, rotation in the plane: a frame rotates; the two columns of the matrix are drawn as the images of the axes, with the matrix entries updating live.
  - Act 2, three dimensions and order: a `triad` and a wireframe box under `Rz Rx` and `Rx Rz`, ending in different poses.
  - Act 3, representations: axis-angle as one arrow; Euler angles reaching gimbal lock (two rings aligning); a quaternion path (slerp) against the wobbling Euler interpolation.
  - Act 4, rigid transforms: rotation plus translation as one 4×4 block; the chain base → gripper → camera → cup, with the cup's coordinates re-expressed frame by frame.
  - Takeaway: "A transform is a change of viewpoint; chaining viewpoints is matrix multiplication."
  - `loop_outro(self, 2)`.
  Every number on screen comes from `r101.geometry`.

- [ ] **Step 4: Preview, inspect, check audio**

Run: `.venv/bin/python tools/manim_scenes/render.py 2 && .venv/bin/python tools/manim_scenes/preview.py 2 --frames 32 && .venv/bin/python tools/manim_scenes/qa_audio.py 2 && .venv/bin/python -m pytest -q tests`
Expected: the contact sheet `media/previews/part02.png`, read frame by frame, shows no overlapping text, nothing clipped at the edges and no leftover objects between acts; 0 flagged clips; all tests pass; duration between 3:00 and 5:00 (`ffprobe`).

- [ ] **Step 5: Final render and commit**

Run: `.venv/bin/python tools/manim_scenes/render.py --final 2 && ls -la videos/part02.*`
Expected: `part02.mp4` (under 15 MB, with video, audio and subtitle streams), `part02.srt`, `part02.vtt`.
`git add tools tests videos r101 && git commit -m "Part 2: rotations and rigid transforms (reference Part)"`

---

### Task 8: Parts 1, 3 and 4 (three independent sub-tasks, run in parallel)

**Files (per Part N with slug S):**
- Create: `tools/notebook_builder/nb1/secNN_S.py`, `tools/manim_scenes/partNN_S.py`
- Slugs: `sec01_robot_loop` / `part01_robot_loop`, `sec03_fk` / `part03_fk`, `sec04_ik` / `part04_ik`

**Interfaces:**
- Consumes: Tasks 2–6, and Part 2 as the worked example of every convention.
- Produces: `CELLS`, `PART`, scene `PartNN`, `videos/partNN.{mp4,srt,vtt}`.

**Part work order** (the same checklist is reused by the plans for notebooks 2–5):

- [ ] Read the spec's row for the Part, `sec02_transforms.py` and `part02_transforms.py`.
- [ ] Write the section: header, `video(N)`, then sections that each go intuition → maths → `src(...)` or inline code → experiment → "what to notice"; at least two quizzes, at least one exercise; "On a real robot"; takeaways and bridge.
- [ ] Assemble and execute both variants with the commands of Task 7 Step 2; 0 errors; every exercise prints PASS in the solutions variant.
- [ ] Write the scene: title card, hook question, three or four acts, takeaway, `loop_outro(self, N)`; 450–800 narration words; numbers computed with `r101`.
- [ ] Preview render, contact sheet inspected, `qa_audio` with 0 flagged clips, `pytest -q tests` green, duration 3–5 minutes.
- [ ] Final render; commit section, scene and `videos/partNN.*`.

**Part 1 · The robot loop.** Sections: 1.1 what a robot is (the loop, with a 30-line simulated loop: a 2-link arm with a noisy joint sensor, a moving-average estimator, a straight-line plan, a proportional controller, `fk_planar` to draw it); 1.2 configuration and degrees of freedom (examples: door, planar arm, free rigid body, car; Grübler's count); 1.3 configuration space versus task space (the two angles of the arm as a point in a square whose edges wrap; an obstacle in the workspace computed into configuration space on a 200 × 200 grid and plotted side by side); 1.4 the map of the course (table of the 22 Parts against the loop boxes). Quizzes: degrees of freedom of a rigid body in space; why configuration space wraps. Exercise `1.1` `in_collision(q, lengths, circle_center, circle_radius)`: segment-circle test, used to draw the configuration-space obstacle. Video acts: the loop assembling box by box; the arm's angles as a point in the square; the obstacle morphing into its configuration-space blob; the course map.

**Part 3 · Forward kinematics.** Sections: 3.1 two links by trigonometry (`src("kinematics", "fk_planar")`); 3.2 the same result as a product of transforms; 3.3 a chain is a list of fixed transforms and joint axes (`src("kinematics", "Chain", "fk")`; the Panda read from its MJCF); 3.4 checking our FK against MuJoCo on random configurations and rendering the Panda with `render`; 3.5 the workspace (sample 20,000 configurations of the planar arm and of the Panda; scatter of reachable points). Quizzes: which transform is applied first in `T_base_tip`; how the workspace of a 2-link arm changes when `l2 > l1`. Exercise `3.1` `fk_three_link(q, lengths)`, by composing `se2`-style 3 × 3 transforms, tested against `fk_planar`. Video acts: trigonometry for two links; frames stacking joint by joint; one joint moving everything downstream; the workspace being swept; the Panda's seven frames.

**Part 4 · Jacobians and inverse kinematics.** Sections: 4.1 the two analytic solutions of the 2-link arm (`src("kinematics", "ik_planar_2link")`); 4.2 velocity kinematics and the Jacobian (`src("kinematics", "jacobian_planar", "numeric_jacobian")`, columns drawn as arrows at the tip); 4.3 singularities and the manipulability ellipse (`src("kinematics", "manipulability")`; ellipse animated as the elbow straightens); 4.4 IK as iteration: Jacobian transpose, pseudo-inverse, damped least squares on the planar arm, with error curves near a singularity; 4.5 the 6-D Jacobian and pose IK on the Panda (`src("kinematics", "jacobian", "pose_error", "ik_dls")`), tracking a circle with the hand in MuJoCo and showing it with `show_video`; 4.6 redundancy and the null space (the elbow moving while the hand stays put). Quizzes: what a zero singular value of `J` means physically; what damping trades away; how many solutions a 7-joint arm has for one hand pose. Exercises: `4.1` `jacobian_transpose_step(q, target, lengths, alpha)`; `4.2` `dls_step(J, e, damping)`, tested against the closed form. Video acts: wiggling each joint draws a column of `J`; the ellipse collapsing at a singularity; IK steps converging to a target; damping taming the blow-up; the Panda's elbow swinging in the null space.

---

### Task 9: Notebook 1 integration, README, macOS smoke test, push

**Files:**
- Create: `01_geometry.ipynb`, `README.md`, `.github/workflows/mac-smoke.yml`, `tests/test_notebooks.py`
- Modify: `tools/manim_scenes/voice.py` (`VOICE`, if another sample is preferred)

**Interfaces:**
- Consumes: all previous tasks.
- Produces: the executed notebook at the repository root; the pushed repository.

- [ ] **Step 1: Notebook execution test**

`tests/test_notebooks.py`:
```python
import os, subprocess, sys, pytest
import assemble
pytestmark = pytest.mark.slow

@pytest.mark.parametrize("n", sorted(assemble.NOTEBOOKS))
@pytest.mark.parametrize("solutions", [False, True])
def test_notebook_runs_clean_in_fast_mode_on_cpu(n, solutions, tmp_path):
    src, dst = tmp_path / "nb.ipynb", tmp_path / "out.ipynb"
    assemble.build(n, out=str(src), solutions=solutions)
    r = subprocess.run([sys.executable, str(assemble.ROOT / "tools/notebook_builder/run_nb.py"), str(src), str(dst),
                        "--fast", "--device", "cpu"], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-3000:]
    if solutions:
        text = dst.read_text()
        assert text.count("PASS - all tests passed") == text.count("register_exercise(")
```
Run: `.venv/bin/python -m pytest -q tests` — all pass, including the slow tests.

- [ ] **Step 2: Build the committed notebook**

Run: `.venv/bin/python tools/notebook_builder/assemble.py 1 && .venv/bin/python tools/notebook_builder/run_nb.py 01_geometry.ipynb 01_geometry.ipynb && ls -la 01_geometry.ipynb`
Expected: `0 errors`; file under 15 MB. Then time a CPU run: `R101_DEVICE=cpu` with `torch.set_num_threads(8)`; expected under 12 minutes (notebook 1 should take under 2).

- [ ] **Step 3: Final renders of Parts 1–4 and audio check**

Run: `.venv/bin/python tools/manim_scenes/render.py --final --jobs 4 1 2 3 4 && .venv/bin/python tools/manim_scenes/qa_audio.py 1 2 3 4 && du -ch videos/*.mp4`
Expected: four videos with video, audio and subtitle streams, each 3–5 minutes and under 15 MB; 0 flagged clips.

- [ ] **Step 4: README**

Sections: what the course is and the table of notebooks and Parts (with those not yet built marked "coming"); setup on a Mac and on Linux (`python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt && python -m r101.doctor && jupyter lab`); how devices are chosen and how to override; `TRAIN = False` and `R101_FAST`; the videos and captions; regenerating notebooks and videos; licences of the vendored models; the voice samples in `docs/voice_samples/` and how to switch voice.

- [ ] **Step 5: macOS smoke workflow** (assumption 4)

`.github/workflows/mac-smoke.yml`:
```yaml
name: mac-smoke
on:
  workflow_dispatch:
  push:
    branches: [main]
    paths: ["r101/**", "tests/**", "tools/notebook_builder/**", "requirements.txt", ".github/workflows/mac-smoke.yml"]
jobs:
  smoke:
    runs-on: macos-15
    timeout-minutes: 30
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with: { python-version: "3.12", cache: pip }
      - run: pip install -r requirements.txt nbformat nbclient pytest
      - run: python -m r101.doctor
      - run: python -c "import torch; print('mps available:', torch.backends.mps.is_available())"
      - run: R101_FAST=1 python -m pytest -q tests -m "not video"
```
The slow tests in that run execute every notebook on the macOS CPU. If `mps available` prints `True`, add `R101_EXPECT_MPS: "1"` to the doctor step's environment and a step that runs each notebook with `--fast --device mps`.

- [ ] **Step 6: Push and check the run**

Run: `git add -A && git commit -m "Notebook 1: geometry, with narrated videos for Parts 1-4" && git push && gh run watch $(gh run list --workflow mac-smoke --limit 1 --json databaseId --jq '.[0].databaseId')`
Expected: the push succeeds; the workflow passes. Record in the README whether the runner exposed MPS. If the workflow fails for a reason specific to the runner (no GL context, no MPS), apply the fallback from the spec's assumption table and say so in the README.

---

## Self-review notes

- **Spec coverage for step 1:** repository and remote (Task 1); `r101` core, quiz, viz, doctor (Tasks 2–3); builder with `src` and captions (Task 4); voice, style, render, QA, pronunciation (Task 5); geometry, kinematics, Panda (Task 6); Parts 1–4 (Tasks 7–8); executed notebook, CPU timing, README, macOS check (Task 9). All five assumptions in the spec's table are tested: 1 and 2 in Task 1, 3 (the `<track>` element) by opening the notebook in JupyterLab during Task 7 Step 2, 4 in Task 9, 5 already confirmed (Panda Apache-2.0, G1 BSD-3-Clause).
- **Deferred to later plans:** `r101` modules for dynamics, control, planning, estimation, environments, the expert and learning code; the G1 asset; `tools/train/`; checkpoints.
