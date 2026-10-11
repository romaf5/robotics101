# Video pipeline

One narrated, 3Blue1Brown-style Manim video per Part. Scenes are `partNN_*.py` with a class `PartNN(R101Scene)`;
`part00_smoke.py` is a 15-second smoke test of the whole pipeline, not a lesson.

- `voice.py`: the voice (Kokoro, a local neural TTS, through `manim-voiceover`), the pronunciation map,
  `R101Scene` with `say` / `narrate`.
- `style.py`: colour roles (plus `INK` for ordinary text and `EMPH` for emphasis), the Part list, text helpers,
  title card, the loop diagram and outro, takeaway, `end_act` (the last line of every act), `rebuild` (animate
  anything that is a function of one parameter), `planar_arm` / `arm_to`, 3-D shapes in a fixed oblique projection
  (`proj`, `triad`, `box3d`, `ring3d`, `path3d`), and `num_matrix` (a matrix of numbers that updates in place,
  with `block` to box some of its cells). Scenes do `from style import *` and never hard-code colours. `style.py`
  also puts the repository root on `sys.path`, so a scene imports `r101` after it.
- `part02_transforms.py` is the reference scene, and `docs/authoring-a-part.md` is the guide: read both before
  writing a scene.
- `render.py`, `preview.py`, `qa_audio.py`, `script.py`: the tools below.

## Install

Python packages come from `requirements-dev.txt` (manim, manim-voiceover, kokoro, soundfile, faster-whisper).
System packages (Debian / Ubuntu / WSL):

```bash
sudo apt install libcairo2-dev libpango1.0-dev pkg-config ffmpeg texlive-latex-base texlive-latex-extra \
    texlive-fonts-recommended dvisvgm cm-super espeak-ng
```

The text font is Latin Modern Roman (shipped with TeX Live as `lmroman*.otf`). Kokoro downloads its weights
from Hugging Face on first use and runs on the GPU when there is one. The "SoX could not be found" warning from
manim-voiceover is harmless: SoX is only used to change the speed of finished clips, which this pipeline does not.

## Commands

Run from the repository root with the project venv:

```bash
.venv/bin/python tools/manim_scenes/render.py 2               # 480p15 preview -> media/videos/part02_*/480p15/Part02.mp4
.venv/bin/python tools/manim_scenes/render.py 2 3 4 --jobs 3  # several Parts in parallel (logs in media/logs/)
.venv/bin/python tools/manim_scenes/preview.py 2              # contact sheet (32 frames) of the preview -> media/previews/part02.png
.venv/bin/python tools/manim_scenes/preview.py --final 2      # the same of videos/part02.mp4 -> media/previews/part02_final.png
.venv/bin/python tools/manim_scenes/qa_audio.py 2             # Whisper transcribes every clip, flags similarity < 0.8
.venv/bin/python tools/manim_scenes/script.py 2 3             # narration with word counts -> media/script.md
.venv/bin/python tools/manim_scenes/render.py --final 2       # 1080p30 -> videos/part02.mp4 + .srt + .vtt
.venv/bin/python tools/manim_scenes/render.py --final all     # every Part from 1 on (the smoke scene 0 only when named)
.venv/bin/python tools/manim_scenes/render.py 2 --timeout 600 # give up on a Part after 10 minutes
.venv/bin/python -m pytest -q tests/test_scenes.py            # scene-file contract and pronunciation checks
```

`render.py` never hangs, so it is safe to run unattended. Each Part's Manim runs in its own process group with a
time limit (`--timeout SECONDS`, default 1800 for a preview and 3600 for a final), and its log is watched: a
Python traceback at the end of the log followed by 30 seconds without further output is a failure straight away.
On a failure or a timeout the whole process group is killed and the tool prints `part N: FAILED (<reason>; see
<log>)` with the last lines of the traceback; the other Parts of the batch finish, then the tool exits non-zero.
The reasons are `exit code N` (the scene raised and Manim exited), `traceback, then no output for 30 s` (it raised
and then got stuck), `timed out after T s`, and `another preview|final render of part N is running, PID P` (a
lock, `media/logs/partNN[_final].lock`, stops two renders of the same Part and quality from writing the same files;
the lock dies with its process, so a crash never leaves it stuck).

Nothing outlives `render.py`: Ctrl-C, SIGTERM and SIGHUP (a closed terminal, a harness timing out the command) kill
every running Manim before it exits (status 143 or 129 for the two signals). On Linux the jobs also die if
`render.py` is SIGKILLed; on macOS a SIGKILLed `render.py` leaves its running Manim processes behind.

The end-to-end render tests are marked `slow` as well as `video`; `pytest -m "not slow"` skips them.

A final render writes `videos/partNN.mp4` (H.264 + AAC + a soft English `mov_text` subtitle track, faststart),
`videos/partNN.srt` and `videos/partNN.vtt`. If the mp4 is over 15 MB its video is re-encoded with x264 CRF 24.
Everything under `media/` is a cache and is ignored by git.

Review loop for a Part: render the preview, look at the contact sheet (overlaps, clipping, leftover objects, text
off-screen), run `qa_audio.py` (0 flagged clips), check the length (3 to 5 minutes, 450 to 800 narration words),
then render the final.

## Writing a scene

```python
from style import *

class Part06(R101Scene):
    def construct(self):
        title_card(self, 6)                      # also stores self.header
        with self.say("A line of narration, as a string literal."):
            self.play(...)                       # animations run while the line is spoken
        self.narrate("Another line.", FadeIn(thing))   # one animation stretched over the line
        end_act(self)                            # last line of every act: clears the stage, keeps the header
        with self.say("The takeaway, as a sentence.") as tr:
            takeaway(self, "The one-line takeaway.", keep=[self.header], hold=max(2.0, tr.duration - 1.2))
        loop_outro(self, 6)                      # every video ends on the loop with its boxes lit
```

Narrate with `self.say` / `self.narrate`, not manim-voiceover's `self.voiceover`: when a scene raises inside a
narrated `play`, the plain `voiceover` block waits out the clip anyway, opens a second movie encoder over the
open one, and Manim never exits; `say` skips that wait on an exception.
Narration lines must be string literals: the tests and `script.py` read them with `ast`. Each line is cached as
one clip in `media/voiceovers/partNN/`, so editing a line regenerates only that clip.

## Changing the voice

Set `VOICE` (any Kokoro voice: `af_heart`, `am_michael`, `bm_george`, ...) or `SPEED` in `voice.py` and re-render;
the clip cache is keyed on the voice and speed, so old clips are not reused. To use another engine (ElevenLabs,
OpenAI, recorded audio), replace `KokoroService(...)` in `R101Scene.setup` with another manim-voiceover speech
service. Scene timing follows the audio, so no scene changes.

## Adding a pronunciation

Subtitles show the written form, the voice reads the spoken form. Add an entry to `PRONUNCIATION` in `voice.py`:

```python
"DDP": "D D P",
```

The longest matching key wins (`"RRT*"` before `"RRT"`). A key that starts or ends with a letter or digit only
matches at a word boundary on that side, so `"PD"` does not fire inside `"PDF"`. Plurals and possessives come for
free (`"VLAs"` is read "V L As", `"GPU's"` "G P U's"); where the plain `s` would sound wrong, add the plural as its
own key (`"DoFs": "degrees of freedom"`). The tests fail on any narration line that contains a non-ASCII symbol,
an all-caps acronym (or its plural) missing from the map, or an ASCII arrow or operator (`->`, `<-`, `=>`, `^`,
`=`, `_`, a stray `*` or `+`): see `voice.unreadable`. Write those out in words, or add the term here, before the
scene passes.

Each scene class keeps its own caches (`media/voiceovers/`, `media/texts/`, `media/Tex/` under its lower-case
name), so Parts render in parallel safely. Build mobjects inside `construct`, not at module level, so they use
them.
