"""Narration: Kokoro (a local neural TTS) through manim-voiceover, with a pronunciation map.

`R101Scene.say(text)` speaks `spoken(text)` and shows `caption(text)` as the subtitle (the line as written, with
"part four" as "Part 4").  To change the voice, set `VOICE`
(any Kokoro voice, e.g. "am_michael", "bm_george") or `SPEED`; to use another engine (ElevenLabs, OpenAI, your own
recordings) swap `KokoroService(...)` in `R101Scene.setup` for another manim-voiceover service.  The scenes' timing
follows the audio, so nothing else changes.

Nothing here loads Kokoro at import time: the pipeline is created on the first clip that is not cached, once per
process.
"""
import re
import subprocess
import warnings
from contextlib import contextmanager
from pathlib import Path

# pydub (imported by manim) uses the stdlib's deprecated audioop module.  The same filter sits at the top of style.py,
# so the tools stay quiet whichever of the two is imported first (pytest.ini carries it for the tests).
warnings.filterwarnings("ignore", ".*audioop.*", DeprecationWarning)

from manim import config  # noqa: E402
from manim_voiceover import VoiceoverScene  # noqa: E402
from manim_voiceover.helper import remove_bookmarks  # noqa: E402
from manim_voiceover.services.base import SpeechService, initialize_speech_service  # noqa: E402

VOICE, SPEED = "af_heart", 1.0     # changed once the samples from Task 1 have been heard
SAMPLE_RATE = 24000                # Kokoro's output rate

# written form (subtitles) -> spoken form (TTS).  Longest keys win ("RRT*" over "RRT").  A key that starts or ends
# with a letter or digit only matches at a word boundary on that side, so "PD" does not fire inside "PDF".
# A key that ends in a letter or digit (other than "s") also matches its plural and possessive, with the suffix
# re-appended: "VLAs" -> "V L As", "GPU's" -> "G P U's".  Where that would sound wrong ("degrees of freedoms"),
# the plural has its own key.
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
    "LiDAR": "lie dar", "IMU": "I M U", "URDF": "U R D F", "MJCF": "M J C F", "CoM": "center of mass",
    "DoFs": "degrees of freedom", "CoMs": "centers of mass",
    "Dijkstra": "Dike struh",
    "DDIM": "D D I M",
}
_SUFFIX = "['’]?s"  # plural or possessive


def _key_pattern(key):
    left = r"\b" if key[0].isalnum() else ""
    if not key[-1].isalnum():
        return left + re.escape(key)
    plural = f"(?:{_SUFFIX})?" if key[-1] != "s" else ""
    return left + re.escape(key) + plural + r"\b"


_PATTERN = re.compile("|".join(_key_pattern(k) for k in sorted(PRONUNCIATION, key=len, reverse=True)))
_ACRONYM = re.compile(r"\b[A-Z][A-Z0-9]+s?\b")      # "XYZ", "XYZs" (a possessive "XYZ's" is caught as "XYZ")
_SYMBOL = re.compile(r"->|<-|=>|[\^=_*+]")          # arrows and operators the voice reads badly or not at all


def _say(match):
    text = match.group(0)
    if text in PRONUNCIATION:
        return PRONUNCIATION[text]
    key = re.sub(f"{_SUFFIX}$", "", text)
    return PRONUNCIATION[key] + text[len(key):]


def spoken(text):
    """The text the voice reads: abbreviations spelled out (with their plurals), symbols in words."""
    return " ".join(_PATTERN.sub(_say, text).split())


_UNITS = "one two three four five six seven eight nine".split()
_NUMBER_WORDS = {w: i + 1 for i, w in enumerate(_UNITS + "ten eleven twelve thirteen fourteen fifteen sixteen "
                                                         "seventeen eighteen nineteen".split())}
_NUMBER_WORDS.update({"twenty": 20, **{f"twenty{sep}{w}": 21 + i for i, w in enumerate(_UNITS[:2]) for sep in "- "}})
# "part" (or "Part") followed by a Part's number in words, one to twenty-two, as a whole word: not the start of a
# longer number ("twenty three") or of a hyphenated word ("one-sided")
_PART_NUMBER = re.compile(r"\b[Pp]art (" + "|".join(sorted(_NUMBER_WORDS, key=len, reverse=True)) + r")\b"
                          r"(?!-\w| (?:" + "|".join(_UNITS) + r")\b)")


def caption(text):
    """The subtitle of a narration line: a Part named by its number is written as the notebook writes it,
    "in part four" -> "in Part 4", "from part twenty-two" -> "from Part 22".  Every other "part" ("in the next
    part", "the moving part") is left alone.  The voice still reads the line as written."""
    return _PART_NUMBER.sub(lambda m: f"Part {_NUMBER_WORDS[m.group(1)]}", text)


def unreadable(text):
    """Things in a narration line the voice would garble: non-ASCII symbols, acronyms missing from the map, and
    ASCII arrows and operators (->, <-, =>, ^, =, _, and * or + outside a mapped key such as "A*")."""
    rest = _PATTERN.sub(" ", text)
    found = set(re.findall(r"[^\x00-\x7F’‘“”–—]", rest)) | set(_ACRONYM.findall(rest)) | set(_SYMBOL.findall(rest))
    return sorted(found)


class KokoroService(SpeechService):
    """Kokoro (local neural TTS). One mp3 per distinct text, cached by manim-voiceover.

    The clip is written as mp3 (not wav) because manim-voiceover measures durations and Manim mixes sounds from
    the cached file; mp3 keeps the caches small and matches what the earlier video's pipeline used.
    """
    _pipe = None  # KPipeline, created lazily on the first uncached clip and shared by the process

    def __init__(self, voice=VOICE, speed=SPEED, **kwargs):
        initialize_speech_service(self, kwargs)
        self.voice, self.speed = voice, speed

    @classmethod
    def pipeline(cls):
        if cls._pipe is None:
            from kokoro import KPipeline  # heavy (torch): imported only when a clip must be synthesised
            cls._pipe = KPipeline(lang_code="a", repo_id="hexgrad/Kokoro-82M")
        return cls._pipe

    def generate_from_text(self, text, cache_dir=None, path=None, **kwargs):
        import numpy as np
        import soundfile as sf
        cache_dir = Path(cache_dir or self.cache_dir)
        input_text = remove_bookmarks(text)
        input_data = {"input_text": input_text, "service": "kokoro", "voice": self.voice, "speed": self.speed}
        final = f"{self.get_audio_basename(input_data)}.mp3"
        if not (cache_dir / final).exists():
            chunks = [np.asarray(a) for _, _, a in self.pipeline()(input_text, voice=self.voice, speed=self.speed)
                      if a is not None]
            audio = np.concatenate(chunks)
            wav = cache_dir / f"{final}.wav"
            sf.write(str(wav), audio, SAMPLE_RATE)
            tmp = cache_dir / f"{final}.tmp.mp3"
            subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(wav), "-c:a", "libmp3lame", "-q:a", "2",
                            str(tmp)], check=True)
            tmp.rename(cache_dir / final)  # atomic: an interrupted encode never leaves a truncated clip
            wav.unlink()
        return {"input_text": text, "input_data": input_data, "original_audio": final}


class R101Scene(VoiceoverScene):
    """Base scene of every Part: narration via `with self.say("..."):` or `self.narrate("...", *animations)`."""

    def setup(self):
        # One set of caches per scene class, so Parts can render in parallel: manim-voiceover's cache.json, and
        # Manim's Text / Tex SVG caches (written check-then-write, not atomically, so two processes building the
        # same label could read a half-written file).  Set here, before construct() builds any mobject.
        name = type(self).__name__.lower()
        config.text_dir = f"{{media_dir}}/texts/{name}"
        config.tex_dir = f"{{media_dir}}/Tex/{name}"
        cache = Path(config.media_dir) / "voiceovers" / name
        cache.mkdir(parents=True, exist_ok=True)
        self.set_speech_service(KokoroService(cache_dir=str(cache)))

    @contextmanager
    def say(self, text):
        """Speak `text` (through the pronunciation map) and show `caption(text)` as the subtitle; yields the
        tracker."""
        text = " ".join(text.split())
        with self.voiceover(text=spoken(text), subcaption=caption(text)) as tracker:
            try:
                yield tracker
            except BaseException:
                # manim-voiceover's voiceover() waits out the clip in a `finally`, even while an exception escapes.
                # If the exception came from inside a play, that wait opens a new partial-movie encoder over the
                # open one, whose non-daemon thread then blocks for ever and the process never exits.  With no
                # current tracker, wait_for_voiceover() does nothing and Manim's own abort seals the open encoder.
                self.current_tracker = None
                raise

    def narrate(self, text, *animations, lag=0.0, **play_kwargs):
        """Speak `text` while playing `animations` over (most of) its duration."""
        with self.say(text) as tracker:
            if animations:
                run_time = play_kwargs.pop("run_time", max(0.5, tracker.duration * 0.85 - lag))
                if lag:
                    self.wait(lag)
                self.play(*animations, run_time=run_time, **play_kwargs)
