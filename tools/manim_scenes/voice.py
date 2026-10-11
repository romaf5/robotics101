"""Narration: Kokoro (a local neural TTS) through manim-voiceover, with a pronunciation map.

`R101Scene.say(text)` speaks `spoken(text)` and shows `text` as the subtitle.  To change the voice, set `VOICE`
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

with warnings.catch_warnings():  # pydub (imported by manim) uses the stdlib's deprecated audioop module
    warnings.filterwarnings("ignore", "'audioop' is deprecated", DeprecationWarning)
    from manim import config
    from manim_voiceover import VoiceoverScene
    from manim_voiceover.helper import remove_bookmarks
    from manim_voiceover.services.base import SpeechService, initialize_speech_service

VOICE, SPEED = "af_heart", 1.0     # changed once the samples from Task 1 have been heard
SAMPLE_RATE = 24000                # Kokoro's output rate

# written form (subtitles) -> spoken form (TTS).  Longest keys win ("RRT*" over "RRT").  A key that starts or ends
# with a letter or digit only matches at a word boundary on that side, so "PD" does not fire inside "PDF".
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


def _key_pattern(key):
    left = r"\b" if key[0].isalnum() else ""
    right = r"\b" if key[-1].isalnum() else ""
    return left + re.escape(key) + right


_PATTERN = re.compile("|".join(_key_pattern(k) for k in sorted(PRONUNCIATION, key=len, reverse=True)))
_ACRONYM = re.compile(r"\b[A-Z][A-Z0-9]{1,}\b")


def spoken(text):
    """The text the voice reads: abbreviations spelled out, symbols in words."""
    return " ".join(_PATTERN.sub(lambda m: PRONUNCIATION[m.group(0)], text).split())


def unreadable(text):
    """Things in a narration line the voice would garble: non-ASCII symbols and acronyms missing from the map."""
    rest = _PATTERN.sub(" ", text)
    return sorted(set(re.findall(r"[^\x00-\x7F’‘“”–—]", rest)) | set(_ACRONYM.findall(rest)))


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
        # one cache per scene class, so Parts can render in parallel without sharing manim-voiceover's cache.json
        cache = Path(config.media_dir) / "voiceovers" / type(self).__name__.lower()
        cache.mkdir(parents=True, exist_ok=True)
        self.set_speech_service(KokoroService(cache_dir=str(cache)))

    @contextmanager
    def say(self, text):
        """Speak `text` (through the pronunciation map) and show it as the subtitle; yields the tracker."""
        text = " ".join(text.split())
        with self.voiceover(text=spoken(text), subcaption=text) as tracker:
            yield tracker

    def narrate(self, text, *animations, lag=0.0, **play_kwargs):
        """Speak `text` while playing `animations` over (most of) its duration."""
        with self.say(text) as tracker:
            if animations:
                run_time = play_kwargs.pop("run_time", max(0.5, tracker.duration * 0.85 - lag))
                if lag:
                    self.wait(lag)
                self.play(*animations, run_time=run_time, **play_kwargs)
