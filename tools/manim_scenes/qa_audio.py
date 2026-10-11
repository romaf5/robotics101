"""Listen to the narration: transcribe every voiceover clip of a Part with Whisper and flag clips whose transcript
differs from the text that was sent to the voice (garbled words, cut-off audio).

    qa_audio.py 2 4 [--threshold 0.8] [--model small.en]

Uses faster-whisper from the project venv (CPU, int8).  Reads media/voiceovers/partNN/cache.json (one entry per
generated clip; stale clips of edited lines are included).  Exits with status 1 if any clip is flagged.
"""
import argparse
import difflib
import json
import os
import re
import subprocess
import sys

import numpy as np

from render import MEDIA

ONES = "zero one two three four five six seven eight nine".split()


def norm(text):
    text = text.lower().replace("%", " percent").replace("+", " plus ")
    text = re.sub(r"(\d)\.(\d)", lambda m: f"{m.group(1)} point {m.group(2)}", text)
    text = re.sub(r"\d", lambda m: f" {ONES[int(m.group(0))]} ", text)  # digit by digit: crude but symmetric enough
    out, prev_single = [], False
    for w in re.sub(r"[^a-z ]+", " ", text).split():  # "s e" and "se" compare equal
        single = len(w) == 1 and w not in ("a", "i")
        if single and prev_single:
            out[-1] += w
        else:
            out.append(w)
        prev_single = single
    return out


def load_audio(path):
    raw = subprocess.run(["ffmpeg", "-loglevel", "error", "-i", str(path), "-f", "f32le", "-ac", "1", "-ar", "16000",
                          "-"], capture_output=True, check=True, stdin=subprocess.DEVNULL, timeout=120).stdout
    return np.frombuffer(raw, np.float32)


def main():
    p = argparse.ArgumentParser(description="Transcribe a Part's narration clips and flag garbled ones.")
    p.add_argument("parts", nargs="+", type=int)
    p.add_argument("--threshold", type=float, default=0.8)
    p.add_argument("--model", default="small.en")
    a = p.parse_args()
    from faster_whisper import WhisperModel
    model = WhisperModel(a.model, device="cpu", compute_type="int8", cpu_threads=min(16, os.cpu_count() or 1))
    total = 0
    for n in a.parts:
        cache = MEDIA / "voiceovers" / f"part{n:02d}"
        entries = {}
        for e in json.loads((cache / "cache.json").read_text()):
            entries[e["final_audio"]] = e["input_data"]["input_text"]
        flagged = 0
        for audio, text in entries.items():
            segs, _ = model.transcribe(load_audio(cache / audio), beam_size=5)
            heard = " ".join(s.text.strip() for s in segs)
            r = difflib.SequenceMatcher(None, norm(text), norm(heard)).ratio()
            if r < a.threshold:
                flagged += 1
                print(f"part{n:02d} {r:.2f}\n  sent:  {text}\n  heard: {heard}")
        print(f"part{n:02d}: {len(entries)} clips, {flagged} flagged (similarity < {a.threshold})")
        total += flagged
    sys.exit(1 if total else 0)


if __name__ == "__main__":
    main()
