"""Render Parts.  render.py [--final] [--jobs N] [--timeout SECONDS] 2 4 | all

Preview: 480p15 (fast), in media/videos/partNN_*/480p15/PartNN.mp4.
Final: 1080p30, written to videos/partNN.mp4 (video + AAC audio + a soft English subtitle track, faststart) with
videos/partNN.srt and videos/partNN.vtt beside it; a file over 15 MB has its video re-encoded with x264 CRF 24.
Parts render in parallel processes; each scene keeps its own voiceover cache (media/voiceovers/partNN), so they
never share manim-voiceover's cache file.  Manim's output goes to media/logs/partNN[_final].log.

A render never hangs.  Manim runs in its own process group, with a time limit per Part (`--timeout`, default
1800 s for a preview and 3600 s for a final), and the log is watched while it runs: a Python traceback followed by
30 s without any further output counts as a failure at once.  On a failure or a timeout the whole process group
(Manim, ffmpeg, anything a scene started) is killed and `part N: FAILED (<reason>; see <log>)` is printed with
the last lines of the traceback; the other Parts of the batch carry on, and the script exits non-zero at the end.
"""
import argparse
import os
import pathlib
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

ROOT = pathlib.Path(__file__).resolve().parent          # tools/manim_scenes
REPO = ROOT.parents[1]
MEDIA, VIDEOS = REPO / "media", REPO / "videos"
MAX_BYTES = 15_000_000
PREVIEW_TIMEOUT, FINAL_TIMEOUT = 1800, 3600              # seconds per Part
STALL = 30                                               # seconds of silence after a traceback that mean "stuck"
FFMPEG_TIMEOUT = 1800
TRACEBACK = "Traceback (most recent call last)"          # Python's header; Manim's rich traceback carries it too


def part_files():
    return {int(p.name[4:6]): p for p in sorted(ROOT.glob("part[0-9][0-9]_*.py"))}


def scene_name(path):
    return f"Part{int(path.name[4:6]):02d}"


def preview_path(path, media=MEDIA):
    return pathlib.Path(media) / "videos" / path.stem / "480p15" / f"{scene_name(path)}.mp4"


def final_path(path, media=MEDIA):
    return pathlib.Path(media) / "videos" / path.stem / "1080p30" / f"{scene_name(path)}.mp4"


def srt_to_vtt(text):
    """WebVTT from SubRip: a header, and '.' instead of ',' before the milliseconds."""
    text = text.lstrip("﻿").replace("\r\n", "\n")
    return "WEBVTT\n\n" + re.sub(r"(\d{2}:\d{2}:\d{2}),(\d{3})", r"\1.\2", text)


def ffmpeg(*args):
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", *map(str, args)], check=True, stdin=subprocess.DEVNULL,
                   timeout=FFMPEG_TIMEOUT)


def package(n, mp4):
    """videos/partNN.mp4 (+ soft subtitles) and videos/partNN.srt / .vtt from Manim's 1080p30 output."""
    VIDEOS.mkdir(exist_ok=True)
    out, srt = VIDEOS / f"part{n:02d}.mp4", mp4.with_suffix(".srt")
    subs = []
    if srt.exists() and srt.read_text().strip():
        shutil.copy(srt, VIDEOS / f"part{n:02d}.srt")
        (VIDEOS / f"part{n:02d}.vtt").write_text(srt_to_vtt(srt.read_text()))
        subs = ["-i", VIDEOS / f"part{n:02d}.srt"]
    maps = ["-map", "0:v", "-map", "0:a", *(["-map", "1", "-c:s", "mov_text", "-metadata:s:s:0", "language=eng"]
                                           if subs else [])]
    tmp = out.with_suffix(".tmp.mp4")
    ffmpeg("-i", mp4, *subs, *maps, "-c:v", "copy", "-c:a", "copy", "-movflags", "+faststart", tmp)
    if tmp.stat().st_size > MAX_BYTES:
        size = tmp.stat().st_size
        ffmpeg("-i", mp4, *subs, *maps, "-c:v", "libx264", "-crf", "24", "-preset", "slow", "-pix_fmt", "yuv420p",
               "-c:a", "copy", "-movflags", "+faststart", tmp)
        print(f"part {n}: {size / 1e6:.1f} MB > {MAX_BYTES / 1e6:.0f} MB, re-encoded to {tmp.stat().st_size / 1e6:.1f} MB")
    tmp.replace(out)
    return out


class LogWatch:
    """Follows a growing log file.  `check(now)` returns a reason once a traceback has appeared and the log has
    then not grown for `stall` seconds (a process that should have exited but did not), else None.  Silence
    without a traceback is never flagged here: long quiet stretches are normal, and the timeout covers them."""

    def __init__(self, path, stall=STALL):
        self.path, self.stall = pathlib.Path(path), stall
        self.offset, self.carry, self.seen, self.changed = 0, "", False, None

    def check(self, now):
        try:
            size = self.path.stat().st_size
        except FileNotFoundError:
            size = 0
        if self.changed is None or size != self.offset:
            self.changed = now
            if size > self.offset:
                with open(self.path, "rb") as f:
                    f.seek(self.offset)
                    chunk = self.carry + f.read(size - self.offset).decode("utf-8", errors="replace")
                self.seen = self.seen or TRACEBACK in chunk
                self.carry = chunk[-len(TRACEBACK):]       # a marker split across two reads is still found
            self.offset = size
        if self.seen and now - self.changed >= self.stall:
            return f"traceback, then no output for {self.stall:.0f} s"
        return None


def traceback_tail(log, lines=8):
    """The last `lines` non-blank lines of the last traceback in `log` (of the whole log if there is none)."""
    text = pathlib.Path(log).read_text(errors="replace")
    i = text.rfind(TRACEBACK)
    rows = [r.rstrip() for r in (text[i:] if i >= 0 else text).splitlines()]
    return [r for r in rows if r.strip()][-lines:]


_LIVE = set()                    # running Manim processes, killed on Ctrl-C
_LIVE_LOCK = threading.Lock()


def kill_group(proc, grace=5.0):
    """SIGTERM, then SIGKILL, to every process in `proc`'s process group (it leads one: start_new_session)."""
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except ProcessLookupError:
        proc.wait()
        return
    try:
        proc.wait(timeout=grace)
    except subprocess.TimeoutExpired:
        pass
    try:
        os.killpg(proc.pid, signal.SIGKILL)    # anything that ignored SIGTERM, or outlived the leader
    except ProcessLookupError:
        pass
    proc.wait()


def run_manim(cmd, log, timeout, cwd=ROOT, stall=STALL, poll=0.5):
    """Run `cmd` in its own process group with its output in `log`.  Returns None on success, else the reason it
    failed: "exit code N", "timed out after T s", or a traceback followed by `stall` seconds of silence.  The
    whole process group is killed before returning, whatever happened."""
    log = pathlib.Path(log)
    log.parent.mkdir(parents=True, exist_ok=True)
    with open(log, "w") as f:
        proc = subprocess.Popen(cmd, cwd=cwd, stdout=f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                start_new_session=True)
    with _LIVE_LOCK:
        _LIVE.add(proc)
    watch, t0 = LogWatch(log, stall), time.monotonic()
    try:
        while True:
            try:
                code = proc.wait(timeout=poll)
            except subprocess.TimeoutExpired:
                code = None
            if code is not None:
                return None if code == 0 else f"exit code {code}"
            now = time.monotonic()
            if now - t0 > timeout:
                return f"timed out after {timeout:.0f} s"
            reason = watch.check(now)
            if reason:
                return reason
    finally:
        kill_group(proc)       # also catches anything a finished Manim left behind
        with _LIVE_LOCK:
            _LIVE.discard(proc)


def failed(n, reason, log):
    print(f"part {n}: FAILED ({reason}; see {log})\n" + "\n".join(f"    {r}" for r in traceback_tail(log)), flush=True)
    return n, None


def render(n, final=False, timeout=None, path=None, media=MEDIA):
    """Render Part n (its scene file, or `path`).  Returns (n, mp4) on success and (n, None) on failure."""
    path = path or part_files().get(n)
    if path is None:
        print(f"part {n}: no scene file tools/manim_scenes/part{n:02d}_*.py")
        return n, None
    path, media = pathlib.Path(path), pathlib.Path(media)
    timeout = timeout or (FINAL_TIMEOUT if final else PREVIEW_TIMEOUT)
    q = ["-qh", "--frame_rate", "30"] if final else ["-ql"]
    log = media / "logs" / f"part{n:02d}{'_final' if final else ''}.log"
    t0 = time.time()
    reason = run_manim([sys.executable, "-m", "manim", *q, "--media_dir", str(media), str(path), scene_name(path)],
                       log, timeout)
    if reason:
        return failed(n, reason, log)
    mp4 = final_path(path, media) if final else preview_path(path, media)
    if final:
        try:
            mp4 = package(n, mp4)
        except (subprocess.SubprocessError, OSError) as e:
            print(f"part {n}: FAILED (packaging: {e}; see {log})", flush=True)
            return n, None
    print(f"part {n}: {mp4} ({time.time() - t0:.0f} s)", flush=True)
    return n, mp4


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Render Parts: 480p15 previews, or --final 1080p30 into videos/.")
    p.add_argument("parts", nargs="+", help="Part numbers, or 'all' (every Part from 1 on; the smoke scene 0 only "
                                            "renders when named)")
    p.add_argument("--final", action="store_true")
    p.add_argument("--jobs", type=int, default=8)
    p.add_argument("--timeout", type=float, default=None,
                   help=f"seconds per Part before it is killed (default {PREVIEW_TIMEOUT} for a preview, "
                        f"{FINAL_TIMEOUT} with --final)")
    a = p.parse_args()
    nums = [n for n in sorted(part_files()) if n > 0] if a.parts == ["all"] else [int(c) for c in a.parts]
    with ThreadPoolExecutor(a.jobs) as ex:
        try:
            results = list(ex.map(lambda n: render(n, a.final, a.timeout), nums))
        except KeyboardInterrupt:
            with _LIVE_LOCK:
                live = list(_LIVE)
            for proc in live:                         # the workers then see their Manim exit and return
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            raise
    failed_parts = [n for n, m in results if m is None]
    if failed_parts:
        sys.exit(f"failed: {failed_parts}")
