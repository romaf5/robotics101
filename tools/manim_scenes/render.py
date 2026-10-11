"""Render Parts.  render.py [--final] [--jobs N] 2 4 | all

Preview: 480p15 (fast), in media/videos/partNN_*/480p15/PartNN.mp4.
Final: 1080p30, written to videos/partNN.mp4 (video + AAC audio + a soft English subtitle track, faststart) with
videos/partNN.srt and videos/partNN.vtt beside it; a file over 15 MB has its video re-encoded with x264 CRF 24.
Parts render in parallel processes; each scene keeps its own voiceover cache (media/voiceovers/partNN), so they
never share manim-voiceover's cache file.  Manim's output goes to media/logs/partNN[_final].log.
"""
import argparse
import pathlib
import re
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

ROOT = pathlib.Path(__file__).resolve().parent          # tools/manim_scenes
REPO = ROOT.parents[1]
MEDIA, VIDEOS = REPO / "media", REPO / "videos"
MAX_BYTES = 15_000_000


def part_files():
    return {int(p.name[4:6]): p for p in sorted(ROOT.glob("part[0-9][0-9]_*.py"))}


def scene_name(path):
    return f"Part{int(path.name[4:6]):02d}"


def preview_path(path):
    return MEDIA / "videos" / path.stem / "480p15" / f"{scene_name(path)}.mp4"


def final_path(path):
    return MEDIA / "videos" / path.stem / "1080p30" / f"{scene_name(path)}.mp4"


def srt_to_vtt(text):
    """WebVTT from SubRip: a header, and '.' instead of ',' before the milliseconds."""
    text = text.lstrip("﻿").replace("\r\n", "\n")
    return "WEBVTT\n\n" + re.sub(r"(\d{2}:\d{2}:\d{2}),(\d{3})", r"\1.\2", text)


def ffmpeg(*args):
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", *map(str, args)], check=True)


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


def render(n, final=False):
    path = part_files().get(n)
    if path is None:
        print(f"part {n}: no scene file tools/manim_scenes/part{n:02d}_*.py")
        return n, None
    q = ["-qh", "--frame_rate", "30"] if final else ["-ql"]
    log = MEDIA / "logs" / f"part{n:02d}{'_final' if final else ''}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with open(log, "w") as f:
        r = subprocess.run([sys.executable, "-m", "manim", *q, "--media_dir", str(MEDIA), str(path), scene_name(path)],
                           cwd=ROOT, stdout=f, stderr=subprocess.STDOUT)
    if r.returncode != 0:
        print(f"part {n}: FAILED (see {log})")
        return n, None
    mp4 = final_path(path) if final else preview_path(path)
    if final:
        mp4 = package(n, mp4)
    print(f"part {n}: {mp4} ({time.time() - t0:.0f} s)")
    return n, mp4


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Render Parts: 480p15 previews, or --final 1080p30 into videos/.")
    p.add_argument("parts", nargs="+", help="Part numbers, or 'all' (every Part from 1 on; the smoke scene 0 only "
                                            "renders when named)")
    p.add_argument("--final", action="store_true")
    p.add_argument("--jobs", type=int, default=8)
    a = p.parse_args()
    nums = [n for n in sorted(part_files()) if n > 0] if a.parts == ["all"] else [int(c) for c in a.parts]
    with ThreadPoolExecutor(a.jobs) as ex:
        results = list(ex.map(lambda n: render(n, a.final), nums))
    failed = [n for n, m in results if m is None]
    if failed:
        sys.exit(f"failed: {failed}")
