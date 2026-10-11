"""Contact sheets for visual review: preview.py 2 [4 ...] | preview.py path/to/video.mp4 [--frames 32]

Writes media/previews/partNN.png (or <video>.png): `--frames` frames spread over the 480p preview, 4 per row, each
stamped with its time, so overlaps, clipping, leftover objects and empty stretches are visible in one image.
`--start` / `--end` (seconds) restrict the sheet to a window, for a closer look.
"""
import argparse
import pathlib
import subprocess

import numpy as np

from render import MEDIA, part_files, preview_path

FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"


def probe(path):
    """(frame count, frames per second) of the first video stream."""
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_packets", "-show_entries",
                          "stream=nb_read_packets,r_frame_rate", "-of", "csv=p=0", str(path)],
                         capture_output=True, text=True, check=True, timeout=120).stdout.strip().split(",")
    num, den = out[0].split("/")
    return int(out[1]), float(num) / float(den)


def frame_indices(n_frames, fps, frames, start=None, end=None):
    """`frames` frame numbers spread evenly from just after `start` (by half a step, at most 1 s, so the first
    tile is past the opening fade) to the last frame at or before `end` (the last frame of the video by default)."""
    last = n_frames - 1 if end is None else min(n_frames - 1, int(end * fps))
    first = 0 if start is None else min(last, int(round(start * fps)))
    lead = min((last - first) / frames / 2, fps)
    idx = np.linspace(first + lead, last, frames).round().astype(int)
    return sorted(set(idx.tolist()))


def sheet(video, out, frames=32, width=480, start=None, end=None):
    n_frames, fps = probe(video)
    idx = frame_indices(n_frames, fps, frames, start, end)
    rows = (len(idx) + 3) // 4
    select = "+".join(f"eq(n\\,{i})" for i in idx)
    vf = (f"select='{select}',scale={width}:-1,"
          f"drawtext=fontfile={FONT}:text='%{{pts\\:hms}}':x=w-tw-6:y=h-th-6:fontsize=16:"
          f"fontcolor=yellow:box=1:boxcolor=black@0.6,"
          f"tile=4x{rows}:padding=4:color=white")
    out.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(video), "-vf", vf, "-fps_mode", "vfr",
                    "-frames:v", "1", str(out)], check=True, stdin=subprocess.DEVNULL, timeout=600)
    print(f"wrote {out} ({len(idx)} frames, {idx[0] / fps:.2f} s to {idx[-1] / fps:.2f} s)")
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Contact sheet of a Part's 480p preview (or of any video).")
    p.add_argument("targets", nargs="+", help="Part numbers or video paths")
    p.add_argument("--frames", type=int, default=32)
    p.add_argument("--start", type=float)
    p.add_argument("--end", type=float)
    a = p.parse_args()
    for t in a.targets:
        if t.isdigit():
            video = preview_path(part_files()[int(t)])
            out = MEDIA / "previews" / f"part{int(t):02d}.png"
        else:
            video = pathlib.Path(t)
            out = video.with_suffix(".png")
        if a.start is not None or a.end is not None:
            out = out.with_name(out.stem + f"_{a.start or 0:.0f}-{a.end or 0:.0f}.png")
        sheet(video, out, a.frames, start=a.start, end=a.end)
