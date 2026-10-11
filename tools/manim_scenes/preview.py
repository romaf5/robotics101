"""Contact sheets for visual review: preview.py 2 [4 ...] | preview.py path/to/video.mp4 [--frames 32]

Writes media/previews/partNN.png (or <video>.png): `--frames` frames spread over the 480p preview, 4 per row, each
stamped with its time, so overlaps, clipping, leftover objects and empty stretches are visible in one image.
`--start` / `--end` (seconds) restrict the sheet to a window, for a closer look.
"""
import argparse
import pathlib
import subprocess

from render import MEDIA, part_files, preview_path

FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"


def duration(path):
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)],
                         capture_output=True, text=True, check=True).stdout
    return float(out)


def sheet(video, out, frames=32, width=480, start=None, end=None):
    d = duration(video)
    start = 0.0 if start is None else start
    end = d if end is None else min(end, d)
    step = (end - start) / frames
    rows = (frames + 3) // 4
    vf = (f"fps=1/{step:.4f},scale={width}:-1,"
          f"drawtext=fontfile={FONT}:text='%{{pts\\:hms\\:{start + step / 2:.3f}}}':x=w-tw-6:y=h-th-6:fontsize=16:"
          f"fontcolor=yellow:box=1:boxcolor=black@0.6,"
          f"tile=4x{rows}:padding=4:color=white")
    out.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-ss", f"{start + step / 2:.3f}", "-i", str(video),
                    "-t", f"{end - start:.3f}", "-vf", vf, "-frames:v", "1", str(out)], check=True)
    print("wrote", out)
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
