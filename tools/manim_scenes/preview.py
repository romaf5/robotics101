"""Contact sheets for visual review, always written to media/previews/ (ignored by git):

    preview.py 2 [4 ...]          the 480p preview render       -> media/previews/part02.png
    preview.py --final 2          the committed videos/part02.mp4 -> media/previews/part02_final.png
    preview.py path/to/video.mp4  any video                     -> media/previews/video_file.png

`--frames` frames (default 32) are spread over the video, 4 per row, each stamped with its time, so overlaps,
clipping, leftover objects and empty stretches are visible in one image.  `--start` / `--end` (seconds) restrict
the sheet to a window, for a closer look; the window is appended to the file name (part02_final_60-120.png).
Sheets of the preview are for iterating; the sheets a Part is reviewed on are made with --final.
"""
import argparse
import pathlib
import subprocess

import numpy as np

from render import MEDIA, VIDEOS, part_files, preview_path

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


def target(t, final=False, start=None, end=None):
    """(video, sheet) for one command-line target: a Part number (its preview, or with `final` the committed
    videos/partNN.mp4) or the path of a video.  The sheet is always in media/previews/, never beside the video; a
    video given by path gets "_file" after its stem, so that videos/part02.mp4 named by path cannot overwrite
    Part 2's sheets."""
    if t.isdigit():
        n = int(t)
        video = VIDEOS / f"part{n:02d}.mp4" if final else preview_path(part_files()[n])
        stem = f"part{n:02d}_final" if final else f"part{n:02d}"
    elif final:
        raise SystemExit("--final takes Part numbers (it reads videos/partNN.mp4); give a path without it")
    else:
        video = pathlib.Path(t)
        stem = f"{video.stem}_file"
    if start is not None or end is not None:
        stem += f"_{start or 0:.0f}-{end or 0:.0f}"
    return video, MEDIA / "previews" / f"{stem}.png"


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Contact sheet of a Part's 480p preview, of its committed final video "
                                            "(--final), or of any video; written to media/previews/.")
    p.add_argument("targets", nargs="+", help="Part numbers or video paths")
    p.add_argument("--final", action="store_true", help="read videos/partNN.mp4, not the preview render")
    p.add_argument("--frames", type=int, default=32)
    p.add_argument("--start", type=float)
    p.add_argument("--end", type=float)
    a = p.parse_args()
    for t in a.targets:
        video, out = target(t, a.final, a.start, a.end)
        if not video.exists():
            raise SystemExit(f"{video} does not exist: render it first ({'render.py --final' if a.final else 'render.py'})")
        sheet(video, out, a.frames, start=a.start, end=a.end)
