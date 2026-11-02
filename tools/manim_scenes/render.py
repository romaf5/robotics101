"""Render Parts.  render.py [--final] [--jobs N] [--timeout SECONDS] 2 4 | all

Preview: 480p15 (fast), in media/videos/partNN_*/480p15/PartNN.mp4.
Final: 1080p30, written to videos/partNN.mp4 (video + AAC audio + a soft English subtitle track, faststart) with
videos/partNN.srt and videos/partNN.vtt beside it; a file over 15 MB has its video re-encoded with x264 CRF 24.
Parts render in parallel processes; each scene keeps its own voiceover cache (media/voiceovers/partNN), so they
never share manim-voiceover's cache file.  Manim's output goes to media/logs/partNN[_final].log.

A render never hangs.  Manim runs in its own process group, with a time limit per Part (`--timeout`, default
1800 s for a preview and 3600 s for a final), and the log is watched while it runs: a Python traceback at the end
of the log followed by 30 s without any further output counts as a failure at once.  On a failure or a timeout
the whole process group (Manim, ffmpeg, anything a scene started) is killed and `part N: FAILED (<reason>; see
<log>)` is printed with the last lines of the traceback; the other Parts of the batch carry on, and the script
exits non-zero at the end.

Nothing outlives render.py: Ctrl-C, SIGTERM and SIGHUP kill every running Manim group before it exits (status
128 + the signal's number for SIGTERM and SIGHUP; a second SIGTERM or SIGHUP while it shuts down exits at once,
quietly, with the same status), and on Linux each Manim also gets SIGKILL from the kernel if
render.py itself is SIGKILLed.  A Part that is already rendering at the same quality (in this batch or another
render.py) is refused: media/logs/partNN[_final].lock holds the renderer's PID and an flock that dies with it.
"""
import argparse
import fcntl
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
TAIL_BYTES = 32_000   # a traceback counts only this close to the end of the log: Manim's rich tracebacks measured
                      # 3-16 KB from header to end, and a healthy render writes ~2 KB of progress per animation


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
    """Follows a growing log file.  `check(now)` returns a reason once the log ends in a traceback (its header lies
    within the last `tail` bytes) and has not grown for `stall` seconds: a process that should have exited but did
    not.  Otherwise None: a traceback Manim logged and then carried on from is followed by progress output that
    pushes it out of the tail, and silence without a traceback is left to the timeout (long quiet stretches are
    normal)."""

    MARKER = TRACEBACK.encode()

    def __init__(self, path, stall=STALL, tail=TAIL_BYTES):
        self.path, self.stall, self.tail = pathlib.Path(path), stall, tail
        self.offset, self.carry, self.marker_at, self.changed = 0, b"", None, None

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
                    chunk = self.carry + f.read(size - self.offset)
                i = chunk.rfind(self.MARKER)
                if i >= 0:                                 # byte offset of the last traceback's header in the log
                    self.marker_at = self.offset - len(self.carry) + i
                self.carry = chunk[-len(self.MARKER):]     # a marker split across two reads is still found
            self.offset = size
        at_end = self.marker_at is not None and self.offset - self.marker_at <= self.tail
        if at_end and now - self.changed >= self.stall:
            return f"traceback, then no output for {self.stall:.0f} s"
        return None


def traceback_tail(log, lines=8):
    """The last `lines` non-blank lines of the last traceback in `log` (of the whole log if there is none)."""
    text = pathlib.Path(log).read_text(errors="replace")
    i = text.rfind(TRACEBACK)
    rows = [r.rstrip() for r in (text[i:] if i >= 0 else text).splitlines()]
    return [r for r in rows if r.strip()][-lines:]


_LIVE = set()                    # running Manim processes, killed when render.py is interrupted or terminated
_LIVE_LOCK = threading.Lock()

# Linux only: the job asks the kernel for SIGKILL when render.py dies (PR_SET_PDEATHSIG), so even a SIGKILLed
# render.py (no handler runs) takes its Manim processes down; the setting survives exec.  It is set in a tiny
# launcher that then execs the job, not in Popen's preexec_fn, which is unsafe with the worker threads.  The kernel
# kills only the job's own process; a short-lived child it started (an ffmpeg encode) finishes on its own.  macOS
# has no such call: there Ctrl-C, SIGTERM and SIGHUP still kill every job (run_all), but a SIGKILLed render.py
# leaves its running Manim processes behind.
_PDEATHSIG = sys.platform.startswith("linux")
_LAUNCHER = ("import ctypes, os, signal, sys; "
             "ctypes.CDLL(None).prctl(1, signal.SIGKILL); "           # 1 = PR_SET_PDEATHSIG
             "os._exit(1) if os.getppid() != int(sys.argv[1]) else os.execvp(sys.argv[2], sys.argv[2:])")


def _launch(cmd):
    """The command line that runs `cmd`, behind the parent-death launcher where the platform has one."""
    return [sys.executable, "-c", _LAUNCHER, str(os.getpid()), *map(str, cmd)] if _PDEATHSIG else list(cmd)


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
        proc = subprocess.Popen(_launch(cmd), cwd=cwd, stdout=f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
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


class LockBusy(Exception):
    """Another live process holds the lock; `pid` is the PID written in it (0 if unreadable)."""

    def __init__(self, pid):
        super().__init__(f"locked by PID {pid}")
        self.pid = pid


def acquire_lock(path):
    """Take the lock file `path` for this process and write our PID in it; returns its open descriptor.  Raises
    LockBusy if another open lock holds it, in this process or another.  The lock is an flock, which the kernel
    drops when its holder dies, so a file left by a dead render.py is stale and simply taken over."""
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    while True:
        fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o644)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            for _ in range(20):        # the holder writes its PID just after taking the lock: give it a moment
                data = os.pread(fd, 32, 0)
                if data:
                    break
                time.sleep(0.05)
            try:
                pid = int(data.decode())
            except ValueError:
                pid = 0
            os.close(fd)
            raise LockBusy(pid) from None
        try:
            same = os.stat(path).st_ino == os.fstat(fd).st_ino
        except FileNotFoundError:
            same = False
        if same:
            break
        os.close(fd)               # the holder released and removed the file between our open and our flock: retry
    os.ftruncate(fd, 0)
    os.write(fd, str(os.getpid()).encode())
    return fd


def release_lock(path, fd):
    """Remove the lock file (if it is still ours) and drop the lock."""
    try:
        if os.stat(path).st_ino == os.fstat(fd).st_ino:
            os.unlink(path)
    except FileNotFoundError:
        pass
    os.close(fd)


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
    lock = log.with_suffix(".lock")
    try:
        fd = acquire_lock(lock)
    except LockBusy as busy:
        print(f"part {n}: FAILED (another {'final' if final else 'preview'} render of part {n} is running, "
              f"PID {busy.pid}; see {lock})", flush=True)
        return n, None
    try:
        t0 = time.time()
        reason = run_manim([sys.executable, "-m", "manim", *q, "--media_dir", str(media), str(path),
                            scene_name(path)], log, timeout)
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
    finally:
        release_lock(lock, fd)


class Stopped(Exception):
    """render.py received SIGTERM or SIGHUP."""

    def __init__(self, signum):
        super().__init__(signal.Signals(signum).name)
        self.signum = signum


_STOPPING = []                   # the status (128 + the number) of every SIGTERM and SIGHUP, in the order handled


def _stop(signum, frame):
    """SIGTERM or SIGHUP: note it, and exit at once if it is the second.  The main thread's wait (_wait_for) raises
    Stopped for the first.  The handler itself raises nothing: CPython can run a second signal's handler nested at
    the very entry of the first one's, before its first line, and an exception from the inner call would abort the
    outer one unrecorded; the two signals would then count as one, and the shutdown would wait for the workers."""
    _STOPPING.append(128 + signum)
    if len(_STOPPING) > 1:
        _stop_again(_STOPPING[0])


def _stop_again(code):
    """SIGTERM or SIGHUP again while the first is being handled (the pool shutting down): kill the jobs once more and
    exit at once, quietly, with the first signal's status.  It runs at any moment, even inside a print or while another
    thread holds _LIVE_LOCK, so it touches no buffered stream, takes no lock and writes nothing: it copies _LIVE (one
    C call, atomic under the GIL), sends SIGKILL to each group, ignores every error, and leaves with os._exit."""
    try:
        for proc in list(_LIVE):
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except Exception:
                pass
    except Exception:
        pass
    os._exit(code)


def kill_all():
    """SIGKILL every running Manim process group."""
    with _LIVE_LOCK:
        live = list(_LIVE)
    for proc in live:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass


def _wait_for(futures, tick=0.2, stop=True):
    """Wait until every future is done, in short steps; with `stop`, raise Stopped as soon as a SIGTERM or SIGHUP has
    been handled.  A signal can be delivered to any thread, and Python runs its handler only in the main thread, which
    is not woken from an untimed wait (Future.result, Thread.join) by a signal that landed elsewhere; a timed wait
    gives the pending handler its turn within `tick` seconds."""
    while True:
        if stop and _STOPPING:
            raise Stopped(_STOPPING[0] - 128)
        if all(f.done() for f in futures):
            return
        time.sleep(tick)


def run_all(nums, job, jobs):
    """job(n) for every n, on `jobs` threads; returns the results.  Ctrl-C, SIGTERM and SIGHUP kill every running
    Manim group first (the workers then see their Manim exit and return); SIGTERM and SIGHUP then exit with status
    128 + the signal number (at once, with no traceback, if a second one arrives during the shutdown).  Call from the
    main thread (signal handlers can only be installed there)."""
    for s in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(s, _stop)
    ex = ThreadPoolExecutor(jobs)
    futures = []
    try:
        try:
            futures = [ex.submit(job, n) for n in nums]
            _wait_for(futures)
            return [f.result() for f in futures]
        except KeyboardInterrupt:
            for f in futures:
                f.cancel()
            kill_all()
            raise
        except Stopped as e:
            for f in futures:
                f.cancel()                 # jobs that have not started do not start
            kill_all()
            print(f"render.py: stopped by {e}; killed the running Manim jobs", file=sys.stderr, flush=True)
            exit_code = 128 + e.signum
            _wait_for(futures, stop=False)     # the running workers return and report first
    finally:
        ex.shutdown(wait=False)
    sys.exit(exit_code)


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
    results = run_all(nums, lambda n: render(n, a.final, a.timeout), a.jobs)
    failed_parts = [n for n, m in results if m is None]
    if failed_parts:
        sys.exit(f"failed: {failed_parts}")
