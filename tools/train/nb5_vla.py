"""Train and measure the small vision-language-action model of Part 19, and write its checkpoint.

    python tools/train/nb5_vla.py --head flow|tokens [--demos N] [--threads T] [--run-dir DIR] [--snapshot-every N]
                                  [--data-dir DIR] [--labels expert|executed] [--shift N] [--device D] [--seed S]
                                  [--eval-seed K] [--out PATH] [--force] [--workers W] [--fast] [--no-deterministic]
    python tools/train/nb5_vla.py --resume DIR [--eval-seed K] [--out PATH] [--force] [--workers W]   # go on, at the
                                  # run's own thread count (another needs --threads T --allow-thread-change)
    python tools/train/nb5_vla.py --evaluate DIR/model.pt [--eval-seed K] [--out PATH] [--force]   # no training
    python tools/train/nb5_vla.py --baseline [target-state|full-state] [--eval-seed K]   # state-based references

Demonstrations of the four training tasks come from the scripted expert, with noise on its moves through free space
so that they cover more states. Their images are rendered by replaying them (in worker processes) and are kept in
memory, and in a cache file in --data-dir (default scratch/) between runs. The same replay records the expert's clean
action for every step: by default the model learns those (--labels expert), not the noisy actions that were executed
(--labels executed).

A run trains in its run directory (--run-dir, default scratch/runs/<head>-<date>-<time>/; scratch/ is git-ignored),
which holds the run's settings (run.json), everything it prints (train.log), a snapshot every --snapshot-every steps
(2,000; the latest two are kept, written under a temporary name and then renamed) and at the end the model, model.pt,
saved with its training metrics whatever the evaluation says. SIGTERM or Ctrl-C stops training after the step it is
in, with a snapshot. --resume DIR goes on from the latest readable snapshot (the one before it if the latest cannot be
read) with the run's own settings (those it was started with, in run.json) and its own number of CPU threads (the
count torch used, also in run.json). On the CPU at that
thread count the result is bit-identical to a run that never stopped; with another thread count the last bits of the
sums differ, so --resume refuses another --threads unless --allow-thread-change is given, and the metrics then record
exact_resume: false. Only one process at a time may use a run directory (it holds a lock on DIR/run.lock). A run
started by an older version of this script takes no lock: resume it only after its process has exited (--resume
refuses while another process has the run's train.log open, or a live process has a temporary file there). A run
that is finished is not resumed (--resume says so and changes nothing; --evaluate DIR/model.pt evaluates it). After
training the model is evaluated exactly as --evaluate DIR/model.pt does: success per task on the four training tasks
and the two held-out ones on fresh layouts, how the read-out's attention on the image falls on the cubes, and the
inference time per chunk. The evaluation never uses more CPU threads in total than the thread count.

Evaluation seeds: --eval-seed 0, the default in every mode, gives the final evaluation seeds; --eval-seed 1 (or any
other) development seeds. Development work passes --eval-seed 1, and every printed result and every stored metric
names the kind. The baseline numbers of the task report (600 demonstrations, clean labels, development seeds) come
from `python tools/train/nb5_vla.py --baseline --eval-seed 1`.

Writing rule: this script never writes into checkpoints/. The shipped checkpoints/tinyvla_<head>.pt are built by the
registry, `python tools/train/nb5.py tinyvla_<head>`, which trains and evaluates through this script's functions
(train_run, evaluate) on the final seeds and writes the file when the head reaches its bar (head_bar): for the flow
head a mean success on the training tasks of THRESHOLD; the token head's bar is "reported, not required", so it is
written whatever its success (ruling P5-R12: the plan's threshold asks that at least one head reach THRESHOLD, and the
token head ships as Part 19's comparison of actions as words with actions as a flow, its numbers stored and printed
whatever they are). Here, --out PATH (never inside checkpoints/) receives the model when it reaches its head's bar on
any seeds, or below it with --force, which needs --out. The written metrics record the seed kind and whether the
write was forced. Otherwise nothing is written: the result is only reported (a run on the final seeds without --out
says so before it trains).

The baselines are small MLPs trained on the same demonstrations and labels, on simulator state instead of images.
What each one sees is in BASELINES and is printed with its results: the target-state baseline is handed the
instruction already grounded by the simulator, the full-state baseline has to ground it as the image model does.
"""
import argparse
import contextlib
import json
import multiprocessing
import os
import re
import signal
import sys
import time

import numpy as np
import torch
import torch.nn as nn

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

from r101.core import pick_device, seed_everything  # noqa: E402
from r101.envs.tabletop import (CUBE_COLOURS, PROPRIO, TASKS, ZONE_COLOURS, PickPlace, cube_pose,  # noqa: E402
                                instruction, zone_position)
from r101.expert import collect_pick_demos  # noqa: E402
from r101.learn.vla import EVAL_SEED_BASE, TinyVLA, attention_on_cubes, evaluate_vla, load_vla  # noqa: E402
from r101.learn.vla import render_episodes, save_vla, tokenize, vla_train  # noqa: E402

HELD_OUT = [("red", "purple"), ("blue", "yellow")]
TRAIN_TASKS = [task for task in TASKS if task not in HELD_OUT]
THRESHOLD = 0.6  # mean success on the training tasks, on the final evaluation seeds: the flow head's bar (head_bar)
CHECKPOINTS = os.path.join(ROOT, "checkpoints")  # never written here: tools/train/nb5.py is its only writer
SNAPSHOT_EVERY = 2000
ATTENTION_MEASURES = ("shares of the read-out token's last-layer attention on the image (mean over heads, renormalised "
                      "over the image patches), not of all its attention")
LR = 1e-3  # 3e-4 was too slow to find the cubes within the budget (see the task report)
STEPS = {"flow": 24000, "tokens": 24000}
MODEL = dict(image_size=96, patch=8, d_model=192, n_layers=4, n_heads=4, horizon=8)
NOISE = 0.3  # the expert's noise level for the demonstrations
DATA_VERSION = 2  # part of the cache's name; bump it whenever the data pipeline changes (2: clean labels, layouts)
BASELINES = {
    "target-state": "sees PickPlace's state, which is relative to the task: the hand position and gripper opening, "
                    "the instructed cube's position, the instructed zone's centre and the other two cubes' positions, "
                    "plus one-hots of the instructed colours. The simulator has already worked out which cube and "
                    "which zone the instruction means, so this policy never has to ground a colour word.",
    "full-state": "sees the hand position and gripper opening, all three cubes' positions in a fixed colour order "
                  "(red, green, blue), both zones' centres in a fixed colour order (yellow, purple) and one-hots of "
                  "the instructed cube and zone colours. Like the image model it must work out which cube and zone "
                  "the words mean, but it is given their exact positions instead of having to find them in pixels.",
}


# ---- data ----

def shard_sizes(n_demos):
    """Demonstrations per shard: whole cycles through the training tasks, split by the number of demonstrations only.

    Each shard is collected from its own seed, so the data do not depend on how many processes run: 16 shards, or
    one per 100 demonstrations when that is more (the splits of the earlier 600- and 2,400-demonstration builds).
    """
    cycles = int(np.ceil(n_demos / len(TRAIN_TASKS)))
    shards = min(cycles, max(16, cycles // 25))
    return [len(TRAIN_TASKS) * (cycles // shards + (s < cycles % shards)) for s in range(shards)]


def cache_name(n_demos, seed, image_size, noise, tasks):
    """File name of a rendered dataset: everything its contents depend on, and the pipeline's version."""
    pairs = "-".join(cube[0] + zone[0] for cube, zone in tasks)  # red -> yellow is "ry"
    return (f"nb5_vla_data_v{DATA_VERSION}_n{n_demos}_s{seed}_i{image_size}_noise{noise:g}_{pairs}"
            f"_labels-executed+expert.npz")  # the file holds both kinds of labels


def assemble(demos, rendered):
    """render_episodes' dict for all of demos' episodes, with the stored states, and the seeds and layouts."""
    assert len(rendered["proprio"]) == len(demos["state"]), "render every episode, in order"
    return {**rendered, "state": demos["state"], "seed": demos["seed"], "layout": demos["layout"]}


def _collect_and_render(job):
    """Worker: one shard's demonstrations with images and clean labels (assemble's dict)."""
    n, seed, image_size, noise = job
    demos = collect_pick_demos(n, seed=seed, noise=noise, tasks=TRAIN_TASKS)
    rendered = render_episodes(demos, range(n), image_size=image_size, noise=noise)
    assert np.abs(rendered["proprio"] - demos["state"][:, PROPRIO]).max() < 1e-5, "the replay drifted"
    return assemble(demos, rendered)


def build_dataset(n_demos, seed, image_size=96, workers=16, cache_dir=None, noise=NOISE):
    """n_demos demonstrations of the training tasks with rendered images, as one dict; deterministic for a seed.

    A render that was killed leaves its temporary cache file behind (gigabytes): those of processes that no longer
    exist are removed whenever the cache folder is used.
    """
    cache = cache_dir and os.path.join(cache_dir, cache_name(n_demos, seed, image_size, noise, TRAIN_TASKS))
    if cache and os.path.isdir(cache_dir):
        remove_stale_temporaries(cache_dir, CACHE_TEMPORARY)
    if cache and os.path.exists(cache):
        print(f"data: {cache}")
        with np.load(cache) as f:
            return {key: f[key] for key in f.files}
    start = time.time()
    sizes = shard_sizes(n_demos)
    jobs = [(n, 1000 * seed + s, image_size, noise) for s, n in enumerate(sizes)]
    workers = min(workers, len(jobs))
    with multiprocessing.get_context("spawn").Pool(workers) as pool:
        parts = pool.map(_collect_and_render, jobs)
    offset, data = 0, {key: [] for key in parts[0]}
    for part, n in zip(parts, sizes):
        part["episode"] = part["episode"] + offset
        offset += n
        for key in data:
            data[key].append(part[key])
    data = {key: np.concatenate(value) for key, value in data.items()}
    print(f"data: {offset} demonstrations, {len(data['image'])} frames, collected and rendered in "
          f"{time.time() - start:.0f} s with {workers} processes; images hold {data['image'].nbytes / 2**20:.0f} MB")
    if cache:
        os.makedirs(cache_dir, exist_ok=True)

        def save(path):
            with open(path, "wb") as f:  # a file object: np.savez would append ".npz" to a temporary name
                np.savez(f, **data)
        write_atomic(save, cache)
    return data


def describe_labels(data):
    """One line on how the clean labels differ from the executed actions."""
    differ = np.abs(data["expert"] - data["action"]).max(axis=1) > 0
    calm = ~data["perturbed"]
    return (f"labels: the collector added noise on {data['perturbed'].mean():.1%} of steps; clean and executed "
            f"actions differ on {differ.mean():.1%}; largest difference where no noise was added "
            f"{np.abs(data['expert'][calm] - data['action'][calm]).max():.1e}")


# ---- measurements ----

def set_determinism(on):
    """Ask PyTorch for deterministic algorithms; cuBLAS needs CUBLAS_WORKSPACE_CONFIG before its first use."""
    if on:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(on)
    torch.backends.cudnn.benchmark = False


def _evaluate_one_task(job):
    """Worker: one task's evaluation episodes, with the model rebuilt in this process."""
    set_determinism(job["deterministic"])
    torch.set_num_threads(job["threads"])
    model = TinyVLA(**job["config"])
    model.load_state_dict(job["state"])
    return evaluate_vla(model, job["episodes"], [job["task"]], seed=job["seed"], device=job["device"],
                        record=job["record"], max_steps=job["max_steps"])


def evaluate_parallel(model, episodes, tasks, seed, device, record=False, deterministic=True, workers=6,
                      max_steps=None):
    """evaluate_vla task by task in at most `workers` processes (workers=1: here, in this process).

    The episodes and seeds are those of a single evaluate_vla call. The processes share this one's thread count
    (torch.get_num_threads(), which --threads sets): never more processes than threads, each with an equal part, so
    that no more threads run in total; one printed line says so when that leaves fewer processes than `workers`.
    The result also holds "workers" and "threads_per_worker", the numbers used.
    """
    budget, asked = torch.get_num_threads(), workers
    wanted = min(workers, len(tasks))
    workers = max(1, min(wanted, budget))
    threads = budget // workers
    if workers < wanted:
        print(f"evaluation: {workers} process{'es' * (workers > 1)} of {threads} thread{'s' * (threads > 1)}, not "
              f"the {wanted} of --workers {asked}: {budget} CPU thread{'s' * (budget > 1)} in all (--threads) allow "
              f"no more", flush=True)
    if workers <= 1:
        parts = [evaluate_vla(model, episodes, [task], seed=seed, device=device, record=record, max_steps=max_steps)
                 for task in tasks]
    else:
        state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
        jobs = [dict(config=model.config, state=state, device=str(device), task=task, episodes=episodes, seed=seed,
                     record=record, deterministic=deterministic, threads=threads, max_steps=max_steps)
                for task in tasks]
        with multiprocessing.get_context("spawn").Pool(workers) as pool:
            parts = pool.map(_evaluate_one_task, jobs)
    result = {"per_task": {}, "episodes": [], "workers": workers, "threads_per_worker": threads}
    for part in parts:
        result["per_task"].update(part["per_task"])
        result["episodes"] += part["episodes"]
        if record:
            result.setdefault("frames", []).extend(part["frames"])
    result["success"] = float(np.mean(list(result["per_task"].values())))
    return result


def inference_time(model, device, repeats=20, threads=1):
    """Seconds for one action chunk from one image (median of repeats, after a warm-up), with `threads` CPU threads.

    Returns {"seconds", "threads", "load"}: the thread count is set for the measurement and restored afterwards,
    and "load" is the machine's load average (1, 5, 15 minutes) when it ran, since a busy machine is slower.
    """
    before = torch.get_num_threads()
    torch.set_num_threads(threads)
    try:
        model = model.to(device)
        image = torch.rand(1, 3, model.image_size, model.image_size, device=device)
        text = torch.from_numpy(tokenize(instruction(TASKS[0]), model.config["max_text"]))[None].to(device)
        proprio = torch.zeros(1, 4, device=device)
        times = []
        for i in range(repeats + 2):
            start = time.perf_counter()
            model.act(image, text, proprio).cpu()
            times.append(time.perf_counter() - start)
    finally:
        torch.set_num_threads(before)
    return {"seconds": float(np.median(times[2:])), "threads": threads, "load": list(os.getloadavg())}


def seed_kind(eval_seed):
    """"final" for the final evaluation seeds (eval seed 0), "development" for every other eval seed."""
    return "final" if eval_seed == 0 else "development"


def seed_words(eval_seed):
    return "final evaluation seeds" if seed_kind(eval_seed) == "final" else "development seeds"


def inside_checkpoints(path):
    """True if path is checkpoints/ or anything in it (after resolving "..", links and the working directory)."""
    path, folder = os.path.realpath(path), os.path.realpath(CHECKPOINTS)
    return path == folder or path.startswith(folder + os.sep)


def head_bar(head):
    """The mean success on the training tasks a head must reach to be written: THRESHOLD for the flow head; None for
    the token head, whose bar is "reported, not required" (P5-R12): it is written whatever its success."""
    return {"flow": THRESHOLD, "tokens": None}[head]


def describe_bar(head):
    bar = head_bar(head)
    return "reported, not required" if bar is None else f"{bar}"


def at_bar(head, success):
    """Whether a mean success on the training tasks reaches the head's bar (head_bar); a head without a bar always
    does."""
    bar = head_bar(head)
    return bar is None or success >= bar


def destination(head, success, force, out):
    """(where to write the model or None, whether the write is forced): the head's success bar alone decides.

    With --out the model goes there at the head's bar (head_bar) on any seeds, or below it with --force. Without
    --out nothing is written, and never anything into checkpoints/: the registry tools/train/nb5.py writes the
    shipped files. A head without a bar (the token head) is at its bar whatever its success.
    """
    if force and not out:
        raise ValueError("--force needs --out: a model below the bar never goes into checkpoints/")
    if out and inside_checkpoints(out):
        raise ValueError(f"--out may not point into {CHECKPOINTS}: tools/train/nb5.py is its only writer")
    reached = at_bar(head, success)
    if out:
        return (out, not reached) if reached or force else (None, False)
    return None, False


def registry_command(head):
    """The command that builds the shipped checkpoints/tinyvla_<head>.pt."""
    return f"python tools/train/nb5.py tinyvla_{head}"


def describe_success(per_task, episodes, eval_seed):
    """Two printed lines of success rates, each naming the kind of evaluation seed they come from."""
    kind = f"{seed_words(eval_seed)}, eval seed {eval_seed}"
    return [f"success on the {seed_words(eval_seed)} (eval seed {eval_seed}, {episodes} episodes per task, "
            f"* = held out): {show(per_task)}",
            f"  training tasks {np.mean([per_task[t] for t in TRAIN_TASKS]):.3f}   "
            f"held-out {np.mean([per_task[t] for t in HELD_OUT]):.3f}   ({kind})"]


def describe_attention(attention, eval_seed):
    """Printed lines of attention_on_cubes' result: shares of the read-out's attention on the image."""
    lines = [f"attention of the read-out (last layer) over {attention['scenes']} scenes of the {seed_words(eval_seed)} "
             f"(eval seed {eval_seed}): of its attention on the image, a share of {attention['named']:.3f} falls on "
             f"the named cube's patches and {attention['other']:.3f} on each other cube's; an even spread over the "
             f"image would give a cube {attention['uniform']:.3f}"]
    for task, row in zip(attention["tasks"], attention["share"]):
        lines.append(f"  {instruction(task)}: " + "  ".join(f"{c} {s:.3f}" for c, s in zip(CUBE_COLOURS, row)))
    return lines


# ---- long runs: snapshots, interruptions, resuming ----

CACHE_TEMPORARY = r"nb5_vla_data_v\d+_.+\.npz\.tmp-(\d+)"  # write_atomic's temporary name of a cache file
RUN_TEMPORARY = r".+\.tmp-(\d+)"  # ... of a snapshot, model.pt or run.json in a run directory


def process_exists(pid):
    """Whether a process with this PID runs on this machine (no signal is sent to it)."""
    if os.path.isdir("/proc/self"):  # Linux, WSL
        return os.path.exists(f"/proc/{pid}")
    try:
        os.kill(pid, 0)  # signal 0: only asks whether the process exists (macOS)
    except ProcessLookupError:
        return False
    except PermissionError:  # it exists, and belongs to someone else
        return True
    return True


def remove_stale_temporaries(folder, pattern):
    """Remove the files of folder named like write_atomic's temporary files (pattern, whose group is the writer's
    PID) whose writer no longer exists, printing one line for each; a file whose writer still runs is left alone."""
    for name in sorted(os.listdir(folder)):
        match = re.fullmatch(pattern, name)
        if match and not process_exists(int(match.group(1))):
            path = os.path.join(folder, name)
            try:
                size = os.path.getsize(path)
                os.remove(path)
            except FileNotFoundError:  # gone meanwhile
                continue
            print(f"removed {path} ({size / 2**20:.1f} MB): a temporary file left by process {match.group(1)}, "
                  f"which no longer exists", flush=True)


def write_atomic(save, path):
    """save(temporary path), then rename it to path: a reader, or a crash, never sees half a file."""
    temporary = f"{path}.tmp-{os.getpid()}"
    try:
        save(temporary)
        with open(temporary, "rb") as f:
            os.fsync(f.fileno())  # on the disk before the rename, so that a restart finds a whole file
        os.replace(temporary, path)
    except BaseException:
        if os.path.exists(temporary):
            os.remove(temporary)
        raise
    folder = os.open(os.path.dirname(os.path.abspath(path)), os.O_RDONLY)
    try:
        os.fsync(folder)  # and the rename itself
    finally:
        os.close(folder)


def snapshots(run_dir):
    """The run's snapshot files, oldest first (leftover temporary files are not snapshots)."""
    if not os.path.isdir(run_dir):
        return []
    found = [(int(m.group(1)), name) for name in os.listdir(run_dir)
             if (m := re.fullmatch(r"snapshot-(\d+)\.pt", name))]
    return [os.path.join(run_dir, name) for _, name in sorted(found)]


def latest_snapshot(run_dir):
    """The run's latest snapshot file, or None."""
    found = snapshots(run_dir)
    return found[-1] if found else None


def write_snapshot(run_dir, state, keep=2):
    """Write a snapshot (vla_train's state()) as run_dir/snapshot-<step>.pt, atomically; keep the latest `keep`."""
    path = os.path.join(run_dir, f"snapshot-{state['step']:07d}.pt")
    write_atomic(lambda p: torch.save(state, p), path)
    for old in snapshots(run_dir)[:-keep]:
        os.remove(old)
    return path


SNAPSHOT_KEYS = ("step", "settings", "model", "optimiser", "schedule", "generator", "torch_rng", "device",
                 "device_rng", "log")  # what vla_train needs to go on; snapshots of this script add the thread counts


def read_snapshot(path):
    """The snapshot in path, checked for everything a resume needs; ValueError naming the file if it cannot be."""
    try:
        snapshot = torch.load(path, map_location="cpu", weights_only=True)
    except Exception as error:  # truncated, empty, not a torch file, unreadable
        reason = (str(error).splitlines() or [""])[0]
        if len(reason) > 120:  # cut at a word, not in the middle of one
            reason = (reason[:121].rsplit(" ", 1)[0] if " " in reason[:121] else reason[:120]) + "..."
        raise ValueError(f"{path} cannot be read ({type(error).__name__}{': ' * bool(reason)}{reason})")
    missing = [key for key in SNAPSHOT_KEYS if not isinstance(snapshot, dict) or key not in snapshot]
    if missing:
        raise ValueError(f"{path} is not a whole snapshot: it lacks {', '.join(missing)}")
    if not isinstance(snapshot["log"], dict) or len(snapshot["log"].get("loss", ())) != snapshot["step"]:
        raise ValueError(f"{path} is not a whole snapshot: its log does not reach step {snapshot['step']}")
    return snapshot


def choose_snapshot(run_dir):
    """(snapshot, path) of the latest readable snapshot of run_dir, or (None, None) when there is none at all.

    An unreadable one is named, set aside as <name>.unreadable (kept for a look; never taken again, and out of the way
    of the two kept snapshots) and the one before it is taken. If none can be read, ValueError: nothing is set aside,
    so that a later attempt does not quietly start again from step 0.
    """
    found, problems = snapshots(run_dir), []
    for path in reversed(found):
        try:
            snapshot = read_snapshot(path)
        except ValueError as error:
            problems.append((path, error))
            continue
        for bad, error in problems:
            os.replace(bad, bad + ".unreadable")
            print(f"{error}; set aside as {os.path.basename(bad)}.unreadable, going on from the one before it, "
                  f"{os.path.basename(path)}", flush=True)
        return snapshot, path
    if problems:
        raise ValueError(f"none of the snapshots in {run_dir} can be read, so the run cannot go on from them: "
                         + "; ".join(str(error) for _, error in problems))
    return None, None


LOCK = "run.lock"


def lock_run_dir(run_dir):
    """Take the run directory for this process: an exclusive flock on run_dir/run.lock, held until unlock_run_dir or
    the end of the process (also when it is killed). Returns the lock's file descriptor; SystemExit if another
    process holds it (naming it, when its PID can be read)."""
    import fcntl
    os.makedirs(run_dir, exist_ok=True)
    path = os.path.join(run_dir, LOCK)
    fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o644)  # not truncated: it holds the PID of the holder
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:  # someone holds it (any other error, such as no flock on this filesystem, is raised)
        holder = os.read(fd, 32).decode(errors="replace").strip()
        os.close(fd)
        build_parser().error(f"{run_dir} is in use by another process ({f'PID {holder}' if holder else 'PID unknown'}"
                             f", which holds {path}): only one process at a time may use a run directory")
    os.ftruncate(fd, 0)
    os.write(fd, f"{os.getpid()}\n".encode())
    return fd


PROC = "/proc"  # where Linux lists the processes and their open files


def other_writers(run_dir):
    """({pid: what it does}, scanned): processes other than this one that may be writing in run_dir without the lock.

    A run of an older version of this script takes no lock, so two things are looked for: a temporary file
    (*.tmp-<pid>) of a process that is alive, and a process that has the run's train.log open (it is open for the
    whole life of such a run), found by reading the links in PROC/<pid>/fd. `scanned` is False where PROC cannot be
    listed. This only reads: no process is signalled or changed.
    """
    me, found = os.getpid(), {}
    for name in sorted(os.listdir(run_dir)):
        match = re.fullmatch(RUN_TEMPORARY, name)
        if match and int(match.group(1)) != me and process_exists(int(match.group(1))):
            found.setdefault(int(match.group(1)), f"is writing {os.path.join(run_dir, name)}")
    log = os.path.realpath(os.path.join(run_dir, "train.log"))
    try:
        pids = [int(name) for name in os.listdir(PROC) if name.isdigit()]
    except OSError:
        return found, False
    for pid in sorted(pids):
        try:
            targets = [os.readlink(os.path.join(PROC, str(pid), "fd", fd))
                       for fd in os.listdir(os.path.join(PROC, str(pid), "fd"))]
        except OSError:  # it ended meanwhile, or belongs to someone else
            continue
        if pid != me and log in targets:
            found.setdefault(pid, f"has {log} open")
    return found, True


def refuse_if_another_writer(run_dir):
    """SystemExit (naming the PID) if other_writers finds one; one printed line where the log scan cannot be made."""
    found, scanned = other_writers(run_dir)
    if found:
        build_parser().error(
            f"{run_dir} may be in use by a run of an older version of this script, which takes no lock: "
            + "; ".join(f"process {pid} {what}" for pid, what in found.items())
            + ". Wait until that process has exited, then resume (two processes in one run directory spoil its "
              "snapshots)")
    if not scanned:
        print(f"could not check whether an older run still has {os.path.join(run_dir, 'train.log')} open "
              f"({PROC} cannot be read here): make sure that no process is still training in {run_dir}", flush=True)


def finished(run_dir, steps):
    """Whether the run has trained all its steps and saved its model: a snapshot at the final step and a model.pt."""
    last = latest_snapshot(run_dir)
    return bool(last) and int(re.fullmatch(r"snapshot-(\d+)\.pt", os.path.basename(last)).group(1)) >= steps and \
        os.path.exists(os.path.join(run_dir, "model.pt"))


def unlock_run_dir(fd):
    """Let go of a lock_run_dir lock (closing its file releases the flock; the file stays)."""
    os.close(fd)


class StopRequest:
    """While active, SIGTERM and a first Ctrl-C (SIGINT) only take note; training stops after the step it is in.

    A KeyboardInterrupt raised in the middle of a step could leave the model, the optimiser and the schedule out of
    step with each other, and no snapshot taken then could be trusted; at a step's end everything agrees. A second
    Ctrl-C interrupts at once, and the run goes on from its latest periodic snapshot.
    """

    def __init__(self):
        self.signal, self.previous = None, {}

    def __enter__(self):
        for number in (signal.SIGTERM, signal.SIGINT):
            self.previous[number] = signal.signal(number, self.note)
        return self

    def note(self, number, frame):
        if self.signal is not None and number == signal.SIGINT:
            raise KeyboardInterrupt
        self.signal = number  # nothing else here: a handler that printed could collide with a print in progress

    def __exit__(self, *exc):
        for number, handler in self.previous.items():
            signal.signal(number, handler)
        return False


def snapshot_hook(run_dir, every, steps, stop, extra=None):
    """vla_train's checkpoint: a snapshot every `every` steps, at the last step and when a stop was requested.

    extra (a dict) goes into every snapshot beside vla_train's state: this script keeps the thread counts there.
    """
    def hook(step, state):
        if stop.signal is not None or step % every == 0 or step == steps:
            path = write_snapshot(run_dir, {**state(), **(extra or {})})
            print(f"  snapshot at step {step}: {path}", flush=True)
        return stop.signal is not None
    return hook


class Tee:
    """Sends what is printed to the terminal and to the run's log file."""

    def __init__(self, *streams):
        self.streams = streams

    def write(self, text):
        for stream in self.streams:
            stream.write(text)
        return len(text)

    def flush(self):
        for stream in self.streams:
            stream.flush()


# ---- the two state-based baselines ----

def target_state_features(state, task_index):
    """Target-state input (M, 20): PickPlace's 15 task-relative state numbers and one-hots of cube (3) and zone (2).

    State numbers 4:7 are the instructed cube's position and 7:9 the instructed zone's centre, picked out by the
    simulator from the task: the grounding of "red" and "purple" is done before the policy sees anything.
    """
    cube, zone = np.eye(3, dtype=np.float32)[task_index[:, 0]], np.eye(2, dtype=np.float32)[task_index[:, 1]]
    return np.concatenate([state, cube, zone], axis=1).astype(np.float32)


def full_state(env):
    """(17,) float32 read from the simulator: hand position and gripper opening, the red, green and blue cubes'
    positions, and the yellow and purple zones' centres (x, y). The same numbers whatever the task."""
    cubes = [cube_pose(env.model, env.data, colour)[:3, 3] for colour in CUBE_COLOURS]
    zones = [zone_position(env.model, colour)[:2] for colour in ZONE_COLOURS]
    return np.concatenate([env.hand_position(), [env.gripper_opening()], *cubes, *zones]).astype(np.float32)


def full_state_from_demos(state, task_index, layout):
    """full_state's numbers (M, 17) for stored steps, from their states (M, 15), tasks (M, 2) and layouts (M, 5, 3).

    PickPlace's state holds the named cube at 4:7 and the other two cubes, in colour order, at 9:15; the zones do not
    move, so their centres are the layout's.
    """
    cubes = np.empty((len(state), len(CUBE_COLOURS), 3), dtype=np.float32)
    for c in range(len(CUBE_COLOURS)):
        rows = np.flatnonzero(task_index[:, 0] == c)
        others = np.array([o for o in range(len(CUBE_COLOURS)) if o != c])
        cubes[rows, c] = state[rows, 4:7]
        cubes[rows[:, None], others[None]] = state[rows, 9:15].reshape(-1, 2, 3)
    zones = np.asarray(layout)[:, len(CUBE_COLOURS):, :2]
    return np.concatenate([state[:, :4], cubes.reshape(len(state), -1), zones.reshape(len(state), -1)],
                          axis=1).astype(np.float32)


def full_state_features(full, task_index):
    """Full-state input (M, 22): full_state's 17 numbers and one-hots of the instructed cube (3) and zone (2)."""
    cube, zone = np.eye(3, dtype=np.float32)[task_index[:, 0]], np.eye(2, dtype=np.float32)[task_index[:, 1]]
    return np.concatenate([full, cube, zone], axis=1).astype(np.float32)


def baseline_data(data, kind, labels):
    """Inputs and targets (x, y) of a baseline on a dataset; the targets are the labels the image model learns."""
    if kind == "target-state":
        x = target_state_features(data["state"], data["task"])
    elif kind == "full-state":
        x = full_state_features(full_state_from_demos(data["state"], data["task"], data["layout"][data["episode"]]),
                                data["task"])
    else:
        raise ValueError(f"unknown baseline {kind!r}; choose one of {list(BASELINES)}")
    if labels not in ("expert", "executed"):
        raise ValueError(f"unknown labels {labels!r}; choose 'expert' or 'executed'")
    return x, data["expert" if labels == "expert" else "action"]


def run_baseline(data, kind, labels, episodes, eval_seed, seed, device, steps):
    """A single-step MLP on state features, trained by mean-squared error on the demonstrations: (per-task success,
    final loss). See BASELINES for what each kind sees."""
    seed_everything(seed)
    x, y = (torch.from_numpy(a).to(device) for a in baseline_data(data, kind, labels))
    mean, std = x.mean(0), x.std(0) + 1e-6
    net = nn.Sequential(nn.Linear(x.shape[1], 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, 256),
                        nn.ReLU(), nn.Linear(256, 4)).to(device)
    optimiser = torch.optim.Adam(net.parameters(), lr=1e-3)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, steps)
    generator = torch.Generator().manual_seed(seed)
    for _ in range(steps):
        i = torch.randint(len(x), (256,), generator=generator).to(device)
        loss = ((net((x[i] - mean) / std) - y[i]) ** 2).mean()
        optimiser.zero_grad()
        loss.backward()
        optimiser.step()
        schedule.step()
    env, per_task = PickPlace(), {}
    for task in TASKS:
        index = np.array([[CUBE_COLOURS.index(task[0]), ZONE_COLOURS.index(task[1])]])
        wins = 0
        for k in range(episodes):
            obs, done = env.reset(seed=EVAL_SEED_BASE + 1000 * eval_seed + k, task=task), False
            while not done:
                features = (target_state_features(obs["state"][None], index) if kind == "target-state"
                            else full_state_features(full_state(env)[None], index))
                with torch.no_grad():
                    action = net((torch.from_numpy(features).to(device) - mean) / std)[0].cpu().numpy()
                obs, _, done, info = env.step(action)
            wins += info["success"]
        per_task[task] = wins / episodes
    return per_task, loss.item()


def show(per_task):
    """One line of success rates per task, training tasks first."""
    return "  ".join(f"{cube}->{zone}{'*' if (cube, zone) in HELD_OUT else ''} {rate:.2f}"
                     for (cube, zone), rate in per_task.items())


# ---- the command line ----

FIXED_ON_RESUME = ("head", "labels", "shift", "seed", "demos", "steps", "lr", "batch_size", "weight_decay",
                   "deterministic", "fast", *MODEL)  # they change the numbers: a resumed run keeps the run's own
# What a resumed session may choose for itself: the evaluation's choices, and choices that leave the numbers alone
# (--device does not, and its change is reported and recorded as exact_resume: false). --threads has its own rule.
EVALUATION_CHOICES = ("eval_seed", "out", "force", "workers", "episodes", "scenes", "max_steps")
SESSION_CHOICES = ("device", "data_dir", "no_cache", "progress", "snapshot_every")


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--head", choices=["flow", "tokens"])
    parser.add_argument("--baseline", nargs="?", const="both", choices=[*BASELINES, "both"],
                        help="train and evaluate the state-based reference policies instead (default: both)")
    parser.add_argument("--resume", metavar="DIR",
                        help="go on with the run in DIR from its latest readable snapshot, with the run's own training "
                             "settings and thread count; on the CPU the result is then bit-identical to a run that "
                             "never stopped (only at the same thread count)")
    parser.add_argument("--allow-thread-change", action="store_true",
                        help="with --resume: go on with another --threads than the run's; the result is then no longer "
                             "bit-identical to an uninterrupted run (exact_resume: false in the metrics)")
    parser.add_argument("--evaluate", metavar="PATH", help="evaluate a saved model (a run's model.pt), no training")
    parser.add_argument("--labels", choices=["expert", "executed"], default="expert",
                        help="learn the expert's clean actions (default) or the noisy actions that were executed")
    parser.add_argument("--shift", type=int, default=4, help="largest random image shift in pixels (0: none)")
    parser.add_argument("--deterministic", action=argparse.BooleanOptionalAction, default=True,
                        help="ask PyTorch for deterministic algorithms (default on)")
    parser.add_argument("--fast", action="store_true", help="a smoke run: few demonstrations, steps and episodes")
    parser.add_argument("--device", default=None)
    parser.add_argument("--threads", type=int, default=None,
                        help="CPU threads for torch (default: torch's own choice); the count in use is recorded in "
                             "run.json and the metrics. --resume applies the run's own count: a resume is "
                             "bit-identical to an uninterrupted run only at that count, so another one needs "
                             "--allow-thread-change. The evaluation uses no more threads in total")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default=None,
                        help="write the evaluated model here (never inside checkpoints/) when it reaches the bar")
    parser.add_argument("--force", action="store_true", help="with --out: write the model there even below the bar")
    parser.add_argument("--demos", type=int, default=600)
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--lr", type=float, default=LR)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--episodes", type=int, default=20, help="evaluation episodes per task")
    parser.add_argument("--eval-seed", type=int, default=0,
                        help="0: the final evaluation seeds (the default, in every mode); 1: development seeds, "
                             "for all development work")
    parser.add_argument("--max-steps", type=int, default=None,
                        help="time limit of an evaluation episode (default: the environment's); for smoke tests")
    parser.add_argument("--scenes", type=int, default=50, help="scenes of the attention measurement")
    parser.add_argument("--workers", type=int, default=16,
                        help="at most this many processes render the data or run the evaluation (1: none)")
    parser.add_argument("--data-dir", default=None, help="folder of the rendered-data cache files (default scratch/)")
    parser.add_argument("--no-cache", action="store_true", help="do not keep the rendered dataset in --data-dir")
    parser.add_argument("--run-dir", default=None,
                        help="the run's folder: settings, log, snapshots, model (default scratch/runs/<head>-<time>)")
    parser.add_argument("--snapshot-every", type=int, default=SNAPSHOT_EVERY, help="steps between snapshots")
    parser.add_argument("--progress", type=int, default=None, help="print the loss every N steps (default steps/240)")
    for name, value in MODEL.items():
        parser.add_argument(f"--{name.replace('_', '-')}", type=int, default=value)
    return parser


def parse_args(argv=None):
    """The command line, checked: one mode, --force only with --out, --out never into checkpoints/."""
    parser = build_parser()
    args = parser.parse_args(argv)
    modes = [name for name in ("resume", "evaluate", "baseline") if getattr(args, name)]
    if len(modes) > 1:
        parser.error(f"--{' and --'.join(modes)} exclude each other")
    if not modes and args.head is None:
        parser.error("give --head flow, --head tokens, --resume DIR, --evaluate PATH or --baseline")
    if args.allow_thread_change and not args.resume:
        parser.error("--allow-thread-change goes with --resume")
    if args.force and not args.out and not args.resume:  # on resume the run's own --out counts (resumed_args)
        parser.error("--force needs --out: a model below the bar never goes into checkpoints/")
    for name in ("out", "run_dir", "data_dir", "resume"):
        if getattr(args, name) and inside_checkpoints(getattr(args, name)):
            parser.error(f"--{name.replace('_', '-')} may not point into {CHECKPOINTS}: only an evaluation on the "
                         f"final seeds at the bar writes there")
    for name in ("threads", "workers", "snapshot_every", "episodes", "scenes", "progress", "steps", "max_steps"):
        if getattr(args, name) is not None and getattr(args, name) < 1:
            parser.error(f"--{name.replace('_', '-')} must be at least 1")
    if args.fast:
        args.episodes, args.scenes = 1, 5
    return args


def resolve(args):
    """A fresh run's settings with every default filled in, as its run.json keeps them."""
    if args.fast:
        args.demos, args.steps = 16, 30
    args.steps = args.steps or STEPS[args.head]
    args.progress = args.progress or max(1, args.steps // 240)
    args.data_dir = os.path.abspath(args.data_dir or os.path.join(ROOT, "scratch"))
    args.run_dir = os.path.abspath(args.run_dir or os.path.join(
        ROOT, "scratch", "runs", f"{args.head}-{time.strftime('%Y%m%d-%H%M%S')}"))
    return args


def typed_flags(argv=None):
    """The destinations of the flags given on the command line argv, whatever their values (also a parser default)."""
    parser = build_parser()
    for action in parser._actions:
        action.default = argparse.SUPPRESS  # a flag that was not given leaves no attribute
    return set(vars(parser.parse_args(argv)))


def flag(key):
    return f"--{key.replace('_', '-')}"


def resumed_args(args, typed):
    """(settings of the run in args.resume, notes to print): every flag given (typed) is compared with the run's.

    A training setting that differs is refused by name with both values. The evaluation's choices and those that
    leave the numbers alone may differ, and a note says so. --threads: the run's own count (run.json's "threads",
    the count in use when it started) is applied unless --threads is given; another count is refused unless
    --allow-thread-change. args.threads becomes this session's count and args.run_threads the run's (None for a run
    of commit 639b12c started without --threads, whose count was never recorded).
    """
    parser = build_parser()
    path = os.path.join(args.resume, "run.json")
    if not os.path.exists(path):
        parser.error(f"{args.resume} holds no run.json: it is not a run directory of this script")
    with open(path) as f:
        stored = json.load(f)
    run_dir = os.path.abspath(args.resume)
    may_change = ", ".join(flag(key) for key in (*EVALUATION_CHOICES, *SESSION_CHOICES))
    merged, notes = {**vars(build_parser().parse_args(["--resume", run_dir])), **stored}, []
    for key in sorted(typed - {"resume", "allow_thread_change", "threads"}):
        value, theirs = getattr(args, key), stored.get(key)
        if key == "data_dir":
            value, theirs = os.path.abspath(value), theirs and os.path.abspath(theirs)
        if key == "run_dir":
            if os.path.abspath(value) != run_dir:
                parser.error(f"--run-dir {value} is not the run's directory {run_dir}: --resume DIR names it")
            continue
        if value == theirs:
            continue
        if key not in EVALUATION_CHOICES + SESSION_CHOICES:
            parser.error(f"{flag(key)} {value} differs from the run's {theirs}: a resumed run keeps its training "
                         f"settings. Only {may_change} may differ from the run's on --resume (evaluation choices, "
                         f"and choices that leave the numbers alone); --threads needs --allow-thread-change")
        kind = "an evaluation choice" if key in EVALUATION_CHOICES else "a choice of this session"
        was = "the run had none" if theirs is None else f"the run's {theirs}"
        notes.append(f"this session: {flag(key)} {value} ({was}), {kind}")
        merged[key] = value
    if merged["force"] and not merged["out"]:
        parser.error("--force needs --out: a model below the bar never goes into checkpoints/ (the run has no --out)")
    run_threads = stored.get("threads")
    if "threads" in typed and run_threads is not None and args.threads != run_threads and \
            not args.allow_thread_change:
        parser.error(f"--threads {args.threads} differs from the run's {run_threads}: a resumed run reproduces an "
                     f"uninterrupted one bit for bit only at the same thread count: leave out --threads (the run's "
                     f"{run_threads} is applied), or pass --allow-thread-change to go on with {args.threads} threads; "
                     f"the result is then no longer bit-identical to an uninterrupted run (exact_resume: false)")
    if args.allow_thread_change and "threads" not in typed:
        notes.append("--allow-thread-change has no effect without --threads: the run's own thread count is applied")
    merged["threads"] = args.threads if "threads" in typed else run_threads
    merged.update(resume=run_dir, run_dir=run_dir, run_threads=run_threads,
                  allow_thread_change=args.allow_thread_change)
    return argparse.Namespace(**merged), notes


def save_json(value, path):
    with open(path, "w") as f:
        json.dump(value, f, indent=1)


def load_data(args, device):
    """The rendered demonstrations of the training tasks, checked, with a description of them printed."""
    cache = None if args.no_cache or args.fast else os.path.abspath(args.data_dir or os.path.join(ROOT, "scratch"))
    data = build_dataset(16 if args.fast else args.demos, args.seed, args.image_size, args.workers, cache)
    eval_seeds = EVAL_SEED_BASE + 1000 * args.eval_seed + np.arange(1000)
    assert not np.isin(eval_seeds, data["seed"]).any(), "an evaluation seed was used for a demonstration"
    trained_on = {(CUBE_COLOURS[c], ZONE_COLOURS[z]) for c, z in np.unique(data["task"], axis=0)}
    assert trained_on == set(TRAIN_TASKS), "the demonstrations must cover the training tasks and only those"
    print(f"{len(np.unique(data['episode']))} demonstrations, {len(data['image'])} frames, device {device}, "
          f"{torch.get_num_threads()} CPU threads, deterministic algorithms {'on' if args.deterministic else 'off'}")
    print(describe_labels(data))
    learnt = "the expert's clean actions" if args.labels == "expert" else "the executed, noisy actions"
    print(f"training labels: {args.labels} ({learnt})")
    return data


def run_baselines(args):
    """Train and evaluate the state-based baselines; their results are only printed."""
    set_determinism(args.deterministic)  # before anything touches CUDA
    device = pick_device(args.device)
    data = load_data(args, device)
    for kind in BASELINES if args.baseline == "both" else [args.baseline]:
        per_task, loss = run_baseline(data, kind, args.labels, args.episodes, args.eval_seed, args.seed, device,
                                      300 if args.fast else 20000)
        print(f"{kind} baseline: {BASELINES[kind]}")
        print(f"  final loss {loss:.4f}")
        for line in describe_success(per_task, args.episodes, args.eval_seed):
            print(line, flush=True)
    return 0


def training_metrics(args, data, model, log, device, history):
    """What model.pt keeps about its training (the evaluation adds its own when a model is written elsewhere).

    "threads" is the run's thread count, "threads_per_session" the count of each session (the first, then one for
    each step in "resumed_at"; None where it was never recorded), and "exact_resume" whether the result is
    bit-identical to an uninterrupted run at the run's count: True, False, or "unknown".
    """
    loss = np.array(log["loss"])
    return {"head": args.head, "seed": args.seed, "demonstrations": int(len(np.unique(data["episode"]))),
            "frames": int(len(data["proprio"])), "steps": args.steps, "labels": args.labels, "shift": args.shift,
            "lr": args.lr, "batch_size": args.batch_size, "weight_decay": args.weight_decay,
            "deterministic": args.deterministic, "threads": history["run_threads"], "device": device.type,
            "train_seconds": float(log["seconds"]), "final_loss": float(loss[-200:].mean()),
            "loss_curve": [float(loss[i:i + 100].mean()) for i in range(0, len(loss), 100)],  # means of 100 steps
            "parameters": sum(p.numel() for p in model.parameters()), "resumed_at": list(log["resumed_at"]),
            "threads_per_session": history["threads_per_session"], "exact_resume": history["exact_resume"],
            "run_dir": args.run_dir}


def thread_history(args, resume, device):
    """The run's thread record after this session starts: {"run_threads", "threads_per_session", "exact_resume"}.

    Prints one line when this session's count is not the run's (only --allow-thread-change gets here) or when the
    run's count was never recorded. A snapshot of commit 639b12c holds no counts: its first session ran with the
    --threads of run.json, and the counts of sessions resumed by that code are unknown (None).
    """
    actual = torch.get_num_threads()
    run_threads = args.run_threads if args.resume else args.threads
    if resume is None:
        earlier, exact = [], True
    elif "threads_per_session" in resume:
        earlier, exact = list(resume["threads_per_session"]), resume["exact_resume"]
    else:
        earlier, exact = [run_threads] + [None] * len(resume["log"]["resumed_at"]), True
    now = ["unknown"] if None in earlier else []
    if run_threads is None:
        print(f"warning: the run's thread count was never recorded (its run.json has no --threads): going on with "
              f"{actual} CPU threads, and whether the result is bit-identical to an uninterrupted run is unknown "
              f"(exact_resume: \"unknown\")", flush=True)
        now.append("unknown")
    elif actual != run_threads:
        print(f"--allow-thread-change: going on with {actual} CPU threads instead of the run's {run_threads}; the "
              f"result will no longer be bit-identical to an uninterrupted run (exact_resume: false)", flush=True)
        now.append(False)
    if resume is not None and resume["device"] != device.type:
        now.append(False)
    if exact is False or False in now:
        exact = False
    elif exact == "unknown" or "unknown" in now:
        exact = "unknown"
    return {"run_threads": run_threads, "threads_per_session": [*earlier, actual], "exact_resume": exact}


def train_run(args, notes=()):
    """Train (or go on training) in args.run_dir and save the model there: (exit code, the saved model's path,
    device). The code is 0 when the model is saved and may be evaluated; otherwise the run stopped (a signal, or no
    snapshot to go on from) and the path may be None.

    The caller holds the run directory's lock (run_session). On resume the snapshot is chosen, and checked, before the
    data load.
    """
    set_determinism(args.deterministic)  # before anything touches CUDA
    device = pick_device(args.device)
    for note in notes:
        print(note)
    resume = None
    if args.resume:
        remove_stale_temporaries(args.run_dir, RUN_TEMPORARY)  # half-written by a process killed while writing
        try:
            resume, latest = choose_snapshot(args.run_dir)
        except ValueError as error:
            print(f"{error}. Move them away to start the run again from step 0, or start a new run.", flush=True)
            return 1, None, device
        if latest is None:
            print("resuming: no snapshot yet, so from step 0")
        else:
            print(f"resuming from step {resume['step']} of {args.steps} ({latest})")
            if resume["device"] != device.type:
                print(f"  note: the snapshot was made on {resume['device']} and this session runs on {device.type}: "
                      f"the result will not be bit-identical to an uninterrupted run (exact_resume: false)")
    history = thread_history(args, resume, device)
    data = load_data(args, device)
    model_kwargs = {name: getattr(args, name) for name in MODEL}
    print(f"training head {args.head!r} for {args.steps} steps, image shifts up to {args.shift} px, a snapshot every "
          f"{args.snapshot_every} steps in {args.run_dir}: {model_kwargs}", flush=True)
    stop = StopRequest()
    try:
        with stop:
            model, log = vla_train(data, args.head, args.steps, tasks=TRAIN_TASKS, device=device, seed=args.seed,
                                   lr=args.lr, batch_size=args.batch_size, weight_decay=args.weight_decay,
                                   labels=args.labels, shift=args.shift, progress=args.progress, resume=resume,
                                   checkpoint=snapshot_hook(args.run_dir, args.snapshot_every, args.steps, stop, dict(
                                       threads=history["threads_per_session"][-1],
                                       threads_per_session=history["threads_per_session"],
                                       exact_resume=history["exact_resume"])),
                                   **model_kwargs)
    except KeyboardInterrupt:
        print(f"interrupted in the middle of a step, where no snapshot can be trusted; the latest is "
              f"{latest_snapshot(args.run_dir)}. Go on with: python tools/train/nb5_vla.py --resume {args.run_dir}")
        return 128 + signal.SIGINT, None, device
    done = len(log["loss"])
    if done < args.steps:
        print(f"stopped after step {done} ({signal.Signals(stop.signal).name}); its snapshot is in {args.run_dir}. "
              f"Go on with: python tools/train/nb5_vla.py --resume {args.run_dir}", flush=True)
        return 128 + stop.signal, None, device
    metrics = training_metrics(args, data, model, log, device, history)
    path = os.path.join(args.run_dir, "model.pt")
    write_atomic(lambda p: save_vla(model, p, metrics), path)
    resumed = f", resumed at steps {metrics['resumed_at']}" if metrics["resumed_at"] else ""
    print(f"trained in {metrics['train_seconds']:.0f} s{resumed}; {metrics['parameters'] / 1e6:.2f} M parameters; "
          f"final loss {metrics['final_loss']:.4f}")
    print(f"saved {path} with its training metrics", flush=True)
    if stop.signal is not None:
        print(f"{signal.Signals(stop.signal).name} after the last step: evaluate the saved model with "
              f"python tools/train/nb5_vla.py --evaluate {path}")
        return 128 + stop.signal, path, device
    return 0, path, device


def train_and_evaluate(args, notes=()):
    """Train (or go on training) in args.run_dir, save the model there (train_run), then evaluate it as --evaluate
    does. The caller holds the run directory's lock."""
    code, path, device = train_run(args, notes)
    return evaluate_saved(path, args, device) if code == 0 else code


# Every key an evaluation of this script has ever written into a model's metrics (this round's and earlier ones'):
# an evaluation drops them all from the saved model's metrics and writes its own afresh; the rest is training's.
EVALUATION_KEYS = {"success", "held_out_success", "per_task", "attention_on_image", "episodes_per_task", "eval_seed",
                   "eval_seed_kind", "eval_max_steps", "eval_workers", "eval_threads_per_worker", "inference",
                   "evaluated", "forced",
                   "attention", "attention_differs", "inference_seconds", "eval_threads"}  # those of earlier rounds


def evaluate(path, args, device):
    """Evaluate the saved model at path on the seeds of args.eval_seed and print the results: (model, metrics).

    metrics are those a written model keeps: its training metrics as they were, then this evaluation's (success per
    task, attention, inference time, ...); "forced" is added by whoever writes it. Nothing is written here.
    """
    model, trained = load_vla(path, device)
    kind = seed_kind(args.eval_seed)
    print(f"evaluating {path} ({model.head} head, {trained.get('steps', '?')} training steps) on the "
          f"{seed_words(args.eval_seed)} (eval seed {args.eval_seed})", flush=True)
    result = evaluate_parallel(model, args.episodes, TASKS, args.eval_seed, device, deterministic=args.deterministic,
                               workers=args.workers, max_steps=args.max_steps)
    per_task = result["per_task"]
    success = float(np.mean([per_task[t] for t in TRAIN_TASKS]))
    held_out = float(np.mean([per_task[t] for t in HELD_OUT]))
    attention = attention_on_cubes(model, TRAIN_TASKS, args.scenes, args.eval_seed)
    times = {"cpu": inference_time(model, torch.device("cpu"))}
    if device.type != "cpu":
        times[device.type] = inference_time(model, device)
    for line in describe_success(per_task, args.episodes, args.eval_seed) + describe_attention(attention,
                                                                                               args.eval_seed):
        print(line)
    print("inference per chunk: " + ", ".join(
        f"{name} {1000 * t['seconds']:.1f} ms ({t['threads']} CPU thread{'s' * (t['threads'] > 1)}, "
        f"load {t['load'][0]:.0f})" for name, t in times.items()), flush=True)
    training = {key: value for key, value in trained.items() if key not in EVALUATION_KEYS}  # as they were
    metrics = {**training, "success": success, "held_out_success": held_out,
               "per_task": {instruction(t): r for t, r in per_task.items()},
               "attention_on_image": {"measures": ATTENTION_MEASURES, "named": attention["named"],
                                      "other": attention["other"], "uniform": attention["uniform"],
                                      "scenes": attention["scenes"],
                                      "share": {instruction(t): row.tolist() for t, row in
                                                zip(attention["tasks"], attention["share"])}},
               "episodes_per_task": args.episodes, "eval_seed": args.eval_seed, "eval_seed_kind": kind,
               "eval_max_steps": args.max_steps, "eval_workers": result["workers"],
               "eval_threads_per_worker": result["threads_per_worker"], "inference": times,
               "evaluated": os.path.abspath(path)}
    return model, metrics


def evaluate_saved(path, args, device):
    """Evaluate a saved model on the seeds of args.eval_seed (evaluate) and apply the writing rule; returns the exit
    code: 1 when the model missed its head's bar on the final seeds, or on any seeds with --out; 0 otherwise."""
    model, metrics = evaluate(path, args, device)
    if args.fast:
        print("fast mode: nothing is written outside the run directory")
        return 0
    success, kind, head = metrics["success"], seed_kind(args.eval_seed), model.head
    target, forced = destination(head, success, args.force, args.out)
    if target is not None:
        os.makedirs(os.path.dirname(os.path.abspath(target)), exist_ok=True)
        write_atomic(lambda p: save_vla(model, p, {**metrics, "forced": forced}), target)
        note = f"; FORCED: below the bar of {head_bar(head)}" if forced else ""
        if head_bar(head) is None:
            note += f"; the {head} head's bar: {describe_bar(head)}"
        print(f"wrote {target} ({os.path.getsize(target) / 2**20:.1f} MB; {seed_words(args.eval_seed)}, "
              f"training-task success {success:.3f}{note})")
        return 0
    if args.out:
        why = f"success {success:.3f} on the {seed_words(args.eval_seed)} is below {head_bar(head)}; --force writes it"
    elif kind == "final" and not at_bar(head, success):
        why = f"success {success:.3f} on the final evaluation seeds is below {head_bar(head)}"
    elif kind == "final":
        why = (f"checkpoints/tinyvla_{head}.pt is built by {registry_command(head)}, never by this script "
               f"(--out PATH would keep this model there)")
    else:
        why = "an evaluation on development seeds only reports (--out PATH would keep the model there)"
    print(f"NOT written: {why}")
    return 1 if args.out or (kind == "final" and not at_bar(head, success)) else 0


@contextlib.contextmanager
def run_session(args, command):
    """This process's session in the run directory args.run_dir: its lock held throughout, run.json written for a
    fresh run (which args.run_dir must not hold yet; args.threads becomes the thread count in use), and everything
    printed also appended to the run's train.log, starting with a line naming command (the command line that runs).
    """
    lock = lock_run_dir(args.run_dir)  # one process at a time in a run directory, for the life of this one
    try:
        if args.resume:
            refuse_if_another_writer(args.run_dir)  # before anything is removed or written
        else:
            if os.path.exists(os.path.join(args.run_dir, "run.json")) or latest_snapshot(args.run_dir) or \
                    os.path.exists(os.path.join(args.run_dir, "model.pt")):
                build_parser().error(f"{args.run_dir} already holds a run: go on with it with --resume "
                                     f"{args.run_dir}, or choose another --run-dir")
            args.threads = torch.get_num_threads()  # the count in use, not the flag: a resume applies it again
            write_atomic(lambda p: save_json(vars(args), p), os.path.join(args.run_dir, "run.json"))
        with open(os.path.join(args.run_dir, "train.log"), "a", buffering=1) as log_file, \
                contextlib.redirect_stdout(Tee(sys.stdout, log_file)):
            print(f"== {time.strftime('%Y-%m-%d %H:%M:%S')}: {'resuming' if args.resume else 'starting'} the run in "
                  f"{args.run_dir} ({command})")
            yield
    finally:
        unlock_run_dir(lock)


def main(argv=None):
    """Run the command line; returns the exit code (128 + the signal's number when a signal stopped training)."""
    args = parse_args(argv)
    if args.evaluate and not os.path.isfile(args.evaluate):
        print(f"{args.evaluate} does not exist" if not os.path.exists(args.evaluate) else
              f"{args.evaluate} is not a file", "(a run's model is at <run dir>/model.pt)", file=sys.stderr)
        return 2
    if args.evaluate or args.baseline:
        if args.threads:
            torch.set_num_threads(args.threads)
        if args.baseline:
            return run_baselines(args)
        set_determinism(args.deterministic)  # before anything touches CUDA
        return evaluate_saved(args.evaluate, args, pick_device(args.device))
    notes = []
    if args.resume:
        args, notes = resumed_args(args, typed_flags(argv))  # args.threads: the run's count, or an allowed other
    else:
        args = resolve(args)
    if args.resume and finished(args.run_dir, args.steps):  # read only: nothing in the directory is touched
        model = os.path.join(args.run_dir, "model.pt")
        print(f"the run in {args.run_dir} is finished: it trained all {args.steps} steps and saved {model}. Nothing "
              f"was changed. To evaluate it, use: python tools/train/nb5_vla.py --evaluate {model}")
        return 0
    if args.threads:
        torch.set_num_threads(args.threads)
    command = f"python tools/train/nb5_vla.py {' '.join(argv if argv is not None else sys.argv[1:])}"
    with run_session(args, command):
        if seed_kind(args.eval_seed) == "final" and not args.out and not args.fast:
            print(f"note: this run writes nothing into checkpoints/: checkpoints/tinyvla_{args.head}.pt is built by "
                  f"{registry_command(args.head)} (--out PATH keeps this run's model there)", flush=True)
        return train_and_evaluate(args, notes)


if __name__ == "__main__":
    sys.exit(main())
