"""The training registry of notebook 5: every file in checkpoints/ that notebook 5 loads, and how to rebuild it.

    python tools/train/nb5.py                                   list the entries
    python tools/train/nb5.py <entry> [--fast] [--device D] [--seed S] [--out DIR] [--threads T]
    python tools/train/nb5.py all [...]                         rebuild every entry, in the registry's order
    python tools/train/nb5.py <entry>|all --record [--out DIR]  add recorded values to existing files; no training

Each entry names its files (the tracking walker's policy and reference are one entry), its metric, its thresholds
and the training function of its script, which it calls: tools/train/nb5_vla.py (train_run, then evaluate on the
final evaluation seeds), nb5_worldmodel.py (train) and nb5_walker.py (train, then validation). Those scripts run
trials only and never write into checkpoints/; the thresholds are the ones each script applies (head_bar, THRESHOLDS
and MIN_ANGLE_SEQUENCES, BARS). An entry prints its measures and thresholds and refuses to write when it misses one,
saying by how much; it writes all of its files or none (each through a .partial file and its size limit, then
renamed). --seed defaults to the seed of the shipped file; --device to the entry's (the walker: cpu, its only device;
the others: r101.core.pick_device's choice, CUDA when there is one, on which their shipped files were trained);
--threads to the entry's (TinyVLA 4 and the walker 1, as their shipped files were trained; the world model: torch's
own count, which its shipped file did not record); --out to checkpoints/. --fast runs a smoke test of the entry
(TinyVLA: nb5_vla.py's --fast; the world model: FAST_STEPS gradient steps; the walker: 20,000 steps and 4 episodes),
checks no threshold and never writes into checkpoints/: it writes only with --out elsewhere.

The scripts' own config and measures are stored as the scripts make them (load_vla and load_worldmodel rebuild their
models from the config); the registry adds metrics["build"], its record of the build that wrote the file (entry,
command, seed, device, threads, times, fast, torch). An entry's recorded values (Entry.recorded: for the two TinyVLA
files, the metrics the GPU session added from its logs and development files and the CPU session's re-evaluation of
the shipped weights, each with its source) are stored by every build, and --record adds them to an existing file
that lacks them, keeping every tensor and stored value.
"""
import argparse
import hashlib
import importlib.util
import json
import pathlib
import sys
import time
from dataclasses import dataclass
from typing import Callable

ROOT = pathlib.Path(__file__).resolve().parents[2]
TRAIN = ROOT / "tools" / "train"
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402

import r101.core as core  # noqa: E402
from r101.learn import hub  # noqa: E402


def _script(name):
    """tools/train/<name>.py as the module <name>, loaded from its file and registered under its name: nb5_vla.py's
    worker processes (spawned) look its functions up by that name. tools/train goes at the end of sys.path, so that
    they can import it, and after the notebook builder's packages nb4 and nb5, which the registries' files would
    otherwise shadow."""
    if name in sys.modules:
        return sys.modules[name]
    if str(TRAIN) not in sys.path:
        sys.path.append(str(TRAIN))
    spec = importlib.util.spec_from_file_location(name, TRAIN / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


vla, worldmodel, walker = _script("nb5_vla"), _script("nb5_worldmodel"), _script("nb5_walker")

MB = 1_000_000
SIZE_LIMIT = 5 * MB  # per file (the plan's Global Constraints)
VLA_SIZE_LIMIT = 25 * MB  # per file for the two TinyVLA checkpoints (ruling P5-R13)
VLA_DATA = ROOT / "scratch"  # nb5_vla.py's cache of rendered demonstrations (git-ignored)
VLA_RUNS = ROOT / "scratch" / "runs"  # where the TinyVLA entries train: one nb5_vla.py run directory per build

# ----------------------------------------------------------------------------------------------- the mechanism


@dataclass
class Context:
    """What a training function gets: the seed, the device (None: the script's own choice), whether this is a --fast
    run, where the files go, the thread count asked for (None: torch's own) and the command line of the build."""
    seed: int
    device: str
    fast: bool
    out: pathlib.Path
    threads: int = None
    command: str = ""

    def find(self, name):
        """Path of a file this entry builds on: the file of that name in --out if there is one, else the shipped one
        in checkpoints/ (FileNotFoundError naming the rebuild command if it is missing)."""
        path = self.out / name
        return path if path.is_file() else hub.require(name)


@dataclass
class Built:
    """What a training function returns: the config and metrics to store, write(paths, config, metrics) (paths: the
    path to write each of the entry's files to), and the weights (state) the recorded values may describe."""
    config: dict
    metrics: dict
    write: Callable
    state: dict = None


class Stopped(Exception):
    """A training function's run stopped before its end: there is nothing to write."""


@dataclass
class Entry:
    name: str
    outputs: tuple  # file names, written into --out (checkpoints/ by default); the first holds config and metrics
    metric: str  # what is measured, in words
    thresholds: list  # (metric key, ">=", "<=", "<" or ">", bound); the key may name a nested value ("a.b")
    train: Callable  # train(context) -> Built
    seed: int = 0  # the seed of the shipped file: the default of --seed
    device: str = None  # the default of --device (None: the script's own choice)
    threads: int = None  # the default of --threads (None: torch's own count)
    size_limit: int = SIZE_LIMIT  # bytes, per file
    bar: str = ""  # what stands for the thresholds of an entry that has none
    # metrics measured outside the build (with their sources): stored by every build, and added to an existing file
    # by record_entry (nb5.py <name> --record) without training
    recorded: dict = None


def check(entry, metrics):
    """(key, op, value, bound, ok) for each threshold of entry, measured in metrics (a dotted key: a nested value)."""
    rows = []
    for key, op, bound in entry.thresholds:
        value = metrics
        for part in key.split("."):
            value = value[part]
        ok = {">=": value >= bound, "<=": value <= bound, "<": value < bound, ">": value > bound}[op]
        rows.append((key, op, value, bound, ok))
    return rows


def read_file(path):
    """(config, metrics) stored in a registry output, read without unpickling anything."""
    path = pathlib.Path(path)
    if path.suffix == ".npz":
        with np.load(path, allow_pickle=False) as data:
            return json.loads(str(data["config"])), json.loads(str(data["metrics"]))
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    return checkpoint["config"], checkpoint["metrics"]


def weights_fingerprint(state):
    """SHA-256 over every tensor's name, dtype, shape and bytes, in name order: the fingerprint the GPU session's
    add_metrics.py stored in metrics_added["weights_fingerprint"] for the weights it added the recorded values to."""
    digest = hashlib.sha256()
    for name in sorted(state):
        tensor = state[name].detach().cpu().contiguous()
        digest.update(f"{name}|{tensor.dtype}|{tuple(tensor.shape)}|".encode())
        digest.update(tensor.view(torch.uint8).numpy().tobytes() if tensor.numel() else b"")
    return digest.hexdigest()


def recorded_lines(entry, metrics, state=None, subject="this build"):
    """What is printed about an entry's recorded values beside the measured ones (of a build, or of the file
    record_entry adds them to): where each comes from, and, when they name the weights they were added to
    (metrics_added["weights_fingerprint"]), whether these weights (state) are those."""
    lines = [f"recorded metrics[{key!r}], not measured by {subject}: {RECORDED_SOURCES[key]}"
             for key in entry.recorded or {}]
    shipped = (entry.recorded or {}).get("metrics_added", {}).get("weights_fingerprint")
    if shipped and state is not None:
        if weights_fingerprint(state) == shipped:
            lines.append(f"{subject}'s weights are the shipped file's (fingerprint {shipped[:16]}): the recorded "
                         f"values that speak of this model describe them")
        else:
            lines.append(f"{subject}'s weights are not the shipped file's (fingerprint {shipped[:16]}): the recorded "
                         f"values that speak of this model or this file (metrics_added, run_dependence's this_model "
                         f"and this_run, earlier_final_runs' why_not_shipped) describe the shipped weights, and "
                         f"inference_measured_on the machine that timed them, not {subject}")
    return lines


def _command(entry, seed, device, threads, fast):
    """The command line of a build: the entry and the options that change what it trains."""
    options = [f"--seed {seed}"] * (seed != entry.seed) + [f"--device {device}"] * (device != entry.device) + \
        [f"--threads {threads}"] * (threads != entry.threads) + ["--fast"] * fast
    return " ".join(["python tools/train/nb5.py", entry.name, *options])


def run_entry(entry, seed=None, device=None, fast=False, out=None, threads=None):
    """Train one entry, print its measures and thresholds, and write its files if it passes; True if written or fast.
    threads (default: the entry's; None leaves torch's count) is set for the build and stored in metrics["build"]."""
    seed = entry.seed if seed is None else seed
    device = device or entry.device
    threads = entry.threads if threads is None else threads
    out = pathlib.Path(out) if out is not None else hub.CHECKPOINTS
    command = _command(entry, seed, device, threads, fast)
    if threads is not None:
        torch.set_num_threads(threads)
    used = torch.get_num_threads()
    context = Context(seed, device, fast, out, threads, command)
    print(f"== {entry.name}: seed {seed}, device {device or 'the script default'}, {used} threads"
          f"{', FAST' if fast else ''} -> {', '.join(str(out / o) for o in entry.outputs)}", flush=True)
    wall, cpu = time.time(), time.process_time()
    try:
        built = entry.train(context)
    except Stopped as stopped:
        print(f"   NOT written: {stopped}")
        return False
    wall, cpu = time.time() - wall, time.process_time() - cpu
    metrics = hub.plain(built.metrics)
    clash = sorted(set(entry.recorded or {}) & set(metrics))
    if clash:
        raise ValueError(f"{entry.name}: the recorded values {clash} would replace values this build measured")
    if "build" in metrics:
        raise ValueError(f"{entry.name}: metrics['build'] is the registry's record of the build, not a measure")
    metrics.update(hub.plain(entry.recorded or {}))  # stored unchanged by every build, on any machine
    metrics["build"] = {"entry": entry.name, "command": command, "seed": seed,
                        "device": built.metrics.get("device") or torch.device(device or "cpu").type,
                        "threads": used, "wall_seconds": round(wall, 1), "cpu_seconds": round(cpu, 1), "fast": fast,
                        "torch": str(torch.__version__)}
    print(f"   {wall:.0f} s wall, {cpu:.0f} s CPU")
    for k, v in built.metrics.items():
        if not isinstance(v, (dict, list)):
            print(f"   {k:16s} {v:.4g}" if isinstance(v, float) else f"   {k:16s} {v}")
    rows = check(entry, metrics)
    for key, op, value, bound, ok in rows:
        verdict = "(not checked)" if fast else "ok" if ok else "MISSED"
        print(f"   threshold {key} {op} {bound:.4g}: {value:.4g} {verdict}")
    if not rows:
        print(f"   no threshold: {entry.bar}")
    for line in recorded_lines(entry, metrics, built.state) if not fast else []:
        print(f"   {line}")
    if fast:
        if out.resolve().is_relative_to(hub.CHECKPOINTS.resolve()):
            print("   --fast: thresholds not checked; nothing written (give --out DIR to keep the files)")
            return True
        print("   --fast: thresholds not checked")
    else:
        missed = [(key, op, value, bound) for key, op, value, bound, ok in rows if not ok]
        if missed:
            why = "; ".join(f"{key} {value:.4g} is {abs(value - bound):.4g} "
                            f"{'below' if op in ('>=', '>') else 'above'} the threshold {bound:.4g}"
                            for key, op, value, bound in missed)
            print(f"   NOT written: {why}")
            return False
    return _write(entry, out, lambda paths: built.write(paths, built.config, metrics))


def _write(entry, out, save):
    """save({file name: partial path}) for every file of entry in out, then, if each is within the entry's size
    limit, every file renamed into place; no partial file is left behind. True if written."""
    out.mkdir(parents=True, exist_ok=True)
    partial = {name: out / (name + ".partial") for name in entry.outputs}
    try:
        save(partial)
        sizes = {name: path.stat().st_size for name, path in partial.items()}
        over = [f"{name} is over the limit ({size / MB:.2f} MB, at most {entry.size_limit / MB:g} MB)"
                for name, size in sizes.items() if size > entry.size_limit]
        if over:
            print(f"   NOT written: {'; '.join(over)}")
            return False
        for name, path in partial.items():
            path.replace(out / name)
            print(f"   wrote {out / name} ({sizes[name] / MB:.3f} MB)")
        return True
    finally:
        for path in partial.values():
            path.unlink(missing_ok=True)


def record_entry(entry, out=None):
    """Add an entry's recorded values (Entry.recorded) to its existing file in out (checkpoints/ by default) without
    training: every tensor and every stored value stays as it is. A recorded key the file already holds with the
    same value is left alone; one it holds with another value refuses the file (a stored value is never changed);
    a file that holds them all is not rewritten. The file is rewritten as a build writes one: a .partial file, the
    size limit, then a rename. True if the file holds the recorded values afterwards."""
    out = pathlib.Path(out) if out is not None else hub.CHECKPOINTS
    path = out / entry.outputs[0]
    print(f"== {entry.name}: recorded values -> {path}", flush=True)
    if not entry.recorded:
        print("   nothing recorded for this entry")
        return True
    if path.suffix != ".pt":
        raise ValueError(f"{path.name}: recorded values are added to .pt files only")
    if not path.is_file():
        print(f"   NOT written: {path} is missing; build it first: python tools/train/nb5.py {entry.name}")
        return False
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    metrics, recorded = checkpoint["metrics"], hub.plain(entry.recorded)
    other = [k for k in recorded if k in metrics and metrics[k] != recorded[k]]
    if other:
        print(f"   NOT written: the file already holds other values under {', '.join(map(repr, other))}")
        return False
    for line in recorded_lines(entry, metrics, checkpoint["state_dict"], subject="this file"):
        print(f"   {line}")
    new = [k for k in recorded if k not in metrics]
    if not new:
        print("   nothing to add: the file already holds them")
        return True
    checkpoint["metrics"] = {**metrics, **{k: recorded[k] for k in new}}
    if not _write(entry, out, lambda paths: torch.save(checkpoint, paths[entry.outputs[0]])):
        return False
    print(f"   added metrics {', '.join(map(repr, new))} to {path}")
    return True


def listing():
    """Two lines per entry: name, files, seed and thresholds (or bar); the metric."""
    for e in REGISTRY.values():
        limits = ", ".join(f"{k} {op} {b}" for k, op, b in e.thresholds) or e.bar
        print(f"{e.name:16s} {', '.join(e.outputs):40s} seed {e.seed}  {limits}\n{'':16s} {e.metric}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("name", nargs="?", help="an entry, or all; none lists the entries")
    ap.add_argument("--fast", action="store_true", help="a smoke test: no thresholds; never into checkpoints/")
    ap.add_argument("--device", default=None, help="default: the entry's (the walker: cpu; others: the script's)")
    ap.add_argument("--seed", type=int, default=None, help="default: the seed of the shipped file")
    ap.add_argument("--out", default=None, help="directory to write into (default: checkpoints/)")
    ap.add_argument("--threads", type=int, default=None,
                    help="default: the entry's (TinyVLA 4, the walker 1; the world model: torch's own count)")
    ap.add_argument("--record", action="store_true",
                    help="train nothing: add the entry's recorded values (with their sources) to its existing file "
                         "in --out")
    args = ap.parse_args(argv)
    if args.name is None:
        listing()
        return 0
    if args.name != "all" and args.name not in REGISTRY:
        ap.error(f"unknown entry {args.name!r}; the entries are: {', '.join(REGISTRY)}, all")
    names = list(REGISTRY) if args.name == "all" else [args.name]
    if args.record:
        if args.fast or args.seed is not None or args.device is not None or args.threads is not None:
            ap.error("--record trains nothing: --fast, --seed, --device and --threads do not apply")
        failed = [n for n in names if not record_entry(REGISTRY[n], args.out)]
    else:
        fast = core.FAST or args.fast  # R101_FAST=1 in the environment also means --fast
        own, failed = torch.get_num_threads(), []
        for n in names:
            torch.set_num_threads(own)  # torch's own count for an entry without one, whatever the one before set
            if not run_entry(REGISTRY[n], args.seed, args.device, fast, args.out, args.threads):
                failed.append(n)
    if failed:
        print(f"failed: {', '.join(failed)}")
    return 1 if failed else 0


# ------------------------------------------------------------------------------------------ TinyVLA: Part 19
# Both heads train through nb5_vla.py's own functions in a run directory of their own under VLA_RUNS (settings,
# train.log, snapshots, model.pt), as the shipped runs did, and are evaluated once on the final evaluation seeds.

TINYVLA = {"demos": 2400, "labels": "expert", "shift": 1, "workers": 1}  # the shipped runs' command-line settings,
# beside nb5_vla.py's defaults (24,000 steps, lr 1e-3, batch 128, seed 0, the final evaluation seeds, 20 episodes per
# task): 2,400 demonstrations, the expert's clean labels (the default too, named as the shipped commands named it),
# image shifts of at most 1 pixel (the development-seed rule chose it for both heads), and one process for rendering
# and evaluation (so that the GPU never held more than two)


def _tinyvla_entry(head):
    """A training function: nb5_vla.train_run in a fresh run directory with the shipped runs' settings, then
    nb5_vla.evaluate of the saved model on the final evaluation seeds."""
    name = f"tinyvla_{head}"

    def train(ctx):
        argv = ["--head", head, "--seed", str(ctx.seed), "--data-dir", str(VLA_DATA),
                "--run-dir", str(VLA_RUNS / f"{name}-{time.strftime('%Y%m%d-%H%M%S')}")]
        for key, value in TINYVLA.items():
            argv += [f"--{key.replace('_', '-')}", str(value)]
        if ctx.threads is not None:
            argv += ["--threads", str(ctx.threads)]
        if ctx.device:
            argv += ["--device", ctx.device]
        if ctx.fast:
            argv.append("--fast")
        args = vla.resolve(vla.parse_args(argv))
        if args.threads:
            torch.set_num_threads(args.threads)
        with vla.run_session(args, ctx.command):
            code, path, device = vla.train_run(args)
            if code != 0:
                raise Stopped(f"the run in {args.run_dir} stopped before its end (exit code {code}); the registry "
                              f"writes only from a run it trained to the end: run python tools/train/nb5.py {name} "
                              f"again, or go on with that run as a trial, python tools/train/nb5_vla.py --resume "
                              f"{args.run_dir} (evaluated and reported, never written into checkpoints/)")
            model, metrics = vla.evaluate(path, args, device)
        # "forced" False, as in the shipped files: a full build writes only at the head's bar (a --fast one, whose
        # metrics["build"] says so, whatever its success)
        return Built(dict(model.config), {**metrics, "forced": False},
                     lambda paths, config, m: vla.save_vla(model, paths[f"{name}.pt"], m), state=model.state_dict())
    return train


# ------------------------------------------------------------------------------- the latent world model: Part 20

def _train_latent_cartpole(ctx):
    """A training function: nb5_worldmodel.train (FAST_STEPS gradient steps for --fast)."""
    steps = worldmodel.FAST_STEPS if ctx.fast else worldmodel.STEPS
    model, metrics = worldmodel.train(steps, ctx.seed, ctx.device)
    return Built(dict(model.config), metrics,
                 lambda paths, config, m: worldmodel.save_worldmodel(model, paths["latent_cartpole.pt"], m))


# ------------------------------------------------------------------------------- the tracking walker: Part 21

def _train_walker_track(ctx):
    """A training function: nb5_walker.train on the CPU (the reference recorded from ctx.find("walker_nominal.pt")),
    then the validation measures, as the shipped files' run (--validate) stored them."""
    if torch.device(ctx.device or "cpu").type != "cpu":
        raise ValueError("walker_track trains on the CPU only, as its shipped files were: --device cpu")
    model, obs_norm, config, metrics, (reference, ref_config, ref_metrics) = walker.train(
        ctx.seed, fast=ctx.fast, source=ctx.find(walker.REFERENCE["source"]))
    walker.report(metrics)
    metrics["validation"] = walker.validation(model, obs_norm, config, reference, metrics["episodes"])
    metrics["threshold_met"] = all(met for _, met in walker.check(metrics).values())

    def write(paths, config, m):
        walker.save_track(paths["walker_track.pt"], model, obs_norm, config, m)
        walker.save_reference(paths["walker_reference.npz"], reference, ref_config, ref_metrics)
    return Built(config, metrics, write)


def _bars(bars):
    """nb5_walker.BARS as thresholds: a range ("in") as two."""
    out = []
    for key, (op, bar) in bars.items():
        out += [(key, ">=", bar[0]), (key, "<=", bar[1])] if op == "in" else [(key, op, bar)]
    return out


# --------------------------------------------------------------------- recorded values of the two TinyVLA files
# After the final runs, the GPU session (notebook 5's Task 1, rulings P5-R12 and P5-R13) added to tinyvla_flow.pt and
# tinyvla_tokens.pt the numbers Part 19 prints that were only in its logs and development files: the state-based
# baselines on the final seeds, the development-seed ablations that chose the settings, the token head's earlier
# final run (shift 4), the flow head's run dependence, what the inference times were measured on, the token head's
# bar ruling, and which keys it added to which weights (metrics_added). Its scratch/add_metrics.py wrote them into the
# files of commit 1f961c5; each block names its own source (a log, or a development file with its SHA-256). Copied
# here from those files key for key, they are the two entries' recorded values (Entry.recorded), which every rebuild
# through this registry stores again; tests/test_checkpoints.py checks that they equal the shipped files' values and
# that nb5.py all --record leaves the shipped files as they are, bit for bit. After them come the keys of the CPU
# re-evaluation (evaluation_device, cpu_reevaluation, layout_dependence, cpu_check_added; below, before
# TINYVLA_RECORDED), which nb5.py tinyvla_<head> --record added to the shipped files.

_INSTRUCTIONS = ["put the red cube in the yellow zone", "put the red cube in the purple zone",  # in the files' order
                 "put the green cube in the yellow zone", "put the green cube in the purple zone",
                 "put the blue cube in the yellow zone", "put the blue cube in the purple zone"]


def _per_task(*rates):
    """{instruction: success rate} of the six tasks, in the files' order (the second and the fifth held out)."""
    return dict(zip(_INSTRUCTIONS, rates))


def _shares(*rows):
    """{instruction: [share on the red, the green, the blue cube]} of the four training tasks, in the files' order."""
    return dict(zip([_INSTRUCTIONS[i] for i in (0, 2, 3, 5)], rows))


# the GPU session's worktree, whose git-ignored scratch/ holds the files the sources name
_GPU_SESSION = "/home/mario/workdir/robotics101/.claude/worktrees/agent-ab8a96c07ef8b8afe"
# nb5_vla.ATTENTION_MEASURES when the runs were made
_ATTENTION_MEASURES = ("shares of the read-out token's last-layer attention on the image (mean over heads, "
                       "renormalised over the image patches), not of all its attention")
# the development-seed rule, written before any ablation result
_DEV_RULE = ("written before any ablation result: the measure is the mean success on the four training tasks on "
             "the development seeds (eval seed 1, 20 episodes per task, 80 episodes per run); clean labels stay "
             "unless executed labels beat them on that head by at least 0.10; a shift of 4 pixels stays unless the "
             "better alternative beats it by at least 0.10 (the standard error of the difference of two 80-episode "
             "rates near 0.5 is about 0.08)")
# nb5_vla.BASELINES' words when the baselines ran
_SEES_TARGET_STATE = ("sees PickPlace's state, which is relative to the task: the hand position and gripper "
                      "opening, the instructed cube's position, the instructed zone's centre and the other two "
                      "cubes' positions, plus one-hots of the instructed colours. The simulator has already worked "
                      "out which cube and which zone the instruction means, so this policy never has to ground a "
                      "colour word.")
_SEES_FULL_STATE = ("sees the hand position and gripper opening, all three cubes' positions in a fixed colour "
                    "order (red, green, blue), both zones' centres in a fixed colour order (yellow, purple) and "
                    "one-hots of the instructed cube and zone colours. Like the image model it must work out which "
                    "cube and zone the words mean, but it is given their exact positions instead of having to find "
                    "them in pixels.")
_BASELINE_POLICY = ("a single-step MLP (3 x 256, ReLU) on state features, mean-squared error on the expert's clean "
                    "actions, 20,000 Adam steps (lr 1e-3, cosine), batch 256 (run_baseline)")
_ADDED_NOTE = ("added after the run from logs and development files; the weights, the config and every earlier "
               "metric are as the training script wrote them")
_FLOW_DEV_S4_SOURCE = (f"{_GPU_SESSION}/scratch/nb5_flow_dev_expert_s4.pt (sha256 "
                       "9c217956565a83006668df89df8345dfcb8a7ea022a9bdba682d29dab3207ca8), written by the run's "
                       "own evaluation: `python tools/train/nb5_vla.py --head flow --demos 2400 --device cuda "
                       "--threads 4 --workers 1 --eval-seed 1 --force --out "
                       f"{_GPU_SESSION}/scratch/nb5_flow_dev_expert_s4.pt` on GPU 1 (build 0d23d23 (training "
                       "code), 8b86612 (writing rule P5-R12), 2026-11-01); log "
                       f"{_GPU_SESSION}/scratch/runs/nb5_flow_dev_expert_s4.out")
# the same in both files
_BASELINES_FINAL_SEEDS = {
    "target-state": {
        2400: {
            "demonstrations": 2400, "labels": "expert", "sees": _SEES_TARGET_STATE, "final_loss": 0.0063,
            "per_task": _per_task(1.0, 0.75, 1.0, 1.0, 1.0, 1.0), "success": 1.0, "held_out_success": 0.875,
            "eval_seed": 0, "eval_seed_kind": "final", "episodes_per_task": 20, "device": "cpu", "threads": 4,
            "policy": _BASELINE_POLICY,
            "source": (f"{_GPU_SESSION}/scratch/runs/baselines_final_2400.out, printed by `python "
                       "tools/train/nb5_vla.py --baseline --eval-seed 0 --demos 2400 --threads 4 --device cpu` "
                       "(build 0d23d23 (training code), 8b86612 (writing rule P5-R12), 2026-11-01)"),
        },
        600: {
            "demonstrations": 600, "labels": "expert", "sees": _SEES_TARGET_STATE, "final_loss": 0.0026,
            "per_task": _per_task(1.0, 0.5, 1.0, 1.0, 1.0, 1.0), "success": 1.0, "held_out_success": 0.75,
            "eval_seed": 0, "eval_seed_kind": "final", "episodes_per_task": 20, "device": "cpu", "threads": 4,
            "policy": _BASELINE_POLICY,
            "source": (f"{_GPU_SESSION}/scratch/runs/baselines_final_600.out, printed by `python "
                       "tools/train/nb5_vla.py --baseline --eval-seed 0 --demos 600 --threads 4 --device cpu` "
                       "(build 0d23d23 (training code), 8b86612 (writing rule P5-R12), 2026-11-01)"),
        },
    },
    "full-state": {
        2400: {
            "demonstrations": 2400, "labels": "expert", "sees": _SEES_FULL_STATE, "final_loss": 0.0083,
            "per_task": _per_task(1.0, 0.0, 1.0, 0.95, 0.0, 1.0), "success": 0.9875, "held_out_success": 0.0,
            "eval_seed": 0, "eval_seed_kind": "final", "episodes_per_task": 20, "device": "cpu", "threads": 4,
            "policy": _BASELINE_POLICY,
            "source": (f"{_GPU_SESSION}/scratch/runs/baselines_final_2400.out, printed by `python "
                       "tools/train/nb5_vla.py --baseline --eval-seed 0 --demos 2400 --threads 4 --device cpu` "
                       "(build 0d23d23 (training code), 8b86612 (writing rule P5-R12), 2026-11-01)"),
        },
        600: {
            "demonstrations": 600, "labels": "expert", "sees": _SEES_FULL_STATE, "final_loss": 0.005,
            "per_task": _per_task(0.6, 0.0, 0.6, 0.55, 0.0, 0.45), "success": 0.55, "held_out_success": 0.0,
            "eval_seed": 0, "eval_seed_kind": "final", "episodes_per_task": 20, "device": "cpu", "threads": 4,
            "policy": _BASELINE_POLICY,
            "source": (f"{_GPU_SESSION}/scratch/runs/baselines_final_600.out, printed by `python "
                       "tools/train/nb5_vla.py --baseline --eval-seed 0 --demos 600 --threads 4 --device cpu` "
                       "(build 0d23d23 (training code), 8b86612 (writing rule P5-R12), 2026-11-01)"),
        },
    },
}
# the same in both files
_INFERENCE_MEASURED_ON = {
    "cpu": ("the build machine's CPU, an AMD Ryzen Threadripper 3970X, with 1 thread and a batch of 1; the load "
            "average at the time is stored with each time (a busy machine is slower); a learner's laptop will "
            "differ"),
    "cuda": ("the build machine's GPU, an NVIDIA GeForce RTX 3090 (GPU 1, PCI 4B:00.0), with a batch of 1 from a "
             "process of 1 CPU thread; a learner's GPU will differ"),
}
# loss curves: means of 100 steps
_FLOW_DEV_S4_CURVE = [
    1.3081606471538543, 0.7565996924042702, 0.45495086193084716, 0.39573798447847364, 0.35013158738613126,
    0.3120445288717747, 0.2834599144756794, 0.2677516356110573, 0.2543590943515301, 0.24653211817145348,
    0.24139724299311638, 0.23948632806539535, 0.2279745814204216, 0.2273302875459194, 0.2241553993523121,
    0.21906986236572265, 0.21791908532381057, 0.21094578966498376, 0.21204919531941413, 0.20869659796357154,
    0.2051496337354183, 0.2045509523153305, 0.20300945699214934, 0.20061536237597466, 0.1983912481367588,
    0.20129221931099892, 0.19846381574869157, 0.19526458129286767, 0.19838759198784828, 0.18623167365789414,
    0.19386934086680413, 0.19611969456076622, 0.1907534897327423, 0.19103725671768187, 0.18633267238736154,
    0.1837715272605419, 0.18531349286437035, 0.183000545501709, 0.1811136583983898, 0.18316740155220032,
    0.1821298636496067, 0.1779634790122509, 0.17730417370796203, 0.17496967643499375, 0.17434568978846074,
    0.1781458966434002, 0.1763444162905216, 0.1772427636384964, 0.17427172914147376, 0.17767273291945457,
    0.1706279818713665, 0.19248817294836043, 0.18075732558965682, 0.17573316812515258, 0.17612598285079004,
    0.1717335295677185, 0.17292527750134468, 0.17127452909946442, 0.1689377811551094, 0.1671772563457489,
    0.1664177331328392, 0.1679193875193596, 0.16658227548003196, 0.1689566069841385, 0.16604995012283325,
    0.16819262102246285, 0.16379299879074097, 0.16528729423880578, 0.16741985499858855, 0.16253141641616822,
    0.16576723307371138, 0.16513269275426865, 0.16736048959195615, 0.1607184252142906, 0.16315369710326194,
    0.16456008732318878, 0.16176416203379632, 0.16322159081697463, 0.16027295872569083, 0.16206408150494098,
    0.16030779980123044, 0.1595204085111618, 0.15712227426469327, 0.15837843291461468, 0.16014630183577538,
    0.15511820271611212, 0.15803812056779862, 0.15352892652153968, 0.15740177534520627, 0.15833986051380633,
    0.15920721501111984, 0.15613651499152184, 0.15562391310930251, 0.15479413956403731, 0.15627485774457456,
    0.15606544502079486, 0.1522122600674629, 0.1543515521287918, 0.15472534507513047, 0.15189498618245126,
    0.15427043482661248, 0.15490488365292548, 0.15065812788903712, 0.15264146380126475, 0.15192497581243514,
    0.14938631817698478, 0.151388004347682, 0.15385233104228974, 0.1524607430398464, 0.15006874606013298,
    0.1482616987079382, 0.14914953738451003, 0.14931641303002835, 0.14765034146606923, 0.14834980733692646,
    0.14732894092798232, 0.14946671217679977, 0.14852607369422913, 0.14621561616659165, 0.1477067132294178,
    0.14733642265200614, 0.14646678134799004, 0.14443700574338436, 0.1460439335554838, 0.14802095487713815,
    0.14387582920491696, 0.14348660975694658, 0.14406945161521434, 0.14410017117857932, 0.14337480150163173,
    0.14445554181933404, 0.145034731477499, 0.14074441306293012, 0.14168600127100944, 0.14435648910701274,
    0.1439042182266712, 0.1434922567754984, 0.14162938199937344, 0.14112574443221093, 0.14229663483798505,
    0.13857642941176893, 0.13922359988093377, 0.14250934325158596, 0.1426672737300396, 0.14215169131755828,
    0.13990016743540765, 0.13749677166342736, 0.14061935938894748, 0.1415530314296484, 0.13955978728830815,
    0.13981631830334662, 0.13733176849782466, 0.13842442154884338, 0.13718324556946754, 0.13918023981153965,
    0.13458268247544766, 0.13768744342029093, 0.1387082616984844, 0.1338381529599428, 0.138346641510725,
    0.13626687496900558, 0.13789921768009664, 0.13783771269023418, 0.13528232425451278, 0.13647093549370765,
    0.1320806297659874, 0.13808385223150255, 0.13617794774472713, 0.13515435524284838, 0.13461906120181083,
    0.13392428770661355, 0.13368212610483168, 0.1333068984746933, 0.13384847439825534, 0.1331839057058096,
    0.13383322224020958, 0.13271140336990356, 0.13167190060019493, 0.13231882810592652, 0.13432178601622582,
    0.131777024269104, 0.13282698355615138, 0.13259449183940888, 0.12948734007775783, 0.13287691235542298,
    0.13173469908535482, 0.13285343863070012, 0.12896158993244172, 0.12995922796428203, 0.1324274730682373,
    0.12772685833275318, 0.12922035589814185, 0.13073324874043465, 0.13091628059744834, 0.13084552831947804,
    0.12792439602315425, 0.1281289714574814, 0.12864125229418277, 0.13192281775176526, 0.12819762796163559,
    0.12932993412017824, 0.12822945468127728, 0.13212411403656005, 0.12831904619932175, 0.12885382637381554,
    0.12725462079048155, 0.13083927847445012, 0.12855450615286826, 0.12915947854518892, 0.12999204315245153,
    0.12716405801475048, 0.1292773349583149, 0.12691613011062144, 0.12807332508265973, 0.1265694197267294,
    0.12960134640336038, 0.12555932983756066, 0.1292744491994381, 0.12818973287940025, 0.12875394999980927,
    0.12811604171991348, 0.12474542059004307, 0.12616752713918686, 0.1278349579870701, 0.12875653602182865,
    0.1283040289580822, 0.12724260434508325, 0.12615857556462287, 0.12708412833511828, 0.12600930243730546,
    0.1269592871516943, 0.12703666299581529, 0.1267300982028246, 0.12976102150976657, 0.12690041087567805,
    0.12634569846093655, 0.12829940356314182, 0.12585098668932915, 0.12350901909172535, 0.12686825066804885,
]
_FLOW_DEV_EXECUTED_S4_CURVE = [
    1.3134409761428834, 0.7689873081445694, 0.4749119064211845, 0.41462297350168226, 0.3772802659869194,
    0.3362546345591545, 0.3092144146561623, 0.2980710406601429, 0.2881305381655693, 0.28292655646800996,
    0.2748789657652378, 0.2755664749443531, 0.26555825665593147, 0.2628617963194847, 0.2609637634456158,
    0.2523557390272617, 0.25546701818704604, 0.2471820133924484, 0.24843893006443976, 0.24614866688847542,
    0.24498650476336478, 0.24492364913225173, 0.24271467357873916, 0.2507359823584557, 0.23804024294018744,
    0.23521475493907928, 0.23595455750823022, 0.23218424141407012, 0.23698175951838493, 0.22504883125424385,
    0.22785255327820778, 0.2347712215781212, 0.22974299296736717, 0.2334945882856846, 0.2326623895764351,
    0.22541931197047232, 0.2262409844994545, 0.22246063232421875, 0.22038561910390853, 0.2201821780204773,
    0.22015655249357224, 0.21606831520795822, 0.2185383777320385, 0.2164698839187622, 0.21315331339836122,
    0.21900788679718972, 0.2169748556613922, 0.21569893807172774, 0.2150930780172348, 0.21797599792480468,
    0.2110046873986721, 0.21441538080573083, 0.2144670431315899, 0.21367284744977952, 0.2170170482993126,
    0.21063834875822068, 0.21369479969143867, 0.20999212741851805, 0.209918000549078, 0.20806022703647614,
    0.20775110512971878, 0.20666080161929132, 0.20552950412034987, 0.20949510499835014, 0.20637781858444215,
    0.20910515174269675, 0.2026667983829975, 0.20701177716255187, 0.2089828969538212, 0.20285230442881585,
    0.20509033754467965, 0.20779195189476013, 0.2075459285080433, 0.19955752968788146, 0.20260649368166925,
    0.2028841979801655, 0.20010904848575592, 0.20383334800601005, 0.20068864688277244, 0.20328099578619002,
    0.2005874463915825, 0.19734484121203422, 0.19735440149903297, 0.19787762105464934, 0.20278677046298982,
    0.195944554656744, 0.19719337150454522, 0.194749403744936, 0.198054281771183, 0.19931300044059752,
    0.2019786562025547, 0.19831022545695304, 0.19484538689255715, 0.1949482727050781, 0.19701963111758233,
    0.19776364609599115, 0.1944590003788471, 0.19572614058852195, 0.196050456315279, 0.19446044206619262,
    0.19584629252552987, 0.1965519058704376, 0.19192849949002266, 0.19391839683055878, 0.1926303231716156,
    0.18926728680729865, 0.1922622311115265, 0.19245077311992645, 0.19328365862369537, 0.19142276644706727,
    0.18813084959983825, 0.1912481264770031, 0.19082684561610222, 0.1882642214000225, 0.18868573561310767,
    0.18830730631947518, 0.1907276926934719, 0.18911064386367799, 0.18538199007511139, 0.18835293263196945,
    0.18907204777002334, 0.1879023116827011, 0.18545391917228699, 0.18846008241176604, 0.18790949940681456,
    0.18510036990046502, 0.18534957483410835, 0.1845763175189495, 0.1851268717646599, 0.18568537041544914,
    0.1867137086391449, 0.18526732802391052, 0.18053493455052375, 0.18245278522372246, 0.18488498747348786,
    0.18540263757109643, 0.18540782421827318, 0.1832234600186348, 0.1821182246506214, 0.18343310847878455,
    0.17991591908037663, 0.18185592509806156, 0.1835880134999752, 0.18334945738315583, 0.18304151877760888,
    0.18139395207166673, 0.18117695569992065, 0.1824845127761364, 0.18292452335357667, 0.18155004009604453,
    0.17951697677373887, 0.17940142408013343, 0.18053835406899452, 0.17756116941571234, 0.1810227145254612,
    0.17714576303958893, 0.1795483161509037, 0.17932459145784377, 0.17543372690677642, 0.18085168898105622,
    0.17861403927206992, 0.17891150295734407, 0.17913309156894683, 0.17757666125893593, 0.17822344616055488,
    0.17407491728663443, 0.17914870962500573, 0.1787969934940338, 0.17620924085378648, 0.17560179755091668,
    0.1755453959107399, 0.17468146681785585, 0.17433083191514015, 0.17322208851575852, 0.17507990315556526,
    0.17562520131468773, 0.1747302819788456, 0.17280468955636025, 0.17397394441068173, 0.17705446481704712,
    0.17173652246594429, 0.17593562304973603, 0.17509111553430556, 0.17005056172609329, 0.17408619686961174,
    0.17329890698194503, 0.17543731905519963, 0.17011528804898263, 0.1726912273466587, 0.17509989216923713,
    0.17028721451759338, 0.1713506956398487, 0.17320371121168138, 0.17337471082806588, 0.17351695969700814,
    0.16945394039154052, 0.1697971534729004, 0.17017259664833545, 0.17336626946926117, 0.17049476012587547,
    0.17242825508117676, 0.1702940694987774, 0.1752556385099888, 0.16883228436112405, 0.17051578901708125,
    0.1684785844385624, 0.1747754280269146, 0.17072414875030517, 0.1705992704629898, 0.17166118428111077,
    0.16826343029737473, 0.17344485893845557, 0.16931850373744964, 0.1693706652522087, 0.1675751794874668,
    0.17139796778559685, 0.1669554169476032, 0.1697290435433388, 0.17113207012414933, 0.17114057406783104,
    0.1702057911455631, 0.16653817966580392, 0.16801659345626832, 0.169369508177042, 0.17042865842580796,
    0.1716076008975506, 0.16926669880747794, 0.16980790793895723, 0.16918190613389014, 0.16816437512636184,
    0.16913840599358082, 0.16863323748111725, 0.1697886748611927, 0.17112836971879006, 0.1689602814614773,
    0.16768785879015924, 0.17077097214758397, 0.1681547325849533, 0.16582066670060158, 0.16875993922352792,
]
_FLOW_DEV_S0_CURVE = [
    1.3105722963809967, 0.7593614077568054, 0.4583444544672966, 0.3925799340009689, 0.3479807499051094,
    0.3093612030148506, 0.28657859727740287, 0.26160600036382675, 0.2533274309337139, 0.24994429886341096,
    0.2388419008255005, 0.2346944357454777, 0.22997117429971695, 0.224799944460392, 0.2260311833024025,
    0.2184862193465233, 0.21676649451255797, 0.2145053941011429, 0.21136050567030906, 0.20672154039144516,
    0.20868185460567473, 0.20503812551498413, 0.20747312396764755, 0.19775331094861032, 0.19971735432744026,
    0.20093874603509904, 0.19661353647708893, 0.1934308587014675, 0.19543041110038759, 0.1860038398206234,
    0.18964275404810904, 0.19702042162418365, 0.19214625000953675, 0.19041259229183197, 0.18607053577899932,
    0.18470741614699362, 0.18550193831324577, 0.18202962070703507, 0.18632887452840804, 0.18099335789680482,
    0.18219829544425012, 0.1793220591545105, 0.17816682964563368, 0.18083203956484795, 0.17764319956302643,
    0.17780333280563354, 0.17850146308541298, 0.17840988367795943, 0.1756003813445568, 0.17855217695236206,
    0.1749642373621464, 0.17322080537676812, 0.17276299834251405, 0.17154381662607193, 0.17049251198768617,
    0.17002819150686263, 0.17167170509696006, 0.17174075901508332, 0.16978162989020348, 0.16828357949852943,
    0.16654591590166093, 0.16720391049981118, 0.16991695031523704, 0.16827721819281577, 0.1649845001101494,
    0.16877501979470252, 0.16225396171212197, 0.16718018934130668, 0.16634270623326303, 0.16432927086949348,
    0.16281009390950202, 0.16595643192529677, 0.16733905106782912, 0.16124677211046218, 0.16413063898682595,
    0.16156812503933907, 0.16501687809824944, 0.16223134219646454, 0.16209494292736054, 0.1639116522669792,
    0.16213716819882393, 0.15739669919013977, 0.15820069126784803, 0.15678965345025062, 0.16166772738099097,
    0.15748148076236249, 0.15739728316664695, 0.1563144026696682, 0.15511996410787104, 0.15733847655355931,
    0.1576409188657999, 0.15980195939540864, 0.15678554110229015, 0.1531286845356226, 0.15712596744298934,
    0.1569663120061159, 0.1531176209449768, 0.1543244294822216, 0.153850402161479, 0.15158477403223514,
    0.1546476723253727, 0.1512304126471281, 0.15139805823564528, 0.15320378474891186, 0.1487444606423378,
    0.14939843006432058, 0.1500209917128086, 0.15060564018785955, 0.14914180785417558, 0.14784326642751694,
    0.14728690356016158, 0.1492355427145958, 0.1498986178636551, 0.14848190642893314, 0.14952325038611888,
    0.14637385554611682, 0.14734070889651776, 0.1465616698563099, 0.14428852543234824, 0.14657816156744957,
    0.1484173598140478, 0.14528405278921128, 0.14536422573029995, 0.148449722006917, 0.14473193787038327,
    0.1439279742538929, 0.144216917604208, 0.1459649159759283, 0.14501794993877412, 0.14115123182535172,
    0.1413423116505146, 0.14269663117825984, 0.14425395540893077, 0.14332853741943835, 0.1411319561302662,
    0.14460943304002286, 0.14299454368650913, 0.14242427326738835, 0.14019264847040178, 0.1421624468266964,
    0.1386784465610981, 0.14124621085822583, 0.14148140229284764, 0.14044788092374802, 0.1416288451105356,
    0.13895668476819992, 0.1410736533254385, 0.13714590445160865, 0.14163225293159484, 0.13975299768149851,
    0.13854688428342343, 0.13506781853735447, 0.13649126328527927, 0.13894951678812503, 0.13769575983285903,
    0.1369716777652502, 0.14012068830430507, 0.1349830599874258, 0.13523428060114384, 0.13719679832458495,
    0.13609974026679994, 0.1352026591449976, 0.13586553305387497, 0.1358924689143896, 0.1365116039663553,
    0.13659315139055253, 0.1358795355260372, 0.1363588972389698, 0.13478801622986794, 0.13414203561842442,
    0.1329010932892561, 0.13270855635404588, 0.1322250784933567, 0.13336696103215218, 0.13433457382023334,
    0.13396494306623935, 0.1328152384608984, 0.13377471551299094, 0.13295451030135155, 0.13238301172852515,
    0.13289165280759335, 0.13031835436820985, 0.1319481375813484, 0.13035048872232438, 0.13143481262028217,
    0.13323694176971912, 0.1301351047307253, 0.1307388310879469, 0.12951448641717433, 0.13224131546914578,
    0.12899699449539184, 0.13149956807494165, 0.12831519529223442, 0.12934130914509295, 0.12925867527723311,
    0.12916226908564568, 0.1295821952074766, 0.12846846126019953, 0.13192242458462716, 0.12938561327755452,
    0.12787778235971928, 0.1303200674802065, 0.13116916343569757, 0.1301244981586933, 0.12670354329049588,
    0.12747396647930145, 0.1290297357738018, 0.12888014033436776, 0.12899212054908277, 0.1275384896248579,
    0.1275585549324751, 0.13072220668196677, 0.1299525900185108, 0.12736351139843463, 0.12796655498445034,
    0.12912991717457772, 0.12767441302537919, 0.12730570614337922, 0.12778594449162484, 0.12927684538066386,
    0.12689513772726058, 0.12651869416236877, 0.12662950828671454, 0.12707801036536692, 0.12591663077473642,
    0.12782791070640087, 0.12705817133188246, 0.1272585564851761, 0.12842176012694836, 0.12867030166089535,
    0.1264134480059147, 0.12937720119953156, 0.1261581815779209, 0.12908602386713028, 0.1266673046350479,
    0.12821718901395798, 0.12837712593376638, 0.12658305637538433, 0.12493333183228969, 0.12529341727495194,
]
# also the shipped flow file's own loss_curve: its training is bit-identical to this development run's
_FLOW_S1_CURVE = [
    1.3081512999534608, 0.7566443920135498, 0.4552026867866516, 0.39375382274389265, 0.3525028592348099,
    0.31137470170855525, 0.28070387572050093, 0.2682155703008175, 0.2529577085375786, 0.24727647632360458,
    0.2433783942461014, 0.23844862088561058, 0.2268192431330681, 0.22740457937121392, 0.22440408185124397,
    0.21758447989821433, 0.2163103000819683, 0.21073406875133516, 0.21173857793211937, 0.20831068992614746,
    0.2064348341524601, 0.20578148633241652, 0.20376545816659927, 0.20205704882740974, 0.1978411790728569,
    0.19647018238902092, 0.19635714784264566, 0.19465337991714476, 0.1939602793753147, 0.1847463534772396,
    0.18759627744555474, 0.1848266242444515, 0.17410691648721696, 0.17147575974464416, 0.1657635985314846,
    0.16188957825303077, 0.1603262849152088, 0.1588116517663002, 0.15656951375305653, 0.15485282644629478,
    0.15432331532239915, 0.15102459259331227, 0.149237093180418, 0.14831444144248962, 0.14632116243243218,
    0.15053504429757594, 0.14853987611830236, 0.14258862242102624, 0.13166861295700072, 0.13505419537425042,
    0.12485177114605904, 0.12884939834475517, 0.12716664031147956, 0.12583853125572206, 0.12713197864592074,
    0.12437694489955903, 0.12425260983407498, 0.1224326515942812, 0.12130621150135994, 0.12054964363574981,
    0.11761103197932243, 0.12334293626248836, 0.11947010762989521, 0.12048553764820098, 0.1189037675410509,
    0.12061389155685902, 0.11713307209312916, 0.11891178339719773, 0.12017398111522198, 0.11131878584623336,
    0.12029161870479584, 0.11762721732258796, 0.1179450236260891, 0.11297658190131188, 0.11316123053431511,
    0.11494571261107922, 0.11032498560845852, 0.11321161538362504, 0.11293708212673664, 0.11318997763097287,
    0.11420978762209416, 0.11069578148424625, 0.10913011342287064, 0.11010367348790169, 0.1125336652994156,
    0.10771416448056698, 0.10710505940020085, 0.10728617675602437, 0.10753230094909667, 0.11013040468096733,
    0.11042288608849049, 0.10905304506421089, 0.10809309877455235, 0.1072330992668867, 0.1076302084326744,
    0.10863527618348598, 0.10307952299714089, 0.1072059603780508, 0.1057276776432991, 0.10278629727661609,
    0.10486633278429508, 0.1058509411662817, 0.10292600147426129, 0.1058742842078209, 0.10140575282275677,
    0.1004872451722622, 0.10144392795860767, 0.10381237275898457, 0.10102499507367611, 0.09857121005654335,
    0.09720314368605613, 0.09958041839301586, 0.10514584966003895, 0.10007672980427743, 0.09870236359536648,
    0.09802447393536567, 0.10014630630612373, 0.09886869572103024, 0.09412459429353476, 0.09619098462164402,
    0.09855970904231072, 0.09573228232562542, 0.09380657121539115, 0.09281823605298996, 0.095688456594944,
    0.09263279356062412, 0.09268910422921181, 0.09265937432646751, 0.09255932748317719, 0.09123360373079777,
    0.09135093115270138, 0.09304542995989323, 0.09057416200637818, 0.0925981667637825, 0.09355760987848044,
    0.09057911641895772, 0.09167623374611139, 0.08955212887376547, 0.08836797412484884, 0.08976815909147262,
    0.08647729136049748, 0.08783734288066626, 0.0892016488313675, 0.08860754206776619, 0.08731392860412597,
    0.08725608080625534, 0.086320291608572, 0.08765205100178719, 0.0884194865077734, 0.0886270734295249,
    0.08528060037642718, 0.08509056743234396, 0.08566704005002976, 0.08464239440858363, 0.08504202321171761,
    0.08287353105843068, 0.08490846406668424, 0.08392504759132863, 0.08219250034540891, 0.08312320832163095,
    0.08400251671671867, 0.08262220405042171, 0.0825341796875, 0.08121645081788302, 0.08215618576854468,
    0.07967828210443258, 0.08302326913923025, 0.08228723973035812, 0.07945037484169007, 0.08110593289136886,
    0.08040624052286148, 0.07973537638783455, 0.07888999253511429, 0.07869307328015566, 0.07752874877303839,
    0.07910051986575127, 0.07905730657279492, 0.07778420459479093, 0.0774235038459301, 0.0794666551053524,
    0.0778995594009757, 0.07769310358911753, 0.07853023041039706, 0.07590816795825958, 0.0784603900834918,
    0.0767160764336586, 0.07761682078242302, 0.07485814712941646, 0.07534863088279962, 0.07737365376204253,
    0.07274431489408016, 0.07434444658458234, 0.07450917456299067, 0.0754363514855504, 0.07486443389207124,
    0.07307894114404917, 0.07279507637023926, 0.07406821008771658, 0.07645247366279363, 0.0727122388407588,
    0.07330150745809078, 0.07253384802490473, 0.07743757799267768, 0.07297468587756156, 0.07264406416565179,
    0.07209860369563102, 0.07417084343731403, 0.07299214422702789, 0.07306081637740135, 0.07288526877760887,
    0.07129763673990965, 0.07361275058239698, 0.07318778961896896, 0.07218205284327268, 0.07097084570676088,
    0.07263023886829614, 0.0706877139210701, 0.07161934662610292, 0.0711706218123436, 0.07109832793474197,
    0.07235178541392089, 0.07029003560543061, 0.07037268914282321, 0.07206149026751518, 0.07130080502480268,
    0.0728391771018505, 0.07120816186070442, 0.07088253628462553, 0.07087018810212613, 0.0716934546455741,
    0.07109505146741867, 0.07198845885694027, 0.07046877522021532, 0.07247823525220155, 0.0707867781817913,
    0.07043317954987288, 0.07159804854542016, 0.07049804277718068, 0.0687129421904683, 0.07015405006706715,
]
# every 100 steps from step 100 to 12,100
_CPU_SHIFT4_LOSS = [
    1.3085, 0.7548, 0.4598, 0.3986, 0.3431, 0.2988, 0.2747, 0.2624, 0.2533, 0.2434, 0.24, 0.2359, 0.2305, 0.2237,
    0.2211, 0.2176, 0.2133, 0.2099, 0.2071, 0.2093, 0.2059, 0.2079, 0.2023, 0.2044, 0.201, 0.1954, 0.1963, 0.195,
    0.1941, 0.1894, 0.1923, 0.1901, 0.1901, 0.1912, 0.1854, 0.1869, 0.1822, 0.1823, 0.1805, 0.176, 0.1695, 0.1674,
    0.1577, 0.1592, 0.1613, 0.1591, 0.1512, 0.1519, 0.1526, 0.1505, 0.1476, 0.149, 0.1476, 0.1459, 0.1475, 0.1463,
    0.1394, 0.1435, 0.1415, 0.1397, 0.1398, 0.1424, 0.1391, 0.1386, 0.1392, 0.1374, 0.1334, 0.1354, 0.1356, 0.1345,
    0.1364, 0.1324, 0.132, 0.1296, 0.1292, 0.1293, 0.1321, 0.1296, 0.1281, 0.1255, 0.1243, 0.1277, 0.1241, 0.1264,
    0.1225, 0.1164, 0.1159, 0.115, 0.1137, 0.1127, 0.107, 0.1068, 0.1101, 0.1078, 0.1052, 0.1068, 0.1088, 0.1066,
    0.1035, 0.1056, 0.1031, 0.104, 0.1027, 0.1046, 0.1025, 0.1023, 0.1035, 0.1039, 0.1029, 0.1015, 0.1019, 0.0971,
    0.0999, 0.0985, 0.0997, 0.0978, 0.0994, 0.1003, 0.0979, 0.0991, 0.097,
]
# also the earlier final token run's (shift 4): its training is bit-identical to this development run's
_TOKENS_DEV_S4_CURVE = [
    3.3965456438064576, 2.3166468858718874, 1.3686802411079406, 1.0523001319169998, 0.969676411151886,
    0.9103253382444382, 0.868120864033699, 0.8540132856369018, 0.8276561129093171, 0.82050816655159,
    0.8039130645990372, 0.7880416548252106, 0.778835671544075, 0.7658195859193802, 0.7626321589946747,
    0.7566304707527161, 0.7482190829515457, 0.7484092044830323, 0.732826693058014, 0.7356987535953522,
    0.7333636730909348, 0.7294415593147278, 0.7208812892436981, 0.7208765441179276, 0.7195694088935852,
    0.71498051404953, 0.7137310546636582, 0.7072644358873368, 0.7066244226694107, 0.6979626107215882,
    0.6979390949010849, 0.6911968189477921, 0.6923837566375732, 0.6905081832408905, 0.689886703491211,
    0.6805667334794998, 0.679224601984024, 0.6775421118736267, 0.6732926970720291, 0.6736088526248932,
    0.6729669171571732, 0.6679499667882919, 0.6610432279109955, 0.6566118532419205, 0.6561518633365631,
    0.6546271014213562, 0.6491047763824462, 0.6451812148094177, 0.6580669248104095, 0.6425181055068969,
    0.6394647699594498, 0.6330516850948333, 0.6278851842880249, 0.6269316965341568, 0.6212361913919449,
    0.621672295331955, 0.6171630328893661, 0.6154320108890533, 0.6073910570144654, 0.6099366748332977,
    0.6027710199356079, 0.5985540097951889, 0.5924754345417023, 0.5876689267158508, 0.5871026676893234,
    0.5833038824796677, 0.5812172359228134, 0.574729562997818, 0.5684049880504608, 0.5663561457395554,
    0.5610408407449722, 0.559521141052246, 0.554737669825554, 0.5494520252943039, 0.5452224087715148,
    0.5474473369121552, 0.5421651521325112, 0.5333383172750473, 0.5268474489450454, 0.5223504030704498,
    0.523007929623127, 0.5149728125333786, 0.5126817336678505, 0.5104504829645157, 0.5037676081061363,
    0.4992397657036781, 0.5000949361920357, 0.4908488616347313, 0.4855726659297943, 0.482708123922348,
    0.4784702402353287, 0.47311255425214765, 0.46949029743671417, 0.46742274254560473, 0.4622745716571808,
    0.4578927579522133, 0.45460505813360214, 0.45236017167568204, 0.44613712668418887, 0.4409722962975502,
    0.4365338110923767, 0.43475748419761656, 0.4267865186929703, 0.42680082768201827, 0.4198678955435753,
    0.41673736810684203, 0.4121215769648552, 0.4065133634209633, 0.4055993774533272, 0.40173656433820726,
    0.3950360506772995, 0.3946754151582718, 0.3872063234448433, 0.3851717987656593, 0.38174515813589094,
    0.3795454540848732, 0.3793365490436554, 0.3723504054546356, 0.3699642729759216, 0.36758039057254793,
    0.36440486937761307, 0.35993767440319063, 0.3572623157501221, 0.35616746366024016, 0.35211081713438036,
    0.34937327951192854, 0.34605754524469373, 0.3459466305375099, 0.34302679628133775, 0.34345885276794436,
    0.3388518214225769, 0.33663915425539015, 0.3310039708018303, 0.32961841553449633, 0.3277978777885437,
    0.3243273630738258, 0.32127106964588165, 0.32221327543258665, 0.3194547453522682, 0.31535457104444503,
    0.3126650464534759, 0.3096292632818222, 0.3083685994148254, 0.3072243133187294, 0.3051246598362923,
    0.30262385308742523, 0.30201577305793764, 0.3001740372180939, 0.29850761234760287, 0.29620770215988157,
    0.2929966205358505, 0.29050980299711227, 0.2887056365609169, 0.28638911098241804, 0.28528414756059645,
    0.28142121016979216, 0.2810413828492165, 0.2793591094017029, 0.2775234118103981, 0.2759472405910492,
    0.2720250229537487, 0.272270038574934, 0.2696247182786465, 0.2694240029156208, 0.2647519195079803,
    0.26545868307352066, 0.2642465431988239, 0.2634470000863075, 0.2604768413305283, 0.25928615003824235,
    0.2577919439971447, 0.2572398592531681, 0.25311715349555014, 0.2544780945777893, 0.25099643900990487,
    0.249464640468359, 0.25003856599330904, 0.24856615990400313, 0.24711311027407645, 0.24663047268986701,
    0.24605179265141486, 0.24282675370573997, 0.24174097090959548, 0.2413631109893322, 0.2412071157991886,
    0.23819650277495386, 0.23668111622333526, 0.23459288597106934, 0.2356363493204117, 0.2327587313950062,
    0.2324724979698658, 0.23080067709088326, 0.2309295517206192, 0.22960892483592032, 0.227885679602623,
    0.22831338062882423, 0.22747595176100732, 0.22662792921066285, 0.22579183846712111, 0.22425976663827896,
    0.2230296978354454, 0.22310097739100457, 0.22171087071299553, 0.22191807389259338, 0.2197830457985401,
    0.21864817157387734, 0.22000882029533386, 0.21784972563385963, 0.21894161462783812, 0.21730153501033783,
    0.2177508579194546, 0.21669576838612556, 0.2168223299086094, 0.21690557450056075, 0.21526231601834298,
    0.21474077433347702, 0.21471185609698296, 0.21492649719119072, 0.21495787039399147, 0.2137823298573494,
    0.21458806931972504, 0.21348184913396837, 0.21319623053073883, 0.21329796090722083, 0.2135080587863922,
    0.21304478019475936, 0.21295711427927017, 0.21246928676962853, 0.21103111028671265, 0.21135446146130563,
    0.21144191682338714, 0.21092915281653404, 0.21068401455879213, 0.211744614392519, 0.21138016536831855,
    0.21135592430830002, 0.21210531428456306, 0.2114039219915867, 0.21186263158917426, 0.21227027028799056,
]
_TOKENS_DEV_EXECUTED_S4_CURVE = [
    3.4090122628211974, 2.6452273440361025, 2.1550289618968965, 1.808545092344284, 1.7358711552619934,
    1.6882675433158874, 1.6474256336688995, 1.6507180964946746, 1.6359992682933808, 1.6245824253559114,
    1.5950350522994996, 1.5991665041446685, 1.5810242807865142, 1.5627844691276551, 1.5750314855575562,
    1.5741473424434662, 1.567294498682022, 1.5589563190937041, 1.5440658843517303, 1.5401027846336364,
    1.549440839290619, 1.5489094948768616, 1.5383658194541932, 1.5437297093868256, 1.5295460259914397,
    1.541258783340454, 1.5365821921825409, 1.5244526541233063, 1.5212425625324248, 1.5184523832798005,
    1.4990752005577088, 1.5108789455890657, 1.5098293805122376, 1.4985630857944487, 1.5073369228839875,
    1.4982569861412047, 1.5049472975730895, 1.4980658042430877, 1.4907135915756227, 1.4910674810409545,
    1.4937386548519134, 1.4763887894153596, 1.4885487163066864, 1.4838814568519592, 1.4757061970233918,
    1.4684314775466918, 1.465162593126297, 1.4567262136936188, 1.4565670013427734, 1.4466611289978026,
    1.444306070804596, 1.4210909748077392, 1.4400839161872865, 1.4332616996765137, 1.4265886056423187,
    1.4128518152236937, 1.4214651155471802, 1.415503489971161, 1.39294065117836, 1.3982310593128204,
    1.3852524781227111, 1.3766416668891908, 1.3708848214149476, 1.3625260782241821, 1.3527611243724822,
    1.3476046347618102, 1.3363509678840637, 1.334664831161499, 1.321628509759903, 1.3211977326869964,
    1.2875716233253478, 1.300168857574463, 1.2831530904769897, 1.2704013061523438, 1.2667906963825226,
    1.247348724603653, 1.244838832616806, 1.2283099806308746, 1.2242331683635712, 1.20265367269516, 1.194674807190895,
    1.180168467760086, 1.182470930814743, 1.1747452569007875, 1.1566757333278657, 1.1524871408939361,
    1.138478080034256, 1.129411045908928, 1.1155408185720443, 1.102352482676506, 1.1039704126119614,
    1.0963039159774781, 1.0662613004446029, 1.0711962336301804, 1.0583891117572783, 1.061722503900528,
    1.0474448937177658, 1.0370290929079056, 1.029137628674507, 1.0279802972078322, 1.005223348736763,
    0.996595983505249, 0.9925126630067825, 0.9812076061964035, 0.9734133851528167, 0.9708700060844422,
    0.9566377741098404, 0.9451562887430192, 0.9513539052009583, 0.9397789698839187, 0.9259460192918777,
    0.9341977590322494, 0.909011681675911, 0.924248285293579, 0.9066949933767319, 0.8891625720262527,
    0.8923603981733322, 0.8787103646993637, 0.8775491869449615, 0.8630156940221787, 0.868920372724533,
    0.8547298884391785, 0.8541437262296676, 0.8493901067972183, 0.8413404631614685, 0.8344112467765809,
    0.8313107752799987, 0.816284852027893, 0.8216086935997009, 0.8103616338968277, 0.8092124789953232,
    0.794932091832161, 0.7980340451002121, 0.7798064780235291, 0.7834293901920318, 0.7780969476699829,
    0.7648876637220383, 0.7668568211793899, 0.7638715493679047, 0.7610050266981125, 0.7510036993026733,
    0.7500952857732773, 0.7459753119945526, 0.7392365783452988, 0.7313483345508576, 0.7274480921030044,
    0.7234051007032395, 0.7096776127815246, 0.7173284554481506, 0.7152225065231324, 0.6999557375907898,
    0.6980854445695877, 0.6938359320163727, 0.6839783847332, 0.684777039885521, 0.6824843263626099, 0.67433986723423,
    0.6726135206222534, 0.6725477713346482, 0.661815168261528, 0.6539350777864457, 0.6615384232997894,
    0.6517604845762253, 0.6538516592979431, 0.6522161889076233, 0.6455662447214127, 0.6298890167474747,
    0.634300947189331, 0.6365580135583877, 0.6270946305990219, 0.6253320962190628, 0.6247213643789291,
    0.6256202381849288, 0.608750547170639, 0.6114308875799179, 0.6173851424455643, 0.6083008742332459,
    0.6067175048589707, 0.5999901181459427, 0.6020831030607223, 0.5919219744205475, 0.5962050539255143,
    0.5922984957695008, 0.595619381070137, 0.5885515654087067, 0.5906581908464432, 0.5833081910014153,
    0.5797305059432983, 0.5861757242679596, 0.5792934763431549, 0.5764549160003662, 0.5764927282929421,
    0.5696054995059967, 0.564571128487587, 0.56667624771595, 0.5671127822995186, 0.5614936998486519,
    0.5648996204137802, 0.5463974863290787, 0.5543592655658722, 0.5556557190418243, 0.5538363516330719,
    0.554139795601368, 0.5527515318989754, 0.5530720448493958, 0.5492039921879769, 0.5449428683519364,
    0.5448066392540931, 0.5421976792812347, 0.5443920210003853, 0.5472490394115448, 0.5434739837050437,
    0.5459224146604538, 0.538631466627121, 0.5334203517436982, 0.5359075817465783, 0.5419435837864875,
    0.5302568238973617, 0.5377396187186241, 0.531754447221756, 0.5331945624947548, 0.5301261323690415,
    0.5392437306046486, 0.5294537433981895, 0.5275424647331238, 0.5363866898417473, 0.5335137212276458,
    0.5348881676793098, 0.5351018810272217, 0.5355981057882309, 0.5308659452199936, 0.5292434707283974,
    0.5374482569098472, 0.53088004976511, 0.5290667948126793, 0.529926330447197, 0.5300626879930497,
    0.5347293919324875, 0.534626812338829, 0.5291265344619751,
]
# also the shipped token file's own loss_curve: its training is bit-identical to this development run's
_TOKENS_S1_CURVE = [
    3.3965511870384217, 2.3152220785617827, 1.3601712048053742, 1.0502542889118194, 0.9670833265781402,
    0.9074252355098724, 0.8676250219345093, 0.8490663808584213, 0.8281261992454528, 0.8176506400108338,
    0.8051652747392655, 0.7939322161674499, 0.7858773326873779, 0.7631882727146149, 0.7635203635692597,
    0.7562812948226929, 0.7521410179138184, 0.7479766076803207, 0.7339753293991089, 0.736101068854332,
    0.732157074213028, 0.7270553356409073, 0.7195374214649201, 0.7218899989128112, 0.7192073851823807,
    0.7150347810983658, 0.7118965917825699, 0.7074304550886155, 0.7062969356775284, 0.7002386355400085,
    0.6987124931812286, 0.6924620419740677, 0.6935026651620865, 0.690456536412239, 0.6941616475582123,
    0.6794134277105331, 0.6755489218235016, 0.6761458957195282, 0.6693128472566605, 0.6656085872650146,
    0.6642892861366272, 0.6581257098913192, 0.6492358297109604, 0.6456685620546341, 0.6427965289354325,
    0.638733417391777, 0.6305440795421601, 0.6271393501758575, 0.6288883721828461, 0.6265370237827301,
    0.6220076376199722, 0.6105185204744339, 0.6071011090278625, 0.6065200138092041, 0.5998027855157853,
    0.5945650511980056, 0.5921196973323822, 0.5862821024656296, 0.5788305240869522, 0.5783612716197968,
    0.573404341340065, 0.5667535442113877, 0.5580052477121353, 0.552653386592865, 0.550814762711525,
    0.5478175455331802, 0.5427609980106354, 0.537981316447258, 0.528829565346241, 0.5240074130892753,
    0.5208970004320145, 0.5201021027565003, 0.5097207915782929, 0.5091571202874183, 0.499505934715271,
    0.5005312332510948, 0.4930048778653145, 0.4844465681910515, 0.4777812337875366, 0.47455043137073516,
    0.4701767185330391, 0.4651509329676628, 0.4629165309667587, 0.4593138247728348, 0.4535929414629936,
    0.44883390128612516, 0.44369970113039015, 0.4394550544023514, 0.43307180136442186, 0.42876517415046694,
    0.4240303605794907, 0.41876021325588225, 0.41373709410429, 0.4096436408162117, 0.40466310411691664,
    0.4008538955450058, 0.39784556269645693, 0.39538475483655927, 0.39130866169929507, 0.3829805290699005,
    0.3796151223778725, 0.37847256183624267, 0.3739439943432808, 0.37254330545663833, 0.36615440875291827,
    0.36425870209932326, 0.3582198742032051, 0.3530879417061806, 0.3499444109201431, 0.3479072618484497,
    0.34458560138940814, 0.33795369893312455, 0.33311977714300156, 0.3298216435313225, 0.33078081399202347,
    0.32487488597631453, 0.32351160496473313, 0.31698628395795825, 0.31458744645118714, 0.31157320976257324,
    0.30922645270824434, 0.3033403053879738, 0.29814232409000396, 0.2976810455322266, 0.29194098711013794,
    0.2891253772377968, 0.28792197570204736, 0.2863570249080658, 0.2822780528664589, 0.27976221531629564,
    0.27610266029834746, 0.27409285366535185, 0.2694799415767193, 0.26439397171139717, 0.2639405973255634,
    0.2601377773284912, 0.2552258223295212, 0.2560239872336388, 0.25183904975652693, 0.24715436398983,
    0.2465653635561466, 0.2417616529762745, 0.2411392731964588, 0.24027801245450975, 0.23713218301534653,
    0.2342851261794567, 0.23232366189360618, 0.22971152365207673, 0.22893919199705123, 0.22596533715724945,
    0.22263324663043021, 0.22002821967005728, 0.2182331021130085, 0.21541859343647957, 0.21195378705859183,
    0.21079230010509492, 0.2085191486775875, 0.20640599101781845, 0.2048106722533703, 0.20531820997595787,
    0.19827021434903144, 0.19951361209154128, 0.19587426915764808, 0.19407005473971367, 0.1912878030538559,
    0.1908828969299793, 0.19150232270359993, 0.18869461432099344, 0.18604778707027436, 0.18616917580366135,
    0.18429912596940995, 0.18179392531514169, 0.1802364195883274, 0.1808033548295498, 0.1768650957942009,
    0.17401669889688492, 0.17397797077894211, 0.17354047149419785, 0.17277294054627418, 0.1720172482728958,
    0.1704015003144741, 0.16741971895098687, 0.16683072373270988, 0.16466060370206834, 0.16645975932478904,
    0.16190869614481926, 0.16151987433433532, 0.15988433182239534, 0.1602267587184906, 0.15714013010263442,
    0.1567506457865238, 0.15590926066040992, 0.15428859114646912, 0.15372262343764306, 0.15265056863427162,
    0.1530550652742386, 0.15217229768633841, 0.1508760768175125, 0.14956491753458978, 0.14812792733311653,
    0.14786197274923324, 0.14588899955153464, 0.14595512598752974, 0.14576049089431764, 0.14502943612635136,
    0.14406262695789337, 0.14373204350471497, 0.1429265444725752, 0.14260696299374104, 0.14183167174458503,
    0.141413187161088, 0.1410316637158394, 0.14051340356469155, 0.1404478510469198, 0.13769769445061683,
    0.13970816940069197, 0.13844164505600928, 0.1387914849817753, 0.13884975992143153, 0.13789439387619495,
    0.13783530429005622, 0.1372476600855589, 0.13773416377604009, 0.13734510466456412, 0.1372289104759693,
    0.13773192286491395, 0.1367288562655449, 0.13652444310486317, 0.1363946109265089, 0.1354450061917305,
    0.13574552454054356, 0.13615522235631944, 0.13415951743721963, 0.13512956596910952, 0.13580426894128322,
    0.1358585961163044, 0.13609605379402637, 0.13549712248146534, 0.1360864272713661, 0.13529299065470696,
]

# ---- the CPU re-evaluation of the two shipped files (2026-11-01, after Part 19's live check)
# The stored success rates were evaluated on the build machine's GPU, and a learner evaluates on a CPU or MPS. A CPU
# session re-evaluated both shipped models on the CPU with the protocol of the stored numbers, on the final and the
# development seeds and, for the token head, on the layouts of Part 19's live check (its worktree's
# scratch/vla-cpu-eval-report.md; every number below is from a result file there, named with its SHA-256). Its keys:
# evaluation_device (where the stored rates were evaluated, with the GPU's float32 settings), cpu_reevaluation (the
# CPU's rates on both seed sets, against the stored ones), layout_dependence (token head only: its rate on three
# ranges of layouts) and cpu_check_added (which keys it added to which weights). nb5.py tinyvla_<head> --record wrote
# them into the shipped files after the GPU session's keys.

_CPU_SESSION = "/home/mario/workdir/robotics101/.claude/worktrees/agent-aaf1d6dfff0cb8029"
_CPU_REPORT = f"{_CPU_SESSION}/scratch/vla-cpu-eval-report.md"
_CPU_DRIVER = f"{_CPU_SESSION}/scratch/cpu-eval/eval_cpu.py"
_CPU_PROTOCOL = ("the stored numbers' protocol on the CPU: nb5_vla.set_determinism(True), torch.set_num_threads(4), "
                 "load_vla(the shipped file, 'cpu'), then nb5_vla.evaluate_parallel(model, 20, [task], eval_seed, "
                 "cpu, deterministic=True, workers=1) for each of the six tasks (with one worker that is "
                 "evaluate_vla task by task in one process, as in the GPU run, which had --workers 1) and "
                 "attention_on_cubes(model, TRAIN_TASKS, 50, eval_seed): the calls of `python "
                 "tools/train/nb5_vla.py --evaluate <file> --device cpu --threads 4 --workers 1 --eval-seed K`, by "
                 f"{_CPU_DRIVER}, which also records every episode (outcome, planned chunks, the token head's logit "
                 "margins) through hooks that only read outputs")
_CPU_MACHINE = {"device": "cpu", "machine": "the build machine's CPU, an AMD Ryzen Threadripper 3970X", "threads": 4,
                "workers": 1, "deterministic": True, "torch": "2.14.1+cu130", "mujoco": "3.15.0",
                "renderer": "MuJoCo EGL on Mesa llvmpipe (software rendering), as in the GPU session",
                "protocol": _CPU_PROTOCOL}
_CPU_TEST = ("two-sided Fisher exact test of the CPU's successes against the stored GPU ones, per task (20 against "
             "20) and pooled (80 against 80, 40 against 40): p = 1.000 in every comparison")


def _training(*rates):
    """{instruction: success rate} of the four training tasks, in the files' order."""
    return dict(zip([_INSTRUCTIONS[i] for i in (0, 2, 3, 5)], rates))


def _cpu_source(name, sha256, command):
    """Where a CPU-session result comes from: its file with the SHA-256, the command that wrote it, the report."""
    return (f"{_CPU_SESSION}/scratch/cpu-eval/{name} (sha256 {sha256}), written by `python "
            f"scratch/cpu-eval/eval_cpu.py {command}` with CUDA_VISIBLE_DEVICES= (no GPU) at code 7f6d127 "
            f"(2026-11-01); report {_CPU_REPORT}")


# the same in both files
_EVALUATION_DEVICE = {
    "device": "cuda",
    "gpu": "the build machine's GPU, an NVIDIA GeForce RTX 3090 (GPU 1, PCI 4B:00.0)",
    "evaluated_there": ("every TinyVLA evaluation in this file: per_task, success, held_out_success, "
                        "attention_on_image, each run of development_ablations and (token file) earlier_final_runs; "
                        "baselines_final_seeds ran on the CPU (their own device key)"),
    "float32": {"cudnn_allow_tf32": True, "cuda_matmul_allow_tf32": False, "autocast": False},
    "tf32_convolutions": [2, 3, 4],
    "note": ("PyTorch's defaults, which nothing in r101/ or tools/train/ changes: cuDNN may run float32 convolutions "
             "in TF32 (10 mantissa bits) on an Ampere GPU, matrix products stay float32, and the evaluation runs "
             "without autocast. Which convolutions ran in TF32 was not logged but inferred: rounding the inputs and "
             "weights of the stem's convolutions 2, 3 and 4 (not the first, which has 3 input channels) to TF32 on "
             "the CPU brings the attention shares 10-14 times closer to the stored ones than plain float32 (largest "
             "relative gap 1.3e-6 against 1.9e-5 for the flow head, 1.4e-5 against 1.4e-4 for the token head), "
             "the closest of all 16 subsets. A CPU or MPS evaluates in float32 throughout, so its numbers may "
             "differ where a decision is nearly tied (cpu_reevaluation)"),
    "source": ("the code (r101/learn/vla.py, tools/train/nb5_vla.py), torch's defaults, and "
               f"{_CPU_SESSION}/scratch/cpu-eval/attention_tf32_layers.log, written by `python "
               "scratch/cpu-eval/attention_tf32_layers.py` on the CPU (2026-11-01; with attention_fingerprint.log "
               f"and attention_calibrate.log beside it); report {_CPU_REPORT}"),
}
_CPU_REEVALUATION = {
    "tinyvla_flow": {
        **_CPU_MACHINE,
        "final_seeds": {
            "per_task": _per_task(1.0, 0.1, 1.0, 1.0, 0.2, 1.0), "success": 1.0,
            "held_out_success": 0.15000000000000002, "episodes_per_task": 20, "eval_seed": 0,
            "eval_seed_kind": "final",
            "attention_on_image": {"named": 0.04857180242834147, "other": 0.04360804093448678,
                                   "uniform": 0.05277777820825577, "scenes": 50},
            "compared_with": "per_task, success and held_out_success: the stored GPU evaluation of the same weights",
            "tasks_that_differ": {},
            "source": _cpu_source("flow_cpu.json", "c30b1ece323c363c1ccd955f92ab33fae7e48210cbf08d420bbf1385ba2370ff",
                                  "flow scratch/cpu-eval/flow_cpu.json"),
        },
        "development_seeds": {
            "per_task": _per_task(0.95, 0.0, 0.95, 1.0, 0.2, 0.9), "success": 0.95, "held_out_success": 0.1,
            "episodes_per_task": 20, "eval_seed": 1, "eval_seed_kind": "development",
            "attention_on_image": {"named": 0.04569807945517823, "other": 0.041117958433460444,
                                   "uniform": 0.05018518567085266, "scenes": 50},
            "compared_with": ("development_ablations['runs']['nb5_flow_dev_expert_s1']: the same weights (74/74 "
                              "tensors bit-identical) on the GPU"),
            "tasks_that_differ": {},
            "source": _cpu_source("flow_cpu_dev.json",
                                  "076768b684b9b49e91c41795e35398bdea4e50cfcb0404cfa5002d200149d39e",
                                  "flow scratch/cpu-eval/flow_cpu_dev.json --eval-seed 1"),
        },
        "verdict": ("on the CPU every per-task rate equals the stored GPU one, on the final and the development seeds "
                    "(240 episodes); the flow head draws its noise from a CPU generator on every device and has no "
                    "argmax that a small float difference could tip"),
        "test": _CPU_TEST,
    },
    "tinyvla_tokens": {
        **_CPU_MACHINE,
        "final_seeds": {
            "per_task": _per_task(0.95, 0.0, 0.85, 0.95, 0.25, 0.9), "success": 0.9125, "held_out_success": 0.125,
            "episodes_per_task": 20, "eval_seed": 0, "eval_seed_kind": "final",
            "attention_on_image": {"named": 0.13923336977632061, "other": 0.08278803474672713,
                                   "uniform": 0.05277777820825577, "scenes": 50},
            "compared_with": "per_task, success and held_out_success: the stored GPU evaluation of the same weights",
            "tasks_that_differ": {"put the red cube in the yellow zone": {"cpu_successes": 19, "stored_successes": 18,
                                                                          "episodes": 20}},
            "why": ("greedy decoding of action tokens: where the two largest logits are nearly tied, the GPU's TF32 "
                    "convolutions (evaluation_device) can choose the other token, and the closed loop turns that "
                    "into another episode. The CPU with TF32 rounding in the stem's convolutions 2-4 (gpu_like) gives "
                    "every stored per-task rate exactly; its one outcome that differs from this run is red -> "
                    "yellow, episode 10, where two logits are 0.00057 apart"),
            "gpu_like": {
                "tf32_convolutions": [2, 3, 4],
                "per_task": _per_task(0.9, 0.0, 0.85, 0.95, 0.25, 0.9), "success": 0.9, "held_out_success": 0.125,
                "attention_on_image": {"named": 0.13922277270103223, "other": 0.08278514862331576},
                "episodes": 120, "episodes_whose_chunks_differ": 7,
                "outcomes_that_differ": [{
                    "instruction": "put the red cube in the yellow zone", "episode": 10, "seed": 2147483658,
                    "cpu": "success after 80 steps", "gpu_like": "time limit (200 steps)", "first_differing_plan": 11,
                    "smallest_logit_margin_there": {"cpu": 0.0005702972412109375, "gpu_like": 0.0014772415161132812},
                }],
                "note": ("an emulation of the GPU's arithmetic, not a GPU run: it reproduces the stored per-task "
                         "rates, not necessarily every GPU episode"),
                "source": _cpu_source("tokens_gpulike.json",
                                      "198ed3a1e388f4164d65538821d2c16a3161579c37ed2006cc711b7c46607c65",
                                      "tokens scratch/cpu-eval/tokens_gpulike.json --tf32-convs 2,3,4"),
            },
            "source": _cpu_source("tokens_cpu.json", "e7302813d9a5460896ad59c803cd17c55c664c5863eebc94556d9658e1ad97f5",
                                  "tokens scratch/cpu-eval/tokens_cpu.json"),
        },
        "development_seeds": {
            "per_task": _per_task(0.7, 0.1, 0.9, 0.75, 0.4, 0.95), "success": 0.825, "held_out_success": 0.25,
            "episodes_per_task": 20, "eval_seed": 1, "eval_seed_kind": "development",
            "attention_on_image": {"named": 0.10926570970514149, "other": 0.0634992800428904,
                                   "uniform": 0.05018518567085266, "scenes": 50},
            "compared_with": ("development_ablations['runs']['nb5_tokens_dev_expert_s1']: the same weights (72/72 "
                              "tensors bit-identical) on the GPU"),
            "tasks_that_differ": {},
            "source": _cpu_source("tokens_cpu_dev.json",
                                  "ff2e591820d09edc873418b40f9c17a10a8f2b710290b4c02496684728293d48",
                                  "tokens scratch/cpu-eval/tokens_cpu_dev.json --eval-seed 1"),
        },
        "logit_margins_final_seeds": {
            "measures": "the gap between the two largest logits of each decoded action token, on the CPU",
            "tokens": 115168, "median": 10.915, "below_0.01": 179, "below_0.001": 21, "below_0.0001": 4,
            "plans": 3599, "plans_with_a_token_below_0.001": 21,
        },
        "verdict": ("on the CPU the per-task rates equal the stored GPU ones on the development seeds and on five of "
                    "the six tasks of the final seeds; red -> yellow is 19 of 20 against 18 of 20: the counts differ "
                    "by one episode in 240"),
        "test": _CPU_TEST,
    },
}
_P19_LIVE = "Part 19's live check (VLA_FRESH + 100 + k, VLA_FRESH = EVAL_SEED_BASE + 19000)"
_LAYOUT_DEPENDENCE = {
    "measures": ("mean success on the four training tasks, 20 episodes per task (80 episodes), on the CPU "
                 "(cpu_reevaluation's protocol), on three ranges of fresh layouts that no demonstration uses; "
                 "episode k of every task uses the layout of the same seed"),
    "ranges": {
        "final": {
            "seeds": "2**31 + k for k = 0..19: the final evaluation seeds (eval seed 0)",
            "seed_first": 2147483648, "seed_last": 2147483667,
            "per_task": _training(0.95, 0.85, 0.95, 0.9), "successes": 73, "episodes": 80, "success": 0.9125,
            "stored_gpu_success": 0.9, "source": "cpu_reevaluation['final_seeds']",
        },
        "development": {
            "seeds": "2**31 + 1000 + k for k = 0..19: the development seeds (eval seed 1)",
            "seed_first": 2147484648, "seed_last": 2147484667,
            "per_task": _training(0.7, 0.9, 0.75, 0.95), "successes": 66, "episodes": 80, "success": 0.825,
            "stored_gpu_success": 0.825, "source": "cpu_reevaluation['development_seeds']",
        },
        "part19_live": {
            "seeds": f"2**31 + 19100 + k for k = 0..19: the range of {_P19_LIVE}",
            "seed_first": 2147502748, "seed_last": 2147502767,
            "how": "evaluate_vla(model, 20, [task], seed=19, seed_base=EVAL_SEED_BASE + 100) for each training task",
            "per_task": _training(0.9, 0.8, 0.8, 0.85), "successes": 67, "episodes": 80, "success": 0.8375,
            "source": _cpu_source("tokens_cpu_p19.json",
                                  "386c32a6768dec4204400d4a8443c1faa7698c9d29459f34ebf4e0de0e287c38",
                                  "tokens scratch/cpu-eval/tokens_cpu_p19.json --eval-seed 19 --seed-base-offset 100 "
                                  "--tasks train"),
        },
    },
    "pooled": {"successes": 206, "episodes": 240, "success": 0.8583333333333333},
    "ranges_differ": {"test": "chi-squared test of the three ranges' successes and failures",
                      "p": 0.22913504194203776, "final_against_development_fisher_p": 0.15894284535175107},
    "part19_live_layouts": [
        {"instruction": "put the red cube in the yellow zone", "seed": 2147502748, "success": True,
         "reason": "success", "steps": 60},
        {"instruction": "put the green cube in the yellow zone", "seed": 2147502749, "success": False,
         "reason": "time limit", "steps": 200},
        {"instruction": "put the green cube in the purple zone", "seed": 2147502750, "success": False,
         "reason": "time limit", "steps": 200},
        {"instruction": "put the blue cube in the purple zone", "seed": 2147502751, "success": False,
         "reason": "time limit", "steps": 200},
    ],
    "part19_live_layouts_note": ("the four episodes of Part 19's live check (task k on layout 2**31 + 19100 + k), as "
                                 "evaluate_vla ran them on the CPU: 1 of 4. The same four outcomes come out with TF32 "
                                 "rounding in the stem's convolutions 2-4 (the GPU's arithmetic, evaluation_device) "
                                 "and in all four, so they are not near-ties"),
    "hardest_layouts": {"seeds": [2147502749, 2147502750, 2147502751], "failures": 6, "episodes": 12,
                        "failures_on_the_other_17_layouts": 7, "episodes_on_the_other_17_layouts": 68},
    "one_or_fewer_of_four": {"at_the_stored_rate": 0.0037, "stored_rate": 0.9,
                             "at_the_pooled_rate": 0.01016433738425927, "pooled_rate": 0.8583333333333333,
                             "assumes": "independent episodes of one success rate"},
    "note": ("the same weights succeed on 0.91, 0.825 and 0.84 of three 80-episode samples of layouts: its rate "
             "depends on which layouts it meets, and the stored 0.900 is the highest of the three. Part 19's four "
             "live layouts include three of the hardest of their range"),
    "source": (f"cpu_reevaluation and {_CPU_SESSION}/scratch/cpu-eval/tokens_cpu_p19.json, tokens_gpulike_p19.json "
               "(sha256 8109a4e66dccfe5b51e4c800837b7c60de698344d89004d939443fc5c5409f3b; --tf32-convs 2,3,4) and "
               "tokens_tf32_p19.json (sha256 8190afe6037b3fd7b2a1af701a45512af1d9f0c8bffb4d082a8ecf4b481c9d63; "
               f"--tf32), written by eval_cpu.py as part19_live's source says; report {_CPU_REPORT}"),
}
_CPU_CHECK_KEYS = {"tinyvla_flow": ["evaluation_device", "cpu_reevaluation"],
                   "tinyvla_tokens": ["evaluation_device", "cpu_reevaluation", "layout_dependence"]}


def _cpu_check_added(name, file_sha256_before, weights_fingerprint):
    """Which keys the CPU session added to a shipped file, and the weights and file it added them to."""
    return {"by": ("the CPU session in the worktree agent-aaf1d6dfff0cb8029 (2026-11-01), through `python "
                   f"tools/train/nb5.py {name} --record`"),
            "ruling": "the controller's note: Part 19 prints what a file holds (accepted report, no TF32 change)",
            "keys": _CPU_CHECK_KEYS[name], "file_sha256_before": file_sha256_before,
            "weights_fingerprint": weights_fingerprint,
            "note": ("added after a CPU re-evaluation of the shipped weights; the weights, the config and every "
                     "earlier metric are unchanged")}


TINYVLA_RECORDED = {
    "tinyvla_flow": {
        "development_ablations": {
            "rule": _DEV_RULE, "decided": {"labels": "expert", "shift": 1},
            "why": ("labels: executed labels (0.000) do not beat clean ones (0.000) by 0.10; shift: shift 1 "
                    "(0.950) beats shift 4 (0.000) by more than 0.10, and shift 0 scored 0.000"),
            "runs": {
                "nb5_flow_dev_expert_s4": {
                    "labels": "expert", "shift": 4, "steps": 24000, "demonstrations": 2400, "frames": 167953,
                    "device": "cuda", "deterministic": True, "train_seconds": 1793.51398229599,
                    "final_loss": 0.1251886348798871, "loss_curve": _FLOW_DEV_S4_CURVE,
                    "per_task": _per_task(0.0, 0.0, 0.0, 0.0, 0.0, 0.0), "success": 0.0, "held_out_success": 0.0,
                    "episodes_per_task": 20, "eval_seed": 1, "eval_seed_kind": "development",
                    "inference": {
                        "cpu": {
                            "seconds": 0.020074405999821465, "threads": 1,
                            "load": [41.2412109375, 41.625, 37.923828125],
                        },
                        "cuda": {
                            "seconds": 0.010316149499885796, "threads": 1,
                            "load": [41.2412109375, 41.625, 37.923828125],
                        },
                    },
                    "eval_workers": 1, "forced": True,
                    "attention_on_image": {
                        "named": 0.052554492285707965, "other": 0.052267516035499284, "uniform": 0.05018518567085266,
                        "scenes": 50,
                        "share": _shares(
                            [0.05223429136094637, 0.053145471087191254, 0.051912276016082615],
                            [0.05217799745150842, 0.05290476459776983, 0.05155180027941242],
                            [0.052118983934633434, 0.05288252013269812, 0.05152003897819668],
                            [0.05235849384916946, 0.05335506668779999, 0.052196393051417544],
                        ),
                        "measures": _ATTENTION_MEASURES,
                    },
                    "when": "command 3, before the final runs", "source": _FLOW_DEV_S4_SOURCE,
                },
                "nb5_flow_dev_executed_s4": {
                    "labels": "executed", "shift": 4, "steps": 24000, "demonstrations": 2400, "frames": 167953,
                    "device": "cuda", "deterministic": True, "train_seconds": 1498.6930630207062,
                    "final_loss": 0.16729030296206474, "loss_curve": _FLOW_DEV_EXECUTED_S4_CURVE,
                    "per_task": _per_task(0.0, 0.0, 0.0, 0.0, 0.0, 0.0), "success": 0.0, "held_out_success": 0.0,
                    "episodes_per_task": 20, "eval_seed": 1, "eval_seed_kind": "development",
                    "inference": {
                        "cpu": {
                            "seconds": 0.014658615000371356, "threads": 1,
                            "load": [7.3359375, 10.0732421875, 16.92236328125],
                        },
                        "cuda": {
                            "seconds": 0.008674607000557444, "threads": 1,
                            "load": [7.3359375, 10.0732421875, 16.92236328125],
                        },
                    },
                    "eval_workers": 1, "forced": True,
                    "attention_on_image": {
                        "named": 0.04783193740149727, "other": 0.047536547761410475, "uniform": 0.05018518567085266,
                        "scenes": 50,
                        "share": _shares(
                            [0.04822058748686686, 0.04849627672228962, 0.04627072313451208],
                            [0.04828050377545878, 0.04850219999207184, 0.04627390674431808],
                            [0.04820976953487843, 0.04843982483725995, 0.04620026907650754],
                            [0.04815728688845411, 0.04840364621486515, 0.04616513728979044],
                        ),
                        "measures": _ATTENTION_MEASURES,
                    },
                    "when": "command 4, before the final runs",
                    "source": (f"{_GPU_SESSION}/scratch/nb5_flow_dev_executed_s4.pt (sha256 "
                               "a9d4a9c1bd88c7cda886720f751f1152fdacb76dc2e6db2d3612a8f38ee4787a), written by the "
                               "run's own evaluation: `python tools/train/nb5_vla.py --head flow --labels executed "
                               "--demos 2400 --device cuda --threads 4 --workers 1 --eval-seed 1 --force --out "
                               f"{_GPU_SESSION}/scratch/nb5_flow_dev_executed_s4.pt` on GPU 1 (build 0d23d23 "
                               "(training code), 8b86612 (writing rule P5-R12), 2026-11-01); log "
                               f"{_GPU_SESSION}/scratch/runs/nb5_flow_dev_executed_s4.out"),
                },
                "nb5_flow_dev_expert_s0": {
                    "labels": "expert", "shift": 0, "steps": 24000, "demonstrations": 2400, "frames": 167953,
                    "device": "cuda", "deterministic": True, "train_seconds": 907.1648921966553,
                    "final_loss": 0.12511337455362082, "loss_curve": _FLOW_DEV_S0_CURVE,
                    "per_task": _per_task(0.0, 0.0, 0.0, 0.0, 0.0, 0.0), "success": 0.0, "held_out_success": 0.0,
                    "episodes_per_task": 20, "eval_seed": 1, "eval_seed_kind": "development",
                    "inference": {
                        "cpu": {
                            "seconds": 0.01570292150017849, "threads": 1,
                            "load": [10.5478515625, 10.88525390625, 11.076171875],
                        },
                        "cuda": {
                            "seconds": 0.012647219500195206, "threads": 1,
                            "load": [10.5478515625, 10.88525390625, 11.076171875],
                        },
                    },
                    "eval_workers": 1, "forced": True,
                    "attention_on_image": {
                        "named": 0.03953974436444696, "other": 0.03907147588506632, "uniform": 0.05018518567085266,
                        "scenes": 50,
                        "share": _shares(
                            [0.03889288587379269, 0.041118289751466364, 0.03971212018223014],
                            [0.03771491983206943, 0.04001517762662843, 0.0385299036570359],
                            [0.03785990152391605, 0.04018464058754034, 0.03870747270411812],
                            [0.03834219818236306, 0.0405870012473315, 0.039066273369826376],
                        ),
                        "measures": _ATTENTION_MEASURES,
                    },
                    "when": "command 5, before the final runs",
                    "source": (f"{_GPU_SESSION}/scratch/nb5_flow_dev_expert_s0.pt (sha256 "
                               "9b057959678eddd0bdf83421a8b52a3ef8d8951371ed8e1d848bf5c822a56165), written by the "
                               "run's own evaluation: `python tools/train/nb5_vla.py --head flow --shift 0 --demos "
                               "2400 --device cuda --threads 4 --workers 1 --eval-seed 1 --force --out "
                               f"{_GPU_SESSION}/scratch/nb5_flow_dev_expert_s0.pt` on GPU 1 (build 0d23d23 "
                               "(training code), 8b86612 (writing rule P5-R12), 2026-11-01); log "
                               f"{_GPU_SESSION}/scratch/runs/nb5_flow_dev_expert_s0.out"),
                },
                "nb5_flow_dev_expert_s1": {
                    "labels": "expert", "shift": 1, "steps": 24000, "demonstrations": 2400, "frames": 167953,
                    "device": "cuda", "deterministic": True, "train_seconds": 1190.2182176113129,
                    "final_loss": 0.06943349612876773, "loss_curve": _FLOW_S1_CURVE,
                    "per_task": _per_task(0.95, 0.0, 0.95, 1.0, 0.2, 0.9), "success": 0.95, "held_out_success": 0.1,
                    "episodes_per_task": 20, "eval_seed": 1, "eval_seed_kind": "development",
                    "inference": {
                        "cpu": {
                            "seconds": 0.014847089499198773, "threads": 1,
                            "load": [4.4091796875, 7.888671875, 9.42138671875],
                        },
                        "cuda": {
                            "seconds": 0.014410042999770667, "threads": 1,
                            "load": [4.4091796875, 7.888671875, 9.42138671875],
                        },
                    },
                    "eval_workers": 1, "forced": False,
                    "attention_on_image": {
                        "named": 0.04569781218015123, "other": 0.04111772316900897, "uniform": 0.05018518567085266,
                        "scenes": 50,
                        "share": _shares(
                            [0.04707587312441319, 0.038749332597944885, 0.03803511260775849],
                            [0.0425173370167613, 0.04496738454326987, 0.04030408838298172],
                            [0.043751110264565796, 0.0470767522638198, 0.03827812077361159],
                            [0.043839560414198786, 0.04346712329424918, 0.04367123878910206],
                        ),
                        "measures": _ATTENTION_MEASURES,
                    },
                    "when": "command 5, before the final runs",
                    "source": (f"{_GPU_SESSION}/scratch/nb5_flow_dev_expert_s1.pt (sha256 "
                               "107749ba5477a2c83a97fc3b1cac25bf3a4a368a429a182c473fe340991f5419), written by the "
                               "run's own evaluation: `python tools/train/nb5_vla.py --head flow --shift 1 --demos "
                               "2400 --device cuda --threads 4 --workers 1 --eval-seed 1 --force --out "
                               f"{_GPU_SESSION}/scratch/nb5_flow_dev_expert_s1.pt` on GPU 1 (build 0d23d23 "
                               "(training code), 8b86612 (writing rule P5-R12), 2026-11-01); log "
                               f"{_GPU_SESSION}/scratch/runs/nb5_flow_dev_expert_s1.out"),
                },
            },
        },
        "run_dependence": {
            "note": ("Whether the flow head learns to use the image depended on the run. The GPU run at shift 4 "
                     "(development_ablations, nb5_flow_dev_expert_s4) stayed blind for all 24,000 steps: 0.000 on "
                     "the development seeds, attention spread evenly, actions almost unchanged when the image is "
                     "zeroed. The CPU run at shift 4 with the same seed and data left the loss plateau near step "
                     "4,000 as this model's run did (it was stopped by a reboot at step 12,100 and never "
                     "evaluated); so did the first implementer's shift-4 run at 600 demonstrations (0.45). One run "
                     "per setting cannot tell a better shift from a luckier run."),
            "gpu_shift4_run": {
                "run": "nb5_flow_dev_expert_s4", "success": 0.0, "held_out_success": 0.0, "eval_seed": 1,
                "eval_seed_kind": "development", "final_loss": 0.1251886348798871,
                "attention_on_image": {
                    "named": 0.052554492285707965, "other": 0.052267516035499284, "uniform": 0.05018518567085266,
                },
                "loss_curve": _FLOW_DEV_S4_CURVE, "source": _FLOW_DEV_S4_SOURCE,
            },
            "cpu_shift4_run": {
                "device": "cpu", "threads": 8, "code": "639b12c", "labels": "expert", "shift": 4,
                "demonstrations": 2400, "seed": 0, "steps_logged": 12100, "evaluated": False,
                "loss_steps": list(range(100, 12_101, 100)), "loss": _CPU_SHIFT4_LOSS,
                "source": ("/home/mario/workdir/robotics101/.worktrees/vla-run/scratch/runs/nb5_flow_final/train.log: "
                           "the loss printed every 100 steps (the mean of those 100); the run was cut off by a "
                           "host reboot after step 12,100 (2026-10-12)"),
            },
            "this_run": {"loss_curve": "metrics['loss_curve'] of this file (means of 100 steps)"},
            "image_dependence": {
                "measures": ("mean |change| of the actions (x, y, z, gripper) over 256 training frames when the "
                             "image is all zeros, or when the instruction names the next cube; and the mean "
                             "|action - clean label|, against predicting the mean label. No evaluation seed is "
                             "used."),
                "frames": 256,
                "frame_choice": "numpy default_rng(0).choice(rows, 256, replace=False)",
                "gpu_shift4_run": {
                    "error_per_action_number": [0.2127, 0.2103, 0.2701, 0.2025],
                    "error_of_the_mean_label": [0.2561, 0.18, 0.4627, 1.0],
                    "change_with_another_cube_named": [0.0156, 0.0153, 0.0111, 0.0058],
                    "change_with_the_image_zeroed": [0.0177, 0.0222, 0.0113, 0.0052],
                },
                "this_model": {
                    "error_per_action_number": [0.0613, 0.0554, 0.1665, 0.0527],
                    "error_of_the_mean_label": [0.2561, 0.18, 0.4627, 1.0],
                    "change_with_another_cube_named": [0.0461, 0.0395, 0.0386, 0.0213],
                    "change_with_the_image_zeroed": [0.2204, 0.2221, 0.2629, 0.2025],
                },
                "source": (f"{_GPU_SESSION}/scratch/runs/image_dependence_flow.json, written by `python "
                           "scratch/image_dependence.py ... nb5_flow_dev_expert_s4=... nb5_flow_final_gpu=...` on "
                           "the CPU (2026-11-01)"),
            },
        },
        "inference_measured_on": _INFERENCE_MEASURED_ON, "baselines_final_seeds": _BASELINES_FINAL_SEEDS,
        "metrics_added": {
            "by": "scratch/add_metrics.py in the worktree agent-ab8a96c07ef8b8afe (2026-11-01)",
            "ruling": "P5-R12 (and the controller's note: Part 19 prints every number from a file)",
            "keys": ["baselines_final_seeds", "development_ablations", "inference_measured_on", "run_dependence"],
            "file_sha256_before": "c73b722f9702d4c3eb82165285fbec08272b5f27395b2224441e3869fcf8bab4",
            "weights_fingerprint": "0ea0cb33a885a43d3672b666d1ba3abc865c0e8f6339a48af993c8fc9d327c9f",
            "note": _ADDED_NOTE,
        },
        "evaluation_device": _EVALUATION_DEVICE, "cpu_reevaluation": _CPU_REEVALUATION["tinyvla_flow"],
        "cpu_check_added": _cpu_check_added(
            "tinyvla_flow", "93386d672cf568e77d7caad0ebf9948452811aed85f81fad1eac96497434c10d",
            "0ea0cb33a885a43d3672b666d1ba3abc865c0e8f6339a48af993c8fc9d327c9f"),
    },
    "tinyvla_tokens": {
        "bar_ruling": {
            "bar": None, "means": "reported, not required",
            "ruling": ("P5-R12: the plan's threshold (at least one head at 0.6 on the training tasks) applies to "
                       "the pair and the flow head meets it; the token head ships as Part 19's comparison of "
                       "actions as words with actions as a flow, written by the final-seed evaluation whatever its "
                       "numbers"),
        },
        "earlier_final_runs": [
            {
                "per_task": _per_task(0.35, 0.0, 0.35, 0.4, 0.05, 0.25), "success": 0.3375, "held_out_success": 0.025,
                "attention_on_image": {
                    "named": 0.096, "other": 0.088, "uniform": 0.053, "scenes": 50,
                    "share": _shares(
                        [0.084, 0.091, 0.146],
                        [0.067, 0.118, 0.068],
                        [0.072, 0.088, 0.092],
                        [0.059, 0.112, 0.095],
                    ),
                    "share_order": ["red", "green", "blue"], "measures": _ATTENTION_MEASURES,
                },
                "inference": {
                    "cpu": {"seconds": 0.0746, "threads": 1, "load_1min": 35.0},
                    "cuda": {"seconds": 0.125, "threads": 1, "load_1min": 35.0},
                },
                "run": "nb5_tokens_final_gpu", "labels": "expert", "shift": 4, "steps": 24000, "demonstrations": 2400,
                "device": "cuda", "eval_seed": 0, "eval_seed_kind": "final", "episodes_per_task": 20,
                "final_loss": 0.21206645093858242, "loss_curve": _TOKENS_DEV_S4_CURVE,
                "train_seconds": 1569.9002957344055,
                "weights_fingerprint": "f1275c57ab17d49aafbd8b1f8dcc437a10850b8c0cf08d42ef61c7f017028ac8",
                "why_not_shipped": ("before P5-R12 each head had to reach 0.6 on the final seeds to be written; "
                                    "this run scored 0.338, so the script did not write it. P5-R12 then made the "
                                    "token head's bar 'reported, not required' and chose shift 1 by the "
                                    "development-seed rule; this file is the one final run at shift 1, written "
                                    "whatever its number. Both runs were evaluated on the same final seeds."),
                "source": (f"{_GPU_SESSION}/scratch/runs/nb5_tokens_final_gpu.out (the run's printed evaluation; "
                           "per-task rates exact for 20 episodes, attention shares to 3 decimals, times to 0.1 ms) "
                           f"and {_GPU_SESSION}/scratch/runs/nb5_tokens_final_gpu/model.pt (sha256 "
                           "aba711adf7d8bab66e6a8104573eaaf2b2c11e86b206cb4860ec53b5b4050d80; training metrics): "
                           "`python tools/train/nb5_vla.py --head tokens --demos 2400 --device cuda --threads 4 "
                           "--workers 1 --labels expert --shift 4` on GPU 1 (build 0d23d23, 2026-11-01)"),
            },
        ],
        "development_ablations": {
            "rule": _DEV_RULE, "decided": {"labels": "expert", "shift": 1},
            "why": ("labels: executed labels (0.100) do not beat clean ones (0.425); shift: shift 1 (0.825) beats "
                    "shift 4 (0.425) by more than 0.10 (measured after the shift-4 final run; P5-R12)"),
            "runs": {
                "nb5_tokens_dev_expert_s4": {
                    "labels": "expert", "shift": 4, "steps": 24000, "demonstrations": 2400, "frames": 167953,
                    "device": "cuda", "deterministic": True, "train_seconds": 1934.772222518921,
                    "final_loss": 0.21206645093858242, "loss_curve": _TOKENS_DEV_S4_CURVE,
                    "per_task": _per_task(0.3, 0.0, 0.45, 0.45, 0.0, 0.5), "success": 0.425, "held_out_success": 0.0,
                    "episodes_per_task": 20, "eval_seed": 1, "eval_seed_kind": "development",
                    "inference": {
                        "cpu": {
                            "seconds": 0.08999478599980648, "threads": 1,
                            "load": [32.921875, 33.9462890625, 34.80908203125],
                        },
                        "cuda": {
                            "seconds": 0.14369577150000623, "threads": 1,
                            "load": [32.287109375, 33.79736328125, 34.75634765625],
                        },
                    },
                    "eval_workers": 1, "forced": True,
                    "attention_on_image": {
                        "named": 0.08968896506758028, "other": 0.07891345957614249, "uniform": 0.05018518567085266,
                        "scenes": 50,
                        "share": _shares(
                            [0.04598355490088579, 0.09279831477761036, 0.11647038562659873],
                            [0.04617137668537907, 0.13674084288504673, 0.03959665617730934],
                            [0.07040829064499121, 0.10517294486635365, 0.09083744179952191],
                            [0.05003236914490117, 0.1249928417528281, 0.07085851761803497],
                        ),
                        "measures": _ATTENTION_MEASURES,
                    },
                    "when": "command 3, before the final runs",
                    "source": (f"{_GPU_SESSION}/scratch/nb5_tokens_dev_expert_s4.pt (sha256 "
                               "6087bcce0ad7b7d47114095b4d16adb2573a72a68ab664a20b445a393e12d81d), written by the "
                               "run's own evaluation: `python tools/train/nb5_vla.py --head tokens --demos 2400 "
                               "--device cuda --threads 4 --workers 1 --eval-seed 1 --force --out "
                               f"{_GPU_SESSION}/scratch/nb5_tokens_dev_expert_s4.pt` on GPU 1 (build 0d23d23 "
                               "(training code), 8b86612 (writing rule P5-R12), 2026-11-01); log "
                               f"{_GPU_SESSION}/scratch/runs/nb5_tokens_dev_expert_s4.out"),
                },
                "nb5_tokens_dev_executed_s4": {
                    "labels": "executed", "shift": 4, "steps": 24000, "demonstrations": 2400, "frames": 167953,
                    "device": "cuda", "deterministic": True, "train_seconds": 1532.8361876010895,
                    "final_loss": 0.5318766734004021, "loss_curve": _TOKENS_DEV_EXECUTED_S4_CURVE,
                    "per_task": _per_task(0.05, 0.05, 0.2, 0.1, 0.0, 0.05), "success": 0.09999999999999999,
                    "held_out_success": 0.025, "episodes_per_task": 20, "eval_seed": 1,
                    "eval_seed_kind": "development",
                    "inference": {
                        "cpu": {
                            "seconds": 0.0722881524998229, "threads": 1,
                            "load": [6.90478515625, 6.9716796875, 10.2958984375],
                        },
                        "cuda": {
                            "seconds": 0.1078690975000427, "threads": 1,
                            "load": [6.90478515625, 6.9716796875, 10.2958984375],
                        },
                    },
                    "eval_workers": 1, "forced": True,
                    "attention_on_image": {
                        "named": 0.031751209651702084, "other": 0.036844884888523666, "uniform": 0.05018518567085266,
                        "scenes": 50,
                        "share": _shares(
                            [0.03532151211402379, 0.02527071080112364, 0.04766471232869662],
                            [0.0342371295846533, 0.024065564386546612, 0.049580118065932766],
                            [0.030453886560280807, 0.023273989878362045, 0.04581364328623749],
                            [0.03675385555106914, 0.024985022930195555, 0.04434377222787589],
                        ),
                        "measures": _ATTENTION_MEASURES,
                    },
                    "when": "command 4, before the final runs",
                    "source": (f"{_GPU_SESSION}/scratch/nb5_tokens_dev_executed_s4.pt (sha256 "
                               "72ff7d11cc604871b142069be0513f29112116520c4d4ce5aee56919f40ef217), written by the "
                               "run's own evaluation: `python tools/train/nb5_vla.py --head tokens --labels "
                               "executed --demos 2400 --device cuda --threads 4 --workers 1 --eval-seed 1 --force "
                               f"--out {_GPU_SESSION}/scratch/nb5_tokens_dev_executed_s4.pt` on GPU 1 (build "
                               "0d23d23 (training code), 8b86612 (writing rule P5-R12), 2026-11-01); log "
                               f"{_GPU_SESSION}/scratch/runs/nb5_tokens_dev_executed_s4.out"),
                },
                "nb5_tokens_dev_expert_s1": {
                    "labels": "expert", "shift": 1, "steps": 24000, "demonstrations": 2400, "frames": 167953,
                    "device": "cuda", "deterministic": True, "train_seconds": 811.5490849018097,
                    "final_loss": 0.13568970896303653, "loss_curve": _TOKENS_S1_CURVE,
                    "per_task": _per_task(0.7, 0.1, 0.9, 0.75, 0.4, 0.95), "success": 0.825, "held_out_success": 0.25,
                    "episodes_per_task": 20, "eval_seed": 1, "eval_seed_kind": "development",
                    "inference": {
                        "cpu": {
                            "seconds": 0.10815033349990699, "threads": 1,
                            "load": [17.14111328125, 14.43212890625, 13.9501953125],
                        },
                        "cuda": {
                            "seconds": 0.1538772895000875, "threads": 1,
                            "load": [17.04931640625, 14.45849609375, 13.96142578125],
                        },
                    },
                    "eval_workers": 1, "forced": False,
                    "attention_on_image": {
                        "named": 0.10925795931689208, "other": 0.06349857938226933, "uniform": 0.05018518567085266,
                        "scenes": 50,
                        "share": _shares(
                            [0.11292656521254685, 0.08318785644951276, 0.08064730423211586],
                            [0.045948339291498996, 0.10642790611018427, 0.061877621734311106],
                            [0.040155594255338656, 0.10239545124932192, 0.06727145068362006],
                            [0.055486439651303954, 0.07341402876045322, 0.1152819146955153],
                        ),
                        "measures": _ATTENTION_MEASURES,
                    },
                    "when": ("after the shift-4 final run below; P5-R12 applied the same rule to the token head's "
                             "shift with it"),
                    "source": (f"{_GPU_SESSION}/scratch/nb5_tokens_dev_expert_s1.pt (sha256 "
                               "3cc7e7be161c4f970e859845823fc92797da6f567a2ea1b372e2c37545b0d41f), written by the "
                               "run's own evaluation: `python tools/train/nb5_vla.py --head tokens --shift 1 "
                               "--demos 2400 --device cuda --threads 4 --workers 1 --eval-seed 1 --force --out "
                               f"{_GPU_SESSION}/scratch/nb5_tokens_dev_expert_s1.pt` on GPU 1 (build 0d23d23 "
                               "(training code), 8b86612 (writing rule P5-R12), 2026-11-01); log "
                               f"{_GPU_SESSION}/scratch/runs/nb5_tokens_dev_expert_s1.out"),
                },
            },
        },
        "inference_measured_on": _INFERENCE_MEASURED_ON, "baselines_final_seeds": _BASELINES_FINAL_SEEDS,
        "metrics_added": {
            "by": "scratch/add_metrics.py in the worktree agent-ab8a96c07ef8b8afe (2026-11-01)",
            "ruling": "P5-R12 (and the controller's note: Part 19 prints every number from a file)",
            "keys": [
                "bar_ruling", "baselines_final_seeds", "development_ablations", "earlier_final_runs",
                "inference_measured_on",
            ],
            "file_sha256_before": "920b84ae01dbdc80b30c53de762de36201d0c983b66aa37f4542404bea628cdb",
            "weights_fingerprint": "4fcc79b5c976c9be5f59d1be2dd86c14d3e32c642dc23bda9a558d1f15433256",
            "note": _ADDED_NOTE,
        },
        "evaluation_device": _EVALUATION_DEVICE, "cpu_reevaluation": _CPU_REEVALUATION["tinyvla_tokens"],
        "layout_dependence": _LAYOUT_DEPENDENCE,
        "cpu_check_added": _cpu_check_added(
            "tinyvla_tokens", "205242cdc8c470f405acc9d87d75a61e83948aefa2778540bc211781c1780a84",
            "4fcc79b5c976c9be5f59d1be2dd86c14d3e32c642dc23bda9a558d1f15433256"),
    },
}

# What recorded_lines prints beside each recorded key: where its values come from
RECORDED_SOURCES = {
    "development_ablations": "the development-seed runs that chose the labels and the shift, run before the final "
                             "runs (P5-R9), with the rule written before any of them; each run's source: its "
                             "evaluation file or log",
    "run_dependence": "the flow head's blind shift-4 GPU run, the interrupted CPU run's loss log and a measurement of "
                      "how much the actions depend on the image; each block's source",
    "inference_measured_on": "what the shipped file's inference times were measured on (the build machine's CPU "
                             "and GPU); a build times its own model on its own machine",
    "baselines_final_seeds": "the state-based baselines on the final seeds, from their logs; each block's source",
    "bar_ruling": "ruling P5-R12: the token head's bar is reported, not required",
    "earlier_final_runs": "the token head's shift-4 final run on the same final seeds (0.338), from its log and "
                          "model file: its source",
    "metrics_added": "which keys the GPU session's add_metrics.py added to the shipped file, and the fingerprint of "
                     "the weights it added them to",
    "evaluation_device": "where the shipped file's success rates and attention were evaluated (the build machine's "
                         "GPU) and its float32 settings (cuDNN's TF32 on by default), from the code and the CPU "
                         "session's attention fingerprint",
    "cpu_reevaluation": "the shipped weights evaluated on the CPU with the stored numbers' protocol, on the final and "
                        "the development seeds, against the stored rates; each block's source",
    "layout_dependence": "the token head's training-task rate on the CPU on three ranges of layouts (final, "
                         "development, Part 19's live check) and Part 19's four live episodes; each block's source",
    "cpu_check_added": "which keys the CPU session added to the shipped file, and the fingerprint of the weights it "
                       "added them to",
}

# ------------------------------------------------------------------------------------------------------ registry

REGISTRY = {e.name: e for e in [
    Entry("tinyvla_flow", ("tinyvla_flow.pt",), "TinyVLA with the flow head (Part 19): mean success on the four "
          "training tasks, 20 episodes each on the final evaluation seeds; the two held-out tasks reported",
          [("success", ">=", vla.head_bar("flow"))], _tinyvla_entry("flow"), seed=0, threads=4,
          size_limit=VLA_SIZE_LIMIT, recorded=TINYVLA_RECORDED["tinyvla_flow"]),
    Entry("tinyvla_tokens", ("tinyvla_tokens.pt",), "TinyVLA with the token head (Part 19's comparison): the same "
          "measures; its bar is reported, not required (ruling P5-R12)", [], _tinyvla_entry("tokens"), seed=0,
          threads=4, size_limit=VLA_SIZE_LIMIT, bar="reported, not required",
          recorded=TINYVLA_RECORDED["tinyvla_tokens"]),
    Entry("latent_cartpole", ("latent_cartpole.pt",), "the latent world model (Part 20), on 100 held-out sequences "
          "at 5 latent steps: pixel error over repeating the last frame and over the no-dynamics ablation; the "
          "imagined pole's angle error over the better static guess, on the sequences whose pole turned",
          [*((key, "<=", limit) for key, limit in worldmodel.THRESHOLDS.items()),
           ("angle_sequences", ">=", worldmodel.MIN_ANGLE_SEQUENCES)], _train_latent_cartpole, seed=0),
    Entry("walker_track", ("walker_track.pt", "walker_reference.npz"), "the tracking walker and its reference "
          "motion (Part 21), over 100 episodes: tracking reward per step, forward speed over the reference's, and "
          "the share run to the time limit without a fall or losing the reference", _bars(walker.BARS),
          _train_walker_track, seed=walker.ENTRY["seed"], device="cpu", threads=1),
]}

if __name__ == "__main__":
    sys.exit(main())
