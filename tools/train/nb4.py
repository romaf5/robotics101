"""The training registry of notebook 4: every file in checkpoints/ that the notebook loads, and how to rebuild it.

    python tools/train/nb4.py                               list the entries
    python tools/train/nb4.py <name> [--fast] [--device D] [--seed S] [--out DIR] [--threads T]
    python tools/train/nb4.py all [...]                     rebuild every entry, in the registry's order
    python tools/train/nb4.py <name>|all --record [--out DIR] add recorded metrics to existing files; no training

Each entry names its output file, its metric, its thresholds and the function that trains it, which calls the same
r101.learn function the notebook shows. An entry prints its metrics and refuses to write a file that misses a
threshold, saying by how much. --seed defaults to the seed of the shipped file, --device to cpu (these small networks
train faster on a CPU than on a GPU), --threads to the entry's (2, the fastest of 1, 2 and 4 for a batched cart-pole
run; 1 for the walker entries, whose shipped files were trained on one thread), and --out to checkpoints/. --fast
shrinks every loop through r101.core.scaled (the walker entries: 20,000 steps and 4 evaluation episodes), skips the
thresholds and never writes into checkpoints/ (it writes only with --out elsewhere). A run is deterministic for a
seed, a device type, a thread count and a machine and library build. An entry's recorded metrics (Entry.recorded:
other training seeds' results, each with its source) are stored by every build; --record adds them to a file that
does not hold them yet.

Adding an entry (stage B): write its training function, which takes a Context and returns Built(config, metrics,
write), and append Entry(...) to REGISTRY below. tests/test_checkpoints.py then checks its file automatically.
"""
import argparse
import importlib.util
import json
import pathlib
import sys
import time
from dataclasses import dataclass
from typing import Callable

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402

import r101.core as core  # noqa: E402
from r101.learn import hub  # noqa: E402

# tools/train/nb4_walker.py, the walker entries' settings and training, loaded from its file: tools/train on sys.path
# would let this file shadow the notebook builder's package of the same name (tools/notebook_builder/nb4)
_walker_spec = importlib.util.spec_from_file_location("nb4_walker", ROOT / "tools" / "train" / "nb4_walker.py")
walker = importlib.util.module_from_spec(_walker_spec)
_walker_spec.loader.exec_module(walker)

MB = 1_000_000
SIZE_LIMIT = {".pt": 5 * MB, ".npz": 20 * MB}  # per file (Global Constraints)
TOTAL_LIMIT = 60 * MB  # all of the notebook's files together

# ----------------------------------------------------------------------------------------------- the mechanism


@dataclass
class Context:
    """What a training function gets: the seed, the device, whether this is a --fast run, and where files go."""
    seed: int
    device: str
    fast: bool
    out: pathlib.Path

    def find(self, name):
        """Path of a file this entry builds on: the file of that name in --out if there is one (written there by
        this run or left by an earlier one), else the shipped one in checkpoints/ (FileNotFoundError naming the
        rebuild command if it is missing)."""
        path = self.out / name
        return path if path.is_file() else hub.require(name)


@dataclass
class Built:
    """What a training function returns: the config and metrics to store, and write(path, config, metrics)."""
    config: dict
    metrics: dict
    write: Callable


@dataclass
class Entry:
    name: str
    output: str  # file name, written into --out (checkpoints/ by default)
    metric: str  # what is measured, in words
    # (metric key, ">=", "<=", "<" or ">", bound); the key may name a nested value ("randomised_world.no_fall");
    # bound a number, or a callable(context) -> number
    thresholds: list
    train: Callable  # train(context) -> Built
    seed: int = 0  # the seed of the shipped file: the default of --seed
    brief: str = ""  # the brief's prediction, where measurement replaced it
    device: str = "cpu"  # the default of --device
    threads: int = 2  # the default of --threads
    name_key: str = "entry"  # the config key that names the entry ("name" in the walker files, as they were shipped)
    note: Callable = None  # note(metrics) -> lines printed under the thresholds (none in a --fast run)
    # metrics measured outside the run that writes the file (other training seeds, with their source): stored by
    # every build, and added to an existing file by record_entry (nb4.py <name> --record) without training
    recorded: dict = None

    @property
    def size_limit(self):
        return SIZE_LIMIT[pathlib.Path(self.output).suffix]


def check(entry, metrics, context=None):
    """(key, op, value, bound, ok) for each threshold of entry, measured in metrics (a dotted key: a nested value)."""
    rows = []
    for key, op, bound in entry.thresholds:
        bound = bound(context) if callable(bound) else bound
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


def run_entry(entry, seed=None, device=None, fast=False, out=None, threads=None):
    """Train one entry, print its metrics and thresholds, and write its file if it passes; True if written or fast.
    fast shrinks every loop (r101.core.FAST, which r101.core.scaled reads, is set for the training call). threads
    (default: the entry's) is the torch thread count the caller set, stored in the metrics."""
    seed = entry.seed if seed is None else seed
    threads = entry.threads if threads is None else threads
    out = pathlib.Path(out) if out is not None else hub.CHECKPOINTS
    context = Context(seed, device or entry.device, fast, out)
    print(f"== {entry.name}: seed {seed}, device {context.device}, {threads} threads"
          f"{', FAST' if fast else ''} -> {out / entry.output}", flush=True)
    wall, cpu = time.time(), time.process_time()
    was_fast, core.FAST = core.FAST, core.FAST or fast
    try:
        built = entry.train(context)
    finally:
        core.FAST = was_fast
    wall, cpu = time.time() - wall, time.process_time() - cpu
    config = {entry.name_key: entry.name, "seed": seed, **built.config}
    metrics = {**hub.plain(built.metrics), "seed": seed, "device": torch.device(context.device).type,
               "threads": threads, "wall_seconds": round(wall, 1), "cpu_seconds": round(cpu, 1), "fast": fast,
               "torch": str(torch.__version__)}
    clash = sorted(set(entry.recorded or {}) & set(metrics))
    if clash:
        raise ValueError(f"{entry.name}: the recorded metrics {clash} would replace values this run measured")
    metrics.update(hub.plain(entry.recorded or {}))  # stored unchanged by every build, on any machine
    print(f"   {wall:.0f} s wall, {cpu:.0f} s CPU")
    for k, v in built.metrics.items():
        if not isinstance(v, (dict, list)):
            print(f"   {k:16s} {v:.4g}" if isinstance(v, float) else f"   {k:16s} {v}")
    rows = check(entry, metrics, context)
    for key, op, value, bound, ok in rows:
        verdict = "(not checked)" if fast else "ok" if ok else "MISSED"
        print(f"   threshold {key} {op} {bound:.4g}: {value:.4g} {verdict}")
    for line in entry.note(metrics) if entry.note and not fast else []:
        print(f"   {line}")
    for line in recorded_lines(entry, metrics) if not fast else []:
        print(f"   {line}")
    if fast:
        if out.resolve().is_relative_to(hub.CHECKPOINTS.resolve()):
            print("   --fast: thresholds not checked; nothing written (give --out DIR to keep the file)")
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
    out.mkdir(parents=True, exist_ok=True)
    tmp = out / (entry.output + ".partial")
    built.write(tmp, config, metrics)
    size = tmp.stat().st_size
    if size > entry.size_limit:
        tmp.unlink()
        print(f"   NOT written: {size / MB:.2f} MB is over the limit of {entry.size_limit / MB:.0f} MB")
        return False
    tmp.replace(out / entry.output)
    print(f"   wrote {out / entry.output} ({size / MB:.3f} MB)")
    return True


# A recorded seed run stores each value rounded: returns and times to upright to 0.1, mean episode lengths to 0.01,
# a KL term to 6 decimals (the collapsed latent's is about 0.0001 nats), everything else (shares, effort, action
# change, distances) to 4 decimals. recorded_round rounds a measured value the same way.
SEED_RUN_DIGITS = {"return": 1, "real_return": 1, "wide_return": 1, "upright_time": 1, "mean_steps": 2, "kl": 6}


def recorded_round(key, value):
    """value (measured under metrics[key]) rounded as a recorded seed run stores it (SEED_RUN_DIGITS)."""
    return round(value, SEED_RUN_DIGITS.get(key, 4))


def seed_run_pairs(runs, metrics, index):
    """(key path, recorded, measured) for every per-seed list of a seed_runs block that mirrors a number of metrics
    (the same key at the same depth): the value recorded for the seed at `index`, beside the one in metrics."""
    for key, value in runs.items():
        measured = metrics.get(key)
        if isinstance(value, dict) and isinstance(measured, dict):
            for path, recorded, got in seed_run_pairs(value, measured, index):
                yield (key,) + path, recorded, got
        elif isinstance(value, list) and isinstance(measured, (int, float)) and not isinstance(measured, bool):
            yield (key,), value[index], measured


def recorded_lines(entry, metrics, subject="this run"):
    """What is printed about an entry's recorded metrics beside the measured ones (of a build, or of the file
    record_entry adds them to): their source, and whether the measured values reproduce the recorded values of
    their own seed when that seed is one of the recorded ones."""
    lines = []
    for key, runs in (entry.recorded or {}).items():
        lines.append(f"recorded metrics[{key!r}], not measured by {subject}: {runs['source']}")
        if metrics.get("seed") in runs.get("seeds", []):  # (the walker files written before the registry: no seed)
            pairs = list(seed_run_pairs(runs, metrics, runs["seeds"].index(metrics["seed"])))
            off = [".".join(p) for p, recorded, got in pairs if recorded_round(p[-1], got) != recorded]
            lines.append(f"{subject} {'differs from' if off else 'reproduces'} seed {metrics['seed']}'s recorded "
                         f"values ({len(pairs) - len(off)} of {len(pairs)} equal)" + (
                             f"; differing: {', '.join(off)} (another machine, thread count or library build: "
                             "expect the seed spread)" if off else ""))
    return lines


def record_entry(entry, out=None):
    """Add an entry's recorded metrics (Entry.recorded) to its existing file in out (checkpoints/ by default)
    without training: every tensor and every stored value stays as it is. A recorded key the file already holds
    with the same value is left alone; one it holds with another value refuses the file (a stored value is never
    changed). The file is rewritten as run_entry writes one: a .partial file, the size limit, then a rename. True if
    the file holds the recorded metrics afterwards."""
    out = pathlib.Path(out) if out is not None else hub.CHECKPOINTS
    path = out / entry.output
    print(f"== {entry.name}: recorded metrics -> {path}", flush=True)
    if not entry.recorded:
        print("   nothing recorded for this entry")
        return True
    if path.suffix != ".pt":
        raise ValueError(f"{path.name}: recorded metrics are added to .pt files only")
    if not path.is_file():
        print(f"   NOT written: {path} is missing; build it first: python tools/train/nb4.py {entry.name}")
        return False
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    metrics, recorded = checkpoint["metrics"], hub.plain(entry.recorded)
    other = [k for k in recorded if k in metrics and metrics[k] != recorded[k]]
    if other:
        print(f"   NOT written: the file already holds other values under {', '.join(map(repr, other))}")
        return False
    new = [k for k in recorded if k not in metrics]
    for line in recorded_lines(entry, metrics, subject="this file"):
        print(f"   {line}")
    if not new:
        print("   nothing to add: the file already holds them")
        return True
    checkpoint["metrics"] = {**metrics, **{k: recorded[k] for k in new}}
    tmp = out / (entry.output + ".partial")
    torch.save(checkpoint, tmp)
    size = tmp.stat().st_size
    if size > entry.size_limit:
        tmp.unlink()
        print(f"   NOT written: {size / MB:.2f} MB is over the limit of {entry.size_limit / MB:.0f} MB")
        return False
    tmp.replace(path)
    print(f"   added metrics {', '.join(map(repr, new))} to {path} ({size / MB:.3f} MB)")
    return True


def listing():
    """One line per entry: name, output, thresholds, metric."""
    for e in REGISTRY.values():
        limits = ", ".join(f"{k} {op} {b if not callable(b) else '(relative)'}" for k, op, b in e.thresholds)
        print(f"{e.name:20s} {e.output:24s} seed {e.seed}  {limits}\n{'':20s} {e.metric}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("name", nargs="?", help="an entry, or all; none lists the entries")
    ap.add_argument("--fast", action="store_true", help="shrink every loop; no thresholds; never into checkpoints/")
    ap.add_argument("--device", default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--out", default=None, help="directory to write into (default: checkpoints/)")
    ap.add_argument("--threads", type=int, default=None, help="default: the entry's (2; the walker entries 1)")
    ap.add_argument("--record", action="store_true",
                    help="train nothing: add the entry's recorded metrics (other seeds' results, with their source) "
                         "to its existing file in --out")
    args = ap.parse_args(argv)
    if args.name is None:
        listing()
        return 0
    if args.name != "all" and args.name not in REGISTRY:
        ap.error(f"unknown entry {args.name!r}; the entries are: {', '.join(REGISTRY)}, all")
    names = list(REGISTRY) if args.name == "all" else [args.name]
    fast = core.FAST or args.fast  # R101_FAST=1 in the environment also means --fast
    if args.record:
        if args.fast or args.seed is not None or args.device is not None:
            ap.error("--record trains nothing: --fast, --seed and --device do not apply")
        failed = [n for n in names if not record_entry(REGISTRY[n], args.out)]
        if failed:
            print(f"failed: {', '.join(failed)}")
        return 1 if failed else 0
    torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False
    failed = []
    for n in names:
        threads = REGISTRY[n].threads if args.threads is None else args.threads
        torch.set_num_threads(threads)
        if not run_entry(REGISTRY[n], args.seed, args.device, fast, args.out, threads):
            failed.append(n)
    if failed:
        print(f"failed: {', '.join(failed)}")
    return 1 if failed else 0


# ------------------------------------------------------------------------------------------------- cart-pole
# Part 15 tells sim-to-real in two steps. Step one: the brief's real robot inside its test range; the nominal policy
# falls off a cliff there and randomisation over the range fixes it (cartpole_nominal, cartpole_dr). Step two: a much
# wider family of robots; a teacher told the physics and a student that infers them from its history are compared
# with a policy randomised over the same family and with step one's policy (cartpole_dr_wide, cartpole_teacher,
# cartpole_student, cartpole_dr), on joint draws of the family and at the few named robots where they differ most
# (ROBOTS).

TEST_RANGE = {"l": (0.3, 0.9), "mp": (0.05, 0.3), "gain": (0.6, 1.2), "delay": (0, 2)}  # step one: the test range
REAL_ROBOT = {"l": 0.8, "mp": 0.25, "gain": 0.7, "delay": 2}  # step one: "the real robot"
SWEEPS = {"l": [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9], "mp": [0.05, 0.1, 0.15, 0.2, 0.25, 0.3],
          "gain": [0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2], "delay": [0, 1, 2]}  # one parameter at a time, others nominal
WIDE_RANGE = {"l": (0.3, 1.2), "mp": (0.05, 0.3), "gain": (0.3, 1.5), "delay": (0, 2)}  # step two: the wide family
REAL_ROBOT_2 = {"l": 1.0, "mp": 0.25, "gain": 0.6, "delay": 2}  # step two: a longer pole, a weaker motor
ROBOTS = {  # named single robots of the wide family (others nominal) where step two's four policies differ most;
    # chosen by measurement on the shipped files (tools/train/README.md says how); stored as metrics["robots"]
    "l 0.8, mp 0.25, gain 0.7, delay 2": REAL_ROBOT,  # step one's real robot: all four hold it
    "gain 0.3": {"gain": 0.3},  # the weak motor: the wide randomised policy fails
    "l 1.2, gain 1.5, delay 0": {"l": 1.2, "gain": 1.5, "delay": 0},  # both fixed policies fail
    "l 0.3, gain 0.4, delay 2": {"l": 0.3, "gain": 0.4, "delay": 2},  # step one's randomised policy fails
    "l 0.8, mp 0.25, gain 1.2, delay 2": {"l": 0.8, "mp": 0.25, "gain": 1.2, "delay": 2},  # the teacher fails
    "mp 0.25, gain 0.3, delay 2": {"mp": 0.25, "gain": 0.3, "delay": 2}}  # the student falls short of its teacher
WIDE_SWEEPS = {"gain": [0.3, 0.4, 0.6, 0.8, 1.0, 1.2, 1.5], "l": [0.3, 0.5, 0.7, 0.9, 1.05, 1.2]}
EVAL_SEED = 12345  # evaluation environments draw their starts (and physics) from their own generator
VALID_SEED = 31415  # the student's model selection: held-out physics, apart from every training and test seed
SWINGUP = {"n_envs": 256, "lr": 1e-3, "total_steps": 1_500_000}  # Task 2's swing-up setting
ROBUST = {"n_envs": 256, "lr": 1e-3, "total_steps": 4_000_000}  # randomised physics: see tools/train/README.md
ROBUST_LONG = {**ROBUST, "total_steps": 8_000_000}  # the wide randomised policy: twice the budget, see the README


def _cartpole(n, device, seed, params=None, ranges=None):
    from r101.envs.cartpole import BatchedCartPole
    env = BatchedCartPole(n, device=device, task="swingup", seed=seed)
    if params:
        env.set_params(**params)
    if ranges:
        env.randomize(ranges)
    return env


class _Clock:
    """Wall and CPU time since construction: the training call alone, without the evaluation after it."""

    def __init__(self):
        self.wall, self.cpu = time.time(), time.process_time()

    def read(self):
        return {"train_wall_seconds": round(time.time() - self.wall, 1),
                "train_cpu_seconds": round(time.process_time() - self.cpu, 1)}


@torch.no_grad()
def _mean_return(env, policy):
    """Mean return of one episode in every environment."""
    obs = env.reset()
    if hasattr(policy, "reset"):
        policy.reset()
    total, done = torch.zeros(env.n, device=obs.device), torch.zeros(env.n, dtype=torch.bool, device=obs.device)
    for _ in range(env.episode_steps):
        obs, _, terminated, truncated, info = env.step(policy(obs, env))
        if hasattr(policy, "reset"):
            policy.reset(terminated | truncated)
        first = (terminated | truncated) & ~done
        total = torch.where(first, info["episode_return"], total)
        done = done | first
    return total.mean().item()


@torch.no_grad()
def swingup_cost(env, policy, hold=50, tol=0.2):
    """What a swing-up costs on env, over one episode per environment: "upright_time", the mean number of steps
    (of 0.02 s) before the final hold begins (the pole within tol rad of upright from then to the end), over the
    successful episodes; "effort", the mean squared command (clipped to [-1, 1]) over every step."""
    obs = env.reset()
    if hasattr(policy, "reset"):
        policy.reset()
    up, effort = [], torch.zeros(env.n, device=obs.device)
    failed = torch.zeros(env.n, dtype=torch.bool, device=obs.device)
    for _ in range(env.episode_steps):
        action = policy(obs, env).clamp(-1.0, 1.0)
        obs, _, terminated, truncated, info = env.step(action)
        if hasattr(policy, "reset"):
            policy.reset(terminated | truncated)
        reached = torch.where((terminated | truncated)[:, None], info["final_obs"], obs)
        up.append(torch.atan2(reached[:, 2], reached[:, 1]).abs() < tol)
        failed = failed | terminated
        effort = effort + action[:, 0] ** 2
    up = torch.stack(up)  # (T, N)
    held = up.flip(0).int().cumprod(0).sum(0)  # steps at the end with the pole up throughout
    ok = (held >= hold) & ~failed
    time_up = (env.episode_steps - held[ok]).float().mean().item() if ok.any() else float("nan")
    return {"upright_time": time_up, "effort": (effort / env.episode_steps).mean().item()}


def cartpole_metrics(make_policy, device, sweeps=True, wide=False):
    """Upright share (the pole within 0.2 rad of upright for the last 50 steps, never off the rail) and return on
    the nominal cart-pole; with sweeps, also what a swing-up costs there (swingup_cost, 200 episodes), the share on
    "the real robot", across the test range (all four parameters drawn at random) and along each parameter's sweep;
    with wide, the same across the wide family (400 joint draws), on its real robot, at the named robots (ROBOTS)
    and along the wide sweeps. make_policy(n) returns a fresh policy for n environments."""
    from r101.learn.adapt import upright_rate
    n = core.scaled(100, 5)
    rate = lambda env: upright_rate(env, make_policy(env.n)).mean().item()
    ret = lambda env: _mean_return(env, make_policy(env.n))
    m = {"upright": rate(_cartpole(n, device, EVAL_SEED)), "return": ret(_cartpole(n, device, EVAL_SEED)),
         "episodes": n}
    if sweeps:
        m.update(swingup_cost(_cartpole(2 * n, device, EVAL_SEED), make_policy(2 * n)))
        m["real"] = rate(_cartpole(n, device, EVAL_SEED, params=REAL_ROBOT))
        m["real_return"] = ret(_cartpole(n, device, EVAL_SEED, params=REAL_ROBOT))
        m["range"] = rate(_cartpole(2 * n, device, EVAL_SEED, ranges=TEST_RANGE))
        m["sweep"] = {k: [rate(_cartpole(n, device, EVAL_SEED, params={k: v})) for v in vals]
                      for k, vals in SWEEPS.items()}
        points = [x for v in m["sweep"].values() for x in v]
        m["sweep_min"], m["sweep_mean"] = min(points), sum(points) / len(points)
    if wide:
        m["wide"] = rate(_cartpole(4 * n, device, EVAL_SEED, ranges=WIDE_RANGE))
        m["wide_return"] = ret(_cartpole(4 * n, device, EVAL_SEED, ranges=WIDE_RANGE))
        m["real2"] = rate(_cartpole(n, device, EVAL_SEED, params=REAL_ROBOT_2))
        m["real2_return"] = ret(_cartpole(n, device, EVAL_SEED, params=REAL_ROBOT_2))
        m["robots"] = {k: rate(_cartpole(n, device, EVAL_SEED, params=p)) for k, p in ROBOTS.items()}
        m["wide_sweep"] = {k: [rate(_cartpole(n, device, EVAL_SEED, params={k: v})) for v in vals]
                           for k, vals in WIDE_SWEEPS.items()}
    return m


def _ppo_entry(setting, ranges=None, privileged=False, sweeps=True, wide=False, note=""):
    """A training function: PPO on the swing-up (with ranges, new physics drawn for every episode; with privileged,
    the true physics as an extra input), then cartpole_metrics."""
    def train(ctx):
        from r101.learn.adapt import Redrawn, ppo_policy
        from r101.learn.ppo import ppo_train, save_policy
        env = _cartpole(setting["n_envs"], ctx.device, ctx.seed)
        if ranges:
            env = Redrawn(env, ranges)
        extra = (lambda e: e.privileged()) if privileged else None
        steps = core.scaled(setting["total_steps"])
        clock = _Clock()
        model, obs_norm, log = ppo_train(env, steps, lr=setting["lr"], seed=ctx.seed, extra_obs=extra)
        training = clock.read()
        make = lambda n: ppo_policy(model, obs_norm, extra)
        metrics = {**cartpole_metrics(make, ctx.device, sweeps, wide), **training}
        metrics["training_return"] = log["return"]
        metrics["training_steps"] = log["steps"]
        config = {"task": "swingup", "n_envs": setting["n_envs"], "lr": setting["lr"], "total_steps": steps,
                  "ranges": ranges, "redrawn": "every episode" if ranges else None,
                  "extra_obs": "privileged" if privileged else None, "episode_steps": 250,
                  "max_force": 20.0, "note": note}
        return Built(config, metrics, lambda path, c, m: save_policy(path, model.cpu(), obs_norm.to("cpu"), c, m))
    return train


STUDENT = {"n_envs": 256, "iterations": 40, "horizon": 16, "hidden": [256, 256], "lr": 1e-3, "keep": 16384,
           "steps_per_iteration": 250, "batch_size": 1024, "act_on_estimate": True,
           "average": "mean of the guesses from full histories", "validate_every": 5, "validate_episodes": 256}
# The student's control: the same settings, but the teacher acts on the true physics in every iteration, so the data
# hold only the teacher's own episodes (plain regression, no DAgger). Not an entry: its three seeds are recorded in
# cartpole_student.pt (metrics["seed_runs"]["regression_only"]; tools/train/README.md, "All seeds").
STUDENT_REGRESSION_ONLY = {**STUDENT, "act_on_estimate": False}
PHYSICS = ["mc", "mp", "l", "gain", "delay"]  # the order of env.privileged()


@torch.no_grad()
def estimate_trace(student, env, device):
    """How the student's guesses and its running mean converge within an episode on env: per step, the mean over
    the episodes and the mean absolute error of each physical quantity, in its own units."""
    from r101.envs.cartpole import DEFAULT_RANGES
    mid = torch.tensor([(DEFAULT_RANGES[k][0] + DEFAULT_RANGES[k][1]) / 2 for k in PHYSICS], device=device)
    half = torch.tensor([(DEFAULT_RANGES[k][1] - DEFAULT_RANGES[k][0]) / 2 for k in PHYSICS], device=device)
    obs, guesses, estimates = env.reset(), [], []
    student.reset()
    truth = env.privileged() * half + mid  # privileged() scales each quantity over DEFAULT_RANGES
    for _ in range(env.episode_steps):
        obs, _, terminated, truncated, _ = env.step(student(obs, env))
        guesses.append(student.guess * half + mid)
        estimates.append(student.estimate * half + mid)
        student.reset(terminated | truncated)  # an episode that ended is followed by a new one: a new mean
    out = {"true": dict(zip(PHYSICS, truth[0].tolist()))}
    for name, values in (("guess", torch.stack(guesses)), ("estimate", torch.stack(estimates))):  # (T, N, 5)
        out[name] = {k: values[:, :, i].mean(1).tolist() for i, k in enumerate(PHYSICS)}
        out[name + "_abs_error"] = {k: (values[:, :, i] - truth[None, :, i]).abs().mean(1).tolist()
                                    for i, k in enumerate(PHYSICS)}
    return out


def _student_entry(settings):
    """A training function: the student with these settings (STUDENT, the shipped one; STUDENT_REGRESSION_ONLY, its
    control): an estimator of the teacher's privileged input from the last 16 steps, trained on episodes of the
    frozen wide teacher (r101.learn.adapt.train_student; by DAgger when settings["act_on_estimate"]), the iterate
    chosen on held-out physics, evaluated by feeding the running mean of its guesses to the teacher."""
    def train(ctx):
        from r101.learn.adapt import Student, save_student, train_student, upright_rate
        from r101.learn.ppo import load_policy
        teacher_file = ctx.find("cartpole_teacher.pt")
        teacher, obs_norm, _, _ = load_policy(teacher_file, ctx.device)
        teacher_print = hub.fingerprint(torch.load(teacher_file, map_location="cpu", weights_only=True)["state_dict"])
        s = settings
        make = lambda n, estimator: Student(teacher, obs_norm, estimator, n)
        n_valid = core.scaled(s["validate_episodes"], 8)
        validate = lambda estimator: upright_rate(_cartpole(n_valid, ctx.device, VALID_SEED, ranges=WIDE_RANGE),
                                                  make(n_valid, estimator)).mean().item()
        iterations, steps = core.scaled(s["iterations"], 2), core.scaled(s["steps_per_iteration"], 4)
        clock = _Clock()
        estimator, log = train_student(
            _cartpole(s["n_envs"], ctx.device, ctx.seed), teacher, obs_norm, WIDE_RANGE, iterations=iterations,
            horizon=s["horizon"], hidden=tuple(s["hidden"]), lr=s["lr"], keep=s["keep"], steps_per_iteration=steps,
            batch_size=s["batch_size"], act_on_estimate=s["act_on_estimate"], validate=validate,
            validate_every=s["validate_every"], seed=ctx.seed)
        training = clock.read()
        metrics = {**cartpole_metrics(lambda n: make(n, estimator), ctx.device, wide=True), **training}
        metrics.update({k: log[k] for k in ("loss", "error", "samples", "valid", "best")})
        metrics["estimate_real2"] = estimate_trace(make(core.scaled(100, 5), estimator),
                                                   _cartpole(core.scaled(100, 5), ctx.device, EVAL_SEED,
                                                             params=REAL_ROBOT_2), ctx.device)
        config = {"task": "swingup", "ranges": WIDE_RANGE, **s, "iterations": iterations,
                  "steps_per_iteration": steps, "validate_episodes": n_valid, "valid_seed": VALID_SEED,
                  "teacher": "cartpole_teacher.pt", "teacher_fingerprint": teacher_print}
        return Built(config, metrics, lambda path, c, m: save_student(path, estimator.cpu(), c, m))
    return train


SHIPPED_WIDE = 0.775  # metrics["wide"] of the shipped cartpole_dr_wide.pt (seed 1), which Part 15 quotes


def _dr_wide_note(metrics):
    """What a rebuild of cartpole_dr_wide more than 10 points under the shipped file on wide draws should know. Its
    threshold excludes only outright failure: across seeds this training varies too much for more."""
    below = SHIPPED_WIDE - metrics["wide"]
    if below <= 0.10:
        return []
    return [f"wide {metrics['wide']:.4g} is {100 * below:.3g} points below the shipped file's {SHIPPED_WIDE}: "
            "randomised training on the wide family varies strongly from seed to seed (0.35 to 0.78 measured on "
            "three seeds), and Part 15 quotes the shipped file.",
            "To keep the shipped file: git checkout checkpoints/cartpole_dr_wide.pt; or try another seed: "
            "python tools/train/nb4.py cartpole_dr_wide --seed N (the shipped file is seed 1)."]


# Every training seed of the cart-pole entries (tools/train/README.md, "All seeds"), stored in each file as
# metrics["seed_runs"] (Entry.recorded) so that Part 15 prints the spread from the files: per key, one value per seed
# of "seeds", under the key that holds the file's own value (recorded_round's rounding); the shipped seed is among
# them. Recorded constants, like PICK_DAGGER_SEED_RUNS: a rebuild stores them unchanged beside its own result and
# says whether it reproduces its own seed's values. Each block's "source" says which runs produced the values.
_RECORDED = "Recorded constants, not measured by the run that wrote this file: "
_BUILT = "the build machine, 2 threads, PyTorch 2.14.1, 2026-10-12"
_REAL2 = ("real2, which those runs measured on an earlier candidate robot, from the same files re-evaluated by "
          "cartpole_metrics (the same episodes) once REAL_ROBOT_2 was fixed, in the same round")
CARTPOLE_SEED_RUNS = {
    "cartpole_nominal": {
        "seeds": [0, 1, 2], "shipped": 2, "rule": "the seed of cartpole_swingup: the best upright share, ties to the "
                                                  "higher return",
        "upright": [0.98, 1.0, 1.0], "return": [223.0, 217.5, 219.2], "real": [0.0, 0.0, 0.0],
        "range": [0.39, 0.36, 0.45], "sweep_min": [0.0, 0.0, 0.0], "upright_time": [59.7, 49.6, 47.1],
        "effort": [0.1729, 0.1581, 0.1521],
        "source": _RECORDED + f"stage A's registry runs nb4.py cartpole_nominal --seed 0, 1 and 2 ({_BUILT}), each "
                  "value from its run's file, and upright_time and effort from the same three files re-evaluated by "
                  "swingup_cost (200 nominal episodes, EVAL_SEED) in stage A's follow-up round, as its log printed "
                  "them. Seed 2 is this file's policy."},
    "cartpole_dr": {
        "seeds": [0, 1, 2, 3, 4], "shipped": 2, "rule": "the best range share, ties to the higher return",
        "upright": [1.0, 1.0, 1.0, 1.0, 1.0], "return": [220.5, 220.6, 211.4, 203.1, 224.2],
        "real": [1.0, 0.0, 1.0, 1.0, 0.97], "range": [0.965, 0.795, 0.975, 0.96, 0.94],
        "sweep_min": [0.99, 0.79, 1.0, 0.96, 0.99], "upright_time": [61.4, 90.0, 64.7, 94.5, 49.3],
        "effort": [0.1172, 0.1425, 0.0749, 0.1287, 0.1083],
        "source": _RECORDED + f"stage A's registry runs nb4.py cartpole_dr --seed 0 to 4 ({_BUILT}), each value "
                  "from its run's file, and upright_time and effort from the same five files re-evaluated by "
                  "swingup_cost (200 nominal episodes, EVAL_SEED) in stage A's follow-up round, as its log printed "
                  "them. Seed 2 is this file's policy; only it was evaluated on the wide family (this file's wide, "
                  "wide_return, real2, robots and wide_sweep)."},
    "cartpole_dr_wide": {
        "seeds": [0, 1, 2], "shipped": 1, "rule": "the best wide share, ties to the higher return",
        "upright": [1.0, 1.0, 0.94], "return": [212.4, 205.6, 205.7], "real": [0.0, 1.0, 0.51],
        "range": [0.6, 0.915, 0.345], "sweep_min": [0.0, 0.84, 0.0], "upright_time": [88.0, 83.3, 114.9],
        "effort": [0.1322, 0.0758, 0.1844], "wide": [0.48, 0.775, 0.35], "wide_return": [163.5, 178.6, 152.9],
        "real2": [0.0, 1.0, 0.08],
        "half_budget": {
            "settings": {"total_steps": ROBUST["total_steps"]},
            "seeds": [0, 1, 2], "upright": [1.0, 1.0, 0.27], "return": [212.5, 206.5, 198.9],
            "real": [1.0, 1.0, 0.0], "range": [0.725, 0.795, 0.085], "sweep_min": [0.06, 0.02, 0.0],
            "upright_time": [80.1, 91.9, 147.2], "effort": [0.1447, 0.1166, 0.2304], "wide": [0.555, 0.67, 0.0675],
            "wide_return": [165.0, 171.7, 145.2], "real2": [0.0, 0.0, 0.0],
            "source": _RECORDED + "the same training with half the budget, 4,000,000 steps (_ppo_entry(ROBUST, "
                      "ranges=WIDE_RANGE, wide=True), run through run_entry): seeds 0 and 1 in stage A's follow-up "
                      f"round ({_BUILT}), each value from its run's file except {_REAL2}; seed 2, which the registry "
                      "then refused (upright 0.27) and so left only in a log, run again by the same function in "
                      "stage B's fix round 4 (the build machine, 2 threads, 2026-11-01), each value from that run's "
                      "file: deterministic, it printed every value of the log again, times aside."},
        "source": _RECORDED + "stage A's follow-up round's registry runs nb4.py cartpole_dr_wide --seed 0, 1 and 2 "
                  f"(8,000,000 steps; {_BUILT}), each value from its run's file except {_REAL2}. Seed 1 is this "
                  "file's policy."},
    "cartpole_teacher": {
        "seeds": [0, 1, 2], "shipped": 0, "rule": "the best wide share, ties to the higher return",
        "upright": [1.0, 1.0, 1.0], "return": [214.4, 209.2, 213.1], "real": [1.0, 1.0, 0.91],
        "range": [1.0, 0.98, 0.885], "sweep_min": [1.0, 0.97, 0.28], "upright_time": [63.9, 58.9, 58.1],
        "effort": [0.0868, 0.1311, 0.1268], "wide": [0.9125, 0.85, 0.805], "wide_return": [196.8, 188.1, 183.0],
        "real2": [1.0, 0.74, 0.61],
        "source": _RECORDED + "stage A's follow-up round's registry runs nb4.py cartpole_teacher --seed 0, 1 and 2 "
                  f"({_BUILT}), each value from its run's file except {_REAL2}. Seed 0 is this file's policy."},
    "cartpole_student": {
        "seeds": [0, 1, 2], "shipped": 0, "rule": "the best wide share, ties to the higher return",
        "teachers": ["dd2572f20a3eae72", "de293bcb6c48dc21", "d7b50535abada32a"],
        "upright": [1.0, 1.0, 1.0], "return": [214.3, 213.0, 212.8], "real": [1.0, 1.0, 0.99],
        "range": [0.99, 0.965, 0.895], "sweep_min": [1.0, 0.99, 0.68], "upright_time": [64.0, 58.4, 64.1],
        "effort": [0.088, 0.1313, 0.1278], "wide": [0.8925, 0.8375, 0.7375], "wide_return": [195.9, 189.1, 180.2],
        "real2": [0.92, 0.94, 0.75], "best": [35, 25, 25],
        "regression_only": {
            "settings": STUDENT_REGRESSION_ONLY,
            "seeds": [0, 1, 2], "teachers": ["dd2572f20a3eae72", "de293bcb6c48dc21", "d7b50535abada32a"],
            "upright": [1.0, 1.0, 1.0], "return": [214.2, 213.0, 213.1], "real": [0.99, 1.0, 0.93],
            "range": [0.965, 0.97, 0.895], "sweep_min": [1.0, 0.99, 0.39], "upright_time": [61.0, 59.0, 60.7],
            "effort": [0.0917, 0.1344, 0.1279], "wide": [0.895, 0.8175, 0.7725],
            "wide_return": [195.2, 184.3, 182.3], "real2": [0.99, 0.96, 0.77], "best": [20, 30, 25],
            "source": _RECORDED + "the control STUDENT_REGRESSION_ONLY (settings: the teacher acts on the true "
                      "physics in every iteration, so the student is fitted by plain regression on the teacher's "
                      "own episodes; everything else as STUDENT), trained and evaluated by the registry's own "
                      "functions (run_entry with _student_entry(STUDENT_REGRESSION_ONLY)) on seeds 0, 1 and 2, each "
                      "on the same teacher as the DAgger student of its seed (teachers), in stage B's fix round 4 "
                      "(the build machine, 2 threads, PyTorch 2.14.1, 2026-11-01), each value from its run's file."},
        "source": _RECORDED + "stage A's follow-up round's registry runs nb4.py cartpole_student --seed 0, 1 and 2 "
                  f"({_BUILT}), each on the teacher of its own seed (nb4.py cartpole_teacher --seed S; teachers: "
                  "their fingerprints), each value from its run's file. Seed 0 is this file's student."},
}


# ------------------------------------------------------------------------------------------------ demonstrations


def _train_pick_demos(ctx):
    from r101.envs.tabletop import CUBE_COLOURS, TASKS, ZONE_COLOURS
    from r101.expert import collect_pick_demos
    n, noise = core.scaled(300, 6), 0.3
    demos = collect_pick_demos(n, seed=ctx.seed, noise=noise, tasks=TASKS)
    metrics = {"success": float(demos["successful"]) / float(demos["attempted"]),
               "attempted": int(demos["attempted"]), "successful": int(demos["successful"]),
               "steps": int(len(demos["action"]))}
    # "task" stores indices into the two colour lists: their order is part of what the arrays mean
    config = {"collector": "r101.expert.collect_pick_demos", "n": n, "noise": noise,
              "tasks": [list(t) for t in TASKS], "cube_colours": list(CUBE_COLOURS),
              "zone_colours": list(ZONE_COLOURS)}
    return Built(config, metrics, lambda path, c, m: hub.save_demos(path, demos, c, m))


def _train_reach_demos(ctx):
    from r101.envs.reach2d import collect_reach_demos
    n, sides, wobble = core.scaled(200, 10), (-1, 1), 0.02
    demos = collect_reach_demos(n, seed=ctx.seed, sides=sides, wobble=wobble)  # raises if an expert episode fails
    side = demos["side"]
    metrics = {"success": 1.0, "episodes": n, "left": float((side == -1).mean()), "right": float((side == 1).mean()),
               "steps": int(len(demos["action"]))}
    config = {"collector": "r101.envs.reach2d.collect_reach_demos", "n": n, "sides": list(sides), "wobble": wobble}
    return Built(config, metrics, lambda path, c, m: hub.save_demos(path, demos, c, m))


# ------------------------------------------------------------------------------------------------------ registry

UPRIGHT = "pole within 0.2 rad of upright for the last 50 of 250 steps, never off the rail: share of 100 episodes"

REGISTRY = {e.name: e for e in [
    Entry("cartpole_swingup", "cartpole_swingup.pt", UPRIGHT + " (Part 14)",
          [("upright", ">=", 0.9)], _ppo_entry(SWINGUP, sweeps=False), seed=2),
    Entry("cartpole_nominal", "cartpole_nominal.pt",
          UPRIGHT + "; also on the real robot, across the test range and along each sweep (Part 15)",
          [("upright", ">=", 0.9), ("sweep_min", "<", 0.5)],
          _ppo_entry(SWINGUP, note="the swing-up setting and seed of cartpole_swingup: the same weights"), seed=2,
          recorded={"seed_runs": CARTPOLE_SEED_RUNS["cartpole_nominal"]}),
    Entry("cartpole_dr", "cartpole_dr.pt", UPRIGHT + "; range: 200 episodes with all four parameters drawn at random;"
          " also the wide family's draws and named robots, as cartpole_dr_wide (Part 15, step two compares it)",
          [("upright", ">=", 0.9), ("range", ">=", 0.7)], _ppo_entry(ROBUST, ranges=TEST_RANGE, wide=True), seed=2,
          recorded={"seed_runs": CARTPOLE_SEED_RUNS["cartpole_dr"]}),
    Entry("cartpole_dr_wide", "cartpole_dr_wide.pt",
          UPRIGHT + "; wide: 400 episodes with the four parameters drawn from the wide family (Part 15, step two)",
          [("upright", ">=", 0.9), ("wide", ">=", 0.25)],
          _ppo_entry(ROBUST_LONG, ranges=WIDE_RANGE, wide=True, note="8,000,000 steps: twice the teacher's budget"),
          seed=1, note=_dr_wide_note, recorded={"seed_runs": CARTPOLE_SEED_RUNS["cartpole_dr_wide"]}),
    Entry("cartpole_teacher", "cartpole_teacher.pt",
          "as cartpole_dr_wide with half its budget (4,000,000 steps), the true physics as an extra input",
          [("upright", ">=", 0.9), ("range", ">=", 0.7), ("wide", ">=", 0.7)],
          _ppo_entry(ROBUST, ranges=WIDE_RANGE, privileged=True, wide=True), seed=0,
          recorded={"seed_runs": CARTPOLE_SEED_RUNS["cartpole_teacher"]}),
    Entry("cartpole_student", "cartpole_student.pt",
          "as cartpole_dr_wide, the teacher acting on the mean of the student's guesses",
          [("upright", ">=", 0.9), ("range", ">=", 0.7), ("wide", ">=", 0.7)], _student_entry(STUDENT), seed=0,
          recorded={"seed_runs": CARTPOLE_SEED_RUNS["cartpole_student"]}),
    Entry("pick_demos", "pick_demos.npz", "share of attempted expert episodes that succeeded (300 kept, noise 0.3)",
          [("success", ">=", 0.9)], _train_pick_demos, seed=0),
    Entry("reach_demos", "reach_demos.npz", "share of expert episodes that succeeded (200, both sides)",
          [("success", ">=", 1.0)], _train_reach_demos, seed=0),
]}

# ---------------------------------------------------------------------------- imitation: Parts 16-18 (stage B)
# Every policy below is evaluated on the same episodes: reaching starts from rollout(seed=EVAL_SEED) and
# pick-and-place layouts from eval_seeds(100, EVAL_SEED) (at or above 2**31, so never a demonstration's), cycling
# through the six tasks. Two entries' numbers therefore compare episode for episode. Chunk policies run under
# r101.learn.act.ChunkExecutor; "open loop" means each 16-step plan runs to its end before the next is made.

REACH_EPISODES = PICK_EPISODES = 100
REACH_BC = {"epochs": 60, "batch_size": 256, "lr": 1e-3, "hidden": [256, 256], "loss": "mse"}
REACH_CHUNK = {"horizon": 16, "epochs": 100, "hidden": [256, 256], "horizons": [1, 2, 4, 8],
               "recon": "l1"}  # ChunkMLP is trained with act_train's (and ACT's) L1 loss, not MSE
REACH_ACT = {"horizon": 16, "epochs": 40, "beta": 0.01, "d_model": 32, "collapsed_beta": 10.0,
             "recon": "l1"}  # act_train's default, passed and stored so that a lesson prints it from the file
REACH_GENERATIVE = {"ddpm": {"horizon": 16, "steps": 3000, "hidden": 256},   # DDIM needs the wider network
                    "flow": {"horizon": 16, "steps": 2000, "hidden": 128}}   # the recipe the notebook trains live
SAMPLERS = {"ddpm": [("ddpm", 100), ("ddim", 20), ("ddim", 10)], "flow": [("flow", 10), ("flow", 5), ("flow", 20)]}
PICK_BC = {"adam_steps": 8000, "batch_size": 256, "lr": 1e-3, "hidden": [256, 256], "loss": "mse"}
PICK_CURVE = {"sizes": [10, 20, 50, 100, 300], "seeds": 3, "more_seeds_300": 8}  # 300 also on seeds 0-7
PICK_DAGGER = {"demos": 20, "rounds": 4, "episodes_per_round": 20, "epochs": 100, "beta": 0.5}
# pick_dagger's three registry runs (nb4.py pick_dagger --seed S, 2 threads; tools/train/README.md): every file
# stores them, so that a lesson quotes the gain as a range and not as the one seed it loads. The shipped seed is the
# median above_gain (seed 2); the note of a run says whether it reproduces its seed's recorded values.
PICK_DAGGER_SEED_RUNS = {"seeds": [0, 1, 2], "above_gain": [0.62, 0.35, 0.44], "parked_drop": [0.16, 0.17, 0.07],
                         "shipped": 2, "rule": "the median of above_gain over seeds 0, 1, 2",
                         "source": "Recorded constants, not measured by the run that wrote this file: the values of "
                                   "the registry's runs nb4.py pick_dagger --seed 0, 1 and 2 on the build machine "
                                   "(2 threads); a rebuild stores them unchanged beside its own result."}
REACH_EVALUATION = {"episodes": REACH_EPISODES, "rollout_seed": EVAL_SEED}
PICK_EVALUATION = {"episodes": PICK_EPISODES, "layouts": f"eval_seeds({PICK_EPISODES}, {EVAL_SEED})",
                   "tasks": "TASKS, cycling"}
PICK_END_REASONS = ("success", "time limit", "cube left the table")  # PickPlace's info["reason"] at the end


def _demos(ctx, name):
    """The arrays of a demonstration set: the one this run wrote into --out, else the shipped one."""
    with np.load(ctx.find(name), allow_pickle=False) as data:
        return {k: data[k] for k in data.files if k not in ("config", "metrics")}


def _shipped(ctx, name, key, fallback=float("nan")):
    """metrics[key] of another entry's file (for a relative threshold); in a --fast run a missing file gives nan."""
    try:
        return read_file(ctx.find(name))[1][key]
    except FileNotFoundError:
        if ctx is not None and ctx.fast:
            return fallback
        raise


def _executor(chunk_fn, horizon, execute=None):
    """Receding horizon executing `execute` steps of each plan, or temporal ensembling (execute=None)."""
    from r101.learn.act import ChunkExecutor
    if execute is None:
        return ChunkExecutor(chunk_fn, horizon, mode="ensemble")
    return ChunkExecutor(chunk_fn, horizon, mode="receding", execute=execute)


def _ms_per_chunk(chunk_fns, obs):
    """{name: median milliseconds to plan one chunk from obs on this CPU} for a dict of chunk functions, timed in
    turn, one call each per round (after a warm-up call), so that every one meets the same load on a shared machine."""
    times = {name: [] for name in chunk_fns}
    for name, fn in chunk_fns.items():
        fn(obs)
    for _ in range(core.scaled(30, 2)):
        for name, fn in chunk_fns.items():
            start = time.perf_counter()
            fn(obs)
            times[name].append(1000 * (time.perf_counter() - start))
    return {name: float(np.median(t)) for name, t in times.items()}


def _reach_rates(policy):
    """Success, collision and timeout rates on the reaching task, and the share of episodes passing each side."""
    from r101.learn.bc import evaluate_reach
    r = evaluate_reach(policy, core.scaled(REACH_EPISODES, 5), seed=EVAL_SEED)
    sides = np.asarray(r["sides"])
    left, right = float(np.mean(sides == -1)), float(np.mean(sides == 1))
    return {"success": float(r["success"]), "collision": float(r["collision"]), "timeout": float(r["timeout"]),
            "left": left, "right": right, "rarer_side": min(left, right)}


class _ActionLog:
    """A policy wrapper that keeps every action the policy returns, per episode (for the smoothness of the motion)."""

    def __init__(self, policy):
        self.policy, self.episodes = policy, []

    def reset(self):
        if hasattr(self.policy, "reset"):
            self.policy.reset()
        self.episodes.append([])

    def __call__(self, features):
        action = np.asarray(self.policy(features), dtype=float)
        self.episodes[-1].append(action.copy())
        return action

    def action_change(self):
        """Mean size of the change of the commanded motion (dx, dy, dz) from one step to the next."""
        steps = [np.linalg.norm(np.diff(np.array(a)[:, :3], axis=0), axis=1) for a in self.episodes if len(a) > 1]
        return float(np.concatenate(steps).mean())


def _stalled(run):
    """A stall: a failure at the time limit, the hand within 5 mm of where it ended for the last 20 steps, the
    gripper open, the target cube on the table and the hand not parked (Task 6's definition)."""
    s = run["states"]
    if run["success"] or run["reason"] != "time limit" or run["parked"]:
        return False
    still = np.linalg.norm(s[-21:, :3] - s[-1, :3], axis=1).max() < 0.005
    return bool(still and s[-1, 3] > 0.06 and s[-1, 6] < 0.03)


def _end(run):
    """How one pick-and-place episode ended: "success", "parked", "stalled" (_stalled) or "other"."""
    return "success" if run["success"] else "parked" if run["parked"] else "stalled" if _stalled(run) else "other"


def _pick_rates(policy, expert=None, expert_dims=(), each=False):
    """r101.learn.bc.evaluate_pick on PICK_EPISODES layouts, plus the stall share, where the stalls end, why episodes
    end, and how much the commanded motion changes per step; plain numbers and lists only. With each, also "each":
    per layout, in evaluation order, how the episode ended (_end), whether it ended parked and whether the hand ended
    within 2 cm of the cube horizontally (for comparing two policies layout by layout)."""
    from r101.learn.bc import evaluate_pick
    log = _ActionLog(policy)
    r = evaluate_pick(log, core.scaled(PICK_EPISODES, 2), seed=EVAL_SEED, expert=expert, expert_dims=expert_dims)
    runs = r["episodes"]
    stalls = [e for e in runs if _stalled(e)]
    out = {k: r[k] for k in ("above", "reached", "lifted", "success", "ended_above", "parked",
                             "median_final_distance", "fill_ins")}
    out["stalled"] = len(stalls) / len(runs)
    out["stall_distance"] = float(np.median([e["final_distance"] for e in stalls])) if stalls else None
    out["stall_height"] = float(np.median([e["states"][-1, 2] - e["states"][-1, 6] for e in stalls])) if stalls else None
    # every way an episode can end, 0 when none did, so that the keys do not depend on the run
    whys = sorted(set(PICK_END_REASONS) | {e["reason"] for e in runs})
    out["reasons"] = {why: sum(e["reason"] == why for e in runs) / len(runs) for why in whys}
    out["mean_steps"] = float(np.mean([e["steps"] for e in runs]))
    out["action_change"] = log.action_change()
    out["per_task"] = {f"{cube} cube, {zone} zone": v for (cube, zone), v in r["per_task"].items()}
    out["episodes"] = len(runs)
    if each:
        out["each"] = {"end": [_end(e) for e in runs], "parked": [bool(e["parked"]) for e in runs],
                       "ended_above": [bool(e["ended_above"]) for e in runs]}
    return out


def _budget(model, steps):
    """What a trained network cost: its number of parameters and the gradient steps that trained it. With the
    training time and metrics["threads"], so that a lesson compares policies of known size and budget."""
    return {"n_parameters": int(sum(p.numel() for p in model.parameters())), "gradient_steps": int(steps)}


def _epoch_steps(rows, epochs, batch_size=256):
    """Gradient steps of `epochs` passes over `rows` rows in minibatches (bc_train and act_train take one per
    minibatch, the last one possibly short)."""
    return epochs * -(-rows // batch_size)


def _upper_bound_note(key, bound, shows):
    """An entry's note for an upper bound: when a run misses it, say what the bound protects (the refusal itself
    reads "<key> <value> is <x> above the threshold <bound>")."""
    def note(metrics):
        if metrics[key] <= bound:
            return []
        return [f"{key} is an upper bound here: the lesson shows {shows}; this run's {key} {metrics[key]:.4g} is "
                f"above {bound}, so it no longer does"]
    return note


# --- the reaching task (Parts 16 and 17: cloning, chunks, ACT; Part 18: diffusion and flow) ---------------------

def _train_reach_bc(ctx):
    """Single-step cloning on the two-sided demonstrations: feedback lets it re-decide at the fork every step."""
    from r101.learn.bc import bc_train, save_bc
    d, s = _demos(ctx, "reach_demos.npz"), REACH_BC
    epochs = core.scaled(s["epochs"], 2)
    clock = _Clock()
    policy, model, norms, log = bc_train(d["obs"], d["action"], epochs, s["batch_size"], s["lr"], tuple(s["hidden"]),
                                         ctx.device, ctx.seed, s["loss"])
    metrics = {**clock.read(), **_budget(model, _epoch_steps(len(d["obs"]), epochs, s["batch_size"])),
               **_reach_rates(policy), "loss": log["loss"]}
    config = {"demos": "reach_demos.npz", **s, "epochs": epochs, "evaluation": REACH_EVALUATION}
    return Built(config, metrics, lambda path, c, m: save_bc(path, model.cpu(), norms, c, m))


def _train_reach_chunk(ctx):
    """Chunk regression (ChunkMLP) on the two-sided demonstrations: the plan made on the stem averages the sides.
    Also: the same run open loop, re-planning every 8 steps and with temporal ensembling; trained on one side only;
    and open loop against the chunk's length."""
    from r101.envs.reach2d import collect_reach_demos
    from r101.learn.act import act_chunk_fn, act_train, save_act
    d, s = _demos(ctx, "reach_demos.npz"), REACH_CHUNK
    H, epochs = s["horizon"], core.scaled(s["epochs"], 2)

    def fit(demos, horizon):  # (model, normalizers, its parameters and gradient steps)
        model, norms, _ = act_train(demos["obs"], demos["action"], demos["episode"], horizon, epochs,
                                    recon=s["recon"], use_latent=False, hidden=tuple(s["hidden"]), device=ctx.device,
                                    seed=ctx.seed)
        return model, norms, _budget(model, _epoch_steps(len(demos["obs"]), epochs))

    def rates(demos, horizon):  # a ChunkMLP fitted to demos, run open loop: rates, budget and training time
        clock = _Clock()
        model, norms, budget = fit(demos, horizon)
        training = clock.read()
        return {**_reach_rates(_executor(act_chunk_fn(model, norms, ctx.device), horizon, horizon)), **budget,
                **training}

    clock = _Clock()
    model, norms, budget = fit(d, H)
    training = clock.read()
    plan = act_chunk_fn(model, norms, ctx.device, sample_z=False)
    metrics = {**training, **budget, **_reach_rates(_executor(plan, H, H)),
               "execute_8": _reach_rates(_executor(plan, H, 8)), "ensemble": _reach_rates(_executor(plan, H))}
    one_sided = collect_reach_demos(core.scaled(200, 10), seed=0, sides=(-1,))
    metrics["one_side"] = rates(one_sided, H)
    metrics["by_horizon"] = {str(h): rates(d, h) for h in s["horizons"]}
    metrics["by_horizon"][str(H)] = {k: metrics[k] for k in metrics["one_side"]}
    metrics["one_side_success"] = metrics["one_side"]["success"]
    config = {"demos": "reach_demos.npz", **s, "epochs": epochs, "execution": "receding, 16 of 16 (open loop)",
              "one_side_demos": "collect_reach_demos(200, seed=0, sides=(-1,))", "evaluation": REACH_EVALUATION}
    return Built(config, metrics, lambda path, c, m: save_act(path, model.cpu(), norms, c, m))


def _act_posterior(model, norms, d, horizon):
    """How ACT's posterior separates the sides on the stem (the rows before the fork, which falls at step 9): the
    posterior means projected on the unit vector u from the left side's mean to the right side's, the share of rows
    whose sign agrees with their side, the latent dimensions in use; and where the plan decoded from the start with z
    at each side's mean (and at z = 0) ends when run open loop."""
    from r101.envs.reach2d import GOAL, START, Reach2D
    from r101.learn.act import make_chunks
    first = np.flatnonzero(np.diff(d["episode"], prepend=-1))
    on_stem = np.arange(len(d["episode"])) - first[d["episode"]] < 9
    _, chunks, mask = make_chunks(d["obs"], d["action"], d["episode"], horizon)
    device = next(model.parameters()).device
    tensor = lambda x: torch.as_tensor(x, device=device)
    with torch.no_grad():
        mu, logvar = model.encode(tensor(norms["obs"](d["obs"])), tensor(norms["act"](chunks)), tensor(mask))
    mu, logvar = mu.cpu().numpy()[on_stem], logvar.cpu().numpy()[on_stem]
    side = d["side"][d["episode"]][on_stem]
    left, right = mu[side == -1].mean(0), mu[side == 1].mean(0)
    u = (right - left) / np.linalg.norm(right - left)
    kl_per_dim = (0.5 * (mu**2 + np.exp(logvar) - 1.0 - logvar)).mean(0)
    out = {"agree": float(np.mean(np.sign(mu @ u) == side)), "left": float(left @ u), "right": float(right @ u),
           "gap": float(right @ u - left @ u), "active_dims": int((kl_per_dim > 0.05).sum()),
           "stem_rows": int(on_stem.sum())}
    x = tensor(norms["obs"](np.concatenate([START, GOAL])[None]))
    for name, z in (("left", left), ("right", right), ("zero", np.zeros_like(left))):
        with torch.no_grad():
            plan = model.decode(x, tensor(z[None].astype(np.float32))).cpu().numpy()[0]
        env = Reach2D()
        env.reset(start=START)
        collided = [env.step(a)[3]["collided"] for a in np.clip(norms["act"].inverse(plan), -1, 1)]
        out[f"decode_{name}"] = {"end_x": float(env.pos[0]), "end_y": float(env.pos[1]), "collided": any(collided)}
    return out


def _train_reach_act(ctx):
    """ACT with a light KL weight, z sampled for every chunk, plans run to their end; with z = 0, re-planning every
    8 steps and temporal ensembling; the posterior's separation of the sides; and the collapsed control, the same
    network trained with a large KL weight."""
    from r101.learn.act import act_chunk_fn, act_train, save_act
    d, s = _demos(ctx, "reach_demos.npz"), REACH_ACT
    H, epochs = s["horizon"], core.scaled(s["epochs"], 2)

    def fit(beta):
        return act_train(d["obs"], d["action"], d["episode"], H, epochs, beta=beta, recon=s["recon"],
                         d_model=s["d_model"], device=ctx.device, seed=ctx.seed)

    def evaluate(model, norms):
        plan = lambda z: act_chunk_fn(model, norms, ctx.device, sample_z=z, seed=EVAL_SEED)
        return {**_reach_rates(_executor(plan(True), H, H)), "zero_z": _reach_rates(_executor(plan(False), H, H)),
                "execute_8": _reach_rates(_executor(plan(True), H, 8)), "ensemble": _reach_rates(_executor(plan(True), H)),
                "posterior": _act_posterior(model, norms, d, H)}

    steps = _epoch_steps(len(d["obs"]), epochs)
    clock = _Clock()
    model, norms, log = fit(s["beta"])
    training = clock.read()
    metrics = {**training, **_budget(model, steps), **evaluate(model, norms), "kl": log["kl"][-1],
               "recon": log["recon"][-1], "loss": log["loss"]}
    clock = _Clock()
    collapsed, collapsed_norms, collapsed_log = fit(s["collapsed_beta"])
    metrics["collapsed"] = {"beta": s["collapsed_beta"], **clock.read(), **_budget(collapsed, steps),
                            **evaluate(collapsed, collapsed_norms), "kl": collapsed_log["kl"][-1],
                            "recon": collapsed_log["recon"][-1]}
    metrics["zero_z_success"] = metrics["zero_z"]["success"]
    metrics["posterior_gap"] = metrics["posterior"]["gap"]
    metrics["collapsed_collision"] = metrics["collapsed"]["collision"]
    metrics["collapsed_gap"] = metrics["collapsed"]["posterior"]["gap"]
    config = {"demos": "reach_demos.npz", **s, "epochs": epochs, "latent_dim": 16, "n_heads": 4, "n_layers": 2,
              "execution": "receding, 16 of 16; z ~ N(0, I) drawn for every chunk", "evaluation": REACH_EVALUATION}
    return Built(config, metrics, lambda path, c, m: save_act(path, model.cpu(), norms, c, m))


def _reach_generative_entry(kind):
    """A training function: a diffusion ("ddpm") or flow-matching ("flow") chunk policy on the two-sided
    demonstrations, evaluated with each sampler and step count Part 18 compares, open loop and re-planning every
    8 steps, with the time to plan one chunk on this CPU."""
    def train(ctx):
        from r101.envs.reach2d import GOAL, START
        from r101.learn.diffusion import make_chunk_policy, policy_train, save_generative
        d, s = _demos(ctx, "reach_demos.npz"), REACH_GENERATIVE[kind]
        H, steps = s["horizon"], core.scaled(s["steps"], 20)
        clock = _Clock()
        model, norms, extras, log = policy_train(kind, d["obs"], d["action"], d["episode"], H, steps,
                                                 hidden=s["hidden"], device=ctx.device, seed=ctx.seed)
        training = clock.read()
        start = np.concatenate([START, GOAL])
        samplers, plans = {}, {}
        for sampler, n in SAMPLERS[kind]:
            plan = lambda: make_chunk_policy(sampler, model, norms, extras, n, ctx.device, seed=EVAL_SEED)
            samplers[f"{sampler}-{n}"] = {**_reach_rates(_executor(plan(), H, H)),
                                          "execute_8": _reach_rates(_executor(plan(), H, 8))}
            plans[f"{sampler}-{n}"] = plan()
        for name, ms in _ms_per_chunk(plans, start).items():
            # the width goes with every time: the two reaching entries' networks differ (256 and 128 wide), so
            # their times are not like for like
            samplers[name].update(ms_per_chunk=ms, network_width=s["hidden"])
        main = "{}-{}".format(*SAMPLERS[kind][0])
        metrics = {**training, **_budget(model, steps),
                   **{k: v for k, v in samplers[main].items() if k != "execute_8"},
                   "sampler": main, "samplers": samplers, "inference_threads": torch.get_num_threads(),
                   "loss": log["loss"]}
        for name, r in samplers.items():
            metrics[f"{name.replace('-', '')}_success"] = r["success"]
        config = {"demos": "reach_demos.npz", **s, "steps": steps, "T": extras["T"],
                  "execution": "receding, 16 of 16 (open loop)", "evaluation": REACH_EVALUATION}
        return Built(config, metrics, lambda path, c, m: save_generative(path, model.cpu(), {**c, **extras}, m,
                                                                        norms))
    return train


# --- pick-and-place (Part 16: cloning and DAgger; Parts 17 and 18: chunk policies) ------------------------------

def _pick_bc_fit(ctx, demos, episodes, seed, hidden=None, adam_steps=None):
    """Cloning from the first `episodes` demonstrations for about PICK_BC["adam_steps"] Adam steps (or `adam_steps`),
    whatever the size, with PICK_BC's network unless `hidden` is given: (policy_fn, model, normalizers, sizes, budget
    and the final training loss, the last epoch's mean MSE in normalised action units)."""
    from r101.learn.bc import bc_train, pick_dataset
    s = PICK_BC
    obs, act = pick_dataset(demos, episodes=episodes)
    batches = -(-len(obs) // s["batch_size"])
    epochs = max(1, round(core.scaled(adam_steps or s["adam_steps"], 40) / batches))
    policy, model, norms, log = bc_train(obs, act, epochs, s["batch_size"], s["lr"], tuple(hidden or s["hidden"]),
                                         ctx.device, seed, s["loss"])
    return policy, model, norms, {"demos": episodes, "rows": len(obs), "epochs": epochs, "adam_steps": epochs * batches,
                                  **_budget(model, epochs * batches), "final_loss": log["loss"][-1]}


def _held_out_mse(model, norms, obs, act):
    """Mean squared error of a cloning network on demonstrations it was not trained on, in normalised action units
    (the training loss's units, with the training set's normalisers)."""
    device = next(model.parameters()).device
    with torch.no_grad():
        x = torch.as_tensor(norms["obs"](obs), device=device)
        y = torch.as_tensor(norms["act"](act), device=device)
        return float(torch.nn.functional.mse_loss(model(x), y))


HELD_OUT = [40, 777]  # the held-out demonstrations of the cloning networks: collect_pick_demos(40, seed=777)


def _held_out_set(spec=HELD_OUT):
    """(obs, act, description) of the held-out demonstrations collect_pick_demos(n, seed=s), n shrunk in --fast."""
    from r101.expert import collect_pick_demos
    from r101.learn.bc import pick_dataset
    n, seed = core.scaled(spec[0], 2), spec[1]
    obs, act = pick_dataset(collect_pick_demos(n, seed=seed))
    return obs, act, {"demos": f"collect_pick_demos({n}, seed={seed})", "rows": len(obs),
                      "units": "mean squared error in normalised action units, the training loss's, with each "
                               "network's training normalisers"}


def _cloning_run(ctx, demos, episodes, seed, held=None, hidden=None, adam_steps=None):
    """One cloning network (_pick_bc_fit) as the curve and the size control store it: its seed, training time, size
    and final loss, its error on the held-out demonstrations `held` = (obs, act) if given, and its rates."""
    clock = _Clock()
    policy, model, norms, size = _pick_bc_fit(ctx, demos, episodes, seed, hidden=hidden, adam_steps=adam_steps)
    run = {"seed": seed, **clock.read(), **size}
    if held is not None:
        run["held_mse"] = _held_out_mse(model, norms, *held)
    return {**run, **_pick_rates(policy)}


STALL_PUSH = {"layouts": 200, "seed": EVAL_SEED, "low_below": 0.03, "offsets_mm": [-10, -5, 10], "after_still": 5}


def stall_push(policy, layouts=200, seed=EVAL_SEED, low_below=0.03, offsets_mm=(-10, -5, 10), after_still=5):
    """Part 16's push test of where a cloning policy stalls. Run `policy` on eval_seeds(layouts, seed) and class each
    stall (_stalled) as low or high by the hand's height above the cube's centre at rest (low: below `low_below`
    metres). Replay every low stall to `after_still` steps into its final still stretch, push the hand: for one
    control step command it `offset` mm up or down (the scene's own controller moves the commanded hand position by
    that much and the arm follows; the policy keeps its grip output), then hand control back to the policy. Count the
    low stalls that then succeed, per offset. A low stall whose replay does not reach the recorded state at the push
    step (possible on another machine or library build) is skipped and counted in "replay_mismatched" (None in
    "succeeded_each"): this is a reported measurement without a threshold, so it never aborts a rebuild."""
    from r101.envs.tabletop import ACTION_STEP, PickPlace
    from r101.learn.bc import evaluate_pick, pick_features
    runs = evaluate_pick(policy, layouts, seed=seed)["episodes"]
    height = lambda state: float(state[2] - state[6])  # hand point above the target cube's centre
    stalls = [run for run in runs if _stalled(run)]
    low = [run for run in stalls if height(run["states"][-1]) < low_below]
    high = [height(run["states"][-1]) for run in stalls if height(run["states"][-1]) >= low_below]
    env = PickPlace()

    def pushed(run, offset_mm):  # (succeeded, hand height change over the push step in mm); None: replay mismatch
        s = run["states"]
        moving = np.flatnonzero(np.linalg.norm(s[:, :3] - s[-1, :3], axis=1) >= 0.005)
        t_push = (moving[-1] + 1 if len(moving) else 0) + after_still  # steps into the final still stretch
        obs, done, t, change = env.reset(seed=run["seed"], task=run["task"]), False, 0, None
        while not done:
            action = np.array(policy(pick_features(obs)), dtype=float)
            if t == t_push:
                if not np.allclose(obs["state"], s[t]):
                    return None  # the replay left the recorded episode
                action[:3] = [0.0, 0.0, offset_mm / 1000 / ACTION_STEP]
            before = height(obs["state"])
            obs, _, done, info = env.step(action)
            if t == t_push:
                change = 1000 * (height(obs["state"]) - before)
            t += 1
        return bool(info["success"]), change

    results = {str(mm): [pushed(run, mm) for run in low] for mm in offsets_mm}
    mismatched = sum(any(r[i] is None for r in results.values()) for i in range(len(low)))
    if mismatched:
        print(f"   stall_push: {mismatched} of the {len(low)} low stalls did not replay exactly (another machine or "
              "library build?) and were skipped; the counts are over the others", flush=True)
    kept = {mm: [x for x in r if x is not None] for mm, r in results.items()}
    rest = [height(run["states"][-1]) for run in low]
    return {"layouts": f"eval_seeds({len(runs)}, {seed})", "episodes": len(runs), "seed": seed,
            "success": sum(run["success"] for run in runs), "stalled_low": len(low), "stalled_high": len(high),
            "other": sum(not run["success"] for run in runs) - len(stalls),
            "low_below_m": low_below, "low_rest_height_m": rest,
            "low_rest_height_median_m": float(np.median(rest)) if rest else None,
            "low_rest_height_range_m": [min(rest), max(rest)] if rest else None,
            "high_rest_height_range_m": [min(high), max(high)] if high else None,
            "offsets_mm": list(offsets_mm),
            "succeeded": {mm: sum(ok for ok, _ in r) for mm, r in kept.items()},
            "succeeded_each": {mm: [None if x is None else x[0] for x in r] for mm, r in results.items()},
            "height_change_mm_median": {mm: float(np.median([c for _, c in r])) if r else None
                                        for mm, r in kept.items()},
            "replay_mismatched": mismatched,
            "push_step": f"{after_still} steps into the final still stretch",
            "note": "For each low stall the episode is replayed exactly up to the stall, the hand is pushed once (its "
                    "commanded position moved by the offset for one control step), and the same policy then acts "
                    "alone: whether the episode succeeds shows where the learned motion would have to stop for its "
                    "grip to close."}


def _push_note(metrics):
    """pick_bc_300: the stall push test, a reported measurement (no threshold); the counts are over the low stalls
    that replayed exactly (all of them on the build machine)."""
    p = metrics["stall_push"]
    skipped = p.get("replay_mismatched", 0)
    pushed = ", ".join(f"{int(mm):+d} mm: {n} of {p['stalled_low'] - skipped} succeed"
                       for mm, n in p["succeeded"].items())
    where = "each low stall" if not skipped else f"each of the {p['stalled_low'] - skipped} that replayed exactly " \
                                                 f"({skipped} skipped)"
    return [f"stall push ({p['layouts']}, no threshold): success {p['success']}, stalled low {p['stalled_low']}, "
            f"high {p['stalled_high']}, other {p['other']}; pushed once at {where}, {pushed}"]


def _pick_bc_entry(episodes, push=False):
    """A training function: cloning from the first `episodes` of pick_demos.npz, evaluated plainly and with the
    expert deciding the grip, or moving the hand; with push, also Part 16's stall_push (a reported measurement, no
    threshold)."""
    def train(ctx):
        from r101.expert import relabel
        from r101.learn.bc import save_bc
        demos = _demos(ctx, "pick_demos.npz")
        clock = _Clock()
        policy, model, norms, size = _pick_bc_fit(ctx, demos, episodes, ctx.seed)
        metrics = {**clock.read(), **size, **_pick_rates(policy)}
        metrics["expert_grip"] = _pick_rates(policy, relabel, (3,))
        metrics["expert_motion"] = _pick_rates(policy, relabel, (0, 1, 2))
        metrics["expert_grip_success"] = metrics["expert_grip"]["success"]
        metrics["expert_motion_success"] = metrics["expert_motion"]["success"]
        if push:
            p = STALL_PUSH
            metrics["stall_push"] = stall_push(policy, core.scaled(p["layouts"], 2), p["seed"], p["low_below"],
                                               p["offsets_mm"], p["after_still"])
        config = {"demos": "pick_demos.npz", "episodes": episodes, **PICK_BC, "epochs": size["epochs"],
                  "evaluation": PICK_EVALUATION, "hybrid": "expert = r101.expert.relabel; grip (3,), motion (0, 1, 2)"}
        return Built(config, metrics, lambda path, c, m: save_bc(path, model.cpu(), norms, c, m))
    return train


def _train_pick_bc_curve(ctx):
    """Part 16's curve: success (and the stages, parked and stalled shares) of cloning against the number of
    demonstrations, on three training seeds from --seed on; at 300 demonstrations on eight seeds, each network's
    whole record kept (with its final loss and held-out error: pick_size_control's small column). No network is
    kept: the file holds measurements only."""
    demos = _demos(ctx, "pick_demos.npz")
    sizes = PICK_CURVE["sizes"] if not ctx.fast else [10, 300]
    seeds = [ctx.seed + i for i in range(PICK_CURVE["seeds"] if not ctx.fast else 1)]
    first, last = sizes.index(min(sizes, key=lambda n: abs(n - 20))), len(sizes) - 1
    held_obs, held_act, held_out = _held_out_set()  # for the networks at 300 demonstrations (the size control's)
    keys = ("success", "above", "reached", "lifted", "ended_above", "parked", "stalled", "median_final_distance",
            "action_change")
    metrics = {"sizes": sizes, "seeds": seeds, "rows": [], "adam_steps": [], "gradient_steps": [],
               "train_cpu_seconds": [], "train_wall_seconds": [], **{k: [] for k in keys}}
    at_300 = {}  # seed -> the whole record of each network at sizes[last]
    for n in sizes:
        rows = {k: [] for k in (*keys, "train_cpu_seconds", "train_wall_seconds")}
        for seed in seeds:
            r = _cloning_run(ctx, demos, n, seed, (held_obs, held_act) if n == sizes[last] else None)
            for k in rows:
                rows[k].append(r[k])
            if n == sizes[last]:
                at_300[seed] = r
            print(f"   {n:3d} demonstrations, seed {seed}: success {r['success']:.2f}, parked {r['parked']:.2f}, "
                  f"stalled {r['stalled']:.2f}", flush=True)
        for k, v in rows.items():
            metrics[k].append(v)
        metrics["rows"].append(r["rows"])
        metrics["adam_steps"].append(r["adam_steps"])
        metrics["gradient_steps"].append(r["gradient_steps"])
        metrics["n_parameters"] = r["n_parameters"]  # one network shape at every size
    metrics["mean_success"] = [float(np.mean(v)) for v in metrics["success"]]
    metrics["gain_300_over_20"] = metrics["mean_success"][last] - metrics["mean_success"][first]
    # 300 demonstrations on more seeds (the curve's own seeds, then more): cloning's own spread, which Part 16 quotes;
    # every network's whole record is kept ("runs", with its final loss and held-out error), and pick_size_control
    # takes these networks as its small column instead of training them again
    more = [ctx.seed + i for i in range(PICK_CURVE["more_seeds_300"] if not ctx.fast else len(seeds) + 1)]
    for seed in more:
        if seed not in at_300:  # the curve's own seeds are measured above
            at_300[seed] = _cloning_run(ctx, demos, sizes[last], seed, (held_obs, held_act))
            r = at_300[seed]
            print(f"   {sizes[last]:3d} demonstrations, seed {seed}: success {r['success']:.2f}, parked "
                  f"{r['parked']:.2f}, stalled {r['stalled']:.2f}", flush=True)
    runs = [at_300[seed] for seed in more]
    columns = ("success", "stalled", "parked", "lifted")
    metrics["more_seeds_300"] = {
        "demos": sizes[last], "seeds": more, **{k: [r[k] for r in runs] for k in (*columns, "train_wall_seconds")},
        "mean": {k: float(np.mean([r[k] for r in runs])) for k in columns},
        "range": {k: [min(r[k] for r in runs), max(r[k] for r in runs)] for k in columns},
        "note": f"seeds {seeds} are the curve's own {sizes[last]}-demonstration points; the others are trained and "
                "evaluated here in the same way (the other sizes rest on the curve's seeds only)",
        "n_parameters": runs[0]["n_parameters"], "gradient_steps": runs[0]["gradient_steps"],
        "final_loss": [r["final_loss"] for r in runs], "held_mse": [r["held_mse"] for r in runs],
        "held_out": held_out, "runs": runs}
    config = {"demos": "pick_demos.npz", **PICK_BC, "sizes": sizes, "seeds": seeds, "evaluation": PICK_EVALUATION,
              "more_seeds_300": more, "held_out": HELD_OUT,
              "note": "measurements only; each point is pick_bc_<n>'s training function at that seed"}
    return Built(config, metrics, lambda path, c, m: torch.save({"state_dict": {}, "config": c, "metrics": m}, path))


def _train_pick_dagger(ctx):
    """DAgger from the first 20 demonstrations (r101.learn.bc.dagger, its own evaluation each round), then the final
    policy and cloning from the same 20 trained for as many Adam steps, both on the common evaluation layouts."""
    from r101.envs.tabletop import PickPlace
    from r101.expert import relabel
    from r101.learn.bc import bc_train, dagger, pick_dataset, save_bc
    demos, s, b = _demos(ctx, "pick_demos.npz"), PICK_DAGGER, PICK_BC
    obs, act = pick_dataset(demos, episodes=s["demos"])
    rounds, per_round, epochs = core.scaled(s["rounds"], 1), core.scaled(s["episodes_per_round"], 2), \
        core.scaled(s["epochs"], 2)
    clock = _Clock()
    policy, log = dagger(PickPlace, relabel, obs, act, rounds, per_round, epochs, beta=s["beta"], seed=ctx.seed,
                         eval_episodes=core.scaled(PICK_EPISODES, 2), batch_size=b["batch_size"], lr=b["lr"],
                         hidden=tuple(b["hidden"]), device=ctx.device, loss=b["loss"])
    training = clock.read()  # includes the evaluation of every round (dagger's own)
    steps = epochs * -(-log["dataset_size"][-1] // b["batch_size"])  # Adam steps of DAgger's final network
    batches = -(-len(obs) // b["batch_size"])
    matched_epochs = max(1, round(steps / batches))
    clock = _Clock()
    cloning, *_ = bc_train(obs, act, matched_epochs, b["batch_size"], b["lr"], tuple(b["hidden"]), ctx.device, ctx.seed,
                           b["loss"])
    matched_training = clock.read()
    metrics = {**training, **_pick_rates(policy, each=True), "adam_steps": steps, "labels": log["dataset_size"][-1],
               **_budget(policy.model, steps),  # the final network's; it is retrained from scratch every round
               "gradient_steps_all_rounds": sum(epochs * -(-n // b["batch_size"]) for n in log["dataset_size"])}
    metrics["matched"] = {**_pick_rates(cloning, each=True), "epochs": matched_epochs,
                          "adam_steps": matched_epochs * batches, **matched_training,
                          **_budget(cloning.model, matched_epochs * batches)}
    metrics["parked_drop"] = metrics["matched"]["parked"] - metrics["parked"]
    metrics["above_gain"] = metrics["above"] - metrics["matched"]["above"]
    metrics.update(_dagger_layouts(metrics.pop("each"), metrics["matched"].pop("each"), metrics["parked_drop"]))
    metrics["seed_runs"] = PICK_DAGGER_SEED_RUNS
    metrics["above_gain_range"] = [min(PICK_DAGGER_SEED_RUNS["above_gain"]), max(PICK_DAGGER_SEED_RUNS["above_gain"])]
    metrics["parked_drop_range"] = [min(PICK_DAGGER_SEED_RUNS["parked_drop"]),
                                    max(PICK_DAGGER_SEED_RUNS["parked_drop"])]
    metrics["seed_runs_source"] = PICK_DAGGER_SEED_RUNS["source"]
    metrics["log"] = log
    metrics["log_evaluation"] = f"eval_seeds({core.scaled(PICK_EPISODES, 2)}, {ctx.seed}): dagger evaluates on " \
                                "layouts from its training seed"
    config = {"demos": "pick_demos.npz", **s, "rounds": rounds, "episodes_per_round": per_round, "epochs": epochs,
              "expert": "r101.expert.relabel", **{k: v for k, v in b.items() if k != "adam_steps"},
              "evaluation": PICK_EVALUATION}
    return Built(config, metrics, lambda path, c, m: save_bc(path, policy.model.cpu(), policy.normalizers, c, m))


def _dagger_layouts(dagger_each, matched_each, parked_drop):
    """DAgger and matched cloning compared layout by layout (the same evaluation layouts, in the same order): how
    each layout ended under the one and the other, how many layouts on which cloning parks DAgger stalls on (and on
    how many of those it stalls with the hand within 2 cm of the cube horizontally), with the base rates beside that
    count (DAgger's stall share on the layouts where cloning parked, on those where it did not, and on all), and the
    episode noise of the parking drop (its standard error, paired over the layouts; the chance that a rebuild whose
    true drop is this run's measures a drop below 0, the threshold, by the normal approximation)."""
    from math import erf, sqrt
    ends = ("success", "parked", "stalled", "other")
    pairs = list(zip(matched_each["end"], dagger_each["end"]))
    crosstab = {m: {d: sum(p == (m, d) for p in pairs) for d in ends} for m in ends}
    to_stall = [i for i, (m, d) in enumerate(pairs) if m == "parked" and d == "stalled"]
    parked = sum(m == "parked" for m, _ in pairs)
    elsewhere = [d for m, d in pairs if m != "parked"]  # DAgger's ends where cloning did not park
    share = lambda n, of: n / of if of else None
    diff = np.array(matched_each["parked"], dtype=float) - np.array(dagger_each["parked"], dtype=float)
    se = float(diff.std(ddof=1) / np.sqrt(len(diff))) if len(diff) > 1 else float("nan")
    chance = 0.5 * (1 + erf(-parked_drop / (se * sqrt(2)))) if se > 0 else float(parked_drop < 0)
    return {"parked_to_stalled": {
                "count": len(to_stall), "cloning_parked": parked,
                "dagger_stalled": sum(d == "stalled" for _, d in pairs),
                "within_2_cm": sum(dagger_each["ended_above"][i] for i in to_stall), "layouts": len(pairs),
                "ends": {"rows": "matched cloning", "columns": "DAgger", "counts": crosstab},
                "matched_ends": matched_each["end"], "dagger_ends": dagger_each["end"],
                "cloning_did_not_park": len(elsewhere),
                "dagger_stalled_where_cloning_did_not_park": elsewhere.count("stalled"),
                "dagger_stall_share": {"where_cloning_parked": share(len(to_stall), parked),
                                       "where_cloning_did_not_park": share(elsewhere.count("stalled"), len(elsewhere)),
                                       "all_layouts": share(sum(d == "stalled" for _, d in pairs), len(pairs))}},
            "parked_drop_noise": {
                "standard_error": se, "refusal_chance": chance,
                "how": "standard error of the per-layout difference (matched parked minus DAgger parked) over the "
                       "evaluation layouts; refusal_chance = P(measured drop < 0) for a rebuild whose true drop is "
                       "this run's, normal approximation, episode noise only (not the spread over training seeds)"}}


def _dagger_note(metrics):
    """The seed runs beside this run, where they come from, and whether this run reproduces its seed's recorded
    values; how many of cloning's parked layouts DAgger stalls on."""
    r = PICK_DAGGER_SEED_RUNS
    lines = [f"seed runs {r['seeds']}: above_gain {r['above_gain']}, parked_drop {r['parked_drop']}; shipped seed "
             f"{r['shipped']} ({r['rule']})", r["source"]]
    p = metrics["parked_to_stalled"]
    s = {k: "-" if v is None else f"{v:.2f}" for k, v in p["dagger_stall_share"].items()}
    lines.append(f"layout by layout: of the {p['cloning_parked']} layouts on which matched cloning parks, DAgger "
                 f"stalls on {p['count']} ({p['within_2_cm']} of them within 2 cm of the cube horizontally); "
                 f"DAgger's stall share there {s['where_cloning_parked']}, where cloning did not park "
                 f"{s['where_cloning_did_not_park']}, on all layouts {s['all_layouts']}")
    if metrics["seed"] in r["seeds"]:
        i = r["seeds"].index(metrics["seed"])
        same = all(round(metrics[k], 2) == r[k][i] for k in ("above_gain", "parked_drop"))
        lines.append(f"this run {'reproduces' if same else 'differs from'} seed {metrics['seed']}'s recorded values"
                     + ("" if same else " (another machine, thread count or library build: expect the seed spread)"))
    return lines


PICK_CHUNK = {  # chosen by measurement on training seeds: see tools/train/README.md
    "act": {"horizon": 16, "epochs": 30, "beta": 0.01, "d_model": 64, "sample_z": True, "execute": 8,
            "recon": "l1"},  # act_train's default, passed and stored so that a lesson prints it from the file
    "ddpm": {"horizon": 16, "steps": 5000, "hidden": 256, "sampler": "ddpm", "sample_steps": 100, "execute": 8},
    "flow": {"horizon": 16, "steps": 5000, "hidden": 256, "sampler": "flow", "sample_steps": 10, "execute": 8},
}
PICK_CHUNK_ALTERNATIVES = {  # also measured and stored: (name, sampler or z, sample steps, execute; None = ensemble)
    "act": [("zero_z", False, None, 8), ("open_loop", True, None, 16), ("zero_z_ensemble", False, None, None),
            ("replan_every_step", True, None, 1)],
    "ddpm": [("ddim20", "ddim", 20, 8), ("open_loop", "ddpm", 100, 16)],
    "flow": [("flow5", "flow", 5, 8), ("open_loop", "flow", 10, 16), ("replan_every_step", "flow", 10, 1)],
}
BC_300_KEYS = ("success", "above", "reached", "lifted", "ended_above", "parked", "stalled", "median_final_distance",
               "action_change", "per_task", "reasons", "episodes", "mean_steps", "stall_distance", "stall_height")


def _pick_controls(ctx, kind, obs, act, demos):
    """The controls that tell the chunk from the sampling and from the network's size: with ACT, chunk regression
    without a latent (ChunkMLP) and ACT with a collapsed latent (deterministic), each executing 8 steps of each plan
    and re-planning at every step; with the flow policy, the same flow policy with a horizon of one step (sampling
    one action at a time, no chunk), and cloning (deterministic, one action at a time) with a network about as large
    as that flow policy's, at two training lengths, beside cloning's own network, on eight training seeds: measured
    by the entry pick_size_control and copied from its file (_size_control_copy). Seeds 1 and 2 of the collapsed ACT
    and of the single-step flow are recorded constants."""
    episode = demos["episode"]
    if kind == "act":
        from r101.learn.act import act_chunk_fn, act_train
        s = PICK_CONTROLS["chunk_mlp"]
        epochs = core.scaled(s["epochs"], 1)
        clock = _Clock()
        model, norms, _ = act_train(obs, act, episode, s["horizon"], epochs, recon=s["recon"], use_latent=False,
                                    hidden=tuple(s["hidden"]), device=ctx.device, seed=ctx.seed)
        out = {**clock.read(), "settings": s, **_budget(model, _epoch_steps(len(obs), epochs))}
        for name, execute in (("execute_8", 8), ("replan_every_step", 1)):
            out[name] = _pick_rates(_executor(act_chunk_fn(model, norms, ctx.device, sample_z=False), s["horizon"],
                                              execute))
        # the paper's KL weight: the latent collapses, so this is a deterministic chunk predictor with ACT's network
        s = PICK_CONTROLS["collapsed_act"]
        epochs = core.scaled(s["epochs"], 1)
        clock = _Clock()
        collapsed, collapsed_norms, log = act_train(obs, act, episode, s["horizon"], epochs, beta=s["beta"],
                                                    recon=s["recon"], d_model=s["d_model"], device=ctx.device,
                                                    seed=ctx.seed)
        paper = {**clock.read(), "settings": s, "kl": log["kl"][-1],
                 **_budget(collapsed, _epoch_steps(len(obs), epochs))}
        plan = lambda z: act_chunk_fn(collapsed, collapsed_norms, ctx.device, sample_z=z, seed=EVAL_SEED)
        paper.update({"execute_8": _pick_rates(_executor(plan(True), s["horizon"], 8)),
                      "zero_z_ensemble": _pick_rates(_executor(plan(False), s["horizon"]))})
        # the mid-sized deterministic network re-planning at every step: does executing a plan remove the stall?
        paper["replan_every_step"] = _pick_rates(_executor(plan(True), s["horizon"], 1))
        paper["seed_runs"] = COLLAPSED_ACT_SEED_RUNS
        return {"chunk_mlp": out, "collapsed": paper}
    if kind == "flow":
        from r101.learn.diffusion import make_chunk_policy, policy_train
        s = PICK_CONTROLS["single_step_flow"]
        steps = core.scaled(s["steps"], 20)
        clock = _Clock()
        model, norms, extras, _ = policy_train("flow", obs, act, episode, 1, steps, hidden=s["hidden"],
                                               device=ctx.device, seed=ctx.seed)
        plan = make_chunk_policy("flow", model, norms, extras, s["sample_steps"], ctx.device, seed=EVAL_SEED)
        out = {"single_step": {**clock.read(), "settings": s, **_budget(model, steps),
                               **_pick_rates(_executor(plan, 1, 1)), "seed_runs": SINGLE_STEP_FLOW_SEED_RUNS}}
        out["wide_cloning"] = _size_control_copy(ctx)
        return out
    return {}


WIDE_COLUMNS = ("success", "stalled", "parked", "lifted", "final_loss", "held_mse")  # stored per seed, per network
RUN_FIELDS = ("seed", "device", "threads", "wall_seconds", "cpu_seconds", "fast", "torch")  # run_entry adds these
SIZE_CONTROL_OWN = ("wide_stalled_mean",)  # pick_size_control's threshold key: not part of pick_flow's copy


def _curve_small_runs(curve_config, curve_metrics, seeds, held_out):
    """{seed: record} of the curve's networks at 300 demonstrations (pick_bc_curve.pt, more_seeds_300["runs"]) that
    the size control takes as its small column instead of training them again: only from a curve built like this run
    (a --fast curve in a --fast run, a full one in a full run) by cloning's recipe (PICK_BC) whose records hold the
    error on the same held-out demonstrations (`held_out`, their description); none from an older curve file that
    keeps no records."""
    more = curve_metrics.get("more_seeds_300", {})
    if curve_metrics.get("fast", False) != core.FAST:  # the curve's networks were shrunk, or this run's are
        return {}
    if any(curve_config.get(k) != v for k, v in PICK_BC.items()) or more.get("held_out", {}).get("demos") != held_out:
        return {}
    return {r["seed"]: r for r in more.get("runs", []) if r["seed"] in seeds and r.get("demos") == 300}


def _size_control(ctx, demos):
    """Sampling or size? Cloning's recipe (MSE, Adam, the 300 demonstrations, one action per step) with a network as
    large as the single-step flow policy's denoiser ("wide", about 8,000 steps), the same network trained a third as
    long ("short"), and cloning's own network ("small", the 300-demonstration cloning of Part 16), each on the same
    training seeds (--seed on), evaluated on the same layouts; per seed the rates, the final training loss and the
    error on held-out demonstrations; the paired differences per seed; mean and range of every column. The small
    networks are the curve's (pick_bc_curve.pt, more_seeds_300: the same function, data and seeds), taken from its
    file; a seed the curve does not hold is trained here."""
    s = PICK_CONTROLS["wide_cloning"]
    seeds = [ctx.seed + i for i in range(s["seeds"] if not ctx.fast else 1)]
    held_obs, held_act, held_out = _held_out_set(s["held_out"])
    curve_config, curve_metrics = read_file(ctx.find("pick_bc_curve.pt"))
    from_curve = _curve_small_runs(curve_config, curve_metrics, seeds, held_out["demos"])
    networks = {"wide": (s["hidden"], None), "short": (s["hidden"], s["short_adam_steps"]),
                "small": (PICK_BC["hidden"], None)}
    runs = {name: [] for name in networks}
    for seed in seeds:
        for name, (hidden, adam_steps) in networks.items():
            taken = name == "small" and seed in from_curve
            r = from_curve[seed] if taken else _cloning_run(ctx, demos, 300, seed, (held_obs, held_act), hidden,
                                                            adam_steps)
            runs[name].append(r)
            print(f"   {name} cloning ({r['n_parameters']:,} parameters, {r['gradient_steps']:,} steps), seed {seed}: "
                  f"success {r['success']:.2f}, stalled {r['stalled']:.2f}, final loss {r['final_loss']:.4f}, "
                  f"held-out error {r['held_mse']:.4f}{' (from pick_bc_curve.pt)' if taken else ''}", flush=True)

    def block(rs):
        return {"n_parameters": rs[0]["n_parameters"], "gradient_steps": rs[0]["gradient_steps"], "runs": rs,
                **{k: [r[k] for r in rs] for k in WIDE_COLUMNS}}

    def spread(values):
        return {"mean": float(np.mean(values)), "min": float(min(values)), "max": float(max(values))}

    out = {"settings": s, "seeds": seeds, **block(runs["wide"]), "short": block(runs["short"]),
           "small": block(runs["small"])}
    taken, trained = [x for x in seeds if x in from_curve], [x for x in seeds if x not in from_curve]
    out["small"]["seeds_from_curve"] = taken
    out["small"]["source"] = (
        (f"Seeds {taken}: the networks of pick_bc_curve.pt (metrics['more_seeds_300']['runs'], the curve's seed "
         f"{curve_metrics['seed']}, {curve_metrics['threads']} threads), taken from that file and not trained again: "
         "the same function, demonstrations, seeds and held-out demonstrations" if taken else "")
        + ("; " if taken and trained else "") + (f"seeds {trained} trained here" if trained else ""))
    out["held_out"] = held_out
    wide, short, small = out["stalled"], out["short"]["stalled"], out["small"]["stalled"]
    count = lambda a, b, op: sum((x > y) if op == ">" else (x < y) for x, y in zip(a, b))
    out["paired"] = {"stalled_wide_minus_small": [round(w - m, 4) for w, m in zip(wide, small)],
                     "stalled_short_minus_small": [round(w - m, 4) for w, m in zip(short, small)],
                     "wide_stalls_more": count(wide, small, ">"), "wide_stalls_less": count(wide, small, "<"),
                     "short_stalls_more": count(short, small, ">"), "short_stalls_less": count(short, small, "<"),
                     "seeds": len(seeds),
                     "stalled_short_minus_wide": [round(x - w, 4) for x, w in zip(short, wide)],
                     "short_stalls_more_than_wide": count(short, wide, ">"),
                     "short_stalls_less_than_wide": count(short, wide, "<"),
                     "wide_final_loss_lower_than_small": count(out["final_loss"], out["small"]["final_loss"], "<"),
                     "wide_held_mse_higher_than_small": count(out["held_mse"], out["small"]["held_mse"], ">"),
                     "short_held_mse_lower_than_wide": count(out["short"]["held_mse"], out["held_mse"], "<"),
                     "short_held_mse_higher_than_small": count(out["short"]["held_mse"], out["small"]["held_mse"],
                                                               ">")}
    out["summary"] = {name: {k: spread(out[k] if name == "wide" else out[name][k]) for k in WIDE_COLUMNS}
                      for name in networks}
    for key in ("stalled_wide_minus_small", "stalled_short_minus_small", "stalled_short_minus_wide"):
        d = out["paired"][key]
        out["summary"][key] = {**spread(d), "standard_error": float(np.std(d, ddof=1) / np.sqrt(len(d)))
                               if len(d) > 1 else None}
    every = [(name, r) for name in networks for r in runs[name]]  # the 24 networks
    top = sorted(every, key=lambda x: -x[1]["held_mse"])[:3]
    with np.errstate(invalid="ignore", divide="ignore"):  # nan if every network stalls alike (a --fast run)
        correlation = np.corrcoef([r["held_mse"] for _, r in every], [r["stalled"] for _, r in every])[0, 1]
    out["held_mse_vs_stalled"] = {
        "correlation": float(correlation) if len(every) > 2 else None,
        "networks": len(every),
        "highest_held_mse": [{"network": name, "seed": r["seed"], "held_mse": r["held_mse"], "stalled": r["stalled"]}
                             for name, r in top],
        "how": "Pearson correlation of the held-out error (held_mse) with the stall rate over every network of the "
               "three columns and every seed; highest_held_mse: the three networks with the highest held-out error"}
    return out


def _train_pick_size_control(ctx):
    """Part 18's size control as an entry of its own (_size_control): measurements only, no network kept. pick_flow
    copies this file's metrics into its own metrics["wide_cloning"]."""
    metrics = _size_control(ctx, _demos(ctx, "pick_demos.npz"))
    metrics["wide_stalled_mean"] = metrics["summary"]["wide"]["stalled"]["mean"]
    config = {"demos": "pick_demos.npz", **PICK_CONTROLS["wide_cloning"], "evaluation": PICK_EVALUATION,
              "small_from": "pick_bc_curve.pt, metrics['more_seeds_300']['runs']",
              "note": "measurements only; pick_flow copies these metrics into its metrics['wide_cloning']"}
    return Built(config, metrics, lambda path, c, m: torch.save({"state_dict": {}, "config": c, "metrics": m}, path))


def _size_control_copy(ctx):
    """pick_flow's metrics["wide_cloning"]: the metrics of pick_size_control.pt (this run's in --out, else the
    shipped file), without that file's own run fields, with a "source" that says so."""
    _, m = read_file(ctx.find("pick_size_control.pt"))
    if m.get("fast") and not ctx.fast:
        raise ValueError("pick_size_control.pt here is a --fast file; rebuild it first: "
                         "python tools/train/nb4.py pick_size_control")
    out = {k: v for k, v in m.items() if k not in RUN_FIELDS + SIZE_CONTROL_OWN}
    out["source"] = (f"Copied from pick_size_control.pt, which measures it (python tools/train/nb4.py "
                     f"pick_size_control, seed {m['seed']}, {m['threads']} threads, PyTorch {m['torch']}); its small "
                     "column is pick_bc_curve.pt's more_seeds_300. Build order: pick_bc_curve, pick_size_control, "
                     "pick_flow.")
    return out


def _action_change_reference(demos):
    """The action_change of the expert's own actions, for scale (Part 18 compares the policies' with it): over every
    step of every demonstration (noise 0.3), and of the noise-free expert (noise 0) replayed on the same layouts and
    tasks (each demonstration's seed); in a --fast run the first two only."""
    from r101.envs.tabletop import CUBE_COLOURS, ZONE_COLOURS, PickPlace
    from r101.expert import PickPlaceExpert

    def change(episodes):  # as _ActionLog.action_change
        return float(np.concatenate([np.linalg.norm(np.diff(a[:, :3], axis=0), axis=1) for a in episodes
                                     if len(a) > 1]).mean())

    n = core.scaled(len(demos["seed"]), 2)
    noisy = [demos["action"][demos["episode"] == e] for e in range(n)]
    env, clean, won = PickPlace(), [], 0
    for e in range(n):
        seed, (cube, zone) = int(demos["seed"][e]), demos["task"][e]
        env.reset(seed=seed, task=(CUBE_COLOURS[cube], ZONE_COLOURS[zone]))
        expert, actions, done = PickPlaceExpert(noise=0.0, seed=seed), [], False
        while not done:
            action = expert.act(env).astype(np.float32)
            actions.append(action)
            _, _, done, info = env.step(action)
        clean.append(np.array(actions))
        won += bool(info["success"])
    return {"demonstrations": change(noisy), "expert_noise_free": change(clean), "episodes": n,
            "steps": {"demonstrations": int(sum(len(a) for a in noisy)), "expert_noise_free": int(sum(map(len, clean)))},
            "expert_noise_free_success": won / n,
            "how": "mean size of the change of the commanded motion (dx, dy, dz) from one step to the next, over every "
                   "step of every episode, as the policies' action_change: the demonstrations of pick_demos.npz "
                   "(noise 0.3), and r101.expert.PickPlaceExpert(noise=0) on each demonstration's layout and task"}


PICK_CONTROLS = {"chunk_mlp": {"horizon": 16, "epochs": 100, "hidden": [256, 256],  # ChunkMLP's default network,
                               "recon": "l1"},  # trained with act_train's (and ACT's) L1 loss, not MSE
                 "collapsed_act": {"horizon": 16, "epochs": 30, "beta": 10.0, "d_model": 64, "recon": "l1"},
                 "single_step_flow": {"horizon": 1, "steps": 5000, "hidden": 256, "sample_steps": 10},
                 # 882,482 parameters against the single-step flow denoiser's 881,668 (cloning's: 72,452); seeds 0-7
                 # (from --seed on); also a third as long (2,667 Adam steps asked, 2,673 taken) and cloning's own
                 # 256 x 256 network; the error on 40 held-out demonstrations, collect_pick_demos(40, seed=777)
                 "wide_cloning": {**PICK_BC, "hidden": [926, 926], "seeds": 8, "short_adam_steps": 2667,
                                  "held_out": HELD_OUT}}
# Seeds 1 and 2 of two controls, measured outside the entry that stores them (tools/train/README.md says how), so
# that a lesson prints all three seeds from the file and not from the README. Recorded constants, like
# PICK_DAGGER_SEED_RUNS: a rebuild stores them unchanged; its note says whether it reproduces seed 0's values.
COLLAPSED_ACT_SEED_RUNS = {
    "seeds": [0, 1, 2],
    "replan_every_step": {"success": [0.76, 0.82, 0.89], "stalled": [0.24, 0.18, 0.11], "lifted": [0.76, 0.82, 0.89],
                          "stall_height": [0.0617, 0.0622, 0.0636]},
    "execute_8": {"success": [0.99, 1.0, 1.0], "stalled": [0.0, 0.0, 0.0]},
    "source": "Recorded constants, not measured by the run that wrote this file: seed 0 is pick_act's own collapsed "
              "control (2 threads); seeds 1 and 2 are the same settings (beta 10, d_model 64, 30 epochs) on the build "
              "machine, seed 1 the stage-B exploration model and seed 2 a model trained in fix round 1 (2 threads), "
              "evaluated by the same _pick_rates on the same 100 layouts."}
SINGLE_STEP_FLOW_SEED_RUNS = {
    "seeds": [0, 1, 2], "success": [0.98, 0.96, 0.97], "stalled": [0.01, 0.0, 0.0], "reached": [0.99, 1.0, 0.99],
    "lifted": [0.99, 0.99, 0.98],
    "source": "Recorded constants, not measured by the run that wrote this file: the single-step flow control of the "
              "registry's runs nb4.py pick_flow --seed 0, 1 and 2 on the build machine (2 threads), on the same 100 "
              "layouts; seed 0 is this file's own metrics['single_step']."}
# The three training seeds of reach_chunk, reach_act and pick_act (each file's metrics["seed_runs"], Entry.recorded),
# so that Part 17 prints the spreads from the files: the same layout as the cart-pole seed runs (CARTPOLE_SEED_RUNS),
# one value per seed under the key and at the depth that hold the file's own value (recorded_round's rounding).
# Recorded from stage B's registry runs nb4.py <entry> --seed 0, 1 and 2: each "source" says so, and that the run of
# the shipped seed holds the shipped file's weights bit for bit and equals it in every value both hold.
_STAGE_B = ("Recorded constants, not measured by the run that wrote this file: stage B's registry runs nb4.py {entry} "
            "--seed 0, 1 and 2 (the build machine, 2 threads, PyTorch 2.14.1, 2026-10-12), each value from its run's "
            "file, on the same {episodes} as this file. Seed {shipped}'s run holds this file's weights bit for bit and "
            "equals this file in each of the {common} values both hold (times aside); {added} Seed {shipped} is this "
            "file's policy.")
REACH_CHUNK_SEED_RUNS = {  # ChunkMLP on the reaching task: 16 of 16, 8 of 16, ensembling, one side, the horizon sweep
    "seeds": [0, 1, 2], "shipped": 0, "rule": "the median of success (16 of 16) over seeds 0, 1, 2",
    "success": [0.01, 0.03, 0.0], "collision": [0.99, 0.97, 1.0], "timeout": [0.0, 0.0, 0.0],
    "left": [0.01, 0.03, 0.0], "right": [0.0, 0.0, 0.0], "rarer_side": [0.0, 0.0, 0.0],
    "execute_8": {"success": [0.13, 0.02, 0.1], "collision": [0.87, 0.98, 0.9], "timeout": [0.0, 0.0, 0.0],
                  "left": [0.13, 0.0, 0.09], "right": [0.0, 0.02, 0.01], "rarer_side": [0.0, 0.0, 0.01]},
    "ensemble": {"success": [0.0, 0.0, 0.0], "collision": [1.0, 1.0, 1.0], "timeout": [0.0, 0.0, 0.0],
                 "left": [0.0, 0.0, 0.0], "right": [0.0, 0.0, 0.0], "rarer_side": [0.0, 0.0, 0.0]},
    "one_side": {"success": [1.0, 1.0, 1.0], "collision": [0.0, 0.0, 0.0], "timeout": [0.0, 0.0, 0.0],
                 "left": [1.0, 1.0, 1.0], "right": [0.0, 0.0, 0.0], "rarer_side": [0.0, 0.0, 0.0]},
    "by_horizon": {
        "1": {"success": [1.0, 1.0, 0.99], "collision": [0.0, 0.0, 0.01], "timeout": [0.0, 0.0, 0.0],
              "left": [0.59, 0.62, 0.61], "right": [0.41, 0.38, 0.38], "rarer_side": [0.41, 0.38, 0.38]},
        "2": {"success": [0.91, 0.94, 0.94], "collision": [0.09, 0.06, 0.06], "timeout": [0.0, 0.0, 0.0],
              "left": [0.44, 0.65, 0.56], "right": [0.47, 0.29, 0.38], "rarer_side": [0.44, 0.29, 0.38]},
        "4": {"success": [0.65, 0.69, 0.83], "collision": [0.35, 0.31, 0.17], "timeout": [0.0, 0.0, 0.0],
              "left": [0.45, 0.58, 0.67], "right": [0.2, 0.11, 0.16], "rarer_side": [0.2, 0.11, 0.16]},
        "8": {"success": [0.07, 0.07, 0.06], "collision": [0.93, 0.93, 0.94], "timeout": [0.0, 0.0, 0.0],
              "left": [0.03, 0.0, 0.06], "right": [0.04, 0.07, 0.0], "rarer_side": [0.03, 0.0, 0.0]},
        "16": {"success": [0.01, 0.03, 0.0], "collision": [0.99, 0.97, 1.0], "timeout": [0.0, 0.0, 0.0],
               "left": [0.01, 0.03, 0.0], "right": [0.0, 0.0, 0.0], "rarer_side": [0.0, 0.0, 0.0]}},
    "source": _STAGE_B.format(entry="reach_chunk", episodes="100 episodes", shipped=0, common=60,
                              added="the keys added since (the networks' sizes and budgets) were not recorded for "
                                    "seeds 1 and 2.")}
_COLLAPSED_DECODE = {"end_x": [0.4725, 0.465, 0.4405], "collided": [True, True, True]}  # the latent ignored: one plan
REACH_ACT_SEED_RUNS = {  # ACT on the reaching task (beta 0.01) and its collapsed control (beta 10)
    "seeds": [0, 1, 2], "shipped": 2,
    "rule": "the median of success (z sampled per chunk, 16 of 16) over seeds 0, 1, 2",
    "success": [0.92, 0.97, 0.95], "collision": [0.08, 0.03, 0.05], "timeout": [0.0, 0.0, 0.0],
    "left": [0.43, 0.61, 0.48], "right": [0.49, 0.36, 0.47], "rarer_side": [0.43, 0.36, 0.47],
    "zero_z": {"success": [0.47, 0.77, 0.58], "collision": [0.53, 0.23, 0.42], "timeout": [0.0, 0.0, 0.0],
               "left": [0.1, 0.74, 0.53], "right": [0.37, 0.03, 0.05], "rarer_side": [0.1, 0.03, 0.05]},
    "execute_8": {"success": [0.87, 0.91, 0.91], "collision": [0.13, 0.09, 0.09], "timeout": [0.0, 0.0, 0.0],
                  "left": [0.28, 0.51, 0.34], "right": [0.59, 0.4, 0.57], "rarer_side": [0.28, 0.4, 0.34]},
    "ensemble": {"success": [0.41, 0.33, 0.29], "collision": [0.59, 0.67, 0.71], "timeout": [0.0, 0.0, 0.0],
                 "left": [0.1, 0.29, 0.07], "right": [0.31, 0.04, 0.22], "rarer_side": [0.1, 0.04, 0.07]},
    "posterior": {"agree": [1.0, 1.0, 1.0], "left": [-1.2822, -1.0126, -1.1903], "right": [1.0441, 1.2551, 1.0829],
                  "gap": [2.3263, 2.2678, 2.2732], "active_dims": [3, 2, 2],
                  "decode_left": {"end_x": [0.1913, 0.1932, 0.1861], "collided": [False, False, False]},
                  "decode_right": {"end_x": [0.8044, 0.8042, 0.8023], "collided": [False, False, False]},
                  "decode_zero": {"end_x": [0.6145, 0.3063, 0.3922], "collided": [False, False, True]}},
    "kl": [0.864868, 0.882591, 0.822417],
    "collapsed": {
        "success": [0.0, 0.0, 0.01], "collision": [1.0, 1.0, 0.99], "timeout": [0.0, 0.0, 0.0],
        "left": [0.0, 0.0, 0.01], "right": [0.0, 0.0, 0.0], "rarer_side": [0.0, 0.0, 0.0],
        "kl": [7.9e-05, 0.000142, 0.0001],
        "zero_z": {"success": [0.0, 0.0, 0.01], "collision": [1.0, 1.0, 0.99], "timeout": [0.0, 0.0, 0.0],
                   "left": [0.0, 0.0, 0.01], "right": [0.0, 0.0, 0.0], "rarer_side": [0.0, 0.0, 0.0]},
        "execute_8": {"success": [0.58, 0.89, 0.85], "collision": [0.42, 0.11, 0.15], "timeout": [0.0, 0.0, 0.0],
                      "left": [0.37, 0.52, 0.85], "right": [0.21, 0.37, 0.0], "rarer_side": [0.21, 0.37, 0.0]},
        "ensemble": {"success": [0.31, 0.83, 0.45], "collision": [0.69, 0.17, 0.55], "timeout": [0.0, 0.0, 0.0],
                     "left": [0.14, 0.48, 0.45], "right": [0.17, 0.35, 0.0], "rarer_side": [0.14, 0.35, 0.0]},
        "posterior": {"agree": [0.9011, 0.9944, 0.8711], "left": [-0.0024, -0.0057, -0.0038],
                      "right": [0.0055, 0.009, 0.0051], "gap": [0.0079, 0.0147, 0.0089], "active_dims": [0, 0, 0],
                      "decode_left": _COLLAPSED_DECODE, "decode_right": _COLLAPSED_DECODE,
                      "decode_zero": _COLLAPSED_DECODE}},
    "source": _STAGE_B.format(entry="reach_act", episodes="100 episodes", shipped=2, common=93,
                              added="the keys added since (the networks' sizes and budgets) were not recorded for "
                                    "seeds 0 and 1.")}
PICK_ACT_SEED_RUNS = {  # the policy as shipped (z sampled per plan, 8 of 16), its alternatives, the ChunkMLP control
    # and, of the collapsed control, the setting that metrics["collapsed"]["seed_runs"] does not hold
    "seeds": [0, 1, 2], "shipped": 0, "rule": "the median of success (z sampled, 8 of 16) over seeds 0, 1, 2",
    "success": [0.94, 0.92, 0.95], "above": [1.0, 1.0, 1.0], "reached": [1.0, 1.0, 1.0], "lifted": [1.0, 0.99, 0.98],
    "parked": [0.0, 0.01, 0.0], "stalled": [0.0, 0.0, 0.0], "action_change": [0.1569, 0.1573, 0.1588],
    "mean_steps": [107.52, 105.17, 106.65],
    "zero_z": {"success": [0.03, 0.56, 0.73], "above": [1.0, 1.0, 1.0], "reached": [1.0, 1.0, 1.0],
               "lifted": [0.08, 1.0, 1.0], "parked": [0.05, 0.0, 0.0], "stalled": [0.0, 0.0, 0.0],
               "action_change": [0.1022, 0.2242, 0.1871], "mean_steps": [196.52, 134.58, 122.66]},
    "open_loop": {"success": [0.88, 0.9, 0.95], "above": [1.0, 1.0, 1.0], "reached": [0.98, 0.98, 0.99],
                  "lifted": [0.98, 0.96, 0.98], "parked": [0.0, 0.0, 0.0], "stalled": [0.0, 0.0, 0.0],
                  "action_change": [0.1377, 0.1365, 0.134], "mean_steps": [97.63, 96.82, 87.48]},
    "zero_z_ensemble": {"success": [1.0, 0.7, 0.95], "above": [1.0, 1.0, 1.0], "reached": [1.0, 1.0, 1.0],
                        "lifted": [1.0, 1.0, 1.0], "parked": [0.0, 0.0, 0.0], "stalled": [0.0, 0.0, 0.0],
                        "action_change": [0.0706, 0.0566, 0.0766], "mean_steps": [71.37, 109.66, 80.45]},
    "replan_every_step": {"success": [0.06, 0.02, 0.13], "above": [1.0, 1.0, 1.0], "reached": [1.0, 1.0, 1.0],
                          "lifted": [0.81, 0.47, 0.8], "parked": [0.0, 0.0, 0.0], "stalled": [0.0, 0.0, 0.0],
                          "action_change": [0.3553, 0.3417, 0.3435], "mean_steps": [197.7, 198.56, 193.19]},
    "chunk_mlp": {
        "execute_8": {"success": [0.61, 0.41, 0.02], "above": [1.0, 1.0, 1.0], "reached": [0.97, 0.99, 1.0],
                      "lifted": [0.96, 0.96, 0.97], "parked": [0.0, 0.0, 0.0], "stalled": [0.0, 0.0, 0.0],
                      "action_change": [0.1441, 0.1591, 0.1433], "mean_steps": [122.24, 148.66, 197.42]},
        "replan_every_step": {"success": [0.0, 0.0, 0.0], "above": [1.0, 1.0, 1.0], "reached": [0.84, 0.89, 0.88],
                              "lifted": [0.01, 0.0, 0.0], "parked": [0.0, 0.0, 0.0], "stalled": [1.0, 0.99, 1.0],
                              "action_change": [0.0128, 0.0126, 0.0128], "mean_steps": [200.0, 200.0, 200.0]}},
    "collapsed": {
        "zero_z_ensemble": {"success": [0.0, 0.0, 0.0], "above": [1.0, 1.0, 1.0], "reached": [1.0, 1.0, 1.0],
                            "lifted": [1.0, 1.0, 1.0], "parked": [0.0, 0.0, 0.0], "stalled": [0.0, 0.0, 0.0],
                            "action_change": [0.0368, 0.038, 0.0381], "mean_steps": [200.0, 200.0, 200.0]}},
    "source": _STAGE_B.format(entry="pick_act", episodes="100 layouts", shipped=0, common=232,
                              added="the keys added since (every way an episode ends, the networks' sizes and "
                                    "budgets) were not recorded for seeds 1 and 2; the collapsed control's other "
                                    "settings over seeds are in metrics['collapsed']['seed_runs'].")}


def _seed_zero_note(label, recorded, measured):
    """Whether this run reproduces seed 0's recorded values of a control (only a seed-0 run can say)."""
    same = all(recorded[k][0] == round(measured[k], 2) for k in ("success", "stalled"))
    return f"{label}: this run {'reproduces' if same else 'differs from'} seed 0's recorded values" + (
        "" if same else " (another machine, thread count or library build: expect the seed spread)")


def _act_note(metrics):
    """pick_act: where the collapsed control's seeds 1 and 2 come from."""
    r = metrics["collapsed"]["seed_runs"]
    lines = [f"collapsed ACT re-planning every step, seeds {r['seeds']}: success {r['replan_every_step']['success']}, "
             f"stalled {r['replan_every_step']['stalled']}", r["source"]]
    if metrics["seed"] == 0:
        lines.append(_seed_zero_note("collapsed ACT", r["replan_every_step"], metrics["collapsed"]["replan_every_step"]))
    return lines


def _size_table(w):
    """The size control's stall rates over its seeds, in one table, with the paired counts."""
    p = w["paired"]
    return [f"stalled, seeds {w['seeds']} ({w['gradient_steps']:,} / {w['short']['gradient_steps']:,} / "
            f"{w['small']['gradient_steps']:,} steps):",
            "  wide  " + " ".join(f"{v:.2f}" for v in w["stalled"]),
            "  short " + " ".join(f"{v:.2f}" for v in w["short"]["stalled"]),
            "  small " + " ".join(f"{v:.2f}" for v in w["small"]["stalled"]),
            f"  wide stalls more than small on {p['wide_stalls_more']} of {p['seeds']} seeds, less on "
            f"{p['wide_stalls_less']}; short stalls less than wide on {p['short_stalls_less_than_wide']}, more on "
            f"{p['short_stalls_more_than_wide']}"]


def _size_control_note(metrics):
    """pick_size_control: the table, where the small column comes from, how held-out error goes with stalling."""
    c = metrics["held_mse_vs_stalled"]
    return _size_table(metrics) + [f"small column: {metrics['small']['source']}",
                                   f"held-out error against stall rate over the {c['networks']} networks: "
                                   f"correlation {c['correlation']:.2f}"]


def _flow_note(metrics):
    """pick_flow: the size control (copied from pick_size_control.pt) and where the single-step flow's seeds come
    from."""
    w = metrics["wide_cloning"]
    r = metrics["single_step"]["seed_runs"]
    lines = _size_table(w) + [w["source"], f"single-step flow, seeds {r['seeds']}: success {r['success']}, stalled "
                                           f"{r['stalled']}", r["source"]]
    if metrics["seed"] == 0:
        lines.append(_seed_zero_note("single-step flow", r, metrics["single_step"]))
    return lines


def _pick_chunk_entry(kind):
    """A training function: a chunk policy on all 300 demonstrations (ACT, or a diffusion or flow policy), run with
    receding horizon, against the shipped pick_bc_300 on the same layouts."""
    def train(ctx):
        from r101.learn.bc import pick_dataset
        demos, s = _demos(ctx, "pick_demos.npz"), PICK_CHUNK[kind]
        obs, act = pick_dataset(demos)
        H = s["horizon"]
        clock = _Clock()
        if kind == "act":
            from r101.learn.act import act_chunk_fn, act_train, save_act
            epochs = core.scaled(s["epochs"], 1)
            model, norms, log = act_train(obs, act, demos["episode"], H, epochs, beta=s["beta"], recon=s["recon"],
                                          d_model=s["d_model"], device=ctx.device, seed=ctx.seed)
            planner = lambda z, _steps: act_chunk_fn(model, norms, ctx.device, sample_z=z, seed=EVAL_SEED)
            plan, fit = planner(s["sample_z"], None), {"kl": log["kl"][-1], "recon": log["recon"][-1],
                                                       **_budget(model, _epoch_steps(len(obs), epochs))}
            config = {**s, "epochs": epochs, "latent_dim": 16, "n_heads": 4, "n_layers": 2}
            write = lambda path, c, m: save_act(path, model.cpu(), norms, c, m)
        else:
            from r101.learn.diffusion import make_chunk_policy, policy_train, save_generative
            steps = core.scaled(s["steps"], 20)
            model, norms, extras, log = policy_train(kind, obs, act, demos["episode"], H, steps, hidden=s["hidden"],
                                                     device=ctx.device, seed=ctx.seed)
            planner = lambda sampler, n: make_chunk_policy(sampler, model, norms, extras, n, ctx.device,
                                                           seed=EVAL_SEED)
            plan, fit = planner(s["sampler"], s["sample_steps"]), {"loss": log["loss"][-1], **_budget(model, steps)}
            config = {**s, "steps": steps, "T": extras["T"]}
            write = lambda path, c, m: save_generative(path, model.cpu(), {**c, **extras}, m, norms)
        training = clock.read()
        metrics = {**training, **fit, **_pick_rates(_executor(plan, H, s["execute"])),
                   "inference_threads": torch.get_num_threads()}
        plans = {"main": plan}
        for name, how, n, execute in PICK_CHUNK_ALTERNATIVES[kind]:
            metrics[name] = _pick_rates(_executor(planner(how, n), H, execute))
            plans[name] = planner(how, n)
        for name, ms in _ms_per_chunk(plans, obs[0]).items():
            (metrics if name == "main" else metrics[name])["ms_per_chunk"] = ms
        metrics["ms_per_action"] = metrics["ms_per_chunk"] / s["execute"]
        metrics.update(_pick_controls(ctx, kind, obs, act, demos))
        if kind == "flow":  # the scale for Part 18's smoothness comparison, beside the policies' own action_change
            metrics["action_change_reference"] = _action_change_reference(demos)
        metrics["bc_300"] = {k: _shipped(ctx, "pick_bc_300.pt", k) for k in BC_300_KEYS}
        metrics["vs_bc_300"] = metrics["success"] - metrics["bc_300"]["success"]
        config = {"demos": "pick_demos.npz", **config, "execution": f"receding, {s['execute']} of {H}",
                  "evaluation": PICK_EVALUATION}
        return Built(config, metrics, write)
    return train


REACH_RATE_WORDS = "success share of 100 episodes, plans run to their end; share passing each side"
PICK_WORDS = "success share of 100 episodes on held-out layouts; stages, parked and stalled shares"

REGISTRY.update({e.name: e for e in [
    Entry("reach_bc", "reach_bc.pt", "single-step cloning: success share of 100 episodes; share passing each side",
          [("success", ">=", 0.9)], _train_reach_bc, seed=1),
    Entry("reach_chunk", "reach_chunk.pt", "chunk regression (ChunkMLP), " + REACH_RATE_WORDS
          + "; an upper bound: the averaged plan collides",
          [("success", "<=", 0.4), ("one_side_success", ">=", 0.85)], _train_reach_chunk, seed=0,
          note=_upper_bound_note("success", 0.4, "the averaged plan colliding"),
          recorded={"seed_runs": REACH_CHUNK_SEED_RUNS}),
    Entry("reach_act", "reach_act.pt", "ACT (beta 0.01, z sampled for every chunk), " + REACH_RATE_WORDS,
          [("success", ">=", 0.8), ("rarer_side", ">=", 0.2), ("collapsed_collision", ">=", 0.8)],
          _train_reach_act, seed=2, recorded={"seed_runs": REACH_ACT_SEED_RUNS}),
    Entry("reach_diffusion", "reach_diffusion.pt", "diffusion chunk policy, DDPM-100, " + REACH_RATE_WORDS,
          [("success", ">=", 0.85), ("rarer_side", ">=", 0.2)], _reach_generative_entry("ddpm"), seed=1),
    Entry("reach_flow", "reach_flow.pt", "flow-matching chunk policy, 10 Euler steps, " + REACH_RATE_WORDS,
          [("success", ">=", 0.85), ("rarer_side", ">=", 0.2)], _reach_generative_entry("flow"), seed=0),
    Entry("pick_bc_20", "pick_bc_20.pt", "cloning from 20 demonstrations: " + PICK_WORDS + "; the hybrid",
          [("success", "<=", 0.15)], _pick_bc_entry(20), seed=2,
          note=_upper_bound_note("success", 0.15, "cloning from 20 demonstrations failing")),
    Entry("pick_bc_300", "pick_bc_300.pt", "cloning from 300 demonstrations: " + PICK_WORDS + "; the hybrid",
          [("success", ">=", 0.6), ("success", ">=", lambda ctx: _shipped(ctx, "pick_bc_20.pt", "success") + 0.15),
           ("expert_motion_success", ">=", 0.85)], _pick_bc_entry(300, push=True), seed=2, note=_push_note),
    Entry("pick_bc_curve", "pick_bc_curve.pt", "success of cloning against the number of demonstrations "
          "(10, 20, 50, 100, 300) on three seeds, 100 episodes each: measurements only",
          [("gain_300_over_20", ">=", 0.15)], _train_pick_bc_curve, seed=0),
    Entry("pick_dagger", "pick_dagger.pt", "DAgger from 20 demonstrations against cloning from them with as many "
          "Adam steps: gain in the share of episodes passing over the cube; drop in the share ending parked "
          "(DAgger parks less often)", [("above_gain", ">=", 0.2), ("parked_drop", ">=", 0.0)], _train_pick_dagger,
          seed=2, note=_dagger_note),
    Entry("pick_act", "pick_act.pt", "ACT on 300 demonstrations, 8 of each 16-step plan executed: " + PICK_WORDS,
          [("success", ">=", lambda ctx: _shipped(ctx, "pick_bc_300.pt", "success") - 0.05), ("success", ">=", 0.8)],
          _pick_chunk_entry("act"), seed=0, note=_act_note, recorded={"seed_runs": PICK_ACT_SEED_RUNS}),
    Entry("pick_diffusion", "pick_diffusion.pt", "diffusion policy (DDPM-100), 8 of each 16-step plan executed: "
          + PICK_WORDS, [("success", ">=", lambda ctx: _shipped(ctx, "pick_bc_300.pt", "success") - 0.05),
                         ("success", ">=", 0.8)], _pick_chunk_entry("ddpm"), seed=1),
    Entry("pick_size_control", "pick_size_control.pt", "Part 18's size control: cloning with a network the size of "
          "the single-step flow denoiser (926 x 926, 8,019 and 2,673 steps) beside cloning's own (from "
          "pick_bc_curve.pt) on eight seeds, 100 episodes each: measurements only; the wide network's mean stall "
          "rate", [("wide_stalled_mean", ">=", 0.1)], _train_pick_size_control, seed=0, note=_size_control_note),
    Entry("pick_flow", "pick_flow.pt", "flow-matching policy (10 Euler steps), 8 of each 16-step plan executed: "
          + PICK_WORDS, [("success", ">=", lambda ctx: _shipped(ctx, "pick_bc_300.pt", "success") - 0.05),
                         ("success", ">=", 0.85)], _pick_chunk_entry("flow"), seed=0, note=_flow_note),
]})

# ------------------------------------------------------------------------------ the walker: Parts 14 and 15
# The planar walker's policies. tools/train/nb4_walker.py holds their settings, training, measures and bars (its
# command line runs trials, which it never writes under checkpoints/). They train on the CPU with one torch thread,
# as their shipped files were, and their files name themselves under "name" in the config, as those files do: a
# rebuild here gives the shipped weights, normaliser and config again. Build order: walker_velocity_only (the
# walking entries' cost-of-transport bar is read from its file), walker_nominal (walker_dr continues from it),
# walker_pd, walker_dr, walker_no_symmetry; the registry's order.

FRESH_STARTS = [913_579, 271_828, 161_803]  # nominal-world start seeds that no selection or acceptance used
VELOCITY_ONLY_FRESH = {  # the acceptance starts' 100 episodes alone give 80 % without a fall
    "source": "Recorded constants, not measured by the run that wrote this file: the shipped weights (seed 0, "
              "2,000,000 steps) measured with nb4_walker.measure on 100 nominal-world episodes from each start seed "
              "of starts (the build machine, 1 thread, PyTorch 2.14.1, 2026-11-01)",
    "starts": FRESH_STARTS, "episodes": 300, "no_fall": 0.7333, "no_fall_by_start": [0.77, 0.73, 0.7]}


def _walker_entry(name):
    """A training function: nb4_walker.train for the walker entry `name` on the CPU (walker_dr continues from
    walker_nominal.pt, found by ctx.find), then, for the randomised entry, Part 15's perturbation table against
    ctx.find("walker_nominal.pt")."""
    def train(ctx):
        from r101.learn.ppo import load_policy, save_policy
        if torch.device(ctx.device).type != "cpu":
            raise ValueError(f"{name} trains on the CPU only, as its shipped file was: --device cpu")
        init = walker.ENTRIES[name]["init"]
        model, obs_norm, config, metrics = walker.train(name, ctx.seed, fast=ctx.fast,
                                                        init=ctx.find(init) if init else None)
        if walker.ENTRIES[name]["randomised"]:
            print(f"perturbations, against {ctx.find('walker_nominal.pt')}:", flush=True)
            nominal = load_policy(ctx.find("walker_nominal.pt"))[:3]
            metrics["perturbations"] = walker.perturbation_table(nominal, (model, obs_norm, config),
                                                                 metrics["episodes"])
        return Built(config, metrics, lambda path, c, m: save_policy(path, model, obs_norm, c, m))
    return train


GAIT_WORDS = "gait measures of 100 nominal-world episodes (nb4_walker.measure) against the gait bars (GAIT_BARS)"
_WALKER = dict(threads=1, name_key="name")

REGISTRY.update({e.name: e for e in [
    Entry("walker_velocity_only", "walker_velocity_only.pt", "PPO on forward speed alone (Part 14's contrast): gait "
          "measures of 100 nominal-world episodes; forward progress", walker.acceptance("walker_velocity_only"),
          _walker_entry("walker_velocity_only"), seed=0, recorded={"fresh_starts": VELOCITY_ONLY_FRESH}, **_WALKER),
    Entry("walker_nominal", "walker_nominal.pt", "the walking specification, torque actions (Parts 14 and 15): "
          + GAIT_WORDS, walker.acceptance("walker_nominal"), _walker_entry("walker_nominal"), seed=0, **_WALKER),
    Entry("walker_pd", "walker_pd.pt", "the walking specification, PD joint targets as actions (Part 14): "
          + GAIT_WORDS, walker.acceptance("walker_pd"), _walker_entry("walker_pd"), seed=2, **_WALKER),
    Entry("walker_dr", "walker_dr.pt", "walker_nominal fine-tuned on randomised physics (Part 15): " + GAIT_WORDS
          + "; no fall on 100 episodes of its training distribution; Part 15's perturbation table",
          walker.acceptance("walker_dr"), _walker_entry("walker_dr"), seed=2, **_WALKER),
    Entry("walker_no_symmetry", "walker_no_symmetry.pt", "walker_nominal's specification without the symmetry loss "
          "(Part 14's contrast): it walks (the speed, flight and no-fall bars of GAIT_BARS, 100 nominal-world "
          "episodes) and limps (at least one two-leg bar missed: step ratio, mirror errors)",
          walker.acceptance("walker_no_symmetry"), _walker_entry("walker_no_symmetry"), seed=2, **_WALKER),
]})

if __name__ == "__main__":
    sys.exit(main())
