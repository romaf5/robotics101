"""The training registry of notebook 4: every file in checkpoints/ that the notebook loads, and how to rebuild it.

    python tools/train/nb4.py                               list the entries
    python tools/train/nb4.py <name> [--fast] [--device D] [--seed S] [--out DIR] [--threads T]
    python tools/train/nb4.py all [...]                     rebuild every entry, in the registry's order

Each entry names its output file, its metric, its thresholds and the function that trains it, which calls the same
r101.learn function the notebook shows. An entry prints its metrics and refuses to write a file that misses a
threshold, saying by how much. --seed defaults to the seed of the shipped file, --device to cpu (these small networks
train faster on a CPU than on a GPU), --threads to 2 (the fastest of 1, 2 and 4 for a batched cart-pole run), and
--out to checkpoints/. --fast shrinks every loop through r101.core.scaled, skips the thresholds and never writes into
checkpoints/ (it writes only with --out). A run is deterministic for a seed, a device type and a thread count.

Adding an entry (stage B): write its training function, which takes a Context and returns Built(config, metrics,
write), and append Entry(...) to REGISTRY below. tests/test_checkpoints.py then checks its file automatically.
"""
import argparse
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
        """Path of a file this entry builds on: the one in --out if an earlier entry of this run wrote it there,
        else the shipped one in checkpoints/ (FileNotFoundError naming the rebuild command if it is missing)."""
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
    thresholds: list  # (metric key, ">=" or "<=", bound); bound a number, or a callable(context) -> number
    train: Callable  # train(context) -> Built
    seed: int = 0  # the seed of the shipped file: the default of --seed
    brief: str = ""  # the brief's prediction, where measurement replaced it
    device: str = "cpu"  # the default of --device

    @property
    def size_limit(self):
        return SIZE_LIMIT[pathlib.Path(self.output).suffix]


def check(entry, metrics, context=None):
    """(key, op, value, bound, ok) for each threshold of entry, measured in metrics."""
    rows = []
    for key, op, bound in entry.thresholds:
        bound = bound(context) if callable(bound) else bound
        value = metrics[key]
        rows.append((key, op, value, bound, value >= bound if op == ">=" else value <= bound))
    return rows


def read_file(path):
    """(config, metrics) stored in a registry output, read without unpickling anything."""
    path = pathlib.Path(path)
    if path.suffix == ".npz":
        with np.load(path, allow_pickle=False) as data:
            return json.loads(str(data["config"])), json.loads(str(data["metrics"]))
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    return checkpoint["config"], checkpoint["metrics"]


def run_entry(entry, seed=None, device=None, fast=False, out=None, threads=2):
    """Train one entry, print its metrics and thresholds, and write its file if it passes; True if written or fast."""
    seed = entry.seed if seed is None else seed
    out = pathlib.Path(out) if out is not None else hub.CHECKPOINTS
    context = Context(seed, device or entry.device, fast, out)
    print(f"== {entry.name}: seed {seed}, device {context.device}, {threads} threads"
          f"{', FAST' if fast else ''} -> {out / entry.output}", flush=True)
    wall, cpu = time.time(), time.process_time()
    built = entry.train(context)
    wall, cpu = time.time() - wall, time.process_time() - cpu
    config = {"entry": entry.name, "seed": seed, **built.config}
    metrics = {**hub.plain(built.metrics), "seed": seed, "device": torch.device(context.device).type,
               "threads": threads, "wall_seconds": round(wall, 1), "cpu_seconds": round(cpu, 1), "fast": fast,
               "torch": str(torch.__version__)}
    print(f"   {wall:.0f} s wall, {cpu:.0f} s CPU")
    for k, v in built.metrics.items():
        if not isinstance(v, (dict, list)):
            print(f"   {k:16s} {v:.4g}" if isinstance(v, float) else f"   {k:16s} {v}")
    rows = check(entry, metrics, context)
    for key, op, value, bound, ok in rows:
        print(f"   threshold {key} {op} {bound:.4g}: {value:.4g} {'ok' if ok else 'MISSED'}")
    if fast:
        if out.resolve() == hub.CHECKPOINTS.resolve():
            print("   --fast: thresholds not checked; nothing written (give --out DIR to keep the file)")
            return True
        print("   --fast: thresholds not checked")
    else:
        missed = [(key, op, value, bound) for key, op, value, bound, ok in rows if not ok]
        if missed:
            why = "; ".join(f"{key} {value:.4g} is {abs(value - bound):.4g} {'below' if op == '>=' else 'above'} "
                            f"the threshold {bound:.4g}" for key, op, value, bound in missed)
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


def listing():
    """One line per entry: name, output, thresholds, metric."""
    for e in REGISTRY.values():
        limits = ", ".join(f"{k} {op} {b if not callable(b) else '(relative)'}" for k, op, b in e.thresholds)
        print(f"{e.name:18s} {e.output:22s} seed {e.seed}  {limits}\n{'':18s} {e.metric}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("name", nargs="?", help="an entry, or all; none lists the entries")
    ap.add_argument("--fast", action="store_true", help="shrink every loop; no thresholds; never into checkpoints/")
    ap.add_argument("--device", default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--out", default=None, help="directory to write into (default: checkpoints/)")
    ap.add_argument("--threads", type=int, default=2)
    args = ap.parse_args(argv)
    if args.name is None:
        listing()
        return 0
    if args.name != "all" and args.name not in REGISTRY:
        ap.error(f"unknown entry {args.name!r}; the entries are: {', '.join(REGISTRY)}, all")
    torch.set_num_threads(args.threads)
    torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False
    core.FAST = core.FAST or args.fast  # r101.core.scaled reads this flag
    names = list(REGISTRY) if args.name == "all" else [args.name]
    failed = [n for n in names if not run_entry(REGISTRY[n], args.seed, args.device, core.FAST, args.out,
                                                args.threads)]
    if failed:
        print(f"failed: {', '.join(failed)}")
    return 1 if failed else 0


# ------------------------------------------------------------------------------------------------- cart-pole

TEST_RANGE = {"l": (0.3, 0.9), "mp": (0.05, 0.3), "gain": (0.6, 1.2), "delay": (0, 2)}  # Part 15's test range
REAL_ROBOT = {"l": 0.8, "mp": 0.25, "gain": 0.7, "delay": 2}  # "the real robot"
SWEEPS = {"l": [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9], "mp": [0.05, 0.1, 0.15, 0.2, 0.25, 0.3],
          "gain": [0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2], "delay": [0, 1, 2]}  # one parameter at a time, others nominal
EVAL_SEED = 12345  # evaluation environments draw their starts (and physics) from their own generator
SWINGUP = {"n_envs": 256, "lr": 1e-3, "total_steps": 1_500_000}  # Task 2's swing-up setting
ROBUST = {"n_envs": 256, "lr": 1e-3, "total_steps": 4_000_000}  # randomised physics: see tools/train/README.md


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
        first = (terminated | truncated) & ~done
        total = torch.where(first, info["episode_return"], total)
        done = done | first
    return total.mean().item()


def cartpole_metrics(make_policy, device, sweeps=True):
    """Upright share (the pole within 0.2 rad of upright for the last 50 steps, never off the rail) on the nominal
    cart-pole, on "the real robot", across the test range (all four parameters drawn at random) and along each
    parameter's sweep; make_policy(n) returns a fresh policy for n environments."""
    from r101.learn.adapt import upright_rate
    n = core.scaled(100, 5)
    rate = lambda env: upright_rate(env, make_policy(env.n)).mean().item()
    m = {"upright": rate(_cartpole(n, device, EVAL_SEED)),
         "return": _mean_return(_cartpole(n, device, EVAL_SEED), make_policy(n)),
         "episodes": n}
    if sweeps:
        m["real"] = rate(_cartpole(n, device, EVAL_SEED, params=REAL_ROBOT))
        m["real_return"] = _mean_return(_cartpole(n, device, EVAL_SEED, params=REAL_ROBOT), make_policy(n))
        m["range"] = rate(_cartpole(2 * n, device, EVAL_SEED, ranges=TEST_RANGE))
        m["sweep"] = {k: [rate(_cartpole(n, device, EVAL_SEED, params={k: v})) for v in vals]
                      for k, vals in SWEEPS.items()}
        points = [x for v in m["sweep"].values() for x in v]
        m["sweep_min"], m["sweep_mean"] = min(points), sum(points) / len(points)
    return m


def _ppo_entry(setting, ranges=None, privileged=False, sweeps=True, note=""):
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
        metrics = {**cartpole_metrics(lambda n: ppo_policy(model, obs_norm, extra), ctx.device, sweeps), **training}
        metrics["training_return"] = log["return"]
        metrics["training_steps"] = log["steps"]
        config = {"task": "swingup", "n_envs": setting["n_envs"], "lr": setting["lr"], "total_steps": steps,
                  "ranges": ranges, "redrawn": "every episode" if ranges else None,
                  "extra_obs": "privileged" if privileged else None, "episode_steps": 250,
                  "max_force": 20.0, "note": note}
        return Built(config, metrics, lambda path, c, m: save_policy(path, model.cpu(), obs_norm.to("cpu"), c, m))
    return train


STUDENT = {"n_envs": 256, "iterations": 40, "horizon": 16, "hidden": [256, 256], "lr": 1e-3, "epochs": 4,
           "batch_size": 1024, "act_on_estimate": True}


def _train_student(ctx):
    """The student: an estimator of the teacher's privileged input from the last 16 steps, trained by regression on
    episodes of the frozen teacher (r101.learn.adapt.train_student), evaluated by feeding its estimate to the teacher."""
    from r101.envs.cartpole import DEFAULT_RANGES
    from r101.learn.adapt import Student, save_student, train_student
    from r101.learn.ppo import load_policy
    teacher_file = ctx.find("cartpole_teacher.pt")
    teacher, obs_norm, _, _ = load_policy(teacher_file, ctx.device)
    teacher_print = hub.fingerprint(torch.load(teacher_file, map_location="cpu", weights_only=True)["state_dict"])
    s = STUDENT
    env = _cartpole(s["n_envs"], ctx.device, ctx.seed)
    clock = _Clock()
    estimator, log = train_student(env, teacher, obs_norm, TEST_RANGE, iterations=core.scaled(s["iterations"], 2),
                                   horizon=s["horizon"], hidden=tuple(s["hidden"]), lr=s["lr"], epochs=s["epochs"],
                                   batch_size=s["batch_size"], act_on_estimate=s["act_on_estimate"], seed=ctx.seed)
    training = clock.read()
    make = lambda n: Student(teacher, obs_norm, estimator, n)
    metrics = {**cartpole_metrics(make, ctx.device), **training}
    metrics["loss"], metrics["error"] = log["loss"], log["error"]
    # how fast the estimate converges within an episode on "the real robot": mean estimate and mean absolute error
    # of each physical quantity, in its own units, at every step
    env = _cartpole(core.scaled(100, 5), ctx.device, EVAL_SEED, params=REAL_ROBOT)
    names = ["mc", "mp", "l", "gain", "delay"]
    mid = torch.tensor([(DEFAULT_RANGES[k][0] + DEFAULT_RANGES[k][1]) / 2 for k in names], device=ctx.device)
    half = torch.tensor([(DEFAULT_RANGES[k][1] - DEFAULT_RANGES[k][0]) / 2 for k in names], device=ctx.device)
    student, obs, estimates = make(env.n), env.reset(), []
    truth = env.privileged() * half + mid
    with torch.no_grad():
        for _ in range(env.episode_steps):
            obs = env.step(student(obs, env))[0]
            estimates.append(student.estimate * half + mid)
    estimates = torch.stack(estimates)  # (T, N, 5), in physical units
    metrics["estimate_real"] = {
        "true": dict(zip(names, truth[0].tolist())),
        "mean": {k: estimates[:, :, i].mean(1).tolist() for i, k in enumerate(names)},
        "abs_error": {k: (estimates[:, :, i] - truth[None, :, i]).abs().mean(1).tolist() for i, k in enumerate(names)}}
    config = {"task": "swingup", "ranges": TEST_RANGE, **s, "iterations": core.scaled(s["iterations"], 2),
              "teacher": "cartpole_teacher.pt", "teacher_fingerprint": teacher_print}
    return Built(config, metrics, lambda path, c, m: save_student(path, estimator.cpu(), c, m))


# ------------------------------------------------------------------------------------------------ demonstrations


def _train_pick_demos(ctx):
    from r101.expert import collect_pick_demos
    n, noise = core.scaled(300, 6), 0.3
    demos = collect_pick_demos(n, seed=ctx.seed, noise=noise)
    metrics = {"success": float(demos["successful"]) / float(demos["attempted"]),
               "attempted": int(demos["attempted"]), "successful": int(demos["successful"]),
               "steps": int(len(demos["action"]))}
    config = {"collector": "r101.expert.collect_pick_demos", "n": n, "noise": noise, "tasks": "TASKS (all six)"}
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
          [("upright", ">=", 0.9), ("sweep_min", "<=", 0.5)],
          _ppo_entry(SWINGUP, note="the swing-up setting and seed of cartpole_swingup: the same weights"), seed=2),
    Entry("cartpole_dr", "cartpole_dr.pt", UPRIGHT + "; range: 200 episodes with all four parameters drawn at random",
          [("upright", ">=", 0.9), ("range", ">=", 0.7)], _ppo_entry(ROBUST, ranges=TEST_RANGE), seed=2),
    Entry("cartpole_teacher", "cartpole_teacher.pt", "as cartpole_dr, with the true physics as an extra input",
          [("upright", ">=", 0.9), ("range", ">=", 0.7)], _ppo_entry(ROBUST, ranges=TEST_RANGE, privileged=True),
          seed=2),
    Entry("cartpole_student", "cartpole_student.pt", "as cartpole_dr, the teacher acting on the student's estimate",
          [("upright", ">=", 0.9), ("range", ">=", 0.7)], _train_student, seed=2),
    Entry("pick_demos", "pick_demos.npz", "share of attempted expert episodes that succeeded (300 kept, noise 0.3)",
          [("success", ">=", 0.9)], _train_pick_demos, seed=0),
    Entry("reach_demos", "reach_demos.npz", "share of expert episodes that succeeded (200, both sides)",
          [("success", ">=", 1.0)], _train_reach_demos, seed=0),
]}

if __name__ == "__main__":
    sys.exit(main())
