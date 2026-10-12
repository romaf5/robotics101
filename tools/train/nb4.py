"""The training registry of notebook 4: every file in checkpoints/ that the notebook loads, and how to rebuild it.

    python tools/train/nb4.py                               list the entries
    python tools/train/nb4.py <name> [--fast] [--device D] [--seed S] [--out DIR] [--threads T]
    python tools/train/nb4.py all [...]                     rebuild every entry, in the registry's order

Each entry names its output file, its metric, its thresholds and the function that trains it, which calls the same
r101.learn function the notebook shows. An entry prints its metrics and refuses to write a file that misses a
threshold, saying by how much. --seed defaults to the seed of the shipped file, --device to cpu (these small networks
train faster on a CPU than on a GPU), --threads to 2 (the fastest of 1, 2 and 4 for a batched cart-pole run), and
--out to checkpoints/. --fast shrinks every loop through r101.core.scaled, skips the thresholds and never writes into
checkpoints/ (it writes only with --out elsewhere). A run is deterministic for a seed, a device type, a thread count
and a machine and library build.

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
    thresholds: list  # (metric key, ">=", "<=" or "<", bound); bound a number, or a callable(context) -> number
    train: Callable  # train(context) -> Built
    seed: int = 0  # the seed of the shipped file: the default of --seed
    brief: str = ""  # the brief's prediction, where measurement replaced it
    device: str = "cpu"  # the default of --device
    note: Callable = None  # note(metrics) -> lines printed under the thresholds (none in a --fast run)

    @property
    def size_limit(self):
        return SIZE_LIMIT[pathlib.Path(self.output).suffix]


def check(entry, metrics, context=None):
    """(key, op, value, bound, ok) for each threshold of entry, measured in metrics."""
    rows = []
    for key, op, bound in entry.thresholds:
        bound = bound(context) if callable(bound) else bound
        value = metrics[key]
        rows.append((key, op, value, bound, {">=": value >= bound, "<=": value <= bound, "<": value < bound}[op]))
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
    """Train one entry, print its metrics and thresholds, and write its file if it passes; True if written or fast.
    fast shrinks every loop (r101.core.FAST, which r101.core.scaled reads, is set for the training call)."""
    seed = entry.seed if seed is None else seed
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
        verdict = "(not checked)" if fast else "ok" if ok else "MISSED"
        print(f"   threshold {key} {op} {bound:.4g}: {value:.4g} {verdict}")
    for line in entry.note(metrics) if entry.note and not fast else []:
        print(f"   {line}")
    if fast:
        if out.resolve().is_relative_to(hub.CHECKPOINTS.resolve()):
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
    names = list(REGISTRY) if args.name == "all" else [args.name]
    fast = core.FAST or args.fast  # R101_FAST=1 in the environment also means --fast
    failed = [n for n in names if not run_entry(REGISTRY[n], args.seed, args.device, fast, args.out, args.threads)]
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


def _train_student(ctx):
    """The student: an estimator of the teacher's privileged input from the last 16 steps, trained by DAgger on
    episodes of the frozen wide teacher (r101.learn.adapt.train_student), the iterate chosen on held-out physics,
    evaluated by feeding the running mean of its guesses to the teacher."""
    from r101.learn.adapt import Student, save_student, train_student, upright_rate
    from r101.learn.ppo import load_policy
    teacher_file = ctx.find("cartpole_teacher.pt")
    teacher, obs_norm, _, _ = load_policy(teacher_file, ctx.device)
    teacher_print = hub.fingerprint(torch.load(teacher_file, map_location="cpu", weights_only=True)["state_dict"])
    s = STUDENT
    make = lambda n, estimator: Student(teacher, obs_norm, estimator, n)
    n_valid = core.scaled(s["validate_episodes"], 8)
    validate = lambda estimator: upright_rate(_cartpole(n_valid, ctx.device, VALID_SEED, ranges=WIDE_RANGE),
                                              make(n_valid, estimator)).mean().item()
    iterations, steps = core.scaled(s["iterations"], 2), core.scaled(s["steps_per_iteration"], 4)
    clock = _Clock()
    estimator, log = train_student(
        _cartpole(s["n_envs"], ctx.device, ctx.seed), teacher, obs_norm, WIDE_RANGE, iterations=iterations,
        horizon=s["horizon"], hidden=tuple(s["hidden"]), lr=s["lr"], keep=s["keep"], steps_per_iteration=steps,
        batch_size=s["batch_size"],
        act_on_estimate=s["act_on_estimate"], validate=validate, validate_every=s["validate_every"], seed=ctx.seed)
    training = clock.read()
    metrics = {**cartpole_metrics(lambda n: make(n, estimator), ctx.device, wide=True), **training}
    metrics.update({k: log[k] for k in ("loss", "error", "samples", "valid", "best")})
    metrics["estimate_real2"] = estimate_trace(make(core.scaled(100, 5), estimator),
                                               _cartpole(core.scaled(100, 5), ctx.device, EVAL_SEED,
                                                         params=REAL_ROBOT_2), ctx.device)
    config = {"task": "swingup", "ranges": WIDE_RANGE, **s, "iterations": iterations, "steps_per_iteration": steps,
              "validate_episodes": n_valid, "valid_seed": VALID_SEED, "teacher": "cartpole_teacher.pt",
              "teacher_fingerprint": teacher_print}
    return Built(config, metrics, lambda path, c, m: save_student(path, estimator.cpu(), c, m))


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
          _ppo_entry(SWINGUP, note="the swing-up setting and seed of cartpole_swingup: the same weights"), seed=2),
    Entry("cartpole_dr", "cartpole_dr.pt", UPRIGHT + "; range: 200 episodes with all four parameters drawn at random;"
          " also the wide family's draws and named robots, as cartpole_dr_wide (Part 15, step two compares it)",
          [("upright", ">=", 0.9), ("range", ">=", 0.7)], _ppo_entry(ROBUST, ranges=TEST_RANGE, wide=True), seed=2),
    Entry("cartpole_dr_wide", "cartpole_dr_wide.pt",
          UPRIGHT + "; wide: 400 episodes with the four parameters drawn from the wide family (Part 15, step two)",
          [("upright", ">=", 0.9), ("wide", ">=", 0.25)],
          _ppo_entry(ROBUST_LONG, ranges=WIDE_RANGE, wide=True, note="8,000,000 steps: twice the teacher's budget"),
          seed=1, note=_dr_wide_note),
    Entry("cartpole_teacher", "cartpole_teacher.pt",
          "as cartpole_dr_wide with half its budget (4,000,000 steps), the true physics as an extra input",
          [("upright", ">=", 0.9), ("range", ">=", 0.7), ("wide", ">=", 0.7)],
          _ppo_entry(ROBUST, ranges=WIDE_RANGE, privileged=True, wide=True), seed=0),
    Entry("cartpole_student", "cartpole_student.pt",
          "as cartpole_dr_wide, the teacher acting on the mean of the student's guesses",
          [("upright", ">=", 0.9), ("range", ">=", 0.7), ("wide", ">=", 0.7)], _train_student, seed=0),
    Entry("pick_demos", "pick_demos.npz", "share of attempted expert episodes that succeeded (300 kept, noise 0.3)",
          [("success", ">=", 0.9)], _train_pick_demos, seed=0),
    Entry("reach_demos", "reach_demos.npz", "share of expert episodes that succeeded (200, both sides)",
          [("success", ">=", 1.0)], _train_reach_demos, seed=0),
]}

if __name__ == "__main__":
    sys.exit(main())
