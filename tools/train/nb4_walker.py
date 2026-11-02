"""The walker policies of notebook 4 (Parts 14 and 15): their settings, their training with the course's PPO, their
measures and their bars. The registry tools/train/nb4.py builds the shipped files with these functions:

    python tools/train/nb4.py walker_nominal               # checkpoints/walker_nominal.pt, refused below its bars

and this script runs trials, which it writes only elsewhere, never under checkpoints/:

    python tools/train/nb4_walker.py <name> --out PATH [--fast] [--seed S] [--steps N] [--force]
                                            [--ppo KEY=VALUE] [--reward KEY=VALUE] [--gait-period T] [--init PATH]
    python tools/train/nb4_walker.py perturbations         # Part 15's table from the shipped files

<name> is one of walker_velocity_only, walker_nominal, walker_pd, walker_dr, walker_no_symmetry (ENTRIES). Each entry
trains with explicit PPO settings on the CPU (deterministic for a seed and a thread count: the shipped files were
trained on one thread), measures the deterministic policy's gait (r101.envs.walker's record_gait and gait_measures)
over 100 episodes of 1,000 control steps in the nominal environment with an evaluation seed no training run or seed
selection uses, and checks the entry's bars (acceptance). walker_dr is also measured on its training distribution of
physical parameters (100 more episodes), and its registry build stores Part 15's perturbation table (walker_nominal
against walker_dr, 100 episodes per row and policy; not run for a trial). The gait bars need the cost of transport
of walker_velocity_only.pt, and walker_dr continues from walker_nominal.pt: build them in the order
walker_velocity_only, walker_nominal, walker_pd, walker_dr (the registry's order; walker_no_symmetry needs neither).
A trial is written to PATH only when the entry's bars are met, or with --force; a trial reads the files it needs
from checkpoints/.
"""
import argparse
import importlib.util
import pathlib
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from r101.envs.walker import (DEFAULT_RANGES, TorchEnv, VecWalker, WalkerParams, gait_measures,  # noqa: E402
                              make_walker, record_gait)
from r101.learn import hub  # noqa: E402
from r101.learn.ppo import load_policy, ppo_train, save_policy  # noqa: E402

EVAL_SEED = 777_777  # evaluation environments' seed; training seeds are small integers
EVAL_EPISODES = 100
N_ENVS = 64
INIT_STD = 0.3  # exploration noise (std of each action) a policy restarts with when training continues from it
REDRAW_EVERY = 1000  # control steps between two draws of the randomised parameters (each env takes its draw at its
#                      next reset)

# PPO settings shared by every entry (the textbook values except: 64 steps per rollout from 64 environments, and
# 10 epochs of 32 minibatches, as the usual MuJoCo PPO).
PPO = dict(n_steps=64, gamma=0.99, lam=0.95, lr=3e-4, hidden=(64, 64), epochs=10, minibatches=32, clip=0.2,
           ent_coef=0.0, vf_coef=0.5, max_grad_norm=0.5, mirror_coef=0.0)  # mirror_coef > 0: symmetry loss on
#                                                                         (VecWalker.mirror_obs, mirror_action)

WALK = dict(VecWalker.REWARD_WEIGHTS)  # the walking specification: the environment's default weights
VELOCITY_ONLY = {k: 0.0 for k in WALK} | {"forward": 1.0}  # forward speed, nothing else
ENTRIES = {
    # name: environment settings, the acceptance ("gait", "progress" or "limp"), and the shipped run's steps, seed,
    # the checkpoint it continued from (init: a file name, found by the caller) and its PPO settings where they
    # differ from PPO; in the registry's build order. The walking entries' seeds were chosen by a rule fixed before
    # the runs: among the seeds meeting every bar on validation episodes, the most episodes without a fall
    # (walker_dr: on its training distribution), then the smaller largest mirror error (README). The walking entries
    # train with the symmetry loss (ppo_train's mirror option): with the same reward and without it, every one of
    # four seeds limped (walker_no_symmetry, README).
    "walker_velocity_only": dict(action_mode="torque", reward_weights=VELOCITY_ONLY, randomised=False,
                                 accept="progress", steps=2_000_000, seed=0, init=None),
    "walker_nominal": dict(action_mode="torque", reward_weights=WALK, randomised=False, accept="gait",
                           steps=3_000_000, seed=0, init=None, ppo=dict(mirror_coef=4.0)),
    "walker_pd": dict(action_mode="pd", reward_weights=WALK, randomised=False, accept="gait", steps=3_000_000,
                      seed=2, init=None, ppo=dict(mirror_coef=4.0)),
    # Randomised physics from scratch (5M steps, with an earlier reward and wider ranges) gave crouched, lopsided
    # gaits; fine-tuning the walking nominal policy at a small learning rate keeps its gait while it learns to cope.
    "walker_dr": dict(action_mode="torque", reward_weights=WALK, randomised=True, accept="gait", steps=3_000_000,
                      seed=2, init="walker_nominal.pt", ppo=dict(lr=1e-4, mirror_coef=4.0)),
    # walker_nominal's specification without the symmetry loss (Part 14's contrast): it walks, and limps. Seed 2 of
    # the four, whose limp is the plainest to see: the largest mirror errors of the four and no fall on validation.
    "walker_no_symmetry": dict(action_mode="torque", reward_weights=WALK, randomised=False, accept="limp",
                               steps=3_000_000, seed=2, init=None),
}
GAIT_PERIOD = 0.8  # s: the gait clock of every entry (velocity-only sees it too but is not paid for using it)
COMMAND_SPEED = 1.2  # m/s
# The gait acceptance, over EVAL_EPISODES episodes in the nominal world, measured after the first second:
GAIT_BARS = {
    "flight": ("<=", 0.05),      # some foot on the ground at least 95 % of the time
    "speed": ("in", (1.0, 1.4)),  # m/s, at the commanded 1.2
    "lr_ratio": ("in", (0.8, 1.25)),  # left and right single support about equal
    "step_ratio": (">=", 0.8),   # and the two feet's steps: the shorter at least 80 % of the longer
    "mirror_hip": ("<", 0.25),   # rad: each leg does what the other did half a gait cycle before
    "mirror_knee": ("<", 0.25),
    "mirror_ankle": ("<", 0.25),
    "reach_right": (">", 0.0),   # m: each foot gets ahead of the hip (no straight prop trailing behind)
    "reach_left": (">", 0.0),
    "no_fall": (">=", 0.9),      # no fall in at least 90 % of the episodes
    "pitch_abs": ("<", 0.2),     # rad: the torso nearly upright
    "hip_height": (">=", 0.9),   # m: no crouch (1.0 standing)
    "cot": ("<", "velocity_only"),  # cost of transport below the velocity-only policy's
}  # double support (gait_measures' "double") is reported but has no bar: the PD walk has 5-11 %, the torque walks
#    11-26 % (README), so no one value both means something and is met comfortably by every shipped walk
TWO_LEGS = ("step_ratio", "mirror_hip", "mirror_knee", "mirror_ankle")  # the bars of two legs that share the work
# walker_no_symmetry's acceptance: it walks (GAIT_BARS' speed, flight and no-fall bars) and misses at least one of
# the two-leg bars (TWO_LEGS: a step ratio under 0.8 or a mirror error of 0.25 rad or more)
LIMP_BARS = ("speed", "flight", "no_fall")
# Part 15's rows: each physical change alone (mass x1.15 and motors x0.9 at the edge of their training ranges,
# friction 0.75 near the low end of 0.7 to 1.3), one step of delay (the middle of 0 to 2) and two (its edge), the
# three physical changes together, with and without one step of delay, and one row beyond the ranges.
PERTURBATIONS = {
    "nominal world": WalkerParams(),
    "mass x1.15": WalkerParams(mass_scale=1.15),
    "friction x0.75": WalkerParams(friction=0.75),
    "motors x0.9": WalkerParams(motor_scale=0.9),
    "delay 1 step": WalkerParams(delay=1),
    "delay 2 steps": WalkerParams(delay=2),
    "combined (mass x1.15, friction x0.75, motors x0.9)": WalkerParams(mass_scale=1.15, friction=0.75,
                                                                      motor_scale=0.9),
    "combined + delay 1": WalkerParams(mass_scale=1.15, friction=0.75, motor_scale=0.9, delay=1),
    "beyond both: mass x1.3, friction x0.5, motors x0.8": WalkerParams(mass_scale=1.3, friction=0.5,
                                                                       motor_scale=0.8),
}


class Training(TorchEnv):
    """TorchEnv that prints progress every `every` steps (episodes, falls and the mean of each reward term per
    step) and, for domain randomisation, redraws the parameters."""

    def __init__(self, env, ranges=None, seed=0, every=100_000):
        super().__init__(env, "cpu")
        self.ranges, self.rng, self.every = ranges, np.random.default_rng(seed + 1), every
        self.steps, self.calls, self.finished, self.start = 0, 0, [], time.time()
        self.terms, self.term_steps = {}, 0
        if ranges is not None:
            env.randomize(ranges, self.rng)
            env.reset()

    def step(self, action):
        out = super().step(action)
        ended, info = out[2] | out[3], out[4]
        self.finished += list(zip(info["episode_return"][ended].tolist(), info["episode_length"][ended].tolist(),
                                  out[2][ended].tolist()))
        for k, v in self.env.last_terms.items():
            self.terms[k] = self.terms.get(k, 0.0) + float(v.sum())
        self.term_steps += self.n_envs
        self.calls += 1
        self.steps += self.n_envs
        if self.ranges is not None and self.calls % REDRAW_EVERY == 0:
            self.env.randomize(self.ranges, self.rng)
        if self.steps % self.every < self.n_envs and self.finished:
            r, n, fell = (np.mean(x) for x in zip(*self.finished))
            terms = " ".join(f"{k} {v / self.term_steps:+.3f}" for k, v in self.terms.items() if v)
            print(f"  {self.steps:>9,} steps  return {r:8.1f}  length {n:6.1f}  fell {fell:4.0%}  "
                  f"({len(self.finished)} episodes, {time.time() - self.start:6.0f} s)  per step: {terms}",
                  flush=True)
            self.finished, self.terms, self.term_steps = [], {}, 0
        return out


def policy_of(model, obs_norm):
    """The deterministic policy as a function of NumPy observations, for record_gait."""
    return lambda obs: model.act(obs_norm(torch.as_tensor(obs)), deterministic=True)[0]


def episodes_of(rec, keep):
    """The part of record_gait's record that belongs to the episodes where keep (N,) is True."""
    return {k: v if np.ndim(v) == 0 else v[keep] if np.ndim(v) == 1 else v[:, keep] for k, v in rec.items()}


def measure(model, obs_norm, config, params=None, episodes=EVAL_EPISODES, seed=EVAL_SEED):
    """The deterministic policy's gait measures (gait_measures) over one episode in each of `episodes`
    environments with params (nominal by default), plus the mean distance travelled (m) over the whole episode and
    cot_no_fall, the cost of transport of the episodes that did not fall."""
    walker = make_walker(config, episodes, seed=seed, params=params)
    with torch.no_grad():
        rec = record_gait(walker, policy_of(model, obs_norm), steps=config.get("episode_steps", 1000))
    g = gait_measures(rec)
    last = rec["alive"].sum(0) - 1  # each episode's last recorded step (-1: ended at once)
    end = rec["x"][np.maximum(last, 0), np.arange(episodes)]
    g["distance"] = float(np.where(last >= 0, end - rec["x"][0], 0.0).mean())
    g["cot_no_fall"] = gait_measures(episodes_of(rec, ~rec["fell"]))["cot"] if not rec["fell"].all() else np.nan
    g["episodes"] = episodes
    return g


def randomised_params(n, seed):
    """n WalkerParams drawn from the training ranges DEFAULT_RANGES (WalkerParams.sample) with generator seed."""
    rng = np.random.default_rng(seed)
    return [WalkerParams.sample(rng) for _ in range(n)]


def velocity_only_cot(ctx):
    """The cost of transport stored in walker_velocity_only.pt, the bar of the walking entries: the file ctx.find
    gives (ctx: the registry's Context; its file in --out if there is one, else the shipped one, else
    FileNotFoundError naming the command that builds it)."""
    path = ctx.find("walker_velocity_only.pt")
    return float(torch.load(path, map_location="cpu", weights_only=True)["metrics"]["cot"])


_MET = {">=": lambda v, b: v >= b, "<=": lambda v, b: v <= b, "<": lambda v, b: v < b, ">": lambda v, b: v > b}


def two_leg_bars_missed(metrics):
    """How many of the two-leg bars (the TWO_LEGS of GAIT_BARS) the gait measures miss: 0 for two legs that share
    the work, up to 4."""
    return sum(not _MET[GAIT_BARS[k][0]](metrics[k], GAIT_BARS[k][1]) for k in TWO_LEGS)


def acceptance(name):
    """The bars of entry `name` as the registry's thresholds (metric key, op, bound), op one of >=, <=, < and >:
    "gait" is GAIT_BARS (a range as two thresholds; the cost-of-transport bound is velocity_only_cot, a function of
    the registry's Context) and, for walker_dr, no fall in at least 90 % of the episodes on its training
    distribution ("randomised_world.no_fall"); "progress" is forward progress; "limp" is LIMP_BARS of GAIT_BARS and
    at least one two-leg bar missed."""
    entry = ENTRIES[name]
    if entry["accept"] == "progress":
        return [("distance", ">", 0.0)]
    out = [("randomised_world.no_fall", ">=", 0.9)] if entry["randomised"] else []
    for key in LIMP_BARS if entry["accept"] == "limp" else GAIT_BARS:
        op, bar = GAIT_BARS[key]
        if op == "in":
            out += [(key, ">=", bar[0]), (key, "<=", bar[1])]
        else:
            out.append((key, op, velocity_only_cot if bar == "velocity_only" else bar))
    if entry["accept"] == "limp":
        out.append(("two_leg_bars_missed", ">=", 1))
    return out


def settings(name, seed=None, steps=None, fast=False, ppo_overrides=None, reward_overrides=None,
             gait_period=GAIT_PERIOD, init=None):
    """(config, ppo) of a run of entry `name` (train's arguments): the config its file stores (save_policy adds the
    network's sizes) and its PPO settings, PPO updated by the entry's and by ppo_overrides."""
    entry = ENTRIES[name]
    ppo = {**PPO, **entry.get("ppo", {}), **(ppo_overrides or {})}
    steps = 20_000 if fast else steps or entry["steps"]
    seed = entry["seed"] if seed is None else seed
    config = {"name": name, "action_mode": entry["action_mode"],
              "reward_weights": {**entry["reward_weights"], **(reward_overrides or {})},
              "command_speed": COMMAND_SPEED, "gait_period": gait_period, "frame_skip": 4, "episode_steps": 1000,
              "randomised": entry["randomised"],
              "ranges": {k: list(v) for k, v in DEFAULT_RANGES.items()} if entry["randomised"] else None,
              "redraw_every": REDRAW_EVERY if entry["randomised"] else None, "n_envs": N_ENVS, "seed": seed,
              "total_steps": steps, "ppo": {k: list(v) if isinstance(v, tuple) else v for k, v in ppo.items()},
              "init": None if init is None else pathlib.Path(init).name,
              "init_std": None if init is None else INIT_STD}
    return config, ppo


def train(name, seed=None, steps=None, fast=False, ppo_overrides=None, reward_overrides=None,
          gait_period=GAIT_PERIOD, init=None):
    """Train entry `name` (PPO settings PPO updated by ppo_overrides, reward weights by reward_overrides), from
    scratch or, with init (a checkpoint path), onwards from that policy and its normaliser, with the torch threads
    the caller set (the shipped files: one); fast: 20,000 steps and 4 evaluation episodes. Returns (model, obs_norm,
    config, metrics)."""
    entry = ENTRIES[name]
    config, ppo = settings(name, seed, steps, fast, ppo_overrides, reward_overrides, gait_period, init)
    steps, seed = config["total_steps"], config["seed"]
    options = {}  # for ppo_train: the policy to continue from, the mirror maps of the symmetry loss
    if init is not None:
        model, obs_norm, init_config, _ = load_policy(init)
        if init_config["obs_dim"] != (17 if gait_period is None else 19):
            raise SystemExit(f"{init} has a different observation ({init_config['obs_dim']} numbers)")
        with torch.no_grad():  # a trained policy's noise has shrunk to almost nothing: give it room to explore
            model.log_std.fill_(float(np.log(INIT_STD)))
        options = {"model": model, "obs_norm": obs_norm}
    if ppo["mirror_coef"]:  # the mirror-image walker should act as the mirror image of the walker
        options["mirror"] = (VecWalker.mirror_obs, VecWalker.mirror_action)
    env = Training(make_walker(config, N_ENVS, seed=seed), DEFAULT_RANGES if entry["randomised"] else None, seed)
    print(f"{name}: {steps:,} steps, seed {seed}, {N_ENVS} environments, {config['action_mode']} actions, "
          f"weights {config['reward_weights']}, gait period {gait_period}, randomised {config['randomised']}, "
          f"from {config['init'] or 'scratch'}, symmetry loss {ppo['mirror_coef']}", flush=True)
    start, cpu = time.time(), time.process_time()
    model, obs_norm, log = ppo_train(env, steps, seed=seed, **ppo, **options)
    wall, cpu = time.time() - start, time.process_time() - cpu
    last = {k: log[k][-1] for k in ("value_loss", "entropy", "approx_kl", "clip_fraction")}
    print(f"  trained in {wall:.0f} s wall, {cpu:.0f} s CPU; last update: " +
          ", ".join(f"{k} {v:.3g}" for k, v in last.items()), flush=True)
    episodes = 4 if fast else EVAL_EPISODES
    metrics = measure(model, obs_norm, config, episodes=episodes)
    metrics.update({"two_leg_bars_missed": two_leg_bars_missed(metrics), "train_seconds": round(wall),
                    "eval_seed": EVAL_SEED})
    if entry["randomised"]:  # also on its own training distribution: physics drawn with a seed of its own
        metrics["randomised_world"] = measure(model, obs_norm, config, randomised_params(episodes, EVAL_SEED + 1),
                                              episodes)
        metrics["randomised_world"]["params_seed"] = EVAL_SEED + 1
    return model, obs_norm, config, metrics


def perturbation_table(nominal, randomised, episodes=EVAL_EPISODES):
    """Part 15's table: for each row of PERTURBATIONS, the nominal and the randomised policy (each a (model,
    obs_norm, config) triple) over the same `episodes` start states; per row and policy the share of episodes with a
    fall, the mean speed (m/s) and the cost of transport of the episodes that did not fall. Prints and returns
    {row: {"nominal": {...}, "randomised": {...}}}."""
    table = {}
    for label, params in PERTURBATIONS.items():
        row = {}
        for who, (model, obs_norm, config) in (("nominal", nominal), ("randomised", randomised)):
            m = measure(model, obs_norm, config, params=params, episodes=episodes)
            row[who] = {"falls": 1.0 - m["no_fall"], "speed": m["speed"], "cot_no_fall": m["cot_no_fall"],
                        "episodes": episodes}
        table[label] = row
        print(f"  {label:52s}" + "".join(f"  {who}: falls {r['falls']:4.0%} speed {r['speed']:4.2f} "
                                        f"CoT {r['cot_no_fall']:5.3f}" for who, r in row.items()), flush=True)
    return table


def _overrides(items, allowed, parser, what):
    out = {}
    for item in items:
        key, value = item.split("=", 1)
        if key not in allowed:
            parser.error(f"unknown {what} {key!r}; expected one of {sorted(allowed)}")
        out[key] = tuple(int(v) for v in value.split(",")) if key == "hidden" else type(allowed[key])(value)
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("name", choices=[*ENTRIES, "perturbations"])
    parser.add_argument("--out", type=pathlib.Path, default=None,
                        help="the trial's file (needed to train; never under checkpoints/, which nb4.py writes)")
    parser.add_argument("--fast", action="store_true", help="a few thousand steps: checks that the entry runs")
    parser.add_argument("--seed", type=int, default=None, help="default: the seed of the shipped checkpoint")
    parser.add_argument("--steps", type=int, default=None, help="default: the entry's steps")
    parser.add_argument("--force", action="store_true", help="write the trial even below the entry's bars")
    parser.add_argument("--ppo", action="append", default=[], metavar="KEY=VALUE",
                        help="override a PPO setting, e.g. --ppo lr=1e-3 (recorded in the trial's config)")
    parser.add_argument("--reward", action="append", default=[], metavar="KEY=VALUE",
                        help="override a reward weight, e.g. --reward flight=0 (recorded in the config)")
    parser.add_argument("--init", type=pathlib.Path, default=None,
                        help="continue training from this checkpoint's policy (default: the entry's init, if any, "
                             "from checkpoints/)")
    parser.add_argument("--gait-period", type=float, default=GAIT_PERIOD,
                        help="s, the gait clock's period (0: no clock; then pass --reward clock=0 too)")
    args = parser.parse_args(argv)
    ppo = _overrides(args.ppo, PPO, parser, "PPO setting")
    reward = _overrides(args.reward, {k: 0.0 for k in WALK}, parser, "reward weight")
    if args.name != "perturbations" and args.out is None:
        parser.error("a trial needs --out PATH; the shipped files are built by: python tools/train/nb4.py "
                     f"{args.name}")
    if args.name != "perturbations" and args.out.resolve().is_relative_to(hub.CHECKPOINTS.resolve()):
        parser.error("a trial is never written under checkpoints/ (nb4.py is its only writer): give --out "
                     f"elsewhere, or build the shipped file with: python tools/train/nb4.py {args.name}")
    torch.set_num_threads(1)  # as the shipped files were trained (the registry's default for these entries)
    if args.name == "perturbations":
        policies = [hub.load_ppo(f"{n}.pt")[:3] for n in ("walker_nominal", "walker_dr")]
        perturbation_table(*policies)
        return 0
    init = args.init or (hub.require(ENTRIES[args.name]["init"]) if ENTRIES[args.name]["init"] else None)
    model, obs_norm, config, metrics = train(args.name, args.seed, args.steps, args.fast, ppo, reward,
                                             args.gait_period or None, init)
    print(f"{args.name} seed {config['seed']} over {metrics['episodes']} episodes: " +
          ", ".join(f"{k} {v:.3g}" for k, v in metrics.items() if isinstance(v, float)), flush=True)
    if "randomised_world" in metrics:
        print("  on the training distribution: " + ", ".join(
            f"{k} {v:.3g}" for k, v in metrics["randomised_world"].items() if isinstance(v, float)), flush=True)
    # the registry, loaded from its file (the name nb4 may be another module's): a trial meets its entry's bars
    spec = importlib.util.spec_from_file_location("nb4_registry", ROOT / "tools" / "train" / "nb4.py")
    nb4 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(nb4)
    rows = nb4.check(nb4.REGISTRY[args.name], metrics, nb4.Context(config["seed"], "cpu", args.fast, hub.CHECKPOINTS))
    passed = all(ok for *_, ok in rows)
    for key, op, value, bound, ok in rows:
        print(f"  {key} {op} {bound:.4g}".ljust(36) + f"{value:8.3f}  {'met' if ok else 'MISSED'}")
    print(f"acceptance {'met' if passed else 'MISSED'}", flush=True)
    if not passed and not args.force:
        print("not written (use --force to write it anyway)")
        return 1
    save_policy(args.out, model, obs_norm, config, {**metrics, "threshold_met": passed})
    print(f"wrote {args.out} ({args.out.stat().st_size / 1e3:.0f} kB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
