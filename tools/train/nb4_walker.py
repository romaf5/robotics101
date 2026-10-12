"""Train the walker policies of notebook 4 (Parts 14 and 15) with the course's PPO; a later task folds these entries
into the registry tools/train/nb4.py.

    python tools/train/nb4_walker.py <name> [--fast] [--seed S] [--steps N] [--out PATH] [--force] [--ppo KEY=VALUE]
    python tools/train/nb4_walker.py perturbations      # Part 15's table from the saved checkpoints

<name> is one of walker_nominal, walker_velocity_only, walker_pd, walker_dr. Each entry trains with explicit PPO
settings on the CPU (deterministic for a seed), evaluates the deterministic policy over 20 episodes of 1,000 control
steps in the nominal environment with an evaluation seed no training run uses, prints the mean distance travelled,
the fraction of episodes without a fall and the mean return, and writes checkpoints/<name>.pt only when the entry's
threshold is met (or with --force).
"""
import argparse
import pathlib
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from r101.envs.walker import DEFAULT_RANGES, TorchEnv, WalkerParams, make_walker  # noqa: E402
from r101.learn.ppo import load_policy, ppo_train, save_policy  # noqa: E402

EVAL_SEED = 777_777  # evaluation environments' seed; training seeds are small integers
EVAL_EPISODES = 20
N_ENVS = 64
REDRAW_EVERY = 1000  # control steps between two draws of the randomised parameters (each env takes its draw at its
#                      next reset)

# PPO settings shared by every entry (the textbook values except: 64 steps per rollout from 64 environments, and
# 10 epochs of 32 minibatches, as the usual MuJoCo PPO; see the report for what was tried).
PPO = dict(n_steps=64, gamma=0.99, lam=0.95, lr=3e-4, hidden=(64, 64), epochs=10, minibatches=32, clip=0.2,
           ent_coef=0.0, vf_coef=0.5, max_grad_norm=0.5)

FULL = {"forward": 1.0, "alive": 1.0, "control": 1e-3}
ENTRIES = {
    # name: environment settings and acceptance (minimum mean distance in m, minimum fraction without a fall)
    "walker_nominal": dict(action_mode="torque", reward_weights=FULL, randomised=False, threshold=(5.0, 0.8),
                           steps=2_000_000, seed=0),
    "walker_velocity_only": dict(action_mode="torque", reward_weights={"forward": 1.0, "alive": 0.0, "control": 0.0},
                                 randomised=False, threshold=(0.0, 0.0), steps=2_000_000, seed=1),
    "walker_pd": dict(action_mode="pd", reward_weights=FULL, randomised=False, threshold=(5.0, 0.8),
                      steps=5_000_000, seed=1),
    "walker_dr": dict(action_mode="torque", reward_weights=FULL, randomised=True, threshold=(5.0, 0.8),
                      steps=5_000_000, seed=1),
}
# Steps per entry: the nominal torque-mode policies walk after 1-2M steps. At 2M the PD policy still fell in a third
# of the evaluation episodes, and the randomised one, though it walked in the nominal world, still fell in 70-90 %
# of its training episodes under randomised physics; both get the brief's budget of 5M.
PERTURBATIONS = {"nominal": WalkerParams(), "mass x1.3": WalkerParams(mass_scale=1.3),
                 "friction x0.5": WalkerParams(friction=0.5), "motors x0.8": WalkerParams(motor_scale=0.8),
                 "delay 2 steps": WalkerParams(delay=2), "obs noise 0.02": WalkerParams(obs_noise=0.02)}


class Training(TorchEnv):
    """TorchEnv that prints progress every `every` steps and, for domain randomisation, redraws the parameters."""

    def __init__(self, env, ranges=None, seed=0, every=100_000):
        super().__init__(env, "cpu")
        self.ranges, self.rng, self.every = ranges, np.random.default_rng(seed + 1), every
        self.steps, self.calls, self.finished, self.start = 0, 0, [], time.time()
        if ranges is not None:
            env.randomize(ranges, self.rng)
            env.reset()

    def step(self, action):
        out = super().step(action)
        ended, info = out[2] | out[3], out[4]
        self.finished += list(zip(info["episode_return"][ended].tolist(), info["episode_length"][ended].tolist(),
                                  out[2][ended].tolist()))
        self.calls += 1
        self.steps += self.n_envs
        if self.ranges is not None and self.calls % REDRAW_EVERY == 0:
            self.env.randomize(self.ranges, self.rng)
        if self.steps % self.every < self.n_envs and self.finished:
            r, n, fell = (np.mean(x) for x in zip(*self.finished))
            print(f"  {self.steps:>9,} steps  return {r:8.1f}  length {n:6.1f}  fell {fell:4.0%}  "
                  f"({len(self.finished)} episodes, {time.time() - self.start:6.0f} s)", flush=True)
            self.finished = []
        return out


def measure(model, obs_norm, config, params=None, episodes=EVAL_EPISODES, seed=EVAL_SEED):
    """Deterministic policy, one episode in each of `episodes` environments with params (nominal by default): mean
    distance travelled (m), fraction of episodes without a fall, mean return and length."""
    walker = make_walker(config, episodes, seed=seed, params=params)
    env = TorchEnv(walker, "cpu")
    obs, start = env.reset(), walker.x_position()
    done = np.zeros(episodes, bool)
    distance, fell, ret, length = (np.zeros(episodes) for _ in range(4))
    with torch.no_grad():
        while not done.all():
            obs, _, term, trunc, info = env.step(model.act(obs_norm(obs), deterministic=True)[0])
            first = (term | trunc).numpy() & ~done
            distance[first] = info["final_x"].numpy()[first] - start[first]
            fell[first] = term.numpy()[first]
            ret[first] = info["episode_return"].numpy()[first]
            length[first] = info["episode_length"].numpy()[first]
            done |= first
    return {"distance": float(distance.mean()), "no_fall": float(1 - fell.mean()), "return": float(ret.mean()),
            "length": float(length.mean()), "distance_min": float(distance.min()), "episodes": episodes}


def train(name, seed=None, steps=None, fast=False, ppo_overrides=None):
    """Train entry `name` (PPO settings PPO updated by ppo_overrides); returns (model, obs_norm, config, metrics)."""
    torch.set_num_threads(1)
    entry = ENTRIES[name]
    ppo = {**PPO, **(ppo_overrides or {})}
    steps = 20_000 if fast else steps or entry["steps"]
    seed = entry["seed"] if seed is None else seed
    config = {"name": name, "action_mode": entry["action_mode"], "reward_weights": dict(entry["reward_weights"]),
              "frame_skip": 4, "episode_steps": 1000, "randomised": entry["randomised"],
              "ranges": {k: list(v) for k, v in DEFAULT_RANGES.items()} if entry["randomised"] else None,
              "redraw_every": REDRAW_EVERY if entry["randomised"] else None, "n_envs": N_ENVS, "seed": seed,
              "total_steps": steps, "ppo": {k: list(v) if isinstance(v, tuple) else v for k, v in ppo.items()}}
    env = Training(make_walker(config, N_ENVS, seed=seed), DEFAULT_RANGES if entry["randomised"] else None, seed)
    print(f"{name}: {steps:,} steps, seed {seed}, {N_ENVS} environments, {config['action_mode']} actions, "
          f"weights {config['reward_weights']}, randomised {config['randomised']}", flush=True)
    start, cpu = time.time(), time.process_time()
    model, obs_norm, log = ppo_train(env, steps, seed=seed, **ppo)
    wall, cpu = time.time() - start, time.process_time() - cpu
    last = {k: log[k][-1] for k in ("value_loss", "entropy", "approx_kl", "clip_fraction")}
    print(f"  trained in {wall:.0f} s wall, {cpu:.0f} s CPU; last update: " +
          ", ".join(f"{k} {v:.3g}" for k, v in last.items()), flush=True)
    metrics = measure(model, obs_norm, config, episodes=4 if fast else EVAL_EPISODES)
    metrics.update({"train_seconds": round(wall), "eval_seed": EVAL_SEED})
    return model, obs_norm, config, metrics


def perturbation_table(names=("walker_nominal", "walker_dr")):
    """Each checkpoint's distance and fall rate under each perturbation of PERTURBATIONS; prints and returns them."""
    torch.set_num_threads(1)
    table = {}
    for name in names:
        model, obs_norm, config, _ = load_policy(ROOT / "checkpoints" / f"{name}.pt")
        for label, params in PERTURBATIONS.items():
            m = measure(model, obs_norm, config, params=params)
            table[name, label] = m
            print(f"{name:14s} {label:15s} distance {m['distance']:6.2f} m  falls {1 - m['no_fall']:4.0%}  "
                  f"return {m['return']:7.1f}", flush=True)
    return table


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("name", choices=[*ENTRIES, "perturbations"])
    parser.add_argument("--fast", action="store_true", help="a few thousand steps: checks that the entry runs")
    parser.add_argument("--seed", type=int, default=None, help="default: the seed of the shipped checkpoint")
    parser.add_argument("--steps", type=int, default=None, help="default: the entry's steps")
    parser.add_argument("--out", type=pathlib.Path, default=None, help="default: checkpoints/<name>.pt")
    parser.add_argument("--force", action="store_true", help="write the checkpoint even below the threshold")
    parser.add_argument("--ppo", action="append", default=[], metavar="KEY=VALUE",
                        help="override a PPO setting, e.g. --ppo lr=1e-3 (recorded in the checkpoint's config)")
    args = parser.parse_args(argv)
    overrides = {}
    for item in args.ppo:
        key, value = item.split("=", 1)
        if key not in PPO:
            parser.error(f"unknown PPO setting {key!r}; expected one of {sorted(PPO)}")
        overrides[key] = tuple(int(v) for v in value.split(",")) if key == "hidden" else type(PPO[key])(value)
    if args.name == "perturbations":
        perturbation_table()
        return 0
    model, obs_norm, config, metrics = train(args.name, args.seed, args.steps, args.fast, overrides)
    min_distance, min_no_fall = ENTRIES[args.name]["threshold"]
    passed = metrics["distance"] > min_distance and metrics["no_fall"] >= min_no_fall
    print(f"{args.name} seed {config['seed']}: distance {metrics['distance']:.2f} m "
          f"(worst {metrics['distance_min']:.2f}), "
          f"without a fall {metrics['no_fall']:.0%}, return {metrics['return']:.1f}, length {metrics['length']:.0f} "
          f"over {metrics['episodes']} episodes; threshold: distance > {min_distance} m, without a fall >= "
          f"{min_no_fall:.0%}: {'met' if passed else 'MISSED'}", flush=True)
    if args.fast and args.out is None:
        print("--fast: not written (a smoke test never replaces a shipped checkpoint; pass --out to keep it)")
        return 0
    if not passed and not args.force:
        print("not written (use --force to write it anyway)")
        return 1
    out = args.out or ROOT / "checkpoints" / f"{args.name}.pt"
    save_policy(out, model, obs_norm, config, {**metrics, "threshold_met": passed})
    print(f"wrote {out} ({out.stat().st_size / 1e3:.0f} kB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
