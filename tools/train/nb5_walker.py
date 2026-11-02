"""Notebook 5's motion-tracking walker (Part 21): its settings, its training with the course's PPO, its measures and
its bars. The registry tools/train/nb5.py builds the shipped pair of files with these functions:

    python tools/train/nb5.py walker_track     # checkpoints/walker_track.pt and walker_reference.npz, or neither

and this script runs trials, which it writes only elsewhere, never under checkpoints/:

    python tools/train/nb5_walker.py walker_track --out DIR [--fast] [--seed S] [--steps N] [--ppo KEY=VALUE]
                                                  [--max-pose-error E] [--validate] [--force]

The entry records the reference motion from walker_nominal.pt (r101.envs.walker.record_reference: the policy's walk
in 8 walkers for 1,000 control steps, every whole gait cycle after the first 250 steps averaged, played 1.5 times
slower), trains a policy on TrackingWalker with ppo_train on the CPU (deterministic for a seed), and measures the
deterministic policy over 100 episodes of 1,000 control steps with an evaluation seed that no training run and no
seed selection uses. The bars (the brief's): a mean tracking reward per step of at least 0.6, a forward speed within
20 % of the reference's, and at least 80 % of the episodes run to their time limit, without a fall and without
losing the reference. A trial writes DIR/walker_reference.npz and DIR/walker_track.pt only when every bar is met, or
with --force. --fast trains 20,000 steps and measures 4 episodes, a check that the entry runs: its bars are not
checked, and it writes only with --out. The registry's build reproduces the shipped files: the same seed, steps and
PPO settings (ENTRY), and the reference recorded the same way (training and recording are deterministic on the CPU).
The shipped files were written with --validate, which adds the measures on the validation episodes the seed was
chosen on (metrics["validation"]; the registry's build always adds them); the measures of the candidate runs are
stored as recorded constants (RECORDED).
"""
import argparse
import hashlib
import os
import pathlib
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from r101.envs.walker import (TorchEnv, gait_measures, make_tracking_walker, make_walker, record_gait,  # noqa: E402
                              record_reference)
from r101.learn import hub  # noqa: E402
from r101.learn.ppo import load_policy, ppo_train, save_policy  # noqa: E402

EVAL_SEED = 777_777  # the acceptance episodes' seed; training seeds are small integers
VALIDATION_SEED = 555_555  # the episodes the shipped seed was chosen on (ENTRY)
EVAL_EPISODES = 100
N_ENVS = 64
FAST_STEPS, FAST_EPISODES = 20_000, 4
# The reference: walker_nominal's walk, recorded in REFERENCE["envs"] walkers for REFERENCE["steps"] control steps
# with the first REFERENCE["skip"] left out, played REFERENCE["slow"] times slower (record_reference).
REFERENCE = dict(source="walker_nominal.pt", envs=8, steps=1000, skip=250, seed=0, slow=1.5)
# PPO settings: those of the walker entries of notebook 4 (tools/train/nb4_walker.py), without the symmetry loss:
# the walking reward says nothing about how the legs share the work, so those entries needed it; here the reference
# moves each leg and the reward pays for matching both, so the reward itself asks for the symmetry.
PPO = dict(n_steps=64, gamma=0.99, lam=0.95, lr=3e-4, hidden=(64, 64), epochs=10, minibatches=32, clip=0.2,
           ent_coef=0.0, vf_coef=0.5, max_grad_norm=0.5, mirror_coef=0.0)
# The shipped run: PPO's settings with a learning rate of 1e-4 instead of 3e-4. At 3e-4 every seed tracked by about
# 0.8M steps, but as the exploration noise shrank (to a standard deviation of about 0.04) single updates began to
# wreck the policy (approximate KL up to 5.5) and training swung between tracking and losing the reference in up to
# 98 % of episodes; the policy left by the last update met the bars on 1 seed of 4 (RECORDED). At 1e-4 learning is
# slower and steadier: three seeds of four lost no training episode after about 1.5M steps; the fourth (seed 3)
# collapsed for a while at 4.8M steps (82 % of its training episodes lost the reference) and had recovered by 5M; the
# final policies of all four met the bars. The collapse is slowed, not cured. The seed was chosen by a rule fixed
# before these runs were measured: the configuration meeting every bar on the validation episodes on the most seeds,
# then its seed with the highest validation track_reward.
ENTRY = dict(steps=5_000_000, seed=1, max_pose_error=1.0, ppo=dict(lr=1e-4))
SHIPPED_TRAIN_SECONDS = 1580  # walker_track.pt's metrics["train_seconds"]: wall time on the build machine, under load
RECORDED = {
    "source": "Recorded constants, not measured by the run that wrote this file: the candidate runs of 5,000,000 "
              "steps the shipped seed was chosen from, each measured on 100 validation episodes (seed 555555) and "
              "100 acceptance episodes (seed 777777): track_reward, speed_ratio, no_fall",
    "lr 3e-4": {"seeds": [0, 1, 2, 3],
                "validation": [[0.734, 1.062, 0.00], [0.704, 1.143, 0.74], [0.768, 1.146, 0.00], [0.973, 1.013, 1.00]],
                "acceptance": [[0.728, 1.061, 0.00], [0.704, 1.143, 0.72], [0.776, 1.141, 0.00], [0.973, 1.013, 1.00]]},
    "lr 1e-4": {"seeds": [0, 1, 2, 3],
                "validation": [[0.958, 1.027, 1.00], [0.977, 1.010, 1.00], [0.846, 1.102, 1.00], [0.935, 0.981, 1.00]],
                "acceptance": [[0.958, 1.027, 1.00], [0.977, 1.010, 1.00], [0.846, 1.102, 1.00], [0.935, 0.981, 1.00]]},
}
BARS = {
    "track_reward": (">=", 0.6),       # mean tracking reward per step, of at most 1, over the steps the episodes ran
    "speed_ratio": ("in", (0.8, 1.2)),  # forward speed over the reference's mean speed: within 20 %
    "no_fall": (">=", 0.8),            # episodes run to the time limit, without a fall or losing the reference
}


class Training(TorchEnv):
    """TorchEnv that prints, every `every` steps, the episodes finished (return, length, share that fell and share
    that lost the reference) and the mean of each reward term per step."""

    def __init__(self, env, every=100_000):
        super().__init__(env, "cpu")
        self.every, self.steps, self.start = every, 0, time.time()
        self.finished, self.terms, self.term_steps = [], {}, 0

    def step(self, action):
        out = super().step(action)
        ended, info = (out[2] | out[3]).numpy(), out[4]
        lost = self.env.lost & out[2].numpy()
        self.finished += list(zip(info["episode_return"].numpy()[ended], info["episode_length"].numpy()[ended],
                                  (out[2].numpy() & ~lost)[ended], lost[ended]))
        for k, v in self.env.last_terms.items():
            self.terms[k] = self.terms.get(k, 0.0) + float(v.sum())
        self.term_steps += self.n_envs
        self.steps += self.n_envs
        if self.steps % self.every < self.n_envs and self.finished:
            r, n, fell, lost = (np.mean(x) for x in zip(*self.finished))
            terms = " ".join(f"{k} {v / self.term_steps:.3f}" for k, v in self.terms.items())
            print(f"  {self.steps:>9,} steps  return {r:7.1f}  length {n:6.1f}  fell {fell:4.0%}  lost {lost:4.0%}  "
                  f"({len(self.finished)} episodes, {time.time() - self.start:5.0f} s)  per step: {terms}",
                  flush=True)
            self.finished, self.terms, self.term_steps = [], {}, 0
        return out


def policy_of(model, obs_norm):
    """The deterministic policy as a function of NumPy observations."""
    return lambda obs: model.act(obs_norm(torch.as_tensor(obs)), deterministic=True)[0].numpy()


def fingerprint(reference):
    """A short hash of a reference's samples: which exact motion a policy was trained to track."""
    h = hashlib.sha256()
    for k in ("qpos", "qvel"):
        h.update(np.ascontiguousarray(reference[k], dtype=np.float64).tobytes())
    return h.hexdigest()[:16]


def make_reference(source=None):
    """(reference, config, metrics): walker_nominal's walk recorded as REFERENCE says, from the file source (default:
    the shipped one, checkpoints/walker_nominal.pt; missing, the error names the command that builds it)."""
    source = hub.require(REFERENCE["source"]) if source is None else source
    model, obs_norm, nominal_config, _ = load_policy(source)
    env = make_walker(nominal_config, REFERENCE["envs"], seed=REFERENCE["seed"])
    with torch.no_grad():
        reference = record_reference(policy_of(model, obs_norm), REFERENCE["steps"], REFERENCE["slow"], env,
                                     REFERENCE["skip"])
    state = torch.load(source, map_location="cpu", weights_only=True)["state_dict"]
    config = {**REFERENCE, "source_fingerprint": hub.fingerprint(state)}
    metrics = {"fingerprint": fingerprint(reference), "period": reference["period"], "stride": reference["stride"],
               "mean_speed": float(reference["speed"].mean()), "cycles": reference["cycles"],
               "samples": len(reference["phase"])}
    return reference, config, metrics


def run_episodes(env, policy, steps):
    """One episode in each walker of env (a TrackingWalker) under policy, up to `steps` control steps: per episode
    the steps run, the reward, the distance, whether it fell or lost the reference; the summed reward terms and
    squared errors of [pitch, six joints] and of the height (all over the steps run)."""
    n = env.n_envs
    out = {"steps": np.zeros(n), "reward": np.zeros(n), "fell": np.zeros(n, bool), "lost": np.zeros(n, bool),
           "terms": {}, "pose_sq": np.zeros(7), "height_sq": 0.0}
    obs, running = env.reset(), np.ones(n, bool)
    x0, x_end = env.x_position().copy(), env.x_position().copy()
    for _ in range(steps):
        target = env.reference_state((env.phase + env.dt / env.gait_period) % 1.0)  # at the phase the step reaches
        with torch.no_grad():
            action = policy(obs)
        obs, reward, terminated, truncated, info = env.step(action)
        reached = info["final_obs"]  # [z, pitch, six joints, ...] of the state reached (no sensor noise here)
        out["pose_sq"] += (((reached[:, 1:8] - target[:, 2:9]) ** 2) * running[:, None]).sum(0)
        out["height_sq"] += float((((reached[:, 0] - target[:, 1]) ** 2) * running).sum())
        out["reward"] += reward * running
        out["steps"] += running
        for k, v in env.last_terms.items():
            out["terms"][k] = out["terms"].get(k, 0.0) + float((v * running).sum())
        out["lost"] |= running & terminated & env.lost
        out["fell"] |= running & terminated & ~env.lost
        x_end = np.where(running, info["final_x"], x_end)
        running &= ~(terminated | truncated)
    out["distance"] = x_end - x0
    return out


GAIT_KEYS = ("speed", "period", "flight", "double", "lr_ratio", "step_length_right", "step_length_left",
             "step_ratio", "reach_right", "reach_left", "mirror_hip", "mirror_knee", "mirror_ankle", "clearance",
             "pitch_abs", "hip_height", "cot", "effort", "action_change")


def measure(model, obs_norm, config, reference, episodes=EVAL_EPISODES, seed=EVAL_SEED):
    """The deterministic policy's measures over one episode in each of `episodes` walkers (seed): the bars'
    track_reward (mean reward per step over the steps run), speed_ratio (forward speed over the reference's mean
    speed) and no_fall (the share of episodes run to the time limit); also track_return (the reward per step with
    the steps after an episode ended counted as 0), the shares that fell and that lost the reference, each term's
    mean per step, the RMS error of each tracked angle and of the height, the gait (gait_measures, after the first
    second), and no_fall_free: the share without a fall when losing the reference does not end an episode."""
    policy, T = policy_of(model, obs_norm), config["episode_steps"]
    env = make_tracking_walker(config, reference, episodes, seed=seed)
    run, dt = run_episodes(env, policy, T), env.dt  # dt: the control step (the physics step times frame_skip)
    total = run["steps"].sum()
    m = {"track_reward": float(run["reward"].sum() / total),
         "track_return": float(run["reward"].sum() / (episodes * T)),
         "speed": float(run["distance"].sum() / (total * dt)),
         "reference_speed": float(np.mean(reference["speed"]))}
    m["speed_ratio"] = m["speed"] / m["reference_speed"]
    m["no_fall"] = float(1.0 - (run["fell"] | run["lost"]).mean())
    m["fell"], m["lost"] = float(run["fell"].mean()), float(run["lost"].mean())
    m["terms"] = {k: float(v / total) for k, v in run["terms"].items()}
    names = ("pitch", "right_hip", "right_knee", "right_ankle", "left_hip", "left_knee", "left_ankle")
    m["rms_error"] = {k: float(np.sqrt(v / total)) for k, v in zip(names, run["pose_sq"])}
    m["rms_error"]["height"] = float(np.sqrt(run["height_sq"] / total))
    free = run_episodes(make_tracking_walker({**config, "max_pose_error": float("inf")}, reference, episodes,
                                             seed=seed), policy, T)
    m["no_fall_free"] = float(1.0 - free["fell"].mean())
    with torch.no_grad():
        g = gait_measures(record_gait(make_tracking_walker(config, reference, episodes, seed=seed), policy, T))
    m["gait"] = {k: g[k] for k in GAIT_KEYS}
    m["episodes"], m["seed"] = episodes, seed
    return m


def check(metrics):
    """{bar: (value, met)} for BARS."""
    out = {}
    for key, (op, bar) in BARS.items():
        v = metrics[key]
        met = bar[0] <= v <= bar[1] if op == "in" else {">=": v >= bar, "<=": v <= bar}[op]
        out[f"{key} {op} {bar}"] = (v, bool(met))
    return out


def destination(out, fast, force=False):
    """The directory a trial is written into: out; None (nothing written) for a fast run without out. A trial needs
    out otherwise (force or not), and out never lies inside checkpoints/, which only the registry writes."""
    rebuild = "the shipped files are built by: python tools/train/nb5.py walker_track"
    if out is None:
        if fast:
            return None
        raise SystemExit(f"a trial needs --out DIR; {rebuild}")
    out = pathlib.Path(out).resolve()
    if out.is_relative_to(hub.CHECKPOINTS.resolve()):
        raise SystemExit(f"a trial is never written into checkpoints/ ({out}): pass another --out; {rebuild}")
    return out


def train(seed=None, steps=None, fast=False, ppo_overrides=None, max_pose_error=None, source=None):
    """Record the reference (from source, the walker_nominal.pt to record it from: make_reference's), train the
    tracking policy and measure it; returns (model, obs_norm, config, metrics, (reference, reference_config,
    reference_metrics))."""
    torch.set_num_threads(1)
    ppo = {**PPO, **ENTRY["ppo"], **(ppo_overrides or {})}
    steps = FAST_STEPS if fast else steps or ENTRY["steps"]
    seed = ENTRY["seed"] if seed is None else seed
    start = time.time()
    reference, ref_config, ref_metrics = make_reference(source)
    print(f"reference: {ref_metrics['cycles']} cycles of {REFERENCE['source']} averaged, played {REFERENCE['slow']} "
          f"times slower: period {reference['period']:.2f} s, {ref_metrics['samples']} samples, stride "
          f"{reference['stride']:.3f} m, mean speed {ref_metrics['mean_speed']:.3f} m/s "
          f"({time.time() - start:.0f} s)", flush=True)
    config = {"name": "walker_track", "action_mode": "torque", "frame_skip": 4, "episode_steps": 1000,
              "max_pose_error": ENTRY["max_pose_error"] if max_pose_error is None else max_pose_error,
              "gait_period": reference["period"], "reference": "walker_reference.npz",
              "reference_fingerprint": ref_metrics["fingerprint"], "reference_source": REFERENCE["source"],
              "slow": REFERENCE["slow"], "n_envs": N_ENVS, "seed": seed, "total_steps": steps,
              "ppo": {k: list(v) if isinstance(v, tuple) else v for k, v in ppo.items()}}
    env = Training(make_tracking_walker(config, reference, N_ENVS, seed=seed))
    print(f"walker_track: {steps:,} steps, seed {seed}, {N_ENVS} environments, max pose error "
          f"{config['max_pose_error']} rad², PPO {config['ppo']} (the shipped run's {ENTRY['steps']:,} steps took "
          f"{SHIPPED_TRAIN_SECONDS:,} s of wall time on one thread, measured on the build machine under load)",
          flush=True)
    start, cpu = time.time(), time.process_time()
    model, obs_norm, log = ppo_train(env, steps, seed=seed, **ppo)
    wall, cpu = time.time() - start, time.process_time() - cpu
    last = {k: log[k][-1] for k in ("value_loss", "entropy", "approx_kl", "clip_fraction")}
    print(f"  trained in {wall:.0f} s wall, {cpu:.0f} s CPU; last update: " +
          ", ".join(f"{k} {v:.3g}" for k, v in last.items()), flush=True)
    metrics = measure(model, obs_norm, config, reference, FAST_EPISODES if fast else EVAL_EPISODES)
    metrics.update({"train_seconds": round(wall), "fast": fast, "candidates": RECORDED})
    return model, obs_norm, config, metrics, (reference, ref_config, ref_metrics)


def _overrides(items, parser):
    out = {}
    for item in items:
        key, value = item.split("=", 1)
        if key not in PPO:
            parser.error(f"unknown PPO setting {key!r}; expected one of {sorted(PPO)}")
        out[key] = tuple(int(v) for v in value.split(",")) if key == "hidden" else type(PPO[key])(value)
    return out


def _write(path, save):
    """save(temporary path), then the file renamed into place: no partial file is left under its name."""
    tmp = path.with_name(path.name + ".tmp")
    save(tmp)
    os.replace(tmp, path)
    print(f"wrote {path} ({path.stat().st_size / 1e3:.0f} kB)", flush=True)


def save_reference(path, reference, ref_config, ref_metrics):
    """The reference as walker_reference.npz holds it: hub.save_demos (plain arrays, config and metrics as JSON)."""
    hub.save_demos(path, {k: np.asarray(v) for k, v in reference.items()}, ref_config, ref_metrics)


def save_track(path, model, obs_norm, config, metrics):
    """The policy as walker_track.pt holds it: save_policy, config and metrics as plain Python numbers and containers
    so that the file loads with weights_only=True."""
    save_policy(path, model, obs_norm, hub.plain(config), hub.plain(metrics))


def write_files(out, model, obs_norm, config, metrics, reference, ref_config, ref_metrics):
    """A trial's DIR/walker_reference.npz (save_reference) and DIR/walker_track.pt (save_track), each saved under a
    temporary name and then renamed into place."""
    out.mkdir(parents=True, exist_ok=True)
    _write(out / "walker_reference.npz", lambda p: save_reference(p, reference, ref_config, ref_metrics))
    _write(out / "walker_track.pt", lambda p: save_track(p, model, obs_norm, config, metrics))


def report(metrics):
    """Print the measures."""
    print(f"over {metrics['episodes']} episodes (seed {metrics['seed']}): track_reward {metrics['track_reward']:.3f} "
          f"(track_return {metrics['track_return']:.3f}), speed {metrics['speed']:.3f} m/s against "
          f"{metrics['reference_speed']:.3f} (ratio {metrics['speed_ratio']:.3f}), no_fall {metrics['no_fall']:.2f} "
          f"(fell {metrics['fell']:.2f}, lost the reference {metrics['lost']:.2f}; without that termination "
          f"no_fall {metrics['no_fall_free']:.2f})", flush=True)
    print("  terms per step: " + ", ".join(f"{k} {v:.3f}" for k, v in metrics["terms"].items()))
    print("  RMS error: " + ", ".join(f"{k} {v:.3f}" for k, v in metrics["rms_error"].items()))
    print("  gait: " + ", ".join(f"{k} {v:.3g}" for k, v in metrics["gait"].items()), flush=True)


def validation(model, obs_norm, config, reference, episodes):
    """The measures on the validation episodes the shipped seed was chosen on (VALIDATION_SEED), printed."""
    measures = measure(model, obs_norm, config, reference, episodes, VALIDATION_SEED)
    print("validation:", end=" ")
    report(measures)
    return measures


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("name", choices=["walker_track"])
    parser.add_argument("--fast", action="store_true", help="20,000 steps and 4 episodes: checks that the entry runs")
    parser.add_argument("--seed", type=int, default=None, help="default: the seed of the shipped checkpoint")
    parser.add_argument("--out", type=pathlib.Path, default=None,
                        help="the trial's directory (needed unless --fast; never under checkpoints/, which nb5.py "
                             "writes)")
    parser.add_argument("--steps", type=int, default=None, help="default: the shipped run's steps")
    parser.add_argument("--ppo", action="append", default=[], metavar="KEY=VALUE",
                        help="override a PPO setting, e.g. --ppo lr=1e-4 (recorded in the trial's config)")
    parser.add_argument("--max-pose-error", type=float, default=None, help="rad², default the shipped run's")
    parser.add_argument("--validate", action="store_true",
                        help=f"also measure on the validation episodes (seed {VALIDATION_SEED})")
    parser.add_argument("--force", action="store_true", help="write the trial even below the bars")
    args = parser.parse_args(argv)
    out = destination(args.out, args.fast, args.force)
    model, obs_norm, config, metrics, (reference, ref_config, ref_metrics) = train(
        args.seed, args.steps, args.fast, _overrides(args.ppo, parser), args.max_pose_error)
    report(metrics)
    if args.validate:
        metrics["validation"] = validation(model, obs_norm, config, reference, metrics["episodes"])
    bars = check(metrics)
    passed = all(met for _, met in bars.values())
    for bar, (value, met) in bars.items():
        print(f"  {bar:28s} {value:8.3f}  {'met' if met else 'MISSED'}" + (" (not checked: --fast)" * args.fast))
    if not args.fast:
        print(f"acceptance {'met' if passed else 'MISSED'}", flush=True)
    if out is None:
        print("--fast: not written (pass --out to keep it)")
        return 0
    if not (passed or args.fast or args.force):
        print("not written (--force writes it anyway)")
        return 1
    write_files(out, model, obs_norm, config, {**metrics, "threshold_met": passed}, reference, ref_config,
                ref_metrics)
    return 0


if __name__ == "__main__":
    sys.exit(main())
