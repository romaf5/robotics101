"""The cart-pole latent world model of notebook 5 (Part 20): its training, its checks and its thresholds. The registry
tools/train/nb5.py builds the shipped file with these functions:

    python tools/train/nb5.py latent_cartpole          # checkpoints/latent_cartpole.pt, refused below a threshold

and this script runs trials, which it writes only elsewhere, never under checkpoints/:

    python tools/train/nb5_worldmodel.py --out PATH [--steps 3000] [--seed 0] [--device D] [--force]

The same calls as the notebook: trajectories() for the data, latent_train() for the training, and the three checks
on 100 held-out sequences at 5 latent steps: (a) pixel error at most 0.8 × repeating the last frame, (b) at most
0.8 × the no-dynamics ablation (the decoded first latent held), (c) the pole angle read off the imagined frame at
most 0.5 × as far from the truth as the better of two static guesses, the start angle and "always hanging"
(sequences whose pole turned by more than 0.5 rad, at least MIN_ANGLE_SEQUENCES of them). (c) is the evidence of
dynamics; (a) and (b) are sanity limits, which a frozen blurred picture can meet. A trial that misses any check is
not written unless --force is given. Deterministic for a seed and device type.
"""
import argparse
import pathlib
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from r101.core import pick_device  # noqa: E402
from r101.dynamics import cartpole_dynamics  # noqa: E402
from r101.learn import hub  # noqa: E402
from r101.learn.worldmodel import (LatentModel, angle_tracking, latent_prediction_error, latent_train,  # noqa: E402
                                   save_worldmodel, trajectories)
from r101.optimal import discretize  # noqa: E402

STEPS = 3000  # gradient steps of the shipped model
FAST_STEPS = 20  # a --fast run of the registry: checks that the entry runs end to end
THRESHOLDS = {"vs_repeat": 0.8, "vs_no_dynamics": 0.8, "angle_ratio": 0.5}  # each measure at most this
MIN_ANGLE_SEQUENCES = 20  # (c) needs at least this many held-out sequences whose pole turned by more than 0.5 rad


def train(steps=STEPS, seed=0, device=None):
    """Train the latent model on 400 random-force trajectories and measure it on 100 held-out ones (the checks
    above); returns (model on the CPU, metrics). Prints its progress and results."""
    torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False
    step = discretize(cartpole_dynamics, 0.02)
    true_step = lambda x, u: step(x, u[..., 0])  # noqa: E731
    rng = np.random.default_rng(seed)
    train_set, test = trajectories(true_step, 400, 20, rng), trajectories(true_step, 100, 20, rng)
    torch.manual_seed(seed)
    model, device = LatentModel(), pick_device(device)
    print(f"training the latent model for {steps} steps on {device}", flush=True)
    wall, cpu = time.time(), time.process_time()
    latent_train(model, train_set, steps=steps, horizon=5, seed=seed, device=device)
    wall, cpu = time.time() - wall, time.process_time() - cpu
    model = model.cpu()
    err = latent_prediction_error(model, test, 10)
    angle_model, angle_start, angle_hanging, n = angle_tracking(model, test, steps=5)
    metrics = {"steps": steps, "seed": seed, "device": device.type, "wall_seconds": wall, "cpu_seconds": cpu,
               "pixel_mse": err, "angle_error_model": angle_model, "angle_error_start": angle_start,
               "angle_error_hanging": angle_hanging, "angle_sequences": n,
               "vs_repeat": err["model"][4] / err["repeat"][4],
               "vs_no_dynamics": err["model"][4] / err["no_dynamics"][4],
               "angle_ratio": angle_model / min(angle_start, angle_hanging)}
    print(f"wall {wall:.0f} s, cpu {cpu:.0f} s")
    print("pixel MSE at latent steps 1, 5, 10:")
    for k, v in err.items():
        print(f"  {k:12s} {v[0]:.5f} {v[4]:.5f} {v[9]:.5f}")
    print(f"angle error after 5 steps: imagined {angle_model:.3f} rad, start angle {angle_start:.3f} rad, "
          f"always hanging {angle_hanging:.3f} rad ({n} sequences)")
    for k, limit in THRESHOLDS.items():
        print(f"  {k:15s} {metrics[k]:.3f} (must be <= {limit})")
    return model, metrics


def missed(metrics):
    """The checks metrics miss: keys of THRESHOLDS, and "angle_sequences" when (c) rests on too few sequences."""
    return [k for k, limit in THRESHOLDS.items() if not metrics[k] <= limit] + (
        [] if metrics["angle_sequences"] >= MIN_ANGLE_SEQUENCES else ["angle_sequences"])


def main(argv=None):
    """Parse the arguments, train, check the thresholds and write the trial."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--steps", type=int, default=STEPS)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default=None)
    ap.add_argument("--force", action="store_true", help="write the trial even if a check fails")
    ap.add_argument("--out", type=pathlib.Path, default=None,
                    help="the trial's file (needed; never under checkpoints/, which nb5.py writes)")
    args = ap.parse_args(argv)
    if args.out is None:
        ap.error("a trial needs --out PATH; the shipped file is built by: python tools/train/nb5.py latent_cartpole")
    if args.out.resolve().is_relative_to(hub.CHECKPOINTS.resolve()):
        ap.error("a trial is never written under checkpoints/ (nb5.py is its only writer): give --out elsewhere, or "
                 "build the shipped file with: python tools/train/nb5.py latent_cartpole")
    model, metrics = train(args.steps, args.seed, args.device)
    failed = missed(metrics)
    if failed and not args.force:
        print(f"NOT written: {', '.join(failed)} missed the threshold (use --force to write anyway)")
        return 1
    args.out.parent.mkdir(parents=True, exist_ok=True)
    save_worldmodel(model, args.out, metrics=metrics)
    print(f"wrote {args.out} ({args.out.stat().st_size / 1e6:.2f} MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
