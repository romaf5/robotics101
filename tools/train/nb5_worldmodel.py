"""Train the cart-pole latent world model of notebook 5 and write checkpoints/latent_cartpole.pt if it passes.

    python tools/train/nb5_worldmodel.py [--steps 3000] [--seed 0] [--device D] [--force] [--out PATH]

The same calls as the notebook: trajectories() for the data, latent_train() for the training, and the three checks
on 100 held-out sequences at 5 latent steps: (a) pixel error at most 0.8 × repeating the last frame, (b) at most
0.8 × the no-dynamics ablation (the decoded first latent held), (c) the pole angle read off the imagined frame at
most 0.5 × as far from the truth as the better of two static guesses, the start angle and "always hanging"
(sequences whose pole turned by more than 0.5 rad). (c) is the evidence of dynamics; (a) and (b) are sanity limits,
which a frozen blurred picture can meet. A model that misses any check is not written unless --force is given.
Deterministic for a seed and device type.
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
from r101.learn.worldmodel import (LatentModel, angle_tracking, latent_prediction_error, latent_train,  # noqa: E402
                                   save_worldmodel, trajectories)
from r101.optimal import discretize  # noqa: E402

THRESHOLDS = {"vs_repeat": 0.8, "vs_no_dynamics": 0.8, "angle_ratio": 0.5}


def main():
    """Parse the arguments, train, check the thresholds and write the checkpoint."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default=None)
    ap.add_argument("--force", action="store_true", help="write the checkpoint even if a check fails")
    ap.add_argument("--out", default=str(ROOT / "checkpoints" / "latent_cartpole.pt"))
    args = ap.parse_args()
    torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False
    step = discretize(cartpole_dynamics, 0.02)
    true_step = lambda x, u: step(x, u[..., 0])
    rng = np.random.default_rng(args.seed)
    train, test = trajectories(true_step, 400, 20, rng), trajectories(true_step, 100, 20, rng)
    torch.manual_seed(args.seed)
    model, device = LatentModel(), pick_device(args.device)
    print(f"training the latent model for {args.steps} steps on {device}", flush=True)
    wall, cpu = time.time(), time.process_time()
    latent_train(model, train, steps=args.steps, horizon=5, seed=args.seed, device=device)
    wall, cpu = time.time() - wall, time.process_time() - cpu
    model = model.cpu()
    err = latent_prediction_error(model, test, 10)
    angle_model, angle_start, angle_hanging, n = angle_tracking(model, test, steps=5)
    metrics = {"steps": args.steps, "seed": args.seed, "device": device.type, "wall_seconds": wall, "cpu_seconds": cpu,
               "pixel_mse": err, "angle_error_model": angle_model, "angle_error_start": angle_start,
               "angle_error_hanging": angle_hanging, "angle_sequences": n,
               "vs_repeat": err["model"][4] / err["repeat"][4], "vs_no_dynamics": err["model"][4] / err["no_dynamics"][4],
               "angle_ratio": angle_model / min(angle_start, angle_hanging)}
    print(f"wall {wall:.0f} s, cpu {cpu:.0f} s")
    print("pixel MSE at latent steps 1, 5, 10:")
    for k, v in err.items():
        print(f"  {k:12s} {v[0]:.5f} {v[4]:.5f} {v[9]:.5f}")
    print(f"angle error after 5 steps: imagined {angle_model:.3f} rad, start angle {angle_start:.3f} rad, "
          f"always hanging {angle_hanging:.3f} rad ({n} sequences)")
    failed = [k for k, limit in THRESHOLDS.items() if not metrics[k] <= limit] + ([] if n >= 20 else ["angle_sequences"])
    for k, limit in THRESHOLDS.items():
        print(f"  {k:15s} {metrics[k]:.3f} (must be <= {limit})")
    if failed and not args.force:
        print(f"NOT written: {', '.join(failed)} missed the threshold (use --force to write anyway)")
        sys.exit(1)
    pathlib.Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    save_worldmodel(model, args.out, metrics=metrics)
    print(f"wrote {args.out} ({pathlib.Path(args.out).stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
