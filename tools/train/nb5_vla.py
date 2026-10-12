"""Train and measure the small vision-language-action model of Part 19, and write its checkpoint.

    python tools/train/nb5_vla.py --head flow|tokens [--fast] [--device D] [--seed S] [--out PATH] [--force]
    python tools/train/nb5_vla.py --baseline          # the state-only reference policy (no checkpoint)

Demonstrations of the four training tasks come from the scripted expert; their images are rendered by replaying
them (in parallel worker processes) and are kept in memory, and in scratch/ between runs. The model is evaluated
on fresh layouts on the four training tasks and the two held-out ones. The checkpoint is written only when the
mean success on the training tasks reaches THRESHOLD and the attention check passes, unless --force is given.
"""
import argparse
import multiprocessing
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

from r101.core import pick_device, seed_everything  # noqa: E402
from r101.envs.tabletop import CUBE_COLOURS, TASKS, ZONE_COLOURS, PickPlace, instruction  # noqa: E402
from r101.expert import collect_pick_demos  # noqa: E402
from r101.learn.vla import EVAL_SEED_BASE, TinyVLA, evaluate_vla, image_tensor, load_vla  # noqa: E402
from r101.learn.vla import render_episodes, save_vla, tokenize, vla_train  # noqa: E402

HELD_OUT = [("red", "purple"), ("blue", "yellow")]
TRAIN_TASKS = [task for task in TASKS if task not in HELD_OUT]
THRESHOLD = 0.6  # mean success on the training tasks
ATTENTION_THRESHOLD = 0.8  # share of scenes where "red" and "green" instructions differ in their top patch
LR = 1e-3  # 3e-4 was too slow to find the cubes within the budget (see the task report)
STEPS = {"flow": 24000, "tokens": 24000}
MODEL = dict(image_size=96, patch=8, d_model=192, n_layers=4, n_heads=4, horizon=8)


# ---- data ----

def _collect_and_render(job):
    """Worker: n demonstrations from their own seed, with images: render_episodes' dict plus states and seeds."""
    n, seed, image_size = job
    demos = collect_pick_demos(n, seed=seed, noise=0.3, tasks=TRAIN_TASKS)
    data = render_episodes(demos, range(n), image_size=image_size)
    assert np.abs(data["proprio"] - demos["state"][:, :4]).max() < 1e-5, "the replay drifted from the stored episode"
    data["state"], data["seed"] = demos["state"], demos["seed"]
    return data


def build_dataset(n_demos, seed, image_size=96, workers=16, cache_dir=None):
    """n_demos demonstrations of the training tasks with rendered images, as one dict; deterministic for a seed."""
    cache = cache_dir and os.path.join(cache_dir, f"nb5_vla_data_n{n_demos}_s{seed}_i{image_size}.npz")
    if cache and os.path.exists(cache):
        with np.load(cache) as f:
            return {key: f[key] for key in f.files}
    start = time.time()
    cycles = int(np.ceil(n_demos / len(TRAIN_TASKS)))  # every worker runs whole cycles through the training tasks
    workers = min(workers, cycles)
    per_worker = [len(TRAIN_TASKS) * (cycles // workers + (w < cycles % workers)) for w in range(workers)]
    jobs = [(n, 1000 * seed + w, image_size) for w, n in enumerate(per_worker)]
    with multiprocessing.get_context("spawn").Pool(workers) as pool:
        parts = pool.map(_collect_and_render, jobs)
    offset, data = 0, {key: [] for key in parts[0]}
    for part, n in zip(parts, per_worker):
        part["episode"] = part["episode"] + offset
        offset += n
        for key in data:
            data[key].append(part[key])
    data = {key: np.concatenate(value) for key, value in data.items()}
    print(f"data: {offset} demonstrations, {len(data['image'])} frames, collected and rendered in "
          f"{time.time() - start:.0f} s with {workers} processes; images hold {data['image'].nbytes / 2**20:.0f} MB")
    if cache:
        os.makedirs(cache_dir, exist_ok=True)
        np.savez(cache, **data)
    return data


# ---- measurements ----

def _evaluate_one_task(job):
    """Worker: one task's evaluation episodes, with the model rebuilt in this process."""
    config, state_dict, device, task, episodes, seed, record = job
    model = TinyVLA(**config)
    model.load_state_dict(state_dict)
    return evaluate_vla(model, episodes, [task], seed=seed, device=device, record=record)


def evaluate_parallel(model, episodes, tasks, seed, device, record=False):
    """evaluate_vla with one process per task (the episodes and seeds are the same as in a single call)."""
    state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    jobs = [(model.config, state, str(device), task, episodes, seed, record) for task in tasks]
    with multiprocessing.get_context("spawn").Pool(len(tasks)) as pool:
        parts = pool.map(_evaluate_one_task, jobs)
    result = {"per_task": {}, "episodes": []}
    for part in parts:
        result["per_task"].update(part["per_task"])
        result["episodes"] += part["episodes"]
        if record:
            result.setdefault("frames", []).extend(part["frames"])
    result["success"] = float(np.mean(list(result["per_task"].values())))
    return result


def attention_check(model, scenes=50, seed=0):
    """Share of fresh scenes where the top-attention patch differs between a "red" and a "green" instruction."""
    device = next(model.parameters()).device
    env = PickPlace(image_size=model.image_size)
    text = torch.from_numpy(np.stack([tokenize(instruction(("red", "yellow"))),
                                      tokenize(instruction(("green", "yellow")))])).to(device)
    different = 0
    for k in range(scenes):
        obs = env.reset(seed=EVAL_SEED_BASE + 1000 * seed + 500 + k, task=("red", "yellow"))
        image = image_tensor(obs["image"], device).expand(2, -1, -1, -1)
        proprio = torch.from_numpy(obs["state"][:4])[None].expand(2, -1).to(device)
        top = model.attention_to_patches(image, text, proprio).flatten(1).argmax(dim=1)
        different += int(top[0] != top[1])
    return different / scenes


def inference_time(model, device, repeats=20):
    """Seconds for one action chunk from one image on a device (median of repeats, after a warm-up)."""
    model = model.to(device)
    image = torch.rand(1, 3, model.image_size, model.image_size, device=device)
    text = torch.from_numpy(tokenize(instruction(TASKS[0])))[None].to(device)
    proprio = torch.zeros(1, 4, device=device)
    times = []
    for i in range(repeats + 2):
        start = time.perf_counter()
        model.act(image, text, proprio).cpu()
        times.append(time.perf_counter() - start)
    return float(np.median(times[2:]))


# ---- the state-only baseline ----

def state_features(state, task_index):
    """The 15 state numbers and a one-hot of the task's cube (3) and zone (2): (M, 20) float32."""
    cube, zone = np.eye(3, dtype=np.float32)[task_index[:, 0]], np.eye(2, dtype=np.float32)[task_index[:, 1]]
    return np.concatenate([state, cube, zone], axis=1).astype(np.float32)


def run_baseline(data, episodes, eval_seed, seed, device, steps):
    """A single-step MLP on the true state, trained by mean-squared error on the same demonstrations; its success."""
    seed_everything(seed)
    x = torch.from_numpy(state_features(data["state"], data["task"])).to(device)
    y = torch.from_numpy(data["action"]).to(device)
    mean, std = x.mean(0), x.std(0) + 1e-6
    net = nn.Sequential(nn.Linear(20, 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU(),
                        nn.Linear(256, 4)).to(device)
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
                features = torch.from_numpy(state_features(obs["state"][None], index)).to(device)
                with torch.no_grad():
                    action = net((features - mean) / std)[0].cpu().numpy()
                obs, _, done, info = env.step(action)
            wins += info["success"]
        per_task[task] = wins / episodes
    return per_task, loss.item()


def show(per_task):
    """One line of success rates per task, training tasks first."""
    return "  ".join(f"{cube}->{zone}{'*' if (cube, zone) in HELD_OUT else ''} {rate:.2f}"
                     for (cube, zone), rate in per_task.items())


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--head", choices=["flow", "tokens"])
    parser.add_argument("--baseline", action="store_true", help="train and evaluate the state-only reference instead")
    parser.add_argument("--fast", action="store_true", help="a smoke run: few demonstrations, steps and episodes")
    parser.add_argument("--device", default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default=None)
    parser.add_argument("--force", action="store_true", help="write the checkpoint even below the thresholds")
    parser.add_argument("--demos", type=int, default=600)
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--lr", type=float, default=LR)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--episodes", type=int, default=20, help="evaluation episodes per task")
    parser.add_argument("--eval-seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--evaluate", default=None, metavar="PATH",
                        help="skip training: measure this saved model (same head and seed) and write it to --out")
    parser.add_argument("--no-cache", action="store_true", help="do not keep the rendered dataset in scratch/")
    for name, value in MODEL.items():
        parser.add_argument(f"--{name.replace('_', '-')}", type=int, default=value)
    args = parser.parse_args()
    if not args.baseline and args.head is None:
        parser.error("give --head flow, --head tokens or --baseline")
    device = pick_device(args.device)
    demos = 16 if args.fast else args.demos
    episodes = 1 if args.fast else args.episodes

    data = build_dataset(demos, args.seed, args.image_size, args.workers,
                         None if args.no_cache or args.fast else os.path.join(ROOT, "scratch"))
    eval_seeds = EVAL_SEED_BASE + 1000 * args.eval_seed + np.arange(1000)
    assert not np.isin(eval_seeds, data["seed"]).any(), "an evaluation seed was used for a demonstration"
    trained_on = {(CUBE_COLOURS[c], ZONE_COLOURS[z]) for c, z in np.unique(data["task"], axis=0)}
    assert trained_on == set(TRAIN_TASKS), "the demonstrations must cover the training tasks and only those"
    print(f"{len(np.unique(data['episode']))} demonstrations, {len(data['image'])} frames, device {device}")

    if args.baseline:
        per_task, loss = run_baseline(data, episodes, args.eval_seed, args.seed, device, 300 if args.fast else 20000)
        print(f"state-only baseline (final loss {loss:.4f}): {show(per_task)}")
        print(f"  training tasks {np.mean([per_task[t] for t in TRAIN_TASKS]):.3f}   "
              f"held-out {np.mean([per_task[t] for t in HELD_OUT]):.3f}")
        return

    steps = 30 if args.fast else (args.steps or STEPS[args.head])
    model_kwargs = {name: getattr(args, name) for name in MODEL}
    if args.evaluate:  # a model this script trained earlier: measure it again without repeating the training
        model, old = load_vla(args.evaluate, device)
        assert model.head == args.head and old["seed"] == args.seed and old["demonstrations"] == args.demos
        steps, log = old["steps"], {"seconds": old["train_seconds"], "loss": [old["final_loss"]]}
        print(f"loaded {args.evaluate}: {steps} steps, trained in {log['seconds']:.0f} s")
    else:
        print(f"training head {args.head!r} for {steps} steps: {model_kwargs}")
        model, log = vla_train(data, args.head, steps, tasks=TRAIN_TASKS, device=device, seed=args.seed, lr=args.lr,
                               batch_size=args.batch_size, weight_decay=args.weight_decay,
                               progress=max(1, steps // 30), **model_kwargs)
    parameters = sum(p.numel() for p in model.parameters())
    print(f"trained in {log['seconds']:.0f} s; {parameters / 1e6:.2f} M parameters; "
          f"final loss {np.mean(log['loss'][-200:]):.4f}")

    result = evaluate_parallel(model, episodes, TASKS, args.eval_seed, device)
    train_success = float(np.mean([result["per_task"][t] for t in TRAIN_TASKS]))
    held_out_success = float(np.mean([result["per_task"][t] for t in HELD_OUT]))
    attention = attention_check(model, 5 if args.fast else 50, args.eval_seed)
    times = {"cpu": inference_time(model, torch.device("cpu"))}
    if device.type != "cpu":
        times[device.type] = inference_time(model, device)
    print(f"success ({episodes} episodes per task, * = held out): {show(result['per_task'])}")
    print(f"  training tasks {train_success:.3f}   held-out {held_out_success:.3f}")
    print(f"attention check: top patch differs between 'red' and 'green' in {attention:.0%} of scenes")
    print("inference per chunk: " + ", ".join(f"{name} {1000 * t:.1f} ms" for name, t in times.items()))

    metrics = {"success": train_success, "held_out_success": held_out_success, "attention_differs": attention,
               "per_task": {instruction(t): r for t, r in result["per_task"].items()},
               "episodes_per_task": episodes, "eval_seed": args.eval_seed, "seed": args.seed, "steps": steps,
               "demonstrations": int(len(np.unique(data["episode"]))), "train_seconds": log["seconds"],
               "parameters": parameters, "inference_seconds": times, "final_loss": float(np.mean(log["loss"][-200:]))}
    passed = train_success >= THRESHOLD and attention >= ATTENTION_THRESHOLD
    if args.fast:
        print("fast mode: no checkpoint written")
    elif passed or args.force:
        out = args.out or os.path.join(ROOT, "checkpoints", f"tinyvla_{args.head}.pt")
        os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
        save_vla(model, out, metrics)
        note = "" if passed else "  [FORCED: below threshold]"
        print(f"wrote {out} ({os.path.getsize(out) / 2**20:.1f} MB){note}")
    else:
        print(f"NOT written: success {train_success:.3f} (needs {THRESHOLD}) and attention {attention:.2f} "
              f"(needs {ATTENTION_THRESHOLD}); pass --force to save it anyway")
        sys.exit(1)


if __name__ == "__main__":
    main()
