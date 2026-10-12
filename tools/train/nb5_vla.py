"""Train and measure the small vision-language-action model of Part 19, and write its checkpoint.

    python tools/train/nb5_vla.py --head flow|tokens [--labels expert|executed] [--shift N] [--fast] [--device D]
                                  [--seed S] [--out PATH] [--force] [--no-deterministic]
    python tools/train/nb5_vla.py --baseline [target-state|full-state]   # state-based reference policies, no checkpoint

Demonstrations of the four training tasks come from the scripted expert, with noise on its moves through free space
so that they cover more states. Their images are rendered by replaying them (in worker processes) and are kept in
memory, and in scratch/ between runs. The same replay records the expert's clean action for every step: by default
the model learns those (--labels expert), not the noisy actions that were executed (--labels executed). The model is
evaluated on fresh layouts on the four training tasks and the two held-out ones; how much of its attention falls on
the named cube is measured and reported. The checkpoint is written only when the mean success on the training tasks
reaches THRESHOLD, unless --force is given.

The baselines are small MLPs trained on the same demonstrations and labels, on simulator state instead of images.
What each one sees is in BASELINES and is printed with its results: the target-state baseline is handed the
instruction already grounded by the simulator, the full-state baseline has to ground it as the image model does.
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
from r101.envs.tabletop import (CUBE_COLOURS, PROPRIO, TASKS, ZONE_COLOURS, PickPlace, cube_pose,  # noqa: E402
                                instruction, zone_position)
from r101.expert import collect_pick_demos  # noqa: E402
from r101.learn.vla import EVAL_SEED_BASE, TinyVLA, attention_on_cubes, evaluate_vla, load_vla  # noqa: E402
from r101.learn.vla import render_episodes, save_vla, tokenize, vla_train  # noqa: E402

HELD_OUT = [("red", "purple"), ("blue", "yellow")]
TRAIN_TASKS = [task for task in TASKS if task not in HELD_OUT]
THRESHOLD = 0.6  # mean success on the training tasks: the only condition for writing the checkpoint
LR = 1e-3  # 3e-4 was too slow to find the cubes within the budget (see the task report)
STEPS = {"flow": 24000, "tokens": 24000}
MODEL = dict(image_size=96, patch=8, d_model=192, n_layers=4, n_heads=4, horizon=8)
NOISE = 0.3  # the expert's noise level for the demonstrations
DATA_VERSION = 2  # part of the cache's name; bump it whenever the data pipeline changes (2: clean labels, layouts)
BASELINES = {
    "target-state": "sees PickPlace's state, which is relative to the task: the hand position and gripper opening, "
                    "the instructed cube's position, the instructed zone's centre and the other two cubes' positions, "
                    "plus one-hots of the instructed colours. The simulator has already worked out which cube and "
                    "which zone the instruction means, so this policy never has to ground a colour word.",
    "full-state": "sees the hand position and gripper opening, all three cubes' positions in a fixed colour order "
                  "(red, green, blue), both zones' centres in a fixed colour order (yellow, purple) and one-hots of "
                  "the instructed cube and zone colours. Like the image model it must work out which cube and zone "
                  "the words mean, but it is given their exact positions instead of having to find them in pixels.",
}


# ---- data ----

def shard_sizes(n_demos):
    """Demonstrations per shard: whole cycles through the training tasks, split by the number of demonstrations only.

    Each shard is collected from its own seed, so the data do not depend on how many processes run: 16 shards, or
    one per 100 demonstrations when that is more (the splits of the earlier 600- and 2,400-demonstration builds).
    """
    cycles = int(np.ceil(n_demos / len(TRAIN_TASKS)))
    shards = min(cycles, max(16, cycles // 25))
    return [len(TRAIN_TASKS) * (cycles // shards + (s < cycles % shards)) for s in range(shards)]


def cache_name(n_demos, seed, image_size, noise, tasks):
    """File name of a rendered dataset: everything its contents depend on, and the pipeline's version."""
    pairs = "-".join(cube[0] + zone[0] for cube, zone in tasks)  # red -> yellow is "ry"
    return (f"nb5_vla_data_v{DATA_VERSION}_n{n_demos}_s{seed}_i{image_size}_noise{noise:g}_{pairs}"
            f"_labels-executed+expert.npz")  # the file holds both kinds of labels


def assemble(demos, rendered):
    """render_episodes' dict for all of demos' episodes, with the stored states, and the seeds and layouts."""
    assert len(rendered["proprio"]) == len(demos["state"]), "render every episode, in order"
    return {**rendered, "state": demos["state"], "seed": demos["seed"], "layout": demos["layout"]}


def _collect_and_render(job):
    """Worker: one shard's demonstrations with images and clean labels (assemble's dict)."""
    n, seed, image_size, noise = job
    demos = collect_pick_demos(n, seed=seed, noise=noise, tasks=TRAIN_TASKS)
    rendered = render_episodes(demos, range(n), image_size=image_size, noise=noise)
    assert np.abs(rendered["proprio"] - demos["state"][:, PROPRIO]).max() < 1e-5, "the replay drifted"
    return assemble(demos, rendered)


def build_dataset(n_demos, seed, image_size=96, workers=16, cache_dir=None, noise=NOISE):
    """n_demos demonstrations of the training tasks with rendered images, as one dict; deterministic for a seed."""
    cache = cache_dir and os.path.join(cache_dir, cache_name(n_demos, seed, image_size, noise, TRAIN_TASKS))
    if cache and os.path.exists(cache):
        print(f"data: {cache}")
        with np.load(cache) as f:
            return {key: f[key] for key in f.files}
    start = time.time()
    sizes = shard_sizes(n_demos)
    jobs = [(n, 1000 * seed + s, image_size, noise) for s, n in enumerate(sizes)]
    workers = min(workers, len(jobs))
    with multiprocessing.get_context("spawn").Pool(workers) as pool:
        parts = pool.map(_collect_and_render, jobs)
    offset, data = 0, {key: [] for key in parts[0]}
    for part, n in zip(parts, sizes):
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


def describe_labels(data):
    """One line on how the clean labels differ from the executed actions."""
    differ = np.abs(data["expert"] - data["action"]).max(axis=1) > 0
    calm = ~data["perturbed"]
    return (f"labels: the collector added noise on {data['perturbed'].mean():.1%} of steps; clean and executed "
            f"actions differ on {differ.mean():.1%}; largest difference where no noise was added "
            f"{np.abs(data['expert'][calm] - data['action'][calm]).max():.1e}")


# ---- measurements ----

def set_determinism(on):
    """Ask PyTorch for deterministic algorithms; cuBLAS needs CUBLAS_WORKSPACE_CONFIG before its first use."""
    if on:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(on)
    torch.backends.cudnn.benchmark = False


def _evaluate_one_task(job):
    """Worker: one task's evaluation episodes, with the model rebuilt in this process."""
    config, state_dict, device, task, episodes, seed, record, deterministic = job
    set_determinism(deterministic)
    model = TinyVLA(**config)
    model.load_state_dict(state_dict)
    return evaluate_vla(model, episodes, [task], seed=seed, device=device, record=record)


def evaluate_parallel(model, episodes, tasks, seed, device, record=False, deterministic=True):
    """evaluate_vla with one process per task (the episodes and seeds are the same as in a single call)."""
    state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    jobs = [(model.config, state, str(device), task, episodes, seed, record, deterministic) for task in tasks]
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


def inference_time(model, device, repeats=20, threads=1):
    """Seconds for one action chunk from one image (median of repeats, after a warm-up), with `threads` CPU threads.

    Returns {"seconds", "threads", "load"}: the thread count is set for the measurement and restored afterwards,
    and "load" is the machine's load average (1, 5, 15 minutes) when it ran, since a busy machine is slower.
    """
    before = torch.get_num_threads()
    torch.set_num_threads(threads)
    try:
        model = model.to(device)
        image = torch.rand(1, 3, model.image_size, model.image_size, device=device)
        text = torch.from_numpy(tokenize(instruction(TASKS[0]), model.config["max_text"]))[None].to(device)
        proprio = torch.zeros(1, 4, device=device)
        times = []
        for i in range(repeats + 2):
            start = time.perf_counter()
            model.act(image, text, proprio).cpu()
            times.append(time.perf_counter() - start)
    finally:
        torch.set_num_threads(before)
    return {"seconds": float(np.median(times[2:])), "threads": threads, "load": list(os.getloadavg())}


def may_write(success, force):
    """(write the checkpoint?, note): the success bar alone decides; --force writes anyway, with a note."""
    if success >= THRESHOLD:
        return True, ""
    return force, "  [FORCED: below threshold]" if force else ""


# ---- the two state-based baselines ----

def target_state_features(state, task_index):
    """Target-state input (M, 20): PickPlace's 15 task-relative state numbers and one-hots of cube (3) and zone (2).

    State numbers 4:7 are the instructed cube's position and 7:9 the instructed zone's centre, picked out by the
    simulator from the task: the grounding of "red" and "purple" is done before the policy sees anything.
    """
    cube, zone = np.eye(3, dtype=np.float32)[task_index[:, 0]], np.eye(2, dtype=np.float32)[task_index[:, 1]]
    return np.concatenate([state, cube, zone], axis=1).astype(np.float32)


def full_state(env):
    """(17,) float32 read from the simulator: hand position and gripper opening, the red, green and blue cubes'
    positions, and the yellow and purple zones' centres (x, y). The same numbers whatever the task."""
    cubes = [cube_pose(env.model, env.data, colour)[:3, 3] for colour in CUBE_COLOURS]
    zones = [zone_position(env.model, colour)[:2] for colour in ZONE_COLOURS]
    return np.concatenate([env.hand_position(), [env.gripper_opening()], *cubes, *zones]).astype(np.float32)


def full_state_from_demos(state, task_index, layout):
    """full_state's numbers (M, 17) for stored steps, from their states (M, 15), tasks (M, 2) and layouts (M, 5, 3).

    PickPlace's state holds the named cube at 4:7 and the other two cubes, in colour order, at 9:15; the zones do not
    move, so their centres are the layout's.
    """
    cubes = np.empty((len(state), len(CUBE_COLOURS), 3), dtype=np.float32)
    for c in range(len(CUBE_COLOURS)):
        rows = np.flatnonzero(task_index[:, 0] == c)
        others = np.array([o for o in range(len(CUBE_COLOURS)) if o != c])
        cubes[rows, c] = state[rows, 4:7]
        cubes[rows[:, None], others[None]] = state[rows, 9:15].reshape(-1, 2, 3)
    zones = np.asarray(layout)[:, len(CUBE_COLOURS):, :2]
    return np.concatenate([state[:, :4], cubes.reshape(len(state), -1), zones.reshape(len(state), -1)],
                          axis=1).astype(np.float32)


def full_state_features(full, task_index):
    """Full-state input (M, 22): full_state's 17 numbers and one-hots of the instructed cube (3) and zone (2)."""
    cube, zone = np.eye(3, dtype=np.float32)[task_index[:, 0]], np.eye(2, dtype=np.float32)[task_index[:, 1]]
    return np.concatenate([full, cube, zone], axis=1).astype(np.float32)


def baseline_data(data, kind, labels):
    """Inputs and targets (x, y) of a baseline on a dataset; the targets are the labels the image model learns."""
    if kind == "target-state":
        x = target_state_features(data["state"], data["task"])
    elif kind == "full-state":
        x = full_state_features(full_state_from_demos(data["state"], data["task"], data["layout"][data["episode"]]),
                                data["task"])
    else:
        raise ValueError(f"unknown baseline {kind!r}; choose one of {list(BASELINES)}")
    if labels not in ("expert", "executed"):
        raise ValueError(f"unknown labels {labels!r}; choose 'expert' or 'executed'")
    return x, data["expert" if labels == "expert" else "action"]


def run_baseline(data, kind, labels, episodes, eval_seed, seed, device, steps):
    """A single-step MLP on state features, trained by mean-squared error on the demonstrations: (per-task success,
    final loss). See BASELINES for what each kind sees."""
    seed_everything(seed)
    x, y = (torch.from_numpy(a).to(device) for a in baseline_data(data, kind, labels))
    mean, std = x.mean(0), x.std(0) + 1e-6
    net = nn.Sequential(nn.Linear(x.shape[1], 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, 256),
                        nn.ReLU(), nn.Linear(256, 4)).to(device)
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
                features = (target_state_features(obs["state"][None], index) if kind == "target-state"
                            else full_state_features(full_state(env)[None], index))
                with torch.no_grad():
                    action = net((torch.from_numpy(features).to(device) - mean) / std)[0].cpu().numpy()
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
    parser.add_argument("--baseline", nargs="?", const="both", choices=[*BASELINES, "both"],
                        help="train and evaluate the state-based reference policies instead (default: both)")
    parser.add_argument("--labels", choices=["expert", "executed"], default="expert",
                        help="learn the expert's clean actions (default) or the noisy actions that were executed")
    parser.add_argument("--shift", type=int, default=4, help="largest random image shift in pixels (0: none)")
    parser.add_argument("--deterministic", action=argparse.BooleanOptionalAction, default=True,
                        help="ask PyTorch for deterministic algorithms (default on)")
    parser.add_argument("--fast", action="store_true", help="a smoke run: few demonstrations, steps and episodes")
    parser.add_argument("--device", default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default=None)
    parser.add_argument("--force", action="store_true", help="write the checkpoint even below the success bar")
    parser.add_argument("--demos", type=int, default=600)
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--lr", type=float, default=LR)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--episodes", type=int, default=20, help="evaluation episodes per task")
    parser.add_argument("--eval-seed", type=int, default=0, help="0: the final evaluation; 1: development")
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--evaluate", default=None, metavar="PATH",
                        help="skip training: measure this saved model (same head and seed) and write it to --out")
    parser.add_argument("--no-cache", action="store_true", help="do not keep the rendered dataset in scratch/")
    for name, value in MODEL.items():
        parser.add_argument(f"--{name.replace('_', '-')}", type=int, default=value)
    args = parser.parse_args()
    if not args.baseline and args.head is None:
        parser.error("give --head flow, --head tokens or --baseline")
    set_determinism(args.deterministic)  # before anything touches CUDA
    device = pick_device(args.device)
    demos = 16 if args.fast else args.demos
    episodes = 1 if args.fast else args.episodes

    data = build_dataset(demos, args.seed, args.image_size, args.workers,
                         None if args.no_cache or args.fast else os.path.join(ROOT, "scratch"))
    eval_seeds = EVAL_SEED_BASE + 1000 * args.eval_seed + np.arange(1000)
    assert not np.isin(eval_seeds, data["seed"]).any(), "an evaluation seed was used for a demonstration"
    trained_on = {(CUBE_COLOURS[c], ZONE_COLOURS[z]) for c, z in np.unique(data["task"], axis=0)}
    assert trained_on == set(TRAIN_TASKS), "the demonstrations must cover the training tasks and only those"
    print(f"{len(np.unique(data['episode']))} demonstrations, {len(data['image'])} frames, device {device}, "
          f"deterministic algorithms {'on' if args.deterministic else 'off'}")
    print(describe_labels(data))
    learnt = "the expert's clean actions" if args.labels == "expert" else "the executed, noisy actions"
    print(f"training labels: {args.labels} ({learnt})")

    if args.baseline:
        for kind in BASELINES if args.baseline == "both" else [args.baseline]:
            per_task, loss = run_baseline(data, kind, args.labels, episodes, args.eval_seed, args.seed, device,
                                          300 if args.fast else 20000)
            print(f"{kind} baseline: {BASELINES[kind]}")
            print(f"  final loss {loss:.4f}; success ({episodes} episodes per task, eval seed {args.eval_seed}, "
                  f"* = held out): {show(per_task)}")
            print(f"  training tasks {np.mean([per_task[t] for t in TRAIN_TASKS]):.3f}   "
                  f"held-out {np.mean([per_task[t] for t in HELD_OUT]):.3f}", flush=True)
        return

    steps = 30 if args.fast else (args.steps or STEPS[args.head])
    model_kwargs = {name: getattr(args, name) for name in MODEL}
    if args.evaluate:  # a model this script trained earlier: measure it again without repeating the training
        model, old = load_vla(args.evaluate, device)
        assert model.head == args.head and old["seed"] == args.seed and old["demonstrations"] == args.demos
        assert old.get("labels", "executed") == args.labels and old.get("shift", 4) == args.shift
        steps, log = old["steps"], {"seconds": old["train_seconds"], "loss": [old["final_loss"]]}
        print(f"loaded {args.evaluate}: {steps} steps, trained in {log['seconds']:.0f} s")
    else:
        print(f"training head {args.head!r} for {steps} steps, image shifts up to {args.shift} px: {model_kwargs}")
        model, log = vla_train(data, args.head, steps, tasks=TRAIN_TASKS, device=device, seed=args.seed, lr=args.lr,
                               batch_size=args.batch_size, weight_decay=args.weight_decay, labels=args.labels,
                               shift=args.shift, progress=max(1, steps // 30), **model_kwargs)
    parameters = sum(p.numel() for p in model.parameters())
    print(f"trained in {log['seconds']:.0f} s; {parameters / 1e6:.2f} M parameters; "
          f"final loss {np.mean(log['loss'][-200:]):.4f}")

    result = evaluate_parallel(model, episodes, TASKS, args.eval_seed, device, deterministic=args.deterministic)
    train_success = float(np.mean([result["per_task"][t] for t in TRAIN_TASKS]))
    held_out_success = float(np.mean([result["per_task"][t] for t in HELD_OUT]))
    attention = attention_on_cubes(model, TRAIN_TASKS, 5 if args.fast else 50, args.eval_seed)
    times = {"cpu": inference_time(model, torch.device("cpu"))}
    if device.type != "cpu":
        times[device.type] = inference_time(model, device)
    print(f"success ({episodes} episodes per task, eval seed {args.eval_seed}, * = held out): "
          f"{show(result['per_task'])}")
    print(f"  training tasks {train_success:.3f}   held-out {held_out_success:.3f}")
    print(f"attention of the read-out (last layer) over {attention['scenes']} scenes: share on the named cube's "
          f"patches {attention['named']:.3f}, on each other cube's {attention['other']:.3f}, an even spread would "
          f"give {attention['uniform']:.3f}")
    for task, row in zip(attention["tasks"], attention["share"]):
        print(f"  {instruction(task)}: " + "  ".join(f"{c} {s:.3f}" for c, s in zip(CUBE_COLOURS, row)))
    print("inference per chunk: " + ", ".join(
        f"{name} {1000 * t['seconds']:.1f} ms ({t['threads']} CPU thread{'s' * (t['threads'] > 1)}, "
        f"load {t['load'][0]:.0f})" for name, t in times.items()))

    metrics = {"success": train_success, "held_out_success": held_out_success,
               "per_task": {instruction(t): r for t, r in result["per_task"].items()},
               "attention": {"named": attention["named"], "other": attention["other"],
                             "uniform": attention["uniform"], "scenes": attention["scenes"],
                             "share": {instruction(t): row.tolist() for t, row in
                                       zip(attention["tasks"], attention["share"])}},
               "episodes_per_task": episodes, "eval_seed": args.eval_seed, "seed": args.seed, "steps": steps,
               "labels": args.labels, "shift": args.shift, "deterministic": args.deterministic,
               "demonstrations": int(len(np.unique(data["episode"]))), "train_seconds": log["seconds"],
               "parameters": parameters, "inference": times, "final_loss": float(np.mean(log["loss"][-200:]))}
    write, note = may_write(train_success, args.force)
    if args.fast:
        print("fast mode: no checkpoint written")
    elif write:
        out = args.out or os.path.join(ROOT, "checkpoints", f"tinyvla_{args.head}.pt")
        os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
        save_vla(model, out, metrics)
        print(f"wrote {out} ({os.path.getsize(out) / 2**20:.1f} MB){note}")
    else:
        print(f"NOT written: success {train_success:.3f} (needs {THRESHOLD}); pass --force to save it anyway")
        sys.exit(1)


if __name__ == "__main__":
    main()
