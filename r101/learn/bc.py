"""Behaviour cloning and DAgger: learn a policy from an expert's demonstrations by supervised regression.

Behaviour cloning fits a network to (observation, expert action) pairs and then acts with it in closed loop. Its
weakness is compounding error: small mistakes carry the learner into states the demonstrations never visited,
where it has no data. DAgger fixes the data, not the model: it runs the learner, asks the expert what it would have
done in every state the learner visited, adds those labels to the dataset and retrains.

What this looks like on pick-and-place (measured on four seeds; the numbers are in tests/test_bc.py): cloned from 20
demonstrations, the hand often ends parked on the table away from the cube (about a third of episodes, with cloning
trained for as many steps as DAgger). DAgger from those 20 parks it far less often (about a tenth) and makes the hand
pass over the cube in most episodes, but neither grasps (success 0 to 0.02). Cloned from 200 demonstrations (the
tests' size; notebook 4's shipped policy is cloned from 300 and fails the same way), most failures stall: the hand
still over the cube, its open fingers around it. evaluate_pick's expert and expert_dims arguments tell the grip from
the motion: letting the expert decide the grip does not raise success, letting it move the hand does (to 98-100%).

Conventions: data arrive as NumPy arrays; Normalizer works on NumPy; the network runs in float32 on any device
(cuda, mps, cpu); a policy_fn takes and returns NumPy arrays (one observation or a batch) and clips actions to
[-1, 1]. Pick-and-place policies see pick_features(obs): the 15-number state followed by a one-hot of the task.
Evaluation layouts come from seeds at or above 2**31 (eval_seeds); collect_pick_demos and dagger draw theirs below.
"""
import pathlib
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from r101.core import pick_device, seed_everything
from r101.envs.reach2d import rollout
from r101.envs.tabletop import CUBE_COLOURS, TASKS, ZONE_COLOURS, PickPlace

# The notebook pastes the source of every name in __all__ into its cells; module-level constants are not pasted, so
# no shown function uses one (thresholds are literals with a comment). Besides this module's own __all__ and the
# notebook's setup (np, torch, nn, F, time, pathlib, pick_device, seed_everything), the shown code uses only these
# names, which the notebook imports before these cells:
#   from r101.envs.reach2d import rollout
#   from r101.envs.tabletop import PickPlace, TASKS, CUBE_COLOURS, ZONE_COLOURS

__all__ = ["Normalizer", "MLPPolicy", "make_policy_fn", "bc_train", "evaluate_reach", "pick_features", "pick_dataset",
           "eval_seeds", "pick_stages", "pick_episode", "evaluate_pick", "dagger_episode", "dagger_log", "dagger",
           "save_bc", "load_bc"]


class Normalizer:
    """Per-column standardisation of NumPy arrays, (x - mean) / std; columns that barely vary are only shifted."""

    def __init__(self, mean=0.0, std=1.0):
        self.mean = np.asarray(mean, dtype=np.float32)
        self.std = np.asarray(std, dtype=np.float32)

    def fit(self, x, min_std=1e-4):
        """Take mean and std from the rows of x (a std below min_std becomes 1); returns self."""
        x = np.asarray(x, dtype=np.float64)
        std = x.std(axis=0)
        self.mean = x.mean(axis=0).astype(np.float32)
        self.std = np.where(std < min_std, 1.0, std).astype(np.float32)
        return self

    def __call__(self, x):
        """Normalised x, float32."""
        return (np.asarray(x, dtype=np.float32) - self.mean) / self.std

    def inverse(self, z):
        """Undo the normalisation: z * std + mean, float32."""
        return np.asarray(z, dtype=np.float32) * self.std + self.mean

    def state_dict(self):
        """The statistics as CPU tensors, for a checkpoint."""
        return {"mean": torch.tensor(self.mean), "std": torch.tensor(self.std)}

    def load_state_dict(self, state):
        """Take the statistics from state_dict() output; returns self."""
        self.mean = np.asarray(state["mean"], dtype=np.float32)
        self.std = np.asarray(state["std"], dtype=np.float32)
        return self


class MLPPolicy(nn.Module):
    """A multilayer perceptron from a normalised observation to a normalised action: Linear and ReLU layers."""

    def __init__(self, obs_dim, act_dim, hidden=(256, 256)):
        super().__init__()
        self.obs_dim, self.act_dim, self.hidden = obs_dim, act_dim, tuple(hidden)
        layers, width = [], obs_dim
        for h in self.hidden:
            layers += [nn.Linear(width, h), nn.ReLU()]
            width = h
        self.net = nn.Sequential(*layers, nn.Linear(width, act_dim))

    def forward(self, obs):
        return self.net(obs)


def make_policy_fn(model, normalizers, device="cpu"):
    """policy_fn(obs) -> action on NumPy arrays, one observation or a batch; it carries .model and .normalizers."""
    model.eval()

    def policy_fn(obs):
        obs = np.asarray(obs, dtype=np.float32)
        # 1. Normalise and move to the network's device
        x = torch.as_tensor(normalizers["obs"](np.atleast_2d(obs)), device=device)
        # 2. Predict and undo the action normalisation
        with torch.no_grad():
            action = normalizers["act"].inverse(model(x).cpu().numpy())
        # 3. A diverging network must not crash the robot: non-finite becomes 0, the rest is clipped
        action = np.clip(np.nan_to_num(action, nan=0.0, posinf=0.0, neginf=0.0), -1.0, 1.0)
        return action[0] if obs.ndim == 1 else action

    policy_fn.model, policy_fn.normalizers = model, normalizers
    return policy_fn


def bc_train(obs, act, epochs, batch_size=256, lr=1e-3, hidden=(256, 256), device=None, seed=0, loss="mse"):
    """Behaviour cloning: regress the expert's actions on its observations; (policy_fn, model, normalizers, log)."""
    losses = {"mse": F.mse_loss, "l1": F.l1_loss, "huber": F.huber_loss}
    if loss not in losses:
        raise ValueError(f"loss must be one of {sorted(losses)}, not {loss!r}")
    device = pick_device(device)
    seed_everything(seed)
    # 1. Normalise observations and actions with the data's own statistics; float32 tensors on the device
    normalizers = {"obs": Normalizer().fit(obs), "act": Normalizer().fit(act)}
    X = torch.as_tensor(normalizers["obs"](obs), device=device)
    Y = torch.as_tensor(normalizers["act"](act), device=device)
    # 2. The network (initialised on the CPU, so the same on every device) and its optimiser
    model = MLPPolicy(X.shape[1], Y.shape[1], hidden).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    shuffle = torch.Generator().manual_seed(seed)  # a CPU generator: the same minibatches on every device
    log, start = {"loss": []}, time.perf_counter()
    for _ in range(epochs):
        # 3. One pass over the data in shuffled minibatches
        order, total = torch.randperm(len(X), generator=shuffle).to(device), 0.0
        for i in range(0, len(X), batch_size):
            batch = order[i:i + batch_size]
            loss_value = losses[loss](model(X[batch]), Y[batch])
            optimizer.zero_grad()
            loss_value.backward()
            optimizer.step()
            total = total + loss_value.detach() * len(batch)
        log["loss"].append(float(total) / len(X))
    log["seconds"] = time.perf_counter() - start
    return make_policy_fn(model, normalizers, device), model, normalizers, log


def evaluate_reach(policy_fn, episodes, seed=0):
    """Success, collision and timeout rates, sides and paths of policy_fn on the 2-D reaching task (see rollout)."""
    return rollout(policy_fn, episodes, seed=seed)


def pick_features(obs):
    """What a state-based pick-and-place policy sees (21,): the 15-number state, then the task as a one-hot of 6."""
    one_hot = np.zeros(len(TASKS), dtype=np.float32)
    one_hot[TASKS.index(tuple(obs["task"]))] = 1.0
    return np.concatenate([obs["state"], one_hot]).astype(np.float32)


def pick_dataset(demos, episodes=None):
    """Training arrays (obs (M, 21), act (M, 4)) from collect_pick_demos output; only its first `episodes` if given."""
    # 1. Which rows to keep, and each row's task as an index into TASKS
    keep = np.ones(len(demos["episode"]), dtype=bool) if episodes is None else demos["episode"] < episodes
    task_of_episode = np.array([TASKS.index((CUBE_COLOURS[c], ZONE_COLOURS[z])) for c, z in demos["task"]])
    task = task_of_episode[demos["episode"][keep]]
    # 2. The state followed by the task's one-hot, exactly as pick_features builds it
    obs = np.concatenate([demos["state"][keep], np.eye(len(TASKS), dtype=np.float32)[task]], axis=1)
    return obs.astype(np.float32), demos["action"][keep].astype(np.float32)


def eval_seeds(episodes, seed=0):
    """Layout seeds for evaluation, at or above 2**31: collect_pick_demos and dagger draw theirs below it."""
    return 2**31 + np.random.default_rng(seed).integers(2**31 - 1, size=episodes)


def pick_stages(env, task):
    """Which stages hold at this step, from the simulator's true state: {"above", "reached", "lifted", "success"}."""
    hand, cube = env.hand_position(), env.cube_position(task[0])
    above = np.linalg.norm(hand[:2] - cube[:2]) < 0.02  # the hand point within 2 cm of the cube's centre horizontally
    # reached: also within 2 cm of it vertically, the expert's own test that the cube is between the fingers;
    # lifted: the cube's centre at least 4 cm high, 2 cm above where it rests (half the 4 cm cube)
    return {"above": bool(above), "reached": bool(above and abs(hand[2] - cube[2]) < 0.02),
            "lifted": bool(cube[2] >= 0.04), "success": env.is_success()}


def pick_episode(env, policy_fn, seed, task, record=False, expert=None, expert_dims=()):
    """One evaluation episode: the stages it reached, where the hand ended, its states and optionally its frames."""
    obs, done, dims = env.reset(seed=seed, task=task), False, list(expert_dims)
    if hasattr(policy_fn, "reset"):  # a stateful policy (a chunk executor) starts afresh
        policy_fn.reset()
    states, frames, raw = [obs["state"]], [env.render("front", 320, 240)] if record else [], pick_stages(env, env.task)
    while not done:  # until success, a cube leaves the table, or the step limit
        action = policy_fn(pick_features(obs))
        if expert is not None:  # the hybrid: the expert's action components in expert_dims replace the policy's
            action = np.array(action, dtype=float)
            action[dims] = np.asarray(expert(env), dtype=float)[dims]
        obs, _, done, info = env.step(action)
        states.append(obs["state"])
        frames += [env.render("front", 320, 240)] if record else []
        raw = {stage: raw[stage] or now for stage, now in pick_stages(env, env.task).items()}  # held at any step
    raw["success"] = info["success"]
    # A stage counts when a later one did (success implies lifted, reached, above); "raw" keeps the measured flags
    stages = dict(raw)
    for earlier, later in (("lifted", "success"), ("reached", "lifted"), ("above", "reached")):
        stages[earlier] = stages[earlier] or stages[later]
    hand, cube = env.hand_position(), env.cube_position(env.task[0])
    distance = float(np.linalg.norm(hand[:2] - cube[:2]))  # at the last step, horizontally, hand point to cube centre
    # parked: the hand point at the workspace floor (z = 1.2 cm; so below 1.5 cm) and more than 2 cm from the cube
    return {"task": env.task, "seed": seed, **stages, "raw": raw, "fill_ins": sum(stages[s] != raw[s] for s in raw),
            "reason": info["reason"], "steps": env.steps, "states": np.array(states), "frames": np.array(frames),
            "final_distance": distance, "ended_above": distance < 0.02,
            "parked": bool(hand[2] < 0.015 and distance > 0.02)}


def evaluate_pick(policy_fn, episodes, seed=0, tasks=None, record=False, expert=None, expert_dims=()):
    """Run policy_fn(pick_features(obs)) -> action on fresh layouts, cycling through tasks: rates, episode records."""
    # tasks=None means all of TASKS. With expert(env) -> action given, the action components listed in expert_dims
    # come from the expert at every step, the rest from the policy: (3,) lets the expert grip, (0, 1, 2) move the hand
    env, tasks = PickPlace(), [tuple(task) for task in (TASKS if tasks is None else tasks)]
    runs = [pick_episode(env, policy_fn, int(s), tasks[e % len(tasks)], record, expert, expert_dims)
            for e, s in enumerate(eval_seeds(episodes, seed))]
    frames = [run.pop("frames") for run in runs]
    rate = lambda key, task=None: float(np.mean([r[key] for r in runs if task in (None, r["task"])]))
    stages = ("above", "reached", "lifted", "success")
    out = {key: rate(key) if runs else float("nan") for key in (*stages, "ended_above", "parked")}
    out["median_final_distance"] = float(np.median([r["final_distance"] for r in runs])) if runs else float("nan")
    out["fill_ins"] = sum(r["fill_ins"] for r in runs)
    played = [task for task in tasks if any(r["task"] == task for r in runs)]
    out["per_task"] = {task: rate("success", task) for task in played}
    out["stages_per_task"] = {task: {stage: rate(stage, task) for stage in stages} for task in played}
    out["episodes"] = runs
    if record:  # per episode the "front" camera at 320 x 240 for every step (uint8; use a few episodes)
        out["frames"] = frames
    return out


def dagger_episode(env, expert, policy_fn, beta, rng, seed, task):
    """One DAgger rollout, the expert acting with probability beta: (features (T, 21), labels (T, 4), success)."""
    obs, done, features, labels = env.reset(seed=seed, task=task), False, [], []
    while not done:
        # 1. Label the state with the expert's action, whoever acts
        features.append(pick_features(obs))
        labels.append(np.asarray(expert(env), dtype=np.float32))
        # 2. Execute the expert's action with probability beta, the learner's otherwise
        action = labels[-1] if rng.random() < beta else policy_fn(features[-1])
        obs, _, done, info = env.step(action)
    return np.array(features), np.array(labels), info["success"]


def dagger_log(log, rates, **entries):
    """Append one round to dagger's log: the evaluation's rates (nan when it was skipped), then the other entries."""
    for key in ("above", "reached", "lifted", "success", "ended_above", "parked", "median_final_distance"):
        log.setdefault(key, []).append(rates.get(key, np.nan))
    for key, value in entries.items():
        log.setdefault(key, []).append(value)
    return log


def dagger(env_fn, expert, obs, act, rounds, episodes_per_round, epochs, beta=0.5, seed=0, eval_episodes=50,
           **bc_kwargs):
    """DAgger: roll out learner and expert mixed, label every visited state with the expert, aggregate, retrain."""
    rng, log = np.random.default_rng([seed, 1]), {}  # rollout layouts and coin flips, a stream of their own
    for r in range(rounds + 1):  # round 0 is plain behaviour cloning on (obs, act)
        # The expert acts with probability beta_r: beta in round 1, falling linearly to 0 in the last (beta if rounds=1)
        beta_r = 0.0 if r == 0 else beta * (rounds - r) / (rounds - 1) if rounds > 1 else beta
        won = np.nan
        if r > 0:
            # 1. Roll out in a fresh env_fn(), layouts from seeds below 2**31, tasks cycling; label with expert(env).
            #    With expert=relabel the labels (and the expert's executed actions) come from the clean expert, while
            #    collect_pick_demos stored the noisy expert's actions with per-episode heights, offsets and speeds:
            #    the aggregate mixes two labelling conventions. The expert assumes the target cube stands on the
            #    table, so labels where the learner has stacked it on another cube are wrong; they are kept.
            env = env_fn()
            runs = [dagger_episode(env, expert, policy_fn, beta_r, rng, int(rng.integers(2**31 - 1)),
                                   TASKS[e % len(TASKS)]) for e in range(episodes_per_round)]
            # 2. Aggregate with everything so far
            obs = np.concatenate([obs, *[f for f, _, _ in runs]]).astype(np.float32)
            act = np.concatenate([act, *[a for _, a, _ in runs]]).astype(np.float32)
            won = float(np.mean([s for _, _, s in runs]))
        # 3. Retrain from scratch on the aggregate, and evaluate on eval_episodes layouts (0 skips it)
        policy_fn, _, _, fit = bc_train(obs, act, epochs, seed=seed, **bc_kwargs)
        rates = evaluate_pick(policy_fn, eval_episodes, seed=seed) if eval_episodes else {}
        dagger_log(log, rates, dataset_size=len(obs), beta=beta_r, rollout_success=won, train_loss=fit["loss"][-1])
    return policy_fn, log


def save_bc(path, model, normalizers, config, metrics):
    """Write a checkpoint {"state_dict", "config", "metrics"}; it sets config["model"] (a different one raises)."""
    def plain(x):  # NumPy scalars and arrays as Python numbers and lists, which torch.load(weights_only=True) accepts
        if isinstance(x, dict):
            return {k: plain(v) for k, v in x.items()}
        if isinstance(x, (list, tuple)):
            return type(x)(plain(v) for v in x)
        return x.tolist() if isinstance(x, (np.ndarray, np.generic)) else x

    shape = {"obs_dim": model.obs_dim, "act_dim": model.act_dim, "hidden": list(model.hidden)}
    given = config.get("model", shape)  # the network's shape goes into config["model"]; a different one is an error
    if not (isinstance(given, dict) and {**given, "hidden": list(given.get("hidden", ()))} == shape):
        raise ValueError(f"config['model'] is {given!r}: save_bc stores the network's shape {shape} under that key, "
                         "so leave 'model' out of the config")
    state = {"model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
             "normalizers": {name: n.state_dict() for name, n in normalizers.items()}}
    pathlib.Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": state, "config": plain({**config, "model": shape}), "metrics": plain(metrics)}, path)


def load_bc(path, device=None):
    """Read a save_bc checkpoint: (policy_fn, model, normalizers, config, metrics), the network on device."""
    path = pathlib.Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"checkpoint {path} not found; create it with: python tools/train/nb4.py {path.stem}")
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    shape, device = checkpoint["config"]["model"], pick_device(device)
    model = MLPPolicy(shape["obs_dim"], shape["act_dim"], shape["hidden"])
    model.load_state_dict(checkpoint["state_dict"]["model"])
    normalizers = {k: Normalizer().load_state_dict(v) for k, v in checkpoint["state_dict"]["normalizers"].items()}
    model.to(device)
    return make_policy_fn(model, normalizers, device), model, normalizers, checkpoint["config"], checkpoint["metrics"]
