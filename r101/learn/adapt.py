"""Adapt online: a student infers the physics from its recent history and hands its guess to a teacher that saw it."""
# ---------------------------------------------------------------------------------------------------------------
# Teacher and student, in two stages.
#   1. The teacher is an ordinary PPO policy trained across randomised physics (Redrawn: a new robot every episode,
#      as for plain domain randomisation) with one extra input: the true physics of its environment,
#      env.privileged() (ppo_train(..., extra_obs=lambda e: e.privileged())). Knowing the pole's length, the
#      motor's strength and its delay, it need not play safe: it can act for the robot it is on.
#   2. A real robot does not tell us its physics, but its recent past does: how far the cart moved after each push
#      says how strong the motor is, how long the push took to show says how late it arrives, how fast the pole
#      swings says how long it is. The student is a network that reads the last H (observation, action) pairs and
#      estimates the teacher's privileged input; it is trained by plain regression on episodes of the teacher,
#      whose true physics we know in simulation. At run time the frozen teacher acts on the student's estimate.
#
# A policy here is a function policy(obs, env) -> action (N, act_dim); one with a memory also has reset(ids).
# Pasting into a notebook: each class and function needs only np, torch, nn, F and seed_everything, plus what is
# pasted before it, in this order: Redrawn, History, Estimator, Student, train_student, ppo_policy, upright_rate,
# save_student, load_student.
# ---------------------------------------------------------------------------------------------------------------
import torch
import torch.nn as nn

from r101.core import seed_everything

__all__ = ["Redrawn", "History", "Estimator", "Student", "train_student", "ppo_policy", "upright_rate", "save_student",
           "load_student"]


class Redrawn:
    """A vectorised cart-pole whose physics are drawn anew from `ranges` at the start of every episode.

    env.randomize(ranges) gives each environment one robot for good; this wrapper draws a new one whenever an
    episode ends (and at reset), so that training meets a fresh robot every episode: domain randomisation. Every
    other attribute (n, obs_dim, params, privileged(), ...) is the wrapped environment's.
    """

    def __init__(self, env, ranges):
        self.env, self.ranges = env, ranges

    def __getattr__(self, name):
        if name == "env":  # not set yet (while copying): no recursion
            raise AttributeError(name)
        return getattr(self.env, name)

    def reset(self, env_ids=None):
        self.env.randomize(self.ranges, env_ids)
        return self.env.reset(env_ids)

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        ended = terminated | truncated
        if ended.any():
            self.env.randomize(self.ranges, ended)  # the ended environments have just been reset inside step
        return obs, reward, terminated, truncated, info


class History:
    """The last `horizon` (observation, action) pairs of each of N environments: data (N, horizon, obs + act), oldest
    first. Before an episode has `horizon` steps, the older rows are zeros."""

    def __init__(self, n, horizon, obs_dim, act_dim, device="cpu"):
        self.data = torch.zeros(n, horizon, obs_dim + act_dim, device=device)

    def push(self, obs, action):
        """Append one row [obs, action] per environment and drop the oldest."""
        row = torch.cat([obs, action], dim=-1)[:, None]
        self.data = torch.cat([self.data[:, 1:], row], dim=1)

    def reset(self, ids=None):
        """Forget the history of the environments ids (a boolean mask or indices; all by default)."""
        if ids is None:
            self.data = torch.zeros_like(self.data)
        else:
            self.data = self.data.clone()
            self.data[ids] = 0.0


class Estimator(nn.Module):
    """An MLP from a history (N, horizon, obs_dim + act_dim), flattened, to an estimate (N, out_dim) of the physics."""

    def __init__(self, obs_dim=5, act_dim=1, horizon=16, out_dim=5, hidden=(256, 256)):
        super().__init__()
        self.config = {"obs_dim": obs_dim, "act_dim": act_dim, "horizon": horizon, "out_dim": out_dim,
                       "hidden": list(hidden)}
        sizes, layers = [horizon * (obs_dim + act_dim), *hidden, out_dim], []
        for a, b in zip(sizes[:-1], sizes[1:]):
            layers += [nn.Linear(a, b), nn.ELU()]
        self.net = nn.Sequential(*layers[:-1])  # no activation after the last layer: a regression output

    def forward(self, history):
        return self.net(history.flatten(1))


class Student:
    """The frozen teacher acting on the estimator's guess of the physics, made from the last few steps it saw.

    Each call records the new observation with the command sent just before it (what it did, then what happened),
    estimates the physics from the history, and returns the teacher's deterministic action on that estimate (or on
    `truth`, when given: the teacher acting while the student only watches). The estimate is kept in .estimate.
    """

    def __init__(self, teacher, obs_norm, estimator, n):
        self.teacher, self.obs_norm, self.estimator = teacher, obs_norm, estimator
        c, device = estimator.config, next(estimator.parameters()).device
        self.history = History(n, c["horizon"], c["obs_dim"], c["act_dim"], device)
        self.last_action = torch.zeros(n, c["act_dim"], device=device)
        self.estimate = torch.zeros(n, c["out_dim"], device=device)

    def reset(self, ids=None):
        """A new episode in the environments ids (all by default): forget their history and last command."""
        self.history.reset(ids)
        self.last_action = self.last_action.clone()
        self.last_action[slice(None) if ids is None else ids] = 0.0

    @torch.no_grad()
    def __call__(self, obs, env=None, truth=None):
        x = self.obs_norm(obs)
        self.history.push(x, self.last_action)
        self.estimate = self.estimator(self.history.data)
        physics = self.estimate if truth is None else truth
        action = self.teacher.act(torch.cat([x, physics], dim=-1), deterministic=True)[0].clamp(-1.0, 1.0)
        self.last_action = action
        return action


def train_student(env, teacher, obs_norm, ranges, iterations=40, horizon=16, hidden=(256, 256), lr=1e-3, epochs=4,
                  batch_size=1024, act_on_estimate=True, seed=0, estimator=None):
    """Fit an Estimator of env.privileged() from history on episodes of the frozen teacher; returns (estimator, log).

    Each iteration draws new physics from `ranges` for every environment, runs one episode in each and regresses the
    estimator onto the true physics at every step. From the second iteration on, with act_on_estimate, the teacher
    acts on the student's estimate rather than on the truth, so the student also learns from the states its own
    mistakes lead to (as in DAgger). log["loss"]: the mean training loss of each iteration; log["error"]: the
    root-mean-square error of each privileged quantity on the iteration's fresh episode, before fitting it.
    """
    seed_everything(seed)
    device = torch.device(env.device)
    teacher, obs_norm = teacher.to(device), obs_norm.to(device)
    if estimator is None:
        estimator = Estimator(env.obs_dim, env.act_dim, horizon, env.privileged().shape[-1], hidden)
    estimator = estimator.to(device)
    optimizer = torch.optim.Adam(estimator.parameters(), lr=lr)
    student = Student(teacher, obs_norm, estimator, env.n)
    log = {"loss": [], "error": []}
    for it in range(iterations):
        # 1. New physics everywhere; one episode per environment; record (history, true physics) at every step.
        env.randomize(ranges)
        obs = env.reset()
        student.reset()
        histories, targets = [], []
        for _ in range(env.episode_steps):
            truth = env.privileged()
            action = student(obs, env, truth=None if act_on_estimate and it > 0 else truth)
            histories.append(student.history.data)
            targets.append(truth)
            obs, _, terminated, truncated, _ = env.step(action)
            student.reset(terminated | truncated)  # a new episode starts with an empty history
        histories, targets = torch.cat(histories), torch.cat(targets)

        # 2. How good was the estimate on these new robots, before learning from them?
        with torch.no_grad():
            log["error"].append((estimator(histories) - targets).pow(2).mean(0).sqrt().tolist())

        # 3. Regression: a few epochs of minibatch steps on the mean squared error.
        losses = []
        for _ in range(epochs):
            for idx in torch.randperm(len(targets)).to(device).split(batch_size):
                loss = (estimator(histories[idx]) - targets[idx]).pow(2).mean()
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                losses.append(loss.detach())
        log["loss"].append(torch.stack(losses).mean().item())
    return estimator, log


def ppo_policy(model, obs_norm, extra_obs=None):
    """The policy (obs, env) -> deterministic action of a PPO model; extra_obs(env) is appended to its input if given."""
    def policy(obs, env):
        x = obs_norm(obs)
        if extra_obs is not None:
            x = torch.cat([x, extra_obs(env)], dim=-1)
        return model.act(x, deterministic=True)[0]
    return policy


@torch.no_grad()
def upright_rate(env, policy, hold=50, tol=0.2):
    """Run one episode in every environment; (N,) 1.0 where the pole stayed within tol rad of upright for the last
    `hold` steps and the cart never left the rail, else 0.0."""
    obs = env.reset()
    if hasattr(policy, "reset"):
        policy.reset()
    failed = torch.zeros(env.n, dtype=torch.bool, device=obs.device)
    held = torch.ones_like(failed)
    for t in range(env.episode_steps):
        obs, _, terminated, truncated, info = env.step(policy(obs, env))
        reached = torch.where((terminated | truncated)[:, None], info["final_obs"], obs)  # the state this step reached
        failed = failed | terminated
        if t >= env.episode_steps - hold:
            angle = torch.atan2(reached[:, 2], reached[:, 1])  # from [cos θ, sin θ]
            held = held & (angle.abs() < tol)
    return (held & ~failed).float()


def save_student(path, estimator, config, metrics):
    """Write {state_dict, config, metrics} to path; config gains the estimator's own sizes."""
    from pathlib import Path
    state = {k: v.detach().cpu() for k, v in estimator.state_dict().items()}
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": state, "config": {**config, **estimator.config}, "metrics": metrics}, path)


def load_student(path, device="cpu"):
    """(estimator, config, metrics) from a file written by save_student, on device."""
    from pathlib import Path
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"{path} is missing; regenerate it with: python tools/train/nb4.py {path.stem}")
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    c = checkpoint["config"]
    estimator = Estimator(c["obs_dim"], c["act_dim"], c["horizon"], c["out_dim"], tuple(c["hidden"]))
    estimator.load_state_dict(checkpoint["state_dict"])
    return estimator.to(device), c, checkpoint["metrics"]
