"""PPO for continuous actions on vectorised environments: a Gaussian policy, GAE with time limits, normalised inputs."""
# ---------------------------------------------------------------------------------------------------------------
# What changes from the discrete PPO of the RL course when the agent is a robot:
#   * the action is a vector of real numbers, drawn from a Gaussian whose mean is a network output and whose standard
#     deviation is a learned parameter of its own (the same for every state);
#   * N environments step together, so one rollout is a (T, N) block of transitions and an episode can end in any
#     column at any row;
#   * observations are normalised with running statistics (positions in metres and velocities in rad/s differ by an
#     order of magnitude, and tanh units saturate on large inputs);
#   * an episode that ended because the robot failed (terminated) is worth nothing afterwards, but one that only ran
#     out of time (truncated) would have gone on earning: its value target bootstraps from the value of the state it
#     reached, info["final_obs"].
#
# Vectorised environment contract: reset() -> obs (N, obs_dim); step(action (N, act_dim)) -> (obs, reward (N,),
# terminated (N,), truncated (N,), info), with ended environments reset inside step, info["final_obs"] the last
# observation of the old episode and info["episode_return"], info["episode_length"] valid where an episode ended.
# The environment exposes n or n_envs, obs_dim, act_dim and device. Every tensor on the device is float32.
#
# Pasting into a notebook: each class and function needs only np, torch, nn, F and seed_everything (from the setup
# cell), plus what is pasted before it, in this order: RunningNorm; _mlp, then ActorCritic; gae; ppo_update;
# _inputs and _n_envs, then ppo_train and evaluate; save_policy and load_policy.
# ---------------------------------------------------------------------------------------------------------------
import torch
import torch.nn as nn

from r101.core import seed_everything

__all__ = ["RunningNorm", "ActorCritic", "gae", "ppo_update", "ppo_train", "evaluate", "save_policy", "load_policy",
           "policy_from_checkpoint"]


class RunningNorm:
    """Running mean and variance of observations; normalises them and clips the result to ±10."""

    def __init__(self, dim, device="cpu"):
        self.mean = torch.zeros(dim, device=device)
        self.var = torch.ones(dim, device=device)
        self.count = 1e-4  # a tiny prior count: the first batch sets the statistics almost alone

    def update(self, x):
        """Fold a batch x (B, dim) into the statistics (the parallel formula for combining two variances)."""
        x = x.reshape(-1, self.mean.shape[0])
        b, b_mean, b_var = x.shape[0], x.mean(0), x.var(0, unbiased=False)
        delta, total = b_mean - self.mean, self.count + b
        self.mean = self.mean + delta * (b / total)
        self.var = (self.var * self.count + b_var * b + delta**2 * (self.count * b / total)) / total
        self.count = total

    def __call__(self, x):
        """Normalised x, clipped to ±10."""
        return ((x - self.mean) / torch.sqrt(self.var + 1e-8)).clamp(-10.0, 10.0)

    def to(self, device):
        """Move the statistics to device; returns self."""
        self.mean, self.var = self.mean.to(device), self.var.to(device)
        return self

    def state_dict(self):
        """CPU tensors of the statistics (the count in float64: it is never used on a device)."""
        return {"mean": self.mean.detach().cpu().clone(), "var": self.var.detach().cpu().clone(),
                "count": torch.tensor(self.count, dtype=torch.float64)}

    def load_state_dict(self, state):
        """Take the statistics from state_dict(), onto this normaliser's device."""
        self.mean, self.var = (state[k].to(self.mean.device, torch.float32) for k in ("mean", "var"))
        self.count = float(state["count"])


def _mlp(sizes, out_gain):
    """tanh MLP with orthogonal weights; the last layer's gain sets the scale of the initial output."""
    layers = []
    for i, (a, b) in enumerate(zip(sizes[:-1], sizes[1:])):
        linear, last = nn.Linear(a, b), i == len(sizes) - 2
        nn.init.orthogonal_(linear.weight, out_gain if last else 2**0.5)
        nn.init.zeros_(linear.bias)
        layers += [linear] if last else [linear, nn.Tanh()]
    return nn.Sequential(*layers)


class ActorCritic(nn.Module):
    """Gaussian policy (tanh MLP for the mean, a state-independent log std) and a separate tanh MLP for the value."""

    def __init__(self, obs_dim, act_dim, hidden=(64, 64)):
        super().__init__()
        self.obs_dim, self.act_dim, self.hidden = obs_dim, act_dim, tuple(hidden)
        self.actor = _mlp([obs_dim, *hidden, act_dim], out_gain=0.01)  # starts near 0: no strong opinion yet
        self.log_std = nn.Parameter(torch.zeros(act_dim))  # std 1 at the start: explore the whole action range
        self.critic = _mlp([obs_dim, *hidden, 1], out_gain=1.0)

    def dist(self, obs):
        """The action distribution at obs (N, obs_dim): independent Normals, one per action dimension."""
        mu = self.actor(obs)
        return torch.distributions.Normal(mu, self.log_std.exp().expand_as(mu))

    def value(self, obs):
        """State values (N,)."""
        return self.critic(obs).squeeze(-1)

    @torch.no_grad()
    def act(self, obs, deterministic=False):
        """(action (N, act_dim), log-probability (N,), value (N,)); the mean action when deterministic."""
        d = self.dist(obs)
        action = d.mean if deterministic else d.sample()  # not clipped here: the environment clips
        return action, d.log_prob(action).sum(-1), self.value(obs)  # log-probability of the unclipped sample


def gae(rewards, values, next_values, terminated, truncated, gamma, lam):
    """Advantages and value targets (T, N) by GAE; bootstraps from next_values on truncation, from 0 on termination."""
    # next_values[t] is the value of the state step t reached (of info["final_obs"] where the episode ended).
    # After a failure the future is worth nothing: select 0 there, so even a NaN in next_values cannot leak in.
    bootstrap = torch.where(terminated, torch.zeros_like(next_values), next_values)
    # one-step TD errors
    deltas = rewards + gamma * bootstrap - values
    # sum them backwards with weight (γλ)^k, restarting at every episode boundary (terminated or truncated): the
    # next row of a column whose episode ended belongs to a new episode
    ended = terminated | truncated
    advantage, advantages = torch.zeros_like(deltas[0]), []
    for t in reversed(range(rewards.shape[0])):
        advantage = deltas[t] + gamma * lam * torch.where(ended[t], torch.zeros_like(advantage), advantage)
        advantages.append(advantage)
    advantages = torch.stack(advantages[::-1])
    # the value targets: what the critic should have predicted
    return advantages, advantages + values


def ppo_update(model, optimizer, batch, clip=0.2, epochs=4, minibatches=4, vf_coef=0.5, ent_coef=0.0,
               max_grad_norm=0.5, mirror_action=None, mirror_coef=1.0):
    """Clipped-surrogate PPO epochs on a flat batch {obs, actions, log_probs, advantages, returns}; mean statistics.

    With mirror_action (a function of actions), the batch also holds mirror_obs, the inputs of the mirrored states,
    and the loss adds mirror_coef times a symmetry loss: the squared distance between the policy's mean action in
    the mirrored state and the mirror image of its mean action (Yu, Turk and Liu, 2018)."""
    obs, actions, old_log_probs, returns = batch["obs"], batch["actions"], batch["log_probs"], batch["returns"]
    # normalise the advantages over the batch: the step size no longer depends on the scale of the rewards
    adv = batch["advantages"]
    adv = (adv - adv.mean()) / (adv.std() + 1e-8)
    stats = {k: [] for k in ("policy_loss", "value_loss", "entropy", "approx_kl", "clip_fraction")}
    for _ in range(epochs):
        # a fresh random split into minibatches each epoch (drawn on the CPU so every device sees the same split)
        for idx in torch.randperm(len(obs)).to(obs.device).chunk(minibatches):
            d = model.dist(obs[idx])
            # log-probability of the stored (unclipped) actions under the current policy, summed over action dims
            log_prob = d.log_prob(actions[idx]).sum(-1)
            log_ratio = log_prob - old_log_probs[idx]
            ratio = log_ratio.exp()
            # the clipped surrogate: no gain from moving the ratio beyond 1 ± clip
            surrogate = torch.min(ratio * adv[idx], ratio.clamp(1 - clip, 1 + clip) * adv[idx])
            policy_loss = -surrogate.mean()
            # the value regresses onto the GAE targets (no clipping)
            value_loss = (model.value(obs[idx]) - returns[idx]).pow(2).mean()
            # entropy of the Gaussian: a bonus keeps the standard deviation from collapsing early
            entropy = d.entropy().sum(-1).mean()
            loss = policy_loss + vf_coef * value_loss - ent_coef * entropy
            if mirror_action is not None:  # the mirrored state's action should be the mirror image of this one
                mirror_loss = (model.actor(batch["mirror_obs"][idx]) - mirror_action(d.mean)).pow(2).sum(-1).mean()
                loss = loss + mirror_coef * mirror_loss
                stats.setdefault("mirror_loss", []).append(mirror_loss.detach())
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            optimizer.step()
            # diagnostics: how far the policy moved (an estimate of the KL divergence) and how often clipping bit
            with torch.no_grad():
                approx_kl = (ratio - 1 - log_ratio).mean()
                clip_fraction = ((ratio - 1).abs() > clip).float().mean()
            for k, v in zip(stats, (policy_loss, value_loss, entropy, approx_kl, clip_fraction)):
                stats[k].append(v.detach())
    return {k: torch.stack(v).mean().item() for k, v in stats.items()}  # one synchronisation per statistic


def _inputs(obs, obs_norm, extra):
    """Network input: the normalised observation, then the extra (already scaled) observation unchanged."""
    x = obs_norm(obs)
    return x if extra is None else torch.cat([x, extra], dim=-1)


def _n_envs(env):
    """Number of environments of a vectorised environment (attribute n_envs or n)."""
    return env.n_envs if hasattr(env, "n_envs") else env.n


def ppo_train(env, total_steps, n_steps=32, gamma=0.99, lam=0.95, lr=3e-4, hidden=(64, 64), seed=0, log_every=10,
              model=None, obs_norm=None, extra_obs=None, mirror=None, **update_kwargs):
    """Train a Gaussian actor-critic with PPO on a vectorised environment; returns (model, obs_norm, log).

    The defaults are the standard PPO values; the cart-pole runs of this course pass a larger lr (balance: lr=2e-3;
    swing-up: lr=1e-3 with 256 environments).
    log holds, per entry (every log_every updates and after the last): "steps" taken so far, the mean "return" and
    "length" of the episodes finished since the previous entry (NaN when none finished), and the mean of each
    ppo_update statistic over those updates. A model or obs_norm passed in continues training on env's device.
    mirror (off by default): a pair (mirror_obs, mirror_action) of functions mapping raw observations and actions to
    those of the mirror-image robot; ppo_update then adds its symmetry loss (weight mirror_coef, an update keyword).
    """
    seed_everything(seed)
    n, device = _n_envs(env), torch.device(env.device)
    get_extra = (lambda: extra_obs(env)) if extra_obs is not None else (lambda: None)
    obs, extra = env.reset(), get_extra()
    if model is None:
        k = 0 if extra is None else extra.shape[-1]  # extra observations widen the input, not the normaliser
        model = ActorCritic(env.obs_dim + k, env.act_dim, hidden)
    model = model.to(device)
    obs_norm = RunningNorm(env.obs_dim, device) if obs_norm is None else obs_norm.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, eps=1e-5)
    log = {k: [] for k in ("steps", "return", "length", "policy_loss", "value_loss", "entropy", "approx_kl",
                           "clip_fraction")}
    finished = torch.zeros(3, device=device)  # [episodes, sum of returns, sum of lengths] since the last log entry
    update_stats = []
    iterations = max(1, -(-total_steps // (n * n_steps)))  # rounded up
    for it in range(1, iterations + 1):
        # 1. Collect n_steps transitions from every environment with the current policy.
        rollout = {k: [] for k in ("obs", "actions", "log_probs", "values", "rewards", "next_values",
                                   "terminated", "truncated")}
        if mirror is not None:
            rollout["mirror_obs"] = []  # the network inputs of the mirrored states (the same normaliser)
        for _ in range(n_steps):
            obs_norm.update(obs)  # the statistics move during training only, never in evaluate()
            x = _inputs(obs, obs_norm, extra)
            if mirror is not None:
                rollout["mirror_obs"].append(_inputs(mirror[0](obs), obs_norm, extra))
            action, log_prob, value = model.act(x)
            next_obs, reward, terminated, truncated, info = env.step(action)  # the environment clips the action
            next_extra = get_extra()
            # The state each environment reached: where its episode ended it has already been reset, so take the
            # last observation of the old episode, info["final_obs"]. Its extra observation is the one from before
            # the step: extra_obs(env) now describes the new episode (a privileged input such as the physics
            # parameters stays fixed within an episode but may be redrawn at a reset).
            ended = terminated | truncated
            reached = torch.where(ended[:, None], info["final_obs"], next_obs)
            reached_extra = None if extra is None else torch.where(ended[:, None], extra, next_extra)
            with torch.no_grad():
                next_value = model.value(_inputs(reached, obs_norm, reached_extra))  # gae() ignores it on failure
            for k, v in zip(rollout, (x, action, log_prob, value, reward, next_value, terminated, truncated)):
                rollout[k].append(v)
            finished = finished + torch.stack([
                ended.float().sum(), torch.where(ended, info["episode_return"], 0.0).sum(),
                torch.where(ended, info["episode_length"].float(), 0.0).sum()])
            obs, extra = next_obs, next_extra
        rollout = {k: torch.stack(v) for k, v in rollout.items()}  # each (n_steps, N, ...)

        # 2. Advantages and value targets, column by column, restarting at episode boundaries.
        advantages, returns = gae(rollout["rewards"], rollout["values"], rollout["next_values"],
                                  rollout["terminated"], rollout["truncated"], gamma, lam)

        # 3. PPO update on the whole rollout, flattened to n_steps · N samples.
        batch = {"obs": rollout["obs"].flatten(0, 1), "actions": rollout["actions"].flatten(0, 1),
                 "log_probs": rollout["log_probs"].flatten(), "advantages": advantages.flatten(),
                 "returns": returns.flatten()}
        if mirror is not None:
            batch["mirror_obs"] = rollout["mirror_obs"].flatten(0, 1)
            update_kwargs["mirror_action"] = mirror[1]
        update_stats.append(ppo_update(model, optimizer, batch, **update_kwargs))

        # 4. Log the episodes finished and the mean update statistics since the last entry.
        if it % log_every == 0 or it == iterations:
            count, return_sum, length_sum = finished.tolist()
            log["steps"].append(it * n * n_steps)
            log["return"].append(return_sum / count if count else float("nan"))
            log["length"].append(length_sum / count if count else float("nan"))
            for k in update_stats[0]:  # (with mirror, also "mirror_loss")
                log.setdefault(k, []).append(sum(s[k] for s in update_stats) / len(update_stats))
            finished, update_stats = torch.zeros(3, device=device), []
    return model, obs_norm, log


@torch.no_grad()
def evaluate(env, model, obs_norm, episodes, deterministic=True, extra_obs=None):
    """Mean return and length over `episodes` episodes: the first episode each environment finishes, round by round."""
    n, device = _n_envs(env), torch.device(env.device)
    returns, lengths = [], []
    while len(returns) < episodes:
        # environments 0..m-1 count in this round whatever order they finish in (taking the first m episodes to end
        # would favour short ones)
        m = min(n, episodes - len(returns))
        obs, done = env.reset(), torch.zeros(n, dtype=torch.bool, device=device)
        ret, length = torch.zeros(n, device=device), torch.zeros(n, device=device)
        while not done[:m].all():
            extra = extra_obs(env) if extra_obs is not None else None
            action = model.act(_inputs(obs, obs_norm, extra), deterministic)[0]
            obs, _, terminated, truncated, info = env.step(action)
            first = (terminated | truncated) & ~done  # each environment's first finished episode only
            ret = torch.where(first, info["episode_return"], ret)
            length = torch.where(first, info["episode_length"].float(), length)
            done = done | first
        returns += ret[:m].tolist()
        lengths += length[:m].tolist()
    return {"return": sum(returns) / len(returns), "length": sum(lengths) / len(lengths)}


def save_policy(path, model, obs_norm, config, metrics):
    """Write {state_dict, config, metrics} to path; the normaliser goes into state_dict as obs_norm.mean/var/count."""
    from pathlib import Path
    config = {**config, "obs_dim": obs_norm.mean.shape[0], "act_dim": model.act_dim, "hidden": list(model.hidden),
              "extra_dim": model.obs_dim - obs_norm.mean.shape[0]}  # extra_dim 0: no extra observations
    state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    state.update({f"obs_norm.{k}": v for k, v in obs_norm.state_dict().items()})
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": state, "config": config, "metrics": metrics}, path)


def load_policy(path, device="cpu"):
    """(model, obs_norm, config, metrics) from a file written by save_policy, on device."""
    from pathlib import Path
    path = Path(path)
    if not path.is_file():
        from r101.learn.hub import rebuild_command  # the registry entry that writes a file of that name
        raise FileNotFoundError(f"{path} is missing; regenerate it with: {rebuild_command(path.name)}")
    return policy_from_checkpoint(torch.load(path, map_location="cpu", weights_only=True), device)


def policy_from_checkpoint(checkpoint, device="cpu"):
    """(model, obs_norm, config, metrics) from a checkpoint save_policy wrote, already loaded as a dict."""
    config = checkpoint["config"]
    model = ActorCritic(config["obs_dim"] + config["extra_dim"], config["act_dim"], tuple(config["hidden"]))
    state = dict(checkpoint["state_dict"])
    norm_state = {k.removeprefix("obs_norm."): state.pop(k) for k in list(state) if k.startswith("obs_norm.")}
    model.load_state_dict(state)
    obs_norm = RunningNorm(config["obs_dim"], device)
    obs_norm.load_state_dict(norm_state)
    return model.to(device), obs_norm, config, checkpoint["metrics"]
