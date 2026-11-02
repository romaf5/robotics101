"""Thousands of cart-poles stepped in parallel with PyTorch, each with its own physics, on any device."""
# ---------------------------------------------------------------------------------------------------------------
# The cart-pole of r101.dynamics (state [p, θ, ṗ, θ̇], θ = 0 upright, positive counter-clockwise), written with
# torch operations so that every quantity carries one entry per environment: N states, N forces and N sets of
# physical parameters advance together in one RK4 step, with no loop over the environments.
#
# Each environment has its own cart mass mc, pole mass mp, pole length l, actuator gain (the force the motor really
# produces per unit of command) and delay (how many control steps late a command reaches the motor). Drawing these
# at random per environment is domain randomisation; setting them all to one value builds "the real robot".
#
# Vectorised contract: an environment that terminates or reaches the time limit resets itself inside step(); the
# returned observation is the first one of its new episode and info["final_obs"] holds the last one of the old.
# All tensors on the device are float32; randomness comes from a CPU torch.Generator, so results agree across
# devices up to float32 rounding.
# ---------------------------------------------------------------------------------------------------------------
import math

import torch

__all__ = ["cartpole_dynamics_torch", "BatchedCartPole", "DEFAULT_RANGES", "NOMINAL", "MAX_DELAY"]

DEFAULT_RANGES = {"mc": (0.7, 1.3), "mp": (0.05, 0.3), "l": (0.3, 0.9), "gain": (0.6, 1.2), "delay": (0, 2)}
NOMINAL = {"mc": 1.0, "mp": 0.1, "l": 0.5, "gain": 1.0, "delay": 0}
MAX_DELAY = 4  # control steps
_PRIVILEGED = ("mc", "mp", "l", "gain", "delay")


def cartpole_dynamics_torch(x, u, mc, mp, l, g=9.81):
    """State derivative (N, 4) of N cart-poles at x (N, 4) with forces u (N,) and parameters mc, mp, l (N,)."""
    theta, p_dot, theta_dot = x[..., 1], x[..., 2], x[..., 3]  # the cart position x[..., 0] does not enter
    s, c = torch.sin(theta), torch.cos(theta)
    # the same two Lagrange equations as r101.dynamics.cartpole_dynamics, one entry per environment
    p_ddot = (u + mp * s * (g * c - l * theta_dot**2)) / (mc + mp * s**2)
    theta_ddot = (c * p_ddot + g * s) / l
    return torch.stack([p_dot, theta_dot, p_ddot, theta_ddot], dim=-1)


class BatchedCartPole:
    """N cart-poles stepped together, each with its own mc, mp, l, actuator gain and action delay.

    Observation (N, 5): [p, cos θ, sin θ, ṗ, θ̇], plus Gaussian noise of standard deviation `obs_noise`.
    Action (N, 1): a command in [-1, 1] (larger values are clipped); the cart feels a · max_force · gain,
    `delay` control steps later.
    task="swingup": starts hanging down (θ = π ± 0.1); terminates when |p| > x_limit; reward per step
    r = 0.04 + 0.96 · (1 + cos θ)/2 · max(0, 1 - (p / x_limit)²) · (1 - 0.001 a²), with a the clipped command.
    Each factor lies in [0, 1], so r lies in [0.04, 1]: 1 upright at the centre with no push, 0.04 hanging still.
    Every step on the rail earns at least 0.04, so ending an episode always forfeits reward that staying on would
    have earned. That does not make every policy that leaves the rail earn less than every policy that stays on it:
    a policy after 100,000 steps of PPO that drives off the rail earns 22 to 46 (four training seeds, measured in
    notebook 4, Part 14), against about 10 for hanging still all 250 steps. The position factor fades to 0 at the
    ends of the rail.
    task="balance": starts upright (θ = 0 ± 0.1); reward 1 per step; terminates when |p| > x_limit or |θ| > 0.4.
    Both are truncated after `episode_steps` steps.
    A state that turns NaN or infinite also terminates, with reward 0 and zeros in its final observation, and is
    flagged in info["nonfinite"] (N,) so that a bug in the physics or the parameters stays visible.
    """

    obs_dim = 5
    act_dim = 1

    def __init__(self, n_envs, device="cpu", task="swingup", dt=0.02, max_force=20.0, episode_steps=250,
                 x_limit=2.4, seed=0):
        if task not in ("swingup", "balance"):
            raise ValueError(f"task must be 'swingup' or 'balance', not {task!r}")
        self.n, self.device, self.task = n_envs, torch.device(device), task
        self.dt, self.max_force, self.episode_steps, self.x_limit = dt, max_force, episode_steps, x_limit
        self.obs_noise = 0.0
        self.gen = torch.Generator().manual_seed(seed)  # on the CPU: the same draws whatever the device
        f32 = dict(dtype=torch.float32, device=self.device)
        self.params = {k: torch.full((n_envs,), NOMINAL[k], **f32) for k in ("mc", "mp", "l", "gain")}
        self.delay = torch.zeros(n_envs, dtype=torch.long, device=self.device)
        # constants of the start distribution: uniform in centre ± spread
        self._start_centre = torch.tensor([0.0, math.pi if task == "swingup" else 0.0, 0.0, 0.0], **f32)
        self._start_spread = torch.tensor([0.05, 0.1, 0.05, 0.05], **f32)
        # privileged() scales each parameter relative to DEFAULT_RANGES: -1 and 1 at their ends, outside [-1, 1]
        # for a value outside them
        lo, hi = (torch.tensor([DEFAULT_RANGES[k][i] for k in _PRIVILEGED], **f32) for i in (0, 1))
        self._priv_mid, self._priv_half = (lo + hi) / 2, (hi - lo) / 2
        self.state = torch.zeros(n_envs, 4, **f32)
        self.t = torch.zeros(n_envs, dtype=torch.long, device=self.device)  # steps taken in the current episode
        self.episode_return = torch.zeros(n_envs, **f32)
        self._past = torch.zeros(MAX_DELAY + 1, n_envs, **f32)  # row k: the command sent k steps ago
        self.reset()

    def _rand(self, *shape):
        """Uniform [0, 1) samples from the CPU generator, moved to the device."""
        return torch.rand(*shape, generator=self.gen).to(self.device)

    def _ids(self, env_ids):
        """Environment indices on the device from None (all), a boolean mask or a sequence of indices."""
        if env_ids is None:
            return torch.arange(self.n, device=self.device)
        env_ids = torch.as_tensor(env_ids, device=self.device)
        return env_ids.nonzero().squeeze(1) if env_ids.dtype == torch.bool else env_ids.long()

    def _observe(self, ids=None):
        """Observations [p, cos θ, sin θ, ṗ, θ̇] of all environments, or of those in ids, with noise if set."""
        s = self.state if ids is None else self.state[ids]
        obs = torch.stack([s[:, 0], torch.cos(s[:, 1]), torch.sin(s[:, 1]), s[:, 2], s[:, 3]], dim=-1)
        if self.obs_noise:
            obs = obs + self.obs_noise * torch.randn(obs.shape, generator=self.gen).to(self.device)
        return obs

    def _reset(self, ids):
        """Start new episodes in the environments ids (an index tensor), without touching the others."""
        start = self._start_centre + self._start_spread * (2 * self._rand(len(ids), 4) - 1)
        # copy, then write: tensors handed out earlier (obs, info) are never changed afterwards
        self.state, self.t, self.episode_return, self._past = (
            v.clone() for v in (self.state, self.t, self.episode_return, self._past))
        self.state[ids] = start
        self.t[ids] = 0
        self.episode_return[ids] = 0.0
        self._past[:, ids] = 0.0  # no commands left over from the previous episode

    def reset(self, env_ids=None):
        """Start new episodes in env_ids (all by default); returns the observations (N, 5) of all environments."""
        self._reset(self._ids(env_ids))
        return self._observe()

    def step(self, action):
        """Advance every environment by dt; returns (obs, reward, terminated, truncated, info)."""
        a = torch.as_tensor(action, dtype=torch.float32, device=self.device).detach().reshape(self.n)  # no graph
        a = torch.nan_to_num(a, nan=0.0).clamp(-1.0, 1.0)  # a diverging policy: NaN pushes nothing, ±inf saturates
        self._past = torch.cat([a[None], self._past[:-1]])  # shift the history of commands by one step
        applied = self._past.gather(0, self.delay[None])[0]  # the command sent `delay` steps ago
        force = applied * self.max_force * self.params["gain"]
        mc, mp, l = self.params["mc"], self.params["mp"], self.params["l"]
        f = lambda x: cartpole_dynamics_torch(x, force, mc, mp, l)
        x, dt = self.state, self.dt
        k1 = f(x)  # one RK4 step, as r101.dynamics.rk4_step, with the force held over the step
        k2 = f(x + dt / 2 * k1)
        k3 = f(x + dt / 2 * k2)
        k4 = f(x + dt * k3)
        self.state = x + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        self.t = self.t + 1

        p, theta = self.state[:, 0], self.state[:, 1]
        finite = torch.isfinite(self.state).all(-1)
        terminated = (p.abs() > self.x_limit) | ~finite  # off the end of the rail, or the physics broke down
        if self.task == "swingup":
            up = (1 + torch.cos(theta)) / 2  # 1 upright, 0 hanging
            centred = (1 - (p / self.x_limit) ** 2).clamp(min=0.0)  # 1 at the centre, 0 at the ends of the rail
            reward = 0.04 + 0.96 * up * centred * (1 - 0.001 * a**2)  # in [0.04, 1]: every step on the rail earns some
        else:
            reward = torch.ones_like(p)
            terminated = terminated | (theta.abs() > 0.4)  # the pole has fallen
        reward = torch.where(finite, reward, 0.0)  # a broken state earns nothing rather than NaN
        truncated = (self.t >= self.episode_steps) & ~terminated
        self.episode_return = self.episode_return + reward

        obs = torch.nan_to_num(self._observe(), nan=0.0, posinf=0.0, neginf=0.0)  # never hand out NaN or inf
        info = {"final_obs": obs, "episode_return": self.episode_return, "episode_length": self.t,  # valid where done
                "nonfinite": ~finite}
        ids = (terminated | truncated).nonzero().squeeze(1)
        if len(ids):
            self._reset(ids)
            obs = obs.clone()
            obs[ids] = self._observe(ids)  # the first observation of each new episode
        return obs, reward, terminated, truncated, info

    def randomize(self, ranges, env_ids=None):
        """Draw the named parameters uniformly from ranges {name: (low, high)} per environment ("delay" as integers)."""
        ids = self._ids(env_ids)
        for name, (lo, hi) in ranges.items():
            if name == "delay":
                if not 0 <= lo <= hi <= MAX_DELAY:
                    raise ValueError(f"delay range must lie within [0, {MAX_DELAY}], not {(lo, hi)}")
                self.delay = self.delay.clone()
                self.delay[ids] = torch.randint(int(lo), int(hi) + 1, (len(ids),), generator=self.gen).to(self.device)
            elif name in self.params:
                self.params[name] = self.params[name].clone()
                self.params[name][ids] = lo + (hi - lo) * self._rand(len(ids))
            else:
                raise ValueError(f"unknown parameter {name!r}; expected one of {_PRIVILEGED}")

    def set_params(self, **values):
        """Give every environment the same value of each named parameter (mc, mp, l, gain, delay)."""
        for name, v in values.items():
            if name == "delay":
                if not 0 <= v <= MAX_DELAY:
                    raise ValueError(f"delay must lie within [0, {MAX_DELAY}], not {v}")
                self.delay = torch.full((self.n,), int(v), dtype=torch.long, device=self.device)
            elif name in self.params:
                self.params[name] = torch.full((self.n,), float(v), dtype=torch.float32, device=self.device)
            else:
                raise ValueError(f"unknown parameter {name!r}; expected one of {_PRIVILEGED}")

    def privileged(self):
        """(N, 5) physics [mc, mp, l, gain, delay] of each environment, each scaled relative to DEFAULT_RANGES: -1
        and 1 at the ends of its range, so a value outside the range falls outside [-1, 1]."""
        raw = torch.stack([self.params["mc"], self.params["mp"], self.params["l"], self.params["gain"],
                           self.delay.float()], dim=-1)
        return (raw - self._priv_mid) / self._priv_half
