"""A planar two-legged walker in MuJoCo, many copies stepped together in one process: the robot of Parts 14 and 15."""
# ---------------------------------------------------------------------------------------------------------------
# The model is assets/walker2d.xml (bodies, joints, masses, gears and units are listed at the top of that file): a
# torso on two legs of thigh, shin and foot, moving in the x-z plane. Three unactuated root joints carry the torso
# (x, height z, pitch) and six motors drive hips, knees and ankles.
#
# VecWalker holds n_envs MuJoCo models and data and steps them one after the other in a Python loop. Environments
# with equal physical parameters share one compiled model; an environment with its own mass, friction or motor
# strength gets a model of its own. Domain randomisation (Part 15) draws those parameters per environment.
#
# Vectorised contract (as the cart-pole's, with NumPy arrays): an environment whose episode ends resets itself
# inside step(); the returned observation is the first one of its new episode and info["final_obs"] holds the
# last one of the old. terminated means the walker fell (or its state broke), truncated that time ran out.
# TorchEnv turns the arrays into float32 tensors on a device for ppo_train.
#
# Pasting into a notebook: WalkerParams, VecWalker and TorchEnv need only np, torch, mujoco, dataclass, field and
# render (r101.viz) from the setup cell, plus WALKER_XML, MAX_DELAY and DEFAULT_RANGES from this module.
# ---------------------------------------------------------------------------------------------------------------
from dataclasses import dataclass

import numpy as np
import torch

from r101.viz import render  # importing r101.viz first chooses the MuJoCo GL backend
import mujoco

from r101.robots import ASSETS

__all__ = ["WALKER_XML", "MAX_DELAY", "DEFAULT_RANGES", "WalkerParams", "VecWalker", "TorchEnv", "make_walker"]

WALKER_XML = ASSETS / "walker2d.xml"
MAX_DELAY = 4  # control steps

# Ranges for domain randomisation: each environment draws every parameter uniformly from (low, high).
DEFAULT_RANGES = {
    "mass_scale": (0.7, 1.3),   # every body's mass and inertia times this (dimensionless): ±30 %
    "friction": (0.5, 1.5),     # sliding friction coefficient of floor and feet (dimensionless; nominal 1.0)
    "motor_scale": (0.8, 1.2),  # the torque each motor gives per unit of command, times this: ±20 %
    "delay": (0, 2),            # control steps (8 ms each at frame_skip 4) between a command and the motor
    "obs_noise": (0.0, 0.02),   # standard deviation of Gaussian noise on every observation entry (rad, m, rad/s)
}


@dataclass(frozen=True)
class WalkerParams:
    """Physical parameters of one walker: mass and motor scales, floor friction, action delay, sensor noise."""

    mass_scale: float = 1.0   # every body's mass and inertia times this
    friction: float = 1.0     # sliding friction coefficient of floor and robot
    motor_scale: float = 1.0  # motor torque per unit of command (the gear) times this
    delay: int = 0            # control steps between sending a command and the motor applying it
    obs_noise: float = 0.0    # standard deviation of Gaussian noise added to each observation entry


class VecWalker:
    """n_envs planar walkers stepped together, each with its own WalkerParams.

    Observation (N, 17), float32: qpos without the forward position x, that is [torso height z (m), torso pitch
    (rad, positive leaning back), right hip, knee, ankle, left hip, knee, ankle (rad)], then all nine velocities
    [ẋ, ż, pitch rate, six joint rates] clipped to ±10 (m/s, rad/s); plus N(0, obs_noise²) noise per entry.
    Action (N, 6) in [-1, 1] (larger values are clipped, NaN means 0), for [right hip, knee, ankle, left ...]:
      action_mode="torque": the motor torque as a fraction of its limit, gear · motor_scale (100, 100, 50 N m
        nominal), held for the control step;
      action_mode="pd": a joint-angle target STAND + ACTION_SCALE · a (rad, clipped to the joint range) around the
        standing pose STAND (all joints 0: straight legs, flat feet), tracked by the PD law
        τ = KP · (target − q) − KD · q̇, which the actuators (turned into servos by _make_servos) evaluate at every
        physics step (500 Hz) with the target held for the control step; τ is clipped to what the motors can give
        at nominal strength (the torque-mode limits) and a weaker motor (motor_scale below 1) delivers that
        fraction of it. KP = 200, 200, 150 N m/rad and KD = 10, 10, 5 N m s/rad for hip, knee, ankle;
        ACTION_SCALE = 1.0, 1.5, 0.75 rad.
    A control step is frame_skip physics steps of 2 ms (8 ms, 125 Hz, at the default 4); the command reaches the
    motors `delay` control steps after it is sent.
    Reward per step: w_forward · (torso forward velocity, m/s) + w_alive · (1 while healthy, 0 on the step that
    falls) − w_control · |a|² (the clipped command), with weights reward_weights (defaults
    {"forward": 1.0, "alive": 1.0, "control": 1e-3}; a dictionary passed in overrides the names it gives).
    Healthy: torso height in (0.8, 2.0) m and |pitch| < 1 rad; the episode terminates when that fails, and is
    truncated after episode_steps control steps (1000: 8 s).
    Start: the standing pose (torso centre 1.2 m up, feet flat on the floor) with every position and velocity
    perturbed uniformly by up to ±INIT_NOISE (0.01 m, rad, m/s or rad/s).
    A state that is no longer finite (or that MuJoCo had to reset as unstable) terminates with reward 0 and zeros in
    its final observation, and is flagged in info["nonfinite"] (N,).
    info also holds "episode_return" and "episode_length" (valid where an episode ended) and "final_x", each
    environment's torso x at the end of the step, before any reset.
    """

    obs_dim = 17
    act_dim = 6
    HEALTHY_Z = (0.8, 2.0)  # m, torso centre
    HEALTHY_PITCH = 1.0  # rad
    INIT_NOISE = 0.01
    STAND = np.zeros(6)  # rad: the nominal standing pose of the six joints
    ACTION_SCALE = np.array([1.0, 1.5, 0.75, 1.0, 1.5, 0.75])  # rad per unit of action in PD mode (hip, knee, ankle)
    KP = np.array([200.0, 200.0, 150.0, 200.0, 200.0, 150.0])  # N m / rad
    KD = np.array([10.0, 10.0, 5.0, 10.0, 10.0, 5.0])  # N m s / rad
    _UNSTABLE = [int(w) for w in (mujoco.mjtWarning.mjWARN_BADQPOS, mujoco.mjtWarning.mjWARN_BADQVEL,
                                   mujoco.mjtWarning.mjWARN_BADQACC)]  # MuJoCo resets a state it finds unstable

    def __init__(self, n_envs, params=None, frame_skip=4, episode_steps=1000, reward_weights=None,
                 action_mode="torque", seed=0):
        if action_mode not in ("torque", "pd"):
            raise ValueError(f"action_mode must be 'torque' or 'pd', not {action_mode!r}")
        weights = {"forward": 1.0, "alive": 1.0, "control": 1e-3}
        if set(reward_weights or {}) - set(weights):
            raise ValueError(f"reward_weights names must be among {sorted(weights)}, not {sorted(reward_weights)}")
        self.n_envs, self.frame_skip, self.episode_steps = n_envs, frame_skip, episode_steps
        self.action_mode, self.reward_weights = action_mode, {**weights, **(reward_weights or {})}
        self.rng = np.random.default_rng(seed)  # start states and sensor noise
        # physical parameters, one WalkerParams per environment
        params = WalkerParams() if params is None else params
        self.params = list(params) if isinstance(params, (list, tuple)) else [params] * n_envs
        if len(self.params) != n_envs:
            raise ValueError(f"expected {n_envs} WalkerParams, got {len(self.params)}")
        if not all(0 <= p.delay <= MAX_DELAY for p in self.params):
            raise ValueError(f"delay must lie within [0, {MAX_DELAY}] control steps")
        self._pending = [None] * n_envs  # parameters drawn by randomize(), taken at each environment's next reset
        self.delay = np.array([p.delay for p in self.params])
        # compiled models (shared where the parameters agree) and one MjData per environment
        self._models = {}
        self.models = [self._model_for(p) for p in self.params]
        self.datas = [mujoco.MjData(m) for m in self.models]
        self.dt = self.models[0].opt.timestep * frame_skip
        # episode bookkeeping and the commands still on their way to the motors (row k: sent k steps ago)
        self.t = np.zeros(n_envs, dtype=np.int64)
        self.episode_return = np.zeros(n_envs)
        self._past = np.zeros((MAX_DELAY + 1, n_envs, 6))
        self.reset()

    def _model_for(self, p):
        """The compiled model for p's mass, friction and motor strength; one per distinct combination."""
        key = (p.mass_scale, p.friction, p.motor_scale)
        if key not in self._models:
            m = mujoco.MjModel.from_xml_path(str(WALKER_XML))
            m.body_mass[:] *= p.mass_scale  # every body heavier or lighter ...
            m.body_inertia[:] *= p.mass_scale  # ... with its shape unchanged
            m.geom_friction[:, 0] = p.friction  # floor and robot alike: MuJoCo uses the larger of a pair
            if self.action_mode == "pd":
                self._make_servos(m)
            m.actuator_gear[:, 0] *= p.motor_scale  # torque per unit of command
            mujoco.mj_setConst(m, mujoco.MjData(m))  # recompute what the compiler derived from the masses
            self._models[key] = m
        return self._models[key]

    def _make_servos(self, m):
        """Turn the six motors of m into PD servos: control = joint-angle target, force = KP (target - q) - KD q̇
        evaluated by MuJoCo at every physics step and clipped to the motors' torque limits (their gears)."""
        limit = m.actuator_gear[:, 0].copy()  # N m
        m.actuator_biastype[:] = mujoco.mjtBias.mjBIAS_AFFINE  # force = gain · ctrl + b0 + b1 · q + b2 · q̇
        m.actuator_gainprm[:, 0] = self.KP
        m.actuator_biasprm[:, :3] = np.stack([np.zeros(6), -self.KP, -self.KD], axis=1)
        m.actuator_forcelimited[:] = 1
        m.actuator_forcerange[:] = np.stack([-limit, limit], axis=1)  # no more than the motors can give
        m.actuator_ctrlrange[:] = m.jnt_range[3:]  # targets inside the joint range (MuJoCo clips the control)
        m.actuator_gear[:, 0] = 1.0  # the force is the joint torque (times motor_scale, set by the caller)

    def _take_pending(self, i):
        """Give environment i the parameters randomize() drew for it, and drop models no environment uses."""
        self.params[i], self._pending[i] = self._pending[i], None
        self.models[i] = self._model_for(self.params[i])
        self.delay[i] = self.params[i].delay
        used = {(p.mass_scale, p.friction, p.motor_scale) for p in self.params}
        self._models = {k: m for k, m in self._models.items() if k in used}

    def _reset(self, i):
        """Start a new episode in environment i: new parameters if drawn, the standing pose with a little noise."""
        if self._pending[i] is not None:
            self._take_pending(i)
        m, d = self.models[i], self.datas[i]
        mujoco.mj_resetData(m, d)  # also clears MuJoCo's warning counters
        d.qpos[:] = m.qpos0 + self.rng.uniform(-self.INIT_NOISE, self.INIT_NOISE, m.nq)
        d.qvel[:] = self.rng.uniform(-self.INIT_NOISE, self.INIT_NOISE, m.nv)
        mujoco.mj_forward(m, d)
        self.t[i], self.episode_return[i] = 0, 0.0
        self._past[:, i] = 0.0  # no commands left over from the previous episode

    def reset(self):
        """Start new episodes in every environment; returns the observations (N, 17)."""
        for i in range(self.n_envs):
            self._reset(i)
        return self._observe(np.arange(self.n_envs))

    def _state(self, ids):
        """[qpos, qvel] (len(ids), 18) of the environments ids."""
        return np.array([np.concatenate([self.datas[i].qpos, self.datas[i].qvel]) for i in ids])

    def _observe(self, ids, state=None):
        """Observations (len(ids), 17) of the environments ids, with sensor noise where set; always finite."""
        state = self._state(ids) if state is None else state
        obs = np.concatenate([state[:, 1:9], np.clip(state[:, 9:], -10.0, 10.0)], axis=1)  # no x; velocities ±10
        noise = np.array([self.params[i].obs_noise for i in ids])
        if noise.any():
            obs = obs + noise[:, None] * self.rng.normal(size=obs.shape)
        return np.nan_to_num(obs, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

    def _stable(self, d):
        """True while the state in d is finite and MuJoCo has not had to reset it as unstable."""
        bounded = np.abs(d.qpos).max() < 1e9 and np.abs(d.qvel).max() < 1e9  # False for NaN too
        return bounded and not d.warning.number[self._UNSTABLE].any()

    def _advance(self, i, a):
        """frame_skip physics steps of environment i under the command a (6,); returns whether it stayed stable."""
        m, d = self.models[i], self.datas[i]
        if not self._stable(d):  # never hand MuJoCo a broken state: it would print a warning and reset it
            return False
        if self.action_mode == "torque":
            d.ctrl[:] = a  # a fraction of each motor's torque limit
        else:
            d.ctrl[:] = self.STAND + self.ACTION_SCALE * a  # joint targets; the servos run the PD law
        mujoco.mj_step(m, d, self.frame_skip)  # the control is held for the control step
        return self._stable(d)

    def x_position(self):
        """Forward position x (m) of every torso, (N,)."""
        return np.array([d.qpos[0] for d in self.datas])

    def _healthy(self, state):
        """(N,) True where the torso's height and pitch are inside the healthy range (False for NaN)."""
        z, pitch = state[:, 1], state[:, 2]
        return (z > self.HEALTHY_Z[0]) & (z < self.HEALTHY_Z[1]) & (np.abs(pitch) < self.HEALTHY_PITCH)

    def step(self, action):
        """Advance every environment by one control step; returns (obs, reward, terminated, truncated, info)."""
        # 1. Clean the commands: NaN pushes nothing, everything is clipped to [-1, 1].
        a = np.asarray(action, dtype=np.float64).reshape(self.n_envs, self.act_dim)
        a = np.clip(np.nan_to_num(a, nan=0.0), -1.0, 1.0)
        # 2. What each motor receives now: the command sent `delay` control steps ago.
        self._past = np.concatenate([a[None], self._past[:-1]])
        applied = self._past[self.delay, np.arange(self.n_envs)]
        # 3. Physics, one environment at a time.
        x_before = np.nan_to_num(self.x_position(), nan=0.0, posinf=0.0, neginf=0.0)
        stable = np.array([self._advance(i, applied[i]) for i in range(self.n_envs)])
        state = np.nan_to_num(self._state(range(self.n_envs)), nan=0.0, posinf=0.0, neginf=0.0)
        x_after = state[:, 0]
        # 4. Reward: forward velocity, the alive bonus and the cost of the command.
        healthy = self._healthy(state) & stable
        w = self.reward_weights
        velocity = np.where(stable, x_after - x_before, 0.0) / self.dt
        reward = w["forward"] * velocity + w["alive"] * healthy - w["control"] * (a**2).sum(1)
        reward = np.where(stable, reward, 0.0)  # a broken state earns nothing
        self.t += 1
        self.episode_return += reward
        # 5. Falling terminates; running out of time truncates.
        terminated = ~healthy
        truncated = (self.t >= self.episode_steps) & ~terminated
        obs = self._observe(range(self.n_envs), state)
        info = {"final_obs": obs, "episode_return": self.episode_return.astype(np.float32),
                "episode_length": self.t.copy(), "nonfinite": ~stable, "final_x": x_after}
        # 6. Environments whose episode ended start a new one; their observation is its first.
        ended = np.flatnonzero(terminated | truncated)
        for i in ended:
            self._reset(i)
        if len(ended):
            obs = obs.copy()
            obs[ended] = self._observe(ended)
        return obs, reward.astype(np.float32), terminated, truncated, info

    def randomize(self, ranges, rng):
        """Draw new WalkerParams for every environment, each named parameter uniform in ranges {name: (low, high)}
        ("delay" an integer) from the NumPy generator rng; unnamed ones nominal. Each environment takes its draw
        at its next reset."""
        unknown = set(ranges) - set(DEFAULT_RANGES)
        if unknown:
            raise ValueError(f"unknown parameters {sorted(unknown)}; expected names from {sorted(DEFAULT_RANGES)}")
        if "delay" in ranges and not 0 <= ranges["delay"][0] <= ranges["delay"][1] <= MAX_DELAY:
            raise ValueError(f"delay range must lie within [0, {MAX_DELAY}], not {ranges['delay']}")
        for i in range(self.n_envs):
            draw = {k: int(rng.integers(lo, hi + 1)) if k == "delay" else float(rng.uniform(lo, hi))
                    for k, (lo, hi) in ranges.items()}
            self._pending[i] = WalkerParams(**draw)

    def privileged(self):
        """(N, 4) float32 [mass_scale, friction, motor_scale, delay] of each environment, mapped from
        DEFAULT_RANGES to [-1, 1]."""
        names = ("mass_scale", "friction", "motor_scale", "delay")
        lo, hi = (np.array([DEFAULT_RANGES[k][j] for k in names]) for j in (0, 1))
        raw = np.array([[getattr(p, k) for k in names] for p in self.params], dtype=np.float64)
        return ((raw - (lo + hi) / 2) / ((hi - lo) / 2)).astype(np.float32)

    def render(self, index=0, width=480, height=360):
        """(height, width, 3) uint8 image of environment `index` from the tracking camera."""
        return render(self.models[index], self.datas[index], "track", width, height)  # r101.viz.render


class TorchEnv:
    """A NumPy vectorised environment seen through tensors on `device`: float32 for real numbers, bool and int64
    kept. Other attributes (x_position, render, randomize, params, ...) are the wrapped environment's."""

    def __init__(self, env, device):
        self.env, self.device = env, torch.device(device)
        self.n_envs, self.obs_dim, self.act_dim = env.n_envs, env.obs_dim, env.act_dim

    def _tensor(self, x):
        """x as a tensor on the device; real numbers as float32 (no float64 on a device: MPS has none)."""
        x = torch.as_tensor(np.asarray(x))
        return (x.float() if x.is_floating_point() else x).to(self.device)

    def reset(self):
        """First observations (N, obs_dim) of new episodes in every environment."""
        return self._tensor(self.env.reset())

    def step(self, action):
        """The wrapped step with tensors in and out; info's arrays become tensors too."""
        a = action.detach().cpu().numpy() if isinstance(action, torch.Tensor) else np.asarray(action)
        obs, reward, terminated, truncated, info = self.env.step(a)
        info = {k: self._tensor(v) for k, v in info.items()}
        return self._tensor(obs), self._tensor(reward), self._tensor(terminated), self._tensor(truncated), info

    def privileged(self):
        """The wrapped environment's privileged() as a float32 tensor on the device."""
        return self._tensor(self.env.privileged())

    def __getattr__(self, name):
        if name == "env":  # not yet set (e.g. while unpickling): avoid recursing
            raise AttributeError(name)
        return getattr(self.env, name)


def make_walker(config, n_envs, seed=0, params=None):
    """A VecWalker built from a checkpoint's config (action_mode, reward_weights, frame_skip, episode_steps)."""
    return VecWalker(n_envs, params=params, frame_skip=config.get("frame_skip", 4),
                     episode_steps=config.get("episode_steps", 1000), reward_weights=config.get("reward_weights"),
                     action_mode=config.get("action_mode", "torque"), seed=seed)
