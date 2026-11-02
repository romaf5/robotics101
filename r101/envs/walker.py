"""A planar two-legged walker in MuJoCo, many copies stepped in one process: the robot of Parts 14, 15 and 21."""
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
# record_gait and gait_measures turn a policy's episodes into numbers about its gait: speed, the share of time
# in flight and on each foot, each foot's step length, how far each foot reaches ahead of the hip, how closely
# each leg repeats the other half a gait cycle later, torso pitch, cost of transport, falls.
#
# Pasting into a notebook: WalkerParams, VecWalker, TorchEnv, record_gait and gait_measures need only np, torch,
# mujoco, dataclass and field from the setup cell, viz_render (the setup cell's render from r101.viz, under a name
# that VecWalker.render does not shadow), and WALKER_XML, MAX_DELAY and DEFAULT_RANGES from this module.
# ---------------------------------------------------------------------------------------------------------------
import hashlib
from dataclasses import dataclass

import numpy as np
import torch

from r101.viz import render as viz_render  # importing r101.viz first chooses the MuJoCo GL backend
import mujoco

from r101.robots import ASSETS

__all__ = ["WALKER_XML", "MAX_DELAY", "DEFAULT_RANGES", "WalkerParams", "VecWalker", "TorchEnv", "make_walker",
           "record_gait", "gait_measures"]

WALKER_XML = ASSETS / "walker2d.xml"
MAX_DELAY = 4  # control steps

# Ranges for domain randomisation: each environment draws every parameter uniformly from (low, high). They are what
# this walk can be asked to survive: the heavy, slippery, weak corner of wider ranges (mass ×1.3, friction 0.5, motors
# ×0.8) fells every policy trained here, and near this range's own such corner (×1.15, 0.75, ×0.9) the randomised
# policy still falls in about half of its episodes (Part 15's table, tools/train/README.md).
DEFAULT_RANGES = {
    "mass_scale": (0.85, 1.15),  # every body's mass and inertia times this (dimensionless): ±15 %
    "friction": (0.7, 1.3),      # sliding friction coefficient of floor and feet (dimensionless; nominal 1.0)
    "motor_scale": (0.9, 1.1),   # the torque each motor gives per unit of command, times this: ±10 %
    "delay": (0, 2),             # control steps (8 ms each at frame_skip 4) between a command and the motor
    "obs_noise": (0.0, 0.02),    # standard deviation of Gaussian noise on every observation entry (rad, m, rad/s)
}


@dataclass(frozen=True)
class WalkerParams:
    """Physical parameters of one walker: mass and motor scales, floor friction, action delay, sensor noise."""

    mass_scale: float = 1.0   # every body's mass and inertia times this
    friction: float = 1.0     # sliding friction coefficient of floor and robot
    motor_scale: float = 1.0  # every motor's torque times this (per unit of command, or of the PD law in PD mode)
    delay: int = 0            # control steps between sending a command and the motor applying it
    obs_noise: float = 0.0    # standard deviation of Gaussian noise added to each observation entry

    @staticmethod
    def sample(rng, ranges=None):
        """WalkerParams with every parameter named in ranges ({name: (low, high)}; DEFAULT_RANGES by default: mass
        ×0.85 to ×1.15, friction 0.7 to 1.3, motors ×0.9 to ×1.1, delay 0 to 2 steps, sensor noise 0 to 0.02)
        drawn uniformly with the NumPy generator rng ("delay" an integer, both ends included); the others
        nominal."""
        ranges = DEFAULT_RANGES if ranges is None else ranges
        if set(ranges) - set(DEFAULT_RANGES):
            raise ValueError(f"unknown parameters {sorted(set(ranges) - set(DEFAULT_RANGES))}; expected names from "
                             f"{sorted(DEFAULT_RANGES)}")
        if "delay" in ranges and not 0 <= ranges["delay"][0] <= ranges["delay"][1] <= MAX_DELAY:
            raise ValueError(f"delay range must lie within [0, {MAX_DELAY}], not {ranges['delay']}")
        return WalkerParams(**{k: int(rng.integers(lo, hi + 1)) if k == "delay" else float(rng.uniform(lo, hi))
                               for k, (lo, hi) in ranges.items()})


class VecWalker:
    """n_envs planar walkers stepped together, each with its own WalkerParams.

    Observation (N, obs_dim), float32, where obs_dim is an attribute of each environment (not of the class): 19
    with the gait clock (the default), 17 without it. The numbers: qpos without the forward position x, that is
    [torso height z (m), torso pitch (rad, positive = leaning forward: the top of the torso ahead of the hips),
    right hip, knee, ankle, left hip, knee, ankle (rad)], then all nine velocities [ẋ, ż, pitch rate, six joint
    rates] clipped to ±10 (m/s, rad/s); plus N(0, obs_noise²) noise per entry; then the gait clock, sin and cos of
    2π · phase, where the phase runs from 0 to 1 once per gait_period (0.8 s): a metronome the policy can step in
    time with, and the reward's "clock" term asks it to (the right foot stands in the first half of each cycle, the
    left in the second; see reward()). Without it the policies trained here hopped on one leg: nothing in a
    speed-and-effort reward tells the two legs to take turns. Each episode starts at a random phase; the clock gets
    no noise. gait_period=None removes the clock (17 numbers; the clock weight must then be 0).
    mirror_obs and mirror_action map observations and actions to those of the mirror-image walker (legs swapped,
    clock half a period on), for the symmetry loss of ppo_train(mirror=...): trained with this reward alone, the
    walks limped on every seed tried, one leg stepping far and the other barely.
    Action (N, 6) in [-1, 1] (larger values are clipped, NaN means 0), for [right hip, knee, ankle, left ...]:
      action_mode="torque": the motor torque as a fraction of its limit, TORQUE_LIMIT · motor_scale, held for the
        control step;
      action_mode="pd": a joint-angle target PD_CENTRE + ACTION_SCALE · a (rad), tracked by the PD law
        τ = motor_scale · clip(KP · (target − q) − KD · q̇, ±TORQUE_LIMIT), which the actuators (turned into servos
        by _make_servos) evaluate at every physics step (500 Hz) with the target held for the control step.
        PD_CENTRE, the target for a = 0, is a slight crouch with the feet flat and the ankles under the hips (legged
        robots' "default joint angles"); ACTION_SCALE keeps every target inside the joint's range. The integrator
        (implicitfast) treats the servo's damping term −KD · q̇ implicitly, which keeps it stable at this time step:
        a Python loop applying the same law explicitly agrees to within about 1e-2 rad over a few control steps.
    A control step is frame_skip physics steps of 2 ms (8 ms, 125 Hz, at the default 4); the command reaches the
    motors `delay` control steps after it is sent.
    Reward per step: see reward(); its weights are reward_weights (defaults REWARD_WEIGHTS; a dictionary passed in
    overrides the names it gives) and it asks for command_speed (m/s) of forward speed. After each step,
    last_terms holds every weighted term (N,).
    Healthy: torso height in HEALTHY_Z (m) and |pitch| < HEALTHY_PITCH (rad); the episode terminates when that
    fails, and is truncated after episode_steps control steps (1000: 8 s).
    Start: the standing pose STAND (torso centre 1.2 m up, straight legs, feet flat on the floor) with every
    position and velocity perturbed uniformly by up to ±INIT_NOISE (m, rad, m/s or rad/s). Each environment draws
    its start states and its sensor noise from generators of its own.
    A state that is no longer finite (or that MuJoCo had to reset as unstable) terminates with reward 0 and zeros in
    its final observation, and is flagged in info["nonfinite"] (N,).
    info also holds "episode_return" and "episode_length" (valid where an episode ended) and "final_x", each
    environment's torso x at the end of the step, before any reset.
    """

    act_dim = 6
    HEALTHY_Z = (0.8, 2.0)  # m, torso centre
    HEALTHY_PITCH = 1.0  # rad
    INIT_NOISE = 0.01
    STAND = np.zeros(6)  # rad: the start pose of the six joints (straight legs, flat feet)
    TORQUE_LIMIT = np.array([100.0, 100.0, 50.0, 100.0, 100.0, 50.0])  # N m: the motors' gears in walker2d.xml
    PD_CENTRE = np.array([-0.2, 0.4, -0.2, -0.2, 0.4, -0.2])  # rad: the PD target for a = 0 (hip, knee, ankle)
    ACTION_SCALE = np.array([0.7, 0.48, 0.58, 0.7, 0.48, 0.58])  # rad per unit of action in PD mode: targets from
    #                     hip -0.9 to 0.5, knee -0.08 to 0.88, ankle -0.78 to 0.38, each inside its joint's range
    KP = np.array([200.0, 200.0, 150.0, 200.0, 200.0, 150.0])  # N m / rad
    KD = np.array([10.0, 10.0, 5.0, 10.0, 10.0, 5.0])  # N m s / rad
    REWARD_WEIGHTS = {"forward": 0.0, "speed": 2.0, "alive": 0.5, "effort": 0.1, "flight": 0.5, "upright": 5.0,
                      "clock": 1.0}  # the walking specification; {"forward": 1.0, others 0} is velocity-only
    SPEED_TOLERANCE = 0.4  # m/s: how far from the commanded speed the speed term has fallen to 1/e of its best
    _UNSTABLE = [int(w) for w in (mujoco.mjtWarning.mjWARN_BADQPOS, mujoco.mjtWarning.mjWARN_BADQVEL,
                                   mujoco.mjtWarning.mjWARN_BADQACC)]  # MuJoCo resets a state it finds unstable

    def __init__(self, n_envs, params=None, frame_skip=4, episode_steps=1000, reward_weights=None,
                 action_mode="torque", command_speed=1.2, gait_period=0.8, seed=0):
        if action_mode not in ("torque", "pd"):
            raise ValueError(f"action_mode must be 'torque' or 'pd', not {action_mode!r}")
        if set(reward_weights or {}) - set(self.REWARD_WEIGHTS):
            raise ValueError(f"reward_weights names must be among {sorted(self.REWARD_WEIGHTS)}, "
                             f"not {sorted(reward_weights)}")
        self.reward_weights = {**self.REWARD_WEIGHTS, **(reward_weights or {})}
        if self.reward_weights["clock"] and gait_period is None:
            raise ValueError("the clock reward needs a gait clock: pass gait_period")
        self.n_envs, self.frame_skip, self.episode_steps = n_envs, frame_skip, episode_steps
        self.action_mode, self.command_speed, self.gait_period = action_mode, command_speed, gait_period
        self.obs_dim = 17 if gait_period is None else 19  # the clock's sin and cos, when there is one
        # one generator per environment for its start states and one for its sensor noise
        seeds = np.random.SeedSequence(seed).spawn(2 * n_envs)
        self.start_rngs = [np.random.default_rng(s) for s in seeds[:n_envs]]
        self.noise_rngs = [np.random.default_rng(s) for s in seeds[n_envs:]]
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
        self._feet = [self.models[0].geom(g).id for g in ("right_foot", "left_foot")]
        # episode bookkeeping, the gait clock and the commands still on their way to the motors (row k: sent k
        # steps ago)
        self.t = np.zeros(n_envs, dtype=np.int64)
        self.episode_return = np.zeros(n_envs)
        self.phase = np.zeros(n_envs)
        self._past = np.zeros((MAX_DELAY + 1, n_envs, 6))
        self.last_terms = {}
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
                self._make_servos(m, p.motor_scale)
            else:
                m.actuator_gear[:, 0] *= p.motor_scale  # torque per unit of command
            mujoco.mj_setConst(m, mujoco.MjData(m))  # recompute what the compiler derived from the masses
            self._models[key] = m
        return self._models[key]

    def _make_servos(self, m, scale):
        """Turn the six motors of m into PD servos: control = joint-angle target, joint torque
        scale · clip(KP (target − q) − KD q̇, ±TORQUE_LIMIT), evaluated by MuJoCo at every physics step."""
        m.actuator_gear[:, 0] = 1.0  # the actuator's length and speed are the joint's angle and rate
        m.actuator_biastype[:] = mujoco.mjtBias.mjBIAS_AFFINE  # force = gain · ctrl + b0 + b1 · q + b2 · q̇
        m.actuator_gainprm[:, 0] = scale * self.KP
        m.actuator_biasprm[:, :3] = scale * np.stack([np.zeros(6), -self.KP, -self.KD], axis=1)
        m.actuator_forcelimited[:] = 1
        m.actuator_forcerange[:] = scale * np.stack([-self.TORQUE_LIMIT, self.TORQUE_LIMIT], axis=1)
        m.actuator_ctrlrange[:] = m.jnt_range[3:]  # targets inside the joint range (MuJoCo clips the control)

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
        m, d, rng = self.models[i], self.datas[i], self.start_rngs[i]
        mujoco.mj_resetData(m, d)  # also clears MuJoCo's warning counters
        d.qpos[:] = m.qpos0 + rng.uniform(-self.INIT_NOISE, self.INIT_NOISE, m.nq)
        d.qvel[:] = rng.uniform(-self.INIT_NOISE, self.INIT_NOISE, m.nv)
        mujoco.mj_forward(m, d)
        self.t[i], self.episode_return[i] = 0, 0.0
        self.phase[i] = rng.uniform() if self.gait_period else 0.0
        self._past[:, i] = 0.0  # no commands left over from the previous episode

    def reset(self):
        """Start new episodes in every environment; returns the observations (N, obs_dim)."""
        for i in range(self.n_envs):
            self._reset(i)
        return self._observe(np.arange(self.n_envs))

    def _state(self, ids):
        """[qpos, qvel] (len(ids), 18) of the environments ids."""
        return np.array([np.concatenate([self.datas[i].qpos, self.datas[i].qvel]) for i in ids])

    def _observe(self, ids, state=None):
        """Observations (len(ids), obs_dim) of the environments ids, with sensor noise where set; always finite."""
        state = self._state(ids) if state is None else state
        obs = np.concatenate([state[:, 1:9], np.clip(state[:, 9:], -10.0, 10.0)], axis=1)  # no x; velocities ±10
        for k, i in enumerate(ids):
            if self.params[i].obs_noise:
                obs[k] += self.params[i].obs_noise * self.noise_rngs[i].normal(size=obs.shape[1])
        if self.gait_period:
            angle = 2 * np.pi * self.phase[ids]
            obs = np.concatenate([obs, np.stack([np.sin(angle), np.cos(angle)], axis=1)], axis=1)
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
            d.ctrl[:] = self.PD_CENTRE + self.ACTION_SCALE * a  # joint targets; the servos run the PD law
        mujoco.mj_step(m, d, self.frame_skip)  # the control is held for the control step
        return self._stable(d)

    def x_position(self):
        """Forward position x (m) of every torso, (N,)."""
        return np.array([d.qpos[0] for d in self.datas])

    def foot_contacts(self):
        """(N, 2) bool: whether the [right, left] foot of each walker touches the floor."""
        return np.array([np.isin(self._feet, d.contact.geom[:d.ncon]) for d in self.datas])

    def _healthy(self, state):
        """(N,) True where the torso's height and pitch are inside the healthy range (False for NaN)."""
        z, pitch = state[:, 1], state[:, 2]
        return (z > self.HEALTHY_Z[0]) & (z < self.HEALTHY_Z[1]) & (np.abs(pitch) < self.HEALTHY_PITCH)

    def reward(self, speed, healthy, pitch, torque, contact, phase):
        """Reward (N,) and its weighted terms {name: (N,)}: what the walker is asked to do, one term per line.

        speed (N,): torso forward speed over the step (m/s); healthy (N,) bool; pitch (N,): torso pitch (rad);
        torque (N, 6): joint torques (N m); contact (N, 2) bool: [right, left] foot on the floor; phase (N,):
        the gait clock's phase in [0, 1).
        """
        w, v = self.reward_weights, self.command_speed
        own = np.stack([phase, (phase + 0.5) % 1.0], axis=1)  # (N, 2): each foot's own phase, right then left
        stand, mid_swing = own < 0.5, np.abs(own - 0.75) < 0.15  # its own half [0, 0.5); its swing's middle (0.6, 0.9)
        terms = {
            # go forward: every metre per second pays, without limit (the velocity-only specification)
            "forward": w["forward"] * speed,
            # go at the commanded speed: 1 there, falling off within about SPEED_TOLERANCE either side
            "speed": w["speed"] * np.exp(-(((speed - v) / self.SPEED_TOLERANCE) ** 2)),
            # stay up
            "alive": w["alive"] * healthy,
            # use little torque: the squared torques, each as a fraction of its motor's limit
            "effort": -w["effort"] * ((torque / self.TORQUE_LIMIT) ** 2).sum(axis=1),
            # keep a foot on the ground: no flight phases
            "flight": -w["flight"] * ~contact.any(axis=1),
            # hold the torso upright
            "upright": -w["upright"] * pitch**2,
            # step in time with the clock, each foot on its own (the mean of the two feet): a foot on the floor in
            # its own half of the cycle (the right foot's is the first half, the left's the second) earns 1, and one
            # on the floor in the middle 60 % of the other half, its swing, costs 1. In the tenth of a cycle at
            # either end of its swing a foot on the floor neither earns nor costs: both feet may stand for up to
            # 0.1 cycle (80 ms) either side of each change of foot at no charge, while a double support in the middle
            # of a stance costs the swinging foot's 1
            "clock": w["clock"] * (1.0 * (contact & stand) - (contact & mid_swing)).mean(axis=1),
        }
        return sum(terms.values()), terms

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
        # 4. Reward, from the speed, the joint torques at the end of the step and the feet on the floor.
        healthy = self._healthy(state) & stable
        speed = np.where(stable, x_after - x_before, 0.0) / self.dt
        torque = np.nan_to_num(np.array([d.qfrc_actuator[3:] for d in self.datas]))
        reward, self.last_terms = self.reward(speed, healthy, state[:, 2], torque, self.foot_contacts(), self.phase)
        reward = np.where(stable, reward, 0.0)  # a broken state earns nothing
        self.t += 1
        self.episode_return += reward
        if self.gait_period:
            self.phase = (self.phase + self.dt / self.gait_period) % 1.0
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
        """Draw new WalkerParams for every environment with WalkerParams.sample(rng, ranges): each parameter named
        in ranges {name: (low, high)} uniform, the others nominal. Each environment takes its draw at its next
        reset."""
        for i in range(self.n_envs):
            self._pending[i] = WalkerParams.sample(rng, ranges)

    @staticmethod
    def mirror_obs(obs):
        """The observations (N, 17 or 19; an array or a tensor) of the mirror-image walkers: the two legs' angles and
        rates swapped, and the gait clock half a period on (its sine and cosine negated). The robot is planar, so its
        mirror image is the same robot with its legs relabelled."""
        out = obs[:, [0, 1, 5, 6, 7, 2, 3, 4, 8, 9, 10, 14, 15, 16, 11, 12, 13, 17, 18][:obs.shape[1]]]
        out[:, 17:] = -out[:, 17:]
        return out

    @staticmethod
    def mirror_action(action):
        """The actions (N, 6) of the mirror-image walkers: the legs' commands swapped."""
        return action[:, [3, 4, 5, 0, 1, 2]]

    def privileged(self):
        """(N, 4) float32 [mass_scale, friction, motor_scale, delay] of each environment, mapped linearly so that
        DEFAULT_RANGES spans [-1, 1]; a value outside those ranges lands outside (a delay of 4 steps is 3)."""
        names = ("mass_scale", "friction", "motor_scale", "delay")
        lo, hi = (np.array([DEFAULT_RANGES[k][j] for k in names]) for j in (0, 1))
        raw = np.array([[getattr(p, k) for k in names] for p in self.params], dtype=np.float64)
        return ((raw - (lo + hi) / 2) / ((hi - lo) / 2)).astype(np.float32)

    def render(self, index=0, width=480, height=360):
        """(height, width, 3) uint8 image of environment `index` from the tracking camera."""
        return viz_render(self.models[index], self.datas[index], "track", width, height)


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
    """A VecWalker built from a checkpoint's config: the settings it names among action_mode, reward_weights,
    frame_skip, episode_steps, command_speed and gait_period; VecWalker's own defaults for the others."""
    names = ("action_mode", "reward_weights", "frame_skip", "episode_steps", "command_speed", "gait_period")
    return VecWalker(n_envs, params=params, seed=seed, **{k: config[k] for k in names if k in config})


def record_gait(env, policy, steps=1000):
    """Run policy (observations (N, obs_dim) -> actions (N, 6)) for one episode of at most `steps` control steps in
    each of the N walkers of env (a VecWalker), and record after every step, as arrays (steps, N, ...):
    alive (the episode is still running), contact ([right, left] foot on the floor), x and pitch of the torso (m,
    rad), hip_x and hip_height (the hip joint's position, m), foot_x and foot_z (each foot's centre x and lowest
    point's height, m), joints (the six joint angles, right hip, knee, ankle, then left, rad), power (Σ|τ q̇| over
    the joints, W), torque (τ / TORQUE_LIMIT), action and reward; plus fell (N,), dt (s) and mass (N,) (kg)."""
    names = ("alive", "contact", "x", "pitch", "hip_x", "hip_height", "foot_x", "foot_z", "joints", "power",
             "torque", "action", "reward")
    rec = {k: [] for k in names}
    m = env.models[0]
    hip, feet = m.body("right_thigh").id, [m.geom(g).id for g in ("right_foot", "left_foot")]
    half, radius = m.geom_size[feet, 1], m.geom_size[feet, 0]  # the foot capsules' half-lengths and radii
    obs, running, fell = env.reset(), np.ones(env.n_envs, bool), np.zeros(env.n_envs, bool)
    mass = np.array([mi.body_subtreemass[1] for mi in env.models])
    for _ in range(steps):
        action = np.clip(np.asarray(policy(obs), dtype=np.float64), -1.0, 1.0)
        obs, reward, terminated, truncated, _ = env.step(action)
        rec["reward"].append(np.where(running, reward, 0.0))
        fell |= running & terminated
        running &= ~(terminated | truncated)  # an ended episode has been reset: record nothing more from it
        q, qd = np.array([d.qpos for d in env.datas]), np.array([d.qvel for d in env.datas])
        tau = np.array([d.qfrc_actuator[3:] for d in env.datas])  # joint torques (N m)
        axis_z = np.array([d.geom_xmat[feet, 6:9][:, 2] for d in env.datas])  # z of each capsule's axis
        rec["alive"].append(running.copy())
        rec["contact"].append(env.foot_contacts())
        rec["x"].append(q[:, 0])
        rec["pitch"].append(q[:, 2])
        rec["hip_x"].append(np.array([d.xpos[hip, 0] for d in env.datas]))
        rec["hip_height"].append(np.array([d.xpos[hip, 2] for d in env.datas]))
        rec["foot_x"].append(np.array([d.geom_xpos[feet, 0] for d in env.datas]))
        rec["foot_z"].append(np.array([d.geom_xpos[feet, 2] for d in env.datas]) - half * np.abs(axis_z) - radius)
        rec["joints"].append(q[:, 3:])
        rec["power"].append(np.abs(tau * qd[:, 3:]).sum(1))
        rec["torque"].append(tau / env.TORQUE_LIMIT)
        rec["action"].append(action)
    rec = {k: np.array(v) for k, v in rec.items()}
    return {**rec, "fell": fell, "dt": env.dt, "mass": mass}


def gait_measures(rec, skip=125, min_air=8):
    """Numbers about a gait from record_gait's record, over the steps after the first `skip` (125: one second) of
    each episode until it ended.
    Time: the shares of flight (no foot down), single_right, single_left and double (both down);
    lr_ratio = single_left / single_right.
    Means: speed (m/s), pitch_abs (|pitch|, rad), hip_height (m; 1.0 standing), effort (Σ (τ / limit)²),
    action_change and torque_change (Σ of squared changes from one step to the next, torque as a fraction of its
    limit). cot: mechanical energy Σ|τ q̇| dt over m g times the distance (dimensionless).
    Steps: a foot stands on the floor in its contacts once gaps shorter than min_air steps are filled (a bounce) and
    touches shorter than min_air are removed (a brush of the floor as it swings); it lands at the first step of
    each stance. step_length_right and
    step_length_left (m): how far a landing foot is ahead of the other foot at touchdown, the mean over that foot's
    landings; step_length is the mean of the two, and step_ratio the shorter over the longer (1: equal steps;
    negative when a foot is put down behind the other). period (s): the median time between two landings of the
    same foot; clearance (m): the highest the lowest point of a foot rises in a swing; reach_right and reach_left
    (m): the farthest a foot gets ahead of the hip in an episode, the mean over episodes (negative: it never passes
    the hip).
    Symmetry in space: mirror_hip, mirror_knee and mirror_ankle (rad): the mean |right joint angle at time t − left
    joint angle at t + period / 2|; zero when the left leg does what the right leg did half a gait cycle before.
    no_fall: the share of episodes that did not fall; return: the mean episode return (all steps)."""
    def mean(v):  # NaN when nothing was measured
        return float(np.mean(v)) if len(v) else float("nan")

    def stance(down):
        """down (T,) bool with its gaps shorter than min_air filled (a foot that bounces as it lands), then its
        touches shorter than min_air removed (a foot that brushes the floor as it swings)."""
        down = down.copy()
        for brief in (False, True):  # first the short gaps, then the short touches
            start = 0
            for t in range(1, len(down) + 1):
                if t == len(down) or down[t] != down[start]:  # a run of equal values ends at t
                    if down[start] == brief and t - start < min_air:
                        down[start:t] = not brief
                    start = t
        return down

    ok = rec["alive"].copy()
    ok[:skip] = False  # (T, N): the steps measured
    pair = ok[1:] & ok[:-1]  # consecutive measured steps, for speeds and changes
    c = rec["contact"]
    right, left = c[..., 0] & ok, c[..., 1] & ok
    n = ok.sum()
    dt, dx = rec["dt"], np.diff(rec["x"], axis=0)
    out = {"flight": ~c.any(-1) & ok, "single_right": right & ~c[..., 1], "single_left": left & ~c[..., 0],
           "double": right & left}
    out = {k: v.sum() / n if n else float("nan") for k, v in out.items()}
    out["lr_ratio"] = out["single_left"] / out["single_right"] if out["single_right"] else float("inf")
    out["speed"] = dx[pair].sum() / (pair.sum() * dt) if pair.any() else float("nan")
    out["pitch_abs"], out["hip_height"] = mean(np.abs(rec["pitch"][ok])), mean(rec["hip_height"][ok])
    out["effort"] = mean((rec["torque"][ok] ** 2).sum(-1))
    out["action_change"] = mean((np.diff(rec["action"], axis=0)[pair] ** 2).sum(-1))
    out["torque_change"] = mean((np.diff(rec["torque"], axis=0)[pair] ** 2).sum(-1))
    distance = (dx * pair * rec["mass"]).sum()  # Σ m · Δx over the measured steps
    out["cot"] = (rec["power"][1:] * pair).sum() * dt / (9.81 * distance) if distance > 0 else float("inf")
    # landings (the first step of each stance), steps, swings and reach, one episode and one foot at a time
    steps, reach, periods, clearances = ([], []), ([], []), [], []
    for i in range(ok.shape[1]):
        measured = np.flatnonzero(ok[:, i])  # the episode's measured steps, one after the other
        if len(measured) == 0:
            continue
        first = measured[0]
        for j in (0, 1):
            down = stance(c[measured, i, j])
            landings = first + np.flatnonzero(down[1:] & ~down[:-1]) + 1
            for t in landings:  # foot j lands at t: how far ahead of the other foot, and how high did it swing?
                steps[j].append(rec["foot_x"][t, i, j] - rec["foot_x"][t, i, 1 - j])
                stood = np.flatnonzero(down[:t - first])  # the steps it stood on before this swing
                lifted = first + (stood[-1] + 1 if len(stood) else 0)
                clearances.append(rec["foot_z"][lifted:t, i, j].max())
            periods += list(np.diff(landings) * dt)
            reach[j].append((rec["foot_x"][measured, i, j] - rec["hip_x"][measured, i]).max())
    out["step_length_right"], out["step_length_left"] = mean(steps[0]), mean(steps[1])
    out["step_length"] = (out["step_length_right"] + out["step_length_left"]) / 2
    shorter, longer = sorted((out["step_length_right"], out["step_length_left"]))
    out["step_ratio"] = shorter / longer if longer > 0 else float("nan")
    out["reach_right"], out["reach_left"] = mean(reach[0]), mean(reach[1])
    out["period"], out["clearance"] = float(np.median(periods)) if periods else float("nan"), mean(clearances)
    # mirror error: each right-leg joint against the same left-leg joint half a period later
    T, q = len(ok), rec["joints"]
    half = int(round(out["period"] / 2 / dt)) if periods else T  # control steps (no landings: nothing to compare)
    both = ok[:T - half] & ok[half:]  # t and t + half both measured
    for k, joint in enumerate(("hip", "knee", "ankle")):
        out[f"mirror_{joint}"] = mean(np.abs(q[:T - half, :, k] - q[half:, :, 3 + k])[both])
    out["no_fall"] = 1.0 - rec["fell"].mean()
    out["return"] = rec["reward"].sum(0).mean()
    return {k: float(v) for k, v in out.items()}


# ---------------------------------------------------------------------------------------------------------------
# Motion tracking (notebook 5, Part 21): instead of describing a gait with a reward of many terms, show the robot
# one and pay it for following. record_reference turns a walking policy's gait into a reference motion (one gait
# cycle as a function of the clock's phase, played slower); TrackingWalker pays a walker tracking_reward for being
# where the reference is, starts its episodes in the reference's own states at random phases, ends them when the
# pose drifts too far, and draws the reference as a ghost over the walker. load_tracking loads a trained tracking
# policy with the reference it was trained on, and refuses a pair that does not belong together.
#
# Pasting into a notebook: _periodic_interp, record_reference, tracking_reward, TrackingWalker and
# make_tracking_walker need, besides what VecWalker needs, VecWalker itself; TrackingWalker.render imports
# r101.viz.render_with_ghost.
# ---------------------------------------------------------------------------------------------------------------
__all__ += ["record_reference", "tracking_reward", "TrackingWalker", "make_tracking_walker"]


def _periodic_interp(samples, stride, phase):
    """samples (K, D) of one cycle at the phases k / K, read at phase (any shape, in cycles, wrapped into [0, 1)) by
    linear interpolation, (..., D); between the last sample and the next cycle's first, column 0 (the distance x
    since phase 0) runs on to one stride instead of jumping back to 0."""
    K = len(samples)
    after = samples[:1].copy()
    after[0, 0] = stride  # the next cycle's first sample, a stride further on
    extended = np.concatenate([samples, after])
    position = np.mod(np.asarray(phase, dtype=np.float64), 1.0) * K
    k = np.minimum(np.floor(position).astype(np.int64), K - 1)  # (a phase of -1e-20 wraps to exactly 1.0)
    w = (position - k)[..., None]
    return (1.0 - w) * extended[k] + w * extended[k + 1]


def record_reference(policy, steps=1000, slow=1.5, env=None, skip=250):
    """A reference motion for TrackingWalker: the gait of `policy` (observations (N, obs_dim) -> actions (N, 6)) as
    one gait cycle, played `slow` times slower.

    The policy runs for `steps` control steps in each walker of env (a VecWalker with a gait clock; by default 8
    nominal walkers with the default clock, seed 0), and every whole gait cycle after the first `skip` steps (2 s by
    default: the walk has settled) of every walker, up to its first fall or time limit, is read off at the phases
    j / K0 of the clock (K0 = gait_period / dt samples per cycle, by linear interpolation in time) and averaged:
    a walk locked to its clock repeats each cycle closely, and the mean is one smooth cycle (the little by which it
    misses closing on itself is spread evenly over it). That cycle is then resampled at K = gait_period · slow / dt
    phases, one per control step of the slowed motion.

    Returns a dict:
      phase (K,): k / K, the phases of the samples;
      qpos (K, 9): [x, z, pitch, right hip, knee, ankle, left hip, knee, ankle] at each phase, x being the distance
        (m) travelled since phase 0, z the torso height (m), the rest in rad;
      qvel (K, 9): their rates (m/s, rad/s), divided by slow;
      joints (K, 6), height (K,), pitch (K,) and speed (K,): the same numbers by name (speed = qvel[:, 0], the
        torso's forward speed);
      period (s): the slowed cycle's duration, source_period · slow; source_period (s): the clock's period in env;
      slow; dt (s): the control step; stride (m): the distance covered in one cycle, the same at any speed of
      playing; cycles: the number of cycles averaged.
    Playing slower keeps every pose at its phase and divides every rate by slow. The slowed motion is then the same
    sequence of poses, not a motion recorded from a slower walker: its velocities are 1/slow and its accelerations
    1/slow² of the original's, while gravity stays as it was, and the tracking policy has to find the torques that
    produce it. A walk with a foot always on the floor can be slowed when the motors can hold the body up against
    gravity through the longer stance. walker_nominal's walk at slow = 1.5 can: the tracking policy follows it with
    no motor at its limit, though with more torque than walker_nominal spends on its own walk (peak hip torque about
    0.9 of the limit against 0.3; effort, gait_measures' Σ (τ / limit)², 0.46 against 0.26). A flight phase played
    slower is not possible at all: it would ask the robot to stay in the air longer than gravity allows.
    """
    env = VecWalker(8, seed=0) if env is None else env
    if not env.gait_period:
        raise ValueError("record_reference needs a walker with a gait clock: the reference's phase is the clock's")
    obs = env.reset()
    phase0, rate = env.phase.copy(), env.dt / env.gait_period  # the clock advances by rate each step
    ended_at = np.full(env.n_envs, steps)  # the step at which each walker's first episode ended
    states = []
    for t in range(steps):
        obs, _, terminated, truncated, _ = env.step(np.clip(np.asarray(policy(obs), dtype=np.float64), -1.0, 1.0))
        ended_at = np.where((terminated | truncated) & (ended_at == steps), t, ended_at)
        states.append(env._state(range(env.n_envs)))  # [qpos, qvel] after step t (a new episode where one ended)
    states = np.array(states)  # (steps, N, 18)
    K0 = int(round(env.gait_period / env.dt))
    cycles = []
    for i in range(env.n_envs):
        n = ended_at[i]  # rows 0 .. n - 1 belong to the first episode
        if n <= skip:
            continue
        u = phase0[i] + rate * (np.arange(n) + 1)  # the unwrapped phase each row reached
        first, last = np.ceil(u[skip]), np.floor(u[n - 1])  # whole cycles only
        C = int(last - first)
        if C < 1:
            continue
        grid = first + np.arange(C * K0 + 1) / K0
        s = np.stack([np.interp(grid, u[:n], states[:n, i, j]) for j in range(18)], axis=1)
        c = s[np.arange(C)[:, None] * K0 + np.arange(K0 + 1)]  # (C, K0 + 1, 18): each with the next one's start
        c[..., 0] -= c[:, :1, 0]  # x since each cycle's start
        cycles.append(c)
    if not cycles:
        raise ValueError(f"no walker completed a whole gait cycle after the first {skip} steps without falling")
    mean = np.concatenate(cycles).mean(axis=0)  # (K0 + 1, 18); its last row is the mean start of the next cycle
    stride = float(mean[K0, 0])
    # The cycles vary a little, so their mean ends a little away from where it starts: spread that gap evenly over
    # the cycle (a few mm or mrad), and the cycle closes on itself.
    gap = mean[K0] - mean[0]
    gap[0] = 0.0  # x ends a stride on, as it should
    mean = mean[:K0] - gap * (np.arange(K0) / K0)[:, None]
    K = int(round(env.gait_period * slow / env.dt))
    phase = np.arange(K) / K
    state = _periodic_interp(mean, stride, phase)
    qpos, qvel = state[:, :9], state[:, 9:] / slow
    return {"phase": phase, "qpos": qpos, "qvel": qvel, "joints": qpos[:, 3:], "height": qpos[:, 1],
            "pitch": qpos[:, 2], "speed": qvel[:, 0], "period": env.gait_period * slow,
            "source_period": env.gait_period, "slow": slow, "dt": env.dt, "stride": stride,
            "cycles": int(sum(len(c) for c in cycles))}


def tracking_reward(q, q_ref, v, v_ref, z, z_ref, q_dot, q_dot_ref):
    """The tracking reward (N,) and its weighted terms {name: (N,)}: how closely each walker is where the reference
    motion is. Each term is its weight times exp(−scale · squared error): exactly its weight with no error, smaller
    the larger the error, and never negative. The sum lies in [0, 1] and is 1 only for a perfect match; since every
    step earns something, ending an episode early never pays.
    q, q_ref (N, 7): the torso's pitch and the six joint angles (rad), the walker's and the reference's (the pitch is
    the pose of the body the legs hang from); v, v_ref (N,): forward speed (m/s); z, z_ref (N,): torso height (m);
    q_dot, q_dot_ref (N, 7): the rates of q (rad/s)."""
    terms = {
        # the pose, most of the reward: halved by 0.35 rad² of squared error (0.22 rad on each of the seven angles)
        "pose": 0.6 * np.exp(-2.0 * ((q - q_ref) ** 2).sum(-1)),
        # the forward speed: halved 0.26 m/s off
        "speed": 0.2 * np.exp(-10.0 * (v - v_ref) ** 2),
        # the torso height: halved 0.13 m off
        "height": 0.1 * np.exp(-40.0 * (z - z_ref) ** 2),
        # the angles' rates: halved by 6.9 (rad/s)² of squared error (1 rad/s on each of the seven)
        "rates": 0.1 * np.exp(-0.1 * ((q_dot - q_dot_ref) ** 2).sum(-1)),
    }
    return sum(terms.values()), terms


class TrackingWalker(VecWalker):
    """n_envs planar walkers paid for following a reference motion (record_reference's dict, or the arrays of a
    file it was saved to: 0-d arrays are read as numbers).

    Observation: VecWalker's 19 numbers, with the gait clock driven by the reference: its period is the reference's
    (1.2 s for walker_nominal's walk played 1.5 times slower) and its phase the reference's phase, so the policy
    knows where in the motion it should be. There is no second phase input: the existing clock is that phase. This
    keeps VecWalker.mirror_obs valid (it moves the clock half a period on and swaps the legs, and half a cycle on
    the reference's left leg does what its right leg did) and with it ppo_train's symmetry loss.
    Reward per step: tracking_reward of the state the step reached against the reference at the phase it reached,
    in [0, 1]; VecWalker's walking reward (reward_weights) is not used. last_terms holds the four weighted terms.
    Early termination: besides leaving VecWalker's healthy range, an episode ends (terminated) when the pose error
    Σ (q − q_ref)² over the pitch and the six joint angles reaches max_pose_error (rad²; 1.0 by default, where the
    pose term has fallen to 0.6 e⁻² = 0.08): the walker has lost the reference and what follows teaches nothing.
    After each step pose_error (N,) holds that error, and lost (N,) is True where an episode ended only because of
    it (the walker was still in the healthy range).
    Reference-state initialisation: each episode starts at a random phase of the reference (uniform over the cycle,
    the clock's own draw), in the reference's state at that phase (positions and velocities, x = 0), every number
    perturbed uniformly by up to ±INIT_NOISE. The policy thus meets every part of the motion from the first episode
    on, instead of learning the cycle from one starting pose.
    render() draws the reference's pose over the walker as a see-through white figure, the ghost.
    """

    MAX_POSE_ERROR = 1.0  # rad²: Σ (q − q_ref)² at which an episode ends

    def __init__(self, n_envs, reference, params=None, frame_skip=4, episode_steps=1000, action_mode="torque",
                 max_pose_error=MAX_POSE_ERROR, seed=0):
        self.reference = {k: np.asarray(v).item() if np.ndim(v) == 0 else np.asarray(v) for k, v in reference.items()}
        self._samples = np.concatenate([self.reference["qpos"], self.reference["qvel"]], axis=1)  # (K, 18)
        self.max_pose_error = max_pose_error
        self.pose_error, self.lost = np.zeros(n_envs), np.zeros(n_envs, bool)
        super().__init__(n_envs, params=params, frame_skip=frame_skip, episode_steps=episode_steps,
                         action_mode=action_mode, gait_period=self.reference["period"], seed=seed)
        self.reward_weights = None  # VecWalker's walking reward is replaced: see reward()

    def reference_state(self, phase):
        """[qpos, qvel] (..., 18) of the reference at phase (a number or an array, in cycles), linearly interpolated
        between its samples; qpos[0] is the distance x travelled since phase 0."""
        return _periodic_interp(self._samples, self.reference["stride"], phase)

    def reference_pose(self, phase):
        """qpos (9,) of the reference at a phase, or (N, 9) at an array of N phases: the pose to draw as a ghost."""
        return self.reference_state(phase)[..., :9]

    def _reached(self, phase):
        """The clock's phase one control step after phase (as VecWalker.step advances it)."""
        return (phase + self.dt / self.gait_period) % 1.0

    def _reset(self, i):
        """VecWalker's reset of environment i (new parameters if drawn, bookkeeping, a random phase of the clock),
        then reference-state initialisation: the reference's state at that phase, with a little noise."""
        super()._reset(i)
        m, d, rng = self.models[i], self.datas[i], self.start_rngs[i]
        start = self.reference_state(self.phase[i])
        start[0] = 0.0  # every episode starts at x = 0
        d.qpos[:] = start[:9] + rng.uniform(-self.INIT_NOISE, self.INIT_NOISE, m.nq)
        d.qvel[:] = start[9:] + rng.uniform(-self.INIT_NOISE, self.INIT_NOISE, m.nv)
        mujoco.mj_forward(m, d)

    def _healthy(self, state):
        """VecWalker's healthy range, and the pose within max_pose_error of the reference's at the phase reached;
        sets pose_error and lost."""
        reference = self.reference_state(self._reached(self.phase))
        self.pose_error = ((state[:, 2:9] - reference[:, 2:9]) ** 2).sum(axis=1)
        healthy = super()._healthy(state)
        self.lost = healthy & (self.pose_error >= self.max_pose_error)
        return healthy & ~self.lost

    def reward(self, speed, healthy, pitch, torque, contact, phase):
        """Reward (N,) and its weighted terms: tracking_reward of the state each walker reached against the reference
        at the phase it reached. VecWalker.step passes the forward speed over the step and the clock's phase at the
        step's start; the walking reward's other inputs (healthy, pitch, torque, contact) are not used."""
        ref = self.reference_state(self._reached(phase))
        state = np.nan_to_num(self._state(range(self.n_envs)), nan=0.0, posinf=0.0, neginf=0.0)
        return tracking_reward(state[:, 2:9], ref[:, 2:9], speed, ref[:, 9], state[:, 1], ref[:, 1],
                               state[:, 11:18], ref[:, 11:18])

    def render(self, index=0, width=480, height=360, ghost=True):
        """(height, width, 3) uint8 image of walker `index` from the tracking camera. With ghost, the reference's
        pose at the walker's phase is drawn in front of the walker as a see-through white figure
        (r101.viz.render_with_ghost), with its torso at the walker's own forward position, so that it shows errors
        of pose, not of position: where the two coincide the walker shows through the ghost, paler, and where they
        differ the ghost's limbs show on their own, where the walker's should be."""
        if not ghost:
            return super().render(index, width, height)
        from r101.viz import render_with_ghost  # (the module's own imports give only render)
        m, d = self.models[index], self.datas[index]
        g = mujoco.MjData(m)
        g.qpos[:] = self.reference_pose(self.phase[index])
        g.qpos[0] = d.qpos[0]
        mujoco.mj_kinematics(m, g)
        return render_with_ghost(m, d, g, "track", width, height)


def make_tracking_walker(config, reference, n_envs, seed=0, params=None):
    """A TrackingWalker built from a checkpoint's config and its reference: the settings the config names among
    action_mode, frame_skip, episode_steps and max_pose_error; TrackingWalker's own defaults for the others."""
    names = ("action_mode", "frame_skip", "episode_steps", "max_pose_error")
    return TrackingWalker(n_envs, reference, params=params, seed=seed, **{k: config[k] for k in names if k in config})


__all__ += ["reference_fingerprint", "load_tracking"]


def reference_fingerprint(reference):
    """A short hash of a reference motion's samples (its qpos and qvel): which exact motion a policy was trained to
    track. tools/train/nb5_walker.py stores it with the policy (config["reference_fingerprint"]) and with the
    reference (metrics["fingerprint"])."""
    h = hashlib.sha256()
    for k in ("qpos", "qvel"):
        h.update(np.ascontiguousarray(reference[k], dtype=np.float64).tobytes())
    return h.hexdigest()[:16]


def load_tracking(name="walker_track.pt", reference="walker_reference.npz", device="cpu"):
    """(model, obs_norm, config, metrics, reference): the tracking policy checkpoints/<name> as hub.load_ppo gives
    it, and the reference motion checkpoints/<reference> as the dict TrackingWalker and make_tracking_walker take
    (its single numbers, such as period and stride, as Python numbers).

    The two are refused unless they belong together: the policy's config["reference_fingerprint"] must be the
    fingerprint of the reference's own samples. A policy follows only the motion it was trained on, and a learner
    who records a new reference or retrains the policy and writes only one of the two files would otherwise get a
    mismatched pair without a word. A missing or damaged file raises r101.learn.hub's error, which names the
    command that rebuilds it."""
    from r101.learn import hub
    model, obs_norm, config, metrics = hub.load_ppo(name, device=device)
    arrays, _, _ = hub.load_demos(reference)
    motion = {k: v.item() if v.ndim == 0 else v for k, v in arrays.items()}
    printed = reference_fingerprint(motion)
    if config.get("reference_fingerprint") != printed:
        raise ValueError(
            f"checkpoints/{name} was trained to track another motion than checkpoints/{reference} holds (its "
            f"reference_fingerprint is {config.get('reference_fingerprint')!r}, the reference's samples give "
            f"{printed!r}): a policy follows only the motion it was trained on. Restore both files, or rebuild both "
            f"with `{hub.rebuild_command(name)}`")
    return model, obs_norm, config, metrics, motion
