import pytest
import torch

from r101.envs.cartpole import BatchedCartPole
from r101.learn.adapt import (Estimator, History, Redrawn, Student, load_student, ppo_policy, save_student,
                              train_student, upright_rate)
from r101.learn.ppo import ActorCritic, RunningNorm

DEVICES = ["cpu"] + [d for d, ok in (("cuda", torch.cuda.is_available()), ("mps", torch.backends.mps.is_available()))
                     if ok]
RANGES = {"l": (0.3, 0.9), "gain": (0.6, 1.2), "delay": (0, 2)}


def random_teacher(seed=0):
    """An untrained teacher (observation and the 5 privileged numbers in) and a normaliser fitted to real states."""
    torch.manual_seed(seed)
    teacher, norm, env = ActorCritic(5 + 5, 1), RunningNorm(5), BatchedCartPole(64, seed=seed)
    with torch.no_grad():
        teacher.actor[-1].weight *= 100  # firm pushes that depend on the state: the history then shows the physics
    obs = env.reset()
    for _ in range(50):
        norm.update(obs)
        obs = env.step(torch.rand(64, 1) * 2 - 1)[0]
    return teacher, norm


def test_history_keeps_the_last_pairs_newest_last_and_resets_per_environment():
    h = History(3, horizon=4, obs_dim=2, act_dim=1)
    assert h.data.shape == (3, 4, 3) and h.data.abs().sum() == 0  # nothing seen yet: zeros
    for t in range(1, 6):
        h.push(torch.full((3, 2), float(t)), torch.full((3, 1), -float(t)))
    assert h.data[:, :, 0].tolist() == [[2.0, 3.0, 4.0, 5.0]] * 3  # pushes 2..5 kept, 1 dropped, oldest first
    assert h.data[0, -1].tolist() == [5.0, 5.0, -5.0]  # a row is [observation, action]
    h.reset(torch.tensor([False, True, False]))
    assert h.data[1].abs().sum() == 0 and h.data[0, -1, 0] == 5.0 and h.data[2, -1, 0] == 5.0
    h.reset()
    assert h.data.abs().sum() == 0


def test_estimator_maps_a_history_to_one_estimate_per_environment():
    est = Estimator(obs_dim=5, act_dim=1, horizon=16, out_dim=5)
    assert est(torch.randn(7, 16, 6)).shape == (7, 5)
    assert est.config == {"obs_dim": 5, "act_dim": 1, "horizon": 16, "out_dim": 5, "hidden": [256, 256]}


def test_student_acts_through_the_teacher_with_its_estimate_and_remembers_its_history():
    teacher, norm = random_teacher()
    est = Estimator(horizon=4)
    student = Student(teacher, norm, est, n=8)
    env = BatchedCartPole(8, seed=0)
    obs = env.reset()
    action = student(obs, env)
    assert action.shape == (8, 1) and student.estimate.shape == (8, 5)
    # the action is the teacher's mean action at [normalised observation, the student's estimate]
    expected = teacher.act(torch.cat([norm(obs), est(student.history.data)], -1), deterministic=True)[0]
    assert torch.allclose(action, expected.clamp(-1, 1))
    # the newest history row is the observation just seen and the command sent before it (none yet: 0)
    assert torch.allclose(student.history.data[:, -1], torch.cat([norm(obs), torch.zeros(8, 1)], -1))
    obs2 = env.step(action)[0]
    student(obs2, env)
    assert torch.allclose(student.history.data[:, -1], torch.cat([norm(obs2), action.clamp(-1, 1)], -1))
    student.reset()
    assert student.history.data.abs().sum() == 0 and student.last_action.abs().sum() == 0


def test_student_acts_on_the_mean_of_its_guesses_from_full_histories_restarted_per_episode():
    teacher, norm = random_teacher()
    torch.manual_seed(1)
    est = Estimator(horizon=4)
    env = BatchedCartPole(3, seed=0)
    student, raw = Student(teacher, norm, est, n=3), Student(teacher, norm, est, n=3, average=False)
    obs, guesses = env.reset(), []
    for t in range(1, 8):
        action = student(obs, env)
        raw(obs, env)
        guesses.append(student.guess)
        assert torch.equal(raw.estimate, raw.guess)  # without averaging: the latest guess
        # until the history holds 4 steps, the latest guess; from then on, the mean of the guesses made since
        expected_estimate = student.guess if t < 4 else torch.stack(guesses[3:]).mean(0)
        assert torch.allclose(student.estimate, expected_estimate, atol=1e-6)
        expected = teacher.act(torch.cat([norm(obs), student.estimate], -1), deterministic=True)[0].clamp(-1, 1)
        assert torch.allclose(action, expected)
        obs = env.step(action)[0]
    student.reset(torch.tensor([False, True, False]))  # environment 1 starts a new episode
    student(obs, env)
    guesses.append(student.guess)
    assert torch.allclose(student.estimate[1], student.guess[1])  # it starts again from its latest guess
    assert torch.allclose(student.estimate[0], torch.stack(guesses[3:])[:, 0].mean(0), atol=1e-6)  # the others go on


class Pumper:
    """A stand-in teacher that pushes with the pole's swing: rich motion whose response shows gain, length and delay."""

    def to(self, device):
        return self

    def act(self, x, deterministic=True):
        return torch.tanh(3 * x[:, 4:5]), None, None


def test_train_student_regression_error_falls():
    env = BatchedCartPole(64, seed=0, episode_steps=60)
    est, log = train_student(env, Pumper(), RunningNorm(5), RANGES, iterations=16, horizon=8,
                             steps_per_iteration=16, seed=0)
    assert isinstance(est, Estimator) and len(log["loss"]) == 16 and len(log["error"]) == 16
    assert len(log["error"][0]) == 5  # the error of each privileged quantity, on fresh data, before fitting it
    print("loss by iteration:", [round(x, 3) for x in log["loss"]], "errors:", log["error"][0], log["error"][-1])
    assert sum(log["loss"][-3:]) / 3 < 0.6 * log["loss"][0]
    # the delay (0, 1 or 2 steps: -1, 0 or 1 scaled) is read off the history: well below the best constant guess
    constant_guess = (2 / 3) ** 0.5
    assert log["error"][-1][4] < 0.6 * constant_guess


def test_train_student_aggregates_every_iteration_and_returns_the_best_validated_iterate():
    env = BatchedCartPole(16, seed=0, episode_steps=20)
    scores, states = iter([0.2, 0.9, 0.5, 0.9, 0.1, 0.3]), []

    def validate(estimator):  # a stand-in for a run on held-out physics
        states.append({k: v.clone() for k, v in estimator.state_dict().items()})
        return next(scores)

    est, log = train_student(env, Pumper(), RunningNorm(5), RANGES, iterations=6, horizon=4, keep=100,
                             steps_per_iteration=3, validate=validate, validate_every=1, seed=0)
    assert log["samples"] == [100, 200, 300, 400, 500, 600]  # DAgger: the data of all iterations so far
    assert log["valid"] == [0.2, 0.9, 0.5, 0.9, 0.1, 0.3]
    best = states[3]  # the best score, the later of a tie: trained on more data
    assert all(torch.equal(v, best[k]) for k, v in est.state_dict().items())
    assert log["best"] == 4  # the iteration it came from, counted from 1


def test_redrawn_physics_change_at_every_new_episode_and_only_there():
    env = Redrawn(BatchedCartPole(8, seed=0, episode_steps=5), RANGES)
    assert (env.n, env.obs_dim, env.act_dim, env.episode_steps) == (8, 5, 1, 5)  # the cart-pole's own attributes
    obs = env.reset()  # a reset draws physics too
    first = {k: env.params[k].clone() for k in ("l", "gain")} | {"delay": env.delay.clone()}
    assert (first["l"] >= 0.3).all() and (first["l"] <= 0.9).all() and first["l"].unique().numel() == 8
    assert torch.equal(env.params["mp"], torch.full((8,), 0.1))  # parameters not in ranges stay nominal
    for t in range(4):
        obs, _, terminated, truncated, info = env.step(torch.zeros(8, 1))
        assert not (terminated | truncated).any() and torch.equal(env.params["l"], first["l"])  # fixed in an episode
    obs, _, terminated, truncated, info = env.step(torch.zeros(8, 1))
    assert truncated.all() and not torch.equal(env.params["l"], first["l"])  # new episodes, new physics
    assert ((env.params["gain"] >= 0.6) & (env.params["gain"] <= 1.2)).all() and env.privileged().shape == (8, 5)


def test_upright_rate_counts_poles_held_upright_at_the_end_without_failing():
    class Pole:  # a fake vectorised environment whose poles stay where they start; environment 0 fails at step 5
        n, episode_steps = 4, 20
        angles = torch.tensor([0.0, 0.1, 0.3, -0.15])

        def reset(self):
            self.t = 0
            return self.obs()

        def obs(self):
            a = self.angles
            return torch.stack([torch.zeros(4), a.cos(), a.sin(), torch.zeros(4), torch.zeros(4)], -1)

        def step(self, action):
            self.t += 1
            terminated = torch.tensor([self.t == 5, False, False, False])
            truncated = torch.full((4,), self.t >= self.episode_steps) & ~terminated
            return self.obs(), torch.zeros(4), terminated, truncated, {"final_obs": self.obs()}

    calls = []
    policy = lambda obs, env: calls.append(1) or torch.zeros(4, 1)
    assert upright_rate(Pole(), policy).tolist() == [0.0, 1.0, 0.0, 1.0]
    assert len(calls) == 20
    assert upright_rate(Pole(), policy, tol=0.35).tolist() == [0.0, 1.0, 1.0, 1.0]

    class Remembering:  # a policy with a memory: told when each environment starts a new episode
        def __init__(self):
            self.resets = []

        def __call__(self, obs, env):
            return torch.zeros(4, 1)

        def reset(self, ids=None):
            self.resets.append(None if ids is None else ids.tolist())

    remembering = Remembering()
    upright_rate(Pole(), remembering)
    assert remembering.resets[0] is None  # all, at the start
    assert [True, False, False, False] in remembering.resets  # environment 0 failed at step 5 and started anew


def test_upright_rate_of_a_policy_that_does_nothing_is_zero_on_the_swing_up():
    env = BatchedCartPole(16, seed=0)
    assert upright_rate(env, lambda obs, env: torch.zeros(16, 1)).sum() == 0


def test_ppo_policy_feeds_the_extra_observation_after_the_normalised_one():
    teacher, norm = random_teacher()
    env = BatchedCartPole(8, seed=0)
    env.randomize(RANGES)
    obs = env.reset()
    act = ppo_policy(teacher, norm, extra_obs=lambda e: e.privileged())(obs, env)
    assert torch.equal(act, teacher.act(torch.cat([norm(obs), env.privileged()], -1), True)[0])


def test_save_and_load_student_round_trip(tmp_path):
    torch.manual_seed(0)
    est = Estimator(horizon=6, hidden=(32,))
    save_student(tmp_path / "student.pt", est, {"teacher": "abc"}, {"upright": 0.9})
    raw = torch.load(tmp_path / "student.pt", map_location="cpu", weights_only=True)
    assert set(raw) == {"state_dict", "config", "metrics"}
    est2, config, metrics = load_student(tmp_path / "student.pt")
    x = torch.randn(3, 6, 6)
    assert torch.equal(est(x), est2(x)) and config["teacher"] == "abc" and config["horizon"] == 6
    assert metrics == {"upright": 0.9}
    # the same checks and words as r101.learn.hub: missing, a git-lfs placeholder, damaged
    with pytest.raises(FileNotFoundError, match=r"cartpole_student\.pt is missing; rebuild it with "
                                                r"`python tools/train/nb4\.py cartpole_student`$"):
        load_student(tmp_path / "cartpole_student.pt")
    (tmp_path / "cartpole_student.pt").write_text("version https://git-lfs.github.com/spec/v1\noid sha256:ab\n")
    with pytest.raises(FileNotFoundError, match=r"is missing; rebuild it with `python tools/train/nb4\.py"):
        load_student(tmp_path / "cartpole_student.pt")
    (tmp_path / "cartpole_student.pt").write_bytes(b"not a torch file at all")
    with pytest.raises(RuntimeError, match=r"cannot be read.*rebuild it with `python tools/train/nb4\.py"):
        load_student(tmp_path / "cartpole_student.pt")


@pytest.mark.parametrize("device", DEVICES)
def test_student_trains_and_acts_on_every_available_device(device):
    teacher, norm = random_teacher()
    env = BatchedCartPole(32, device=device, seed=0, episode_steps=20)
    est, log = train_student(env, teacher, norm, RANGES, iterations=2, horizon=4, steps_per_iteration=8, seed=0)
    assert next(est.parameters()).device.type == device and all(x == x for x in log["loss"])
    student = Student(teacher.to(device), norm.to(device), est, n=32)
    rate = upright_rate(env, student)
    assert rate.shape == (32,) and rate.device.type == device and student.estimate.dtype == torch.float32


def test_pasted_sources_run_in_a_namespace_with_only_the_notebook_names(tmp_path):
    # Part 15 pastes these sources into cells: they may use only the notebook's np, torch, nn, F, pathlib and
    # seed_everything.
    import inspect
    import pathlib
    import numpy as np
    import torch.nn.functional as F
    import r101.learn.adapt as adapt
    from r101.core import seed_everything
    namespace = {"np": np, "torch": torch, "nn": torch.nn, "F": F, "pathlib": pathlib,
                 "seed_everything": seed_everything}
    for name in adapt.__all__:
        source = inspect.getsource(getattr(adapt, name))
        assert "import " not in source, f"{name} imports inside itself"
        exec(source, namespace)
    teacher, norm = random_teacher()
    env = BatchedCartPole(16, seed=0, episode_steps=20)
    est, log = namespace["train_student"](env, teacher, norm, RANGES, iterations=2, horizon=4, steps_per_iteration=8,
                                          seed=0)
    student = namespace["Student"](teacher, norm, est, n=16)
    assert namespace["upright_rate"](env, student).shape == (16,)
    namespace["save_student"](tmp_path / "s.pt", est, {}, {})
    assert namespace["load_student"](tmp_path / "s.pt")[1]["horizon"] == 4
