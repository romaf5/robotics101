import json

import numpy as np
import pytest
import torch

from r101.learn import hub
from r101.learn.ppo import ActorCritic, RunningNorm, save_policy


@pytest.fixture
def ckdir(tmp_path, monkeypatch):
    """A private checkpoints/ directory: hub reads and writes there instead of the repository's."""
    monkeypatch.setattr(hub, "CHECKPOINTS", tmp_path)
    return tmp_path


def test_checkpoint_path_lies_in_checkpoints_and_keeps_the_file_name():
    assert hub.checkpoint_path("cartpole_dr.pt") == hub.ROOT / "checkpoints" / "cartpole_dr.pt"
    assert hub.checkpoint_path("pick_demos.npz").name == "pick_demos.npz"


def test_require_returns_the_path_of_a_present_file(ckdir):
    (ckdir / "here.pt").write_bytes(b"\x80\x02 anything")
    assert hub.require("here.pt") == ckdir / "here.pt"


def test_require_on_a_missing_file_names_the_file_and_the_command(ckdir):
    with pytest.raises(FileNotFoundError) as e:
        hub.require("cartpole_dr.pt")
    assert str(e.value) == "checkpoints/cartpole_dr.pt is missing; rebuild it with `python tools/train/nb4.py cartpole_dr`"


def test_require_treats_a_git_lfs_placeholder_as_missing(ckdir):
    (ckdir / "pick_demos.npz").write_text("version https://git-lfs.github.com/spec/v1\noid sha256:abc\nsize 12345\n")
    with pytest.raises(FileNotFoundError, match=r"checkpoints/pick_demos\.npz is missing.*nb4\.py pick_demos"):
        hub.require("pick_demos.npz")


def test_check_config_passes_when_the_expected_keys_agree():
    config = {"task": "swingup", "hidden": [64, 64], "lr": 1e-3, "ranges": {"l": [0.3, 0.9]}, "other": 1}
    hub.check_config(config, {"task": "swingup", "hidden": (64, 64), "ranges": {"l": (0.3, 0.9)}})  # tuples = lists


def test_check_config_names_every_differing_and_missing_key():
    config = {"task": "swingup", "hidden": [64, 64], "lr": 1e-3}
    with pytest.raises(ValueError) as e:
        hub.check_config(config, {"task": "balance", "hidden": [64, 64], "lr": 1e-3, "ranges": None})
    message = str(e.value)
    assert "task" in message and "ranges" in message and "hidden" not in message and "lr" not in message
    assert "'balance'" in message and "'swingup'" in message  # what was expected and what the file holds


def test_check_config_with_a_name_says_how_to_rebuild():
    with pytest.raises(ValueError, match=r"checkpoints/cartpole_dr\.pt.*python tools/train/nb4\.py cartpole_dr"):
        hub.check_config({"lr": 1e-3}, {"lr": 2e-3}, name="cartpole_dr.pt")


def test_demos_round_trip_keeps_every_array_and_the_config_and_metrics(ckdir):
    arrays = {"state": np.random.rand(7, 15).astype(np.float32), "episode": np.arange(7), "attempted": np.int64(9)}
    config = {"n": 2, "noise": 0.3, "tasks": [["red", "blue"]]}
    hub.save_demos(ckdir / "demo.npz", arrays, config, {"success": 0.9})
    with np.load(ckdir / "demo.npz", allow_pickle=False) as raw:  # plain arrays only: no pickled objects
        assert json.loads(str(raw["config"])) == config
    loaded, cfg, metrics = hub.load_demos("demo.npz", expected={"noise": 0.3})
    assert set(loaded) == set(arrays) and cfg == config and metrics == {"success": 0.9}
    for k in arrays:
        assert np.array_equal(loaded[k], arrays[k]) and loaded[k].dtype == np.asarray(arrays[k]).dtype
    with pytest.raises(ValueError, match="noise"):
        hub.load_demos("demo.npz", expected={"noise": 0.0})
    with pytest.raises(FileNotFoundError, match="nb4.py reach_demos"):
        hub.load_demos("reach_demos.npz")


def test_load_checkpoint_checks_the_config_and_reports_a_damaged_file(ckdir):
    torch.save({"state_dict": {"w": torch.ones(2)}, "config": {"a": 1}, "metrics": {"m": 0.5}}, ckdir / "x.pt")
    ckpt = hub.load_checkpoint("x.pt", expected={"a": 1})
    assert set(ckpt) == {"state_dict", "config", "metrics"} and torch.equal(ckpt["state_dict"]["w"], torch.ones(2))
    with pytest.raises(ValueError, match="'a'"):
        hub.load_checkpoint("x.pt", expected={"a": 2})
    (ckdir / "broken.pt").write_bytes(b"not a torch file at all")
    with pytest.raises(RuntimeError, match=r"checkpoints/broken\.pt.*python tools/train/nb4\.py broken"):
        hub.load_checkpoint("broken.pt")


def test_load_ppo_rebuilds_the_policy_and_checks_its_config(ckdir):
    torch.manual_seed(0)
    model, norm = ActorCritic(5, 1), RunningNorm(5)
    norm.update(torch.randn(50, 5))
    save_policy(ckdir / "pol.pt", model, norm, {"task": "swingup"}, {"upright": 1.0})
    model2, norm2, config, metrics = hub.load_ppo("pol.pt", expected={"task": "swingup", "extra_dim": 0})
    x = torch.randn(4, 5)
    assert torch.equal(model.act(norm(x), True)[0], model2.act(norm2(x), True)[0]) and metrics == {"upright": 1.0}
    with pytest.raises(ValueError, match="task"):
        hub.load_ppo("pol.pt", expected={"task": "balance"})


def test_load_ppo_reads_the_file_once(ckdir, monkeypatch):
    save_policy(ckdir / "pol.pt", ActorCritic(5, 1), RunningNorm(5), {"task": "swingup"}, {})
    reads, load = [], torch.load
    monkeypatch.setattr(torch, "load", lambda *a, **k: reads.append(a[0]) or load(*a, **k))
    hub.load_ppo("pol.pt", expected={"task": "swingup"})
    assert reads == [ckdir / "pol.pt"], f"load_ppo read the file {len(reads)} times: {reads}"


def test_load_student_refuses_a_student_built_on_other_teacher_weights(ckdir):
    from r101.learn.adapt import Estimator, save_student
    torch.manual_seed(0)
    teacher, norm = ActorCritic(10, 1), RunningNorm(5)
    norm.update(torch.randn(50, 5))
    save_policy(ckdir / "teacher.pt", teacher, norm, {"task": "swingup"}, {})
    printed = hub.fingerprint(hub.load_checkpoint("teacher.pt")["state_dict"])
    assert hub.policy_fingerprint(teacher, norm) == printed  # the weights as trained = the weights as saved
    est = Estimator(horizon=4, hidden=(16,))
    save_student(ckdir / "student.pt", est, {"teacher_fingerprint": printed, "teacher": "teacher.pt"},
                 {"upright": 1.0})
    for t in ("teacher.pt", (teacher, norm)):  # the teacher's file, or the teacher as trained in the notebook
        est2, config, metrics = hub.load_student("student.pt", t, expected={"horizon": 4})
        x = torch.randn(3, 4, 6)
        assert torch.equal(est(x), est2(x)) and metrics == {"upright": 1.0}
    with torch.no_grad():
        teacher.actor[0].weight[0, 0] += 1e-3  # a retrained teacher: the student's estimates mean nothing to it
    # another teacher's file: rebuilding the student pairs it with the shipped teacher again
    save_policy(ckdir / "other.pt", teacher, norm, {"task": "swingup"}, {})
    with pytest.raises(ValueError, match=r"teacher_fingerprint.*rebuild it with `python tools/train/nb4\.py student`"):
        hub.load_student("student.pt", "other.pt")
    # a teacher trained in the notebook: rebuilding the student would pair it with the shipped teacher, not this one
    with pytest.raises(ValueError) as e:
        hub.load_student("student.pt", (teacher, norm))
    message = str(e.value)
    assert "checkpoints/student.pt was trained for another teacher" in message
    assert printed in message and hub.policy_fingerprint(teacher, norm) in message
    assert "hub.load_ppo('teacher.pt')" in message and "r101.learn.adapt.train_student" in message
    assert "nb4.py" not in message
    with pytest.raises(FileNotFoundError, match=r"checkpoints/cartpole_student\.pt is missing; rebuild it with"):
        hub.load_student("cartpole_student.pt", "teacher.pt")


def test_fingerprint_changes_with_any_weight_and_not_with_a_copy():
    torch.manual_seed(0)
    model = ActorCritic(5, 1)
    a = hub.fingerprint(model.state_dict())
    assert a == hub.fingerprint({k: v.clone() for k, v in model.state_dict().items()}) and len(a) == 16
    with torch.no_grad():
        model.actor[0].weight[0, 0] += 1e-6
    assert hub.fingerprint(model.state_dict()) != a
