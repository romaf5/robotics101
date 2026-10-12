"""The shipped files of notebook 4 against the training registry tools/train/nb4.py, and the registry's mechanism."""
import importlib.util
import os
import subprocess
import sys

import pytest
import torch

from r101.learn import hub

ROOT = hub.ROOT
_spec = importlib.util.spec_from_file_location("nb4_registry", ROOT / "tools" / "train" / "nb4.py")
nb4 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(nb4)
REGISTRY = nb4.REGISTRY


def _cpu_env():
    """The environment of a training subprocess: no GPU, two threads, the normal (not FAST) sizes unless asked."""
    env = {k: v for k, v in os.environ.items() if k != "R101_FAST"}
    env.update(CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="2", MKL_NUM_THREADS="2")
    return env


def _snapshot(directory):
    return {p.name: (p.stat().st_size, p.stat().st_mtime_ns) for p in directory.iterdir()} if directory.exists() else {}


@pytest.mark.parametrize("name", list(REGISTRY))
def test_registry_output_exists_loads_safely_and_meets_its_thresholds(name):
    entry = REGISTRY[name]
    path = hub.require(entry.output)
    assert path.stat().st_size <= entry.size_limit, f"{entry.output}: {path.stat().st_size / 1e6:.2f} MB"
    config, metrics = nb4.read_file(path)  # weights_only=True for .pt, allow_pickle=False for .npz
    assert config["entry"] == name and config["seed"] == entry.seed and metrics["fast"] is False
    context = nb4.Context(entry.seed, "cpu", False, hub.CHECKPOINTS)  # for bounds relative to another shipped file
    for key, op, value, bound, ok in nb4.check(entry, metrics, context):
        assert ok, f"{name}: {key} = {value} misses {op} {bound}"
    if path.suffix == ".pt":
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        assert set(checkpoint) == {"state_dict", "config", "metrics"}
        # save_bc and save_act nest their weights ({"model": ..., "normalizers": ...}): every leaf is a CPU tensor
        leaves = lambda d: [x for v in d.values() for x in (leaves(v) if isinstance(v, dict) else [v])]
        assert all(isinstance(v, torch.Tensor) and v.device.type == "cpu" for v in leaves(checkpoint["state_dict"]))
    else:  # every array read in full, with allow_pickle=False: np.load is lazy, so this is what proves it
        arrays, loaded_config, _ = hub.load_demos(entry.output)
        assert loaded_config == config and arrays and all(a.dtype != object for a in arrays.values())


def test_the_notebooks_files_total_under_the_limit():
    total = sum(hub.checkpoint_path(e.output).stat().st_size for e in REGISTRY.values()
                if hub.checkpoint_path(e.output).is_file())
    assert total <= nb4.TOTAL_LIMIT, f"{total / 1e6:.1f} MB"


def test_every_entry_names_its_output_metric_thresholds_and_trainer():
    for name, e in REGISTRY.items():
        assert e.name == name and e.output.startswith(name + ".") and e.output.endswith((".pt", ".npz"))
        assert e.metric and e.thresholds and callable(e.train)
        assert all(op in (">=", "<=", "<") for _, op, _ in e.thresholds)


def test_require_on_a_missing_name_raises_the_rebuild_message():
    with pytest.raises(FileNotFoundError) as e:
        hub.require("cartpole_nowhere.pt")
    assert str(e.value) == ("checkpoints/cartpole_nowhere.pt is missing; rebuild it with: "
                            "python tools/train/nb4.py cartpole_nowhere")


def test_a_stale_checkpoint_is_reported_with_the_differing_keys():
    # Review Focus 2: a file from an older configuration is reported, not silently loaded
    config, _ = nb4.read_file(hub.require("cartpole_dr.pt"))
    hub.check_config(config, {"task": "swingup", "ranges": nb4.TEST_RANGE})
    with pytest.raises(ValueError, match=r"'ranges'.*'lr'.*rebuild it with: python tools/train/nb4\.py cartpole_dr"):
        hub.check_config(config, {"ranges": {"l": (0.5, 0.5)}, "lr": 3e-4, "task": "swingup"}, "cartpole_dr.pt")


def test_the_student_was_built_on_the_shipped_teacher():
    # hub.load_student refuses a student whose config names other teacher weights
    estimator, config, _ = hub.load_student("cartpole_student.pt", "cartpole_teacher.pt")
    teacher = hub.load_checkpoint("cartpole_teacher.pt")
    assert config["teacher_fingerprint"] == hub.fingerprint(teacher["state_dict"])


def test_the_pick_demonstrations_name_the_tasks_and_colours_their_indices_refer_to():
    # "task" holds indices into CUBE_COLOURS and ZONE_COLOURS: a change of either order would make replays wrong
    from r101.envs.tabletop import CUBE_COLOURS, TASKS, ZONE_COLOURS
    hub.load_demos("pick_demos.npz", expected={"tasks": [list(t) for t in TASKS], "cube_colours": CUBE_COLOURS,
                                              "zone_colours": ZONE_COLOURS})


def test_the_nominal_policy_is_the_swing_up_policy():
    # the same training setting and seed, so the same weights: Part 15 loads the policy Part 14 trained
    swingup, nominal = (hub.load_checkpoint(n)["state_dict"] for n in ("cartpole_swingup.pt", "cartpole_nominal.pt"))
    assert hub.fingerprint(swingup) == hub.fingerprint(nominal)


def test_an_entry_that_misses_its_threshold_writes_nothing_and_says_by_how_much(tmp_path, capsys):
    written = []
    entry = nb4.Entry("fake", "fake.pt", "a number", [("score", ">=", 0.9), ("cost", "<=", 1.0)],
                      lambda ctx: nb4.Built({}, {"score": 0.75, "cost": 0.5}, lambda p, c, m: written.append(p)))
    assert nb4.run_entry(entry, out=tmp_path) is False
    out = capsys.readouterr().out
    assert "NOT written: score 0.75 is 0.15 below the threshold 0.9" in out and not written
    assert not any(tmp_path.iterdir())


def test_a_strict_threshold_misses_at_its_bound():
    entry = nb4.Entry("fake", "fake.pt", "a number", [("x", "<", 0.5)], None)
    assert [ok for *_, ok in nb4.check(entry, {"x": 0.5})] == [False]
    assert [ok for *_, ok in nb4.check(entry, {"x": 0.49})] == [True]
    assert ("sweep_min", "<", 0.5) in REGISTRY["cartpole_nominal"].thresholds  # the brief: "below 0.5 somewhere"


def test_the_wide_family_thresholds_pass_every_measured_seed_and_refuse_only_outright_failure():
    # wide randomised training varies strongly from seed to seed, and another machine's arithmetic is in effect
    # another seed: its thresholds exclude only collapse (tools/train/README.md, step two)
    dr_wide, teacher = REGISTRY["cartpole_dr_wide"], REGISTRY["cartpole_teacher"]
    assert dr_wide.thresholds == [("upright", ">=", 0.9), ("wide", ">=", 0.25)]
    assert teacher.thresholds == [("upright", ">=", 0.9), ("range", ">=", 0.7), ("wide", ">=", 0.7)]
    measured_dr_wide = [(1.0, 0.48), (1.0, 0.775), (0.94, 0.35)]  # 8,000,000 steps, seeds 0, 1, 2
    for upright, wide in measured_dr_wide:
        assert all(ok for *_, ok in nb4.check(dr_wide, {"upright": upright, "wide": wide}))
    assert not all(ok for *_, ok in nb4.check(dr_wide, {"upright": 0.27, "wide": 0.0675}))  # 4,000,000 steps, seed 2
    for upright, range_, wide in [(1.0, 1.0, 0.9125), (1.0, 0.98, 0.85), (1.0, 0.885, 0.805)]:  # teacher seeds 0-2
        assert all(ok for *_, ok in nb4.check(teacher, {"upright": upright, "range": range_, "wide": wide}))


def test_a_weak_wide_rebuild_explains_the_seed_spread_and_how_to_keep_the_shipped_file():
    _, shipped = nb4.read_file(hub.require("cartpole_dr_wide.pt"))
    assert nb4.SHIPPED_WIDE == pytest.approx(shipped["wide"], abs=1e-6)
    note = REGISTRY["cartpole_dr_wide"].note
    assert note({"wide": 0.70}) == [] and note({"wide": 0.80}) == []  # within 10 points of the shipped file
    lines = note({"wide": 0.48})
    assert len(lines) == 2
    text = " ".join(lines)
    assert "29.5 points below the shipped file's 0.775" in text
    assert "varies strongly from seed to seed (0.35 to 0.78 measured on three seeds)" in text
    assert "Part 15 quotes the shipped file" in text
    assert "git checkout checkpoints/cartpole_dr_wide.pt" in text and "--seed" in text


def test_run_entry_prints_an_entrys_note_under_its_thresholds(tmp_path, capsys):
    entry = nb4.Entry("fake", "fake.pt", "a number", [("score", ">=", 0.1)],
                      lambda ctx: nb4.Built({}, {"score": 0.2}, _saver),
                      note=lambda m: [f"score {m['score']} is low", "second line"])
    assert nb4.run_entry(entry, out=tmp_path) is True
    out = capsys.readouterr().out
    assert "   score 0.2 is low\n   second line\n" in out
    assert out.index("threshold score") < out.index("score 0.2 is low") < out.index("wrote")


STEP_TWO = ["cartpole_dr", "cartpole_dr_wide", "cartpole_teacher", "cartpole_student"]


def test_the_named_robots_include_the_corners_the_weak_motor_and_the_real_robot():
    robots = list(nb4.ROBOTS.values())
    assert 5 <= len(robots) <= 7
    for required in ({"l": 1.2, "gain": 1.5, "delay": 0}, {"l": 0.3, "gain": 0.4, "delay": 2}, {"gain": 0.3},
                     nb4.REAL_ROBOT):
        assert required in robots


@pytest.mark.parametrize("name", STEP_TWO)
def test_every_step_two_policy_stores_the_wide_draws_and_the_named_robots(name):
    # Part 15's second step compares these four on the same evaluation environments
    _, metrics = nb4.read_file(hub.require(name + ".pt"))
    assert 0.0 <= metrics["wide"] <= 1.0 and metrics["episodes"] == 100
    assert list(metrics["robots"]) == list(nb4.ROBOTS)
    assert all(0.0 <= v <= 1.0 for v in metrics["robots"].values())
    real = next(k for k, p in nb4.ROBOTS.items() if p == nb4.REAL_ROBOT)
    assert metrics["robots"][real] == metrics["real"]  # the same robot on the same episodes: the same share


def _saver(p, c, m):
    torch.save({"state_dict": {}, "config": c, "metrics": m}, p)


def test_run_entry_fast_shrinks_the_loops_and_checks_no_threshold(tmp_path, capsys):
    seen, before = [], nb4.core.FAST

    def train(ctx):
        seen.append((ctx.fast, nb4.core.FAST, nb4.core.scaled(100)))
        return nb4.Built({}, {"score": 0.1}, _saver)
    entry = nb4.Entry("fake", "fake.pt", "a number", [("score", ">=", 0.9)], train)
    assert nb4.run_entry(entry, fast=True, out=tmp_path) is True  # called directly, as a test would
    assert seen == [(True, True, 5)] and nb4.core.FAST == before  # shrunk while training, restored after
    out = capsys.readouterr().out
    assert "(not checked)" in out and "MISSED" not in out and (tmp_path / "fake.pt").is_file()


def test_fast_never_writes_under_checkpoints_even_into_a_subdirectory(tmp_path, monkeypatch):
    monkeypatch.setattr(hub, "CHECKPOINTS", tmp_path / "checkpoints")
    entry = nb4.Entry("fake", "fake.pt", "a number", [("score", ">=", 0.9)],
                      lambda ctx: nb4.Built({}, {"score": 1.0}, _saver))
    assert nb4.run_entry(entry, fast=True, out=tmp_path / "checkpoints" / "tmp") is True
    assert not (tmp_path / "checkpoints").exists()


def test_an_entry_that_passes_writes_its_file_with_config_and_metrics(tmp_path):
    def train(ctx):
        return nb4.Built({"k": 1}, {"score": 0.95}, lambda p, c, m: torch.save({"state_dict": {}, "config": c,
                                                                                  "metrics": m}, p))
    entry = nb4.Entry("fake", "fake.pt", "a number", [("score", ">=", 0.9)], train, seed=3)
    assert nb4.run_entry(entry, out=tmp_path) is True
    config, metrics = nb4.read_file(tmp_path / "fake.pt")
    assert config == {"entry": "fake", "seed": 3, "k": 1} and metrics["score"] == 0.95 and metrics["seed"] == 3
    assert {"wall_seconds", "cpu_seconds", "threads", "device"} <= set(metrics)
    assert [p.name for p in tmp_path.iterdir()] == ["fake.pt"]  # no partial file left behind


def test_fast_run_writes_into_out_and_nothing_into_checkpoints(tmp_path):
    before = _snapshot(hub.CHECKPOINTS)
    out = tmp_path / "out"
    result = subprocess.run([sys.executable, str(ROOT / "tools" / "train" / "nb4.py"), "--fast", "cartpole_swingup",
                             "--out", str(out)], env=_cpu_env(), capture_output=True, text=True, timeout=600)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "thresholds not checked" in result.stdout
    assert [p.name for p in out.iterdir()] == ["cartpole_swingup.pt"]
    config, metrics = nb4.read_file(out / "cartpole_swingup.pt")
    assert metrics["fast"] is True and config["entry"] == "cartpole_swingup"
    assert _snapshot(hub.CHECKPOINTS) == before


def test_listing_names_every_entry():
    result = subprocess.run([sys.executable, str(ROOT / "tools" / "train" / "nb4.py")], env=_cpu_env(),
                            capture_output=True, text=True, timeout=120)
    assert result.returncode == 0 and all(name in result.stdout for name in REGISTRY)


@pytest.mark.slow
@pytest.mark.parametrize("name", ["cartpole_swingup", "cartpole_dr"])
def test_the_live_trained_policies_rebuild_and_pass_their_thresholds(name, tmp_path):
    # what the learner runs: python tools/train/nb4.py <name>, here into a temporary directory
    result = subprocess.run([sys.executable, str(ROOT / "tools" / "train" / "nb4.py"), name, "--out", str(tmp_path)],
                            env=_cpu_env(), capture_output=True, text=True, timeout=1800)
    print(result.stdout)
    assert result.returncode == 0, result.stdout + result.stderr  # the file was written: every threshold held
    config, metrics = nb4.read_file(tmp_path / REGISTRY[name].output)
    shipped_config, shipped_metrics = nb4.read_file(hub.require(REGISTRY[name].output))
    assert config == shipped_config
    assert all(ok for *_, ok in nb4.check(REGISTRY[name], metrics))
    # A run is deterministic only for a seed, a device type, a thread count and a machine and library build; on
    # another machine the float rounding differs and PPO takes another path, so ask for a loose band only (across
    # seeds the returns of these entries span about 15).
    assert metrics["upright"] >= 0.9
    assert metrics["return"] == pytest.approx(shipped_metrics["return"], abs=15.0)
