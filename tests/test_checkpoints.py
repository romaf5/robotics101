"""The shipped files of notebooks 4 and 5 against their training registries, tools/train/nb4.py and
tools/train/nb5.py, and the registries' mechanisms."""
import hashlib
import importlib.util
import os
import platform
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
walker = nb4.walker  # tools/train/nb4_walker.py: the walker entries' settings, training and bars
# the four walker files as the walker script wrote them before their entries joined the registry, kept bit for bit
# (weights, normaliser, config): they hold no run fields (seed, threads, fast, ...)
WRITTEN_BEFORE_THE_REGISTRY = {"walker_velocity_only", "walker_nominal", "walker_pd", "walker_dr"}
WALKERS = list(walker.ENTRIES)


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
    assert config[entry.name_key] == name and config["seed"] == entry.seed
    if "fast" in metrics:  # a full build, not a --fast one
        assert metrics["fast"] is False
    else:  # a file written before the registry: its config holds the entry's full step count
        assert name in WRITTEN_BEFORE_THE_REGISTRY and config["total_steps"] == walker.ENTRIES[name]["steps"]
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
        assert all(op in (">=", "<=", "<", ">") for _, op, _ in e.thresholds)


def test_require_on_a_missing_name_raises_the_rebuild_message():
    with pytest.raises(FileNotFoundError) as e:
        hub.require("cartpole_nowhere.pt")
    assert str(e.value) == ("checkpoints/cartpole_nowhere.pt is missing; rebuild it with "
                            "`python tools/train/nb4.py cartpole_nowhere`")


def test_a_stale_checkpoint_is_reported_with_the_differing_keys():
    # Review Focus 2: a file from an older configuration is reported, not silently loaded
    config, _ = nb4.read_file(hub.require("cartpole_dr.pt"))
    hub.check_config(config, {"task": "swingup", "ranges": nb4.TEST_RANGE})
    with pytest.raises(ValueError, match=r"'ranges'.*'lr'.*rebuild it with `python tools/train/nb4\.py cartpole_dr`"):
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
    above = nb4.Entry("fake", "fake.pt", "a number", [("x", ">", 0.0)], None)
    assert [ok for *_, ok in nb4.check(above, {"x": 0.0})] == [False]
    assert [ok for *_, ok in nb4.check(above, {"x": 0.01})] == [True]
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


@pytest.mark.parametrize("name", ["cartpole_swingup", "walker_no_symmetry"])
def test_fast_run_writes_into_out_and_nothing_into_checkpoints(tmp_path, name):
    before = _snapshot(hub.CHECKPOINTS)
    out = tmp_path / "out"
    result = subprocess.run([sys.executable, str(ROOT / "tools" / "train" / "nb4.py"), "--fast", name,
                             "--out", str(out)], env=_cpu_env(), capture_output=True, text=True, timeout=600)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "thresholds not checked" in result.stdout
    assert [p.name for p in out.iterdir()] == [f"{name}.pt"]
    config, metrics = nb4.read_file(out / f"{name}.pt")
    assert metrics["fast"] is True and config[REGISTRY[name].name_key] == name
    assert metrics["threads"] == REGISTRY[name].threads  # the walker entries: one thread, as the shipped files
    assert _snapshot(hub.CHECKPOINTS) == before


RECORDED = {"seed_runs": {"seeds": [0, 3], "score": [0.95, 0.5], "inner": {"x": [0.25, 0.1]},
                          "source": "Recorded constants, not measured by the run that wrote this file: two runs"}}


def _fake_recorded_entry(metrics, seed=0):
    return nb4.Entry("fake", "fake.pt", "a number", [("score", ">=", 0.1)],
                     lambda ctx: nb4.Built({}, metrics, _saver), seed=seed, recorded=RECORDED)


def test_a_build_stores_its_entrys_recorded_metrics_and_says_whether_it_reproduces_its_seed(tmp_path, capsys):
    assert nb4.run_entry(_fake_recorded_entry({"score": 0.95, "inner": {"x": 0.25}}), out=tmp_path) is True
    _, metrics = nb4.read_file(tmp_path / "fake.pt")
    assert metrics["seed_runs"] == RECORDED["seed_runs"] and metrics["score"] == 0.95
    out = capsys.readouterr().out
    assert "recorded metrics['seed_runs'], not measured by this run: Recorded constants" in out
    assert "this run reproduces seed 0's recorded values (2 of 2 equal)" in out
    assert nb4.run_entry(_fake_recorded_entry({"score": 0.95, "inner": {"x": 0.25}}, seed=3), out=tmp_path)
    out = capsys.readouterr().out
    assert "this run differs from seed 3's recorded values (0 of 2 equal); differing: score, inner.x" in out


def test_recorded_metrics_never_replace_what_a_run_measured(tmp_path):
    with pytest.raises(ValueError, match="'seed_runs'.*would replace values this run measured"):
        nb4.run_entry(_fake_recorded_entry({"score": 0.95, "seed_runs": 1}), out=tmp_path)
    assert not any(tmp_path.iterdir())


def _file_with_weights(path, metrics):
    state = {"w": torch.arange(6, dtype=torch.float32).reshape(2, 3), "nested": {"b": torch.ones(3, dtype=torch.int64)}}
    torch.save({"state_dict": state, "config": {"entry": "fake", "seed": 0}, "metrics": metrics}, path)
    return state


def test_record_adds_recorded_metrics_to_an_existing_file_and_keeps_every_tensor_and_value(tmp_path, capsys):
    stored = {"score": 0.95, "inner": {"x": 0.25}, "seed": 0, "fast": False}
    state = _file_with_weights(tmp_path / "fake.pt", stored)
    entry = _fake_recorded_entry({})
    assert nb4.record_entry(entry, tmp_path) is True
    after = torch.load(tmp_path / "fake.pt", map_location="cpu", weights_only=True)
    assert after["config"] == {"entry": "fake", "seed": 0} and after["metrics"] == {**stored, **RECORDED}
    assert torch.equal(after["state_dict"]["w"], state["w"]) and after["state_dict"]["w"].dtype == torch.float32
    assert torch.equal(after["state_dict"]["nested"]["b"], state["nested"]["b"])
    assert [p.name for p in tmp_path.iterdir()] == ["fake.pt"]  # no partial file left behind
    out = capsys.readouterr().out
    assert "this file reproduces seed 0's recorded values (2 of 2 equal)" in out and "added metrics 'seed_runs'" in out
    mtime = (tmp_path / "fake.pt").stat().st_mtime_ns
    assert nb4.record_entry(entry, tmp_path) is True  # again: the file already holds them; it is not rewritten
    assert "nothing to add" in capsys.readouterr().out and (tmp_path / "fake.pt").stat().st_mtime_ns == mtime


def test_record_never_changes_a_stored_value_and_needs_the_file(tmp_path, capsys):
    other = {"score": 0.95, "seed": 0, "seed_runs": {"seeds": [0], "score": [0.9], "source": "another record"}}
    _file_with_weights(tmp_path / "fake.pt", other)
    before = (tmp_path / "fake.pt").read_bytes()
    assert nb4.record_entry(_fake_recorded_entry({}), tmp_path) is False
    assert "NOT written: the file already holds other values under 'seed_runs'" in capsys.readouterr().out
    assert (tmp_path / "fake.pt").read_bytes() == before
    assert nb4.record_entry(_fake_recorded_entry({}), tmp_path / "empty") is False
    assert "is missing; build it first: python tools/train/nb4.py fake" in capsys.readouterr().out


def test_record_trains_nothing_so_takes_no_training_option(capsys):
    for extra in (["--fast"], ["--seed", "1"], ["--device", "cpu"]):
        with pytest.raises(SystemExit):
            nb4.main(["cartpole_dr", "--record", *extra])
        assert "--record trains nothing" in capsys.readouterr().err


def test_record_on_the_shipped_files_has_nothing_left_to_add(tmp_path, capsys):
    # every shipped file already holds its entry's recorded metrics: nb4.py all --record would change nothing
    for name, entry in REGISTRY.items():
        if entry.recorded:
            (tmp_path / entry.output).write_bytes(hub.require(entry.output).read_bytes())
    assert nb4.main(["all", "--record", "--out", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert out.count("nothing to add") == sum(1 for e in REGISTRY.values() if e.recorded) >= 8
    assert "differs from" not in out and "NOT written" not in out


RECORDED_ENTRIES = [name for name, e in REGISTRY.items() if e.recorded and "seed_runs" in e.recorded]
# how the shipped seed was chosen (tools/train/README.md): the best value of the metric, ties to the higher return,
# for the cart-pole entries; the median of the first metric (seeds sorted by value, then seed) for the imitation ones
SHIPPED_BY = {"cartpole_nominal": ("upright", "best"), "cartpole_dr": ("range", "best"),
              "cartpole_dr_wide": ("wide", "best"), "cartpole_teacher": ("wide", "best"),
              "cartpole_student": ("wide", "best"), "reach_chunk": ("success", "median"),
              "reach_act": ("success", "median"), "pick_act": ("success", "median")}


def _per_seed_lists(block, n, path=""):
    """Every per-seed list of a seed_runs block (a nested block with its own seeds checked against those; a block's
    settings are settings, not per seed)."""
    for key, value in block.items():
        if key == "settings":
            continue
        if isinstance(value, dict):
            yield from _per_seed_lists(value, len(value["seeds"]) if "seeds" in value else n, f"{path}{key}.")
        elif isinstance(value, list) and key != "seeds":
            yield f"{path}{key}", value, n


@pytest.mark.parametrize("name", RECORDED_ENTRIES)
def test_every_shipped_file_stores_its_entrys_seed_runs_with_their_source_and_its_own_seed_among_them(name):
    entry = REGISTRY[name]
    _, metrics = nb4.read_file(hub.require(entry.output))
    runs = metrics["seed_runs"]
    assert set(entry.recorded) == {"seed_runs"} and runs == hub.plain(entry.recorded["seed_runs"])
    assert runs["source"].startswith("Recorded constants, not measured by the run that wrote this file")
    assert runs["shipped"] == entry.seed == metrics["seed"] and metrics["seed"] in runs["seeds"]
    for path, values, n in _per_seed_lists(runs, len(runs["seeds"])):
        assert len(values) == n and None not in values, path
    # the shipped seed's recorded values are this file's own, rounded as recorded
    pairs = list(nb4.seed_run_pairs(runs, metrics, runs["seeds"].index(metrics["seed"])))
    assert len(pairs) >= 7
    for path, recorded, measured in pairs:
        assert nb4.recorded_round(path[-1], measured) == recorded, (".".join(path), recorded, measured)
    key, how = SHIPPED_BY[name]
    if how == "best":
        best = max(zip(runs[key], runs["return"], runs["seeds"]))[2]
        assert best == runs["shipped"]
    else:
        assert sorted(zip(runs[key], runs["seeds"]))[len(runs["seeds"]) // 2][1] == runs["shipped"]


def test_every_recorded_cartpole_seed_passes_its_entrys_thresholds_but_the_half_budget_failure():
    # tools/train/README.md: every seed of the shipped settings passes its entry's thresholds; the wide randomised
    # policy at half the budget failed outright on seed 2 (nominal upright 0.27), which its thresholds refuse
    for name in ("cartpole_nominal", "cartpole_dr", "cartpole_dr_wide", "cartpole_teacher", "cartpole_student"):
        entry, runs = REGISTRY[name], nb4.CARTPOLE_SEED_RUNS[name]
        for i, seed in enumerate(runs["seeds"]):
            assert all(ok for *_, ok in nb4.check(entry, {k: runs[k][i] for k, _, _ in entry.thresholds})), (name, seed)
    half, entry = nb4.CARTPOLE_SEED_RUNS["cartpole_dr_wide"]["half_budget"], REGISTRY["cartpole_dr_wide"]
    assert half["settings"]["total_steps"] == nb4.ROBUST["total_steps"] and half["seeds"] == [0, 1, 2]
    verdicts = [all(ok for *_, ok in nb4.check(entry, {k: half[k][i] for k, _, _ in entry.thresholds}))
                for i in range(3)]
    assert verdicts == [True, True, False] and half["upright"][2] == 0.27


def test_the_student_stores_the_regression_only_control_on_the_same_seeds_and_teachers():
    # Part 15: a student trained by plain regression on the teacher's own episodes, beside the DAgger student
    _, metrics = nb4.read_file(hub.require("cartpole_student.pt"))
    runs = metrics["seed_runs"]
    control = runs["regression_only"]
    assert control["settings"] == hub.plain(nb4.STUDENT_REGRESSION_ONLY)
    assert {k for k in nb4.STUDENT if nb4.STUDENT[k] != nb4.STUDENT_REGRESSION_ONLY[k]} == {"act_on_estimate"}
    assert control["settings"]["act_on_estimate"] is False and nb4.STUDENT["act_on_estimate"] is True
    assert control["seeds"] == runs["seeds"] and control["teachers"] == runs["teachers"]
    assert runs["teachers"][runs["seeds"].index(metrics["seed"])] == nb4.read_file(
        hub.require("cartpole_student.pt"))[0]["teacher_fingerprint"]
    assert control["source"].startswith("Recorded constants, not measured by the run that wrote this file")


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


# ------------------------------------------------------------------------------------- the walker entries


def test_the_walker_entries_are_built_in_the_order_their_files_need():
    # the walking entries' cost-of-transport bar reads walker_velocity_only.pt; walker_dr continues from
    # walker_nominal.pt: nb4.py all builds in the registry's order
    names = list(REGISTRY)
    assert [n for n in names if n.startswith("walker_")] == WALKERS
    assert names.index("walker_velocity_only") < names.index("walker_nominal") < names.index("walker_dr")
    assert walker.ENTRIES["walker_dr"]["init"] == "walker_nominal.pt"
    assert all(REGISTRY[n].threads == 1 and REGISTRY[n].name_key == "name" for n in WALKERS)


@pytest.mark.parametrize("name", WALKERS)
def test_a_walker_entrys_thresholds_are_its_bars(name):
    thresholds = REGISTRY[name].thresholds
    assert thresholds == walker.acceptance(name)
    accept = walker.ENTRIES[name]["accept"]
    keys = {"gait": walker.GAIT_BARS, "limp": walker.LIMP_BARS, "progress": ["distance"]}[accept]
    assert {k for k, _, _ in thresholds} - {"randomised_world.no_fall", "two_leg_bars_missed"} == set(keys)
    assert (("speed", ">=", 1.0) in thresholds and ("speed", "<=", 1.4) in thresholds) == (accept != "progress")
    assert (("randomised_world.no_fall", ">=", 0.9) in thresholds) == (name == "walker_dr")
    assert (("two_leg_bars_missed", ">=", 1) in thresholds) == (name == "walker_no_symmetry")


@pytest.mark.parametrize("name", WALKERS)
def test_the_registry_writes_a_walker_file_with_the_config_the_shipped_file_holds(name):
    # what run_entry stores (the entry's name and seed, the training function's config) and save_policy adds
    entry, shipped = REGISTRY[name], hub.load_checkpoint(f"{name}.pt")
    init = walker.ENTRIES[name]["init"]
    config, _ = walker.settings(name, entry.seed, init=init)
    built = {entry.name_key: name, "seed": entry.seed, **config}
    sizes = ("obs_dim", "act_dim", "hidden", "extra_dim")
    assert built == {k: v for k, v in shipped["config"].items() if k not in sizes}
    assert [shipped["config"][k] for k in sizes] == [19, 6, [64, 64], 0]


def test_the_no_symmetry_walker_is_walker_nominal_without_the_symmetry_loss():
    nominal, contrast = (hub.load_checkpoint(f"{n}.pt")["config"] for n in ("walker_nominal", "walker_no_symmetry"))
    differ = {k for k in nominal if nominal[k] != contrast[k]}
    assert differ == {"name", "seed", "ppo"} and set(nominal) == set(contrast)
    assert {k for k in nominal["ppo"] if nominal["ppo"][k] != contrast["ppo"][k]} == {"mirror_coef"}
    assert (nominal["ppo"]["mirror_coef"], contrast["ppo"]["mirror_coef"]) == (4.0, 0.0)


def test_the_no_symmetry_walker_walks_and_limps():
    # Part 14: the walking reward alone gives a walk at the command that does not share the work between the legs
    _, metrics = nb4.read_file(hub.require("walker_no_symmetry.pt"))
    assert metrics["episodes"] == 100 and metrics["no_fall"] >= 0.9 and 1.0 <= metrics["speed"] <= 1.4
    assert metrics["two_leg_bars_missed"] == walker.two_leg_bars_missed(metrics) >= 1
    assert metrics["step_ratio"] < 0.8 or max(metrics[k] for k in ("mirror_hip", "mirror_knee", "mirror_ankle")) >= 0.25
    _, nominal = nb4.read_file(hub.require("walker_nominal.pt"))
    assert walker.two_leg_bars_missed(nominal) == 0  # the same reward with the symmetry loss: two walking legs


def test_the_velocity_only_walker_stores_its_falls_on_fresh_starts():
    _, metrics = nb4.read_file(hub.require("walker_velocity_only.pt"))
    fresh = metrics["fresh_starts"]
    assert fresh == hub.plain(nb4.VELOCITY_ONLY_FRESH) and fresh["source"].startswith("Recorded constants")
    assert fresh["episodes"] == 100 * len(fresh["starts"]) and walker.EVAL_SEED not in fresh["starts"]
    assert fresh["no_fall"] == round(sum(fresh["no_fall_by_start"]) / len(fresh["starts"]), 4)
    assert metrics["no_fall"] == 0.8  # the acceptance starts: a single sample of 100


@pytest.mark.slow
def test_the_velocity_only_walkers_fresh_starts_re_measure():
    model, obs_norm, config, metrics = hub.load_ppo("walker_velocity_only.pt")
    fresh = metrics["fresh_starts"]
    for start, recorded in zip(fresh["starts"], fresh["no_fall_by_start"]):
        # exact on the build machine; another machine's float rounding may change an episode or two
        assert walker.measure(model, obs_norm, config, seed=start)["no_fall"] == pytest.approx(recorded, abs=0.02)


def test_a_walker_trial_is_checked_against_its_entrys_bars_and_written_where_asked(tmp_path, capsys):
    threads, before = torch.get_num_threads(), _snapshot(hub.CHECKPOINTS)
    try:
        assert walker.main(["walker_no_symmetry", "--fast", "--force", "--out", str(tmp_path / "t.pt")]) == 0
    finally:
        torch.set_num_threads(threads)  # a trial trains on one thread, as the shipped files were
    out = capsys.readouterr().out
    assert "two_leg_bars_missed >= 1" in out and "acceptance " in out and "wrote" in out
    config, metrics = nb4.read_file(tmp_path / "t.pt")
    assert config["name"] == "walker_no_symmetry" and config["total_steps"] == 20_000 and "threshold_met" in metrics
    assert [p.name for p in tmp_path.iterdir()] == ["t.pt"] and _snapshot(hub.CHECKPOINTS) == before


def test_the_walker_trials_are_never_written_under_checkpoints(capsys):
    for argv in (["walker_nominal"], ["walker_nominal", "--out", str(hub.CHECKPOINTS / "walker_nominal.pt")],
                 ["walker_dr", "--out", str(hub.CHECKPOINTS / "trials" / "a.pt")]):
        with pytest.raises(SystemExit):
            walker.main(argv)
        assert "python tools/train/nb4.py walker_" in capsys.readouterr().err


# ================================================================================ notebook 5: tools/train/nb5.py

_spec5 = importlib.util.spec_from_file_location("nb5_registry", ROOT / "tools" / "train" / "nb5.py")
nb5 = importlib.util.module_from_spec(_spec5)
_spec5.loader.exec_module(nb5)
REGISTRY5 = nb5.REGISTRY
vla5, wm5, walker5 = nb5.vla, nb5.worldmodel, nb5.walker  # the three scripts whose training functions it calls
NB5_FILES = [(name, output) for name, e in REGISTRY5.items() for output in e.outputs]
TINYVLA = ["tinyvla_flow", "tinyvla_tokens"]


def _sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_nb5_has_one_entry_per_shipped_file_or_pair_in_the_order_of_the_parts():
    assert list(REGISTRY5) == ["tinyvla_flow", "tinyvla_tokens", "latent_cartpole", "walker_track"]
    assert [o for _, o in NB5_FILES] == ["tinyvla_flow.pt", "tinyvla_tokens.pt", "latent_cartpole.pt",
                                        "walker_track.pt", "walker_reference.npz"]
    for name, e in REGISTRY5.items():
        assert e.name == name and e.outputs[0] == name + ".pt" and e.metric and callable(e.train)
        assert all(op in (">=", "<=", "<", ">") for _, op, _ in e.thresholds)
        assert e.thresholds or e.bar  # a threshold, or what the entry's bar is instead


@pytest.mark.parametrize("name,output", NB5_FILES)
def test_nb5_file_exists_loads_safely_is_under_its_size_limit_and_meets_its_thresholds(name, output):
    entry = REGISTRY5[name]
    path = hub.require(output)
    # P5-R13: the two TinyVLA files may hold up to 25 MB each; every other file stays under 5 MB
    assert entry.size_limit == (25e6 if name in TINYVLA else 5e6)
    assert path.stat().st_size < entry.size_limit, f"{output}: {path.stat().st_size / 1e6:.2f} MB"
    config, metrics = nb5.read_file(path)  # weights_only=True for .pt, allow_pickle=False for .npz
    assert config and metrics
    if path.suffix == ".pt":
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        assert set(checkpoint) == {"state_dict", "config", "metrics"}
        assert all(isinstance(v, torch.Tensor) and v.device.type == "cpu" for v in checkpoint["state_dict"].values())
    else:  # every array read in full, with allow_pickle=False
        arrays, loaded_config, _ = hub.load_demos(output)
        assert loaded_config == config and arrays and all(a.dtype != object for a in arrays.values())
    if output != entry.outputs[0]:
        return  # an entry's measures, and so its thresholds, are those of its first file
    if "build" in metrics:  # a registry build, and not a --fast one
        assert metrics["build"]["entry"] == name and metrics["build"]["fast"] is False
    # (every shipped file of notebook 5 was written by its script before the registry existed: no build record)
    rows = nb5.check(entry, metrics)
    for key, op, value, bound, ok in rows:
        assert ok, f"{name}: {key} = {value} misses {op} {bound}"
    if name == "tinyvla_tokens":  # P5-R12: reported, not required
        assert rows == [] and entry.bar == "reported, not required" and 0.0 <= metrics["success"] <= 1.0
        assert metrics["bar_ruling"]["means"] == entry.bar


def test_nb5_thresholds_are_those_the_scripts_apply():
    assert vla5.head_bar("flow") == 0.6 and vla5.head_bar("tokens") is None
    assert REGISTRY5["tinyvla_flow"].thresholds == [("success", ">=", 0.6)]
    assert REGISTRY5["tinyvla_tokens"].thresholds == []
    assert REGISTRY5["latent_cartpole"].thresholds == [
        ("vs_repeat", "<=", 0.8), ("vs_no_dynamics", "<=", 0.8), ("angle_ratio", "<=", 0.5),
        ("angle_sequences", ">=", 20)]
    assert REGISTRY5["latent_cartpole"].thresholds == [
        *((k, "<=", v) for k, v in wm5.THRESHOLDS.items()), ("angle_sequences", ">=", wm5.MIN_ANGLE_SEQUENCES)]
    assert REGISTRY5["walker_track"].thresholds == [
        ("track_reward", ">=", 0.6), ("speed_ratio", ">=", 0.8), ("speed_ratio", "<=", 1.2), ("no_fall", ">=", 0.8)]
    # each threshold refuses what its script refuses (wm5.missed, walker5.check)
    good = {"vs_repeat": 0.8, "vs_no_dynamics": 0.8, "angle_ratio": 0.5, "angle_sequences": 20}
    for key, value in (("vs_repeat", 0.81), ("vs_no_dynamics", 0.81), ("angle_ratio", 0.51), ("angle_sequences", 19)):
        bad = {**good, key: value}
        assert wm5.missed(bad) == [key]
        assert [k for k, *_, ok in nb5.check(REGISTRY5["latent_cartpole"], bad) if not ok] == [key]
    assert wm5.missed(good) == [] and all(ok for *_, ok in nb5.check(REGISTRY5["latent_cartpole"], good))
    for value in (0.79, 1.21):
        bad = {"track_reward": 0.6, "speed_ratio": value, "no_fall": 0.8}
        assert not all(met for _, met in walker5.check(bad).values())
        assert not all(ok for *_, ok in nb5.check(REGISTRY5["walker_track"], bad))


def test_nb5_each_entrys_defaults_are_the_settings_of_its_shipped_file():
    for name in TINYVLA:
        _, m = nb5.read_file(hub.require(f"{name}.pt"))
        settings = {"steps": vla5.STEPS[m["head"]], "lr": vla5.LR, "batch_size": 128, "weight_decay": 1e-4,
                    **nb5.TINYVLA}  # nb5_vla's defaults, and the registry's settings of the shipped runs
        assert m["seed"] == REGISTRY5[name].seed == 0 and m["head"] == name.split("_")[1]
        assert (m["demonstrations"], m["labels"], m["shift"], m["eval_workers"]) == (
            settings["demos"], settings["labels"], settings["shift"], settings["workers"])
        assert (m["steps"], m["lr"], m["batch_size"], m["weight_decay"]) == (
            settings["steps"], settings["lr"], settings["batch_size"], settings["weight_decay"])
        assert m["threads"] == REGISTRY5[name].threads == 4 and m["deterministic"] is True
        assert m["eval_seed"] == 0 and m["eval_seed_kind"] == "final" and m["episodes_per_task"] == 20
        assert m["forced"] is False
    _, latent = nb5.read_file(hub.require("latent_cartpole.pt"))
    assert latent["seed"] == REGISTRY5["latent_cartpole"].seed == 0 and latent["steps"] == wm5.STEPS == 3000
    assert latent["device"] == "cuda" and REGISTRY5["latent_cartpole"].device is None  # pick_device: CUDA if any
    # written before the "always hanging" guess (world models fix round 2): its angle ratio is against the start
    # angle alone; tests/test_worldmodel.py checks the shipped weights against the current criterion
    assert "angle_error_hanging" not in latent
    assert latent["angle_ratio"] == latent["angle_error_model"] / latent["angle_error_start"]
    config, track = nb5.read_file(hub.require("walker_track.pt"))
    assert config["seed"] == REGISTRY5["walker_track"].seed == walker5.ENTRY["seed"] == 1
    assert config["total_steps"] == walker5.ENTRY["steps"] and track["fast"] is False and "validation" in track
    assert REGISTRY5["walker_track"].device == "cpu" and REGISTRY5["walker_track"].threads == 1
    assert track["train_seconds"] == walker5.SHIPPED_TRAIN_SECONDS  # the time the script prints, from the file


# ---- the recorded values of the two TinyVLA files

@pytest.mark.parametrize("name", TINYVLA)
def test_nb5_the_recorded_values_are_the_metrics_the_gpu_and_cpu_sessions_added_key_for_key(name):
    entry = REGISTRY5[name]
    checkpoint = torch.load(hub.require(f"{name}.pt"), map_location="cpu", weights_only=True)
    metrics = checkpoint["metrics"]
    gpu = [*metrics["metrics_added"]["keys"], "metrics_added"]  # the GPU session's keys, then the CPU session's
    cpu = [*metrics["cpu_check_added"]["keys"], "cpu_check_added"]
    assert list(entry.recorded) == [k for k in metrics if k in gpu] + [k for k in metrics if k in cpu]
    assert list(metrics)[-len(cpu):] == [k for k in metrics if k in cpu]  # added last, after every earlier key
    assert cpu == nb5._CPU_CHECK_KEYS[name] + ["cpu_check_added"] and not set(gpu) & set(cpu)
    for key, value in entry.recorded.items():
        assert hub.plain(value) == metrics[key], key
        assert key in nb5.RECORDED_SOURCES  # where each comes from, printed beside it
    # the weights the recorded statements about "this model" describe are the shipped file's, for both sessions
    fingerprint = nb5.weights_fingerprint(checkpoint["state_dict"])
    assert fingerprint == entry.recorded["metrics_added"]["weights_fingerprint"]
    assert fingerprint == entry.recorded["cpu_check_added"]["weights_fingerprint"]
    assert not REGISTRY5["latent_cartpole"].recorded and not REGISTRY5["walker_track"].recorded


@pytest.mark.parametrize("name", TINYVLA)
def test_nb5_the_cpu_reevaluation_agrees_with_the_stored_rates_and_says_where_they_were_measured(name):
    _, m = nb5.read_file(hub.require(f"{name}.pt"))
    # the stored rates were evaluated on the GPU that trained the model, with cuDNN's TF32 on (PyTorch's default)
    device = m["evaluation_device"]
    assert device["device"] == m["device"] == "cuda" and device["float32"]["cudnn_allow_tf32"] is True
    assert device["float32"]["cuda_matmul_allow_tf32"] is False and device["tf32_convolutions"] == [2, 3, 4]
    cpu = m["cpu_reevaluation"]
    assert (cpu["device"], cpu["threads"], cpu["workers"], cpu["deterministic"]) == ("cpu", 4, 1, True)
    run = {"tinyvla_flow": "nb5_flow_dev_expert_s1", "tinyvla_tokens": "nb5_tokens_dev_expert_s1"}[name]
    for seeds, stored in (("final_seeds", m), ("development_seeds", m["development_ablations"]["runs"][run])):
        block = cpu[seeds]
        assert block["eval_seed"] == stored["eval_seed"] and block["episodes_per_task"] == 20
        assert list(block["per_task"]) == list(stored["per_task"])
        n = block["episodes_per_task"]
        counts = {t: (round(block["per_task"][t] * n), round(stored["per_task"][t] * n)) for t in block["per_task"]}
        differ = {t: {"cpu_successes": c, "stored_successes": s, "episodes": n} for t, (c, s) in counts.items()
                  if c != s}
        assert differ == block["tasks_that_differ"]
        assert sum(abs(c - s) for c, s in counts.values()) <= 1  # within one episode of the stored GPU rates
        training = [t for i, t in enumerate(block["per_task"]) if i not in (1, 4)]  # the second and fifth held out
        assert block["success"] == pytest.approx(sum(block["per_task"][t] for t in training) / len(training))
    if name == "tinyvla_flow":
        assert cpu["final_seeds"]["per_task"] == m["per_task"] and "layout_dependence" not in m
        return
    # the token head: one red -> yellow episode differs; the GPU-like arithmetic gives the stored rates exactly
    assert list(cpu["final_seeds"]["tasks_that_differ"]) == ["put the red cube in the yellow zone"]
    assert cpu["final_seeds"]["gpu_like"]["per_task"] == m["per_task"]
    assert (cpu["final_seeds"]["success"], m["success"]) == (0.9125, 0.9)
    layouts = m["layout_dependence"]
    ranges = layouts["ranges"]
    for kind, seeds in (("final", "final_seeds"), ("development", "development_seeds")):
        assert ranges[kind]["per_task"] == {t: r for t, r in cpu[seeds]["per_task"].items()
                                            if t in ranges[kind]["per_task"]}
    for r in ranges.values():
        assert len(r["per_task"]) == 4 and r["episodes"] == 80
        assert r["successes"] == round(sum(r["per_task"].values()) * 20) and r["success"] == r["successes"] / 80
        assert r["seed_last"] - r["seed_first"] == 19
    assert ranges["final"]["seed_first"] == vla5.EVAL_SEED_BASE  # episode k of eval seed s: 2**31 + 1000 s + k
    assert ranges["development"]["seed_first"] == vla5.EVAL_SEED_BASE + 1000
    assert ranges["part19_live"]["seed_first"] == vla5.EVAL_SEED_BASE + 19100
    pooled = layouts["pooled"]
    assert pooled["successes"] == sum(r["successes"] for r in ranges.values()) == 206
    assert pooled["episodes"] == 240 and pooled["success"] == 206 / 240
    live = layouts["part19_live_layouts"]
    assert [e["seed"] for e in live] == [vla5.EVAL_SEED_BASE + 19100 + k for k in range(4)]
    assert [e["instruction"] for e in live] == [t for i, t in enumerate(m["per_task"]) if i not in (1, 4)]
    assert sum(e["success"] for e in live) == 1
    for rate, key in ((m["success"], "at_the_stored_rate"), (pooled["success"], "at_the_pooled_rate")):
        assert layouts["one_or_fewer_of_four"][key] == pytest.approx((1 - rate) ** 4 + 4 * rate * (1 - rate) ** 3)


def test_nb5_record_on_the_shipped_files_changes_nothing(tmp_path, capsys):
    for name in TINYVLA:
        (tmp_path / f"{name}.pt").write_bytes(hub.require(f"{name}.pt").read_bytes())
    before = {p.name: _sha256(p) for p in tmp_path.iterdir()}
    assert before == {f"{n}.pt": _sha256(hub.require(f"{n}.pt")) for n in TINYVLA}
    assert nb5.main(["all", "--record", "--out", str(tmp_path)]) == 0
    assert {p.name: _sha256(p) for p in tmp_path.iterdir()} == before  # bit for bit, and no file added
    out = capsys.readouterr().out
    assert out.count("nothing to add: the file already holds them") == 2
    assert out.count("nothing recorded for this entry") == 2
    assert out.count("this file's weights are the shipped file's") == 2 and "NOT written" not in out


def test_nb5_record_restores_the_recorded_values_of_a_file_that_lost_them(tmp_path, capsys):
    entry, shipped_path = REGISTRY5["tinyvla_tokens"], hub.require("tinyvla_tokens.pt")
    shipped = torch.load(shipped_path, map_location="cpu", weights_only=True)
    lost = {k: v for k, v in shipped["metrics"].items() if k not in entry.recorded}
    torch.save({**shipped, "metrics": lost}, tmp_path / "tinyvla_tokens.pt")
    assert nb5.record_entry(entry, tmp_path) is True
    after = torch.load(tmp_path / "tinyvla_tokens.pt", map_location="cpu", weights_only=True)
    assert after["config"] == shipped["config"] and list(after["metrics"]) == list(shipped["metrics"])
    assert after["metrics"] == shipped["metrics"]
    assert list(after["state_dict"]) == list(shipped["state_dict"])
    assert all(torch.equal(after["state_dict"][k], v) and after["state_dict"][k].dtype == v.dtype
               for k, v in shipped["state_dict"].items())
    assert [p.name for p in tmp_path.iterdir()] == ["tinyvla_tokens.pt"]  # no partial file left behind
    out = capsys.readouterr().out
    assert f"added metrics {', '.join(map(repr, entry.recorded))}" in out


def _fake_state():
    return {"w": torch.arange(6, dtype=torch.float32).reshape(2, 3), "b": torch.ones(3, dtype=torch.int64)}


def _writer(state=None):
    """write(paths, config, metrics) of a fake entry: every one of its files as a .pt holding config and metrics."""
    def write(paths, config, metrics):
        for path in paths.values():
            torch.save({"state_dict": state or {}, "config": config, "metrics": metrics}, path)
    return write


def _fake5(metrics, outputs=("fake.pt",), thresholds=(("score", ">=", 0.9),), recorded=None, state=None, **kwargs):
    return nb5.Entry("fake", tuple(outputs), "a number", list(thresholds),
                     lambda ctx: nb5.Built({"k": 1}, dict(metrics), _writer(state), state=state), recorded=recorded,
                     **kwargs)


def test_nb5_an_entry_that_passes_writes_every_file_with_the_scripts_config_and_a_build_record(tmp_path):
    entry = _fake5({"score": 0.95, "seed": 777}, outputs=("fake.pt", "fake_pair.pt"), seed=3)
    assert nb5.run_entry(entry, out=tmp_path) is True
    config, metrics = nb5.read_file(tmp_path / "fake.pt")
    assert config == {"k": 1}  # the script's own config, as it is: load_vla and load_worldmodel rebuild models from it
    assert metrics["score"] == 0.95 and metrics["seed"] == 777  # the script's own measures, as they are
    build = metrics["build"]
    assert build["entry"] == "fake" and build["seed"] == 3 and build["fast"] is False
    assert {"command", "device", "threads", "wall_seconds", "cpu_seconds", "torch"} <= set(build)
    assert build["command"] == "python tools/train/nb5.py fake"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["fake.pt", "fake_pair.pt"]  # no partial file left behind


def test_nb5_an_entry_that_misses_its_threshold_writes_nothing_and_says_by_how_much(tmp_path, capsys):
    entry = _fake5({"score": 0.75, "cost": 0.5}, thresholds=[("score", ">=", 0.9), ("cost", "<=", 1.0)])
    assert nb5.run_entry(entry, out=tmp_path) is False
    assert "NOT written: score 0.75 is 0.15 below the threshold 0.9" in capsys.readouterr().out
    assert not any(tmp_path.iterdir())


def test_nb5_an_entry_without_a_threshold_says_what_its_bar_is_and_writes(tmp_path, capsys):
    entry = _fake5({"success": 0.1}, thresholds=[], bar="reported, not required")
    assert nb5.run_entry(entry, out=tmp_path) is True
    out = capsys.readouterr().out
    assert "no threshold: reported, not required" in out and (tmp_path / "fake.pt").is_file()


def test_nb5_an_entry_is_written_whole_or_not_at_all(tmp_path, capsys):
    def write(paths, config, metrics):  # the second file over the limit
        for i, path in enumerate(paths.values()):
            path.write_bytes(b"x" * (10 if i == 0 else 200))
    entry = nb5.Entry("fake", ("fake.pt", "fake_pair.npz"), "a number", [("score", ">=", 0.9)],
                      lambda ctx: nb5.Built({}, {"score": 1.0}, write), size_limit=100)
    assert nb5.run_entry(entry, out=tmp_path) is False
    assert "NOT written: fake_pair.npz is over the limit" in capsys.readouterr().out
    assert not any(tmp_path.iterdir())  # neither file, and no partial file


def test_nb5_fast_checks_no_threshold_and_never_writes_under_checkpoints(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(hub, "CHECKPOINTS", tmp_path / "checkpoints")
    seen = []

    def train(ctx):
        seen.append(ctx.fast)
        return nb5.Built({}, {"score": 0.1}, _writer())
    entry = nb5.Entry("fake", ("fake.pt",), "a number", [("score", ">=", 0.9)], train)
    assert nb5.run_entry(entry, fast=True, out=tmp_path / "checkpoints" / "tmp") is True
    assert seen == [True] and not (tmp_path / "checkpoints").exists()
    assert nb5.run_entry(entry, fast=True) is True and not (tmp_path / "checkpoints").exists()
    assert nb5.run_entry(entry, fast=True, out=tmp_path / "smoke") is True
    out = capsys.readouterr().out
    assert "(not checked)" in out and "MISSED" not in out and "NOT written" not in out
    assert nb5.read_file(tmp_path / "smoke" / "fake.pt")[1]["build"]["fast"] is True


RECORDED5 = {"other_runs": {"score": [0.5, 0.25], "source": "Recorded constants: two other runs"},
             "metrics_added": {"keys": ["other_runs"], "weights_fingerprint": nb5.weights_fingerprint(_fake_state())}}


def test_nb5_a_build_stores_the_recorded_values_and_says_whether_its_weights_are_those_they_describe(
        tmp_path, capsys, monkeypatch):
    monkeypatch.setitem(nb5.RECORDED_SOURCES, "other_runs", "two other runs, from their logs")
    entry = _fake5({"score": 0.95}, recorded=RECORDED5, state=_fake_state())
    assert nb5.run_entry(entry, out=tmp_path) is True
    _, metrics = nb5.read_file(tmp_path / "fake.pt")
    assert metrics["other_runs"] == RECORDED5["other_runs"] and metrics["metrics_added"] == RECORDED5["metrics_added"]
    assert list(metrics)[:3] == ["score", "other_runs", "metrics_added"] and list(metrics)[-1] == "build"
    out = capsys.readouterr().out
    assert "recorded metrics['other_runs'], not measured by this build: two other runs, from their logs" in out
    assert "this build's weights are the shipped file's" in out
    other = {**_fake_state(), "w": torch.zeros(2, 3)}
    assert nb5.run_entry(_fake5({"score": 0.95}, recorded=RECORDED5, state=other), out=tmp_path) is True
    out = capsys.readouterr().out
    assert "this build's weights are not the shipped file's" in out and "describe the shipped weights" in out


def test_nb5_recorded_values_never_replace_what_a_build_measured(tmp_path):
    with pytest.raises(ValueError, match="'other_runs'.*would replace values this build measured"):
        nb5.run_entry(_fake5({"score": 0.95, "other_runs": 1}, recorded=RECORDED5), out=tmp_path)
    assert not any(tmp_path.iterdir())


def test_nb5_record_never_changes_a_stored_value_and_needs_the_file(tmp_path, capsys):
    entry = _fake5({}, recorded=RECORDED5)
    torch.save({"state_dict": _fake_state(), "config": {}, "metrics": {"other_runs": {"score": [0.9]}}},
               tmp_path / "fake.pt")
    before = (tmp_path / "fake.pt").read_bytes()
    assert nb5.record_entry(entry, tmp_path) is False
    assert "NOT written: the file already holds other values under 'other_runs'" in capsys.readouterr().out
    assert (tmp_path / "fake.pt").read_bytes() == before
    assert nb5.record_entry(entry, tmp_path / "empty") is False
    assert "is missing; build it first: python tools/train/nb5.py fake" in capsys.readouterr().out


def test_nb5_record_trains_nothing_so_takes_no_training_option(capsys):
    for extra in (["--fast"], ["--seed", "1"], ["--device", "cpu"], ["--threads", "2"]):
        with pytest.raises(SystemExit):
            nb5.main(["tinyvla_flow", "--record", *extra])
        assert "--record trains nothing" in capsys.readouterr().err


def test_nb5_listing_names_every_entry_and_its_files():
    result = subprocess.run([sys.executable, str(ROOT / "tools" / "train" / "nb5.py")], env=_cpu_env(),
                            capture_output=True, text=True, timeout=120)
    assert result.returncode == 0 and all(o in result.stdout for _, o in NB5_FILES)
    assert "reported, not required" in result.stdout


# ---- the rebuild command a missing file names

def test_the_missing_file_message_names_the_registry_of_the_files_notebook(tmp_path, monkeypatch):
    monkeypatch.setattr(hub, "CHECKPOINTS", tmp_path)  # every file missing
    for name, command in (("cartpole_dr.pt", "nb4.py cartpole_dr"), ("walker_nominal.pt", "nb4.py walker_nominal"),
                          ("tinyvla_flow.pt", "nb5.py tinyvla_flow"), ("walker_track.pt", "nb5.py walker_track"),
                          ("walker_reference.npz", "nb5.py walker_track")):  # the pair is one entry
        with pytest.raises(FileNotFoundError) as e:
            hub.require(name)
        assert str(e.value) == f"checkpoints/{name} is missing; rebuild it with `python tools/train/{command}`"
    with pytest.raises(ValueError, match=r"rebuild it with `python tools/train/nb5\.py latent_cartpole`$"):
        hub.check_config({"latent": 32}, {"latent": 16}, "latent_cartpole.pt")


def test_hub_knows_the_entry_of_every_notebook_5_file():
    assert hub.NOTEBOOK5_ENTRIES == {output: name for name, output in NB5_FILES}


def test_every_shipped_file_names_a_rebuild_command_whose_entry_writes_it():
    files = sorted(p.name for p in hub.CHECKPOINTS.iterdir() if p.is_file())
    assert len(files) >= 31 and set(o for _, o in NB5_FILES) <= set(files)
    for name in files:
        python, script, entry = hub.rebuild_command(name).split()
        assert python == "python" and script in ("tools/train/nb4.py", "tools/train/nb5.py"), name
        if script == "tools/train/nb4.py":
            assert entry in REGISTRY and REGISTRY[entry].output == name, name
        else:
            assert entry in REGISTRY5 and name in REGISTRY5[entry].outputs, name


def test_load_policy_names_the_registry_entry_of_a_missing_policy(tmp_path):
    from r101.learn.ppo import load_policy
    for name, command in (("walker_track.pt", "nb5.py walker_track"), ("walker_nominal.pt", "nb4.py walker_nominal")):
        with pytest.raises(FileNotFoundError) as e:
            load_policy(tmp_path / name)
        assert str(e.value).endswith(f"is missing; rebuild it with `python tools/train/{command}`")


def test_every_loader_words_a_missing_checkpoint_the_same_way(tmp_path, monkeypatch):
    # one wording across the library: "<file> is missing; rebuild it with `<the registry's command>`"
    from r101.learn.act import load_act
    from r101.learn.adapt import load_student
    from r101.learn.bc import load_bc
    from r101.learn.diffusion import load_generative
    from r101.learn.ppo import load_policy
    from r101.learn.vla import load_vla
    from r101.learn.worldmodel import load_worldmodel
    monkeypatch.setattr(hub, "CHECKPOINTS", tmp_path)  # every file missing
    for load, name in ((hub.require, "pick_demos.npz"), (load_policy, "walker_track.pt"), (load_act, "pick_act.pt"),
                       (load_bc, "pick_bc.pt"), (load_generative, "pick_flow.pt"), (load_student, "cartpole_student.pt"),
                       (load_vla, "tinyvla_flow.pt"), (load_worldmodel, "latent_cartpole.pt")):
        with pytest.raises(FileNotFoundError) as e:
            load(name if load is hub.require else tmp_path / name)
        assert str(e.value).endswith(f"{name} is missing; rebuild it with `{hub.rebuild_command(name)}`"), (
            load.__module__, str(e.value))


def _below_the_bars(track_reward=0.5):
    """A fake nb5_walker.train: an untrained policy, the synthetic reference of tests/test_tracking.py's kind, and
    measures below the tracking reward's bar (unless track_reward says otherwise)."""
    from r101.learn.ppo import ActorCritic, RunningNorm
    import numpy as np
    phase = np.arange(150) / 150
    reference = {"phase": phase, "qpos": np.zeros((150, 9)), "qvel": np.zeros((150, 9)), "period": 1.2}
    metrics = {"episodes": 100, "seed": 777777, "track_reward": track_reward, "track_return": track_reward,
               "speed": 0.8, "reference_speed": 0.8, "speed_ratio": 1.0, "no_fall": 0.9, "fell": 0.0, "lost": 0.1,
               "no_fall_free": 1.0, "terms": {}, "rms_error": {}, "gait": {}}

    def train(*args, **kwargs):
        return (ActorCritic(19, 6), RunningNorm(19), {"name": "walker_track", "seed": 1}, dict(metrics),
                (reference, {"source": "walker_nominal.pt"}, {"fingerprint": walker5.fingerprint(reference)}))
    return train


def test_the_tracking_walker_below_its_bars_is_refused_by_the_registry(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(walker5, "train", _below_the_bars())
    monkeypatch.setattr(walker5, "validation", lambda *args: {"track_reward": 0.5})  # (no episodes run)
    threads = torch.get_num_threads()
    try:
        assert nb5.run_entry(REGISTRY5["walker_track"], out=tmp_path) is False
        assert "NOT written: track_reward 0.5 is 0.1 below the threshold 0.6" in capsys.readouterr().out
        assert not any(tmp_path.iterdir())  # neither file
        monkeypatch.setattr(walker5, "train", _below_the_bars(track_reward=0.9))
        assert nb5.run_entry(REGISTRY5["walker_track"], out=tmp_path) is True
    finally:
        torch.set_num_threads(threads)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["walker_reference.npz", "walker_track.pt"]
    config, metrics = nb5.read_file(tmp_path / "walker_track.pt")
    assert metrics["threshold_met"] is True and metrics["validation"] == {"track_reward": 0.5}


# ---- the scripts: trials only, never into checkpoints/; the registry calls their functions

def test_the_world_model_script_writes_a_trial_only_to_out_and_never_into_checkpoints(capsys):
    for argv in ([], ["--out", str(hub.CHECKPOINTS / "latent_cartpole.pt")],
                 ["--out", str(hub.CHECKPOINTS / "trials" / "a.pt")]):
        with pytest.raises(SystemExit):
            wm5.main(argv)
        assert "python tools/train/nb5.py latent_cartpole" in capsys.readouterr().err


@pytest.mark.parametrize("name", ["latent_cartpole", "walker_track"])
def test_nb5_fast_run_writes_into_out_and_nothing_into_checkpoints(tmp_path, name):
    entry, before, out = REGISTRY5[name], _snapshot(hub.CHECKPOINTS), tmp_path / "out"
    result = subprocess.run([sys.executable, str(ROOT / "tools" / "train" / "nb5.py"), "--fast", name,
                             "--out", str(out)], env=_cpu_env(), capture_output=True, text=True, timeout=600)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "thresholds not checked" in result.stdout
    assert sorted(p.name for p in out.iterdir()) == sorted(entry.outputs)
    config, metrics = nb5.read_file(out / entry.outputs[0])
    assert metrics["build"]["fast"] is True and metrics["build"]["entry"] == name
    assert metrics["build"]["threads"] == (1 if name == "walker_track" else 2)  # the walker: one, as shipped
    shipped_config, shipped_metrics = nb5.read_file(hub.require(entry.outputs[0]))
    # the shipped latent model predates the "always hanging" guess (world models fix round 2): it lacks that error
    newer = {"angle_error_hanging"} if name == "latent_cartpole" else set()
    assert set(config) == set(shipped_config) and set(metrics) == set(shipped_metrics) | {"build"} | newer
    # The fast run re-records the walker's reference by simulation. On the machine that built the shipped files it is
    # the same motion bit for bit; on another platform (GitHub's macOS arm64 runner) float arithmetic differs in the
    # last bits, so the samples, and their hash, differ there: only the pair's own agreement is required.
    built_here = platform.system() == "Linux" and platform.machine() == "x86_64"
    allowed = {"total_steps"} if built_here else {"total_steps", "reference_fingerprint"}
    assert {k for k in config if config[k] != shipped_config[k]} <= allowed  # --fast: fewer steps only
    if name == "walker_track":  # the pair belongs together, as the shipped pair does
        _, reference = nb5.read_file(out / "walker_reference.npz")
        assert config["reference_fingerprint"] == reference["fingerprint"]
        if built_here:
            assert config["reference_fingerprint"] == shipped_config["reference_fingerprint"]
    assert _snapshot(hub.CHECKPOINTS) == before


def _tiny_vla_cache(directory):
    """A data directory holding a cache file in nb5_vla's format: 4 demonstrations of 16 random 32-pixel frames, one
    per training task (as tests/test_vla.py's tiny_cache)."""
    import numpy as np
    from r101.envs.tabletop import CUBE_COLOURS, ZONE_COLOURS
    rng = np.random.default_rng(0)
    tasks = [[CUBE_COLOURS.index(cube), ZONE_COLOURS.index(zone)] for cube, zone in vla5.TRAIN_TASKS]
    m = 16 * len(tasks)
    action = rng.uniform(-1, 1, size=(m, 4)).astype(np.float32)
    data = {"image": rng.integers(0, 256, size=(m, 32, 32, 3), dtype=np.uint8),
            "proprio": rng.uniform(0, 0.5, size=(m, 4)).astype(np.float32), "action": action, "expert": action,
            "perturbed": np.zeros(m, bool), "episode": np.repeat(np.arange(len(tasks)), 16),
            "task": np.repeat(tasks, 16, axis=0), "seed": np.arange(len(tasks)),
            "state": np.zeros((m, 15), np.float32), "layout": np.zeros((len(tasks), 5, 3))}
    directory.mkdir()
    np.savez(directory / vla5.cache_name(len(tasks), 0, 32, vla5.NOISE, vla5.TRAIN_TASKS), **data)
    return directory


def test_nb5_vlas_worker_processes_find_its_functions():
    # nb5_vla.py renders the demonstrations (and may evaluate) in spawned processes, which look its functions up by
    # module name: the registry's copy of the script must be the one they find
    import multiprocessing
    import pickle
    assert sys.modules["nb5_vla"] is vla5 and pickle.loads(pickle.dumps(vla5.shard_sizes)) is vla5.shard_sizes
    with multiprocessing.get_context("spawn").Pool(1) as pool:
        assert pool.map(vla5.shard_sizes, [16]) == [vla5.shard_sizes(16)]


TINY_VLA = {"image_size": 32, "patch": 8, "d_model": 32, "n_layers": 2, "n_heads": 2, "demos": 4, "batch_size": 8,
            "steps": 2, "workers": 1, "episodes": 1, "max_steps": 3, "scenes": 1}


def test_nb5_a_tinyvla_entry_trains_and_evaluates_through_nb5_vla_and_writes_through_the_registry(
        tmp_path, monkeypatch, capsys):
    # the registry's TinyVLA path end to end with a tiny model on a tiny cache, in seconds (no VLA is trained here)
    monkeypatch.setattr(nb5, "TINYVLA", TINY_VLA)
    monkeypatch.setattr(nb5, "VLA_DATA", _tiny_vla_cache(tmp_path / "data"))
    monkeypatch.setattr(nb5, "VLA_RUNS", tmp_path / "runs")
    before, out = _snapshot(hub.CHECKPOINTS), tmp_path / "out"
    threads = torch.get_num_threads()
    try:
        # the token head has no bar (P5-R12): written whatever its success, with the recorded values
        assert nb5.run_entry(REGISTRY5["tinyvla_tokens"], device="cpu", out=out, threads=1) is True
        written = torch.load(out / "tinyvla_tokens.pt", map_location="cpu", weights_only=True)
        run = next((tmp_path / "runs").iterdir())
        trained = torch.load(run / "model.pt", map_location="cpu", weights_only=True)
        assert all(torch.equal(written["state_dict"][k], v) for k, v in trained["state_dict"].items())
        metrics = written["metrics"]
        assert metrics["eval_seed_kind"] == "final" and metrics["forced"] is False and metrics["steps"] == 2
        assert all(metrics[k] == hub.plain(v) for k, v in REGISTRY5["tinyvla_tokens"].recorded.items())
        assert metrics["build"]["entry"] == "tinyvla_tokens" and metrics["build"]["device"] == "cpu"
        assert "python tools/train/nb5.py tinyvla_tokens" in (run / "train.log").read_text()
        printed = capsys.readouterr().out
        assert "no threshold: reported, not required" in printed and "weights are not the shipped file's" in printed
        # the flow head below its bar: nothing written, and by how much
        assert nb5.run_entry(REGISTRY5["tinyvla_flow"], device="cpu", out=out, threads=1) is False
        assert "NOT written: success" in capsys.readouterr().out and not (out / "tinyvla_flow.pt").exists()
    finally:
        torch.set_num_threads(threads)
        vla5.set_determinism(False)
    assert _snapshot(hub.CHECKPOINTS) == before
