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
