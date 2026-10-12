"""The imitation-learning files of notebook 4 (Parts 16-18): each loads through its own module's loader, carries the
measurements its Part quotes, and acts. tests/test_checkpoints.py checks every registry file's thresholds and size."""
import importlib.util
import math
import os
import subprocess
import sys

import numpy as np
import pytest
import torch

from r101.learn import hub

ROOT = hub.ROOT
_spec = importlib.util.spec_from_file_location("nb4_registry", ROOT / "tools" / "train" / "nb4.py")
nb4 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(nb4)

REACH_RATES = {"success", "collision", "timeout", "left", "right", "rarer_side"}
PICK_RATES = {"above", "reached", "lifted", "success", "ended_above", "parked", "stalled", "median_final_distance",
              "action_change", "per_task", "reasons", "episodes"}
REACH_OBS = np.array([0.5, 0.08, 0.5, 0.94], dtype=np.float32)  # START and GOAL


def _metrics(name):
    return nb4.read_file(hub.require(name + ".pt"))[1]


def _pick_obs():
    from r101.learn.bc import pick_dataset
    demos, _, _ = hub.load_demos("pick_demos.npz")
    return pick_dataset(demos, episodes=1)[0][0]


def _cpu_env():
    env = {k: v for k, v in os.environ.items() if k != "R101_FAST"}
    env.update(CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    return env


@pytest.fixture(autouse=True)
def one_thread():
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(threads)


def test_the_imitation_entries_are_registered():
    names = {"reach_bc", "reach_chunk", "reach_act", "reach_diffusion", "reach_flow", "pick_bc_20", "pick_bc_300",
             "pick_bc_curve", "pick_dagger", "pick_act", "pick_diffusion", "pick_flow"}
    assert names <= set(nb4.REGISTRY)


@pytest.mark.parametrize("name", ["reach_bc", "pick_bc_20", "pick_bc_300", "pick_dagger"])
def test_cloned_policies_load_with_load_bc_and_act(name):
    from r101.learn.bc import load_bc
    policy_fn, model, normalizers, config, metrics = load_bc(hub.require(name + ".pt"), device="cpu")
    obs = REACH_OBS if name.startswith("reach") else _pick_obs()
    action = policy_fn(obs)
    assert action.shape == ((2,) if name.startswith("reach") else (4,)) and np.all(np.abs(action) <= 1)
    assert config["entry"] == name and "train_cpu_seconds" in metrics and "threads" in metrics


def test_reach_bc_metrics():
    assert REACH_RATES <= set(_metrics("reach_bc"))


def test_reach_chunk_metrics_hold_the_ablations_and_the_horizon_sweep():
    from r101.learn.act import ChunkMLP, load_act
    model, normalizers, config, metrics = load_act(hub.require("reach_chunk.pt"), device="cpu")
    assert isinstance(model, ChunkMLP) and model.horizon == 16
    assert REACH_RATES <= set(metrics) and REACH_RATES <= set(metrics["execute_8"]) <= set(metrics["ensemble"])
    assert REACH_RATES <= set(metrics["one_side"])
    assert set(metrics["by_horizon"]) == {"1", "2", "4", "8", "16"}
    assert metrics["by_horizon"]["16"]["success"] == metrics["success"]


def test_reach_act_metrics_hold_zero_z_the_collapsed_control_and_the_posterior():
    from r101.learn.act import ACT, ChunkExecutor, act_chunk_fn, load_act
    model, normalizers, config, metrics = load_act(hub.require("reach_act.pt"), device="cpu")
    assert isinstance(model, ACT) and config["beta"] == 0.01
    for key in ("zero_z", "execute_8", "ensemble"):
        assert REACH_RATES <= set(metrics[key])
    assert {"agree", "left", "right", "gap", "decode_left", "decode_right", "decode_zero"} <= set(metrics["posterior"])
    collapsed = metrics["collapsed"]
    assert collapsed["beta"] >= 1 and REACH_RATES <= set(collapsed) and "gap" in collapsed["posterior"]
    run = ChunkExecutor(act_chunk_fn(model, normalizers), 16, mode="receding", execute=16)
    assert run(REACH_OBS).shape == (2,)


@pytest.mark.parametrize("name, samplers", [("reach_diffusion", ["ddpm-100", "ddim-20", "ddim-10"]),
                                            ("reach_flow", ["flow-5", "flow-10", "flow-20"])])
def test_reach_generative_policies_load_and_hold_every_sampler_with_its_time(name, samplers):
    from r101.learn.diffusion import load_generative, make_chunk_policy
    model, config, metrics = load_generative(hub.require(name + ".pt"))
    assert set(metrics["samplers"]) == set(samplers)
    for s in samplers:
        assert REACH_RATES <= set(metrics["samplers"][s]) and metrics["samplers"][s]["ms_per_chunk"] > 0
        assert REACH_RATES <= set(metrics["samplers"][s]["execute_8"])
    kind, steps = samplers[0].split("-")
    chunk = make_chunk_policy(kind, model, config["normalizers"], config, int(steps), "cpu")(REACH_OBS)
    assert chunk.shape == (16, 2)


@pytest.mark.parametrize("name", ["pick_bc_20", "pick_bc_300"])
def test_pick_cloning_metrics_hold_stages_ends_and_the_hybrid(name):
    metrics = _metrics(name)
    assert PICK_RATES <= set(metrics)
    for hybrid in ("expert_grip", "expert_motion"):
        assert PICK_RATES <= set(metrics[hybrid])
    assert metrics["lifted"] >= metrics["success"] and metrics["above"] >= metrics["reached"] >= metrics["lifted"]


def test_the_curve_of_success_against_demonstrations_is_stored_and_agrees_with_the_shipped_cloning():
    curve = _metrics("pick_bc_curve")
    sizes, seeds = curve["sizes"], curve["seeds"]
    assert sizes == [10, 20, 50, 100, 300] and len(seeds) >= 3
    for key in ("success", "above", "reached", "lifted", "parked", "stalled"):
        assert np.shape(curve[key]) == (len(sizes), len(seeds))
    assert curve["mean_success"] == pytest.approx(np.mean(curve["success"], axis=1).tolist())
    for n in (20, 300):  # the same function, seed and thread count as the shipped files: the same result
        shipped = _metrics(f"pick_bc_{n}")
        if shipped["threads"] == curve["threads"] and shipped["seed"] in seeds:
            assert curve["success"][sizes.index(n)][seeds.index(shipped["seed"])] == shipped["success"]


def test_pick_dagger_metrics_hold_the_round_log_and_the_matched_cloning():
    metrics = _metrics("pick_dagger")
    log = metrics["log"]
    rounds = len(log["dataset_size"])
    assert rounds == 5 and all(len(log[k]) == rounds for k in ("success", "parked", "above", "beta"))
    assert PICK_RATES <= set(metrics) and PICK_RATES <= set(metrics["matched"])
    assert metrics["matched"]["adam_steps"] == pytest.approx(metrics["adam_steps"], rel=0.01)  # the fair comparison
    assert metrics["parked_drop"] == pytest.approx(metrics["matched"]["parked"] - metrics["parked"])


@pytest.mark.parametrize("name", ["pick_act", "pick_diffusion", "pick_flow"])
def test_pick_chunk_policies_load_compare_with_cloning_and_act(name):
    metrics = _metrics(name)
    assert PICK_RATES <= set(metrics) and metrics["ms_per_chunk"] > 0
    assert PICK_RATES <= set(metrics["bc_300"])
    assert metrics["vs_bc_300"] == pytest.approx(metrics["success"] - metrics["bc_300"]["success"])
    obs = _pick_obs()
    if name == "pick_act":
        from r101.learn.act import act_chunk_fn, load_act
        model, normalizers, config, _ = load_act(hub.require(name + ".pt"), device="cpu")
        chunk = act_chunk_fn(model, normalizers)(obs)
    else:
        from r101.learn.diffusion import load_generative, make_chunk_policy
        model, config, _ = load_generative(hub.require(name + ".pt"))
        chunk = make_chunk_policy(config["sampler"], model, config["normalizers"], config, config["sample_steps"],
                                  "cpu")(obs)
    assert chunk.shape == (config["horizon"], 4) and not math.isnan(float(chunk.sum()))


@pytest.mark.parametrize("name", ["reach_bc", "reach_chunk", "reach_act", "reach_diffusion", "reach_flow"])
def test_a_fast_run_of_a_reach_entry_writes_only_into_out(name, tmp_path):
    before = {p.name: p.stat().st_mtime_ns for p in hub.CHECKPOINTS.iterdir()}
    result = subprocess.run([sys.executable, str(ROOT / "tools" / "train" / "nb4.py"), name, "--fast", "--out",
                             str(tmp_path), "--threads", "1"], env=_cpu_env(), capture_output=True, text=True,
                            timeout=600)
    assert result.returncode == 0, result.stdout + result.stderr
    assert [p.name for p in tmp_path.iterdir()] == [name + ".pt"]
    assert nb4.read_file(tmp_path / (name + ".pt"))[1]["fast"] is True
    assert {p.name: p.stat().st_mtime_ns for p in hub.CHECKPOINTS.iterdir()} == before


@pytest.mark.slow
@pytest.mark.parametrize("name", ["pick_bc_20", "pick_bc_300", "pick_bc_curve", "pick_dagger", "pick_act",
                                  "pick_diffusion", "pick_flow"])
def test_a_fast_run_of_a_pick_entry_writes_only_into_out(name, tmp_path):
    result = subprocess.run([sys.executable, str(ROOT / "tools" / "train" / "nb4.py"), name, "--fast", "--out",
                             str(tmp_path), "--threads", "1"], env=_cpu_env(), capture_output=True, text=True,
                            timeout=900)
    assert result.returncode == 0, result.stdout + result.stderr
    assert [p.name for p in tmp_path.iterdir()] == [name + ".pt"]
