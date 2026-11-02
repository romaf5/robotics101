"""The imitation-learning files of notebook 4 (Parts 16-18): each loads through its own module's loader, carries the
measurements its Part quotes, and acts. tests/test_checkpoints.py checks every registry file's thresholds and size."""
import dataclasses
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
BUDGET = {"n_parameters", "gradient_steps", "train_wall_seconds", "train_cpu_seconds"}
NETWORKS = ["reach_bc", "reach_chunk", "reach_act", "reach_diffusion", "reach_flow", "pick_bc_20", "pick_bc_300",
            "pick_dagger", "pick_act", "pick_diffusion", "pick_flow"]


def _metrics(name):
    return nb4.read_file(hub.require(name + ".pt"))[1]


def _stored_parameters(name):
    """Number of weights in a file's network (none of these networks has buffers)."""
    state = torch.load(hub.require(name + ".pt"), map_location="cpu", weights_only=True)["state_dict"]
    state = state.get("model", state)  # save_bc and save_act nest the network; save_generative does not
    return sum(t.numel() for t in state.values())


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
             "pick_bc_curve", "pick_dagger", "pick_act", "pick_diffusion", "pick_size_control", "pick_flow"}
    assert names <= set(nb4.REGISTRY)


def test_the_registry_builds_the_curve_then_the_size_control_then_the_flow_policy():
    # pick_size_control takes its small column from pick_bc_curve.pt; pick_flow copies pick_size_control.pt
    order = list(nb4.REGISTRY)
    assert order.index("pick_bc_curve") < order.index("pick_size_control") < order.index("pick_flow")
    assert nb4.REGISTRY["pick_size_control"].output == "pick_size_control.pt"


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


@pytest.mark.parametrize("name", NETWORKS)
def test_every_imitation_file_states_its_network_size_gradient_steps_and_training_time(name):
    metrics = _metrics(name)
    assert BUDGET <= set(metrics) and metrics["threads"] >= 1
    assert metrics["n_parameters"] == _stored_parameters(name)
    assert metrics["gradient_steps"] > 0 and metrics["train_wall_seconds"] > 0


@pytest.mark.parametrize("name, controls", [("reach_chunk", ["one_side"]), ("reach_act", ["collapsed"]),
                                            ("pick_dagger", ["matched"]), ("pick_act", ["chunk_mlp", "collapsed"]),
                                            ("pick_flow", ["single_step"])])
def test_every_trained_control_states_its_size_and_budget(name, controls):
    metrics = _metrics(name)
    for control in controls:
        assert BUDGET <= set(metrics[control]), control
    if name == "reach_chunk":
        for h, rates in metrics["by_horizon"].items():
            assert {"n_parameters", "gradient_steps"} <= set(rates), h
        assert metrics["by_horizon"]["16"]["n_parameters"] == metrics["n_parameters"]


def test_the_cloning_steps_and_sizes_are_those_of_the_recipe():
    for name in ("pick_bc_20", "pick_bc_300"):
        metrics = _metrics(name)
        assert metrics["gradient_steps"] == metrics["adam_steps"] and metrics["n_parameters"] == 72_452
    curve = _metrics("pick_bc_curve")
    assert curve["gradient_steps"] == curve["adam_steps"] and curve["n_parameters"] == 72_452
    assert np.shape(curve["train_wall_seconds"]) == np.shape(curve["success"])
    dagger = _metrics("pick_dagger")
    assert dagger["gradient_steps"] == dagger["adam_steps"] and dagger["matched"]["n_parameters"] == 72_452
    assert dagger["gradient_steps_all_rounds"] > dagger["gradient_steps"]  # it retrains from scratch every round
    assert _metrics("pick_act")["chunk_mlp"]["settings"]["hidden"] == [256, 256]


def test_the_chunk_regressor_controls_state_their_loss():
    # ChunkMLP is trained by act_train with ACT's own L1 loss: the files say so, and the registry passes it
    assert _metrics("pick_act")["chunk_mlp"]["settings"]["recon"] == "l1" == nb4.PICK_CONTROLS["chunk_mlp"]["recon"]
    config = nb4.read_file(hub.require("reach_chunk.pt"))[0]
    assert config["recon"] == "l1" == nb4.REACH_CHUNK["recon"]


@pytest.mark.parametrize("name", ["reach_diffusion", "reach_flow"])
def test_every_reaching_time_is_labelled_with_its_network_width(name):
    from r101.learn.diffusion import load_generative
    _, config, metrics = load_generative(hub.require(name + ".pt"))
    assert metrics["network_width"] == config["hidden"]
    for sampler, rates in metrics["samplers"].items():
        assert rates["network_width"] == config["hidden"] and rates["ms_per_chunk"] > 0, sampler


def test_pick_dagger_ships_the_median_seed_and_stores_the_range_over_seeds():
    metrics, runs = _metrics("pick_dagger"), _metrics("pick_dagger")["seed_runs"]
    median_seed = sorted(zip(runs["above_gain"], runs["seeds"]))[len(runs["seeds"]) // 2][1]
    assert metrics["seed"] == median_seed == runs["shipped"] == nb4.REGISTRY["pick_dagger"].seed
    assert round(metrics["above_gain"], 2) == runs["above_gain"][runs["seeds"].index(metrics["seed"])]
    assert round(metrics["parked_drop"], 2) == runs["parked_drop"][runs["seeds"].index(metrics["seed"])]
    assert metrics["above_gain_range"] == [min(runs["above_gain"]), max(runs["above_gain"])]
    assert metrics["parked_drop_range"] == [min(runs["parked_drop"]), max(runs["parked_drop"])]
    for rates in (metrics, metrics["matched"]):  # every way an episode ends is a key, even when none ended so
        assert set(nb4.PICK_END_REASONS) <= set(rates["reasons"])


def test_pick_dagger_bounds_parking_by_what_the_lesson_says():
    # "DAgger parks less often than cloning trained for as many steps": the drop may not be negative
    assert ("parked_drop", ">=", 0.0) in nb4.REGISTRY["pick_dagger"].thresholds


def test_pick_act_holds_the_collapsed_act_replanning_every_step():
    collapsed = _metrics("pick_act")["collapsed"]
    for key in ("execute_8", "replan_every_step"):
        assert PICK_RATES <= set(collapsed[key]), key


def test_pick_flow_holds_the_size_control_on_eight_seeds_at_two_lengths_beside_small_cloning():
    metrics = _metrics("pick_flow")
    wide, single = metrics["wide_cloning"], metrics["single_step"]
    seeds = wide["seeds"]
    assert seeds == list(range(metrics["seed"], metrics["seed"] + 8))
    assert abs(wide["n_parameters"] / single["n_parameters"] - 1) < 0.01  # about the flow denoiser's size
    assert wide["n_parameters"] > 10 * _metrics("pick_bc_300")["n_parameters"]
    assert wide["gradient_steps"] >= single["gradient_steps"]  # at least as many steps as the flow policy had
    short, small = wide["short"], wide["small"]
    assert short["n_parameters"] == wide["n_parameters"] and abs(3 * short["gradient_steps"] - wide["gradient_steps"]) <= 81
    assert small["n_parameters"] == 72_452 and small["gradient_steps"] == wide["gradient_steps"]
    for block in (wide, short, small):
        assert [run["seed"] for run in block["runs"]] == seeds
        for run in block["runs"]:
            assert PICK_RATES <= set(run) and BUDGET <= set(run)
            assert run["final_loss"] > 0 and run["held_mse"] > 0
        for column in nb4.WIDE_COLUMNS:
            assert block[column] == [run[column] for run in block["runs"]], column
    paired = wide["paired"]
    assert paired["stalled_wide_minus_small"] == pytest.approx([w - s for w, s in zip(wide["stalled"], small["stalled"])])
    assert paired["stalled_short_minus_small"] == pytest.approx([w - s for w, s in zip(short["stalled"],
                                                                                        small["stalled"])])
    assert paired["wide_stalls_more"] == sum(d > 0 for d in paired["stalled_wide_minus_small"])
    assert paired["wide_stalls_less"] == sum(d < 0 for d in paired["stalled_wide_minus_small"])
    for name, block in (("wide", wide), ("short", short), ("small", small)):
        for column in nb4.WIDE_COLUMNS:
            stats = wide["summary"][name][column]
            assert stats["mean"] == pytest.approx(np.mean(block[column])), (name, column)
            assert [stats["min"], stats["max"]] == [min(block[column]), max(block[column])], (name, column)
    assert wide["held_out"]["rows"] > 1000 and "seed=777" in wide["held_out"]["demos"]


def test_the_small_cloning_beside_the_size_control_is_the_curve_at_300_demonstrations():
    # the same networks: pick_size_control copies them from pick_bc_curve, and pick_flow copies pick_size_control
    flow, curve = _metrics("pick_flow"), _metrics("pick_bc_curve")
    small, more = flow["wide_cloning"]["small"], curve["more_seeds_300"]
    assert flow["wide_cloning"]["seeds"] == more["seeds"]
    assert small["success"] == more["success"] and small["stalled"] == more["stalled"]
    assert small["runs"] == more["runs"] and small["seeds_from_curve"] == more["seeds"]
    assert "pick_bc_curve.pt" in small["source"]


def test_the_curve_stores_every_network_at_300_demonstrations_with_its_losses():
    more = _metrics("pick_bc_curve")["more_seeds_300"]
    assert [run["seed"] for run in more["runs"]] == more["seeds"]
    for key in ("success", "stalled", "parked", "lifted", "final_loss", "held_mse"):
        assert more[key] == [run[key] for run in more["runs"]], key
    for run in more["runs"]:
        assert PICK_RATES <= set(run) and BUDGET <= set(run) and run["demos"] == 300
        assert run["n_parameters"] == more["n_parameters"] == 72_452 and run["gradient_steps"] == more["gradient_steps"]
    assert more["held_out"]["demos"] == "collect_pick_demos(40, seed=777)" and more["held_out"]["rows"] > 1000


def test_the_size_control_is_a_metrics_file_of_its_own_and_pick_flow_copies_it():
    control, flow = _metrics("pick_size_control"), _metrics("pick_flow")
    config = nb4.read_file(hub.require("pick_size_control.pt"))[0]
    assert torch.load(hub.require("pick_size_control.pt"), weights_only=True)["state_dict"] == {}
    assert config["hidden"] == [926, 926] and config["seeds"] == 8
    copied = flow["wide_cloning"]
    assert "pick_size_control.pt" in copied["source"]
    assert {k: v for k, v in copied.items() if k != "source"} == {
        k: v for k, v in control.items() if k not in nb4.RUN_FIELDS + nb4.SIZE_CONTROL_OWN}
    assert control["wide_stalled_mean"] == pytest.approx(control["summary"]["wide"]["stalled"]["mean"])


def test_pick_flow_copies_the_size_control_without_training_it(tmp_path, monkeypatch):
    stored = {"seeds": [0], "stalled": [0.3], "paired": {"seeds": 1}, "wide_stalled_mean": 0.3, "seed": 0,
              "device": "cpu", "threads": 2, "wall_seconds": 1.0, "cpu_seconds": 1.0, "fast": False, "torch": "x"}
    torch.save({"state_dict": {}, "config": {"entry": "pick_size_control"}, "metrics": stored},
               tmp_path / "pick_size_control.pt")
    monkeypatch.setattr(nb4, "_pick_bc_fit", lambda *a, **k: pytest.fail("trained"))
    copied = nb4._size_control_copy(nb4.Context(0, "cpu", False, tmp_path))
    assert {k: v for k, v in copied.items() if k != "source"} == {"seeds": [0], "stalled": [0.3],
                                                                  "paired": {"seeds": 1}}
    assert "pick_size_control.pt" in copied["source"] and "2 threads" in copied["source"]
    stored["fast"] = True  # a --fast file is never copied into a full build
    torch.save({"state_dict": {}, "config": {}, "metrics": stored}, tmp_path / "pick_size_control.pt")
    with pytest.raises(ValueError, match="--fast"):
        nb4._size_control_copy(nb4.Context(0, "cpu", False, tmp_path))


def test_the_size_control_takes_from_the_curve_only_networks_trained_like_its_own(monkeypatch):
    monkeypatch.setattr(nb4.core, "FAST", False)  # a full build (R101_FAST=1 in the environment would make it fast)
    held = "collect_pick_demos(40, seed=777)"
    config = {k: nb4.PICK_BC[k] for k in ("hidden", "adam_steps", "batch_size", "lr", "loss")}
    runs = [{"seed": s, "demos": 300, "stalled": 0.1 * s} for s in (0, 1)]
    metrics = {"more_seeds_300": {"runs": runs, "held_out": {"demos": held}}}
    assert nb4._curve_small_runs(config, metrics, [0, 1, 2], held) == {0: runs[0], 1: runs[1]}
    assert nb4._curve_small_runs(config, metrics, [0], "collect_pick_demos(2, seed=777)") == {}  # other held-out set
    assert nb4._curve_small_runs({**config, "hidden": [64, 64]}, metrics, [0], held) == {}  # another network
    assert nb4._curve_small_runs(config, {"more_seeds_300": {"seeds": [0]}}, [0], held) == {}  # an older curve file
    # a --fast curve left in --out, even one whose records look like the full recipe's
    assert nb4._curve_small_runs(config, {**metrics, "fast": True}, [0], held) == {}
    monkeypatch.setattr(nb4.core, "FAST", True)  # and a --fast build takes a --fast curve's networks, not a full one's
    assert nb4._curve_small_runs(config, {**metrics, "fast": True}, [0], held) == {0: runs[0]}
    assert nb4._curve_small_runs(config, {**metrics, "fast": False}, [0], held) == {}


def test_the_size_control_stores_short_minus_wide_and_how_held_out_error_goes_with_stalling():
    w = _metrics("pick_size_control")
    paired, wide, short, small = w["paired"], w["stalled"], w["short"]["stalled"], w["small"]["stalled"]
    diff = paired["stalled_short_minus_wide"]
    assert diff == pytest.approx([s - x for s, x in zip(short, wide)])
    assert paired["short_stalls_more_than_wide"] == sum(d > 0 for d in diff)
    assert paired["short_stalls_less_than_wide"] == sum(d < 0 for d in diff)
    assert w["summary"]["stalled_short_minus_wide"]["mean"] == pytest.approx(np.mean(diff))
    for key in ("stalled_wide_minus_small", "stalled_short_minus_small", "stalled_short_minus_wide"):
        d = paired[key]
        assert w["summary"][key]["standard_error"] == pytest.approx(np.std(d, ddof=1) / np.sqrt(len(d)))
    pairs = {"wide_final_loss_lower_than_small": (w["final_loss"], w["small"]["final_loss"], "<"),
             "wide_held_mse_higher_than_small": (w["held_mse"], w["small"]["held_mse"], ">"),
             "short_held_mse_lower_than_wide": (w["short"]["held_mse"], w["held_mse"], "<"),
             "short_held_mse_higher_than_small": (w["short"]["held_mse"], w["small"]["held_mse"], ">")}
    for key, (a, b, op) in pairs.items():
        assert paired[key] == sum((x < y) if op == "<" else (x > y) for x, y in zip(a, b)), key
    fit = w["held_mse_vs_stalled"]
    held = w["held_mse"] + w["short"]["held_mse"] + w["small"]["held_mse"]
    assert fit["networks"] == len(held) == 24
    assert fit["correlation"] == pytest.approx(np.corrcoef(held, wide + short + small)[0, 1])


def test_the_curve_stores_eight_seeds_at_300_demonstrations():
    curve = _metrics("pick_bc_curve")
    more, last = curve["more_seeds_300"], curve["sizes"].index(300)
    assert more["demos"] == 300 and more["seeds"] == list(range(curve["seed"], curve["seed"] + 8))
    for key in ("success", "stalled", "parked", "lifted"):
        assert len(more[key]) == 8
        assert more[key][:len(curve["seeds"])] == curve[key][last]  # the curve's own seeds come first
        assert more["mean"][key] == pytest.approx(np.mean(more[key]))
        assert more["range"][key] == [min(more[key]), max(more[key])]


def test_pick_act_and_pick_flow_hold_their_controls_seed_runs_with_their_source():
    act, flow = _metrics("pick_act"), _metrics("pick_flow")
    collapsed, single = act["collapsed"]["seed_runs"], flow["single_step"]["seed_runs"]
    assert collapsed == nb4.COLLAPSED_ACT_SEED_RUNS and single == nb4.SINGLE_STEP_FLOW_SEED_RUNS
    for runs in (collapsed, single):
        assert runs["seeds"] == [0, 1, 2] and runs["source"].startswith("Recorded constants, not measured")
    if act["seed"] == 0:  # the shipped file's own control is seed 0 of the recorded runs
        for key in ("success", "stalled", "lifted"):
            assert round(act["collapsed"]["replan_every_step"][key], 2) == collapsed["replan_every_step"][key][0]
        assert round(act["collapsed"]["execute_8"]["success"], 2) == collapsed["execute_8"]["success"][0]
    if flow["seed"] == 0:
        for key in ("success", "stalled", "reached", "lifted"):
            assert round(flow["single_step"][key], 2) == single[key][0]


def test_pick_flow_stores_the_expert_s_action_change_for_scale():
    ref, demos = _metrics("pick_flow")["action_change_reference"], hub.load_demos("pick_demos.npz")[0]
    assert ref["episodes"] == len(demos["seed"]) and ref["steps"]["demonstrations"] == len(demos["action"])
    assert ref["demonstrations"] > ref["expert_noise_free"] > 0 and ref["expert_noise_free_success"] > 0.9


def test_pick_dagger_counts_layout_by_layout_where_cloning_parks_and_dagger_stalls():
    metrics = _metrics("pick_dagger")
    p = metrics["parked_to_stalled"]
    matched, dagger = p["matched_ends"], p["dagger_ends"]
    assert len(matched) == len(dagger) == p["layouts"] == metrics["episodes"]
    assert p["count"] == sum(m == "parked" and d == "stalled" for m, d in zip(matched, dagger))
    assert p["count"] == p["ends"]["counts"]["parked"]["stalled"] and p["within_2_cm"] <= p["count"]
    assert p["cloning_parked"] == matched.count("parked") and p["dagger_stalled"] == dagger.count("stalled")
    for ends, rates in ((dagger, metrics), (matched, metrics["matched"])):
        assert ends.count("stalled") == round(rates["stalled"] * len(ends))
        assert ends.count("success") == round(rates["success"] * len(ends))
    noise = metrics["parked_drop_noise"]
    assert 0 < noise["standard_error"] < 0.2 and 0 < noise["refusal_chance"] < 0.5
    # the base rates beside the count: DAgger's stall share where cloning parked, where it did not, and overall
    share, elsewhere = p["dagger_stall_share"], [d for m, d in zip(matched, dagger) if m != "parked"]
    assert share["where_cloning_parked"] == pytest.approx(p["count"] / p["cloning_parked"])
    assert p["cloning_did_not_park"] == len(elsewhere) == p["layouts"] - p["cloning_parked"]
    assert p["dagger_stalled_where_cloning_did_not_park"] == elsewhere.count("stalled")
    assert share["where_cloning_did_not_park"] == pytest.approx(elsewhere.count("stalled") / len(elsewhere))
    assert share["all_layouts"] == pytest.approx(metrics["stalled"])


def test_pick_dagger_says_where_its_seed_runs_come_from():
    metrics = _metrics("pick_dagger")
    assert metrics["seed_runs_source"] == metrics["seed_runs"]["source"] == nb4.PICK_DAGGER_SEED_RUNS["source"]
    assert metrics["seed_runs_source"].startswith("Recorded constants, not measured by the run that wrote this file")
    assert nb4.PICK_DAGGER_SEED_RUNS["source"] in nb4._dagger_note(metrics)  # printed when the entry is built


def _reasons(x, path=""):
    """Every "reasons" dictionary in a metrics tree, with its path."""
    if isinstance(x, dict):
        if "reasons" in x:
            yield path, x["reasons"]
        for k, v in x.items():
            yield from _reasons(v, f"{path}/{k}")
    elif isinstance(x, list):
        for i, v in enumerate(x):
            yield from _reasons(v, f"{path}/{i}")


@pytest.mark.parametrize("name", ["pick_bc_20", "pick_bc_300", "pick_dagger", "pick_act", "pick_diffusion",
                                  "pick_flow"])
def test_every_pick_file_records_every_way_an_episode_ends(name):
    # the current registry's output: every end is a key, 0 when none ended so (also in every stored control run)
    found = list(_reasons(_metrics(name)))
    assert found
    for path, reasons in found:
        assert set(nb4.PICK_END_REASONS) <= set(reasons), path
        assert sum(reasons.values()) == pytest.approx(1.0), path


def test_pick_bc_300_stores_the_stall_push_test_and_its_counts_add_up():
    p = _metrics("pick_bc_300")["stall_push"]
    assert p["layouts"] == "eval_seeds(200, 12345)" and p["episodes"] == 200 and p["seed"] == 12345
    assert p["success"] + p["stalled_low"] + p["stalled_high"] + p["other"] == p["episodes"]
    assert p["offsets_mm"] == [-10, -5, 10] and set(p["succeeded"]) == {"-10", "-5", "10"}
    assert p["replay_mismatched"] == 0  # every low stall replayed exactly on the build machine
    for mm, n in p["succeeded"].items():
        assert 0 <= n <= p["stalled_low"] and n == sum(x is True for x in p["succeeded_each"][mm])
        assert len(p["succeeded_each"][mm]) == p["stalled_low"]
    assert len(p["low_rest_height_m"]) == p["stalled_low"]
    assert max(p["low_rest_height_m"]) < p["low_below_m"] <= p["high_rest_height_range_m"][0]
    assert p["low_rest_height_range_m"] == [min(p["low_rest_height_m"]), max(p["low_rest_height_m"])]
    assert isinstance(p["note"], str) and p["note"]
    assert not any(key == "stall_push" or key.startswith("stall_push/") for key, _, _ in
                   nb4.REGISTRY["pick_bc_300"].thresholds)  # a reported measurement, not an acceptance bar


def test_a_stall_whose_replay_leaves_the_record_is_counted_and_skipped_never_aborting(monkeypatch, capsys):
    # on another machine or library build a replay may not match the recorded episode: the push test records how
    # many low stalls it skipped for that and goes on, since it is a reported measurement without a threshold
    import r101.learn.bc as bc
    from r101.envs.tabletop import STATE_DIM, TASKS
    state = np.zeros(STATE_DIM, dtype=np.float32)
    state[:4] = [0.5, 0.0, 0.035, 0.08]  # hand 1 cm above the cube's centre, fingers open: a low stall
    state[4:7] = [0.5, 0.0, 0.025]
    stall = {"success": False, "reason": "time limit", "parked": False, "seed": 2**31 + 7, "task": tuple(TASKS[0]),
             "states": np.tile(state, (40, 1))}  # a record no replay of this layout reproduces
    monkeypatch.setattr(bc, "evaluate_pick", lambda policy, layouts, seed=0: {"episodes": [stall]})
    p = nb4.stall_push(lambda features: np.zeros(4), layouts=1)
    assert p["stalled_low"] == 1 and p["replay_mismatched"] == 1
    assert p["succeeded"] == {"-10": 0, "-5": 0, "10": 0}
    assert p["succeeded_each"] == {"-10": [None], "-5": [None], "10": [None]}
    assert p["height_change_mm_median"] == {"-10": None, "-5": None, "10": None}
    assert "1 of the 1 low stalls did not replay" in capsys.readouterr().out
    note = nb4._push_note({"stall_push": p})[0]  # the entry's printed counts are over the stalls actually pushed
    assert "each of the 0 that replayed exactly (1 skipped)" in note and "-10 mm: 0 of 0 succeed" in note
    s = _metrics("pick_bc_300")["stall_push"]  # nothing skipped on the build machine: the note counts every stall
    assert f"pushed once at each low stall, -10 mm: {s['succeeded']['-10']} of {s['stalled_low']} succeed" in \
        nb4._push_note({"stall_push": s})[0]


def test_both_act_files_state_the_reconstruction_loss_act_was_trained_with():
    # "both trained with L1", printable from the files: ACT's own loss (act_train's default, now passed explicitly)
    for name, constant in (("pick_act", nb4.PICK_CHUNK["act"]), ("reach_act", nb4.REACH_ACT)):
        assert nb4.read_file(hub.require(name + ".pt"))[0]["recon"] == "l1" == constant["recon"], name
    assert _metrics("pick_act")["collapsed"]["settings"]["recon"] == "l1" == nb4.PICK_CONTROLS["collapsed_act"]["recon"]


def test_the_layout_comparison_counts_and_estimates_the_noise():
    def each(ends, parked):
        return {"end": ends, "parked": parked, "ended_above": [e == "stalled" for e in ends]}
    matched = each(["parked", "parked", "success", "stalled"], [True, True, False, False])
    dagger = each(["stalled", "parked", "success", "other"], [False, True, False, False])
    out = nb4._dagger_layouts(dagger, matched, parked_drop=0.25)
    p = out["parked_to_stalled"]
    assert p["count"] == 1 and p["cloning_parked"] == 2 and p["dagger_stalled"] == 1 and p["within_2_cm"] == 1
    assert p["ends"]["counts"]["stalled"]["other"] == 1
    assert p["cloning_did_not_park"] == 2 and p["dagger_stalled_where_cloning_did_not_park"] == 0
    assert p["dagger_stall_share"] == {"where_cloning_parked": 0.5, "where_cloning_did_not_park": 0.0,
                                       "all_layouts": 0.25}
    assert out["parked_drop_noise"]["standard_error"] == pytest.approx(np.std([1, 0, 0, 0], ddof=1) / 2)
    assert 0 < out["parked_drop_noise"]["refusal_chance"] < 0.5


def test_a_control_note_says_whether_seed_zero_is_reproduced():
    recorded = {"success": [0.98, 0.96], "stalled": [0.01, 0.0]}
    assert "reproduces" in nb4._seed_zero_note("x", recorded, {"success": 0.98, "stalled": 0.01})
    assert "differs from" in nb4._seed_zero_note("x", recorded, {"success": 0.97, "stalled": 0.01})


@pytest.mark.parametrize("name, bound", [("reach_chunk", 0.4), ("pick_bc_20", 0.15)])
def test_a_missed_upper_bound_is_refused_with_a_message_that_reads_correctly(name, bound, tmp_path, capsys):
    def train(ctx):
        return nb4.Built({}, {"success": bound + 0.1, "one_side_success": 1.0}, lambda *a: pytest.fail("wrote"))
    entry = dataclasses.replace(nb4.REGISTRY[name], train=train)
    assert ("success", "<=", bound) in entry.thresholds
    assert nb4.run_entry(entry, out=tmp_path) is False
    out = capsys.readouterr().out
    assert f"NOT written: success {bound + 0.1:.4g} is 0.1 above the threshold {bound:.4g}" in out
    assert "success is an upper bound here" in out and list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("name", ["reach_chunk", "pick_bc_20"])
def test_an_upper_bound_that_holds_adds_no_note(name):
    assert nb4.REGISTRY[name].note({"success": 0.0}) == []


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
                                  "pick_diffusion", "pick_size_control", "pick_flow"])
def test_a_fast_run_of_a_pick_entry_writes_only_into_out(name, tmp_path):
    before = {p.name: p.stat().st_mtime_ns for p in hub.CHECKPOINTS.iterdir()}
    result = subprocess.run([sys.executable, str(ROOT / "tools" / "train" / "nb4.py"), name, "--fast", "--out",
                             str(tmp_path), "--threads", "1"], env=_cpu_env(), capture_output=True, text=True,
                            timeout=900)
    assert result.returncode == 0, result.stdout + result.stderr
    assert [p.name for p in tmp_path.iterdir()] == [name + ".pt"]
    assert nb4.read_file(tmp_path / (name + ".pt"))[1]["fast"] is True
    assert {p.name: p.stat().st_mtime_ns for p in hub.CHECKPOINTS.iterdir()} == before
