import importlib.util
import json
import os
import pathlib
import shutil
import signal
import subprocess
import sys

import numpy as np
import pytest
import torch

from r101.envs.tabletop import CUBE_COLOURS, PROPRIO, TASKS, ZONE_COLOURS, PickPlace, instruction
from r101.expert import collect_pick_demos
from r101.learn.vla import (EVAL_SEED_BASE, VOCAB, ActionTokenizer, TinyVLA, attention_on_cubes, compress_chunk,
                            cube_patches, dct_matrix, evaluate_vla, image_tensor, load_vla, make_chunk_index,
                            random_shift, render_episodes, save_vla, tokenize, vla_train)

SCRIPT = pathlib.Path(__file__).resolve().parents[1] / "tools" / "train" / "nb5_vla.py"
HEADS = ["flow", "tokens"]
SMALL = dict(image_size=32, patch=8, d_model=32, n_layers=2, n_heads=2)  # 16 patch tokens: fast on a CPU
DEVICES = ["cpu",
           pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA here")),
           pytest.param("mps", marks=pytest.mark.skipif(not torch.backends.mps.is_available(), reason="no MPS here"))]


@pytest.fixture(autouse=True, scope="module")
def few_threads():
    """These models are tiny: one CPU thread is fastest, and several stall when the machine is busy."""
    before = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(before)


@pytest.fixture(scope="module")
def script():
    """The training script tools/train/nb5_vla.py as a module (its main() does not run)."""
    spec = importlib.util.spec_from_file_location("nb5_vla", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def small_batch(n=6, size=32, horizon=8, seed=0, device="cpu"):
    """Random images, two instructions, random hand states and chunks: (image, text, proprio, chunk, pad_mask)."""
    g = torch.Generator().manual_seed(seed)
    image = torch.rand(n, 3, size, size, generator=g)
    text = torch.stack([torch.from_numpy(tokenize(instruction(TASKS[i % 2]))) for i in range(n)])
    proprio = torch.rand(n, 4, generator=g)
    chunk = torch.rand(n, horizon, 4, generator=g) * 2 - 1
    pad_mask = torch.zeros(n, horizon, dtype=torch.bool)
    pad_mask[0, horizon // 2:] = True
    return tuple(x.to(device) for x in (image, text, proprio, chunk, pad_mask))


def fake_data(m=64, size=32, seed=0, by_instruction=False):
    """A dataset in render_episodes' format with random images: two episodes of two different tasks.

    Actions are random, or with by_instruction one fixed action per task (so only the instruction tells them apart).
    The clean labels ("expert") equal the executed actions.
    """
    rng = np.random.default_rng(seed)
    task = np.repeat([[0, 0], [1, 1]], m // 2, axis=0)
    action = rng.uniform(-1, 1, size=(m, 4))
    if by_instruction:
        action = np.where(task[:, :1] == 0, [[0.8, -0.4, 0.2, 1.0]], [[-0.6, 0.5, -0.9, -1.0]])
    return {"image": rng.integers(0, 256, size=(m, size, size, 3), dtype=np.uint8),
            "proprio": rng.uniform(0, 0.5, size=(m, 4)).astype(np.float32), "action": action.astype(np.float32),
            "expert": action.astype(np.float32), "episode": np.repeat([0, 1], m // 2), "task": task}


# ---- language tokens ----

@pytest.mark.parametrize("task", TASKS)
def test_tokenize_every_instruction(task):
    tokens = tokenize(instruction(task))
    assert tokens.shape == (8,) and tokens.dtype == np.int64
    assert [VOCAB[t] for t in tokens] == instruction(task).split()


def test_tokenize_lower_cases_and_pads():
    shouted = tokenize("Put The RED Cube in the Yellow ZONE")
    assert np.array_equal(shouted, tokenize("put the red cube in the yellow zone"))
    short = tokenize("red cube")
    assert [VOCAB[t] for t in short[:2]] == ["red", "cube"] and np.all(short[2:] == 0) and VOCAB[0] == "<pad>"


def test_tokenize_unknown_word_and_too_long():
    with pytest.raises(ValueError, match=r"unknown word 'orange'; the vocabulary is"):
        tokenize("put the orange cube in the yellow zone")
    with pytest.raises(ValueError, match="at most 8 words"):
        tokenize("put the red cube in the yellow zone zone")


def test_tokenize_names_an_unknown_word_before_complaining_about_length():
    with pytest.raises(ValueError, match=r"unknown word 'orange'"):
        tokenize("put the orange cube in the yellow zone zone")  # nine words, one of them unknown


# ---- action tokens ----

def test_action_tokenizer_round_trip_clipping_and_bins():
    tok = ActionTokenizer(n_bins=64)
    actions = np.random.default_rng(0).uniform(-1, 1, size=(5, 8, 4)).astype(np.float32)
    tokens = tok.encode(actions)
    assert tokens.shape == actions.shape and tokens.dtype == np.int64
    assert tokens.min() >= 0 and tokens.max() <= 63
    decoded = tok.decode(tokens)
    assert decoded.dtype == np.float32
    assert np.abs(decoded - actions).max() <= 1.0 / 64 + 1e-6  # half a bin width
    assert np.array_equal(tok.encode(np.array([-5.0, -1.0, 1.0, 7.0])), [0, 0, 63, 63])  # out of range: clipped
    assert len(np.unique(tok.decode(np.arange(64)))) == 64 and np.abs(tok.decode(np.arange(64))).max() < 1.0
    as_tensor = tok.encode(torch.from_numpy(actions))  # tensors in, tensors out
    assert as_tensor.dtype == torch.int64 and np.array_equal(as_tensor.numpy(), tokens)
    assert torch.allclose(tok.decode(as_tensor), torch.from_numpy(decoded))


def test_dct_is_orthonormal_and_compresses_smooth_chunks():
    D = dct_matrix(16)
    assert D.shape == (16, 16) and np.allclose(D @ D.T, np.eye(16), atol=1e-12)
    rng = np.random.default_rng(0)
    rough = rng.normal(size=(16, 4))
    coefficients, reconstruction = compress_chunk(rough, keep=16)
    assert coefficients.shape == (16, 4) and np.allclose(reconstruction, rough, atol=1e-12)
    t = np.linspace(0, 1, 16)[:, None]
    smooth = np.concatenate([np.sin(2.0 * t), t ** 2, 1 - t, np.cos(3.0 * t)], axis=1)
    coefficients, reconstruction = compress_chunk(smooth, keep=4)
    assert coefficients.shape == (4, 4)
    assert np.linalg.norm(reconstruction - smooth) < 0.05 * np.linalg.norm(smooth)
    assert np.linalg.norm(compress_chunk(rough, keep=4)[1] - rough) > 0.3 * np.linalg.norm(rough)  # noise does not


# ---- replaying demonstrations into images ----

@pytest.fixture(scope="module")
def demos():
    return collect_pick_demos(2, seed=5, noise=0.3, tasks=[("red", "yellow"), ("green", "purple")])


def test_render_episodes_replays_exactly(demos):
    data = render_episodes(demos, [0, 1], image_size=48)
    m = len(demos["state"])
    assert data["image"].shape == (m, 48, 48, 3) and data["image"].dtype == np.uint8
    assert data["proprio"].shape == (m, 4) and data["action"].shape == (m, 4) and data["task"].shape == (m, 2)
    assert np.abs(data["proprio"] - demos["state"][:, PROPRIO]).max() < 1e-5  # the replay is exact
    assert np.array_equal(data["action"], demos["action"]) and np.array_equal(data["episode"], demos["episode"])
    assert np.array_equal(data["task"][0], [CUBE_COLOURS.index("red"), ZONE_COLOURS.index("yellow")])
    last = [np.flatnonzero(data["episode"] == e)[-1] for e in (0, 1)]
    assert not np.array_equal(data["image"][last[0]], data["image"][last[1]])
    assert data["image"][0].std() > 5  # a picture of something, not a blank frame


def test_render_episodes_subset(demos):
    data = render_episodes(demos, [1], image_size=32)
    rows = demos["episode"] == 1
    assert np.all(data["episode"] == 1) and len(data["image"]) == rows.sum()
    assert np.abs(data["proprio"] - demos["state"][rows][:, PROPRIO]).max() < 1e-5


def test_render_episodes_records_the_experts_clean_label_for_every_step(demos):
    data = render_episodes(demos, [0, 1], image_size=None)  # a replay without the camera
    m = len(demos["state"])
    assert "image" not in data
    assert np.abs(data["proprio"] - demos["state"][:, PROPRIO]).max() < 1e-5  # the replay stays exact
    assert np.array_equal(data["action"], demos["action"])  # the executed actions are what moved the robot
    assert data["expert"].shape == (m, 4) and data["expert"].dtype == np.float32
    assert data["perturbed"].shape == (m,) and data["perturbed"].dtype == bool
    calm, noisy = ~data["perturbed"], data["perturbed"]
    assert calm.any() and noisy.any()
    assert np.abs(data["expert"][calm] - data["action"][calm]).max() <= 1e-6  # no noise was added: the same action
    assert np.all(np.abs(data["expert"][noisy] - data["action"][noisy]).max(axis=1) > 0)  # noise was added
    assert np.abs(data["expert"]).max() <= 1.0
    with_images = render_episodes(demos, [0], image_size=32)
    rows = demos["episode"] == 0
    assert np.array_equal(with_images["expert"], data["expert"][rows])
    assert np.array_equal(with_images["perturbed"], data["perturbed"][rows])


def test_render_episodes_refuses_a_noise_level_that_is_not_the_collectors(demos):
    # the noise level fixes each episode's approach height, offset, travel height and speed: a wrong one gives
    # clean labels that disagree with the executed action even where no noise was added
    with pytest.raises(ValueError, match="noise"):
        render_episodes(demos, [0], image_size=None, noise=0.1)


def test_image_tensor():
    image = np.random.default_rng(0).integers(0, 256, size=(2, 32, 32, 3), dtype=np.uint8)
    x = image_tensor(image)
    assert x.shape == (2, 3, 32, 32) and x.dtype == torch.float32 and 0 <= x.min() and x.max() <= 1
    assert image_tensor(image[0]).shape == (1, 3, 32, 32)


# ---- the model ----

@pytest.mark.parametrize("head", HEADS)
def test_prefix_shape_loss_and_gradients(head):
    torch.manual_seed(0)
    model = TinyVLA(head=head, **SMALL)
    image, text, proprio, chunk, pad_mask = small_batch()
    prefix = model.prefix(image, text, proprio)
    assert prefix.shape == (6, 16 + 8 + 2, 32)  # patches, words, the state token and the read-out token
    loss = model.loss(image, text, proprio, chunk, pad_mask)
    assert loss.ndim == 0 and torch.isfinite(loss)
    loss.backward()
    head_weight = model.to_logits.weight if head == "tokens" else model.velocity[-1].weight
    for name, weight in [("stem", model.stem[0].weight), ("projector", model.projector.weight),
                         ("transformer", model.blocks[0].qkv.weight),
                         ("words", model.words.weight), ("state", model.state.weight), ("head", head_weight)]:
        assert weight.grad is not None and weight.grad.abs().sum() > 0, name


@pytest.mark.parametrize("head", HEADS)
def test_loss_ignores_padded_steps(head):
    torch.manual_seed(0)
    model = TinyVLA(head=head, **SMALL)
    image, text, proprio, chunk, pad_mask = small_batch()
    changed = chunk.clone()
    changed[0, 4:] = -chunk[0, 4:]  # only the padded steps of sample 0 differ
    losses = []
    for c in (chunk, changed):
        torch.manual_seed(1)  # the same noise and times for the flow head
        losses.append(model.loss(image, text, proprio, c, pad_mask).item())
    if head == "flow":  # padded steps are inputs of the velocity network but never targets
        pad_mask_all = torch.ones_like(pad_mask)
        assert model.loss(image, text, proprio, chunk, pad_mask_all).item() == 0.0
    else:
        full = model.loss(image, text, proprio, changed, torch.zeros_like(pad_mask)).item()
        assert losses[0] != full
        # teacher forcing feeds earlier tokens in: padded tokens come last in a chunk, so nothing unpadded sees them
        assert losses[0] == pytest.approx(losses[1], rel=1e-5)


@pytest.mark.parametrize("head", HEADS)
def test_act_shape_range_and_determinism(head):
    torch.manual_seed(0)
    model = TinyVLA(head=head, **SMALL)
    image, text, proprio, _, _ = small_batch()
    a = model.act(image, text, proprio, generator=torch.Generator().manual_seed(3))
    b = model.act(image, text, proprio, generator=torch.Generator().manual_seed(3))
    assert a.shape == (6, 8, 4) and a.dtype == torch.float32
    assert torch.isfinite(a).all() and a.min() >= -1 and a.max() <= 1
    assert torch.equal(a, b)
    greedy = model.act(image, text, proprio)
    assert greedy.shape == (6, 8, 4) and torch.isfinite(greedy).all() and greedy.abs().max() <= 1


@pytest.mark.parametrize("head", HEADS)
@pytest.mark.parametrize("damage", ["huge weights", "nan output", "nan everywhere", "inf output"])
def test_act_stays_finite_and_in_range_when_the_network_outputs_garbage(head, damage):
    torch.manual_seed(0)
    model = TinyVLA(head=head, **SMALL)
    last = model.to_logits if head == "tokens" else model.velocity[-1]
    with torch.no_grad():
        if damage == "huge weights":
            for p in model.parameters():
                p.mul_(1e4)
        elif damage == "nan output":
            last.bias.fill_(float("nan"))
        elif damage == "inf output":
            last.bias[::2] = float("inf")
            last.bias[1::2] = float("-inf")
        else:
            for p in model.parameters():
                p.fill_(float("nan"))
    image, text, proprio, _, _ = small_batch()
    for generator in (None, torch.Generator().manual_seed(0)):
        actions = model.act(image, text, proprio, generator=generator)
        assert actions.shape == (6, 8, 4)
        assert torch.isfinite(actions).all() and actions.min() >= -1 and actions.max() <= 1
        if damage != "huge weights":  # every number that is not finite, NaN or infinite, becomes 0
            assert torch.all(actions == 0)  # the documented fallback: stand still, fingers open


def test_flow_head_turns_infinite_values_into_zero_not_full_speed():
    # one Euler step: an infinite velocity stays infinite (with more steps the next one turns it into NaN)
    torch.manual_seed(0)
    model = TinyVLA(head="flow", **SMALL)
    with torch.no_grad():
        model.velocity[-1].bias[::2] = float("inf")
        model.velocity[-1].bias[1::2] = float("-inf")
    image, text, proprio, _, _ = small_batch()
    actions = model.act(image, text, proprio, generator=torch.Generator().manual_seed(0), steps=1)
    assert torch.all(actions == 0)  # +inf is not "full speed, gripper closed": it is stand still, fingers open


@pytest.mark.parametrize("head", HEADS)
def test_attention_to_patches_is_a_distribution_over_patches(head):
    torch.manual_seed(0)
    model = TinyVLA(head=head, **SMALL)
    image, text, proprio, _, _ = small_batch()
    attention = model.attention_to_patches(image, text, proprio)
    assert attention.shape == (6, 4, 4) and attention.min() >= 0
    assert torch.allclose(attention.sum(dim=(1, 2)), torch.ones(6), atol=1e-5)
    # real attention weights: they change with the instruction, and equal the last layer's read-out row
    other = model.attention_to_patches(image, text.flip(0), proprio)
    assert not torch.allclose(attention, other)
    model.blocks[-1].keep_attention = True
    model.prefix(image, text, proprio)
    row = model.blocks[-1].attention[:, :, -1, :16].mean(1)
    assert torch.allclose(attention.flatten(1), row / row.sum(1, keepdim=True), atol=1e-6)


@pytest.mark.parametrize("head", HEADS)
def test_blocks_keep_attention_only_when_asked(head):
    torch.manual_seed(0)
    model = TinyVLA(head=head, **SMALL).train()
    batch = small_batch()
    model.loss(*batch).backward()
    assert all(block.attention is None for block in model.blocks)  # a training step leaves nothing behind
    model.attention_to_patches(*batch[:3])
    assert all(block.attention is None and not block.keep_attention for block in model.blocks)
    model.blocks[-1].keep_attention = True
    model.prefix(*batch[:3])  # with gradients on: what is kept is a detached copy
    assert model.blocks[-1].attention is not None and not model.blocks[-1].attention.requires_grad
    assert all(block.attention is None for block in model.blocks[:-1])


def test_token_head_never_reads_a_later_action_token():
    torch.manual_seed(0)
    model = TinyVLA(head="tokens", **SMALL)
    image, text, proprio, chunk, _ = small_batch(n=2)
    tokens = model.tokenizer.encode(chunk).flatten(1)
    logits = model.token_logits(image, text, proprio, tokens)
    assert logits.shape == (2, 32, 64)
    changed = tokens.clone()
    changed[:, 20:] = (changed[:, 20:] + 7) % 64
    again = model.token_logits(image, text, proprio, changed)
    assert torch.allclose(logits[:, :21], again[:, :21], atol=1e-5)  # the prediction of token 20 has seen tokens 0-19
    assert not torch.allclose(logits[:, 21:], again[:, 21:], atol=1e-5)
    # decoding one token at a time agrees with teacher forcing on its own output
    decoded = model.act(image, text, proprio)
    greedy = model.tokenizer.encode(decoded).flatten(1)
    assert torch.equal(model.token_logits(image, text, proprio, greedy).argmax(-1), greedy)


def test_bad_arguments():
    with pytest.raises(ValueError, match="head"):
        TinyVLA(head="diffusion", **SMALL)
    with pytest.raises(ValueError, match="patch"):
        TinyVLA(image_size=32, patch=6)


# ---- training ----

@pytest.mark.slow  # 300 optimiser steps per head: 15 to 50 s each, depending on how busy the machine is
@pytest.mark.parametrize("head", HEADS)
def test_overfits_64_fixed_samples(head):
    # 64 fixed samples whose action is set by the instruction: the loss can only fall by reading the words.
    # (Random actions would do for the token head; a flow-matching loss on them falls far more slowly.)
    data = fake_data(64, by_instruction=True)
    model, log = vla_train(data, head, steps=300, batch_size=64, lr=5e-3, augment=False, device="cpu", seed=0,
                           **SMALL)
    loss = np.array(log["loss"])
    assert len(loss) == 300 and np.all(np.isfinite(loss))
    assert loss[-20:].mean() < loss[:3].mean() / 10
    assert isinstance(model, TinyVLA) and model.head == head and not model.training
    # and the trained model acts on the instruction: each task's chunk is near that task's action
    image = image_tensor(data["image"][[0, 63]])
    text = torch.from_numpy(np.stack([tokenize(instruction(t)) for t in (("red", "yellow"), ("green", "purple"))]))
    proprio = torch.from_numpy(data["proprio"][[0, 63]])
    chunk = model.act(image, text, proprio, generator=torch.Generator().manual_seed(0))
    assert (chunk - torch.from_numpy(data["action"][[0, 63]])[:, None]).abs().mean() < 0.15


@pytest.mark.slow  # 300 optimiser steps of the token head: about 25 s
def test_token_head_fits_random_actions_through_the_image():
    # 64 frames with random actions, one instruction and one hand state: only the image tells the frames apart.
    # The chunk is one step (horizon 1). With longer chunks teacher forcing gives the model the chunk's earlier
    # actions, and since the chunks of neighbouring frames overlap those identify the frame without the image:
    # with horizon 8 the loss falls by more than 10 with the images swapped around just as well.
    # Here only the first of the four tokens needs the image, so without it the loss stays above ln(64) / 4 = 1.04.
    data = fake_data(64)
    data["task"][:] = [0, 0]
    data["proprio"][:] = 0.25
    model, log = vla_train(data, "tokens", steps=300, batch_size=64, lr=2e-3, augment=False, device="cpu", seed=0,
                           **{**SMALL, "d_model": 64, "horizon": 1})
    loss = np.array(log["loss"])
    assert loss[-20:].mean() < loss[:3].mean() / 10 and loss[-20:].mean() < 1.04 / 2
    # the fit lives in the image path: the same frames with their images swapped around are not fitted
    image, text = image_tensor(data["image"]), torch.from_numpy(np.stack([tokenize(instruction(TASKS[0]))] * 64))
    proprio, action = torch.from_numpy(data["proprio"]), torch.from_numpy(data["action"])
    rows, pad = (torch.from_numpy(x) for x in make_chunk_index(data["episode"], model.horizon))
    with torch.no_grad():
        fitted = model.loss(image, text, proprio, action[rows], pad).item()
        swapped = model.loss(image.roll(1, dims=0), text, proprio, action[rows], pad).item()
    assert swapped > 5 * fitted


def test_train_uses_clean_labels_unless_told_otherwise():
    data = fake_data(64)
    data["expert"] = np.clip(0.5 * data["action"] + 0.2, -1, 1).astype(np.float32)  # labels unlike the executed ones
    kwargs = dict(steps=3, batch_size=8, device="cpu", seed=4, **SMALL)
    _, default = vla_train(data, "flow", **kwargs)
    _, clean = vla_train(data, "flow", labels="expert", **kwargs)
    _, executed = vla_train(data, "flow", labels="executed", **kwargs)
    assert default["loss"] == clean["loss"] and clean["loss"] != executed["loss"]
    assert default["labels"] == "expert" and executed["labels"] == "executed"
    swapped = dict(data, action=data["expert"], expert=data["action"])
    assert vla_train(swapped, "flow", labels="executed", **kwargs)[1]["loss"] == clean["loss"]
    with pytest.raises(ValueError, match="labels"):
        vla_train(data, "flow", labels="noisy", **kwargs)
    without = {key: value for key, value in data.items() if key != "expert"}
    with pytest.raises(ValueError, match="clean labels"):
        vla_train(without, "flow", **kwargs)


def test_train_shift_size_is_a_parameter():
    data = fake_data(64)
    kwargs = dict(steps=3, batch_size=8, device="cpu", seed=4, **SMALL)
    _, plain = vla_train(data, "flow", augment=False, **kwargs)
    _, zero = vla_train(data, "flow", shift=0, **kwargs)
    _, one = vla_train(data, "flow", shift=1, **kwargs)
    _, default = vla_train(data, "flow", **kwargs)
    _, four = vla_train(data, "flow", shift=4, **kwargs)
    assert plain["loss"] == zero["loss"] and default["loss"] == four["loss"] and one["loss"] != four["loss"]
    assert default["shift"] == 4 and zero["shift"] == 0


def test_random_shift_moves_each_image_by_at_most_max_shift():
    image = torch.from_numpy(np.random.default_rng(0).integers(0, 256, size=(16, 12, 12, 3), dtype=np.uint8))
    shifted = random_shift(image, 1, torch.Generator().manual_seed(0))
    padded = torch.nn.functional.pad(image.permute(0, 3, 1, 2).float(), (1, 1, 1, 1), mode="replicate")
    for b in range(16):
        options = [padded[b, :, 1 + dr:13 + dr, 1 + dc:13 + dc] for dr in (-1, 0, 1) for dc in (-1, 0, 1)]
        assert any(torch.equal(shifted[b].permute(2, 0, 1).float(), o) for o in options)
    assert torch.equal(random_shift(image, 0, torch.Generator().manual_seed(0)), image)


def test_train_restricts_tasks_and_is_deterministic():
    data = fake_data(64)
    kwargs = dict(steps=3, batch_size=8, device="cpu", seed=4, **SMALL)
    _, log = vla_train(data, "flow", tasks=[("red", "yellow")], **kwargs)
    assert log["samples"] == 32  # the green cube's episode is left out
    _, again = vla_train(data, "flow", tasks=[("red", "yellow")], **kwargs)
    assert log["loss"] == again["loss"]
    with pytest.raises(ValueError, match="no training samples"):
        vla_train(data, "flow", tasks=[("blue", "yellow")], **kwargs)


# Recorded from vla_train at commit fd87f05, before snapshots and resuming existed: fake_data(64), 6 steps, batch 8,
# seed 4, SMALL, the default shift of 4 and learning rate, one CPU thread.
BEFORE_SNAPSHOTS = {
    "flow": dict(loss=[1.235658049583435, 1.4524909257888794, 1.5275688171386719, 1.4754201173782349,
                       1.3334983587265015, 1.5038875341415405],
                 weight_sum=192.78399282317582, weight_abs_sum=16078.988032265397),
    "tokens": dict(loss=[4.248471736907959, 4.300894737243652, 4.269525051116943, 4.263141632080078,
                         4.226902484893799, 4.2146501541137695],
                   weight_sum=223.86333201836578, weight_abs_sum=8840.053845166603),
}


@pytest.mark.parametrize("head", HEADS)
def test_an_uninterrupted_run_gives_the_numbers_recorded_before_snapshots_existed(head):
    model, log = vla_train(fake_data(64), head, steps=6, batch_size=8, device="cpu", seed=4, **SMALL)
    state = model.state_dict().values()
    expected = BEFORE_SNAPSHOTS[head]
    # Equal to the last bit on the machine the numbers came from; another processor's arithmetic differs from the
    # seventh digit on (measured on Apple silicon: 3e-7), and a change to the training would move the first digits.
    assert log["loss"] == pytest.approx(expected["loss"], rel=1e-5)
    assert float(sum(v.double().sum() for v in state)) == pytest.approx(expected["weight_sum"], rel=1e-5)
    assert float(sum(v.double().abs().sum() for v in state)) == pytest.approx(expected["weight_abs_sum"], rel=1e-5)
    assert log["resumed_at"] == []


def snapshot_through_a_file(path):
    """A checkpoint hook that writes every snapshot to path, as torch.save does, and stops after step 3."""
    def hook(step, state):
        torch.save(state(), path)
        return step == 3
    return hook


@pytest.mark.parametrize("head", HEADS)
def test_a_stopped_and_resumed_run_is_bit_identical_to_an_uninterrupted_one(head, tmp_path):
    data, kwargs = fake_data(64), dict(steps=6, batch_size=8, device="cpu", seed=4, **SMALL)
    straight, straight_log = vla_train(data, head, **kwargs)
    path = tmp_path / "snapshot.pt"
    stopped, stopped_log = vla_train(data, head, checkpoint=snapshot_through_a_file(path), **kwargs)
    assert len(stopped_log["loss"]) == 3  # the hook said stop after step 3
    snapshot = torch.load(path, map_location="cpu", weights_only=True)  # only tensors, numbers, strings and lists
    assert snapshot["step"] == 3 and snapshot["log"]["loss"] == straight_log["loss"][:3]
    resumed, resumed_log = vla_train(data, head, resume=snapshot, **kwargs)
    assert resumed_log["loss"] == straight_log["loss"]  # every one of the six losses, exactly
    for (name, a), b in zip(straight.state_dict().items(), resumed.state_dict().values()):
        assert torch.equal(a, b), name
    assert resumed_log["resumed_at"] == [3] and straight_log["resumed_at"] == []
    assert resumed_log["seconds"] >= snapshot["log"]["seconds"]  # the time of both sessions


def test_the_checkpoint_hook_sees_every_step_and_a_snapshot_holds_everything_needed(tmp_path):
    seen = []

    def hook(step, state):
        seen.append(step)
        if step == 2:
            snapshot = state()
            assert set(snapshot) >= {"step", "settings", "model", "optimiser", "schedule", "generator", "torch_rng",
                                     "device", "device_rng", "log"}
            assert snapshot["settings"]["steps"] == 4 and snapshot["settings"]["model"]["head"] == "flow"
        return False

    _, log = vla_train(fake_data(64), "flow", steps=4, batch_size=8, device="cpu", seed=4, checkpoint=hook, **SMALL)
    assert seen == [1, 2, 3, 4] and len(log["loss"]) == 4


def test_resume_refuses_a_snapshot_made_with_other_settings(tmp_path):
    data, kwargs = fake_data(64), dict(steps=6, batch_size=8, device="cpu", seed=4, **SMALL)
    path = tmp_path / "snapshot.pt"
    vla_train(data, "flow", checkpoint=snapshot_through_a_file(path), **kwargs)
    snapshot = torch.load(path, map_location="cpu", weights_only=True)
    for change in (dict(lr=1e-3), dict(steps=8), dict(seed=5), dict(shift=1), dict(labels="executed")):
        with pytest.raises(ValueError, match="other settings"):
            vla_train(data, "flow", resume=snapshot, **{**kwargs, **change})
    with pytest.raises(ValueError, match="other settings"):
        vla_train(data, "tokens", resume=snapshot, **kwargs)


def test_pasted_sources_run_in_the_notebooks_namespace(demos, tmp_path):
    # The notebook pastes the source of these functions and classes into cells. Its namespace holds np, torch, nn,
    # F, dataclass, time, pathlib, r101.core's helpers and the names earlier cells import from the environment, the
    # expert and perception, nothing else: no shown function may read a module-level name of r101.learn.vla.
    import builtins
    import dataclasses
    import dis
    import inspect
    import time
    import r101.core as core
    import r101.envs.tabletop as tabletop
    import r101.expert as expert
    import r101.learn.vla as vla
    import r101.perception as perception
    namespace = {"np": np, "torch": torch, "nn": torch.nn, "F": torch.nn.functional,
                 "dataclass": dataclasses.dataclass, "time": time, "pathlib": pathlib}
    for module in (core, tabletop, expert, perception):
        namespace.update({name: getattr(module, name) for name in module.__all__})
    shown = [name for name in vla.__all__
             if inspect.isfunction(getattr(vla, name)) or inspect.isclass(getattr(vla, name))]
    assert set(vla.__all__) - set(shown) == {"VOCAB"}

    def codes(obj):
        found = []
        members = vars(obj).values() if inspect.isclass(obj) else [obj]
        for member in members:
            member = getattr(member, "__func__", member)
            if inspect.isfunction(member):
                stack = [inspect.unwrap(member).__code__]
                while stack:
                    code = stack.pop()
                    found.append(code)
                    stack += [c for c in code.co_consts if inspect.iscode(c)]
        return found

    pasted_names = set(namespace) | set(shown) | set(dir(builtins))
    for name in shown:
        read = {ins.argval for code in codes(getattr(vla, name)) for ins in dis.get_instructions(code)
                if ins.opname in ("LOAD_GLOBAL", "LOAD_NAME")}
        assert read <= pasted_names, f"{name} reads {sorted(read - pasted_names)}, which a notebook cell lacks"
    for name in shown:
        exec(inspect.getsource(getattr(vla, name)), namespace)
    assert inspect.signature(namespace["tokenize"]).parameters["vocab"].default == tuple(VOCAB)
    assert inspect.signature(namespace["TinyVLA"]).parameters["n_words"].default == len(VOCAB)

    # and the pasted versions compute what the module's do
    assert np.array_equal(namespace["tokenize"]("put the red cube in the yellow zone"),
                          tokenize("put the red cube in the yellow zone"))
    data = fake_data(32)
    pasted, pasted_log = namespace["vla_train"](data, "flow", steps=2, batch_size=8, device="cpu", seed=0, **SMALL)
    module, module_log = vla_train(data, "flow", steps=2, batch_size=8, device="cpu", seed=0, **SMALL)
    assert pasted_log["loss"] == module_log["loss"]
    tasks = [("red", "yellow")]
    a = namespace["evaluate_vla"](pasted, 1, tasks, device="cpu", max_steps=4)
    b = evaluate_vla(module, 1, tasks, device="cpu", max_steps=4)
    assert a["episodes"] == b["episodes"]
    shares = namespace["attention_on_cubes"](pasted, tasks, scenes=1)["share"]
    assert np.allclose(shares, attention_on_cubes(module, tasks, scenes=1)["share"])
    replay = namespace["render_episodes"](demos, [0], image_size=None)
    assert np.array_equal(replay["expert"], render_episodes(demos, [0], image_size=None)["expert"])
    namespace["save_vla"](pasted, tmp_path / "pasted.pt", {"steps": 2})
    assert namespace["load_vla"](tmp_path / "pasted.pt")[1] == {"steps": 2}


def test_evaluation_seeds_are_a_parameter_with_the_documented_default():
    import inspect
    for function in (evaluate_vla, attention_on_cubes):
        assert inspect.signature(function).parameters["seed_base"].default == EVAL_SEED_BASE == 2 ** 31
    torch.manual_seed(0)
    model = TinyVLA(head="flow", **SMALL)
    result = evaluate_vla(model, 1, [("red", "yellow")], seed=1, device="cpu", max_steps=2, seed_base=10)
    assert result["episodes"][0]["seed"] == 10 + 1000


def test_attention_shares_are_named_as_shares_of_the_attention_on_the_image():
    for function in (attention_on_cubes, TinyVLA.attention_to_patches):
        assert "attention on the image" in " ".join(function.__doc__.split())


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("head", HEADS)
def test_runs_on_every_device(head, device):
    torch.manual_seed(0)
    model = TinyVLA(head=head, **SMALL).to(device)
    batch = small_batch(device=device)
    optimiser = torch.optim.AdamW(model.parameters(), lr=1e-3)
    loss = model.loss(*batch)
    optimiser.zero_grad()
    loss.backward()
    optimiser.step()
    assert torch.isfinite(loss) and loss.dtype == torch.float32
    actions = model.act(*batch[:3], generator=torch.Generator().manual_seed(0))
    assert actions.device.type == device and actions.dtype == torch.float32 and actions.abs().max() <= 1
    assert model.attention_to_patches(*batch[:3]).shape == (6, 4, 4)
    trained, log = vla_train(fake_data(32), head, steps=2, batch_size=8, device=device, seed=0, **SMALL)
    assert next(trained.parameters()).device.type == device and np.all(np.isfinite(log["loss"]))


# ---- checkpoints and evaluation ----

@pytest.mark.parametrize("head", HEADS)
def test_checkpoint_round_trip(head, tmp_path):
    model, _ = vla_train(fake_data(32), head, steps=2, batch_size=8, device="cpu", seed=0, **SMALL)
    path = tmp_path / "vla.pt"
    save_vla(model, path, metrics={"success": 0.5})
    saved = torch.load(path, map_location="cpu", weights_only=True)
    assert set(saved) == {"state_dict", "config", "metrics"} and saved["config"]["head"] == head
    loaded, metrics = load_vla(path)
    assert metrics == {"success": 0.5} and not loaded.training
    image, text, proprio, _, _ = small_batch()
    a = model.act(image, text, proprio, generator=torch.Generator().manual_seed(7))
    b = loaded.act(image, text, proprio, generator=torch.Generator().manual_seed(7))
    assert torch.equal(a, b)


def test_load_missing_checkpoint_names_the_file_and_the_command(tmp_path):
    with pytest.raises(FileNotFoundError, match=r"nowhere\.pt.*tools/train"):
        load_vla(tmp_path / "nowhere.pt")
    for head in HEADS:  # a shipped file's name: the registry entry that writes it
        with pytest.raises(FileNotFoundError, match=rf"tinyvla_{head}\.pt is missing; rebuild it with "
                                                    rf"`python tools/train/nb5\.py tinyvla_{head}`$"):
            load_vla(tmp_path / f"tinyvla_{head}.pt")


@pytest.mark.parametrize("head", HEADS)
def test_evaluate_untrained_model_ends_cleanly(head):
    torch.manual_seed(0)
    model = TinyVLA(head=head, **SMALL)
    tasks = [("red", "yellow"), ("blue", "purple")]
    result = evaluate_vla(model, 1, tasks, seed=0, device="cpu", record=True, max_steps=12)
    assert set(result["per_task"]) == set(tasks) and result["success"] == 0.0
    assert len(result["episodes"]) == 2 and len(result["frames"]) == 2
    assert result["frames"][0].shape[1:] == (32, 32, 3) and result["frames"][0].dtype == np.uint8
    assert result["episodes"][0]["instruction"] == "put the red cube in the yellow zone"
    assert result["episodes"][0]["reason"] in ("time limit", "cube left the table")
    again = evaluate_vla(model, 1, tasks, seed=0, device="cpu", max_steps=12)
    assert "frames" not in again and again["per_task"] == result["per_task"]
    assert [e["seed"] for e in again["episodes"]] == [e["seed"] for e in result["episodes"]]


# ---- where the cubes are in the image, and how much attention they get ----

@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_cube_patches_cover_each_cube_in_a_rendered_frame(seed):
    env = PickPlace(image_size=96)
    image = env.reset(seed=EVAL_SEED_BASE + seed, task=("red", "yellow"))["image"].astype(float) / 255
    patches = image.reshape(12, 8, 12, 8, 3).mean(axis=(1, 3))  # (12, 12, 3): mean colour of each 8 x 8 patch
    masks = [cube_patches(env, colour, 12) for colour in CUBE_COLOURS]
    for channel, (colour, mask) in enumerate(zip(CUBE_COLOURS, masks)):
        # a cube is 9 to 14 pixels across in this view: its box covers 2 x 2 to 3 x 4 patches of 8 pixels
        assert mask.shape == (12, 12) and mask.dtype == bool and 4 <= mask.sum() <= 12, colour
        # how red (green, blue) a patch is: that channel above the larger of the other two
        score = patches[..., channel] - np.delete(patches, channel, axis=2).max(axis=2)
        assert mask.ravel()[score.argmax()], f"the most {colour} patch is not among the {colour} cube's patches"
    assert not (masks[0] & masks[1]).any() and not (masks[0] & masks[2]).any() and not (masks[1] & masks[2]).any()


def test_attention_on_cubes_reports_shares_on_the_named_and_the_other_cubes():
    torch.manual_seed(0)
    model = TinyVLA(head="flow", **SMALL)
    tasks = [("red", "yellow"), ("green", "purple")]
    result = attention_on_cubes(model, tasks, scenes=2, seed=0)
    share = result["share"]
    assert share.shape == (2, 3) and np.all(share >= 0) and np.all(share.sum(axis=1) <= 1 + 1e-6)
    named = [share[i, CUBE_COLOURS.index(cube)] for i, (cube, _) in enumerate(tasks)]
    other = [share[i, j] for i, (cube, _) in enumerate(tasks) for j in range(3) if j != CUBE_COLOURS.index(cube)]
    assert result["named"] == pytest.approx(np.mean(named)) and result["other"] == pytest.approx(np.mean(other))
    assert 0 < result["uniform"] < 1  # the share an even spread over the patches would give a cube
    assert result["tasks"] == tasks and result["scenes"] == 2
    assert all(block.attention is None for block in model.blocks)


# ---- the training script ----

def test_the_script_writes_a_model_only_to_out_and_never_into_checkpoints(script, tmp_path):
    bar, below, out = script.THRESHOLD, script.THRESHOLD - 0.01, str(tmp_path / "model.pt")
    assert script.CHECKPOINTS == os.path.join(script.ROOT, "checkpoints")
    # (where to write, whether the write is forced): the success bar alone decides, never the attention; without
    # --out nothing is written, whatever the seeds: the registry tools/train/nb5.py writes checkpoints/
    assert script.destination("flow", bar, force=False, out=None) == (None, False)
    assert script.destination("flow", below, force=False, out=None) == (None, False)
    assert script.destination("flow", 1.0, force=False, out=out) == (out, False)
    assert script.destination("flow", bar, force=False, out=out) == (out, False)
    assert script.destination("flow", below, force=False, out=out) == (None, False)
    assert script.destination("flow", below, force=True, out=out) == (out, True)
    with pytest.raises(ValueError, match="--out"):
        script.destination("flow", below, force=True, out=None)
    with pytest.raises(ValueError, match="checkpoints"):
        script.destination("flow", 1.0, force=False, out=os.path.join(script.CHECKPOINTS, "tinyvla_flow.pt"))
    assert not hasattr(script, "ATTENTION_THRESHOLD") and not hasattr(script, "may_write")


def test_the_token_heads_bar_is_reported_not_required(script, tmp_path):
    # P5-R12: THRESHOLD is the flow head's bar (and the plan's, for the pair: at least one head reaches it); the token
    # head ships as Part 19's comparison whatever its success, so --out keeps it at any success, never "forced"
    out = str(tmp_path / "model.pt")
    assert script.head_bar("flow") == script.THRESHOLD and script.head_bar("tokens") is None
    for success in (0.0, 0.3375, 1.0):
        assert script.destination("tokens", success, force=False, out=None) == (None, False)  # the registry writes
        assert script.destination("tokens", success, force=False, out=out) == (out, False)
    with pytest.raises(ValueError, match="--out"):
        script.destination("tokens", 0.0, force=True, out=None)
    below = script.THRESHOLD - 0.01  # the flow head's rule is unchanged
    assert script.destination("flow", below, force=False, out=out) == (None, False)
    with pytest.raises(KeyError):
        script.head_bar("words")


def test_a_final_seed_run_writes_nothing_into_checkpoints_and_names_the_registry_before_and_after(
        script, tiny_cache, run_script, tmp_path, capsys):
    run = tmp_path / "run"
    assert run_script(["--head", "tokens", "--steps", "2", "--data-dir", tiny_cache[0], "--run-dir", run, *TINY]) == 0
    out = capsys.readouterr().out
    # said before training (so that nobody trains for an hour by mistake) and after the evaluation
    assert out.count("python tools/train/nb5.py tinyvla_tokens") == 2 and "NOT written" in out
    assert out.index("nb5.py tinyvla_tokens") < out.index("training head") and not (tmp_path / "checkpoints").exists()
    # the token head has no bar (P5-R12): --out keeps the model whatever its success, and it is not "forced"
    assert run_script(["--evaluate", run / "model.pt", "--out", tmp_path / "kept.pt", *TINY]) == 0
    written, metrics = load_saved(tmp_path / "kept.pt")
    state, _ = load_saved(run / "model.pt")
    assert all(torch.equal(a, b) for a, b in zip(written.values(), state.values()))  # the saved run's weights
    assert metrics["success"] < script.THRESHOLD and metrics["eval_seed_kind"] == "final"
    assert metrics["forced"] is False and metrics["steps"] == 2
    out = capsys.readouterr().out
    assert "wrote" in out and "kept.pt" in out and "reported, not required" in out and "NOT written" not in out
    assert not (tmp_path / "checkpoints").exists()
    # development seeds still only report, also for the token head
    assert run_script(["--evaluate", run / "model.pt", "--eval-seed", "1", *TINY]) == 0
    assert "an evaluation on development seeds only reports" in capsys.readouterr().out


def test_the_command_line_refuses_force_without_out_and_out_into_checkpoints(script, tmp_path, capsys, monkeypatch):
    monkeypatch.chdir(script.ROOT)  # where the course's commands run: a relative --out starts from here
    for argv in (["--head", "flow", "--force"],
                 ["--head", "flow", "--force", "--out", os.path.join(script.CHECKPOINTS, "x.pt")],
                 ["--head", "flow", "--out", os.path.join(script.ROOT, "scratch", "..", "checkpoints", "x.pt")],
                 ["--head", "flow", "--out", "checkpoints/tinyvla_flow.pt"],
                 ["--evaluate", "model.pt", "--out", script.CHECKPOINTS],
                 ["--head", "flow", "--run-dir", os.path.join(script.CHECKPOINTS, "run")],
                 ["--head", "flow", "--data-dir", script.CHECKPOINTS],
                 ["--resume", str(tmp_path), "--evaluate", "model.pt"],
                 ["--head", "flow", "--threads", "0"]):
        with pytest.raises(SystemExit) as stop:
            script.parse_args(argv)
        assert stop.value.code == 2, argv
    assert "--force needs --out" in capsys.readouterr().err
    args = script.parse_args(["--head", "flow", "--force", "--out", str(tmp_path / "model.pt")])
    assert args.force and args.eval_seed == 0  # the final seeds unless --eval-seed says otherwise


def test_every_result_line_names_the_kind_of_evaluation_seed(script):
    assert script.seed_kind(0) == "final" and script.seed_kind(1) == script.seed_kind(7) == "development"
    per_task = {task: 0.5 for task in TASKS}
    for eval_seed, words in ((0, "final evaluation seeds"), (1, "development seeds")):
        lines = script.describe_success(per_task, 20, eval_seed)
        assert len(lines) == 2 and all(words in line and f"eval seed {eval_seed}" in line for line in lines)
    attention = {"named": 0.2, "other": 0.1, "uniform": 0.05, "scenes": 50, "tasks": [TASKS[0]],
                 "share": np.ones((1, 3))}
    lines = script.describe_attention(attention, 1)
    assert "of its attention on the image" in lines[0] and "development seeds" in lines[0]
    doc = " ".join(script.__doc__.split())
    assert "--baseline --eval-seed 1" in doc and "--eval-seed 1" in doc and "--resume" in doc and "--evaluate" in doc


def test_snapshots_are_written_atomically_and_only_the_latest_two_are_kept(script, tmp_path, monkeypatch):
    run = tmp_path / "run"
    run.mkdir()
    for step in (2, 4, 6):
        path = script.write_snapshot(str(run), {"step": step, "weights": torch.full((3,), float(step))})
        assert path == str(run / f"snapshot-{step:07d}.pt")
    assert sorted(p.name for p in run.iterdir()) == ["snapshot-0000004.pt", "snapshot-0000006.pt"]
    assert script.latest_snapshot(str(run)) == str(run / "snapshot-0000006.pt")
    # a write that fails half-way leaves the earlier snapshots as they were and no file under the final name
    real_save = torch.save

    def broken_save(obj, path):
        with open(path, "wb") as f:
            f.write(b"half a snapshot")
        raise OSError("disk full")
    monkeypatch.setattr(script.torch, "save", broken_save)
    with pytest.raises(OSError, match="disk full"):
        script.write_snapshot(str(run), {"step": 8})
    monkeypatch.setattr(script.torch, "save", real_save)
    assert sorted(p.name for p in run.iterdir()) == ["snapshot-0000004.pt", "snapshot-0000006.pt"]
    assert torch.load(script.latest_snapshot(str(run)), weights_only=True)["step"] == 6
    (run / "snapshot-0000010.pt.tmp-123").write_bytes(b"left by a killed process")  # never taken for a snapshot
    assert script.latest_snapshot(str(run)) == str(run / "snapshot-0000006.pt")
    assert script.latest_snapshot(str(tmp_path / "empty")) is None


# A tiny run of the script itself: four demonstrations of 16 random frames, one per training task, in a cache file.
TINY = ["--image-size", "32", "--patch", "8", "--d-model", "32", "--n-layers", "2", "--n-heads", "2",
        "--demos", "4", "--batch-size", "8", "--workers", "1", "--episodes", "1", "--max-steps", "3", "--scenes", "1",
        "--threads", "1", "--device", "cpu"]


@pytest.fixture
def tiny_cache(script, tmp_path):
    """A data directory holding a cache file in build_dataset's format, under the name the script looks for."""
    rng = np.random.default_rng(0)
    tasks = [[CUBE_COLOURS.index(cube), ZONE_COLOURS.index(zone)] for cube, zone in script.TRAIN_TASKS]
    m = 16 * len(tasks)
    action = rng.uniform(-1, 1, size=(m, 4)).astype(np.float32)
    perturbed = rng.random(m) < 0.5
    data = {"image": rng.integers(0, 256, size=(m, 32, 32, 3), dtype=np.uint8),
            "proprio": rng.uniform(0, 0.5, size=(m, 4)).astype(np.float32), "action": action,
            "expert": np.where(perturbed[:, None], 0.5 * action, action).astype(np.float32), "perturbed": perturbed,
            "episode": np.repeat(np.arange(len(tasks)), 16), "task": np.repeat(tasks, 16, axis=0),
            "seed": np.arange(len(tasks)), "state": np.zeros((m, 15), np.float32),
            "layout": np.zeros((len(tasks), 5, 3))}
    directory = tmp_path / "data"
    directory.mkdir()
    np.savez(directory / script.cache_name(len(tasks), 0, 32, script.NOISE, script.TRAIN_TASKS), **data)
    return directory, data


@pytest.fixture
def run_script(script, tmp_path, monkeypatch):
    """main(argv) in this process, with checkpoints/ redirected to a temporary folder; restores threads and
    determinism afterwards. Returns main's exit code."""
    monkeypatch.setattr(script, "CHECKPOINTS", str(tmp_path / "checkpoints"))

    def run(argv):
        threads = torch.get_num_threads()
        try:
            return script.main([str(a) for a in argv])
        finally:
            torch.set_num_threads(threads)
            script.set_determinism(False)
    return run


def load_saved(path):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    return saved["state_dict"], saved["metrics"]


def test_a_run_always_saves_its_model_and_writes_it_elsewhere_only_to_out_at_the_bar(
        script, tiny_cache, run_script, tmp_path, monkeypatch, capsys):
    data_dir, data = tiny_cache
    run = tmp_path / "run"
    seen_threads = []
    real = script.vla_train

    def watching(*args, **kwargs):
        seen_threads.append(torch.get_num_threads())
        return real(*args, **kwargs)
    monkeypatch.setattr(script, "vla_train", watching)
    code = run_script(["--head", "flow", "--steps", "6", "--snapshot-every", "2", "--data-dir", data_dir,
                       "--run-dir", run, *TINY, "--threads", "2"])
    assert seen_threads == [2]
    # an untrained model misses the bar on the final seeds: exit code 1, nothing in checkpoints/, the model saved
    assert code == 1 and not (tmp_path / "checkpoints").exists()
    assert sorted(p.name for p in run.iterdir()) == ["model.pt", "run.json", "run.lock", "snapshot-0000004.pt",
                                                    "snapshot-0000006.pt", "train.log"]
    state, metrics = load_saved(run / "model.pt")
    assert metrics["steps"] == 6 and metrics["threads"] == 2 and metrics["resumed_at"] == []
    assert metrics["threads_per_session"] == [2] and metrics["exact_resume"] is True
    assert metrics["head"] == "flow" and metrics["labels"] == "expert" and metrics["shift"] == 4
    assert "success" not in metrics  # training metrics only: the evaluation is not part of the saved run
    # the same weights as vla_train called directly with the same settings (the snapshots change nothing)
    torch.set_num_threads(2)
    direct, log = real(data, "flow", 6, batch_size=8, lr=script.LR, tasks=script.TRAIN_TASKS, device="cpu", seed=0,
                       labels="expert", shift=4, image_size=32, patch=8, d_model=32, n_layers=2, n_heads=2, horizon=8)
    torch.set_num_threads(1)
    for (name, a), b in zip(direct.state_dict().items(), state.values()):
        assert torch.equal(a, b), name
    assert metrics["final_loss"] == pytest.approx(np.mean(log["loss"]))
    out = capsys.readouterr().out
    assert "success on the final evaluation seeds (eval seed 0" in out and "NOT written" in out
    assert "of its attention on the image" in out
    assert "snapshot at step 6" in (run / "train.log").read_text()

    # --evaluate: the same evaluation of the saved model, with the writing rule; nothing else is written
    monkeypatch.setattr(script, "THRESHOLD", 0.0)  # now even this model is "at the bar"
    assert run_script(["--evaluate", run / "model.pt", "--eval-seed", "1", *TINY]) == 0
    assert not (tmp_path / "checkpoints").exists()  # development seeds: report only
    assert "success on the development seeds (eval seed 1" in capsys.readouterr().out
    assert run_script(["--evaluate", run / "model.pt", "--eval-seed", "1", "--out", tmp_path / "dev.pt", *TINY]) == 0
    _, dev = load_saved(tmp_path / "dev.pt")
    assert dev["eval_seed_kind"] == "development" and dev["eval_seed"] == 1 and dev["forced"] is False
    capsys.readouterr()
    assert run_script(["--evaluate", run / "model.pt", *TINY]) == 0  # the final seeds, at the bar: nothing written
    assert not (tmp_path / "checkpoints").exists()
    assert "NOT written: checkpoints/tinyvla_flow.pt is built by python tools/train/nb5.py tinyvla_flow" in \
        capsys.readouterr().out
    assert run_script(["--evaluate", run / "model.pt", "--out", tmp_path / "final.pt", *TINY]) == 0
    written, final = load_saved(tmp_path / "final.pt")
    assert final["eval_seed_kind"] == "final" and final["forced"] is False and final["steps"] == 6
    assert set(final["attention_on_image"]) >= {"named", "other", "uniform", "scenes", "share", "measures"}
    assert final["threads"] == 2 and final["inference"]["cpu"]["threads"] == 1
    assert final["eval_workers"] == 1 and final["eval_threads_per_worker"] == 1 and "eval_threads" not in final
    assert all(torch.equal(a, b) for a, b in zip(written.values(), state.values()))
    monkeypatch.setattr(script, "THRESHOLD", 1.1)  # out of reach: --force with --out writes, and says so
    assert run_script(["--evaluate", run / "model.pt", "--force", "--out", tmp_path / "forced.pt", *TINY]) == 0
    assert load_saved(tmp_path / "forced.pt")[1]["forced"] is True
    assert run_script(["--evaluate", run / "model.pt", *TINY]) == 1  # below the bar on the final seeds


def test_a_fresh_run_refuses_a_run_directory_that_holds_a_run(script, tiny_cache, run_script, tmp_path):
    run = tmp_path / "run"
    argv = ["--head", "flow", "--steps", "2", "--data-dir", tiny_cache[0], "--run-dir", run, "--eval-seed", "1", *TINY]
    assert run_script(argv) == 0
    with pytest.raises(SystemExit) as stop:
        run_script(argv)
    assert stop.value.code == 2
    with pytest.raises(SystemExit):  # resuming keeps the run's training settings
        run_script(["--resume", run, "--lr", "0.01"])


@pytest.mark.parametrize("signum", [signal.SIGTERM, signal.SIGINT])
def test_a_signal_during_training_leaves_a_snapshot_and_the_resumed_run_is_bit_identical(
        script, tiny_cache, run_script, tmp_path, monkeypatch, signum):
    argv = ["--head", "flow", "--steps", "6", "--snapshot-every", "2", "--data-dir", tiny_cache[0], "--eval-seed", "1",
            *TINY]
    assert run_script([*argv, "--run-dir", tmp_path / "straight"]) == 0
    real = script.vla_train

    def interrupted(*args, checkpoint=None, **kwargs):
        def hook(step, state):
            if step == 3:  # the signal arrives during step 3; the handler only takes note of it
                signal.raise_signal(signum)
            return checkpoint(step, state)
        return real(*args, checkpoint=hook, **kwargs)
    monkeypatch.setattr(script, "vla_train", interrupted)
    stopped, handlers = tmp_path / "stopped", (signal.getsignal(signal.SIGTERM), signal.getsignal(signal.SIGINT))
    assert run_script([*argv, "--run-dir", stopped]) == 128 + signum
    assert sorted(p.name for p in stopped.iterdir() if p.suffix == ".pt") == ["snapshot-0000002.pt",
                                                                             "snapshot-0000003.pt"]
    assert (signal.getsignal(signal.SIGTERM), signal.getsignal(signal.SIGINT)) == handlers  # put back
    monkeypatch.setattr(script, "vla_train", real)
    assert run_script(["--resume", stopped, "--threads", "1"]) == 0
    straight_state, straight = load_saved(tmp_path / "straight" / "model.pt")
    resumed_state, resumed = load_saved(stopped / "model.pt")
    for (name, a), b in zip(straight_state.items(), resumed_state.values()):
        assert torch.equal(a, b), name
    assert resumed["loss_curve"] == straight["loss_curve"] and resumed["final_loss"] == straight["final_loss"]
    assert resumed["resumed_at"] == [3] and straight["resumed_at"] == []
    log = (stopped / "train.log").read_text()
    assert "stopped after step 3" in log and "resuming" in log and "from step 3" in log


@pytest.fixture
def inline_pools(script, monkeypatch):
    """Evaluation pools run their jobs here: returns the list of (processes asked for, threads of each job)."""
    pools = []

    class InlinePool:  # records the size asked for and each job's thread count, runs the jobs here
        def __init__(self, processes):
            self.processes = processes

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def map(self, function, jobs):
            pools.append((self.processes, sorted({job["threads"] for job in jobs})))
            return [function(job) for job in jobs]

    class Context:
        Pool = InlinePool
    monkeypatch.setattr(script.multiprocessing, "get_context", lambda method: Context())
    threads = torch.get_num_threads()
    yield pools
    torch.set_num_threads(threads)
    script.set_determinism(False)


def test_evaluation_starts_no_more_processes_than_the_workers_flag_allows(script, inline_pools):
    torch.manual_seed(0)
    model = TinyVLA(head="flow", **SMALL)
    torch.set_num_threads(16)  # a budget that does not limit the processes here
    for workers, expected in ((2, [(2, [8])]), (16, [(6, [2])]), (1, [])):
        inline_pools.clear()
        torch.set_num_threads(16)
        result = script.evaluate_parallel(model, 1, TASKS, 1, torch.device("cpu"), workers=workers, max_steps=2)
        assert inline_pools == expected and len(result["episodes"]) == len(TASKS)


def test_the_evaluation_never_uses_more_threads_in_total_than_the_thread_count(script, inline_pools, capsys):
    torch.manual_seed(0)
    model = TinyVLA(head="flow", **SMALL)
    # (threads, --workers) -> processes, threads in each; processes * threads never exceeds the thread count
    for budget, workers, processes, each in ((4, 6, 4, 1), (8, 6, 6, 1), (2, 6, 2, 1), (12, 3, 3, 4), (16, 2, 2, 8),
                                             (1, 6, 1, 1), (3, 1, 1, 3)):
        inline_pools.clear()
        torch.set_num_threads(budget)
        result = script.evaluate_parallel(model, 1, TASKS, 1, torch.device("cpu"), workers=workers, max_steps=2)
        assert (result["workers"], result["threads_per_worker"]) == (processes, each), (budget, workers)
        assert result["workers"] * result["threads_per_worker"] <= budget
        assert inline_pools == ([] if processes == 1 else [(processes, [each])])
        out = capsys.readouterr().out
        if processes < min(workers, len(TASKS)):  # fewer processes than --workers asked for: one line says why
            assert len(out.strip().splitlines()) == 1
            assert f"{processes} process" in out and f"{budget} CPU thread" in out and f"--workers {workers}" in out
        else:
            assert out == ""


# ---- resuming and evaluating long runs safely ----

def stop_during(script, monkeypatch, step, signum=signal.SIGTERM):
    """Make the script's training receive signum during `step` (the handler takes note; a snapshot follows).
    Returns the real vla_train, to put back."""
    real = script.vla_train

    def interrupted(*args, checkpoint=None, **kwargs):
        def hook(s, state):
            if s == step:
                signal.raise_signal(signum)
            return checkpoint(s, state)
        return real(*args, checkpoint=hook, **kwargs)
    monkeypatch.setattr(script, "vla_train", interrupted)
    return real


def watch_threads(script, monkeypatch, real):
    """Put back the real vla_train, recording the CPU thread count each call starts with."""
    seen = []

    def watching(*args, **kwargs):
        seen.append(torch.get_num_threads())
        return real(*args, **kwargs)
    monkeypatch.setattr(script, "vla_train", watching)
    return seen


def stopped_and_straight(script, run_script, monkeypatch, tmp_path, argv):
    """A run of argv stopped by SIGTERM during step 3 (tmp_path/stopped) and the same run uninterrupted
    (tmp_path/straight); returns (stopped, straight, the real vla_train)."""
    straight, stopped = tmp_path / "straight", tmp_path / "stopped"
    assert run_script([*argv, "--run-dir", straight]) == 0
    real = stop_during(script, monkeypatch, 3)
    assert run_script([*argv, "--run-dir", stopped]) == 128 + signal.SIGTERM
    monkeypatch.setattr(script, "vla_train", real)
    return stopped, straight, real


def same_weights(a, b):
    (a_state, _), (b_state, _) = load_saved(a / "model.pt"), load_saved(b / "model.pt")
    return list(a_state) == list(b_state) and all(torch.equal(a_state[k], b_state[k]) for k in a_state)


def one_line(text):
    return " ".join(text.split())


def test_a_resume_keeps_the_runs_thread_count_and_refuses_another_unless_allowed(
        script, tiny_cache, run_script, tmp_path, monkeypatch, capsys):
    argv = ["--head", "flow", "--steps", "6", "--snapshot-every", "2", "--data-dir", tiny_cache[0], "--eval-seed", "1",
            *TINY, "--threads", "2"]
    stopped, straight, real = stopped_and_straight(script, run_script, monkeypatch, tmp_path, argv)
    # the actual count in use is kept in run.json, in every snapshot and in the metrics
    assert json.loads((stopped / "run.json").read_text())["threads"] == 2
    snapshot = torch.load(stopped / "snapshot-0000003.pt", map_location="cpu", weights_only=True)
    assert snapshot["threads"] == 2 and snapshot["threads_per_session"] == [2] and snapshot["exact_resume"] is True
    allowed = tmp_path / "allowed"
    shutil.copytree(stopped, allowed)
    capsys.readouterr()

    # another count is refused: why, and how to go on
    with pytest.raises(SystemExit) as stop:
        run_script(["--resume", stopped, "--threads", "1"])
    assert stop.value.code == 2
    error = one_line(capsys.readouterr().err)
    assert "--threads 1" in error and "the run's 2" in error and "bit for bit" in error
    assert "leave out --threads" in error and "--allow-thread-change" in error
    assert not (stopped / "model.pt").exists()

    # without --threads the run's own count is applied, whatever this process had: bit-identical
    seen = watch_threads(script, monkeypatch, real)
    torch.set_num_threads(1)
    assert run_script(["--resume", stopped]) == 0
    assert seen == [2] and same_weights(stopped, straight)
    _, resumed = load_saved(stopped / "model.pt")
    _, uninterrupted = load_saved(straight / "model.pt")
    assert resumed["threads"] == 2 and resumed["threads_per_session"] == [2, 2] and resumed["resumed_at"] == [3]
    assert resumed["exact_resume"] is True and uninterrupted["threads_per_session"] == [2]
    capsys.readouterr()

    # --allow-thread-change goes on with the other count, says in one line what that costs, and records it
    seen.clear()
    assert run_script(["--resume", allowed, "--threads", "1", "--allow-thread-change"]) == 0
    assert seen == [1]
    out = capsys.readouterr().out
    warned = [line for line in out.splitlines() if "no longer be bit-identical" in line]
    assert len(warned) == 1 and "1" in warned[0] and "2" in warned[0]
    _, changed = load_saved(allowed / "model.pt")
    assert changed["exact_resume"] is False and changed["threads_per_session"] == [2, 1] and changed["threads"] == 2
    assert "no longer be bit-identical" in (allowed / "train.log").read_text()

    # the flag belongs to --resume
    with pytest.raises(SystemExit) as stop:
        script.parse_args(["--head", "flow", "--allow-thread-change"])
    assert stop.value.code == 2


# The keys of run.json as commit 639b12c wrote it (before this round): no actual thread count of its own beside the
# --threads it was started with, and snapshots without "threads", "threads_per_session" and "exact_resume".
RUN_JSON_639B12C = ["head", "baseline", "resume", "evaluate", "labels", "shift", "deterministic", "fast", "device",
                    "threads", "seed", "out", "force", "demos", "steps", "lr", "batch_size", "weight_decay",
                    "episodes", "eval_seed", "max_steps", "scenes", "workers", "data_dir", "no_cache", "run_dir",
                    "snapshot_every", "progress", "image_size", "patch", "d_model", "n_layers", "n_heads", "horizon"]


def as_written_before_this_round(run, threads):
    """Turn a run directory into one as commit 639b12c wrote it, with `threads` as its run.json's --threads."""
    settings = json.loads((run / "run.json").read_text())
    (run / "run.json").write_text(json.dumps({**{k: settings[k] for k in RUN_JSON_639B12C}, "threads": threads}))
    for path in run.glob("snapshot-*.pt"):
        snapshot = torch.load(path, map_location="cpu", weights_only=True)
        for key in ("threads", "threads_per_session", "exact_resume"):
            del snapshot[key]
        torch.save(snapshot, path)
    (run / "run.lock").unlink()


def test_a_run_directory_written_before_this_round_resumes_at_the_threads_of_its_run_json(
        script, tiny_cache, run_script, tmp_path, monkeypatch, capsys):
    argv = ["--head", "flow", "--steps", "6", "--snapshot-every", "2", "--data-dir", tiny_cache[0], "--eval-seed", "1",
            *TINY, "--threads", "2"]
    stopped, straight, real = stopped_and_straight(script, run_script, monkeypatch, tmp_path, argv)
    unknown = tmp_path / "unknown"
    shutil.copytree(stopped, unknown)
    as_written_before_this_round(stopped, 2)
    as_written_before_this_round(unknown, None)  # started without --threads: its count was never recorded
    seen = watch_threads(script, monkeypatch, real)
    torch.set_num_threads(1)
    with pytest.raises(SystemExit):  # the --threads of its run.json is the run's count
        run_script(["--resume", stopped, "--threads", "1"])
    assert run_script(["--resume", stopped]) == 0
    assert seen == [2] and same_weights(stopped, straight)
    _, resumed = load_saved(stopped / "model.pt")
    assert resumed["threads_per_session"] == [2, 2] and resumed["exact_resume"] is True and resumed["threads"] == 2
    capsys.readouterr()

    # no count anywhere: it goes on with a warning, and the metrics say that nobody knows
    assert run_script(["--resume", unknown]) == 0
    out = one_line(capsys.readouterr().out)
    assert "warning" in out and "thread count" in out
    _, guessed = load_saved(unknown / "model.pt")
    assert guessed["exact_resume"] == "unknown" and guessed["threads_per_session"] == [None, 1]


def test_resume_compares_every_flag_given_even_one_equal_to_its_default(
        script, tiny_cache, run_script, tmp_path, monkeypatch, capsys):
    assert script.typed_flags(["--resume", "x", "--eval-seed", "0", "--no-deterministic"]) == \
        {"resume", "eval_seed", "deterministic"}
    assert script.typed_flags(["--head", "flow"]) == {"head"}
    run, kept = tmp_path / "run", tmp_path / "kept"
    common = ["--data-dir", tiny_cache[0], "--eval-seed", "1", "--labels", "executed", "--shift", "2", *TINY]
    # two runs stopped during step 2 of 4 (a finished run is not resumed)
    a_stopped_run(script, run_script, monkeypatch, run, common, steps=4)
    a_stopped_run(script, run_script, monkeypatch, kept, [*common, "--out", tmp_path / "kept.pt"], steps=4)
    again = tmp_path / "again"
    shutil.copytree(run, again)
    capsys.readouterr()
    # training settings: refused by name with both values, even when the value given is the parser's default
    for given, words in ((["--labels", "expert"], "--labels expert differs from the run's executed"),
                         (["--shift", "4"], "--shift 4 differs from the run's 2"),
                         (["--no-deterministic"], "--deterministic False differs from the run's True"),
                         (["--run-dir", tmp_path / "elsewhere"], "--run-dir")):
        with pytest.raises(SystemExit) as stop:
            run_script(["--resume", run, *given])
        assert stop.value.code == 2, given
        error = one_line(capsys.readouterr().err)
        assert words in error, given
        if given[0] != "--run-dir":  # the message says what may change on resume
            assert "--eval-seed" in error and "--out" in error and "--force" in error and "--workers" in error
    # equal values are fine
    assert run_script(["--resume", run, "--seed", "0", "--labels", "executed", "--eval-seed", "1"]) == 0
    capsys.readouterr()
    # evaluation choices may change on resume, and the output says so: --eval-seed 0 means the final seeds
    assert run_script(["--resume", again, "--eval-seed", "0"]) == 1  # untrained: below the bar on the final seeds
    out = capsys.readouterr().out
    assert "success on the final evaluation seeds (eval seed 0" in out
    assert "--eval-seed 0" in out and "the run's 1" in out
    # --force: refused when there is no --out at all, accepted when the run has its --out
    with pytest.raises(SystemExit) as stop:
        run_script(["--resume", run, "--force"])
    assert stop.value.code == 2 and "--force needs --out" in capsys.readouterr().err
    assert run_script(["--resume", kept, "--force"]) == 0
    assert load_saved(tmp_path / "kept.pt")[1]["forced"] is True


def test_an_unreadable_latest_snapshot_is_named_and_the_run_goes_on_from_the_one_before(
        script, tiny_cache, run_script, tmp_path, monkeypatch, capsys):
    argv = ["--head", "flow", "--steps", "6", "--snapshot-every", "2", "--data-dir", tiny_cache[0], "--eval-seed", "1",
            *TINY]
    stopped, straight, real = stopped_and_straight(script, run_script, monkeypatch, tmp_path, argv)
    hopeless = tmp_path / "hopeless"
    shutil.copytree(stopped, hopeless)
    latest = stopped / "snapshot-0000003.pt"
    latest.write_bytes(latest.read_bytes()[:latest.stat().st_size // 2])  # truncated, as by a full disk
    capsys.readouterr()
    assert run_script(["--resume", stopped]) == 0
    out = capsys.readouterr().out
    named = [line for line in out.splitlines() if "snapshot-0000003.pt" in line and "cannot be read" in line]
    assert len(named) == 1 and "snapshot-0000002.pt" in named[0]
    assert out.index("cannot be read") < out.index("demonstrations,")  # checked before the data are loaded
    assert "resuming from step 2 of 6" in out
    assert same_weights(stopped, straight) and load_saved(stopped / "model.pt")[1]["resumed_at"] == [2]
    assert (stopped / "snapshot-0000003.pt.unreadable").exists()  # kept aside for a look, never taken again

    # none readable: one clear error, before any data are loaded
    for path in hopeless.glob("snapshot-*.pt"):
        path.write_bytes(b"not a snapshot")
    monkeypatch.setattr(script, "load_data", lambda *a, **k: pytest.fail("the data were loaded"))
    assert run_script(["--resume", hopeless]) == 1
    out = one_line(capsys.readouterr().out)
    assert "snapshot-0000002.pt" in out and "snapshot-0000003.pt" in out and "none of" in out
    assert not (hopeless / "model.pt").exists()


def test_a_snapshot_is_checked_for_everything_a_resume_needs(script, tmp_path):
    path = tmp_path / "snapshot-0000003.pt"
    torch.save({"step": 3, "model": {}}, path)  # loads, but is not a whole snapshot
    with pytest.raises(ValueError, match="optimiser"):
        script.read_snapshot(str(path))
    path.write_bytes(b"")
    with pytest.raises(ValueError, match="snapshot-0000003.pt"):
        script.read_snapshot(str(path))


def finished_child_pid():
    """The PID of a process of ours that has ended."""
    child = subprocess.Popen([sys.executable, "-c", "pass"])
    child.wait()
    return child.pid


def test_stale_temporary_cache_files_are_removed_when_the_cache_is_used(script, tiny_cache, capsys):
    directory, data = tiny_cache
    name = script.cache_name(4, 0, 32, script.NOISE, script.TRAIN_TASKS)
    dead = finished_child_pid()
    stale = directory / f"{name}.tmp-{dead}"  # left by a render that was killed: gigabytes, in real life
    live = directory / f"{name}.tmp-{os.getpid()}"  # a process that still runs may still be writing it
    other = directory / f"notes.txt.tmp-{dead}"  # not a file of the cache
    for path in (stale, live, other):
        path.write_bytes(b"half a cache")
    loaded = script.build_dataset(4, 0, image_size=32, workers=1, cache_dir=str(directory))
    assert np.array_equal(loaded["image"], data["image"])
    assert not stale.exists() and live.exists() and other.exists()
    removed = [line for line in capsys.readouterr().out.splitlines() if "removed" in line]
    assert len(removed) == 1 and str(stale) in removed[0] and str(dead) in removed[0]


def test_one_process_at_a_time_in_a_run_directory(script, tiny_cache, run_script, tmp_path, capsys):
    run = tmp_path / "run"
    argv = ["--head", "flow", "--steps", "2", "--data-dir", tiny_cache[0], "--eval-seed", "1", *TINY]
    assert run_script([*argv, "--run-dir", run]) == 0
    (run / "model.pt").unlink()  # a run whose last snapshot is there but whose model is not saved is not finished
    dead = finished_child_pid()
    stale, live = run / f"snapshot-0000004.pt.tmp-{dead}", run / f"snapshot-0000004.pt.tmp-{os.getpid()}"
    held = script.lock_run_dir(str(run))  # another holder: flock refuses a second open file, even in this process
    try:
        stale.write_bytes(b"half a snapshot")
        capsys.readouterr()
        for refused in (["--resume", run], [*argv, "--run-dir", run]):
            with pytest.raises(SystemExit) as stop:
                run_script(refused)
            assert stop.value.code == 2
            error = one_line(capsys.readouterr().err)
            assert str(run) in error and f"PID {os.getpid()}" in error and "in use" in error
        assert stale.exists()  # nothing is removed without the lock
    finally:
        script.unlock_run_dir(held)
    live.write_bytes(b"being written")
    assert run_script(["--resume", run]) == 0
    assert not stale.exists() and live.exists()  # only what a process that no longer exists left behind
    out = capsys.readouterr().out
    assert any(str(stale) in line and "removed" in line for line in out.splitlines())


def test_evaluating_an_older_checkpoint_writes_its_own_evaluation_keys_afresh(
        script, run_script, tmp_path, monkeypatch):
    torch.manual_seed(0)
    model = TinyVLA(head="flow", **SMALL)
    older = {"steps": 24000, "seed": 0, "train_seconds": 41000.5, "final_loss": 0.25, "labels": "expert",
             "success": 0.9, "held_out_success": 0.4, "per_task": {"put the red cube in the yellow zone": 0.9},
             "attention": {"named": 0.3}, "attention_differs": 0.8, "inference_seconds": {"cpu": 0.01},
             "eval_threads": 8, "episodes_per_task": 20, "forced": True}
    save_vla(model, tmp_path / "older.pt", older)
    monkeypatch.setattr(script, "THRESHOLD", 0.0)
    assert run_script(["--evaluate", tmp_path / "older.pt", "--eval-seed", "1", "--out", tmp_path / "again.pt",
                       *TINY]) == 0
    _, metrics = load_saved(tmp_path / "again.pt")
    for key in ("attention", "attention_differs", "inference_seconds", "eval_threads"):
        assert key not in metrics, key  # keys of an earlier evaluation are dropped
    assert metrics["episodes_per_task"] == 1 and metrics["forced"] is False and "attention_on_image" in metrics
    assert metrics["success"] == 0.0 and set(metrics["per_task"]) == {instruction(t) for t in TASKS}
    for key in ("steps", "seed", "train_seconds", "final_loss", "labels"):
        assert metrics[key] == older[key], key  # the training metrics as they were


def test_the_thread_condition_of_an_exact_resume_is_stated_wherever_it_is_claimed(script):
    helps = {action.dest: one_line(action.help) for action in script.build_parser()._actions if action.help}
    assert "thread" in helps["resume"] and "bit" in helps["resume"]
    assert "--resume" in helps["threads"] and "bit" in helps["threads"]
    assert "bit" in helps["allow_thread_change"]
    usage = [line for line in script.__doc__.splitlines() if "nb5_vla.py --resume" in line]
    assert usage and all("[--threads T]" not in line for line in usage)
    for doc in (script.__doc__, vla_train.__doc__):
        sentences = one_line(doc).split(". ")
        claims = [s for s in sentences if "bit-identical" in s or "bit for bit" in s]
        assert claims and all("thread" in s for s in claims), claims


# ---- fix round 4: messages, a guard before resuming, two refusals ----

def a_stopped_run(script, run_script, monkeypatch, path, extra=(), steps=6):
    """A tiny run of the script stopped by SIGTERM during step 3 (snapshot at 3), in `path`; the real vla_train is
    put back. `extra` goes on the command line (a tiny cache must be given through --data-dir by the caller)."""
    real = stop_during(script, monkeypatch, 3)
    assert run_script(["--head", "flow", "--steps", steps, "--snapshot-every", "2", *extra, "--run-dir", path]) == \
        128 + signal.SIGTERM
    monkeypatch.setattr(script, "vla_train", real)
    return path


@pytest.fixture
def stopped_run(script, tiny_cache, run_script, tmp_path, monkeypatch):
    return a_stopped_run(script, run_script, monkeypatch, tmp_path / "stopped",
                         ["--data-dir", tiny_cache[0], "--eval-seed", "1", *TINY])


def holder(code, *args):
    """A child process of ours that runs `code` (printing 'ready' first); the caller stops it through its handle."""
    child = subprocess.Popen([sys.executable, "-c", "import sys\n" + code + "\nprint('ready', flush=True)\n"
                              "sys.stdin.read()", *map(str, args)], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                             text=True)
    assert child.stdout.readline().strip() == "ready"
    return child


def let_go(child):
    child.stdin.close()
    child.wait(timeout=30)
    child.stdout.close()


# Which process has a file open can be read from /proc (Linux); elsewhere the script says that it could not check
# (the test "... degrades to one line without proc" below covers that path on every system).
needs_proc = pytest.mark.skipif(not os.path.isdir("/proc/self/fd"), reason="needs /proc/<pid>/fd (Linux)")


@needs_proc
def test_resume_refuses_while_another_process_holds_the_runs_log_open(
        script, stopped_run, run_script, tmp_path, capsys):
    capsys.readouterr()
    child = holder("log = open(sys.argv[1], 'a')", stopped_run / "train.log")  # what an older version's run does
    try:
        before = sorted(p.name for p in stopped_run.iterdir())
        with pytest.raises(SystemExit) as stop:
            run_script(["--resume", stopped_run])
        assert stop.value.code == 2
        error = one_line(capsys.readouterr().err)
        assert f"{child.pid}" in error and "train.log" in error and "Wait until" in error and "exited" in error
        assert sorted(p.name for p in stopped_run.iterdir()) == before and not (stopped_run / "model.pt").exists()
    finally:
        let_go(child)
    assert run_script(["--resume", stopped_run]) == 0  # nobody holds it now
    assert (stopped_run / "model.pt").exists()


def test_resume_refuses_while_a_live_process_has_a_temporary_file_in_the_run_directory(
        script, stopped_run, run_script, capsys):
    capsys.readouterr()
    child = holder("pass")
    temporary = stopped_run / f"snapshot-0000004.pt.tmp-{child.pid}"
    temporary.write_bytes(b"half a snapshot")
    try:
        with pytest.raises(SystemExit) as stop:
            run_script(["--resume", stopped_run])
        assert stop.value.code == 2
        error = one_line(capsys.readouterr().err)
        assert f"{child.pid}" in error and temporary.name in error and "Wait until" in error
        assert temporary.exists()
    finally:
        let_go(child)
    assert run_script(["--resume", stopped_run]) == 0 and not temporary.exists()  # its writer has exited: stale


def test_the_check_for_a_writer_that_takes_no_lock_degrades_to_one_line_without_proc(
        script, stopped_run, run_script, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(script, "PROC", str(tmp_path / "no-proc-here"))
    capsys.readouterr()
    assert run_script(["--resume", stopped_run]) == 0
    out = capsys.readouterr().out
    said = [line for line in out.splitlines() if "could not check" in line]
    assert len(said) == 1 and "train.log" in said[0] and "cannot be read" in said[0], out


@needs_proc
def test_the_check_for_a_writer_never_signals_or_changes_anything(script, stopped_run):
    child = holder("log = open(sys.argv[1], 'a')", stopped_run / "train.log")
    try:
        before = {p.name: (p.stat().st_mtime_ns, p.stat().st_size) for p in stopped_run.iterdir()}
        found, checked = script.other_writers(str(stopped_run))
        assert checked and list(found) == [child.pid] and child.poll() is None
        assert before == {p.name: (p.stat().st_mtime_ns, p.stat().st_size) for p in stopped_run.iterdir()}
    finally:
        let_go(child)
    assert script.other_writers(str(stopped_run)) == ({}, True)


def test_the_reason_an_unreadable_snapshot_is_given_is_cut_at_a_word_with_an_ellipsis(script, tmp_path, monkeypatch):
    path = tmp_path / "snapshot-0000001.pt"
    path.write_bytes(b"x")

    def fails(*args, **kwargs):
        raise RuntimeError("PytorchStreamReader failed " + " ".join(["abcdefghij"] * 40) + "\nsecond line")
    monkeypatch.setattr(script.torch, "load", fails)
    with pytest.raises(ValueError) as error:
        script.read_snapshot(str(path))
    message = str(error.value)
    assert "second line" not in message and message.endswith("...)")
    reason = message.split("RuntimeError: ")[1][:-len("...)")]
    assert all(word in ("PytorchStreamReader", "failed", "abcdefghij") for word in reason.split()), reason
    monkeypatch.setattr(script.torch, "load", lambda *a, **k: (_ for _ in ()).throw(EOFError("Ran out of input")))
    with pytest.raises(ValueError, match=r"\(EOFError: Ran out of input\)$"):  # short: whole, no ellipsis
        script.read_snapshot(str(path))


def test_the_docstring_says_latest_readable_snapshot_and_that_older_runs_take_no_lock(script):
    doc = one_line(script.__doc__)
    assert "from the latest readable snapshot" in doc and "before it" in doc
    assert "older version" in doc and "no lock" in doc and "has exited" in doc


def test_a_session_that_adds_out_to_a_run_that_had_none_says_so(script, stopped_run, run_script, tmp_path, capsys):
    capsys.readouterr()
    assert run_script(["--resume", stopped_run, "--out", tmp_path / "later.pt"]) == 1  # untrained: below the bar
    out = capsys.readouterr().out
    assert "(the run had none)" in out and "None" not in out


def test_allow_thread_change_without_threads_says_it_has_no_effect(script, stopped_run, run_script, capsys):
    capsys.readouterr()
    assert run_script(["--resume", stopped_run, "--allow-thread-change"]) == 0
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("--allow-thread-change")]
    assert len(lines) == 1 and "no effect without --threads" in lines[0]
    assert "no effect" in (stopped_run / "train.log").read_text()


def test_evaluating_a_missing_file_ends_in_one_clear_line(script, run_script, tmp_path, capsys):
    capsys.readouterr()
    missing = tmp_path / "run" / "model.pt"
    assert run_script(["--evaluate", missing]) == 2
    captured = capsys.readouterr()
    assert captured.out == "" and len(captured.err.strip().splitlines()) == 1, captured.err
    error = one_line(captured.err)
    assert str(missing) in error and "does not exist" in error and "<run dir>/model.pt" in error
    assert run_script(["--evaluate", tmp_path]) == 2  # a folder: the same advice
    assert "<run dir>/model.pt" in capsys.readouterr().err


def files_of(run):
    return {p.name: (p.read_bytes(), p.stat().st_mtime_ns) for p in sorted(run.iterdir())}


def test_resuming_a_finished_run_says_so_and_changes_nothing(
        script, tiny_cache, run_script, tmp_path, monkeypatch, capsys):
    run = tmp_path / "run"
    assert run_script(["--head", "flow", "--steps", "4", "--snapshot-every", "2", "--data-dir", tiny_cache[0],
                       "--eval-seed", "1", *TINY, "--run-dir", run]) == 0
    capsys.readouterr()
    before = files_of(run)
    monkeypatch.setattr(script, "vla_train", lambda *a, **k: pytest.fail("a finished run trains nothing"))
    monkeypatch.setattr(script, "evaluate_saved", lambda *a, **k: pytest.fail("and does not evaluate"))
    assert run_script(["--resume", run]) == 0
    out = one_line(capsys.readouterr().out)
    assert "finished" in out and f"--evaluate {run}/model.pt" in out
    assert files_of(run) == before  # no rewritten model, no resumed_at, no log line, no removed file
    # its last snapshot is at the final step but its model was never saved: that is not finished
    (run / "model.pt").unlink()
    monkeypatch.undo()
    assert run_script(["--resume", run]) == 0
    assert (run / "model.pt").exists()
    assert load_saved(run / "model.pt")[1]["resumed_at"] == [4]


@pytest.mark.slow  # three runs of the script in their own processes: about a minute
def test_sigterm_from_outside_and_resume_through_the_command_line(script, tiny_cache, tmp_path):
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    argv = [sys.executable, str(SCRIPT), "--head", "flow", "--steps", "400", "--snapshot-every", "100",
            "--progress", "10", "--data-dir", str(tiny_cache[0]), "--eval-seed", "1", *TINY]
    stopped = tmp_path / "stopped"
    process = subprocess.Popen([*argv, "--run-dir", str(stopped)], env=env, stdout=subprocess.PIPE, text=True)
    for line in process.stdout:
        if "step     50" in line:
            process.send_signal(signal.SIGTERM)
            break
    process.stdout.read()
    assert process.wait(timeout=120) == 128 + signal.SIGTERM
    latest = script.latest_snapshot(str(stopped))
    step = int(pathlib.Path(latest).stem.split("-")[1])
    assert 50 <= step < 400 and not (stopped / "model.pt").exists()
    subprocess.run([sys.executable, str(SCRIPT), "--resume", str(stopped)], env=env, check=True, timeout=300,
                   stdout=subprocess.DEVNULL)
    subprocess.run([*argv, "--run-dir", str(tmp_path / "straight")], env=env, check=True, timeout=300,
                   stdout=subprocess.DEVNULL)
    straight_state, straight = load_saved(tmp_path / "straight" / "model.pt")
    resumed_state, resumed = load_saved(stopped / "model.pt")
    assert all(torch.equal(a, b) for a, b in zip(straight_state.values(), resumed_state.values()))
    assert resumed["loss_curve"] == straight["loss_curve"] and resumed["resumed_at"] == [step]
    assert json.loads((stopped / "run.json").read_text())["steps"] == 400


def test_target_state_features_hold_the_grounding_the_simulator_did(script):
    env = PickPlace()
    red = env.reset(seed=3, task=("red", "yellow"))["state"]
    blue = env.reset(seed=3, task=("blue", "purple"))["state"]
    features = script.target_state_features(np.stack([red, blue]), np.array([[0, 0], [2, 1]]))
    assert features.shape == (2, 20) and features.dtype == np.float32
    # the same layout, two tasks: the "target cube" numbers are the named cube's position, chosen by the task
    assert np.allclose(features[0, 4:7], env.cube_position("red"))
    assert np.allclose(features[1, 4:7], env.cube_position("blue"))


def test_full_state_features_hold_every_cube_and_zone_whatever_the_task(script, demos):
    env = PickPlace()
    env.reset(seed=3, task=("red", "yellow"))
    as_red = script.full_state(env)
    env.reset(seed=3, task=("blue", "purple"))
    as_blue = script.full_state(env)
    assert as_red.shape == (17,) and as_red.dtype == np.float32
    assert np.array_equal(as_red, as_blue)  # the positions do not depend on the task: only the one-hots name it
    assert np.allclose(as_red[4:13].reshape(3, 3), [env.cube_position(c) for c in CUBE_COLOURS])
    assert np.allclose(as_red[13:17].reshape(2, 2), [env.zone_xy(z) for z in ZONE_COLOURS])
    features = script.full_state_features(np.stack([as_red, as_blue]), np.array([[0, 0], [2, 1]]))
    assert features.shape == (2, 22) and np.array_equal(features[:, :17], np.stack([as_red, as_blue]))
    assert np.array_equal(features[:, 17:], [[1, 0, 0, 1, 0], [0, 0, 1, 0, 1]])
    # stored demonstrations give the same numbers as the simulator along a replay
    stored = script.full_state_from_demos(demos["state"], demos["task"][demos["episode"]],
                                          demos["layout"][demos["episode"]])
    for e in (0, 1):
        cube, zone = demos["task"][e]
        env.reset(seed=int(demos["seed"][e]), task=(CUBE_COLOURS[cube], ZONE_COLOURS[zone]), layout=demos["layout"][e])
        for row in np.flatnonzero(demos["episode"] == e):
            assert np.abs(script.full_state(env) - stored[row]).max() < 1e-6
            env.step(demos["action"][row])


def test_baseline_data_uses_the_chosen_labels_and_features(script, demos):
    data = script.assemble(demos, render_episodes(demos, [0, 1], image_size=None, noise=0.3))
    for kind, width in (("target-state", 20), ("full-state", 22)):
        x, y = script.baseline_data(data, kind, "expert")
        assert x.shape == (len(data["state"]), width) and np.array_equal(y, data["expert"])
        assert np.array_equal(script.baseline_data(data, kind, "executed")[1], data["action"])
    with pytest.raises(ValueError, match="baseline"):
        script.baseline_data(data, "image", "expert")
    assert set(script.BASELINES) == {"target-state", "full-state"}
    assert all("sees" in text for text in script.BASELINES.values())


def test_inference_time_pins_and_records_the_thread_count(script):
    model = TinyVLA(head="flow", **SMALL)
    torch.set_num_threads(2)
    try:
        timing = script.inference_time(model, torch.device("cpu"), repeats=2, threads=1)
        assert torch.get_num_threads() == 2  # restored
    finally:
        torch.set_num_threads(1)
    assert timing["threads"] == 1 and timing["seconds"] > 0 and len(timing["load"]) == 3


def test_determinism_switch(script, monkeypatch):
    monkeypatch.delenv("CUBLAS_WORKSPACE_CONFIG", raising=False)
    try:
        script.set_determinism(True)
        assert torch.are_deterministic_algorithms_enabled()
        assert os.environ["CUBLAS_WORKSPACE_CONFIG"] == ":4096:8"
        for head in HEADS:  # every operation of a training step has a deterministic version on the CPU
            vla_train(fake_data(32), head, steps=2, batch_size=8, device="cpu", seed=0, **SMALL)
    finally:
        script.set_determinism(False)
    assert not torch.are_deterministic_algorithms_enabled()


def test_cache_name_names_everything_the_data_depend_on(script):
    base = dict(n_demos=600, seed=0, image_size=96, noise=0.3, tasks=script.TRAIN_TASKS)
    name = script.cache_name(**base)
    assert f"_v{script.DATA_VERSION}_" in name and "noise0.3" in name and "_i96_" in name
    assert "labels-executed+expert" in name and "ry-gy-gp-bp" in name
    for change in (dict(noise=0.2), dict(tasks=TASKS), dict(image_size=64), dict(n_demos=601), dict(seed=1)):
        assert script.cache_name(**{**base, **change}) != name


def test_demonstrations_do_not_depend_on_the_number_of_processes(script):
    assert script.shard_sizes(600) == [40] * 6 + [36] * 10  # 16 shards: the split of the earlier 600-demo build
    assert sum(script.shard_sizes(2400)) == 2400 and len(script.shard_sizes(2400)) == 24
    assert sum(script.shard_sizes(16)) == 16
