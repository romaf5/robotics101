import numpy as np
import pytest
import torch

from r101.envs.tabletop import CUBE_COLOURS, PROPRIO, TASKS, ZONE_COLOURS, instruction
from r101.expert import collect_pick_demos
from r101.learn.vla import (VOCAB, ActionTokenizer, TinyVLA, compress_chunk, dct_matrix, evaluate_vla, image_tensor,
                            load_vla, render_episodes, save_vla, tokenize, vla_train)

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
    """
    rng = np.random.default_rng(seed)
    task = np.repeat([[0, 0], [1, 1]], m // 2, axis=0)
    action = rng.uniform(-1, 1, size=(m, 4))
    if by_instruction:
        action = np.where(task[:, :1] == 0, [[0.8, -0.4, 0.2, 1.0]], [[-0.6, 0.5, -0.9, -1.0]])
    return {"image": rng.integers(0, 256, size=(m, size, size, 3), dtype=np.uint8),
            "proprio": rng.uniform(0, 0.5, size=(m, 4)).astype(np.float32), "action": action.astype(np.float32),
            "episode": np.repeat([0, 1], m // 2), "task": task}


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
        if damage.startswith("nan"):
            assert torch.all(actions == 0)  # the documented fallback: stand still, fingers open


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
    model.prefix(image, text, proprio)
    row = model.blocks[-1].attention[:, :, -1, :16].mean(1)
    assert torch.allclose(attention.flatten(1), row / row.sum(1, keepdim=True), atol=1e-6)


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


def test_train_restricts_tasks_and_is_deterministic():
    data = fake_data(64)
    kwargs = dict(steps=3, batch_size=8, device="cpu", seed=4, **SMALL)
    _, log = vla_train(data, "flow", tasks=[("red", "yellow")], **kwargs)
    assert log["samples"] == 32  # the green cube's episode is left out
    _, again = vla_train(data, "flow", tasks=[("red", "yellow")], **kwargs)
    assert log["loss"] == again["loss"]
    with pytest.raises(ValueError, match="no training samples"):
        vla_train(data, "flow", tasks=[("blue", "yellow")], **kwargs)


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
