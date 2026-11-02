"""A small vision-language-action model: image patches, instruction words and the hand's state in, action chunks out.

TinyVLA has the anatomy of the large systems at a size that trains from scratch on one task family:
  camera image -> convolutional stem -> patch tokens          (their pretrained vision encoder)
  instruction  -> word-level tokenizer -> word tokens         (their language model's tokenizer and embeddings)
  hand state   -> one linear layer -> one state token         (their proprioception projector)
  all tokens   -> one transformer                             (their language-model backbone)
  actions      <- head "tokens": discrete action tokens decoded one at a time, as in RT-2 and OpenVLA
               <- head "flow": a flow-matching action expert that turns noise into a chunk, as in pi-0
Images are (B, 3, S, S) float32 in [0, 1] (see image_tensor), instructions are (B, max_text) int64 from tokenize,
the hand state is the first four numbers of PickPlace's state, and actions are chunks (B, horizon, 4) in [-1, 1].
"""
import pathlib
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from r101.core import pick_device, seed_everything
from r101.envs.tabletop import CUBE_COLOURS, CUBE_SIZE, PROPRIO, ZONE_COLOURS, PickPlace, cube_pose, instruction
from r101.expert import PickPlaceExpert, expert_action
from r101.perception import camera_intrinsics, camera_pose, project

__all__ = ["VOCAB", "tokenize", "ActionTokenizer", "dct_matrix", "compress_chunk", "render_episodes", "image_tensor",
           "random_shift", "time_embedding", "grid_position", "Block", "TinyVLA", "make_chunk_index", "vla_train",
           "evaluate_vla", "cube_patches", "attention_on_cubes", "save_vla", "load_vla"]

VOCAB = ["<pad>", "put", "the", "cube", "in", "zone", *CUBE_COLOURS, *ZONE_COLOURS]  # word-level: 11 entries
# Evaluation layouts use seeds from here up; collect_pick_demos draws its seeds below it. The functions that use it
# take it as an argument with this value as the default (seed_base=2 ** 31), as tokenize takes the vocabulary.
EVAL_SEED_BASE = 2 ** 31


# ---------------------------------------------------------------------------------------------------------------
# Language tokens and action tokens
# ---------------------------------------------------------------------------------------------------------------

def tokenize(text, max_len=8, vocab=("<pad>", "put", "the", "cube", "in", "zone", "red", "green", "blue", "yellow",
                                     "purple")):
    """Word indices (max_len,) int64 of a lower-cased sentence, padded with 0; ValueError on an unknown word.

    vocab is VOCAB: entry 0 is the padding, so a word's index is its position in the list.
    """
    words = text.lower().split()
    for w in words:
        if w not in vocab[1:]:
            raise ValueError(f"unknown word {w!r}; the vocabulary is {', '.join(vocab[1:])}")
    if len(words) > max_len:
        raise ValueError(f"an instruction has at most {max_len} words; this one has {len(words)}")
    tokens = np.zeros(max_len, dtype=np.int64)
    tokens[:len(words)] = [vocab.index(w) for w in words]
    return tokens


class ActionTokenizer:
    """Uniform bins over [low, high]: a number becomes the index of its bin, an index becomes its bin's centre."""

    def __init__(self, n_bins=64, low=-1.0, high=1.0):
        self.n_bins, self.low, self.high = n_bins, low, high
        self.width = (high - low) / n_bins

    def encode(self, actions):
        """Bin indices (int64, same shape) of an array or tensor of actions; values outside the range are clipped."""
        if isinstance(actions, torch.Tensor):
            return ((actions - self.low) / self.width).floor().clamp(0, self.n_bins - 1).long()
        return np.clip(np.floor((np.asarray(actions) - self.low) / self.width), 0, self.n_bins - 1).astype(np.int64)

    def decode(self, tokens):
        """Bin centres (float32, same shape) of an array or tensor of bin indices."""
        if isinstance(tokens, torch.Tensor):
            return self.low + (tokens.float() + 0.5) * self.width
        return (self.low + (np.asarray(tokens) + 0.5) * self.width).astype(np.float32)


def dct_matrix(n):
    """Orthonormal DCT-II matrix (n, n): row k is a cosine with k half-waves over the n samples."""
    k, i = np.arange(n)[:, None], np.arange(n)[None, :]
    D = np.sqrt(2.0 / n) * np.cos(np.pi * k * (i + 0.5) / n)
    D[0] /= np.sqrt(2.0)
    return D


def compress_chunk(chunk, keep):
    """Keep the `keep` lowest frequencies of a chunk (H, a) along time: (coefficients (keep, a), reconstruction)."""
    D = dct_matrix(len(chunk))
    coefficients = (D @ np.asarray(chunk, dtype=float))[:keep]  # frequency space: smooth motion lives in few rows
    return coefficients, D[:keep].T @ coefficients


# ---------------------------------------------------------------------------------------------------------------
# Data: demonstrations store states and actions, never images; images come from replaying them
# ---------------------------------------------------------------------------------------------------------------

def render_episodes(demos, indices, image_size=96, noise=0.3):
    """Replay the listed episodes of a demonstration set in PickPlace and render the agent camera at every step.

    Returns a dict of arrays over the M replayed steps: "image" (M, S, S, 3) uint8, "proprio" (M, 4) the hand
    position and gripper opening, "action" (M, 4) the action that was executed, "expert" (M, 4) the expert's clean
    action for the same state, "perturbed" (M,) True where the collector added noise to it, "episode" (M,) the
    episode's index in demos, and "task" (M, 2) the cube and zone indices. Each image is what the camera saw just
    before the action of the same row. image_size=None replays without the camera (no "image").
    The executed actions move the robot, so the replay visits the demonstration's states; the clean actions are the
    labels to learn (noise for coverage, clean labels for learning, as in DART). noise must be the level the
    demonstrations were collected with: it fixes each episode's approach height, offset, travel height and speed.
    """
    env = PickPlace(image_size=image_size)
    out = {key: [] for key in ("image", "proprio", "action", "expert", "perturbed", "episode", "task")}
    for e in indices:
        cube, zone = demos["task"][e]
        task = (CUBE_COLOURS[cube], ZONE_COLOURS[zone])
        obs = env.reset(seed=int(demos["seed"][e]), task=task, layout=demos["layout"][e])
        teacher = PickPlaceExpert(noise, seed=int(demos["seed"][e]))  # the collector's expert, with its episode draws
        for action in demos["action"][demos["episode"] == e]:
            clean, free = expert_action(env, teacher.approach, teacher.offset, teacher.travel, teacher.speed)
            out["image"].append(obs.get("image"))
            out["proprio"].append(obs["state"][PROPRIO])
            out["action"].append(action)
            out["expert"].append(np.clip(clean, -1.0, 1.0))
            out["perturbed"].append(noise > 0 and free)  # the collector adds noise to moves through free space
            out["episode"].append(e)
            out["task"].append([cube, zone])
            obs, _, _, _ = env.step(action)
    data = {"proprio": np.array(out["proprio"], dtype=np.float32).reshape(-1, 4),
            "action": np.array(out["action"], dtype=np.float32).reshape(-1, 4),
            "expert": np.array(out["expert"], dtype=np.float32).reshape(-1, 4),
            "perturbed": np.array(out["perturbed"], dtype=bool),
            "episode": np.array(out["episode"], dtype=np.int64),
            "task": np.array(out["task"], dtype=np.int64).reshape(-1, 2)}
    calm = ~data["perturbed"]
    if np.any(np.abs(data["expert"][calm] - data["action"][calm]) > 1e-5):  # where no noise was added they agree
        raise ValueError(f"the clean labels disagree with the executed actions on steps without noise: were the "
                         f"demonstrations collected with noise={noise}?")
    if image_size is not None:
        data["image"] = np.array(out["image"], dtype=np.uint8).reshape(-1, image_size, image_size, 3)
    return data


def image_tensor(image, device=None):
    """Camera images (S, S, 3) or (B, S, S, 3) uint8, array or tensor, as (B, 3, S, S) float32 in [0, 1]."""
    image = torch.as_tensor(image, device=device)
    if image.ndim == 3:
        image = image[None]
    return image.permute(0, 3, 1, 2).float() / 255.0


def random_shift(image, max_shift, generator):
    """Shift each image (B, S, S, 3) by its own whole number of pixels up to max_shift each way, repeating the edge."""
    B, S = image.shape[:2]
    shift = torch.randint(-max_shift, max_shift + 1, (B, 2), generator=generator).to(image.device)
    grid = torch.arange(S, device=image.device)
    rows = (grid[None] + shift[:, :1]).clamp(0, S - 1)  # (B, S): which source row each output row copies
    cols = (grid[None] + shift[:, 1:]).clamp(0, S - 1)
    return image[torch.arange(B, device=image.device)[:, None, None], rows[:, :, None], cols[:, None, :]]


# ---------------------------------------------------------------------------------------------------------------
# The model
# ---------------------------------------------------------------------------------------------------------------

def time_embedding(t, dim):
    """Sinusoidal features (B, dim) of times t (B,) in [0, 1]: sin and cos of t at dim/2 frequencies spaced
    geometrically from 1 to 1000. The same idea as Part 18's r101.learn.diffusion.time_embedding at other frequencies
    (that one takes 1000 t at frequencies from 1 down to 1/10000); each model keeps the features it was trained with."""
    freqs = torch.exp(torch.linspace(0.0, np.log(1000.0), dim // 2, device=t.device))
    angles = t[:, None].float() * freqs[None]
    return torch.cat([angles.sin(), angles.cos()], dim=1)


def grid_position(grid, dim):
    """Fixed 2-D sinusoidal position features (grid * grid, dim): half the numbers encode the row, half the column."""
    # Cell r gets the angle pi f (r + 1/2) / G for frequencies f from 1 to G / 2: periods of 2 G / f cells, from
    # twice the grid (the slowest feature never repeats inside it) down to 4 cells.
    freqs = torch.exp(torch.linspace(0.0, np.log(grid / 2.0), dim // 4))
    angles = np.pi * (torch.arange(grid)[:, None] + 0.5) / grid * freqs[None]  # (grid, dim / 4)
    along = torch.cat([angles.sin(), angles.cos()], dim=1)  # (grid, dim / 2)
    rows, cols = along[:, None].expand(grid, grid, -1), along[None, :].expand(grid, grid, -1)
    return torch.cat([rows, cols], dim=2).reshape(grid * grid, dim)


class Block(nn.Module):
    """One transformer layer (pre-norm self-attention, then an MLP) that can keep its attention weights for reading."""

    def __init__(self, d_model, n_heads):
        super().__init__()
        self.n_heads = n_heads
        self.norm1, self.norm2 = nn.LayerNorm(d_model), nn.LayerNorm(d_model)
        self.qkv, self.proj = nn.Linear(d_model, 3 * d_model), nn.Linear(d_model, d_model)
        self.mlp = nn.Sequential(nn.Linear(d_model, 4 * d_model), nn.GELU(), nn.Linear(4 * d_model, d_model))
        self.keep_attention = False  # set to keep the next passes' weights (attention_to_patches does)
        self.attention = None  # (B, heads, T, T) from the latest pass with keep_attention set, detached

    def forward(self, x, blocked=None, cache=None):
        """x (B, T, d) -> (B, T, d). blocked (T, T) bool: True where token i (row) may not read token j (column).

        With a cache (a dict, empty at first) x holds only new tokens: they also read the keys and values of every
        token passed in earlier calls, which is all a token decoded later ever needs from the earlier ones.
        """
        B, T, d = x.shape
        q, k, v = self.qkv(self.norm1(x)).view(B, T, 3, self.n_heads, d // self.n_heads).permute(2, 0, 3, 1, 4)
        if cache is not None:
            k = cache["k"] = torch.cat([cache["k"], k], dim=2) if "k" in cache else k
            v = cache["v"] = torch.cat([cache["v"], v], dim=2) if "v" in cache else v
        scores = q @ k.transpose(-1, -2) / (d // self.n_heads) ** 0.5  # (B, heads, T, T)
        if blocked is not None:
            scores = scores.masked_fill(blocked, float("-inf"))
        attention = scores.softmax(dim=-1)  # row i: how much token i reads from every token; sums to 1
        if self.keep_attention:
            self.attention = attention.detach()
        x = x + self.proj((attention @ v).transpose(1, 2).reshape(B, T, d))
        return x + self.mlp(self.norm2(x))


class TinyVLA(nn.Module):
    """A vision-language-action model in one page: stem, tokens, transformer backbone, and one of two action heads.

    The prefix is the token sequence [G * G image patches, max_text words, 1 hand state, 1 read-out], where
    G = image_size // patch. Inside the prefix every token attends to every token. The read-out token is a learned
    query whose output is the model's summary of "what to do now": both heads start from it.
    head="tokens": the chunk's horizon * act_dim numbers become discrete tokens appended after the prefix. An action
        token attends to the whole prefix and to the action tokens before it, never to a later one, and the prefix
        never attends to action tokens. Training is next-token cross-entropy; act decodes one token at a time.
    head="flow": a velocity network reads the noisy chunk, the time and the read-out token's output, is trained by
        flow matching, and act integrates it from noise with a few Euler steps.
    """

    def __init__(self, image_size=96, patch=8, d_model=192, n_layers=4, n_heads=4, horizon=8, act_dim=4,
                 proprio_dim=4, head="flow", n_bins=64, max_text=8, n_words=11):
        super().__init__()
        if head not in ("flow", "tokens"):
            raise ValueError(f"unknown head {head!r}; choose 'flow' or 'tokens'")
        if patch not in (2, 4, 8, 16) or image_size % patch or d_model % (4 * n_heads):
            raise ValueError(f"patch must be 2, 4, 8 or 16 and divide image_size ({patch}, {image_size}), and d_model "
                             f"must be a multiple of 4 * n_heads ({d_model}, {n_heads})")
        self.config = dict(image_size=image_size, patch=patch, d_model=d_model, n_layers=n_layers, n_heads=n_heads,
                           horizon=horizon, act_dim=act_dim, proprio_dim=proprio_dim, head=head, n_bins=n_bins,
                           max_text=max_text, n_words=n_words)
        self.image_size, self.grid, self.head = image_size, image_size // patch, head
        self.horizon, self.act_dim, self.n_actions = horizon, act_dim, horizon * act_dim
        self.n_prefix = self.grid ** 2 + max_text + 2

        # Vision encoder. Stride-2 convolutions halve the image until one output pixel covers one patch, and a linear
        # projector turns each into a token; a full-scale model puts a pretrained vision transformer (SigLIP, DINOv2)
        # and its projector here.
        widths = [3, *[32 * 2 ** i for i in range(int(np.log2(patch)))]]  # patch 8: 3 -> 32 -> 64 -> 128 channels
        stem = []
        for c_in, c_out in zip(widths[:-1], widths[1:]):
            stem += [nn.Conv2d(c_in, c_out, kernel_size=3, stride=2, padding=1), nn.GELU()]
        self.stem = nn.Sequential(*stem, nn.Conv2d(widths[-1], widths[-1], kernel_size=3, padding=1), nn.GELU())
        self.projector = nn.Linear(widths[-1], d_model)
        # Language tokens, the state projector, and the read-out query.
        self.words = nn.Embedding(n_words, d_model)  # one vector per entry of VOCAB
        self.state = nn.Linear(proprio_dim, d_model)
        self.readout = nn.Parameter(torch.zeros(1, 1, d_model))
        self.register_buffer("proprio_mean", torch.zeros(proprio_dim))  # set from the training data by vla_train
        self.register_buffer("proprio_std", torch.ones(proprio_dim))
        # Where a token is (position) and what it is (kind: 0 patch, 1 word, 2 state, 3 read-out, 4 action).
        # Patches get fixed sinusoidal features of their row and column; the other prefix tokens learn theirs.
        self.register_buffer("patch_position", grid_position(self.grid, d_model), persistent=False)
        self.position = nn.Parameter(0.02 * torch.randn(1, max_text + 2, d_model))
        self.kind = nn.Embedding(5, d_model)
        kinds = [0] * self.grid ** 2 + [1] * max_text + [2, 3]
        self.register_buffer("prefix_kinds", torch.tensor(kinds), persistent=False)
        # Backbone: the transformer every token passes through (a pretrained language model at full scale).
        self.blocks = nn.ModuleList([Block(d_model, n_heads) for _ in range(n_layers)])
        self.norm = nn.LayerNorm(d_model)

        if head == "tokens":  # action tokens: extra entries in the vocabulary, as in RT-2 and OpenVLA
            self.tokenizer = ActionTokenizer(n_bins)
            self.action_words = nn.Embedding(n_bins, d_model)
            self.action_position = nn.Parameter(0.02 * torch.randn(1, self.n_actions, d_model))
            self.to_logits = nn.Linear(d_model, n_bins)
        else:  # action expert: a separate network that denoises a chunk, as in pi-0 (there a second transformer)
            self.time_dim = 64
            self.velocity = nn.Sequential(nn.Linear(self.n_actions + self.time_dim + d_model, 512), nn.GELU(),
                                          nn.Linear(512, 512), nn.GELU(), nn.Linear(512, self.n_actions))

    # ---- tokens ----

    def embed(self, image, text, proprio):
        """The prefix before the transformer, (B, P, d): patch tokens, word tokens, the state token, the read-out."""
        B = image.shape[0]
        patches = self.projector(self.stem(image).flatten(2).transpose(1, 2))  # (B, G * G, d), image rows top to bottom
        words = self.words(text)  # (B, max_text, d)
        state = self.state((proprio - self.proprio_mean) / self.proprio_std)[:, None]  # (B, 1, d)
        rest = torch.cat([words, state, self.readout.expand(B, -1, -1)], dim=1) + self.position
        return torch.cat([patches + self.patch_position, rest], dim=1) + self.kind(self.prefix_kinds)

    def backbone(self, tokens, caches=None):
        """Run the transformer over a prefix, or a prefix followed by action tokens: (B, T, d) -> (B, T, d).

        With caches (one dict per layer) tokens are only the new ones: the whole prefix first, then one action token
        per call. That gives the same numbers as a full pass, without recomputing the earlier tokens.
        """
        T, P = tokens.shape[1], self.n_prefix
        blocked = None
        if T > P:  # nobody reads an action token that comes after them; the prefix columns stay open to all
            j = torch.arange(T, device=tokens.device)
            blocked = (j[None, :] > j[:, None]) & (j[None, :] >= P)  # (T, T): row = reader, column = token read
        for i, block in enumerate(self.blocks):
            tokens = block(tokens, blocked, None if caches is None else caches[i])
        return self.norm(tokens)

    def prefix(self, image, text, proprio):
        """What the backbone makes of image, instruction and hand state: (B, P, d), the read-out token last."""
        return self.backbone(self.embed(image, text, proprio))

    def attention_to_patches(self, image, text, proprio):
        """(B, G, G): how the read-out token's last-layer attention on the image spreads over the patches.

        Each number is a patch's share of the read-out's attention on the image (mean over heads, renormalised over
        the patches so that each map sums to 1), not of all its attention: the words and the state take the rest.
        """
        last = self.blocks[-1]
        last.keep_attention = True
        try:
            with torch.no_grad():
                self.prefix(image, text, proprio)
            row = last.attention[:, :, self.n_prefix - 1, :self.grid ** 2].mean(dim=1)  # (B, G * G)
        finally:
            last.keep_attention, last.attention = False, None
        return (row / row.sum(dim=1, keepdim=True)).view(-1, self.grid, self.grid)

    # ---- head "tokens": decode discrete action tokens one at a time ----

    def token_logits(self, image, text, proprio, tokens):
        """Teacher forcing: logits (B, N, n_bins); entry i predicts action token i from the prefix and tokens < i."""
        n = tokens.shape[1] - 1  # the last token is only ever a target
        earlier = self.action_words(tokens[:, :n]) + self.action_position[:, :n] + self.kind.weight[4]
        out = self.backbone(torch.cat([self.embed(image, text, proprio), earlier], dim=1))
        return self.to_logits(out[:, self.n_prefix - 1:])  # the read-out predicts token 0, token i predicts token i + 1

    def token_loss(self, image, text, proprio, chunk, pad_mask):
        """Cross-entropy of the next action token, averaged over the tokens of steps that are not padding."""
        tokens = self.tokenizer.encode(chunk).flatten(1)  # (B, H * a): step 0's four numbers, then step 1's, ...
        logits = self.token_logits(image, text, proprio, tokens)
        ce = F.cross_entropy(logits.flatten(0, 1), tokens.flatten(), reduction="none").view(chunk.shape)
        keep = (~pad_mask)[:, :, None].float()
        return (ce * keep).sum() / (keep.sum() * self.act_dim).clamp(min=1)

    @torch.no_grad()
    def token_act(self, image, text, proprio, generator=None):
        """Decode H * a tokens one at a time: the most likely one, or a sample when a generator is given.

        A step whose logits are not all finite gives the action 0 (stand still, fingers open) for that number.
        """
        B = image.shape[0]
        caches = [{} for _ in self.blocks]  # per layer: keys and values of the prefix and of the tokens decoded so far
        new = self.embed(image, text, proprio)  # first the whole prefix; its last output (the read-out) gives token 0
        tokens, broken = [], []
        for i in range(self.n_actions):
            logits = self.to_logits(self.backbone(new, caches)[:, -1])
            bad = ~torch.isfinite(logits).all(dim=1)
            logits = torch.where(bad[:, None], torch.zeros_like(logits), logits)
            if generator is None:
                choice = logits.argmax(dim=1)
            else:  # drawn on the CPU so that one generator gives the same tokens on every device
                choice = torch.multinomial(logits.softmax(dim=1).cpu(), 1, generator=generator)[:, 0].to(image.device)
            tokens.append(choice)
            broken.append(bad)
            new = self.action_words(choice)[:, None] + self.action_position[:, i:i + 1] + self.kind.weight[4]
        actions = self.tokenizer.decode(torch.stack(tokens, dim=1)).masked_fill(torch.stack(broken, dim=1), 0.0)
        return actions.view(B, self.horizon, self.act_dim)

    # ---- head "flow": an action expert that moves noise to a chunk ----

    def flow_velocity(self, noisy, t, summary):
        """Velocity (B, H * a) at the noisy chunk (B, H * a) and time t (B,), given the read-out's output (B, d)."""
        return self.velocity(torch.cat([noisy, time_embedding(t, self.time_dim), summary], dim=1))

    def flow_loss(self, image, text, proprio, chunk, pad_mask):
        """Flow matching as in Part 18: on the straight path from noise (t = 0) to data (t = 1) predict data - noise.

        One change from Part 18, taken from pi-0: times are not uniform but lean towards the noisy end,
        t = 0.999 (1 - u) with u ~ Beta(1.5, 1). Near t = 1 the input already shows the answer, so the loss there
        rewards reading the noise off the input and teaches the backbone nothing about the image.
        """
        summary = self.prefix(image, text, proprio)[:, -1]
        data = chunk.flatten(1)
        noise = torch.randn_like(data)
        t = 0.999 * (1 - torch.rand(len(data), device=data.device) ** (2 / 3))  # rand ** (2 / 3) is Beta(1.5, 1)
        noisy = (1 - t[:, None]) * noise + t[:, None] * data
        error = (self.flow_velocity(noisy, t, summary) - (data - noise)) ** 2
        keep = (~pad_mask)[:, :, None].expand_as(chunk).flatten(1).float()
        return (error * keep).sum() / keep.sum().clamp(min=1)

    @torch.no_grad()
    def flow_act(self, image, text, proprio, generator=None, steps=10):
        """Euler integration of the velocity from noise to a chunk, as flow_sample in Part 18; the prefix runs once.

        Values that are not finite at the end become 0 (stand still, fingers open); the rest are clipped to [-1, 1].
        """
        summary = self.prefix(image, text, proprio)[:, -1]
        B = image.shape[0]
        x = torch.randn(B, self.n_actions, generator=generator).to(image.device)  # CPU noise: same on every device
        for i in range(steps):
            t = torch.full((B,), i / steps, device=image.device)
            x = x + self.flow_velocity(x, t, summary) / steps
        x = torch.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0).clamp(-1.0, 1.0)
        return x.view(B, self.horizon, self.act_dim)

    # ---- the two heads behind one interface ----

    def loss(self, image, text, proprio, chunk, pad_mask):
        """Training loss (scalar) for a batch; pad_mask (B, H) is True for chunk steps past the episode's end."""
        head_loss = self.token_loss if self.head == "tokens" else self.flow_loss
        return head_loss(image, text, proprio, chunk, pad_mask)

    def act(self, image, text, proprio, generator=None, steps=10):
        """An action chunk (B, H, a), always finite and inside [-1, 1]. steps is the flow head's Euler step count."""
        if self.head == "tokens":
            return self.token_act(image, text, proprio, generator)
        return self.flow_act(image, text, proprio, generator, steps)


# ---------------------------------------------------------------------------------------------------------------
# Training and evaluation
# ---------------------------------------------------------------------------------------------------------------

def make_chunk_index(episode, horizon):
    """For every row the rows of its chunk, (M, H), and the padding mask (M, H): True past the episode's end.

    Rows of one episode must be contiguous. Padded entries point at the episode's last row. Mirrors make_chunks of
    Part 17.
    """
    episode = np.asarray(episode)
    last = np.flatnonzero(np.append(episode[1:] != episode[:-1], True))  # last row of each run
    last_of_row = last[np.searchsorted(last, np.arange(len(episode)))]
    wanted = np.arange(len(episode))[:, None] + np.arange(horizon)[None]
    return np.minimum(wanted, last_of_row[:, None]), wanted > last_of_row[:, None]


def vla_train(data, head, steps, batch_size=128, lr=3e-4, tasks=None, augment=True, device=None, seed=0,
              weight_decay=1e-4, progress=0, labels="expert", shift=4, checkpoint=None, resume=None, **model_kwargs):
    """Train a TinyVLA on rendered demonstrations (render_episodes' dict): (model in eval mode, log).

    tasks restricts training to the listed (cube colour, zone colour) pairs. labels="expert" learns the expert's
    clean actions, "executed" the noisy actions that were run. augment shifts each image by up to `shift` pixels
    (shift=0 is no augmentation). The learning rate warms up, then follows a cosine to zero. log holds "loss" (one
    number per step), "seconds", "samples", "steps", "labels", "shift" and "resumed_at"; progress=n prints the loss
    every n steps.
    Long runs: checkpoint(step, state) is called after every step, and state() gives a snapshot of everything the
    run needs to go on (model, optimiser, schedule, the random generators, the settings and the log so far; it holds
    the live tensors, so save it at once). If checkpoint returns True, training stops after that step. resume=a saved
    snapshot continues the run, and log["resumed_at"] lists the steps it was resumed from. On the CPU with the same
    number of threads (torch.get_num_threads()) as the run before the stop, the result is bit-identical to a run that
    never stopped; with another thread count the sums inside a step add up in another order and the last bits differ.
    """
    if labels not in ("expert", "executed"):
        raise ValueError(f"unknown labels {labels!r}; choose 'expert' (clean) or 'executed' (with the noise)")
    if labels == "expert" and "expert" not in data:
        raise ValueError("the data hold no clean labels (render_episodes records them as \"expert\"); "
                         "pass labels='executed' to learn the executed actions")
    shift = shift if augment else 0
    seed_everything(seed)
    device = pick_device(device)
    task_names = [(CUBE_COLOURS[c], ZONE_COLOURS[z]) for c, z in data["task"]]
    allowed = np.ones(len(task_names), dtype=bool) if tasks is None else \
        np.array([name in [tuple(t) for t in tasks] for name in task_names])
    if not allowed.any():
        raise ValueError(f"no training samples: the data hold none of the tasks {tasks}")
    model_kwargs.setdefault("image_size", data["image"].shape[1])
    model = TinyVLA(head=head, **model_kwargs).to(device)
    with torch.no_grad():
        model.proprio_mean.copy_(torch.from_numpy(data["proprio"][allowed].mean(0)))
        model.proprio_std.copy_(torch.from_numpy(data["proprio"][allowed].std(0) + 1e-6))
    # what a snapshot must match to be continued: everything that changes the numbers
    settings = dict(model=dict(model.config), steps=steps, batch_size=batch_size, lr=lr, weight_decay=weight_decay,
                    seed=seed, labels=labels, shift=shift, frames=len(data["proprio"]), samples=int(allowed.sum()),
                    tasks=None if tasks is None else [list(t) for t in tasks])
    if resume is not None and resume["settings"] != settings:
        changed = sorted(k for k in settings if resume["settings"].get(k) != settings[k])
        raise ValueError(f"the snapshot was made with other settings ({', '.join(changed)}): it cannot be continued")

    # The whole dataset lives on the device: images as uint8 (45,000 frames of 96 x 96 are 1.2 GB).
    chunk_rows, chunk_pad = make_chunk_index(data["episode"], model.horizon)
    image = torch.from_numpy(data["image"]).to(device)
    proprio = torch.from_numpy(data["proprio"]).to(device)
    action = torch.from_numpy(data["expert" if labels == "expert" else "action"]).to(device)  # the labels to learn
    text = torch.from_numpy(np.stack([tokenize(instruction(name), model.config["max_text"])
                                      for name in task_names])).to(device)
    chunk_rows, chunk_pad = torch.from_numpy(chunk_rows).to(device), torch.from_numpy(chunk_pad).to(device)
    rows = torch.from_numpy(np.flatnonzero(allowed))

    optimiser = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    warmup = max(1, min(500, steps // 10))
    # float(): the learning rate goes into snapshots, which hold only tensors, numbers, strings and lists
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimiser, lambda s: min(1.0, (s + 1) / warmup) * 0.5 * (1 + float(np.cos(np.pi * s / steps))))
    generator = torch.Generator().manual_seed(seed)  # on the CPU: batches and shifts are the same on every device
    log = {"loss": [], "samples": int(allowed.sum()), "steps": steps, "labels": labels, "shift": shift,
           "resumed_at": [], "seconds": 0.0}
    # A step draws from two generators: `generator` (batches, shifts) and torch's global one of the device, which
    # gives the flow head its noise and times (on the CPU torch's own; CUDA and MPS have theirs). Restoring both,
    # with the optimiser and the schedule, makes a resumed run exact.
    accelerator = {"cuda": torch.cuda, "mps": torch.mps}.get(device.type)
    if resume is not None:
        model.load_state_dict(resume["model"])
        optimiser.load_state_dict(resume["optimiser"])
        schedule.load_state_dict(resume["schedule"])
        generator.set_state(resume["generator"])
        torch.set_rng_state(resume["torch_rng"])
        if accelerator is not None and resume["device"] == device.type:
            accelerator.set_rng_state(resume["device_rng"], device)
        log = {**resume["log"], "loss": list(resume["log"]["loss"]),
               "resumed_at": [*resume["log"]["resumed_at"], resume["step"]]}
    first, earlier, start = len(log["loss"]), log["seconds"], time.time()

    def state():
        return {"step": len(log["loss"]), "settings": settings, "model": model.state_dict(),
                "optimiser": optimiser.state_dict(), "schedule": schedule.state_dict(),
                "generator": generator.get_state(), "torch_rng": torch.get_rng_state(), "device": device.type,
                "device_rng": None if accelerator is None else accelerator.get_rng_state(device),
                "log": {**log, "seconds": earlier + time.time() - start}}

    model.train()
    for step in range(first, steps):
        i = rows[torch.randint(len(rows), (batch_size,), generator=generator)].to(device)
        frames = random_shift(image[i], shift, generator) if shift > 0 else image[i]
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):  # half the time on CUDA
            loss = model.loss(image_tensor(frames), text[i], proprio[i], action[chunk_rows[i]], chunk_pad[i])
        optimiser.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimiser.step()
        schedule.step()
        log["loss"].append(loss.item())
        if progress and (step + 1) % progress == 0:
            print(f"  step {step + 1:6d}  loss {np.mean(log['loss'][-progress:]):.4f}  "
                  f"{earlier + time.time() - start:6.0f} s", flush=True)
        if checkpoint is not None and checkpoint(step + 1, state):
            break
    log["seconds"] = earlier + time.time() - start
    return model.eval(), log


def evaluate_vla(model, episodes_per_task, tasks, seed=0, device=None, execute=4, record=False, max_steps=None,
                 seed_base=2 ** 31):
    """Run the model in PickPlace on fresh layouts: a dict with "success", "per_task" and "episodes".

    Every task gets the same episodes_per_task layouts, from seeds no demonstration set uses: episode k of evaluation
    seed s resets with seed_base + 1000 s + k (seed_base is EVAL_SEED_BASE; demonstrations use seeds below it). The
    model plans a chunk, the first `execute` actions run, and it plans again (receding horizon, as ChunkExecutor in
    Part 17).
    "per_task" maps (cube, zone) to its success rate; "episodes" lists task, instruction, seed, success, reason and
    steps of each episode; record=True adds "frames", per episode the (T, S, S, 3) uint8 images the model saw.
    device=None leaves the model where it is.
    """
    if device is not None:
        model = model.to(pick_device(device))
    device = next(model.parameters()).device
    model.eval()
    env = PickPlace(image_size=model.image_size, **({} if max_steps is None else {"max_steps": max_steps}))
    result = {"per_task": {}, "episodes": []}
    if record:
        result["frames"] = []
    for task in tasks:
        task = tuple(task)
        text = torch.from_numpy(tokenize(instruction(task), model.config["max_text"]))[None].to(device)
        wins = 0
        for k in range(episodes_per_task):
            episode_seed = seed_base + 1000 * seed + k
            # The flow head starts from noise, drawn reproducibly; the token head takes the most likely token.
            generator = torch.Generator().manual_seed(episode_seed) if model.head == "flow" else None
            obs, done, frames = env.reset(seed=episode_seed, task=task), False, []
            while not done:
                proprio = torch.from_numpy(obs["state"][PROPRIO])[None].to(device)
                image = image_tensor(obs["image"], device)
                chunk = model.act(image, text, proprio, generator=generator)[0].cpu().numpy()
                for action in chunk[:execute]:
                    frames.append(obs["image"])
                    obs, _, done, info = env.step(action)
                    if done:
                        break
            wins += info["success"]
            result["episodes"].append({"task": task, "instruction": instruction(task), "seed": episode_seed,
                                       "success": bool(info["success"]), "reason": info["reason"], "steps": env.steps})
            if record:
                result["frames"].append(np.array(frames + [obs["image"]], dtype=np.uint8))
        result["per_task"][task] = wins / episodes_per_task
    result["success"] = float(np.mean(list(result["per_task"].values())))
    return result


def cube_patches(env, colour, grid):
    """(grid, grid) bool: the patches of the agent camera's image that the cube of this colour covers.

    The cube's eight corners, from its pose in the simulator, are projected with the camera's intrinsics and pose
    (the pinhole model of r101.perception); every patch the box around them touches counts. Rows go down the image,
    columns to the right, as in attention_to_patches.
    """
    model, data, size = env.model, env.data, env.image_size
    K = camera_intrinsics(np.deg2rad(model.cam_fovy[model.camera("agent").id]), size, size)
    signs = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)])
    T = cube_pose(model, data, colour)
    corners = T[:3, 3] + (CUBE_SIZE / 2) * signs @ T[:3, :3].T  # (8, 3) in the world
    uv, _ = project(K, camera_pose(model, data, "agent"), corners)
    first, last = (np.clip(np.floor(uv.min(axis=0) / size * grid), 0, grid - 1).astype(int),
                   np.clip(np.floor(uv.max(axis=0) / size * grid), 0, grid - 1).astype(int))
    mask = np.zeros((grid, grid), dtype=bool)
    mask[first[1]:last[1] + 1, first[0]:last[0] + 1] = True  # v (rows) then u (columns)
    return mask


def attention_on_cubes(model, tasks, scenes=50, seed=0, seed_base=2 ** 31):
    """Of the read-out's last-layer attention on the image, how much falls on the named cube and on the others.

    For each of `scenes` fresh layouts and each task, the share of attention_to_patches on the patches of each cube
    (cube_patches). Every share is of its attention on the image (renormalised over the patches), not of all its
    attention: 0.2 is a fifth of what it reads from the image. Returns "share" (len(tasks), 3) the mean share per
    task on the red, green and blue cube's patches; "named" the mean share on the cube the instruction names,
    "other" on each of the other two; "uniform" the share a cube's patches would get from attention spread evenly
    over the image; and "tasks", "scenes". Scene k of evaluation seed s uses the layout of seed
    seed_base + 1000 s + 500 + k, apart from the episodes of evaluate_vla.
    """
    device = next(model.parameters()).device
    env = PickPlace(image_size=model.image_size)
    text = torch.from_numpy(np.stack([tokenize(instruction(t), model.config["max_text"]) for t in tasks])).to(device)
    share, uniform = np.zeros((len(tasks), len(CUBE_COLOURS))), []
    for k in range(scenes):
        obs = env.reset(seed=seed_base + 1000 * seed + 500 + k, task=tasks[0])  # the layout: from the seed only
        masks = torch.from_numpy(np.stack([cube_patches(env, c, model.grid) for c in CUBE_COLOURS])).to(device)
        image = image_tensor(obs["image"], device).expand(len(tasks), -1, -1, -1)
        proprio = torch.from_numpy(obs["state"][PROPRIO])[None].expand(len(tasks), -1).to(device)
        attention = model.attention_to_patches(image, text, proprio)  # (tasks, G, G), one instruction per row
        share += (attention[:, None] * masks[None]).sum(dim=(2, 3)).cpu().numpy() / scenes  # (tasks, cubes)
        uniform.append(masks.float().mean().item())
    named = [CUBE_COLOURS.index(cube) for cube, _ in tasks]
    other = [share[i, j] for i, n in enumerate(named) for j in range(len(CUBE_COLOURS)) if j != n]
    return {"share": share, "named": float(np.mean(share[np.arange(len(tasks)), named])),
            "other": float(np.mean(other)), "uniform": float(np.mean(uniform)), "tasks": [tuple(t) for t in tasks],
            "scenes": scenes}


def save_vla(model, path, metrics=None):
    """Write the model to path in the course's checkpoint format: state_dict, config and metrics."""
    state = {name: value.detach().cpu() for name, value in model.state_dict().items()}
    torch.save({"state_dict": state, "config": dict(model.config), "metrics": dict(metrics or {})}, path)


def load_vla(path, device=None):
    """(model in eval mode, metrics) from a checkpoint written by save_vla; device=None means the CPU."""
    if not pathlib.Path(path).exists():
        from r101.learn.hub import rebuild_command  # the registry entry that writes a file of that name
        raise FileNotFoundError(f"{path} is missing; rebuild it with `{rebuild_command(path)}`")
    saved = torch.load(path, map_location="cpu", weights_only=True)
    model = TinyVLA(**saved["config"])
    model.load_state_dict(saved["state_dict"])
    return model.to(pick_device(device or "cpu")).eval(), saved["metrics"]
