"""Action chunking and ACT: predict the next H actions at once, and let a latent variable choose which plan.

A policy that predicts a chunk of future actions and executes it open loop has to commit to one plan. Trained by
regression on demonstrations that go two ways round an obstacle, it predicts the average of a left plan and a
right plan, which goes straight into the obstacle. ACT (Zhao et al., 2023, "Learning Fine-Grained Bimanual
Manipulation with Low-Cost Hardware") makes the chunk predictor the decoder of a conditional VAE: during training
an encoder that sees the demonstrated chunk summarises which plan it is in a latent z, and the decoder predicts
the chunk from the observation and z. ChunkMLP is the same idea without the latent, for comparison.
"""
import pathlib
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from r101.core import pick_device, seed_everything
from r101.learn.bc import Normalizer

__all__ = ["make_chunks", "ChunkMLP", "ACT", "act_loss", "act_train", "act_chunk_fn", "ChunkExecutor", "save_act",
           "load_act"]


def make_chunks(obs, act, episode, horizon):
    """Pair every step of the demonstrations with the next `horizon` actions of its own episode.

    obs (N, d), act (N, a) and episode (N,) are per-step arrays; episode[i] is the index of the episode row i
    belongs to, and the rows of one episode are consecutive and in time order. Returns obs (N, d) unchanged,
    chunks (N, horizon, a) with chunks[i, j] = act[i + j], and pad_mask (N, horizon), a boolean array that is True
    where a step is padding: past the end of row i's episode, where the chunk repeats that episode's last action.
    """
    obs, act, episode = np.asarray(obs), np.asarray(act), np.asarray(episode)
    if not len(obs) == len(act) == len(episode):
        raise ValueError(f"obs, act and episode have {len(obs)}, {len(act)} and {len(episode)} rows")
    n = len(act)
    # the last row of each row's episode: a run of equal episode indices ends where the next index differs
    ends = np.flatnonzero(np.append(episode[1:] != episode[:-1], True))
    last = ends[np.searchsorted(ends, np.arange(n))][:, None]
    # the rows a chunk reads, and which of them lie past its episode's end
    rows = np.arange(n)[:, None] + np.arange(horizon)[None, :]
    pad_mask = rows > last
    chunks = act[np.minimum(rows, last)]
    return obs, chunks, pad_mask


class ChunkMLP(nn.Module):
    """Chunking without a latent: an MLP from the observation to the next `horizon` actions (ACT's ablation)."""

    def __init__(self, obs_dim, act_dim, horizon, hidden=(256, 256)):
        super().__init__()
        self.obs_dim, self.act_dim, self.horizon = obs_dim, act_dim, horizon
        self.config = dict(obs_dim=obs_dim, act_dim=act_dim, horizon=horizon, hidden=list(hidden))
        sizes, layers = (obs_dim, *hidden), []
        for n_in, n_out in zip(sizes[:-1], sizes[1:]):
            layers += [nn.Linear(n_in, n_out), nn.ReLU()]
        self.net = nn.Sequential(*layers, nn.Linear(sizes[-1], horizon * act_dim))

    def forward(self, obs, chunk=None, pad_mask=None):
        """(pred (B, H, a), None, None): the same call as ACT's, with no posterior to return."""
        return self.net(obs).view(-1, self.horizon, self.act_dim), None, None

    @torch.no_grad()
    def sample(self, obs, z=None):
        """The predicted chunk (B, H, a); there is no latent, so z is ignored."""
        return self.forward(obs)[0]


class ACT(nn.Module):
    """Action Chunking with Transformers: a conditional VAE whose decoder predicts a chunk of H actions.

    Encoder (used only in training): a transformer encoder over the tokens [CLS, obs, a_1, ..., a_H]; its output
    at CLS gives the mean and log-variance of the posterior q(z | obs, chunk). Decoder: H learned position queries,
    one per step of the chunk, attend through a transformer decoder to two memory tokens, one for the observation
    and one for z, and each query's output becomes one action. At test time z comes from the prior N(0, I).
    """

    def __init__(self, obs_dim, act_dim, horizon, d_model=128, n_heads=4, n_layers=2, latent_dim=16, dropout=0.0):
        super().__init__()
        self.obs_dim, self.act_dim, self.horizon, self.latent_dim = obs_dim, act_dim, horizon, latent_dim
        self.config = dict(obs_dim=obs_dim, act_dim=act_dim, horizon=horizon, d_model=d_model, n_heads=n_heads,
                           n_layers=n_layers, latent_dim=latent_dim, dropout=dropout)
        layer = dict(d_model=d_model, nhead=n_heads, dim_feedforward=4 * d_model, dropout=dropout,
                     batch_first=True, norm_first=True)
        # the posterior encoder: CLS, observation and action embeddings, a learned position for each token
        self.cls = nn.Parameter(0.02 * torch.randn(1, 1, d_model))
        self.enc_obs = nn.Linear(obs_dim, d_model)
        self.enc_act = nn.Linear(act_dim, d_model)
        self.enc_pos = nn.Parameter(0.02 * torch.randn(1, horizon + 2, d_model))
        self.encoder = nn.TransformerEncoder(nn.TransformerEncoderLayer(**layer), n_layers,
                                             norm=nn.LayerNorm(d_model), enable_nested_tensor=False)
        self.to_latent = nn.Linear(d_model, 2 * latent_dim)
        # the decoder: memory tokens for the observation and z, one learned query per step, an action head
        self.dec_obs = nn.Linear(obs_dim, d_model)
        self.dec_z = nn.Linear(latent_dim, d_model)
        self.mem_pos = nn.Parameter(0.02 * torch.randn(1, 2, d_model))
        self.queries = nn.Parameter(0.02 * torch.randn(1, horizon, d_model))
        self.decoder = nn.TransformerDecoder(nn.TransformerDecoderLayer(**layer), n_layers,
                                             norm=nn.LayerNorm(d_model))
        self.head = nn.Linear(d_model, act_dim)

    def encode(self, obs, chunk, pad_mask=None):
        """Mean and log-variance (B, latent_dim) of q(z | obs, chunk); padded steps (pad_mask True) are ignored."""
        B = obs.shape[0]
        tokens = torch.cat([self.cls.expand(B, -1, -1), self.enc_obs(obs)[:, None], self.enc_act(chunk)], dim=1)
        if pad_mask is not None:  # CLS and the observation are never padding
            pad_mask = torch.cat([pad_mask.new_zeros(B, 2), pad_mask], dim=1)
        out = self.encoder(tokens + self.enc_pos, src_key_padding_mask=pad_mask)
        mu, logvar = self.to_latent(out[:, 0]).chunk(2, dim=-1)
        return mu, logvar

    def decode(self, obs, z):
        """The chunk (B, H, a) predicted from the observation (B, obs_dim) and the latent z (B, latent_dim)."""
        memory = torch.stack([self.dec_obs(obs), self.dec_z(z)], dim=1) + self.mem_pos
        queries = self.queries.expand(obs.shape[0], -1, -1)
        return self.head(self.decoder(queries, memory))

    def forward(self, obs, chunk=None, pad_mask=None):
        """(pred (B, H, a), mu, logvar).

        Given the demonstrated chunk, z is drawn from the posterior N(mu, exp(logvar)) (its mean mu in eval mode).
        Without it, z = 0, the prior's mean, and mu = logvar = 0 describe the prior N(0, I).
        """
        if chunk is None:
            mu = logvar = obs.new_zeros(obs.shape[0], self.latent_dim)
            return self.decode(obs, mu), mu, logvar
        mu, logvar = self.encode(obs, chunk, pad_mask)
        # the reparameterisation trick: z = mu + sigma * noise, so gradients flow into mu and logvar
        z = mu + torch.exp(0.5 * logvar) * torch.randn_like(mu) if self.training else mu
        return self.decode(obs, z), mu, logvar

    @torch.no_grad()
    def sample(self, obs, z=None):
        """The chunk (B, H, a) for the latent z (B, latent_dim); z = None means the prior's mean, z = 0."""
        if z is None:
            z = obs.new_zeros(obs.shape[0], self.latent_dim)
        return self.decode(obs, z)


def act_loss(pred, chunk, pad_mask, mu, logvar, beta=10.0, recon="l1"):
    """ACT's loss: L1 between predicted and demonstrated chunks over unpadded steps, plus beta times the KL term.

    pred and chunk are (B, H, a); pad_mask (B, H) is True at padded steps, or None when there are none. The KL
    divergence of the posterior N(mu, exp(logvar)) from the prior N(0, I) is summed over latent dimensions and
    averaged over the batch; mu = None (a model without a latent) means no KL term. recon="mse" swaps L1 for the
    squared error, for comparison. Returns (loss, parts) with parts = {"recon": float, "kl": float}.
    """
    # L1, as ACT uses (per coordinate it is minimised by a median of the demonstrations, not their mean)
    errors = {"l1": F.l1_loss, "mse": F.mse_loss}
    err = errors[recon](pred, chunk, reduction="none").mean(-1)  # (B, H)
    valid = torch.ones_like(err) if pad_mask is None else (~pad_mask).to(err.dtype)
    rec = (err * valid).sum() / valid.sum().clamp(min=1.0)
    # the KL divergence of a diagonal Gaussian from the standard normal, in closed form
    kl = pred.new_zeros(()) if mu is None else 0.5 * (mu**2 + logvar.exp() - 1.0 - logvar).sum(-1).mean()
    loss = rec + beta * kl
    return loss, {"recon": rec.item(), "kl": kl.item()}


def act_train(obs, act, episode, horizon, epochs, batch_size=256, lr=1e-3, beta=0.01, recon="l1", use_latent=True,
              device=None, seed=0, **model_kwargs):
    """Train ACT (or, with use_latent=False, ChunkMLP) on demonstrations; returns (model, normalizers, log).

    obs (N, d), act (N, a) and episode (N,) are the per-step demonstration arrays that make_chunks takes. Both
    models are trained the same way, by act_loss (L1 on unpadded steps; ChunkMLP has no KL term), with Adam and a
    learning rate annealed to zero on a cosine. model_kwargs go to the model (ACT's d_model, n_heads, n_layers,
    latent_dim; ChunkMLP's hidden). log has, per epoch, "loss", "recon" and "kl" (the KL summed over latent
    dimensions), and "seconds".

    beta: the ACT paper weighs the KL by 10. When only a few chunks depend on the hidden choice (on Reach2D, those
    planned on the stem), encoding that choice in z costs more KL than it saves in L1, and the latent collapses:
    with beta = 1 or more the KL ends at 0 and z carries nothing. beta = 0.01 keeps about one bit, the side.
    """
    device = pick_device(device)
    seed_everything(seed)
    # 1. Chunks of the demonstrations; observations and actions standardised by the data's own statistics
    normalizers = {"obs": Normalizer().fit(obs), "act": Normalizer().fit(act)}
    obs, chunks, pad_mask = make_chunks(obs, act, episode, horizon)
    X = torch.as_tensor(normalizers["obs"](obs), device=device)
    C = torch.as_tensor(normalizers["act"](chunks), device=device)
    P = torch.as_tensor(pad_mask, device=device)
    # 2. The model (initialised on the CPU, so the same on every device), Adam, a cosine-annealed learning rate
    make = ACT if use_latent else ChunkMLP
    model = make(X.shape[1], C.shape[2], horizon, **model_kwargs).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    steps = epochs * int(np.ceil(len(X) / batch_size))  # minibatches in the whole run
    anneal = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, max(1, steps))
    shuffle = torch.Generator().manual_seed(seed)  # a CPU generator: the same minibatches on every device
    log, start = {"loss": [], "recon": [], "kl": []}, time.perf_counter()
    for _ in range(epochs):
        # 3. One pass over the chunks in shuffled minibatches
        model.train()
        order, totals = torch.randperm(len(X), generator=shuffle).to(device), np.zeros(3)
        for i in range(0, len(X), batch_size):
            batch = order[i:i + batch_size]
            pred, mu, logvar = model(X[batch], C[batch], P[batch])
            loss, parts = act_loss(pred, C[batch], P[batch], mu, logvar, beta, recon)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            anneal.step()
            totals += len(batch) * np.array([loss.item(), parts["recon"], parts["kl"]])
        for key, total in zip(log, totals):
            log[key].append(float(total) / len(X))
    log["seconds"] = time.perf_counter() - start
    model.eval()
    return model, normalizers, log


def act_chunk_fn(model, normalizers, device="cpu", sample_z=False, seed=0):
    """chunk_fn(obs) -> (H, a) NumPy actions for one observation: what ChunkExecutor runs.

    z is the prior's mean, z = 0, or with sample_z=True a fresh draw from the prior N(0, I) for every chunk (from a
    CPU generator seeded by seed). Non-finite actions become 0, and actions are clipped to [-1, 1].
    """
    model.eval()
    generator = torch.Generator().manual_seed(seed)
    latent_dim = getattr(model, "latent_dim", 0)  # ChunkMLP has no latent

    def chunk_fn(obs):
        x = torch.as_tensor(normalizers["obs"](np.atleast_2d(obs)), device=device)
        z = torch.randn(1, latent_dim, generator=generator).to(device) if sample_z and latent_dim else None
        chunk = normalizers["act"].inverse(model.sample(x, z).cpu().numpy()[0])
        return np.clip(np.nan_to_num(chunk, nan=0.0, posinf=0.0, neginf=0.0), -1.0, 1.0)

    return chunk_fn


class ChunkExecutor:
    """Run a chunk predictor one step at a time.

    policy_chunk_fn(obs) returns (horizon, a) actions: a plan for this step and the next horizon - 1 steps.
    mode="receding": plan, execute the plan's first `execute` actions open loop, then plan again from the
    observation reached; `execute` = horizon runs every plan to its end.
    mode="ensemble" (ACT's temporal ensembling): plan at every step, and act on the weighted mean of what every
    plan still covering this step says to do now; with the plans numbered i = 0, 1, ... from the oldest, plan i
    weighs exp(-ensemble_k * i), so the oldest plan weighs most, and ensemble_k = 0 is a plain average.
    Call reset() at the start of each episode: it forgets every plan, so the next call plans afresh.
    __call__(obs) returns one action, a NumPy array (a,); plans have non-finite values replaced by 0 and are
    clipped to [-1, 1].
    """

    def __init__(self, policy_chunk_fn, horizon, mode="receding", execute=8, ensemble_k=0.01):
        if mode not in ("receding", "ensemble"):
            raise ValueError(f"mode must be 'receding' or 'ensemble', not {mode!r}")
        if mode == "receding" and not 1 <= execute <= horizon:
            raise ValueError(f"execute must be between 1 and the horizon {horizon}, not {execute}")
        self.policy_chunk_fn, self.horizon, self.mode = policy_chunk_fn, horizon, mode
        self.execute, self.ensemble_k = execute, ensemble_k
        self.reset()

    def reset(self):
        """Forget every plan and restart the step count, for a new episode."""
        self.t = 0
        self.plans = []  # (step at which the plan was made, its (horizon, a) actions), oldest first

    def plan(self, obs):
        """A new plan from obs, cleaned: (horizon, a), finite, within [-1, 1]."""
        chunk = np.asarray(self.policy_chunk_fn(obs), dtype=float).reshape(self.horizon, -1)
        return np.clip(np.nan_to_num(chunk, nan=0.0, posinf=0.0, neginf=0.0), -1.0, 1.0)

    def receding_action(self, obs):
        """The current plan's next action, making a new plan every `execute` steps."""
        if self.t % self.execute == 0:
            self.plans = [(self.t, self.plan(obs))]
        made, chunk = self.plans[-1]
        return chunk[self.t - made].copy()

    def ensemble_action(self, obs):
        """A new plan, then the weighted mean of every live plan's action for this step."""
        self.plans = [(made, c) for made, c in self.plans if self.t - made < self.horizon]
        self.plans.append((self.t, self.plan(obs)))
        actions = np.array([c[self.t - made] for made, c in self.plans])  # oldest first
        w = np.exp(-self.ensemble_k * np.arange(len(actions)))
        return w @ actions / w.sum()

    def __call__(self, obs):
        if self.mode == "receding":
            action = self.receding_action(obs)
        else:
            action = self.ensemble_action(obs)
        self.t += 1
        return action


def save_act(path, model, normalizers, config, metrics):
    """Write a checkpoint {"state_dict", "config", "metrics"}: weights, normaliser statistics, and in config["model"]
    the model's kind and shape. config and metrics must hold only plain Python numbers, strings, lists and dicts."""
    state = {"model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
             "normalizers": {name: n.state_dict() for name, n in normalizers.items()}}
    shape = {"kind": type(model).__name__, **model.config}
    pathlib.Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": state, "config": {**config, "model": shape}, "metrics": metrics}, path)


def load_act(path, device=None):
    """Read a save_act checkpoint: (model, normalizers, config, metrics), the model on device in eval mode."""
    path = pathlib.Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"checkpoint {path} not found; create it with: python tools/train/nb4.py {path.stem}")
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    shape = dict(checkpoint["config"]["model"])
    kind = shape.pop("kind")
    model = {"ACT": ACT, "ChunkMLP": ChunkMLP}[kind](**shape)
    model.load_state_dict(checkpoint["state_dict"]["model"])
    normalizers = {k: Normalizer().load_state_dict(v) for k, v in checkpoint["state_dict"]["normalizers"].items()}
    model.to(pick_device(device)).eval()
    return model, normalizers, checkpoint["config"], checkpoint["metrics"]
