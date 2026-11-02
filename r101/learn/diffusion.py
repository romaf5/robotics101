"""Diffusion (DDPM, DDIM) and flow matching: first on 2-D toy distributions, then as action-chunk policies."""
# ---------------------------------------------------------------------------------------------------------------
# Conventions, followed by every function below.
#
# DDPM / DDIM. Time is an integer step t = 0..T, and index 0 is clean data: x_0 is a data sample, x_T is (almost)
# pure noise. The forward process noises in one jump, x_t = √ᾱ_t x_0 + √(1 − ᾱ_t) ε with ε ~ N(0, I), and the
# schedule's arrays have T + 1 entries so that ᾱ[t] belongs to step t (ᾱ[0] = 1, β[0] = 0). The network predicts
# the noise ε from (x_t, t / T); sampling walks from t = T down to t = 0.
#
# Flow matching. Time is continuous in [0, 1] and runs the other way: x0 is noise, x1 is data, and the path between
# them is the straight line x_t = (1 − t) x0 + t x1. The network predicts the velocity, whose target is x1 − x0;
# sampling integrates dx/dt = v(x, t) from t = 0 (noise) to t = 1 (data) with Euler steps.
#
# One network, Denoiser, serves both: it reads a sample, a time in [0, 1] and an optional condition (an
# observation, for a policy) and returns a vector of the sample's size (noise for DDPM, velocity for flow).
#
# A policy is the same machinery with the observation as the condition and a chunk of H future actions,
# standardised and flattened to H·a numbers, as the sample: it generates one whole plan at a time.
#
# Devices: tensors on the device are float32. Samplers draw their noise from an optional torch.Generator that
# lives on the CPU and move it to the model's device, so one seed gives the same samples on one device.
# ---------------------------------------------------------------------------------------------------------------
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from r101.learn.act import make_chunks
from r101.learn.bc import Normalizer

__all__ = ["cosine_schedule", "time_embedding", "ResidualBlock", "Denoiser", "ddpm_loss", "ddpm_sample",
           "ddim_sample", "flow_loss", "flow_sample", "toy_dataset", "generative_train", "policy_train",
           "make_chunk_policy", "save_generative", "load_generative"]


def cosine_schedule(T, s=0.008, max_beta=0.5):
    """The cosine noise schedule for steps t = 0..T: tensors "beta", "alpha" and "alpha_bar", each of length T + 1."""
    # ᾱ(t) = f(t) / f(0) with f(t) = cos²((t/T + s) / (1 + s) · π/2): falls smoothly from 1 to 0
    f = np.cos((np.arange(T + 1) / T + s) / (1 + s) * np.pi / 2) ** 2
    abar = f / f[0]
    # β_t = 1 − ᾱ_t / ᾱ_{t−1}; β_0 = 0 (step 0 is clean data). The last steps are capped at max_beta so that ᾱ_T
    # stays near 3e-4 (x_T is still pure noise) instead of ~1e-7: DDIM divides by √ᾱ_T on its first jump
    beta = np.concatenate([[0.0], np.clip(1 - abar[1:] / abar[:-1], 0, max_beta)])
    alpha = 1 - beta
    alpha_bar = np.cumprod(alpha)  # recomputed from the clipped β so that the three arrays agree
    return {"beta": torch.tensor(beta, dtype=torch.float32), "alpha": torch.tensor(alpha, dtype=torch.float32),
            "alpha_bar": torch.tensor(alpha_bar, dtype=torch.float32)}


def time_embedding(t, dim):
    """Sinusoidal features (B, dim) of times t in [0, 1]: sin and cos of 1000 t at dim/2 geometric frequencies."""
    t = torch.as_tensor(t, dtype=torch.float32).reshape(-1, 1)
    # frequencies ω_k = 10000^(−k / (dim/2)), k = 0..dim/2 − 1, as in the Transformer's positional encoding
    freqs = torch.exp(-np.log(10000.0) * torch.arange(dim // 2, dtype=torch.float32, device=t.device) / (dim // 2))
    angles = 1000.0 * t * freqs
    return torch.cat([torch.sin(angles), torch.cos(angles)], dim=1)


class ResidualBlock(nn.Module):
    """h + MLP(LayerNorm(h) · (1 + scale) + shift), with scale and shift read from the time-and-condition embedding."""

    def __init__(self, hidden, emb_dim):
        super().__init__()
        self.norm = nn.LayerNorm(hidden)
        self.film = nn.Linear(emb_dim, 2 * hidden)  # FiLM: feature-wise scale and shift
        self.fc1 = nn.Linear(hidden, hidden)
        self.fc2 = nn.Linear(hidden, hidden)

    def forward(self, h, emb):
        scale, shift = self.film(emb).chunk(2, dim=-1)
        z = self.norm(h) * (1 + scale) + shift
        return h + self.fc2(F.silu(self.fc1(F.silu(z))))


class Denoiser(nn.Module):
    """A residual MLP f(x, t, cond) -> vector of x's size: the noise (DDPM) or the velocity (flow matching)."""

    def __init__(self, x_dim, cond_dim, hidden=256, n_blocks=3, time_dim=64):
        super().__init__()
        self.config = dict(x_dim=x_dim, cond_dim=cond_dim, hidden=hidden, n_blocks=n_blocks, time_dim=time_dim)
        self.cond_dim, self.time_dim = cond_dim, time_dim
        self.embed = nn.Sequential(nn.Linear(time_dim + cond_dim, hidden), nn.SiLU(), nn.Linear(hidden, hidden))
        self.inp = nn.Linear(x_dim, hidden)
        self.blocks = nn.ModuleList([ResidualBlock(hidden, hidden) for _ in range(n_blocks)])
        self.out = nn.Sequential(nn.LayerNorm(hidden), nn.SiLU(), nn.Linear(hidden, x_dim))

    def forward(self, x, t, cond=None):
        """x (B, x_dim); t a number or (B,) in [0, 1]; cond (B, cond_dim), only when cond_dim > 0."""
        if (cond is None) != (self.cond_dim == 0):
            raise ValueError(f"this Denoiser has cond_dim={self.cond_dim}; pass a condition exactly when it is > 0")
        t = torch.as_tensor(t, dtype=torch.float32, device=x.device).reshape(-1).expand(x.shape[0])
        # one embedding of time (and condition) modulates every block
        emb = time_embedding(t, self.time_dim)
        if cond is not None:
            emb = torch.cat([emb, cond], dim=1)
        emb = self.embed(emb)
        h = self.inp(x)
        for block in self.blocks:
            h = block(h, emb)
        return self.out(h)


def ddpm_loss(model, x0, cond, schedule):
    """Noise-prediction loss: noise clean x0 (B, d) to a random step t, ask the model for the noise, squared error."""
    T = len(schedule["beta"]) - 1
    abar = schedule["alpha_bar"].to(x0.device)
    t = torch.randint(1, T + 1, (x0.shape[0],), device=x0.device)
    eps = torch.randn_like(x0)
    # forward process in one jump: x_t = √ᾱ_t x_0 + √(1 − ᾱ_t) ε
    a = abar[t].unsqueeze(1)
    xt = torch.sqrt(a) * x0 + torch.sqrt(1 - a) * eps
    # L = ‖ε − ε_θ(x_t, t/T, cond)‖²
    return F.mse_loss(model(xt, t / T, cond), eps)


@torch.no_grad()
def ddpm_sample(model, cond, shape, schedule, generator=None):
    """DDPM ancestral sampling: start from noise x_T and take all T stochastic denoising steps down to x_0."""
    device = next(model.parameters()).device
    cond = None if cond is None else torch.as_tensor(cond, dtype=torch.float32, device=device)
    beta, alpha, abar = (schedule[k].to(device) for k in ("beta", "alpha", "alpha_bar"))
    T = len(beta) - 1
    x = torch.randn(shape, generator=generator).to(device)
    for t in range(T, 0, -1):
        eps = model(x, t / T, cond)
        # mean of x_{t−1}: (x_t − β_t / √(1 − ᾱ_t) · ε̂) / √α_t
        x = (x - beta[t] / torch.sqrt(1 - abar[t]) * eps) / torch.sqrt(alpha[t])
        if t > 1:
            # plus fresh noise with the posterior variance β̃_t = β_t (1 − ᾱ_{t−1}) / (1 − ᾱ_t)
            var = beta[t] * (1 - abar[t - 1]) / (1 - abar[t])
            x = x + torch.sqrt(var) * torch.randn(shape, generator=generator).to(device)
    return x


@torch.no_grad()
def ddim_sample(model, cond, shape, schedule, steps, generator=None):
    """Deterministic DDIM (η = 0): `steps` jumps between `steps` + 1 times evenly spaced from T to 0, rounded."""
    device = next(model.parameters()).device
    cond = None if cond is None else torch.as_tensor(cond, dtype=torch.float32, device=device)
    abar = schedule["alpha_bar"].to(device)
    T = len(abar) - 1
    if not 1 <= steps <= T:
        raise ValueError(f"steps must be between 1 and T={T}, got {steps}")
    times = np.linspace(T, 0, steps + 1).round().astype(int).tolist()  # T=100, steps=5: 100, 80, 60, 40, 20, 0
    x = torch.randn(shape, generator=generator).to(device)  # the only randomness: the starting noise
    for t, s in zip(times[:-1], times[1:]):
        eps = model(x, t / T, cond)
        # predicted clean sample x̂_0 = (x_t − √(1 − ᾱ_t) ε̂) / √ᾱ_t, re-noised to step s with the same ε̂
        x0 = (x - torch.sqrt(1 - abar[t]) * eps) / torch.sqrt(abar[t])
        x = torch.sqrt(abar[s]) * x0 + torch.sqrt(1 - abar[s]) * eps
    return x


def flow_loss(model, x1, cond):
    """Flow-matching loss: a random point on the line from noise x0 to data x1; regress the velocity x1 − x0."""
    x0 = torch.randn_like(x1)
    t = torch.rand(x1.shape[0], 1, device=x1.device)
    # x_t = (1 − t) x0 + t x1, whose velocity dx_t/dt = x1 − x0
    xt = (1 - t) * x0 + t * x1
    return F.mse_loss(model(xt, t.squeeze(1), cond), x1 - x0)


@torch.no_grad()
def flow_sample(model, cond, shape, steps, generator=None, return_path=False):
    """Integrate dx/dt = v(x, t) from noise at t = 0 to data at t = 1 in `steps` Euler steps (and the path)."""
    device = next(model.parameters()).device
    cond = None if cond is None else torch.as_tensor(cond, dtype=torch.float32, device=device)
    x = torch.randn(shape, generator=generator).to(device)
    path = [x]
    for i in range(steps):
        # Euler: x ← x + Δt · v(x, t) with Δt = 1 / steps
        x = x + model(x, i / steps, cond) / steps
        path.append(x)
    return (x, torch.stack(path)) if return_path else x


def toy_dataset(name, n, rng):
    """n points (n, 2) float32 from a 2-D toy: "two_moons", "ring" (eight Gaussians) or "two_modes"."""
    if name == "two_moons":
        # two interleaved half circles with noise 0.05, centred and scaled by 1.5
        upper = rng.random(n) < 0.5
        theta = rng.uniform(0, np.pi, n)
        x = np.where(upper, np.cos(theta), 1 - np.cos(theta)) - 0.5
        y = np.where(upper, np.sin(theta), 0.5 - np.sin(theta)) - 0.25
        points = 1.5 * (np.stack([x, y], axis=1) + 0.05 * rng.normal(size=(n, 2)))
    elif name == "ring":
        # eight Gaussians with standard deviation 0.1, equally likely, evenly spaced on a circle of radius 2
        angle = rng.integers(0, 8, n) * 2 * np.pi / 8
        points = 2.0 * np.stack([np.cos(angle), np.sin(angle)], axis=1) + 0.1 * rng.normal(size=(n, 2))
    elif name == "two_modes":
        # two Gaussians with standard deviation 0.2 at (±1.5, 0): the mean of the data, (0, 0), is not a sample
        side = rng.choice([-1.0, 1.0], n)
        points = np.stack([1.5 * side, np.zeros(n)], axis=1) + 0.2 * rng.normal(size=(n, 2))
    else:
        raise ValueError(f"unknown toy dataset {name!r}: choose 'two_moons', 'ring' or 'two_modes'")
    return points.astype(np.float32)


def generative_train(kind, x, cond, steps, batch_size=256, lr=1e-3, hidden=128, n_blocks=3, time_dim=64, T=100,
                     device=None, seed=0, log_every=100):
    """Fit a Denoiser to samples x (N, d), conditioned on cond (N, c) or None, with the "ddpm" or "flow" loss."""
    # T is the number of DDPM steps (sample with cosine_schedule(T)); flow matching ignores it
    if kind not in ("ddpm", "flow"):
        raise ValueError(f"kind must be 'ddpm' or 'flow', got {kind!r}")
    device = torch.device(device or "cpu")  # the CPU unless a device is given: the networks here are small
    torch.manual_seed(seed)
    x = torch.as_tensor(x, dtype=torch.float32, device=device)
    cond = None if cond is None else torch.as_tensor(cond, dtype=torch.float32, device=device)
    model = Denoiser(x.shape[1], 0 if cond is None else cond.shape[1], hidden, n_blocks, time_dim).to(device)
    schedule = cosine_schedule(T)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    decay = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)  # learning rate falls to 0 by the last step
    log, recent = {"step": [], "loss": []}, []
    for step in range(1, steps + 1):
        # a random minibatch of samples (and their conditions)
        i = torch.randint(0, x.shape[0], (batch_size,), device=device)
        c = None if cond is None else cond[i]
        loss = ddpm_loss(model, x[i], c, schedule) if kind == "ddpm" else flow_loss(model, x[i], c)
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        decay.step()
        recent.append(loss.detach())
        if step % log_every == 0 or step == steps:
            log["step"].append(step)
            log["loss"].append(torch.stack(recent).mean().item())
            recent = []
    return model.eval(), log


def policy_train(kind, obs, act, episode, horizon, steps, batch_size=256, lr=1e-3, hidden=256, n_blocks=3,
                 time_dim=64, T=100, device=None, seed=0, log_every=100):
    """A generative chunk policy: (model, normalizers, extras, log), the model generating H actions given obs."""
    # 1. pair every step with the next `horizon` actions of its episode (padded with the episode's last action)
    obs, chunks, _ = make_chunks(obs, act, episode, horizon)
    # 2. standardise observations and actions with the demonstrations' statistics; flatten each chunk to H·a
    normalizers = {"obs": Normalizer().fit(obs), "act": Normalizer().fit(act)}
    x = normalizers["act"](chunks).reshape(len(chunks), -1)
    cond = normalizers["obs"](obs)
    # 3. the toys' training loop, with the observation as the condition
    model, log = generative_train(kind, x, cond, steps, batch_size=batch_size, lr=lr, hidden=hidden,
                                  n_blocks=n_blocks, time_dim=time_dim, T=T, device=device, seed=seed,
                                  log_every=log_every)
    extras = {"kind": kind, "horizon": horizon, "act_dim": chunks.shape[2], "T": T}
    return model, normalizers, extras, log


def make_chunk_policy(kind, model, normalizers, extras, sample_steps, device, seed=0):
    """chunk_fn(obs) -> (H, a) NumPy actions, one whole plan sampled by "ddpm", "ddim" or "flow" in sample_steps."""
    if kind not in ("ddpm", "ddim", "flow") or (kind == "flow") != (extras["kind"] == "flow"):
        raise ValueError(f"a {extras['kind']!r} model samples with " +
                         ("'flow'" if extras["kind"] == "flow" else "'ddpm' or 'ddim'") + f", not {kind!r}")
    if kind == "ddpm" and sample_steps not in (None, extras["T"]):
        raise ValueError(f"DDPM takes all T={extras['T']} steps; use 'ddim' for {sample_steps}")
    H, a = extras["horizon"], extras["act_dim"]
    schedule = cosine_schedule(extras["T"])
    generator = torch.Generator().manual_seed(seed)  # one stream of noise for every plan this policy makes
    model = model.to(device).eval()

    def chunk_fn(obs):
        # 1. the standardised observation is the condition (one row per observation)
        cond = torch.as_tensor(normalizers["obs"](np.atleast_2d(obs)), device=device)
        shape = (cond.shape[0], H * a)
        # 2. sample a whole chunk from noise
        if kind == "ddpm":
            x = ddpm_sample(model, cond, shape, schedule, generator)
        elif kind == "ddim":
            x = ddim_sample(model, cond, shape, schedule, sample_steps, generator)
        else:
            x = flow_sample(model, cond, shape, sample_steps, generator)
        # 3. back to action units; a non-finite sample becomes 0 and actions are clipped to [-1, 1]
        chunk = normalizers["act"].inverse(x.cpu().numpy().reshape(-1, H, a))
        chunk = np.clip(np.nan_to_num(chunk, nan=0.0, posinf=0.0, neginf=0.0), -1.0, 1.0)
        return chunk[0] if np.ndim(obs) == 1 else chunk

    return chunk_fn


def save_generative(path, model, config=None, metrics=None, normalizers=None):
    """Save a Denoiser as {"state_dict", "config", "metrics"}; config adds e.g. the kind, T or a policy's extras."""
    config = {**model.config, **(config or {})}
    if normalizers is not None:  # a policy's: stored as their statistics
        config["normalizers"] = {k: n.state_dict() for k, n in normalizers.items()}
    torch.save({"state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "config": config, "metrics": dict(metrics or {})}, path)


def load_generative(path, device="cpu"):
    """Load a checkpoint written by save_generative: (model on `device`, config, metrics).

    A policy's config["normalizers"] comes back as Normalizer objects, so the config serves as its extras too.
    """
    try:
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    except FileNotFoundError:
        name = str(path).replace("\\", "/").split("/")[-1].removesuffix(".pt")
        raise FileNotFoundError(f"{path} is missing; rebuild it with `python tools/train/nb4.py {name}`") from None
    config = checkpoint["config"]
    model = Denoiser(**{k: config[k] for k in ("x_dim", "cond_dim", "hidden", "n_blocks", "time_dim")})
    model.load_state_dict(checkpoint["state_dict"])
    if "normalizers" in config:
        config["normalizers"] = {k: Normalizer().load_state_dict(s) for k, s in config["normalizers"].items()}
    return model.to(device).eval(), config, checkpoint["metrics"]
