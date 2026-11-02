"""World models: learn the cart-pole's dynamics from data, plan through them with MPPI, and learn them from pixels."""
# ---------------------------------------------------------------------------------------------------------------
# A dynamics model learned from data. Instead of deriving ẍ from Lagrange's equations, fit a network to
# transitions (x, u, x_next) of the real system. Each network predicts the change Δx = x_next - x from the features
# [p, cos θ, sin θ, ṗ, θ̇] and the force u; inputs and targets are normalised with the mean and standard deviation of
# the training data, stored as buffers so that they travel with the weights in a checkpoint.
#
# An ensemble of E such networks, each started from its own random weights and trained on its own bootstrap
# resample of the data, agrees where there was data and disagrees where there was none. The disagreement (the
# largest standard deviation across members over the four state components, in units of the target's spread) is a
# cheap signal of "the model does not know here". The E members are stored batched: each layer holds one weight
# tensor (E, n_in, n_out) and one torch.baddbmm multiplies all members at once.
#
# Planning through the model. model_step_fn wraps the ensemble as a NumPy step F(X (K, 4), U (K, 1)) -> X_next with
# the contract of r101.optimal: MPPI of Part 9 runs on it unchanged. mbrl_swingup alternates: plan with MPPI through
# the current model, act on the real system, add the data, retrain (model-based RL in the style of PETS).
#
# A latent model learns from pixels: an encoder turns two frames, one latent step apart, into a vector z; a small
# network steps z forward under the action; a decoder draws the frame back from z; a head predicts the reward cos θ.
# One latent step spans several simulator steps (the force held in between), so that the two input frames differ
# enough to show the velocity, and five latent steps cover a visible part of a swing. Judge it by the pole's angle in
# the imagined frames (angle_tracking), not by pixel error alone: a frozen, blurred picture can score well on pixels.
# ---------------------------------------------------------------------------------------------------------------
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from r101.core import pick_device
from r101.geometry import wrap_angle
from r101.optimal import mppi, quadratic_cost, rollout

__all__ = ["to_device", "featurize", "EnsembleLinear", "DynamicsEnsemble", "collect", "train_ensemble",
           "model_step_fn", "open_loop_error", "swingup_cost", "episode_summary", "mbrl_swingup", "render_cartpole",
           "render_trajectories", "estimate_angle", "trajectories", "LatentModel", "latent_train", "imagine",
           "latent_prediction_error", "angle_errors", "angle_tracking", "save_worldmodel", "load_worldmodel"]


def to_device(a, device):
    """float32 tensor on device, converted on the CPU first: no float64 ever reaches the device (MPS has none)."""
    return torch.as_tensor(np.asarray(a, dtype=np.float32)).to(device)


def featurize(x):
    """Network input [p, cos θ, sin θ, ṗ, θ̇] (..., 5) for cart-pole states x (..., 4): θ as a point on the circle."""
    p, theta, p_dot, theta_dot = torch.as_tensor(x).unbind(-1)
    return torch.stack([p, torch.cos(theta), torch.sin(theta), p_dot, theta_dot], dim=-1)


class EnsembleLinear(nn.Module):
    """E independent linear layers in one weight tensor (E, n_in, n_out): inputs (E, B, n_in) -> (E, B, n_out)."""

    def __init__(self, n_models, n_in, n_out):
        super().__init__()
        bound = 1 / n_in ** 0.5  # nn.Linear's default initialisation, drawn separately for every member
        self.weight = nn.Parameter(torch.empty(n_models, n_in, n_out).uniform_(-bound, bound))
        self.bias = nn.Parameter(torch.empty(n_models, 1, n_out).uniform_(-bound, bound))

    def forward(self, h):
        return torch.baddbmm(self.bias, h, self.weight)  # bias + h @ weight: one matrix product per member


class DynamicsEnsemble(nn.Module):
    """E small MLPs, each predicting the change of the cart-pole's state from (featurize(x), u)."""

    def __init__(self, n_models=5, hidden=128, state_dim=4, act_dim=1):
        super().__init__()
        self.config = {"kind": "ensemble", "n_models": n_models, "hidden": hidden, "state_dim": state_dim,
                       "act_dim": act_dim}
        self.n_models, n_in = n_models, state_dim + 1 + act_dim  # featurize turns θ into two inputs (cos θ, sin θ)
        self.layers = nn.ModuleList([EnsembleLinear(n_models, n_in, hidden), EnsembleLinear(n_models, hidden, hidden),
                                     EnsembleLinear(n_models, hidden, state_dim)])
        # normalisation of inputs and targets, set from the training data by fit_normalization
        self.register_buffer("in_mean", torch.zeros(n_in))
        self.register_buffer("in_std", torch.ones(n_in))
        self.register_buffer("out_mean", torch.zeros(state_dim))
        self.register_buffer("out_std", torch.ones(state_dim))

    def fit_normalization(self, x, u, x_next):
        """Set the input and target statistics from training data (x (N, 4), u (N, 1), x_next (N, 4))."""
        with torch.no_grad():
            inp, dx = torch.cat([featurize(x), u], -1), x_next - x
            self.in_mean.copy_(inp.mean(0))
            self.in_std.copy_(inp.std(0).clamp_min(1e-3))  # an input that never varied must not divide by zero
            self.out_mean.copy_(dx.mean(0))
            self.out_std.copy_(dx.std(0).clamp_min(1e-6))

    def inputs(self, x, u):
        """Normalised network inputs (..., 6) for states x (..., 4) and actions u (..., 1)."""
        x, u = x.to(self.in_mean), u.to(self.in_mean)  # the buffers' dtype and device
        return (torch.cat([featurize(x), u], -1) - self.in_mean) / self.in_std

    def net(self, h):
        """Normalised state changes (E, B, 4) from inputs (B, 6) shared by all members or (E, B, 6), one set each."""
        h = h.expand(self.n_models, *h.shape[-2:])
        for layer in self.layers[:-1]:
            h = F.silu(layer(h))
        return self.layers[-1](h)

    def forward(self, x, u):
        """Next states (E, ..., 4) predicted by every member for states x (..., 4) and actions u (..., 1)."""
        x = x.to(self.in_mean)
        h = self.inputs(x, u).reshape(-1, self.in_mean.shape[0])  # flatten the batch dimensions
        dx = self.net(h) * self.out_std + self.out_mean  # undo the target normalisation: Δx in physical units
        return (x.reshape(1, -1, x.shape[-1]) + dx).reshape(self.n_models, *x.shape)

    def disagreement(self, preds):
        """Largest std across members (axis 0) over the state components, each in units of out_std (its data spread)."""
        return (preds / self.out_std).std(0, correction=0).amax(-1)

    def predict(self, x, u):
        """Mean next state (..., 4) over the members and their disagreement (...,)."""
        preds = self(x, u)
        return preds.mean(0), self.disagreement(preds)


def collect(env_step, policy, x0, steps, rng):
    """Run policy(x, rng) -> u (m,) on the real system env_step from x0: exactly `steps` calls, one per real step."""
    xs, us, nexts = [], [], []
    x = np.asarray(x0, dtype=float)
    for _ in range(steps):
        u = np.asarray(policy(x, rng), dtype=float).reshape(-1)
        x_next = np.asarray(env_step(x, u), dtype=float)  # one real interaction
        xs.append(x); us.append(u); nexts.append(x_next)
        x = x_next
    return {"x": np.array(xs), "u": np.array(us), "x_next": np.array(nexts)}


def train_ensemble(model, data, epochs, batch_size=256, lr=1e-3, seed=0, device=None):
    """Fit every member to its own bootstrap resample of data {"x", "u", "x_next"}; returns {"loss": per epoch}.

    The normalisation statistics are refitted to `data` on every call, so they follow the data as it spreads to new
    states. A warm-started model sees its inputs rescaled for a moment; the training that follows adapts the
    weights. (Measured on the swing-up over five seeds, in real steps until the pole is held: no slower than fixed
    physical scales on 4 of the 5, and slower on seed 0, 600 against 400.)
    """
    device = pick_device(device)
    model.to(device)
    x, u, x_next = (to_device(data[k], device) for k in ("x", "u", "x_next"))
    model.fit_normalization(x, u, x_next)
    with torch.no_grad():
        inp, target = model.inputs(x, u), (x_next - x - model.out_mean) / model.out_std  # normalised
    gen = torch.Generator().manual_seed(seed)  # on the CPU: the same draws on every device
    E, N = model.n_models, len(x)
    boot = torch.randint(N, (E, N), generator=gen)  # member e trains on rows boot[e]: N draws with replacement
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    log = {"loss": []}
    for _ in range(epochs):
        order = boot.gather(1, torch.argsort(torch.rand(E, N, generator=gen), dim=1)).to(device)  # shuffle each
        total = torch.zeros((), device=device)
        for i in range(0, N, batch_size):
            idx = order[:, i:i + batch_size]  # (E, B): a different mini-batch for every member
            loss = ((model.net(inp[idx]) - target[idx]) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.detach() * idx.shape[1]
        log["loss"].append(total.item() / N)
    return log


def model_step_fn(model, device=None, member="mean", disagreement=None, limits=(10.0, 1e3, 50.0, 50.0)):
    """NumPy step F(X (K, 4), U (K, 1)) -> X_next (K, 4) through the ensemble, for r101.optimal's samplers.

    member: "mean" (average of the members), "sample" (row k of every batch keeps one random member, so each
    sampled rollout follows a single member throughout), or an int (that member). If `disagreement` is a list,
    every call appends the (K,) disagreement of its step to it. limits: the |p|, |θ|, |ṗ|, |θ̇| an imagined state
    may reach (generous, but finite).
    """
    device = torch.device(device) if device else next(model.parameters()).device
    model.to(device)
    lim = np.array(limits)
    rng, members = np.random.default_rng(0), {}  # the member drawn for each row, per batch size

    def step(X, U):
        with torch.no_grad():
            # never feed the network inf or NaN: clip in float64, before the cast to float32 could overflow
            x = to_device(np.clip(np.nan_to_num(X), -lim, lim), device)
            u = to_device(np.clip(np.nan_to_num(U), -1e3, 1e3), device)
            preds = model(x, u)  # (E, K, 4): every member's next state
            if disagreement is not None:
                disagreement.append(model.disagreement(preds).cpu().numpy())
            if member == "mean":
                x_next = preds.mean(0)
            elif member == "sample":
                K = len(x)
                if K not in members:
                    members[K] = torch.as_tensor(rng.integers(model.n_models, size=K), device=device)
                x_next = preds[members[K], torch.arange(K, device=device)]
            else:
                x_next = preds[member]
            x_next = torch.where(torch.isfinite(x_next), x_next, x)  # a broken prediction keeps the state
            x_next = np.clip(x_next.cpu().numpy().astype(np.float64), -lim, lim)  # θ is clipped, never wrapped
            return x_next

    return step


def open_loop_error(model, x0, U, true_step):
    """Distance in (p, θ) between the model's imagined rollout from x0 under U (H, 1) and the truth, at steps 1..H."""
    imagined = rollout(model_step_fn(model), x0, np.asarray(U, dtype=float)[None])[0]  # the model, fed its own guesses
    real = rollout(true_step, x0, U)
    d = imagined[1:] - real[1:]
    return np.hypot(d[:, 0], wrap_angle(d[:, 1]))


def swingup_cost(X, U, terminal=True):
    """Part 9's swing-up cost (its Q_mpc, R_mpc and Qf_mpc): quadratic, angle wrapped, goal upright at the centre."""
    Q, R = np.diag([1.0, 10.0, 0.1, 0.1]), np.array([[0.01]])
    Qf = np.diag([10.0, 100.0, 1.0, 1.0]) if terminal else np.zeros((4, 4))
    return quadratic_cost(X, U, Q, R, Qf, np.zeros(4), (1,))


def episode_summary(batch):
    """(return, upright): minus the running swing-up cost of an episode, and its final steps within 0.3 rad of up."""
    X = np.vstack([batch["x"], batch["x_next"][-1:]])  # the states visited
    up = np.abs(wrap_angle(batch["x_next"][:, 1])) < 0.3
    return -swingup_cost(X, batch["u"], terminal=False), len(up) if up.all() else int(np.argmin(up[::-1]))


def mbrl_swingup(true_step, episodes, steps_per_episode=200, seed=0, uncertainty_weight=0.0, horizon=30,
                 grad_steps=400, stop_when_upright=None, device="cpu", verbose=False, **mppi_kwargs):
    """Model-based RL: alternate MPPI through the learned ensemble on the real system with retraining on all data.

    "Upright" looks at the angle only: this cart-pole has no rail, so log["final_p"] records where the cart ended.
    Stops early after an episode that ends with at least `stop_when_upright` steps upright, if that is set.
    Runs on the CPU by default: MPPI calls the small model once per imagined step and needs every answer back in
    NumPy at once, and on a GPU that host round trip per step costs more than the arithmetic it saves.
    Seeds torch's global random generator with `seed` (torch.manual_seed), so that the ensemble's starting weights
    are the seed's: code that runs after it and draws from that generator draws from the seed's sequence too.
    """
    settings = {"n_samples": 256, "sigma": 4.0, "lam": 1.0, "u_limit": 20.0, **mppi_kwargs}
    device, rng = torch.device(device), np.random.default_rng(seed)
    torch.manual_seed(seed)
    model = DynamicsEnsemble().to(device)
    # mppi rolls all samples out (one F_model call per imagined step, each appending its disagreement here) and
    # then calls cost once: so when cost runs, `seen` holds exactly the steps of the rollouts it is scoring
    seen = []
    F_model = model_step_fn(model, device, disagreement=seen if uncertainty_weight else None)

    def cost(X, U):  # task cost, plus the summed disagreement along each imagined rollout
        c = swingup_cost(X, U)
        if uncertainty_weight:
            c = c + uncertainty_weight * np.sum(seen, axis=0)
        seen.clear()
        return c

    def random_policy(x, rng):
        return rng.uniform(-settings["u_limit"], settings["u_limit"], size=1)

    def planner(x, rng):  # one MPPI update through the model, then shift the plan for the next step
        nonlocal plan
        plan, _ = mppi(F_model, cost, x, plan, rng=rng, **settings)
        u, plan = plan[0].copy(), np.vstack([plan[1:], plan[-1:]])
        return u

    data, x0 = None, np.array([0.0, np.pi, 0.0, 0.0])  # every episode starts hanging
    log = {"real_steps": [], "returns": [], "upright_steps": [], "final_p": [], "loss": []}
    for episode in range(episodes):
        plan = np.zeros((horizon, 1))
        batch = collect(true_step, random_policy if episode == 0 else planner, x0, steps_per_episode, rng)
        data = batch if data is None else {k: np.concatenate([data[k], batch[k]]) for k in data}
        epochs = int(np.ceil(grad_steps * 256 / len(data["x"])))  # about grad_steps updates, whatever the data size
        loss = train_ensemble(model, data, epochs, seed=seed + episode, device=device)  # warm start: same weights
        ret, upright = episode_summary(batch)
        log["real_steps"].append(len(data["x"]))  # cumulative real interactions: one per call of true_step
        log["returns"].append(ret)
        log["upright_steps"].append(upright)
        log["final_p"].append(float(batch["x_next"][-1, 0]))
        log["loss"].append(loss["loss"][-1])
        if verbose:
            print(f"episode {episode:2d}: {len(data['x']):5d} real steps, return {ret:8.1f}, "
                  f"upright for the last {upright:3d} steps, cart at p = {log['final_p'][-1]:+.2f} m", flush=True)
        if stop_when_upright is not None and upright >= stop_when_upright:
            break
    return model, log


def render_cartpole(x, size=64):
    """Grey image (..., size, size) in [0, 1] of the cart-pole at states x (..., 4): track, cart and a bright pole."""
    x = torch.as_tensor(x, dtype=torch.float32)
    px = size / 6.0  # pixels per metre: the image spans p in [-3, 3], so the cart stays in view for |p| ≤ 2.4
    pole = 0.35 * size  # the pole is drawn 0.35 image widths long, whatever its real length, to show its angle
    r = torch.arange(size, dtype=torch.float32, device=x.device) + 0.5  # pixel centres
    row, col = r[:, None], r[None, :]
    cx, cy = (size / 2 + px * x[..., 0])[..., None, None], 0.6 * size  # pivot at the cart's centre
    s, c = torch.sin(x[..., 1])[..., None, None], torch.cos(x[..., 1])[..., None, None]
    # distance from each pixel to the pole segment from the pivot to the tip at (cx - pole sin θ, cy - pole cos θ)
    along = ((col - cx) * -s + (row - cy) * -c).clamp(0, pole)  # position along the pole, kept on the segment
    dx, dy = col - (cx - along * s), row - (cy - along * c)
    dist = torch.sqrt(dx * dx + dy * dy)
    edge = lambda d: (0.5 - d).clamp(0, 1)  # coverage: 1 inside, 0 outside, a one-pixel ramp across the edge
    pole_img = edge(dist - 1.2)  # a pole 2.4 pixels wide
    cart_img = edge(torch.maximum((col - cx).abs() - 0.07 * size, (row - cy).abs() - 0.04 * size))
    track_img = edge((row - cy - 0.04 * size).abs() - 0.5).expand_as(cart_img)
    return torch.maximum(torch.maximum(0.3 * track_img, 0.6 * cart_img), pole_img)  # the pole is drawn on top


def render_trajectories(x, device, chunk=256):
    """Frames (n, T+1, S, S) of trajectories x (n, T+1, 4), drawn on the device a chunk at a time."""
    x = to_device(x, device)
    return torch.cat([render_cartpole(part) for part in x.split(chunk)])


def estimate_angle(frames, n_angles=72, n_positions=25):
    """Read (θ, p) back from images (N, S, S): the drawn state whose image correlates best with each frame."""
    frames = torch.as_tensor(frames, dtype=torch.float32).cpu()
    thetas = np.linspace(-np.pi, np.pi, n_angles, endpoint=False)
    ps = np.linspace(-3.0, 3.0, n_positions)
    grid = np.array([[p, t, 0.0, 0.0] for p in ps for t in thetas])  # every (p, θ) pair on the grid
    unit = lambda a: (a - a.mean(-1, keepdim=True)) / (a - a.mean(-1, keepdim=True)).norm(dim=-1, keepdim=True)
    templates = unit(render_cartpole(torch.tensor(grid), frames.shape[-1]).flatten(1))
    noise = torch.rand(frames.flatten(1).shape, generator=torch.Generator().manual_seed(0))  # own generator
    best = (unit(frames.flatten(1) + 1e-6 * noise) @ templates.T).argmax(1).numpy()
    return grid[best, 1], grid[best, 0]  # (tiny noise keeps a blank frame from dividing by zero)


def trajectories(true_step, n, steps, rng, skip=4, u_limit=10.0):
    """n random-force trajectories from random starts, sampled every `skip` steps of true_step (force held between).

    Returns {"x" (n, steps+1, 4), "u" (n, steps, 1)}: one step of these trajectories is one latent step. The force
    is random plus a weak spring and damper towards the centre, so that the cart stays in the picture.
    """
    def held(x, u):  # `skip` real steps with the same force
        for _ in range(skip):
            x = true_step(x, u)
        return x

    def policy(x, r):
        return np.clip(r.uniform(-u_limit, u_limit, size=1) - 4.0 * x[0] - 2.0 * x[2], -20.0, 20.0)

    xs, us = [], []
    for _ in range(n):
        x0 = rng.uniform([-1.0, -np.pi, -0.5, -3.0], [1.0, np.pi, 0.5, 3.0])
        d = collect(held, policy, x0, steps, rng)
        xs.append(np.vstack([d["x"], d["x_next"][-1:]])); us.append(d["u"])
    return {"x": np.array(xs), "u": np.array(us)}


class LatentModel(nn.Module):
    """Encoder of two frames to a latent z, latent dynamics z' = z + f(z, u), decoder and reward head."""

    def __init__(self, latent=32, size=64, act_dim=1, u_scale=20.0):
        super().__init__()
        self.config = {"kind": "latent", "latent": latent, "size": size, "act_dim": act_dim, "u_scale": u_scale}
        self.u_scale, n = u_scale, size // 16  # four stride-2 convolutions: size -> size / 16
        down = lambda i, o: nn.Sequential(nn.Conv2d(i, o, 4, stride=2, padding=1), nn.SiLU())
        up = lambda i, o: nn.Sequential(nn.ConvTranspose2d(i, o, 4, stride=2, padding=1), nn.SiLU())
        # few channels where the image is large: the cost of a convolution grows with pixels × channels²
        self.encoder = nn.Sequential(down(2, 8), down(8, 16), down(16, 32), down(32, 64), nn.Flatten(),
                                     nn.Linear(64 * n * n, latent))
        self.decoder = nn.Sequential(nn.Linear(latent, 64 * n * n), nn.Unflatten(1, (64, n, n)), up(64, 32),
                                     up(32, 16), up(16, 8), nn.ConvTranspose2d(8, 1, 4, stride=2, padding=1))
        self.dynamics = nn.Sequential(nn.Linear(latent + act_dim, 128), nn.SiLU(), nn.Linear(128, 128), nn.SiLU(),
                                      nn.Linear(128, latent))
        self.reward_head = nn.Sequential(nn.Linear(latent, 64), nn.SiLU(), nn.Linear(64, 1))

    def encode(self, frames):
        """Latent z (B, latent) from two frames (B, 2, S, S), one latent step apart: the earlier one, then the current."""
        return self.encoder(frames)

    def step(self, z, u):
        """Next latent (B, latent) one latent step later, under the force u (B, act_dim) in newtons."""
        return z + self.dynamics(torch.cat([z, u / self.u_scale], -1))

    def decode(self, z):
        """The current frame (B, 1, S, S) drawn from z, with pixel values in (0, 1)."""
        return torch.sigmoid(self.decoder(z))

    def reward(self, z):
        """Predicted reward cos θ (B,) at z."""
        return self.reward_head(z).squeeze(-1)


def latent_train(model, data, steps, horizon=5, batch_size=64, lr=2e-3, seed=0, device=None, foreground=20.0,
                 latent_weight=1.0):
    """Train the latent model on trajectories {"x", "u"} by unrolling it `horizon` steps; returns {"loss": per step}.

    Loss, averaged over the current step and the `horizon` imagined ones: reconstruction of the true frame (binary
    cross-entropy, each pixel weighted 1 + foreground × its brightness, so the pole and cart are not drowned by the
    black background), the reward cos θ (squared error), and for imagined steps latent_weight × the distance to the
    encoding of the true frames, with the gradient stopped on that target. The learning rate decays to 0 (cosine).
    """
    device = pick_device(device)
    model.to(device)
    frames, u = render_trajectories(data["x"], device), to_device(data["u"], device)
    reward = torch.cos(to_device(data["x"], device)[..., 1])
    gen = torch.Generator().manual_seed(seed)
    n_traj, T = u.shape[:2]
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, max(steps, 1))

    def pixels(pred, target):  # weighted binary cross-entropy of a decoded frame
        w = 1 + foreground * target
        return F.binary_cross_entropy(pred[:, 0], target, weight=w, reduction="sum") / w.sum()

    log = {"loss": []}
    for _ in range(steps):
        n = torch.randint(n_traj, (batch_size,), generator=gen).to(device)
        t = torch.randint(1, T - horizon + 1, (batch_size,), generator=gen).to(device)  # needs frame t-1 and t+horizon
        obs = lambda k: torch.stack([frames[n, t + k - 1], frames[n, t + k]], 1)  # frames t+k-1 and t+k
        z = model.encode(obs(0))
        loss = pixels(model.decode(z), frames[n, t]) + F.mse_loss(model.reward(z), reward[n, t])
        for k in range(1, horizon + 1):
            z = model.step(z, u[n, t + k - 1])  # imagine one step ahead, from the latent alone
            with torch.no_grad():
                target = model.encode(obs(k))  # stop-gradient: the target does not move to meet the prediction
            loss = loss + (pixels(model.decode(z), frames[n, t + k]) + latent_weight * F.mse_loss(z, target)
                           + F.mse_loss(model.reward(z), reward[n, t + k]))
        loss = loss / (horizon + 1)
        opt.zero_grad()
        loss.backward()
        opt.step()
        schedule.step()
        log["loss"].append(loss.item())
    return log


def imagine(model, frames, U):
    """Frames (H, S, S) the latent model imagines from two frames (2, S, S) under the forces U (H, 1), on the CPU."""
    device = next(model.parameters()).device
    with torch.no_grad():
        z = model.encode(torch.as_tensor(frames, dtype=torch.float32).to(device)[None])
        out = []
        for u in to_device(U, device):
            z = model.step(z, u[None])
            out.append(model.decode(z)[0, 0])
    return torch.stack(out).cpu()


def latent_prediction_error(model, data, horizon):
    """Mean squared pixel error (horizon,) of imagined frames on trajectories, and of two baselines that never move.

    "model": imagined from frames 0 and 1; "repeat": frame 1 repeated; "no_dynamics": the decoded first latent
    repeated (the same encoder and decoder, without the dynamics). A sanity check, not proof of dynamics: a frozen,
    blurred picture of a hanging pole scores about as well; angle_tracking is the test that the pole moves.
    """
    device = next(model.parameters()).device
    frames, u = render_trajectories(data["x"], device), to_device(data["u"], device)
    err = {"model": [], "repeat": [], "no_dynamics": []}
    mse = lambda a, b: ((a - b) ** 2).mean().item()
    with torch.no_grad():
        z = model.encode(frames[:, :2])  # frames 0 and 1 of every trajectory
        still = model.decode(z)[:, 0]
        for k in range(1, horizon + 1):
            z = model.step(z, u[:, k])  # the force applied from time k leads to frame k + 1
            truth = frames[:, k + 1]
            err["model"].append(mse(model.decode(z)[:, 0], truth))
            err["repeat"].append(mse(frames[:, 1], truth))
            err["no_dynamics"].append(mse(still, truth))
    return {k: np.array(v) for k, v in err.items()}


def angle_errors(theta_hat, data, steps=5, min_motion=0.5):
    """Mean |θ error| (predicted, start angle, always hanging, sequences) after `steps` from frame 1 of each trajectory.

    theta_hat (n,) holds a predicted pole angle per trajectory. Only sequences whose pole turned by more than
    min_motion radians count. Two guesses that ignore the dynamics set the bar: holding the start angle, and
    "the pole hangs" (θ = π), which is right more often than not because most poles end near the bottom.
    """
    x = np.asarray(data["x"])
    truth, start = x[:, 1 + steps, 1], x[:, 1, 1]
    moved = np.abs(wrap_angle(truth - start)) > min_motion
    if not moved.any():
        return float("nan"), float("nan"), float("nan"), 0
    error = lambda guess: float(np.abs(wrap_angle(guess - truth))[moved].mean())
    return error(theta_hat), error(start), error(np.pi), int(moved.sum())


def angle_tracking(model, data, steps=5, min_motion=0.5):
    """Does the imagined pole move? angle_errors of the pole read off the frame imagined `steps` latent steps ahead.

    This is the evidence that the model learned the dynamics: a frozen, blurred picture of a hanging pole can match
    the pixel errors of latent_prediction_error, but not the angle of a pole that swings.
    """
    x = np.asarray(data["x"])
    imagined = torch.stack([imagine(model, render_cartpole(torch.tensor(x[i, :2])), data["u"][i, 1:1 + steps])[-1]
                            for i in range(len(x))])
    theta_hat, _ = estimate_angle(imagined)
    return angle_errors(theta_hat, data, steps, min_motion)


def save_worldmodel(model, path, metrics=None):
    """Save a DynamicsEnsemble or LatentModel as {"state_dict", "config", "metrics"} (tensors and plain containers)."""
    def plain(v):  # NumPy or torch numbers and arrays become Python floats, ints and lists
        if isinstance(v, dict):
            return {k: plain(w) for k, w in v.items()}
        if isinstance(v, (list, tuple)):
            return [plain(w) for w in v]
        return v.tolist() if hasattr(v, "tolist") else v

    state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    torch.save({"state_dict": state, "config": dict(model.config), "metrics": plain(dict(metrics or {}))}, path)


def load_worldmodel(path):
    """Rebuild the model saved at path on the CPU; its metrics are in model.metrics."""
    try:
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
    except FileNotFoundError:
        from r101.learn.hub import rebuild_command  # the registry entry that writes a file of that name
        raise FileNotFoundError(f"{path} is missing; rebuild it with `{rebuild_command(path)}`") from None
    config = dict(ckpt["config"])
    model = {"ensemble": DynamicsEnsemble, "latent": LatentModel}[config.pop("kind")](**config)
    model.load_state_dict(ckpt["state_dict"])
    model.metrics = ckpt["metrics"]
    return model
