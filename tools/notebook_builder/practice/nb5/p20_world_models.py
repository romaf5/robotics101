"""Practice · Part 20 · World models: five tasks, from a change across the angle's seam to a probabilistic ensemble
and two logs that lie."""
from common import md, code, practice_cells

PART = 20
CELLS = []

CELLS.append(md(r"""
---
# Part 20 · World models

**What Part 20 taught** (`05_the_frontier.ipynb`, Part 20): a world model is the dynamics learned from data:
regress the **change** of the state, $\Delta x = x_{t+1} - x_t$, on the state (with the angle as $\cos\theta$,
$\sin\theta$, `featurize`) and the action, with inputs and targets normalised. An **ensemble** of networks, each from
its own random weights and its own bootstrap resample (`DynamicsEnsemble`, `train_ensemble`), agrees where there
were data and disagrees elsewhere; its disagreement ranks regions, but cannot see a change in the world. A model fed
its own predictions drifts, much faster than the number of steps (`open_loop_error`). `model_step_fn` turns the
ensemble into a step function for Part 9's `mppi`; a penalty on disagreement keeps the planner where the model is
right. A **latent model** (`LatentModel`) encodes two frames into a vector $z$, steps $z$ under the force, and draws
the frame back.

Conventions, as in the main notebook: the cart-pole's state is $x = [p, \theta, \dot p, \dot\theta]$ (m, rad, m/s,
rad/s), $\theta = 0$ upright, positive counter-clockwise; the force $u$ is in newtons, at most 20 N either way; one
step is $\Delta t = 0.02$ s. `cartpole_step(x, u)` below is the real system (`u` of shape `(..., 1)`).
"""))

CELLS.append(code(r"""
from r101.geometry import wrap_angle
from r101.dynamics import CartPoleParams, cartpole_dynamics
from r101.optimal import discretize, mppi_weights, rollout
from r101.learn.worldmodel import (DynamicsEnsemble, EnsembleLinear, load_worldmodel, model_step_fn,
                                   render_cartpole, swingup_cost, trajectories)        # Part 20's tools
cartpole_F = discretize(cartpole_dynamics, 0.02)                  # Part 5's equations, one RK4 step of 20 ms
cartpole_step = lambda x, u: cartpole_F(x, np.asarray(u, dtype=float)[..., 0])    # the real system: u (..., 1)
"""))

# ------------------------------------------------------------------------------------------------------ P20.1
CELLS += practice_cells("P20.1", "A change across the seam", 1, "implement",
    r"""
A real cart-pole's angle encoder reports $\theta$ wrapped into $[-\pi, \pi)$: as the pole swings through hanging, the
reading jumps from just under $\pi$ to just above $-\pi$. A model that learns the change $x_{t+1} - x_t$ from such a
log is taught that the pole sometimes turns by almost a full turn in 20 ms. Write `wrapped_change(x, x_next)`.

* **Receives** `x` and `x_next`, arrays `(..., 4)` of logged states (the angle as the encoder reports it).
* **Returns** the change `(..., 4)`: `x_next - x`, except that the angle's change is the rotation that really took
  place, the one in $[-\pi, \pi)$ (an angle turns by less than half a turn in one step). The other three components
  are plain differences, whatever their size.
""",
    r"""
def wrapped_change(x, x_next):
    x, x_next = np.asarray(x, dtype=float), np.asarray(x_next, dtype=float)
    # YOUR CODE HERE: return the change, the angle's wrapped
    raise NotImplementedError
""",
    r"""
def _tests(fn):
    x = np.array([[0.1, 3.10, 0.5, 2.0], [0.2, -3.12, -0.3, -1.5], [0.0, 0.40, 0.0, 0.3], [1.0, -0.20, 4.0, 0.0]])
    x_next = np.array([[0.11, -3.12, 0.52, 2.1], [0.19, 3.11, -0.31, -1.6], [0.0, 0.41, 0.01, 0.3],
                       [1.08, -0.21, -4.0, -0.1]])                 # the last: the cart bounces off an end stop
    got = fn(x, x_next)
    assert got is not None, "return the change"
    got = np.asarray(got, dtype=float)
    assert got.shape == (4, 4), f"one change per row: (4, 4), got {got.shape}"
    turn = got[:2, 1]
    if np.allclose(turn, [-6.22, 6.23], atol=1e-9):
        raise AssertionError("the angle's change across the seam is almost a full turn: the pole turned by 0.063 rad "
                             "through hanging, and its reading jumped by 2 pi. Wrap the difference into [-pi, pi)")
    if np.allclose(turn[0], 2 * np.pi - 6.22, atol=1e-9) and turn[1] > np.pi:
        raise AssertionError("an angle that decreased came out as almost a full turn: wrapping into [0, 2 pi) cannot "
                             "give a negative rotation. Wrap into [-pi, pi)")
    assert np.allclose(turn, [2 * np.pi - 6.22, 6.23 - 2 * np.pi], atol=1e-9), (
        f"across the seam the pole turned by +0.063 and -0.053 rad; got {turn.round(4)}")
    assert np.allclose(got[2], [0.0, 0.01, 0.01, 0.0], atol=1e-12), (
        "away from the seam the change is a plain difference")
    assert np.allclose(got[3], [0.08, -0.01, -8.0, -0.1], atol=1e-12), (
        "only the angle is wrapped: the cart's speed really changed by -8 m/s when it bounced off the end stop")
    assert np.allclose(fn(np.array([0.0, 0.0, 0.0, 0.0]), np.array([0.0, np.pi, 0.0, 0.0]))[1], -np.pi), (
        "half a turn exactly: [-pi, pi) includes -pi but not +pi, as wrap_angle gives it")
    batch = np.random.default_rng(0).uniform(-np.pi, np.pi, size=(2, 3, 4))
    out = np.asarray(fn(batch, batch[::-1]), dtype=float)
    assert out.shape == (2, 3, 4), f"any batch shape (..., 4): (2, 3, 4) in, (2, 3, 4) out, got {out.shape}"
    assert np.all((out[..., 1] >= -np.pi) & (out[..., 1] < np.pi)), "every angle change lies in [-pi, pi)"
""",
    [r"""Only one of the four components lives on a circle. Its difference is right up to a whole number of turns:
which number of turns gives the smallest rotation?""",
     r"""`d = x_next - x`, then replace the angle's column, `d[..., 1]`, by its wrapped value. Part 1's `wrap_angle`
(imported above) maps any angle into $[-\pi, \pi)$. Copy before writing into an array you were given."""],
    r"""
def wrapped_change(x, x_next):
    x, x_next = np.asarray(x, dtype=float), np.asarray(x_next, dtype=float)
    change = x_next - x
    change[..., 1] = wrap_angle(change[..., 1])        # the rotation that took place, not the jump of the reading
    return change
""", "wrapped_change")

# ------------------------------------------------------------------------------------------------------ P20.2
CELLS += practice_cells("P20.2", "What the latent knows", 2, "measure",
    r"""
The latent model of 20.7 (`checkpoints/latent_cartpole.pt`) never saw a state, only pictures. Does its 32-number
latent $z$ hold the state anyway, and does a latent it **imagines** still hold it a few steps later? Measure it with a
**linear probe**: fit a straight-line map from latents to the state, then score it on fresh data.

Write `latent_probe(model, fit, test, horizon)`.

* **Receives** the `LatentModel`, two sets of trajectories as `trajectories` returns them (`{"x": (n, T + 1, 4), "u":
  (n, T, 1)}`, one step being one latent step of four simulator steps), and the longest horizon to score.
* **Returns** an array `(horizon + 1, 5)` of $R^2$: row $k$ for latents imagined $k$ latent steps ahead (row 0: just
  encoded), one column per feature of the state, $[p, \cos\theta, \sin\theta, \dot p, \dot\theta]$.

The procedure, exactly:
* The latent at time $t \ge 1$ is `model.encode` of frames $t - 1$ and $t$ of `render_cartpole(x)`, stacked as
  `(B, 2, 64, 64)`, the earlier frame first.
* **Fit** on `fit`: every $t = 1, \ldots, T$ of every trajectory; least squares from $[z, 1]$ (with a bias) to the
  features of $x_t$.
* **Score** on `test`, for each $k = 0, \ldots,$ `horizon`: from every start $t_0 = 1, \ldots, T - k$, encode at
  $t_0$, step $k$ times with `model.step(z, u[:, t0 + j])` for $j = 0, \ldots, k - 1$ (the force acting from time
  $t_0 + j$), and compare the probe's prediction with the features of $x_{t_0 + k}$: $R^2 = 1 - \sum (\text{truth} -
  \text{prediction})^2 / \sum (\text{truth} - \overline{\text{truth}})^2$ per feature, over all those (trajectory,
  $t_0$) pairs.

Then read the table: which parts of the state does the latent hold, and which fade first as it imagines?
""",
    r"""
def latent_probe(model, fit, test, horizon):
    # YOUR CODE HERE: return the (horizon + 1, 5) array of R^2
    raise NotImplementedError
""",
    r"""
def _tests(fn):
    model = load_worldmodel("checkpoints/latent_cartpole.pt")
    fit = trajectories(cartpole_step, 200, 10, np.random.default_rng(1))
    test = trajectories(cartpole_step, 100, 10, np.random.default_rng(2))
    got = fn(model, fit, test, 6)
    assert got is not None, "return the table of R^2"
    got = np.asarray(got, dtype=float)
    assert got.shape == (7, 5), f"rows k = 0..6, columns p, cos, sin, p_dot, theta_dot: (7, 5), got {got.shape}"
    want = np.array([[0.8609, 0.9898, 0.9314, 0.5591, 0.8844],                    # measured offline
                     [0.8522, 0.9870, 0.9257, 0.6175, 0.8946],
                     [0.8333, 0.9771, 0.9224, 0.6445, 0.8933],
                     [0.8036, 0.9627, 0.9159, 0.6476, 0.8799],
                     [0.7732, 0.9448, 0.9127, 0.6292, 0.8676],
                     [0.7065, 0.9244, 0.9034, 0.6198, 0.8396],
                     [0.5993, 0.9033, 0.8911, 0.5921, 0.8059]])
    if got[0, 4] < 0.3 and got[0, 1] > 0.9:
        raise AssertionError(f"the encoded latents say almost nothing about the pole's speed (R^2 {got[0, 4]:.2f}, "
                             f"expected {want[0, 4]:.2f}), though the angle reads well: are the two frames stacked "
                             "earlier first? The encoder learned the speed from the order of its frames")
    if np.all(got[0] < want[0] - 0.02):
        raise AssertionError(f"row 0 (encoded latents) is lower than expected everywhere ({got[0].round(3)} against "
                             f"{want[0]}): does the probe have a bias (a column of ones)?")
    assert np.allclose(got[0], want[0], atol=3e-3), (
        f"row 0 (encoded latents) should be {want[0]}, got {got[0].round(4)}: check the fit set (every t = 1..T), "
        "the features [p, cos, sin, p_dot, theta_dot], and that row 0 scores every start t0 = 1..T")
    assert np.allclose(got, want, atol=3e-3), (
        f"the imagined rows differ (largest difference {np.abs(got - want).max():.3f}, at k = "
        f"{np.unravel_index(np.abs(got - want).argmax(), got.shape)[0]}): the latent at t0 is stepped with "
        "u[:, t0 + j] for j = 0..k-1 and compared with x at t0 + k, for every start t0 = 1..T-k")
""",
    [r"""Build one function that turns a set of trajectories into latents: render all frames once
(`render_cartpole` takes a whole `(n, T + 1, 4)` array), then encode each pair of neighbouring frames. Everything runs
inside `torch.no_grad()`.""",
     r"""`frames[:, t - 1:t + 1]` is `(n, 2, 64, 64)`, the earlier frame first. The probe: `W = np.linalg.lstsq(np.c_[Z,
np.ones(len(Z))], S, rcond=None)[0]` with `Z` all fit latents `(n T, 32)` and `S` their features `(n T, 5)`.""",
     r"""For each $k$, gather the imagined latents and their true features over all starts into two arrays, predict
with `np.c_[Z, ones] @ W`, and compute $R^2$ column by column. The table: the angle stays readable for half a second of
imagination, while the cart's position fades fastest, as 20.7's strip showed with its fading cart; and the cart's speed
was never held well, since the cart moves little between two frames."""],
    r"""
def latent_probe(model, fit, test, horizon):
    feats = lambda s: np.stack([s[..., 0], np.cos(s[..., 1]), np.sin(s[..., 1]), s[..., 2], s[..., 3]], axis=-1)

    def encoded(data):                                 # (n, T, latent): z at t = 1..T from frames (t - 1, t)
        frames = render_cartpole(torch.as_tensor(np.asarray(data["x"]), dtype=torch.float32))
        with torch.no_grad():
            return torch.stack([model.encode(frames[:, t - 1:t + 1]) for t in range(1, frames.shape[1])], dim=1)

    Z = encoded(fit).numpy()
    Z, S = Z.reshape(-1, Z.shape[-1]), feats(np.asarray(fit["x"])[:, 1:]).reshape(-1, 5)
    W = np.linalg.lstsq(np.c_[Z, np.ones(len(Z))], S, rcond=None)[0]       # the linear probe, with a bias
    z_test, x, u = encoded(test), np.asarray(test["x"]), np.asarray(test["u"])
    T, table = z_test.shape[1], []
    for k in range(horizon + 1):
        latents, truths = [], []
        for t0 in range(1, T + 1 - k):
            z = z_test[:, t0 - 1]                      # encoded at time t0
            with torch.no_grad():
                for j in range(k):                     # imagine k steps: the force acting from t0 + j
                    z = model.step(z, torch.as_tensor(u[:, t0 + j], dtype=torch.float32))
            latents.append(z.numpy())
            truths.append(feats(x[:, t0 + k]))
        Zk, truth = np.concatenate(latents), np.concatenate(truths)
        pred = np.c_[Zk, np.ones(len(Zk))] @ W
        table.append(1 - ((truth - pred) ** 2).sum(0) / ((truth - truth.mean(0)) ** 2).sum(0))
    return np.array(table)
""", "latent_probe")

# ------------------------------------------------------------------------------------------------------ P20.3
CELLS += practice_cells("P20.3", "Planning with every member's future", 2, "extend",
    r"""
20.5 kept the planner where the model is trustworthy with a penalty on the members' disagreement, step by step,
along rollouts of the members' **mean**. PETS judged a plan differently: let **each member** imagine the plan on its
own, from the start state, fed its own predictions (Exercise 20.1's rollouts), and look at the spread of what the plan
costs in those futures. A cautious planner prefers plans whose cost is low in all of them.

Write `pessimistic_mppi(model, x0, plan, rng, beta, n_samples=256, sigma=4.0, lam=1.0, u_limit=20.0)`: one MPPI update
(Part 9's `mppi`, as 20.4 uses it) in which a sampled plan's cost is

$$c_k = \operatorname{mean}_e J_{e,k} + \beta \operatorname{std}_e J_{e,k},$$

where $J_{e,k}$ is `swingup_cost` of member $e$'s own rollout of sample $k$ from `x0` (the standard deviation over the
members with `np.std`'s default, dividing by E).

* **Receives** a `DynamicsEnsemble` on the CPU, the state `x0` `(4,)`, the current plan `(H, 1)`, a NumPy generator,
  $\beta$, and `mppi`'s settings.
* **Returns** the updated plan `(H, 1)`.

Draw the noise exactly as `mppi` draws it (`sigma * rng.standard_normal((n_samples,) + plan.shape)`, then clip the
samples to `u_limit` and keep the clipped perturbations) and weight the samples as `mppi` does
(`mppi_weights(costs, lam)`): the tests compare with numbers worked out offline. A member's step is
`model_step_fn(model, "cpu", member=e)`.
""",
    r"""
def pessimistic_mppi(model, x0, plan, rng, beta, n_samples=256, sigma=4.0, lam=1.0, u_limit=20.0):
    # YOUR CODE HERE: return the updated plan (H, 1)
    raise NotImplementedError
""",
    r"""
def _tests(fn):
    model = DynamicsEnsemble(n_models=3, hidden=32)       # weights drawn by NumPy: the same on every machine
    r = np.random.default_rng(203)
    with torch.no_grad():
        for name, p in model.named_parameters():
            bound = 1.0 / np.sqrt(p.shape[1]) if name.endswith("weight") else 0.1
            p.copy_(torch.from_numpy(r.uniform(-bound, bound, size=tuple(p.shape))).float())
        model.out_std.fill_(0.05)                         # three clearly different "physics", small steps
    x0, plan = np.array([0.1, 2.9, -0.2, 0.5]), np.linspace(-3.0, 3.0, 12)[:, None]
    want = {0.0: [-2.8669279114, -1.5239498717, -3.9054786339, -2.5109118374, -2.0353265964, -1.6961387201,
                  -1.1969515557, 0.4315384404, 0.2660633012, 1.0246242107, 0.8238371935, 1.3083335999],
            1.0: [-2.2238276393, -2.0923345016, -2.5101589525, -1.9662405748, -0.7874342112, -2.0694384677,
                  -0.3657247538, 1.2389858514, 0.7401686956, 2.5136696219, 2.7931634709, 0.9815737088],
            3.0: [-3.3472739452, -3.6930130312, -2.3777212418, -4.7618502876, 1.562123108, -2.5246575755,
                  1.2796909982, 2.4146724282, 1.2811127497, 4.1544671549, 6.3158435699, -0.5854486557]}  # offline
    got = fn(model, x0, plan.copy(), np.random.default_rng(5), 0.0, n_samples=64)
    assert got is not None, "return the updated plan"
    got = np.asarray(got, dtype=float)
    assert got.shape == (12, 1), f"the updated plan has the shape of the plan, (12, 1); got {got.shape}"
    if np.allclose(got[:3, 0], [-2.7882390631, -1.4443756082, -3.9137053618], atol=1e-6):
        raise AssertionError("with beta = 0 your planner scores each sample by the rollout of the members' mean: that "
                             "is one imagined future. Let every member imagine every sample on its own, and average "
                             "their costs")
    if np.allclose(got[:, 0], plan[:, 0]):
        raise AssertionError("the plan did not move: add the weighted average of the (clipped) perturbations to it")
    assert np.allclose(got[:, 0], want[0.0], atol=1e-5), (
        "with beta = 0 the cost is the members' mean cost, and the update differs from the one worked out offline: is "
        "the noise drawn as mppi draws it, clipped, and are the weights mppi_weights(costs, lam)?")
    got1 = np.asarray(fn(model, x0, plan.copy(), np.random.default_rng(5), 1.0, n_samples=64), dtype=float)
    if np.allclose(got1[:, 0], want[0.0], atol=1e-5):
        raise AssertionError("beta = 1 gives the same update as beta = 0: the spread of the members' costs must enter "
                             "the cost")
    assert np.allclose(got1[:, 0], want[1.0], atol=1e-5), (
        "with beta = 1 the update differs from the one worked out offline: is the spread the standard deviation over "
        "the members of each sample's cost (np.std's default, dividing by E), added with weight beta?")
    got3 = np.asarray(fn(model, x0, plan.copy(), np.random.default_rng(5), 3.0, n_samples=64), dtype=float)
    assert np.allclose(got3[:, 0], want[3.0], atol=1e-5), "with beta = 3 the update is wrong"
    other = np.asarray(fn(model, x0, plan.copy(), np.random.default_rng(5), 1.0, n_samples=64, sigma=2.5, lam=0.5,
                          u_limit=2.0), dtype=float)
    if np.allclose(other[:, 0], want[1.0], atol=1e-5):
        raise AssertionError("with sigma = 2.5, lam = 0.5 and u_limit = 2 your update is the one for the default "
                             "settings: sigma, lam and u_limit are arguments")
    assert np.allclose(other[:, 0], [-1.5254222674, -1.3076554915, -1.177200927, -1.1509163906, -0.781903015,
                                     -0.7729948607, -0.3302501089, 0.359161422, 0.7923334396, 1.145594635,
                                     1.0741566392, 1.3064883979], atol=1e-5), (
        "with sigma = 2.5, lam = 0.5 and u_limit = 2 the update differs from the one worked out offline: is each of "
        "the three used as passed (the noise's scale, the weights' temperature, the clip)?")
    high = np.full((12, 1), 19.0)
    clipped = np.asarray(fn(model, x0, high, np.random.default_rng(5), 1.0, n_samples=64), dtype=float)
    assert np.all(clipped <= 20.0 + 1e-9), ("a plan near the limit: the update must average the clipped perturbations "
                                            "(as mppi does), so that it never leaves the limits")
""",
    [r"""Each sample needs E rollouts, one per member, each member stepping from its own previous state; then E costs
per sample, which you reduce to one. Everything else is `mppi`.""",
     r"""`model_step_fn(model, "cpu", member=e)` is member $e$ alone, as a batched step: `rollout(that, x0, U)`
gives its `(K, H + 1, 4)` futures of all K samples at once, and `swingup_cost(X, U)` their `(K,)` costs. Stack the E
arrays of costs into `(E, K)`.""",
     r"""`eps = sigma * rng.standard_normal((n_samples,) + plan.shape)`; `U = np.clip(plan + eps, -u_limit, u_limit)`;
`eps = U - plan`; `J = np.stack([...])`; `c = J.mean(0) + beta * J.std(0)`; `w = mppi_weights(c, lam)`; return
`plan + np.tensordot(w, eps, axes=1)`."""],
    r"""
def pessimistic_mppi(model, x0, plan, rng, beta, n_samples=256, sigma=4.0, lam=1.0, u_limit=20.0):
    eps = sigma * rng.standard_normal((n_samples,) + plan.shape)          # the noise, as mppi draws it
    U = np.clip(plan + eps, -u_limit, u_limit)
    eps = U - plan
    # every member imagines every sample on its own, fed its own predictions: (E, K) costs
    J = np.stack([swingup_cost(rollout(model_step_fn(model, "cpu", member=e), x0, U), U)
                  for e in range(model.n_models)])
    weights = mppi_weights(J.mean(0) + beta * J.std(0), lam)              # cautious: the spread costs extra
    return plan + np.tensordot(weights, eps, axes=1)
""", "pessimistic_mppi")

# ------------------------------------------------------------------------------------------------------ P20.4
CELLS.append(code(r"""
def loose_pole_std(x):
    '''How much the loose bearing of P20.4 shakes each component's change in one step (standard deviations, (..., 4)):
    little on the positions and the cart, a lot on the pole's speed when the pole lies sideways.'''
    x = np.asarray(x, dtype=float)
    std = np.empty(x.shape)
    std[..., 0] = std[..., 1] = 0.0005
    std[..., 2] = 0.02
    std[..., 3] = 0.05 + 0.25 * np.sin(x[..., 1]) ** 2
    return std


def loose_pole_data(n, seed):
    '''n transitions of the cart-pole with a loose bearing, from states drawn in the box |p| <= 1 m, any angle,
    |p_dot| <= 2 m/s, |theta_dot| <= 4 rad/s, and forces in [-20, 20] N.'''
    r = np.random.default_rng(seed)
    x = r.uniform([-1.0, -np.pi, -2.0, -4.0], [1.0, np.pi, 2.0, 4.0], size=(n, 4))
    u = r.uniform(-20.0, 20.0, size=(n, 1))
    return {"x": x, "u": u, "x_next": cartpole_step(x, u) + loose_pole_std(x) * r.standard_normal((n, 4))}
"""))

CELLS += practice_cells("P20.4", "Noise or ignorance?", 3, "extend",
    r"""
An ensemble's disagreement says where the model has not seen data (20.3). It says nothing about a different kind of
uncertainty: a system that is **noisy where the data are dense**. Here the pole hangs in a loose bearing: every
step, its speed gets a random kick, small when the pole is upright or hanging, large when it lies sideways
(`loose_pole_std` above). More data cannot remove that noise; it can only measure it. PETS (Chua et al., 2018)
separates the two: each member predicts a **Gaussian** over the change (a mean and a standard deviation per
component), trained by its negative log-likelihood; the members' predicted standard deviations measure the noise
(*aleatoric* uncertainty), their disagreement about the mean what the data did not cover (*epistemic*).

Write `fit_probabilistic(data, seed)`.

* **Receives** transitions `{"x", "u", "x_next"}` (`loose_pole_data(3000, ...)`) and a seed for every random draw.
* **Returns** a function `predict(x, u)` that takes states `(N, 4)` and forces `(N, 1)` (NumPy) and returns
  `(mean, std)`, two arrays `(E, N, 4)`: each of the E ≥ 3 members' predicted mean of the **next state** and the
  standard deviation of its noise, in physical units.

The architecture, the training and E are yours (Part 20's inputs and normalisation are a good start, and
`EnsembleLinear` stores E members' layers in one tensor). On fresh states in the data's box, the tests ask that, for
the pole's speed: the members' standard deviations, averaged, match the true noise to within 25% on average, and are
at least 2.5 times larger where the pole lies sideways ($|\sin\theta| > 0.9$) than near upright or hanging
($|\sin\theta| < 0.2$) (the truth is 5.3 times); the members agree there (the spread of their means at most 0.35 of
the noise); their average predicts the noise-free next state to within 0.3 of the noise; and away from the data (pole
speeds of 9 to 12 rad/s) they disagree at least 1.5 times more than in the box. Training must take under 45 seconds.
""",
    r"""
def fit_probabilistic(data, seed):
    # YOUR CODE HERE: train E >= 3 members, then return predict(x, u) -> (mean, std), each (E, N, 4)
    raise NotImplementedError
""",
    r"""
def _tests(fn):
    import time
    data = loose_pole_data(3000, seed=2004)
    start = time.perf_counter()
    predict = fn({k: v.copy() for k, v in data.items()}, 0)
    seconds = time.perf_counter() - start
    assert predict is not None and callable(predict), "return the function predict(x, u)"
    assert seconds < 45, f"training took {seconds:.0f} s: keep it under 45 s (smaller networks or fewer steps)"
    r = np.random.default_rng(7)
    x = r.uniform([-1.0, -np.pi, -2.0, -4.0], [1.0, np.pi, 2.0, 4.0], size=(3000, 4))
    u = r.uniform(-20.0, 20.0, size=(3000, 1))
    got = predict(x, u)
    assert got is not None and len(got) == 2, "predict returns the pair (mean, std)"
    mean, std = (np.asarray(a.detach() if torch.is_tensor(a) else a, dtype=float) for a in got)
    assert mean.ndim == 3 and mean.shape[1:] == (3000, 4) and std.shape == mean.shape, (
        f"mean and std are (E, N, 4): one prediction per member, state and component; got {mean.shape}, {std.shape}")
    E = mean.shape[0]
    assert E >= 3, f"an ensemble of at least 3 members, got {E}"
    assert np.all(np.isfinite(mean)) and np.all(np.isfinite(std)) and np.all(std > 0), (
        "every mean must be finite and every standard deviation positive")
    truth = loose_pole_std(x)[:, 3]
    noise, spread = std.mean(0)[:, 3], mean.std(0)[:, 3]                 # aleatoric, epistemic: the pole's speed
    if np.allclose(mean[1:], mean[:1]):
        raise AssertionError("all members predict the same means: start each from its own random weights (and give "
                             "each its own bootstrap resample), or their disagreement can never say anything")
    scale = noise.mean() / truth.mean()
    if np.isclose(np.sqrt(noise.mean()), truth.mean(), rtol=0.3):
        raise AssertionError(f"your standard deviations look like variances (their square root matches the noise): "
                             f"return the standard deviation")
    assert 0.8 <= scale <= 1.25, (
        f"in the data's box the members' standard deviations of the pole's speed average {noise.mean():.4f} rad/s, the "
        f"true noise {truth.mean():.4f} rad/s ({scale:.2f} times): is the standard deviation returned in physical "
        "units (undo the targets' normalisation), and is the variance learned by the negative log-likelihood?")
    side, plumb = np.abs(np.sin(x[:, 1])) > 0.9, np.abs(np.sin(x[:, 1])) < 0.2
    contrast = noise[side].mean() / noise[plumb].mean()
    assert contrast >= 2.5, (
        f"your noise is {contrast:.1f} times larger with the pole sideways than upright or hanging; the truth is "
        f"{truth[side].mean() / truth[plumb].mean():.1f} times. Each member must predict a standard deviation that "
        "depends on the state, trained by the Gaussian negative log-likelihood, not one number for all states")
    accuracy = np.abs(mean.mean(0) - cartpole_step(x, u))[:, 3].mean() / truth.mean()
    assert accuracy <= 0.3, (f"the members' average prediction of the pole's speed is off by {accuracy:.2f} of the "
                             "noise from the noise-free next state: train the means longer")
    agree = spread.mean() / noise.mean()
    assert agree <= 0.35, (f"in the data's box the members' means disagree by {agree:.2f} of the noise: where data are "
                           "dense they should agree, and the noise should go into the standard deviations")
    xo = x.copy()
    xo[:, 3] = r.choice([-1.0, 1.0], 3000) * r.uniform(9.0, 12.0, 3000)
    far = np.asarray(predict(xo, u)[0], dtype=float).std(0)[:, 3].mean() / spread.mean()
    assert far >= 1.5, (f"at pole speeds of 9 to 12 rad/s, which the data never reached, the members disagree only "
                        f"{far:.1f} times more than in the box: is every member trained from its own random start?")
""",
    [r"""Each member's last layer gives 8 numbers per input: 4 means and 4 log-variances of the normalised change.
The loss of one member on one transition is the Gaussian negative log-likelihood, $\sum_j \big[(y_j - \mu_j)^2 /
\sigma_j^2 + \log \sigma_j^2\big] / 2$: a large $\sigma$ excuses an error but pays $\log\sigma$ for it.""",
     r"""Normalise inputs ($[p, \cos\theta, \sin\theta, \dot p, \dot\theta, u]$) and targets (the change) by their
data's mean and spread, as `train_ensemble` does. Predict the log-variance and clamp it to a sane range (say −10 to 3)
before the exponential. At the end, the mean of the next state is `x + mu * spread + mean_of_change`, and its standard
deviation `exp(logvar / 2) * spread` (physical units).""",
     r"""With `EnsembleLinear(E, 6, 128)`, `(E, 128, 128)` and `(E, 128, 8)` and SiLU between them, E = 5 members, a
bootstrap index per member (`torch.randint(N, (E, N))`) and mini-batches of 256 drawn from each member's own rows,
2,000 Adam steps at a learning rate of 1e-3 take a few seconds."""],
    r"""
def fit_probabilistic(data, seed):
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    x, u, x_next = (np.asarray(data[k], dtype=float) for k in ("x", "u", "x_next"))
    feats = lambda x, u: np.concatenate([x[:, :1], np.cos(x[:, 1:2]), np.sin(x[:, 1:2]), x[:, 2:], u], axis=1)
    X, Y = feats(x, u), x_next - x
    mx, sx, my, sy = X.mean(0), X.std(0) + 1e-6, Y.mean(0), Y.std(0) + 1e-9
    Xn = torch.tensor((X - mx) / sx, dtype=torch.float32)
    Yn = torch.tensor((Y - my) / sy, dtype=torch.float32)
    E, N = 5, len(X)
    layers = nn.ModuleList([EnsembleLinear(E, 6, 128), EnsembleLinear(E, 128, 128), EnsembleLinear(E, 128, 8)])

    def net(h):                                            # (E, B, 6) -> means and log-variances (E, B, 4) each
        for layer in layers[:-1]:
            h = F.silu(layer(h))
        out = layers[-1](h)
        return out[..., :4], out[..., 4:].clamp(-10.0, 3.0)

    opt = torch.optim.Adam(layers.parameters(), lr=1e-3)
    boot = torch.randint(N, (E, N), generator=gen)         # member e learns from its own resample boot[e]
    for _ in range(2000):
        rows = boot.gather(1, torch.randint(N, (E, 256), generator=gen))
        mu, logvar = net(Xn[rows])
        # Gaussian negative log-likelihood: the variance absorbs the noise, the mean the physics
        loss = (((mu - Yn[rows]) ** 2) * torch.exp(-logvar) + logvar).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()

    def predict(xq, uq):
        xq, uq = np.asarray(xq, dtype=float), np.asarray(uq, dtype=float)
        h = torch.tensor((feats(xq, uq) - mx) / sx, dtype=torch.float32).expand(E, -1, -1)
        with torch.no_grad():
            mu, logvar = net(h)
        return mu.numpy() * sy + my + xq, np.exp(0.5 * logvar.numpy()) * sy     # back to physical units
    return predict
""", "fit_probabilistic")

# ------------------------------------------------------------------------------------------------------ P20.5
CELLS += practice_cells("P20.5", "Two logs that lie", 3, "debug",
    r"""
Data for a world model rarely comes from `collect`. On a real robot it comes from **logs**, written by different
programs. Here there are two:

* the **state log**, written by the estimator at every tick of the 50 Hz loop: `states["t"]` `(M,)`, the time of the
  reading in seconds; `states["episode"]` `(M,)`; `states["x"]` `(M, 4)`, the state read;
* the **command log**, written by the motor driver: `commands["t"]` `(K,)`, when the driver received a command;
  `commands["u"]` `(K, 1)`, the force. At every tick the controller reads the state, computes a force and sends it;
  that force moves the robot over the step to the next tick's reading. The driver logs it when it receives it, a few
  milliseconds after the reading it was computed from.

Between episodes the robot is reset, which usually takes a second or more and sometimes no time at all (the clock
runs on, and the next episode's first reading comes one tick after the last one). Both loggers sometimes lose a row,
and the driver's log is written by two threads, so now and then two of its rows come out of time order.
`make_transitions(states, commands, dt=0.02)` should turn the two logs into the transitions a model learns from:
`{"x", "u", "x_next"}`, one row for every pair of readings one step `dt` apart in the same episode **whose force is
known**, with that force; every such pair, and nothing else. The version below does not. Run the tests, read what they
say about the transitions, then find and fix every bug.
""",
    r"""
def make_transitions(states, commands, dt=0.02):
    raise NotImplementedError     # delete this line to start debugging the code below
    t, x = np.asarray(states["t"], dtype=float), np.asarray(states["x"], dtype=float)
    stamps, forces = np.asarray(commands["t"], dtype=float), np.asarray(commands["u"], dtype=float)
    # the force in effect when each state was read: the last command the driver had received by then
    k = np.searchsorted(stamps, t, side="right") - 1
    u = forces[np.clip(k, 0, len(forces) - 1)]
    keep = np.abs(np.diff(t) - dt) < dt / 2              # pairs of readings one step apart: no reset, no lost reading
    return {"x": x[:-1][keep], "u": u[:-1][keep], "x_next": x[1:][keep]}
""",
    r"""
def _tests(fn):
    def make_logs(seed, lost_readings, lost_commands, scale=1.0):     # three episodes of a real cart-pole
        r = np.random.default_rng(seed)
        reads, sent, steps, clock = [], [], [], 0.0
        for e, n in enumerate((70, 55, 80)):
            x = np.array([0.0, np.pi, 0.0, 0.0]) + r.uniform(-0.05, 0.05, 4)
            for k in range(n + 1):
                reads.append((clock, e, x))
                u = r.uniform(-20.0, 20.0, size=1)                       # a force at every tick, the last one too
                sent.append((clock + r.uniform(0.002, 0.005), u))        # received 2 to 5 ms after the reading
                if k < n:
                    steps.append((len(reads) - 1, len(sent) - 1))       # reading i, its command, reading i + 1
                    x = cartpole_step(x, u)
                clock += 0.02
            clock += 1.37 if e != 1 else 0.0                             # the resets: 1.37 s, then an instant one
        keep_r = np.setdiff1d(np.arange(len(reads)), lost_readings)
        keep_c = np.setdiff1d(np.arange(len(sent)), lost_commands)
        order = np.arange(len(keep_c))
        for i in range(5, len(order) - 1, 37):                           # two threads write the driver's log:
            order[[i, i + 1]] = order[[i + 1, i]]                        # now and then two rows come out swapped
        states = {"t": scale * np.array([reads[i][0] for i in keep_r]),
                  "episode": np.array([reads[i][1] for i in keep_r]),
                  "x": np.array([reads[i][2] for i in keep_r])}
        commands = {"t": scale * np.array([sent[i][0] for i in keep_c])[order],
                    "u": np.array([sent[i][1] for i in keep_c])[order]}
        known = sum(i not in lost_readings and i + 1 not in lost_readings and c not in lost_commands for i, c in steps)
        return states, commands, known

    states, commands, known = make_logs(20, lost_readings=[40, 150], lost_commands=[12, 90, 160])
    got = fn({k: v.copy() for k, v in states.items()}, {k: v.copy() for k, v in commands.items()}, 0.02)
    assert got is not None and set(got) >= {"x", "u", "x_next"}, "return a dict with the arrays x, u and x_next"
    X, U, Xn = (np.asarray(got[k], dtype=float) for k in ("x", "u", "x_next"))
    assert len(X) == len(U) == len(Xn) and X.shape[1:] == (4,) and U.shape[1:] == (1,), (
        f"x (n, 4), u (n, 1) and x_next (n, 4), one row per transition; got {X.shape}, {U.shape}, {Xn.shape}")
    possible = np.all(np.abs(cartpole_step(X, U) - Xn) < 1e-9, axis=1)   # one 20 ms step under u from x reaches x_next
    if possible.mean() < 0.5:
        fit = np.linalg.lstsq(np.c_[X, U, np.ones(len(X))], Xn - X, rcond=None)[0]
        raise AssertionError(
            f"only {possible.mean():.0%} of your transitions are ones the cart-pole can make: one 20 ms step under the "
            f"force u does not take x to x_next. A model fitted to them learns that the force does almost nothing: a "
            f"straight-line fit says each newton changes the cart's speed by {fit[4, 2]:+.4f} m/s in a step, where the "
            f"real cart-pole's change is about +0.0196 m/s per newton")
    row = {tuple(state): i for i, state in enumerate(states["x"])}
    logged = [row[tuple(a)] for a, b in zip(X, Xn) if tuple(a) in row and row[tuple(a)] + 1 < len(states["x"])
              and np.array_equal(states["x"][row[tuple(a)] + 1], b)]           # pairs of readings next in the log
    across = [i for i in logged if states["episode"][i] != states["episode"][i + 1]]
    gaps = [i for i in logged if states["episode"][i] == states["episode"][i + 1]
            and abs(states["t"][i + 1] - states["t"][i] - 0.02) > 0.01]
    if gaps:
        raise AssertionError(
            f"{len(gaps)} of your transitions pair two readings "
            f"{1000 * (states['t'][gaps[0] + 1] - states['t'][gaps[0]]):.0f} ms apart, a reading between them lost: no "
            "one step of 20 ms takes x to x_next")
    if (~possible).sum() > len(across):
        raise AssertionError(
            f"{(~possible).sum() - len(across)} of your {len(X)} transitions are impossible: some force takes x to "
            "x_next in one step, but not the one you paired with it. Look at those transitions, at the commands "
            "received around their readings, and at what the driver's log says (and does not say) about them")
    if across:
        raise AssertionError(
            f"{len(across)} of your transitions go from the last reading of an episode to the first reading of the "
            "next: no force took the robot there, the reset did (that reset took no time, so the two readings are "
            "one step apart)")
    assert len(X) == known, (f"the logs hold {known} pairs of readings one step apart in an episode whose force is "
                             f"known; your {len(X)} transitions are all real ones, but {known - len(X)} are missing")
    states, commands, known = make_logs(21, lost_readings=[3, 4, 100], lost_commands=[0, 54, 55, 56, 140])
    got = fn({k: v.copy() for k, v in states.items()}, {k: v.copy() for k, v in commands.items()}, 0.02)
    X, U, Xn = (np.asarray(got[k], dtype=float) for k in ("x", "u", "x_next"))
    possible = np.all(np.abs(cartpole_step(X, U) - Xn) < 1e-9, axis=1)
    assert possible.all() and len(X) == known, (
        "two other logs, with readings lost one after another and commands lost three in a row (and the very first "
        f"one): {(~possible).sum()} transitions impossible, {len(X)} returned of {known}")
    states, commands, known = make_logs(21, lost_readings=[3, 4, 100], lost_commands=[0, 54, 55, 56, 140], scale=2.5)
    got = fn(states, commands, 0.05)
    assert len(np.asarray(got["x"])) == known, "dt is an argument: the same logs at 20 Hz with dt = 0.05"
""",
    [r"""Read the first message as a measurement: if a straight-line fit thinks the force barely matters, which force
did each transition get? Print, for the first few readings, the reading's time, the times of the commands around it,
and which one your code chose. Which force moved the robot from this reading to the next?""",
     r"""The force that takes reading $i$ to reading $i + 1$ was computed from reading $i$ and received just **after**
it, before reading $i + 1$. `np.searchsorted` assumes its array is sorted: is the driver's log? And when the driver's
log lost the command of a step, which force moved the robot then: do you know it?""",
     r"""Sort the command log by time first. Then, for each pair of readings, `k = np.searchsorted(stamps, t[:-1],
side="right")` is the first command received after reading $i$; keep the pair only if that command exists and arrived
before reading $i + 1$ (`k < len(stamps)` and `stamps[k] < t[1:]`), the two readings are one step apart and in the same
episode. Its force is `forces[k]`."""],
    r"""
def make_transitions(states, commands, dt=0.02):
    t, x = np.asarray(states["t"], dtype=float), np.asarray(states["x"], dtype=float)
    episode = np.asarray(states["episode"])
    order = np.argsort(commands["t"], kind="stable")       # the driver's log is written by two threads: sort it
    stamps, forces = np.asarray(commands["t"], dtype=float)[order], np.asarray(commands["u"], dtype=float)[order]
    # the force that moves reading i to reading i + 1 is the command received just after reading i
    k = np.searchsorted(stamps, t[:-1], side="right")
    arrived = k < len(stamps)
    known = arrived & (stamps[np.minimum(k, len(stamps) - 1)] < t[1:])    # ... and before the next reading
    keep = known & (episode[1:] == episode[:-1]) & (np.abs(np.diff(t) - dt) < dt / 2)
    return {"x": x[:-1][keep], "u": forces[np.minimum(k, len(stamps) - 1)][keep], "x_next": x[1:][keep]}
""", "make_transitions")
