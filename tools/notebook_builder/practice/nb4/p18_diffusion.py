"""Practice · Part 18 · Diffusion and flow-matching policies: six tasks, from the three names of one prediction to
straightening a flow until one step suffices."""
from common import md, code, practice_cells

PART = 18
CELLS = []

CELLS.append(md(r"""
---
# Part 18 · Diffusion and flow-matching policies

**What Part 18 taught** (`04_learning_to_act.ipynb`, Part 18): **DDPM** noises data in one jump,
$x_t = \sqrt{\bar\alpha_t}\,x_0 + \sqrt{1 - \bar\alpha_t}\,\varepsilon$ (integer steps $t = 0..T$, $\bar\alpha_0 = 1$,
`cosine_schedule(T)` with arrays indexed by step), trains a network to predict $\varepsilon$ from $(x_t, t/T)$, and
samples by $T$ noisy steps down. **DDIM** turns the predicted noise into a predicted clean point
$\hat x_0 = (x_t - \sqrt{1 - \bar\alpha_t}\,\hat\varepsilon)/\sqrt{\bar\alpha_t}$ and re-noises it to an earlier step
with the same $\hat\varepsilon$: a deterministic integrator in a few jumps. **Flow matching** joins noise $x_0$ (at
$t = 0$) and data $x_1$ (at $t = 1$) by the straight line $x_t = (1 - t)\,x_0 + t\,x_1$, regresses the velocity
$x_1 - x_0$, and samples by Euler steps of $\dot x = v(x, t)$; at each point the learned field is the **average**
of the lines through it, so sample paths bend, and one Euler step returns the mean of the data. A policy is the same
machinery with the observation as the condition and a chunk of actions as the sample. The library: `cosine_schedule`,
`Denoiser`, `ddpm_loss`, `ddpm_sample`, `ddim_sample`, `flow_loss`, `flow_sample`, `toy_dataset`,
`generative_train` (`r101.learn.diffusion`).

Conventions, as in Part 18: DDPM's step 0 is clean data; flow's $t = 0$ is noise. Tensors are float32 unless a task
says otherwise.
"""))

CELLS.append(code(r"""
import time
from r101.learn.diffusion import (cosine_schedule, Denoiser, ddpm_loss, ddpm_sample, ddim_sample, flow_loss,
                                  flow_sample, toy_dataset, generative_train)
torch.set_num_threads(2)
SCHEDULE = cosine_schedule(100)                     # T = 100, as in Part 18
print("alpha_bar at steps 0, 1, 50, 100:", SCHEDULE["alpha_bar"][[0, 1, 50, 100]].numpy().round(5))
start = time.perf_counter()                         # P18.6's first flow: two clumps, at (-1.5, 0) and (1.5, 0)
TEACHER = generative_train("flow", toy_dataset("two_modes", 8000, np.random.default_rng(0)), None, 1500, hidden=128,
                           seed=0)[0]
print(f"TEACHER, a flow on two clumps, trained in {time.perf_counter() - start:.0f} s")
"""))

# ------------------------------------------------------------------------------------------------------ P18.1
CELLS += practice_cells("P18.1", "One prediction, three names", 1, "derive and verify",
    r"""
A diffusion network can be trained to predict the noise $\varepsilon$ (as in Part 18), the clean sample $x_0$, or
the **velocity** $v = \sqrt{\bar\alpha_t}\,\varepsilon - \sqrt{1 - \bar\alpha_t}\,x_0$ (Salimans and Ho, 2022: well
scaled at every noise level, and the choice of several recent robot policies). Given the noisy point $x_t$, each
determines the other two. Write `convert(pred, kind_from, kind_to, x_t, alpha_bar)`.

* **Receives** a prediction `pred` $(n, d)$ of kind `kind_from` (`"eps"`, `"x0"` or `"v"`), the noisy points
  `x_t` $(n, d)$ with $x_t = \sqrt{\bar\alpha_t}\,x_0 + \sqrt{1 - \bar\alpha_t}\,\varepsilon$, and $\bar\alpha_t$
  (a number in $(0, 1)$, or a tensor $(n, 1)$ of them).
* **Returns** the same prediction as kind `kind_to`, shape $(n, d)$.

Derive the six conversions on paper (two lines of algebra each, or fewer with one trick); the tests check them on
random points against the definitions, at noise levels from almost clean to almost pure noise.
""",
    r"""
def convert(pred, kind_from, kind_to, x_t, alpha_bar):
    # YOUR CODE HERE
    raise NotImplementedError
""",
    r"""
def _tests(fn):
    g = torch.Generator().manual_seed(0)
    x0 = 1.5 * torch.randn(64, 3, generator=g, dtype=torch.float64)
    eps = torch.randn(64, 3, generator=g, dtype=torch.float64)
    for abar in (0.999, 0.6, 0.05, torch.rand(64, 1, generator=g, dtype=torch.float64) * 0.98 + 0.01):
        a = torch.as_tensor(abar, dtype=torch.float64)
        x_t = a.sqrt() * x0 + (1 - a).sqrt() * eps
        truth = {"eps": eps, "x0": x0, "v": a.sqrt() * eps - (1 - a).sqrt() * x0}
        where = "random noise levels" if torch.is_tensor(abar) else f"alpha_bar {abar}"
        for src in truth:
            for dst in truth:
                got = fn(truth[src].clone(), src, dst, x_t.clone(), abar)
                assert got is not None, f"{src} -> {dst}: return the converted prediction"
                got = torch.as_tensor(got, dtype=torch.float64)
                assert got.shape == x0.shape, f"{src} -> {dst}: shape {tuple(x0.shape)}, got {tuple(got.shape)}"
                if not torch.allclose(got, truth[dst], atol=1e-8):
                    if dst == "v" and torch.allclose(got, -truth[dst], atol=1e-8):
                        raise AssertionError(f"{src} -> v: the sign of v is turned round: "
                                             "v = sqrt(abar) eps - sqrt(1 - abar) x0")
                    raise AssertionError(
                        f"{src} -> {dst} at {where}: wrong by up to {(got - truth[dst]).abs().max():.2e}")
""",
    [r"""Two equations link three unknowns: the forward one, $x_t = \sqrt{\bar\alpha}\,x_0 + \sqrt{1 - \bar\alpha}\,
\varepsilon$, and the definition of $v$. Given $x_t$ and one of the three, solve for the other two.""",
     r"""Write $a = \sqrt{\bar\alpha}$, $b = \sqrt{1 - \bar\alpha}$, so $a^2 + b^2 = 1$. Then
$x_t = a x_0 + b\varepsilon$ and $v = a\varepsilon - b x_0$: a rotation of $(x_0, \varepsilon)$. Its inverse:
$x_0 = a x_t - b v$, $\varepsilon = b x_t + a v$.""",
     r"""Go through $x_0$: from `"eps"`, $x_0 = (x_t - b\varepsilon)/a$; from `"v"`, $x_0 = a x_t - b v$. Then to
`"eps"`: $(x_t - a x_0)/b$; to `"v"`: $a\varepsilon - b x_0$ with that $\varepsilon$."""],
    r"""
def convert(pred, kind_from, kind_to, x_t, alpha_bar):
    a = torch.as_tensor(alpha_bar, dtype=pred.dtype).sqrt()
    b = (1 - torch.as_tensor(alpha_bar, dtype=pred.dtype)).sqrt()
    # (x_t, v) is (x0, eps) turned by the angle whose cosine is a: x_t = a x0 + b eps, v = a eps - b x0
    if kind_from == "eps":
        x0, eps = (x_t - b * pred) / a, pred
    elif kind_from == "x0":
        x0, eps = pred, (x_t - a * pred) / b
    else:
        x0, eps = a * x_t - b * pred, b * x_t + a * pred      # the inverse rotation
    return {"eps": eps, "x0": x0, "v": a * eps - b * x0}[kind_to]
""", "convert")

# ------------------------------------------------------------------------------------------------------ P18.2
CELLS += practice_cells("P18.2", "The step that DDPM undoes", 2, "derive and verify",
    r"""
DDPM's reverse step is built on one Gaussian: given the clean point $x_0$ and the noisy $x_t$, the point one step
earlier is distributed as

$$q(x_{t-1} \mid x_t, x_0) = \mathcal N\big(c_0\,x_0 + c_t\,x_t,\ \tilde\sigma^2 I\big).$$

Derive $c_0$, $c_t$ and $\tilde\sigma^2$ in terms of the schedule ($\alpha_t$, $\bar\alpha_t$, $\bar\alpha_{t-1}$),
from the two facts of the forward process: $x_{t-1} = \sqrt{\bar\alpha_{t-1}}\,x_0 + \sqrt{1 - \bar\alpha_{t-1}}\,
\varepsilon'$ and $x_t = \sqrt{\alpha_t}\,x_{t-1} + \sqrt{1 - \alpha_t}\,\varepsilon''$ with independent noises.
Write `posterior(schedule, t)`.

* **Receives** a schedule as `cosine_schedule` makes it, and `t`, a tensor of integer steps from 1 to $T$.
* **Returns** `(c0, ct, var)`, three tensors shaped like `t`.

The tests check your coefficients against a regression of $x_{t-1}$ on $(x_0, x_t)$ over many samples of the
forward process at six steps, and against values worked out offline at all 100; 1000 calls with all 100 steps must
take under a second.
""",
    r"""
def posterior(schedule, t):
    # YOUR CODE HERE: return (c0, ct, var), each shaped like t
    raise NotImplementedError
""",
    r"""
def _tests(fn):
    sch = SCHEDULE
    abar, alpha = sch["alpha_bar"].double(), sch["alpha"].double()
    steps = torch.tensor([1, 2, 10, 50, 90, 100])
    out = fn(sch, steps)
    assert out is not None and len(out) == 3, "return three tensors: (c0, ct, var)"
    c0, ct, var = (torch.as_tensor(x, dtype=torch.float64).reshape(-1) for x in out)
    assert c0.shape == ct.shape == var.shape == (6,), "each of c0, ct, var must be shaped like t"
    g = torch.Generator().manual_seed(0)
    n = 400_000
    for k, t in enumerate(steps.tolist()):                  # the judge: sample the forward process and regress
        x0 = 1.3 * torch.randn(n, generator=g, dtype=torch.float64) + 0.4
        x_prev = abar[t - 1].sqrt() * x0 + (1 - abar[t - 1]).sqrt() * torch.randn(n, generator=g, dtype=torch.float64)
        x_t = alpha[t].sqrt() * x_prev + (1 - alpha[t]).sqrt() * torch.randn(n, generator=g, dtype=torch.float64)
        X = torch.stack([x0, x_t], 1)
        coef = torch.linalg.lstsq(X, x_prev[:, None]).solution[:, 0]
        resid = (x_prev - X @ coef).var()
        assert abs(c0[k] - coef[0]) < 0.01 and abs(ct[k] - coef[1]) < 0.01, (
            f"step {t}: your mean is {c0[k]:.4f} x0 + {ct[k]:.4f} x_t; the regression over {n:,} samples of the "
            f"forward process gives {coef[0]:.4f} x0 + {coef[1]:.4f} x_t")
        assert abs(var[k] - resid) < 0.01 * max(float(resid), 1e-3) + 2e-5, (
            f"step {t}: your variance is {var[k]:.6f}; the regression's residual variance is {resid:.6f}")
    import base64, json, zlib
    want = torch.tensor(json.loads(zlib.decompress(base64.b64decode(   # all 100 steps, worked out offline
        "eNo9VottpjEIW6UDtBKvAJml6v5rnE3473RSWpKPgLGd/v6qvH/fX/z/9/31++Op4q3fX/wh/H5/hfiZLU052fH9xR8iElvuNls37CR2sOYt"
        "bByN2UhLN5zkWgcbaW8jok0agWh9G/e+Arzk4gusqry+js8GMojgDku7Zty4/TZUbjs2do32fAWXi6EzLbvFqrpeKg1ejw2sylRX6m2YhaN5"
        "rF5sEA29DTnCAFfiFUj4Old1xC82cMOR7btuXRSPRZzh89KUhKFpBO0wfO2DkipBCt5xdAE/KcKkp5Ontd+IjvgVfm2O2o/ZqyTOjCCOVzNc"
        "D51Qv8gdAJOn3fXBXHWIMtCdcL/THidRtwMFLJjyy+1aiWOu0QwffUkwiOJE+ha7PHulleQMqpx1Z2z4CEFHk4bdU8sEcxckNbvK5ltsp1rk"
        "h6k1k3S/mZrYwWkFvoTm1kuifYPhHl6m5IcB6G8IoFhS88PkTB0eEyqg/wrUk8nTAJinfdvRqCiSRQqwZ+zQgKugMgU2aAcJtxJX42kDhgjX"
        "h0AWbEd5B8K99FF8TEVJh5AXJhtWG7bpIV209MPCg7rvIWnL7W5UFDf25QUVqwocwq/tLKayHh6omF9W87LOp4ZG6fjVDrppyVcv1HlY/sHJ"
        "ttVNtQ1Nk9fFfTkrOJADNSJYawjQLkkIOrGwfp/nnIHY2IPFqx54UrNBbC/ouYIYbxBig69f8FwqzZPSITKxImEzbuQQHOuudILUs7qDYucq"
        "Z5oy5xdAeCsAYhzBpciU1HjRoi3hFjLCdBkfZ1wAY2T09GbwnqHK0EFeubGX0Wc8z2Ydav2A7CQUFPHk1UT0ZwhPidlKVJEQzBma0QVe+BBv"
        "UHtolu4f5bImZJ6yC+df2Oh8PxARe2xZOkLJPO3QIlsX3UKEY4NnsD4TydcfBD7h9hpF2kfntNsf1DP6hfmtUdMNMFhanfnHW/FCTJM+uU+c"
        "TRIT7jEcK+2Vv7MyPCzjDVf2dcDVyuYlSXlILfZxUNoBdHPpPA68ZeM6cTR6yB3PNR3hXKF4LdrdjVjhXc4X4CrNKOzGOsalRrDArOaxWpko"
        "qEV4tcel9KwotN80YnCHp/YqeKQHQJ38xNvY6xrjxphW5PhALedhDxMvZ3+gs/4/z/x4gMndi/ekPvkZx2MVNDjxkE9B9DBo6NrY0M31Wb2z"
        "UZo69L33fqDj0wV3qB6i4er8GPYQEHZIVwVN4AA7+RsP7SZcaCavLw3ZL9s5nLMrpLqKkqnYWGmN5u3UapjOgE/vgHWCz+QzJxl04UAzxqq8"
        "2ybYRm+E+FKoPPzNoCu9xKh49WgNjvYGGx1EnoMdnebf3z+AAdUp"))), dtype=torch.float64).cumsum(0) / 1e7
    # want: (100, 3), c0, ct and var at t = 1..100
    every = torch.arange(1, 101)
    got = torch.stack([torch.as_tensor(x, dtype=torch.float64).reshape(-1) for x in fn(sch, every)], 1)
    off = ~torch.isclose(got, want, rtol=2e-4, atol=1e-7)
    if off.any():
        t, j = off.nonzero()[0].tolist()
        raise AssertionError(
            f"against the values worked out offline for all 100 steps, {int(off.any(1).sum())} steps differ, the "
            f"first at t = {t + 1}: {('c0', 'ct', 'var')[j]} = {float(got[t, j]):.7f}, expected "
            f"{float(want[t, j]):.7f}")
    start = time.perf_counter()
    for _ in range(1000):
        fn(sch, every)
    seconds = time.perf_counter() - start
    assert seconds < 1.0, f"1000 calls took {seconds:.1f} s: compute the coefficients from the schedule, do not sample"
""",
    [r"""Both facts are Gaussian, so $(x_{t-1}, x_t)$ given $x_0$ is jointly Gaussian; condition the first on the
second. Or use Bayes: the product of $q(x_t \mid x_{t-1})$ and $q(x_{t-1} \mid x_0)$, both Gaussian in $x_{t-1}$, is
a Gaussian whose precision is the sum of the two precisions.""",
     r"""As a function of $x_{t-1}$: from $q(x_t \mid x_{t-1})$ precision $\alpha_t/\beta_t$ (with $\beta_t =
1 - \alpha_t$) and mean $x_t/\sqrt{\alpha_t}$; from $q(x_{t-1} \mid x_0)$ precision $1/(1 - \bar\alpha_{t-1})$ and
mean $\sqrt{\bar\alpha_{t-1}}\,x_0$. Precisions add; the mean is the precision-weighted average. Simplify with
$\bar\alpha_t = \alpha_t\,\bar\alpha_{t-1}$.""",
     r"""$\tilde\sigma^2 = \beta_t(1 - \bar\alpha_{t-1})/(1 - \bar\alpha_t)$,
$c_0 = \sqrt{\bar\alpha_{t-1}}\,\beta_t/(1 - \bar\alpha_t)$, $c_t = \sqrt{\alpha_t}\,(1 - \bar\alpha_{t-1})/(1 -
\bar\alpha_t)$; index the schedule's arrays with `t` and `t - 1`."""],
    r"""
def posterior(schedule, t):
    t = torch.as_tensor(t)
    abar, abar_prev, alpha = schedule["alpha_bar"][t], schedule["alpha_bar"][t - 1], schedule["alpha"][t]
    beta = 1 - alpha
    # precisions add: alpha_t / beta_t from q(x_t | x_{t-1}), 1 / (1 - abar_{t-1}) from q(x_{t-1} | x_0)
    var = beta * (1 - abar_prev) / (1 - abar)
    c0 = abar_prev.sqrt() * beta / (1 - abar)
    ct = alpha.sqrt() * (1 - abar_prev) / (1 - abar)
    return c0, ct, var
""", "posterior")

# ------------------------------------------------------------------------------------------------------ P18.3
CELLS += practice_cells("P18.3", "DDIM with a dial for noise", 2, "implement",
    r"""
DDPM adds fresh noise at every step; DDIM adds none. The DDIM paper joins them in one family with a dial $\eta$:
at each jump from step $t$ to an earlier step $s$, add fresh noise of standard deviation

$$\sigma = \eta\,\sqrt{\frac{1 - \bar\alpha_s}{1 - \bar\alpha_t}}\;\sqrt{1 - \frac{\bar\alpha_t}{\bar\alpha_s}},$$

and keep the predicted noise's share of $x_s$ small enough that $x_s$ still has the spread the forward process
gives step $s$: $\sqrt{\bar\alpha_s}\,\hat x_0$ plus noise of variance $1 - \bar\alpha_s$ **in total**. $\eta = 0$ is
DDIM, and $\eta = 1$ with all $T$ steps is DDPM. Write `ddim_eta(model, cond, shape, schedule, steps, eta,
generator)`.

* **Receives** the arguments of `ddim_sample` and the dial `eta`.
* **Returns** the samples $x_0$, a tensor of shape `shape`.

Jump through the same times as `ddim_sample` (`np.linspace(T, 0, steps + 1).round()`), and draw from `generator`
in this order: the starting noise `torch.randn(shape, generator=generator)` first, then one such draw for every jump
that does not end at step 0. With that order the tests can demand exactly `ddim_sample`'s
samples at $\eta = 0$ and `ddpm_sample`'s at $\eta = 1$ with $T$ steps, from the same generator; then they check the
spread at $\eta = 0.5$ on data whose best noise prediction is known. `ddpm_sample` and `ddim_sample` are switched off
while your function runs.
""",
    r"""
def ddim_eta(model, cond, shape, schedule, steps, eta, generator=None):
    # YOUR CODE HERE: return the samples, shape `shape`
    raise NotImplementedError
""",
    r"""
def _tests(fn):
    why = "ddpm_sample and ddim_sample are switched off in this task: write the family"
    torch.manual_seed(0)
    net = Denoiser(2, 0, hidden=32, n_blocks=1).eval()       # any network: the samplers' arithmetic is checked
    def call(*args):
        with switched_off(["ddpm_sample", "ddim_sample"], why), torch.no_grad():
            out = fn(*args)
        assert out is not None, "return the samples"
        return torch.as_tensor(out)
    with torch.no_grad():
        want = ddim_sample(net, None, (64, 2), SCHEDULE, 10, torch.Generator().manual_seed(1))
    got = call(net, None, (64, 2), SCHEDULE, 10, 0.0, torch.Generator().manual_seed(1))
    assert got.shape == (64, 2), f"shape (64, 2), got {tuple(got.shape)}"
    assert torch.allclose(got, want, atol=1e-4), (
        f"eta = 0 must be DDIM: your samples differ from ddim_sample's (same start) by up to "
        f"{(got - want).abs().max():.2e}")
    with torch.no_grad():
        want = ddpm_sample(net, None, (64, 2), SCHEDULE, torch.Generator().manual_seed(2))
    got = call(net, None, (64, 2), SCHEDULE, 100, 1.0, torch.Generator().manual_seed(2))
    assert torch.allclose(got, want, atol=1e-3), (
        f"eta = 1 with all 100 steps must be DDPM: your samples differ from ddpm_sample's (same generator) by up to "
        f"{(got - want).abs().max():.2e}; check sigma and the order of the draws")

    class Exact(nn.Module):                         # the best noise prediction for data N(1, 0.6²), fitted per step
        def __init__(self):
            super().__init__()
            self.anchor = nn.Parameter(torch.zeros(1))
            abar, g = SCHEDULE["alpha_bar"], torch.Generator().manual_seed(3)
            x0, e = 1.0 + 0.6 * torch.randn(200_000, generator=g), torch.randn(200_000, generator=g)
            self.slope = torch.zeros(101)
            for t in range(1, 101):                 # E[eps | x_t] is linear in x_t here: its slope, by regression
                u = abar[t].sqrt() * x0 + (1 - abar[t]).sqrt() * e - abar[t].sqrt() * 1.0
                self.slope[t] = (u * e).sum() / (u * u).sum()

        def forward(self, x, t, cond=None):
            t = int(round(float(torch.as_tensor(t).reshape(-1)[0]) * 100))
            return self.slope[t] * (x - SCHEDULE["alpha_bar"][t].sqrt() * 1.0)

    exact = Exact()
    samples = call(exact, None, (40_000, 1), SCHEDULE, 100, 0.5, torch.Generator().manual_seed(4))
    assert abs(float(samples.mean()) - 1.0) < 0.02 and abs(float(samples.std()) - 0.6) < 0.02, (
        f"eta = 0.5, 100 steps, data N(1, 0.6²) and its best noise prediction: your samples have mean "
        f"{float(samples.mean()):.3f} and standard deviation {float(samples.std()):.3f}, not 1 and 0.6: is the total "
        "noise variance of x_s 1 - abar_s, the fresh noise included?")
""",
    [r"""Write $x_s$ as three terms: the predicted clean point, the predicted noise, and fresh noise. You know the
first's coefficient ($\sqrt{\bar\alpha_s}$) and the third's ($\sigma$). How must the second be scaled so that the two
noise terms together have variance $1 - \bar\alpha_s$?""",
     r"""$\hat x_0 = (x_t - \sqrt{1 - \bar\alpha_t}\,\hat\varepsilon)/\sqrt{\bar\alpha_t}$;
$x_s = \sqrt{\bar\alpha_s}\,\hat x_0 + \sqrt{1 - \bar\alpha_s - \sigma^2}\,\hat\varepsilon + \sigma z$: independent
noises add in variance. Draw $z$ only for jumps that end at $s > 0$ (at $s = 0$, $\sigma$ is 0 anyway).""",
     r"""`times = np.linspace(T, 0, steps + 1).round().astype(int)`; `x = torch.randn(shape, generator=generator)`;
for `t, s` in consecutive pairs: `eps = model(x, t / T, cond)`, `x0 = ...`, `sigma = eta * sqrt((1 - ab[s]) / (1 -
ab[t])) * sqrt(1 - ab[t] / ab[s])`, `x = sqrt(ab[s]) * x0 + sqrt(1 - ab[s] - sigma**2) * eps`, and if `s > 0`:
`x = x + sigma * torch.randn(shape, generator=generator)`."""],
    r"""
def ddim_eta(model, cond, shape, schedule, steps, eta, generator=None):
    abar = schedule["alpha_bar"]
    T = len(abar) - 1
    times = np.linspace(T, 0, steps + 1).round().astype(int).tolist()
    x = torch.randn(shape, generator=generator)
    for t, s in zip(times[:-1], times[1:]):
        eps = model(x, t / T, cond)
        x0 = (x - torch.sqrt(1 - abar[t]) * eps) / torch.sqrt(abar[t])
        sigma = eta * torch.sqrt((1 - abar[s]) / (1 - abar[t])) * torch.sqrt(1 - abar[t] / abar[s])
        # the predicted noise keeps what is left of the variance 1 - abar_s once the fresh noise has its share
        x = torch.sqrt(abar[s]) * x0 + torch.sqrt((1 - abar[s] - sigma**2).clamp(min=0)) * eps
        if s > 0:
            x = x + sigma * torch.randn(shape, generator=generator)
    return x
""", "ddim_eta")

# ------------------------------------------------------------------------------------------------------ P18.4
CELLS += practice_cells("P18.4", "Fewer calls with a better integrator", 2, "measure",
    r"""
`flow_sample` integrates the learned field with Euler steps, and every step is a call of the network. Heun's
method (a predictor-corrector) costs two calls per step but its error falls with the square of the step size, where
Euler's falls only in proportion to it. Measure both. Write `convergence(velocity_fn, x0, x1_exact, step_counts)`.

* **Receives** a velocity field `velocity_fn(x, t)` (a tensor $(n, d)$ and a float $t$, returning $(n, d)$), start
  points `x0` $(n, d)$ at $t = 0$, the exact solution `x1_exact` $(n, d)$ at $t = 1$, and a list of step counts.
* **Returns** `(err_euler, err_heun, order_euler, order_heun)`: for each step count, the mean distance
  $\lVert \hat x(1) - x(1)\rVert$ over the points with equal steps of explicit Euler and of Heun's method (Euler's
  step as a predictor, then the average of the velocities at the start and at the predicted end; exactly two calls of
  `velocity_fn` per step), as two arrays; then each method's **order**, the slope $p$ of
  $\log(\text{error}) \approx c - p \log(\text{steps})$ fitted by least squares over all the step counts.

The tests use a field whose solution is known in closed form and compare with numbers worked out offline; then
think about what the orders mean for a flow policy that must plan in a few milliseconds: at an equal number of
network calls, which method wins?
""",
    r"""
def convergence(velocity_fn, x0, x1_exact, step_counts):
    # YOUR CODE HERE: return (err_euler, err_heun, order_euler, order_heun)
    raise NotImplementedError
""",
    r"""
def _tests(fn):
    import base64, json
    J = torch.tensor([[0.0, -1.0], [1.0, 0.0]], dtype=torch.float64)
    calls = {"n": 0}
    def spin(x, t):                                     # dx/dt = (1 + t) J x: a rotation by t + t²/2 in time t
        calls["n"] += 1
        return (1 + t) * x @ J.T
    g = torch.Generator().manual_seed(0)
    x0 = torch.randn(50, 2, generator=g, dtype=torch.float64)
    c, s = np.cos(1.5), np.sin(1.5)
    x1 = x0 @ torch.tensor([[c, -s], [s, c]], dtype=torch.float64).T
    counts = [2, 4, 8, 16, 32, 64]
    out = fn(spin, x0.clone(), x1.clone(), counts)
    assert out is not None and len(out) == 4, "return four things: (err_euler, err_heun, order_euler, order_heun)"
    e_eu, e_he = np.asarray(out[0], dtype=float), np.asarray(out[1], dtype=float)
    assert e_eu.shape == (6,) and e_he.shape == (6,), "one error per step count, for each method"
    assert calls["n"] == 3 * sum(counts), (
        f"Euler and Heun over these step counts make {3 * sum(counts)} calls of velocity_fn (one and two per step); "
        f"yours made {calls['n']}")
    want = json.loads(base64.b64decode(
        "eyJldWxlciI6IFswLjg3NzMxNzgxNTg2NzE4MDIsIDAuNDczNzAzNTkzNTcxMzM2ODUsIDAuMjM2Nzg5ODg4NTgyNzU1NCwgMC4x"
        "MTY4NDU5OTYyMzc1NDUzLCAwLjA1Nzg0MDY1NjE5MTUyNDQ0LCAwLjAyODc1MTM4NDI0NDc3NjcyOF0sICJoZXVuIjogWzAuMjE3"
        "OTA4OTMxMjYxMzk3NTcsIDAuMDU1ODEwMTIxOTQwMDE0OTUsIDAuMDE0MDMyMTk1MDY3NjA1MzYxLCAwLjAwMzUxNDIxODQ0MDc1"
        "NDA4MzgsIDAuMDAwODc5MDAxMTg4MjgzODk0MiwgMC4wMDAyMTk3ODA0ODY1MTk3NzY4N10sICJvcmRlcl9ldWxlciI6IDAuOTkz"
        "NjQxOTA3NzU2NzE2NSwgIm9yZGVyX2hldW4iOiAxLjk5MjI5Mjg2MDM1OTgzNTh9").decode())        # worked out offline
    assert np.allclose(e_eu, want["euler"], rtol=1e-6), (
        f"Euler's errors: expected {np.round(want['euler'], 6)}, got {e_eu.round(6)}")
    assert np.allclose(e_he, want["heun"], rtol=1e-6), (
        f"Heun's errors: expected {np.round(want['heun'], 8)}, got {e_he.round(8)}: the corrector averages the "
        "velocity at (x, t) and at (x + h v, t + h)")
    assert abs(float(out[2]) - want["order_euler"]) < 1e-6 and abs(float(out[3]) - want["order_heun"]) < 1e-6, (
        f"orders: expected {want['order_euler']:.4f} and {want['order_heun']:.4f} (the slopes of log error against log "
        f"steps, by least squares, sign so that they are positive), got {float(out[2]):.4f} and {float(out[3]):.4f}")
    decay = lambda x, t: -(1 + 2 * t) * x                          # x(1) = x(0) exp(-2)
    out = fn(decay, x0, x0 * np.exp(-2.0), [16, 32, 64])
    assert 0.8 < float(out[2]) < 1.2 and 1.8 < float(out[3]) < 2.2, (
        f"on dx/dt = -(1 + 2t) x the orders should be near 1 and 2, got {float(out[2]):.2f} and {float(out[3]):.2f}")
""",
    [r"""Write the two integrators first, each a loop over equal steps of size $h = 1/N$. Then the errors, then a
straight-line fit in log-log axes.""",
     r"""Heun: `k1 = v(x, t)`, `k2 = v(x + h * k1, t + h)`, `x = x + h / 2 * (k1 + k2)`. The error is the mean over
the points of the norm of the difference. For the order, fit `log(err) = c - p log(N)` with `np.polyfit(np.log(N),
np.log(err), 1)`: its slope is $-p$."""],
    r"""
def convergence(velocity_fn, x0, x1_exact, step_counts):
    def euler(n):
        x, h = x0, 1.0 / n
        for i in range(n):
            x = x + h * velocity_fn(x, i * h)
        return x

    def heun(n):
        x, h = x0, 1.0 / n
        for i in range(n):
            k1 = velocity_fn(x, i * h)
            k2 = velocity_fn(x + h * k1, (i + 1) * h)          # the velocity where Euler's step would land
            x = x + h / 2 * (k1 + k2)                          # their average: O(h³) per step, O(h²) in all
        return x

    err = lambda x: float(torch.linalg.norm(torch.as_tensor(x) - x1_exact, dim=1).mean())
    e_eu = np.array([err(euler(n)) for n in step_counts])
    e_he = np.array([err(heun(n)) for n in step_counts])
    order = lambda e: -np.polyfit(np.log(step_counts), np.log(e), 1)[0]
    return e_eu, e_he, order(e_eu), order(e_he)
""", "convergence")

# ------------------------------------------------------------------------------------------------------ P18.5
CELLS += practice_cells("P18.5", "The exact field of a mixture", 3, "derive and verify",
    r"""
Part 18 said that a trained flow's field is, at each point, the average of the straight lines through it. For
data whose distribution you know, that average can be written down. Take data from a mixture of Gaussians, $x_1 \sim
\sum_k w_k\,\mathcal N(m_k, s^2 I)$, noise $x_0 \sim \mathcal N(0, I)$ independent of it, and the path $x_t = (1 -
t)\,x_0 + t\,x_1$. The field flow matching learns, if the network is perfect, is

$$v^\star(x, t) = \mathbb E\,[\,x_1 - x_0 \mid x_t = x\,].$$

Derive it in closed form and write `mixture_velocity(x, t, means, std, weights)`.

* **Receives** points `x` $(n, d)$, a time $t \in [0, 1)$ (a float), the components' `means` $(K, d)$, their
  common standard deviation `std` ($s > 0$) and `weights` $(K,)$ summing to 1.
* **Returns** $v^\star(x, t)$, shape $(n, d)$.

It must stay finite and accurate for points far from every component (at 20 from the nearest mean) and for $t$ up to
0.999, and evaluate 100,000 points in under 0.2 s. The tests check it three ways: at $t = 0$, where you know the
answer from Part 18; by the property that defines a conditional mean (what is left over, $x_1 - x_0 - v^\star(x_t,
t)$, is uncorrelated with anything computed from $(x_t, t)$), on samples of the path; and by integrating your field
from noise and comparing what arrives with the mixture.
""",
    r"""
def mixture_velocity(x, t, means, std, weights):
    # YOUR CODE HERE: return v*(x, t), shape (n, d)
    raise NotImplementedError
""",
    r"""
def _tests(fn):
    dt = torch.float64
    means = torch.tensor([[-1.5, 0.0], [1.5, 0.5], [0.0, 2.0]], dtype=dt)
    weights, std = torch.tensor([0.5, 0.3, 0.2], dtype=dt), 0.3

    def call(x, t):
        out = fn(x, t, means.clone(), std, weights.clone())
        assert out is not None, "return the velocities"
        return torch.as_tensor(out, dtype=dt)

    g = torch.Generator().manual_seed(0)
    x = torch.randn(200, 2, generator=g, dtype=dt)
    got = call(x, 0.0)
    assert got.shape == (200, 2), f"one velocity per point: (200, 2), got {tuple(got.shape)}"
    assert torch.allclose(got, weights @ means - x, atol=1e-8), (
        "at t = 0 the point is the noise itself, which says nothing about the data: v* is the data's mean minus x")
    far = torch.tensor([[20.0, -20.0], [-25.0, 3.0], [0.0, 30.0]], dtype=dt)
    for t in (0.3, 0.9, 0.999):
        assert torch.isfinite(call(far, t)).all(), (
            f"at t = {t}, points far from every component give inf or nan: the components' weights there are "
            "ratios of tiny numbers; compute them from log-probabilities (logsumexp)")
    # the defining property: the residual is uncorrelated with functions of (x_t, t)
    n = 400_000
    comp = torch.multinomial(weights, n, replacement=True, generator=g)
    x1 = means[comp] + std * torch.randn(n, 2, generator=g, dtype=dt)
    x0 = torch.randn(n, 2, generator=g, dtype=dt)
    times = torch.linspace(0.0, 0.98, 50, dtype=dt)              # 50 times, so that each call shares one t
    t = times[torch.randint(50, (n,), generator=g)][:, None]
    xt = (1 - t) * x0 + t * x1
    v = torch.empty(n, 2, dtype=dt)
    for tt in times.tolist():
        idx = (t[:, 0] == tt).nonzero().flatten()
        v[idx] = call(xt[idx], tt)
    r = (x1 - x0) - v
    feats = {"1": torch.ones(n, 1, dtype=dt), "x_t": xt, "t x_t": t * xt, "tanh(2 x_t)": torch.tanh(2 * xt),
             "x_t²": xt**2 - (xt**2).mean(0),
             "a bump at the third mean": torch.exp(-((xt - t * means[2]) ** 2).sum(1, keepdim=True))}
    for name, f in feats.items():
        corr = (r[:, :, None] * f[:, None, :]).mean(0) / (r.std(0)[:, None] * f.std(0).clamp(min=1e-9)[None] + 1e-12)
        if name == "1":
            corr = r.mean(0) / r.std(0)
        assert corr.abs().max() < 0.012, (
            f"the residual x1 - x0 - v(x_t, t) is correlated with {name} (correlation {corr.abs().max():.3f}): v is "
            "not the conditional mean of x1 - x0 given x_t")
    # integrate from noise: what arrives must be the mixture
    xs = torch.randn(20_000, 2, generator=g, dtype=dt)
    h = 0.999 / 200
    for i in range(200):
        k1 = call(xs, i * h)
        k2 = call(xs + h * k1, (i + 1) * h)
        xs = xs + h / 2 * (k1 + k2)
    nearest = torch.cdist(xs, means).argmin(1)
    shares = torch.bincount(nearest, minlength=3).double() / len(xs)
    assert torch.allclose(shares, weights, atol=0.02), (
        f"integrated from noise, your field sends {shares.numpy().round(3)} of the points to the three components, "
        f"whose weights are {weights.numpy()}")
    for k in range(3):
        pts = xs[nearest == k]
        assert torch.allclose(pts.mean(0), means[k], atol=0.05) and abs(float(pts.std(0).mean()) - std) < 0.05, (
            f"the points arriving at component {k} have mean {pts.mean(0).numpy().round(3)} and spread "
            f"{float(pts.std(0).mean()):.3f}, not {means[k].numpy()} and {std}")
    big = torch.randn(100_000, 2, generator=g, dtype=dt)
    start = time.perf_counter()
    call(big, 0.5)
    seconds = time.perf_counter() - start
    assert seconds < 0.2, f"100,000 points took {seconds:.2f} s: vectorise over the points and the components"
""",
    [r"""Condition on the component first. Given that $x_1$ came from component $k$, $x_t$ and $x_1 - x_0$ are jointly
Gaussian: what is $\mathbb E[x_1 - x_0 \mid x_t, k]$? Then: how likely is each component, given $x_t$?""",
     r"""Given component $k$, write $x_1 = m_k + s z_1$, $x_0 = z_0$: then $x_t = t m_k + (t s z_1 + (1 - t) z_0)$, a
Gaussian with mean $t m_k$ and variance $\sigma_t^2 = (1 - t)^2 + t^2 s^2$ per coordinate. Regressing the
Gaussian $x_1 - x_0 = m_k + s z_1 - z_0$ on it gives $\mathbb E[x_1 - x_0 \mid x_t, k] = m_k + \frac{t s^2 - (1 -
t)}{\sigma_t^2}(x_t - t m_k)$. The components' posterior weights are $\gamma_k \propto w_k\,
\mathcal N(x_t; t m_k, \sigma_t^2 I)$, and $v^\star$ is the $\gamma$-weighted sum.""",
     r"""`var = (1 - t)**2 + t**2 * std**2`; `logits = log(weights) - ((x[:, None] - t * means[None])**2).sum(-1) / (2 *
var)` (the normalising constants are equal for every component); `gamma = softmax(logits, dim=1)`;
`per = means[None] + (t * std**2 - (1 - t)) / var * (x[:, None] - t * means[None])`; `v = (gamma[..., None] *
per).sum(1)`."""],
    r"""
def mixture_velocity(x, t, means, std, weights):
    x = torch.as_tensor(x)
    means, weights = torch.as_tensor(means, dtype=x.dtype), torch.as_tensor(weights, dtype=x.dtype)
    var = (1 - t) ** 2 + t**2 * std**2                    # the spread of x_t within one component, per coordinate
    diff = x[:, None, :] - t * means[None]                # (n, K, d): x_t minus each component's mean of x_t
    # which component produced x_t: posterior weights from log-probabilities, so that far points stay finite
    gamma = torch.softmax(torch.log(weights)[None] - (diff**2).sum(-1) / (2 * var), dim=1)
    # within a component (x_t, x1 - x0) is Gaussian: the regression of x1 - x0 on x_t
    per_component = means[None] + (t * std**2 - (1 - t)) / var * diff
    return (gamma[..., None] * per_component).sum(1)
""", "mixture_velocity")

# ------------------------------------------------------------------------------------------------------ P18.6
CELLS += practice_cells("P18.6", "One step where the teacher needs fifty", 3, "extend",
    r"""
The first cell of this Part trained a flow, `TEACHER`, on Part 18's two clumps. Integrated with 50 Euler steps it
samples them well; with one step it returns the mean of the data (18.4), between the clumps. Fifty network calls per
sample is too slow for a policy that must answer at the robot's rate. Make a new velocity field that does the
teacher's work in a step or two: write `fast_student(teacher, seed=0)`, which returns `student(x, t)` such that a few
Euler steps of the student take each noise sample where 50 Euler steps of the teacher take **the same** sample.

* **Receives** `teacher`, the trained flow as a function `teacher(x, t)` (`x` $(n, 2)$, $t$ a number in $[0, 1]$;
  it returns velocities $(n, 2)$), and a seed for your own draws.
* **Returns** a velocity field `student(x, t)` with the same call, as a `Denoiser` or any function.

The tests sample your student from fresh noise with **1, 2 and 4** Euler steps ($x \leftarrow x + v(x, k/n)/n$ for
$k = 0..n-1$). For each, the samples must land on average within 0.15 of where the teacher's 50 steps take the same
noise; with one step, at least 75% must land within 0.5 of a clump's centre $(\pm 1.5, 0)$, at least 35% at each.
Everything, the training included, must take under 90 s, and one call of the student may cost at most three calls of
the teacher.
The teacher answers only while your function runs, and not under any name while your student samples; `TEACHER`
itself and `generative_train` are switched off while your function runs.
""",
    r"""
def fast_student(teacher, seed=0):
    # YOUR CODE HERE: return student(x, t)
    raise NotImplementedError
""",
    r"""
def _tests(fn):
    net, lent = TEACHER, {"open": True}

    @torch.no_grad()
    def teacher(x, t):                               # the teacher, lent to fn while it runs
        assert lent["open"], "the teacher was lent for training only: your student may not call it"
        return net(x, t)

    why = "TEACHER and generative_train are switched off in this task: use the teacher you are given, and train"
    print("fast_student: your training (the reference takes about 10 s) ...")
    start = time.perf_counter()
    with switched_off(["TEACHER", "generative_train"], why):
        student = fn(teacher)
    lent["open"] = False
    seconds = time.perf_counter() - start
    assert seconds <= 90, f"fast_student took {seconds:.0f} s, more than the 90 s allowed"
    assert callable(student), "return the student, a function student(x, t)"
    g = torch.Generator().manual_seed(123)
    noise = torch.randn(4000, 2, generator=g)
    with torch.no_grad():
        target, teacher_ms = noise.clone(), []       # where the teacher's 50 Euler steps take the same noise
        for i in range(50):
            clock = time.perf_counter()
            target = target + net(target, i / 50) / 50
            teacher_ms.append((time.perf_counter() - clock) * 1e3)
        teacher_one = noise + net(noise, 0.0)
        landed, student_ms = {}, []

        def refuse(*args, **kwargs):
            raise AssertionError("your student may not call the teacher: it must do the work itself")
        net.forward = refuse                         # under any name, the teacher refuses while the student samples
        try:
            for n in (1, 2, 4):
                x = noise.clone()
                for k in range(n):
                    clock = time.perf_counter()
                    v = student(x, k / n)
                    student_ms.append((time.perf_counter() - clock) * 1e3)
                    x = x + torch.as_tensor(v).float().reshape(4000, 2) / n
                landed[n] = x
        finally:
            del net.forward
    teacher_ms, student_ms = float(np.median(teacher_ms)), float(np.median(student_ms))
    assert student_ms <= 3 * teacher_ms, (
        f"one call of your student for 4000 points takes {student_ms:.1f} ms, more than three calls of the teacher "
        f"({teacher_ms:.1f} ms each): the student must do the work in one evaluation of a network of its own")
    centres = torch.tensor([[-1.5, 0.0], [1.5, 0.0]])
    one = landed[1]
    near = (torch.cdist(one, centres).min(1).values < 0.5).float().mean()
    teacher_near = (torch.cdist(teacher_one, centres).min(1).values < 0.5).float().mean()
    right = (one[:, 0] > 0).float().mean()
    assert near >= 0.75, (
        f"one Euler step of your student puts {near:.0%} of the samples within 0.5 of a clump (the teacher's one "
        f"step: {teacher_near:.0%}, at the mean of the data); expected at least 75%")
    assert min(right, 1 - right) >= 0.35, f"{right:.0%} of the samples land on the right: keep both clumps, 35% each"
    gaps = {n: float((x - target).norm(dim=1).mean()) for n, x in landed.items()}
    if gaps[1] < 0.15 and max(gaps[2], gaps[4]) >= 0.15:
        raise AssertionError(
            f"one step of your student lands where the teacher goes ({gaps[1]:.3f} away on average), but 2 and 4 "
            f"steps land on average {gaps[2]:.3f} and {gaps[4]:.3f} away: a velocity field must be right all along "
            "the path, at every t, not only at t = 0")
    for n, gap in gaps.items():
        steps = "1 Euler step of your student lands" if n == 1 else f"{n} Euler steps of your student land"
        assert gap < 0.15, (f"{steps} on average {gap:.3f} from where the teacher's 50 steps take the same noise; "
                            "expected under 0.15")
""",
    [r"""A field whose sample paths are **straight** lines from noise to data is followed exactly by one Euler step,
and by any number. The teacher's own paths bend. Which training pairs would teach a new field whose paths are
straight and still end where the teacher's end?""",
     r"""Reflow (Liu, Gong and Liu, *Flow Straight and Fast*, 2022): pair each noise sample $z$ with where the
teacher takes it, $x_1 = \Phi(z)$ (integrate the teacher with many small steps), and train the student by flow
matching on these **fixed** pairs: $t \sim U(0, 1)$, $x_t = (1 - t) z + t x_1$, regress $v(x_t, t)$ onto
$x_1 - z$. Lines between such pairs hardly cross, so the student's field is nearly constant along each path.""",
     r"""10,000 pairs from 50 Euler steps of the teacher; a `Denoiser(2, 0, hidden=128, n_blocks=2)`; AdamW at 1e-3
with a cosine decay, about 1200 steps of batches of 256; return the trained network in eval mode."""],
    r"""
def fast_student(teacher, seed=0, pairs=10_000, steps=1200):
    stream = torch.Generator().manual_seed(seed)
    torch.manual_seed(seed)
    with torch.no_grad():                                 # the teacher's own coupling: noise -> where it takes it
        z = torch.randn(pairs, 2, generator=stream)
        x1 = z.clone()
        for i in range(50):
            x1 = x1 + teacher(x1, i / 50) / 50
    student = Denoiser(2, 0, hidden=128, n_blocks=2)
    optimizer = torch.optim.AdamW(student.parameters(), lr=1e-3)
    decay = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps)
    for _ in range(steps):
        i = torch.randint(pairs, (256,), generator=stream)
        t = torch.rand(256, 1, generator=stream)
        xt = (1 - t) * z[i] + t * x1[i]                   # straight lines between pairs that no longer cross
        loss = ((student(xt, t.squeeze(1)) - (x1[i] - z[i])) ** 2).mean()
        optimizer.zero_grad(); loss.backward(); optimizer.step(); decay.step()
    return student.eval()
""", "fast_student")
