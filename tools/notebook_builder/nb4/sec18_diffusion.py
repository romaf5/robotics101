"""Part 18 · Diffusion and flow-matching policies.  Turn noise into a whole plan, so that a policy can give either
of two good answers and never their average.

The ring of eight Gaussians and what regression does with it; DDPM (forward process, noise prediction, the reverse
sampler); DDIM with few steps; flow matching (straight training lines, a learned velocity field, the curved paths it
actually follows); the same machinery conditioned on an observation, as a chunk policy on the two-way reaching task;
cloning, ACT, diffusion and flow compared on pick-and-place; what today's systems use.  Every module-level name of
this Part starts with p18_, so that no cell of an earlier Part of this notebook reads a name this Part rebinds.
"""
from common import md, code, src, video, quiz_cells, exercise_cells, measured

PART = 18
CELLS = []

# ------------------------------------------------------------------------------------------------------ header
CELLS.append(md(r"""
---
# Part 18 · Diffusion and flow-matching policies

Part 17 ended on a fork. Demonstrations go round an obstacle on the left or on the right, and a network that
predicts a whole chunk of actions by regression predicts **a single plan between** a left plan and a right plan:
with squared error their average; with the L1 loss that Part 17's chunk regressor uses, a median per number, which
with as many left as right demonstrations can lie anywhere between the two. The plan that regressor learned goes
straight into the obstacle. ACT's answer was a latent variable that picks the side. This Part gives the other
answer, the one many recent robot foundation models use: **do not predict a plan, sample one.** Start from random
noise and let a network turn it, step by step, into a plan that looks like a demonstration. Different noise gives
a different plan, so the model can hold many answers at once, and every answer it gives is one of them, never the
mean of several.

You have probably met diffusion models for images. What is new here is the policy view (a distribution over chunks
of actions *given an observation*), the cost of sampling when a robot is waiting for its next action, and flow
matching with a handful of Euler steps, which many recent systems use (18.7 keeps the reasons usually given for that
apart from what this Part measures).

**What you build**

* A toy with eight answers (a ring of Gaussians), and what regression does with it.
* DDPM in four pieces: the forward process, the noise-prediction loss, the network, the reverse sampler. Then
  DDIM, which samples in fewer, larger, deterministic steps.
* Flow matching: straight lines from noise to data, a learned velocity field, and the curved paths it really
  follows.
* A diffusion policy and a flow policy on the two-way reaching task: plans on both sides, none in between.
* The comparison that closes this notebook: cloning, ACT, diffusion and flow on pick-and-place.

**Two clocks that run in opposite directions.** Diffusion counts integer steps $t = 0, \dots, T$ with **$t = 0$
the clean data** and $t = T$ (almost) pure noise; sampling counts *down*. Flow matching uses a continuous time
$t \in [0, 1]$ with **$t = 0$ the noise** and $t = 1$ the data; sampling counts *up*. Both are the library's
conventions (the comment at the top of `r101/learn/diffusion.py`), and both are common in the literature, so
check which one a paper uses before you read its formulas.
"""))

CELLS.append(video(18))

# ------------------------------------------------------------------------------------------------------ 18.1
CELLS.append(md(r"""
## 18.1 Many answers at once

The smallest problem with several right answers is a cloud of points with several clumps. The **ring** has eight:
Gaussians with standard deviation 0.1, evenly spaced on a circle of radius 2, all equally likely. A good
generative model should put its samples in the clumps, all eight of them, in equal shares.
"""))

CELLS.append(src("learn.diffusion", "toy_dataset"))

CELLS.append(code(r"""
from contextlib import contextmanager


@contextmanager
def p18_threads(n):
    '''Run a block on n CPU threads, then restore the thread count.'''
    before = torch.get_num_threads()
    torch.set_num_threads(n)
    try:
        yield
    finally:
        torch.set_num_threads(before)

def p18_one_thread():
    '''Run a block on one CPU thread, the setting of this Part's live trainings and timings.'''
    return p18_threads(1)

def p18_loss_line(log):
    '''The training log's mean loss over its first and its last window of steps, with the windows' sizes.'''
    steps, loss = log["step"], log["loss"]
    if len(steps) == 1:
        return f"loss {loss[0]:.3f} over its {steps[0]:,} steps"
    return (f"loss {loss[0]:.3f} over the first {steps[0]:,} steps, "
            f"{loss[-1]:.3f} over the last {steps[-1] - steps[-2]:,}")


p18_modes = 2.0 * np.stack([np.cos(np.arange(8) * np.pi / 4), np.sin(np.arange(8) * np.pi / 4)], axis=1)

def p18_ring_stats(samples):
    '''(share of samples within 0.3 = 3 standard deviations of a mode, smallest share any one mode receives).'''
    d = np.linalg.norm(np.asarray(samples)[:, None, :] - p18_modes[None], axis=2)
    near = d.min(axis=1) < 0.3
    return near.mean(), (np.bincount(d.argmin(axis=1)[near], minlength=8) / len(d)).min()

p18_ring = toy_dataset("ring", 20000, np.random.default_rng(0))
print("the data itself: {:.3f} of the points near a mode; the emptiest mode holds {:.3f} of them"
      .format(*p18_ring_stats(p18_ring)))
"""))

CELLS.append(md(r"""
A generative model is a function from noise to data: feed it a random vector, get a sample. The obvious way to
learn such a function is regression: draw a noise vector $z$, draw a data point $x$, and train a network $f$ so
that $f(z) \approx x$ in squared error. Try it.
"""))

CELLS.append(code(r"""
def p18_regress_from_noise(data, steps, seed=0):
    '''An MLP trained by squared error to map fresh noise z to data points x (random pairs): f(z) ~ x.'''
    seed_everything(seed)
    f = nn.Sequential(nn.Linear(2, 128), nn.ReLU(), nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, 2))
    optimizer = torch.optim.Adam(f.parameters(), lr=1e-3)
    data = torch.as_tensor(data)
    for _ in range(steps):
        x = data[torch.randint(0, len(data), (256,))]   # a minibatch of data points...
        z = torch.randn(256, 2)                         # ...each paired with fresh noise
        loss = F.mse_loss(f(z), x)
        optimizer.zero_grad(); loss.backward(); optimizer.step()
    return f

p18_regressor_net = p18_regress_from_noise(p18_ring, scaled(1000))
with torch.no_grad():
    p18_regressed = p18_regressor_net(torch.randn(2000, 2)).numpy()
print(f"regression from noise: mean output {p18_regressed.mean(0).round(3) + 0.0}, "
      f"spread (std) {p18_regressed.std(0).round(3)}")
print(f"share of outputs near a mode: {p18_ring_stats(p18_regressed)[0]:.3f}")

fig, ax = plt.subplots(figsize=(4.6, 4.4))
ax.scatter(*p18_ring[:2000].T, s=3, color=MUTED, label="data")
ax.scatter(*p18_regressed.T, s=14, color=PALETTE[6], label="regression's outputs")
ax.set(xlim=(-3, 3), ylim=(-3, 3), aspect="equal")
finish(ax, "Noise in, the mean out", legend=False)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.06), ncol=2)
plt.show()
"""))

CELLS.append(md(r"""
**What to notice.** The network ignores its input. Every output sits at the centre of the ring (the printed mean is
within a few hundredths of zero and the spread below a hundredth), where there is no data at all, and no output is
near a mode. That
is what squared error asks for: the noise $z$ says nothing about which data point it was paired with, so the best
prediction for every $z$ is the average of all the data. This is the failure of Part 17's chunk regressor again
(a single answer between the right ones), with eight answers instead of two.

The way out is to stop asking for the whole journey from noise to data in one jump. Corrupt the data a little at
a time, and train a network to undo *one small step*. Near the data, a slightly noisy point has very few clean
points that could have produced it, so the average of those few is a good answer; far from the data, the average
is vague, but a small step only has to move in roughly the right direction. Chained together, the small steps carry
noise to one clump or another, and which one depends on the noise you started from. Diffusion (18.2 and 18.3) and
flow matching (18.4) are two ways of making the steps.
"""))

# ------------------------------------------------------------------------------------------------------ 18.2
CELLS.append(md(r"""
## 18.2 Diffusion in four pieces

**1. The forward process** destroys data gradually. In a diffusion model (Sohl-Dickstein et al., 2015), as DDPM
(Ho, Jain and Abbeel, 2020) uses it, each step shrinks the
point a little and adds a little Gaussian noise, $x_t = \sqrt{\alpha_t}\,x_{t-1} + \sqrt{\beta_t}\,\varepsilon$ with
$\alpha_t = 1 - \beta_t$. ($\beta$ has now meant three things in three Parts, each the usual letter in its own
field: DAgger's mixing probability in 16, ACT's KL weight in 17, and here $\beta_t$, the variance of the noise added
at step $t$.) Gaussians compose, so step $t$ can be reached from the clean point in one jump,

$$x_t = \sqrt{\bar\alpha_t}\;x_0 + \sqrt{1 - \bar\alpha_t}\;\varepsilon, \qquad \bar\alpha_t = \prod_{s=1}^{t} \alpha_s,
\qquad \varepsilon \sim \mathcal N(0, I).$$

$\bar\alpha_t$ falls from 1 (clean) to nearly 0 (pure noise), and its path is the **noise schedule**. The library
uses the cosine schedule of Nichol and Dhariwal (2021), with one change: each $\beta_t$ is capped at 0.5 instead of
the usual 0.999. The cap only touches the last steps; it keeps $\bar\alpha_T$ near $3 \times 10^{-4}$ instead of
about $10^{-7}$, and 18.3 shows why that matters.
"""))

CELLS.append(src("learn.diffusion", "cosine_schedule"))

CELLS.append(code(r"""
p18_schedule = cosine_schedule(100)
p18_abar = p18_schedule["alpha_bar"]
p18_abar_uncapped = cosine_schedule(100, max_beta=0.999)["alpha_bar"]
print(f"alpha_bar at the last step: {p18_abar[-1].item():.1e} with the cap, {p18_abar_uncapped[-1].item():.1e} without it")

def p18_noised(x0, t, seed=0):
    '''The forward process in one jump: x_t = sqrt(abar_t) x_0 + sqrt(1 - abar_t) noise.'''
    noise = torch.randn(x0.shape, generator=torch.Generator().manual_seed(seed))
    return torch.sqrt(p18_abar[t]) * x0 + torch.sqrt(1 - p18_abar[t]) * noise

fig, axes = plt.subplots(1, 4, figsize=(13, 3.5))
for ax, step in zip(axes, [0, 30, 60, 100]):
    ax.scatter(*p18_noised(torch.as_tensor(p18_ring[:1500]), step).T, s=2, color=PALETTE[0])
    ax.set(xlim=(-3.2, 3.2), ylim=(-3.2, 3.2), aspect="equal", xticks=[], yticks=[])
    finish(ax, f"t = {step}:  alpha_bar = {p18_abar[step].item():.1e}")
plt.tight_layout(); plt.show()
"""))

CELLS.append(md(r"""
At $t = 30$ the clumps have smeared into a fuzzy ring; at $t = 60$ the ring has filled in to a blob; at $t = 100$
nothing of the data is left but a standard Gaussian, which we know how to sample.

**2. The loss.** Pick a clean point $x_0$, a step $t$ and noise $\varepsilon$; build $x_t$ by the formula above; ask
a network for the noise: $\;L = \lVert \varepsilon - \varepsilon_\theta(x_t, t) \rVert^2$. This is plain regression
with a target the network can learn, because the target is the *average* of the noises that could have produced
$x_t$, a single smooth function of $x_t$ and $t$. That average is exactly the information needed to step towards
the data: it equals $-\sqrt{1 - \bar\alpha_t}$ times the gradient of the log-density of the noisy data (the
"score"), so the network learns which way is uphill towards the data.

**3. The network** reads $x_t$, the time $t/T$ (as sinusoidal features, as in a Transformer) and, for a policy, an
observation. It is an MLP with residual blocks; time and observation enter every block as a feature-wise scale and
shift (FiLM, Perez et al., 2017). The same class serves diffusion and flow matching, and is shown whole.
"""))

CELLS.append(src("learn.diffusion", "time_embedding", "ResidualBlock", "Denoiser", "ddpm_loss"))

CELLS.append(md(r"""
**4. The reverse sampler.** Start at $x_T \sim \mathcal N(0, I)$ and walk down. At each step the predicted noise gives
the mean of the previous, slightly cleaner point,
$\;x_{t-1} = \big(x_t - \tfrac{\beta_t}{\sqrt{1 - \bar\alpha_t}}\,\hat\varepsilon\big) / \sqrt{\alpha_t}\;$, and
fresh noise of the right size is added (except on the last step). Every one of the $T = 100$ steps is a call of the
network.
"""))

CELLS.append(src("learn.diffusion", "ddpm_sample"))

CELLS.append(md(r"""
The training loop is the toys' and, unchanged, the policies' (18.5): minibatches, AdamW, a learning rate that
decays to zero, gradient clipping.
"""))

CELLS.append(src("learn.diffusion", "generative_train"))

CELLS.append(code(r"""
p18_steps = scaled(2000)
print(f"Training a diffusion model on the ring: {p18_steps:,} steps on one CPU thread, about {0.01 * p18_steps:.0f} to "
      f"{0.0125 * p18_steps:.0f} s on the build machine, under load (a laptop may differ)...")
p18_t0 = time.perf_counter()
with p18_one_thread():
    p18_ddpm, p18_ddpm_log = generative_train("ddpm", p18_ring, None, steps=p18_steps, device="cpu", seed=0)
print(f"done in {time.perf_counter() - p18_t0:.0f} s; {p18_loss_line(p18_ddpm_log)}")
"""))

CELLS.append(md(r"""
To watch the reverse process, the next cell runs `ddpm_sample`'s loop with a recorder added, and checks that it
returns exactly what `ddpm_sample` returns from the same noise.
"""))

CELLS.append(code(r"""
@torch.no_grad()
def p18_ddpm_path(model, n, schedule, seed):
    '''Every state of ddpm_sample's walk, x_T first and x_0 last: (T + 1, n, 2).'''
    g = torch.Generator().manual_seed(seed)
    beta, alpha, abar = schedule["beta"], schedule["alpha"], schedule["alpha_bar"]
    T = len(beta) - 1
    x = torch.randn((n, 2), generator=g)
    path = [x]
    for t in range(T, 0, -1):
        eps = model(x, t / T)
        x = (x - beta[t] / torch.sqrt(1 - abar[t]) * eps) / torch.sqrt(alpha[t])
        if t > 1:
            x = x + torch.sqrt(beta[t] * (1 - abar[t - 1]) / (1 - abar[t])) * torch.randn((n, 2), generator=g)
        path.append(x)
    return torch.stack(path).numpy()

p18_walk = p18_ddpm_path(p18_ddpm, 2000, p18_schedule, seed=1)
print("the recorded walk ends where ddpm_sample does:",
      np.array_equal(p18_walk[-1], ddpm_sample(p18_ddpm, None, (2000, 2), p18_schedule,
                                               torch.Generator().manual_seed(1)).numpy()))

fig, axes = plt.subplots(1, 4, figsize=(13, 3.5))
for ax, step in zip(axes, [100, 60, 30, 0]):
    ax.scatter(*p18_walk[100 - step].T, s=2, color=PALETTE[6])     # row k of the walk is x at step 100 - k
    ax.set(xlim=(-3.2, 3.2), ylim=(-3.2, 3.2), aspect="equal", xticks=[], yticks=[])
    finish(ax, f"t = {step}: {p18_ring_stats(p18_walk[100 - step])[0]:.2f} near a mode")
plt.tight_layout(); plt.show()
print("DDPM, 100 steps: {:.3f} of 2,000 samples near a mode; the emptiest mode receives {:.3f}"
      .format(*p18_ring_stats(p18_walk[-1])))
"""))

CELLS.append(md(r"""
**What to notice.** The walk runs the forward pictures backwards: a Gaussian blob at $t = 100$, a ring taking shape
by $t = 30$, eight tight clumps at $t = 0$. Compare the last line with the data's own numbers in 18.1: almost every
sample is near a mode, and every mode receives close to its fair eighth (0.125). Nothing told the model there are
eight clumps, and no sample sits at the centre, where the regressor put all of its outputs.
"""))

CELLS += quiz_cells("18.1",
    "A denoiser is trained on data with two clumps, at x = -1.5 and x = +1.5. At step t a noisy point lies at "
    "x_t = 0.2, where noisy points from both clumps land. What does the squared-error loss teach the network to "
    "predict for this x_t?",
    ["The average of the noises that could have produced x_t, each weighted by how likely it is: a single value",
     "One of the candidate noises, chosen at random each time, so that both clumps keep their share of samples",
     "Nothing stable: with two right answers the loss has no minimum, and the prediction swings between them",
     "Only the noise that points to the nearer clump, because the squared error punishes the farther one most"], "A",
    "Squared error is minimised by the conditional mean, E[noise | x_t, t]: a single smooth function of x_t, so the "
    "regression problem has a unique answer although the data have two modes. A deterministic network cannot "
    "choose at random (that is what the noise fed into the sampler does), and the loss does have a minimum, the "
    "mean. The mean is not the nearer clump's noise either: it weighs both clumps by how likely each is to have "
    "produced x_t. Late in the reverse walk (small t) one clump dominates that weighting and the step heads for it; "
    "early on the average is vague, but each step is small. Asking for the whole jump at once is what fails, as "
    "the regressor of 18.1 showed.")

CELLS += exercise_cells("18.1",
    r"""
### Exercise 18.1 · Noise from one step to a later one

The forward process above jumps from clean data ($t = 0$) to step $t$. A sampler sometimes needs the jump from an
already noisy step $s$ to a later step $t > s$: some samplers re-noise their current guess part of the way, and
this is how you would do it. Implement `add_noise_from(x_s, s, t, schedule, noise)`: given points `x_s` (a tensor
$(n, d)$) at integer step `s`, return them at integer step `t`, using `noise` (same shape, standard normal) as the
only randomness.

Start from one step, $x_k = \sqrt{\alpha_k}\,x_{k-1} + \sqrt{1 - \alpha_k}\,\varepsilon_k$, chain it from $s + 1$ to
$t$, and remember two things: the shrink factors multiply, and independent Gaussian noises add *in variance*. Take
$\alpha$ and $\bar\alpha$ from `schedule` (`cosine_schedule(T)`; its arrays are indexed by step). The case $s = 0$
must give the one-jump formula of 18.2.
""",
    r"""
def add_noise_from(x_s, s, t, schedule, noise):
    # YOUR CODE HERE: x at step t, from x_s at step s (s <= t)
    raise NotImplementedError
""",
    r"""
def _tests(fn):
    sch = cosine_schedule(100)
    abar = sch["alpha_bar"]
    g = torch.Generator().manual_seed(0)
    x_s, noise = 1.5 * torch.randn(6, 2, generator=g) + 0.3, torch.randn(6, 2, generator=g)
    got = fn(x_s, 30, 70, sch, noise)
    assert got is not None, "return the points at step t"
    got = torch.as_tensor(got, dtype=torch.float32)
    assert got.shape == x_s.shape, f"return one point per input point, shape {tuple(x_s.shape)}; got {tuple(got.shape)}"
    assert torch.isfinite(got).all(), "the result has nan or inf: is s <= t used the right way round (abar[t] < abar[s])?"
    # case 1: from clean data, the one-jump formula of 18.2
    want0 = torch.sqrt(abar[70]) * x_s + torch.sqrt(1 - abar[70]) * noise
    got0 = torch.as_tensor(fn(x_s, 0, 70, sch, noise), dtype=torch.float32)
    assert torch.allclose(got0, want0, atol=1e-5), "s = 0: expected the one-jump formula sqrt(abar_t) x_0 + sqrt(1 - abar_t) noise"
    # case 2: from step 30 to step 70; each guard recognises one particular mistake
    r = abar[70] / abar[30]                              # the product of alpha from step 31 to step 70
    assert not torch.allclose(got, want0, atol=1e-5), (
        "this treats x_s as clean data: from step s only the steps s + 1 .. t remain, so the shrink factor is the "
        "product of alpha over those steps, abar_t / abar_s")
    assert not torch.allclose(got, torch.sqrt(r) * x_s + (torch.sqrt(1 - abar[70]) - torch.sqrt(1 - abar[30])) * noise,
                              atol=1e-5), "the standard deviations were subtracted: independent noises add in variance"
    assert not torch.allclose(got, torch.sqrt(r) * x_s + torch.sqrt(abar[30] - abar[70]) * noise, atol=1e-5), (
        "the noise variance used is abar_s - abar_t, the noise added between the two steps measured against the clean "
        "data; measured against x_s, which has already been shrunk, it is (abar_s - abar_t) / abar_s")
    want = torch.sqrt(r) * x_s + torch.sqrt(1 - r) * noise
    assert torch.allclose(got, want, atol=1e-5), f"from step 30 to 70: expected {want[0].numpy().round(4)} for the first point, got {got[0].numpy().round(4)}"
    # case 3: s = t changes nothing
    assert torch.allclose(torch.as_tensor(fn(x_s, 40, 40, sch, noise), dtype=torch.float32), x_s, atol=1e-6), \
        "from step 40 to step 40 the points must not change"
""",
    r"""
def add_noise_from(x_s, s, t, schedule, noise):
    abar = schedule["alpha_bar"]
    r = abar[t] / abar[s]          # alpha_{s+1} ... alpha_t: the shrink factors multiply
    # each step adds noise of variance (1 - alpha_k), shrunk by the later steps; the variances add up to 1 - r
    return torch.sqrt(r) * x_s + torch.sqrt(1 - r) * noise
""", "add_noise_from")

# ------------------------------------------------------------------------------------------------------ 18.3
CELLS.append(md(r"""
## 18.3 Fewer steps: DDIM

A hundred network calls per sample is a lot when a robot waits for its next move. **DDIM** (Song, Meng and Ermon,
2020) samples from the same trained network in fewer, larger, deterministic jumps. At step $t$ it turns the
predicted noise into a predicted clean point,

$$\hat x_0 = \big(x_t - \sqrt{1 - \bar\alpha_t}\;\hat\varepsilon\big) / \sqrt{\bar\alpha_t},$$

and re-noises that guess to an earlier step $s$ with the *same* predicted noise:
$x_s = \sqrt{\bar\alpha_s}\,\hat x_0 + \sqrt{1 - \bar\alpha_s}\,\hat\varepsilon$. The only randomness is the
starting noise, and $s$ can be many steps before $t$. So DDIM is a **deterministic integrator**: the DDIM paper shows
that, after a change of variables, each jump is an Euler step of an ordinary differential equation defined by the
same trained network, which carries noise to data with no fresh noise on the way. Keep this in mind for 18.4,
where flow matching also samples by Euler steps of an ODE.
"""))

CELLS.append(src("learn.diffusion", "ddim_sample"))

CELLS.append(code(r"""
def p18_ddim(steps, n=2000, seed=1):
    '''n DDIM samples of the ring model in `steps` jumps, as a NumPy array.'''
    return ddim_sample(p18_ddpm, None, (n, 2), p18_schedule, steps, torch.Generator().manual_seed(seed)).numpy()

fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.6))
for ax, jumps in zip(axes, [1, 5, 20]):
    ax.scatter(*p18_ddim(jumps).T, s=2, color=PALETTE[6])
    ax.set(xlim=(-3.2, 3.2), ylim=(-3.2, 3.2), aspect="equal", xticks=[], yticks=[])
    finish(ax, f"DDIM, {jumps} jump{'s' if jumps > 1 else ''}")
plt.tight_layout(); plt.show()

print("jumps   near a mode   emptiest mode")
with p18_one_thread():
    for jumps in [1, 2, 5, 10, 20, 50, 100]:
        p18_stats = p18_ring_stats(p18_ddim(jumps))
        print(f"{jumps:5d}   {p18_stats[0]:11.3f}   {p18_stats[1]:13.3f}")

# the first jump divides by sqrt(abar_T): how much it magnifies an error in the predicted noise
for cap, abar in [("0.5  ", p18_abar), ("0.999", p18_abar_uncapped)]:
    print(f"beta capped at {cap}: an error in the predicted noise reaches x0_hat multiplied by "
          f"{torch.sqrt((1 - abar[-1]) / abar[-1]).item():,.0f}")
"""))

CELLS.append(measured(code(r"""
print("jumps   ms for 2,000 samples (one thread)")
with p18_one_thread():
    for jumps in [1, 2, 5, 10, 20, 50, 100]:
        p18_t0 = time.perf_counter()
        p18_ddim(jumps)
        print(f"{jumps:5d}   {1000 * (time.perf_counter() - p18_t0):8.0f}")
""")))

CELLS.append(md(r"""
**What to notice**

* **One jump lands in a blob round the centre**, the regressor's answer of 18.1 again: from pure noise the best
  guess of the clean point is the average of all the data, and the guess's errors, magnified as the first cell's
  last lines show, smear it into a blob. Two jumps are still unusable. With 5 jumps the samples reach the ring, but
  many lie on bridges between neighbouring clumps. With 20, 0.95 of them are near a mode, against 0.99 for DDPM's
  100 noisy steps in 18.2, with a fifth of the network calls of 100 jumps (the second cell times them on this
  machine).
* **The first cell's last lines are why the schedule is capped.** DDIM's first jump divides by
  $\sqrt{\bar\alpha_T}$, so a small error in the predicted noise is magnified by the printed factor. With the usual
  cap of 0.999 the factor is about two thousand; the cap of 0.5 cuts it to the first printed value and still keeps
  $\bar\alpha_T$ small enough that $x_T$ is noise. Another common remedy is to clip $\hat x_0$ to the range the data can take, which bounds how far a
  magnified error can throw the guess.
* So DDIM's quality with few steps depends on this conversion and on how well the network predicts noise at the
  noisiest steps. When it does poorly in this notebook (on pick-and-place, in 18.6), read that as a fact about
  this small recipe, not about diffusion in general.
"""))

# ------------------------------------------------------------------------------------------------------ 18.4
CELLS.append(md(r"""
## 18.4 Flow matching: straight lines and a velocity field

**Flow matching** (Lipman et al., 2022; rectified flow, Liu, Gong and Liu, 2022, is the same idea reached another
way) drops the noise schedule. Pair a noise sample $x_0$ with a data sample $x_1$ and join them by the **straight
line** $x_t = (1 - t)\,x_0 + t\,x_1$, $t \in [0, 1]$. Along it the velocity is constant, $x_1 - x_0$. Train a
network $v_\theta(x_t, t)$ to predict that velocity, by squared error at random $t$; then sample by integrating
$\dot x = v_\theta(x, t)$ from noise at $t = 0$ to $t = 1$ with a few **Euler steps**,
$x \leftarrow x + \Delta t\; v_\theta(x, t)$.

For one pair, compare the training paths. Diffusion's $x_t = \sqrt{\bar\alpha_t}\,x_0 + \sqrt{1 - \bar\alpha_t}\,
\varepsilon$ has coefficients with $(\sqrt{\bar\alpha_t})^2 + (\sqrt{1-\bar\alpha_t})^2 = 1$: it travels on an arc
from the noise to the data point. Flow matching takes the chord.
"""))

CELLS.append(src("learn.diffusion", "flow_loss", "flow_sample"))

CELLS.append(code(r"""
p18_pair = np.array([1.4, -1.1]), p18_modes[1]                        # (a noise sample, a data point)
p18_arc = np.array([np.sqrt(a) * p18_pair[1] + np.sqrt(1 - a) * p18_pair[0]
                    for a in p18_abar.numpy()])                         # diffusion: t = 0 (data) .. 100 (noise)
p18_chord = np.array([(1 - s) * p18_pair[0] + s * p18_pair[1]
                      for s in np.linspace(0, 1, 101)])                 # flow: t = 0 (noise) .. 1 (data)
fig, ax = plt.subplots(figsize=(4.8, 4.4))
ax.scatter(*p18_ring[:1500].T, s=2, color=GRID)
ax.plot(*p18_arc.T, color=PALETTE[0], label="diffusion: an arc")
ax.plot(*p18_chord.T, color=PALETTE[1], label="flow matching: the chord")
ax.plot(*p18_pair[0], "o", color=INK2); ax.text(p18_pair[0][0], p18_pair[0][1] - 0.4, "noise", ha="center", color=INK2)
ax.plot(*p18_pair[1], "o", color=INK2); ax.text(p18_pair[1][0], p18_pair[1][1] + 0.3, "data point", ha="center", color=INK2)
ax.set(xlim=(-3, 3), ylim=(-3, 3), aspect="equal")
finish(ax, "One training pair, two paths", legend=False)
ax.legend(loc="lower left")
plt.show()
print("length of the arc:  ", np.linalg.norm(np.diff(p18_arc, axis=0), axis=1).sum().round(2))
print("length of the chord:", np.linalg.norm(p18_pair[1] - p18_pair[0]).round(2))
"""))

CELLS.append(code(r"""
p18_steps = scaled(2000)
print(f"Training a flow-matching model on the ring: {p18_steps:,} steps on one CPU thread, about "
      f"{0.01 * p18_steps:.0f} to {0.0125 * p18_steps:.0f} s on the build machine, under load (a laptop may differ)...")
p18_t0 = time.perf_counter()
with p18_one_thread():
    p18_flow, p18_flow_log = generative_train("flow", p18_ring, None, steps=p18_steps, device="cpu", seed=0)
print(f"done in {time.perf_counter() - p18_t0:.0f} s; {p18_loss_line(p18_flow_log)}")
"""))

CELLS.append(md(r"""
The learned **velocity field** can be drawn as arrows. One value is known in advance. At $t = 0$ the point $x_t$ is
the noise itself, which says nothing about the data point it is paired with, so the best prediction of
$x_1 - x_0$ is $\mathbb E[x_1] - x_0$: every arrow at $t = 0$ points at the mean of the data, here the centre. The
cell checks how close the learned arrows come to that.
"""))

CELLS.append(code(r"""
p18_grid = np.stack(np.meshgrid(np.linspace(-3, 3, 15), np.linspace(-3, 3, 15)), axis=-1).reshape(-1, 2)

@torch.no_grad()
def p18_velocity(points, t):
    '''The learned velocity field of the ring's flow model at the points (n, 2) and time t, as NumPy.'''
    return p18_flow(torch.as_tensor(points, dtype=torch.float32), t).numpy()

fig, axes = plt.subplots(1, 3, figsize=(12, 4))
for ax, when in zip(axes, [0.0, 0.5, 0.9]):
    ax.scatter(*p18_ring[:1500].T, s=2, color=GRID)
    ax.quiver(*p18_grid.T, *p18_velocity(p18_grid, when).T, color=PALETTE[6], angles="xy", scale_units="xy",
              scale=4, width=0.004)
    ax.set(xlim=(-3.3, 3.3), ylim=(-3.3, 3.3), aspect="equal", xticks=[], yticks=[])
    finish(ax, f"velocity at t = {when}  (arrows at 1/4 scale)")
plt.tight_layout(); plt.show()

p18_v0 = p18_velocity(p18_grid, 0.0)
print(f"at t = 0: |v - (data mean - x)| averages {np.linalg.norm(p18_v0 - (p18_ring.mean(0) - p18_grid), axis=1).mean():.3f}, "
      f"against |v| averaging {np.linalg.norm(p18_v0, axis=1).mean():.3f}")
"""))

CELLS.append(md(r"""
At $t = 0$ the arrows do converge on the centre, as predicted, to within about a fifth of their length (the
printed averages). So the field is not a bundle of the straight lines it was trained on. At each point it is their
*average*, over all the pairs whose line passes through that point at that time. Early on that average points
inwards; at $t = 0.9$, close to the data, it points hard at the nearest clump. Sample paths follow the field, so they bend. The next cell draws
150 paths of each sampler from the same starting noise: DDPM's walk, DDIM's jumps (50 of them, to see the curve),
and flow's Euler steps (50).
"""))

CELLS.append(code(r"""
@torch.no_grad()
def p18_ddim_path(model, n, schedule, steps, seed):
    '''Every state of ddim_sample's jumps, x_T first: (steps + 1, n, 2).'''
    abar = schedule["alpha_bar"]
    T = len(abar) - 1
    times = np.linspace(T, 0, steps + 1).round().astype(int)
    x = torch.randn((n, 2), generator=torch.Generator().manual_seed(seed))
    path = [x]
    for t, s in zip(times[:-1], times[1:]):
        eps = model(x, t / T)
        x0 = (x - torch.sqrt(1 - abar[t]) * eps) / torch.sqrt(abar[t])
        x = torch.sqrt(abar[s]) * x0 + torch.sqrt(1 - abar[s]) * eps
        path.append(x)
    return torch.stack(path).numpy()

p18_paths = {"DDPM, 100 noisy steps": p18_ddpm_path(p18_ddpm, 150, p18_schedule, seed=1),
             "DDIM, 50 jumps": p18_ddim_path(p18_ddpm, 150, p18_schedule, 50, seed=1),
             "flow, 50 Euler steps": flow_sample(p18_flow, None, (150, 2), 50, torch.Generator().manual_seed(1),
                                                return_path=True)[1].numpy()}
fig, axes = plt.subplots(1, 3, figsize=(13, 4.3))
for ax, (title, walk) in zip(axes, p18_paths.items()):
    ax.scatter(*p18_ring[:1500].T, s=2, color=GRID)                    # the data: the eight clumps
    ax.plot(walk[:, :, 0], walk[:, :, 1], color=PALETTE[6], lw=0.6, alpha=0.5)
    ax.scatter(*walk[0].T, s=6, color=INK2, zorder=3, label="start (noise)")      # the same in all three
    ax.scatter(*walk[-1].T, s=10, color=PALETTE[7], zorder=4, label="end (sample)")
    ax.set(xlim=(-3.3, 3.3), ylim=(-3.3, 3.3), aspect="equal", xticks=[], yticks=[])
    finish(ax, title, legend=False)
axes[0].legend(loc="lower left", fontsize=8)
plt.tight_layout(); plt.show()

def p18_path_shape(walk):
    '''(median of path length / straight distance, mean distance from the centre at 0, 1/4, 1/2, 3/4, 1 of the way).'''
    length = np.linalg.norm(np.diff(walk, axis=0), axis=2).sum(axis=0)
    marks = (np.linspace(0, 1, 5) * (len(walk) - 1)).round().astype(int)
    return (np.median(length / np.linalg.norm(walk[-1] - walk[0], axis=1)),
            np.linalg.norm(walk, axis=2).mean(axis=1)[marks])

for title, walk in p18_paths.items():
    p18_detour, p18_radius = p18_path_shape(walk)
    print(f"{title:22s} length / straight distance (median) {p18_detour:5.2f};  "
          f"mean distance from the centre along the way: {p18_radius.round(2)}")
"""))

CELLS.append(md(r"""
**What to notice**

* DDPM's paths are random walks: fresh noise at every step makes them more than ten times as long as the straight
  distance. DDIM's and flow's are smooth curves, because both are deterministic.
* **Flow matching was trained on straight lines and does not follow straight lines.** Its paths first move *in*
  (the mean distance from the centre falls before it rises: at $t = 0$ every arrow points at the data mean) and
  then bend out to a clump; their median length is well above the straight distance, and here above DDIM's.
  Where the path bends is where it commits to one clump. (Re-training on the pairs a trained flow produces, the
  "reflow" of rectified flow, straightens the paths, at the price of a second training run.)
* What the straight lines do buy is a simple regression target, constant along each line, with no noise schedule
  to design (no cap, no $\sqrt{\bar\alpha_T}$ to divide by). Sampling by integrating an ODE is not what sets flow
  apart: DDIM (18.3) is also a deterministic integrator of an ODE defined by its trained network. Whether flow's
  target makes few-step sampling better is a question for measurement:
"""))

CELLS.append(code(r"""
print("steps   DDIM: near   emptiest   flow: near   emptiest")
for steps in [1, 2, 5, 10, 20, 50]:
    print("{:5d}   {:10.3f}   {:8.3f}   {:10.3f}   {:8.3f}".format(
        steps, *p18_ring_stats(p18_ddim(steps)),
        *p18_ring_stats(flow_sample(p18_flow, None, (2000, 2), steps, torch.Generator().manual_seed(1)).numpy())))
"""))

CELLS.append(md(r"""
**What to notice.** On this toy the two are close at every number of steps: neither is usable with one or two,
both reach the ring with five and are near their best by twenty. With one Euler step flow returns
$x_0 + v(x_0, 0) = \mathbb E[x_1]$, the data mean, whatever the noise: **one step of flow matching is
regression.** The ring does not tell the two methods apart; 18.6 gives one measured comparison on a policy, at one
recipe.
"""))

CELLS += quiz_cells("18.2",
    "A flow-matching model is trained on data whose mean is m = (3, -1), from standard normal noise, with t = 0 the "
    "noise and t = 1 the data, as in this notebook. Assume it has learned the exact velocity field. It is sampled "
    "with Euler steps of size 0.5, starting from the noise sample x = (1, 1) at t = 0. Where is the point after the "
    "first step?",
    ["(2, 0)", "(3, -1)", "(0, 2)", "(2.5, 0.5)"], "A",
    "At t = 0 the point on the line is the noise sample itself, x0 = x, and the noise is independent of the data "
    "point x1 it is paired with. The best prediction of the target x1 - x0 is therefore E[x1] - x = m - x = (2, -2), "
    "and a step of size 0.5 moves the point by (1, -1), to (2, 0). (3, -1) is where a step of size 1 would land: "
    "the data mean, whatever the noise, which is why one Euler step is regression. (0, 2) uses x - m, the reverse "
    "direction (data to noise). (2.5, 0.5) takes m alone as the velocity and forgets the - x0 part of the target. "
    "The second step starts at t = 0.5, where the exact field is no longer m - x: it depends on the shape of the "
    "data, not only on its mean.")

CELLS += exercise_cells("18.2",
    r"""
### Exercise 18.2 · Euler steps on any time grid

`flow_sample` takes equal steps forwards from $t = 0$ to $t = 1$. Write the general integrator:
`my_euler(velocity_fn, x, times)` follows $\dot x = v(x, t)$ through the times in the list `times` (any length
from 2 on, unevenly spaced, **increasing or decreasing**) and returns $x$ at `times[-1]`. `velocity_fn(x, t)` takes a
tensor $x$ of shape $(n, d)$ and a float $t$. Use the explicit Euler rule: each step uses the velocity at the
**start** of the step, and its own step size.

Why decreasing times? A flow is a deterministic map from noise to data, so it can be run backwards, from a data
point to the noise that produces it (an "inversion"), which is how flows edit or score existing samples. Do not
modify the input tensor in place.
""",
    r"""
def my_euler(velocity_fn, x, times):
    # YOUR CODE HERE
    raise NotImplementedError
""",
    r"""
def _tests(fn):
    A = torch.tensor([[0.3, -1.1], [0.7, 0.2]])
    b = torch.tensor([0.4, -0.25])
    velocity = lambda x, t: (1 + 2 * t) * x @ A.T + b      # depends on x and t, so each mistake shows
    def reference(x, times, uniform=False, forward_only=False):
        for k in range(len(times) - 1):
            dt = (times[-1] - times[0]) / (len(times) - 1) if uniform else times[k + 1] - times[k]
            dt = abs(dt) if forward_only else dt
            x = x + dt * velocity(x, times[k])
        return x
    x = torch.tensor([[1.0, -0.5], [0.3, 2.0], [-1.2, 0.4]])
    before = x.clone()
    got1 = fn(velocity, x, [0.0, 1.0])
    assert got1 is not None, "return x at the last time"
    got1 = torch.as_tensor(got1, dtype=torch.float32)
    assert got1.shape == x.shape, f"return one point per input point, shape {tuple(x.shape)}; got {tuple(got1.shape)}"
    assert torch.equal(x, before), "the input tensor was modified in place; build new tensors (x = x + ...)"
    assert torch.allclose(got1, x + velocity(x, 0.0), atol=1e-5), (
        "one step from t = 0 to 1 must be x + v(x, 0): the velocity at the start of the step, times the step size")
    uneven = [0.0, 0.1, 0.35, 0.7, 1.0]
    got = torch.as_tensor(fn(velocity, x, uneven), dtype=torch.float32)
    assert not torch.allclose(got, reference(x, uneven, uniform=True), atol=1e-5), (
        "every step has the same size: on an uneven grid each step is t_k+1 - t_k")
    want = reference(x, uneven)
    assert torch.allclose(got, want, atol=1e-5), f"uneven grid {uneven}: expected {want[0].numpy().round(4)}, got {got[0].numpy().round(4)}"
    backwards = [1.0, 0.6, 0.25, 0.0]
    got = torch.as_tensor(fn(velocity, x, backwards), dtype=torch.float32)
    assert not torch.allclose(got, reference(x, backwards, forward_only=True), atol=1e-5), (
        "going backwards in time the steps are negative: dt = t_k+1 - t_k, without abs()")
    want = reference(x, backwards)
    assert torch.allclose(got, want, atol=1e-5), f"backwards {backwards}: expected {want[0].numpy().round(4)}, got {got[0].numpy().round(4)}"
""",
    r"""
def my_euler(velocity_fn, x, times):
    for t_now, t_next in zip(times[:-1], times[1:]):
        x = x + (t_next - t_now) * velocity_fn(x, t_now)    # the velocity at the start of the step, a signed step size
    return x
""", "my_euler")

# ------------------------------------------------------------------------------------------------------ 18.5
CELLS.append(md(r"""
## 18.5 Condition on the state: chunk policies

A policy is the same machinery with two changes. The sample is no longer a point in the plane but a **chunk of
$H = 16$ future actions**, standardised with the demonstrations' statistics and flattened to $16 \times 2 = 32$
numbers on the reaching task. And the network also reads the **observation**, as the condition of `Denoiser`: the
state the simulator hands the policy (16.1), on the reaching task the point's position and the goal (four numbers),
on pick-and-place (18.6) the 21 numbers of 16.2. The network learns a distribution over plans *given that state*.
Where the demonstrations agree (on the stem, or after the fork), that distribution is narrow; where they fork, it
has two modes, and a sample is one whole plan from one of them.
"""))

CELLS.append(src("learn.diffusion", "policy_train", "make_chunk_policy"))

CELLS.append(md(r"""
The flow policy below uses the recipe measured when the library was built (128 wide, 2,000 steps); it is short
enough to train here (the cell prints how long to expect). The diffusion policy needs a wider network and more
steps (256 wide, 3,000 steps), so it loads the shipped checkpoint `reach_diffusion.pt`, built by the same function, unless you set
`TRAIN = True`; then it is retrained here with the settings stored in that file.
"""))

CELLS.append(code(r"""
from r101.learn.bc import Normalizer                  # Parts 16 and 17: policy_train above uses Normalizer and
from r101.learn.act import make_chunks, ChunkExecutor  # make_chunks; ChunkExecutor runs plans below
from r101.learn.hub import load_demos, require
from r101.learn.diffusion import load_generative
p18_reach_demos, _, _ = load_demos("reach_demos.npz")         # 200 demonstrations, half left, half right (17.1)
p18_demo_args = (p18_reach_demos["obs"], p18_reach_demos["action"], p18_reach_demos["episode"], 16)

p18_steps = scaled(2000)
print(f"Training the flow policy: {p18_steps:,} steps, 128 wide, on one CPU thread; about {0.01 * p18_steps:.0f} to "
      f"{0.0125 * p18_steps:.0f} s on the build machine, under load (a laptop may differ)...")
p18_t0 = time.perf_counter()
with p18_one_thread():
    p18_reach_flow = policy_train("flow", *p18_demo_args, p18_steps, hidden=128, device="cpu", seed=0)[:3]
print(f"done in {time.perf_counter() - p18_t0:.0f} s")

p18_loaded = load_generative(require("reach_diffusion.pt"))           # (model, config, metrics)
if TRAIN:
    p18_steps = scaled(p18_loaded[1]["steps"], 20)
    print(f"Training the diffusion policy: {p18_steps:,} steps, {p18_loaded[1]['hidden']} wide, seed "
          f"{p18_loaded[1]['seed']} (the shipped file's {p18_loaded[1]['steps']:,} steps took "
          f"{p18_loaded[2]['train_wall_seconds']:.0f} s on {p18_loaded[2]['threads']} threads of the machine that "
          f"built it, under load)...")
    p18_t0 = time.perf_counter()
    with p18_threads(p18_loaded[2]["threads"]):                       # as many threads as the registry used
        p18_reach_ddpm = policy_train("ddpm", *p18_demo_args, p18_steps, hidden=p18_loaded[1]["hidden"],
                                      device="cpu", seed=p18_loaded[1]["seed"])[:3]
    print(f"done in {time.perf_counter() - p18_t0:.0f} s")
else:
    p18_reach_ddpm = (p18_loaded[0], p18_loaded[1]["normalizers"], p18_loaded[1])   # the config serves as the extras
    print(f"loaded reach_diffusion.pt: {p18_loaded[1]['steps']:,} steps, {p18_loaded[1]['hidden']} wide; stored "
          f"success {p18_loaded[2]['success']:.2f} over 100 episodes (DDPM-100, plans run to their end)")
"""))

CELLS.append(md(r"""
First the decision itself, without closed-loop feedback. From the start of the task, sample 200 plans at once
(`chunk_fn` accepts a batch of observations), run each from the start for its 16 steps, and see where it goes and
whether it hits the obstacle. For comparison, the chunk regressor of Part 17 (`reach_chunk.pt`, a deterministic
MLP trained by L1 regression on the same demonstrations) makes its one plan.
"""))

CELLS.append(code(r"""
from r101.envs.reach2d import START as P18_START, GOAL as P18_GOAL, Reach2D, draw as p18_draw_task
from r101.learn.act import load_act, act_chunk_fn, act_train
p18_start_obs = np.concatenate([P18_START, P18_GOAL])

def p18_sample_plans(kind, policy, steps, n=200, seed=0):
    '''n plans (n, 16, 2) from the start observation, sampled in one batch.'''
    model, norms, extras = policy
    chunk_fn = make_chunk_policy(kind, model, norms, extras, steps, "cpu", seed=seed)
    return chunk_fn(np.repeat(p18_start_obs[None], n, axis=0))

def p18_collides(plan):
    '''Does this plan, run from the start (16 actions, open loop), hit the obstacle or leave the square?'''
    env = Reach2D()
    env.reset(start=P18_START)
    return any(env.step(a)[3]["collided"] for a in plan)

p18_regressor = load_act(require("reach_chunk.pt"), "cpu")              # (ChunkMLP, normalisers, config, metrics)
if TRAIN:                                                              # retrain the regressor alone, as stored
    p18_chunk_config, p18_epochs = p18_regressor[2], scaled(p18_regressor[2]["epochs"], 2)
    print(f"Training Part 17's chunk regressor: {p18_epochs} epochs, seed {p18_chunk_config['seed']} (the shipped "
          f"file's network trained in {p18_regressor[3]['train_wall_seconds']:.0f} s on {p18_regressor[3]['threads']} "
          f"threads of the machine that built it, under load)...")
    p18_t0 = time.perf_counter()
    with p18_threads(p18_regressor[3]["threads"]):
        p18_regressor = act_train(*p18_demo_args, p18_epochs, use_latent=False, recon=p18_chunk_config["recon"],
                                  hidden=tuple(p18_chunk_config["hidden"]), device="cpu", seed=p18_chunk_config["seed"])
    print(f"done in {time.perf_counter() - p18_t0:.0f} s")
p18_regressor = p18_regressor[:2]                                        # (ChunkMLP, its normalisers)
p18_plans = {"Part 17's chunk regressor":
             act_chunk_fn(*p18_regressor, "cpu", sample_z=False)(p18_start_obs)[None]}   # its one plan
with p18_one_thread():
    for kind, steps, net in [("flow", 1, p18_reach_flow), ("flow", 2, p18_reach_flow), ("flow", 5, p18_reach_flow),
                             ("flow", 10, p18_reach_flow), ("ddim", 10, p18_reach_ddpm), ("ddim", 20, p18_reach_ddpm),
                             ("ddpm", None, p18_reach_ddpm)]:
        p18_plans[f"{kind}-{steps or 100}"] = p18_sample_plans(kind, net, steps)

def p18_plan_sides(plans):
    '''(share ending left of the obstacle's centre line, share ending right, share colliding), plans run from the start.'''
    end_x = P18_START[0] + 0.05 * plans[:, :, 0].sum(axis=1)       # each action is a velocity held for 0.05 s
    return np.mean(end_x < 0.5), np.mean(end_x > 0.5), np.mean([p18_collides(plan) for plan in plans])

print("plans from the start             left    right   collide")
for title, plans in p18_plans.items():
    print("{:30s} {:5.3f}   {:5.3f}   {:7.3f}".format(title, *p18_plan_sides(plans)))
"""))

CELLS.append(code(r"""
P18_LEFT, P18_RIGHT, P18_BETWEEN = PALETTE[0], PALETTE[1], INK   # Part 17's colours: left, right, a collision
fig, axes = plt.subplots(1, 4, figsize=(14, 3.9))
for ax, name in zip(axes, ["Part 17's chunk regressor", "flow-1", "flow-10", "ddpm-100"]):
    p18_draw_task(ax)
    for plan in p18_plans[name][:60]:                                  # 60 of the 200 plans, for legibility
        path = np.vstack([P18_START, P18_START + 0.05 * np.cumsum(plan, axis=0)])   # where the plan takes the point
        colour = P18_BETWEEN if p18_collides(plan) else P18_LEFT if path[-1, 0] < 0.5 else P18_RIGHT
        ax.plot(*path.T, color=colour, lw=1.2, alpha=0.6)
    finish(ax, name.replace("Part 17's chunk regressor", "regressor (Part 17)"))
for colour, label in ((P18_LEFT, "clear, ends left"), (P18_RIGHT, "clear, ends right"), (P18_BETWEEN, "collides")):
    ax.plot([], [], color=colour, label=label)
ax.legend(loc="lower right", fontsize=8)
plt.tight_layout(); plt.show()
"""))

CELLS.append(md(r"""
**What to notice**

* The regressor's single plan goes up the middle into the obstacle, and so do most plans of **flow with one Euler
  step** (black in the figure; the share is in the `collide` column). One step returns the mean plan, as 18.4
  predicted; the learned field is not exact, so a minority of one-step plans still drift to a side.
* With two steps fewer plans collide; with five or more, plans go left (blue) or right (orange) in roughly equal
  shares and almost none collides. DDPM's 100 steps do the same. Each plan commits to a side *before* the fork is
  reached: the noise it started from decided which.
* DDIM with 10 jumps still produces some colliding plans, with 20 fewer. (The diffusion network is twice as wide as
  the flow network here, 256 against 128, so these rows do not compare the two methods at equal size; 18.6 does.)

Denoising a plan is easiest to see as a clip: twelve plans, each drawn where it would take the point, through the
20 Euler steps of the flow policy, from noise (a scribble) to a plan. Each is coloured as above by where its
finished plan goes.
"""))

CELLS.append(code(r"""
def p18_denoising_clip(policy, n=12, steps=20, seed=3):
    '''Frames of n plans from the start observation, drawn as the paths they would take, at every Euler step, each
    coloured by where its finished plan goes (left, right, or into the obstacle).'''
    model, norms, _ = policy
    cond = torch.as_tensor(norms["obs"](np.repeat(p18_start_obs[None], n, axis=0)))
    path = flow_sample(model, cond, (n, 32), steps, torch.Generator().manual_seed(seed), return_path=True)[1]
    plans = norms["act"].inverse(path.numpy().reshape(steps + 1, n, 16, 2)).clip(-1, 1)   # (Euler step, plan, 16, xy)
    colours = [P18_BETWEEN if p18_collides(done) else P18_LEFT if P18_START[0] + 0.05 * done[:, 0].sum() < 0.5
               else P18_RIGHT for done in plans[-1]]
    fig, ax = plt.subplots(figsize=(4.2, 4.2))
    frames = []
    for k in list(range(steps + 1)) + [steps] * 12:     # hold the last frame
        ax.clear(); p18_draw_task(ax)
        for plan, colour in zip(plans[k], colours):
            ax.plot(*np.vstack([P18_START, P18_START + 0.05 * np.cumsum(plan, axis=0)]).T, color=colour, lw=1.5)
        ax.set_title(f"Euler step {k} of {steps}  (t = {k / steps:.2f})", loc="left")
        frames.append(fig_to_frame(fig))
    plt.close(fig)
    return frames

show_video(p18_denoising_clip(p18_reach_flow), fps=8, width=420)
"""))

CELLS.append(md(r"""
At $t = 0$ the "plans" are standardised noise turned into actions: they jump about near the start. Around the middle
of the integration each one swings to a side, and by the end every plan is a smooth path round the obstacle.

Now in closed loop. The policy runs under Part 17's `ChunkExecutor`: plan, execute the first 8 actions, plan again
from where the point is. The flow policy runs here, 100 episodes. The diffusion policy's DDPM-100 sampler calls
its (wider) network a hundred times per plan, which makes 100 episodes too slow for a notebook cell, so its numbers
come from the checkpoint, measured by the training registry on the same 100 episodes, with the time each sampler
took per plan. Times compare only within one network width, which the last lines print beside them. (With
`TRAIN = True` these stored lines are still the shipped file's, not the retrained network's.)
"""))

CELLS.append(code(r"""
from r101.learn.bc import evaluate_reach

def p18_closed_loop(policy, execute, episodes):
    '''The flow policy (10 Euler steps) under ChunkExecutor on the reaching task: evaluate_reach's results.'''
    chunk_fn = make_chunk_policy("flow", *policy, 10, "cpu", seed=0)
    return evaluate_reach(ChunkExecutor(chunk_fn, 16, mode="receding", execute=execute), episodes, seed=12345)

p18_episodes = scaled(100, 5)
with p18_one_thread():
    for execute in [16, 8]:
        p18_t0 = time.perf_counter()
        p18_result = p18_closed_loop(p18_reach_flow, execute, p18_episodes)
        print(f"flow-10 (trained above), executing {execute:2d} of 16, {p18_episodes} episodes: success "
              f"{p18_result['success']:.2f}, collisions {p18_result['collision']:.2f}, left "
              f"{np.mean(p18_result['sides'] == -1):.2f}, right {np.mean(p18_result['sides'] == 1):.2f}  "
              f"({time.perf_counter() - p18_t0:.1f} s)")

if TRAIN:
    print("\nThe stored lines below are the shipped files' measurements, not those of the diffusion policy retrained above:")
for sampler, stored in load_generative(require("reach_diffusion.pt"))[2]["samplers"].items():
    print(f"diffusion (stored) {sampler:8s} executing 16 of 16: success {stored['success']:.2f}, left {stored['left']:.2f}, "
          f"right {stored['right']:.2f};  executing 8: success {stored['execute_8']['success']:.2f};  "
          f"{stored['ms_per_chunk']:.1f} ms per plan, {stored['network_width']} wide")
for sampler, stored in load_generative(require("reach_flow.pt"))[2]["samplers"].items():
    print(f"flow (stored, the shipped file) {sampler:8s}: {stored['ms_per_chunk']:.1f} ms per plan, "
          f"{stored['network_width']} wide")
"""))

CELLS.append(md(r"""
**What to notice.** Both generative policies get round the obstacle in nearly every episode and use both sides,
which the regression chunk predictor of Part 17 cannot do. On this easy task re-planning every 8 steps changes
little. The diffusion policy's DDIM rows show the price of fewer jumps at this recipe.
"""))

# ------------------------------------------------------------------------------------------------------ 18.6
CELLS.append(md(r"""
## 18.6 Cloning, ACT, diffusion and flow on pick-and-place

The last experiment of this notebook puts the four imitation policies side by side on the arm's task: behaviour
cloning (Part 16), ACT (Part 17), and a diffusion and a flow chunk policy. **The terms of the comparison**: all four
learned from the same 300 demonstrations and are evaluated on the same 100 held-out layouts, cycling through the six
tasks; the chunk policies plan 16 actions and execute 8; diffusion samples with DDPM's 100 steps, flow with 10
Euler steps. The networks differ in size and training, and the table prints both. All four were trained ahead of
time by `tools/train/nb4.py` (`python tools/train/nb4.py pick_flow` rebuilds one, with its evaluation and its
control runs), so the next cell loads them and their stored measurements, and the timing cell after it times each
policy live on your CPU. With `TRAIN = True` the next cell retrains the four networks here instead, with the
training function and the settings stored in each file (the policy only: the 100 evaluation episodes per setting
and the control runs of the registry stay the shipped files', and the cell says so).
"""))

CELLS.append(code(r"""
from r101.learn.bc import load_bc, bc_train, make_policy_fn, pick_dataset, pick_features, eval_seeds, pick_episode
from r101.learn.act import load_act, act_train, act_chunk_fn
from r101.envs.tabletop import PickPlace, TASKS, instruction
from r101.learn.hub import load_checkpoint, load_demos, require
p18_pick_demos = load_demos("pick_demos.npz")[0]                       # the 300 demonstrations of Part 16

def p18_retrain_pick(name, config, metrics):
    '''With TRAIN: retrain one pick-and-place policy with its module's training function and the settings stored in
    its file (the policy only, not the registry's evaluations or control runs): (model, normalizers, extras).'''
    obs, act = pick_dataset(p18_pick_demos, episodes=config.get("episodes"))
    episode = p18_pick_demos["episode"]
    length = scaled(config["epochs"], 1) if "epochs" in config else scaled(config["steps"], 20)
    unit = ("epoch" if "epochs" in config else "step") + ("s" if length > 1 else "")
    print(f"Training {name}: {length:,} {unit}, seed {config['seed']} (the shipped file's training took "
          f"{metrics['train_wall_seconds']:.0f} s on {metrics['threads']} threads of the machine that built it, under "
          f"load; a laptop may differ)...", flush=True)
    t0 = time.perf_counter()
    with p18_threads(metrics["threads"]):
        if name == "cloning":
            fit = bc_train(obs, act, length, config["batch_size"], config["lr"], tuple(config["hidden"]), "cpu",
                           config["seed"], config["loss"])[1:3] + (None,)
        elif name == "ACT":
            fit = act_train(obs, act, episode, config["horizon"], length, beta=config["beta"],
                            d_model=config["d_model"], device="cpu", seed=config["seed"])[:2] + (None,)
        else:
            fit = policy_train(config["kind"], obs, act, episode, config["horizon"], length, hidden=config["hidden"],
                               device="cpu", seed=config["seed"])[:3]
    print(f"   done in {time.perf_counter() - t0:.0f} s")
    return fit

def p18_load_pick():
    '''The four pick-and-place policies: {name: dict(fn=one call, model, metrics, per=actions executed per call)},
    each loaded from its checkpoint (retrained with TRAIN); the metrics are the file's measurements and its training's
    size and time.'''
    bc_fn, bc_model, bc_norms, bc_config, bc_metrics = load_bc(require("pick_bc_300.pt"), "cpu")
    act_model, act_norms, act_config, act_metrics = load_act(require("pick_act.pt"), "cpu")
    ddpm_model, ddpm_config, ddpm_metrics = load_generative(require("pick_diffusion.pt"))
    flow_model, flow_config, flow_metrics = load_generative(require("pick_flow.pt"))
    ddpm_norms, ddpm_extras = ddpm_config["normalizers"], ddpm_config    # the config serves as the extras
    flow_norms, flow_extras = flow_config["normalizers"], flow_config
    if TRAIN:
        bc_model, bc_norms, _ = p18_retrain_pick("cloning", bc_config, bc_metrics)
        bc_fn = make_policy_fn(bc_model, bc_norms, "cpu")
        act_model, act_norms, _ = p18_retrain_pick("ACT", act_config, act_metrics)
        ddpm_model, ddpm_norms, ddpm_extras = p18_retrain_pick("diffusion", ddpm_config, ddpm_metrics)
        flow_model, flow_norms, flow_extras = p18_retrain_pick("flow", flow_config, flow_metrics)
    return {
        "cloning": dict(fn=bc_fn, model=bc_model, metrics=bc_metrics, per=1),
        "ACT": dict(fn=act_chunk_fn(act_model, act_norms, "cpu", seed=0), model=act_model, metrics=act_metrics, per=8),
        "diffusion": dict(fn=make_chunk_policy("ddpm", ddpm_model, ddpm_norms, ddpm_extras, None, "cpu"),
                          model=ddpm_model, metrics=ddpm_metrics, per=8),
        "flow": dict(fn=make_chunk_policy("flow", flow_model, flow_norms, flow_extras, 10, "cpu"),
                     model=flow_model, metrics=flow_metrics, per=8, norms=flow_norms, extras=flow_extras),
    }

p18_pick = p18_load_pick()
if TRAIN:
    print("success, stalled, gradient steps, train (s) and action change are the shipped files' measurements, not "
          "the retrained networks'")
print("policy      success  stalled  parameters  gradient steps  train (s)  action change")
for title, p in p18_pick.items():
    m = p["metrics"]
    print(f"{title:10s} {m['success']:8.2f} {m['stalled']:8.2f} {m['n_parameters']:11,d} {m['gradient_steps']:15,d} "
          f"{m['train_wall_seconds']:10.0f} {m['action_change']:14.2f}")
print(f"train (s): the wall time of each file's training run on the machine that built it, on "
      f"{'/'.join(str(n) for n in sorted({p['metrics']['threads'] for p in p18_pick.values()}))} threads, under load: "
      f"a record of that run, not a cost to compare")
print("parameters of the networks as loaded:", {t: sum(w.numel() for w in p["model"].parameters()) for t, p in p18_pick.items()})

p18_bc_seeds = load_checkpoint("pick_bc_curve.pt")["metrics"]["more_seeds_300"]     # measurements only (Part 16)
print(f"\ncloning from the same {p18_bc_seeds['demos']} demonstrations, trained the same way on {len(p18_bc_seeds['seeds'])} "
      f"seeds (pick_bc_curve.pt; the table's file is seed {p18_pick['cloning']['metrics']['seed']}):")
for key in ("success", "stalled"):
    print(f"   {key:8s} {' '.join(f'{v:.2f}' for v in p18_bc_seeds[key])}   mean {p18_bc_seeds['mean'][key]:.2f}, "
          f"range {p18_bc_seeds['range'][key][0]:.2f}-{p18_bc_seeds['range'][key][1]:.2f}")
"""))

CELLS.append(md(r"""
Now the cost of a decision, timed on this machine: each policy is called on one observation (the four in turn, so
that all of them meet the same load), and the figure plots the stored success against the milliseconds of policy
per executed action timed here.
"""))

CELLS.append(measured(code(r"""
def p18_time_calls(policies, features, rounds):
    '''Median milliseconds of one call of each policy, calls interleaved so that every policy meets the same load.'''
    times = {name: [] for name in policies}
    for p in policies.values():
        p["fn"](features)                                  # warm-up
    for _ in range(rounds):
        for name, p in policies.items():
            t0 = time.perf_counter(); p["fn"](features); times[name].append(1000 * (time.perf_counter() - t0))
    return {name: float(np.median(t)) for name, t in times.items()}

p18_features = pick_features(PickPlace().reset(seed=int(eval_seeds(1, 12345)[0]), task=TASKS[0]))
p18_rounds = scaled(15, 2)
with p18_one_thread(), torch.no_grad():
    p18_ms = p18_time_calls(p18_pick, p18_features, p18_rounds)            # median ms of one call, by policy
if TRAIN:
    print("the times per call are the retrained networks'")
print(f"policy      ms per call  ms per action   (median of {p18_rounds} calls, one thread)")
for title, p in p18_pick.items():
    print(f"{title:10s} {p18_ms[title]:12.2f} {p18_ms[title] / p['per']:14.2f}")
print(f"one diffusion plan (100 network calls) costs {p18_ms['diffusion'] / p18_ms['flow']:.1f} times one flow plan "
      f"(10 calls) here")

from matplotlib.ticker import LogLocator, FuncFormatter, NullFormatter
fig, ax = plt.subplots(figsize=(6.4, 3.8))
for k, (title, p) in enumerate(p18_pick.items()):
    ax.scatter(p18_ms[title] / p["per"], p["metrics"]["success"], s=70, color=PALETTE[k], zorder=3)
    ax.annotate(title, (p18_ms[title] / p["per"], p["metrics"]["success"]), textcoords="offset points", xytext=(8, -4))
ax.set_xscale("log"); ax.set_ylim(0.6, 1.04)
ax.xaxis.set_major_locator(LogLocator(base=10, subs=(1.0, 3.0)))   # ticks at 0.1, 0.3, 1, 3, 10 ...
ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
ax.xaxis.set_minor_formatter(NullFormatter())                      # no labels on the minor ticks
finish(ax, "Success against compute per action", "milliseconds of policy per executed action (log scale)",
       "success, 100 held-out layouts")
plt.show()
"""), figures=True))

CELLS.append(md(r"""
How to read the columns of the two tables: **success** and **stalled** (a failure in which the hand stops over the
cube with its open fingers around it, Part 16's failure) are shares of the 100 episodes; **action change** is the
mean size of the change of the commanded hand motion from one step to the next (smaller is smoother); **train** is
the wall time of the training run on the machine that built the checkpoints, a shared CPU under load, on two
threads. It is a record of that run, not a cost to compare: the load decides it, and one rebuild of the same
networks there took 1.2 to 2.1 times as long to train as the rebuild before it (`tools/train/README.md`). Compare
training cost by the parameters and the gradient steps instead, as the next cell does. The line "parameters of the
networks as loaded" checks the stored parameter counts against the networks. **ms per call** is one call of the
policy (one action for cloning, one 16-step plan for the others) on this CPU, one thread; **ms per action** divides
a plan's cost by the 8 actions executed from it. Each row is one training seed. How much one seed can tell is in the
last lines of the first table: cloning trained the same way on eight seeds spreads over the printed range. The
diffusion and flow files hold one seed each; the registry's README (`tools/train/README.md`, "Pick-and-place, chunk
policies (Parts 17 and 18): all seeds") lists three seeds of each. The stored variants, and one control, tell the
rest of the story:
"""))

CELLS.append(code(r"""
p18_ddpm_m, p18_flow_m = p18_pick["diffusion"]["metrics"], p18_pick["flow"]["metrics"]
for title, m in [("diffusion, DDIM with 20 jumps", p18_ddpm_m["ddim20"]),
                 ("diffusion, DDPM-100, plans run to their end", p18_ddpm_m["open_loop"]),
                 ("flow, 5 Euler steps", p18_flow_m["flow5"]),
                 ("flow-10, plans run to their end", p18_flow_m["open_loop"]),
                 ("flow-10, a new plan every step", p18_flow_m["replan_every_step"]),
                 ("flow, one action sampled per step (no chunk)", p18_flow_m["single_step"])]:
    print(f"{title:46s} success {m['success']:.2f}   stalled {m['stalled']:.2f}   action change {m['action_change']:.2f}")
p18_single = p18_flow_m["single_step"]
try:                     # the size control's own file, where it ships (pick_flow.pt then keeps a copy of the same numbers)
    p18_control, p18_control_file = load_checkpoint("pick_size_control.pt")["metrics"], "pick_size_control.pt"
except FileNotFoundError:                               # older files: pick_flow.pt measured the control itself
    p18_control, p18_control_file = p18_flow_m["wide_cloning"], "pick_flow.pt"
p18_runs = p18_single["seed_runs"]
print(f"\nthe single-step flow policy ({p18_single['n_parameters']:,d} parameters, {p18_single['gradient_steps']:,d} "
      f"steps) on seeds {p18_runs['seeds']}: success {p18_runs['success']}, stalled {p18_runs['stalled']}")
print(f"control ({p18_control_file}): cloning (regression, one action per step) on the same demonstrations and layouts, "
      f"training seeds {p18_control['seeds'][0]}-{p18_control['seeds'][-1]}; stalled share, one value per seed:")
for title, column, summary in [
        (f"{p18_control['settings']['hidden'][0]} wide, {p18_control['n_parameters']:,d} parameters, "
         f"{p18_control['gradient_steps']:,d} steps", p18_control, p18_control["summary"]["wide"]),
        (f"the same network, {p18_control['short']['gradient_steps']:,d} steps (a third as long)",
         p18_control["short"], p18_control["summary"]["short"]),
        (f"cloning's own 256 wide, {p18_control['small']['n_parameters']:,d} parameters, "
         f"{p18_control['small']['gradient_steps']:,d} steps", p18_control["small"], p18_control["summary"]["small"])]:
    print(f"   {title:58s} {' '.join(f'{v:.2f}' for v in column['stalled'])}   mean {summary['stalled']['mean']:.2f}, "
          f"range {summary['stalled']['min']:.2f}-{summary['stalled']['max']:.2f}  "
          f"(success {summary['success']['min']:.2f}-{summary['success']['max']:.2f})")
p18_paired = p18_control["paired"]
print(f"   paired by seed, the large network stalls more than the small one on {p18_paired['wide_stalls_more']} of "
      f"{p18_paired['seeds']} seeds and less on {p18_paired['wide_stalls_less']}")
p18_short_minus_wide = np.subtract(p18_control["short"]["stalled"], p18_control["stalled"])
print(f"   paired by seed, the shorter training stalls less than the longer one on {(p18_short_minus_wide < 0).sum()} "
      f"of {len(p18_short_minus_wide)} seeds and more on {(p18_short_minus_wide > 0).sum()}")

p18_same_episode = p18_pick_demos["episode"][1:] == p18_pick_demos["episode"][:-1]
print(f"\naction change of the 300 demonstrations themselves: "
      f"{np.linalg.norm(np.diff(p18_pick_demos['action'][:, :3], axis=0), axis=1)[p18_same_episode].mean():.2f}")
p18_ratio = lambda key, a, b: p18_pick[a]["metrics"][key] / p18_pick[b]["metrics"][key]
print("\ntraining cost, times cloning's:   parameters   gradient steps   parameters x gradient steps")
for title in ("diffusion", "flow"):
    p18_size, p18_length = p18_ratio("n_parameters", title, "cloning"), p18_ratio("gradient_steps", title, "cloning")
    print(f"   {title:28s} {p18_size:12.1f} {p18_length:16.2f} {p18_size * p18_length:29.1f}")
"""))

CELLS.append(md(r"""
**What to notice**

* **Flow succeeded in every episode, above cloning on all eight of its seeds** (the printed range). Diffusion's
  0.97 is above cloning's typical seed but only a few points above its best one, and with one seed of diffusion in
  the file (three in the README, which reach down to cloning's best) that comparison is not settled; ACT's 0.94 sits
  at the top of cloning's range. Of the two generative policies flow is the cheaper: DDPM's 100 network calls per
  plan cost on the order of ten times what flow's 10 Euler steps do (100 network calls against 10; the printed
  ratio is this machine's), for no better success, and flow with only 5 steps does as well as with 10. ACT is
  cheaper still.
* **With the same network, DDIM with 20 jumps loses much of DDPM's success** here. Read it with 18.3 in mind: it
  says that this small recipe's noise predictions are not accurate enough for large jumps, not that diffusion needs
  a hundred steps.
* **No chunk policy stalls**, while cloning stalls in every one of its eight seeds (the printed range). Part 17
  showed that executing a predicted plan is already enough to get past the stall. But a flow policy that samples *one
  action* per step, with no chunk, also hardly stalls on its three seeds (the printed `stalled`). Is that its size?
  **Size does not reliably remove the stall**, on eight seeds: a cloning network with as many parameters stalls in a
  share of episodes that depends on the seed (the control's first line), more often than the small network on some
  seeds and less often on others (the first paired count), and on one seed in only 0.03, close to the flow policy.
  Training it a third as long does not move the stall reliably in one direction either: it stalls less on some
  seeds and more on others (the second paired count). The control matches the size and the data, not the denoiser's
  architecture (residual blocks with FiLM) or its optimiser (AdamW with a decaying learning rate and gradient
  clipping), and the flow policy rests on three seeds. So what removes the stall is not separated here; a
  **reading** of these numbers is that sampling, or the generative objective, does.
* **Executing 8 of each 16 beats running every plan to its end**, for both generative policies: feedback still
  matters, eight steps at a time.
* **The generative policies move the most jerkily** (the largest action change, about five times cloning's), at
  about the level of the demonstrations themselves (the printed 0.30). A plausible reason is that they reproduce the
  demonstrations faithfully, including the noise the scripted expert added to its motions (Part 16), where regression
  averages it away; that is a hypothesis. They are not smoother.
* The comparison is not between equals. The diffusion and flow networks have about twelve times cloning's
  parameters, though none had more gradient steps than cloning. Every gradient step of cloning, diffusion and flow
  takes a minibatch of 256 examples (the last of each of cloning's epochs, fewer), and these three networks use each
  weight once per example, so parameters × gradient steps measures the arithmetic of training: about eight times
  cloning's, for diffusion and for flow alike (the last printed lines above).
"""))

CELLS.append(code(r"""
def p18_pick_clip(flow, layout_seed, task):
    '''One held-out pick-and-place episode of the flow policy (10 Euler steps, 8 of 16 executed), recorded.'''
    plan = make_chunk_policy("flow", flow["model"], flow["norms"], flow["extras"], 10, "cpu", seed=0)
    return pick_episode(PickPlace(), ChunkExecutor(plan, 16, mode="receding", execute=8), layout_seed, task,
                        record=True)

with p18_one_thread():
    p18_run = p18_pick_clip(p18_pick["flow"], int(eval_seeds(3, 12345)[2]), TASKS[2])
print(f"{instruction(p18_run['task'])}: {'success' if p18_run['success'] else 'failure'} after {p18_run['steps']} "
      f"steps ({p18_run['steps'] / 20:.1f} s at 20 Hz); {len(p18_run['frames'])} frames")
show_video(p18_run["frames"], fps=20, width=480)
"""))

CELLS += quiz_cells("18.3",
    "A diffusion policy needs 120 ms to sample one plan of 16 actions on the robot's computer. The controller runs "
    "at 10 Hz (100 ms per action) and executes 8 actions of each plan; the next plan is sampled while the robot "
    "executes the current one. Can the policy keep up?",
    ["Yes: a new plan is needed only once every 800 ms of motion, and sampling one takes 120 ms",
     "No: each plan takes longer than one control period, so every action arrives late",
     "Only by sampling one action per call instead, which costs a sixteenth of the time of a whole plan",
     "Only by switching to DDIM, since a sampler with a hundred network calls never fits in a control loop"], "A",
    "A plan made once every 8 actions has 8 control periods, 800 ms, to be computed: 120 ms is well inside that. "
    "The robot must keep executing the previous plan while the next one is sampled (Part 17's point about "
    "latency), but no action is late. Sampling a single action does not cost a sixteenth: the network still runs "
    "all its denoising steps, on a slightly smaller vector, and then it would have to do so every 100 ms. Fewer "
    "steps (DDIM, or flow with 5 or 10) would cut the cost, but they are not required here. Amortising an "
    "expensive sampler over several actions is one reason generative policies predict chunks; the other is that "
    "the actions of one chunk come from one sample, so they belong to one mode.", shuffle=4)

# ------------------------------------------------------------------------------------------------------ 18.7
CELLS.append(md(r"""
## 18.7 What the big systems use

The methods of this Part are the ones in today's robot policies, at a larger scale: images and language in, a
transformer as the network, chunks of tens of actions out. A few landmarks, with the year of their first public
version. This list was written in November 2026; the field moves fast, so check what has appeared since.

| Year | Work | What it contributed |
|---|---|---|
| 2015 | Sohl-Dickstein et al., "Deep Unsupervised Learning using Nonequilibrium Thermodynamics" | diffusion models: a forward process that destroys data step by step, and a learned reverse process |
| 2020 | DDPM (Ho, Jain, Abbeel), "Denoising Diffusion Probabilistic Models" | the noise-prediction parametrisation and its simple squared-error loss (18.2), with high-quality image samples |
| 2020 | DDIM (Song, Meng, Ermon), "Denoising Diffusion Implicit Models" | deterministic sampling in fewer jumps, an integrator of an ODE (18.3) |
| 2021 | Nichol, Dhariwal, "Improved Denoising Diffusion Probabilistic Models" | the cosine schedule used here |
| 2022 | Lipman et al., "Flow Matching for Generative Modeling"; Liu, Gong, Liu, "Flow Straight and Fast" (rectified flow) | flow matching, and reflow to straighten its paths (18.4) |
| 2023 | Chi et al., "Diffusion Policy: Visuomotor Policy Learning via Action Diffusion" (RSS) | diffusion over action chunks, conditioned on camera images: the policy of 18.5 at full scale |
| 2023 | Octo Model Team (Ghosh et al.), "Octo: An Open-Source Generalist Robot Policy" (models released December 2023, paper May 2024) | a transformer trained on many robots' data, with a diffusion action head |
| 2024 | Black et al., "π0: A Vision-Language-Action Flow Model for General Robot Control" | a flow-matching action expert on a pre-trained vision-language model; chunks of 50 actions from 10 integration steps, for control at up to 50 Hz |
| 2025 | NVIDIA (Bjorck et al.), "GR00T N1: An Open Foundation Model for Generalist Humanoid Robots" | a diffusion transformer trained with flow matching for humanoid actions, sampled in 4 steps |

The drift is visible in the table: the first large policies sampled with diffusion, the recent vision-language-action
models use flow matching with a handful of integration steps. Keep apart the reasons usually given for that move
and what this Part measured.

* **The reasons usually given**: a simple regression target along straight training lines, with no noise schedule
  to design; few integration steps, so few network calls per chunk, which lets a large network keep up with a robot;
  and paths that can be straightened further (reflow). Flow matching does not remove every design choice: π0, for
  instance, draws the training times from a beta distribution that puts more weight on the noisier times.
* **What this Part's toy could and could not separate**: on the ring, at equal numbers of steps, flow and DDIM
  sampled equally well (18.4), and DDIM is itself a deterministic integrator of an ODE defined by its network
  (18.3). The toy does not show flow to be better.
* **The one measured comparison** is on pick-and-place, at this notebook's recipe (the same network size for
  both, 5,000 training steps, 8 of 16 actions executed; 18.6): flow with 5 Euler steps succeeded in every episode,
  DDIM with 20 jumps of the diffusion network in about half of them, with the caveat of 18.3 that this is about
  this small recipe's noise predictions, not about diffusion in general.
"""))

# ------------------------------------------------------------------------------------------------------ real robot
CELLS.append(md(r"""
## On a real robot

> **Sampling costs time while the arm moves.** On a real robot the policy computes while the arm is executing the
> previous chunk. A plan must be ready before the executed part of the last one runs out, and the arm must not jump
> where the old and the new plan disagree. Part 17's real-time chunking addresses exactly this. Large flow models
> get their speed from few integration steps on a GPU.
>
> **Normalise the actions.** Diffusion and flow add noise of a fixed size (standard normal) to the sample, so every
> action dimension must be on a comparable scale: here each is standardised with the demonstrations' mean and
> standard deviation (`Normalizer`). An unnormalised gripper command next to centimetre-sized motions would be
> drowned or ignored.
>
> **Faithful means faithful to the noise too.** A generative policy is trained to reproduce the distribution of the
> demonstrations, hesitations and wobbles included; whether this Part's policies do is the hypothesis of 18.6 about
> their jerkier motion. Clean teleoperated data, or smoothing the executed actions (temporal ensembling, as in
> Part 17, or a low-pass filter before the PD loop), are the usual remedies.
>
> **The PD loop is still underneath**, as in the stack of 16.1: each action is a small motion of the hand;
> inverse kinematics (Part 4) turns it into joint targets, once per action, and the PD controller of Part 6 drives
> the joints to them at a higher rate than the policy runs.
>
> **Images.** Real policies see camera images instead of the state of 16.1; the images enter as features from a
> vision network in the condition of the denoiser. That is the step Part 19 takes.
"""))

# ------------------------------------------------------------------------------------------------------ takeaways
CELLS.append(md(r"""
## Takeaways

* **Regression returns a single answer**, and when the right answers are several it lies between them and is often
  wrong: the centre of the ring, the plan into the obstacle. A generative model returns *one* of the answers.
* **Diffusion** learns to undo noise one small step at a time. The step is a regression with a unique answer (the
  average noise), and chained steps carry random noise to one mode or another. DDPM takes every step; DDIM jumps.
* **Flow matching** regresses the velocity along straight lines from noise to data and samples with a few Euler
  steps. The lines are straight; the paths it follows bend, at the moment they choose a mode. One step of either
  method is plain regression.
* **As a policy**, the sample is a chunk of actions and the observation is the condition. On the two-way task, plans
  go left or right, never between; on pick-and-place, flow with 10 Euler steps was the most successful of the four
  imitation policies (one training seed of each in the table) and the generative policies the jerkiest.

**Notebook 4 in one table.** Over these five Parts a policy went from trial and error (Parts 14 and 15) to copying
an expert (16), predicting a stretch of motion at a time (17) and sampling it (18). The table of 18.6 is where that
ends: on the same data, sampling whole chunks from a generative model gave the most reliable policy, at the price
of a larger network and more computation per decision.

**Next: Part 19, vision-language-action models.** The flow policy of this Part saw 21 numbers: fifteen of state and
the task as a one-hot of six (16.2). Part 19 puts a flow-matching action head on a small vision-language model, so that the robot reads the
instruction "put the red cube in the yellow zone" and sees the table through a camera: the same denoising, with a
much richer condition.
"""))
