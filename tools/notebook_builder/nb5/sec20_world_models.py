"""Part 20 · World models.  Learn the cart-pole's dynamics from data, plan through the learned model with MPPI,
learn while acting, and learn a model from pixels."""
from common import md, code, src, video, quiz_cells, exercise_cells

PART = 20
CELLS = []

# ------------------------------------------------------------------------------------------------------ header
CELLS.append(md(r"""
---
# Part 20 · World models

Part 5 derived the cart-pole's equations from Lagrange's mechanics, and Parts 8 and 9 planned through them. That
works because a cart-pole is two rigid bodies and one hinge. A towel being folded, a gripper with soft fingertips,
a motor whose gearbox you have never opened: for these nobody hands you the equations. What you can always do is
**act and watch**: push, record what happened, and fit a model to the records. A model of "what happens next if I
do this" learned from data is a **world model**.

The learner of this course knows model-free reinforcement learning well: PPO in Part 14 swung the cart-pole up
after about a million simulated steps, and never built a model of anything. This Part solves the cart-pole a
fifth way: it swings it up by learning the dynamics from a few hundred real steps, then planning through the learned
model with the MPPI of Part 9. It does so on an easier version of the task than PPO's (no rail at the ends of the
track, and only a small cost on the cart's position), so the comparison in 20.6 is about orders of magnitude, not an
equal contest. The two ideas to watch are what that trade buys (far fewer real interactions) and what it costs
(computation at every step, and a planner that will happily exploit the model wherever the model is wrong).

**What you build**

* An ensemble of five small networks that predicts the cart-pole's next state, and the reason one-step accuracy
  says little about a fifty-step prediction.
* The ensemble's disagreement as a measure of "the model has not seen this", and what that measure cannot see.
* Planning through the learned model with MPPI, a penalty that keeps the planner where the model is trustworthy,
  and the loop that learns while it acts: a held swing-up after a few hundred real steps.
* A model that learns from pixels: it imagines the next frames of the cart-pole, and a planner that acts in its
  latent space.

**Notation.** As in every Part since 5: the state is $x = [p, \theta, \dot p, \dot\theta]$, cart position (m),
pole angle (rad, $\theta = 0$ upright, positive counter-clockwise, so $\theta > 0$ leans the pole to the left;
here $\theta$ is the pole's angle again, not a network's weights as in Parts 16 to 19), and their speeds; $u$ is
the force on the cart in newtons, at most 20 N either way; one step is $\Delta t = 0.02$ s.
`wm_cartpole_step` below is the system's true dynamics. In this Part it plays **the real robot**: each call is one
real interaction (20 ms of the robot's life), and nothing learned is allowed to look inside it.
"""))

CELLS.append(video(20))

CELLS.append(code(r"""
WM_THREADS = torch.get_num_threads()                    # restored at the end of this Part
WM_DT, WM_U_MAX = 0.02, 20.0                            # 50 control steps per second; the motor's largest force (N)
wm_cartpole_F = discretize(cartpole_dynamics, WM_DT)    # Part 5's equations, integrated with RK4
wm_cartpole_step = lambda x, u: wm_cartpole_F(x, u[..., 0])   # "the real robot": one call = one real interaction
WM_X_DOWN = np.array([0.0, np.pi, 0.0, 0.0])            # hanging straight down, at rest, at the centre
print("one real step from hanging, pushed right with 20 N:", wm_cartpole_step(WM_X_DOWN, np.array([20.0])).round(4))
"""))

# ------------------------------------------------------------------------------------------------------ 20.1
CELLS.append(md(r"""
## 20.1 A model you learn instead of derive

A dynamics model is a function $x_{t+1} = f(x_t, u_t)$. Learning it is supervised regression on recorded
transitions $(x_t, u_t, x_{t+1})$, with three choices that matter more than the size of the network:

* **Predict the change, not the next state.** In 20 ms the state barely moves, so $x_{t+1}$ is almost $x_t$. A
  network asked for $x_{t+1}$ spends its effort copying its input; asked for $\Delta x = x_{t+1} - x_t$ it spends
  all of it on the physics.
* **Give it the angle as a point on the circle.** $\theta$ and $\theta + 2\pi$ are the same pole, so the input is
  $[p, \cos\theta, \sin\theta, \dot p, \dot\theta]$ (`featurize`), the observation Part 14's environment uses too.
* **Normalise** inputs and targets by the mean and spread of the training data (stored as buffers, so they travel
  with the weights), so that a cart position of metres and an angular speed of radians per second weigh the same.

And one choice whose purpose appears in 20.3: not one network but an **ensemble** of five, each started from its
own random weights and trained on its own bootstrap resample of the data (N rows drawn with replacement from the
N rows). `EnsembleLinear` stores the five members' weights in one tensor of shape `(5, n_in, n_out)` so that a
single batched matrix product runs all of them.
"""))

CELLS.append(src("learn.worldmodel", "to_device", "featurize", "EnsembleLinear", "DynamicsEnsemble"))

CELLS.append(md(r"""
`train_ensemble` gives each member its own resample and its own mini-batches, and minimises the squared error of
the normalised change:
"""))

CELLS.append(src("learn.worldmodel", "train_ensemble"))

CELLS.append(md(r"""
**The data.** In a simulator you can put the cart-pole in any state you like, so the first data set is the
easiest one there is: 20,000 states drawn uniformly from a box (cart within ±2.4 m, any angle, cart speed within
±3 m/s, pole speed within ±8 rad/s), each with a random force, each followed by one real step. A real robot cannot
be teleported into arbitrary states; 20.3 collects data the honest way, by acting from where the robot is.
"""))

CELLS.append(code(r"""
WM_BOX_LOW, WM_BOX_HIGH = np.array([-2.4, -np.pi, -3.0, -8.0]), np.array([2.4, np.pi, 3.0, 8.0])

def wm_box_transitions(n, seed):
    '''n transitions (x, u, x_next) from states drawn uniformly in the box, each with a random force.'''
    r = np.random.default_rng(seed)
    x, u = r.uniform(WM_BOX_LOW, WM_BOX_HIGH, size=(n, 4)), r.uniform(-WM_U_MAX, WM_U_MAX, size=(n, 1))
    return {"x": x, "u": u, "x_next": wm_cartpole_step(x, u)}

def wm_fit(data, grad_steps, seed=0):
    '''A fresh five-member ensemble trained for about grad_steps Adam updates (batches of 256) on data, on the CPU.'''
    torch.manual_seed(seed)
    model = DynamicsEnsemble()
    epochs = int(np.ceil(grad_steps * 256 / len(data["x"])))   # the same number of updates whatever the data size
    return model, train_ensemble(model, data, epochs, seed=seed, device="cpu")

torch.set_num_threads(min(4, WM_THREADS))              # small networks: a few threads are as fast as many
WM_GRAD_STEPS = scaled(3200, 40)
print("training 5 members on 20,000 transitions for", WM_GRAD_STEPS,
      "updates: about 7 to 10 s on 4 threads of the build machine's CPU, under load (a laptop may differ)")
start = time.time()
wm_box_data = wm_box_transitions(scaled(20_000, 2000), seed=0)
wm_ensemble, log = wm_fit(wm_box_data, WM_GRAD_STEPS)
print(f"done in {time.time() - start:.1f} s; loss (normalised units) from {log['loss'][0]:.4f} to {log['loss'][-1]:.6f}")
"""))

CELLS.append(code(r"""
test = wm_box_transitions(2000, seed=1)                 # held out: states the members never trained on
with torch.no_grad():
    mean, _ = wm_ensemble.predict(to_device(test["x"], "cpu"), to_device(test["u"], "cpu"))
pred_change, true_change = mean.double().numpy() - test["x"], test["x_next"] - test["x"]
names = ["p (m)", "θ (rad)", "ṗ (m/s)", "θ̇ (rad/s)"]

fig, axes = plt.subplots(1, 4, figsize=(12, 3.1))
for i, ax in enumerate(axes):
    ax.plot(true_change[:, i], pred_change[:, i], ".", ms=2, alpha=0.5)
    lim = np.abs(true_change[:, i]).max() * 1.05
    ax.plot([-lim, lim], [-lim, lim], color=MUTED, lw=1)       # perfect prediction
    ax.set(xlim=(-lim, lim), ylim=(-lim, lim), aspect="equal")
    finish(ax, f"change of {names[i]}", "true", "predicted" if i == 0 else None)
plt.tight_layout(); plt.show()

err, typical = np.abs(pred_change - true_change).mean(0), np.abs(true_change).mean(0)
for i in range(4):
    print(f"{names[i]:10s}  typical change in one step {typical[i]:.4f}   mean error {err[i]:.6f}   ({100 * err[i] / typical[i]:.2f}%)")
"""))

CELLS.append(md(r"""
**What to notice.** On 2,000 states it never trained on, every point sits on the diagonal: the learned model
predicts each of the four changes with a mean error of well under 1% of the typical change (the printed
percentages). The largest relative error is in the pole's angular speed, the component with the most physics in
it (gravity, the coupling to the cart, the force). Nothing in the network knows Lagrange's equations; 20,000
examples were enough to pin down a smooth six-input function. If the story ended here, a learned model would be
as good as a derived one. It does not end here, because a planner does not use the model once.
"""))

# ------------------------------------------------------------------------------------------------------ 20.2
CELLS.append(md(r"""
## 20.2 Errors compound

A planner asks "where will I be in 30 steps if I push like this?". With a learned model the only way to answer is
to **feed the model its own predictions**: step 1 from the true state, step 2 from the predicted step 1, and so
on. This is an *imagined rollout*, or open-loop prediction. Every step adds its own small error, and from step 2
on the model also starts from a slightly wrong state.

With an ensemble there are five imagined futures, one per member, each member fed its own predictions. You will
need them in a moment, so write the rollout yourself.
"""))

CELLS += exercise_cells("20.1",
    r"""
### Exercise 20.1 · Imagine with every member

Implement `rollout_members(model, x0, U)`. It receives a `DynamicsEnsemble` on the CPU, a start state `x0` (4,)
and a force sequence `U` (H, 1), and returns a NumPy array of shape `(E, H + 1, 4)`: for each of the E members,
the states it imagines, starting with `x0`, where **member e is always stepped from its own previous
prediction**.

`model(x, u)` takes tensors (`to_device(a, "cpu")` makes one from a NumPy array) of shape `(..., 4)` and
`(..., 1)`, and returns every member's next state, shape `(E, ..., 4)`. Wrap the loop in `torch.no_grad()`.
""",
    r"""
def rollout_members(model, x0, U):
    # YOUR CODE HERE
    raise NotImplementedError
""",
    r"""
def _tests(fn):
    torch.manual_seed(1)
    model = DynamicsEnsemble(n_models=3, hidden=32)              # untrained: three clearly different "physics"
    with torch.no_grad():
        model.out_std.fill_(0.05)                                 # small changes per step: a short, tame rollout
    x0, U = np.array([0.3, 2.5, -0.4, 1.2]), np.array([[4.0], [-7.0], [2.5], [9.0], [-3.0]])

    def reference(start_of):                                      # start_of(e, states): where member e steps from
        X = [np.tile(x0, (3, 1))]
        with torch.no_grad():
            for u in U:
                X.append(np.array([model(torch.tensor(start_of(e, X[-1]), dtype=torch.float32)[None],
                                         torch.tensor(u, dtype=torch.float32)[None])[e, 0].double().numpy()
                                   for e in range(3)]))
        return np.stack(X, axis=1)

    want = reference(lambda e, X: X[e])                           # each member from its own previous prediction
    from_mean = reference(lambda e, X: X.mean(0))                 # each member from the members' mean

    got = fn(model, x0, U)
    assert got is not None, "return the imagined states"
    got = np.asarray(got.detach().cpu() if torch.is_tensor(got) else got, dtype=float)
    assert got.shape != (3, 5, 4), "H states per member: put the start x0 first, so there are H + 1 of them"
    assert got.shape == (3, 6, 4), f"return an array (members, H + 1, 4) = (3, 6, 4) here, got shape {got.shape}"
    assert np.allclose(got[:, 0], x0), "every member's imagined trajectory starts at x0"
    assert np.all(np.isfinite(got)), "the imagined states contain NaN or inf"
    assert not np.allclose(got, from_mean, atol=1e-5), (
        "every member was stepped from the members' average state: that keeps the members together. Step member e "
        "from its own previous prediction (row e of the last states)")
    assert not np.allclose(got[1:], got[:1], atol=1e-6), (
        "all members imagine the same trajectory: you used one member, or the mean prediction, for all of them")
    assert np.allclose(got, want, atol=1e-4), (
        "not each member's own rollout: at every step, member e's next state is model(x_e, u)[e], where x_e is "
        "member e's previous state")
""",
    r"""
def rollout_members(model, x0, U):
    E = model.n_models
    X = [np.tile(np.asarray(x0, dtype=float), (E, 1))]                 # one copy of the start per member
    with torch.no_grad():
        for u in np.asarray(U, dtype=float):
            preds = model(to_device(X[-1], "cpu"), to_device(np.tile(u, (E, 1)), "cpu"))   # (E, E, 4): all on all rows
            X.append(preds[torch.arange(E), torch.arange(E)].double().numpy())   # member e from its own row e
    return np.stack(X, axis=1)
""", "rollout_members")

CELLS.append(md(r"""
The package does the same through a small adapter that every planner of Parts 8 and 9 understands. `model_step_fn`
wraps the ensemble as a NumPy step function `F(X (K, 4), U (K, 1)) -> X_next`: the mean of the members, one chosen
member, or (`member="sample"`) a random member per row that each sampled rollout keeps throughout. It cleans its
inputs and clips what it returns, so that a planner trying wild forces gets a finite (if meaningless) answer
instead of an overflow. `open_loop_error` uses it to measure how far an imagined rollout ends up from the real one.
"""))

CELLS.append(src("learn.worldmodel", "model_step_fn", "open_loop_error"))

CELLS.append(code(r"""
x0 = np.array([0.0, 0.2, 0.0, 0.0])                                            # leaning 0.2 rad from upright, at rest
U = np.random.default_rng(2).uniform(-WM_U_MAX, WM_U_MAX, size=(100, 1))        # two seconds of random pushes
real = rollout(wm_cartpole_step, x0, U)
members = np.stack([rollout(model_step_fn(wm_ensemble, member=e), x0, U) for e in range(wm_ensemble.n_models)])
t = WM_DT * np.arange(len(U) + 1)

fig, ax = plt.subplots(figsize=(8, 3.4))
for e in range(wm_ensemble.n_models):
    ax.plot(t, np.rad2deg(members[e, :, 1]), color=PALETTE[6], lw=1, alpha=0.7, label="imagined, one per member" if e == 0 else None)
ax.plot(t, np.rad2deg(real[:, 1]), color=INK, lw=2, ls="--", label="real")
finish(ax, "Two seconds of random pushes from a pole leaning 0.2 rad", "time (s)", "pole angle θ (degrees)")
plt.show()
for k in (25, 50, 100):
    print(f"after {k:3d} steps: real θ = {real[k, 1]:+6.2f} rad, the members say {members[:, k, 1].min():+6.2f} to {members[:, k, 1].max():+6.2f} rad")
try:
    yours = np.asarray(rollout_members(wm_ensemble, x0, U), dtype=float)
    print("\nthe same as your rollout_members from Exercise 20.1 over the first 25 steps (to 1e-4):",
          np.allclose(members[:, :26], yours[:, :26], atol=1e-4))
    print(f"largest difference from yours at step 1: {np.abs(members[:, 1] - yours[:, 1]).max():.0e}, "
          f"at step 100: {np.abs(members[:, 100] - yours[:, 100]).max():.0e}")
except NotImplementedError:
    print("\n(solve Exercise 20.1 to compare it with these rollouts)")
"""))

CELLS.append(md(r"""
For about half a second the five imagined poles and the real one are a single line (after 25 steps they are
within a few hundredths of a radian of each other). Then the pole falls, and the members fan out: after two seconds they no longer agree which way it fell (the printed range at 100 steps spans
more than a full turn), and the real pole is somewhere in the middle of the fan.

If you solved Exercise 20.1, your rollouts and the package's agree over the first half second. The last printed
line compares them at step 1 and at step 100, and what it shows depends on how your function steps the members.
The package steps each member on a batch of one state. If your function does the same, the two are identical
and the line prints zeros. If it steps all five members on one batch of five, as the reference solution does,
the results differ in the last bits at step 1, because float32 arithmetic rounds the two batchings slightly
differently, and by step 100 they differ thousands of times more. Neither is wrong. Fed back into the model step
after step, even a rounding difference grows: the compounding this section is about, at the smallest scale there is.

One rollout is an anecdote, and this one starts near upright on purpose, where the pole is unstable and small
differences grow fastest. The next cell imagines 100 one-second futures from random starts under random
pushes, measures the distance in $(p, \theta)$ between imagined and real at every step, and plots it against the
horizon on logarithmic axes. Two guides help to read the slope: an error that grows like $t$ (each step adds the
same amount) and one that grows like $t^2$. A third curve answers "is the cart-pole itself to blame?": the *real*
system started from a state that is off, in each of the four components, by as much as the model's one-step error.
"""))

CELLS.append(code(r"""
def wm_rollouts(step, X0, U):
    '''States (K, H + 1, 4) of K rollouts of a batched step, each from its own start X0[k] under its own forces U[k].'''
    X = [np.asarray(X0, dtype=float)]
    for t in range(U.shape[1]):
        X.append(step(X[-1], U[:, t]))
    return np.stack(X, axis=1)

def wm_distance(A, B):
    '''hypot(Δp, wrapped Δθ) at steps 1..H of two batches of rollouts.'''
    d = A[:, 1:] - B[:, 1:]
    return np.hypot(d[..., 0], wrap_angle(d[..., 1]))

r = np.random.default_rng(0)
wm_X0, wm_U50 = r.uniform(WM_BOX_LOW / 2, WM_BOX_HIGH / 2, size=(100, 4)), r.uniform(-WM_U_MAX, WM_U_MAX, size=(100, 50, 1))
wm_real = wm_rollouts(wm_cartpole_step, wm_X0, wm_U50)
imagined_runs = wm_rollouts(model_step_fn(wm_ensemble), wm_X0, wm_U50)
wm_model_err = wm_distance(imagined_runs, wm_real)
one_step = np.median(wm_model_err[:, 0])
one_step_off = np.median(np.abs(imagined_runs[:, 1] - wm_real[:, 1]), axis=0)    # the model's one-step error in p, θ, ṗ, θ̇
nudged_err = wm_distance(wm_rollouts(wm_cartpole_step, wm_X0 + one_step_off, wm_U50), wm_real)   # the true system, started off
steps = np.arange(1, 51)

fig, ax = plt.subplots(figsize=(8, 3.6))
ax.plot(steps, np.median(wm_model_err, 0), label="learned model, fed its own predictions (median of 100)")
ax.fill_between(steps, *np.quantile(wm_model_err, [0.25, 0.75], axis=0), alpha=0.15, lw=0)
ax.plot(steps, np.median(nudged_err, 0), label="real system started off by the model's one-step error")
ax.plot(steps, one_step * steps, ":", color=MUTED, label="grows like t")
ax.plot(steps, one_step * steps ** 2, "--", color=MUTED, label="grows like t²")
ax.set(xscale="log", yscale="log")
finish(ax, "How far an imagined rollout drifts from the real one", "steps ahead (50 steps = 1 s)", "distance in (p, θ)")
ax.legend(loc="upper left")
plt.show()
for k in (1, 10, 25, 50):
    print(f"step {k:2d}: median distance {np.median(wm_model_err[:, k - 1]):.5f}   ({np.median(wm_model_err[:, k - 1]) / one_step:5.0f} × step 1)")
print("\nthe real system started off by the model's one-step error in all four components (p, θ, ṗ, θ̇ off by",
      ", ".join(f"{v:.1e}" for v in one_step_off) + f"):\nmedian distance at step 50 {np.median(nudged_err[:, -1]):.5f}")
"""))

CELLS.append(md(r"""
**What to notice**

* The one-step error is tiny, and after 50 steps the median distance is a couple of hundred times larger (the
  printed factor). The curve climbs well above the "grows like $t$" guide: errors do not simply add up.
* The real cart-pole, started off by the model's one-step error in all four components at once, drifts too, but
  far less: at step 50 it is more than ten times closer to its unperturbed rollout than the model is (compare the
  last line with the step-50 line). So most of the growth is not the system amplifying a small disturbance; it
  comes from the model, in two ways. A constant error in each step's predicted *change* of speed adds up, step
  after step, into a speed error that grows like $t$, and the angle integrates that speed, so its error grows like
  $t^2$ (the next cell shows the two rates in numbers). And from step 2 on the model is fed states that are
  slightly wrong, where its own errors are different and do not cancel.
* That is why "the one-step validation loss is excellent" is weak evidence that a model is good enough to plan
  with. The quantity that matters is the error at the planner's horizon.
"""))

CELLS.append(code(r"""
k, show = np.array([1, 10, 50]), lambda a: ", ".join(f"{v:.4f}" for v in a)      # steps ahead
print("speed off by a constant 0.01 rad/s:            angle off after 1, 10, 50 steps by", show(0.01 * WM_DT * k), "rad: like t")
print("each step's change of speed off by 0.01 rad/s: angle off after 1, 10, 50 steps by", show(0.01 * WM_DT * k * (k + 1) / 2), "rad: like t²")
"""))

CELLS.append(md(r"""
Does more data fix it? The next cell trains two more ensembles, on 1,000 and on 5,000 transitions from the same
box, with the same number of updates, and compares their imagined rollouts with the 20,000-transition model's.
"""))

CELLS.append(code(r"""
print("training two more ensembles (1,000 and 5,000 transitions): about 15 to 20 s on the build machine's CPU, under load (a laptop may differ)")
start, drift = time.time(), {}
for n in (1000, 5000):
    small, _ = wm_fit(wm_box_transitions(scaled(n, n // 10), seed=0), WM_GRAD_STEPS)
    drift[n] = wm_distance(wm_rollouts(model_step_fn(small), wm_X0, wm_U50), wm_real)
drift[20000] = wm_model_err
print(f"done in {time.time() - start:.1f} s\n")
print("transitions   one-step median   50-step median   50-step middle half")
for n, e in drift.items():
    q1, q2, q3 = np.quantile(e[:, -1], [0.25, 0.5, 0.75])
    print(f"{n:11,d}   {np.median(e[:, 0]):15.6f}   {q2:14.4f}   {q1:.4f} to {q3:.4f}")
outside = (np.abs(wm_real[:, 1:, [0, 2, 3]]) > WM_BOX_HIGH[[0, 2, 3]]).any(-1)    # (100, 50): a real state outside the box
stays = ~outside.any(1)
print(f"\n{100 - stays.sum()} of 100 test rollouts leave the training box (median first step outside: "
      f"{np.median(outside[~stays].argmax(1)) + 1:.0f});\n50-step median of the {stays.sum()} that stay inside: "
      + ", ".join(f"{n:,d} transitions {np.median(e[stays, -1]):.4f}" for n, e in drift.items()))
"""))

CELLS.append(md(r"""
**What to notice.** Twenty times more data from the same box helps only modestly: the one-step error hardly
moves, and the 50-step median falls by about a third from 1,000 to 20,000 transitions, with middle halves that
overlap. (Between two nearby sizes the order can flip with the random draw of data and weights; the trend over a
factor of twenty is the robust part.) Most of these test rollouts leave the box the models were trained on within
the second (the last printed line), so part of the 50-step error is extrapolation; on the few that stay inside,
the three sizes are about equally close. Even the best model's 50-step error is about two hundred times its one-step
error, so compounding is a property of using a model open-loop, not of having too little data.
The practical answers are the ones the rest of this Part uses: plan over horizons where the drift is still small,
and re-plan from the real state at every step (that is what MPPI in a receding horizon does), so that the error
never gets to compound for long.
"""))

CELLS += quiz_cells("20.1",
    "A learned model of a robot arm predicts joint angles and joint speeds 10 ms ahead. Its one-step error is "
    "0.01% of the typical change, and a planner rolls it out 100 steps. Why can the 100-step error be far more "
    "than 100 times the one-step error?",
    ["Errors in predicted speed keep moving the predicted angle, and later steps start from wrong states",
     "The real arm is chaotic, so any two rollouts that start a little apart must separate exponentially in time",
     "Each step is computed in float32, and rounding errors of that size accumulate quadratically over the steps",
     "The network was trained on single steps, so inputs from the second step on are unseen"], "A",
    "Feeding the model its own predictions integrates its errors: a constant error in each step's predicted change "
    "of speed adds up to a speed error that grows like t, and the angle integrates that speed, so its error grows "
    "like t²; and from step 2 on the model starts from states that are slightly off, where its errors are different "
    "and do not cancel. Chaos can amplify errors too, but that is a property of some systems, not the main reason "
    "here: in 20.2 the real cart-pole, started off by the model's one-step error, drifted more than ten times less "
    "than the model. float32 rounding is about 1e-7, far below a learned model's error. And the "
    "inputs from step 2 on are not unseen in kind: they are ordinary states, just slightly wrong ones.")

# ------------------------------------------------------------------------------------------------------ 20.3
CELLS.append(md(r"""
## 20.3 Knowing what you do not know

A real robot starts where it is. For the cart-pole that is hanging at rest, and the only way to get data anywhere
else is to act. `collect` runs a policy on the real system and records every transition, calling the real system
exactly once per step, so that real interactions can be counted.
"""))

CELLS.append(src("learn.worldmodel", "collect"))

CELLS.append(md(r"""
The cheapest exploration there is: four seconds (200 steps) of forces drawn uniformly in ±20 N, starting from
hanging. (This is exactly the first episode of the learning loop in 20.6, same seed, same forces.) Train an
ensemble on these 200 transitions and ask every member about every combination of angle and angular speed, the
cart at the centre and at rest. Where the data were dense, the members were all forced through the same points
and agree; elsewhere each member extrapolates in its own way. The spread of their predictions, measured in units
of the training data's spread (the largest over the four state components), is `DynamicsEnsemble.disagreement`.
"""))

CELLS.append(code(r"""
torch.set_num_threads(min(4, WM_THREADS))
wm_scarce_data = collect(wm_cartpole_step, lambda x, r: r.uniform(-WM_U_MAX, WM_U_MAX, size=1), WM_X_DOWN, 200, np.random.default_rng(0))
wm_scarce, _ = wm_fit(wm_scarce_data, 400)              # 400 updates, as the learning loop of 20.6 does after each episode
print(f"one episode: {len(wm_scarce_data['x'])} real steps; the cart wandered from p = {wm_scarce_data['x'][:, 0].min().round(1) + 0.0:.1f} "
      f"to {wm_scarce_data['x'][:, 0].max():.1f} m; θ̇ stayed within {np.abs(wm_scarce_data['x'][:, 3]).max():.1f} rad/s")

angles, rates = np.linspace(-np.pi, np.pi, 121), np.linspace(-15, 15, 121)
A, Rt = np.meshgrid(angles, rates)
grid = np.stack([0 * A, A, 0 * A, Rt], axis=-1).reshape(-1, 4)          # cart at the centre and at rest

def disagreement_map(model):
    with torch.no_grad():
        return model.predict(to_device(grid, "cpu"), torch.zeros(len(grid), 1))[1].numpy().reshape(A.shape)

maps = {"20,000 transitions from the box (20.1)": (disagreement_map(wm_ensemble), None),
        "200 real steps from hanging (this cell)": (disagreement_map(wm_scarce), wm_scarce_data)}
fig, axes = plt.subplots(1, 2, figsize=(12, 3.8), sharey=True)
for ax, (title, (d, data)) in zip(axes, maps.items()):
    im = ax.pcolormesh(np.rad2deg(angles), rates, np.log10(d), vmin=-2.5, vmax=0.5, cmap="viridis", shading="auto")
    if data is None:
        ax.add_patch(plt.Rectangle((-180, -8), 360, 16, fill=False, ec="white", lw=1.5, ls="--"))   # the box's speeds
    else:
        ax.plot(np.rad2deg(wrap_angle(data["x"][:, 1])), data["x"][:, 3], ".", color="white", ms=2)
    ax.set_xticks([-180, -90, 0, 90, 180]); ax.grid(False)
    finish(ax, title, "pole angle θ (degrees; 0 = upright, ±180 = hanging)", "pole speed θ̇ (rad/s)" if ax is axes[0] else None)
fig.colorbar(im, ax=axes, label="log10 disagreement")
plt.show()

d_scarce = maps["200 real steps from hanging (this cell)"][0]
hang, up = (60, 0), (60, 60)                            # grid indices: (speed 0, θ = -180°) and (speed 0, θ = 0°)
print(f"200-step model: disagreement hanging at rest {d_scarce[hang]:.4f}, upright at rest {d_scarce[up]:.4f} "
      f"({d_scarce[up] / d_scarce[hang]:.0f} × larger)")
"""))

CELLS.append(md(r"""
**What to notice**

* Left: the model trained on the box (dashed: the box's pole speeds, ±8 rad/s) is uncertain only beyond the
  speeds it saw, and grows more uncertain the further out you ask.
* Right: the model trained on one episode (white dots: the states it saw) is confident only where those dots are
  dense, around hanging (±180°), and its disagreement upright at rest is many times larger (the printed ratio).
  This episode's random pushes happened to swing the pole over the top once: those few dots crossing the middle
  are "on the data", yet the map there is barely darker than around them. Disagreement **ranks regions** (dense
  data, thin data, none), not single samples: one pass through a state does not make the model sure of it.

What does disagreement *not* see? The next cell compares it with the model's actual error (computed with the true
dynamics, which only a simulator lets you do), on the states of the episode itself and on four kinds of
unfamiliar input. The last row changes not the input but the **world**: the same states and forces, on a
cart-pole whose pole is 50% longer than the one the data came from.
"""))

CELLS.append(code(r"""
def disagreement_and_error(model, x, u, true_step=wm_cartpole_step):
    '''Median disagreement and median actual one-step error (same units: the data's spread, largest component).'''
    with torch.no_grad():
        mean, d = model.predict(to_device(x, "cpu"), to_device(u, "cpu"))
    error = (np.abs(mean.double().numpy() - true_step(x, u)) / model.out_std.double().numpy()).max(-1)
    return np.median(d.numpy()), np.median(error)

long_pole_F = discretize(lambda x, u: cartpole_dynamics(x, u, CartPoleParams(l=0.75)), WM_DT)   # 0.5 m -> 0.75 m
long_pole_step = lambda x, u: long_pole_F(x, u[..., 0])
x, u = wm_scarce_data["x"], wm_scarce_data["u"]
cases = {"the episode's own states": (x, u, wm_cartpole_step),
         "cart moved 3 m further": (x + [3, 0, 0, 0], u, wm_cartpole_step),
         "forces three times larger": (x, 3 * u, wm_cartpole_step),
         "pole 5 rad/s faster": (x + [0, 0, 0, 5], u, wm_cartpole_step),
         "cart 5 m/s faster": (x + [0, 0, 5, 0], u, wm_cartpole_step),
         "same states, pole 50% longer": (x, u, long_pole_step)}
print(f"{'':32s} disagreement   actual error")
for name, (xs, us, step) in cases.items():
    d, e = disagreement_and_error(wm_scarce, xs, us, step)
    print(f"{name:32s} {d:12.3f}   {e:12.3f}")
"""))

CELLS.append(md(r"""
**What to notice**

* For every kind of unfamiliar input, disagreement rises together with the actual error, but not in proportion:
  in every row it is below the error, by a factor that changes from row to row (compare the two columns). It is
  a rough ranking, not a calibrated error bar, and even the ranking is not exact: "forces three times larger" has
  a lower disagreement than "cart moved 3 m further" but a larger actual error.
* The last row is the blind spot. A longer pole changes the physics, so the model's actual error on the very
  states it trained on is large, while the disagreement is exactly the first row's: the members are asked the
  same questions as before and give the same answers. **Disagreement is a function of the inputs only.** It
  measures how well the data cover the place you ask about, and it cannot notice that the world has changed
  since. Only comparing predictions with what then actually happens can (20.6 does that by retraining on every
  new episode).
"""))

CELLS += quiz_cells("20.2",
    "A model-based controller for a delivery robot was trained on a month of driving. One morning the robot is "
    "loaded with a heavy crate, so it accelerates more slowly than before, on the same roads and at the same "
    "speeds. What does the ensemble's disagreement do?",
    ["Stays as low as on any normal day: the inputs are familiar, so the members agree on the old physics",
     "Rises sharply: the members were trained on an unloaded robot, so the extra mass is new to all of them",
     "Rises only for the member that saw the fewest heavy loads in its bootstrap sample, so the maximum goes up",
     "Falls: the loaded robot moves less, so its states sit nearer the middle of the data"], "A",
    "Disagreement is computed from the inputs (state and command) alone. On familiar roads at familiar speeds the "
    "inputs are familiar, so the members agree, and they agree on the physics of the robot they were trained on. The "
    "model's actual error is large, but nothing in the inputs says so: the mass is not an input. Disagreement rises "
    "where the data are thin (an unusual speed, a new road), not where the world has changed. No member saw heavy "
    "loads, so none can disagree about them. Detecting the change needs the prediction error, that is, comparing "
    "what the model predicted with what then happened.")

# ------------------------------------------------------------------------------------------------------ 20.4
CELLS.append(md(r"""
## 20.4 Plan through the model

Part 9's MPPI needs only a batched step function and a cost. In short: sample K control sequences around the
current plan, roll each one out, and average them with weights proportional to $\exp(-J_k/\lambda)$, so that
cheap rollouts count most. Run it at every step from the real state (a receding horizon), execute the first
control, shift the plan by one step, and repeat. Here it is again, unchanged:
"""))

CELLS.append(src("optimal", "mppi_weights", "mppi"))

CELLS.append(md(r"""
Hand it `model_step_fn(ensemble)` instead of the simulator and it plans through the learned model; nothing else
changes. The cost is the swing-up cost the library uses everywhere: quadratic in the state's distance from upright
at the centre (angle wrapped, so $0$ and $2\pi$ are both upright), a small force cost, and a large terminal cost.
The next cell swings the real cart-pole up three seconds long, once planning through the box-trained ensemble and
once through the true dynamics, with the same planner settings (horizon 30 steps = 0.6 s, K = 256 samples), and
times each decision.
"""))

CELLS.append(src("learn.worldmodel", "swingup_cost"))

CELLS.append(code(r"""
def mpc_run(step_fn, steps, seed=0, horizon=30, record_at=None):
    '''Receding-horizon MPPI on the real cart-pole from hanging, planning through step_fn. Returns the real states
    (steps + 1, 4), the forces (steps, 1), the seconds per decision, and the planner's info at step record_at.'''
    rng, plan = np.random.default_rng(seed), np.zeros((horizon, 1))
    X, U, info_at = [WM_X_DOWN.copy()], [], None
    start = time.time()
    for k in range(steps):
        plan, info = mppi(step_fn, swingup_cost, X[-1], plan, n_samples=256, sigma=4.0, lam=1.0, rng=rng, u_limit=WM_U_MAX)
        if k == record_at:
            info_at = dict(info, plan=plan.copy(), x=X[-1].copy())
        U.append(plan[0].copy())
        plan = np.vstack([plan[1:], plan[-1:]])             # shift: the rest of this plan starts the next one
        X.append(wm_cartpole_step(X[-1], U[-1]))            # one real interaction
    return np.array(X), np.array(U), (time.time() - start) / steps, info_at

def summary(X):
    up = np.abs(wrap_angle(X[1:, 1])) < 0.3                 # within 0.3 rad (17°) of upright
    held = len(up) if up.all() else int(np.argmin(up[::-1]))
    return f"first upright after {WM_DT * np.argmax(up):.2f} s, upright for the last {WM_DT * held:.2f} s, cart ends at p = {X[-1, 0]:+.2f} m"

torch.set_num_threads(1)                                    # tiny forward passes: one thread is fastest (see 20.6)
WM_MPC_STEPS = scaled(150, 8)
print("two swing-ups of 3 s, MPPI at every step: about 5 to 10 s on the build machine's CPU, under load (a laptop may differ)")
wm_X_model, wm_U_model, wm_per_decision_model, wm_fan = mpc_run(model_step_fn(wm_ensemble, "cpu"), WM_MPC_STEPS, record_at=min(20, WM_MPC_STEPS - 1))
X_true, U_true, per_decision_true, _ = mpc_run(wm_cartpole_step, WM_MPC_STEPS)
print(f"through the learned model:  {summary(wm_X_model)};  {1000 * wm_per_decision_model:5.1f} ms per decision")
print(f"through the true dynamics:  {summary(X_true)};  {1000 * per_decision_true:5.1f} ms per decision")
"""))

CELLS.append(code(r"""
def cartpole_clip(X, U, title, every=3, view=(-2.0, 2.0)):
    '''Frames of the cart-pole along the states X, one per `every` steps (3 steps at 17 frames per second is real
    time); the red bar under the rail is the force (25 N per metre of bar).'''
    l = CartPoleParams().l
    fig, ax = plt.subplots(figsize=(4.8, 2.8))
    ax.set(xlim=view, ylim=(-0.7, 0.75), aspect="equal", yticks=[], xlabel="cart position p (m)")
    ax.grid(False); ax.set_title(title, fontsize=10)
    ax.plot(view, [0, 0], color=MUTED, lw=1)
    cart, = ax.plot([], [], color=INK2, lw=9, solid_capstyle="butt")
    pole, = ax.plot([], [], color=PALETTE[0], lw=3, marker="o", markevery=[1], markersize=8)
    force, = ax.plot([], [], color=PALETTE[7], lw=4, solid_capstyle="butt")
    clock = ax.text(view[0] + 0.06, 0.6, "", color=INK2, fontsize=9)
    fig.tight_layout()
    frames = []
    for t in range(0, len(X), every):
        p, th = X[t, 0], X[t, 1]
        cart.set_data([p - 0.15, p + 0.15], [0, 0])
        pole.set_data([p, p - l * np.sin(th)], [0, l * np.cos(th)])          # θ > 0 leans the pole to the left
        u = U[min(t, len(U) - 1), 0]
        force.set_data([p, p + u / 25], [-0.6, -0.6])
        clock.set_text(f"t = {t * WM_DT:.1f} s")
        frames.append(fig_to_frame(fig))
    plt.close(fig)
    return frames

show_video(cartpole_clip(wm_X_model, wm_U_model, "MPPI through the learned model"), fps=17, width=480)
"""))

CELLS.append(md(r"""
And what the planner "sees" at one decision in the middle of the swing: its 256 imagined futures, each drawn as
the pole's distance from upright over the next 0.6 s, from thin grey (almost no weight) to thick purple (the
largest MPPI weight), together with the plan they average into, as the model imagines it and as the real system
then carries it out.
"""))

CELLS.append(code(r"""
if wm_fan is not None:
    tt = WM_DT * np.arange(wm_fan["X"].shape[1])
    off_upright = lambda X: np.abs(np.rad2deg(wrap_angle(X[..., 1])))     # 0 = upright, 180 = hanging
    fig, ax = plt.subplots(figsize=(8, 3.4))
    w = wm_fan["weights"] / wm_fan["weights"].max()
    shade = plt.matplotlib.colors.LinearSegmentedColormap.from_list("weight", ["#d4d4d4", PALETTE[6]])  # grey to purple
    for k in np.argsort(w):                                               # heaviest drawn last, on top
        ax.plot(tt, off_upright(wm_fan["X"][k]), color=shade(w[k]), lw=0.7 + 1.3 * w[k])
    fig.colorbar(plt.cm.ScalarMappable(cmap=shade), ax=ax, pad=0.01, label="MPPI weight (largest = 1)")
    ax.plot(tt, off_upright(rollout(model_step_fn(wm_ensemble, "cpu"), wm_fan["x"], wm_fan["plan"])), color=PALETTE[6], lw=2.5,
            label="the averaged plan, imagined")
    ax.plot(tt, off_upright(rollout(wm_cartpole_step, wm_fan["x"], wm_fan["plan"])), "--", color=INK, lw=2,
            label="the same plan on the real system")
    ax.set_ylim(0, 185)
    finish(ax, f"256 imagined futures at t = {WM_DT * min(20, WM_MPC_STEPS - 1):.2f} s (purple and thick: large MPPI weight)", "seconds ahead", "angle from upright (degrees)")
    plt.show()
    print(f"effective number of samples, 1 / Σ w²: {1 / np.sum(wm_fan['weights'] ** 2):.1f} of 256")
"""))

CELLS.append(md(r"""
**What to notice**

* Planning through the learned model swings the real pole up and holds it, about as quickly as planning through
  the true equations (compare the two printed lines). The cart ends about a metre off-centre in both: the cost
  cares much more about the angle than about the position.
* The price is visible at the end of each line: every decision rolls 256 samples 30 steps through five networks,
  which costs about ten times as much as the same rollouts through Part 5's equations. Model-based control buys its
  sample efficiency with computation at every step, on the robot, in real time.
* In the fan most samples get almost no weight (the effective number of samples is small); the plan is an average
  of the few cheapest futures. The imagined plan and the real outcome nearly coincide: this model was trained on
  the whole box, so the planner never leaves its data.
"""))

# ------------------------------------------------------------------------------------------------------ 20.5
CELLS.append(md(r"""
## 20.5 When the data are scarce: penalise uncertainty

The box model was a luxury. A robot that has just started out has a model like the one from 20.3, trained on 200
steps near hanging. An optimiser that searches through such a model has an incentive nobody intended: wherever
the model is wrong *in the optimiser's favour*, it predicts a cheap future, and the search finds those places
precisely because they look cheap. The planner exploits the model's errors.

The ensemble offers a remedy: add the disagreement along each imagined rollout to its cost,

$$J_k^{\text{penalised}} = J_k + w \sum_{t} d_{k,t},$$

where $d_{k,t}$ is the members' disagreement at step $t$ of sample $k$. Plans through regions the data do not
cover now look expensive, and the planner prefers futures the model can vouch for. `model_step_fn(...,
disagreement=seen)` appends the `(K,)` disagreement of every imagined step to the list `seen`, in time order, so
after a rollout of H steps `seen` holds H arrays of K values. Getting them into the planner's cost takes some care.
"""))

CELLS += exercise_cells("20.2",
    r"""
### Exercise 20.2 · The penalty inside the planner

Implement `penalised_planner(model, weight)`. It returns the pair `(F, cost)` that `mppi(F, cost, x0, plan, ...)` of
20.4 plans with, through the `DynamicsEnsemble` `model` (on the CPU):

* `F(X, U)` steps the K imagined states `X` `(K, 4)` under the forces `U` `(K, 1)` through the members' mean, exactly
  as `model_step_fn(model, "cpu")` does, and keeps every step's disagreement;
* `cost(X, U)`, with the K rollouts `X` `(K, H + 1, 4)` and their forces `U` `(K, H, 1)`, returns the `(K,)` penalised
  costs of the formula above: `swingup_cost(X, U)` as the task cost $J_k$, and `weight` as $w$.

`mppi` never hands `cost` the disagreements. It calls `F` once per imagined step, H times in time order, and then
`cost` once; a receding-horizon loop then calls `mppi` again, with the same pair, at every real step. So `cost` has to
be right on every call, not only on the first.
""",
    r"""
def penalised_planner(model, weight):
    # YOUR CODE HERE: return (F, cost)
    raise NotImplementedError
""",
    r"""
def _tests(fn):
    torch.manual_seed(3)
    model = DynamicsEnsemble(n_models=3, hidden=16)               # untrained: three clearly different "physics"
    with torch.no_grad():
        model.out_std.fill_(0.05)                                  # small changes per step: a tame rollout
    weight, K, H = 2.5, 6, 4                                       # K samples of H steps (K != H: axes cannot mix)
    x0 = np.array([0.3, 2.6, -0.4, 1.1])
    batches = [np.random.default_rng(s).uniform(-20.0, 20.0, (K, H, 1)) for s in (1, 2, 3)]

    def expected(U):                                               # what a correct pair sees for the forces U:
        seen = []                                                  # the rollouts, task costs (K,), disagreements (H, K)
        X = rollout(model_step_fn(model, "cpu", disagreement=seen), x0, U)
        return X, swingup_cost(X, U), np.array(seen)

    def steps_states(f, U):                                        # does f roll the K states out, as F must?
        try:
            return np.shape(rollout(f, x0, U)) == (K, H + 1, 4)
        except Exception:
            return False

    pair = fn(model, weight)
    assert pair is not None, "return the pair (F, cost)"
    assert isinstance(pair, (tuple, list)) and len(pair) == 2 and all(callable(f) for f in pair), (
        "return a pair of functions, (F, cost)")                   # a tuple or a list: F, cost = pair takes either
    F, cost = pair
    swapped = ("the pair is the wrong way round: mppi(F, cost, ...) takes the step function first, so return "
               "(F, cost), not (cost, F)")
    totals = []                                                    # every call's summed disagreement, (K,) each
    for call, U in enumerate(batches):
        X_ref, task, D = expected(U)
        try:
            X = rollout(F, x0, U)                                  # as mppi does: H calls of F
        except Exception:
            if call == 0 and steps_states(cost, U):
                raise AssertionError(swapped)
            raise
        if np.shape(X) != X_ref.shape:
            if call == 0 and steps_states(cost, U):
                raise AssertionError(swapped)
            raise AssertionError(f"F must return the K next states, (K, 4): over H steps they make {X_ref.shape}, "
                                 f"got {np.shape(X)}")
        assert np.allclose(X, X_ref, atol=1e-6), (
            "F must step through the members' mean, exactly as model_step_fn(model, 'cpu') does (not one member, "
            "nor a random member per sample)")
        try:
            got = cost(X, U)
        except UnboundLocalError:
            raise AssertionError(
                "cost assigns to seen (seen = [] or seen += ...) and so makes seen a new name of its own: empty the "
                "list that F appends to, in place, with seen.clear()")
        except ValueError as err:
            raise AssertionError(
                f"the shapes do not fit ({err}): np.array(seen) is (H, K), H steps of K samples; sum it over time, "
                "axis 0, which leaves one number per rollout")
        assert got is not None, "cost returns nothing: return the (K,) penalised costs"
        got = np.asarray(got, dtype=float)
        if got.shape == () or got.shape == (1,):
            raise AssertionError("cost returned a single number: return one penalised cost per sample, shape (K,)")
        assert got.shape == (K,), f"one cost per sample: shape (K,) = ({K},), got {got.shape}"
        want = task + weight * D.sum(0)
        if call == 0:
            named = [
                (task, "the penalty is missing: cost must add weight × the disagreement of each rollout, summed over "
                       "its H steps (if you empty the list before you sum it, sum first)"),
                (task - weight * D.sum(0), "the penalty has the wrong sign: subtracting it rewards uncertainty (an "
                       "exploration bonus). Here the planner should avoid it: add weight × the summed disagreement"),
                (task + D.sum(0), "the weight is missing: add weight × the summed disagreement"),
                (task + weight * D.mean(0), "that is the mean over time: the formula sums it, so a longer stay in "
                       "unknown territory costs more"),
                (task + weight * D.max(0), "that is the largest disagreement along each rollout: sum over the steps"),
                (task + weight * D[-1], "only the last step's disagreement was counted: sum over all H steps"),
                (task + weight * D.sum(), "every sample got the same penalty, the disagreement summed over all "
                       "samples and steps: sum each rollout's own H steps (axis 0 of np.array(seen))"),
                (swingup_cost(X, U, terminal=False) + weight * D.sum(0),
                 "the task cost is swingup_cost(X, U), terminal cost included"),
            ]
            for wrong, message in named:
                if np.allclose(got, wrong, atol=1e-6) and not np.allclose(wrong, want, atol=1e-6):
                    raise AssertionError(message)
        else:
            if np.allclose(got, task, atol=1e-6):
                raise AssertionError(
                    f"on call {call + 1} of cost the penalty is gone, though it was right on the first: F still "
                    "appends to the list model_step_fn was given, and cost no longer reads that list (seen = [] "
                    "replaces it with a new one). Empty it in place: seen.clear()")
            if np.allclose(got, task + weight * (sum(totals) + D.sum(0)), atol=1e-6):
                raise AssertionError(
                    f"on call {call + 1} of cost the penalty also counts the disagreements of the earlier calls: the "
                    "list keeps growing. Empty it after each sum (seen.clear()), so each call of mppi sums only its "
                    "own H steps")
        assert np.allclose(got, want, atol=1e-6), (
            f"call {call + 1} of cost: not swingup_cost(X, U) + weight × (each rollout's disagreement summed over its "
            f"H steps); expected {want.round(3)}, got {got.round(3)}")
        totals.append(D.sum(0))

    # and inside mppi itself, three receding-horizon updates with a fresh pair, against a correct pair
    seen = []
    F_ref = model_step_fn(model, "cpu", disagreement=seen)
    def cost_ref(X, U):
        c = swingup_cost(X, U) + weight * np.sum(seen, axis=0)
        seen.clear()
        return c
    F, cost = fn(model, weight)
    plan, plan_ref = np.zeros((H, 1)), np.zeros((H, 1))
    rng, rng_ref = np.random.default_rng(7), np.random.default_rng(7)
    for update in range(3):
        plan = mppi(F, cost, x0, plan, 32, 4.0, 1.0, rng, u_limit=20.0)[0]
        plan_ref = mppi(F_ref, cost_ref, x0, plan_ref, 32, 4.0, 1.0, rng_ref, u_limit=20.0)[0]
        assert np.allclose(plan, plan_ref, atol=1e-6), (
            f"inside mppi, update {update + 1} of three in a row gives another plan than the penalised cost does")
""",
    r"""
def penalised_planner(model, weight):
    seen = []                                                # model_step_fn appends each step's (K,) disagreement
    F = model_step_fn(model, "cpu", disagreement=seen)

    def cost(X, U):
        c = swingup_cost(X, U) + weight * np.sum(seen, axis=0)   # (H, K) summed over time: one number per rollout
        seen.clear()                                         # the same list, emptied for mppi's next call
        return c

    return F, cost
""", "penalised_planner")

CELLS.append(md(r"""
Now the experiment. Plan through the 200-step model of 20.3 from hanging, 70 real steps in a receding horizon, for
three penalty weights. At every step, take the plan MPPI just produced and roll it out twice: through the model
(what the planner expects) and through the real system (what that plan would actually do; a check only a
simulator allows). The gap is the largest angle difference between the two over the plan's 0.6 s. Two MPPI
seeds per weight show the spread.
"""))

CELLS.append(code(r"""
def plan_and_compare(model, weight, seed, steps):
    '''Receding-horizon MPPI through `model` with the penalty `weight`; at each step the gap (rad) between the plan as
    imagined (members' mean) and the same plan on the real system. Returns the gaps and the real states.'''
    rng, seen, mean_step = np.random.default_rng(seed), [], model_step_fn(model, "cpu")
    F_model = model_step_fn(model, "cpu", disagreement=seen)

    def cost(X, U):                                    # Exercise 20.2's cost: task cost + w Σ_t d_t
        c = swingup_cost(X, U) + weight * np.sum(seen, axis=0)
        seen.clear()                                   # mppi rolls every sample out, then calls cost once
        return c

    x, plan, gaps, X = WM_X_DOWN.copy(), np.zeros((30, 1)), [], [WM_X_DOWN.copy()]
    for _ in range(steps):
        plan, _ = mppi(F_model, cost, x, plan, n_samples=256, sigma=4.0, lam=1.0, rng=rng, u_limit=WM_U_MAX)
        imagined, real_run = rollout(mean_step, x, plan), rollout(wm_cartpole_step, x, plan)
        gaps.append(np.abs(wrap_angle(imagined[:, 1] - real_run[:, 1])).max())
        x = wm_cartpole_step(x, plan[0]); plan = np.vstack([plan[1:], plan[-1:]])
        X.append(x)
    return np.array(gaps), np.array(X)

torch.set_num_threads(1)
GAP_STEPS = scaled(70, 5)
print("6 runs of", GAP_STEPS, "planned steps: about 25 s on the build machine's CPU, under load (a laptop may differ)")
start, gaps = time.time(), {}
for weight in (0.0, 10.0, 100.0):
    for seed in (0, 1):
        gaps[weight, seed], X_run = plan_and_compare(wm_scarce, weight, seed, GAP_STEPS)
        print(f"w = {weight:5.0f}, seed {seed}: mean gap {gaps[weight, seed].mean():.2f} rad, largest {gaps[weight, seed].max():.2f} rad; "
              f"real pole within 0.3 rad of upright for {np.sum(np.abs(wrap_angle(X_run[:, 1])) < 0.3)} of {GAP_STEPS} steps")
print(f"({time.time() - start:.0f} s)")

fig, ax = plt.subplots(figsize=(8, 3.2))
for i, weight in enumerate((0.0, 10.0, 100.0)):
    ax.plot(WM_DT * np.arange(GAP_STEPS), gaps[weight, 0], color=PALETTE[i], label=f"w = {weight:.0f}")
finish(ax, "What the plan expects against what it does (seed 0)", "time of the decision (s)", "largest angle gap (rad)")
plt.show()
"""))

CELLS.append(md(r"""
**What to notice**

* Without the penalty, during the swing the planner's chosen plan expects an angle that differs from what the
  same plan really does by up to about a radian and a half. The planner believes in futures that will not happen.
  With $w = 10$ the gap shrinks, and with $w = 100$ it shrinks further (the printed means, which barely change
  between the two seeds).
* The penalty does not make the model more accurate. It makes the planner *stay where the model is accurate*:
  plans that go through thinly covered states look expensive, so the chosen plan is one the members agree on.
* What it does to the real outcome here is small: in all six runs the real pole spends a similar number of steps
  near upright, a few fewer with $w = 100$. Trusting a model less is not free either: a large $w$ makes the planner timid, and a model that
  is never taken off its data never gets the new data that would improve it. The next section measures what the
  penalty does to the whole learning loop.
"""))

# ------------------------------------------------------------------------------------------------------ 20.6
CELLS.append(md(r"""
## 20.6 Learn while acting

Put the pieces into a loop, the style of model-based reinforcement learning that PETS (Chua et al., 2018)
made popular:

1. Episode 0: act randomly for 200 steps (20.3's episode).
2. Train the ensemble on **all** data so far (warm-started from the previous weights; the normalisation is refitted
   to the data each time, because the data keep spreading to new states).
3. Next episode: from hanging, run MPPI through the current model at every real step (20.4), optionally with the
   penalty of 20.5.
4. Add the episode's transitions to the data, and go back to 2.

Every new episode visits the states the *current* plan leads to, which are exactly the states where the model
most needs data. `mbrl_swingup` is that loop. Its log counts real interactions exactly (one per call of the real
system), the return of each episode (minus its running swing-up cost), how many of the final steps were within
0.3 rad of upright, and where the cart ended. "Held" looks at the angle only: this cart-pole has **no rail**, so
the cart is free to end metres from the centre, and the log says where.
"""))

CELLS.append(src("learn.worldmodel", "episode_summary", "mbrl_swingup"))

CELLS.append(code(r"""
# One torch thread: MPPI calls the small networks thousands of times per episode on tiny batches, and with more
# threads the threads spend longer waiting for each other than computing (measured on a loaded 64-core machine:
# 1 thread 41 s for two episodes, 4 threads did not finish in ten minutes; no other machine was measured).
torch.set_num_threads(1)
print("learning to swing up from scratch, stopping at the first episode that ends with 50 upright steps: about 20 to "
      "25 s on the build machine's CPU, under load (a laptop may differ)")
start = time.time()
mb_model, mb_log = mbrl_swingup(wm_cartpole_step, scaled(15, 2), steps_per_episode=scaled(200, 20), seed=0,
                                stop_when_upright=50 if not FAST else None, verbose=True)
mb_seconds = time.time() - start
planned_steps = mb_log["real_steps"][-1] - mb_log["real_steps"][0]          # episode 0 is random: no planning
print(f"\n{mb_log['real_steps'][-1]} real steps in all; {mb_seconds:.0f} s of computation, "
      f"{1000 * mb_seconds / max(planned_steps, 1):.0f} ms per planned real step (planning and retraining)")
"""))

CELLS.append(md(r"""
**What to notice.** Episode 0 is random and hangs. The first planned episode plans through a model that has only
seen the random episode; it does not hold the pole up, and it drives the cart metres away (the printed cart
position), because the model is wrong exactly where the plan goes. Its data fix that: in the third episode the
pole swings up and is held for most of the final seconds. The whole thing used a few hundred real steps, about
twelve seconds of the robot's life.

One seed is one sample. The next cell prints the same run for five seeds, with and without the uncertainty
penalty of 20.5 ($w = 10$). That is ten learning runs, far more than a cell should run, so with `TRAIN = False` it
prints the numbers measured with this exact code when this Part was written (the code is deterministic for a seed;
seed 0 above reproduces the first row). Set `TRAIN = True` to recompute them. `wm_mbrl_run` also keeps a log of every real state,
so that the next cells can say where the cart was while the pole was held.
"""))

CELLS.append(code(r"""
def wm_mbrl_run(seed, weight):
    '''mbrl_swingup from scratch, keeping every real state: (real steps until held, the cart's final position in
    every episode, and in the held episode, the last one, the cart's final speed and its largest distance from p = 0).'''
    visited = []
    def real_robot(x, u):                                   # the real system, with a log of where the cart went
        visited.append(wm_cartpole_step(x, u))
        return visited[-1]
    _, log = mbrl_swingup(real_robot, 15, seed=seed, stop_when_upright=50, uncertainty_weight=weight)
    held = np.array(visited[-200:])                         # the last episode: the one counted as held
    return (log["real_steps"][-1], [round(p, 2) for p in log["final_p"]], round(float(held[-1, 2]), 2),
            round(float(np.abs(held[:, 0]).max()), 2))

WM_MEASURED = {   # weight: per seed (real steps, final p of every episode, final speed and largest |p| when held)
    0.0:  [(600, [9.39, -6.18, 0.13], -0.98, 1.96), (800, [4.08, 79.0, 17.78, 2.16], -1.14, 3.28),
           (600, [-0.88, -10.64, -4.03], -0.53, 4.03), (600, [0.96, -58.55, -23.4], -10.25, 23.4),
           (600, [14.0, -0.83, 2.33], 0.5, 2.33)],
    10.0: [(400, [9.39, 8.82], 1.8, 8.82), (600, [4.08, 73.33, 9.49], 4.44, 9.49),
           (600, [-0.88, 1.37, -9.39], -2.48, 9.39), (600, [0.96, -56.9, -24.72], -10.45, 24.72),
           (600, [14.0, -5.62, 0.42], 0.24, 1.36)],
}
stored = "(stored; fast mode does not recompute them)" if TRAIN else "(stored; TRAIN = True recomputes)"
if TRAIN and not FAST:
    torch.set_num_threads(1)
    print("running 5 seeds × 2 weights, ten learning runs: about 5 to 10 minutes on the build machine's CPU, under load (a laptop may differ)")
    WM_MEASURED, stored = {w: [wm_mbrl_run(s, w) for s in range(5)] for w in (0.0, 10.0)}, "(recomputed just now)"
for w, runs in WM_MEASURED.items():
    print(f"w = {w:4.0f}: real steps until held, seeds 0-4: {[r[0] for r in runs]}   (mean {np.mean([r[0] for r in runs]):.0f})   {stored}")
    for seed, run in enumerate(runs):
        print(f"          seed {seed}: cart position at the end of each episode {run[1]} m")
"""))

CELLS.append(md(r"""
**What to notice**

* Every run holds the pole after 400 to 800 real steps (8 to 16 seconds of interaction). With the penalty the
  mean is a little lower, but the two sets overlap almost entirely: with five seeds this difference is within the
  seed-to-seed spread, and the honest summary is "the penalty did not hurt and may help a little".
* Look at the cart. In early planned episodes it ends tens of metres away, and on seed 3 the pole is held at the
  end while the cart is more than 20 m from the centre and still moving (the next cell prints its speed). Nothing
  stops it: there is no rail in this system, and the cost on position is small next to the cost on the angle. A
  real cart-pole would have hit its end stop. Keep this in mind for the comparison below and in Part 22: "held"
  here means the angle only.

### Real steps against computation

Part 14's PPO solved a harder version of the task: its environment has a rail 2.4 m to each side that ends the
episode, a reward with a term for staying near the centre, and 250-step episodes. The model-based runs above had
no rail and only a small cost on the cart's position, so the next cell first checks, for each of them, where the
cart went during the episode counted as held. With that caveat, the numbers measured when Part 14's library was
built (five seeds, 256 parallel cart-poles, 1.5 million steps per training run) are
the closest comparison there is: the training return first passed 180 (of at most 250; hanging still earns about
10) after these numbers of real steps.
"""))

CELLS.append(code(r"""
PPO_STEPS_TO_RETURN_180 = [0.98e6, 0.82e6, 0.82e6, 1.06e6, 0.74e6]   # Part 14's PPO, seeds 0-4 (measured when built)
runs = WM_MEASURED[0.0]                                 # without the penalty, as the stored table above
mb_steps = np.array([r[0] for r in runs])
off_rail = np.array([r[3] > 2.4 for r in runs])         # the cart passed ±2.4 m during the held episode
for seed, (s, ps, speed, far) in enumerate(runs):
    print(f"seed {seed}: held after {s} real steps; held episode: cart ends at p = {ps[-1]:+.2f} m moving at {speed:+.2f} m/s, "
          f"farthest {far:.2f} m from the centre: " + ("left ±2.4 m" if far > 2.4 else "stayed within ±2.4 m"))
print(f"{off_rail.sum()} of 5 would have hit PPO's rail during the episode counted as held\n")

fig, ax = plt.subplots(figsize=(8, 2.8))
y = np.arange(5) * 0.08 + 1
ax.plot(mb_steps[~off_rail], y[~off_rail], "o", color=PALETTE[6], label="model-based (this Part): held swing-up")
ax.plot(mb_steps[off_rail], y[off_rail], "o", mfc="none", mec=PALETTE[6], mew=1.5,
        label="model-based, but the cart left ±2.4 m (PPO's rail)")
ax.plot(PPO_STEPS_TO_RETURN_180, np.arange(5) * 0.08, "s", color=PALETTE[1], label="PPO (Part 14): training return > 180")
ax.set(xscale="log", xlim=(100, 3e6), ylim=(-0.4, 1.8), yticks=[])
finish(ax, "Real interactions needed, five seeds each", "real steps (log scale)", legend=False)
ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0))
plt.show()

policy = nn.Sequential(nn.Linear(5, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, 1))   # PPO's size
obs = torch.zeros(1, 5)
with torch.no_grad():
    start = time.time()
    for _ in range(1000):
        policy(obs)
policy_ms = (time.time() - start)                   # 1000 calls: seconds per 1000 = milliseconds per call
ratio = np.median(PPO_STEPS_TO_RETURN_180) / np.median(mb_steps)
print(f"real steps: model-based {min(mb_steps)}-{max(mb_steps)} (no rail), PPO {min(PPO_STEPS_TO_RETURN_180):,.0f}-"
      f"{max(PPO_STEPS_TO_RETURN_180):,.0f} (with a rail):\n   {ratio:,.0f} times fewer, median against median, "
      f"about {np.log10(ratio):.0f} orders of magnitude, on an easier version of the task")
print(f"computation per decision on the robot: MPPI through the learned model {1000 * wm_per_decision_model:.0f} ms "
      f"(20.4), PPO's policy network {policy_ms:.3f} ms")
"""))

CELLS.append(md(r"""
**What to notice.** On a logarithmic axis the two clouds are about three orders of magnitude apart. That is not
an equal contest: the model-based runs solved an easier version of the task, and in three of the five (the hollow
markers, and the count printed above the plot) the cart went past ±2.4 m during the very episode counted as held,
so on PPO's track that episode would have ended at the rail. What the plot does show is the size of the gap: about
three orders of magnitude in real steps, on an easier version of the task. Making the comparison fair would need a
larger cost on the cart's position in the planner, which `mbrl_swingup` does not take as an argument (its cost is
the fixed `swingup_cost`), and a rail in the real system.

The saving in real steps is paid for elsewhere. Each of its decisions
rolls out hundreds of imagined futures through five networks, tens of milliseconds of computation, while PPO's
trained policy answers in a fraction of a millisecond. And PPO's million steps were cheap here only because a
simulator ran 256 cart-poles at once; on a real robot, at 50 steps a second, a million steps would be more than
five hours of uninterrupted swinging.

That is the trade in one sentence: **a model turns real interactions into computation.** It wins when
interactions are expensive (real hardware, wear, supervision, safety) and computation is cheap. It loses when the
model is hard to learn (contact, deformable objects, other agents), when decisions must be very fast, or when a
fast simulator already makes interactions free.
"""))

CELLS += quiz_cells("20.3",
    "A team trains a quadruped to walk in a GPU simulator that steps 4,000 robots in parallel, and deploys the "
    "policy on a robot whose onboard computer must decide at 500 Hz. Why might a model-based planner be the worse "
    "choice here?",
    ["Interactions cost almost nothing there, and every plan must fit in 2 ms on the robot's computer",
     "Model-based methods need more real interactions once a task has several joints",
     "A learned model cannot represent contact with the ground, so the planner has no way to predict a footstep",
     "MPPI cannot handle twelve motors at once, because its number of samples must grow with each added joint"], "A",
    "A model turns real interactions into computation. In a massively parallel simulator interactions cost almost "
    "nothing, so the model's main advantage, sample efficiency, buys little; and a planner that rolls out hundreds "
    "of futures must do so within every 2 ms control period on the robot's own computer, whereas a trained policy is "
    "one forward pass. Model-based methods are usually *more* sample-efficient, not less. Contact is hard to learn "
    "well but not impossible to represent (learned models do predict legged motion). MPPI's cost grows with the "
    "horizon and the samples, and real systems run it on many motors; the number of samples need not grow per joint.")

# ------------------------------------------------------------------------------------------------------ 20.7
CELLS.append(md(r"""
## 20.7 From pixels: a latent model

Everything so far assumed the robot can measure its state, all four numbers. Often what it has is a camera.
A world model can learn from images too: encode what the camera sees into a short vector $z$ (the *latent
state*), learn how $z$ moves under the action, and learn to draw the image back from $z$, so that the latent has
to keep what the picture shows.

The cart-pole's camera here is a drawing, `render_cartpole`: a 64 × 64 grey image with the track, the cart and a
bright pole (no simulator needed, and it runs batched in torch). Two things differ from the real geometry, to make
the picture readable at 64 pixels: the image spans $p \in [-3, 3]$ m, and the pole is drawn 22 pixels long
whatever its real length (its true 0.5 m would be 5 pixels).
"""))

CELLS.append(src("learn.worldmodel", "render_cartpole"))

CELLS.append(code(r"""
show = np.array([[0.0, np.pi, 0, 0], [0.0, 0.0, 0, 0], [-1.5, 0.6, 0, 0], [1.5, -2.0, 0, 0]])
fig, axes = plt.subplots(1, 4, figsize=(10, 2.6))
for ax, x in zip(axes, show):
    ax.imshow(render_cartpole(torch.tensor(x)), cmap="gray", vmin=0, vmax=1)
    ax.set_title(f"p = {x[0]:+.1f} m, θ = {x[1]:+.2f} rad", fontsize=9); ax.axis("off")
plt.tight_layout(); plt.show()
"""))

CELLS.append(md(r"""
**What a frame cannot show** is the speed: a single picture of a swinging pole is the same as a still one. So the
encoder gets **two** frames, one *latent step* apart, and one latent step is four simulator steps (0.08 s, the
force held in between), long enough for the pole to move visibly between the two frames. The data are
trajectories from random starts (any angle, pole speed within ±3 rad/s) under a force that is random in ±10 N
**plus a weak spring and damper pulling the cart to the centre** ($-4p - 2\dot p$), so that the cart stays in the
picture. That choice will matter in 20.8.
"""))

CELLS.append(src("learn.worldmodel", "trajectories", "LatentModel", "latent_train"))

CELLS.append(md(r"""
`latent_train` unrolls the latent dynamics 5 steps from each encoded pair and asks every imagined latent to decode
into the true future frame (weighting the pole's and cart's pixels 20 times more than the black background, which
would otherwise dominate), to predict the reward $\cos\theta$, and to stay close to the encoding of the true future
frames. The shipped model was trained for 3,000 updates on the GPU of the machine that built the checkpoints (the
cell prints the wall time it stored), and on a CPU retraining is far longer than a cell should run, so this cell loads
the trained model from `checkpoints/latent_cartpole.pt` unless `TRAIN = True`.
"""))

CELLS.append(code(r"""
from r101.learn.worldmodel import (render_trajectories, estimate_angle, imagine, angle_errors,
                                   save_worldmodel, load_worldmodel)
if TRAIN:
    wm_latent_updates = scaled(3000, 20)
    print(f"training the latent model, {wm_latent_updates:,} updates, on {DEVICE}" + (" (fast mode)" if FAST else
          ": the shipped model's 3,000 took about 6 minutes of wall time on the build machine's CUDA GPU, shared with "
          "other jobs; on a CPU with 4 threads about 45 minutes (extrapolated from 200 updates on the build machine, "
          "under load); a Mac trains on its GPU (MPS), which was not measured"))
    torch.set_num_threads(WM_THREADS)
    latent_data = trajectories(wm_cartpole_step, 400, 20, np.random.default_rng(0))  # as tools/train/nb5_worldmodel.py
    torch.manual_seed(0)
    wm_latent = LatentModel()
    latent_train(wm_latent, latent_data, steps=wm_latent_updates, horizon=5, seed=0)
    wm_latent = wm_latent.cpu()
else:
    wm_latent = load_worldmodel("checkpoints/latent_cartpole.pt")
    m = wm_latent.metrics
    wm_trained_on = {"cuda": "CUDA GPU", "mps": "Apple GPU", "cpu": "CPU"}.get(m["device"], m["device"])
    print(f"loaded: trained {m['steps']:,} updates on the build machine's {wm_trained_on} in {m['wall_seconds'] / 60:.1f} "
          f"minutes of wall time, shared with other jobs")
    print(f"on its held-out set ({m['angle_sequences']} sequences) the pole angle read off the frame imagined 5 latent "
          f"steps ahead was off by {m['angle_error_model']:.3f} rad on average,\nagainst {m['angle_error_start']:.3f} rad "
          "for 'the angle stays put'")
wm_latent.eval()
print(f"parameters: {sum(p.numel() for p in wm_latent.parameters()):,} | latent state: {wm_latent.config['latent']} numbers")
"""))

CELLS.append(md(r"""
How to judge a model that draws pictures? Pixel error is a trap: a blurred, frozen picture of a hanging pole scores
well on pixels, because most poles in the data end up near the bottom. The test that the model learned dynamics is
whether **the imagined pole is at the right angle**. `estimate_angle` reads the angle (and the cart's position) back
from any frame by matching it against drawings of every angle and position, and the imagined frames are compared
with two guesses that know no dynamics: "the angle stays where it started" and "the pole hangs".

The next cell takes 100 new trajectories, gives the model the first two frames of each and the forces, lets it
imagine 20 latent steps (1.6 s) ahead with no further frames, and shows four of them.
"""))

CELLS.append(code(r"""
torch.set_num_threads(min(4, WM_THREADS))
N_SEQ = scaled(100, 12)
wm_held_out = trajectories(wm_cartpole_step, N_SEQ, 21, np.random.default_rng(7))    # 22 frames each
wm_imagined = torch.stack([imagine(wm_latent, render_cartpole(torch.tensor(wm_held_out["x"][i, :2])), wm_held_out["u"][i, 1:21])
                           for i in range(N_SEQ)])                                 # (N, 20, 64, 64): steps 1..20
wm_theta_hat, wm_p_hat = (a.reshape(N_SEQ, 20) for a in estimate_angle(wm_imagined.reshape(-1, 64, 64)))

SHOW_K, SHOW_SEQ = [1, 5, 10, 20], [0, 1, 2, 3]
fig, axes = plt.subplots(2 * len(SHOW_SEQ), len(SHOW_K) + 1, figsize=(7.5, 12))
for row, i in enumerate(SHOW_SEQ):
    x = wm_held_out["x"][i]
    axes[2 * row, 0].imshow(render_cartpole(torch.tensor(x[1])), cmap="gray", vmin=0, vmax=1)
    axes[2 * row, 0].set_title("last frame given", fontsize=8)
    axes[2 * row + 1, 0].set_visible(False)
    for col, k in enumerate(SHOW_K, start=1):
        axes[2 * row, col].imshow(render_cartpole(torch.tensor(x[1 + k])), cmap="gray", vmin=0, vmax=1)
        axes[2 * row, col].set_title(f"step {k}, true: {wrap_angle(x[1 + k, 1]):+.2f}", fontsize=8)
        axes[2 * row + 1, col].imshow(wm_imagined[i, k - 1], cmap="gray", vmin=0, vmax=1)
        axes[2 * row + 1, col].set_title(f"imagined: {wm_theta_hat[i, k - 1]:+.2f}", fontsize=8, color=PALETTE[6])
for ax in axes.flat:
    ax.set_xticks([]); ax.set_yticks([])
plt.tight_layout(); plt.show()
"""))

CELLS.append(code(r"""
print("steps ahead   imagined   'stays put'   'hangs'   sequences counted (pole turned > 0.5 rad)")
rows = {}
for k in range(2, 21):
    rows[k] = angle_errors(wm_theta_hat[:, k - 1], wm_held_out, steps=k)
    if k in (2, 5, 10, 15, 20):
        print(f"{k:5d} ({0.08 * k:.2f} s)   {rows[k][0]:.3f}       {rows[k][1]:.3f}       {rows[k][2]:.3f}    {rows[k][3]}")
ks = np.array(list(rows))
first_second = [k for k in ks if 0.08 * k <= 1.0]
ratio = {k: min(rows[k][1], rows[k][2]) / rows[k][0] for k in first_second}
print(f"better guess's error over the imagined angle's, every step up to 1 s: "
      f"{min(ratio.values()):.1f} to {max(ratio.values()):.1f} times (smallest at step {min(ratio, key=ratio.get)}, "
      f"{0.08 * min(ratio, key=ratio.get):.2f} s); second smallest {sorted(ratio.values())[1]:.1f}")
fig, ax = plt.subplots(figsize=(8, 3.2))
for j, name in enumerate(["imagined frames", "guess: the angle stays where it started", "guess: the pole hangs"]):
    ax.plot(0.08 * ks, [rows[k][j] for k in ks], marker="o" if j == 0 else None, label=name,
            color=[PALETTE[6], MUTED, INK2][j], ls="-" if j == 0 else "--")
finish(ax, "Mean angle error of the imagined pole (rad)", "seconds imagined ahead", "|θ error| (rad)", legend=False)
ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0))
plt.show()

true_frames = render_trajectories(wm_held_out["x"][:, 2:22], "cpu")              # true frames of steps 1..20
bright = lambda f: (f > 0.5).float().sum((-1, -2)).mean().item()
print(f"pixels brighter than 0.5 per frame, step 10: imagined {bright(wm_imagined[:, 9]):.0f}, true {bright(true_frames[:, 9]):.0f}")
print("cart position read off the imagined frames, mean error at steps 1, 8, 20:",
      [round(float(np.abs(wm_p_hat[:, k - 1] - wm_held_out["x"][:, 1 + k, 0]).mean()), 2) for k in (1, 8, 20)], "m")
"""))

CELLS.append(md(r"""
**What to notice**

* In the strip, the imagined pole swings with the true one, step after step, from nothing but two frames and the
  forces: through the bottom and up the other side. That is dynamics, not a frozen picture.
* In numbers: at the table's rows up to 0.8 s the imagined angle is 3.6 to 4.9 times closer to the truth than the
  better of the two guesses (0.143 against 0.705, 0.216 against 0.772, 0.336 against 1.373). The line printed under
  the table covers every step up to 1 s: the imagined angle's error is 3.4 to 5.8 times smaller than the better guess's
  at every step but one, and about 2 times smaller at that one (step 7, 0.56 s), where the imagined angle's mean error
  jumps up. Its error grows with the horizon, the compounding of
  20.2 again, now in a 32-number latent space.
  The errors are averaged only over the sequences whose pole turned by more than 0.5 rad from where it started,
  because for a pole that barely moves "the angle stays put" is right by default; the last column of the table
  says how many of the 100 sequences that is at each horizon.
* Its weaknesses are visible too. The imagined pole is blurred and thicker (more bright pixels than the true
  frames, the printed counts), most where it moves fast: blur is how a model trained with a pixel loss hedges
  between possible futures. Where a sequence starts near upright and falls (the second one in the strip), the
  imagined pole lags behind the true one and then falls to the wrong side: near upright small differences grow
  fastest, for the model as for the real pole. And the cart fades and
  drifts: the cart position read off the imagined frames gets steadily worse with the horizon.
"""))

# ------------------------------------------------------------------------------------------------------ 20.8
CELLS.append(md(r"""
## 20.8 Acting in imagination

A latent model plus a learned reward is everything a decision-maker needs, without ever decoding a picture. The
two families of current methods use it in the two ways this course has met:

* **Learn a policy inside the model**, as Dreamer does (Hafner et al., 2019): imagine thousands of latent
  rollouts with the current policy, score them with the reward head and a learned value function, and train an
  actor and a critic on the imagined experience. The real robot only supplies data to keep the model honest. This
  is Part 14's reinforcement learning, run in the dream.
* **Plan inside the model**, as TD-MPC does (Hansen et al., 2022): run MPPI in the latent space at every step, with
  the reward head as the running cost and a learned value function as the terminal cost, so that a short horizon
  still sees the long-term consequences. This is Part 9's planning, run in the dream.

Our latent model has a reward head (it predicts $\cos\theta$) and no value function, so a small demonstration of
the second family is possible: MPPI, unchanged, on a 32-number state. At every real decision the camera's last
two frames are encoded into $z$; MPPI samples 256 force sequences of 10 latent steps (0.8 s), rolls them through
the latent dynamics, scores each with minus the summed reward head, and the first force is applied to the real
cart-pole for one latent step (four real steps). The planner never sees the state, only pictures. Same settings
as in 20.4 ($\sigma = 4$ N, $\lambda = 1$), no tuning.
"""))

CELLS.append(code(r"""
def latent_step(Z, U):
    '''The latent dynamics as a NumPy step for mppi: Z (K, 32), U (K, 1) -> next Z (K, 32).'''
    with torch.no_grad():
        return wm_latent.step(torch.tensor(Z, dtype=torch.float32), torch.tensor(U, dtype=torch.float32)).double().numpy()

def latent_cost(Z, U):
    '''Minus the reward head's cos θ, summed over the imagined latent steps of each sample.'''
    with torch.no_grad():
        r = wm_latent.reward(torch.tensor(Z[:, 1:], dtype=torch.float32).reshape(-1, Z.shape[-1]))
    return -r.reshape(len(Z), -1).double().numpy().sum(1)

def act_in_imagination(seed, decisions, skip=4):
    '''Latent MPPI on the real cart-pole from hanging. Returns the real states (every simulator step), the reward
    head's cos θ at each decision, and the camera frame and decoded frame at each decision.'''
    rng, plan = np.random.default_rng(seed), np.zeros((10, 1))
    x_prev = x = WM_X_DOWN.copy()
    X, reward_head, seen, drawn = [x], [], [], []
    for _ in range(decisions):
        frames = render_cartpole(torch.tensor(np.stack([x_prev, x])))           # what the camera saw, 0.08 s apart
        with torch.no_grad():
            z = wm_latent.encode(frames[None])
            reward_head.append(wm_latent.reward(z).item()); drawn.append(wm_latent.decode(z)[0, 0])
        seen.append(frames[1])
        plan, _ = mppi(latent_step, latent_cost, z[0].double().numpy(), plan, n_samples=256, sigma=4.0, lam=1.0,
                       rng=rng, u_limit=WM_U_MAX)
        u = plan[0].copy(); plan = np.vstack([plan[1:], plan[-1:]])
        x_prev = x
        for _ in range(skip):                                                   # one latent step = 4 real steps
            x = wm_cartpole_step(x, u); X.append(x)
    return np.array(X), np.array(reward_head), seen, drawn

torch.set_num_threads(1)
DECISIONS = scaled(75, 6)                                                       # 75 × 0.08 s = 6 s
wm_latent_runs = {}
for seed in range(3):
    start = time.time()
    wm_latent_runs[seed] = act_in_imagination(seed, DECISIONS)
    X = wm_latent_runs[seed][0]
    up = np.abs(wrap_angle(X[:, 1])) < 0.3
    left = np.argmax(np.abs(X[:, 0]) > 3.0) if (np.abs(X[:, 0]) > 3.0).any() else None
    seconds = time.time() - start
    print(f"seed {seed}: {seconds:.1f} s of computation, {1000 * seconds / DECISIONS:.0f} ms per decision; pole "
          + (f"first upright at {WM_DT * np.argmax(up):.2f} s" if up.any() else "never upright")
          + f", upright for {100 * up[-100:].mean():.0f}% of the last 2 s;\n        cart leaves the picture "
          + "(|p| > 3 m) at " + (f"{WM_DT * left:.2f} s" if left is not None else "never")
          + f", ends at p = {X[-1, 0]:+.1f} m")
"""))

CELLS.append(code(r"""
X, reward_head, seen, drawn = wm_latent_runs[0]
t_dec = 0.08 * np.arange(len(reward_head))
fig, ax = plt.subplots(figsize=(8, 3.2))
ax.plot(WM_DT * np.arange(len(X)), np.cos(X[:, 1]), color=INK, lw=1.5, label="true cos θ")
ax.plot(t_dec, reward_head, "o-", ms=3, color=PALETTE[6], label="reward head: cos θ as the model reads it")
outside = np.abs(X[:, 0]) > 3.0
ax.fill_between(WM_DT * np.arange(len(X)), -1.1, 1.1, where=outside, color=PALETTE[7], alpha=0.12, lw=0,
                label="cart outside the picture")
ax.set_ylim(-1.1, 1.1)
finish(ax, "Acting in imagination, seed 0 (1 = upright, -1 = hanging)", "time (s)", None, legend=False)
ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0))
plt.show()

def side_by_side(seen, drawn):
    fig, (a, b) = plt.subplots(1, 2, figsize=(4.8, 2.6))
    ims = [a.imshow(seen[0], cmap="gray", vmin=0, vmax=1), b.imshow(drawn[0], cmap="gray", vmin=0, vmax=1)]
    a.set_title("what the camera sees", fontsize=9); b.set_title("what the latent state draws", fontsize=9)
    for ax in (a, b):
        ax.set_xticks([]); ax.set_yticks([])
    clock = fig.text(0.02, 0.02, "", fontsize=8)
    frames = []
    for k in range(len(seen)):
        ims[0].set_data(seen[k]); ims[1].set_data(drawn[k]); clock.set_text(f"t = {0.08 * k:.2f} s")
        frames.append(fig_to_frame(fig))
    plt.close(fig)
    return frames

show_video(side_by_side(seen, drawn), fps=12, width=480)
torch.set_num_threads(WM_THREADS)                                               # this Part's last cell: as before
"""))

CELLS.append(md(r"""
**What to notice**

* The planner, which only ever sees pictures and a 32-number latent, swings the pole up in two of the three runs
  (the printed lines), and fast: each decision takes milliseconds to tens of milliseconds (printed), because
  nothing is decoded during planning.
* None of the runs holds the pole, and in every run the cart leaves the picture within a few seconds. The reward
  head knows only $\cos\theta$; the cart's position is worth nothing to it, so the planner pushes as hard as it
  likes. And the model was trained on data where a spring kept the cart near the centre, so it has never seen the
  cart leave. In the plot, the reward head follows the true $\cos\theta$ while the cart is in view and loses it
  once the cart has gone (the shaded stretch): with no cart in the picture, the latent state no longer means
  anything, as the clip shows.
* Both failures are lessons that carry to the large systems: **a world model knows only what its data showed it,
  and a planner optimises exactly the reward it is given, not the one you meant.** TD-MPC and Dreamer add what this
  demonstration lacks: a value function for the long term, training data that the acting policy itself collects
  (so the model sees where the planner goes), and rewards that encode the whole task.
"""))

# ------------------------------------------------------------------------------------------------------ 20.9
CELLS.append(md(r"""
## 20.9 The landscape

Written in November 2026; the field moves fast, so treat this as a map of ideas with dates, not a ranking. Each
entry was checked against the paper's own page (arXiv) or, for Genie 3, the announcement.

| Year | System | What it is | What it is used for in robotics |
|---|---|---|---|
| 2018 | World Models (Ha and Schmidhuber) | A variational autoencoder for frames, a recurrent network for their dynamics, a small controller on top; for the video game the controller was trained entirely inside the "dream" | The idea and the name; shown on simulated car racing and a video game |
| 2018 | PETS (Chua et al.) | An ensemble of probabilistic dynamics networks and sampling-based MPC through it | Control of simulated robots as good as model-free methods' with far fewer samples ("in a handful of trials", its title says); the loop of 20.6 is in its style |
| 2019 | Dreamer (Hafner et al.) | A latent model from pixels, an actor-critic trained only on imagined latent rollouts | Continuous control from images |
| 2022 | DayDreamer (Wu et al.) | Dreamer run directly on real robots, learning online without a simulator | A quadruped learning to roll over, stand and walk; two arms picking from camera images; a wheeled robot navigating |
| 2022 | TD-MPC (Hansen et al.) | A latent model trained without a decoder, MPPI-style planning in latent space, a learned value as terminal cost | Continuous control from states and images |
| 2023 | DreamerV3 (Hafner et al.) | Dreamer with one fixed set of hyperparameters across very different domains | A general-purpose model-based learner |
| 2023 | TD-MPC2 (Hansen, Su, Wang) | TD-MPC scaled up: one agent across many tasks and embodiments | Multi-task continuous control |
| 2025 | Cosmos (NVIDIA; Agarwal et al.) | Pretrained video "world foundation models" that developers fine-tune | Fine-tuned in the paper for robotic manipulation and autonomous driving; proposed for generating synthetic training data, evaluating policies and simulating futures |
| 2025 | V-JEPA 2 (Assran et al.) | A video model trained without labels to predict in a latent space; an action-conditioned version, V-JEPA 2-AC | Planning pick-and-place on Franka arms towards an image of the goal, post-trained on unlabelled robot video, with no data from the labs it was deployed in |
| 2025 | Genie 3 (Google DeepMind) | A model that generates interactive worlds from a text prompt, navigable in real time | A place to train and test embodied agents (DeepMind's SIMA agent acted inside its worlds) |

Three threads run through the table. **Where the model is used**: inside a planner (PETS, TD-MPC, V-JEPA 2-AC), or
as a training ground for a policy (World Models, Dreamer, Genie 3's agents). **What the model predicts**: the next
state, a latent that must reconstruct pixels (Dreamer), or a latent that only has to be predictable and useful
(TD-MPC, V-JEPA 2), which spends no capacity on drawing details nobody needs. And **scale**: the newest models are
pretrained on large amounts of video before seeing any robot data, the same move that made vision-language-action
models work in Part 19, so that a robot starts from a model of the world instead of from nothing.
"""))

# ------------------------------------------------------------------------------------------------------ real robot
CELLS.append(md(r"""
## On a real robot

> **Explore safely.** The model-based loop drove the cart tens of metres while it learned. A real robot has end
> stops, joint limits and people nearby. Real model-based learning runs inside a safety layer: limits on the
> actions, a constraint in the planner's cost, a supervisor that stops the episode, and the uncertainty penalty of
> 20.5 to keep early plans where the model has data.
>
> **The state is not measured.** Here `wm_cartpole_step` returned the exact state. A real robot measures some of it
> with noise and delay (Part 11's estimators), and a learned model then has to predict from a history of
> observations, which is what the latent model of 20.7 does with its two frames.
>
> **Learn the correction, not the whole model.** Often you can derive most of the physics (Part 5) and learn only
> what the equations miss: friction, a cable's drag, a motor's lag. A residual model, `x' = f_derived(x, u) +
> g_learned(x, u)`, needs far less data than learning everything, and fails gracefully where it has none. Part 15's
> system identification is the parametric version of the same idea: fit the few physical constants instead.
>
> **Compute budget.** MPPI through five networks took tens of milliseconds per decision on a CPU (20.4). On a robot
> that runs a control loop at hundreds of hertz, the planner runs slower on its own processor and a fast feedback
> controller (Part 6's PD) tracks its plan in between. A GPU helps when the batch is large; for this Part's small
> networks it did not, because each imagined step is a separate small call.
"""))

# ------------------------------------------------------------------------------------------------------ takeaways
CELLS.append(md(r"""
## Takeaways

* A **world model** is a model of the dynamics learned from data: regress the change of the state on the state and
  the action. One-step accuracy is easy; what matters for planning is the error at the planner's horizon, which
  grows much faster than the number of steps because the model is fed its own predictions.
* An **ensemble's disagreement** says where the data are thin. It ranks regions, it is not a calibrated error bar,
  and it cannot see a change in the world, because it depends on the inputs only.
* **Planning through a learned model** works with any planner (here Part 9's MPPI, unchanged). A planner exploits
  the model's errors; a penalty on disagreement keeps it where the model is trustworthy.
* **Learning while acting** swung the cart-pole up after 400 to 800 real steps, about three orders of magnitude
  fewer than PPO, on an easier version of the task (no rail, and only a small cost on the cart's position: in three
  of five runs the cart went past where PPO's rail would have stopped it). It paid with tens of milliseconds of
  computation per decision. A model turns interactions into computation.
* **From pixels**, a latent model imagines the cart-pole's future frames, blurred, and on average close to the right
  angle for about a second before it drifts; a planner can act in its latent space. It knows only what its data showed it, and optimises only the reward it is
  given.

The cart-pole has now been solved five ways: LQR and iLQR (Part 8), MPPI on the true model (Part 9), PPO (Part 14)
and MPPI on a learned model (this Part). Part 22 puts them side by side.

**Next: Part 21, humanoids and whole-body control.** From a cart and a pole to a body with legs: balance as an
inverted pendulum over a foot, walking as a plan for where to put the feet, and learned controllers that track
human motion.
"""))
