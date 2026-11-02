"""Part 9 · MPC and MPPI.  Re-planning at every step: iLQR in a receding-horizon loop, then planners that only
need to simulate (random shooting, CEM, MPPI), on the cart-pole and on an arm reaching round an obstacle."""
from common import md, code, src, video, quiz_cells, exercise_cells

PART = 9
CELLS = []

# ------------------------------------------------------------------------------------------------------ header
CELLS.append(md(r"""
---
# Part 9 · MPC and MPPI

Part 8 ended with a plan: a list of forces, found by iLQR, that swings the cart-pole from hanging to upright.
The plan is correct for the model it was computed with. A real cart-pole is not that model. Somebody bumps the
cart, the pole is a little heavier than the number in the file, a wheel sticks. **What happens to a plan when the
world disagrees with it?**

This Part answers with one idea, used by nearly every robot that plans: do not trust a plan for longer than one
step. Plan a short way ahead, apply the first control, look at where you really are, and plan again. That is
**model-predictive control (MPC)**. Because the plan is thrown away after one step, it does not need to be
perfect, and that opens the door to very simple planners that only *try things in simulation*: random shooting,
the cross-entropy method, and **MPPI**, which runs on real off-road vehicles and legged robots. In the loop of
Part 1 this Part lights the same two boxes as Part 8, *plan* and *control*, and joins them: the controller is a
planner, run again at every step.

**What you build**

* An open-loop plan failing under a small push, and the same plan surviving once it is re-computed in a loop.
* The receding-horizon loop itself: four lines that turn any planner into a feedback controller.
* Three planners that never take a derivative: random shooting, CEM and MPPI, each a few lines of NumPy.
* MPPI swinging the cart-pole up, holding it, and recovering from a push; and what its three knobs
  (temperature, number of samples, horizon) do.
* A task that gradient-based planners cannot do: an arm reaching round an obstacle, with "did it collide?" in
  the cost.

**Notation.** As in Part 8: the state of the cart-pole is $x = [p,\ \theta,\ \dot p,\ \dot\theta]$ with
$\theta = 0$ upright and $\theta = \pi$ hanging down, the control $u$ is the horizontal force on the cart in
newtons, and time advances in steps of $\Delta t = 0.02$ s. A **plan** is a sequence of controls
$U = (u_0, \dots, u_{H-1})$, stored as an array of shape `(H, m)` (here $m = 1$); $H$ is the **horizon**.
$J(U)$ is the cost of the trajectory that $U$ produces. A batch of $N$ plans has shape `(N, H, m)`: in this Part
$H$ counts the steps of a plan and $N$ counts plans (Part 8, and the docstring of `rollout`, wrote $N$ for the
number of steps).
"""))

CELLS.append(video(9))

# ------------------------------------------------------------------------------------------------------ 9.1
CELLS.append(md(r"""
## 9.1 An open-loop plan meets a push

First the pieces. The whole Part talks to the cart-pole through **one function**, `cartpole_step`: give it a
state and a control, and it returns the state one time step later. It also accepts a *batch*: `N` states and `N`
controls in, `N` next states out, computed together by NumPy. Every planner below needs nothing else from the
robot. (Remember this signature. In Part 20 the same planners run on a neural network with exactly this
signature, in place of the equations of motion.)

The second function is the **world**. Here it is the same cart-pole, except that somebody pushes the cart with a
constant force for 0.2 s, starting 0.8 s into the motion. The planners never see this function; only the
simulation loop calls it.
"""))

CELLS.append(code(r"""
from r101.dynamics import CartPoleParams, cartpole_dynamics
from r101.optimal import discretize, linearize, lqr_infinite, rollout, quadratic_cost, state_error, ilqr

# Part 8's TIME_STEP and FORCE_LIMIT under the shorter names that this Part's formulas use
# (`cartpole_step` below is Part 8's `cartpole`)
DT, U_MAX = 0.02, 20.0                               # time step (s) and the largest force the motor can apply (N)
_rk4 = discretize(cartpole_dynamics, DT)             # one RK4 step of the cart-pole (Part 5)

def cartpole_step(X, U):
    '''The model. States X (..., 4) and controls U (..., 1) -> the states one time step later, (..., 4).'''
    return _rk4(X, U[..., 0])

def pushed_world(force, start=40, steps=10):
    '''The real system: the same cart-pole, plus a push of `force` newtons on the cart during `steps` time steps.'''
    def world(x, u, t):
        return cartpole_step(x, u + (force if start <= t < start + steps else 0.0))
    return world

X_HANG, GOAL = np.array([0.0, np.pi, 0.0, 0.0]), np.zeros(4)
batch = cartpole_step(np.tile(X_HANG, (3, 1)), np.array([[0.0], [5.0], [-5.0]]))
print("one state  ->", cartpole_step(X_HANG, np.array([5.0])).round(4))
print("three states, three forces (0, +5, -5 N) -> shape", batch.shape)
print((batch + 0.0).round(4))
"""))

CELLS.append(md(r"""
Now the plan. As in Part 8, iLQR finds the forces for a swing-up, here in 2 seconds (100 steps). Its cost is small
along the way and large at the end: "be upright and still at $t = 2$ s, and do not waste force getting there".

The plan is computed again here, so that this Part runs on its own, and iLQR starts from a small random first
guess instead of Part 8's "do nothing". iLQR is a local method, and from another first guess it may settle on
another swing-up: Part 8's plan ended at $\theta = 6.275$, near $2\pi$, so it swung the pole up counter-clockwise.
Compare the final angle printed below.
"""))

CELLS.append(code(r"""
H_PLAN = 100
Q_plan, R_plan, Qf_plan = np.diag([0.1, 0.1, 0.01, 0.01]), np.array([[0.01]]), np.diag([100.0, 500.0, 10.0, 10.0])
U_init = 0.1 * np.random.default_rng(0).normal(size=(H_PLAN, 1))
X_plan, U_plan, info_plan = ilqr(cartpole_step, X_HANG, U_init, Q_plan, R_plan, Qf_plan, GOAL, angle_indices=(1,),
                                 iters=scaled(200, 8), u_limit=U_MAX)
K_plan = info_plan["K"]                              # iLQR's feedback gains along the plan (used below)
print(f"iLQR: {len(info_plan['costs']) - 1} iterations, converged: {info_plan['converged']}")
print("planned final state [p, theta, p_dot, theta_dot]:", (X_plan[-1] + 0.0).round(3))
print(f"largest planned force: {np.abs(U_plan).max():.1f} N")
"""))

CELLS.append(md(r"""
This plan ends near $\theta = 0$ (the printed final state), not near $2\pi$: it swings the pole up the other way,
clockwise. Both end upright.

Play the plan back on the world, for 3 seconds, with two controllers:

* **Open loop.** Apply $u_t$ from the plan and never look at the state. When the plan runs out, apply nothing.
* **The plan with local feedback**, which is where Part 8 ended. iLQR returns more than forces: its backward
  pass also produces gains $K_t$, and $u_t = \bar u_t + K_t\,(x_t - \bar x_t)$ steers back towards the planned
  trajectory $\bar x_t$. When the plan runs out, an LQR controller for the upright position takes over and
  holds the pole ("swing up with iLQR, catch with LQR"). This is feedback, but only *around the old plan*.

`angle_from_upright` is $|\theta|$ after wrapping to $[-\pi, \pi)$: 0 is upright, $\pi \approx 3.14$ is hanging.
"""))

CELLS.append(code(r"""
Q_mpc, R_mpc, Qf_mpc = np.diag([1.0, 10.0, 0.1, 0.1]), np.array([[0.01]]), np.diag([10.0, 100.0, 1.0, 1.0])
K_hold, _ = lqr_infinite(*linearize(cartpole_step, GOAL, np.zeros(1)), Q_mpc, R_mpc)    # LQR about upright (Part 8)
STEPS_91 = 150                                       # 3 s: the 2 s of the plan, then 1 s of holding

def angle_from_upright(X):
    return np.abs(wrap_angle(np.asarray(X)[..., 1]))

def play_plan(world, feedback, steps=STEPS_91):
    '''Apply the iLQR plan to `world`. With `feedback`: iLQR's gains along the plan, then the LQR catch.'''
    x, xs = X_HANG.copy(), [X_HANG]
    for t in range(steps):
        if t < H_PLAN:
            u = U_plan[t] + (K_plan[t] @ state_error(x, X_plan[t], angle_indices=(1,)) if feedback else 0.0)
        else:
            u = -K_hold @ state_error(x, GOAL, angle_indices=(1,)) if feedback else np.zeros(1)
        x = world(x, np.clip(u, -U_MAX, U_MAX), t)
        xs.append(x)
    return np.array(xs)

runs_91 = {"open loop, no push": play_plan(pushed_world(0.0), feedback=False),
           "open loop, 2 N push": play_plan(pushed_world(2.0), feedback=False),
           "plan + feedback, 2 N push": play_plan(pushed_world(2.0), feedback=True),
           "plan + feedback, 20 N push": play_plan(pushed_world(20.0), feedback=True)}

fig, ax = plt.subplots(figsize=(8.5, 3.6))
ax.axvspan(40 * DT, 50 * DT, color=GRID, label="push")
ax.axvline(H_PLAN * DT, color=MUTED, ls=":", label="the plan ends")
for (name, X), style in zip(runs_91.items(), ["-", "-", "--", "--"]):
    ax.plot(DT * np.arange(len(X)), angle_from_upright(X), style, label=name)
    print(f"{name:27s} angle from upright when the plan ends: {angle_from_upright(X[H_PLAN]):.2f} rad,"
          f"  largest in the last 0.5 s: {angle_from_upright(X[-25:]).max():.2f} rad")
finish(ax, "The same plan, played back four ways", "time (s)", "angle from upright (rad)", legend=False)
ax.legend(loc="center left", bbox_to_anchor=(1.0, 0.5))
plt.tight_layout(); plt.show()
"""))

CELLS.append(code(r"""
print("plan + feedback over 6 s, against pushes of different sizes (largest angle from upright in the last second):")
for force in [5.0, 10.0, 20.0, 30.0, 40.0, -20.0, -40.0]:
    late = angle_from_upright(play_plan(pushed_world(force), feedback=True, steps=300)[-50:]).max()
    print(f"   push {force:+5.0f} N: {late:.2f} rad   {'holds the pole' if late < 0.1 else 'has lost the pole'}")
"""))

CELLS.append(md(r"""
**What to notice**

* Without a push the open-loop plan arrives upright: the model and the world agree, so the prediction is exact.
  (It then falls, because nothing holds it; an open-loop plan has nothing to say after its last step.)
* A push of 2 N for 0.2 s is a nudge (the motor itself uses up to about 12 N in this plan). The open-loop
  playback does not notice it, keeps applying forces that were right for a trajectory it is no longer on, and
  misses: read its angle at the end of the plan. The balancing point is unstable, so a small error grows.
* The plan with feedback shrugs off the 2 N push, and the table says it copes with 5 and 10 N as well. Local
  feedback around a plan is a strong tool, and it costs almost nothing at run time.
* Against 20 N it loses the pole. The gains come from a linearisation along the planned trajectory, and the
  push throws the system so far from that trajectory that the linearisation, and the old plan itself, no longer
  describe what to do. At the end of the plan the system, pole and cart together, is not where the LQR catch
  needs it to be.
* The table does not show a clean threshold: read the rows for the larger pushes one by one. Once the system
  is far from the plan, whether the old plan still happens to work is luck. Steering back to the old
  trajectory is the wrong goal by then. What is needed is a *new plan from the new state*.
"""))

# ------------------------------------------------------------------------------------------------------ 9.2
CELLS.append(md(r"""
## 9.2 Receding-horizon control: plan, act, plan again

The fix is almost embarrassingly direct. At every time step:

1. **Measure** the state the system is really in.
2. **Plan** from that state over the next $H$ steps, using the model.
3. **Apply the first control** of the plan, and discard the rest.

Then repeat. The window of $H$ steps slides forward with time, which gives the method its other name,
**receding-horizon control**. Each plan is open loop, yet the controller as a whole is closed loop: the measured
state enters at step 1, so a push changes the very next plan.

Three practical points decide whether this works.

**The cost must make sense on a sliding window.** The plan of 9.1 put nearly all its cost at the end, "be
upright at $t = 2$ s". A sliding window has no such deadline: its end is always $H$ steps away. So the MPC cost
penalises the distance from the goal at *every* step (a larger running cost $Q$), with a moderate final term.

**The planner gets little time, so it is warm-started.** Planning from scratch at every step would be far too
slow. But the plan from one step ago is almost the answer: its first control has been used, and the remaining
$H - 1$ controls are still a good plan for the window that is now one step further on. So *shift* the old plan
forward by one step, fill the gap at the far end with something reasonable, and let the planner improve it
with a single iteration.

**Re-planning takes time too.** If one planning step costs more than one control period, re-plan every $k$-th
step and use the next $k$ controls of the plan in between. Then the plan must be shifted by $k$.
"""))

CELLS.append(md(r"""
Here is the loop, written once and used for every controller in this Part. `plan` is any function from
(measured state, warm start) to a plan; `world` is the system the controls are applied to. The shift is the
loop's last line: it drops the control just applied and repeats the last control at the far end, once per control
step, so with `replan_every = k` the next planning call receives the plan shifted by $k$. (Repeating the last
control is one choice for the far end; zeros are another. It matters little, because the planner revises that
entry $H$ times before it is used.)
"""))

CELLS.append(code(r"""
def run_mpc(plan, world, x0, U0, steps, replan_every=1):
    '''Receding-horizon control. plan(x, U_warm) -> U (H, m). Returns the states (steps + 1, n) and controls (steps, m).'''
    x, U = np.array(x0, dtype=float), np.array(U0, dtype=float)
    xs, us = [x], []
    for t in range(steps):
        if t % replan_every == 0:
            U = plan(x, U)                           # 1 and 2: plan from the state we measure now
        x = world(x, U[0], t)                        # 3: apply the first control only; the world may disagree
        xs.append(x); us.append(U[0])
        U = np.vstack([U[1:], U[-1:]])               # shift the rest by one step: the warm start for next time
    return np.array(xs), np.array(us)
"""))

CELLS.append(md(r"""
The first planner to go into the loop is the one you already have. `ilqr_plan` runs **one** iLQR iteration from
the measured state, warm-started from the shifted plan, over a window of 40 steps (0.8 s), with the running
cost `Q_mpc`, `R_mpc`, `Qf_mpc` defined in 9.1 (the LQR catch used the same weights). One iteration of iLQR in
NumPy is slow for a 20 ms control period, so this controller re-plans every third step. The first warm start is
the beginning of the plan from 9.1.
"""))

CELLS.append(code(r"""
H_ILQR = 40

def ilqr_plan(x, U_warm):
    return ilqr(cartpole_step, x, U_warm, Q_mpc, R_mpc, Qf_mpc, GOAL, angle_indices=(1,), iters=1, u_limit=U_MAX)[1]

X_mpc, U_mpc = run_mpc(ilqr_plan, pushed_world(20.0), X_HANG, U_plan[:H_ILQR], scaled(STEPS_91, 60), replan_every=3)
X_gains = runs_91["plan + feedback, 20 N push"]

fig, ax = plt.subplots(figsize=(8.5, 3.6))
ax.axvspan(40 * DT, 50 * DT, color=GRID, label="20 N push")
ax.plot(DT * np.arange(len(X_gains)), angle_from_upright(X_gains), "--", color=PALETTE[3], label="plan + feedback (9.1)")
ax.plot(DT * np.arange(len(X_mpc)), angle_from_upright(X_mpc), color=PALETTE[2], label="iLQR in the MPC loop")
finish(ax, "Re-planning recovers from the push that broke the plan", "time (s)", "angle from upright (rad)", legend=False)
ax.legend(loc="center left", bbox_to_anchor=(1.0, 0.5))
plt.tight_layout(); plt.show()
print(f"MPC: largest angle from upright in the last 0.5 s: {angle_from_upright(X_mpc[-25:]).max():.3f} rad")
print(f"MPC: largest force used: {np.abs(U_mpc).max():.1f} N (limit {U_MAX:.0f} N)")
"""))

CELLS.append(md(r"""
To see the difference rather than read it off a curve, here are both controllers under the same 20 N push. The
cart is the box, the pole's point mass is the dot, and the arrow appears while the push is on. Each view follows
its cart, so watch the tick labels to see how far the cart travels.
"""))

CELLS.append(code(r"""
def cartpole_clip(runs, titles, push=(40, 50), every=2, l=CartPoleParams().l):
    '''Frames of several cart-pole runs side by side, 480 pixels wide in all (the width the notebook shows them at);
    each view follows its cart. A run is an array of states (T + 1, 4).'''
    fig, axes = plt.subplots(1, len(runs), figsize=(4.8, 3.3 if len(runs) == 1 else 2.4), dpi=100, squeeze=False)
    artists = []
    for ax, title in zip(axes[0], titles):
        ax.set(ylim=(-0.75, 0.75), aspect="equal", yticks=[])
        ax.set_xlabel("cart position (m)", fontsize=10)
        ax.xaxis.set_major_locator(plt.MultipleLocator(1.0))            # a label every metre, large enough to read
        ax.tick_params(labelsize=10, labelcolor=INK2)
        ax.set_title(title, fontsize=10); ax.grid(False)
        ax.axhline(0, color=MUTED, lw=1)
        cart, = ax.plot([], [], "s", color=INK2, ms=11)
        pole, = ax.plot([], [], "-", color=PALETTE[0], lw=2.5)
        bob, = ax.plot([], [], "o", color=PALETTE[0], ms=7)
        shove = ax.annotate("", xy=(0, 0), xytext=(0, 0), arrowprops=dict(arrowstyle="->", color=PALETTE[7], lw=2.5))
        artists.append((ax, cart, pole, bob, shove))
    # Panels side by side are laid out at the views the frames show: laid out at the default view, these equal-aspect
    # panels overlap once their views widen. w_pad leaves room between them for their tick labels.
    if len(runs) > 1:
        for ax, X in zip(axes[0], runs):
            ax.set_xlim(X[0, 0] - 1.3, X[0, 0] + 1.3)
    fig.tight_layout(w_pad=2.0)
    frames = []
    for t in range(0, max(len(X) for X in runs), every):
        for X, (ax, cart, pole, bob, shove) in zip(runs, artists):
            p, theta = X[min(t, len(X) - 1), :2]
            ax.set_xlim(p - 1.3, p + 1.3)                                # the view moves with the cart; the ticks show it
            tip = (p - l * np.sin(theta), l * np.cos(theta))             # the point mass (Part 5's convention)
            cart.set_data([p], [0]); pole.set_data([p, tip[0]], [0, tip[1]]); bob.set_data([tip[0]], [tip[1]])
            shove.set_visible(push[0] <= t < push[1] and t < len(X))
            shove.set_position((p - 0.75, 0.0))                          # the arrow's tail ...
            shove.xy = (p - 0.12, 0.0)                                   # ... and its head, at the cart
        frames.append(fig_to_frame(fig))
    plt.close(fig)
    return frames

show_video(cartpole_clip([X_gains, X_mpc], ["plan + feedback", "iLQR in the MPC loop"], every=3), fps=16, width=480)
"""))

CELLS.append(md(r"""
**What to notice**

* The two controllers differ from the start: they minimise different costs, and the MPC cost, which charges for
  every step spent away from upright, brings the pole up sooner. So the push catches them in different states.
* What matters is what each does afterwards. The tracking controller steers back towards a trajectory that is
  out of reach, arrives at the end of the plan in the wrong state, and loses the pole. The MPC controller has
  no trajectory to get back onto: its next plan starts from wherever the push left the system. Follow its curve
  after the push: the pole is knocked away from upright, and brought back.
* Nothing in `run_mpc` knows about pushes. The disturbance is handled by step 1, measuring, and by nothing else.
* There is no hand-over from a swing-up controller to a balancing controller. A plan has an end; a sliding
  window does not. The same loop that swings the pole up also holds it there, with the same cost.
* The price is computation: a planning call every few control steps (every third step here; the planners below
  plan at every step), for ever. The rest of this Part is about planners cheap and simple enough to pay it.
"""))

CELLS += quiz_cells("9.1",
    "A team wants to save time in its MPC loop. At each step the planner now starts from the state that the "
    "previous plan predicted for this moment, not from the measured state. Everything else stays the same. "
    "What have they built?",
    ["An open-loop controller: no measurement ever reaches the commands, so a push is never corrected",
     "A slower feedback controller: disturbances are still corrected, but one planning step later than before",
     "The same controller: a warm start from the shifted plan already assumes the predicted state, so nothing changes",
     "A more robust controller: predicted states carry no sensor noise, so the plans stop chasing measurement errors"],
    "A",
    "Each MPC plan is open loop; the loop is closed only because every plan starts from the measured state. Start "
    "from the predicted state and the chain of plans is one long open-loop plan computed in instalments: a push "
    "changes the real state, but nothing that the planner reads. It is not merely delayed, because the measurement "
    "never enters at all. The warm start is a different thing: it is an initial guess for the controls, and the "
    "planner still rolls it out from the measured state. And while predictions are indeed free of sensor noise, "
    "they are also free of information; handling noisy measurements is the job of a state estimator (Part 11), "
    "not a reason to stop measuring.")

# ------------------------------------------------------------------------------------------------------ 9.3
CELLS.append(md(r"""
## 9.3 Planning without gradients: random shooting

iLQR needs the derivatives of the dynamics and a cost it can expand to second order. Plenty of robot problems
offer neither: a simulator with contacts, a cost with "did it collide?" in it, a neural network as the model.
What every one of them does offer is the function from 9.1: put a state and a control in, get the next state.

So here is the simplest planner there is. **Guess** $N$ plans at random, **simulate** all of them from the
current state, **score** each with the cost, and **keep the best**. It is called random shooting.

It needs no derivative and makes no assumption about the cost. It is also made for batching: the $N$ rollouts
are independent, so they advance together, one call of the batched step function per time step. The code below
calls `rollout`, which you met in Part 8; given a batch of $N$ plans of $H$ steps, `(N, H, m)`, it returns all
the trajectories, `(N, H + 1, n)`.
"""))

CELLS.append(src("optimal", "random_shooting"))

CELLS.append(md(r"""
Try it once, from the hanging state, over 1 second (50 steps), with the MPC cost of 9.2 and forces drawn with a
standard deviation of 8 N.
"""))

CELLS.append(code(r"""
from r101.optimal import random_shooting, cem, mppi, mppi_weights

H = 50                                               # planning horizon of the sampling planners: 50 steps = 1 s

def swingup_cost(X, U):
    '''Cost of a batch of trajectories X (N, H + 1, 4) under controls U (N, H, 1): one number per trajectory.'''
    return quadratic_cost(X, U, Q_mpc, R_mpc, Qf_mpc, GOAL, angle_indices=(1,))

N_SHOOT = scaled(2048, 256)
U_best, info_rs = random_shooting(cartpole_step, swingup_cost, X_HANG, H, N_SHOOT, 8.0, np.random.default_rng(0),
                                  u_limit=U_MAX)
cost_idle = swingup_cost(rollout(cartpole_step, X_HANG, np.zeros((1, H, 1))), np.zeros((1, H, 1)))[0]
best = np.argmin(info_rs["costs"])

fig, (left, right) = plt.subplots(1, 2, figsize=(10, 3.4))
left.hist(info_rs["costs"], bins=40, color=PALETTE[0])
left.axvline(cost_idle, color=INK2, ls="--", label="doing nothing")
left.axvline(info_rs["costs"][best], color=PALETTE[7], label="best sample")
finish(left, f"Costs of {N_SHOOT} random plans", "cost J", "number of plans")
right.plot(DT * np.arange(H + 1), angle_from_upright(info_rs["X"][::16]).T, color=MUTED, lw=0.6, alpha=0.5)
right.plot(DT * np.arange(H + 1), angle_from_upright(info_rs["X"][best]), color=PALETTE[7], label="best sample")
finish(right, "Where the pole goes (every 16th plan)", "time (s)", "angle from upright (rad)")
plt.tight_layout(); plt.show()
print(f"doing nothing: J = {cost_idle:.0f}    median sample: J = {np.median(info_rs['costs']):.0f}    "
      f"best sample: J = {info_rs['costs'][best]:.0f}")
print(f"the best sample's closest approach to upright: {angle_from_upright(info_rs['X'][best]).min():.2f} rad")
"""))

CELLS.append(md(r"""
**What to notice**

* Nearly every random plan beats doing nothing (the dashed line), which shows how low that bar is: any shaking
  of the cart moves the pole off the bottom for a while. But the plans are all much alike. The histogram is a
  narrow bump, and in the right panel almost every pole stays within a radian of hanging. A plan is 50 numbers,
  and a random point in a 50-dimensional space is almost never a *good* plan: random forces cancel each other
  where a swing-up needs them to add up, in rhythm with the pole.
* The best of the samples stands apart from the bump, and its pole climbs part of the way. Read its closest
  approach to upright from the printed line: it is the start of a swing-up, not a swing-up.
* Nothing is learned from the samples that were thrown away. The second-best plan, which probably resembles the
  best one, is ignored.

One shot of random shooting is a weak planner. But MPC does not need a strong planner: it needs a *useful first
control*, again and again. Put the same function into the loop of 9.2, with fewer samples to keep it fast:
"""))

CELLS.append(code(r"""
rng = np.random.default_rng(0)

def shooting_plan(x, U_warm):                        # random shooting has no use for a warm start: it guesses afresh
    return random_shooting(cartpole_step, swingup_cost, x, H, scaled(256, 64), 8.0, rng, u_limit=U_MAX)[0]

X_shoot, U_shoot = run_mpc(shooting_plan, pushed_world(0.0), X_HANG, np.zeros((H, 1)), scaled(200, 125))   # 4 s

def report(name, X, U, hold=slice(100, 160)):
    '''When the pole first comes within 0.2 rad of upright, and how it is held between 2.0 s and 3.2 s.'''
    up = angle_from_upright(X) < 0.2
    first = f"{DT * np.argmax(up):.2f} s" if up.any() else "never"
    print(f"{name:18s} near upright after {first:7s}  from 2.0 to 3.2 s: largest angle {angle_from_upright(X[hold]).max():.3f} rad,"
          f" mean |force| {np.abs(U[hold]).mean():.1f} N, mean |change of force per step| {np.abs(np.diff(U[hold], axis=0)).mean():.1f} N")

report("random shooting", X_shoot, U_shoot)
"""))

CELLS.append(md(r"""
In the loop, random shooting gets the pole up, and the printed line says when, and how well it then holds it.
Each plan is poor, but only its first control is used, and the next plan starts from the new state. This is the
main practical lesson of MPC: **re-planning forgives a weak planner.** The remaining weakness is in the last two
numbers. Holding a balanced pole should take almost no force. This controller keeps pushing, and its command
jumps by several newtons from one step to the next, because every step applies the first control of a
different random plan. And it learns nothing: each plan starts from scratch, and every sample but the best is
thrown away. The next two planners *use their samples*, and 9.5 measures what that buys in the loop.
"""))

# ------------------------------------------------------------------------------------------------------ 9.4
CELLS.append(md(r"""
## 9.4 The cross-entropy method: refit the sampling distribution

Random shooting draws every plan from the same distribution, a Gaussian centred on zero force. The
**cross-entropy method (CEM)** turns the one shot into a few rounds, and moves the distribution between rounds:

1. sample $N$ plans from a Gaussian with a mean and a standard deviation *per time step*;
2. simulate and score them;
3. keep the $n_\text{elite}$ cheapest (the **elites**);
4. set the mean and the standard deviation to those of the elites, and go to 1.

The Gaussian drifts towards the region where good plans live, and narrows as the elites agree. If you know
evolution strategies, this is one: a population, selection of the fittest, and a new generation drawn around
them. It is also "fit a distribution to the best samples by maximum likelihood", which is where the name comes
from.
"""))

CELLS.append(src("optimal", "cem"))

CELLS.append(md(r"""
A fair comparison gives both planners the same number of rollouts: one round of random shooting with all of
them, against CEM spending them in 8 rounds.
"""))

CELLS.append(code(r"""
N_CEM, ROUNDS, N_ELITE = scaled(256, 64), 8, scaled(32, 8)
U_cem, info_cem = cem(cartpole_step, swingup_cost, X_HANG, H, N_CEM, N_ELITE, ROUNDS, 8.0, np.random.default_rng(0),
                      u_limit=U_MAX)
X_cem = rollout(cartpole_step, X_HANG, U_cem)

fig, (left, right) = plt.subplots(1, 2, figsize=(10, 3.4))
left.plot(np.arange(1, ROUNDS + 1) * N_CEM, info_cem["costs"], "o-", label="CEM, best plan so far")
left.axhline(info_rs["costs"][best], color=PALETTE[7], ls="--", label=f"random shooting, best of {N_SHOOT}")
finish(left, "Cost against the number of rollouts used", "rollouts", "cost J")
right.fill_between(DT * np.arange(H), (info_cem["mean"] - info_cem["std"])[:, 0], (info_cem["mean"] + info_cem["std"])[:, 0],
                   color=PALETTE[0], alpha=0.25, label="mean ± std after the last round")
right.plot(DT * np.arange(H), info_cem["mean"][:, 0], label="mean")
right.axhline(8.0, color=MUTED, ls=":"); right.axhline(-8.0, color=MUTED, ls=":", label="± std of the first round")
finish(right, "The sampling distribution CEM ends with", "time in the plan (s)", "force (N)")
plt.tight_layout(); plt.show()
print(f"rollouts used: random shooting {N_SHOOT}, CEM {ROUNDS * N_CEM}")
print(f"best cost: random shooting {info_rs['costs'][best]:.0f}, CEM {info_cem['costs'][-1]:.0f}")
print(f"closest approach to upright: random shooting {angle_from_upright(info_rs['X'][best]).min():.2f} rad, "
      f"CEM {angle_from_upright(X_cem).min():.2f} rad")
print(f"mean std of the sampling distribution: first round 8.00 N, last round {info_cem['std'].mean():.2f} N")
"""))

CELLS.append(md(r"""
**What to notice**

* With the same budget of rollouts CEM reaches a lower cost than random shooting: compare the two numbers in
  the "best cost" line, and the two closest approaches to upright. Each round samples where the previous round
  found its best plans.
* The right panel shows what CEM has learned: a *shape* for the force over time (pull one way, then push the
  other), with a band narrower than the ± 8 N it started from; the last printed line gives the average width.
  That narrowing is also the method's weak point. Once the standard deviation has collapsed, CEM cannot explore; if the elites agreed on
  a poor plan, it stays there.
* The selection is all-or-nothing. A plan just inside the elite set counts fully, a plan just outside it counts
  for nothing, and within the elites the best counts no more than the worst. MPPI replaces that hard cut with
  a smooth one.
"""))

# ------------------------------------------------------------------------------------------------------ 9.5
CELLS.append(md(r"""
## 9.5 MPPI: a weighted average of noisy rollouts

**Model-predictive path integral control (MPPI)** keeps one plan, the **nominal plan** $U$, and improves it a
little at every control step:

1. make $N$ noisy copies, $U_k = U + \varepsilon_k$, where each $\varepsilon_k$ is Gaussian noise of standard
   deviation $\sigma$ on every control of the plan (the MPPI papers call the number of copies $K$; this course
   keeps $K$ for feedback gains);
2. simulate all of them and compute their costs $J_k$;
3. give each copy a weight that falls exponentially with its cost,
   $$w_k = \frac{\exp(-J_k / \lambda)}{\sum_j \exp(-J_j / \lambda)};$$
4. move the plan by the weighted average of the noise: $U \leftarrow U + \sum_k w_k\, \varepsilon_k$.

Then apply the first control, shift the plan (9.2), and do it again from the next state. Every sample
contributes, in proportion to how well it did. The **temperature** $\lambda$ sets how sharply the weights
separate good from bad. It has the units of the cost.

**If you come from reinforcement learning, you have seen step 3 before.** With reward in place of cost it reads
$w_k \propto \exp(\text{return}_k / \lambda)$: a softmax over returns, the same weighting as in reward-weighted
regression, REPS, AWR and the E-step of MPO, and the trajectory weighting of maximum-entropy RL ("control as
inference": the optimal distribution over trajectories is the prior times $\exp(-J/\lambda)$). Step 4 is the
matching M-step: the weighted mean of the samples is the maximum-likelihood fit of a Gaussian's mean to the
weighted samples. CEM does the same fit with weights that are 1 for elites and 0 otherwise. So MPPI is one
step of a policy-improvement operator you know, with two differences that define planning. The "policy" is not
a network that maps states to actions; it is a Gaussian over the next $H$ controls *from the current state
only*. And it is not kept: it is improved for one step, used for one control, shifted and improved again.
Nothing is learned that would help in a different state. Section 9.7 comes back to this trade.

Computing the weights is the first exercise of this Part, and the update built on them the second. One detail
matters in practice: costs can be large, and the
exponential of a large negative number underflows to exactly zero in floating point.
"""))

CELLS += exercise_cells("9.1",
    r"""
### Exercise 9.1 · MPPI weights

Implement `my_mppi_weights(costs, lam)`: given the costs $J_k$ of $N$ rollouts (an array of shape `(N,)`) and the
temperature $\lambda > 0$, return the weights $w_k \propto \exp(-J_k/\lambda)$, normalised to sum to 1.

The weights must come out right when the costs are large (say, around a million) and $\lambda$ is small. Ask
yourself what the formula gives when every $\exp(-J_k/\lambda)$ underflows to zero, and which property of the
weights lets you avoid it. (Hint: what happens to $w_k$ if the same constant is added to every cost?)
""",
    r"""
def my_mppi_weights(costs, lam):
    # YOUR CODE HERE
    raise NotImplementedError
""",
    r"""
def _tests(fn):
    def call(costs, lam):
        with np.errstate(all="ignore"):               # a 0/0 inside the learner's code should fail a test, not warn
            got = fn(np.array(costs, dtype=float), lam)
        assert got is not None, "return the weights"
        got = np.asarray(got, dtype=float)
        assert got.shape == (len(costs),), f"return one weight per rollout: shape ({len(costs)},), got {got.shape}"
        return got

    costs = np.array([1.0, 2.0, 4.0])
    w = call(costs, 1.0)
    assert np.all(np.isfinite(w)) and np.all(w >= 0), f"weights must be finite and non-negative, got {w}"
    assert np.isclose(w.sum(), 1.0), f"the weights must sum to 1, they sum to {w.sum():.4f}: divide by their sum"
    assert not (w[0] < w[1] < w[2]), "the most expensive rollout got the largest weight: the exponent needs a minus sign"
    want = np.exp(-costs) / np.exp(-costs).sum()
    assert np.allclose(w, want), f"costs {costs}, lam = 1: expected {want.round(4)}, got {w.round(4)}"

    w_half, want_half = call(costs, 0.5), np.exp(-costs / 0.5) / np.exp(-costs / 0.5).sum()
    assert not np.allclose(w_half, w), "the weights are the same for lam = 0.5 and lam = 1: lam is not used"
    assert not np.allclose(w_half, np.exp(-costs * 0.5) / np.exp(-costs * 0.5).sum()), (
        "the costs are multiplied by lam; they must be divided by it (a small lam makes the weights sharper)")
    assert np.allclose(w_half, want_half), f"costs {costs}, lam = 0.5: expected {want_half.round(4)}, got {w_half.round(4)}"

    big = 1e6 + np.array([0.0, 0.002, 0.004, 1.0])
    w_big = call(big, 1e-3)
    want_big = np.exp(-(big - big.min()) / 1e-3); want_big /= want_big.sum()
    if not np.all(np.isfinite(w_big)):                # an overflow, not an underflow, if [0, 1000] already breaks it
        assert np.all(np.isfinite(call([0.0, 1000.0], 1.0))), (
            "with costs near 1e6 and lam = 0.001 the weights are not finite, and the costs [0, 1000] with lam = 1 break "
            "them too: the exponentials overflowed. Subtracting the largest cost gives the cheapest rollout "
            "exp(+1000) = inf, and inf / inf is NaN. Subtract the smallest cost, not the largest: then every exponent "
            "is at most 0")
    assert np.all(np.isfinite(w_big)), (
        "with costs near 1e6 and lam = 0.001 the weights are not finite: every exp(-J / lam) underflowed to 0, and "
        "0 / 0 is NaN. Adding a constant to all costs does not change the weights, so subtract the smallest cost first")
    assert np.isclose(w_big.sum(), 1.0) and np.allclose(w_big, want_big, atol=1e-9), (
        f"large costs: expected {want_big.round(4)}, got {w_big.round(4)}")

    later = np.array([1000.0, 0.0, 0.0, 0.0, 0.0])    # the cheapest rollouts are not the first one
    w_later = call(later, 1.0)
    assert np.all(np.isfinite(w_later)), (
        "costs [1000, 0, 0, 0, 0], lam = 1: the weights are not finite. The cheap rollouts got exp(+1000), which "
        "overflows: this is what subtracting the first cost does when the first rollout is not the cheapest. "
        "Subtract the smallest cost, wherever it is in the array")
    assert np.allclose(w_later, [0.0, 0.25, 0.25, 0.25, 0.25]), (
        f"costs [1000, 0, 0, 0, 0], lam = 1: expected [0, 0.25, 0.25, 0.25, 0.25], got {w_later.round(4)}")

    spread = np.array([0.0, 2000.0, 2000.0])
    w_spread = call(spread, 1.0)
    assert np.all(np.isfinite(w_spread)), (
        "costs [0, 2000, 2000], lam = 1: the weights are not finite. Some exp(...) overflowed to infinity, which happens "
        "when a shifted cost is far below zero, as with subtracting the mean or the median (the cheapest rollout gets "
        "exp(+1333) or exp(+2000)). Subtract the smallest cost: then every exponent is at most 0")
    assert np.allclose(w_spread, [1.0, 0.0, 0.0]), f"costs [0, 2000, 2000], lam = 1: expected [1, 0, 0], got {w_spread.round(4)}"

    w_hot = call(costs, 1e9)
    assert np.allclose(w_hot, 1 / 3, atol=1e-6), f"with a huge lam all weights should be nearly equal, got {w_hot}"
""",
    r"""
def my_mppi_weights(costs, lam):
    # adding a constant to every cost multiplies all exp(...) by one factor, which the normalisation removes;
    # so subtract the minimum: the best rollout then gets exp(0) = 1 and the sum can never be zero
    w = np.exp(-(costs - costs.min()) / lam)
    return w / w.sum()
""", "my_mppi_weights")

CELLS.append(md(r"""
The package's version adds one safeguard: a rollout whose cost is NaN or infinite (a simulation that blew up)
gets weight zero instead of poisoning the average.
"""))

CELLS.append(src("optimal", "mppi_weights"))

CELLS += exercise_cells("9.2",
    r"""
### Exercise 9.2 · One MPPI update, and the warm start for the next

Steps 3 and 4 of MPPI, then the shift of 9.2, in one function. The rollouts have been simulated already; what is
left is to turn their costs into a better plan, pick the control to apply now, and prepare the next update's
warm start. Implement `my_mppi_step(U_nominal, U_samples, costs, lam)`:

* `U_nominal`: the nominal plan, shape `(H, m)`: `U_nominal[0]` is the control for now, `U_nominal[1]` for the
  next step, and so on;
* `U_samples`: the $N$ noisy copies of it that were rolled out, shape `(N, H, m)`. They were clipped to the
  force limit after the noise was added, so the perturbation that sample $k$ really carries is
  `U_samples[k] - U_nominal`, which can be smaller than the noise that was drawn;
* `costs`: the cost $J_k$ of each sample's rollout, shape `(N,)`;
* `lam`: the temperature $\lambda > 0$, in the units of the cost.

Return the pair `(u_now, U_warm)`:

* `u_now`, shape `(m,)`: the control to apply now, which is the first control of the *updated* plan;
* `U_warm`, shape `(H, m)`: the warm start for the next update, one control step later: the updated plan,
  shifted forward by one step, with its last control repeated at the far end.

You may call `mppi_weights` from the cell above. Return new arrays and leave the inputs unchanged.
""",
    r"""
def my_mppi_step(U_nominal, U_samples, costs, lam):
    # YOUR CODE HERE: return (u_now, U_warm)
    raise NotImplementedError
""",
    r"""
def _tests(fn):
    def call(U_nominal, U_samples, costs, lam):
        before = (U_nominal.copy(), U_samples.copy(), costs.copy())
        with np.errstate(all="ignore"):               # a 0/0 inside the learner's code should fail a test, not warn
            out = fn(U_nominal, U_samples, costs, lam)
        assert out is not None, "return the pair (u_now, U_warm)"
        assert isinstance(out, (tuple, list)) and len(out) == 2, "return two things: u_now, then U_warm"
        u_now, U_warm = (np.asarray(o, dtype=float) for o in out)
        H, m = U_nominal.shape
        assert not (u_now.shape == (H, m) and U_warm.shape == (m,)), "the order is (u_now, U_warm), not (U_warm, u_now)"
        assert u_now.shape == (m,), (f"u_now is one control, shape ({m},), got shape {u_now.shape}"
                                     + (": take U[0], not U[:1]" if u_now.shape == (1, m) else ""))
        assert U_warm.shape == (H, m), f"U_warm is a whole plan, shape ({H}, {m}), got shape {U_warm.shape}"
        assert all(np.array_equal(x, y) for x, y in zip(before, (U_nominal, U_samples, costs))), (
            "an input was modified; build new arrays")
        return u_now, U_warm

    # Case 1, by hand. lam = 2 and costs 1, 1 + 2 ln 2, 1 + 4 ln 2 give weights in the ratio 1 : 1/2 : 1/4,
    # so w = [4/7, 2/7, 1/7]. The perturbations U_samples[k] - U_nominal are [1, 1, -0.5], [-1, -1, 1], [3, 0.5, 0],
    # their weighted average is [5/7, 2.5/7, 0], and the updated plan is [12/7, -11.5/7, 0.5].
    U = np.array([[1.0], [-2.0], [0.5]])
    S = np.array([[[2.0], [-1.0], [0.0]], [[0.0], [-3.0], [1.5]], [[4.0], [-1.5], [0.5]]])
    J, lam = 1 + np.log(2) * np.array([0.0, 2.0, 4.0]), 2.0
    u_now, U_warm = call(U, S, J, lam)
    updated = np.array([[12 / 7], [-11.5 / 7], [0.5]])

    def got(plan, first=None):                       # is the answer this plan, shifted, with u_now = first?
        warm = np.vstack([plan[1:], plan[-1:]])
        return np.allclose(u_now, plan[0] if first is None else first) and np.allclose(U_warm, warm)

    def weighted(w):                                 # the updated plan for the weights w
        return U + np.tensordot(np.asarray(w) / np.sum(w), S - U, axes=1)

    assert not got(S.mean(axis=0)), (
        "the samples were averaged with equal weights: that is MPPI with lam -> infinity, where the update averages "
        "the noise away. Weight each sample by exp(-J_k / lam), normalised (mppi_weights)")
    assert not got(S[np.argmin(J)]), (
        "that is the cheapest sample, copied whole: MPPI with lam -> 0. At lam = 2 the other samples carry weight "
        "too: move the plan by the weighted average of the perturbations")
    assert not got(weighted(np.exp(J / lam))), (
        "the most expensive sample got the largest weight: the exponent is -J_k / lam, with a minus sign")
    assert not got(weighted(np.exp(-J))), "the weights were computed with lam = 1: use the argument lam"
    assert not got(weighted(np.exp(-J * lam))), (
        "the costs were multiplied by lam; they must be divided by it (a small lam makes the weights sharper)")
    assert not got(U + np.tensordot(np.exp(-(J - J.min()) / lam), S - U, axes=1)), (
        "the weights do not sum to 1: normalise them, or the plan moves by more than any sample's perturbation")
    assert not got(U + np.tensordot(np.array([4, 2, 1]) / 7, S, axes=1)), (
        "the weighted average of the samples was added to U_nominal. That average already is the updated plan "
        "(the weights sum to 1, so sum_k w_k U_k = U + sum_k w_k (U_k - U)): add the weighted perturbations, "
        "U_samples - U_nominal, or take the weighted average of the samples alone")
    assert not (np.allclose(u_now, U[0]) and np.allclose(U_warm, np.vstack([updated[1:], updated[-1:]]))), (
        "u_now is the first control of the old plan: apply the first control of the updated one")
    assert not (np.allclose(u_now, updated[1]) and np.allclose(U_warm, np.vstack([updated[1:], updated[-1:]]))), (
        "u_now is the second control of the updated plan: it was taken after the shift. Apply the updated plan's "
        "first control, and shift it for the warm start")
    assert not (np.allclose(u_now, updated[0]) and np.allclose(U_warm, updated)), (
        "U_warm is the updated plan without the shift. Its first control is the one applied now, and at the next "
        "step it belongs to the past: shift the plan forward by one step")
    assert not (np.allclose(u_now, updated[0]) and np.allclose(U_warm, np.roll(updated, -1, axis=0))), (
        "the far end of U_warm holds the control that was just applied (that is what np.roll does): repeat the "
        "updated plan's last control instead")
    assert not (np.allclose(U_warm[:-1], updated[1:]) and np.allclose(U_warm[-1], 0)), (
        "the far end of U_warm is filled with zeros; the task asks for the updated plan's last control, repeated")
    assert not (np.allclose(U_warm, np.vstack([U[1:], U[-1:]]))), (
        "U_warm is the old plan shifted: the warm start is the *updated* plan, shifted")
    assert np.allclose(u_now, updated[0]), f"case 1: expected u_now = [{12 / 7:.4f}], got {np.round(u_now, 4)}"
    assert np.allclose(U_warm, np.vstack([updated[1:], updated[-1:]])), (
        f"case 1: expected U_warm = {np.vstack([updated[1:], updated[-1:]]).ravel().round(4)} (one column), "
        f"got {U_warm.ravel().round(4)}")

    # Case 2: costs near a million and a small temperature, where exp(-J / lam) underflows to 0 for every sample.
    big = 1e6 + np.array([0.003, 0.0, 0.002])
    u_big, warm_big = call(U, S, big, 1e-3)
    w_big = np.exp(-np.array([3.0, 0.0, 2.0]))                     # the costs above the cheapest, divided by lam
    want = U + np.tensordot(w_big / w_big.sum(), S - U, axes=1)
    assert np.all(np.isfinite(u_big)) and np.all(np.isfinite(warm_big)), (
        "with costs near 1e6 and lam = 0.001 the result is not finite: every exp(-J / lam) underflowed to 0, and "
        "0 / 0 is NaN. Use mppi_weights, which subtracts the smallest cost first (Exercise 9.1)")
    assert np.allclose(u_big, want[0]) and np.allclose(warm_big, np.vstack([want[1:], want[-1:]])), (
        f"case 2 (costs near 1e6): expected u_now = {want[0].round(4)}, got {u_big.round(4)}")

    # Case 3: two controls, a longer plan, many samples, clipped to +-1 as the planner clips them.
    rng = np.random.default_rng(0)
    U3 = rng.uniform(-0.8, 0.8, size=(6, 2))
    S3 = np.clip(U3 + 0.5 * rng.normal(size=(40, 6, 2)), -1.0, 1.0)
    J3 = rng.uniform(10.0, 20.0, size=40)
    u3, warm3 = call(U3, S3, J3, 0.7)
    want3 = U3 + np.tensordot(mppi_weights(J3, 0.7), S3 - U3, axes=1)
    assert np.allclose(u3, want3[0]) and np.allclose(warm3, np.vstack([want3[1:], want3[-1:]])), (
        f"case 3 (two controls, 40 samples): expected u_now = {want3[0].round(4)}, got {u3.round(4)}")
""",
    r"""
def my_mppi_step(U_nominal, U_samples, costs, lam):
    w = mppi_weights(costs, lam)                                     # 3. low cost, high weight (normalised)
    U_new = U_nominal + np.tensordot(w, U_samples - U_nominal, axes=1)   # 4. move by the weighted perturbations
    return U_new[0].copy(), np.vstack([U_new[1:], U_new[-1:]])        # apply the first; shift for the warm start
""", "my_mppi_step")

CELLS.append(md(r"""
Below is the whole of MPPI: the noise, the rollouts, the costs, the weights and your update (the shift is left to
the loop of 9.2, which runs it for every planner). Its arguments are the interface to remember: `F_batch`, a
function that steps a batch of states (here `cartpole_step`), a batched `cost`, the measured state `x0`, and the
nominal plan.
"""))

CELLS.append(src("optimal", "mppi"))

CELLS.append(md(r"""
### One update, looked at closely

Take the cart-pole a third of a second into a swing-up, and look at a single MPPI update: the fan of sampled
futures, coloured by cost, and what the temperature does to the weights. The **effective sample size**
$1 / \sum_k w_k^2$ counts how many samples really contribute: it equals $N$ when all weights are equal and 1
when a single sample has all the weight.
"""))

CELLS.append(code(r"""
SIGMA, LAM, N_MPPI = 4.0, 1.0, scaled(256, 64)       # noise (newtons), temperature, samples per update
rng = np.random.default_rng(1)

def mppi_plan(x, U_warm):
    return mppi(cartpole_step, swingup_cost, x, U_warm, N_MPPI, SIGMA, LAM, rng, u_limit=U_MAX)[0]

X_start, _ = run_mpc(mppi_plan, pushed_world(0.0), X_HANG, np.zeros((H, 1)), scaled(18, 6))    # the first 0.36 s
x_now = X_start[-1]
U_nom = np.zeros((H, 1))
for _ in range(scaled(18, 6)):                       # a plan for this state: a few updates from zero
    U_nom, info_fan = mppi(cartpole_step, swingup_cost, x_now, U_nom, N_MPPI, SIGMA, LAM, rng, u_limit=U_MAX)
U_new, info_fan = mppi(cartpole_step, swingup_cost, x_now, U_nom, N_MPPI, SIGMA, LAM, np.random.default_rng(2), u_limit=U_MAX)

fan_costs = info_fan["costs"]
order = np.argsort(fan_costs)[::-1]                   # draw the cheapest last, so they end up on top
shade = plt.cm.viridis_r((fan_costs - fan_costs.min()) / np.ptp(fan_costs))
fig, (left, right) = plt.subplots(1, 2, figsize=(10.5, 3.6))
for k in order[::max(1, len(order) // 128)]:
    left.plot(DT * np.arange(H + 1), angle_from_upright(info_fan["X"][k]), color=shade[k], lw=0.8, alpha=0.7)
left.plot(DT * np.arange(H + 1), angle_from_upright(rollout(cartpole_step, x_now, U_new)), color=INK, lw=2.2,
          label="the updated plan")
finish(left, "Sampled futures from one state (bright = cheap)", "time ahead (s)", "angle from upright (rad)")
for lam, color in zip([0.1, 1.0, 10.0, 1000.0], PALETTE):
    w = mppi_weights(fan_costs, lam)
    right.plot(np.arange(1, len(w) + 1), np.cumsum(np.sort(w)[::-1]), color=color, label=f"λ = {lam:g}")
    print(f"lambda = {lam:6g}: largest weight {w.max():.3f}, effective sample size {1 / np.sum(w**2):6.1f} of {len(w)}")
right.set_xscale("log")
finish(right, "How many samples carry the weight", "samples, best first", "cumulative weight")
plt.tight_layout(); plt.show()
print(f"sampled costs: best {fan_costs.min():.0f}, median {np.median(fan_costs):.0f}, worst {fan_costs.max():.0f}")
"""))

CELLS.append(md(r"""
**What to notice**

* The fan is the planner's view of the future from one state: a few hundred things it could do in the next
  second. The futures stay together at first and spread out later, because noise on an early control has the
  whole horizon to act through.
* The temperature decides how many of them are listened to. Read the effective sample sizes down the printed
  lines. With the smallest $\lambda$ one sample has all the weight, and the update is "copy the best sample",
  noise included. With the largest, every sample counts almost equally, and the average of pure noise is almost
  zero, so the plan hardly moves. In between, the update is a consensus of the better samples, and averaging
  cancels part of their noise.
* $\lambda$ is compared with *differences* between the costs (that is what subtracting the minimum means). The
  last printed line gives the scale: best, median and worst cost of this batch. At $\lambda = 1$, the value
  this Part uses, hardly any sample has a cost within a few units of the best, and the effective sample size
  says so. MPPI at this setting is closer to "follow the best one or two" than to a broad average.
"""))

CELLS.append(md(r"""
### MPPI in the loop

Now MPPI in the loop of 9.2, on the whole task: swing up, hold, take the 20 N push of 9.1 (this time while
balancing, 3.2 s in), and recover. The planner starts from a plan of zeros. No warm start from iLQR is needed.
"""))

CELLS.append(code(r"""
rng = np.random.default_rng(1)
PUSH_AT = 160                                        # the push starts at step 160, t = 3.2 s
X_mppi, U_mppi = run_mpc(mppi_plan, pushed_world(20.0, start=PUSH_AT), X_HANG, np.zeros((H, 1)), scaled(275, 200))
report("MPPI", X_mppi, U_mppi)
report("random shooting", X_shoot, U_shoot)
rng = np.random.default_rng(0)                       # random shooting once more, with MPPI's noise of 4 N in place of 8 N
X_rs4, U_rs4 = run_mpc(lambda x, U: random_shooting(cartpole_step, swingup_cost, x, H, scaled(256, 64), SIGMA, rng,
                                                    u_limit=U_MAX)[0], pushed_world(0.0), X_HANG, np.zeros((H, 1)), scaled(200, 125))
report("  ... σ = 4 N", X_rs4, U_rs4)
print(f"MPPI after the push: largest angle from upright {angle_from_upright(X_mppi[PUSH_AT:]).max():.2f} rad, "
      f"and {angle_from_upright(X_mppi[-1]):.2f} rad at the end of the run")

fig, (top, bottom) = plt.subplots(2, 1, figsize=(8.5, 4.6), sharex=True)
for ax in (top, bottom):
    ax.axvspan(PUSH_AT * DT, (PUSH_AT + 10) * DT, color=GRID, label="20 N push")
top.plot(DT * np.arange(len(X_mppi)), angle_from_upright(X_mppi), color=PALETTE[2])
finish(top, "MPPI: swing up, hold, get pushed, recover", None, "angle from upright (rad)")
bottom.plot(DT * np.arange(len(U_mppi)), U_mppi[:, 0], color=PALETTE[7], lw=1.2)
finish(bottom, None, "time (s)", "force (N)", legend=False)
plt.tight_layout(); plt.show()
"""))

CELLS.append(code(r"""
show_video(cartpole_clip([X_mppi], ["MPPI: swing up, hold, push, recover\n(shown at 1.6× speed; red arrow: the push)"],
                        push=(PUSH_AT, PUSH_AT + 10), every=4), fps=20, width=480)
"""))

CELLS.append(md(r"""
**What to notice**

* MPPI swings the pole up from a plan of zeros, with no derivative of anything and no initial guess. The first
  line of the report gives the time and the quality of the hold; the second line repeats random shooting from
  9.3. Compare them number by number. MPPI arrives sooner (1.20 s against 1.52 s) and holds the pole more than
  three times as tightly (largest angle 0.065 rad against 0.232 rad). Its command is not much calmer: the last
  number, the jump from one step to the next, is 6.1 N against 7.5 N.
* Where does the lead come from? Not from averaging: at $\lambda = 1$ the effective sample size was 1.4 (the
  closer look above), and in the temperature sweep below $\lambda = 0.01$, which copies the best sample, holds
  the pole at least as well as $\lambda = 1$. It comes from the plan. MPPI's command is the first entry of a plan that has been refined at
  every step and handed on, shifted, as the next warm start; random shooting's is the first entry of a fresh
  random guess.
* The two runs also differ in their noise: random shooting drew forces with $\sigma = 8$ N, MPPI with
  $\sigma = 4$ N. The third line runs random shooting with MPPI's 4 N: the pole comes near upright only after
  3.34 s, and is nowhere near balanced while the other two hold it. Every plan of random shooting
  is a fresh guess of the size of its noise; MPPI's plan builds up over many updates, so its noise only has to
  explore around it. The noise scale is not what puts MPPI ahead.
* The fourth line and the plot show the push. It is a hard one for a balancing pole: read how far the pole was
  knocked. There is no special recovery mode. The planner finds itself in a state far from upright and does
  what it does from any such state: it swings up again. The force trace shows the second swing-up as a second
  burst.
* Look at the force while the pole is balanced: it flickers, as the report's last number said. Each update
  moves the plan towards the best few noisy samples, and their noise comes with them. ("On a real robot"
  below says what is done about it.)
"""))

CELLS.append(md(r"""
### Three knobs

MPPI has three settings that matter: the temperature $\lambda$, the number of samples $N$ and the horizon $H$.
The next three cells vary one at a time, with the other two fixed at $\lambda = 1$, $N = 128$ (half of
the samples used above, to keep the cells quick) and $H = 50$, on a run of 2.5 s without a push. The score is the
time of arrival near upright, and how far the pole strays during the last half second. Each setting is run once,
with one random seed, so read the tables for their trends and not for their last digits.
"""))

CELLS.append(code(r"""
def mppi_trial(lam=LAM, N=128, horizon=H, steps=scaled(125, 30), seed=0):
    '''One closed-loop MPPI run from hanging; returns (time of arrival within 0.2 rad or None, worst late angle).'''
    r = np.random.default_rng(seed)
    plan = lambda x, U: mppi(cartpole_step, swingup_cost, x, U, scaled(N, max(4, N // 4)), SIGMA, lam, r, u_limit=U_MAX)[0]
    X, _ = run_mpc(plan, pushed_world(0.0), X_HANG, np.zeros((horizon, 1)), steps)
    up = angle_from_upright(X) < 0.2
    return (DT * np.argmax(up) if up.any() else None), angle_from_upright(X[-25:]).max()

def show_sweep(name, values, **fixed):
    print(f"{name:>10s}   arrives near upright   largest angle from upright in the last 0.5 s")
    for v in values:
        arrival, late = mppi_trial(**{name: v}, **fixed)
        print(f"{v:10g}   {'never' if arrival is None else f'{arrival:.2f} s':>20s}   {late:10.2f} rad")

show_sweep("lam", [0.01, 1.0, 100.0, 10000.0])
"""))

CELLS.append(code(r"""
show_sweep("N", [4, 16, 64, 256])
"""))

CELLS.append(code(r"""
show_sweep("horizon", [5, 10, 20, 50, 100])
"""))

CELLS.append(md(r"""
**What to notice** (the three tables above, in order)

* **Temperature.** The first three rows are nearly the same, although $\lambda$ changes by a factor of ten
  thousand between them. On this problem MPPI is not delicate about its temperature, and even the smallest
  value, which copies the best sample (random shooting around a warm start), holds the pole about as well. The
  last row is the failure: with a $\lambda$ far above any difference between the costs, all weights are equal,
  the update averages the noise away together with the information, and the pole never comes up.
* **Samples.** More samples help, with diminishing returns: follow the late angle down the column. With the
  smallest count the pole comes up late and is still far from steady at the end. Sixteen samples already do
  much better, and the last two rows are close to each other. Few samples go a long way here because the plan is refined at every control step and the loop
  corrects what a poor update gets wrong, and because the cart-pole has a single control. With more controls
  the space of plans is larger and the count that is needed grows, which is why real MPPI runs thousands of
  rollouts on a GPU.
* **Horizon.** This knob has a cliff at the short end. With a window of 5 steps (0.1 s) the pole never arrives:
  a swing-up needs the cart to move *away* first and pump energy into the pole, and inside a tenth of a second
  nothing the cart can do changes the cost enough to tell good plans from bad. The planner is blind to
  everything beyond its window. With 10 steps the pole does come up, and is held loosely; with 20 it is held
  best of all the rows.
* **A longer horizon is not better.** The rows for 50 and 100 steps arrive later and hold less tightly than the
  row for 20. A longer plan is more numbers to search with the same number of samples, and noise on 100 controls
  spreads the rollouts further apart than noise on 20. The horizon should be as long as the task needs to show
  its consequences, and no longer.
"""))

CELLS += quiz_cells("9.2",
    "A warehouse robot drives at 2 m/s and needs 1.5 s of full braking to stop. Its MPC plans 0.5 s ahead, with a "
    "cost that penalises a collision inside the window and nothing after it. A wall is ahead. What happens?",
    ["It hits the wall: when the wall enters the window, the robot is already closer than its braking distance",
     "It stops in time: because it re-plans at every step, it reacts the moment the wall enters the window, and that is early enough",
     "It stops in time, but only if the sampler draws enough rollouts to find the rare full-braking plan among them",
     "It never reaches the wall: with so short a window every plan costs the same, so the robot does not move at all"],
    "A",
    "Until the wall is 0.5 s away, every plan has the same collision cost (none), so nothing tells the planner to "
    "brake. The danger becomes visible when the wall is 2 m/s × 0.5 s = 1 m away, but stopping from 2 m/s with "
    "1.5 s of braking needs ½ × 2 m/s × 1.5 s = 1.5 m. From that moment the planner brakes, and too late: no plan "
    "stops the robot short of the wall, and re-planning quickly or sampling more cannot find a plan that does not "
    "exist. The horizon must cover the time the system "
    "needs to change the outcome. The alternative is a final cost that summarises what happens after the window, "
    "here 'speed that cannot be braked away is expensive': a value function at the end of the horizon, which is "
    "exactly an n-step return with a bootstrap. The option that says the robot never reaches the wall describes a "
    "different failure, the one in the horizon sweep above, where a short window hides the reward and the system "
    "stays put; here the short window hides the danger, and the robot drives on.")

CELLS += quiz_cells("9.3",
    "An MPPI controller works well with λ = 1. Someone then writes the same cost in other units, which multiplies "
    "the cost of every rollout by 100, and leaves λ at 1. How does the update change?",
    ["It moves towards copying the single best sample: the weights sharpen as if λ had been divided by 100",
     "It does not change: the weights are normalised, so a factor common to all the costs cancels out of them",
     "It moves towards the plain average of all samples, because large costs flatten the differences between weights",
     "It takes steps a hundred times as large, because the update is proportional to the size of the costs"],
    "A",
    "The weights depend on J / λ only, so multiplying every cost by 100 is the same as dividing λ by 100: the "
    "differences between rollouts are stretched, the weights sharpen, and nearly all the weight lands on the "
    "cheapest sample. What does cancel is a constant *added* to every cost, not a factor. Large costs do not "
    "flatten the weights; large λ does. And the size of the step is set by the noise σ and the weights (the "
    "update is a weighted average of the noise, so it can never be larger than the largest perturbation), not by "
    "the size of the costs. The practical consequence: λ has the units of the cost, and whenever the cost is "
    "rescaled or re-weighted, λ has to follow.")

# ------------------------------------------------------------------------------------------------------ 9.6
CELLS.append(md(r"""
## 9.6 A cost no gradient method likes

So far the samplers did what iLQR can do too. Here is a task where they are the only ones left standing.

A two-link arm (Part 3's planar arm, both links 1 m) must bring its tip to a target. A round obstacle sits in
the way. To isolate the planning problem the arm is **kinematic**: the state is the two joint angles
$q = (q_1, q_2)$, the control is the two joint velocities, and one step is $q \leftarrow q + \Delta t\,\dot q$.
(A velocity-controlled arm with a good low-level controller, Part 6, behaves like this.)

The cost says what we mean, with no cleverness: the squared distance from the tip to the target at every step,
a little for effort, and **100 for every step at which the arm touches the obstacle**. That last term is an
*indicator*: 0 or 100, with nothing in between. Its derivative with respect to the plan is zero wherever it is
defined: nudging a plan that collides gives a plan that still collides, at the same cost.
"""))

CELLS.append(code(r"""
ARM_L, ARM_DT, QD_MAX = np.array([1.0, 1.0]), 0.05, 2.0          # link lengths (m), time step (s), speed limit (rad/s)
OBSTACLE, RADIUS = np.array([1.25, 0.75]), 0.3                   # centre (m) and radius (m) of the obstacle
TARGET, ARM_START = np.array([0.3, 1.6]), np.array([-0.3, 0.5])  # target for the tip (m); starting joint angles (rad)

def arm_step(Q, U):
    '''The model of the kinematic arm. Joint angles Q (..., 2) and joint velocities U (..., 2) -> next joint angles.'''
    return Q + ARM_DT * U

def arm_points(Q):
    '''Elbow and tip positions (..., 2) for joint angles Q (..., 2): forward kinematics (Part 3), written out here
    because `fk_planar` takes one configuration, and the planners need every step of every sampled plan at once.'''
    a, b = Q[..., 0], Q[..., 0] + Q[..., 1]
    elbow = ARM_L[0] * np.stack([np.cos(a), np.sin(a)], axis=-1)
    return elbow, elbow + ARM_L[1] * np.stack([np.cos(b), np.sin(b)], axis=-1)

def distance_to_segment(a, b, c):
    '''Distance from the point c to the segment from a to b, batched over leading dimensions.'''
    ab = b - a
    s = np.clip(np.sum((c - a) * ab, axis=-1) / np.sum(ab * ab, axis=-1), 0.0, 1.0)   # closest point: a + s (b - a)
    return np.linalg.norm(a + s[..., None] * ab - c, axis=-1)

def collides(Q):
    '''True where either link touches the obstacle.'''
    elbow, tip = arm_points(Q)
    return (distance_to_segment(np.zeros(2), elbow, OBSTACLE) < RADIUS) | (distance_to_segment(elbow, tip, OBSTACLE) < RADIUS)

def reach_cost(X, U):
    '''Cost of joint trajectories X (..., H + 1, 2) under joint velocities U (..., H, 2).'''
    d2 = np.sum((arm_points(X)[1] - TARGET) ** 2, axis=-1)                        # squared tip-to-target distance
    return d2[..., :-1].sum(-1) + 10 * d2[..., -1] + 100.0 * collides(X).sum(-1) + 0.01 * np.sum(U**2, axis=(-2, -1))

print("tip at the start:", arm_points(ARM_START)[1].round(2), "  target:", TARGET,
      "  start collides:", bool(collides(ARM_START)))
"""))

CELLS.append(md(r"""
First a gradient method, done carefully. Gradient descent on the whole plan (80 steps, 4 s), with the gradient
of *this exact cost* measured by finite differences, so no derivative has to exist in closed form. (All the
perturbed plans are rolled out in one batch, the trick of 9.3 again.) Each step goes through a **backtracking
line search** on the true cost, as iLQR's forward pass does: try a step along the negative gradient, halve it
until the cost falls by enough, and stop when no step size makes the cost fall at all.
"""))

CELLS.append(code(r"""
def plan_gradient(cost, U, eps=1e-4):
    '''dJ/dU by central differences: perturb every entry of the plan up and down, roll all of them out together.'''
    D = eps * np.eye(U.size).reshape(U.size, *U.shape)
    U_all = np.concatenate([U + D, U - D])
    J = cost(rollout(arm_step, ARM_START, U_all), U_all)
    return ((J[:U.size] - J[U.size:]) / (2 * eps)).reshape(U.shape)

J_plan = lambda U: reach_cost(rollout(arm_step, ARM_START, U), U)                # the true cost of one plan
hit_cost = lambda X, U: 100.0 * collides(X).sum(-1)                               # the collision term on its own

U_gd, accepted, stalled, hit_slopes = np.zeros((80, 2)), 0, False, []
J_start = J_plan(U_gd)
for _ in range(scaled(200, 30)):
    g = plan_gradient(reach_cost, U_gd)                                           # 1. the slope of the true cost
    hit_slopes.append(np.abs(plan_gradient(hit_cost, U_gd)).max())                #    (and of its collision term, to print)
    for alpha in 0.01 * 0.5 ** np.arange(30):                                     # 2. try a step, then ever smaller ones
        U_try = np.clip(U_gd - alpha * g, -QD_MAX, QD_MAX)
        if J_plan(U_try) < J_plan(U_gd) - 1e-4 * alpha * np.sum(g * g):          # 3. accept it if the cost falls enough
            break
    else:                                                                         # 4. no step size lowers the cost: stop
        stalled = True
        break
    U_gd, accepted = U_try, accepted + 1
X_gd = rollout(arm_step, ARM_START, U_gd)

elbow_gd, tip_gd = arm_points(X_gd)
clearance = min(distance_to_segment(np.zeros(2), elbow_gd, OBSTACLE).min(), distance_to_segment(elbow_gd, tip_gd, OBSTACLE).min()) - RADIUS
J_end, J_hit = J_plan(U_gd), hit_cost(X_gd, U_gd)
print(f"gradient descent with a line search: {accepted} steps taken, then "
      f"{'no step size lowered the cost' if stalled else 'the iteration limit'}")
print(f"   cost {J_start:.0f} -> {J_end:.0f}, collision term {J_hit:.0f}: {int(collides(X_gd).sum())} of "
      f"{len(X_gd)} steps in collision")
print(f"   the tip ends {np.linalg.norm(tip_gd[-1] - TARGET):.2f} m from the target, "
      f"the arm {clearance:.4f} m from the obstacle")
print("   largest entry of the collision term's gradient, plan by plan:", ", ".join(f"{s:.0f}" for s in hit_slopes))

# the plan where it stopped: where the last gradient leads, and where the slope of the cost without its collision
# term would lead
alphas = 0.01 * 0.5 ** np.arange(30)                                              # the line search's step sizes
dist_cost = lambda X, U: reach_cost(X, U) - hit_cost(X, U)                        # the cost without its collision term
J_dist = lambda U: dist_cost(rollout(arm_step, ARM_START, U), U)
g_last = plan_gradient(reach_cost, U_gd)
spiked = np.abs(g_last) > 1000
rises = [J_dist(np.clip(U_gd - a * g_last, -QD_MAX, QD_MAX)) - J_dist(U_gd) for a in alphas]
X_out = rollout(arm_step, ARM_START, U_gd - 1e-8 * g_last)
out = min(distance_to_segment(np.zeros(2), arm_points(X_out)[0], OBSTACLE).min(),
          distance_to_segment(*arm_points(X_out), OBSTACLE).min()) - RADIUS
g_dist = plan_gradient(dist_cost, U_gd)                                           # the slope of the cost without its collision term
for a in alphas:                                                                  # from the largest step size down
    if not collides(rollout(arm_step, ARM_START, np.clip(U_gd - a * g_dist, -QD_MAX, QD_MAX))).any():
        break
gain = J_plan(U_gd) - J_plan(np.clip(U_gd - a * g_dist, -QD_MAX, QD_MAX))
print(f"   at the last plan: {spiked.sum()} gradient entries are {g_last[spiked].min():.0f} to "
      f"{g_last[spiked].max():.0f} (the spike), the other {(~spiked).sum()} at most "
      f"{np.abs(g_last[~spiked]).max():.1f}")
print()
rows = [("a step from the last plan", "enters the obstacle", "the cost without its collision term"),
        ("along minus the gradient", f"no: at 1e-8, {out:.3f} m away", f"rises at every size, by {min(rises):.4f} or more"),
        ("down that cost's slope", f"yes, from size {2 * a:.1e} up", f"falls by {gain:.4f} at the largest size outside")]
for left, middle, right in rows:
    print(f"   {left:27s}{middle:27s}{right}")
"""))

CELLS.append(md(r"""
The line search does its job: the cost falls at every step taken, and the arm never touches the obstacle. Then
the method stops, after a handful of steps, with the tip far from the target and the arm against the edge of
the obstacle: read the third printed line. The fourth and fifth lines and the table say why. At every plan but
the last, the gradient of the collision term is exactly zero: the obstacle gives no warning as the arm comes near.
At the last plan the arm has reached the edge of the obstacle, so closely that the finite differences straddle
it: of two perturbed plans $2\varepsilon$ apart, one puts the arm in contact and the other does not. The jump of
100 between them gives entries of $100 / (2 \times 10^{-4}) = 500\,000$. That is not a slope either; it only says
"not this way", and the step it calls for points back out of the obstacle. These entries dwarf the rest of the
gradient, so they turn the search direction backwards: along it (the table's first row), every step size the line
search tries raises the cost without its collision term, and none is accepted. Following that cost's own slope
instead is no better (the second row): any step towards the target large enough to matter enters the obstacle
and costs 100. Nothing in the derivative points *round*. A careful gradient method stalls in front of the
obstacle. iLQR would do no better: it too sees the cost only through its
derivatives, and its forward pass refuses a step that raises the cost.

MPPI does not differentiate the cost. It *evaluates* it, on plans different enough from each other that some
collide and some do not. The same cost, the same loop as for the cart-pole:
"""))

CELLS.append(code(r"""
ARM_SIGMA, ARM_LAM = 1.0, 10.0                       # noise (rad/s) and temperature (the last two lines try others)

def arm_mpc(lam):
    rng_arm = np.random.default_rng(0)
    arm_plan = lambda q, U: mppi(arm_step, reach_cost, q, U, scaled(256, 32), ARM_SIGMA, lam, rng_arm, u_limit=QD_MAX)[0]
    return run_mpc(arm_plan, lambda q, u, t: arm_step(q, u), ARM_START, np.zeros((30, 2)), scaled(120, 12))

X_arm, U_arm = arm_mpc(ARM_LAM)
for name, X in [("gradient descent", X_gd), ("MPPI, λ = 10", X_arm),
                ("MPPI, λ = 1", arm_mpc(1.0)[0]), ("MPPI, λ = 100", arm_mpc(100.0)[0])]:
    print(f"{name:18s} steps in collision: {int(collides(X).sum()):2d} of {len(X)}    "
          f"tip ends {np.linalg.norm(arm_points(X[-1])[1] - TARGET):.2f} m from the target")

fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.4))
for ax, (name, X) in zip(axes, [("Gradient descent with a line search", X_gd), ("MPPI in the loop (horizon 1.5 s)", X_arm)]):
    ax.add_patch(plt.Circle(OBSTACLE, RADIUS, color=PALETTE[7], alpha=0.35))
    elbow, tip = arm_points(X)
    along = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(tip, axis=0), axis=1))])   # distance the tip has moved
    shown = np.unique(np.searchsorted(along, np.linspace(0, along[-1], 8)).clip(0, len(X) - 1))  # evenly spaced along the path
    for i, k in enumerate(shown):
        ax.plot([0, elbow[k, 0], tip[k, 0]], [0, elbow[k, 1], tip[k, 1]], "-o", color=INK2, ms=3, lw=1.6,
                alpha=0.15 + 0.85 * i / max(1, len(shown) - 1))
    ax.plot(*tip.T, color=PALETTE[0], lw=1.5, label="path of the tip")
    hits = collides(X)
    if hits.any():                                                                # mark collisions only where there are some
        ax.plot(*tip[hits].T, "x", color=PALETTE[7], ms=6, label="in collision")
    ax.plot(*TARGET, "*", color=PALETTE[3], ms=15, label="target")
    ax.set(xlim=(-0.6, 2.2), ylim=(-0.9, 2.0), aspect="equal")
    finish(ax, name, "x (m)", "y (m)", legend=False)
drawn = {lab: h for ax in axes for h, lab in zip(*ax.get_legend_handles_labels())}    # one legend for what is drawn
axes[0].legend(drawn.values(), drawn.keys(), loc="lower left")
plt.tight_layout(); plt.show()
"""))

CELLS.append(md(r"""
**What to notice**

* The first two printed lines are the result. Gradient descent avoids the obstacle only by stopping in front
  of it, far from the target. MPPI reaches the target without touching the obstacle: in the right panel the arm
  folds its elbow, passes the obstacle with the tip pulled in, and stretches out again. Nobody told it to fold.
  Samples that folded were cheaper.
* MPPI used the indicator as it stands. No signed distance, no smooth barrier, no tuning of how soft the
  obstacle should feel. If you can compute a cost for a rollout, you can plan with it. That is why sampling
  planners are the default for contact, for costs written as rules, and for models that are black boxes.
* The temperature here is 10, not the 1 of the cart-pole. The last two lines show that this is not a delicate
  choice: with $\lambda = 1$ the arm also reaches the target without a collision, so 10 is simply the softer of
  two settings that work, letting a few more samples share the weight. With $\lambda = 100$ the arm ends far
  from the target, the failure at the hot end of the temperature sweep in 9.5.
* The tip's path under MPPI is not a clean arc: it wavers in front of the obstacle before it commits to the
  way past. Sampled plans are noisy plans.
* MPPI is still a local method. It samples around one plan, and finds the way round only if some samples reach
  it. Put the obstacle so that the detour is long and no sampler with a short window will find it. That
  problem, finding a route at all, is motion planning, and it is the subject of the next Part.
"""))

# ------------------------------------------------------------------------------------------------------ 9.7
CELLS.append(md(r"""
## 9.7 Planning online, or learning a policy offline

Step back and compare what this Part built with what you know from reinforcement learning.

| | MPC with a sampling planner (this Part) | A learned policy (Part 14) |
|---|---|---|
| What is computed | a plan from the *current* state, thrown away after one step | a function from *every* state to an action, kept |
| When the computing happens | at run time, at every control step | before deployment, in training |
| Cost of one control step | hundreds of simulated rollouts | one forward pass of a network |
| What it needs | a model that can be stepped, and a cost | experience (from a simulator or the robot), and a reward |
| A new goal or a new cost | change the cost function; works at the next step | train again |
| Looks ahead | $H$ steps, and no further | as far as the discount reaches, through the value function |

Neither column wins. MPC is immediate and flexible and pays for it at every step; a policy is cheap to run and
pays for it once, up front. They also combine: a learned value function as the final cost of a short horizon
(the fix from the horizon quiz), or a learned policy that proposes the nominal plan for the sampler to refine.

The cell below measures the left column's price on this machine.
"""))

CELLS.append(code(r"""
x_test, U_test, r = X_mppi[60], np.zeros((H, 1)), np.random.default_rng(0)
t0 = time.perf_counter()
for _ in range(scaled(20, 3)):
    U_test, _ = mppi(cartpole_step, swingup_cost, x_test, U_test, N_MPPI, SIGMA, LAM, r, u_limit=U_MAX)
per_update = (time.perf_counter() - t0) / scaled(20, 3)
print(f"one MPPI update: {N_MPPI} rollouts x {H} steps = {N_MPPI * H} model steps, {1000 * per_update:.0f} ms in NumPy")
print(f"the control period is {1000 * DT:.0f} ms, so this controller runs at {DT / per_update:.1f}x real time on this machine")
"""))

CELLS.append(md(r"""
Whatever the second line says on your laptop, the arithmetic of the first line is the point: over ten thousand
model steps for one control. That is why MPPI lives on GPUs in practice, where a batch of thousands of
rollouts costs little more than one.

### The model can be wrong, too

A push is one way for the world to disagree with a plan. The other is a model that is simply not right. The
same loop handles both, for the same reason. Below, the planner's model believes the pole is 50% heavier and
20% longer than it is; the world keeps the true values.
"""))

CELLS.append(code(r"""
believed = CartPoleParams(mp=0.15, l=0.6)            # the planner's model; the world has mp = 0.1 kg and l = 0.5 m
_rk4_believed = discretize(lambda x, u: cartpole_dynamics(x, u, believed), DT)
wrong_step = lambda X, U: _rk4_believed(X, U[..., 0])

rng_wrong = np.random.default_rng(1)
wrong_plan = lambda x, U: mppi(wrong_step, swingup_cost, x, U, N_MPPI, SIGMA, LAM, rng_wrong, u_limit=U_MAX)[0]
X_wrong, U_wrong = run_mpc(wrong_plan, pushed_world(0.0), X_HANG, np.zeros((H, 1)), scaled(200, 150))
report("MPPI, wrong model", X_wrong, U_wrong)
report("MPPI, true model", X_mppi, U_mppi)
rng_seed2 = np.random.default_rng(2)                 # the true model once more, with another random seed
seed2_plan = lambda x, U: mppi(cartpole_step, swingup_cost, x, U, N_MPPI, SIGMA, LAM, rng_seed2, u_limit=U_MAX)[0]
report("  ... another seed", *run_mpc(seed2_plan, pushed_world(0.0), X_HANG, np.zeros((H, 1)), scaled(200, 150)))

# How wrong is the model? Predict the true run's pole angle 1 step ahead and 50 steps ahead (one planning horizon),
# from every state of the first 2 s, with the controls that were really applied.
starts = np.arange(0, 100)
ahead_1 = wrong_step(X_wrong[starts], U_wrong[starts])
ahead_50 = X_wrong[starts]
for j in range(50):                                  # all 100 predictions advance together, each from its own start
    ahead_50 = wrong_step(ahead_50, U_wrong[starts + j])
angle_error = lambda X_pred, X_true: np.abs(wrap_angle(X_pred[:, 1] - X_true[:, 1])).max()
print(f"largest error of the wrong model's predicted pole angle:  1 step ahead {angle_error(ahead_1, X_wrong[starts + 1]):.3f} rad,"
      f"  50 steps ahead {angle_error(ahead_50, X_wrong[starts + 50]):.2f} rad")
"""))

CELLS.append(md(r"""
**What to notice.** The first two lines compare the controller with the wrong model against the one with the
true model (from 9.5): the pole still comes up and is held. The third line runs the true model again with
another random seed, and the wrong model's arrival time and largest angle lie between those of the two
true-model runs: by these two numbers the error in the model is lost in the luck of the draw. (It uses less force,
too.) The last line shows why that is possible at all.
Over the full horizon the wrong model's prediction of the pole angle is far off: a plan made with it would
fail if it were played open loop. Over *one* step the prediction is close, and one step is all
that is ever executed before the next plan starts from a measured state. Short predictions, corrected by
measurement at every step, are what make MPC tolerant of its model.

That is the opening for Part 20. `mppi` never asked what `F_batch` is. Hand it a neural network trained on
recorded transitions, with the signature of `cartpole_step`, and it plans in a model that was *learned*. The
errors of such a model grow along a rollout, which is one more reason to keep horizons short.
"""))

# ------------------------------------------------------------------------------------------------------ real robot
CELLS.append(md(r"""
## On a real robot

> **MPC is everywhere, in two flavours.** Where the model is smooth and well known, gradient-based MPC rules:
> the planner is a fast solver for a quadratic programme or iLQR/DDP, run at 50 Hz to 1 kHz. Legged robots
> (MIT Cheetah, ANYmal, Atlas) plan their contact forces this way; so do autonomous cars and chemical plants,
> where MPC came from. Where the model is a simulator or a network and the cost is whatever the task needs,
> sampling MPC rules. MPPI was introduced for a rally car driving at the limit of grip on a dirt track, with
> thousands of rollouts per step on an on-board GPU, and it is the planner inside TD-MPC and many model-based
> RL systems. MuJoCo MPC's predictive sampling, which keeps the best of noisy copies of a plan, is the same
> idea in its simplest form.
>
> **Real time is the constraint.** The plan must arrive before the next control is due. Hence warm starts, one
> iteration per step ("real-time iteration"), GPUs for rollouts, and a fast low-level loop underneath: MPC
> sends targets at tens of hertz to joint controllers running at a kilohertz (the PD loop of Part 6).
>
> **The computation takes time, and the state moves meanwhile.** A plan computed from the state measured 20 ms
> ago is applied to a system that is no longer there. Real controllers predict the state forward by the
> computation time before planning from it.
>
> **Noise in, noise out.** Sampled plans are jittery (you saw MPPI's force trace in 9.5, and the report's
> step-to-step jumps of the force for random shooting). Practical MPPI samples noise that
> is correlated in time, or spline knots in place of individual controls, and often filters the result.
> Motors and gearboxes do not like white noise.
>
> **Constraints.** Clipping the samples handles limits on the controls. Limits on the state (do not leave the
> rail, do not hit the table) go into the cost as large penalties with samplers, or into the solver as true
> constraints with gradient-based MPC, which is one of its main attractions.
>
> **MPC needs the state.** Everything here assumed that $x$ is known exactly at every step. On a robot it comes
> from an estimator (Part 11), and its errors feed straight into the plan.
"""))

# ------------------------------------------------------------------------------------------------------ takeaways
CELLS.append(md(r"""
## Takeaways

* An open-loop plan is right only while the world follows the model. On an unstable system, a small
  disturbance is enough to make it useless.
* **MPC: plan a short horizon from the measured state, apply the first control, plan again.** Each plan is open
  loop; the measurement at the start of every plan makes the whole a feedback controller.
* Warm-start each plan from the previous one, shifted. Re-planning forgives a weak planner.
* Sampling planners need only a function that steps a batch of states, and a cost they can evaluate:

| Planner | Uses the samples how | Typical trouble |
|---|---|---|
| Random shooting | keeps the single best | wasteful: every plan starts from scratch |
| CEM | refits a Gaussian to the elite few, over several rounds | the Gaussian collapses and stops exploring |
| MPPI | averages all of them with weights $\propto \exp(-J/\lambda)$ around a running plan | $\lambda$ must match the scale of the cost |

In the loop, random shooting and MPPI both sent jittery commands: on a real robot sampled plans are smoothed.

* The horizon must be long enough to see the consequences that matter (or the final cost must stand in for
  them). No amount of sampling repairs a window that is too short.
* A cost for a sampler can be anything computable, a collision check included. Gradient methods need a cost
  whose derivative says which way to go.
* The cart-pole so far: its dynamics in Part 5, a balance by LQR and a swing-up by iLQR in Part 8, and here
  MPPI, which swings it up from a plan of zeros and holds it. It returns in Part 14, where PPO trains a policy
  to balance it and to swing it up, and in Part 20, where MPPI plans through a model that was learned.

**This closes notebook 2.** You can now model a robot's dynamics, simulate it, and control it: by feedback on an
error (Parts 6 and 7), by optimising a cost over a model (Part 8), and by re-planning in a loop (this Part).

**Next: Part 10, motion planning**, the first Part of notebook 3. MPPI found its way round one obstacle because
random samples around its plan happened to reach the far side. In a cluttered room that does not happen, and
the question changes from "what is the best control now?" to "is there a route at all?". Answering it takes
search over the space of configurations: grids and graphs, A*, and trees that grow at random.
"""))
