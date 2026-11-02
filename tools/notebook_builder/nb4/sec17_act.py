"""Part 17 · Action chunking and ACT.  Predict a stretch of actions at once; see why a chunk makes the average of two
plans fatal; give the chunk predictor a latent variable (ACT, a conditional VAE with a transformer); execute chunks
three ways; and return to pick-and-place, where executing a plan removes the stall that ended Part 16."""
from common import md, code, src, video, quiz_cells, exercise_cells

PART = 17
CELLS = []

# ------------------------------------------------------------------------------------------------------ header
CELLS.append(md(r"""
---
# Part 17 · Action chunking and ACT

Part 16 ended on a cloned policy that does most of pick-and-place and then, in most of its failures, **stalls**:
the hand comes to rest over the cube with its open fingers already around it, about a centimetre above where the
teacher closes them, until the episode times out. Part 16 located the failure in the motion, not in the grip: with
the expert deciding the grip the learner does no better (0.71 against 0.77), with the expert moving the hand it
succeeds every time (1.00), and pushed down 1 cm once, 21 of 26 low stalls close and finish on their own. The
motion stops; that the learner's own grip would close a few millimetres lower is Part 16's reading of these counts,
not a measurement. The policy acts one step at a time, and why its motion stops there is not measured.

This Part changes one thing about the policy: instead of the next action, it predicts the next $H$ actions, a
**chunk**, and executes several of them before it looks again. That is what ACT (Action Chunking with
Transformers) does, the policy behind the low-cost bimanual robot ALOHA. Executing chunks removes the stall
(17.6 measures it). Chunks also create a new failure, which a small 2-D reaching task (17.1) shows in a picture:
when the demonstrations go two ways round an obstacle, a chunk predicted by regression is a plan *between* the two
ways, straight into the obstacle. ACT's answer is a latent variable that picks the plan.

**What the policies see.** As in Part 16, the simulator's state, handed over as numbers (16.1); cameras come in
Part 19.

**What you build**

* Chunks of demonstrations, padded and masked at episode ends, and a chunk regressor; its averaged plan, and its
  collision rate against the chunk's length.
* ACT: a conditional VAE whose encoder sees the demonstrated chunk and whose transformer decoder predicts a chunk
  from the observation and a latent $z$. Its latent space, opened up: where left and right plans live, what $z = 0$
  decodes to, and what the KL weight does.
* Three ways to execute chunks (open loop, receding horizon, temporal ensembling), and where the third fails.
* The comparison on pick-and-place, with the controls that say *what* in ACT helps there.

**Notation.** $o_t$ is the observation at step $t$, $a_t$ the action, $H$ the chunk length (the **horizon**,
16 here), $a_{t:t+H}$ the chunk $a_t, \dots, a_{t+H-1}$. $z$ is the latent, $q(z \mid o, a_{t:t+H})$ the encoder's
posterior, $\mathcal N(0, I)$ the prior, $\beta$ the weight of the KL term (the usual letter for it; it is not
DAgger's mixing probability of 16.6). On the reaching task an action is a velocity in the unit square (one step
lasts 0.05 s); on pick-and-place it is the hand displacement and the grip, as in Part 16.
"""))

CELLS.append(video(17))

# ------------------------------------------------------------------------------------------------------ 17.1
CELLS.append(md(r"""
## 17.1 Two ways round

The reaching task: a point starts at the bottom of the unit square and must reach the goal at the top without
touching the disc in the middle. Its observation is $[x, y, x_\text{goal}, y_\text{goal}]$, its action a velocity
(clipped to length 1, held for 0.05 s). The expert's demonstrations share a **stem**, a wobbly climb whose wobble
says nothing about where it will go, and then **fork late**, at step 9 (the decision is action 8), turning sharply
to the left or to the right of the disc. Half the 200 demonstrations go each way.

Look at what the data says at the decision.
"""))

CELLS.append(code(r"""
from r101.learn import hub
from r101.envs.reach2d import START, GOAL, OBSTACLE, Reach2D, rollout, draw, draw_paths

p17_demos, _, _ = hub.load_demos("reach_demos.npz")                    # 200 expert episodes, 100 each way
p17_first = np.flatnonzero(np.diff(p17_demos["episode"], prepend=-1))   # the first row of each episode
p17_t = np.arange(len(p17_demos["episode"])) - p17_first[p17_demos["episode"]]   # each row's step in its episode
p17_side = p17_demos["side"][p17_demos["episode"]]                      # each row's side: -1 left, +1 right
P17_LEFT, P17_RIGHT = PALETTE[0], PALETTE[1]                             # blue: passes left; orange: passes right
P17_BETWEEN = INK                     # black: between the two ways (an average of them, a collision, z = 0)

p17_decide = p17_t == 8                                                 # the rows of the decision step
p17_left_a = p17_demos["action"][p17_decide & (p17_side == -1)].mean(0)
p17_right_a = p17_demos["action"][p17_decide & (p17_side == 1)].mean(0)
print("rows:", len(p17_demos["obs"]), " episodes:", len(p17_demos["side"]))
print("decision step, mean action of the left demonstrations (vx, vy): ", p17_left_a.round(2))
print("decision step, mean action of the right demonstrations (vx, vy):", p17_right_a.round(2))
print("the average of the two:                                         ", ((p17_left_a + p17_right_a) / 2).round(2))

fig, (ax, bx) = plt.subplots(1, 2, figsize=(10, 4.6))
draw(ax)
for side, colour in ((-1, P17_LEFT), (1, P17_RIGHT)):
    episodes = np.flatnonzero(p17_demos["side"] == side)[:25]
    paths = [p17_demos["obs"][p17_demos["episode"] == e, :2] for e in episodes]
    draw_paths(ax, paths, color=colour, label="passes left" if side < 0 else "passes right")
    ax.plot(*p17_demos["obs"][p17_decide & (p17_side == side), :2].T, ".", color=colour, ms=3)
finish(ax, "50 demonstrations; dots: where the decision is taken")
ax.legend(loc="lower left")
for side, colour in ((-1, P17_LEFT), (1, P17_RIGHT)):
    a = p17_demos["action"][p17_decide & (p17_side == side)]
    bx.scatter(*a.T, s=12, color=colour, alpha=0.6, label="left" if side < 0 else "right")
bx.scatter(*((p17_left_a + p17_right_a) / 2), marker="x", s=90, color=P17_BETWEEN, label="their average")
bx.set(xlim=(-1.1, 1.1), ylim=(-0.2, 1.1), aspect="equal")
finish(bx, "The actions at the decision step", "vx", "vy")
plt.tight_layout(); plt.show()
"""))

CELLS.append(md(r"""
At the decision the data has two clusters of actions, one per side, and nothing in the observation separates
them: a point on the stem about to turn left looks like one about to turn right. A network trained by regression
on these pairs has one output per observation, and the loss is smallest between the clusters. With the squared
error that is the average; with the absolute error (L1, used later in this Part) it is a median per number, which
with two equal clusters can sit anywhere between them. Either way the prediction goes **straight up**, which is
neither demonstrated action.

Single-step cloning, as in Part 16, trained on these demonstrations, is such a network. Train it (it takes
seconds), ask it what to do at the decision step, and then let it drive.
"""))

CELLS.append(code(r"""
from r101.learn.bc import bc_train

torch.set_num_threads(2)
p17_n = scaled(100, 5)                                                  # evaluation episodes (5 in fast mode)
print(f"training single-step cloning as in Part 16 (an MLP, {scaled(60, 2)} epochs, mean squared error, "
      "training seed 1): "
      + ("about 3 to 6 s on the build machine's CPU, under load (a laptop may differ) ..." if not FAST
         else "a second or two (fast mode) ..."))
p17_bc, _, _, p17_bc_log = bc_train(p17_demos["obs"], p17_demos["action"], scaled(60, 2), 256, 1e-3, (256, 256),
                                    "cpu", seed=1, loss="mse")         # the settings of the shipped reach_bc.pt
print(f"done in {p17_bc_log['seconds']:.0f} s")

print("sideways speed vx, mean over the demonstrations' states of each side, at each step:")
print("step   demonstrated (left, right)   cloning's prediction there (left, right)")
for k in (7, 8, 9, 10):
    rows = [(p17_t == k) & (p17_side == s) for s in (-1, 1)]
    shown = [p17_demos["action"][r, 0].mean() for r in rows]
    cloned = [p17_bc(p17_demos["obs"][r])[:, 0].mean() for r in rows]
    print(f"{k:4d}   {shown[0]:+.2f}  {shown[1]:+.2f}                {cloned[0]:+.2f}  {cloned[1]:+.2f}")

p17_bc_run = rollout(p17_bc, p17_n, seed=12345)                        # fresh starts, one action per step
print(f"closed loop, {p17_n} episodes: success {p17_bc_run['success']:.2f}, collision {p17_bc_run['collision']:.2f}, "
      f"left {np.mean(p17_bc_run['sides'] == -1):.2f}, right {np.mean(p17_bc_run['sides'] == 1):.2f}")
"""))

CELLS.append(code(r"""
fig, ax = plt.subplots(figsize=(4.6, 4.6))
draw(ax)
shown = 0
for side, colour in ((-1, P17_LEFT), (1, P17_RIGHT)):
    paths = [p for p, s in zip(p17_bc_run["paths"], p17_bc_run["sides"]) if s == side][:20]
    draw_paths(ax, paths, color=colour)
    shown += len(paths)
finish(ax, f"Single-step cloning, closed loop: {shown} episodes")
plt.show()
"""))

CELLS.append(md(r"""
**What to notice**

* At step 8, the decision, cloning predicts the same sideways speed, close to zero, on the states of left and of
  right demonstrations: it cannot tell them apart and predicts the average, as regression must.
* One step later the demonstrations' own first move to the side shows in the observation, and cloning leans the
  same way, about half as fast; at step 10 it matches the demonstrations. The side it takes is decided by where
  the state is, not by the network committing.
* So in closed loop it succeeds in every one of the 100 episodes, on both sides. It acts again at every step: a
  point a hair off the centre line looks a little more like the demonstrations of that side, the next
  prediction leans that way, the next more, and **feedback** carries it round. A single-step policy at a late fork
  is not killed by averaging; Part 16's problem with it was compounding error, not this.

The averaging becomes fatal the moment the policy has to commit to more than one step at once.
"""))

CELLS += quiz_cells("17.1",
    "Demonstrations of a reaching motion all start at the same pose and go round a pillar: half pass it on the left, "
    "half on the right, with nothing in the start observation that tells which. A network is trained by mean "
    "squared error to output the whole 2-second trajectory from the start observation, and the robot then executes "
    "that trajectory without looking. What does it do?",
    ["It drives at the pillar, because squared error is lowest at the mean of the two paths, which runs through it",
     "It picks one of the two demonstrated paths at random each time it is run, so it succeeds every time",
     "It follows the side that appears slightly more often in the data, since regression picks the most "
     "frequent answer",
     "It succeeds, because a small offset at the start tips its prediction to one side and feedback carries it "
     "round"], "A",
    "With one output per observation and a squared error, the best constant answer for the start observation is "
    "the mean of the demonstrated trajectories, and here the mean of a left path and a right path goes through "
    "the pillar. Picking one path at random is what a policy that samples does (ACT with a sampled latent, or the "
    "diffusion policies of Part 18): regression has no randomness to pick with. 'The most frequent answer' is what "
    "a classifier's argmax does; a regression's mean moves only a little towards the bigger group. Feedback rescues "
    "a policy that acts again at every step, as single-step cloning did on the reaching task; executed without "
    "looking, the trajectory gets no feedback.")

# ------------------------------------------------------------------------------------------------------ 17.2
CELLS.append(md(r"""
## 17.2 Predict a chunk

A chunk policy maps an observation to the next $H$ actions,

$$\pi(o_t) = \hat a_{t:t+H} = (\hat a_t, \hat a_{t+1}, \dots, \hat a_{t+H-1}),$$

and the robot executes some or all of them before it asks again. Why would that help?

* **Fewer decisions.** Cloning's errors compound because every step is a fresh decision made from a state that the
  last decision's error moved. A chunk of 16 executed whole makes one decision every 16 steps.
* **Consistency within a chunk.** A demonstrator does not re-decide at 20 Hz. A pause, a slow approach or a firm
  close is a pattern over many steps; a chunk can reproduce it, while one-step predictions each see only "now".
* **Time to think.** While a chunk is being executed, the next one can be computed (17.7).

The data for a chunk policy: for every row $t$ of a demonstration, the chunk of its next $H$ actions. Near the
end of an episode fewer than $H$ remain. The remaining places are **padded** (here: the episode's last action
repeated) and **masked**, so that the loss ignores them: the network should not learn to predict actions the
demonstrator never took.
"""))

CELLS += exercise_cells("17.1",
    r"""
### Exercise 17.1 · One padded chunk

Implement `my_pad_chunk(actions, start, horizon)`. `actions` is a `(T, a)` array: the actions of one
demonstration, in time order. Return `(chunk, mask)`:

* `chunk`, shape `(horizon, a)`: the actions from row `start` on, `actions[start], actions[start + 1], ...`, and,
  where the episode has ended, its **last** action repeated;
* `mask`, shape `(horizon,)`, booleans: `True` exactly at the padded places.

Leave `actions` unchanged.
""",
    r"""
def my_pad_chunk(actions, start, horizon):
    actions = np.asarray(actions, dtype=float)
    # YOUR CODE HERE
    raise NotImplementedError
""",
    r"""
def _tests(fn):
    acts = np.array([[0.3, -0.7], [0.5, 0.2], [-0.4, 0.9], [0.8, -0.1], [-0.6, -0.5]])   # T = 5, a = 2, all different
    before = acts.copy()
    out = fn(acts, 3, 4)
    assert out is not None and len(out) == 2, "return two things: (chunk, mask)"
    chunk, mask = np.asarray(out[0], dtype=float), np.asarray(out[1])
    assert np.array_equal(acts, before), "the actions were modified; build a new array instead"
    assert chunk.shape == (4, 2), f"the chunk should have shape (horizon, a) = (4, 2), got {chunk.shape}"
    assert mask.shape == (4,), f"the mask should have shape (horizon,) = (4,), got {mask.shape}"
    assert mask.dtype == bool, f"the mask should hold booleans, got dtype {mask.dtype}"
    # rows 3 and 4 exist; the last two places are padding
    assert not np.allclose(chunk[0], acts[4]), (
        "chunk[0] is actions[start + 1]: the chunk starts with the action at row start itself")
    assert np.allclose(chunk[:2], acts[3:5]), "the first places should be actions[start], actions[start + 1], ..."
    assert not np.allclose(chunk[2:], 0.0), "the padding is zeros: repeat the episode's last action instead"
    assert not np.allclose(chunk[2:], acts[3]), (
        "the padding repeats actions[start]: repeat the episode's last action, actions[-1]")
    assert np.allclose(chunk[2:], acts[4]), "past the episode's end, repeat its last action"
    assert not np.array_equal(mask, [True, True, False, False]), (
        "the mask is inverted: True marks the padded places, which the loss must ignore")
    assert not np.array_equal(mask, [False, True, True, True]), (
        "the mask marks the episode's last real action as padding: row T - 1 is still a real action")
    assert np.array_equal(mask, [False, False, True, True]), f"mask: expected [F, F, T, T], got {mask.tolist()}"
    # no padding at all
    chunk, mask = (np.asarray(x) for x in fn(acts, 0, 3))
    assert np.allclose(chunk, acts[:3]) and not mask.any(), "with enough actions left there is no padding"
    # only the last action is left
    chunk, mask = (np.asarray(x) for x in fn(acts, 4, 3))
    assert np.allclose(chunk, acts[[4, 4, 4]]) and mask.tolist() == [False, True, True], (
        f"from the last row: expected the last action three times and mask [F, T, T], got {mask.tolist()}")
""",
    r"""
def my_pad_chunk(actions, start, horizon):
    actions = np.asarray(actions, dtype=float)
    rows = start + np.arange(horizon)              # the rows the chunk would read
    mask = rows > len(actions) - 1                 # past the last row: padding
    chunk = actions[np.minimum(rows, len(actions) - 1)]
    return chunk, mask
""", "my_pad_chunk")

CELLS.append(md(r"""
The package's version does the same for every row of a whole dataset at once, never letting a chunk run into the
next episode (the rows of all episodes are stacked, so "the end" is each row's own episode's end).
"""))

CELLS.append(src("learn.act", "make_chunks"))

CELLS.append(code(r"""
p17_obs, p17_chunks, p17_pad = make_chunks(p17_demos["obs"], p17_demos["action"], p17_demos["episode"], 16)
print("observations", p17_obs.shape, " chunks", p17_chunks.shape, " pad mask", p17_pad.shape)
p17_last = p17_first[1] - 1                                             # the last row of the first episode
print("padded places in the chunks of that episode's last 4 rows:", p17_pad[p17_last - 3:p17_last + 1].sum(1))
print("share of all chunk places that are padding:", f"{p17_pad.mean():.3f}")
"""))

CELLS.append(md(r"""
The simplest chunk policy is an MLP whose last layer has $H \times a$ outputs, reshaped into the chunk:
`ChunkMLP`. It has no latent, so for each observation it has exactly one plan.
"""))

CELLS.append(src("learn.act", "ChunkMLP"))

CELLS.append(md(r"""
It trains with `act_train` (shown in 17.3, where its latent matters; for `ChunkMLP` it is plain regression with the
L1 loss over the unpadded places). To run a chunk policy one step at a time, `ChunkExecutor` (shown in 17.4) keeps
the current plan and hands out its actions; with `mode="receding", execute=16` it runs each 16-step plan to its
end, **open loop**, before it plans again.

These networks are tiny, so everything here runs on the CPU, as the checkpoints were built (each file stores its
`device`); the thread count is set to 2, the setting every checkpoint was built with (each file stores `threads`).
"""))

CELLS.append(code(r"""
from r101.learn.act import act_train, act_chunk_fn, ChunkExecutor    # sources in 17.3 and 17.4

torch.set_num_threads(2)
P17_H = 16
p17_epochs = scaled(100, 2)                                             # 2 in fast mode
print(f"training a ChunkMLP on both sides ({p17_epochs} epochs): "
      + ("about 6 to 9 s on the build machine's CPU, under load (a laptop may differ) ..." if not FAST
         else "a second or two (fast mode) ..."))
p17_chunk_mlp, p17_chunk_norms, p17_chunk_log = act_train(
    p17_demos["obs"], p17_demos["action"], p17_demos["episode"], P17_H, epochs=p17_epochs, use_latent=False,
    device="cpu", seed=0)
print(f"done in {p17_chunk_log['seconds']:.0f} s; L1 per action number: {p17_chunk_log['recon'][0]:.3f} -> "
      f"{p17_chunk_log['recon'][-1]:.3f} (in units of the actions' standard deviation)")

p17_chunk_plan = act_chunk_fn(p17_chunk_mlp, p17_chunk_norms, sample_z=False)   # obs -> (16, 2) actions
p17_chunk_run = rollout(ChunkExecutor(p17_chunk_plan, P17_H, mode="receding", execute=16), p17_n, seed=12345)
print(f"each plan run open loop, {p17_n} episodes: success {p17_chunk_run['success']:.2f}, "
      f"collision {p17_chunk_run['collision']:.2f}")
"""))

CELLS.append(md(r"""
Is the obstacle the problem, or the two sides? The control: the same network, the same settings, trained on
demonstrations that all pass on the **left**.
"""))

CELLS.append(code(r"""
from r101.envs.reach2d import collect_reach_demos

p17_left_demos = collect_reach_demos(scaled(200, 10), seed=0, sides=(-1,))   # 200 demonstrations, all on the left
print(f"training a ChunkMLP on {len(p17_left_demos['side'])} demonstrations, all on the left ({p17_epochs} epochs): "
      + ("about 7 to 11 s on the build machine's CPU, under load (a laptop may differ) ..." if not FAST
         else "a second or two (fast mode) ..."))
p17_left_mlp, p17_left_norms, _ = act_train(p17_left_demos["obs"], p17_left_demos["action"],
                                            p17_left_demos["episode"], P17_H, epochs=p17_epochs,
                                            use_latent=False, device="cpu", seed=0)
p17_left_plan = act_chunk_fn(p17_left_mlp, p17_left_norms, sample_z=False)
p17_left_run = rollout(ChunkExecutor(p17_left_plan, P17_H, mode="receding", execute=16), p17_n, seed=12345)
print(f"one side only, open loop, {p17_n} episodes: success {p17_left_run['success']:.2f}, "
      f"collision {p17_left_run['collision']:.2f}")
"""))

CELLS.append(code(r"""
def p17_open_loop(plan_fn, start=START):
    '''Positions (T, 2) and the plans made, running plan_fn's 16-step plans to their ends from `start`.'''
    env = Reach2D(); obs = env.reset(start=start)
    path, plans, done = [env.pos.copy()], [], False
    while not done:
        plan = plan_fn(obs)
        plans.append((env.pos.copy(), plan))
        for a in plan:
            obs, _, done, info = env.step(a)
            path.append(env.pos.copy())
            if done:
                break
    return np.array(path), plans, info


p17_clip_runs = [p17_open_loop(p17_chunk_plan), p17_open_loop(p17_left_plan)]
fig, axes = plt.subplots(1, 2, figsize=(6.4, 3.4), dpi=75)       # one figure for the whole clip
artists = []
for ax, title, colour in zip(axes, ["trained on both sides", "trained on the left only"], [P17_BETWEEN, P17_LEFT]):
    draw(ax); ax.set_title(title, fontsize=10)
    ghost, = ax.plot([], [], "o", ms=3, color=colour, alpha=0.35)       # the plan being executed, step by step
    trail, = ax.plot([], [], color=colour, lw=2)
    dot, = ax.plot([], [], "o", ms=7, color=colour, zorder=4)            # above the obstacle (a collision's X)
    artists.append((ghost, trail, dot))
plt.tight_layout()
frames = []
for k in range(max(len(p) for p, _, _ in p17_clip_runs)):
    for (path, plans, info), (ghost, trail, dot) in zip(p17_clip_runs, artists):
        j = min(k, len(path) - 1)
        origin, plan = plans[min(j // 16, len(plans) - 1)]
        ghost.set_data(*(origin + 0.05 * np.cumsum(np.clip(plan, -1, 1), axis=0)).T)  # where the plan says to go
        trail.set_data(*path[:j + 1].T); dot.set_data([path[j, 0]], [path[j, 1]])
        if j == len(path) - 1 and info["collided"]:
            dot.set_marker("X")
    frames.append(fig_to_frame(fig))
plt.close(fig)
print("both sides:", "collided" if p17_clip_runs[0][2]["collided"] else "reached the goal",
      "after", len(p17_clip_runs[0][0]) - 1, "steps;  left only:",
      "collided" if p17_clip_runs[1][2]["collided"] else "reached the goal", "after", len(p17_clip_runs[1][0]) - 1, "steps")
show_video(frames + [frames[-1]] * 15, fps=10, width=480)
"""))

CELLS.append(md(r"""
**What to notice**

* Trained on both sides, the chunk regressor collides in nearly every episode; trained on one side, the same
  network with the same settings succeeds in every one. The obstacle is not the problem: **two ways round** is.
* In the clip the faint dots are the plan being executed. The first plan, made at the start, climbs straight up
  and keeps going, between the left plan and the right plan, and ends in the disc. It is executed without looking,
  so nothing can tip it to a side as feedback tipped the single-step policy.

The longer the chunk, the longer the stretch run blind. The next cell trains the same regressor with shorter
chunks (1, 2, 4 and 8 steps, each run open loop to its end).
"""))

CELLS.append(code(r"""
print(f"training four more ChunkMLPs (chunks of 1, 2, 4 and 8 steps, {p17_epochs} epochs each): "
      + ("about 25 to 35 s on the build machine's CPU, under load (a laptop may differ) ..." if not FAST
         else "a few seconds (fast mode) ..."))
p17_by_h = {}
for h in (1, 2, 4, 8):
    model, norms, _ = act_train(p17_demos["obs"], p17_demos["action"], p17_demos["episode"], h, epochs=p17_epochs,
                                use_latent=False, device="cpu", seed=0)
    p17_by_h[h] = rollout(ChunkExecutor(act_chunk_fn(model, norms, sample_z=False), h, mode="receding", execute=h),
                          p17_n, seed=12345)
p17_by_h[16] = p17_chunk_run
for h, r in p17_by_h.items():
    print(f"chunk of {h:2d}: success {r['success']:.2f}  collision {r['collision']:.2f}")

fig, ax = plt.subplots(figsize=(6, 3.4))
hs = list(p17_by_h)
ax.plot(hs, [p17_by_h[h]["success"] for h in hs], "o-", color=PALETTE[2], label="success")
ax.plot(hs, [p17_by_h[h]["collision"] for h in hs], "s-", color=P17_BETWEEN, label="collision")
ax.set_xscale("log", base=2); ax.set_xticks(hs, [str(h) for h in hs]); ax.set_ylim(-0.03, 1.03)
finish(ax, "Chunk regression on two-sided data, each chunk run open loop", "chunk length H (steps)",
       f"share of {p17_n} episodes")
plt.show()
"""))

CELLS.append(md(r"""
This is one training seed. The registry that built the checkpoints (`tools/train/nb4.py reach_chunk`) ran the
same sweep on three seeds. The shipped `reach_chunk.pt` holds seed 0's networks, and under
`metrics["seed_runs"]` the sweep's results on all three seeds (the registry's recorded runs; the file states their
source):
"""))

CELLS.append(code(r"""
# success, open loop, 100 episodes each, on the registry's three training seeds: read from reach_chunk.pt
p17_chunk_seeds = hub.load_checkpoint("reach_chunk.pt")["metrics"]["seed_runs"]
print(f"training seeds {p17_chunk_seeds['seeds']}; the shipped networks are seed {p17_chunk_seeds['shipped']}")
for h in (1, 2, 4, 8, 16):
    print(f"chunk of {h:2d}: success on the three seeds =",
          "  ".join(f"{v:.2f}" for v in p17_chunk_seeds["by_horizon"][str(h)]["success"]))

p17_after = (p17_t >= 8) & (p17_t < 16)                                 # the decision and the 7 steps after it
p17_vy = p17_demos["action"][p17_after, 1].mean()                      # both sides together: what regression averages
print(f"\nupward speed vy over steps 8 to 15, mean of both sides: {p17_vy:.2f}; one step lasts 0.05 s, so an "
      f"averaged plan climbs about {0.05 * p17_vy:.3f} of the square per step")
print(f"height of the decision points (mean): {p17_demos['obs'][p17_decide, 1].mean():.2f};  "
      f"the disc's lowest point: {OBSTACLE[1] - OBSTACLE[2]:.2f}")
"""))

CELLS.append(md(r"""
**What to notice.** A chunk of one step is single-step cloning, and it succeeds. Collisions grow with the chunk
length on every seed, and from 8 steps on almost nothing gets through. Why there? Whatever the chunk length, some
chunk is planned on the stem, at or before the decision, where the regressor must put one plan for two kinds of
demonstration; that averaged plan climbs straight on, about 0.02 of the square per step (the last lines above),
and runs blind for up to $H$ steps. The disc's lowest point is about 0.14 above the decision points (printed):
4 blind steps stop short of it, 8 reach it. Short chunks give back the feedback, and with it
the single-step policy's weakness. **The thing that makes chunks worth having, committing to several steps, is exactly what makes the
average of two plans fatal.** A chunk policy needs a way to pick one plan.
"""))

# ------------------------------------------------------------------------------------------------------ 17.3
CELLS.append(md(r"""
## 17.3 A latent that picks the plan: ACT

You know the conditional VAE. ACT (Zhao, Kumar, Levine and Finn, 2023, *Learning Fine-Grained Bimanual Manipulation
with Low-Cost Hardware*) makes the chunk predictor the **decoder** of one:

* **Encoder**, used only in training: a transformer over the tokens $[\text{CLS}, o_t, a_t, \dots, a_{t+H-1}]$. It
  sees the demonstrated chunk, so it knows which way the demonstrator went, and summarises that in the posterior
  $q(z \mid o_t, a_{t:t+H}) = \mathcal N(\mu, \operatorname{diag} \sigma^2)$, read off the CLS token.
* **Decoder**: $H$ learned queries, one per step of the chunk, attend to each other and, by cross-attention, to two
  memory tokens, the observation and $z$; each query's output becomes one action.
* **Loss**: L1 between predicted and demonstrated chunk over the unpadded places, plus $\beta$ times the KL of the
  posterior from the prior $\mathcal N(0, I)$:

$$\mathcal L = \frac{1}{|\text{valid}|}\sum_{\text{valid}} \big|\hat a - a\big| \;+\; \beta\,
\mathrm{KL}\big(q(z \mid o, a_{t:t+H}) \,\big\|\, \mathcal N(0, I)\big).$$

In training the decoder gets $z$ drawn from the posterior, so "left or right" no longer has to be averaged: it
arrives through $z$. At test time there is no chunk to encode. The paper sets $z$ to the prior's mean,
**$z = 0$**, "to deterministically decode", and weighs the KL by $\beta = 10$. The alternative is to **sample**
$z \sim \mathcal N(0, I)$ for every chunk. Both are measured below.
"""))

CELLS.append(src("learn.act", "ACT"))

CELLS.append(src("learn.act", "act_loss", "act_train", "act_chunk_fn"))

CELLS.append(md(r"""
`act_loss` has no default for `beta`, deliberately: the right weight depends on the task, as you will see. The
shipped `reach_act` uses $\beta = 0.01$, `d_model` 32 and 40 epochs. Its training is longer than a cell should
run (with `TRAIN = True` the cell prints how long the shipped run took), so by default the checkpoint is loaded
(`hub.load_checkpoint` first checks that the file is there and was written with these settings).
"""))

CELLS.append(code(r"""
from r101.learn.act import load_act
from r101.learn.bc import Normalizer          # act_train above standardises with it (Part 16 shows its source)

p17_act_settings = {"horizon": 16, "epochs": 40, "beta": 0.01, "d_model": 32}
if TRAIN:
    p17_act_epochs = scaled(40, 2)                                      # 2 in fast mode
    p17_act_shipped = hub.load_checkpoint("reach_act.pt")["metrics"]
    print(f"training ACT on the reaching task ({p17_act_epochs} epochs, beta 0.01); the shipped run's 40 epochs took "
          f"{p17_act_shipped['train_wall_seconds']:.0f} s of wall time on {p17_act_shipped['threads']} threads of the "
          "build machine, under load (a laptop may differ) ...")
    torch.set_num_threads(2)
    p17_act, p17_act_norms, p17_act_log = act_train(
        p17_demos["obs"], p17_demos["action"], p17_demos["episode"], 16, p17_act_epochs, beta=0.01, d_model=32,
        device="cpu", seed=2)
    p17_act_metrics = None                                              # measured below instead
    print(f"done in {p17_act_log['seconds']:.0f} s; final KL {p17_act_log['kl'][-1]:.2f} nats")
else:
    hub.load_checkpoint("reach_act.pt", p17_act_settings)               # missing or stale: a clear error
    p17_act, p17_act_norms, _, p17_act_metrics = load_act(hub.require("reach_act.pt"), device="cpu")
    print(f"loaded reach_act.pt: stored success {p17_act_metrics['success']:.2f} (z sampled per chunk, open loop); "
          f"final KL {p17_act_metrics['kl']:.2f} nats; L1 {p17_act_metrics['recon']:.3f}")
print("parameters:", sum(p.numel() for p in p17_act.parameters()))
"""))

CELLS.append(md(r"""
### Opening up the latent space

Encode every demonstration row on the stem (the 9 steps before the fork) with its own demonstrated chunk, and look
at the posterior means. The latent has 16 dimensions; the KL per dimension says which ones carry anything.
"""))

CELLS.append(code(r"""
with torch.no_grad():
    p17_mu, p17_logvar = p17_act.encode(torch.as_tensor(p17_act_norms["obs"](p17_obs)),
                                        torch.as_tensor(p17_act_norms["act"](p17_chunks)), torch.as_tensor(p17_pad))
p17_mu, p17_logvar = p17_mu.numpy(), p17_logvar.numpy()
p17_kl_dim = (0.5 * (p17_mu**2 + np.exp(p17_logvar) - 1 - p17_logvar)).mean(0)   # KL of each dimension, nats
p17_used = np.argsort(p17_kl_dim)[::-1][:2]                            # the two dimensions with the most KL
p17_stem = p17_t < 9
print("KL per latent dimension (nats):", p17_kl_dim.round(3))
print("dimensions above 0.05 nats:", np.flatnonzero(p17_kl_dim > 0.05), f"  total {p17_kl_dim.sum():.2f} nats")

# u: the unit vector from the left side's mean posterior to the right side's (stem rows)
p17_mu_left, p17_mu_right = (p17_mu[p17_stem & (p17_side == s)].mean(0) for s in (-1, 1))
p17_u = (p17_mu_right - p17_mu_left) / np.linalg.norm(p17_mu_right - p17_mu_left)
p17_along = p17_mu[p17_stem] @ p17_u
print(f"stem rows along u: left mean {p17_mu_left @ p17_u:.2f}, right mean {p17_mu_right @ p17_u:.2f}; "
      f"sign of (mu . u) agrees with the side on {np.mean(np.sign(p17_along) == p17_side[p17_stem]):.3f} of rows")

fig, (ax, bx) = plt.subplots(1, 2, figsize=(10, 3.8))
for s, colour in ((-1, P17_LEFT), (1, P17_RIGHT)):
    m = p17_mu[p17_stem & (p17_side == s)]
    ax.scatter(m[:, p17_used[0]], m[:, p17_used[1]], s=5, alpha=0.4, color=colour, label="left" if s < 0 else "right")
    bx.hist(p17_along[p17_side[p17_stem] == s], bins=40, color=colour, alpha=0.7)
ax.scatter(0, 0, marker="+", s=150, color=INK, label="z = 0, the prior's mean")
finish(ax, "Posterior means on the stem", f"z[{p17_used[0]}]", f"z[{p17_used[1]}]")
bx.axvline(0, color=INK, lw=1.5)
finish(bx, "The same, along u (the line from left to right)", "mu . u", "rows")
plt.tight_layout(); plt.show()
"""))

CELLS.append(md(r"""
Now the decoder. From the start observation, decode the plan for $z = s\,u$ with $s$ running from $-2$ to $2$
(the prior's standard deviation is 1), run each plan open loop, and colour it by $s$.
"""))

CELLS.append(code(r"""
from matplotlib.colors import LinearSegmentedColormap

p17_x0 = torch.as_tensor(p17_act_norms["obs"](np.concatenate([START, GOAL])[None]))
p17_sweep = np.linspace(-2, 2, 21)
p17_s_colours = LinearSegmentedColormap.from_list("left_to_right", [P17_LEFT, MUTED, P17_RIGHT])   # s < 0 .. s > 0
fig, ax = plt.subplots(figsize=(5.2, 4.6))
draw(ax)
p17_sweep_ends = []
for s in p17_sweep:
    with torch.no_grad():
        plan = p17_act.decode(p17_x0, torch.as_tensor((s * p17_u)[None], dtype=torch.float32)).numpy()[0]
    env = Reach2D(); env.reset(start=START); path, hit = [env.pos.copy()], False
    for a in np.clip(p17_act_norms["act"].inverse(plan), -1, 1):
        _, _, done, info = env.step(a); path.append(env.pos.copy()); hit |= info["collided"]
        if done:
            break
    p17_sweep_ends.append((s, env.pos[0], hit))
    colour = INK if abs(s) < 1e-9 else p17_s_colours((s + 2) / 4)        # s = 0, the prior's mean, in black
    ax.plot(*np.array(path).T, color=colour, lw=2.5 if abs(s) < 1e-9 else 1.5)
    ax.plot(*path[-1], "X" if hit else "o", ms=9 if hit else 6, color=P17_BETWEEN if hit else colour, mec=INK,
            mew=0.8, zorder=4)                                     # above the obstacle, which draw() puts at 3
fig.colorbar(plt.cm.ScalarMappable(cmap=p17_s_colours, norm=plt.Normalize(-2, 2)), ax=ax, label="s, where z = s u",
             shrink=0.8)
finish(ax, "Plans from the start, z = s u (black: s = 0; X: a collision)")
plt.show()
print("s:        ", " ".join(f"{s:+.1f}" for s, _, _ in p17_sweep_ends))
print("plan ends:", " ".join("  hit" if hit else (" left" if x < 0.5 else "right") for _, x, hit in p17_sweep_ends))
"""))

CELLS.append(md(r"""
**What to notice**

* Only a couple of the 16 dimensions carry KL; the rest sit at the prior. The KL switched them off: the latent
  keeps what the decoder needs and nothing else.
* On the stem, left demonstrations and right demonstrations land in two separate clusters, on opposite sides of
  the origin along $u$: the sign of $\mu \cdot u$ is the side for every row. The posterior has learned the one
  thing the observation does not say.
* Decoded, every negative $s$ gives a plan round the left, every positive $s$ a plan round the right. The switch
  happens at the origin, and $z = 0$ itself, the prior's mean, sits **on the boundary** between the two clusters
  (the middle entry of the printed row).

So what does each test-time choice of $z$ do?
"""))

CELLS.append(code(r"""
p17_act_sampled = rollout(ChunkExecutor(act_chunk_fn(p17_act, p17_act_norms, sample_z=True, seed=12345), 16,
                                        mode="receding", execute=16), p17_n, seed=12345)
p17_act_zero = rollout(ChunkExecutor(act_chunk_fn(p17_act, p17_act_norms, sample_z=False), 16,
                                     mode="receding", execute=16), p17_n, seed=12345)
print(f"plans run open loop, {p17_n} episodes:")
for name, r in (("z sampled for every chunk", p17_act_sampled), ("z = 0 (the paper's choice)", p17_act_zero)):
    print(f"ACT, {name:27s}: success {r['success']:.2f}  collision {r['collision']:.2f}  "
          f"left {np.mean(r['sides'] == -1):.2f}  right {np.mean(r['sides'] == 1):.2f}")

fig, axes = plt.subplots(1, 2, figsize=(8.4, 4.4))
for ax, (title, r) in zip(axes, (("z sampled per chunk", p17_act_sampled), ("z = 0", p17_act_zero))):
    draw(ax)
    for side, colour, name in ((-1, P17_LEFT, "passed left"), (1, P17_RIGHT, "passed right"),
                               (0, P17_BETWEEN, "collided")):
        draw_paths(ax, [p for p, s in zip(r["paths"], r["sides"]) if s == side][:20], color=colour, label=name)
    finish(ax, title)
    ax.legend(loc="lower left", fontsize=8)
fig.suptitle("ACT on the reaching task, plans run open loop (at most 20 paths of each kind)")
plt.tight_layout(); plt.show()
"""))

CELLS.append(md(r"""
The registry trained ACT on three seeds (100 episodes each). The shipped `reach_act.pt` holds seed 2's network,
and under `metrics["seed_runs"]` the results of all three seeds (recorded runs, whose source the file states):
"""))

CELLS.append(code(r"""
# ACT on the reaching task, beta 0.01, plans run open loop, on the registry's three training seeds: read from reach_act.pt
p17_reach_m = hub.load_checkpoint("reach_act.pt")["metrics"]
p17_reach_seeds = p17_reach_m["seed_runs"]
print(f"training seeds {p17_reach_seeds['seeds']}; the shipped network is seed {p17_reach_seeds['shipped']}")
for name, r in (("z sampled per chunk", p17_reach_seeds), ("z = 0", p17_reach_seeds["zero_z"])):
    print(f"{name:20s} success on the three seeds =", "  ".join(f"{v:.2f}" for v in r["success"]))
"""))

CELLS.append(md(r"""
**What to notice**

* With $z$ sampled for every chunk ACT succeeds in most episodes and uses **both** sides: each draw lands on one
  side of the boundary and the decoder turns it into a clean plan round that side. The few collisions fit draws
  that land near the boundary (in the sweep only $s$ near 0 hits the disc), a reading this cell does not test.
* With $z = 0$ the policy is deterministic, and what it does is an accident of training: here it goes left in
  about half the episodes, right in a few, and collides in the rest, because $z = 0$ decodes to the left plan
  for some observations and to the colliding boundary for others. Across seeds $z = 0$ succeeds anywhere from
  about half the time to three quarters. **At a two-way fork, $z = 0$ is not a reliable choice.** In the paper it gives one
  deterministic, typical execution, which is what you want when the demonstrations vary around one way of doing a
  task. When they split into two ways, the prior's mean is the point between them.

### The KL weight

What decides whether the latent is used at all? $\beta$ prices every nat of information $z$ carries about the
chunk; the L1 term pays for every plan the decoder gets wrong. Encoding the side is worth it only if it saves more
L1 than it costs: $\beta \cdot \mathrm{KL} < \Delta L_1$. The shipped file also stores the same network trained
with $\beta = 10$, the paper's weight, as a control.
"""))

CELLS.append(code(r"""
if p17_act_metrics is not None:
    p17_collapsed = p17_act_metrics["collapsed"]          # the same network, epochs and data, beta = 10
    p17_l1_saved = p17_collapsed["recon"] - p17_act_metrics["recon"]
    print(f"beta = 0.01: KL {p17_act_metrics['kl']:.2f} nats, L1 {p17_act_metrics['recon']:.3f}, "
          f"success {p17_act_metrics['success']:.2f}, gap between the sides along u {p17_act_metrics['posterior']['gap']:.2f}")
    print(f"beta = 10:   KL {p17_collapsed['kl']:.5f} nats, L1 {p17_collapsed['recon']:.3f}, "
          f"success {p17_collapsed['success']:.2f} (z sampled), {p17_collapsed['zero_z']['success']:.2f} (z = 0), "
          f"gap {p17_collapsed['posterior']['gap']:.3f}")
    print(f"the latent saves {p17_l1_saved:.3f} of L1 for {p17_act_metrics['kl']:.2f} nats: "
          f"at first order it pays for itself while beta < {p17_l1_saved / p17_act_metrics['kl']:.2f}")
    p17_c8 = p17_collapsed["execute_8"]
    print(f"beta = 10, re-planning every 8 steps: success {p17_c8['success']:.2f} (left {p17_c8['left']:.2f}, "
          f"right {p17_c8['right']:.2f})")
    p17_c8_seeds = p17_reach_seeds["collapsed"]["execute_8"]               # the three seeds, from reach_act.pt
    print(f"beta = 10, re-planning every 8 steps, on training seeds {p17_reach_seeds['seeds']}:")
    for key in ("success", "left", "right"):
        print(f"   {key:8s}", "  ".join(f"{v:.2f}" for v in p17_c8_seeds[key]))
else:
    print("TRAIN = True: the beta = 10 control is not retrained here; run python tools/train/nb4.py reach_act for "
          f"it (the shipped file's run, with its evaluations, took "
          f"{hub.load_checkpoint('reach_act.pt')['metrics']['wall_seconds'] / 60:.0f} minutes of wall time on the "
          "build machine, under load; a laptop may differ)")
"""))

CELLS.append(md(r"""
**What to notice.** With the paper's $\beta = 10$ the KL goes to essentially zero: the posterior ignores the chunk,
the gap between the sides vanishes, $z$ carries nothing, and with its plans run to their end ACT collides like the
chunk regressor of 17.2. That run is the fair ablation for "the latent is what helps": same network, same epochs,
same data, only $\beta$ differs. Re-planning every 8 steps lets the collapsed model through more often, on one
side only in the shipped file and on both on the other seeds; why a plan made again from nearer the fork gets round
is not measured (the later observation may already lean to one side). Without a latent, getting round depends on
such accidents of feedback; with one, it is a choice.
The side is worth about the printed L1 for about one nat, so a $\beta$ above roughly the printed break-even makes
encoding it a loss. That is a first-order estimate: it prices the KL of the $\beta = 0.01$ solution, and a cheaper
encoding of one binary choice may exist. Either way, on this task the break-even is far below 10. On ALOHA's tasks $\beta = 10$ worked; the right weight
depends on how much of the chunk the latent can explain. Here only the chunks planned on the stem (9 of about 40
rows per episode) depend on the hidden side, and a fork is one binary choice.
"""))

CELLS += quiz_cells("17.2",
    "You train ACT on demonstrations of opening a drawer, where operators differ only in speed and in how far they "
    "pull, and you raise the KL weight from 0.01 to 10. Which change do you expect?",
    ["The posterior moves towards the prior, z carries little about the chunk, and the decoder at z = 0 gives one "
     "typical, average-speed opening",
     "Training diverges: a weight of 10 on the KL makes the loss unbounded below, since the KL can be negative",
     "Sampled latents now produce a wider variety of speeds, because a larger weight forces z to carry more "
     "information about the chunk",
     "Nothing changes: the KL weight only matters at test time, when z is sampled from the prior instead of the "
     "posterior"], "A",
    "The weight prices information in z: raising it pushes q(z | o, chunk) towards N(0, I) until the latent carries "
    "little or nothing, and the decoder then predicts the chunk that is best on average for the observation. With "
    "variation in speed and distance around one way of opening, that average is a sensible typical opening, which "
    "is the situation where z = 0 and a large weight work (at a fork the same collapse averages two ways into one "
    "bad one). A KL divergence is never negative, so the loss cannot run away. A larger weight carries less "
    "information, not more. And the weight acts during training, where it shapes both the encoder and what the "
    "decoder learns to expect from z.")

# ------------------------------------------------------------------------------------------------------ 17.4
CELLS.append(md(r"""
## 17.4 Executing chunks

A chunk policy still has to be run one step at a time. Three ways:

* **Open loop**: plan, execute all $H$ actions, plan again. Fewest network calls; blind for $H$ steps.
* **Receding horizon**: plan, execute the first $e < H$ actions, plan again from where you are. This is Part 9's
  model-predictive control with a learned planner. Pick-and-place below uses $e = 8$ of 16.
* **Temporal ensembling** (ACT's paper): plan at **every** step. At step $t$, every plan made in the last $H$
  steps has an opinion about $a_t$; act on their weighted average. Numbering the plans that still cover $t$ as
  $i = 0, 1, \dots$ from the oldest, plan $i$ gets the weight $w_i = e^{-k i}$, normalised, so the **oldest**
  weighs most ($k = 0.01$ in the paper's code). The paper's reason: smooth motion, without a jump where one chunk
  ends and the next begins.

Before you read the executor, write the ensemble's arithmetic yourself.
"""))

CELLS += exercise_cells("17.2",
    r"""
### Exercise 17.2 · The ensembled action

Implement `my_ensemble_action(plans, t, k)`. `plans` is a list of `(made, chunk)` pairs, oldest first: `chunk` is a
`(H, a)` array of actions planned at step `made`, so `chunk[j]` is that plan's action for step `made + j`. The list
may still hold plans that no longer cover step `t`. Return the action `(a,)` for step `t`: the weighted mean, over
the plans that cover `t`, of each one's action for step `t`, with weight $e^{-k i}$ for the $i$-th of those plans
counted from the oldest ($i = 0$).

Plans need not have been made at every step (a robot may skip one while the network is busy), so count the plans,
not the steps.
""",
    r"""
def my_ensemble_action(plans, t, k):
    # YOUR CODE HERE
    raise NotImplementedError
""",
    r"""
def _tests(fn):
    rng = np.random.default_rng(3)
    H = 4
    plans = [(m, rng.uniform(-1, 1, (H, 2))) for m in (0, 3, 4, 6)]        # made at steps 0, 3, 4, 6; H = 4
    t, k = 6, 0.5                                                          # the plan made at 0 no longer covers step 6
    try:
        got = fn(plans, t, k)
    except IndexError as e:
        raise AssertionError("an index ran past the end of a plan: leave out the plans that no longer cover step t "
                             "(those with t - made >= H)") from e
    assert got is not None, "return the action for step t"
    got = np.asarray(got, dtype=float)
    assert got.shape == (2,), f"return one action of shape (a,) = (2,), got {got.shape}"
    live = [(m, c) for m, c in plans if 0 <= t - m < H]                    # made at 3, 4, 6
    acts = np.array([c[t - m] for m, c in live])
    def mean(w):
        return w @ acts / w.sum()
    right = mean(np.exp(-k * np.arange(3)))
    assert not np.allclose(got, mean(np.exp(-k * np.arange(3))[::-1])), (
        "the newest plan weighs most: number the plans from the oldest, i = 0, so the oldest gets weight 1")
    assert not np.allclose(got, mean(np.exp(-k * np.array([t - m for m, _ in live])))), (
        "the weights count steps since each plan was made (its age); count the plans instead, oldest first")
    assert not np.allclose(got, np.exp(-k * np.arange(3)) @ acts), (
        "the weighted sum is not divided by the sum of the weights: normalise them")
    wrong_rows = np.array([c[min(t, H - 1)] for _, c in live])
    assert not np.allclose(got, np.exp(-k * np.arange(3)) @ wrong_rows / np.exp(-k * np.arange(3)).sum()), (
        "each plan's action for step t is chunk[t - made], not chunk[t]")
    stale = np.array([c[min(t - m, H - 1)] for m, c in plans])
    assert not np.allclose(got, np.exp(-k * np.arange(4)) @ stale / np.exp(-k * np.arange(4)).sum()), (
        "the plan made at step 0 no longer covers step 6 (it ended at step 3): leave it out")
    assert np.allclose(got, right), f"expected {right.round(4)}, got {got.round(4)}"
    one = fn(plans[:1], 1, k)
    assert np.allclose(one, plans[0][1][1]), "with a single plan covering t, return that plan's action for t"
    assert np.allclose(fn(plans, 6, 0.0), acts.mean(0)), "with k = 0 every live plan weighs the same"
""",
    r"""
def my_ensemble_action(plans, t, k):
    live = [(made, chunk) for made, chunk in plans if 0 <= t - made < len(chunk)]
    actions = np.array([chunk[t - made] for made, chunk in live])      # oldest first
    w = np.exp(-k * np.arange(len(actions)))
    return w @ actions / w.sum()
""", "my_ensemble_action")

CELLS.append(src("learn.act", "ChunkExecutor"))

CELLS.append(md(r"""
Run the trained policies in all three ways. ACT here samples a fresh $z$ for every plan, as in 17.3; with
ensembling that means a fresh $z$ at every step.
"""))

CELLS.append(code(r"""
p17_modes = {"open loop (16 of 16)": dict(mode="receding", execute=16), "receding (8 of 16)": dict(mode="receding", execute=8),
             "temporal ensembling": dict(mode="ensemble")}
p17_exec = {("ChunkMLP", "open loop (16 of 16)"): p17_chunk_run,            # run in 17.2 and 17.3 already
            ("ACT, z sampled", "open loop (16 of 16)"): p17_act_sampled}
for name, how in list(p17_modes.items())[1:]:
    p17_exec["ChunkMLP", name] = rollout(ChunkExecutor(p17_chunk_plan, 16, **how), p17_n, seed=12345)
    p17_exec["ACT, z sampled", name] = rollout(
        ChunkExecutor(act_chunk_fn(p17_act, p17_act_norms, sample_z=True, seed=12345), 16, **how), p17_n, seed=12345)
print(f"{p17_n} episodes each:")
for (policy, name), r in p17_exec.items():
    print(f"{policy:15s} {name:21s}: success {r['success']:.2f}  left {np.mean(r['sides'] == -1):.2f}  "
          f"right {np.mean(r['sides'] == 1):.2f}")
"""))

CELLS.append(md(r"""
Ensembling ruins ACT. Look inside one ensembled episode at the decision: the next cell runs one episode from the
start and, at step 9, draws every plan that still has a say about that step, each from the position where it was
made.
"""))

CELLS.append(code(r"""
p17_ens = ChunkExecutor(act_chunk_fn(p17_act, p17_act_norms, sample_z=True, seed=7), 16, mode="ensemble")
p17_env = Reach2D(); p17_o = p17_env.reset(start=START)
p17_where, p17_done = [p17_env.pos.copy()], False
while not p17_done:
    p17_o, _, p17_done, p17_info = p17_env.step(p17_ens(p17_o))
    p17_where.append(p17_env.pos.copy())
    if p17_ens.t == 9:
        p17_at9 = list(p17_ens.plans)                                  # (made, plan) of every plan covering step 9
p17_where = np.array(p17_where)

fig, ax = plt.subplots(figsize=(4.8, 4.8))
draw(ax)
for made, plan in p17_at9:
    ahead = p17_where[made] + 0.05 * np.cumsum(np.clip(plan, -1, 1), axis=0)   # where this plan would go
    goes_right = ahead[-1, 0] > OBSTACLE[0]
    ax.plot(*np.vstack([p17_where[made], ahead]).T, color=P17_RIGHT if goes_right else P17_LEFT, lw=1, alpha=0.8)
ax.plot(*p17_where.T, color=P17_BETWEEN, lw=2.5, label="executed: the weighted average")
ax.plot(*p17_where[-1], "X", ms=10, color=P17_BETWEEN, zorder=4)             # above the obstacle
ax.plot([], [], color=P17_LEFT, label="plans going left"); ax.plot([], [], color=P17_RIGHT, label="plans going right")
ax.legend(loc="lower left", fontsize=8)
finish(ax, "Temporal ensembling with z sampled per plan: step 9")
plt.show()
p17_rights = sum((p17_where[m] + 0.05 * np.clip(p, -1, 1).sum(0))[0] > OBSTACLE[0] for m, p in p17_at9)
print(f"plans covering step 9: {len(p17_at9)}, of which {p17_rights} go right;  the episode",
      "collided" if p17_info["collided"] else "succeeded", f"after {len(p17_where) - 1} steps")
"""))

CELLS.append(md(r"""
One episode illustrates; a control tests the cause. If what breaks ensembling is that the plans it averages were
drawn with different $z$, then ensembling plans that all share one $z$ should work. The next cell draws $z$ once
per episode, holds it for every plan of that episode, and runs that policy both ways, plans to their end and
ensembled, on the same episodes as above. It decodes with the model's own `sample(x, z)`.
"""))

CELLS.append(code(r"""
class P17HeldZ:
    '''A chunk function for ChunkExecutor: z ~ N(0, I) drawn once per episode (new_episode), every plan decoded
    with it.'''
    def __init__(self, model, norms, seed):
        self.model, self.norms = model, norms
        self.generator = torch.Generator().manual_seed(seed)
        self.new_episode()

    def new_episode(self):
        self.z = torch.randn(1, self.model.latent_dim, generator=self.generator)

    def __call__(self, obs):
        x = torch.as_tensor(self.norms["obs"](np.atleast_2d(obs)))
        return self.norms["act"].inverse(self.model.sample(x, self.z).numpy()[0])


class P17HeldZExecutor(ChunkExecutor):
    '''A ChunkExecutor whose reset (called at the start of every episode) also draws the episode's z.'''
    def reset(self):
        super().reset()
        self.policy_chunk_fn.new_episode()


p17_threads = torch.get_num_threads()
torch.set_num_threads(1)                    # one thread: each step makes a single small network call
try:
    p17_held = {name: rollout(P17HeldZExecutor(P17HeldZ(p17_act, p17_act_norms, seed=12345), 16, **p17_modes[name]),
                              p17_n, seed=12345) for name in ("open loop (16 of 16)", "temporal ensembling")}
finally:
    torch.set_num_threads(p17_threads)
print(f"ACT, {p17_n} episodes each")
p17_fresh_ens = p17_exec["ACT, z sampled", "temporal ensembling"]
for z_how, name, r in (("a fresh z for every plan", "temporal ensembling", p17_fresh_ens),
                       ("z drawn once per episode", "temporal ensembling", p17_held["temporal ensembling"]),
                       ("z drawn once per episode", "open loop (16 of 16)", p17_held["open loop (16 of 16)"])):
    print(f"{z_how:25s} {name:21s}: success {r['success']:.2f}  left {np.mean(r['sides'] == -1):.2f}  "
          f"right {np.mean(r['sides'] == 1):.2f}")
"""))

CELLS.append(md(r"""
And the paper's own setting, $z = 0$ for every plan (deterministic plans), with ensembling:
"""))

CELLS.append(code(r"""
p17_zero_ens = rollout(ChunkExecutor(act_chunk_fn(p17_act, p17_act_norms, sample_z=False), 16, mode="ensemble"),
                       p17_n, seed=12345)
print(f"ACT, z = 0, {p17_n} episodes:")
for name, r in (("open loop (16 of 16)", p17_act_zero), ("temporal ensembling", p17_zero_ens)):
    print(f"z = 0  {name:21s}: success {r['success']:.2f}  left {np.mean(r['sides'] == -1):.2f}  "
          f"right {np.mean(r['sides'] == 1):.2f}")
"""))

CELLS.append(md(r"""
**What to notice**

* Run open loop or receding, ACT with sampled $z$ succeeds and uses both sides; re-planning every 8 steps costs a
  little. One reading, not tested here: a new draw half-way can switch sides at a bad moment.
* With temporal ensembling and a fresh $z$ for every plan, ACT's success falls to under a third here (over three
  training seeds the registry measured 0.29 to 0.41, printed in 17.5). In the episode drawn above, the plans
  covering the decision disagree, some left, some right, and their weighted average is the averaged plan of 17.2
  again, made this time by the executor instead of the network.
* The control says that this is the cause: with $z$ drawn once per episode and held, ensembling succeeds about as
  often as running the plans to their end, on both sides. Ensembling averages *actions*; averaged across modes, two
  good plans make a bad one.
* ChunkMLP fails in all three ways: its plans are already averages, and no way of executing them can choose a side
  (re-planning half-way helps a little, through feedback, as shorter chunks did in 17.2).

Ensembling needs plans that agree on the mode. A deterministic decoder ($z = 0$, as in the paper) gives such plans,
but on this task $z = 0$ itself sits between the modes, and with ensembling it succeeds less often than plans run to
their end and passes on one side only (the last cell). On pick-and-place, below, ensembling with $z = 0$ works for
some trained networks and not for others.
"""))

CELLS += quiz_cells("17.3",
    "Demonstrators put a cup on whichever of two identical free shelves they liked, left or right; nothing in the "
    "observation favours either. An ACT policy trained on this samples a fresh z for every plan, and the engineers "
    "switch its executor from receding horizon (8 of 16) to temporal ensembling with k = 0.01 to get smoother "
    "motion. What happens to where the cups end up?",
    ["Many cups head for the gap between the shelves, since plans for the left and the right shelf get averaged",
     "Cups still go to both shelves, with jerkier motion, since each new plan makes a jump in the command",
     "Cups still go to both shelves: each plan puts the cup on a shelf, so their weighted average does too",
     "Every cup goes to the shelf of the episode's first plan, since the oldest plan weighs most in the average"],
    "A",
    "Ensembling averages the actions of all the plans that cover a step, and each was made with its own sampled z. "
    "Since the observation leaves the shelf open, some draws plan for the left shelf and some for the right, and "
    "the weighted average of their actions heads for the gap between them: the colliding mean of the reaching task, "
    "made by the executor instead of the network. Each plan alone is fine, but an average of two good plans is not "
    "a good plan. 'Jerkier motion' has it backwards: averaging many plans smooths the command, which was the point "
    "of ensembling (17.6 measures it for plans made with z = 0), and the shelves are lost either way. 'The shelf of "
    "the first plan' gives the oldest plan far more say than it has: with k = 0.01 the weights are 1, 0.99, 0.98, "
    "..., so up to sixteen plans count almost equally, and the first plan drops out of the average after sixteen "
    "steps anyway.")

# ------------------------------------------------------------------------------------------------------ 17.5
CELLS.append(md(r"""
## 17.5 The ablations, in one table

Everything on the reaching task, the same evaluation episodes for every row (the collapsed ACT comes from the
shipped file's stored control, evaluated on the same 100 episodes).
"""))

CELLS.append(code(r"""
p17_table = [("single step (cloning, as in Part 16)", p17_bc_run["success"]),
             ("chunk regression, open loop", p17_exec["ChunkMLP", "open loop (16 of 16)"]["success"]),
             ("chunk regression, ensembling", p17_exec["ChunkMLP", "temporal ensembling"]["success"]),
             ("chunk regression, left side only", p17_left_run["success"]),
             ("ACT, z sampled, open loop", p17_exec["ACT, z sampled", "open loop (16 of 16)"]["success"]),
             ("ACT, z sampled, receding 8 of 16", p17_exec["ACT, z sampled", "receding (8 of 16)"]["success"]),
             ("ACT, z sampled, ensembling", p17_exec["ACT, z sampled", "temporal ensembling"]["success"]),
             ("ACT, z held per episode, open loop", p17_held["open loop (16 of 16)"]["success"]),
             ("ACT, z held per episode, ensembling", p17_held["temporal ensembling"]["success"]),
             ("ACT, z = 0, open loop", p17_act_zero["success"]),
             ("ACT, z = 0, ensembling", p17_zero_ens["success"])]
p17_table.insert(2, ("chunk regression, receding 8 of 16", p17_exec["ChunkMLP", "receding (8 of 16)"]["success"]))
if p17_act_metrics is not None:
    p17_table.append(("ACT, beta = 10 (latent collapsed), open loop", p17_act_metrics["collapsed"]["success"]))
    p17_table.append(("ACT, beta = 10, receding 8 of 16", p17_act_metrics["collapsed"]["execute_8"]["success"]))
print(f"success, {p17_n} episodes" + (" (the stored beta = 10 rows: 100)" if p17_n != 100 else ""))
for name, s in p17_table:
    print(f"{name:46s} {s:5.2f}  " + "#" * int(round(40 * s)))
print(f"\nACT, z sampled, ensembling, on training seeds {p17_reach_seeds['seeds']} (reach_act.pt, seed_runs):",
      "  ".join(f"{v:.2f}" for v in p17_reach_seeds["ensemble"]["success"]))
"""))

CELLS.append(md(r"""
**What to notice.** Read it as a list of what each ingredient does on a fork. Single steps survive by feedback.
Chunks without a latent average: run to their end they collide unless the data has one way only, and re-planning
half-way rescues them only as far as feedback happens to tip them (a little for the regressor, often for the
collapsed ACT, though in the shipped file on one side only). A latent
that is used (small $\beta$) and sampled lets a chunk commit to one way, provided the executor does not average
plans drawn with different $z$ (held for the episode, ensembling works). Two settings of the paper, $z = 0$ and
$\beta = 10$, do not carry over to this fork. The table is
one training seed per policy; the spreads over three seeds were printed in 17.2 and 17.3, and the one for
ensembling with sampled $z$ under the table.
"""))

# ------------------------------------------------------------------------------------------------------ 17.6
CELLS.append(md(r"""
## 17.6 Back to pick-and-place: what chunks cure

Pick-and-place has no fork of the reaching task's kind: which cube, which zone and where they are all appear in
the 21-number observation of 16.2.

Part 16's cloning policy (300 demonstrations) fails there mostly by **stalling** over the cube (16.5). The shipped
`pick_act` is ACT trained on the same 300 demonstrations (with the reaching task's small KL weight, $\beta = 0.01$,
not the paper's), `d_model` 64, 30 epochs, $z$ sampled per plan, executing 8 of each 16-step plan. Its training is
far longer than a cell should run (the table of terms below prints the stored wall time), so it is loaded. The
cloning policy trains live in Part 16, but what this section compares is each policy's evaluation on the same 100
held-out layouts, which the two files carry and which takes 100 episodes per policy to repeat; so both are loaded
unless `TRAIN = True`.
"""))

CELLS.append(code(r"""
from r101.learn.bc import bc_train, load_bc

p17_pick_settings = {"horizon": 16, "epochs": 30, "beta": 0.01, "d_model": 64, "execute": 8}
hub.load_checkpoint("pick_act.pt", p17_pick_settings)                   # missing or stale: a clear error
p17_pick_m = hub.load_checkpoint("pick_act.pt")["metrics"]              # stored evaluations, 100 layouts
p17_pick_bc_m = hub.load_checkpoint("pick_bc_300.pt")["metrics"]
if TRAIN:
    from r101.learn.bc import pick_dataset
    torch.set_num_threads(2)
    p17_pick_data, _, _ = hub.load_demos("pick_demos.npz")
    p17_pick_x, p17_pick_y = pick_dataset(p17_pick_data)
    p17_bc_epochs, p17_pick_epochs = scaled(99, 1), scaled(30, 1)        # 1 and 1 in fast mode
    p17_epochs_word = lambda n: f"{n} epoch" + ("s" if n != 1 else "")
    print(f"training cloning as in Part 16 (300 demonstrations, {p17_epochs_word(p17_bc_epochs)} = "
          f"{p17_bc_epochs * -(-len(p17_pick_x) // 256):,} Adam steps, training seed 2); the shipped run's 99 epochs "
          f"took {p17_pick_bc_m['train_wall_seconds']:.0f} s of wall time on {p17_pick_bc_m['threads']} threads of the "
          "build machine, under load (a laptop may differ) ...")
    p17_pick_bc, p17_pick_bc_model, _, _ = bc_train(p17_pick_x, p17_pick_y, p17_bc_epochs, 256, 1e-3, (256, 256),
                                                    "cpu", seed=2, loss="mse")
    print(f"training ACT on 300 pick-and-place demonstrations ({p17_epochs_word(p17_pick_epochs)}); the shipped "
          f"run's 30 epochs took {p17_pick_m['train_wall_seconds'] / 60:.0f} minutes of wall time on "
          f"{p17_pick_m['threads']} threads of the build machine, under load (a laptop may differ) ...")
    p17_pick_act, p17_pick_norms, _ = act_train(p17_pick_x, p17_pick_y, p17_pick_data["episode"], 16, p17_pick_epochs,
                                                beta=0.01, d_model=64, device="cpu", seed=0)
    print("the comparison below still reads the shipped files' stored evaluations (100 layouts per policy, which "
          "r101.learn.bc.evaluate_pick repeats)")
else:
    p17_pick_act, p17_pick_norms, _, _ = load_act(hub.require("pick_act.pt"), device="cpu")
    p17_pick_bc, p17_pick_bc_model, *_ = load_bc(hub.require("pick_bc_300.pt"), device="cpu")

print(f"{'(100 held-out layouts)':42s} success  stalled  lifted  steps  action change")
def p17_row(name, m):
    print(f"{name:42s} {m['success']:7.2f}  {m['stalled']:7.2f}  {m['lifted']:6.2f}  {m['mean_steps']:5.0f}  "
          f"{m['action_change']:13.3f}")
p17_row("cloning, one action per step (Part 16)", p17_pick_bc_m)
p17_row("ACT, z sampled, 8 of 16", p17_pick_m)
p17_bc8 = hub.load_checkpoint("pick_bc_curve.pt")["metrics"]["more_seeds_300"]   # cloning's recipe, seeds 0 to 7
print(f"cloning on training seeds 0 to 7 (pick_bc_curve.pt, printed in full below): success "
      f"{min(p17_bc8['success']):.2f} to {max(p17_bc8['success']):.2f} (mean {p17_bc8['mean']['success']:.2f}), "
      f"stalled {min(p17_bc8['stalled']):.2f} to {max(p17_bc8['stalled']):.2f}; ACT's {p17_pick_m['success']:.2f} is "
      f"above {sum(p17_pick_m['success'] > s for s in p17_bc8['success'])} of the 8 seeds and equal to "
      f"{sum(p17_pick_m['success'] == s for s in p17_bc8['success'])}")
"""))

CELLS.append(md(r"""
Same demonstrations, same layouts: ACT succeeds more often than the shipped cloning policy, and more often than
cloning does on most of its training seeds (the last line); and it **never stalls**. But ACT differs from cloning in
many ways at once: it executes plans, it has a latent, it is trained with L1 instead of squared error, it is a
transformer, and its size and training budget differ. The controls stored in the file separate two of these:
executing a plan against asking for a new plan at every step (the same network run both ways), and a used latent
against a collapsed one (the same network with $\beta = 10$). The chunk regressor, an MLP trained with the same L1
loss as ACT, has neither a latent nor a transformer. Architecture, capacity and training budget stay confounded.
"""))

CELLS.append(code(r"""
p17_controls = [("ACT, z sampled, open loop (16 of 16)", p17_pick_m["open_loop"]),
                ("ACT, z sampled, a new plan every step (1 of 16)", p17_pick_m["replan_every_step"]),
                ("ACT, z = 0, 8 of 16", p17_pick_m["zero_z"]),
                ("ACT, z = 0, temporal ensembling", p17_pick_m["zero_z_ensemble"]),
                ("ACT, beta = 10 (latent collapsed), 8 of 16", p17_pick_m["collapsed"]["execute_8"]),
                ("ACT, beta = 10, a new plan every step", p17_pick_m["collapsed"]["replan_every_step"]),
                ("ACT, beta = 10, z = 0, temporal ensembling", p17_pick_m["collapsed"]["zero_z_ensemble"]),
                ("chunk regression (ChunkMLP), 8 of 16", p17_pick_m["chunk_mlp"]["execute_8"]),
                ("chunk regression, a new plan every step", p17_pick_m["chunk_mlp"]["replan_every_step"])]
print(f"{'(100 held-out layouts)':48s} success  stalled  lifted")
for name, m in p17_controls:
    print(f"{name:48s} {m['success']:7.2f}  {m['stalled']:7.2f}  {m['lifted']:6.2f}")
print(f"\nACT's KL: {p17_pick_m['kl']:.2f} nats;  with beta = 10: {p17_pick_m['collapsed']['kl']:.5f} nats")
p17_recon = {"ACT": hub.load_checkpoint("pick_act.pt")["config"]["recon"],
             "ACT with beta = 10": p17_pick_m["collapsed"]["settings"]["recon"],
             "ChunkMLP": p17_pick_m["chunk_mlp"]["settings"]["recon"]}             # the loss's name, as stored
if len(set(p17_recon.values())) == 1:
    print(f"reconstruction loss, as pick_act.pt stores it: {next(iter(p17_recon.values())).upper()} for all three "
          f"({', '.join(p17_recon)})")
else:
    print("reconstruction loss, as pick_act.pt stores it: "
          + "; ".join(f"{k}: {v.upper()}" for k, v in p17_recon.items()))
"""))

CELLS.append(md(r"""
**What to notice**

* **Executing a plan is what removes the stall.** Every row that executes 8 or 16 steps of a plan stalls in no
  episode, among them two deterministic chunk predictors, the chunk regressor and the collapsed ACT. The same two
  networks asked for a new plan at every step (so they act on the first action of each plan, like cloning) stall:
  the regressor in every episode here, almost never lifting the cube, the collapsed ACT in about a quarter of them
  (over three training seeds, printed below: the regressor 0.99 to 1.00, the collapsed ACT 0.11 to 0.24). ACT
  with sampled $z$ re-planning every step does not stall but mostly fails at the grasp or after it (it lifts the
  cube in most episodes and finishes few). Where the per-step action fails, Part 16 measured: in the motion, not in
  the grip (16.5). Its hand stops over the cube, and a push of a centimetre down lets most such stalls finish (that
  the hand rests a little above where its own grip would close is Part 16's reading of this, not a measurement).
  Why a plan gets the hand past that point is not measured here; a reading that fits: a plan executed for several
  steps keeps the hand moving down through the height where the per-step motion comes to rest.
* **The latent is not what helps here.** With $\beta = 10$ the latent collapses (KL near zero), and ACT executing 8
  of 16 does at least as well as the shipped one. A reading that fits 17.3, not a measurement: the observation names
  the task, so there is no hidden choice of the reaching task's kind for $z$ to carry. The shipped ACT's $z$ does
  carry something (its KL is printed above), but whatever it carries is not needed for success. With
  $\beta = 0.01$, $z = 0$ is unreliable again. Temporal ensembling (with
  $z = 0$, so the plans it averages are deterministic) works well for the shipped network and fails completely
  for the collapsed one, which lifts the cube in every episode and succeeds in none: whether ensembling helps
  depends on the trained network, not only on the method.
* **Getting past the stall is not the whole task.** The chunk regressor lifts the cube in nearly every episode but
  fails to place it far more often than ACT. Both are trained with L1, so the loss is not the difference; what is
  (the transformer, its capacity, the training budget) is not separated by these runs.

Across training seeds (eight for cloning, three for the chunk policies) the registry measured:
"""))

CELLS.append(code(r"""
# Training seeds on the 100 held-out layouts, all read from the files by key: pick_bc_curve.pt holds cloning's eight
# seeds (more_seeds_300); pick_act.pt holds three seeds of ACT and of its controls (seed_runs), and of the collapsed
# ACT's 8 of 16 and every-step runs (collapsed.seed_runs). Both are recorded runs, whose source the file states.
import textwrap

p17_more = hub.load_checkpoint("pick_bc_curve.pt")["metrics"]["more_seeds_300"]
p17_seeds = p17_pick_m["seed_runs"]                                      # seed 0 is the shipped ACT
p17_runs = p17_pick_m["collapsed"]["seed_runs"]                         # the collapsed ACT
p17_pick_seeds = {"ACT, z sampled, 8 of 16": p17_seeds["success"],
                  "ACT, beta = 10, 8 of 16": p17_runs["execute_8"]["success"],
                  "ChunkMLP, 8 of 16": p17_seeds["chunk_mlp"]["execute_8"]["success"],
                  "ACT, z = 0, 8 of 16": p17_seeds["zero_z"]["success"],
                  "ACT, z = 0, ensembling": p17_seeds["zero_z_ensemble"]["success"],
                  "ACT, beta = 10, every step": p17_runs["replan_every_step"]["success"]}
p17_stall_seeds = {"ChunkMLP, every step": p17_seeds["chunk_mlp"]["replan_every_step"]["stalled"],
                   "ACT, beta = 10, every step": p17_runs["replan_every_step"]["stalled"],
                   "ACT, beta = 10, 8 of 16": p17_runs["execute_8"]["stalled"]}
p17_plan_stalls = [p17_seeds["stalled"], p17_seeds["open_loop"]["stalled"], p17_seeds["zero_z"]["stalled"],
                   p17_seeds["zero_z_ensemble"]["stalled"], p17_seeds["chunk_mlp"]["execute_8"]["stalled"],
                   p17_seeds["collapsed"]["zero_z_ensemble"]["stalled"]]

print(f"cloning, 300 demonstrations, training seeds {p17_more['seeds'][0]} to {p17_more['seeds'][-1]}:")
print("  success", "  ".join(f"{v:.2f}" for v in p17_more["success"]), f"(mean {p17_more['mean']['success']:.2f})")
print("  stalled", "  ".join(f"{v:.2f}" for v in p17_more["stalled"]), f"(mean {p17_more['mean']['stalled']:.2f})")
print(f"success, training seeds {p17_seeds['seeds']} (seed {p17_seeds['shipped']}: the shipped ACT)")
for name, s in p17_pick_seeds.items():
    print(f"  {name:29s}", "  ".join(f"{v:.2f}" for v in s))
print(f"stalled, training seeds {p17_runs['seeds']}")
for name, s in p17_stall_seeds.items():
    print(f"  {name:29s}", "  ".join(f"{v:.2f}" for v in s))
print(f"  every other chunk policy that executes 8 or 16 of 16 or ensembles its plans: at most "
      f"{max(max(s) for s in p17_plan_stalls):.2f} on any seed")
for name, runs in (("pick_act.pt", p17_seeds), ("its collapsed ACT", p17_runs)):
    print(textwrap.fill(f"where the seed runs of {name} come from, as the file states: {runs['source']}", 116))
"""))

CELLS.append(md(r"""
The terms of the comparison. The sizes, epochs and gradient steps are read from the two files. How much arithmetic a
training run did is counted on the networks themselves: PyTorch's `FlopCounterMode` counts the floating-point
operations (FLOPs) of one training example, forward and backward, and every run saw each of the 300 demonstrations'
rows once per epoch, in minibatches of 256. The files also store how long each training run took, but that is a
wall time on the machine that built them, a shared CPU under load: the load decides it, so it is printed as a record
of those runs, not compared.
"""))

CELLS.append(code(r"""
import copy
from torch.utils.flop_counter import FlopCounterMode
from torch.nn.attention import sdpa_kernel, SDPBackend


def p17_flops_per_example(model, loss_of):
    '''FLOPs of one training example (forward and backward) through a copy of `model`, as PyTorch counts them.'''
    model = copy.deepcopy(model).train()
    with torch.random.fork_rng(devices=[]):        # ACT's training forward draws z: leave the global generator as it was
        with sdpa_kernel(SDPBackend.MATH), FlopCounterMode(display=False) as count:   # attention as plain matrix
            loss_of(model).backward()                                                 # products: the counter sees them
    return count.get_total_flops()


p17_one_obs = torch.zeros(1, p17_pick_act.obs_dim)                     # one example: only the shapes count
p17_one_chunk = torch.zeros(1, p17_pick_act.horizon, p17_pick_act.act_dim)
p17_one_mask = torch.zeros(1, p17_pick_act.horizon, dtype=torch.bool)


def p17_chunk_loss(model):
    '''The loss act_train minimises (L1, and for ACT beta times the KL), on the one example.'''
    pred, mu, logvar = model(p17_one_obs, p17_one_chunk, p17_one_mask)
    return act_loss(pred, p17_one_chunk, p17_one_mask, mu, logvar, beta=0.01)[0]


p17_mlp_settings = p17_pick_m["chunk_mlp"]["settings"]                 # ChunkMLP's weights are not shipped: its shape
p17_pick_mlp = ChunkMLP(p17_pick_act.obs_dim, p17_pick_act.act_dim, p17_mlp_settings["horizon"],
                        p17_mlp_settings["hidden"])                     # is all the count needs
assert sum(w.numel() for w in p17_pick_mlp.parameters()) == p17_pick_m["chunk_mlp"]["n_parameters"]
p17_act_flops = p17_flops_per_example(p17_pick_act, p17_chunk_loss)
p17_terms = {   # name: (stored metrics, epochs, FLOPs per training example)
    "ACT": (p17_pick_m, hub.load_checkpoint("pick_act.pt")["config"]["epochs"], p17_act_flops),
    "ACT, beta = 10": (p17_pick_m["collapsed"], p17_pick_m["collapsed"]["settings"]["epochs"], p17_act_flops),
    "ChunkMLP": (p17_pick_m["chunk_mlp"], p17_mlp_settings["epochs"], p17_flops_per_example(p17_pick_mlp, p17_chunk_loss)),
    "cloning": (p17_pick_bc_m, p17_pick_bc_m["epochs"], p17_flops_per_example(
        p17_pick_bc_model, lambda m: F.mse_loss(m(p17_one_obs), torch.zeros(1, p17_pick_act.act_dim))))}
p17_rows = p17_pick_bc_m["rows"]                                        # the 300 demonstrations' steps
print(f"{'':15s} parameters  epochs  gradient steps  FLOPs per example  FLOPs in training  "
      "training wall time*")
for name, (m, epochs, flops) in p17_terms.items():
    print(f"{name:15s} {m['n_parameters']:10,}  {epochs:6d}  {m['gradient_steps']:14,}  {flops / 1e6:15.2f} M  "
          f"{flops * epochs * p17_rows / 1e12:15.2f} T  {m['train_wall_seconds']:16.0f} s")
print(f"* measured on the build machine, a shared CPU under load ({p17_pick_m['threads']} threads): a record, not a cost")
p17_arith = {name: flops * epochs for name, (_, epochs, flops) in p17_terms.items()}   # per row of the data
print(f"ACT against cloning: {p17_pick_m['n_parameters'] / p17_pick_bc_m['n_parameters']:.1f} times the parameters, "
      f"{p17_pick_m['gradient_steps'] / p17_pick_bc_m['gradient_steps']:.2f} times the gradient steps, "
      f"{p17_act_flops / p17_terms['cloning'][2]:.0f} times the FLOPs per example, "
      f"{p17_arith['ACT'] / p17_arith['cloning']:.0f} times the arithmetic of training")
"""))

CELLS.append(md(r"""
ACT took fewer gradient steps than cloning, but each one is far heavier: an MLP uses each of its weights once per
example, while ACT's transformer applies its layers' weights to every token (the observation and 16 actions, and a
CLS token, in the encoder; 16 queries in the decoder). In all, ACT is a bigger network that did many times cloning's
arithmetic in training: on any one machine, a longer training.
"""))

CELLS.append(md(r"""
One of the 100 layouts where cloning stalls, played with both policies (seen from in front of the table, every
fourth step; the clip renders about 75 frames, about 4 to 6 s on the build machine's CPU, under load, with MuJoCo's
software renderer; a laptop may differ).
"""))

CELLS.append(code(r"""
from r101.envs.tabletop import PickPlace, TASKS
from r101.learn.bc import eval_seeds, pick_features

p17_pick_env = PickPlace()
p17_layout, p17_task = int(eval_seeds(100, 12345)[13]), TASKS[13 % 6]    # layout 13 of the evaluation, its task
print("task:", p17_pick_env.reset(seed=p17_layout, task=p17_task)["instruction"],
      f"| one action lasts {1000 / p17_pick_env.control_hz:.0f} ms = "
      f"{round(1 / (p17_pick_env.control_hz * p17_pick_env.model.opt.timestep))} physics steps of "
      f"{1000 * p17_pick_env.model.opt.timestep:.0f} ms")
p17_cam = mujoco.MjvCamera()                                            # a free camera, close to the cubes and zones
p17_cam.lookat[:] = [0.5, 0.0, 0.06]; p17_cam.azimuth, p17_cam.elevation, p17_cam.distance = 180, -50, 0.75

def p17_play(policy, every=4, size=(320, 240)):
    '''One episode on the chosen layout: frames every `every` steps, the actions, and how it ended.'''
    obs = p17_pick_env.reset(seed=p17_layout, task=p17_task)
    if hasattr(policy, "reset"):
        policy.reset()
    frames, actions, states, done = [p17_pick_env.render(p17_cam, *size)], [], [], False
    while not done:
        actions.append(np.asarray(policy(pick_features(obs)), dtype=float))
        obs, _, done, info = p17_pick_env.step(actions[-1])
        states.append(obs["state"])
        if p17_pick_env.steps % every == 0:
            frames.append(p17_pick_env.render(p17_cam, *size))
    return frames, np.array(actions), info, np.array(states)

p17_pick_exec = ChunkExecutor(act_chunk_fn(p17_pick_act, p17_pick_norms, sample_z=True, seed=0), 16,
                              mode="receding", execute=8)
p17_plays = {"cloning": p17_play(p17_pick_bc), "ACT, 8 of 16": p17_play(p17_pick_exec)}
for name, (_, acts, info, _) in p17_plays.items():
    print(f"{name:13s}: {info['reason']} after {len(acts)} steps")

fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.6), dpi=75)
shows = []
for ax, name in zip(axes, p17_plays):
    shows.append(ax.imshow(p17_plays[name][0][0])); ax.set_title(name, fontsize=10); ax.axis("off")
plt.tight_layout()
frames = []
for k in range(max(len(f) for f, *_ in p17_plays.values())):
    for show, (f, *_) in zip(shows, p17_plays.values()):
        show.set_data(f[min(k, len(f) - 1)])
    frames.append(fig_to_frame(fig))
plt.close(fig)
show_video(frames + [frames[-1]] * 8, fps=8, width=480)                 # slowed down: 1.6 s of the task per second
"""))

CELLS.append(code(r"""
fig, axes = plt.subplots(2, 1, figsize=(9, 4.6), sharex=True)
for ax, (name, (_, acts, _, _)) in zip(axes, p17_plays.items()):
    ax.plot(acts[:, 2], label="dz (down < 0 < up)")
    ax.plot(acts[:, 3], label="grip (> 0 closes)", color=PALETTE[7])
    if name != "cloning":
        for b in range(0, len(acts), 8):
            ax.axvline(b, color=MUTED, lw=0.8, ls=":", zorder=0)           # a new plan every 8 steps
    ax.set_ylim(-1.1, 1.1)
    finish(ax, name, None, "action")
    ax.grid(axis="x", visible=False)                                    # vertical lines mark only the new plans
axes[1].set_xlabel("step (20 per second); dotted lines: where ACT makes a new plan")
axes[0].legend(loc="upper right", ncol=2)
plt.tight_layout(); plt.show()

_, p17_bc_acts, _, p17_bc_states = p17_plays["cloning"]
print(f"cloning, last 100 steps: hand {100 * (p17_bc_states[-100:, 2] - p17_bc_states[-100:, 6]).mean():.1f} cm above "
      f"the cube's centre, moving {1000 * np.ptp(p17_bc_states[-100:, :3], axis=0).max():.1f} mm at most; "
      f"grip command {p17_bc_acts[-100:, 3].min():+.2f} to {p17_bc_acts[-100:, 3].max():+.2f}")
_, p17_act_acts, _, p17_act_states = p17_plays["ACT, 8 of 16"]
p17_flips = np.flatnonzero(np.diff(np.sign(p17_act_acts[:, 3]))) + 1
print("ACT: the grip command changes sign at steps", p17_flips.tolist())
print("     the cube's centre there, height (cm):", [round(100 * float(s[6]), 1) for s in p17_act_states[p17_flips]],
      " distance from the zone's centre (cm):",
      [round(100 * float(np.linalg.norm(s[4:6] - s[7:9])), 1) for s in p17_act_states[p17_flips]])
"""))

CELLS.append(md(r"""
**What to notice**

* Cloning brings the hand down over the cube and then stops, its open fingers around the cube and the hand about
  a centimetre and a half above the cube's centre, still to the millimetre: its vertical command is zero. Its grip
  command creeps up from fully open and stops half-way, short of zero, the sign that would close the gripper. That
  is the stall Part 16 measured (16.5): the motion stops at a height where the grip still says "open". That the
  grip would close a few millimetres lower is Part 16's reading, not a measurement.
* ACT's grip command flips from open to fully closed within a step or two, at each of its decisions. In this
  episode it is not a clean run: it lowers the cube and lets go of it short of the zone (the second sign change:
  the cube almost down on the table, more than the success radius of 4 cm from the zone's centre), grasps it
  again and carries it the rest of the way. A plan that commits can also commit to a mistake, and a later plan
  can repair it.
* ACT's commands change in steps where a new plan starts. Is it jerkier than cloning over all 100 layouts?

How smooth is each way of running a policy? The files store, for every evaluation, the mean change of the
commanded motion from one step to the next over the 100 layouts (`action_change`; larger is jerkier):
"""))

CELLS.append(code(r"""
p17_smooth = [("cloning, one action per step", p17_pick_bc_m),
              ("ACT, z sampled, 16 of 16", p17_pick_m["open_loop"]),
              ("ACT, z sampled, 8 of 16 (the shipped way)", p17_pick_m),
              ("ACT, z sampled, a new plan every step", p17_pick_m["replan_every_step"]),
              ("ACT, z = 0, 8 of 16", p17_pick_m["zero_z"]),
              ("ACT, z = 0, temporal ensembling", p17_pick_m["zero_z_ensemble"]),
              ("ACT, beta = 10, 8 of 16", p17_pick_m["collapsed"]["execute_8"]),
              ("ACT, beta = 10, z = 0, temporal ensembling", p17_pick_m["collapsed"]["zero_z_ensemble"]),
              ("ChunkMLP, 8 of 16", p17_pick_m["chunk_mlp"]["execute_8"])]
print(f"{'(100 held-out layouts, stored)':44s} action change  success")
for name, m in p17_smooth:
    print(f"{name:44s} {m['action_change']:13.3f}  {m['success']:7.2f}")
p17_curve = hub.load_checkpoint("pick_bc_curve.pt")["metrics"]
p17_bc_change = p17_curve["action_change"][p17_curve["sizes"].index(300)]
print("cloning from 300 demonstrations, action change on training seeds 0, 1, 2 (pick_bc_curve.pt):",
      "  ".join(f"{v:.3f}" for v in p17_bc_change))
print("ACT run the shipped way, against each of those seeds:",
      "  ".join(f"{p17_pick_m['action_change'] / v:.1f} times" for v in p17_bc_change))
p17_ref = hub.load_checkpoint("pick_flow.pt")["metrics"]["action_change_reference"]
print(f"\nfor reference, the expert itself (pick_flow.pt, on the {p17_ref['episodes']} demonstrations' layouts):")
print(f"   the demonstrations, the expert with the noise Part 16 adds  {p17_ref['demonstrations']:.3f}")
print(f"   the same expert without the noise                           {p17_ref['expert_noise_free']:.3f}")
"""))

CELLS.append(md(r"""
**What to notice**

* ACT, run the shipped way, changes its command per step more than twice as much as the shipped cloning policy:
  jerkier. Against cloning's other training seeds "twice" fails on seed 1, which changes its command by 0.089
  (1.8 times); "jerkier" holds for all three.
* Every chunk policy that executes 8 or 16 steps of its plans is jerkier than cloning, the deterministic ones too
  (ACT with $z = 0$, the collapsed ACT, the chunk regressor), so a fresh $z$ every 8 steps is not needed for it.
* Jerkier than cloning is not jerkier than the expert. Those chunk policies change their command about as much as
  the expert without its noise, or a little less, and far less than the noisy demonstrations they learned from
  (the reference lines): they do not reproduce the noise. It is cloning that changes its command less than either.
  Why was not tested. One reading: a per-step regression averages the demonstrations' noisy actions, which smooths
  the command. Another, for the chunk policies: a new plan need not continue the old one where they meet (ACT
  executing 8 of 16 starts twice as many plans as with 16 of 16, and changes its command a little more).
* Asking ACT for a new plan at every step (with sampled $z$) is the jerkiest of all, and finishes few tasks.
* Temporal ensembling is the smoothest way to run the same network: with $z = 0$, ensembling changes the command
  less per step than executing 8 of 16, for the shipped ACT and for the collapsed one. That is the smoothness the
  paper wanted from it. (Note that a smoother command is not a better policy: the collapsed ACT with ensembling is
  the smoothest row and succeeds in no episode.) How quickly each way reacts to a disturbance, a push in the middle
  of a plan, was not measured.
* Smoothness is not what chunks bought here; finishing the task is.
"""))

# ------------------------------------------------------------------------------------------------------ 17.7
CELLS.append(md(r"""
## 17.7 Latency: the robot keeps moving while the network thinks

On a real robot the world does not wait for the network. A policy that needs 100 ms per decision cannot control a
50 Hz arm one action at a time: either the arm waits (stop-and-go motion) or it acts on a 100 ms old observation.
A chunk policy has a better option: execute the current chunk while the next one is being computed, and switch
when it is ready. How long a plan may take is set by how much of the chunk is left to execute.
"""))

CELLS.append(code(r"""
import time

def p17_ms(fn, x, n=50):
    '''Median milliseconds of fn(x) over n calls, after one warm-up call.'''
    fn(x); times = []
    for _ in range(n):
        start = time.perf_counter(); fn(x); times.append(time.perf_counter() - start)
    return 1000 * float(np.median(times))

p17_x_pick = pick_features(p17_pick_env.reset(seed=p17_layout, task=p17_task))   # one observation
p17_t_bc = p17_ms(p17_pick_bc, p17_x_pick)
p17_t_act = p17_ms(act_chunk_fn(p17_pick_act, p17_pick_norms, sample_z=True), p17_x_pick)
print(f"this CPU: cloning {p17_t_bc:.2f} ms per action;  ACT {p17_t_act:.2f} ms per plan of 16, "
      f"{p17_t_act / 8:.2f} ms per executed action (8 of 16)")
print("time one control step lasts (20 Hz): 50 ms;  time 8 executed steps last: 400 ms")
"""))

CELLS.append(code(r"""
fig, ax = plt.subplots(figsize=(9, 2.6))
p17_delay, p17_e = 3, 8                                            # the network needs 3 steps; a plan runs for 8
for i in range(4):
    start = i * p17_e
    ax.broken_barh([(start, p17_e)], (1.6, 0.8), color=PALETTE[i % 2 * 2], alpha=0.8)
    ax.text(start + p17_e / 2, 2.0, f"execute plan {i}", ha="center", va="center", color="white", fontsize=9)
    ax.broken_barh([(start + p17_e - p17_delay, p17_delay)], (0.4, 0.8), color=PALETTE[6], alpha=0.8)
    ax.annotate("", xy=(start + p17_e, 1.6), xytext=(start + p17_e, 1.2), arrowprops=dict(arrowstyle="->", color=INK2))
ax.set_yticks([0.8, 2.0], ["network computes\nthe next plan", "robot"]); ax.set_ylim(0, 2.8)
ax.set_xlim(0, 4 * p17_e); ax.grid(False)
finish(ax, "Planning while executing (the network needs 3 steps per plan)", "control step")
plt.show()
"""))

CELLS.append(md(r"""
**What to notice.** On this task the networks are tiny and both policies answer in well under one control step
(the printed times), so latency costs nothing here. The picture is for the large models of Part 19, which take tens
to hundreds of milliseconds per plan. Two things go wrong at the hand-over in the picture. The new plan was made
from an observation a few steps old, so its first actions are for a moment that has passed (skip them). And the
new plan need not agree with the end of the old one, so the motion jumps at the switch. *Real-time chunking*
(Black, Galliker and Levine, 2025, *Real-Time Execution of Action Chunking Flow Policies*) fixes the second for
diffusion and flow policies (Part 18): it fixes the actions that will certainly run while the network computes,
and generates the rest of the new chunk to continue them, like inpainting an image.
"""))

# ------------------------------------------------------------------------------------------------------ real robot
CELLS.append(md(r"""
## On a real robot

> **ALOHA and ACT.** The ACT paper's robot is ALOHA ("A Low-cost Open-source Hardware System for Bimanual
> Teleoperation"): two follower arms that copy two small leader arms a person moves by hand, recorded at 50 Hz.
> The policy sees the images of four cameras and the arms' joint positions (this Part's policies see a short
> state vector instead; images come in Part 19), and its actions are target joint positions for the next step. Its chunks
> are 100 steps long, two seconds of motion, and it executes them with temporal ensembling, $z = 0$ and
> $\beta = 10$. The paper reports that without the CVAE, success on its human demonstrations dropped sharply,
> while on scripted (deterministic) demonstrations it made almost no difference: the latent matters when the
> data's variation is not explained by the observation, which is what the reaching task's fork is, in its
> starkest form.
>
> **PD underneath.** Neither policy here commands a motor, and neither does ALOHA's: its joint targets are
> tracked by the arms' own PID loops, as the stack of 16.1 tracks the hand targets here. A chunk is a plan for that
> lower loop, which keeps the arm stiff and safe between decisions.
>
> **Choosing H and the executor.** The chunk should be long enough to cover a decision the observation does not
> settle and short enough that the world does not change much while it runs blind. Receding horizon with half the
> chunk executed worked on both tasks here. Temporal ensembling gave the smoothest commands on pick-and-place
> (17.6), but it averages whatever its plans disagree on: use it only with plans that agree on the mode. On the
> reaching task, $z$ drawn once per episode and held made ensembling work (17.4); $z = 0$, deterministic, did not
> (it decodes to plans at the boundary between the modes, 17.3). How quickly each executor reacts to a push was not
> measured here.
>
> **Software.** ACT ships with the original ALOHA code and in Hugging Face's LeRobot library. LeRobot's ACT
> configuration (`ACTConfig`, looked up in November 2026) defaults to chunks of 100 actions all executed before the
> next plan (`chunk_size` and `n_action_steps` 100), a KL weight of 10 (`kl_weight`) and a 32-dimensional latent;
> temporal ensembling is off unless you set its coefficient (`temporal_ensemble_coeff`, for which the code's
> comment gives ACT's 0.01, with a new plan every step); and at inference its model uses $z = 0$. Check $\beta$ and
> the test-time $z$ against your data.
"""))

# ------------------------------------------------------------------------------------------------------ takeaways
CELLS.append(md(r"""
## Takeaways

* A **chunk** policy predicts the next $H$ actions and executes several before it looks again. It decides less
  often, keeps a demonstrator's pattern over several steps, and leaves time to compute the next plan.
* Committing is also the danger: where demonstrations take two ways and the observation does not say which, a chunk
  predicted by regression is a plan between them. Single-step policies escape by feedback; chunks run blind.
* **ACT** makes the chunk predictor the decoder of a conditional VAE: the latent carries what the observation does
  not say. Whether it does depends on $\beta$; whether a chosen $z$ is any good depends on where it falls among
  the posterior's clusters. At this fork, sample $z$: $z = 0$ lies between the two clusters.
* **Execution matters.** Open loop and receding horizon keep a plan's commitment; temporal ensembling averages
  plans again, which undoes a $z$ sampled for every plan (held for the episode, it worked).
* On pick-and-place, executing a plan is what removed Part 16's stall over the cube, which Part 16 located in the
  motion (why a plan gets past it is a reading, not a measurement). A collapsed latent did at least as well as a
  used one there; the reading is that the observation names everything the task needs.

**Next: Part 18, diffusion and flow-matching policies.** ACT represents several answers with one latent that a
small Gaussian prior must cover, and needed care with $\beta$ and $z$. Diffusion and flow policies take another
route: they learn to turn noise into a chunk, step by step, and sample from all the modes of the demonstrations
without an encoder or a KL term at all.
"""))
