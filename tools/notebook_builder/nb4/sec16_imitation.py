"""Part 16 · Imitation: behaviour cloning and DAgger.

The scripted pick-and-place expert (Part 4's inverse kinematics as the teacher), the demonstration set and why it is
split by episode, behaviour cloning as supervised regression trained live, success against the number of
demonstrations, the learner leaving the demonstrations (20 of them), the stall over the cube (300 of them) and
the hybrid test that locates it in the motion, DAgger and what its labels did and did not buy, and what the action
means (deltas against absolute targets).
"""
from common import md, code, src, video, quiz_cells, exercise_cells

PART = 16
CELLS = []

# ------------------------------------------------------------------------------------------------------ header
CELLS.append(md(r"""
---
# Part 16 · Imitation: behaviour cloning and DAgger

Try writing a reward for "put the red cube in the purple zone". A reward of 1 when the cube lands is correct and
almost useless: a random arm never lands it, so reinforcement learning (Part 14) would see nothing but zeros. A
shaped reward ("get close to the cube, then close the fingers, then lift...") is a hand-written controller in
disguise, and every term is a chance for the robot to find a loophole. Yet *showing* the task is easy: a person with
a joystick, or a program that knows where everything is, does it in four seconds. **Imitation learning learns the
policy from such demonstrations instead of from a reward.**

You know supervised learning well, and the first half of this Part is exactly that: inputs are what the robot
observes, targets are what the demonstrator did, and the loss is a mean squared error. Three things are new, and
they are the subject of the second half.

* The data come from an expert acting in a simulator, one step after another, so neighbouring rows are near
  copies of each other.
* The learner's own small mistakes take it to states the expert never visited, where it has no data at all.
* Success is measured by **running** the policy, not by a validation loss.

**What you build**

* The teacher: a scripted pick-and-place expert driven by Part 4's inverse kinematics, and 300 demonstrations
  recorded from it.
* Behaviour cloning, trained live, and how its success grows with the number of demonstrations.
* Two ways it fails, measured: from 20 demonstrations the hand leaves the demonstrations and parks on the table;
  from 300 it sometimes stops with its open fingers around the cube, about a centimetre above where they should
  close.
* DAgger, which asks the expert what it would do in the states the learner reaches, and an honest account of what
  that buys on this task.

**Notation.** A demonstration is a sequence of pairs $(o_t, a_t)$: the observation and the expert's action at step
$t$. A policy $\pi_\theta(o) \approx a$ is a network with parameters $\theta$: from here on $\theta$ names a
network's weights, the usual convention (in Parts 14 and 15 it was the pole's angle, and the weights had no letter).
Positions are in metres in the world frame of Part 13: the table surface is $z = 0$, the robot's base is at the
origin and $x$ points away from it across the table.
"""))

CELLS.append(video(16))

CELLS.append(code(r"""
# Part 16 uses the pick-and-place task, its scripted expert and the cloning code of r101.learn.
from r101.learn import hub                                   # the shipped checkpoints and demonstration sets
from r101.envs.tabletop import PickPlace, TASKS, CUBE_COLOURS, ZONE_COLOURS, STATE_DIM, ACTION_STEP
from r101.expert import PickPlaceExpert, relabel
from r101.learn.bc import load_bc, dagger_log
torch.set_num_threads(2)     # 2 threads, the setting the shipped files were trained with (each stores `threads`)
"""))

# ------------------------------------------------------------------------------------------------------ 16.1
CELLS.append(md(r"""
## 16.1 The teacher: your own controller

The expert of this notebook is not a person. It is a short program, `r101/expert.py`, and it is built from things
you have already written. Every control step (20 a second) it reads the **true** state from the simulator (where
the hand is, how far the fingers are open, where the cube and the zone are) and decides which stage of the task
that state belongs to:

| Stage | When | Action |
|---|---|---|
| above the cube | fingers open, hand not yet over the cube | move towards a point over the cube, 11 cm above the table (9 cm above the cube's centre) |
| down | hand within 6 mm of the cube sideways | descend to the cube's mid-height |
| close | fingers around the cube | close, and wait until they stop moving |
| lift and carry | holding the cube | rise to 13 cm, move so the cube is over the zone |
| down and open | cube over the zone | lower it to the table, open the fingers |

An action is four numbers, `[dx, dy, dz, grip]`, each in $[-1, 1]$. The first three move the *commanded* hand
position by up to 2 cm per step (so `dz = -0.5` means "1 cm lower than now"), and `grip > 0` closes the fingers.
The environment turns the commanded position into joint angles with `ik_dls` from Part 4 (hand pointing straight
down, posture pulled towards the home pose), and the Panda's joint position servos, the PD loop of Part 6, drive
the joints there. So the stack under every policy of this Part is:

**policy → hand displacement → inverse kinematics (Part 4) → joint targets → PD servos (Part 6) → physics.**

The servos at the bottom are the **PD underneath** of the course's loop: they act at every physics step of 2 ms, 25
times for each 50 ms action, and keep the arm stiff between two decisions of the policy. At the top, every policy of
Parts 16 to 18 is placed as Part 14's were: it is handed the simulator's true state as numbers (16.2 lists them), so
it senses and estimates nothing. Policies that read camera images come in Part 19.

Note what the expert does *not* use: no camera, no perception, no motion planner. It cheats by reading the
simulator's true state, which is exactly what makes it a cheap teacher. With `noise > 0` each episode draws its own
approach height, a sideways offset of the approach, a travel height and a speed, and free-space moves get Gaussian
noise, so that no two demonstrations are alike. Here is the first demonstration of the dataset this Part trains on,
replayed from its seed.
"""))

CELLS.append(code(r"""
demos, demos_config, demos_metrics = hub.load_demos("pick_demos.npz")
print("dataset:", demos_config)
print(f"{demos_metrics['successful']} of {demos_metrics['attempted']} attempted expert episodes succeeded "
      f"({demos_metrics['steps']:,} steps in all)")

def front_view(env):
    '''The front camera, cropped to the arm and the work area (380 x 420 pixels).'''
    return env.render("front", 640, 480)[30:450, 130:510]


first = 0                                                         # demonstration number 0
task = (CUBE_COLOURS[demos["task"][first, 0]], ZONE_COLOURS[demos["task"][first, 1]])
seed = int(demos["seed"][first])
env, expert = PickPlace(), PickPlaceExpert(noise=demos_config["noise"], seed=seed)    # as collect_pick_demos does
obs, done = env.reset(seed=seed, task=task), False
actions, frames = [], [front_view(env)]
while not done:
    actions.append(expert.act(env))
    obs, _, done, info = env.step(actions[-1])
    if env.steps % 2 == 0:                                        # every other step, played at 10 frames a second:
        frames.append(front_view(env))                            # real time (20 control steps a second)
actions = np.array(actions)
print(f'task: "{obs["instruction"]}", {len(actions)} steps, success: {info["success"]}')
print("the replay reproduces the stored actions:", np.allclose(actions, demos["action"][demos["episode"] == first], atol=1e-6))
show_video(frames, fps=10, width=380)
"""))

CELLS.append(code(r"""
fig, ax = plt.subplots(figsize=(10, 3.4))
t = np.arange(len(actions))
for i, (name, colour) in enumerate(zip(["dx", "dy", "dz"], PALETTE)):
    ax.plot(t, actions[:, i], color=colour, lw=1.4, label=name)
ax.plot(t, actions[:, 3], color=INK2, lw=2, ls="--", label="grip (> 0 closes)")
closes, opens = np.flatnonzero(actions[:, 3] > 0)[[0, -1]]
for step, what, side in [(closes, "fingers close", "left"), (opens + 1, "fingers open", "right")]:
    ax.axvline(step, color=MUTED, lw=1, ls=":")                  # each tag on the inner side of its line
    ax.text(step + (0.8 if side == "left" else -0.8), 1.08, what, color=MUTED, fontsize=9, ha=side)
ax.set_ylim(-1.15, 1.25)
finish(ax, "Demonstration 0: the expert's four action numbers at every step", "step (20 per second)", "action")
ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0))
plt.tight_layout(); plt.show()
"""))

CELLS.append(md(r"""
**What to notice**

* In free space the largest component sits near this episode's top speed (each episode draws a speed between
  0.7 and 1), and the noise roughens the moves. Then the expert **slows down as it arrives**: its displacement is a
  fixed fraction (0.3) of the remaining distance, so `dz` shrinks to zero just before the fingers close, and again
  just before they open. Keep that in mind: 16.5 comes back to it.
* The grip is a switch: open until the hand is around the cube, closed while carrying, open at the end. Right after
  closing, the hand rises straight up (`dx` and `dy` zero, `dz` positive) before it carries the cube sideways.
* The episode ends the moment the cube rests in the zone with the fingers open: there is no retreat afterwards.
"""))

# ------------------------------------------------------------------------------------------------------ 16.2
CELLS.append(md(r"""
## 16.2 The dataset

A demonstration set is a table with one row per control step. Each row holds what the policy will be shown and
what the expert did. The policy sees **21 numbers**: the 15-number state of the environment followed by the task as
a one-hot vector of six (three cube colours times two zone colours). The 300 episodes cycle through the six tasks,
and their layouts are random.
"""))

CELLS.append(src("learn.bc", "pick_features", "pick_dataset"))

CELLS.append(code(r"""
names = (["hand x", "hand y", "hand z", "finger opening", "cube x", "cube y", "cube z", "zone x", "zone y"]
         + [f"other cube {k} {c}" for k in (1, 2) for c in "xyz"] + [f"task {cube[0]}{zone[0]}" for cube, zone in TASKS])
obs_all, act_all = pick_dataset(demos)
lengths = np.bincount(demos["episode"])
print(f"observations {obs_all.shape}, actions {act_all.shape}, {len(lengths)} episodes of {lengths.min()} to "
      f"{lengths.max()} steps (median {np.median(lengths):.0f})")
print("\nrow 30 of demonstration 0:")
for name, value in zip(names, obs_all[30]):
    print(f"   {name:16s} {value:8.3f}")
print("   action          ", act_all[30].round(3))
"""))

CELLS.append(md(r"""
**Normalisation.** The 21 columns live on different scales: a hand coordinate varies by tens of centimetres, the
heights of the two other cubes hardly at all (they rest on the table), a one-hot column is 0 or 1. A network trained on
raw numbers would see some inputs a hundred times larger than others. So `bc_train` standardises every column with
the data's own mean and standard deviation, $(x - \mu)/\sigma$, and the actions too; columns that hardly vary are
only shifted. The statistics belong to the policy: they are stored in its checkpoint, and every observation at run
time is normalised with the training data's numbers.
"""))

CELLS.append(src("learn.bc", "Normalizer"))

CELLS.append(code(r"""
obs_norm = Normalizer().fit(obs_all)
for k in [0, 2, 3, 6, 9, 15]:
    print(f"{names[k]:16s} mean {obs_norm.mean[k]:7.3f}   std {obs_norm.std[k]:6.3f}")
z = obs_norm(obs_all)
print(f"\nafter normalising: every column's mean within {np.abs(z.mean(0)).max():.4f} of 0; std 1, except the "
      f"columns that hardly vary and are only shifted: {[n for n, sd in zip(names, z.std(0)) if sd < 0.5]}")
"""))

# ------------------------------------------------------------------------------------------------------ 16.3
CELLS.append(md(r"""
## 16.3 Behaviour cloning is supervised learning

Behaviour cloning fits a network to the pairs and then acts with it:

$$\theta^\star = \arg\min_\theta \; \frac{1}{N}\sum_{i} \big\lVert \pi_\theta(o_i) - a_i \big\rVert^2, \qquad
\text{then at every step } a_t = \pi_{\theta^\star}(o_t).$$

The network is a plain multilayer perceptron, from the 21 normalised inputs to the 4 normalised actions, and the
training loop is the one you have written many times. `make_policy_fn` wraps the trained network as a function
from a NumPy observation to a NumPy action; it clips the action to $[-1, 1]$ and turns a non-finite output into 0,
so that a diverging network cannot send the arm anywhere strange.
"""))

CELLS.append(src("learn.bc", "MLPPolicy", "make_policy_fn", "bc_train"))

CELLS.append(md(r"""
**Split by episode, not by step.** To measure how well a network fits, hold some data out. The obvious way, a
random 20% of the rows, is wrong here: consecutive rows of one episode are nearly the same row (the hand moves
at most 2 cm per step), so a held-out row almost always has its twin in the training set, and the score measures
memory. Hold out whole episodes instead. The next exercise asks you to write that split; the cell after it measures
how much the leak flatters the score.
"""))

CELLS += exercise_cells("16.1",
    r"""
### Exercise 16.1 · Split a demonstration set by episode

Implement `split_by_episode(data, fraction, rng)`. `data` is a dict of per-step arrays of equal length; one of them,
`data["episode"]`, says which episode each row belongs to (the ids need not be 0, 1, 2, ..., and episodes have
different lengths). Choose `round(fraction * E)` of the `E` episodes **at random with `rng`** for the test set,
and return `(train, test)`: two dicts with the same keys as `data`, each holding the rows of its episodes, in their
original order. Every row goes to exactly one side, and no episode has rows on both sides. Leave `data` unchanged.
""",
    r"""
def split_by_episode(data, fraction, rng):
    # YOUR CODE HERE
    raise NotImplementedError
""",
    r"""
def _tests(fn):
    lengths = {3: 5, 8: 9, 11: 4, 20: 12, 21: 6, 40: 7, 41: 10, 57: 3, 60: 8, 72: 11}     # ids and unequal lengths
    episode = np.concatenate([np.full(n, e) for e, n in lengths.items()])
    step = np.concatenate([np.arange(n) for n in lengths.values()])
    data = {"episode": episode, "step": step, "state": np.column_stack([episode, step]).astype(float),
            "action": (1000 * episode + step).astype(float), "row": np.arange(len(episode))}
    before = {k: v.copy() for k, v in data.items()}
    out = fn(data, 0.36, np.random.default_rng(1))                 # round(0.36 * 10) = 4 test episodes
    assert isinstance(out, tuple) and len(out) == 2, "return a pair (train, test)"
    train, test = out
    assert set(train) == set(data) and set(test) == set(data), "both dicts need every key of data"
    assert all(np.array_equal(data[k], before[k]) for k in data), "data was modified; build new arrays instead"
    assert len(train["episode"]) + len(test["episode"]) == len(episode), "every row must go to exactly one side"
    for part in (train, test):
        assert all(len(part[k]) == len(part["episode"]) for k in part), "all arrays of one side must have equal length"
        assert np.array_equal(part["action"], 1000 * part["episode"] + part["step"]) and np.array_equal(
            part["state"][:, 0], part["episode"]), "the arrays are no longer row-aligned: select the same rows in each"
    both = set(train["episode"].tolist()) & set(test["episode"].tolist())
    assert not both, (f"episodes {sorted(both)} have rows on both sides: that is a split by step, which leaks "
                      "near-copies of the test rows into training. Choose whole episodes")
    test_episodes = sorted(set(test["episode"].tolist()))
    assert test_episodes, "the test set is empty: it should hold round(fraction * E) whole episodes"
    assert not (len(test_episodes) < 4 and max(test_episodes) < len(lengths)), (
        f"the test set holds only episodes {test_episodes}: you drew ids from 0, 1, ..., E - 1, as if the episodes "
        "were numbered from 0 (the demonstration sets of this Part are), but the ids here are "
        + str(sorted(lengths)) + ". Draw among np.unique(data['episode'])")
    counts = [len(set(fn(data, 0.36, np.random.default_rng(s))[1]["episode"].tolist())) for s in range(12)]
    assert len(set(counts)) == 1 or max(counts) > 4, (
        f"with different rngs the test set holds {sorted(set(counts))} episodes: some episode was drawn twice. "
        "Draw without replacement (rng.permutation, or rng.choice(..., replace=False))")
    assert len(set(counts)) == 1, (f"with different rngs the test set holds {sorted(set(counts))} episodes: the "
                                   "number of test episodes is round(fraction * E), the same for every rng (the "
                                   "fraction counts episodes, not rows)")
    assert len(test_episodes) != 3, ("3 test episodes for fraction 0.36 is int(0.36 * 10), rounded down; the number "
                                     "is round(fraction * E) = 4")
    assert len(test_episodes) == 4, (f"expected round(0.36 * 10) = 4 test episodes (the fraction counts episodes), "
                                     f"got {len(test_episodes)}")
    n_032 = len(set(fn(data, 0.32, np.random.default_rng(1))[1]["episode"].tolist()))
    assert n_032 != 4, ("4 test episodes for fraction 0.32 is ceil(0.32 * 10), rounded up; the number is "
                        "round(fraction * E) = 3")
    assert n_032 == 3, f"expected round(0.32 * 10) = 3 test episodes for fraction 0.32, got {n_032}"
    for e in test_episodes:
        assert np.array_equal(test["step"][test["episode"] == e], np.arange(lengths[e])), (
            f"episode {e} in the test set should keep all its rows, in order")
    for name, part in (("train", train), ("test", test)):
        assert np.all(np.diff(part["row"]) > 0), (
            f"the {name} rows are not in their original order: keep data's order (select rows with one boolean "
            "mask), not the order in which the episodes were drawn")
    picks = {tuple(sorted(set(fn(data, 0.36, np.random.default_rng(s))[1]["episode"].tolist()))) for s in range(8)}
    assert len(picks) > 1, ("every rng gives the same test episodes: choose them at random with rng "
                            "(rng.permutation or rng.choice), not by position")
    for s in range(5):
        a, b = (sorted(set(fn(data, 0.36, np.random.default_rng(s))[1]["episode"].tolist())) for _ in range(2))
        assert a == b, (f"two calls with generators of the same seed ({s}) chose test episodes {a} and {b}: you drew "
                        "with another random source (Python's random, np.random), which ignores rng. Draw with "
                        "rng.permutation or rng.choice, so that the same rng always gives the same split")
""",
    r"""
def split_by_episode(data, fraction, rng):
    episodes = np.unique(data["episode"])
    test_episodes = rng.permutation(episodes)[:round(fraction * len(episodes))]
    held = np.isin(data["episode"], test_episodes)          # a row is held out when its episode is
    return ({k: v[~held] for k, v in data.items()}, {k: v[held] for k, v in data.items()})
""", "split_by_episode")

CELLS.append(md(r"""
The leak, measured. The next cell trains the same network twice on 60 demonstrations, once with a random 20% of the
rows held out and once with 12 of the 60 episodes held out whole, and compares the error on the held-out part.
"""))

CELLS.append(code(r"""
print("two trainings on 60 demonstrations: "
      + ("about 3 s on the build machine's CPU, under load (a laptop may differ)" if not FAST
         else "a second or two (fast mode)"))
obs60, act60 = pick_dataset(demos, episodes=60)
episode60 = demos["episode"][demos["episode"] < 60]
rng = np.random.default_rng(0)
splits = {"by step (20% of rows)": rng.random(len(obs60)) < 0.2,
          "by episode (12 of 60 episodes)": np.isin(episode60, rng.permutation(60)[:12])}
for name, held in splits.items():
    fit_fn, *_ = bc_train(obs60[~held], act60[~held], scaled(60, 2), device=DEVICE, seed=0)
    train_error = np.mean((fit_fn(obs60[~held]) - act60[~held]) ** 2)
    held_error = np.mean((fit_fn(obs60[held]) - act60[held]) ** 2)
    print(f"split {name:31s}: error on training rows {train_error:.3f}, on held-out rows {held_error:.3f}")
"""))

CELLS.append(md(r"""
**What to notice.** Both networks fit their training rows about equally well. The split by step reports a
held-out error close to its training error; the split by episode reports a clearly larger one. The second is the
honest number: a policy at test time meets a whole new layout, not a row it has seen the neighbours of.
"""))

CELLS.append(md(r"""
To score a policy, run it. `evaluate_pick` plays episodes on layouts no demonstration used (seeds at or above
$2^{31}$; the demonstrations drew theirs below), cycling through the six tasks, and records which **stages** each
episode reached, read from the simulator's true state: the hand *above* the cube (within 2 cm sideways), the cube
*reached* (between the fingers), *lifted* (its centre at least 4 cm high), and *success*. It also records whether
the hand ended **parked**: down at the table, more than 2 cm from the cube.
"""))

CELLS.append(src("learn.bc", "eval_seeds", "pick_stages", "pick_episode", "evaluate_pick"))

CELLS.append(md(r"""
Now clone the expert from all 300 demonstrations. The settings are those of the shipped checkpoint
`pick_bc_300.pt` (about 8,000 Adam steps, batch 256, two hidden layers of 256, training seed 2), so the stored
evaluation on 100 layouts can be printed beside a quick live one on 10.
"""))

CELLS.append(code(r"""
epochs = scaled(99, 2)                                             # 99 passes over 20,689 rows: about 8,000 Adam steps
print(f"training on {len(obs_all):,} rows for {epochs} epochs on {DEVICE}: "
      + ("about 15 s on the build machine's CPU, under load (a laptop may differ)" if not FAST
         else "a few seconds (fast mode)"))
start = time.perf_counter()
policy_300, model_300, norms_300, fit_300 = bc_train(obs_all, act_all, epochs, seed=2, device=DEVICE)
print(f"done in {time.perf_counter() - start:.0f} s; training loss {fit_300['loss'][0]:.3f} after the first epoch, "
      f"{fit_300['loss'][-1]:.3f} after the last")
"""))

CELLS.append(code(r"""
STAGES = ("above", "reached", "lifted", "success")
EVAL_SEED = 12345                                                   # the layouts every shipped file was scored on
n_live = scaled(10, 2)
print(f"{n_live} evaluation episodes: about 2 to 4 s on the build machine's CPU, under load (a laptop may differ)")
live = evaluate_pick(policy_300, n_live, seed=EVAL_SEED)
shipped_300 = load_bc(hub.require("pick_bc_300.pt"), device=DEVICE)
policy_300_shipped, metrics_300 = shipped_300[0], shipped_300[4]
print(f"{'':32s}" + "".join(f"{s:>9s}" for s in (*STAGES, "parked")))
print(f"{f'trained here, {n_live} layouts':32s}" + "".join(f"{live[s]:9.2f}" for s in (*STAGES, "parked")))
print(f"{'pick_bc_300.pt, 100 layouts':32s}" + "".join(f"{metrics_300[s]:9.2f}" for s in (*STAGES, "parked")))
"""))

CELLS.append(md(r"""
Cloning works: the arm picks up the cube it is asked for and places it in the zone it is asked for, on layouts it
has never seen, most of the time. (Ten layouts are a small sample, so the live row can differ from the stored one
by ten or twenty points either way; on a different machine the network itself differs slightly too.)

Two ways an episode can fail will matter below. **Parked**, defined above: the hand down at the table, away from
the cube. And **stalled**, the definition used by the training registry (`tools/train/nb4.py`, whose function
`_stalled` is copied in the next cell, because the library does not provide one): an episode that ran out of time
with the hand within 5 mm of where it ended for its last 20 steps, the fingers open, the cube still on the table,
and the hand not parked.
"""))

CELLS.append(code(r"""
def stalled(run):
    '''A failed episode that ended at the time limit with the hand still for its last 20 steps (within 5 mm), the
    fingers open, the target cube on the table and the hand not parked.'''
    s = run["states"]
    if run["success"] or run["reason"] != "time limit" or run["parked"]:
        return False
    still = np.linalg.norm(s[-21:, :3] - s[-1, :3], axis=1).max() < 0.005
    return bool(still and s[-1, 3] > 0.06 and s[-1, 6] < 0.03)
"""))

CELLS.append(md(r"""
How much does success depend on having 300 demonstrations? Every point of the curve below is a network trained and
then run on 100 layouts, far more than a cell should run, so the curve comes from the file `pick_bc_curve.pt`: the
same training function at 10, 20, 50, 100 and 300 demonstrations, each trained for about 8,000 Adam steps whatever
the size (so a small set is not under-trained), three training seeds each, scored on the same 100 layouts. With `TRAIN = True` the cell retrains all of it.
"""))

CELLS.append(code(r"""
curve_file = hub.load_checkpoint("pick_bc_curve.pt")
curve = curve_file["metrics"]
if TRAIN:
    cfg = curve_file["config"]
    curve_sizes = cfg["sizes"] if not FAST else [cfg["sizes"][0], cfg["sizes"][-1]]
    curve_seeds = cfg["seeds"][:scaled(len(cfg["seeds"]), 1)]
    extra_seeds = [s for s in cfg.get("more_seeds_300", []) if s not in curve_seeds][:scaled(99, 1)]
    print(f"TRAIN: retraining {len(curve_sizes) * len(curve_seeds) + len(extra_seeds)} networks and evaluating each "
          f"on {scaled(100, 2)} layouts; the shipped run took {curve['wall_seconds'] / 60:.0f} minutes on the build "
          "machine, under load (a laptop may differ)")

    def curve_point(n, seed):
        '''Cloning from the first n demonstrations, about cfg["adam_steps"] Adam steps; its rates on the layouts.'''
        obs_n, act_n = pick_dataset(demos, episodes=n)
        epochs_n = max(1, round(scaled(cfg["adam_steps"], 40) / -(-len(obs_n) // cfg["batch_size"])))
        fn, *_ = bc_train(obs_n, act_n, epochs_n, cfg["batch_size"], cfg["lr"], tuple(cfg["hidden"]), DEVICE, seed,
                          cfg["loss"])
        r = evaluate_pick(fn, scaled(100, 2), seed=EVAL_SEED)
        return len(obs_n), {"success": r["success"], "parked": r["parked"],
                            "stalled": float(np.mean([stalled(e) for e in r["episodes"]]))}

    curve = {"sizes": curve_sizes, "seeds": curve_seeds, "rows": [], "success": [], "parked": [], "stalled": []}
    for n in curve_sizes:
        points = [curve_point(n, s) for s in curve_seeds]
        curve["rows"].append(points[0][0])
        for k in ("success", "parked", "stalled"):
            curve[k].append([p[k] for _, p in points])
    if extra_seeds:
        more_success = [curve_point(curve_sizes[-1], s)[1]["success"] for s in extra_seeds]
        curve["more_seeds_300"] = {"seeds": curve_seeds + extra_seeds, "success": curve["success"][-1] + more_success}
sizes, success = np.array(curve["sizes"]), np.array(curve["success"])           # success: (sizes, seeds)
parked, stalled_share = np.array(curve["parked"]), np.array(curve["stalled"])

fig, (left, right) = plt.subplots(1, 2, figsize=(11.5, 3.8))
for k in range(success.shape[1]):
    left.plot(sizes, success[:, k], "o", color=PALETTE[0], alpha=0.5, label="one training seed" if k == 0 else None)
left.plot(sizes, success.mean(1), color=PALETTE[0], lw=2, label="mean of 3 seeds")
left.set_xscale("log"); left.set_xticks(sizes, [str(n) for n in sizes]); left.set_ylim(-0.03, 1)
finish(left, "Cloning: success against the number of demonstrations", "demonstrations", "success (100 layouts)")
right.plot(sizes, parked.mean(1), "o-", color=PALETTE[7], label="parked at the table, away from the cube")
right.plot(sizes, stalled_share.mean(1), "s-", color=PALETTE[3], label="stalled: still, fingers open, cube not grasped")
right.set_xscale("log"); right.set_xticks(sizes, [str(n) for n in sizes]); right.set_ylim(-0.03, 1)
finish(right, "How the failures end (mean of 3 seeds)", "demonstrations", "share of episodes")
plt.tight_layout(); plt.show()
for n, row, rows in zip(sizes, success, curve["rows"]):
    print(f"{n:4d} demonstrations ({rows:6,} rows): success {' / '.join(f'{v:.2f}' for v in row)}   mean {row.mean():.2f}")
print(f"     at {sizes[-1]} demonstrations, stalled {' / '.join(f'{v:.2f}' for v in stalled_share[-1])}, "
      f"parked {' / '.join(f'{v:.2f}' for v in parked[-1])}")
more_seeds = curve.get("more_seeds_300")
if isinstance(more_seeds, dict) and "success" in more_seeds:
    print(f"\n{sizes[-1]} demonstrations on {len(more_seeds['seeds'])} training seeds {list(more_seeds['seeds'])}: success "
          f"{' / '.join(f'{v:.2f}' for v in more_seeds['success'])}, from {min(more_seeds['success']):.2f} to "
          f"{max(more_seeds['success']):.2f}")
else:
    print(f"\n(the {sizes[-1]}-demonstration point on more training seeds is not in this file yet)")
"""))

CELLS.append(md(r"""
**What to notice**

* Success climbs steeply between 50 and 300 demonstrations, and the seeds of one size can differ by 15 points or
  more: one seed's number is not a result. At 300 demonstrations the last printed line gives success on more
  training seeds than the curve's three, and it spans more than twenty points; the curve's other sizes rest on
  three seeds each. And each of these numbers comes from 100 episodes, which cannot resolve differences of a few
  points.
* Two failures dominate. With 10 or 20 demonstrations many episodes end with the hand **parked** on the table
  somewhere beside the cube; from 50 demonstrations on that is rare. The **stall** (the hand stops, still, with the
  fingers open, until time runs out) occurs at every size, and at 300 it is most of what fails (the printed
  stalled shares against one minus success).

The next two sections take one failure each. First, the parked hand: where does it come from?
"""))

CELLS += quiz_cells("16.1",
    "You clone a policy for wiping a table from 200 demonstrations, holding out 40 whole episodes. A second "
    "network reaches half the held-out error of the first, yet when both are run on the robot the second one "
    "fails more often. What is the most likely reason?",
    ["Held-out demonstrations contain only states that the expert visits; the running policy soon reaches other "
     "states, where neither network's error was ever measured",
     "Held-out rows leaked into training through near-identical neighbours, so the second network's held-out "
     "error is optimistic and its real error is the larger one",
     "Mean squared error averages over the action's components, so a large error in one component (the gripper, "
     "say) can hide behind small ones, and only the robot reveals it",
     "The second network fits the demonstration noise more closely, and a policy needs the noise in its actions "
     "to explore the states it will meet when it runs on the robot"], "A",
    "Held-out demonstrations are drawn from the expert's distribution of states. A cloned policy runs on its own "
    "distribution: after a small mistake it is somewhere the expert never was, and a low error on the expert's "
    "states says little about its error there (16.4 shows a learner leaving the demonstrations). That is why "
    "imitation policies are scored by running them. The leak is real for a split by step, but this split held out "
    "whole episodes. Averaging over components can hide a bad gripper, but it would not reverse the ranking in "
    "general and is not the systematic reason. And cloning does not explore: noise in executed actions can help "
    "(as noise during data collection: see 'On a real robot'), not noise reproduced by the network.")

# ------------------------------------------------------------------------------------------------------ 16.4
CELLS.append(md(r"""
## 16.4 Off the demonstrations: 20 of them

Look at the task from the side. Two numbers say most of what matters while the hand goes for the cube: how far
the hand is from the cube **sideways** (horizontally, in any direction) and how **high** the hand is. In that
plane every demonstration draws the same shape: in from high up and to the side, along a slope, to a point over the
cube about 11 cm above the table (each demonstration draws its own height, between 9 and 14 cm); then straight down
onto it, and up again with the cube in the fingers (sideways distance 0).
The 20 demonstrations of `pick_bc_20.pt` form a narrow **tube** in this picture. Below, the learner cloned from
them runs on 12 new layouts.
"""))

CELLS.append(code(r"""
def side_view(states):
    '''(T, 2) for a (T, 15) array of states: the hand's sideways distance from the target cube, and its height (m).'''
    states = np.atleast_2d(states)
    return np.column_stack([np.linalg.norm(states[:, 0:2] - states[:, 4:6], axis=1), states[:, 2]])


policy_20, _, _, config_20, metrics_20 = load_bc(hub.require("pick_bc_20.pt"), device=DEVICE)
source_20, layouts_20 = "pick_bc_20.pt", config_20["evaluation"]["episodes"]
if TRAIN:
    print(f"TRAIN: retraining from {config_20['episodes']} demonstrations ({config_20['epochs']:,} epochs, seed "
          f"{config_20['seed']}): the shipped run trained in {metrics_20['train_wall_seconds']:.0f} s on the build "
          f"machine, under load (a laptop may differ); then {scaled(100, 2)} evaluation episodes, about "
          f"{0.6 * scaled(100, 2):.0f} s")
    obs_20, act_20 = pick_dataset(demos, episodes=config_20["episodes"])
    policy_20, *_ = bc_train(obs_20, act_20, scaled(config_20["epochs"], 2), config_20["batch_size"], config_20["lr"],
                             tuple(config_20["hidden"]), DEVICE, config_20["seed"], config_20["loss"])
    layouts_20, source_20 = scaled(100, 2), "retrained here"
    metrics_20 = evaluate_pick(policy_20, layouts_20, seed=EVAL_SEED)
print(f"{source_20}: {config_20['episodes']} demonstrations; success {metrics_20['success']:.2f}, "
      f"parked {metrics_20['parked']:.2f} ({layouts_20} layouts)")
n_side = scaled(12, 2)
print(f"{n_side} episodes of the learner and {n_side} of the expert: about 6 to 10 s on the build machine's "
      "CPU, under load (a laptop may differ)")
runs_20 = evaluate_pick(policy_20, n_side, seed=EVAL_SEED)["episodes"]
runs_expert = evaluate_pick(lambda features: np.zeros(4), n_side, seed=EVAL_SEED, expert=relabel,
                            expert_dims=(0, 1, 2, 3))["episodes"]   # the clean expert, on the same layouts
tube_20 = side_view(demos["state"][demos["episode"] < 20])
print(f"live, {n_side} layouts: learner parked in {sum(r['parked'] for r in runs_20)}, succeeded in "
      f"{sum(r['success'] for r in runs_20)}; the expert succeeded in {sum(r['success'] for r in runs_expert)}")
"""))

CELLS.append(code(r"""
def distance_to_tube(states, tube):
    '''For every state, the distance (m) in the side view to the nearest state of the demonstrations.'''
    points = side_view(states)
    return np.sqrt(((points[:, None, :] - tube[None, :, :]) ** 2).sum(-1)).min(1)


fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4.4))
for e in range(20):
    left.plot(*(100 * tube_20[demos["episode"][demos["episode"] < 20] == e]).T, color="0.75", lw=1.0, zorder=1, label="the 20 demonstrations" if e == 0 else None)
for r in runs_20:
    colour = PALETTE[7] if r["parked"] else PALETTE[0]
    path = 100 * side_view(r["states"])
    left.plot(*path.T, color=colour, lw=1.2, alpha=0.9, zorder=2)
    left.plot(*path[-1], "o", color=colour, ms=5, zorder=3)
left.plot([], [], color=PALETTE[7], label="learner, ended parked (dot: last step)")
left.plot([], [], color=PALETTE[0], label="learner, other episodes")
left.set(xlim=(0, 30), ylim=(0, 32))
finish(left, "Side view: the demonstrations form a tube", "hand's sideways distance from the cube (cm)",
       "hand height (cm)", legend=False)
left.legend(loc="lower right", fontsize=8)

def plot_tube_distance(ax, groups, legend_outside=False):
    '''For each (runs, colour, name): the median over its episodes of the distance to the nearest state of the 20
    demonstrations at every step (line) and the middle half of the episodes (shading, edged by thin lines); a band
    that runs past the top of the plot says how high it goes. Prints the first and last 10 steps.'''
    steps, top = np.arange(200), 6.3
    for runs, colour, name in groups:
        gaps = np.full((len(runs), len(steps)), np.nan)
        for i, r in enumerate(runs):
            gap = 100 * distance_to_tube(r["states"], tube_20)
            gaps[i, :len(gap)] = gap[:len(steps)]
        alive = np.sum(~np.isnan(gaps), axis=0) >= min(3, len(runs))     # plot a step only while 3 or more episodes run
        gaps = gaps[:, alive]
        low, high = np.nanpercentile(gaps, [25, 75], axis=0)
        ax.plot(steps[alive], np.nanmedian(gaps, 0), color=colour, lw=2, label=name + ", median")
        ax.fill_between(steps[alive], low, high, color=colour, alpha=0.12, lw=0)
        for edge in (low, high):
            ax.plot(steps[alive], edge, color=colour, lw=0.7, alpha=0.6)
        if high.max() > top:                                            # say where the band goes beyond the plot
            first = steps[alive][np.argmax(high > top)]
            ax.text(first + 3, top - 0.15, f"↑ this band reaches {high.max():.0f} cm", color=colour, fontsize=8,
                    va="top")
    ax.plot([], [], color=MUTED, lw=8, alpha=0.12, label="shading: the middle half of the episodes")
    finish(ax, "How far each run is from the nearest demonstrated state", "step", "distance in the side view (cm)",
           legend=False)
    ax.set_ylim(0, top)
    ax.legend(**({"loc": "upper left", "bbox_to_anchor": (1.01, 1.0)} if legend_outside else {"loc": "upper right"}),
              fontsize=8)
    for runs, _, name in groups:
        first = np.median([distance_to_tube(r["states"][:10], tube_20).max() for r in runs])
        last = np.median([distance_to_tube(r["states"][-10:], tube_20).max() for r in runs])
        print(f"{name:30s} median distance from the tube: first 10 steps {100 * first:.1f} cm, "
              f"last 10 steps {100 * last:.1f} cm")


plot_tube_distance(right, [(runs_expert, MUTED, "expert on the same layouts"),
                           (runs_20, PALETTE[7], "learner (20 demonstrations)")])
plt.tight_layout(); plt.show()
"""))

CELLS.append(md(r"""
**What to notice**

* The expert, on layouts it was never recorded on, starts within about a centimetre of some demonstrated state and
  closes in to about a millimetre: the 20 demonstrations cover where it goes, in this picture.
* The learner starts about as close to the tube as the expert does (the printed first-10-steps numbers) and then
  leaves it: the distance grows during the approach, from about step 20, instead of shrinking, and it never comes
  back. The episodes that end **parked** come down to the
  table beside the cube: a region of the picture that no demonstration ever visits, because the expert only
  descends once it is lined up over the cube.
* Once there, the learner stays. At a state the demonstrations do not contain, nothing in the data says "rise,
  move over, try again", so the network's output is whatever its weights extrapolate to.

This is **compounding error**, the classic failure of behaviour cloning. Each step's action is a little off; the
next state is a little outside the data; nothing in the data constrains the network's action there, so the
following action can be further off; and the deviations accumulate over the episode instead of averaging out. Supervised learning assumes the test
inputs come from the training distribution; a policy chooses its own test inputs. Ross and Bagnell (*Efficient
Reductions for Imitation Learning*, AISTATS 2010) made this precise: if the learner errs with probability
$\varepsilon$ on the expert's states, its total cost over an episode of $T$ steps can grow like $\varepsilon T^2$,
not $\varepsilon T$, because one early mistake can spoil every step after it. The distance curve above is that
intuition in one picture: one departure from the demonstrations that is never undone, so every later step pays for
it. What it does not show is the scaling: every episode here has the same horizon, and how the cost grows with $T$
was not measured.

A parked episode, as a clip (every fifth step, filmed from beside the cube so that the hand and the cube are both
in view):
"""))

CELLS.append(code(r"""
def close_view(run):
    '''A camera 50 cm from the run's target cube, looking across the line from the cube to where the hand ended.'''
    s = run["states"][-1]
    camera = mujoco.MjvCamera()
    camera.lookat[:] = [s[4], s[5], 0.05]
    away = s[0:2] - s[4:6]
    camera.azimuth = np.degrees(np.arctan2(away[1], away[0])) + 90 if np.linalg.norm(away) > 0.01 else 180.0
    camera.elevation, camera.distance = -15.0, 0.5
    return camera


def clip_episode(policy_fn, run, every=5):
    '''Frames of policy_fn replayed on the layout and task of run, filmed with close_view(run) every `every` steps.'''
    env, camera = PickPlace(), close_view(run)
    obs, done, frames = env.reset(seed=run["seed"], task=run["task"]), False, []
    while not done:
        if env.steps % every == 0:
            frames.append(env.render(camera, 380, 300))
        obs, _, done, _ = env.step(policy_fn(pick_features(obs)))
    return frames


parked_run = next((r for r in runs_20 if r["parked"]), None)
if parked_run is None:
    print(f"none of these {len(runs_20)} episodes parked; run the cell with another evaluation seed to find one")
else:
    print(f"layout seed {parked_run['seed']}, task {parked_run['task']}: ended {100 * parked_run['final_distance']:.1f} cm "
          f"from the cube, hand {100 * parked_run['states'][-1, 2]:.1f} cm above the table")
    display(show_video(clip_episode(policy_20, parked_run), fps=10, width=380))
"""))

# ------------------------------------------------------------------------------------------------------ 16.5
CELLS.append(md(r"""
## 16.5 Stalled over the cube: 300 of them

With 300 demonstrations the hand no longer parks (the stored parked share in 16.3 is 0.00). The failures left are
mostly **stalls**, as defined in 16.3. The next cell runs the shipped `pick_bc_300.pt` on 20 new layouts and
prints where its stalls end, as heights of the hand point above the **cube's centre**. The cube is 4 cm tall, so
its top face is 2 cm above its centre, and the fingertips reach 9 mm below the hand point.
"""))

CELLS.append(code(r"""
n_stall = scaled(20, 2)
print(f"{n_stall} evaluation episodes: about 4 to 8 s on the build machine's CPU, under load (a laptop may differ)")
runs_300 = evaluate_pick(policy_300_shipped, n_stall, seed=EVAL_SEED)["episodes"]
stalls = [r for r in runs_300 if stalled(r)]
low_stalls = [r for r in stalls if r["states"][-1, 2] - r["states"][-1, 6] < 0.03]     # under 3 cm above the centre
print(f"pick_bc_300.pt, stored over 100 layouts: success {metrics_300['success']:.2f}, stalled {metrics_300['stalled']:.2f}; "
      f"the median stall ends {100 * metrics_300['stall_distance']:.1f} cm sideways from the cube's centre and "
      f"{100 * metrics_300['stall_height']:.1f} cm above it")
print(f"live, {n_stall} layouts: success {np.mean([r['success'] for r in runs_300]):.2f}, stalled {len(stalls)} of "
      f"{n_stall}, of which {len(low_stalls)} low (under 3 cm above the cube's centre)")
for r in stalls:
    s = r["states"][-1]
    print(f"   stall: hand {100 * r['final_distance']:.1f} cm sideways and {100 * (s[2] - s[6]):.1f} cm above the cube's centre, "
          f"fingers open {100 * s[3]:.1f} cm")
"""))

CELLS.append(md(r"""
Is the stall a problem of *when to close the fingers* or of *where to move the hand*? A clean experiment separates
the two. `evaluate_pick` takes an optional `expert` and the action components it decides: with
`expert_dims=(3,)` the expert decides the grip at every step while the learner moves the hand; with
`expert_dims=(0, 1, 2)` the expert moves the hand and the learner decides the grip. Both hybrids were run on the
100 layouts when the checkpoint was built, and the results are stored in it:
"""))

CELLS.append(code(r"""
rows = [("learner alone", metrics_300), ("expert decides the grip", metrics_300["expert_grip"]),
        ("expert moves the hand", metrics_300["expert_motion"])]
print(f"{'pick_bc_300.pt, 100 layouts':28s}" + "".join(f"{s:>9s}" for s in (*STAGES, "stalled")))
for name, m in rows:
    print(f"{name:28s}" + "".join(f"{m[s]:9.2f}" for s in (*STAGES, "stalled")))
"""))

CELLS.append(md(r"""
**What to notice.** Handing the grip to the expert does not help; handing it the motion, with the learner still
deciding when to close, succeeds on every one of the 100 layouts (1.00). (This is one training seed: the file holds
the hybrids of this network only.) **The failure is in the motion.** The learner knows when to close the fingers;
its hand just does not get to where closing is right.

Why would the hand stop there? A stall is a fixed point of the loop: the hand stays still only where the policy's
motion output is zero. Recall the demonstration traces of 16.1: as the expert arrives over the cube its
displacements shrink (0.3 of the remaining distance per step), and at the grasp height they drop to *exactly* zero
while the fingers close. So right above the cube the labels say "descend slowly" and, a few millimetres lower,
"stop and close": a step. One reading of the stall, which the next cells illustrate but do not prove: a regression
network cannot draw that step, it rounds it off, and its motion output passes through zero somewhere near the
step; whether that zero comes below or above the height where its grip output switches to "close" decides the
episode.

The cell below draws the teacher's labels near the cube (every step of the 300 demonstrations with the hand within
1 cm of the cube sideways, up to the step at which the teacher closes) against the hand's height, and beside them
it probes the cloned policy along a vertical line above the cube: the state at the last step before the fingers
began to close (or the stall's final state), with only the hand's height changed.
"""))

CELLS.append(code(r"""
heights = np.linspace(-0.005, 0.04, 91)                    # hand height above the cube's centre (m)

def probe(policy_fn, run):
    '''Policy outputs (dz, grip) with the hand moved up and down above the cube, everything else as in `run`.'''
    s = run["states"]
    closing = np.flatnonzero(s[:, 3] < 0.075)              # the fingers start closing at this step
    k = closing[0] - 1 if len(closing) else len(s) - 1
    features = np.repeat(pick_features({"state": s[k], "task": run["task"]})[None], len(heights), 0)
    features[:, 2] = s[k, 6] + heights                     # hand height = cube's centre + offset
    out = policy_fn(features)
    return out[:, 2], out[:, 3]

def crossing(values):
    '''Highest height at which values have reached zero or above (nan if never).'''
    up = np.flatnonzero(values >= 0)
    return heights[up.max()] if len(up) else np.nan

def gap_mm(run):
    '''How far above the grip's switch the motion stops, in millimetres (negative: below it).'''
    dz, grip = probe(policy_300_shipped, run)
    return 1000 * (crossing(dz) - crossing(grip))

# the teacher near the cube: every step up to its first "close", hand within 1 cm sideways and below 4 cm
up_to_close = np.zeros(len(demos["episode"]), dtype=bool)
close_heights = []
for e in range(int(demos["episode"].max()) + 1):
    rows_e = np.flatnonzero(demos["episode"] == e)
    first_close = rows_e[np.argmax(demos["action"][rows_e, 3] > 0)]
    up_to_close[rows_e[0]:first_close + 1] = True
    close_heights.append(demos["state"][first_close, 2] - demos["state"][first_close, 6])
teacher_height = demos["state"][:, 2] - demos["state"][:, 6]
near_cube = up_to_close & (np.linalg.norm(demos["state"][:, 0:2] - demos["state"][:, 4:6], axis=1) < 0.01) & (teacher_height < 0.04)

ok = sorted([r for r in runs_300 if r["success"]], key=gap_mm)
fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2), sharey=True)
for ax, run, title in [(axes[0], ok[len(ok) // 2] if ok else None, "a successful episode (the median one)"),
                       (axes[1], low_stalls[0] if low_stalls else None, "a stalled episode (low)")]:
    teacher = [ax.plot(demos["action"][near_cube, 2], 100 * teacher_height[near_cube], ".", ms=2, color="0.72",
                       label="teacher's dz labels")[0],
               ax.plot(demos["action"][near_cube, 3], 100 * teacher_height[near_cube], "x", ms=4, color="0.55",
                       label="teacher's grip labels")[0]]
    if run is None:
        ax.set_title(f"(no {title} among these {len(runs_300)})"); continue
    dz, grip = probe(policy_300_shipped, run)
    curves = [ax.plot(dz, 100 * heights, color=PALETTE[2], lw=2, label="network's dz (< 0: descend)")[0],
              ax.plot(grip, 100 * heights, color=INK2, lw=2, ls="--", label="network's grip (> 0: close)")[0]]
    ax.axvline(0, color=MUTED, lw=1)
    ax.axhline(2.0, color=MUTED, lw=0.8, ls="--")
    ax.text(0.05, 2.06, "top of the cube", color=MUTED, fontsize=8)
    stop, close = crossing(dz), crossing(grip)
    marks = [ax.axhline(100 * stop, color=PALETTE[2], lw=1.2, ls=":", label=f"motion stops at {100 * stop:.1f} cm"),
             ax.axhline(100 * close, color=INK2, lw=1.2, ls=":", label=f"grip closes below {100 * close:.1f} cm")]
    finish(ax, title, "action (teacher's label, or network's output)",
           "hand above the cube's centre (cm)" if ax is axes[0] else None, legend=False)
    ax.set_ylim(-0.5, 4.0)
    ax.add_artist(ax.legend(handles=marks, loc="upper right", fontsize=8))
    if ax is axes[0]:
        ax.legend(handles=teacher + curves, loc="lower left", fontsize=8)
plt.tight_layout(); plt.show()

print(f"the teacher closes the fingers with the hand {100 * np.median(close_heights):.1f} cm above the cube's centre "
      f"(median over the {len(close_heights)} demonstrations)")
print("how far above the grip's switch the network's motion stops (mm; negative: below it):")
for name, group in [("successful episodes", ok), ("stalls with the hand low (< 3 cm above the centre)", low_stalls)]:
    print(f"   {name}: {sorted(float(round(gap_mm(r), 1)) for r in group)}")
"""))

CELLS.append(md(r"""
**What to notice.** The teacher's labels make a step: its `dz` falls steadily as the hand comes down and then sits
at exactly zero below the height where its grip label jumps from open to close. The network's curves are smooth.
In the successful episodes its motion output reaches zero below the height where its grip output switches to
"close", or a little above it; in the low stalls of this sample it reaches zero a few millimetres higher than
that, the hand settles there, and the grip output there still says "open".

Do not read too much into the signs, though: they follow from how the probed states are chosen. A stall's last
state has the hand still and the fingers open, so at that state the motion output is near zero and the grip output
says "open": "the motion stops above the grip's switch" holds there by definition. A success is probed at the step
before its fingers close, where its grip already says "close". And on a larger sample (200 layouts, measured when
this Part was reviewed) the successes and the low stalls overlap by a few millimetres. A probe that moves only the
hand's height is an illustration, and it says nothing about the stalls that end higher up, several centimetres
above the cube.

A test that does not depend on how states are chosen is causal: at a low stall, **push** the hand down once and
hand control back to the same policy. If the learner's own grip would close a little lower, a small push should
be enough for it to close, lift and finish the task; a push up should achieve nothing. `push_replay` replays a
stalled episode exactly, and 5 steps into its final still stretch commands one step of pure vertical motion (the
policy's grip output is kept); from then on the policy acts alone. The registry ran this on 200 layouts and
stored the result in `pick_bc_300.pt`; the cell below prints it, and repeats the push live on the low stalls among
the episodes above.
"""))

CELLS.append(code(r"""
def push_replay(policy_fn, run, push_cm, after_still=5, camera=None, frames_before=12, frames_after=30):
    '''Replay `run` exactly; `after_still` steps into its final still stretch move the commanded hand by push_cm
    (negative: down) for one control step, keeping the policy's grip output; then let policy_fn act alone.
    Returns (success, final hand height above the cube's centre in cm, frames from `frames_before` steps before
    the push to `frames_after` steps after it, filmed with `camera` if one is given).'''
    s = run["states"]
    moving = np.flatnonzero(np.linalg.norm(s[:, :3] - s[-1, :3], axis=1) >= 0.005)
    t_push = (moving[-1] + 1 if len(moving) else 0) + after_still
    env = PickPlace()
    obs, done, frames = env.reset(seed=run["seed"], task=run["task"]), False, []
    while not done:
        if camera is not None and t_push - frames_before <= env.steps <= t_push + frames_after:
            frames.append(env.render(camera, 380, 300))
        action = np.array(policy_fn(pick_features(obs)), dtype=float)
        if env.steps == t_push:
            action[:3] = [0.0, 0.0, push_cm / 100 / ACTION_STEP]    # one step of pure vertical motion
        obs, _, done, info = env.step(action)
    return info["success"], 100 * (obs["state"][2] - obs["state"][6]), frames


push = metrics_300.get("stall_push")
if isinstance(push, dict) and "succeeded" in push:
    low, high = push["low_rest_height_range_m"], push["high_rest_height_range_m"]
    print(f"pick_bc_300.pt, push test on {push['episodes']} layouts: {push['success']} successes; "
          f"{push['stalled_low']} low stalls (resting {100 * low[0]:.1f} to {100 * low[1]:.1f} cm above the cube's centre), "
          f"{push['stalled_high']} high ones"
          + (f" ({100 * high[0]:.1f} to {100 * high[1]:.1f} cm)" if high else "") + f", {push['other']} other failures")
    for mm, n in push["succeeded"].items():
        print(f"   pushed {abs(int(mm)) / 10:g} cm {'down' if int(mm) < 0 else 'up'} once at each low stall: "
              f"{n} of {push['stalled_low']} then succeed")
else:
    print("pick_bc_300.pt: the push test on 200 layouts is not in this file yet")

print(f"\nlive, the {len(low_stalls)} low stalls among the {len(runs_300)} episodes above (two replays each, about "
      "1 to 2 s on the build machine's CPU, under load; a laptop may differ):")
for r in low_stalls:
    rest = 100 * (r["states"][-1, 2] - r["states"][-1, 6])
    down, _, _ = push_replay(policy_300_shipped, r, -1.0)
    up, up_end, _ = push_replay(policy_300_shipped, r, +1.0)
    print(f"   rests {rest:.1f} cm above the cube's centre; pushed 1 cm down: {'succeeds' if down else 'fails'}; "
          f"pushed 1 cm up: {'succeeds' if up else 'fails'}, and the hand ends {up_end:.1f} cm above the centre")
"""))

CELLS.append(md(r"""
**What to notice.** What was measured: after one push of a centimetre down, most low stalls finish the task on
their own; after half a centimetre, fewer than half of them do; after a push of a centimetre up, none do, and the
hand comes back down to where it rested. The counts depend on the step at which the push is made: pushed one step
earlier, the same 26 stalls gave 23, 13 and 0 when this Part was reviewed. One reading of these counts: where the
learner's motion stops, its own grip would close a few millimetres lower, so the learner is not lost at a stall
but rests at a fixed point just above where its grip would take over.

The demonstrations are not silent at those heights, though: a centimetre or so above the cube's centre, the
teacher's labels in the figure above still say "descend, slowly" (their dots lie left of zero). Why the network's
motion is zero there all the same is what the rounded-off step would explain; that is the reading, and it is not
tested here. One low stall and its push, as a clip (every step, at half speed):
"""))

CELLS.append(code(r"""
if not low_stalls:
    print(f"none of these {len(runs_300)} episodes stalled low; the stored push test above is the measured one")
else:
    r = low_stalls[0]
    camera = mujoco.MjvCamera()
    camera.lookat[:] = [r["states"][-1, 4], r["states"][-1, 5], 0.07]
    camera.azimuth, camera.elevation, camera.distance = 180.0, -6.0, 0.4      # facing the arm, level with the cube
    success, _, frames = push_replay(policy_300_shipped, r, -1.0, camera=camera, frames_before=20, frames_after=26)
    print(f"layout seed {r['seed']}, task {r['task']}: the hand comes down and comes to rest; pushed 1 cm down at "
          f"frame 21, then the policy acts on its own ({'succeeds' if success else 'fails'})")
    display(show_video(frames, fps=10, width=380))
"""))

CELLS += quiz_cells("16.2",
    "A cloned policy for inserting a peg into a hole succeeds in 60% of trials. With an expert controller deciding "
    "the arm's motion and the policy deciding only when to release the peg, success is 62%; with the expert "
    "deciding the release and the policy moving the arm, it is 97%. Where should more data or a better model go?",
    ["Into the release decision: the policy lets go at the wrong moment, though it brings the peg to the hole",
     "Into the motion: the arm does not bring the peg to where releasing is right, even though it knows when "
     "to let go",
     "Into both equally: each hybrid fixes one component, so the two failures are independent and add up",
     "Into neither: the hybrids show the policy is already as good as its expert in each component taken alone"],
    "A",
    "The hybrid that hands one component to the expert measures how much is lost in that component. Here giving "
    "the expert the motion barely helps (60 to 62%), while giving it the release almost solves the task (97%): "
    "the motion is fine and the release is the failure. This is the mirror image of the pick-and-place result, "
    "where the expert's motion helped and the expert's grip did not. If both components were failing, both hybrids "
    "would help; here only one does. And if the policy were as good as the expert in each component, neither hybrid "
    "would raise success by 37 points.")

# ------------------------------------------------------------------------------------------------------ 16.6
CELLS.append(md(r"""
## 16.6 DAgger: ask the expert where the learner goes

Compounding error comes from a mismatch: the learner is trained on the expert's states and tested on its own. If
the data cannot come to the learner's states by themselves, collect them there. **DAgger** (*Dataset
Aggregation*; Ross, Gordon and Bagnell, *A Reduction of Imitation Learning and Structured Prediction to No-Regret
Online Learning*, AISTATS 2011) does exactly that:

1. Train a policy on the demonstrations (round 0 is plain cloning).
2. Run it, and at every state it visits, ask the expert what it *would* have done there. Record that label, but
   execute the learner's action (in early rounds, with probability $\beta$ the expert's), so that the run goes
   where the learner takes it.
3. Add the new (state, expert label) pairs to the dataset, retrain from scratch, and repeat.

Over rounds the data come to cover the states the learner actually reaches, and the theory says the learner's
error then grows like $\varepsilon T$ instead of $\varepsilon T^2$. The price is the step that plain cloning never
needs: an expert that can be **queried in any state**, including states it would never have entered itself. Here
that is free: `relabel(env)` runs the scripted expert on the simulator's current true state, whatever brought it
there. With a person as the expert it is the expensive part.

Before the code, write one rollout of step 2 yourself.
"""))

CELLS += exercise_cells("16.2",
    r"""
### Exercise 16.2 · One DAgger rollout: what to execute, what to record

Implement `my_dagger_episode(env, expert, policy_fn, beta, rng, seed, task)`: one episode of step 2 above. It
returns `(features, labels, success)`.

* Start the episode with `env.reset(seed=seed, task=task)`. It returns the first observation, a dict from which
  `pick_features(obs)` makes the 21 numbers a policy reads (16.2).
* Then, step after step until `env.step(action)` says the episode is `done`, decide what is **executed** and what
  is **recorded**. `expert(env)` gives the expert's action for the environment's current state (here it is
  `relabel`, which reads the simulator), and `policy_fn(features)` the learner's action from the 21 numbers. The
  expert's action is executed with probability `beta`, the learner's otherwise, decided by **one** draw
  `rng.random() < beta` per step: the whole action comes from one of the two, never a blend or a mix of components.
  `env.step(action)` returns `(obs, reward, done, info)`.
* `features` is an array `(T, 21)`: a row for every step of the episode, the 21 numbers of the state that step's
  action was chosen in. `labels` is an array `(T, 4)`: what DAgger adds to its dataset for each of those states.
  `success` is `info["success"]` after the last step.

The tests run your function on a small stand-in for `PickPlace` with the same interface (a made-up expert and
learner, episodes of a few steps), then once on the real task.
""",
    r"""
def my_dagger_episode(env, expert, policy_fn, beta, rng, seed, task):
    # YOUR CODE HERE
    raise NotImplementedError
""",
    r"""
def _tests(fn):
    from types import SimpleNamespace

    class StandIn:
        '''A stand-in for PickPlace, with its interface: the hand (state[:3]) moves 2 cm per unit of action, the
        fingers (state[3]) follow the grip, and an episode ends after `length` steps; it succeeds if the hand ends
        further along x than it started. It keeps every action it executed and every reset.'''
        def __init__(self, length):
            self.length, self.executed, self.resets = length, [], []

        def reset(self, seed=None, task=None):
            self.resets.append((seed, task))
            assert seed is not None and task is not None, (
                "start the episode with env.reset(seed=seed, task=task): the layout and the task are the caller's")
            self.state = np.random.default_rng(seed).uniform(-0.3, 0.3, 15).astype(np.float32)
            self.start, self.task, self.steps = float(self.state[0]), task, 0
            return {"state": self.state.copy(), "task": task}

        def step(self, action):
            action = np.asarray(action, dtype=np.float32)
            assert action.shape == (4,), (
                f"env.step takes one action of four numbers, not an array of shape {action.shape}")
            assert self.steps < self.length, "env.step was called after the episode had ended: stop when done is True"
            self.executed.append(action.copy())
            self.state[:3] += 0.02 * action[:3]
            self.state[3] = 0.04 * (1.0 - action[3])
            self.steps += 1
            done = self.steps == self.length
            return ({"state": self.state.copy(), "task": self.task}, 0.0, done,
                    {"success": bool(done and self.state[0] > self.start)})

    goal = np.array([0.17, -0.23, 0.11])
    def expert(env):                         # made up: head for a goal, close the fingers when low
        s = env.state
        return np.append(np.tanh(4.0 * (goal - s[:3])), np.tanh(9.0 * (0.05 - s[2]))).astype(np.float32)

    W = np.random.default_rng(5).normal(0.0, 0.4, (4, 21))
    def learner(features):                   # made up: a fixed linear map of the 21 numbers
        assert not isinstance(features, dict), (
            "policy_fn was given the observation dict: it takes pick_features(obs), the 21 numbers")
        features = np.asarray(features, dtype=float)
        assert features.shape == (21,), (
            f"policy_fn takes the 21 numbers of one state, pick_features(obs), not an array of shape {features.shape}")
        return np.tanh(W @ features).astype(np.float32)

    def replay(seed, task, executed):
        '''The observations (T + 1) a fresh stand-in passes through under the executed actions, and its last info.'''
        env = StandIn(len(executed))
        seen, info = [env.reset(seed=seed, task=task)], None
        for a in executed:
            obs, _, _, info = env.step(a)
            seen.append(obs)
        return seen, info

    # beta = 0: the learner acts at every step; what is recorded?
    env = StandIn(7)
    out = fn(env, expert, learner, 0.0, np.random.default_rng(0), 11, TASKS[4])
    assert isinstance(out, tuple) and len(out) == 3, "return three things: (features, labels, success)"
    features, labels, success = out
    assert isinstance(features, np.ndarray) and isinstance(labels, np.ndarray), (
        f"return features and labels as NumPy arrays (np.array of the list of rows), not {type(features).__name__} "
        f"and {type(labels).__name__}")
    assert env.resets[:1] == [(11, TASKS[4])], (
        "start the episode with env.reset(seed=seed, task=task): the layout and the task are the caller's")
    assert len(env.resets) == 1, (
        f"reset the environment once, at the start of the episode (you reset it {len(env.resets)} times)")
    assert len(env.executed) == 7, (f"the episode ended after {len(env.executed)} steps instead of its 7: step until "
                                    "env.step returns done = True")
    seen, last_info = replay(11, TASKS[4], env.executed)
    here = np.array([pick_features(o) for o in seen[:-1]])          # the state each step's action was chosen in
    after = np.array([pick_features(o) for o in seen[1:]])          # the state each step's action led to
    assert not (features.ndim == 2 and features.shape[1] == 15), (
        "a row of features has 15 numbers, the state alone: a policy reads pick_features(obs), the state and the task "
        "as a one-hot, 21 numbers")
    assert len(features) != 8, (
        "features has a row for the state after the last step too: no action is chosen there, so it is not recorded. "
        "One row per step, the state before that step's action")
    assert features.shape == (7, 21), f"features should have shape (steps, 21) = (7, 21), got {features.shape}"
    assert labels.shape == (7, 4), f"labels should have shape (steps, 4) = (7, 4), got {labels.shape}"
    assert not np.allclose(features, after, atol=1e-6), (
        "features[t] is the state after step t's action: record each state before you step, the state its action and "
        "its label belong to")
    assert np.allclose(features, here, atol=1e-6), (
        "features[t] should be pick_features of the observation step t's action was chosen in")
    expert_here = np.array([expert(SimpleNamespace(state=o["state"])) for o in seen[:-1]])
    expert_after = np.array([expert(SimpleNamespace(state=o["state"])) for o in seen[1:]])
    learner_here = np.tanh(here @ W.T)
    assert not np.allclose(labels, learner_here, atol=1e-5), (
        "the labels are the actions executed, here the learner's own (with beta = 0 it acts at every step): training "
        "on them teaches the learner nothing new. The label is the expert's action, expert(env), whoever acted")
    assert not np.allclose(labels, expert_after, atol=1e-5), (
        "labels[t] is the expert's action in the state after step t: you asked the expert after env.step. Ask before "
        "you step, in the state of features[t]")
    assert np.allclose(labels, expert_here, atol=1e-5), (
        "labels[t] should be the expert's action, expert(env), in the state of features[t]")
    assert not np.allclose(np.array(env.executed), expert_here, atol=1e-5), (
        "with beta = 0 the expert acted at every step: it acts with probability beta, so with beta = 0 never")
    assert np.allclose(np.array(env.executed), learner_here, atol=1e-5), (
        "with beta = 0 the learner acts at every step: execute policy_fn(features) of the current state")
    assert bool(success) == last_info["success"], (
        "success is info['success'] as env.step returned it after the last step")

    # beta = 1: the expert acts at every step
    env = StandIn(6)
    _, labels, _ = fn(env, expert, learner, 1.0, np.random.default_rng(1), 3, TASKS[1])
    assert np.allclose(np.array(env.executed), labels, atol=1e-5), (
        "with beta = 1 the expert acts at every step: it acts with probability beta")

    # beta = 0.3 over a long episode: one coin per step, from rng
    env = StandIn(300)
    features, labels, _ = fn(env, expert, learner, 0.3, np.random.default_rng(2), 5, TASKS[2])
    executed, mine = np.array(env.executed), np.tanh(np.asarray(features, dtype=float) @ W.T)
    assert not np.allclose(executed, 0.3 * labels + 0.7 * mine, atol=1e-5), (
        "the executed action is a blend, beta * expert + (1 - beta) * learner: execute one whole action, the expert's "
        "or the learner's")
    by_expert = np.all(np.isclose(executed, labels, atol=1e-5), axis=1)
    by_learner = np.all(np.isclose(executed, mine, atol=1e-5), axis=1)
    assert np.all(by_expert | by_learner), (
        "some executed actions mix components of the expert's action and the learner's: draw one coin per step, not "
        "one per component")
    def choices(seed):
        env = StandIn(10)
        fn(env, expert, learner, 0.5, np.random.default_rng(seed), 5, TASKS[2])
        return np.array(env.executed).round(5).tobytes()
    assert len({choices(s) for s in range(12)}) > 1, (
        "generators of 12 different seeds all chose the same actions: you ignored rng. Draw rng.random() < beta from "
        "the rng you are given")
    assert choices(7) == choices(7), (
        "two runs with generators of the same seed chose differently: you drew with another random source (Python's "
        "random, np.random), which ignores rng. Draw with rng.random()")
    share = by_expert.mean()
    assert not abs(share - 0.7) < 0.08, (f"the expert acted in {share:.2f} of the steps with beta = 0.3: that is "
                                         "probability 1 - beta. The expert acts with probability beta")
    assert abs(share - 0.3) < 0.08, f"the expert acted in {share:.2f} of the steps with beta = 0.3; expected about 0.3"
    draws = np.random.default_rng(2).random(600)                        # the numbers rng gives, in order
    assert not np.array_equal(by_expert, draws[:300] > 1 - 0.3), (
        "the right share, but the expert acts on the steps where rng.random() > 1 - beta (a reversed comparison, or a "
        "draw such as rng.binomial(1, beta)): the same probability at the other end of the interval, so on other "
        "steps. The coin is rng.random() < beta, one draw per step")
    assert not (np.array_equal(by_expert, draws[0::2] < 0.3) or np.array_equal(by_expert, draws[1::2] < 0.3)), (
        "the right share, but you draw two numbers from rng per step and the coin is one of them: draw exactly one "
        "number per step, rng.random() < beta")
    assert np.array_equal(by_expert, draws[:300] < 0.3), (
        "the right share, but not the coins of rng.random() < beta drawn once per step, in order: use exactly "
        "rng.random() < beta, one draw per step")

    # the real task, once
    print("one episode of pick-and-place, the 20-demonstration learner acting half the time: about a second")
    layout, real_task = int(eval_seeds(1, EVAL_SEED)[0]), TASKS[0]
    features, labels, success = fn(PickPlace(), relabel, policy_20, 0.5, np.random.default_rng(0), layout, real_task)
    first_env = PickPlace()
    first = first_env.reset(seed=layout, task=real_task)
    assert features.shape == (len(features), 21) and labels.shape == (len(features), 4), (
        f"on the real task: features {features.shape} and labels {labels.shape}, expected (T, 21) and (T, 4)")
    assert np.allclose(features[0], pick_features(first)) and np.allclose(labels[0], relabel(first_env), atol=1e-6), (
        "on the real task the first row should be the state env.reset returned, and the expert's action there")
    assert success in (True, False), f"success should be True or False, not {success!r}"
""",
    r"""
def my_dagger_episode(env, expert, policy_fn, beta, rng, seed, task):
    obs, done, features, labels = env.reset(seed=seed, task=task), False, [], []
    while not done:
        features.append(pick_features(obs))                        # the state this step's action is chosen in
        labels.append(np.asarray(expert(env), dtype=np.float32))   # the expert's answer there, whoever acts
        action = labels[-1] if rng.random() < beta else policy_fn(features[-1])    # one coin per step
        obs, _, done, info = env.step(action)
    return np.array(features), np.array(labels), info["success"]
""", "my_dagger_episode")

CELLS.append(md(r"""
The library's `dagger_episode` is the rollout you wrote, and `dagger` runs it for every rollout of a round, then
aggregates and retrains. `dagger` lowers $\beta$ from its starting value in round 1 to 0 in the last round, so the
final rounds collect labels on the learner's own states only.
"""))

CELLS.append(src("learn.bc", "dagger_episode", "dagger"))

CELLS.append(md(r"""
To see what DAgger adds, run one round's worth of rollouts by hand: the 20-demonstration learner acting alone
($\beta = 0$), the expert labelling every state it passes through. In the side view each label is an arrow: the
motion the expert asks for at that state, drawn in the same two coordinates (towards or away from the cube, up
or down).
"""))

CELLS.append(code(r"""
n_labelled = scaled(6, 2)
print(f"{n_labelled} episodes of the 20-demonstration learner, the expert labelling every state: about 3 to 4 s "
      "on the build machine's CPU, under load (a laptop may differ)")
rng = np.random.default_rng(0)
env = PickPlace()
labelled = []
for e, s in enumerate(eval_seeds(n_labelled, EVAL_SEED)):       # the first 6 layouts of the evaluation above
    features, labels, _ = dagger_episode(env, relabel, policy_20, 0.0, rng, int(s), TASKS[e % len(TASKS)])
    labelled.append((features[:, :STATE_DIM], labels))

fig, ax = plt.subplots(figsize=(7.5, 5))
for e in range(20):
    ax.plot(*(100 * tube_20[demos["episode"][demos["episode"] < 20] == e]).T, color="0.8", lw=1.0, zorder=1)
for states, labels in labelled:
    path, here = 100 * side_view(states), side_view(states)
    away = (states[:, 0:2] - states[:, 4:6]) / np.maximum(here[:, :1], 1e-6)    # unit vector from the cube to the hand
    sideways = np.sum(labels[:, 0:2] * away, axis=1)                            # the label's motion along it
    ax.plot(*path.T, color=PALETTE[7], lw=1.0, alpha=0.8, zorder=2)
    k = np.arange(0, len(states), 6)
    ax.quiver(path[k, 0], path[k, 1], sideways[k], labels[k, 2], color=PALETTE[4], angles="xy", scale=12,
              width=0.004, zorder=3)
ax.plot([], [], color="0.8", label="the 20 demonstrations")
ax.plot([], [], color=PALETTE[7], label="learner (20 demonstrations), acting alone")
ax.plot([], [], color=PALETTE[4], marker=r"$\rightarrow$", ls="none", ms=12, label="the expert's label (every 6th step)")
ax.set(xlim=(0, 25), ylim=(0, 32))
finish(ax, "What DAgger records: the expert's answer in the learner's states", "hand's sideways distance from the cube (cm)",
       "hand height (cm)", legend=False)
ax.legend(loc="upper left", fontsize=8)
plt.show()
print(f"{sum(len(l) for _, l in labelled)} new labelled states from {len(labelled)} episodes")
states, labels = np.concatenate([s for s, _ in labelled]), np.concatenate([l for _, l in labelled])
beside = (states[:, 2] < 0.07) & (side_view(states)[:, 0] > 0.02)      # below 7 cm and more than 2 cm to the side
fingers_open = states[:, 3] > 0.07
print(f"states below 7 cm and more than 2 cm beside the cube: {beside.sum()}")
print(f"   with the fingers open ({np.sum(beside & fingers_open)}): the label rises (dz > 0) in "
      f"{np.mean(labels[beside & fingers_open, 2] > 0):.0%}" if np.any(beside & fingers_open) else "   none with open fingers")
print(f"   with the fingers (partly) closed ({np.sum(beside & ~fingers_open)}): the label opens them without moving in "
      f"{np.mean((labels[beside & ~fingers_open, 3] < 0) & np.all(labels[beside & ~fingers_open, :3] == 0, axis=1)):.0%}"
      if np.any(beside & ~fingers_open) else "   none with closed fingers")
"""))

CELLS.append(md(r"""
**What to notice.** Where the learner has wandered off the tube, the labels point back to it. Low and beside the
cube, with the fingers open, they point straight up: the expert's rule there is "rise before moving sideways, so
the fingers do not sweep the table". Where the learner has closed its fingers on nothing, the expert's first answer
is "open them" with no motion at all, so those states carry no arrow. Both are exactly the pairs the
demonstrations lack.

The full algorithm is four rounds of 20 rollouts, five trainings and, after each training, an evaluation on 100
layouts: far more than a cell should run, so it was run ahead of time (with `TRAIN = True` the cell prints how long
the shipped run took). `pick_dagger.pt` holds the final policy and every round's log. The fair comparison is
cloning from the same 20 demonstrations **trained for as many Adam steps** as DAgger's final network, also stored in
the file; against cloning trained for fewer steps DAgger would look better than it is. With `TRAIN = True` the cell runs both again.
"""))

CELLS.append(code(r"""
policy_dagger, _, _, config_dagger, metrics_dagger = load_bc(hub.require("pick_dagger.pt"), device=DEVICE)
if TRAIN:
    print(f"TRAIN: running DAgger and the matched cloning again; the shipped run took "
          f"{metrics_dagger['wall_seconds'] / 60:.0f} minutes on the build machine, under load (a laptop may "
          f"differ): {metrics_dagger['train_wall_seconds'] / 60:.0f} for DAgger with its own evaluations, the rest "
          "for the matched cloning and the 200 evaluation episodes")
    c = config_dagger
    obs_dagger, act_dagger = pick_dataset(demos, episodes=c["demos"])
    epochs_dagger = scaled(c["epochs"], 2)
    policy_dagger, log_dagger = dagger(PickPlace, relabel, obs_dagger, act_dagger, scaled(c["rounds"], 1),
                                       scaled(c["episodes_per_round"], 2), epochs_dagger, beta=c["beta"],
                                       seed=c["seed"], eval_episodes=scaled(100, 2), batch_size=c["batch_size"],
                                       lr=c["lr"], hidden=tuple(c["hidden"]), device=DEVICE, loss=c["loss"])
    batches = -(-len(obs_dagger) // c["batch_size"])
    matched_epochs = max(1, round(epochs_dagger * -(-log_dagger["dataset_size"][-1] // c["batch_size"]) / batches))
    matched_fn, *_ = bc_train(obs_dagger, act_dagger, matched_epochs, c["batch_size"], c["lr"], tuple(c["hidden"]),
                              DEVICE, c["seed"], c["loss"])

    def pick_rates(fn):
        '''Stage rates, parked and stalled shares, and where the stalls end, on the common layouts.'''
        episodes = evaluate_pick(fn, scaled(100, 2), seed=EVAL_SEED)["episodes"]
        ends = [e for e in episodes if stalled(e)]
        out = {k: float(np.mean([e[k] for e in episodes])) for k in ("above", "parked", "success")}
        out["stalled"] = len(ends) / len(episodes)
        out["stall_distance"] = float(np.median([e["final_distance"] for e in ends])) if ends else float("nan")
        out["stall_height"] = (float(np.median([e["states"][-1, 2] - e["states"][-1, 6] for e in ends]))
                               if ends else float("nan"))
        return out

    metrics_dagger = {**metrics_dagger, **pick_rates(policy_dagger), "log": log_dagger,
                      "matched": {**pick_rates(matched_fn), "adam_steps": matched_epochs * batches}}
    metrics_dagger.pop("parked_to_stalled", None)          # a count of the shipped run, not of this one
log = metrics_dagger["log"]
per_round = scaled(config_dagger["episodes_per_round"], 2) if TRAIN else config_dagger["episodes_per_round"]
print(f"DAgger: {config_dagger['demos']} demonstrations, {len(log['dataset_size']) - 1} rounds of "
      f"{per_round} rollouts, beta from {config_dagger['beta']} down to 0")
print(f"{'round':>6s}{'labels':>9s}{'beta':>7s}{'parked':>9s}{'above':>8s}{'success':>9s}{'final distance':>17s}")
for r in range(len(log["dataset_size"])):
    print(f"{r:6d}{log['dataset_size'][r]:9,d}{log['beta'][r]:7.2f}{log['parked'][r]:9.2f}{log['above'][r]:8.2f}"
          f"{log['success'][r]:9.2f}{100 * log['median_final_distance'][r]:14.1f} cm")
print("(each round evaluated by dagger on layouts of its own training seed)")

matched = metrics_dagger["matched"]
print(f"\non the common layouts{'':14s}" + "".join(f"{s:>9s}" for s in ("above", "parked", "stalled", "success")))
for name, m in [(f"cloning, {matched['adam_steps']:,} Adam steps", matched), ("DAgger, final policy", metrics_dagger)]:
    print(f"{name:35s}" + "".join(f"{m[s]:9.2f}" for s in ("above", "parked", "stalled", "success")))
print(f"DAgger's stalls end (median) {100 * metrics_dagger['stall_distance']:.1f} cm sideways and "
      f"{100 * metrics_dagger['stall_height']:.1f} cm above the cube's centre")
moved = metrics_dagger.get("parked_to_stalled")
if isinstance(moved, dict) and "dagger_stall_share" in moved:
    shares = moved["dagger_stall_share"]                # DAgger's stall share on each group of layouts, as stored
    print(f"layout by layout: of the {moved['cloning_parked']} layouts on which matched cloning parks, DAgger stalls "
          f"on {moved['count']} ({shares['where_cloning_parked']:.2f}); of the other {moved['cloning_did_not_park']}, "
          f"on {moved['dagger_stalled_where_cloning_did_not_park']} ({shares['where_cloning_did_not_park']:.2f}); on "
          f"all {moved['layouts']}, on {moved['dagger_stalled']} ({shares['all_layouts']:.2f})")
else:
    print("(a layout-by-layout count of where cloning parks and DAgger stalls is not in this file)")
runs = metrics_dagger["seed_runs"]
print(f"\nover training seeds {runs['seeds']} (the shipped file is seed {runs['shipped']}, the median): DAgger passes "
      f"over the cube more often than matched cloning by {' / '.join(f'{v:.2f}' for v in runs['above_gain'])} "
      f"(range {metrics_dagger['above_gain_range']}), and parks less often by "
      f"{' / '.join(f'{v:.2f}' for v in runs['parked_drop'])} (range {metrics_dagger['parked_drop_range']})")
if "source" in runs:
    print("(" + runs["source"] + ")")
"""))

CELLS.append(code(r"""
round0_steps = config_dagger["epochs"] * -(-log["dataset_size"][0] // config_dagger["batch_size"])
fig, ax = plt.subplots(figsize=(8, 3.6))
rounds = np.arange(len(log["parked"]))
ax.plot(rounds, log["parked"], "o-", color=PALETTE[7], label="parked")
ax.plot(rounds, log["above"], "s-", color=PALETTE[0], label="hand passed over the cube")
ax.plot(rounds, log["success"], "^-", color=PALETTE[2], label="success")
ax.set_xticks(rounds); ax.set_ylim(-0.03, 1.03)
finish(ax, "DAgger from 20 demonstrations, round by round",
       f"round (0 = plain cloning, only {round0_steps:,} Adam steps)", "share of episodes")
plt.show()

labels_after = log["dataset_size"][-1]
for n, rows, row in zip(curve["sizes"], curve["rows"], curve["success"]):
    if n in (100, 300):
        print(f"plain cloning from {n} fresh demonstrations ({rows:,} labels): success {' / '.join(f'{v:.2f}' for v in row)}")
print(f"DAgger ended with {labels_after:,} labels: success {metrics_dagger['success']:.2f} on the common layouts")
"""))

CELLS.append(md(r"""
Did the labels bring the learner back to the demonstrations? Measure it as in 16.4: run DAgger's final policy on
the same layouts as the 20-demonstration learner and the expert there, and plot each run's distance to the
nearest demonstrated state. `dagger_episode` with $\beta = 0$ runs the policy alone and also records the expert's
label at every state, which shows what the expert would say where DAgger's learner ends up.
"""))

CELLS.append(code(r"""
print(f"{len(runs_20)} episodes of DAgger's final policy, the expert labelling every state: about 5 to 8 s on the "
      "build machine's CPU, under load (a laptop may differ)")
env_dagger, rng_dagger = PickPlace(), np.random.default_rng(0)
runs_dagger = []
for e, s in enumerate(eval_seeds(len(runs_20), EVAL_SEED)):           # the layouts and tasks of runs_20
    features, labels, won = dagger_episode(env_dagger, relabel, policy_dagger, 0.0, rng_dagger, int(s),
                                           TASKS[e % len(TASKS)])
    runs_dagger.append({"states": features[:, :STATE_DIM], "features": features, "labels": labels, "success": won})

fig, ax = plt.subplots(figsize=(11, 4.2))
plot_tube_distance(ax, [(runs_expert, MUTED, "expert on the same layouts"),
                        (runs_20, PALETTE[7], "cloning (20 demonstrations)"),
                        (runs_dagger, PALETTE[2], "DAgger (from the same 20)")], legend_outside=True)
plt.tight_layout(); plt.show()

ends_still = [r for r in runs_dagger if not r["success"] and r["states"][-1, 2] > 0.015 and      # not down at the table
              np.linalg.norm(r["states"][-20:, :3] - r["states"][-1, :3], axis=1).max() < 0.005]
print(f"\nDAgger's learner ends still above the table, without success, in {len(ends_still)} of {len(runs_dagger)} "
      "episodes. At the last state of each:")
for r in ends_still:
    s, own, label = r["states"][-1], policy_dagger(r["features"][-1:])[0], r["labels"][-1]
    print(f"   hand {100 * side_view(s)[0, 0]:.1f} cm sideways, {100 * (s[2] - s[6]):.1f} cm above the cube's centre: "
          f"its own motion output has size {np.linalg.norm(own[:3]):.2f}; the expert's label {label.round(2) + 0.0}, "
          f"motion of size {np.linalg.norm(label[:3]):.2f}")
"""))

CELLS.append(md(r"""
**What to notice**

* DAgger does what it promises about the states, partly. In the log, the hand comes to pass over the cube in most
  episodes, and it parks less often than in round 0; parking need not keep falling round after round (read the
  printed column: it can drop after the first round and then stay roughly level). Round 0, though, is cloning
  trained for far fewer steps (the axis label of the chart), so the log flatters DAgger. Against cloning trained
  for as many steps, on the same layouts, the gain is real but smaller, and it varies with the training seed: the
  last printed line of the first cell gives it for all three seeds, with its range. Do not take the largest value
  as typical.
* The distance curve shows the funnelling directly: on the layouts of 16.4, cloning from 20 demonstrations leaves
  the demonstrations and stays away, while in most episodes DAgger's learner, trained from the same 20 plus its
  labels, stays within a few millimetres of them to the end (the printed medians). The wide shading above its
  curve comes from the episodes in which it still parks, far from the cube.
* It does not do what we want about the task. Success stays near zero for both (the common-layouts table), and
  DAgger's learner stalls in about two episodes in three, off to the side of the cube and above it (the medians
  printed with the table). It is tempting to say that DAgger turned cloning's parking into stalls; the
  layout-by-layout count does not show that: DAgger stalls on about the same share of the layouts where cloning
  parks as of the layouts where it does not (the printed shares). The two are not linked in these data.
* The labels were worth less than demonstrations. Cloning from 100 fresh demonstrations, which hold fewer labels
  than DAgger collected, already succeeds in about four episodes in ten; from 300, with somewhat more labels than
  DAgger's, in most (the printed counts). The labels come from different sources, which is the point: a DAgger
  label is the teacher's answer in one state the learner stumbled into, while a fresh demonstration is a whole
  successful episode.
* One thing here is not explained, and it is better to say so than to guess. Where DAgger's learner ends still,
  the expert's label asks for a clear motion and the policy outputs almost none (the last printed lines). Labels
  of this kind are what DAgger collects wherever its learners go, and its last round ran with $\beta = 0$; whether
  its data hold enough of them near these particular states was not measured, and why the network outputs about
  zero there is not explained here.

So the two learners of this Part come to rest in different places. Cloning from 300 demonstrations stalls over the
cube, its open fingers around it, about a centimetre above where the teacher closes them (16.5); after one push of
a centimetre down, most such stalls finish. DAgger's learner from 20 stalls a couple of centimetres beside the cube and several centimetres
above it, at states where the expert's answer is still "move".
"""))

CELLS += quiz_cells("16.3",
    "You have 50 demonstrations of a dishwasher-loading task, recorded by a person through a teleoperation rig and "
    "replayed into a dataset. You want to run DAgger. What do you need that you did not need to clone them?",
    ["Someone who can say what the expert would do in the states the learner itself reaches",
     "A reward function, to tell which of the learner's rollouts were good enough to add to the dataset",
     "A simulator that can be reset to the exact states of the 50 demonstrations, to replay and relabel them",
     "More demonstrations up front, since DAgger retrains from scratch every round and needs a strong start"], "A",
    "DAgger's new data are expert labels on the learner's own states, so the expert must be available while (or "
    "after) the learner runs, and must answer in states it would never have entered itself. With a scripted expert "
    "that reads the simulator this is free (relabel); with a person it is the expensive part, and people find it "
    "hard to label a state they are not in control of (HG-DAgger, below, lets them take over instead). DAgger needs "
    "no reward: it is still imitation. Relabelling the expert's own states adds nothing new, since the expert's "
    "labels there are already in the data. And it starts from whatever cloning gives; round 0 can be weak.")

# ------------------------------------------------------------------------------------------------------ 16.7
CELLS.append(md(r"""
## 16.7 What the action means

The demonstrations could have been recorded with the action written differently, and the choice changes how hard
the regression is. This task's action is a **delta** in **hand space**: "move the hand by this much", in metres
(scaled by 2 cm), with inverse kinematics and the PD servos below. Two alternatives are common:

* an **absolute target**: "put the hand at $(x, y, z)$", the commanded position itself;
* **joint space**: joint angles or joint displacements, which skips the inverse kinematics but makes the
  network learn the arm's geometry (the policy here does not even see the joint angles).

The absolute target carries the same information as the delta (target = hand + 2 cm × delta), so in principle a
network can learn either. In practice their scales differ: across the dataset the target varies by tens of
centimetres, as much as the hand itself, while the part that matters, where to go *from here*, is at most 2 cm. A
network that outputs the target has to get a large number right to within a fraction of a small difference; one
that outputs the delta predicts the small difference itself. The next cell trains both on the same 40
demonstrations (three seeds) and scores each on 60 held-out episodes by the motion it implies, in action units.
"""))

CELLS.append(code(r"""
print("six trainings on 40 demonstrations: about 3 to 5 s on the build machine's CPU, under load (a laptop may differ)")
train, held = demos["episode"] < 40, demos["episode"] >= 240           # 40 demonstrations; 60 held out, whole
target = obs_all[:, :3] + 0.02 * act_all[:, :3]                         # where the delta sends the commanded hand
for seed in range(3):
    delta_fn, *_ = bc_train(obs_all[train], act_all[train], scaled(30, 2), device=DEVICE, seed=seed)
    target_fn, *_ = bc_train(obs_all[train], np.column_stack([target[train], act_all[train, 3]]), scaled(30, 2),
                             device=DEVICE, seed=seed)
    implied = (target_fn(obs_all[held])[:, :3] - obs_all[held, :3]) / 0.02       # the motion the target implies
    print(f"seed {seed}: held-out error of the motion, delta {np.mean((delta_fn(obs_all[held])[:, :3] - act_all[held, :3]) ** 2):.3f}"
          f",  absolute target {np.mean((implied - act_all[held, :3]) ** 2):.3f}")
"""))

CELLS.append(md(r"""
**What to notice.** On every seed the delta's error is several times smaller. Nothing about the network changed,
only what its output means. (This compares fitting errors, not success when run; the deltas are what every policy
of this notebook uses.) Why the target does worse is the reading given above, the large spread of the target
against the small step that matters; the comparison measures the difference, it does not test that cause.
"""))

CELLS += quiz_cells("16.4",
    "A warehouse robot is cloned from demonstrations in a 40 m hall. Recorded as absolute targets (the map "
    "coordinates of where to be next step), its held-out motion error is many times larger than recorded as "
    "displacements of at most 10 cm per step: same network, same normalisation, same data. Why is the displacement "
    "easier to learn here?",
    ["The step is a small difference between two large numbers; the displacement is that difference itself",
     "Displacements are clipped to a fixed range, so the network can never command a dangerous jump across the hall",
     "Absolute targets make the network learn the robot's kinematics, which a displacement leaves to a controller",
     "Map coordinates are not normalised, so their large values dominate the loss and swamp the smaller columns"],
    "A",
    "The target is where the robot is plus the step: tens of metres plus at most 10 cm. A network that outputs the "
    "target must get the large number right to within a fraction of the small one, and an error that is small "
    "against the hall's size is large against a step; the displacement is the step itself, on its own scale. "
    "Clipping is a safety measure: it bounds what is executed, it does not make the fit better. The kinematics "
    "argument is about joint space against hand space; here both versions command the same space. And the question "
    "says the normalisation is the same: every column is standardised, so no column dominates by its raw size.")


# ------------------------------------------------------------------------------------------------------ real robot
CELLS.append(md(r"""
## On a real robot

> **The expert is a person.** Real demonstrations come from teleoperation (a joystick, a VR controller, or a
> second "leader" arm that the robot copies) or from kinesthetic teaching (moving the robot by hand). Each episode
> costs minutes of someone's time, so datasets for one task run to tens or hundreds of episodes, like the curve in
> 16.3. And unlike `relabel`, a person cannot be queried in an arbitrary state for free: to label a state they have
> to be put into it, and labelling a motion you are not in control of is hard. Practical variants of DAgger let the
> person take over when the robot goes wrong and record the correction: HG-DAgger (Kelly, Sidrane,
> Driggs-Campbell and Kochenderfer, *HG-DAgger: Interactive Imitation Learning with Human Experts*, arXiv 2018) is
> one.
>
> **Noise during demonstrations.** Another way to put recovery into the data without querying the expert later is
> to disturb the expert while it demonstrates, so the demonstrations themselves contain corrections back to the
> path: DART (Laskey, Lee, Fox, Dragan and Goldberg, *DART: Noise Injection for Robust Imitation Learning*, CoRL
> 2017). The demonstrations of this Part were recorded with noise 0.3 (per-episode heights, offsets and speed, and
> Gaussian noise on free moves) and store the executed, noisy actions as labels; whether that noise helps cloning
> here, against clean demonstrations of the same size, was not measured, so this Part makes no claim about it.
>
> **What the policy sees.** The true state these policies are handed (16.1), positions to a fraction of a
> millimetre, comes on a real robot from perception (Part 13), with errors of millimetres to centimetres; or the
> policy skips it and reads camera images directly, as the policies of Part 19 do.
>
> **Underneath.** The stack of 16.1, a learned policy at a few tens of hertz over a fast classical controller, is
> how most learned manipulation policies are deployed.
"""))

# ------------------------------------------------------------------------------------------------------ takeaways
CELLS.append(md(r"""
## Takeaways

* **Behaviour cloning is supervised regression** from observations to the expert's actions. Split the data by
  episode, normalise inputs and outputs, and score the policy by running it.
* With enough demonstrations it works (the curve of 16.3). With few, the learner's small errors take it **out of
  the demonstrations**, where nothing tells it how to recover: compounding error.
* **DAgger** fixes the data, not the model: it asks the expert what to do in the states the learner reaches. Here
  its labels brought the hand back towards the demonstrations and over the cube, but did not make it grasp, and
  were worth less than fresh demonstrations.
* The failure that remains at 300 demonstrations is a **stall**: the hand comes to rest with its open fingers
  around the cube, about a centimetre above where the teacher closes them, and after one push of a centimetre down
  most such stalls finish on their own. The hybrid test (expert motion, learner grip) puts the blame on the motion.
  Two readings, not measurements: that the learner's own grip would close a few millimetres lower, and that the
  regression rounds off the expert's "descend, then stop and close".
* In the loop of Part 1, this policy fills **plan** and **control**: it decides where the hand goes next and
  commands it, handed the true state (16.1).

**Next: Part 17, action chunking and ACT.** Every policy here decides one small step at a time, from the current
state alone, and the trouble left in the best of them, cloned from 300 demonstrations, is the stall over the cube,
open fingers around it. What if the policy predicted a whole stretch of motion at once, a chunk of the next 16
actions, and executed it before deciding again? Part 17 measures whether that gets the hand past the stall, and what new problem chunks bring when the
demonstrations disagree.
"""))
