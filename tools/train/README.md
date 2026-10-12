# Training registry of notebook 4

`tools/train/nb4.py` is the only writer of `checkpoints/` for notebook 4 ("Learning to act"). Every file the notebook
loads is an *entry* of its registry: the entry names its output file, its metric, its thresholds and the function that
trains it, and that function calls the same `r101.learn` code the notebook shows.

```bash
python tools/train/nb4.py                     # list the entries
python tools/train/nb4.py cartpole_dr         # rebuild one file into checkpoints/ (refused if it misses a threshold)
python tools/train/nb4.py all                 # rebuild every file, in the registry's order
python tools/train/nb4.py cartpole_dr --out /tmp/try --seed 3      # another seed, somewhere else
python tools/train/nb4.py cartpole_swingup --fast --out /tmp/smoke # a few seconds; no thresholds
```

Options: `--seed` (default: the seed of the shipped file), `--device` (default `cpu`: these small networks train
faster on a CPU than on a GPU, see Task 2's measurements), `--threads` (default 2: on this machine 2 threads were the
fastest of 1, 2 and 4 for a batched cart-pole run, 5.3 s against 8.2 s and 5.7 s for 300,000 PPO steps), `--out`
(default `checkpoints/`). `--fast` shrinks every loop through `r101.core.scaled`, skips the thresholds (it prints
"(not checked)") and never writes anywhere under `checkpoints/`; it writes only with `--out` elsewhere. A run is
deterministic for a seed, a device type, a thread count and a machine and library build: rebuilt here, every shipped
cart-pole file of stage A came back with the same weights. On another machine expect other numbers within the seed
spreads below; the slow tests therefore check the thresholds and a loose band, not equality.

Every `.pt` file holds `{"state_dict", "config", "metrics"}` (tensors and plain containers; it loads with
`torch.load(..., weights_only=True)`); every `.npz` holds plain arrays plus `config` and `metrics` as JSON strings
(it loads with `allow_pickle=False`). Load them through `r101.learn.hub`: `hub.require(name)` and the loaders turn a
missing file, a git-lfs placeholder or a damaged file into one error naming the rebuild command, and
`hub.check_config(config, expected, name)` reports a stale file's differing keys. `hub.load_student(name, teacher)`
also refuses a student whose stored `teacher_fingerprint` is not that of the teacher at hand (`teacher` is the
teacher's file name, or the `(model, obs_norm)` of a teacher trained in the notebook): a student's estimates mean
something only to the exact teacher it was trained with.

## The entries

Measured on an AMD Ryzen Threadripper 3970X shared with other work, PyTorch 2.14.1, CPU, 2 threads. "Train" is the
training call alone; "total" adds the evaluation. The machine's load decides the times: stage A's builds ran at a
load average of 14-25, the follow-up round's at 55-60 (32 cores), and the same work took about twice as long; the
four files of step two were rebuilt once more at 35-45, only to store more metrics (same weights). The times are
those of the shipped files where they were rebuilt, with earlier ones beside them; read them as where a run falls
against the budget, not as what a laptop takes. No GPU time is given: the machine's only GPU drives its owner's
display and must not be used.

| Entry | Output | Metric | Brief's threshold | Registry threshold | Measured (shipped seed) | Seed | Wall time on the CPU, 2 threads: train / total | CPU seconds, total |
|---|---|---|---|---|---|---|---|---|
| `cartpole_swingup` | `cartpole_swingup.pt` | upright share, 100 episodes | ≥ 0.9 | upright ≥ 0.9 | 1.00 (return 219.2) | 2 | 42 s / 43 s (stage A) | 83 |
| `cartpole_nominal` | `cartpole_nominal.pt` | as above; also the real robot, the test range, the sweeps, the cost of a swing-up | ≥ 0.9; < 0.5 somewhere in the range | upright ≥ 0.9, sweep_min < 0.5 | 1.00; sweep_min 0.00; real 0.00; range 0.45; time to upright 47.1 steps, effort 0.152 | 2 | 45 s / 56 s (stage A); 83 s / 111 s (load 55-60) | 138 |
| `cartpole_dr` | `cartpole_dr.pt` | as above; range: 200 episodes, all four parameters drawn; also wide, real 2 and the named robots, as `cartpole_dr_wide` | ≥ 0.9; ≥ 0.7 across the range | upright ≥ 0.9, range ≥ 0.7 | 1.00; range 0.975; real 1.00; time to upright 64.7 steps, effort 0.075; wide 0.8225 | 2 | 114 s / 122 s (stage A, load 14-25); 219 s / 247 s (load 55-60); 122 s / 140 s (load 35-45, with the wide evaluation) | 234 |
| `cartpole_dr_wide` | `cartpole_dr_wide.pt` | as above; wide: 400 episodes, the four parameters drawn from the wide family; the wide real robot; the named robots | — (new) | upright ≥ 0.9, wide ≥ 0.25: only outright failure, since seeds vary from 0.35 to 0.78; more than 10 points under the shipped 0.775, it prints how to keep the shipped file | 1.00; wide 0.775; real 2 1.00; range 0.915 | 1 | 488 s / 536 s (load 55-60); 265 s / 289 s (load 35-45); 8,000,000 steps | 463 |
| `cartpole_teacher` | `cartpole_teacher.pt` | as `cartpole_dr_wide`, the true physics as an extra input | ≥ 0.9; ≥ 0.7 across the range | upright ≥ 0.9, range ≥ 0.7, wide ≥ 0.7 | 1.00; wide 0.9125; real 2 1.00; range 1.00 | 0 | 240 s / 279 s (load 55-60); 141 s / 168 s (load 35-45) | 270 |
| `cartpole_student` | `cartpole_student.pt` | as `cartpole_dr_wide`, the teacher acting on the mean of the student's guesses | ≥ 0.9; ≥ 0.7 across the range | upright ≥ 0.9, range ≥ 0.7, wide ≥ 0.7 | 1.00; wide 0.8925; real 2 0.92; range 0.99 | 0 | 359 s / 422 s (load 55-60); 205 s / 244 s (load 35-45); on the shipped teacher | 374 |
| `pick_demos` | `pick_demos.npz` (300 episodes, noise 0.3) | share of attempted episodes that succeeded | ≥ 0.9 | success ≥ 0.9 | 1.00 (300 of 300) | 0 | 69 s | 70 |
| `reach_demos` | `reach_demos.npz` (200 episodes, two sides) | success, by construction: the collector raises if an expert episode fails, so the entry records 1.0 rather than re-measuring it | 1.0 | success ≥ 1.0 | 1.00 (100 left, 100 right) | 0 | 0.7 s | 0.7 |

Thresholds: the brief's held for every entry it named and are kept. The wide family's thresholds were set from the
measurements below so that every measured seed passes, since a rebuild on another machine is in effect another seed:
the teacher's at wide ≥ 0.7 (10 points under its weakest seed, 0.805), the student's at wide ≥ 0.7 (its seeds give
0.7375-0.8925). `cartpole_dr_wide`'s thresholds only exclude outright failure (upright ≥ 0.9 on the nominal robot, wide
≥ 0.25): wide randomised training varies strongly from seed to seed (0.35 to 0.78 measured on three seeds), so a
rebuild may well land far from the shipped file. When its wide value is more than 10 points below the shipped file's
(0.775), the entry prints two lines that say so, that Part 15 quotes the shipped file, and how to keep the shipped
file (`git checkout checkpoints/cartpole_dr_wide.pt`) or try another seed (`--seed`). The brief's "≥ 0.7 across the
range" is kept for the teacher and the student.

**Upright share** (the metric of every cart-pole entry): one deterministic episode of 250 steps (5 s) in each of 100
environments; an episode counts if the pole is within 0.2 rad of upright for each of the last 50 steps and the cart
never left the rail. "Real robot": `l = 0.8, mp = 0.25, gain = 0.7, delay = 2`. "Range": 200 episodes with `l`,
`mp`, `gain` and `delay` drawn together, uniformly, from Part 15's test range (`l` 0.3-0.9, `mp` 0.05-0.3, `gain`
0.6-1.2, `delay` 0-2). "Sweeps": 100 episodes at each value of one parameter with the others nominal; `sweep_min` and
`sweep_mean` are taken over all 23 points. "Time to upright" (`upright_time`): steps of 0.02 s before the final hold
begins (the pole within 0.2 rad from then to the end), over the successful episodes of 200 on the nominal robot;
"effort": the mean squared command (clipped to [-1, 1]) over all 250 steps of all 200 episodes, successful or not.
"Wide": 400 episodes with the four parameters drawn together from the wide family (`l` 0.3-1.2, `mp` 0.05-0.3, `gain`
0.3-1.5, `delay` 0-2); "real 2": the wide family's real robot, `l = 1.0, mp = 0.25, gain = 0.6, delay = 2`; `robots`:
100 episodes at each of the named robots (`ROBOTS` in `nb4.py`, below); `wide_sweep`: 100 episodes at each value of
`gain` or `l` with the others nominal. All of these are stored in each file's `metrics` (the wide family's also in
`cartpole_dr.pt`, which step two compares); every evaluation draws its starts and physics from its own seed (12345).

**The named robots** (`ROBOTS` in `nb4.py`; every other parameter nominal). Step two's four policies, stored:

| Robot | `cartpole_dr` | `cartpole_dr_wide` | `cartpole_teacher` | `cartpole_student` |
|---|---|---|---|---|
| wide (400 joint draws) | 0.8225 | 0.775 | 0.9125 | 0.8925 |
| `l 0.8, mp 0.25, gain 0.7, delay 2` (step one's real robot) | 1.00 | 1.00 | 1.00 | 1.00 |
| `gain 0.3` (the weak motor) | 0.87 | 0.05 | 0.67 | 0.96 |
| `l 1.2, gain 1.5, delay 0` | 0.00 | 0.00 | 1.00 | 0.78 |
| `l 0.3, gain 0.4, delay 2` | 0.00 | 0.85 | 0.97 | 0.90 |
| `l 0.8, mp 0.25, gain 1.2, delay 2` | 1.00 | 1.00 | 0.02 | 0.47 |
| `mp 0.25, gain 0.3, delay 2` | 0.65 | 0.00 | 0.84 | 0.27 |

How they were chosen: the shipped files of the four policies were run at 212 single robots of the wide family (`l`
0.3, 0.5, 0.8, 1.0, 1.2 × `gain` 0.3, 0.4, 0.6, 0.8, 1.0, 1.2, 1.5 × `delay` 0, 1, 2 × `mp` 0.1, 0.25, and the two real
robots), 100 episodes each, on two seeds that are neither a training nor the test seed (`VALID_SEED` 31415 and 777).
Counting a policy as holding a robot when it succeeds in at least half the episodes on both seeds, all four hold 96
of them and none holds 27. The first four robots were required: step one's real robot, the weak motor and two
corners. They also show the three commonest ways the four differ (on both seeds): only `cartpole_dr_wide`
fails (26 robots, like `gain 0.3`), both fixed policies fail while the teacher and the student hold (21, like `l 1.2,
gain 1.5`), only `cartpole_dr` fails (21, like `l 0.3, gain 0.4, delay 2`). Two robots were added for what those do
not show, each the one with the largest gap on both seeds: a fixed policy holds and the teacher fails (`l 0.8, mp
0.25, gain 1.2, delay 2`: step one's real robot with a strong motor), and the student falls furthest short of its
teacher (`mp 0.25, gain 0.3, delay 2`). The values above are the test seed's (12345), stored in the files. On wide
draws step one's `cartpole_dr`, randomised only over the test range, scores above the policy randomised over the wide
family; at the named robots no fixed policy holds them all, and neither does the teacher.

**The shipped seed** is the one with the best value of the entry's metric (upright share for `cartpole_swingup`, the
range for `cartpole_dr`, wide for the wide entries); ties went to the higher nominal return. `cartpole_nominal` is
trained with the setting and the seed of `cartpole_swingup`, so **its weights are identical** to
`cartpole_swingup.pt` (a test checks this): it is a second name for the same policy, so that Part 15 says what it
loads, and its file carries Part 15's metrics.

**What the follow-up round removed**: the stage-A teacher and student trained on the test range. On that range
randomisation alone already holds the real robot (`cartpole_dr`), so they served no lesson; `cartpole_teacher` and
`cartpole_student` now name the teacher and student of the wide family.

## Settings

- `cartpole_swingup`, `cartpole_nominal`: `ppo_train(BatchedCartPole(256, task="swingup"), 1_500_000, lr=1e-3)`,
  the swing-up setting of Task 2.
- `cartpole_dr`: the same with 4,000,000 steps, the environment wrapped in `r101.learn.adapt.Redrawn(env,
  TEST_RANGE)`, which draws new physics for every episode.
- `cartpole_dr_wide`: as `cartpole_dr` on `WIDE_RANGE`, with 8,000,000 steps: twice the teacher's budget. Doubling
  the budget did not make it reliable: on wide draws, seeds 0, 1 and 2 give 0.555, 0.670 and 0.0675 at 4,000,000
  steps and 0.480, 0.775 and 0.350 at 8,000,000 (see below).
- `cartpole_teacher`: as `cartpole_dr` on `WIDE_RANGE` (4,000,000 steps), plus `extra_obs=lambda e: e.privileged()`.
  `privileged()` scales each quantity relative to the cart-pole's default ranges (`DEFAULT_RANGES`, which for `l`,
  `mp`, `gain` and `delay` are the test range): -1 and 1 at their ends, and outside [-1, 1] beyond them, so on the
  wide family `l` reaches 2 and `gain` -2 to 2. Nothing clips it or assumes [-1, 1].
- `cartpole_student`: `r101.learn.adapt.train_student(BatchedCartPole(256), teacher, obs_norm, WIDE_RANGE,
  iterations=40, horizon=16, validate=...)` on the shipped teacher. Each iteration runs one episode in 256
  environments, each with new physics; in the first the teacher acts on the true physics, from the second on it acts on
  the student's estimate (DAgger, the true physics being the expert's label); a random 16,384 of each iteration's
  (history, physics) pairs join the data of all earlier iterations, and 250 minibatch steps of regression fit all of
  it. Every 5 iterations the student is scored on 256 episodes of held-out physics (`VALID_SEED`, drawn from the wide
  family; never the test), and the best iterate is kept (the shipped one: iteration 35). The student acts on the mean
  of its guesses since its history filled up (the first 16 steps, on its latest guess). The file holds the estimator
  only; its config names the teacher's fingerprint, which `hub.load_student` checks. Rebuild the teacher, then the
  student.
- `pick_demos`: `collect_pick_demos(300, seed=0, noise=0.3, tasks=TASKS)`; its config stores the task list and both
  colour lists, since `task` holds indices into them. `reach_demos`: `collect_reach_demos(200, seed=0, sides=(-1, 1),
  wobble=0.02)`. Every array the collectors return is stored under its own name.

## All seeds

Step one (the test range; files from stage A's seed runs, re-evaluated for the cost columns on 200 nominal episodes):

| Entry | Seed | Upright | Return | Real robot | Range | Sweep min | Time to upright (steps) | Effort |
|---|---|---|---|---|---|---|---|---|
| swing-up = nominal | 0 | 0.98 | 223.0 | 0.00 | 0.39 | 0.00 | 59.7 | 0.173 |
| swing-up = nominal | 1 | 1.00 | 217.5 | 0.00 | 0.36 | 0.00 | 49.6 | 0.158 |
| swing-up = nominal | **2** | 1.00 | 219.2 | 0.00 | 0.45 | 0.00 | 47.1 | 0.152 |
| `cartpole_dr` | 0 | 1.00 | 220.5 | 1.00 | 0.965 | 0.99 | 61.4 | 0.117 |
| `cartpole_dr` | 1 | 1.00 | 220.6 | 0.00 | 0.795 | 0.79 | 90.0 | 0.143 |
| `cartpole_dr` | **2** | 1.00 | 211.4 | 1.00 | 0.975 | 1.00 | 64.7 | 0.075 |
| `cartpole_dr` | 3 | 1.00 | 203.1 | 1.00 | 0.960 | 0.96 | 94.5 | 0.129 |
| `cartpole_dr` | 4 | 1.00 | 224.2 | 0.97 | 0.940 | 0.99 | 49.3 | 0.108 |

Randomised policies swing up more gently on the nominal robot on every seed (effort 0.075-0.143 against
0.152-0.173) and later on average (72.0 against 52.1 steps), but not on every seed: seed 4 (49.3 steps) is as fast as
the nominal policies.

Step two (the wide family; each student on the teacher of its own seed; every seed of `cartpole_dr_wide`,
`cartpole_teacher` and `cartpole_student` passes its entry's thresholds):

| Policy | Seed | Wide (400) | Wide return | Real 2 | Real robot | Range | Time to upright | Train wall / CPU (s) |
|---|---|---|---|---|---|---|---|---|
| `cartpole_dr` (step one: the test range, 4M) | **2** | 0.8225 | 188.4 | 0.61 | 1.00 | 0.975 | 64.7 | 122 / 201 |
| randomised, 4M steps | 0 | 0.555 | 165.0 | 0.00 | 1.00 | 0.725 | 80.1 | 233 / 288 |
| randomised, 4M steps | 1 | 0.670 | 171.7 | 0.00 | 1.00 | 0.795 | 91.9 | 300 / 342 |
| randomised, 4M steps | 2 | 0.0675 | 145.2 | 0.00 | 0.00 | 0.085 | 147.2 | 250 / 310 |
| `cartpole_dr_wide` (8M) | 0 | 0.480 | 163.5 | 0.00 | 0.00 | 0.600 | 88.0 | 366 / 520 |
| `cartpole_dr_wide` (8M) | **1** | 0.775 | 178.6 | 1.00 | 1.00 | 0.915 | 83.3 | 540 / 649 |
| `cartpole_dr_wide` (8M) | 2 | 0.350 | 152.9 | 0.08 | 0.51 | 0.345 | 114.9 | 549 / 632 |
| `cartpole_teacher` | **0** | 0.9125 | 196.8 | 1.00 | 1.00 | 1.000 | 63.9 | 107 / 201 |
| `cartpole_teacher` | 1 | 0.850 | 188.1 | 0.74 | 1.00 | 0.980 | 58.9 | 327 / 361 |
| `cartpole_teacher` | 2 | 0.805 | 183.0 | 0.61 | 0.91 | 0.885 | 58.1 | 262 / 317 |
| `cartpole_student` | **0** | 0.8925 | 195.9 | 0.92 | 1.00 | 0.990 | 64.0 | 412 / 477 |
| `cartpole_student` | 1 | 0.8375 | 189.1 | 0.94 | 1.00 | 0.965 | 58.4 | 348 / 417 |
| `cartpole_student` | 2 | 0.7375 | 180.2 | 0.75 | 0.99 | 0.895 | 64.1 | 302 / 402 |

(The randomised 4M seed 2 run failed outright: its nominal upright share is 0.27, so the registry refused it. Only
the shipped seed of `cartpole_dr` was evaluated on the wide family; the re-review measured it at 0.7925 and 0.8175 on
wide draws of two other evaluation seeds, 777 and 2718.)

## What trains live on a laptop

The notebook's rule: under about two minutes of laptop CPU trains live. On this machine, 2 threads, wall time of the
training call: the swing-up (and so the nominal policy) 32-45 s at load 14-25 and 83 s at load 55-60; the randomised
policy of step one (4,000,000 steps) 85-115 s at load 14-25, 122 s at load 35-45 and 219 s at load 55-60: it can
train live on a lightly loaded CPU, and Part 15 should say "about two minutes on a fast CPU". Everything of step two
loads a checkpoint (`TRAIN = False`): the wide randomised policy (8,000,000 steps, 265 s at load 35-45, 488 s at
55-60), the teacher (107-327 s) and the student (205-412 s on top of a teacher, which it must be paired with). A
MacBook was not measured.

## Adding an entry (stage B)

Write a training function `train(ctx) -> Built(config, metrics, write)` (`ctx.seed`, `ctx.device`, `ctx.fast`,
`ctx.out`, `ctx.find(name)` for a file an earlier entry wrote; `write(path, config, metrics)` writes the file) that
calls the notebook's `r101.learn` function and shrinks its loops with `r101.core.scaled` (`run_entry` sets
`r101.core.FAST` for a fast run, also when called directly), and append `Entry(name, output, metric, thresholds,
train, seed=...)` to `REGISTRY` in `nb4.py`. A threshold is `(metric key, ">=", "<=" or "<", bound)`; a bound may be
a callable of the context, for thresholds relative to another entry's file (read it with
`nb4.read_file(ctx.find("pick_bc_20.pt"))`). `tests/test_checkpoints.py` is parametrised over the registry and checks
the new file at once (a `.npz` is loaded in full through `hub.load_demos`); add its row to the tables above.

## The entries of stage B: imitation (Parts 16, 17 and 18)

Same machine and PyTorch, CPU, **2 threads** (the registry's default; the shipped files were built with it, so
`python tools/train/nb4.py <entry>` repeats them), the machine shared and loaded (load average 15-60 during these
runs), at most four of these jobs at a time. "Train" is the training call alone (wall / CPU seconds); "total" adds
the evaluations stored in the file; both are those of the shipped seed's run below. Times on a loaded machine vary by
±30 % between identical runs (the reaching rebuilds into `checkpoints/` took 10-50 % less than their seed runs).

**Evaluation.** Every policy is evaluated on the same episodes, apart from the demonstrations': on the reaching
task 100 episodes of `rollout(policy, 100, seed=12345)`; on pick-and-place 100 layouts `eval_seeds(100, 12345)` (all
at or above 2**31, so no demonstration's layout), cycling through the six tasks. Two entries' numbers therefore
compare episode by episode. Chunk policies run under `ChunkExecutor`: "16 of 16" (open loop) runs each 16-step plan
to its end, "8 of 16" executes 8 steps of each plan and plans again. Pick-and-place measures (all in the files):
the stage rates of `evaluate_pick` (above, reached, lifted, success), `parked` (the hand ended at the table more
than 2 cm from the cube), `stalled` (a failure at the time limit with the hand within 5 mm of where it ended for its
last 20 steps, the gripper open, the cube on the table, not parked: Task 6's definition, computed here because the
library does not), where the stalls end, why episodes end, and `action_change`, the mean size of the change of the
commanded motion `(dx, dy, dz)` from one step to the next (smoothness; computed here too).

**Seeds.** Each entry was run on training seeds 0, 1 and 2 (`--seed`) with the shipped demonstration sets; the
shipped seed is the **median** of the entry's first metric (seeds sorted by that value, then by seed number; the
middle one), a rule fixed before any run. Thresholds: the brief's where it held on every seed with at least 10
points to spare from the shipped value; otherwise set at least 10 points below (or, for an upper bound, above) the
shipped value and below the worst seed, and marked "false as measured" or "changed" below.

| Entry | Output | Metric (first one picks the seed) | Brief's threshold | Held? | Registry threshold | Measured, shipped seed | Seed | Train wall / CPU s | Total wall / CPU s |
|---|---|---|---|---|---|---|---|---|---|
| `reach_bc` | `reach_bc.pt` | single-step cloning: success; sides | ≥ 0.9 | held | success ≥ 0.9 | 1.00 (left 0.45, right 0.55) | 1 | 12 / 15 | 13 / 16 |
| `reach_chunk` | `reach_chunk.pt` | ChunkMLP, 16 of 16: success (an upper bound); trained on one side | ≤ 0.4 | held | success ≤ 0.4; one-sided ≥ 0.85 | 0.01 (collides 0.99); one-sided 1.00 | 0 | 38 / 41 | 211 / 239 |
| `reach_act` | `reach_act.pt` | ACT, β 0.01, z sampled per chunk, 16 of 16: success; rarer side; collapsed control | ≥ 0.85, both sides ≥ 0.2 | 0.85 held but 7 points under seed 0 | success ≥ 0.8; rarer side ≥ 0.2; collapsed collides ≥ 0.8 | 0.95 (left 0.48, right 0.47); collapsed collides 0.99 | 2 | 166 / 266 | 487 / 664 |
| `reach_diffusion` | `reach_diffusion.pt` | DDPM-100, 16 of 16: success; rarer side | ≥ 0.85, both ≥ 0.2 | held | success ≥ 0.85; rarer side ≥ 0.2 | 1.00 (left 0.64, right 0.36) | 1 | 189 / 236 | 330 / 328 |
| `reach_flow` | `reach_flow.pt` | flow, 10 Euler steps, 16 of 16: success; rarer side | ≥ 0.85, both ≥ 0.2 | held | success ≥ 0.85; rarer side ≥ 0.2 | 1.00 (left 0.40, right 0.60) | 0 | 88 / 97 | 112 / 112 |
| `pick_bc_20` | `pick_bc_20.pt` | cloning from 20 demonstrations: success (an upper bound) | (only relative, below) | — | success ≤ 0.15 | 0.01 | 2 | 71 / 82 | 307 / 225 |
| `pick_bc_300` | `pick_bc_300.pt` | cloning from 300: success; relative to `pick_bc_20`; with the expert's motion | ≥ `bc_20` + 0.15 | held | success ≥ 0.6; ≥ `bc_20` + 0.15; expert motion ≥ 0.85 | 0.77; expert motion 1.00 | 2 | 63 / 76 | 194 / 163 |
| `pick_bc_curve` | `pick_bc_curve.pt` | cloning against demonstrations (10-300), seeds 0-2: mean success at 300 minus at 20 | (the curve is new) | — | gain ≥ 0.15 | 0.78 (0.79 − 0.01) | 0 (seeds 0, 1, 2) | 15 × 52-75 / 52-75 | 1732 / 1589 |
| `pick_dagger` | `pick_dagger.pt` | DAgger from 20 against matched cloning: gain in passing over the cube; drop in parking | `dagger` ≥ `bc_20` + 0.15 (success) | **false as measured** (0.01 against 0.01) | above gain ≥ 0.2; parked drop ≥ −0.03 | above +0.62; parked −0.16; success 0.01 | 0 | 497 / 420 (with dagger's own evaluations) | 674 / 558 |
| `pick_act` | `pick_act.pt` | ACT (β 0.01, d_model 64, 30 epochs), z sampled per chunk, 8 of 16: success | ≥ `bc_300` − 0.05, one of three ≥ 0.8 | held | success ≥ `bc_300` − 0.05 (0.72); ≥ 0.8 | 0.94 (`bc_300`: 0.77); stalled 0.00 | 0 | 860 / 1096 | 2390 / 3152 |
| `pick_diffusion` | `pick_diffusion.pt` | diffusion (256 wide, 5,000 steps), DDPM-100, 8 of 16: success | as above | held | ≥ `bc_300` − 0.05; ≥ 0.8 | 0.97; stalled 0.00 | 1 | 203 / 315 | 514 / 579 |
| `pick_flow` | `pick_flow.pt` | flow (256 wide, 5,000 steps), 10 Euler steps, 8 of 16: success | as above | held | ≥ `bc_300` − 0.05; ≥ 0.85 | 1.00; stalled 0.00 | 0 | 258 / 354 | 844 / 932 |

Every number above was measured; no time is from a GPU (the machine's only GPU drives its owner's display and must
not be used). `pick_bc_20`, `pick_bc_300`, `pick_bc_curve` and `pick_dagger` in `checkpoints/` are the files of the
seed runs below (written by `nb4.py --seed S --out scratch/...`, then copied); the reaching files were rebuilt into
`checkpoints/` by `nb4.py <entry>` and their metrics equal the seed runs'.

### The reaching task (Parts 16-18): all seeds

Success (collision) on 100 episodes; sides are shares of all episodes. Seeds 0 / 1 / 2, shipped seed in bold.

| Policy | Seed 0 | Seed 1 | Seed 2 |
|---|---|---|---|
| `reach_bc` (closed loop) | 0.99 (L 0.76, R 0.23) | **1.00** (L 0.45, R 0.55) | 1.00 (L 0.61, R 0.39) |
| `reach_chunk`, 16 of 16 | **0.01** (0.99) | 0.03 (0.97) | 0.00 (1.00) |
| `reach_chunk`, 8 of 16 | 0.13 | 0.02 | 0.10 |
| `reach_chunk`, temporal ensembling | 0.00 (1.00) | 0.00 (1.00) | 0.00 (1.00) |
| `reach_chunk` trained on the left side only, 16 of 16 | 1.00 | 1.00 | 1.00 |
| ChunkMLP open loop, horizon 1 / 2 / 4 / 8 / 16 | 1.00 / 0.91 / 0.65 / 0.07 / 0.01 | 1.00 / 0.94 / 0.69 / 0.07 / 0.03 | 0.99 / 0.94 / 0.83 / 0.06 / 0.00 |
| `reach_act`, sampled z, 16 of 16 | 0.92 (L 0.43, R 0.49) | 0.97 (L 0.61, R 0.36) | **0.95** (L 0.48, R 0.47) |
| `reach_act`, z = 0, 16 of 16 | 0.47 (L 0.10, R 0.37) | 0.77 (L 0.74, R 0.03) | 0.58 (L 0.53, R 0.05) |
| `reach_act`, sampled z, 8 of 16 | 0.87 | 0.91 | 0.91 |
| `reach_act`, sampled z, temporal ensembling | 0.41 | 0.33 | 0.29 |
| ACT posterior on the stem: sign agrees with side; left / right along u; gap; latent dims in use | 1.000; −1.28 / 1.04; 2.33; 3 | 1.000; −1.01 / 1.26; 2.27; 2 | 1.000; −1.19 / 1.08; 2.27; 2 |
| decoded from the start at each side's mean: plan ends at x (no collision) | 0.19 / 0.80 | 0.19 / 0.80 | 0.19 / 0.80 |
| decoded at z = 0 | x 0.61, clear | x 0.31, clear | x 0.39, collides |
| collapsed control (β 10): KL (nats); success sampled / z = 0; gap; sign agrees | 0.00008; 0.00 / 0.00; 0.008; 0.90 | 0.00014; 0.00 / 0.00; 0.015; 0.99 | 0.00010; 0.01 / 0.01; 0.009; 0.87 |
| ACT KL (nats), β 0.01 | 0.86 | 0.88 | 0.82 |
| `reach_diffusion` DDPM-100, 16 of 16 / 8 of 16 | 1.00 / 1.00 | **1.00** / 1.00 | 1.00 / 1.00 |
| `reach_diffusion` DDIM-20, 16 of 16 / 8 of 16 | 0.98 / 0.95 | 0.95 / 0.96 | 0.98 / 0.92 |
| `reach_diffusion` DDIM-10, 16 of 16 / 8 of 16 | 0.95 / 0.90 | 0.86 / 0.87 | 0.85 / 0.88 |
| `reach_flow` flow-10, 16 of 16 / 8 of 16 | **1.00** / 1.00 | 0.98 / 1.00 | 1.00 / 1.00 |
| `reach_flow` flow-5, 16 of 16 / 8 of 16 | 1.00 / 0.99 | 0.98 / 1.00 | 0.99 / 0.97 |
| `reach_flow` flow-20, 16 of 16 / 8 of 16 | 1.00 / 1.00 | 0.98 / 1.00 | 1.00 / 1.00 |

Every generative policy uses both sides (rarer side 0.36-0.49 for DDPM-100 and flow-10). The collapsed ACT with
temporal ensembling succeeds 0.31 / 0.83 / 0.45 (it re-decides from overlapping plans made at different steps),
with sampled z it collides like ChunkMLP.

<!-- reach timing -->

### Pick-and-place, cloning and DAgger (Part 16): all seeds

Cloning trains for about 8,000 Adam steps whatever the number of demonstrations (batch 256, MLP 256 × 256, MSE,
`bc_train`), so a small set is not under-trained: 99 epochs of 300 demonstrations, 1,333 of 20. The hybrid
evaluation (`evaluate_pick(..., expert=relabel, expert_dims=...)`) lets the expert decide the grip (dimension 3) or
move the hand (dimensions 0-2) while the policy does the rest.

| Cloning | Seed 0 | Seed 1 | Seed 2 |
|---|---|---|---|
| 300 demonstrations: success | 0.72 | 0.88 | **0.77** |
| above / reached / lifted | 1.00 / 0.87 / 0.73 | 0.99 / 0.94 / 0.88 | 1.00 / 0.95 / 0.79 |
| stalled / parked | 0.24 / 0.00 | 0.09 / 0.00 | 0.20 / 0.00 |
| stalls end (median) horizontally from the cube / hand above the cube's centre | 1 cm / 4 cm | 1 cm / 6 cm | 0.5 cm / 1 cm |
| expert grips: success | 0.70 | 0.85 | 0.71 |
| expert moves the hand: success | 0.98 | 0.99 | 1.00 |
| action change per step | 0.06 | 0.09 | 0.06 |
| 20 demonstrations: success | 0.02 | 0.00 | **0.01** |
| above / reached / lifted | 0.35 / 0.26 / 0.10 | 0.42 / 0.28 / 0.13 | 0.42 / 0.20 / 0.11 |
| stalled / parked | 0.33 / 0.33 | 0.28 / 0.28 | 0.49 / 0.20 |
| expert grips / expert moves the hand: success | 0.01 / 0.22 | 0.01 / 0.27 | 0.00 / 0.20 |

So at 300 demonstrations most failures are stalls (0.24 of 0.28, 0.09 of 0.12, 0.20 of 0.23), and the expert's
motion, not its grip, removes them. At 20 the expert's motion alone is not enough (0.20-0.27): the learner's grip
fails too.

**The curve** (`pick_bc_curve.pt`; success on 100 episodes, seeds 0 / 1 / 2; rows = demonstration steps):

| Demonstrations (rows) | 10 (681) | 20 (1,370) | 50 (3,460) | 100 (6,914) | 300 (20,689) |
|---|---|---|---|---|---|
| success | 0.00 / 0.00 / 0.00 | 0.02 / 0.00 / 0.01 | 0.09 / 0.04 / 0.10 | 0.44 / 0.53 / 0.33 | 0.72 / 0.88 / 0.77 |
| mean | 0.00 | 0.01 | 0.08 | 0.43 | 0.79 |
| parked | 0.24 / 0.22 / 0.50 | 0.33 / 0.28 / 0.20 | 0.02 / 0.07 / 0.05 | 0.06 / 0.01 / 0.00 | 0 / 0 / 0 |
| stalled | 0.37 / 0.48 / 0.39 | 0.33 / 0.28 / 0.49 | 0.40 / 0.55 / 0.52 | 0.35 / 0.37 / 0.52 | 0.24 / 0.09 / 0.20 |
| above | 0.14 / 0.20 / 0.13 | 0.35 / 0.42 / 0.42 | 0.71 / 0.72 / 0.69 | 0.91 / 0.98 / 0.94 | 1.00 / 0.99 / 1.00 |
| lifted | 0.00 / 0.04 / 0.00 | 0.10 / 0.13 / 0.11 | 0.37 / 0.22 / 0.23 | 0.54 / 0.61 / 0.47 | 0.73 / 0.88 / 0.79 |

Its 20- and 300-demonstration points equal `pick_bc_20` and `pick_bc_300` of the same seed to every digit (same
function, seed and thread count; a test checks the shipped ones).

**DAgger** (`dagger(PickPlace, relabel, first 20 demonstrations, rounds=4, episodes_per_round=20, epochs=100,
beta=0.5)`, the expert acting with probability 0.5, 0.33, 0.17, 0 in rounds 1-4), against cloning from the same 20
trained for as many Adam steps as DAgger's final network (6,600-6,700). Both on the common layouts:

| | Seed 0 | Seed 1 | Seed 2 |
|---|---|---|---|
| labels after 4 rounds | 16,688 | 16,910 | 16,662 |
| success: matched cloning / DAgger | 0.03 / 0.01 | 0.01 / 0.01 | — / 0.02 |
| passes over the cube: matched / DAgger | 0.31 / 0.93 | 0.44 / 0.79 | 0.38 / 0.82 |
| parked: matched / DAgger | 0.30 / 0.14 | 0.20 / 0.03 | 0.23 / 0.16 |
| stalled: matched / DAgger | 0.37 / 0.63 | 0.35 / 0.74 | — / 0.65 |
| ends above the cube: matched / DAgger | 0.14 / 0.34 | 0.29 / 0.32 | — / 0.43 |
| median final distance: matched / DAgger | 4.5 / 2.6 cm | 3.2 / 3.2 cm | — / 2.2 cm |

(Seed 2's file was not written: its parked drop, 0.07, missed the first bound tried, 0.08 from the library's slow
test; its matched cloning is known only through the printed differences, so the dashes.) DAgger's own per-round log
(stored in `metrics["log"]`, evaluated by `dagger` on `eval_seeds(100, <training seed>)`, not on the common layouts:
a library gap) for the shipped seed 0, rounds 0-4: labels 1,370 / 4,947 / 8,688 / 12,688 / 16,688; success 0.01 /
0.01 / 0.01 / 0.02 / 0.00; parked 0.60 / 0.43 / 0.22 / 0.17 / 0.12; passes over the cube 0.29 / 0.54 / 0.74 / 0.90 /
0.93; ends above it 0.09 / 0.16 / 0.28 / 0.42 / 0.41; median final distance 7.0 / 4.1 / 3.5 / 2.6 / 2.5 cm. Round 0
is cloning for 100 epochs (600 Adam steps), not the matched comparison.

So DAgger turns parking into stalls over the cube (its stalls end 2-3 cm off the cube and 6-7 cm above it) and
does not grasp. With the same number of expert labels (16,700, as many as about 240 demonstrations hold) plain
cloning from demonstrations succeeds between 0.43 (100 demonstrations, 6,900 rows) and 0.79 (300, 20,700 rows).

### Pick-and-place, chunk policies (Parts 17 and 18): all seeds

All three train on the 300 demonstrations with horizon 16 and run with 8 of each plan executed; that setting was
chosen by measurement (seed 0, 50 episodes, before the registry runs): ACT (β 0.01, sampled z) 0.90 at 8 of 16,
0.88 at 16 of 16, 0.90 at 4 of 16, with z = 0 0.04 at 8 of 16 and 1.00 with temporal ensembling (seed 1: 0.90, 0.88,
0.84, 0.52, 0.66); flow-10 1.00 / 0.94 / 1.00 and flow-5 1.00 / 0.98 / 1.00 at 8 / 16 / 4 of 16; DDPM-100 0.96 /
0.94 / 0.98 and DDIM-20 0.54 / 0.50 / 0.70. Executing 8 is as good as 4 and plans half as often. Success on 100
episodes, the common layouts; `bc_300` is the shipped cloning policy (seed 2) on the same layouts: 0.77, stalled
0.20.

| Policy | Seed 0 | Seed 1 | Seed 2 |
|---|---|---|---|
| `pick_act`: sampled z, 8 of 16 | **0.94** | 0.92 | 0.95 |
| sampled z, 16 of 16 (open loop) | 0.88 | 0.90 | 0.95 |
| z = 0, 8 of 16 | 0.03 (lifts 0.08) | 0.56 | 0.73 |
| z = 0, temporal ensembling | 1.00 | 0.70 | 0.95 |
| sampled z, a new plan every step (1 of 16) | 0.06 (lifts 0.81) | 0.02 (lifts 0.47) | 0.13 (lifts 0.80) |
| control: ChunkMLP (MSE, no latent), 8 of 16 | 0.61 (lifts 0.96) | 0.41 (lifts 0.96) | 0.02 (lifts 0.97) |
| control: ChunkMLP, a new plan every step | 0.00 (stalled 1.00) | 0.00 (stalled 0.99) | 0.00 (stalled 1.00) |
| control: ACT with β 10 (latent collapsed, KL < 0.0001 nats), 8 of 16 | 0.99 | 1.00 | 1.00 |
| control: ACT with β 10, z = 0, temporal ensembling | 0.00 (lifts 1.00) | 0.00 | 0.00 |
| `pick_diffusion`: DDPM-100, 8 of 16 | 0.94 | **0.97** | 0.98 |
| DDPM-100, 16 of 16 | 0.87 | 0.89 | 0.86 |
| DDIM-20, 8 of 16 | 0.62 | 0.53 | 0.72 |
| `pick_flow`: flow-10, 8 of 16 | **1.00** | 0.99 | 1.00 |
| flow-5, 8 of 16 | 1.00 | 1.00 | 1.00 |
| flow-10, 16 of 16 | 0.89 | 0.95 | 0.90 |
| flow-10, a new plan every step | 1.00 | 1.00 | 1.00 |
| control: flow with a horizon of 1 (one sampled action per step) | 0.98 | 0.96 | 0.97 |

Stalls: 0.00 in every row above except ChunkMLP re-planning every step (0.99-1.00) and the single-step flow
(0.00-0.01); cloning stalls in 0.09-0.24. Most failed episodes of a chunk policy end at the time limit after the
lift, not at the cube (lifted 0.97-1.00 for the three shipped settings). Mean episode length (success ends an episode): flow 72-73 steps, DDPM 79-87, ACT 105-108.

**Does predicting or sampling a chunk cure the stall near the cube? As measured: yes, and each on its own.**
Executing several steps of a predicted plan removes it: every policy run 8 or 16 of 16 stalls in no episode,
including a deterministic MSE chunk regressor (ChunkMLP), which stalls in every episode when it re-plans every
step. Sampling removes it too, without any chunk: a flow policy that samples one action per step succeeds
0.96-0.98 and stalls in at most 1 % (the stall belongs to the regressed, single-step mean action). Getting past the
cube is not the whole task: ChunkMLP then fails to place (0.02-0.61); ACT (L1, a transformer; with β 0.01 or with
a collapsed latent at β 10) and the generative policies succeed 0.92-1.00. On pick-and-place the latent is not what
helps: the collapsed ACT is at least as good (0.99-1.00) as the one with a working latent (0.92-0.95), and z = 0 is
unreliable with β 0.01 (0.03-0.73).

**Smoothness** (mean change of the commanded motion per step): cloning 0.06-0.09; ACT 0.16 (z = 0 with ensembling
0.06-0.08); DDPM-100 0.31-0.32 (DDIM-20 0.58-0.59); flow 0.29. The generative policies reproduce the action noise
of the demonstrations (noise 0.3 on free moves), so their motion is the jerkiest; ACT's L1 decoder is smoother.

**Inference time** (median of 30 interleaved calls in the entry, one observation, 2 threads, this loaded machine;
plans are made every 8 steps): ACT 1.1-2.0 ms per plan (0.14-0.25 ms per action); flow-10 4.8-5.4 ms (0.60-0.67 ms
per action), flow-5 2.5-2.9 ms; DDPM-100 75-103 ms (9.4-12.9 ms per action), DDIM-20 13-22 ms. Cloning, measured
separately (200 calls interleaved with flow-10, the shipped `pick_bc_300` and `pick_flow`): 0.24 ms per action,
flow-10 7.2 ms per plan. Reaching task (the shipped files, interleaved): DDPM-100 62 ms, DDIM-20 12 ms, DDIM-10
6 ms per plan (256 wide); flow-10 5.9 ms, flow-5 3.0 ms, flow-20 11.6 ms (128 wide).

## What trains live (stage B)

Training call only, this machine, 2 threads, wall time (range over the seed runs and the shipped build):

- Train live (under about two minutes here): `reach_bc` 10-18 s; one ChunkMLP on the reaching task 21-38 s
  (the `reach_chunk` entry trains seven, with its controls, 100-220 s); `reach_flow` 54-94 s (128 wide, 2,000
  steps); `pick_bc_300` 49-63 s and `pick_bc_20` 54-71 s (8,000 Adam steps each).
- Load a checkpoint (`TRAIN = False`): `reach_diffusion` 92-189 s (256 wide, 3,000 steps); `reach_act` 116-166 s
  for one model, and the entry trains two (the collapsed control); `pick_dagger` about 8 minutes with its
  evaluations; `pick_bc_curve` 15 models, 29 minutes with evaluations; `pick_diffusion` 3-3.5 minutes;
  `pick_flow` 3.5-4.5 minutes (plus 3-4 minutes for its single-step control); `pick_act` 14-15 minutes per model
  (and the entry trains a second ACT and a ChunkMLP: 40 minutes in all).
- Evaluation is MuJoCo physics: 100 pick-and-place episodes take 0.5-3 minutes (successful episodes end early).

A MacBook was not measured.
