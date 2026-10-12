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
