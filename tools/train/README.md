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
load average of 14-25, this round's at 55-60 (32 cores), and the same work took about twice as long. Both are given
where both exist; read them as where a run falls against the budget, not as what a laptop takes. No GPU time is
given: the machine's only GPU drives its owner's display and must not be used.

| Entry | Output | Metric | Brief's threshold | Registry threshold | Measured (shipped seed) | Seed | Wall time on the CPU, 2 threads: train / total | CPU seconds, total |
|---|---|---|---|---|---|---|---|---|
| `cartpole_swingup` | `cartpole_swingup.pt` | upright share, 100 episodes | ≥ 0.9 | upright ≥ 0.9 | 1.00 (return 219.2) | 2 | 42 s / 43 s (stage A) | 83 |
| `cartpole_nominal` | `cartpole_nominal.pt` | as above; also the real robot, the test range, the sweeps, the cost of a swing-up | ≥ 0.9; < 0.5 somewhere in the range | upright ≥ 0.9, sweep_min < 0.5 | 1.00; sweep_min 0.00; real 0.00; range 0.45; time to upright 47.1 steps, effort 0.152 | 2 | 45 s / 56 s (stage A); 83 s / 111 s (this round) | 138 |
| `cartpole_dr` | `cartpole_dr.pt` | as above; range: 200 episodes, all four parameters drawn | ≥ 0.9; ≥ 0.7 across the range | upright ≥ 0.9, range ≥ 0.7 | 1.00; range 0.975; real 1.00; time to upright 64.7 steps, effort 0.075 | 2 | 114 s / 122 s (stage A); 219 s / 247 s (this round) | 308 |
| `cartpole_dr_wide` | `cartpole_dr_wide.pt` | as above; wide: 400 episodes, the four parameters drawn from the wide family; the wide real robot; single robots | — (new) | upright ≥ 0.9, wide ≥ 0.65 | 1.00; wide 0.775; real 2 1.00; range 0.915 | 1 | 488 s / 536 s (8,000,000 steps) | 663 |
| `cartpole_teacher` | `cartpole_teacher.pt` | as `cartpole_dr_wide`, the true physics as an extra input | ≥ 0.9; ≥ 0.7 across the range | upright ≥ 0.9, range ≥ 0.7, wide ≥ 0.8 | 1.00; wide 0.9125; real 2 1.00; range 1.00 | 0 | 240 s / 279 s | 350 |
| `cartpole_student` | `cartpole_student.pt` | as `cartpole_dr_wide`, the teacher acting on the mean of the student's guesses | ≥ 0.9; ≥ 0.7 across the range | upright ≥ 0.9, range ≥ 0.7, wide ≥ 0.7 | 1.00; wide 0.8925; real 2 0.92; range 0.99 | 0 | 359 s / 422 s on the shipped teacher | 513 |
| `pick_demos` | `pick_demos.npz` (300 episodes, noise 0.3) | share of attempted episodes that succeeded | ≥ 0.9 | success ≥ 0.9 | 1.00 (300 of 300) | 0 | 69 s | 70 |
| `reach_demos` | `reach_demos.npz` (200 episodes, two sides) | success, by construction: the collector raises if an expert episode fails, so the entry records 1.0 rather than re-measuring it | 1.0 | success ≥ 1.0 | 1.00 (100 left, 100 right) | 0 | 0.7 s | 0.7 |

Thresholds: the brief's held for every entry it named and are kept. The wide family is new in this round, so its
thresholds were set from the measurements below, at least 10 points under the shipped seed's value (wide: DR 0.775 →
0.65, teacher 0.9125 → 0.8, student 0.8925 → 0.7, low enough that the student of every seed passes). The brief's
"≥ 0.7 across the range" is kept for the teacher and the student. `cartpole_dr_wide` with seeds 0 or 2 would be
refused (wide 0.48 and 0.35): randomised training on the wide family is a lottery across seeds, as the tables say.

**Upright share** (the metric of every cart-pole entry): one deterministic episode of 250 steps (5 s) in each of 100
environments; an episode counts if the pole is within 0.2 rad of upright for each of the last 50 steps and the cart
never left the rail. "Real robot": `l = 0.8, mp = 0.25, gain = 0.7, delay = 2`. "Range": 200 episodes with `l`,
`mp`, `gain` and `delay` drawn together, uniformly, from Part 15's test range (`l` 0.3-0.9, `mp` 0.05-0.3, `gain`
0.6-1.2, `delay` 0-2). "Sweeps": 100 episodes at each value of one parameter with the others nominal; `sweep_min` and
`sweep_mean` are taken over all 23 points. "Time to upright" (`upright_time`): steps of 0.02 s before the final hold
begins (the pole within 0.2 rad from then to the end), over the successful episodes of 200 on the nominal robot;
"effort": the mean squared command over those episodes. "Wide": 400 episodes with the four parameters drawn together
from the wide family (`l` 0.3-1.2, `mp` 0.05-0.3, `gain` 0.3-1.5, `delay` 0-2); "real 2": the wide family's real
robot, `l = 1.0, mp = 0.25, gain = 0.6, delay = 2`; `points` and `wide_sweep`: single robots of the wide family. All of
these are stored in each file's `metrics`; every evaluation draws its starts and physics from its own seed (12345).

**The shipped seed** is the one with the best value of the entry's metric (upright share for `cartpole_swingup`, the
range for `cartpole_dr`, wide for the wide entries); ties went to the higher nominal return. `cartpole_nominal` is
trained with the setting and the seed of `cartpole_swingup`, so **its weights are identical** to
`cartpole_swingup.pt` (a test checks this): it is a second name for the same policy, so that Part 15 says what it
loads, and its file carries Part 15's metrics.

**What this round removed**: the stage-A teacher and student trained on the test range. On that range randomisation
alone already holds the real robot (`cartpole_dr`), so they served no lesson; `cartpole_teacher` and
`cartpole_student` now name the teacher and student of the wide family.

## Settings

- `cartpole_swingup`, `cartpole_nominal`: `ppo_train(BatchedCartPole(256, task="swingup"), 1_500_000, lr=1e-3)`,
  the swing-up setting of Task 2.
- `cartpole_dr`: the same with 4,000,000 steps, the environment wrapped in `r101.learn.adapt.Redrawn(env,
  TEST_RANGE)`, which draws new physics for every episode.
- `cartpole_dr_wide`: as `cartpole_dr` on `WIDE_RANGE`, with 8,000,000 steps: twice the teacher's budget, so that its
  deficit cannot be blamed on undertraining (at 4,000,000 steps it did no better: see below).
- `cartpole_teacher`: as `cartpole_dr` on `WIDE_RANGE` (4,000,000 steps), plus `extra_obs=lambda e: e.privileged()`.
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

Step two (the wide family; each student on the teacher of its own seed; student seed 2 misses the registry's
threshold and was kept for this table by a run without it):

| Policy | Seed | Wide (400) | Wide return | Real 2 | Real robot | Range | Time to upright | Train wall / CPU (s) |
|---|---|---|---|---|---|---|---|---|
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

(The randomised 4M seed 2 run failed outright: its nominal upright share is 0.27, so the registry refused it.)

## What trains live on a laptop

The notebook's rule: under about two minutes of laptop CPU trains live. On this machine, 2 threads, wall time of the
training call: the swing-up (and so the nominal policy) 32-45 s at load 14-25 and 83 s at load 55-60; the randomised
policy of step one (4,000,000 steps) 85-115 s at load 14-25 and 219 s at load 55-60: it can train live on a lightly
loaded CPU, and Part 15 should say "about two minutes on a fast CPU". Everything of step two loads a checkpoint
(`TRAIN = False`): the wide randomised policy (8,000,000 steps, 488 s here), the teacher (107-327 s) and the student
(302-412 s on top of a teacher, which it must be paired with). A MacBook was not measured.

## Adding an entry (stage B)

Write a training function `train(ctx) -> Built(config, metrics, write)` (`ctx.seed`, `ctx.device`, `ctx.fast`,
`ctx.out`, `ctx.find(name)` for a file an earlier entry wrote; `write(path, config, metrics)` writes the file) that
calls the notebook's `r101.learn` function and shrinks its loops with `r101.core.scaled` (`run_entry` sets
`r101.core.FAST` for a fast run, also when called directly), and append `Entry(name, output, metric, thresholds,
train, seed=...)` to `REGISTRY` in `nb4.py`. A threshold is `(metric key, ">=", "<=" or "<", bound)`; a bound may be
a callable of the context, for thresholds relative to another entry's file (read it with
`nb4.read_file(ctx.find("pick_bc_20.pt"))`). `tests/test_checkpoints.py` is parametrised over the registry and checks
the new file at once (a `.npz` is loaded in full through `hub.load_demos`); add its row to the tables above.
