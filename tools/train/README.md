# Training registries of notebooks 4 and 5

`tools/train/nb4.py` is the only writer of `checkpoints/` for notebook 4 ("Learning to act"). Every file the notebook
loads is an *entry* of its registry: the entry names its output file, its metric, its thresholds and the function that
trains it, and that function calls the same `r101.learn` code the notebook shows. Notebook 5's files are written by
`tools/train/nb5.py`, a registry of the same shape: see [the last section](#notebook-5-the-registry-toolstrainnb5py).

```bash
python tools/train/nb4.py                     # list the entries
python tools/train/nb4.py cartpole_dr         # rebuild one file into checkpoints/ (refused if it misses a threshold)
python tools/train/nb4.py all                 # rebuild every file, in the registry's order
python tools/train/nb4.py cartpole_dr --out /tmp/try --seed 3      # another seed, somewhere else
python tools/train/nb4.py cartpole_swingup --fast --out /tmp/smoke # a few seconds; no thresholds
python tools/train/nb4.py all --record        # add the recorded seed runs to files that lack them; no training
```

Options: `--seed` (default: the seed of the shipped file), `--device` (default `cpu`: these small networks train
faster on a CPU than on a GPU, see Task 2's measurements), `--threads` (default: the entry's; 2 for every entry but
the walker's: on this machine 2 threads were the fastest of 1, 2 and 4 for a batched cart-pole run, 5.3 s against
8.2 s and 5.7 s for 300,000 PPO steps; 1 for the walker entries, as their shipped files were trained), `--out`
(default `checkpoints/`). `--fast` shrinks every loop through `r101.core.scaled` (the walker entries: 20,000 steps
and 4 evaluation episodes), skips the thresholds (it prints "(not checked)") and never writes anywhere under
`checkpoints/`; it writes only with `--out` elsewhere. A run is
deterministic for a seed, a device type, a thread count and a machine and library build: rebuilt here, every shipped
cart-pole file of stage A came back with the same weights. On another machine expect other numbers within the seed
spreads below; the slow tests therefore check the thresholds and a loose band, not equality. `--record` trains
nothing: it adds an entry's recorded metrics (`Entry.recorded`: other training seeds' results, each with its
`source`; every build stores them too) to the entry's existing file in `--out`, keeps every tensor and every stored
value, refuses a file that already holds other values under a recorded key, and writes as a build does (a `.partial`
file, the size limit, then a rename).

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
  student. Its control, `STUDENT_REGRESSION_ONLY` (not an entry), differs only in `act_on_estimate=False`: the teacher
  acts on the true physics in every iteration (see "All seeds").
- `pick_demos`: `collect_pick_demos(300, seed=0, noise=0.3, tasks=TASKS)`; its config stores the task list and both
  colour lists, since `task` holds indices into them. `reach_demos`: `collect_reach_demos(200, seed=0, sides=(-1, 1),
  wobble=0.02)`. Every array the collectors return is stored under its own name.

## All seeds

Every value of the two tables below, times aside, is stored in the shipped file of its entry as
`metrics["seed_runs"]`: one list per measure with one value per seed of `seed_runs["seeds"]`, under the key that
holds the file's own value (`seed_runs["wide"]` beside `metrics["wide"]`), rounded as recorded (shares and effort to 4
decimals, returns and times to upright to 0.1: `nb4.recorded_round`), with `shipped` (the file's own seed), `rule`
(how it was chosen) and a `source` that says which runs produced the values and how they were recorded. They are
recorded constants of the registry (`CARTPOLE_SEED_RUNS` in `nb4.py`, each entry's `recorded`): a rebuild stores them
unchanged beside its own result and prints whether it reproduces its own seed's values, and `nb4.py <entry> --record`
adds them to a file built before they existed (fix round 4 did so for the shipped files: no training, every tensor
and every other stored value unchanged). `cartpole_dr_wide.pt` also holds the 4M-step runs, as
`seed_runs["half_budget"]` (with its `settings`), and `cartpole_student.pt` the regression-only control below, as
`seed_runs["regression_only"]`. `cartpole_swingup.pt` holds no seed runs: its seeds are those of
`cartpole_nominal.pt` (the same setting and seeds, so the same policies), and Part 14 prints no spread of them.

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

(The randomised 4M seed 2 run failed outright: its nominal upright share is 0.27, so the registry refused it and
only its log was left. Fix round 4 ran it again with the same function, `_ppo_entry(ROBUST, ranges=WIDE_RANGE,
wide=True)` on seed 2 with 2 threads, and it printed every value of that log again, times aside; the values in the
file are that run's. The follow-up round's seed runs of `cartpole_dr_wide` (seeds 0-2 at 8M, 0 and 1 at 4M) and of
`cartpole_teacher` had measured real 2 on an earlier candidate robot: their real 2 values above, and in the files,
are those of the same seed runs re-evaluated once `REAL_ROBOT_2` was fixed (the same evaluation episodes); every
other value is the seed run's own, and the students were trained after that choice. Only the shipped seed of
`cartpole_dr` was evaluated on the wide family; the re-review measured it at 0.7925 and 0.8175 on wide draws of two
other evaluation seeds, 777 and 2718.)

**The student fitted by plain regression** (`cartpole_student.pt`, `metrics["seed_runs"]["regression_only"]`;
measured in fix round 4 by the registry's own functions, `run_entry` with `_student_entry(STUDENT_REGRESSION_ONLY)`,
2 threads): the shipped student's settings with one change, `act_on_estimate=False`, so that the teacher acts on the
true physics in every iteration and the student is fitted on the teacher's own episodes only (no DAgger); each seed
on the same teacher as the DAgger student of that seed (`teachers`: their fingerprints).

| Student | Seed | Wide (400) | Wide return | Real 2 | Real robot | Range | Time to upright | Iterate kept |
|---|---|---|---|---|---|---|---|---|
| DAgger (`cartpole_student`) | **0** | 0.8925 | 195.9 | 0.92 | 1.00 | 0.990 | 64.0 | 35 |
| DAgger | 1 | 0.8375 | 189.1 | 0.94 | 1.00 | 0.965 | 58.4 | 25 |
| DAgger | 2 | 0.7375 | 180.2 | 0.75 | 0.99 | 0.895 | 64.1 | 25 |
| plain regression | 0 | 0.895 | 195.2 | 0.99 | 0.99 | 0.965 | 61.0 | 20 |
| plain regression | 1 | 0.8175 | 184.3 | 0.96 | 1.00 | 0.970 | 59.0 | 30 |
| plain regression | 2 | 0.7725 | 182.3 | 0.77 | 0.93 | 0.895 | 60.7 | 25 |

Measured, on these three seeds: the student fitted by plain regression is not reliably worse than the DAgger student.
On wide draws it is higher on seeds 0 and 2 (by 0.25 and 3.5 points) and lower on seed 1 (by 2 points); on the real
robot 0.99 / 1.00 / 0.93 against 1.00 / 1.00 / 0.99; on real 2 higher on every seed; and it passes the student's
thresholds. Stage A's report measured a regression-only student failing on the real robot (0.04), but that was
another student: trained on the test range by stage A's loop (no aggregation, the last iterate kept, acting on its
latest guess), on one seed and another evaluation seed; that number is in no file and does not describe the student
shipped now. Why DAgger's data make no measurable difference here is not measured.

## What trains live in the notebook

The notebook's rule: a training that takes under about two minutes on this machine's CPU trains live. No laptop
was measured; a laptop may differ. On this machine, 2 threads, wall time of the training call: the swing-up (and so
the nominal policy) 32-45 s at load 14-25 and 83 s at load 55-60; the randomised policy of step one (4,000,000
steps) 85-115 s at load 14-25, 122 s at load 35-45 and 219 s at load 55-60, so it trains live, and Part 15's cell
quotes the time measured here under load ("about a minute on the build machine's CPU, under load (a laptop may
differ)"; it took 61 s at load 4-6 when notebook 4 was first committed and 74 s at load 8-18 in its rebuild of
2026-11-02) beside the shipped run's stored 122 s. Everything of step two loads
a checkpoint (`TRAIN = False`): the wide randomised policy (8,000,000 steps, 265 s at load 35-45, 488 s at 55-60),
the teacher (107-327 s) and the student (205-412 s on top of a teacher, which it must be paired with).

## Adding an entry (stage B)

Write a training function `train(ctx) -> Built(config, metrics, write)` (`ctx.seed`, `ctx.device`, `ctx.fast`,
`ctx.out`, `ctx.find(name)` for a file an earlier entry wrote; `write(path, config, metrics)` writes the file) that
calls the notebook's `r101.learn` function and shrinks its loops with `r101.core.scaled` (`run_entry` sets
`r101.core.FAST` for a fast run, also when called directly), and append `Entry(name, output, metric, thresholds,
train, seed=...)` to `REGISTRY` in `nb4.py`. A threshold is `(metric key, ">=", "<=" or "<", bound)`; a bound may be
a callable of the context, for thresholds relative to another entry's file (read it with
`nb4.read_file(ctx.find("pick_bc_20.pt"))`). `tests/test_checkpoints.py` is parametrised over the registry and checks
the new file at once (a `.npz` is loaded in full through `hub.load_demos`); add its row to the tables above. Results
measured outside the entry's own run, such as its other training seeds, go into `Entry(..., recorded={"seed_runs":
{...}})`: per measure a list with one value per seed of `"seeds"`, under the key and at the depth that hold the file's
own value, with `"shipped"`, `"rule"` and a `"source"` saying which runs produced them; every build stores them, and
`nb4.py <entry> --record` adds them to an existing file (`.pt` only).

## The entries of stage B: imitation (Parts 16, 17 and 18)

Same machine and PyTorch, CPU, **2 threads** (the registry's default; every file stores its thread count in
`threads`), the machine shared and loaded (load average 15-60 where it was recorded; see below), at most four of
these jobs at a time (three in fix rounds 2 and 3). **What a rebuild reproduces:** on this machine, with this PyTorch
build and 2 threads, `python tools/train/nb4.py <entry>` reproduces the shipped file: the same weights bit for bit
and every stored value except the times (checked by a hash over every tensor and a comparison of every stored value,
for every imitation file it was run on in the three fix rounds). On another machine or library build (a MacBook,
another PyTorch) the weights differ in their late digits and the metrics by about the evaluation noise and the
spread over seeds given below; that is what the thresholds are for.

**Build order.** Some entries read another entry's file (the file of that name in `--out` if there is one, from
this run or an earlier one, else the shipped one in `checkpoints/`; so build into a fresh `--out`, or one that holds
only files this build should read): `pick_bc_300` reads `pick_bc_20.pt` (a relative threshold); `pick_act`,
`pick_diffusion` and `pick_flow` read `pick_bc_300.pt` (a relative threshold and the `bc_300` comparison);
`pick_size_control` reads `pick_bc_curve.pt` (its small column; it takes the curve's networks only from a curve built
like itself, `--fast` or full); `pick_flow` reads `pick_size_control.pt` (it copies `wide_cloning` from it, and
refuses a `--fast` one in a full build). The registry's order, which `nb4.py all` follows, builds every file after
the files it reads. Rebuild `pick_bc_curve`, `pick_size_control` and `pick_flow` together and in that order: the size
control's small column is the curve's eight networks at 300 demonstrations, and `pick_flow.pt` holds a copy of the
size control, so rebuilding the curve or the size control alone leaves the files disagreeing (a test checks that
they agree); `pick_flow` rebuilt alone re-copies the size control and agrees with it.

"Train" is the training call alone (wall / CPU seconds); "total" adds the evaluations stored in the file. **The
times in the tables are those stored in the shipped files** (`train_wall_seconds`, `train_cpu_seconds`,
`wall_seconds`, `cpu_seconds`, with `threads`): for `reach_bc`, `reach_diffusion` and `reach_flow` from fix round
1's rebuild at load 30-46; for `reach_chunk`, `pick_bc_20` and `pick_diffusion` from fix round 2's at load 33-47
(`reach_chunk` at lowered priority, `nice -n 10`, beside two other long training runs); for `reach_act`,
`pick_bc_300`, `pick_bc_curve`, `pick_dagger` and `pick_act` from fix round 3's (2026-10-12, three such jobs at a
time at `nice -n 10`, beside other work; the load was not recorded); for `pick_size_control` and `pick_flow` from
fix round 3's after a host reboot (2026-11-01, one job at a time at `nice -n 10`, load 17-52). The same training
takes different times run to run on this shared machine: the seed runs' times (the earlier ones, in the stage-B
report) fall within ±30 % of the rebuilds of fix rounds 1 and 2, and fix round 3's first rebuild took 1.2 to 2.1
times as long per training call as the rebuild before it (fix round 1's for `reach_act`, fix round 2's for the
others; the curve's fifteen networks together 2.0 times, one by one 1.0 to 3.3 times). Every file also stores its
network's size (`n_parameters`) and the gradient steps that trained it (`gradient_steps`), and so does every control
trained inside an entry.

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
shipped value and below the worst seed, and marked "false as measured" or "changed" below. **One stated
exception:** `pick_dagger`'s `parked_drop >= 0` has no points to spare (the shipped seed's drop, +0.07, is also the
smallest of the three). It tests the direction the lesson states (DAgger parks less often than cloning trained as
long), which a bound ten points lower (−0.03) would not, and a bound with ten points to spare would refuse honest
rebuilds. Its price, measured on the shipped run: the drop's episode noise is 0.056 (standard error, paired over
the 100 layouts; `metrics["parked_drop_noise"]`), so a rebuild whose true drop is the shipped seed's is refused
about one time in ten (0.10, normal approximation) by episode noise alone; a rebuild that lands nearer the other
seeds (+0.16, +0.17) is refused far less often (0.002 and 0.001 with the same standard error). `pick_size_control`
measures a control over eight seeds, so its one threshold is on the eight-seed mean: the wide network's mean stall
rate ≥ 0.1, the direction the lesson states (a regressor of the flow policy's size, trained by cloning's recipe,
still stalls: size does not reliably remove the stall). It has 15 points to spare from the measured 0.25, about 2.7
standard errors of that mean (0.055 over the eight seeds), so an honest rebuild elsewhere, in effect eight other
seeds, is refused about one time in 300 (normal approximation).

| Entry | Output | Metric (first one picks the seed) | Brief's threshold | Held? | Registry threshold | Measured, shipped seed | Seed | Parameters | Gradient steps | Train wall / CPU s (the file's, 2 threads) | Total wall / CPU s (the file's) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `reach_bc` | `reach_bc.pt` | single-step cloning: success; sides | ≥ 0.9 | held | success ≥ 0.9 | 1.00 (left 0.45, right 0.55) | 1 | 67,586 | 1,920 | 9 / 17 | 11 / 18 |
| `reach_chunk` | `reach_chunk.pt` | ChunkMLP, 16 of 16: success (an upper bound); trained on one side | ≤ 0.4 | held | success ≤ 0.4; one-sided ≥ 0.85 | 0.01 (collides 0.99); one-sided 1.00 | 0 | 75,296 | 3,200 | 14 / 27 | 82 / 156 (seven models) |
| `reach_act` | `reach_act.pt` | ACT, β 0.01, z sampled per chunk, 16 of 16: success; rarer side; collapsed control | ≥ 0.85, both sides ≥ 0.2 | 0.85 held but 7 points under seed 0 | success ≥ 0.8; rarer side ≥ 0.2; collapsed collides ≥ 0.8 | 0.95 (left 0.48, right 0.47); collapsed collides 0.99 | 2 | 62,786 | 1,280 | 185 / 317 | 434 / 691 (two models) |
| `reach_diffusion` | `reach_diffusion.pt` | DDPM-100, 16 of 16: success; rarer side | ≥ 0.85, both ≥ 0.2 | held | success ≥ 0.85; rarer side ≥ 0.2 | 1.00 (left 0.64, right 0.36) | 1 | 891,680 (256 wide) | 3,000 | 104 / 202 | 210 / 296 |
| `reach_flow` | `reach_flow.pt` | flow, 10 Euler steps, 16 of 16: success; rarer side | ≥ 0.85, both ≥ 0.2 | held | success ≥ 0.85; rarer side ≥ 0.2 | 1.00 (left 0.40, right 0.60) | 0 | 232,864 (128 wide) | 2,000 | 41 / 63 | 57 / 78 |
| `pick_bc_20` | `pick_bc_20.pt` | cloning from 20 demonstrations: success (an upper bound) | (only relative, below) | — | success ≤ 0.15 | 0.01 | 2 | 72,452 | 7,998 | 30 / 57 | 207 / 233 |
| `pick_bc_300` | `pick_bc_300.pt` | cloning from 300: success; relative to `pick_bc_20`; with the expert's motion | ≥ `bc_20` + 0.15 | held | success ≥ 0.6; ≥ `bc_20` + 0.15; expert motion ≥ 0.85 | 0.77; expert motion 1.00; stall push on 200 layouts (no threshold): low stalls 26, of which 21 succeed pushed 10 mm down | 2 | 72,452 | 8,019 | 44 / 66 | 281 / 261 (with the stall push) |
| `pick_bc_curve` | `pick_bc_curve.pt` | cloning against demonstrations (10-300), seeds 0-2: mean success at 300 minus at 20 | (the curve is new) | — | gain ≥ 0.15 | 0.78 (0.79 − 0.01); at 300 on eight seeds: success 0.72-0.94 (mean 0.82) | 0 (seeds 0, 1, 2; at 300 also 3-7) | 72,452 each | 7,994-8,019 each | 15 × 27-86 / 49-95; the 5 more at 300: 42-58 / 61-72 | 2122 / 2229 |
| `pick_dagger` | `pick_dagger.pt` | DAgger from 20 against matched cloning: gain in passing over the cube; drop in parking | `dagger` ≥ `bc_20` + 0.15 (success) | **false as measured** (0.02 against 0.00) | above gain ≥ 0.2; parked drop ≥ 0 (the stated exception to the rule above: no points to spare; refuses an honest rebuild near the shipped seed about one time in ten) | above gain +0.44 (seeds: +0.35 to +0.62); parked drop +0.07 (seeds: +0.07 to +0.17); success 0.02 | 2 | 72,452 | 6,600 (final network; 17,700 over its five rounds) | 657 / 549 (with dagger's own evaluations) | 836 / 714 |
| `pick_act` | `pick_act.pt` | ACT (β 0.01, d_model 64, 30 epochs), z sampled per chunk, 8 of 16: success | ≥ `bc_300` − 0.05, one of three ≥ 0.8 | held | success ≥ `bc_300` − 0.05 (0.72); ≥ 0.8 | 0.94 (`bc_300`: 0.77); stalled 0.00 | 0 | 242,660 | 2,430 | 1104 / 1412 | 3069 / 4010 (three models) |
| `pick_diffusion` | `pick_diffusion.pt` | diffusion (256 wide, 5,000 steps), DDPM-100, 8 of 16: success | as above | held | ≥ `bc_300` − 0.05; ≥ 0.8 | 0.97; stalled 0.00 | 1 | 912,448 | 5,000 | 202 / 314 | 489 / 578 |
| `pick_size_control` | `pick_size_control.pt` (metrics only) | Part 18's size control, seeds 0-7: cloning with a network the size of the single-step flow denoiser (926 × 926; 8,019 and 2,673 steps) beside cloning's own (the curve's eight networks at 300): the wide network's mean stall rate | (new in fix round 3; until then measured inside `pick_flow`) | — | wide stalled mean ≥ 0.1 (below) | stalled, mean (range over seeds): wide 0.25 (0.03-0.44), short 0.19 (0.11-0.31), small 0.16 (0.04-0.24) | 0 (seeds 0-7) | 882,482 (wide, short); 72,452 (small) | 8,019; 2,673; 8,019 | wide 8 × 136-222 / 257-340; short 8 × 38-76 / 77-114; small: the curve's | 2189 / 3429 (16 networks trained and evaluated; the 8 small ones taken from `pick_bc_curve.pt`) |
| `pick_flow` | `pick_flow.pt` | flow (256 wide, 5,000 steps), 10 Euler steps, 8 of 16: success | as above | held | ≥ `bc_300` − 0.05; ≥ 0.85 | 1.00; stalled 0.00 | 0 | 912,448 | 5,000 | 111 / 222 | 601 / 801 (two models: the policy and its single-step control; the size control is copied from `pick_size_control.pt`, not trained) |

Every number above was measured; no time is from a GPU (the machine's only GPU drives its owner's display and must
not be used). **Where the files come from:** every file is the output of the registry's current code. All thirteen
were written by `nb4.py <entry> --out <a scratch directory>` (the shipped seed, 2 threads) and copied into
`checkpoints/`: `reach_bc`, `reach_diffusion` and `reach_flow` in fix round 1 (2026-10-12), `reach_chunk`,
`pick_bc_20` and `pick_diffusion` in fix round 2 (the same day; the code that writes these six has not changed
since), and `reach_act`, `pick_bc_300`, `pick_bc_curve`, `pick_dagger`, `pick_act`, the new `pick_size_control` and
`pick_flow` in fix round 3 (2026-10-12 and, after a host reboot, 2026-11-01), so that every stored key is the
current registry's (every way an episode ends, the controls' seeds, the new measurements). For the eleven files
other than `pick_dagger.pt` and `pick_size_control.pt` (`pick_bc_curve.pt` holds no weights) the weights are
bit-identical to those the files held before any of the three rounds (seven of which were themselves copies of the
seed runs below; a hash over every tensor was compared in each round), and every stored value is unchanged apart
from the times and the fields the rounds added (and, in round 2, the size control's number of seeds,
`wide_cloning.settings.seeds`, 3 → 8). `pick_dagger.pt` is seed 2's run, the median seed (see DAgger below), and
was bit-identical in rounds 2 and 3 to round 1's. `pick_size_control.pt` is new in round 3 (metrics only, no
weights): its 16 networks trained again and the 8 it takes from `pick_bc_curve.pt` give, value for value and times
aside, what `pick_flow` had measured itself in round 2, so `pick_flow.pt`'s copy, `wide_cloning`, kept every value.
In fix round 4 (2026-11-01) `nb4.py all --record` added `metrics["seed_runs"]`, the entry's three training seeds as
recorded (below), to `reach_chunk.pt`, `reach_act.pt` and `pick_act.pt` (and to five cart-pole files), training
nothing: every tensor and every other stored value is unchanged (a hash over every tensor and a comparison of every
stored value with the files before), and a rebuild stores the same `seed_runs`.

### The reaching task (Parts 17 and 18): all seeds

Success (collision) on 100 episodes; sides are shares of all episodes. Seeds 0 / 1 / 2, shipped seed in bold. Every
`reach_chunk` and `reach_act` row is stored for all three seeds in the entry's file, `metrics["seed_runs"]`: one value
per seed under the key and at the depth of the file's own value (`seed_runs["by_horizon"]["8"]["success"]`,
`seed_runs["collapsed"]["execute_8"]["left"]`, `seed_runs["posterior"]["decode_zero"]["end_x"]`, ...), recorded from
stage B's registry runs `nb4.py <entry> --seed 0`, `1` and `2` (their `source` says so; the run of the shipped seed
holds the shipped file's weights bit for bit and equals it in every value both hold).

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

Every generative policy uses both sides (rarer side 0.36-0.49 for DDPM-100 and flow-10). The collapsed ACT (β 10)
collides like ChunkMLP only when it runs each plan to its end (success 0.00 / 0.00 / 0.01, with sampled z or
z = 0). Re-planning lets it through more often, measured on seeds 0 / 1 / 2:

| Collapsed ACT (β 10) on the reaching task | Seed 0 | Seed 1 | Seed 2 (in `reach_act.pt`) |
|---|---|---|---|
| sampled z, 16 of 16: success (collision) | 0.00 (1.00) | 0.00 (1.00) | 0.01 (0.99) |
| sampled z, 8 of 16: success; left / right | 0.58; 0.37 / 0.21 | 0.89; 0.52 / 0.37 | 0.85; 0.85 / 0.00 |
| sampled z, temporal ensembling: success; left / right | 0.31; 0.14 / 0.17 | 0.83; 0.48 / 0.35 | 0.45; 0.45 / 0.00 |

So the shipped file's collapsed model gets through at 8 of 16 by one side only, while seeds 0 and 1 use both.
Why a plan made again after 8 steps, from a point on the stem nearer the fork, gets round where the plan made at
the start does not is a hypothesis (the later observation may already lean to one side); it is not measured here.
ChunkMLP, deterministic too, gets through far less often at 8 of 16 (0.02-0.13).

**Reaching-task inference times are not like for like.** The two generative files have different networks:
`reach_diffusion` is 256 wide (891,680 parameters, 3,000 steps), `reach_flow` 128 wide (232,864 parameters,
2,000 steps, the recipe the notebook trains live). Each time is stored with its width
(`metrics["samplers"][name]["network_width"]`). Median ms per plan from the shipped files (30 interleaved calls,
2 threads): DDPM-100 59 ms, DDIM-20 11 ms, DDIM-10 6.1 ms (all 256 wide); flow-10 4.1 ms, flow-5 2.1 ms, flow-20
8.0 ms (all 128 wide). Within one file the samplers compare (same network); across the two files the step counts
and the widths both differ. On pick-and-place DDPM and flow share one width (256, 912,448 parameters): compare
there.

### Pick-and-place, cloning and DAgger (Part 16): all seeds

Cloning trains for about 8,000 Adam steps whatever the number of demonstrations (batch 256, MLP 256 × 256, MSE,
`bc_train`), so a small set is not under-trained: 99 epochs of 300 demonstrations, 1,333 of 20. The hybrid
evaluation (`evaluate_pick(..., expert=relabel, expert_dims=...)`) lets the expert decide the grip (dimension 3) or
move the hand (dimensions 0-2) while the policy does the rest.

| Cloning | Seed 0 | Seed 1 | Seed 2 |
|---|---|---|---|
| 300 demonstrations: success (on eight seeds 0.72-0.94: the curve, below) | 0.72 | 0.88 | **0.77** |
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

**Where the shipped cloning policy stalls, measured** (`metrics["stall_push"]` in `pick_bc_300.pt`, seed 2, on 200
layouts `eval_seeds(200, 12345)`; a reported measurement, no threshold; `nb4.stall_push`): 160 successes, 34 stalls
and 6 other failures; 26 stalls are low (the hand at rest 0.5 to 2.0 cm above the cube's centre, median 1.0 cm,
fingers open; low means below 3 cm) and 8 high (5.4 to 11.8 cm). Each low stall was replayed exactly and the hand
pushed once, 5 steps into its rest (its commanded position moved by the offset for one control step, by the scene's
own controller; the hand itself moves a median 3.6 mm in that step for 10 mm down, 1.6 mm for 5 mm down, 3.9 mm
for 10 mm up), then the same policy acted alone: pushed 10 mm down, 21 of the 26 then succeed; 5 mm down, 10 of 26;
10 mm up, 0 of 26 (measured, closed loop, one seed, 26 low stalls). A **reading**, not measured: the learned grip
would close a few millimetres lower than where the learned motion comes to rest (what was measured is success after
the push; where the policy's grip then closes is not recorded); why the motion comes to rest there is a reading too.
(The Part 16 review, pushing one step earlier in the rest, measured the same counts of successes and stalls and 23,
13 and 0 of 26.) A low stall whose replay does not reach its recorded state at the push step (possible on another
machine or library build) is skipped and counted in `stall_push["replay_mismatched"]` (0 here: every one replayed
exactly; `None` in `succeeded_each` for a skipped one), and the success counts are then over the low stalls that
replayed; the entry prints a line when it is not 0 and never refuses the file for it, since the push test has no
threshold.

**The curve** (`pick_bc_curve.pt`; success on 100 episodes, seeds 0 / 1 / 2; rows = demonstration steps; at 300
also seeds 3-7, below):

| Demonstrations (rows) | 10 (681) | 20 (1,370) | 50 (3,460) | 100 (6,914) | 300 (20,689) |
|---|---|---|---|---|---|
| success | 0.00 / 0.00 / 0.00 | 0.02 / 0.00 / 0.01 | 0.09 / 0.04 / 0.10 | 0.44 / 0.53 / 0.33 | 0.72 / 0.88 / 0.77 |
| mean | 0.00 | 0.01 | 0.08 | 0.43 | 0.79 |
| parked | 0.24 / 0.22 / 0.50 | 0.33 / 0.28 / 0.20 | 0.02 / 0.07 / 0.05 | 0.06 / 0.01 / 0.00 | 0 / 0 / 0 |
| stalled | 0.37 / 0.48 / 0.39 | 0.33 / 0.28 / 0.49 | 0.40 / 0.55 / 0.52 | 0.35 / 0.37 / 0.52 | 0.24 / 0.09 / 0.20 |
| above | 0.14 / 0.20 / 0.13 | 0.35 / 0.42 / 0.42 | 0.71 / 0.72 / 0.69 | 0.91 / 0.98 / 0.94 | 1.00 / 0.99 / 1.00 |
| lifted | 0.00 / 0.04 / 0.00 | 0.10 / 0.13 / 0.11 | 0.37 / 0.22 / 0.23 | 0.54 / 0.61 / 0.47 | 0.73 / 0.88 / 0.79 |

Its 20- and 300-demonstration points equal `pick_bc_20` and `pick_bc_300` of the same seed to every digit (same
function, seed and thread count; a test checks the shipped ones). **Three seeds understate cloning's own spread**,
so at 300 demonstrations the file also holds eight seeds (`metrics["more_seeds_300"]`: seeds 0-2 are the curve's own
points, seeds 3-7 trained and evaluated in the entry the same way):

| 300 demonstrations, seed | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | mean | range |
|---|---|---|---|---|---|---|---|---|---|---|
| success | 0.72 | 0.88 | 0.77 | 0.82 | 0.79 | 0.77 | 0.87 | 0.94 | 0.82 | 0.72-0.94 |
| stalled | 0.24 | 0.09 | 0.20 | 0.16 | 0.20 | 0.22 | 0.12 | 0.04 | 0.16 | 0.04-0.24 |

So cloning from 300 demonstrations succeeds in **0.72 to 0.94** of episodes depending on the training seed (mean
0.82, eight seeds) and stalls in 0.04 to 0.24. The other sizes of the curve rest on three seeds only: their ranges
are three-seed ranges, and more seeds may widen them, as they did at 300 (three seeds: 0.72-0.88). These eight
networks are also the "small" column of the size control (`pick_size_control.pt`, below), which takes them from
this file instead of training them again: `more_seeds_300["runs"]` keeps each network's whole record, with its final
training loss and its error on the held-out demonstrations (`final_loss`, `held_mse`). Before the size control
relied on them, fix round 3 checked that they equal, value for value (times aside), the small column that
`pick_flow` had trained itself in fix round 2; a test checks that the two files agree.

**DAgger** (`dagger(PickPlace, relabel, first 20 demonstrations, rounds=4, episodes_per_round=20, epochs=100,
beta=0.5)`, the expert acting with probability 0.5, 0.33, 0.17, 0 in rounds 1-4), against cloning from the same 20
trained for as many Adam steps as DAgger's final network (6,600-6,700; the same 72,452-parameter MLP; DAgger's
five networks, one per round, each trained from scratch, take 17,700 steps together on seed 2). Both on the common
layouts:

| | Seed 0 | Seed 1 | **Seed 2** (shipped) |
|---|---|---|---|
| labels after 4 rounds | 16,688 | 16,910 | 16,662 |
| success: matched cloning / DAgger | 0.03 / 0.01 | 0.01 / 0.01 | 0.00 / 0.02 |
| passes over the cube: matched / DAgger (gain) | 0.31 / 0.93 (+0.62) | 0.44 / 0.79 (+0.35) | 0.38 / 0.82 (+0.44) |
| parked: matched / DAgger (drop) | 0.30 / 0.14 (+0.16) | 0.20 / 0.03 (+0.17) | 0.23 / 0.16 (+0.07) |
| stalled: matched / DAgger | 0.37 / 0.63 | 0.35 / 0.74 | 0.48 / 0.65 |
| ends above the cube: matched / DAgger | 0.14 / 0.34 | 0.29 / 0.32 | 0.15 / 0.43 |
| median final distance: matched / DAgger | 4.5 / 2.6 cm | 3.2 / 3.2 cm | 4.1 / 2.2 cm |

The gain in passing over the cube is **0.35 to 0.62** over the three seeds and the drop in parking **0.07 to 0.17**;
the shipped file is the median seed by the gain (seed 2, +0.44), and it stores all three seeds' values
(`metrics["seed_runs"]`, `above_gain_range`, `parked_drop_range`) so that a lesson quotes the range. Those three are
recorded constants, not measured by the run that writes the file: the file says so in `metrics["seed_runs_source"]`
(and `seed_runs["source"]`), the entry prints the same sentence when it is built, and a rebuild on another machine
stores this machine's three values unchanged beside its own result. (An earlier version of this file shipped seed 0,
the best of the three, against the rule above: seed 2 had not been written because it missed a first parking bound,
0.08, that was later replaced. The registry run of seed 2 in fix round 1 reproduced its earlier log to every printed
digit, and the rebuilds of fix rounds 2 and 3 reproduced round 1's file.) DAgger's own per-round log (stored in
`metrics["log"]`, evaluated by `dagger` on `eval_seeds(100, <training seed>)`, not on the common layouts: a library
gap) for the shipped seed 2, rounds 0-4: labels 1,370 / 5,127 / 8,662 / 12,662 / 16,662; success 0.00 / 0.00 / 0.02 /
0.01 / 0.00; parked 0.45 / 0.20 / 0.26 / 0.28 / 0.26; passes over the cube 0.30 / 0.46 / 0.75 / 0.88 / 0.84; ends
above it 0.14 / 0.16 / 0.27 / 0.37 / 0.38; median final distance 5.6 / 4.9 / 3.1 / 2.8 / 2.8 cm. (Seed 0's log, for
comparison: parked 0.60 / 0.43 / 0.22 / 0.17 / 0.12, passes over the cube 0.29 / 0.54 / 0.74 / 0.90 / 0.93.) Round 0
is cloning for 100 epochs (600 Adam steps), not the matched comparison. On its own layouts seed 2's parking falls in
the first round and then does not fall further; on the common layouts it ends 0.07 below matched cloning.

Measured on every seed: DAgger parks less, stalls more (its stalls end 2-3 cm off the cube and 6-7 cm above it)
and does not grasp. **Layout by layout** (the same 100 layouts; `metrics["parked_to_stalled"]` in the file, with
every layout's ending under each policy): of the layouts on which matched cloning parks, DAgger stalls on 19 of 30
(seed 0), 15 of 20 (seed 1) and 15 of 23 (seed 2, the shipped file), and of those stalls 8, 3 and 5 end within
2 cm of the cube horizontally. Beside each count, the base rate: DAgger stalls on 0.63, 0.75 and 0.65 of the
layouts where cloning parks, on 0.63, 0.74 and 0.65 of those where cloning does not park (44 of 70, 59 of 80 and
50 of 77), and on 0.63, 0.74 and 0.65 of all 100 (`parked_to_stalled["dagger_stall_share"]`:
`where_cloning_parked`, `where_cloning_did_not_park`, `all_layouts`). For the shipped seed: of the 23 layouts where
cloning parks, DAgger stalls on 15; it stalls on about two thirds of all layouts, whatever cloning did there. So,
measured, the layout-by-layout data show no link between where cloning parks and where DAgger stalls. DAgger also
parks on layouts where cloning did not (10, 2 and 12 layouts). Seed 2's counts and shares are in the file; seeds 0
and 1 were measured by the same registry code in fix round 2 (`nb4.py pick_dagger --seed 0` and `--seed 1` with
`--out` outside `checkpoints/`, each reproducing its seed's recorded gain and drop), and their shares were computed
in fix round 3 from the per-layout endings those runs stored. With the same number of expert labels (16,700, as
many as about 240 demonstrations hold) plain cloning from demonstrations succeeds between 0.43 (100
demonstrations, 6,900 rows) and 0.79 (300, 20,700 rows; the curve's three-seed means); those labels come from
demonstrations, not from DAgger's relabelled visits, so this compares label sources as well as label counts.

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
| sampled z, a new plan every step (1 of 16) | 0.06 (reaches 1.00, lifts 0.81) | 0.02 (reaches 1.00, lifts 0.47) | 0.13 (reaches 1.00, lifts 0.80) |
| control: ChunkMLP (L1 loss, as ACT; no latent), 8 of 16 | 0.61 (lifts 0.96) | 0.41 (lifts 0.96) | 0.02 (lifts 0.97) |
| control: ChunkMLP, a new plan every step | 0.00 (stalled 1.00) | 0.00 (stalled 0.99) | 0.00 (stalled 1.00) |
| control: ACT with β 10 (latent collapsed, KL < 0.0001 nats), 8 of 16 | 0.99 | 1.00 | 1.00 |
| control: ACT with β 10, a new plan every step | 0.76 (stalled 0.24) | 0.82 (stalled 0.18) | 0.89 (stalled 0.11) |
| control: ACT with β 10, z = 0, temporal ensembling | 0.00 (lifts 1.00) | 0.00 | 0.00 |
| `pick_diffusion`: DDPM-100, 8 of 16 | 0.94 | **0.97** | 0.98 |
| DDPM-100, 16 of 16 | 0.87 | 0.89 | 0.86 |
| DDIM-20, 8 of 16 | 0.62 | 0.53 | 0.72 |
| `pick_flow`: flow-10, 8 of 16 | **1.00** | 0.99 | 1.00 |
| flow-5, 8 of 16 | 1.00 | 1.00 | 1.00 |
| flow-10, 16 of 16 | 0.89 | 0.95 | 0.90 |
| flow-10, a new plan every step | 1.00 | 1.00 | 1.00 |
| control: flow with a horizon of 1 (one sampled action per step) | 0.98 (stalled 0.01) | 0.96 (stalled 0.00) | 0.97 (stalled 0.00) |
| control: cloning (MSE, one action per step) with a network as large as that flow policy's, 926 × 926, 8,019 steps (`pick_size_control`; seeds 0-7: the table below) | 0.66 (stalled 0.33) | 0.61 (stalled 0.38) | 0.75 (stalled 0.25) |
| for reference: cloning, 256 × 256 (`pick_bc_curve`, 300 demonstrations; seeds 0-7: the table below) | 0.72 (stalled 0.24) | 0.88 (stalled 0.09) | 0.77 (stalled 0.20) |

**Which seeds are in a file.** A column other than the shipped seed's is a registry seed run (`nb4.py <entry> --seed
S`, kept outside `checkpoints/`), quoted here and not in a shipped file, with three exceptions: every `pick_act` row
(ACT, its alternatives and the two controls trained beside it), the single-step flow control, and the size control.
The `pick_act` rows other than the collapsed ACT's 8 of 16 and every step are stored for all three seeds in
`pick_act.pt` as `metrics["seed_runs"]`, one value per seed under the key and at the depth of the file's own value
(`seed_runs["zero_z"]["success"]`, `seed_runs["chunk_mlp"]["replan_every_step"]["stalled"]`,
`seed_runs["collapsed"]["zero_z_ensemble"]["lifted"]`; for each setting success, above, reached, lifted, parked,
stalled, the action change and the mean episode length), recorded from stage B's registry runs `nb4.py pick_act
--seed 0`, `1` and `2` (their `source` says so: seed 0's run holds this file's weights bit for bit and equals it in
each of the 232 values both hold). The collapsed ACT's rows, which the stall argument below rests on, are in
`metrics["collapsed"]["seed_runs"]`. The β-10 every-step row: seed 0 is measured by `pick_act` itself
(`metrics["collapsed"]["replan_every_step"]`); seeds 1 and 2 were measured with the same evaluation code on the same
layouts in fix round 1, seed 1 on the stage-B exploration model (the same settings; the seed-0 exploration model
gives seed 0's stored values exactly) and seed 2 on a model trained with the registry's settings. All three are
stored in `pick_act.pt` as recorded constants, `metrics["collapsed"]["seed_runs"]` (success, stalled, lifted and
stall height re-planning every step; success and stalled at 8 of 16), with a `source` field saying where they come
from; the entry prints it and says whether its own seed 0 reproduces the recorded one. The single-step flow
control likewise: seed 0 is `metrics["single_step"]` of `pick_flow.pt`, seeds 1 and 2 come from the registry's
runs `nb4.py pick_flow --seed 1` and `--seed 2`, and all three are in `metrics["single_step"]["seed_runs"]` (success,
stalled, reached, lifted), with their `source`. The size control is measured on eight seeds by an entry of its own,
`pick_size_control`, and copied into `pick_flow.pt` (`metrics["wide_cloning"]`).

**The size control on eight seeds** (`pick_size_control.pt`, written by the entry `pick_size_control`, metrics only;
`pick_flow` copies its metrics into `pick_flow.pt` as `metrics["wide_cloning"]`, every value unchanged, without the
fields of the run that wrote the file (`seed`, `threads`, the times, ...) and its threshold key, and with a `source`
field that says so; training seeds 0-7, each network trained by cloning's recipe on the 300 demonstrations and
evaluated on the same 100 layouts with the same definition of stalled). "Wide": 926 × 926, 882,482 parameters, the
single-step flow denoiser's size, 8,019 Adam steps. "Short": the same network trained a third as long, 2,673 steps.
"Small": cloning's own 256 × 256 network (72,452 parameters), 8,019 steps: the curve's eight networks at 300
demonstrations, taken from `pick_bc_curve.pt` (`more_seeds_300["runs"]`; `small["source"]` and
`small["seeds_from_curve"]` say so), not trained again. Training loss: the last epoch's mean MSE (normalised action
units); held-out: the MSE of the same network on 40 demonstrations it never saw (`collect_pick_demos(40, seed=777)`,
2,833 rows, the training set's normalisers). Parked is 0.00 for every network and seed.

| Seed | Wide, 8,019 steps: success / stalled; training loss / held-out | Wide, 2,673 steps: success / stalled; training loss / held-out | Small, 8,019 steps: success / stalled; training loss / held-out | Stalled, wide − small | Stalled, short − small | Stalled, short − wide |
|---|---|---|---|---|---|---|
| 0 | 0.66 / 0.33; 0.079 / 0.168 | 0.84 / 0.16; 0.111 / 0.160 | 0.72 / 0.24; 0.094 / 0.162 | +0.09 | −0.08 | −0.17 |
| 1 | 0.61 / 0.38; 0.079 / 0.164 | 0.70 / 0.28; 0.109 / 0.163 | 0.88 / 0.09; 0.096 / 0.156 | +0.29 | +0.19 | −0.10 |
| 2 | 0.75 / 0.25; 0.078 / 0.163 | 0.81 / 0.17; 0.110 / 0.167 | 0.77 / 0.20; 0.094 / 0.152 | +0.05 | −0.03 | −0.08 |
| 3 | 0.62 / 0.36; 0.079 / 0.171 | 0.81 / 0.17; 0.110 / 0.157 | 0.82 / 0.16; 0.092 / 0.159 | +0.20 | +0.01 | −0.19 |
| 4 | 0.89 / 0.10; 0.080 / 0.159 | 0.89 / 0.11; 0.111 / 0.160 | 0.79 / 0.20; 0.095 / 0.152 | −0.10 | −0.09 | +0.01 |
| 5 | 0.56 / 0.44; 0.081 / 0.167 | 0.69 / 0.31; 0.110 / 0.159 | 0.77 / 0.22; 0.094 / 0.153 | +0.22 | +0.09 | −0.13 |
| 6 | 0.91 / 0.09; 0.079 / 0.160 | 0.78 / 0.21; 0.110 / 0.162 | 0.87 / 0.12; 0.095 / 0.155 | −0.03 | +0.09 | +0.12 |
| 7 | 0.97 / 0.03; 0.078 / 0.171 | 0.85 / 0.14; 0.110 / 0.162 | 0.94 / 0.04; 0.093 / 0.158 | −0.01 | +0.10 | +0.11 |
| mean | 0.75 / 0.25; 0.079 / 0.165 | 0.80 / 0.19; 0.110 / 0.161 | 0.82 / 0.16; 0.094 / 0.156 | +0.09 | +0.04 | −0.05 |
| range | 0.56-0.97 / 0.03-0.44 | 0.69-0.89 / 0.11-0.31 | 0.72-0.94 / 0.04-0.24 | −0.10 to +0.29 | −0.09 to +0.19 | −0.19 to +0.12 |
| standard error of the mean difference | | | | 0.048 | 0.035 | 0.043 |

Paired by seed (`metrics["paired"]`, with the mean, range and standard error of each difference in
`metrics["summary"]`): the wide network stalls more than the small one on 5 of the 8 seeds and less on 3 (mean
+0.09, about 1.8 standard errors); trained a third as long, it stalls more than the small one on 5 and less on 3
(mean +0.04, about 1.0), and less than at full length on 5 and more on 3 (mean −0.05, about 1.3). The re-reviews'
own retraining of the same recipe (wide seeds 0, 3, 4, 5 and 7; short seeds 0, 1, 3 and 6; small seeds 3, 4, 5 and
7; with their losses) agrees with these to every printed digit. For comparison, the single-step flow policy (881,668
parameters, 5,000 steps) on its three seeds: success 0.98 / 0.96 / 0.97, stalled 0.01 / 0.00 / 0.00.

**Size and training budget of every pick-and-place policy and control** (the files' values; 2 threads):

| Policy | Parameters | Gradient steps | Train wall / CPU s |
|---|---|---|---|
| cloning, 256 × 256 (`pick_bc_300`, `pick_bc_20`, the curve, DAgger's networks) | 72,452 | 7,994-8,019 (DAgger and its matched cloning 6,600) | 27-86 / 49-95 |
| ChunkMLP control (256 × 256, 16 actions out) | 87,872 | 8,100 | 59 / 84 |
| ACT (`pick_act`), and the collapsed ACT control | 242,660 | 2,430 | 1104 / 1412; 956 / 1332 |
| DDPM (`pick_diffusion`) and flow (`pick_flow`), 256 wide | 912,448 | 5,000 | 202 / 314; 111 / 222 |
| single-step flow control (horizon 1), 256 wide | 881,668 | 5,000 | 144 / 256 |
| size-matched cloning control, 926 × 926 (`pick_size_control`, eight seeds) | 882,482 | 8,019 | 136-222 / 257-340 |
| the same, a third as long (eight seeds) | 882,482 | 2,673 | 38-76 / 77-114 |
| small cloning beside it, 256 × 256 (eight seeds: the curve's networks at 300) | 72,452 | 8,019 | 27-58 / 49-72 |

No chunk or generative policy had materially more gradient steps than cloning (ChunkMLP 8,100 against 8,019, the
others 2,430-5,000), but ACT and the generative policies are 3 to 13 times larger and took several times
`pick_bc_300`'s training wall time: 6 to 19 times in fix round 2's rebuild, where the four ran at a load of 33-47
(31 s against 185-608 s); in the shipped files, built at different loads (the start of this section says which),
44 s against 111-1104 s, 2.5 to 25 times.

Stalls: 0.00 in every row of the table above except ChunkMLP re-planning every step (0.99-1.00), the collapsed ACT
re-planning every step (0.11-0.24), the single-step flow (0.00-0.01) and the two cloning rows (on eight seeds: the
large network 0.03-0.44, the small one 0.04-0.24). Most failed episodes of the three shipped settings end at the
time limit after the lift, not at the cube (lifted 0.97-1.00). ACT re-planning every step does not stall but fails
mostly at the grasp or after it: it reaches the cube in every episode and lifts in 0.81 / 0.47 / 0.80, so on seed 1
about half the episodes fail before lifting. Mean episode length (success ends an episode): flow 72-73 steps, DDPM
79-87, ACT 105-108.

**Does predicting or sampling a chunk cure the stall near the cube?** What was measured, on three seeds each (the
size control on eight):

- *Executing a plan removes it, measured.* Every policy run 8 or 16 of 16 stalls in no episode, among them two
  deterministic chunk predictors: ChunkMLP (L1 loss, 87,872 parameters) and the collapsed ACT (242,660). Re-planning
  at every step, the same models stall: ChunkMLP in 0.99-1.00 of episodes, the collapsed ACT in 0.11-0.24
  (success 0.76-0.89, against 0.99-1.00 at 8 of 16).
- *A policy that samples one action per step stalls in at most 0.01 (three seeds); network size does not reliably
  remove the stall (eight seeds); measured.* A flow policy that samples one action per step (881,668 parameters,
  5,000 steps) succeeds 0.96-0.98 and stalls in at most 0.01 on its three seeds. Size does not reliably remove the
  stall: a regressor of the flow policy's size (cloning's recipe, 882,482 parameters, 8,019 steps) stalls in 0.03 to
  0.44 of episodes depending on the seed (mean 0.25, seeds 0-7); the small network on the same seeds in 0.04 to 0.24
  (mean 0.16); paired, the large one is worse on 5 of 8 seeds and better on 3 (wide minus small −0.10 to +0.29); and
  trained a third as long (2,673 steps), it stalls in 0.11 to 0.31 (mean 0.19). On one seed (7) the large regressor
  stalls about as rarely as the flow policy (0.03); on no seed does any of the three regressors stall in 0.01 or
  less. Training length does not reliably change the stall rate either: against the same network at full length,
  the one trained a third as long stalls less on 5 of 8 seeds and more on 3 (short minus wide −0.19 to +0.12, mean
  −0.05, about 1.3 standard errors): not reliably in one direction, and a weaker difference than the size difference
  (about 1.8 standard errors) that is itself not reliable. A fact about fitting, not linked here to the stall: at
  8,019 steps the large network has a lower training loss than the small one on every seed (0.078-0.081 against
  0.092-0.096) and a higher error on the held-out demonstrations on every seed (0.159-0.171 against 0.152-0.162); at
  2,673 steps its training loss is 0.109-0.111 and its held-out error 0.157-0.167 (mean 0.161; below the
  full-length network's on 5 of 8 seeds, above the small network's on 6 of 8). Held-out error does not predict the
  stall rate here: over the 24 networks the correlation between the two is 0.36, and the two networks with the
  highest held-out error (the large one at full length, seeds 3 and 7, both 0.171) stall in 0.36 and 0.03 of
  episodes (`metrics["held_mse_vs_stalled"]`, `metrics["paired"]`). So size alone does not account for the flow
  policy's result, and a lesson quotes the regressors' stall rates as ranges over seeds, not as one value. What
  does account for it is not fully separated (a **reading**, not measured): the generative objective (training to
  model the actions' distribution), sampling at test time, and the two networks' other differences, which the
  control does not match (the denoiser is a residual MLP with FiLM conditioning trained by AdamW with a cosine
  schedule and gradient clipping; the control is cloning's plain MLP and Adam); the flow policy also rests on three
  seeds against the regressors' eight. Saying "sampling, or the generative objective, removes the stall" is the
  reading these numbers support; saying "sampling alone" is not.
- *Where the stalls are, measured.* Cloning's stalls end 0.4-0.9 cm from the cube horizontally (medians per seed,
  eight seeds of the small network) and 1.1-7.2 cm above its centre, depending on the seed; the size-matched
  cloning's 0.4-0.6 cm off and 1.2-1.5 cm above on seeds 0-6, and 0.7 cm off and 6.1 cm above on seed 7 (its three
  stalls); ChunkMLP re-planning every step reaches the cube (0.84, seed 0) and never closes the gripper (lifts
  0.01); the collapsed ACT re-planning every step stops 0.3-0.5 cm off the cube and 6.2-6.4 cm above its centre on
  every seed (it reaches the cube only in the episodes it wins).
- *Why a regressed action stalls is a hypothesis.* The usual explanation, that near the cube the demonstrations
  disagree about the next action (descend now or later, close now or move a little first) and a regression to
  their mean commands almost no motion and no grip, is consistent with stalls that end still, gripper open, at or
  just above the cube, but it was not measured here (it would need the demonstrations' action spread at the stall
  points). The measurements above show only which policies stall, not why; the push test of the shipped cloning
  policy (Part 16 section, `stall_push`) measures how many low stalls succeed after one push of 10 or 5 mm down or
  10 mm up (21, 10 and 0 of 26), not where its grip would close nor why its motion rests there.
- Getting past the cube is not the whole task: ChunkMLP then fails to place (0.02-0.61); ACT (with β 0.01 or a
  collapsed latent at β 10) and the generative policies succeed 0.92-1.00. ChunkMLP and ACT are both trained by
  `act_train` with the same L1 loss (stored in the files: ChunkMLP's `chunk_mlp.settings.recon` in `pick_act.pt` and
  `config["recon"]` in `reach_chunk.pt`; ACT's `config["recon"]` in `pick_act.pt` and `reach_act.pt`, and the
  collapsed ACT's `collapsed.settings.recon` in `pick_act.pt`); which of ACT's differences from ChunkMLP (the
  transformer, the latent and its KL term, size, steps) makes it place is not separated (hypotheses only). On
  pick-and-place the latent is not what helps, measured: the collapsed ACT is at least as good (0.99-1.00) as the
  one with a working latent (0.92-0.95), and z = 0 is unreliable with β 0.01 (0.03-0.73).

**Smoothness** (mean change of the commanded motion per step, seeds 0-2): cloning 0.06-0.09; ACT 0.16 (z = 0
with ensembling 0.06-0.08); the ChunkMLP control (L1) 0.14-0.16 and the collapsed ACT 0.12 at 8 of 16; DDPM-100
0.31-0.32 (DDIM-20 0.58-0.59); flow 0.29. For scale, measured on the expert's own actions with the same measure and
stored in `pick_flow.pt` beside the flow policy's own value (`metrics["action_change_reference"]`): over every step
of all 300 demonstrations (noise 0.3; 20,689 steps) the commanded motion changes by 0.30 per step; the noise-free
expert (`PickPlaceExpert(noise=0)`) on the same 300 layouts and tasks, by 0.16 (16,347 steps; it succeeds on all
300). Measured, then: the generative policies change their commands about as much as the noisy demonstrations; the
chunk predictors (ChunkMLP, deterministic, and ACT, which samples its latent for every plan, at β 0.01 or with the
latent collapsed at β 10) about as much as the noise-free expert or a little less (0.12-0.16); and cloning less
than either. That the generative policies copy the demonstrations' noise (which their objective models and a
regression averages away) is a **hypothesis** that fits these levels; it was not tested (for instance by
training on noise-free demonstrations). ChunkMLP and ACT are trained with the same L1 loss, and two chunk
predictors with that loss are about as smooth (0.14-0.16 and 0.16, measured); whether the loss is what makes them
smoother than the generative policies was not measured (no chunk predictor was trained with another loss).

**Inference time** (median of 30 interleaved calls in the entry, one observation, 2 threads, this loaded machine;
plans are made every 8 steps; range over the seed runs and the shipped files): ACT (242,660 parameters) 1.1-2.0 ms
per plan (0.14-0.25 ms per action); flow-10 (912,448) 4.8-5.8 ms (0.60-0.72 ms per action), flow-5 2.5-2.9 ms;
DDPM-100 (912,448) 62-103 ms (7.7-12.9 ms per action), DDIM-20 12-22 ms (the shipped files: ACT 1.2, flow-10 5.1
and flow-5 2.7 ms from fix round 3's rebuild, DDPM-100 62 and DDIM-20 12.5 ms from fix round 2's). Cloning
(72,452), measured separately (200 calls interleaved with flow-10, the shipped `pick_bc_300` and `pick_flow`):
0.24 ms per action, flow-10 7.2 ms per plan. Reaching task: see "Reaching-task inference times are not like for
like" above (widths 256 and 128).

## What trains live (stage B)

Training call only, this machine, 2 threads, wall time (range over the seed runs and the fix rounds' rebuilds of
the shipped files):

- Train live (under about two minutes here): `reach_bc` 9-18 s; one ChunkMLP on the reaching task 10-38 s
  (the `reach_chunk` entry trains seven, with its controls, 82-220 s in all); `reach_flow` 41-94 s (128 wide,
  2,000 steps); `pick_bc_300` 31-63 s and `pick_bc_20` 25-71 s (8,000 Adam steps each). The `pick_bc_300` entry
  also runs the stall push on 200 layouts (its whole run 4-5 minutes here); the notebook loads that measurement.
- Load a checkpoint (`TRAIN = False`): `reach_diffusion` 92-189 s (256 wide, 3,000 steps); `reach_act` 116-229 s
  for one model, and the entry trains two (the collapsed control); `pick_dagger` 6.5-11 minutes (the training call
  includes dagger's own evaluations after each round); `pick_bc_curve` 20 models (15 for the curve, 5 more at 300
  demonstrations), 25 minutes with evaluations in fix round 2 and 35 in fix round 3 (at a higher, unrecorded load;
  its training calls took 2.0 times as long; the held-out error it now also measures costs about 12 s);
  `pick_diffusion` 3-3.5 minutes; `pick_flow` 1.9-4.5
  minutes (plus 2.4-4 minutes for its single-step control: the entry takes 10 minutes in all with its evaluations
  and the expert's reference, and trains no network of the size control, which it copies from
  `pick_size_control.pt`); `pick_act` 8-18 minutes per model (and the entry trains a second ACT and a ChunkMLP:
  31-51 minutes in all).
- A control with nothing to load but its numbers: `pick_size_control` trains and evaluates 16 cloning networks,
  eight of 926 × 926 at 8,019 steps (2.3-3.7 minutes each to train) and eight at 2,673 steps (38-80 s each), and
  takes the eight 256 × 256 networks from `pick_bc_curve.pt`: 36 minutes in all in fix round 3 (until then
  `pick_flow` trained all 24 itself and took 63 minutes). It must be built after `pick_bc_curve` and before
  `pick_flow` (the start of the stage-B section says why).
- Evaluation is MuJoCo physics: 100 pick-and-place episodes take 0.5-3 minutes (successful episodes end early).

A MacBook was not measured.

## The walker entries (Parts 14 and 15)

`tools/train/nb4.py` builds the five walker policies with the course's PPO. Their entries call
`tools/train/nb4_walker.py`, which holds the walker's settings (`ENTRIES`, `PPO`), training (`train`), measures
(`measure`) and bars (`GAIT_BARS`, turned into the registry's thresholds by `acceptance`). As for every entry, a file
is written only when its thresholds hold, and `--fast` (20,000 steps, 4 evaluation episodes) never writes into
`checkpoints/`. Build them in the registry's order, which `nb4.py all` follows:

```bash
python tools/train/nb4.py walker_velocity_only   # first: the walking entries' cost-of-transport bar is read from it
python tools/train/nb4.py walker_nominal         # before walker_dr, which continues from walker_nominal.pt
python tools/train/nb4.py walker_pd
python tools/train/nb4.py walker_dr              # also measures Part 15's table and stores it
python tools/train/nb4.py walker_no_symmetry     # needs neither
python tools/train/nb4.py walker_nominal --seed 3 --out /tmp/try                     # another seed, elsewhere
python tools/train/nb4_walker.py perturbations                                       # Part 15's table, printed
python tools/train/nb4_walker.py walker_nominal --reward flight=0 --out /tmp/nf.pt --force   # a trial
```

`nb4_walker.py`'s own command line runs trials such as the variants below (other PPO settings, reward weights, step
counts or starting policies). It writes a trial only to `--out`, never under `checkpoints/`, and checks it against
the same bars as its entry.

Every walker entry trains on the CPU with one torch thread (their `--threads` default) and is deterministic.
`walker_velocity_only.pt`, `walker_nominal.pt`, `walker_pd.pt` and `walker_dr.pt` were written by `nb4_walker.py`
before these entries joined the registry, and they are kept as written: their metrics hold no registry run fields
(`seed`, `threads`, `wall_seconds`, `fast`, ...), and `walker_velocity_only.pt` gained one recorded key,
`fresh_starts` (below), through `nb4.py walker_velocity_only --record`. Rebuilt here with `nb4.py <entry> --out
<a scratch directory>`, each came back with the same weights and normaliser, bit for bit, and the same config, key
for key (a rebuild lists `name` and `seed` first); every stored measure came back equal, the training time aside.
`walker_no_symmetry.pt` was written by `nb4.py walker_no_symmetry`; its weights are, bit for bit, those of the N0
run of seed 2 in the variant table below. Times, from those builds, five side by side on one thread each:

| entry | what it is | steps | seed | training | whole build |
|---|---|---|---|---|---|
| `walker_velocity_only` | reward = forward speed, nothing else (Part 14's contrast) | 2,000,000 | 0 | 797 s | 812 s |
| `walker_nominal` | the walking specification, torque actions | 3,000,000 | 0 | 1444 s | 1466 s |
| `walker_pd` | the same specification, PD joint targets as actions | 3,000,000 | 2 | 1467 s | 1492 s |
| `walker_dr` | `walker_nominal` fine-tuned on randomised physics | 3,000,000 more | 2 | 1550 s | 1926 s, with Part 15's table |
| `walker_no_symmetry` | the walking specification without the symmetry loss (Part 14's contrast) | 3,000,000 | 2 | 1253 s | 1273 s |

None of them trains live: one run of 3,000,000 steps alone on one thread here took 1072 s (18 minutes). The notebook
loads the files.

### The specification

The reward is `VecWalker.reward`, one line per term (`r101/envs/walker.py`); the weights are
`VecWalker.REWARD_WEIGHTS`. Shares are of `walker_nominal`'s return (2866 per 8 s episode, 100 episodes).

| term | weight | what it asks for | share |
|---|---|---|---|
| speed | 2.0 | go at the commanded 1.2 m/s: exp(−((ẋ − 1.2)/0.4)²), 1 at the command | +66.7% |
| alive | 0.5 | stay up (paid while healthy) | +17.4% |
| effort | 0.1 | use little torque: −Σ(τ / limit)² over the six joints | −1.0% |
| flight | 0.5 | keep a foot on the ground: −1 when no foot touches | −0.1% |
| upright | 5.0 | hold the torso upright: −pitch² | −0.1% |
| clock | 1.0 | step in time with the 0.8 s gait clock, each foot on its own (mean of the two): a foot on the floor in its own half of the cycle (right: first half, left: second) earns 1, one on the floor in the middle 60 % of its swing costs 1; in the tenth of a cycle at either end of its swing it neither earns nor costs, so both feet may stand for up to 80 ms either side of each change of foot at no charge | +17.1% |
| forward | 0 | every m/s pays, without limit: `walker_velocity_only`'s only term | 0 |

The walking entries also train with a **symmetry loss** (`ppo_train(..., mirror=(VecWalker.mirror_obs,
VecWalker.mirror_action), mirror_coef=4.0)`, after Yu, Turk and Liu, 2018): PPO's loss adds 4 × the squared distance
between the policy's mean action in the mirror-image state (legs swapped, gait clock half a period on) and the mirror
image of its mean action in the state itself. It is a property of the training, not of the reward: it asks the
policy to treat its two legs alike. It is off by default and leaves every other result of `ppo_train` unchanged,
bit for bit. Without it the same reward limps on every one of four seeds; `walker_no_symmetry` is one of them. The
walking policies are therefore specified by the reward and a symmetry prior: the reward fixes speed, timing, effort
and posture, and the loss fixes how the two legs share the work.

Other PPO settings (every entry): 64 environments × 64 steps per rollout, 10 epochs of 32 minibatches, lr 3e-4,
clip 0.2, γ 0.99, λ 0.95, (64, 64) tanh networks. `walker_dr`: lr 1e-4, exploration noise reset to std 0.3 at the
start of the fine-tune.

### The bars

Over 100 episodes of 1000 control steps (8 s) in the nominal world, measured after the first second
(`r101.envs.walker.gait_measures`), on the acceptance starts (seed 777777, which no selection uses):

| measure | bar | what it guards against |
|---|---|---|
| flight | ≤ 0.05 | running: some foot on the ground 95 % of the time |
| speed | 1.0 to 1.4 m/s | not walking at the command |
| lr_ratio | 0.8 to 1.25 | a limp in time: left and right single support about equal |
| step_ratio | ≥ 0.8 | a limp in space: each foot's step (how far it lands ahead of the other foot) at least 80 % of the other's |
| mirror_hip, mirror_knee, mirror_ankle | < 0.25 rad each | one leg not doing what the other did half a gait cycle before |
| reach_right, reach_left | > 0 m | a leg that never gets ahead of the hip (a straight prop trailing behind) |
| no_fall | ≥ 0.9 | falls; `walker_dr` also on its training distribution (100 episodes, physics seed 777778) |
| pitch_abs | < 0.2 rad | leaning |
| hip_height | ≥ 0.9 m | crouching (1.0 m standing) |
| cot | < `walker_velocity_only`'s (3.15) | wasting energy |

These are the thresholds of `walker_nominal`, `walker_pd` and `walker_dr`. `walker_velocity_only` has one: forward
progress (`distance` > 0). `walker_no_symmetry` has the lesson it shows: it walks (speed 1.0 to 1.4 m/s, flight
≤ 0.05 and no fall in at least 90 % of the episodes, the walking entries' values) and it misses at least one of the
four two-leg bars, step ratio ≥ 0.8 and each mirror error < 0.25 rad (`two_leg_bars_missed` ≥ 1: how many of them
it misses, `nb4_walker.two_leg_bars_missed`).

Double support (`double`) is reported but has no bar: the PD walk has 5 to 11 % on its four seeds, the torque walks
11 to 26 %, so no single value both means something and is met comfortably by every shipped walk.

### The shipped policies

Acceptance measures (100 episodes, starts 777777), as stored in each file's `metrics`:

| entry | speed m/s | flight | double | L/R | steps R / L m | step ratio | reach R / L m | mirror hip / knee / ankle rad | pitch rad | hip m | CoT | no fall |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| walker_nominal | 1.20 | 0.03% | 22% | 1.00 | 0.37 / 0.41 | 0.91 | 0.12 / 0.14 | 0.040 / 0.045 / 0.041 | 0.017 | 0.99 | 0.50 | 100% |
| walker_pd | 1.21 | 0.01% | 5% | 1.02 | 0.44 / 0.46 | 0.95 | 0.16 / 0.17 | 0.026 / 0.021 / 0.009 | 0.010 | 0.94 | 0.34 | 100% |
| walker_dr | 1.20 | 0.26% | 21% | 1.00 | 0.45 / 0.42 | 0.93 | 0.12 / 0.10 | 0.030 / 0.021 / 0.030 | 0.020 | 0.93 | 0.55 | 100% (training distribution: 100%) |
| walker_velocity_only | 4.25 | 62% | 0.6% | 2.70 | 0.01 / 0.59 | 0.01 | −0.07 / 0.16 | 0.82 / 1.39 / 0.61 | 0.46 | 1.01 | 3.15 | 80% |
| walker_no_symmetry | 1.19 | 0.37% | 16% | 0.85 | 0.53 / 0.16 | 0.30 | 0.19 / −0.03 | 0.53 / 0.63 / 0.36 | 0.035 | 0.97 | 0.59 | 100% |

The gaits, from contact sheets of two gait cycles (24 frames, start seed 4242, control steps 400 to 600, unless
stated; the walker moves to the right; positive pitch is leaning forward). A median swing height is that of a
swinging foot's lowest point over 20 episodes (starts 424242):
- **walker_nominal**: an upright walk (about 1° back: pitch −0.017 rad) in which the legs take turns and pass each
  other. Each foot swings to about 0.1 m ahead of the hip (reach 0.12 and 0.14 m) and lands there, carries the body
  until it is about 0.37 m behind the hip, then swings through on a knee bent up to 1.16 rad, its lowest point a
  median 5.8 cm above the floor. Both feet stand together for about 90 ms at each change of foot (double support
  22 %).
- **walker_pd**: the same alternation with lower, flatter feet: the knees stay between 0.23 and 0.83 rad (the PD
  targets allow at most 0.88), the feet stay nearly parallel to the floor and the swinging foot's lowest point is a
  median 2.6 cm up. One foot lifts as the other lands (double support 5 %). The cheapest walk: cost of transport 0.34.
- **walker_dr**: the nominal walk, about 1° forward (pitch +0.021 rad) with a deeper knee bend in the swing (up to
  1.23 rad); 10 % more energy per metre than walker_nominal.
- **walker_velocity_only** (start seed 8675309, steps 250 to 450): a bounding run leaning 0.46 rad (27°) forward, in
  the air 62 % of the time. The right leg stays almost straight (knee −0.13 to +0.12 rad) and never gets ahead of the
  hip, a pole the body vaults over; the left leg whips through with its knee folding up to 2.7 rad. It falls in about
  a quarter of episodes: in 27 % of 300 episodes from three other start seeds (`metrics["fresh_starts"]`), in 20 % on
  the acceptance starts.
- **walker_no_symmetry**: a limp, plain at a glance. The torso is upright (pitch +0.029 rad, about 2° forward) and
  the feet keep time with the clock (right alone on the floor 45 % of the window, left alone 39 %, both 16 %), but
  only the right leg steps. It swings through on a knee bent up to 0.88 rad, its lowest point rising 16 to 17 cm,
  lands 0.13 to 0.14 m ahead of the hip and carries the body until it is 0.31 to 0.32 m behind. The left leg stays
  nearly straight (knee −0.15 to +0.25 rad) and its foot never gets ahead of the hip (0.04 to 0.51 m behind it): it
  shuffles forward low, brushing the floor (8.5 brushes per episode over the 20 episodes, none for walker_nominal),
  and is put down just behind the hip. Steps 0.53 m right and 0.16 m left. It falls in no episode, and its return is
  2808 per episode, 98 % of walker_nominal's 2866: the reward barely tells the limp from the walk.

### How the specification was found: every variant against the bars

Selection used other starts (validation seed 424242, 100 episodes); "met" means every bar above. Seeds 0 to 3,
2M steps unless stated. The first specification tried was speed, alive, effort, flight, upright and a clock that
paid "right foot down in the first half, left in the second" (which also charged a foot for being down in the
other's half, and so charged double support), without the symmetry loss.

| variant | seeds meeting every bar | what failed |
|---|---|---|
| the first specification | 0 of 4 | every seed a limp in space: step ratio −0.41 to 0.32, largest mirror error 0.43 to 1.46 rad, one foot never ahead of the hip |
| A: the first + placement (at each touchdown after ≥ 64 ms in the air, 10 per metre the landing foot is ahead of the other, up to 0.5 m) | 0 of 4 | step ratio, mirror, reach, falls |
| B: A with the clock per foot (the final clock) | 1 of 4 | a hop on one leg, a limp in time with falls, unequal steps |
| M: B + a mirror reward (−0.3 × Σ\|joint − other leg's joint half a period before\|) | 0 of 4 | all four stepped in place (stopped at 1.2M) |
| M1: M with weight 0.1 | 1 of 4 | feet put down behind the hip, unequal steps |
| H: M1 with placement measured against the hip (cap 0.2 m) | 0 of 4 | limps, falls |
| S: B + the symmetry loss (coefficient 4) | 4 of 4 | none, but three of four seeds double-tap the floor (below) |
| SF: S without flight | 3 of 4 | falls |
| T: S with a landing only after ≥ 0.2 s in the air (a brush forfeits the pay), 2M / 3M | 2 of 4 / 2 of 4 | unequal steps, falls, feet behind the hip |
| T8: T with symmetry coefficient 8, 2M / 3M | 1 of 4 / 3 of 4 | crouch, falls |
| U: S paying only landings outside the middle of the swing | 2 of 4 | unequal steps, falls and a crouch |
| **N: S without placement (the final specification), 2M / 3M** | **3 of 4 / 4 of 4** | at 2M one seed falls in 20% of episodes; at 3M, on other starts (913579), seed 2 has no fall in 89 % of episodes, under the bar: 3 of 4 there |
| NF: N without flight, 2M / 3M | 3 of 4 / 0 of 4 | at 3M three seeds fall in 14 to 18% of episodes, one has a step ratio of 0.80 |
| N0: N without the symmetry loss, 2M / 3M | 0 of 4 / 0 of 4 | every seed a limp in space at 3M: step ratio 0.12 to 0.67, the left foot never ahead of the hip on two seeds; seed 2 is `walker_no_symmetry` |
| PD: N with PD actions, 2M / 3M | 4 of 4 / 4 of 4 | none |

What the variants show:
- **A placement term was gamed.** Paid at every touchdown, S's walker learned to tap the floor once in mid-swing,
  lift the foot again and land: two paid landings per step on three of four seeds (seed 1: 34 touchdowns against 17
  steps in 7 s, the swinging foot's lowest point a median 1.7 cm above the floor). The forms that cannot be gamed
  (T, U, T8) met every bar on at most three of four seeds.
- **With the symmetry loss, placement is not needed.** Without it (N) every bar is met on four of four seeds at 3M
  on the validation starts, each foot lands once per step (17.2 touchdowns, 17.1 steps), the swinging foot's lowest
  point is a median 5.8 cm up, and the feet reach further ahead of the hip (0.12 to 0.21 m against S's 0.06 to
  0.11). The margin is thin on one seed: on other starts seed 2 falls in 11 % of episodes, one more than the bar
  allows, so a rebuild on another machine (in effect another seed) can miss the no-fall bar.
- **Flight earns its place.** Without it (NF) three of four seeds fall in 14 to 18 % of episodes at 3M, against 0 to
  6 % with it, and no seed meets every bar.
- **The symmetry loss is what gives two walking legs.** The final reward without it (N0) limps on every seed: one
  foot steps 0.47 to 0.64 m, the other 0.08 to 0.34 m. The reward pays for timing and speed and says nothing about
  how the two legs share the work; our reading is that nothing then pulls a lopsided pattern back once it pays.
  Asking for symmetry inside the reward failed in instructive ways (M, M1: a mirror reward stepped in place or put
  the feet behind the hip); asking for it as a constraint on the policy worked on four of four seeds.

The shipped seed of each walking entry was chosen by a rule fixed before the runs: among the seeds meeting every
bar on the validation starts, the largest share of episodes without a fall (`walker_dr`: on its training
distribution, physics seed 55555), ties broken by the smaller largest mirror error. `walker_nominal`: seeds 0 to 3 met
every bar with no fall in 100, 97, 96 and 94 % of episodes: seed 0. `walker_pd`: 99, 99, 100, 99 %: seed 2.
`walker_dr`: three fine-tunes of `walker_nominal`, all meeting every nominal-world bar; on the training distribution
95, 100 and 100 % without a fall; seeds 1 and 2 tied, largest mirror error 0.043 against 0.030: seed 2.
`walker_no_symmetry`: seed 2 of the four N0 runs, whose limp is the plainest to see: the largest mirror errors of the
four (hip, knee and ankle 0.53, 0.63 and 0.36 rad on the validation starts), the left foot never ahead of the hip,
and no fall in any validation episode. Seed 1 has the smaller step ratio (0.12 against 0.31) but falls in 8 %; on
the validation starts every N0 seed meets `walker_no_symmetry`'s bars.

### Randomisation and Part 15's table

`walker_dr` draws, per environment and every 1000 control steps (taken at its next reset), mass ×0.85 to ×1.15
(every body's mass and inertia), floor and foot friction 0.7 to 1.3, motor strength ×0.9 to ×1.1, a command delay of
0, 1 or 2 control steps (8 ms each) and sensor noise of standard deviation 0 to 0.02 per observation entry
(`DEFAULT_RANGES`, drawn by `WalkerParams.sample`). Wider ranges (mass ±30 %, friction 0.5 to 1.5, motors ±20 %) were
tried first: they have a corner that fells both policies (the last row below).

Part 15's table (stored in `walker_dr.pt`'s `metrics["perturbations"]`; `python tools/train/nb4_walker.py
perturbations` prints it again): 100 episodes per row and policy, the same start states (seed 777777) for every row
and both policies. Falls: the share of episodes with a fall; speed: the mean speed (m/s) until the episode ended;
CoT: the cost of transport of the episodes that did not fall.

| world | nominal: falls | speed | CoT | randomised: falls | speed | CoT |
|---|---|---|---|---|---|---|
| nominal | 0% | 1.20 | 0.50 | 0% | 1.20 | 0.55 |
| mass ×1.15 | 1% | 1.29 | 0.47 | 0% | 1.21 | 0.54 |
| friction ×0.75 | 0% | 1.21 | 0.50 | 0% | 1.21 | 0.55 |
| motors ×0.9 | 0% | 1.25 | 0.48 | 0% | 1.21 | 0.54 |
| delay 1 step (8 ms) | 1% | 1.25 | 0.80 | 0% | 1.20 | 0.58 |
| delay 2 steps | 99% | 1.83 | 1.24 | 0% | 1.20 | 0.62 |
| combined: mass ×1.15, friction ×0.75, motors ×0.9 | 100% | 1.82 | — | 47% | 1.29 | 0.53 |
| combined + delay 1 | 100% | 2.03 | — | 27% | 1.25 | 0.57 |
| beyond both: mass ×1.3, friction ×0.5, motors ×0.8 | 100% | 2.28 | — | 100% | 2.44 | — |

Where the rows sit in the training ranges: mass ×1.15 and motors ×0.9 are the edges of theirs; friction 0.75 is
inside 0.7 to 1.3, near its low end; one step of delay is the middle of 0 to 2 and two steps its edge; the combined
robot is inside the ranges, at a corner (mass and motors at their edges, friction near its edge); "beyond both" lies
outside every range it changes.

What the table shows, row by row:
- **The nominal world.** Neither policy falls; both walk at 1.20 m/s. Randomisation cost 10 % more energy per metre
  (cost of transport 0.55 against 0.50).
- **One change at a time** (mass, friction, motors, one step of delay). The nominal policy already copes: it falls
  in at most 1 % of episodes. It speeds up under the heavier body, the weaker motors and the delay (1.25 to
  1.29 m/s), and with one step of delay it spends 60 % more energy per metre (0.80). The randomised policy falls in
  none and keeps its speed (1.20 to 1.21 m/s). Here the randomisation buys a steadier walk, not fewer falls.
- **Two steps of delay** (16 ms) fell the nominal policy in 99 % of episodes and the randomised one in none.
- **The three physical changes together** fell the nominal policy in every episode and the randomised one in 47 %:
  the randomised policy is better here, but it does not walk this robot reliably, although the robot lies inside its
  training ranges (uniform draws almost never land on a corner).
- **The same robot with one step of delay as well** fells the randomised policy *less* often: 27 % against 47 %
  without the delay. On 200 episodes from other starts (913579 and 271828) the two rows give 28.5 % and 46 %, 3.7
  standard errors apart, so the drop is not chance. Why is not measured; a plausible reading is that the policy
  trained on delays of 0 to 2 steps, one on average. The nominal policy falls in every episode of both rows.
- **Beyond both:** the corner of the wider ranges tried first fells both policies in every episode.

The randomised policy falls no more often than the nominal one in any row, though it spends more energy per metre
wherever the nominal policy walks without trouble (0.54 to 0.55 against 0.47 to 0.50). On a random draw of the
training ranges (100 episodes, physics seed 777778) the nominal policy falls in 29 % of episodes and the randomised
one in none (`walker_dr.pt`'s `metrics["randomised_world"]`; the nominal policy's figure is measured the same way,
with `measure` and `randomised_params(100, 777778)`).

## Notebook 5: the registry `tools/train/nb5.py`

`tools/train/nb5.py` is the only writer of notebook 5's files ("The frontier", Parts 19 to 21). It has one entry per
shipped file, or pair of files, and works as `nb4.py` does: each entry names its files, its metric, its thresholds and
the training function of its script, and calls that function. The scripts hold the settings, the training, the
measures and the bars: `nb5_vla.py` (`train_run`, then `evaluate`), `nb5_worldmodel.py` (`train`) and
`nb5_walker.py` (`train`, then `validation`). Their own command lines run trials only, which they write only to
`--out` and never under `checkpoints/`; a TinyVLA run on the final seeds without `--out` says so before it trains.

```bash
python tools/train/nb5.py                            # list the entries
python tools/train/nb5.py walker_track               # checkpoints/walker_track.pt and walker_reference.npz
python tools/train/nb5.py tinyvla_flow               # trains in scratch/runs/, then the final evaluation seeds
python tools/train/nb5.py all                        # every entry, in the registry's order
python tools/train/nb5.py latent_cartpole --fast --out /tmp/smoke   # a smoke test; no thresholds
python tools/train/nb5.py all --record               # add the recorded values to files that lack them; no training
python tools/train/nb5_vla.py --head flow --demos 2400 --shift 1 --out /tmp/flow.pt   # trials
python tools/train/nb5_worldmodel.py --out /tmp/latent.pt
python tools/train/nb5_walker.py walker_track --out /tmp/track
```

Options, as for `nb4.py`: `--seed` (default: the shipped file's), `--device` (default: the walker `cpu`, its only
device; the other entries `r101.core.pick_device`'s choice, CUDA when there is one), `--threads` (default: the
TinyVLA entries 4 and the walker 1, as their shipped files were trained; the world model torch's own count, which
its shipped file did not record) and `--out` (default `checkpoints/`). `--fast` runs a smoke test (TinyVLA:
`nb5_vla.py`'s `--fast`, 16 demonstrations, 30 steps and one episode per task; the world model: 20 gradient steps;
the walker: 20,000 steps and 4 episodes), checks no threshold and never writes under `checkpoints/`. `--record` trains
nothing: it adds an entry's recorded values to its existing file, as below.

What a build writes:
- An entry is written only when every threshold holds; otherwise it prints `NOT written` and by how much.
- An entry's files are written together or not at all: each through a `.partial` file and its size limit, then
  renamed. The limits: 25 MB per TinyVLA file (ruling P5-R13), 5 MB for every other file.
- The config is the script's own, unchanged: `load_vla` and `load_worldmodel` rebuild their models from it.
- The metrics are the script's own too; the registry adds one key, `metrics["build"]`, its record of the build:
  `entry`, `command`, `seed`, `device`, `threads`, `wall_seconds`, `cpu_seconds`, `fast` and `torch`.
- A missing file's error names the entry that writes it (`r101.learn.hub.rebuild_command`): `python tools/train/nb5.py
  walker_track` for both of the walker's files, `python tools/train/nb4.py <name>` for notebook 4's.

### The entries

Every number below is read from the shipped files. The times are wall times of the training call alone, measured on
the build machine while it was shared with other work (ruling R-2026-11-01-a): read them as where a run fell, not as
what another machine takes; the cost of training is its gradient steps and parameters, given beside them. No
evaluation time is stored in the files.

| Entry | Files (size) | Metric | Threshold | Measured (shipped file) | Seed | Trained on | Training: steps, parameters; wall time under load |
|---|---|---|---|---|---|---|---|
| `tinyvla_flow` | `tinyvla_flow.pt` (9.98 MB) | mean success on the four training tasks, 20 episodes each on the final evaluation seeds; the two held-out tasks reported | success ≥ 0.6 (`nb5_vla.head_bar`) | 1.000; held out 0.150 | 0 | the build machine's GPU (an RTX 3090), deterministic CUDA, 4 CPU threads | 24,000 steps of batch 128, 2,478,624 parameters; 1,290 s |
| `tinyvla_tokens` | `tinyvla_tokens.pt` (8.39 MB) | the same | none: reported, not required (ruling P5-R12) | 0.900; held out 0.125 | 0 | the same | 24,000 steps of batch 128, 2,082,368 parameters; 910 s |
| `latent_cartpole` | `latent_cartpole.pt` (0.73 MB) | on 100 held-out sequences at 5 latent steps: pixel error over repeating the last frame (`vs_repeat`) and over the no-dynamics ablation (`vs_no_dynamics`); the imagined pole's angle error over the better static guess (`angle_ratio`), on the sequences whose pole turned | `vs_repeat` ≤ 0.8, `vs_no_dynamics` ≤ 0.8, `angle_ratio` ≤ 0.5, `angle_sequences` ≥ 20 (`nb5_worldmodel.THRESHOLDS`, `MIN_ANGLE_SEQUENCES`) | 0.595, 0.464, 0.095 (against the starting angle only, below), 87 sequences | 0 | the build machine's CUDA GPU | 3,000 steps of batch 64; 377 s wall, 156 s CPU |
| `walker_track` | `walker_track.pt` (54 kB), `walker_reference.npz` (35 kB) | over 100 episodes (seed 777777): tracking reward per step, forward speed over the reference's, the share run to the time limit without a fall or losing the reference | `track_reward` ≥ 0.6, 0.8 ≤ `speed_ratio` ≤ 1.2, `no_fall` ≥ 0.8 (`nb5_walker.BARS`) | 0.977, 1.010, 1.00 (validation episodes, seed 555555: 0.977, 1.010, 1.00) | 1 | the CPU, 1 thread | 5,000,000 PPO steps, a (64, 64) policy; 1,580 s |

All five files were written by their scripts before this registry existed, and are kept as written: they hold no
`metrics["build"]`. `nb5.py all --record` leaves all five as they are, bit for bit (the TinyVLA files already hold
their recorded values; the other entries record none).

**TinyVLA** (`tinyvla_flow`, `tinyvla_tokens`). A build trains through `nb5_vla.py` in a run directory of its own,
`scratch/runs/tinyvla_<head>-<date>-<time>/` (settings, `train.log`, snapshots, `model.pt`), with the shipped runs'
settings (`nb5.TINYVLA`): 2,400 demonstrations, the expert's clean labels, image shifts of at most 1 pixel (chosen
for both heads by the development-seed rule) and `--workers 1`, one process for rendering and evaluation, as on the
build machine, where the GPU may hold at most two processes. The rest are `nb5_vla.py`'s defaults: 24,000 steps,
learning rate 1e-3, batch 128, seed 0. It then evaluates the model once on the final evaluation seeds (20 episodes
per task), as the shipped runs did, and writes the file when the head reaches its bar; the token head has none.
- The rendered demonstrations are cached in `scratch/` (`nb5_vla.py`'s `--data-dir`); a first build renders them in
  one process.
- With deterministic algorithms the GPU session's runs repeated bit for bit on its GPU. On another device a run may
  not: whether the flow head learns to use the image at all depended on the run there (the flow file's
  `run_dependence`).
- A build that stops before its last step (a signal) writes nothing. Its run directory can be resumed as a trial,
  `python tools/train/nb5_vla.py --resume DIR`, which evaluates and reports but never writes into `checkpoints/`.

**The recorded values of the two TinyVLA files.** After the final runs, the GPU session added to both files the
numbers Part 19 prints that were only in its logs and development files (`scratch/add_metrics.py`, commit
`1f961c5`). Each block names its own source: a log, or a development file with its SHA-256. These keys are the two
entries' recorded values (`Entry.recorded`, the constants `TINYVLA_RECORDED` in `nb5.py`, with `RECORDED_SOURCES`
saying where each comes from), so that a rebuild stores them again instead of losing them:

| key | in | what it holds |
|---|---|---|
| `development_ablations` | both | the rule written before any ablation, what it decided (clean labels, shift 1) and why, and each development run's measures with its source: flow 0.000 (shift 4), 0.000 (executed labels), 0.000 (shift 0), 0.950 (shift 1); tokens 0.425 (shift 4), 0.100 (executed labels), 0.825 (shift 1) |
| `baselines_final_seeds` | both | the state-based baselines on the final seeds: target-state 1.000 / 0.875 (2,400 demonstrations) and 1.000 / 0.750 (600); full-state 0.9875 / 0.000 and 0.550 / 0.000 (training tasks / held out) |
| `inference_measured_on` | both | what the stored inference times were measured on: the build machine's CPU and GPU |
| `metrics_added` | both | which keys were added, and the fingerprint of the weights they were added to |
| `run_dependence` | flow | the blind shift-4 GPU run, the interrupted CPU run's loss, and how much the actions change when the image is zeroed |
| `bar_ruling` | tokens | ruling P5-R12: reported, not required |
| `earlier_final_runs` | tokens | the shift-4 final run on the same final seeds: 0.3375 / 0.025 |

Every build stores them, and the CPU session's below, and a key a build measures itself is never replaced by one of
them. A build also prints whether its weights are the shipped file's (by the fingerprint `metrics_added` stores;
`cpu_check_added` stores the same one). They differ in every rebuild but an exact repeat, and then the values that
speak of "this model" or "this file" (`metrics_added`, `run_dependence`'s `this_model` and `this_run`,
`earlier_final_runs`' `why_not_shipped`, and all four keys of the CPU session) describe the shipped weights and their
evaluation, and `inference_measured_on` the machine that timed them. `nb5.py <entry> --record` adds the recorded
values to an existing file that lacks them, keeping every tensor and stored value. It refuses a file that holds
another value under a recorded key, and does not rewrite a file that holds them all. `tests/test_checkpoints.py`
checks the constants against the shipped files key for key.

**The CPU re-evaluation (2026-11-01).** The stored success rates were evaluated on the build machine's GPU, and a
learner evaluates on a CPU or MPS. After Part 19's live check, a CPU session evaluated both shipped models again on the
CPU with the stored numbers' protocol: `nb5_vla.evaluate_parallel(model, 20, [task], eval_seed, cpu, workers=1)` for
each task, 4 threads, deterministic algorithms, the calls of `nb5_vla.py --evaluate <file> --device cpu --threads 4
--workers 1`. Its report is `scratch/vla-cpu-eval-report.md` in its worktree. `nb5.py tinyvla_<head> --record` added
its results to both files, after the GPU session's keys, as four more recorded values. Each block names its source:
a result file with its SHA-256 and the command that wrote it, or a log:

| key | in | what it holds |
|---|---|---|
| `evaluation_device` | both | where the stored rates and attention were evaluated: `cuda`, the build machine's RTX 3090. Its float32 settings were PyTorch's defaults, which the code does not change: `float32.cudnn_allow_tf32` True, `cuda_matmul_allow_tf32` False, no autocast. `tf32_convolutions` [2, 3, 4] names the stem convolutions that ran in TF32. That is inferred, not logged: rounding exactly those three to TF32 on the CPU lands 10-14 times closer to the stored attention shares than plain float32 |
| `cpu_reevaluation` | both | the CPU's results, against the stored ones. `final_seeds` and `development_seeds` each hold `per_task`, `success`, `held_out_success`, `attention_on_image`, `compared_with` and `tasks_that_differ`. Also stored: the protocol, `device`, `threads`, `workers`, the machine, the torch, MuJoCo and renderer versions, the test, and a `verdict`. Flow: every per-task rate equals the stored one on both seed sets (1.000 / 0.150 and 0.950 / 0.100). Tokens: the development seeds are equal (0.825 / 0.250). On the final seeds it is 0.9125 / 0.125 against 0.900 / 0.125: red -> yellow is 19 of 20 against 18 of 20, and `why` says why. `gpu_like` is the CPU with TF32 rounding in convolutions 2-4: it gives the stored rates exactly, and its one different outcome is red -> yellow episode 10, a near-tie of two action-token logits (0.00057). `logit_margins_final_seeds` counts such near-ties |
| `layout_dependence` | tokens | the token head's training-task rate on the CPU on three ranges of 20 layouts. `ranges.final` (seeds 2**31 + k) gives 0.9125. `ranges.development` (2**31 + 1000 + k) gives 0.825. `ranges.part19_live` (2**31 + 19100 + k, the range of Part 19's live check) gives 67 of 80, 0.8375. Each range has `seeds`, `seed_first`, `seed_last`, `per_task`, `successes` and `episodes`. Also: `pooled` (206 of 240, 0.858); `ranges_differ` (χ² p 0.23); `part19_live_layouts`, the four live episodes (1 of 4, the same with the GPU's arithmetic emulated); `hardest_layouts` (6 of the 12 episodes on layouts 19,101-19,103 fail, against 7 of 68 on the rest); and `one_or_fewer_of_four` (0.0037 at the stored 0.900, 0.010 at the pooled rate) |
| `cpu_check_added` | both | which keys the CPU session added, the file's SHA-256 before, and the fingerprint of the weights it added them to |

The weights, the config and every earlier metric are unchanged: 74/74 and 72/72 tensors equal, and the fingerprints
equal those `metrics_added` stores. `tests/test_checkpoints.py` checks the new keys against the stored rates: within
one episode per task, the GPU-like run equal to the stored rates, and the ranges' sums. No code changed for TF32
(`nb5_vla.set_determinism` leaves cuDNN's default as it is): the stored rates stay the GPU's, and the files say so.

**The latent world model** (`latent_cartpole`). `nb5_worldmodel.train` trains on 400 random-force trajectories and
measures on 100 held-out ones; it is deterministic for a seed and a device type. The shipped file was trained on the
build machine's CUDA GPU (its metrics record the device as `cuda`), on 2026-10-11, by the script of the world
models' first fix round. That predates the second baseline of criterion (c), the "always hanging" guess, which the
second fix round added. So the file holds no `angle_error_hanging`, and its stored `angle_ratio` is measured against
the starting angle only: the imagined pole's error over that guess's, 0.134 rad over 1.412 rad. Part 20's cells
compute their comparison live, against both guesses. A rebuild stores both guesses and takes the better one, as the
script does now, and `tests/test_worldmodel.py` checks the shipped weights against that criterion.

**The tracking walker** (`walker_track`). `nb5_walker.train` records the reference from notebook 4's
`walker_nominal.pt` (in `--out` if it is there, else the shipped one), trains on the CPU with one thread and measures
100 acceptance episodes. The build then adds the 100 validation episodes the seed was chosen on, as the shipped run's
`--validate` did, and writes the two files together. They belong together: the policy's
`config["reference_fingerprint"]` is the reference's `metrics["fingerprint"]`. The learning rate is 1e-4. At 3e-4 the
policy left by the last update met the bars on 1 seed of 4. At 1e-4, three seeds of four lost no training episode
after about 1.5M steps; the fourth collapsed for a while at 4.8M steps (82 % of its training episodes lost the
reference) and had recovered by 5M. The final policies of all four met the bars: the collapse is slowed, not cured
(`metrics["candidates"]` holds the candidates' measures; the seed was chosen by a rule fixed before they were
measured).
