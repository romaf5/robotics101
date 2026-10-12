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
(default `checkpoints/`). `--fast` shrinks every loop through `r101.core.scaled`, skips the thresholds and never writes
into `checkpoints/`; it writes only with `--out`. A run is deterministic for a seed, a device type, a thread count and a
PyTorch version: the slow tests rebuild `cartpole_swingup` and `cartpole_dr` and get the shipped metrics back.

Every `.pt` file holds `{"state_dict", "config", "metrics"}` (tensors and plain containers; it loads with
`torch.load(..., weights_only=True)`); every `.npz` holds plain arrays plus `config` and `metrics` as JSON strings
(it loads with `allow_pickle=False`). Load them through `r101.learn.hub`: `hub.require(name)` and the loaders turn a
missing file, a git-lfs placeholder or a damaged file into one error naming the rebuild command, and
`hub.check_config(config, expected, name)` reports a stale file's differing keys.

## The entries (stage A)

Measured on an AMD Ryzen Threadripper 3970X (shared with other work, load average 15-25), PyTorch 2.14.1, CPU,
2 threads. "Train" is the training call alone; "total" adds the evaluation (sweeps, the real robot, the range).
The times are those of the shipped build (`nb4.py all`, run while two other 2-thread jobs shared the machine); the
same work took up to 25 % less or 20 % more in the seed runs below (four jobs at a time), so read them to about
±25 %. No GPU time is given: no GPU was available
when these files were built (the machine's only GPU drives its owner's display and must not be used).

| Entry | Output | Metric | Brief's threshold | Registry threshold | Measured (shipped seed) | Seed | CPU time, 2 threads: train / total (wall) | CPU seconds | GPU |
|---|---|---|---|---|---|---|---|---|---|
| `cartpole_swingup` | `cartpole_swingup.pt` | upright share, 100 episodes | ≥ 0.9 | upright ≥ 0.9 | 1.00 (return 219.2) | 2 | 42 s / 43 s | 83 | — |
| `cartpole_nominal` | `cartpole_nominal.pt` | as above; also the real robot, the range, the sweeps | ≥ 0.9; < 0.5 somewhere in the range | upright ≥ 0.9, sweep_min ≤ 0.5 | 1.00; sweep_min 0.00; real 0.00; range 0.45 | 2 | 45 s / 56 s | 111 | — |
| `cartpole_dr` | `cartpole_dr.pt` | as above; range: 200 episodes, all four parameters drawn | ≥ 0.9; ≥ 0.7 across the range | upright ≥ 0.9, range ≥ 0.7 | 1.00; range 0.975; real 1.00 | 2 | 114 s / 122 s | 243 | — |
| `cartpole_teacher` | `cartpole_teacher.pt` | as `cartpole_dr`, true physics as an extra input | ≥ 0.9; ≥ 0.7 | upright ≥ 0.9, range ≥ 0.7 | 1.00; range 1.00; real 1.00 | 2 | 91 s / 99 s | 197 | — |
| `cartpole_student` | `cartpole_student.pt` | as `cartpole_dr`, the teacher acting on the student's estimate | ≥ 0.9; ≥ 0.7 | upright ≥ 0.9, range ≥ 0.7 | 1.00; range 0.995; real 1.00 | 2 | 108 s / 120 s | 239 | — |
| `pick_demos` | `pick_demos.npz` (300 episodes, noise 0.3) | share of attempted episodes that succeeded | ≥ 0.9 | success ≥ 0.9 | 1.00 (300 of 300) | 0 | 76 s | 77 | — |
| `reach_demos` | `reach_demos.npz` (200 episodes, two sides) | success | 1.0 | success ≥ 1.0 | 1.00 (100 left, 100 right) | 0 | 0.7 s | 0.7 | — |

Every threshold of the brief held as measured, so the registry keeps the brief's thresholds.

**Upright share** (the metric of every cart-pole entry): one deterministic episode of 250 steps (5 s) in each of 100
environments; an episode counts if the pole is within 0.2 rad of upright for each of the last 50 steps and the cart
never left the rail. "Real robot": `l = 0.8, mp = 0.25, gain = 0.7, delay = 2`. "Range": 200 episodes with `l`,
`mp`, `gain` and `delay` drawn together, uniformly, from Part 15's test range (`l` 0.3-0.9, `mp` 0.05-0.3, `gain`
0.6-1.2, `delay` 0-2). "Sweeps": 100 episodes at each value of one parameter with the others nominal; `sweep_min` and
`sweep_mean` are taken over all 23 points. All of these are stored in each file's `metrics`.

**The shipped seed** is the one with the best value of the entry's metric (upright share for `cartpole_swingup`, the
range for the robust ones); ties went to the higher nominal return. `cartpole_nominal` is trained with the setting
and the seed of `cartpole_swingup`, so **its weights are identical** to `cartpole_swingup.pt` (a test checks this):
it is a second name for the same policy, so that Part 15 says what it loads, and its file carries Part 15's metrics.

## Settings

- `cartpole_swingup`, `cartpole_nominal`: `ppo_train(BatchedCartPole(256, task="swingup"), 1_500_000, lr=1e-3)`,
  the swing-up setting of Task 2.
- `cartpole_dr`: the same with 4,000,000 steps, the environment wrapped in `r101.learn.adapt.Redrawn(env,
  TEST_RANGE)`, which draws new physics for every episode.
- `cartpole_teacher`: as `cartpole_dr`, plus `extra_obs=lambda e: e.privileged()`.
- `cartpole_student`: `r101.learn.adapt.train_student(BatchedCartPole(256), teacher, obs_norm, TEST_RANGE,
  iterations=40, horizon=16)` on the shipped teacher: 40 episodes of 256 environments, each with new physics, the
  teacher acting on the student's estimate from the second episode on, 4 epochs of regression after each. The file
  holds the estimator only; its config names the teacher's fingerprint (`hub.fingerprint` of the teacher file's
  `state_dict`), so a student is never paired silently with a rebuilt teacher. Rebuild the teacher, then the
  student.
- `pick_demos`: `collect_pick_demos(300, seed=0, noise=0.3)`; `reach_demos`: `collect_reach_demos(200, seed=0,
  sides=(-1, 1), wobble=0.02)`. Every array the collectors return is stored under its own name.

## All seeds

| Entry | Seed | Upright | Return | Real robot | Range | Sweep min | Total wall / CPU (s) |
|---|---|---|---|---|---|---|---|
| swing-up = nominal | 0 | 0.98 | 223.0 | 0.00 | 0.39 | 0.00 | 40 / 78 |
| swing-up = nominal | 1 | 1.00 | 217.5 | 0.00 | 0.36 | 0.00 | 38 / 74 |
| swing-up = nominal | **2** | 1.00 | 219.2 | 0.00 | 0.45 | 0.00 | 37 / 73 |
| `cartpole_dr` | 0 | 1.00 | 220.5 | 1.00 | 0.965 | 0.99 | 92 / 181 |
| `cartpole_dr` | 1 | 1.00 | 220.6 | 0.00 | 0.795 | 0.79 | 99 / 197 |
| `cartpole_dr` | **2** | 1.00 | 211.4 | 1.00 | 0.975 | 1.00 | 101 / 201 |
| `cartpole_dr` | 3 | 1.00 | 203.1 | 1.00 | 0.960 | 0.96 | 101 / 201 |
| `cartpole_dr` | 4 | 1.00 | 224.2 | 0.97 | 0.940 | 0.99 | 96 / 190 |
| `cartpole_teacher` | 0 | 1.00 | 207.4 | 1.00 | 1.000 | 1.00 | 96 / 190 |
| `cartpole_teacher` | 1 | 1.00 | 217.6 | 0.89 | 0.980 | 0.68 | 95 / 188 |
| `cartpole_teacher` | **2** | 1.00 | 214.9 | 1.00 | 1.000 | 1.00 | 94 / 185 |
| `cartpole_student` (teacher seed 2) | 0 | 1.00 | 211.3 | 0.42 | 0.940 | 1.00 | 145 / 288 |
| `cartpole_student` (teacher seed 2) | 1 | 1.00 | 214.0 | 0.79 | 0.935 | 0.99 | 141 / 280 |
| `cartpole_student` (teacher seed 2) | **2** | 1.00 | 214.7 | 1.00 | 0.995 | 1.00 | 143 / 283 |
| `pick_demos` | **0** / 1 / 2 | success 1.00 / 1.00 / 1.00 | | | | | 69 / 69 each |
| `reach_demos` | **0** / 1 / 2 | success 1.00 / 1.00 / 1.00 | | | | | 0.7 each |

The real robot sits at a corner of the test range, and whether a randomised policy or a student copes with it depends
on the seed: 4 of 5 randomised policies and 1 of 3 students (40 iterations) hold it in at least 97 % of episodes.

## What trains live on a laptop

The notebook's rule: under about two minutes of laptop CPU trains live. On this machine, 2 threads: the swing-up
(and so the nominal policy) trains in 32-45 s of wall time; the randomised policy and the teacher in 85-115 s; the
student in 110-135 s on top of a shipped teacher (training only, without the evaluation). A MacBook was not measured: these times say where the runs fall against
the budget, not what a given laptop takes.

## Adding an entry (stage B)

Write a training function `train(ctx) -> Built(config, metrics, write)` (`ctx.seed`, `ctx.device`, `ctx.fast`,
`ctx.out`, `ctx.find(name)` for a file an earlier entry wrote; `write(path, config, metrics)` writes the file) that
calls the notebook's `r101.learn` function and shrinks its loops with `r101.core.scaled`, and append
`Entry(name, output, metric, thresholds, train, seed=...)` to `REGISTRY` in `nb4.py`. A threshold is
`(metric key, ">=" or "<=", bound)`; a bound may be a callable of the context, for thresholds relative to another
entry's file (read it with `nb4.read_file(ctx.find("pick_bc_20.pt"))`). `tests/test_checkpoints.py` is parametrised
over the registry and checks the new file at once; add its row to the tables above.
