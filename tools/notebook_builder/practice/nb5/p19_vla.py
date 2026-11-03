"""Practice · Part 19 · Vision-language-action models: six tasks, from reading one token's distribution to a beam
search over a chunk of action tokens."""
from common import md, code, practice_cells

PART = 19
CELLS = []

CELLS.append(md(r"""
---
# Part 19 · Vision-language-action models

**What Part 19 taught** (`05_the_frontier.ipynb`, Part 19): a VLA turns a camera image, a sentence and the hand's
state into tokens (image patches, words, one state token, one read-out) that one transformer reads. Its actions come
out in one of two ways. **As words**: each action number is cut into uniform bins over $[-1, 1]$ (64 for TinyVLA's
token head, 256 for RT-2 and OpenVLA), and the chunk's numbers are decoded one token at a time, each from the ones
before it, the most likely bin each time; FAST compresses a chunk first, through a discrete cosine transform
(`dct_matrix`, `compress_chunk`). **As a flow**: an action expert reads the read-out's output once and turns noise
into a whole chunk with a few Euler steps of a learned velocity; one step lands near the average of the possible
chunks. TinyVLA (`load_vla`) solved its four training sentences from pixels and words, and failed the two held-out
combinations of words it knew.

Conventions, as in the main notebook: an action is $(dx, dy, dz, \text{grip})$, each in $[-1, 1]$, the first three
moving the commanded hand by up to `ACTION_STEP` = 2 cm per control step; a chunk is $H = 8$ actions; the token head
writes step 0's four numbers first, then step 1's, and so on. `TASKS` lists the six (cube, zone) pairs, and
`instruction(task)` gives each its sentence; `("red", "purple")` and `("blue", "yellow")` were never trained on.
"""))

CELLS.append(code(r"""
from r101.learn import hub
from r101.learn.vla import (TinyVLA, ActionTokenizer, EVAL_SEED_BASE, dct_matrix, image_tensor, load_vla,
                            tokenize)                                                   # Part 19's tools
from r101.envs.tabletop import PickPlace, TASKS, PROPRIO, ACTION_STEP, instruction
"""))

# ------------------------------------------------------------------------------------------------------ P19.1
CELLS += practice_cells("P19.1", "Two readings of one token", 1, "implement",
    r"""
The token head's last layer gives, for every action number, a **logit** per bin: a score whose softmax is the
probability of that bin. `TinyVLA.token_act` takes the most likely bin. Another reading takes the average action
under the whole distribution. Write `decode_logits(logits)`, which returns both.

* **Receives** `logits`, an array `(..., n_bins)`: for each of any number of action numbers, the scores of `n_bins`
  uniform bins over $[-1, 1]$ (bin $k$ covers $-1 + k w$ to $-1 + (k + 1) w$, with $w = 2/n_\text{bins}$).
* **Returns** `(greedy, mean)`, two arrays of the batch shape `(...)`: the centre of the most likely bin (where two
  bins tie, the lower one, as `np.argmax` picks it), and the mean of the bin centres weighted by the softmax
  probabilities.

The logits a network produces can be large: your function must stay finite for logits around 1000.
""",
    r"""
def decode_logits(logits):
    logits = np.asarray(logits, dtype=float)
    # YOUR CODE HERE: return (greedy, mean)
    raise NotImplementedError
""",
    r"""
def _tests(fn):
    rng = np.random.default_rng(19)
    logits = rng.normal(0.0, 2.0, size=(5, 64))
    got = fn(logits)
    assert got is not None and len(got) == 2, "return the pair (greedy, mean)"
    greedy, mean = (np.asarray(v, dtype=float) for v in got)
    assert greedy.shape == (5,) and mean.shape == (5,), (
        f"one number per row of logits: (5,) each, got {greedy.shape}, {mean.shape}")
    want_greedy = np.array([-0.546875, -0.171875, 0.515625, 0.859375, 0.859375])          # worked out offline
    want_mean = np.array([0.007053129082, -0.175500527317, 0.111969366567, 0.128186405118, 0.059902831062])
    k = np.argmax(logits, axis=1)
    if np.allclose(greedy, -1 + k * 2 / 64):
        raise AssertionError("greedy is the lower edge of the most likely bin: return its centre, half a bin higher")
    if np.allclose(greedy, k):
        raise AssertionError("greedy is the index of the most likely bin: return the action it stands for, its centre")
    if np.allclose(greedy, np.linspace(-1, 1, 64)[k]):
        raise AssertionError("those centres are np.linspace(-1, 1, n): n bins of width w = 2 / n have their centres at "
                             "-1 + (k + 1/2) w, not at -1 and 1")
    assert np.allclose(greedy, want_greedy), (
        f"greedy should be {want_greedy}, the centres of the most likely bins; got {greedy}")
    centres = -1 + (np.arange(64) + 0.5) / 32
    shifted = logits - logits.min(1, keepdims=True)
    linear = [logits / logits.sum(axis=1, keepdims=True), shifted / shifted.sum(axis=1, keepdims=True)]
    if any(np.allclose(mean, weights @ centres) for weights in linear):
        raise AssertionError("the weights are the logits rescaled: a bin's probability is the softmax of the logits, "
                             "exp(logit) / sum of exp(logits)")
    across = np.exp(logits - logits.max(0, keepdims=True))
    if np.allclose(mean, (across / across.sum(0, keepdims=True)) @ centres):
        raise AssertionError("the softmax ran over the batch (axis 0): each action number has its own distribution "
                             "over the bins, so normalise along the last axis")
    assert np.allclose(mean, want_mean, atol=1e-9), f"mean should be {want_mean}; got {mean}"
    batch = rng.normal(0.0, 3.0, size=(2, 3, 16))
    greedy, mean = (np.asarray(v, dtype=float) for v in fn(batch))
    assert greedy.shape == (2, 3) and mean.shape == (2, 3), (
        f"logits (2, 3, 16) are six action numbers of 16 bins: return (2, 3) arrays, got {greedy.shape}, {mean.shape}")
    assert np.allclose(mean, [[0.630447051393, 0.015407688628, 0.227940560809],
                              [-0.239882522917, 0.446347117059, -0.150238379258]], atol=1e-9), (
        "with 16 bins, and a batch of shape (2, 3), the means are wrong: the softmax runs over the last axis only, and "
        "the bins are 2 / 16 wide")
    big = 1000 + rng.normal(0.0, 1.0, size=(3, 8))
    greedy, mean = (np.asarray(v, dtype=float) for v in fn(big))
    assert np.all(np.isfinite(mean)), (
        "logits around 1000 give a mean of NaN or inf: exp(1000) overflows. A softmax does not change when the same "
        "number is subtracted from every logit: subtract the largest")
    assert np.allclose(mean, [0.10497563817, -0.27093340224, 0.076635608188], atol=1e-9), (
        "the means of large logits are wrong")
    two = np.full(64, -50.0)
    two[[10, 50]] = 0.0                                             # two equally likely bins, far apart
    greedy, mean = (np.asarray(v, dtype=float) for v in fn(two[None]))
    assert np.isclose(greedy[0], -0.671875), "where two bins tie, greedy is the lower one (np.argmax's choice)"
    assert np.isclose(mean[0], -0.046875, atol=1e-9), (
        "two equally likely bins: the mean is halfway between their centres")
""",
    [r"""Bin $k$'s centre is $-1 + (k + \tfrac12)\,w$. The greedy reading needs one `argmax`; the mean needs the
probabilities first. Softmax along the last axis only: each action number has its own distribution.""",
     r"""`centres = -1 + (np.arange(n) + 0.5) * 2 / n`, with `n = logits.shape[-1]`. For a stable softmax, subtract
`logits.max(axis=-1, keepdims=True)` before `np.exp`, then divide by the sum along the last axis. The mean is then
`p @ centres`, which works for any batch shape.""",
     r"""`greedy = centres[np.argmax(logits, axis=-1)]`. Look at the last test case: two equally likely bins far apart
give a mean between them, an action neither of them stands for. That is the token head's version of 19.4's remark
that one Euler step lands on the average of the possible chunks."""],
    r"""
def decode_logits(logits):
    logits = np.asarray(logits, dtype=float)
    n = logits.shape[-1]
    centres = -1 + (np.arange(n) + 0.5) * 2 / n
    z = logits - logits.max(axis=-1, keepdims=True)          # softmax is unchanged by a shift: no overflow
    p = np.exp(z)
    p /= p.sum(axis=-1, keepdims=True)
    return centres[np.argmax(logits, axis=-1)], p @ centres
""", "decode_logits")

# ------------------------------------------------------------------------------------------------------ P19.2
CELLS += practice_cells("P19.2", "Bins in a closed loop", 2, "derive and verify",
    r"""
A token head can only output bin centres. What does that do to a robot that is nearly where it should be? Take one
axis of the hand: the error $e$ is target minus hand (metres), and the policy commands
$a = \operatorname{clip}(k\,e / s, -1, 1)$, a fraction of the largest move $s$ = `ACTION_STEP` per control step, with
a gain $0 < k \le 1$. The token head turns $a$ into the centre of its bin, among `n_bins` uniform bins over
$[-1, 1]$ (a number on the edge between two bins in the upper one, $1$ in the last bin, as `ActionTokenizer` bins
it), and the hand moves by $s$ times that centre. Nothing else disturbs the hand.

Work out on paper, for any start, what the error does once it has settled. Then write `quantised_settling(n_bins,
gain, step=0.02)`.

* **Receives** the number of bins, the gain $k$ and the step $s$ in metres.
* **Returns** `(keeps_moving, worst)`: `True` if the hand never comes to rest (it moves at every step forever),
  `False` if it stops; and the largest $|e|$ in metres that can still occur after settling, over every possible
  start (the supremum, whether or not it is reached).

The tests compare with simulations of the loop from thousands of starts, and they time 2,000 calls: a formula
answers in microseconds, a simulation inside your function does not.
""",
    r"""
def quantised_settling(n_bins, gain, step=0.02):
    # YOUR CODE HERE: return (keeps_moving, worst)
    raise NotImplementedError
""",
    r"""
def _tests(fn):
    import time
    cases = {(64, 1.0): (True, 0.0003125), (64, 0.25): (True, 0.0003125), (63, 1.0): (False, 0.000317460317),
             (63, 0.25): (False, 0.001269841270), (16, 0.7): (True, 0.00125), (15, 0.7): (False, 0.001904761905),
             (2, 0.5): (True, 0.01), (3, 0.5): (False, 0.013333333333)}                 # simulated offline
    for (n, k), (moves, worst) in cases.items():
        got = fn(n, k, 0.02)
        assert got is not None and len(got) == 2, "return the pair (keeps_moving, worst)"
        moving, size = bool(got[0]), float(got[1])
        where = f"{n} bins, gain {k}"
        if moving != moves:
            raise AssertionError(
                f"{where}: in the simulations the hand never stops: from every start, once it is near the target, it "
                "moves at every step, back and forth across it; you said it comes to rest" if moves else
                f"{where}: in the simulations the hand comes to rest: from every start its moves become exactly zero "
                "after a while; you said it moves forever")
        if np.isclose(size, worst / 0.02):
            raise AssertionError(f"{where}: {size:.6f} is in action units; return metres (times the step)")
        if n % 2 == 0 and np.isclose(size, worst / k) and k != 1:
            raise AssertionError(f"{where}: your worst error grows as the gain shrinks; in the simulations with {n} "
                                 f"bins it is {1000 * worst:.4f} mm at gain 1 and at gain {k} alike")
        if n % 2 == 1 and k != 1 and np.isclose(size, 0.02 / n):
            raise AssertionError(f"{where}: your worst error is the same as at gain 1; in the simulations with {n} "
                                 f"bins it is {1 / k:g} times larger at gain {k}: {1000 * worst:.4f} mm")
        assert np.isclose(size, worst, rtol=1e-6, atol=0.0), (
            f"{where}: the largest settled |error| is {1000 * worst:.4f} mm, you said {1000 * size:.4f} mm")
    got = fn(10, 0.5, 0.01)
    assert np.isclose(float(got[1]), 0.001), "the step s is an argument: 10 bins, gain 0.5, s = 1 cm"
    start = time.perf_counter()
    for i in range(2000):
        fn(32 + i % 7, 0.3 + 0.1 * (i % 5), 0.02)
    seconds = time.perf_counter() - start
    assert seconds < 0.2, (f"2,000 calls took {seconds:.2f} s: work the answer out as a formula, do not simulate the "
                           "loop inside the function")
""",
    [r"""Look at the two bins next to 0. With an even number of bins, 0 is the edge between them; with an odd number,
the middle bin is centred on 0. Near the target the command is small: which centre does it decode to, and where does
the next step put the error?""",
     r"""Even: a small positive command decodes to $+w/2$, a small negative one to $-w/2$ ($w = 2/n$), so the hand
moves by $\pm s w/2$ at every step: follow the error through two steps. Odd: the hand stops as soon as
$|k e/s| < w/2$ (mind the edge rule), which is a band of errors; how wide is it in metres?""",
     r"""Even: the error ends alternating between some $e^* \in [0, s w/2)$ and $e^* - s w/2$, so the worst is
$s w/2 = s/n$, whatever $k$. Odd: the dead band is $|e| \le s w/(2k) = s/(n k)$. Two lines and an `if n_bins % 2`."""],
    r"""
def quantised_settling(n_bins, gain, step=0.02):
    w = 2.0 / n_bins
    if n_bins % 2 == 0:                    # 0 is an edge: the smallest moves are +-w/2, never zero; the hand chatters
        return True, step * w / 2
    return False, step * w / (2 * gain)    # the middle bin decodes to 0: the hand stops once |k e / s| < w / 2
""", "quantised_settling")

# ------------------------------------------------------------------------------------------------------ P19.3
CELLS += practice_cells("P19.3", "A chunk as frequency tokens", 2, "implement",
    r"""
19.3 compressed a chunk by keeping its lowest DCT frequencies. FAST does it differently: it keeps every
coefficient, but scaled and rounded to an integer, and lists the low frequencies of **all** dimensions first, so that
the long run of zeros at the high frequencies comes last and can be dropped. Write the encoder and its decoder.

`fast_tokens(chunk, scale)`:
* **Receives** a chunk `(H, a)` (H steps of a numbers) and a scale.
* **Returns** a 1-D array of integers (`np.int64`): with `D = dct_matrix(H)`, the coefficients `D @ chunk` (row $k$ is
  frequency $k$ of every dimension) times `scale`, rounded to the nearest integer with `np.rint`, listed frequency by
  frequency (frequency 0 of dimensions 0 to a − 1, then frequency 1 of dimensions 0 to a − 1, and so on), with the
  zeros at the end of that list removed (none of the zeros before the last non-zero integer).

`fast_chunk(tokens, horizon, act_dim, scale)` (in the same cell):
* **Receives** such a list and the chunk's shape and scale.
* **Returns** the chunk `(horizon, act_dim)` it decodes to: missing integers at the end are zeros.

Try both on real actions afterwards (`hub.load_demos("pick_demos.npz")`, notebook 4's demonstrations): how many
tokens does a 16-step chunk need at `scale=10`, and why does the gripper's jump from open to closed cost so many?
""",
    r"""
def fast_tokens(chunk, scale):
    chunk = np.asarray(chunk, dtype=float)
    # YOUR CODE HERE: return a 1-D np.int64 array
    raise NotImplementedError


def fast_chunk(tokens, horizon, act_dim, scale):
    # YOUR CODE HERE: return the (horizon, act_dim) chunk
    raise NotImplementedError
""",
    r"""
def _tests(fn):
    decode = globals().get("fast_chunk")
    s = np.linspace(0.0, 1.0, 8)
    smooth = np.stack([0.6 * np.sin(np.pi * s), -0.4 * s, 0.2 * np.cos(2 * np.pi * s), np.full(8, -1.0)], axis=1)
    got = fn(smooth, 10)
    assert got is not None, "fast_tokens returns nothing: return the list of integers"
    got = np.asarray(got)
    assert got.ndim == 1, f"return a flat 1-D array, got shape {got.shape}"
    assert np.issubdtype(got.dtype, np.integer), f"the tokens are integers (np.int64), got {got.dtype}"
    want = [9, -6, 1, -28, 0, 4, 0, 0, -6, 0, 4, 0, 0, 0, 0, 0, -1]                       # worked out offline
    C = dct_matrix(8) @ smooth
    if len(got) == len(want) and np.array_equal(got, np.trunc(10 * C).reshape(-1)[:len(want)]):
        raise AssertionError("the coefficients are truncated towards zero: round them to the nearest integer (np.rint)")
    if np.array_equal(got[:4], np.rint(10 * C.T.reshape(-1))[:4].astype(int)):
        raise AssertionError("the tokens are listed dimension by dimension: list frequency 0 of every dimension first, "
                             "then frequency 1 of every dimension, and so on (FAST puts the low frequencies first)")
    if np.array_equal(got[:4], np.rint(10 * (dct_matrix(8).T @ smooth)).reshape(-1)[:4].astype(int)):
        raise AssertionError("that is dct_matrix(H).T @ chunk, the inverse transform: the coefficients are "
                             "dct_matrix(H) @ chunk")
    if 0 not in got:
        raise AssertionError("zeros between non-zero integers were dropped: only the zeros after the last non-zero "
                             "integer can go, or the decoder cannot tell which frequency each integer belongs to")
    assert list(got) == want, f"a smooth chunk at scale 10 gives the tokens {want}; got {list(got)}"
    assert decode is not None, "define fast_chunk(tokens, horizon, act_dim, scale) in the same cell"
    back = decode(got, 8, 4, 10)
    assert back is not None, "fast_chunk returns nothing: return the decoded chunk"
    back = np.asarray(back, dtype=float)
    assert back.shape == (8, 4), f"fast_chunk returns the chunk (horizon, act_dim) = (8, 4), got {back.shape}"
    if np.allclose(back, dct_matrix(8).T @ (np.pad(np.asarray(want, float), (0, 15)).reshape(8, 4))):
        raise AssertionError("fast_chunk forgot to undo the scale: divide the integers by it before the inverse "
                             "transform")
    want_back = dct_matrix(8).T @ (np.pad(np.asarray(want, float), (0, 15)).reshape(8, 4) / 10)
    assert np.allclose(back, want_back, atol=1e-9), "fast_chunk does not invert the steps of fast_tokens"
    assert np.abs(back - smooth).max() < 0.06, "the round trip at scale 10 should land within 0.06 of the chunk"
    try:
        zero = fn(np.zeros((6, 3)), 50)
    except IndexError as error:
        raise AssertionError(f"a chunk of zeros raised IndexError ({error}): its coefficients are all zero, so "
                             "there is no last non-zero integer, and the token list is empty") from None
    assert len(np.asarray(zero)) == 0, "a chunk of zeros has no non-zero coefficient: its token list is empty"
    assert np.allclose(decode(np.zeros(0, dtype=np.int64), 6, 3, 50), 0.0), "an empty token list decodes to zeros"
    arrays, _, _ = hub.load_demos("pick_demos.npz")
    real = arrays["action"][arrays["episode"] == 3][30:46].astype(float)           # 16 steps of a real demonstration
    for scale, n_want in ((5, 64), (100, 64)):
        tokens = np.asarray(fn(real, scale))
        assert len(tokens) == n_want, (
            f"a 16-step chunk of real actions at scale {scale}: {n_want} tokens, got {len(tokens)}")
        err = np.abs(np.asarray(decode(tokens, 16, 4, scale)) - real).max()
        assert err <= 0.5 / scale * 4 + 1e-12, f"the round trip at scale {scale} is off by {err:.3f}"
""",
    [r"""Three steps each way: transform, scale and round, flatten in the right order (and the reverse). For an
array `C` of shape `(H, a)`, which of `C.reshape(-1)` and `C.T.reshape(-1)` lists frequency 0 of every dimension
first?""",
     r"""`C = np.rint(scale * (dct_matrix(H) @ chunk)).astype(np.int64)`, then `flat = C.reshape(-1)` (row-major:
frequency by frequency). Keep `flat[:last + 1]`, where `last` is the index of the last non-zero entry
(`np.flatnonzero(flat)`), or nothing if there is none.""",
     r"""Decoding: `flat = np.zeros(horizon * act_dim)`; `flat[:len(tokens)] = tokens`; then
`dct_matrix(horizon).T @ (flat.reshape(horizon, act_dim) / scale)`: the DCT matrix is orthonormal, so its inverse is
its transpose."""],
    r"""
def fast_tokens(chunk, scale):
    chunk = np.asarray(chunk, dtype=float)
    C = np.rint(scale * (dct_matrix(len(chunk)) @ chunk)).astype(np.int64)   # row k: frequency k of every dimension
    flat = C.reshape(-1)                                     # row-major: the low frequencies of all dimensions first
    nonzero = np.flatnonzero(flat)
    return flat[:nonzero[-1] + 1] if len(nonzero) else flat[:0]


def fast_chunk(tokens, horizon, act_dim, scale):
    flat = np.zeros(horizon * act_dim)
    flat[:len(tokens)] = tokens                              # the dropped high frequencies were zeros
    return dct_matrix(horizon).T @ (flat.reshape(horizon, act_dim) / scale)    # orthonormal: inverse = transpose
""", "fast_tokens")

# ------------------------------------------------------------------------------------------------------ P19.4
CELLS += practice_cells("P19.4", "Which word moves the arm?", 2, "measure",
    r"""
19.7 showed that changing one word changes where TinyVLA goes. Measure which words matter at the start of an
episode, and whether the two held-out sentences are put together from their words. Write
`sentence_differences(model, n_scenes)`.

* **Receives** a TinyVLA with the flow head and a number of scenes.
* **Returns** a `(6, 6)` array `D`: `D[i, j]` is the mean absolute difference between the **first chunks** the model
  plans for the sentences of `TASKS[i]` and `TASKS[j]`, averaged over the scenes, the 8 steps and the 4 numbers.

The scenes: for $k = 0, \ldots,$ `n_scenes` − 1, a `PickPlace(image_size=96)` reset with
`seed=EVAL_SEED_BASE + 5000 + k` and `task=TASKS[0]` (the layout depends on the seed only); the model sees the
observation's `"image"` and its hand state `obs["state"][PROPRIO]`. For each sentence (`tokenize(instruction(task))`),
plan the chunks of all scenes in **one** call of `model.act`, with 10 Euler steps and the noise drawn from
`torch.Generator().manual_seed(0)`, a fresh generator for each sentence, so that every sentence starts from the same
noise and only the words differ.

Then read three entries of your table. Two training sentences that differ only in the zone word (`D[2, 3]`): does the
zone word matter at the start, when the hand is going for a cube? A held-out sentence against the training sentence
with its cube word (`D[1, 0]`), and against one with its zone word (`D[1, 3]`): is "put the red cube in the purple
zone" understood as red-cube-then-purple-zone?
""",
    r"""
def sentence_differences(model, n_scenes):
    # YOUR CODE HERE: return the (6, 6) array
    raise NotImplementedError
""",
    r"""
def _tests(fn):
    flow, _ = load_vla("checkpoints/tinyvla_flow.pt")
    got = fn(flow, 16)
    assert got is not None, "return the (6, 6) array"
    got = np.asarray(got, dtype=float)
    assert got.shape == (6, 6), f"one row and one column per entry of TASKS: (6, 6), got {got.shape}"
    assert np.allclose(np.diag(got), 0.0, atol=1e-7), (
        "a sentence against itself must differ by 0: the same scenes, noise and words")
    assert np.allclose(got, got.T, atol=1e-7), "D[i, j] and D[j, i] compare the same two sets of chunks"
    want = np.array([[0.0, 0.11573, 0.14029, 0.14112, 0.12903, 0.15537],      # measured offline, 16 scenes
                     [0.11573, 0.0, 0.10272, 0.10356, 0.04849, 0.0824],
                     [0.14029, 0.10272, 0.0, 0.00458, 0.08119, 0.15892],
                     [0.14112, 0.10356, 0.00458, 0.0, 0.08141, 0.1589],
                     [0.12903, 0.04849, 0.08119, 0.08141, 0.0, 0.07921],
                     [0.15537, 0.0824, 0.15892, 0.1589, 0.07921, 0.0]])
    if got[2, 3] > 0.02:
        raise AssertionError(
            f"two sentences that differ only in the zone word differ by {got[2, 3]:.3f} in your table (expected about "
            f"{want[2, 3]:.3f}): is every sentence planned from the same noise? Make a fresh "
            "torch.Generator().manual_seed(0) just before each sentence's call of model.act")
    assert np.allclose(got, want, atol=2e-3), (
        "your table differs from the one measured offline (largest difference "
        f"{np.abs(got - want).max():.4f}): check the scenes (seed EVAL_SEED_BASE + 5000 + k), one call per sentence on "
        "all scenes together, 10 Euler steps, and the mean of |difference| over scenes, steps and numbers")
""",
    [r"""Render the scenes once: their images and hand states do not depend on the sentence. Then one call of
`model.act` per sentence gives a `(n_scenes, 8, 4)` array of chunks; the table compares those arrays two by two.""",
     r"""`images = image_tensor(np.stack([...]))` turns the `(n, 96, 96, 3)` uint8 images into the model's input, and
`torch.from_numpy(np.stack([...]))` the hand states. For sentence $i$: `text = torch.from_numpy(np.stack([tokenize(
instruction(TASKS[i]))] * n))`, then `model.act(images, text, states, generator=torch.Generator().manual_seed(0),
steps=10)` inside `torch.no_grad()`.""",
     r"""With `chunks[i]` the `(n, 8, 4)` array of sentence $i$: `D[i, j] = np.abs(chunks[i] - chunks[j]).mean()`. In
the table, the zone word of a training sentence barely changes the first chunk, but for the held-out sentence it does:
the model did not learn "red" and "purple" as separate pieces."""],
    r"""
def sentence_differences(model, n_scenes):
    env = PickPlace(image_size=96)
    images, states = [], []
    for k in range(n_scenes):
        obs = env.reset(seed=EVAL_SEED_BASE + 5000 + k, task=TASKS[0])
        images.append(obs["image"])
        states.append(obs["state"][PROPRIO])
    images, states = image_tensor(np.stack(images)), torch.from_numpy(np.stack(states))
    chunks = []
    for task in TASKS:
        text = torch.from_numpy(np.stack([tokenize(instruction(task))] * n_scenes))
        with torch.no_grad():                    # the same noise for every sentence: only the words differ
            chunks.append(model.act(images, text, states, generator=torch.Generator().manual_seed(0), steps=10).numpy())
    return np.array([[np.abs(a - b).mean() for b in chunks] for a in chunks])
""", "sentence_differences")

# ------------------------------------------------------------------------------------------------------ P19.5
CELLS += practice_cells("P19.5", "The velocity a perfect flow head learns", 3, "derive and verify",
    r"""
19.4 said that a single Euler step lands on the average of the possible chunks, *if the velocity is learned
perfectly*. Find that perfect velocity. Suppose the demonstrations, for one observation, hold only $K$ different
chunks $m_1, \ldots, m_K$ (flattened to vectors of $d$ numbers), demonstrated with probabilities $w_1, \ldots, w_K$.
Flow matching draws a demonstrated chunk $x_1$, noise $x_0 \sim \mathcal{N}(0, I)$ and a time $t$, forms
$x_t = (1 - t)\,x_0 + t\,x_1$, and regresses $x_1 - x_0$ on $(x_t, t)$ by squared error. With unlimited data and a
network that can represent anything, the regression's answer at a point $x$ and time $t$ is the average of
$x_1 - x_0$ over every draw that passes through $x$ at $t$.

Derive it in closed form, then write `perfect_velocity(x, t, modes, weights)`.

* **Receives** `x`, an array `(N, d)` of noisy chunks; `t`, a number in $[0, 1)$; `modes`, `(K, d)`; and `weights`,
  `(K,)`, positive and summing to 1.
* **Returns** the velocity at every row of `x`, an array `(N, d)`.

It must stay finite and accurate close to $t = 1$, where the noisy chunk has nearly reached a mode (the tests go to
$t = 0.999$). The tests compare with values worked out offline to 1e-9. Afterwards, integrate it with 1, 2 and 10
Euler steps from noise, as `flow_act` does, and look where the samples land.
""",
    r"""
def perfect_velocity(x, t, modes, weights):
    x, modes, weights = (np.asarray(a, dtype=float) for a in (x, modes, weights))
    # YOUR CODE HERE: return the (N, d) velocities
    raise NotImplementedError
""",
    r"""
def _tests(fn):
    import time
    modes = np.array([[0.8, -0.2, 0.5], [-0.6, 0.4, 0.1], [0.1, 0.9, -0.7]])
    weights = np.array([0.5, 0.3, 0.2])
    x = np.random.default_rng(195).normal(size=(4, 3))
    want = {0.0: [[-0.235901910479, -0.843864931843, 0.198026317121],
                  [1.492572865225, -0.552756387149, -0.292424661455],
                  [-0.049826514149, 0.641817863954, 0.276479931061],
                  [-0.406503899529, 0.16323135182, -0.631428434721]],
            0.3: [[-0.368634643982, -1.087726945155, 0.143559734864],
                  [1.639178963041, -0.576398224602, -0.561049715843],
                  [0.064620183257, 0.817638675826, 0.485076084355],
                  [-0.304719494174, 0.018686933849, -0.702914822094]],
            0.7: [[-1.262354594929, -0.524042254674, -2.081959617267],
                  [2.17550075695, -1.175670837388, -1.108376406119],
                  [1.627315413978, 0.843733717322, 2.09282277474],
                  [0.510858595639, -0.788876607047, -0.905002956195]],
            0.95: [[-7.518038209573, -2.877298636854, -12.839473657585],
                   [13.051457304501, -7.055127742981, -6.648493229098],
                   [10.203469717019, 4.836357279082, 12.72959862122],
                   [3.069922009416, -4.735372963592, -5.428568694427]]}
    got = fn(x, 0.0, modes, weights)                                          # worked out offline, all of them
    assert got is not None, "return the (N, d) velocities"
    got = np.asarray(got, dtype=float)
    assert got.shape == (4, 3), f"one velocity per row of x: (4, 3), got {got.shape}"
    if np.allclose(got, modes.mean(0) - x):
        raise AssertionError("at t = 0 the velocity points from x to the plain mean of the modes: the modes are not "
                             "equally likely, weight them")
    assert np.allclose(got, want[0.0], atol=1e-9), ("wrong at t = 0. There x_t is pure noise and says nothing about "
                                                   "which chunk it will become: what is the average of x_1 - x_0 then?")
    for t in (0.3, 0.7, 0.95):
        got = np.asarray(fn(x, t, modes, weights), dtype=float)
        if np.allclose(got * (1 - t), want[t], atol=1e-9):
            raise AssertionError(f"at t = {t} your velocity is 1 / (1 - t) times too large (at t = 0 the two agree)")
        if np.allclose(got / (1 - t), want[t], atol=1e-9):
            raise AssertionError(f"at t = {t} your velocity is (1 - t) times too small (at t = 0 the two agree)")
        assert np.allclose(got, want[t], atol=1e-9), (
            f"wrong at t = {t} (largest error {np.abs(got - np.asarray(want[t])).max():.2e}), right at t = 0, where "
            "every mode is as likely as its weight: what is off is how far your modes' odds move with x when t > 0")
    far = np.array([[3.0, -3.0, 3.0], [-0.5, 0.35, 0.12]])
    got = np.asarray(fn(far, 0.999, modes, weights), dtype=float)
    assert np.all(np.isfinite(got)), (
        "at t = 0.999 the velocity is NaN or inf: every mode's likelihood underflows to 0, and 0 / 0 follows. Work "
        "with log-likelihoods and subtract the largest before taking exp (the softmax trick of P19.1)")
    assert np.allclose(got, [[-2200.0, 2800.0, -2500.0], [-100.0, 50.0, -20.0]], rtol=1e-9), (
        f"at t = 0.999 the velocities at {far[0]} and {far[1]} are (-2200, 2800, -2500) and (-100, 50, -20); you "
        f"return {got[0].round(3)} and {got[1].round(3)}")
    big = np.random.default_rng(1).normal(size=(2000, 32))
    modes32, w6 = np.random.default_rng(2).uniform(-1, 1, size=(6, 32)), np.full(6, 1 / 6)
    start = time.perf_counter()
    fn(big, 0.5, modes32, w6)
    seconds = time.perf_counter() - start
    assert seconds < 0.5, f"2,000 chunks of 32 numbers took {seconds:.2f} s: compute it on whole arrays, in closed form"
""",
    [r"""$x_1 - x_0$ can be written with $x_t$ and $x_1$ alone, since $x_0 = (x_t - t\,x_1)/(1 - t)$. So the average
of $x_1 - x_0$ given $x_t = x$ only needs the average of $x_1$ given $x_t = x$: which mode was it, given where the
noisy chunk is now? Bayes' rule.""",
     r"""Given mode $k$, $x_t$ is Gaussian with mean $t\,m_k$ and standard deviation $(1 - t)$ in every number. So
$p(k \mid x) \propto w_k \exp\!\big(-\lVert x - t\,m_k\rVert^2 / (2(1 - t)^2)\big)$, and
$v(x, t) = \big(\sum_k p(k \mid x)\,m_k - x\big)/(1 - t)$.""",
     r"""In code: `d2 = ((x[:, None, :] - t * modes[None]) ** 2).sum(-1)` is `(N, K)`; `logits = np.log(weights) -
d2 / (2 * (1 - t) ** 2)`; subtract `logits.max(axis=1, keepdims=True)`, exponentiate, normalise over K; then
`(p @ modes - x) / (1 - t)`. At $t = 0$ every mode is as likely as its weight, so one Euler step from any noise lands
exactly on $\sum_k w_k m_k$."""],
    r"""
def perfect_velocity(x, t, modes, weights):
    x, modes, weights = (np.asarray(a, dtype=float) for a in (x, modes, weights))
    d2 = ((x[:, None, :] - t * modes[None]) ** 2).sum(-1)        # (N, K): x_t given mode k is N(t m_k, (1 - t)^2 I)
    logits = np.log(weights)[None] - d2 / (2 * (1 - t) ** 2)     # Bayes: log p(k | x_t = x), up to a constant
    logits -= logits.max(axis=1, keepdims=True)                  # no underflow near t = 1
    p = np.exp(logits)
    p /= p.sum(axis=1, keepdims=True)
    return (p @ modes - x) / (1 - t)                             # E[x_1 - x_0 | x_t] = (E[x_1 | x_t] - x_t) / (1 - t)
""", "perfect_velocity")

# ------------------------------------------------------------------------------------------------------ P19.6
CELLS += practice_cells("P19.6", "Beam search over action tokens", 3, "extend",
    r"""
The token head decodes greedily: the most likely bin, then the most likely next bin given that one, and so on. The
chunk it ends with need not be the most likely chunk: a slightly less likely first token can open a much more likely
rest. Language models search wider with a **beam**: after each token, keep the `beam` most likely partial sequences
among those that extend the ones kept before (all of them while there are fewer), instead of one. Write
`beam_chunk(model, image, text, proprio, beam)` for TinyVLA's token head.

* **Receives** a TinyVLA with `head="tokens"`, one input (a batch of 1, as `model.act` takes it) and the beam width.
* **Returns** `(chunk, log_prob)`: the chunk `(horizon, act_dim)` of bin centres (as `model.act` decodes them) of the
  most likely complete token sequence the search ends with, and that sequence's total log-probability (the sum over
  its tokens of the log-probability the model gave each one, given the input and the tokens before it).

`beam=1` is greedy decoding and must give `model.act`'s chunk. And a beam must cost, per kept sequence, what greedy
decoding costs: the tests count the tokens that pass through the transformer and allow the prefix once, then one new
token for each kept sequence at each later step, $P + \text{beam}\,(N - 1)$ tokens in all ($P$ = `model.n_prefix`,
$N$ = `model.n_actions`).

The model's own pieces are yours to use (19.5 shows `embed`, `backbone` with its caches, `to_logits`,
`action_words`, `action_position`, `kind`, `token_logits`). The tests build tiny token heads, where every sequence can
be scored, and run the shipped one on a frame where greedy decoding misses.
""",
    r"""
def beam_chunk(model, image, text, proprio, beam):
    # YOUR CODE HERE: return (chunk, log_prob)
    raise NotImplementedError
""",
    r"""
def _tests(fn):
    import itertools, time

    def tiny(seed):                     # a tiny token head with weights drawn from NumPy: the same on every machine
        model = TinyVLA(image_size=16, patch=4, d_model=16, n_layers=1, n_heads=1, horizon=2, act_dim=2,
                        head="tokens", n_bins=5)
        r = np.random.default_rng(seed)
        with torch.no_grad():
            for name, p in model.named_parameters():
                if "norm" in name:
                    p.fill_(1.0 if name.endswith("weight") else 0.0)
                else:
                    bound = 1.0 / np.sqrt(p[0].numel()) if p.ndim >= 2 else 0.1
                    p.copy_(torch.from_numpy(r.uniform(-bound, bound, size=tuple(p.shape))).float())
            model.action_words.weight.mul_(4.0)
        image = torch.from_numpy(r.uniform(size=(1, 3, 16, 16))).float()
        proprio = torch.from_numpy(r.normal(size=(1, 4))).float()
        return model.eval(), image, torch.from_numpy(tokenize("put the red cube in the yellow zone"))[None], proprio

    def counted(model, *frame_and_beam):                # fn's answer, and the tokens its layers processed
        seen = [0]

        def count(module, args, kwargs):
            x = args[0] if args else kwargs["x"]
            seen[0] += x.shape[0] * x.shape[1]
        handle = model.blocks[0].register_forward_pre_hook(count, with_kwargs=True)
        try:
            return fn(model, *frame_and_beam), seen[0]
        finally:
            handle.remove()

    costs = []                                           # checked once every answer is right

    def cost(model, beam, seen, where):
        budget = model.n_prefix + beam * (model.n_actions - 1)
        assert seen <= budget, (
            f"{where}: your search sent {seen} tokens through the transformer; the prefix once ({model.n_prefix} "
            f"tokens) and then one new token per kept sequence at each later step is at most {budget}. Keep the keys "
            "and values of what the transformer has already read, and let every new sequence continue its parent's")

    def consistent(model, frame, chunk, value, where):   # the value returned against the model's own score
        tokens = model.tokenizer.encode(torch.tensor(chunk.reshape(1, -1), dtype=torch.float32))
        with torch.no_grad():
            scored = model.token_logits(*frame, tokens).log_softmax(-1)[:, :model.n_actions]
            truth = float(scored.gather(2, tokens[:, :, None]).sum())
        if np.isclose(value, truth, atol=2e-3 if model.n_actions > 8 else 2e-4):
            return
        if np.isclose(value * model.n_actions, truth, atol=2e-3):
            raise AssertionError(f"{where}: you return the mean log-probability per token, {value:.4f}; return the "
                                 f"sum over the tokens, {truth:.4f}")
        raise AssertionError(
            f"{where}: the log-probability you return, {value:.4f}, is not the one the model gives the tokens you "
            f"return, {truth:.4f} (each token's log-probability given the input and the tokens before it, summed). If "
            "you add up the right terms, the terms themselves are off: does each new token read its own sequence's "
            "keys and values (the caches reordered by parent), at its own position?")

    centre = lambda seq: -1 + (np.asarray(seq) + 0.5) * 0.4                 # 5 bins over [-1, 1]
    expected = {5: {1: ((4, 2, 0, 3), -3.6457), 2: ((4, 2, 1, 1), -3.4951), 3: ((4, 2, 4, 2), -3.3893),
                    625: ((4, 2, 4, 2), -3.3893)},
                17: {1: ((4, 1, 4, 1), -4.5345), 2: ((4, 1, 0, 0), -4.3916), 3: ((0, 0, 0, 0), -4.1246)}}   # offline
    for seed, by_beam in expected.items():
        model, image, text, proprio = tiny(seed)
        for beam, (seq, log_prob) in by_beam.items():
            got, seen = counted(model, image, text, proprio, beam)
            assert got is not None and len(got) == 2, "return the pair (chunk, log_prob)"
            chunk = np.asarray(got[0].detach() if torch.is_tensor(got[0]) else got[0], dtype=float)
            assert chunk.shape == (2, 2), f"the chunk is (horizon, act_dim) = (2, 2) here, got {chunk.shape}"
            value = float(got[1])
            where = f"tiny model {seed}, beam {beam}"
            if np.all(chunk == np.round(chunk)) and chunk.max() > 1:
                raise AssertionError("return the chunk as bin centres, as model.act decodes it, not as bin indices")
            if value > 0 or np.isclose(value, np.exp(log_prob), atol=1e-3):
                raise AssertionError("return the log-probability (a sum of log-probabilities, negative), not a "
                                     "probability")
            consistent(model, (image, text, proprio), chunk, value, where)
            if beam == 1:
                greedy = model.act(image, text, proprio)[0].numpy()
                assert np.allclose(chunk, greedy), "beam=1 is greedy decoding: it must give model.act's chunk"
            assert np.isclose(value, log_prob, atol=2e-4) and np.allclose(chunk.reshape(-1), centre(seq)), (
                f"{where}: the search should end with the tokens {seq} (log-probability {log_prob}); you returned the "
                f"chunk {chunk.reshape(-1).round(2)} with log-probability {value:.4f}. Is every extension scored by "
                "the total log-probability of its whole sequence, and are the beam best kept among the extensions of "
                "all kept sequences together?")
            costs.append((model, beam, seen, where))
    model, image, text, proprio = tiny(5)
    every = torch.tensor(list(itertools.product(range(5), repeat=4)))
    with torch.no_grad():
        n = len(every)
        scored = model.token_logits(image.expand(n, -1, -1, -1), text.expand(n, -1), proprio.expand(n, -1), every)
        totals = scored.log_softmax(-1)[:, :4].gather(2, every[:, :, None])[:, :, 0].sum(1)
    assert np.isclose(totals.max().item(), -3.3893, atol=2e-4), "(the test's own scoring of all 625 sequences changed)"

    tokens, _ = load_vla("checkpoints/tinyvla_tokens.pt")
    table = PickPlace(image_size=96)
    obs = table.reset(seed=EVAL_SEED_BASE + 7009, task=TASKS[2])
    frame = (image_tensor(obs["image"]), torch.from_numpy(tokenize(instruction(TASKS[2])))[None],
             torch.from_numpy(obs["state"][PROPRIO])[None])
    start = time.perf_counter()
    got, seen = counted(tokens, *frame, 4)
    seconds = time.perf_counter() - start
    chunk = np.asarray(got[0].detach() if torch.is_tensor(got[0]) else got[0], dtype=float)
    assert chunk.shape == (8, 4), f"the shipped token head's chunk is (8, 4), got {chunk.shape}"
    consistent(tokens, frame, chunk, float(got[1]), "the shipped token head, beam 4")
    assert np.isclose(float(got[1]), -2.464, atol=2e-3), (
        f"on the shipped token head, beam 4 finds a chunk of log-probability -2.464 where greedy decoding gets -4.448; "
        f"you returned {float(got[1]):.3f}")
    assert seconds < 20, f"a beam of 4 over 32 tokens took {seconds:.0f} s: decode the kept sequences as one batch"
    for args in costs + [(tokens, 4, seen, "the shipped token head, beam 4")]:
        cost(*args)
""",
    [r"""Keep, for each kept sequence, its tokens and its total log-probability. One step: compute the next token's
log-probabilities for every kept sequence (log-softmax of the logits), add each sequence's total to its row, and pick
the `beam` largest entries of the whole `(kept, n_bins)` table. An entry's row says which sequence it extends, its
column which token.""",
     r"""The cheap way to get the next token's logits is `token_act`'s loop with caches: run the prefix once
(`model.backbone(model.embed(...), caches)`), then one new token per step. The kept sequences are a batch: after
choosing the new `beam`, reorder every cache by the parent rows (`c["k"] = c["k"][parent]`, the same for `"v"`), and
feed the chosen tokens as `model.action_words(token)[:, None] + model.action_position[:, i:i + 1] +
model.kind.weight[4]`.""",
     r"""`total = (score[:, None] + logp).flatten()`; `top = total.topk(min(beam, total.numel()))`;
`parent, token = top.indices // n_bins, top.indices % n_bins`; `seqs = torch.cat([seqs[parent], token[:, None]], 1)`;
`score = top.values`. After the last step take the best row, and decode it with `model.tokenizer.decode(seq)`. On the
shipped model, try 20 frames: in about half of them the beam finds a more likely chunk than greedy decoding, yet the two
chunks differ by a few bins at most, a few millimetres of motion: the head is confident, as 19.3 found."""],
    r"""
def beam_chunk(model, image, text, proprio, beam):
    with torch.no_grad():
        caches = [{} for _ in model.blocks]               # one cache per layer, one row per kept sequence
        out = model.backbone(model.embed(image, text, proprio), caches)[:, -1]
        logp = model.to_logits(out).log_softmax(-1)       # (kept, n_bins): the next token's log-probabilities
        seqs, score = torch.zeros(1, 0, dtype=torch.long), torch.zeros(1)
        for i in range(model.n_actions):
            # every extension of every kept sequence, scored by its whole sequence's log-probability
            total = (score[:, None] + logp).flatten()
            top = total.topk(min(beam, total.numel()))
            parent, token = top.indices // logp.shape[1], top.indices % logp.shape[1]
            seqs, score = torch.cat([seqs[parent], token[:, None]], 1), top.values
            if i + 1 == model.n_actions:
                break
            for c in caches:                              # each new row continues its parent's keys and values
                c["k"], c["v"] = c["k"][parent], c["v"][parent]
            new = model.action_words(token)[:, None] + model.action_position[:, i:i + 1] + model.kind.weight[4]
            logp = model.to_logits(model.backbone(new, caches)[:, -1]).log_softmax(-1)
        best = int(score.argmax())
        chunk = model.tokenizer.decode(seqs[best]).view(model.horizon, model.act_dim)
        return chunk.numpy(), float(score[best])
""", "beam_chunk")
