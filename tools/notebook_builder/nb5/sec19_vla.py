"""Part 19 · Vision-language-action models.  One network from a camera image, a sentence and the hand's state to a
chunk of actions: everything as tokens, actions as words or as a flow, and what a small model trained from scratch
learns and does not.

The task as an image plus a sentence; words, image patches and the hand's state as tokens; discrete action tokens
decoded one at a time (as RT-2 and OpenVLA do) and a chunk compressed in frequency space (the idea behind FAST); a
flow-matching action expert (as in pi-0); TinyVLA in one cell; both heads measured on the four training tasks against
state-based baselines; whether it reads the sentence; the two held-out combinations; the landscape.  Every
module-level name of this Part starts with vla_ or VLA_, so that no cell reads a name another Part binds.
"""
from common import md, code, src, video, quiz_cells, exercise_cells

PART = 19
CELLS = []

# ------------------------------------------------------------------------------------------------------ header
CELLS.append(md(r"""
---
# Part 19 · Vision-language-action models

Every learned policy of notebook 4 was handed the state by the simulator: a list of numbers in which the position of
*the cube the task named* had a fixed place. Part 16's pick-and-place policy never had to work out which of the three
cubes is the red one, or where the yellow zone is; the simulator had already read the instruction for it. A robot in
a kitchen gets neither: it gets camera images, a sentence from a person ("put the red cube in the yellow zone"), and
what its own joints report. Turning those three into motor commands with one network is what a
**vision-language-action model** (VLA) does. The large ones (RT-2, OpenVLA, π0, 19.9) start from a vision-language
model pretrained on images and text from the web, and add robot data on top.

This Part builds one small enough to read in one sitting, **TinyVLA**, trained from scratch on the pick-and-place
task of notebook 4. It has the anatomy of the large systems: an image cut into patches, words, and the hand's state
become one sequence of tokens; one transformer reads it; an action head turns what the transformer saw into a chunk
of actions. It has two interchangeable heads, the two ways today's systems produce actions: **as words**, one
discrete token at a time, and **as a flow**, a whole chunk denoised from noise as in Part 18. Then it is measured:
how often it succeeds, whether it reads the sentence, and what happens with a sentence it was never trained on.

**What you build**

* The task as a camera image plus a sentence, and what changes when the simulator no longer reads it for you.
* Tokens for everything: words, image patches and the hand's state; actions as tokens (bins, decoded one at a time),
  and an action chunk compressed in frequency space.
* A flow-matching action head and how many integration steps it needs.
* TinyVLA in one cell; both heads measured on four training tasks, against two state-based baselines; what the
  model does with the instruction; two held-out instructions, and why large models do better on them.

**Notation.** The camera image is 96 × 96 RGB from the tabletop's `agent` camera, pixels scaled to $[0, 1]$. The
hand's state is four numbers: the hand position $(x, y, z)$ in metres in the world frame (x away from the robot's
base, y to its left, z up) and the gripper opening in metres. An action is $a = (dx, dy, dz, \text{grip})$, each in
$[-1, 1]$: the first three move the commanded hand position by up to 2 cm per control step, in the world frame, at
20 steps a second; grip $> 0$ closes the fingers. A **chunk** is $H = 8$ consecutive actions, 32 numbers.
"""))

CELLS.append(video(19))

CELLS.append(code(r"""
VLA_THREADS = torch.get_num_threads()                  # restored at the end of this Part
torch.set_num_threads(min(4, VLA_THREADS))             # a small model: a few threads are as fast as many
from r101.envs.tabletop import (PickPlace, TASKS, PROPRIO, CUBE_COLOURS, ZONE_COLOURS, CUBE_SIZE, ZONE_RADIUS,
                                instruction)
from r101.expert import collect_pick_demos
from r101.learn.vla import (VOCAB, EVAL_SEED_BASE, render_episodes, image_tensor, load_vla, make_chunk_index,
                            cube_patches, tokenize)
VLA_HELD_OUT = [("red", "purple"), ("blue", "yellow")]      # never in the training data
VLA_TRAIN_TASKS = [task for task in TASKS if task not in VLA_HELD_OUT]
print("the six instructions:")
for task in TASKS:
    print(f"   {instruction(task):40s}", "held out" if task in VLA_HELD_OUT else "training")
"""))

# ------------------------------------------------------------------------------------------------------ 19.1
CELLS.append(md(r"""
## 19.1 The task as an image and a sentence

Look again at what Part 16's policy saw: 21 numbers, the environment's 15-number state followed by a one-hot of the
task. The state is ordered **by the task**: hand position and opening, then *the instructed cube's* position, then
*the instructed zone's* centre, then the other two cubes. Put the same layout under another instruction and the
numbers are reshuffled so that the right cube is again in slots 5 to 7. The hardest part of following "put the red
cube in the yellow zone" (find the red cube among three, find the yellow zone) was done by the simulator before the
policy saw anything. That is fine for studying imitation; it is not available on a robot.

A VLA sees what a robot has: an image, a sentence and its own hand. To see that, here are four fresh demonstrations
by the scripted expert of Part 16 (one per training task, from a collector seed the training set does not use),
replayed in the simulator with the `agent` camera rendering every step. `render_episodes` records, for every step,
the image the camera saw, the hand's four numbers, and the expert's clean action for that state: the label a VLA
learns (the expert's moves were perturbed with noise to visit more states, and the labels are its noise-free moves:
DART, named in Part 16's "On a real robot"; Part 16's own policies learned from the noisy executed actions).
"""))

CELLS.append(code(r"""
print("collecting and rendering 4 demonstrations (about 300 camera frames): about 5 to 10 s on the build machine's CPU, under load (a laptop may differ)")
start = time.time()
vla_demos = collect_pick_demos(scaled(4, 2), seed=1919, tasks=VLA_TRAIN_TASKS)
VLA_DEMO = render_episodes(vla_demos, range(len(vla_demos["seed"])))
print(f"done in {time.time() - start:.1f} s: {len(VLA_DEMO['image'])} frames in {len(vla_demos['seed'])} episodes")

def vla_task_of(row):
    '''The (cube, zone) colours of a row of VLA_DEMO.'''
    cube, zone = VLA_DEMO["task"][row]
    return CUBE_COLOURS[cube], ZONE_COLOURS[zone]

VLA_DEMO["text"] = np.stack([tokenize(instruction(vla_task_of(r))) for r in range(len(VLA_DEMO["task"]))])
row = 10
print(f"\nrow {row}:  image {VLA_DEMO['image'][row].shape} {VLA_DEMO['image'][row].dtype}, "
      f"hand (x, y, z, opening) {VLA_DEMO['proprio'][row].round(3) + 0.0}")
print(f"         instruction {instruction(vla_task_of(row))!r}")
print(f"         label (dx, dy, dz, grip) {VLA_DEMO['expert'][row].round(3) + 0.0}")
"""))

CELLS.append(code(r"""
VLA_EP0 = np.flatnonzero(VLA_DEMO["episode"] == 0)        # the rows of the first demonstration
grip = VLA_DEMO["expert"][VLA_EP0, 3] > 0
show = [VLA_EP0[0], VLA_EP0[np.argmax(grip)] + 2, VLA_EP0[-1]]           # the start, just after the grip closes, the end
fig, axes = plt.subplots(1, 3, figsize=(9, 3.4))
for ax, r, what in zip(axes, show, ["first frame", "the fingers have closed", "last frame: placed"]):
    ax.imshow(VLA_DEMO["image"][r], interpolation="nearest")
    ax.set_title(f"step {r - VLA_EP0[0]}: {what}", fontsize=10); ax.axis("off")
fig.suptitle(f"what the model gets: these images and the sentence {instruction(vla_task_of(VLA_EP0[0]))!r}", fontsize=11)
plt.tight_layout(); plt.show()
"""))

CELLS.append(md(r"""
**What to notice.** The camera looks at the table from the far side, so the arm comes in from the top of the image
and world $+y$ points to the right. Each cube is a small square of colour, about ten pixels across; the two zones are
the flat discs. The first frame is the same picture whatever the instruction says: which cube to move and where is
**only in the sentence**. A policy that reads this image and this sentence has to find the cube the sentence names
on its own, which is exactly the work Part 16's state vector had already done.
"""))

# ------------------------------------------------------------------------------------------------------ 19.2
CELLS.append(md(r"""
## 19.2 Everything is a token

A transformer reads a sequence of vectors, its **tokens**, and lets every token look at every other one (attention).
A language model makes its tokens from words. A VLA makes them from everything it is given, so that one transformer
can relate "red" in the sentence to the red patch of the image and to where the hand is.

**Words.** TinyVLA's vocabulary is the ten words its six sentences use, plus a padding entry; `tokenize` turns a
sentence into eight word indices. A large model uses its language model's tokenizer, with tens of thousands of
entries, for the same purpose.
"""))

CELLS.append(src("learn.vla", "tokenize"))

CELLS.append(code(r"""
print("VOCAB:", VOCAB)
print("tokenize('put the red cube in the yellow zone') =", tokenize("put the red cube in the yellow zone"))
print("tokenize('Put the RED cube in the yellow zone') =", tokenize("Put the RED cube in the yellow zone"), "(lower-cased)")
try:
    tokenize("put the orange cube in the yellow zone")
except ValueError as error:
    print("tokenize('put the orange cube ...') raises ValueError:", error)
"""))

CELLS.append(md(r"""
**Image patches.** A vision transformer (Dosovitskiy et al., *An Image is Worth 16x16 Words*, 2020) cuts an image
into square patches and turns each into one token. TinyVLA's patches are 8 × 8 pixels, so its 96 × 96 image becomes
a 12 × 12 grid of 144 patch tokens. Each token comes from a small convolutional **stem**: three convolutions of
stride 2 halve the image three times (96 → 48 → 24 → 12 pixels, with 3 → 32 → 64 → 128 channels) and one more
convolution mixes neighbours, so that each of the 12 × 12 outputs describes one patch and a little of its
surroundings; a linear **projector** turns its 128 numbers into a 192-number token. In a large VLA this is a
pretrained vision encoder (SigLIP, DINOv2) and its projector. A patch also gets fixed sine and cosine features of its
row and column, so that the transformer knows where in the image it was.

Where do the cubes fall on the grid? The simulator knows each cube's pose and the camera's, so the pinhole model of
Part 13 projects a cube's eight corners into the image (`cube_patches`).
"""))

CELLS.append(code(r"""
vla_env = PickPlace(image_size=96)                      # the demonstration's layout, to ask where each cube is
vla_env.reset(seed=int(vla_demos["seed"][0]), task=vla_task_of(VLA_EP0[0]), layout=vla_demos["layout"][0])
fig, ax = plt.subplots(figsize=(4.4, 4.4))
ax.imshow(VLA_DEMO["image"][VLA_EP0[0]], interpolation="nearest", extent=(0, 96, 96, 0))
for k in range(1, 12):
    ax.axhline(8 * k, color="white", lw=0.5, alpha=0.6); ax.axvline(8 * k, color="white", lw=0.5, alpha=0.6)
for colour in CUBE_COLOURS:
    covered = cube_patches(vla_env, colour, 12)
    for r_, c_ in zip(*np.nonzero(covered)):
        ax.add_patch(plt.Rectangle((8 * c_, 8 * r_), 8, 8, fill=False, ec=colour, lw=2))
    print(f"the {colour:5s} cube touches {covered.sum()} of the 144 patches")
ax.set_title("12 × 12 patches of 8 × 8 pixels,\nthe patches each cube touches outlined", fontsize=10); ax.axis("off")
plt.show()
"""))

CELLS.append(md(r"""
**The hand's state** becomes one token: its four numbers, normalised by the training data's mean and spread, through
one linear layer (a large model's "proprioception projector"). And one more token is not an input at all: the
**read-out**, a learned vector that sits at the end of the sequence. Through attention it collects from every other
token what matters for acting now, and both action heads start from its output.

Each token also gets a learned **kind** vector (patch, word, state, read-out, action) and, outside the image, a
learned position vector, so that a word token knows it is the third word and not a patch. The two trained models,
loaded here and used for the rest of this Part, show what the sequence looks like.
"""))

CELLS.append(code(r"""
VLA_FLOW, VLA_FLOW_STORED = load_vla("checkpoints/tinyvla_flow.pt")
VLA_TOKENS, VLA_TOKENS_STORED = load_vla("checkpoints/tinyvla_tokens.pt")
if TRAIN:
    from r101.learn.hub import rebuild_command as vla_rebuild_command
    print(f"TRAIN = True: TinyVLA is not retrained inside the notebook. Each checkpoint took "
          f"{VLA_FLOW_STORED['steps']:,} gradient steps on {VLA_FLOW_STORED['frames']:,} frames rendered from "
          f"{VLA_FLOW_STORED['demonstrations']:,} demonstrations; on a CPU that is many hours (19.6 measures one step "
          f"on this machine). The command that rebuilds a shipped file: {vla_rebuild_command('tinyvla_flow.pt')} "
          f"(or {vla_rebuild_command('tinyvla_tokens.pt')}); it renders the data, trains, evaluates on the final "
          "evaluation seeds and writes the file into checkpoints/ when the run meets the registry's bar. A trial run "
          "with the same settings, which never writes into checkpoints/: python tools/train/nb5_vla.py --head flow "
          f"--demos {VLA_FLOW_STORED['demonstrations']} --shift {VLA_FLOW_STORED['shift']} (or --head tokens). The "
          "cells below load the shipped checkpoints either way.\n")
for name, stored in (("flow", VLA_FLOW_STORED), ("tokens", VLA_TOKENS_STORED)):
    print(f"loaded tinyvla_{name}.pt: {stored['parameters']:,} parameters, {stored['steps']:,} training steps on "
          f"{stored['frames']:,} frames of {stored['demonstrations']:,} demonstrations")
    print(f"   stored success on the training tasks ({stored['eval_seed_kind']} evaluation seeds, "
          f"{stored['episodes_per_task']} episodes per task): {stored['success']:.3f} on "
          f"{stored['evaluation_device']['gpu'].split(',')[0]}, {stored['cpu_reevaluation']['final_seeds']['success']:.3f} "
          f"on {stored['cpu_reevaluation']['machine'].split(',')[0]}")

r = VLA_EP0[0]
with torch.no_grad():
    tokens = VLA_FLOW.embed(image_tensor(VLA_DEMO["image"][r:r + 1]), torch.from_numpy(VLA_DEMO["text"][r:r + 1]),
                            torch.from_numpy(VLA_DEMO["proprio"][r:r + 1]))
G, words = VLA_FLOW.grid, VLA_FLOW.config["max_text"]
print(f"\nthe sequence the transformer reads: {tuple(tokens.shape)} = (batch, tokens, numbers per token)")
print(f"   {G} × {G} = {G * G} patch tokens + {words} word tokens + 1 state token + 1 read-out = {VLA_FLOW.n_prefix} tokens")
print(f"   the token head adds {VLA_TOKENS.n_actions} action tokens ({VLA_TOKENS.horizon} actions × {VLA_TOKENS.act_dim} numbers) after them")
"""))

CELLS.append(md(r"""
**What to notice.** The whole input of a decision is one sequence of 154 vectors of 192 numbers: most of them image
patches, a few words, one hand, one read-out. Nothing in the sequence says "this is the red cube": the model has to
learn that the word "red" and the patches that look red belong together. Notice also how lopsided the sequence is,
144 tokens for the image against 8 for the sentence, and that a cube touches only a handful of the 144 patches
(printed above the grid). Large models see bigger images (OpenVLA reads 224 × 224 pixels), several cameras and longer
instructions, so their sequences run to hundreds of tokens, and the transformer's cost grows with the square of the
length.
"""))

# ------------------------------------------------------------------------------------------------------ 19.3
CELLS.append(md(r"""
## 19.3 Actions as words

If images and words are tokens, the simplest way to get actions out of a language-model backbone is to make them
tokens too, and decode them as the model decodes text. RT-2 (Brohan et al., 2023) did this with a pretrained
vision-language model: it cut each action number into **256 bins of equal width** and wrote the bin's index as a
token of the model's own vocabulary (for its PaLM-E version, by overwriting the 256 least-used tokens). OpenVLA (Kim et al., 2024) does the same, with each dimension's range
set by the 1st and 99th percentile of that dimension in the training data, so that a few outliers do not stretch
the bins. The model then generates the action like a sentence: one token, then the next given the first, and so on.

TinyVLA's token head uses 64 bins over $[-1, 1]$ and writes a chunk of 8 actions as 32 tokens: step 0's $dx, dy,
dz$, grip, then step 1's, and so on. Before you see the package's tokenizer, write your own, with a range per
dimension as OpenVLA's.
"""))

CELLS += exercise_cells("19.1",
    r"""
### Exercise 19.1 · Actions to bins and back

Implement `my_bin_actions(a, low, high, n_bins)` and its inverse `my_unbin_actions(tokens, low, high, n_bins)`.

* `a` is an array of actions, shape `(..., d)`; `low` and `high` are arrays of shape `(d,)`: dimension $j$ is binned
  over its own range from `low[j]` to `high[j]`.
* That range is cut into `n_bins` bins of equal width. `my_bin_actions` returns, as integers, the index of the bin
  each number falls in, from 0 (the bin that starts at `low`) to `n_bins - 1` (the bin that ends at `high`). A number
  on the edge between two bins belongs to the upper one, except `high` itself, which is in the last bin. A number
  below `low` counts as the first bin, one above `high` as the last.
* `my_unbin_actions` returns, for every index, the action number at the **centre** of its bin.
""",
    r"""
def my_bin_actions(a, low, high, n_bins):
    # YOUR CODE HERE
    raise NotImplementedError


def my_unbin_actions(tokens, low, high, n_bins):
    # YOUR CODE HERE
    raise NotImplementedError
""",
    r"""
def _tests(fn):
    low, high = np.array([-0.8, -0.3, 0.1]), np.array([0.6, 0.9, 0.5])      # three ranges, none symmetric about 0
    a = np.random.default_rng(3).uniform(low, high, size=(40, 3))
    width = (high - low) / 10
    tokens = fn(a, low, high, 10)
    assert tokens is not None, "my_bin_actions returns nothing: return the bin indices"
    tokens = np.asarray(tokens)
    assert tokens.shape == a.shape, f"one index per action number: shape {a.shape}, got {tokens.shape}"
    assert np.issubdtype(tokens.dtype, np.integer), "bin indices are integers: convert with .astype(np.int64)"
    want = np.clip(np.floor((a - low) / width), 0, 9)
    assert not np.array_equal(tokens, np.clip(np.floor((a + 1) / 0.2), 0, 9)), (
        "every number was binned over [-1, 1]: dimension j has its own range, low[j] to high[j]")
    assert not np.array_equal(tokens, np.clip(np.round((a - low) / width), 0, 9)), (
        "rounding sends the upper half of every bin to the next one: a number belongs to the bin it lies in "
        "(np.floor), not to the nearest edge")
    assert not np.array_equal(tokens, np.clip(np.floor((a - low) / ((high - low) / 9)), 0, 9)), (
        "n_bins bins over a range are (high - low) / n_bins wide; n_bins - 1 is the number of gaps between n_bins points")
    assert np.array_equal(tokens, want), "not the bin each number lies in: bin k covers low + k w to low + (k + 1) w"
    edges = np.asarray(fn(np.stack([low, high, low - 0.5, high + 0.5]), low, high, 10))
    assert np.all(edges[0] == 0), "low lies at the start of the first bin, index 0"
    assert np.all(edges[1] == 9), "high itself belongs to the last bin, index n_bins - 1, not to a bin n_bins"
    assert np.all(edges[2] == 0) and np.all(edges[3] == 9), (
        "numbers outside [low, high] count as the first or the last bin (np.clip the index)")
    on_edge = np.asarray(fn(np.array([[-0.5, 0.25]]), np.array([-1.0, 0.0]), np.array([1.0, 1.0]), 8))
    assert np.all(on_edge == 2), ("a number exactly on the edge between bins k - 1 and k belongs to bin k, the upper one "
                                  "(here -0.5 in [-1, 1] and 0.25 in [0, 1], 8 bins: both in bin 2)")

    centres = my_unbin_actions(tokens, low, high, 10)
    assert centres is not None, "my_unbin_actions returns nothing: return the bin centres"
    centres = np.asarray(centres, dtype=float)
    assert centres.shape == a.shape, f"one number per index: shape {a.shape}, got {centres.shape}"
    assert not np.allclose(centres, low + tokens * width), (
        "my_unbin_actions returns each bin's lower edge: return its centre, half a bin width further")
    assert np.allclose(centres, low + (tokens + 0.5) * width), "the centre of bin k is low + (k + 1/2) w"
    assert np.all(np.abs(centres - a) <= width / 2 + 1e-12), "the round trip must land within half a bin of the action"
""",
    r"""
def my_bin_actions(a, low, high, n_bins):
    low, high = np.asarray(low, dtype=float), np.asarray(high, dtype=float)
    width = (high - low) / n_bins                                       # one width per dimension
    return np.clip(np.floor((np.asarray(a, dtype=float) - low) / width), 0, n_bins - 1).astype(np.int64)


def my_unbin_actions(tokens, low, high, n_bins):
    low, high = np.asarray(low, dtype=float), np.asarray(high, dtype=float)
    return low + (np.asarray(tokens) + 0.5) * (high - low) / n_bins     # the middle of each bin
""", "my_bin_actions")

CELLS.append(md(r"""
The package's version is the same idea with one range, $[-1, 1]$, for every number (TinyVLA's actions are already
scaled to it), and it works on tensors as well as arrays. The token head uses it for every chunk.
"""))

CELLS.append(src("learn.vla", "ActionTokenizer"))

CELLS.append(md(r"""
**How many bins?** Bins trade two things. The round trip from an action to a token and back loses up to half a bin
width, so more bins mean finer actions. But each bin is a class the model must learn to predict, and the more classes
share the same data, the fewer examples each gets; neighbouring bins also mean almost the same motion, so the model
spends its effort telling apart actions that hardly differ. The next cell counts both on the motion numbers of the
four demonstrations.
"""))

CELLS.append(code(r"""
from r101.learn.vla import ActionTokenizer
motion = VLA_DEMO["expert"][:, :3]                                     # dx, dy, dz of every demonstration step
print(f"{len(motion)} demonstration steps, 3 motion numbers each")
for n in (4, 16, 64, 256):
    tok = ActionTokenizer(n)
    bins = tok.encode(motion)
    worst = np.abs(tok.decode(bins) - motion).max()
    counts = np.concatenate([np.bincount(bins[:, j], minlength=n) for j in range(3)])
    print(f"{n:4d} bins: bin width {2 / n:.4f}, worst round-trip error {worst:.4f}; bins used {np.count_nonzero(counts):3d} "
          f"of {3 * n}, a used bin holds a median of {np.median(counts[counts > 0]):.0f} examples")
"""))

CELLS.append(md(r"""
**What to notice.** Every fourfold increase of the bin count cuts the worst round-trip error by four; at 64 bins it is
0.016 in action units, a third of a millimetre of commanded motion in a step (an action of 1 moves the hand 2 cm).
The price is in the last column: as the bins multiply, the same
data spread over more classes, until a typical bin has been seen only a couple of times. The training set of the
shipped models is about six hundred times larger than these four demonstrations, which is what makes 64 (or RT-2's
256) workable; with little data, fine bins are classes the model has barely seen.
"""))

CELLS += quiz_cells("19.1",
    "A team moves its token head from 256 to 2,048 bins per action number, with the same demonstrations, to make a "
    "dexterous gripper's motion finer. What do they gain, and what do they risk?",
    ["Finer resolution, but each bin sees far fewer examples and its neighbours mean nearly the same motion",
     "Nothing: the model predicts a real number internally anyway, so the bin count only changes the output layer",
     "Faster decoding, because a larger vocabulary lets the model write a whole chunk in fewer tokens",
     "A smoother gripper, at no cost: more classes give cross-entropy more signal per example to learn from"], "A",
    "The round trip from an action to its bin and back loses up to half a bin width, so eight times as many bins give "
    "eight times finer actions. But the same data now spread over eight times as many classes: each bin is seen far "
    "less often, and the model must tell apart neighbouring bins that mean almost the same motion, so the predicted "
    "distribution gets noisy and wrong bins become likely. The model does not predict a real number internally: it "
    "predicts a distribution over the bins, which is exactly what gets harder. The number of tokens per chunk is the "
    "number of action numbers, whatever the bin count, so decoding is not faster. And more classes do not give more "
    "signal per example: each example is still one correct class among many.", shuffle=1)

CELLS.append(md(r"""
### One chunk, token by token

The token head decodes its 32 tokens one after another. Token 0 is predicted from the read-out's output. Then it is
embedded like a word and appended to the sequence, and the next pass predicts token 1 from everything before it;
earlier tokens never see later ones. A cache keeps every layer's keys and values, so each pass after the first runs
the transformer for the one new token only (the next cell is `TinyVLA.token_act` with the probabilities kept).
"""))

CELLS.append(code(r"""
def vla_decode(model, image, text, proprio):
    '''The token head's chunk for one input, as TinyVLA.token_act decodes it (the most likely token at every step),
    with the probability of every bin at every step: (chunk (H, a), tokens (H * a,), probabilities (H * a, n_bins)).'''
    caches = [{} for _ in model.blocks]
    new, tokens, probabilities = model.embed(image, text, proprio), [], []
    with torch.no_grad():
        for i in range(model.n_actions):                              # one pass of the transformer per token
            p = model.to_logits(model.backbone(new, caches)[:, -1]).softmax(dim=1)
            choice = p.argmax(dim=1)
            tokens.append(choice); probabilities.append(p[0])
            new = model.action_words(choice)[:, None] + model.action_position[:, i:i + 1] + model.kind.weight[4]
    tokens = torch.stack(tokens, dim=1)
    return (model.tokenizer.decode(tokens).view(model.horizon, model.act_dim).numpy(), tokens[0].numpy(),
            torch.stack(probabilities).numpy())

vla_close = np.argmax(VLA_DEMO["expert"][VLA_EP0, 3] > 0)      # the step at which the expert closes the fingers
VLA_ROW = VLA_EP0[vla_close - 5]          # five steps earlier: the chunk holds the last descent, the grasp, the lift
vla_input = (image_tensor(VLA_DEMO["image"][VLA_ROW:VLA_ROW + 1]), torch.from_numpy(VLA_DEMO["text"][VLA_ROW:VLA_ROW + 1]),
             torch.from_numpy(VLA_DEMO["proprio"][VLA_ROW:VLA_ROW + 1]))
chunk, tokens, probabilities = vla_decode(VLA_TOKENS, *vla_input)
print("the same chunk as TinyVLA.act:", np.allclose(chunk, VLA_TOKENS.act(*vla_input)[0].numpy()))
VLA_LABEL = VLA_DEMO["expert"][make_chunk_index(VLA_DEMO["episode"], 8)[0][VLA_ROW]]   # the expert's next 8 actions

VLA_NAMES = ["dx", "dy", "dz", "grip"]
fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(12, 4.6), gridspec_kw={"width_ratios": [1.25, 1]})
ax0.imshow(probabilities, aspect="auto", cmap="Greys", vmin=0, vmax=1, extent=(-1, 1, 31.5, -0.5))
ax0.plot(VLA_TOKENS.tokenizer.decode(tokens), np.arange(32), "o", ms=3, color=PALETTE[1], label="decoded bin (the most likely)")
ax0.set_yticks(np.arange(32)); ax0.set_yticklabels([f"step {i // 4} {VLA_NAMES[i % 4]}" for i in range(32)], fontsize=6.5)
finish(ax0, "the 32 decoded tokens: probability of each of the 64 bins", "bin centre (action number)", None)
for j, name in enumerate(VLA_NAMES):
    ax1.plot(np.arange(8), chunk[:, j], "o-", color=PALETTE[j], label=f"{name}, decoded")
    ax1.plot(np.arange(8), VLA_LABEL[:, j], "--", color=PALETTE[j], lw=1)
ax1.set_ylim(-1.1, 1.1)
finish(ax1, "the chunk (lines) against the expert's next 8 actions (dashed)", "step in the chunk", "action number")
ax1.legend(fontsize=8, loc="center left", bbox_to_anchor=(1.01, 0.5))
plt.tight_layout(); plt.show()
print(f"the expert closes the fingers at step {np.argmax(VLA_LABEL[:, 3] > 0)} of the chunk, the decoded chunk at step "
      f"{np.argmax(chunk[:, 3] > 0)}")
print("probability of the decoded bin, per step (rows) and number (columns dx, dy, dz, grip), in %:")
print((probabilities.max(1) * 100).round().astype(int).reshape(8, 4))
"""))

CELLS.append(md(r"""
**What to notice.** Each row is one token's distribution over the 64 bins. Almost every row is a single sharp peak
(the printed probabilities are mostly 100%). The exceptions are tokens of the first two steps and the last step's
$dz$ (every printed value below 90%): their probability spreads over a few neighbouring bins.
Decoded and un-binned, the chunk follows the expert's next eight actions with one slip: it closes the fingers one step
after the expert (grip, right plot) and its lift ($dz$) runs one step behind, and it is fully sure of the late grip
all the same. In closed loop such a slip is corrected when the model plans again from the next image, four actions
later. Two costs are built in: the chunk took **32 passes** of the transformer, one per token, each waiting for the
one before; and every number is one of 64 values, in bins 2/64 ≈ 0.03 wide in action units.
"""))

CELLS.append(code(r"""
def vla_time(model, repeats):
    '''Median seconds per chunk for one input on one CPU thread (the flow head with its 10 Euler steps).'''
    threads, times = torch.get_num_threads(), []
    torch.set_num_threads(1)
    try:
        for k in range(repeats + 1):
            start = time.perf_counter()
            model.act(*vla_input, generator=torch.Generator().manual_seed(k) if model.head == "flow" else None)
            times.append(time.perf_counter() - start)
    finally:
        torch.set_num_threads(threads)
    return float(np.median(times[1:]))                     # the first call warms up

print("timing both heads, one chunk at a time on one CPU thread: about 1 to 2 s on the build machine's CPU, under load (a laptop may differ)")
for name, model, stored in (("tokens", VLA_TOKENS, VLA_TOKENS_STORED), ("flow", VLA_FLOW, VLA_FLOW_STORED)):
    here = vla_time(model, scaled(15, 2))
    built = stored["inference"]
    print(f"{name:6s} head: {1000 * here:6.1f} ms per chunk here; on the build machine {1000 * built['cpu']['seconds']:.1f} ms "
          f"on its CPU and {1000 * built['cuda']['seconds']:.1f} ms on its GPU (stored, batch 1)")
print("\nwhat the build machine was:\n  ", VLA_FLOW_STORED["inference_measured_on"]["cpu"].split(";")[0], "\n  ",
      VLA_FLOW_STORED["inference_measured_on"]["cuda"].split(" (")[0])
"""))

CELLS.append(md(r"""
**What to notice.** Token by token is several times slower than the flow head of 19.4, here and on the build
machine. On the build machine's GPU the token head is even *slower* than on its CPU: each of the 32 passes processes
a single token, far too little work to fill a GPU, so the time goes to launching many tiny computations one after
another. Large models live with this by predicting single actions (OpenVLA) or few actions per decision, and by
running their backbones on large GPUs; RT-2's largest version ran at one to three decisions a second. The other cure
is fewer tokens per chunk, which is where frequency space comes in.

### Compressing a chunk in frequency space

Neighbouring actions of a smooth motion are nearly equal. At a high control rate (π0 controls some robots at 50 Hz
with chunks of 50 actions) per-number bins turn a chunk into hundreds of tokens, each predictable from the one before
it, which also gives next-token training little to learn. **FAST** (Pertsch et al., 2025) instead takes each action
dimension of the chunk through a **discrete cosine transform** (DCT): it rewrites the sequence as a sum of cosines of
increasing frequency. Smooth motion lives in the first few coefficients and the rest are near zero. FAST then scales
and rounds the coefficients to integers (most become 0), lists the low frequencies of all dimensions first, and
compresses the integers with byte-pair encoding, the same compression language models use to build their
vocabularies. Here is the transform and the simplest compression, keeping the lowest frequencies:
"""))

CELLS.append(src("learn.vla", "dct_matrix", "compress_chunk"))

CELLS.append(code(r"""
whole = VLA_DEMO["expert"][VLA_EP0]                              # the first demonstration's actions, every step
H = len(whole)
print(f"one demonstration: {H} steps × 4 numbers = {4 * H} numbers;  DCT matrix orthonormal:",
      np.allclose(dct_matrix(H) @ dct_matrix(H).T, np.eye(H)))
keeps = [k for k in (1, 2, 4, 8, 16, 32, H) if k <= H]
errors = np.array([np.abs(compress_chunk(whole, k)[1] - whole).mean(0) for k in keeps])   # (len(keeps), 4)

fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(12, 3.6))
for j, name in enumerate(VLA_NAMES):
    ax0.plot(keeps, errors[:, j], "o-", color=PALETTE[j], label=name)
ax0.set_xscale("log", base=2)
finish(ax0, "mean reconstruction error against coefficients kept", f"coefficients kept per number (of {H})", "mean |error|")
k8 = compress_chunk(whole, 8)[1]
for j in (2, 3):
    ax1.plot(whole[:, j], color=PALETTE[j], lw=2, label=f"{VLA_NAMES[j]}, the demonstration")
    ax1.plot(k8[:, j], "--", color=PALETTE[j], lw=1.5, label=f"{VLA_NAMES[j]}, 8 coefficients")
finish(ax1, "two of the four numbers, rebuilt from 8 coefficients", "step", "action number")
ax1.legend(fontsize=8, loc="upper left")
plt.tight_layout(); plt.show()
for k, e in zip(keeps, errors):
    print(f"keep {k:3d} of {H}: mean error dx {e[0]:.3f}  dy {e[1]:.3f}  dz {e[2]:.3f}  grip {e[3]:.3f}")
"""))

CELLS.append(md(r"""
**What to notice.** Keeping all coefficients rebuilds the demonstration exactly (the last line: the transform loses
nothing). With an eighth of them, the slow motion of $dx$ and $dy$ is already close, while the grip, which jumps from
open to closed and back, is rebuilt as a wobbly ramp: a jump needs every frequency, which is why FAST rounds the
coefficients instead of dropping the high ones, and keeps whatever is large. The expert's own motion is not very
smooth either (it slows down sharply as it arrives, Part 16), so this demonstration needs more coefficients than a
teleoperated arm would. The idea to keep: in frequency space a chunk is a short list of numbers that matter, and a
token head that writes those instead of every action writes far fewer tokens.
"""))

# ------------------------------------------------------------------------------------------------------ 19.4
CELLS.append(md(r"""
## 19.4 Actions as a flow

The other way out of the transformer keeps actions continuous. π0 (Black et al., 2024) adds to its vision-language
backbone (PaliGemma, 3 billion parameters) an **action expert**: a second, smaller network (about 300 million
parameters) that turns noise into a chunk of 50 actions by **flow matching**, Part 18's method, conditioned on what
the backbone made of the images, the sentence and the robot's state. It integrates with 10 Euler steps.

TinyVLA's flow head is the same idea at a small size. Its velocity network is an MLP that reads the noisy chunk (32
numbers), the time $t$ (as sine and cosine features) and the read-out token's output (192 numbers), and predicts a
velocity. As in Part 18, $t = 0$ is noise and $t = 1$ the data: training picks a demonstrated chunk $x_1$, noise
$x_0$ and a time $t$, forms $x_t = (1 - t)\,x_0 + t\,x_1$, and regresses the velocity $x_1 - x_0$ by squared error;
sampling starts from noise and takes Euler steps $x \leftarrow x + v_\theta(x, t)/n$ up to $t = 1$ ($\theta$: the
network's weights, as in Parts 16 to 18). One change from Part 18, taken from π0: the training times are not uniform
but lean towards the noisy end, because near $t = 1$ the noisy chunk already shows the answer and the loss there can
be lowered without looking at the image (the docstring of `TinyVLA.flow_loss` in 19.5). The whole chunk comes out together, after **one** pass of the transformer and a few
passes of the small velocity network.
"""))

CELLS.append(code(r"""
def vla_flow_trace(model, image, text, proprio, generator, steps=10):
    '''TinyVLA.flow_act for one input, keeping the chunk after every Euler step: (steps + 1, H, a), noise first.'''
    with torch.no_grad():
        summary = model.prefix(image, text, proprio)[:, -1]            # the transformer runs once
        x = torch.randn(1, model.n_actions, generator=generator)
        trace = [x.clone()]
        for i in range(steps):
            x = x + model.flow_velocity(x, torch.full((1,), i / steps), summary) / steps
            trace.append(x.clone())
    return torch.cat(trace).view(steps + 1, model.horizon, model.act_dim).numpy()

traces = np.stack([vla_flow_trace(VLA_FLOW, *vla_input, torch.Generator().manual_seed(k)) for k in range(6)])
fig, axes = plt.subplots(1, 4, figsize=(13, 3.4), sharey=True)
for j, ax in enumerate(axes):
    for k in range(6):
        ax.plot(traces[k, 0, :, j], ":", color=PALETTE[6], lw=1, alpha=0.4, label="noise (step 0 of 10)" if k == 0 else None)
        ax.plot(traces[k, 5, :, j], color=PALETTE[6], lw=1, alpha=0.7, label="after 5 of 10 Euler steps" if k == 0 else None)
        ax.plot(np.clip(traces[k, -1, :, j], -1, 1), color=PALETTE[1], lw=1.5, label="after 10 steps" if k == 0 else None)
    ax.plot(VLA_LABEL[:, j], "--", color=INK, lw=1.5, label="the expert's next 8 actions")
    ax.set_ylim(-2.6, 2.6)
    finish(ax, VLA_NAMES[j], "step in the chunk", "action number" if j == 0 else None, legend=False)
axes[0].legend(fontsize=7, loc="lower left")
fig.suptitle("six noise draws turned into a chunk by the flow head (the same input as the token head's above)", fontsize=10)
plt.tight_layout(); plt.show()
spread = traces.std(axis=0).mean(axis=(1, 2))           # how far apart the six draws are, after each Euler step
print("spread of the six draws (mean standard deviation of a number) after each Euler step:", spread.round(2))
closing = [int(np.argmax(t[-1, :, 3] > 0)) if (t[-1, :, 3] > 0).any() else "never" for t in traces]
print("step of the chunk at which each draw closes the fingers:", closing, "; the expert:", int(np.argmax(VLA_LABEL[:, 3] > 0)))
"""))

CELLS.append(md(r"""
**What to notice**

* The six draws start as six unrelated noise curves (dotted) and come together steadily: their spread falls by
  about the same amount at every Euler step (the first printed line), as it should on straight paths from noise to
  data, and is still large halfway (thin lines).
* In $dx$ and $dy$ all six end on the expert's next moves. In $dz$ and grip they end on *different* chunks: this frame
  is five steps before the grasp, and the draws disagree about **when** to close the fingers and start lifting (the
  second printed line). Each draw is one timing; the token head above picked one too, by taking the most likely bin
  at every step. Seen from one frame, the moment of the grasp is uncertain by a step or two, and a generative head
  represents that uncertainty instead of hiding it; this is Part 18's reason for sampling, at a small scale.
* Its other advantages here are plainer: continuous numbers instead of bins, and one pass of the transformer instead
  of 32.

**How many Euler steps?** π0 uses 10, as TinyVLA does. Fewer steps cost less, and Part 18 showed what one step gives
when the velocity is learned perfectly: $x_0 + v(x_0, 0)$ is the average of the possible answers, whatever the noise
$x_0$. Two measurements on the four demonstrations: how far each step count's chunks lie from the expert's labels, on
every frame; and whether a single Euler step still completes the task, in closed loop, one episode per training task.
"""))

CELLS.append(code(r"""
with torch.no_grad():
    vla_summary = VLA_FLOW.prefix(image_tensor(VLA_DEMO["image"]), torch.from_numpy(VLA_DEMO["text"]),
                                  torch.from_numpy(VLA_DEMO["proprio"]))[:, -1]           # one transformer pass per frame
vla_chunk_rows, VLA_CHUNK_PAD = make_chunk_index(VLA_DEMO["episode"], 8)
VLA_LABELS = VLA_DEMO["expert"][vla_chunk_rows]                                                    # (frames, 8, 4)

def vla_chunk_error(chunks):
    '''Mean |chunk - the expert's next 8 actions| over the frames, without the steps past an episode's end.'''
    return float(np.abs(chunks - VLA_LABELS)[~VLA_CHUNK_PAD].mean())

def vla_flow_chunks(n, seed):
    '''The flow head's chunks on every frame after n Euler steps, from noise drawn with `seed`: (frames, 8, 4).'''
    x = torch.randn(len(VLA_LABELS), 32, generator=torch.Generator().manual_seed(seed))
    with torch.no_grad():
        for i in range(n):
            x = x + VLA_FLOW.flow_velocity(x, torch.full((len(x),), i / n), vla_summary) / n
    return x.clamp(-1, 1).view(-1, 8, 4).numpy()

print("the flow head at six step counts and the token head, on every frame of the four demonstrations: about 5 to "
      "10 s on the build machine's CPU, under load (a laptop may differ)")
step_counts = (1, 2, 3, 5, 10, 20)
flow_errors = [vla_chunk_error(vla_flow_chunks(n, 0)) for n in step_counts]          # one noise draw per frame
with torch.no_grad():
    token_error = vla_chunk_error(VLA_TOKENS.act(image_tensor(VLA_DEMO["image"]), torch.from_numpy(VLA_DEMO["text"]),
                                                 torch.from_numpy(VLA_DEMO["proprio"])).numpy())
fig, ax = plt.subplots(figsize=(6.5, 3.2))
ax.plot(step_counts, flow_errors, "o-", color=PALETTE[6], label="flow head")
ax.axhline(token_error, color=PALETTE[1], ls="--", label="token head (32 passes)")
ax.set_xscale("log"); ax.set_xticks(step_counts); ax.set_xticklabels(step_counts)
finish(ax, f"chunk error on {len(VLA_LABELS)} frames of the four demonstrations", "Euler steps", "mean |chunk - expert|")
plt.show()
def vla_steps_label(n):
    return f"{n} Euler step" + ("s" if n > 1 else "")

for n, e in zip(step_counts, flow_errors):
    print(f"{'flow, ' + vla_steps_label(n) + ':':<23}mean error {e:.4f}")
print(f"{'tokens:':<23}mean error {token_error:.4f}")
print("\n16 noise draws on every frame instead of one:")
for n in (1, 2, 10):
    draws = np.stack([vla_flow_chunks(n, seed) for seed in range(16)])                  # (16, frames, 8, 4)
    print(f"   {vla_steps_label(n) + ':':<16}the draws differ by {draws.std(axis=0)[~VLA_CHUNK_PAD].mean():.3f} "
          f"(standard deviation of a number between draws); the mean of the 16 chunks has error "
          f"{vla_chunk_error(draws.mean(axis=0)):.4f}")
"""))

CELLS.append(md(r"""
**What to notice.** One Euler step lands furthest from the labels, and the last three lines say why. One step would
give the regression answer, the same chunk whatever the noise, only if the velocity at $t = 0$ were learned
perfectly. This network's is not: its one-step chunks still differ from draw to draw, by more than its two-step ones,
so a single step keeps part of its starting noise and has no later step to correct it. Averaging 16 one-step draws
removes much of that noise, and the error drops.

Two or three steps land closest, and from there the error creeps *up* with more steps. That is not a worse model. A
frame does not show everything that shaped the expert's next moves (each demonstration drew its own speed and approach
height), so the labels of similar frames differ, and an error against one label is smallest for a cautious,
average-like answer: more steps carry each sample further towards one particular, sharper chunk, and the draws move
apart again (ten steps against two). The mean of 16 draws at two or at ten steps, an average-like answer, lands
closer than any single draw. So the error against labels cannot rank the step counts. At every step count from two
on, the flow head's chunks sit closer to the labels than the token head's. The test that does rank them is the task
itself, in closed loop:
"""))

CELLS.append(code(r"""
from r101.learn.vla import tokenize as vla_tokenize    # the same function, under a name that says whose it is

def vla_episode(model, sentence, task, seed, max_steps=200, steps=10):
    '''One episode of `model` reading `sentence` on the layout of `seed`, judged as task (cube, zone). Like evaluate_vla:
    plan a chunk of 8, run its first 4, plan again; the flow head draws its noise from a generator seeded with `seed`.
    Returns a dict: frames (what the camera saw), hand (positions), success, reason, steps, and which cube was lifted
    first ("lifted", None if none) and the zone it ended in ("left_in": a zone colour, "neither" or None).'''
    env = PickPlace(image_size=model.image_size, max_steps=max_steps)
    obs = env.reset(seed=seed, task=task)
    text = torch.from_numpy(vla_tokenize(sentence, model.config["max_text"]))[None]
    generator = torch.Generator().manual_seed(seed) if model.head == "flow" else None
    frames, hand, lifted, done = [obs["image"]], [env.hand_position()], None, False
    while not done:
        chunk = model.act(image_tensor(obs["image"]), text, torch.from_numpy(obs["state"][PROPRIO])[None],
                          generator=generator, steps=steps)[0].numpy()
        for action in chunk[:4]:
            obs, _, done, info = env.step(action)
            frames.append(obs["image"]); hand.append(env.hand_position())
            if lifted is None:                             # the first cube whose centre rises 2 cm off the table
                lifted = next((c for c in CUBE_COLOURS if env.cube_position(c)[2] > CUBE_SIZE / 2 + 0.02), None)
            if done:
                break
    left_in = None
    if lifted is not None:
        gaps = {z: np.linalg.norm(env.cube_position(lifted)[:2] - env.zone_xy(z)) for z in ZONE_COLOURS}
        left_in = min(gaps, key=gaps.get) if min(gaps.values()) < ZONE_RADIUS else "neither"
    return dict(frames=np.array(frames), hand=np.array(hand), success=bool(info["success"]), reason=info["reason"],
                steps=env.steps, lifted=lifted, left_in=left_in)

VLA_FRESH = EVAL_SEED_BASE + 19_000                     # layouts no evaluation of the shipped models used
print("one episode per training task with a single Euler step: about 5 to 10 s on the build machine's CPU, under load (a laptop may differ)")
for k, task in enumerate(VLA_TRAIN_TASKS[:scaled(4, 1)]):
    run = vla_episode(VLA_FLOW, instruction(task), task, VLA_FRESH + k, max_steps=scaled(200, 8), steps=1)
    print(f"   {instruction(task):38s} 1 Euler step: {'success' if run['success'] else 'failed (' + run['reason'] + ')'} "
          f"after {run['steps']} steps")
"""))

CELLS.append(md(r"""
**What to notice.** With a single Euler step, close to regression of the chunk (Part 18; not exactly, as the draws
above showed), the flow head still puts the cube in the zone every time here (a handful of episodes, so this says that
many steps are not what makes the task work, not that one step is as good as ten in general). That is this Part's own
observation. Here, with chunks of 8 planned again every 4 steps (0.2 s), the draws differ only in the timing of the
grasp, so an averaged chunk is good enough and feedback corrects the rest. It is not a rule about regressing chunks on
this task: Part 17's chunk regression (a network that reads the state, with chunks of 16 steps run 8 steps blind)
printed a success of 0.61 on it. Large VLAs keep a generative head for tasks whose answers really differ (a cloth can
be grasped at many points, a box opened from either side), where an average of two good grasps is a bad one.
"""))

CELLS += quiz_cells("19.2",
    "A team's VLA must output chunks of 50 actions of 7 numbers each. Head 1 writes them as binned tokens, one per "
    "number; head 2 is a flow-matching action expert with 10 Euler steps. Why can head 2 deliver a chunk with far "
    "fewer passes of the large backbone?",
    ["The flow head reads the backbone's output once and refines all 350 numbers together in its small network",
     "Flow matching needs no backbone: the action expert turns noise into actions from the images by itself",
     "Each binned token holds a whole action, so head 1 needs 50 passes, and the flow head needs exactly 10 of them",
     "The flow head is cheaper per pass but needs a backbone pass per Euler step, so 10 passes against 350 tokens"],
    "A",
    "Token decoding is autoregressive: token i is predicted from the tokens before it, so 350 numbers need 350 "
    "sequential passes of the backbone (with a cache, each pass handles one new token, but they cannot run in "
    "parallel). The flow head runs the backbone once to read the images, the sentence and the state, then integrates "
    "all 350 numbers together through its own, much smaller network, 10 times. It does need the backbone: its "
    "velocity is conditioned on the backbone's output, which is computed once, not once per Euler step. And a binned "
    "token holds one number, not a whole action, so head 1 needs 350 passes, not 50.", shuffle=4)

# ------------------------------------------------------------------------------------------------------ 19.5
CELLS.append(md(r"""
## 19.5 The model in one cell

Here is the whole of TinyVLA, after the pieces it is built from: `time_embedding` (the flow time's sine and cosine
features, like Part 18's but at other frequencies), `grid_position` (the patches' row and column features) and
`Block` (one transformer layer). Read the class with the anatomy of a large VLA in mind: `stem` and `projector` are
the **vision encoder**; `words` the **language tokens**; `state` the **proprioception projector**; `readout` the query
the heads read; `blocks` the **backbone**; and either the action tokens (`action_words`, `to_logits`, `token_act`) or the **action
expert** (`velocity`, `flow_loss`, `flow_act`).
"""))

CELLS.append(src("learn.vla", "time_embedding", "grid_position", "Block", "TinyVLA"))

CELLS.append(code(r"""
def vla_parameters(model, *prefixes):
    return sum(p.numel() for name, p in model.named_parameters() if name.startswith(prefixes))

for name, model in (("flow", VLA_FLOW), ("tokens", VLA_TOKENS)):
    parts = {"vision encoder (stem, projector)": vla_parameters(model, "stem", "projector"),
             "words, state, read-out, positions, kinds": vla_parameters(model, "words", "state", "readout", "position", "kind"),
             "backbone (4 transformer layers)": vla_parameters(model, "blocks", "norm"),
             "action head": vla_parameters(model, "action_words", "action_position", "to_logits", "velocity")}
    total = sum(p.numel() for p in model.parameters())
    print(f"{name} model, {total:,} parameters:")
    for part, n in parts.items():
        print(f"   {part:42s} {n:9,d}  ({100 * n / total:4.1f}%)")
"""))

CELLS.append(md(r"""
**What to notice.** The two models differ only in their heads; the backbone holds most of the parameters in both,
and the vision encoder about a tenth. In a large VLA the proportions shift towards the backbone even more (π0:
3 billion parameters of vision-language model against 300 million of action expert), and almost all of it was
pretrained on the web before it saw a robot.

Now count what you read. The cost of a VLA's decision depends on how many tokens the backbone attends over and how
many times it runs.
"""))

CELLS += exercise_cells("19.2",
    r"""
### Exercise 19.2 · Count the tokens

Implement `my_count_tokens(image_size, patch, text_len, horizon, act_dim, head)` for a TinyVLA built with these
settings, returning a pair `(longest, passes)` for producing **one chunk** with `act`:

* `longest`: the number of tokens in the longest sequence that the backbone's attention runs over (for the token
  head, the prefix plus the action tokens held in the cache by the last pass);
* `passes`: how many times `act` runs the backbone.

`head` is `"flow"` or `"tokens"`; `text_len` is the model's `max_text`. Work it out from the code in 19.5 (the prefix
in `embed`, the decoding loop in `token_act`, the integration in `flow_act`), not from the shipped model's numbers:
the tests build small models with other settings and count what they actually do.
""",
    r"""
def my_count_tokens(image_size, patch, text_len, horizon, act_dim, head):
    # YOUR CODE HERE
    raise NotImplementedError
""",
    r"""
def _tests(fn):
    def measured(image_size, patch, text_len, horizon, act_dim, head):
        '''Build a small TinyVLA and count, while it acts once, its backbone passes and the longest attention.'''
        torch.manual_seed(0)
        model = TinyVLA(image_size=image_size, patch=patch, d_model=16, n_layers=1, n_heads=1, horizon=horizon,
                        act_dim=act_dim, max_text=text_len, head=head)
        block, seen = model.blocks[0], []
        plain = block.forward
        def counting(x, blocked=None, cache=None):
            out = plain(x, blocked, cache)
            seen.append(cache["k"].shape[2] if cache is not None else x.shape[1])
            return out
        block.forward = counting
        model.act(torch.zeros(1, 3, image_size, image_size), torch.zeros(1, text_len, dtype=torch.long),
                  torch.zeros(1, 4), steps=4)
        return max(seen), len(seen)

    for case in [(32, 4, 5, 3, 2), (48, 8, 7, 5, 3)]:
        prefix = (case[0] // case[1]) ** 2 + case[2] + 2
        for head in ("flow", "tokens"):
            got = fn(*case, head)
            assert got is not None, "return the pair (longest, passes)"
            assert len(tuple(got)) == 2, "return two numbers: (longest, passes)"
            longest, passes = (int(v) for v in got)
            want = measured(*case, head)
            args = ", ".join(map(str, case)) + f", {head!r}"
            your_prefix = longest - (case[3] * case[4] - 1 if head == "tokens" else 0)
            assert your_prefix not in (prefix - 1, prefix - 2), (
                f"({args}): the prefix ends with one state token and one read-out token: count both")
            assert longest != (case[0] // case[1]) + case[2] + 2, (
                f"({args}): an image of S pixels in patches of p pixels has (S / p) × (S / p) patches, not S / p")
            if head == "flow":
                assert passes not in (10, 11), (f"({args}): the Euler steps run the small velocity network, not the "
                                                "backbone: flow_act runs the prefix through the backbone once")
                assert longest != prefix + case[3] * case[4], (
                    f"({args}): the flow head's noisy chunk never enters the backbone; it goes to the velocity network "
                    "together with the read-out's output")
            else:
                n = case[3] * case[4]
                assert passes != case[3], f"({args}): one token per action *number*: horizon × act_dim of them"
                assert longest != prefix + n, (f"({args}): the last token decoded is an output only; it is never fed back "
                                               "into the backbone")
                assert passes != n + 1, f"({args}): the first pass reads the whole prefix and already predicts token 0"
            assert (longest, passes) == want, (f"({args}): the model's longest attention runs over {want[0]} tokens and "
                                               f"it runs the backbone {want[1]} time(s); you said {longest} and {passes}")
""",
    r"""
def my_count_tokens(image_size, patch, text_len, horizon, act_dim, head):
    prefix = (image_size // patch) ** 2 + text_len + 2     # patches, words, the state token, the read-out
    if head == "flow":
        return prefix, 1                                    # the backbone runs once; the Euler steps run the small MLP
    n = horizon * act_dim                                   # one token per number of the chunk
    return prefix + n - 1, n                                # token i is fed back to predict token i + 1, the last never
""", "my_count_tokens")

# ------------------------------------------------------------------------------------------------------ 19.6
CELLS.append(md(r"""
## 19.6 Results

**How the shipped models were trained** (stored in each file, printed below): 2,400 demonstrations of the four
training tasks by the noisy expert, replayed to render every frame (about 168,000), with the expert's clean actions as
labels; images shifted at random by up to one pixel as augmentation; 24,000 gradient steps of 128 frames. **How they
were measured:** 20 fresh layouts per task, from seeds no demonstration uses (the "final" evaluation seeds, meant to
be used once per model after its settings had been chosen on other, "development" seeds; the token head is the one
exception, printed below), with the receding horizon of Part 17:
plan a chunk of 8, run its first 4, plan again. An episode succeeds when the named cube rests in the named zone with
the fingers open, within 200 steps (10 s). The stored rates were measured on the build machine's GPU; the same
evaluation was repeated on its CPU, and both are printed below.

For reference, two policies without a camera, trained on the same demonstrations and labels (small MLPs, one action
at a time):

* **target-state**: Part 16's view. It is handed the instructed cube's position, the instructed zone and the other
  cubes, so the simulator has done the reading.
* **full-state**: all three cubes' positions in a fixed colour order (red, green, blue), both zones' centres in a
  fixed order, and one-hots of the instructed colours. It must work out which cube the words mean, as the image
  models must, but it is given exact positions instead of pixels.
"""))

CELLS.append(code(r"""
import textwrap                                              # to print the stored descriptions in lines
VLA_BASELINES = VLA_FLOW_STORED["baselines_final_seeds"]      # the same entries are stored in both files
vla_rows = {"TinyVLA, flow head": VLA_FLOW_STORED, "TinyVLA, token head": VLA_TOKENS_STORED,
            "target-state MLP": VLA_BASELINES["target-state"][2400], "full-state MLP": VLA_BASELINES["full-state"][2400]}
for name, s in (("flow", VLA_FLOW_STORED), ("tokens", VLA_TOKENS_STORED)):
    labels = {"expert": "the expert's clean actions", "executed": "the executed actions"}[s["labels"]]
    print(f"{name:6s} head trained on {s['demonstrations']:,} demonstrations ({s['frames']:,} frames; labels: {labels}), "
          f"images shifted by up to {s['shift']} pixel(s), {s['steps']:,} steps of {s['batch_size']} frames")
VLA_DEVICE_NAME = {"cuda": "GPU", "cpu": "CPU"}
print("\nsuccess on the four training tasks, 20 episodes per task (stored; final evaluation seeds; evaluated on the "
      "build machine's GPU or CPU)\n")
print(f"{'':27s}" + "".join(f"{c[0]}->{z[0]:7s}" for c, z in VLA_TRAIN_TASKS) + "  mean")
for name, stored in vla_rows.items():
    where = stored["evaluation_device"]["device"] if "evaluation_device" in stored else stored["device"]
    print(f"{name + ', ' + VLA_DEVICE_NAME[where]:27s}" + "".join(f"{stored['per_task'][instruction(t)]:<10.2f}"
                                                                for t in VLA_TRAIN_TASKS) + f"  {stored['success']:.3f}")
    if "cpu_reevaluation" in stored:                    # the same evaluation of the same weights, on the CPU
        cpu = stored["cpu_reevaluation"]["final_seeds"]
        print(f"{'   the same, on its CPU':27s}" + "".join(f"{cpu['per_task'][instruction(t)]:<10.2f}"
                                                         for t in VLA_TRAIN_TASKS) + f"  {cpu['success']:.3f}")
print("\n(r->y is 'put the red cube in the yellow zone', and so on)")
for name, stored in (("flow", VLA_FLOW_STORED), ("token", VLA_TOKENS_STORED)):
    differ = stored["cpu_reevaluation"]["final_seeds"]["tasks_that_differ"]
    print(f"the {name} head on the CPU against the GPU: the same number of successes on every task" + "".join(
          f" but {task!r}, {d['cpu_successes']} of {d['episodes']} against {d['stored_successes']}"
          for task, d in differ.items()))
tie = VLA_TOKENS_STORED["cpu_reevaluation"]["final_seeds"]["gpu_like"]["outcomes_that_differ"][0]
print(f"   (with the GPU's rounding imitated on the CPU, the one episode that changes is {tie['instruction']!r} number "
      f"{tie['episode']}:\n    at one step its two most likely action tokens are "
      f"{tie['smallest_logit_margin_there']['cpu']:.4f} apart in score, and the rounding picks the other one)")
for kind in ("target-state", "full-state"):
    print(textwrap.fill(f"{kind} MLP: " + VLA_BASELINES[kind][2400]["sees"], 116, initial_indent="\n",
                        subsequent_indent="   "))
earlier = VLA_TOKENS_STORED["earlier_final_runs"][0]
print(textwrap.fill(
    f"the token head's earlier final run, at a shift of {earlier['shift']} pixels: {earlier['success']:.3f} on the "
    f"training tasks, {earlier['held_out_success']:.3f} held out, on the same {earlier['eval_seed_kind']} evaluation "
    "seeds. It missed the success a head then had to reach to be shipped. The token head's bar was then made "
    f"'{VLA_TOKENS_STORED['bar_ruling']['means']}' (it ships as the comparison, not as the model to use), and the "
    f"shift the development seeds chose, {VLA_TOKENS_STORED['shift']} pixel, was trained and evaluated on the final "
    "seeds once more: the shipped file, stored whatever its result.", 116, initial_indent="\n", subsequent_indent="   "))
"""))

CELLS.append(md(r"""
**What to notice**

* The flow head completes every one of its 80 training-task episodes; the token head most of them (the per-task
  columns). Both read an image and a sentence and nothing else about the cubes.
* The device hardly matters: on the build machine's CPU the flow head scores exactly what it scored on the GPU, and
  the token head wins one more episode. That one episode turns on a near-tie. The token head takes the most likely
  token at every step, and where two tokens score almost the same, the slightly different rounding of a GPU (which
  computes some of the image encoder's convolutions with fewer bits) can pick the other one; the closed loop then
  turns one different token into a different episode. The flow head has no such choice to tip. Another computer may
  tip other near-ties in the same way (a Mac was not tested).
* The target-state MLP, which never has to find anything, is perfect too, and the full-state MLP, which must tie the
  colour words to the right positions but sees them exactly, very nearly so. On the training tasks, reading the
  scene from pixels costs these image models little.
* The token head was trained twice to its final evaluation (the last printed paragraph): with images shifted by up
  to four pixels it succeeded in a third of the episodes; with one pixel, chosen on the development seeds, in nine
  of ten (both evaluated on the GPU). Both runs are stored, because the second used the final seeds a second time for
  that head.
"""))

CELLS.append(md(r"""
Here are both heads on four fresh layouts, one per training task, on your machine. Four episodes are an anecdote,
not a measurement: they show what success and failure look like. How often each happens takes many episodes, and,
as the cell's last lines show, even 80 depend on which layouts they are.
"""))

CELLS.append(code(r"""
print(f"both heads on fresh layouts here, one episode per training task: about {scaled(30, 3)} to {scaled(45, 5)} s "
      "on the build machine's CPU, under load (a laptop may differ);\na failed episode runs the full 10 s of simulated time")
vla_live = {}
for name, model in (("flow", VLA_FLOW), ("tokens", VLA_TOKENS)):
    vla_live[name] = [vla_episode(model, instruction(task), task, VLA_FRESH + 100 + k, max_steps=scaled(200, 8))
                      for k, task in enumerate(VLA_TRAIN_TASKS[:scaled(4, 1)])]
    for task, run in zip(VLA_TRAIN_TASKS, vla_live[name]):
        print(f"   {name:6s} head, {instruction(task)!r}: " + ("success" if run["success"] else run["reason"])
              + f" after {run['steps']} steps")
for name, stored in (("flow", VLA_FLOW_STORED), ("tokens", VLA_TOKENS_STORED)):
    wins, n = sum(run["success"] for run in vla_live[name]), len(vla_live[name])
    print(f"{name:6s} head: {wins} of {n} here; stored over 80 episodes on the final evaluation seeds: "
          f"{stored['success']:.3f} on the build machine's GPU, {stored['cpu_reevaluation']['final_seeds']['success']:.3f} "
          "on its CPU")

layouts = VLA_TOKENS_STORED["layout_dependence"]                 # the token head on three ranges of layouts (stored)
print("\nthe token head on the four training tasks on the build machine's CPU, 20 fresh layouts per range (stored):")
for key, what in (("final", "the final evaluation seeds"), ("development", "the development seeds"),
                  ("part19_live", "this check's range (its first four layouts above)")):
    r = layouts["ranges"][key]
    print(f"   {what:50s} {r['successes']:3d} of {r['episodes']} = {r['success']:.3f}")
pooled = layouts["pooled"]
print(f"   {'all three':50s} {pooled['successes']:3d} of {pooled['episodes']} = {pooled['success']:.3f}")
live = layouts["part19_live_layouts"]
print("   this check's four episodes there: " + ", ".join(e["reason"] for e in live) + " (the same with the GPU's rounding "
      "imitated)")
hard = layouts["hardest_layouts"]
print(f"   on three of the four layouts (all four tasks on each) it fails {hard['failures']} of {hard['episodes']} "
      f"episodes; on the other 17 layouts of the range {hard['failures_on_the_other_17_layouts']} of "
      f"{hard['episodes_on_the_other_17_layouts']}")
for name, head, stored in (("flow", "flow", VLA_FLOW_STORED), ("tokens", "token", VLA_TOKENS_STORED)):
    wins, n = sum(run["success"] for run in vla_live[name]), len(vla_live[name])
    if wins < n:                                       # how surprising a failure is, if every layout were alike
        p = stored["layout_dependence"]["pooled"]["success"] if "layout_dependence" in stored else stored["success"]
        as_bad = sum(math.comb(n, k) * p ** k * (1 - p) ** (n - k) for k in range(wins + 1))
        print(f"if the {head} head succeeded with probability {p:.3f} on every layout, {wins} or fewer of {n} would "
              f"happen with probability {as_bad:.3f}")

def vla_side_by_side(*clips, scale=3):
    '''Clips of camera frames (T, 96, 96, 3), enlarged and side by side; a shorter clip holds its last frame.'''
    T = max(len(c) for c in clips)
    padded = [np.concatenate([c, np.repeat(c[-1:], T - len(c), axis=0)]) for c in clips]
    big = [c.repeat(scale, axis=1).repeat(scale, axis=2) for c in padded]
    gap = np.full((T, 96 * scale, 6, 3), 255, np.uint8)
    return np.concatenate([part for c in big for part in (c, gap)][:-1], axis=2)

# the clip: the first layout where one head succeeded and the other did not (else the first layout)
k = next((i for i, (f, t) in enumerate(zip(vla_live["flow"], vla_live["tokens"])) if f["success"] != t["success"]), 0)
print(f"\nclip: {instruction(VLA_TRAIN_TASKS[k])!r}, the flow head (left) and the token head (right), 10 s at most")
show_video(vla_side_by_side(vla_live["flow"][k]["frames"], vla_live["tokens"][k]["frames"]), fps=20, width=480)
"""))

CELLS.append(md(r"""
**What to notice.** The flow head succeeded on all four layouts. The token head failed on three of them, worse than
its stored rate suggests. Your computer is not the GPU the stored rates came from, but that is not the reason here:
run on the build machine's CPU, these four episodes end as they did here (the line "this check's four episodes
there"), and imitating the GPU's rounding does not change them. The reason is the layouts. The stored block above runs the token head on three ranges of 20 fresh layouts, 80
episodes each: same weights, same tasks, and its rate moves from 0.825 to 0.912 with the layouts it meets, so the
stored 0.900 is one sample, near the top of that spread. Three of your four layouts are among the hardest of their
range (the line before the last). Even at the rate of all three ranges together, a result this bad turns up about
once in a hundred tries of four episodes (the last line), and that calculation treats every layout as equally hard,
which the lines above show they are not. A success rate is an average over layouts, and a policy can be reliable on
most layouts and poor on a few.

In the clip (as it ran when this Part was written), the flow head (left) carries the cube to the zone; the token head
(right) lifts the cube, loses it on the way so that it lands just outside the zone, and spends the rest of the ten
seconds moving about with its fingers closed on nothing: it never looks back at the cube. Decoding token by token is
not worse in principle; this token head is simply the less reliable of the two shipped models (the table above).

**Inference time** was measured in 19.3: tens of milliseconds per chunk for the flow head on a CPU, several times that
for the token head. A chunk of 8 actions lasts 0.4 s of the robot's time and only the first half runs before the
next plan, so either head keeps up with this task's 20 Hz on a CPU, with room to spare for the flow head.

**What training costs.** The stored training times are wall-clock times of a GPU shared with other jobs, so they say
little about your machine. One gradient step on your machine says more:
"""))

CELLS.append(code(r"""
from r101.learn.vla import TinyVLA as vla_model_class
print("one training step of a fresh flow model on a batch of 128 of the demonstration frames: about 2 to 5 s "
      "on the build machine's CPU, under load (a laptop may differ)")
torch.manual_seed(0)
vla_fresh = vla_model_class(head="flow")
batch = np.random.default_rng(0).choice(len(VLA_LABELS), size=min(scaled(128, 8), len(VLA_LABELS)), replace=False)
optimiser = torch.optim.AdamW(vla_fresh.parameters(), lr=1e-3)
start = time.perf_counter()
loss = vla_fresh.loss(image_tensor(VLA_DEMO["image"][batch]), torch.from_numpy(VLA_DEMO["text"][batch]),
                      torch.from_numpy(VLA_DEMO["proprio"][batch]), torch.from_numpy(VLA_LABELS[batch]),
                      torch.from_numpy(VLA_CHUNK_PAD[batch]))
optimiser.zero_grad(); loss.backward(); optimiser.step()
step_seconds = time.perf_counter() - start
steps = VLA_FLOW_STORED["steps"]
print(f"one step here: {step_seconds:.2f} s on {torch.get_num_threads()} CPU threads; the shipped model took {steps:,} "
      f"of them: about {steps * step_seconds / 3600:.0f} hours here, before rendering the {VLA_FLOW_STORED['frames']:,} frames")
print(f"(stored: {VLA_FLOW_STORED['train_seconds'] / 60:.0f} minutes of wall time on the build machine's "
      f"{VLA_FLOW_STORED['device'].upper()} GPU, shared with other jobs)")
"""))

CELLS.append(md(r"""
**How reliable is a training run?** The flow file stores a warning with its numbers. On the development seeds, a run
with the same data and seed but images shifted by up to four pixels never learned to use the image: its actions hardly
changed when the image was replaced by black, and it succeeded in no episode. The shipped run did learn to look. Yet
another run with the four-pixel shift, on a CPU, left the same plateau of the loss at the same point as the shipped
one (it was cut off before it could be evaluated). So the shift alone does not decide it, and one run per setting
cannot tell a better shift from a luckier run:
"""))

CELLS.append(code(r"""
dependence = VLA_FLOW_STORED["run_dependence"]
blind, seeing = dependence["image_dependence"]["gpu_shift4_run"], dependence["image_dependence"]["this_model"]
print(f"how much the actions (dx, dy, dz, grip) change on average when the image is replaced by zeros, over "
      f"{dependence['image_dependence']['frames']} training frames:")
print("   the blind run:  ", np.round(blind["change_with_the_image_zeroed"], 3))
print("   the shipped run:", np.round(seeing["change_with_the_image_zeroed"], 3))
print(f"the blind run's success on the development seeds: {dependence['gpu_shift4_run']['success']:.3f}; "
      f"the shipped model's: {VLA_FLOW_STORED['development_ablations']['runs']['nb5_flow_dev_expert_s1']['success']:.3f}")
cpu = dependence["cpu_shift4_run"]
for name, curve in (("the blind GPU run (shift 4)", dependence["gpu_shift4_run"]["loss_curve"]),
                    ("the shipped GPU run (shift 1)", VLA_FLOW_STORED["loss_curve"]),
                    ("the CPU run (shift 4, cut off)", cpu["loss"])):
    print(f"   loss of {name:32s} at steps 3,000 / 5,000 / 12,000: " +
          " / ".join(f"{curve[k // 100 - 1]:.3f}" for k in (3000, 5000, 12000)))
"""))

CELLS.append(md(r"""
**What to notice.** At step 3,000 the three runs have the same loss. Then two of them drop quickly, together, and the
blind one falls much more slowly: it had settled on moving the hand from its own state alone, which lowers the loss
a little without ever finding the cubes, and the image barely moves its actions (the first two lines). A from-scratch
model on a narrow task can land on either side, so one run is one sample. If you retrain (`TRAIN` in the setup, then
the command printed in 19.2) your run may land on either side as well; the notebook loads the shipped file by
default.
"""))

# ------------------------------------------------------------------------------------------------------ 19.7
CELLS.append(md(r"""
## 19.7 Does it understand the sentence?

The training tasks are solved; is the sentence what decides which cube? Put the model in one scene twice, with two
instructions that differ in a single word.
"""))

CELLS.append(code(r"""
vla_pair = [("red", "yellow"), ("green", "yellow")]
print("the flow head on one layout, two instructions: about 5 s on the build machine's CPU, under load (a laptop may differ)")
vla_twice = [vla_episode(VLA_FLOW, instruction(task), task, VLA_FRESH + 200, max_steps=scaled(200, 8)) for task in vla_pair]
for task, run in zip(vla_pair, vla_twice):
    print(f"   {instruction(task)!r}: lifted the {run['lifted']} cube, left it in the {run['left_in']} zone, "
          f"{'success' if run['success'] else 'failed'} after {run['steps']} steps")
fig, ax = plt.subplots(figsize=(3.4, 3.4))
ax.imshow(vla_twice[0]["frames"][0], interpolation="nearest")
ax.set_title("the first frame, the same for both", fontsize=10); ax.axis("off")
plt.show()
show_video(vla_side_by_side(vla_twice[0]["frames"], vla_twice[1]["frames"]), fps=20, width=480)
"""))

CELLS.append(md(r"""
**What to notice.** Same pixels, same hand; one word changed, and the arm goes to another cube (the printed lines and
the two clips, red on the left). So the model does use the words. *Where* in the network does the word meet the
pixels? A tempting tool is attention: how much the read-out token, whose output both heads use, attends to each patch
of the image. The next cell draws it for this scene with "red" and with "green", for both heads.
"""))

CELLS.append(code(r"""
first_obs = vla_env.reset(seed=VLA_FRESH + 200, task=vla_pair[0])     # the layout of the two episodes above
masks = {c: cube_patches(vla_env, c, 12) for c in CUBE_COLOURS}
fig, axes = plt.subplots(2, 3, figsize=(9.6, 6.6))
for i, (name, model) in enumerate((("flow", VLA_FLOW), ("tokens", VLA_TOKENS))):
    axes[i, 0].imshow(first_obs["image"], interpolation="nearest"); axes[i, 0].axis("off")
    axes[i, 0].set_title(f"{name} head", fontsize=10)
    for j, task in enumerate(vla_pair):
        text = torch.from_numpy(tokenize(instruction(task)))[None]
        heat = model.attention_to_patches(image_tensor(first_obs["image"]), text,
                                          torch.from_numpy(first_obs["state"][PROPRIO])[None])[0].numpy()
        axes[i, j + 1].imshow(heat, cmap="magma", vmin=0)
        for colour in CUBE_COLOURS:
            for r_, c_ in zip(*np.nonzero(masks[colour])):
                axes[i, j + 1].add_patch(plt.Rectangle((c_ - 0.5, r_ - 0.5), 1, 1, fill=False, ec=colour, lw=1.5))
        named = (heat * masks[task[0]]).sum()
        axes[i, j + 1].set_title(f"'{task[0]}': {named:.2f} of it on the {task[0]} cube", fontsize=9)
        axes[i, j + 1].axis("off")
fig.suptitle("the read-out's last-layer attention on the 144 patches (cubes outlined in their colours);\n"
             "each map is scaled to its own largest value", fontsize=10)
plt.tight_layout(); plt.show()

print("over 50 scenes and the four training instructions (stored; share of the read-out's attention on the image):")
for name, stored in (("flow", VLA_FLOW_STORED), ("tokens", VLA_TOKENS_STORED)):
    a = stored["attention_on_image"]
    print(f"   {name:6s} head: on the named cube {a['named']:.3f}, on each other cube {a['other']:.3f}, "
          f"what an even spread would give a cube {a['uniform']:.3f}")
"""))

CELLS.append(md(r"""
**What to notice**

* One scene is noisy: in the maps, the brightest patches are often not on any cube, and each map is scaled to its own
  largest value, so a nearly even map looks as contrasted as a peaked one. The averages over 50 scenes (the last
  lines) are what to compare.
* The token head's read-out does lean towards the cube the sentence names: over 50 scenes it puts noticeably more
  of its attention there than on the other cubes.
* The flow head's does not. Its share on the named cube is about what it gives each other cube and what an even
  spread over the image would give. Yet the flow head is the one that succeeded in every training episode, and the
  clips above show that the word changes where it goes.
* So this attention map is not where the flow head's reading of the sentence happens. The instruction can act
  anywhere: in earlier layers, through the word and patch tokens that the read-out then reads, and in the velocity
  network. A single attention map is a measurement of where one token looks in one layer, not a picture of "what
  the model is thinking". Treat attention pictures in papers the same way: they show where a token reads from, and
  that may or may not be where the decision is made.

**Try your own instruction.** The model knows ten words. Change the sentence and run the cell: capital letters
are fine, an unknown word is refused with a message, and a sentence in another word order is accepted by the
tokenizer, but the model has never seen one.
"""))

CELLS.append(code(r"""
vla_sentence = "put the blue cube in the purple zone"   # try "Put the GREEN cube in the yellow zone", "put the orange
                                                        # cube in the yellow zone", "the blue cube in the purple zone put"
try:
    vla_tokenize(vla_sentence)
except ValueError as error:
    print("TinyVLA cannot read this sentence:", error)
else:
    words = vla_sentence.lower().split()
    cube = next((w for w in words if w in CUBE_COLOURS), None)
    zone = next((w for w in words if w in ZONE_COLOURS), None)
    judged = (cube or "red", zone or "yellow")          # the simulator needs a task to judge success
    print(f"running the flow head on {vla_sentence!r} (judged as {instruction(judged)!r}): about 2 to 5 s "
          "on the build machine's CPU, under load (a laptop may differ)")
    run = vla_episode(VLA_FLOW, vla_sentence, judged, VLA_FRESH + 300, max_steps=scaled(200, 8))
    print(f"lifted the {run['lifted']} cube, left it in: {run['left_in']}; "
          + ("success" if run["success"] else f"no success ({run['reason']})") + f" after {run['steps']} steps"
          + ("" if cube and zone else "  (the sentence names no cube colour or no zone colour: success is not meaningful)"))
    display(show_video(vla_side_by_side(run["frames"]), fps=20, width=300))
"""))

# ------------------------------------------------------------------------------------------------------ 19.8
CELLS.append(md(r"""
## 19.8 What it has not learned

Two of the six sentences were never in the training data: "put the red cube in the purple zone" and "put the blue
cube in the yellow zone". Every word in them was: red, blue, purple and yellow each appear in training sentences, just
never in these pairs. A person who has followed the four training sentences follows these at once. Here are the stored
results, 20 episodes per task, with both baselines at two dataset sizes:
"""))

CELLS.append(code(r"""
print(f"{'':33s} {'red->purple':>12s} {'blue->yellow':>13s}  held out  training")
table = {**{k: v for k, v in vla_rows.items()},
         "target-state MLP, 600 demos": VLA_BASELINES["target-state"][600],
         "full-state MLP, 600 demos": VLA_BASELINES["full-state"][600]}
for name, stored in table.items():
    where = VLA_DEVICE_NAME[stored["evaluation_device"]["device"] if "evaluation_device" in stored else stored["device"]]
    rows = [(f"{name}, {where}", stored)]
    if "cpu_reevaluation" in stored:                    # the same evaluation of the same weights, on the CPU
        rows.append(("   the same, on its CPU", stored["cpu_reevaluation"]["final_seeds"]))
    for label, s in rows:
        print(f"{label:33s} " + "".join(f"{s['per_task'][instruction(t)]:>12.2f} " for t in VLA_HELD_OUT)
              + f" {s['held_out_success']:8.3f}  {s['success']:8.3f}")

fig, ax = plt.subplots(figsize=(9, 3.4))
x = np.arange(len(TASKS))
for i, (name, stored) in enumerate(vla_rows.items()):
    where = VLA_DEVICE_NAME[stored["evaluation_device"]["device"] if "evaluation_device" in stored else stored["device"]]
    ax.bar(x + 0.2 * (i - 1.5), [stored["per_task"][instruction(t)] for t in TASKS], width=0.19, color=PALETTE[[6, 1, 2, 4][i]],
           label=f"{name} ({where})")
ax.set_xticks(x); ax.set_xticklabels([f"{c} → {z}" + ("\n(held out)" if (c, z) in VLA_HELD_OUT else "") for c, z in TASKS], fontsize=8)
ax.set_ylim(0, 1.05)
finish(ax, "success per task, 20 episodes each (stored; 2,400 demonstrations)", None, "success", legend=False)
ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1.0))
plt.show()
"""))

CELLS.append(md(r"""
**What to notice.** Both image models fail the held-out sentences in most episodes (the printed rates), and so does
the full-state MLP, which sees every cube's exact position: it completes none of them, at either dataset size. The
one policy that copes is the target-state MLP, and only because the simulator hands it the right cube. So the failure
is not about pixels. It is **compositional**: a model that has to tie "red" to the red cube and "purple" to the purple
zone itself, having seen red only with yellow and purple only with green and blue, does not combine the two words.
What does it do instead? Watch the first three final-seed episodes of each held-out sentence:
"""))

CELLS.append(code(r"""
print(f"the flow head on the first {scaled(3, 1)} final-seed layouts of each held-out sentence, up to 6 s each: "
      f"about {scaled(20, 2)} s on the build machine's CPU, under load (a laptop may differ)")
vla_failures = {}
for task in VLA_HELD_OUT:
    vla_failures[task] = [vla_episode(VLA_FLOW, instruction(task), task, EVAL_SEED_BASE + k, max_steps=scaled(120, 8))
                          for k in range(scaled(3, 1))]
    for k, run in enumerate(vla_failures[task]):
        did = "lifted no cube" if run["lifted"] is None else f"lifted the {run['lifted']} cube, left it in: {run['left_in']}"
        print(f"   {instruction(task)!r}, layout {k}: {did}" + ("  (success)" if run["success"] else ""))
print("\nthe training sentences these words appeared in:")
for word in ("red", "blue", "purple", "yellow"):
    print(f"   {word:6s}:", ", ".join(f"{c} -> {z}" for c, z in VLA_TRAIN_TASKS if word in (c, z)))
blue = vla_failures[VLA_HELD_OUT[1]]
display(show_video(vla_side_by_side(*[run["frames"] for run in blue[:2]]), fps=20, width=480))
torch.set_num_threads(VLA_THREADS)                      # this Part's last cell that computes: as before
"""))

CELLS.append(md(r"""
**What to notice.** The printed lines show the model's habits on sentences it has not seen (the clips are the first
two blue-to-yellow layouts). It tends either to stall, lifting nothing, or to carry out a *training* sentence that
shares a word with the one it was given, such as moving the green cube to the yellow zone when asked for the blue one
(green → yellow is a training sentence; the list above shows which pairs each word came in). With four sentences
in its training set, the model has no reason to treat "red" and "purple" as separate pieces: four sentences can be
learned as four whole commands, each tied to a behaviour, and nothing in the data rewards splitting them.

**Why large models do better.** Not mainly because they are larger, but because of what they have seen before any
robot data:

* **Pretraining on images and text from the web.** A vision-language backbone has seen "red" next to millions of red
  things and "purple zone"-like phrases in endless combinations. The word means a colour before the robot data
  arrive, so the robot data only have to connect "the thing the sentence names" to motion. RT-2 measured that keeping
  web data in the mix while fine-tuning on robot data (co-fine-tuning) gives policies that generalise better than
  fine-tuning on robot data alone.
* **Many tasks, objects and robots.** When the training set holds thousands of instructions, almost every word has
  appeared with many others, so a combination nobody demonstrated is still a short step from what was.

Neither ingredient fits in a notebook. What the notebook can show is the gap they fill: on its own data, a model
trained from scratch learns the tasks it was shown, not the language they were given in.
"""))

CELLS += quiz_cells("19.3",
    "A VLA trained from scratch on 'stack the A block on the B block' for six of the nine (A, B) colour pairs succeeds "
    "on new layouts of those six pairs, but rarely on the three unseen pairs. Why are unseen pairs harder than "
    "unseen layouts?",
    ["Unseen layouts recombine positions it saw used, but nothing in six pairs forces it to treat each word apart",
     "Unseen pairs show new block colours in the camera image, which a model trained from scratch cannot recognise",
     "The tokenizer gives an unseen pair of words new token indices, so the backbone receives inputs it never saw",
     "Unseen layouts are easier only because they come from the same random generator as the training layouts"], "A",
    "On a new layout every ingredient was trained: the same sentence, and cubes at positions within the range the "
    "model saw, so it interpolates. On an unseen pair, both words and both colours were seen, each in other "
    "sentences; what is new is the combination, and with few sentences a model can learn each sentence as a whole "
    "command instead of composing its words, so nothing makes 'A' on its own pick the A block. The colours are not "
    "new in the image: every block colour appeared in training. The tokenizer is word-level, so each word keeps its "
    "index whatever it is paired with. And sharing a random generator is not what makes layouts easy: the model "
    "interpolates over positions because positions vary continuously across the data, while pairs come in a handful "
    "of discrete combinations.", shuffle=2)

# ------------------------------------------------------------------------------------------------------ 19.9
CELLS.append(md(r"""
## 19.9 The landscape

Written in November 2026; the field moves fast, so read this as a map of ideas with dates, not a ranking. Each entry
was checked against the paper's own page (arXiv) or, for Helix, Figure's announcement. Numbers are as their authors
state them.

| Year | System | Backbone and size | Actions as | Training data | What it added |
|---|---|---|---|---|---|
| 2022 | RT-1 (Brohan et al.) | An image network conditioned on the instruction, compressed tokens, a transformer | Discrete tokens, one action at a time, 3 decisions a second | 130,000 episodes of over 700 tasks, 13 robots, 17 months | One transformer policy for many tasks, from one large real-robot dataset |
| 2023 | RT-2 (Brohan et al.) | Pretrained vision-language models: PaLI-X (5 and 55 billion parameters), PaLM-E (12 billion) | Text tokens: 256 bins per action number | Robot data co-fine-tuned with web vision-language data | The term "vision-language-action model"; web knowledge carries over to robot control |
| 2024 | Octo (Octo Model Team; Ghosh et al.) | A transformer of 27 or 93 million parameters, told by a sentence or a goal image | A diffusion head that writes action chunks | About 800,000 trajectories from Open X-Embodiment (22 robots, 21 institutions) | An open generalist policy that fine-tunes to new sensors and action spaces with about 100 demonstrations |
| 2024 | OpenVLA (Kim et al.) | Llama 2 (7 billion) with DINOv2 and SigLIP image features | 256 bins per number between the 1st and 99th percentile, in Llama's 256 least-used tokens | About 970,000 robot demonstrations | An open 7-billion-parameter VLA; low-rank fine-tuning on consumer GPUs |
| 2024 | π0 (Black et al.) | PaliGemma (3 billion) and an action expert of about 300 million | Flow matching on chunks of 50 actions, 10 Euler steps | About 10,000 hours from 7 robot configurations and 68 tasks, plus open datasets | Continuous, high-rate (up to 50 Hz) control for dexterous tasks such as folding laundry |
| 2025 | π0-FAST (Pertsch et al.) | π0's backbone, decoding tokens | Chunks compressed by a DCT and byte-pair encoding | As π0 | Token decoding at high control rates; up to five times less training time than π0 |
| 2025 | Helix (Figure) | A 7-billion vision-language model at 7 to 9 Hz, feeding an 80-million policy at 200 Hz | Commands for 35 degrees of freedom of a humanoid's upper body | About 500 hours of teleoperation | Two rates on one robot, entirely on its embedded GPUs |
| 2025 | GR00T N1 (NVIDIA; Bjorck et al.) | A vision-language module (Eagle-2) at 10 Hz and a diffusion transformer at 120 Hz; 2.2 billion in all | Flow matching on chunks of 16 | A pyramid: web and human video, synthetic data, real robot trajectories | An open humanoid foundation model, two systems at two rates |
| 2025 | Gemini Robotics (Gemini Robotics Team) | Built on Gemini 2.0, with a companion model for spatial reasoning (Gemini Robotics-ER); the backbone runs in the cloud | Action chunks from a local action decoder on the robot's computer: about 250 ms from observation to chunk, 50 Hz effective control | Thousands of hours of teleoperated demonstrations on a fleet of ALOHA 2 robots over 12 months, plus web documents, code, images, audio and video, and embodied-reasoning and visual question-answering data | Open-vocabulary instructions in unseen scenes; new short tasks from as few as 100 demonstrations; new robots |
| 2025 | π0.5 (Physical Intelligence) | A web-pretrained vision-language model with an action expert, as π0 | FAST tokens in pretraining, then flow matching; a high-level subtask first | Co-training on several robots, high-level semantic prediction and web data | Long household tasks in homes it was never trained in |
| 2025 | SmolVLA (Shukor et al.) | SmolVLM-2 with a flow-matching action expert; 450 million in all | Flow matching on chunks | 481 community datasets, about 22,900 episodes | Trained on one GPU, run on consumer GPUs or a CPU; asynchronous inference |
| 2025 | π\*0.6 (Physical Intelligence) | π0.6, an improvement on π0.5, on Gemma 3 (4 billion) | As its base model, told whether each action was better than usual | Demonstrations, the robot's own attempts, and corrections by a teleoperator | Reinforcement learning from experience for a VLA (the last paragraph below) |

Four practices recur across the table, each worth a paragraph.

**Fine-tuning.** A pretrained VLA is a starting point, specialised to a robot and a task with a few hundred
demonstrations or fewer. OpenVLA's authors found that low-rank adaptation (LoRA), training 1.4% of the parameters,
matches full fine-tuning. Fine-tuning can change more than the weights: OpenVLA-OFT (Kim et al., *Fine-Tuning
Vision-Language-Action Models: Optimizing Speed and Success*, 2025) replaced token-by-token decoding with parallel
decoding of a chunk of continuous actions trained with an L1 loss, and reports 26 times the throughput, the 19.3
problem solved by changing the head.

**Co-training.** Training on robot data alone wears away what the backbone learned from the web. RT-2 kept web
vision-language tasks in the training mix (co-fine-tuning) and found policies that generalise better; π0.5 mixes
data from several robots, predictions of high-level steps, and web data. This is the missing ingredient of 19.8.

**Action chunks at inference.** A large model needs tens of milliseconds or more per chunk (π0 reports 73 ms on a
consumer GPU with three camera images), while the arm must keep moving. Chunks hide that delay: the robot executes
one chunk while the next is computed, as TinyVLA's receding horizon does (plan 8, run 4). Real-time chunking (Black
et al., *Real-Time Execution of Action Chunking Flow Policies*, 2025) makes the switch smooth: it freezes the actions
that will run while the model thinks and has the flow head fill in only the rest. SmolVLA decouples computing from
executing in the same spirit (asynchronous inference).

**Reinforcement-learning fine-tuning.** Imitation copies the demonstrator, mistakes and all, and never exceeds it.
Part 14's lesson applies: let the robot try, and learn from the outcome. π\*0.6 (Physical Intelligence, *π\*0.6: a
VLA That Learns From Experience*, 2025) trains a VLA on its own attempts and on a teleoperator's corrections as well
as on demonstrations, by conditioning the policy on how much better than usual an action turned out (RECAP), and
reports large gains in throughput on its hardest tasks. The hard part on a real robot is the one Part 14 avoided with
a simulator: every try costs time, wear and supervision.
"""))

# ------------------------------------------------------------------------------------------------------ real robot
CELLS.append(md(r"""
## On a real robot

> **More than one camera.** TinyVLA sees one fixed camera. Real VLAs take several images per decision, typically a
> camera on the wrist (which sees the grasp up close) and one or two fixed ones (which see the scene), each another
> few hundred tokens.
>
> **PD underneath.** An action here is a small motion of the hand. Inverse kinematics turns it into joint targets and
> joint servos (the PD control of Part 6) turn those into torques, much faster than the policy decides. A VLA at a
> few decisions per second sits on top of a controller at hundreds or thousands; Part 21 builds the arithmetic of
> those two rates.
>
> **Limits outside the network.** PickPlace keeps the commanded hand inside a box and never more than 8 cm ahead of
> the real hand, whatever the model outputs, and decoded actions are always clipped to $[-1, 1]$. Real deployments do
> the same: workspace and speed limits, force limits and a stop button belong to the controller, not to the learned
> model, because a learned model is wrong in ways nobody has listed.
>
> **The language gap is real.** A person will say "the red one", "that cube", "move it next to the purple thing".
> Large VLAs cope because their backbone learned language before it learned robots (19.8). And a model can still fail
> on a sentence it seems to understand: test held-out combinations before trusting one.
"""))

# ------------------------------------------------------------------------------------------------------ takeaways
CELLS.append(md(r"""
## Takeaways

* A **VLA** maps camera images, a sentence and the robot's own state to actions with one network. Everything becomes
  a token: image patches through a vision encoder, words through a tokenizer, the state through a projector.
* **Actions as words**: bins turned into tokens and decoded one at a time (RT-2, OpenVLA). Simple, and it reuses the
  language model's machinery, but each number costs a pass of the backbone and the bins are a trade between
  resolution and data per class. Compressing a chunk in frequency space (FAST) cuts the number of tokens.
* **Actions as a flow**: an action expert that denoises a whole chunk after one pass of the backbone (π0). Its draws
  disagreed only about the timing of the grasp, so here even a single Euler step (close to regression) completed the
  task.
* **TinyVLA** solved the four training tasks from pixels and words (flow head in all 80 evaluation episodes, token
  head in most). The word decides which cube, but one attention map did not show where.
* It **failed the two held-out combinations**, as did a state-based policy that must ground the words itself: the
  failure is compositional. Pretraining on web images and text, and data from many tasks and robots, are what large
  models bring that a from-scratch model on four sentences cannot.

**Next: Part 20, world models.** A VLA learns what to do; a world model learns what will happen. Part 20 learns the
cart-pole's dynamics from data, plans inside the learned model, and then learns a model from pixels.
"""))
