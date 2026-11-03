"""Practice · Part 16 · Imitation: six tasks on a lane-keeping car, from measuring how far a learner strays from its
demonstrations to driving with no expert at all and asking an expert as little as possible."""
from common import md, code, practice_cells

PART = 16
CELLS = []

CELLS.append(md(r"""
---
# Part 16 · Imitation: behaviour cloning and DAgger

**What Part 16 taught** (`04_learning_to_act.ipynb`, Part 16): behaviour cloning is supervised learning on
(observation, expert action) pairs, then acting in closed loop. Its classic failure is **compounding error**: a
small mistake carries the learner to a state the demonstrations never visited, where nothing in the data says how
to recover, and the deviations accumulate; the cost of an episode of $T$ steps can grow like $\varepsilon T^2$
instead of $\varepsilon T$. Split data by episode, not by step. **DAgger** fixes the data: run the learner, ask the
expert what it would have done in every state the learner visited, aggregate, retrain; it needs an expert that can
be queried in any state, and in early rounds the expert may act with probability $\beta$.

**This Part's robot** is not the pick-and-place arm (its episodes take seconds each) but a car on an oval lane,
which runs hundreds of episodes in a second. It drives at 1.5 m/s and is steered by its turn rate; the steering is
noisy (0.5 rad/s of noise on the commanded turn rate), as a learner's own errors would be. A policy sees the car's
pose as $[x, y, \cos\psi, \sin\psi]$ ($\psi$ the heading) and returns turn rates. The expert knows the lane and
steers back to its centre line; its demonstrations are clean: it never drifts, so they show no recoveries. The cell
below defines the lane, a driving test, the expert's demonstrations and a nearest-neighbour cloner (`knn_policy`:
the mean action of the $k$ nearest demonstrated observations).
"""))

CELLS.append(code(r"""
import time
from scipy.spatial import cKDTree


class Lane:
    '''A car on an oval lane (an ellipse with half-axes a and b, driven anticlockwise), 0.8 m wide. Poses are rows
    [x, y, heading] (m, m, rad). The car drives at 1.5 m/s; a step lasts 0.05 s; the turn rate it makes is the
    commanded one, clipped to ±2 rad/s, plus Gaussian noise of standard deviation `noise` rad/s.'''
    speed, dt, half_width, max_turn = 1.5, 0.05, 0.4, 2.0

    def __init__(self, a=4.0, b=2.5, noise=0.5):
        self.a, self.b, self.noise = a, b, noise
        phi = np.linspace(0, 2 * np.pi, 4001)[:-1]
        self.centre = np.column_stack([a * np.cos(phi), b * np.sin(phi)])            # the centre line, densely
        d = np.diff(np.vstack([self.centre, self.centre[:1]]), axis=0)
        self.tangent, self.spacing = np.arctan2(d[:, 1], d[:, 0]), np.linalg.norm(d, axis=1).mean()
        dx, dy, ddx, ddy = -a * np.sin(phi), b * np.cos(phi), -a * np.cos(phi), -b * np.sin(phi)
        self.curvature = (dx * ddy - dy * ddx) / (dx**2 + dy**2) ** 1.5
        self._tree = cKDTree(self.centre)

    def errors(self, poses):
        '''(offset from the centre line (m, + to the left), heading error (rad), curvature 0.75 m ahead (1/m)).'''
        poses = np.atleast_2d(poses)
        _, i = self._tree.query(poses[:, :2])
        d, t = poses[:, :2] - self.centre[i], self.tangent[i]
        offset = -np.sin(t) * d[:, 0] + np.cos(t) * d[:, 1]
        ahead = (i + round(0.75 / self.spacing)) % len(self.centre)
        return offset, np.angle(np.exp(1j * (poses[:, 2] - t))), self.curvature[ahead]

    def expert(self, poses):
        '''The expert's turn rates (N,) at poses (N, 3): it follows the lane's curve and steers back to its centre.'''
        offset, heading_error, curvature = self.errors(poses)
        return np.clip(self.speed * curvature - 3.0 * np.tanh(offset / 0.3) - 3.0 * heading_error,
                       -self.max_turn, self.max_turn)

    def starts(self, n, rng):
        '''n poses on the centre line, heading along it, at random places.'''
        i = rng.integers(0, len(self.centre), n)
        return np.column_stack([self.centre[i], self.tangent[i]])

    def step(self, poses, turn, rng, noise=None):
        '''The poses one step later under the commanded turn rates (N,); the steering noise is drawn from rng.'''
        noise = self.noise if noise is None else noise
        w = np.clip(np.asarray(turn, dtype=float).reshape(-1), -self.max_turn, self.max_turn)
        w = w + noise * rng.normal(size=len(poses))
        mid = poses[:, 2] + w * self.dt / 2                       # the heading half-way through the step
        return np.column_stack([poses[:, 0] + self.speed * self.dt * np.cos(mid),
                                poses[:, 1] + self.speed * self.dt * np.sin(mid),
                                np.angle(np.exp(1j * (poses[:, 2] + w * self.dt)))])

    def inside(self, poses):
        return np.abs(self.errors(poses)[0]) <= self.half_width


def lane_obs(poses):
    '''What a policy sees: [x, y, cos(heading), sin(heading)], (N, 4).'''
    poses = np.atleast_2d(poses)
    return np.column_stack([poses[:, :2], np.cos(poses[:, 2]), np.sin(poses[:, 2])])


def drive(lane, policy, n=300, steps=400, seed=0):
    '''The share of n cars, started on the centre line, that stay in the lane for all `steps` steps (20 s) under
    policy(observations (n, 4)) -> turn rates (n,).'''
    rng = np.random.default_rng(seed)
    poses, inside = lane.starts(n, rng), np.ones(n, dtype=bool)
    for _ in range(steps):
        poses = lane.step(poses, policy(lane_obs(poses)), rng)
        inside &= lane.inside(poses)
    return inside.mean()


def demonstrations(lane, episodes=10, steps=400, seed=0):
    '''The expert's clean demonstrations (it drives without steering noise): "pose" (N, 3), "obs" (N, 4), "action"
    (N,) and "episode" (N,), episode after episode.'''
    rng = np.random.default_rng(seed)
    poses, P, A = lane.starts(episodes, rng), [], []
    for _ in range(steps):
        turn = lane.expert(poses)
        P.append(poses); A.append(turn)
        poses = lane.step(poses, turn, rng, noise=0.0)
    P, A = np.stack(P, axis=1).reshape(-1, 3), np.stack(A, axis=1).reshape(-1)
    return {"pose": P, "obs": lane_obs(P), "action": A, "episode": np.repeat(np.arange(episodes), steps)}


def knn_policy(obs, actions, k=5):
    '''Behaviour cloning by nearest neighbours: the mean action of the k nearest observations of the data.'''
    tree, actions = cKDTree(np.asarray(obs)), np.asarray(actions, dtype=float)
    def policy(o):
        _, i = tree.query(np.atleast_2d(o), k=k)
        return actions[i].mean(axis=1) if k > 1 else actions[i]
    return policy


def expert_policy(lane):
    '''The expert as a policy of observations: it turns them back into poses.'''
    return lambda o: lane.expert(np.column_stack([o[:, :2], np.arctan2(o[:, 3], o[:, 2])]))


class Stadium(Lane):
    '''A lane of two straights joined by half-circles, driven anticlockwise, turned by `angle` and moved by
    `shift`; everything else as Lane.'''
    def __init__(self, straight=4.0, radius=2.0, angle=0.6, shift=(1.5, -0.8), noise=0.5):
        self.noise, self.name = noise, f"a stadium of {straight:g} m straights and {radius:g} m half-circles"
        s = np.linspace(0, 2 * straight + 2 * np.pi * radius, 4001)[:-1]          # arc length along the centre line
        arc, top = straight + np.pi * radius, 2 * straight + np.pi * radius
        phi = np.where(s < arc, -np.pi / 2 + (s - straight) / radius, np.pi / 2 + (s - top) / radius)
        x = np.select([s < straight, s < arc, s < top],
                      [s - straight / 2, straight / 2 + radius * np.cos(phi), straight / 2 - (s - arc)],
                      -straight / 2 + radius * np.cos(phi))
        y = np.select([s < straight, s < arc, s < top], [-radius, radius * np.sin(phi), radius], radius * np.sin(phi))
        c, si = np.cos(angle), np.sin(angle)
        self.centre = np.column_stack([c * x - si * y + shift[0], si * x + c * y + shift[1]])
        d = np.diff(np.vstack([self.centre, self.centre[:1]]), axis=0)
        self.tangent, self.spacing = np.arctan2(d[:, 1], d[:, 0]), np.linalg.norm(d, axis=1).mean()
        self.curvature = np.where((s < straight) | ((s >= arc) & (s < top)), 0.0, 1 / radius)
        self._tree = cKDTree(self.centre)


LANE = Lane()
DEMOS = demonstrations(LANE)
STADIUM = Stadium()                                   # a lane of another shape, for P16.5's and P16.6's tests
STADIUM_DEMOS = demonstrations(STADIUM, seed=7)
print(f"{len(DEMOS['action'])} demonstrated steps (10 episodes of 20 s). Of 300 cars with noisy steering, the "
      f"expert keeps {drive(LANE, expert_policy(LANE)):.0%} in the lane for 20 s, cloning from its demonstrations "
      f"{drive(LANE, knn_policy(DEMOS['obs'], DEMOS['action'])):.0%}")
"""))

# ------------------------------------------------------------------------------------------------------ P16.1
CELLS += practice_cells("P16.1", "How far from the demonstrations?", 1, "implement",
    r"""
Compounding error is a learner straying from the states its demonstrations cover. To watch it happen you need the
distance from each state the learner visits to the nearest demonstrated state, for many states at once. Write
`demo_distance(states, demo_states, scale)`.

* **Receives** `states` $(M, d)$ and `demo_states` $(N, d)$, NumPy arrays, and `scale` $(d,)$: each coordinate is
  divided by its scale before distances are taken, so that metres and unit-less numbers weigh as you choose.
* **Returns** an array $(M,)$: for each row of `states`, the Euclidean distance (in scaled units) to the nearest row
  of `demo_states`.

The tests use $M$ = 20,000 states and $N$ = 40,000 demonstrated ones, whose full table of distances would take
6.4 GB: compute it in blocks, with NumPy, holding at most 300 MB of arrays at a time (the tests measure NumPy's peak
with `tracemalloc`), in under 20 s. Search trees are switched off (`cKDTree` and `KDTree` of `scipy.spatial`), and
so is `torch.cdist`: this is the brute force, done right. `scipy.spatial.distance.cdist` is allowed for a block, as
brute force too, though the matrix product of hint 2 is faster.
""",
    r"""
def demo_distance(states, demo_states, scale):
    # YOUR CODE HERE: return the (M,) distances to the nearest demonstrated state
    raise NotImplementedError
""",
    r"""
def _tests(fn):
    import tracemalloc
    import scipy.spatial
    off = ["cKDTree", "KDTree", "scipy.spatial.cKDTree", "scipy.spatial.KDTree", "torch.cdist"]
    why = "search trees and torch.cdist are switched off in this task: compute the distances in blocks"

    def call(*args):
        with switched_off(off, why):
            return np.asarray(fn(*args), dtype=float)

    rng = np.random.default_rng(0)
    a, b, scale = rng.normal(size=(50, 3)), rng.normal(size=(80, 3)), np.array([1.0, 0.5, 2.0])
    before = (a.copy(), b.copy(), scale.copy())
    got = call(a, b, scale)
    assert all(np.array_equal(x, y) for x, y in zip(before, (a, b, scale))), "the inputs were changed in place"
    assert got.shape == (50,), f"one distance per row of states: (50,), got {got.shape}"
    want = np.sqrt((((a[:, None] - b[None]) / scale) ** 2).sum(-1)).min(1)     # small enough to do whole
    unscaled = np.sqrt(((a[:, None] - b[None]) ** 2).sum(-1)).min(1)
    assert not np.allclose(got, unscaled), "the coordinates were not divided by scale before the distances"
    assert not np.allclose(got, want ** 2), "those are squared distances: take the square root"
    assert np.allclose(got, want, atol=1e-9), (
        f"the distances differ from the brute force's by up to {np.abs(got - want).max():.2e}")
    assert np.allclose(call(b[:7], b, scale), 0.0, atol=1e-6), "a state that is itself demonstrated is at distance 0"
    big_a, big_b = rng.normal(size=(20_000, 4)), rng.normal(size=(40_000, 4))
    tracemalloc.start()
    start = time.perf_counter()
    try:
        got = call(big_a, big_b, np.ones(4))
        seconds = time.perf_counter() - start
        peak = tracemalloc.get_traced_memory()[1] / 1e6
    finally:
        tracemalloc.stop()
    assert peak <= 300, (
        f"20,000 x 40,000 distances took {peak:.0f} MB of NumPy arrays at their peak: work in blocks of rows")
    assert seconds <= 20, f"20,000 x 40,000 distances took {seconds:.1f} s: vectorise each block"
    check = rng.choice(20_000, 20, replace=False)
    want = np.sqrt(((big_a[check, None] - big_b[None]) ** 2).sum(-1)).min(1)
    assert np.allclose(got[check], want, atol=1e-6), "on the large test the distances are wrong for some rows"
""",
    [r"""Never build the whole $M \times N$ table: take a few hundred rows of `states` at a time. Within a block, how
do you get all the distances without a Python loop over the demonstrations?""",
     r"""Scale both arrays first. For a block of rows $A$ and all demonstrations $B$,
$\lVert a - b\rVert^2 = \lVert a\rVert^2 + \lVert b\rVert^2 - 2\,a\cdot b$: one matrix product `A @ B.T` plus two
vectors of squared norms. Take the minimum over the demonstrations, clip tiny negative values from rounding to 0,
then the square root. A block of 250 rows against 40,000 demonstrations is 80 MB in float64; every temporary the
same size counts too, so update one array in place (`*=`, `+=`) rather than writing a long expression.""",
     r"""`a, b = states / scale, demo_states / scale`; `b2 = (b**2).sum(1)`; for `i` in `range(0, len(a), 250)`:
`blk = a[i:i + 250]`; `d2 = blk @ b.T; d2 *= -2; d2 += b2; d2 += (blk**2).sum(1)[:, None]`;
`out[i:i + 250] = np.sqrt(np.maximum(d2.min(1), 0))`."""],
    r"""
def demo_distance(states, demo_states, scale):
    a, b = np.asarray(states, float) / scale, np.asarray(demo_states, float) / scale
    b2, out = (b**2).sum(1), np.empty(len(a))
    for i in range(0, len(a), 250):                     # 250 x N at a time: bounded memory, one matrix product each
        blk = a[i:i + 250]
        d2 = blk @ b.T                                  # |a - b|² = |a|² + |b|² - 2 a·b, built in place in one array
        d2 *= -2.0
        d2 += b2
        d2 += (blk**2).sum(1)[:, None]
        out[i:i + 250] = np.sqrt(np.maximum(d2.min(1), 0.0))          # rounding can make a tiny d² negative
    return out
""", "demo_distance")

# ------------------------------------------------------------------------------------------------------ P16.2
CELLS += practice_cells("P16.2", "Demonstrations that show recoveries", 2, "implement",
    r"""
The expert's demonstrations are clean, so they never show how to come back to the centre line, and cloning them
fails (the cell above). DAgger fixes that by querying the expert where the learner goes. **DART** (Laskey, Lee, Fox,
Dragan and Goldberg, *DART: Noise Injection for Robust Imitation Learning*, CoRL 2017) fixes it while the
demonstrations are recorded: the demonstrator's commands are disturbed with noise as they are executed, so that it
drifts and recovers, and what is recorded at each state is what the demonstrator **wanted** to do there. Write
`dart_demos(lane, noise, episodes=10, steps=400, seed=0)`.

* **Receives** a `Lane`, the standard deviation `noise` (rad/s) of the Gaussian noise added to the expert's turn
  rate as it is executed, and the size of the set; draw everything from `np.random.default_rng(seed)`.
* **Returns** a dict as `demonstrations` returns it: `"pose"` $(N, 3)$, `"obs"` $(N, 4)$ (`lane_obs` of the pose),
  `"action"` $(N,)$ and `"episode"` $(N,)$, the `episodes` episodes of `steps` steps one after the other, each
  starting at `lane.starts(...)` places.

The car of the demonstrations steers cleanly (`lane.step(..., noise=0.0)`): the only disturbance is the one you
inject. The tests check the labels against the expert, and clone your demonstrations on two lanes.
""",
    r"""
def dart_demos(lane, noise, episodes=10, steps=400, seed=0):
    # YOUR CODE HERE: return {"pose", "obs", "action", "episode"}
    raise NotImplementedError
""",
    r"""
def _tests(fn):
    out = fn(LANE, 0.5)
    assert isinstance(out, dict) and {"pose", "obs", "action", "episode"} <= set(out), (
        "return a dict with 'pose', 'obs', 'action' and 'episode'")
    pose, obs, action, episode = (np.asarray(out[k]) for k in ("pose", "obs", "action", "episode"))
    shapes = (pose.shape, obs.shape, action.shape, episode.shape)
    assert shapes == ((4000, 3), (4000, 4), (4000,), (4000,)), (
        f"10 episodes of 400 steps: shapes (4000, 3), (4000, 4), (4000,), (4000,); got {pose.shape}, {obs.shape}, "
        f"{action.shape}, {episode.shape}")
    assert np.array_equal(episode, np.repeat(np.arange(10), 400)), (
        "episode after episode: ids 0 (400 times), then 1, ...")
    assert np.allclose(obs, lane_obs(pose)), "obs must be lane_obs of the recorded pose"
    offsets = np.abs(LANE.errors(pose)[0])
    assert offsets.max() > 0.05, (
        f"the recorded car never strays more than {100 * offsets.max():.1f} cm from the centre line: these are clean "
        "demonstrations. The noise must disturb what is executed")
    wanted = LANE.expert(pose)
    wrong = ~np.isclose(action, wanted, atol=1e-9)
    assert not wrong.any(), (
        f"in {wrong.mean():.0%} of the rows the recorded action is not the turn rate the expert wants at the recorded "
        f"pose (row {int(np.argmax(wrong))}: {action[wrong][0]:+.3f} against {wanted[wrong][0]:+.3f}): record what it "
        "wanted, not what was executed, and pair each pose with the action chosen there")
    steps = np.diff(pose.reshape(10, 400, 3)[:, :, :2], axis=1)
    assert np.allclose(np.linalg.norm(steps, axis=-1), Lane.speed * Lane.dt, atol=1e-6), (
        "consecutive poses of an episode must be one lane.step apart (1.5 m/s for 0.05 s)")
    again = fn(LANE, 0.5)
    assert np.array_equal(np.asarray(again["pose"]), pose), "the same seed must give the same demonstrations"
    assert not np.array_equal(np.asarray(fn(LANE, 0.5, seed=1)["pose"]), pose), "another seed must give others"
    clean = np.asarray(fn(LANE, 0.0)["pose"])
    assert np.abs(LANE.errors(clean)[0]).max() < 0.05, "with noise 0 the demonstrations are clean, as the expert's"
    for lane in (LANE, Lane(5.0, 2.0)):
        demos = fn(lane, 0.6, seed=2)
        share = drive(lane, knn_policy(np.asarray(demos["obs"]), np.asarray(demos["action"])), seed=1)
        assert share >= 0.95, (f"cloning your demonstrations with noise 0.6 kept {share:.0%} of the cars in the lane "
                               f"(a {lane.a} x {lane.b} m oval); expected at least 95%")
""",
    [r"""Run the episodes as `demonstrations` does, all at once. What is executed and what is recorded are now two
different turn rates: which one moves the car, and which one goes into the data?""",
     r"""At each step: `wanted = lane.expert(poses)` is recorded with the poses; the car is moved by `wanted` plus
noise, `lane.step(poses, wanted + noise * rng.normal(size=episodes), rng, noise=0.0)`.""",
     r"""Copy `demonstrations`, then change only the line that steps the car:
`poses = lane.step(poses, turn + noise * rng.normal(size=episodes), rng, noise=0.0)`."""],
    r"""
def dart_demos(lane, noise, episodes=10, steps=400, seed=0):
    gen = np.random.default_rng(seed)
    poses = lane.starts(episodes, gen)
    pose_log, wanted_log = np.zeros((episodes, steps, 3)), np.zeros((episodes, steps))
    for t in range(steps):
        wanted = lane.expert(poses)                    # recorded: what the expert wants at this pose
        pose_log[:, t], wanted_log[:, t] = poses, wanted
        # executed: what it wants, disturbed, so that the car drifts and the expert's recoveries get recorded
        poses = lane.step(poses, wanted + noise * gen.normal(size=episodes), gen, noise=0.0)
    flat, ids = pose_log.reshape(-1, 3), np.arange(episodes).repeat(steps)
    return {"pose": flat, "obs": lane_obs(flat), "action": wanted_log.reshape(-1), "episode": ids}
""", "dart_demos")

# ------------------------------------------------------------------------------------------------------ P16.3
CELLS += practice_cells("P16.3", "How much noise to inject", 2, "measure",
    r"""
DART's one setting is the noise. Too little, and the demonstrations barely leave the centre line; how much is
enough? Measure it. Write `noise_sweep(lane, noises)`.

* **Receives** a `Lane` and a list of noise levels (rad/s).
* **Returns** `(shares, enough)`: a NumPy array with, for each noise level, the share of cars cloning keeps in the
  lane, and the smallest noise level of the list whose share is at least 0.95 (`None` if none is).

Measure each share this way, so that your numbers can be compared with the tests': for each of the seeds 0, 1 and
2, record `dart_demos(lane, noise, seed=seed)` (your P16.2, 10 episodes of 400 steps), clone it with
`knn_policy(obs, action)` (5 neighbours), and score the clone with `drive(lane, policy, n=300, steps=400,
seed=100 + seed)`; the share is the mean of the three. The tests allow a few hundredths of difference, since your
`dart_demos` may draw its noise in another order than the reference does. Then compare the noise that is enough with
the 0.5 rad/s of steering noise the cloned car meets.
""",
    r"""
def noise_sweep(lane, noises):
    # YOUR CODE HERE: return (shares, enough)
    raise NotImplementedError
""",
    r"""
def _tests(fn):
    import base64, json
    builds_on("P16.2", globals().get("dart_demos"), fn)
    noises = [0.0, 0.1, 0.2, 0.3, 0.5, 0.8]
    out = fn(LANE, noises)
    assert out is not None and len(out) == 2, "return two things: (shares, enough)"
    shares, enough = np.asarray(out[0], dtype=float), out[1]
    assert shares.shape == (6,), f"one share per noise level: shape (6,), got {shares.shape}"
    assert np.all((shares >= 0) & (shares <= 1)), "a share lies between 0 and 1"
    # the reference's measurement, worked out offline (encoded so that it does not give the answer away)
    want = np.array(json.loads(base64.b64decode("WzAuMDA0LCAwLjA2NCwgMC40MDYsIDAuNzk5LCAwLjk5NCwgMS4wXQ==").decode()))
    off = np.abs(shares - want) > 0.08
    if off.any():
        k = int(np.argmax(off))
        raise AssertionError(f"at noise {noises[k]} your share is {shares[k]:.2f}, the reference's {want[k]:.2f}: "
                             "follow the procedure of the statement (three seeds, 300 cars, seeds 100 + seed)")
    first = next((n for n, s in zip(noises, shares) if s >= 0.95), None)
    assert enough == first, (f"the smallest noise level whose share is at least 0.95 is {first}, by your own shares; "
                             f"you returned {enough}")
""",
    [r"""This is a loop over the noise levels and the three seeds, with your `dart_demos`, `knn_policy` and
`drive`. The only thing to get right is the procedure.""",
     r"""For each noise: `np.mean([drive(lane, knn_policy(d["obs"], d["action"]), n=300, steps=400, seed=100 + s)
for s in (0, 1, 2)])` with `d = dart_demos(lane, noise, seed=s)`; then the first noise whose share reaches 0.95."""],
    r"""
def noise_sweep(lane, noises):
    shares = []
    for noise in noises:
        runs = []
        for s in (0, 1, 2):                          # three sets of demonstrations, each cloned and driven
            demos = dart_demos(lane, noise, seed=s)
            runs.append(drive(lane, knn_policy(demos["obs"], demos["action"]), n=300, steps=400, seed=100 + s))
        shares.append(np.mean(runs))
    shares = np.array(shares)
    return shares, next((n for n, s in zip(noises, shares) if s >= 0.95), None)
""", "noise_sweep")

# ------------------------------------------------------------------------------------------------------ P16.4
CELLS += practice_cells("P16.4", "A DAgger that does not get better", 2, "debug",
    r"""
A colleague's DAgger for the lane car. `dagger(lane, demos, rounds, cars, steps, beta, seed)` should:

* start its data from the demonstrations (`demos["obs"]`, `demos["action"]`) and clone them with `knn_policy`;
* in each round $r = 0, 1, \dots$, drive `cars` cars from `lane.starts` for `steps` steps; at each step the expert's
  turn rate is executed with probability $\beta_r = \beta\,(1 - r/\text{rounds})$, the current clone's otherwise
  (one draw per car and step);
* label every pose visited with the turn rate the expert wants **at that pose**, add the (observation, label) pairs
  to **all** the data so far, and clone the whole of it again;
* return `(policy, data)`: the last clone and the data, a dict with `"obs"` and `"action"`. Draw everything from
  `np.random.default_rng(seed)`.

After three rounds its cars still leave the lane. Delete the first line, run the tests, and fix what they find; they
report what the data and the cars show, not where the bugs are. The tests also run it on a stand-in lane whose
expert always turns at +1 and with a stand-in for `knn_policy` whose clone always turns at -1, and count who drove.
""",
    r"""
def dagger(lane, demos, rounds, cars, steps, beta, seed):
    raise NotImplementedError("delete this line, run the tests, then find and fix the bugs below")
    rng = np.random.default_rng(seed)
    obs, action = demos["obs"], demos["action"]
    policy = knn_policy(obs, action)
    for r in range(rounds):
        beta_r = beta * (1 - r / rounds)
        poses, seen, told = lane.starts(cars, rng), [], []
        for _ in range(steps):
            expert_turn = lane.expert(poses)
            turn = np.where(rng.random(cars) < beta_r, expert_turn, policy(lane_obs(poses)))
            poses = lane.step(poses, turn, rng)
            seen.append(lane_obs(poses))
            told.append(turn)
        obs, action = np.concatenate(seen), np.concatenate(told)
        policy = knn_policy(obs, action)
    return policy, {"obs": obs, "action": action}
""",
    r"""
def _tests(fn):
    policy, data = fn(LANE, DEMOS, 1, 10, 400, 1.0, 0)                 # one round in which the expert always drives
    obs, action = np.asarray(data["obs"]), np.asarray(data["action"])
    poses = np.column_stack([obs[:, :2], np.arctan2(obs[:, 3], obs[:, 2])])
    wanted = LANE.expert(poses)
    wrong = ~np.isclose(action, wanted, atol=1e-9)
    if wrong.any():
        k = int(np.argmax(wrong))
        raise AssertionError(
            f"in {wrong.mean():.0%} of the data's rows the label is not the turn rate the expert wants at the pose "
            f"recorded with it (row {k}: label {action[k]:+.3f}, the expert there {wanted[k]:+.3f})")
    policy, data = fn(LANE, DEMOS, 3, 10, 400, 0.5, 0)
    obs, action = np.asarray(data["obs"]), np.asarray(data["action"])
    assert len(obs) == len(action), "obs and action must have the same number of rows"
    assert len(obs) == 4000 + 3 * 10 * 400, (
        f"after 3 rounds of 10 cars for 400 steps the data holds {len(obs):,} rows: the demonstrations' 4,000 and "
        f"each round's 4,000 should all be there ({4000 + 3 * 4000:,})")
    poses = np.column_stack([obs[:, :2], np.arctan2(obs[:, 3], obs[:, 2])])
    assert np.allclose(action, LANE.expert(poses), atol=1e-9), "some labels are not the expert's at their pose"
    assert np.allclose(obs[:4000], DEMOS["obs"]), "the data should start with the demonstrations"
    learner_only = np.asarray(fn(LANE, DEMOS, 1, 10, 400, 0.0, 1)[1]["obs"])[4000:]
    expert_only = np.asarray(fn(LANE, DEMOS, 1, 10, 400, 1.0, 1)[1]["obs"])[4000:]
    off = lambda o: np.abs(LANE.errors(np.column_stack([o[:, :2], np.arctan2(o[:, 3], o[:, 2])]))[0]).max()
    assert off(learner_only) > 0.4 and off(expert_only) < 0.25, (
        f"with beta = 0 the clone drives (its cars stray up to {off(learner_only):.2f} m from the centre line), with "
        f"beta = 1 the expert does (they stray up to {off(expert_only):.2f} m): is beta used to choose what is "
        "executed?")
    share = drive(LANE, policy, seed=5)
    assert share >= 0.95, f"after 3 rounds the clone keeps {share:.0%} of the cars in the lane; expected at least 95%"

    class Stub:                                   # a lane that records the executed turn rates; its expert says +1
        def __init__(self):
            self.executed = []

        def starts(self, n, rng):
            return np.column_stack([rng.normal(size=(n, 2)), np.zeros(n)])

        def expert(self, poses):
            return np.ones(len(poses))

        def step(self, poses, turn, rng, noise=None):
            self.executed.append(np.asarray(turn, dtype=float).reshape(-1).copy())
            return poses + [0.05, 0.0, 0.0]

    real = globals()["knn_policy"]
    globals()["knn_policy"] = lambda obs, actions, k=5: (lambda o: -np.ones(len(np.atleast_2d(o))))
    try:
        stub = Stub()
        fn(stub, {"obs": np.zeros((4, 4)), "action": -np.ones(4)}, 4, 200, 50, 0.8, 0)
    finally:
        globals()["knn_policy"] = real
    executed = np.array(stub.executed)
    assert executed.shape == (200, 200) and np.isin(executed, (-1.0, 1.0)).all(), (
        "with the stand-ins (4 rounds of 200 cars for 50 steps, the expert's turn rate +1 and the clone's -1), "
        "each step should execute +1 or -1 for each of the 200 cars")
    by_round = executed.reshape(4, 50, 200)
    expert_share = (by_round == 1.0).mean(axis=(1, 2))
    shared = by_round[(expert_share > 0.05) & (expert_share < 0.95)].reshape(-1, 200)   # rounds with both drivers
    mixed = ((shared == 1.0).any(1) & (shared == -1.0).any(1)).mean() if len(shared) else 1.0
    assert mixed > 0.9, (
        f"in {1 - mixed:.0%} of the steps every car was driven by the same one, the expert or the clone: draw who "
        "drives for each car at each step")
    per_car = ((executed[:50] == 1.0).any(0) & (executed[:50] == -1.0).any(0)).mean()
    assert per_car > 0.9, "in round 0 most cars were driven by the same one at every step: draw at each step"
    want = 0.8 * (1 - np.arange(4) / 4)
    assert np.abs(expert_share - want).max() < 0.05, (
        f"with beta = 0.8 and 4 rounds, the expert drove {np.round(expert_share, 2).tolist()} of the steps in rounds "
        f"0 to 3; expected beta_r = beta (1 - r / rounds) = {want.round(2).tolist()}")
""",
    [r"""Fix them in the order the tests report them. The first report is about the labels: take one row of the
data and follow its observation and its label back through the loop. Where does each come from, and at which
moment?""",
     r"""Three things: the label recorded is the turn that was executed (the clone's, most of the time), not the
expert's; it is paired with the pose **after** the step, one step late; and each round's data replaces all the data
so far instead of being added to it.""",
     r"""Inside the loop: `seen.append(lane_obs(poses))` and `told.append(expert_turn)` **before** `poses =
lane.step(...)`. After the loop over the steps: `obs = np.concatenate([obs] + seen)` and
`action = np.concatenate([action] + told)`."""],
    r"""
def dagger(lane, demos, rounds, cars, steps, beta, seed):
    rng = np.random.default_rng(seed)
    obs, action = demos["obs"], demos["action"]
    policy = knn_policy(obs, action)
    for r in range(rounds):
        beta_r = beta * (1 - r / rounds)
        poses, seen, told = lane.starts(cars, rng), [], []
        for _ in range(steps):
            expert_turn = lane.expert(poses)
            seen.append(lane_obs(poses))         # the pose where the expert is asked, before the step moves it
            told.append(expert_turn)             # the label: what the expert wants here, whoever drives
            turn = np.where(rng.random(cars) < beta_r, expert_turn, policy(lane_obs(poses)))
            poses = lane.step(poses, turn, rng)
        obs, action = np.concatenate([obs] + seen), np.concatenate([action] + told)   # aggregate, keep everything
        policy = knn_policy(obs, action)
    return policy, {"obs": obs, "action": action}
""", "dagger")

# ------------------------------------------------------------------------------------------------------ P16.5
CELLS += practice_cells("P16.5", "Teach and repeat", 3, "implement",
    r"""
The expert has gone. All you have are its clean demonstrations, the poses and the episodes they belong to, on a lane
you know nothing else about; cloning them keeps almost no car in the lane (the first cell of this Part), and there
is no one left to ask for labels. Mobile robots meet exactly this: a person drives the route once ("teach"), and the
robot must then drive it alone ("repeat"). Write `teach(poses, episode)`.

* **Receives** the demonstrated poses $(N, 3)$, rows $[x, y, \text{heading}]$, and their episode ids $(N,)$,
  episode after episode, each in time order.
* **Returns** a policy: a function from observations $(n, 4)$, $[x, y, \cos, \sin]$, to turn rates $(n,)$.

The policy may use the demonstrated poses however you like (they are your only map of the lane), but not the
expert, a `Lane` object or its centre line; the car's speed, 1.5 m/s (`Lane.speed`), is known. The tests teach on
three lanes it has not seen: two ovals of other shapes, one of them with noisier steering, and a stadium (two
straights joined by half-circles) turned and moved off the origin. They want at least 95% of 300 noisy cars kept in
the lane for 20 s on each; one call of your policy for 300 cars must take under 20 ms, since `drive` calls it 400
times.
""",
    r"""
def teach(poses, episode):
    # YOUR CODE HERE: return policy(obs (n, 4)) -> turn rates (n,)
    raise NotImplementedError
""",
    r"""
def _tests(fn):
    for lane, name in ((Lane(4.5, 2.2), "an oval of 4.5 x 2.2 m"), (Lane(4.0, 2.5, noise=0.7), "an oval of 4 x 2.5 m"),
                       (STADIUM, STADIUM.name)):
        demos = STADIUM_DEMOS if lane is STADIUM else demonstrations(lane, seed=7)
        poses, episode = demos["pose"].copy(), demos["episode"].copy()
        policy = fn(poses, episode)
        assert np.array_equal(poses, demos["pose"]) and np.array_equal(episode, demos["episode"]), (
            "the demonstrations were changed in place")
        assert callable(policy), "return a policy: a function of observations"
        test_obs = lane_obs(lane.starts(300, np.random.default_rng(3)))
        turn = np.asarray(policy(test_obs), dtype=float)
        assert turn.shape == (300,), f"the policy returns one turn rate per car: (300,), got {turn.shape}"
        start = time.perf_counter()
        for _ in range(5):
            policy(test_obs)
        ms = (time.perf_counter() - start) / 5 * 1e3
        assert ms < 20, f"one call of your policy for 300 cars takes {ms:.0f} ms; drive calls it 400 times"
        share = drive(lane, policy, seed=11)
        clone = drive(lane, knn_policy(demos["obs"], demos["action"]), seed=11)
        assert share >= 0.95, (
            f"on {name} with steering noise {lane.noise}, your policy kept {share:.0%} of the cars in the lane "
            f"(cloning: {clone:.0%}); expected at least 95%")
""",
    [r"""Cloning maps a pose to an action and has nothing to say off the demonstrations. The demonstrations also
tell you where the lane **is**. If you knew the path to follow, what would you do with a car that is off it?""",
     r"""Use the demonstrated positions as a path. For each car, find the nearest demonstrated pose (a KD-tree over
the demonstrated positions is fast), look a few steps further along that demonstration, and steer towards that
point: pure pursuit, which turns at $\omega = 2v\sin\alpha / L$ for a point at distance $L$ seen at the angle
$\alpha$ from the heading.""",
     r"""`tree = cKDTree(poses[:, :2])`; for each demonstration row, the index of the row 8 steps later in the same
episode (or its last); in the policy: `_, i = tree.query(obs[:, :2])`, `target = poses[ahead[i], :2]`,
`alpha = wrap(atan2(target - xy) - heading)`, `turn = 2 * 1.5 * sin(alpha) / distance`."""],
    r"""
def teach(poses, episode, lookahead=8):
    poses, episode = np.asarray(poses, dtype=float), np.asarray(episode)
    tree = cKDTree(poses[:, :2])                                     # the demonstrated path, searchable
    last = np.flatnonzero(np.r_[episode[1:] != episode[:-1], True])  # the last row of each episode
    end = last[np.searchsorted(last, np.arange(len(poses)))]
    ahead = np.minimum(np.arange(len(poses)) + lookahead, end)       # a few steps further along the same episode

    def policy(obs):
        obs = np.atleast_2d(obs)
        _, i = tree.query(obs[:, :2])
        to_target = poses[ahead[i], :2] - obs[:, :2]
        heading = np.arctan2(obs[:, 3], obs[:, 2])
        alpha = np.angle(np.exp(1j * (np.arctan2(to_target[:, 1], to_target[:, 0]) - heading)))
        # pure pursuit: the arc through the target point has curvature 2 sin(alpha) / distance
        return 2 * Lane.speed * np.sin(alpha) / (np.linalg.norm(to_target, axis=1) + 1e-9)
    return policy
""", "teach")

# ------------------------------------------------------------------------------------------------------ P16.6
CELLS += practice_cells("P16.6", "DAgger on a budget", 3, "implement",
    r"""
DAgger asks the expert about every pose its cars visit: P16.4's three rounds of 10 cars for 20 s are 12,000 labels.
A person labelling a robot's states runs out of patience long before that, and most of those labels repeat what
the data already says. Write `ask_wisely(lane, demos, budget, seed=0)`: a DAgger that chooses **which** poses are
worth a label and asks about at most `budget` of them in all.

* **Receives** `lane`, which offers `starts`, `step` and `inside` as `Lane` does (driving is free: simulate as much
  as you like), `expert(poses)`, the only way to the expert, and the constants `speed` (1.5 m/s) and `dt` (0.05 s);
  the clean demonstrations `demos`, with `"obs"` and `"action"` only; the integer `budget`; and a seed for your
  own draws.
* **Returns** `(poses, labels)`: the poses you asked the expert about, an array $(m, 3)$, and its answers there,
  $(m,)$, with $m$ at most `budget`.

The tests judge your choice of poses, not a policy of yours: they clone the demonstrations and your labelled poses
themselves, with `knn_policy` ($k = 5$), and want that clone to keep at least 95% of 300 noisy cars in the lane for
20 s, on this Part's oval and on the stadium of P16.5; every label must be the expert's answer at its pose. Every
pose passed to `lane.expert` counts against the budget (asking twice about one pose costs two), and the lane refuses
once it is spent. Your function has 30 s per lane. Spending the budget the plain way does not reach that: one round
of a single car, every pose labelled, keeps under 15% of the cars; as many poses drawn at random from the drives of
many cars, in rounds, keep 38% to 88% (over 30 seeds). `LANE`, `STADIUM`, `Stadium`, `expert_policy` and
`demonstrations` are switched off while your function runs, and so is `Lane`, except its constants.
""",
    r"""
def ask_wisely(lane, demos, budget, seed=0):
    # YOUR CODE HERE: return (poses (m, 3), labels (m,)), the poses you asked lane.expert about and its answers
    raise NotImplementedError
""",
    r"""
def _tests(fn):
    class Budgeted:                                  # the lane as fn may use it: drive freely, ask a few times
        def __init__(self, lane, budget):
            asked = [0]

            def expert(poses):                       # the expert, counting every pose against the budget
                poses = np.atleast_2d(poses)
                asked[0] += len(poses)
                assert asked[0] <= budget, (
                    f"the expert's budget of {budget} labels is spent ({asked[0]} asked): choose the poses")
                return lane.expert(poses)
            self.expert = expert
            self.starts = lambda n, rng: lane.starts(n, rng)
            self.step = lambda poses, turn, rng, noise=None: lane.step(poses, turn, rng, noise)
            self.inside = lambda poses: lane.inside(poses)
            self.speed, self.dt = lane.speed, lane.dt

        def __getattr__(self, name):
            if name.startswith("__"):
                raise AttributeError(name)
            raise AssertionError(f"lane offers starts, step, inside, expert, speed and dt; not {name}")

    class Given(dict):                               # the demonstrations: "obs" and "action" only
        def __missing__(self, key):
            raise AssertionError(f"demos holds 'obs' and 'action' only, not {key!r}: the demonstrated poses and "
                                 "episodes are not given in this task")

    real = Lane

    class Constants:                                 # Lane while fn runs: its constants, and nothing else
        speed, dt, half_width, max_turn = real.speed, real.dt, real.half_width, real.max_turn

        def __init__(self, *args, **kwargs):
            raise AssertionError(why)

        def expert(*args, **kwargs):
            raise AssertionError(why)
        errors = starts = step = inside = expert

    why = ("Lane, LANE, Stadium, STADIUM, expert_policy and demonstrations are switched off in this task: the expert "
           "is reachable only through lane.expert, on its budget")
    for lane, demos, name in ((LANE, DEMOS, "this Part's oval"), (STADIUM, STADIUM_DEMOS, STADIUM.name)):
        budgeted = Budgeted(lane, 300)
        given = Given(obs=demos["obs"].copy(), action=demos["action"].copy())
        start = time.perf_counter()
        globals()["Lane"] = Constants
        try:
            with switched_off(["LANE", "STADIUM", "STADIUM_DEMOS", "Stadium", "expert_policy", "demonstrations"], why):
                out = fn(budgeted, given, 300, 0)
        finally:
            globals()["Lane"] = real
        seconds = time.perf_counter() - start
        assert seconds <= 30, f"{name}: ask_wisely took {seconds:.0f} s, more than the 30 s allowed"
        assert isinstance(out, tuple) and len(out) == 2 and not callable(out[0]), (
            "return (poses, labels): the poses you asked the expert about and its answers. The tests clone the "
            "demonstrations and those labels themselves, whatever policy you build")
        poses, labels = np.asarray(out[0], dtype=float).reshape(-1, 3), np.asarray(out[1], dtype=float).reshape(-1)
        assert len(poses) == len(labels), f"{len(poses)} poses but {len(labels)} labels"
        assert len(poses) <= 300, f"{name}: {len(poses)} labelled poses, more than the budget of 300"
        if len(poses):
            wrong = ~np.isclose(labels, lane.expert(poses), atol=1e-5)
            assert not wrong.any(), (
                f"{name}: {int(wrong.sum())} of your {len(poses)} labels are not the expert's answer at their pose: "
                "return the poses you asked lane.expert about, and what it said")
        clone = knn_policy(np.vstack([demos["obs"], lane_obs(poses)]), np.r_[demos["action"], labels])   # k = 5
        share = drive(lane, clone, seed=21)
        if len(poses) == 0:
            raise AssertionError(
                f"{name}: your function returned no labelled poses, and the clone of the demonstrations alone keeps "
                f"{share:.0%} of the cars: the tests judge the clone of the demonstrations and your labels, whatever "
                "policy you build")
        assert share >= 0.95, (
            f"{name}: the clone of the demonstrations and your {len(poses)} labels kept {share:.0%} of the cars in "
            "the lane; expected at least 95%")
""",
    [r"""Most poses a clone's car visits are like poses already in the data: a label there teaches nothing new.
Which poses would a label change the clone's answer at? You can find them before you ask, by driving.""",
     r"""Work in rounds, as DAgger does, but spend only part of the budget in each: drive many cars with the current
clone (free), and measure how far each visited pose is from the data so far (P16.1's distance, in the observation's
units). Ask about the farthest ones, but only while the car is still in the lane (`lane.inside`): a car that has
left it is lost, and a label out there teaches the clone nothing it will use. Spread the asked poses out, so that
two of them are not near each other; add the labels, clone again (`knn_policy`, as the tests will), and drive
again.""",
     r"""Ten rounds of 300 / 10 labels; 60 cars for 400 steps per round, each recorded only until it first leaves
the lane; the distance of `lane_obs` of each recorded pose to the data's observations by a `cKDTree`; greedily pick
the farthest, skipping one within 0.25 of a pose already picked; `knn_policy` of everything after each round;
return all the asked poses and their labels, stacked."""],
    r"""
def ask_wisely(lane, demos, budget, seed=0, rounds=10, cars=60, steps=400, spacing=0.25):
    luck = np.random.default_rng(seed)
    data_obs, data_turn = demos["obs"], demos["action"]
    asked, answers = np.zeros((0, 3)), np.zeros(0)
    policy = knn_policy(data_obs, data_turn)
    for _ in range(rounds):
        at, visited, alive = lane.starts(cars, luck), [], np.ones(cars, dtype=bool)
        for _ in range(steps):                                     # driving is free: let the clone show its mistakes
            visited.append(at[alive])
            at = lane.step(at, policy(lane_obs(at)), luck)
            alive &= lane.inside(at)                               # a car that left the lane is lost: ask no more
        visited = np.concatenate(visited)
        o = lane_obs(visited)
        far, _ = cKDTree(data_obs).query(o)                        # how far each visited pose is from the data
        chosen = []
        for i in np.argsort(-far):                                 # the farthest first, spread out
            if len(chosen) == budget // rounds:
                break
            if not chosen or np.linalg.norm(o[chosen] - o[i], axis=1).min() >= spacing:
                chosen.append(i)
        said = lane.expert(visited[chosen])                        # labels only where the clone strays, still inside
        asked, answers = np.vstack([asked, visited[chosen]]), np.r_[answers, said]
        data_obs, data_turn = np.vstack([data_obs, o[chosen]]), np.r_[data_turn, said]
        policy = knn_policy(data_obs, data_turn)
    return asked, answers
""", "ask_wisely")
