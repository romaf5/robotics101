"""Part 11 · State estimation.  A belief instead of a state: histogram, Kalman, extended Kalman and particle filters."""
from common import md, code, src, video, quiz_cells, exercise_cells

PART = 11
CELLS = []

# ------------------------------------------------------------------------------------------------------ header
CELLS.append(md(r"""
---
# Part 11 · State estimation

Every controller and every planner in this course so far has been handed the state, apart from the loop of
Part 1, which averaged its last five joint readings. The PD loop of Part 6 read the joint angles, LQR in Part 8
multiplied *the* state by a gain, and the planner of Part 10 started from *the* start configuration. In
simulation that is free: the state is a variable you can print. A real robot has no
such variable. It has sensors, and sensors report something related to the state, late, and with noise: a wheel
encoder that slips, a range finder that is off by a few centimetres, a camera that sees one landmark and not the
next.

So a robot never knows its state. What it can have is a **belief**: a probability distribution over the states
it might be in. This Part is about keeping that belief up to date, which is the *estimate* box of the loop
sense → estimate → plan → control → act. Part 1's average of readings was the crudest thing that box can hold;
the filters below also know how the robot moves.

You know the statistics already: a belief is a posterior, and Bayes' rule updates it. What is specific to
robots is that the state *moves* between measurements, so the posterior is computed again and again, in two
alternating steps:

* **predict**: the robot moved, by a command it knows, with an error it does not. The belief shifts and *widens*.
* **update**: a measurement arrives. The belief is multiplied by how well each state explains it, and *narrows*.

Everything below is this one loop, with four different ways of storing the belief.

**What you build**

* A **histogram filter**: the belief as a list of probabilities, one per cell of a corridor.
* The **Kalman filter**: the belief as a Gaussian, derived from the product of two bell curves, and the meaning
  of its gain.
* An **extended Kalman filter** for a wheeled robot that measures range and bearing to landmarks, with a check
  of whether its claimed uncertainty is honest.
* A **particle filter**: the belief as a cloud of guesses, for the cases where no single bell curve fits.

**Notation.** $x$ is the state, $u$ the command, $z$ a measurement. A Gaussian belief has mean $\mu$ and
covariance $P$. Motion noise has covariance $Q$ and measurement noise has covariance $R$. (Part 8 used the
letters $Q$ and $R$ for the cost weights of LQR. The clash is traditional, and 11.3 shows it is not an
accident.) In the figures the **estimate is green**, the truth is dark grey and measurements are a lighter grey.
"""))

CELLS.append(video(11))

# ------------------------------------------------------------------------------------------------------ 11.1
CELLS.append(md(r"""
## 11.1 A belief, and the two steps that maintain it

Start with a world small enough to write the whole belief down. A robot lives in a circular corridor of 20
cells. Four of the cells have a door. The robot has one sensor, which says "door" or "wall" for the cell it is
in and is right 90% of the time, and one action, "move one cell clockwise", which usually works: with
probability 0.8 it advances one cell, with 0.1 it stays put, with 0.1 it overshoots by one.

The belief is an array `belief[i]` = the probability that the robot is in cell `i`. Both steps are one line each.

**Predict.** If the robot was in cell $j$ with probability `belief[j]` and moves $d$ cells with probability
`kernel[d]`, the probability of ending in cell $i$ sums over every way of getting there:

$$\overline{\text{bel}}(i) \;=\; \sum_d \; p(\text{move } d)\;\; \text{bel}(i - d).$$

This is a convolution: the belief is shifted by each possible displacement and the shifted copies are averaged.
Averaging shifted copies can only blur.

**Update.** The sensor says $z$. Bayes' rule, with the predicted belief as the prior:

$$\text{bel}(i) \;=\; \frac{p(z \mid i)\;\overline{\text{bel}}(i)}{\sum_j p(z \mid j)\;\overline{\text{bel}}(j)}.$$

Multiply by the likelihood of the reading in each cell, then normalise.
"""))

CELLS.append(src("estimation", "histogram_predict", "histogram_update"))

CELLS.append(code(r"""
EST, TRUTH, MEAS = PALETTE[2], INK2, MUTED          # the colours of this Part: estimate, truth, measurement

N_CELLS = 20
doors = np.zeros(N_CELLS, dtype=bool); doors[[1, 4, 5, 12]] = True
MOVE = np.array([0.0, 0.0, 0.1, 0.8, 0.1])           # centre entry = stay; then +1 cell (0.8) and +2 cells (0.1)
P_CORRECT = 0.9                                      # the door sensor is right nine times in ten

def door_likelihood(z):
    '''p(z | cell) for every cell: P_CORRECT where the cell agrees with the reading z (True = "door").'''
    return np.where(doors == z, P_CORRECT, 1 - P_CORRECT)

def entropy_bits(belief):
    '''How spread out a belief is: 0 bits = certain, log2(20) = 4.32 bits = no idea.'''
    p = belief[belief > 0]
    return float(-(p * np.log2(p)).sum()) + 0.0

rng = np.random.default_rng(3)
cell = 4                                             # where the robot really is; the filter is never told
belief = np.full(N_CELLS, 1 / N_CELLS)               # it starts with no idea
history = []
print("step   robot in cell   sensor says   entropy (bits) after predict   after update   most likely cell      p")
for step in range(5):
    if step > 0:
        cell = (cell + rng.choice([0, 1, 2], p=[0.1, 0.8, 0.1])) % N_CELLS       # the world: the move, with its slip
        belief = histogram_predict(belief, MOVE)                                 # the filter: predict
    predicted = belief
    z = doors[cell] if rng.uniform() < P_CORRECT else not doors[cell]            # the world: a reading, sometimes wrong
    belief = histogram_update(belief, door_likelihood(z))                        # the filter: update
    history.append((cell, z, predicted, belief))
    print(f"{step + 1:4d} {cell:15d} {'door' if z else 'wall':>13s} {entropy_bits(predicted):30.2f} "
          f"{entropy_bits(belief):14.2f} {belief.argmax():18d} {belief.max():6.2f}")
"""))

CELLS.append(code(r"""
fig, axes = plt.subplots(5, 2, figsize=(10, 7.5), sharex=True, sharey=True)
for row, (cell, z, predicted, updated) in enumerate(history):
    for ax, b, name in zip(axes[row], (predicted, updated), ("after moving (predict)", f"after sensing \"{'door' if z else 'wall'}\" (update)")):
        for door in np.flatnonzero(doors):
            ax.axvspan(door - 0.5, door + 0.5, color=AXIS, alpha=0.45, lw=0)
        ax.bar(np.arange(N_CELLS), b, color=EST, width=0.8)
        ax.plot(cell, 0.93, "v", color=TRUTH, ms=8)
        ax.set_ylim(0, 1); ax.set_xticks(range(0, N_CELLS, 2))
        ax.set_title(f"step {row + 1}: {name}" if row or ax is axes[0][1] else "step 1: before anything (uniform)", fontsize=10)
axes[-1][0].set_xlabel("cell"); axes[-1][1].set_xlabel("cell"); axes[2][0].set_ylabel("belief")
fig.suptitle("Green bars: the belief.  Triangle: where the robot really is.  Grey bands: doors", y=0.995)
plt.tight_layout(); plt.show()
"""))

CELLS.append(md(r"""
**What to notice**

* Read the printed entropies left to right, line by line. Every *predict* raises the entropy above the value
  the previous line ended on, and every *update* lowers it again. That is the rhythm of every filter in this
  Part: **moving costs information, sensing buys it back.**
* After the first reading ("door") the belief is four equal bars, one on each door. One measurement cannot
  tell the doors apart. What does is the *sequence*: after the move, the four bars have shifted one cell, and
  only one of them is again on a door when the sensor says "door" a second time. The two neighbouring doors
  are what make the door pattern recognisable.
* The filter never sees the triangle. From the second step on its tallest bar is under it anyway, and the
  height of that bar is the filter's own statement of how sure it is.
* Not every reading is worth the same. From step 3 on the robot is in a long stretch without doors, and
  "wall" is what most cells would say. In steps 4 and 5 those updates lower the entropy only a little, less
  than each move raises it, and the peak slowly sinks (the printed `p`). A measurement helps only as far as it
  tells places apart.
* The belief can hold several peaks at once. Remember that when the next section replaces the array by a
  single bell curve.

The histogram filter is exact for a discrete world and it is the picture to keep in mind. It does not scale:
a robot pose $(x, y, \theta)$ in a 10 m room at 5 cm and 5° resolution is $200 \times 200 \times 72 \approx 3$
million cells, each touched by every predict. Sections 11.2 to 11.6 are two ways of storing a belief more cheaply.
"""))

CELLS += quiz_cells("11.1",
    "The corridor robot's door sensor fails: from now on it says \"door\" or \"wall\" at random, with probability "
    "0.5 each, whatever cell it is in. The filter is told the new sensor model. What does an update now do to "
    "the belief?",
    ["Nothing: the likelihood is the same in every cell, so normalising removes it and the belief stays",
     "It flattens the belief a little each time, since every reading is as likely to be wrong as right",
     "It resets the belief to uniform, because a reading that explains nothing contradicts every cell",
     "It still sharpens the belief at the doors, only more slowly, as the readings average out over time"], "A",
    "With p(z | cell) = 0.5 for every cell, the product belief x likelihood is the belief times a constant, and "
    "normalising removes the constant: the posterior equals the prior. A measurement carries information only "
    "through *differences* in likelihood between states. Flattening is what predict does (and it will keep "
    "doing it, so the belief does decay, but because of the moves, not the readings). The reset to uniform in "
    "histogram_update happens only when the product is zero everywhere, which a likelihood of 0.5 never causes. "
    "And there is nothing to average out: the readings are independent of the cell.")

# ------------------------------------------------------------------------------------------------------ 11.2
CELLS.append(md(r"""
## 11.2 Gaussians make it cheap: the Kalman filter

Suppose the belief is a bell curve. Then two numbers describe it, a mean and a variance, however fine the
resolution. The question is whether predict and update *keep* it a bell curve. For a linear world with Gaussian
noise they do, exactly, and the result is the Kalman filter. Derive it in one dimension first.

**Predict in 1-D.** The belief about a position is $\mathcal N(\mu, \sigma^2)$. The robot moves by $u$, with an
error of variance $q$. The new position is the sum of two independent Gaussian variables, and for a sum
*means add and variances add*:

$$\mu \leftarrow \mu + u, \qquad \sigma^2 \leftarrow \sigma^2 + q .$$

The belief shifts and widens, as in the corridor.

**Update in 1-D.** A sensor reads $z$ = position + noise of variance $r$. Seen as a function of the unknown
position $x$, the likelihood $p(z \mid x)$ is a bell curve centred on $z$ with variance $r$. Bayes' rule
multiplies it into the prior:

$$\text{posterior}(x) \;\propto\; \exp\!\Big(-\frac{(x-\mu)^2}{2\sigma^2}\Big)\,\exp\!\Big(-\frac{(x-z)^2}{2r}\Big).$$

The exponents add. Their sum is a quadratic in $x$, so the product is again a Gaussian, and its mean and
variance can be read off by collecting the $x^2$ and the $x$ terms (completing the square). Do that on paper
now: it is the first exercise.
"""))

CELLS += exercise_cells("11.1",
    r"""
### Exercise 11.1 · The product of two Gaussians

Implement `gaussian_product(mu1, var1, mu2, var2)`. The product of the densities $\mathcal N(x; \mu_1, v_1)$ and
$\mathcal N(x; \mu_2, v_2)$ is, up to a constant factor, a Gaussian in $x$. Return its mean and its variance as
a pair `(mu, var)`.

Add the two exponents, $-\frac{(x-\mu_1)^2}{2 v_1} - \frac{(x-\mu_2)^2}{2 v_2}$, and bring the sum into the form
$-\frac{(x-\mu)^2}{2 v} + \text{const}$. The coefficient of $x^2$ gives $v$; the coefficient of $x$ then gives
$\mu$. Two sanity checks before you run the tests: the result must not change when the two Gaussians are
swapped, and combining two pieces of evidence should leave you *more* certain than either alone.
""",
    r"""
def gaussian_product(mu1, var1, mu2, var2):
    # YOUR CODE HERE: return (mu, var) of the product
    raise NotImplementedError
""",
    r"""
def _tests(fn):
    out = fn(0.0, 1.0, 2.0, 1.0)
    assert out is not None and np.shape(out) == (2,), "return a pair (mu, var)"
    mu, var = map(float, out)
    assert not np.isclose(var, 2.0), (
        "the variances were added. That is the rule for the *sum* of two random variables (predict). "
        "Multiplying two densities adds the coefficients of x²: 1/var = 1/var1 + 1/var2")
    assert np.isclose(var, 0.5), f"two equally sure sources: the variance should halve to 0.5, got {var:.3f}"
    assert np.isclose(mu, 1.0), f"two equally sure sources: the mean should be half-way, 1.0, got {mu:.3f}"

    mu, var = map(float, fn(0.0, 4.0, 10.0, 1.0))                 # a vague belief at 0, a sharp one at 10
    assert np.isclose(var, 0.8), f"variances 4 and 1: 1/var = 1/4 + 1/1, so var = 0.8, got {var:.3f}"
    assert not np.isclose(mu, 5.0), "the mean is not the plain average: the sharper Gaussian must count for more"
    assert not np.isclose(mu, 2.0), (
        "the weights are the wrong way round: the mean landed near the *vague* Gaussian. Each mean is weighted "
        "by its own precision 1/var (equivalently, by the other one's variance)")
    assert np.isclose(mu, 8.0), f"variances 4 and 1, means 0 and 10: expected the mean 8.0, got {mu:.3f}"

    rng = np.random.default_rng(0)
    for _ in range(5):
        m1, m2 = rng.normal(size=2); v1, v2 = rng.uniform(0.1, 3.0, size=2)
        mu, var = map(float, fn(m1, v1, m2, v2))
        assert np.allclose(fn(m2, v2, m1, v1), (mu, var)), "swapping the two Gaussians changed the result"
        assert var < min(v1, v2), "the product must be narrower than both factors"
        x = np.linspace(-12, 12, 4801)                           # compare with the product, computed on a grid
        prod = np.exp(-(x - m1) ** 2 / (2 * v1) - (x - m2) ** 2 / (2 * v2)); prod /= prod.sum()
        assert np.isclose(mu, prod @ x, atol=1e-3) and np.isclose(var, prod @ (x - prod @ x) ** 2, atol=1e-3), (
            f"mean or variance differs from the numerical product for N({m1:.2f}, {v1:.2f}) x N({m2:.2f}, {v2:.2f})")
""",
    r"""
def gaussian_product(mu1, var1, mu2, var2):
    # exponent: -(1/var1 + 1/var2) x²/2 + (mu1/var1 + mu2/var2) x + const
    var = 1.0 / (1.0 / var1 + 1.0 / var2)            # precisions (inverse variances) add
    mu = var * (mu1 / var1 + mu2 / var2)             # each mean weighted by its precision
    return mu, var
""", "gaussian_product")

CELLS.append(md(r"""
So multiplying densities **adds precisions** (inverse variances), and the new mean is the precision-weighted
average of the two means. Compare with predict, which adds variances. One step always loses certainty, the
other always gains it.

Now write the same result differently, with the prior $(\mu, \sigma^2)$ and the reading $(z, r)$ in the two
slots. A little algebra turns the weighted average into "the old mean, plus a fraction of the surprise":

$$\boxed{\;K = \frac{\sigma^2}{\sigma^2 + r}, \qquad \mu \leftarrow \mu + K\,(z - \mu), \qquad \sigma^2 \leftarrow (1 - K)\,\sigma^2\;}$$

$z - \mu$ is the **innovation**: what the measurement says that the prediction did not. $K$ is the **Kalman
gain**, and in this form its meaning is plain. It is a ratio of uncertainties, between 0 and 1: *my*
uncertainty, divided by mine plus the sensor's. If the sensor is perfect ($r = 0$), $K = 1$ and the estimate
jumps to the reading. If the sensor is useless ($r \to \infty$), $K = 0$ and the reading is ignored. In between,
the estimate moves the fraction $K$ of the way from the prediction to the measurement, and the variance shrinks
by the same fraction.
"""))

CELLS.append(code(r"""
def bell(x, mu, var):
    return np.exp(-(x - mu) ** 2 / (2 * var)) / np.sqrt(2 * np.pi * var)

x = np.linspace(-4, 7, 600)
mu, var, z = 0.0, 1.0, 3.0                                  # the prediction N(0, 1), and a reading of 3
fig, axes = plt.subplots(1, 3, figsize=(12, 3.3), sharey=True)
for ax, r in zip(axes, [0.2, 1.0, 5.0]):                   # a sharp sensor, one as sure as the prediction, a vague one
    K = var / (var + r)
    mu_new, var_new = mu + K * (z - mu), (1 - K) * var
    ax.plot(x, bell(x, mu, var), color=EST, ls="--", label="prediction")
    ax.plot(x, bell(x, z, r), color=MEAS, label="measurement")
    ax.fill_between(x, bell(x, mu_new, var_new), color=EST, alpha=0.45, label="updated belief")
    finish(ax, f"sensor variance r = {r}:  K = {K:.2f}", "position", legend=False)
    print(f"r = {r:3.1f}:  K = {K:.2f},  mean {mu:.1f} -> {mu_new:.2f},  variance {var:.1f} -> {var_new:.2f}")
axes[0].legend(loc="upper left"); axes[0].set_ylabel("density")
plt.tight_layout(); plt.show()
"""))

CELLS.append(md(r"""
The filled curve is always between the two others, nearer to the narrower one, and narrower than both. $K$ is
how far it has travelled from the dashed prediction to the grey measurement.

### The same thing with matrices

A real state has several components (a position *and* a velocity; a pose), and a sensor usually measures only
some combination of them. The linear-Gaussian model is

$$x' = A\,x + B\,u + w, \quad w \sim \mathcal N(0, Q) \qquad\qquad z = H\,x + v, \quad v \sim \mathcal N(0, R),$$

where $A$ moves the state forward one time step and $H$ says what the sensor would read in state $x$. The
belief is $\mathcal N(\mu, P)$ with a covariance *matrix* $P$. **Predict** is the 1-D rule with matrices in the
places of the scalars: the mean goes through the model, and the covariance is carried along by $A$ and grows
by $Q$.

$$\mu \leftarrow A\mu + Bu, \qquad P \leftarrow A P A^\top + Q .$$
"""))

CELLS.append(src("estimation", "kf_predict"))

CELLS.append(md(r"""
**Update** follows the 1-D formulas step by step. Each line below has the scalar it generalises on the right.

$$
\begin{aligned}
y &= z - H\mu && \text{innovation, in measurement units} && (z - \mu)\\
S &= H P H^\top + R && \text{how uncertain the innovation is: mine, seen through } H \text{, plus the sensor's} && (\sigma^2 + r)\\
K &= P H^\top S^{-1} && \text{gain: my uncertainty over the total} && (\sigma^2 / (\sigma^2 + r))\\
\mu &\leftarrow \mu + K y && \text{move by a fraction of the surprise} \\
P &\leftarrow (I - K H)\,P && \text{and become more certain} && ((1 - K)\,\sigma^2)
\end{aligned}
$$

$K$ has one row per state component and one column per measurement component: it converts a surprise in
measurement units into a correction of the state. The new thing, compared with 1-D, is the factor $P H^\top$ in
front. It is the covariance between the state and the predicted measurement, and it lets a measurement correct
state components that it *does not measure*, as long as $P$ says they are correlated with one that it does.
The experiment after the exercise shows that happening.
"""))

CELLS += exercise_cells("11.2",
    r"""
### Exercise 11.2 · The Kalman update

Implement `my_kf_update(mu, P, z, H, R)` from the five lines above. `mu` has shape `(n,)`, `P` is `(n, n)`, the
measurement `z` has shape `(m,)`, `H` is `(m, n)` and `R` is `(m, m)`. Return the new mean and covariance as a
pair `(mu, P)`; do not change the inputs.

The tests compare your result with Bayes' rule computed a different way (by adding precisions, as in
Exercise 11.1), including a case where the sensor measures only one of two state components.
""",
    r"""
def my_kf_update(mu, P, z, H, R):
    # YOUR CODE HERE: innovation, its covariance, the gain, then the new mean and covariance
    raise NotImplementedError
""",
    r"""
def _tests(fn):
    def bayes(mu, P, z, H, R):                       # the same posterior by adding precisions (the "information form")
        P_new = np.linalg.inv(np.linalg.inv(P) + H.T @ np.linalg.inv(R) @ H)
        return P_new @ (np.linalg.inv(P) @ mu + H.T @ np.linalg.inv(R) @ z), P_new

    # Case 1: one number, measured directly. Prior N(0, 1), reading 3 with variance 1: K = 1/2.
    args = [np.array([0.0]), np.array([[1.0]]), np.array([3.0]), np.array([[1.0]]), np.array([[1.0]])]
    before = [a.copy() for a in args]
    out = fn(*args)
    assert out is not None and len(out) == 2, "return a pair (mu, P)"
    mu, P = np.asarray(out[0], dtype=float), np.asarray(out[1], dtype=float)
    assert all(np.array_equal(a, b) for a, b in zip(args, before)), "an input array was modified; build new ones"
    assert mu.shape == (1,) and P.shape == (1, 1), f"shapes: expected mu (1,) and P (1, 1), got {mu.shape} and {P.shape}"
    assert not np.isclose(mu[0], 3.0), (
        "the estimate jumped all the way to the reading, as if the sensor were perfect: S must include the "
        "sensor's own noise, S = H P Hᵀ + R")
    assert np.isclose(mu[0], 1.5), f"case 1: prior 0 ± 1, reading 3 ± 1: the mean should be 1.5, got {mu[0]:.3f}"
    assert not np.isclose(P[0, 0], 1.0), "the covariance did not change: an update must shrink it, P = (I - K H) P"
    assert np.isclose(P[0, 0], 0.5), f"case 1: the variance should halve to 0.5, got {P[0, 0]:.3f}"

    # Case 2: two correlated components, only the first is measured.
    mu0, P0 = np.array([1.0, -0.5]), np.array([[0.5, 0.3], [0.3, 0.4]])
    z, H, R = np.array([1.6]), np.array([[1.0, 0.0]]), np.array([[0.1]])
    try:
        out = fn(mu0, P0, z, H, R)
    except ValueError as error:                      # NumPy's complaint about shapes that do not match
        raise AssertionError("case 2 (one measurement of a two-component state) raised a shape error. The state and "
                             "the measurement live in different spaces: the innovation is z - H @ mu, and H or "
                             f"H.T belongs wherever the two meet. NumPy said: {error}")
    mu, P = [np.asarray(a, dtype=float) for a in out]
    want_mu, want_P = bayes(mu0, P0, z, H, R)
    assert mu.shape == (2,) and P.shape == (2, 2), f"shapes: expected mu (2,) and P (2, 2), got {mu.shape} and {P.shape}"
    assert not np.isclose(mu[1], mu0[1]), (
        "the unmeasured component did not move. It is correlated with the measured one (P[0, 1] = 0.3), and "
        "K = P Hᵀ S⁻¹ must use the whole of P, not only the measured entry")
    assert np.allclose(mu, want_mu), f"case 2: expected the mean {want_mu.round(4)}, got {mu.round(4)}"
    assert np.allclose(P, want_P), f"case 2: the mean is right but the covariance is not: expected\n{want_P.round(4)}\ngot\n{P.round(4)}"

    # Case 3: three components, two measurements that mix them.
    rng = np.random.default_rng(1)
    L = rng.normal(size=(3, 3)); P0 = L @ L.T + 0.1 * np.eye(3); mu0 = rng.normal(size=3)
    H = rng.normal(size=(2, 3)); R = np.diag([0.2, 0.05]); z = rng.normal(size=2)
    mu, P = [np.asarray(a, dtype=float) for a in fn(mu0, P0, z, H, R)]
    want_mu, want_P = bayes(mu0, P0, z, H, R)
    assert np.allclose(mu, want_mu) and np.allclose(P, want_P), "case 3 (H is 2x3): the result differs from Bayes' rule"
""",
    r"""
def my_kf_update(mu, P, z, H, R):
    y = z - H @ mu                                   # innovation
    S = H @ P @ H.T + R                              # its covariance
    K = P @ H.T @ np.linalg.inv(S)                   # gain
    return mu + K @ y, (np.eye(len(mu)) - K @ H) @ P
""", "my_kf_update")

CELLS.append(md(r"""
The package's version, used from here on, has two differences. It also returns the gain $K$, so that it can be
plotted. And it writes the covariance update in the longer **Joseph form**
$P \leftarrow (I - KH)\,P\,(I - KH)^\top + K R K^\top$, which is algebraically the same but is a sum of two
symmetric positive terms. The short form subtracts two nearly equal matrices, and after thousands of updates
rounding can leave a $P$ that is no longer symmetric or positive, at which point the filter fails without
any warning.
"""))

CELLS.append(src("estimation", "kf_update"))

CELLS.append(md(r"""
**Tracking a cart.** A cart rolls along a track, pushed around by random accelerations. Its state is
$x = (\text{position}, \text{velocity})$, and over one time step $\Delta t$

$$A = \begin{pmatrix} 1 & \Delta t \\ 0 & 1 \end{pmatrix}, \qquad H = \begin{pmatrix} 1 & 0 \end{pmatrix}:$$

position advances by velocity times $\Delta t$, and the only sensor reads the position, with a standard
deviation of half a metre. The velocity is never measured.
"""))

CELLS.append(code(r"""
dt = 0.1
A_cart = np.array([[1.0, dt], [0.0, 1.0]])
H_cart = np.array([[1.0, 0.0]])
G = np.array([dt**2 / 2, dt])                       # what a random acceleration held for dt does to (position, velocity)
SIGMA_A, SIGMA_Z = 0.5, 0.5                         # acceleration noise (m/s²) and position-sensor noise (m)
Q_cart, R_cart = SIGMA_A**2 * np.outer(G, G), np.array([[SIGMA_Z**2]])

rng = np.random.default_rng(0)
x = np.array([0.0, 1.0])                            # the true cart: at 0 m, rolling at 1 m/s
mu, P = np.zeros(2), np.diag([1.0, 4.0])            # the filter's first belief: near 0 m, velocity anyone's guess
true_states, readings, estimates, sigmas, gains = [], [], [], [], []
for k in range(150):
    x = A_cart @ x + G * rng.normal(0.0, SIGMA_A)               # the world
    z = H_cart @ x + rng.normal(0.0, SIGMA_Z, size=1)
    mu, P = kf_predict(mu, P, A_cart, Q_cart)                   # the filter
    mu, P, K = kf_update(mu, P, z, H_cart, R_cart)
    true_states.append(x); readings.append(z[0]); estimates.append(mu); sigmas.append(np.sqrt(np.diag(P))); gains.append(K[:, 0])
true_states, readings, estimates, sigmas, gains = map(np.array, (true_states, readings, estimates, sigmas, gains))
t = dt * np.arange(1, 151)

fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
axes[0].plot(t, readings, ".", color=MEAS, ms=4, label="position readings")
axes[0].plot(t, true_states[:, 0], color=TRUTH, label="truth")
axes[0].plot(t, estimates[:, 0], color=EST, label="estimate")
finish(axes[0], "Position", "time (s)", "m")
axes[1].plot(t, true_states[:, 1], color=TRUTH, label="truth")
axes[1].plot(t, estimates[:, 1], color=EST, label="estimate")
axes[1].fill_between(t, estimates[:, 1] - 2 * sigmas[:, 1], estimates[:, 1] + 2 * sigmas[:, 1], color=EST, alpha=0.2, label="± 2 sigma")
axes[1].set_ylim(-1.5, 3.5)
finish(axes[1], "Velocity (never measured)", "time (s)", "m/s")
axes[2].plot(t, gains[:, 0], color=PALETTE[0], label="K[0]: position per metre of surprise")
axes[2].plot(t, gains[:, 1], color=PALETTE[6], label="K[1]: velocity (m/s) per metre of surprise")
finish(axes[2], "The gain settles", "time (s)", "gain")
plt.tight_layout(); plt.show()

rms = lambda e: float(np.sqrt(np.mean(e**2)))
print(f"position error (rms, after 2 s):  raw readings {rms(readings[20:] - true_states[20:, 0]):.2f} m,  estimate {rms(estimates[20:, 0] - true_states[20:, 0]):.2f} m")
print(f"velocity error (rms, after 2 s):  estimate {rms(estimates[20:, 1] - true_states[20:, 1]):.2f} m/s,  the filter's own sigma at the end {sigmas[-1, 1]:.2f} m/s")
print("position gain K[0] at steps 1, 2, 5, 20, 150:", gains[[0, 1, 4, 19, 149], 0].round(3))
print("velocity gain K[1] at steps 1, 2, 5, 20, 150:", gains[[0, 1, 4, 19, 149], 1].round(3))
"""))

CELLS.append(md(r"""
**What to notice**

* The estimate is closer to the truth than the readings it is made from (first printed line): each reading is
  averaged with a prediction that carries the memory of all the earlier ones.
* The filter estimates the **velocity**, which no sensor measures. The second row of $K$ is not zero: the
  predict step makes position and velocity correlated in $P$ (if the cart is faster than I think, it will be
  further along than I think), so a position surprise corrects the velocity too.
* The position gain starts high and falls (the printed `K[0]`). At the first step the prior is vague and the
  filter adopts most of the reading; as its own certainty grows it trusts each new reading less. Then it stops
  falling: each predict adds $Q$, each update removes a fraction, and the two balance. (The velocity gain
  first rises: one position reading says nothing about speed, two a short time apart do.)
* Look at the loop again: `K` and `P` never touch `z`. In a linear Kalman filter the uncertainty and the gain
  depend on the model ($A$, $H$, $Q$, $R$) and on nothing the sensor says. They could be computed before the
  cart moves.
"""))

# ------------------------------------------------------------------------------------------------------ 11.3
CELLS.append(md(r"""
## 11.3 What the gain means

Because the gain does not depend on the data, its steady value can be found by running only the covariance half
of the filter until it stops changing. Do that for the cart with sensors from excellent to useless.
"""))

CELLS.append(code(r"""
def steady_gain(Q, R, max_steps=5000):
    '''The gain the cart's filter settles to: the predict/update recursion on P alone, with no data.'''
    P, K_before, no_data = np.eye(2), np.zeros(2), np.zeros(1)
    for _ in range(max_steps):
        _, P = kf_predict(np.zeros(2), P, A_cart, Q)
        _, P, K = kf_update(np.zeros(2), P, no_data, H_cart, R)
        if np.allclose(K[:, 0], K_before, rtol=0, atol=1e-10):          # it has stopped changing
            break
        K_before = K[:, 0]
    return K[:, 0]

sensor_sigmas = np.logspace(-4, 1, 11)
k_position = np.array([steady_gain(Q_cart, np.array([[s**2]]))[0] for s in sensor_sigmas])

fig, ax = plt.subplots(figsize=(7.5, 3.6))
ax.semilogx(sensor_sigmas, k_position, "o-", color=PALETTE[0])
ax.axvline(SIGMA_Z, color=MUTED, ls=":", lw=1.2); ax.text(SIGMA_Z * 0.8, 0.9, "the sensor of 11.2", color=MUTED, ha="right")
ax.set_ylim(-0.03, 1.03)
finish(ax, "Steady-state gain of the cart filter", "sensor noise, standard deviation (m)", "position gain K")
plt.show()

for s in [0.0001, 0.01, 0.5, 10.0]:
    print(f"sensor sigma {s:7.4f} m  ->  steady position gain {steady_gain(Q_cart, np.array([[s**2]]))[0]:.3f}")
print("\nQ and R both multiplied by 100: same gain?", np.allclose(steady_gain(100 * Q_cart, 100 * R_cart), steady_gain(Q_cart, R_cart)))
"""))

CELLS.append(md(r"""
**What to notice**

* The curve runs from 1 on the left to 0 on the right. A precise sensor is believed almost entirely; a poor
  one moves the estimate by a few percent per reading, so the filter is in effect averaging many readings and
  relying on its model in between. A small gain means a smooth estimate that reacts late; a large one means a
  jumpy estimate that reacts at once. The Kalman gain is the best trade for the stated noise levels.
* Only the **ratio** of $Q$ to $R$ matters (last line). The filter does not care whether both the model and
  the sensor are bad or both are good, only which one deserves more trust. In practice $Q$ and $R$ are rarely
  known; they are the tuning knobs of a Kalman filter, and this plot is what the knobs do.
* If the recursion in `steady_gain` looks familiar, it is: it is the Riccati recursion that gave LQR its gain
  in Part 8, with $A^\top$ in the place of $A$ and $H^\top$ in the place of $B$, and with the noise covariances
  $Q$, $R$ where the costs $Q$, $R$ stood. Estimation and control are the same mathematical problem, mirrored.
  A cheap, well-trusted sensor plays the part of cheap control effort: both give a high gain.
"""))

CELLS += quiz_cells("11.2",
    "A wheeled robot runs a Kalman filter at steady state. It drives off a carpet onto wet tiles, where its wheels "
    "slip unpredictably; the designer accounts for this by making the process noise Q ten times larger. The "
    "sensor and R are unchanged. What happens to the steady-state gain?",
    ["It rises: the prediction now deserves less trust, so the same sensor earns a larger share of the update",
     "It falls: with more noise in the system, each reading must be averaged with more of its predecessors",
     "It stays the same: the gain is the sensor's share of the trust, and the sensor has not changed",
     "It stays the same until the innovations grow, as the gain is computed from the measured surprises"], "A",
    "The gain compares the two uncertainties: K = (my uncertainty) / (mine + the sensor's). A larger Q makes "
    "the predicted covariance larger at every step, so the same sensor now deserves a larger share. Averaging "
    "over more readings is the right response to a *noisier sensor* (larger R), which is the opposite change. "
    "The gain does depend on R, but on Q as well: only their ratio matters. And a Kalman filter's gain never "
    "looks at the innovations; it is fixed by A, H, Q and R. (Filters that do adapt Q from the innovations "
    "exist, and are called adaptive.)")

# ------------------------------------------------------------------------------------------------------ 11.4
CELLS.append(md(r"""
## 11.4 A robot that drives: the unicycle and its sensor

The rest of this Part uses a robot that is closer to a real one. A **unicycle** is the simplest model of a
wheeled robot (a differential-drive base, a robot vacuum): it has a pose
$x = (x, y, \theta)$ in the plane, with the heading $\theta$ measured counter-clockwise from the world's
$x$ axis, and two inputs $u = (v, \omega)$: forward speed and turn rate. It can only move the way it is facing.

Holding $(v, \omega)$ for a time $\Delta t$ drives the robot along a circular arc that turns by
$\Delta\theta = \omega\,\Delta t$. `unicycle_step` moves it along that arc exactly: the straight line from the
start of the arc to its end (the chord) has length $v\,\Delta t\,\frac{\sin(\Delta\theta/2)}{\Delta\theta/2}$
and points along the average heading $\theta + \Delta\theta/2$.

The sensor measures **landmarks**: points whose positions the robot has on a map. For a landmark at
$(l_x, l_y)$ it returns

$$\text{range } r = \sqrt{(l_x - x)^2 + (l_y - y)^2}, \qquad \text{bearing } \varphi = \operatorname{atan2}(l_y - y,\; l_x - x) - \theta .$$

The bearing is the direction of the landmark *relative to the robot's heading*: zero is straight ahead,
positive is to the left, $\pm\pi$ is straight behind. This is what a laser scanner or a camera that recognises
a marker reports. Both functions are non-linear in the pose (sines, cosines, a square root, an arctangent), and
that is the point: the Kalman filter of 11.2 does not apply as it stands.
"""))

CELLS.append(src("envs.unicycle", "unicycle_step", "range_bearing"))

CELLS.append(code(r"""
pose = np.array([5.0, 5.0, np.pi / 2])                      # in the middle of the room, facing +y
for name, landmark in [("ahead", [5.0, 8.0]), ("to the left", [2.0, 5.0]), ("to the right", [8.0, 5.0]), ("behind, a little to the left", [4.9, 1.0]), ("behind, a little to the right", [5.1, 1.0])]:
    r, phi = range_bearing(pose, np.array(landmark))
    print(f"landmark {name:29s} range {r:.2f} m,  bearing {phi:+.3f} rad ({np.rad2deg(phi):+6.1f}°)")
"""))

CELLS.append(md(r"""
Look at the last two lines. The two landmarks are 20 cm apart, and their bearings differ by almost $2\pi$: one
is just under $+\pi$, the other just above $-\pi$. An angle is a direction, and the number that stores it has
a seam where it jumps. Every filter that subtracts two angles has to deal with the seam. 11.5 returns to it.

**The world for the rest of this Part.** A 10 m × 10 m room with six landmarks. The robot is commanded round a
figure-eight for 44 seconds. Its wheels do not do exactly what they are told: each step, the speed and the turn
rate that actually happen differ from the command by a little noise.

The simplest "estimator" ignores the sensor and trusts the commands: start from the known initial pose and
integrate what was *commanded*. This is **dead reckoning** (wheel odometry on a real robot).
"""))

CELLS.append(code(r"""
from r101.envs.unicycle import LANDMARKS, drive, observe, figure_eight

DT, STEPS = 0.1, 440
U = figure_eight(STEPS, DT)                                  # the commands [v, omega], one row per step
X0 = np.array([5.0, 5.0, 0.0])
MOTION_NOISE = np.array([0.1, 0.1])                          # std of the error on v (m/s) and on omega (rad/s)

X_dead = drive(X0, U, DT, np.zeros(2), np.random.default_rng(0))         # no noise: exactly what was commanded
runs = [drive(X0, U, DT, MOTION_NOISE, np.random.default_rng(seed)) for seed in range(30)]    # 30 real outcomes
X_true = runs[3]
drifts = np.array([np.linalg.norm(X[:, :2] - X_dead[:, :2], axis=1) for X in runs])
time_axis = DT * np.arange(STEPS + 1)

fig, (left, right) = plt.subplots(1, 2, figsize=(11.5, 4.6))
left.plot(*LANDMARKS.T, "*", color=PALETTE[3], ms=13, label="landmarks")
left.plot(*X_true[:, :2].T, color=TRUTH, label="where the robot went")
left.plot(*X_dead[:, :2].T, color=EST, ls="--", label="dead reckoning")
left.plot(*X_true[-1, :2], "o", color=TRUTH); left.plot(*X_dead[-1, :2], "o", color=EST)
left.set(xlim=(0, 10), ylim=(0, 10), aspect="equal")
finish(left, "One run", "x (m)", "y (m)", legend=False)
left.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=3, fontsize=9)
right.plot(time_axis, drifts.T, color=MUTED, lw=0.6, alpha=0.5)
right.plot(time_axis, drifts.mean(axis=0), color=EST, lw=2.5, label="mean of 30 runs")
finish(right, "Position error of dead reckoning, 30 runs", "time (s)", "m")
plt.tight_layout(); plt.show()

print("mean position error over 30 runs after 5 s, 10 s, 20 s, 40 s:", drifts.mean(axis=0)[[50, 100, 200, 400]].round(2), "m")
print(f"the run on the left: final error {drifts[3, -1]:.2f} m, largest error {drifts[3].max():.2f} m")
"""))

CELLS.append(md(r"""
**What to notice**

* The dashed path is a perfect figure-eight, because it is the plan and not the outcome. The real robot's
  loops do not close.
* The error grows with time (the printed means), and nothing ever pulls a dead-reckoned estimate back: each
  step's error is added to all the earlier ones. A heading error is the expensive kind, because every later
  step is then driven in a slightly wrong direction.
* It grows in waves, and a single run (thin lines) can have its error shrink for a while. On a closed curve a
  heading error pushes the robot one way during half a loop and back during the other half, so some of the
  drift cancels. That is the geometry of the path and not information: on a long straight corridor there
  would be no such luck. Dead reckoning is predict without update, the left column of the corridor figure
  repeated for ever.
"""))

# ------------------------------------------------------------------------------------------------------ 11.5
CELLS.append(md(r"""
## 11.5 The extended Kalman filter

The Kalman filter needs a linear model. The unicycle's model is not linear, but over one short step and near
one particular pose, it is *nearly* linear. The **extended Kalman filter** (EKF) uses the Kalman equations with
that local approximation:

* the **mean** goes through the true non-linear functions: $\mu \leftarrow f(\mu, u)$ for the motion, and the
  predicted measurement is $h(\mu)$;
* the **covariance** goes through their **Jacobians**, evaluated at the current estimate. A Jacobian is the
  matrix of partial derivatives, the same object as the arm's Jacobian in Part 4: it says how a small change of
  the input changes the output. $G = \partial f/\partial x$ takes the place of $A$, and
  $H = \partial h/\partial x$ takes the place of the measurement matrix.

For the unicycle the motion noise is on the inputs (the wheels), so it reaches the state through a third
Jacobian $V = \partial f/\partial u$: if the input noise has covariance $M$, the state receives $V M V^\top$,
which plays the part of $Q$.

$$\text{predict:}\quad \mu \leftarrow f(\mu, u), \quad P \leftarrow G P G^\top + V M V^\top
\qquad\qquad \text{update:}\quad y = z - h(\mu), \;\text{then as in 11.2 with } H .$$

Read one entry of $G$ to see that these matrices mean something. $G_{13} = \partial x'/\partial\theta = -c\,\sin(\cdot)$,
where $c$ is the distance driven in the step: if the heading is a little larger than believed, the robot ends
up displaced sideways, in proportion to how far it drove. That entry is how a heading uncertainty turns into
a position uncertainty.
"""))

CELLS.append(src("estimation", "unicycle_jacobians", "range_bearing_jacobian", "ekf_predict", "ekf_update"))

CELLS.append(code(r"""
# Never trust a hand-derived Jacobian: compare each with finite differences (numeric_jacobian is Part 4's).
x_test, u_test, lm_test = np.array([1.0, 2.0, 0.7]), np.array([0.8, 0.3]), np.array([4.0, 5.0])
G, V = unicycle_jacobians(x_test, u_test, DT)
print("G matches finite differences:", np.allclose(G, numeric_jacobian(lambda s: unicycle_step(s, u_test, DT), x_test), atol=1e-6))
print("V matches finite differences:", np.allclose(V, numeric_jacobian(lambda c: unicycle_step(x_test, c, DT), u_test), atol=1e-6))
print("H matches finite differences:", np.allclose(range_bearing_jacobian(x_test, lm_test),
                                                   numeric_jacobian(lambda s: range_bearing(s, lm_test), x_test), atol=1e-6))
"""))

CELLS.append(md(r"""
Now run it. The robot's sensor has a limited reach: it sees a landmark only within 3 m. On parts of the
figure-eight it sees two landmarks, on others none at all, and then the filter can only predict.
"""))

CELLS.append(code(r"""
MEAS_NOISE = np.array([0.1, 0.03])                           # std of a range reading (m) and of a bearing (rad, about 1.7°)
SENSOR_RANGE = 3.0
M_INPUT, R_SENSOR = np.diag(MOTION_NOISE**2), np.diag(MEAS_NOISE**2)

def make_world(seed, x0=X0, sensor_range=SENSOR_RANGE):
    '''One run of the robot: its true poses (STEPS + 1, 3) and the measurements it received after each step.'''
    rng = np.random.default_rng(seed)
    X = drive(x0, U, DT, MOTION_NOISE, rng)
    Z = [observe(X[k + 1], LANDMARKS, MEAS_NOISE, rng, max_range=sensor_range) for k in range(STEPS)]
    return X, Z

def run_ekf(X, Z, mu0, P0):
    '''EKF along one run. Returns the means (STEPS, 3) and the covariances (STEPS, 3, 3) after each step.'''
    mu, P = np.array(mu0, dtype=float), np.array(P0, dtype=float)
    means, covs = [], []
    for k in range(STEPS):
        mu, P = ekf_predict(mu, P, U[k], DT, M_INPUT)
        for index, z in Z[k]:                                # each visible landmark is one more update
            mu, P = ekf_update(mu, P, z, LANDMARKS[index], R_SENSOR)
        means.append(mu); covs.append(P)
    return np.array(means), np.array(covs)

def ellipse(mean, cov, n_sigma=2.0):
    '''Points on the n-sigma contour of a 2-D Gaussian, one per row.'''
    values, vectors = np.linalg.eigh(cov)                    # principal axes and the variances along them
    angle = np.linspace(0, 2 * np.pi, 60)
    circle = np.column_stack([np.cos(angle), np.sin(angle)])
    return mean + n_sigma * circle @ (vectors * np.sqrt(values)).T        # stretch the unit circle, then turn it

X_true, Z = make_world(seed=3)
means, covs = run_ekf(X_true, Z, mu0=X0, P0=np.diag([0.01, 0.01, 0.01]))
n_seen = np.array([len(z) for z in Z])

fig, ax = plt.subplots(figsize=(8.6, 6.4))
ax.plot(*LANDMARKS.T, "*", color=PALETTE[3], ms=13, label="landmarks")
ax.plot(*X_true[:, :2].T, color=TRUTH, lw=1.2, label="truth")
ax.plot(*means[:, :2].T, color=EST, lw=1.2, label="EKF estimate")
for k in range(0, STEPS, 8):
    ax.plot(*ellipse(means[k, :2], covs[k, :2, :2], n_sigma=3).T, color=EST if n_seen[k] else PALETTE[7], lw=1.1)
ax.plot([], [], color=EST, label="3-sigma ellipse, a landmark in view"); ax.plot([], [], color=PALETTE[7], label="3-sigma ellipse, none in view")
ax.set(xlim=(1.5, 8.5), ylim=(0.5, 9.5), aspect="equal")
finish(ax, "The position uncertainty along the path", "x (m)", "y (m)", legend=False)
ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=9)
plt.show()

sigma_xy = np.sqrt(covs[:, 0, 0] + covs[:, 1, 1])
print(f"steps with no landmark in view: {np.mean(n_seen == 0):.0%}")
print(f"position sigma: smallest {sigma_xy.min():.3f} m, largest {sigma_xy.max():.3f} m")
print(f"position error: mean {np.linalg.norm(means[:, :2] - X_true[1:, :2], axis=1).mean():.3f} m  (dead reckoning on this run: {np.linalg.norm(X_dead[1:, :2] - X_true[1:, :2], axis=1).mean():.3f} m)")
"""))

CELLS.append(md(r"""
**What to notice**

* The ellipse *breathes*. Where no landmark is within reach (red), each predict adds a little uncertainty and
  the ellipse swells, as dead reckoning would for ever. The first measurement afterwards collapses it (green).
  Predict widens, update narrows, now drawn on the floor of a room.
* The swollen ellipses are not round. They are stretched along the direction the filter is least sure of, and
  the off-diagonal entries of $P$ are what tilts them.
* The printed error is a few centimetres, far below dead reckoning's on the same run.

**Is the filter honest?** An estimate comes with a claimed uncertainty $P$, and a planner or a safety check
will act on that claim, so it has to be checked. Two ways. First, plot the error of each state component with
the filter's own $\pm 2\sigma$ band: about 95% of the time the error should be inside. Second, squash the
whole error vector $e = \mu - x$ into one number, the **normalised estimation error squared**

$$\text{NEES} = e^\top P^{-1} e ,$$

the squared error measured in units of the claimed uncertainty. If $P$ describes the errors honestly, NEES
averages to the dimension of the state, here 3. Well above 3 means the filter is **overconfident** (errors
larger than it claims); well below means it is too cautious.
"""))

CELLS.append(src("estimation", "nees"))

CELLS.append(code(r"""
def pose_errors(means, X):
    '''Estimate minus truth at every step, with the heading error wrapped.'''
    errors = means - X[1:]
    errors[:, 2] = wrap_angle(errors[:, 2])
    return errors

def nees_along(means, covs, X):
    return np.array([nees(e, P) for e, P in zip(pose_errors(means, X), covs)])

errors, scores = pose_errors(means, X_true), nees_along(means, covs, X_true)
sigmas = np.sqrt(np.diagonal(covs, axis1=1, axis2=2))
step_times = DT * np.arange(1, STEPS + 1)

fig, axes = plt.subplots(1, 3, figsize=(13, 3.4))
for i, (ax, name, unit) in enumerate(zip(axes, ["x", "y", "heading"], ["m", "m", "rad"])):
    ax.fill_between(step_times, -2 * sigmas[:, i], 2 * sigmas[:, i], color=EST, alpha=0.25, label="± 2 sigma claimed")
    ax.plot(step_times, errors[:, i], color=TRUTH, lw=1, label="actual error")
    finish(ax, f"{name} error", "time (s)", unit, legend=(i == 0))
plt.tight_layout(); plt.show()

inside = np.mean(np.abs(errors) < 2 * sigmas, axis=0)
print("fraction of steps with the error inside ± 2 sigma (x, y, heading):", inside.round(2))
many = []
for seed in range(6):
    X_s, Z_s = make_world(seed)
    many.append(nees_along(*run_ekf(X_s, Z_s, mu0=X0, P0=np.diag([0.01, 0.01, 0.01])), X_s).mean())
print(f"NEES averaged over this run: {scores.mean():.2f};  over 6 runs: {np.mean(many):.2f}  (an honest filter gives 3)")
"""))

CELLS.append(md(r"""
**What to notice.** The error wanders inside the band, and the band itself breathes with the ellipses. The
average NEES is close to 3. Here the EKF is an honest filter, and the reason matters: its uncertainty stays
small (centimetres to a couple of decimetres, a few degrees), and over so small a region the unicycle really is almost linear.

### Checking without the truth: the innovation test

NEES needs the true state, which a robot never has. There is a check that needs only what the filter itself
has. Before it uses a reading, the filter makes a claim about its own surprise: the innovation $y = z - h(\mu)$
should be a draw from $\mathcal N(0, S)$, with $S = H P H^\top + R$ from the update. Measure the actual $y$ in
units of that claim:

$$d^2 = y^\top S^{-1} y .$$

This is the **squared Mahalanobis distance** of the innovation: the squared length of $y$ after its component
along each principal axis of $S$ has been divided by the standard deviation $S$ claims along that axis (in 1-D
it is $y^2 / S$, the surprise counted in sigmas, squared). NEES above is the same kind of number, for the estimation error instead of the innovation.
In filtering, $d^2$ is called the **normalised innovation squared** (NIS), and unlike NEES it needs no ground
truth: a robot can compute it for every reading it gets.

If the filter is honest, $d^2$ follows a **chi-squared distribution with as many degrees of freedom as the
measurement has components**: 2 here, a range and a bearing. So it averages 2, and for 2 degrees of freedom the
chance of exceeding a value $c$ is $e^{-c/2}$, so only 1% of good readings score above
$-2 \ln 0.01 \approx 9.2$. That is the standard defence against outliers, called **gating**: compute $d^2$
before using a reading, and discard the reading if $d^2$ is above the threshold. The cell below scores every
reading of the run above, then makes one reading wrong on purpose.
"""))

CELLS.append(code(r"""
GATE = -2 * np.log(0.01)                     # chi-squared, 2 degrees of freedom: P(d² > GATE) = exp(-GATE / 2) = 1%
OUTLIER_STEP = 200 + int(np.argmax(n_seen[200:] > 0))       # the first step after 20 s with a landmark in view
OUTLIER = np.array([1.0, 0.0])                               # a reflection: that reading's range made 1 m too long

def innovation(mu, P, z, landmark):
    '''What ekf_update computes before it moves the estimate: the innovation y, its covariance S, and H.'''
    H = range_bearing_jacobian(mu, landmark)                 # the same Jacobian the update uses
    y = z - range_bearing(mu, landmark)
    y[1] = wrap_angle(y[1])
    return y, H @ P @ H.T + R_SENSOR, H

mu, P, nis = X0.copy(), np.diag([0.01, 0.01, 0.01]), []      # the run of 11.5 again, scoring each reading first
for k in range(STEPS):
    mu, P = ekf_predict(mu, P, U[k], DT, M_INPUT)
    for index, z in Z[k]:
        y, S, H = innovation(mu, P, z, LANDMARKS[index])
        nis.append(y @ np.linalg.solve(S, y))                # the squared Mahalanobis distance of the innovation
        if k == OUTLIER_STEP and index == Z[k][0][0]:
            y_bad, S_bad, _ = innovation(mu, P, z + OUTLIER, LANDMARKS[index])
            outlier, honest = y_bad @ np.linalg.solve(S_bad, y_bad), nis[-1]
            change = ekf_update(mu, P, z, LANDMARKS[index], R_SENSOR)[0] - mu
            change[2] = wrap_angle(change[2])
            same_step = np.allclose(change, P @ H.T @ np.linalg.solve(S, y))        # K y, with K = P Hᵀ S⁻¹
        mu, P = ekf_update(mu, P, z, LANDMARKS[index], R_SENSOR)
nis = np.array(nis)

print("same run as 11.5:", np.allclose(mu, means[-1]), "| this y and S give ekf_update's own correction:", same_step)
print(f"{len(nis)} readings: average NIS {nis.mean():.2f} (2 if honest); above the gate {GATE:.2f}: {np.mean(nis > GATE):.1%} (1% if honest)")
print(f"step {OUTLIER_STEP + 1}: the real reading scores {honest:.2f}; with its range 1 m too long it scores {outlier:.0f}, "
      f"so the gate {'rejects' if outlier > GATE else 'accepts'} it")
"""))

CELLS.append(md(r"""
**What to notice**

* The average NIS is close to 2, and about 1% of the honest readings land above the gate (second line): the
  filter's claims about its own surprises hold up. It is the verdict NEES gave, reached this time without the
  truth.
* The corrupted reading scores far above 9.2 and is rejected (last line). Without the gate nothing would stop
  it: `ekf_update` moves the estimate by $K y$ for whatever $z$ it is given. The threshold is a trade: a lower
  gate catches smaller outliers and throws away more good readings.

### What linearisation costs

The EKF pushes the covariance through a tangent, and a tangent is only good near the point where it touches.
To see it fail, give the filter a large uncertainty and no measurements. The robot's position is known but its
heading is not (standard deviation $\sigma_\theta$), and it drives 3 m straight ahead. Compare the EKF's
predicted Gaussian with the truth, found by brute force: draw 3000 possible headings and drive each one.
"""))

CELLS.append(code(r"""
rng = np.random.default_rng(0)
straight = np.array([1.0, 0.0])                              # 1 m/s, no turn; 30 steps of 0.1 s = 3 m
fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
print("heading sigma   EKF mean x   true mean x   inside the 2-sigma ellipse (honest: 86%)   mean NEES (honest: 2)")
for ax, sigma_theta in zip(axes, [0.1, 0.4, 1.0]):
    mu, P = np.zeros(3), np.diag([1e-4, 1e-4, sigma_theta**2])
    samples = rng.multivariate_normal(mu, P, size=3000)      # 3000 robots drawn from the same initial belief
    for _ in range(30):
        mu, P = ekf_predict(mu, P, straight, DT, M_INPUT)
        samples = unicycle_step(samples, straight + rng.normal(0.0, MOTION_NOISE, size=(3000, 2)), DT)
    offsets = samples[:, :2] - mu[:2]
    score = np.einsum("ni,ij,nj->n", offsets, np.linalg.inv(P[:2, :2]), offsets)      # each sample's 2-D NEES
    ax.plot(*samples[:, :2].T, ".", color=TRUTH, ms=2, alpha=0.4)
    ax.plot(*ellipse(mu[:2], P[:2, :2], n_sigma=2).T, color=EST, lw=2)
    ax.plot(*mu[:2], "o", color=EST)
    ax.plot(*samples[:, :2].mean(axis=0), "x", color=PALETTE[7], ms=9, mew=2.5)
    ax.set(xlim=(-1.5, 4), ylim=(-3.6, 3.6), aspect="equal")
    finish(ax, f"heading sigma {sigma_theta} rad ({np.rad2deg(sigma_theta):.0f}°)", "x (m)", "y (m)", legend=False)
    print(f"{sigma_theta:9.1f} rad {mu[0]:10.2f} m {samples[:, 0].mean():11.2f} m {np.mean(score < 4):41.0%} "
          f"{score.mean():23.1f}")
axes[0].plot([], [], ".", color=TRUTH, label="where the robot can really be"); axes[0].plot([], [], color=EST, lw=2, label="EKF 2-sigma ellipse")
axes[0].plot([], [], "x", color=PALETTE[7], mew=2.5, label="true mean"); axes[0].legend(loc="upper left", fontsize=8)
plt.tight_layout(); plt.show()
"""))

CELLS.append(md(r"""
**What to notice**

* With a heading known to 0.1 rad, the cloud of possible positions is a short arc that the ellipse covers well.
* With a large heading uncertainty the true cloud is a **banana**: a robot that is unsure of its heading ends
  up somewhere on an arc of radius 3 m. The EKF's ellipse is a straight sliver, tangent to the banana at its
  middle. It claims the robot is 3 m ahead give or take a decimetre along $x$, when in truth the robot
  may be far behind that line; the printed NEES shows by how much the claim is off.
* The mean is wrong too. The EKF puts it at the tip of the arc, $f(\mu)$; the true mean (the cross) lies behind
  it, inside the curve. For a non-linear $f$, the mean of the outputs is not the output of the mean.

This is the EKF's characteristic failure. It linearises at its own estimate, has no term for the error that
this introduces, and so its $P$ can be too small with nothing inside the filter to notice. A filter that is too
sure of itself gives new measurements too little weight (a small $P$ means a small gain), and can drift away
from the truth while reporting that all is well. The EKF works in practice because measurements usually arrive
often enough to keep the uncertainty small and the tangent good. The first run above is that regime.
"""))

CELLS += quiz_cells("11.3",
    "An EKF tracking a drone is started with a poor initial guess, and its Jacobians are, as always, evaluated at "
    "its current estimate. During the first seconds, what is true of its covariance P?",
    ["P tends to be too small, as it leaves out the error made by linearising at a point far from the truth",
     "P is exact, because the covariance recursion uses only the model and never the measurements themselves",
     "P is too large, because Jacobians taken at a wrong point always overestimate how fast errors can grow",
     "P is unaffected, because a poor initial mean changes the innovations but not any matrix in the filter"], "A",
    "The EKF's P is the covariance of a *linearised* system, with the tangent taken at the estimate. When the "
    "estimate is far from the truth the tangent is a poor model there, and nothing in P accounts for that, so "
    "the filter tends to claim less uncertainty than it has: it is overconfident. The statement about the "
    "recursion using only the model is true of the *linear* Kalman filter (11.2), where A and H are the same "
    "everywhere; in the EKF, G and H depend on the estimate, so a poor mean does change the matrices. And "
    "there is no rule that wrong Jacobians err on the safe side; the banana above is the usual case, and there "
    "the ellipse is far too thin.", shuffle=2)

CELLS.append(md(r"""
### The seam in the angle

One line of `ekf_update` deserves its own experiment: `y[1] = wrap_angle(y[1])`. The innovation of a bearing is
a difference of two angles, and 11.4 showed that two nearly equal directions can be stored as numbers almost
$2\pi$ apart. Put a landmark straight behind the robot and let the filter's heading be slightly off, so that
the measured and the predicted bearing fall on opposite sides of the seam.
"""))

CELLS.append(code(r"""
landmark = np.array([-5.0, 0.0])                             # straight behind a robot at the origin that faces +x
x_true, mu = np.array([0.0, 0.0, 0.1]), np.array([0.0, 0.0, -0.1])        # the truth, and a belief 0.2 rad off in heading
P = np.diag([1e-6, 1e-6, MEAS_NOISE[1] ** 2])                # position known; heading as uncertain as one bearing reading
z, z_predicted = range_bearing(x_true, landmark), range_bearing(mu, landmark)
print(f"measured bearing {z[1]:+.3f} rad, predicted bearing {z_predicted[1]:+.3f} rad")
print(f"plain difference {z[1] - z_predicted[1]:+.3f} rad;  wrapped {wrap_angle(z[1] - z_predicted[1]):+.3f} rad")

mu_good, _ = ekf_update(mu, P, z, landmark, R_SENSOR)

H = range_bearing_jacobian(mu, landmark)                     # the same update with the wrap left out
K = P @ H.T @ np.linalg.inv(H @ P @ H.T + R_SENSOR)
mu_naive = mu + K @ (z - z_predicted)
print(f"\ntrue heading {x_true[2]:+.2f} rad | before the update {mu[2]:+.2f} | after, with the wrap {round(float(mu_good[2]), 2) + 0.0:+.2f} | after, without it {mu_naive[2]:+.2f}")
print(f"heading gain: {-K[2, 1]:.2f}")
"""))

CELLS.append(md(r"""
**What to notice.** The two bearings point in almost the same direction and differ, as numbers, by nearly
$2\pi$. The belief and the sensor are equally sure here, so the gain on the heading is one half. Wrapped, the
innovation is the small angle it should be, and the update moves the heading half-way to the truth. Unwrapped,
the filter takes the same half of a six-radian surprise, and its heading estimate ends up pointing backwards,
about as wrong as a heading can be. A filter that runs well for an hour and then jumps when a landmark passes
behind the robot has this bug. The rule: **never subtract two angles without wrapping the result**, and never
average them as plain numbers either.
"""))

CELLS += quiz_cells("11.4",
    "A filter keeps two equally likely hypotheses for a robot's heading: +3.10 rad and -3.10 rad (angles in "
    "[-pi, pi), counter-clockwise from the x axis). Which single heading best summarises them?",
    ["3.14 rad: facing along -x",
     "0 rad: facing along +x",
     "1.57 rad: facing along +y",
     "There is none: they are opposite"], "A",
    "Both hypotheses point almost exactly backwards, along -x: +3.10 is just short of pi counter-clockwise and "
    "-3.10 is just short of pi clockwise, only 0.08 rad apart. Their mean direction is pi (equivalently -pi). "
    "Averaging the numbers gives 0, which is the one direction neither hypothesis is anywhere near. The fix "
    "is to average directions and not numbers: average the unit vectors (cos, sin) and take atan2 of the "
    "result, which is what pf_estimate in the next section does. Opposite headings would be 0 and pi.")

# ------------------------------------------------------------------------------------------------------ 11.6
CELLS.append(md(r"""
## 11.6 When one Gaussian is not enough: the particle filter

A Gaussian has one peak. The corridor belief of 11.1 had four after its first reading, and the banana of 11.5
was not an ellipse. When the belief can take shapes like those, go back to the brute-force idea used to draw
the banana and make it the filter: represent the belief by a **cloud of samples**. Each sample, or
**particle**, is one complete guess of the pose. Where the particles are dense, the belief is high.

The two steps of the Bayes filter become:

* **Predict**: move *every* particle with the motion model, each with its own random draw of the motion noise.
  No Jacobian: the non-linear model is simply run, once per particle. The cloud shifts and spreads.
* **Update**: give each particle a **weight** proportional to how well it explains the measurement,
  $w_i \propto w_i \cdot p(z \mid \text{particle}_i)$. Particles in the wrong place get weights near zero.
* **Resample**: after a few updates, most of the weight sits on a few particles and the rest are dead weight.
  Draw a new set of $N$ particles from the old one, each chosen with probability equal to its weight, and reset
  the weights to $1/N$. Likely particles are copied several times, unlikely ones vanish. It is survival of the
  fittest, and the next predict spreads the copies apart again.
  The package does the drawing by **systematic resampling**: it lays $N$ evenly spaced pointers, all shifted by
  one random offset, along the cumulative weights, and copies the particle each pointer lands on, which takes
  $O(N)$ time. A particle of weight $w$ then gets $\lfloor N w \rfloor$ or $\lceil N w \rceil$ copies, so the
  number of copies varies less than with $N$ independent draws.

When to resample is judged by the **effective sample size** $1 / \sum_i w_i^2$: it equals $N$ when all weights
are equal and 1 when a single particle holds all the weight. A common rule, used below, resamples when it drops
under $N/2$.
"""))

CELLS.append(src("estimation", "pf_predict", "pf_weights", "systematic_resample", "effective_sample_size", "pf_estimate"))

CELLS.append(md(r"""
**Global localisation.** The robot is switched on somewhere in the room with no idea where: the belief is
uniform over position and heading, a shape a Gaussian can only caricature. Same robot, same 3 m sensor.

Two practical details in the code below. The filter is given *twice* the true noise levels, for the motion
and for the sensor. A few thousand particles are a sparse sample of a three-dimensional space, and a
likelihood as sharp as the real sensor would give every particle but one a weight of zero; a blunter one lets
near misses survive long enough to be refined. And `pf_weights` reports when *no* particle explains a
measurement, in which case it leaves the weights alone.
"""))

CELLS.append(code(r"""
PF_MOTION_NOISE, PF_R = 2 * MOTION_NOISE, np.diag((2 * MEAS_NOISE) ** 2)

def uniform_particles(n, rng):
    '''n poses spread evenly over the room and over all headings.'''
    return np.column_stack([rng.uniform(0, 10, n), rng.uniform(0, 10, n), rng.uniform(-np.pi, np.pi, n)])

def run_pf(X, Z, n=2000, seed=0, inject=0.0, keep=0):
    '''Particle filter along one run, from a uniform belief. Returns the estimates (STEPS, 3), the spread of the
    cloud (weighted rms distance from its mean), the number of distinct particles left by each resampling, and
    the particle sets of the first `keep` steps (for drawing).'''
    rng = np.random.default_rng(seed)
    particles, weights = uniform_particles(n, rng), np.full(n, 1 / n)
    estimates, spread, distinct, clouds = [], [], [], []
    for k in range(STEPS):
        particles = pf_predict(particles, U[k], DT, PF_MOTION_NOISE, rng)                # predict
        for index, z in Z[k]:
            weights, _ = pf_weights(particles, weights, z, LANDMARKS[index], PF_R)       # update
        estimate = pf_estimate(particles, weights)                                       # read off the answer
        estimates.append(estimate)
        spread.append(np.sqrt(weights @ np.sum((particles[:, :2] - estimate[:2]) ** 2, axis=1)))
        if effective_sample_size(weights) < n / 2:                                      # resample
            particles, weights = systematic_resample(particles, weights, rng), np.full(n, 1 / n)
            distinct.append(len(np.unique(particles, axis=0)))
            if inject > 0:                                   # used later: replace a few particles by fresh random ones
                fresh = rng.choice(n, int(inject * n), replace=False)
                particles[fresh] = uniform_particles(len(fresh), rng)
        if k < keep:
            clouds.append(particles.copy())
    return np.array(estimates), np.array(spread), distinct, clouds

pf_estimates, pf_spread, pf_distinct, clouds = run_pf(X_true, Z, keep=70)
pf_error = np.linalg.norm(pf_estimates[:, :2] - X_true[1:, :2], axis=1)
first_seen = int(np.argmax(n_seen > 0))
print(f"first landmark in view at step {first_seen + 1}; two in view for the first time at step {int(np.argmax(n_seen > 1)) + 1}")
for k in [0, first_seen - 1, first_seen, first_seen + 5, 39, 69, STEPS - 1]:
    print(f"step {k + 1:3d}: landmarks in view {n_seen[k]}, cloud spread {pf_spread[k]:.2f} m, error of the mean {pf_error[k]:.2f} m")
print(f"distinct poses left by the first three resamplings, out of 2000 particles: {pf_distinct[:3]}")
"""))

CELLS.append(code(r"""
fig, ax = plt.subplots(figsize=(4.8, 4.8), dpi=100)
ax.plot(*LANDMARKS.T, "*", color=PALETTE[3], ms=12)
dots = ax.scatter(*clouds[0][:, :2].T, s=5, color=EST, alpha=0.6, lw=0)
sight, = ax.plot([], [], color=MEAS, lw=1.2)
robot, = ax.plot([], [], "o", mfc="none", color=TRUTH, ms=13, mew=1.8)       # a hollow ring, so the particles inside show
ax.set(xlim=(0, 10), ylim=(0, 10), aspect="equal", xticks=[], yticks=[])
frames = []
for k in range(0, len(clouds), scaled(1, 4)):                # every step (every fourth in fast mode)
    particles = clouds[k]
    dots.set_offsets(particles[:, :2])
    robot.set_data([X_true[k + 1, 0]], [X_true[k + 1, 1]])
    rays = [p for index, _ in Z[k] for p in (X_true[k + 1, :2], LANDMARKS[index], [np.nan, np.nan])]
    sight.set_data(*np.array(rays).T if rays else ([], []))
    ax.set_title(f"step {k + 1}: {n_seen[k]} landmark{'s' if n_seen[k] != 1 else ''} in view", fontsize=10)
    frames.append(fig_to_frame(fig))
plt.close(fig)
show_video(frames + [frames[-1]] * 15, fps=15, width=480)
"""))

CELLS.append(md(r"""
**What to notice** (green dots: particles; dark ring: the true robot; a grey line: a landmark being measured)

* While no landmark is in view, nothing happens to the weights. The cloud drives round in formation, every
  particle obeying the same commands, and stays as ignorant as it was (the printed spread does not shrink).
* Ignore the small error of the mean at step 1. The mean of a uniform cloud is the centre of the room, and
  this robot happens to start there; while the cloud stays put on average (its particles drive off in every
  direction) the robot drives away, and the error grows to the 1.4 m of step 14. The spread of 4 m is the
  honest figure.
* The first measurement empties the room. Of 2000 particles only a handful of distinct poses survive the
  first resampling (the last printed line), a few small clumps, and they are not all in one place. This loss
  of variety is **particle depletion**: resampling copies the survivors, so where there were 2000 different
  guesses there are now copies of a handful. The motion noise of the next predicts spreads the copies apart
  again (the next two counts).
* When a second landmark comes into view the clumps reduce to one, on the robot, and from then on the filter
  tracks it to within centimetres.

The clumps in the middle of the clip are the remains of something larger. One range and one bearing to a
single known landmark do not fix a pose: they are satisfied by a whole **ring** of poses around the landmark,
any position at the measured distance, each with the heading that puts the landmark at the measured bearing.
2000 particles spread over a room and all headings are too thin to trace that ring. For a single update, five
hundred times as many can be afforded:
"""))

CELLS.append(code(r"""
rng = np.random.default_rng(1)
many = uniform_particles(1_000_000, rng)                     # the same uniform belief, sampled 500 times more densely
index, z = Z[first_seen][0]                                  # the first measurement of the run
weights, _ = pf_weights(many, np.full(len(many), 1 / len(many)), z, LANDMARKS[index], PF_R)
ring = rng.permutation(systematic_resample(many, weights, rng))[:3000]       # 3000 draws from the updated belief
few = clouds[first_seen]                                     # what the 2000-particle filter kept at that step

fig, ax = plt.subplots(figsize=(5.4, 5.4))
ax.plot(*LANDMARKS.T, "*", color=PALETTE[3], ms=13)
ax.scatter(*ring[:, :2].T, s=5, color=EST, alpha=0.4, lw=0)
ax.quiver(ring[:40, 0], ring[:40, 1], np.cos(ring[:40, 2]), np.sin(ring[:40, 2]), color=EST, scale=22, width=0.005)
ax.add_patch(plt.Circle(LANDMARKS[index], z[0], fill=False, color=INK, ls=":", lw=2.2, zorder=6))       # the measured range
ax.plot(*few[:, :2].T, "o", mfc="none", color=PALETTE[7], ms=7, label="what 2000 particles kept")
ax.plot(*X_true[first_seen + 1, :2], "o", mfc="none", color=TRUTH, ms=13, mew=1.8, label="the robot")
ax.plot([], [], color=EST, marker=r"$\rightarrow$", ls="", ms=10, label="the belief after one measurement (arrows: headings)")
ax.set(xlim=(0, 10), ylim=(0, 10), aspect="equal")
finish(ax, "One landmark seen once: a ring of poses", "x (m)", "y (m)", legend=False)
ax.legend(loc="lower left", fontsize=9)
plt.show()
print(f"measured: landmark {index} at range {z[0]:.2f} m, bearing {np.rad2deg(z[1]):+.0f}°")
print(f"effective sample size after this one update: {effective_sample_size(weights):.0f} of {len(many)} particles")
print(f"distinct poses the 2000-particle filter kept: {len(np.unique(few, axis=0))}")
"""))

CELLS.append(md(r"""
**What to notice**

* The green dots lie on the dotted circle around the landmark, at the measured range (the part of the circle
  outside the room is cut off, because the prior was the room). Each position on it comes with its own heading:
  every arrow has the landmark at the same bearing, almost straight ahead. The belief is a thin curve in the
  three-dimensional space of poses. No ellipse describes it.
* The red circles are all that the 2000-particle filter kept of that curve (the printed count). The robot
  happened to be near one of them, and the filter recovered. With fewer particles, or less luck, no survivor
  is near the truth, and the filter converges, tightly and wrongly, on the best of the survivors.
* Look at the effective sample size. Of a million particles, about two thousand are doing the work after one sharp
  measurement. That is the price of particles: enough of them have to land, by chance, where the next
  measurement will say the robot is, and the room they have to cover grows with every dimension of the state.

Now the comparison that keeps this honest. Start the EKF of 11.5 on the same run with a deliberately bad guess,
in a corner and facing the wrong way, and a covariance large enough to admit it.
"""))

CELLS.append(code(r"""
wrong_guess, wide = np.array([2.0, 8.0, 2.5]), np.diag([9.0, 9.0, np.pi**2])
ekf_means, ekf_covs = run_ekf(X_true, Z, mu0=wrong_guess, P0=wide)
ekf_scores = nees_along(ekf_means, ekf_covs, X_true)
ekf_error = np.linalg.norm(ekf_means[:, :2] - X_true[1:, :2], axis=1)

fig, ax = plt.subplots(figsize=(8, 3.4))
ax.semilogy(step_times, pf_error, color=EST, label="particle filter, from a uniform belief")
ax.semilogy(step_times, ekf_error, color=PALETTE[0], label="EKF, from a wrong guess with a wide covariance")
finish(ax, "Global localisation: position error", "time (s)", "m")
plt.show()
print(f"position error after 44 s:  particle filter {pf_error[-1]:.2f} m,  EKF {ekf_error[-1]:.2f} m")
print(f"EKF's NEES, averaged over the first 5 s: {ekf_scores[:50].mean():.0f};  over the last 20 s: {ekf_scores[-200:].mean():.1f}  (honest: 3)")
print(f"EKF's NEES while no landmark is in view (steps 1 to {first_seen}): {ekf_scores[:first_seen].min():.0f} to "
      f"{ekf_scores[:first_seen].max():.0f}")
print(f"EKF's NEES just after the first update (step {first_seen + 1}): {ekf_scores[first_seen]:.0f}, "
      f"with the position still {ekf_error[first_seen]:.1f} m off")
"""))

CELLS.append(md(r"""
**What to notice.** The EKF finds the robot as well. That is worth knowing, because the particle filter is
often introduced as the only way to localise from scratch. In this room it is not: the landmarks here
*identify themselves* (each measurement comes with the index of its landmark), and one range and bearing to a
known point pins most of the pose down. Even a crude Gaussian is dragged to the right place. (The particle
filter's curve starts low only because the mean of its uniform cloud is the room's centre, where this robot
starts; see the notes on the clip above.)

What the EKF does not give during those first seconds is an honest account of itself. A NEES of 166 means
errors about $\sqrt{166/3} \approx 7$ times the size its covariance claims. It is not dishonest from the
start: while it can only predict, its wide covariance covers its wrong guess and the NEES stays between 3 and 7
(third line). At the first update the NEES jumps to several hundred while the position is still about 2 m off
(last line):
the filter has become sure of a wrong answer, which is the error of linearising at a wrong estimate (quiz
11.3). It takes many more updates to become honest again (2.5 over the last 20 s).

The particle filter earns its cost when the belief takes a shape that matters and that no Gaussian has. The
ring drawn with a million particles above is one. The standard one is two or more rival hypotheses: when
landmarks look alike (the four doors of 11.1), a measurement could have come from any of them, each choice
implies a different pose, and a Gaussian has to bet on one. A cloud can keep them all until later measurements decide. And particles need no
Jacobians: any model that can be simulated and any measurement that can be scored will do.
"""))

CELLS.append(md(r"""
### The kidnapped robot, and what resampling loses

Resampling has a price. It makes copies of the particles that exist; it never creates a particle anywhere
new. Once the cloud has collapsed, the filter has no particle anywhere else in the room. The standard test of
that weakness is the **kidnapped robot**: half-way through the run, pick the robot up and put it down somewhere
else without telling it. (Here: at the mirror-image pose, with the landmarks identified again.)

The usual remedy costs one line: at every resampling, replace a small fraction of the particles by fresh
random poses. They are almost always wrong and die at the next resampling, unless the robot is not where the
cloud thinks it is.
"""))

CELLS.append(code(r"""
KIDNAP = 150                                                 # the step at which the robot is moved
rng = np.random.default_rng(5)
X_before = drive(X0, U[:KIDNAP], DT, MOTION_NOISE, rng)
moved = np.array([10 - X_before[-1, 0], 10 - X_before[-1, 1], wrap_angle(X_before[-1, 2] + np.pi)])
X_kid = np.vstack([X_before, drive(moved, U[KIDNAP:], DT, MOTION_NOISE, rng)[1:]])
Z_kid = [observe(X_kid[k + 1], LANDMARKS, MEAS_NOISE, rng, max_range=SENSOR_RANGE) for k in range(STEPS)]

fig, ax = plt.subplots(figsize=(8, 3.6))
print(f"{'':42s}error, 5 s to 15 s   {'after the kidnap':29s}{'error at the end':>16s}")
for inject, color, name in [(0.0, PALETTE[7], "plain resampling"), (0.05, EST, "5% random particles at each resampling")]:
    estimates, _, _, _ = run_pf(X_kid, Z_kid, inject=inject)
    error = np.linalg.norm(estimates[:, :2] - X_kid[1:, :2], axis=1)
    ax.semilogy(step_times, error, color=color, label=name)
    recovered = np.flatnonzero(error[KIDNAP:] < 0.3)
    after = f"back within 0.3 m after {DT * recovered[0]:.1f} s" if len(recovered) else "never back within 0.3 m"
    print(f"{name:38s} {error[50:KIDNAP].mean():19.2f} m   {after:29s} {error[-1]:13.2f} m")
ax.axvline(DT * KIDNAP, color=MUTED, ls=":"); ax.text(DT * KIDNAP - 0.4, 4.0, "kidnapped", color=MUTED, ha="right")
finish(ax, "The kidnapped robot: position error", "time (s)", "m", legend=False)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2)
plt.show()
"""))

CELLS.append(md(r"""
**What to notice**

* Before the kidnap the two filters are equally accurate (the first column of numbers).
* With plain resampling the filter never finds the robot again: the error stays at metres to the end of the
  run. All its particles are near the old pose. The measurements now contradict every one of them, and
  resampling can only choose the least bad of what it has. Worse, the cloud stays tight: the filter is wrong
  and reports that it is sure.
* With 5% of the particles replaced by random ones at each resampling, the filter is back on the robot within
  a few seconds (the printed time). Sooner or later a random particle lands close enough to the truth to
  outweigh the whole stale cloud, is copied, and the copies are refined by the measurements that follow.
* This is the particle filter's version of the EKF's overconfidence, and the cure has the same flavour as
  inflating $Q$: deliberately keep some doubt alive, because the filter's own account of its uncertainty
  cannot be fully trusted.
"""))

CELLS += quiz_cells("11.5",
    "A particle filter with 500 particles tracks a robot well. To \"make the estimate less noisy\", someone sets "
    "the motion noise in the predict step to zero, so that all particles move exactly as commanded. The real "
    "wheels still slip. What happens over the next few hundred steps?",
    ["The cloud shrinks to a few identical poses, and the robot, still slipping, drives away from them",
     "The estimate improves: the particles stop scattering, and the measurements alone keep them on the robot",
     "Nothing changes, because resampling already redistributes the particles by the measurements",
     "The cloud spreads over the room, because without noise the particles' weights can no longer differ"], "A",
    "Resampling only copies particles, and with zero motion noise the copies stay identical for ever. Each "
    "resampling keeps fewer distinct poses, until the cloud is a handful of points that all move rigidly as "
    "commanded while the real robot slips away from them: particle depletion. The motion noise in predict is "
    "what puts diversity back, so it must be at least as large as the real disturbance. Measurements cannot "
    "move a particle; they only re-weight the ones that exist. And the weights would still differ (the "
    "particles are in different places at first); it is the positions that stop being refreshed.")

# ------------------------------------------------------------------------------------------------------ 11.7
CELLS.append(md(r"""
## 11.7 Choosing a filter

All four filters are the same two steps. They differ in how the belief is stored, and that decides what they
can represent and what they cost.

| | Histogram filter | Kalman filter | Extended Kalman filter | Particle filter |
|---|---|---|---|---|
| Belief stored as | a probability per cell | mean and covariance | mean and covariance | $N$ weighted samples |
| Models it accepts | any | linear, Gaussian noise | smooth non-linear, Gaussian noise | any you can simulate and score |
| Several peaks at once | yes | no | no | yes |
| Cost per step, state dimension $n$ | number of cells, exponential in $n$ | $n^3$ | $n^3$, plus Jacobians | $N$ model runs; the $N$ needed grows quickly with $n$ |
| Exact? | up to the grid | yes: optimal for its model | no: a tangent approximation | in the limit of many particles |
| Typical failure | too coarse or too slow | the model is wrong | overconfident after a bad linearisation | depletion: no particle near the truth |
| Reach for it when | 1-D or 2-D, discrete | linear systems; inside other filters | tracking with a decent initial guess: most robots | global localisation with ambiguous or unidentified features, in few dimensions |

Two rules of thumb. **Use the cheapest belief that can hold the shapes your problem produces**: a Gaussian
when you start with a rough idea of the pose and measure often, particles when the belief can take a shape no
Gaussian has, such as a ring or several peaks. And **check the filter's honesty**, with NEES in simulation or
with the size of the innovations (NIS) on a robot, before anything downstream relies on its covariance.
"""))

# ------------------------------------------------------------------------------------------------------ real robot
CELLS.append(md(r"""
## On a real robot

> **Sensor fusion.** The predict step usually runs on fast, drifting sensors (wheel encoders, and an IMU, the
> unit of gyroscopes and accelerometers that measures turn rates and accelerations, at hundreds of readings per
> second), and the update on slow, absolute ones (GPS, a camera, a laser scan matched to a map). That is the
> pattern of this Part exactly: dead reckoning between fixes. The EKF is the default tool; ROS's
> `robot_localization` package is one, and nearly every drone autopilot runs one.
>
> **$Q$ and $R$ are tuned, not known.** Sensor data sheets give a start for $R$. $Q$ stands for everything
> the model leaves out (slip, bumps, delays), and is set by trial. The check is the one from 11.5: innovations
> that are consistently larger than $S$ predicts mean the filter is overconfident. Telling a filter that its
> model is better than it is makes it ignore its sensors.
>
> **Outliers.** Real sensors sometimes return nonsense: a reflection, a wrong marker. A single such reading,
> believed, can wreck a Gaussian belief. Filters therefore **gate**, as in 11.5: they compute the squared
> Mahalanobis distance of the innovation (the NIS), $y^\top S^{-1} y$, and discard a measurement when it is
> above a chi-squared threshold, about 9.2 for a two-component reading.
>
> **Time.** Measurements arrive late and at different rates. Real filters time-stamp everything, predict up to
> each measurement's time stamp, and may have to rewind when a slow sensor's reading turns up after faster ones.
>
> **Rotations in 3-D.** A heading wraps; a 3-D orientation is worse (Part 2). A filter cannot add a correction
> to a quaternion or average two rotation matrices. The standard answer is the *error-state* EKF: keep the
> orientation as a quaternion, estimate a small rotation-vector error around it, and apply the correction
> through the exponential map of Part 2.
>
> **Other filters you will meet.** The unscented Kalman filter replaces the Jacobians by a handful of
> carefully chosen sample points pushed through the true model, a half-way house between the EKF and
> particles. Particle-filter localisation against a laser-scan map is called Monte Carlo localisation (`amcl`
> in ROS) and has been the standard for indoor wheeled robots for two decades. For legged robots and arms the
> state includes joint positions, which encoders measure well; the hard part there is the floating base and
> the contacts.
"""))

# ------------------------------------------------------------------------------------------------------ takeaways
CELLS.append(md(r"""
## Takeaways

* A robot has no access to its state, only to a **belief** about it, and every filter maintains that belief
  with the same two steps: **predict** (move: the belief shifts and widens) and **update** (measure: multiply
  by the likelihood, and the belief narrows).
* For Gaussians, predict **adds variances** and update **adds precisions**. The **Kalman gain** is the ratio
  "my uncertainty over mine plus the sensor's": the fraction of each surprise the estimate adopts. It depends
  only on the ratio of $Q$ to $R$, and it lets a measurement correct states that are never measured.
* The **EKF** runs the same equations on a tangent to a non-linear model. It is cheap and usually good, and it
  is **overconfident** when its uncertainty is large compared with the curvature of the model. Check with NEES,
  or without the truth with the squared Mahalanobis distance of the innovation (NIS), which also gates outliers.
* **Angles have a seam.** Wrap every difference of angles, and average directions, not numbers.
* A **particle filter** stores the belief as samples, so it can hold a ring, a banana or two rival hypotheses.
  It pays in computation, and resampling can leave it with no particle near the truth.
* Dead reckoning is predict without update: its uncertainty only grows.

**Next: Part 12, SLAM.** Every filter in this Part was given a map: the door positions in the corridor, the
six landmarks in the room. Take the map away. A robot in a new building has to work out where the landmarks
are from measurements taken at poses it does not know, and work out its poses from landmarks it has not mapped:
each estimate needs the other. Solving both at once is simultaneous localisation and mapping.
"""))
