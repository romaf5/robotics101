"""Part 8 · Optimal control: LQR and iLQR.  From a cost to a controller: the Riccati recursion, LQR balancing the
cart-pole and where it stops working, and iLQR planning the swing-up."""
from common import md, code, src, video, quiz_cells, exercise_cells

PART = 8
CELLS = []

# ------------------------------------------------------------------------------------------------------ header
CELLS.append(md(r"""
---
# Part 8 · Optimal control: LQR and iLQR

In Part 6 you chose two gains for one joint, and each had a meaning: a spring and a damper. Now look at the
cart-pole from Part 5. It has **four** state variables (where the cart is, how far the pole leans, and how fast
each is changing) and **one** motor. A linear feedback law for it needs four gains,

$$u = -\big(k_1\,p + k_2\,\theta + k_3\,\dot p + k_4\,\dot\theta\big),$$

and they fight each other: the only way to stop the pole from falling is to drive the cart under it, which
moves the cart away from where you wanted it. Tuning these four numbers by hand is miserable. For a humanoid
with dozens of state variables it is hopeless.

Optimal control turns the question round. You do not choose gains. **You write down what you want as a cost,
and an algorithm returns the controller.** That is the deal you already know from reinforcement learning, with
the reward written as a cost. What is new here is how far a *model* takes you: when the dynamics are linear and
the cost is quadratic, the optimal value function and the optimal policy can be computed exactly, in
milliseconds, with no sampling and no training. In the loop of Part 1 optimal control fills two boxes at once,
*plan* and *control*: LQR's gain matrix is a controller, and iLQR returns a plan together with the controller
that follows it.

**What you build**

* The cost-to-go and Bellman's equation for a control problem, and the dictionary between this Part and RL.
* **LQR**: for linear dynamics and a quadratic cost, the value function is exactly a quadratic bowl and the
  optimal policy is exactly a gain matrix. You derive both in one dimension and then for matrices (the Riccati
  recursion).
* The cart-pole, linearised about upright and balanced by LQR, and a map of the starting states from which that
  works.
* **iLQR**: the same machinery applied again and again along a trajectory, which plans the swing-up from
  hanging down, a motion no single linear model can describe.

**Notation.** The state is $x \in \mathbb R^n$ and the control is $u \in \mathbb R^m$. Time is discrete: one step
of the system is $x_{t+1} = F(x_t, u_t)$. For the cart-pole, $x = [p,\ \theta,\ \dot p,\ \dot\theta]$ with
$\theta = 0$ upright and positive counter-clockwise (so a positive $\theta$ leans the pole to the *left*), and
$u$ is the horizontal force on the cart in newtons, positive to the right. In code a control always has shape
`(m,)`, even when `m = 1`. A warning about letters: control theory writes $Q$ and $R$ for the two weight
matrices of the cost. $Q$ is **not** a Q-function and $R$ is **not** a reward.
"""))

CELLS.append(video(8))

# ------------------------------------------------------------------------------------------------------ 8.1
CELLS.append(md(r"""
## 8.1 From "choose gains" to "choose a cost"

Start with the smallest unstable system there is, one number $x$ that grows when left alone:

$$x_{t+1} = a\,x_t + b\,u_t, \qquad a = 1.05,\quad b = 0.1 .$$

Think of $x$ as how far a balanced stick leans: every step the lean grows by 5 %, and a push $u$ changes it by
$b\,u$. A feedback law $u = -k\,x$ turns the system into $x_{t+1} = (a - b\,k)\,x_t$, which shrinks to zero
whenever $|a - b\,k| < 1$, that is for any gain between 0.5 and 20.5. So which gain? Stability alone does not
say. To choose, you have to say what you care about, and the standard way to say it is a **cost** added up
along the trajectory:

$$J = \sum_{t} \tfrac12\big(q\,x_t^2 + r\,u_t^2\big).$$

The first term charges for being away from zero, the second for pushing hard, and the ratio $q / r$ says how
much effort an error is worth. The squares make large errors and large pushes disproportionately expensive
(and, as you will see, make the mathematics close). Now every gain has a price, and you can look for the cheapest.
"""))

CELLS.append(code(r"""
a, b = 1.05, 0.1                  # x_next = a x + b u: left alone, x grows by 5 % per step
q, r = 1.0, 0.1                   # cost per step: ½ (q x² + r u²)

def total_cost(k, x0, steps=400):
    '''Cost of running the feedback law u = -k x from x0 (k may be an array of gains, tried side by side).'''
    x, J = x0 * np.ones_like(k), np.zeros_like(k)
    for _ in range(steps):
        u = -k * x
        J += 0.5 * (q * x**2 + r * u**2)
        x = a * x + b * u
    return J

gains = np.linspace(0.6, 20.4, 991)                    # inside the stable range 0.5 < k < 20.5
fig, ax = plt.subplots(figsize=(8, 3.6))
for x_start in [1.0, 3.0]:
    J_k = total_cost(gains, x_start)
    ax.plot(gains, J_k, label=f"start at x = {x_start:.0f}")
    ax.plot(gains[J_k.argmin()], J_k.min(), "o", color=INK2)
    print(f"start at x = {x_start:.0f}:  cheapest gain k = {gains[J_k.argmin()]:.2f},  its cost J = {J_k.min():.3f}")
ax.set_yscale("log")
finish(ax, "Every gain has a price", "gain k", "total cost J")
plt.show()
"""))

CELLS.append(md(r"""
**What to notice**

* The curve is a valley. A small gain lets the error linger (you pay through $q$); a large gain pushes hard
  (you pay through $r$); at both ends of the stable range the cost shoots up.
* **The cheapest gain is the same for both starting points**, and the cost from $x = 3$ is nine times the cost
  from $x = 1$. The best action is proportional to $x$, and the best achievable cost is proportional to
  $x^2$. Hold on to both facts: they are the whole of LQR.

A sweep found the gain here because there was one gain. The cart-pole has four, and a sweep over four numbers at
this resolution would need about $10^{12}$ simulations. The way out is the one you know from RL.

### The cost-to-go and Bellman's equation

Define the **cost-to-go** $V_t(x)$: the smallest total cost you can still collect if you are in state $x$ at
time $t$ and act optimally until the end at $t = N$. At the end only a final cost is left,
$V_N(x) = \ell_f(x)$. One step earlier, whatever you do now, you will act optimally afterwards, so

$$V_t(x) = \min_u \Big[\ \underbrace{\ell(x, u)}_{\text{cost of this step}} + \underbrace{V_{t+1}\big(F(x, u)\big)}_{\text{best cost from where you land}}\ \Big].$$

This is Bellman's equation, and $V$ is a value function. The dictionary to what you know:

| Reinforcement learning | This Part |
|---|---|
| reward $r(s, a)$, maximised | cost $\ell(x, u)$, minimised (cost = −reward) |
| value $V(s)$: return still to come | cost-to-go $V_t(x)$: cost still to come (= −value) |
| $Q(s, a) = r + \gamma V(s')$ | $\ell(x, u) + V_{t+1}(F(x, u))$, the bracket above |
| transition known only through samples, usually random | $F$ **known** and deterministic |
| discount $\gamma < 1$ keeps the sum finite | no discount; the sum is finite because the horizon is, or because the state is driven to the goal |
| policy $\pi(a \mid s)$ fitted to data | policy = the $u$ that attains the min, computed |

The fourth row is the difference that matters. In RL the expectation over next states has to be estimated from
experience, and $V$ has to be fitted by a network because it could have any shape. Here $F$ is a formula. If
$V_{t+1}$ can be written down exactly, the min can be worked out exactly, and that gives $V_t$ exactly. The
next section does this for the one family of problems where it works all the way.
"""))

# ------------------------------------------------------------------------------------------------------ 8.2
CELLS.append(md(r"""
## 8.2 The linear-quadratic case, solved by hand

Take the scalar system of 8.1 with a horizon of $N$ steps and the final cost $V_N(x) = \tfrac12 q\,x^2$.
Suppose the cost-to-go one step later is a parabola, $V_{t+1}(x) = \tfrac12\,p\,x^2$ for some number $p$ (true
at the end, with $p = q$). Bellman's equation becomes

$$V_t(x) = \min_u \Big[\tfrac12 q\,x^2 + \tfrac12 r\,u^2 + \tfrac12\,p\,(a\,x + b\,u)^2\Big].$$

The bracket is a parabola in $u$ that opens upwards, so its minimum is where the derivative is zero:

$$r\,u + p\,b\,(a\,x + b\,u) = 0 \quad\Longrightarrow\quad u = -\underbrace{\frac{a\,b\,p}{r + b^2 p}}_{k}\;x .$$

**The optimal action is a gain times the state.** Put $u = -k\,x$ back into the bracket and collect the terms:

$$V_t(x) = \tfrac12\,\underbrace{\big[\,q + a\,p\,(a - b\,k)\,\big]}_{p_{\text{prev}}}\;x^2 .$$

**The cost-to-go at time $t$ is again a parabola**, with a new curvature. So the assumption reproduces itself:
parabola in, parabola out, all the way back from $t = N$ to $t = 0$. The value function never has to be fitted,
because one number per time step describes it completely. The cell below runs the two formulas backwards.
"""))

CELLS.append(code(r"""
a, b, q, r = 1.05, 0.1, 1.0, 0.1                       # the numbers of 8.1: change them there, change them here
N = 40
p, k = np.zeros(N + 1), np.zeros(N)
p[N] = q                                               # at the end only the final cost is left: V_N(x) = ½ q x²
for t in range(N - 1, -1, -1):                         # backwards in time
    k[t] = a * b * p[t + 1] / (r + b**2 * p[t + 1])    # the u that minimises the bracket is -k[t] x
    p[t] = q + a * p[t + 1] * (a - b * k[t])           # curvature of the cost-to-go one step earlier

xs = np.linspace(-1.5, 1.5, 101)
fig, (left, right) = plt.subplots(1, 2, figsize=(11, 3.6))
for i, t in enumerate([N, N - 1, N - 3, N - 6, 0]):
    left.plot(xs, 0.5 * p[t] * xs**2, color=PALETTE[i], label=f"t = {t}" + (" (the end)" if t == N else ""))
finish(left, "The cost-to-go, from the end backwards", "state x", "cost-to-go V_t(x)")
right.plot(np.arange(N), k, label="gain k[t]")
right.plot(np.arange(N + 1), p, label="curvature p[t]")
finish(right, "Gain and curvature at every step", "time step t", None)
plt.show()

print(f"far from the end:  k[0] = {k[0]:.4f},  p[0] = {p[0]:.4f},  so the cost from x = 1 is ½ p[0] = {0.5 * p[0]:.3f}")
print(f"last step:         k[N-1] = {k[-1]:.4f}")
"""))

CELLS.append(md(r"""
**What to notice**

* Read the right plot from right to left, the direction the recursion runs, and the bowls on the left in the
  order of the legend. At the end the bowl is the final cost. Each step back adds a step's worth of cost and
  the bowl steepens, quickly at first and then not at all: both `p` and `k` are flat over most of the horizon.
* `k[0]` and `½ p[0]` are the cheapest gain and its cost that the sweep in 8.1 found at $x = 1$ (to the
  resolution of the sweep). The recursion got there without simulating anything.
* Near the end the gain drops. With only a few steps left, an error has little time to cost anything, so
  effort is not worth spending on it. The last gain is less than a third of the steady one, but not zero,
  because the final cost still charges for $x_N$.

### From numbers to matrices

Nothing in the argument needed $x$ to be a single number. For

$$x_{t+1} = A\,x_t + B\,u_t, \qquad \ell(x, u) = \tfrac12\,x^\top Q\,x + \tfrac12\,u^\top R\,u, \qquad V_{t+1}(x) = \tfrac12\,x^\top P\,x,$$

with $Q$ and $P$ symmetric, $Q$ positive semi-definite (no state has a negative cost) and $R$ positive definite
(every push costs something), the bracket in Bellman's equation is a bowl in $u$, its minimum is at a
$u$ that is linear in $x$, and what is left is a quadratic form in $x$. This is the **linear-quadratic
regulator**, LQR. Working out the two formulas is the exercise.
"""))

CELLS += exercise_cells("8.1",
    r"""
### Exercise 8.1 · One step of the Riccati recursion

Implement `riccati_step(A, B, Q, R, P)`. It receives the dynamics `A` (n × n) and `B` (n × m), the cost
weights `Q` (n × n) and `R` (m × m), and the matrix `P` (n × n) of the cost-to-go one step *later*,
$V_{t+1}(x) = \tfrac12 x^\top P\,x$. It returns the pair `(K, P_prev)`:

* `K` (m × n), the gain of the optimal action $u = -K\,x$ at this step,
* `P_prev` (n × n), the matrix of the cost-to-go at this step, $V_t(x) = \tfrac12 x^\top P_{\text{prev}}\,x$.

Repeat the derivation of this section with matrices. Write the bracket
$\tfrac12 x^\top Q x + \tfrac12 u^\top R u + \tfrac12 (Ax + Bu)^\top P\,(Ax + Bu)$, set its gradient with respect
to $u$ to zero (the gradient of $\tfrac12 u^\top M u$ is $M u$ for a symmetric $M$), solve for $u$, and put the
answer back. In one dimension your formulas must reduce to the two lines of the cell above; with matrices the
order of the factors and the transposes matter. Use `np.linalg.solve(M, Y)` for $M^{-1} Y$.
""",
    r"""
def riccati_step(A, B, Q, R, P):
    # YOUR CODE HERE: return (K, P_prev)
    raise NotImplementedError
""",
    r"""
def _tests(fn):
    def bracket(A, B, Q, R, P, x, u):          # cost of this step plus the cost-to-go from where you land
        x_next = A @ x + B @ u
        return 0.5 * x @ Q @ x + 0.5 * u @ R @ u + 0.5 * x_next @ P @ x_next

    # Case 1: one dimension, where the answer is the pair of formulas derived above.
    a, b, q, r, p = 1.05, 0.1, 1.0, 0.1, 3.0
    out = fn(np.array([[a]]), np.array([[b]]), np.array([[q]]), np.array([[r]]), np.array([[p]]))
    assert out is not None, "return the pair (K, P_prev)"
    assert isinstance(out, (tuple, list)) and len(out) == 2, "return two things: the gain K, then the matrix P_prev"
    K, P_prev = (np.asarray(o, dtype=float) for o in out)
    assert K.shape == (1, 1) and P_prev.shape == (1, 1), (
        f"for 1x1 inputs K and P_prev must be 1x1 matrices, got shapes {K.shape} and {P_prev.shape}")
    k_want = a * b * p / (r + b * b * p)
    p_want = q + a * p * (a - b * k_want)
    assert not (np.isclose(K[0, 0], p_want) and np.isclose(P_prev[0, 0], k_want)), "the order is (K, P_prev), not (P_prev, K)"
    assert not np.isclose(K[0, 0], -k_want), "the sign convention is u = -K x: K itself is positive in this case"
    assert not np.isclose(K[0, 0], a / b), (
        "R is missing from the gain. Without the cost of the push, the best u cancels a x in one step (k = a / b)")
    assert not np.isclose(K[0, 0], a * b * q / (r + b * b * q)), (
        "the gain uses Q; it should use P, the cost-to-go after the step")
    assert np.isclose(K[0, 0], k_want), f"1-D case: expected K = a b p / (r + b² p) = {k_want:.4f}, got {K[0, 0]:.4f}"
    assert not np.isclose(P_prev[0, 0], q + a * a * p), (
        "P_prev = Q + AᵀPA is the cost-to-go when u = 0. Put the optimal u = -K x back into the bracket")
    assert not np.isclose(P_prev[0, 0], p + a * q * (a - b * k_want)), (
        "Q and P are swapped in P_prev: Q is the cost of this step and stands alone, P goes between Aᵀ and (A - B K)")
    assert not np.isclose(P_prev[0, 0], q + a * a * p + r * k_want**2), (
        "P_prev = Q + AᵀPA + KᵀRK forgets that the control changes where the state lands: "
        "the middle term is (A - B K)ᵀ P (A - B K), not AᵀPA")
    assert np.isclose(P_prev[0, 0], p_want), f"1-D case: expected P_prev = q + a p (a - b k) = {p_want:.4f}, got {P_prev[0, 0]:.4f}"

    # Case 2: three states and two controls, checked against the definition and not against a formula.
    rng = np.random.default_rng(0)
    A, B = rng.normal(size=(3, 3)), rng.normal(size=(3, 2))
    Q, R, P = (M @ M.T + np.eye(len(M)) for M in (rng.normal(size=(3, 3)), rng.normal(size=(2, 2)), rng.normal(size=(3, 3))))
    K, P_prev = (np.asarray(o, dtype=float) for o in fn(A, B, Q, R, P))
    assert K.shape == (2, 3), f"with 3 states and 2 controls K must have shape (2, 3), got {K.shape}"
    assert P_prev.shape == (3, 3), f"with 3 states P_prev must have shape (3, 3), got {P_prev.shape}"
    for _ in range(5):
        x = rng.normal(size=3)
        best = bracket(A, B, Q, R, P, x, -K @ x)
        for _ in range(5):
            nudged = bracket(A, B, Q, R, P, x, -K @ x + 1e-3 * rng.normal(size=2))
            assert nudged >= best - 1e-12, (
                "matrix case: u = -K x is not the minimiser, a small change of u lowers the bracket. Check the "
                "order of the factors: the gradient with respect to u is R u + Bᵀ P (A x + B u)")
        assert np.isclose(0.5 * x @ P_prev @ x, best), (
            "matrix case: the gain is right, but ½ xᵀ P_prev x is not the value of the bracket at u = -K x")
    assert np.allclose(P_prev, P_prev.T), "P_prev must be symmetric"
""",
    r"""
def riccati_step(A, B, Q, R, P):
    # gradient of the bracket in u:  R u + Bᵀ P (A x + B u) = 0   =>   u = -(R + Bᵀ P B)⁻¹ Bᵀ P A x
    K = np.linalg.solve(R + B.T @ P @ B, B.T @ P @ A)
    # with u = -K x the state lands at (A - B K) x; collecting the terms leaves Q + Aᵀ P (A - B K)
    P_prev = Q + A.T @ P @ (A - B @ K)
    return K, P_prev
""", "riccati_step")

CELLS.append(md(r"""
The update of $P$ is called the **Riccati recursion**. The package has it in two forms. `lqr_finite` runs it
for $N$ steps from a final cost $\tfrac12 x^\top Q_f\,x$ and returns every gain and every $P$.
`lqr_infinite` keeps going until $P$ stops changing and returns that fixed point, with its one gain. In RL
terms, `lqr_infinite` is **value iteration**: it applies the Bellman backup again and again until the value
function is a fixed point of it. It is exact because the value function has a finite description, the entries
of $P$.
"""))

CELLS.append(src("optimal", "lqr_finite", "lqr_infinite"))

CELLS.append(md(r"""
Try both on a cart with no pole: a 1 kg mass on a rail, state $[p, \dot p]$, pushed by a force $u$. Over one
step of length $\Delta t$ at a constant force, $p$ advances by $\dot p\,\Delta t + \tfrac12 u\,\Delta t^2$
and $\dot p$ by $u\,\Delta t$, which is linear, so $A$ and $B$ can be written down. The cost charges for
position error and for force.
"""))

CELLS.append(code(r"""
dt = 0.02
A_cart = np.array([[1.0, dt], [0.0, 1.0]])             # [p, p_dot] after one step with no force
B_cart = np.array([[0.5 * dt**2], [dt]])               # what a force of 1 N adds
Q_cart, R_cart = np.diag([1.0, 0.0]), np.array([[0.1]])

N = 400                                                # 8 seconds
K_t, P_t = lqr_finite(A_cart, B_cart, Q_cart, R_cart, Q_cart, N)
K_inf, P_inf = lqr_infinite(A_cart, B_cart, Q_cart, R_cart)

x_start = np.array([1.0, 0.0])                         # start 1 m from the goal, at rest
x, X_cart, spent = x_start, [x_start], 0.0
for t in range(N):
    u = -K_t[t] @ x
    spent += 0.5 * x @ Q_cart @ x + 0.5 * u @ R_cart @ u
    x = A_cart @ x + B_cart @ u
    X_cart.append(x)
spent += 0.5 * x @ Q_cart @ x                          # the final cost
X_cart = np.array(X_cart)

fig, (left, right) = plt.subplots(1, 2, figsize=(11, 3.4))
times = dt * np.arange(N)
for j, name in enumerate(["gain on position", "gain on velocity"]):
    left.plot(times, K_t[:, 0, j], color=PALETTE[j], label=name)
    left.axhline(K_inf[0, j], color=PALETTE[j], ls=":", lw=1.5)
finish(left, "Finite-horizon gains (dotted: lqr_infinite)", "time (s)", "gain")
right.plot(dt * np.arange(N + 1), X_cart[:, 0], label="position p (m)")
right.plot(dt * np.arange(N + 1), X_cart[:, 1], label="velocity (m/s)")
finish(right, "The cart under these gains", "time (s)", None)
plt.show()

print("first gain of the 8 s problem:", K_t[0].round(4), "   lqr_infinite:", K_inf.round(4))
print(f"cost predicted before moving, ½ x0ᵀ P[0] x0 = {0.5 * x_start @ P_t[0] @ x_start:.6f}")
print(f"cost added up along the rollout           = {spent:.6f}")
"""))

CELLS.append(md(r"""
**What to notice**

* For most of the eight seconds the two gains do not move, and they sit on the dotted lines, the fixed point
  that `lqr_infinite` returns. Only in the last couple of seconds, when little future is left to pay for, do
  they fall away. This is why a robot that has to hold a state for ever uses one constant gain matrix.
* The gain on velocity is not zero although $Q$ puts **no** cost on velocity. Nobody asked for damping;
  it appears because arriving fast means overshooting, and overshoot costs position error later. A PD
  controller came out of a cost that only mentions position and force.
* The last two lines agree to all printed digits: $\tfrac12 x_0^\top P_0\,x_0$ is the cost of the rollout,
  known before the first step is taken. The value function is not an approximation here.
"""))

CELLS += quiz_cells("8.1",
    "You have an LQR gain K for some A, B, Q and R. You multiply BOTH Q and R by 100 and solve again. What changes?",
    ["K stays the same and P becomes 100 times larger: scaling the whole cost does not change the best plan",
     "K becomes about 100 times larger, because every error is now 100 times more expensive than before",
     "K becomes smaller, because the force is now 100 times more expensive and the controller saves effort",
     "K and P both stay the same, because only the ratio of Q to R enters the Riccati recursion"], "A",
    "Multiplying the whole cost by a constant changes how large it is, not which controller is cheapest: the same "
    "trajectory is still the best one. In the recursion, if P is scaled by 100 along with Q and R, the factor "
    "cancels in K = (R + BᵀPB)⁻¹ BᵀPA and multiplies P_prev = Q + AᵀP(A - BK). So K is unchanged and P, which "
    "is a cost, is 100 times larger. A larger K is what you get from multiplying Q alone, a smaller K from "
    "multiplying R alone (8.4 does that). The ratio is indeed all that matters for K, but P is measured in units "
    "of cost and does scale. Check: lqr_infinite(A_cart, B_cart, 100 * Q_cart, 100 * R_cart).")

CELLS += quiz_cells("8.2",
    "The cost-to-go of LQR is exactly quadratic, V(x) = ½ xᵀPx. Which change to the problem would break that?",
    ["A limit on the force that the motor can produce, such as |u| ≤ 20 N",
     "Dynamics that change with time in a known way, x' = A_t x + B_t u",
     "A weight matrix Q with off-diagonal entries, coupling two state variables",
     "A final cost Qf that is a thousand times larger than the running cost Q"], "A",
    "The argument was: the bracket in Bellman's equation is a quadratic bowl in u, so its unconstrained minimum is "
    "linear in x, and putting it back leaves a quadratic in x. A force limit breaks the middle step: for large x "
    "the best u sits on the limit and stops growing with x, the policy is no longer linear, and the cost-to-go "
    "grows faster than a parabola out there. The other three keep everything quadratic: time-varying A_t and B_t "
    "only make each backward step use different matrices (iLQR in 8.6 relies on this), a full symmetric Q is "
    "still a quadratic form, and a large Qf only changes where the recursion starts.", shuffle=5)

# ------------------------------------------------------------------------------------------------------ 8.3
CELLS.append(md(r"""
## 8.3 Linearising the cart-pole about upright

LQR needs $x_{t+1} = A\,x_t + B\,u_t$. The cart-pole's dynamics are full of sines and cosines of $\theta$, so
they are not of that form. But near one state they almost are. Pick an **equilibrium**, a state $\bar x$ and a
control $\bar u$ where the system stays put, $F(\bar x, \bar u) = \bar x$. A first-order Taylor expansion of
$F$ around it gives

$$F(\bar x + \delta x,\ \bar u + \delta u) \;\approx\; \bar x + \underbrace{\frac{\partial F}{\partial x}}_{A}\,\delta x + \underbrace{\frac{\partial F}{\partial u}}_{B}\,\delta u ,$$

so the *deviation* from the equilibrium obeys $\delta x_{t+1} \approx A\,\delta x_t + B\,\delta u_t$: a linear
system. The pole standing upright with the cart at rest and no force is an equilibrium, and it sits at
$\bar x = 0$, $\bar u = 0$, so there the deviation is the state itself.

Two small functions do the work. `discretize` turns the continuous dynamics $\dot x = f(x, u)$ of Part 5 into
a step function $F$, with one RK4 step during which the force is held constant (a zero-order hold, which is
what a digital controller does between two samples). `linearize` measures the two Jacobians by nudging each
input in turn.
"""))

CELLS.append(code(r"""
from r101.dynamics import CartPoleParams, cartpole_dynamics, rk4_step      # the cart-pole and the integrator of Part 5
"""))

CELLS.append(src("optimal", "discretize", "linearize"))

CELLS.append(code(r"""
TIME_STEP = 0.02                                       # 50 control steps per second
FORCE_LIMIT = 20.0                                     # the largest force the motor can produce, in newtons
cartpole_F = discretize(cartpole_dynamics, TIME_STEP)
cartpole = lambda x, u: cartpole_F(x, u[..., 0])       # controls have shape (1,); the dynamics take a scalar force

A_up, B_up = linearize(cartpole, np.zeros(4), np.zeros(1))
print("A =\n", A_up.round(3) + 0.0)
print("B =\n", B_up.round(3) + 0.0)

eigenvalues = np.linalg.eigvals(A_up)
print("\neigenvalues of A:", np.sort(eigenvalues.real).round(3))
growth = np.abs(eigenvalues).max()
print(f"largest: {growth:.3f} per step, so a small lean doubles every {TIME_STEP * np.log(2) / np.log(growth):.2f} s")
"""))

CELLS.append(md(r"""
**Reading the two matrices.** Row $i$ of $A$ says what feeds state variable $i$ after one step; the state is
$[p, \theta, \dot p, \dot\theta]$.

* The last row is the pole's angular velocity. Its second entry is positive: a lean $\theta$ makes
  $\dot\theta$ grow in the same direction. That is gravity tipping the pole further over, the instability.
* The third row is the cart's velocity. Its second entry is small and positive: a pole leaning left
  ($\theta > 0$) pushes the cart to the right.
* $B$: a push to the right speeds the cart up to the right (third entry) and turns the pole counter-clockwise,
  towards the left (fourth entry). The cart is driven out from under the pole, and the pole is left behind.

**The eigenvalues** say what the system does if left alone: a deviation along an eigenvector is multiplied by
its eigenvalue at every step. Two are exactly 1: the cart's position and velocity, which neither grow nor decay
(nothing pulls a cart on a frictionless rail back). One is below 1, a motion that dies out. One is **above 1**:
that is the fall, and the printed doubling time is how quickly a controller has to act.

How far from upright can this linear model be trusted? Let the pole fall from one degree, with no force, and
compare the real dynamics with the linear prediction.
"""))

CELLS.append(code(r"""
x_real = x_lin = np.array([0.0, np.deg2rad(1.0), 0.0, 0.0])           # leaning 1° to the left, at rest
real, lin = [x_real], [x_lin]
for _ in range(80):
    x_real = cartpole(x_real, np.zeros(1))                            # the real cart-pole
    x_lin = A_up @ x_lin                                              # the linear model
    real.append(x_real); lin.append(x_lin)
real, lin = np.rad2deg(np.array(real)[:, 1]), np.rad2deg(np.array(lin)[:, 1])

fig, ax = plt.subplots(figsize=(8, 3.4))
ax.plot(TIME_STEP * np.arange(81), real, label="cart-pole (nonlinear)")
ax.plot(TIME_STEP * np.arange(81), lin, "--", label="linear model A x")
ax.axhline(180, color=MUTED, lw=1, ls=":")
ax.text(0.02, 185, "hanging straight down", color=MUTED)
ax.set_ylim(0, 360)
finish(ax, "A free fall from 1°", "time (s)", "pole angle θ (degrees)")
plt.show()

for tolerance in [0.01, 0.10]:
    first = np.argmax(np.abs(lin - real) > tolerance * np.abs(real))
    print(f"the linear model is off by more than {tolerance:.0%} once the pole passes {real[first]:.0f}°")
"""))

CELLS.append(md(r"""
**What to notice.** For the first second the two curves are one. The printed lines put numbers on it: the
linear model stays within 1 % and within 10 % of the truth up to the two angles shown. Beyond them it keeps
accelerating without limit, while the real pole swings through the bottom (the dotted line) and slows down on
its way up the other side. A controller designed on $A$ and $B$ is designed for the left part of this plot.
"""))

# ------------------------------------------------------------------------------------------------------ 8.4
CELLS.append(md(r"""
## 8.4 LQR balances the cart-pole

Everything is in place: $A$ and $B$ from the linearisation, and a cost. Take

$$Q = \operatorname{diag}(1,\ 10,\ 0.1,\ 0.1), \qquad R = 0.1 .$$

Read it as a list of exchange rates. An angle error of 1 rad costs ten times as much as a position error of
1 m; velocities matter little; and a force of 1 N costs as much as a position error of about 0.3 m
($0.1 \cdot 1^2 = 1 \cdot 0.32^2$). `lqr_infinite` turns that into four gains.
"""))

CELLS.append(code(r"""
Q_bal, R_bal = np.diag([1.0, 10.0, 0.1, 0.1]), np.array([[0.1]])
K_lqr, P_lqr = lqr_infinite(A_up, B_up, Q_bal, R_bal)
print("K =", K_lqr.round(2), "   (u = -K x, state [p, θ, p_dot, θ_dot])")
print("eigenvalue magnitudes of the closed loop A - B K:", np.sort(np.abs(np.linalg.eigvals(A_up - B_up @ K_lqr))).round(3))

def run_lqr(K, x0, steps, u_max=FORCE_LIMIT):
    '''The nonlinear cart-pole under u = -K x, with the force clipped to ±u_max.  x0 is one state (4,) or a
    batch of states (G, 4).  Returns the states X (..., steps + 1, 4) and the forces U (..., steps, 1).'''
    X, U = [np.asarray(x0, dtype=float)], []
    for _ in range(steps):
        U.append(np.clip(-X[-1] @ K.T, -u_max, u_max))
        X.append(cartpole(X[-1], U[-1]))
    return np.stack(X, axis=-2), np.stack(U, axis=-2)

X_bal, U_bal = run_lqr(K_lqr, [0.0, 0.25, 0.0, 0.0], steps=200)          # leaning 0.25 rad (14°) to the left
print("\nstate after 4 s:", X_bal[-1].round(4) + 0.0)
print(f"first force: {U_bal[0, 0]:.1f} N,  largest |force|: {np.abs(U_bal).max():.1f} N,  "
      f"the cart went as far as p = {X_bal[np.abs(X_bal[:, 0]).argmax(), 0]:.2f} m")
"""))

CELLS.append(code(r"""
def cartpole_frames(X, U=None, title="", every=3 if not FAST else 12, view=(-1.2, 1.2), t_start=0.0, then=None):
    '''Frames of the cart-pole along the states X (T + 1, 4), one frame per `every` steps (3 steps at 17 frames
    per second is real time).  A red bar at the bottom shows the force U (T, 1), starting under the cart.
    The clock starts at t_start seconds.  then=(step, title) changes the title from that step on.'''
    l = CartPoleParams().l
    fig, ax = plt.subplots(figsize=(4.8, 3.2))
    ax.set(xlim=view, ylim=(-0.7, 0.75), aspect="equal", yticks=[], xlabel="cart position p (m)")
    ax.grid(False)
    ax.set_title(title, fontsize=10)
    ax.plot(view, [0, 0], color=MUTED, lw=1)                                           # the rail
    ax.plot([0, 0], [-0.05, 0.05], color=MUTED, lw=1)                                  # the origin p = 0
    cart, = ax.plot([], [], color=INK2, lw=9, solid_capstyle="butt")
    pole, = ax.plot([], [], color=PALETTE[0], lw=3, marker="o", markevery=[1], markersize=9)
    force, = ax.plot([], [], color=PALETTE[7], lw=4, solid_capstyle="butt")
    clock = ax.text(view[0] + 0.06, 0.62, "", color=INK2, fontsize=9)
    fig.tight_layout()
    frames = []
    for t in range(0, len(X), every):
        p_cart, theta = X[t, 0], X[t, 1]
        cart.set_data([p_cart - 0.15, p_cart + 0.15], [0, 0])
        pole.set_data([p_cart, p_cart - l * np.sin(theta)], [0, l * np.cos(theta)])    # θ > 0 leans to the left
        if U is not None:
            u = U[min(t, len(U) - 1), 0]
            force.set_data([p_cart, p_cart + u / 25], [-0.63, -0.63])                  # 25 N per metre of bar
        clock.set_text(f"t = {t_start + t * TIME_STEP:.1f} s")
        if then is not None and t >= then[0]:
            ax.set_title(then[1], fontsize=10, color=PALETTE[1])
        frames.append(fig_to_frame(fig))
    plt.close(fig)
    return frames

show_video(cartpole_frames(X_bal[:151], U_bal, "LQR catches a lean of 0.25 rad (red bar: the force)"),
           fps=17, width=480)
"""))

CELLS.append(md(r"""
**What to notice**

* The pole starts leaning left, and the first force is to the **left**, hard: the cart is driven under the
  pole. That is the gain on $\theta$ at work, the largest of the four.
* That leaves the cart well to the left of where it started (the printed $p$). To get back, the controller
  overdoes the catch a little: the pole is tipped slightly to the right, towards the origin, and the cart
  follows it home. The controller makes the pole "fall" in the direction it wants the cart to travel.
* Look at the sign of the first gain. It is negative, so with $u = -K x$ a cart that sits to the *right* of
  the origin is first pushed further to the **right**. Push it left straight away and the pole would topple
  away from the origin; the cart has to get outside the pole before it can drive home. Nobody tuning by
  hand guesses that sign. It came out of the cost.
* All four closed-loop eigenvalues have magnitude below 1: the fall of 8.3 is gone.

### What Q and R do

The cost is now the tuning knob. Make force ten times cheaper and ten times dearer and compare.
"""))

CELLS.append(code(r"""
fig, axes = plt.subplots(1, 3, figsize=(12, 3.3))
for i, r_force in enumerate([0.01, 0.1, 1.0]):
    K_r, _ = lqr_infinite(A_up, B_up, Q_bal, np.array([[r_force]]))
    X_r, U_r = run_lqr(K_r, [0.0, 0.25, 0.0, 0.0], steps=300)
    times = TIME_STEP * np.arange(301)
    axes[0].plot(times, np.rad2deg(X_r[:, 1]), color=PALETTE[i], label=f"R = {r_force}")
    axes[1].plot(times, X_r[:, 0], color=PALETTE[i])
    axes[2].plot(times[:-1], U_r[:, 0], color=PALETTE[i])
    back = TIME_STEP * (np.nonzero(np.abs(X_r[:, 0]) > 0.05)[0].max() + 1)
    print(f"R = {r_force:<5}  K = {str(K_r[0].round(1)):<28}  largest |force| = {np.abs(U_r).max():5.1f} N,  "
          f"cart back within 5 cm of the origin after {back:.1f} s")
finish(axes[0], "Pole angle (degrees)", "time (s)")
finish(axes[1], "Cart position (m)", "time (s)")
finish(axes[2], "Force (N)", "time (s)")
axes[2].set_xlim(0, 1.5)
plt.tight_layout(); plt.show()
"""))

CELLS.append(md(r"""
**What to notice.** Cheap force (small $R$) buys large gains, a hard first push and a quick return of the
cart. Expensive force gives small gains and a controller that lets the cart drift far and takes its time coming
back. Compare the first and the last row of gains: the two on the cart ($p$ and $\dot p$) shrink several
times over, the two on the pole ($\theta$ and $\dot\theta$) only by about half. However dear force is, the pole
has to be caught, and that takes a minimum of effort; bringing the cart home can wait. All three controllers
are "optimal". Which one you want is a statement about
your motor and your task, and the cost is where you make it.

### The cost-to-go as a bowl

`lqr_infinite` also returned $P$, and with it the whole value function $V(x) = \tfrac12 x^\top P\,x$: for any
state, the total cost the controller will run up from there. It lives over four dimensions; the left plot
below is the slice through $p = 0$, $\dot p = 0$. The right plot checks the claim along the rollout of the
clip: at every step, compare $V(x_t)$ with the cost that was really still to come.
"""))

CELLS.append(code(r"""
theta_axis, rate_axis = np.linspace(-0.5, 0.5, 101), np.linspace(-2.5, 2.5, 101)
TH, TH_DOT = np.meshgrid(theta_axis, rate_axis)
slice_states = np.stack([0 * TH, TH, 0 * TH, TH_DOT], axis=-1)                   # p = 0 and p_dot = 0
V_slice = 0.5 * np.einsum("...i,ij,...j->...", slice_states, P_lqr, slice_states)

def step_costs(X, U):
    '''The cost ½ xᵀQx + ½ uᵀRu of every step of a rollout.'''
    return 0.5 * np.einsum("ti,ij,tj->t", X[:-1], Q_bal, X[:-1]) + 0.5 * np.einsum("ti,ij,tj->t", U, R_bal, U)

still_to_come = step_costs(X_bal, U_bal)[::-1].cumsum()[::-1]                    # cost from step t to the end
predicted = 0.5 * np.einsum("ti,ij,tj->t", X_bal, P_lqr, X_bal)                  # V(x_t)

fig, (left, right) = plt.subplots(1, 2, figsize=(11, 3.8))
filled = left.contourf(np.rad2deg(TH), TH_DOT, V_slice, levels=12, cmap="Blues")
left.contour(np.rad2deg(TH), TH_DOT, V_slice, levels=12, colors="white", linewidths=0.6)
fig.colorbar(filled, ax=left, label="cost-to-go V")
left.grid(False)
finish(left, "The bowl V(x), sliced at p = 0, p_dot = 0", "pole angle θ (degrees)", "pole angular velocity (rad/s)")
right.plot(TIME_STEP * np.arange(200), still_to_come, label="cost really still to come")
right.plot(TIME_STEP * np.arange(201), predicted, "--", label="V(x_t) = ½ x_tᵀ P x_t")
finish(right, "Along the rollout from 0.25 rad", "time (s)", "cost")
plt.show()

for lean in [0.05, 0.25, 0.6]:
    start = np.array([0.0, lean, 0.0, 0.0])
    X_c, U_c = run_lqr(K_lqr, start, steps=600)
    paid = step_costs(X_c, U_c).sum()
    print(f"start leaning {lean:.2f} rad:  V = ½ xᵀPx = {0.5 * start @ P_lqr @ start:7.2f},   cost really paid = {paid:7.2f},"
          f"   first force asked for = {(-K_lqr @ start)[0]:6.1f} N")
"""))

CELLS.append(md(r"""
**What to notice**

* The level curves are ellipses so long and narrow that the slice looks like a valley running diagonally, and
  the diagonal has a meaning. States where $\theta$ and $\dot\theta$ have the same sign (leaning left *and*
  rotating further left) are expensive. States where they have opposite signs (leaning left but already
  swinging back) can be nearly free: along the floor of the valley the pole is rising towards upright at just
  the speed that brings it to rest there, and the controller has almost nothing to do.
* On the right, the two curves lie almost on top of each other: the value function predicts the cost of the
  real, nonlinear rollout, and it falls at every step as the cost is paid off.
* Almost, and the table shows where the gap comes from. For a small lean, prediction and payment agree to the
  printed digits. As the lean grows, the real cart-pole pays more than $P$ promised, because $P$ is exact for
  the linear model and the model is losing its grip. (From the largest lean the controller also asks for more
  than the 20 N the motor has, and the linear model knows nothing about that limit either.) The next section follows that gap until the controller fails.
"""))

# ------------------------------------------------------------------------------------------------------ 8.5
CELLS.append(md(r"""
## 8.5 Where LQR stops working

The gain $K$ is optimal for the linear model. On the real cart-pole it is a controller that happens to work
well near upright, and two things eat away at it as the pole starts further out. The model gets worse: gravity
tips the real pole with $\sin\theta$, not $\theta$, and the cart's push turns the pole with $\cos\theta$, so at
a large lean the same force has less effect than the model believes. And the motor has a limit, here
$\pm 20$ N, while $u = -K x$ asks for a force that grows without bound.

The set of starting states from which a controller brings the system back is its **region of attraction**.
Try three leans, each from rest.
"""))

CELLS.append(code(r"""
fig, (left, right) = plt.subplots(1, 2, figsize=(11, 3.4))
for i, lean_deg in enumerate([20, 45, 60]):
    X_r, U_r = run_lqr(K_lqr, [0.0, np.deg2rad(lean_deg), 0.0, 0.0], steps=150)
    left.plot(TIME_STEP * np.arange(151), np.rad2deg(X_r[:, 1]), color=PALETTE[i], label=f"start at {lean_deg}°")
    right.plot(TIME_STEP * np.arange(150), U_r[:, 0], color=PALETTE[i])
    print(f"start at {lean_deg}°:  after 3 s  θ = {np.rad2deg(X_r[-1, 1]):8.1f}°,  p = {X_r[-1, 0]:7.2f} m,  "
          f"force at its limit for {TIME_STEP * np.sum(np.abs(U_r) >= FORCE_LIMIT):.2f} s")
left.set_ylim(-100, 70)
finish(left, "Pole angle (degrees)", "time (s)")
finish(right, "Force (N), clipped to ±20", "time (s)")
plt.show()
"""))

CELLS.append(md(r"""
**What to notice.** From 20° the force never reaches its limit and the recovery looks like the clip in 8.4.
From 45° the controller asks for more than the motor has, the force sits at its limit for a moment, and the
pole is still caught. From 60° it is not. The motor pushes at its limit for more than half a second, which
brings the pole up, but late and fast: it sweeps through upright and falls over the *other* side. The force
flips to the opposite limit and stays there while the cart runs away down the rail (the printed $p$).
Somewhere between 45° and 60° there is an edge. Finding it is the exercise.
"""))

CELLS += exercise_cells("8.2",
    r"""
### Exercise 8.2 · The edge of the region of attraction

Implement `region_of_attraction_edge(K, thetas)`. `K` is a gain matrix of shape (1, 4) and `thetas` an array of
initial pole angles in radians. For each angle, start the cart-pole at rest with that lean
($x_0 = [0, \theta_0, 0, 0]$) and run $u = -K x$ on the nonlinear cart-pole with the force clipped to
$\pm$ `FORCE_LIMIT`, for 10 seconds (500 steps). Call the start **recovered** if at the end all four state variables
are within 0.05 of zero. Return the largest angle in `thetas` that recovers, in radians.

`run_lqr` from 8.4 is available, and it accepts a batch of initial states, so no loop over the angles is needed.
""",
    r"""
def region_of_attraction_edge(K, thetas):
    # YOUR CODE HERE
    raise NotImplementedError
""",
    r"""
def _tests(fn):
    thetas = np.deg2rad(np.arange(5.0, 90.0, 5.0))                 # 5°, 10°, ..., 85°
    K_a = np.array([[-2.7903, 36.6138, -3.9333, 7.8508]])          # the gain of 8.4 (R = 0.1)
    K_b = np.array([[-8.3663, 63.1450, -9.8132, 12.9802]])         # a stiffer one (R = 0.01)
    with np.errstate(all="ignore"):                                # a pole that falls may overflow; that is not an error
        got = fn(K_a, thetas)
        assert got is not None, "return the largest angle that recovers"
        assert np.ndim(got) == 0, f"return one number, got something of shape {np.shape(got)}"
        got = float(got)
        assert not np.isclose(got, 50.0), "that is the answer in degrees; thetas is in radians, return radians"
        assert got <= thetas.max() + 1e-9, f"the answer must be one of the angles in thetas, got {got:.3f}"
        assert not np.isclose(got, thetas.max()), (
            "every start counted as recovered. A pole that fell ends with a large p or θ: test the final state. "
            "Or you simulated the linear model A x + B u, which never falls: "
            "use the nonlinear step function `cartpole`")
        assert not np.isclose(got, np.deg2rad(60)), (
            "60° is the edge when the force is unlimited. Clip the force to ±FORCE_LIMIT (run_lqr does it by default)")
        assert not np.isclose(got, np.deg2rad(55)), "55° is the first angle that fails; return the last one that recovers"
        assert np.isclose(got, np.deg2rad(50)), (
            f"for the gain of 8.4 the edge on this grid is 50°, got {np.rad2deg(got):.1f}°. Run all 500 steps "
            "(after 3 s a slow recovery is still on its way back) and use the tolerance 0.05 on every state variable")
        got_b = float(fn(K_b, thetas))
        assert not np.isclose(got_b, np.deg2rad(50)), (
            "the second gain gave the same edge as the first: use the argument K, not the global K_lqr")
        assert np.isclose(got_b, np.deg2rad(45)), f"for the stiffer gain the edge on this grid is 45°, got {np.rad2deg(got_b):.1f}°"
        got_c = float(fn(K_a, thetas[::-1]))
        assert np.isclose(got_c, np.deg2rad(50)), "thetas may come in any order: return the largest angle that recovers"
""",
    r"""
def region_of_attraction_edge(K, thetas):
    thetas = np.asarray(thetas, dtype=float)
    x0 = np.zeros((len(thetas), 4))
    x0[:, 1] = thetas                                      # every start at once: a batch of states
    X, _ = run_lqr(K, x0, steps=500)                       # the force is clipped to ±FORCE_LIMIT by default
    recovered = np.abs(X[:, -1]).max(axis=1) < 0.05        # all four state variables back near zero
    return thetas[recovered].max()
""", "region_of_attraction_edge")

CELLS.append(md(r"""
A start at rest is one line through the state space. The pole can also be moving when the controller takes
over, so the region of attraction is really a set in four dimensions. The next cell maps a two-dimensional
slice of it: a grid of initial angles and initial angular velocities, with the cart at the origin and at rest.
All 3 721 starts are simulated together as one batch.
"""))

CELLS.append(code(r"""
angles, rates = np.deg2rad(np.linspace(-90, 90, 61)), np.linspace(-6, 6, 61)
TH, TH_DOT = np.meshgrid(angles, rates)
starts = np.stack([0 * TH, TH, 0 * TH, TH_DOT], axis=-1).reshape(-1, 4)
X_grid, U_grid = run_lqr(K_lqr, starts, steps=500)
recovered = (np.abs(X_grid[:, -1]).max(axis=1) < 0.05).reshape(TH.shape)
saturated = (np.abs(U_grid[:, :, 0]).max(axis=1) >= FORCE_LIMIT).reshape(TH.shape)  # the force hit its limit

fig, ax = plt.subplots(figsize=(7.5, 4.6))
ax.contourf(np.rad2deg(TH), TH_DOT, recovered.astype(float), levels=[-0.5, 0.5, 1.5], colors=["#f3d9d2", "#cfe3f7"])
ax.contour(np.rad2deg(TH), TH_DOT, (recovered & ~saturated).astype(float), levels=[0.5], colors=[PALETTE[0]],
           linewidths=1.5)
for lean_deg in [20, 45, 60]:
    ax.plot(lean_deg, 0, "o", color=INK2)
ax.plot([], [], "s", color="#cfe3f7", markeredgecolor=MUTED, label="recovers")
ax.plot([], [], "s", color="#f3d9d2", markeredgecolor=MUTED, label="falls")
ax.plot([], [], color=PALETTE[0], label="inside: the force never reaches its limit")
ax.plot([], [], "o", color=INK2, label="the three starts above")
ax.grid(False)
finish(ax, "Region of attraction of the LQR balancer", "initial pole angle (degrees)",
       "initial angular velocity (rad/s)", legend=False)
ax.legend(loc="lower left", frameon=True, facecolor="white", edgecolor="none", framealpha=0.9)
plt.show()

at_rest = recovered[30]                                                              # the row with zero angular velocity
print(f"at rest, recovers for leans up to {np.rad2deg(angles[at_rest]).max():.1f}° on this grid (step 3°)")
print(f"share of the grid that recovers: {recovered.mean():.0%};  without ever reaching the force limit: {(recovered & ~saturated).mean():.0%}")
"""))

CELLS.append(md(r"""
**What to notice**

* The region is a tilted band, and it is tilted the same way as the bowl of 8.4. A pole leaning 60° to the left
  ($\theta > 0$) is lost if it is at rest, and recoverable if it is already swinging back fast enough
  (negative angular velocity). Leaning *and* falling the same way is lost from a much smaller angle.
* The blue outline marks the starts that recover without the controller ever asking for more than the motor
  has. Inside it the force never saturates, so the only thing wrong is the linear model. The region of
  attraction is considerably larger than that: between the outline and the edge the force is clipped and the
  pole is caught anyway.
* Outside the band there is nothing this controller can do, and above all, **nothing it knows to try**. A pole
  hanging straight down is 180° from upright. To bring it up, the cart has to swing it back and forth and pump
  energy in, which means moving *away* from the goal first. No gain matrix around upright contains that plan.
"""))

# ------------------------------------------------------------------------------------------------------ 8.6
CELLS.append(md(r"""
## 8.6 iLQR: linearise along a trajectory

LQR linearises about one point and trusts that model everywhere. The swing-up travels through half a turn of
$\theta$, and no single linear model describes that. But along any one particular trajectory the dynamics *can*
be linearised, step by step, with a different $A_t$ and $B_t$ at each step. The Riccati recursion never needed
$A$ and $B$ to be constant (`lqr_finite` just happens to reuse them). That is the idea of the **iterative
linear-quadratic regulator**, iLQR:

1. **Start with any control sequence** $\bar u_0, \dots, \bar u_{N-1}$ and roll it out: a *nominal trajectory*
   $\bar x_0, \dots, \bar x_N$. It can be bad.
2. **Linearise along it**: $A_t, B_t$ are the Jacobians of $F$ at $(\bar x_t, \bar u_t)$. Deviations
   $\delta x_t = x_t - \bar x_t$, $\delta u_t = u_t - \bar u_t$ obey
   $\delta x_{t+1} \approx A_t\,\delta x_t + B_t\,\delta u_t$.
3. **Backward pass**: solve the linear-quadratic problem in the deviations, from the end to the start.
4. **Forward pass**: apply the result to the real system. That gives a new, better trajectory. Go to 2.

**The cost** is quadratic, as before, now with a goal and a final cost:

$$J = \sum_{t=0}^{N-1}\Big(\tfrac12\,e_t^\top Q\,e_t + \tfrac12\,u_t^\top R\,u_t\Big) + \tfrac12\,e_N^\top Q_f\,e_N,
\qquad e_t = x_t - x_{\text{goal}} .$$

One detail matters for anything that rotates: $\theta$ and $\theta + 2\pi$ are the same pose, so the angle
component of $e$ is wrapped into $[-\pi, \pi)$. A pole that arrives upright after a full extra turn has reached
the goal. The first three functions are the plumbing: roll out, measure the error, add up the cost.
"""))

CELLS.append(src("optimal", "rollout", "state_error", "quadratic_cost"))

CELLS.append(md(r"""
**The backward pass.** It is the derivation of 8.2 with one difference. There, the bracket of Bellman's
equation was expanded around the goal, where the cost has no slope. Here it is expanded around the nominal
trajectory, which is not optimal, so the cost has a slope there and linear terms appear. The cost-to-go in the
deviation is

$$V_t(\delta x) \approx \text{const} + V_x^\top\,\delta x + \tfrac12\,\delta x^\top V_{xx}\,\delta x ,$$

a bowl whose bottom is not at $\delta x = 0$. The bracket (cost of this step plus cost-to-go after it) is a
quadratic function of $\delta x$ and $\delta u$ together. The literature calls it $Q(\delta x, \delta u)$, and it
is a local quadratic model of the Q-function of RL: the value of taking $\delta u$ now and acting optimally
afterwards, as the linearised model sees it. In LQR it is exact; here it is good only near the nominal
trajectory. In RL terms, one whole iteration of iLQR (this backward pass, then the forward pass below) is one
step of approximate policy iteration: the backward pass models Q locally around the current plan, and the
forward pass acts greedily with respect to that model, which gives the next plan. The derivatives of Q,
with $V_x$ and $V_{xx}$ taken at step $t + 1$, are

$$\begin{aligned}
Q_x &= Q\,e_t + A_t^\top V_x, & Q_u &= R\,\bar u_t + B_t^\top V_x,\\
Q_{xx} &= Q + A_t^\top V_{xx} A_t, & Q_{uu} &= R + B_t^\top V_{xx} B_t, & Q_{ux} &= B_t^\top V_{xx} A_t .
\end{aligned}$$

(The plain $Q$ and $R$ on the right are the weight matrices; the subscripted $Q_x, Q_{uu}, \dots$ are
derivatives of the Q-function. The clash of letters is standard.) Minimising over $\delta u$ gives

$$\delta u = k_t + K_t\,\delta x, \qquad k_t = -Q_{uu}^{-1} Q_u, \qquad K_t = -Q_{uu}^{-1} Q_{ux} .$$

$K_t$ is a feedback gain, as in LQR (with the opposite sign convention: here it is added). $k_t$ is new: a
**feedforward** change of the plan, there because the nominal controls were not the best ones. At an optimum
$Q_u = 0$ and $k_t$ vanishes. Compare $Q_{uu}$ and $Q_{ux}$ with your `riccati_step`: the same expressions.

**The forward pass** applies $u_t = \bar u_t + \alpha\,k_t + K_t\,(x_t - \bar x_t)$ on the real $F$. The
feedback term matters even in a simulation with no disturbances: as soon as the controls change, the new
trajectory leaves the nominal one, and $K_t$ corrects for that as it happens. The step size $\alpha$ and the
argument `reg` of the backward pass are two safeguards; the experiment below shows what the step size is for.
"""))

CELLS.append(src("optimal", "linearize_trajectory", "ilqr_backward", "ilqr_forward"))

CELLS.append(md(r"""
Set up the swing-up: start hanging down at rest, two seconds to get upright, a force of at most 20 N. The
running cost is small (the plan is free to swing wherever it likes on the way) and the final cost is large
(but it has to arrive). The first nominal plan is to do nothing at all.
"""))

CELLS.append(code(r"""
N_SWING = 100                                                            # 2 seconds
x_down, x_goal = np.array([0.0, np.pi, 0.0, 0.0]), np.zeros(4)           # hanging down at rest; upright at the origin
Q_s, R_s, Qf_s = np.diag([0.1, 0.1, 0.01, 0.01]), np.array([[0.01]]), np.diag([100.0, 500.0, 10.0, 10.0])
swing_cost = lambda X, U: quadratic_cost(X, U, Q_s, R_s, Qf_s, x_goal, angle_indices=(1,))

U_nom = np.zeros((N_SWING, 1))                                           # the plan "do nothing"
X_nom = rollout(cartpole, x_down, U_nom)
print(f"cost of doing nothing: {swing_cost(X_nom, U_nom):.1f}")

# iLQR by hand, with neither safeguard: (almost) no regularisation, and always the full step alpha = 1
for iteration in range(1, 7):
    A_t, B_t = linearize_trajectory(cartpole, X_nom, U_nom)
    k_ff, K_fb = ilqr_backward(A_t, B_t, state_error(X_nom, x_goal, (1,)), U_nom, Q_s, R_s, Qf_s, reg=1e-6)
    tried = {alpha: ilqr_forward(cartpole, X_nom, U_nom, k_ff, K_fb, alpha, FORCE_LIMIT) for alpha in [1.0, 0.5, 0.25]}
    print(f"iteration {iteration}:  from {swing_cost(X_nom, U_nom):7.1f}   to, with alpha = 1, 0.5, 0.25:  "
          + "  ".join(f"{swing_cost(*tried[alpha]):7.1f}" for alpha in tried))
    X_nom, U_nom = tried[1.0]                                            # take the full step, whatever it did
"""))

CELLS.append(md(r"""
**What to notice.** Each row starts from the cost in its "from" column and shows where three step sizes would
take it; the loop always takes the first, the full step. The cost does not go steadily down. In some rows the
full step ends *above* the cost it started from, and in those rows a half or a quarter step would have
improved the plan. The backward pass is not wrong. Its step is the exact
minimiser of a model (linear dynamics, quadratic cost-to-go) that is only valid near the nominal trajectory,
and a full step can land far outside that neighbourhood, where the real cart-pole does something else.

Hence two safeguards, the same two that every Newton-type optimiser carries. Together they act as a trust
region, the role that the limit on the size of a policy update plays in TRPO and PPO: improve, but stay where
the local model can be believed. The experiment above showed the need for the first; the second is the same
idea applied inside the backward pass:

* **A line search.** Try $\alpha = 1$; if the true cost did not go down, halve $\alpha$ and try again. The
  feedforward $k_t$ is a direction of improvement, so a short enough step along it helps.
* **Regularisation.** Add `reg`·$I$ to $Q_{uu}$ before inverting it. That shortens the step and turns it
  towards plain gradient descent. It is the damping of Part 4's damped least squares again, used for the same
  reason: do not trust a linear model further than it deserves. `ilqr` raises `reg` when a step fails and
  lowers it when one succeeds.

`ilqr` is the loop with both safeguards and an honest stopping test. A cost that has stopped falling does not
prove an optimum (a tiny step also leaves the cost standing still), so it also computes the gradient of the
true cost with respect to every control, by one more backward sweep (`cost_gradient`), and reports
`info["converged"] = True` only when that gradient says there is next to nothing left to gain: no step of the
model could lower the cost by more than `10 * tol` of its value, which is 1 % with the `tol=1e-3` used below.
"""))

CELLS.append(src("optimal", "cost_gradient", "ilqr_gain_bound", "ilqr"))

CELLS.append(code(r"""
t0 = time.time()                                                         # the slowest cell of this Part: several seconds
X_swing, U_swing, info = ilqr(cartpole, x_down, np.zeros((N_SWING, 1)), Q_s, R_s, Qf_s, x_goal,
                              angle_indices=(1,), iters=200, tol=1e-3, u_limit=FORCE_LIMIT)
costs = np.array(info["costs"])
print(f"{len(costs) - 1} accepted iterations in {time.time() - t0:.1f} s,  converged: {info['converged']}")
print(f"cost: {costs[0]:.1f} -> {costs[-1]:.2f},   never increased: {bool(np.all(np.diff(costs) <= 0))}")
print("final state [p, θ, p_dot, θ_dot]: [" + ", ".join(f"{v:.3f}" for v in X_swing[-1]) + "]")
print(f"final angle error after wrapping: {np.rad2deg(state_error(X_swing[-1], x_goal, (1,))[1]):.2f}°")
print(f"largest |force|: {np.abs(U_swing).max():.1f} N of {FORCE_LIMIT:.0f} allowed,   "
      f"the cart stays within |p| <= {np.abs(X_swing[:, 0]).max():.2f} m")
"""))

CELLS.append(code(r"""
shown = [0, 1, 3, 10, len(costs) - 1]                                    # iterations to draw
fig, (left, right) = plt.subplots(1, 2, figsize=(11, 3.6))
left.plot(costs, color=MUTED)
for i, it in enumerate(shown):
    left.plot(it, costs[it], "o", color=PALETTE[i])
    right.plot(TIME_STEP * np.arange(N_SWING + 1), np.rad2deg(info["X_history"][it][:, 1]), color=PALETTE[i],
               label="the first plan: do nothing" if it == 0 else f"after iteration {it}")
left.set_yscale("log")
finish(left, "Cost of the plan", "iteration", "cost J")
for upright in [0, 360]:
    right.axhline(upright, color=MUTED, lw=1, ls=":")
right.set_yticks([0, 90, 180, 270, 360])
finish(right, "Pole angle along the plan (dotted: upright)", "time (s)", "θ (degrees)")
plt.show()
print("cost after iterations", shown, ":", costs[shown].round(1))
"""))

CELLS.append(code(r"""
show_video(cartpole_frames(X_swing, U_swing,
                           "The iLQR plan: swing up in 2 s, shown at half speed\n(red bar: the force)",
                           view=(-1.5, 1.5), every=2 if not FAST else 12), fps=12, width=480)
"""))

CELLS.append(md(r"""
**What to notice**

* The cost falls by a large factor in the first handful of iterations and then creeps: early iterations find
  the *shape* of the motion, later ones polish it. With the line search it never goes up.
* The right plot is the trajectory being bent. The flat line at 180° is the pole hanging still. One iteration
  already sets it swinging, but it is still short of the dotted line when the time runs out. Later iterations
  reshape the swing, and the last curve flattens out onto the dotted line: the pole arrives upright at
  $t = 2$ s with almost no velocity left.
* Watch the clip for the thing LQR could not know. The cart first drives *away*, dragging the pole behind it,
  then brakes hard and reverses, and the pole swings through the bottom and up the other side while the cart
  drives back under it. Nobody told it to wind up first. It is simply the cheapest way this optimiser found
  to get there in two seconds.
* The plan ends at an angle of 0° or 360°, depending on which way it swings: both are upright, and the wrapped
  error printed above is what counts.
* `converged: True` means the gradient test passed: no further step could gain more than about 1 % of the
  cost, so to that tolerance this plan is a local optimum. It is not a promise of the global one. iLQR is a local method, and from another first plan it may settle on a different swing-up.
"""))

CELLS += quiz_cells("8.3",
    "You run ilqr on the cart WITHOUT a pole of 8.2 (linear A_cart and B_cart, the quadratic cost of 8.2, 400 steps), "
    "starting from the plan 'do nothing' with the cart 1 m from its goal. What happens?",
    ["The first full step lands on the optimum, and alpha is never halved, because here the local model is exact",
     "alpha is halved in the first iterations, because the plan 'do nothing' is far from the optimal one",
     "The cost creeps down over dozens of iterations, as in the swing-up, since iLQR improves a plan a little at a time",
     "Nothing: with u = 0 at every step the cost has no slope in u, so k is zero and the plan does not change"], "A",
    "The backward pass minimises a model: dynamics linearised along the plan, cost-to-go quadratic. For this cart "
    "the dynamics are linear and the cost is quadratic, so the model is the problem itself, wherever the nominal "
    "plan is. Its minimiser is the true optimum and the full step goes straight there; a line search is needed "
    "only when the model stops being right away from the nominal trajectory, which was the cart-pole's case. "
    "Being far from the optimum is not what makes a step fail; leaving the region where the model holds is. The "
    "slow creep of the swing-up came from re-linearising a nonlinear system, not from iLQR itself. And k is zero "
    "only at an optimum: a cart sitting 1 m from its goal has every reason to push. Check it: "
    "ilqr(lambda x, u: A_cart @ x + B_cart @ u, np.array([1.0, 0.0]), np.zeros((400, 1)), Q_cart, R_cart, Q_cart, "
    "np.zeros(2))[2]['costs'] starts 200.5, 20.1338, 20.1333, and 20.1333 is the cost that 8.2 predicted with "
    "lqr_finite. (The small default regularisation makes the first step a hair short; the iterations after it "
    "only tidy the last digits.)")

# ------------------------------------------------------------------------------------------------------ 8.7
CELLS.append(md(r"""
## 8.7 Swing up with iLQR, catch with LQR

The plan is 100 forces, and after the hundredth it has nothing more to say. The pole is then upright, which
is an unstable equilibrium, and it arrives with a small leftover velocity. So the two controllers of this Part
need each other: iLQR to get into the region of attraction of 8.5, and LQR to stay there. At the handover the
LQR controller must be given the *wrapped* error, since the pole may arrive at $\theta = 2\pi$.
"""))

CELLS.append(code(r"""
def swing_and_catch(step, steps=300, feedback=False, catch=True):
    '''Play the iLQR plan on the system `step` (with iLQR's own gains if feedback=True), then hand over to LQR
    (or to no control at all if catch=False).  Returns the states (steps + 1, 4) and the forces (steps, 1).'''
    x, X, U = x_down, [x_down], []
    for t in range(steps):
        if t < N_SWING:
            u = U_swing[t] + (info["K"][t] @ (x - X_swing[t]) if feedback else 0.0)   # iLQR's sign: plus K
        elif catch:
            u = -K_lqr @ state_error(x, x_goal, angle_indices=(1,))                    # LQR's sign: minus K
        else:
            u = np.zeros(1)
        U.append(np.clip(u, -FORCE_LIMIT, FORCE_LIMIT))
        x = cartpole(x, U[-1]) if step is None else step(x, U[-1])
        X.append(x)
    return np.array(X), np.array(U)

X_free, _ = swing_and_catch(cartpole, catch=False)
X_caught, U_caught = swing_and_catch(cartpole, catch=True)

lean = lambda X: np.rad2deg(np.abs(state_error(X, x_goal, (1,))[:, 1]))               # degrees away from upright
fig, ax = plt.subplots(figsize=(8, 3.4))
ax.plot(TIME_STEP * np.arange(301), lean(X_free), label="plan, then no control")
ax.plot(TIME_STEP * np.arange(301), lean(X_caught), label="plan, then LQR")
ax.axvline(TIME_STEP * N_SWING, color=MUTED, lw=1, ls=":")
ax.text(TIME_STEP * N_SWING + 0.05, 165, "the plan ends", color=MUTED)
finish(ax, "Distance of the pole from upright", "time (s)", "degrees from upright")
plt.show()
print("after the plan ends, with no control the pole swings through the bottom (180° from upright):",
      bool(lean(X_free)[N_SWING:].max() > 170))
print(f"with LQR it stays within {lean(X_caught)[N_SWING:].max():.1f}° of upright,  and 4 s later the cart is at p = {X_caught[-1, 0]:.3f} m")
"""))

CELLS.append(code(r"""
first = N_SWING - 40                                   # from 0.8 s before the plan ends to 2.6 s after it
show_video(cartpole_frames(X_caught[first:first + 171], U_caught[first:], "iLQR's plan (until t = 2 s)",
                           t_start=first * TIME_STEP, then=(40, "LQR has taken over (from t = 2 s)")),
           fps=17, width=480)
"""))

CELLS.append(md(r"""
**What to notice.** Without a controller the pole lingers near the top and then falls, swings through the
bottom and comes back up, and would go on doing so for ever, since nothing in this model has friction. With LQR
taking over at $t = 2$ s the leftover velocity is absorbed and the cart is walked back to the origin. In the
clip the title changes at the handover; in the motion it is hard to spot, which is the point: the plan delivers the pole well inside the region of
attraction, and LQR has little left to do.

### An open-loop plan is brittle

There is a catch in that success: the plan was computed with the model and then played on *the same model*.
`U_swing` is a list of forces indexed by time. It does not look at the state, so it is **open loop**, and
8.5 already hinted how little an open-loop plan can afford to be wrong: it has to deliver the pole inside the
region of attraction. Play the same plan on a cart-pole whose pole is 10 % heavier than the model believes.

iLQR has something to offer here. The backward pass produced the gains $K_t$ of a **time-varying LQR around
the plan** (they are in `info["K"]`), and they cost nothing extra. Use them: $u_t = \bar u_t + K_t\,(x_t - \bar x_t)$.
"""))

CELLS.append(code(r"""
heavy_F = discretize(lambda x, u: cartpole_dynamics(x, u, CartPoleParams(mp=0.11)), TIME_STEP)  # pole 10 % heavier
heavy_step = lambda x, u: heavy_F(x, u[..., 0])

for name, feedback in [("plan alone (open loop), then LQR      ", False),
                       ("plan + iLQR's gains K_t, then LQR     ", True)]:
    X_h, _ = swing_and_catch(heavy_step, feedback=feedback)
    print(f"{name}  when the plan ends: {lean(X_h)[N_SWING]:5.1f}° from upright;   4 s later: {lean(X_h)[-1]:6.1f}°,"
          f"  cart at p = {X_h[-1, 0]:8.2f} m")
"""))

CELLS.append(md(r"""
**What to notice.** A 10 % error in one mass and the open-loop plan delivers the pole far from upright, outside
the region of attraction; LQR takes over a lost cause and chases it down the rail. With the gains $K_t$ the
same plan arrives where it should, and LQR finishes the job. A plan with its local feedback gains is how
trajectories from an optimiser are usually run on hardware.

It has a limit too. $K_t$ comes from a linearisation around the plan, so it has a region of attraction of its
own, a tube around the planned trajectory. Shove the pole hard in the middle of the swing and no amount of
tracking the old plan is the right thing to do; you want a *new* plan from where you are now. That is Part 9.
"""))

# ------------------------------------------------------------------------------------------------------ real robot
CELLS.append(md(r"""
## On a real robot

> **LQR is everywhere something has to be held at a state.** Hovering quadrotors, balancing two-wheeled and
> legged robots (on a linear model of the centre of mass), satellites, the cruise phase of rockets. The
> time-varying version of 8.7, a plan with its gains, is the standard way to track an optimised trajectory.
>
> **The state has to come from somewhere.** $u = -K x$ needs all of $x$, including velocities that no sensor
> measures directly. On hardware an estimator sits in front of the controller (Part 11); LQR with a Kalman
> filter in front is called LQG.
>
> **Tuning moves from gains to weights.** A common first guess is Bryson's rule: set each diagonal entry of $Q$
> to $1 / (\text{largest acceptable error})^2$ and each entry of $R$ to $1 / (\text{largest acceptable input})^2$,
> then adjust. The cost is a wish, not a guarantee: actuator limits, delays and model errors are not in it, and
> a controller that is optimal for the model can be fragile on the machine. Always check the region of
> attraction with the limits in, as in 8.5.
>
> **Derivatives are the price of iLQR.** This Part got $A_t$ and $B_t$ by finite differences, which costs $2(n+m)$
> simulator steps per time step. Real implementations use analytic or automatic derivatives of the dynamics
> (Pinocchio, Drake) or carefully optimised finite differences (MuJoCo's `mjd_transitionFD`). Contact makes the dynamics non-smooth and the derivatives
> uninformative, which is one reason sampling-based planners (Part 9) are popular for robots that touch things.
>
> **Limits and constraints.** `ilqr` clips the force in the forward pass. That is a common shortcut and not a
> constrained solver; when limits are active for long stretches, use a method built for them (box-constrained
> DDP, augmented-Lagrangian iLQR, direct collocation).
>
> **Libraries.** `scipy.linalg.solve_discrete_are` solves the Riccati equation directly and more robustly than
> iterating. Crocoddyl, OCS2 and MuJoCo MPC implement iLQR and its relative DDP (which also keeps second
> derivatives of the dynamics) at the speed needed to re-plan many times per second.
"""))

# ------------------------------------------------------------------------------------------------------ takeaways
CELLS.append(md(r"""
## Takeaways

* Optimal control replaces "choose gains" by **"choose a cost"**. The controller is whatever minimises it.
* The **cost-to-go** is a value function and it satisfies Bellman's equation. With a known model there is no
  expectation to estimate; the question is only whether the min can be computed.
* **LQR**: linear dynamics and a quadratic cost make the value function **exactly quadratic**,
  $V(x) = \tfrac12 x^\top P x$, and the policy **exactly linear**, $u = -K x$. The Riccati recursion computes $P$
  and $K$ backwards in time; run to its fixed point, it is value iteration.
* A nonlinear system is linear near an equilibrium. LQR on that linearisation balances the cart-pole, inside a
  **region of attraction** set by the nonlinearity and the force limit.
* **iLQR** linearises along a trajectory, solves the resulting time-varying LQ problem (backward pass), and
  applies it to the real dynamics (forward pass), with a line search and regularisation because the model is
  only local. It returns a plan *and* feedback gains around it, and it finds a local optimum.
* The cart-pole so far: its dynamics (Part 5), and now a balance by LQR and a swing-up by iLQR.

| | LQR | iLQR |
|---|---|---|
| Dynamics | one linear model, about an equilibrium | re-linearised along the current trajectory |
| Output | one gain matrix $K$, for all time and all states | a plan $\bar u_t$ and gains $K_t$, for one start state |
| Computed | once, offline | iteratively, per start state |
| Valid | near the equilibrium | near the planned trajectory |

**Next: Part 9, model-predictive control.** A plan made once goes stale as soon as the world disagrees with the
model. The fix is blunt and powerful: plan, apply only the first control, look at where you really are, and plan
again. And once you re-plan at every step, the planner no longer has to be iLQR, or to need derivatives at all.
"""))
