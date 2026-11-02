"""Part 1 · The robot loop.  A simulated sense-estimate-plan-control-act loop for a 2-link arm, degrees of freedom,
configuration space against task space, and the map of the course."""
from common import md, code, src, video, quiz_cells, exercise_cells

PART = 1
CELLS = []

# ------------------------------------------------------------------------------------------------------ header
CELLS.append(md(r"""
---
# Part 1 · The robot loop

Record the motor commands that make an arm pick up a cup, and play them back the next day. If the cup has moved
by a centimetre, or the arm starts a degree off, or somebody brushes against it on the way, the playback closes
the gripper on air, and nothing in the machine knows that it failed. A machine that replays commands is a music
box. It becomes a robot when it **looks**: it measures where it is, compares that with where it wants to be, and
corrects, hundreds of times per second.

That cycle is the subject of this Part, and the skeleton of the whole course:

**sense → estimate → plan → control → act**, and round again.

If you come from reinforcement learning you already know its outline: it is the agent-environment loop, with the
agent opened up into separate boxes. Classical robotics builds each box by hand from a model of the robot, and
the first three notebooks do that. The last two replace boxes by networks trained from data, up to four at once
(sense, estimate, plan and control, in one network from observation to action). Either way the loop is the
same, and every later Part of the course rebuilds a piece of it. The fifth box, act, is the motors and the world,
which you do not write: a simulator plays it.

**What you build**

* The whole loop in about 30 lines, for a 2-link arm, with each box as one small function. Then you break it in
  three ways (knock the arm, blind it, over-smooth its sensor) and watch what each box was for.
* A way to count the **degrees of freedom** of a mechanism: how many numbers its pose needs.
* **Configuration space**: the arm as a single point in a square whose edges wrap around, and an obstacle on the
  table turned into a forbidden region of that square.
* The map of the course: which Part fills which box.

**Notation used from here on.** $q$ (in code `q`) is the list of a robot's joint angles, its *configuration*.
Angles are in radians in the code and are printed and plotted in degrees; a positive angle turns
counter-clockwise. Lengths are in metres. For the 2-link arm, $q_1$ is the shoulder angle, measured from the
x axis, and $q_2$ is the elbow angle, measured **from the direction of the first link**, so $q_2 = 0$ is a
straight arm.
"""))

CELLS.append(video(1))

# ------------------------------------------------------------------------------------------------------ 1.1
CELLS.append(md(r"""
## 1.1 What a robot is: a loop

The robot for this Part is as small as a robot can be and still have something to get wrong: two links in a
plane, a shoulder joint and an elbow joint, and a hand at the tip. The job is to move the hand from one place to
another.

To draw the arm we need to know where its elbow and its hand are for given joint angles. With link lengths
$l_1, l_2$ that is two steps of trigonometry:

$$\text{elbow} = l_1 \begin{pmatrix}\cos q_1\\ \sin q_1\end{pmatrix}, \qquad
\text{hand} = \text{elbow} + l_2 \begin{pmatrix}\cos(q_1 + q_2)\\ \sin(q_1 + q_2)\end{pmatrix}.$$

The second link's direction is $q_1 + q_2$ because the elbow angle is measured from the first link. The course
package has this as `fk_planar` ("forward kinematics"; Part 3 builds it properly, for any robot). Here it is
only the drawing tool: `draw_planar_arm`, also from the package, draws the points it computes, with the links as
a thick line, the base and the joints as rings, and the hand as a yellow dot. (Yellow marks the hand in every
figure and video of the course.)
"""))

CELLS.append(code(r"""
from r101.kinematics import fk_planar        # joint angles -> positions of the base, the elbow and the hand (Part 3)
from r101.plot2d import draw_planar_arm      # draws those positions: links, joints, the hand in yellow

arm_lengths = np.array([1.0, 0.8])           # link lengths of this Part's arm (metres)
q_start = np.deg2rad([-30.0, 60.0])          # where the arm starts: shoulder and elbow angle
q_goal = np.deg2rad([70.0, 50.0])            # where it should end up

print("start: base, elbow, hand =\n", fk_planar(q_start, arm_lengths).round(3) + 0.0)

fig, ax = plt.subplots(figsize=(4.6, 4.2))
draw_planar_arm(ax, q_start, arm_lengths, PALETTE[0], label="start: q = (-30°, 60°)")
draw_planar_arm(ax, q_goal, arm_lengths, PALETTE[1], label="goal: q = (70°, 50°)")
ax.set(xlim=(-1.0, 2.0), ylim=(-0.8, 2.0), aspect="equal")
finish(ax, "The arm, at its start and at its goal", "x (m)", "y (m)")
plt.show()
"""))

CELLS.append(md(r"""
Now the loop. Each of the five boxes is one function, and each is the simplest thing that deserves its name.

| Box | Question it answers | Here |
|---|---|---|
| **sense** | What do the sensors say? | Each joint has an angle sensor. It reports the true angle plus random noise (2° standard deviation). |
| **estimate** | Where am I, most likely? | The average of the last 5 readings. |
| **plan** | Where should I be right now? | A straight line in joint angles from start to goal, covered in 2 seconds. |
| **control** | What do I tell the motors? | A joint speed proportional to the error: plan minus estimate, times a gain. |
| **act** | (the motors and the world) | Each joint turns at the commanded speed for one time step. |

Two things to hold on to. The robot's software never touches the true angles: `q_true` lives in the world, and
only `sense` and `act` cross that boundary. And the motors here are idealised: they deliver whatever speed
they are asked for. Real motors produce torques, and what a torque does to an arm is the subject of Part 5.
"""))

CELLS.append(code(r"""
dt = 0.01                                    # the loop runs 100 times per second
move_time = 2.0                              # the plan takes this long (seconds)
noise = np.deg2rad(2.0)                      # standard deviation of the joint sensors

def sense(q_true, rng):                      # SENSE: the true angles, corrupted by noise
    return q_true + rng.normal(0.0, noise, size=2)

def estimate(readings, window=5):            # ESTIMATE: average the most recent readings
    return np.mean(readings[-window:], axis=0)

def plan(t):                                 # PLAN: where the arm should be at time t
    s = min(t / move_time, 1.0)              #   fraction of the move that should be done
    return (1 - s) * q_start + s * q_goal    #   a straight line in joint angles

def control(q_plan, q_est, gain=8.0):        # CONTROL: joint speeds (rad/s) that shrink the error
    return gain * (q_plan - q_est)

def act(q_true, command):                    # ACT: the motors turn the joints; the world moves on by dt
    return q_true + dt * command
"""))

CELLS.append(code(r"""
knock = np.deg2rad([-25.0, 0.0])             # used further down: somebody bumps the shoulder back by 25°

def run_loop(seconds=3.0, window=5, feedback=True, knock_at=None, seed=0):
    '''Run the loop and return a log: a dict of arrays with one row per time step.'''
    rng = np.random.default_rng(seed)
    q_true, readings = q_start.copy(), []
    log = {name: [] for name in ("t", "q_true", "reading", "q_est", "q_plan", "command")}
    for k in range(round(seconds / dt)):
        t = k * dt
        if knock_at is not None and k == round(knock_at / dt):
            q_true = q_true + knock                                  # the world does something nobody planned
        readings.append(sense(q_true, rng))                          # sense
        q_est = estimate(readings, window)                           # estimate
        q_plan = plan(t)                                             # plan
        if feedback:
            command = control(q_plan, q_est)                         # control
        else:
            command = (plan(t + dt) - q_plan) / dt                   # (no feedback: replay the plan's own speed)
        for name, value in zip(log, (t, q_true, readings[-1], q_est, q_plan, command)):
            log[name].append(value)
        q_true = act(q_true, command)                                # act
    return {name: np.array(values) for name, values in log.items()}

log = run_loop()
hand, hand_goal = fk_planar(log["q_true"][-1], arm_lengths)[-1], fk_planar(q_goal, arm_lengths)[-1]
moving = (log["t"] > 0.5) & (log["t"] < move_time)
print(f"the loop ran {len(log['t'])} times")
print(f"typical error of one reading:  {np.rad2deg(np.abs(log['reading'] - log['q_true']).mean()):.2f}°")
print(f"typical error of the estimate: {np.rad2deg(np.abs(log['q_est'] - log['q_true']).mean()):.2f}°")
print(f"shoulder, during the move: the plan is ahead of the arm by {np.rad2deg((log['q_plan'] - log['q_true'])[moving, 0].mean()):.1f}° on average")
print(f"at the end: joint errors {np.rad2deg(log['q_true'][-1] - q_goal).round(2)}°, hand {100 * np.linalg.norm(hand - hand_goal):.1f} cm from the goal")
"""))

CELLS.append(code(r"""
fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw=dict(width_ratios=[1, 1.35]))
for k in range(0, 201, 25):                                          # the arm every quarter of a second
    draw_planar_arm(left, log["q_true"][k], arm_lengths, PALETTE[0], alpha=0.2 + 0.8 * k / 200)
left.plot(*np.array([fk_planar(q, arm_lengths)[-1] for q in log["q_true"]]).T, color=PALETTE[3], lw=1.5, label="path of the hand")
left.plot(*hand_goal, "*", color=PALETTE[3], ms=14, label="goal")
left.set(xlim=(-1.0, 2.0), ylim=(-0.8, 2.0), aspect="equal")
finish(left, "The arm, every 0.25 s", "x (m)", "y (m)")

t = log["t"]
right.plot(t, np.rad2deg(log["reading"][:, 0]), ".", color=MUTED, ms=3, label="sense: readings")
right.plot(t, np.rad2deg(log["q_est"][:, 0]), color=PALETTE[2], lw=1.5, label="estimate")
right.plot(t, np.rad2deg(log["q_plan"][:, 0]), "--", color=INK2, lw=1.5, label="plan")
right.plot(t, np.rad2deg(log["q_true"][:, 0]), color=PALETTE[0], label="true angle (hidden from the robot)")
finish(right, "The shoulder joint, as each box sees it", "time (s)", "shoulder angle (degrees)")
plt.tight_layout(); plt.show()
"""))

CELLS.append(md(r"""
**What to notice**

* The arm arrives: the last printed line puts the hand about a centimetre from the goal, although a single
  reading was off by about 1.6° on average (second printed line).
* The estimate is closer to the truth than a single reading (the two "typical error" lines). Averaging five
  readings is the crudest possible estimator; Part 11 replaces it with filters that also know how the robot moves.
* During the move the plan stays ahead of the arm by about 5° (fourth line; in the plot the dashed line runs
  above the blue one). This is not a bug. A proportional controller only commands a speed when there is an
  error, so to keep moving it has to keep lagging. Part 6 removes the lag.
* The hand's path on the left is curved, although the plan was a straight line. The plan is straight *in joint
  angles*; what that means for the hand is the subject of 1.3.

### What the loop is for

Is the loop worth its trouble? The plan already says how fast each joint should turn, so the motors could
replay those speeds without ever consulting a sensor. Robotics calls that **open loop**. `run_loop(feedback=False)`
does it. To make the comparison interesting, the world misbehaves once: one second into the move, somebody
knocks the shoulder back by 25°.
"""))

CELLS.append(code(r"""
runs = {"open loop (replay the plan)": run_loop(feedback=False, knock_at=1.0),
        "closed loop (sense and correct)": run_loop(feedback=True, knock_at=1.0)}

fig, ax = plt.subplots(figsize=(8, 3.6))
ax.plot(log["t"], np.rad2deg(log["q_plan"][:, 0]), "--", color=INK2, lw=1.5, label="plan")
for (name, run), color in zip(runs.items(), [PALETTE[7], PALETTE[0]]):
    ax.plot(run["t"], np.rad2deg(run["q_true"][:, 0]), color=color, label=name)
    miss = np.linalg.norm(fk_planar(run["q_true"][-1], arm_lengths)[-1] - hand_goal)
    print(f"{name:32s} hand ends {100 * miss:5.1f} cm from the goal")
finish(ax, "A knock at t = 1 s", "time (s)", "true shoulder angle (degrees)")
plt.show()
"""))

CELLS.append(md(r"""
**What to notice.** Without the knock, open loop would be perfect here: these simulated motors do exactly what
they are told. With it, the open-loop arm finishes its replay 25° short at the shoulder, with the hand about
70 cm from the goal, and stops, satisfied. The closed-loop arm is knocked just as far, sees the error grow
in its next readings, and is back on the plan a fraction of a second later. **Feedback is what makes the result
much less sensitive to things nobody modelled.** A single knock is corrected completely. A steady push, such
as a payload or friction, is not: this simple controller only commands a speed when it sees an error, so it
settles where a small leftover error balances the push. Part 6 measures that leftover and removes it. Looking
and correcting, and not the body, is what makes a robot.

### The boxes depend on each other

One more experiment, on the estimator. Averaging more readings gives a smoother estimate, so why stop at 5?
"""))

CELLS.append(code(r"""
fig, ax = plt.subplots(figsize=(8, 3.6))
ax.plot(np.arange(0, 6, dt), np.rad2deg([plan(t)[0] for t in np.arange(0, 6, dt)]), "--", color=INK2, lw=1.5, label="plan")
print("readings averaged | jitter of the command at rest | largest overshoot of the shoulder")
for window, color in zip([1, 5, 25, 80], [MUTED, PALETTE[0], PALETTE[3], PALETTE[7]]):
    run = run_loop(seconds=6.0, window=window)
    at_rest = (run["t"] > 3.0) & (run["t"] < 4.0)
    jitter = np.rad2deg(run["command"][at_rest, 0].std())
    overshoot = np.rad2deg(run["q_true"][:, 0].max() - q_goal[0])
    print(f"{window:17d} | {jitter:22.1f} °/s    | {overshoot:8.1f}°")
    if window > 1:
        ax.plot(run["t"], np.rad2deg(run["q_true"][:, 0]), color=color, label=f"average of {window}")
ax.set_ylim(-40, 150)
finish(ax, "The same loop with three estimators", "time (s)", "true shoulder angle (degrees)")
plt.show()
"""))

CELLS.append(md(r"""
**What to notice.** From 1 reading to 5 to 25, the command sent to the motors at rest gets calmer (second
column): that is what the estimator buys. But an average of old readings is an *old* estimate. An average over
$N$ readings describes the arm as it was about $(N-1)/2$ time steps ago, and a controller that acts on old news
pushes for too long. With 25 readings the arm overshoots its goal by a few degrees (third column); with 80,
each correction arrives so late that it makes the error bigger, and the red curve swings wider and wider. The
estimator and the controller were written as separate functions, but they are not independent: **delay anywhere
in the loop is paid for in the controller**. This is why estimators that predict forward (Part 11) and
controllers that understand delay (Part 6) exist.
"""))

CELLS += quiz_cells("1.1",
    "The loop of this section is running with feedback, and the arm is halfway through its move when the sensor "
    "cable breaks: from then on sense() returns the same stale reading on every call. Everything else keeps "
    "running. What does the arm do?",
    ["It keeps turning, past the goal, for ever: the frozen estimate never catches up with the plan",
     "It stops at the goal: the plan ends there, and the plan decides where the arm ends up",
     "It freezes where it is: with no new readings the error stops changing, so the command drops to zero",
     "It reaches the goal but wobbles around it, because the controller is acting on old information"], "A",
    "The command is gain × (plan - estimate). The estimate is frozen at the halfway point while the plan moves on "
    "to the goal and stays there, so the error settles at a constant that is not zero, and a constant command "
    "turns the joints at a constant speed for ever. The plan decides where the arm ends up only in open loop, "
    "where its speeds are replayed directly. A command of zero needs an error of zero, not an error that has "
    "stopped changing. Wobbling is what a delayed but live reading does (the 80-reading average above); a "
    "dead one gives no correction at all. A loop is only as good as its sensing, which is why real robots watch "
    "for stale sensor data and stop when they see it. Try it: in run_loop, once t > 1, append a copy of the "
    "previous reading, readings[-1], instead of calling sense(q_true, rng).")

# ------------------------------------------------------------------------------------------------------ 1.2
CELLS.append(md(r"""
## 1.2 Configuration and degrees of freedom

The loop above passed around two numbers, the shoulder and elbow angles, and from them `fk_planar` could place
every point of the arm. That is the definition worth remembering:

> A **configuration** is a set of numbers that fixes the position of every point of the robot. The **number of
> degrees of freedom** (DoF) is the smallest number of numbers that can do it.

Some cases to calibrate on:

* **A door** has 1: the hinge angle. Every point of the door follows from it.
* **The 2-link arm** has 2: $q = (q_1, q_2)$.
* **A rigid body free to slide on a table** has 3: where one of its points is, $(x, y)$, and which way the body
  is turned, $\theta$.
* **A rigid body free in space** (a drone, a thrown cup) has 6: three numbers for where it is and three for
  how it is turned. Part 2 is about exactly those six.
* **A car** on flat ground is a rigid body on a table: 3, $(x, y, \text{heading})$. It is a useful warning,
  because a car has only two controls (speed and steering) and cannot slide sideways. Degrees of freedom count
  the poses a robot can *be in*, not the directions it can move in right now, and not its motors. Parallel
  parking is the proof that a car reaches all three.

A configuration is not yet a *state* in the sense of a simulator or of reinforcement learning. To predict what
happens next you also need how fast each number is changing: state = configuration + velocities (Part 5).

### Counting by constraints

For a mechanism with many parts, count freedoms and subtract. Before any joints are fitted, each rigid part is
free, with 3 degrees of freedom in the plane or 6 in space. Every joint then takes some away. A hinge between
two parts in the plane leaves 1 relative freedom (the angle), so it removes $3 - 1 = 2$; a hinge in space
removes $6 - 1 = 5$. With $N$ moving parts and joints that leave $f_1, f_2, \dots$ freedoms each:

$$\text{DoF} = m\,N - \sum_i \,(m - f_i), \qquad m = 3 \text{ in the plane},\ 6 \text{ in space}.$$

This is **Grübler's formula** (textbooks count the fixed ground as one more part and write
$m\,(N_\text{parts} - 1 - J) + \sum_i f_i$ for $J$ joints, which is the same number).
"""))

CELLS.append(code(r"""
def grubler(n_moving_parts, joint_freedoms, planar=True):
    '''Degrees of freedom of a mechanism. joint_freedoms: for each joint, how many relative motions it leaves.'''
    m = 3 if planar else 6                                   # freedoms of one free rigid part
    return m * n_moving_parts - sum(m - f for f in joint_freedoms)

hinge, slider, universal, ball = 1, 1, 2, 3                  # relative freedoms left by common joints
print("door (one part, one hinge, in space):      ", grubler(1, [hinge], planar=False))
print("2-link arm in the plane:                   ", grubler(2, [hinge, hinge]))
print("Panda arm (7 links, 7 hinges, in space):   ", grubler(7, [hinge] * 7, planar=False))
print("four-bar linkage (3 moving bars, 4 hinges):", grubler(3, [hinge] * 4))
print("Stewart platform (flight-simulator base):  ", grubler(13, [universal, slider, ball] * 6, planar=False))
"""))

CELLS.append(md(r"""
An arm is a **serial chain**: each joint adds a link, so the count is just the number of joints, 2 for ours
and 7 for the Panda arm that appears from Part 3 on. The formula earns its keep when the mechanism closes on
itself. A four-bar linkage is three bars hinged end to end, with both free ends hinged to the ground. Opened up
it would be a 3-link arm with 3 degrees of freedom; pinning its tip to a fixed point fixes two coordinates
and removes 2, leaving 1. The next cell draws it for three angles of the first bar (the crank, drawn thick):
once that one angle is chosen, the other two bars, drawn thin in the same colour, have no choice left. To find
where those two bars meet, the cell borrows `ik_planar_2link` from the course package: given the lengths of two
bars hinged together and the gap they must bridge, it returns their angles. (It is the inverse kinematics of a
2-link arm, which Part 4 derives.)
"""))

CELLS.append(code(r"""
from r101.kinematics import ik_planar_2link    # here: where two bars of given lengths meet (Part 4 derives it)

crank, coupler, rocker, ground = 0.5, 1.4, 1.0, 1.5         # bar lengths; the ground pivots are A and D
A, D = np.zeros(2), np.array([ground, 0.0])

def four_bar(crank_angle):
    '''Hinge positions A, B, C, D of the linkage when the crank A-B is at crank_angle.'''
    B = crank * np.array([np.cos(crank_angle), np.sin(crank_angle)])
    q = ik_planar_2link(D - B, [coupler, rocker], elbow=-1)  # the coupler and the rocker must bridge B to D
    C = B + coupler * np.array([np.cos(q[0]), np.sin(q[0])])
    return np.array([A, B, C, D])

fig, ax = plt.subplots(figsize=(6.4, 3.6))
for angle_deg, color in zip([30, 120, 230], PALETTE):
    P = four_bar(np.deg2rad(angle_deg))
    ax.plot(*P[1:].T, "-o", color=color, alpha=0.55, lw=2, mfc="white")
    ax.plot(*P[:2].T, "-o", color=color, lw=3.5, mfc="white", label=f"crank at {angle_deg}°")
    print(f"crank at {angle_deg:3d}°  ->  rocker hinge C at {P[2].round(3)}, "
          f"bar lengths still {np.linalg.norm(np.diff(P, axis=0), axis=1).round(3)}")
ax.plot(*np.array([A, D]).T, "s", color=INK, ms=9)
ax.set(aspect="equal", xlim=(-0.8, 2.6), ylim=(-0.6, 1.6))
finish(ax, "A four-bar linkage: one angle fixes everything", "x (m)", "y (m)")
plt.show()

print("\nthe same linkage counted as a mechanism in space:", grubler(3, [hinge] * 4, planar=False))
"""))

CELLS.append(md(r"""
**What to notice.** Each crank angle gives one position of the whole linkage, with the three bar lengths
unchanged (0.5, 1.4, 1.0 on every line): one degree of freedom, as counted. (To be exact, the two free bars can
bridge the gap in two mirror-image ways, bending up or bending down; the linkage is built in one of them, and
the cell draws that one.)

The last line is a warning about the formula. Counted in space, the same linkage gets $-2$: less than rigid.
The formula assumes that every joint removes freedoms *independently* of the others. Four hinges with parallel
axes do not: several of their constraints say the same thing ("stay in the plane") and are counted more than
once. Grübler's count is a lower bound that is exact for ordinary geometry and wrong for special ones, and
parallel axes are special.
"""))

CELLS += quiz_cells("1.2",
    "A quadrotor drone carries a small arm with two hinge joints. Treat the propellers as part of the body. "
    "How many numbers does a configuration of the whole machine need?",
    ["8", "6", "4", "12"], "A",
    "The drone's body is a rigid body free in space: 6 (three for position, three for orientation). Each hinge "
    "of the arm adds one angle: 6 + 2 = 8. Grübler agrees: three moving parts in space, 3 × 6 = 18, minus 5 "
    "for each of the two hinges. 6 forgets the arm. 4 is the number of propellers, that is, of motors that move "
    "the body: a quadrotor has fewer controls than degrees of freedom, like the car. 12 is the size of the "
    "body's state, its 6 configuration numbers plus their 6 velocities.")

# ------------------------------------------------------------------------------------------------------ 1.3
CELLS.append(md(r"""
## 1.3 Configuration space and task space

There are two ways to say where the 2-link arm is, and robotics switches between them constantly.

* **Task space** is the space the job is described in. The cup is at $(x, y)$ on the table; the hand must go
  there. Obstacles live here too, and so do cameras.
* **Configuration space** is the space of the robot's own numbers, $q = (q_1, q_2)$. Motors and joint sensors
  live here. Each configuration is **one point**, however complicated the robot's shape.

For our arm, configuration space is two angles, each between $-180°$ and $180°$: a square. The next cell puts
three poses of the arm next to the three points of the square that describe them.
"""))

CELLS.append(code(r"""
poses = np.deg2rad([[20.0, 40.0], [100.0, -110.0], [-140.0, 60.0]])

fig, (left, right) = plt.subplots(1, 2, figsize=(9.6, 4.4))
for q, color in zip(poses, PALETTE):
    draw_planar_arm(left, q, arm_lengths, color)
    right.plot(*np.rad2deg(q), "o", color=color, ms=11)
    right.annotate(f"({np.rad2deg(q[0]):.0f}°, {np.rad2deg(q[1]):.0f}°)", np.rad2deg(q), xytext=(10, 8),
                   textcoords="offset points", color=color)
left.set(xlim=(-2, 2), ylim=(-2, 2), aspect="equal")
finish(left, "Task space: three poses of the arm", "x (m)", "y (m)")
right.set(xlim=(-180, 180), ylim=(-180, 180), aspect="equal", xticks=range(-180, 181, 90), yticks=range(-180, 181, 90))
finish(right, "Configuration space: three points", "q1, shoulder (degrees)", "q2, elbow (degrees)")
plt.tight_layout(); plt.show()
"""))

CELLS.append(md(r"""
A whole arm on the left, a dot on the right. That trade is the point: questions about a complicated shape
moving among obstacles become questions about a point.

### The edges of the square wrap around

Turn the shoulder steadily counter-clockwise. The angle climbs to $180°$, and the next instant the same pose is
called $-180°$: nothing happened to the arm, but its point left the square through the right edge and came back
in through the left. An angle and that angle plus a full turn are the same direction, and `wrap_angle` from the
course package maps any angle to its name inside $[-180°, 180°)$.
"""))

CELLS.append(src("geometry", "wrap_angle"))

CELLS.append(code(r"""
turn = np.deg2rad(np.linspace(100.0, 290.0, 96))                       # the shoulder sweeps steadily through 180°
path = np.column_stack([turn, np.deg2rad(40.0) + 0.5 * (turn - turn[0])])   # the elbow bends a little on the way
wrapped = np.rad2deg(wrap_angle(path))
wrapped[1:][np.abs(np.diff(wrapped, axis=0)).max(axis=1) > 180] = np.nan    # lift the pen where the point changes edge

fig, (left, right) = plt.subplots(1, 2, figsize=(9.6, 4.4))
for k in range(0, len(path), 19):
    draw_planar_arm(left, path[k], arm_lengths, PALETTE[0], alpha=0.25 + 0.75 * k / len(path))
left.plot(*np.array([fk_planar(q, arm_lengths)[-1] for q in path]).T, color=PALETTE[3], lw=1.5, label="path of the hand")
left.set(xlim=(-2, 2), ylim=(-2, 2), aspect="equal")
finish(left, "Task space: one smooth motion", "x (m)", "y (m)")
right.plot(*wrapped.T, color=PALETTE[0], lw=2.5)
right.plot(*np.rad2deg(wrap_angle(path[[0, -1]])).T, "o", color=PALETTE[0], ms=8)
right.set(xlim=(-180, 180), ylim=(-180, 180), aspect="equal", xticks=range(-180, 181, 90), yticks=range(-180, 181, 90))
finish(right, "Configuration space: the same motion", "q1, shoulder (degrees)", "q2, elbow (degrees)")
plt.tight_layout(); plt.show()

a, b = np.deg2rad(160.0), np.deg2rad(-150.0)
print(f"from 160° to -150°:  plain subtraction says {np.rad2deg(b - a):.0f}°,  wrap_angle of it says {np.rad2deg(wrap_angle(b - a)):.0f}°")
"""))

CELLS.append(md(r"""
**What to notice.** The hand's path on the left has no break in it. The line on the right stops at the right
edge and continues from the left edge at the same height: one motion, drawn on a map whose left and right edges
are the same line. The same holds for the top and bottom edges and the elbow. Glue the left edge to the right
and the square becomes a tube; glue the tube's two ends and it becomes the surface of a doughnut, a **torus**.
That is the true shape of this arm's configuration space, and the square is its flat map, as a rectangular map
of the world is a flat map of a sphere.

The printed line is the practical consequence. From 160° to −150° is a turn of 50° counter-clockwise, through
180°. Subtracting the two numbers says −310° instead: the same destination, reached the long way round. Whenever
you subtract two angles of a joint that can turn all the way round, wrap the difference.

(Most real joints cannot turn all the way round: cables and end stops limit them. Their configuration space
does not wrap, and for a robot with seven limited joints, like the Panda, it is a box in seven dimensions.)

### An obstacle, seen from configuration space

Put a round obstacle on the table. In task space it is a disc. What is it in configuration space? It is the
set of all configurations $q$ for which some part of the arm touches the disc. To find it we need one test: does
the arm, at this $q$, touch the disc? You write that test now.
"""))

CELLS += exercise_cells("1.1",
    r"""
### Exercise 1.1 · Does the arm touch the disc?

Implement `in_collision(q, lengths, circle_center, circle_radius)`. It returns `True` if any link of the planar
arm at joint angles `q` touches or crosses the disc, and `False` otherwise. Treat each link as a line segment
from one joint to the next (`fk_planar(q, lengths)` gives the joints, one per row), and make it work for any
number of links.

A segment touches a disc when the point of the segment **closest to the disc's centre** is no further from the
centre than the radius. To find the closest point of the segment from $a$ to $b$ to a centre $c$: every point of
the line through $a$ and $b$ is $a + s\,(b - a)$ for some number $s$, and the one nearest to $c$ has

$$s = \frac{(c - a)\cdot(b - a)}{(b - a)\cdot(b - a)} .$$

If that $s$ is below 0 or above 1 the nearest point of the *line* lies beyond an end of the *segment*, and the
closest point of the segment is that end.
""",
    r"""
def in_collision(q, lengths, circle_center, circle_radius):
    joints = fk_planar(q, lengths)                # rows: base, joint, ..., tip
    # YOUR CODE HERE: test every link (joints[i] to joints[i + 1]) against the disc
    raise NotImplementedError
""",
    r"""
def _tests(fn):
    L, deg = np.array([1.0, 1.0]), np.deg2rad
    # The arm with q = (0°, 90°): link 1 runs from (0, 0) to (1, 0), link 2 from (1, 0) up to (1, 1).
    q = deg([0.0, 90.0])
    got = fn(q, L, np.array([-2.0, 2.0]), 0.3)
    assert got is not None, "return True or False"
    assert isinstance(got, (bool, np.bool_)), f"return True or False, got a {type(got).__name__}"
    assert not got, "a disc far from the arm, at (-2, 2), was reported as a collision"
    # Two discs that each cover the middle of one link and none of the joints.
    on_first, on_second = fn(q, L, np.array([0.5, 0.2]), 0.3), fn(q, L, np.array([1.2, 0.5]), 0.3)
    assert on_first or on_second, (
        "discs that cover the middle of a link, but none of the joints, were missed: testing the joints is not "
        "enough, find the closest point of each segment")
    assert on_first, "the disc at (0.5, 0.2) with radius 0.3 touches only the first link, and was missed: test every link"
    assert on_second, "the disc at (1.2, 0.5) with radius 0.3 touches only the second link, and was missed: test every link"
    assert fn(q, L, np.array([0.0, 0.0]), 0.2), "a disc centred on the base (0, 0) must be a collision"
    assert fn(q, L, np.array([1.0, 1.0]), 0.2), "a disc centred on the tip (1, 1) must be a collision"
    # Small discs (radius 0.02) that dip into a link by a billionth of a metre: only the exact closest point finds them.
    for centre in ([0.31415927, 0.019999999], [0.61803399, -0.019999999], [0.14142136, 0.019999999], [1.019999999, 0.27182818]):
        assert fn(q, L, np.array(centre), 0.02), (
            f"a small disc (radius 0.02, centre {centre}) just reaches a link and was missed. If you test sample "
            "points along the link, a contact can fall between two of them at any practical number of samples: "
            "compute the closest point exactly, from s")
    assert not fn(q, L, np.array([0.31415927, 0.020000001]), 0.02), (
        "a small disc (radius 0.02) whose centre is 0.020000001 above link 1 does not reach it, but was reported "
        "as a collision. Compare the exact distance with the radius, without a safety margin")
    assert not fn(q, L, np.array([1.0, 1.6]), 0.3), (
        "the disc at (1, 1.6) lies beyond the tip, on the line that continues link 2. A link is a segment, not "
        "an endless line: when s is above 1 or below 0 the closest point is an end of the link")
    assert not fn(q, L, np.array([-0.6, 0.0]), 0.3), (
        "the disc at (-0.6, 0) lies behind the base, on the line that continues link 1. A link is a segment, not "
        "an endless line: when s is below 0 the closest point is the start of the link")
    assert fn(q, L, np.array([0.5, 0.3]), 0.31) and not fn(q, L, np.array([0.5, 0.3]), 0.29), (
        "the centre (0.5, 0.3) is 0.3 away from link 1: a radius of 0.31 reaches the link, a radius of 0.29 does "
        "not. Compare the distance from the centre to the closest point with the radius")
    # Three links, q = (90°, -90°, -90°): up to (0, 1), right to (1, 1), down to (1, 0).
    q3, L3 = deg([90.0, -90.0, -90.0]), np.array([1.0, 1.0, 1.0])
    assert fn(q3, L3, np.array([1.3, 0.4]), 0.35), "with three links, the third link was not tested"
    assert not fn(q3, L3, np.array([0.5, 0.4]), 0.35), "a disc inside the U of a three-link arm touches nothing"
    rng = np.random.default_rng(1)
    for _ in range(200):                             # against a dense sampling of the links
        q, c, r = rng.uniform(-np.pi, np.pi, 2), rng.uniform(-2, 2, 2), rng.uniform(0.1, 0.5)
        P = fk_planar(q, [1.0, 0.8])
        dense = np.concatenate([np.linspace(P[i], P[i + 1], 400) for i in range(2)])
        nearest = np.linalg.norm(dense - c, axis=1).min()
        if abs(nearest - r) > 0.01:                  # skip the cases too close to call by sampling
            assert fn(q, [1.0, 0.8], c, r) == (nearest < r), (
                f"wrong answer for q = {np.rad2deg(q).round(1)}°, centre {c.round(2)}, radius {r:.2f}")
""",
    r"""
def in_collision(q, lengths, circle_center, circle_radius):
    joints = fk_planar(q, lengths)                # rows: base, joint, ..., tip
    for a, b in zip(joints[:-1], joints[1:]):     # one link: the segment from a to b
        s = (circle_center - a) @ (b - a) / ((b - a) @ (b - a))
        closest = a + np.clip(s, 0.0, 1.0) * (b - a)
        if np.linalg.norm(closest - circle_center) <= circle_radius:
            return True
    return False
""", "in_collision")

CELLS.append(md(r"""
To see the obstacle in configuration space, ask that question for every configuration on a grid: 200 values of
$q_1$ times 200 values of $q_2$, 40,000 arms. The cell below does all of them at once with array arithmetic,
which is the same test as yours written for a whole grid (and it checks yours against the grid, once you have
solved the exercise).

The obstacle is placed where it matters: between the start and the goal of 1.1, and close enough to the base
for the first link to reach it. The plan of 1.1, the straight line in joint angles from `q_start` to `q_goal`,
is drawn in as well.
"""))

CELLS.append(code(r"""
disc_center, disc_radius = np.array([0.6, 0.6]), 0.15

def cspace_obstacle(lengths, center, radius, n=200):
    '''Grid angles (n,) and an (n, n) array of booleans: entry [i, j] is True where the 2-link arm
    with q1 = angles[j], q2 = angles[i] touches the disc.'''
    angles = -np.pi + (np.arange(n) + 0.5) * 2 * np.pi / n                 # the centres of n cells from -180° to 180°
    q1, q2 = np.meshgrid(angles, angles)
    elbow = lengths[0] * np.stack([np.cos(q1), np.sin(q1)], axis=-1)       # (n, n, 2): the elbow of every arm
    hand = elbow + lengths[1] * np.stack([np.cos(q1 + q2), np.sin(q1 + q2)], axis=-1)

    def distance(a, b):                                                    # from the centre to every segment a-b
        s = ((center - a) * (b - a)).sum(-1) / ((b - a) * (b - a)).sum(-1)
        closest = a + np.clip(s, 0.0, 1.0)[..., None] * (b - a)
        return np.linalg.norm(closest - center, axis=-1)

    return angles, (distance(np.zeros(2), elbow) <= radius) | (distance(elbow, hand) <= radius)

angles, blocked = cspace_obstacle(arm_lengths, disc_center, disc_radius)
print(f"{blocked.size} configurations tested, {100 * blocked.mean():.1f}% of them in collision")

try:                                                                       # your function against the grid
    rng = np.random.default_rng(0)
    cells = rng.integers(0, len(angles), size=(500, 2))
    same = [in_collision(np.array([angles[j], angles[i]]), arm_lengths, disc_center, disc_radius) == blocked[i, j] for i, j in cells]
    print(f"your in_collision agrees with the grid at {sum(same)} of {len(same)} random cells")
except NotImplementedError:
    print("(solve Exercise 1.1 and re-run this cell to compare your in_collision with the grid)")
"""))

CELLS.append(code(r"""
def blocked_at(q):
    '''Look a configuration up in the grid (any angles: they are wrapped into the square first).'''
    j, i = ((wrap_angle(q) + np.pi) / (2 * np.pi) * len(angles)).astype(int)
    return blocked[i, j]

straight = np.linspace(q_start, q_goal, 200)                               # the plan of 1.1: the shoulder turns +100°
other_way = np.linspace(q_start, q_goal - [2 * np.pi, 0.0], 520)           # the same goal, the shoulder turning -260°
hits = np.array([blocked_at(q) for q in straight])
q_hit = straight[hits][hits.sum() // 2]                                    # a configuration in the middle of the collision

fig, (left, right) = plt.subplots(1, 2, figsize=(10.4, 4.8))
left.add_patch(plt.Circle(disc_center, disc_radius, color=PALETTE[1], lw=0))
draw_planar_arm(left, q_start, arm_lengths, INK2, alpha=0.45)
draw_planar_arm(left, q_goal, arm_lengths, INK2, alpha=0.45)
draw_planar_arm(left, q_hit, arm_lengths, PALETTE[7])
right.imshow(np.where(blocked, 1.0, np.nan), origin="lower", extent=(-180, 180, -180, 180), cmap="Oranges", vmin=0, vmax=1.8)
for path, color, name in [(straight, PALETTE[7], "straight plan"), (other_way, PALETTE[0], "the other way round")]:
    left.plot(*np.array([fk_planar(q, arm_lengths)[-1] for q in path]).T, color=color, lw=1.8, label=f"hand, {name}")
    in_square = np.rad2deg(wrap_angle(path))
    in_square[1:][np.abs(np.diff(in_square[:, 0])) > 180] = np.nan         # lift the pen where the point changes edge
    right.plot(*in_square.T, color=color, lw=2.2, label=name)
left.set(xlim=(-2, 2), ylim=(-2, 2), aspect="equal")
finish(left, "Task space: a disc in the arm's way", "x (m)", "y (m)", legend=False)
left.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2)

for q, name in [(q_start, "start"), (q_goal, "goal")]:
    right.plot(*np.rad2deg(q), "o", color=INK2, ms=8)
    right.annotate(name, np.rad2deg(q), xytext=(16, -16), textcoords="offset points", color=INK2, ha="center")
right.plot(*np.rad2deg(q_hit), "o", color=PALETTE[7], ms=8)
right.set(xlim=(-180, 180), ylim=(-180, 180), xticks=range(-180, 181, 90), yticks=range(-180, 181, 90))
finish(right, "Configuration space: the same disc", "q1, shoulder (degrees)", "q2, elbow (degrees)", legend=False)
right.legend(loc="lower left")
plt.tight_layout(); plt.show()

wall = np.rad2deg(angles[blocked.all(axis=0)])                             # shoulder angles at which every elbow angle collides
print(f"shoulder between {wall.min():.0f}° and {wall.max():.0f}°: in collision whatever the elbow does")
print(f"straight plan:       in collision for {100 * hits.mean():.0f}% of the way")
print(f"the other way round: in collision for {100 * np.mean([blocked_at(q) for q in other_way]):.0f}% of the way")
print(f"a grid with 200 values per joint has {200**2:,} cells for 2 joints and {200**7:.1e} for the Panda's 7")
"""))

CELLS.append(md(r"""
**What to notice**

* The round disc of the left panel is the orange region of the right panel, and it looks nothing like a disc:
  a wall from top to bottom, with two hooks. Its shape belongs to the arm as much as to the obstacle. The wall
  is where the *first* link lies across the disc: with the shoulder in the range of the first printed line, no
  elbow angle helps. The hooks are poses in which the first link is clear, but the elbow is folded back so far
  that the second link reaches the disc.
* The red arm on the left, with its first link through the disc, is the red dot inside the wall on the right.
  A whole arm colliding with a disc has become **a point inside a region**.
* The plan of 1.1 was a straight line between two free configurations, and it crosses the wall: the second
  printed line gives the share of it that is in collision. `plan` never looked.
* Inside the square the wall separates the start from the goal completely. But the left and right edges of the
  square are the same line. The blue path leaves through the left edge and comes back in from the right: the
  shoulder turns 260° clockwise instead of 100° counter-clockwise, the hand goes round the back, and the arm
  touches nothing (third printed line). Seen as a point on a wrapped square, that route is easy to find; seen
  as an arm among obstacles, much less so.
* Finding such a path automatically is motion planning, Part 10. The last printed line is why it needs ideas
  beyond a grid: testing every cell works for 2 joints and is hopeless for 7.
"""))

CELLS += quiz_cells("1.3",
    "A shoulder joint that can turn all the way round reads 170° and is sent to -170°. The controller of 1.1 "
    "computes its command from the plain difference, target minus reading. What does the joint do?",
    ["It turns 340° clockwise, the long way round: subtraction knows nothing about circles",
     "It turns 20° counter-clockwise through 180°: sine and cosine are periodic, so the difference wraps by itself",
     "It stays where it is: 170° and -170° differ by a sign only, and that is the same configuration",
     "It turns 20° counter-clockwise, then jumps back when the reading changes sign at 180°"], "A",
    "The plain difference is -170° - 170° = -340°, a large negative error, so the proportional controller "
    "drives the angle down through 0° until the reading says -170°: the right pose, reached the long way round. "
    "The two poses are 20° apart through 180°, but nothing wraps by itself: subtraction knows nothing about "
    "circles, and periodicity only helps where an angle goes through sin or cos (as in fk_planar). The fix is "
    "wrap_angle(target - reading), which gives +20°. 170° and -170° are different poses; it is 180° and -180° "
    "that are the same one. A jump back would need the reading to be discontinuous in time, and with the "
    "wrapped error the joint simply passes through 180° to -170°. For a joint with end stops the long way "
    "round is the only way, and there the plain difference is the right one.")

# ------------------------------------------------------------------------------------------------------ 1.4
CELLS.append(md(r"""
## 1.4 The map of the course

The loop of 1.1 worked because everything in it was easy: a sensor on every joint, a plan that ignores
obstacles, motors that do what they are told, and a robot simple enough to draw with two lines of trigonometry.
The rest of the course takes these simplifications away one at a time. Each Part rebuilds one box of the loop
properly, or the thing in the middle that all the boxes lean on: the **model of the robot**, the knowledge of how
its numbers relate to the world. In 1.1 the model was `fk_planar`, together with the silent assumption inside
`control` and `act` that a commanded speed is what the joint does.

| Notebook | Part | Box of the loop | What it adds |
|---|---|---|---|
| 1 Geometry | **1 The robot loop** | all of them | the loop, degrees of freedom, configuration space |
| | 2 Rotations and rigid transforms | model | where things are in 3-D, and in whose coordinates |
| | 3 Forward kinematics | model | joint angles → pose of the hand, for any arm |
| | 4 Jacobians and inverse kinematics | model | pose of the hand → joint angles |
| 2 Physics and control | 5 Dynamics and simulation | model | what torques do: the equations a simulator integrates |
| | 6 Feedback control | control | PID, gravity compensation: the `control` box done properly |
| | 7 Task-space and impedance control | control | controlling the hand, and how it pushes on the world |
| | 8 Optimal control: LQR and iLQR | plan, control | controllers computed by optimisation |
| | 9 MPC and MPPI | plan, control | re-planning at every step |
| 3 Planning and estimation | 10 Motion planning | plan | paths round obstacles in configuration space |
| | 11 State estimation | estimate | Bayes, Kalman and particle filters |
| | 12 SLAM | estimate | building the map while locating yourself in it |
| | 13 Perception | sense | cameras, depth, point clouds |
| 4 Learning to act | 14 RL for robots | plan, control | a policy trained in many simulations run at once |
| | 15 Sim-to-real | plan, control | making that policy work on a robot it was not trained on |
| | 16 Imitation: behaviour cloning and DAgger | plan, control | a network copies demonstrations, from the state to a command |
| | 17 Action chunking and ACT | plan, control | predicting a stretch of motion at a time |
| | 18 Diffusion and flow-matching policies | plan, control | generating actions by denoising |
| 5 The frontier | 19 Vision-language-action models | sense → control | a small model from camera images and words to actions |
| | 20 World models | model | a learned model of the world, to plan inside |
| | 21 Humanoids and whole-body control | plan, control | balance and whole-body motion |
| | 22 The map | all of them | everything compared, and where to go next |

"sense → control" means the four boxes sense, estimate, plan and control at once: one network maps what a camera
sees straight to the robot's commands. The learned policies of notebook 4 (Parts 14 to 18) do less: the simulator hands
them the state, a short list of numbers, so they do the work of plan and control only. The first policy that takes
camera images, and with them the sense and estimate boxes, is the small vision-language-action model of Part 19.

No row fills the **act** box, and that is deliberate: act is the motors and the world, which you do not write
but which a simulator plays for you. Part 5 explains what the simulator computes when it plays that part.

Three threads run through the table. The **cart-pole** is solved five ways, all on the model Part 5 derives, so
that you can compare methods on one system: LQR balances it and iLQR swings it up (Part 8), and MPPI (Part 9),
PPO (Part 14) and planning in a learned model (Part 20) swing it up too; Part 22 sets the four swing-ups and
LQR's balance side by side. The inverse kinematics of Part 4 later becomes the **teacher**: a
scripted pick-and-place expert (hand-written waypoints, computed from the simulator's true state and turned into
joint commands by that inverse kinematics) generates the demonstrations the learned policies of Parts 16 to 19
are trained on. And the simple feedback controller of Part 6 stays in service **underneath** wherever a robot is
given joint targets: on the arm, its planners send them, and so do the learned policies of Parts 16 to 19
(through Part 4's inverse kinematics and the arm's joint position servos); Part 14's walker in its PD mode and
Part 21's humanoid rely on it too. The cart-pole policies and the walkers that drive their motors directly
command forces and torques themselves.
"""))

# ------------------------------------------------------------------------------------------------------ real robot
CELLS.append(md(r"""
## On a real robot

> **Loops inside loops.** A real robot runs several loops at different rates, the fast ones inside the slow
> ones. Motor drives regulate current tens of thousands of times per second; a joint controller typically runs
> at about 1 kHz; a camera delivers 30 images per second; a planner or a large learned policy may produce a new
> decision only a few times per second. The slow loop's output is the fast loop's target, exactly as `plan` fed
> `control` here.
>
> **Sensing is harder than it was here.** Joint encoders are actually excellent, far better than the 2° of
> noise used above, which was exaggerated so that it shows in a plot. The hard part is everything that has no
> sensor of its own: where the cup is, where a mobile robot is in the room, whether the gripper holds anything.
> Those must be inferred from cameras, depth sensors and force sensors, and that is the work of the estimate box.
>
> **Motors take torques, not speeds.** A speed command, as in `control` above, is what you send to an
> industrial arm's own controller or to a hobby servo. Underneath, a motor produces a torque, the arm has
> inertia and weight, and the joint speed is whatever results. Parts 5 and 6 open that box.
>
> **Stale data and stops.** The loop of quiz 1.1 is a real failure, and real robots guard against it: every
> message carries a time stamp, a watchdog stops the motors when sensor data stops arriving, and every arm has
> an emergency stop that cuts power without asking the software.
>
> **Software.** The boxes usually run as separate processes that exchange messages; ROS 2 is the common
> framework for that. Simulators such as MuJoCo, which this course uses from Part 3 on, play the part of `act`
> and `sense`: the world, and the readings it gives back.
"""))

# ------------------------------------------------------------------------------------------------------ takeaways
CELLS.append(md(r"""
## Takeaways

* A robot is a **loop**: sense → estimate → plan → control → act, repeated many times per second. Feedback is
  what makes the outcome much less sensitive to what nobody modelled: a knock is corrected, a steady push is
  cut down to a small leftover error.
* The boxes are separate pieces of code, but not independent: noise in sensing, delay in estimating and lag in
  control all show up in the motion.
* A **configuration** $q$ fixes the position of every point of the robot. The number of **degrees of freedom**
  is how many numbers that takes: 2 for our arm, 6 for a free rigid body, 7 for the Panda. Count them as
  freedoms of the parts minus what the joints remove.
* **Task space** is where the job and the obstacles are; **configuration space** is where the robot is a point.
  For joints that turn all the way round it wraps, so wrap differences of angles.
* An obstacle in task space becomes a region of configuration space whose shape depends on the robot. Avoiding
  the obstacle means steering a point round that region.

**Next: Part 2, rotations and rigid transforms.** Everything here happened in a plane, measured from the arm's
own base, with two lines of trigonometry as the model. A real arm works in three dimensions, its camera reports
what it sees in the camera's own coordinates, and "where is the cup" has a different answer for every sensor
you ask. Before any box of the loop can be built for a real robot, we need a way to say where things are and how
they are turned, and to move those numbers from one point of view to another. That is the first piece of the
model in the middle of the loop.
"""))
