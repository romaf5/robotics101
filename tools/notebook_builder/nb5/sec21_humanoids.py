"""Part 21 · Humanoids and whole-body control.  A floating base pushed only through its feet; balance as the linear
inverted pendulum, the zero-moment point and the capture point; walking by preview control; the Unitree G1 standing
and pushed; whole-body control as prioritised tasks; and the two rates of a modern humanoid."""
from common import md, code, src, video, quiz_cells, exercise_cells

PART = 21
CELLS = []

# ------------------------------------------------------------------------------------------------------ header
CELLS.append(md(r"""
---
# Part 21 · Humanoids and whole-body control

The Panda arm of Parts 4 to 7 and 16 to 19 is bolted to a table, and the table takes whatever force the arm puts on
it. Part 14's walker had legs, but it lived in a plane and learned to walk by trial and error, with nothing telling it
why a step works. A humanoid is a whole body standing on two small feet. It falls over unless something keeps it up, every
second, and the only thing it can push on is the floor. This Part builds the ideas that every humanoid controller,
classical or learned, rests on, and tries them on a model of a real robot: Unitree's G1, 1.3 m tall and 33 kg.

**What you build**

* The G1 in MuJoCo: its 35 degrees of freedom and 29 motors, and an experiment showing that no motor can move its
  centre of mass: only the floor can.
* Balance in one equation: the linear inverted pendulum, the zero-moment point, and the capture point, which says
  after a push whether the robot can stop or must step, and where.
* Walking as a plan for the zero-moment point: footsteps, and a preview controller that moves the body before the
  feet ask for it.
* The G1 standing on joint PD control and being pushed: the largest push it survives, the capture point's bound, and
  why they differ.
* Whole-body control: feet, balance and hands as tasks with priorities, solved with Part 7's null-space projector,
  and the quadratic programme that real controllers solve instead.
* The two rates of a modern humanoid: a slow model that understands the scene, and a fast controller that keeps the
  robot upright, with the arithmetic of why the split is needed.

**Notation.** World axes: $x$ forward (the way the robot faces), $y$ to its left, $z$ up, with the origin on the floor
between its feet. The centre of mass (COM) is at $(x, y, z)$, kept at the height $z_c$ in the models of 21.2 and 21.3;
$p$ is the zero-moment point (ZMP), a point on the floor defined in 21.1; $g = 9.81$ m/s². Each horizontal axis obeys
the same equations, so they are written for $x$. A push is measured by its **impulse** $J$ in N·s: a force of $F$
newtons held for 0.1 s gives $J = 0.1\,F$, and changes the robot's momentum by $J$.
"""))

CELLS.append(video(21))

# ------------------------------------------------------------------------------------------------------ 21.1
CELLS.append(md(r"""
## 21.1 Why legs are hard

The model is the G1 from MuJoCo Menagerie (BSD licence, in `assets/unitree_g1/`). `load_g1` turns its 29 position
servos into plain torque motors, so that `data.ctrl` is a joint torque in N·m, as in Parts 6 and 7, and adds a camera
`track` that follows the robot from its right-hand side. `g1_info` reads the robot's facts off the model; nothing in
it is typed in. Every experiment below starts from fresh simulator data (`g1_fresh`), so that no cell continues a
simulation that another cell left behind.
"""))

CELLS.append(code(r"""
from r101.robots import load_g1, g1_info
from r101.walking import stand, support_polygon, support_margin, stance_feet

start = time.time()
g1_model = load_g1()[0]                  # load_g1 returns (model, data); each experiment makes its own data
print(f"G1 loaded in {time.time() - start:.1f} s")

def g1_fresh():
    '''New simulator data for the G1: standing in its keyframe pose, at rest, motors off.'''
    data = mujoco.MjData(g1_model)
    mujoco.mj_resetDataKeyframe(g1_model, data, g1_model.key("stand").id)
    data.ctrl[:] = 0                     # the keyframe stores targets for the original servos, not torques
    mujoco.mj_forward(g1_model, data)
    return data

G1_FACTS = g1_info(g1_model)
print(G1_FACTS)
"""))

CELLS.append(md(r"""
The Panda's state was its seven joint angles: its base never moved. A humanoid's base, the pelvis, is attached to
nothing. MuJoCo describes it with a **free joint**: three numbers for where the pelvis is and four for how it is
turned (a unit quaternion, $w$ first, as in Part 2), so seven entries of `qpos`, and six velocities (three linear, three
angular) in `qvel`. On top of it sit 29 hinges, each with a motor.
"""))

CELLS.append(code(r"""
n_free = int(np.sum(g1_model.jnt_type == mujoco.mjtJoint.mjJNT_FREE))
print(f"joints: {g1_model.njnt} = {n_free} free joint (the pelvis) + {g1_model.njnt - n_free} hinges")
print(f"qpos: {g1_model.nq} numbers = 7 for the free joint (position, quaternion) + {g1_model.nq - 7} hinge angles")
print(f"qvel: {g1_model.nv} numbers = 6 for the free joint + {g1_model.nv - 6} hinge rates, so {g1_model.nv} degrees of freedom")
print(f"motors: {g1_model.nu}; the {g1_model.nv - g1_model.nu} degrees of freedom of the pelvis have none")
print(f"mass {G1_FACTS['mass']:.1f} kg, height {G1_FACTS['height']:.2f} m, "
      f"centre of mass {G1_FACTS['com_height']:.2f} m above the floor, soles {G1_FACTS['foot_length']:.2f} m long")

data = g1_fresh()
front = mujoco.MjvCamera()
front.lookat[:], front.distance, front.azimuth, front.elevation = [0.0, 0.0, 0.68], 2.7, 215, -12
fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.7))
for ax, image, title in zip(axes, [render(g1_model, data, "track"), render(g1_model, data, front)],
                            ["camera 'track': its right side, facing +x (right)", "from the front, on its left"]):
    ax.imshow(image); ax.axis("off"); ax.set_title(title, fontsize=10)
plt.tight_layout(); plt.show()
"""))

CELLS.append(md(r"""
**What to notice.** Thirty-five degrees of freedom and twenty-nine motors: six degrees of freedom, the position and
orientation of the whole body in the room, have no motor at all. A machine with fewer motors than degrees of freedom
is called underactuated. Part 5's cart-pole was one (no motor on the pole); every legged robot is one too.

So how does a humanoid move its body at all? Newton's law for the robot as a whole, with $m$ its total mass and
$\ddot c$ the acceleration of its COM:

$$m\,\ddot c = m\,\vec g + \sum_i \vec f_i ,$$

where the $\vec f_i$ are the forces the floor puts on the feet. Joint torques do not appear: each motor pushes on the
two bodies it joins equally and in opposite directions, so its forces cancel in the sum. **Motors move the limbs
relative to each other; only the floor can move the centre of mass.** An experiment: swing both legs forward (hips
forward, knees bent) and back again, over 0.4 s, with Part 6's joint PD, once with the robot 2 m up in the air and
once standing on the floor.
"""))

CELLS.append(code(r"""
def g1_swing_legs(lift):
    '''Swing both hips forward (0.8 rad) and bend both knees (0.8 rad) and back, over 0.4 s, with joint PD, starting
    `lift` metres above the standing pose. Returns the pelvis's and the COM's displacement at every step, and the
    largest number of contacts seen.'''
    data = g1_fresh()
    data.qpos[2] += lift
    mujoco.mj_forward(g1_model, data)
    joints = g1_model.actuator_trnid[:, 0]                       # motor i drives joint joints[i]
    qadr, vadr = g1_model.jnt_qposadr[joints], g1_model.jnt_dofadr[joints]
    pelvis_id = g1_model.body("pelvis").id
    q0, pelvis0, com0 = data.qpos[qadr].copy(), data.xpos[pelvis_id].copy(), data.subtree_com[pelvis_id].copy()
    swing = np.r_[np.tile([-1.0, 0, 0, 1.0, 0, 0], 2), np.zeros(17)]   # hip pitch forward, knee bent; arms still
    pelvis, com, contacts = [], [], 0
    while data.time < 0.4 - 1e-9:
        target = q0 + 0.8 * np.sin(np.pi * data.time / 0.4) * swing
        torque = 300.0 * (target - data.qpos[qadr]) - 5.0 * data.qvel[vadr]
        data.ctrl[:] = np.clip(torque, *g1_model.actuator_ctrlrange.T)
        mujoco.mj_step(g1_model, data)
        pelvis.append(data.xpos[pelvis_id] - pelvis0); com.append(data.subtree_com[pelvis_id] - com0)
        contacts = max(contacts, data.ncon)
    return np.array(pelvis), np.array(com), contacts

for lift, where in [(2.0, "in the air"), (0.0, "on the floor")]:
    pelvis, com, contacts = g1_swing_legs(lift)
    print(f"{where:12s}: contacts {contacts}; along x the pelvis moved between {1000 * pelvis[:, 0].min():+6.1f} and "
          f"{1000 * pelvis[:, 0].max():+5.1f} mm, the COM between {1000 * com[:, 0].min():+6.2f} and {1000 * com[:, 0].max():+6.2f} mm")
    if lift > 0:
        print(f"{'':12s}  the COM dropped {-com[-1, 2]:.3f} m in 0.4 s; a stone dropped from rest falls ½ g t² = "
              f"{0.5 * 9.81 * 0.4**2:.3f} m")
"""))

CELLS.append(md(r"""
**What to notice.** In the air the pelvis moves by centimetres (the legs swing forward, so the pelvis goes back), yet
the COM moves by a few hundredths of a millimetre, and drops like a stone (the few millimetres between the two printed
drops come from the simulator's 2 ms time step). No contact, no way to move the COM. On the floor the same leg motion
moves the COM by about ten centimetres: the feet pushed on the floor and the floor pushed back.

Where does the floor push? A foot touches the floor at several points (the G1's soles have four small contact
spheres each), and the floor pushes up at each. Their total acts at one point on the floor, the **centre of
pressure**: the average of the contact points weighted by the vertical forces. On flat ground this point is the
**zero-moment point (ZMP)**, the name used in legged robotics since Vukobratović's work in the late 1960s (his 2004
review with Borovac is called "Zero-moment point: thirty five years of its life"). The floor can only push, never
pull, so all these forces are $\ge 0$ and their weighted average lies inside the **support polygon**: the smallest
convex shape around every point of the soles touching the floor. Let the robot settle on its feet for a second and
look.
"""))

CELLS.append(code(r"""
data = g1_fresh()
stand(g1_model, data, 1.0, 300.0, 5.0)              # 1 s of joint PD holding the pose (21.4 shows how)
mujoco.mj_forward(g1_model, data)                   # the contact forces of the state it ended in
points, forces, radius, f6 = [], [], [], np.zeros(6)
for i in range(data.ncon):
    contact = data.contact[i]
    mujoco.mj_contactForce(g1_model, data, i, f6)                 # in the contact's own frame, normal first
    forces.append(contact.frame.reshape(3, 3).T @ f6[:3])         # in world axes: the floor's push on the sole
    points.append(contact.pos[:2].copy())
    radius.append(g1_model.geom_size[contact.geom2, 0])           # geom2: the sole's contact sphere (geom1: the floor)
points, forces = np.array(points), np.array(forces)
cop = forces[:, 2] @ points / forces[:, 2].sum()                  # centre of pressure: force-weighted average
com_now = data.subtree_com[1, :2]
print(f"{len(points)} contact points; vertical forces (N):", forces[:, 2].round(1))
print(f"total force from the floor {forces.sum(0).round(2) + 0.0} N; the robot's weight m g = {9.81 * G1_FACTS['mass']:.2f} N")
print(f"centre of pressure (the ZMP): x = {100 * cop[0]:+.2f} cm, y = {100 * cop[1]:+.2f} cm;"
      f"  COM above x = {100 * com_now[0]:+.2f} cm, y = {100 * com_now[1]:+.2f} cm")

# Each sole as a rectangle around its four spheres, kept for the rest of the Part
left, r = points[:, 1] > 0, max(radius)
G1_FOOT = (np.ptp(points[left, 0]) + 2 * r, np.ptp(points[left, 1]) + 2 * r)          # (length, width) in m
G1_FEET_XY = np.array([points[left].mean(0), points[~left].mean(0)])                 # centres: left sole, right sole
com_key = g1_fresh().subtree_com[1, 0]                                              # COM's x in the keyframe
G1_TOE_AHEAD, G1_HEEL_BEHIND = points[:, 0].max() + r - com_key, com_key - (points[:, 0].min() - r)
print(f"each sole: {100 * G1_FOOT[0]:.0f} × {100 * G1_FOOT[1]:.0f} cm; toes {100 * G1_TOE_AHEAD:.1f} cm ahead of the COM "
      f"(g1_info says {100 * G1_FACTS['com_to_toe']:.1f}), heels {100 * G1_HEEL_BEHIND:.1f} cm behind it")

fig, ax = plt.subplots(figsize=(5.6, 4.4))
hull = support_polygon(G1_FEET_XY, G1_FOOT)
ax.fill(*np.vstack([hull, hull[:1]]).T, color=GRID, label="support polygon")
for centre in G1_FEET_XY:
    corners = centre + np.array(G1_FOOT) / 2 * np.array([[1, 1], [-1, 1], [-1, -1], [1, -1], [1, 1]])
    ax.plot(*corners.T, color=INK2, lw=1)
ax.scatter(*points.T, s=3 * forces[:, 2], color=MUTED, label="contact points (area ∝ force)")
ax.plot(*cop, "x", color=PALETTE[1], ms=11, mew=2.5, label="centre of pressure = ZMP")
ax.plot(*com_now, "o", mfc="none", color=PALETTE[0], ms=13, mew=2, label="COM, seen from above")
ax.set_aspect("equal"); ax.set_xlim(-0.12, 0.2)
finish(ax, "Standing still, seen from above", "x, forward (m)", "y, left (m)", legend=False)
ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0))
plt.show()
"""))

CELLS.append(md(r"""
**What to notice**

* The floor's forces add up to the robot's weight (the printed total against $m g$): standing still, the floor carries
  the whole robot and nothing else pushes on it.
* The heel spheres carry about twice what the toe spheres do, because the COM is much nearer the heels than the toes.
  The weighted average of the contact points, the ZMP, sits right under the COM (the two printed positions agree to
  within about a tenth of a millimetre). For a robot standing still that has to be so: if the floor's push and gravity
  did not act along the same vertical line, they would turn the robot.
* The support polygon is the grey region: both soles and the floor between them. The toes reach about 12 cm ahead of
  the COM, the heels about 6 cm behind it. These two numbers return in 21.4: they decide how hard a push the G1 can
  take without stepping.

Standing still, ZMP and COM coincide. The next section is about what happens when they do not.
"""))

# ------------------------------------------------------------------------------------------------------ 21.2
CELLS.append(md(r"""
## 21.2 Balance in one equation

Thirty-five degrees of freedom are too many to think with. The classical model of balance keeps only the one number
that decides whether the robot falls: where its COM is relative to the ZMP. Make three simplifications. All the mass is
at the COM; the legs are massless struts from the COM to the ZMP; and the COM stays at a constant height $z_c$. Then the
only forces on the body are gravity, down through the COM, and the floor's push, up along a strut from the ZMP. For the
COM to keep its height the vertical part of that push must be $m g$; a strut pushes along itself, and this one runs
$x - p$ forward for every $z_c$ up, so the horizontal part is $m g\,(x - p)/z_c$. Newton gives the **linear inverted
pendulum** (LIPM):

$$\ddot x = \frac{g}{z_c}\,(x - p) = \omega^2 (x - p), \qquad \omega = \sqrt{g / z_c}.$$

Read it as: **the COM accelerates away from the ZMP, the harder the further it is from it.** A pendulum hanging down
returns to its rest point; this one, standing on its pivot, runs away from it. It is the instability of Part 8's
cart-pole near upright in its simplest form, with the ZMP, the foot of the pendulum, in the part of the cart. For a
constant $p$ it has a closed-form solution, written for both position and velocity in `lipm_exact`:

$$x(t) = p + (x_0 - p)\cosh \omega t + \frac{\dot x_0}{\omega}\sinh \omega t .$$

$\omega$ is set by the height of the COM alone: a tall robot falls more slowly, which is why it is easier to balance a
broom on your hand than a pencil.
"""))

CELLS.append(src("walking", "lipm_exact", "capture_point"))

CELLS.append(code(r"""
G1_ZC = G1_FACTS["com_height"]                      # the G1's COM height, m
G1_OMEGA = np.sqrt(9.81 / G1_ZC)                    # 1/s
print(f"z_c = {G1_ZC:.3f} m, ω = √(g / z_c) = {G1_OMEGA:.2f} 1/s, time constant 1/ω = {1 / G1_OMEGA:.3f} s")

t = np.linspace(0, 1.25, 251)
fig, ax = plt.subplots(figsize=(7.5, 3.2))
for k, offset in enumerate([0.005, 0.01, 0.02, 0.04]):
    x, _ = lipm_exact(offset, 0.0, 0.0, G1_ZC, t)    # at rest, `offset` metres ahead of a ZMP held at x = 0
    ax.plot(t, 100 * x, color=PALETTE[k], label=f"starts {100 * offset:g} cm ahead")
    print(f"starting {100 * offset:3.1f} cm ahead of the ZMP: 20 cm ahead after {np.arccosh(0.2 / offset) / G1_OMEGA:.2f} s")
ax.set_ylim(0, 25)
finish(ax, "A G1-sized pendulum, at rest, ahead of a fixed ZMP", "time (s)", "COM ahead of the ZMP (cm)")
plt.show()
"""))

CELLS.append(md(r"""
**What to notice.** Every halving of the starting offset buys the same extra time, about 0.18 s ($\ln 2 / \omega$):
the motion is exponential. A COM one centimetre ahead of the ZMP is 20 cm ahead within a second. Balancing therefore
cannot wait: whatever keeps a humanoid up must act within a fraction of $1/\omega$, about a quarter of a second here
(21.7 does this arithmetic for real controllers).

**The capture point.** Split the motion into the part that runs away and the part that settles. Define

$$\xi = x + \frac{\dot x}{\omega} .$$

Differentiate and use the LIPM: $\dot \xi = \dot x + \ddot x / \omega = \dot x + \omega (x - p) = \omega(\xi - p)$. So
$\xi$ alone carries the instability: it runs away from the ZMP exponentially, while $x$ itself just follows $\xi$
($\dot x = \omega(\xi - x)$, a stable first-order lag). Put the ZMP **on** $\xi$ and $\xi$ stands still, and the COM
glides to rest above it. Put the ZMP anywhere else and $\xi$ runs away from it. That is why $\xi$ is called the
**capture point** (Pratt, Carff, Drakunov and Goswami, 2006): it is where the ZMP must be, or, if that point is
outside the feet, where a foot must be put, for the robot to come to a stop. A push that gives the COM a speed $v$
moves the capture point by $v / \omega$, instantly.

Try it on the G1's numbers. The ankles can move the ZMP at most to the tip of the toes, `G1_TOE_AHEAD` in front of
the COM. Push the robot forward so that its capture point lands at 0.8, 1.0 and 1.2 times that distance, and let the
ankles do their best: the ZMP jumps to the toes at the instant of the push and stays there.
"""))

CELLS.append(code(r"""
t = np.linspace(0, 2.0, 401)
fig, ax = plt.subplots(figsize=(7.5, 3.2))
for k, ratio in enumerate([0.8, 1.0, 1.2]):
    v0 = ratio * G1_TOE_AHEAD * G1_OMEGA              # the push's speed: puts the capture point at ratio × toes
    x, v = lipm_exact(0.0, v0, G1_TOE_AHEAD, G1_ZC, t)  # COM starts at 0; the ZMP at the toes from the start
    xi = capture_point(0.0, v0, G1_ZC)
    ax.plot(t, 100 * x, color=PALETTE[k], label=f"capture point at {ratio:g} × the toes")
    if x.max() > G1_TOE_AHEAD + 1e-4:
        outcome = f"passes over the toes at t = {t[np.argmax(x > G1_TOE_AHEAD)]:.2f} s and keeps going"
    elif v[-1] < -1e-3:
        outcome = f"stops {100 * x.max():.1f} cm ahead at t = {t[np.argmax(x)]:.2f} s, short of the toes, and falls back"
    else:
        outcome = f"glides to rest above the toes ({100 * x[-1]:.2f} cm after 2 s, moving {abs(v[-1]):.4f} m/s)"
    print(f"push speed {v0:.3f} m/s, capture point {100 * xi:5.2f} cm ahead (toes at {100 * G1_TOE_AHEAD:.2f} cm): the COM {outcome}")
ax.axhline(100 * G1_TOE_AHEAD, color=MUTED, ls="--", lw=1, label="tip of the toes")
ax.set_ylim(-10, 30)
finish(ax, "After a push forward: the ZMP held at the toes", "time (s)", "COM ahead of where it started (cm)")
ax.legend(loc="upper left")
plt.show()
"""))

CELLS.append(md(r"""
**What to notice.** With the capture point behind the toes, the COM stops short of them and then falls back (the
ZMP is still at the toes, now ahead of it; a real controller would bring the ZMP back as the COM slows). With the
capture point exactly at the toes, the COM glides to rest above them. With it beyond the toes, the COM passes over
them and runs away: nothing the ankles can do stops it, and the robot has to step. The whole decision was made at
the instant of the push, by comparing one number, $x + \dot x/\omega$, with the length of the foot.
"""))

CELLS += quiz_cells("21.1",
    "A humanoid whose centre of mass is 0.9 m above the floor (ω = 3.3 per second) stands still. A push from its "
    "left gives its centre of mass a speed of 0.4 m/s towards its right. The outer edge of its right sole is 0.08 m "
    "to the right of the centre of mass. What does the capture point tell you?",
    ["It lies 0.12 m to the right, past the sole: the ankles cannot stop the body, so it must step right, at least "
     "that far",
     "It lies 0.12 m to the right, yet the body still stops on its foot if the ZMP moves to the sole's outer edge "
     "at once",
     "It lies 0.12 m to the left, on the side the push came from, so the robot should step to its left to catch "
     "itself",
     "It lies 0.04 m to the right (the speed over ω squared), inside the sole, so leaning on the sole's outer edge "
     "stops the robot"], "A",
    "The capture point is ξ = x + ẋ/ω: the push moves it by 0.4 / 3.3 = 0.12 m in the direction of the velocity, to "
    "the right. Its motion is ξ̇ = ω (ξ − p), and the ZMP p can go no further right than the sole's edge, 0.08 m: "
    "ξ − p stays positive and ξ runs away, so no ankle torque can stop the body. The robot has to put a foot down "
    "so that the new sole covers the capture point, and because ξ keeps moving away while the leg swings, the step "
    "must reach beyond 0.12 m, the further the later the foot lands. Moving the ZMP to the edge is the best the "
    "ankles can do, and it is not enough: that is the curve that ran away in the plot above. The capture point "
    "lies on the side the body is moving to, not the side the push came from. And ẋ/ω² is not a distance at all "
    "(its unit is metre-seconds); the capture point adds ẋ/ω.", shuffle=3)

CELLS.append(md(r"""
**The ZMP from the motion.** Read the LIPM the other way round:

$$p = x - \frac{z_c}{g}\,\ddot x .$$

Given how the COM moves, this says where the floor must be pushing. That is how a planner checks a motion before a
robot tries it, and how 21.3 plans a walk: the ZMP is an *output* of the body's motion, and a motion is feasible only
if that output stays inside the support polygon. Kajita and colleagues (2003) drew it as a cart running on a table
whose single leg is the ZMP: accelerate the cart forward and the table's pressure point moves back. Write the check
yourself, for a motion that is known only by samples of its position, as it comes out of a simulator's log or a
motion-capture system.
"""))

CELLS += exercise_cells("21.1",
    r"""
### Exercise 21.1 · Where the floor must push

Implement `zmp_from_com(com, dt, z_c, g=9.81)`. `com` is an array `(T, 2)` of the COM's horizontal position $(x, y)$
in metres, sampled every `dt` seconds; `z_c` is the COM's height. Return the ZMP $(p_x, p_y)$ of the linear inverted
pendulum at the samples that have a neighbour on both sides, an array `(T - 2, 2)`: row `k` of your result belongs to
sample `k + 1` of `com`.

The model needs the COM's acceleration, which you do not have; estimate it from the positions.
""",
    r"""
def zmp_from_com(com, dt, z_c, g=9.81):
    # YOUR CODE HERE
    raise NotImplementedError
""",
    r"""
def _tests(fn):
    z_c, dt, g = 0.7, 0.005, 9.81
    still = np.tile([0.03, -0.02], (40, 1))
    got = fn(still, dt, z_c)
    assert got is not None, "return the ZMP, an array (T - 2, 2)"
    got = np.asarray(got, dtype=float)
    assert got.shape != still.shape, (
        "one ZMP per sample that has a neighbour on each side: the acceleration at sample k needs samples k - 1 and "
        "k + 1, so the first and the last sample have none (return T - 2 rows)")
    assert got.shape == (38, 2), f"return an array (T - 2, 2), here (38, 2); got shape {got.shape}"
    assert np.allclose(got, still[1:-1], atol=1e-9), "a COM standing still has its ZMP right under it"

    t = dt * np.arange(60)[:, None]
    gliding = np.array([0.1, -0.05]) + np.array([0.4, 0.25]) * t            # constant velocity, no acceleration
    got = np.asarray(fn(gliding, dt, z_c), dtype=float)
    for shifted, where in [(gliding[:-2], "k - 1"), (gliding[2:], "k + 1")]:
        if got.shape == shifted.shape and np.allclose(got, shifted, atol=1e-7):
            raise AssertionError(f"you paired the acceleration centred on sample k with the position of sample "
                                 f"{where}: use com[1:-1], the positions the second differences are centred on")
    assert np.allclose(got, gliding[1:-1], atol=1e-7), (
        "a COM moving at constant velocity has its ZMP right under it: the ZMP depends on the acceleration, not on "
        "the velocity")

    # a COM falling away from a fixed ZMP p (21.2's pendulum; a different p, start and speed on each axis)
    p, x0, v0 = np.array([0.04, -0.03]), np.array([0.07, -0.015]), np.array([-0.05, 0.12])
    x, _ = lipm_exact(x0, v0, p, z_c, t)                                    # (60, 2)
    got = np.asarray(fn(x, dt, z_c), dtype=float)
    acc = (x[2:] - 2 * x[1:-1] + x[:-2]) / dt**2                            # the acceleration, estimated
    if np.allclose(got, x[1:-1], atol=1e-5):
        raise AssertionError("your ZMP is (almost) the COM itself: the acceleration term is missing or far too small "
                             "(x[k+1] - 2 x[k] + x[k-1] is the acceleration times dt²: divide it by dt²)")
    if np.allclose(got, x[1:-1] + z_c / g * acc, atol=2e-4):
        raise AssertionError("sign: a COM accelerating forward has its ZMP behind it, p = x - (z_c / g) a")
    if np.allclose(got, x[1:-1] - g / z_c * acc, atol=2e-4):
        raise AssertionError("the factor is z_c / g (seconds squared), not g / z_c")
    if np.allclose(got[1:-1], p, atol=2e-4) and not np.allclose(got, p, atol=2e-4):
        raise AssertionError("right everywhere except your first or last row: estimate the acceleration there "
                             "from one neighbour on each side, not with a one-sided difference (np.gradient uses "
                             "one at the ends of an array)")
    assert np.allclose(got, p, atol=2e-4), (
        "a COM falling away from a fixed ZMP p should give back p at every sample (here p = [0.04, -0.03]); "
        f"your largest error is {np.abs(got - p).max():.4f} m")
""",
    r"""
def zmp_from_com(com, dt, z_c, g=9.81):
    com = np.asarray(com, dtype=float)
    acc = (com[2:] - 2 * com[1:-1] + com[:-2]) / dt**2      # central second difference: the acceleration at 1 .. T-2
    return com[1:-1] - z_c / g * acc                        # p = x - (z_c / g) ẍ, on each axis
""", "zmp_from_com")

# ------------------------------------------------------------------------------------------------------ 21.3
CELLS.append(md(r"""
## 21.3 Walking as a plan for the zero-moment point

Walking is balance with a support polygon that moves. While one foot swings, the robot stands on the other, and the
ZMP must stay inside that one sole; during **double support**, when both feet are down, it can slide from the old foot
to the new one. So a walk can be planned backwards, from the feet:

1. Choose the footsteps. `footsteps(n, step_length, step_width)` puts step $k$ at $x = k \cdot$ `step_length`, on the
   left ($+y$) for even $k$ and on the right for odd $k$.
2. Choose where the ZMP should be at every instant: over each stance foot while the other swings, sliding to the next
   foot during double support. `zmp_reference` builds that plan. It begins with the robot standing (`start` = 1.6 s)
   on the **first two footprints**, its weight between them: the left foot at $x = 0$ and the right foot already one
   step length ahead, a staggered stance, as if it had just taken a step. Then it moves the ZMP onto the left foot
   and the walk begins.
3. Find a motion of the COM whose ZMP, $x - (z_c/g)\ddot x$, follows that plan.
"""))

CELLS.append(src("walking", "footsteps", "zmp_reference"))

CELLS.append(md(r"""
Step 3 is a control problem, and an unusual one: the ZMP is the output, and the COM has to move *before* the ZMP does.
To put the ZMP over the left foot, the COM must first accelerate towards that foot, and by $p = x - (z_c/g)\ddot x$ an
acceleration to the left pushes the ZMP to the *right* first. Kajita and colleagues (2003) solved it as **preview
control**: LQR with knowledge of the reference ahead.

* State and input: $s = [x, \dot x, \ddot x]$, with the **jerk** $u = \dddot x$ held constant over each step $dt$ as
  input. Then $s_{k+1} = A s_k + B u_k$ exactly, and $p_k = C s_k$ with $C = [1, 0, -z_c/g]$ (`lipm_matrices`).
* Cost: $\sum_k Q_e (p_k - p^\text{ref}_k)^2 + R\,\Delta u_k^2$, ZMP tracking error against changes of the jerk.
* Solve it with Part 8's `lqr_infinite` on a slightly enlarged state (the summed tracking error is added, which gives
  integral action). The future reference changes enter as a disturbance known in advance, and the optimal input
  picks up a feed-forward term:

$$u_k = -K_i \sum_{i \le k} e_i \;-\; K_x\, s_k \;-\; \sum_{j=1}^{N} G_p(j)\; p^\text{ref}_{k+j}.$$

The last sum is the preview: $N$ = 160 steps of 0.01 s, so the controller reads the plan 1.6 s ahead. The derivation
and every sign are written out at the top of `r101/walking.py`.
"""))

CELLS.append(src("walking", "lipm_matrices", "preview_gains", "preview_control"))

CELLS.append(code(r"""
HUM_DT = 0.01                                        # s, the planner's time step
A, B, C = lipm_matrices(G1_ZC, HUM_DT)
Ki, Kx, Gp = preview_gains(A, B, C, 1.0, 1e-6, 160)
print(f"Ki = {Ki:.1f}, Kx = {Kx.round(1)}")
ahead = HUM_DT * np.arange(1, 161)
print(f"the preview gain is largest {ahead[np.argmin(Gp)]:.2f} s ahead and falls below 1% of that after "
      f"{ahead[np.argmax(np.abs(Gp) < 0.01 * np.abs(Gp).max())]:.2f} s")

step_ref = np.where(HUM_DT * np.arange(600) >= 3.0, 0.10, 0.0)   # the ZMP should jump 10 cm forward at t = 3 s
step = preview_control(step_ref, G1_ZC, HUM_DT)
t = HUM_DT * np.arange(600)
moved = t[np.argmax(np.abs(step["com"][:, 0]) > 1e-3)]
print(f"step test: the COM has moved 1 mm by t = {moved:.2f} s; the ZMP first goes {1000 * -step['zmp'].min():.1f} mm "
      f"the wrong way (at t = {t[np.argmin(step['zmp'])]:.2f} s); one second after the step its error is "
      f"{abs(step['zmp'][400] - 0.10):.1e} m")

fig, (a, b) = plt.subplots(1, 2, figsize=(11, 3.2))
a.plot(ahead, -Gp, color=PALETTE[6])
finish(a, "How much the plan j steps ahead counts (−Gp)", "seconds ahead", "gain (1/s³)")
b.plot(t, 100 * step_ref, color=MUTED, ls="--", lw=1.5, label="ZMP plan")
b.plot(t, 100 * step["zmp"], color=PALETTE[1], label="ZMP")
b.plot(t, 100 * step["com"][:, 0], color=PALETTE[0], label="COM")
b.axvline(3.0, color=GRID, lw=1)
finish(b, "Preview control of a 10 cm step", "time (s)", "position (cm)")
plt.tight_layout(); plt.show()
"""))

CELLS.append(md(r"""
**What to notice**

* **The controller acts on what is coming.** The preview gain weighs the plan a few hundredths of a second ahead the
  most and still counts it more than a second ahead (left). In the step test the COM starts moving more than a second
  before the ZMP is asked to move (the printed time against the step at $t = 3$ s): it leans into the step early, so
  that when the time comes it can be pushed forward instead of having to be pushed from behind.
* **The ZMP first goes the wrong way**, by a few millimetres, before it jumps forward. To speed the COM up, the floor
  has to push it from behind, so the pressure point first moves backwards. A system whose output first moves against
  the command is called non-minimum-phase; you cannot avoid this dip, only plan for it, which is why a controller
  without preview (one that sees the step only when it happens) does much worse.
* After the step, the ZMP settles on the new value with an error of order $10^{-8}$ m: the integral term removes what
  remains.

Now a whole walk: ten steps of 0.2 m, feet 0.2 m apart, 0.8 s per step of which 0.2 s in double support, with the
G1's COM height and the G1's soles. Each horizontal axis is planned on its own, with the same controller.
"""))

CELLS.append(code(r"""
walk_steps = footsteps(10, 0.2, 0.2)
walk_ref = zmp_reference(walk_steps, 0.8, 0.2, HUM_DT)                        # (T, 2): starts standing for 1.6 s
walk = [preview_control(walk_ref[:, axis], G1_ZC, HUM_DT) for axis in (0, 1)]
walk_com = np.stack([w["com"][:, 0] for w in walk], axis=1)                   # (T, 2) COM positions
walk_zmp = np.stack([w["zmp"] for w in walk], axis=1)                         # (T, 2) realised ZMP
t = HUM_DT * np.arange(len(walk_ref))
margin = np.array([support_margin(walk_zmp[k], support_polygon(stance_feet(walk_steps, 0.8, 0.2, t[k]), G1_FOOT))
                   for k in range(len(t))])                                   # > 0: inside the feet on the ground
error = np.abs(walk_zmp - walk_ref).max(0)
middle = (t > 1.6 + 2 * 0.8) & (t < 1.6 + 8 * 0.8)                           # steps 2 to 7: the steady walk
print(f"{len(walk_steps)} steps, {t[-1]:.1f} s; largest ZMP error {100 * error[0]:.2f} cm along x, {100 * error[1]:.2f} cm along y")
print(f"the realised ZMP stays inside the feet on the ground, with at least {100 * margin.min():.1f} cm to spare "
      f"(closest at t = {t[np.argmin(margin)]:.2f} s), on {100 * G1_FOOT[0]:.0f} × {100 * G1_FOOT[1]:.0f} cm soles")
print(f"while the feet are {100 * np.ptp(walk_steps[:, 1]):.0f} cm apart, the COM sways only ±{100 * np.abs(walk_com[middle, 1]).max():.1f} cm")

fig, (a, b) = plt.subplots(2, 1, figsize=(10, 6.2))
for k, foot in enumerate(walk_steps):
    corners = foot + np.array(G1_FOOT) / 2 * np.array([[1, 1], [-1, 1], [-1, -1], [1, -1], [1, 1]])
    a.fill(*corners.T, color=GRID, label="footprints" if k == 0 else None)
a.plot(*walk_ref.T, color=MUTED, ls="--", lw=1.5, label="ZMP plan")
a.plot(*walk_zmp.T, color=PALETTE[1], lw=1.5, label="ZMP, realised")
a.plot(*walk_com.T, color=PALETTE[0], label="COM")
a.set_aspect("equal")
finish(a, "Ten steps, seen from above", "x, forward (m)", "y, left (m)", legend=False)
a.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0))
b.plot(t, 100 * walk_ref[:, 1], color=MUTED, ls="--", lw=1.5, label="ZMP plan")
b.plot(t, 100 * walk_zmp[:, 1], color=PALETTE[1], lw=1.5, label="ZMP")
b.plot(t, 100 * walk_com[:, 1], color=PALETTE[0], label="COM")
b.axvspan(0, 1.6, color=GRID, alpha=0.5, lw=0, label="standing")
finish(b, "Sideways: the COM weaves between the feet", "time (s)", "y, left (cm)", legend=False)
b.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0))
plt.tight_layout(); plt.show()

try:                                                                          # your Exercise 21.1, on the walk
    from_positions = zmp_from_com(walk_com, HUM_DT, G1_ZC)
    print(f"Exercise 21.1 on this walk: the ZMP from the COM's positions alone differs from the controller's own by "
          f"at most {1000 * np.abs(from_positions - walk_zmp[1:-1]).max():.3f} mm")
except NotImplementedError:
    print("Exercise 21.1 is not done yet: once zmp_from_com works, this cell checks the walk's ZMP with it.")
"""))

CELLS.append(md(r"""
**What to notice**

* **The COM weaves, the ZMP jumps.** Seen from above, the ZMP (orange) goes from footprint to footprint, and the COM
  (blue) runs a smooth path that swings much less far to each side than the feet are apart (the printed sway against
  the distance between the feet). It never has to reach a foot: it only has to make the floor push from there.
* **It moves before the feet.** In the lower plot the COM starts towards the left foot during the standing phase,
  while the plan still says "between the feet", and at every step it turns back towards the next foot while the ZMP
  is still on the current one.
* **The plan is feasible.** The realised ZMP follows the plan to within a few millimetres and stays inside the soles
  that are on the ground at every instant, with the printed margin to spare. That margin is the robot's allowance for
  everything the model left out.
* Your `zmp_from_com` (if Exercise 21.1 is done) recovers the ZMP from the COM's positions alone to within about half
  a millimetre. It is not exact because the controller changes the jerk from one 0.01 s step to the next, which a
  second difference of positions slightly blurs.

Everything here happened in the LIPM. A real robot also has to move its legs, keep the feet flat, and make the real,
many-bodied COM do what the plan says; the next section puts the full G1 in the simulator.
"""))

CELLS += quiz_cells("21.2",
    "A planner gives a humanoid that stands on its right foot alone a centre-of-mass path whose ZMP, computed from "
    "p = x − (z_c / g) ẍ, lies 3 cm in front of that foot's toes for a tenth of a second. What happens when the robot "
    "tries to follow that path exactly?",
    ["The floor cannot push beyond the toes: the ZMP stops at the toe edge, the body slows less than planned "
     "and the foot tips up",
     "It follows the path: for a tenth of a second the ankle motor can supply the torque the path needs, whatever "
     "the floor can do",
     "It follows the path but the sole slips: a ZMP beyond the toes means the friction under the sole is too small "
     "for that path",
     "Nothing goes wrong as long as the ZMP averaged over the whole step stays inside the sole, which is what "
     "the plan has to ensure"], "A",
    "The ZMP is where the floor's push acts. The floor can only push, at points where the sole touches it, so its "
    "push can act only inside the support polygon. A planned ZMP beyond the toes asks the floor to push from where "
    "there is no foot: here, a ZMP ahead of the COM means the plan wants to slow the body hard. The best the floor "
    "can do is push at the toe edge, so the body slows less than planned and keeps going forward, and any extra "
    "ankle torque just tips the foot up about its toes. An ankle motor turns the foot against the leg; it cannot "
    "make the floor pull on the heel. Slipping is about the horizontal force against the vertical one (friction), "
    "not about where the push acts. And the constraint holds at every instant, not on average: 21.2 showed how "
    "fast a COM runs away once the ZMP cannot be where it is needed.")

# ------------------------------------------------------------------------------------------------------ 21.4
CELLS.append(md(r"""
## 21.4 Standing a real model

Now the full G1: 35 degrees of freedom, 30 bodies, contact simulated between each sole's spheres and the floor. The
simplest controller there is: Part 6's joint PD, $\tau = k_p (q^* - q) - k_d \dot q$ on all 29 joints, towards the
standing pose $q^*$ it starts in, computed in Python at every simulator step (500 times a second), clipped to each
motor's torque limit. No model, no gravity compensation, no notion of balance. `stand` runs it, optionally pushes the
torso (a constant force for 0.1 s, so that its time integral is the impulse), records the torso's height, tilt and
position, and stops if the torso drops below 60% of its starting height.
"""))

CELLS.append(src("walking", "stand"))

CELLS.append(code(r"""
for kp, kd in [(300.0, 5.0), (150.0, 3.0), (100.0, 2.0)]:
    log = stand(g1_model, g1_fresh(), 5.0, kp, kd)
    drift = 1000 * np.abs(log["xy"] - log["xy"][0]).max()
    print(f"kp = {kp:3.0f} N·m/rad, kd = {kd:.0f} N·m·s/rad: " + (f"fell at t = {log['t_fell']:.2f} s" if log["fell"] else
          f"standing after 5 s; torso tilted at most {np.degrees(log['tilt'].max()):.2f}°, moved at most {drift:.1f} mm"))
"""))

CELLS.append(md(r"""
**What to notice.** Stiff joints are enough to stand: with $k_p$ = 300 the torso barely tilts and barely moves in five
seconds. Halve the stiffness and the robot still stands, but sags several degrees and centimetres; at a third of it,
gravity bends the joints far enough that the robot falls. PD with no gravity compensation holds a pose only as well as
its springs are stiff (Part 6 met the same sag on one joint, in 6.3). The rest of this section uses
$k_p$ = 300, $k_d$ = 5.

**Pushes.** Push the torso forward. The push lands on the torso's centre of mass, which the next cell prints. Pushes of
increasing size, each followed by 5 s of watching (a push counts as survived only if the robot is still up 5 s later,
because falls can come late):
"""))

CELLS.append(code(r"""
G1_TORSO = g1_model.body("torso_link").id
print(f"the push acts {g1_fresh().xipos[G1_TORSO, 2]:.2f} m above the floor, {g1_fresh().xipos[G1_TORSO, 2] - G1_ZC:.2f} m above the robot's COM")

G1_PUSHES = [2.0, 4.0, 5.0, 5.5, 7.0, 8.5, 12.0]                       # N·s, forward
g1_push_logs = {}
for J in G1_PUSHES:
    g1_push_logs[J] = log = stand(g1_model, g1_fresh(), 5.5, 300.0, 5.0, push=(0.5, [J, 0.0, 0.0]))
    if log["fell"]:
        way = "forward" if log["xy"][-1, 0] > log["xy"][0, 0] else "backward"
        print(f"J = {J:4.1f} N·s: fell {log['t_fell'] - 0.5:.2f} s after the push, {way}")
    else:
        print(f"J = {J:4.1f} N·s: still standing 5 s later; the torso went at most {100 * (log['xy'][:, 0] - log['xy'][0, 0]).max():.1f} cm forward")

fig, ax = plt.subplots(figsize=(8, 3.2))
for k, J in enumerate([5.0, 5.5, 8.5]):
    log = g1_push_logs[J]
    ax.plot(log["t"], 100 * (log["xy"][:, 0] - log["xy"][0, 0]), color=PALETTE[k], label=f"{J:g} N·s")
ax.axvspan(0.5, 0.6, color=PALETTE[7], alpha=0.25, lw=0, label="push")
ax.set_ylim(-30, 30)
finish(ax, "Torso position after a push forward", "time (s)", "torso x (cm)", legend=False)
ax.legend(loc="lower left")
plt.show()
"""))

CELLS.append(md(r"""
**What to notice.** Small pushes are absorbed. Then something unexpected: pushes a little larger make the robot fall
*backward*, seconds after it was pushed *forward*. The plot shows how: the torso goes forward, springs back, overshoots
behind where it started, and topples over its heels. Only larger pushes topple it forward, quickly. The clip shows the
backward fall (the push lands at 0.5 s; the camera follows the robot, so watch the body, not the floor).
"""))

CELLS.append(code(r"""
G1_CLIP_FPS = scaled(10, 2)                       # frames per second of simulated time (fast mode: fewer)
log = stand(g1_model, g1_fresh(), 5.5, 300.0, 5.0, push=(0.5, [5.5, 0.0, 0.0]), record_fps=G1_CLIP_FPS)
fig, ax = plt.subplots(figsize=(4.8, 3.6))
fig.subplots_adjust(0, 0, 1, 1)
shown = ax.imshow(log["frames"][0]); ax.axis("off")
label = ax.text(8, 20, "", color="white", fontsize=11)
frames = []
for k, frame in enumerate(log["frames"]):
    shown.set_data(frame)
    label.set_text(f"t = {k / G1_CLIP_FPS:.1f} s" + ("   pushed: 5.5 N·s" if 0.5 <= k / G1_CLIP_FPS < 0.7 else ""))
    frames.append(fig_to_frame(fig))
plt.close(fig)
print(f"{len(frames)} frames; fell at t = {log['t_fell']:.2f} s")
show_video(frames, fps=G1_CLIP_FPS, width=480)
"""))

CELLS.append(md(r"""
So where exactly is the line? Bisect: halve the interval between "survived" and "fell" twelve times, forward first.
"""))

CELLS.append(code(r"""
G1_BISECT = scaled(12, 3)

def g1_largest_push(direction, kd=5.0, high=16.0):
    '''Largest impulse (N·s) along `direction` after which the G1 is still standing 5 s later, by bisection on
    [0, high]: returns (survived, fell), the bracket around the threshold.'''
    low = 0.0
    for _ in range(G1_BISECT):
        mid = (low + high) / 2
        log = stand(g1_model, g1_fresh(), 5.5, 300.0, kd, push=(0.5, mid * np.asarray(direction, dtype=float)))
        low, high = (low, mid) if log["fell"] else (mid, high)
    return low, high

start = time.time()
g1_threshold_forward = g1_largest_push([1, 0, 0])
print(f"forward : survives {g1_threshold_forward[0]:.3f} N·s, falls at {g1_threshold_forward[1]:.3f} N·s "
      f"({G1_BISECT} simulations of 5.5 s in {time.time() - start:.1f} s)")
"""))

CELLS.append(md(r"""
Then backward, and sideways (towards the robot's left):
"""))

CELLS.append(code(r"""
g1_thresholds = {"forward": g1_threshold_forward, "backward": g1_largest_push([-1, 0, 0]),
                 "sideways": g1_largest_push([0, 1, 0])}
for name in ("backward", "sideways"):
    print(f"{name:8s}: survives {g1_thresholds[name][0]:.3f} N·s, falls at {g1_thresholds[name][1]:.3f} N·s")
"""))

CELLS.append(md(r"""
**The capture point's answer.** In 21.2 the LIPM caught a push whose capture point stayed behind the toes, that is a
speed up to $\omega \cdot$ `G1_TOE_AHEAD`. A push $J$ on a robot of mass $m$ gives its COM the speed $J/m$, so the
largest push that ankles alone can catch is

$$J_\text{max} = m\,\omega\, d,$$

with $d$ the distance from the COM to the toes (forward) or to the heels (backward).
"""))

CELLS.append(code(r"""
m = G1_FACTS["mass"]
G1_CAPTURE_BOUND = {"forward": m * G1_OMEGA * G1_TOE_AHEAD, "backward": m * G1_OMEGA * G1_HEEL_BEHIND}
for name, bound in G1_CAPTURE_BOUND.items():
    measured = g1_thresholds[name][0]
    print(f"{name:8s}: capture point allows {bound:5.1f} N·s; the G1 on joint PD survives {measured:4.1f} N·s "
          f"({100 * measured / bound:.0f} % of it)")

# one rigid body pivoting on its toes, pushed at the torso: enough rotational energy to lift its COM over the toes?
data = g1_fresh()
toe_x = data.subtree_com[1, 0] + G1_TOE_AHEAD
inertia_toe = 0.0                                          # moment of inertia about the toe line (the y axis on the floor)
for b in range(1, g1_model.nbody):
    R = data.ximat[b].reshape(3, 3)
    I_world = R @ np.diag(g1_model.body_inertia[b]) @ R.T  # the body's own inertia, in world axes
    dx, dz = data.xipos[b, 0] - toe_x, data.xipos[b, 2]
    inertia_toe += g1_model.body_mass[b] * (dx**2 + dz**2) + I_world[1, 1]
lift = np.hypot(G1_TOE_AHEAD, G1_ZC) - G1_ZC               # how much the COM rises to get above the toes
J_rigid = np.sqrt(2 * inertia_toe * m * 9.81 * lift) / data.xipos[G1_TORSO, 2]
print(f"a rigid G1 pivoting on its toes (I = {inertia_toe:.1f} kg·m²), pushed at the torso: tips over above {J_rigid:.1f} N·s")
"""))

CELLS.append(md(r"""
**What to notice.** The real robot survives about a third of what the capture point allows forward, and about half
backward. The capture point is not wrong: it is an **upper bound**, for a controller that keeps both feet flat and
moves the ZMP to the edge of the sole at the instant of the push. Three things, each measured above, separate the G1
on joint PD from that ideal:

1. **The push spins the body.** It lands on the torso, a third of a metre above the robot's COM (printed above), so it
   also starts the body rotating forward, which the LIPM, a point mass, cannot represent. Treating the robot as one
   rigid body pivoting on its toes already lowers the bound (the last printed line).
2. **Joint PD holds a posture, not the COM.** It never moves the ZMP to the toes on purpose: the ankles push back
   only as far as their springs are bent, and the joints give, so the body leans further than a rigid one would. The
   forward falls in the scan began between 7 and 8.5 N·s, below the rigid-body figure.
3. **The springs bounce, and the heels are close.** Most important, as the torso plot showed: the PD joints act as
   lightly damped springs, so a push forward is followed by a swing backward, and backward the support is short (the
   heels are about half as far from the COM as the toes). The robot then falls backward, over its heels, seconds
   after the push. That is why a push of about 5.2 N·s already brings it down, and why the line is so sharp: a few
   thousandths of a N·s decide whether the rebound tips it.

If the rebound is the weak point, damping should help. Raise $k_d$ from 5 to 20 on the legs and the waist (the first
15 motors) and measure the forward threshold again:
"""))

CELLS.append(code(r"""
kd_damped = np.where(np.arange(g1_model.nu) < 15, 20.0, 5.0)             # legs and waist 20, arms 5
damped = g1_largest_push([1, 0, 0], kd=kd_damped)
print(f"forward, legs and waist damped (kd = 20): survives {damped[0]:.3f} N·s, falls at {damped[1]:.3f} N·s "
      f"(with kd = 5: {g1_thresholds['forward'][0]:.3f})")
"""))

CELLS.append(md(r"""
**What to notice.** More damping in the legs raises the forward threshold by about 70 % (the two printed values),
most of the way to the rigid-body figure. None of this needed a better model of balance; it needed a better spring.
A controller that *uses* the model can do better still: it measures the capture point after a push and moves the ZMP
(by ankle torque, or by bending at the hips to spin the upper body, which moves the ZMP too) to where the capture
point says.

**What stepping would add.** When the capture point leaves the foot, only a step helps: put a foot down so that its
sole covers the capture point. The capture point keeps running away while the leg swings,
$\xi(t) = p + (\xi_0 - p)\,e^{\omega t}$ with the ZMP $p$ at the toes of the stance foot, so the new sole must reach
where the capture point *will be* when the foot touches down. For a few pushes, with a quick step that lands 0.3 s
after the push (an assumed value):
"""))

CELLS.append(code(r"""
hip = g1_fresh().xpos[g1_model.body("left_hip_pitch_link").id, 2]
print(f"the G1's hip joints are {hip:.2f} m above the floor: about the length of its legs")
for J in [10.0, 20.0, 40.0]:
    xi0 = J / G1_FACTS["mass"] / G1_OMEGA                                     # capture point right after the push
    xi_land = G1_TOE_AHEAD + (xi0 - G1_TOE_AHEAD) * np.exp(G1_OMEGA * 0.3)    # and when a 0.3 s step lands
    verdict = ("ideal ankles can catch it without a step" if xi0 <= G1_TOE_AHEAD else
               f"the new sole must reach at least {100 * xi_land:.0f} cm ahead of where the COM started")
    print(f"J = {J:4.0f} N·s: capture point {100 * xi0:4.1f} cm ahead (toes at {100 * G1_TOE_AHEAD:.1f}): {verdict}")
"""))

CELLS.append(md(r"""
A 20 N·s push needs a short step. After a 40 N·s push the new sole would have to reach further ahead than the legs are
long, more than one step can do: the robot needs several steps, each bringing the capture point back towards the feet.
Capture-point stepping is how classical humanoid controllers recover from pushes; a learned controller has to
discover something equivalent from experience.
"""))

# ------------------------------------------------------------------------------------------------------ 21.5
CELLS.append(md(r"""
## 21.5 Many tasks at once

A humanoid at work does several things at the same time with one body: keep both feet where they are, keep its COM
over them, put its hands where the job is, and hold a sensible posture with what is left. These **tasks** compete
for the same joints. Bending forward to reach moves the hands, and also the COM. **Whole-body control** decides who
gets what, usually by priority: the feet first (they must not slide), then balance, then the hands, then posture, each
done as well as possible without disturbing the ones before it (Sentis and Khatib, 2005, built a whole-body
controller for humanoids on this hierarchy).

Part 7 had the tool. There, $N = I - J^\top \Lambda J M^{-1}$ projected a posture torque so that it could not
accelerate the hand. The same construction works one level down, on velocities: for a task with Jacobian $J$, a
joint velocity filtered through $N = I - J^{+} J$ (Part 4's projector) does not move that task. Part 7's
`nullspace_projector(J, M)` with $M = I$ is exactly this $N$ (with $\Lambda = (J J^\top)^{-1}$, slightly damped):
"""))

CELLS.append(src("control", "task_inertia", "nullspace_projector"))

CELLS.append(md(r"""
**Two tasks with priorities.** Task 1 (Jacobian $J_1$, wanted change $e_1$) must be done; task 2 ($J_2$, $e_2$) only in
the freedom task 1 leaves. With $N_1 = I - J_1^+ J_1$:

$$\Delta q = \underbrace{J_1^+ e_1}_{\text{task 1}} \;+\; N_1 \,(J_2 N_1)^+ \big(e_2 - J_2 J_1^+ e_1\big).$$

The second term is a change of the configuration inside the null space of task 1 (so task 1 does not notice it),
chosen to do as much of task 2 as task 1's own motion has not already done. Here, on the G1, with $\Delta q$ a small
change of all 35 degrees of freedom, the floating base included:

* **task 1**: both soles keep their pose (12 rows: position and orientation of each), and, when balance is on, the COM
  stays above where it started (2 rows: its $x$ and $y$);
* **task 2**: both wrists go to targets in front of the robot (6 rows);
* **then**: what freedom is left drifts back towards the starting posture (Part 7's posture task, sent through the
  null space of both tasks).

This is kinematics only: the solver moves the model without simulating physics, two hundred small steps like the
inverse kinematics of Part 4, each followed by `mj_integratePos`, which adds $\Delta q$ to `qpos` (the pelvis's
quaternion included). Two details matter in practice:

* **Joint limits are not tasks**, and the projector knows nothing about them. A joint that sits on its limit and that
  the step would push further is frozen for that step: its column is taken out of every Jacobian and the step is
  solved again with the joints that can still move. (Clipping the angles alone is not enough: the clipped joint then
  breaks task 1 behind the projector's back, and the soles drift.)
* **The second pseudo-inverse is damped more** ($\lambda$ = 0.05, the damping of Part 4's `ik_dls`). When the wrists'
  goals conflict with task 1, $J_2 N_1$ becomes nearly singular, and an almost undamped inverse would ask for
  enormous steps in the directions task 1 barely leaves free.

The robot starts with its knees bent a little, as humanoids usually stand: in the keyframe they are straight, within
0.09 rad of their limit.
"""))

CELLS.append(code(r"""
G1_FEET_IDS = [g1_model.body(name).id for name in ("left_ankle_roll_link", "right_ankle_roll_link")]
G1_WRIST_IDS = [g1_model.body(name).id for name in ("left_wrist_yaw_link", "right_wrist_yaw_link")]

def g1_soles_xy(data):
    '''(x, y) of the centre of each sole, left then right: the mean of its four contact spheres.'''
    spheres = g1_model.geom_type == mujoco.mjtGeom.mjGEOM_SPHERE
    return np.array([data.geom_xpos[spheres & (g1_model.geom_bodyid == b), :2].mean(0) for b in G1_FEET_IDS])

def g1_ready(knee=0.6):
    '''Fresh G1 data with both knees bent by `knee` rad and hips and ankles by -knee/2, so that the torso and the soles
    stay level; the pelvis is lowered to keep the soles on the floor.'''
    data = g1_fresh()
    sole_z = data.xpos[G1_FEET_IDS[0], 2]
    for side in ("left", "right"):
        for joint, angle in [("hip_pitch", -knee / 2), ("knee", knee), ("ankle_pitch", -knee / 2)]:
            data.qpos[g1_model.jnt_qposadr[g1_model.joint(f"{side}_{joint}_joint").id]] = angle
    mujoco.mj_kinematics(g1_model, data)
    data.qpos[2] -= data.xpos[G1_FEET_IDS[0], 2] - sole_z
    mujoco.mj_forward(g1_model, data)
    return data

def wbc_damped_pinv(J, damping=1e-3):
    '''Jᵀ (J Jᵀ + λ² I)⁻¹ with λ = damping: the pseudo-inverse of Part 4, kept finite near singular configurations.'''
    return J.T @ np.linalg.inv(J @ J.T + damping**2 * np.eye(len(J)))

def wbc_reach(wrist_goals, balance, steps=200, k_posture=0.05):
    '''Move the G1 kinematically (no physics) from g1_ready() until its wrists reach wrist_goals ((2, 3), world),
    soles fixed and, with balance, the COM held over its start. Returns the data in the final pose.'''
    data, nv = g1_ready(), g1_model.nv
    q, q_start = data.qpos.copy(), data.qpos.copy()
    low, high = g1_model.jnt_range[1:].T                                          # the 29 hinges' limits
    soles = [(data.xpos[b].copy(), data.xmat[b].reshape(3, 3).copy()) for b in G1_FEET_IDS]
    com_goal = data.subtree_com[1, :2].copy()
    for _ in range(steps):
        data.qpos[:] = q
        mujoco.mj_kinematics(g1_model, data); mujoco.mj_comPos(g1_model, data)   # poses, and what Jacobians need
        J1, e1 = [], []
        for b, (p_goal, R_goal) in zip(G1_FEET_IDS, soles):                       # task 1: soles stay put
            jp, jr = np.zeros((3, nv)), np.zeros((3, nv))
            mujoco.mj_jacBody(g1_model, data, jp, jr, b)
            J1 += [jp, jr]
            e1 += [p_goal - data.xpos[b], log_so3(R_goal @ data.xmat[b].reshape(3, 3).T)]
        if balance:                                                               # task 1: COM over its start
            jc = np.zeros((3, nv))
            mujoco.mj_jacSubtreeCom(g1_model, data, jc, 1)
            J1.append(jc[:2]); e1.append(com_goal - data.subtree_com[1, :2])
        J1, e1 = np.vstack(J1), np.concatenate(e1)
        J2 = np.zeros((6, nv))                                                    # task 2: both wrists
        for i, b in enumerate(G1_WRIST_IDS):
            mujoco.mj_jacBody(g1_model, data, J2[3 * i:3 * i + 3], None, b)
        e2 = (np.asarray(wrist_goals) - data.xpos[G1_WRIST_IDS]).ravel()
        e2 *= min(1.0, 0.05 / max(np.linalg.norm(e2), 1e-12))                    # at most 5 cm per step
        posture = np.r_[np.zeros(6), k_posture * (q_start[7:] - q[7:])]
        free = np.ones(nv)                                    # 0 for a joint frozen at its limit during this step
        for _ in range(4):
            A1, A2 = J1 * free, J2 * free                     # a frozen joint's column taken out of every task
            dq1 = wbc_damped_pinv(A1) @ e1                                        # task 1
            N1 = nullspace_projector(A1, np.eye(nv))                              # Part 7's projector, M = I
            dq = dq1 + N1 @ wbc_damped_pinv(A2 @ N1, 0.05) @ (e2 - A2 @ dq1)      # task 2, in what task 1 leaves
            N12 = nullspace_projector(np.vstack([A1, A2]), np.eye(nv))            # then the posture, in what is left
            dq += N12 @ (free * posture)
            pushed = np.r_[np.zeros(6, bool), ((q[7:] <= low) & (dq[6:] < 0)) | ((q[7:] >= high) & (dq[6:] > 0))]
            if not pushed.any():
                break
            free[pushed] = 0.0                                # on its limit and pushed further: freeze, solve again
        mujoco.mj_integratePos(g1_model, q, dq, 1.0)
        q[7:] = np.clip(q[7:], low, high)                     # a step that overshoots a limit stops on it
    data.qpos[:] = q
    mujoco.mj_forward(g1_model, data)
    return data
"""))

CELLS.append(md(r"""
The job: hold both wrists 0.5 m in front of the robot's starting COM, 0.75 m above the floor, as if taking a box from
a table. Solve it twice, with the COM in task 1 and without it, then look at the two poses.
"""))

CELLS.append(code(r"""
WBC_GOALS = np.array([[0.5, 0.2, 0.75], [0.5, -0.2, 0.75]])                # left wrist, right wrist (m, world)
data = g1_ready()                                                         # the starting stance
WBC_START = {"soles": data.xpos[G1_FEET_IDS].copy(), "com": data.subtree_com[1, :2].copy(), "pelvis": data.qpos[:3].copy()}
wbc_hull = support_polygon(g1_soles_xy(data), G1_FOOT)

def wbc_report(data, goals):
    '''One line on a solved pose: wrists against goals, how far the soles and the COM moved, the COM's margin.'''
    wrists = 100 * np.linalg.norm(goals - data.xpos[G1_WRIST_IDS], axis=1).max()
    soles = 1000 * np.linalg.norm(data.xpos[G1_FEET_IDS] - WBC_START["soles"], axis=1).max()
    com_forward = 100 * (data.subtree_com[1, 0] - WBC_START["com"][0])
    margin = 100 * support_margin(data.subtree_com[1, :2], wbc_hull)
    return (f"wrists {wrists:4.1f} cm from their goals; soles moved {soles:.2f} mm; COM moved {com_forward:+5.1f} cm "
            f"forward, {abs(margin):.1f} cm {'inside' if margin >= 0 else 'outside'} the support polygon")

start = time.time()
wbc_poses = {balance: wbc_reach(WBC_GOALS, balance) for balance in (False, True)}
print(f"two solves in {time.time() - start:.1f} s")
for balance, data in wbc_poses.items():
    at_limit = [g1_model.joint(j).name.replace("_joint", "") for j in range(1, g1_model.njnt)
                if np.isclose(data.qpos[g1_model.jnt_qposadr[j]], g1_model.jnt_range[j]).any()]
    print(f"balance {'on ' if balance else 'off'}: {wbc_report(data, WBC_GOALS)}")
    print(f"             pelvis moved {100 * (data.qpos[0] - WBC_START['pelvis'][0]):+.1f} cm forward; "
          f"joints on a limit: {', '.join(at_limit) or 'none'}")

wbc_camera = mujoco.MjvCamera()
wbc_camera.lookat[:], wbc_camera.distance, wbc_camera.azimuth, wbc_camera.elevation = [0.15, 0.0, 0.6], 2.8, 90, -8
fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.0), gridspec_kw={"width_ratios": [1, 1, 1.25]})
for ax, (balance, data) in zip(axes, wbc_poses.items()):
    ax.imshow(render(g1_model, data, wbc_camera)[:, 80:420]); ax.axis("off")     # side view, facing right
    ax.set_title("balance on: soles and COM, then wrists" if balance else "balance off: soles, then wrists", fontsize=10)
ax = axes[2]
ax.fill(*np.vstack([wbc_hull, wbc_hull[:1]]).T, color=GRID, label="support polygon")
for k, (balance, data) in enumerate(wbc_poses.items()):
    ax.plot(*data.subtree_com[1, :2], "o", color=PALETTE[1 - k], ms=9, label="COM, balance " + ("on" if balance else "off"))
ax.plot(*WBC_GOALS[:, :2].T, "+", color=INK, ms=10, mew=2, label="wrist goals")
ax.set_aspect("equal")
finish(ax, "Seen from above", "x, forward (m)", "y (m)", legend=False)
ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=8)
plt.tight_layout(); plt.show()
"""))

CELLS.append(md(r"""
Kinematics alone does not say whether a pose can be held, so hold each one in the simulator with the joint PD of 21.4
(`stand` holds the pose it starts in) and watch for three seconds:
"""))

CELLS.append(code(r"""
for balance, data in wbc_poses.items():
    hold = mujoco.MjData(g1_model)
    hold.qpos[:] = data.qpos                                     # the solved pose, at rest
    mujoco.mj_forward(g1_model, hold)
    log = stand(g1_model, hold, 3.0, 300.0, 5.0)
    print(f"balance {'on ' if balance else 'off'}: " + (f"fell after {log['t_fell']:.2f} s" if log["fell"] else
          f"still standing after 3 s; the torso's tilt went from {np.degrees(log['tilt'][0]):.0f}° to {np.degrees(log['tilt'][-1]):.0f}°"))
"""))

CELLS.append(md(r"""
**What to notice**

* **Both solutions reach.** The wrists end on their goals in both runs, and the soles did not move (task 1 holds them).
  What differs is everything the wrist task did not specify.
* **Without balance**, the cheapest motion that brings the wrists forward leans the whole body forward from the
  ankles. The COM ends in front of the toes (the orange dot, outside the grey polygon), and held in the simulator the
  pose topples in well under a second.
* **With the COM in task 1**, the same wrist goals are met by a different body: the hips go back as the torso bends
  forward, and the COM stays where it started (the blue dot). Held in the simulator, it stands, though the torso
  sinks further forward by about fifteen degrees, because joint PD without gravity compensation gives under the bent
  torso's weight (21.4). Nobody told the hips to go back. It is what the null space of "COM stays" contains, and it is
  what people do when they reach forward.
* With the COM held, the knees straighten all the way, onto their limit (printed): pushing the hips back is easiest
  with straight legs. Without the freezing of joints on their limits, those two joints would have pulled the soles
  off their places.

**When tasks conflict**, the priority decides who gives way. Ask for wrists 0.7 m ahead instead, too far to reach with
the COM held over the feet:
"""))

CELLS.append(code(r"""
far = WBC_GOALS + np.array([0.2, 0.0, 0.0])
for balance in (False, True):
    print(f"balance {'on ' if balance else 'off'}: {wbc_report(wbc_reach(far, balance), far)}")
"""))

CELLS.append(md(r"""
With balance first, the COM stays put and the wrists stop short: the lower-priority task is done as well as the
higher one allows, and no better. Without it the wrists arrive, and the robot would fall over reaching them.

**What real controllers solve.** The projector handles equalities: "this task, exactly". A walking, pushing,
carrying humanoid also lives under **inequalities**: the floor can only push (21.1), and only within friction; the
ZMP must stay inside the soles (21.3); the motors have torque limits; the joints have angle limits. So whole-body
controllers on real humanoids are written as a **quadratic programme (QP)**, solved at every control step for the
joint accelerations $\ddot q$, the contact forces $f$ and the motor torques $\tau$ together:

$$
\begin{aligned}
\min_{\ddot q,\; f,\; \tau}\quad & \sum_i w_i \,\big\| J_i \ddot q + \dot J_i \dot q - a_i^\ast \big\|^2 \\
\text{subject to}\quad & M \ddot q + h = S^\top \tau + J_c^\top f && \text{(the dynamics of Part 7; the first six rows have no motor)}\\
& J_c \ddot q + \dot J_c \dot q = 0 && \text{(the feet in contact do not move)}\\
& f \text{ inside its friction cone}, \;\; f_z \ge 0 && \text{(the floor pushes, never pulls, and grips only so much sideways)}\\
& \tau_\min \le \tau \le \tau_\max ,\;\; \text{joint limits}
\end{aligned}
$$

Each $a_i^\ast$ is the acceleration task $i$ wants (a PD law on its error, as in Part 7's operational-space control),
and $S$ selects the 29 actuated degrees of freedom. The first six rows of the dynamics are 21.1's law,
$m\ddot c = m g + \sum f$, with its rotational counterpart: the base moves only through $f$. Priorities become weights
$w_i$ (a much larger weight for the more important task), or a strict hierarchy of QPs solved one after another, each
keeping the optimum of the ones before (Escande, Mansard and Wieber, 2014, made that fast enough to run online). It is
the projector of this section, written for the real problem: it computes the torques, keeps the ZMP inside the feet by
construction, and treats limits as constraints instead of freezing or clipping joints.
"""))

CELLS += quiz_cells("21.3",
    "In 21.5 the soles and the COM came before the wrists. Swap the last two: soles first, then the wrists, then "
    "the COM. The wrist goals are ones the robot can reach while keeping its COM over its feet. Which statement "
    "about the pose the solver ends in is right?",
    ["Both tasks are still met: a priority only matters when tasks cannot all be met at once, and these can "
     "be met together",
     "The COM drifts towards the toes, because a task below another in the order is only ever met as a "
     "weighted compromise",
     "The wrists now stop short of their goals, because the projector shrinks whichever task comes first to "
     "make room for the next",
     "The solver fails: with 18 rows above it, the null space left for a 2-row COM task is empty on a robot "
     "with 35 degrees of freedom"], "A",
    "The two-task formula does task 1 exactly and then as much of task 2 as task 1 leaves room for. When both can "
    "be met at once, the room is there and the second task is met exactly too, whichever comes first: the order "
    "only decides which task gives way in a conflict, as the 0.7 m goals showed. A lower-priority task is not a "
    "weighted compromise in the projector form; weights are the QP's way of approximating priorities. The first "
    "task is done in full, not shrunk. And the rows add up to 12 (soles) + 6 (wrists) = 18 of 35 degrees of "
    "freedom, which leaves 17 for the COM's 2 rows: plenty.")

# ------------------------------------------------------------------------------------------------------ 21.7
CELLS.append(md(r"""
## 21.7 Two rates

Part 19 built a model that looks at a camera image, reads a sentence and outputs what the robot should do. Could such
a model also keep a humanoid upright? 21.2 says how fast it would have to be. A push changes the capture point
instantly, and from then on the capture point runs away as $e^{\omega t}$ until the controller moves the ZMP. If the
controller updates only every $T$ seconds, the push can land just after an update, and for up to $T$ seconds the ZMP
stays where it was, under the COM. By then the capture point is $e^{\omega T}$ times further out, so the largest push
that can still be caught by moving the ZMP to the toes is

$$J_\text{max}(T) = m\,\omega\,d\;e^{-\omega T},$$

21.4's capture-point bound, shrunk by $e^{-\omega T}$. On the G1's numbers, for loops of different rates (the rate
`HUM_SLOW_HZ` of a vision-language-action model is an assumption here: a few answers per second):
"""))

CELLS.append(code(r"""
HUM_SLOW_HZ = 3.0                     # assumed: a vision-language-action model answering about three times a second
J_instant = G1_CAPTURE_BOUND["forward"]
print(f"reacting at once, the capture point allows {J_instant:.1f} N·s forward")
for name, hz in [("this simulation's PD (one 2 ms step)", 1 / g1_model.opt.timestep), ("a 200 Hz controller", 200.0),
                 ("a 50 Hz controller", 50.0), ("a 10 Hz loop", 10.0),
                 ("a vision-language-action model", HUM_SLOW_HZ), ("once a second", 1.0)]:
    wait = 1 / hz
    print(f"{name:38s} {hz:6.0f} Hz: waits up to {1000 * wait:6.1f} ms, capture point × {np.exp(G1_OMEGA * wait):5.2f}, "
          f"largest push {J_instant * np.exp(-G1_OMEGA * wait):5.2f} N·s ({100 * np.exp(-G1_OMEGA * wait):3.0f} %)")

# the formula, checked against the pendulum itself: during the wait the ZMP stays under the starting COM
wait = 1 / HUM_SLOW_HZ
for factor in (0.99, 1.01):
    v0 = factor * J_instant * np.exp(-G1_OMEGA * wait) / G1_FACTS["mass"]   # the push's speed
    x_w, v_w = lipm_exact(0.0, v0, 0.0, G1_ZC, wait)                       # the wait, simulated exactly
    xi = capture_point(x_w, v_w, G1_ZC)
    print(f"{factor:.2f} × the {HUM_SLOW_HZ:g} Hz limit: when the controller first acts, the capture point is "
          f"{1000 * (xi - G1_TOE_AHEAD):+.2f} mm from the toes: " + ("still catchable" if xi <= G1_TOE_AHEAD else "lost"))
"""))

CELLS.append(md(r"""
**What to notice.** At the simulator's 500 Hz, waiting costs almost nothing. At 50 Hz it costs about seven per cent of
the push the robot can take. At a few hertz the capture point grows several-fold before the first reaction, and the
robot can take only a fraction of the push it could otherwise survive. The pendulum itself agrees with the formula:
just under the limit, the capture point is still behind the toes when the controller first acts; just over it, it has
passed them. The exponential of 21.2 makes speed the one thing a balance controller cannot do without.

So humanoids that use a large model split the work into two rates:

* a **slow** model that understands the scene and the instruction and says *what* to do (where to go, what to grasp,
  a chunk of future targets, as Part 17's action chunks do), a few times a second;
* a **fast** controller that turns those targets into motor commands and keeps the robot upright, hundreds of times a
  second, with the PD loop of Part 6 underneath it (on many robots, running on the motor drivers themselves).

Two published systems state their rates. NVIDIA's GR00T N1 (2025) pairs a vision-language module ("System 2") at
10 Hz with a diffusion-transformer action module ("System 1") that outputs chunks of 16 actions and runs at 120 Hz.
Figure's Helix (2025) pairs a 7-billion-parameter vision-language model at 7 to 9 Hz with an 80-million-parameter
policy at 200 Hz that turns the slow model's output into continuous actions. Underneath, something still has to keep
the robot on its feet hundreds of times a second; on many humanoids today that is a learned whole-body controller
trained to track motions, the subject of the landscape below.
"""))

CELLS += quiz_cells("21.4",
    "A humanoid with its centre of mass 1.0 m high (ω = 3.1 per second) reacts to a push within a millisecond. A "
    "second robot, identical, runs the same balance logic inside a vision-language model that answers five times "
    "a second, so it may react 0.2 s late. Roughly how large a push can the second robot catch with its ankles, "
    "compared with the first?",
    ["About half: during the 0.2 s wait the capture point runs away from the ZMP by a factor of e^(ω·0.2), about 1.9",
     "About a hundredth or less: it updates two hundred times less often, and the push it can take scales with "
     "the rate",
     "The same: the largest push is set by the length of the foot and the height of the COM, not by the rate",
     "About 90 %: the 0.2 s delay costs only the few centimetres the COM travels in that time, a small part of the "
     "foot"], "A",
    "During the wait the ZMP stays where it was, so the capture point obeys ξ̇ = ω (ξ − p) and grows by e^(ωT) = "
    "e^(3.1 × 0.2) ≈ 1.86 before the first reaction. To end up no further out than the toes it must start 1.86 times "
    "nearer, so the largest push is about 1/1.86 ≈ 54 % of the immediate one. The foot and the COM height set the "
    "bound for an immediate reaction, and the delay multiplies it by e^(−ωT); the effect is exponential in the "
    "delay, not proportional to the rate, so it is nowhere near a hundredth. And the cost is not the distance the "
    "COM itself travels: it is how far the capture point runs, which grows exponentially.", shuffle=2)

# ------------------------------------------------------------------------------------------------------ 21.8
CELLS.append(md(r"""
## 21.8 The landscape

Written in November 2026; the field moves fast, so treat this as a map of ideas with dates, not a ranking. Each entry
was checked against the paper's own page (arXiv) or, for Helix, Figure's announcement.

| Year | System | What it is | What it showed |
|---|---|---|---|
| 2018 | DeepMimic (Peng et al.) | Reinforcement learning of a policy rewarded for imitating a reference motion clip, together with a task objective | Simulated characters performing locomotion, acrobatics and martial arts, including motion-captured flips and spins: imitation turns "how to move" into a reward |
| 2021 | AMP (Peng et al.) | Adversarial motion priors: a discriminator trained on a dataset of unstructured motion clips rewards motion that looks like the data, with no clip selected or tracked | Style from data, with the task itself given by a simple reward |
| 2024 | H2O (He et al.) | Real-time whole-body teleoperation from an RGB camera: human motion retargeted to the robot, a tracking policy trained with reinforcement learning in simulation | Transferred to a full-sized humanoid without real-world training |
| 2024 | HumanPlus (Fu et al.) | A low-level policy trained in simulation on about 40 hours of human motion data; the robot shadows an operator seen by one camera | Whole-body demonstrations collected by shadowing, then behaviour cloning of autonomous skills, on a 33-DoF humanoid |
| 2024 | OmniH2O (He et al.) | Whole-body teleoperation from a VR headset, spoken instructions or an RGB camera | A released dataset of humanoid whole-body control on six everyday tasks |
| 2024 | HOVER (He et al.) | One neural whole-body controller covering many command modes, distilled from a motion-imitation policy | Navigation, loco-manipulation and tabletop control with one policy, on a Unitree H1 |
| 2025 | GR00T N1 (NVIDIA) | An open foundation model for humanoids: a vision-language "System 2" and a diffusion-transformer "System 1" trained together | Language-conditioned two-handed manipulation on a Fourier GR-1 |
| 2025 | Helix (Figure) | A vision-language-action model with a slow 7B vision-language model and a fast 80M policy | Control of a humanoid's whole upper body at 200 Hz from language |
| 2025 | ASAP (He et al.) | Motion-tracking policies pretrained in simulation on retargeted human motion, then fine-tuned in a simulator corrected by a model of the simulation-to-reality action error, learned from real data | Agile whole-body skills on a Unitree G1, the robot of this Part |
| 2025 | BeyondMimic (Liao et al.) | One tracking recipe for hard skills (sprinting, jumping spins, cartwheels), distilled into a diffusion policy steered at test time | Motions and new tasks (waypoints, joystick, obstacle avoidance) on a real humanoid |

Three threads run through the table. **Tracking as the foundation**: from DeepMimic on, many of the most capable
humanoid controllers (HOVER, ASAP and BeyondMimic in the table) are policies trained in simulation to make a body
follow human motion, rewarded for staying close to the reference; everything else (a joystick, a teleoperator, a
language model) then only has to say which motion to make. **Teleoperation supplies the data**: a tracking policy
that follows motion capture can follow a person in real time (H2O, OmniH2O, HumanPlus), which makes the robot a
puppet for collecting demonstrations, and imitation learning (Parts 16 to 19) turns those demonstrations into
autonomous skills, as HumanPlus does. **Two rates**: the models that understand language run slowly and hand their
output to fast policies, the split of 21.7. Under all of them sit the ideas of this Part: a body that can push only on
the floor, a ZMP that must stay under the feet, and a capture point that says when to step. Classical controllers
compute those; learned ones have to discover their equivalent from experience.
"""))

# ------------------------------------------------------------------------------------------------------ real robot
CELLS.append(md(r"""
## On a real robot

> **The state is estimated.** Here the simulator handed every controller the exact COM, its velocity and the contact
> forces. A real humanoid estimates them: an IMU in the pelvis or torso (the G1 model has sites named `imu_in_pelvis`
> and `imu_in_torso` for them), joint encoders through the leg kinematics, and sometimes force sensors in the feet,
> fused by filters like Part 11's. A capture point is only as good as the velocity in it, and a velocity estimated
> from a vibrating, impacting body is noisy.
>
> **The model is wrong.** The LIPM ignores the legs' mass, the arms' swing and the body's rotation. Preview control
> corrects with feedback (Kajita and colleagues showed it can compensate for the ZMP error between the simple model
> and the full multibody one), and the margin to the edge of the feet absorbs the rest. Section 21.4 measured how far
> a posture controller can be from the ideal the model promises.
>
> **Contact is uncertain.** A foot can land early, late, on an edge or on a pebble, and slip. Real controllers detect
> contact (from force sensors, or from the motor currents) and switch the support polygon when it happens, not when
> the plan said it would.
>
> **Falling is part of the design.** Humanoids are tested on a gantry or a harness first. A controller that sees the
> capture point leave every reachable foothold should switch to a fall that protects the robot and the people near it.
"""))

# ------------------------------------------------------------------------------------------------------ takeaways
CELLS.append(md(r"""
## Takeaways

* A humanoid has a **floating base**: 35 degrees of freedom, 29 motors. Motors move the limbs relative to each other;
  only the floor can move the COM. Its push acts at the **zero-moment point**, which can only be inside the support
  polygon of the feet on the ground.
* The **linear inverted pendulum**, $\ddot x = \omega^2 (x - p)$, says the COM runs away from the ZMP exponentially.
  The **capture point** $x + \dot x/\omega$ carries all of the instability: keep the ZMP on it and the robot stops;
  if it leaves the foot, step there.
* **Walking** is a plan for the ZMP, footstep to footstep, and a COM motion whose ZMP follows it. Preview control finds
  that motion by LQR on the cart-table model plus a look 1.6 s ahead, because the COM must move before the ZMP can.
* On the full G1, **joint PD** stands and survives about 5 N·s forward against the capture point's 15: the bound
  assumes an ideal ankle strategy, and posture PD loses to a push that spins the body, to its own yielding, and above
  all to its rebound over the heels. More damping in the legs alone raised it by about 70 %.
* **Whole-body control** stacks tasks by priority, with Part 7's null-space projector in the simplest case; balance as
  a high-priority task made the hips go back by themselves. Real controllers solve a QP with contact forces, friction
  and limits.
* A humanoid runs on **two rates**: a slow model that understands, a fast controller that balances. The capture point's
  exponential sets how slow is too slow.

**Next: Part 22, the map.** Every Part of the course placed on the loop of Part 1, the cart-pole solved five ways on
one table, and a guide to when to derive and when to learn.
"""))
