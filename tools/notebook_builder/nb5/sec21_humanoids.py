"""Part 21 · Humanoids and whole-body control.  A floating base pushed only through its feet; balance as the linear
inverted pendulum, the zero-moment point and the capture point; walking by preview control; the Unitree G1 standing
and pushed; whole-body control as prioritised tasks; a walker that learns to track a reference motion; and the two
rates of a modern humanoid."""
from common import md, code, src, video, quiz_cells, exercise_cells

PART = 21
CELLS = []

# ------------------------------------------------------------------------------------------------------ header
CELLS.append(md(r"""
---
# Part 21 · Humanoids and whole-body control

The Panda arm of Parts 3 to 7, 10, 13 and 16 to 19 is bolted to a table, and the table takes whatever force the arm
puts on it. Part 14's walker had legs, but it lived in a plane and learned to walk by trial and error, with nothing
telling it why a step works. A humanoid is a whole body standing on two small feet. It falls over unless something
keeps it up, every second, and the only thing it can push on is the floor. This Part builds the ideas that every
humanoid controller, classical or learned, rests on, and tries them on a model of a real robot: Unitree's G1, 1.3 m
tall and 33 kg.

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
* Motion tracking, the recipe behind today's learned humanoid controllers: a reference motion, a reward of
  exponentials (you write two of its terms), and a walker trained with PPO that follows its reference as a ghost.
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

G1_FACTS = g1_info(g1_model)                         # a dict: three counts, the mass (kg) and four lengths (m)
print("G1_FACTS, counts:  ", ", ".join(f"{k} {v}" for k, v in G1_FACTS.items() if isinstance(v, int)))
print("G1_FACTS, measures:", ", ".join(f"{k} {v:.2f} kg" if k == "mass" else f"{k} {v:.3f} m"
                                       for k, v in G1_FACTS.items() if isinstance(v, float)))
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
    `lift` metres above the standing pose. Returns the pelvis's and the COM's displacement read after every step, the
    largest number of contacts seen, and how far the COM dropped by the end.'''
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
    mujoco.mj_forward(g1_model, data)        # mj_step filled subtree_com before its last step: bring it up to date
    return np.array(pelvis), np.array(com), contacts, com0[2] - data.subtree_com[pelvis_id, 2]

for lift, where in [(2.0, "in the air"), (0.0, "on the floor")]:
    pelvis, com, contacts, drop = g1_swing_legs(lift)
    print(f"{where:12s}: contacts {contacts}; along x the pelvis moved between {1000 * pelvis[:, 0].min():+6.1f} and "
          f"{1000 * pelvis[:, 0].max():+5.1f} mm, the COM between {1000 * com[:, 0].min():+6.2f} and {1000 * com[:, 0].max():+6.2f} mm")
    if lift > 0:
        print(f"{'':12s}  the COM dropped {drop:.4f} m in 0.4 s (read straight after the last mj_step: {-com[-1, 2]:.4f} m)")
        print(f"{'':12s}  a stone dropped from rest falls ½ g t² = {0.5 * 9.81 * 0.4**2:.4f} m; stepped by semi-implicit "
              f"Euler with dt = {1000 * g1_model.opt.timestep:.0f} ms, ½ g t² + ½ g t dt = "
              f"{0.5 * 9.81 * 0.4 * (0.4 + g1_model.opt.timestep):.4f} m")
"""))

CELLS.append(md(r"""
**What to notice.** In the air the pelvis moves by centimetres (the legs swing forward, so the pelvis goes back), yet
the COM moves by a few hundredths of a millimetre, and drops like a stone. No contact, no way to move the COM. On the
floor the same leg motion moves the COM by about ten centimetres: the feet pushed on the floor and the floor pushed
back.

Two habits of the simulator show in the drop. MuJoCo steps by **semi-implicit Euler**: each 2 ms step first updates
the velocity, then moves the position with that new velocity, which adds $\tfrac12 g\,t\,dt$ to a free fall: the
measured drop matches that sum to a fraction of a millimetre, not $\tfrac12 g t^2$ alone. And `mj_step` computes the
quantities derived from the positions (`xpos`, `subtree_com`, contacts) at its start, from the state before it
integrates, so a value read straight after `mj_step` is one step old (the reading in brackets); `mj_forward` brings
them up to date.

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
finish(ax, "After a push forward: the ZMP held at the toes", "time (s)", "COM ahead of where it started (cm)",
       legend=False)
ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0))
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
in metres, sampled every `dt` seconds; `z_c` is the COM's height and `g` the acceleration of gravity (m/s²; the
tests also try another planet's). Return the ZMP $(p_x, p_y)$ of the linear inverted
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

    # the same fall under Mars's gravity: g is an argument, and the ZMP depends on it
    g_mars = 3.71
    x, _ = lipm_exact(x0, v0, p, z_c, t, g=g_mars)
    got = np.asarray(fn(x, dt, z_c, g=g_mars), dtype=float)
    acc = (x[2:] - 2 * x[1:-1] + x[:-2]) / dt**2
    if got.shape == acc.shape and np.allclose(got, x[1:-1] - z_c / 9.81 * acc, atol=2e-4):
        raise AssertionError("use the g you are given: called with g = 3.71 (on Mars), your ZMP is the one for the "
                             "Earth's g, about 9.8; the ZMP is p = x - (z_c / g) a with the argument g")
    assert np.allclose(got, p, atol=2e-4), (
        "with g = 3.71 (on Mars) a COM falling away from a fixed ZMP p should still give back p at every sample; "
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
print(f"simulating up to 5.5 s and rendering {G1_CLIP_FPS} frames per simulated second with MuJoCo's software "
      "renderer: about 5 to 10 s on the build machine's CPU, under load (a laptop may differ)")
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

print(f"{G1_BISECT} simulations of 5.5 s of the G1: about 2 s on the build machine's CPU, under load (a laptop may differ)")
start = time.time()
g1_threshold_forward = g1_largest_push([1, 0, 0])
print(f"forward : survives {g1_threshold_forward[0]:.3f} N·s, falls at {g1_threshold_forward[1]:.3f} N·s "
      f"({G1_BISECT} simulations of 5.5 s in {time.time() - start:.1f} s)")
"""))

CELLS.append(md(r"""
Then backward:
"""))

CELLS.append(code(r"""
print(f"{G1_BISECT} simulations of 5.5 s of the G1: about 2 s on the build machine's CPU, under load (a laptop may differ)")
g1_threshold_backward = g1_largest_push([-1, 0, 0])
print(f"backward: survives {g1_threshold_backward[0]:.3f} N·s, falls at {g1_threshold_backward[1]:.3f} N·s")
"""))

CELLS.append(md(r"""
And sideways (towards the robot's left):
"""))

CELLS.append(code(r"""
print(f"{G1_BISECT} simulations of 5.5 s of the G1: about 2 s on the build machine's CPU, under load (a laptop may differ)")
g1_thresholds = {"forward": g1_threshold_forward, "backward": g1_threshold_backward,
                 "sideways": g1_largest_push([0, 1, 0])}
print(f"sideways: survives {g1_thresholds['sideways'][0]:.3f} N·s, falls at {g1_thresholds['sideways'][1]:.3f} N·s")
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
          f"({100 * measured / bound:.0f}% of it)")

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
**What to notice.** More damping in the legs raises the forward threshold by about 70% (the two printed values),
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
  breaks task 1 behind the projector's back. A cell below measures what that does to the soles.)
* **The second pseudo-inverse is damped more** ($\lambda$ = 0.05, the damping of Part 4's `ik_dls`). When the wrists'
  goals conflict with task 1, $J_2 N_1$ becomes nearly singular, and an almost undamped inverse would ask for
  enormous steps in the directions task 1 barely leaves free.

The robot starts with its knees bent a little, as humanoids usually stand: in the keyframe they are straight, within
a tenth of a radian of their limit (printed below).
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

def wbc_reach(wrist_goals, balance, steps=200, k_posture=0.05, freeze=True):
    '''Move the G1 kinematically (no physics) from g1_ready() until its wrists reach wrist_goals ((2, 3), world),
    soles fixed and, with balance, the COM held over its start. Returns the data in the final pose. With
    freeze=False, joints on a limit are only clipped, never frozen (to see why freezing is needed).'''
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
            if not (freeze and pushed.any()):
                break
            free[pushed] = 0.0                                # on its limit and pushed further: freeze, solve again
        mujoco.mj_integratePos(g1_model, q, dq, 1.0)
        q[7:] = np.clip(q[7:], low, high)                     # a step that overshoots a limit stops on it
    data.qpos[:] = q
    mujoco.mj_forward(g1_model, data)
    return data

g1_knee = g1_model.joint("left_knee_joint").id
print(f"the knee's range: {g1_model.jnt_range[g1_knee, 0]:+.4f} to {g1_model.jnt_range[g1_knee, 1]:+.4f} rad; in the "
      f"keyframe the knees are at {g1_fresh().qpos[g1_model.jnt_qposadr[g1_knee]]:+.4f} rad, in g1_ready() at "
      f"{g1_ready().qpos[g1_model.jnt_qposadr[g1_knee]]:+.4f} rad")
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
finish(ax, "Seen from above", "x, forward (m)", "y, left (m)", legend=False)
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
  with straight legs. That is where the freezing of joints on their limits matters. Solve the same reach once more
  with the limits only clipped:
"""))

CELLS.append(code(r"""
print(f"balance on, limits only clipped: {wbc_report(wbc_reach(WBC_GOALS, True, freeze=False), WBC_GOALS)}")
"""))

CELLS.append(md(r"""
With clipping alone the soles slide by almost a centimetre (the printed figure against the 0.00 mm above): each
step's solution asked the knees to go past their limit, the clipping silently refused, and the soles, whose task
assumed that the knees had moved, paid for it.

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
\text{subject to}\quad & M \ddot q + h = S^\top \tau + J_c^\top f && \text{(Part 5's manipulator equation, with Part 7's contact forces; the first six rows have no motor)}\\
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

# ------------------------------------------------------------------------------------------------------ 21.6
CELLS.append(md(r"""
## 21.6 Learning it: tracking a reference motion

Everything so far was derived: a model of balance, a plan for the ZMP, a solver over tasks. Many of the humanoids that
run, dance and get up from the floor today (21.8) are driven by a policy learned with reinforcement learning instead,
and many of today's learned controllers learn one thing: to **follow a reference motion** (others are trained on
commanded velocities, with no reference at all). The recipe (DeepMimic, Peng et al., 2018) has four ingredients:

1. a **reference**: one motion, given as a function of a phase that runs from 0 to 1 and starts again;
2. a **tracking reward**: high when the robot is where the reference is at the current phase;
3. **reference-state initialisation**: each episode starts at a random phase, in the reference's own state there;
4. **early termination**: an episode ends as soon as the robot has lost the reference.

Training that on the G1 would take a GPU and hours. This section uses Part 14's planar walker instead (a torso on two
legs of thigh, shin and foot, moving in a vertical plane, six motors) and Part 14's PPO. Its reference is not human
motion capture but a walk the robot already has: Part 14's `walker_nominal` policy, recorded and played 1.5 times
slower. It ships in `checkpoints/walker_reference.npz`, beside the policy trained to follow it,
`checkpoints/walker_track.pt`; `load_tracking` loads the two together and refuses a pair that does not belong
together (a policy follows only the motion it was trained on):
"""))

CELLS.append(code(r"""
from r101.learn import hub
from r101.envs.walker import VecWalker, TorchEnv, load_tracking

track_model, track_norm, track_config, track_metrics, track_ref = load_tracking()   # policy, its files, the motion
print(f"the reference: the walk of {track_config['reference_source']}, {track_ref['cycles']} gait cycles averaged into "
      f"one, played {track_ref['slow']:g} times slower")
print(f"one cycle lasts {track_ref['period']:.2f} s (the walk it came from: {track_ref['source_period']:.2f} s) and is "
      f"stored as {len(track_ref['phase'])} samples, one per control step of {1000 * track_ref['dt']:.0f} ms")
print(f"stride {track_ref['stride']:.2f} m per cycle, mean speed {track_ref['speed'].mean():.2f} m/s")
print("arrays:", {k: v.shape for k, v in track_ref.items() if np.ndim(v)})
half = len(track_ref["phase"]) // 2                      # half a cycle, in samples
print("mirror error (each right joint against the left one half a cycle later), hip, knee, ankle:",
      [round(float(np.abs(track_ref["joints"][:, k] - np.roll(track_ref["joints"][:, 3 + k], -half)).mean()), 3)
       for k in range(3)], "rad")

fig, (a, b) = plt.subplots(1, 2, figsize=(12, 3.4), gridspec_kw={"width_ratios": [1.6, 1]})
for k, joint in enumerate(["hip", "knee", "ankle"]):
    a.plot(track_ref["phase"], track_ref["joints"][:, k], color=PALETTE[k], label=f"right {joint}")
    a.plot(track_ref["phase"], track_ref["joints"][:, 3 + k], color=PALETTE[k], ls="--", label=f"left {joint}")
finish(a, "The reference's joint angles over one cycle", "phase", "angle (rad)", legend=False)
a.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0))
b.plot(track_ref["phase"], track_ref["height"], color=PALETTE[6])
finish(b, "Torso height", "phase", "z (m)")
plt.tight_layout(); plt.show()
"""))

CELLS.append(md(r"""
**What to notice.** The left leg's curves are the right leg's, shifted by half a cycle: one stride is a step with
each foot, and the printed mirror errors say how closely the legs repeat each other. The knees fold far during each
swing and never straighten fully; the torso bobs by a few centimetres twice per cycle.

Playing the walk slower keeps every pose at its phase and divides every rate by 1.5. That is **not** a recording of a
slower walk: velocities fall to 2/3 and accelerations to 4/9, while gravity stays what it was, so the robot has to
hold itself up for longer over each stance foot. It is possible at all because this walk never leaves the ground (a
foot is always down); whether the walker can do it, only training can tell.

**What the policy is told** is the walker's own 19 observations from Part 14 (the torso's height and pitch, the six
joint angles, the nine velocities, and the gait clock as a sine and cosine of its phase). The clock is now driven by
the reference: its phase *is* the reference's phase. No reference pose is in the observation: the policy has to
learn the motion as a function of the phase.

**The reward, term by term.** Each term is its weight times a decaying exponential of a squared error between the
walker and the reference at the current phase:

| term | weight | compares | falls to weight / e when the squared error reaches |
|---|---|---|---|
| pose | 0.6 | the torso's pitch and the six joint angles | 0.5 rad², summed over the seven angles |
| speed | 0.2 | the forward speed | 0.1 (m/s)², that is 0.32 m/s off |
| height | 0.1 | the torso's height | 0.025 m², that is 16 cm off |
| rates | 0.1 | the rates of the seven angles | 10 (rad/s)², summed over the seven |

Why exponentials, and not, say, minus the squared error? An exponential term is **bounded** (at most its weight,
reached only at a perfect match) and **never negative**, so the reward per step lies in [0, 1] and every step alive
earns something: with early termination, ending the episode can never pay. It is **steep near the match**, where the
policy needs a clear signal to get the last few hundredths of a radian right, and **flat far away**, so that one
hopeless state cannot dominate a batch of gradients the way a squared penalty would. The weights say what matters
most: the pose.
"""))

CELLS += exercise_cells("21.2",
    r"""
### Exercise 21.2 · The reward at the clock's phase

The table says what each term compares, at "the current phase". But the reference is stored as $K$ samples of one
cycle, sample $k$ at the phase $k / K$ (`track_ref["qpos"]` and `track_ref["qvel"]`, `(K, 9)` each), and a walker's
clock can be anywhere: between two samples, between the last sample and the next cycle's first, or, counted in
cycles since the start, past 1 or below 0. Implement `my_reward_at_phase(qpos, qvel, phase, ref_qpos, ref_qvel)`:
the reward of the table, all four terms, for N walkers at once, each against the reference **at its own phase**.

* `qpos` and `qvel` are arrays `(N, 9)`: the walkers' poses as MuJoCo stores the walker's, `[x, z, pitch, right hip,
  right knee, right ankle, left hip, left knee, left ankle]` (x the distance travelled, z the torso's height, the
  rest in radians), and their rates (`qvel[:, 0]` is the forward speed).
* `phase` is `(N,)`: each walker's phase, in cycles, any real number; the motion repeats every cycle.
* `ref_qpos` and `ref_qvel` are `(K, 9)`: the reference's samples, in the same layout.

Read the reference at a phase on the straight line between the two samples on either side of it. Return an array
`(N,)`. Which entries of `qpos` and `qvel` each term compares is part of the exercise.
""",
    r"""
def my_reward_at_phase(qpos, qvel, phase, ref_qpos, ref_qvel):
    # YOUR CODE HERE
    raise NotImplementedError
""",
    r"""
def _tests(fn):
    from r101.envs.walker import tracking_reward as library_reward      # the package's four terms
    K, rng = 12, np.random.default_rng(21)
    s = np.arange(K) / K                                                  # the samples' phases
    wave = lambda scale, n, seed: scale * np.stack(                       # smooth periodic columns, each its own
        [a * np.sin(2 * np.pi * s + b) + c * np.cos(4 * np.pi * s + d)
         for a, b, c, d in np.random.default_rng(seed).uniform(0.3, 1.0, (n, 4)) * [1, 6, 1, 6]], axis=1)
    ref_q = np.column_stack([0.42 * s, 1.2 + 0.03 * np.sin(2 * np.pi * s + 0.4), wave(0.5, 7, 1)])
    ref_v = np.column_stack([0.9 + 0.1 * np.cos(2 * np.pi * s + 1.1), 0.2 * np.sin(2 * np.pi * s), wave(2.0, 7, 2)])

    def lookup(samples, phase, how="right"):                              # the reference read at phases, (N, 9)
        if how == "unwrapped, held":                                      # phases never wrapped into [0, 1)
            return np.stack([np.interp(phase, s, col) for col in samples.T], axis=1)
        if how == "truncated":                                            # int() rounds a negative phase up
            position = phase * K
            k = position.astype(int)
            w = (position - k)[:, None]
            return (1 - w) * samples[k % K] + w * samples[(k + 1) % K]
        if how != "unwrapped":
            phase = np.mod(phase, 1.0)
        if how == "held":                                                 # the last sample held up to phase 1
            return np.stack([np.interp(phase, s, col) for col in samples.T], axis=1)
        position = phase * (K - 1 if how == "k-1" else K)
        k = np.minimum(np.floor(position).astype(int), K - 1)
        w = (position - k)[:, None]
        if how == "nearest":
            return samples[np.rint(position).astype(int) % K]
        if how == "floor":
            return samples[k]
        if how == "reversed":
            w = 1 - w
        return (1 - w) * samples[k] + w * samples[(k + 1) % K]

    terms = {  # the right reward, and the reward with one named mistake, of walkers (q, v) against (rq, rv)
        "right": lambda q, v, rq, rv: library_reward(q[:, 2:9], rq[:, 2:9], v[:, 0], rv[:, 0], q[:, 1], rq[:, 1],
                                                     v[:, 2:9], rv[:, 2:9])[0],
        "the pose includes the torso's pitch, qpos[:, 2], as well as the six joints":
            lambda q, v, rq, rv: library_reward(q[:, 3:9], rq[:, 3:9], v[:, 0], rv[:, 0], q[:, 1], rq[:, 1],
                                                v[:, 2:9], rv[:, 2:9])[0],
        "the pose term compares the seven angles, qpos[:, 2:9]: x is how far the walker has gone and z its height":
            lambda q, v, rq, rv: library_reward(q[:, 1:9], rq[:, 1:9], v[:, 0], rv[:, 0], q[:, 1], rq[:, 1],
                                                v[:, 2:9], rv[:, 2:9])[0],
        "the pose term compares the seven angles, qpos[:, 2:9], not x, the distance travelled":
            lambda q, v, rq, rv: library_reward(q[:, 0:9], rq[:, 0:9], v[:, 0], rv[:, 0], q[:, 1], rq[:, 1],
                                                v[:, 2:9], rv[:, 2:9])[0],
        "the speed is qvel[:, 0], the forward rate of x; qpos[:, 0] is the distance travelled":
            lambda q, v, rq, rv: library_reward(q[:, 2:9], rq[:, 2:9], q[:, 0], rq[:, 0], q[:, 1], rq[:, 1],
                                                v[:, 2:9], rv[:, 2:9])[0],
        "the height term compares the torso's height z, qpos[:, 1], not its rate":
            lambda q, v, rq, rv: library_reward(q[:, 2:9], rq[:, 2:9], v[:, 0], rv[:, 0], v[:, 1], rv[:, 1],
                                                v[:, 2:9], rv[:, 2:9])[0],
        "the rates term compares the rates of the seven angles, qvel[:, 2:9], not the angles themselves":
            lambda q, v, rq, rv: library_reward(q[:, 2:9], rq[:, 2:9], v[:, 0], rv[:, 0], q[:, 1], rq[:, 1],
                                                q[:, 2:9], rq[:, 2:9])[0],
        "the rates term compares the rates of the seven angles, qvel[:, 2:9], not those of x and z as well":
            lambda q, v, rq, rv: library_reward(q[:, 2:9], rq[:, 2:9], v[:, 0], rv[:, 0], q[:, 1], rq[:, 1],
                                                v[:, 0:9], rv[:, 0:9])[0],
        "all four terms of the table: pose, speed, height and rates":
            lambda q, v, rq, rv: sum(library_reward(q[:, 2:9], rq[:, 2:9], v[:, 0], rv[:, 0], q[:, 1], rq[:, 1],
                                                    v[:, 2:9], rv[:, 2:9])[1][k] for k in ("pose", "speed")),
        "the scales are upside down: a term falls to weight / e when the squared error reaches the table's last "
        "column, so the exponent is minus the squared error divided by that number":
            lambda q, v, rq, rv: (0.6 * np.exp(-0.5 * ((q[:, 2:9] - rq[:, 2:9]) ** 2).sum(1))
                                  + 0.2 * np.exp(-0.1 * (v[:, 0] - rv[:, 0]) ** 2)
                                  + 0.1 * np.exp(-0.025 * (q[:, 1] - rq[:, 1]) ** 2)
                                  + 0.1 * np.exp(-10.0 * ((v[:, 2:9] - rv[:, 2:9]) ** 2).sum(1))),
        "the pose and rates errors are sums of the seven squared errors, not their means":
            lambda q, v, rq, rv: (0.6 * np.exp(-2.0 * ((q[:, 2:9] - rq[:, 2:9]) ** 2).mean(1))
                                  + 0.2 * np.exp(-10.0 * (v[:, 0] - rv[:, 0]) ** 2)
                                  + 0.1 * np.exp(-40.0 * (q[:, 1] - rq[:, 1]) ** 2)
                                  + 0.1 * np.exp(-0.1 * ((v[:, 2:9] - rv[:, 2:9]) ** 2).mean(1))),
        "the weights are 0.6 for the pose, 0.2 for the speed, 0.1 for the height and 0.1 for the rates":
            lambda q, v, rq, rv: (0.2 * np.exp(-2.0 * ((q[:, 2:9] - rq[:, 2:9]) ** 2).sum(1))
                                  + 0.6 * np.exp(-10.0 * (v[:, 0] - rv[:, 0]) ** 2)
                                  + 0.1 * np.exp(-40.0 * (q[:, 1] - rq[:, 1]) ** 2)
                                  + 0.1 * np.exp(-0.1 * ((v[:, 2:9] - rv[:, 2:9]) ** 2).sum(1))),
        "square each angle's error, then add: squaring the sum lets errors of opposite signs cancel":
            lambda q, v, rq, rv: (0.6 * np.exp(-2.0 * (q[:, 2:9] - rq[:, 2:9]).sum(1) ** 2)
                                  + 0.2 * np.exp(-10.0 * (v[:, 0] - rv[:, 0]) ** 2)
                                  + 0.1 * np.exp(-40.0 * (q[:, 1] - rq[:, 1]) ** 2)
                                  + 0.1 * np.exp(-0.1 * (v[:, 2:9] - rv[:, 2:9]).sum(1) ** 2)),
        "square the errors: the table's errors are squared errors, not absolute ones":
            lambda q, v, rq, rv: (0.6 * np.exp(-2.0 * np.abs(q[:, 2:9] - rq[:, 2:9]).sum(1))
                                  + 0.2 * np.exp(-10.0 * np.abs(v[:, 0] - rv[:, 0]))
                                  + 0.1 * np.exp(-40.0 * np.abs(q[:, 1] - rq[:, 1]))
                                  + 0.1 * np.exp(-0.1 * np.abs(v[:, 2:9] - rv[:, 2:9]).sum(1))),
        "each term decays exponentially, weight × exp(-squared error / scale), and so never goes below 0: not "
        "weight × (1 - squared error / scale), which falls linearly":
            lambda q, v, rq, rv: (0.6 * (1 - 2.0 * ((q[:, 2:9] - rq[:, 2:9]) ** 2).sum(1))
                                  + 0.2 * (1 - 10.0 * (v[:, 0] - rv[:, 0]) ** 2)
                                  + 0.1 * (1 - 40.0 * (q[:, 1] - rq[:, 1]) ** 2)
                                  + 0.1 * (1 - 0.1 * ((v[:, 2:9] - rv[:, 2:9]) ** 2).sum(1))),
        "each term decays exponentially, weight × exp(-squared error / scale): not linearly, cut off at 0":
            lambda q, v, rq, rv: (0.6 * np.maximum(0, 1 - 2.0 * ((q[:, 2:9] - rq[:, 2:9]) ** 2).sum(1))
                                  + 0.2 * np.maximum(0, 1 - 10.0 * (v[:, 0] - rv[:, 0]) ** 2)
                                  + 0.1 * np.maximum(0, 1 - 40.0 * (q[:, 1] - rq[:, 1]) ** 2)
                                  + 0.1 * np.maximum(0, 1 - 0.1 * ((v[:, 2:9] - rv[:, 2:9]) ** 2).sum(1))),
        "the rates term compares the rates of the seven angles, qvel[:, 2:9]: the torso's pitch rate, qvel[:, 2], as "
        "well as the six joints'":
            lambda q, v, rq, rv: library_reward(q[:, 2:9], rq[:, 2:9], v[:, 0], rv[:, 0], q[:, 1], rq[:, 1],
                                                v[:, 3:9], rv[:, 3:9])[0],
        "the height term falls to weight / e when the squared error reaches 0.025 m² (that is 16 cm off): divide the "
        "squared error by 0.025, not by 0.16":
            lambda q, v, rq, rv: (0.6 * np.exp(-((q[:, 2:9] - rq[:, 2:9]) ** 2).sum(1) / 0.5)
                                  + 0.2 * np.exp(-(v[:, 0] - rv[:, 0]) ** 2 / 0.1)
                                  + 0.1 * np.exp(-(q[:, 1] - rq[:, 1]) ** 2 / 0.16)
                                  + 0.1 * np.exp(-((v[:, 2:9] - rv[:, 2:9]) ** 2).sum(1) / 10.0)),
        "the speed term falls to weight / e when the squared error reaches 0.1 (m/s)² (that is 0.32 m/s off): divide "
        "the squared error by 0.1, not by 0.32":
            lambda q, v, rq, rv: (0.6 * np.exp(-((q[:, 2:9] - rq[:, 2:9]) ** 2).sum(1) / 0.5)
                                  + 0.2 * np.exp(-(v[:, 0] - rv[:, 0]) ** 2 / 0.32)
                                  + 0.1 * np.exp(-(q[:, 1] - rq[:, 1]) ** 2 / 0.025)
                                  + 0.1 * np.exp(-((v[:, 2:9] - rv[:, 2:9]) ** 2).sum(1) / 10.0)),
        "the speed and height terms divide the squared error by the table's last column, 0.1 (m/s)² and 0.025 m², "
        "not by the distances off, 0.32 m/s and 0.16 m":
            lambda q, v, rq, rv: (0.6 * np.exp(-((q[:, 2:9] - rq[:, 2:9]) ** 2).sum(1) / 0.5)
                                  + 0.2 * np.exp(-(v[:, 0] - rv[:, 0]) ** 2 / 0.32)
                                  + 0.1 * np.exp(-(q[:, 1] - rq[:, 1]) ** 2 / 0.16)
                                  + 0.1 * np.exp(-((v[:, 2:9] - rv[:, 2:9]) ** 2).sum(1) / 10.0)),
        "the speed and height scales are swapped: the speed term divides by 0.1 (m/s)², the height term by 0.025 m²":
            lambda q, v, rq, rv: (0.6 * np.exp(-((q[:, 2:9] - rq[:, 2:9]) ** 2).sum(1) / 0.5)
                                  + 0.2 * np.exp(-(v[:, 0] - rv[:, 0]) ** 2 / 0.025)
                                  + 0.1 * np.exp(-(q[:, 1] - rq[:, 1]) ** 2 / 0.1)
                                  + 0.1 * np.exp(-((v[:, 2:9] - rv[:, 2:9]) ** 2).sum(1) / 10.0)),
        "the reward is the sum of the four terms (at most 1, the sum of the weights), not their mean":
            lambda q, v, rq, rv: library_reward(q[:, 2:9], rq[:, 2:9], v[:, 0], rv[:, 0], q[:, 1], rq[:, 1],
                                                v[:, 2:9], rv[:, 2:9])[0] / 4,
    }
    lookups = {
        "right": None,
        "nearest": "you read the nearest sample: between two samples, interpolate on the straight line between them",
        "floor": "you read the sample at or before the phase: interpolate between it and the next one",
        "held": "between the last sample and phase 1 you held the last sample: there the reference runs on, on the "
                "line from the last sample to the next cycle's first, sample 0",
        "k-1": "sample k sits at the phase k / K (K samples per cycle, and phase 1 is the next cycle's sample 0), not "
               "at k / (K - 1)",
        "reversed": "the interpolation weights are the wrong way round: a fraction w of the way from sample k to "
                    "sample k + 1, the reference is (1 - w) × sample k + w × sample k + 1",
        "unwrapped": "a phase is in cycles and repeats every cycle: wrap it into [0, 1) (np.mod(phase, 1.0)) before "
                     "you read the samples",
        "truncated": "int() and astype(int) round towards zero, not down: a negative phase (here -0.21, 2.52 samples "
                     "before the cycle's start) then reads the wrong two samples with a negative weight. Round down "
                     "with np.floor, or wrap the phase into [0, 1) first, with np.mod(phase, 1.0)",
    }
    lookups["unwrapped, held"] = lookups["unwrapped"]

    phase = np.array([0.0, 0.37, 0.5417, 0.96, 1.29, -0.21, 2.04, 0.75])    # between samples, past the last, < 0, > 1
    q = lookup(ref_q, phase) + rng.normal(0.0, 0.12, (8, 9))                # every walker a little off, differently
    v = lookup(ref_v, phase) + rng.normal(0.0, 0.3, (8, 9))
    want = terms["right"](q, v, lookup(ref_q, phase), lookup(ref_v, phase))
    try:
        got = fn(q.copy(), v.copy(), phase.copy(), ref_q.copy(), ref_v.copy())
    except IndexError as err:
        raise AssertionError(f"an index ran past the samples ({err}): a phase repeats every cycle (wrap it into "
                             "[0, 1)), and the sample after the last is the next cycle's first, sample 0")
    assert got is not None, "return the reward, an array (N,)"
    got = np.asarray(got, dtype=float)
    assert got.shape == (8,), f"one reward per walker: an array (N,), here (8,); got shape {got.shape}"
    assert np.all(np.isfinite(got)), "the reward contains NaN or inf"
    if np.any(got > 1 + 1e-9):
        raise AssertionError("the reward is never more than 1, the sum of the weights: each term decays from its weight "
                             "as its squared error grows (a negative exponent)")
    for how, lookup_message in lookups.items():                           # every named mistake, and every pair
        for term_message, reward in terms.items():
            if how == "right" and term_message == "right":
                continue
            wrong = reward(q, v, lookup(ref_q, phase, how), lookup(ref_v, phase, how))
            if np.allclose(got, wrong, atol=1e-9) and not np.allclose(wrong, want, atol=1e-9):
                raise AssertionError("; and ".join(m for m in (lookup_message, term_message) if m and m != "right"))
    assert np.allclose(got, want, atol=1e-9), (
        f"not the four terms of the table against the reference at each walker's phase: expected {want.round(4)}, "
        f"got {got.round(4)}")
""",
    r"""
def my_reward_at_phase(qpos, qvel, phase, ref_qpos, ref_qvel):
    K = len(ref_qpos)
    position = np.mod(np.asarray(phase, dtype=float), 1.0) * K      # in samples, wrapped into [0, K)
    k = np.minimum(np.floor(position).astype(int), K - 1)            # the sample at or before the phase
    w = (position - k)[:, None]                                      # the fraction of the way to the next one
    after = (k + 1) % K                                              # after the last sample: the next cycle's first
    q_ref = (1 - w) * ref_qpos[k] + w * ref_qpos[after]
    v_ref = (1 - w) * ref_qvel[k] + w * ref_qvel[after]
    q, v = np.asarray(qpos), np.asarray(qvel)
    pose = 0.6 * np.exp(-((q[:, 2:9] - q_ref[:, 2:9]) ** 2).sum(axis=1) / 0.5)     # pitch and the six joints
    speed = 0.2 * np.exp(-(v[:, 0] - v_ref[:, 0]) ** 2 / 0.1)                     # forward speed
    height = 0.1 * np.exp(-(q[:, 1] - q_ref[:, 1]) ** 2 / 0.025)                  # torso height
    rates = 0.1 * np.exp(-((v[:, 2:9] - v_ref[:, 2:9]) ** 2).sum(axis=1) / 10.0)  # the seven angles' rates
    return pose + speed + height + rates
""", "my_reward_at_phase")

CELLS.append(md(r"""
The package's reward has the same four terms, written with the scales (one over the table's last column) as
numbers; `TrackingWalker` below reads the reference at a phase as the exercise does (`_periodic_interp`):
"""))

CELLS.append(src("envs.walker", "tracking_reward"))

CELLS.append(md(r"""
**Starting and stopping episodes.** `TrackingWalker` is Part 14's `VecWalker` with three methods replaced:

* `reward`: `tracking_reward` of the state the step reached, against the reference at the phase it reached;
* `_reset`: **reference-state initialisation**. The clock starts at a uniformly drawn phase, and the walker starts in
  the reference's state at that phase (positions and velocities), plus a little noise. From the first episode on,
  the policy meets every part of the motion, the landing and the swing alike, instead of having to discover the
  later parts of a cycle by first mastering the earlier ones;
* `_healthy`: besides falling, an episode ends when the summed squared pose error reaches `max_pose_error`
  (1 rad², where the pose term has fallen to $0.6\,e^{-2} \approx 0.08$): the walker has **lost the reference**, and
  what it would do next teaches nothing about the motion.

`render` draws the reference's pose as a see-through white ghost, in front of the walker.
"""))

CELLS.append(src("envs.walker", "_periodic_interp", "TrackingWalker", "make_tracking_walker"))

CELLS.append(code(r"""
env = TrackingWalker(64, track_ref, seed=3)
env.reset()
print("where 64 fresh episodes start, phases counted in tenths of the cycle:",
      np.histogram(env.phase, bins=10, range=(0, 1))[0])

rng = np.random.default_rng(0)                           # a policy that knows nothing: random torques
lengths, ends, steps = [], [], np.zeros(64, dtype=int)
for _ in range(300):
    _, _, terminated, truncated, _ = env.step(rng.uniform(-1, 1, (64, 6)))
    steps += 1
    for i in np.flatnonzero(terminated | truncated):
        lengths.append(steps[i])
        ends.append("lost the reference" if env.lost[i] else "fell" if terminated[i] else "ran out of time")
        steps[i] = 0
print(f"random torques, 300 control steps in 64 walkers: {len(lengths)} episodes, {np.mean(lengths):.1f} steps "
      f"({1000 * env.dt * np.mean(lengths):.0f} ms) long on average; how they ended: "
      + ", ".join(f"{name} {ends.count(name)}" for name in sorted(set(ends))))
"""))

CELLS.append(md(r"""
**What to notice.** Fresh episodes start all over the cycle: every tenth of it gets some of the 64 starts. A policy
that knows nothing loses the reference within a few control steps (under a tenth of a second), every time, long before
it could fall: early termination keeps such a policy's experience on the motion, and every episode is short until the
policy learns to stay on it.

**Training.** PPO as in Part 14, with notebook 4's walker settings and a smaller learning rate (1e-4 instead of 3e-4;
the settings are printed below from the file), for 5,000,000 steps. That is too long for this notebook, so the policy ships in `checkpoints/walker_track.pt`; `TRAIN = True`
retrains it with the same settings and seed.
"""))

CELLS.append(code(r"""
import textwrap                                              # to print long settings in lines
from r101.learn.ppo import ppo_train

if TRAIN:
    track_steps = scaled(track_config["total_steps"], 20_000)
    print(f"Training the tracking policy: {track_steps:,} PPO steps in {track_config['n_envs']} walkers, one CPU "
          f"thread, seed {track_config['seed']} (the shipped file's {track_config['total_steps']:,} steps took "
          f"{track_metrics['train_seconds']:,} s of wall time on the machine that built it, under load)...")
    track_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    start = time.time()
    track_env = TorchEnv(make_tracking_walker(track_config, track_ref, track_config["n_envs"], seed=track_config["seed"]),
                         "cpu")
    track_model, track_norm = ppo_train(track_env, track_steps, seed=track_config["seed"], **track_config["ppo"])[:2]
    torch.set_num_threads(track_threads)
    print(f"done in {time.time() - start:.0f} s; the numbers printed below are the shipped file's")
else:
    print(f"walker_track.pt (loaded above): {track_config['total_steps']:,} PPO steps, {track_config['n_envs']} "
          f"walkers, seed {track_config['seed']}")
    print(textwrap.fill(f"PPO settings {track_config['ppo']}", 116, subsequent_indent="   "))

m = track_metrics
print(f"measured by the training script on {m['episodes']} episodes of {track_config['episode_steps']} control steps:")
print(f"  reward per step {m['track_reward']:.3f} of at most 1: pose {m['terms']['pose']:.3f} of 0.6, speed "
      f"{m['terms']['speed']:.3f} of 0.2, height {m['terms']['height']:.3f} of 0.1, rates {m['terms']['rates']:.3f} of 0.1")
print(f"  forward speed {m['speed']:.3f} m/s against the reference's {m['reference_speed']:.3f} m/s")
print(f"  episodes run to their end: {100 * m['no_fall']:.0f}%; fell {100 * m['fell']:.0f}%, lost the reference "
      f"{100 * m['lost']:.0f}%")
print(textwrap.fill("  RMS error (rad; height in m): " + ", ".join(f"{name.replace('_', ' ')} {value:.3f}"
                                                                      for name, value in m["rms_error"].items()),
                    116, subsequent_indent="    "))
print(f"  each foot lands every {m['gait']['period']:.2f} s (one gait cycle); mirror errors (each joint against the other "
      f"leg's half a cycle later) hip {m['gait']['mirror_hip']:.3f}, knee {m['gait']['mirror_knee']:.3f}, ankle {m['gait']['mirror_ankle']:.3f} rad")

meets = lambda r, s, n: r >= 0.6 and 0.8 <= s <= 1.2 and n >= 0.8    # the acceptance bars of tools/train/nb5_walker.py
for lr, runs in m["candidates"].items():
    if lr != "source":
        print(f"{lr}, seeds {runs['seeds']}: every bar met on {sum(meets(*r) for r in runs['acceptance'])} of "
              f"{len(runs['acceptance'])} seeds; (reward, speed ratio, share run to the end) per seed:")
        print("   " + ", ".join(str(tuple(r)) for r in runs["acceptance"]))

print("\nthe gaits the files store:   speed (m/s)  step ratio  mirror hip/knee/ankle (rad)  effort")
for name in ("walker_nominal.pt", "walker_no_symmetry.pt", "walker_track.pt"):
    stored = hub.load_checkpoint(name)["metrics"]
    gait = stored.get("gait", stored)                    # the tracking file nests its gait measures
    print(f"  {name:22s}      {gait['speed']:.2f}        {gait['step_ratio']:.2f}        "
          f"{gait['mirror_hip']:.3f} / {gait['mirror_knee']:.3f} / {gait['mirror_ankle']:.3f}         {gait['effort']:.2f}")
"""))

CELLS.append(md(r"""
**What to notice**

* The policy tracks closely: about 0.98 of a possible 1 per step, each term near its weight, joint errors of a few
  hundredths of a radian, the reference's speed to about 1%, and no episode lost or fallen.
* **Symmetry without a symmetry loss.** Part 14's walker limped without its symmetry loss (`walker_no_symmetry`
  in the last printed table: short steps with one leg, large mirror errors), because its walking reward said nothing
  about how the legs share the work. The tracking policy was trained with no symmetry loss and steps nearly evenly,
  like `walker_nominal`. The symmetry now comes from the reference instead of from a loss: the reference moves both
  legs alike because the walker it was recorded from was trained with that loss.
* **It works harder** than the walk it imitates (the effort column: the mean of Σ (τ / limit)² over the joints): the
  slowed motion asks more of the motors, and the tracking reward has no term for effort.
* **The learning rate mattered**, and the file records it (the two rows of candidates). At Part 14's 3e-4 the final
  policy met the acceptance bars (reward per step at least 0.6, speed within 20%, 80% of episodes run to the end)
  on one seed of four: two of the others ran none of their acceptance episodes to the end. At 1e-4 all four met them.
  The training logs, summarised in `tools/train/README.md`, add that a smaller learning rate makes a collapse during
  training rarer, not impossible: one 1e-4 seed lost the reference in most of its training episodes for a while late
  in the run and then recovered, so a rerun may land differently. The shipped policy is the 1e-4 seed printed above,
  chosen (the README says) by a rule fixed before the candidates were measured.

Now watch it walk, with the reference drawn as the ghost: the reference's pose at the walker's phase, its torso put
at the walker's own forward position, so the ghost shows errors of pose, not of position. Two gait cycles, after four
seconds of walking, at half speed. The walker moves to the
right; orange is its right leg, nearer the camera, blue its left.
"""))

CELLS.append(code(r"""
def track_act(obs):
    '''The tracking policy's mean action for observations (N, 19).'''
    with torch.no_grad():
        return track_model.act(track_norm(torch.as_tensor(obs, dtype=torch.float32)), deterministic=True)[0].numpy()

env = make_tracking_walker(track_config, track_ref, 1, seed=8675309)
obs = env.reset()
for _ in range(500):                                         # 4 s of walking first: the start is behind it
    obs = env.step(track_act(obs))[0]
frames, track_log = [], {"q": [], "q_ref": [], "terms": [], "pose_error": [], "contact": []}
for k in range(300):                                         # two gait cycles of 150 control steps
    obs = env.step(track_act(obs))[0]
    track_log["q"].append(env.datas[0].qpos[2:9].copy())
    track_log["q_ref"].append(env.reference_pose(env.phase[0])[2:9])
    track_log["terms"].append([env.last_terms[name][0] for name in ("pose", "speed", "height", "rates")])
    track_log["pose_error"].append(env.pose_error[0])
    track_log["contact"].append(env.foot_contacts()[0])     # [right, left] foot on the floor
    if k % 4 == 0:                                           # a frame every 4 steps (32 ms)
        frames.append(env.render(0))
track_log = {name: np.array(values) for name, values in track_log.items()}
print(f"{len(frames)} frames; over these two cycles the summed squared pose error stays between "
      f"{track_log['pose_error'].min():.4f} and {track_log['pose_error'].max():.4f} rad²")
show_video(frames, fps=16, width=480)                        # 16 frames per second: half speed
"""))

CELLS.append(code(r"""
def track_landings(down, min_air=8):
    '''The control steps at which a foot lands, from down (T,) bool (the foot on the floor after each step), cleaned
    as gait_measures does: first gaps shorter than min_air steps are filled (a foot that bounces as it lands), then
    touches shorter than min_air are removed (a foot that brushes the floor as it swings).'''
    down = np.array(down, dtype=bool)
    for brief in (False, True):                                # the short gaps first, then the short touches
        start = 0
        for k in range(1, len(down) + 1):
            if k == len(down) or down[k] != down[start]:       # a run of equal values ends at k
                if down[start] == brief and k - start < min_air:
                    down[start:k] = not brief
                start = k
    return np.flatnonzero(down[1:] & ~down[:-1]) + 1

t = track_ref["dt"] * np.arange(1, 301)                        # the 300 control steps of the clip
fig, (a, b) = plt.subplots(1, 2, figsize=(12, 3.3))
for k, (column, name) in enumerate([(2, "right knee"), (1, "right hip")]):   # q: pitch, right hip, knee, ankle, left ...
    a.plot(t, track_log["q"][:, column], color=PALETTE[k], label=f"{name}, walker")
    a.plot(t, track_log["q_ref"][:, column], color=PALETTE[k], ls="--", lw=1.5, label=f"{name}, reference")
finish(a, "Two gait cycles: walker against reference", "time (s)", "angle (rad)", legend=False)
a.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=8)
for k, (name, weight) in enumerate([("pose", 0.6), ("speed", 0.2), ("height", 0.1), ("rates", 0.1)]):
    b.plot(t, track_log["terms"][:, k], color=PALETTE[k], label=name)
    b.axhline(weight, color=PALETTE[k], ls=":", lw=1)
landed = np.sort(np.concatenate([track_landings(track_log["contact"][:, foot]) for foot in (0, 1)]))
for k in landed:
    b.axvline(t[k], color=MUTED, lw=1, ls="--", label="a foot lands" if k == landed[0] else None)
finish(b, "The reward's terms, each against its weight (dotted)", "time (s)", "reward per step", legend=False)
b.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=8)
plt.tight_layout(); plt.show()
"""))

CELLS.append(md(r"""
**What to notice.** In the clip the see-through ghost and the walker move as one, so closely that the walker
mostly shows through it, paler; it shows where a limb is slightly off, for instance the right knee folding a little further than the reference's at the top of its swing (in the plot,
the solid knee curve peaks above the dashed one). Otherwise the walker's knee and hip lie on the reference's dashed
curves, and the reward's terms stay close to their weights. The rates term dips in short spikes, the deepest each
where a foot lands (the dashed lines, every 0.6 s: the two feet in turn): an impact makes the joint velocities jump.

**What it has not learned.** Every training episode started *inside* the motion, in the reference's own state. Start
the walkers from Part 14's standing pose instead (at a random phase of the clock), with the termination on a lost
reference switched off, so that only a fall ends an episode:
"""))

CELLS.append(code(r"""
class TrackStandingStart(TrackingWalker):
    # a TrackingWalker whose episodes start in Part 14's standing pose (at a random phase of the clock), not in the
    # reference's state
    def _reset(self, i):
        VecWalker._reset(self, i)

print("32 walkers × 600 control steps (4.8 s): about 4 to 6 s on the build machine's CPU, under load (a laptop may differ)")
env = TrackStandingStart(32, track_ref, max_pose_error=np.inf, seed=31)    # no episode ends by losing the reference
obs, alive = env.reset(), np.ones(32, dtype=bool)
reward, steps, fell_after = np.zeros(32), np.zeros(32), []
for k in range(scaled(600, 60)):
    obs, r, terminated, truncated, _ = env.step(track_act(obs))
    reward += np.where(alive, r, 0.0)
    steps += alive
    fell_after += [env.dt * (k + 1)] * int((alive & terminated).sum())
    alive &= ~(terminated | truncated)
print(f"from standing: {len(fell_after)} of 32 fell" + (f", after {np.mean(fell_after):.2f} s on average" if fell_after else "")
      + (f"; the {alive.sum()} others earned {reward[alive].sum() / steps[alive].sum():.2f} per step" if alive.any() else ""))

for seed in range(20):                                       # the first standing start that does not fall in 2 s
    env = TrackStandingStart(1, track_ref, max_pose_error=np.inf, seed=seed)
    obs, frames = env.reset(), [env.render(0)]
    for k in range(250):
        obs, _, terminated, _, _ = env.step(track_act(obs))
        if terminated[0]:
            break
        if k % 4 == 3:
            frames.append(env.render(0))
    if not terminated[0]:
        break
print(f"a standing start that catches up (seed {seed}): {len(frames)} frames of its first 2 s, at half speed")
show_video(frames, fps=16, width=480)
"""))

CELLS.append(md(r"""
**What to notice.** From standing, a share of the walkers fall, and those that do not take a while to fall into step:
the policy knows the motion only from inside it, because that is all it ever saw. In the clip the ghost, now clearly
a figure of its own, is already walking while the walker stands; the walker lurches and catches up with it. Getting
from standing into a walk would be a motion of its own to learn.

It was also trained on one motion at one tempo. Play the same poses at other tempos (a cycle of 0.8 to 1.6 s instead
of 1.2) and ask it to follow:
"""))

CELLS.append(code(r"""
tempo_steps, tempo_n = scaled(500, 50), 8
tempo_unmeasured = False                                     # a tempo whose landings could not be measured
print(f"5 tempos × {tempo_n} walkers × {tempo_steps} control steps: about 4 to 6 s on the build machine's CPU, under load (a laptop may differ)")
print(f"{'cycle':6s}   {'reference speed':>15s}   {'policy speed':>12s}   {'each foot lands every':>21s}   {'stride':>6s}   "
      f"{'reward per step':>15s}   lost the reference")
for slow in (1.0, 1.25, 1.5, 1.75, 2.0):                     # the source walk played this many times slower
    tempo = dict(track_ref, period=track_ref["source_period"] * slow, qvel=track_ref["qvel"] * track_ref["slow"] / slow)
    env = make_tracking_walker(track_config, tempo, tempo_n, seed=4242)
    obs, alive = env.reset(), np.ones(tempo_n, dtype=bool)
    reward, distance, steps, lost = np.zeros(tempo_n), np.zeros(tempo_n), np.zeros(tempo_n, dtype=int), 0
    tempo_contacts, tempo_x = [], []                         # each step's foot contacts and torso x
    for _ in range(tempo_steps):
        x_before = env.x_position()
        obs, r, terminated, truncated, info = env.step(track_act(obs))
        reward += np.where(alive, r, 0.0)
        distance += np.where(alive, info["final_x"] - x_before, 0.0)
        steps += alive
        lost += int((env.lost & alive).sum())
        alive &= ~(terminated | truncated)
        tempo_contacts.append(env.foot_contacts()); tempo_x.append(env.x_position())
    tempo_contacts, tempo_x = np.array(tempo_contacts), np.array(tempo_x)
    tempo_periods, tempo_strides = [], []                    # same foot, landing to landing, while alive
    for i in range(tempo_n):
        for foot in (0, 1):
            landed = track_landings(tempo_contacts[:steps[i], i, foot])
            tempo_periods += list(env.dt * np.diff(landed)); tempo_strides += list(np.diff(tempo_x[landed, i]))
    tempo_landing = f"{np.median(tempo_periods):.2f} s" if tempo_periods else "(none)"   # fast mode: no whole cycle
    tempo_stride = f"{np.median(tempo_strides):.2f} m" if tempo_strides else "(none)"
    print(f"{float(tempo['period']):.2f} s   {tempo['qvel'][:, 0].mean():11.2f} m/s   "
          f"{distance.sum() / (steps.sum() * env.dt):8.2f} m/s   {tempo_landing:>21s}   {tempo_stride:>6s}   "
          f"{reward.sum() / steps.sum():15.2f}   {lost:>13d} of {tempo_n}")
    tempo_unmeasured = tempo_unmeasured or not tempo_periods
if tempo_unmeasured:                                         # only when the run is cut short (fast mode)
    print(f"(none): in these runs of {tempo_steps} control steps ({tempo_steps * env.dt:.2f} s, less than a cycle) no foot "
          "lands twice,\n        so there is no time between landings to print, and no stride; fast mode shortens the run")
"""))

CELLS.append(md(r"""
**What to notice.** The policy steps in time with each clock: each foot lands once per cycle, at every tempo (at the
slowest a little early, every 1.58 s against the clock's 1.60). But it keeps walking at about the speed it learned,
about 0.8 to 0.9 m/s, whatever the reference's speed: so given a faster clock it takes shorter strides, given a
slower one longer strides (the stride column, the distance its torso travels in one cycle), and its reward falls the
further the tempo is from 1.2 s. At 1.6 s per cycle every walker loses the reference. One reference gives one
motion. The systems of 21.8 train on thousands of clips, so that a single policy can follow motions it has never
seen.

**The same recipe, at full scale.** Every step of this section has a counterpart on real humanoids:

* **Human motion instead of a robot's own walk.** H2O (He et al., 2024) used the AMASS motion-capture collection,
  about 40 hours of human motion; ASAP (He et al., 2025) reconstructed human motion from ordinary videos.
* **Retargeting**: a human's motion does not fit a robot with other limb lengths, joints and limits, so it is mapped
  onto the robot's skeleton first (H2O by inverse kinematics, as in Part 4), and clips the robot cannot follow are
  dropped (H2O kept only those its simulated tracker could follow).
* **Domain randomisation** (Part 15): masses, frictions, motor strengths and delays drawn at random in simulation, so
  that the real robot is just one more variation. H2O, citing earlier work, calls it the key source of robustness.
* **A real robot**: H2O's policy ran on a Unitree H1 without any real-world training; ASAP's policies on a Unitree G1,
  after learning a correction for the difference between the simulator's and the real robot's response to its
  actions.

None of this was done for the walker of this section: its reference comes from a policy on the same simulated robot,
nothing was randomised, it has never been pushed, and it never left the simulator.
"""))

CELLS += quiz_cells("21.4",
    "A designer replaces the pose term 0.6 exp(−2 e), where e is the summed squared pose error, by 0.6 − 1.2 e, which "
    "matches it near e = 0. Episodes still end when e reaches 1 rad². Early in training the policy's pose errors are "
    "large. What is the most likely result?",
    ["Steps with large errors now earn negative rewards, so ending episodes early pays, and the policy learns to "
     "lose the reference",
     "Training is unchanged: the two terms agree near a perfect match, and that is the only region that matters "
     "once the policy has learned",
     "The policy learns faster, because the linear term keeps a strong slope far from the match, where the "
     "exponential term is almost flat",
     "The reward per step can now exceed 1 near a match, so the critic's values diverge and PPO's updates become "
     "unstable"], "A",
    "With 0.6 − 1.2 e the pose term of a step whose pose error is above 0.5 rad² earns less than nothing, and with "
    "the other terms small when the pose is far off, so does the step; early in training most steps are like that. "
    "A return is a sum over the steps alive, so the policy that ends its episodes soonest "
    "(here, by losing the reference on purpose) collects the least negative return: early termination turns from "
    "a help into a reward for failing. The exponential term is never negative, so every step alive adds something "
    "and this cannot happen. The two terms do agree near e = 0, but the policy only gets there if it survives the "
    "early phase. A strong slope far from the match is what lets one hopeless state dominate a batch's gradients; "
    "the exponential is flat there on purpose. And the linear term is largest, 0.6, at e = 0, like the "
    "exponential: the reward per step never exceeds 1.", shuffle=2)

# ------------------------------------------------------------------------------------------------------ 21.7
CELLS.append(md(r"""
## 21.7 Two rates

Part 19 built a model that looks at a camera image, reads a sentence and outputs a chunk of actions. Could such a
model also keep a humanoid upright? 21.2 says how fast it would have to be. A push changes the capture point
instantly, and from then on the capture point runs away as $e^{\omega t}$ until the controller moves the ZMP. If the
controller updates only every $T$ seconds, the push can land just after an update, and for up to $T$ seconds the ZMP
stays where it was, under the COM. By then the capture point is $e^{\omega T}$ times further out, so the largest push
that can still be caught by moving the ZMP to the toes is

$$J_\text{max}(T) = m\,\omega\,d\;e^{-\omega T},$$

21.4's capture-point bound, shrunk by $e^{-\omega T}$. Part 19's model stores how long it took to compute one chunk
when its files were written, measured on the machine that built them:
"""))

CELLS.append(code(r"""
import re                                               # to drop the build machine's bus address from a line
HUM_DEVICE_NAMES = {"cpu": "CPU", "cuda": "GPU"}
hum_vla_seconds = {}                                    # seconds per chunk, by head and device, as the files store them
for head in ("flow", "tokens"):
    stored = hub.load_checkpoint(f"tinyvla_{head}.pt")
    for device, measured in stored["metrics"]["inference"].items():
        hum_vla_seconds[f"{head} head, {HUM_DEVICE_NAMES[device]}"] = measured["seconds"]
    print(f"tinyvla_{head}.pt: {stored['metrics']['parameters']:,} parameters; one chunk of {stored['config']['horizon']} "
          "actions in " + ", ".join(f"{1000 * measured['seconds']:.1f} ms on the {HUM_DEVICE_NAMES[device]}"
                                    for device, measured in stored["metrics"]["inference"].items()))
for device, where in stored["metrics"]["inference_measured_on"].items():   # what each time was measured on
    print(f"  {HUM_DEVICE_NAMES[device]}: " + re.sub(r" \([^)]*PCI[^)]*\)", "", where.split(";")[0]))
"""))

CELLS.append(md(r"""
Now the arithmetic, for those times and for the rates two published humanoid systems state (from their own pages:
GR00T N1's two modules, and Helix's, whose slow model runs at 7 to 9 Hz; the slower end is used):
"""))

CELLS.append(code(r"""
J_instant = G1_CAPTURE_BOUND["forward"]
print(f"reacting at once, the capture point allows {J_instant:.1f} N·s forward")
rows = [("this simulation's joint PD (one step)", g1_model.opt.timestep),
        ("Helix, its fast policy (200 Hz)", 1 / 200), ("GR00T N1, System 1 (120 Hz)", 1 / 120),
        *[(f"Part 19's TinyVLA, {name}", seconds) for name, seconds in hum_vla_seconds.items()],
        ("GR00T N1, System 2 (10 Hz)", 1 / 10), ("Helix, its slow model (7 Hz)", 1 / 7)]
for name, wait in sorted(rows, key=lambda row: row[1]):
    print(f"{name:38s} answers every {1000 * wait:6.1f} ms: capture point × {np.exp(G1_OMEGA * wait):4.2f}, "
          f"largest push {J_instant * np.exp(-G1_OMEGA * wait):5.2f} N·s ({100 * np.exp(-G1_OMEGA * wait):3.0f}%)")

# the formula, checked against the pendulum itself: during the wait the ZMP stays under the starting COM
wait = 1 / 7
for factor in (0.99, 1.01):
    v0 = factor * J_instant * np.exp(-G1_OMEGA * wait) / G1_FACTS["mass"]   # the push's speed
    x_w, v_w = lipm_exact(0.0, v0, 0.0, G1_ZC, wait)                       # the wait, simulated exactly
    xi = capture_point(x_w, v_w, G1_ZC)
    print(f"{factor:.2f} × the 7 Hz limit: when the controller first acts, the capture point is "
          f"{1000 * (xi - G1_TOE_AHEAD):+.2f} mm from the toes: " + ("still catchable" if xi <= G1_TOE_AHEAD else "lost"))
"""))

CELLS.append(md(r"""
**What to notice.** At the simulator's 500 Hz, waiting costs about 1% of the push the robot can take, and the
published fast policies (120 and 200 Hz) cost 2 to 3%. Part 19's model is small (the printed number of
parameters) and quick: its flow head computes a chunk in about 20 ms on one CPU thread, which already costs close to a
tenth of the margin. Its token head decodes the chunk's numbers one at a time, a separate pass through the network
for each, and costs about a quarter on the CPU and more on the GPU (with a batch of one, the build machine's GPU was
slower than one CPU thread for that). The models that understand open-ended scenes are thousands of times larger
(Helix's slow model has 7 billion parameters) and answer 7 to 10 times a second: at those rates the robot could catch
only about 58 to 69% of the push it could otherwise survive (the 7 Hz and 10 Hz rows). And a robot that plays a
whole chunk before asking again reacts only once per chunk, later still. The pendulum agrees with the formula: just under the 7 Hz limit, the capture
point is still behind the toes when the controller first acts; just over it, it has passed them. The exponential of
21.2 makes speed the one thing a balance controller cannot do without.

So humanoids that use a large model split the work into two rates:

* a **slow** model that understands the scene and the instruction and says *what* to do (where to go, what to grasp,
  a chunk of future targets, as Part 17's action chunks do), a few to ten times a second;
* a **fast** controller that turns those targets into motor commands and keeps the robot upright, hundreds of times a
  second, with the PD loop of Part 6 underneath it (on many robots, running on the motor drivers themselves).

GR00T N1 (NVIDIA, 2025) pairs a vision-language module ("System 2") at 10 Hz with a diffusion-transformer action
module ("System 1") that outputs chunks of 16 actions and runs at 120 Hz. Helix (Figure, 2025) pairs a
7-billion-parameter vision-language model at 7 to 9 Hz with an 80-million-parameter policy at 200 Hz that turns the
slow model's output into continuous actions. Underneath, something still has to keep the robot on its feet hundreds
of times a second; on many humanoids today that is a learned whole-body controller trained to track motions, as in
21.6.
"""))

CELLS += quiz_cells("21.5",
    "A humanoid with its centre of mass 1.0 m high (ω = 3.1 per second) reacts to a push within a millisecond. A "
    "second robot, identical, runs the same balance logic inside a vision-language model that answers five times "
    "a second, so it may react 0.2 s late. Roughly how large a push can the second robot catch with its ankles, "
    "compared with the first?",
    ["About half: during the 0.2 s wait the capture point runs away from the ZMP by a factor of e^(ω·0.2), about 1.9",
     "About a hundredth or less: it updates two hundred times less often, and the push it can take scales with "
     "the rate",
     "The same: the largest push is set by the length of the foot and the height of the COM, not by the rate",
     "About 90%: the 0.2 s delay costs only the few centimetres the COM travels in that time, a small part of the "
     "foot"], "A",
    "During the wait the ZMP stays where it was, so the capture point obeys ξ̇ = ω (ξ − p) and grows by e^(ωT) = "
    "e^(3.1 × 0.2) ≈ 1.86 before the first reaction. To end up no further out than the toes it must start 1.86 times "
    "nearer, so the largest push is about 1/1.86 ≈ 54% of the immediate one. The foot and the COM height set the "
    "bound for an immediate reaction, and the delay multiplies it by e^(−ωT); the effect is exponential in the "
    "delay, not proportional to the rate, so it is nowhere near a hundredth. And the cost is not the distance the "
    "COM itself travels: it is how far the capture point runs, which grows exponentially.")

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
  all to its rebound over the heels. More damping in the legs alone raised it by about 70%.
* **Whole-body control** stacks tasks by priority, with Part 7's null-space projector in the simplest case; balance as
  a high-priority task made the hips go back by themselves. Real controllers solve a QP with contact forces, friction
  and limits.
* **Motion tracking** turns "how to move" into a reward: exponentials of the error to a reference, episodes that start
  anywhere on it and end when it is lost. PPO learned to follow the walker's reference closely, without a symmetry
  loss, but only at the tempo it was trained on; at scale the reference is human motion, retargeted, with the
  physics randomised.
* A humanoid runs on **two rates**: a slow model that understands, a fast controller that balances. The capture point's
  exponential sets how slow is too slow.

**Next: Part 22, the map.** Every Part of the course placed on the loop of Part 1, the cart-pole solved five ways on
one table, and a guide to when to derive and when to learn.
"""))
