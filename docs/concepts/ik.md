# Forward and inverse kinematics

Two directions of the same problem.

**Forward kinematics (FK)** — you know the joint angles, you want the tool position. This
is easy: apply each rotation down the chain and see where you end up. There is exactly one
answer, always.

**Inverse kinematics (IK)** — you know where you want the tool, you want the joint angles.
This is hard. There may be no answer, one answer, several answers, or infinitely many.

Blender animators use both constantly, usually without naming them: posing a bone chain by
hand is FK, dragging an IK handle is IK.

## Why robots need a different solver

Blender ships an IK solver, and it is good at what it was built for — character limbs,
where "looks right" is the acceptance test. Robots break three of its assumptions.

**Joint limits are hard, not soft.** A character's elbow bending slightly too far is a
rendering artefact. A robot joint driven past its stop is a pose the machine physically
cannot achieve, which makes the animation wrong in a way a client will notice.

**Singularities are real geometry.** At certain configurations a robot loses the ability
to move in some direction, and near them small tool movements demand enormous joint
movements. A character rig glosses over this. A robot rig that glosses over it produces
motion the machine cannot perform.

**Joints count turns.** A wrist at +400° differs from one at +40°, and unwinding matters
when a cable is attached. Solvers that wrap angles into a single turn throw that away.

Kinema uses [PyRoki](https://github.com/chungmin99/pyroki), a solver built for robots,
which treats all three correctly.

## Singularities

A **singularity** is a configuration where the robot loses a degree of freedom — where two
joint axes line up and, between them, can no longer produce motion in some direction.

The clearest example is a **fully extended arm**. Reach your own arm straight out and try
to move your hand further away without moving your shoulder. You cannot: at full extension
the arm has run out of that direction entirely.

Approaching a singularity, the maths gets violent. To move the tool a millimetre, joints
must swing through large angles, and as you get closer the required joint speed heads for
infinity. On a real machine this is an emergency stop. In an animation it is a wrist that
snaps round in a single frame.

Common singularities on a 6-DoF arm:

- **Full extension** — arm straight out, at the edge of its reach
- **Wrist alignment** — two wrist axes collinear, so they fight over the same rotation
- **Shoulder alignment** — the tool directly above or below the shoulder axis

What to do about them:

- **Route around.** Keep the tool path away from the edge of reach. Most singularities sit
  at the boundary of the workspace; staying comfortably inside it avoids them.
- **Watch for the tell.** Sudden fast joint motion for slow tool motion means you are near
  one.
- **Keyframe through.** If the shot must pass through, key on both sides and accept that
  the transit is fast — real robots do exactly this.

PyRoki handles singularities gracefully rather than blowing up: it prefers a small,
sensible joint motion over an exact solution when the exact one would require an absurd
one.

## Joint limits

A limited joint has a finite range. Continuous and other unbounded joints
can turn beyond a single revolution. With **Enforce Joint Limits** enabled,
Kinema applies the supplied bounds on import. The
[FK sliders](../tutorials/pose-fk.md) stop where the machine stops, and IK will not solve
through a limit.

This means an IK target you can see is not necessarily a target the robot can reach. When
it cannot, the tool stops short and the panel reports that the solve did not converge.
That is the rig telling you something true.

You can disable limits at import time. Do that only when you know the file's limits are
wrong — with them off, you can animate poses the real machine cannot achieve.

## Reach

A robot’s **workspace** is the set of points its tool can reach. Its shape
depends on link lengths, joint ranges, pinned axes and the requested tool
orientation. A reachable point may become unreachable when you turn the tool.
Try a different approach angle, move the base or release a held axis.

## Several ways to reach one pose

A six-axis arm can usually put its tool in one place, facing one way, up to eight different
ways: elbow up or elbow down, wrist flipped or not, base facing the target or swung round
behind. These are the robot's **configurations**. The solver lands on whichever is nearest
where the arm already was, which is usually what you want. But it's how a shot ends up with
the elbow on the wrong side of the robot.

**Find Solutions**, in the [Target (IK) panel](../reference/sidebar.md#configuration),
looks for the others. PyRoki converges to the solution nearest its starting point rather
than listing them all, so the others are *found*, not derived:

- start the solver from configurations scattered across the joint limits;
- keep the ones that reach the goal;
- fold away duplicates.

The search gives a lower bound. Step through results, watch the elbow
and wrist, then key or record the pose you want. If **Auto Config**
changes the configuration between two recordings, use a Joint move or
re-teach the endpoints in a common configuration before using Linear.

## Spare joints: rails and the elbow

A tool pose has six numbers, so a chain of six joints has, in general, a finite set of ways
to reach it. With more joints than that, the arm can reach one pose a continuous family of
ways. What the spare joint *is* decides the right control, so there are two.

**Held joints.** Most redundant robots in a cell are a six-axis arm on a rail or a gantry.
The extra axis isn't something to solve for: an operator places it, and the arm reaches
from wherever it stands. So a joint can be **held**:

- click the pin beside its slider in [Joints (FK)](../reference/sidebar.md#joints-fk);
- move it with that slider, or by dragging its bone;
- IK then solves the rest of the chain with the tool where it is.

**Add IK Target** holds slides for you. While a chain has more than six unheld joints, its
prismatic joints are held, base first. So an arm on a rail gets its rail held. A turntable
can't be told apart from a seventh arm joint, so pin that one yourself. The pin is
keyframable.

**The elbow swivel.** On a seven-axis arm the spare freedom *is* the elbow. With the tool
held still, the elbow can swing round the line from shoulder to wrist. **Add Elbow Swivel**
puts a ring on that line, and turning the ring swings the elbow. It's the same idea as the
control that steers a character's elbow once IK has placed the hand. The ring's one
rotation channel is the elbow's angle, so it keys as a single curve.

Use PyRoki for the swivel. It is offered while more than six joints are
left to IK. Check the tool stays on its mark through the swing.

## Joint speed

Every motor has a top speed, and most robot descriptions record it for each joint. Blender
doesn't know that. It will play back a joint keyed through half a turn in two frames as
smoothly as one given two seconds, and the real robot can't do the first.

Kinema checks the frame on screen against those limits. A joint moving faster than its
limit is flagged in red on its slider and on its dial in the viewport. See
[Motion Limits](../reference/sidebar.md#velocity-limits) for where the limits come from
and how speed is measured. Retime the move to correct the warning.

## The two solvers

| | PyRoki | NumPy |
|---|---|---|
| Joint limits | Enforced | Enforced |
| Singularities | Handled robustly | Damped, less gracefully |
| Multi-turn joints | Tracked | Tracked |
| Startup | Can require compilation | No JAX compilation |
| Motion optimization | Available | Switch to PyRoki |

Choose **PyRoki** for configuration searches and motion optimization.
**NumPy** uses damped least squares and is a lightweight fallback for
interactive IK. Choose **Off** to pose the joints directly. If you expect
PyRoki and see a fallback, [check the installation](../troubleshooting.md#solver-unavailable).

## Why the first solve is slow

PyRoki loads on demand. A new chain can also require compilation. Allow
time for the first target on a new robot, a different target bone or a
changed set of external axes. A tool offset change on the same mounting
joint normally reuses the solver.

**Keep Compiled Solvers** in Preferences lets later Blender sessions reuse
cached solvers. During repeated external-axis adjustments, NumPy can
handle live posing until the edit settles.

## The solve budget

If a solve exceeds the default 33 ms budget, Kinema can solve less often
while you drag. Stop moving the control and let the arm catch up. Check
**Target (IK) → IK Solver Statistics**. This differs from switching off
Live IK, which gives control back to the joint animation.

Adjust the [budget](../reference/preferences.md#solve-budget-ms) if
needed. The bake solves the requested samples independently of drag
feedback.
