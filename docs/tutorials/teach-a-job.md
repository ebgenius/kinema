# Teach a robot a job

*About fifteen minutes. You need a robot imported and a TCP on it — [your first
robot](../getting-started/first-robot.md) gets you there.*

[Animating with an IK target](animate-ik.md) is Blender's own workflow: move the goal,
keyframe it, move it again. It works, and for a robot waving at a camera it is the right
tool.

A **waypoint** stores the tool pose and taught joint values. It has no time of
its own. Each **motion** connects two waypoints and sets its own **Start** and
**End** frames. A robot can visit the same pose several times during a job.

## 1. Add an IK target

Open [Target (IK)](../reference/sidebar.md#inverse-kinematics) and click **Add IK Target**. The pick-and-place job below
uses two straight moves, which need this control. A joint-only job on a
stationary base can run without one.

## 2. Teach the first pose

Put the playhead on frame 1.

Pose the robot where you want it to start. Either drag the IK target, or use the **Joints
(FK)** sliders — it makes no difference to what gets recorded.

In **Waypoints**, click **Record**. A row appears, and an Empty appears in the viewport at
the tool.

Double-click the name and call it `home`.

!!! info "Why a waypoint stores the joints"
    Several joint configurations can put the tool at the same pose. Kinema
    records the joint values too. Click **▶** (Go To Waypoint) beside the
    waypoint name to restore the elbow position and wrist turn you taught.

## 3. Teach the rest

Move the playhead, pose the robot, **Record**. Repeat.

A four-point pick-and-place is a good first job:

| Playhead when recording | Name | Where |
|---|---|---|
| 1 | `home` | Folded up, out of the way |
| 30 | `approach` | Above the part, tool pointing down |
| 50 | `pick` | On the part |
| 75 | `retract` | Straight back up, clear |

Names are yours. Use ones you will recognise in three weeks.

## 4. Say how it moves

Each time you recorded a pose at a later frame, Kinema also added a joint
motion from the previous waypoint. In **Motions**, select each move and set
its type. Check **From**, **To**, **Start** and **End** against this table.

| From | To | Frames | Move | Purpose |
|---|---|---|---|---|
| `home` | `approach` | 1–30 | **Joint** | Move above the part |
| `approach` | `pick` | 30–50 | **Linear** | Lower the tool straight down |
| `pick` | `retract` | 50–75 | **Linear** | Lift the part straight up |

**Joint** interpolates joint values. **Linear** keeps the tool on a straight
path. A line can run into a joint limit even when both ends are reachable.

## 5. Generate

In **Motions**, click **Generate Motion** and scrub the timeline. Watch the
arm approach the part, then check that the tool descends and retracts along
the same line.

## 6. Make it look right

Change the motion's **Start** or **End** frame to retime it, then regenerate.
Keep adjacent moves connected by matching their shared frame.

To round a corner, set **Blend** on the motion arriving there and run
**Optimize Motion**. To meet a waypoint at rest, choose **Stop** instead,
regenerate, and optimize.

## 7. Check the speeds

Read the Motion Check results under **Motions**. If the robot moves too fast,
give the move more frames and regenerate. Under **Robot Settings**, open
[Motion Limits](../reference/sidebar.md#velocity-limits) to see which joints
have speed and acceleration limits.

## 8. Change your mind

- **Moved the robot to a better pose?** Highlight the row and click **Update**.
- **Want the point somewhere else?** Drag its Empty in the viewport, and regenerate. Snap it
  to a vertex on the part if that's what you're aiming at. The Empty *is* the waypoint, so
  every move to and from it follows, joint moves included.
- **Wrong order?** Edit **From** and **To** on the motion and check its frames.

If Generate Motion detects hand-edited keys, review the replacement prompt
before continuing. Use **Edit Copy** to keep a separate take for curve edits.

### What happens to a waypoint you drag

When you regenerate after dragging an Empty, Kinema works out the robot's joints at the
Empty's new place.

- **The same configuration.** It gets there from the joints you taught, a little at a time,
  so the robot keeps the same elbow, wrist and turns.
- **A fixed marker on a stationary base.** Kinema stores the new joints just
  as **Update** would. Click **▶** to take the robot to the moved marker.
  Generate Motion lists the waypoints it updated.
- **A waypoint relative to an object, or a job with sampled Root motion.**
  Kinema works out the joints for each visit and preserves the taught values.
  The same waypoint can require different joints on different frames.

To keep the old pose, record it as a waypoint of its own before you drag.

If an Empty is out of reach, or past a joint's limit, it's refused, with its name. Move it
back, or pose the robot there and press **Update**.

Baked keys are never touched.

## 9. Hand it off

When the shot is right, [bake](bake.md). That turns the whole thing — solved linear spans
included — into plain joint curves that play back with Kinema uninstalled.

## What this is not

You choose the frames available for each move. **Optimize Motion** can change
the pace within those frames, but a short move may still exceed a joint's
speed or acceleration limit. Check the report after optimizing.

Collision checks cover the capsules and obstacles you configure. They do
not check the arm against itself.

## Next

- [Bake and hand off](bake.md) — make it render anywhere
- [Waypoints and Motions](../reference/sidebar.md#waypoints) — pose and timing controls
