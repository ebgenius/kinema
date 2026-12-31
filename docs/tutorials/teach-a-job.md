# Teach a robot a job

Use this workflow for a repeatable operation with prescribed endpoints or
straight travel. If the main goal is expressive timing, you can
[animate the whole shot by hand](animate-by-hand.md) instead.

A **waypoint** stores the tool pose and taught joint values. It has no time of
its own. Each **motion** connects two waypoints and sets its own **Start** and
**End** frames. A robot can visit the same pose several times during a job.

## 1. Add an IK target

Start with a fresh [UR5e](../getting-started/first-robot.md) without keys
and a 24 fps scene covering frames 1–75. Use a stationary, unscaled base.
Set the six sliders in order to **−25°, −95°, 110°, −105°, −90°, 0°**.

Open [Target (IK)](../reference/sidebar.md#inverse-kinematics) and click **Add IK Target**. The pick and retract below
uses two straight moves, which need this control. A joint-only job on a
stationary base can run without one.

## 2. Teach the first pose

Put the playhead on frame 1.

Use the folded pose from step 1. To adjust it now, move the IK control in
Pose Mode. To use the FK sliders instead, pause Live IK and snap the
target back to the tool afterwards.

In **Waypoints**, click **Record**. A row appears, and an Empty appears in the viewport at
the tool.

Name the waypoint `home` in the list.

!!! info "Why a waypoint stores the joints"
    Several joint configurations can put the tool at the same pose. Kinema
    records the joint values too. Click **▶** (Go To Waypoint) beside the
    waypoint name to restore the elbow position and wrist turn you taught.

## 3. Teach the rest

Move the playhead, pose the robot, **Record**. Repeat.

This example practices a pick and retract. It moves the tool only. Animate
the gripper and attachment of a part separately.

| Playhead when recording | Name | Where |
|---|---|---|
| 1 | `home` | Folded up, out of the way |
| 30 | `approach` | Above the part, tool pointing down |
| 50 | `pick` | On the part |
| 75 | `retract` | Straight back up, clear |

Names are yours. Use ones you will recognise in three weeks.

For the example **approach**, turn Live IK off, enter **6°, −72°, 83°,
−101°, −90°, 0°**, then choose **Snap to Tool** and record. Enable Live IK.
For **pick**, select the IK control in Pose Mode and move it down **0.12 m**
along global Z. Record when the arm has followed. Raise it **0.12 m** on
frame 75 and record **retract**. The two markers above the part coincide.

![The recorded home, approach, pick and retract waypoints and Relative To control](../assets/images/kinema_waypoints.png){ .screenshot }

## 4. Say how it moves

Each time you recorded a pose at a later frame, Kinema also added a joint
motion from the previous waypoint. In **Motions**, select each move and set
its type. Check **From**, **To**, **Start** and **End** against this table.

| From | To | Frames | Move | Purpose |
|---|---|---|---|---|
| `home` | `approach` | 1–30 | **Joint** | Move above the part |
| `approach` | `pick` | 30–50 | **Linear** | Lower the tool straight down |
| `pick` | `retract` | 50–75 | **Linear** | Lift the tool straight up |

**Joint** interpolates joint values. **Linear** keeps the tool on a straight
path. A line can run into a joint limit even when both ends are reachable.

![The pick motion from approach to pick, Linear on frames 30 to 50](../assets/images/kinema_generated_motion.png){ .screenshot }

If a row is missing, click **Add** in **Motions** and set its endpoints and
frames. The job runs in frame order. A gap at the same waypoint holds the
pose. A gap between different points adds a joint move. Overlaps prevent
generation. Correct the frames yourself or use **Resolve Overlaps** and
verify the timing of all later moves.

## 5. Generate

In **Motions**, click **Generate Motion** and scrub the timeline. Watch the
arm approach the part, then check that the tool descends and retracts along
the same line.

Look at the tool on frames 30, 40 and 50. It should be about halfway down
on 40. At frame 30 the Joint move ends and the Linear move starts. Generate
Motion uses the first frame of the line to speed up. A line ending at a
Joint move slows down over its last frame. Both keep the same straight path.

This easing needs a fixed path of at least 1 mm and at least three frame
intervals. Lines that follow a moving object, run into a joint limit or
would exceed the **TCP Speed Limit** during the faster middle section
keep their regular pace instead.

If a Linear move changes configuration, re-teach an endpoint in the same
elbow and wrist configuration or use Joint. If the tool stops while the
goal continues, inspect the reported joint and frame for a limit.

## 6. Make it look right

Change the motion's **Start** or **End** frame to retime it, then regenerate.
Keep adjacent moves connected by matching their shared frame.

To round a corner, set **Blend** on the motion arriving there and run
**Optimize Motion**. To meet a waypoint at rest, choose **Stop** instead,
regenerate, and optimize. On a Linear arrival, generation flattens the joint
keys but the tool can still travel through the waypoint. **Optimize Motion**
brings the tool to rest.

You can leave the generated keys as they are or [edit a copy](takes.md)
for a final performance pass. Regenerating uses the plan. It can replace
changes made only in the Graph Editor.

## 7. Check the speeds

Read the Motion Check results under **Motions**. If the robot moves too fast,
give the move more frames and regenerate. Under **Robot Settings**, open
[Motion Limits](../reference/sidebar.md#velocity-limits) to see which joints
have speed and acceleration limits.

See [Check a move](check-motion.md) for the expected speeds at 24 fps,
path traces, collision shapes and optional optimization.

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

### Moving workpiece { #moving-workpiece }

1. Select the approach waypoint, set **Relative To** to the fixture and
   check that the marker stays put. Repeat for pick and retract. New
   recordings inherit the highlighted waypoint’s reference.
2. Move the fixture and generate again. The marker is parented to it and
   its local transform describes the pose on the fixture. Avoid anything
   carried by this robot. For a bone on a separate armature, use an Empty
   attached to the bone as the reference.
3. For an animated fixture, check every visit. A Linear move follows the
   line in the moving reference and a hold stays on it. Both need an IK
   target. A Joint move aims for the endpoint and can take a free path.
4. Use **Check Again** after changing a driver or constraint that moves
   the fixture. Deleting the fixture returns the points to their taught
   robot-relative poses.

### Moving base

Animate **Root** location and rotation if the robot travels during the
job. Regenerate after editing those keys. Add an IK target for a hold
while Root moves. Keep Root scale constant and uniform throughout the
job, including parent transforms and curve handles. If generation reports
a scale error, inspect Root’s keys, constraints
and parent transforms throughout the job and one frame either side. Remove
non-uniform or changing evaluated scale before trying again.

## 9. Hand it off

Verify the report and the animation you want to send. For a job with
live IK, [bake a delivery copy](bake.md) and check it with live solving off.
If you regenerate an NLA job, overlapping bakes can be muted. Inspect
which tracks are playing before rendering.
