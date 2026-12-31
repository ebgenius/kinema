# Check a move and decide what to change

Use the lightest check that answers your question. A hand-animated shot can
stay entirely on its original curves. A timed job also has endpoints and lines
that Kinema can measure against a plan.

## Trace the path

1. Set the scene range or a short preview range around the reach. Play the
   desired Action or take. Under **Motions** choose **Trace Tool**.
2. Inspect the coloured path in the viewport. Each dot is a frame. Crowded
   dots show a slowdown. A hook near a stop can reveal a reversal.
3. Rename the trace, alter a handle or move a key, then trace again. A trace
   is a separate world-space Empty with its own keys. The first path stays
   where it was even if the robot moves.
4. Open **Graph Editor** and disable **Normalize** to compare **Speed** in m/s,
   **Acceleration** in m/s² and angular speed and acceleration in radians per
   second and radians per second squared. Joint values are recorded too. Speed and joint curves
   use the trace colour. Location and rotation retain Blender’s axis colours. Hide
   traces to exclude their curves. Removing a trace deletes its Empty and keys.

## Check the limits you actually have

Open **Robot Settings → Motion Limits**. Play or advance consecutive frames to
measure live IK. A dash after a jump can mean there is no previous sample.
Check the current fps before adjusting timing.

![Joint speeds on frame 43 of the example, with no acceleration limits supplied](../assets/images/kinema_velocity_limits.png){ .screenshot }

This UR5e supplies speed limits only. If available, use **Load Joint Limits…**
with the matching MoveIt or ros2_control `joint_limits.yaml` for acceleration
and other limits. Check joint names. An explicit disabled limit can switch
a check off. Motion Check and Optimize use position,
speed and available acceleration limits. Jerk and effort appear under
**Not Checked**. **TCP Speed Limit** applies to Linear moves in armature space.
Moving the armature object itself adds no measured speed. Moving its
**Root** bone or following a moving reference can change the tool’s speed
within that space and trigger a warning. Joint moves can exceed the limit
without a TCP warning. Zero leaves the limit unset.

## Read the report

**Generate Motion** checks the resulting job. Run **Check Motion** or
**Check Again** after editing curves, retiming or moving references.
With hand keys, [capture the intended endpoints and intervals](takes.md#reuse-selected-poses)
to check against a plan without generating. Return from take playback first.

![Motion Check results for the approach, pick and retract at 24 fps](../assets/images/kinema_motion_check.png){ .screenshot }

Older saved reports can lack tool measurements. Use **Check Again** to
refresh them.

For the example, 12 cm in 20 frames at 24 fps gives **0.144 m/s** on the
descent. The same distance in 25 frames gives about **0.115 m/s** on the
return. These are tool speeds. Watch for a wrist moving fast even when the
tip barely moves.

| Finding | What to try |
| --- | --- |
| Missed endpoint | Check the selected waypoint, its marker, **Relative To**, tool offset and Root pose at that frame. |
| Line deviation or reversal | Inspect the target and joint limits between endpoints. Match the location curves’ timing or teach a reachable intermediate pose. |
| Speed or acceleration exceeded | Give the move more frames. Smooth an abrupt tangent or add time around a direction change. Check neighbouring moves too. |
| A joint hits a stop or flips | Try another configuration or move away from full extension. For a deliberate configuration change during travel use Joint. For a hold on a moving reference, adjust the reference motion or waypoint instead. |
| Old results | Recheck after changes to an object driven by a constraint or driver, even if the panel still shows the previous result. |

## Check clearance

1. In **Robot Settings → Collision**, choose **Fit Capsules**. Check the shapes
   with **Show Collision Shapes**. The fit uses imported collision meshes where
   available, otherwise visible geometry, and includes attachments. After a
   tool change, refit. Adjust **Capsules per link** and **Fit Again** if needed.
2. In Object Mode select the fixtures, check that the sidebar still names
   the intended robot and choose **Add Selected**. Use **Box** for a fixture,
   **Sphere** for a rounded obstacle or **Floor** for the plane through the
   object’s origin with its local Z pointing up. Only direct members of the
   scene’s **Kinema Obstacles** collection participate.
3. **Check Again**. Go to the reported frame and inspect the named link and
   obstacle. Move a waypoint or change the approach and recheck.

The check samples simplified shapes. It can miss fast motion between frames,
excludes the fixed base and does not check self-collision. A clear report
covers only the model and limits supplied.

## Optimize only when the job calls for it

If the timing reads well and the path meets your needs, keep the keys.
For an engineered job, start with a generated plan and a saved copy.

1. Decide which arrivals must be exact. Set **Blend** on the incoming motion
   to allow a rounded corner within a radius. Use **Stop** where the tool
   must come to rest. Regenerate after changing Stop. A change to Blend alone
   is applied during optimization.
2. For obstacle avoidance check **Avoid Obstacles** and **Keep Clear By** in
   **Collision**. A fixed endpoint inside an obstacle may still be impossible.
3. With PyRoki available run **Optimize Motion**. It can redistribute speed
   within the assigned frames and write dense joint keys with Live IK off.
   Recheck the report. If the interval is too short, extend it and regenerate.
4. Use **Play Before Optimize** to compare. Trace each version if useful.
   Checking or baking switches back to the optimized job. Use **Edit Copy**
   to keep an untouched optimized result before reverting.

If an exact waypoint holds the arm closer than **Keep Clear By**, the
optimizer can try a gentler approach on the adjacent moves. This can take
one extra solve. If the report says it kept the first solve, the alternative
lost too much clearance or exceeded a motion limit. Check the closest frame
and move the waypoint if you need more space there.

For a deliberately stylized gesture, a few [hand-edited curves](animate-by-hand.md)
are often easier to revise than a key on every frame.
