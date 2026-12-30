# Pose a robot by hand

Forward kinematics (FK) gives you direct control over each joint. Start here when
the elbow’s silhouette, a wrist flourish or the way the arm folds matters more
than the exact route of the tool.

## The sliders

1. Select the armature in the viewport or Outliner. Open **N → Kinema** and
   check the robot name at the top. In Object Mode the panel can keep showing
   the last rig after you select another object.
2. If the quick bar says **Add IK Target**, you can pose immediately.
   Otherwise turn **Live IK** off. Check again after changing frames if the
   switch is animated.
3. In **Joints (FK)** start near the base and work outwards. Turn the base,
   lift the shoulder, bend the elbow and adjust the wrist last. Orbit to check
   the bend in depth.
4. Type a precise value or drag a slider. Rotations use Blender’s angle display.
   A slide uses distance. The pin holds a joint for the IK solver. You can
   key the pin state separately. Toggling it does not key the joint value.
   A mimic joint follows its source through a driver.

![UR5e joint values and keying controls](../assets/images/kinema_joints_sliders.png){ .screenshot }

The rig uses its description’s joint ranges when limits are enforced. Two
links can still pass through each other. Watch the silhouette as you pose.

## Rest Pose

Use **Rest Pose** to return to the rig’s rest configuration. Turn off Live IK
first and check Auto Keying before resetting. A reset does not erase the Action.
Scrubbing can bring back a keyed pose. To keep the new pose, key it on the
intended frame.

## Key All

At frame 1 click **Key All**. Move to frame 24, change one slider and press
**Key All** again. Scrub backwards. You should see the arm pass through both
poses. This keys the joints, so animate the Root, a prop or the IK target
separately. If the control is unavailable, check the playback destination,
any covering NLA strip and any active bake.

**Teach Waypoint…** can also save a pose for reuse. Leave it alone if you only
want Blender keys. Continue to [shape a full shot](animate-by-hand.md).

## Mixing FK and IK

For a single difficult pose, add an IK target and use it to find a comfortable
shape. With the arm in position, **Key All** on that frame. Turn **Live IK**
off and check the joint keys by leaving the frame and returning. To pose the
next key with the target, use **Snap to Tool** before resuming Live IK.

If the tool must stay planted between those poses, [key the target](animate-ik.md)
instead. FK interpolation between two correct endpoints can still let the tip drift.
