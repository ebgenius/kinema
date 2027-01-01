# Animate with an IK target

Animate the tool directly when it needs to follow a prop, point at a mark or
land on a surface. Kinema solves the arm pose as you move an ordinary Blender
pose bone. You can hand-edit its F-Curves throughout the shot.

## Add the target

1. Start with a bent arm. On the [UR5e](../getting-started/first-robot.md)
   try the first pose from [the manual shot](animate-by-hand.md). Make sure the
   [tool centre point](../concepts/tcp.md) is at the intended contact point.
2. Open **Target (IK) → Add IK Target**. The control appears at the tool,
   the IK collection becomes visible and Live IK starts. Allow time for
   PyRoki to load or compile the solver on first use.
3. Select the armature and switch to **Pose Mode**. Select the small box around
   the tool marker. The control is parented to the Root. Choosing the mesh in
   Object Mode would move the geometry instead.

![Selected cyan IK control at the UR5e tool](../assets/images/kinema_ik_target.png){ .screenshot }

### Targeting a leg or finger

Each rig has one active IK target. Check **Target Bone** to see which part
it controls. Both the position and the rotation matter. A three-joint leg
may need to turn its foot to reach a point. If dragging the box alone leaves
a gap, pause **Live IK**, pose the limb with the joint sliders, then click
**Snap to Tool**. Key the target's location and rotation together before
resuming **Live IK**.

## Key a reach and return

Use an unanimated rig and set Blender’s transform orientation to **Global**.

1. At frame **1**, select only the target. Use **K** in the 3D Viewport and
   choose **Location & Rotation**. You can also insert keys over the Location
   and Rotation fields in **N → Item** with **I**. Check for keys in the
   Dope Sheet. **Key All** in Kinema keys the robot joints.
2. Go to **25**. Press **G**, **Z**, type **-0.12** and confirm in a
   metre-scale scene. The tool should descend 12 cm. Key location and
   rotation again. If it cannot follow, undo and try a smaller move.
3. At **37** key the same target transform again for a pause. At **61** copy
   the first pose back by duplicating its key column in the Dope Sheet with
   **Shift+D**, **60**, **Enter**.
4. Scrub with **Live IK** enabled. Verify the tool follows the box at the
   middle of the move as well as both ends. Check the elbow from the side.

## Shape the path by hand

Kinema’s **Graph Editor** normally filters to joints. In Pose Mode select
the target again after opening the editor or turn off **Only Show Selected**
in the editor and expand the target’s channels. Press **Home**. Turn off
**Normalize** to inspect actual distances.

For the vertical reach, leave X and Y constant and shape Z. Try **T → Bézier**
and **V → Auto Clamped** for a soft landing. Inspect the flat segment from
25 to 37. For an arc, add a sideways **Location** key halfway down. For a
diagonal line keep the axes synchronized. Different easing on X and Z will
bend it. Use [Trace Tool](check-motion.md#trace-the-path) to see the result.

## If the tool falls behind

![Target Bone, Snap to Tool, Configuration and IK Solver Statistics](../assets/images/kinema_ik_solve.png){ .screenshot }

- **Live IK paused** — turn it on for target playback. To move from FK to IK,
  first use **Snap to Tool** to bring the box to the current tool pose.
- **Unreachable pose** — move closer, relax the requested rotation or bend a
  straight elbow. Check for pinned joints. Open **Configuration → Find Solutions**
  and step through alternatives. **Auto Config** can search when the current
  configuration fails. Watch for an abrupt elbow change.
- **Slow first drag** — open **IK Solver Statistics**. The solve budget can
  reduce updates while dragging. Release the control and check the final pose.
  Check **Kinema Settings → Solver** for the selected backend and any fallback.
- **Extra joints** — pin a rail to place it by hand. On a suitable redundant arm,
  use **Elbow Swivel** with PyRoki to guide the elbow while keeping the tool in
  place. See [spare joints](../concepts/ik.md#spare-joints-rails-and-the-elbow).

## Aiming at a different bone

The filled circle in **Robot Settings → Bones** tells you which bone IK aims at.
Choose the wrist if the default tool sits on a gripper finger. The control
snaps to the new goal. Verify **Solving to** under **Target (IK)**.

### Keyframing which bone

Key the current choice with the diamond beside **Target Bone**. At the handover
frame choose the new bone, key that choice again and key the target’s new
transform. Check both sides of the switch one frame at a time. A keyed target
will follow its own keys on the next evaluation.

Finish with [Bake to Keyframes](bake.md) for playback without the live solver.
For a path specified by reusable endpoints, see [Teach a job](teach-a-job.md).
