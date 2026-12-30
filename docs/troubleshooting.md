# Troubleshooting

## The joint keys do not play

1. Scrub back to a known key. Select the armature and confirm the name in
   the quick bar. Check **Playback and keys** under **Motions**. A take,
   a different Action slot or a baked NLA strip can change what plays.
2. Switch **Live IK** off for FK playback. If it comes back on after
   scrubbing, inspect the animated switch. For an IK shot, key the control’s
   transform in Pose Mode. **Key All** keys the joints.
3. Check muted channels, NLA solo controls and any covering **Kinema Baked**
   track. Leave Tweak Mode with **Done Editing Keys** if you entered it
   through Kinema. Compare the pose in [the intended take](tutorials/takes.md).

## The Graph Editor is empty

Press **Home** over the graph. Expand the Action and its groups in the channel
list. Check that the selected rig has keys and you are looking at the correct
slot. Kinema’s default filter selects joints. To edit the target, select that
pose bone or turn off **Only Show Selected**. Clear any channel name filter.

If **Waypoints from Selected Keys** previews the wrong times, hover over the
editor with the selection, press **F3** and run it there. Select the key
points on visible joint curves. [Check the sampling rules](tutorials/takes.md#reuse-selected-poses).

## Generate or Check is unavailable

- If **Return to Job** is visible, use it and confirm the working Action.
- Make sure two poses have a motion connecting them. Waypoints alone have no
  timing. Check **Start** and **End**, then correct overlaps or choose
  **Resolve Overlaps**. Inspect the new scene end.
- Add an IK target for a Linear move or a hold on a moving reference. Check
  that the ends of a line use compatible elbow and wrist configurations.
- If a report mentions Root, check for changing or non-uniform scale,
  including inherited transforms. See [moving base](tutorials/teach-a-job.md#moving-base).
- Cancel **Replace Keys** if you are unsure which curves are about to change.
  Keep [a separate Action](tutorials/takes.md) before regenerating.

## Solver unavailable

Open **Kinema Settings → Solver**. **PyRoki loads on first use** is normal
before the first solve. Use **Re-check** to refresh the status. For
**PyRoki unavailable**, open **Preferences → Add-ons → Kinema → Dependencies**.
Note the failing module and full error. NumPy can provide basic IK while
you diagnose the problem.

Compare the installed ZIP to the [release builds](getting-started/install.md).
Use the correct operating system and CPU architecture. If installation was
interrupted, resolve the install error and reinstall the matching ZIP.
Restart Blender and repeat **Re-check**.

## Windows: WinError 206

The solver libraries unpack into deep paths. If setup reports a path
that is too long, use a shorter Blender configuration path or enable
long paths in Windows according to your machine’s administration policy.
Restart as required and reinstall the complete extension.

## Blender pauses at the first solve

Allow the initial import and compilation to finish. A new robot or solver
change can require a new compilation. Check **Keep Compiled Solvers** under
[Preferences](reference/preferences.md#keep-compiled-solvers). During
external-axis edits PyRoki can wait until the edit finishes. See
[solver startup](concepts/ik.md#why-the-first-solve-is-slow).

## Over budget, solving less often

Release the target to let the pose catch up. Open **Target (IK) → IK Solver
Statistics**. Adjust [Solve Budget](reference/preferences.md#solve-budget-ms)
if needed. If the quick bar says Live IK is paused, turn it on for IK
playback. Leave it off when animating joints by hand.

## The robot imported but I cannot see it

Select the armature in the Outliner and use **View → Frame Selected**.
Check the collection’s visibility, viewport overlays and **Import Meshes**.
If only the controls appear, confirm that you downloaded the whole package
including meshes. For rotated glTF geometry, check **glTF Up Axis** in
[Import Options](tutorials/import-your-own.md#import-it).

## There are fewer bones than I expected

See **Armature Data Properties → Bone Collections → Kinema**. **IK** is
hidden until you add a target. **Mechanism** holds internal bones. Fixed
links need no joint control and mimic joints follow their source.
[Check the collections](concepts/links-and-joints.md#bone-collections).

## A link mesh ended up in the wrong place

Exit **Meshes at File Origin** if active. For an accidentally moved imported
mesh use **Robot Settings → Reset Meshes**. **Rest Pose** acts on joints.
For a prop check the parent row and **Offset from the Bone** under
[Bones](reference/sidebar.md#bones).

## The robot will not go to its rest pose

If the description’s zero lies outside a joint range, the enforced limit
brings that joint to its nearest permitted position. Check import warnings.
Also check Live IK and animated values before resetting.

## Add IK Target is refused

Check **Robot Settings → Tool Centre Point**. If the rig has no Tool bone,
choose **Place Tool…**, confirm the parent and place it. On import leave
**Create Tool Bone** enabled. A fixed Flange alone is not the tool control.

## The arm stops short of the target

Move closer, bend a straight elbow, inspect held joints and relax the target
rotation. Try [another configuration](reference/sidebar.md#configuration).
For a line that fails partway, inspect the joint and failing frame from
[Motion Check](tutorials/check-motion.md). Two reachable endpoints can
still have an unreachable path between them.

## The IK target and the robot disagree

For a deliberate FK pose, use **Snap to Tool** before turning Live IK back
on. Check **Solving to** if the wrong link follows the box. If the offset
is unexpected, verify whether the tool is measured from Flange or a link
frame in [Tool Centre Point](concepts/tcp.md#where-zero-is-the-mounting-flange).

## A joint shows a dash in Motion Limits

Step forward one frame at a time or play a short range. Live IK needs
consecutive samples. Check that monitoring is enabled and that the rig
actually has limits for that quantity. [Check the limits](tutorials/check-motion.md#check-the-limits-you-actually-have).

## A robot will not import at all

- For an undefined xacro substitution, supply the required
  [arguments](tutorials/import-your-own.md#arguments).
- For a missing ROS package, keep `package.xml` or ROS 1 `manifest.xml` and the original directory
  layout. Add the common parent under [Package Search Paths](reference/preferences.md#package-search-paths).
- For an MJCF file, check for unsupported ball joints. If only a companion
  `.mtl` is missing, verify the geometry and colours before treating it as
  a failed robot import.
- If a saved rig has lost its source, [locate the original description](tutorials/import-your-own.md#if-the-source-file-moves).

## The catalog does not import anything

Verify **Catalog Folder**, the index and the listed local file. A GitHub
source ZIP lacks Git metadata and submodule contents. [Clone the catalog
with Git](getting-started/first-robot.md#2-find-the-robot), initialize the
model’s submodule and point **Catalog Folder** at the clone. Search again.
If the importer names another required submodule, initialize it too and
retry **Import**. For example, TurtleBot 4 also needs the Create 3
description from `create3_sim`. Repeat for any remaining dependencies.
Alternatively download the full model package and use **Import URDF File…**.
See [Robot catalog](reference/catalog.md#what-you-get).

## The baked animation looks wrong

Check the range, set **Step** to 1 and verify that Live IK is disabled on
the baked frames. Inspect which Action or strip is playing. For a missed
contact, compare with the editable source and check every intermediate
frame before [baking again](tutorials/bake.md).

## Reporting a bug

Open a [GitHub issue](https://github.com/ebgenius/kinema/issues/new).
Include Blender and Kinema versions, platform, robot description and
arguments, steps, expected result and the first failing frame. For solver
problems include the [dependency report](reference/preferences.md#dependency-report)
and relevant [debug output](reference/preferences.md#debug-logging).
Remove private paths and unrelated project details before sharing.
