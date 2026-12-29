# Bake and hand off

**Hand-keyed FK** already uses ordinary joint curves. If the shot plays correctly
with Live IK off, keep those sparse keys. You do not need a target or an IK bake
for that workflow.

**Live IK** needs the solver during playback. Bake the evaluated joints before
sending the file to a machine without Kinema. A mixed job can include joint
moves, tool-driven spans and holds. Check the full range.

## Before baking

1. Save a working `.blend` and a separate delivery copy. Set the scene range
   and fps. Check the first and last poses, contacts and any changes of
   configuration.
2. Select the local, editable robot and confirm it has an IK target. If
   **Return to Job** is visible, click it. Bake operates on the job or active
   working Action. A take you were previewing may look different. Confirm
   the intended performance is still playing before proceeding.
3. For an NLA job, apply moved strip timing with **Generate Motion** first.
   Check the replacement prompt before allowing any curve edits to be replaced.
   Enable NLA playback and clear soloed tracks. If you compared an optimized
   move, baking uses the optimized job.

## Bake it

Open **Motions → Bake to Keyframes**. Blender opens **Bake IK to Keyframes**.

![Bake dialog covering the example job from 1 through 75, with Step 1 and both checkboxes on](../assets/images/kinema_bake.png){ .screenshot }

| Control | How to choose |
| --- | --- |
| **Start**, **End** | Defaults to the scene range. Include the whole shot or just the span you want to replace. |
| **Step** | Use **1** to sample each frame. With 2–10, Blender interpolates between samples and the tip may drift. |
| **Disable Live IK** | Leave enabled to review the baked motion without the live solver overriding it. |
| **Clear Existing Keys** | Leave enabled to clear existing joint keys in the range before writing. Retaining them can mix two versions of the gesture. |

!!! warning "Partial bake with an unkeyed Live IK switch"
    **Disable Live IK** turns an unkeyed switch off across the whole shot.
    Target animation outside the baked interval can stop driving the arm.
    Bake the full shot for delivery or key the Live IK switch before a
    partial bake and verify both sides of the interval.

Confirm with **OK** and let the operation finish. Inspect Blender’s report.
If it flags unreachable frames, go back to the source file, correct the target
or configuration and bake again.

## Where the keys go

- **Active Action** — inspect the joint channels in the Graph Editor.
  Kinema keeps a **Before Bake** take for the active Action.
- **NLA job** — the bake appears above the job on a **Kinema Baked** track.
  A new strip needs at least two frames. Older bakes can still play outside
  a partial bake. Mute the baked tracks to inspect the live job again.
  Regenerating an NLA job mutes each overlapping baked strip in full,
  including frames beyond the new job. Rebuild the bake before delivery.
  Unmute an older strip only if you intend to restore its old poses.
- **Your own strip in Tweak Mode** — the tweaked Action receives the keys.
  Finish tweaking first if that is not your intended destination.

## Verify the delivery copy

With Live IK off, scrub the start, every contact, a frame inside each Linear
move and the final pose. Compare with a [trace](check-motion.md#trace-the-path)
of the original. Check the active Action, strip mutes and any animated IK
switch if the wrong motion plays.

Use **File → External Data → Report Missing Files**. Pack supported resources
or supply linked assets separately. Save and reopen the delivery copy. Test
playback and a representative render with Kinema disabled on the receiving
setup. Keep the editable source and robot description for later IK revisions.
