# Keep takes and reuse poses

A Blender **Action** holds curves, handles and modifiers. A Kinema **waypoint** stores the
tool pose and taught joint values without timing. A **motion** connects
two waypoints and owns the Start and End frames. You can change one
without automatically changing the others.

## Choose where edits go

Read **Playback and keys** under **Motions** and the destination beside **Key All**
under **Joints (FK)**. Scrub to a distinctive pose before you switch and compare it
at the same frame afterwards.

1. With an Action playing, choose **Edit Copy**. This keeps the original available
   and activates a separate hand-edit take. Give the Action a useful name in the
   Action Editor, especially if you are comparing several versions.
2. Adjust the keys, handles or modifiers. Click a take to play and edit it. Kinema
   mutes its own job and bake tracks during take playback. Other NLA tracks can
   still contribute.
3. Choose **Return to Job** to restore the previous Action, slot and track mutes
   before generating, checking, optimizing, reverting or baking. To keep the
   hand version on screen for a render, switch back to it after comparing.

![Hand-edit take selected with Return to Job and the job tools disabled](../assets/images/kinema_hand_edit.png){ .screenshot }

**Edit Copy** copies Action data. NLA effects such as a prior bake stay on their
tracks. If you have moved job strips, generate with the new timing before copying.
The waypoint plan is shared across takes. Updating a waypoint affects all its
uses on the next generation. A shared Action also stays shared until you copy it.

## Reuse selected poses

Try this on the [manual reach](animate-by-hand.md). You can save the four poses
below even if you never generate a job.

1. In the Graph Editor or Dope Sheet deselect all keys. Select keys at **1, 32,
   44 and 60** on a visible joint curve. A single joint key selects the **frame**.
   Kinema samples the complete FK pose at that time.
2. Choose **Joints (FK) → Waypoints from Selected Keys…**. If editors show
   different channels, hover over the intended editor and use **F3** to run
   **Waypoints from Selected Keys** there.
3. Read the preview. It should list four distinct scene frames. The repeated
   poses at 44 and 60 are intentional. Move fractional times onto whole frames
   before continuing. More than 20 frames require another confirmation.
4. Leave **Connect with Joint motions at these frames** off to store poses alone.
   Turn it on to connect the poses with the selected intervals in a clear range.
   If the preview warns about overlap, keep it off or cancel and retime first.
5. Click **Create**. Inspect the new rows in **Waypoints**. With motions enabled,
   check **From**, **To**, **Start** and **End**. You can run **Check Motion**
   before generating to assess hand animation against that plan.

[![Selected pan keys with Normalize off, showing the actual wrist and shoulder angles](../assets/images/kinema_selected_keys.png)](../assets/images/kinema_selected_keys.png)

![Four sampled poses and a warning that connecting them would overlap an existing approach](../assets/images/kinema_poses_preview.png){ .screenshot }

The screenshot shows a rig with an existing job. On a fresh rig the row numbers
will differ and there should be no overlap warning. Saving poses alone leaves
the previous recording in place. Connecting them lets **Record** continue from
the last connected pose.

### What gets sampled?

- The active Action slot supplies the joint curves, including interpolation.
  Unkeyed joints keep their current values. The current base and tool are used.
  Live IK and mixed NLA playback are ignored.
- Only visible joint curves contribute selected frames. With neither editor
  open in this window, Kinema uses selected joint bones, or all joints if
  none are selected.
- Check any limit adjustments in the preview. Set a partially enabled limit
  that changes an actuated joint to zero or full influence first. Mimic joints
  follow the sampled joints.
- For a moved or scaled strip, enter NLA Tweak Mode on a single forward clip
  without repeats or animated time. Check the **scene frames** in the preview.

## Teach just one pose

Use **Joints (FK) → Teach Waypoint…** to record the current pose. Choose whether
to key the joints and whether to connect from the previous recording. **Update**
is available when the motion endpoints identify a single waypoint here. If two
different poses share a frame, choose the intended row in **Waypoints** and
update it there. **Key All** alone only inserts joint keys.

## Finish a generated job by hand

Generate and check the [job](teach-a-job.md) first. Use **Edit Copy** for the
final animation pass. Shape joint curves on a Joint move and target curves on a
live Linear span. Keep matching timing for all three target location channels
to stay on a straight line. Different handle shapes across axes can round a
corner. Inspect the arc after each edit.

On first generation Kinema keeps the active Action as **Authored**. Later
generations may offer **Replace Keys** if the working curves changed. **Cancel**
lets you review the take first. Edited job curves can appear as **Before
Generate**. Keep an explicit copy of any version you intend to deliver.

If you move a job from frames 21–141 to 201–321, Generate replaces motion
keys in those two intervals. A pose keyed at 178 stays in place. A Linear
move may need to switch Live IK off one frame before or after the job.
You can still key a joint or the target there. Kinema respects existing
switch keys and retires its own unedited switches when the job moves.

To animate a gripper independently, check the selected tool chain first.
You can key joints outside that chain by hand. For a finger or rail on
the chain, pin the joint with **Hold** before keying it. Generate replaces
keys on unpinned chain joints. Without hand keys, the pinned and off-chain
joints follow their taught waypoints.

Back on the job, **×** unlinks a take. An unused Action can disappear on reload.
Before opening the file with an older Kinema that lacks takes, return to the job
and save a separate copy.

## Work with NLA strips

Enable **Job as NLA Strips** in [Preferences](../reference/preferences.md)
and generate. Each motion gets a strip on a **Kinema Motions** track. **Kinema Job**
holds pauses, bridges and any before/after spans. The strips refer to the same job
Action. Move or scale a motion strip, then **Generate Motion** to apply its timing.
If you also change frames in the Motions list, the list wins. Duplicating a strip
does not create another motion.

**Graph Editor** can enter Tweak Mode to expose the job keys. Use **Done Editing
Keys** under **Motions** when finished. If a bake or another track covers the
frame, mute that track or use **Edit Copy** before keying.
