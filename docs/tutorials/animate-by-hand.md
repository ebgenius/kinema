# Animate by hand in the Graph Editor

Make a 60-frame shot of an arm that draws back, reaches eagerly, then hesitates before
coming home. The shoulder starts the gesture and the wrist catches up. You can finish,
render and deliver this shot using only Blender keyframes. There is no need to record
waypoints, generate motion, optimize or bake IK.

[![The hand-keyed reach at frame 26 above the Graph Editor](../assets/images/kinema_graph_editor.png)](../assets/images/kinema_graph_editor.png)

## 1. Prepare an Action

1. Start with a fresh [UR5e](../getting-started/first-robot.md). Select the armature.
   Set **Output Properties → Frame Rate** to **24 fps** and the Timeline range to **1–60**.
2. In the 3D Viewport press **N → Kinema**. Leave **Add IK Target** alone. If a
   target already exists, turn **Live IK** off for FK playback. A keyed switch can
   turn it back on when you scrub. Use a fresh rig for this exercise if your job
   already switches IK on and off.
3. Turn off Blender’s **Auto Keying** while blocking. Expand **Joints (FK)** and
   read the line above **Key All**. On a new rig it says **Authored Action**.
   If a take or generated job is playing, [choose the Action to edit](takes.md) first.

![The six FK channels at frame 1, with Key All targeting the authored Action](../assets/images/kinema_joints_sliders.png){ .screenshot }

## 2. Block the gesture

At each frame **move the playhead first**, enter the six values from left to right in
slider order, then press **Key All** once. Double-click a value to type it. These
are degrees on the UR5e with Blender displaying degrees. On another arm, match
the silhouette and stay within its own joint ranges.

| Frame | Pan | Lift | Elbow | Wrist 1 | Wrist 2 | Wrist 3 | Beat |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 1 | 6 | −72 | 83 | −101 | −90 | 0 | Ready |
| 10 | −6 | −83 | 96 | −103 | −90 | −8 | Draw back |
| 26 | 40 | −48 | 55 | −97 | −90 | 14 | Reach past the mark |
| 32 | 36 | −52 | 60 | −98 | −90 | 10 | Settle |
| 44 | 36 | −52 | 60 | −98 | −90 | 10 | Hold |
| 60 | 6 | −72 | 83 | −101 | −90 | 0 | Return |

At 44, key the unchanged pose again. For the last pose you can select the frame 1
column in the Dope Sheet, press **Shift+D**, type **59** and confirm. Check that
the duplicate lands on 60. A loop that repeats frame 1 at the end can play **1–59**
to avoid showing that pose twice.

!!! tip "Judge the poses before the timing"
    In the Dope Sheet select just this Action’s keys, then press **T → Constant**.
    Play once. Can you tell where the arm is looking and when it changes its mind?
    Fix the poses while there are only six of them. Switch the keys back with
    **T → Bézier** for the next pass.

## 3. Read the curves

Click **Graph Editor** in the quick bar or **Motions**. With the default preferences
Kinema reuses an open editor or splits the viewport, selects the joint bones and
normalizes the curves. Hover over the graph and press **Home** to frame them.
Expand the Action and the joint groups on the left.

- **Horizontal distance** is time. A short gap between poses leaves less time to
  travel. **Vertical change** is joint rotation or slide distance.
- **Slope** shows how fast that joint changes. A horizontal tangent eases through
  zero speed. A sudden change of slope gives a mechanical kick.
- **Normalize** scales each curve for comparison. Turn it off to read actual
  values. A small wrist turn can look as tall as a long shoulder swing.
- To focus on one or two joints, use the channel visibility eyes. Restore hidden
  curves before editing the timing of the entire pose. The example uses custom
  curve colours. Follow the joint names if yours differ.

## 4. Let the wrist arrive late

1. Leave `shoulder_pan_joint` and `wrist_3_joint` visible. Deselect all keys
   with **Alt+A**. Select only the wrist’s key at 26.
2. Press **G**, **X**, **2**, **Enter**. The pan now peaks on 26 and the
   wrist on 28. Play frames 18–36 and watch the tool, then the elbow.
3. For a softer stop, select the pan keys on 10, 26 and 32. Press
   **V → Auto Clamped**. This gives a smooth starting shape without an extra
   swing past each peak. For direct control try **V → Aligned**, then drag a
   handle with **G**. Undo if the arm backs up unexpectedly.
4. Keep 32–44 still. If the tool drifts, check **every** joint for an extra
   key or a non-horizontal handle. Set the outgoing segment at 32 to
   **Linear** on the matching pairs for a flat hold. Leave 44 Bézier for
   the departure.

[![Normalized pan in blue and wrist in green, with the wrist peak two frames later](../assets/images/kinema_wrist_delay.png)](../assets/images/kinema_wrist_delay.png)

The peaks are offset on purpose. If the wrist must arrive exactly on contact,
move its peak back to 26 and delay its **departure** instead. Dragging just one joint
changes the spatial arc as well as the timing. Check the tip from a second view.

## 5. Direct the rhythm

| To get this feeling | Try this in the Dope Sheet or Graph Editor |
| --- | --- |
| Heavier arm | Start the draw-back earlier or lengthen it. Flatten the first outgoing handle and let the middle accelerate. |
| A moment of doubt | In the Dope Sheet select the complete columns at 44 and 60, move both four frames right and extend the scene end to 64. The return still takes 16 frames. |
| Crisp, constant-rate pan | Select the pan key at 10 and choose **T → Linear**. Compare the segment leaving that key with Bézier. Other joints keep their curves. |
| Firm contact | Remove the overshoot, match two poses across the contact interval and check the tool from side and front. For a moving contact, [animate the target](animate-ik.md). |

Play at the intended frame rate and watch once from the render camera. If Blender
drops frames, step through the contact one frame at a time. Use **Motions → Trace Tool**
to inspect the actual arc. A smooth joint curve alone cannot tell you where the tip went.

## 6. Keep your performance

Save the `.blend` with the authored Action playing. Once **Key All** has created an active Action,
you can use **Motions → Edit Copy** even without a generated job. In the copy,
try a different rhythm and switch back to compare.
A pure FK Action already plays on the joint bones. Check any external assets before
[delivery](bake.md).

Want the same poses in a timed robot job? [Capture selected keys](takes.md#reuse-selected-poses).
That step is optional. Generating new motion can replace the timing and handles
that give this take its character.
