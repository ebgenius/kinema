# The tool centre point

The tool centre point (TCP) is the position **and orientation** you want to
direct. For a suction cup it might be the centre of the lip. For a pen it is
the nib. A bare arm has a mounting face. If you attach a long pen without
moving the TCP, the robot can put its wrist exactly on the page and push the
nib through it.

![Tool Centre Point showing tool0, pose, Flange parent and Tool Offset](../assets/images/kinema_tcp.png){ .screenshot }

## Where zero is: the mounting flange

On new 0.7.0 rigs, **Flange** is a fixed bone on the last joint. It appears
even with **Create Tool Bone** disabled. In **Robot Settings → Bones**, attach
the gripper geometry to Flange and put the **Tool** marker where the gripper
works. The two bones share the **Tool** bone collection. Flange has no slider.

Kinema uses `tool0` where present. Otherwise, it aligns `flange` with Z pointing out
of the face. The long arrow is tool Z. Blender bones run along local Y, so
read the **Tool Centre Point** panel for the tool frame. The roll, pitch and
yaw convention follows URDF fixed X, Y and Z. Check Blender’s angle units
when entering numbers from a drawing.

If the description lacks a flange, the link frame is the reference and the
offset can already include the distance to the deepest link. Older rigs can
have a tool directly on a joint. Check the **Tool Offset** reference before
entering values. Reimport as a separate rig to get the new Flange bone.

## Moving the TCP

1. Select the rig. Open **Robot Settings → Tool Centre Point**. Choose
   **Edit Tool…** or **Place Tool…** for the first tool.
2. Check **Parent Bone**. If an external axis carries the tool, keep that
   axis as its parent so the TCP follows the slide or spindle. For a straight pen extending 150 mm from a
   standard flange, use an offset of **X 0, Y 0, Z 0.15 m** with zero
   rotation. Inspect the preview in two views.
3. For an existing model, snap the 3D Cursor to the desired tip with
   **Shift+S** and use the cursor placement option. Alternatively place by
   an object’s origin and choose whether to use its rotation.
4. Confirm. If you edit the panel’s **Tool Offset** fields directly, press
   **Update Tool** or **Create Tool**. **Reset** clears the offset and immediately
   places the Tool bone at that zero position. To
   change the mounting bone by selection, use **Move Tool to Active Bone**
   with a suitable bone active.
5. Check the tip and approach arrow. If IK should follow this tool, select
   the circle on its **Bones** row. See [aiming elsewhere](../tutorials/animate-ik.md#aiming-at-a-different-bone).

Changing the TCP leaves the joints in place. A target aiming at the tool
snaps to the new point. A keyed target resumes its stored path when you
scrub. Recheck contacts, waypoints and clearance after changing a tool.
