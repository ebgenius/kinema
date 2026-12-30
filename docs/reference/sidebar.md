# The Kinema sidebar

In the **3D Viewport**, press **N → Kinema**. Scroll inside the sidebar to reach
the lower panels. Drag its left edge to widen it if a label is cut off. Panels
can be collapsed, reordered by their handles or pinned with Shift-click.

## Quick bar

With no rig, use **Import URDF File…** or expand **Kinema Settings → Import**.

![Quick bar and settings before importing a robot](../assets/images/kinema_panel_empty.png){ .screenshot }

With a robot, read its name at the top. In Object Mode the panel can retain the
last robot when you select a fixture. If it says **Not selected**, check the
name before changing a setting. The status line also tells you when IK is
paused, following, out of reach or has changed configuration.

| Shortcut | Full control |
| --- | --- |
| **Add IK Target** or **Live IK** | [Target (IK)](#inverse-kinematics) |
| **Configurations**, **Auto Config** | [Configuration](#configuration) |
| **Rest Pose**, **Snap to Tool** | Reset joints or align the control to the current tool |
| **Record**, **Generate** | [Waypoints](#waypoints) and [Motions](#motions) |
| **Motion Check**, **Graph Editor** | Inspect the job or open Blender curves |

Customize shortcuts in [Preferences](preferences.md#quick-bar).

## Joints (FK)

Use the sliders to [pose the arm](../tutorials/pose-fk.md). The pin holds a
joint for IK. A mimic joint follows its source through a driver. **Rest Pose**
resets the current pose. **Key All** writes joint keys at the current frame to
the displayed Action or slot. Turn Live IK off for FK playback. For target-driven motion, key the IK
control’s transform instead.

- **Teach Waypoint…** can key all joints and add a connecting move.
  Its **Update** option requires one unambiguous waypoint at the current
  frame’s motion endpoints.
- **Waypoints from Selected Keys…** [samples whole poses](../tutorials/takes.md#reuse-selected-poses)
  from selected FK frames. It leaves the original handles in the source Action.

## Target (IK) { #inverse-kinematics }

**Add IK Target** creates a pose control at the tool. **Live IK** follows that
control. Use **Snap to Tool** after posing by hand. **Delete Target** removes
the control. To pause solving, toggle Live IK instead. **Target Bone** has a
diamond for keying the choice. Confirm the result on the **Solving to** line.

![The active tool target and its configuration and statistics sections](../assets/images/kinema_ik_solve.png){ .screenshot }

### Configuration

**Find Solutions** searches for alternative arm poses. Step through results
with the arrows. Search again if the goal changes. **Auto Config** can switch
when the current pose fails. Inspect the new elbow and wrist before recording.
A straight move between incompatible configurations can fail.

### Elbow Swivel

On a suitable arm with spare joints, use **Add Elbow Swivel** with PyRoki.
Turn the ring or edit **Swivel**. Pin a rail if it should stay still.
[Animate the target](../tutorials/animate-ik.md) for a hand-directed reach.

## Waypoints

**Record** stores the pose and adds a marker. Recording at a later frame can
connect the new point to the last recording. **Update** stores the current tool
pose and taught joint values on the selected waypoint, affecting every
motion that uses it. The waypoint has no time of its own. Each motion
sets its **Start** and **End** frames.

If the Teach Waypoint dialog cannot identify a unique endpoint, select the
intended row here and click **Update**. **Go To** visits the first motion endpoint that
uses it. With an unused waypoint in a current job, the frame stays put.
Removing a waypoint also removes motions to and from it.

**Relative To** anchors the marker to an object. Leave it empty for a
base-relative point. See [moving workpieces](../tutorials/teach-a-job.md#moving-workpiece).

## Motions

Select a row to edit **From**, **To**, **Move**, **Start** and **End**.
**Joint** keys joint motion. **Linear** follows a tool line with IK.
**Blend** and **Stop** guide optimization. **Resolve Overlaps** shifts later
moves to make room. Review the new end frame before generating.

**Playback and keys** identifies what you are editing. [Edit Copy](../tutorials/takes.md)
creates a separate take. Choose **Return to Job** for job operations.

| Button | When to use it |
| --- | --- |
| **Generate Motion** | Build keys from the [motion plan](../tutorials/teach-a-job.md) and check playback. |
| **Check Motion** or **Check Again** | Compare playback with the plan and available limits. |
| **Optimize Motion** | Optionally reshape the job with PyRoki, then compare and recheck. |
| **Bake to Keyframes** | [Deliver solved motion](../tutorials/bake.md) as ordinary joint keys. |
| **Graph Editor** | [Animate by hand](../tutorials/animate-by-hand.md), even with no waypoints. |
| **Trace Tool** | [Save the path and measured speeds](../tutorials/check-motion.md#trace-the-path) for comparison. |

## Robot Settings

### Meshes at File Origin

Use **Meshes at File Origin** to inspect geometry in its file placement.
Return to the normal display before judging alignment. **Reset Meshes** can
restore imported link meshes after accidental edits. Check intended offsets
first. Keep props as separate attachments.

### Studio Look

For a lighting preview save your scene, then choose **Studio Look**. Pick a
Blender environment, background and optional floor. **Show Environment**
reveals the HDRI to the camera. Kinema creates a studio world, packs the HDRI,
sets EEVEE with ray tracing and switches the scene’s viewports to Rendered.
Undo restores the scene setup. Change viewport shading back manually.

### Bones

![Flange and Tool rows with the Tool selected as the IK goal](../assets/images/kinema_bones_panel.png){ .screenshot }

Use the circle by a joint or **Tool** to choose the IK goal. To mount a prop,
choose the object or collection picker on its parent row. For example, put
a gripper on **Flange**. Kinema creates a linked copy without the source’s
animation and constraints. Position the copy with **Offset from the Bone** or
**G**, **R**, **S**. The offset is measured from the bone head. Scale the
attachment itself. Clearing the picker removes the copy. The separate detach
button keeps the object in place.

### Tool Centre Point

Use **Place Tool…** if you have no tool bone, otherwise **Edit Tool…**.
For direct entry set **Parent Bone**, expand **Tool Offset**, then choose
**Create Tool** or **Update Tool**. See [the tool frame](../concepts/tcp.md).

### External Axes

[Add a track, positioner or tool axis](../tutorials/external-axes.md).
Use its FK slider and hold pin like the other joints.

### Motion Limits { #velocity-limits }

Review the current frame, frame rate, speed and acceleration readouts.
Use **Load Joint Limits…** for a matching YAML file. **Ignore Motion Limits**
disables monitoring for this rig. [Check the available limits](../tutorials/check-motion.md).

### Collision

Fit the robot’s capsules, add selected obstacle objects and inspect the
[collision shapes and clearance](../tutorials/check-motion.md#check-clearance)
before relying on the report.

## Kinema Settings

### Import

Open a [local description](../tutorials/import-your-own.md). **Find a Robot**
uses a [local catalog](catalog.md). **Import Options** controls the next
import, including mesh choices, tool creation, glTF orientation and xacro
arguments.

### Solver

Choose the current rig’s **PyRoki**, **NumPy** or **Off**. Expand **IK Solver
Statistics** under **Target (IK)** for live solve feedback. Use **Re-check**
to refresh availability. If PyRoki is unavailable, see
[Troubleshooting](../troubleshooting.md#solver-unavailable).
