# Put a robot on a track

*About ten minutes. You need a robot imported — [your first
robot](../getting-started/first-robot.md) gets you there.*

A robot description usually covers the arm alone. The cell it works in often has more: a
**track** the robot rides along, a **turntable** under its base, a **positioner** turning the
part beside it, a **spindle** on its flange. These are *external axes*. The robot's controller
drives them like extra joints, but the description has never heard of them.

Kinema adds them to the rig as ordinary joint bones. Each one gets:

- a slider in **Joints (FK)**;
- a hold pin;
- limits and a top speed, checked by [Motion Limits](../reference/sidebar.md#velocity-limits);
- keys and bake, like any imported joint.

PyRoki can solve an unpinned axis on the chain to the selected goal.
A standalone positioner sits outside the default tool chain. Releasing
its hold alone leaves IK aimed at the tool. To let IK move the positioner,
[choose the standalone axis as the Target Bone](#aim-at-a-positioner).

## 1. Open the dialog

Open **Robot Settings → External Axes** and click **Add External Axis…**.

For a first test, save a copy and add a single straight track before creating a motion plan.

Start from a **Preset**. Each one only fills in the fields below it, so you can change any of
them afterwards:

| Preset | What it is | Mount |
|---|---|---|
| **Linear Track** | A rail the robot rides along | Under the Robot |
| **Rotary Base** | A turntable under the robot, turning the whole arm | Under the Robot |
| **Positioner** | A turntable beside the robot, turning the part | Standalone |
| **Tool Spindle** | A spindle on the tool, turning about the tool's Z | On the Tool |
| **Tool Slide** | A slide on the tool, pushing along its Z | On the Tool |

The **Mount** says what the axis carries:

- **Under the Robot:** the robot rides it.
- **On the Tool** inserts the axis between the tool bone and its current
  parent. On a new rig that parent is usually **Flange**. If an earlier
  tool axis already carries the TCP, the new axis mounts on that axis.
  On older rigs without a Flange bone it can mount directly on a joint.
  For example, adding a slide after a spindle gives
  **Flange → Spindle → Slide → Tool**.
- **Standalone:** it stands on its own and carries nothing, until you attach a part to it in
  the [Bones panel](../reference/sidebar.md#bones).

## 2. Say how it moves

- **Motion and Direction:** linear or rotary, along or about ±X, ±Y or ±Z of where the axis
  sits. A rotary axis can be **Continuous**, with no end stops.
- **Lower** and **Upper:** its travel.
- **Top Speed:** what [Motion Limits](../concepts/ik.md#joint-speed) warns past.

## 3. Place it, and watch it in the viewport

While the dialog is open, the viewport shows what you'll get, and follows every field as you
drag it:

- the axis itself, a rail and carriage or a base and plate, while **Placeholder** is ticked;
- its **travel**: the carriage outlined at both end stops, or an arc from stop to stop, with
  the limits written beside them;
- for an axis that moves the robot, a see-through **ghost of the robot** where it will stand.

Nothing is solved, and nothing is added to the scene, until you press **OK**. Clicking in the
viewport to look closer closes the dialog, but opening it again brings back what you had.

Two placements say where things go. Each is a location plus roll, pitch and yaw:

- **External axis base:** where the axis sits. For an axis under the robot, it's measured from
  the current robot base. For one on the tool, from the tool.
- **External axis offset:** where what the axis carries sits on its moving part: the robot's
  base, or the TCP.

If the travel includes zero, zero placement offsets preserve the starting
placement. If the range excludes zero, the axis starts at the nearest stop.
An under-robot axis carries the whole arm. A tool-mounted axis moves the
TCP relative to the wrist. A standalone axis carries only what you attach.

## 4. Move it

Press **OK**. The axis appears in the External Axes panel, and its slider is in **Joints
(FK)**.

The new axis starts **held**. With Live IK off, pose the rail with its
slider and key it along with the arm. With Live IK on and the tool targeted,
move the pinned rail to see the arm compensate. Release its pin to let IK
use the rail to extend the arm’s reach.

### Aim at a positioner { #aim-at-a-positioner }

To animate a standalone positioner while the arm follows the tool target,
key the positioner’s slider by hand. Follow these steps to drive the positioner with IK.

1. Add an IK target if needed. In **Robot Settings → Bones**, click the
   circle beside the standalone axis to set it as the **Target Bone**.
2. In **Target (IK)** confirm that **Solving to** names the positioner.
   Release its hold pin in **Joints (FK)** and enable **Live IK**.
3. In Pose Mode rotate the target about the positioner’s axis. Stay within
   its travel. The positioner now follows the target.
4. To resume arm work, pin the positioner again and select **Tool** in
   **Bones**. On older rigs the tool bone may be named **TCP**. Check **Solving to** before posing the arm.

!!! tip "No waiting while you adjust it"
    Right after **OK**, the *Adjust Last Operation* panel lets you change the axis, and every
    change re-runs the add. So the solver doesn't compile during that: live IK uses the
    simpler NumPy solver, and the IK panel says *PyRoki waits until the edit is done*. It
    compiles once, when you move on or leave the axis alone for ten seconds. See
    [why the first solve is slow](../concepts/ik.md#why-the-first-solve-is-slow).

### Key a rail move by hand

1. Choose **Linear Track**, select the direction and check both preview
   stops. For a test with room to travel, use a range from 0 to 1 m.
2. With Live IK off, set the rail slider to **0 m** at frame 1. Use
   **Key All**. At frame 49, set **0.5 m** and key again.
3. In **Graph Editor**, isolate the slide channel and turn off Normalize.
   Try Linear for constant speed, then Bézier for a softer start. At
   24 fps the half-metre travel takes two seconds. Check the peak speed
   in **Motion Limits** when you ease the ends.
4. To keep the tool over a mark instead, enable Live IK with the rail
   pinned, then check reach across the full travel before baking.

## Two tracks, or a track and a turntable

Add a second axis under the robot and it goes in **underneath** the first. It sits just below
the first one's rail, and it carries the first one along with the robot. An X track, then a Y
track, gives you a gantry: the Y track carries the X track, which carries the robot, as if the
X track were already part of the robot. The dialog's "current robot base" is exactly that:
the robot plus whatever it already rides.

## Placeholders

The rail, carriage, base and plate are generated at a size the dialog suggests from the
robot's reach, so they look like part of the robot they belong to. They ride their bones, use
one material you can restyle, and go when the axis goes.

Have a model of the real track? Untick **Placeholder**, then attach your model to the axis
bone in the [Bones panel](../reference/sidebar.md#bones).

## Taking one off

The **✕** beside an axis in the External Axes panel removes it and puts back everything
adding it changed:

- the robot where it stood;
- the TCP, with its offset, for an axis on the tool;
- the IK target, the waypoints and the other axes.

Stacked axes can come off in any order. Something you parented to the axis bone by hand stays
where it is.
