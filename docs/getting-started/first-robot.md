# Your first robot

Ten minutes, start to finish: fetch a robot description, import it, look at what you got,
and move it.

We will use a **UR5e** — a six-jointed industrial arm from Universal Robots. It is the
"default cube" of robot arms: small enough to understand, real enough to be useful.

You will need `git` on your machine for the first step. If you already have a URDF of your
own, skip to [importing your own robot](../tutorials/import-your-own.md) instead — the rest
of this page applies unchanged.

## 1. Open the Kinema tab

In the 3D viewport, press <kbd>N</kbd> to open the sidebar, then click the **Kinema** tab.

Expand **Kinema Settings → Import → Find a Robot**.

## 2. Find the robot

Get the catalog index and the Universal Robots descriptions. Run these commands
in a terminal with Git installed.

```bash
git clone https://github.com/ebgenius/kinema_catalog.git
cd kinema_catalog
git -c url."https://github.com/".insteadOf=git@github.com: submodule update --init -- src/Universal_Robots_ROS2_Description
```

In Blender, click **Set Catalog Folder…** and select the `kinema_catalog` folder
containing `catalog.json`. See [Robot catalog](../reference/catalog.md) for
other ways to set up the folder.

## 3. Import it

In **Find a Robot**, click **Search Catalog…** and type `ur5e`. Choose
**Universal Robots UR5e (arm · xacro)**. Kinema reads the description from disk,
supplies the UR5e arguments and builds the rig.

## 4. Look at what you got

In **Robot Settings**, check that the imported arm has six joints.
In **Pose Mode**, open **Object Data → Bone Collections**. Under **Kinema**,
the **FK** collection contains the joint controls. New 0.7.0 rigs put the
flange and tool marker in **Tool**. Older rigs may show **TCP** instead.
**IK** and **Mechanism** start hidden.

Back in the sidebar, the **Bones** panel lists the same bones as rows. That is where you
point IK at a particular bone, and where you bolt a tool or a cable harness onto a link —
neither of which you need yet, but it is the panel you will come back to. See
[the sidebar reference](../reference/sidebar.md#bones).

## 5. Move it

In the **Joints (FK)** panel there is one slider per joint, labelled with the joint's
real name from the manufacturer's data, and each one is clamped to that joint's true
range of motion — you cannot drive the elbow through the forearm.

Drag a few. The arm moves.

![Screenshot: the Joints (FK) panel, one slider per joint.](../assets/images/kinema_joints_sliders.png){ .screenshot }

**Rest Pose** returns the robot to its home configuration. **Key All** below
the sliders inserts a keyframe on every joint at the current frame.

This is forward kinematics: you set joint angles, the robot's shape follows. It is exactly
how posing an ordinary Blender armature works.

## 6. Now do it the other way round

Open **Target (IK)** and click **Add IK Target**.

You get a control at the robot's tool tip. Grab it and move it — the whole arm
reconfigures to follow, respecting every joint limit. Keyframe that control and you have
animated the robot by animating the thing you actually care about: where the tool goes.

The panel reports how long each solve took, typically a few milliseconds.

![Screenshot: an IK target being dragged, with the "Last solve" readout visible.](../assets/images/kinema_ik_solve.png){ .screenshot }

!!! warning "The first solve takes about 15 seconds"
    Creating the IK target compiles the solver for this specific robot, behind a wait
    cursor. It happens once per robot, never again. Later solves are milliseconds.

## 7. Give it a job

Dragging a control is posing. Robots are usually programmed a level up from that: teach a
few poses, name them, and say how the arm gets from one to the next.

Open the **Waypoints** panel. Pose the robot, press **Record**, and name the row `home`.
Move the playhead to a later frame, pose the robot somewhere else, and press
**Record** again. Recording on a later frame lets Kinema create a **Joint**
motion automatically. The waypoint stores the pose. In **Motions**, select
the new motion. Its **Start** and **End** frames set the timing. Set **Move**
to **Linear** if the tool needs to travel in a straight line.

Press **Generate Motion** and scrub the timeline. Check the report under
**Motions**. If a joint exceeds its speed limit, give the move more frames
and generate again.

See [Teach a robot a job](../tutorials/teach-a-job.md).

## Where to go next

- [Pose a robot by hand](../tutorials/pose-fk.md) — FK in depth, and when it is the right
  tool
- [Animate with an IK target](../tutorials/animate-ik.md) — the real animation workflow
- [Teach a robot a job](../tutorials/teach-a-job.md) — waypoints, joint and linear moves
- [Bake and hand off](../tutorials/bake.md) — make the `.blend` work on machines without
  Kinema
- [Import your own robot](../tutorials/import-your-own.md) — when the robot is not in the
  catalog

