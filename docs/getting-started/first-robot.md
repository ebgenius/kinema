# Your first robot

The example uses a **Universal Robots UR5e**. It has six actuated joints.
Start in an empty scene. Use Git for the catalog steps, or
[import a local UR5e description](../tutorials/import-your-own.md) and continue
at step 4. For a different model, use [the general FK exercise](../tutorials/pose-fk.md)
with your own joint ranges instead of the six angles below.

## 1. Open the Kinema tab

In the 3D viewport, press <kbd>N</kbd> to open the sidebar, then click the **Kinema** tab.

Expand **Kinema Settings → Import → Find a Robot**.

![The Kinema tab before importing a robot](../assets/images/kinema_panel_empty.png){ .screenshot }

## 2. Find the robot

Get the catalog index and the Universal Robots descriptions. Run these commands
in a terminal with Git installed.

```bash
git clone https://github.com/ebgenius/kinema_catalog.git
cd kinema_catalog
git -c url."https://github.com/".insteadOf=git@github.com: submodule update --init -- src/Universal_Robots_ROS2_Description
```

For an unset or empty catalog, click **Set Catalog Folder…** and select the `kinema_catalog` folder
containing `catalog.json`. See [Robot catalog](../reference/catalog.md) for
other ways to set up the folder.

![A configured catalog and the import options for a new robot](../assets/images/kinema_import_options.png){ .screenshot }

The count depends on your local catalog. If the existing folder already contains
the UR5e files, use **Search Catalog…** directly. Otherwise change
**Preferences → Add-ons → Kinema → Catalog Folder** to the new clone. Leave **Import Meshes**, **Enforce Joint
Limits** and **Create Tool Bone** enabled for this exercise.

## 3. Import it

In **Find a Robot**, click **Search Catalog…** and type `ur5e`. Choose
**Universal Robots UR5e (arm · xacro)**. Kinema reads the description from disk,
supplies the UR5e arguments and builds the rig.

## 4. Check the rig

Select the armature. In **Joints (FK)** look for six sliders. If the robot
is off screen, use **View → Frame Selected** in the viewport. In Armature
Data Properties, expand **Bone Collections → Kinema**. **FK** contains
the joint controls. **Tool** contains the flange and tool marker. **IK** and
**Mechanism** start hidden. An older rig may still have a TCP collection.

## 5. Pose and key it

1. At frame 1, set the sliders in order to **6°, −72°, 83°, −101°, −90°, 0°**.
   Press **Key All**. Keyed fields turn yellow on the current frame.
2. Go to frame 10. Type **−6°, −83°, 96°, −103°, −90°, −8°** and click
   **Key All** again. Scrub between 1 and 10. The arm should draw back.
3. Save a working copy. You now have the opening of the manual animation
   exercise. Leave **Live IK** off for joint playback.

[![UR5e at frame 10, with keyed sliders and the quick bar](../assets/images/kinema_viewport_overview.png)](../assets/images/kinema_viewport_overview.png)

## 6. Choose how to continue

- **Shape the gesture** — [finish the 60-frame performance](../tutorials/animate-by-hand.md)
  in Blender’s Graph Editor. No solver or waypoint setup is needed.
- **Direct the tool** — start on a fresh rig, pose it and
  [add and key an IK target](../tutorials/animate-ik.md).
- **Plan a job** — [record four poses and set their timing](../tutorials/teach-a-job.md)
  or [reuse your keyed poses](../tutorials/takes.md#reuse-selected-poses).
- **Mount a gripper** — [attach geometry to Flange](../reference/sidebar.md#bones)
  and [set the contact point](../concepts/tcp.md).
