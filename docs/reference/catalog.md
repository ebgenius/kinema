# Robot catalog

Kinema 0.7.0 searches a local copy of
[kinema_catalog](https://github.com/ebgenius/kinema_catalog). You can use
**Import URDF File…** without setting up a catalog.

## Set the folder

1. Download the robot descriptions you need. For a Git checkout, initialize
   the submodules for those robots. [Your first robot](../getting-started/first-robot.md)
   shows the commands for a UR5e.
2. In **Kinema Settings → Import → Find a Robot**, choose **Set Catalog Folder…**.
3. In the preferences, select the folder containing `catalog.json`. Kinema also
   looks one level down for indexes when several catalog archives are unpacked
   side by side. Check the entry count and any messages in preferences.

## What you get

**Search Catalog…** lists entries by name, category or kind, and format. Try
`arm`, `end effector` or `xacro`. Choosing an entry imports its local file
using the catalog's arguments and your **Import Options**. The entry details
include tags and the description's licence.

The index can list a model whose files you have yet to download. If an import
fails, check that the entry's file and meshes exist under the catalog folder.
Keep the directory structure intact so package paths resolve.

## When your robot is not listed

Check that the folder contains a schema version 2 index. Preferences lists
problems with individual entries. You can also
[import your own description](../tutorials/import-your-own.md).

## Known exceptions

Cassie's MJCF uses ball joints, which Kinema's single-axis rig cannot import.
