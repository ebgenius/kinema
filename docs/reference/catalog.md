# Robot catalog

Kinema 0.7.0 searches a local copy of
[kinema_catalog](https://github.com/ebgenius/kinema_catalog). You can use
**Import URDF File…** without setting up a catalog.

## Set the folder

1. Download the robot descriptions you need. For a Git checkout, initialize
   the submodules for those robots. [Your first robot](../getting-started/first-robot.md)
   shows the commands for a UR5e. Some models need additional submodules.
   Initialize each dependency reported by the importer and retry **Import**.
   For example, TurtleBot 4 also uses Create 3 from `create3_sim`.
2. For an unset or empty catalog, choose **Kinema Settings → Import → Find a Robot
   → Set Catalog Folder…**. To replace a populated catalog, open
   **Preferences → Add-ons → Kinema → Catalog Folder** directly.
3. In the preferences, select the folder containing `catalog.json`. Kinema also
   looks one level down for indexes. Check the entry count and any messages
   in preferences.

!!! warning "A source ZIP can list robots without their files"
    GitHub's **Download ZIP** includes the index but omits Git submodule
    contents. Use a Git checkout with the submodule initialized, or download
    the robot description and meshes separately and open the local description
    with **Import URDF File…**. Some unpacked family archives also have paths
    that do not match the index. See [#239](https://github.com/ebgenius/kinema/issues/239).

## What you get

**Search Catalog…** lists entries by name, category or kind, and format. Try
`arm`, `end effector` or `xacro`. Choosing an entry imports its local file
using the catalog's arguments and your **Import Options**. The entry details
include tags and the description's licence.

The index can list a model whose files you have yet to download. If an import
fails, check that the entry's file and meshes exist under the catalog folder.
Keep the directory structure intact so package paths resolve. After fetching
a missing model, press **Import** on the retained entry to retry. Once a rig
is selected, scroll to **Kinema Settings → Import** to add another one.

## When your robot is not listed

Kinema 0.7.0 reads `catalog.json` with `"schema_version": 2`. Check the
preferences for problems with individual entries. You can also
[import your own description](../tutorials/import-your-own.md).

## Known exceptions

Cassie's MJCF uses ball joints, which Kinema's single-axis rig cannot import.
