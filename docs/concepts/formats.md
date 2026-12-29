# URDF, xacro and MJCF

Robots do not ship as `.fbx`. They ship as a description file plus a folder of meshes, in
one of a handful of formats. Here is what each one is and what it carries.

## URDF

**Unified Robot Description Format.** An XML file describing a robot as a chain of
[links and joints](links-and-joints.md). It is the closest thing the field has to a
universal format, and most robots you meet will be URDF or convertible to it.

A URDF carries:

- The link structure — what connects to what
- Each joint's type, axis and limits
- Where each mesh sits relative to its link
- Mass and inertia (Kinema ignores these; they matter for simulation, not animation)
- Collision geometry, usually a crude stand-in for the visual mesh

URDF can also define named materials and simple visual colours.
Kinema applies these colours when an imported mesh lacks a material.
Build your animation and scene in Blender.

### The `package://` problem

URDF files refer to meshes with paths like:

```xml
<mesh filename="package://ur_description/meshes/ur5e/forearm.dae"/>
```

Keep the complete ROS package, including meshes and package metadata
(`package.xml` or ROS 1 `manifest.xml`).
Kinema’s automatic search may cover only the package’s parent directory.
For dependencies outside it, add [Package Search Paths](../reference/preferences.md#package-search-paths).
Kinema skips automatic indexing when the package’s parent is a filesystem
root. You cannot add the root as a search path. Add the sibling package
directory itself or move both packages under a common non-root folder.

## xacro

**XML macros.** A URDF with programming in it — variables, arithmetic, conditionals, and
macros that expand into repeated structure.

Manufacturers use xacro because one file can describe a whole family: the same arm with
three different grippers, or a robot whose link lengths are parameters. A `.xacro` is not
a robot description until it has been expanded into one.

Kinema expands xacro on import, so you can point straight at the `.xacro` file. When one
fails, the usual cause is a required argument the file expects to be given — the error
message names it.

## MJCF

**MuJoCo XML.** The format used by the MuJoCo physics engine, and increasingly the
distribution format for robot-learning research — a lot of recent robots appear as MJCF
first and URDF never.

MJCF is richer than URDF about physics: contacts, actuators, tendons, sensors. Kinema
reads only the kinematic subset it needs — bodies, joints, limits, visual geometry and grouped collision geometry —
and ignores the rest.

Kinema treats MJCF geom groups **3, 4 and 5** as collision geometry.
Other groups and ungrouped geoms are visuals. If a visible part uses group
3, the default import skips it. Enable **Import Collision Meshes** and
unhide the robot’s Collision collection to inspect those parts.

Two practical notes:

- MJCF robots frequently ship OBJ meshes without their `.mtl` companion files, and
  Blender's OBJ importer prints errors about the missing files. Check the colours. Kinema keeps existing
  mesh materials and applies inline geom `rgba` only to objects without a
  material. Named MJCF material references are not resolved. You may need
  to restore the material in Blender.
- The IK solver reads URDF internally, so an MJCF rig is bridged by writing the parsed
  structure back out as a minimal URDF. It works, and it is one more moving part.

## `.xml` is ambiguous

Both URDF and MJCF commonly use the `.xml` extension, so the extension tells you nothing.
Kinema looks for `<mujoco` within the first 4096 bytes. A long header
comment can hide that marker. Shorten the comment in a working copy.

## What Kinema does not read

- **SDF** (Gazebo's format) — not supported
- **USD** — Blender can open USD assets. Kinema’s robot importer expects
  a supported robot description to build the joint controls.
- **Vendor project files** — export a supported description and keep
  the meshes and package folders alongside it.

## Which should you want?

Choose a URDF or xacro for a ROS description and MJCF for a MuJoCo model.
Check that the asset includes the visual geometry and that the joints can
be represented as single-axis controls. For xacro, record the arguments
you supplied so you can reproduce the import.

[Import a local description](../tutorials/import-your-own.md) or
[set up the catalog](../reference/catalog.md).
