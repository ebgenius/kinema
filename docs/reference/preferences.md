# Preferences

**Edit → Preferences → Add-ons → Kinema**, then expand the entry.

## Quick bar

Expand **Quick Bar**. Move buttons up or down, remove shortcuts or add
them from the available list. For manual animation try **Key All** and
**Graph Editor** together. **Reset** restores the shipped layout. The bar
uses two buttons per row, with the first spanning both columns for an odd count.

## Graph Editor

- **Open In** chooses a split below the 3D Viewport or a new window when
  there is no existing Graph Editor.
- **Joints Only** selects the joint bones and filters to selected channels.
  Disable this or select the target after opening to edit IK curves.
- **Normalize** compares curve shapes on a common scale. Turn it off for
  actual values. **Sliders** adds channel controls.
- **Sidebar Follows Playback** refreshes joint values and limits while playing.
  Use **Reset** for Kinema’s defaults. In the Graph Editor itself, open
  **N → Kinema** for **Kinema View** and **Blender Defaults**.

## Motion defaults

**Job as NLA Strips** starts off. Enable it before generating if you want
to [retime strips](../tutorials/takes.md#work-with-nla-strips). **Blend Radius**
sets the initial radius for new motions. Zero requests an exact waypoint.

## Catalog Folder

Select the folder containing the local index. Check the entry count and
any warnings. See [Robot catalog](catalog.md) for the required files.

## Default Solver

Which IK backend new rigs start with. Existing rigs keep whatever they were set to — this
is the default for the *next* one.

| Value | Behaviour |
|---|---|
| **PyRoki** (default) | Limit- and singularity-aware solver. Recommended. |
| **NumPy** | Lightweight damped least squares. No compile step, less robust near singularities. |
| **Off** | New rigs get no IK; they behave as plain FK armatures. |

Setting this to **Off** is reasonable if you mostly do FK work and do not want the solver
compiling on rigs you were not going to solve. You can still add IK per rig afterwards.

See [the two solvers](../concepts/ik.md#the-two-solvers).

## Solve Budget (ms)

*Default: 33. Range: 4–1000.*

If a solve exceeds the budget, Kinema can solve less often during a
drag and catch up when you release. A lower budget prioritizes viewport
responsiveness. Baking is independent of this setting.

## Keep Compiled Solvers

Enabled by default. Keep compiled solvers on disk to speed up later sessions.
Changes take effect on the next Blender start. **Clear** removes cached
compilations, so the next use may require another compile.

## Package Search Paths

*Default: empty.*

Extra directories to look for ROS packages in, searched in addition to the repository
holding the file you are importing.

A xacro reaches other packages by name. A KUKA arm pulls its materials from a sibling
`kuka_resources`; a cell description pulls the robot from wherever that vendor's repository
was cloned. When everything lives in one checkout Kinema finds it without help, because it
indexes the repository around the file you picked.

Add a path here when it does not — typically a workspace laid out as several checkouts side
by side, where the robot and the cell that uses it are separate clones:

```text
~/ros_ws/src/
├── my_cell_description/        ← the file you import
├── kuka_robot_descriptions/    ← referenced by name
└── kuka_resources/             ← referenced by name
```

Point one entry at `~/ros_ws/src` and all three are found.

Kinema identifies a package by the name it **declares** in its `package.xml`, not by the
name of the folder it sits in. Those differ more often than you would expect — GitHub's
`Universal_Robots_ROS2_Description` declares itself `ur_description` — and a description
referring to it by the declared name is correct.

!!! info "Bounded on purpose"
    Kinema does not search your whole drive. Without a search path it looks only inside the
    checkout containing the file you imported, which keeps a mis-typed package name from
    turning into a filesystem crawl.

See [A robot will not import at all](../troubleshooting.md#a-robot-will-not-import-at-all).

## Debug Logging

*Default: off.*

Prints solver diagnostics to the system console.

Normally the solver's internal logging is silenced, because it emits several lines on
every single solve — which, with live IK running, is several lines per frame.

Turn this on when investigating a problem or filing a bug, and open the console first:

- **Windows** — Window → Toggle System Console
- **macOS / Linux** — launch Blender from a terminal to see the output

## Dependency report

The preferences also list every component Kinema depends on and whether it loaded, with a
version number or the import error.

This is the detailed version of the [Solver panel](sidebar.md#solver) status, and it is the
right thing to screenshot when reporting a problem. Use **Re-check** to refresh the list. Include the failing row and
the extension version when filing a report.
