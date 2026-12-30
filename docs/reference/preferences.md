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

Kinema searches near the description. Walking upward, a checkout marker
selects that directory, while a package selects its parent. The first
matching boundary wins. A package under `repo/vendor/robot/` can therefore
miss a sibling tree such as `repo/shared/`. Add `repo/` with **+** and retry.

Kinema indexes the name declared in `package.xml` and accepts the folder
name as a fallback. ROS 1 packages with `manifest.xml` use the directory
name. For a `package.xml` example, `Universal_Robots_ROS2_Description`
declares `ur_description`. Prefer the declared name in package URLs.

## Debug Logging

*Default: off.*

Enable this before the first solve. If PyRoki is already loaded, click
**Re-check** after changing the setting to refresh console logging.

Normally the solver's internal logging is silenced, because it emits several lines on
every single solve — which, with live IK running, is several lines per frame.

Turn this on when investigating a problem or filing a bug, and open the console first:

- **Windows** — Window → Toggle System Console
- **macOS / Linux** — launch Blender from a terminal to see the output

## Dependency report

The preferences also list every component Kinema depends on and whether it loaded, with a
version where available, a description for other successful rows or the import error.

This is the detailed version of the [Solver panel](sidebar.md#solver) status, and it is the
right thing to screenshot when reporting a problem. Use **Re-check** to refresh the list. Include the failing row and
the extension version when filing a report.
