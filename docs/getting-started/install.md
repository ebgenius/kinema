# Install

## Requirements

Blender **5.2 LTS or newer**. The extension includes the solver and file readers.
You can import local robot descriptions right away. For **Search Catalog…**, set up
a [local robot catalog](../reference/catalog.md). Kinema asks for file access to
read robot descriptions and meshes.

!!! warning "Downloads are per-platform"
    Kinema bundles a compiled maths library, so there is a **separate build for each
    operating system**. Downloading the wrong one gives you an add-on that installs and
    then cannot solve. Check the filename before you drag it in.

| Your machine | File | Size |
|---|---|---|
| Windows (Intel/AMD 64-bit) | `kinema-0.7.0-windows_x64.zip` | 116.9 MB |
| Linux (Intel/AMD 64-bit) | `kinema-0.7.0-linux_x64.zip` | 136.8 MB |
| macOS (Apple Silicon) | `kinema-0.7.0-macos_arm64.zip` | 100.1 MB |

Intel Macs are not currently built. If you need one, open an issue.

## Install the extension

Download the zip for your platform from the
[releases page](https://github.com/ebgenius/kinema/releases/tag/v0.7.0), then:

=== "Drag and drop"

    Drag the zip file from your file manager straight into the Blender window. Blender
    recognises an extension zip and opens its install dialog. Confirm, and you are done.

    This is the fastest route and works on all three platforms.

=== "Windows"

    1. **Edit → Preferences → Get Extensions**
    2. Click the dropdown arrow at the top right → **Install from Disk…**
    3. Select `kinema-0.7.0-windows_x64.zip`
    4. Kinema appears in the add-on list, already enabled

    !!! danger "Enable long paths first"
        The bundled maths library unpacks into very deeply nested folders. On a Windows
        profile without long-path support the install fails partway through with
        `WinError 206`. See [Troubleshooting](../troubleshooting.md#windows-winerror-206)
        for recovery steps.

=== "macOS"

    1. **Blender → Settings → Get Extensions**
    2. Click the dropdown arrow at the top right → **Install from Disk…**
    3. Select `kinema-0.7.0-macos_arm64.zip`
    4. Kinema appears in the add-on list, already enabled

=== "Linux"

    1. **Edit → Preferences → Get Extensions**
    2. Click the dropdown arrow at the top right → **Install from Disk…**
    3. Select `kinema-0.7.0-linux_x64.zip`
    4. Kinema appears in the add-on list, already enabled

## Check it worked

Press <kbd>N</kbd> in the 3D viewport to open the sidebar. You should see a **Kinema**
tab down the right-hand edge.

Expand **Kinema Settings → Solver**. Before your first solve, you may see
**PyRoki loads on first use**. After solving a target, look for **PyRoki ready**.

If you see **PyRoki unavailable** and **Using NumPy fallback**, check the
error message and the platform in the ZIP filename. See
[Solver unavailable](../troubleshooting.md#solver-unavailable).

!!! tip "Allow time for first use"
    PyRoki can pause while loading or compiling for a new chain. With
    **Keep Compiled Solvers** enabled, later sessions can reuse cached solvers.
    [Learn what triggers compilation](../concepts/ik.md#why-the-first-solve-is-slow).

## Updating an existing installation

Save your work. If you installed through Blender’s extension repository,
check for an update there. For a manually installed build, use the matching
platform ZIP. Avoid enabling a second copy from another repository. Restart
Blender after replacing the extension and verify the version under
**Preferences → Add-ons → Kinema**. Open an existing project as a copy and
check its tool reference, playback and active Action before saving.

## Next

You have a working install. Now [load a robot and pose it](first-robot.md).
