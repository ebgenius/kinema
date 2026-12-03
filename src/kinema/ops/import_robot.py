"""Operators that turn a robot description into a Kinema rig.

One import path -- **Import URDF File**: a local URDF, xacro or MJCF, with
``package://`` references resolved by searching the file's own tree.

Alongside it sits **Browse Robot Catalog**. With a Catalog Folder set, a local
kinema_catalog, it searches that and imports the pick from it. Without one it
searches the offline catalogue (``catalog.index``), imports nothing, and hands
back a ``git clone`` command plus the path of the description file inside that
repository, for the user to fetch by hand. Kinema does not download robots.

Both hand off to :class:`KINEMA_OT_build_robot`, which does the parse and the
rig build in one blocking call behind a wait cursor.

It did not always. The parse ran on a worker thread and the build was chunked
across modal timer ticks, so the viewport stayed alive and Esc could cancel a
long import. Blender's extension guidelines do not allow an extension to start
threads, and that machinery bought responsiveness and nothing else -- so it is
gone, and an import now costs a freeze of a second or two for an arm, longer
for a humanoid, where the time is one Blender mesh-importer call per visual.
"""

from __future__ import annotations

from pathlib import Path

import bpy
from bpy.props import BoolProperty, EnumProperty, FloatProperty, StringProperty
from bpy.types import Operator
from bpy_extras.io_utils import ImportHelper

from ..catalog import index as catalog
from ..io import loader
from ..rig import builder


def import_settings() -> dict:
    """Property annotations shared by the import operators and the sidebar.

    Blender reads properties from a class's *own* ``__annotations__``; it does
    not walk base classes. So a mixin can share methods but not properties, and
    each class merges this dict into its own annotations instead.
    """
    return {
        "bone_length": FloatProperty(
            name="Bone Size",
            description=(
                "Display size of the joint controls. 0 picks one from the robot's scale"
            ),
            default=0.0, min=0.0, max=1.0, subtype="DISTANCE",
        ),
        "enforce_limits": BoolProperty(
            name="Enforce Joint Limits",
            description=(
                "Add limit constraints from the URDF. Turn off to pose past a robot's "
                "real limits for a shot"
            ),
            default=True,
        ),
        "import_visuals": BoolProperty(
            name="Import Meshes",
            description="Load the robot's visual geometry and parent it to the rig",
            default=True,
        ),
        "import_collisions": BoolProperty(
            name="Import Collision Meshes",
            description=(
                "Also load the robot's collision geometry, into its own "
                "collection that starts hidden. These are the coarse hulls a "
                "planner uses, not what the robot looks like"
            ),
            default=False,
        ),
        "gltf_up_axis": EnumProperty(
            name="glTF Up Axis",
            description=(
                "Which way up the robot's .glb and .gltf meshes are written. Nothing in "
                "the file says, and the wrong one turns each mesh 90 degrees about X"
            ),
            items=(
                ("Z", "Z (RViz on Jazzy, Gazebo)",
                 "Coordinates as they are, Z-up like an STL's: how RViz up to Kilted and "
                 "Gazebo read a GLB, and how kinema_catalog writes them. Blender's glTF "
                 "export with +Y Up off"),
                ("Y", "Y (glTF spec)",
                 "Y-up, as the glTF specification has it and RViz from Lyrical on reads "
                 "it. Blender's glTF export as it comes"),
            ),
            default="Z",
        ),
        "create_tcp": BoolProperty(
            name="Create Tool Bone",
            description="Add a tool-centre-point marker at the end of the chain",
            default=True,
        ),
        "xacro_args": StringProperty(
            name="Xacro Arguments",
            description=(
                "Substitution arguments for a xacro file, in the syntax the "
                "xacro command line takes: name:=ur5e ur_type:=ur5e. Ignored "
                "for a plain URDF or MJCF"
            ),
            default="",
        ),
    }


#: The names in :func:`import_settings`, for copying between an operator, the
#: scene property group, and a RigBuildOptions.
SETTING_NAMES = (
    "bone_length", "enforce_limits", "import_visuals", "import_collisions",
    "gltf_up_axis", "create_tcp", "xacro_args",
)


def setting_values(source) -> dict:
    """Read the import settings off an operator or the scene property group."""
    return {name: getattr(source, name) for name in SETTING_NAMES}


def _options_from(source) -> builder.RigBuildOptions:
    values = setting_values(source)
    return builder.RigBuildOptions(
        bone_length=values["bone_length"] or None,
        enforce_limits=values["enforce_limits"],
        import_visuals=values["import_visuals"],
        import_collisions=values["import_collisions"],
        create_tcp=values["create_tcp"],
        gltf_up_axis=values["gltf_up_axis"],
    )


# --------------------------------------------------------------------------
# the builder
# --------------------------------------------------------------------------
class KINEMA_OT_build_robot(Operator):
    """Parse a robot description and build its rig.

    Not exposed in any menu: it is the engine behind the URDF file browser,
    which invokes it with the file already chosen.

    **This blocks.** The parse used to run on a worker thread and the build was
    chunked across modal timer ticks, which kept the viewport alive and let Esc
    cancel a long import. Blender's extension guidelines do not permit an
    extension to start threads, and responsiveness during the import was the
    only thing the thread bought -- so it is a wait cursor and a blocking call
    now, which is what Blender's own importers do. Expect a second or two for an
    arm and longer for a humanoid, where most of the time is one Blender
    mesh-importer call per visual.
    """

    bl_idname = "kinema.build_robot"
    bl_label = "Build Robot Rig"
    bl_description = "Parse and rig a robot description"
    # UNDO so Ctrl+Z removes the rig; deliberately no REGISTER, because the redo
    # panel would re-run the whole import on every parameter tweak.
    bl_options = {"UNDO"}

    # SKIP_SAVE: passed in by the caller, and without it Blender restores the
    # previous invocation's value over it.
    filepath: StringProperty(subtype="FILE_PATH", options={"SKIP_SAVE"})
    __annotations__.update(import_settings())

    def execute(self, context: bpy.types.Context) -> set[str]:
        window_manager = context.window_manager
        # Blender's own "busy" signal: it puts up the wait cursor and takes it
        # down again. Nothing reports progress into it, because nothing can --
        # the UI does not redraw until this returns.
        window_manager.progress_begin(0, 1)
        try:
            return self._build(context)
        finally:
            window_manager.progress_end()

    def _build(self, context: bpy.types.Context) -> set[str]:
        from ..io.xacro_args import parse_args
        from ..prefs import get_prefs, package_search_paths

        result = loader.load_file(
            self.filepath,
            xacro_args=parse_args(self.xacro_args),
            extra_search_paths=package_search_paths(),
        )
        if result.error:
            self.report({"ERROR"}, result.error)
            return {"CANCELLED"}
        if not result.model.actuated_joints:
            self.report({"WARNING"}, f"'{result.model.name}' has no movable joints")

        # Driven by hand rather than through builder.build_rig(), only so that
        # `rig` still holds the partial result if a step raises -- otherwise a
        # failure half way leaves loose objects in the scene.
        rig = builder.RigBuildResult()
        steps = builder.build_rig_iter(result.model, _options_from(self), result=rig)
        try:
            while True:
                next(steps)
        except StopIteration as stop:
            rig = stop.value
        except Exception as exc:  # noqa: BLE001 - reported, never raised at the user
            steps.close()
            builder.discard_rig(rig)
            self.report({"ERROR"}, f"Could not build rig: {exc}")
            return {"CANCELLED"}

        if result.source is not None and rig.armature_object is not None:
            # Record where this came from: the solver reloads the description
            # later to build PyRoki's robot model, and a saved .blend must still
            # know.
            kind, value = result.source
            rig.armature_object[builder.PROP_SOURCE_KIND] = kind
            rig.armature_object[builder.PROP_SOURCE] = value
            # The arguments travel with the source, because the reload needs
            # them just as much as the import did. A UR rig reloaded without
            # `name:=…` fails exactly as the import would have, and the solver
            # answers a failed reload by falling back to NumPy in silence.
            if self.xacro_args:
                rig.armature_object[builder.PROP_XACRO_ARGS] = self.xacro_args

        # The backend the preferences name: the property's own default is PyRoki,
        # whatever they say.
        preferences = get_prefs(context)
        if preferences is not None and rig.armature_object is not None:
            rig.armature_object.kinema_solver_mode = preferences.solver_backend

        for warning in rig.warnings[:3]:
            self.report({"WARNING"}, warning)
        if len(rig.warnings) > 3:
            self.report(
                {"WARNING"}, f"...and {len(rig.warnings) - 3} more mesh warnings"
            )
        self.report(
            {"INFO"},
            f"{result.model.name}: {len(rig.joint_bones)} joints, "
            f"{len(rig.mesh_objects)} meshes, tool at '{rig.tcp_link}'",
        )
        context.scene.kinema.last_import = result.model.name
        return {"FINISHED"}


# --------------------------------------------------------------------------
# entry points
# --------------------------------------------------------------------------
#: The search popup's items, kept referenced: Blender reads a dynamic enum's
#: strings after its callback has returned, so they must outlive the call.
_CATALOG_ITEMS: list = []


def _catalog_items(self, context):
    """Enum items for the catalog search popup, built afresh on each call and held
    in :data:`_CATALOG_ITEMS` until the next."""
    _CATALOG_ITEMS[:] = _catalog_item_list(context)
    return _CATALOG_ITEMS


def _catalog_item_list(context) -> list:
    folder = catalog_folder(context)
    if listed(folder):
        # The Catalog Folder lists what its index lists: the index is curated
        # where it is built, so there is nothing to hide here.
        return [
            (entry.id, entry.name, f"{entry.id} · {entry.format} — {entry.description}")
            for entry in folder.entries
        ]
    props = getattr(context.scene, "kinema", None)
    show_all = bool(getattr(props, "catalog_show_all", False))
    # Both filters move together, or the toggle cannot keep its promise: an
    # entry with no resolved file path is *also* unsupported, so leaving
    # supported_only on would hide it however the toggle is set.
    entries = catalog.search(supported_only=not show_all, include_curated_out=show_all)
    if not entries:
        return [("", "Catalog unavailable", "robots.json could not be read")]
    return [
        (
            entry.key,
            f"{entry.label} — {entry.status}" if entry.status else entry.label,
            f"{entry.key} · {entry.format_label} — {entry.note or entry.description}",
        )
        for entry in entries
    ]


def catalog_folder(context):
    """The Catalog Folder as read, or None where none is set."""
    from ..prefs import catalog_folder as read

    return read(context)


def listed(folder) -> bool:
    """Whether the search lists ``folder``, a Catalog Folder as read, rather than
    the bundled list."""
    return folder is not None and folder.valid


def picked_entry(context, folder=None):
    """The entry last picked in the catalog search, from the list searched now:
    ``folder``'s, the Catalog Folder as read, while it is valid, else the bundled
    list's. None when nothing is picked, or it was picked from another list.

    Pass the folder the caller already read, so both see one list."""
    props = context.scene.kinema
    key = props.catalog_pick
    if folder is None:
        folder = catalog_folder(context)
    source = str(folder.path) if listed(folder) else ""
    if not key or props.catalog_pick_folder != source:
        return None
    return folder.get(key) if source else catalog.get(key)


def import_entry(operator, context: bpy.types.Context, entry) -> set[str]:
    """Import ``entry``, a Catalog Folder's, with the sidebar's Import Options
    and the xacro arguments its index names.

    Where it can't be, ``operator`` reports why; where a submodule only needs
    cloning, the command to clone it goes on the clipboard, as the bundled list's
    picks do."""
    from ..catalog.source import importable, unresolved

    found = importable(entry)
    if found.problem:
        return _refuse(operator, context, found)
    values = setting_values(context.scene.kinema)
    # The index's arguments are this file's; the sidebar's are for whatever file
    # is imported by hand.
    values["xacro_args"] = found.xacro_args
    try:
        return bpy.ops.kinema.build_robot(filepath=str(found.path), **values)
    except RuntimeError as error:
        # build_robot's error report, which an operator called from Python
        # raises. A package in a submodule not cloned is the failure a command
        # fixes; any other is left as it is.
        missing = unresolved(entry, str(error))
        if missing is None:
            raise
        return _refuse(operator, context, missing)


def _refuse(operator, context: bpy.types.Context, found) -> set[str]:
    """Report why ``found``, an entry as importable says, can't be imported,
    with the command that would make it so on the clipboard, where there is
    one."""
    if found.command:
        context.window_manager.clipboard = found.command
        operator.report({"ERROR"}, f"{found.problem}: the command to clone it is on the clipboard")
    else:
        operator.report({"ERROR"}, found.problem)
    return {"CANCELLED"}


class KINEMA_OT_browse_catalog(Operator):
    """Look a robot up in the catalog.

    With a Catalog Folder set, the entries are its index's, and the pick is
    imported from that folder. Without one, they are the bundled list's, and
    since Kinema does not download robot descriptions the pick hands back what
    is hard to find by hand: which repository holds a given robot, at which
    commit, and which of its files -- out of up to 2466 -- is the one to open.
    """

    bl_idname = "kinema.browse_catalog"
    bl_label = "Browse Robot Catalog"
    bl_description = (
        "Search the robot catalog. A pick from the Catalog Folder is imported; while "
        "no folder is set, the bundled list is searched, and a pick from it copies the "
        "git command to download it"
    )
    # UNDO, for the step a pick's import and the pick itself are undone in:
    # build_robot's own is pushed only when it is run as a button is, and an
    # operator called from Python isn't. No REGISTER, as for build_robot: a redo
    # panel would import again on every change.
    bl_options = {"UNDO"}
    # Makes invoke_search_popup show a fuzzy-searchable list of every robot.
    bl_property = "robot_key"

    robot_key: EnumProperty(name="Robot", items=_catalog_items)

    def invoke(self, context: bpy.types.Context, event) -> set[str]:
        context.window_manager.invoke_search_popup(self)
        return {"RUNNING_MODAL"}

    def execute(self, context: bpy.types.Context) -> set[str]:
        key = self.robot_key
        folder = catalog_folder(context)
        if listed(folder):
            entry = folder.get(key)
            if entry is None:
                self.report({"ERROR"}, f"No '{key}' in the Catalog Folder")
                return {"CANCELLED"}
            context.scene.kinema.catalog_pick = key
            context.scene.kinema.catalog_pick_folder = str(folder.path)
            return import_entry(self, context, entry)

        entry = catalog.get(key)
        if entry is None:
            self.report({"ERROR"}, f"Unknown robot '{key}'")
            return {"CANCELLED"}

        context.window_manager.clipboard = entry.clone_command
        context.scene.kinema.catalog_pick = key
        context.scene.kinema.catalog_pick_folder = ""
        self.report(
            {"INFO"}, f"{entry.label}: clone command copied — {entry.handoff_hint}"
        )
        return {"FINISHED"}


class KINEMA_OT_import_catalog_pick(Operator):
    """Import the Catalog Folder's pick again: after cloning the submodule it
    needed, say, or for a second of the same robot."""

    bl_idname = "kinema.import_catalog_pick"
    bl_label = "Import"
    bl_description = "Import the picked robot from the Catalog Folder"
    # As for KINEMA_OT_browse_catalog.
    bl_options = {"UNDO"}

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        folder = catalog_folder(context)
        return listed(folder) and picked_entry(context, folder) is not None

    def execute(self, context: bpy.types.Context) -> set[str]:
        entry = picked_entry(context)
        if entry is None:
            self.report({"ERROR"}, "Nothing picked from the Catalog Folder")
            return {"CANCELLED"}
        return import_entry(self, context, entry)


class KINEMA_OT_open_catalog_repo(Operator):
    """Open the picked robot's repository in a browser."""

    bl_idname = "kinema.open_catalog_repo"
    bl_label = "Open Repository"
    bl_description = "Open this robot's source repository in your web browser"
    bl_options = set()

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        # A Catalog Folder's entries are in the folder: no repository to open.
        return not listed(catalog_folder(context))

    def execute(self, context: bpy.types.Context) -> set[str]:
        entry = picked_entry(context)
        if entry is None:
            self.report({"ERROR"}, "No robot picked")
            return {"CANCELLED"}
        # Strip the .git suffix: that URL is for git, not for a browser.
        url = entry.repo_url.removesuffix(".git")
        bpy.ops.wm.url_open(url=url)
        return {"FINISHED"}


class KINEMA_OT_import_urdf(Operator, ImportHelper):
    bl_idname = "kinema.import_urdf"
    bl_label = "Import URDF"
    bl_description = "Build a Kinema rig from a local URDF or xacro file"
    # See KINEMA_OT_build_robot: it owns the undo step, and REGISTER here would
    # give the file browser a redo panel that re-imports everything.
    bl_options = set()

    filename_ext = ".urdf"
    filter_glob: StringProperty(
        default="*.urdf;*.xacro;*.xml", options={"HIDDEN"}
    )
    __annotations__.update(import_settings())

    def invoke(self, context: bpy.types.Context, event) -> set[str]:
        """Start from whatever the sidebar's Import Options say.

        Without this the panel is decorative. It writes to
        ``scene.kinema``, the file browser reads the operator's own properties,
        and nothing ever copies between them -- so settings chosen in the
        sidebar had no effect on an import. That went unnoticed because the
        catalogue used to be the panel's reader, and it stopped importing in
        0.3.0.

        The browser's own fields still win for a single import; this only
        decides where they start.
        """
        props = getattr(context.scene, "kinema", None)
        if props is not None:
            for name in SETTING_NAMES:
                if hasattr(props, name):
                    setattr(self, name, getattr(props, name))
        return super().invoke(context, event)

    def draw(self, context: bpy.types.Context) -> None:
        layout = self.layout
        layout.use_property_split = True
        column = layout.column()
        for name in SETTING_NAMES:
            column.prop(self, name)
        self._draw_declared_args(layout)

    def _draw_declared_args(self, layout) -> None:
        """List the arguments the selected xacro declares, with their defaults.

        Otherwise the only way to learn what a file wants is to import it and
        read the error, which is a poor trade when the answer is sitting in the
        file. Only this file's own declarations: reaching the ones in its
        includes means rendering it, which is the step that fails.
        """
        path = Path(self.filepath or "")
        if not path.is_file() or not loader.looks_like_xacro(path):
            return

        declared = _declared_args_cached(path)
        if not declared:
            return

        header, body = layout.panel("kinema_declared_args", default_closed=False)
        header.label(text=f"Declared by {path.name}")
        if body is None:
            return
        body.use_property_split = False
        for name, default in declared.items():
            row = body.row()
            row.label(text=name)
            shown = row.row()
            shown.alignment = "RIGHT"
            shown.label(text=default if default else '""')
        body.label(
            text="A default may still be too late to apply; see the docs.",
            icon="INFO",
        )

    def execute(self, context: bpy.types.Context) -> set[str]:
        path = Path(self.filepath)
        if not path.is_file():
            self.report({"ERROR"}, f"No such file: {path}")
            return {"CANCELLED"}

        # A plain call, not a deferred one: build_robot is no longer modal, so
        # there is nothing to escape execute()'s return-value rules for.
        return bpy.ops.kinema.build_robot(
            filepath=str(path), **setting_values(self)
        )


#: One entry, keyed by (path, mtime). ``draw`` runs on every redraw of the file
#: browser -- including while the mouse moves -- so parsing the file each time
#: would read from disk continuously. One entry is enough: the browser shows one
#: selection at a time, and the mtime makes an edited file re-read itself.
_declared_args_cache: tuple[tuple[str, float], dict[str, str]] | None = None


def _declared_args_cached(path: Path) -> dict[str, str]:
    global _declared_args_cache

    from ..io.xacro_args import declared_args

    try:
        key = (str(path), path.stat().st_mtime)
    except OSError:
        return {}
    if _declared_args_cache is not None and _declared_args_cache[0] == key:
        return _declared_args_cache[1]
    found = declared_args(path)
    _declared_args_cache = (key, found)
    return found


def menu_draw(self, context: bpy.types.Context) -> None:
    self.layout.operator(KINEMA_OT_import_urdf.bl_idname, text="Robot URDF (.urdf/.xacro)")


classes = (
    KINEMA_OT_build_robot,
    KINEMA_OT_browse_catalog,
    KINEMA_OT_import_catalog_pick,
    KINEMA_OT_open_catalog_repo,
    KINEMA_OT_import_urdf,
)


def register_props() -> None:
    bpy.types.TOPBAR_MT_file_import.append(menu_draw)


def unregister_props() -> None:
    bpy.types.TOPBAR_MT_file_import.remove(menu_draw)
