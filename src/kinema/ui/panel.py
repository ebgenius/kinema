"""Kinema's 3D viewport sidebar (N-panel).

Layout intent: an animator should see controls, not machinery. The everyday
case -- pick a robot, pose the TCP, tweak a joint -- is always visible, and
diagnostics stay collapsed.

The joint sliders drive the pose bones' real transform channels rather than
proxy properties, so they are keyframable exactly like any other bone channel:
click the dot beside a slider and you get a keyframe on the actual rig.
"""

from __future__ import annotations

import math
import re

import bpy
from bpy.props import (
    BoolProperty,
    EnumProperty,
    FloatProperty,
    FloatVectorProperty,
    IntProperty,
    PointerProperty,
    StringProperty,
)
from bpy.types import Panel, PropertyGroup, UIList

from .. import runtime
from ..ops.import_robot import SETTING_NAMES, import_settings
from ..rig import builder, motion_check
from ..rig.waypoints import MOVE_LINEAR

CATEGORY = "Kinema"


#: The robot each scene's panels last showed, by scene and object name.
_shown: dict[str, str] = {}


def active_rig(context: bpy.types.Context) -> bpy.types.Object | None:
    """The Kinema rig the panel should act on.

    Accepts the active object if it is a rig, otherwise the armature that owns
    the active object -- so selecting a link mesh still shows its robot's
    controls rather than an empty panel -- otherwise a selected rig.

    With no robot selected, the one the panels last showed, so selecting a
    fixture to make it an obstacle doesn't take the panels away; or the
    scene's only robot. In Object Mode only: editing another object is
    something else.
    """
    obj = context.object
    rig = None
    if builder.is_kinema_rig(obj):
        rig = obj
    elif obj is not None and builder.is_kinema_rig(obj.parent):
        rig = obj.parent
    else:
        rig = next(
            (candidate for candidate in context.selected_objects
             if builder.is_kinema_rig(candidate)),
            None,
        )
    scene = getattr(context, "scene", None)
    if scene is None:
        return rig
    if rig is not None:
        _shown[scene.name] = rig.name
        return rig
    if context.mode != "OBJECT":
        return None
    return _last_shown(scene)


def forget() -> None:
    """A new file: its robots and scenes share names, not identities, with the last one's."""
    _shown.clear()


def _last_shown(scene) -> bpy.types.Object | None:
    """The robot ``scene``'s panels last showed, or its only one, if it can be seen."""
    last = scene.objects.get(_shown.get(scene.name, ""))
    if builder.is_kinema_rig(last) and last.visible_get():
        return last
    rigs = [
        obj for obj in scene.objects
        if builder.is_kinema_rig(obj) and obj.visible_get()
    ]
    return rigs[0] if len(rigs) == 1 else None


def is_selected(context: bpy.types.Context, rig: bpy.types.Object) -> bool:
    """Whether the panels show ``rig`` because it, or something on it, is selected."""
    obj = context.object
    return rig == obj or (obj is not None and rig == obj.parent) or rig in context.selected_objects


class KinemaSceneProps(PropertyGroup):
    """Scene-level state. Per-rig state lives on the armature object itself.

    The import settings live here rather than on the catalog operator because
    that operator no longer carries REGISTER -- its redo panel used to re-run
    the entire import on every slider drag. Chosen before the import instead of
    adjusted after it.
    """

    show_ik_target: BoolProperty(name="Target", default=True)
    show_ik_configuration: BoolProperty(name="Configuration", default=False)
    show_ik_swivel: BoolProperty(name="Elbow Swivel", default=False)
    show_ik_statistics: BoolProperty(name="IK Solver Statistics", default=False)
    show_motion_check: BoolProperty(name="Motion Check", default=True)
    show_traces: BoolProperty(name="Traces", default=True)
    last_import: StringProperty(
        name="Last Import",
        description="Most recently imported robot description",
        default="",
    )
    catalog_tag: EnumProperty(
        name="Category",
        description="Filter the catalog by robot type",
        items=_catalog_tags,
    )
    catalog_pick: StringProperty(
        name="Catalog Pick",
        description="Robot most recently looked up in the catalog",
        default="",
    )
    catalog_pick_folder: StringProperty(
        name="Catalog Pick Folder",
        description="The Catalog Folder the pick came from; empty for the bundled list",
        default="",
    )
    catalog_show_all: BoolProperty(
        name="Show All Variants",
        description=(
            "Include entries reviewed as duplicates, broken or partially "
            "supported. Off, only the recommended entry for each robot shows"
        ),
        default=False,
    )
    show_collision: BoolProperty(
        name="Show Collision Shapes",
        description=(
            "Draw the robot's capsules and the obstacles as the Motion Check measures "
            "them, red where they touch"
        ),
        default=True,
    )
    obstacles: PointerProperty(
        name="Obstacles",
        description="The collection whose objects the Motion Check measures the robot against",
        type=bpy.types.Collection,
    )
    # Blender reads properties from a class's own __annotations__ and does not
    # walk base classes, so the shared definitions are merged in rather than
    # inherited. Same trick the import operators use.
    __annotations__.update(import_settings())


def _tag_items():
    from ..catalog import index as catalog

    try:
        tags = catalog.available_tags()
    except Exception:  # noqa: BLE001
        tags = []
    return [("", "All", "Every robot in the catalog")] + [
        (tag, tag.replace("_", " ").title(), f"Robots tagged '{tag}'") for tag in tags
    ]


#: The Category filter's items, kept referenced: Blender reads a dynamic enum's
#: strings after its callback has returned.
_TAG_ITEMS: list = []


def _catalog_tags(_self, _context) -> list:
    """The Category filter's items. A module function, not a lambda: see
    tests/unit/test_property_callbacks.py."""
    _TAG_ITEMS[:] = _tag_items()
    return _TAG_ITEMS


def _draw_catalog(layout, context: bpy.types.Context) -> None:
    """The catalogue lookup: search, then what to do with the answer.

    With a Catalog Folder set, the search lists its index, and the answer is the
    entry and the file it names there. Without one, it lists the bundled list,
    and Kinema cannot download the description, so the useful output is the clone
    command and -- above all -- *which file in the repository to open*. A user
    who clones mujoco_menagerie and is left to find one robot among 2466 files
    has not been helped.
    """
    from ..ops.import_robot import catalog_folder, listed, picked_entry
    from ..prefs import CATALOG_URL

    props = context.scene.kinema
    folder = catalog_folder(context)

    if listed(folder):
        # The Catalog Folder's entries, imported from it as picked.
        layout.label(text=f"Catalog Folder: {len(folder.entries)} entries", icon="ASSET_MANAGER")
        layout.operator("kinema.browse_catalog", text="Search Catalog…", icon="VIEWZOOM")
        entry = picked_entry(context, folder)
        if entry is None:
            return
        box = layout.box()
        box.label(text=entry.name, icon="OUTLINER_OB_ARMATURE")
        column = box.column(align=True)
        column.label(text=entry.description)
        if entry.licence_note:
            column.label(text=entry.licence_note, icon="INFO")
        column.label(text=entry.relative_path, icon="FILE_TICK")
        box.operator("kinema.import_catalog_pick", text="Import", icon="IMPORT")
        return

    layout.label(text="Kinema does not download robots.", icon="INFO")
    if folder is None:
        layout.label(text=f"Catalog Folder: get it from {CATALOG_URL}", icon="ASSET_MANAGER")
    else:
        layout.label(text="Catalog Folder: nothing to list there", icon="ERROR")
    layout.operator("kinema.browse_catalog", text="Search Catalog…", icon="VIEWZOOM")
    layout.prop(props, "catalog_show_all")

    entry = picked_entry(context, folder)
    if entry is None:
        return

    box = layout.box()
    box.label(text=entry.label, icon="OUTLINER_OB_ARMATURE")
    if entry.status:
        box.label(text=entry.note or entry.status, icon="ERROR")

    column = box.column(align=True)
    column.label(text="Clone command copied to clipboard:")
    column.label(text=f"{entry.clone_dir}", icon="FILE_FOLDER")
    if entry.file_path:
        column.label(text=f"then open: {entry.file_path}", icon="FILE_TICK")
    else:
        column.label(text="file unknown; look inside after cloning", icon="QUESTION")

    box.operator("kinema.open_catalog_repo", text="Open Repository", icon="URL")


def whole_list(count: int) -> dict:
    """``template_list`` sizes for a list that shows every row it has.

    A list holding more rows than it shows scrolls itself under the mouse
    wheel, and the sidebar stops dead wherever the pointer crosses it. Shown
    whole, it has nothing to scroll, and the wheel scrolls the sidebar.
    """
    rows = max(count, 1)
    return {"rows": rows, "maxrows": rows}


#: Where each top-level panel stands in the Kinema tab, top first. Blender keeps
#: the order a user drags them into, per file; these are where they start.
ORDER_QUICK_BAR = 0
ORDER_JOINTS = 1
ORDER_IK = 2
ORDER_WAYPOINTS = 3
ORDER_MOTIONS = 4
ORDER_SETTINGS = 5
ORDER_KINEMA = 6


def section(layout, context, name: str, label: str, icon: str, buttons=None):
    """A collapsible section in a darker box of its own: one thin header row -- the
    triangle, an icon, the label, and ``buttons`` (a function drawing into a row)
    at its right -- as add-ons' own sidebar sections go. Open or closed by the
    scene's ``name``. Returns where its contents go, or None while it is closed."""
    props = context.scene.kinema
    shown = bool(getattr(props, name))
    box = layout.box()
    header = box.row()
    header.prop(props, name, text="", icon="TRIA_DOWN" if shown else "TRIA_RIGHT", emboss=False)
    header.label(text=label, icon=icon)
    if buttons is not None:
        right = header.row()
        right.alignment = "RIGHT"
        buttons(right)
    return box.column() if shown else None


class KinemaPanelBase:
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = CATEGORY


class KINEMA_PT_quick_bar(KinemaPanelBase, Panel):
    """The buttons used all the time, above every panel, under a header naming
    the robot shown and its joints.

    A panel like the others, first to begin with: dragged, collapsed or pinned
    as they are. Blender outlines a panel with no header just the same, so a
    header costs nothing and says whose buttons they are. With no robot, it
    offers to import one.
    """

    bl_idname = "KINEMA_PT_quick_bar"
    bl_label = ""
    bl_order = ORDER_QUICK_BAR

    def draw_header(self, context: bpy.types.Context) -> None:
        rig = active_rig(context)
        if rig is None:
            self.layout.label(text="No robot", icon="ARMATURE_DATA")
            return
        self.layout.label(text=rig.get(builder.PROP_ROBOT_NAME, rig.name), icon="ARMATURE_DATA")

    def draw(self, context: bpy.types.Context) -> None:
        from . import quick_bar

        layout = self.layout
        rig = active_rig(context)
        if rig is None:
            row = layout.row()
            row.scale_y = 1.2
            row.operator("kinema.import_urdf", text="Import URDF File…", icon="FILE_FOLDER")
            return

        from ..prefs import get_prefs, quick_button_keys

        quick_bar.draw(layout, context, rig, quick_button_keys(get_prefs(context)))


class KINEMA_PT_main(KinemaPanelBase, Panel):
    """The robot's settings: what is set once -- importing, bones, the TCP,
    external axes, limits, collision and the solver -- as subpanels, under the
    everyday panels. Its header names the robot."""

    bl_idname = "KINEMA_PT_main"
    bl_label = "Robot Settings"
    bl_order = ORDER_SETTINGS

    def draw_header(self, context: bpy.types.Context) -> None:
        rig = active_rig(context)
        if rig is not None:
            self.layout.label(text=rig.get(builder.PROP_ROBOT_NAME, rig.name))

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        return active_rig(context) is not None

    def draw(self, context: bpy.types.Context) -> None:
        layout = self.layout
        rig = active_rig(context)
        layout.label(text=f"{len(builder.joint_bones(rig))} joints", icon="ARMATURE_DATA")

        # The robot's meshes, where the import put them: put back on their links,
        # or moved to where the file has them. Only with meshes to move, so it
        # doesn't suggest a rig has meshes when it has none.
        if builder.link_meshes(rig):
            column = layout.column(align=True)
            column.operator("kinema.reset_link_meshes", text="Reset Meshes", icon="LOOP_BACK")
            column.prop(rig, "kinema_meshes_at_file_origin", icon="EXPORT")
            if rig.kinema_meshes_at_file_origin:
                # Warned loudly: the meshes no longer move with the rig.
                layout.label(text="Meshes are off the rig", icon="ERROR")
        layout.operator("kinema.studio_look", icon="SHADING_RENDERED")
        from ..ops import locate

        if locate.description_missing(rig):
            # Where the file went missing: on another machine, or moved. The
            # solver can't build from it until it is found again.
            box = layout.box()
            box.label(text="Description file missing", icon="ERROR")
            box.label(text=locate.file_name(rig.get(builder.PROP_SOURCE)), icon="BLANK1")
            box.operator(
                "kinema.locate_description", text="Locate Description…", icon="FILE_FOLDER"
            )


class KINEMA_PT_kinema(KinemaPanelBase, Panel):
    """What is Kinema's rather than a robot's: importing another robot, and the
    solver -- which one drives the robot shown, and whether PyRoki is there."""

    bl_idname = "KINEMA_PT_kinema"
    bl_label = "Kinema Settings"
    bl_order = ORDER_KINEMA

    def draw(self, context: bpy.types.Context) -> None:
        pass


class KINEMA_PT_import(KinemaPanelBase, Panel):
    bl_idname = "KINEMA_PT_import"
    bl_parent_id = "KINEMA_PT_kinema"
    bl_label = "Import"
    bl_order = 0

    def draw(self, context: bpy.types.Context) -> None:
        layout = self.layout

        column = layout.column(align=True)
        column.scale_y = 1.2
        column.operator("kinema.import_urdf", text="Import URDF File…", icon="FILE_FOLDER")

        header, body = layout.panel("kinema_find_robot", default_closed=True)
        header.label(text="Find a Robot")
        if body is not None:
            _draw_catalog(body, context)

        header, body = layout.panel("kinema_import_options", default_closed=True)
        header.label(text="Import Options")
        if body is not None:
            body.use_property_split = True
            for name in SETTING_NAMES:
                body.prop(context.scene.kinema, name)


class KINEMA_PT_joints(KinemaPanelBase, Panel):
    bl_idname = "KINEMA_PT_joints"
    bl_order = ORDER_JOINTS
    bl_label = "Joints (FK)"

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        return active_rig(context) is not None

    def draw(self, context: bpy.types.Context) -> None:
        layout = self.layout
        rig = active_rig(context)
        joints = builder.joint_bones(rig)

        if not joints:
            layout.label(text="This rig has no movable joints", icon="INFO")
            return

        from ..ops import velocity

        # Red on the slider of a joint moving faster, or speeding up harder,
        # than its limits allow here, so the warning sits on the control that
        # fixes it.
        flagged = {reading.joint for reading in velocity.warnings(rig, context.scene)}

        layout.operator("kinema.reset_pose", text="Rest Pose", icon="LOOP_BACK")
        # In a box, as the quick bar's buttons are.
        column = layout.box().column(align=True)
        for pose_bone in joints:
            bone = pose_bone.bone
            is_revolute = bone.get(builder.PROP_JOINT_TYPE, "revolute") != "prismatic"
            row = column.row(align=True)
            row.alert = pose_bone.name in flagged
            # index=1 is the Y channel: the one aligned to the joint axis.
            if is_revolute:
                row.prop(pose_bone, "rotation_euler", index=1, text=pose_bone.name)
            else:
                row.prop(pose_bone, "location", index=1, text=pose_bone.name)
            # Beside the slider it governs: a held joint is the one you move
            # here, or by dragging its bone, while IK solves the rest.
            held = getattr(pose_bone, "kinema_ik_hold", False)
            row.prop(
                pose_bone, "kinema_ik_hold", text="",
                icon="PINNED" if held else "UNPINNED", emboss=False,
            )

            # The limit constraint the joint has: on its turn, or on its slide.
            limited = builder.PROP_LOWER in bone
            icon = ("CON_ROTLIMIT" if is_revolute else "CON_LOCLIMIT") if limited else "BLANK1"
            sub = row.row(align=True)
            sub.enabled = limited
            sub.label(text="", icon=icon)
        layout.operator("kinema.key_joints", text="Key All", icon="DECORATE_KEYFRAME")


class KINEMA_PT_motion_limits(KinemaPanelBase, Panel):
    """Each joint's speed and acceleration at this frame, against its limits.

    Each kind of limit has a sub-panel of its own; this holds what they share.
    """

    bl_idname = "KINEMA_PT_motion_limits"
    bl_parent_id = "KINEMA_PT_main"
    bl_order = 4
    bl_label = "Motion Limits"
    bl_options = {"DEFAULT_CLOSED"}

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        return active_rig(context) is not None

    def draw_header(self, context: bpy.types.Context) -> None:
        from ..ops import velocity

        # Flagged in the header too, so a closed section still says so.
        if velocity.warnings(active_rig(context), context.scene):
            self.layout.label(text="", icon="ERROR")

    def draw(self, context: bpy.types.Context) -> None:
        layout = self.layout
        scene = context.scene
        layout.prop(active_rig(context), "kinema_ignore_velocity")
        layout.prop(active_rig(context), "kinema_tcp_speed_limit")
        fps = scene.render.fps / scene.render.fps_base
        layout.label(text=f"Frame {scene.frame_current} at {fps:g} fps", icon="TIME")
        layout.operator(
            "kinema.load_joint_limits", text="Load Joint Limits…", icon="FILE_FOLDER"
        )


def _draw_checked(layout, context, kind: str, *, missing: tuple[str, ...], unknown: str) -> None:
    """One row per joint with a ``kind`` limit: what it measures here, against it.

    A rig whose limits are ignored lists the limits alone, greyed: nothing is
    measured for it, so ignoring a rig also saves the work.
    """
    from ..ops import velocity
    from ..rig.velocity import ORDERS, SPEED, format_rate

    rig = active_rig(context)
    scene = context.scene
    ignored = velocity.ignored(rig)
    if ignored:
        readings = velocity.limits(rig, kind)
    elif kind == SPEED:
        readings = velocity.readings(rig, scene)
    else:
        readings = velocity.acceleration_readings(rig, scene)
    if not readings:
        for index, line in enumerate(missing):
            layout.label(text=line, icon="INFO" if index == 0 else "BLANK1")
        return

    degrees = scene.unit_settings.system_rotation == "DEGREES"
    column = layout.column(align=True)
    column.active = not ignored
    for reading in readings:
        row = column.row(align=True)
        row.alert = reading.over
        row.label(text=reading.joint, icon="ERROR" if row.alert else "BLANK1")
        value, limit = (
            format_rate(
                number, prismatic=reading.prismatic, degrees=degrees, order=ORDERS[kind]
            )
            for number in (reading.speed, reading.limit)
        )
        sub = row.row(align=True)
        sub.alignment = "RIGHT"
        sub.label(text=f"limit {limit}" if ignored else f"{value}  of  {limit}")

    if not ignored and any(reading.speed is None for reading in readings):
        # Only a joint live IK drives can read "—": the frames before are
        # remembered, not stored, and a jump leaves nothing to compare.
        layout.label(text=unknown, icon="INFO")


class KINEMA_PT_motion_speed(KinemaPanelBase, Panel):
    """Each joint's speed at this frame, against its velocity limit."""

    bl_idname = "KINEMA_PT_motion_speed"
    bl_parent_id = "KINEMA_PT_motion_limits"
    bl_label = "Speed"

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        return active_rig(context) is not None

    def draw(self, context: bpy.types.Context) -> None:
        from ..rig.velocity import SPEED

        _draw_checked(
            self.layout, context, SPEED,
            missing=("No velocity limits on this rig",),
            unknown="— : play or step a frame to measure",
        )


class KINEMA_PT_motion_acceleration(KinemaPanelBase, Panel):
    """Each joint's acceleration at this frame, against its acceleration limit."""

    bl_idname = "KINEMA_PT_motion_acceleration"
    bl_parent_id = "KINEMA_PT_motion_limits"
    bl_label = "Acceleration"

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        return active_rig(context) is not None

    def draw(self, context: bpy.types.Context) -> None:
        from ..rig.velocity import ACCELERATION

        # URDF has no field for it, so most rigs start with none: say where
        # they come from.
        _draw_checked(
            self.layout, context, ACCELERATION,
            missing=("No acceleration limits on this rig", "A joint_limits.yaml can add them"),
            unknown="— : play or step two frames to measure",
        )


class KINEMA_PT_motion_unchecked(KinemaPanelBase, Panel):
    """Jerk and effort limits: kept on each joint and listed, not checked.

    Why neither is checked is in ``rig/velocity.py``.
    """

    bl_idname = "KINEMA_PT_motion_unchecked"
    bl_parent_id = "KINEMA_PT_motion_limits"
    bl_label = "Not Checked"
    bl_options = {"DEFAULT_CLOSED"}

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        return active_rig(context) is not None

    def draw(self, context: bpy.types.Context) -> None:
        from ..ops.velocity import stored_limit
        from ..rig.velocity import format_effort, format_rate

        layout = self.layout
        rig = active_rig(context)
        degrees = context.scene.unit_settings.system_rotation == "DEGREES"
        column = layout.column(align=True)
        listed = False
        for pose_bone in builder.joint_bones(rig):
            prismatic = pose_bone.bone.get(builder.PROP_JOINT_TYPE, "revolute") == "prismatic"
            jerk = stored_limit(pose_bone, builder.PROP_JERK)
            effort = stored_limit(pose_bone, builder.PROP_EFFORT)
            parts = []
            if jerk is not None:
                parts.append(format_rate(jerk, prismatic=prismatic, degrees=degrees, order=3))
            if effort is not None:
                parts.append(format_effort(effort, prismatic=prismatic))
            if not parts:
                continue
            listed = True
            row = column.row(align=True)
            row.label(text=pose_bone.name, icon="BLANK1")
            sub = row.row(align=True)
            sub.alignment = "RIGHT"
            sub.label(text="   ".join(parts))
        if not listed:
            layout.label(text="No jerk or effort limits on this rig", icon="INFO")


def _joint_indices(rig: bpy.types.Object) -> dict[str, int]:
    """Bone name -> its index into ``builder.joint_bones``.

    That index, not the name, is what ``kinema_ik_tip`` stores: an integer is
    keyframable and a bone reference is not.
    """
    return {bone.name: index for index, bone in enumerate(builder.joint_bones(rig))}


def tcp_exists(rig: bpy.types.Object) -> bool:
    """Whether this rig has a TCP marker that is actually there.

    The property outlives the bone -- delete the marker in Edit mode and
    ``kinema_tcp_bone`` still names it. Testing the property's bare truthiness
    had the panel say "No TCP on this rig" and offer "Update TCP" in the same
    breath, so both halves ask this instead.
    """
    if rig is None:
        return False
    name = rig.get(builder.PROP_TCP_BONE)
    return bool(name) and name in rig.pose.bones


def _rotation_channel(obj: bpy.types.Object) -> str:
    """The rotation property ``obj.rotation_mode`` actually evaluates."""
    if obj.rotation_mode == "QUATERNION":
        return "rotation_quaternion"
    if obj.rotation_mode == "AXIS_ANGLE":
        return "rotation_axis_angle"
    return "rotation_euler"


def tip_index_of(rig: bpy.types.Object, pose_bone) -> int | None:
    """The ``kinema_ik_tip`` value that aims at ``pose_bone``, or None.

    Joint bones map to their index; the TCP marker maps to -1, the default.
    Everything else -- Root, the IK control -- is not a thing the solver can
    aim at and gets no radio button.
    """
    if builder.PROP_JOINT_NAME in pose_bone.bone:
        return _joint_indices(rig).get(pose_bone.name)
    tcp_name = builder.tool_bone_name(rig)
    return -1 if pose_bone.name == tcp_name else None


def active_bone(rig: bpy.types.Object) -> bpy.types.PoseBone | None:
    """The bone the Bones list has highlighted, if it still exists."""
    if rig is None:
        return None
    bones = rig.pose.bones
    index = getattr(rig, "kinema_active_bone_index", 0)
    return bones[index] if 0 <= index < len(bones) else None


class KINEMA_UL_bones(UIList):
    """One row per bone: aim IK at it, and hang something off it.

    Both controls belong on the same row because they answer the same
    question -- what is this bone for? -- and because dressing a robot means
    walking the whole list once, not opening a dialog per link.
    """

    def draw_item(
        self, context, layout, data, item, icon, active_data, active_propname, index
    ):
        rig = item.id_data
        attachment = builder.bone_attachment(rig, item.name)
        index = tip_index_of(rig, item)

        split = layout.split(factor=0.42, align=True)

        left = split.row(align=True)
        target = left.row(align=True)
        if index is not None:
            selected = index == getattr(rig, "kinema_ik_tip", -1)
            operator = target.operator(
                "kinema.set_ik_tip",
                text="",
                icon="RADIOBUT_ON" if selected else "RADIOBUT_OFF",
                emboss=False,
            )
            operator.index = index
        else:
            # Root and the IK control cannot be solved to, so they get a spacer
            # rather than a dead button. The TCP marker is not among them: it is
            # the default target, and without a row of its own there would be no
            # way back to it from the list once a joint had been picked.
            target.label(text="", icon="BLANK1")
        left.label(text=item.name)

        right = split.row(align=True)
        right.prop(item, "kinema_attach_type", text="", icon_only=True, expand=True)
        if item.kinema_attach_type == "COLLECTION":
            right.prop(item, "kinema_attach_collection", text="")
        else:
            right.prop(item, "kinema_attach_object", text="")
        remove = right.row(align=True)
        remove.enabled = attachment is not None
        remove.operator(
            "kinema.detach_from_bone", text="", icon="X", emboss=False
        ).bone = item.name

    def filter_items(self, context, data, propname):
        """Hide the IK control bone; it is a goal, not a part of the robot."""
        bones = getattr(data, propname)
        rig = data.id_data
        ik_name = rig.get(builder.PROP_IK_BONE)

        flags = [
            0 if bone.name == ik_name else self.bitflag_filter_item for bone in bones
        ]
        if self.filter_name:
            matched = bpy.types.UI_UL_list.filter_items_by_name(
                self.filter_name, self.bitflag_filter_item, bones, "name"
            )
            flags = [f & m for f, m in zip(flags, matched, strict=True)]
        return flags, []


class KINEMA_PT_bones(KinemaPanelBase, Panel):
    bl_idname = "KINEMA_PT_bones"
    bl_parent_id = "KINEMA_PT_main"
    bl_order = 1
    bl_label = "Bones"

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        return active_rig(context) is not None

    def draw(self, context: bpy.types.Context) -> None:
        layout = self.layout
        rig = active_rig(context)

        ik_name = rig.get(builder.PROP_IK_BONE)
        shown = sum(1 for pose_bone in rig.pose.bones if pose_bone.name != ik_name)
        layout.template_list(
            "KINEMA_UL_bones", "", rig.pose, "bones", rig, "kinema_active_bone_index",
            **whole_list(shown),
        )

        pose_bone = active_bone(rig)
        if pose_bone is None:
            return

        attachment = builder.bone_attachment(rig, pose_bone.name)
        if attachment is None:
            layout.label(text=f"Nothing attached to '{pose_bone.name}'", icon="INFO")
            return

        row = layout.row(align=True)
        row.operator(
            "kinema.select_attachment", text=attachment.name, icon="RESTRICT_SELECT_OFF"
        ).bone = pose_bone.name
        row.operator(
            "kinema.detach_from_bone", text="", icon="UNLINKED"
        ).bone = pose_bone.name

        # The offset *is* the attachment's own transform -- the bone parenting
        # is set up so that a zero transform sits it exactly on the joint --
        # which is why these are plain object channels and keyframe like any
        # other.
        header, body = layout.panel("kinema_attach_offset", default_closed=True)
        header.label(text="Offset from the Bone")
        if body is not None:
            body.use_property_split = True
            body.use_property_decorate = True
            body.prop(attachment, "location")
            # An attachment keeps its source's rotation_mode, so the Euler
            # channel is not necessarily the one Blender is reading -- drawing
            # it unconditionally would offer a field that silently does nothing
            # on a quaternion or axis-angle source.
            body.prop(attachment, "rotation_mode", text="Rotation Mode")
            body.prop(attachment, _rotation_channel(attachment), text="Rotation")
            body.prop(attachment, "scale")
            body.operator(
                "kinema.reset_attachment_offset", text="Reset", icon="LOOP_BACK"
            ).bone = pose_bone.name


class KINEMA_UL_waypoints(UIList):
    """One row per taught waypoint: a pose, with no time of its own.

    When the robot is there, and how it gets there, is the motions': see
    rig/waypoints.py.
    """

    def draw_item(
        self, context, layout, data, item, icon, active_data, active_propname, index
    ):
        row = layout.row(align=True)
        row.prop(item, "name", text="", emboss=False, icon="EMPTY_ARROWS")
        from ..ops import references

        # What the waypoint is relative to now, which a marker parented by hand
        # decides before the field catches up.
        if references.reference_of(data, item) is not None:
            row.label(text="", icon="CON_CHILDOF")
        row.operator(
            "kinema.goto_waypoint", text="", icon="PLAY", emboss=False
        ).index = index


class KINEMA_UL_motions(UIList):
    """One row per motion: its name, its move and its frames, in time order.

    Sorted by start frame, because the frames are the job's order, as strips in
    the NLA are. The list's own index is only ever "which row is highlighted".
    """

    def draw_item(
        self, context, layout, data, item, icon, active_data, active_propname, index
    ):
        row = layout.row(align=True)
        row.prop(item, "name", text="", emboss=False, icon="ANIM")
        sub = row.row(align=True)
        sub.scale_x = 0.55
        sub.prop(item, "move", text="")
        row.label(text=f"{item.frame_start}-{item.frame_end}")

    def filter_items(self, context, data, propname):
        items = getattr(data, propname)
        order = bpy.types.UI_UL_list.sort_items_helper(
            list(enumerate(items)), lambda pair: pair[1].frame_start
        )
        flags = [self.bitflag_filter_item] * len(items)
        if self.filter_name:
            flags = bpy.types.UI_UL_list.filter_items_by_name(
                self.filter_name, self.bitflag_filter_item, items, "name"
            )
        return flags, order


class KINEMA_PT_waypoints(KinemaPanelBase, Panel):
    bl_idname = "KINEMA_PT_waypoints"
    bl_order = ORDER_WAYPOINTS
    bl_label = "Waypoints"

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        return active_rig(context) is not None

    def draw(self, context: bpy.types.Context) -> None:
        layout = self.layout
        rig = active_rig(context)

        row = layout.row(align=True)
        row.operator("kinema.add_waypoint", text="Record", icon="KEYFRAME_HLT")
        row.operator("kinema.update_waypoint", text="Update", icon="FILE_REFRESH")
        row.operator("kinema.remove_waypoint", text="", icon="X")

        if not rig.kinema_waypoints:
            layout.label(text="Pose the robot, then Record", icon="INFO")
            return

        layout.template_list(
            "KINEMA_UL_waypoints", "", rig, "kinema_waypoints",
            rig, "kinema_active_waypoint", **whole_list(len(rig.kinema_waypoints)),
        )
        index = rig.kinema_active_waypoint
        if 0 <= index < len(rig.kinema_waypoints):
            waypoint = rig.kinema_waypoints[index]
            layout.prop(waypoint, "reference", icon="CON_CHILDOF")
            note = reference_note(rig, waypoint)
            if note:
                layout.label(text=note, icon="INFO")


def reference_note(rig, waypoint) -> str:
    """What the panel says where a waypoint's marker has been parented by hand to
    another object than its field names, until an operator catches the field up."""
    from ..ops import references

    held = references.carried(rig, waypoint)
    if held is not None:
        if held == rig:
            return "Its marker is parented to the robot's own bone: parent it elsewhere"
        return f"Its marker is parented to '{held.name}', which the robot carries"
    part = references.on_a_part(rig, waypoint)
    if part is not None:
        return f"Its marker is parented to a part of '{part.name}': parent it to an object"
    actual = references.reference_of(rig, waypoint)
    if actual == waypoint.reference:
        return ""
    if actual is None:
        return "Its marker is parented to the robot, so it's relative to the base"
    return f"Its marker is parented to '{actual.name}', so it's relative to that"


class KINEMA_PT_motions(KinemaPanelBase, Panel):
    """The moves between waypoints, each with its own frames, and the job they make."""

    bl_idname = "KINEMA_PT_motions"
    bl_order = ORDER_MOTIONS
    bl_label = "Motions"

    # Shown with no waypoints too: Bake to Keyframes and Graph Editor don't need
    # them, and a button taken off the quick bar must still be here.
    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        return active_rig(context) is not None

    def draw(self, context: bpy.types.Context) -> None:
        layout = self.layout
        rig = active_rig(context)

        if not len(rig.kinema_waypoints):
            layout.label(text="Record waypoints to make motions between", icon="INFO")
        else:
            row = layout.row(align=True)
            row.operator("kinema.add_motion", text="Add", icon="ADD")
            row.operator("kinema.remove_motion", text="", icon="X")
            if not len(rig.kinema_motions):
                text, icon = motions_note(rig)
                layout.label(text=text, icon=icon)
            else:
                layout.template_list(
                    "KINEMA_UL_motions", "", rig, "kinema_motions",
                    rig, "kinema_active_motion", **whole_list(len(rig.kinema_motions)),
                )
                index = rig.kinema_active_motion
                if 0 <= index < len(rig.kinema_motions):
                    motion = rig.kinema_motions[index]
                    box = layout.column(align=True)
                    box.prop_search(motion, "start_name", rig, "kinema_waypoints", text="From")
                    box.prop_search(motion, "end_name", rig, "kinema_waypoints", text="To")
                    box.prop(motion, "move")
                    blend = box.row(align=True)
                    radius = blend.row(align=True)
                    # A stop meets the waypoint: no radius to blend by.
                    radius.active = not motion.stop
                    radius.prop(motion, "blend")
                    blend.prop(motion, "stop", toggle=True)
                    frames = layout.row(align=True)
                    frames.prop(motion, "frame_start")
                    frames.prop(motion, "frame_end")
                    layout.label(text=f"{motion.duration} frames", icon="TIME")
                from ..ops.waypoints import clash_text, job_clashes

                found = job_clashes(rig)
                if found:
                    clash = layout.box().column(align=True)
                    clash.label(text=clash_text(*found[0]), icon="ERROR")
                    if len(found) > 1:
                        clash.label(text=f"and {len(found) - 1} more")
                    clash.operator("kinema.resolve_overlaps", icon="NEXT_KEYFRAME")

        # The job's buttons in the order they are pressed, in a box as the quick
        # bar's are: made, checked, optimized, then baked to keys.
        from ..ops.optimize import optimizing

        checks = rig.kinema_motion_check
        actions = layout.box().column(align=True)
        job = actions.column(align=True)
        job.enabled = len(rig.kinema_motions) > 0 or (
            rig.kinema_job_version < 1 and len(rig.kinema_waypoints) > 1
        )
        job.operator("kinema.generate_motion", text="Generate Motion", icon="TRACKING")
        job.operator(
            "kinema.check_motion",
            text="Check Again" if len(checks) else "Check Motion",
            icon="VIEWZOOM",
        )
        if optimizing(rig):
            job.label(text="Optimizing motion... Esc to cancel", icon="SORTTIME")
        else:
            job.operator("kinema.optimize_motion", text="Optimize Motion", icon="IPO_EASE_IN_OUT")
        from ..ops import before_optimize

        before_optimize.draw(job, rig)
        # What live IK plays, as keys: with the job it is made of.
        actions.operator("kinema.bake_ik", text="Bake to Keyframes", icon="RENDER_ANIMATION")
        layout.operator("kinema.graph_editor", text="Graph Editor", icon="GRAPH")
        from ..ops import strips

        if strips.tweaking(rig):
            # Opened by Graph Editor: Blender has no button for it outside the
            # NLA editor.
            layout.operator("kinema.done_editing_keys", text="Done Editing Keys", icon="CHECKMARK")
        layout.operator("kinema.trace_tool", text="Trace Tool", icon="CURVE_PATH")

        # The same test the operator makes, not a truthier one: a rig whose IK
        # bone was deleted keeps the property, and checking only that would
        # leave Generate Motion looking available until it was pressed.
        from ..ops.waypoints import ik_bone_name

        if wants_ik(rig) and ik_bone_name(rig) is None:
            layout.label(text="Linear moves need an IK target", icon="ERROR")

        if len(checks):
            _draw_motion_check(layout, context, rig)

        from ..ops.trace import draw_traces

        draw_traces(layout, context, rig)


def motions_note(rig) -> tuple[str, str]:
    """What the Motions panel says while there are no motions, and its icon.

    A job saved before motions that couldn't be converted says why, since
    Generate Motion, which would, is greyed out with no motions to generate.
    """
    if rig.kinema_unconverted:
        return f"Saved before motions, not converted: {rig.kinema_unconverted}", "ERROR"
    if rig.kinema_job_version < 1 and len(rig.kinema_waypoints) > 1:
        return "Saved before motions: Generate Motion converts it", "INFO"
    return "Record on a later frame, or Add", "INFO"


def wants_ik(rig) -> bool:
    """Whether the rig's job has a linear move: its motions', or, saved before motions
    and not yet converted, its waypoints'."""
    if any(motion.move == MOVE_LINEAR for motion in rig.kinema_motions):
        return True
    return rig.kinema_job_version < 1 and any(
        waypoint.move == MOVE_LINEAR for waypoint in rig.kinema_waypoints
    )


def check_outdated(rig, scene) -> str:
    """Why the stored Motion Check no longer describes the job, or "" while it does."""
    from ..ops import collision
    from ..ops.waypoints import job_signature, uneven_root

    # A handful of waypoints hashed per redraw, and the objects any are on: about
    # 6 ms for an object keyed on six channels over 1000 frames, little for a
    # few keys. It keeps findings about a job since edited from passing as current.
    if rig.kinema_motion_check_job != job_signature(rig):
        return "The waypoints or motions have changed since this check"
    # Refused by Check Again, so a check stored before still reads as current.
    uneven = uneven_root(rig, evaluate=False)
    if uneven:
        return uneven
    if not collision.check_measured_this(rig, scene):
        return "The obstacles or capsules have changed since this check"
    # Kept on each linear move's row, as checked: a joint move isn't held to it.
    limit = rig.kinema_tcp_speed_limit
    if any(
        check.move == MOVE_LINEAR and abs(check.tool_speed_limit - limit) > 1e-6
        for check in rig.kinema_motion_check
    ):
        return "The TCP speed limit has changed since this check"
    if collision.capsules_stale(rig):
        # Its clearances were measured with capsules that no longer fit the links.
        return "Meshes or capsule counts changed since the fit: Fit Again, then Check Again"
    return ""


def _draw_motion_check(layout, context, rig) -> None:
    """What the last motion check found, one move per row, in a section of its own.

    Read from the rig rather than measured here: measuring means playing the job
    through, which is an operator's work, never a redraw's.
    """
    from ..rig.motion_check import problems

    checks = rig.kinema_motion_check
    found = [problems(check) for check in checks]
    outdated = check_outdated(rig, context.scene)
    icon = "ERROR" if outdated or any(found) else "CHECKMARK"
    body = section(layout, context, "show_motion_check", "Motion Check", icon)
    if body is None:
        return
    if outdated:
        body.label(text=outdated, icon="ERROR")
    degrees = context.scene.unit_settings.system_rotation == "DEGREES"
    column = body.column(align=True)
    for check, its in zip(checks, found, strict=True):
        kind = "Linear" if check.move == MOVE_LINEAR else "Joint"
        heading = f"{check.name}: {kind}, {check.start_frame}–{check.end_frame}"
        column.label(
            text=heading if its else f"{heading}, ok",
            icon="ERROR" if its else "CHECKMARK",
        )
        for line in (*its, *blend_lines(check), *tool_lines(check, degrees=degrees)):
            row = column.row()
            row.separator(factor=2.0)
            row.label(text=line)


def blend_lines(check) -> list[str]:
    """Where ``check``'s move blends into the next, how close the tool came to the
    waypoint between them: a line, or none where it meets it, or where the
    tool was outside the blend on the waypoint's frame, which the check flags."""
    blend, passed = getattr(check, "blend", 0.0), getattr(check, "passed", -1.0)
    reached = getattr(check, "reached", -1.0)
    if blend <= 0.0 or passed < 0.0 or reached > blend + motion_check.LINE_TOLERANCE:
        return []
    return [
        f"Blended within {blend * 1000:.1f} mm: passed {passed * 1000:.1f} mm from its waypoint"
    ]


def tool_lines(check, *, degrees: bool) -> list[str]:
    """How fast the tool went on ``check``'s move and how hard it accelerated, moving
    and turning: two lines, or none for a check made before the tool was measured.

    Each gives the fastest speed, then the acceleration on the move's first frame
    and on its last, where it meets the moves either side; and the hardest, with
    its frame, where a frame inside the move was harder than both.
    """
    from ..rig.velocity import format_rate

    if check.tool_speed < 0.0:
        return []

    def rates(speed, start, end, most, frame, prismatic):
        def shown(value, order):
            return format_rate(value, prismatic=prismatic, degrees=degrees, order=order)

        # The unit once, after the second: "0.35 → 2.94 m/s²". Its whole number,
        # exponent and all: 5e-05 is not 5.
        first = re.match(r"[-+]?[\d.]+(?:e[-+]?\d+)?", shown(start, 2)).group()
        text = f"{shown(speed, 1)}, {first} → {shown(end, 2)}"
        if most > max(start, end) and check.start_frame < frame < check.end_frame:
            text += f", most {shown(most, 2)} at {frame}"
        return text

    return [
        "Tool " + rates(
            check.tool_speed, check.tool_accel_start, check.tool_accel_end,
            check.tool_accel, check.tool_accel_frame, True,
        ),
        "Turning " + rates(
            check.tool_turn_speed, check.tool_turn_accel_start, check.tool_turn_accel_end,
            check.tool_turn_accel, check.tool_turn_accel_frame, False,
        ),
    ]


def _draw_capsule_counts(layout, rig, capsules, meshes) -> None:
    """Each link with meshes to fit: how many capsules it's asked for, and has."""
    if not meshes:
        return
    fitted = {}
    for capsule in capsules:
        fitted[capsule.bone] = fitted.get(capsule.bone, 0) + 1
    column = layout.column(align=True)
    column.label(text="Capsules per link")
    for bone in sorted(meshes):
        pose_bone = rig.pose.bones.get(bone)
        if pose_bone is None:
            continue
        row = column.row(align=True)
        split = row.split(factor=0.45, align=True)
        split.label(text=bone)
        split.prop(pose_bone, "kinema_capsule_count", text="")
        split.label(text=f"{fitted[bone]} fitted" if bone in fitted else "none fitted")


class KINEMA_PT_collision(KinemaPanelBase, Panel):
    """The robot's capsules and the obstacles the Motion Check measures it against."""

    bl_idname = "KINEMA_PT_collision"
    bl_parent_id = "KINEMA_PT_main"
    bl_order = 5
    bl_label = "Collision"
    bl_options = {"DEFAULT_CLOSED"}

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        return active_rig(context) is not None

    def draw(self, context: bpy.types.Context) -> None:
        from ..ops import collision

        layout = self.layout
        rig = active_rig(context)
        capsules = rig.kinema_capsules

        layout.label(text="Robot")
        row = layout.row(align=True)
        row.operator(
            "kinema.fit_capsules",
            text="Fit Again" if len(capsules) else "Fit Capsules",
            icon="MESH_CAPSULE",
        )
        if not len(capsules):
            layout.label(text="Fit capsules round the links to check them", icon="INFO")
        else:
            row.operator("kinema.clear_capsules", text="", icon="X")
            links = len({capsule.bone for capsule in capsules})
            layout.label(text=f"{len(capsules)} capsules on {links} links")
            if collision.capsules_stale(rig):
                layout.label(text="Changed since the fit: Fit Again", icon="ERROR")
            elif collision.fitted_by_older(rig):
                layout.label(text="Fitted by an older version: Fit Again", icon="INFO")
        _draw_capsule_counts(layout, rig, capsules, collision.link_meshes(rig))

        layout.separator()
        layout.label(text="Obstacles")
        row = layout.row(align=True)
        row.operator("kinema.add_obstacles", icon="ADD")
        row.operator("kinema.remove_obstacles", icon="REMOVE")
        objects = collision.obstacle_objects(context.scene)
        if not objects:
            layout.label(text="Add the objects in the robot's way", icon="INFO")
        else:
            layout.label(text=f"{len(objects)} obstacle{'s' if len(objects) != 1 else ''}")
        nested = collision.nested_objects(context.scene)
        if nested:
            layout.label(
                text=f"{nested} in collections inside it aren't measured: add them",
                icon="ERROR",
            )
        active = context.active_object
        if active is not None and active in objects:
            layout.prop(active, "kinema_obstacle_shape", text=active.name)

        closest = collision.closest_approach(rig, context.scene)
        if len(rig.kinema_motion_check) and not collision.check_measured_this(rig, context.scene):
            layout.separator()
            layout.label(text="Changed since the last check: Check Again", icon="ERROR")
        elif closest is not None:
            layout.separator()
            layout.label(
                text=f"Closest: {closest.clearance * 1000:.0f} mm, {closest.clearance_bone} "
                f"to {closest.clearance_obstacle} {motion_check.clearance_when(closest)}",
                icon="ERROR" if closest.clearance < 0.0 else "CHECKMARK",
            )

        layout.separator()
        layout.label(text="Optimize Motion")
        column = layout.column()
        column.prop(rig, "kinema_optimize_traces")
        column.prop(rig, "kinema_avoid_obstacles")
        clear = column.row()
        clear.active = rig.kinema_avoid_obstacles
        clear.prop(rig, "kinema_keep_clear")
        layout.prop(context.scene.kinema, "show_collision")


class KINEMA_PT_external_axes(KinemaPanelBase, Panel):
    """Rails, turntables, positioners and spindles the description does not have."""

    bl_idname = "KINEMA_PT_external_axes"
    bl_parent_id = "KINEMA_PT_main"
    bl_order = 3
    bl_label = "External Axes"
    bl_options = {"DEFAULT_CLOSED"}

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        return active_rig(context) is not None

    def draw(self, context: bpy.types.Context) -> None:
        from ..ops.external_axes import MOUNT_ICONS, MOUNT_LABELS, axis_bones

        layout = self.layout
        rig = active_rig(context)
        axes = axis_bones(rig)
        if axes:
            column = layout.column(align=True)
            for pose_bone in axes:
                mount = pose_bone.bone.get(builder.PROP_EXTERNAL, "")
                row = column.row(align=True)
                row.label(text=pose_bone.name, icon=MOUNT_ICONS.get(mount, "BLANK1"))
                sub = row.row(align=True)
                sub.alignment = "RIGHT"
                sub.label(text=MOUNT_LABELS.get(mount, mount))
                row.operator(
                    "kinema.remove_external_axis", text="", icon="X", emboss=False
                ).bone = pose_bone.name
            # Their sliders and hold pins are with the other joints.
            layout.label(text="Move them in Joints (FK)", icon="INFO")
        else:
            layout.label(text="A track, turntable, positioner or spindle", icon="INFO")
        layout.operator("kinema.add_external_axis", text="Add External Axis…", icon="ADD")


class KINEMA_PT_tcp(KinemaPanelBase, Panel):
    bl_idname = "KINEMA_PT_tcp"
    bl_parent_id = "KINEMA_PT_main"
    bl_order = 2
    bl_label = "Tool Centre Point"

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        return active_rig(context) is not None

    def draw(self, context: bpy.types.Context) -> None:
        layout = self.layout
        rig = active_rig(context)
        tcp_name = rig.get(builder.PROP_TCP_BONE)

        exists = tcp_exists(rig)
        if exists:
            self._draw_readout(layout, rig, rig.pose.bones[tcp_name])
        else:
            layout.label(text="No tool bone on this rig", icon="INFO")

        self._draw_placement(layout, rig, exists=exists)

    @staticmethod
    def _draw_readout(layout, rig, tcp) -> None:
        """Where the tool is and which way it faces.

        Reported in the *tool* frame, not the bone's: a bone's own Y is always
        head-to-tail, so its raw matrix would describe the marker rather than
        the thing the marker stands for.
        """
        world = rig.matrix_world @ tcp.matrix @ builder.BONE_TO_TOOL
        location = world.translation
        roll, pitch, yaw = (math.degrees(a) for a in world.to_euler("XYZ"))

        box = layout.box()
        column = box.column(align=True)
        column.label(
            text=f"Link: {rig.get(builder.PROP_TCP_LINK, '—')}", icon="EMPTY_AXIS"
        )
        column.label(
            text=f"X {location.x:+.4f}   Y {location.y:+.4f}   Z {location.z:+.4f}"
        )
        column.label(text=f"R {roll:+7.2f}   P {pitch:+7.2f}   Y {yaw:+7.2f}")

    @staticmethod
    def _draw_placement(layout, rig, *, exists: bool) -> None:
        # The dialog is the easy way: offsets, the 3D cursor or an object's origin,
        # previewed before anything moves. The fields below stay for typing.
        row = layout.row()
        row.scale_y = 1.2
        row.operator(
            "kinema.edit_tcp", text="Edit Tool…" if exists else "Place Tool…",
            icon="EMPTY_ARROWS",
        )
        column = layout.column(align=True)
        column.use_property_split = True
        column.prop_search(
            rig, "kinema_tcp_parent", rig.pose, "bones", text="Parent Bone",
            icon="BONE_DATA",
        )

        header, body = layout.panel("kinema_tcp_offset", default_closed=True)
        header.label(text="Tool Offset")
        if body is not None:
            body.use_property_split = True
            body.label(text=_offset_zero(rig), icon="INFO")
            body.prop(rig, "kinema_tcp_offset", text="Location")
            body.prop(rig, "kinema_tcp_rpy", text="Rotation")
            body.operator("kinema.reset_tcp_offset", text="Reset", icon="LOOP_BACK")

        parent = rig.kinema_tcp_parent
        chosen = rig.pose.bones.get(parent) if parent else None
        # The search offers every bone, but only joint bones and the Flange have a
        # frame for the offset to be measured in -- so Root, the marker itself and
        # the IK control are all things the operator refuses. Checked here too, or
        # picking one leaves an enabled button that is guaranteed to cancel.
        usable = chosen is not None and builder.carries_tool(chosen.bone)

        row = layout.row(align=True)
        row.scale_y = 1.2
        # Disabled rather than hidden: the button is where the eye goes, and a
        # button that vanishes is harder to understand than one that explains
        # what it wants.
        row.enabled = usable
        label = "Update Tool" if exists else "Create Tool"
        row.operator(
            "kinema.set_tcp", text=label, icon="EMPTY_ARROWS"
        ).bone = parent

        if chosen is None:
            layout.label(text="Pick a parent bone first", icon="INFO")
        elif not usable:
            layout.label(text=f"'{parent}' is not a joint bone", icon="ERROR")
        layout.operator(
            "kinema.set_tcp", text="Move Tool to Active Bone", icon="BONE_DATA"
        ).bone = ""


class KINEMA_PT_ik(KinemaPanelBase, Panel):
    bl_idname = "KINEMA_PT_ik"
    bl_order = ORDER_IK
    bl_label = "Target (IK)"

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        return active_rig(context) is not None

    def draw(self, context: bpy.types.Context) -> None:
        layout = self.layout
        rig = active_rig(context)
        ik_bone = rig.get(builder.PROP_IK_BONE)

        if not ik_bone or ik_bone not in rig.pose.bones:
            layout.operator("kinema.add_ik", text="Add IK Target", icon="CON_KINEMATIC")
            layout.label(text="Adds a keyframable control at the tool.", icon="BLANK1")
            return

        def live_ik(row):
            row.prop(rig, "kinema_ik_enabled", text="Live IK", toggle=True,
                     icon="PLAY" if rig.kinema_ik_enabled else "PAUSE")

        body = section(layout, context, "show_ik_target", "Target", "CON_KINEMATIC", live_ik)
        if body is not None:
            self._draw_target(body, rig)
        self._draw_solutions(layout, context, rig)
        self._draw_swivel(layout, context, rig)
        body = section(layout, context, "show_ik_statistics", "IK Solver Statistics", "TIME")
        if body is not None:
            self._draw_readout(body, rig)

    @staticmethod
    def _draw_target(layout, rig) -> None:
        """Which bone the target is aimed with, and the target itself: Live IK is in
        the section's header."""

        # The friendly way to change the tip is the radio column in the Bones
        # list; this row shows where it landed and keys it.
        #
        # Deliberately no property decorator. The dot inserts a key with the
        # user's default interpolation, and an interpolated index ramps through
        # every value between two tips -- solving chains nobody asked for. The
        # button forces the channel to step instead, so the offered way to key
        # this is the one that behaves.
        from ..solver import manager

        # The field and its key across the section's width, and where it lands
        # on a line of its own.
        row = layout.row(align=True)
        row.prop(rig, "kinema_ik_tip", text="Target Bone")
        row.operator("kinema.key_ik_tip", text="", icon="DECORATE_KEYFRAME")
        layout.label(text=f"Solving to '{manager.tip_bone(rig)}'", icon="BONE_DATA")

        column = layout.column(align=True)
        column.operator("kinema.snap_ik", text="Snap to Tool", icon="SNAP_ON")
        column.operator("kinema.remove_ik", text="Delete Target", icon="X")

    @staticmethod
    def _draw_solutions(layout, context, rig) -> None:
        """Cycle among the configurations that reach this pose."""
        from ..ops import ik as ik_ops
        from . import quick_bar

        def auto_config(row):
            row.prop(rig, "kinema_auto_configuration", text="Auto Config", toggle=True,
                     icon="PLAY" if rig.kinema_auto_configuration else "PAUSE")

        body = section(
            layout, context, "show_ik_configuration", "Configuration", "ARMATURE_DATA",
            auto_config,
        )
        if body is None:
            return

        count = ik_ops.solution_count(rig)
        body.operator(
            "kinema.find_solutions", text="Find Solutions", icon="VIEWZOOM"
        )
        if count:
            stale = ik_ops.solutions_are_stale(rig)
            current = min(int(rig.kinema_active_solution) + 1, count)
            row = body.row(align=True)
            row.operator("kinema.apply_solution", text="", icon="TRIA_LEFT").step = -1
            middle = row.row()
            middle.alignment = "CENTER"
            middle.label(text=f"Solution {current}" if stale else f"Solution {current} of {count}")
            row.operator("kinema.apply_solution", text="", icon="TRIA_RIGHT").step = 1
        else:
            body.label(text="An arm reaches a pose several ways.", icon="BLANK1")
        # What the quick bar says, said here too.
        quick_bar.draw_status(body, context, rig)

    @staticmethod
    def _draw_swivel(layout, context, rig) -> None:
        """The elbow swivel: offered with a joint to spare, and kept once added."""
        state = _swivel_section(rig)
        if state is None:
            # Six unheld joints against a six-DoF pose leave nothing to swing.
            # Not an error, just absent -- and a held rail is why a seven-joint
            # rail robot does not offer one.
            return

        # Flagged in the header too, so a collapsed section still says so.
        body = section(
            layout, context, "show_ik_swivel", "Elbow Swivel",
            "ERROR" if state == "stalled" else "CON_ROTLIKE",
        )
        if body is None:
            return

        free = _free_joint_count(rig)
        if state == "offer":
            body.operator("kinema.add_swivel", text="Add Elbow Swivel", icon="CON_ROTLIKE")
            body.label(text=f"{free} joints: the elbow can swing.", icon="BLANK1")
            return

        handle = rig.pose.bones[rig.get(builder.PROP_SWIVEL_BONE)]
        # The one channel that matters, with its own keyframe dot: the elbow's
        # angle round the shoulder-to-wrist line. The ring in the viewport turns
        # the same channel.
        row = body.row()
        row.enabled = state == "active"
        row.prop(handle, "rotation_euler", index=1, text="Swivel")
        if state == "stalled":
            # Said, not just greyed: the ring is still in the viewport and still
            # turns, and nothing else would explain why it no longer does anything.
            body.label(text=f"Only {free} joints left to IK: nothing to swing", icon="ERROR")
            body.label(text="Release a held joint to use it again", icon="BLANK1")
        body.label(
            text=(
                f"{rig.get(builder.PROP_SWIVEL_SHOULDER, '?')} - "
                f"{rig.get(builder.PROP_ELBOW_JOINT, '?')} - "
                f"{rig.get(builder.PROP_SWIVEL_WRIST, '?')}"
            ),
            icon="BONE_DATA",
        )
        body.prop(rig, "kinema_elbow_strength")
        if getattr(rig, "kinema_solver_mode", "PYROKI") != "PYROKI":
            body.label(text="Only the PyRoki solver swings it", icon="ERROR")
        body.operator("kinema.remove_swivel", text="Remove", icon="X")

    @staticmethod
    def _draw_readout(layout, rig) -> None:
        from .. import handlers

        elapsed = handlers.last_solve_ms(rig)
        solver = manager_state(rig)
        info = layout.column(align=True)
        if elapsed is not None:
            budget = _solve_budget_ms()
            icon = "CHECKMARK" if elapsed <= budget else "ERROR"
            info.label(text=f"Last solve: {elapsed:.1f} ms", icon=icon)
            if elapsed > budget:
                info.label(text="Over budget; live updates paused", icon="BLANK1")
        if solver is not None and solver.last_result is not None:
            result = solver.last_result
            info.label(text=result.summary, icon="BLANK1")
        if solver is not None and solver.pyroki_error:
            info.label(text="PyRoki unavailable for this rig:", icon="INFO")
            info.label(text=solver.pyroki_error[:46], icon="BLANK1")
        from ..solver import manager

        if manager.deferred(rig.name):
            info.label(text="PyRoki waits until the edit is done", icon="SORTTIME")
            info.label(text="Solving on NumPy meanwhile", icon="BLANK1")


def _offset_zero(rig) -> str:
    """What the TCP offset is measured from, for the chosen parent bone: the Flange
    or a joint."""
    chosen = rig.pose.bones.get(rig.kinema_tcp_parent or "")
    mount = chosen.bone.get(builder.PROP_MOUNT_LINK) if chosen is not None else None
    if chosen is not None and builder.is_flange(chosen.bone):
        return f"From the Flange ({mount})" if mount else "From the Flange"
    if mount:
        return f"From the mounting flange ({mount})"
    return "From the joint's link frame"


def manager_state(rig):
    from ..solver import manager

    return manager._cache.get(rig.name)


def _chain_dof(rig) -> int:
    """How many joints the solver drives, without building one to find out.

    ``draw`` runs on every region redraw, and ``manager.get_solver`` builds and
    caches on a miss -- so calling it here put chain extraction on the UI thread
    on the first redraw after anything invalidated the cache, including simply
    reopening the file.

    The cached solver is exact when there is one. Otherwise the rig's own joint
    bones are the right answer for every rig whose IK aims at the tool, which is
    the default and the overwhelming case; a tip set part-way up the chain makes
    this an over-estimate, and the operator behind the button re-checks against
    the real chain and refuses with a reason.
    """
    solver = manager_state(rig)
    if solver is not None:
        return solver.chain.dof
    return len(builder.joint_bones(rig))


def _free_joint_count(rig) -> int:
    """Joints left to IK: the solver's chain, less the ones held by hand.

    Both halves have to describe the same joints. Taking the length from the
    solver's chain while counting holds across every joint bone miscounts a rig
    whose tip sits part-way up: a held joint past the tip is not in the chain,
    and subtracting it anyway can hide a swivel the chain has room for.

    No solver is built to find out, for the same reason as :func:`_chain_dof`.
    """
    solver = manager_state(rig)
    if solver is not None:
        names = list(solver.chain.bone_names)
    else:
        names = [pb.name for pb in builder.joint_bones(rig)]
    pose = rig.pose.bones
    return sum(
        1 for name in names if not getattr(pose.get(name), "kinema_ik_hold", False)
    )


def _swivel_section(rig) -> str | None:
    """What the Elbow Swivel section shows: offer, active, stalled -- or None.

    A swivel that exists always keeps its section, whatever the count. Holding a
    joint can take the chain down to six free joints, and the pin is keyframable,
    so hiding the section then took the Remove button with it and would make the
    whole thing blink in and out over a shot -- while the ring stayed in the
    viewport, turning and doing nothing. Only the offer to add one depends on
    there being a joint to spare.
    """
    name = rig.get(builder.PROP_SWIVEL_BONE)
    has_swivel = bool(name) and name in rig.pose.bones
    spare = _free_joint_count(rig) > 6
    if has_swivel:
        return "active" if spare else "stalled"
    return "offer" if spare else None


def _solve_budget_ms() -> float:
    from ..prefs import get_prefs

    prefs = get_prefs()
    return float(prefs.solve_timeout_ms) if prefs else 33.0


class KINEMA_PT_status(KinemaPanelBase, Panel):
    bl_idname = "KINEMA_PT_status"
    bl_parent_id = "KINEMA_PT_kinema"
    bl_order = 1
    bl_label = "Solver"
    bl_options = {"DEFAULT_CLOSED"}

    def draw(self, context: bpy.types.Context) -> None:
        layout = self.layout
        rig = active_rig(context)
        if rig is not None:
            # Which solver drives the robot shown: PyRoki, NumPy, or none.
            layout.prop(rig, "kinema_solver_mode", text="")
        column = layout.column(align=True)

        if runtime.solver_available():
            column.label(text="PyRoki ready", icon="CHECKMARK")
        elif runtime.solver_error():
            column.label(text="PyRoki unavailable", icon="ERROR")
            column.label(text=runtime.solver_error()[:48], icon="BLANK1")
            column.label(text="Using NumPy fallback", icon="BLANK1")
        else:
            column.label(text="Solver loading…", icon="SORTTIME")
            column.label(text="Using NumPy fallback", icon="BLANK1")

        layout.operator("kinema.check_dependencies", text="Re-check", icon="FILE_REFRESH")


classes = (
    KinemaSceneProps,
    KINEMA_UL_bones,
    KINEMA_UL_waypoints,
    KINEMA_UL_motions,
    KINEMA_PT_quick_bar,
    KINEMA_PT_joints,
    KINEMA_PT_ik,
    KINEMA_PT_waypoints,
    KINEMA_PT_motions,
    KINEMA_PT_main,
    KINEMA_PT_bones,
    KINEMA_PT_tcp,
    KINEMA_PT_external_axes,
    KINEMA_PT_motion_limits,
    KINEMA_PT_motion_speed,
    KINEMA_PT_motion_acceleration,
    KINEMA_PT_motion_unchecked,
    KINEMA_PT_collision,
    KINEMA_PT_kinema,
    KINEMA_PT_import,
    KINEMA_PT_status,
)


def _on_ik_tip_changed(rig, context) -> None:
    """Forget the cached goal so the next update re-solves the new chain."""
    from .. import handlers

    handlers.reset(rig.name)


def _on_elbow_strength_changed(rig, context) -> None:
    """Re-solve when the pull changes, not only when the bone moves.

    The strength scales a cost, so changing it changes the answer. A property
    registered without an update callback tags nothing for re-evaluation, so
    the live handler would never run and the slider would look inert in exactly
    the way dragging the elbow bone used to.
    """
    from .. import handlers

    handlers.reset(rig.name)
    rig.update_tag()


def _on_ik_hold_changed(pose_bone, context) -> None:
    """Re-solve when a joint is held or released: the problem changed shape."""
    from .. import handlers

    rig = pose_bone.id_data
    handlers.reset(rig.name)
    rig.update_tag()


#: Guards the revert below against the callback it would otherwise re-enter,
#: the same shape as attach._attaching and handlers._solving.
_reverting_file_origin = False


def _on_meshes_at_file_origin(rig, context) -> None:
    """Run the move through the operator, so ticking the box is undoable.

    A property callback pushes no undo step of its own, and this one moves
    every link mesh in the rig. The rig is named rather than left to the
    context: the box belongs to one armature, and a scene with two robots in
    it would otherwise move whichever happened to be active.

    Two things this has to be careful about, both of them consequences of the
    property living on ``bpy.types.Object``:

    *Every* object in the file carries it, robot or not. Setting it on a cube
    has nothing to move, and must not become an instruction to move something
    else.

    And the property changes before the callback runs, so a move that cannot
    happen leaves the box ticked over meshes that never went anywhere -- the
    panel then reports "Meshes are off the rig" about a rig whose meshes are
    exactly where they were. A rig imported before the bake was recorded is
    precisely that case, so the tick comes back off with the cancellation.
    """
    global _reverting_file_origin

    if _reverting_file_origin or not builder.is_kinema_rig(rig):
        return

    enabled = rig.kinema_meshes_at_file_origin
    if "CANCELLED" not in bpy.ops.kinema.meshes_to_file_origin(
        rig=rig.name, enabled=enabled
    ):
        return

    _reverting_file_origin = True
    try:
        rig.kinema_meshes_at_file_origin = not enabled
    finally:
        _reverting_file_origin = False


def register_props() -> None:
    bpy.types.Scene.kinema = PointerProperty(type=KinemaSceneProps)
    # Registered on Object rather than kept as raw custom properties so the
    # panel can draw a real checkbox and dropdown, and so the values round-trip
    # through a saved .blend.
    bpy.types.Object.kinema_ik_enabled = BoolProperty(
        name="Live IK",
        description="Solve continuously as the IK target moves",
        default=False,
    )
    bpy.types.Object.kinema_solver_mode = EnumProperty(
        name="Solver",
        description="Which IK backend drives this rig",
        items=[
            ("PYROKI", "PyRoki", "Limit- and singularity-aware nonlinear solver"),
            ("NUMPY", "NumPy", "Lightweight damped least squares"),
            ("OFF", "Off", "No IK; pose the joints directly"),
        ],
        default="PYROKI",
    )
    # An index into builder.joint_bones(), not a bone name, because this has to
    # be keyframable: Blender animates integers and does not animate strings.
    # -1 means "the TCP marker", which is where every rig starts and how it
    # behaved before the tip could be moved at all.
    bpy.types.Object.kinema_ik_tip = IntProperty(
        name="IK Target Bone",
        description=(
            "Which joint bone the solver aims at, by index. -1 aims at the "
            "tool centre point. Keyframable, so a shot can hand the goal from "
            "one bone to another"
        ),
        default=-1,
        min=-1,
        update=_on_ik_tip_changed,
    )
    # UI state, so it belongs to the rig rather than the scene: two rigs in one
    # file each remember their own highlighted row.
    bpy.types.Object.kinema_active_bone_index = IntProperty(
        name="Active Bone",
        description="Row highlighted in the Bones list",
        default=0,
        min=0,
    )
    # Saved with the .blend on purpose: a file closed in this state opens in it,
    # and a tick that silently lied about where the meshes are would be worse
    # than one that persists.
    bpy.types.Object.kinema_meshes_at_file_origin = BoolProperty(
        name="Meshes at File Origin",
        description=(
            "Move every link mesh to the coordinates its own file uses, so it "
            "can be edited and exported as a drop-in replacement. The rig's "
            "kinematics still work, but the meshes no longer follow the bones "
            "correctly -- turn this off before posing"
        ),
        default=False,
        update=_on_meshes_at_file_origin,
    )
    # Which of the found configurations is showing. An index rather than the
    # values themselves, so the arrows can cycle and the list can highlight.
    bpy.types.Object.kinema_auto_configuration = BoolProperty(
        name="Auto Configuration",
        description=(
            "While live IK tracks the target, find another configuration when the arm "
            "can't reach it in the one it is in -- the wrist would have to flip, a joint "
            "is at its limit -- and switch to the nearest. A target out of reach is "
            "left as it is"
        ),
        default=False,
    )
    bpy.types.Object.kinema_active_solution = IntProperty(
        name="Solution",
        description="Which of the configurations found is currently applied",
        default=0,
        min=0,
    )
    bpy.types.Object.kinema_elbow_strength = FloatProperty(
        name="Elbow Strength",
        description=(
            "How firmly the swivel holds the elbow at its angle, against the "
            "tool's own weight of 50. On an arm with a spherical shoulder and "
            "wrist the elbow's goal is exactly reachable, so this barely "
            "matters: the arm7 fixture keeps its tool within 0.0003 mm from 0.5 "
            "to 20. On an arm whose links are offset the goal is only close -- "
            "watch the solve readout for tool error if you raise it"
        ),
        default=2.0,
        min=0.0,
        soft_max=10.0,
        update=_on_elbow_strength_changed,
    )
    # On the pose bone rather than the rig, so it sits beside the joint's own
    # slider and keys per joint: a rail can be handed back to IK mid-shot.
    bpy.types.PoseBone.kinema_ik_hold = BoolProperty(
        name="Hold",
        description=(
            "Keep this joint where you put it while IK solves the rest -- a rail, "
            "gantry axis or turntable you position by hand. Drag the joint's own "
            "bone and the arm follows with the tool held"
        ),
        default=False,
        update=_on_ik_hold_changed,
    )
    bpy.types.Object.kinema_tcp_parent = StringProperty(
        name="Parent Bone",
        description="Bone the tool centre point rides: the Flange, or a joint bone",
        default="",
    )
    # Expressed from the mounting flange the description defines -- tool0, Z out
    # of the face -- so a TCP from a tool's CAD goes in unchanged, and the numbers
    # match a URDF <origin rpy="..."> for the same tool. On a joint with no flange,
    # or a rig built before it was recorded, from the joint's link frame instead:
    # see builder.tool_zero_frame.
    bpy.types.Object.kinema_tcp_offset = FloatVectorProperty(
        name="Tool Offset",
        description=(
            "Tool position from the mounting flange (tool0), or from the joint's "
            "link frame where it has none"
        ),
        size=3,
        default=(0.0, 0.0, 0.0),
        subtype="TRANSLATION",
        unit="LENGTH",
    )
    bpy.types.Object.kinema_tcp_rpy = FloatVectorProperty(
        name="Tool Rotation",
        description=(
            "Tool orientation from the same frame, as roll, pitch "
            "and yaw about fixed X, Y and Z -- the convention URDF uses"
        ),
        size=3,
        default=(0.0, 0.0, 0.0),
        subtype="EULER",
        unit="ROTATION",
    )


def unregister_props() -> None:
    del bpy.types.Scene.kinema
    del bpy.types.Object.kinema_ik_enabled
    del bpy.types.Object.kinema_solver_mode
    del bpy.types.Object.kinema_ik_tip
    del bpy.types.Object.kinema_active_bone_index
    del bpy.types.Object.kinema_meshes_at_file_origin
    del bpy.types.Object.kinema_active_solution
    del bpy.types.Object.kinema_auto_configuration
    del bpy.types.Object.kinema_elbow_strength
    del bpy.types.PoseBone.kinema_ik_hold
    del bpy.types.Object.kinema_tcp_parent
    del bpy.types.Object.kinema_tcp_offset
    del bpy.types.Object.kinema_tcp_rpy
