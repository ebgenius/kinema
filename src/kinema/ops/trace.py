"""Trace Tool: the tool's path as playback shows it, kept in an empty to compare (#87).

Comparing a job before and after Optimize Motion, or after a retime, means
seeing where the tool went, and how fast. **Trace Tool**, in Motions, plays the
scene's frames as playback does and keys an empty with the tool's pose on each:

* **The tool's own frame**, its Z out of the tool, not the bone's, and its
  rotation as quaternions, which turn smoothly where Euler angles can jump.
* **Its speed and acceleration**, linear and angular, as properties keyed on
  every frame (``rig/trace.py`` measures them), to compare in the Graph Editor
  in real units.
* **Every joint's value, speed and acceleration**, as properties named after
  the joint, keyed on every frame: as playback has the joint, so a linear move,
  which live IK drives and nothing keys, is recorded too. A mimic joint follows
  the joint it mimics, and isn't recorded. Their curves, and the tool's rates',
  take the trace's colour, so two traces' curves tell apart in the Graph
  Editor.
* **Its path in the viewport,** a Blender motion path in the trace's colour,
  with a dot on every frame, shown whether the trace is selected or not.

A trace is a snapshot. It is in world space and parented to nothing, so it keeps
its keys and its path when the rig, the job or the robot's placement changes.
Several sit side by side, each its own colour, listed under the button with the
rig they trace; removing one removes its empty and its keys.

**Optimize Motion traces the job too,** with Trace Before and After on: the job
as it played before, once Optimize's checks have passed, and as it plays after,
over the job's own frames. They are kept as *Before Optimize* and *After
Optimize* only once the keys are written, and the next Optimize replaces them in
place, each keeping its colour and its place in the list. Traces made with
Trace Tool are left alone.

Over the scene's frame range, or its preview range when that is on, as playback
plays them: a frame either side is played too, since a rate is measured from a
frame's neighbours.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import bpy
import numpy as np
from bpy.props import FloatVectorProperty, PointerProperty, StringProperty
from bpy.types import Operator
from mathutils import Matrix

from ..rig import builder
from ..rig import trace as rates_of
from ..ui.panel import active_rig
from .outcome import Outcome, reported
from .velocity import joint_value

#: The colours traces take in turn, so two side by side tell apart.
COLOURS = (
    (1.0, 0.55, 0.1),
    (0.15, 0.75, 1.0),
    (0.95, 0.3, 0.75),
    (0.55, 0.9, 0.2),
    (1.0, 0.9, 0.2),
    (0.6, 0.45, 1.0),
)
#: The trace's empty, as large as a waypoint's marker is for the same robot.
MARKER_SCALE = 0.08
#: Each trace's number among its rig's; marks the empty as a trace whether or not
#: its rig is still there.
PROP_INDEX = "kinema_trace_index"
#: Which of Optimize Motion's pair a trace is, :data:`BEFORE` or :data:`AFTER`;
#: a trace made with Trace Tool has none.
PROP_OPTIMIZE = "kinema_trace_optimize"
BEFORE, AFTER = "Before", "After"


def frames(scene) -> tuple[int, int]:
    """The frames playback plays: the preview range while it is on, else the scene's."""
    if scene.use_preview_range:
        return scene.frame_preview_start, scene.frame_preview_end
    return scene.frame_start, scene.frame_end


def tool_poses(context, rig, first: int, last: int, joints=None) -> list[np.ndarray]:
    """The tool's pose in world space on each frame from ``first`` to ``last``, as
    playback shows it: the frame set with the handlers live, so live IK solves it.

    With ``joints``, a list, each frame's values of the rig's joints are added to
    it too, a row a frame, in :func:`traced_joints`'s order."""
    scene = context.scene
    tool = builder.tool_bone_name(rig)
    bones = traced_joints(rig)
    poses = []
    # The subframe too: tracing leaves the scene at the time it found it.
    original, subframe = scene.frame_current, scene.frame_subframe
    window = context.window_manager
    window.progress_begin(first, last)
    try:
        for frame in range(first, last + 1):
            scene.frame_set(frame)
            context.view_layer.update()
            pose = rig.matrix_world @ rig.pose.bones[tool].matrix @ builder.BONE_TO_TOOL
            location, rotation, _ = pose.decompose()
            # Without the rig's scale: a frame, as the panel's tool is.
            poses.append(np.array(
                Matrix.Translation(location) @ rotation.to_matrix().to_4x4(), dtype=float
            ))
            if joints is not None:
                joints.append([joint_value(pose_bone) for pose_bone in bones])
            window.progress_update(frame)
    finally:
        window.progress_end()
        scene.frame_set(original, subframe=subframe)
    return poses


def traced_joints(rig) -> list:
    """The joints a trace records, in rig order: every one but the mimics, which
    follow another."""
    return builder.joint_bones(rig)


#: The most bytes a property's name may have: Blender refuses a longer one.
NAME_BYTES = 63


def _joint_properties(pose_bone, taken: set) -> list[tuple[str, str, str, float | None]]:
    """A traced joint's three properties, ``(name, description, subtype, minimum)``,
    for its value, speed and acceleration: in radians, or metres for a prismatic
    joint. Speed and acceleration are magnitudes, so their minimum is 0; the value
    has none.

    Each is named ``"<joint> <kind>"``, as :func:`_joint_label` makes it fit:
    ``taken`` holds the names already used, the tool's rates' among them, and gets
    these three. The description has the joint's whole name.
    """
    joint = pose_bone.bone.get(builder.PROP_JOINT_NAME, pose_bone.name)
    if pose_bone.bone.get(builder.PROP_JOINT_TYPE) == "prismatic":
        kinds = (("Position", "m", "DISTANCE"), ("Speed", "m/s", "VELOCITY"),
                 ("Acceleration", "m/s²", "ACCELERATION"))
    else:
        kinds = (("Angle", "rad", "ANGLE"), ("Speed", "rad/s", "NONE"),
                 ("Acceleration", "rad/s²", "NONE"))
    label = _joint_label(joint, [kind for kind, _, _ in kinds], taken)
    names = [f"{label} {kind}" for kind, _, _ in kinds]
    taken.update(names)
    return [
        (name, f"{joint}'s {kind.lower()} as traced, in {unit}", subtype, minimum)
        for name, (kind, unit, subtype), minimum in zip(
            names, kinds, (None, 0.0, 0.0), strict=True
        )
    ]


def _joint_label(joint: str, kinds, taken: set) -> str:
    """What a joint's property names start with: its name, unless that makes one
    too long for Blender, or the same as a name in ``taken``.

    Too long, it is cut to fit, at a whole character. Taken, as a joint named
    *Angular* would take the tool's *Angular Speed*, it gets `` 2``, `` 3`` and so on.
    The same joints in the same rig get the same names every time.
    """
    room = NAME_BYTES - max(len(f" {kind}".encode()) for kind in kinds)
    number = 1
    while True:
        suffix = "" if number == 1 else f" {number}"
        cut = joint.encode()[: room - len(suffix.encode())].decode("utf-8", errors="ignore")
        label = cut + suffix
        if not {f"{label} {kind}" for kind in kinds} & taken:
            return label
        number += 1


def traces_of(scene, rig) -> list:
    """The traces of ``rig`` in ``scene``, oldest first."""
    found = [obj for obj in scene.objects if obj.kinema_trace_of == rig]
    return sorted(found, key=lambda obj: obj.get(PROP_INDEX, 0))


@dataclass
class Traced:
    """What a trace keys, measured and not yet kept: see :func:`measure`."""

    first: int
    last: int
    #: The tool's pose on each frame from ``first - 1`` to ``last + 1``.
    poses: list
    #: The tool's rates, by property name, on each frame from ``first`` to ``last``.
    rates: dict
    #: The joints' properties, as :func:`_joints_measured` gives them.
    joints: list
    #: How long playing the frames took.
    seconds: float


def measure(context, rig, first: int, last: int) -> Traced:
    """Play ``rig`` from ``first`` to ``last``, and a frame either side, and
    measure what a trace keys. Changes nothing: the scene is left at its frame."""
    scene = context.scene
    started = time.perf_counter()
    values = []
    poses = tool_poses(context, rig, first - 1, last + 1, joints=values)
    fps = scene.render.fps / scene.render.fps_base
    return Traced(
        first, last, poses, rates_of.rates(poses, fps), _joints_measured(rig, values, fps),
        time.perf_counter() - started,
    )


def trace_tool(context, rig) -> Outcome:
    """Trace ``rig``'s tool over the frames playback plays: what Trace Tool does."""
    scene = context.scene
    if builder.tool_bone_name(rig) not in rig.pose.bones:
        return Outcome(False, "ERROR", "This rig has no tool bone to trace")
    first, last = frames(scene)
    if last <= first:
        return Outcome(False, "ERROR", "A trace needs at least two frames to measure")
    empty = keep(context, rig, measure(context, rig, first, last))
    return Outcome(
        True, "INFO", f"Traced '{rig.name}' over frames {first}-{last} as '{empty.name}'"
    )


def keep(context, rig, traced: Traced, side: str | None = None, index=None, colour=None):
    """``traced`` kept as a trace of ``rig``: its empty, keyed and with its path.

    A trace made with Trace Tool is numbered after the rig's others, and takes
    the colour its number comes to. One of Optimize Motion's pair is named for
    ``side``, and takes ``index`` and ``colour``, where the one it replaces had
    them.
    """
    if index is None:
        index = next_index(context.scene, rig)
    if colour is None:
        colour = COLOURS[(index - 1) % len(COLOURS)]
    name = f"{rig.name}.{side} Optimize" if side else f"{rig.name}.Trace {index}"
    empty = bpy.data.objects.new(name, None)
    empty.empty_display_type = "ARROWS"
    extent = max(rig.dimensions) if any(rig.dimensions) else 1.0
    empty.empty_display_size = max(extent * MARKER_SCALE, 0.01)
    empty.rotation_mode = "QUATERNION"
    empty.kinema_trace_of = rig
    empty[PROP_INDEX] = index
    if side:
        empty[PROP_OPTIMIZE] = side
    _collection(context.view_layer, rig).objects.link(empty)

    _key(empty, traced.first, traced.poses[1:-1], traced.rates, traced.joints)
    _path(context, empty, traced.first, traced.last)
    # Its update colours the empty and both sides of its path.
    empty.kinema_trace_colour = colour
    return empty


def next_index(scene, rig) -> int:
    return 1 + max((obj.get(PROP_INDEX, 0) for obj in traces_of(scene, rig)), default=0)


def keep_optimized(context, rig, before: Traced, after: Traced) -> list:
    """Optimize Motion's pair of traces of ``rig``, in place of the last pair.

    Each replaces the one on its side, taking its number and its colour, so the
    pair stays where it was in the list, in the colours it had. Traces made with
    Trace Tool are left alone. Returns the two empties.
    """
    found = traces_of(context.scene, rig)
    # All of each side's: a copy of one, made with Duplicate, is marked as it is.
    # Sorted out first, since a removed empty can't be asked its side.
    sides = {side: [obj for obj in found if obj.get(PROP_OPTIMIZE) == side]
             for side in (BEFORE, AFTER)}
    kept = []
    for side, traced in ((BEFORE, before), (AFTER, after)):
        old = sides[side]
        index = colour = None
        if old:
            index, colour = old[0][PROP_INDEX], tuple(old[0].kinema_trace_colour)
        for obj in old:
            remove_trace(obj)
        kept.append(keep(context, rig, traced, side, index, colour))
    return kept


def _joints_measured(rig, values, fps: float) -> list:
    """Each traced joint's properties, ``(name, description, subtype, minimum, keys)``, for
    its value, speed and acceleration on the frames between the first and last
    row of ``values``."""
    bones = traced_joints(rig)
    if not bones:
        return []
    values = np.asarray(values, dtype=float)
    speeds, accelerations = rates_of.joint_rates(values, fps)
    measured = []
    taken = set(rates_of.UNITS)
    for column, pose_bone in enumerate(bones):
        series = (values[1:-1, column], speeds[:, column], accelerations[:, column])
        for properties, keys in zip(_joint_properties(pose_bone, taken), series, strict=True):
            measured.append((*properties, keys))
    return measured


def _key(empty, first: int, poses, measured, joints=()) -> None:
    """Key ``empty`` with ``poses``, the tool's rates and the joints', one key a
    frame from ``first``."""
    for name, unit in rates_of.UNITS.items():
        empty[name] = 0.0
        ui = empty.id_properties_ui(name)
        ui.update(description=f"The traced tool's {name.lower()}, in {unit}", min=0.0)
        if unit in ("m/s", "m/s²"):
            ui.update(subtype="VELOCITY" if unit == "m/s" else "ACCELERATION")
    for name, description, subtype, minimum, _ in joints:
        empty[name] = 0.0
        ui = empty.id_properties_ui(name)
        ui.update(description=description)
        if minimum is not None:
            ui.update(min=minimum)
        if subtype != "NONE":
            ui.update(subtype=subtype)
    action = bpy.data.actions.new(empty.name)
    empty.animation_data_create()
    empty.animation_data.action = action

    locations, rotations = [], []
    previous = None
    for pose in poses:
        location, rotation, _ = Matrix(pose.tolist()).decompose()
        if previous is not None:
            # A matrix's quaternion has either sign: keep each to the last one's,
            # so the curves turn the short way between frames.
            rotation.make_compatible(previous)
        previous = rotation
        locations.append(location)
        rotations.append(rotation)
    channels = [("location", i, [v[i] for v in locations]) for i in range(3)]
    channels += [("rotation_quaternion", i, [q[i] for q in rotations]) for i in range(4)]
    channels += [(f'["{name}"]', 0, measured[name]) for name in rates_of.UNITS]
    # Escaped: a quote or backslash in a joint's name would end the path early.
    channels += [
        (f'["{bpy.utils.escape_identifier(name)}"]', 0, keyed) for name, *_, keyed in joints
    ]
    for path, index, values in channels:
        curve = action.fcurve_ensure_for_datablock(empty, path, index=index)
        curve.keyframe_points.add(len(values))
        co = np.empty(2 * len(values))
        co[0::2] = np.arange(first, first + len(values))
        co[1::2] = values
        curve.keyframe_points.foreach_set("co", co.tolist())
        # A key a frame: straight between them, with nothing made up in between.
        curve.keyframe_points.foreach_set("interpolation", [_LINEAR] * len(values))
        curve.update()


#: LINEAR's value in a keyframe's interpolation enum, as foreach_set takes it.
_LINEAR = bpy.types.Keyframe.bl_rna.properties["interpolation"].enum_items["LINEAR"].value


def _collection(view_layer, rig):
    """Where a trace of ``rig`` goes: a collection of the rig's that ``view_layer``
    shows, else its scene's own. A rig's first collection can be another scene's, or
    excluded or hidden here while the rig shows through another, and a trace there
    would be missing from this scene, or out of view."""
    included = []
    pending = [view_layer.layer_collection]
    while pending:
        layer = pending.pop()
        # Excluded, hidden in the view layer or off in viewports: the trace would
        # be out of view there, and so would all of it below.
        if layer.exclude or layer.hide_viewport or layer.collection.hide_viewport:
            continue
        included.append(layer.collection)
        pending.extend(layer.children)
    for collection in rig.users_collection:
        if collection in included:
            return collection
    return view_layer.layer_collection.collection


def _path(context, empty, first: int, last: int) -> None:
    """``empty``'s motion path over its frames. Worked out once: its keys never change."""
    settings = empty.animation_visualization.motion_path
    settings.type = "RANGE"
    settings.frame_start, settings.frame_end = first, last
    # Every frame is a key, so Blender's highlighted and numbered keys would bury
    # the path: a plain dot a frame shows the speed by how far apart they are.
    settings.show_frame_numbers = False
    settings.show_keyframe_highlight = False
    settings.show_keyframe_numbers = False
    with context.temp_override(
        active_object=empty, object=empty,
        selected_objects=[empty], selected_editable_objects=[empty],
    ):
        bpy.ops.object.paths_calculate(display_type="RANGE", range="MANUAL")


def _recoloured(empty, _context) -> None:
    """A trace's colour, on its empty and its path either side of the current frame,
    so it reads as one trace however its colour was changed."""
    colour = tuple(empty.kinema_trace_colour)
    empty.color = (*colour, 1.0)
    for curve in _property_curves(empty):
        curve.color_mode = "CUSTOM"
        curve.color = colour
    path = empty.motion_path
    if path is not None:
        path.use_custom_color = True
        path.color = path.color_post = colour


def _property_curves(empty) -> list:
    """The curves of the trace's properties -- the tool's rates and the joints' --
    not its location's or rotation's, which keep Blender's colour an axis."""
    anim = empty.animation_data
    if anim is None or anim.action is None or not anim.action.layers:
        return []
    bag = anim.action.layers[0].strips[0].channelbag(anim.action_slot)
    if bag is None:
        return []
    return [curve for curve in bag.fcurves if curve.data_path.startswith('["')]


def remove_trace(obj) -> None:
    """Delete a trace's empty, and its keys where nothing else uses them."""
    action = obj.animation_data.action if obj.animation_data else None
    bpy.data.objects.remove(obj)
    if action is not None and not action.users:
        bpy.data.actions.remove(action)


class KINEMA_OT_trace_tool(Operator):
    bl_idname = "kinema.trace_tool"
    bl_label = "Trace Tool"
    bl_description = (
        "Play the frames as playback does and keep the tool's path in an empty: its "
        "pose, speed and acceleration on every frame, to compare with another trace"
    )
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        return active_rig(context) is not None

    def execute(self, context: bpy.types.Context) -> set[str]:
        return reported(self, trace_tool(context, active_rig(context)))


class KINEMA_OT_remove_trace(Operator):
    bl_idname = "kinema.remove_trace"
    bl_label = "Remove Trace"
    bl_description = "Delete this trace's empty and its keys"
    bl_options = {"REGISTER", "UNDO", "INTERNAL"}

    name: StringProperty(name="Trace", description="The trace's empty")

    def execute(self, context: bpy.types.Context) -> set[str]:
        obj = bpy.data.objects.get(self.name)
        # A trace outlives its rig, as the snapshot it is, and is still removable.
        if obj is None or PROP_INDEX not in obj:
            self.report({"ERROR"}, f"No trace called '{self.name}'")
            return {"CANCELLED"}
        remove_trace(obj)
        return {"FINISHED"}


def draw_traces(layout, context, rig) -> None:
    """The rig's traces, one row each: its name, its path's colour, and remove."""
    from ..ui.panel import section

    found = traces_of(context.scene, rig)
    if not found:
        return
    body = section(layout, context, "show_traces", "Traces", "CURVE_PATH")
    if body is None:
        return
    column = body.column(align=True)
    for obj in found:
        row = column.row(align=True)
        if obj.motion_path is not None:
            colour = row.row(align=True)
            colour.ui_units_x = 1.5
            colour.prop(obj, "kinema_trace_colour", text="")
        row.prop(obj, "name", text="")
        row.operator("kinema.remove_trace", text="", icon="X").name = obj.name


def register_props() -> None:
    bpy.types.Object.kinema_trace_of = PointerProperty(
        type=bpy.types.Object,
        name="Trace Of",
        description="The rig whose tool this empty traces",
    )
    bpy.types.Object.kinema_trace_colour = FloatVectorProperty(
        name="Colour",
        description="The trace's colour: its path's, either side of the current frame, "
        "and its empty's",
        subtype="COLOR",
        size=3,
        min=0.0,
        max=1.0,
        default=COLOURS[0],
        update=_recoloured,
    )


def unregister_props() -> None:
    del bpy.types.Object.kinema_trace_colour
    del bpy.types.Object.kinema_trace_of


classes = (KINEMA_OT_trace_tool, KINEMA_OT_remove_trace)
