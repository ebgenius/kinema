"""Teach the current pose or capture authored FK keys without scrubbing the scene."""

from __future__ import annotations

import math
from dataclasses import dataclass

import bpy
from bpy.props import BoolProperty, StringProperty

from ..rig import builder
from ..ui.panel import active_rig
from . import ik, pose, references, strips
from . import waypoints as wp

CONFIRM_ABOVE = 20


def _joints(rig):
    if not rig.is_editable:
        raise ValueError("Make the robot local to teach waypoints")
    bones = builder.joint_bones(rig)
    if not 0 < len(bones) <= wp.MAX_STORED_DOF:
        raise ValueError(f"Teaching needs 1 to {wp.MAX_STORED_DOF} joints")
    if wp._tool_matrix(rig) is None:
        raise ValueError("Create a tool bone first")
    return bones


def _conflict(motions, first, last, start_uid=None):
    if first >= last:
        return "Choose a frame after the last recording to connect"
    for m in motions:
        if m.frame_end == first and m.end == start_uid:
            continue
        if m.frame_start <= last and m.frame_end >= first:
            return f"Would overlap '{m.name}' ({m.frame_start}–{m.frame_end})"
    return ""


def _endpoint(rig, motions, frame):
    uids = {m.start for m in motions if m.frame_start == frame}
    uids.update(m.end for m in motions if m.frame_end == frame)
    if len(uids) == 1:
        return wp.waypoint_by_uid(rig, uids.pop())
    return None


@dataclass(frozen=True)
class Capture:
    frame: int
    values: tuple
    name: str
    renamed: bool
    duplicate: str


def _captures(rig, samples, requested=""):
    """Reserve names in preview order. Keep repeated poses at their own times."""
    taken = {p.name for p in rig.kinema_waypoints} | {m.name for m in rig.kinema_motions}
    seen = {tuple(p.q[:p.dof]): p.name for p in rig.kinema_waypoints}
    for i, (frame, values) in enumerate(samples, len(rig.kinema_waypoints) + 1):
        if not all(map(math.isfinite, values)):
            raise ValueError(f"Invalid joint value at frame {frame}")
        base = requested.strip() or f"point{i}"
        name, suffix = base, 1
        while name in taken:
            name = f"{base}.{suffix:03d}"
            suffix += 1
        taken.add(name)
        yield Capture(frame, values, name, name != base, seen.get(values, ""))
        seen.setdefault(values, name)


def _current(context, requested):
    rig = active_rig(context)
    _joints(rig)
    if context.scene.frame_subframe:
        raise ValueError("Choose a whole frame to teach and key the current pose")
    frame = context.scene.frame_current
    point = next(_captures(rig, [(frame, tuple(pose.joint_values(rig)))], requested))
    motions, _ = wp._as_played(rig)
    previous = wp.waypoint_by_uid(rig, rig.kinema_last_recorded)
    conflict = ""
    if previous:
        conflict = _conflict(motions, rig.kinema_last_recorded_frame, frame, previous.uid)
    return point, _endpoint(rig, motions, frame), previous, conflict


class KINEMA_OT_teach_waypoint(wp.KinemaWaypointOperator):
    bl_options = {"UNDO"}
    bl_idname = "kinema.teach_waypoint"
    bl_label = "Teach Waypoint"
    bl_description = "Record the current pose, optionally keying it or updating a waypoint here"

    name: StringProperty(name="Name", options={"SKIP_SAVE"})
    key: BoolProperty(name="Also Key All Joints", options={"SKIP_SAVE"})
    connect: BoolProperty(name="Add Joint Motion", options={"SKIP_SAVE"})
    update: BoolProperty(name="Update Existing Waypoint", options={"SKIP_SAVE"})

    def invoke(self, context, event):
        return context.window_manager.invoke_props_dialog(self, width=420, confirm_text="Teach")

    def check(self, context):
        return True

    def draw(self, context):
        layout = self.layout
        rig = active_rig(context)
        try:
            point, endpoint, previous, conflict = _current(context, self.name)
        except ValueError as exc:
            layout.label(text=str(exc), icon="ERROR")
            return
        layout.label(text=f"Current robot pose at frame {point.frame}")
        if endpoint:
            layout.prop(self, "update", text=f"Update '{endpoint.name}' wherever it is used")
        if not self.update:
            layout.prop(self, "name", placeholder=point.name)
            if point.renamed:
                layout.label(text=f"Name taken. Will use '{point.name}'", icon="INFO")
            if point.duplicate:
                layout.label(text=f"Same joints as '{point.duplicate}'", icon="INFO")
            if previous:
                layout.prop(self, "connect", text=(
                    f"Joint motion from '{previous.name}' at {rig.kinema_last_recorded_frame}"
                ))
                if conflict:
                    layout.label(text=conflict, icon="INFO")
        layout.prop(self, "key")
        if self.key and pose.live_ik_warning(rig):
            layout.label(text="Live IK can override these keys", icon="INFO")

    def execute(self, context):
        rig = active_rig(context)
        try:
            point, endpoint, previous, conflict = _current(context, self.name)
        except ValueError as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        if self.update:
            if not endpoint:
                self.report({"ERROR"}, "Choose a frame with one unambiguous waypoint")
                return {"CANCELLED"}
            index = rig.kinema_waypoints.find(endpoint.name)
            result = bpy.ops.kinema.update_waypoint("EXEC_DEFAULT", False, index=index)
        else:
            if self.connect and conflict:
                self.report({"ERROR"}, f"{conflict}. Turn off Add Joint Motion")
                return {"CANCELLED"}
            result = bpy.ops.kinema.add_waypoint(
                "EXEC_DEFAULT", False, name=point.name, motion=self.connect and previous is not None
            )
        if "FINISHED" in result and self.key:
            bpy.ops.kinema.key_joints("EXEC_DEFAULT", False)
        return result


def _selected_times(rig, anim, curves):
    times = sorted({
        k.co.x for fc in curves if fc is not None
        for k in fc.keyframe_points if k.select_control_point
    })
    if not times:
        raise ValueError("Select joint keys in this robot's Action first")
    strip = None
    if anim.use_tweak_mode:
        strip = strips.tweaked_strip(rig)
        if (
            strip is None or strip.type != "CLIP" or strip.action != anim.action
            or strip.action_slot != anim.action_slot or strip.repeat != 1
            or strip.use_animated_time or strip.use_reverse
        ):
            raise ValueError("Isolate one forward NLA clip without repeats or animated time")
        if times[0] < strip.action_frame_start or times[-1] > strip.action_frame_end:
            raise ValueError("Select only keys within the tweaked strip")
    last = None
    for t in times:
        scene_time = anim.nla_tweak_strip_time_to_scene(t) if strip else t
        frame = round(scene_time)
        if abs(frame - scene_time) > 0.0001:
            raise ValueError(f"Use whole motion frames. Move the key at subframe {scene_time:g}")
        if last is not None and frame <= last:
            raise ValueError("Separate the selected keys onto distinct scene frames")
        yield frame, t
        last = frame


@dataclass(frozen=True)
class Selection:
    action: str
    unkeyed: int
    points: tuple[Capture, ...]
    conflict: str


def _selection(rig):
    bones = _joints(rig)
    anim = rig.animation_data
    if not anim or not anim.action:
        raise ValueError("Choose an active Action or enter NLA Tweak Mode")
    channels = dict.fromkeys(ik.joint_channel(bone) for bone in bones)
    for bag in ik._active_containers(anim, anim.action):
        for fc in bag:
            key = fc.data_path, fc.array_index
            if key in channels and references._drives(fc):
                if channels[key] is not None:
                    raise ValueError("Multiple curves drive a joint. Isolate one Action layer")
                channels[key] = fc
    curves = list(channels.values())
    current = pose.joint_values(rig)
    # Evaluate in Action time. Only the motion intervals are in scene time.
    samples = (
        (frame, tuple(
            fc.evaluate(t) if fc is not None else value
            for fc, value in zip(curves, current, strict=True)
        ))
        for frame, t in _selected_times(rig, anim, curves)
    )
    points = tuple(_captures(rig, samples))
    conflict = ""
    if len(points) > 1:
        conflict = _conflict(wp._as_played(rig)[0], points[0].frame, points[-1].frame)
    return Selection(anim.action.name, curves.count(None), points, conflict)


class KINEMA_OT_waypoints_from_selected_keys(wp.KinemaWaypointOperator):
    bl_options = {"UNDO"}
    bl_idname = "kinema.waypoints_from_selected_keys"
    bl_label = "Waypoints from Selected Keys…"
    bl_description = (
        "Preview selected joint keyframes and sample all FK curves in this Action slot. "
        "Leave keys, handles and playback untouched"
    )

    connect: BoolProperty(name="Connect with Joint Motions", options={"SKIP_SAVE"})
    confirm_many: BoolProperty(name="Confirm Large Selection", options={"SKIP_SAVE"})

    def invoke(self, context, event):
        try:
            self._preview = _selection(active_rig(context))
        except ValueError as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        return context.window_manager.invoke_props_dialog(self, width=460, confirm_text="Create")

    def draw(self, context):
        layout = self.layout
        preview = self._preview
        points = preview.points
        layout.label(text=f"Authored FK in '{preview.action}' • {len(points)} poses")
        layout.label(text="Ignores Live IK and NLA mixing. Uses the current base and tool.")
        if preview.unkeyed:
            layout.label(text=f"{preview.unkeyed} joints without curves keep their current values")
        box = layout.box()
        frames = ", ".join(str(p.frame) for p in points[:6])
        if len(points) > 6:
            frames += f", …, {points[-1].frame}"
        box.label(text=f"Scene frames  {frames}")
        names = points[0].name + (f" to {points[-1].name}" if len(points) > 1 else "")
        box.label(text=f"New waypoints  {names}")
        renamed = [p.name for p in points if p.renamed]
        if renamed:
            text = f"Renamed {len(renamed)} to avoid conflicts. First is {renamed[0]}"
            box.label(text=text, icon="INFO")
        duplicates = [p for p in points if p.duplicate]
        if duplicates:
            first = duplicates[0].frame
            box.label(text=f"Keeping {len(duplicates)} repeated poses, first at frame {first}")
        if len(points) > 1:
            layout.prop(self, "connect", text="Connect with Joint motions at these frames")
            if preview.conflict:
                layout.label(text=preview.conflict + ". Leave motions off", icon="ERROR")
            else:
                layout.label(text="Adding motions lets Check Motion test the original playback.")
        layout.label(text="Handles and the path between poses stay in the source Action.")
        if len(points) > CONFIRM_ABOVE:
            layout.prop(self, "confirm_many", text=f"Create all {len(points)} waypoints")

    def execute(self, context):
        rig = active_rig(context)
        try:
            selection = _selection(rig)
            if selection != getattr(self, "_preview", selection):
                raise ValueError("The selection changed. Preview the poses again")
            if len(selection.points) > CONFIRM_ABOVE and not self.confirm_many:
                raise ValueError("Confirm the large selection or select fewer joint keys")
            if self.connect and selection.conflict:
                raise ValueError(f"{selection.conflict}. Turn off Joint motions")
        except ValueError as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}

        wp.convert_saved_before_motions(rig)
        first = len(rig.kinema_waypoints)
        active = rig.kinema_active_waypoint
        for point in selection.points:
            _, error = wp.new_waypoint(rig, point.name, values=point.values)
            if error:
                while len(rig.kinema_waypoints) > first:
                    wp.delete_waypoint(rig, len(rig.kinema_waypoints) - 1)
                rig.kinema_active_waypoint = active
                self.report({"ERROR"}, error)
                return {"CANCELLED"}
        if self.connect:
            points = rig.kinema_waypoints
            pairs = zip(selection.points, selection.points[1:], strict=False)
            for i, (a, b) in enumerate(pairs, first):
                wp.new_motion(rig, points[i], points[i + 1], a.frame, b.frame, blend=0)
        count = len(selection.points)
        self.report({"INFO"}, f"Created {count} waypoints from '{selection.action}'")
        return {"FINISHED"}


classes = (KINEMA_OT_teach_waypoint, KINEMA_OT_waypoints_from_selected_keys)
