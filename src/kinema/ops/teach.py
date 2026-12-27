"""Teach the current pose or capture authored FK keys without scrubbing the scene."""

from __future__ import annotations

import math
from contextlib import contextmanager
from dataclasses import dataclass

import bpy
from bpy.props import BoolProperty, StringProperty

from ..rig import builder
from ..solver.chain import clamp_angle, held_turn_expression, mimic_expression, mimic_rules
from ..ui.panel import active_rig
from . import ik, pose, references, strips
from . import waypoints as wp

CONFIRM_ABOVE = 20


def _joints(rig):
    if rig.library is not None or not rig.is_editable:
        raise ValueError("Make the robot local to teach waypoints")
    bones = builder.joint_bones(rig)
    if not 0 < len(bones) <= wp.MAX_STORED_DOF:
        raise ValueError(f"Teaching needs 1 to {wp.MAX_STORED_DOF} joints")
    if wp._tool_matrix(rig) is None:
        raise ValueError("Create a tool bone first")
    return bones


@dataclass(frozen=True)
class _Move:
    name: str
    frame_start: int
    frame_end: int
    start: wp.KinemaWaypoint | None
    end: wp.KinemaWaypoint | None


def _timeline(rig):
    """Preview conversion without assigning IDs or writing old files on Cancel."""
    if rig.kinema_job_version < wp.JOB_VERSION and not rig.kinema_motions:
        # Legacy waypoints have no UIDs yet. Keep the actual endpoints.
        motions = [
            _Move(s.end.name, s.start_frame, s.end_frame, s.start, s.end)
            for s in wp._preview_spans(rig)
        ]
        previous = max(rig.kinema_waypoints, key=lambda p: p.frame, default=None)
        return motions, previous, previous.frame if previous else 0
    by_uid = {p.uid: p for p in rig.kinema_waypoints if p.uid}
    played, retimes = wp._as_played(rig)
    motions = [
        _Move(m.name, m.frame_start, m.frame_end, by_uid.get(m.start), by_uid.get(m.end))
        for m in played
    ]
    return motions, by_uid.get(rig.kinema_last_recorded), strips.recorded_frame(rig, retimes)


def _conflict(motions, first, last, previous=None):
    if first >= last:
        return "Choose a frame after the last recording to connect"
    for m in motions:
        if previous is not None and m.frame_start < m.frame_end == first and m.end == previous:
            continue
        low, high = sorted((m.frame_start, m.frame_end))
        if low <= last and high >= first:
            return f"Would overlap '{m.name}' ({m.frame_start}–{m.frame_end})"
    return ""


def _endpoint(motions, frame):
    points = {m.start for m in motions if m.frame_start == frame}
    points.update(m.end for m in motions if m.frame_end == frame)
    if len(points) == 1:
        return points.pop()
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
    motions, previous, first = _timeline(rig)
    conflict = _conflict(motions, first, frame, previous) if previous else ""
    return point, _endpoint(motions, frame), previous, first, conflict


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
            point, endpoint, previous, first, conflict = _current(context, self.name)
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
                    f"Joint motion from '{previous.name}' at {first}"
                ))
                if conflict:
                    layout.label(text=conflict, icon="INFO")
        layout.prop(self, "key")
        if self.key and pose.live_ik_warning(rig):
            layout.label(text="Live IK can override these keys", icon="INFO")

    def execute(self, context):
        rig = active_rig(context)
        if self.key:
            from . import takes

            reason = takes.key_refusal(rig, context.scene.frame_current)
            if reason:
                self.report({"WARNING"}, reason)
                return {"CANCELLED"}
        try:
            point, endpoint, previous, _, conflict = _current(context, self.name)
        except ValueError as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        if self.update:
            if not endpoint:
                self.report({"ERROR"}, "Choose a frame with one unambiguous waypoint")
                return {"CANCELLED"}
            index = next(i for i, p in enumerate(rig.kinema_waypoints) if p == endpoint)
            operation = bpy.ops.kinema.update_waypoint
            options = {"index": index}
        else:
            if self.connect and conflict:
                self.report({"ERROR"}, f"{conflict}. Turn off Add Joint Motion")
                return {"CANCELLED"}
            operation = bpy.ops.kinema.add_waypoint
            options = {"name": point.name, "motion": self.connect and previous is not None}
        try:
            result = operation("EXEC_DEFAULT", False, **options)
        except RuntimeError as exc:
            # bpy.ops raises on an inner operator's ERROR report.
            self.report({"ERROR"}, str(exc).strip().removeprefix("Error: "))
            return {"CANCELLED"}
        if "FINISHED" in result and self.key:
            bpy.ops.kinema.key_joints("EXEC_DEFAULT", False)
        return result


def _frame_sources(context, bones, curves):
    """Only visible selected keys choose times. All joint curves supply values."""
    pairs = [(b, fc) for b, fc in zip(bones, curves, strict=True) if fc is not None]
    screen = getattr(context, "screen", None)
    editors = [
        area for area in (screen.areas if screen else ())
        if area.ui_type in {"FCURVES", "DOPESHEET", "ACTION"}
    ]
    if getattr(context, "area", None) in editors:
        editors = [context.area]
    if not editors:
        # With no curve editor in this screen, scope a pose selection explicitly.
        if any(b.select for b in bones):
            pairs = [(b, fc) for b, fc in pairs if b.select]
        return pairs

    shown = None
    for area in editors:
        region = next(r for r in area.regions if r.type == "WINDOW")
        with context.temp_override(area=area, region=region):
            visible = set(context.visible_fcurves or ())
        found = [(b, fc) for b, fc in pairs if fc in visible]
        if shown is not None and found != shown:
            raise ValueError("Editors show different joints. Use F3 in the intended editor")
        shown = found
    return shown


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
        if frame == last:
            continue
        # Sample the whole scene frame, independent of which joint's key was
        # a few float units earlier than the others.
        yield frame, ik.action_frame(rig, frame)
        last = frame


@dataclass(frozen=True)
class Selection:
    action: str
    sources: tuple[str, ...]
    unkeyed: int
    points: tuple[Capture, ...]
    conflict: str
    limited: int


def _check_driver_limits(rig, follower):
    """A wide leader's driver can hold the original limits in its expression.

    Check the immediate leader, even partway down a chain. Transform drivers
    already see the current constraint. Unrestricted channels have no clamp.
    """
    path, index = ik.joint_channel(follower)
    curve = rig.animation_data.drivers.find(path, index=index)
    if not curve or not curve.driver.variables:
        return
    variable = curve.driver.variables[0]
    if variable.type != "SINGLE_PROP":
        return
    target = variable.targets[0]
    if target.id != rig or not target.data_path.endswith(".rotation_euler[1]"):
        return
    leader = next((
        bone for bone in builder.moving_bones(rig)
        if target.data_path == bone.path_from_id("rotation_euler") + "[1]"
    ), None)
    if leader is None:
        raise ValueError(f"Restore the mimic driver on '{follower.name}' or rebuild the rig")
    low, high, influence = pose.joint_stop(leader)
    lower = leader.bone.get(builder.PROP_LOWER)
    upper = leader.bone.get(builder.PROP_UPPER)
    parameters = (
        follower.bone.get(builder.PROP_MIMIC_MULTIPLIER, 1.0),
        follower.bone.get(builder.PROP_MIMIC_OFFSET, 0.0),
    )
    if curve.driver.expression == mimic_expression(*parameters):
        if high - low >= math.tau:
            return
    elif (
        lower is not None and upper is not None and influence == 1
        and math.isclose(low, lower, abs_tol=1e-6, rel_tol=1e-7)
        and math.isclose(high, upper, abs_tol=1e-6, rel_tol=1e-7)
        and curve.driver.expression == mimic_expression(
            *parameters, held_turn_expression(lower, upper)
        )
    ):
        return
    raise ValueError(
        f"Restore the original limits on '{leader.name}' or rebuild the rig. "
        f"The mimic driver on '{follower.name}' differs from the rig"
    )


def _limited(bone, value, *, preserve_turn):
    """Apply the active Y limit without writing the sampled channel back."""
    low, high, influence = pose.joint_stop(bone)
    if not influence or not math.isfinite(value):
        return value
    if bone.bone.get(builder.PROP_JOINT_TYPE) != "prismatic":
        held = clamp_angle(value, low, high)
        # A channel-driven mimic can distinguish equivalent turns. Keep the
        # winding clamp_angle chose, even when the nearest stop is a turn away.
        if not preserve_turn and 0 < high - low < math.tau and not low <= held <= high:
            held -= math.tau * round((held - (low + high) / 2) / math.tau)
    else:
        held = min(max(value, low), high)
    if held != value and influence != 1:
        raise ValueError(f"Set the joint limit influence on '{bone.name}' to zero or one")
    return held


def _mimic_held(values, rules):
    """Whether any follower hits a limit along its chain from a sampled joint."""
    for index, steps in rules:
        value = values[index]
        for step in steps:
            if step.holds(value):
                return True
            value = step(value)
    return False


def _selection(rig, context=None):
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
    sources = _frame_sources(context or bpy.context, bones, curves)
    if not sources:
        raise ValueError("Show joint curves for this robot and select keys to import")
    current = pose.joint_values(rig)
    steps_to = mimic_rules(rig, pose_limits=pose.joint_stop)
    indices = {b.name: i for i, b in enumerate(bones)}
    rules = []
    preserve = set()
    for follower in builder.mimic_bones(rig):
        _check_driver_limits(rig, follower)
        leader, steps = steps_to(follower.bone)
        if leader not in indices or not steps:
            continue
        rules.append((indices[leader], steps))
        if not steps[0].wraps:
            preserve.add(leader)
    # Evaluate in Action time. Only the motion intervals are in scene time.
    samples = []
    limited = 0
    for frame, t in _selected_times(rig, anim, [fc for _, fc in sources]):
        raw = tuple(
            fc.evaluate(t) if fc is not None else value
            for fc, value in zip(curves, current, strict=True)
        )
        values = tuple(
            _limited(b, v, preserve_turn=b.name in preserve)
            for b, v in zip(bones, raw, strict=True)
        )
        limited += values != raw or _mimic_held(values, rules)
        samples.append((frame, values))
    points = tuple(_captures(rig, samples))
    conflict = ""
    if len(points) > 1:
        conflict = _conflict(_timeline(rig)[0], points[0].frame, points[-1].frame)
    names = tuple(b.name for b, _ in sources)
    return Selection(anim.action.name, names, curves.count(None), points, conflict, limited)


def _import_selection(rig, selection, connect):
    """Keep the original job intact if any waypoint or motion write fails."""
    points, motions = rig.kinema_waypoints, rig.kinema_motions
    first, motion_count = len(points), len(motions)
    restore = [
        "kinema_active_waypoint", "kinema_active_motion", "kinema_unconverted",
        "kinema_last_recorded", "kinema_last_recorded_frame",
    ]
    legacy = []
    if rig.kinema_job_version < wp.JOB_VERSION:
        for p in points:
            marker = p.marker
            label = None
            if marker is not None and wp.PROP_WAYPOINT in marker:
                label = (marker.name, marker[wp.PROP_WAYPOINT])
            legacy.append((p.uid, p.name, label))
        restore.extend((
            "kinema_job_version",
            "kinema_motion_check_job", "kinema_generated_job", "kinema_optimized_job",
        ))
    saved = {prop: getattr(rig, prop) for prop in restore}
    try:
        wp.convert_saved_before_motions(rig)
        for point in selection.points:
            _, error = wp.new_waypoint(rig, point.name, values=point.values)
            if error:
                raise ValueError(error)
        if connect and len(selection.points) > 1:
            pairs = zip(selection.points, selection.points[1:], strict=False)
            for i, (a, b) in enumerate(pairs, first):
                wp.new_motion(rig, points[i], points[i + 1], a.frame, b.frame, blend=0)
            rig.kinema_last_recorded = points[-1].uid
            rig.kinema_last_recorded_frame = selection.points[-1].frame
    except Exception as failure:
        errors = []

        @contextmanager
        def restore_one():
            # One missing or unwritable item must not prevent restoring the others.
            try:
                yield
            except Exception as exc:
                errors.append(str(exc))

        # A writer may have appended its row before raising. Remove even motions
        # whose endpoints were never set, then let delete_waypoint unlink markers.
        for i in reversed(range(motion_count, len(motions))):
            with restore_one():
                motions.remove(i)
        for i in reversed(range(first, len(points))):
            with restore_one():
                wp.delete_waypoint(rig, i)
        for i, (uid, name, label) in enumerate(legacy):
            with restore_one():
                points[i].uid = uid
                if points[i].name == name:
                    continue
                # RNA assignment would uniquify a legacy duplicate again.
                points[i]["name"] = name
                marker = points[i].marker
                if label is not None and marker is not None:
                    marker.name, marker[wp.PROP_WAYPOINT] = label
        for prop, value in saved.items():
            with restore_one():
                setattr(rig, prop, value)
        if errors:
            raise RuntimeError(f"{failure}. Rollback also reported {errors[0]}") from failure
        raise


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
            self._preview = _selection(active_rig(context), context)
        except ValueError as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        return context.window_manager.invoke_props_dialog(self, width=460, confirm_text="Create")

    def draw(self, context):
        layout = self.layout
        preview = self._preview
        points = preview.points
        layout.label(text=f"Authored FK in '{preview.action}' • {len(points)} poses")
        layout.label(text="Frames from " + ", ".join(preview.sources))
        layout.label(text="Ignores Live IK and NLA mixing. Uses the current base and tool.")
        if preview.unkeyed:
            layout.label(text=f"{preview.unkeyed} joints without curves keep their current values")
        if preview.limited:
            layout.label(text=f"Joint limits adjust {preview.limited} sampled poses", icon="INFO")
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
                layout.label(text="Check Motion switches Play Before Optimize off first.")
        layout.label(text="Handles and the path between poses stay in the source Action.")
        if len(points) > CONFIRM_ABOVE:
            layout.prop(self, "confirm_many", text=f"Create all {len(points)} waypoints")

    def execute(self, context):
        rig = active_rig(context)
        try:
            selection = _selection(rig, context)
            if selection != getattr(self, "_preview", selection):
                raise ValueError("The selection changed. Preview the poses again")
            if len(selection.points) > CONFIRM_ABOVE and not self.confirm_many:
                raise ValueError("Confirm the large selection or select fewer joint keys")
            if self.connect and selection.conflict:
                raise ValueError(f"{selection.conflict}. Turn off Joint motions")
        except ValueError as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}

        try:
            _import_selection(rig, selection, self.connect)
        except Exception as exc:
            self.report({"ERROR"}, f"Could not import selected keys. {exc}")
            return {"CANCELLED"}
        count = len(selection.points)
        noun = "waypoint" if count == 1 else "waypoints"
        self.report({"INFO"}, f"Created {count} {noun} from '{selection.action}'")
        return {"FINISHED"}


classes = (KINEMA_OT_teach_waypoint, KINEMA_OT_waypoints_from_selected_keys)
