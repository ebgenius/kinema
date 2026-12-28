"""The animation Motion Check measured, independent of the last Generate write."""

from __future__ import annotations

import hashlib
import json
from collections import OrderedDict

from ..rig import builder
from . import before_optimize, references

# Cache only the expensive part. Track settings, slot bindings and short
# hand-keyed curves are read on every draw. Never keep Blender RNA objects
# across an undo or a file change.
_MAX_DENSE_CURVES = 256
_dense = OrderedDict()
_DENSE_KEYS = 256


def forget():
    _dense.clear()


def note_updates(depsgraph):
    """Graph Editor edits tag the Action. Ordinary scrubbing needn't rehash it."""
    if _dense and depsgraph.id_type_updated("ACTION"):
        changed = {update.id.original.session_uid for update in depsgraph.updates}
        for key in list(_dense):
            if key[0] in changed:
                del _dense[key]


def _curve_signature(curve):
    count = len(curve.keyframe_points) + len(curve.sampled_points)
    # Strip influence/time curves belong to the object, outside Action updates.
    if count < _DENSE_KEYS or curve.id_data.id_type != "ACTION":
        data = references._curve(curve)
    else:
        uid = curve.id_data.session_uid
        key = uid, curve.as_pointer()
        cached = _dense.get(key)
        if cached is None or cached[0] != count:
            cached = _dense[key] = count, references._curve(curve)
        _dense.move_to_end(key)
        if len(_dense) > _MAX_DENSE_CURVES:
            _dense.popitem(last=False)
        data = cached[1]
    return (*data, curve.auto_smoothing)


def note_solved(rig, solved):
    """Collect the joints IK controls at this sample of the checked job.

    Read the evaluated switches during measurement. This also covers strips,
    animated tips and Holds without evaluating animation in the panel.
    """
    from ..solver import chain, manager

    if not rig.kinema_ik_enabled or rig.kinema_solver_mode == manager.MODE_OFF:
        return
    target = rig.get(builder.PROP_IK_BONE)
    if not target or target not in rig.pose.bones:
        return
    for bone in chain.chain_bones(rig, manager.tip_bone(rig)):
        if not rig.pose.bones[bone.name].kinema_ik_hold:
            solved.add(bone.name)


def _drivers(rig, paths, keyed):
    """Read pose drivers, including the bindings of imported mimic joints."""
    from .collision import _settings

    data = rig.animation_data
    for curve in (data.drivers if data else ()):
        if curve.data_path not in paths:
            continue
        if not curve.mute:
            keyed.add((curve.data_path, curve.array_index))
        driver = curve.driver
        variables = tuple(
            (_settings(var), tuple(_settings(target, rig) for target in var.targets))
            for var in driver.variables
        )
        yield _curve_signature(curve), _settings(driver), variables


def tool_rest(rig):
    """Edit Tool moves the rest bone without changing any pose channel."""
    bone = rig.data.bones.get(builder.tool_bone_name(rig))
    if bone is None:
        return None
    parent = bone.parent.name if bone.parent else ""
    return bone.name, parent, references._rounded(references._flatten(bone.matrix_local), 9)


def _channels(owner, rig):
    """Writable constraint settings, with a separate channel per array component."""
    from .collision import _INTERFACE_ONLY

    prefix = owner.path_from_id() + "."
    for prop in owner.bl_rna.properties:
        name = prop.identifier
        if prop.is_readonly or prop.type == "COLLECTION" or name in _INTERFACE_ONLY:
            continue
        if name == "name":  # Already in the path.
            continue
        path = prefix + name
        value = getattr(owner, name)
        if prop.type == "POINTER":
            value = references.called(value, rig)
        elif prop.type == "ENUM" and prop.is_enum_flag:
            value = tuple(sorted(value))
        elif getattr(prop, "is_array", False):
            if prop.subtype == "MATRIX":
                value = references._flatten(value)
            for index, item in enumerate(value):
                yield path, index, round(item, 6)
            continue
        elif prop.type == "FLOAT":
            value = round(value, 6)
        yield path, 0, value


def _constraint_channels(rig):
    """The ordered stack on each pose bone, including Armature target weights.

    Record bindings by name, without following targets or reading evaluated
    errors.
    """
    for bone in rig.pose.bones:
        for constraint in bone.constraints:
            yield constraint.path_from_id(), 0, constraint.type
            yield from _channels(constraint, rig)
            for target in getattr(constraint, "targets", ()):
                yield from _channels(target, rig)


def _still_constraints(channels, keyed):
    # Blender exposes mute and its inverse enabled as the same switch.
    # Keep one value, and only when neither spelling is animated.
    for path, index, value in channels:
        if (path, index) in keyed or path.endswith(".enabled"):
            continue
        if path.endswith(".mute") and (path.removesuffix("mute") + "enabled", 0) in keyed:
            continue
        yield path, index, value


def signature(rig, scene, solved=()):
    """Read the rig's own slot and NLA stack, including the surrounding keys.

    Check samples a frame on either side. Handles and modifiers can depend
    on even more distant keys. The range Generate clears is irrelevant here.
    """
    from .ik import TIP_PATH, joint_channel
    from .waypoints import check_joints

    controls = [builder.PROP_IK_ENABLED, TIP_PATH, builder.PROP_SOLVER_MODE]
    if rig.get(builder.PROP_SWIVEL_BONE):
        controls.append("kinema_elbow_strength")
    holds = [(b, b.path_from_id("kinema_ik_hold")) for b in builder.joint_bones(rig)]
    paths = set(controls)
    paths.update(path for _, path in holds)
    for bone in rig.pose.bones:
        paths.update(bone.path_from_id(channel) for channel in references.BONE_TRANSFORM)
    constraints = tuple(_constraint_channels(rig))
    paths.update(path for path, _, _ in constraints)
    # Each motion strip can point to the same Action. Read even the short
    # curves just once per call, without caching hand edits across redraws.
    seen = {}

    def read_curve(curve):
        key = curve.as_pointer()
        if key not in seen:
            seen[key] = _curve_signature(curve)
        return seen[key]

    animation, keyed = references._animation(rig, paths, curve_signature=read_curve)
    drivers = tuple(_drivers(rig, paths, keyed))
    # A keyed input changes as the playhead moves. Read only the channels
    # nothing animates, in local space (the swivel rides a moving parent).
    settings = tuple((path, getattr(rig, path)) for path in controls if (path, 0) not in keyed)
    pins = tuple((path, b.kinema_ik_hold) for b, path in holds if (path, 0) not in keyed)
    # An angle written by IK can persist when scrubbing into an FK span.
    # Only skip those outputs, never a persistently hand-controlled joint.
    for bone, _ in holds:
        if bone.name in solved:
            keyed.add(joint_channel(bone))
    pose = tuple(
        (
            bone.name,
            bone.rotation_mode,
            references._still(bone, references.BONE_TRANSFORM, keyed, bone.path_from_id),
        )
        for bone in rig.pose.bones
    )
    fps = scene.render.fps / scene.render.fps_base
    inputs = animation, drivers, settings, pins, sorted(solved), pose, fps
    inputs += (check_joints(rig), tool_rest(rig), tuple(_still_constraints(constraints, keyed)))
    return hashlib.sha1(repr(inputs).encode()).hexdigest()


def store(row, rig, scene, solved):
    """Keep the solver outputs with the baseline that excludes them."""
    # A script can check immediately after keying, before a depsgraph update.
    forget()
    row.solved = json.dumps(sorted(solved))
    row.playback = signature(rig, scene, solved)


def outdated(rig, scene):
    """A retained take plays different keys. Check Again returns to the job."""
    if before_optimize.playing_before(rig):
        return "Playing Before Optimize. Check Again returns to the optimized job"
    rows = rig.kinema_motion_check
    if not rows or not rows[0].playback:
        return "Playback has no saved check. Use Check Again"
    try:
        solved = json.loads(rows[0].solved)
    except ValueError:
        solved = None
    if not isinstance(solved, list) or not all(isinstance(name, str) for name in solved):
        return "Playback has no saved check. Use Check Again"
    if rows[0].playback != signature(rig, scene, solved):
        return "Playback changed. Use Check Again"
    return ""
