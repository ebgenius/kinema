"""The animation Motion Check measured, independent of the last Generate write."""

from __future__ import annotations

import hashlib

from ..rig import builder
from . import before_optimize, references

# Cache only the expensive part. Track settings, slot bindings and short
# hand-keyed curves are read on every draw. Never keep Blender RNA objects
# across an undo or a file change.
_dense = {}
_DENSE_KEYS = 256


def forget():
    _dense.clear()


def note_updates(depsgraph):
    """Graph Editor edits tag the Action. Ordinary scrubbing needn't rehash it."""
    if _dense and depsgraph.id_type_updated("ACTION"):
        for update in depsgraph.updates:
            _dense.pop(update.id.original.session_uid, None)


def _curve_signature(curve):
    count = len(curve.keyframe_points) + len(curve.sampled_points)
    # Strip influence/time curves belong to the object, outside Action updates.
    if count < _DENSE_KEYS or curve.id_data.id_type != "ACTION":
        data = references._curve(curve)
    else:
        uid = curve.id_data.session_uid
        curves = _dense.setdefault(uid, {})
        key = curve.as_pointer()
        cached = curves.get(key)
        if cached is None or cached[0] != count:
            cached = curves[key] = count, references._curve(curve)
        data = cached[1]
    return (*data, curve.auto_smoothing)


def signature(rig, scene):
    """Read the rig's own slot and NLA stack, including the surrounding keys.

    Check samples a frame on either side. Handles and modifiers can depend
    on even more distant keys. The range Generate clears is irrelevant here.
    """
    from ..solver.manager import MODE_OFF
    from .ik import TIP_PATH, joint_channel

    controls = [builder.PROP_IK_ENABLED, TIP_PATH, builder.PROP_SOLVER_MODE]
    if rig.get(builder.PROP_SWIVEL_BONE):
        controls.append("kinema_elbow_strength")
    holds = [(b, b.path_from_id("kinema_ik_hold")) for b in builder.joint_bones(rig)]
    paths = set(controls)
    paths.update(path for _, path in holds)
    for bone in rig.pose.bones:
        paths.update(bone.path_from_id(channel) for channel in references.BONE_TRANSFORM)
    # Each motion strip can point to the same Action. Read even the short
    # curves just once per call, without caching hand edits across redraws.
    seen = {}

    def read_curve(curve):
        key = curve.as_pointer()
        if key not in seen:
            seen[key] = _curve_signature(curve)
        return seen[key]

    animation, keyed = references._animation(rig, paths, curve_signature=read_curve)
    # A keyed input changes as the playhead moves. Read only the channels
    # nothing animates, in local space (the swivel rides a moving parent).
    settings = tuple((path, getattr(rig, path)) for path in controls if (path, 0) not in keyed)
    pins = tuple((path, b.kinema_ik_hold) for b, path in holds if (path, 0) not in keyed)
    # A free joint's solved angle is output. A permanently held joint, or
    # a joint on an FK-only rig, can also be posed by hand without any keys.
    live = (builder.PROP_IK_ENABLED, 0) in keyed or rig.kinema_ik_enabled
    solves = (builder.PROP_SOLVER_MODE, 0) in keyed or rig.kinema_solver_mode != MODE_OFF
    if rig.get(builder.PROP_IK_BONE) and live and solves:
        for bone, path in holds:
            if (path, 0) in keyed or not bone.kinema_ik_hold:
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
    return hashlib.sha1(repr((animation, settings, pins, pose, fps)).encode()).hexdigest()


def outdated(rig, scene):
    """A retained take plays different keys. Check Again returns to the job."""
    if before_optimize.playing_before(rig):
        return "Playing Before Optimize. Check Again returns to the optimized job"
    rows = rig.kinema_motion_check
    if not rows or not rows[0].playback:
        return "Playback has no saved check. Use Check Again"
    if rows[0].playback != signature(rig, scene):
        return "Playback changed. Use Check Again"
    return ""
