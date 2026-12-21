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
    if count < _DENSE_KEYS:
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
    from .ik import TIP_PATH

    paths = {builder.PROP_IK_ENABLED, TIP_PATH}
    for bone in rig.pose.bones:
        paths.update(bone.path_from_id(channel) for channel in references.BONE_TRANSFORM)
    animation, keyed = references._animation(rig, paths, curve_signature=_curve_signature)
    # A keyed switch changes as the playhead moves. Only its curves matter.
    live = None if (builder.PROP_IK_ENABLED, 0) in keyed else rig.kinema_ik_enabled
    fps = scene.render.fps / scene.render.fps_base
    return hashlib.sha1(repr((animation, live, fps)).encode()).hexdigest()


def outdated(rig, scene):
    """A retained take plays different keys. Check Again returns to the job."""
    if before_optimize.playing_before(rig):
        return "Playing Before Optimize. Check Again returns to the optimized job"
    if not rig.kinema_motion_check_playback:
        return "Playback has no saved check. Use Check Again"
    if rig.kinema_motion_check_playback != signature(rig, scene):
        return "Playback changed. Use Check Again"
    return ""
