"""Waypoints taught relative to an object: a workpiece, a fixture, a conveyor.

A waypoint's pose is held in its frame of reference: the robot's base, as it
always was, or an object in the scene. Its marker is parented to that object
without a parent inverse, as Blender's *Make Parent without Inverse* parents,
so the marker's own Location and Rotation are the pose in the object's space,
and moving or animating the object takes the waypoint with it. Reparenting a
marker with Blender's own operators changes its frame of reference the same
way: the marker's parent is what is read (:func:`reference_of`).

Where a waypoint is on a frame is the object's pose there, in rig space, times
the waypoint's pose in the object's space. :class:`Placement` reads the
objects' poses over a job's frames once, and Generate Motion, the Motion Check
and Optimize Motion all ask it. The same pass samples an animated Root, which
places the solver in rig space. Static jobs need no scene traversal.

The joints a waypoint was taught in hold where it was taught, in rig space,
which the waypoint keeps (``taught``). Wherever the job meets it somewhere
else -- its object has moved, or is moving -- the joints are walked there from
those, so every visit keeps the configuration taught.
"""

from __future__ import annotations

import hashlib
from functools import cached_property
from types import SimpleNamespace

import bpy
import numpy as np
from mathutils import Matrix

#: How far a frame of reference may move in a move before the move follows it
#: frame by frame, in rig-space matrix entries: metres, and the rotation's
#: sines and cosines. Below it the object is standing still.
TRACK_TOLERANCE = 1e-6

#: Marks an Empty as belonging to a waypoint (as ``waypoints.PROP_WAYPOINT``).
PROP_WAYPOINT = "kinema_waypoint"

#: An object's own transform channels: what places it, keyed or not.
TRANSFORM = (
    "location",
    "rotation_euler",
    "rotation_quaternion",
    "rotation_axis_angle",
    "scale",
    "delta_location",
    "delta_rotation_euler",
    "delta_rotation_quaternion",
    "delta_scale",
)

#: A pose bone's own transform channels.
BONE_TRANSFORM = (
    "location",
    "rotation_euler",
    "rotation_quaternion",
    "rotation_axis_angle",
    "scale",
)

#: How a bone places what hangs from it, past its pose.
BONE_INHERITS = (
    "use_connect",
    "use_inherit_rotation",
    "inherit_scale",
    "use_local_location",
    "use_relative_parent",
)

#: Parenting to a part of an object -- a bone, vertices -- whose space is the
#: part's, not the object's.
PART_PARENTS = {"BONE", "VERTEX", "VERTEX_3"}


def _unflatten(values) -> Matrix:
    return Matrix([[float(values[row * 4 + col]) for col in range(4)] for row in range(4)])


def _flatten(matrix) -> list[float]:
    return [float(matrix[row][col]) for row in range(4) for col in range(4)]


def reference_of(rig, waypoint):
    """The object ``waypoint`` is taught relative to, or None for the robot's base.

    The marker's parent where it has one: the marker is the waypoint, and
    parenting it elsewhere, with Kinema's field or Blender's own operators, is
    what changes its frame. Without a marker, the object its pose was last
    expressed in.
    """
    marker = waypoint.marker
    if marker is not None and marker.parent is not None:
        return None if marker.parent == rig else marker.parent
    return waypoint.pose_space


def local_pose(waypoint) -> Matrix:
    """The waypoint's pose in its frame of reference.

    Its marker's, where it has one: the transform in its parent's space, which
    with no parent inverse -- how Kinema parents it -- is its own Location and
    Rotation. The stored pose otherwise.
    """
    marker = waypoint.marker
    if marker is not None and marker.parent is not None:
        return marker.matrix_parent_inverse @ marker.matrix_basis
    return _unflatten(waypoint.pose)


def taught_pose(waypoint) -> Matrix:
    """Where, in rig space, the waypoint's joint values were taught."""
    if waypoint.pose_space is not None or any(waypoint.taught):
        return _unflatten(waypoint.taught)
    return _unflatten(waypoint.pose)


def in_rig(rig, obj) -> Matrix:
    """``obj``'s pose in ``rig``'s space as the scene stands, or the identity for the base."""
    if obj is None:
        return Matrix.Identity(4)
    return rig.matrix_world.inverted() @ obj.matrix_world


def relative_to_robot(rig, obj) -> bool:
    """Whether ``obj`` moves with the robot: the rig, or anything parented under it.

    A frame of reference the robot carries would have the tool chase its own
    tail, so none may be one.
    """
    while obj is not None:
        if obj == rig:
            return True
        obj = obj.parent
    return False


def carried(rig, waypoint):
    """The object the robot carries that ``waypoint``'s marker is parented to, or None:
    the rig itself for a marker parented to one of its bones.

    The field refuses one, but Blender's own parenting doesn't ask: a marker
    parented by hand to a gripper would have the tool chase its own tail.
    """
    marker = waypoint.marker
    if marker is not None and marker.parent == rig and marker.parent_type == "BONE":
        return rig
    reference = reference_of(rig, waypoint)
    if reference is not None and relative_to_robot(rig, reference):
        return reference
    return None


def on_a_part(rig, waypoint):
    """The object ``waypoint``'s marker is parented to a part of -- a bone of an
    armature other than the robot, a mesh's vertices -- or None.

    The marker's numbers are then in the part's space, and a frame of
    reference is an object, so every operator refuses one until it is
    parented to an object. The robot's own bones are :func:`carried`.
    """
    marker = waypoint.marker
    if marker is None or marker.parent is None or marker.parent == rig:
        return None
    return marker.parent if marker.parent_type in PART_PARENTS else None


def place_marker(rig, waypoint, reference, local: Matrix) -> None:
    """Parent the marker to ``reference`` (the rig for None) without an inverse, at ``local``."""
    marker = waypoint.marker
    if marker is None:
        return
    marker.parent = reference if reference is not None else rig
    marker.parent_type = "OBJECT"
    marker.matrix_parent_inverse = Matrix.Identity(4)
    marker.matrix_basis = local


def reexpress(rig, waypoint, reference) -> bool:
    """Make ``reference`` the waypoint's frame, keeping it where it is in the scene.

    As *Make Parent without Inverse* with *Keep Transform*: the pose is worked
    out again in the new object's space, so nothing moves. The joints stay
    where they were taught.

    A marker reparented by hand is caught up first (:func:`sync`), so where
    its joints were taught is kept before its frame changes again. One parented
    to a bone or vertices is taken from where it is in the scene, and parented
    to the object itself. False, and
    nothing changed, for an object scaled to nothing, which has no space to
    be in.

    Without a marker, a waypoint at the base is where its joints were taught,
    since there is nothing else to hold where it is: put back there, it goes
    back there.
    """
    sync(rig, waypoint)
    was = reference_of(rig, waypoint)
    # On a part of the very object chosen -- a bone of that armature -- or on
    # the robot's own bone with the base chosen, it is still to be parented to
    # the object itself.
    if (
        was == reference
        and on_a_part(rig, waypoint) is None
        and carried(rig, waypoint) is None
    ):
        settle(waypoint, reference)
        return True
    try:
        into = in_rig(rig, reference).inverted()
    except ValueError:
        settle(waypoint, was)
        return False
    marker = waypoint.marker
    if marker is not None and marker.parent is not None and marker.parent_type in PART_PARENTS:
        # Its numbers are in the part's space, not the object's.
        here = rig.matrix_world.inverted() @ marker.matrix_world
    else:
        here = in_rig(rig, was) @ local_pose(waypoint)
    if was is None or (waypoint.pose_space is None and not any(waypoint.taught)):
        # From the base, where the stored pose is where the joints were taught;
        # or parented by hand from there to a part, which sync leaves as it is.
        waypoint.taught = _flatten(taught_pose(waypoint))
    local = into @ here
    if reference is None:
        # Back to the base, where the stored pose is the taught one again and
        # the marker is where the waypoint is now: the next generation walks
        # the joints from one to the other, as for any marker moved.
        waypoint.pose = _flatten(taught_pose(waypoint))
        waypoint.taught = [0.0] * 16
    else:
        waypoint.pose = _flatten(local)
    place_marker(rig, waypoint, reference, local)
    settle(waypoint, reference)
    return True


def settle(waypoint, reference) -> None:
    """Both of the waypoint's own records of its frame, set without re-expressing."""
    if waypoint.pose_space != reference:
        waypoint.pose_space = reference
    if waypoint.reference != reference:
        waypoint["_settling"] = True
        try:
            waypoint.reference = reference
        finally:
            del waypoint["_settling"]


class _WaypointPreview(dict):
    """Local writes for sync, including the custom property used by settle.

    Keep the real waypoint's identity and taught data for the solver. The
    marker also needs its own transform fields since place_marker reparents it.
    """

    def __init__(self, waypoint):
        super().__init__()
        self._source = waypoint
        marker = waypoint.marker
        if marker is not None:
            self.marker = SimpleNamespace(
                parent=marker.parent, parent_type=marker.parent_type,
                matrix_world=marker.matrix_world.copy(),
                matrix_parent_inverse=marker.matrix_parent_inverse.copy(),
                matrix_basis=marker.matrix_basis.copy(),
            )

    def __getattr__(self, name):
        return getattr(self._source, name)


def preview_sync(rig, waypoint):
    """What prepare_job will read after sync, without editing the scene."""
    ref = reference_of(rig, waypoint)
    if (
        ref == waypoint.pose_space
        and (ref is not None or not any(waypoint.taught))
        and (waypoint.marker is None or waypoint.marker.parent is not None)
    ):
        return waypoint
    preview = _WaypointPreview(waypoint)
    sync(rig, preview)
    return preview


def sync(rig, waypoint) -> str | None:
    """Bring the waypoint's records up to its marker, after Blender reparented it.

    Parented with *Keep Transform*, the marker has moved nowhere and its numbers
    are new; without, it kept the numbers and moved with the object. Either way
    the marker says where the waypoint is, and this records which object it is
    relative to now, and its pose there.

    An object deleted takes itself out of both the field and the marker's
    parent, and leaves a pose in the space of something that is gone. The
    waypoint goes back where its joints were taught, relative to the robot,
    and what is returned says so. A marker parented to something the robot
    carries, or to a part of an object, is left as it is: see :func:`carried`
    and :func:`on_a_part`.

    A marker whose parent was cleared by hand (*Clear Parent*) puts the
    waypoint back at the base where the marker now is, as clearing Relative To
    does, rather than leave a marker nothing reads.
    """
    if carried(rig, waypoint) is not None or on_a_part(rig, waypoint) is not None:
        return None
    marker = waypoint.marker
    relative = waypoint.pose_space is not None or any(waypoint.taught)
    if marker is not None and marker.parent is None and waypoint.pose_space is not None:
        here = rig.matrix_world.inverted() @ marker.matrix_world
        waypoint.pose = _flatten(taught_pose(waypoint))
        waypoint.taught = [0.0] * 16
        place_marker(rig, waypoint, None, here)
        settle(waypoint, None)
        return None
    if marker is not None and marker.parent is None and not relative:
        # At the base already: the marker stays where it is, read again.
        place_marker(rig, waypoint, None, rig.matrix_world.inverted() @ marker.matrix_world)
    reference = reference_of(rig, waypoint)
    note = None
    if reference is None and (waypoint.pose_space is not None or any(waypoint.taught)):
        # Back at the base, by hand or because its object is gone: there the
        # stored pose is the taught one.
        gone = waypoint.pose_space is None and (marker is None or marker.parent is None)
        taught = taught_pose(waypoint)
        waypoint.pose = _flatten(taught)
        waypoint.taught = [0.0] * 16
        if gone:
            place_marker(rig, waypoint, None, taught)
            note = (
                f"'{waypoint.name}': the object it was relative to is gone, so it is "
                f"back where it was taught, relative to the robot"
            )
    elif reference is not None:
        if waypoint.pose_space is None and not any(waypoint.taught):
            # Taught at the base and reparented by hand: the joints hold where
            # the pose was stored.
            waypoint.taught = list(waypoint.pose)
        if waypoint.pose_space != reference and marker is not None:
            # Its pose in its new frame, which is what the marker now holds.
            waypoint.pose = _flatten(local_pose(waypoint))
    settle(waypoint, reference)
    return note


def on_reference_set(waypoint, _context) -> None:
    """The waypoint's Relative To field changed: re-express it in the new object."""
    if waypoint.get("_settling"):
        return
    rig = waypoint.id_data
    reference = waypoint.reference
    if reference is not None and not may_be_reference(waypoint, reference):
        # Refused by the field's own filter too; this catches a script. Only the
        # field goes back: a marker parented by hand is still to be caught up
        # by sync, which needs the records as they were.
        waypoint["_settling"] = True
        try:
            waypoint.reference = waypoint.pose_space
        finally:
            del waypoint["_settling"]
        return
    reexpress(rig, waypoint, reference)


def may_be_reference(waypoint, obj) -> bool:
    """The field's filter: any object in the robot's scene but the robot, what it
    carries, markers, and what hangs from the waypoint's own marker.

    An object in no scene -- a bone's custom shape, kept with a fake user -- is
    nowhere for a waypoint to be, and one only in another scene is not played
    when the job is: :class:`Placement` steps the robot's. Parenting the marker
    under something parented to it would be a loop, which Blender undoes.
    """
    rig = waypoint.id_data
    return (
        PROP_WAYPOINT not in obj
        and in_robots_scene(rig, obj)
        and not relative_to_robot(rig, obj)
        and not _under(obj, waypoint.marker)
    )


def in_robots_scene(rig, obj) -> bool:
    """Whether ``obj`` is in a scene the robot is in, which is what a job plays."""
    return any(scene in rig.users_scene for scene in obj.users_scene)


def _under(obj, ancestor) -> bool:
    """Whether ``obj`` is ``ancestor`` or hangs from it."""
    while ancestor is not None and obj is not None:
        if obj == ancestor:
            return True
        obj = obj.parent
    return False


def _rounded(values, places: int = 6) -> tuple:
    return tuple(round(float(v), places) for v in values)


def called(obj, rig) -> str:
    """What a fingerprint of ``rig``'s job calls an object: its name, but the same for
    ``rig`` whatever it is named, since renaming the robot changes nothing about its
    job. No object's name can hold the zero."""
    if obj is None:
        return ""
    return "\0robot" if obj == rig else getattr(obj, "name", "")


def _settings(struct) -> tuple:
    """A struct's own editable values: an NLA strip's timing, a curve modifier's
    kind of shaping. Selection and what is shown are left out, since clicking
    on something changes nothing about where it goes."""
    out = []
    for prop in struct.bl_rna.properties:
        name = prop.identifier
        if (
            prop.is_readonly
            or prop.type not in {"BOOLEAN", "INT", "FLOAT", "ENUM"}
            or name.startswith(("select", "show_"))
            or name in {"active", "is_valid"}
        ):
            continue
        value = getattr(struct, name)
        if isinstance(value, set):
            value = tuple(sorted(value))
        elif hasattr(value, "__len__") and not isinstance(value, str):
            value = _rounded(value)
        elif isinstance(value, float):
            value = round(value, 6)
        out.append((name, value))
    return tuple(out)


#: A key's numbers and its kinds of easing, as ``foreach_get`` reads them: the
#: number of values each holds.
_KEY_FLOATS = (("co", 2), ("handle_left", 2), ("handle_right", 2), ("back", 1),
               ("amplitude", 1), ("period", 1))
_KEY_KINDS = ("interpolation", "easing")


def _read(points, name: str, width: int, dtype) -> np.ndarray:
    values = np.empty(len(points) * width, dtype=dtype)
    if len(points):
        points.foreach_get(name, values)
    return values


def _modifier(modifier) -> tuple:
    """An F-curve modifier: its kind, its settings, and the items of any collection
    it keeps -- an Envelope's control points, each with its frame, min and max."""
    collections = tuple(
        (prop.identifier, tuple(_settings(item) for item in getattr(modifier, prop.identifier)))
        for prop in modifier.bl_rna.properties
        if prop.type == "COLLECTION"
    )
    return (modifier.type, _settings(modifier), collections)


def _curve(curve) -> tuple:
    """Everything an F-curve's value on any frame comes from: its keys, with their
    handles and easing; the samples of a baked one; how it carries on past
    them, and its modifiers.

    The keys are read a field at a time, all at once, and digested: a curve
    keyed on every frame of a long job is thousands of keys, and this runs
    on every redraw of the Motions panel's Motion Check.
    """
    keys, samples = curve.keyframe_points, curve.sampled_points
    # float32, as Blender holds them: any other type is copied a value at a time.
    floats = [_read(keys, name, width, np.float32) for name, width in _KEY_FLOATS]
    floats.append(_read(samples, "co", 2, np.float32))
    # Rounded as the rest of a fingerprint is; adding zero makes -0.0 read as 0.0.
    numbers = np.round(np.concatenate(floats), 6) + 0.0
    kinds = np.concatenate([_read(keys, name, 1, np.int32) for name in _KEY_KINDS])
    digest = hashlib.sha1(numbers.tobytes() + kinds.tobytes()).hexdigest()
    modifiers = tuple(_modifier(m) for m in curve.modifiers)
    return (
        curve.data_path,
        int(curve.array_index),
        curve.mute,
        curve.extrapolation,
        len(keys),
        digest,
        modifiers,
    )


def _drives(curve) -> bool:
    """Whether ``curve`` sets its channel. A muted one, or one with nothing in it,
    leaves the channel at its value as it stands."""
    # Not a muted group: Blender 5.2 plays a curve in one all the same.
    if curve.mute:
        return False
    return bool(
        len(curve.keyframe_points)
        or len(curve.sampled_points)
        or any(m.type in {"GENERATOR", "FNGENERATOR"} for m in curve.modifiers)
    )


def _strip(strip, transform_curves, played: bool, curve_signature) -> tuple:
    """An NLA strip: its timing, the curves that animate its influence and time,
    and its action's transform curves, or the strips a meta strip holds.
    ``played`` is whether its track is.
    """
    animated = set()
    if strip.use_animated_influence:
        animated.add("influence")
    if strip.use_animated_time:
        animated.add("strip_time")
    # An animated control's value as it stands changes as the timeline moves:
    # its curve is what says where the strip goes.
    settings = tuple(item for item in _settings(strip) if item[0] not in animated)
    controls = tuple(curve_signature(curve) for curve in strip.fcurves)
    action = strip.action
    curves = ()
    if action is not None:
        slot = getattr(strip, "action_slot", None)
        handle = getattr(slot, "handle", None)
        from .ik import _iter_fcurve_containers

        curves = transform_curves(_iter_fcurve_containers(action, handle), played)
    # Its own modifiers -- noise, a cycle -- shape the whole strip.
    modifiers = tuple(_modifier(m) for m in strip.modifiers)
    inside = tuple(
        _strip(child, transform_curves, played, curve_signature) for child in strip.strips
    )
    return (settings, controls, curves, modifiers, inside)


def _animation(obj, paths=TRANSFORM, *, curve_signature=_curve) -> tuple[tuple, set]:
    """``obj``'s curves for ``paths``, in its active action and its NLA strips, and
    which channels they key: those whose value as it stands is not what
    places it.

    A muted curve keys nothing, and nor does a track that isn't played -- muted,
    another one soloed, or the NLA off -- which Blender leaves at its value as
    it stands. A muted strip still keys its channels: they go to their
    defaults on its track.
    """
    from . import strips as job_strips
    from .ik import _active_containers

    anim = obj.animation_data
    if anim is None:
        return (), set()
    keyed = set()

    def transform_curves(containers, played=True):
        out = []
        for container in containers:
            for curve in container:
                if curve.data_path in paths:
                    if played and _drives(curve):
                        keyed.add((curve.data_path, int(curve.array_index)))
                    out.append(curve_signature(curve))
        return tuple(sorted(out, key=lambda c: (c[0], c[1])))

    # The active action alone: a job laid out as strips (ops/strips.py) is
    # among the tracks below, which say whether it plays.
    settings = _settings(anim)
    if anim.use_tweak_mode and job_strips.tweak_plays_job(obj):
        # Blender exposes the strip Action a second time for editing. Read it
        # only from the strip and restore the empty active slot in the hash.
        values = dict(settings)
        values["use_tweak_mode"] = False
        values["action_slot_handle"] = values.get("action_slot_handle_tweak_storage", 0)
        settings = tuple(values.items())
        active = ()
    else:
        active = transform_curves(_active_containers(anim, anim.action))
    soloed = any(track.is_solo for track in anim.nla_tracks)
    tracks = []
    for track in anim.nla_tracks:
        # Blender's rule: with a track soloed, that track plays, muted or not.
        played = anim.use_nla and (track.is_solo if soloed else not track.mute)
        strips = tuple(_strip(s, transform_curves, played, curve_signature) for s in track.strips)
        tracks.append((_settings(track), strips))
    return (settings, active, tuple(tracks)), keyed


def _still(struct, channels, keyed, path=None) -> tuple:
    """The channels of ``struct`` nothing keys, as they stand. ``path`` turns a
    channel's name into its curves' data path, where that differs."""
    return tuple(
        (name, index, round(float(value), 6))
        for name in channels
        for data_path in (path(name) if path else name,)
        for index, value in enumerate(getattr(struct, name))
        if (data_path, index) not in keyed
    )


def _constraints(constraints, rig) -> tuple:
    return tuple((c.type, called(getattr(c, "target", None), rig)) for c in constraints)


def _bones(armature, name: str, rig) -> tuple:
    """What places what hangs from ``armature``'s bone ``name``: that bone's and its
    parents' keys, their channels nothing keys as they stand, their rest, and
    how each one inherits; and whether the armature is posed at all."""
    pose = armature.pose
    bone = pose.bones.get(name) if pose is not None else None
    chain = []
    while bone is not None and len(chain) < 256:
        chain.append(bone)
        bone = bone.parent
    paths = {bone.path_from_id(channel) for bone in chain for channel in BONE_TRANSFORM}
    animation, keyed = _animation(armature, paths)
    bones = tuple(
        (
            bone.name,
            bone.rotation_mode,
            _still(bone, BONE_TRANSFORM, keyed, bone.path_from_id),
            _rounded(_flatten(bone.bone.matrix_local)),
            round(float(bone.bone.length), 6),
            tuple(getattr(bone.bone, flag) for flag in BONE_INHERITS),
            _constraints(bone.constraints, rig),
        )
        for bone in chain
    )
    return (name, armature.data.pose_position, animation, bones)


def fingerprint(obj, rig, depth: int = 0) -> tuple:
    """What ``obj``'s place over a job comes from, as far as it can be read without
    playing the job: its transform curves -- keys, interpolation, modifiers --
    in its action and its NLA strips; the channels nothing keys, as they stand;
    and its parent's the same way.

    For the fingerprint of ``rig``'s job (``waypoints.job_signature``), so moving a
    workpiece, or re-keying it, marks a Motion Check of it as outdated. Read
    off the data, not the scene -- a keyed channel's value as it stands is left
    out -- so scrubbing the timeline changes nothing. Only the object's own
    transform is in it, so a robot's fingerprint is not its joints' keys; but
    an object parented to another armature's bone takes in that bone's, and
    its parent bones', the same way. What drives it from elsewhere -- a
    constraint's target, a driver, what deforms the mesh it hangs from by
    vertices -- is not in it: Check Again catches that.
    """
    if obj is None or depth > 16:
        return ()
    animation, keyed = _animation(obj)
    still = _still(obj, TRANSFORM, keyed)
    placed = (
        obj.rotation_mode,
        obj.parent_type,
        obj.parent_bone,
        _rounded(_flatten(obj.matrix_parent_inverse)),
    )
    parent = obj.parent
    if obj.parent_type == "BONE" and parent is not None and parent.type == "ARMATURE":
        # Where along the bone it hangs, head to tail, where Blender has that.
        factor = getattr(obj, "parent_bone_head_tail_factor", None)
        placed += (
            _bones(parent, obj.parent_bone, rig),
            None if factor is None else round(float(factor), 6),
        )
    constraints = _constraints(obj.constraints, rig)
    above = fingerprint(parent, rig, depth + 1)
    return (called(obj, rig), animation, still, placed, constraints, above)


def may_move(obj, first, last):
    """Could a final hold need an IK switch? Never step the scene to preview it.

    Check simple transform curves directly. When placement depends on other
    evaluated data, allow the extra frame in the warning only.
    """
    from .ik import _active_containers

    while obj is not None:
        if obj.constraints or obj.rigid_body or obj.parent_type in PART_PARENTS:
            return True
        anim = obj.animation_data
        if anim is not None:
            if anim.drivers or (anim.nla_tracks and _animation(obj)[1]):
                return True
            for bag in _active_containers(anim, anim.action):
                for curve in bag:
                    if curve.data_path in TRANSFORM and _drives(curve):
                        start = curve.evaluate(first)
                        if any(curve.evaluate(f) != start for f in range(first + 1, last + 1)):
                            return True
        obj = obj.parent
    return False


def root_may_move(rig) -> bool:
    """Whether Root's pose needs evaluating on the job's frames."""
    from ..rig import builder

    root = rig.pose.bones.get(builder.ROOT_BONE)
    if root is None:
        return False
    if root.constraints or root.parent:
        return True
    anim = rig.animation_data
    if anim is None:
        return False
    # Changing scale is refused separately. A keying set can still key a
    # constant scale without making the robot move.
    paths = {root.path_from_id(channel) for channel in BONE_TRANSFORM if channel != "scale"}
    if any(d.data_path in paths and not d.mute for d in anim.drivers):
        return True
    return bool(_animation(rig, paths)[1])


class Placement:
    """Where a job's waypoints are, frame by frame, in rig space.

    Each frame of reference's pose in rig space is read for every frame asked
    for, once, by stepping the scene there with the handlers suspended, and the
    scene is put back where it was. Root affects the solver and IK goal parent,
    while waypoint poses and Motion Check stay in rig space.
    """

    def __init__(self, rig, waypoints, frames=(), scene=None):
        self.rig = rig
        self.references = {}
        for waypoint in waypoints:
            reference = reference_of(rig, waypoint)
            if reference is not None:
                # By identity: two objects linked from different libraries can
                # share a name.
                self.references[reference.as_pointer()] = reference
        self._at: dict[int, dict[int, Matrix]] = {}
        frames = sorted(set(int(f) for f in frames))
        sample_root = root_may_move(rig)
        self.roots: dict[int, np.ndarray] = {}
        self.root_path: np.ndarray | None = None
        if (self.references or sample_root) and frames:
            self._read(frames, scene or bpy.context.scene, sample_root)
        if self.roots:
            self.root_path = np.array([pose[:3] for pose in self.roots.values()])

    @cached_property
    def to_solver(self) -> dict[int, np.ndarray]:
        """Invert the job poses only after checking the sampled scales."""
        if not self.roots:
            return {}
        return {f: np.linalg.inv(self.roots[f]) for f in self._at}

    def _read(self, frames, scene, sample_root) -> None:
        from .. import handlers
        from ..solver import manager

        original, subframe = scene.frame_current, scene.frame_subframe
        try:
            with handlers.suspended():
                # The tool's acceleration at either end uses one more pose,
                # just as Motion Check does. Only Root is needed there.
                times = [frames[0] - 1, *frames, frames[-1] + 1] if sample_root else frames
                for frame in times:
                    scene.frame_set(frame)
                    if sample_root:
                        self.roots[frame] = manager.root_pose(self.rig)
                        if frame < frames[0] or frame > frames[-1]:
                            continue
                    self._at[frame] = {
                        key: in_rig(self.rig, obj) for key, obj in self.references.items()
                    }
        finally:
            scene.frame_set(original, subframe=subframe)

    @property
    def relative(self) -> bool:
        """Whether any waypoint is relative to an object."""
        return bool(self.references)

    def frame_of(self, reference, frame: int | None) -> Matrix:
        """``reference``'s pose in rig space on ``frame``: as the scene stands, for None."""
        if reference is None:
            return Matrix.Identity(4)
        at = self._at.get(int(frame)) if frame is not None else None
        if at is not None and reference.as_pointer() in at:
            return at[reference.as_pointer()].copy()
        return in_rig(self.rig, reference)

    def pose(self, waypoint, frame: int | None = None) -> Matrix:
        """Where ``waypoint`` is on ``frame``, in rig space."""
        reference = reference_of(self.rig, waypoint)
        local = local_pose(waypoint)
        if reference is None:
            return local
        return self.frame_of(reference, frame) @ local

    def moves(self, waypoint, first: int, last: int) -> bool:
        """Whether ``waypoint``'s frame of reference moves between ``first`` and ``last``."""
        reference = reference_of(self.rig, waypoint)
        if reference is None or first == last:
            return False
        start = self.frame_of(reference, first)
        for frame in range(int(first) + 1, int(last) + 1):
            other = self.frame_of(reference, frame)
            if any(
                abs(other[r][c] - start[r][c]) > TRACK_TOLERANCE
                for r in range(4)
                for c in range(4)
            ):
                return True
        return False

    def tracks(self, span) -> bool:
        """Whether the goal moves relative to Root or a waypoint's reference moves."""
        if self.roots:
            start = self.roots[span.start_frame]
            if any(np.max(np.abs(self.roots[f] - start)) > TRACK_TOLERANCE
                   for f in range(span.start_frame + 1, span.end_frame + 1)):
                return True
        return self.moves(span.start, span.start_frame, span.end_frame) or self.moves(
            span.end, span.start_frame, span.end_frame
        )
