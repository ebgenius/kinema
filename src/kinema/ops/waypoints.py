"""Teach a robot a job: record poses, put them on the timeline, generate motion.

A waypoint stores a pose and the taught joint values that identify its IK
branch. It has no time. A motion joins two waypoints and owns the timing.
Set the motion frames in the list or retime its NLA strip. Moving generated
keys alone changes playback until the next Generate. Older files with timing
on waypoints are converted by convert_saved_before_motions.

What each move type keys, and why:

*JOINT* keys the joint channels at both ends and switches live IK off for the
span. Joint-space interpolation is what a MoveJ *is*, and it is the cheapest,
most reliable way to cross a workspace.

*LINEAR* keys the IK target's transform with LINEAR interpolation and switches
live IK on. The solver then tracks the target every frame, and the tool travels
the straight line between the two taught poses. Measured on the 6-DoF fixture,
the tool stays on that line to 0.000 mm. The target's rotation turns the short
way, and a long turn gets keys along the way (see :data:`MAX_KEYED_TURN`).

A linear move also keys the joints at both ends, at the configurations they
were taught in. IK overrides those on every frame of the move; what they do is
seed it, so that the arm solves the line in the configuration it was taught in
and not in whatever a neighbouring key happens to hold. A straight line cannot
change configuration, so a linear move whose two ends were taught in different
ones is refused before anything is keyed, as a robot controller would refuse
it. Nor can it change a joint's turns: an end taught a whole turn from where
the line arrives is the same pose, and keeps the turn the line arrives with.

Both taught values are stored: the tool pose *and* the joint vector. The pose
is the portable truth -- it can be replayed on a different robot -- while the
joint vector pins the configuration, which a pose alone cannot, since a pose
has up to eight solutions and nothing else records which one was taught.

The marker Record leaves at the tool is the waypoint. Drag it, and the next
generation re-aims every move to and from it, joint moves included: the joint
vector is walked from the taught one to the marker, so it keeps its
configuration, and both are stored as Update would store them.

Generating ends with a check of the job as it plays: each move's distance from
its line, joint limits, speeds and jumps. It is kept on the rig and shown under
the waypoints; ``rig/motion_check.py`` has what is measured.
"""

from __future__ import annotations

import hashlib
import math
import uuid
from dataclasses import dataclass, replace

import bpy
import numpy as np
from bpy.props import (
    BoolProperty,
    CollectionProperty,
    EnumProperty,
    FloatProperty,
    FloatVectorProperty,
    IntProperty,
    IntVectorProperty,
    PointerProperty,
    StringProperty,
)
from bpy.types import Operator, PropertyGroup
from mathutils import Matrix

from ..rig import builder, motion_check
from ..rig.velocity import frames_along, through_slope
from ..rig.waypoints import (
    MADE_BRIDGE,
    MADE_HOLD,
    MOVE_JOINT,
    MOVE_LINEAR,
    RESOLVE,
    MotionsOverlap,
    Plan,
    WaypointError,
    blends,
    clashes,
    push_back_timed,
    spans,
)
from ..rig.waypoints import (
    plan as plan_motions,
)
from ..solver import branches, manager, numpy_backend, trajectory
from ..solver.chain import chain_from_rig, mimic_rules
from ..ui.panel import active_rig
from . import before_optimize, playback, references, strips, velocity
from . import collision as collision_ops
from .ik import action_frame, joint_channel, key_joint_value, own_fcurve_containers
from .outcome import Outcome, reported
from .pose import apply_joint_values, bone_matrices, joint_values
from .velocity import acceleration_limit_of, joint_value, limit_of

#: Empty display size, as a fraction of the robot's reach. Waypoints are read
#: at the scale of the robot, not the scene.
MARKER_SCALE = 0.08

#: The largest turn keyed as one piece of a linear move, in degrees. Blender
#: interpolates a quaternion's four channels independently and normalises the
#: result. That keeps to the shortest turn's path, but not to its pace, and the
#: pace drifts further the longer the turn. Past this, extra keys go in along
#: the way. At 30 degrees the drift is under 0.05 degrees.
MAX_KEYED_TURN = 30.0

#: How finely a linear move is followed when checking that it keeps its
#: configuration: at most this many degrees of turn, or this many metres of
#: travel, per step. Stepping by frames alone would take a short, fast move
#: in strides long enough to jump branches that playback would never jump.
WALK_TURN_STEP = 2.0
WALK_DISTANCE_STEP = 0.005
WALK_MAX_STEPS = 1000

#: Blender caps a FloatVectorProperty at 32, which is the widest joint vector a
#: waypoint can hold. Every industrial arm is far under it -- a 6-axis robot on
#: a rail and a gripper is nine -- but a large humanoid is not, and truncating
#: one silently would store a configuration that restores to the wrong pose.
MAX_STORED_DOF = 32

#: Marks an Empty as belonging to a waypoint, so a stray Empty in the scene is
#: never mistaken for one and deleting a row only deletes what Kinema made.
PROP_WAYPOINT = "kinema_waypoint"


def _tool_bone(rig) -> str:
    return builder.tool_bone_name(rig)


def ik_bone_name(rig) -> str | None:
    """This rig's usable IK goal, or None.

    Both the property *and* the bone: deleting the IK bone by hand leaves the
    property behind, and a truthy check on it alone would have the panel offer
    a linear move that the operator then refuses. Shared so the two cannot
    drift apart again.
    """
    name = rig.get(builder.PROP_IK_BONE) if rig is not None else None
    return name if name and name in rig.pose.bones else None


def _tool_matrix(rig) -> Matrix | None:
    """Where the tool is now, in the rig's own space."""
    name = _tool_bone(rig)
    bone = rig.pose.bones.get(name)
    return bone.matrix.copy() if bone is not None else None


def _flatten(matrix) -> list[float]:
    return [float(matrix[row][col]) for row in range(4) for col in range(4)]


def _unflatten(values) -> Matrix:
    return Matrix(
        [[float(values[row * 4 + col]) for col in range(4)] for row in range(4)]
    )


# --------------------------------------------------------------------------
# the stored waypoint
# --------------------------------------------------------------------------
#: What a motion's move can be, as its enum lists them.
MOVE_ITEMS = [
    (
        MOVE_JOINT,
        "Joint",
        "Interpolate the joints. Fast and always reachable, but the "
        "tool takes whatever path falls out",
    ),
    (
        MOVE_LINEAR,
        "Linear",
        "Drive the tool in a straight line. Predictable, and what a "
        "process move needs, but it can run into limits",
    ),
]

#: The shape of a rig's job: 0 for a file saved before motions, whose
#: waypoints carry a frame and a move, converted by
#: :func:`convert_saved_before_motions`.
JOB_VERSION = 1


def unique_name(rig, waypoint) -> None:
    """Give ``waypoint`` a name no other waypoint on ``rig`` has, as Blender names a copy.

    A motion's From and To are picked by name, so two waypoints of one name
    would leave one of them out of reach.
    """
    taken = {w.name for w in rig.kinema_waypoints if w.as_pointer() != waypoint.as_pointer()}
    if waypoint.name not in taken:
        return
    base, number = waypoint.name, 1
    while f"{base}.{number:03d}" in taken:
        number += 1
    waypoint.name = f"{base}.{number:03d}"


def _on_waypoint_named(self, _context) -> None:
    rig = self.id_data
    unique_name(rig, self)
    # The marker goes by the waypoint's name, in the Outliner as on the row.
    if self.marker is not None and PROP_WAYPOINT in self.marker:
        self.marker.name = f"{rig.name}.{self.name}"
        self.marker[PROP_WAYPOINT] = self.name


class KinemaWaypoint(PropertyGroup):
    """One taught pose: the tool's, and the joint configuration it was taught in."""

    name: StringProperty(
        name="Name",
        description="What this point is for: home, approach, pick, drop. One name per waypoint",
        default="waypoint",
        update=_on_waypoint_named,
    )
    #: What motions refer to this waypoint by: names change.
    uid: StringProperty(name="Id", default="")
    #: Read only to convert a file saved before motions, where the waypoint
    #: carried when the robot is there and how it arrives.
    frame: IntProperty(name="Frame (before motions)", default=1)
    move: EnumProperty(name="Move (before motions)", items=MOVE_ITEMS, default=MOVE_JOINT)
    #: Tool pose in the waypoint's frame of reference, row-major: rig space
    #: for the robot's base. The portable half: a pose can be replayed on
    #: another robot, a joint vector cannot.
    pose: FloatVectorProperty(name="Pose", size=16, default=[0.0] * 16)
    #: Taught relative to an object: where, in rig space, the joints were
    #: taught, which the pose no longer says. Zero at the base, where the pose
    #: does. See ops/references.py.
    taught: FloatVectorProperty(name="Taught At", size=16, default=[0.0] * 16)
    reference: PointerProperty(
        name="Relative To",
        type=bpy.types.Object,
        description=(
            "The object this waypoint is taught relative to: a workpiece or a "
            "fixture. It follows the object as it moves or is animated. Empty "
            "for the robot's base. Changing it keeps the waypoint where it is"
        ),
        poll=references.may_be_reference,
        update=references.on_reference_set,
    )
    #: The object ``pose`` is in, as Kinema last expressed it: what the field
    #: changed from, where there is no marker to say.
    pose_space: PointerProperty(name="Pose Space", type=bpy.types.Object)
    #: Joint vector as taught. Pins the configuration a pose cannot.
    q: FloatVectorProperty(
        name="Joints", size=MAX_STORED_DOF, default=[0.0] * MAX_STORED_DOF
    )
    dof: IntProperty(name="DoF", default=0)
    marker: PointerProperty(
        name="Marker",
        type=bpy.types.Object,
        description="The Empty showing this waypoint in the viewport",
    )


def _named(which: str):
    """A motion's start or end as a waypoint's name, for picking it in the panel."""

    def get(self) -> str:
        waypoint = waypoint_by_uid(self.id_data, getattr(self, which))
        return waypoint.name if waypoint is not None else ""

    def set_(self, value: str) -> None:
        found = next((w for w in self.id_data.kinema_waypoints if w.name == value), None)
        setattr(self, which, found.uid if found is not None else "")

    return get, set_


def _duration(self) -> int:
    return int(self.frame_end) - int(self.frame_start)


class KinemaMotion(PropertyGroup):
    """One move between two waypoints, with its own frames, as an NLA strip has."""

    name: StringProperty(name="Name", default="motion")
    #: The waypoints' uids: see :class:`KinemaWaypoint`.
    start: StringProperty(name="Start Id", default="")
    end: StringProperty(name="End Id", default="")
    start_name: StringProperty(
        name="From", description="The waypoint this motion starts at",
        get=_named("start")[0], set=_named("start")[1],
    )
    end_name: StringProperty(
        name="To", description="The waypoint this motion ends at",
        get=_named("end")[0], set=_named("end")[1],
    )
    move: EnumProperty(
        name="Move", description="How the robot moves", items=MOVE_ITEMS, default=MOVE_JOINT
    )
    frame_start: IntProperty(
        name="Start", description="The frame the robot leaves the start waypoint", default=1
    )
    frame_end: IntProperty(
        name="End", description="The frame the robot is at the end waypoint", default=25
    )
    duration: IntProperty(
        name="Frames", description="How many frames the move takes", get=_duration
    )
    blend: FloatProperty(
        name="Blend",
        description=(
            "How close Optimize Motion has to bring the tool to the end waypoint: "
            "inside this radius it cuts the corner into the next motion instead of "
            "slowing for it. 0 meets the waypoint exactly. Held to half the shorter "
            "of the two motions; none at the job's end, or before a hold or a gap"
        ),
        default=0.0, min=0.0, soft_max=0.5, unit="LENGTH",
        # Read once for the whole job, so not keyed: keyed, the job would plan
        # differently from wherever the playhead stood.
        options=set(),
    )
    stop: BoolProperty(
        name="Stop",
        description=(
            "Optimize Motion brings the tool to rest on the end waypoint, and the "
            "next motion sets off from there"
        ),
        default=False,
        options=set(),
    )
    #: The frames this motion's NLA strip was laid out at, which are the frames
    #: of the job's action it shows: how a strip moved in the NLA editor is told
    #: from the others. See ops/strips.py.
    laid_frames: IntVectorProperty(size=2, default=(0, 0), options={"HIDDEN"})
    #: The frames this motion last had in step with its strip: laid out at, or
    #: taken from the strip since. Frames of its own other than these were set
    #: in the Motions list.
    synced_frames: IntVectorProperty(size=2, default=(0, 0), options={"HIDDEN"})


def waypoint_by_uid(rig, uid: str):
    """The waypoint ``uid`` names on ``rig``, or None."""
    if not uid:
        return None
    return next((w for w in rig.kinema_waypoints if w.uid == uid), None)


def _new_uid() -> str:
    return uuid.uuid4().hex


def convert_saved_before_motions(rig) -> bool:
    """Give a rig saved before motions the motions its waypoints made. True if it did.

    Its waypoints carried a frame and a move, the move belonging to the
    waypoint arrived at (``rig/waypoints.py``). Each pair in frame order
    becomes a motion with those frames and that move, named after the waypoint
    it arrives at, so the job plays as it did and its Motion Check rows keep
    their names. Recording goes on from its last waypoint.
    """
    if rig.kinema_job_version >= JOB_VERSION or rig.library is not None:
        # Linked from a library: what is written to it isn't saved with this
        # file, so converting it would be lost, and done again, on every open.
        # See job_plan.
        return False
    # The job as it was fingerprinted, before it changes shape: whatever was
    # stored of it then -- a Motion Check, what was generated or optimized --
    # still describes it, converted.
    was = _signature_before_motions(rig)
    for waypoint in rig.kinema_waypoints:
        if not waypoint.uid:
            waypoint.uid = _new_uid()
        unique_name(rig, waypoint)
    if not len(rig.kinema_motions) and len(rig.kinema_waypoints) > 1:
        try:
            old = spans(rig.kinema_waypoints)
        except WaypointError as exc:
            # Two on one frame: no job then either. Kept, so Generate Motion can
            # say why there are no motions now.
            old = []
            rig.kinema_unconverted = str(exc)
        for span in old:
            motion = rig.kinema_motions.add()
            motion.name = span.end.name
            motion.start, motion.end = span.start.uid, span.end.uid
            motion.move = span.move
            motion.frame_start, motion.frame_end = span.start_frame, span.end_frame
    if len(rig.kinema_waypoints):
        last = max(rig.kinema_waypoints, key=lambda waypoint: int(waypoint.frame))
        rig.kinema_last_recorded = last.uid
        rig.kinema_last_recorded_frame = int(last.frame)
    rig.kinema_job_version = JOB_VERSION
    now = job_signature(rig)
    for stored in ("kinema_motion_check_job", "kinema_generated_job", "kinema_optimized_job"):
        if getattr(rig, stored) == was:
            setattr(rig, stored, now)
    return True


def convert_all() -> None:
    """Convert each rig in the file saved before motions (:func:`convert_saved_before_motions`)."""
    for obj in bpy.data.objects:
        if builder.is_kinema_rig(obj) and hasattr(obj, "kinema_job_version"):
            convert_saved_before_motions(obj)


def job_plan(rig):
    """The rig's job, as ``rig/waypoints.plan`` lays out its motions.

    Converts a rig saved before motions first, so it is for operators, never
    for a panel's draw. One linked from a library isn't converted, since what
    is written to it isn't saved with the file, so its job is read from its
    waypoints' frames and moves, as it was saved.
    """
    notes = prepare_job(rig)
    if rig.kinema_job_version < JOB_VERSION:
        return Plan(spans=spans(rig.kinema_waypoints), notes=[])
    if len(rig.kinema_motions) and rig.kinema_unconverted and rig.library is None:
        # Motions made since say more than why the old job made none. Written
        # only then, and not to a rig linked from a library, where it isn't kept.
        rig.kinema_unconverted = ""
    if not len(rig.kinema_motions) and rig.kinema_unconverted:
        raise WaypointError(
            f"This job, saved before motions, couldn't be made into motions: "
            f"{rig.kinema_unconverted}. Add its motions in the Motions list"
        )
    # A motion's strip moved or scaled in the NLA editor retimes it. The job is
    # planned at the new frames, and the operator writes them once nothing will
    # refuse it: a cancelled operator leaves no undo step to take them back.
    retimed, retimes = strips.catch_up(rig)
    motions = list(rig.kinema_motions)
    for motion, frames, _ in retimes:
        motions[motions.index(motion)] = strips.Retimed(motion, frames)
    try:
        job = plan_motions(motions, rig.kinema_waypoints)
    except WaypointError as exc:
        if not retimes:
            raise
        moved = ", ".join(f"'{m.name}' to {a}-{b}" for m, (a, b), _ in retimes)
        raise type(exc)(f"{exc}, with {moved} as its NLA strip was moved") from exc
    job.notes[:0] = notes + retimed
    return replace(job, retimes=retimes)


def prepare_job(rig) -> list[str]:
    """Catch ``rig``'s waypoints up before its job is planned, as every operator
    that plans one does: a rig saved before motions converted, and each
    waypoint's frame of reference caught up with where its marker is parented.
    Returns a note for each caught up; raises :class:`WaypointError` for a
    marker no operator can place (:func:`refusal`)."""
    convert_saved_before_motions(rig)
    for waypoint in rig.kinema_waypoints:
        refused = refusal(rig, waypoint)
        if refused is not None:
            raise WaypointError(refused)
    notes = []
    if rig.kinema_job_version >= JOB_VERSION and rig.library is None:
        # A marker parented elsewhere by hand moved its waypoint's frame of
        # reference, and a deleted object took its waypoints' with it: their
        # fields and stored records catch up here.
        for waypoint in rig.kinema_waypoints:
            note = references.sync(rig, waypoint)
            if note:
                notes.append(note)
    return notes


def refusal(rig, waypoint) -> str | None:
    """Why no operator can place ``waypoint`` as its marker is parented, or None.

    Parented to what the robot carries, the tool would chase its own tail;
    parented to a bone or vertices of another object, its numbers are in a
    space a frame of reference, an object, doesn't have.
    """
    held = references.carried(rig, waypoint)
    if held is not None:
        if held == rig:
            where = f"the robot's bone '{waypoint.marker.parent_bone}'"
        else:
            where = f"'{held.name}', which the robot carries"
        return (
            f"'{waypoint.name}': its marker is parented to {where}, so the tool would "
            f"chase its own tail. Parent it to something else, or back to the robot"
        )
    # A marker whose parent was cleared by hand goes back to the base when it is
    # caught up (references.sync), so the object it was on no longer matters.
    marker = waypoint.marker
    cleared = marker is not None and marker.parent is None
    reference = references.reference_of(rig, waypoint)
    # The scene the operator runs in is the one the job is played in (place_job).
    scene = bpy.context.scene
    if reference is not None and not cleared and scene not in reference.users_scene:
        return (
            f"'{waypoint.name}': it is relative to '{reference.name}', which isn't in "
            f"the scene '{scene.name}', so the job can't follow it there. Link "
            f"'{reference.name}' into it, or choose another object"
        )
    part = references.on_a_part(rig, waypoint)
    if part is not None:
        if waypoint.marker.parent_type == "BONE":
            where, there = f"the bone '{waypoint.marker.parent_bone}' of", "the bone"
        else:
            where, there = "vertices of", "them"
        return (
            f"'{waypoint.name}': its marker is parented to {where} '{part.name}', and "
            f"a waypoint is relative to an object, not a part of one. Parent it to "
            f"'{part.name}' itself, or to an Empty parented to {there}"
        )
    return None


class KinemaWaypointOperator(Operator):
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        return active_rig(context) is not None


# --------------------------------------------------------------------------
# teaching
# --------------------------------------------------------------------------
def _marker_size(rig) -> float:
    """Scaled to the robot, so a KR120's markers are not the size of a UR's."""
    extent = max(rig.dimensions) if any(rig.dimensions) else 1.0
    return max(extent * MARKER_SCALE, 0.01)


def _make_marker(rig, waypoint, matrix: Matrix, reference=None):
    """An Empty at the taught pose, parented to the waypoint's frame of reference:
    the rig, so it travels with it, or the object it is taught relative to.
    ``matrix`` is the pose in that frame.

    An Empty rather than panel-only data because issue #3 asks for waypoints
    taken from scene features -- snapped to a vertex on the part being welded,
    say. That only works if there is something in the viewport to snap.
    """
    empty = bpy.data.objects.new(f"{rig.name}.{waypoint.name}", None)
    empty.empty_display_type = "ARROWS"
    empty.empty_display_size = _marker_size(rig)
    empty[PROP_WAYPOINT] = waypoint.name
    collection = rig.users_collection[0] if rig.users_collection else None
    (collection or bpy.context.scene.collection).objects.link(empty)
    empty.parent = reference if reference is not None else rig
    empty.matrix_parent_inverse = Matrix.Identity(4)
    empty.matrix_basis = matrix
    return empty


def pose_of(waypoint, placement=None, frame: int | None = None) -> Matrix:
    """Where this waypoint *is*, in rig space, which is its marker if it still has one.

    On ``frame`` as ``placement`` read it, for one taught relative to an
    object; as the scene stands without them. See ops/references.py.

    The marker is not a read-out. Recording one is what makes "snap it to a
    feature on the part" possible at all -- issue #3's actual request -- and
    that is only true if moving it moves the waypoint. So the Empty's own
    transform wins over the pose stored at teaching time, and dragging it in
    the viewport re-aims every move to and from it: see :func:`follow_markers`.

    Its ``matrix_basis`` *is* the pose in its frame -- rig space, at the base:
    the marker is parented with an identity parent inverse, exactly so these
    two are the same number and no conversion can drift between them.
    """
    if placement is not None:
        return placement.pose(waypoint, frame)
    rig = waypoint.id_data
    reference = references.reference_of(rig, waypoint)
    return references.in_rig(rig, reference) @ references.local_pose(waypoint)


def marker_has_moved(waypoint, tolerance: float = 1e-6) -> bool:
    """True if the marker no longer agrees with the pose stored for it.

    The stored joint vector was taught at that pose, so it is stale too until
    :func:`follow_markers` walks it to the marker and the pose is stored again.
    """
    marker = waypoint.marker
    if marker is None or marker.parent is None:
        return False
    stored = _unflatten(waypoint.pose)
    current = references.local_pose(waypoint)
    return any(
        abs(current[row][col] - stored[row][col]) > tolerance
        for row in range(4)
        for col in range(4)
    )


def _record(rig, waypoint, reference=None, values=None) -> str | None:
    """Store the rig's current pose and configuration. Returns an error, or None.

    Relative to ``reference`` where given: the pose in its space, and where the
    joints were taught in rig space. At ``values``, a joint vector, where given:
    the pose the tool would have there, with the rig left where it stands.
    """
    matrix = _tool_matrix(rig)
    if matrix is None:
        return "This rig has no tool bone; create one first"

    if values is None:
        values = joint_values(rig)
    else:
        values = [float(v) for v in values]
        matrix = Matrix(bone_matrices(rig, values)[_tool_bone(rig)].tolist())
    if len(values) > MAX_STORED_DOF:
        # Refused rather than truncated: a partly stored configuration would
        # restore to a pose the robot was never taught.
        return (
            f"This rig has {len(values)} joints; waypoints can store at most "
            f"{MAX_STORED_DOF}"
        )

    if reference is None:
        waypoint.pose = _flatten(matrix)
        waypoint.taught = [0.0] * 16
    else:
        try:
            into = references.in_rig(rig, reference).inverted()
        except ValueError:
            return f"'{reference.name}' is scaled to nothing, so nothing can be relative to it"
        waypoint.pose = _flatten(into @ matrix)
        waypoint.taught = _flatten(matrix)
    references.settle(waypoint, reference)
    waypoint.dof = len(values)
    waypoint.q = list(values) + [0.0] * (MAX_STORED_DOF - len(values))
    return None


def _record_refusal(rig, waypoint):
    """Check the selected marker and its frame before converting a legacy job."""
    if waypoint is None:
        return None
    refused = refusal(rig, waypoint)
    if refused is not None:
        return refused
    # Sync returns a marker whose parent was cleared to the robot's base.
    if waypoint.marker is not None and waypoint.marker.parent is None:
        return None
    reference = references.reference_of(rig, waypoint)
    if reference is not None:
        try:
            references.in_rig(rig, reference).inverted()
        except ValueError:
            return f"'{reference.name}' is scaled to nothing, so nothing can be relative to it"
    return None


class KINEMA_OT_add_waypoint(KinemaWaypointOperator):
    bl_idname = "kinema.add_waypoint"
    bl_label = "Record Waypoint"
    bl_description = (
        "Record the robot's current pose as a waypoint, storing both the tool "
        "pose and the joint configuration. On a frame after the last waypoint "
        "recorded, also add a joint motion from it to this one, ending here"
    )

    name: StringProperty(name="Name", default="", options={"SKIP_SAVE"})
    motion: BoolProperty(
        name="Add Motion",
        description=(
            "Also add a motion from the last waypoint recorded, ending on this "
            "frame, when this frame is after the one that was recorded on"
        ),
        default=True,
        options={"SKIP_SAVE"},
    )

    def execute(self, context: bpy.types.Context) -> set[str]:
        rig = active_rig(context)
        if not builder.joint_bones(rig):
            self.report({"ERROR"}, "This rig has no joints to record")
            return {"CANCELLED"}

        context.view_layer.update()
        # Taught relative to what the highlighted waypoint is: a job taught on
        # a workpiece stays on it, one point after another.
        highlighted = _waypoint_at(rig, -1)
        refused = _record_refusal(rig, highlighted)
        if refused is not None:
            self.report({"ERROR"}, refused)
            return {"CANCELLED"}
        convert_saved_before_motions(rig)
        first = rig.kinema_last_recorded_frame
        if self.motion and rig.kinema_last_recorded:
            first = strips.recorded_frame(rig, strips.catch_up(rig)[1])
        if highlighted is not None and rig.library is None:
            # Its marker parented or cleared by hand since: what it is now.
            references.sync(rig, highlighted)
        reference = (
            references.reference_of(rig, highlighted) if highlighted is not None else None
        )
        waypoint, error = new_waypoint(rig, self.name, reference)
        if error is not None:
            self.report({"ERROR"}, error)
            return {"CANCELLED"}
        frame = context.scene.frame_current
        previous = waypoint_by_uid(rig, rig.kinema_last_recorded)
        message = f"Recorded '{waypoint.name}'"
        if reference is not None:
            message += f" relative to '{reference.name}'"
        if self.motion and previous is not None and frame > first:
            # Joint by default: it is the move that always works. Linear is a
            # deliberate choice about a tool path, so it should be one.
            motion = new_motion(rig, previous, waypoint, first, frame)
            message += (
                f", with a motion from '{previous.name}' over frames "
                f"{motion.frame_start}-{frame}"
            )
        rig.kinema_last_recorded, rig.kinema_last_recorded_frame = waypoint.uid, frame
        self.report({"INFO"}, message)
        return {"FINISHED"}


class KINEMA_OT_update_waypoint(KinemaWaypointOperator):
    bl_idname = "kinema.update_waypoint"
    bl_label = "Update Waypoint"
    bl_description = "Re-record this waypoint from the robot's current pose"

    index: IntProperty(name="Index", default=-1, options={"SKIP_SAVE"})

    def execute(self, context: bpy.types.Context) -> set[str]:
        rig = active_rig(context)
        waypoint = _waypoint_at(rig, self.index)
        if waypoint is None:
            self.report({"ERROR"}, "No waypoint to update")
            return {"CANCELLED"}

        context.view_layer.update()
        refused = _record_refusal(rig, waypoint)
        if refused is not None:
            self.report({"ERROR"}, refused)
            return {"CANCELLED"}
        convert_saved_before_motions(rig)
        references.sync(rig, waypoint)
        reference = references.reference_of(rig, waypoint)
        error = _record(rig, waypoint, reference)
        if error is not None:
            self.report({"ERROR"}, error)
            return {"CANCELLED"}
        references.place_marker(rig, waypoint, reference, _unflatten(waypoint.pose))
        self.report({"INFO"}, f"'{waypoint.name}' updated from the current pose")
        return {"FINISHED"}


class KINEMA_OT_goto_waypoint(KinemaWaypointOperator):
    bl_idname = "kinema.goto_waypoint"
    bl_label = "Go To Waypoint"
    bl_description = (
        "Jump to the first frame the job is at this waypoint and restore the "
        "exact configuration it was taught in, rather than whichever solution "
        "the solver picks today"
    )

    index: IntProperty(name="Index", default=-1, options={"SKIP_SAVE"})

    def execute(self, context: bpy.types.Context) -> set[str]:
        rig = active_rig(context)
        convert_saved_before_motions(rig)
        waypoint = _waypoint_at(rig, self.index)
        if waypoint is None:
            self.report({"ERROR"}, "No waypoint to go to")
            return {"CANCELLED"}
        refused = refusal(rig, waypoint)
        if refused is not None:
            self.report({"ERROR"}, refused)
            return {"CANCELLED"}
        # A marker parented by hand, or an object deleted, caught up first: where
        # the waypoint is comes from its frame of reference.
        lost = references.sync(rig, waypoint) if rig.library is None else None

        # Use the first visit. A linked rig saved before motions still carries
        # its timing on the waypoints, as in job_plan.
        frames = [
            int(frame)
            for motion in rig.kinema_motions
            for uid, frame in ((motion.start, motion.frame_start), (motion.end, motion.frame_end))
            if uid == waypoint.uid
        ]
        if frames:
            context.scene.frame_set(min(frames))
        elif rig.kinema_job_version < JOB_VERSION:
            context.scene.frame_set(waypoint.frame)
        # The stored joint vector, not the pose: a pose has up to eight
        # solutions and re-solving would be free to pick a different one. On
        # an object that has moved since, walked there from it.
        context.view_layer.update()
        values = list(waypoint.q)
        here, taught = pose_of(waypoint), references.taught_pose(waypoint)
        if references.reference_of(rig, waypoint) is not None and _differs(here, taught):
            walked = _walk_here(rig, waypoint, taught, here)
            if walked is None:
                self.report(
                    {"WARNING"},
                    f"The robot can't reach '{waypoint.name}' where its object is now "
                    f"from the configuration it was taught in; shown as taught",
                )
                # The goal with the joints, so live IK leaves them as taught.
                here = taught
            else:
                values = walked
        apply_joint_values(rig, values[: waypoint.dof])
        # And put the goal where the tool now is, so live IK does not
        # immediately drag the arm back off the configuration just restored.
        ik_name = rig.get(builder.PROP_IK_BONE)
        context.view_layer.update()
        if ik_name and ik_name in rig.pose.bones:
            rig.pose.bones[ik_name].matrix = here
        context.view_layer.update()
        frame = context.scene.frame_current
        if lost:
            self.report({"WARNING"}, f"At '{waypoint.name}', frame {frame}. {lost}")
        else:
            self.report({"INFO"}, f"At '{waypoint.name}', frame {frame}")
        return {"FINISHED"}


class KINEMA_OT_remove_waypoint(KinemaWaypointOperator):
    bl_idname = "kinema.remove_waypoint"
    bl_label = "Remove Waypoint"
    bl_description = "Delete this waypoint, its marker, and the motions to and from it"

    index: IntProperty(name="Index", default=-1, options={"SKIP_SAVE"})

    def execute(self, context: bpy.types.Context) -> set[str]:
        rig = active_rig(context)
        convert_saved_before_motions(rig)
        index = self.index if self.index >= 0 else rig.kinema_active_waypoint
        if not 0 <= index < len(rig.kinema_waypoints):
            self.report({"ERROR"}, "No waypoint to remove")
            return {"CANCELLED"}

        return reported(self, delete_waypoint(rig, index))


def new_waypoint(rig, name: str = "", reference=None, values=None):
    """A waypoint on ``rig`` where its tool is -- or would be at ``values``, a joint
    vector, the rig left where it stands -- relative to ``reference``, an object, or
    the robot's base; with its marker. Returns it and None, or None and why not."""
    waypoint = rig.kinema_waypoints.add()
    waypoint.uid = _new_uid()
    waypoint.name = name or f"point{len(rig.kinema_waypoints)}"
    error = _record(rig, waypoint, reference, values)
    if error is not None:
        rig.kinema_waypoints.remove(len(rig.kinema_waypoints) - 1)
        return None, error
    waypoint.marker = _make_marker(rig, waypoint, _unflatten(waypoint.pose), reference)
    rig.kinema_active_waypoint = len(rig.kinema_waypoints) - 1
    from . import ik as ik_ops

    # Only recording the live pose acknowledges an Auto Configuration switch.
    # Importing FK samples can leave the arm in a different configuration.
    if values is None:
        ik_ops.forget_switch(rig)
    return waypoint, None


def delete_waypoint(rig, index: int) -> Outcome:
    """Remove ``rig``'s waypoint at ``index``, its marker, and the motions to and from it."""
    waypoint = rig.kinema_waypoints[index]
    name = waypoint.name
    # The row owns its marker, the way an attachment row owns its copy.
    marker = waypoint.marker
    if marker is not None and PROP_WAYPOINT in marker:
        bpy.data.objects.remove(marker, do_unlink=True)
    uid = waypoint.uid
    gone = [
        i for i, motion in enumerate(rig.kinema_motions) if uid in (motion.start, motion.end)
    ]
    for i in reversed(gone):
        rig.kinema_motions.remove(i)
    left = len(rig.kinema_motions) - 1
    rig.kinema_active_motion = max(0, min(rig.kinema_active_motion, left))
    if rig.kinema_last_recorded == uid:
        # Recording goes on from where the job now ends, or from nothing.
        last = max(rig.kinema_motions, key=lambda m: int(m.frame_end), default=None)
        rig.kinema_last_recorded = last.end if last is not None else ""
        rig.kinema_last_recorded_frame = int(last.frame_end) if last is not None else 0
    rig.kinema_waypoints.remove(index)
    # max(0, ...): removing the last row leaves an empty list, and the
    # index would otherwise go to -1 and rely on the property's own min to
    # catch it.
    rig.kinema_active_waypoint = max(0, min(index, len(rig.kinema_waypoints) - 1))
    said = ""
    if gone:
        said = f", and {len(gone)} motion{'s' if len(gone) != 1 else ''} to and from it"
    return Outcome(True, "INFO", f"Removed '{name}'{said}")


def new_motion(
    rig, start, end, frame_start: int, frame_end: int, move: str = MOVE_JOINT, name: str = "",
    blend: float | None = None, stop: bool = False,
):
    """A motion on ``rig`` from waypoint ``start`` to ``end`` over those frames, named
    ``name`` or after the waypoint it ends at; made the active one. Its blend
    radius is ``blend``, or the preferences' Blend Radius."""
    motion = rig.kinema_motions.add()
    motion.name = name or end.name
    motion.start, motion.end = start.uid, end.uid
    motion.move = move
    motion.blend = default_blend() if blend is None else max(float(blend), 0.0)
    motion.stop = bool(stop)
    motion.frame_start, motion.frame_end = int(frame_start), int(frame_end)
    rig.kinema_active_motion = len(rig.kinema_motions) - 1
    rig.kinema_unconverted = ""
    return motion


def default_blend() -> float:
    """The blend radius a new motion starts with: the preferences', or 0."""
    from ..prefs import get_prefs

    preferences = get_prefs()
    return max(float(getattr(preferences, "blend_radius", 0.0) or 0.0), 0.0)


def delete_motion(rig, index: int) -> Outcome:
    """Remove ``rig``'s motion at ``index``. Its waypoints stay."""
    name = rig.kinema_motions[index].name
    rig.kinema_motions.remove(index)
    rig.kinema_active_motion = max(0, min(index, len(rig.kinema_motions) - 1))
    return Outcome(True, "INFO", f"Removed '{name}'")


class KINEMA_OT_add_motion(KinemaWaypointOperator):
    bl_idname = "kinema.add_motion"
    bl_label = "Add Motion"
    bl_description = (
        "Add a joint motion after the last one, from where it ends to the "
        "highlighted waypoint, a second long. With no motion yet, from the "
        "highlighted waypoint to the next one, from the current frame"
    )

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        rig = active_rig(context)
        return rig is not None and len(rig.kinema_waypoints) > 1

    def execute(self, context: bpy.types.Context) -> set[str]:
        rig = active_rig(context)
        convert_saved_before_motions(rig)
        target = _waypoint_at(rig, -1) or rig.kinema_waypoints[-1]
        last = max(rig.kinema_motions, key=lambda m: int(m.frame_end), default=None)
        start = waypoint_by_uid(rig, last.end) if last is not None else None
        if last is not None and start is None:
            self.report(
                {"ERROR"},
                f"'{last.name}', the last motion, ends at a waypoint that no longer "
                f"exists: point it at one, or remove it, then Add",
            )
            return {"CANCELLED"}
        if start is None:
            # Nothing to go on from: the highlighted waypoint to the one after it.
            if len(rig.kinema_waypoints) < 2:
                self.report({"ERROR"}, "A motion goes between two waypoints: record another")
                return {"CANCELLED"}
            start = target
            index = list(rig.kinema_waypoints).index(target)
            target = rig.kinema_waypoints[(index + 1) % len(rig.kinema_waypoints)]
        first = int(last.frame_end) if last is not None else context.scene.frame_current
        motion = new_motion(
            rig, start, target, first, first + max(1, round(scene_fps(context.scene)))
        )
        self.report(
            {"INFO"},
            f"Added '{motion.name}', '{start.name}' to '{target.name}' over frames "
            f"{motion.frame_start}-{motion.frame_end}",
        )
        return {"FINISHED"}


class KINEMA_OT_remove_motion(KinemaWaypointOperator):
    bl_idname = "kinema.remove_motion"
    bl_label = "Remove Motion"
    bl_description = "Delete this motion. Its waypoints stay"

    index: IntProperty(name="Index", default=-1, options={"SKIP_SAVE"})

    def execute(self, context: bpy.types.Context) -> set[str]:
        rig = active_rig(context)
        convert_saved_before_motions(rig)
        index = self.index if self.index >= 0 else rig.kinema_active_motion
        if not 0 <= index < len(rig.kinema_motions):
            self.report({"ERROR"}, "No motion to remove")
            return {"CANCELLED"}
        return reported(self, delete_motion(rig, index))


def _waypoint_at(rig, index: int):
    if index < 0:
        index = rig.kinema_active_waypoint
    if 0 <= index < len(rig.kinema_waypoints):
        return rig.kinema_waypoints[index]
    return None


# --------------------------------------------------------------------------
# resolving overlaps
# --------------------------------------------------------------------------
def _as_played(rig) -> tuple[list, list]:
    """The rig's motions, with any retimed in the NLA editor standing in at the
    frames their strips play, and those retimes (``strips.catch_up``). Nothing
    is written."""
    motions = list(rig.kinema_motions)
    _, retimes = strips.catch_up(rig)
    for motion, frames, _ in retimes:
        motions[motions.index(motion)] = strips.Retimed(motion, frames)
    return motions, retimes


def job_clashes(rig) -> list[tuple]:
    """``(earlier, later)`` for each motion the job is refused for by its frames
    (``rig/waypoints.clashes``), at the frames it plays. Read only: for the panel,
    which looks at the strips only where one can retime a motion."""
    if len(getattr(rig, "kinema_motions", ())) < 2:
        return []
    if strips.may_retime(rig):
        return clashes(_as_played(rig)[0])
    return clashes(rig.kinema_motions)


def clash_text(before, motion) -> str:
    """One clash, as the panel names it."""
    if int(motion.frame_start) < int(before.frame_end):
        return f"'{before.name}' and '{motion.name}' overlap"
    return f"'{motion.name}' leaves no frames to move in after '{before.name}'"


def _unwrapped(motion):
    return getattr(motion, "_motion", motion)


def _joint_move_sizer(rig, fps: float):
    """``frames(start, end)``: how many frames a joint move from one set of joint
    values to another takes, with no joint over its speed or acceleration limit
    as the Motion Check measures them, eased to a stop at each end as Generate
    Motion keys it;
    and the names of the joints that jump on the way, which no number of frames
    smooths out. A joint with no speed limit is kept under what the check calls
    a jump.

    Mimic joints are followed along the move by the value their drivers give
    them (``solver/chain.mimic_rules``): by their multipliers and offsets, held
    to their limits, and reading a wrapped turn where their drivers do -- so one
    held at a limit part-way counts as fast as it goes before it stops. Every
    joint is found by its bone, so an external axis named as a renamed joint
    once was doesn't stand in for it."""
    joints = check_joints(rig)
    at = {pb.name: i for i, pb in enumerate(builder.joint_bones(rig))}
    steps_to = mimic_rules(rig)
    rules = []  # For each moving bone: the keyed joint it reads, and the steps.
    for pose_bone in builder.moving_bones(rig):
        if pose_bone.name in at:
            rules.append((at[pose_bone.name], ()))
        else:
            root, steps = steps_to(pose_bone.bone)
            rules.append((at.get(root), steps))
    speeds = [
        joint.velocity
        or (motion_check.JUMP_PRISMATIC if joint.prismatic else motion_check.JUMP_REVOLUTE) * fps
        for joint in joints
    ]
    accelerations = [joint.acceleration for joint in joints]
    def follower(steps):
        if not steps:
            return None
        last = steps[-1]

        def follow(value: float) -> float:
            for step in steps:
                value = step(value)
            if _turns_in_range(last):
                # Held around the circle, it can read a whole turn from where
                # it stands: the turn that puts it in its range is the one shown.
                middle = 0.5 * (last.lower + last.upper)
                value -= 2.0 * math.pi * round((value - middle) / (2.0 * math.pi))
            return value

        return follow

    follows = [follower(steps) for _, steps in rules]
    most = [math.prod(abs(step.multiplier) for step in steps) for _, steps in rules]

    def frames(start, end) -> tuple[int, list[str]]:
        paths = [
            None if index is None or index >= min(len(start), len(end))
            else (float(start[index]), float(end[index]), follow, fastest)
            for (index, _), follow, fastest in zip(rules, follows, most, strict=True)
        ]
        found, jumped = frames_along(paths, speeds, accelerations, fps)
        return found, [joints[i].name for i in jumped]

    return frames


def _turns_in_range(step) -> bool:
    """Whether a mimic step is a turn held to a range of less than a whole one."""
    return (
        step.is_revolute
        and math.isfinite(step.lower)
        and math.isfinite(step.upper)
        and step.upper - step.lower < 2.0 * math.pi
    )


def _joint_move_frames(rig, fps: float):
    """How many frames a joint move between two waypoints takes, by their uids,
    from the joint values each was taught at (see :func:`_joint_move_sizer`)."""
    sizer = _joint_move_sizer(rig, fps)

    def frames(start_uid: str, end_uid: str) -> int:
        start, end = waypoint_by_uid(rig, start_uid), waypoint_by_uid(rig, end_uid)
        if start is None or end is None:
            return 1  # The job is refused for it, with why.
        dof = min(int(start.dof), int(end.dof))
        return sizer(list(start.q)[:dof], list(end.q)[:dof])[0]

    return frames


@dataclass(frozen=True)
class Keyed:
    """What Generate Motion keys a job from, once nothing refuses it: where its
    waypoints are on each frame (``placement``), the waypoints whose markers
    moved and the joint values found there (``followed``), the linear moves'
    turns and limits (see :func:`settle_configurations`), and the joint values
    at each waypoint and visit (``changed``: see :func:`values_at`)."""

    placement: object
    followed: list
    turned: list
    limited: list
    changed: dict


def keyed_job(context, rig, plan) -> tuple[Keyed | None, Outcome | None]:
    """What Generate Motion keys ``plan`` from, and None; or None, and why it
    refuses the job. Writes nothing: Resolve Overlaps asks the same before it
    moves anything, so it never moves a job Generate would refuse."""
    # Where every waypoint is on every frame of the job, for those taught
    # relative to an object that moves: see ops/references.py.
    placement = place_job(context, rig, plan)
    if problem := sampled_scale_problem(placement):
        return None, Outcome(False, "ERROR", problem)

    needs_ik = any(keyed_as(span, placement) == MOVE_LINEAR for span in plan)
    ik_name = ik_bone_name(rig)
    if needs_ik and ik_name is None:
        moving = [
            span.label
            for span in plan
            if span.move != MOVE_LINEAR and needs_tracking(span, placement)
        ]
        if moving:
            names = ", ".join(f"'{name}'" for name in moving)
            if placement.roots:
                return None, Outcome(
                    False, "ERROR", f"{names}: holding the tool while Root or a workpiece "
                    "moves needs an IK target; add one",
                )
            return None, Outcome(
                False,
                "ERROR",
                f"{names}: held on an object that moves, which the tool can only "
                f"follow with an IK target; add one",
            )
        return None, Outcome(
            False,
            "ERROR",
            "Linear moves need an IK target; add one, or set those motions to Joint",
        )
    # The marker is the waypoint: one dragged since teaching takes every
    # move to and from it along, and one relative to an object goes where
    # the object is on each frame the job is there. Its joints are found
    # there before anything is checked or written, and the checks below see
    # them.
    unreachable, followed, visits = follow_markers(rig, plan, placement)
    if unreachable:
        names = ", ".join(f"'{name}'" for name in unreachable)
        return None, Outcome(
            False,
            "ERROR",
            f"{names}: the robot can't follow the marker there from the "
            f"configuration it was taught in. Move the marker back, or pose "
            f"the robot there and press Update",
        )
    changed = {waypoint.as_pointer(): values for waypoint, values in followed}
    changed.update(visits)
    refused, turned, shared, limited, changed = (
        settle_configurations(rig, plan, changed, placement)
        if needs_ik
        else ([], [], [], [], changed)
    )
    if shared:
        names = ", ".join(f"'{name}'" for name in shared)
        return None, Outcome(
            False,
            "ERROR",
            f"{names}: linear moves arrive there a whole turn apart, and a "
            f"waypoint keeps one turn for every move that uses it. Teach a "
            f"waypoint for each, or make one of the moves a joint move",
        )
    if refused:
        names = ", ".join(f"'{name}'" for name in refused)
        return None, Outcome(
            False,
            "ERROR",
            f"{names}: taught in a different configuration from the waypoint "
            f"before, and a linear move can't change configuration. Make it a "
            f"joint move, or re-teach one of the two",
        )
    return Keyed(placement, followed, turned, limited, changed), None


#: How many times Resolve Overlaps sizes its joint moves again from the values
#: Generate Motion would key at the frames found, before it gives up. Only a
#: waypoint on an object that moves meets the job elsewhere at other frames;
#: the rest settle on the second round.
SIZING_ROUNDS = 8


class _Refused(Exception):
    """Why Resolve Overlaps moves nothing, from inside its timing."""


class KINEMA_OT_resolve_overlaps(KinemaWaypointOperator):
    bl_idname = "kinema.resolve_overlaps"
    bl_label = RESOLVE
    bl_description = (
        "Move each motion that starts before the one ahead of it ends later, with "
        "every motion after it, so they run one after another, each as long as it "
        "was. Where one starts at another waypoint, leave frames for a joint move "
        "across, as many as its joints' speed and acceleration limits need"
    )

    def execute(self, context: bpy.types.Context) -> set[str]:
        return reported(self, resolve_overlaps(context, active_rig(context)))


def resolve_overlaps(context, rig) -> Outcome:
    """Push later motions back until none overlap: what Resolve Overlaps does
    (``rig/waypoints.push_back``). Motions retimed in the NLA editor are taken at
    their strips' frames first, as Generate Motion takes them.

    Each joint move across is sized from the joint values Generate Motion would
    key at its ends (:func:`keyed_job`), found at the frames the push gives
    and sized again until they agree (``rig/waypoints.push_back_timed``): a
    marker dragged since teaching, or a waypoint on an object, keys other values
    than those taught. Nothing changes
    where none overlap, or where the job would still be refused."""
    if rig.library is not None:
        return Outcome(
            False, "ERROR",
            "This robot is linked from a library: its motions can only be changed "
            "in the file it comes from",
        )
    try:
        prepare_job(rig)  # As Generate Motion starts, so it sees what Generate does.
    except WaypointError as exc:
        return Outcome(False, "ERROR", f"{exc}. Nothing was moved")
    motions, retimes = _as_played(rig)
    fps = scene_fps(context.scene)
    sizer, taught = _joint_move_sizer(rig, fps), _joint_move_frames(rig, fps)
    at = {id(motion): i for i, motion in enumerate(motions)}

    def planned(pushed):
        laid = list(motions)
        for motion, frames in pushed.moved:
            laid[at[id(motion)]] = strips.Retimed(_unwrapped(motion), frames)
        return plan_motions(laid, rig.kinema_waypoints)

    def as_generated(job):
        """The values Generate keys on ``job``; refused wherever Generate
        refuses it, for the same reason (:func:`keyed_job`)."""
        keyed, failed = keyed_job(context, rig, job.spans)
        if keyed is None:
            raise _Refused(f"Generate Motion would refuse the job: {failed.message}")
        return keyed.changed

    jumping = {}  # By the motion a joint move leads into: joints that jump on it.

    def measure(pushed) -> dict:
        """What each joint move across needs, from the values Generate keys."""
        job = planned(pushed)
        changed = as_generated(job)
        across = {(span.start_frame, span.end_frame): span for span in job.spans}
        needed = {}
        jumping.clear()
        for _, motion, (first, last) in pushed.joint_moves:
            span = across[(first, last)]  # plan() lays the joint move there.
            needed[id(motion)], jumping[id(motion)] = sizer(
                values_at(rig, span.start, first, changed)[: span.start.dof],
                values_at(rig, span.end, last, changed)[: span.end.dof],
            )
        return needed

    try:
        pushed = push_back_timed(
            motions, lambda before, motion: taught(before.end, motion.start), measure,
            SIZING_ROUNDS,
        )
        if pushed is None:
            raise _Refused(
                "The joint moves across couldn't be timed: a waypoint on an object "
                "that moves is met somewhere else at each try"
            )
        if not pushed.moved:
            return Outcome(False, "INFO", "No motions overlap")
        # Measured already where a joint move was timed, but not where none was.
        as_generated(planned(pushed))
    except (WaypointError, _Refused) as exc:
        return Outcome(False, "ERROR", f"{exc}. Nothing was moved")
    last_frame = bpy.types.Scene.bl_rna.properties["frame_current"].hard_max - 1
    for motion, (first, last) in pushed.moved:
        if last > last_frame:
            return Outcome(
                False, "ERROR",
                f"'{_unwrapped(motion).name}' would be moved to frames {first}-{last}, "
                f"past {last_frame}, the last frame a motion can end on. Nothing "
                f"was moved",
            )
    strips.retime(rig, retimes)
    for motion, (first, last) in pushed.moved:
        motion = _unwrapped(motion)
        motion.frame_start, motion.frame_end = first, last
    message = "Moved " + ", ".join(
        f"'{_unwrapped(motion).name}' to frames {first}-{last}"
        for motion, (first, last) in pushed.moved
    )
    level = "INFO"
    for before, motion, (first, last) in pushed.joint_moves:
        start, end = waypoint_by_uid(rig, before.end), waypoint_by_uid(rig, motion.start)
        message += (
            f". The joint move from '{start.name}' to '{end.name}' takes frames "
            f"{first}-{last}, as few as keep its joints within their speed and "
            f"acceleration limits, eased to a stop at each end"
        )
        jumped = jumping.get(id(motion))
        if jumped:
            level = "WARNING"
            names = ", ".join(f"'{name}'" for name in jumped)
            verb = "jumps" if len(jumped) == 1 else "jump"
            message += (
                f"; {names} {verb} on the way, where a mimic's driver flips it over, "
                f"which no number of frames smooths out: Check Motion flags it"
            )
    return Outcome(True, level, message)


# --------------------------------------------------------------------------
# generating the motion
# --------------------------------------------------------------------------
class KINEMA_OT_generate_motion(KinemaWaypointOperator):
    bl_idname = "kinema.generate_motion"
    bl_label = "Generate Motion"
    bl_description = (
        "Key the robot through its motions in frame order: joint channels "
        "for joint moves, the IK target for linear ones"
    )

    def invoke(self, context, event):
        rig = active_rig(context)
        from . import takes

        if takes.editing(rig):
            return self.execute(context)
        plan = _preview_spans(rig)
        affected = replacement_range(rig, plan)
        if affected is None:
            return self.execute(context)
        # The retained take may drive Root differently. Only execute can
        # switch back to the job to check its scale and solve its poses.
        playing_copy = before_optimize.playing_before(rig)
        if not playing_copy:
            problem = uneven_root(rig)
            if problem:
                return reported(self, Outcome(False, "ERROR", problem))
        for waypoint in rig.kinema_waypoints:
            problem = refusal(rig, waypoint)
            if problem:
                return reported(self, Outcome(False, "ERROR", problem))
        if not playing_copy and rig.library is None:
            # prepare_job will sync markers on execute. Check the same poses
            # now, leaving even a cleared parent untouched on cancellation.
            previews = {
                w.as_pointer(): references.preview_sync(rig, w) for w in rig.kinema_waypoints
            }
            plan = [
                replace(s, start=previews[s.start.as_pointer()], end=previews[s.end.as_pointer()])
                for s in plan
            ]
        # Placement samples the scene for relative poses. Defer that solve
        # until confirmed, so Cancel cannot run frame-change handlers.
        if not playing_copy and not references.root_may_move(rig) and not any(
            references.reference_of(rig, w) is not None
            for span in plan for w in (span.start, span.end)
        ):
            _, failed = keyed_job(context, rig, plan)
            if failed:
                return reported(self, failed)
        spans = _intervals(_generated_range(rig), (plan[0].start_frame, plan[-1].end_frame))
        frames = " and ".join(f"{a}–{b}" for a, b in spans)
        message = f"Replace animation in frames {frames}?"
        if affected != (spans[0][0], spans[-1][1]):
            message += f" Strip playback is affected over {affected[0]}–{affected[1]}."
        if before_optimize.kept(rig) is not None:
            message += " This ends the comparison with the job from before Optimize."
        message += " Edited takes stay in Motions. Cancel to teach poses first in Joints (FK)."
        return context.window_manager.invoke_confirm(
            self, event, title="Replace keys in the working job?",
            message=message, confirm_text="Replace Keys",
        )

    def execute(self, context: bpy.types.Context) -> set[str]:
        return reported(self, generate_job(context, active_rig(context)))


def generate_job(context, rig) -> Outcome:
    """Key ``rig`` through its motions in frame order, and check the job: what
    Generate Motion does. No keys are written where it is refused; the job is
    caught up first all the same (see :func:`job_plan`). Play Before Optimize is
    turned off first, and the job kept from before Optimize is dropped once
    nothing is refused: a job generated again is a new job."""
    from . import takes

    if not rig.is_editable:
        return Outcome(False, "ERROR", "Make the robot local to generate motion")
    if takes.editing(rig):
        return Outcome(False, "WARNING", takes.RETURN)
    before_optimize.play_optimized(rig)
    job, failed = _plan(rig)
    if job is None:
        return failed
    plan = job.spans
    keyed, failed = keyed_job(context, rig, plan)
    if keyed is None:
        return failed
    placement, followed, turned, limited, changed = (
        keyed.placement, keyed.followed, keyed.turned, keyed.limited, keyed.changed
    )
    ik_name = ik_bone_name(rig)
    first, last = plan[0].start_frame, plan[-1].end_frame
    action_span = _action_span(rig, first, last)
    ranges = _intervals(_old_span(rig), action_span)
    bones = _job_bones(rig, ranges)
    targets = _target_spans(rig, plan, placement)
    channels = _generated_channels(rig, bones, ranges, _old_targets(rig) + targets)
    blocked = _blocked_channels(rig, bones, channels)
    if blocked:
        return Outcome(False, "ERROR", (
            f"Cannot generate motion on {', '.join(blocked)}. Unlock or unmute the "
            "channels or groups, remove modifiers or convert samples to keys first"
        ))
    # Only now, with nothing refused: a cancelled operator leaves no undo
    # step, so a change made before a refusal could not be taken back.
    before_optimize.drop(rig)
    takes.before_generate(rig, plan)
    strips.retime(rig, job.retimes)
    # Stored as Update stores a pose, so the waypoint *is* where its marker
    # is: Go To restores it there, and the next generation starts from it.
    for waypoint, values in followed:
        waypoint.q = values
        waypoint.pose = _flatten(references.local_pose(waypoint))
    for span in plan:
        for waypoint in (span.start, span.end):
            if references.reference_of(rig, waypoint) is not None:
                # A marker dragged on its object moves the waypoint on it; the
                # joints stay where they were taught, and each visit walks
                # from there.
                waypoint.pose = _flatten(references.local_pose(waypoint))
    for waypoint, values, _, _ in turned:
        if not placement.roots and references.reference_of(rig, waypoint) is None:
            waypoint.q = values

    starts_linear = keyed_as(plan[0], placement) == MOVE_LINEAR
    ends_linear = keyed_as(plan[-1], placement) == MOVE_LINEAR

    original = context.scene.frame_current
    # Suspended for the same reason baking suspends: writing keys walks the
    # frame, and the live handler would solve each one on the way past and
    # fight the values being written. Written into the job's action, which
    # is then laid out as one NLA strip per motion: see ops/strips.py.
    with _handlers_suspended(), strips.editing(rig, context):
        _clear_generated(rig, channels)
        guards = _switch_guards(rig, first, last, starts_linear, ends_linear)
        # The target's last keyed rotation, so the next is keyed in the same
        # hemisphere: see _key_linear_span.
        previous = None
        stops = {id(span): stop for span, _, _, stop in limited if stop is not None}
        joint_ends = {
            frame for span in plan if keyed_as(span, placement) == MOVE_JOINT
            for frame in (span.start_frame, span.end_frame)
        }
        max_step = float(getattr(rig, "kinema_tcp_speed_limit", 0.0)) / scene_fps(context.scene)
        limited_lines = {id(span) for span, *_ in limited}
        for span in plan:
            if keyed_as(span, placement) == MOVE_JOINT:
                _key_joint_span(rig, span, changed, bones)
            else:
                # A line stopped by a joint limit must reach it on the frame
                # found by the walk, which assumes a steady pace.
                ramps = () if id(span) in limited_lines else joint_ends
                goals = line_of(span, placement, ramps, max_step)
                previous = _key_linear_span(
                    rig, span, ik_name, previous, changed, goals, placement, bones
                )
                if id(span) in stops:
                    _key_stop(rig, span, bones, *stops[id(span)])
        _key_job_switches(rig, plan, placement, stops)
        _write_guards(rig, guards)
        _set_linear_interpolation(rig, ik_name, targets)
        _shape_joint_keys(rig, plan, joint_ends, placement, bones)
        muted = strips.lay_out(rig, plan)
    rig.kinema_generated_range = first, last
    rig[PROP_ACTION_RANGE] = [float(f) for f in action_span]
    if targets:
        rig[PROP_TARGET_SPANS] = [float(f) for span in targets for f in span]
    elif PROP_TARGET_SPANS in rig:
        del rig[PROP_TARGET_SPANS]
    takes.record_job(rig)
    rig[PROP_JOINT_KEYS] = joint_signatures(rig, bones, first, last)
    written = _generated_channels(rig, bones, (action_span,), targets)
    rig.kinema_generated_keys = _fingerprint(rig, written)
    # What was generated, so Optimize Motion can tell when the keys no
    # longer follow the waypoints.
    rig.kinema_generated_job = job_signature(rig, blending=False)
    rig.kinema_generated_stops = stop_signature(rig)
    rig.kinema_optimized_job = ""
    context.scene.frame_set(original)
    checks, _, solved = measure_job(context, rig, plan, placement=placement)
    # Kept on the move's row too, so it is still there once the report has
    # gone: anyone who meant the taught turn has to re-teach that waypoint.
    notes = {
        frame: f"{description}: kept as the line arrives"
        for _, _, description, frame in turned
    }
    for check in checks or ():
        check.turn_note = notes.get(check.end_frame, "")
    flagged = store_check(rig, checks, solved)

    message = (
        f"Generated {len(plan)} move{'s' if len(plan) != 1 else ''} "
        f"over frames {first}-{last}"
    )
    if followed:
        # Said, since it rewrites what was taught there.
        names = ", ".join(f"'{waypoint.name}'" for waypoint, _ in followed)
        several = len(followed) != 1
        message += (
            f", with {names} re-solved at {'their' if several else 'its'} "
            f"moved marker{'s' if several else ''}"
        )
    if checks is None:
        message += "; not checked, since this rig has no tool bone to measure it by"
    elif flagged:
        message += f"; {_flagged_text(flagged)} in the motion check"
    for note in job.notes:
        message += f". {note}"
    if muted:
        message += f". {strips.muted_text(muted)}"
    for waypoint, _, description, _ in turned:
        message += (
            f". '{waypoint.name}' was taught a whole turn from where the line "
            f"arrives, and keeps the turn it arrives with ({description}). "
            f"Re-teach it to change that"
        )
    for span, names, frame, _ in limited:
        message += f". {limit_text(rig, span, names, frame)}; {limit_remedy(rig, span)}"
    level = "WARNING" if flagged or job.notes or limited else "INFO"
    return Outcome(True, level, message, flagged)


def limit_text(rig, span, names, frame) -> str:
    """A linear move, or a hold on an object that moves, that runs joints into
    their limits, in words."""
    joints = " and ".join(names)
    what = "the line" if _is_line(span) else f"following {_held_on(rig, span)}"
    return (
        f"'{span.label}': {what} runs {joints} into "
        f"{'its limit' if len(names) == 1 else 'their limits'} near frame {frame}"
    )


def limit_remedy(rig, span) -> str:
    """What to do about :func:`limit_text`'s move. A hold is keyed as a line only
    because its object moves, so a joint move wouldn't change it."""
    if _is_line(span):
        return "a joint move can get there inside the limits"
    if references.reference_of(rig, span.start) is None:
        return "move Root less while the tool is held there"
    return (
        f"{_held_on(rig, span)} takes the tool where the robot can't follow it; "
        f"move it less while the tool is held there"
    )


def _is_line(span) -> bool:
    """Whether ``span`` is a linear move between two places, rather than a hold:
    a pause, a motion from a waypoint to itself, is one whatever its move says."""
    return span.move == MOVE_LINEAR and not is_still(span)


def _held_on(rig, span) -> str:
    """The object a hold is on, by name."""
    reference = references.reference_of(rig, span.start)
    return f"'{reference.name}'" if reference is not None else "the waypoint as Root moves"


def lines_into_limits(rig, plan, placement=None, solver=None) -> list:
    """``(span, joint names, frame, stop)`` for each linear move of ``plan``, or
    hold on an object that moves, that runs a joint into its limit: what Generate
    Motion warns of, and where it stops the robot (see :func:`settle_configurations`).

    Walked as Generate Motion walks the job, from the joints it finds at each
    marker, by ``solver`` (see :func:`settle_configurations`). Writes nothing.
    """
    if not any(keyed_as(span, placement) == MOVE_LINEAR for span in plan):
        return []
    _, followed, visits = follow_markers(rig, plan, placement)
    changed = {waypoint.as_pointer(): values for waypoint, values in followed}
    changed.update(visits)
    return settle_configurations(rig, plan, changed, placement, solver)[3]


def _key_joint_span(rig, span, changed, bones) -> None:
    """Key the joints at both ends. _key_job_switches disables IK for the span.

    The joints are what carry a MoveJ, so the solver must not be writing
    over them while it runs. Each end's are the waypoint's as the job meets
    it there (``changed``: see :func:`values_at`).
    """
    for waypoint, frame in (
        (span.start, span.start_frame),
        (span.end, span.end_frame),
    ):
        apply_joint_values(rig, values_at(rig, waypoint, frame, changed)[: waypoint.dof])
        for pose_bone in bones:
            key_joint_value(pose_bone, frame)

def _key_linear_span(rig, span, ik_name: str, previous, changed, goals, placement, bones):
    """Key the goal along the move. _key_job_switches enables IK for the span.

    The solver tracks the goal every frame, so keying the goal's own
    transform LINEAR is what makes the tool travel a straight line: the
    goal moves along it, and the arm follows.

    Each rotation is keyed in the same hemisphere as the one before it
    (``previous``, returned updated for the next move). A pose converts to
    either of two opposite quaternions, and Blender interpolates the four
    channels independently, so a pair keyed from opposite hemispheres turns
    the tool the long way round -- 340 degrees for a 20 degree move.

    The joints are keyed at both ends as well, at the configurations those
    waypoints were taught in. IK overrides them on every frame, but it
    solves *from* them: without these keys it would seed from whatever the
    neighbouring keys hold, and solve the line in that configuration.

    On an object that moves, the line moves with it: the goal is keyed on
    every frame, where the line is on that frame. So is a hold there, which
    follows the object as the tool would follow a conveyor.
    """
    goal = rig.pose.bones[ik_name]
    goal.rotation_mode = "QUATERNION"
    # Blender converts goal.matrix to channels through the *current* parent.
    # Give it the same local transform it would see at the key's own frame.
    current = manager.root_pose(rig) if placement.roots and goal.parent else None
    for frame, pose in goals:
        if current is not None:
            pose = Matrix(current @ placement.to_solver[frame] @ np.asarray(pose))
        goal.matrix = pose
        if previous is not None:
            rotation = goal.rotation_quaternion.copy()
            rotation.make_compatible(previous)
            goal.rotation_quaternion = rotation
        previous = goal.rotation_quaternion.copy()
        goal.keyframe_insert(data_path="location", frame=frame)
        goal.keyframe_insert(data_path="rotation_quaternion", frame=frame)

    for waypoint, frame in (
        (span.start, span.start_frame),
        (span.end, span.end_frame),
    ):
        apply_joint_values(rig, values_at(rig, waypoint, frame, changed)[: waypoint.dof])
        for pose_bone in bones:
            key_joint_value(pose_bone, frame)
    return previous


def _key_stop(rig, span, bones, first: int, values) -> None:
    """Stop the robot where a line runs a joint into its limit, until the move ends.

    A controller's LIN stops there with a software limit error. Left to live
    IK, the arm would lose the line at the limit and then jump a whole turn
    to where the joint can reach the goal from the other side of its range.
    Stopped, it stays where the line met the limit, ``values``, from frame
    ``first``, while the goal goes on along the line: the tool visibly
    leaves it. On the move's last frame it is at its end waypoint again, as
    the moves after it need, with live IK on as a line ends; a move starting
    there keys its own.

    The same channels as the rest of the move, so regenerating clears them.
    """
    apply_joint_values(rig, values)
    for frame in sorted({first, span.end_frame - 1}):
        for pose_bone in bones:
            key_joint_value(pose_bone, frame)


# --------------------------------------------------------------------------
# where the job is, frame by frame
# --------------------------------------------------------------------------
def place_job(context, rig, plan) -> references.Placement:
    """Where ``plan``'s waypoints are on each of its frames: see ops/references.py."""
    waypoints = [w for span in plan for w in (span.start, span.end)]
    frames = range(plan[0].start_frame, plan[-1].end_frame + 1) if plan else ()
    return references.Placement(rig, waypoints, frames, context.scene)


def is_still(span) -> bool:
    """Whether the robot stays at one waypoint over ``span``: a gap held there, or
    a motion from a waypoint to itself, which is a pause."""
    return span.made == MADE_HOLD or span.start.as_pointer() == span.end.as_pointer()


def needs_tracking(span, placement) -> bool:
    """Whether ``span`` has to follow a moving frame of reference on every frame:
    a linear move or a hold on an object that moves during it. A joint move
    ends where the object is; between, the tool's path is free, as it always is."""
    if placement is None:
        return False
    if span.move != MOVE_LINEAR and not is_still(span):
        return False
    return placement.tracks(span)


def keyed_as(span, placement) -> str:
    """How ``span`` is keyed: a hold on a moving object is followed as a line is,
    by the IK goal; everything else as its move says."""
    if span.move == MOVE_LINEAR or needs_tracking(span, placement):
        return MOVE_LINEAR
    return MOVE_JOINT


def line_of(span, placement, joint_ends=(), max_step=0.0) -> list[tuple[int, Matrix]]:
    """The frames a linear move keys its goal on, each with where the goal is then.

    Still frames of reference: :func:`_linear_key_frames` along the one line.
    One that moves: every frame, the line between where the two ends are on
    that frame -- on the same object, its line carried with it.
    """
    first, last = span.start_frame, span.end_frame
    if needs_tracking(span, placement):
        out = []
        for frame in range(first, last + 1):
            fraction = (frame - first) / span.frames if span.frames else 0.0
            start = pose_of(span.start, placement, frame)
            end = pose_of(span.end, placement, frame)
            out.append((frame, _between(start, end, fraction)))
        return out
    start, end = pose_of(span.start, placement, first), pose_of(span.end, placement, last)
    frames = _linear_key_frames(span, start, end)
    # Live IK overrides the joint curves on the line. At a joint move the
    # arm can reverse direction, so give the tool one frame to accelerate
    # or brake there. A constant ramp covers half a cruising step. Keep the
    # old pace if making up the distance would exceed a TCP speed limit.
    into, out = first in joint_ends, last in joint_ends
    length = (end.translation - start.translation).length
    cruise = span.frames - 0.5 * (into + out)
    if (into or out) and span.frames >= 3 and length >= trajectory.SHORTEST_LINE and (
        max_step <= 0.0 or length <= max_step * cruise
    ):
        if into:
            frames.append(first + 1)
        if out:
            frames.append(last - 1)
        interior = [
            (f, _between(start, end, (f - first - 0.5 * into) / cruise))
            for f in sorted(set(frames)) if first < f < last
        ]
        return [(first, start), *interior, (last, end)]
    return [
        (frame, _between(start, end, (frame - first) / span.frames))
        for frame in frames
    ]


def _visit_key(rig, waypoint, frame: int, placement=None):
    """What a waypoint's joint values are kept under as the job meets it: the
    waypoint, at the base, where it holds one set; each visit, on an object."""
    if (placement and placement.roots) or references.reference_of(rig, waypoint) is not None:
        return (waypoint.as_pointer(), int(frame))
    return waypoint.as_pointer()


def values_at(rig, waypoint, frame: int, changed=None) -> list[float]:
    """The joint values the job has at ``waypoint`` on ``frame``: as found for that
    visit, or for the waypoint, in ``changed``; as taught otherwise."""
    changed = changed or {}
    key = (waypoint.as_pointer(), int(frame))
    if key in changed:
        return list(changed[key])
    if waypoint.as_pointer() in changed:
        return list(changed[waypoint.as_pointer()])
    return list(waypoint.q)


def _turn(start: Matrix, end: Matrix) -> float:
    """The angle between two poses' orientations, the short way, in degrees."""
    angle = start.to_quaternion().rotation_difference(end.to_quaternion()).angle
    return math.degrees(min(angle, 2.0 * math.pi - angle))


def _between(start: Matrix, end: Matrix, fraction: float) -> Matrix:
    """The pose ``fraction`` of the way along a linear move.

    On the straight line between the two positions, turned the short way
    between the two orientations.
    """
    first, last = start.to_quaternion(), end.to_quaternion()
    last.make_compatible(first)
    pose = first.slerp(last, fraction).to_matrix().to_4x4()
    pose.translation = start.translation.lerp(end.translation, fraction)
    return pose


def _linear_key_frames(span, start: Matrix, end: Matrix) -> list[int]:
    """The frames a linear move keys its target on: both ends, and enough between.

    Enough that no piece turns further than :data:`MAX_KEYED_TURN`, where the
    move has the frames to spare. Whole frames, spread evenly, so every key
    sits where the line says it should be at that frame and the pace along the
    line stays even.
    """
    pieces = max(1, math.ceil(_turn(start, end) / MAX_KEYED_TURN))
    pieces = min(pieces, max(span.frames, 1))
    return sorted(
        {span.start_frame + round(k * span.frames / pieces) for k in range(pieces + 1)}
    )


# --------------------------------------------------------------------------
# a moved marker re-aims its waypoint
# --------------------------------------------------------------------------
def follow_markers(rig, plan, placement=None):
    """The joint values each waypoint whose marker has been dragged takes there.

    Returns ``(refused, followed, visits)`` and writes nothing, so a refusal
    leaves the waypoints exactly as they were:

    - ``followed``: ``(waypoint, joint values)`` for every waypoint in the job
      whose marker has moved since it was taught. The values are walked there
      from the taught ones, a few millimetres and degrees at a time, so they
      keep the configuration taught: the same elbow, wrist and turns.
    - ``visits``: for a waypoint taught relative to an object, the joint values
      on each frame the job meets it somewhere other than where it was taught,
      by ``(waypoint.as_pointer(), frame)``: walked there from the taught ones,
      and not stored, since the object can be elsewhere on each.
    - ``refused``: the names of those the walk cannot take there -- out of
      reach, or taught with a different set of joints than the rig has now.

    The marker is the waypoint (:func:`pose_of`), so once these are stored
    every move to and from it follows: a joint move replays them, and a linear
    move keys them as IK's seed. Keying the values taught at the marker's old
    place instead left a joint move there, and had the robot jump back wherever
    live IK hands a linear move over to the joint keys.
    """
    moved, seen, met = [], set(), []
    sampled = placement is not None and bool(placement.roots)
    for span in plan:
        for waypoint, frame in ((span.start, span.start_frame), (span.end, span.end_frame)):
            key = (waypoint.as_pointer(), int(frame))
            if sampled or references.reference_of(rig, waypoint) is not None:
                if key in seen:
                    continue
                seen.add(key)
                target = pose_of(waypoint, placement, frame)
                if sampled or _differs(target, references.taught_pose(waypoint)):
                    met.append((waypoint, int(frame), target))
            elif waypoint.as_pointer() not in seen and marker_has_moved(waypoint):
                seen.add(waypoint.as_pointer())
                moved.append(waypoint)
    if not moved and not met:
        return [], [], {}
    # Built here rather than asked of the solver: a job of joint moves needs no
    # IK target, and the solver is only made for one.
    chain = chain_from_rig(rig, _tool_bone(rig))
    if chain is None:
        names = [w.name for w in moved] + [_on_frame(w, f) for w, f, _ in met]
        return names, [], {}

    names = [pose_bone.name for pose_bone in builder.joint_bones(rig)]
    columns = [names.index(name) for name in chain.bone_names]
    held = manager.held_mask(rig, chain)
    to_solver = None if sampled else np.linalg.inv(manager.root_pose(rig))

    refused, followed, visits = [], [], {}
    for waypoint in moved:
        values = None
        if waypoint.dof == len(names):
            values = _walk(chain, held, to_solver, columns, waypoint.q,
                           _unflatten(waypoint.pose), pose_of(waypoint))
        if values is None:
            refused.append(waypoint.name)
        else:
            followed.append((waypoint, values))
    # A still object meets the job in one place however often: walked once.
    walked = {}
    for waypoint, frame, target in met:
        if sampled:
            # The pose stored at teaching includes the Root pose then. Start
            # from the taught joints in solver space, even on a later visit to
            # the same marker with Root elsewhere.
            target = Matrix(placement.to_solver[frame] @ np.asarray(target))
        place = (waypoint.as_pointer(), tuple(round(v, 9) for v in _flatten(target)))
        if place not in walked:
            walked[place] = None
            if waypoint.dof == len(names):
                if sampled:
                    start = Matrix(chain.forward(np.asarray(waypoint.q)[columns]))
                    if _differs(start, target):
                        walked[place] = _walk(chain, held, np.eye(4), columns, waypoint.q,
                                              start, target)
                    else:
                        # Even a stationary Root can have keys. Solving an
                        # unchanged pose would clamp joints taught with limits off.
                        walked[place] = list(waypoint.q)
                else:
                    walked[place] = _walk(chain, held, to_solver, columns, waypoint.q,
                                          references.taught_pose(waypoint), target)
        values = walked[place]
        if values is None:
            refused.append(_on_frame(waypoint, frame))
        else:
            visits[(waypoint.as_pointer(), frame)] = values
    return refused, followed, visits


def _on_frame(waypoint, frame: int) -> str:
    return f"{waypoint.name} (frame {frame})"


def _walk_here(rig, waypoint, start: Matrix, end: Matrix):
    """``waypoint``'s taught joints walked from ``start`` to ``end``, or None."""
    chain = chain_from_rig(rig, _tool_bone(rig))
    names = [pose_bone.name for pose_bone in builder.joint_bones(rig)]
    if chain is None or waypoint.dof != len(names):
        return None
    columns = [names.index(name) for name in chain.bone_names]
    held = manager.held_mask(rig, chain)
    to_solver = np.linalg.inv(manager.root_pose(rig))
    return _walk(chain, held, to_solver, columns, waypoint.q, start, end)


def _differs(a: Matrix, b: Matrix, tolerance: float = 1e-6) -> bool:
    return any(abs(a[r][c] - b[r][c]) > tolerance for r in range(4) for c in range(4))


def _walk(chain, held, to_solver, columns, taught, start: Matrix, end: Matrix):
    """Joint values ``taught`` at ``start``, walked to ``end``.

    Each step is seeded from the last, as a linear move's configuration check
    walks its line: one solve from the taught values straight to a marker
    dragged a long way could land in any configuration that reaches it. Held
    joints keep their taught values. None if a step cannot be solved.
    """
    values = np.array(list(taught), dtype=float)
    q = values[columns]
    for fraction in _walk_fractions(start, end):
        goal = to_solver @ np.array(_between(start, end, fraction), dtype=float)
        result = numpy_backend.solve(chain, q, goal, held=held)
        if not result.converged:
            return None
        q = result.q
    values[columns] = q
    return values.tolist()


# --------------------------------------------------------------------------
# a linear move keeps its configuration
# --------------------------------------------------------------------------
#: How a linear move's end compares with the configuration it was taught in --
#: or, for LIMIT, that the line runs a joint into its limit before the end.
SAME, TURNS, BRANCH, LIMIT = "SAME", "TURNS", "BRANCH", "LIMIT"


def settle_configurations(rig, plan, overrides=None, placement=None, solver=None):
    """Check every linear move's end against the configuration it was taught in.

    ``overrides`` maps a waypoint's ``as_pointer()`` to joint values to use in
    place of its stored ones: those :func:`follow_markers` found for it, which
    are only written once nothing has been refused. A visit to one taught
    relative to an object is under ``(as_pointer(), frame)``, as
    :func:`values_at` reads them, and so is what it arrives with.

    Returns ``(refused, turned, shared, limited, settled)`` and writes nothing,
    so a refusal leaves the waypoints exactly as they were:

    - ``refused``: the linear moves whose two ends were taught in different
      configurations, named by the waypoint each arrives at. A straight line
      cannot change configuration, so these are not generated.
    - ``turned``: ``(waypoint, joint values, description, frame)`` for each linear
      move whose end was taught with a joint a whole turn from where the line
      arrives. That is the same pose, and a linear move keeps the turns it
      starts with -- a KUKA LIN ignores its target's Turn the same way -- so
      the waypoint takes the turns the line arrives with. Seeding IK from the
      taught turn instead would pull it over to that turn part-way along the
      line, in a single frame.

    - ``shared``: the waypoints whose turns a linear move would change after
      an earlier linear move started or ended there with the turns as they
      were. A waypoint holds one set of joint values for every motion that
      uses it, so changing it would leave the earlier line a whole turn off.
    - ``limited``: ``(span, joint names, frame, stop)`` for each linear move, or
      hold on an object that moves, that runs a joint into its limit, about on
      that frame. It can't be followed past there, as a controller's LIN stops
      at a software limit. Not refused: it plays, stopped there, and the motion
      check says so. ``stop`` is ``(first frame, joint values)`` it stands still
      on and in, or None when the limit is met on its last frame (see
      :func:`_key_stop`). :func:`limit_remedy` says what to do about it.
    - ``settled``: ``overrides`` with what this found: each end's turns as its
      line arrives, and a pause ending as it began.

    ``solver`` is the live one unless given: Optimize Motion gives the one
    aimed at the tool, whichever bone live IK's tip is.

    Settled in time order, so a move that starts where an earlier one's turns
    were changed walks from the changed values. A hold on an object that moves
    is walked as a line is, since its goal is keyed on every frame as a line's
    is; one on an object standing still ends with the joints it began with,
    which a visit walked afresh from the taught joints need not have.
    """
    solver = solver or manager.get_solver(rig, ik_bone_name(rig))
    # A waypoint's pose is the TCP's. With the tip handed to another bone the
    # solver is aiming something else at it, and the walk would prove nothing.
    changed = dict(overrides or {})
    if solver is None or solver.tip_bone != _tool_bone(rig):
        return [], [], [], [], changed
    chain = solver.chain
    refused, turned, shared, limited = [], [], [], []
    lined = set()  # waypoints an earlier linear move started or ended at
    for span in plan:
        start_key = _visit_key(rig, span.start, span.start_frame, placement)
        end_key = _visit_key(rig, span.end, span.end_frame, placement)
        if keyed_as(span, placement) != MOVE_LINEAR:
            if is_still(span) and start_key != end_key:
                changed[end_key] = values_at(rig, span.start, span.start_frame, changed)
            continue
        start = values_at(rig, span.start, span.start_frame, changed)
        end = values_at(rig, span.end, span.end_frame, changed)
        arrival = _arrival(rig, span, chain, start, end, placement)
        if arrival is None:
            # Not judged, but its waypoints' turns are what it keys all the same.
            lined.update((start_key, end_key))
            continue
        kind, values = arrival
        if kind == LIMIT:
            limited.append((span, *values))
        elif kind == BRANCH:
            refused.append(span.end.name)
        elif kind == TURNS and end_key in lined:
            if span.end.name not in shared:
                shared.append(span.end.name)
        elif kind == TURNS:
            changed[end_key] = values
            turned.append(
                (span.end, values, _turn_description(rig, chain, span, end, values), span.end_frame)
            )
        lined.update((start_key, end_key))
    return refused, turned, shared, limited, changed


def _arrival(rig, span, chain, start_values, end_values, placement=None):
    """Where a linear move arrives, against where its end was taught.

    The robot is walked along the line from the start's configuration, each
    step seeded from the last -- which is all a straight line can do. Where it
    arrives is compared with the configuration the end was taught in:

    - on a different branch, as Find Solutions tells branches apart: BRANCH;
    - on the same branch but with a joint whole turns away, which a comparison
      modulo a turn cannot see: TURNS, with the end's stored values carrying
      the turns the walk arrived with;
    - otherwise SAME;
    - or, where a step along the line can't be solved but can be with the
      limits taken away: LIMIT, with the names of the joints past theirs then,
      about the frame it happens on, and where the robot stops: from the first
      frame after the last step solved, in that step's joint values, or None
      if that frame is the move's last.

    Solved with the NumPy backend, which needs no compile and answers the same
    question: can the arm follow this line without changing configuration?

    On a redundant arm -- more than six joints left to IK -- the end of a line is
    a whole family of configurations, and which one the walk lands on says
    nothing about a branch or a turn, so only LIMIT is judged. Each step is
    solved saturating the limits: a joint at its limit sits the step out while
    the others keep the tool on the line, as the spare joint can. Clamped, a
    step there can fail where the spare joint would have kept every joint
    inside its limits, and the limits would be named for nothing.

    None whenever it cannot tell:
    - joints added or removed since teaching;
    - a redundant arm that follows the line to its end;
    - a line the arm cannot follow for any other reason -- out of reach, say --
      which the motion check reports in its own terms.
    """
    columns = _chain_columns(rig, chain, span)
    if columns is None:
        return None
    held = manager.held_mask(rig, chain)
    redundant = chain.dof - int(held.sum()) > 6

    q_start = np.array(start_values, dtype=float)[columns]
    q_end = np.array(end_values, dtype=float)[columns]
    # A moving Root is already taken out before interpolating each step.
    if placement and placement.roots:
        to_solver = (np.eye(4) if needs_tracking(span, placement)
                     else placement.to_solver[span.start_frame])
    else:
        to_solver = np.linalg.inv(manager.root_pose(rig))

    def solve(seed, pose: Matrix, on=chain):
        goal = to_solver @ np.array(pose, dtype=float)
        return numpy_backend.solve(on, seed, goal, held=held, saturate=redundant)

    steps = _line_steps(span, placement)
    # The end's configuration solved for where its marker is: the same thing
    # as the values given, which for a moved marker follow_markers has already
    # walked there. On any arm, an end its values don't reach leaves the line
    # unjudged: the walk's held joints and its stop come from those values.
    reference = solve(q_end, steps[-1][1])
    if not reference.converged:
        return None

    # The same chain without its limits, which a failed step is solved again on.
    unlimited = replace(chain, limited=np.zeros_like(chain.limited))
    q, reached = q_start, 0.0
    for fraction, pose in steps:
        seed = q.copy()
        # Held joints are not solved for; they go where their keys take them.
        seed[held] = q_start[held] + (q_end[held] - q_start[held]) * fraction
        result = solve(seed, pose)
        if not result.converged:
            # The limits are the only difference: if the step can be solved
            # without them, they were in the way, and the joints past theirs
            # are the ones the line runs into them. A clamped joint alone
            # proves nothing, since the solver clamps on any failure.
            free = solve(seed, pose, on=unlimited)
            if not free.converged:
                return None
            past = chain.limited & ~held & ((free.q < chain.lower) | (free.q > chain.upper))
            if not past.any():
                return None
            names = [name for name, at in zip(chain.bone_names, past, strict=True) if at]
            frame = span.start_frame + round(fraction * span.frames)
            return LIMIT, (names, frame, _stop(span, start_values, end_values, columns, q, reached))
        q, reached = result.q, fraction

    if redundant:
        return None
    if (
        branches.joint_distance(q, reference.q, chain.is_revolute)
        >= branches.DISTINCT_TOLERANCE
    ):
        return BRANCH, None
    turns = np.where(chain.is_revolute, np.round((q - reference.q) / (2.0 * math.pi)), 0.0)
    if not turns.any():
        return SAME, None
    values = np.array(end_values, dtype=float)
    values[columns] = q_end + turns * 2.0 * math.pi
    return TURNS, values.tolist()


def _stop(span, start_values, end_values, columns, q, reached):
    """Where a walk stopped at a limit stands: ``(first frame, joint values)``.

    The last step solved, ``q`` at ``reached`` along the move, with the joints
    off the chain where their keys take them by then. From the first frame
    after it, which a step past it may be on. None if that is the last frame.
    """
    first = span.start_frame + math.floor(reached * span.frames + 1e-9) + 1
    if first >= span.end_frame:
        return None
    start = np.array(start_values, dtype=float)
    values = start + (np.array(end_values, dtype=float) - start) * reached
    values[columns] = q
    return first, values.tolist()


def _turn_description(rig, chain, span, taught, arrived) -> str:
    """Which joints a linear move's end keeps a different turn of, in words."""
    columns = _chain_columns(rig, chain, span) or []
    parts = [
        f"{name} at {math.degrees(arrived[column]):+.0f}°, "
        f"taught at {math.degrees(taught[column]):+.0f}°"
        for name, column in zip(chain.bone_names, columns, strict=True)
        if abs(arrived[column] - taught[column]) > math.pi
    ]
    return "; ".join(parts)


def _chain_columns(rig, chain, span) -> list[int] | None:
    """Where each of the chain's joints sits in a waypoint's stored vector.

    None if the waypoints were taught with a different set of joints than the
    rig has now, since their stored vectors no longer line up with its bones.
    """
    names = [pose_bone.name for pose_bone in builder.joint_bones(rig)]
    if span.start.dof != len(names) or span.end.dof != len(names):
        return None
    index = {name: i for i, name in enumerate(names)}
    if any(name not in index for name in chain.bone_names):
        return None
    return [index[name] for name in chain.bone_names]


def _line_steps(span, placement) -> list[tuple[float, Matrix]]:
    """Where a walk along a linear move solves: ``(fraction of the move, pose)``.

    Along the one line, finely enough (:func:`_walk_fractions`); on an object
    that moves, frame by frame where the line is then, and as finely between.
    """
    if not needs_tracking(span, placement):
        start = pose_of(span.start, placement, span.start_frame)
        end = pose_of(span.end, placement, span.end_frame)
        return [
            (fraction, _between(start, end, fraction))
            for fraction in _walk_fractions(start, end, span.frames)
        ]
    keyed = line_of(span, placement)
    if placement.roots:
        keyed = [(f, Matrix(placement.to_solver[f] @ np.asarray(pose))) for f, pose in keyed]
    steps = []
    for (frame, before), (_, after) in zip(keyed, keyed[1:], strict=False):
        for fraction in _walk_fractions(before, after):
            overall = (frame - span.start_frame + fraction) / span.frames
            steps.append((overall, _between(before, after, fraction)))
    return steps or [(1.0, keyed[-1][1])]


def _walk_fractions(start: Matrix, end: Matrix, frames: int = 1) -> list[float]:
    """Where between two poses a walk solves: every frame, or finer on a fast move."""
    distance = (end.translation - start.translation).length
    steps = max(
        frames,
        math.ceil(_turn(start, end) / WALK_TURN_STEP),
        math.ceil(distance / WALK_DISTANCE_STEP),
        1,
    )
    steps = min(steps, WALK_MAX_STEPS)
    return [k / steps for k in range(1, steps + 1)]


# --------------------------------------------------------------------------
# the motion check
# --------------------------------------------------------------------------
class KinemaMoveCheck(PropertyGroup):
    """One move's findings from the last motion check. See rig/motion_check.py."""

    # On the first row so even an older writer clearing and replacing the
    # report discards its playback fingerprint along with the findings.
    playback: StringProperty(name="Checked Playback", options={"HIDDEN"})
    solved: StringProperty(name="Joints Solved by IK", default="[]", options={"HIDDEN"})
    name: StringProperty(name="Waypoint")
    move: StringProperty(name="Move")
    start_frame: IntProperty(name="Start")
    end_frame: IntProperty(name="End")
    line_error: FloatProperty(name="Off the Line", default=-1.0, unit="LENGTH")
    twist_error: FloatProperty(name="Turned Off", default=-1.0, subtype="ANGLE")
    went_back: FloatProperty(name="Went Back", default=-1.0, unit="LENGTH")
    turned_back: FloatProperty(name="Turned Back", default=-1.0, subtype="ANGLE")
    end_miss: FloatProperty(name="Missed a Waypoint", default=-1.0, unit="LENGTH")
    end_turn_miss: FloatProperty(name="Missed a Waypoint's Turn", default=-1.0, subtype="ANGLE")
    limit_joint: StringProperty(name="At a Limit")
    speed_joint: StringProperty(name="Fastest Joint")
    speed_ratio: FloatProperty(name="Speed Against Limit")
    accel_joint: StringProperty(name="Hardest-Accelerating Joint")
    accel_ratio: FloatProperty(name="Acceleration Against Limit")
    jump_joint: StringProperty(name="Largest Jump")
    jump: FloatProperty(name="Jump")
    turn_note: StringProperty(name="Turn Kept")
    jump_prismatic: BoolProperty(name="Jump Is Linear")
    jump_frame: IntProperty(name="Jump Frame")
    frames_needed: IntProperty(name="Frames Needed")
    clearance: FloatProperty(name="Clearance", unit="LENGTH")
    clearance_bone: StringProperty(name="Closest Link")
    clearance_obstacle: StringProperty(name="Closest Obstacle")
    clearance_frame: IntProperty(name="Closest Frame")
    clearance_between: BoolProperty(
        name="Between Frames", description="The closest approach was just after that frame"
    )
    tool_speed: FloatProperty(name="Tool Speed", default=-1.0, unit="VELOCITY")
    tool_speed_frame: IntProperty(name="Tool Speed Frame")
    tool_accel: FloatProperty(name="Tool Acceleration", default=-1.0, unit="ACCELERATION")
    tool_accel_frame: IntProperty(name="Tool Acceleration Frame")
    tool_accel_start: FloatProperty(
        name="Tool Acceleration at Start", default=-1.0, unit="ACCELERATION"
    )
    tool_accel_end: FloatProperty(
        name="Tool Acceleration at End", default=-1.0, unit="ACCELERATION"
    )
    tool_turn_speed: FloatProperty(name="Tool Turning Speed", default=-1.0)
    tool_turn_speed_frame: IntProperty(name="Tool Turning Speed Frame")
    tool_turn_accel: FloatProperty(name="Tool Turning Acceleration", default=-1.0)
    tool_turn_accel_frame: IntProperty(name="Tool Turning Acceleration Frame")
    tool_turn_accel_start: FloatProperty(name="Tool Turning Acceleration at Start", default=-1.0)
    tool_turn_accel_end: FloatProperty(name="Tool Turning Acceleration at End", default=-1.0)
    tool_speed_limit: FloatProperty(name="TCP Speed Limit", unit="VELOCITY")
    blend: FloatProperty(name="Blend", unit="LENGTH")
    passed: FloatProperty(name="Passed Its Waypoint", default=-1.0, unit="LENGTH")
    reached: FloatProperty(name="From Its Waypoint on Its Frame", default=-1.0, unit="LENGTH")
    stop_speed: FloatProperty(name="Speed at Its Stop", default=-1.0, unit="VELOCITY")
    stop_turn_speed: FloatProperty(name="Turning Speed at Its Stop", default=-1.0)


def measure_job(
    context, rig, plan, placement=None
) -> tuple[list[motion_check.MoveCheck] | None, list[motion_check.Sample] | None, set[str]]:
    """Play once and return the findings, samples and joints driven by live IK.

    The samples also give the frame estimates. The joints come from the same
    pass so their animated controls are read as Blender actually played them.
    """
    solved: set[str] = set()
    samples = play_job(context, rig, plan, solved=solved)
    checks = check_job(context, rig, plan, samples, placement=placement)
    return checks, samples, solved


def check_job(
    context, rig, plan, samples, placement=None
) -> list[motion_check.MoveCheck] | None:
    """Measure each move from the samples collected by :func:`play_job`."""
    if samples is None:
        # Taught with a TCP that has since been deleted: there is nothing to
        # measure a line against. None, not an empty list, so that no caller
        # can mistake a job it could not measure for one with nothing wrong.
        return None
    if placement is None:
        placement = place_job(context, rig, plan)
    joints = check_joints(rig)
    fps = scene_fps(context.scene)
    capsules = tuple(collision_ops.capsules_of(rig))
    tool_speed_limit = float(getattr(rig, "kinema_tcp_speed_limit", 0.0))
    radii = blend_radii(plan, placement)
    checks = []
    for index, span in enumerate(plan):
        passing = resting = None
        if span.stop:
            # Where it rests, on an object that moves: on the object. Past the
            # job's last frame, where it was on it, as the placement read no more.
            last = plan[-1].end_frame
            resting = {
                frame: np.array(pose_of(span.end, placement, min(frame, last)), dtype=float)
                for frame in (span.end_frame - 1, span.end_frame, span.end_frame + 1)
            }
        if radii[index] > 0.0:
            # Its blend is on its own frames and the next move's.
            passing = {
                frame: np.array(pose_of(span.end, placement, frame), dtype=float)[:3, 3]
                for frame in range(span.start_frame, plan[index + 1].end_frame + 1)
            }
        checks.append(
            motion_check.check_move(
                span.label,
                keyed_as(span, placement),
                span.start_frame,
                span.end_frame,
                np.array(pose_of(span.start, placement, span.start_frame), dtype=float),
                np.array(pose_of(span.end, placement, span.end_frame), dtype=float),
                samples,
                joints,
                fps,
                capsules,
                along=_along(span, placement),
                tool_speed_limit=tool_speed_limit,
                blend_start=radii[index - 1] if index else 0.0,
                blend_end=radii[index],
                passing=passing,
                stop=span.stop,
                resting=resting,
            )
        )
    return checks


def span_length(span, placement=None, mean: bool = False) -> float:
    """How far apart a span's waypoints are, metres: at the nearest over its
    frames, where they are on an object that moves, or ``mean``, on average."""
    apart = [
        float(
            np.linalg.norm(
                np.array(pose_of(span.end, placement, frame), dtype=float)[:3, 3]
                - np.array(pose_of(span.start, placement, frame), dtype=float)[:3, 3]
            )
        )
        for frame in range(span.start_frame, span.end_frame + 1)
    ]
    return sum(apart) / len(apart) if mean else min(apart)


def blend_radii(plan, placement=None) -> list[float]:
    """How far each span of ``plan`` blends past its end waypoint, metres: see
    ``rig/waypoints.blends``."""
    return blends(plan, lambda span: span_length(span, placement))


def _along(span, placement):
    """Where a move's two ends are on each of its frames, for a line on an object
    that moves: what its line is measured against there. None for a still one."""
    if not needs_tracking(span, placement):
        return None
    return {
        frame: (
            np.array(pose_of(span.start, placement, frame), dtype=float),
            np.array(pose_of(span.end, placement, frame), dtype=float),
        )
        for frame in range(span.start_frame, span.end_frame + 1)
    }


def check_joints(rig) -> list[motion_check.Joint]:
    """The rig's joints as the check measures them, with their limits: the joint
    bones in rig order, then the mimic bones."""
    return [
        motion_check.Joint(
            name=pose_bone.name,
            prismatic=pose_bone.bone.get(builder.PROP_JOINT_TYPE, "revolute")
            == "prismatic",
            lower=_float_or_none(pose_bone.bone.get(builder.PROP_LOWER)),
            upper=_float_or_none(pose_bone.bone.get(builder.PROP_UPPER)),
            velocity=limit_of(pose_bone),
            acceleration=acceleration_limit_of(pose_bone),
        )
        # A mimic joint too: its driver moves it as far and as fast as the
        # multiplier says, against limits of its own.
        for pose_bone in builder.moving_bones(rig)
    ]


def scene_fps(scene) -> float:
    return scene.render.fps / scene.render.fps_base


def play_job(context, rig, plan, *, solved=None) -> list[motion_check.Sample] | None:
    """Every frame of the job as playback shows it, and one either side.

    Each frame is set with the handlers live, so live IK solves it with the
    rig's own backend, from the rig's own keys -- whatever playback would
    show, including a compile if the solver needs one. None for a rig with no
    TCP to read the tool from.
    """
    scene = context.scene
    # In check_joints' order: the samples are measured against its limits.
    bones = builder.moving_bones(rig)
    tool = _tool_bone(rig)
    if tool not in rig.pose.bones:
        return None
    first, last = plan[0].start_frame, plan[-1].end_frame

    # A frame either side of the job as well. An acceleration is measured
    # from a frame's neighbours, and the job's own ends are where one that
    # sets off or stops at speed changes it all at once.
    samples = []
    original = scene.frame_current
    # Where the robot is against the obstacles is read as it plays too, where
    # there are both capsules and obstacles to measure.
    capsules = collision_ops.capsules_of(rig)
    measured = bool(capsules) and bool(collision_ops.obstacle_objects(scene))
    window = context.window_manager
    window.progress_begin(first - 1, last + 1)
    try:
        for frame in range(first - 1, last + 2):
            scene.frame_set(frame)
            context.view_layer.update()
            if solved is not None:
                playback.note_solved(rig, solved)
            segments, radii, obstacles, placement = None, None, (), None
            if measured:
                a, b, radii = collision_ops.capsule_ends(rig, capsules)
                segments = np.stack([a, b], axis=1)
                obstacles = tuple(collision_ops.obstacles(context))
                placement = np.array(rig.matrix_world) @ manager.root_pose(rig)
            samples.append(
                motion_check.Sample(
                    frame=frame,
                    q=np.array([joint_value(pose_bone) for pose_bone in bones]),
                    tool=np.array(rig.pose.bones[tool].matrix, dtype=float),
                    segments=segments,
                    radii=radii,
                    obstacles=obstacles,
                    placement=placement,
                )
            )
            window.progress_update(frame)
        if measured:
            samples = _measured_between(
                context, rig, capsules, samples, first, last, window, solved=solved
            )
    finally:
        window.progress_end()
        scene.frame_set(original)
    return samples


def _measured_between(
    context, rig, capsules, samples, first: int, last: int, window=None, *, solved=None
) -> list:
    """``samples`` with the robot against the obstacles measured between frames too.

    Only where a capsule moved further than its radius against an obstacle
    from one frame of the job to the next, either of them moving
    (``motion_check.between_frames``). Each part is set as a
    subframe, so the joints come as playback interpolates them, and live IK
    solves a line from its goal there. Nothing is recorded for the limit
    check, which reads whole frames. ``window``'s progress goes over the job's
    frames again, part by part.
    """
    scene = context.scene
    out = list(samples)
    with velocity.unobserved():
        for index, (now, then) in enumerate(zip(samples, samples[1:], strict=False)):
            if not first <= now.frame < last:
                continue
            parts = motion_check.between_frames(
                now.segments, then.segments, now.radii, now.obstacles, then.obstacles,
                radii_after=then.radii,
            )
            measured = []
            for part in range(1, parts):
                scene.frame_set(now.frame, subframe=part / parts)
                context.view_layer.update()
                if solved is not None:
                    playback.note_solved(rig, solved)
                if window is not None:
                    window.progress_update(now.frame + part / parts)
                a, b, radii = collision_ops.capsule_ends(rig, capsules)
                measured.append(
                    replace(
                        now,
                        segments=np.stack([a, b], axis=1),
                        radii=radii,
                        obstacles=tuple(collision_ops.obstacles(context)),
                        subframe=part / parts,
                    )
                )
            if measured:
                out[index] = replace(now, between=tuple(measured))
    return out


def estimate_frames_needed(context, rig, checks, samples) -> None:
    """Give each move still over a limit the frames it needs, on a job Optimize Motion wrote.

    Only there: on a job straight from Generate Motion, a linear move changes
    speed at its waypoints all at once however long it takes, and the estimate
    would mean nothing (``motion_check.frames_needed``).
    """
    if checks is None or rig.kinema_optimized_job != job_signature(rig):
        return
    joints, fps = check_joints(rig), scene_fps(context.scene)
    for index, check in enumerate(checks):
        check.frames_needed = motion_check.frames_needed(
            check, samples, joints, fps, index == 0, index == len(checks) - 1
        )


def store_check(rig, checks, solved) -> int:
    """Keep the findings on the rig. Returns how many moves have a problem.

    ``checks`` is None for a job that could not be measured, which leaves no
    rows rather than rows that look clean. The waypoints the rows describe
    are fingerprinted alongside them, so the panel can tell when they no
    longer match the job: see :func:`job_signature`.
    """
    rig.kinema_motion_check.clear()
    rig.kinema_motion_check_job = job_signature(rig) if checks is not None else ""
    rig.kinema_motion_check_collision = (
        collision_ops.collision_state(rig, bpy.context.scene) if checks is not None else ""
    )
    for check in checks or ():
        item = rig.kinema_motion_check.add()
        for field in motion_check.MoveCheck.__dataclass_fields__:
            setattr(item, field, getattr(check, field))
    if rig.kinema_motion_check:
        playback.store(rig.kinema_motion_check[0], rig, bpy.context.scene, solved)
    return sum(1 for check in checks or () if motion_check.problems(check))


def stop_signature(rig) -> str:
    """The motions with Stop ticked, by name and frames, as Generate Motion keys
    them: joints come to rest there, and Optimize Motion keeps those keys for
    the joints it holds. Empty with none, as a rig generated before it was
    stored is."""
    stopped = sorted(
        (motion.name, int(motion.frame_start), int(motion.frame_end))
        for motion in getattr(rig, "kinema_motions", ())
        if motion.stop
    )
    return repr(stopped) if stopped else ""


def job_signature(rig, blending: bool = True) -> str:
    """A fingerprint of the job as it stands: its motions, and the waypoints' poses.

    Each motion's name, waypoints, move and frames, and its blend and stop
    unless ``blending`` is False; each waypoint's name, pose and joints.
    Without blending, it's what Generate Motion reads, which keys no blend:
    stored with what it generated, so a blend changed since needs no Generate
    Motion again. The stops it keys are stored apart (:func:`stop_signature`):
    a strip's motion is told by this one, which a stop doesn't change. With
    blending, stored with a motion check and compared by the panel, so findings
    about a job that has since been edited are marked as such instead of being
    shown as current. The keys are not in it -- editing
    a curve by hand is tracked separately by playback.signature. A rig saved before motions,
    not converted yet, is fingerprinted as that version did it:
    :func:`_signature_before_motions`.
    """
    if rig.kinema_job_version < JOB_VERSION:
        return _signature_before_motions(rig)
    parts = []
    relative = False
    # Once per object, however many waypoints are on it: a workpiece keyed on
    # every frame of a long job takes milliseconds, and this runs per redraw.
    placed = {}
    for waypoint in rig.kinema_waypoints:
        reference = references.reference_of(rig, waypoint)
        relative = relative or reference is not None
        # In its frame of reference: a waypoint on a workpiece is where it is on
        # the workpiece, wherever the workpiece is on this frame.
        pose = references.local_pose(waypoint)
        part = (
            waypoint.uid,
            waypoint.name,
            tuple(round(float(pose[r][c]), 6) for r in range(4) for c in range(4)),
            tuple(round(float(v), 6) for v in list(waypoint.q)[: waypoint.dof]),
        )
        if reference is not None:
            key = reference.as_pointer()
            if key not in placed:
                placed[key] = references.fingerprint(reference, rig)
            # Only then, so a job with none keeps the fingerprint it always had.
            part += (tuple(round(float(v), 6) for v in waypoint.taught), placed[key])
        parts.append(part)
    if relative:
        # Where the robot stands decides where an object is from it; at the
        # base, a waypoint goes with the robot wherever that is.
        parts.append(("robot", references.fingerprint(rig, rig)))
    for motion in sorted(rig.kinema_motions, key=lambda m: int(m.frame_start)):
        part = (motion.name, motion.start, motion.end, motion.move,
                int(motion.frame_start), int(motion.frame_end))
        if blending and (motion.blend > 0.0 or motion.stop):
            # Only then, so a job with neither keeps the fingerprint it had.
            part += (round(float(motion.blend), 6), bool(motion.stop))
        parts.append(part)
    return hashlib.sha1(repr(parts).encode("utf-8")).hexdigest()


def _signature_before_motions(rig) -> str:
    """The fingerprint a job saved before motions was stored with, taken as that
    version took it: the waypoints in frame order, each by name, frame, move,
    pose and joints.

    What a file saved then holds in its Motion Check, and in what it generated
    and optimized, so conversion can tell which of those still describe the job
    (:func:`convert_saved_before_motions`). It has to stay exactly as it was.
    """
    parts = []
    for waypoint in sorted(rig.kinema_waypoints, key=lambda w: int(w.frame)):
        pose = pose_of(waypoint)
        parts.append(
            (
                waypoint.name,
                int(waypoint.frame),
                waypoint.move,
                tuple(round(float(pose[r][c]), 6) for r in range(4) for c in range(4)),
                tuple(round(float(v), 6) for v in list(waypoint.q)[: waypoint.dof]),
            )
        )
    return hashlib.sha1(repr(parts).encode("utf-8")).hexdigest()


def _flagged_text(count: int) -> str:
    return f"{count} move{'s' if count != 1 else ''} flagged"


def _float_or_none(value) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


class KINEMA_OT_check_motion(KinemaWaypointOperator):
    bl_idname = "kinema.check_motion"
    bl_label = "Check Motion"
    bl_description = (
        "Play the job through once, solving as playback does, and report each "
        "move's line error, joint limits, speeds and jumps. For hand keys, "
        "connect poses in Waypoints from Selected Keys first. No generation needed"
    )

    def execute(self, context: bpy.types.Context) -> set[str]:
        return reported(self, check_motion(context, active_rig(context)))


def check_motion(context, rig) -> Outcome:
    """Play ``rig``'s job through once, solving as playback does, and check each
    move: what Check Motion does. The optimized job, with Play Before Optimize
    turned off first."""
    from . import takes

    if takes.editing(rig):
        return Outcome(False, "WARNING", takes.RETURN)
    before_optimize.play_optimized(rig)
    job, failed = _plan(rig)
    if job is None:
        return failed
    plan = job.spans
    placement = place_job(context, rig, plan)
    if problem := sampled_scale_problem(placement):
        return Outcome(False, "ERROR", problem)
    checks, samples, solved = measure_job(context, rig, plan, placement)
    if checks is not None:
        # Written before anything reads the job's fingerprint: the estimates
        # of frames needed, and the check stored with it.
        strips.retime(rig, job.retimes)
    estimate_frames_needed(context, rig, checks, samples)
    flagged = store_check(rig, checks, solved)
    if checks is None:
        message = "Nothing checked: this rig has no tool bone to measure the job by"
        if job.retimes:
            # Not written: a cancelled operator leaves no undo step.
            moved = ", ".join(f"'{m.name}'" for m, _, _ in job.retimes)
            message += (
                f". The NLA editor's retime of {moved} is taken into the Motions "
                f"list by the next Generate Motion"
            )
        return Outcome(False, "WARNING", message)
    message = f"Checked {len(plan)} move{'s' if len(plan) != 1 else ''}"
    message += f"; {_flagged_text(flagged)}" if flagged else "; nothing to report"
    for note in job.notes:
        message += f". {note}"
    return Outcome(True, "WARNING" if flagged or job.notes else "INFO", message, flagged)


#: How far apart Root's scale on its three axes may be, as a share of the
#: largest, and Root still count as scaled the same on each.
ROOT_SCALE_TOLERANCE = 1e-4


def uneven_root(rig, evaluate: bool = True) -> str | None:
    """Why ``rig``'s Root is refused, or None: a Root scaled more along one axis
    than another shears every rotation under it, so the robot isn't rigid, and
    neither a line nor a turn means what it says. Scaled the same on each, it
    is a robot of another size, which is fine.

    A Root whose scale is keyed to change, or driven, is refused too, uneven
    or not: a robot keeps one size, and what it is on each frame of a job
    depends on strips, their timing and the keys Generate merges, which can't
    all be read before generating.

    ``evaluate`` brings Root's pose up to date first, for a script that set its
    scale and runs at once; never from a redraw, which mustn't update the
    scene, and where the pose is up to date already."""
    if evaluate:
        bpy.context.view_layer.update()
    root = rig.pose.bones.get(builder.ROOT_BONE)
    # The scale whatever the axes, Root's rest turn included.
    scale = np.linalg.svd(manager.root_pose(rig)[:3, :3], compute_uv=False)
    if _uneven(scale):
        # As Root's Scale field shows it, where that is what scales it unevenly.
        if root is not None and _uneven(root.scale):
            scale = root.scale
        # Enough figures to show a difference just past ROOT_SCALE_TOLERANCE.
        shown = ", ".join(f"{float(value):.6g}" for value in scale)
        return (
            f"Root is scaled unevenly, ({shown}): a robot is rigid, so scale Root "
            f"the same on every axis"
        )
    if root is None:
        return None
    where = _root_scale_animated(rig, root)
    if where:
        return (
            f"Root's scale is {where}: a robot keeps one size, so remove the keys "
            f"or drivers on Root's Scale"
        )
    return None


def sampled_scale_problem(placement) -> str | None:
    """Constraints and parents can resize Root without keying its own scale."""
    if placement.root_path is None:
        return None
    axes = placement.root_path[:, :, :3]
    sizes = np.linalg.svd(axes, compute_uv=False)
    signs = np.sign(np.linalg.det(axes))
    if (
        sizes.min() == 0
        or sizes.max() - sizes.min() > ROOT_SCALE_TOLERANCE * sizes.max()
        or np.any(signs != signs[0])
    ):
        return (
            "Root's evaluated scale changes or is uneven: a robot keeps one size. "
            "Check Root's constraints and parent"
        )
    return None


def _uneven(scale) -> bool:
    values = [abs(float(value)) for value in scale]
    return max(values) - min(values) > ROOT_SCALE_TOLERANCE * max(values)


def _root_scale_animated(rig, root) -> str | None:
    """Where ``root``'s scale is keyed to change or driven, or None.

    Read in every action that may play on the rig or be written by Generate:
    the active action, the job's, and the strips the NLA plays. Every value a
    curve there can give Root's scale -- keys, handles, samples -- must be what
    Root has now on that axis, sign included: a strip holding Root at another
    size changes it mid-job as surely as keys that ramp, and one flipping its
    sign mirrors the robot. Laid over what's below rather than replacing it,
    a curve must instead hold what leaves Root as it is: 0 added or taken
    away, 1 multiplied or combined. A muted curve, strip or track plays
    nothing, so it is passed over; keys that hold Root at its size, as a whole
    keying set leaves, are taken."""
    from .ik import _iter_fcurve_containers

    anim = rig.animation_data
    if anim is None:
        return None
    path = f'pose.bones["{root.name}"].scale'
    if any(driver.data_path == path and not driver.mute for driver in anim.drivers):
        return "driven"
    size = max(abs(float(value)) for value in root.scale)
    now = [float(value) for value in root.scale]
    # Influence isn't read: the active action plays in full whatever its
    # influence while no NLA track is below it, and a strip's influence is
    # used only animated, when it can rise mid-job.
    # How the active action plays, as measured in Blender 5.2: straight,
    # whatever its blend says, with the NLA off or no track playing -- muted
    # tracks don't count, a playing track does even with its strips muted or
    # elsewhere; not at all while a track is soloed; else by its blend.
    # Strips carry their modifiers along.
    tracks = list(anim.nla_tracks)
    if anim.use_nla and any(track.is_solo for track in tracks):
        played = []
    else:
        straight = not anim.use_nla or all(track.mute for track in tracks)
        blend = "REPLACE" if straight else anim.action_blend_type
        played = [(anim.action, getattr(anim.action_slot, "handle", None), blend, False)]
    job = getattr(rig, "kinema_job_action", None)
    if job is not None:
        # Read whether its strips play or not: Generate writes to it regardless.
        played.append((job, getattr(strips._slot(rig), "handle", None), "REPLACE", False))
    played += [
        (
            strip.action,
            getattr(getattr(strip, "action_slot", None), "handle", None),
            strip.blend_type,
            _strip_modified(strip),
        )
        for track in _played_tracks(anim)
        for strip in track.strips
        if not strip.mute
    ]
    seen = set()
    for action, handle, blend, modified in played:
        if action is None or (action.name, handle, blend, modified) in seen:
            continue
        seen.add((action.name, handle, blend, modified))
        if getattr(action, "layers", None) and handle is None:
            continue  # A slotted action with no slot animates nothing here.
        curves = [
            curve
            for container in _iter_fcurve_containers(action, handle)
            for curve in container
            if curve.data_path == path
            and not curve.mute
            and not getattr(curve.group, "mute", False)
        ]
        # Held to Root's own value, or added to it, relative to Root's size; a
        # factor it's multiplied by has no size, so relative to 1.
        if blend == "REPLACE":
            unchanged, basis = now, size
        elif blend in ("ADD", "SUBTRACT"):
            unchanged, basis = [0.0] * 3, size
        else:
            unchanged, basis = [_LEAVES_AS_IS[blend]] * 3, 1.0
        # A strip's own modifiers reshape every curve in it after the keys.
        if curves and modified:
            return f'keyed in "{action.name}"'
        if not all(_holds(curve, unchanged[curve.array_index], basis) for curve in curves):
            return f'keyed in "{action.name}"'
    return None


def _strip_modified(strip) -> bool:
    """Whether ``strip`` has modifiers of its own, reshaping every curve in it."""
    return bool(len(strip.modifiers))


def _played_tracks(anim) -> list:
    """The NLA tracks Blender plays: none with the NLA off; the soloed ones,
    muted or not, where any is; otherwise those not muted."""
    if not anim.use_nla:
        return []
    tracks = list(anim.nla_tracks)
    if any(track.is_solo for track in tracks):
        return [track for track in tracks if track.is_solo]
    return [track for track in tracks if not track.mute]


# What a curve laid over Root's scale holds to leave it as it is, by blend.
_LEAVES_AS_IS = {"ADD": 0.0, "SUBTRACT": 0.0, "MULTIPLY": 1.0, "COMBINE": 1.0}

# Interpolations that stay between their keys: elastic and back easing swing
# past them, even between keys and handles all at one value.
_BETWEEN_KEYS = {"CONSTANT", "LINEAR", "BEZIER"}


def _holds(curve, value_now: float, size: float) -> bool:
    """Whether ``curve`` holds Root's scale at ``value_now``, sign included:
    every key, handle and sample within ROOT_SCALE_TOLERANCE of it, relative
    to ``size``, nothing modifying it, and nothing easing between keys."""
    if len(curve.modifiers):
        return False
    if any(point.interpolation not in _BETWEEN_KEYS for point in curve.keyframe_points[:-1]):
        return False
    values = [
        value
        for point in curve.keyframe_points
        for value in (point.co[1], point.handle_left[1], point.handle_right[1])
    ]
    values += [point.co[1] for point in curve.sampled_points]
    return all(abs(value - value_now) <= ROOT_SCALE_TOLERANCE * size for value in values)


def _plan(rig):
    """The rig's job, and None; or None, and why there is none: a warning for an
    overlap, which only the user can resolve, and an error for the rest, a Root
    scaled unevenly included (see :func:`uneven_root`)."""
    uneven = uneven_root(rig)
    if uneven:
        return None, Outcome(False, "ERROR", f"{uneven}. Nothing was generated or checked")
    try:
        return job_plan(rig), None
    except MotionsOverlap as exc:
        return None, Outcome(False, "WARNING", f"{exc}. Nothing was generated or checked")
    except WaypointError as exc:
        return None, Outcome(False, "ERROR", str(exc))


def _target_channels(rig, ik_name):
    if not ik_name:
        return set()
    goal = rig.pose.bones[ik_name]
    return {
        (goal.path_from_id(prop), axis)
        for prop, count in (("location", 3), ("rotation_quaternion", 4))
        for axis in range(count)
    }


SWITCH = (builder.PROP_IK_ENABLED, 0)
PROP_TARGET_SPANS = "kinema_generated_target_spans"
PROP_ACTION_RANGE = "kinema_generated_action_range"
PROP_JOINT_KEYS = "kinema_generated_joint_keys"


def joint_signatures(rig, bones, first, last):
    """Fingerprint only the joints actually written by Generate or Optimize."""
    containers = list(before_optimize.write_containers(rig))
    ranges = (_action_span(rig, first, last),)
    return {
        bone.name: _key_signature(containers, {joint_channel(bone): ranges})
        for bone in bones
    }


def _legacy_intact(rig):
    """Match the 0.7.0 hash, including all joint axes and the extra switch frame."""
    if PROP_ACTION_RANGE in rig or not rig.kinema_generated_keys:
        return False
    first, last = rig.kinema_generated_range
    if first > last:
        return False
    channels = {SWITCH} | _target_channels(rig, ik_bone_name(rig))
    for bone in builder.joint_bones(rig):
        for prop in ("location", "rotation_euler"):
            channels.update((bone.path_from_id(prop), axis) for axis in range(3))
    # Legacy tweak mode hashed the scene interval followed by the mapped one.
    span = (first, last)
    signature = _fingerprint(rig, dict.fromkeys(channels, (span,)))
    mapped = _action_span(rig, first, last)
    if mapped != span:
        signature += _fingerprint(rig, dict.fromkeys(channels, (mapped,)))
    return signature == rig.kinema_generated_keys


def recorded_joints(rig):
    """Upgrade intact old jobs in memory without claiming any new hand keys."""
    if PROP_JOINT_KEYS in rig:
        return dict(rig[PROP_JOINT_KEYS])
    if _legacy_intact(rig):
        return joint_signatures(rig, builder.joint_bones(rig), *rig.kinema_generated_range)
    return {}


def _job_bones(rig, ranges):
    """Free arm joints follow the job. A hand-keyed gripper or held rail
    keeps its curve. Without hand edits it follows the taught waypoints,
    including on regeneration where we recognize our own previous keys.
    """
    bones = list(builder.joint_bones(rig))
    chain = chain_from_rig(rig, _tool_bone(rig))
    if chain is None:
        return bones
    free = {name for name in chain.bone_names if not rig.pose.bones[name].kinema_ik_hold}
    containers = list(before_optimize.write_containers(rig))
    written = recorded_joints(rig)
    result = []
    for bone in bones:
        if bone.name not in free:
            keys = _key_signature(containers, {joint_channel(bone): ranges})
            if keys and keys != written.get(bone.name):
                continue
        result.append(bone)
    return result


def _blocked_channels(rig, bones, channels):
    """Refuse before clearing. Blender silently skips insertion on locked curves."""
    names = {joint_channel(b): b.name for b in bones}
    names[SWITCH] = "Live IK"
    target = ik_bone_name(rig)
    groups = {b.name for b in bones}
    if channels.keys() & _target_channels(rig, target):
        groups.add(target)
    blocked = set()
    for container in before_optimize.write_containers(rig):
        for curve in container:
            group = curve.group
            disabled = group is not None and (group.lock or group.mute)
            if disabled and group.name in groups:
                blocked.add(group.name)
            channel = curve.data_path, curve.array_index
            if channel not in channels:
                continue
            # Cycles repeats the authored interval without changing its interior.
            altered = any(not m.mute and m.type != "CYCLES" for m in curve.modifiers)
            if disabled or curve.lock or curve.mute or curve.sampled_points or altered:
                blocked.add(names.get(channel, target))
    return sorted(blocked)


def _target_spans(rig, plan, placement=None):
    """Where Generate keys a target. Preview moving holds without sampling the scene."""
    def linear(span):
        if placement is not None:
            return keyed_as(span, placement) == MOVE_LINEAR
        if span.move == MOVE_LINEAR:
            return True
        if not is_still(span):
            return False
        reference = references.reference_of(rig, span.end)
        return references.root_may_move(rig) or (reference is not None and (
            before_optimize.playing_before(rig) or any(
                references.may_move(obj, span.start_frame, span.end_frame)
                for obj in (rig, reference)
            )
        ))

    return tuple(_action_span(rig, s.start_frame, s.end_frame) for s in plan if linear(s))


def _old_targets(rig):
    if PROP_ACTION_RANGE in rig:
        frames = iter(rig.get(PROP_TARGET_SPANS, ()))
        return tuple(zip(frames, frames, strict=True))
    # Older files only have the motion check and the trailing switch.
    old = _generated_range(rig)
    if old is None:
        return ()
    spans = tuple(
        _action_span(rig, check.start_frame, check.end_frame)
        for check in rig.kinema_motion_check if check.move == MOVE_LINEAR
        and old[0] <= check.start_frame <= check.end_frame <= old[1]
    )
    if not spans and old[1] < rig.kinema_generated_range[1]:
        return (_action_span(rig, *old),)
    return spans


def _generated_channels(rig, bones, ranges, targets):
    """Map each keyed channel to the Action intervals it can replace."""
    channels = dict.fromkeys({joint_channel(b) for b in bones} | {SWITCH}, ranges)
    if targets:
        channels.update(dict.fromkeys(_target_channels(rig, ik_bone_name(rig)), targets))
    return channels


def _generated_range(rig) -> tuple[int, int] | None:
    """Motion frames of the last generation, excluding switch-only guards."""
    stored = getattr(rig, "kinema_generated_range", None)
    if stored is None:
        return None
    first, last = int(stored[0]), int(stored[1])
    if last < first:
        return None
    if PROP_ACTION_RANGE not in rig and last > first:
        # 0.7.0 counted the final switch as a motion frame. Either the
        # target or the switch can since have been deleted. A matching
        # Linear check can corroborate the remaining key, but never proves
        # the boundary on its own: a check can be rerun on another plan.
        checks = rig.kinema_motion_check
        checked = (
            bool(checks) and checks[0].start_frame == first
            and checks[-1].end_frame == last - 1 and checks[-1].move == MOVE_LINEAR
        )
        containers = list(before_optimize.write_containers(rig))
        targets = _target_channels(rig, ik_bone_name(rig))

        def keyed(channels, frame):
            time = _action_span(rig, frame, frame)[0]
            return any(
                point.co.x == time for bag in containers for curve in bag
                if (curve.data_path, curve.array_index) in channels
                for point in curve.keyframe_points
            )

        switch = keyed({SWITCH}, last)
        target = keyed(targets, last - 1)
        if (switch and target) or (checked and (switch or target)):
            last -= 1
    return first, last


def _intervals(old, new):
    """Inclusive job intervals. Never claim the gap between two jobs."""
    if old is None:
        return (new,)
    (a, b), (c, d) = sorted((old, new))
    if c <= b:  # Even adjacent integer frames can have a hand-keyed subframe between them.
        return ((a, max(b, d)),)
    return ((a, b), (c, d))


def _inside(frame, ranges):
    return any(a <= frame <= b for a, b in ranges)


def _action_span(rig, first, last):
    # Generate exits a job strip, but stays inside a user's tweaked strip.
    if _tweaked_action(rig):
        return tuple(sorted(action_frame(rig, f) for f in (first, last)))
    return first, last


def _old_span(rig):
    old = _generated_range(rig)
    if old is None:
        return None
    if PROP_ACTION_RANGE in rig:
        return tuple(rig[PROP_ACTION_RANGE])
    return _action_span(rig, *old)


def _key_signature(containers, channels=None, skip_switches=()):
    """Keys Generate would clear, independent of selection and curve order.

    Auto and Vector handles follow neighbouring keys, even ones outside the job.
    Only record handle positions the animator controls directly.
    """
    curves = []
    manual = {"FREE", "ALIGNED"}
    for container in containers:
        for curve in container:
            channel = curve.data_path, curve.array_index
            if channels is not None and channel not in channels:
                continue
            keys = []
            for point in curve.keyframe_points:
                if channels is not None and not _inside(point.co[0], channels[channel]):
                    continue
                if curve.data_path == builder.PROP_IK_ENABLED and point.co[0] in skip_switches:
                    continue
                left, right = point.handle_left_type, point.handle_right_type
                keys.append((
                    tuple(point.co), point.type, point.interpolation, point.easing,
                    point.back, point.amplitude, point.period, left, right,
                    tuple(point.handle_left) if left in manual else None,
                    tuple(point.handle_right) if right in manual else None,
                ))
            # Include sampled or modifier-only channels in the preview.
            if not keys and curve.keyframe_points:
                continue
            samples = tuple(tuple(p.co) for p in curve.sampled_points)
            modifiers = tuple(references._modifier(m) for m in curve.modifiers)
            if keys or samples or modifiers:
                group = curve.group
                data = (
                    curve.data_path, curve.array_index, keys, samples,
                    curve.mute, curve.extrapolation, curve.auto_smoothing, modifiers,
                    (group.name, group.mute) if group is not None else None,
                )
                curves.append(hashlib.sha1(repr(data).encode()).digest())
    return hashlib.sha1(b"".join(sorted(curves))).hexdigest() if curves else ""


def _tweaked_action(rig):
    """The user's strip keeps its own time. Generate exits a job strip first."""
    anim = rig.animation_data
    return anim is not None and anim.use_tweak_mode and not strips.tweaking(rig)


# Generate and Optimize own only the switches they actually added outside
# the job. A neighbouring FK key or a hand-edited switch stays the user's.
PROP_SWITCHES = "kinema_generated_switches"


def _switch_signature(containers, time):
    return _key_signature(containers, {SWITCH: ((time, time),)})


def switch_edges(rig, first, last):
    """Existing switches at either guard frame, in Action time."""
    containers = list(own_fcurve_containers(rig))
    edges = {}
    for frame in (first - 1, last + 1):
        time = action_frame(rig, frame)
        signature = _switch_signature(containers, time)
        if signature:
            edges[str(time)] = signature
    return edges


def _fingerprint(rig, channels):
    containers = list(before_optimize.write_containers(rig))
    skip = set()
    changed = False
    for key, saved in rig.get(PROP_SWITCHES, {}).items():
        frame = float(key)
        if _inside(frame, channels[SWITCH]):
            if _switch_signature(containers, frame) == saved:
                skip.add(frame)
            else:
                changed = True
    # A deleted switch leaves no key to hash.
    return ("!" if changed else "") + _key_signature(containers, channels, skip)


def written_keys(rig, first, last):
    """Read the job and any hand keys strips.editing will merge into it."""
    low, high = _action_span(rig, first, last)
    ranges = ((low, high),)
    targets = tuple(
        (max(low, a), min(high, b)) for a, b in _old_targets(rig) if a <= high and b >= low
    )
    channels = _generated_channels(rig, _job_bones(rig, ranges), ranges, targets)
    return _fingerprint(rig, channels)


def _preview_spans(rig):
    """The motion plan without changing the file.

    No job_plan here. It can convert old jobs and sync markers, and cancelling
    the confirmation must leave the file, the strips and playback as they were.
    """
    try:
        if rig.kinema_job_version < JOB_VERSION and not rig.kinema_motions:
            return spans(rig.kinema_waypoints)
        return plan_motions(_as_played(rig)[0], rig.kinema_waypoints).spans
    except WaypointError:
        return []  # Generate itself reports the refusal.


def _key_times(rig, strip, frame):
    """Scene bounds for an Action key on a tweaked strip."""
    # Animated strip time can revisit a key even with a single repeat.
    # There is no unique inverse, so warn over the whole strip.
    if strip is not None and strip.use_animated_time:
        return strip.frame_start, strip.frame_end
    scene = rig.animation_data.nla_tweak_strip_time_to_scene(frame)
    if strip is None or strip.repeat <= 1:
        return scene, scene
    # Blender maps to the first cycle (the last when reversed). Count only
    # occurrences that fit, including a partial cycle at the far end.
    length = (strip.action_frame_end - strip.action_frame_start) * strip.scale
    if length <= 0 or not strip.action_frame_start <= frame <= strip.action_frame_end:
        return scene, scene
    room = scene - strip.frame_start if strip.use_reverse else strip.frame_end - scene
    cycles = min(math.ceil(strip.repeat) - 1, max(0, math.floor(room / length + 1e-6)))
    if strip.use_reverse:
        return scene - cycles * length, scene
    return scene, scene + cycles * length


def replacement_range(rig, plan=None):
    """Bounds for the confirmation. Compare only keys in the actual intervals."""
    if plan is None:
        plan = _preview_spans(rig)
    if not plan:
        return None
    new = plan[0].start_frame, plan[-1].end_frame
    ranges = _intervals(_old_span(rig), _action_span(rig, *new))
    targets = _old_targets(rig) + _target_spans(rig, plan)
    channels = _generated_channels(rig, _job_bones(rig, ranges), ranges, targets)
    copy = before_optimize.kept(rig)
    edited = _fingerprint(rig, channels) != rig.kinema_generated_keys
    if not edited and (copy is None or not before_optimize.copy_changed(copy)):
        return None
    spans = _intervals(_generated_range(rig), new)
    first, last = spans[0][0], spans[-1][1]
    if edited and _tweaked_action(rig):
        # Replacing one Action key can affect several playback occurrences.
        # Extend only the warning, never the intervals used to clear keys.
        strip = strips.tweaked_strip(rig)
        for bag in before_optimize.write_containers(rig):
            for curve in bag:
                owned = channels.get((curve.data_path, curve.array_index), ())
                for point in curve.keyframe_points:
                    if _inside(point.co.x, owned):
                        low, high = _key_times(rig, strip, point.co.x)
                        first, last = min(first, math.floor(low)), max(last, math.ceil(high))
    return first, last


def _clear_generated(rig, channels):
    """Clear only job channels and intact generated switch guards."""
    containers = list(own_fcurve_containers(rig))
    guards = {
        float(key) for key, saved in rig.get(PROP_SWITCHES, {}).items()
        if _switch_signature(containers, float(key)) == saved
    }
    old = _generated_range(rig)
    if old and old[1] < rig.kinema_generated_range[1]:
        # Older files have no per-switch signature. Only retire their
        # trailing guard when the original whole-job fingerprint matches.
        if _legacy_intact(rig):
            guards.add(action_frame(rig, old[1] + 1))
    if PROP_SWITCHES in rig:
        del rig[PROP_SWITCHES]
    for container in containers:
        for curve in list(container):
            if (curve.data_path, curve.array_index) not in channels:
                continue
            ranges = channels[curve.data_path, curve.array_index]
            switch = curve.data_path == builder.PROP_IK_ENABLED
            for point in reversed(list(curve.keyframe_points)):
                frame = point.co.x
                if _inside(frame, ranges) or (switch and frame in guards):
                    curve.keyframe_points.remove(point)
            if not curve.keyframe_points:
                container.remove(curve)
            else:
                curve.update()


def _key_job_switches(rig, plan, placement, stops):
    """Boolean curves hold towards increasing Action time, even in reverse."""
    changes = {}
    for span in plan:
        changes[span.start_frame] = keyed_as(span, placement) == MOVE_LINEAR
        if id(span) in stops:
            changes[stops[id(span)][0]] = False
            changes[span.end_frame] = True
    last = plan[-1].end_frame
    reverse = action_frame(rig, plan[0].start_frame) > action_frame(rig, last)
    starts = list(changes)
    for index, start in enumerate(starts):
        # In reverse, key the last included scene frame of each run.
        frame = start
        if reverse:
            frame = starts[index + 1] - 1 if index + 1 < len(starts) else last
        rig.kinema_ik_enabled = changes[start]
        rig.keyframe_insert(data_path=builder.PROP_IK_ENABLED, frame=frame)


def _switch_guards(rig, first, last, starts_linear, ends_linear):
    """Read surviving switch animation before keying the job."""
    low, high = _action_span(rig, first, last)
    before, after = action_frame(rig, first - 1), action_frame(rig, last + 1)
    if before > after:
        # Work in increasing Action time. A reversed strip swaps both
        # the neighbouring frames and the switches at the ends of the job.
        before, after = after, before
        starts_linear, ends_linear = ends_linear, starts_linear
    keys = sorted(
        (p.co.x, bool(p.co.y))
        for container in own_fcurve_containers(rig) for curve in container
        if curve.data_path == builder.PROP_IK_ENABLED
        for p in curve.keyframe_points
    )
    guards = {}
    # Boolean curves hold the last key, extrapolating the first one
    # backwards if there are no earlier keys. Only an unkeyed rig defaults
    # to FK. Never overwrite an existing neighbouring switch.
    previous = [value for frame, value in keys if frame < low]
    restore = previous[-1] if previous else bool(keys and keys[0][1])
    if starts_linear != restore and not previous:
        guards[before] = restore
    if ends_linear != restore and not any(high < f <= after for f, _ in keys):
        guards[after] = restore
    return guards


def _write_guards(rig, guards):
    if not guards:
        return
    containers = list(own_fcurve_containers(rig))
    curve = next(c for bag in containers for c in bag if c.data_path == builder.PROP_IK_ENABLED)
    for frame, value in guards.items():
        curve.keyframe_points.insert(frame, float(value))
    curve.update()
    rig[PROP_SWITCHES] = {str(f): _switch_signature(containers, f) for f in guards}


def _set_linear_interpolation(rig, ik_name, targets):
    """Only newly keyed target transforms should play at a steady speed."""
    if not targets:
        return
    channels = _target_channels(rig, ik_name)
    for container in own_fcurve_containers(rig):
        for curve in container:
            if (curve.data_path, curve.array_index) not in channels:
                continue
            for point in curve.keyframe_points:
                if _inside(point.co.x, targets):
                    point.interpolation = "LINEAR"
            curve.update()


def _shape_joint_keys(rig, plan, joint_ends, placement, bones) -> None:
    """Give the keys of joint moves the curve those moves are timed for.

    Blender keys from Python with Auto Clamped handles whatever the
    preferences say, and those slope a key by its neighbours alone: a short
    move into a long one the same way went 1.72 times its average speed, where
    :func:`~kinema.rig.velocity.frames_to_move` times a joint move for 1.5.
    Instead each key's handles lie a third of the way to its neighbours, at
    :func:`~kinema.rig.velocity.through_slope`: flat where the joint turns
    back, holds or has no key beyond, where the job starts, ends or a motion
    stops, and at both ends of the joint move across a gap, which Resolve
    Overlaps sizes stopping at each, mimic joints held at a limit part-way
    included (:func:`~kinema.rig.velocity.frames_along`); else carrying the
    joint through the waypoint as fast as neither move it joins goes past its
    timing, at Blender's own slope where that is no faster: a run of even moves
    keeps the near-steady pace Blender gives it.

    Leave keys outside the job and keys belonging only to lines to Blender,
    except for stops and gap moves. Where a joint move meets a line the
    shared key still sets the timing of the joint move. Stop there as
    the line's IK can reverse any joint, whatever its taught ends suggest (#219).
    """
    if not plan:
        return

    # In the time of the keys: a strip of the user's tweaked in the NLA holds
    # them in its own, which keyframe_insert maps scene frames into.
    def at(frame):
        return action_frame(rig, frame)

    def among(frame, frames):
        return any(abs(frame - other) < 1e-3 for other in frames)

    first, last = sorted((at(plan[0].start_frame), at(plan[-1].end_frame)))
    # Flat even where a line touches them: a motion's stop, and the gap move's ends.
    held = [at(span.end_frame) for span in plan if span.stop] + [
        at(frame) for span in plan if span.made == MADE_BRIDGE
        for frame in (span.start_frame, span.end_frame)
    ]
    flat = [first, last, *held]
    shaped = held + [at(frame) for frame in joint_ends]
    lined = [
        sorted((at(span.start_frame), at(span.end_frame)))
        for span in plan
        if keyed_as(span, placement) == MOVE_LINEAR
    ]
    wanted = {joint_channel(pose_bone) for pose_bone in bones}
    for container in own_fcurve_containers(rig):
        for curve in container:
            if (curve.data_path, curve.array_index) not in wanted:
                continue
            curve.update()  # Blender's own handles, for each key's own slope.
            points = sorted(curve.keyframe_points, key=lambda point: point.co[0])
            keys = [(float(point.co[0]), float(point.co[1])) for point in points]
            natural = [_handle_slope(point) for point in points]
            for index, point in enumerate(points):
                frame, value = keys[index]
                if not first - 1e-3 <= frame <= last + 1e-3:
                    continue
                on_line = any(a - 1e-3 <= frame <= b + 1e-3 for a, b in lined)
                if on_line and not among(frame, shaped):
                    continue
                before = keys[index - 1] if index else None
                after = keys[index + 1] if index + 1 < len(keys) else None
                slope = (
                    0.0 if on_line or among(frame, flat)
                    else through_slope(before, keys[index], after, natural[index])
                )
                point.interpolation = "BEZIER"
                point.handle_left_type, point.handle_right_type = "FREE", "FREE"
                left = (frame - before[0]) / 3.0 if before else 1.0
                right = (after[0] - frame) / 3.0 if after else 1.0
                point.handle_left = (frame - left, value - slope * left)
                point.handle_right = (frame + right, value + slope * right)
            curve.update()


def _handle_slope(point) -> float:
    """The slope of a key's handles, per frame: its right one's, or its left's
    where the right one is level with the key in time."""
    for (x, y), sign in ((point.handle_right, 1.0), (point.handle_left, -1.0)):
        run = (x - point.co[0]) * sign
        if run > 1e-9:
            return (y - point.co[1]) * sign / run
    return 0.0


def _handlers_suspended():
    from .. import handlers

    return handlers.suspended()


classes = (
    KinemaWaypoint,
    KinemaMotion,
    KinemaMoveCheck,
    KINEMA_OT_add_waypoint,
    KINEMA_OT_update_waypoint,
    KINEMA_OT_goto_waypoint,
    KINEMA_OT_remove_waypoint,
    KINEMA_OT_add_motion,
    KINEMA_OT_remove_motion,
    KINEMA_OT_resolve_overlaps,
    KINEMA_OT_generate_motion,
    KINEMA_OT_check_motion,
)


def register_props() -> None:
    bpy.types.Object.kinema_waypoints = CollectionProperty(type=KinemaWaypoint)
    bpy.types.Object.kinema_motions = CollectionProperty(type=KinemaMotion)
    bpy.types.Object.kinema_active_motion = IntProperty(
        name="Active Motion", description="Row highlighted in the Motions list",
        default=0, min=0,
    )
    # 0 in a file saved before motions: see convert_saved_before_motions.
    bpy.types.Object.kinema_job_version = IntProperty(name="Job Version", default=0)
    # Where recording goes on from: the last waypoint recorded, and its frame.
    bpy.types.Object.kinema_last_recorded = StringProperty(name="Last Recorded", default="")
    bpy.types.Object.kinema_last_recorded_frame = IntProperty(
        name="Last Recorded Frame", default=0
    )
    # Why a job saved before motions made none: see convert_saved_before_motions.
    bpy.types.Object.kinema_unconverted = StringProperty(name="Not Converted", default="")
    # The last motion check, one row per move. Kept on the rig so it survives a
    # save, and replaced whole by the next Generate Motion or Check Motion.
    bpy.types.Object.kinema_motion_check = CollectionProperty(type=KinemaMoveCheck)
    # The job those rows describe, as job_signature() saw it then.
    bpy.types.Object.kinema_motion_check_job = StringProperty(
        name="Checked Job",
        description="Fingerprint of the waypoints the motion check measured",
        default="",
    )
    # What the last generation covered, so the next one can clear its own
    # leavings even where the new job no longer reaches. Empty when last < first.
    # The action holding the job's keys, once laid out as NLA strips: see
    # ops/strips.py. None while the job is in the active action.
    bpy.types.Object.kinema_job_action = PointerProperty(
        name="Job Action",
        type=bpy.types.Action,
        description="The action Kinema's job strips show",
    )
    bpy.types.Object.kinema_generated_range = IntVectorProperty(
        name="Generated Range",
        description="First and last motion frames, excluding neighbouring Live IK switches",
        size=2,
        default=(0, -1),
    )
    bpy.types.Object.kinema_generated_keys = StringProperty(
        name="Generated Keys",
        description="Fingerprint of the keys last written by Generate or Optimize Motion",
        options={"HIDDEN"},
    )
    # The waypoints that range was generated from, as job_signature() saw them.
    bpy.types.Object.kinema_generated_job = StringProperty(
        name="Generated Job",
        description="Fingerprint of the waypoints the last Generate Motion keyed",
        default="",
    )
    # The motions with Stop ticked it generated, as stop_signature() saw them.
    bpy.types.Object.kinema_generated_stops = StringProperty(
        name="Generated Stops",
        description="The motions with Stop ticked when Generate Motion last keyed them",
        default="",
    )
    # The job fingerprint again, as Optimize Motion last wrote it: Check Again
    # estimates the frames a move needs only there.
    bpy.types.Object.kinema_optimized_job = StringProperty(
        name="Optimized Job",
        description="Fingerprint of the waypoints the last Optimize Motion keyed",
        default="",
    )
    bpy.types.Object.kinema_active_waypoint = IntProperty(
        name="Active Waypoint",
        description="Row highlighted in the Waypoints list",
        default=0,
        min=0,
    )


def unregister_props() -> None:
    del bpy.types.Object.kinema_waypoints
    del bpy.types.Object.kinema_motions
    del bpy.types.Object.kinema_active_motion
    del bpy.types.Object.kinema_job_version
    del bpy.types.Object.kinema_last_recorded
    del bpy.types.Object.kinema_last_recorded_frame
    del bpy.types.Object.kinema_unconverted
    del bpy.types.Object.kinema_motion_check
    del bpy.types.Object.kinema_motion_check_job
    del bpy.types.Object.kinema_generated_range
    del bpy.types.Object.kinema_generated_keys
    del bpy.types.Object.kinema_generated_job
    del bpy.types.Object.kinema_generated_stops
    del bpy.types.Object.kinema_job_action
    del bpy.types.Object.kinema_optimized_job
    del bpy.types.Object.kinema_active_waypoint
