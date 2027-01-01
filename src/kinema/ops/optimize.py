"""Optimize Motion: the generated job solved again as one trajectory within its limits (#45).

Under Generate Motion in the Waypoints panel. It plays the job as Generate
Motion keyed it, solves every frame of it at once (``solver/trajectory.py``),
and keys the result: every free joint on every frame, with live IK keyed off.
A free joint is one on the chain to the TCP that isn't held. Then it checks
the job again, so the Motion Check shows what now plays.

**What it keeps.** The tool at each waypoint, in the configuration taught
there, and on each linear move's line. The first and last frames exactly, with
the robot at rest before and after, as playback has it. Held joints, and
joints the tool doesn't hang from, such as a gripper's, stay as the job has
them.

**What it changes.** The rest, within each joint's range, top speed and
acceleration limit, as smoothly as those leave room for, and clear of the
obstacles. With capsules fitted and obstacles in the scene, every capsule is
kept the rig's Keep Clear By from every obstacle on every frame, where the
waypoints and lines leave room: the arm takes another way round, or another
elbow, where it can. It is a cost, as the limits are, and a weak one: where
the job itself runs into an obstacle, the job wins, and the Motion Check says
where (``solver/trajectory.py``). A linear move's pace along its line, too
(#170): the tool stays on the line and turns as its place on it says, but how
far along it is on each frame is the solve's, which eases it in and out where
the line meets the moves either side, under the rig's TCP Speed Limit. A line
shorter than ``trajectory.SHORTEST_LINE``, a turn in place, keeps Generate
Motion's pace: there is no line to read the tool's place off. A move that can't
keep within its limits in the frames it has comes out as close as it gets,
and the Motion Check says about how many frames it needs. A linear move whose
line runs a joint into its limit can't be kept to in any number of frames, and
is refused before compiling, named as Generate Motion names it (#75).

**Regenerating replaces it.** The keys are in the range Generate Motion owns,
so the next Generate Motion clears them as it clears its own. It optimises the
job only while that still follows the waypoints: after an edit, generate it
again first.

**It traces the job before and after,** with Trace Before and After on, as
Trace Tool does, over the job's frames (``ops/trace.py``): before, once its
checks have passed, and after, once the keys are written. The pair is kept only
then, in place of the last Optimize's, so a refused, abandoned or stale
Optimize adds or replaces none. Each plays the job as playback does, before with
live IK solving its linear moves and after on the keys Optimize wrote, so they
add to the time it takes, and the report says how much.

**It keeps the job as it was,** in a copy of its action, before it writes:
Revert Optimize puts it back, and Play Before Optimize plays it in its place
(``ops/before_optimize.py``). Play Before Optimize is turned off first, so it
optimizes the job as optimized, not the copy.

**Blender stays live.** From the panel it runs modal: the solve goes to JAX,
which works on threads of its own, and a timer looks for the result. Esc
abandons it, writing nothing. The first solve for a robot and a job length
compiles first, and that does hold Blender up: seconds, and longer on a slow
machine with nothing in the compile cache. Run from a script, the operator
waits for the result instead.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, replace

import bpy
import numpy as np
from bpy.props import BoolProperty, FloatProperty
from bpy.types import Operator

from ..rig import builder, motion_check
from ..rig.waypoints import MOVE_JOINT, MOVE_LINEAR, MotionsOverlap, WaypointError
from ..solver import manager, trajectory
from ..solver.base import SolverError
from ..ui.panel import active_rig
from . import before_optimize, playback, references, strips
from . import collision as collision_ops
from . import trace as trace_ops
from . import waypoints as wp
from .ik import (
    _key_switch_off,
    ik_switch_is_animated,
    key_joint_value,
    own_fcurve_containers,
    set_joint_value,
)
from .velocity import acceleration_limit_of, limit_of

#: Seconds between looks at whether a dispatched solve has finished.
POLL = 0.05

#: Rigs being optimised, by identity. The panel shows them as busy, and they can't
#: be optimised twice at once.
_running: set[int | str] = set()


def optimizing(rig) -> bool:
    return rig is not None and manager.rig_identity(rig) in _running


class Refused(Exception):
    """Why a job can't be optimised, in words for the user."""

    #: How it is reported: a layout only the user can fix is a warning.
    kind = "ERROR"


class Overlapping(Refused):
    """Motions that overlap: a warning, as Generate Motion and Check Motion give it."""

    kind = "WARNING"


@dataclass
class Job:
    """One Optimize Motion, from reading the job to writing the result."""

    #: The rig's, which a rename while it solves leaves alone.
    identity: int | str
    #: The waypoints as they were read, to check they haven't changed since.
    signature: str
    #: The robot as it was read, likewise: see :func:`model_signature`.
    model: tuple
    first: int
    last: int
    problem: trajectory.Problem
    robot: object
    optimizer: trajectory.Optimizer
    #: (joint bone name, column in PyRoki's actuated vector) for every joint
    #: the solve may move: the result is keyed on these and no others.
    free: list[tuple[str, int]]
    #: Moves the Motion Check flagged before, or None if it wasn't current.
    flagged_before: int | None
    pending: trajectory.Pending | None = None
    #: Set once keys start being written: from then on, a failure still has to
    #: end in an undo step, which only a finished operator gets.
    writing: bool = False
    compile_seconds: float = 0.0
    solve_started: float = 0.0
    #: The rows of each move, ``(first, last)``, between the frames the robot
    #: is pinned on: what a pair is conceded over (``trajectory.conceded``).
    stretches: tuple = ()
    #: Solves dispatched, and the iterations of those finished before the last.
    solves: int = 0
    iterations: int = 0
    #: Whether the last solve asked less of some pair than Keep Clear By.
    conceded: bool = False
    #: Taught capsule endpoints in world space, in the solver's capsule order.
    segments: np.ndarray | None = None
    #: The unchanged first solve, until the eased alternative has been checked.
    original: tuple[trajectory.Problem, trajectory.Pending] | None = None
    #: The job traced as it played before, with Trace Before and After on: kept,
    #: with the trace after, once the keys are written.
    before: trace_ops.Traced | None = None


# --------------------------------------------------------------------------
# reading the job
# --------------------------------------------------------------------------
def _inside_its_blend(span, frame: int, plan, radii, placement) -> bool:
    """Whether the frame a line runs a joint into its limit on is inside the
    blend at its end, where the line doesn't hold the tool: Generate Motion's
    tool there within the radius of the waypoint. Its walk stops at the limit,
    so one met inside a blend at its start says nothing of the line after it,
    and is refused as for a line that blends nowhere. ``radii`` are
    :func:`waypoints.blend_radii`'s for ``plan``."""
    if span not in plan:
        return False
    radius = radii[plan.index(span)]
    if radius <= 0.0 or not span.start_frame < frame <= span.end_frame:
        return False
    start = np.array(wp.pose_of(span.start, placement, frame), dtype=float)[:3, 3]
    end = np.array(wp.pose_of(span.end, placement, frame), dtype=float)[:3, 3]
    share = (frame - span.start_frame) / (span.end_frame - span.start_frame)
    return float(np.linalg.norm((end - start) * (1.0 - share))) <= radius


def prepare(context, rig) -> Job:
    """Everything needed to optimise ``rig``'s job, read off it. Raises :class:`Refused`.

    Plays the job once, as the Motion Check does, for where it starts from,
    and once more, with Trace Before and After on, to trace it. Writes nothing,
    though it turns Play Before Optimize off, to read the job as optimized.
    """
    from . import takes

    if not rig.is_editable:
        raise Refused("Make the robot local to optimize motion")
    if takes.editing(rig):
        raise Refused(takes.RETURN)
    before_optimize.play_optimized(rig)
    uneven = wp.uneven_root(rig)
    if uneven:
        raise Refused(f"{uneven}. Nothing was optimized")
    try:
        job_plan = wp.job_plan(rig)
    except MotionsOverlap as exc:
        raise Overlapping(f"{exc}. Nothing was optimized") from exc
    except WaypointError as exc:
        raise Refused(str(exc)) from exc
    plan = job_plan.spans
    if job_plan.retimes or strips.out_of_step(rig):
        # The keys are still at the frames the strips were laid out at, and the
        # job plays other than they say: the solve would start from that.
        raise Refused(
            "A strip of the job was moved or scaled in the NLA editor: Generate Motion "
            "to lay the job out there, then optimize"
        )
    signature = wp.job_signature(rig)
    if not rig.kinema_generated_job:
        raise Refused("Generate Motion first: there's no job to optimize yet")
    # A blend changed since needs no keys of Generate Motion's.
    if rig.kinema_generated_job != wp.job_signature(rig, blending=False):
        raise Refused(
            "The waypoints or motions have changed since the job was generated: "
            "Generate Motion again, then optimize"
        )
    # A stop does, for the joints Optimize Motion holds: Generate Motion brings
    # them to rest there. A job generated before it recorded stops has none.
    if rig.kinema_generated_stops != wp.stop_signature(rig):
        raise Refused(
            "Stop is ticked or unticked on a motion since the job was generated, or "
            "the job is older than Generate Motion bringing joints to rest at a stop: "
            "Generate Motion again, then optimize"
        )
    solver, pyroki = _model(rig)
    placement = wp.place_job(context, rig, plan)
    if scale_error := wp.sampled_scale_problem(placement):
        raise Refused(f"{scale_error}. Nothing was optimized")
    # Before the compile, which is the slow part: the joint limits are kept, so
    # no trajectory keeps to a line that runs a joint into one. Walked by the
    # solver aimed at the tool, as the optimizer is.
    limited = wp.lines_into_limits(rig, plan, placement, solver)
    avoid_limit = bool(limited)
    if limited:
        radii = wp.blend_radii(plan, placement)
        limited = [
            found
            for found in limited
            if not _inside_its_blend(found[0], found[2], plan, radii, placement)
        ]
    if limited:
        moves = "; ".join(
            f"{wp.limit_text(rig, span, names, frame)}, so no motion within the limits "
            f"keeps to it: {wp.limit_remedy(rig, span)}"
            for span, names, frame, _ in limited
        )
        raise Refused(f"{moves}. Generate Motion once that's changed, then optimize")
    first, last = plan[0].start_frame, plan[-1].end_frame
    steering = steers_clear(rig, context.scene)
    if steering and collision_ops.capsules_stale(rig):
        raise Refused(
            "The meshes or the capsule counts have changed since the capsules were "
            "fitted: Fit Again, or untick Avoid Obstacles"
        )
    riding = capsule_links(rig, pyroki) if steering else None
    try:
        shape = None
        if riding is not None:
            count = len(collision_ops.obstacle_objects(context.scene))
            shape = (
                trajectory.padded(len(riding[0]), trajectory.CAPSULE_BUCKETS),
                trajectory.padded(count, trajectory.OBSTACLE_BUCKETS),
            )
        optimizer = trajectory.optimizer(
            manager.rig_identity(rig), solver.link_target[0], last - first + 1, shape
        )
    except SolverError as exc:
        raise Refused(str(exc)) from exc

    samples = wp.play_job(context, rig, plan)
    if samples is None:
        raise Refused("This rig has no tool bone to aim by")
    problem, free = assemble(
        rig, plan, samples, solver, pyroki, 1.0 / wp.scene_fps(context.scene), placement,
        detour=avoid_limit or riding is not None,
    )
    segments = None
    if riding is not None:
        segments = np.array([
            sample.segments[riding[0]] for sample in samples if first <= sample.frame <= last
        ])
        problem = replace(
            problem,
            collision=keep_clear(riding, samples, first, last, rig.kinema_keep_clear),
        )

    flagged_before = None
    # A script can edit dense keys and call Optimize before Blender sends
    # the Action update that invalidates the sidebar's cached digests.
    playback.forget()
    if (
        len(rig.kinema_motion_check) and rig.kinema_motion_check_job == signature
        and not playback.outdated(rig, context.scene)
    ):
        flagged_before = sum(1 for check in rig.kinema_motion_check if motion_check.problems(check))
    # Last, once nothing can refuse it: a trace isn't kept unless the keys are written.
    before = trace_ops.measure(context, rig, first, last) if rig.kinema_optimize_traces else None
    return Job(
        identity=manager.rig_identity(rig),
        signature=signature,
        model=model_signature(rig, context.scene),
        first=first,
        last=last,
        problem=problem,
        robot=pyroki.robot,
        optimizer=optimizer,
        free=free,
        flagged_before=flagged_before,
        segments=segments,
        stretches=tuple((span.start_frame - first, span.end_frame - first) for span in plan),
        before=before,
    )


#: The bone properties a joint's limits are read from.
_LIMIT_PROPS = (
    builder.PROP_LOWER, builder.PROP_UPPER, builder.PROP_VELOCITY, builder.PROP_ACCELERATION
)


def model_signature(rig, scene) -> tuple:
    """What a solve is set up from besides the waypoints, to tell whether it still holds.

    The joints, which of them are held, their limits, and the TCP; where the
    bones the solve doesn't move are: each held joint, and Root, which places
    the whole robot; the frame rate, which every speed and acceleration is
    measured by; the TCP Speed Limit, which a linear move is held under; and,
    while it keeps clear of obstacles, the capsules and whether they still fit
    the meshes, the obstacles, where the robot stands among them, and how far
    it keeps away.
    Blender stays live while a solve runs, so any of them can
    change before its result lands, and keying that result would then write a
    motion solved for another robot, for one standing elsewhere, or for frames
    of another length.
    """
    bones = builder.joint_bones(rig)
    joints = tuple(
        (
            pose_bone.name,
            bool(getattr(pose_bone, "kinema_ik_hold", False)),
            tuple(_number(pose_bone.bone.get(key)) for key in _LIMIT_PROPS),
        )
        for pose_bone in bones
    )
    unmoved = [pose_bone for pose_bone in bones if getattr(pose_bone, "kinema_ik_hold", False)]
    root = rig.pose.bones.get(builder.ROOT_BONE)
    if root is not None:
        unmoved.append(root)
    placed = tuple((pose_bone.name, _placement(rig, pose_bone)) for pose_bone in unmoved)
    fps = _number(wp.scene_fps(scene))
    tcp_limit = _number(getattr(rig, "kinema_tcp_speed_limit", 0.0))
    # What it keeps clear of, and by how much: the capsules, the obstacles and
    # where the robot stands among them. And whether the capsules still fit
    # the meshes: a solve isn't started on capsules that don't, nor written.
    clear = (
        (
            collision_ops.collision_state(rig, scene),
            _number(rig.kinema_keep_clear),
            collision_ops.capsules_stale(rig),
        )
        if steers_clear(rig, scene)
        else None
    )
    return joints, placed, fps, tcp_limit, clear, playback.tool_rest(rig)


def _placement(rig, pose_bone) -> tuple:
    """Where a bone the solve doesn't move is, as the solve read it.

    Its keys, where it has them: playback moves it on every frame, so its pose
    changes with the current frame while nothing the solve read did. Otherwise
    its pose, which playback leaves where it is.
    """
    prefix = pose_bone.path_from_id() + "."
    keys = tuple(
        (curve.data_path, curve.array_index, curve.mute)
        + tuple(
            _number(value)
            for point in curve.keyframe_points
            for vector in (point.co, point.handle_left, point.handle_right)
            for value in vector
        )
        for container in own_fcurve_containers(rig)
        for curve in container
        if curve.data_path.startswith(prefix)
    )
    if keys:
        return keys
    return tuple(_number(value) for row in pose_bone.matrix_basis for value in row)


def _number(value) -> float | None:
    return None if value is None else round(float(value), 9)


def _model(rig):
    """The rig's chain to its TCP, and the PyRoki model for it. Raises :class:`Refused`.

    Aimed at the TCP whatever IK's tip is: the waypoints are poses of the tool.
    """
    solver = manager.build_solver(rig, wp.ik_bone_name(rig), wp._tool_bone(rig))
    if solver is None or solver.link_target is None:
        raise Refused("This rig has no chain from its base to its tool bone to optimize")
    pyroki = solver.pyroki(rig)
    if pyroki is None:
        reason = solver.pyroki_error or "the PyRoki solver isn't available"
        raise Refused(f"Optimize Motion needs the PyRoki solver: {reason}")
    return solver, pyroki


def steers_clear(rig, scene) -> bool:
    """Whether Optimize Motion keeps ``rig`` clear of obstacles: it has both, and it's asked to."""
    return (
        bool(rig.kinema_avoid_obstacles)
        and bool(len(rig.kinema_capsules))
        and bool(collision_ops.obstacle_objects(scene))
    )


def capsule_links(rig, pyroki):
    """The rig's capsules on PyRoki's links: which, and their ends in its frame.

    Returns ``(which, links, a, b)``, or None with none to steer: where in
    ``capsules_of`` the capsules that move with the joints are, the index of
    the link each rides on, and its ends in that link's
    frame, (C, 3) each. A capsule rides on the link of the nearest joint bone
    at or above its own: a TCP's on the last joint's. One on a bone no joint
    moves, such as Root, can't be steered, and isn't. Raises :class:`Refused`
    if a link isn't in PyRoki's model, or its joint bone records no link frame.

    A link's frame is its joint bone's, turned by the correction recorded at
    import (``builder.PROP_LINK_CORRECTION``), as IK aims it: posed, the link
    is the bone's matrix times the correction, so a bone's point ``p`` is
    ``(M_joint C)^-1 M_bone p`` in it, at rest or in any pose.
    """
    names = list(pyroki.robot.links.names)
    bones = rig.data.bones
    kept, links, ends_a, ends_b = [], [], [], []
    for index, capsule in enumerate(collision_ops.capsules_of(rig)):
        bone = bones[capsule.bone]
        node = bone
        while node is not None and builder.PROP_CHILD_LINK not in node:
            node = node.parent
        if node is None:
            continue
        stored = node.get(builder.PROP_LINK_CORRECTION)
        if stored is None or len(stored) != 16:
            # Left out, the capsule would go through whatever is in its way.
            raise Refused(
                f"The capsules on {capsule.bone} ride {node.name}, which records no link "
                "frame to place them by: import the robot again, or untick Avoid Obstacles"
            )
        link = str(node[builder.PROP_CHILD_LINK])
        if link not in names:
            raise Refused(
                f"The capsules on {capsule.bone} ride {link}, which the solver's model "
                "doesn't have: Fit Again, or untick Avoid Obstacles"
            )
        correction = np.array([float(v) for v in stored]).reshape(4, 4)
        to_link = np.linalg.inv(_matrix(node.matrix_local) @ correction) @ _matrix(
            bone.matrix_local
        )
        kept.append(index)
        links.append(names.index(link))
        ends_a.append(to_link[:3, :3] @ capsule.a + to_link[:3, 3])
        ends_b.append(to_link[:3, :3] @ capsule.b + to_link[:3, 3])
    if not kept:
        return None
    return kept, np.array(links), np.array(ends_a), np.array(ends_b)


def keep_clear(riding, samples, first: int, last: int, distance: float) -> trajectory.Collision:
    """The capsules in ``riding`` kept ``distance`` from the obstacles as each frame had them.

    ``samples`` are the job as it played, with the obstacles and the robot's
    placement read on every frame. Nothing is asked on the job's first and
    last frames, which are pinned where they are.
    """
    which, links, a, b = riding
    own = [sample for sample in samples if first <= sample.frame <= last]
    kinds = np.array([trajectory.SHAPES.index(obstacle.kind) for obstacle in own[0].obstacles])
    frame = np.array([[obstacle.matrix for obstacle in sample.obstacles] for sample in own])
    # A sphere's radius first, a floor's nothing: three numbers each.
    size = np.array(
        [[np.resize(np.asarray(o.size, dtype=float), 3) for o in s.obstacles] for s in own]
    )
    # The widest each was over the job, in world space, as the check measures it.
    radius = np.max([sample.radii[which] for sample in own], axis=0)
    weight = np.ones(len(own))
    weight[0] = weight[-1] = 0.0
    return trajectory.Collision(
        link=links, a=a, b=b, radius=radius,
        placement=np.array([sample.placement for sample in own]),
        kind=kinds, frame=frame, size=size, weight=weight, keep_clear=float(distance),
    )


def _matrix(matrix) -> np.ndarray:
    return np.array([[matrix[r][c] for c in range(4)] for r in range(4)])


def assemble(
    rig, plan, samples, solver, pyroki, dt, placement=None, *, detour=False
) -> tuple[trajectory.Problem, list]:
    """The trajectory problem for ``plan``, starting from the job as ``samples`` played it.

    Returns the problem and the joints it may move, as :attr:`Job.free`.
    ``placement`` is where the waypoints are on each frame (``wp.place_job``):
    on an object that moves, the tool is aimed where the object has them then.
    """
    first, last = plan[0].start_frame, plan[-1].end_frame
    frames = range(first, last + 1)
    played = {sample.frame: sample.q for sample in samples}
    bones = builder.joint_bones(rig)
    column = {name: index for index, name in enumerate(pyroki.actuated_names)}
    columns = [column.get(pose_bone.name) for pose_bone in bones]
    dof = len(column)

    def full(values) -> np.ndarray:
        """Values in the rig's joint order, spread over PyRoki's actuated vector."""
        out = np.zeros(dof)
        for value, index in zip(values, columns, strict=False):
            if index is not None:
                out[index] = value
        return out

    q_job = np.array([full(played[frame]) for frame in frames])

    # The arm's own joints move; held ones, and any the tool doesn't hang from,
    # stay where the job has them.
    held = dict(zip(solver.chain.bone_names, manager.held_mask(rig, solver.chain), strict=True))
    free = [
        (name, column[name])
        for name in solver.chain.bone_names
        if name in column and not held[name]
    ]
    moving = np.zeros(dof, dtype=bool)
    moving[[index for _, index in free]] = True

    prior = q_job.copy()
    prior_weight = np.where(moving, trajectory.JOB_WEIGHT, trajectory.PIN_WEIGHT)
    prior_weight = np.repeat(prior_weight[None], len(frames), axis=0)
    # By frame: a waypoint two motions share is taught on each of their frames,
    # and a hold or a pause on every frame of it.
    taught = {}
    for span in plan:
        taught[span.start_frame], taught[span.end_frame] = span.start, span.end
        if wp.is_still(span):
            for frame in range(span.start_frame + 1, span.end_frame):
                taught[frame] = span.start
    for frame, waypoint in taught.items():
        if waypoint.dof != len(bones):
            continue  # taught with other joints: its values don't line up
        row = frame - first
        if not (placement and placement.roots) and references.reference_of(rig, waypoint) is None:
            prior[row, moving] = full(list(waypoint.q)[: waypoint.dof])[moving]
        else:
            # On an object: the joints the job reaches it with there, walked from
            # the taught ones (Generate Motion keyed them), not the taught ones,
            # which hold where the object was.
            prior[row, moving] = q_job[row, moving]
        prior_weight[row, moving] = trajectory.WAYPOINT_WEIGHT
    # The job's own ends, exactly: the frames either side play them.
    prior[0], prior[-1] = q_job[0], q_job[-1]
    prior_weight[0] = prior_weight[-1] = trajectory.PIN_WEIGHT

    # The tool: at every waypoint, and on every frame of a linear move.
    # The solver works with Root at rest. The Motion Check measures the
    # moving tool back in rig space, including Root's motion between frames.
    roots = placement.roots if placement else {}
    base = roots[first] if roots else manager.root_pose(rig)
    inverse = np.linalg.inv(base)

    def to_solver(frame):
        return placement.to_solver[frame] if roots else inverse

    _, correction = solver.link_target
    targets = np.repeat(np.eye(4)[None], len(frames), axis=0)
    weight = np.zeros(len(frames))

    def aim(frame, pose) -> None:
        targets[frame - first] = to_solver(frame) @ np.array(pose, dtype=float) @ correction
        weight[frame - first] = 1.0

    count = len(frames)
    eye = np.repeat(np.eye(4)[None], count, axis=0)
    line_start, line_end = eye.copy(), eye.copy()
    line_weight, step = np.zeros(count), np.zeros(count)
    from_start, to_end, pace = np.zeros(count), np.zeros(count), np.zeros(count)
    corner = np.zeros(count)
    line_ends = np.zeros(count, dtype=bool)

    for span in plan:
        aim(span.start_frame, wp.pose_of(span.start, placement, span.start_frame))
        aim(span.end_frame, wp.pose_of(span.end, placement, span.end_frame))
        if wp.is_still(span):
            # A hold is still at its waypoint, which nothing may pull it off:
            # not an obstacle, and not the smoothing either side. On an object
            # that moves, where it has it on each frame.
            for frame in range(span.start_frame + 1, span.end_frame):
                aim(frame, wp.pose_of(span.start, placement, frame))
        elif span.move == MOVE_LINEAR and (
            wp.span_length(span, placement) < trajectory.SHORTEST_LINE
        ):
            # A turn in place, or near enough: no line to read the tool's place
            # off, so it keeps Generate Motion's pace, aimed where that has it.
            for frame in range(span.start_frame + 1, span.end_frame):
                fraction = (frame - span.start_frame) / span.frames
                start = wp.pose_of(span.start, placement, frame)
                end = wp.pose_of(span.end, placement, frame)
                aim(frame, wp._between(start, end, fraction))
        elif span.move == MOVE_LINEAR:
            # Where it meets the moves either side, the tool's acceleration is
            # kept down: easing along the line is what can lower it.
            for end_frame in (span.start_frame, span.end_frame):
                line_ends[end_frame - first] = True
                low = max(end_frame - trajectory.CORNER_FRAMES - first, 0)
                high = end_frame + trajectory.CORNER_FRAMES - first
                corner[low : high + 1] = trajectory.CORNER_WEIGHT
            # The tool's line, carried to the link afterwards: the link's own
            # origin doesn't travel in a straight line when the tool does. Its
            # place along the line on each frame is the solve's to choose, from
            # Generate Motion's steady pace: the line is kept, not its timing.
            # On an object that moves, the line is where it has it on each frame.
            for frame in range(span.start_frame + 1, span.end_frame + 1):
                row = frame - first
                start = to_solver(frame) @ np.asarray(wp.pose_of(span.start, placement, frame))
                end = to_solver(frame) @ np.asarray(wp.pose_of(span.end, placement, frame))
                step[row] = 1.0
                from_start[row] = float(frame - 1 == span.start_frame)
                to_end[row] = float(frame == span.end_frame)
                # Its mean speed, in the rig's frame, as the Motion Check measures.
                taught = np.array(wp.pose_of(span.end, placement, frame), dtype=float)[:3, 3]
                taught = taught - np.array(
                    wp.pose_of(span.start, placement, frame), dtype=float
                )[:3, 3]
                pace[row] = float(np.linalg.norm(taught)) / (span.frames * dt)
                # On the last frame too, which aims at its waypoint: the step
                # onto it measures going back in the line's own length.
                line_start[row], line_end[row] = start, end
                if frame < span.end_frame:
                    line_weight[row] = 1.0

    zone_centre, zone_radius, zone_weight = np.zeros((count, 3)), np.zeros(count), np.zeros(count)
    gate_centre, gate_radius = np.zeros((count, 2, 3)), np.zeros((count, 2))
    keep = np.zeros((count, 2))
    played_tool = {sample.frame: np.array(sample.tool, dtype=float)[:3, 3] for sample in samples}
    for index, (span, radius) in enumerate(zip(plan, wp.blend_radii(plan, placement), strict=True)):
        if span.stop:
            # At rest on its waypoint: there on the frames either side too, so
            # the steps onto it and off it go nowhere. Not on the moves' other
            # ends; after the job's last frame, the robot stands still anyway.
            further = plan[index + 1].end_frame if index + 1 < len(plan) else span.end_frame
            for frame in (span.end_frame - 1, span.end_frame + 1):
                if span.start_frame < frame < further:
                    aim(frame, wp.pose_of(span.end, placement, frame))
                    line_weight[frame - first] = 0.0
        if radius <= 0.0:
            continue
        # Blending into the next motion: on its frame the tool is anywhere
        # within the radius of the waypoint, its joints not held to the
        # waypoint's. On the moves either side, wherever the tool is within the
        # radius, a line doesn't hold it, nor does going back along it count,
        # but it keeps at least the slower move's mean speed, under the TCP
        # limit: it cuts the corner instead of slowing for it.
        after = plan[index + 1]

        def centre(frame, waypoint=span.end):
            return np.array(wp.pose_of(waypoint, placement, frame), dtype=float)

        row = span.end_frame - first
        zone_centre[row] = (to_solver(span.end_frame) @ centre(span.end_frame))[:3, 3]
        zone_radius[row], zone_weight[row], weight[row] = radius, 1.0, 0.0
        prior_weight[row, moving] = trajectory.JOB_WEIGHT
        kept = min(
            wp.span_length(span, placement, mean=True) / (span.frames * dt),
            wp.span_length(after, placement, mean=True) / (after.frames * dt),
            _tcp_speed_limit(rig),
        )
        for move, which in ((span, 1), (after, 0)):
            for frame in range(move.start_frame + 1, move.end_frame + 1):
                gate_centre[frame - first, which] = (to_solver(frame) @ centre(frame))[:3, 3]
                gate_radius[frame - first, which] = radius
                keep[frame - first, which] = kept
        # Its acceleration kept down where Generate Motion has the tool within
        # the radius, and a little either side.
        low = high = span.end_frame
        while low - 1 > span.start_frame and np.linalg.norm(
            played_tool[low - 1] - centre(low - 1)[:3, 3]
        ) <= radius:
            low -= 1
        while high + 1 < after.end_frame and np.linalg.norm(
            played_tool[high + 1] - centre(high + 1)[:3, 3]
        ) <= radius:
            high += 1
        around = trajectory.CORNER_FRAMES
        start = max(low - around - first, 0)
        corner[start : high + around - first + 1] = trajectory.FAST_CORNER_WEIGHT

    # The limits the Motion Check measures against: the bones'.
    speed = np.full(dof, trajectory.UNLIMITED)
    acceleration = np.full(dof, trajectory.UNLIMITED)
    for pose_bone, index in zip(bones, columns, strict=True):
        if index is None:
            continue
        for limits, limit in (
            (speed, limit_of(pose_bone)),
            (acceleration, acceleration_limit_of(pose_bone)),
        ):
            if limit is not None:
                limits[index] = limit

    # If even the mean joint speed exceeds a limit, braking harder at
    # the join can push acceleration into the preceding line and make
    # Motion Check ask for extra frames on the wrong move (#219).
    fast = zone_weight > 0
    for span in plan:
        if span.move == MOVE_JOINT and span.frames > 0:
            a, b = span.start_frame - first, span.end_frame - first
            if np.any(np.abs(q_job[b] - q_job[a]) > speed * dt * span.frames):
                fast[a] = fast[b] = True

    # A corner can overlap the opposite end of a short line. Give each
    # endpoint its own weight even when the neighbourhoods overlap.
    around = trajectory.CORNER_FRAMES
    for row in np.flatnonzero(line_ends & fast):
        corner[max(0, row - around) : row + around + 1] = trajectory.FAST_CORNER_WEIGHT
    corner[line_ends & ~fast] = trajectory.CORNER_WEIGHT

    # Keep the original, gentler cost where the solve has to steer
    # around an obstacle or a joint limit inside a blend.
    if detour:
        np.minimum(corner, trajectory.DETOUR_CORNER_WEIGHT, out=corner)

    problem = trajectory.Problem(
        q_init=q_job,
        targets=targets,
        position_weight=weight,
        orientation_weight=weight.copy(),
        prior=prior,
        prior_weight=prior_weight,
        speed_limit=speed,
        acceleration_limit=acceleration,
        dt=float(dt),
        link_index=int(pyroki.target_link_index),
        lines=trajectory.Lines(
            start=line_start,
            end=line_end,
            weight=line_weight,
            step=step,
            from_start=from_start,
            to_end=to_end,
            pace=pace,
            corner=corner,
            correction=np.array(correction, dtype=float),
            speed_limit=_tcp_speed_limit(rig),
            measure=base[:3, :3],
            root=placement.root_path if placement else None,
            zone_centre=zone_centre,
            zone_radius=zone_radius,
            zone_weight=zone_weight,
            gate_centre=gate_centre,
            gate_radius=gate_radius,
            keep=keep,
        ),
    )
    return problem, free


def _tcp_speed_limit(rig) -> float:
    """The rig's TCP Speed Limit, m/s, or :data:`trajectory.UNLIMITED` for none."""
    limit = float(getattr(rig, "kinema_tcp_speed_limit", 0.0) or 0.0)
    return limit if limit > 0.0 else trajectory.UNLIMITED


# --------------------------------------------------------------------------
# solving and writing
# --------------------------------------------------------------------------
def dispatch(job: Job) -> None:
    """Hand the solve to JAX. Compiling a new robot or job shape blocks dispatch."""
    compiled = job.optimizer.ready(job.robot, job.problem)
    started = time.perf_counter()
    try:
        job.pending = job.optimizer.dispatch(job.robot, job.problem)
    except SolverError as exc:
        raise Refused(f"Optimize Motion failed: {exc}") from exc
    if not compiled:
        job.compile_seconds = time.perf_counter() - started
    if not job.solves:
        job.solve_started = time.perf_counter()
    job.solves += 1


def solve_again(job: Job) -> bool:
    """Solve once more where the first solve left a pair that can't get clear.

    Reads the first solve's result, so it waits for one that isn't ready.
    A concession and easing near pins share one retry. Keep the first
    result until finish can check whether easing made the job worse.
    """
    collision = job.problem.collision
    if collision is None or job.solves != 1:
        return False
    reached = job.pending.clearances()
    conceded = trajectory.conceded(
        collision, job.pending.clearances(taught=True), reached, job.stretches
    )
    # A conceded crossing can move to different frames as the robot slows.
    # A combined retry would then fail the no-new-penetration check and undo
    # the concession. Give that crossing priority in our one remaining solve.
    retry = conceded
    if not trajectory.conceded_crossing(conceded, reached, job.stretches):
        lines = job.problem.lines
        eased = trajectory.eased(
            conceded or collision, job.segments, reached, job.stretches,
            lines.zone_weight if lines is not None else None,
        )
        if eased is not None:
            job.original = job.problem, job.pending
            retry = eased
    if retry is None:
        return False
    job.iterations += job.pending.result()[1]
    job.problem = replace(job.problem, collision=retry)
    job.conceded = True
    dispatch(job)
    return True


def _root_changed(scene, rig, job: Job) -> bool:
    """Recheck evaluated poses, including what constraints and drivers follow."""
    previous = job.problem.lines.root
    if previous is None:
        return references.root_may_move(rig)
    frames = range(job.first, job.last + 1)
    fresh = references.Placement(rig, (), frames, scene).root_path
    return fresh is None or not np.allclose(
        previous, fresh, rtol=0, atol=references.TRACK_TOLERANCE
    )


def finish(context, job: Job) -> tuple[bool, str, str]:
    """Key the solved job on its rig and check it.

    Returns whether anything was written, and a report: its kind and message.
    """
    rig = manager.find_rig(job.identity)
    if (
        rig is None
        or wp.job_signature(rig) != job.signature
        or model_signature(rig, context.scene) != job.model
        # A strip moved in the NLA editor meanwhile: the job no longer plays as
        # the solve, at the frames it started from, has it.
        or strips.out_of_step(rig)
        or _root_changed(context.scene, rig, job)
    ):
        return (
            False, "WARNING",
            "The job or the robot changed while it was being optimized, so nothing was written",
        )
    q, iterations = job.pending.result()
    iterations += job.iterations
    discarded = False
    if job.original is not None:
        problem, original = job.original
        if not trajectory.keep_retry(
            job.problem, job.robot, original.clearances(), job.pending.clearances(), q,
        ):
            job.problem, job.pending = problem, original
            q, _ = job.pending.result()
            job.conceded = False
            discarded = True
    seconds = time.perf_counter() - job.solve_started
    frames = range(job.first, job.last + 1)
    job.writing = True
    muted = write_keys(context, rig, frames, q, job.free, wp.job_plan(rig).spans)

    rig.kinema_optimized_job = job.signature
    rig.kinema_generated_keys = wp.written_keys(rig, *rig.kinema_generated_range)

    plan = wp.job_plan(rig).spans
    checks, samples, solved = wp.measure_job(context, rig, plan)
    wp.estimate_frames_needed(context, rig, checks, samples)
    flagged = wp.store_check(rig, checks, solved)
    traced = None
    if job.before is not None:
        after = trace_ops.measure(context, rig, job.first, job.last)
        trace_ops.keep_optimized(context, rig, job.before, after)
        traced = job.before.seconds + after.seconds

    moves = f"{len(plan)} move{'s' if len(plan) != 1 else ''}"
    message = f"Optimized {moves} over frames {job.first}-{job.last}"
    detail = f"{iterations} iterations, {seconds:.1f} s"
    if job.compile_seconds:
        detail += f", after compiling for {job.compile_seconds:.0f} s"
    if discarded:
        detail += "; kept the first solve for clearance or motion limits"
    elif job.conceded:
        detail += "; solved again, asking less of what couldn't get clear"
    message += f" ({detail})"
    if flagged:
        message += f"; {flagged} still over a limit, in the Motion Check"
    else:
        message += "; within every limit"
    if job.flagged_before:
        message += f" (was {job.flagged_before} flagged)"
    if job.problem.collision is not None:
        message += "; " + _closest(checks or (), job.problem.collision.keep_clear)
    if traced is not None:
        message += f"; traced before and after ({traced:.1f} s)"
    comparison = before_optimize.kept(rig)
    if comparison and comparison.get(before_optimize.PROP_SNAPSHOT) == "edited":
        message += ". Hand edits are available in Play Before Optimize"
    if muted:
        message += f". {strips.muted_text(muted)}"
    return True, ("WARNING" if flagged else "INFO"), message


def _closest(checks, keep_clear: float) -> str:
    """Where the optimized job comes closest to an obstacle, in words."""
    closest = min(
        (check for check in checks if check.clearance_obstacle),
        key=lambda check: check.clearance,
        default=None,
    )
    if closest is None:
        return "no obstacle measured"
    when = motion_check.clearance_when(closest)
    where = f"{closest.clearance_bone} to {closest.clearance_obstacle} {when}"
    if closest.clearance < 0.0:
        return (
            f"{closest.clearance_bone} hits {closest.clearance_obstacle} by "
            f"{-closest.clearance * 1000:.0f} mm {when}"
        )
    # Within half a millimetre of what was asked counts as keeping it.
    if closest.clearance < keep_clear - 0.0005:
        return f"closer than asked: {closest.clearance * 1000:.0f} mm, {where}"
    return f"{closest.clearance * 1000:.0f} mm clear at the closest, {where}"


def write_keys(context, rig, frames, q, free, plan=None) -> int:
    """Key the free joints on every frame of the job, and live IK off over it.

    Their keys in the range go first, so nothing of the job before is left
    between them. Held joints and joints off the chain keep their keys. Written
    into the job's action and laid out again as ``plan``'s strips, where the
    job is on the NLA: see ops/strips.py. Returns the number of bakes that
    laying out muted, as no longer showing the job.
    """
    muted = 0
    first, last = frames[0], frames[-1]
    bones = [(rig.pose.bones[name], index) for name, index in free]
    paths = {
        (pose_bone.path_from_id(_channel(pose_bone)), 1): None for pose_bone, _ in bones
    }
    from .. import handlers

    original = context.scene.frame_current
    from . import takes

    if takes.editing(rig):
        raise Refused(takes.RETURN)
    before_optimize.play_optimized(rig)
    with handlers.suspended(), strips.editing(rig, context):
        # The job as it was, to revert to and to play: see ops/before_optimize.py.
        before_optimize.keep(rig, first, last, list(paths))
        written = wp.recorded_joints(rig)
        for container in own_fcurve_containers(rig):
            for curve in list(container):
                if (curve.data_path, curve.array_index) not in paths:
                    continue
                for point in reversed(list(curve.keyframe_points)):
                    if first <= point.co[0] <= last:
                        curve.keyframe_points.remove(point)
        for frame, row in zip(frames, q, strict=True):
            for pose_bone, index in bones:
                set_joint_value(pose_bone, row[index])
                key_joint_value(pose_bone, frame)
        # Only the free joints just written have new generated keys.
        # Keep the original baseline for held joints, including any edits.
        written.update(wp.joint_signatures(rig, (bone for bone, _ in bones), first, last))
        rig[wp.PROP_JOINT_KEYS] = written
        existing = wp.switch_edges(rig, first, last)
        _key_switch_off(rig, first, last)
        # Never adopt a hand key already at either boundary.
        for key, signature in wp.switch_edges(rig, first, last).items():
            if key not in existing:
                if wp.PROP_SWITCHES not in rig:
                    rig[wp.PROP_SWITCHES] = {}
                rig[wp.PROP_SWITCHES][key] = signature
        if not ik_switch_is_animated(rig):
            # Nothing keys the switch, so it stays as set: off.
            rig.kinema_ik_enabled = False
        comparison = before_optimize.kept(rig)
        if comparison is not None:
            comparison[before_optimize.PROP_OPTIMIZED] = before_optimize._snapshot(
                rig.animation_data.action
            )
        if plan:
            muted = strips.lay_out(rig, plan)
    context.scene.frame_set(original)
    return muted


def _channel(pose_bone) -> str:
    prismatic = pose_bone.bone.get(builder.PROP_JOINT_TYPE, "revolute") == "prismatic"
    return "location" if prismatic else "rotation_euler"


# --------------------------------------------------------------------------
# the operator
# --------------------------------------------------------------------------
class KINEMA_OT_optimize_motion(Operator):
    bl_idname = "kinema.optimize_motion"
    bl_label = "Optimize Motion"
    bl_description = (
        "Solve the generated job again as one smooth motion within every joint's "
        "range, speed and acceleration limits, keeping the waypoints and the lines. "
        "Keys every free joint, on the chain to the tool bone and not held, on every frame"
    )
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        rig = active_rig(context)
        return rig is not None and len(rig.kinema_waypoints) > 1 and not optimizing(rig)

    def execute(self, context: bpy.types.Context) -> set[str]:
        """From a script: solve, and wait for the result."""
        rig = active_rig(context)
        try:
            job = prepare(context, rig)
            dispatch(job)
            solve_again(job)
        except Exception as exc:  # noqa: BLE001 - a JAX error, as well as a refusal
            self.report({_kind(exc)}, _failure(exc))
            return {"CANCELLED"}
        return self._finish(context, job)

    def invoke(self, context: bpy.types.Context, event) -> set[str]:
        """From the panel: solve while Blender stays live, and key the result when it lands."""
        rig = active_rig(context)
        try:
            job = prepare(context, rig)
            ready = job.optimizer.ready(job.robot, job.problem)
        except Exception as exc:  # noqa: BLE001 - playing the job, as well as a refusal
            self.report({_kind(exc)}, _failure(exc))
            return {"CANCELLED"}
        self._job = job
        _running.add(job.identity)
        try:
            window_manager = context.window_manager
            self._timer = window_manager.event_timer_add(POLL, window=context.window)
            # Shown before the compile, which holds Blender up, so it says why.
            _status(
                context,
                "Optimizing motion... Esc to cancel"
                if ready else "Compiling the optimizer for this robot and job length...",
            )
            window_manager.modal_handler_add(self)
        except Exception as exc:
            self._end(context)
            self.report({"ERROR"}, _failure(exc))
            return {"CANCELLED"}
        return {"RUNNING_MODAL"}

    def modal(self, context: bpy.types.Context, event) -> set[str]:
        job = self._job
        if event.type == "ESC" and event.value == "PRESS":
            self._end(context)
            self.report({"INFO"}, "Optimize Motion cancelled; nothing was written")
            return {"CANCELLED"}
        if event.type != "TIMER":
            return {"PASS_THROUGH"}
        # Whatever goes wrong, the operator ends: left running, it would keep the
        # rig marked as optimizing, and the button gone, until the file reloads.
        try:
            if job.pending is None:
                dispatch(job)
                _status(context, "Optimizing motion... Esc to cancel")
                return {"RUNNING_MODAL"}
            if not job.pending.ready():
                return {"PASS_THROUGH"}
            if solve_again(job):
                _status(context, "Optimizing again, past what can't get clear... Esc to cancel")
                return {"RUNNING_MODAL"}
        except Exception as exc:  # noqa: BLE001 - a JAX error, as well as a refusal
            self._end(context)
            self.report({_kind(exc)}, _failure(exc))
            return {"CANCELLED"}
        self._end(context)
        return self._finish(context, job)

    def _finish(self, context, job: Job) -> set[str]:
        """Key the result, ending in an undo step if anything was written.

        Blender only makes an undo step for an operator that finishes. One that
        fails after it has started writing keys still finishes, so Ctrl+Z puts
        the job back, rather than cancelling with half of it written.
        """
        try:
            written, kind, message = finish(context, job)
        except Exception as exc:  # noqa: BLE001
            self.report({"ERROR"}, f"Optimize Motion failed: {exc}")
            return {"FINISHED"} if job.writing else {"CANCELLED"}
        self.report({kind}, message)
        return {"FINISHED"} if written else {"CANCELLED"}

    def cancel(self, context: bpy.types.Context) -> None:
        """Blender ending the operator itself, as when its window closes."""
        self._end(context)

    def _end(self, context) -> None:
        # Blender may retain a finished operator. The caller holds the job
        # locally until it has written the result.
        job = getattr(self, "_job", None)
        self._job = None
        if job is not None:
            _running.discard(job.identity)
        if getattr(self, "_timer", None) is not None:
            context.window_manager.event_timer_remove(self._timer)
            self._timer = None
        _status(context, None)
        _redraw(context)


def _kind(exc: Exception) -> str:
    """How a failure is reported: a refusal's own kind, anything else an error."""
    return exc.kind if isinstance(exc, Refused) else "ERROR"


def _failure(exc: Exception) -> str:
    """What went wrong, for the user: a refusal says so itself."""
    return str(exc) if isinstance(exc, Refused) else f"Optimize Motion failed: {exc}"


def _status(context, text) -> None:
    workspace = getattr(context, "workspace", None)
    if workspace is not None:
        workspace.status_text_set(text)


def _redraw(context) -> None:
    for window in context.window_manager.windows:
        for area in window.screen.areas:
            if area.type == "VIEW_3D":
                area.tag_redraw()


def forget() -> None:
    """Nothing is being optimised in a new file."""
    _running.clear()


def register_props() -> None:
    bpy.types.Object.kinema_avoid_obstacles = BoolProperty(
        name="Avoid Obstacles",
        description=(
            "Optimize Motion keeps the robot's capsules clear of the obstacles, on every "
            "frame, where the waypoints and lines leave room"
        ),
        default=True,
    )
    bpy.types.Object.kinema_keep_clear = FloatProperty(
        name="Keep Clear By",
        description=(
            "How far Optimize Motion keeps the robot's capsules from every obstacle"
        ),
        default=0.01,
        min=0.0,
        soft_max=0.2,
        unit="LENGTH",
        subtype="DISTANCE",
    )
    bpy.types.Object.kinema_optimize_traces = BoolProperty(
        name="Trace Before and After",
        description=(
            "Optimize Motion traces the job as it played before and as it plays after, in "
            "place of the last pair, to compare in the viewport and the Graph Editor. Each "
            "plays the job, which adds to the time Optimize takes"
        ),
        default=True,
    )


def unregister_props() -> None:
    del bpy.types.Object.kinema_avoid_obstacles
    del bpy.types.Object.kinema_keep_clear
    del bpy.types.Object.kinema_optimize_traces


classes = (KINEMA_OT_optimize_motion,)
