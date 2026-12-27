"""Checking a generated job against what it was taught: the part that needs no Blender.

Generate Motion writes keys, and nothing about a keyframe says whether a robot
can play it. The check steps through the job the way playback does, records
each frame's joint values and tool pose, and this module reduces them to one
line per move:

* how far the tool missed either waypoint on its frame, in position and turn;
* a linear move's worst distance from its straight line, and how far the tool
  turned off the shortest rotation between its two ends;
* a joint that reached its limit;
* the fastest any joint moved, against its velocity limit;
* the hardest any joint accelerated, against its acceleration limit -- the
  waypoint at each end included, where a move keyed LINEAR changes speed at
  once;
* the largest jump any joint made between two frames, which is how a
  configuration flip shows up;
* how fast the tool moved and turned, and how hard it accelerated, as Trace
  Tool measures it (``rig/trace.py``), in the robot's own space: moving or
  scaling the robot's object doesn't change it. On a linear move, against the
  robot's TCP speed limit, as a controller holds a linear move to its
  programmed speed;
* where the robot came closest to an obstacle, or into it: which capsule's
  bone, which obstacle, on which frame (``rig/collision.py``);
* where a motion blends into the next, how close the tool came to the
  waypoint between them; where it stops there, whether it came to rest.

Deliberately free of ``bpy``, like ``rig/velocity.py``. Stepping the frames and
reading the rig live in ``ops/waypoints.py``.

Numbers that were not measured are negative and names that do not apply are
empty, rather than None: the same fields are stored on the rig as Blender
properties, which have no None, and :func:`problems` reads either.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from . import collision
from .trace import ACCELERATION, ANGULAR_ACCELERATION, ANGULAR_SPEED, SPEED
from .trace import quaternion as quaternion
from .trace import rates as tool_rates
from .velocity import TOLERANCE as SPEED_TOLERANCE
from .velocity import acceleration
from .waypoints import MOVE_LINEAR

#: How far the tool may miss a waypoint or stray from a linear move's line,
#: in metres. A tenth of a millimetre: the solver holds the line to microns
#: when it can hold it at all, so anything past this is the arm failing to.
LINE_TOLERANCE = 1e-4
#: The same for its orientation at a waypoint or along a linear move's turn.
TWIST_TOLERANCE = math.radians(0.1)
#: How close to a limit counts as on it: radians for a revolute joint, metres
#: for a prismatic one. A clamped solve lands exactly on the limit, so this only
#: has to be wider than float32 noise in the channels.
LIMIT_MARGIN = 1e-3
#: One frame's change that reads as a jump rather than as motion. A revolute
#: joint turning a radian in one frame is over 1300 degrees a second at 24 fps,
#: beyond any industrial wrist; a configuration flip is typically most of a
#: half-turn. A prismatic axis covering a quarter metre is 6 m/s.
JUMP_REVOLUTE = 1.0
JUMP_PRISMATIC = 0.25
#: The most parts a frame is measured in, for clearance, between it and the
#: next: see :func:`between_frames`. A capsule moving more than this many
#: radii in a frame can still step over something thinner than that.
MOST_BETWEEN = 16
#: How fast the tool may still be moving, and turning, on a waypoint it stops
#: at: 1 mm/s, and about half a degree a second.
STOP_SPEED = 1e-3
STOP_TURN = 0.01


@dataclass(frozen=True)
class Joint:
    """What the check needs to know about one joint bone."""

    name: str
    prismatic: bool = False
    lower: float | None = None
    upper: float | None = None
    #: rad/s or m/s; None when the description gives none.
    velocity: float | None = None
    #: rad/s² or m/s²; None when none was loaded.
    acceleration: float | None = None


@dataclass(frozen=True)
class Sample:
    """One frame of the job as it played."""

    frame: int
    #: Joint values as the rig shows them, in the order of the joints list.
    q: np.ndarray
    #: Tool pose in rig space, 4x4.
    tool: np.ndarray
    #: The robot's capsules' ends in world space, (C, 2, 3); None with none fitted.
    segments: np.ndarray | None = None
    #: Their radii in world space, (C,): the robot's scale too. None: as fitted.
    radii: np.ndarray | None = None
    #: The obstacles as they stood on this frame, in world space.
    obstacles: tuple = ()
    #: World space from the solvers' frame on this frame, 4x4: the robot's
    #: object and its Root. None where nothing was measured.
    placement: np.ndarray | None = None
    #: The robot against the obstacles between this frame and the next, where
    #: a capsule moved further than its radius: samples at even fractions of
    #: the frame, each with ``frame`` this one and its fraction in ``subframe``.
    #: Read for clearance only. See :func:`between_frames`.
    between: tuple = ()
    subframe: float = 0.0


@dataclass
class MoveCheck:
    """One move's findings. Field for field what is stored on the rig."""

    name: str
    move: str
    start_frame: int
    end_frame: int
    #: Metres; negative on a joint move, which has no line to keep to.
    line_error: float = -1.0
    #: Radians; negative on a joint move.
    twist_error: float = -1.0
    #: How far a linear move's tool went back along its line, metres, or round
    #: its turn where the line has no length, radians; negative on a joint move.
    went_back: float = -1.0
    turned_back: float = -1.0
    #: Worst distance (metres) and turn (radians) from a waypoint on its frame.
    #: Negative when neither end was measured. Blended ends have their own check.
    end_miss: float = -1.0
    end_turn_miss: float = -1.0
    limit_joint: str = ""
    speed_joint: str = ""
    #: Fastest speed as a fraction of that joint's limit; 0 when none has one.
    speed_ratio: float = 0.0
    accel_joint: str = ""
    #: Hardest acceleration as a fraction of that joint's limit; 0 when none has one.
    accel_ratio: float = 0.0
    jump_joint: str = ""
    jump: float = 0.0
    jump_prismatic: bool = False
    jump_frame: int = 0
    #: Set by Generate Motion, not measured here: a linear move whose end was
    #: taught a whole turn from where the line arrives keeps the turn it
    #: arrives with, and this says which joint and by how much.
    turn_note: str = ""
    #: Set by Optimize Motion from this check: about how many frames the move
    #: needs to keep within its limits, where it can't in those it has. 0 when
    #: not worked out. See :func:`frames_needed`.
    frames_needed: int = 0
    #: The least clearance between the robot and an obstacle, in metres:
    #: negative where it reached into one. Only measured with capsules and
    #: obstacles both there, which an empty obstacle name says it wasn't.
    clearance: float = 0.0
    clearance_bone: str = ""
    clearance_obstacle: str = ""
    clearance_frame: int = 0
    #: Whether that was between ``clearance_frame`` and the next.
    clearance_between: bool = False
    #: The tool's fastest speed, in m/s, over a frame of the move's own, and
    #: the frame it ended on: negative where not measured. See
    #: :func:`_tool_peaks`.
    tool_speed: float = -1.0
    tool_speed_frame: int = 0
    #: Its hardest acceleration, in m/s², at one of the move's frames, from the
    #: frames either side; and that frame.
    tool_accel: float = -1.0
    tool_accel_frame: int = 0
    #: Its acceleration on the move's first frame and on its last: where it
    #: meets the moves either side, and a move keyed LINEAR changes speed at once.
    tool_accel_start: float = -1.0
    tool_accel_end: float = -1.0
    #: The same for its turning, in rad/s and rad/s².
    tool_turn_speed: float = -1.0
    tool_turn_speed_frame: int = 0
    tool_turn_accel: float = -1.0
    tool_turn_accel_frame: int = 0
    tool_turn_accel_start: float = -1.0
    tool_turn_accel_end: float = -1.0
    #: The TCP speed limit the tool was held to, in m/s: a linear move's, as
    #: the robot had it when checked. 0 for none, and on a joint move.
    tool_speed_limit: float = 0.0
    #: How far the move blends past its end waypoint, metres, as
    #: ``rig/waypoints.blends`` gives it: 0 where it meets it.
    blend: float = 0.0
    #: Where it blends: how close the tool came to that waypoint, on this move
    #: or the next, and how far from it the tool was on the waypoint's own
    #: frame, metres. Negative where it doesn't blend.
    passed: float = -1.0
    reached: float = -1.0
    #: Where it stops at its end waypoint: the tool's speed onto that frame or
    #: off it, the faster, m/s, and its turning speed, rad/s. Negative where
    #: it doesn't stop.
    stop_speed: float = -1.0
    stop_turn_speed: float = -1.0


def check_move(
    name: str,
    move: str,
    start_frame: int,
    end_frame: int,
    start_pose: np.ndarray,
    end_pose: np.ndarray,
    samples: list[Sample],
    joints: list[Joint],
    fps: float,
    capsules: tuple = (),
    along: dict | None = None,
    tool_speed_limit: float = 0.0,
    blend_start: float = 0.0,
    blend_end: float = 0.0,
    passing: dict | None = None,
    stop: bool = False,
    resting: dict | None = None,
) -> MoveCheck:
    """Findings for the move from ``start_frame`` to ``end_frame``, both inclusive.

    ``samples`` may cover more than the move; only its own frames are read.
    ``capsules`` are the robot's, in the order of each sample's segments: what
    the clearance is measured with. ``along`` gives a linear move's two ends
    on each frame, by frame, where they move -- a line on a moving workpiece:
    each frame is measured against the line as it is then.
    ``tool_speed_limit``, in m/s, is held to on a linear move only; 0 for none.

    ``blend_start`` and ``blend_end`` are the radii the move blends by at its
    start waypoint, the move before's, and at its end, in metres; 0 where it
    meets them. Inside them a line isn't held. ``passing`` is where the end
    waypoint is, by frame, from this move's first frame to the next move's
    last: the frames the tool may come closest to it on. Without it, this
    move's own frames, against ``end_pose``. ``stop`` asks the tool to come to
    rest at the end waypoint; ``resting`` is where that is, by frame, on the
    frames either side of it as well, for one on an object that moves: the
    tool rests on the object there, as a hold does. Without it, ``end_pose``.
    """
    own = sorted(
        (s for s in samples if start_frame <= s.frame <= end_frame),
        key=lambda s: s.frame,
    )
    result = MoveCheck(name, move, int(start_frame), int(end_frame))
    if not own:
        return result

    _check_endpoints(result, own, start_pose, end_pose, along, blend_start, blend_end)
    if move == MOVE_LINEAR:
        path = _line_errors(own, start_pose, end_pose, along, blend_start, blend_end)
        result.line_error, result.twist_error = path.line, path.twist
        result.went_back, result.turned_back = path.back, path.back_turn
        result.tool_speed_limit = max(float(tool_speed_limit or 0.0), 0.0)
    _tool_peaks(result, samples, fps)
    if blend_end > 0.0:
        if passing is None:
            passing = dict.fromkeys(range(start_frame, end_frame + 1), end_pose[:3, 3])
        result.blend = float(blend_end)
        result.passed = _closest_to(samples, passing)
        result.reached = _closest_to(samples, {end_frame: passing[end_frame]})
    if stop:
        if resting is None:
            resting = dict.fromkeys((end_frame - 1, end_frame, end_frame + 1), end_pose)
        result.stop_speed, result.stop_turn_speed = _at_rest(samples, end_frame, fps, resting)

    values = np.array([s.q for s in own], dtype=float)
    result.limit_joint = _limit_joint(values, joints)

    frames = np.array([s.frame for s in own])
    # The largest jump is the largest against each joint's own threshold.
    # Radians and metres do not compare, and picking by raw size let a wrist
    # stepping 0.9 rad hide a rail jumping 0.3 m.
    worst = 0.0
    for (a, b), (qa, qb) in zip(
        zip(frames, frames[1:], strict=False),
        zip(values, values[1:], strict=False),
        strict=False,
    ):
        gap = int(b - a)
        if gap <= 0:
            continue
        for index, joint in enumerate(joints):
            change = abs(float(qb[index] - qa[index]))
            if joint.velocity:
                ratio = change * fps / gap / joint.velocity
                if ratio > result.speed_ratio:
                    result.speed_ratio, result.speed_joint = ratio, joint.name
            step = change / gap
            relative = step / (JUMP_PRISMATIC if joint.prismatic else JUMP_REVOLUTE)
            if relative > worst:
                worst = relative
                result.jump = step
                result.jump_joint = joint.name
                result.jump_prismatic = joint.prismatic
                result.jump_frame = int(b)

    result.accel_ratio, result.accel_joint = _hardest_acceleration(
        samples, start_frame, end_frame, joints, fps
    )
    _closest_approach(result, own, capsules)
    return result


def _closest_to(samples, passing) -> float:
    """How close the tool came to the end waypoint, metres, on the frames
    ``passing`` gives where it is on. Negative without them."""
    distances = [
        float(np.linalg.norm(np.asarray(s.tool, dtype=float)[:3, 3] - np.asarray(passing[s.frame])))
        for s in samples
        if s.frame in passing
    ]
    return min(distances) if distances else -1.0


def _at_rest(samples, frame: int, fps: float, resting: dict) -> tuple[float, float]:
    """The tool's speed and turning speed onto ``frame`` and off it, the faster
    of each, against the waypoint ``resting`` gives on each frame: how far from
    at rest on it the tool is there. Negative without the frames."""
    near = (frame - 1, frame, frame + 1)
    tools = {
        s.frame: np.linalg.inv(_unscaled(resting[s.frame])) @ _unscaled(s.tool)
        for s in samples
        if s.frame in near and not s.subframe
    }
    if any(at not in tools for at in near):
        return -1.0, -1.0
    speed = turn = 0.0
    for a, b in ((frame - 1, frame), (frame, frame + 1)):
        speed = max(speed, float(np.linalg.norm(tools[b][:3, 3] - tools[a][:3, 3])) * fps)
        turn = max(
            turn,
            angle_between(quaternion(tools[a][:3, :3]), quaternion(tools[b][:3, :3])) * fps,
        )
    return speed, turn


def _closest_approach(result: MoveCheck, own: list[Sample], capsules) -> None:
    """Where the robot came closest to an obstacle over the move's own frames,
    and between them: not after its last, which is the next move's."""
    fitted = np.array([capsule.radius for capsule in capsules], dtype=float)
    measured = [
        part
        for sample in own
        for part in (sample, *(sample.between if sample.frame < result.end_frame else ()))
    ]
    for sample in measured:
        if sample.segments is None or not len(fitted) or not sample.obstacles:
            continue
        radii = fitted if sample.radii is None else sample.radii
        found = collision.clearances(
            sample.segments[:, 0], sample.segments[:, 1], radii, list(sample.obstacles)
        )
        which = np.unravel_index(int(np.argmin(found)), found.shape)
        least = float(found[which])
        if not result.clearance_obstacle or least < result.clearance:
            result.clearance = least
            result.clearance_bone = capsules[which[0]].bone
            result.clearance_obstacle = sample.obstacles[which[1]].name
            result.clearance_frame = int(sample.frame)
            result.clearance_between = sample.subframe > 0.0


def between_frames(
    before: np.ndarray, after: np.ndarray, radii: np.ndarray,
    obstacles_before: tuple = (), obstacles_after: tuple = (), radii_after=None,
) -> int:
    """How many parts to measure the robot in between two frames: 1 for none between.

    ``before`` and ``after`` are the capsules' ends on each, (C, 2, 3), and
    ``radii`` theirs, (C,), or on the first frame where ``radii_after`` are
    on the second: the smaller is taken, since a robot scaled down between
    the two has thinner capsules. ``obstacles_before`` and ``obstacles_after`` are
    the obstacles on each, in the same order: what a capsule moves against.
    Where a capsule's end moves further than its radius against an obstacle,
    the capsule could pass through an obstacle thinner than that without
    touching it on either frame; measured where it has moved no further than
    its radius from the last, it can't, if it moves steadily between the two.
    Only where it is on each frame is compared: a capsule that goes out and
    back within a frame isn't measured between. Moving against an obstacle is moving
    in its own frame, which it does when either of them moves, and an
    obstacle that grows or shrinks moves its faces by that much too. Without
    obstacles, how far it moves. At most :data:`MOST_BETWEEN`.
    """
    before, after = np.asarray(before, dtype=float), np.asarray(after, dtype=float)
    if obstacles_before and len(obstacles_before) == len(obstacles_after):
        moved = np.zeros(len(before))
        for was, now in zip(obstacles_before, obstacles_after, strict=True):
            then = _in_frame_of(before, was.matrix)
            later = _in_frame_of(after, now.matrix)
            shift = np.linalg.norm(later - then, axis=-1).max(axis=-1)
            grown = 0.0
            if np.shape(was.size) == np.shape(now.size):
                grown = float(np.abs(np.asarray(now.size) - np.asarray(was.size)).max(initial=0.0))
            moved = np.maximum(moved, shift + grown)
    else:
        moved = np.linalg.norm(after - before, axis=-1).max(axis=-1)
    radii = np.asarray(radii, dtype=float)
    if radii_after is not None:
        radii = np.minimum(radii, np.asarray(radii_after, dtype=float))
    parts = int(np.ceil((moved / np.maximum(radii, 1e-6)).max()))
    return int(min(max(parts, 1), MOST_BETWEEN))


def _in_frame_of(points: np.ndarray, matrix) -> np.ndarray:
    """``points`` in the frame of ``matrix``: an obstacle's rotation and centre."""
    matrix = np.asarray(matrix, dtype=float)
    return (points - matrix[:3, 3]) @ matrix[:3, :3]


def _tool_peaks(result: MoveCheck, samples: list[Sample], fps: float) -> None:
    """The tool's fastest and hardest on ``result``'s move, from the samples' tool poses.

    As the joints are read: a speed over a frame the move has both ends of, so
    the step onto its first frame is the move before's; an acceleration at
    each of its frames, from the frames either side, which at its ends lie in
    the moves next to it -- where a move keyed LINEAR changes speed at once.
    Only whole frames a frame apart count. Left unmeasured, negative, without
    a frame either side of the move's.
    """
    start, end = result.start_frame, result.end_frame
    tools = {s.frame: s.tool for s in samples if not s.subframe}
    frames = range(start - 1, end + 2)
    if end <= start or any(frame not in tools for frame in frames):
        return
    measured = tool_rates([_unscaled(tools[frame]) for frame in frames], fps)
    # measured[kind][i] is at frame start + i.
    for kind, field, first in (
        (SPEED, "tool_speed", 1),
        (ACCELERATION, "tool_accel", 0),
        (ANGULAR_SPEED, "tool_turn_speed", 1),
        (ANGULAR_ACCELERATION, "tool_turn_accel", 0),
    ):
        values = measured[kind][first:]
        index = int(np.argmax(values))
        setattr(result, field, float(values[index]))
        setattr(result, f"{field}_frame", start + first + index)
        if not first:
            setattr(result, f"{field}_start", float(values[0]))
            setattr(result, f"{field}_end", float(values[-1]))


def _unscaled(pose: np.ndarray) -> np.ndarray:
    """``pose`` with its rotation made a rotation: a scaled Root bone scales the
    tool's posed matrix, and a turn read off it would be scaled too. Its
    translation is kept, as Trace Tool keeps it."""
    pose = np.array(pose, dtype=float)
    u, _, vt = np.linalg.svd(pose[:3, :3])
    pose[:3, :3] = u @ vt
    return pose


def tool_speed_ratio(check) -> float:
    """The tool's fastest speed as a fraction of its TCP speed limit: 0 without one."""
    limit = getattr(check, "tool_speed_limit", 0.0)
    speed = getattr(check, "tool_speed", -1.0)
    return speed / limit if limit > 0.0 and speed > 0.0 else 0.0


def clearance_when(check) -> str:
    """When ``check``'s closest approach was, in words: at a frame or just after it."""
    frame = check.clearance_frame
    if getattr(check, "clearance_between", False):
        return f"between frames {frame} and {frame + 1}"
    return f"at frame {frame}"


def _hardest_acceleration(samples, start_frame, end_frame, joints, fps) -> tuple[float, str]:
    """The largest acceleration against its limit at any of the move's own frames.

    Measured at each frame from its neighbours, which may lie outside the move:
    the frame a move ends on is where the next one's speed takes over, and a
    move keyed LINEAR changes speed there all at once. Both moves that meet at
    a waypoint report it.
    """
    limited = [(index, joint) for index, joint in enumerate(joints) if joint.acceleration]
    if not limited:
        return 0.0, ""
    ordered = sorted(samples, key=lambda s: s.frame)
    worst, name = 0.0, ""
    for before, now, after in zip(ordered, ordered[1:], ordered[2:], strict=False):
        if not start_frame <= now.frame <= end_frame:
            continue
        for index, joint in limited:
            value = acceleration(
                [(s.frame, float(s.q[index])) for s in (before, now, after)], fps
            )
            if value / joint.acceleration > worst:
                worst, name = value / joint.acceleration, joint.name
    return worst, name


def problems(check) -> list[str]:
    """What is wrong with one move, in words; empty when nothing is.

    Reads the fields of a :class:`MoveCheck` or anything shaped like one -- the
    copy stored on the rig included.
    """
    found = []
    note = getattr(check, "turn_note", "")
    if note:
        found.append(note)
    if check.line_error > LINE_TOLERANCE:
        found.append(f"{check.line_error * 1000:.1f} mm off the line")
    if check.twist_error > TWIST_TOLERANCE:
        found.append(f"turned {math.degrees(check.twist_error):.1f}° off")
    if getattr(check, "end_miss", -1.0) > LINE_TOLERANCE:
        found.append(f"{check.end_miss * 1000:.1f} mm from its waypoint at an end")
    if getattr(check, "end_turn_miss", -1.0) > TWIST_TOLERANCE:
        found.append(f"turned {math.degrees(check.end_turn_miss):.1f}° from its waypoint at an end")
    blend, reached = getattr(check, "blend", 0.0), getattr(check, "reached", -1.0)
    if blend > 0.0 and reached > blend + LINE_TOLERANCE:
        found.append(
            f"{reached * 1000:.1f} mm from its waypoint on its frame, outside its "
            f"{blend * 1000:.1f} mm blend"
        )
    speed, turn = getattr(check, "stop_speed", -1.0), getattr(check, "stop_turn_speed", -1.0)
    if speed > STOP_SPEED or turn > STOP_TURN:
        moving = [f"at {speed * 1000:.1f} mm/s"] if speed > STOP_SPEED else []
        if turn > STOP_TURN:
            moving.append(f"turning {math.degrees(turn):.1f}°/s")
        found.append(f"doesn't stop at its waypoint: the tool {' and '.join(moving)}")
    if getattr(check, "went_back", -1.0) > LINE_TOLERANCE:
        found.append(f"went {check.went_back * 1000:.1f} mm back along the line")
    if getattr(check, "turned_back", -1.0) > TWIST_TOLERANCE:
        found.append(f"turned {math.degrees(check.turned_back):.1f}° back")
    if check.limit_joint:
        found.append(f"{check.limit_joint} at its limit")
    if check.speed_ratio > 1.0 + SPEED_TOLERANCE:
        found.append(
            f"{check.speed_joint} at {check.speed_ratio * 100:.0f}% of its speed limit"
        )
    accel_ratio = getattr(check, "accel_ratio", 0.0)
    if accel_ratio > 1.0 + SPEED_TOLERANCE:
        found.append(
            f"{check.accel_joint} at {accel_ratio * 100:.0f}% of its acceleration limit"
        )
    tool_ratio = tool_speed_ratio(check)
    if tool_ratio > 1.0 + SPEED_TOLERANCE:
        found.append(
            f"the tool at {tool_ratio * 100:.0f}% of its speed limit "
            f"at frame {check.tool_speed_frame}"
        )
    needed = getattr(check, "frames_needed", 0)
    if needed and needed > check.end_frame - check.start_frame:
        found.append(f"needs about {needed} frames, has {check.end_frame - check.start_frame}")
    if getattr(check, "clearance_obstacle", "") and check.clearance < 0.0:
        depth = -check.clearance * 1000
        amount = f"{depth:.0f} mm" if depth >= 10 else f"{depth:.1f} mm"
        found.append(
            f"{check.clearance_bone} hits {check.clearance_obstacle} by {amount} "
            f"{clearance_when(check)}"
        )
    threshold = JUMP_PRISMATIC if check.jump_prismatic else JUMP_REVOLUTE
    if check.jump > threshold:
        amount = (
            f"{check.jump * 1000:.0f} mm"
            if check.jump_prismatic
            else f"{math.degrees(check.jump):.0f}°"
        )
        found.append(f"{check.jump_joint} jumps {amount} at frame {check.jump_frame}")
    return found


def frames_needed(check, samples, joints, fps, starts_job: bool, ends_job: bool) -> int:
    """About how many frames a move needs to keep within its speed and acceleration limits,
    and a linear move within its TCP speed limit.

    The move slowed down evenly: its speeds fall with the time it takes, and its
    accelerations with the square of it. That holds for a path that keeps its
    shape, so it's a fair estimate for a move solved smooth, as Optimize Motion
    solves it, and none for a job straight from Generate Motion. There, a
    linear move changes speed at its waypoints all at once, however long it
    takes.

    Only the move's own frames count. A waypoint between two moves is where
    the faster one's speed takes over, and the check reports it in both; a move
    with time to spare would be asked for frames it doesn't need. Its first and
    last frames count where they start or end the job, which only this move
    can start or stop. 0 for a move already within its limits.
    """
    frames = check.end_frame - check.start_frame
    first = check.start_frame if starts_job else check.start_frame + 1
    last = check.end_frame if ends_job else check.end_frame - 1
    own = [sample for sample in samples if first <= sample.frame <= last]
    inner, _ = _hardest_acceleration(samples, first, last, joints, fps) if own else (0.0, "")
    scale = max(check.speed_ratio, tool_speed_ratio(check), math.sqrt(inner))
    if frames <= 0 or scale <= 1.0 + SPEED_TOLERANCE:
        return 0
    # Less a hair, so a ratio of 1.5 read back as 1.5000001 asks for 30 frames, not 31.
    return math.ceil(frames * scale - 1e-6)


# --------------------------------------------------------------------------
# measuring
# --------------------------------------------------------------------------
def _check_endpoints(
    result: MoveCheck,
    samples: list[Sample],
    start_pose: np.ndarray,
    end_pose: np.ndarray,
    along: dict | None,
    blend_start: float,
    blend_end: float,
) -> None:
    """Both joint and linear moves must meet each unblended waypoint on its frame."""
    ends = (
        (result.start_frame, start_pose, blend_start),
        (result.end_frame, end_pose, blend_end),
    )
    for index, (frame, pose, radius) in enumerate(ends):
        if radius > 0.0:
            continue
        sample = next((s for s in samples if s.frame == frame and not s.subframe), None)
        if sample is None:
            continue
        if along is not None and frame in along:
            pose = along[frame][index]
        tool, taught = _unscaled(sample.tool), _unscaled(pose)
        distance = float(np.linalg.norm(tool[:3, 3] - taught[:3, 3]))
        turn = angle_between(quaternion(tool[:3, :3]), quaternion(taught[:3, :3]))
        result.end_miss = max(result.end_miss, distance)
        result.end_turn_miss = max(result.end_turn_miss, turn)


@dataclass
class LinePath:
    """How a linear move's tool kept to its path: what :func:`_line_errors` finds."""

    #: Worst distance from the segment, metres.
    line: float = 0.0
    #: Worst angle off the turn at its place along the line, radians.
    twist: float = 0.0
    #: Furthest it went back along its line, metres; along its turn, radians,
    #: on a line with no length to go back along.
    back: float = 0.0
    back_turn: float = 0.0


def _line_errors(
    samples: list[Sample],
    start_pose: np.ndarray,
    end_pose: np.ndarray,
    along: dict | None = None,
    blend_start: float = 0.0,
    blend_end: float = 0.0,
) -> LinePath:
    """How a linear move's tool kept to its path, against the segment as it is on
    each sample's frame, where ``along`` says it moves.

    Where it blends into the move before or after, within ``blend_start`` of its
    start or ``blend_end`` of its end, the tool is free: its line and turn there
    don't count. Along the line, a tool inside a blend has got as far as the
    blend's edge, so going about inside it goes nowhere back, but leaving it
    backwards does. See :func:`_check_endpoints` for the waypoints themselves.

    About the path, not the timing: a linear move claims where the tool goes,
    and Optimize Motion is free to change when it gets there. So:
    - Its distance is to the *segment*, not to where the tool should be at
      that frame.
    - Its turn is compared with the turn at the tool's own place along the
      segment, give or take :data:`LINE_TOLERANCE` along it either way. A line
      millimetres long turns its whole turn in those millimetres, and the slack
      keeps noise in where the tool is along it from reading as a turn off it.
      On a segment shorter than that, that's anywhere on the turn: the nearest
      point of it, as for a position the nearest point of the segment.

    The path is run once, start to end. We measure how far the tool goes back
    along the line, or along the turn where the line has no length. Easing and
    pausing go nowhere back.
    """
    found = LinePath()
    furthest = None
    for sample in sorted(samples, key=lambda s: s.frame + s.subframe):
        first, last = start_pose, end_pose
        if along is not None and int(sample.frame) in along:
            first, last = along[int(sample.frame)]
        first, last = np.asarray(first, dtype=float), np.asarray(last, dtype=float)
        a, b = first[:3, 3], last[:3, 3]
        segment = b - a
        length = float(np.linalg.norm(segment))
        point = np.asarray(sample.tool, dtype=float)[:3, 3]
        q_tool = quaternion(np.asarray(sample.tool)[:3, :3])
        q_first, q_last = quaternion(first[:3, :3]), quaternion(last[:3, :3])

        inside = [
            edge
            for radius, centre, edge in (
                (blend_start, a, blend_start),
                (blend_end, b, length - blend_end),
            )
            if radius > 0.0 and float(np.linalg.norm(point - centre)) <= radius + LINE_TOLERANCE
        ]
        if inside:
            if length > LINE_TOLERANCE:
                furthest = _gone_along(found, furthest, inside[0], "back")
            continue
        if length > LINE_TOLERANCE:
            # Unclipped: past an end is further from the other end's turn.
            place = float((point - a) @ segment / length**2)
            slack = LINE_TOLERANCE / length
        else:
            # No line to place the tool by, or float noise for one: a turn in
            # place, where noise a micron long put the tool thousands of its
            # lengths past an end. Anywhere on the turn is on it.
            place, slack = 0.0, 1.0
        # The distance is to the segment however short: held to its ends, the
        # projection is well defined for any length but none.
        nearest = 0.0
        if length > 0.0:
            nearest = min(max(float((point - a) @ segment / length**2), 0.0), 1.0)
        found.line = max(found.line, float(np.linalg.norm(point - (a + nearest * segment))))
        found.twist = max(
            found.twist,
            off_turn(
                q_tool, q_first, q_last,
                min(max(place - slack, 0.0), 1.0),
                min(max(place + slack, 0.0), 1.0),
            ),
        )

        # How far along it has got: metres along the line, or radians along
        # the turn where there is no line to go along.
        if length > LINE_TOLERANCE:
            furthest = _gone_along(found, furthest, place * length, "back")
        else:
            furthest = _gone_along(
                found, furthest, turn_place(q_tool, q_first, q_last), "back_turn"
            )
    return found


def _gone_along(found: LinePath, furthest, gone: float, which: str):
    """The furthest the tool has got, after it gets to ``gone`` metres along
    the line, or radians along the turn: ``which`` says, and how far back from
    the furthest it went is kept on ``found``."""
    if furthest is not None and furthest[1] == which:
        setattr(found, which, max(getattr(found, which), furthest[0] - gone))
        gone = max(gone, furthest[0])
    return (gone, which)


def _limit_joint(values: np.ndarray, joints: list[Joint]) -> str:
    """The joint that came closest to a limit, if any reached it."""
    closest, name = LIMIT_MARGIN, ""
    for index, joint in enumerate(joints):
        column = values[:, index]
        margins = []
        if joint.lower is not None:
            margins.append(float(np.min(column - joint.lower)))
        if joint.upper is not None:
            margins.append(float(np.min(joint.upper - column)))
        if margins and min(margins) < closest:
            closest, name = min(margins), joint.name
    return name


# --------------------------------------------------------------------------
# rotations, in (w, x, y, z)
# --------------------------------------------------------------------------
def slerp(a: np.ndarray, b: np.ndarray, fraction: float) -> np.ndarray:
    """Spherical interpolation the short way round."""
    b = -b if float(a @ b) < 0.0 else b
    cosine = float(np.clip(a @ b, -1.0, 1.0))
    if cosine > 0.9995:
        out = a + fraction * (b - a)
        return out / np.linalg.norm(out)
    angle = math.acos(cosine)
    return (
        math.sin((1.0 - fraction) * angle) * a + math.sin(fraction * angle) * b
    ) / math.sin(angle)


def angle_between(a: np.ndarray, b: np.ndarray) -> float:
    """The rotation angle taking one orientation to the other, in radians."""
    return 2.0 * math.acos(min(abs(float(a @ b)), 1.0))


def _arc(start: np.ndarray, end: np.ndarray):
    """The short turn from ``start`` to ``end`` as an arc of a great circle: the
    unit quaternion across it from ``start``, and the arc's angle. None for no turn."""
    end = -end if float(start @ end) < 0.0 else end
    across = end - float(start @ end) * start
    norm = float(np.linalg.norm(across))
    if norm < 1e-12:
        return None
    return across / norm, math.atan2(norm, float(start @ end))


def turn_place(q: np.ndarray, start: np.ndarray, end: np.ndarray) -> float:
    """How far round the short turn from ``start`` to ``end`` ``q`` is, in radians
    of rotation: where it projects onto the turn's great circle, unclipped.

    An angle on that circle is half the rotation it stands for. ``q`` and ``-q``
    project to opposite points; the one nearer the arc is taken.
    """
    arc = _arc(start, end)
    if arc is None:
        return 0.0
    across, turn = arc
    x, y = float(q @ start), float(q @ across)

    def outside(phi: float) -> float:
        return max(-phi, phi - turn, 0.0)

    return 2.0 * min((math.atan2(y, x), math.atan2(-y, -x)), key=outside)


def off_turn(q: np.ndarray, start: np.ndarray, end: np.ndarray, low: float, high: float) -> float:
    """How far ``q`` is from the nearest point of the short turn from ``start`` to
    ``end``, between fractions ``low`` and ``high`` of it, in radians.

    The turn is an arc of the great circle through the two quaternions, so the
    nearest point is ``q`` projected onto that circle, held to the arc. ``q``
    and ``-q`` are one orientation, and project to opposite points: both are
    tried, and the ends of the arc.
    """
    arc = _arc(start, end)
    if arc is None:
        return angle_between(q, start)
    across, turn = arc

    def at(phi: float) -> np.ndarray:
        return math.cos(phi) * start + math.sin(phi) * across

    lowest, highest = low * turn, high * turn
    x, y = float(q @ start), float(q @ across)
    candidates = [lowest, highest]
    for phi in (math.atan2(y, x), math.atan2(-y, -x)):
        candidates.append(min(max(phi, lowest), highest))
    return min(angle_between(q, at(phi)) for phi in candidates)
