"""Solve a motion job jointly over all its frames with PyRoki and jaxls.

The Blender operator samples the job into arrays. The solver follows taught
waypoints, lines and blend radii while penalising joint motion, acceleration,
jerk and deviation from the original job. Joint limits, TCP speed and obstacle
clearance are soft costs. Motion Check must verify the result independently.

A solve can restart from an improving pass. With obstacles it also tries a
second schedule of clearance penalties. With an enlarged Root it also tries
an eased pace along lines. All starts are scored at the same saturation.

Jobs are padded to a frame bucket to reuse compiled kernels across retimes.
The padding holds the end pose still. This module has no Blender dependency.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np

from .base import SolverError

#: Lengths a job is padded to, in frames. Retiming within a bucket reuses the solve.
BUCKETS = (32, 64, 128, 256, 512, 1024, 2048)
#: Frames the robot stands still before the job and after it. The acceleration
#: at a frame is measured from the two either side, so the job's own first and
#: last frames are measured against a robot at rest, as playback shows it.
REST_FRAMES = 2

#: The tool's pose at a waypoint and along a line: per metre and per radian.
#: Stiff, since the limit costs pull against them wherever the frames are too
#: few: at 1000 per metre a waypoint gave 0.17 mm there, at 10000 0.002 mm.
POSITION_WEIGHT = 10000.0
ORIENTATION_WEIGHT = 2000.0
#: Smoothness, on acceleration (rad/s²) and jerk (rad/s³), as the spike tuned
#: them: enough to smooth what the limits leave free.
ACCELERATION_SMOOTHING = 0.02
JERK_SMOOTHING = 0.002
#: How hard each frame is pulled toward the job it started from, toward the
#: configuration taught at a waypoint, and to where a pinned joint is.
JOB_WEIGHT = 0.01
WAYPOINT_WEIGHT = 10.0
PIN_WEIGHT = 1000.0

#: What a joint's speed or acceleration costs past its limit, per whole limit
#: past it. Aimed 2% inside, on a job that needed a joint near its top speed:
#: at 1 it ran the joint at 100.0% of it, and to the iteration cap; at 3,
#: 98.4%, in 12 iterations.
LIMIT_WEIGHT = 3.0
#: How far inside each speed and acceleration limit the costs aim, as a
#: fraction of the limit.
LIMIT_MARGIN = 0.03
#: A limit for a joint that has none: never reached.
UNLIMITED = 1.0e4
#: What a joint costs past its range, per radian or metre: a millimetre or a
#: milliradian past costs what a tenth of a millimetre off a waypoint does.
RANGE_WEIGHT = 1000.0
#: How hard a linear move's tool is kept going forward along its line, per unit
#: of the line it would go back, and the band its corner is rounded over.
ORDER_WEIGHT = 1000.0
ORDER_BAND = 1e-4
#: How hard the tool's acceleration is kept down where a linear move meets the
#: move before or after it, per m/s², and over how many frames either side of
#: the waypoint.
#: At an exact corner a solve can stop on a tiny step before slowing
#: sufficiently (#219). A blend or an infeasibly fast joint move needs
#: speed through the corner. Leave room for detours around obstacles
#: or joint limits inside a blend (#208).
CORNER_WEIGHT = 0.3
FAST_CORNER_WEIGHT = 0.2
DETOUR_CORNER_WEIGHT = 0.1
CORNER_FRAMES = 2
#: Where a motion blends past its waypoint: the share of the blend's radius,
#: inside it, over which a line lets go of the tool and the pull back into it
#: on the waypoint's frame is rounded. At 0.1% of it, a 5 mm blend between two
#: lines on arm6 ended at twice the cost, with a joint at 107% of its
#: acceleration limit.
ZONE_BAND = 0.1
#: How hard the tool is held to its speed within a blend, per share of it
#: lost. Slowing is the cheapest way round a corner, so without it a 5 mm
#: blend between two lines on arm6 slowed to 0.062 m/s, where it keeps 0.104,
#: and a joint reached its acceleration limit.
KEEP_WEIGHT = 1.0
#: Lines shorter than this, metres, keep Generate Motion's pace: a turn in place
#: has no line to read the tool's place along it off.
SHORTEST_LINE = 1e-3
#: On free lines, a lightly damped first step can change the pace so much
#: that jaxls rejects it repeatedly. Start with a smaller step, then let
#: damping adapt normally. Stop at a relative gain below 0.2% on an accepted
#: step. The inner linear solve still needs its full precision (#207).
LINE_DAMPING = 20.0
LINE_COST_TOLERANCE = 0.002
#: Iterations at most. A job that has not settled by then is returned as it is.
MAX_ITERATIONS = 100
#: How far conjugate gradient cuts its residual for each step, at most, against
#: jaxls's 1e-2: see the module's docstring. Measured on arm6, with 150-frame
#: moves at 24 fps either side of a linear one: a joint was left at 2.6 times
#: its acceleration limit at 1e-2, 1.4 at 1e-3 and 1.6 at 1e-4. At 1e-5 every
#: move was within its limits, as an exact (dense) step has them; 1e-6 only
#: took three times as long.
STEP_TOLERANCE = 1e-5
#: How many times a solve that stopped short is solved again from where it
#: stopped, at most, and the fraction of its cost the last pass has to have
#: cut to earn another. See the module's docstring.
RESTARTS = 4
RESTART_GAIN = 0.01
#: How far past a limit, as a fraction of it, and how far short of a
#: clearance, in metres, a hinge's corner is rounded over: see :func:`hinge`.
LIMIT_BAND = 0.01
CLEARANCE_BAND = 0.002

#: What coming closer to an obstacle than the robot is to keep costs, per metre
#: closer, before it levels off: a tenth of a whole limit over per 10 mm. See
#: the module's docstring. Measured on arm6 with a post 72 mm into the
#: forearm: at 30 and 300 it went round within every limit; at 10000, the
#: weight of a waypoint, it went round over them, and at 100 it stuck at
#: 62 mm in.
COLLISION_WEIGHT = 30.0
#: How much further than asked the collision cost aims, in metres, so the
#: robot lands at least as far away as asked where it can.
CLEARANCE_MARGIN = 0.002
#: Golden-section steps for where along a capsule an obstacle is closest:
#: each keeps 0.618 of the interval, so 24 take a 2 m capsule's to 0.02 mm.
SEARCH_STEPS = 24
#: Metres short past which the collision cost levels off, growing as the
#: logarithm of the depth: an obstacle half a metre into an arm that can't
#: leave it pulls little harder than one 20 mm in.
SATURATION = 0.02
#: The second start's first passes, one at each saturation, before its passes
#: at :data:`SATURATION`: see :func:`saturations` and the module's docstring.
#: Kept by cost, it leaves 3 of the 64 arm6 jobs inside.
SATURATION_SCHEDULE = (0.2, 0.05)
#: How far short of what it was asked a pair has to end to count as short, in
#: metres: half a millimetre is the solve's own noise, as the report has it.
SHORT = 0.0005
#: A pair still short is conceded where the solve moved its closest approach
#: by less than this fraction of what the taught job lacked, or than
#: :data:`CONCEDE_LEAST` metres: it was never going to get clear. Conceded, it
#: is asked for what it had less :data:`CONCEDE_SLACK`. See :func:`conceded`.
CONCEDE_GAIN = 0.1
CONCEDE_LEAST = 0.002
CONCEDE_SLACK = 0.001
#: Nor is a pair conceded where the solve took its closest frame between the
#: pinned ones this fraction or more of the way to what was asked: a pinned
#: frame can be the move's closest and hide that. Where a pair was conceded on
#: arm6 and the KR120 job, the solve had gained 0 to 11% of the way there.
CONCEDE_BETWEEN = 0.25
#: Capsules and obstacles are padded to these counts, so a kernel serves a
#: scene until it outgrows one.
CAPSULE_BUCKETS = (8, 16, 32, 64, 128, 256)
OBSTACLE_BUCKETS = (4, 8, 16, 32, 64, 128, 256)
#: Obstacle shapes, by the names ``rig/collision.py`` gives them.
SHAPES = ("BOX", "SPHERE", "FLOOR")


def saturations(collision: bool) -> tuple[np.ndarray, np.ndarray]:
    """Each start's saturation on each pass it can take, (starts, passes), and
    how many passes it may take at most, (starts,).

    With obstacles, two starts: one at :data:`SATURATION` throughout, and one
    with a pass at each of :data:`SATURATION_SCHEDULE` first. Without, the
    first alone. Each may take :data:`RESTARTS` passes past its schedule's.
    Arrays the kernel takes, so the values change without compiling it again.
    """
    passes = len(SATURATION_SCHEDULE) + RESTARTS + 1 if collision else RESTARTS + 1
    rows = [np.full(passes, SATURATION)]
    most = [RESTARTS + 1]
    if collision:
        rows.append(np.array([*SATURATION_SCHEDULE, *[SATURATION] * (RESTARTS + 1)]))
        most.append(passes)
    return np.array(rows, dtype=float), np.array(most, dtype=np.int32)


def bucket(frames: int) -> int:
    """The padded length for a problem of ``frames`` frames, its rest frames included."""
    for size in BUCKETS:
        if frames <= size:
            return size
    # The user's job is what they know the length of: the rest frames are ours.
    raise SolverError(
        f"a job of {frames - 2 * REST_FRAMES} frames is too long to optimise; the most is "
        f"{BUCKETS[-1] - 2 * REST_FRAMES}"
    )


@dataclass(frozen=True)
class Problem:
    """A job to optimise, as arrays over its frames and PyRoki's actuated joints.

    ``targets`` are poses of the link PyRoki aims at, in the frame the solver
    works in; a frame with no target has weight 0 and any pose.
    """

    #: (frames, dof): the job as it plays, where the solve starts.
    q_init: np.ndarray
    #: (frames, 4, 4)
    targets: np.ndarray
    #: (frames,)
    position_weight: np.ndarray
    #: (frames,)
    orientation_weight: np.ndarray
    #: (frames, dof): what each joint is pulled toward, and how hard.
    prior: np.ndarray
    prior_weight: np.ndarray
    #: (dof,), rad/s or m/s, and rad/s² or m/s²; :data:`UNLIMITED` where none.
    speed_limit: np.ndarray
    acceleration_limit: np.ndarray
    #: Seconds per frame.
    dt: float
    link_index: int
    #: The robot's capsules and the obstacles to keep them clear of, or None
    #: to solve without: see :class:`Collision`.
    collision: Collision | None = None
    #: Linear moves whose pace along their line is free, or None for none:
    #: see :class:`Lines`.
    lines: Lines | None = None

    @property
    def frames(self) -> int:
        return int(len(self.q_init))


@dataclass(frozen=True)
class Collision:
    """The robot's capsules, the obstacles on each frame, and how far to keep between.

    Capsules ride on PyRoki's links: each is a segment in its link's frame,
    and the solver places it with the link on every frame. Obstacles are where
    the scene had them on each frame, in world space, as the Motion Check
    measures them (``rig/collision.py``).
    """

    #: (C,) the link each capsule rides on, as PyRoki numbers its links.
    link: np.ndarray
    #: (C, 3) each capsule's ends in its link's frame.
    a: np.ndarray
    b: np.ndarray
    #: (C,) radii in world space: the robot's scale taken in.
    radius: np.ndarray
    #: (frames, 4, 4) world space from the solver's frame on each frame: the
    #: robot's object and Root, which may be carried.
    placement: np.ndarray
    #: (O,) each obstacle's shape: :data:`SHAPES` numbers them.
    kind: np.ndarray
    #: (frames, O, 4, 4) each obstacle's frame in world space, rotation and
    #: centre: unscaled, as ``rig/collision.py``'s ``Obstacle.matrix``.
    frame: np.ndarray
    #: (frames, O, 3) a box's half-extents, or a sphere's radius first.
    size: np.ndarray
    #: (frames,) 1 on frames the robot has to keep clear on, 0 elsewhere.
    weight: np.ndarray
    #: Metres the robot is to keep from every obstacle.
    keep_clear: float
    #: (frames, C, O) the most each capsule is asked to keep from each obstacle
    #: on each frame, in metres, where that is less than ``keep_clear``: see
    #: :func:`conceded` and :func:`eased`. None for a uniform request.
    allow: np.ndarray | None = None

    @property
    def shape(self) -> tuple[int, int]:
        """Capsules and obstacles, padded: what a kernel is compiled for."""
        return padded(len(self.link), CAPSULE_BUCKETS), padded(len(self.kind), OBSTACLE_BUCKETS)


@dataclass(frozen=True)
class Lines:
    """Linear moves, each with its tool's place along its line left free.

    On a frame inside a line, the tool is aimed at the point of the line it is
    nearest, turned as that place calls for, not at where Generate Motion put
    it: the solve chooses how far along the tool is on each frame, and so its
    pace. The line itself is fixed, and so are its ends on their frames.
    """

    #: (frames, 4, 4): the tool at the line's start and end, on each frame, in
    #: the solver's frame; on an object that moves, where it has them then.
    start: np.ndarray
    end: np.ndarray
    #: (frames,): 1 on a frame inside a line, where the place is free; 0 elsewhere,
    #: where the frame's own target is aimed at.
    weight: np.ndarray
    #: (frames,): 1 where the frame and the one before it are on one line: kept
    #: going forward there, and under the TCP limit.
    step: np.ndarray
    #: (frames,): 1 on a step from a line's first frame, or onto its last. Its
    #: ends are 0 and 1 there, whatever the frame's own place: a frame two
    #: lines share ends one and starts the other.
    from_start: np.ndarray
    to_end: np.ndarray
    #: (frames,): on a step, the line's mean speed in the rig's frame, m/s: its
    #: length over its move's time. A TCP limit under it can't be kept to, and
    #: the excess is measured against it instead, so as not to outweigh the
    #: waypoints the more, the lower the limit is set.
    pace: np.ndarray
    #: (frames,): weight on tool acceleration around a line end or blend,
    #: zero elsewhere. Capped for jobs that require detours.
    corner: np.ndarray
    #: (4, 4): the solver's link in the tool's frame. The tool runs along the
    #: line, and the link wherever that puts it.
    correction: np.ndarray
    #: The tool's top speed along a line, m/s; :data:`UNLIMITED` for none.
    speed_limit: float = UNLIMITED
    #: (3, 3): the solver's frame to the rig's, without the translation: what
    #: a step of the tool is measured in, as the Motion Check measures it. The
    #: solver's frame is the rig's with Root's pose taken out.
    measure: np.ndarray = field(default_factory=lambda: np.eye(3))
    #: (frames + 2, 3, 4): Root transforms including one frame either side,
    #: for the tool's acceleration at the ends. None for a static Root.
    root: np.ndarray | None = None
    #: (frames, 3): on the frame of a waypoint a motion blends past, the
    #: waypoint, in the solver's frame. None for no blends.
    zone_centre: np.ndarray | None = None
    #: (frames,): how far from it the tool may be there, metres in the rig's
    #: frame, and 1 on those frames, 0 elsewhere.
    zone_radius: np.ndarray | None = None
    zone_weight: np.ndarray | None = None
    #: (frames, 2, 3) and (frames, 2): on a frame inside a line, the waypoints
    #: at its start and end, in the solver's frame, and the radius it blends
    #: past each by, 0 where it meets it. Within one, the line isn't held.
    gate_centre: np.ndarray | None = None
    gate_radius: np.ndarray | None = None
    #: (frames, 2): on a step of a move that blends at its start or its end,
    #: the speed the tool keeps to at least within that blend, m/s in the
    #: rig's frame, beside the sphere in ``gate_centre``; 0 elsewhere.
    keep: np.ndarray | None = None

    @classmethod
    def none(cls, frames: int) -> Lines:
        """No lines: every frame's place held where it is."""
        eye = np.repeat(np.eye(4)[None], frames, axis=0)
        return cls(
            start=eye, end=eye.copy(), weight=np.zeros(frames),
            step=np.zeros(frames), from_start=np.zeros(frames), to_end=np.zeros(frames),
            pace=np.zeros(frames), corner=np.zeros(frames), correction=np.eye(4),
        )


def asked(collision: Collision) -> np.ndarray:
    """What each capsule is asked to keep from each obstacle on each frame: (frames, C, O).

    ``keep_clear`` and :data:`CLEARANCE_MARGIN`, or what :attr:`Collision.allow`
    allows where that is less.
    """
    shape = (len(collision.frame), len(collision.link), len(collision.kind))
    full = np.full(shape, collision.keep_clear + CLEARANCE_MARGIN)
    if collision.allow is None:
        return full
    return np.minimum(full, np.asarray(collision.allow, dtype=float))


def conceded(
    collision: Collision, taught: np.ndarray, reached: np.ndarray, stretches
) -> Collision | None:
    """``collision`` with the pairs a solve couldn't bring clear no longer asked to be.

    ``taught`` and ``reached`` are (frames, C, O): each capsule's clearance from
    each obstacle in the job as it plays, and in the job a solve ended with.
    ``stretches`` are the ``(first row, last row)`` of each move, between the
    frames the robot is pinned on. Returns None where nothing is conceded.

    A capsule that can't get clear of an obstacle still costs on every frame
    it is short, and fewer such frames is all a solve can do about it: it
    hurries. That happens where the capsule has to pass through, as a lug that
    only one joint moves does, and next to a waypoint taught closer than Keep
    Clear By, where the frames beside it can't be as far either. Such a pair
    shows in what the solve ended with, on a move:
    - still short on a frame between its pinned ones, whose cost no solve can
      change;
    - its closest approach on the move, pinned frames and all, no further out
      than taught, within :data:`CONCEDE_GAIN` of what that lacked or
      :data:`CONCEDE_LEAST`;
    - and its closest frame between the pinned ones not taken
      :data:`CONCEDE_BETWEEN` of the way to what was asked, since a waypoint
      taught close can be the move's closest whatever the solve did between.

    On that move, the pair is then asked for no more than the closer of the
    two, less :data:`CONCEDE_SLACK`, on every frame, so no frame of it costs
    and hurrying gains nothing. That capsule may then come as close to that
    obstacle anywhere on the move. A pair the solve did bring closer to clear,
    and every pair on the other moves, is asked for what it was.
    """
    aim = asked(collision)
    allow = aim.copy()
    found = False
    for first, last in stretches:
        if last - first < 2:
            continue  # nothing between the pins for a solve to move
        rows, inner = slice(first, last + 1), slice(first + 1, last)
        short = (reached[inner] < aim[inner] - SHORT).any(axis=0)
        was, now = taught[rows].min(axis=0), reached[rows].min(axis=0)
        lacking = np.maximum(aim[rows] - taught[rows], 0.0).max(axis=0)
        gain = np.maximum(CONCEDE_LEAST, CONCEDE_GAIN * lacking)
        between = np.maximum(aim[inner] - taught[inner], 0.0).max(axis=0)
        gained = reached[inner].min(axis=0) - taught[inner].min(axis=0)
        give = short & (np.abs(now - was) < gain) & ~(gained >= CONCEDE_BETWEEN * between)
        if not give.any():
            continue
        found = True
        floor = np.minimum(was, now) - CONCEDE_SLACK
        allow[rows] = np.where(give[None], np.minimum(allow[rows], floor[None]), allow[rows])
    return replace(collision, allow=allow) if found else None


def conceded_crossing(concession: Collision | None, reached: np.ndarray, stretches) -> bool:
    """Is there a conceded penetration on a frame the retry can move?

    A pinned endpoint inside an obstacle cannot change which frame it is
    on. Only a crossing between pins can shift as the motion slows down.
    """
    if concession is None or concession.allow is None:
        return False
    for first, last in stretches:
        inner = slice(first + 1, last)
        if np.any((concession.allow[inner] < 0) & (reached[inner] < 0)):
            return True
    return False


def eased(
    collision: Collision, segments: np.ndarray, reached: np.ndarray, stretches, blended=None
) -> Collision | None:
    """Ease a short pair's clearance only on moves touching the pin (#192).

    Measure each taught capsule end in the obstacle's own coordinates. A
    common translation or rotation then earns no extra clearance. Travel
    bounds how much clearance can change, but asking for that whole bound
    still forces the robot to hurry when it moves obliquely to the surface.
    Allow a quarter of the travel for opening the gap. On arm6, half still
    wound the base back 0.50 rad at 250 mm.
    """
    aim = asked(collision)
    allow = aim.copy()
    for first, last in stretches:
        if last - first < 2:
            continue
        rows = slice(first + 1, last)
        span = slice(first, last + 1)
        for pin in (first, last):
            if blended is not None and blended[pin]:
                continue
            close = reached[pin] < collision.keep_clear - SHORT
            for capsule, obstacle in np.argwhere(close):
                frame = collision.frame[span, obstacle]
                points = segments[span, capsule]
                local = (points - frame[:, None, :3, 3]) @ frame[:, :3, :3]
                moved = np.linalg.norm(local[1:-1] - local[pin - first], axis=-1).max(axis=-1)
                cap = max(0.0, reached[pin, capsule, obstacle]) + 0.25 * moved
                target = allow[rows, capsule, obstacle]
                np.minimum(target, cap, out=target)
    return replace(collision, allow=allow) if np.any(allow < aim) else None


def _within_tcp_limit(problem: Problem, robot, q: np.ndarray) -> bool:
    """Check TCP speed on linear steps, in the rig's frame as in the Motion Check."""
    lines = problem.lines
    if lines is None or lines.speed_limit >= UNLIMITED or not np.any(lines.step):
        return True

    from .pyroki_backend import _wxyz_xyz_to_matrix

    links = np.asarray(robot.forward_kinematics(q.astype(np.float32)))[:, problem.link_index]
    offset = np.linalg.inv(lines.correction)[:, 3]
    tool = np.array([_wxyz_xyz_to_matrix(link) @ offset for link in links])
    if lines.root is None:
        positions = tool[:, :3] @ lines.measure.T
    else:
        positions = np.einsum("fij,fj->fi", lines.root[1:-1], tool)
    travel = np.linalg.norm(np.diff(positions, axis=0), axis=1)
    return bool(np.all(travel[lines.step[1:] > 0] <= lines.speed_limit * problem.dt))


def keep_retry(
    problem: Problem, robot, first: np.ndarray, retry: np.ndarray, q: np.ndarray
) -> bool:
    """Accept an eased solve only within joint limits and with clearance preserved.

    Compare every pair on every frame up to the local request. Surplus
    clearance from rushing away from a pin is precisely what can be traded
    for a gentler approach. Never trade a clear path for a collision.
    """
    if not all(np.isfinite(a).all() for a in (first, retry, q)):
        return False
    joints = robot.joints
    if np.any(q < np.asarray(joints.lower_limits)) or np.any(q > np.asarray(joints.upper_limits)):
        return False
    # As in the padded solve, the robot is at rest either side of the job.
    speed = np.diff(q, axis=0, prepend=q[:1], append=q[-1:]) / problem.dt
    accel = np.diff(speed, axis=0) / problem.dt
    if np.any(np.abs(speed) > problem.speed_limit) or np.any(
        np.abs(accel) > problem.acceleration_limit
    ):
        return False
    floor = np.minimum(first, asked(problem.collision) - CLEARANCE_MARGIN)
    floor = np.maximum(floor - SHORT, np.minimum(first, 0.0))
    return bool(np.all(retry >= floor)) and _within_tcp_limit(problem, robot, q)


def padded(count: int, buckets: tuple) -> int:
    """``count`` capsules or obstacles, rounded up to the next of ``buckets``."""
    for size in buckets:
        if count <= size:
            return size
    raise SolverError(f"{count} is too many to keep clear: the most is {buckets[-1]}")


def at_rest(problem: Problem) -> tuple[Problem, slice]:
    """``problem`` with the robot still before and after it, padded to its bucket.

    Returns the padded problem and where the job's own frames sit in it. The
    frames added hold the job's first and last values, pinned, and ask nothing
    of the tool.
    """
    frames = problem.frames
    size = bucket(frames + 2 * REST_FRAMES)
    before, after = REST_FRAMES, size - frames - REST_FRAMES

    def held(array):
        return np.concatenate(
            [np.repeat(array[:1], before, axis=0), array, np.repeat(array[-1:], after, axis=0)]
        )

    def zero(array):
        return np.concatenate([np.zeros(before), array, np.zeros(after)])

    dof = problem.q_init.shape[1]
    weight = np.concatenate(
        [
            np.full((before, dof), PIN_WEIGHT),
            problem.prior_weight,
            np.full((after, dof), PIN_WEIGHT),
        ]
    )
    collision = problem.collision
    if collision is not None:
        # Obstacles stand where they did on the job's ends; nothing is asked
        # of the robot there, pinned as it is.
        collision = replace(
            collision,
            placement=held(collision.placement),
            frame=held(collision.frame),
            size=held(collision.size),
            weight=zero(collision.weight),
            allow=None if collision.allow is None else held(collision.allow),
        )
    lines = problem.lines if problem.lines is not None else Lines.none(frames)
    if lines.zone_weight is None:
        lines = replace(
            lines, zone_centre=np.zeros((frames, 3)), zone_radius=np.zeros(frames),
            zone_weight=np.zeros(frames), gate_centre=np.zeros((frames, 2, 3)),
            gate_radius=np.zeros((frames, 2)), keep=np.zeros((frames, 2)),
        )
    lines = replace(
        lines,
        zone_centre=held(lines.zone_centre),
        zone_radius=held(lines.zone_radius),
        zone_weight=zero(lines.zone_weight),
        gate_centre=held(lines.gate_centre),
        gate_radius=np.concatenate(
            [np.zeros((before, 2)), lines.gate_radius, np.zeros((after, 2))]
        ),
        keep=np.concatenate([np.zeros((before, 2)), lines.keep, np.zeros((after, 2))]),
        start=held(lines.start),
        end=held(lines.end),
        weight=zero(lines.weight),
        step=zero(lines.step),
        from_start=zero(lines.from_start),
        to_end=zero(lines.to_end),
        pace=zero(lines.pace),
        corner=zero(lines.corner),
        root=None if lines.root is None else held(lines.root),
    )
    padded_problem = replace(
        problem,
        lines=lines,
        q_init=held(problem.q_init),
        targets=held(problem.targets),
        position_weight=zero(problem.position_weight),
        orientation_weight=zero(problem.orientation_weight),
        prior=held(problem.prior),
        prior_weight=weight,
        collision=collision,
    )
    return padded_problem, slice(before, before + frames)


# --------------------------------------------------------------------------
# the compiled solve
# --------------------------------------------------------------------------
@dataclass
class Pending:
    """A solve dispatched to JAX and not necessarily finished. Never blocks to ask."""

    q: object
    iterations: object
    own: slice
    #: The kernel's account of the solve, for :meth:`passes`: the start kept,
    #: and per start the cost it ended on, the cost it began from, how many
    #: passes it took, and per pass the cost it ended on, which of jaxls's
    #: stopping rules fired, and its iterations.
    why: tuple | None = None
    #: Each start's saturation on each pass, (starts, passes): :func:`saturations`.
    saturation: np.ndarray | None = None
    #: Each pair's clearance on each padded frame, as taught and as solved, and
    #: how many capsules and obstacles are real: see :meth:`clearances`. None
    #: without obstacles.
    clear: tuple | None = None
    count: tuple[int, int] | None = None

    def ready(self) -> bool:
        is_ready = getattr(self.q, "is_ready", None)
        return bool(is_ready()) if is_ready is not None else True

    def result(self) -> tuple[np.ndarray, int]:
        """The job's own frames, (frames, dof), and the kept start's iterations. Waits if needed.

        jaxls counts an iteration per damping it tries, taken or not: a count,
        not a measure of progress.
        """
        q = np.asarray(self.q, dtype=np.float64)[self.own]
        return q, int(np.asarray(self.iterations))

    def clearances(self, taught: bool = False) -> np.ndarray | None:
        """How far each capsule is from each obstacle on the job's own frames: (frames, C, O).

        As solved, or as the job played before the solve if ``taught``, measured
        as the solve measures it. None without obstacles. Waits if needed.
        """
        if self.clear is None:
            return None
        capsules, obstacles = self.count
        which = self.clear[0] if taught else self.clear[1]
        return np.asarray(which, dtype=np.float64)[self.own, :capsules, :obstacles]

    def kept(self) -> int:
        """Which start's result the solve kept: the one that ended cheaper. Waits if needed."""
        return 0 if self.why is None else int(np.asarray(self.why[0]))

    def ended(self) -> list[float]:
        """The cost each start ended on, at :data:`SATURATION`. Waits if needed."""
        return [] if self.why is None else [float(x) for x in np.asarray(self.why[1])]

    def passes(self, start: int | None = None) -> list[Pass]:
        """Each pass of a start, in order: the kept one's unless ``start`` says. Waits if needed."""
        if self.why is None:
            return []
        which = self.kept() if start is None else start
        begun, solves, costs, criteria, iterations = (
            np.asarray(x)[which] for x in self.why[2:]
        )
        saturation = np.full(len(costs), SATURATION)
        if self.saturation is not None:
            saturation = self.saturation[which]
        found, before = [], float(begun)
        for index in range(int(solves)):
            cost_ended, gradient_ended, step_ended = (bool(x) for x in criteria[index])
            found.append(
                Pass(
                    before=before,
                    after=float(costs[index]),
                    iterations=int(iterations[index]),
                    settled=cost_ended or gradient_ended,
                    stopped_on_step=step_ended,
                    saturation=float(saturation[index]),
                )
            )
            before = min(before, float(costs[index]))
        return found


@dataclass(frozen=True)
class Pass:
    """One of jaxls's solves within a solve: see :data:`RESTARTS`."""

    #: The cost it started from and ended on.
    before: float
    after: float
    #: jaxls's iterations: one per damping tried.
    iterations: int
    #: Whether it ended on jaxls's cost or gradient rule: nothing left to gain.
    settled: bool
    #: Whether it ended on the size of a step, which a stall also ends on.
    stopped_on_step: bool
    #: The collision cost's saturation it solved with: see :func:`saturations`.
    #: Its costs, ``before`` and ``after``, are at :data:`SATURATION` all the same.
    saturation: float = SATURATION


def _needs_eased_start(lines: Lines | None) -> bool:
    """Enlarging Root magnifies the line-end acceleration cost quadratically.

    The solve from Generate's steady pace can then stall on a tiny step
    before the tool has slowed down (#261). Try easing the line as well.
    Ignore float32 roundoff in the length of a rotated unit axis.
    """
    return (
        lines is not None
        and np.linalg.norm(lines.measure[:, 0]) > 1.0 + 1e-4
        and bool(np.any(lines.weight))
    )


def _use_line_settings(lines: Lines) -> bool:
    """For obstacle-free jobs, tune only a line whose pace the solver can choose.

    Keep the usual settings for blends, TCP speed limits and the extra
    start on an enlarged robot. Obstacle jobs use a separate kernel.
    """
    return (
        bool(np.any(lines.weight))
        and lines.speed_limit >= UNLIMITED
        and (lines.zone_radius is None or not np.any(lines.zone_radius))
        and not _needs_eased_start(lines)
    )


def _eased_start(problem: Problem) -> np.ndarray:
    """Try a quintic time curve with zero slope and curvature at both ends.

    Only resample the free joints inside the line. All targets, priors and
    limits stay on their original frames for both solves.
    """
    lines = problem.lines
    seed = problem.q_init.copy()
    starts = np.flatnonzero(lines.from_start) - 1
    ends = np.flatnonzero(lines.to_end)
    for first, last in zip(starts, ends, strict=True):
        span = slice(first, last + 1)
        t = np.linspace(0.0, 1.0, last - first + 1)
        eased = t**3 * (10.0 - 15.0 * t + 6.0 * t**2)
        free = np.all(problem.prior_weight[first + 1:last] == JOB_WEIGHT, axis=0)
        for col in np.flatnonzero(free):
            seed[span, col] = np.interp(eased, t, problem.q_init[span, col])
    return seed


class Optimizer:
    """A handle to the shared trajectory solve for one padded job shape."""

    def __init__(self, size: int, shape: tuple[int, int] | None = None,
                 verbose: bool = False) -> None:
        self.size = size
        #: Capsules and obstacles, padded, or None for a kernel that keeps
        #: clear of nothing.
        self.shape = shape
        #: jaxls's own log of every iteration, for diagnosing a solve. Read when
        #: the kernel is traced.
        self.verbose = verbose
        self._fn = None

    def _kernel(self):
        if self._fn is not None:
            return self._fn
        from .. import runtime

        stack = runtime.load_solver_stack()
        if stack is None:
            raise SolverError(runtime.solver_error() or "JAX stack unavailable")
        jax, jnp, jdc, jaxlie, jaxls, pk = (
            stack["jax"], stack["jnp"], stack["jdc"], stack["jaxlie"],
            stack["jaxls"], stack["pyroki"],
        )
        speed_cost, acceleration_cost = _limit_costs(jaxls)
        collision_cost = _collision_cost(jaxls)
        aim_cost, step_cost, corner_cost = _line_costs(jaxls, jaxlie)
        verbose = self.verbose
        # Share the function across rigs so a compiled program can run on
        # another robot of the same structure and padded size.
        key = (verbose, speed_cost, acceleration_cost, collision_cost,
               aim_cost, step_cost, corner_cost)
        if key in _kernels:
            self._fn = _kernels[key]
            return self._fn

        @jdc.jit
        def solve(robot, seeds, targets, position_weight, orientation_weight,
                  prior, prior_weight, speed_limit, acceleration_limit, dt, link_index,
                  collision, saturation, most, lines):
            frames = seeds.shape[1]
            joint = robot.joint_var_cls
            ids = np.arange(frames)
            a, j = ids[2:-2], ids[3:-3]
            # A leading axis of one: the robot is shared by every frame's cost.
            batched = jax.tree.map(lambda x: x[None] if hasattr(x, "shape") else x, robot)
            root = lines["root"]
            # Every limit is a cost, not a constraint: see the module's docstring.
            costs = [
                pk.costs.limit_cost(batched, joint(ids), RANGE_WEIGHT),
                speed_cost(
                    joint(ids[1:]), joint(ids[:-1]), dt, speed_limit[None], LIMIT_WEIGHT
                ),
                acceleration_cost(
                    joint(ids[:-2]), joint(ids[1:-1]), joint(ids[2:]), dt,
                    acceleration_limit[None], LIMIT_WEIGHT,
                ),
                pk.costs.five_point_acceleration_cost(
                    joint(a), joint(a + 2), joint(a + 1), joint(a - 1), joint(a - 2), dt,
                    ACCELERATION_SMOOTHING,
                ),
                pk.costs.five_point_jerk_cost(
                    joint(j + 3), joint(j + 2), joint(j + 1), joint(j - 1), joint(j - 2),
                    joint(j - 3), dt, JERK_SMOOTHING,
                ),
                pk.costs.rest_cost(joint(ids), prior, prior_weight),
                # The tool at its target; inside a linear move, on the line at
                # its own place along it. One cost, so one forward kinematics a frame.
                aim_cost(
                    batched, joint(ids), targets, lines["start"], lines["end"],
                    lines["correction"][None], link_index[None], lines["weight"],
                    position_weight + lines["weight"] * POSITION_WEIGHT,
                    orientation_weight + lines["weight"] * ORIENTATION_WEIGHT,
                    lines["zone_centre"], lines["zone_radius"],
                    lines["zone_weight"] * POSITION_WEIGHT, lines["measure"][None],
                    lines["gate_centre"], lines["gate_radius"],
                ),
                step_cost(
                    batched, joint(ids[1:]), joint(ids[:-1]), lines["start"][:-1],
                    lines["end"][:-1], lines["start"][1:], lines["end"][1:],
                    lines["correction"][None], link_index[None], lines["from_start"][1:],
                    lines["to_end"][1:], lines["measure"][None], dt, lines["speed_limit"],
                    lines["pace"][1:],
                    lines["step"][1:] * ORDER_WEIGHT, lines["step"][1:] * LIMIT_WEIGHT,
                    lines["keep"][1:], (lines["keep"][1:] > 0.0) * KEEP_WEIGHT,
                    lines["gate_centre"][:-1], lines["gate_radius"][:-1],
                    lines["gate_centre"][1:], lines["gate_radius"][1:],
                    None if root is None else root[:-1],
                    None if root is None else root[1:],
                ),
                # On every frame with one either side, weighing nothing off
                # the frames by a line's ends.
                corner_cost(
                    batched, joint(lines["corner_rows"] - 1), joint(lines["corner_rows"]),
                    joint(lines["corner_rows"] + 1), lines["correction"][None],
                    link_index[None], lines["measure"][None], dt,
                    lines["corner_weight"],
                    None if root is None else root[:-2],
                    None if root is None else root[1:-1],
                    None if root is None else root[2:],
                ),
            ]
            variables = [joint(ids)]

            def problem_at(level):
                """The problem with the collision cost levelling off past ``level``."""
                every = list(costs)
                if collision is not None:
                    # Per frame: the capsules and the robot's placement are shared.
                    shared = {key: collision[key][None] for key in _SHARED}
                    shared["saturation"] = level[None]
                    own = {key: collision[key] for key in _PER_FRAME}
                    every.append(collision_cost(batched, joint(ids), shared, own))
                return jaxls.LeastSquaresProblem(costs=every, variables=variables).analyze()

            # Every pass of every start is judged at the saturation each ends
            # on, :data:`SATURATION`: the cost the result is chosen by.
            final = problem_at(saturation[0, -1])

            def values_at(q):
                return jaxls.VarValues.make([joint(ids).with_value(q)])

            def cost_at(q):
                return jnp.sum(final.compute_residual_vector(values_at(q)) ** 2)

            def run(start_with):
                """One start: a pass at each saturation of its ``row`` in turn,
                each from where the last stopped, while the last stopped
                short, up to ``most``. Each is kept where it lowers the cost.
                See the module's docstring."""
                row, most, seed = start_with

                def again(state):
                    _, _, solves, gained, settled, _ = state
                    return (solves == 0) | ((solves < most) & gained & ~settled)

                def once(state):
                    return one_pass(state, row)

                begun = cost_at(seed)
                passes = row.shape[0]
                q, cost, solves, _, _, why = jax.lax.while_loop(
                    again,
                    once,
                    (
                        seed, begun, jnp.array(0), jnp.array(True), jnp.array(False),
                        (
                            jnp.full(passes, jnp.nan),
                            jnp.zeros((passes, 3), dtype=bool),
                            jnp.zeros(passes, dtype=jnp.int32),
                        ),
                    ),
                )
                return q, cost, (begun, solves, *why)

            # Dynamic values keep the same compiled solve when a move changes
            # from Joint to Linear. Detours and constrained lines retain the
            # original settings and restart schedule.
            trust = jaxls.TrustRegionConfig()
            termination = jaxls.TerminationConfig(max_iterations=MAX_ITERATIONS)
            if collision is None:
                paced = lines["free_pace"]
                trust = replace(
                    trust, lambda_initial=jnp.where(paced, LINE_DAMPING, trust.lambda_initial)
                )
                termination = replace(
                    termination,
                    cost_tolerance=jnp.where(
                        paced, LINE_COST_TOLERANCE, termination.cost_tolerance
                    ),
                )

            def one_pass(state, row):
                q, cost, solves, _, _, why = state
                problem = problem_at(row[solves])
                solution, summary = problem.solve(
                    initial_vals=values_at(q),
                    linear_solver=jaxls.ConjugateGradientConfig(tolerance_max=STEP_TOLERANCE),
                    trust_region=trust,
                    termination=termination,
                    verbose=verbose,
                    return_summary=True,
                )
                found = solution[joint(ids)]
                # The cost where it ended, not jaxls's history of it, which
                # holds the steps it proposed and threw away too.
                reached = cost_at(found)
                cost_ended, gradient_ended, _ = summary.termination_criteria
                better = reached < cost
                why = (
                    why[0].at[solves].set(reached),
                    why[1].at[solves].set(summary.termination_criteria),
                    why[2].at[solves].set(summary.iterations),
                )
                return (
                    jnp.where(better, found, q),
                    jnp.minimum(reached, cost),
                    solves + 1,
                    reached < cost * (1.0 - RESTART_GAIN),
                    # Settled at a saturation of the schedule is settled on a
                    # problem that isn't the one judged: the start goes on.
                    (cost_ended | gradient_ended) & (row[solves] == row[-1]),
                    why,
                )

            # Each start in turn, from the job as it plays; the cheaper kept.
            found, reached, why = jax.lax.map(run, (saturation, most, seeds))
            best = jnp.argmin(jnp.where(jnp.isfinite(reached), reached, jnp.inf))
            kept = found[best]
            clear = None
            if collision is not None:
                # Each pair's clearance on each frame, as taught and as solved:
                # what :func:`conceded` reads.
                apart = {key: collision[key] for key in ("link", "a", "b", "radius", "kind")}
                where = {key: collision[key] for key in ("placement", "rotation", "centre", "size")}

                def measure(q):
                    return jax.vmap(lambda at, own: pair_clearance(robot, at, apart, own))(
                        q, where
                    )

                clear = (measure(seeds[0]), measure(kept))
            # The kept start's iterations: the other's went into nothing kept.
            return kept, jnp.sum(why[4][best]), (best, reached, *why), clear

        self._fn = _kernels[key] = (solve, jnp, jaxlie)
        return self._fn

    def ready(self, robot, problem=None) -> bool:
        """Whether the shared solve has run for this structure and size."""
        return self._signature(robot, problem) in _traced

    def _signature(self, robot, problem):
        """What the kernel is traced for: itself, the robot's structure --
        joints, links and every other static field, as JAX compares them -- and
        the padded length and obstacles."""
        from .. import runtime

        solve = self._kernel()[0]
        lines = problem.lines if problem is not None else None
        sampled = lines is not None and lines.root is not None
        return (solve, runtime.load_solver_stack()["jax"].tree.structure(robot),
                self.size, self.shape, sampled, _needs_eased_start(lines))

    def dispatch(self, robot, problem: Problem) -> Pending:
        """Start solving ``problem``, padded, and return without waiting for it.

        The first call compiles, which does wait: seconds, or longer on a slow
        machine with nothing in the compile cache.
        """
        padded, own = at_rest(problem)
        if padded.frames != self.size:
            raise SolverError(f"a {padded.frames}-frame problem for a {self.size}-frame kernel")
        if (padded.collision.shape if padded.collision is not None else None) != self.shape:
            raise SolverError("the capsules or obstacles don't match this kernel")
        solve, jnp, jaxlie = self._kernel()
        targets = np.asarray(
            jaxlie.SE3.from_matrix(jnp.asarray(padded.targets, dtype=jnp.float32)).wxyz_xyz
        )
        levels, most = saturations(padded.collision is not None)
        lines = padded.lines
        seeds = [padded.q_init] * len(levels)
        if _needs_eased_start(lines):
            # Compare at the original weights, with the ordinary clearance
            # schedule. Keep the existing starts, including the obstacle sweep.
            seeds.append(_eased_start(padded))
            levels = np.concatenate([levels, levels[:1]])
            most = np.append(most, most[0])
        line_poses = {
            key: np.asarray(
                jaxlie.SE3.from_matrix(jnp.asarray(value, dtype=jnp.float32)).wxyz_xyz
            )
            for key, value in (
                ("start", lines.start), ("end", lines.end), ("correction", lines.correction),
            )
        }
        line_arrays = {
            **{key: jnp.asarray(value, dtype=jnp.float32) for key, value in line_poses.items()},
            "free_pace": jnp.asarray(_use_line_settings(lines)),
            "weight": jnp.asarray(lines.weight, dtype=jnp.float32),
            "step": jnp.asarray(lines.step, dtype=jnp.float32),
            "from_start": jnp.asarray(lines.from_start, dtype=jnp.float32),
            "to_end": jnp.asarray(lines.to_end, dtype=jnp.float32),
            "pace": jnp.asarray(lines.pace, dtype=jnp.float32),
            "measure": jnp.asarray(lines.measure, dtype=jnp.float32),
            # Padding held the two outside poses. Trim the extra sample on
            # each side to align Root and the padded joint rows.
            "root": (None if lines.root is None
                     else jnp.asarray(lines.root[1:-1], dtype=jnp.float32)),
            "zone_centre": jnp.asarray(lines.zone_centre, dtype=jnp.float32),
            "zone_radius": jnp.asarray(lines.zone_radius, dtype=jnp.float32),
            "zone_weight": jnp.asarray(lines.zone_weight, dtype=jnp.float32),
            "gate_centre": jnp.asarray(lines.gate_centre, dtype=jnp.float32),
            "gate_radius": jnp.asarray(lines.gate_radius, dtype=jnp.float32),
            "keep": jnp.asarray(lines.keep, dtype=jnp.float32),
            **_corner_rows(jnp, lines.corner),
            "speed_limit": jnp.asarray(
                lines.speed_limit * (1.0 - LIMIT_MARGIN), dtype=jnp.float32
            ),
        }
        q, iterations, why, clear = solve(
            robot,
            jnp.asarray(np.stack(seeds), dtype=jnp.float32),
            jnp.asarray(targets, dtype=jnp.float32),
            jnp.asarray(padded.position_weight * POSITION_WEIGHT, dtype=jnp.float32),
            jnp.asarray(padded.orientation_weight * ORIENTATION_WEIGHT, dtype=jnp.float32),
            jnp.asarray(padded.prior, dtype=jnp.float32),
            jnp.asarray(padded.prior_weight, dtype=jnp.float32),
            jnp.asarray(padded.speed_limit * (1.0 - LIMIT_MARGIN), dtype=jnp.float32),
            jnp.asarray(padded.acceleration_limit * (1.0 - LIMIT_MARGIN), dtype=jnp.float32),
            jnp.asarray(padded.dt, dtype=jnp.float32),
            jnp.asarray(padded.link_index, dtype=jnp.int32),
            _collision_arrays(jnp, padded.collision),
            jnp.asarray(levels, dtype=jnp.float32),
            jnp.asarray(most, dtype=jnp.int32),
            line_arrays,
        )
        _traced.add(self._signature(robot, problem))
        count = None
        if problem.collision is not None:
            count = (len(problem.collision.link), len(problem.collision.kind))
        return Pending(
            q=q, iterations=iterations, own=own, why=why, saturation=levels,
            clear=clear, count=count,
        )


def hinge(jnp, over, band: float):
    """``over`` where it is positive, nothing where it isn't, the corner rounded over ``band``.

    A plain hinge's slope jumps from nothing to one at zero. jaxls steps by
    the slope where it stands, so a step that takes a frame across the corner
    costs what the step never saw coming, and is thrown away. Rounded, the
    slope rises from nothing to one across ``band``: a parabola up to it, then
    the line, half a band lower.
    """
    inside = jnp.clip(over, 0.0, band)
    return jnp.where(over < band, inside * inside / (2.0 * band), over - band / 2.0)


def speed_over(vals, var, previous, dt, limit, weight):
    """How far past its limit each joint's speed is, as a fraction of the limit.

    From the frame before, as the Motion Check measures a speed, so what is
    kept within here is what the check passes. Its corner is rounded over
    :data:`LIMIT_BAND`.
    """
    from jax import numpy as jnp

    speed = jnp.abs(vals[var] - vals[previous]) / dt
    return (hinge(jnp, speed / limit - 1.0, LIMIT_BAND) * weight).flatten()


def sphere_hold(jnp, offset, radius):
    """How much a line holds a tool ``offset`` from the waypoint a move blends
    past by ``radius``, in the rig's frame: 1 outside the sphere, 0 inside it,
    eased between over :data:`ZONE_BAND` of the radius inside it; 1 for no
    sphere, a radius of 0."""
    distance = jnp.sqrt(jnp.sum(offset * offset) + 1e-12)
    edge = jnp.maximum(radius * ZONE_BAND, 1e-9)
    t = jnp.clip((distance - radius + edge) / edge, 0.0, 1.0)
    return jnp.where(radius > 0.0, t * t * (3.0 - 2.0 * t), 1.0)


def blend_progress(place, length, holds, radii):
    """How much further along a line of ``length`` metres a tool at ``place``
    along it has got than ``place`` says, in metres: inside the sphere it blends
    out of at its start, as far as that sphere's edge, ``radii[0]`` along, and
    inside the one it blends into at its end, that one's, ``radii[1]`` short of
    the end. ``holds`` says how far outside each sphere the tool is, as
    :func:`sphere_hold` does: anywhere under 1 is inside, the band where the
    line's hold fades in included, as the Motion Check counts a blend. Weighted
    by the hold instead, a step forward through that band would count as one
    back.

    Added to ``place * length``, and nothing, value or slope, outside both
    spheres."""
    from jax import numpy as jnp

    gone = place * length
    return jnp.where(
        holds[0] < 1.0, radii[0] - gone,
        jnp.where(holds[1] < 1.0, length - radii[1] - gone, 0.0),
    )


def blend_floors(jnp, speed, keep, weight, holds):
    """How far under each blend's ``keep`` the tool's ``speed`` is, as a share of
    it, rounded over :data:`LIMIT_BAND`: for the blends at a move's start and
    end, each only as far inside its own sphere as ``holds`` says it is."""
    return [
        hinge(jnp, (keep[k] - speed) / jnp.maximum(keep[k], 1e-6), LIMIT_BAND)
        * weight[k] * (1.0 - holds[k])
        for k in range(2)
    ]


def acceleration_over(vals, before, now, after, dt, limit, weight):
    """How far past its limit each joint's acceleration is, as a fraction of the limit.

    From the frames either side, as the Motion Check measures one. PyRoki's own
    residual reaches two frames each way, and a path within it can still fail
    the check. Its corner is rounded over :data:`LIMIT_BAND`.
    """
    from jax import numpy as jnp

    acceleration = jnp.abs(vals[before] - 2.0 * vals[now] + vals[after]) / dt**2
    return (hinge(jnp, acceleration / limit - 1.0, LIMIT_BAND) * weight).flatten()


#: Collision arrays every frame shares, and those with a value per frame.
_SHARED = ("link", "a", "b", "radius", "capsule_mask", "kind", "obstacle_mask")
_PER_FRAME = ("placement", "rotation", "centre", "size", "weight", "aim")


def _collision_arrays(jnp, collision: Collision | None) -> dict | None:
    """``collision`` padded to its kernel's shape, as the arrays the cost reads."""
    if collision is None:
        return None
    capsules, obstacles = collision.shape
    count, kinds = len(collision.link), len(collision.kind)

    def pad(array, size, axis=0):
        widths = [(0, 0)] * array.ndim
        widths[axis] = (0, size - array.shape[axis])
        return np.pad(array, widths)

    frame = np.asarray(collision.frame, dtype=float)
    floats = {
        "a": pad(np.asarray(collision.a, dtype=float), capsules),
        "b": pad(np.asarray(collision.b, dtype=float), capsules),
        "radius": pad(np.asarray(collision.radius, dtype=float), capsules),
        "capsule_mask": pad(np.ones(count), capsules),
        "placement": np.asarray(collision.placement, dtype=float),
        "obstacle_mask": pad(np.ones(kinds), obstacles),
        "aim": pad(pad(asked(collision), capsules, axis=1), obstacles, axis=2),
        "rotation": pad(frame[..., :3, :3], obstacles, axis=1),
        "centre": pad(frame[..., :3, 3], obstacles, axis=1),
        "size": pad(np.asarray(collision.size, dtype=float), obstacles, axis=1),
        "weight": np.asarray(collision.weight, dtype=float) * COLLISION_WEIGHT,
    }
    arrays = {key: jnp.asarray(value, dtype=jnp.float32) for key, value in floats.items()}
    arrays["link"] = jnp.asarray(pad(np.asarray(collision.link), capsules), dtype=jnp.int32)
    arrays["kind"] = jnp.asarray(pad(np.asarray(collision.kind), obstacles), dtype=jnp.int32)
    return arrays


def signed_distance(jnp, points, kind, rotation, centre, size):
    """Signed distance from ``points`` to obstacles, broadcast together: negative inside.

    Exact for each shape, as ``rig/collision.py`` measures it, and smooth
    enough to take a gradient of anywhere: no square root of zero.
    """
    local = jnp.einsum("...i,...ij->...j", points - centre, rotation)
    q = jnp.abs(local) - size
    box = _norm(jnp, jnp.maximum(q, 0.0)) + jnp.minimum(jnp.max(q, axis=-1), 0.0)
    sphere = _norm(jnp, local) - size[..., 0]
    floor = local[..., 2]
    return jnp.where(kind == 0, box, jnp.where(kind == 1, sphere, floor))


def _norm(jnp, vector):
    return jnp.sqrt(jnp.sum(vector * vector, axis=-1) + 1e-12)


def segment_clearance(jax, jnp, a, b, kind, rotation, centre, size):
    """Signed distance from each segment ``a``-``b`` to each obstacle.

    ``a`` and ``b`` are (C, 3); the obstacles' arrays have O leading. Returns
    (C, O). Every shape's distance is convex along a line, so a golden-section
    search finds where along the segment it is least, and the distance is
    taken there. Where that is comes of comparisons, which carry no gradient,
    and none is wanted: the closest point moving with the segment is a
    second-order change, so the gradient is the distance's own at that point.
    The search reads the segment with its gradient stopped all the same, which
    spares the solver differentiating every step of it.
    """
    a, b = a[:, None, :], b[:, None, :]
    kind, rotation, centre, size = kind[None], rotation[None], centre[None], size[None]
    fixed_a, fixed_b = jax.lax.stop_gradient(a), jax.lax.stop_gradient(b)

    def at(t, start, end):
        return signed_distance(
            jnp, start + t[..., None] * (end - start), kind, rotation, centre, size
        )

    ratio = (5.0**0.5 - 1.0) / 2.0
    shape = jnp.broadcast_shapes(a.shape[:-1], kind.shape)
    low, high = jnp.zeros(shape), jnp.ones(shape)
    left, right = high - ratio * (high - low), low + ratio * (high - low)

    def step(_, state):
        low, high, left, right, f_left, f_right = state
        # The least is left of `right` where f_left is the lower, else right of `left`.
        lower = f_left < f_right
        low = jnp.where(lower, low, left)
        high = jnp.where(lower, right, high)
        kept, f_kept = jnp.where(lower, left, right), jnp.where(lower, f_left, f_right)
        new = jnp.where(lower, high - ratio * (high - low), low + ratio * (high - low))
        f_new = at(new, fixed_a, fixed_b)
        left, f_left = jnp.where(lower, new, kept), jnp.where(lower, f_new, f_kept)
        right, f_right = jnp.where(lower, kept, new), jnp.where(lower, f_kept, f_new)
        return low, high, left, right, f_left, f_right

    state = (low, high, left, right, at(left, fixed_a, fixed_b), at(right, fixed_a, fixed_b))
    _, _, left, right, f_left, f_right = jax.lax.fori_loop(0, SEARCH_STEPS, step, state)
    # Where the least is at an end, the search closes in on it as on any other
    # point: within 0.618 ** 25 of the segment's length, 6 µm on a metre.
    return at(jnp.where(f_left < f_right, left, right), a, b)


def pair_clearance(robot, q, shared, own):
    """How far each capsule is from each obstacle on one frame, at ``q``: (C, O), negative in."""
    import jax
    import jaxlie
    from jax import numpy as jnp

    poses = jaxlie.SE3(robot.forward_kinematics(q)[shared["link"]])
    placement = own["placement"]

    def world(points):
        return poses.apply(points) @ placement[:3, :3].T + placement[:3, 3]

    distance = segment_clearance(
        jax, jnp, world(shared["a"]), world(shared["b"]), shared["kind"],
        own["rotation"], own["centre"], own["size"],
    )
    return distance - shared["radius"][:, None]


def clearance_short(vals, robot, var, shared, own):
    """How much closer than it should be each capsule is to each obstacle, weighted.

    Zero where it keeps its ``aim`` away, which is per frame and per pair
    (:func:`asked`): the robot is free to go anywhere else.
    """
    from jax import numpy as jnp

    clearance = pair_clearance(robot, vals[var], shared, own)
    short = hinge(jnp, own["aim"] - clearance, CLEARANCE_BAND)
    # The same as the depth, near the surface; its logarithm, deep in.
    level = shared["saturation"]
    short = level * jnp.log1p(short / level)
    mask = shared["capsule_mask"][:, None] * shared["obstacle_mask"][None, :]
    return (short * mask * own["weight"]).flatten()


_costs: dict = {}


def _limit_costs(jaxls):
    """The two limit costs, made once: jaxls orders a problem's costs by their functions.

    Made again for another jaxls: a cost made by one module would be foreign to
    a problem built by the other. Disabling Kinema and enabling it again keeps
    the module it had, but nothing makes that a promise.
    """
    if _costs.get("jaxls") is not jaxls:
        _costs.clear()
        _costs["jaxls"] = jaxls
        _costs["speed"] = jaxls.Cost.factory(speed_over)
        _costs["acceleration"] = jaxls.Cost.factory(acceleration_over)
    return _costs["speed"], _costs["acceleration"]


def _collision_cost(jaxls):
    """The collision cost, made once per jaxls, as the limit costs are."""
    _limit_costs(jaxls)
    if "collision" not in _costs:
        _costs["collision"] = jaxls.Cost.factory(clearance_short)
    return _costs["collision"]


def _corner_rows(jnp, corner: np.ndarray) -> dict:
    """The frames the corner cost is on: every frame with one either side, as
    a fixed number of rows for the kernel, weighing nothing off a corner. Any
    frame can be one: a job of four-frame lines is corners throughout."""
    rows = np.arange(1, len(corner) - 1)
    weight = np.asarray(corner[rows], dtype=float)
    return {
        "corner_rows": jnp.asarray(rows, dtype=jnp.int32),
        "corner_weight": jnp.asarray(weight, dtype=jnp.float32),
    }


def _line_costs(jaxls, jaxlie):
    """The aim and line costs, made once per jaxls, as the limit costs are.

    On a frame inside a linear move, the tool's place along its line is read
    off where the tool is: its projection onto the line. The pose there is the
    one Generate Motion keys at that share of the way (``ops/waypoints._between``):
    on the straight line, turned the short way. Aimed at it, the tool is held to
    the line and to the turn its place calls for, and nothing holds the place
    itself, so the pace is free.

    A variable of its own for the place, aimed at with the joints, moved the
    tool along the line two ways, each held at the pose weight, and only the
    smoothing told them apart: on arm6 each iteration took three times as long,
    and a solve 9 times as many. Reading off the projection avoids that extra
    variable. The damping for free lines is set in Optimizer._kernel (#207).
    """
    _limit_costs(jaxls)
    if "aim" not in _costs:
        from jax import numpy as jnp

        def link_and_tool(robot, q, correction, link_index):
            link = jaxlie.SE3(robot.forward_kinematics(q)[..., link_index, :])
            return link, link @ jaxlie.SE3(correction).inverse()

        def placed(tool, start, end):
            """The tool's place along the line, 0 to 1 between its ends and not held
            to them, and the line's pose there.

            The pose is at the place held to the ends: past one, the tool is
            aimed back at it. Aimed at the line beyond it, a tool past an end
            costs nothing, and where the move after the line hasn't the frames,
            it runs on past the end and comes back."""
            first, last = jaxlie.SE3(start), jaxlie.SE3(end)
            a, segment = first.translation(), last.translation() - first.translation()
            squared = jnp.dot(segment, segment)
            place = jnp.dot(tool.translation() - a, segment) / jnp.maximum(squared, 1e-12)
            share = jnp.clip(place, 0.0, 1.0)
            turn = (first.rotation().inverse() @ last.rotation()).log()
            rotation = first.rotation() @ jaxlie.SO3.exp(turn * share)
            return place, jaxlie.SE3.from_rotation_and_translation(rotation, a + share * segment)

        def held(tool, centre, radius, measure):
            """:func:`sphere_hold` for the tool."""
            return sphere_hold(jnp, measure @ (tool.translation() - centre), radius)

        def line_hold(tool, centres, radii, measure):
            """How much a line holds the tool: 1 outside the spheres at its start
            and end, 0 inside either."""
            return held(tool, centres[0], radii[0], measure) * held(
                tool, centres[1], radii[1], measure
            )

        def aimed(vals, robot, joint_var, fixed, start, end, correction, link_index,
                  on_line, pos_weight, ori_weight, centre, radius, zone_weight, measure,
                  gate_centre, gate_radius):
            """PyRoki's pose residual, aimed at ``fixed`` or, ``on_line``, at the
            line's pose at the tool's place along it, but not where it is within a
            sphere the line blends into; and, on a waypoint's frame where a motion
            blends past it, how far outside the blend's ``radius`` of ``centre``
            the tool is, in the rig's frame, rounded over :data:`ZONE_BAND` of it
            inside it."""
            link, tool = link_and_tool(robot, vals[joint_var], correction, link_index)
            _, there = placed(tool, start, end)
            along_line = (there @ jaxlie.SE3(correction)).wxyz_xyz
            target = jaxlie.SE3(jnp.where(on_line > 0.0, along_line, fixed))
            residual = (link.inverse() @ target).log()
            gate = line_hold(tool, gate_centre, gate_radius, measure)
            gate = jnp.where(on_line > 0.0, gate, 1.0)
            pos_weight, ori_weight = pos_weight * gate, ori_weight * gate
            offset = measure @ (tool.translation() - centre)
            distance = jnp.sqrt(jnp.sum(offset * offset) + 1e-12)
            scale = jnp.maximum(radius, 1e-6)
            inside = (distance - radius) / scale + ZONE_BAND
            outside = hinge(jnp, inside, ZONE_BAND) * scale * zone_weight
            return jnp.concatenate(
                [residual[..., :3] * pos_weight, residual[..., 3:] * ori_weight, outside[None]]
            ).flatten()

        def stepped(vals, robot, var, previous, start_before, end_before, start, end,
                    correction, link_index, from_start, to_end, measure, dt, limit, pace,
                    order_weight, speed_weight, keep, keep_weight,
                    gate_centre_before, gate_radius_before, gate_centre, gate_radius,
                    root_before, root_now):
            """A step along a line, from the frame before: how far it goes back,
            rounded over :data:`ORDER_BAND`, and how far past the TCP limit its
            speed is, rounded over :data:`LIMIT_BAND`. A line's ends are 0 and 1
            on its first and last steps, whatever the frame two lines share says.
            Within a sphere it blends into, the tool has got as far along as the
            sphere's edge, as the Motion Check counts it: going about inside it
            goes nowhere back, but leaving it backwards does. And how far under
            that sphere's ``keep`` its speed is counts, as a share of it: each
            blend its own floor, so one at either end of a move keeps its own.

            Going back is measured as the Motion Check measures it, in distance
            from the line's start, which on an object that moves can shrink
            while the share of the line grows; as a share of the line's length
            now, as a place is. The excess speed is a share of the limit, or of
            the line's mean speed where that is the higher: a limit the frames
            can't keep to is kept to as nearly as the waypoints allow.

            The speed is the tool's own step, in the rig's frame, as the Motion
            Check measures it: on an object that moves, the line carries the
            tool as well as the tool going along it."""
            _, tool_before = link_and_tool(robot, vals[previous], correction, link_index)
            _, tool_now = link_and_tool(robot, vals[var], correction, link_index)
            def rig_length(start, end):
                """The line's length in the rig's frame, as the Motion Check reads
                it: a Root scaled more one way than another changes it."""
                a, b = jaxlie.SE3(start).translation(), jaxlie.SE3(end).translation()
                segment = measure @ (b - a)
                return jnp.sqrt(jnp.sum(segment * segment) + 1e-12)

            # A share of the line is the same in either frame; its length isn't.
            place_before = placed(tool_before, start_before, end_before)[0]
            place_now = placed(tool_now, start, end)[0]
            length_before = rig_length(start_before, end_before)
            length = rig_length(start, end)
            holds = [held(tool_now, gate_centre[k], gate_radius[k], measure) for k in range(2)]
            holds_before = [
                held(tool_before, gate_centre_before[k], gate_radius_before[k], measure)
                for k in range(2)
            ]

            before = place_before * (1.0 - from_start) * length_before
            now = (place_now * (1.0 - to_end) + to_end) * length
            # A step touching either sphere uses edge progress throughout
            # the fade. Only the pose and speed floor use fractional weights.
            outside = (holds[0] == 1.0) & (holds[1] == 1.0)
            outside_before = (holds_before[0] == 1.0) & (holds_before[1] == 1.0)
            plain = outside & outside_before
            back = hinge(jnp, (before - now) / length, ORDER_BAND) * order_weight
            back = jnp.where(plain, back, 0.0)
            # Where a sphere holds either end of the step, going back is
            # measured from its edge. A residual of its own, nothing where no
            # sphere is: folded into the one above, it moved what jobs without
            # blends solve to.
            edge_before = before + (1.0 - from_start) * blend_progress(
                place_before, length_before, holds_before, gate_radius_before
            )
            edge_now = now + (1.0 - to_end) * blend_progress(
                place_now, length, holds, gate_radius
            )
            back_edge = hinge(jnp, (edge_before - edge_now) / length, ORDER_BAND) * order_weight
            back_edge = jnp.where(plain, 0.0, back_edge)
            if root_now is None:
                moved = measure @ (tool_now.translation() - tool_before.translation())
            else:
                moved = (in_rig(root_now, tool_now.translation())
                         - in_rig(root_before, tool_before.translation()))
            # Not jnp.linalg.norm: its gradient at a standstill is NaN.
            speed = jnp.sqrt(jnp.sum(moved * moved) + 1e-12) / dt
            over = hinge(jnp, (speed - limit) / jnp.maximum(limit, pace), LIMIT_BAND)
            over = over * speed_weight
            slow = blend_floors(jnp, speed, keep, keep_weight, holds)
            return jnp.stack([back, back_edge, over, *slow]).flatten()

        def in_rig(root, point):
            return root[:, :3] @ point + root[:, 3]

        def tool_acceleration(vals, robot, before, now, after, correction, link_index,
                              measure, dt, weight, root_before, root_now, root_after):
            """The tool's acceleration on a frame, from the frames either side, as
            the Motion Check measures it: the link's, carried to the tool, in the
            rig's frame."""

            def tool_at(var):
                return link_and_tool(robot, vals[var], correction, link_index)[1].translation()

            if root_now is None:
                change = measure @ (tool_at(before) - 2.0 * tool_at(now) + tool_at(after))
            else:
                change = (in_rig(root_before, tool_at(before))
                          - 2.0 * in_rig(root_now, tool_at(now))
                          + in_rig(root_after, tool_at(after)))
            return (change / dt**2 * weight).flatten()

        _costs["aim"] = jaxls.Cost.factory(aimed)
        _costs["step"] = jaxls.Cost.factory(stepped)
        _costs["corner"] = jaxls.Cost.factory(tool_acceleration)
    return _costs["aim"], _costs["step"], _costs["corner"]


# --------------------------------------------------------------------------
# the kernels kept
# --------------------------------------------------------------------------
#: Only the latest wrapper is kept. This does not limit the compiled programs
#: JAX caches on the shared function for different robot and job shapes.
_optimizers: dict = {}

#: The jitted trajectory solve every :class:`Optimizer` shares, by its verbosity
#: and the cost factories it was made from. A function of its own per optimizer
#: was new to JAX each time, so each rig -- each rebuild of one -- traced and
#: lowered the whole kernel again, and JAX kept every one of those traces.
_kernels: dict = {}
#: What the shared kernels have been traced for: see :meth:`Optimizer.ready`.
_traced: set = set()


def optimizer(identity, link: str, frames: int,
              shape: tuple[int, int] | None = None) -> Optimizer:
    """The optimizer for a job of ``frames`` frames on this rig's model, made if needed.

    ``shape`` is the capsules and obstacles it keeps clear between, padded
    (:attr:`Collision.shape`), or None for none.
    """
    size = bucket(frames + 2 * REST_FRAMES)
    key = (identity, str(link), size, shape)
    if key not in _optimizers:
        _optimizers.clear()
        _optimizers[key] = Optimizer(size, shape)
    return _optimizers[key]


def forget(identity=None, *, keep_shared: bool = False) -> None:
    """Forget a rig's wrapper or all wrappers on file load and unregister.

    File loads keep the shared functions and their trace history. Unregistering
    also drops those references. JAX owns the compiled programs and can retain
    them after the wrappers and functions are gone.
    """
    if identity is None:
        _optimizers.clear()
        if not keep_shared:
            _kernels.clear()
            _traced.clear()
            _costs.clear()
        return
    for key in [key for key in _optimizers if key[0] == identity]:
        del _optimizers[key]
