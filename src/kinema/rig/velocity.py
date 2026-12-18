"""Joint speeds and accelerations against their limits: the part that needs no Blender.

A joint's speed at a frame is how far it moved since the frame before, times
the frame rate. Its acceleration is how much that speed changed since the
frame before that: the second difference over the last two frames, times the
frame rate squared. The values one and two frames back come from one of two
places:

* **The joint's own curve**, when it has one and nothing else is writing the
  channel. Exact at any frame, however the user got there: a jump, a scrub or
  an edit in the graph editor all read the same.
* **What was seen**, when live IK drives the joint. Nothing on disk says where
  the solver put it a frame ago, so :class:`History` remembers the last three
  frames each rig was seen at. Playback and stepping visit neighbouring
  frames, so the answer is there; after a jump it is not, and the speed or
  acceleration is unknown rather than guessed.

Jerk and effort limits are kept on the joints too, and listed, but not checked.
Effort needs the robot's masses and inertias, which a rig does not carry. Jerk
would be a third difference, and between frames it can pass a limit J only
where the acceleration jumps by more than J / fps within one frame -- so one of
those frames reads over J / (2 fps). For limits like the Franka Panda's, 15
rad/s² and 7500 rad/s³, that is ten times the acceleration limit at 24 fps,
which is flagged already.

A joint with neither -- no curve, no solver -- holds its value from frame to
frame. It is measured against what was seen when that is to hand, which
catches anything outside Kinema animating it during playback, and reads as
still otherwise.

A gap of a few frames is measured as an average, because playback that drops
frames to keep up still wants a warning. An average can only under-read the
fastest frame inside the gap, never over-read it, so it can miss a spike but
never invent one.

Everything Blender-shaped -- reading channels, the handler, the panel, the
viewport overlay -- lives in ``ops/velocity.py`` and ``ui/overlay.py``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

#: Largest gap, in frames, measured as an average rather than called unknown.
MAX_GAP = 3

#: Relative slack before a speed counts as over its limit. Pose channels are
#: float32, so a move keyed at exactly the limit reads back a hair either side.
TOLERANCE = 1e-4


#: What a :class:`Reading` measures, and the power of time in its unit.
SPEED = "speed"
ACCELERATION = "acceleration"
ORDERS = {SPEED: 1, ACCELERATION: 2}


@dataclass(frozen=True)
class Reading:
    """One joint's speed or acceleration at the current frame, against its limit."""

    joint: str
    #: Per second for a speed, per second squared for an acceleration; radians
    #: for a revolute joint, metres for a prismatic one.
    limit: float
    #: Same units. None when there is nothing to measure against.
    speed: float | None
    prismatic: bool = False
    #: :data:`SPEED` or :data:`ACCELERATION`. ``speed`` holds the value either way.
    kind: str = SPEED

    @property
    def ratio(self) -> float | None:
        """The value as a fraction of the limit: 1.5 is half as much again."""
        return None if self.speed is None else self.speed / self.limit

    @property
    def over(self) -> bool:
        return self.speed is not None and self.speed > self.limit * (1.0 + TOLERANCE)


def speed(now: float, before: float, frames: int, fps: float) -> float:
    """Average speed over ``frames`` frames, in units per second."""
    return abs(now - before) * fps / abs(frames)


#: A joint move keyed at both ends on an eased curve, stopping at each, is a
#: smoothstep: fastest halfway, at 1.5 times its average speed, and
#: accelerating hardest at its ends, 6 times its change over its duration
#: squared. A move that carries speed through an end, at no more than 1.5
#: times its average there (:func:`through_slope`), stays within both.
EASED_SPEED = 1.5
EASED_ACCELERATION = 6.0


def through_slope(before, here, after, natural: float | None = None) -> float:
    """How fast a joint keyed at ``here`` passes it, in units per frame: the
    slope Generate Motion gives the key, between ``before`` and ``after``.

    Each is a ``(frame, value)`` key, or None where there is none. Zero, a
    stop, where the joint turns back or holds on either side, or has no key on
    one. Otherwise ``natural``, the slope Blender's own handles give the key,
    held to as fast as the joint can go without either move it joins going
    faster or accelerating harder than the eased curve it is timed for:
    :data:`EASED_SPEED` times the slower move's average speed. That, where
    ``natural`` is None, and zero where it goes the other way.

    Keyed with handles a third of the way to each neighbour, a move whose ends
    carry between none and that much is a cubic that never turns back, at most
    :data:`EASED_SPEED` times its average speed and :data:`EASED_ACCELERATION`
    times its change over its duration squared, as a stop at each end is.
    """
    if before is None or after is None:
        return 0.0
    (x0, v0), (x1, v1), (x2, v2) = before, here, after
    if x1 <= x0 or x2 <= x1:
        return 0.0
    into, out = (v1 - v0) / (x1 - x0), (v2 - v1) / (x2 - x1)
    if into * out <= 0.0:
        return 0.0
    most = EASED_SPEED * min(abs(into), abs(out))
    if natural is None:
        return math.copysign(most, into)
    if natural * into <= 0.0:
        return 0.0
    return math.copysign(min(abs(natural), most), into)


def frames_to_move(changes, speeds, accelerations, fps: float) -> int:
    """The fewest whole frames a joint move making ``changes`` takes, eased as
    keys ease it, with no joint over its limit in ``speeds`` or
    ``accelerations`` (None where it has none). At least one. Timed for a stop
    at each end, which a move that carries speed through one doesn't exceed:
    see :data:`EASED_SPEED`."""
    seconds = 0.0
    for change, speed_limit, acceleration_limit in zip(
        changes, speeds, accelerations, strict=True
    ):
        change = abs(float(change))
        seconds = max(seconds, _seconds(
            EASED_SPEED * change, EASED_ACCELERATION * change, speed_limit, acceleration_limit
        ))
    return _whole_frames(seconds, fps)


def _seconds(speed, acceleration, speed_limit, acceleration_limit) -> float:
    """The fewest seconds a move taking ``speed`` and ``acceleration`` over one
    second takes within the limits: speed scales as 1/T, acceleration 1/T²."""
    seconds = 0.0
    if speed_limit:
        seconds = max(seconds, speed / speed_limit)
    if acceleration_limit:
        seconds = max(seconds, math.sqrt(acceleration / acceleration_limit))
    return seconds


def _whole_frames(seconds: float, fps: float) -> int:
    # Less a hair, so a move needing exactly a whole number of frames takes no more.
    return max(1, math.ceil(seconds * fps - 1e-9))


#: How many steps an eased joint move is followed in, for a joint whose value
#: isn't the one keyed: a mimic, through its drivers.
PATH_STEPS = 400


def frames_along(paths, speeds, accelerations, fps: float) -> tuple[int, list[int]]:
    """The fewest whole frames a joint move takes, eased as keys ease it, with
    no joint over its limit in ``speeds`` or ``accelerations`` (None where it
    has none); and which joints jump on the way, by index. At least one frame.

    Each of ``paths`` is None for a joint that doesn't move, or ``(start, end,
    follow, most)``: the keyed joint it follows goes from ``start`` to ``end``,
    ``follow(value)`` is where that puts this one -- None where it is the keyed
    joint -- and it moves at most ``most`` times as fast as the keyed one: its
    multipliers, all together. A followed joint is walked along the eased move
    in :data:`PATH_STEPS`, so one held at a limit part-way counts as fast as it
    goes before it stops, not by where it ends up.

    A step faster than ``most`` allows is a jump -- a turn read wrapped, or
    held to the other end of its range: no number of frames smooths it out, so
    it times nothing, and is returned.
    """
    u = (np.arange(PATH_STEPS) + 0.5) / PATH_STEPS
    eased_speed = 6.0 * u * (1.0 - u)  # The eased curve's slope ...
    eased_acceleration = np.abs(6.0 - 12.0 * u)  # ... and its bend, over one second.
    along = np.linspace(0.0, 1.0, PATH_STEPS + 1)
    along = along * along * (3.0 - 2.0 * along)
    seconds, jumped = 0.0, []
    for i, path in enumerate(paths):
        if path is None:
            continue
        start, end, follow, most = path
        change = float(end) - float(start)
        if follow is None:
            speed, bend = EASED_SPEED * abs(change), EASED_ACCELERATION * abs(change)
        else:
            keyed = start + change * along
            values = np.array([follow(float(v)) for v in keyed])
            steps, keyed_steps = np.diff(values), np.diff(keyed)
            # How fast this joint goes for each unit the keyed one does, step by
            # step. A step across a limit's corner goes slower; one across a
            # jump, a jump's worth in a step's time, far faster.
            rate = np.abs(steps) / np.where(keyed_steps == 0.0, np.inf, np.abs(keyed_steps))
            jump = rate > 2.0 * abs(most) + 1e-9
            if jump.any():
                jumped.append(i)
            rate = np.where(jump, 0.0, rate)
            speed = float(np.max(np.abs(rate) * abs(change) * eased_speed))
            bend = float(np.max(np.abs(rate) * abs(change) * eased_acceleration))
        seconds = max(seconds, _seconds(speed, bend, speeds[i], accelerations[i]))
    return _whole_frames(seconds, fps), jumped


def acceleration(points, fps: float) -> float:
    """How fast the speed is changing through three ``(frame, value)`` points, per s².

    The second derivative of the parabola through them. With evenly spaced
    frames that is the usual second difference, ``(q0 - 2 q1 + q2) fps²``; the
    general form keeps a dropped frame from reading as a spike, and does not
    care which order the points come in.
    """
    (t0, q0), (t1, q1), (t2, q2) = ((frame / fps, value) for frame, value in points)
    return abs(2.0 * (
        q0 / ((t0 - t1) * (t0 - t2))
        + q1 / ((t1 - t0) * (t1 - t2))
        + q2 / ((t2 - t0) * (t2 - t1))
    ))


def clamp(value: float, lower: float | None, upper: float | None) -> float:
    """``value`` inside the range, where there is one."""
    if lower is not None and value < lower:
        return lower
    if upper is not None and value > upper:
        return upper
    return value


class History:
    """The last three frames each rig was seen at, and its joint values there.

    Seeing a rig again at the frame it is already on refreshes that frame and
    keeps the ones before, so editing a pose on frame 11 is still measured
    against frames 10 and 9. Three, because an acceleration needs two frames
    besides the current one.
    """

    DEPTH = 3

    def __init__(self) -> None:
        #: key -> [(frame, values)], most recently seen first, frames distinct.
        self._seen: dict[object, list[tuple[int, dict[str, float]]]] = {}

    def observe(self, key, frame: int, values: dict[str, float]) -> None:
        records = [r for r in self._seen.get(key, []) if r[0] != frame]
        self._seen[key] = [(int(frame), dict(values)), *records][: self.DEPTH]

    def _around(self, key, frame: int) -> list[tuple[int, dict[str, float]]]:
        """Records other than ``frame``'s, within reach of it, nearest first."""
        near = [
            record for record in self._seen.get(key, [])
            if record[0] != frame and abs(frame - record[0]) <= MAX_GAP
        ]
        return sorted(near, key=lambda record: abs(frame - record[0]))

    def before(self, key, frame: int) -> tuple[int, dict[str, float]] | None:
        """A neighbouring frame this rig was seen at, and what it held there.

        The nearest record is taken, so after stepping back from 11 to 10 the
        answer is 11 -- the speed across that one frame -- rather than something
        older.
        """
        near = self._around(key, frame)
        return near[0] if near else None

    def two_before(self, key, frame: int) -> list[tuple[int, dict[str, float]]] | None:
        """The two nearest other frames this rig was seen at, for an acceleration."""
        near = self._around(key, frame)
        return near[:2] if len(near) >= 2 else None

    def forget(self, key=None) -> None:
        if key is None:
            self._seen.clear()
        else:
            self._seen.pop(key, None)


_PER_SECOND = {1: "/s", 2: "/s²", 3: "/s³"}


def _figure(value: float) -> str:
    """Three significant figures, but a whole number from 100 up: 1500, not 1.5e+03."""
    return f"{value:.0f}" if abs(value) >= 100.0 else f"{value:.3g}"


def format_rate(value: float | None, *, prismatic: bool, degrees: bool, order: int = 1) -> str:
    """A speed (``order`` 1), acceleration (2) or jerk (3) as the panel shows it.

    In the scene's rotation unit for a revolute joint, metres for a prismatic one.
    """
    if value is None:
        return "—"
    unit = _PER_SECOND[order]
    if prismatic:
        return f"{_figure(value)} m{unit}"
    if degrees:
        shown = math.degrees(value)
        return f"{shown:.0f}°{unit}" if shown >= 10.0 else f"{shown:.1f}°{unit}"
    return f"{value:.0f} rad{unit}" if value >= 100.0 else f"{value:.2f} rad{unit}"


def format_effort(value: float | None, *, prismatic: bool) -> str:
    """A torque in N·m for a revolute joint, a force in N for a prismatic one."""
    if value is None:
        return "—"
    return f"{_figure(value)} N" if prismatic else f"{_figure(value)} N·m"
