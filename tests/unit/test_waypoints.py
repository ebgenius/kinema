"""Span construction: the part of waypoints that needs no Blender."""

from __future__ import annotations

from dataclasses import dataclass

import pytest

from ..conftest import load_addon_module

waypoints = load_addon_module("rig.waypoints")


@dataclass
class Point:
    """Stands in for the property group, which needs bpy."""

    name: str
    frame: int
    move: str = waypoints.MOVE_JOINT


class TestOrdering:
    def test_the_timeline_decides_the_order(self):
        """Not the list index: dragging a key in the dope sheet reorders the job."""
        taught = [Point("drop", 60), Point("home", 1), Point("pick", 30)]
        assert [p.name for p in waypoints.ordered(taught)] == ["home", "pick", "drop"]

    def test_ties_keep_the_order_they_were_taught(self):
        """Stable sort, so nothing reshuffles for reasons the user cannot see."""
        taught = [Point("a", 5), Point("b", 5), Point("c", 5)]
        assert [p.name for p in waypoints.ordered(taught)] == ["a", "b", "c"]

    def test_frame_range_spans_first_to_last(self):
        taught = [Point("drop", 60), Point("home", 1), Point("pick", 30)]
        assert waypoints.frame_range(taught) == (1, 60)

    def test_frame_range_needs_a_waypoint(self):
        with pytest.raises(waypoints.WaypointError, match="no waypoints"):
            waypoints.frame_range([])


class TestSpans:
    def test_a_span_arrives_at_its_end_waypoint(self):
        """The move belongs to the waypoint being arrived at.

        MoveL(pick) says how to get *to* pick, which is how robot programs
        read, and it is why the first waypoint needs no move type.
        """
        taught = [
            Point("home", 1, waypoints.MOVE_JOINT),
            Point("approach", 20, waypoints.MOVE_JOINT),
            Point("pick", 40, waypoints.MOVE_LINEAR),
        ]
        got = waypoints.spans(taught)

        assert [(s.start.name, s.end.name, s.move) for s in got] == [
            ("home", "approach", waypoints.MOVE_JOINT),
            ("approach", "pick", waypoints.MOVE_LINEAR),
        ]

    def test_spans_carry_their_frames(self):
        taught = [Point("home", 1), Point("pick", 25)]
        span = waypoints.spans(taught)[0]
        assert (span.start_frame, span.end_frame, span.frames) == (1, 25, 24)

    def test_spans_come_out_in_time_order(self):
        taught = [Point("pick", 40), Point("home", 1), Point("approach", 20)]
        assert [s.end.name for s in waypoints.spans(taught)] == ["approach", "pick"]

    def test_one_waypoint_is_not_a_motion(self):
        with pytest.raises(waypoints.WaypointError, match="At least two"):
            waypoints.spans([Point("home", 1)])

    def test_no_waypoints_is_not_a_motion(self):
        with pytest.raises(waypoints.WaypointError, match="At least two"):
            waypoints.spans([])

    def test_two_waypoints_on_one_frame_are_refused(self):
        """Being in two places at once is a mistake, not something to guess at."""
        taught = [Point("home", 1), Point("pick", 20), Point("drop", 20)]
        with pytest.raises(waypoints.WaypointError, match="both on frame 20"):
            waypoints.spans(taught)

    def test_an_unknown_move_type_is_refused(self):
        taught = [Point("home", 1), Point("pick", 20, "TELEPORT")]
        with pytest.raises(waypoints.WaypointError, match="TELEPORT"):
            waypoints.spans(taught)


@dataclass
class Pose:
    """A waypoint as motions see it: a uid and a name."""

    uid: str
    name: str


@dataclass
class Move:
    """Stands in for a motion's property group."""

    name: str
    start: str
    end: str
    frame_start: int
    frame_end: int
    move: str = waypoints.MOVE_JOINT
    blend: float = 0.0
    stop: bool = False


POSES = [Pose("h", "home"), Pose("a", "approach"), Pose("p", "pick")]


def _laid(motions):
    return [
        (s.label, s.start.name, s.end.name, s.start_frame, s.end_frame, s.made)
        for s in waypoints.plan(motions, POSES).spans
    ]


class TestPlan:
    def test_motions_run_in_frame_order_not_list_order(self):
        motions = [
            Move("down", "a", "p", 20, 40, waypoints.MOVE_LINEAR),
            Move("in", "h", "a", 1, 20),
        ]
        got = waypoints.plan(motions, POSES).spans
        assert [(s.label, s.move) for s in got] == [
            ("in", waypoints.MOVE_JOINT),
            ("down", waypoints.MOVE_LINEAR),
        ]

    def test_one_waypoint_starts_one_motion_and_ends_another(self):
        """Out to pick and back home, with home taught once."""
        motions = [Move("out", "h", "p", 1, 30), Move("back", "p", "h", 30, 60)]
        assert _laid(motions) == [
            ("out", "home", "pick", 1, 30, waypoints.MADE_MOTION),
            ("back", "pick", "home", 30, 60, waypoints.MADE_MOTION),
        ]

    def test_a_gap_at_the_same_waypoint_is_a_hold(self):
        motions = [Move("out", "h", "p", 1, 30), Move("back", "p", "h", 45, 70)]
        assert _laid(motions)[1] == ("hold at pick", "pick", "pick", 30, 45, waypoints.MADE_HOLD)
        assert not waypoints.plan(motions, POSES).notes

    def test_a_gap_to_another_waypoint_gets_a_joint_move_and_a_note(self):
        motions = [Move("out", "h", "a", 1, 30), Move("down", "p", "h", 45, 70)]
        result = waypoints.plan(motions, POSES)
        assert _laid(motions)[1] == ("to pick", "approach", "pick", 30, 45, waypoints.MADE_BRIDGE)
        assert result.spans[1].move == waypoints.MOVE_JOINT
        assert len(result.notes) == 1 and "frames 30-45" in result.notes[0]

    def test_motions_that_overlap_are_refused(self):
        motions = [Move("out", "h", "p", 1, 30), Move("back", "p", "h", 25, 60)]
        with pytest.raises(waypoints.MotionsOverlap, match="'out'.*'back'.*overlap"):
            waypoints.plan(motions, POSES)

    def test_a_jump_with_no_frames_to_make_it_in_is_refused(self):
        motions = [Move("out", "h", "a", 1, 30), Move("down", "p", "h", 30, 60)]
        with pytest.raises(waypoints.WaypointError, match="leave frames between"):
            waypoints.plan(motions, POSES)

    def test_a_motion_has_to_end_after_it_starts(self):
        with pytest.raises(waypoints.WaypointError, match="not after it starts"):
            waypoints.plan([Move("out", "h", "p", 30, 30)], POSES)

    def test_a_motion_whose_waypoint_is_gone_is_refused(self):
        with pytest.raises(waypoints.WaypointError, match="no end waypoint"):
            waypoints.plan([Move("out", "h", "gone", 1, 30)], POSES)

    def test_no_motions_is_no_job(self):
        with pytest.raises(waypoints.WaypointError, match="no motions"):
            waypoints.plan([], POSES)

    def test_a_motion_can_stay_at_one_waypoint(self):
        """A pause is a motion from a waypoint to itself."""
        assert _laid([Move("wait", "h", "h", 1, 10)]) == [
            ("wait", "home", "home", 1, 10, waypoints.MADE_MOTION)
        ]


#: Each waypoint by uid, a metre further along than the one before.
PLACES = {"h": 0.0, "a": 1.0, "p": 2.0}


def _blends(motions, places=PLACES):
    spans = waypoints.plan(motions, POSES).spans
    return waypoints.blends(
        spans, lambda span: abs(places[span.end.uid] - places[span.start.uid])
    )


class TestBlends:
    def test_a_motion_blends_into_the_next_by_its_radius(self):
        motions = [Move("in", "h", "a", 1, 20, blend=0.05), Move("on", "a", "p", 20, 40)]
        assert _blends(motions) == [0.05, 0.0]

    def test_the_plan_carries_a_motion_s_blend_and_stop(self):
        motions = [Move("in", "h", "a", 1, 20, blend=0.05, stop=True)]
        span = waypoints.plan(motions, POSES).spans[0]
        assert (span.blend, span.stop) == (0.05, True)

    def test_a_blend_is_held_to_half_the_shorter_motion(self):
        places = {"h": 0.0, "a": 1.0, "p": 1.2}
        motions = [Move("in", "h", "a", 1, 20, blend=0.5), Move("on", "a", "p", 20, 40)]
        assert _blends(motions, places) == [pytest.approx(0.1), 0.0]

    def test_no_blend_at_the_job_s_last_waypoint(self):
        assert _blends([Move("in", "h", "a", 1, 20, blend=0.05)]) == [0.0]

    def test_no_blend_before_a_hold(self):
        motions = [Move("in", "h", "a", 1, 20, blend=0.05), Move("on", "a", "p", 30, 40)]
        assert _blends(motions) == [0.0, 0.0, 0.0]

    def test_no_blend_before_a_joint_move_added_across_a_gap(self):
        motions = [Move("in", "h", "a", 1, 20, blend=0.05), Move("on", "p", "h", 30, 40)]
        assert _blends(motions) == [0.0, 0.0, 0.0]

    def test_a_stop_doesn_t_blend(self):
        motions = [
            Move("in", "h", "a", 1, 20, blend=0.05, stop=True), Move("on", "a", "p", 20, 40),
        ]
        assert _blends(motions) == [0.0, 0.0]

    def test_no_blend_into_a_pause(self):
        """A motion from a waypoint to itself has no length to blend along."""
        motions = [Move("in", "h", "a", 1, 20, blend=0.05), Move("wait", "a", "a", 20, 40)]
        assert _blends(motions) == [0.0, 0.0]


def _bridge(frames=10):
    """A joint move between two different waypoints takes ``frames``."""
    calls = []

    def joint_move_frames(before, motion):
        calls.append((before.end, motion.start))
        return frames

    joint_move_frames.calls = calls
    return joint_move_frames


def _frames(pushed):
    """What moved, by name and in time order: a list, since two motions can share
    a name."""
    return [(motion.name, frames) for motion, frames in pushed.moved]


class TestPushBack:
    """#133: an overlap is resolved by moving the later motion, and every motion
    after it, later, as a robot program runs its moves one after another."""

    def test_the_later_motion_and_those_after_it_move_by_the_overlap(self):
        motions = [
            Move("out", "h", "p", 1, 30),
            Move("back", "p", "h", 25, 50),
            Move("again", "h", "p", 60, 80),
        ]
        pushed = waypoints.push_back(motions, _bridge())
        assert _frames(pushed) == [("back", (30, 55)), ("again", (65, 85))]
        assert not pushed.joint_moves, "it starts where the one before ends"

    def test_each_keeps_its_duration_and_the_gaps_stay(self):
        motions = [
            Move("out", "h", "p", 1, 30),
            Move("back", "p", "h", 10, 50),
            Move("again", "h", "p", 62, 70),
        ]
        moved = dict(_frames(waypoints.push_back(motions, _bridge())))
        assert moved["back"][1] - moved["back"][0] == 40
        assert moved["again"][0] - moved["back"][1] == 12, "the gap after it stays"

    def test_one_starting_elsewhere_gets_frames_for_a_joint_move(self):
        bridge = _bridge(14)
        motions = [Move("out", "h", "a", 1, 30), Move("down", "p", "h", 20, 50)]
        pushed = waypoints.push_back(motions, bridge)
        assert _frames(pushed) == [("down", (44, 74))]
        ((before, after, frames),) = pushed.joint_moves
        assert (before.name, after.name, frames) == ("out", "down", (30, 44))
        assert bridge.calls == [("a", "p")], "from where one ends to where the next starts"
        assert [s.made for s in waypoints.plan(_moved(motions, pushed), POSES).spans] == [
            waypoints.MADE_MOTION, waypoints.MADE_BRIDGE, waypoints.MADE_MOTION
        ]

    def test_a_jump_with_no_frames_to_make_it_in_gets_them(self):
        motions = [Move("out", "h", "a", 1, 30), Move("down", "p", "h", 30, 60)]
        assert _frames(waypoints.push_back(motions, _bridge(8))) == [("down", (38, 68))]

    def test_overlaps_that_follow_from_a_push_are_resolved_too(self):
        motions = [
            Move("out", "h", "p", 1, 30),
            Move("back", "p", "h", 20, 40),
            Move("again", "h", "p", 45, 60),
        ]
        pushed = waypoints.push_back(motions, _bridge())
        assert _frames(pushed) == [("back", (30, 50)), ("again", (55, 70))]
        waypoints.plan(_moved(motions, pushed), POSES)

    def test_a_job_with_no_clash_is_left_as_it_is(self):
        motions = [Move("out", "h", "p", 1, 30), Move("back", "p", "h", 30, 60)]
        pushed = waypoints.push_back(motions, _bridge())
        assert (pushed.moved, pushed.joint_moves) == ([], [])

    def test_a_gap_already_given_is_kept_however_short(self):
        """Only what plan() refuses is resolved: a gap the user chose stays."""
        motions = [Move("out", "h", "a", 1, 30), Move("down", "p", "h", 32, 60)]
        assert waypoints.push_back(motions, _bridge(20)).moved == []

    def test_motions_sharing_a_name_each_move(self):
        motions = [
            Move("same", "h", "p", 1, 30),
            Move("same", "p", "h", 25, 50),
            Move("same", "h", "p", 50, 70),
        ]
        assert _frames(waypoints.push_back(motions, _bridge())) == [
            ("same", (30, 55)), ("same", (55, 75))
        ]

    def test_in_time_order_not_list_order(self):
        motions = [Move("back", "p", "h", 25, 50), Move("out", "h", "p", 1, 30)]
        assert _frames(waypoints.push_back(motions, _bridge())) == [("back", (30, 55))]

    def test_clashes_names_each_pair_plan_refuses(self):
        motions = [
            Move("out", "h", "a", 1, 30),
            Move("down", "p", "h", 30, 50),
            Move("back", "h", "p", 45, 60),
        ]
        assert [(a.name, b.name) for a, b in waypoints.clashes(motions)] == [
            ("out", "down"), ("down", "back")
        ]


class TestPushBackTimed:
    """Each joint move across timed again by what it measures at the frames the
    push gives, until the frames hold."""

    MOTIONS = staticmethod(lambda: [Move("out", "h", "a", 1, 30), Move("down", "p", "h", 20, 50)])

    def test_a_first_guess_too_long_comes_down(self):
        motions = self.MOTIONS()
        pushed = waypoints.push_back_timed(
            motions, _bridge(14), lambda pushed: {id(motions[1]): 3}
        )
        assert _frames(pushed) == [("down", (33, 63))]

    def test_a_first_guess_too_short_goes_up(self):
        motions = self.MOTIONS()
        pushed = waypoints.push_back_timed(
            motions, _bridge(1), lambda pushed: {id(motions[1]): 14}
        )
        assert _frames(pushed) == [("down", (44, 74))]

    def test_a_measure_that_alternates_settles_on_the_longer(self):
        """Needing 11 frames at 10, and 10 at 11, as a waypoint on a moving object
        can: once only growing, 11 holds what it needs, and is taken."""
        motions = self.MOTIONS()

        def alternating(pushed):
            ((_, motion, (first, last)),) = pushed.joint_moves
            return {id(motion): 11 if last - first == 10 else 10}

        pushed = waypoints.push_back_timed(motions, _bridge(10), alternating)
        assert pushed is not None, "every joint move has what it needs"
        assert _frames(pushed) == [("down", (41, 71))]

    def test_one_that_never_holds_gives_none(self):
        motions = self.MOTIONS()

        def always_more(pushed):
            ((_, motion, (first, last)),) = pushed.joint_moves
            return {id(motion): last - first + 1}

        assert waypoints.push_back_timed(motions, _bridge(10), always_more) is None

    def test_with_no_joint_move_nothing_is_measured(self):
        motions = [Move("out", "h", "p", 1, 30), Move("back", "p", "h", 25, 50)]

        def never(pushed):
            raise AssertionError("measured")

        assert _frames(waypoints.push_back_timed(motions, _bridge(), never)) == [
            ("back", (30, 55))
        ]


def _moved(motions, pushed):
    frames = {id(motion): moved for motion, moved in pushed.moved}
    return [
        Move(m.name, m.start, m.end, *frames.get(id(m), (m.frame_start, m.frame_end)), m.move)
        for m in motions
    ]
