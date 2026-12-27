"""Checking a generated job, move by move: the part that needs no Blender."""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest

from ..conftest import load_addon_module

check = load_addon_module("rig.motion_check")

FPS = 24.0


def _pose(position=(0.0, 0.0, 0.0), turn=0.0):
    """A pose at ``position``, turned ``turn`` radians about Z."""
    pose = np.eye(4)
    c, s = math.cos(turn), math.sin(turn)
    pose[:3, :3] = [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]
    pose[:3, 3] = position
    return pose


def _samples(frames, q, tools):
    return [
        check.Sample(frame=f, q=np.array(values, dtype=float), tool=tool)
        for f, values, tool in zip(frames, q, tools, strict=True)
    ]


def _still(frames, tool=None):
    """Samples of a joint that never moves, with the tool parked."""
    tool = _pose() if tool is None else tool
    return _samples(frames, [[0.0]] * len(frames), [tool] * len(frames))


JOINT = check.Joint("j1", velocity=2.0)


class TestRotations:
    def test_a_quaternion_and_its_negation_are_the_same_orientation(self):
        q = check.quaternion(_pose(turn=2.0)[:3, :3])
        assert check.angle_between(q, -q) == pytest.approx(0.0, abs=1e-7)

    def test_slerp_takes_the_short_way(self):
        """Across the hemisphere boundary, which is where component-wise goes wrong."""
        a = check.quaternion(_pose(turn=math.radians(170))[:3, :3])
        b = -check.quaternion(_pose(turn=math.radians(-170))[:3, :3])
        halfway = check.slerp(a, b, 0.5)
        assert math.degrees(check.angle_between(a, halfway)) == pytest.approx(10.0, abs=1e-6)

    def test_the_angle_is_the_rotation_between(self):
        a = check.quaternion(_pose(turn=0.3)[:3, :3])
        b = check.quaternion(_pose(turn=1.0)[:3, :3])
        assert check.angle_between(a, b) == pytest.approx(0.7)


class TestLinearMoves:
    def test_a_tool_on_the_line_is_not_flagged(self):
        start, end = _pose((0, 0, 0)), _pose((0.2, 0, 0))
        frames = range(1, 11)
        tools = [_pose((0.2 * (f - 1) / 9, 0, 0)) for f in frames]
        result = check.check_move(
            "cut", "LINEAR", 1, 10, start, end,
            _samples(frames, [[0.0]] * 10, tools), [JOINT], FPS,
        )
        assert result.line_error == pytest.approx(0.0, abs=1e-12)
        assert result.twist_error == pytest.approx(0.0, abs=1e-6)
        assert check.problems(result) == []

    def test_distance_is_measured_from_the_segment(self):
        """From the path, not from where the tool should be at that frame."""
        start, end = _pose((0, 0, 0)), _pose((0.2, 0, 0))
        # On the line but a frame behind, and then 3 mm off it.
        tools = [_pose((0.0, 0, 0)), _pose((0.05, 0.003, 0)), _pose((0.2, 0, 0))]
        result = check.check_move(
            "cut", "LINEAR", 1, 3, start, end,
            _samples([1, 2, 3], [[0.0]] * 3, tools), [JOINT], FPS,
        )
        assert result.line_error == pytest.approx(0.003)
        assert "3.0 mm off the line" in check.problems(result)

    def test_a_line_that_moves_is_measured_where_it_is_on_each_frame(self):
        """A line on a workpiece that steps 10 mm across it on frame 2 and back on 3.
        The tool follows it: on the moving line, 10 mm off the line as it stood."""
        start, end = _pose((0, 0, 0)), _pose((0.2, 0, 0))
        shift = {1: 0.0, 2: 0.01, 3: 0.0}
        along = {
            f: (_pose((0, dy, 0)), _pose((0.2, dy, 0))) for f, dy in shift.items()
        }
        tools = [_pose((0.1 * (f - 1), shift[f], 0)) for f in (1, 2, 3)]
        samples = _samples([1, 2, 3], [[0.0]] * 3, tools)

        moving = check.check_move(
            "cut", "LINEAR", 1, 3, start, end, samples, [JOINT], FPS, along=along
        )
        assert moving.line_error == pytest.approx(0.0, abs=1e-12)
        still = check.check_move("cut", "LINEAR", 1, 3, start, end, samples, [JOINT], FPS)
        assert still.line_error == pytest.approx(0.01)

    def test_a_line_that_turns_is_measured_turned_on_each_frame(self):
        """The workpiece turns 10 degrees on frame 2 and back on 3, both ends and
        the tool with it: on the turning line, 10 degrees off the line as it stood."""
        start, end = _pose((0, 0, 0)), _pose((0.2, 0, 0))
        turn = {1: 0.0, 2: math.radians(10), 3: 0.0}
        along = {
            f: (_pose((0, 0, 0), turn=t), _pose((0.2, 0, 0), turn=t)) for f, t in turn.items()
        }
        tools = [_pose((0.1 * (f - 1), 0, 0), turn=turn[f]) for f in (1, 2, 3)]
        samples = _samples([1, 2, 3], [[0.0]] * 3, tools)

        moving = check.check_move(
            "cut", "LINEAR", 1, 3, start, end, samples, [JOINT], FPS, along=along
        )
        assert moving.twist_error == pytest.approx(0.0, abs=1e-9)
        # Turned about its own ends, the line stays where it was: the tool is on it.
        assert moving.line_error == pytest.approx(0.0, abs=1e-12)
        still = check.check_move("cut", "LINEAR", 1, 3, start, end, samples, [JOINT], FPS)
        assert still.twist_error == pytest.approx(math.radians(10))

    def test_a_turn_is_compared_with_the_short_way_round(self):
        start, end = _pose(turn=math.radians(170)), _pose(turn=math.radians(-170))
        # Halfway through a 20 degree turn, the tool should be at 180.
        tools = [start, _pose(turn=math.radians(180)), end]
        good = check.check_move(
            "b", "LINEAR", 1, 3, start, end, _samples([1, 2, 3], [[0.0]] * 3, tools),
            [JOINT], FPS,
        )
        assert good.twist_error == pytest.approx(0.0, abs=1e-6)

        # The long way round passes through 0 instead. A line with no length is
        # judged against the nearest point of its turn, its start at 170.
        tools[1] = _pose(turn=0.0)
        bad = check.check_move(
            "b", "LINEAR", 1, 3, start, end, _samples([1, 2, 3], [[0.0]] * 3, tools),
            [JOINT], FPS,
        )
        assert math.degrees(bad.twist_error) == pytest.approx(170.0, abs=1e-4)
        assert any("off" in problem for problem in check.problems(bad))

    def _turning(self, places, turns, length=0.2, frames=None):
        """A line ``length`` along X turning 90 degrees about Z, the tool ``places``
        of the way along it and ``turns`` of the way through the turn on each frame."""
        start, end = _pose((0, 0, 0)), _pose((length, 0, 0), turn=math.pi / 2)
        frames = frames or list(range(1, len(places) + 1))
        tools = [
            _pose((length * place, 0, 0), turn=math.pi / 2 * turn)
            for place, turn in zip(places, turns, strict=True)
        ]
        return check.check_move(
            "cut", "LINEAR", frames[0], frames[-1], start, end,
            _samples(frames, [[0.0]] * len(frames), tools), [JOINT], FPS,
        )

    def test_a_tool_eased_along_its_line_is_on_it(self):
        """Behind the steady pace and then ahead of it, turned as its place on the
        line says: Optimize Motion may change a line's timing, not its path."""
        places = [0.0, 0.05, 0.3, 0.7, 0.95, 1.0]
        result = self._turning(places, places)
        assert result.line_error == pytest.approx(0.0, abs=1e-12)
        assert result.twist_error == pytest.approx(0.0, abs=1e-6)
        assert check.problems(result) == []

    def test_a_turn_ahead_of_its_place_on_the_line_is_off(self):
        """A third of the way along, turned two thirds of the turn: 30 degrees off,
        less the tenth of a millimetre of slack along the line, though as far
        through the move's frames as two thirds."""
        result = self._turning([0.0, 1 / 3, 1.0], [0.0, 2 / 3, 1.0], frames=[1, 3, 4])
        slack = 90.0 * check.LINE_TOLERANCE / 0.2
        assert math.degrees(result.twist_error) == pytest.approx(30.0 - slack, abs=1e-6)
        assert "turned 30.0° off" in check.problems(result)

    def test_a_short_line_isn_t_off_its_turn_for_where_the_tool_is_along_it(self):
        """A 1 mm line turning 90 degrees: the tool 50 microns ahead along it, turned
        for where the line says on that frame. The tenth of a millimetre a tool may
        stray from its line is slack along it too."""
        result = self._turning([0.0, 0.55, 1.0], [0.0, 0.5, 1.0], length=0.001)
        assert result.twist_error == pytest.approx(0.0, abs=1e-6)
        # Past that slack, it is off: 0.3 mm ahead is 0.2 mm, or 18 degrees, past it.
        result = self._turning([0.0, 0.8, 1.0], [0.0, 0.5, 1.0], length=0.001)
        assert math.degrees(result.twist_error) == pytest.approx(18.0, abs=1e-4)

    def _spinning(self, turns, frames=None):
        """A turn in place from 0 to 30 degrees about Z, the tool at ``turns`` degrees."""
        start, end = _pose(), _pose(turn=math.radians(30))
        frames = frames or list(range(1, len(turns) + 1))
        tools = [_pose(turn=math.radians(turn)) for turn in turns]
        return check.check_move(
            "spin", "LINEAR", frames[0], frames[-1], start, end,
            _samples(frames, [[0.0]] * len(frames), tools), [JOINT], FPS,
        )

    def test_a_turn_that_stops_halfway_misses_its_end(self):
        """On its path the whole way, but at 15 degrees on the last frame, where
        the waypoint is at 30: its timing is free between its ends, not at them."""
        result = self._spinning([0, 5, 10, 15], frames=[1, 15, 30, 41])
        assert result.twist_error == pytest.approx(0.0, abs=1e-6)
        assert math.degrees(result.end_turn_miss) == pytest.approx(15.0, abs=1e-6)
        assert "turned 15.0° from its waypoint at an end" in check.problems(result)

    def test_a_line_that_stops_halfway_misses_its_end(self):
        result = self._turning([0.0, 0.25, 0.5], [0.0, 0.25, 0.5])
        assert result.line_error == pytest.approx(0.0, abs=1e-12)
        assert result.end_miss == pytest.approx(0.1)
        assert math.degrees(result.end_turn_miss) == pytest.approx(45.0, abs=1e-6)
        assert "100.0 mm from its waypoint at an end" in check.problems(result)

    def test_a_turn_that_backs_up_is_flagged(self):
        """20 degrees, back to 10, then on to 30: every orientation on the turn,
        and both ends met, but 10 degrees of it run backwards."""
        result = self._spinning([0, 20, 10, 30], frames=[1, 15, 26, 41])
        assert result.twist_error == pytest.approx(0.0, abs=1e-6)
        assert result.end_turn_miss == pytest.approx(0.0, abs=1e-6)
        assert math.degrees(result.turned_back) == pytest.approx(10.0, abs=1e-6)
        assert "turned 10.0° back" in check.problems(result)

    def test_a_line_run_back_along_is_flagged(self):
        places = [0.0, 0.5, 0.3, 1.0]
        result = self._turning(places, places)
        assert result.went_back == pytest.approx(0.04)
        assert "went 40.0 mm back along the line" in check.problems(result)

    def test_pausing_on_a_line_or_a_turn_goes_nowhere_back(self):
        places = [0.0, 0.3, 0.3, 0.3, 1.0]
        line = self._turning(places, places)
        spin = self._spinning([30 * place for place in places])
        for result in (line, spin):
            assert check.problems(result) == []
            assert result.went_back == pytest.approx(0.0, abs=1e-9)
            assert result.turned_back == pytest.approx(0.0, abs=1e-9)

    @pytest.mark.parametrize("end", ["start", "end"])
    def test_slack_past_an_end_is_counted_from_where_the_tool_is(self, end):
        """A 1 mm line turning 90 degrees, the tool 0.09 mm past an end and turned
        for 0.09 mm inside it: 0.18 mm out, 0.08 mm past the slack, 7.2 degrees.
        Held to the line before the slack was added, it read as on it."""
        outside, inside = (-0.09, 0.09) if end == "start" else (1.09, 0.91)
        result = self._turning([0.0, outside, 1.0], [0.0, inside, 1.0], length=0.001)
        assert math.degrees(result.twist_error) == pytest.approx(7.2, abs=1e-4)
        assert "turned 7.2° off" in check.problems(result)

    def test_a_turn_whose_ends_are_float_noise_apart_has_no_line(self):
        """A wrist turn in place, its ends 60 nm apart in float32, the tool standing
        0.15 mm off that, past the slack, and halfway round: off its line, but on its
        turn. Placed by the noise, it was thousands of the line's lengths past an
        end, and judged turned 15 degrees off the end's turn."""
        start, end = _pose(), _pose((6e-8, 0, 0), turn=math.radians(30))
        tools = [start, _pose((1.5e-4, 0, 0), turn=math.radians(15)), end]
        result = check.check_move(
            "spin", "LINEAR", 1, 3, start, end, _samples([1, 2, 3], [[0.0]] * 3, tools),
            [JOINT], FPS,
        )
        assert result.twist_error == pytest.approx(0.0, abs=1e-6)
        assert not any("turned" in found for found in check.problems(result))
        assert "0.1 mm off the line" in check.problems(result)

    def test_a_line_shorter_than_its_tolerance_is_still_measured_from_the_segment(self):
        """A line 0.08 mm long, the tool 0.05 mm past its end: 0.05 mm from the
        segment, not the 0.13 mm from its start that a turn in place is placed by."""
        start, end = _pose(), _pose((8e-5, 0, 0), turn=math.radians(30))
        tools = [start, _pose((1.3e-4, 0, 0), turn=math.radians(15)), end]
        result = check.check_move(
            "spin", "LINEAR", 1, 3, start, end, _samples([1, 2, 3], [[0.0]] * 3, tools),
            [JOINT], FPS,
        )
        assert result.line_error == pytest.approx(5e-5)
        assert check.problems(result) == []

    def test_a_turn_without_a_line_is_measured_from_the_turn(self):
        """No length to place the tool by: anywhere on the turn is on it, and off it
        is measured from its nearest point."""
        start, end = _pose(), _pose(turn=math.pi / 2)
        on = [start, _pose(turn=1.4), end]
        result = check.check_move(
            "spin", "LINEAR", 1, 3, start, end, _samples([1, 2, 3], [[0.0]] * 3, on),
            [JOINT], FPS,
        )
        assert result.twist_error == pytest.approx(0.0, abs=1e-6)
        tilted = _pose(turn=0.7)
        c, s = math.cos(0.1), math.sin(0.1)
        tilted[:3, :3] = tilted[:3, :3] @ np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
        result = check.check_move(
            "spin", "LINEAR", 1, 3, start, end,
            _samples([1, 2, 3], [[0.0]] * 3, [start, tilted, end]), [JOINT], FPS,
        )
        assert result.twist_error == pytest.approx(0.1, abs=1e-6)


class TestJointMoves:
    def test_a_joint_move_has_no_line_to_keep(self):
        start, end = _pose(), _pose((1, 0, 0))
        tools = [start, _pose((0, 1, 0), turn=1.5), end]
        result = check.check_move(
            "pick", "JOINT", 1, 3, start, end,
            _samples([1, 2, 3], [[0.0]] * 3, tools), [JOINT], FPS,
        )
        assert result.line_error < 0.0 and result.twist_error < 0.0
        assert result.end_miss == result.end_turn_miss == 0.0
        assert check.problems(result) == []

    @pytest.mark.parametrize("frame", [1, 3])
    def test_a_joint_move_can_miss_only_the_turn_at_either_end(self, frame):
        samples = _still([1, 2, 3])
        samples[frame - 1] = replace(samples[frame - 1], tool=_pose(turn=math.radians(5)))
        result = check.check_move("pick", "JOINT", 1, 3, _pose(), _pose(), samples, [JOINT], FPS)
        assert result.end_miss == 0.0
        assert check.problems(result) == ["turned 5.0° from its waypoint at an end"]

    def test_scale_and_small_pose_errors_do_not_flag_a_waypoint(self):
        taught = _pose(turn=1.0)
        tool = _pose((0.00005, 0, 0), turn=1.0 + math.radians(0.05))
        samples = _still([1, 2, 3], tool @ np.diag([2.0, 2.0, 2.0, 1.0]))
        result = check.check_move("pick", "JOINT", 1, 3, taught, taught, samples, [JOINT], FPS)
        assert result.end_miss == pytest.approx(0.00005)
        assert math.degrees(result.end_turn_miss) == pytest.approx(0.05)
        assert check.problems(result) == []

    @pytest.mark.parametrize("blend", ["blend_start", "blend_end"])
    def test_only_the_blended_end_of_a_joint_move_can_miss_its_waypoint(self, blend):
        near, far = _pose((0.002, 0, 0)), _pose((0.01, 0, 0), turn=1.0)
        start, end = (far, near) if blend == "blend_start" else (near, far)
        result = check.check_move(
            "pick", "JOINT", 1, 3, start, end, _still([1, 2, 3]), [JOINT], FPS,
            **{blend: 0.02},
        )
        assert check.problems(result) == ["2.0 mm from its waypoint at an end"]


#: Along a 100 mm line on frames 1-8, then cutting the corner at its end to the
#: side: 11.2 mm from the end at the nearest, on frame 10.
CUT = [(0.01 * (f - 1), 0.0, 0.0) for f in range(1, 9)] + [
    (0.09, 0.005, 0.0), (0.095, 0.01, 0.0), (0.095, 0.012, 0.0),
]


class TestBlendsAndStops:
    def _cut(self, frames=range(1, 12), **blending):
        tools = [_pose(CUT[f - 1]) for f in frames]
        return check.check_move(
            "cut", "LINEAR", 1, 11, _pose(), _pose((0.1, 0, 0)),
            _samples(frames, [[0.0]] * len(tools), tools), [JOINT], FPS, **blending,
        )

    def test_a_line_cutting_the_corner_within_its_blend_is_on_it(self):
        result = self._cut(blend_end=0.02)
        assert result.line_error == pytest.approx(0.0, abs=1e-12)
        assert result.end_miss == pytest.approx(0.0, abs=1e-12)
        assert result.blend == 0.02
        assert result.passed == pytest.approx(math.hypot(0.01, 0.005))
        assert check.problems(result) == []

    def test_without_a_blend_the_same_cut_is_off_the_line(self):
        result = self._cut()
        assert result.line_error == pytest.approx(0.012)
        assert result.passed < 0.0
        assert "12.0 mm off the line" in check.problems(result)
        assert "13.0 mm from its waypoint at an end" in check.problems(result)

    def _line(self, xs, **blending):
        """A 100 mm line along x over ``len(xs)`` frames, the tool at ``xs``."""
        frames = range(1, len(xs) + 1)
        tools = [_pose((x, 0.0, 0.0)) for x in xs]
        return check.check_move(
            "line", "LINEAR", 1, len(xs), _pose(), _pose((0.1, 0, 0)),
            _samples(frames, [[0.0]] * len(xs), tools), [JOINT], FPS, **blending,
        )

    @pytest.mark.parametrize("parked", ["start", "end"])
    def test_an_end_that_doesnt_blend_is_met_though_the_other_does(self, parked):
        """The tool parked inside the blend at one end the whole move: the other,
        exact, end is 100 mm away on its frame."""
        x, blending = (0.0, {"blend_start": 0.02}) if parked == "start" else (
            0.1, {"blend_end": 0.02}
        )
        result = self._line([x] * 11, **blending)
        assert result.end_miss == pytest.approx(0.1)
        assert "100.0 mm from its waypoint at an end" in check.problems(result)

    def test_leaving_a_blend_backwards_is_going_back(self):
        """Into the 20 mm blend at the end, out of it backwards to 78 mm, and on:
        2 mm back from its edge, though no frame outside it was further on."""
        xs = [0.0, 0.02, 0.04, 0.06, 0.077, 0.082, 0.078, 0.082, 0.09, 0.1]
        result = self._line(xs, blend_end=0.02)
        assert result.went_back == pytest.approx(0.002, abs=check.LINE_TOLERANCE)
        assert any("back along the line" in problem for problem in check.problems(result))

    def test_going_about_inside_a_blend_goes_nowhere_back(self):
        xs = [0.0, 0.02, 0.04, 0.06, 0.085, 0.095, 0.088, 0.097, 0.092, 0.1]
        assert self._line(xs, blend_end=0.02).went_back == 0.0

    def test_a_tool_outside_its_blend_on_its_frame_is_flagged(self):
        result = self._cut(blend_end=0.005)
        assert result.reached == pytest.approx(math.hypot(0.005, 0.012))
        assert "13.0 mm from its waypoint on its frame, outside its 5.0 mm blend" in (
            check.problems(result)
        )
        assert "12.0 mm off the line" in check.problems(result)

    def test_passing_close_on_another_frame_does_not_excuse_its_own(self):
        """On its line, 20 mm short of its waypoint on its frame, and on it two
        frames later: passing that close is no blend of 10 mm."""
        tools = [_pose((x, 0.0, 0.0)) for x in (0.0, 0.04, 0.08, 0.09, 0.1)]
        where = dict.fromkeys(range(1, 6), np.array([0.1, 0.0, 0.0]))
        result = check.check_move(
            "short", "LINEAR", 1, 3, _pose(), _pose((0.1, 0, 0)),
            _samples(range(1, 6), [[0.0]] * 5, tools), [JOINT], FPS,
            blend_end=0.01, passing=where,
        )
        assert result.passed == pytest.approx(0.0)
        assert result.reached == pytest.approx(0.02)
        assert "20.0 mm from its waypoint on its frame, outside its 10.0 mm blend" in (
            check.problems(result)
        )

    def test_a_blend_at_the_start_frees_the_line_there(self):
        """The same cut, run backwards: blended into from the move before."""
        tools = [_pose(CUT[11 - f]) for f in range(1, 12)]
        result = check.check_move(
            "cut", "LINEAR", 1, 11, _pose((0.1, 0, 0)), _pose(),
            _samples(range(1, 12), [[0.0]] * 11, tools), [JOINT], FPS, blend_start=0.02,
        )
        assert result.line_error == pytest.approx(0.0, abs=1e-12)
        assert result.end_miss == pytest.approx(0.0, abs=1e-12)
        assert result.passed < 0.0  # its blend is the move before's to report
        assert check.problems(result) == []

    def test_where_it_passes_is_read_on_the_next_move_too(self):
        """Nearest the waypoint after the move's last frame, as a blend can be."""
        tools = [_pose((0.5, 0.0, 0.0)), _pose((0.006, 0.0, 0.0)), _pose((0.003, 0.0, 0.0))]
        samples = _samples([1, 2, 3], [[0.0]] * 3, tools)
        where = dict.fromkeys([1, 2, 3], np.zeros(3))
        result = check.check_move(
            "in", "JOINT", 1, 2, _pose((0.5, 0, 0)), _pose(), samples, [JOINT], FPS,
            blend_end=0.01, passing=where,
        )
        assert result.passed == pytest.approx(0.003)
        assert result.reached == pytest.approx(0.006)
        alone = check.check_move(
            "in", "JOINT", 1, 2, _pose((0.5, 0, 0)), _pose(), samples, [JOINT],
            FPS, blend_end=0.01,
        )
        assert alone.passed == pytest.approx(0.006)

    def test_a_tool_at_rest_on_its_waypoint_stops(self):
        """Still on the frames either side of it: the moves either side can be
        anywhere else."""
        tools = [_pose((0.0, 0.0, 0.0))] * 3 + [_pose((0.01, 0.0, 0.0))]
        result = check.check_move(
            "in", "LINEAR", 1, 2, _pose((-0.1, 0, 0)), _pose(),
            _samples([1, 2, 3, 4], [[0.0]] * 4, tools), [JOINT], FPS, stop=True,
        )
        assert result.stop_speed == pytest.approx(0.0)
        assert not any("stop" in problem for problem in check.problems(result))

    def test_a_tool_moving_through_its_stop_is_flagged(self):
        tools = [_pose((0.0, 0.0, 0.0)), _pose((0.001, 0.0, 0.0)), _pose((0.002, 0.0, 0.0))]
        result = check.check_move(
            "in", "LINEAR", 1, 2, _pose(), _pose((0.001, 0, 0)),
            _samples([1, 2, 3], [[0.0]] * 3, tools), [JOINT], FPS, stop=True,
        )
        assert result.stop_speed == pytest.approx(0.001 * FPS)
        assert "doesn't stop at its waypoint: the tool at 24.0 mm/s" in check.problems(result)

    def test_a_stop_on_an_object_that_moves_rests_on_the_object(self):
        """The waypoint carried 1 mm a frame, and the tool with it: at rest on it,
        as a hold on a conveyor is, though it moves in the rig."""
        tools = [_pose((0.001 * f, 0.0, 0.0)) for f in (1, 2, 3)]
        samples = _samples([1, 2, 3], [[0.0]] * 3, tools)
        resting = {f: _pose((0.001 * f, 0.0, 0.0)) for f in (1, 2, 3)}
        result = check.check_move(
            "in", "LINEAR", 1, 2, _pose(), _pose((0.002, 0, 0)), samples, [JOINT], FPS,
            stop=True, resting=resting,
        )
        assert result.stop_speed == pytest.approx(0.0, abs=1e-9)
        still = check.check_move(
            "in", "LINEAR", 1, 2, _pose(), _pose((0.002, 0, 0)), samples, [JOINT], FPS,
            stop=True,
        )
        assert still.stop_speed == pytest.approx(0.001 * FPS)

    def test_a_tool_turning_on_its_stop_is_flagged(self):
        tools = [_pose(turn=0.0), _pose(turn=0.0), _pose(turn=0.01)]
        result = check.check_move(
            "in", "JOINT", 1, 2, _pose((0.1, 0, 0)), _pose(),
            _samples([1, 2, 3], [[0.0]] * 3, tools), [JOINT], FPS, stop=True,
        )
        assert result.stop_speed == pytest.approx(0.0)
        assert "doesn't stop at its waypoint: the tool turning 13.8°/s" in (
            check.problems(result)
        )


class TestJoints:
    def test_only_the_moves_own_frames_are_read(self):
        """A job's samples cover every move; each move reads its own."""
        samples = _samples(
            [1, 2, 3, 4], [[0.0], [0.0], [0.0], [5.0]], [_pose()] * 4
        )
        result = check.check_move(
            "a", "JOINT", 1, 3, _pose(), _pose(), samples, [JOINT], FPS
        )
        assert result.jump == 0.0 and result.speed_ratio == 0.0

    def test_speed_is_measured_against_the_joints_limit(self):
        # 0.1 rad a frame at 24 fps is 2.4 rad/s, against a 2 rad/s limit.
        samples = _samples([1, 2, 3], [[0.0], [0.1], [0.2]], [_pose()] * 3)
        result = check.check_move(
            "a", "JOINT", 1, 3, _pose(), _pose(), samples, [JOINT], FPS
        )
        assert result.speed_joint == "j1"
        assert result.speed_ratio == pytest.approx(1.2)
        assert "j1 at 120% of its speed limit" in check.problems(result)

    def test_a_joint_without_a_limit_is_never_over_it(self):
        samples = _samples([1, 2], [[0.0], [0.5]], [_pose()] * 2)
        result = check.check_move(
            "a", "JOINT", 1, 2, _pose(), _pose(), samples,
            [check.Joint("free")], FPS,
        )
        assert result.speed_ratio == 0.0
        assert not any("speed" in problem for problem in check.problems(result))

    def test_a_jump_is_named_with_its_frame(self):
        """A configuration flip: most of a half-turn between two frames."""
        samples = _samples(
            [10, 11, 12], [[0.0], [0.02], [3.0]], [_pose()] * 3
        )
        result = check.check_move(
            "a", "LINEAR", 10, 12, _pose(), _pose(), samples,
            [check.Joint("j6")], FPS,
        )
        assert (result.jump_joint, result.jump_frame) == ("j6", 12)
        assert any("j6 jumps" in problem and "frame 12" in problem
                   for problem in check.problems(result))

    def test_an_ordinary_step_is_not_a_jump(self):
        samples = _samples([1, 2], [[0.0], [0.3]], [_pose()] * 2)
        result = check.check_move(
            "a", "JOINT", 1, 2, _pose(), _pose(), samples, [check.Joint("j")], FPS
        )
        assert result.jump == pytest.approx(0.3)
        assert not any("jumps" in problem for problem in check.problems(result))

    def test_a_prismatic_jump_is_judged_in_metres(self):
        samples = _samples([1, 2], [[0.0], [0.5]], [_pose()] * 2)
        result = check.check_move(
            "a", "JOINT", 1, 2, _pose(), _pose(), samples,
            [check.Joint("rail", prismatic=True)], FPS,
        )
        assert any("rail jumps 500 mm" in problem for problem in check.problems(result))

    def test_a_prismatic_jump_is_not_hidden_by_a_smaller_revolute_one(self):
        """Radians and metres do not compare; each is judged against its own threshold.

        In one frame the wrist steps 0.9 rad, under its threshold, and the
        rail jumps 0.3 m, over its own. Picked by raw size the wrist won and
        the rail's jump went unreported.
        """
        samples = _samples([1, 2], [[0.0, 0.0], [0.9, 0.3]], [_pose()] * 2)
        result = check.check_move(
            "a", "JOINT", 1, 2, _pose(), _pose(), samples,
            [check.Joint("wrist"), check.Joint("rail", prismatic=True)], FPS,
        )
        assert (result.jump_joint, result.jump_prismatic) == ("rail", True)
        assert any("rail jumps 300 mm" in problem for problem in check.problems(result))

    def test_a_joint_on_its_limit_is_flagged(self):
        joint = check.Joint("j5", lower=-2.0, upper=2.0)
        samples = _samples([1, 2, 3], [[1.5], [1.9], [2.0]], [_pose()] * 3)
        result = check.check_move(
            "a", "JOINT", 1, 3, _pose(), _pose(), samples, [joint], FPS
        )
        assert result.limit_joint == "j5"
        assert "j5 at its limit" in check.problems(result)

    def test_a_joint_near_but_not_on_its_limit_is_not(self):
        joint = check.Joint("j5", lower=-2.0, upper=2.0)
        samples = _samples([1, 2], [[1.5], [1.99]], [_pose()] * 2)
        result = check.check_move(
            "a", "JOINT", 1, 2, _pose(), _pose(), samples, [joint], FPS
        )
        assert result.limit_joint == ""


class TestAcceleration:
    JOINT = check.Joint("j1", velocity=100.0, acceleration=10.0)

    @staticmethod
    def _kinked():
        """Still to frame 11, then 0.05 rad a frame: the speed changes at once at 11."""
        frames = list(range(1, 22))
        q = [[0.0 if frame <= 11 else 0.05 * (frame - 11)] for frame in frames]
        return _samples(frames, q, [_pose()] * len(frames))

    def test_a_sudden_change_of_speed_is_flagged(self):
        # From still to 0.05 rad a frame: 0.05 times 24 squared is 28.8 rad/s²,
        # against a 10 rad/s² limit.
        result = check.check_move(
            "b", "JOINT", 11, 21, _pose(), _pose(), self._kinked(), [self.JOINT], FPS
        )
        assert result.accel_joint == "j1"
        assert result.accel_ratio == pytest.approx(2.88)
        assert "j1 at 288% of its acceleration limit" in check.problems(result)

    def test_both_moves_meeting_there_report_it(self):
        """The first move ends still; the frame after it is the next move's."""
        samples = self._kinked()
        into = check.check_move(
            "a", "JOINT", 1, 11, _pose(), _pose(), samples, [self.JOINT], FPS
        )
        out_of = check.check_move(
            "b", "JOINT", 11, 21, _pose(), _pose(), samples, [self.JOINT], FPS
        )
        assert into.accel_ratio == pytest.approx(2.88)
        assert out_of.accel_ratio == pytest.approx(2.88)

    def test_a_steady_speed_is_not_accelerating(self):
        frames = list(range(1, 11))
        samples = _samples(frames, [[0.05 * frame] for frame in frames], [_pose()] * 10)
        result = check.check_move(
            "a", "JOINT", 1, 10, _pose(), _pose(), samples, [self.JOINT], FPS
        )
        assert result.accel_ratio == pytest.approx(0.0, abs=1e-9)
        assert not any("acceleration" in problem for problem in check.problems(result))

    def test_a_joint_without_a_limit_is_never_over_it(self):
        result = check.check_move(
            "b", "JOINT", 11, 21, _pose(), _pose(), self._kinked(),
            [check.Joint("free", velocity=100.0)], FPS,
        )
        assert (result.accel_ratio, result.accel_joint) == (0.0, "")


class TestTheTool:
    """Still to frame 11, then 10 mm and 0.02 rad about Z a frame: 0.24 m/s and
    0.48 rad/s at 24 fps, reached at once at 11 -- 5.76 m/s² and 11.52 rad/s² there."""

    @staticmethod
    def _kinked(frames=range(0, 23)):
        frames = list(frames)
        tools = [
            _pose((0.01 * max(f - 11, 0), 0.0, 0.0), 0.02 * max(f - 11, 0)) for f in frames
        ]
        return _samples(frames, [[0.0]] * len(frames), tools)

    def _move(self, start, end, move="JOINT", samples=None, **limit):
        samples = self._kinked() if samples is None else samples
        return check.check_move(
            "m", move, start, end, _pose(), _pose(), samples, [JOINT], FPS, **limit
        )

    def test_its_speed_and_acceleration_at_each_end(self):
        result = self._move(11, 21)
        assert result.tool_speed == pytest.approx(0.24)
        assert result.tool_accel_start == pytest.approx(5.76)
        assert result.tool_accel_end == pytest.approx(0.0, abs=1e-9)
        assert (result.tool_accel, result.tool_accel_frame) == (pytest.approx(5.76), 11)
        assert result.tool_turn_speed == pytest.approx(0.48)
        assert result.tool_turn_accel_start == pytest.approx(11.52)
        assert (result.tool_turn_accel, result.tool_turn_accel_frame) == (
            pytest.approx(11.52), 11
        )

    def test_the_step_onto_a_move_is_the_move_before_s(self):
        """Moves meeting at 11: the one ending there was still, and both see the
        change of speed on the frame they share."""
        before = self._move(1, 11)
        assert before.tool_speed == pytest.approx(0.0, abs=1e-9)
        assert before.tool_accel_end == pytest.approx(5.76)

    def test_a_move_setting_off_where_one_stopped_reads_its_own_speed(self):
        """Moving up to 11, still after: the move from 11 is still, though the step
        onto 11 was at speed."""
        frames = list(range(0, 23))
        tools = [_pose((0.01 * min(f, 11), 0.0, 0.0)) for f in frames]
        result = self._move(11, 21, samples=_samples(frames, [[0.0]] * len(frames), tools))
        assert result.tool_speed == pytest.approx(0.0, abs=1e-9)
        assert result.tool_accel_start == pytest.approx(5.76)

    def test_a_scaled_root_doesn_t_scale_a_turn(self):
        """A Root bone scaled 2 scales the tool's posed matrix: its turn is still its
        rotation's, and its speed its translation's."""
        samples = [replace(s, tool=s.tool @ np.diag([2.0, 2.0, 2.0, 1.0])) for s in self._kinked()]
        result = self._move(11, 21, samples=samples)
        assert result.tool_turn_speed == pytest.approx(0.48)
        assert result.tool_turn_accel_start == pytest.approx(11.52)
        assert result.tool_speed == pytest.approx(0.24)

    def test_without_a_frame_either_side_it_is_not_measured(self):
        result = self._move(11, 21, samples=self._kinked(range(11, 22)))
        assert (result.tool_speed, result.tool_accel, result.tool_accel_start) == (-1.0,) * 3

    def test_a_linear_move_over_the_tcp_speed_limit_is_flagged_with_its_frame(self):
        result = self._move(11, 21, move="LINEAR", tool_speed_limit=0.2)
        assert result.tool_speed_limit == 0.2
        # As fast on every frame from 12: which is the fastest is float noise.
        assert 12 <= result.tool_speed_frame <= 21
        assert (
            f"the tool at 120% of its speed limit at frame {result.tool_speed_frame}"
            in check.problems(result)
        )

    def test_a_joint_move_is_not_held_to_it(self):
        result = self._move(11, 21, tool_speed_limit=0.2)
        assert result.tool_speed_limit == 0.0
        assert not any("the tool" in problem for problem in check.problems(result))

    def test_no_limit_flags_nothing(self):
        result = self._move(11, 21, move="LINEAR")
        assert not any("the tool" in problem for problem in check.problems(result))

    def test_a_move_over_it_needs_frames_in_proportion(self):
        move = check.MoveCheck(
            "C", "LINEAR", 0, 30, tool_speed=0.15, tool_speed_limit=0.1
        )
        assert check.frames_needed(move, [], [], FPS, False, False) == 45


class TestProblems:
    def test_reads_anything_shaped_like_a_check(self):
        """The copy stored on the rig is a Blender property group, not the dataclass."""

        class Stored:
            line_error = 0.0005
            twist_error = -1.0
            limit_joint = ""
            speed_joint = ""
            speed_ratio = 0.0
            jump_joint = ""
            jump = 0.0
            jump_prismatic = False
            jump_frame = 0

        assert check.problems(Stored()) == ["0.5 mm off the line"]

    def test_a_kept_turn_is_reported_first(self):
        """Set by Generate Motion rather than measured, and the one to act on."""
        result = check.MoveCheck("b", "LINEAR", 1, 21, line_error=0.0005)
        result.turn_note = "joint6 at +73°, taught at -287°: kept as the line arrives"
        assert check.problems(result) == [
            "joint6 at +73°, taught at -287°: kept as the line arrives",
            "0.5 mm off the line",
        ]


geometry = load_addon_module("rig.collision")


def _crossing(frames=(1, 2, 3), between=True, end=3):
    """A capsule of radius 20 mm moving 100 mm a frame along x, over a 10 mm plate
    at x = 150 mm: 50 mm short of it on frame 2, 50 mm past on frame 3.

    ``between`` measures it half-way from frame 2 to 3 too, through the plate.
    """
    capsule = geometry.Capsule("forearm", np.zeros(3), np.array([0.0, 0.0, 0.1]), 0.02)
    plate = geometry.Obstacle(
        "Plate", geometry.KIND_BOX, _pose((0.15, 0.0, 0.05)), np.array([0.005, 0.2, 0.2])
    )

    def at(x, subframe=0.0, frame=0):
        ends = np.array([[[x, 0.0, 0.0], [x, 0.0, 0.1]]])
        return check.Sample(
            frame=frame, q=np.zeros(1), tool=_pose(), segments=ends,
            radii=np.array([0.02]), obstacles=(plate,), subframe=subframe,
        )

    samples = []
    for frame in frames:
        x = 0.1 * (frame - 1)
        sample = at(x, frame=frame)
        if between and frame == 2:
            sample = replace(sample, between=(at(x + 0.05, 0.5, frame),))
        samples.append(sample)
    return check.check_move(
        "B", "JOINT", frames[0], end, _pose(), _pose(), samples, [JOINT], FPS, (capsule,)
    )


class TestBetweenFrames:
    def test_a_capsule_that_moves_less_than_its_radius_is_measured_on_frames_only(self):
        before = np.zeros((1, 2, 3))
        after = before + [0.015, 0.0, 0.0]
        assert check.between_frames(before, after, np.array([0.02])) == 1

    def test_it_is_measured_where_it_has_moved_no_further_than_its_radius(self):
        """100 mm in a frame at 20 mm: five parts, 20 mm each."""
        before = np.zeros((2, 2, 3))
        after = before.copy()
        after[1, 1] = [0.1, 0.0, 0.0]
        assert check.between_frames(before, after, np.array([0.05, 0.02])) == 5

    def test_a_capsule_that_thins_is_measured_by_its_thinner_end(self):
        """100 mm in a frame while the robot's scale takes its radius from 50 to 20 mm."""
        before = np.zeros((1, 2, 3))
        after = before + [0.1, 0.0, 0.0]
        radii = np.array([0.05])
        assert check.between_frames(before, after, radii) == 2
        assert check.between_frames(before, after, radii, radii_after=np.array([0.02])) == 5

    def test_however_fast_at_most_so_many_parts(self):
        before = np.zeros((1, 2, 3))
        after = before + [10.0, 0.0, 0.0]
        assert check.between_frames(before, after, np.array([0.02])) == check.MOST_BETWEEN

    def test_an_obstacle_moving_past_a_still_capsule_is_measured_in_parts_too(self):
        """A plate 100 mm along x in a frame, past a capsule of 20 mm that stays put."""
        ends = np.zeros((1, 2, 3))
        ends[0, 1, 2] = 0.1
        plate = [
            geometry.Obstacle("Plate", geometry.KIND_BOX, _pose((x, 0.0, 0.0)), np.full(3, 0.005))
            for x in (0.05, -0.05)
        ]
        radii = np.array([0.02])
        assert check.between_frames(ends, ends, radii) == 1
        assert check.between_frames(ends, ends, radii, (plate[0],), (plate[1],)) == 5

    def test_an_obstacle_turning_about_a_capsule_moves_against_it(self):
        """Turned a quarter about Z, its frame carries a capsule end 100 mm out 141 mm."""
        ends = np.zeros((1, 2, 3))
        ends[0, :, 0] = 0.1
        box = [
            geometry.Obstacle("Box", geometry.KIND_BOX, _pose(turn=turn), np.full(3, 0.005))
            for turn in (0.0, math.pi / 2)
        ]
        assert check.between_frames(ends, ends, np.array([0.02]), (box[0],), (box[1],)) == 8

    def test_an_obstacle_that_grows_moves_its_faces(self):
        ends = np.zeros((1, 2, 3))
        box = [
            geometry.Obstacle("Box", geometry.KIND_BOX, _pose((0.3, 0.0, 0.0)), np.full(3, size))
            for size in (0.05, 0.15)
        ]
        assert check.between_frames(ends, ends, np.array([0.02]), (box[0],), (box[1],)) == 5

    def test_a_plate_crossed_between_two_frames_is_reported_after_the_first(self):
        found = _crossing()
        assert found.clearance_obstacle == "Plate" and found.clearance < 0.0
        assert (found.clearance_frame, found.clearance_between) == (2, True)
        assert "forearm hits Plate by 25 mm between frames 2 and 3" in check.problems(found)

    def test_measured_on_frames_only_it_isn_t_seen(self):
        found = _crossing(between=False)
        assert found.clearance == pytest.approx(0.025)
        assert not found.clearance_between

    def test_after_a_move_s_last_frame_it_is_the_next_move_s(self):
        found = _crossing(end=2)
        assert found.clearance > 0.0 and not found.clearance_between

    def test_on_a_frame_it_says_so(self):
        found = check.MoveCheck("B", "JOINT", 1, 3, clearance_frame=2)
        assert check.clearance_when(found) == "at frame 2"
