"""The Motion Check's tool rates and TCP speed limit (#169). Run via ``dev.py test``.

The job is test_optimize's TIGHT one on arm6 at 30 fps: A at 1, B at 61, C at
121 arrived at in a line, D at 166. Each row is named for the waypoint its
move arrives at, so C is the linear move, 61-121. The numbers are Trace Tool's
for it, before and after Optimize Motion.
"""

from __future__ import annotations

import importlib
from types import SimpleNamespace

import numpy as np
import pytest

from ..conftest import requires_bpy
from .test_optimize import (  # noqa: F401
    TIGHT,
    _job,
    _on_a_moving_workpiece,
    _waypoint_error_mm,
    arm6,
    builder,
    modules,
)

pytestmark = requires_bpy

#: The linear move, before and after Optimize Motion: its fastest speed, and its
#: acceleration entering the line and leaving it. Optimize Motion paces the line
#: itself (#170), easing in and out of it, so it runs faster in the middle.
BEFORE = (0.132, 1.37, 3.91)
AFTER = (0.198, 0.0121, 0.154)
#: A TCP Speed Limit a line on a moving workpiece can keep to, m/s.
LIMIT_ON_THE_MOVE = 0.15


def _rows(rig):
    return {row.name: row for row in rig.kinema_motion_check}


def _panel(addon):
    return importlib.import_module(f"{addon.__name__}.ui.panel")


class TestTheTightJob:
    def test_the_linear_move_reads_as_the_issue_has_it(self, arm6, builder, modules):  # noqa: F811
        import bpy

        _job(builder, arm6, TIGHT)
        for expected in (BEFORE, AFTER):
            line = _rows(arm6)["C"]
            assert line.move == "LINEAR", "precondition: C is the linear move"
            measured = (line.tool_speed, line.tool_accel_start, line.tool_accel_end)
            assert measured == pytest.approx(expected, rel=0.01)
            if expected is BEFORE:
                assert "FINISHED" in bpy.ops.kinema.optimize_motion()

    def test_it_is_what_trace_tool_measures_there(self, arm6, builder, modules):  # noqa: F811
        """The robot's object unmoved, rig space is world space, and the two agree: to
        float32's rounding of the posed matrices, which on a turn of 5 mrad a frame
        is about 1e-5 of it."""
        import bpy

        trace = modules("ops.trace")
        rates = modules("rig.trace")
        _job(builder, arm6, TIGHT)
        first, last = TIGHT[1], TIGHT[2]
        traced = trace.measure(bpy.context, arm6, first, last).rates
        line = _rows(arm6)["C"]
        assert line.tool_speed == pytest.approx(max(traced[rates.SPEED][1:]), rel=1e-4)
        assert line.tool_accel_start == pytest.approx(traced[rates.ACCELERATION][0], rel=1e-4)
        assert line.tool_accel_end == pytest.approx(traced[rates.ACCELERATION][-1], rel=1e-4)
        assert line.tool_turn_speed == pytest.approx(
            max(traced[rates.ANGULAR_SPEED][1:]), rel=1e-4
        )
        assert line.tool_turn_accel_end == pytest.approx(
            traced[rates.ANGULAR_ACCELERATION][-1], rel=1e-4
        )

    def test_the_panel_shows_each_move_s(self, addon, arm6, builder, modules):  # noqa: F811
        import bpy

        _job(builder, arm6, TIGHT)
        lines = _panel(addon).tool_lines
        rows = _rows(arm6)
        assert lines(rows["C"], degrees=True)[0] == "Tool 0.132 m/s, 1.37 → 3.91 m/s²"
        assert lines(rows["C"], degrees=True)[1].startswith("Turning ")
        assert "FINISHED" in bpy.ops.kinema.optimize_motion()
        rows = _rows(arm6)
        assert lines(rows["C"], degrees=True)[0] == (
            "Tool 0.198 m/s, 0.0121 → 0.154 m/s², most 0.616 m/s² at 114"
        )
        # B's hardest is inside it, at 54, harder than at either end: said so.
        tool = lines(rows["B"], degrees=True)[0]
        assert rows["B"].tool_accel > max(rows["B"].tool_accel_start, rows["B"].tool_accel_end)
        assert tool == "Tool 0.594 m/s, 0.873 → 0.0121 m/s², most 1.01 m/s² at 54"

    def test_a_check_from_before_shows_none(self, addon):
        assert _panel(addon).tool_lines(SimpleNamespace(tool_speed=-1.0), degrees=True) == []

    def test_a_tiny_acceleration_keeps_its_exponent(self, addon):
        row = SimpleNamespace(
            start_frame=1, end_frame=10, tool_speed=0.1, tool_accel_start=5e-05,
            tool_accel_end=0.3, tool_accel=0.3, tool_accel_frame=10, tool_turn_speed=0.0,
            tool_turn_accel_start=0.0, tool_turn_accel_end=0.0, tool_turn_accel=0.0,
            tool_turn_accel_frame=10,
        )
        assert _panel(addon).tool_lines(row, degrees=True)[0] == "Tool 0.1 m/s, 5e-05 → 0.3 m/s²"

    def test_a_scaled_root_turns_the_tool_as_trace_tool_sees_it(self, arm6, builder, modules):  # noqa: F811
        """Root scaled 2: B's turning is read off the tool's rotation, not its scaled
        matrix, and is what Trace Tool measures over the same frames."""
        import bpy

        trace, rates = modules("ops.trace"), modules("rig.trace")
        _job(builder, arm6, TIGHT)
        arm6.pose.bones[builder.ROOT_BONE].scale = (2.0, 2.0, 2.0)
        assert "FINISHED" in bpy.ops.kinema.check_motion()
        row = _rows(arm6)["B"]
        traced = trace.measure(bpy.context, arm6, row.start_frame, row.end_frame).rates
        assert row.tool_turn_speed == pytest.approx(max(traced[rates.ANGULAR_SPEED][1:]), rel=1e-4)
        hardest = max(traced[rates.ANGULAR_ACCELERATION])
        assert row.tool_turn_accel == pytest.approx(hardest, rel=1e-4)


class TestTheTcpSpeedLimit:
    def test_it_flags_the_linear_move_only(self, arm6, builder, modules):  # noqa: F811
        """0.1 m/s: C goes 0.132. B and D, joint moves, go faster still, and are
        held to the joints' limits alone."""
        import bpy

        check = modules("rig.motion_check")
        _job(builder, arm6, TIGHT)
        rows = _rows(arm6)
        assert min(rows["B"].tool_speed, rows["D"].tool_speed) > 0.5, "precondition"
        arm6.kinema_tcp_speed_limit = 0.1
        assert "FINISHED" in bpy.ops.kinema.check_motion()
        found = {row.name: check.problems(row) for row in arm6.kinema_motion_check}
        line = _rows(arm6)["C"]
        assert (
            f"the tool at 132% of its speed limit at frame {line.tool_speed_frame}" in found["C"]
        )
        for name in ("B", "D"):
            assert not any("the tool" in problem for problem in found[name]), name

    def test_generate_keeps_a_steady_pace_when_there_is_no_room_for_ramps(
        self, arm6, builder, modules  # noqa: F811
    ):
        # The mean fits, but accelerating and braking would need 0.131 m/s.
        arm6.kinema_tcp_speed_limit = 0.130
        _job(builder, arm6, TIGHT)
        assert _rows(arm6)["C"].tool_speed <= 0.130

    def test_optimize_motion_keeps_a_line_under_it(self, arm6, builder, modules):  # noqa: F811
        """Paced by the solve, C runs at 0.198 m/s in its middle: at 0.15 m/s it is
        held under that instead, and the check finds nothing."""
        import bpy

        check = modules("rig.motion_check")
        _job(builder, arm6, TIGHT)
        assert "FINISHED" in bpy.ops.kinema.optimize_motion()
        assert _rows(arm6)["C"].tool_speed > 0.16, "precondition: faster than the limit"
        arm6.kinema_tcp_speed_limit = 0.15
        assert "FINISHED" in bpy.ops.kinema.generate_motion()
        assert "FINISHED" in bpy.ops.kinema.optimize_motion()
        line = _rows(arm6)["C"]
        assert line.tool_speed <= 0.15
        assert line.tool_accel_end < 0.2
        assert not any(check.problems(row) for row in arm6.kinema_motion_check)

    def test_a_line_a_workpiece_carries_is_held_under_it_as_the_check_measures(
        self, arm6, builder, modules  # noqa: F811
    ):
        """The tool's speed is its own step, not its progress along the line: on a
        workpiece going 30 mm across C's line and back, it is both. Held to its
        progress alone, C went 0.160 m/s, 107% of the limit."""
        import bpy

        check = modules("rig.motion_check")
        _on_a_moving_workpiece(builder, arm6, across=0.03)
        arm6.kinema_tcp_speed_limit = LIMIT_ON_THE_MOVE
        assert "FINISHED" in bpy.ops.kinema.optimize_motion()
        line = _rows(arm6)["C"]
        assert line.tool_speed <= LIMIT_ON_THE_MOVE
        assert not any(check.problems(row) for row in arm6.kinema_motion_check)

    def test_a_scaled_root_s_line_is_held_under_it_in_the_rig_s_space(
        self, arm6, builder, modules  # noqa: F811
    ):
        """Root scaled 2: the robot twice the size, and its line twice as fast, in
        the space the Motion Check measures in. The solve's own frame has Root's
        pose taken out, where the line is half as fast. Without Root's scale, C
        went 0.444 m/s, 148% of the limit. The job, scaled, has a hard wrist
        turn on C: what else the check finds is not this test's."""
        import bpy

        check = modules("rig.motion_check")
        arm6.pose.bones[builder.ROOT_BONE].scale = (2.0, 2.0, 2.0)
        _job(builder, arm6, TIGHT)
        arm6.kinema_tcp_speed_limit = 0.3
        assert "FINISHED" in bpy.ops.kinema.optimize_motion()
        line = _rows(arm6)["C"]
        assert line.tool_speed <= 0.3
        found = [problem for row in arm6.kinema_motion_check for problem in check.problems(row)]
        assert not any(problem.startswith("the tool at") for problem in found), found

    def test_a_scaled_root_s_line_is_eased_as_the_check_measures_it(
        self, arm6, builder, modules  # noqa: F811
    ):
        """Root scaled 2, no limit: the tool's acceleration where C meets D is kept
        down as the Motion Check measures it, in the rig's frame. Measured in the
        solver's, with Root's scale taken out, it was half as much and weighed a
        quarter, and C left at 4.11 m/s²."""
        import bpy

        arm6.pose.bones[builder.ROOT_BONE].scale = (2.0, 2.0, 2.0)
        _job(builder, arm6, TIGHT)
        assert "FINISHED" in bpy.ops.kinema.optimize_motion()
        assert _rows(arm6)["C"].tool_accel_end < 1.5

    def test_a_limit_the_frames_can_t_keep_doesn_t_move_the_waypoints(
        self, arm6, builder, modules  # noqa: F811
    ):
        """0.01 m/s, where C's 258 mm in 60 frames needs 0.129 on average: it can't
        be kept to, and the check says so, with the frames C needs. The waypoints
        are still met, to 0.02 mm. When the excess was measured as a share of the
        limit, it outweighed them the more the lower the limit, and C ended 3.5 mm
        from one."""
        import bpy

        _job(builder, arm6, TIGHT)
        arm6.kinema_tcp_speed_limit = 0.01
        assert "FINISHED" in bpy.ops.kinema.optimize_motion()
        found = modules("rig.motion_check").problems(_rows(arm6)["C"])
        assert any(problem.startswith("the tool at") for problem in found), found
        assert any("needs about" in problem for problem in found), found
        assert not any("from its waypoint" in problem for problem in found), found
        assert _waypoint_error_mm(modules, arm6) < 0.05

    def test_changing_it_marks_the_check_out_of_date(self, addon, arm6, builder, modules):  # noqa: F811
        import bpy

        outdated = _panel(addon).check_outdated
        _job(builder, arm6, TIGHT)
        assert outdated(arm6, bpy.context.scene) == "", "precondition: current"
        arm6.kinema_tcp_speed_limit = 0.1
        changed = "The TCP speed limit has changed since this check"
        assert outdated(arm6, bpy.context.scene) == changed
        assert "FINISHED" in bpy.ops.kinema.check_motion()
        assert outdated(arm6, bpy.context.scene) == ""

    def test_it_is_one_number_in_m_s_for_the_whole_job(self, arm6):  # noqa: F811
        """Not a velocity unit, which Blender scales by the scene's unit scale, and not
        animatable, which would make the check read it at the playhead."""
        prop = arm6.bl_rna.properties["kinema_tcp_speed_limit"]
        assert prop.unit == "NONE"
        assert "(m/s)" in prop.name
        assert not prop.is_animatable
        with pytest.raises(TypeError):
            arm6.keyframe_insert("kinema_tcp_speed_limit")

    def test_without_one_nothing_is_flagged(self, arm6, builder, modules):  # noqa: F811
        check = modules("rig.motion_check")
        _job(builder, arm6, TIGHT)
        assert arm6.kinema_tcp_speed_limit == 0.0
        for row in arm6.kinema_motion_check:
            assert not any("the tool" in problem for problem in check.problems(row))


class TestTheRobotsOwnSpace:
    def test_moving_the_robot_s_object_changes_nothing(self, arm6, builder, modules):  # noqa: F811
        """The robot's object carried 2 m along X over the job: Trace Tool, in world
        space, sees that; the check, in the robot's, doesn't."""
        import bpy

        trace, rates = modules("ops.trace"), modules("rig.trace")
        _job(builder, arm6, TIGHT)
        still = {name: (row.tool_speed, row.tool_accel_start) for name, row in _rows(arm6).items()}
        world_still = trace.measure(bpy.context, arm6, 61, 121).rates[rates.SPEED]

        for frame, x in ((TIGHT[0] - 1, 0.0), (TIGHT[-1] + 1, 2.0)):
            arm6.location.x = x
            arm6.keyframe_insert("location", index=0, frame=frame)
        assert "FINISHED" in bpy.ops.kinema.check_motion()
        world_moved = trace.measure(bpy.context, arm6, 61, 121).rates[rates.SPEED]
        assert np.abs(world_moved - world_still).max() > 0.1, (
            "precondition: the world sees it move"
        )
        for name, row in _rows(arm6).items():
            np.testing.assert_allclose(
                (row.tool_speed, row.tool_accel_start), still[name], rtol=1e-4, err_msg=name
            )
