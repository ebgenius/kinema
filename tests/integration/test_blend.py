"""Blending a motion into the next one, and stopping at its end, in Optimize Motion (#205).

A motion's Blend radius lets Optimize Motion cut the corner at its end waypoint
instead of meeting it: within the radius, a line doesn't hold the tool, which
keeps its speed. Stop brings the tool to rest on the waypoint instead. Generate
Motion keys neither, and the Motion Check measures both.
"""

from __future__ import annotations

import types

import numpy as np
import pytest

from ..conftest import requires_bpy
from .test_optimize import TIGHT, _job, _problems, arm6, builder, modules  # noqa: F401
from .test_panel_lists import _Layout

pytestmark = requires_bpy

#: A to B and B to C both lines: a corner between two lines at B.
TWO_LINES = ("JOINT", "LINEAR", "LINEAR", "JOINT")
#: How many frames either side of a waypoint its corner is read over.
AROUND = 15


def _motion(rig, name):
    return {motion.name: motion for motion in rig.kinema_motions}[name]


def _tool_near(modules, rig, waypoint, frame):  # noqa: F811
    """The tool's distance from ``waypoint``, its speed and its acceleration on the
    frames within :data:`AROUND` of ``frame``, as the job plays."""
    import bpy

    wp = modules("ops.waypoints")
    samples = wp.play_job(bpy.context, rig, wp.job_plan(rig).spans)
    centre = np.array(wp.pose_of({w.name: w for w in rig.kinema_waypoints}[waypoint]))[:3, 3]
    tool = {sample.frame: np.array(sample.tool)[:3, 3] for sample in samples}
    fps = wp.scene_fps(bpy.context.scene)
    near = range(frame - AROUND, frame + AROUND + 1)
    return types.SimpleNamespace(
        distance={f: float(np.linalg.norm(tool[f] - centre)) for f in near},
        speed={f: float(np.linalg.norm(tool[f] - tool[f - 1])) * fps for f in near},
        acceleration={
            f: float(np.linalg.norm(tool[f + 1] - 2 * tool[f] + tool[f - 1])) * fps**2
            for f in near
        },
    )


class TestBlending:
    def test_a_corner_between_two_lines_is_cut_at_speed_and_eased(
        self, arm6, builder, modules  # noqa: F811
    ):
        """Meeting B, the tool all but stops there, and the acceleration is hardest;
        blending by 20 mm, it keeps moving and turns the corner more gently."""
        import bpy

        _job(builder, arm6, TIGHT, TWO_LINES)
        assert "FINISHED" in bpy.ops.kinema.optimize_motion()
        exact = _tool_near(modules, arm6, "B", TIGHT[1])
        assert min(exact.speed.values()) < 0.05, "precondition: it slows for the corner"

        _motion(arm6, "B").blend = 0.02
        assert "FINISHED" in bpy.ops.kinema.generate_motion()
        assert "FINISHED" in bpy.ops.kinema.optimize_motion()
        blended = _tool_near(modules, arm6, "B", TIGHT[1])
        assert min(blended.speed.values()) > 0.1
        assert max(blended.acceleration.values()) < max(exact.acceleration.values()) - 0.3
        assert min(blended.distance.values()) <= 0.02
        assert _problems(modules, arm6) == {"B": [], "C": [], "D": []}
        row = {row.name: row for row in arm6.kinema_motion_check}["B"]
        assert row.blend == pytest.approx(0.02)
        assert 0.0 < row.passed <= 0.02

    def test_a_line_blended_into_a_joint_move_keeps_moving(
        self, arm6, builder, modules  # noqa: F811
    ):
        """Meeting C, Optimize Motion brings the tool to rest there before D swings
        away; blending by 30 mm, it passes within that, still moving."""
        import bpy

        _job(builder, arm6, TIGHT)
        assert "FINISHED" in bpy.ops.kinema.optimize_motion()
        exact = _tool_near(modules, arm6, "C", TIGHT[2])
        assert exact.speed[TIGHT[2]] < 0.01, "precondition: it comes to rest at C"

        _motion(arm6, "C").blend = 0.03
        assert "FINISHED" in bpy.ops.kinema.generate_motion()
        assert "FINISHED" in bpy.ops.kinema.optimize_motion()
        blended = _tool_near(modules, arm6, "C", TIGHT[2])
        assert min(blended.speed[f] for f in range(TIGHT[2] - 5, TIGHT[2] + 6)) > 0.1
        assert blended.distance[TIGHT[2]] <= 0.03
        assert _problems(modules, arm6) == {"B": [], "C": [], "D": []}

    @pytest.mark.parametrize(
        "corner",
        [("B", TWO_LINES, 0.06), ("C", None, 0.06)],
        ids=["two lines", "into a joint move"],
    )
    def test_a_small_blend_is_kept_within_and_at_speed(
        self, arm6, builder, modules, corner  # noqa: F811
    ):
        """5 mm. Without the sphere on the waypoint's frame, the tool passed C
        20.7 mm away; without its speed kept, it slowed to 0.028 m/s there, and
        between the lines a joint reached its acceleration limit; with the pull
        rounded over 0.1% of the radius, a joint reached its limits."""
        import bpy

        name, moves, slowest = corner
        _job(builder, arm6, TIGHT, moves) if moves else _job(builder, arm6, TIGHT)
        _motion(arm6, name).blend = 0.005
        assert "FINISHED" in bpy.ops.kinema.optimize_motion()
        frame = TIGHT[1] if name == "B" else TIGHT[2]
        near = _tool_near(modules, arm6, name, frame)
        assert min(near.speed[f] for f in range(frame - 5, frame + 6)) > slowest
        assert {row.name: row for row in arm6.kinema_motion_check}[name].passed <= 0.005
        assert _problems(modules, arm6) == {"B": [], "C": [], "D": []}

    def test_a_blend_changed_after_generating_needs_no_generating_again(
        self, arm6, builder, modules  # noqa: F811
    ):
        """Generate Motion keys no blend, so changing one leaves its keys current;
        the Motion Check measured without it is out of date."""
        import bpy

        panel = modules("ui.panel")
        _job(builder, arm6, TIGHT)
        assert not panel.check_outdated(arm6, bpy.context.scene), "precondition: current"
        _motion(arm6, "C").blend = 0.03
        assert panel.check_outdated(arm6, bpy.context.scene)
        assert "FINISHED" in bpy.ops.kinema.optimize_motion()
        assert not panel.check_outdated(arm6, bpy.context.scene)
        assert {row.name: row for row in arm6.kinema_motion_check}["C"].passed >= 0.0

    def test_the_check_says_how_close_a_blend_passed(self, arm6, builder, modules):  # noqa: F811
        """Straight from Generate Motion, the tool meets the waypoint: 0 mm."""
        import bpy

        from .test_optimize import _teach

        _teach(builder, arm6, TIGHT)
        _motion(arm6, "C").blend = 0.03
        assert "FINISHED" in bpy.ops.kinema.generate_motion()
        row = {row.name: row for row in arm6.kinema_motion_check}["C"]
        assert row.passed == pytest.approx(0.0, abs=1e-6)
        assert modules("ui.panel").blend_lines(row) == [
            "Blended within 30.0 mm: passed 0.0 mm from its waypoint"
        ]


class TestStopping:
    def test_optimize_motion_brings_the_tool_to_rest_on_a_stop(
        self, arm6, builder, modules  # noqa: F811
    ):
        """Generate Motion runs a line through C at full speed, which the check
        flags; Optimize Motion stops the tool there, under 1 mm/s either side."""
        import bpy

        from .test_optimize import _teach

        _teach(builder, arm6, TIGHT, TWO_LINES)
        _motion(arm6, "B").stop = True
        assert "FINISHED" in bpy.ops.kinema.generate_motion()
        assert any("doesn't stop" in p for p in _problems(modules, arm6)["B"])
        assert "FINISHED" in bpy.ops.kinema.optimize_motion()
        row = {row.name: row for row in arm6.kinema_motion_check}["B"]
        assert 0.0 <= row.stop_speed < 1e-3
        assert _problems(modules, arm6) == {"B": [], "C": [], "D": []}


class TestSettings:
    def test_a_new_motion_starts_with_the_preferences_blend_radius(
        self, arm6, modules, monkeypatch  # noqa: F811
    ):
        api = modules("api")
        monkeypatch.setattr(modules("prefs").get_prefs(), "blend_radius", 0.025)
        api.add_waypoint(arm6, "P", np.zeros(6))
        api.add_waypoint(arm6, "Q", np.full(6, 0.1))
        assert api.add_motion(arm6, "P", "Q", 1, 20).blend == pytest.approx(0.025)
        assert api.add_motion(arm6, "Q", "P", 20, 40, blend=0.0).blend == 0.0

    def test_the_api_sets_and_reads_a_blend_and_a_stop(self, arm6, modules):  # noqa: F811
        api = modules("api")
        api.add_waypoint(arm6, "P", np.zeros(6))
        api.add_waypoint(arm6, "Q", np.full(6, 0.1))
        added = api.add_motion(arm6, "P", "Q", 1, 20, blend=0.01, stop=True)
        assert (added.blend, added.stop) == (pytest.approx(0.01), True)
        assert api.motions(arm6) == [added]
        with pytest.raises(api.Error, match="0 or more"):
            api.add_motion(arm6, "Q", "P", 20, 40, blend=-0.01)

    def test_the_motions_panel_shows_the_blend_and_the_stop(self, arm6, modules):  # noqa: F811
        import bpy

        api, panel = modules("api"), modules("ui.panel")
        api.add_waypoint(arm6, "P", np.zeros(6))
        api.add_waypoint(arm6, "Q", np.full(6, 0.1))
        api.add_motion(arm6, "P", "Q", 1, 20)
        calls = []
        panel.KINEMA_PT_motions.draw(types.SimpleNamespace(layout=_Layout(calls)), bpy.context)
        shown = [args[1] for name, args, _ in calls if name == "prop" and len(args) > 1]
        assert "blend" in shown and "stop" in shown
