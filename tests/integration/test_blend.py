"""Blending a motion into the next one, and stopping at its end, in Optimize Motion (#205).

A motion's Blend radius lets Optimize Motion cut the corner at its end waypoint
instead of meeting it: within the radius, a line doesn't hold the tool, which
keeps its speed. Stop brings the tool to rest on the waypoint instead. Generate
Motion keys no blend, and of Stop only the joint keys at the waypoint, flat; the
Motion Check measures both.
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

    def test_a_long_blend_does_not_send_the_tool_racing_then_stall_it_on_the_line(
        self, arm6, builder, modules  # noqa: F811
    ):
        """Blend halfway along B-C. The surge and stall were around frames
        91 and 100, well past the frames around B (61) checked for a corner."""
        import bpy

        _job(builder, arm6, TIGHT, TWO_LINES)
        _motion(arm6, "B").blend = 0.13  # capped at half of B-C (258 mm)
        assert "FINISHED" in bpy.ops.kinema.optimize_motion()
        middle = (TIGHT[1] + TIGHT[2]) // 2
        near = _tool_near(modules, arm6, "B", middle)
        assert near.distance[middle - AROUND] < 0.129 < near.distance[middle + AROUND]
        # Mean speed on B-C is 0.129 m/s. Before the fix it peaked at
        # 0.374 m/s and fell below 0.001 m/s without triggering Motion Check.
        assert min(near.speed.values()) > 0.05
        assert max(near.speed.values()) < 0.23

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

    def test_a_move_blended_at_both_ends_keeps_each_blends_speed(
        self, arm6, builder, modules  # noqa: F811
    ):
        """B to C blends into from B and on into C: within B's blend it keeps
        B's speed, and within C's, C's, not whichever was laid down last. B to C
        is quickest, so each blend keeps to a different neighbour's speed."""
        import bpy

        optimize = modules("ops.optimize")
        frames = (1, 61, 81, 166)
        _job(builder, arm6, frames, TWO_LINES)
        _motion(arm6, "B").blend = _motion(arm6, "C").blend = 0.02
        lines = optimize.prepare(bpy.context, arm6).problem.lines
        keep = lines.keep
        a, b, c, d = (frame - frames[0] for frame in frames)
        # A is still an exact line end. Blending at B and C only changes
        # how strongly the tool slows down around those corners.
        trajectory = modules("solver.trajectory")
        assert lines.corner[a] == trajectory.CORNER_WEIGHT
        assert lines.corner[b] == lines.corner[c] == trajectory.FAST_CORNER_WEIGHT
        assert lines.corner[d] == 0.0
        at_b, at_c = keep[b, 1], keep[c + 1, 0]
        assert at_b > 0.0 and at_c > 0.0
        assert at_b != pytest.approx(at_c), "precondition: the blends keep different speeds"
        assert np.all(keep[a + 1 : b + 1, 1] == at_b)  # A to B, into B
        assert np.all(keep[b + 1 : c + 1, 0] == at_b)  # B to C, out of B
        assert np.all(keep[b + 1 : c + 1, 1] == at_c)  # B to C, into C
        assert np.all(keep[c + 1 : d + 1, 0] == at_c)  # C to D, out of C

    def test_a_blend_does_not_relax_the_other_end_of_a_short_line(
        self, arm6, builder, modules  # noqa: F811
    ):
        import bpy

        trajectory = modules("solver.trajectory")
        frames = (1, 61, 61 + trajectory.CORNER_FRAMES, 166)
        _job(builder, arm6, frames, TWO_LINES)
        _motion(arm6, "B").blend = 0.02
        lines = modules("ops.optimize").prepare(bpy.context, arm6).problem.lines
        assert lines.corner[frames[1] - frames[0]] == trajectory.FAST_CORNER_WEIGHT
        assert lines.corner[frames[2] - frames[0]] == trajectory.CORNER_WEIGHT

    def test_a_blends_speed_on_an_object_that_moves_is_its_mean(self, modules):  # noqa: F811
        """Waypoints 0.1 m apart that close to 0.01 m on one frame of eleven: the
        speed a blend keeps is from how far apart they are on average, not at
        their nearest, which would let the tool slow through it."""
        from mathutils import Matrix

        waypoints = modules("ops.waypoints")
        apart = {frame: 0.1 for frame in range(1, 12)} | {6: 0.01}

        class Placement:
            def pose(self, waypoint, frame):
                return Matrix.Translation((apart[frame] if waypoint == "end" else 0.0, 0, 0))

        span = types.SimpleNamespace(start="start", end="end", start_frame=1, end_frame=11)
        assert waypoints.span_length(span, Placement()) == pytest.approx(0.01)
        assert waypoints.span_length(span, Placement(), mean=True) == pytest.approx(1.01 / 11)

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

    def test_a_stop_ticked_after_generating_needs_generating_again(
        self, arm6, builder, modules  # noqa: F811
    ):
        """Generate Motion brings joints to rest at a stop, and Optimize Motion
        keeps its keys for the joints it holds: ticked since, they're out of date."""
        import bpy

        waypoints = modules("ops.waypoints")
        _job(builder, arm6, TIGHT)
        job = waypoints.job_signature(arm6, blending=False)
        _motion(arm6, "B").stop = True
        # A strip is still told as its motion's by the job, which a stop leaves.
        assert waypoints.job_signature(arm6, blending=False) == job
        with pytest.raises(RuntimeError, match="Generate Motion again"):
            bpy.ops.kinema.optimize_motion()
        assert "FINISHED" in bpy.ops.kinema.generate_motion()
        _motion(arm6, "B").stop = False
        with pytest.raises(RuntimeError, match="Stop is ticked or unticked"):
            bpy.ops.kinema.optimize_motion()

    def test_a_job_generated_before_stops_were_recorded_is_told_so(
        self, arm6, builder, modules  # noqa: F811
    ):
        """Generated with Stop ticked, before Generate Motion stored its stops:
        its held joints don't rest there, and the refusal says why."""
        import bpy

        _job(builder, arm6, TIGHT)
        _motion(arm6, "B").stop = True
        assert "FINISHED" in bpy.ops.kinema.generate_motion()
        arm6.kinema_generated_stops = ""
        with pytest.raises(RuntimeError, match="older than Generate Motion bringing joints"):
            bpy.ops.kinema.optimize_motion()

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
        # Outside the blend on its frame, the check flags it, and the line
        # saying it blended within it is gone.
        row.reached = 0.05
        assert modules("ui.panel").blend_lines(row) == []
        assert any("outside its 30.0 mm blend" in p for p in _problems(modules, arm6)["C"])


#: A line whose wrist turns past its limit 6 frames short of B, inside a 40 mm
#: blend there: (frame, joint values, move into it).
WRIST_PAST_ITS_LIMIT = (
    (1, (0.0, -0.6, 1.0, 0.0, 0.6, 2.4), None),
    (91, (0.12, -0.6, 1.0, 0.0, 0.6, -3.08), "LINEAR"),
    (181, (0.33, -0.6, 1.0, 0.0, 0.6, 2.4), "JOINT"),
)


class TestLimitsInsideABlend:
    def test_a_line_into_a_limit_only_inside_its_blend_is_optimized(
        self, arm6, builder, modules  # noqa: F811
    ):
        """Optimize Motion refuses a line that runs a joint into its limit, but
        not where that is inside the blend, where the line doesn't hold."""
        import bpy

        from .test_optimize import _set_q

        ik_name = arm6[builder.PROP_IK_BONE]
        tcp = arm6.get(builder.PROP_TCP_BONE) or builder.TCP_BONE
        for index, (frame, values, move) in enumerate(WRIST_PAST_ITS_LIMIT):
            bpy.context.scene.frame_set(frame)
            _set_q(builder, arm6, np.array(values))
            arm6.pose.bones[ik_name].matrix = arm6.pose.bones[tcp].matrix.copy()
            bpy.context.view_layer.update()
            assert "FINISHED" in bpy.ops.kinema.add_waypoint(name="ABC"[index])
            if move:
                arm6.kinema_motions[-1].move = move
        assert "FINISHED" in bpy.ops.kinema.generate_motion()
        waypoints = modules("ops.waypoints")
        plan = waypoints.job_plan(arm6).spans
        placement = waypoints.place_job(bpy.context, arm6, plan)
        limited = waypoints.lines_into_limits(arm6, plan, placement)
        assert [(span.label, frame) for span, _, frame, _ in limited] == [("B", 85)], (
            "precondition: the line runs into a limit inside the blend"
        )
        exact = bpy.ops.kinema.optimize_motion
        with pytest.raises(RuntimeError, match="joint6"):
            exact()
        _motion(arm6, "B").blend = 0.04
        assert "FINISHED" in bpy.ops.kinema.optimize_motion()
        row = {row.name: row for row in arm6.kinema_motion_check}["B"]
        assert 0.0 <= row.reached <= 0.04
        assert _problems(modules, arm6) == {"B": [], "C": []}


class TestStopping:
    def test_optimize_motion_brings_the_tool_to_rest_on_a_stop(
        self, arm6, builder, modules  # noqa: F811
    ):
        """Generate Motion runs the line from A through B at full speed, which the
        check flags; Optimize Motion stops the tool at B, under 1 mm/s either side."""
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

    def test_a_blend_and_a_stop_cant_be_keyed(self, arm6, modules):  # noqa: F811
        """Read once for the whole job: keyed, it would plan differently from
        wherever the playhead stood."""
        api = modules("api")
        api.add_waypoint(arm6, "P", np.zeros(6))
        api.add_waypoint(arm6, "Q", np.full(6, 0.1))
        api.add_motion(arm6, "P", "Q", 1, 20)
        motion = arm6.kinema_motions[0]
        for name in ("blend", "stop"):
            assert not motion.bl_rna.properties[name].is_animatable, name
            with pytest.raises(TypeError):
                motion.keyframe_insert(name, frame=1)

    def test_the_api_sets_and_reads_a_blend_and_a_stop(self, arm6, modules):  # noqa: F811
        api = modules("api")
        api.add_waypoint(arm6, "P", np.zeros(6))
        api.add_waypoint(arm6, "Q", np.full(6, 0.1))
        added = api.add_motion(arm6, "P", "Q", 1, 20, blend=0.01, stop=True)
        assert (added.blend, added.stop) == (pytest.approx(0.01), True)
        assert api.motions(arm6) == [added]
        for wrong, says in ((-0.01, "0 or more"), (float("inf"), "finite"), ("far", "number")):
            with pytest.raises(api.Error, match=says):
                api.add_motion(arm6, "Q", "P", 20, 40, blend=wrong)
        assert len(api.motions(arm6)) == 1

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
