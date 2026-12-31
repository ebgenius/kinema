"""The curve Generate Motion keys a joint move on (#180). Needs a real ``bpy``.

The claims:

* a joint move plays within the timing Resolve Overlaps sizes it for -- at
  most 1.5 times its average speed, and 6 times its change over its duration
  squared -- also where it carries speed into a longer move the same way;
* two even moves the same way pass their waypoint without stopping, as they
  did on Blender's own handles;
* a motion with Stop ticked, or a joint that turns back, comes to rest at the
  waypoint, and so does the joint move across a gap at both its ends;
* Blender's Default Interpolation doesn't reach the keys;
* a key outside the job, or one belonging only to lines, is left as Blender keys it.
"""

from __future__ import annotations

import importlib

import pytest

from ..conftest import requires_bpy

pytestmark = requires_bpy

FPS = 24
A = [0.0, -0.6, 1.2, 0.0, 0.6, 0.0]
B = [0.6, -0.5, 1.1, 0.1, 0.5, 0.0]
C = [1.2, -0.4, 1.0, 0.2, 0.4, 0.0]
#: Joint 1 a tenth of a radian from A, so the move from A is short and slow
#: beside the one on to C.
NEAR = [0.1, -0.5, 1.1, 0.1, 0.5, 0.0]
#: How finely a curve is sampled, in frames.
STEP = 0.1
#: A joint at rest, in rad/s. Sampled across a stop, the slope reads its
#: acceleration times half a step: 0.004 rad/s here, against 0.9 passing through.
AT_REST = 0.01


@pytest.fixture
def api(addon):
    return importlib.import_module(f"{addon.__name__}.api")


@pytest.fixture
def arm6(addon, fixture_dir, clean_scene):
    import bpy

    render = bpy.context.scene.render
    was = render.fps, render.fps_base
    render.fps, render.fps_base = FPS, 1.0
    assert "FINISHED" in bpy.ops.kinema.build_robot(filepath=str(fixture_dir / "arm6.urdf"))
    rig = bpy.context.view_layer.objects.active
    manager = importlib.import_module(f"{addon.__name__}.solver.manager")
    rig.kinema_solver_mode = manager.MODE_NUMPY  # The same keys; no compile.
    yield rig
    render.fps, render.fps_base = was


def _curve(addon, rig, joint: int = 0):
    """The curve Generate keys joint ``joint`` on."""
    ik = importlib.import_module(f"{addon.__name__}.ops.ik")
    builder = importlib.import_module(f"{addon.__name__}.rig.builder")
    path, index = ik.joint_channel(builder.joint_bones(rig)[joint])
    return next(
        curve
        for container in ik.own_fcurve_containers(rig)
        for curve in container
        if curve.data_path == path and curve.array_index == index
    )


def _speed(curve, frame: float) -> float:
    """The curve's slope at ``frame``, per second."""
    return (curve.evaluate(frame + STEP / 2) - curve.evaluate(frame - STEP / 2)) / STEP * FPS


def _peaks(curve, first: int, last: int) -> tuple[float, float]:
    """The fastest speed and hardest acceleration over ``first``-``last``, sampled
    every :data:`STEP` frames inside them."""
    count = round((last - first) / STEP)
    values = [curve.evaluate(first + i * STEP) for i in range(count + 1)]
    speeds = [(b - a) / STEP * FPS for a, b in zip(values, values[1:], strict=False)]
    bends = [abs(b - a) / STEP * FPS for a, b in zip(speeds, speeds[1:], strict=False)]
    return max(abs(s) for s in speeds), max(bends)


def _within_timing(curve, first: int, last: int, change: float) -> None:
    seconds = (last - first) / FPS
    speed, bend = _peaks(curve, first, last)
    assert speed <= 1.5 * abs(change) / seconds * 1.001, (
        f"frames {first}-{last}: {speed / (abs(change) / seconds):.3f} times its average speed"
    )
    assert bend <= 6.0 * abs(change) / seconds**2 * 1.01, (
        f"frames {first}-{last}: {bend / (abs(change) / seconds**2):.2f} times change/duration²"
    )


class TestThroughAWaypoint:
    def test_a_short_move_into_a_longer_one_keeps_to_its_timing(self, addon, api, arm6):
        """On Blender's Auto Clamped handles the short move peaked at 1.72 times
        its average speed, past the 1.5 a joint move is timed for."""
        api.add_waypoint(arm6, "a", A)
        api.add_waypoint(arm6, "near", NEAR)
        api.add_waypoint(arm6, "c", C)
        api.add_motion(arm6, "a", "near", 1, 9, name="short")
        api.add_motion(arm6, "near", "c", 9, 49, name="long")
        assert api.generate(arm6).done
        curve = _curve(addon, arm6)
        assert abs(_speed(curve, 9)) > 0.1, "precondition: it carries on through 'near'"
        _within_timing(curve, 1, 9, 0.1)
        _within_timing(curve, 9, 49, 1.1)

    def test_a_run_of_even_moves_keeps_blenders_steady_pace(self, addon, api, arm6):
        """Joint 1 0.55 rad every 6 frames: Blender's handles keep it near steady,
        at 95% of its 3.15 rad/s at the most. Each key at the most a move's timing
        allows, it slowed and sped up at each, to 104%."""
        for index, value in enumerate((0.0, 0.55, 1.10, 1.65, 2.20)):
            api.add_waypoint(arm6, f"w{index}", [value, *A[1:]])
        for index, frame in enumerate((1, 7, 13, 19)):
            api.add_motion(arm6, f"w{index}", f"w{index + 1}", frame, frame + 6)
        report = api.generate(arm6)
        assert report.done, report
        assert report.flagged == 0, report.message
        assert max(row.speed_ratio for row in arm6.kinema_motion_check) <= 1.0

    def test_in_a_strip_tweaked_in_the_nla_it_is_the_strips_time(self, addon, api, arm6):
        """A strip of the user's at frame 101, tweaked: the keys land in its own
        time, 100 frames earlier, and are shaped there."""
        import bpy

        builder = importlib.import_module(f"{addon.__name__}.rig.builder")
        wrist = builder.joint_bones(arm6)[5]
        for frame in (1, 150):
            wrist.rotation_euler[1] = 0.0
            wrist.keyframe_insert("rotation_euler", index=1, frame=frame)
        anim = arm6.animation_data
        track = anim.nla_tracks.new()
        strip = track.strips.new("mine", 101, anim.action)
        anim.action = None
        anim.nla_tracks.active = track
        track.select = strip.select = True
        anim.use_tweak_mode = True
        to_action = lambda f: anim.nla_tweak_strip_time_to_scene(float(f), invert=True)  # noqa: E731
        assert to_action(109) == pytest.approx(9.0), "precondition: 100 frames on"
        api.add_waypoint(arm6, "a", A)
        api.add_waypoint(arm6, "near", NEAR)
        api.add_waypoint(arm6, "c", C)
        api.add_motion(arm6, "a", "near", 101, 109, name="short")
        api.add_motion(arm6, "near", "c", 109, 149, name="long")
        assert api.generate(arm6).done
        assert bpy.context.object.animation_data.use_tweak_mode, "precondition: still tweaked"
        curve = _curve(addon, arm6)
        assert abs(_speed(curve, 9)) > 0.1, "precondition: it carries on through 'near'"
        _within_timing(curve, 1, 9, 0.1)
        _within_timing(curve, 9, 49, 1.1)

    def test_two_even_moves_the_same_way_pass_without_stopping(self, addon, api, arm6):
        api.add_waypoint(arm6, "a", A)
        api.add_waypoint(arm6, "b", B)
        api.add_waypoint(arm6, "c", C)
        api.add_motion(arm6, "a", "b", 1, 25)
        api.add_motion(arm6, "b", "c", 25, 49)
        assert api.generate(arm6).done
        curve = _curve(addon, arm6)
        # 0.6 rad in a second each: through 'b' at 1.5 times that, as fast as
        # the eased curve goes halfway, and no faster.
        assert _speed(curve, 25) == pytest.approx(0.9, rel=1e-3)
        _within_timing(curve, 1, 25, 0.6)
        _within_timing(curve, 25, 49, 0.6)
        assert curve.evaluate(25) == pytest.approx(0.6, abs=1e-6), "it meets the waypoint"

    def test_a_motion_that_stops_brings_the_joints_to_rest(self, addon, api, arm6):
        api.add_waypoint(arm6, "a", A)
        api.add_waypoint(arm6, "b", B)
        api.add_waypoint(arm6, "c", C)
        api.add_motion(arm6, "a", "b", 1, 25, stop=True)
        api.add_motion(arm6, "b", "c", 25, 49)
        assert api.generate(arm6).done
        assert _speed(_curve(addon, arm6), 25) == pytest.approx(0.0, abs=AT_REST)

    def test_a_joint_that_turns_back_comes_to_rest(self, addon, api, arm6):
        api.add_waypoint(arm6, "a", A)
        api.add_waypoint(arm6, "b", B)
        api.add_motion(arm6, "a", "b", 1, 25, name="out")
        api.add_motion(arm6, "b", "a", 25, 49, name="back")
        assert api.generate(arm6).done
        curve = _curve(addon, arm6)
        assert _speed(curve, 25) == pytest.approx(0.0, abs=AT_REST)
        _within_timing(curve, 1, 25, 0.6)


    def test_the_joint_move_across_a_gap_stops_at_both_ends(self, addon, api, arm6):
        """Its keys are flat though the moves either side go on the same way:
        Resolve Overlaps sizes it stopping at each end."""
        api.add_waypoint(arm6, "a", A)
        api.add_waypoint(arm6, "b", B)
        api.add_waypoint(arm6, "c", C)
        api.add_waypoint(arm6, "far", [1.8, -0.3, 0.9, 0.3, 0.3, 0.0])
        api.add_motion(arm6, "a", "b", 1, 25, name="in")
        api.add_motion(arm6, "c", "far", 45, 69, name="out")
        report = api.generate(arm6)
        assert report.done, report
        assert "joint move" in report.message, "precondition: a joint move across the gap"
        curve = _curve(addon, arm6)
        for frame in (25, 45):
            assert _speed(curve, frame) == pytest.approx(0.0, abs=AT_REST), frame
        _within_timing(curve, 25, 45, 0.6)


class TestKeys:
    @pytest.mark.parametrize("preference", ["CONSTANT", "LINEAR"])
    def test_default_interpolation_doesnt_reach_them(self, addon, api, arm6, preference):
        """Python's keyframe_insert ignores the preference; the keys are given
        their curve all the same, should that ever change: as with the default."""
        import bpy

        api.add_waypoint(arm6, "a", A)
        api.add_waypoint(arm6, "b", B)
        api.add_motion(arm6, "a", "b", 1, 25)

        def keyed():
            assert api.generate(arm6).done
            return [
                (p.interpolation, tuple(p.co), tuple(p.handle_left), tuple(p.handle_right))
                for p in _curve(addon, arm6).keyframe_points
            ]

        edit = bpy.context.preferences.edit
        was = edit.keyframe_new_interpolation_type
        assert was == "BEZIER", "precondition: the default"
        default = keyed()
        edit.keyframe_new_interpolation_type = preference
        try:
            assert keyed() == default
        finally:
            edit.keyframe_new_interpolation_type = was
        assert {key[0] for key in default} == {"BEZIER"}
        _within_timing(_curve(addon, arm6), 1, 25, 0.6)

    def test_the_gap_move_into_a_line_stops_at_its_end(self, addon, api, arm6):
        api.add_ik_target(arm6)
        api.add_waypoint(arm6, "a", A)
        api.add_waypoint(arm6, "b", B)
        api.add_waypoint(arm6, "c", C)
        api.add_waypoint(arm6, "near", NEAR)
        api.add_motion(arm6, "a", "near", 1, 25, name="in")
        api.add_motion(arm6, "b", "c", 45, 69, move="LINEAR", name="line")
        report = api.generate(arm6)
        assert report.done, report
        assert "joint move" in report.message, "precondition: a joint move across the gap"
        curve = _curve(addon, arm6)
        start = next(point for point in curve.keyframe_points if point.co[0] == 45)
        assert start.handle_left[1] == pytest.approx(start.co[1], abs=1e-6)
        _within_timing(curve, 25, 45, 0.5)

    def test_a_stop_where_a_line_starts_is_kept(self, addon, api, arm6):
        """The joint move into the line comes to rest at its waypoint all the same."""
        api.add_ik_target(arm6)
        api.add_waypoint(arm6, "a", A)
        api.add_waypoint(arm6, "b", B)
        api.add_waypoint(arm6, "c", C)
        api.add_motion(arm6, "a", "b", 1, 25, stop=True)
        api.add_motion(arm6, "b", "c", 25, 49, move="LINEAR")
        assert api.generate(arm6).done
        curve = _curve(addon, arm6)
        stop = next(point for point in curve.keyframe_points if point.co[0] == 25)
        assert stop.handle_left[1] == pytest.approx(stop.co[1], abs=1e-6)
        arriving = (curve.evaluate(25) - curve.evaluate(25 - STEP)) / STEP * FPS
        assert arriving == pytest.approx(0.0, abs=AT_REST)

    @pytest.mark.parametrize("line_first", [False, True])
    def test_a_line_shares_a_shaped_key_with_a_joint_move(self, addon, api, arm6, line_first):
        api.add_ik_target(arm6)
        api.add_waypoint(arm6, "a", A)
        api.add_waypoint(arm6, "b", B)
        api.add_waypoint(arm6, "c", C)
        api.add_motion(arm6, "a", "b", 1, 25, move="LINEAR" if line_first else "JOINT")
        api.add_motion(arm6, "b", "c", 25, 49, move="JOINT" if line_first else "LINEAR")
        assert api.generate(arm6).done
        curve = _curve(addon, arm6)
        keys = {int(point.co[0]): point for point in curve.keyframe_points}
        first, last = (25, 49) if line_first else (1, 25)
        for frame in (first, last):
            assert keys[frame].handle_left_type == keys[frame].handle_right_type == "FREE"
        boundary = keys[25]
        assert boundary.handle_left[1] == pytest.approx(boundary.co[1], abs=1e-6)
        assert boundary.handle_right[1] == pytest.approx(boundary.co[1], abs=1e-6)
        outer = keys[1 if line_first else 49]
        assert outer.handle_left_type == outer.handle_right_type == "AUTO_CLAMPED"
        _within_timing(curve, first, last, 0.6)

    def test_one_outside_the_job_is_left_as_it_is(self, addon, api, arm6):
        builder = importlib.import_module(f"{addon.__name__}.rig.builder")
        ik = importlib.import_module(f"{addon.__name__}.ops.ik")
        bone = builder.joint_bones(arm6)[0]
        bone.rotation_euler[1] = 1.0
        ik.key_joint_value(bone, 100)
        point = next(p for p in _curve(addon, arm6).keyframe_points if p.co[0] == 100)
        point.interpolation = "LINEAR"
        point.handle_left_type = point.handle_right_type = "VECTOR"
        _curve(addon, arm6).update()
        api.add_waypoint(arm6, "a", A)
        api.add_waypoint(arm6, "b", B)
        api.add_motion(arm6, "a", "b", 1, 25)
        assert api.generate(arm6).done
        point = next(p for p in _curve(addon, arm6).keyframe_points if p.co[0] == 100)
        assert (point.interpolation, point.handle_left_type, point.handle_right_type) == (
            "LINEAR", "VECTOR", "VECTOR",
        )
        assert point.co[1] == pytest.approx(1.0)
        # The job ends at rest, though the key past it goes on the same way.
        end = next(p for p in _curve(addon, arm6).keyframe_points if p.co[0] == 25)
        assert end.handle_right[1] == pytest.approx(end.co[1], abs=1e-6)
