"""Resolve Overlaps (#133): motions that overlap in time pushed back. Needs a real ``bpy``.

The claims:

* the later motion, and every motion after it, moves later by the overlap, and
  the job then generates and checks with nothing flagged;
* where the later motion starts at another waypoint, the joint move across gets
  as few frames as the joints' speed limits allow, and plays within them, as
  the Motion Check measures it -- from the joint values Generate keys, where a
  marker was dragged since teaching too;
* a motion isn't pushed past Blender's last frame;
* an overlap made by moving a strip in the NLA editor is seen, and resolved
  from the frames the strip plays;
* mimic joints count, by their multipliers.
"""

from __future__ import annotations

import importlib

import pytest

from ..conftest import requires_bpy

pytestmark = requires_bpy

HOME = [0.0, -0.6, 1.2, 0.0, 0.6, 0.0]
AWAY = [0.5, -0.4, 1.0, 0.2, 0.5, -0.3]
OTHER = [-0.6, -0.8, 1.4, -0.4, 0.8, 0.9]


@pytest.fixture
def api(addon):
    return importlib.import_module(f"{addon.__name__}.api")


@pytest.fixture
def job(addon):
    return importlib.import_module(f"{addon.__name__}.ops.waypoints")


@pytest.fixture
def prefs(addon):
    found = importlib.import_module(f"{addon.__name__}.prefs").get_prefs()
    was = found.job_as_strips
    yield found
    found.job_as_strips = was


@pytest.fixture
def arm6(addon, fixture_dir, clean_scene):
    import bpy

    assert "FINISHED" in bpy.ops.kinema.build_robot(filepath=str(fixture_dir / "arm6.urdf"))
    rig = bpy.context.view_layer.objects.active
    manager = importlib.import_module(f"{addon.__name__}.solver.manager")
    rig.kinema_solver_mode = manager.MODE_NUMPY  # The same rule; no compile.
    return rig


def _frames(api, rig) -> dict:
    return {m.name: (m.frame_start, m.frame_end) for m in api.motions(rig)}


def _row(rig, name):
    return next(row for row in rig.kinema_motion_check if row.name == name)


class TestPushedBack:
    def test_the_later_motions_move_and_the_job_generates(self, api, arm6):
        api.add_waypoint(arm6, "home", HOME)
        api.add_waypoint(arm6, "away", AWAY)
        api.add_motion(arm6, "home", "away", 1, 25, name="out")
        api.add_motion(arm6, "away", "home", 20, 44, name="back")
        api.add_motion(arm6, "home", "away", 50, 74, name="again")
        assert not api.generate(arm6).done, "precondition: refused for the overlap"

        report = api.resolve_overlaps(arm6)
        assert (report.done, report.level) == (True, "INFO"), report
        assert _frames(api, arm6) == {"out": (1, 25), "back": (25, 49), "again": (55, 79)}
        generated = api.generate(arm6)
        assert (generated.done, generated.flagged) == (True, 0), generated

    def test_nothing_overlapping_is_left_as_it_is(self, api, arm6):
        api.add_waypoint(arm6, "home", HOME)
        api.add_waypoint(arm6, "away", AWAY)
        api.add_motion(arm6, "home", "away", 1, 25, name="out")
        api.add_motion(arm6, "away", "home", 25, 49, name="back")
        report = api.resolve_overlaps(arm6)
        assert (report.done, report.message) == (False, "No motions overlap")
        assert _frames(api, arm6) == {"out": (1, 25), "back": (25, 49)}

    def test_the_operator_says_what_it_moved(self, api, arm6):
        import bpy

        api.add_waypoint(arm6, "home", HOME)
        api.add_waypoint(arm6, "away", AWAY)
        api.add_motion(arm6, "home", "away", 1, 25, name="out")
        api.add_motion(arm6, "away", "home", 10, 34, name="back")
        assert "FINISHED" in bpy.ops.kinema.resolve_overlaps()
        assert _frames(api, arm6)["back"] == (25, 49)
        assert "CANCELLED" in bpy.ops.kinema.resolve_overlaps(), "nothing left to resolve"


@pytest.fixture
def at_24_fps():
    """The frame rate the numbers are for, whatever an earlier test left."""
    import bpy

    render = bpy.context.scene.render
    was = render.fps, render.fps_base
    render.fps, render.fps_base = 24, 1.0
    yield
    render.fps, render.fps_base = was


@pytest.mark.usefixtures("at_24_fps")
class TestTheJointMoveAcross:
    def _job(self, api, rig):
        api.add_waypoint(rig, "home", HOME)
        api.add_waypoint(rig, "away", AWAY)
        api.add_waypoint(rig, "other", OTHER)
        api.add_motion(rig, "home", "away", 1, 25, name="out")
        api.add_motion(rig, "other", "home", 10, 40, name="in")

    def test_it_gets_the_frames_its_speed_limits_need(self, api, arm6, job):
        self._job(api, arm6)
        report = api.resolve_overlaps(arm6)
        assert report.done, report
        # arm6's joint 6 turns 1.2 rad, at 3.2 rad/s: eased, 1.5 x 1.2 / 3.2 s,
        # which is 13.5 frames at 24 fps, so 14.
        assert _frames(api, arm6)["in"] == (25 + 14, 25 + 14 + 30)
        assert "from 'away' to 'other' takes frames 25-39" in report.message

    def test_it_plays_within_the_joints_speed_limits(self, api, arm6):
        """As the Motion Check measures the job generated, the joint move across
        is within every joint's speed limit, and not by a frame to spare."""
        self._job(api, arm6)
        assert api.resolve_overlaps(arm6).done
        generated = api.generate(arm6)
        assert (generated.done, generated.flagged) == (True, 0), generated
        across = _row(arm6, "to other")
        assert across.speed_joint, "precondition: its speed was measured"
        assert across.speed_ratio <= 1.0 + 1e-4, across.speed_ratio
        assert across.speed_ratio > 14 / 15, (
            f"{across.speed_ratio}: a frame fewer would still be within the limit"
        )


def _waypoint(rig, name):
    return next(w for w in rig.kinema_waypoints if w.name == name)


@pytest.mark.usefixtures("at_24_fps")
class TestADraggedMarker:
    """The joint move across is timed from the joint values Generate keys, not
    those taught: a marker dragged since teaching keys others."""

    def test_the_joint_move_to_it_is_timed_from_where_it_is_now(self, api, arm6, job):
        api.add_waypoint(arm6, "home", HOME)
        api.add_waypoint(arm6, "away", AWAY)
        api.add_waypoint(arm6, "there", OTHER)
        # Taught where 'away' is, then its marker dragged to where 'there' is:
        # timed from what was taught, the joint move to it would get one frame.
        api.add_waypoint(arm6, "other", AWAY)
        other = _waypoint(arm6, "other")
        other.marker.matrix_basis = _waypoint(arm6, "there").marker.matrix_basis.copy()
        assert job.marker_has_moved(other), "precondition: dragged"
        assert job._joint_move_frames(arm6, 24.0)(
            _waypoint(arm6, "away").uid, other.uid
        ) == 1, "precondition: as taught, nothing moves"
        api.add_motion(arm6, "home", "away", 1, 25, name="out")
        api.add_motion(arm6, "other", "home", 10, 40, name="in")

        assert api.resolve_overlaps(arm6).done
        first, last = _frames(api, arm6)["in"]
        frames = first - 25
        assert frames > 1 and last - first == 30, (first, last)
        generated = api.generate(arm6)
        assert (generated.done, generated.flagged) == (True, 0), generated
        across = _row(arm6, "to other")
        assert across.speed_joint, "precondition: its speed was measured"
        assert across.speed_ratio <= 1.0 + 1e-4, across.speed_ratio
        assert across.speed_ratio > (frames - 1) / frames, (frames, across.speed_ratio)

    def test_one_unparented_then_dragged_is_caught_up_first(self, api, arm6, job):
        """Its parent cleared by hand: Generate puts it back on the robot where it
        now is, before anything else, and Resolve Overlaps does the same."""
        api.add_waypoint(arm6, "home", HOME)
        api.add_waypoint(arm6, "away", AWAY)
        api.add_waypoint(arm6, "there", OTHER)
        api.add_waypoint(arm6, "other", AWAY)
        marker = _waypoint(arm6, "other").marker
        world = _waypoint(arm6, "there").marker.matrix_world.copy()
        marker.parent = None
        marker.matrix_world = world
        assert not job.marker_has_moved(_waypoint(arm6, "other")), "precondition: unseen"
        api.add_motion(arm6, "home", "away", 1, 25, name="out")
        api.add_motion(arm6, "other", "home", 10, 40, name="in")
        assert api.resolve_overlaps(arm6).done
        assert _frames(api, arm6)["in"] == (25 + 14, 25 + 14 + 30), "as dragged"

    def test_a_joint_move_it_shortens_can_end_near_the_last_frame(self, api, arm6):
        """Timed from what was taught, the joint move takes 14 frames and the push
        ends past the last frame; dragged to where 'away' is, it takes far fewer,
        and fits."""
        import bpy

        end = bpy.types.Scene.bl_rna.properties["frame_current"].hard_max - 1
        api.add_waypoint(arm6, "home", HOME)
        api.add_waypoint(arm6, "away", AWAY)
        api.add_waypoint(arm6, "here", AWAY)
        api.add_waypoint(arm6, "other", OTHER)
        other = _waypoint(arm6, "other")
        other.marker.matrix_basis = _waypoint(arm6, "here").marker.matrix_basis.copy()
        api.add_motion(arm6, "home", "away", end - 60, end - 30, name="out")
        api.add_motion(arm6, "other", "home", end - 40, end - 20, name="in")
        assert end - 30 + 14 + 20 > end, "precondition: as taught, it wouldn't fit"
        report = api.resolve_overlaps(arm6)
        assert report.done, report
        first, last = _frames(api, arm6)["in"]
        assert first - (end - 30) < 14 and last <= end, (first, last)

    def test_one_the_robot_cant_follow_moves_nothing(self, api, arm6):
        api.add_waypoint(arm6, "home", HOME)
        api.add_waypoint(arm6, "away", AWAY)
        api.add_waypoint(arm6, "far", AWAY)
        far = _waypoint(arm6, "far").marker
        far.matrix_basis.translation.x += 10.0  # Out of reach.
        api.add_motion(arm6, "home", "away", 1, 25, name="out")
        api.add_motion(arm6, "far", "home", 10, 40, name="in")
        report = api.resolve_overlaps(arm6)
        assert not report.done and "can't follow the marker" in report.message, report
        assert "Nothing was moved" in report.message
        assert _frames(api, arm6) == {"out": (1, 25), "in": (10, 40)}


class TestNoJointMoveAcross:
    def test_a_marker_out_of_reach_moves_nothing(self, api, arm6):
        """The later motion starts where the one before ends, so no joint move is
        timed; its waypoint's marker is out of reach all the same, and Generate
        would refuse the job for it."""
        api.add_waypoint(arm6, "home", HOME)
        api.add_waypoint(arm6, "far", AWAY)
        _waypoint(arm6, "far").marker.matrix_basis.translation.x += 10.0
        api.add_motion(arm6, "home", "far", 1, 25, name="out")
        api.add_motion(arm6, "far", "home", 10, 40, name="back")
        report = api.resolve_overlaps(arm6)
        assert not report.done and "can't follow the marker" in report.message, report
        assert _frames(api, arm6) == {"out": (1, 25), "back": (10, 40)}


class TestRefusedWhereGenerateRefuses:
    """Nothing moves in a job Generate Motion would refuse anyway, and the
    reason given is Generate's."""

    def _overlapping(self, rig):
        """Make 'back' overlap 'out', once Generate's refusal of the job without
        the overlap is shown: with one, Generate is refused for that first."""
        back = next(m for m in rig.kinema_motions if m.name == "back")
        back.frame_start, back.frame_end = 10, 40

    def _refused(self, api, rig, why):
        report = api.resolve_overlaps(rig)
        assert not report.done and why in report.message, report
        assert "Nothing was moved" in report.message
        assert _frames(api, rig) == {"out": (1, 25), "back": (10, 40)}

    def test_a_linear_move_with_no_ik_target(self, api, arm6):
        api.add_waypoint(arm6, "home", HOME)
        api.add_waypoint(arm6, "away", AWAY)
        api.add_motion(arm6, "home", "away", 1, 25, name="out", move="LINEAR")
        api.add_motion(arm6, "away", "home", 30, 60, name="back")
        generated = api.generate(arm6)
        assert not generated.done and "need an IK target" in generated.message, (
            f"precondition: Generate refuses it: {generated}"
        )
        self._overlapping(arm6)
        self._refused(api, arm6, "need an IK target")

    def test_a_linear_move_that_changes_configuration(self, api, arm6):
        api.add_ik_target(arm6)
        api.add_waypoint(arm6, "home", HOME)
        api.add_waypoint(arm6, "flipped", FLIPPED)
        api.add_motion(arm6, "home", "flipped", 1, 25, name="out", move="LINEAR")
        api.add_motion(arm6, "flipped", "home", 30, 60, name="back")
        generated = api.generate(arm6)
        assert not generated.done and "different configuration" in generated.message, (
            f"precondition: Generate refuses it: {generated}"
        )
        self._overlapping(arm6)
        self._refused(api, arm6, "different configuration")


#: HOME with the elbow and wrist the other way: another configuration.
FLIPPED = [0.0, 0.6, -1.2, 0.0, -0.6, 0.0]


class TestPastTheLastFrame:
    def test_a_motion_pushed_past_blenders_last_frame_moves_nothing(self, api, arm6):
        import bpy

        end = bpy.types.Scene.bl_rna.properties["frame_current"].hard_max - 1
        api.add_waypoint(arm6, "home", HOME)
        api.add_waypoint(arm6, "away", AWAY)
        api.add_motion(arm6, "home", "away", end - 100, end, name="out")
        api.add_motion(arm6, "away", "home", end - 50, end - 20, name="back")
        report = api.resolve_overlaps(arm6)
        assert not report.done, report
        assert f"past {end}" in report.message and "Nothing was moved" in report.message
        assert _frames(api, arm6)["back"] == (end - 50, end - 20)


class TestFromTheNlaEditor:
    def test_an_overlap_made_by_moving_a_strip_is_resolved(self, api, arm6, job, prefs):
        import bpy

        prefs.job_as_strips = True
        strips = importlib.import_module(job.__name__.rsplit(".", 1)[0] + ".strips")
        api.add_waypoint(arm6, "home", HOME)
        api.add_waypoint(arm6, "away", AWAY)
        api.add_motion(arm6, "home", "away", 1, 25, name="out")
        api.add_motion(arm6, "away", "home", 30, 54, name="back")
        assert api.generate(arm6).done
        back = next(
            s for t in strips._job_tracks(arm6) for s in t.strips if s.name == "back"
        )
        back.frame_start_ui = 15
        assert (back.frame_start, back.frame_end) == (15.0, 39.0), "precondition: moved"
        assert _frames(api, arm6)["back"] == (30, 54), "precondition: not caught up yet"

        found = job.job_clashes(arm6)
        assert [(a.name, b.name) for a, b in found] == [("out", "back")], "the panel sees it"
        assert job.clash_text(*found[0]) == "'out' and 'back' overlap"

        assert "FINISHED" in bpy.ops.kinema.resolve_overlaps()
        assert _frames(api, arm6)["back"] == (25, 49), "from 15-39, where the strip plays"
        generated = api.generate(arm6)
        assert generated.done, generated
        laid = next(
            s for t in strips._job_tracks(arm6) for s in t.strips if s.name == "back"
        )
        assert (laid.frame_start, laid.frame_end) == (25.0, 49.0)


class TestAStripMovedBack:
    def test_a_strip_caught_up_then_put_back_still_shows_its_clash(
        self, api, arm6, job, prefs
    ):
        """Moved, caught up by Check Motion, and put back where it was laid out,
        a strip plays its action's frames again but has moved since the Motions
        list last agreed with it: Generate takes the move, and so does the panel."""
        prefs.job_as_strips = True
        strips = importlib.import_module(job.__name__.rsplit(".", 1)[0] + ".strips")
        api.add_waypoint(arm6, "home", HOME)
        api.add_waypoint(arm6, "away", AWAY)
        api.add_motion(arm6, "home", "away", 1, 25, name="out")
        api.add_motion(arm6, "away", "home", 30, 54, name="back")
        assert api.generate(arm6).done

        def strip():
            return next(
                s for t in strips._job_tracks(arm6) for s in t.strips if s.name == "back"
            )

        strip().frame_start_ui = 60
        api.check(arm6)
        assert _frames(api, arm6)["back"] == (60, 84), "precondition: caught up"
        next(m for m in arm6.kinema_motions if m.name == "out").frame_end = 40
        strip().frame_start_ui = 30
        assert not strips.out_of_step(arm6), "precondition: plays its action's frames"

        assert not api.generate(arm6).done, "precondition: Generate takes it, and refuses"
        found = job.job_clashes(arm6)
        assert [(a.name, b.name) for a, b in found] == [("out", "back")]


class TestMimicJoints:
    def test_a_mimic_joint_counts_by_its_multiplier(
        self, api, addon, job, fixture_dir, clean_scene
    ):
        """grip_tip follows grip_mirror at 2x, which follows grip at -1x: a 0.04 m
        grip moves it 0.08 m. At a speed limit of 0.1 m/s, eased, that is 1.2 s."""
        import bpy

        builder = importlib.import_module(f"{addon.__name__}.rig.builder")
        assert "FINISHED" in bpy.ops.kinema.build_robot(
            filepath=str(fixture_dir / "gripper_mimic.urdf")
        )
        rig = bpy.context.view_layer.objects.active
        tip = next(
            pb for pb in builder.mimic_bones(rig)
            if pb.bone.get(builder.PROP_MIMIC_JOINT) == "grip_tip"
        )
        tip.bone[builder.PROP_VELOCITY] = 0.1
        shut = api.add_waypoint(rig, "shut", [0.0, 0.0])
        wide = api.add_waypoint(rig, "wide", [0.0, 0.04])
        by_name = {w.name: w.uid for w in rig.kinema_waypoints}
        frames = job._joint_move_frames(rig, 24.0)(by_name[shut.name], by_name[wide.name])
        assert frames == 29, "1.2 s at 24 fps, rounded up; grip alone needs 3"

    def test_a_mimic_held_at_its_limit_counts_as_fast_as_it_goes(
        self, addon, api, job, fixture_dir, clean_scene, tmp_path, at_24_fps
    ):
        """grip_mirror narrowed to [-0.02, 0]: from grip 0 to 0.04 it stops at
        -0.02 half-way, and grip_tip, at 2x, moves 0.04 m -- all of it in the half
        where the eased curve is fastest, as fast as 0.08 m over the whole move.
        At 0.1 m/s that needs 1.2 s, 29 frames; timed by where it ends, 15."""
        import bpy

        text = (fixture_dir / "gripper_mimic.urdf").read_text(encoding="utf-8")
        narrowed = text.replace(
            '<limit lower="-0.04" upper="0" effort="5" velocity="0.5"/>',
            '<limit lower="-0.02" upper="0" effort="5" velocity="0.5"/>',
        )
        assert narrowed != text, "precondition: grip_mirror's limits narrowed"
        (tmp_path / "narrow.urdf").write_text(narrowed, encoding="utf-8")
        assert "FINISHED" in bpy.ops.kinema.build_robot(filepath=str(tmp_path / "narrow.urdf"))
        rig = bpy.context.view_layer.objects.active
        _limit(addon, rig, "grip_tip", 0.1)
        assert job._joint_move_sizer(rig, 24.0)([0.0, 0.0], [0.0, 0.04]) == (29, [])

        api.add_waypoint(rig, "shut", [0.0, 0.0])
        api.add_waypoint(rig, "wide", [0.0, 0.04])
        api.add_motion(rig, "shut", "shut", 1, 10, name="hold")
        api.add_motion(rig, "wide", "shut", 5, 45, name="close")
        assert api.resolve_overlaps(rig).done
        assert _frames(api, rig)["close"] == (39, 79), "29 frames to open across"
        generated = api.generate(rig)
        assert generated.done, generated
        across = _row(rig, "to wide")
        assert across.speed_joint == "grip_tip", "precondition: the tip is the fastest"
        assert 0.9 < across.speed_ratio <= 1.0 + 1e-4, across.speed_ratio

    def test_a_mimic_reading_a_wrapped_turn_jumps_and_is_named(
        self, addon, job, clean_scene, tmp_path
    ):
        """a, continuous, from 3.13 to 3.15 rad: m, held to [-1, 1] around the
        circle, flips from 1 to -1, and n, half of m, from 0.5 to -0.5. No number
        of frames smooths a flip out: neither times the move, and both are
        named. That the turns are the ones the rig shows is
        test_mimic.TestWrappedReading's: the chain and the bones agree."""
        import bpy

        mimic = importlib.import_module("tests.integration.test_mimic")
        (tmp_path / "wrapped.urdf").write_text(mimic.WRAPPED, encoding="utf-8")
        assert "FINISHED" in bpy.ops.kinema.build_robot(filepath=str(tmp_path / "wrapped.urdf"))
        rig = bpy.context.view_layer.objects.active
        assert job._joint_move_sizer(rig, 24.0)([3.13], [3.15]) == (1, ["m", "n"])
        assert job._joint_move_sizer(rig, 24.0)([0.0], [0.9]) == (33, []), (
            "short of the flip, m turns 0.9 rad at 1 rad/s, eased: 1.35 s"
        )

    def test_resolve_overlaps_warns_of_the_flip(self, api, clean_scene, tmp_path):
        import bpy

        mimic = importlib.import_module("tests.integration.test_mimic")
        (tmp_path / "wrapped.urdf").write_text(mimic.WRAPPED, encoding="utf-8")
        assert "FINISHED" in bpy.ops.kinema.build_robot(filepath=str(tmp_path / "wrapped.urdf"))
        rig = bpy.context.view_layer.objects.active
        api.add_waypoint(rig, "before", [3.13])
        api.add_waypoint(rig, "after", [3.15])
        api.add_motion(rig, "before", "before", 1, 10, name="hold")
        api.add_motion(rig, "after", "before", 5, 30, name="back")
        report = api.resolve_overlaps(rig)
        assert (report.done, report.level) == (True, "WARNING"), report
        assert "'m', 'n' jump on the way" in report.message, report.message
        assert _frames(api, rig)["back"] == (11, 36), "the flip times nothing: a frame"


class TestAnAxisNamedAsARenamedJoint:
    def test_the_joint_is_timed_by_its_own_bone(self, addon, api, arm6, job):
        """joint6's bone renamed, then an external axis called joint6: both record
        the joint name joint6, and joint6's 1.2 rad still sets the frames."""
        ops = importlib.import_module(f"{addon.__name__}.ops.external_axes")
        ext = importlib.import_module(f"{addon.__name__}.rig.external_axes")
        builder = importlib.import_module(f"{addon.__name__}.rig.builder")
        arm6.data.bones["joint6"].name = "joint6_control"
        axis = ops.add_axis(
            arm6, ext.AxisSpec(name="joint6", mount="AFTER", kind="ROTARY", direction="Z")
        )
        assert arm6.data.bones[axis].get(builder.PROP_JOINT_NAME) == "joint6", "precondition"
        names = [pb.name for pb in builder.joint_bones(arm6)]
        start, end = [0.0] * len(names), [0.0] * len(names)
        start[names.index("joint6_control")], end[names.index("joint6_control")] = -0.3, 0.9
        assert job._joint_move_sizer(arm6, 24.0)(start, end) == (14, [])


def _limit(addon, rig, joint, velocity):
    builder = importlib.import_module(f"{addon.__name__}.rig.builder")
    bone = next(
        pb.bone for pb in builder.mimic_bones(rig)
        if pb.bone.get(builder.PROP_MIMIC_JOINT) == joint
    )
    bone[builder.PROP_VELOCITY] = velocity
