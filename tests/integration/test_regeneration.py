"""Generate must not take ownership of animation between jobs or at IK guards (#228)."""

import pytest

from ..conftest import requires_bpy
from . import test_generate_guard
from .test_joint_keys import _curve

api, arm6, prefs, wp = (
    test_generate_guard.api, test_generate_guard.arm6,
    test_generate_guard.prefs, test_generate_guard.wp,
)

pytestmark = requires_bpy


def _switches(wp, rig):
    return {
        p.co.x: bool(p.co.y)
        for bag in wp.own_fcurve_containers(rig) for c in bag
        if c.data_path == "kinema_ik_enabled" for p in c.keyframe_points
    }


def _hand_key(wp, rig, frame, value):
    bone = wp.builder.joint_bones(rig)[0]
    bone.rotation_euler.y = value
    assert bone.keyframe_insert("rotation_euler", index=1, frame=frame)


@pytest.mark.parametrize("nla", [False, True])
@pytest.mark.parametrize("earlier", [False, True])
def test_disjoint_jobs(addon, arm6, api, wp, prefs, nla, earlier):
    import bpy

    prefs.job_as_strips = nla
    motion = arm6.kinema_motions[0]
    old, new = (21, 141), (201, 321)
    if earlier:
        old, new = new, old
    motion.frame_start, motion.frame_end = old
    assert api.generate(arm6).done
    angles = (0.3, -0.5, 0.8, 0.1, 0.4, -0.2)
    bones = wp.builder.joint_bones(arm6)
    for bone, angle in zip(bones, angles, strict=True):
        bone.rotation_euler.y = angle
        assert bone.keyframe_insert("rotation_euler", index=1, frame=178)
    motion.frame_start, motion.frame_end = new
    assert wp.replacement_range(arm6) is None
    for _ in range(2):
        assert api.generate(arm6).done
        assert wp.replacement_range(arm6) is None
        bpy.context.scene.frame_set(178)
        for i, angle in enumerate(angles):
            curve = _curve(addon, arm6, i)
            assert {p.co.x for p in curve.keyframe_points} == {178, *new}
            assert curve.evaluate(178) == pytest.approx(angle)
            assert bones[i].rotation_euler.y == pytest.approx(angle)


@pytest.mark.parametrize("nla", [False, True])
def test_linear_job_is_bounded(addon, arm6, api, wp, prefs, nla):
    import bpy

    prefs.job_as_strips = nla
    assert "FINISHED" in bpy.ops.kinema.add_ik()
    motion = arm6.kinema_motions[0]
    motion.frame_start, motion.frame_end, motion.move = 21, 121, "LINEAR"
    _hand_key(wp, arm6, 10, -0.17)
    _hand_key(wp, arm6, 122, 0.9)
    goal = arm6.pose.bones[wp.ik_bone_name(arm6)]
    assert goal.keyframe_insert("location", index=0, frame=122)
    for _ in range(2):
        assert wp.replacement_range(arm6) is None
        assert api.generate(arm6).done
        assert _switches(wp, arm6) == {20: False, 21: True, 122: False}
        keys = {p.co.x for p in _curve(addon, arm6).keyframe_points}
        assert keys == {10, 21, 121, 122}
        for frame, angle in ((10, -0.17), (122, 0.9)):
            bpy.context.scene.frame_set(frame)
            assert not arm6.kinema_ik_enabled
            assert wp.builder.joint_bones(arm6)[0].rotation_euler.y == pytest.approx(angle)
        bpy.context.scene.frame_set(21)
        assert arm6.kinema_ik_enabled
        target = next(
            c for bag in wp.own_fcurve_containers(arm6) for c in bag
            if c.data_path == goal.path_from_id("location") and c.array_index == 0
        )
        assert target.keyframe_points[-1].interpolation == "BEZIER"
    motion.frame_start, motion.frame_end = -81, -21
    assert api.generate(arm6).done
    assert _switches(wp, arm6) == {-82: False, -81: True, -20: False}
    motion.move = "JOINT"
    assert api.generate(arm6).done
    assert _switches(wp, arm6) == {-81: False}


@pytest.mark.parametrize("new", [(-59, 1), (62, 122), (20, 40), (31, 91)])
def test_retime_joint_job(addon, arm6, wp, api, new):
    if new[0] == 62:
        # Teach the subframe first. Inserting it later also edits the
        # outgoing handle at 61, which would warrant a replacement warning.
        _hand_key(wp, arm6, 61.5, 0.4)
    assert api.generate(arm6).done
    _hand_key(wp, arm6, 150, 0.2)
    motion = arm6.kinema_motions[0]
    motion.frame_start, motion.frame_end = new
    assert wp.replacement_range(arm6) is None
    assert api.generate(arm6).done
    expected = {150, *new}
    if new[0] == 62:
        expected.add(61.5)
    assert {p.co.x for p in _curve(addon, arm6).keyframe_points} == expected


@pytest.mark.parametrize("edited", [False, True])
def test_explicit_switches_survive(arm6, wp, api, edited):
    import bpy

    assert "FINISHED" in bpy.ops.kinema.add_ik()
    motion = arm6.kinema_motions[0]
    motion.move = "LINEAR"
    if edited:
        assert api.generate(arm6).done
    for frame in (0, 62):
        arm6.kinema_ik_enabled = True
        assert arm6.keyframe_insert("kinema_ik_enabled", frame=frame)
    assert api.generate(arm6).done
    assert _switches(wp, arm6) == {0: True, 1: True, 62: True}
    motion.frame_start, motion.frame_end = 81, 141
    assert api.generate(arm6).done
    assert _switches(wp, arm6) == {0: True, 62: True, 81: True}


@pytest.mark.parametrize("reason", ["lock", "group", "mute", "modifier"])
def test_blocked_curves_refuse_before_clear(addon, arm6, wp, api, reason):
    assert api.generate(arm6).done
    _hand_key(wp, arm6, 200, 1.2)
    curve = _curve(addon, arm6)
    if reason == "group":
        curve.group.lock = True
    elif reason == "modifier":
        curve.modifiers.new("NOISE")
    else:
        setattr(curve, reason, True)
    before = wp.written_keys(arm6, 1, 200)
    arm6.kinema_motions[0].frame_start = 21
    result = api.generate(arm6)
    assert not result.done and "joint1" in result.message
    assert wp.written_keys(arm6, 1, 200) == before
    assert tuple(arm6.kinema_generated_range) == (1, 61)


@pytest.mark.parametrize("robot", ["rail6", "gripper_mimic"])
@pytest.mark.parametrize("manual", [False, True])
def test_auxiliary_joints(addon, api, fixture_dir, clean_scene, robot, manual):
    import bpy

    assert "FINISHED" in bpy.ops.kinema.build_robot(filepath=str(fixture_dir / f"{robot}.urdf"))
    rig = bpy.context.view_layer.objects.active
    rig.kinema_solver_mode = "NUMPY"
    if robot == "rail6":
        assert "FINISHED" in bpy.ops.kinema.add_ik()
        bone = rig.pose.bones["rail"]
        bone.kinema_ik_hold = True
        start = [0, *test_generate_guard.A]
        end = [0, *test_generate_guard.B]
        column = 0
    else:
        bone = rig.pose.bones["grip"]
        start, end = [0, 0], [0.2, 0.02]
        column = 1
    api.add_waypoint(rig, "a", start)
    api.add_waypoint(rig, "b", end)
    api.add_motion(rig, "a", "b", 1, 61, move="LINEAR" if robot == "rail6" else "JOINT")
    if manual:
        for frame, value in ((1, 0), (30, 0.03), (61, 0)):
            bone.location.y = value
            assert bone.keyframe_insert("location", index=1, frame=frame)
    for end_frame in (61, 81):
        rig.kinema_motions[0].frame_end = end_frame
        result = api.generate(rig)
        assert result.done, result.message
        curve = _curve(addon, rig, column)
        if manual:
            assert [p.co.x for p in curve.keyframe_points] == [1, 30, 61]
            assert [p.co.y for p in curve.keyframe_points] == pytest.approx([0, 0.03, 0])
            bpy.context.scene.frame_set(30)
            assert bone.location.y == pytest.approx(0.03)
        else:
            assert [p.co.x for p in curve.keyframe_points] == [1, end_frame]
            assert [p.co.y for p in curve.keyframe_points] == pytest.approx(
                [start[column], end[column]]
            )


@pytest.mark.parametrize("case", ["intact", "deleted_check", "deleted_target", "deleted_switch"])
def test_legacy_linear_range(arm6, wp, api, addon, case):
    import bpy

    assert "FINISHED" in bpy.ops.kinema.add_ik()
    motion = arm6.kinema_motions[0]
    motion.move = "LINEAR"
    assert api.generate(arm6).done
    # Reconstruct the 0.7.0 layout. It had a trailing switch only,
    # included that switch in the whole-job hash and stored no guard map.
    switch = next(
        c for bag in wp.own_fcurve_containers(arm6) for c in bag
        if c.data_path == "kinema_ik_enabled"
    )
    switch.keyframe_points.remove(switch.keyframe_points[0])
    del arm6[wp.PROP_ACTION_RANGE], arm6[wp.PROP_SWITCHES], arm6[wp.PROP_JOINT_KEYS]
    arm6.kinema_generated_range = 1, 62
    arm6.kinema_generated_keys = wp.written_keys(arm6, 1, 62)
    if case == "deleted_target":
        # The user removed the target curves and edited the legacy guard.
        switch.keyframe_points[-1].co.y = 1.0
        target = wp._target_channels(arm6, wp.ik_bone_name(arm6))
        for bag in wp.own_fcurve_containers(arm6):
            for curve in list(bag):
                if (curve.data_path, curve.array_index) in target:
                    bag.remove(curve)
        assert _switches(wp, arm6)[62]
    elif case == "deleted_check":
        arm6.kinema_motion_check.clear()
        _hand_key(wp, arm6, 62, 0.9)
    elif case == "deleted_switch":
        switch.keyframe_points.remove(switch.keyframe_points[-1])
        _hand_key(wp, arm6, 62, 0.9)
    motion.frame_start, motion.frame_end = 81, 141
    assert api.generate(arm6).done
    if case == "intact":
        assert 62 not in _switches(wp, arm6)
    elif case == "deleted_target":
        assert _switches(wp, arm6)[62]
    else:
        assert _curve(addon, arm6).evaluate(62) == pytest.approx(0.9)


def test_user_switch_resumes_after_joint_job(arm6, wp, api):
    import bpy

    assert "FINISHED" in bpy.ops.kinema.add_ik()
    arm6.kinema_ik_enabled = True
    arm6.keyframe_insert("kinema_ik_enabled", frame=-10)
    for _ in range(2):
        assert api.generate(arm6).done
        assert _switches(wp, arm6) == {-10: True, 1: False, 62: True}


def test_disjoint_warning(arm6, wp, api, monkeypatch):
    from types import SimpleNamespace

    import bpy

    assert api.generate(arm6).done
    _hand_key(wp, arm6, 130, 0.3)
    motion = arm6.kinema_motions[0]
    motion.frame_start, motion.frame_end = 101, 161

    def cancel(operator, event, **options):
        assert "1–61 and 101–161" in options["message"]
        return {"CANCELLED"}

    monkeypatch.setattr(wp, "active_rig", lambda context: arm6)
    context = SimpleNamespace(
        scene=bpy.context.scene, window_manager=SimpleNamespace(invoke_confirm=cancel)
    )
    assert wp.KINEMA_OT_generate_motion.invoke(None, context, None) == {"CANCELLED"}

@pytest.mark.parametrize("move", ["JOINT", "LINEAR"])
def test_reversed_switch_playback(arm6, wp, api, move):
    import bpy

    assert "FINISHED" in bpy.ops.kinema.add_ik()
    for frame in (1, 150):
        arm6.keyframe_insert("scale", index=0, frame=frame)
    anim = arm6.animation_data
    track = anim.nla_tracks.new()
    strip = track.strips.new("reversed", 101, anim.action)
    strip.use_reverse = True
    anim.action = None
    anim.nla_tracks.active = track
    track.select = strip.select = True
    anim.use_tweak_mode = True
    try:
        arm6.kinema_ik_enabled = move == "JOINT"
        assert arm6.keyframe_insert("kinema_ik_enabled", frame=105)
        motion = arm6.kinema_motions[0]
        motion.frame_start, motion.frame_end, motion.move = 111, 171, move
        assert wp.action_frame(arm6, 105) > wp.action_frame(arm6, 111)
        for _ in range(2):
            assert api.generate(arm6).done
            switch = next(
                c for bag in wp.own_fcurve_containers(arm6) for c in bag
                if c.data_path == "kinema_ik_enabled"
            )
            for frame in (105, 110, 111, 130, 171, 172):
                expected = (111 <= frame <= 171) == (move == "LINEAR")
                assert bool(switch.evaluate(wp.action_frame(arm6, frame))) == expected
    finally:
        anim.use_tweak_mode = False


def test_locked_target_does_not_block_joint_motion(arm6, wp, api):
    import bpy

    assert "FINISHED" in bpy.ops.kinema.add_ik()
    goal = arm6.pose.bones[wp.ik_bone_name(arm6)]
    assert goal.keyframe_insert("location", index=0, frame=31)
    path = goal.path_from_id("location")

    def target():
        return next(c for bag in wp.own_fcurve_containers(arm6) for c in bag if c.data_path == path)

    target().lock = True
    assert wp.replacement_range(arm6) is None
    assert api.generate(arm6).done
    assert target().lock and target().keyframe_points[0].co.x == 31
    arm6.kinema_motions[0].move = "LINEAR"
    assert wp.replacement_range(arm6) == (1, 61)
    assert not api.generate(arm6).done
    target().lock = False
    assert api.generate(arm6).done
    arm6.kinema_motions[0].move = "JOINT"
    arm6.kinema_motions[0].frame_start, arm6.kinema_motions[0].frame_end = 81, 141
    assert goal.keyframe_insert("location", index=0, frame=100)
    assert wp.replacement_range(arm6) is None
    assert api.generate(arm6).done
    assert [p.co.x for p in target().keyframe_points] == [100]


def _legacy_joint_job(arm6, api, wp):
    assert api.generate(arm6).done
    # 0.7.0 recorded the whole job but no per-joint hashes or Action bounds.
    del arm6[wp.PROP_ACTION_RANGE], arm6[wp.PROP_JOINT_KEYS]


@pytest.mark.parametrize("edit", [None, 31, 100])
def test_legacy_held_joint(arm6, api, wp, addon, edit):
    _legacy_joint_job(arm6, api, wp)
    bone = wp.builder.joint_bones(arm6)[0]
    bone.kinema_ik_hold = True
    if edit:
        _hand_key(wp, arm6, edit, 0.42)
    motion = arm6.kinema_motions[0]
    motion.frame_start, motion.frame_end = 81, 141
    assert api.generate(arm6).done
    curve = _curve(addon, arm6)
    if edit:
        assert curve.evaluate(edit) == pytest.approx(0.42)
        assert bone.name not in arm6[wp.PROP_JOINT_KEYS]
    else:
        assert [p.co.x for p in curve.keyframe_points] == [81, 141]
        assert bone.name in arm6[wp.PROP_JOINT_KEYS]


def test_legacy_range_after_check(arm6, api, wp, addon):
    _legacy_joint_job(arm6, api, wp)
    motion = arm6.kinema_motions[0]
    motion.frame_end = 60
    assert api.check(arm6).done
    assert arm6.kinema_motion_check[-1].end_frame == 60
    motion.frame_start, motion.frame_end = 81, 141
    assert api.generate(arm6).done
    assert [p.co.x for p in _curve(addon, arm6).keyframe_points] == [81, 141]


@pytest.mark.parametrize("mode", ["optimized", "reverted", "edited"])
def test_hold_after_optimize(arm6, api, wp, addon, mode):
    import bpy

    assert api.generate(arm6).done
    before = dict(arm6[wp.PROP_JOINT_KEYS])
    assert "FINISHED" in bpy.ops.kinema.optimize_motion()
    assert len(_curve(addon, arm6).keyframe_points) == 61
    if mode == "reverted":
        assert "FINISHED" in bpy.ops.kinema.revert_optimize()
        assert dict(arm6[wp.PROP_JOINT_KEYS]) == before
    if mode == "edited":
        _hand_key(wp, arm6, 31, 0.42)
    wp.builder.joint_bones(arm6)[0].kinema_ik_hold = True
    motion = arm6.kinema_motions[0]
    motion.frame_start, motion.frame_end = 81, 141
    assert api.generate(arm6).done
    curve = _curve(addon, arm6)
    if mode == "edited":
        assert curve.evaluate(31) == pytest.approx(0.42)
    else:
        assert [p.co.x for p in curve.keyframe_points] == [81, 141]


@pytest.mark.parametrize("move", ["JOINT", "LINEAR"])
def test_lone_future_switch(arm6, api, wp, move):
    import bpy

    assert "FINISHED" in bpy.ops.kinema.add_ik()
    arm6.kinema_ik_enabled = True
    assert arm6.keyframe_insert("kinema_ik_enabled", frame=200)
    motion = arm6.kinema_motions[0]
    motion.frame_start, motion.frame_end, motion.move = 21, 121, move
    for _ in range(2):
        assert api.generate(arm6).done
        for frame in (10, 20, 21, 121, 122, 199, 200):
            bpy.context.scene.frame_set(frame)
            assert arm6.kinema_ik_enabled == (move == "LINEAR" or not 21 <= frame <= 121)
