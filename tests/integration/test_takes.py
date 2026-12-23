"""Playback and edit isolation on arm6, including both reports in #227."""

import pytest

from ..conftest import requires_bpy
from . import test_joint_keys, test_optimize, test_strips
from .test_before_optimize import _keys
from .test_joint_keys import A, B, C, _curve

pytestmark = requires_bpy
api, prefs = test_joint_keys.api, test_strips.prefs
arm6, builder, modules = test_optimize.arm6, test_optimize.builder, test_optimize.modules


@pytest.fixture(params=[False, True], ids=["action", "strips"])
def job(arm6, api, prefs, request):
    prefs.job_as_strips = request.param
    for name, values in zip("abc", (A, B, C), strict=True):
        api.add_waypoint(arm6, name, values)
    api.add_motion(arm6, "a", "b", 1, 61)
    api.add_motion(arm6, "b", "c", 61, 121)
    return arm6


def _key(rig, modules, frame, values):
    import bpy

    bpy.context.scene.frame_set(frame)
    modules("ops.pose").apply_joint_values(rig, values)
    assert "FINISHED" in bpy.ops.kinema.key_joints()


def _at(rig, modules, frame):
    import bpy

    bpy.context.scene.frame_set(frame)
    return modules("ops.pose").joint_values(rig)


def _switch(index=-1):
    import bpy

    assert "FINISHED" in bpy.ops.kinema.switch_take(index=index)


def test_one_and_two_keys_over_motion(job, api, modules, prefs):
    assert api.generate(job).done
    action = modules("ops.strips").job_action(job)
    for frame in (31, 41):
        _key(job, modules, frame, [0.3, -1.2, *A[2:]])
        assert job.animation_data.action == (None if prefs.job_as_strips else action)
        for t, values in ((1, A), (61, B), (121, C)):
            assert _at(job, modules, t) == pytest.approx(values)
        assert _at(job, modules, frame)[:2] == pytest.approx([0.3, -1.2])
        assert _at(job, modules, 31)[:2] == pytest.approx([0.3, -1.2])


def test_generate_optimize_revert_generate(job, api, modules, addon):
    import bpy

    _key(job, modules, 31, B)
    _key(job, modules, 151, C)
    authored = job.animation_data.action
    original = _keys(authored)
    assert api.generate(job).done
    assert _keys(authored) == original
    _key(job, modules, 31, [0.3, -1.2, *A[2:]])
    curve = _curve(addon, job, 1)
    point = next(p for p in curve.keyframe_points if p.co.x == 31)
    point.handle_right_type = "FREE"
    point.handle_right = (39, -1.1)
    curve.update()
    action = modules("ops.strips").job_action(job)
    edited = _keys(action)
    assert "FINISHED" in bpy.ops.kinema.optimize_motion()
    assert abs(_at(job, modules, 31)[1] + 1.2) > 0.1
    optimized = _keys(action)
    assert "FINISHED" in bpy.ops.kinema.revert_optimize()
    assert _at(job, modules, 31)[1] == pytest.approx(-1.2)
    assert api.generate(job).done
    saved = job.kinema_takes.items_saved
    for label, keys in [("Before Optimize", edited), ("Before Revert", optimized),
                        ("Authored", original)]:
        _switch(saved.find(label))
        assert _keys(job.animation_data.action) == keys
        if label == "Before Optimize":
            assert _at(job, modules, 31)[1] == pytest.approx(-1.2)
        assert not api.generate(job).done
    assert job.animation_data.action == authored
    assert _at(job, modules, 31) == pytest.approx(B)
    _switch()
    assert modules("ops.strips").job_action(job) == action
    assert _at(job, modules, 61) == pytest.approx(B)


def test_copy_and_return(job, api, modules):
    import bpy

    assert api.generate(job).done
    action = modules("ops.strips").job_action(job)
    keys = _keys(action)
    _switch(-2)
    copy = job.animation_data.action
    assert copy != action and _keys(copy) == keys
    _key(job, modules, 61, C)
    _switch()
    assert _at(job, modules, 61) == pytest.approx(B)
    assert _keys(action) == keys
    _switch(0)
    assert job.animation_data.action == copy
    assert _at(job, modules, 61) == pytest.approx(C)
    _switch()
    assert "FINISHED" in bpy.ops.kinema.forget_take(index=0)
    assert not job.kinema_takes.items_saved


def test_regenerate_keeps_linear_target_edit(job, api, modules):
    job.kinema_motions[0].move = "LINEAR"
    assert api.generate(job).done
    strips = modules("ops.strips")
    action = strips.job_action(job)
    goal = job.pose.bones[modules("ops.waypoints").ik_bone_name(job)]
    curve = next(
        fc for bag in modules("ops.ik").own_fcurve_containers(job) for fc in bag
        if fc.data_path == goal.path_from_id("location") and fc.array_index == 0
    )
    curve.keyframe_points.insert(31, curve.evaluate(31) + 0.01)
    curve.update()
    edited = _keys(action)
    assert api.generate(job).done
    assert _keys(action) != edited
    _switch(0)
    assert _keys(job.animation_data.action) == edited
    _switch()
    assert strips.job_action(job) == action


def test_generate_after_optimize_without_revert(job, modules, api):
    import bpy

    assert api.generate(job).done
    _key(job, modules, 31, [0.3, -1.2, *A[2:]])
    assert "FINISHED" in bpy.ops.kinema.optimize_motion()
    assert api.generate(job).done
    _switch(job.kinema_takes.items_saved.find("Before Optimize"))
    assert _at(job, modules, 31)[1] == pytest.approx(-1.2)
    _switch()
    assert _at(job, modules, 31)[1] != pytest.approx(-1.2)


def test_two_rigs_sharing_an_action(job, api, modules):
    import bpy

    _key(job, modules, 21, B)
    action = job.animation_data.action
    slot = job.animation_data.action_slot
    other = job.copy()
    bpy.context.collection.objects.link(other)
    keys = _keys(action)
    assert api.generate(job).done
    assert other.animation_data.action == action
    assert other.animation_data.action_slot == slot
    assert _keys(action) == keys
    _switch(0)
    assert job.animation_data.action_slot == slot
    _switch()
    assert modules("ops.strips").job_action(job) != action


def test_bake_and_other_tracks(arm6, modules, prefs, api):
    import bpy

    prefs.job_as_strips = True
    api.add_waypoint(arm6, "a", A)
    api.add_waypoint(arm6, "b", B)
    api.add_motion(arm6, "a", "b", 1, 61)
    assert api.generate(arm6).done
    assert "FINISHED" in bpy.ops.kinema.bake_ik(frame_start=10, frame_end=40)
    strips = modules("ops.strips")
    baked, = strips._baked_tracks(arm6)
    other = arm6.animation_data.nla_tracks.new()
    bpy.context.scene.frame_set(21)
    assert "CANCELLED" in bpy.ops.kinema.key_joints()
    assert arm6.animation_data.action is None
    tracks = strips._job_tracks(arm6)
    tracks[0].mute = True
    anim = arm6.animation_data
    anim.action_influence = 0.25
    anim.action_blend_type = "ADD"
    anim.action_extrapolation = "NOTHING"
    timing = [(s.frame_start, s.frame_end) for t in tracks for s in t.strips]
    _switch(-2)
    assert anim.action_influence == 1 and anim.action_blend_type == "REPLACE"
    tracks[-1].name = "Edited name"
    assert baked.mute and all(t.mute for t in tracks)
    assert not other.mute
    _switch()
    assert not baked.mute and not other.mute
    assert tracks[0].mute and not tracks[-1].mute
    assert anim.action_influence == 0.25 and anim.action_blend_type == "ADD"
    assert anim.action_extrapolation == "NOTHING"
    assert [(s.frame_start, s.frame_end) for t in tracks for s in t.strips] == timing


def test_retimed_strip_and_overlay_cannot_mask_keys(arm6, modules, prefs, api):
    import bpy

    prefs.job_as_strips = True
    api.add_waypoint(arm6, "a", A)
    api.add_waypoint(arm6, "b", B)
    api.add_motion(arm6, "a", "b", 1, 61)
    assert api.generate(arm6).done
    strips = modules("ops.strips")
    strip = strips._job_tracks(arm6)[-1].strips[0]
    strip.scale = 1.5
    bpy.context.scene.frame_set(21)
    assert "CANCELLED" in bpy.ops.kinema.key_joints()
    assert "CANCELLED" in bpy.ops.kinema.switch_take(index=-2)
    assert "CANCELLED" in bpy.ops.kinema.teach_waypoint(key=True)
    assert len(arm6.kinema_waypoints) == 2
    assert strip.scale == 1.5 and arm6.animation_data.action is None
    strip.scale = 1.0
    bone = modules("rig.builder").joint_bones(arm6)[0]
    assert bone.keyframe_insert("rotation_euler", index=1, frame=21)
    overlay = arm6.animation_data.action
    keys = _keys(overlay)
    assert "CANCELLED" in bpy.ops.kinema.key_joints()
    assert api.generate(arm6).done
    _switch(arm6.kinema_takes.items_saved.find("Authored"))
    assert arm6.animation_data.action == overlay
    assert _keys(overlay) == keys


def test_before_bake_retains_job(arm6, modules, prefs, api):
    import bpy

    prefs.job_as_strips = False
    api.add_waypoint(arm6, "a", A)
    api.add_waypoint(arm6, "b", B)
    api.add_motion(arm6, "a", "b", 1, 61)
    assert api.generate(arm6).done
    _key(arm6, modules, 31, C)
    job = arm6.animation_data.action
    original = _keys(job)
    assert "FINISHED" in bpy.ops.kinema.bake_ik(frame_start=10, frame_end=40)
    _switch(arm6.kinema_takes.items_saved.find("Before Bake"))
    assert _keys(arm6.animation_data.action) == original
    assert "CANCELLED" in bpy.ops.kinema.bake_ik(frame_start=10, frame_end=40)
    _switch()
    assert arm6.animation_data.action == job
