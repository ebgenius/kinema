"""Motion Check follows the playing curves independently of Generate's guard (#225)."""

import importlib
import math

import pytest

from ..conftest import requires_bpy
from . import test_joint_keys, test_strips
from .test_joint_keys import A, B, _curve

api, arm6, prefs = test_joint_keys.api, test_joint_keys.arm6, test_strips.prefs
pytestmark = requires_bpy


@pytest.fixture
def checked(addon, api, arm6):
    import bpy

    panel = importlib.import_module(f"{addon.__name__}.ui.panel")
    api.add_waypoint(arm6, "a", A)
    api.add_waypoint(arm6, "b", B)
    api.add_motion(arm6, "a", "b", 1, 61)

    def stale():
        return panel.check_outdated(arm6, bpy.context.scene)

    return stale


def test_key_all_recheck_and_generate_have_separate_baselines(addon, arm6, api, checked):
    import bpy

    wp = importlib.import_module(f"{addon.__name__}.ops.waypoints")
    assert api.generate(arm6).done
    assert "FINISHED" in bpy.ops.kinema.optimize_motion()
    assert not checked()
    assert arm6.kinema_motion_check[0].speed_ratio < 1
    generated = arm6.kinema_generated_keys
    bpy.context.scene.frame_set(31)
    wp.builder.joint_bones(arm6)[0].rotation_euler.y = math.radians(35)
    assert "FINISHED" in bpy.ops.kinema.key_joints()
    assert checked()
    assert "FINISHED" in bpy.ops.kinema.check_motion()
    assert not checked()
    assert arm6.kinema_motion_check[0].speed_ratio > 1
    assert arm6.kinema_generated_keys == generated
    assert wp.replacement_range(arm6) == (1, 61)


@pytest.mark.parametrize("edit", ["value", "time", "interpolation", "handle", "delete", "smooth"])
def test_graph_edit(addon, arm6, api, checked, edit):
    import bpy

    assert api.generate(arm6).done
    curve = _curve(addon, arm6)
    key = curve.keyframe_points[0]
    key.select_control_point = not key.select_control_point
    bpy.context.scene.frame_set(28)
    assert not checked()
    if edit == "value":
        key.co.y += 0.01
    elif edit == "time":
        key.co.x -= 2
    elif edit == "interpolation":
        key.interpolation = "CONSTANT"
    elif edit == "handle":
        key.handle_right_type = "FREE"
        key.handle_right.y += 0.01
    elif edit == "delete":
        curve.keyframe_points.remove(key)
    else:
        curve.auto_smoothing = "NONE" if curve.auto_smoothing != "NONE" else "CONT_ACCEL"
    curve.update()
    assert checked()
    assert "FINISHED" in bpy.ops.kinema.check_motion()
    assert not checked()


@pytest.mark.parametrize("edit", ["IK", "switch", "neighbour"])
def test_ik_and_neighbouring_keys(addon, arm6, api, checked, edit):
    import bpy

    wp = importlib.import_module(f"{addon.__name__}.ops.waypoints")
    assert "FINISHED" in bpy.ops.kinema.add_ik()
    if edit != "neighbour":
        arm6.kinema_motions[0].move = "LINEAR"
    assert api.generate(arm6).done
    assert not checked()
    if edit == "IK":
        target = arm6.pose.bones[wp.ik_bone_name(arm6)]
        target.location.x += 0.01
        target.keyframe_insert("location", index=0, frame=31)
    elif edit == "switch":
        arm6.kinema_ik_enabled = False
        arm6.keyframe_insert("kinema_ik_enabled", frame=31)
    else:
        _curve(addon, arm6).keyframe_points.insert(65, 1.5)
        assert wp.replacement_range(arm6) is None
    assert checked()


def test_other_slots_and_rigs(addon, arm6, api, checked):
    import bpy

    assert api.generate(arm6).done
    action = arm6.animation_data.action
    other = arm6.copy()
    bpy.context.scene.collection.objects.link(other)
    slot = action.slots.new(id_type="OBJECT", name="Other")
    other.animation_data.action_slot = slot
    bag = action.layers[0].strips[0].channelbag(slot, ensure=True)
    curve = _curve(addon, arm6)
    bag.fcurves.new(curve.data_path, index=curve.array_index).keyframe_points.insert(31, 0.7)
    bpy.context.view_layer.update()
    assert not checked()


@pytest.mark.parametrize("edit", ["mute", "retime", "curve", "hand"])
def test_check_reads_nla_playback(arm6, api, prefs, checked, edit):
    import bpy

    prefs.job_as_strips = True
    assert api.generate(arm6).done
    anim = arm6.animation_data
    track = next(t for t in anim.nla_tracks if t.strips[0].action == arm6.kinema_job_action)
    strip = track.strips[0]
    strip.select = not strip.select
    bpy.context.scene.frame_set(31)
    assert not checked()
    if edit == "mute":
        track.mute = True
    elif edit == "retime":
        strip.frame_end += 5
    elif edit == "curve":
        bag = strip.action.layers[0].strips[0].channelbag(strip.action_slot)
        bag.fcurves[0].keyframe_points[0].co.y += 0.1
    else:
        assert "FINISHED" in bpy.ops.kinema.key_joints()
    assert checked()


@pytest.mark.parametrize("strips", [False, True])
def test_switching_takes(addon, arm6, api, prefs, checked, strips):
    import bpy

    before = importlib.import_module(f"{addon.__name__}.ops.before_optimize")
    prefs.job_as_strips = strips
    assert api.generate(arm6).done
    assert "FINISHED" in bpy.ops.kinema.optimize_motion()
    try:
        assert not checked()
        assert before.play_before(arm6).done
        assert checked()
        assert before.play_optimized(arm6)
        assert not checked()
    finally:
        before.drop(arm6)


def test_dense_job_reuses_reads_until_edited(addon, arm6, api, checked, monkeypatch):
    import bpy

    refs = importlib.import_module(f"{addon.__name__}.ops.references")
    playback = importlib.import_module(f"{addon.__name__}.ops.playback")
    arm6.kinema_motions[0].frame_end = 321
    arm6.kinema_optimize_traces = False
    assert api.generate(arm6).done
    assert "FINISHED" in bpy.ops.kinema.optimize_motion()
    bpy.context.view_layer.update()
    curve = _curve(addon, arm6)
    assert len(curve.keyframe_points) == 321
    reads = []
    original = refs._curve

    def count_reads(fc):
        if len(fc.keyframe_points) == 321:
            reads.append(fc.data_path)
        return original(fc)

    monkeypatch.setattr(refs, "_curve", count_reads)
    playback.forget()
    assert not checked()
    assert reads
    reads.clear()
    for frame in (1, 150, 320):
        bpy.context.scene.frame_set(frame)
        assert not checked()
    assert not reads
    point = curve.keyframe_points[155]
    original_value = point.co.y
    point.co.y += 0.1
    curve.update()
    bpy.context.view_layer.update()
    assert checked()
    assert reads
    # FCurve.update() can reallocate the key array. Read the point again.
    curve.keyframe_points[155].co.y = original_value
    curve.update()
    bpy.context.view_layer.update()
    assert not checked()
    builder = importlib.import_module(f"{addon.__name__}.rig.builder")
    builder.joint_bones(arm6)[0].rotation_euler.y += 0.1
    assert "FINISHED" in bpy.ops.kinema.key_joints()
    assert checked()


def test_legacy_and_changed_fps(arm6, api, checked):
    import bpy

    assert api.generate(arm6).done
    render = bpy.context.scene.render
    render.fps += 1
    assert checked()
    render.fps -= 1
    assert not checked()
    arm6.kinema_motion_check_playback = ""
    assert "Check Again" in checked()
    assert "FINISHED" in bpy.ops.kinema.check_motion()
    assert not checked()
