"""What the Generate Motion button will replace, including unsaved edits (#224)."""

import importlib
from types import SimpleNamespace

import pytest

from ..conftest import requires_bpy
from . import test_joint_keys, test_strips
from .test_joint_keys import A, B, _curve

api, arm6, prefs = test_joint_keys.api, test_joint_keys.arm6, test_strips.prefs

pytestmark = requires_bpy


@pytest.fixture
def wp(addon, api, arm6):
    api.add_waypoint(arm6, "a", A)
    api.add_waypoint(arm6, "b", B)
    api.add_motion(arm6, "a", "b", 1, 61)
    return importlib.import_module(f"{addon.__name__}.ops.waypoints")


def test_first_generate_and_cancel(arm6, wp, monkeypatch):
    import bpy

    bone = wp.builder.joint_bones(arm6)[0]
    bone.keyframe_insert("rotation_euler", index=1, frame=62)
    bone.keyframe_insert("scale", index=0, frame=31)
    assert wp.replacement_range(arm6) is None
    bpy.context.scene.frame_set(31)
    assert "FINISHED" in bpy.ops.kinema.key_joints()
    assert wp.replacement_range(arm6) == (1, 61)
    before = wp.written_keys(arm6, 1, 62)
    action = arm6.animation_data.action

    def cancel(operator, event, **options):
        assert "1–61" in options["message"]
        assert options["confirm_text"] == "Replace Keys"
        return {"CANCELLED"}

    monkeypatch.setattr(wp, "active_rig", lambda context: arm6)
    context = SimpleNamespace(window_manager=SimpleNamespace(invoke_confirm=cancel))
    assert wp.KINEMA_OT_generate_motion.invoke(None, context, None) == {"CANCELLED"}
    assert wp.written_keys(arm6, 1, 62) == before
    assert arm6.animation_data.action == action
    assert not arm6.kinema_generated_job
    assert bpy.context.scene.frame_current == 31
    # The same execute path as confirming Replace Keys.
    assert "FINISHED" in bpy.ops.kinema.generate_motion()
    assert wp.replacement_range(arm6) is None
    assert wp.written_keys(arm6, 62, 62)


@pytest.mark.parametrize("edit", ["value", "handle", "interpolation", "delete", "legacy"])
def test_edit_generated_curve(addon, api, arm6, wp, edit):
    assert api.generate(arm6).done
    curve = _curve(addon, arm6)
    key = curve.keyframe_points[0]
    key.select_control_point = not key.select_control_point
    assert wp.replacement_range(arm6) is None
    if edit == "value":
        key.co.y += 0.1
    elif edit == "handle":
        key.handle_right.y += 0.1
    elif edit == "interpolation":
        key.interpolation = "CONSTANT"
    elif edit == "delete":
        curve.keyframe_points.remove(key)
    else:
        arm6.kinema_generated_keys = ""
    curve.update()
    assert wp.replacement_range(arm6) == (1, 61)
    assert api.generate(arm6).done
    assert wp.replacement_range(arm6) is None


def test_retime_and_switch_frame(arm6, api, wp):
    import bpy

    assert api.generate(arm6).done
    motion = arm6.kinema_motions[0]
    motion.frame_end = 81
    bone = wp.builder.joint_bones(arm6)[0]
    bone.keyframe_insert("rotation_euler", index=1, frame=82)
    assert wp.replacement_range(arm6) is None
    assert "FINISHED" in bpy.ops.kinema.add_ik()
    motion.move = "LINEAR"
    assert wp.replacement_range(arm6) == (1, 82)
    motion.move = "JOINT"
    bone.keyframe_insert("rotation_euler", index=1, frame=51)
    motion.frame_end = 41
    assert wp.replacement_range(arm6) == (1, 61)


def test_hand_action_over_job(arm6, api, wp, prefs):
    import bpy

    prefs.job_as_strips = True
    assert api.generate(arm6).done
    assert wp.replacement_range(arm6) is None
    bpy.context.scene.frame_set(31)
    assert "FINISHED" in bpy.ops.kinema.key_joints()
    hand = arm6.animation_data.action
    assert hand and hand != arm6.kinema_job_action
    assert wp.replacement_range(arm6) == (1, 61)
    assert arm6.animation_data.action == hand
    assert api.generate(arm6).done
    assert wp.replacement_range(arm6) is None


def test_other_slot_of_the_same_action(arm6, api, wp):
    assert api.generate(arm6).done
    action = arm6.animation_data.action
    slot = action.slots.new(id_type="OBJECT", name="another robot")
    bag = action.layers[0].strips[0].channelbag(slot, ensure=True)
    path, index = wp.joint_channel(wp.builder.joint_bones(arm6)[0])
    other = bag.fcurves.new(path, index=index)
    other.keyframe_points.insert(31, 0.3)
    assert wp.replacement_range(arm6) is None
    assert api.generate(arm6).done
    assert other.evaluate(31) == pytest.approx(0.3)


def test_key_in_offset_strip(arm6, wp, api):
    bone = wp.builder.joint_bones(arm6)[0]
    for frame in (1, 150):
        bone.keyframe_insert("rotation_euler", index=1, frame=frame)
    anim = arm6.animation_data
    track = anim.nla_tracks.new()
    strip = track.strips.new("mine", 101, anim.action)
    anim.action = None
    anim.nla_tracks.active = track
    track.select = strip.select = True
    anim.use_tweak_mode = True
    try:
        motion = arm6.kinema_motions[0]
        motion.frame_end, motion.frame_start = 129, 101
        assert wp.replacement_range(arm6) == (101, 129)
        assert anim.use_tweak_mode
        assert api.generate(arm6).done
        assert wp.replacement_range(arm6) is None
    finally:
        anim.use_tweak_mode = False


def test_edited_ik_target(arm6, wp, api):
    import bpy

    assert "FINISHED" in bpy.ops.kinema.add_ik()
    arm6.kinema_motions[0].move = "LINEAR"
    assert api.generate(arm6).done
    assert wp.replacement_range(arm6) is None
    goal = arm6.pose.bones[wp.ik_bone_name(arm6)]
    bpy.context.scene.frame_set(31)
    goal.location.x += 0.1
    assert goal.keyframe_insert("location", index=0, frame=31)
    assert wp.replacement_range(arm6) == (1, 62)
