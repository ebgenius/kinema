"""What the Generate Motion button will replace, including unsaved edits (#224)."""

import importlib
from types import SimpleNamespace

import pytest

from ..conftest import requires_bpy
from . import test_joint_keys, test_references, test_strips
from .test_before_optimize import _kept_containers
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
    context = SimpleNamespace(
        scene=bpy.context.scene, window_manager=SimpleNamespace(invoke_confirm=cancel)
    )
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
    assert wp.replacement_range(arm6) is None  # Only the switch can be keyed on 82.
    motion.move = "JOINT"
    bone.keyframe_insert("rotation_euler", index=1, frame=51)
    motion.frame_end = 41
    assert wp.replacement_range(arm6) == (1, 61)


def test_delete_all_keys(arm6, wp, api):
    assert wp.replacement_range(arm6) is None
    assert api.generate(arm6).done
    arm6.animation_data_clear()
    assert wp.replacement_range(arm6) == (1, 61)


def test_modifier_survives_when_keys_are_outside_job(arm6, wp, addon, api):
    motion = arm6.kinema_motions[0]
    motion.frame_start, motion.frame_end = 10, 20
    bone = wp.builder.joint_bones(arm6)[0]
    for frame in (1, 61):
        bone.keyframe_insert("rotation_euler", index=1, frame=frame)
    curve = _curve(addon, arm6)
    modifier = curve.modifiers.new("CYCLES")
    modifier.cycles_after = 2
    assert wp.replacement_range(arm6) is None
    assert api.generate(arm6).done
    curve = _curve(addon, arm6)
    assert [p.co.x for p in curve.keyframe_points] == [1, 10, 20, 61]
    assert curve.modifiers[0].type == "CYCLES"
    assert curve.modifiers[0].cycles_after == 2


def test_sampled_curve_on_first_generation(arm6, wp, addon):
    bone = wp.builder.joint_bones(arm6)[0]
    for frame in (1, 61):
        bone.keyframe_insert("rotation_euler", index=1, frame=frame)
    curve = _curve(addon, arm6)
    curve.convert_to_samples(1, 61)
    assert curve.sampled_points and not curve.keyframe_points
    assert wp.replacement_range(arm6) == (1, 61)
    before = wp.written_keys(arm6, 1, 61)
    curve.sampled_points[1].co.y += 0.1
    assert wp.written_keys(arm6, 1, 61) != before


@pytest.mark.parametrize("edit", ["mute", "extrapolation", "modifier"])
def test_curve_edits(addon, api, arm6, wp, edit):
    assert api.generate(arm6).done
    curve = _curve(addon, arm6)
    if edit == "modifier":
        modifier = curve.modifiers.new("CYCLES")
        before = wp.written_keys(arm6, 1, 61)
        modifier.cycles_after = 2
        assert wp.written_keys(arm6, 1, 61) != before
    elif edit == "mute":
        curve.mute = True
    else:
        curve.extrapolation = "LINEAR"
    assert wp.replacement_range(arm6) == (1, 61)


@pytest.mark.parametrize("reason", ["uneven", "IK target", "marker"])
def test_refusal_precedes_confirmation(arm6, wp, reason, monkeypatch):
    import bpy

    bone = wp.builder.joint_bones(arm6)[0]
    bone.keyframe_insert("rotation_euler", index=1, frame=31)
    if reason == "uneven":
        arm6.pose.bones[wp.builder.ROOT_BONE].scale.x = 2
    elif reason == "IK target":
        arm6.kinema_motions[0].move = "LINEAR"
    else:
        arm6.kinema_waypoints[0].marker.location.x += 50
    bpy.context.view_layer.update()
    messages = []
    operator = SimpleNamespace(report=lambda level, text: messages.append(text))
    monkeypatch.setattr(wp, "active_rig", lambda context: arm6)
    context = SimpleNamespace(scene=bpy.context.scene)
    assert wp.KINEMA_OT_generate_motion.invoke(operator, context, None) == {"CANCELLED"}
    assert reason in messages[0]
    assert not arm6.kinema_generated_job


@pytest.mark.parametrize(
    "edit", ["outside", "scale", "delete", "before", "other slot", "smoothing", "key type"]
)
def test_whole_copy_is_at_risk(arm6, wp, api, edit):
    assert api.generate(arm6).done
    before = wp.before_optimize
    bone = wp.builder.joint_bones(arm6)[0]
    if edit == "before":
        bone.keyframe_insert("rotation_euler", index=1, frame=31)
    before.keep(arm6, 1, 61, [])
    try:
        # Simulate the new baseline after the solver writes the active Action.
        arm6.kinema_generated_keys = wp.written_keys(arm6, 1, 61)
        copy = before.kept(arm6)
        if edit != "before":
            assert wp.replacement_range(arm6) is None
        bag = _kept_containers(before, copy)[0]
        if edit == "delete":
            for curve in list(bag):
                bag.remove(curve)
        elif edit == "scale":
            bag.new(bone.path_from_id("scale"), index=0).keyframe_points.insert(31, 1.5)
        elif edit == "outside":
            bag[0].keyframe_points.insert(200, 0.2)
        elif edit == "smoothing":
            curve = bag[0]
            curve.auto_smoothing = "NONE" if curve.auto_smoothing != "NONE" else "CONT_ACCEL"
        elif edit == "key type":
            bag[0].keyframe_points[0].type = "BREAKDOWN"
        elif edit == "other slot":
            slot = copy.slots.new(id_type="OBJECT", name="another robot")
            other = copy.layers[0].strips[0].channelbag(slot, ensure=True)
            other.fcurves.new("location", index=0).keyframe_points.insert(200, 0.2)
        assert wp.replacement_range(arm6) == (1, 61)
    finally:
        before.drop(arm6)


def test_job_emptied_before_optimize_still_warns(arm6, api, wp):
    assert api.generate(arm6).done
    for bag in wp.own_fcurve_containers(arm6):
        for curve in list(bag):
            bag.remove(curve)
    assert wp.written_keys(arm6, 1, 61) == ""
    before = wp.before_optimize
    before.keep(arm6, 1, 61, [])
    try:
        assert before.copy_changed(before.kept(arm6))
    finally:
        before.drop(arm6)


def test_hand_action_over_job(arm6, api, wp, prefs):
    import bpy

    prefs.job_as_strips = True
    assert api.generate(arm6).done
    assert arm6.animation_data.action is None
    assert wp.replacement_range(arm6) is None
    assert api.generate(arm6).done
    assert wp.replacement_range(arm6) is None
    bpy.context.scene.frame_set(31)
    # A legacy overlay or a key inserted directly through Blender.
    bone = wp.builder.joint_bones(arm6)[0]
    assert bone.keyframe_insert("rotation_euler", index=1, frame=31)
    hand = arm6.animation_data.action
    assert hand and hand != arm6.kinema_job_action
    assert wp.replacement_range(arm6) == (1, 61)
    assert arm6.animation_data.action == hand
    assert api.generate(arm6).done
    assert wp.replacement_range(arm6) is None


@pytest.mark.parametrize("channel", ["scale", "IK"])
def test_hand_channel_absent_from_strip_job(arm6, api, wp, prefs, channel):
    import bpy

    prefs.job_as_strips = True
    assert "FINISHED" in bpy.ops.kinema.add_ik()
    assert api.generate(arm6).done
    if channel == "IK":
        bone, prop = arm6.pose.bones[wp.ik_bone_name(arm6)], "location"
    else:
        bone, prop = wp.builder.joint_bones(arm6)[0], "scale"
    assert bone.keyframe_insert(prop, index=0, frame=31)
    assert arm6.animation_data.action != arm6.kinema_job_action
    assert wp.replacement_range(arm6) is None  # Joint motion writes neither hand channel.
    assert api.generate(arm6).done
    assert any(
        c.data_path == bone.path_from_id(prop) and c.keyframe_points[0].co.x == 31
        for bag in wp.own_fcurve_containers(arm6) for c in bag
    )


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


@pytest.mark.parametrize(
    "repeat, animated, end",
    [
        (0, False, 129), (1, False, 129), (2, False, 250),
        (2.25, False, 399), (2.5, False, 399),
        (1, True, 250), (2, True, 399),
    ],
)
def test_key_in_offset_strip(arm6, wp, api, repeat, animated, end):
    import bpy

    if repeat:
        assert "FINISHED" in bpy.ops.kinema.add_ik()
        goal = arm6.pose.bones[wp.ik_bone_name(arm6)]
        for frame in (40, 50):
            goal.keyframe_insert("scale", index=0, frame=frame)
    bone = wp.builder.joint_bones(arm6)[0]
    for frame in (1, 150):
        bone.keyframe_insert("rotation_euler", index=1, frame=frame)
    anim = arm6.animation_data
    track = anim.nla_tracks.new()
    strip = track.strips.new("mine", 101, anim.action)
    strip.repeat = repeat or 1
    if animated:
        # The same Action key plays twice even with repeat set to one.
        strip.use_animated_time = True
        for frame, at in [(101, 40), (160, 50), (235, 40)]:
            strip.strip_time = at
            assert strip.keyframe_insert("strip_time", frame=frame)
    anim.action = None
    anim.nla_tracks.active = track
    track.select = strip.select = True
    anim.use_tweak_mode = True
    try:
        motion = arm6.kinema_motions[0]
        motion.frame_end, motion.frame_start = 129, 101
        # Only the affected joint key extends the warning on repeated
        # playback. Scale keys stay untouched, even with animated time.
        if animated:
            assert wp.replacement_range(arm6) is None
            assert bone.keyframe_insert("rotation_euler", index=1, frame=110)
        assert wp.replacement_range(arm6) == (101, end)
        assert anim.use_tweak_mode
        assert api.generate(arm6).done
        assert tuple(arm6.kinema_generated_range) == (101, 129)
        assert wp.replacement_range(arm6) is None
        before = wp.before_optimize
        before.keep(arm6, 101, 129, [])
        try:
            assert wp.replacement_range(arm6) is None
            copy = before.kept(arm6)
            curve = next(iter(_kept_containers(before, copy)[0]))
            curve.keyframe_points.insert(11, 0.7)
            assert wp.replacement_range(arm6) == (101, 129)
        finally:
            before.drop(arm6)
    finally:
        anim.use_tweak_mode = False


def test_optimized_edge_in_offset_strip(arm6, wp, api):
    import bpy

    for frame in (1, 150):
        arm6.keyframe_insert("scale", index=0, frame=frame)
    anim = arm6.animation_data
    track = anim.nla_tracks.new()
    strip = track.strips.new("offset", 11, anim.action)
    anim.action = None
    anim.nla_tracks.active = track
    track.select = strip.select = True
    anim.use_tweak_mode = True
    try:
        motion = arm6.kinema_motions[0]
        motion.frame_end, motion.frame_start = 71, 11
        assert api.generate(arm6).done
        assert "FINISHED" in bpy.ops.kinema.optimize_motion()
        assert wp.replacement_range(arm6) is None
        motion.frame_end = 91
        assert wp.replacement_range(arm6) is None
        switch = next(
            c for bag in wp.own_fcurve_containers(arm6) for c in bag
            if c.data_path == "kinema_ik_enabled"
        )
        point = next(p for p in switch.keyframe_points if p.co.x == 62)
        point.co.y = 1 - point.co.y
        assert wp.replacement_range(arm6) == (11, 91)
    finally:
        anim.use_tweak_mode = False


@pytest.mark.parametrize("side", ["earlier", "later"])
@pytest.mark.parametrize("regenerate", [False, True])
def test_optimize_switches_when_extending_job(arm6, wp, api, side, regenerate):
    import bpy

    motion = arm6.kinema_motions[0]
    motion.frame_end, motion.frame_start = 71, 11
    assert api.generate(arm6).done
    assert "FINISHED" in bpy.ops.kinema.optimize_motion()
    if regenerate:
        assert api.generate(arm6).done
    assert wp.replacement_range(arm6) is None
    if side == "earlier":
        motion.frame_start = 1
        edge, expected = 10, (1, 71)
    else:
        api.add_waypoint(arm6, "c", test_joint_keys.C)
        api.add_motion(arm6, "b", "c", 71, 131)
        edge, expected = 72, (11, 131)
    assert wp.replacement_range(arm6) is None
    switch = next(
        c for bag in wp.own_fcurve_containers(arm6) for c in bag
        if c.data_path == "kinema_ik_enabled"
    )
    if regenerate:
        # Regenerating a Joint job retired the Optimize guards. A new
        # hand switch there still needs confirmation when the job grows.
        assert all(p.co.x != edge for p in switch.keyframe_points)
        switch.keyframe_points.insert(edge, 1.0)
    else:
        wp.builder.joint_bones(arm6)[0].keyframe_insert("rotation_euler", index=1, frame=edge)
    assert wp.replacement_range(arm6) == expected


@pytest.mark.parametrize("case", ["pre-existing", "deleted", "revert", "repeat"])
def test_switch_ownership_on_nla(arm6, wp, api, prefs, case):
    import bpy

    prefs.job_as_strips = True
    if case == "pre-existing":
        arm6.keyframe_insert("kinema_ik_enabled", frame=62)
    assert api.generate(arm6).done
    assert "FINISHED" in bpy.ops.kinema.optimize_motion()
    if case == "repeat":
        assert "FINISHED" in bpy.ops.kinema.optimize_motion()
    if case in {"revert", "repeat"}:
        assert "FINISHED" in bpy.ops.kinema.revert_optimize()
    if case == "deleted":
        switch = next(
            c for bag in wp.own_fcurve_containers(arm6) for c in bag
            if c.data_path == "kinema_ik_enabled"
        )
        switch.keyframe_points.remove(next(p for p in switch.keyframe_points if p.co.x == 62))
    assert wp.replacement_range(arm6) is None
    arm6.kinema_motions[0].frame_end = 81
    if case in {"pre-existing", "deleted"}:
        assert wp.replacement_range(arm6) == (1, 81)
    else:
        assert wp.replacement_range(arm6) is None
    assert api.generate(arm6).done
    assert wp.replacement_range(arm6) is None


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
    assert wp.replacement_range(arm6) == (1, 61)


@pytest.mark.parametrize("retained", [False, True])
def test_group_changes(arm6, wp, api, addon, retained):
    assert api.generate(arm6).done
    curve = _curve(addon, arm6)
    if curve.group is None:
        action = arm6.animation_data.action
        bag = action.layers[0].strips[0].channelbag(arm6.animation_data.action_slot)
        curve.group = bag.groups.new("FK")
    # Start with a grouped curve, then change only the group.
    arm6.kinema_generated_keys = wp.written_keys(arm6, 1, 61)
    before = wp.before_optimize
    try:
        if retained:
            before.keep(arm6, 1, 61, [])
            bag = _kept_containers(before, before.kept(arm6))[0]
            curve = bag.find(curve.data_path, index=curve.array_index)
        assert wp.replacement_range(arm6) is None
        group = curve.group
        group.mute = True
        assert wp.replacement_range(arm6) == (1, 61)
        group.mute = False
        assert wp.replacement_range(arm6) is None
        group.name = "Shoulder"
        assert wp.replacement_range(arm6) == (1, 61)
    finally:
        if retained:
            before.drop(arm6)


@pytest.mark.parametrize("moving", [False, True])
def test_switch_after_final_hold(arm6, wp, api, addon, moving):
    import bpy

    assert "FINISHED" in bpy.ops.kinema.add_ik()
    empty = bpy.data.objects.new("Conveyor", None)
    bpy.context.scene.collection.objects.link(empty)
    waypoint = arm6.kinema_waypoints[0]
    waypoint.reference = empty
    arm6.kinema_motions[0].end = waypoint.uid
    empty.keyframe_insert("location", frame=1)
    empty.location.x = 0.01 if moving else 0.0
    empty.keyframe_insert("location", frame=61)
    bone = wp.builder.joint_bones(arm6)[0]
    bone.rotation_euler.y = 0.7
    assert bone.keyframe_insert("rotation_euler", index=1, frame=62)
    assert wp.replacement_range(arm6) is None
    assert api.generate(arm6).done
    assert tuple(arm6.kinema_generated_range) == (1, 61)
    assert bool(arm6.get(wp.PROP_SWITCHES)) == moving
    assert wp.replacement_range(arm6) is None
    curve = _curve(addon, arm6)
    point = next(p for p in curve.keyframe_points if p.co.x == 62)
    assert point.co.y == pytest.approx(0.7)
    assert wp.written_keys(arm6, 62, 62)
    curve.keyframe_points.remove(point)
    assert not wp.written_keys(arm6, 62, 62)


@pytest.mark.parametrize("edit", ["marker", "ancestor"])
def test_preview_preserves_reference_chain_and_markers(arm6, wp, edit, monkeypatch):
    import bpy

    gantry = test_references._gantry(arm6)
    empty = test_references._empty("Workpiece")
    test_references._on_bone(empty, gantry, "Carriage")
    arm6.kinema_waypoints[0].reference = empty
    target = (
        gantry.pose.bones["Carriage"] if edit == "ancestor" else arm6.kinema_waypoints[1].marker
    )
    target.keyframe_insert("location", index=0, frame=31)
    wp.builder.joint_bones(arm6)[0].keyframe_insert("rotation_euler", index=1, frame=31)
    bpy.context.scene.frame_set(31)
    initial = target.location.x
    target.location.x += 0.001
    bpy.context.view_layer.update()
    monkeypatch.setattr(wp, "active_rig", lambda context: arm6)
    context = SimpleNamespace(
        scene=bpy.context.scene,
        window_manager=SimpleNamespace(invoke_confirm=lambda *a, **kw: {"CANCELLED"}),
    )
    assert wp.KINEMA_OT_generate_motion.invoke(None, context, None) == {"CANCELLED"}
    bpy.context.view_layer.update()
    assert target.location.x == pytest.approx(initial + 0.001)
    bpy.context.scene.frame_set(31)
    assert target.location.x == pytest.approx(initial)


def test_preview_does_not_run_frame_handlers(arm6, wp, monkeypatch):
    import bpy

    empty = test_references._empty("Workpiece")
    waypoint = arm6.kinema_waypoints[0]
    waypoint.reference = empty
    arm6.kinema_motions[0].end = waypoint.uid
    wp.builder.joint_bones(arm6)[0].keyframe_insert("rotation_euler", index=1, frame=31)
    monkeypatch.setattr(wp, "active_rig", lambda context: arm6)
    context = SimpleNamespace(
        scene=bpy.context.scene,
        window_manager=SimpleNamespace(invoke_confirm=lambda *a, **kw: {"CANCELLED"}),
    )
    frames = []

    def observe(scene, *_):
        frames.append(scene.frame_current)

    bpy.app.handlers.frame_change_post.append(observe)
    try:
        assert wp.KINEMA_OT_generate_motion.invoke(None, context, None) == {"CANCELLED"}
        assert not frames
    finally:
        bpy.app.handlers.frame_change_post.remove(observe)


@pytest.mark.parametrize("case", ["cancel", "refused", "playing"])
def test_cancel_referenced_hold_preserves_pose(arm6, wp, monkeypatch, case):
    import bpy

    scene = bpy.context.scene
    empty = bpy.data.objects.new("Conveyor", None)
    scene.collection.objects.link(empty)
    waypoint = arm6.kinema_waypoints[0]
    waypoint.reference = empty
    arm6.kinema_motions[0].end = waypoint.uid
    root = arm6.pose.bones[wp.builder.ROOT_BONE]
    bone = wp.builder.joint_bones(arm6)[0]
    root.keyframe_insert("scale", frame=1)
    bone.keyframe_insert("rotation_euler", index=1, frame=31)
    before = wp.before_optimize
    if case == "playing":
        before.keep(arm6, 1, 61, [])
    try:
        if case == "playing":
            assert before.play_before(arm6).done
        scene.frame_set(31, subframe=0.25)
        if case != "cancel":
            root.scale.x = 2
        scale = tuple(root.scale)
        bone.rotation_euler.y = 0.3
        bpy.context.view_layer.update()
        action = arm6.animation_data.action
        monkeypatch.setattr(wp, "active_rig", lambda context: arm6)
        messages = []
        operator = SimpleNamespace(report=lambda level, text: messages.append(text))
        context = SimpleNamespace(
            scene=scene,
            window_manager=SimpleNamespace(invoke_confirm=lambda *a, **kw: {"CANCELLED"}),
        )
        assert wp.KINEMA_OT_generate_motion.invoke(operator, context, None) == {"CANCELLED"}
        if case == "refused":
            assert "uneven" in messages[0]
        else:
            assert not messages
        bpy.context.view_layer.update()
        assert arm6.animation_data.action == action
        assert (scene.frame_current, scene.frame_subframe) == (31, 0.25)
        assert tuple(root.scale) == scale
        assert bone.rotation_euler.y == pytest.approx(0.3)
        scene.frame_set(31)
        assert tuple(root.scale) == (1, 1, 1)
        assert bone.rotation_euler.y != pytest.approx(0.3)
    finally:
        if case == "playing":
            before.drop(arm6)


def test_final_hold_while_copy_moves_with_reference(arm6, wp, api):
    import bpy

    assert "FINISHED" in bpy.ops.kinema.add_ik()
    empty = bpy.data.objects.new("Conveyor", None)
    bpy.context.scene.collection.objects.link(empty)
    waypoint = arm6.kinema_waypoints[0]
    waypoint.reference = empty
    arm6.kinema_motions[0].end = waypoint.uid
    arm6.keyframe_insert("location", frame=1)
    assert api.generate(arm6).done
    before = wp.before_optimize
    before.keep(arm6, 1, 61, [])
    try:
        assert before.play_before(arm6).done
        empty.keyframe_insert("location", frame=1)
        for obj in (arm6, empty):
            obj.location.x = 0.01
            obj.keyframe_insert("location", frame=61)
        assert wp.replacement_range(arm6) == (1, 61)
        assert before.playing_before(arm6)
        assert api.generate(arm6).done
        assert tuple(arm6.kinema_generated_range) == (1, 61)
    finally:
        before.drop(arm6)


@pytest.mark.parametrize("channel", ["location", "scale"])
def test_ik_interpolation_outside_job(arm6, wp, api, channel, monkeypatch):
    import bpy

    assert "FINISHED" in bpy.ops.kinema.add_ik()
    goal = arm6.pose.bones[wp.ik_bone_name(arm6)]
    for frame in (100, 120):
        assert goal.keyframe_insert(channel, index=0, frame=frame)
    curve = next(
        c for bag in wp.own_fcurve_containers(arm6) for c in bag
        if c.data_path == goal.path_from_id(channel)
    )
    for point in curve.keyframe_points:
        point.interpolation = "BEZIER"
    assert wp.replacement_range(arm6) is None
    assert api.generate(arm6).done
    assert tuple(arm6.kinema_generated_range) == (1, 61)
    # Both the original and the working copy retain the authored interpolation.
    assert all(p.interpolation == "BEZIER" for p in curve.keyframe_points)
    curve = next(
        c for bag in wp.own_fcurve_containers(arm6) for c in bag
        if c.data_path == goal.path_from_id(channel)
    )
    assert all(p.interpolation == "BEZIER" for p in curve.keyframe_points)
    assert wp.replacement_range(arm6) is None
    curve.keyframe_points[0].interpolation = "CONSTANT"
    wp.builder.joint_bones(arm6)[0].keyframe_insert("rotation_euler", index=1, frame=31)
    assert wp.replacement_range(arm6) == (1, 61)
    joint_edit = wp.written_keys(arm6, 1, 61)

    def cancel(operator, event, **options):
        assert "1–61" in options["message"]
        return {"CANCELLED"}

    monkeypatch.setattr(wp, "active_rig", lambda context: arm6)
    context = SimpleNamespace(
        scene=bpy.context.scene, window_manager=SimpleNamespace(invoke_confirm=cancel)
    )
    assert wp.KINEMA_OT_generate_motion.invoke(None, context, None) == {"CANCELLED"}
    assert wp.written_keys(arm6, 1, 61) == joint_edit
    assert curve.keyframe_points[0].interpolation == "CONSTANT"
    curve.keyframe_points[0].interpolation = "LINEAR"
    assert wp.replacement_range(arm6) == (1, 61)


def test_root_scale_on_playing_copy_does_not_refuse_job(arm6, wp, api, monkeypatch):
    import bpy

    assert api.generate(arm6).done
    root = arm6.pose.bones[wp.builder.ROOT_BONE]
    root.keyframe_insert("scale", index=0, frame=1)
    before = wp.before_optimize
    before.keep(arm6, 1, 61, [])
    try:
        assert before.play_before(arm6).done
        copy = before.kept(arm6)
        root.scale.x = 2
        root.keyframe_insert("scale", index=0, frame=1)
        bpy.context.scene.frame_set(1)
        assert wp.uneven_root(arm6)
        monkeypatch.setattr(wp, "active_rig", lambda context: arm6)
        context = SimpleNamespace(
            scene=bpy.context.scene,
            window_manager=SimpleNamespace(invoke_confirm=lambda *a, **kw: {"CANCELLED"}),
        )
        assert wp.KINEMA_OT_generate_motion.invoke(None, context, None) == {"CANCELLED"}
        assert arm6.animation_data.action == copy and before.playing_before(arm6)
        assert root.scale.x == 2
        assert api.generate(arm6).done
        assert root.scale.x == 1
    finally:
        before.drop(arm6)


@pytest.mark.parametrize("reason", ["IK target", "marker"])
def test_pending_marker_sync_refusal(arm6, wp, reason, monkeypatch):
    import bpy

    bone = wp.builder.joint_bones(arm6)[0]
    bone.keyframe_insert("rotation_euler", index=1, frame=31)
    waypoint = arm6.kinema_waypoints[0]
    marker = waypoint.marker
    marker.parent = None
    if reason == "IK target":
        arm6.kinema_motions[0].move = "LINEAR"
    else:
        marker.location.x += 50
    bpy.context.view_layer.update()
    saved = tuple(waypoint.pose), tuple(waypoint.taught), marker.matrix_world.copy()
    messages = []
    operator = SimpleNamespace(report=lambda level, text: messages.append(text))
    monkeypatch.setattr(wp, "active_rig", lambda context: arm6)
    context = SimpleNamespace(scene=bpy.context.scene)
    assert wp.KINEMA_OT_generate_motion.invoke(operator, context, None) == {"CANCELLED"}
    assert reason in messages[0]
    assert marker.parent is None
    assert (tuple(waypoint.pose), tuple(waypoint.taught), marker.matrix_world) == saved
    assert not arm6.kinema_generated_job


def test_preview_matches_sync_after_reparent(arm6, wp):
    import bpy

    waypoint = arm6.kinema_waypoints[0]
    original = tuple(waypoint.pose)
    empty = bpy.data.objects.new("Workpiece", None)
    bpy.context.scene.collection.objects.link(empty)
    waypoint.marker.parent = empty
    waypoint.marker.location.x += 0.1
    bpy.context.view_layer.update()
    preview = wp.references.preview_sync(arm6, waypoint)
    assert preview.pose_space == preview.reference == empty
    assert tuple(preview.pose) != original
    assert tuple(waypoint.pose) == original and waypoint.pose_space is None
    wp.references.sync(arm6, waypoint)
    assert tuple(preview.pose) == pytest.approx(tuple(waypoint.pose))
    assert tuple(preview.taught) == tuple(waypoint.taught)


@pytest.mark.parametrize("change", ["new parent", "deleted parent"])
def test_cancel_before_marker_sync(arm6, wp, change, monkeypatch):
    import bpy

    empty = bpy.data.objects.new("Workpiece", None)
    bpy.context.scene.collection.objects.link(empty)
    waypoint = arm6.kinema_waypoints[0]
    if change == "new parent":
        waypoint.marker.parent = empty
    else:
        waypoint.reference = empty
        bpy.data.objects.remove(empty, do_unlink=True)
    bpy.context.view_layer.update()
    wp.builder.joint_bones(arm6)[0].keyframe_insert("rotation_euler", index=1, frame=31)

    def state():
        return (waypoint.marker.parent, waypoint.reference, waypoint.pose_space,
                tuple(waypoint.pose), tuple(waypoint.taught), waypoint.marker.matrix_basis.copy())

    saved = state()
    monkeypatch.setattr(wp, "active_rig", lambda context: arm6)
    context = SimpleNamespace(
        scene=bpy.context.scene,
        window_manager=SimpleNamespace(invoke_confirm=lambda *a, **kw: {"CANCELLED"}),
    )
    assert wp.KINEMA_OT_generate_motion.invoke(None, context, None) == {"CANCELLED"}
    assert state() == saved
    assert not arm6.kinema_generated_job
