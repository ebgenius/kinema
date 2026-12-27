"""Motion Check follows the playing curves independently of Generate's guard (#225)."""

import importlib
import math

import pytest

from ..conftest import requires_bpy
from . import test_joint_keys, test_mimic, test_nullspace, test_strips
from .test_joint_keys import A, B, C, _curve

api, arm6, prefs = test_joint_keys.api, test_joint_keys.arm6, test_strips.prefs
gripper = test_mimic.gripper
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


@pytest.mark.parametrize("edit", ["marker", "reference", "key_all", "retime"])
def test_recheck_flags_both_joint_moves_missing_the_shared_waypoint(
    addon, arm6, api, checked, edit
):
    import bpy

    api.add_waypoint(arm6, "c", C)
    api.add_motion(arm6, "b", "c", 61, 121)
    waypoint = arm6.kinema_waypoints["b"]
    if edit == "reference":
        table = bpy.data.objects.new("Table", None)
        bpy.context.scene.collection.objects.link(table)
        waypoint.reference = table
    generated = api.generate(arm6)
    assert generated.done and generated.flagged == 0
    assert not checked()
    scene = bpy.context.scene
    if edit == "marker":
        waypoint.marker.location.x += 0.02
    elif edit == "reference":
        table.keyframe_insert(data_path="location", frame=1)
        table.location.x += 0.02
        table.keyframe_insert(data_path="location", frame=61)
    elif edit == "key_all":
        scene.frame_set(61)
        pose = importlib.import_module(f"{addon.__name__}.ops.pose")
        pose.apply_joint_values(arm6, [B[0], B[1] + 0.15, *B[2:]])
        assert "FINISHED" in bpy.ops.kinema.key_joints()
    else:
        for joint in range(len(B)):
            curve = _curve(addon, arm6, joint)
            curve.keyframe_points[1].co_ui.x = 81
            curve.update()

    scene.frame_set(1)
    assert checked()
    report = api.check(arm6)
    assert report.done and report.flagged == 2
    assert not checked()
    for row in arm6.kinema_motion_check:
        assert row.end_miss > 0.01
        if edit in {"marker", "reference"}:
            assert row.end_miss == pytest.approx(0.02, abs=1e-5)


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


@pytest.mark.parametrize("edit", ["hold", "tip", "solver", "off", "target", "joint", "fk"])
def test_unkeyed_inputs(addon, arm6, api, checked, edit):
    import bpy

    wp = importlib.import_module(f"{addon.__name__}.ops.waypoints")
    assert "FINISHED" in bpy.ops.kinema.add_ik()
    arm6.kinema_motions[0].move = "LINEAR"
    assert api.generate(arm6).done
    joint = wp.builder.joint_bones(arm6)[3]
    target = arm6.pose.bones[wp.ik_bone_name(arm6)]
    if edit in {"target", "joint", "fk"}:
        # Leave one channel for the animator to set by hand.
        if edit in {"joint", "fk"}:
            if edit == "fk":
                arm6.kinema_solver_mode = "OFF"
            else:
                joint.kinema_ik_hold = True
            channel = joint.path_from_id("rotation_euler"), 1
        else:
            channel = target.path_from_id("location"), 0
        anim = arm6.animation_data
        bag = anim.action.layers[0].strips[0].channelbag(anim.action_slot)
        curve = next(fc for fc in bag.fcurves if (fc.data_path, fc.array_index) == channel)
        bag.fcurves.remove(curve)
        assert "FINISHED" in bpy.ops.kinema.check_motion()
    bpy.context.scene.frame_set(25)
    assert not checked()
    if edit == "hold":
        joint.kinema_ik_hold = True
    elif edit == "tip":
        arm6.kinema_ik_tip = 0
    elif edit in {"solver", "off"}:
        arm6.kinema_solver_mode = "OFF" if edit == "off" else "PYROKI"
    elif edit in {"joint", "fk"}:
        joint.rotation_euler.y += 0.1
    else:
        target.location.x += 0.1
    assert checked()


@pytest.mark.parametrize("strips", [False, True])
@pytest.mark.parametrize("case", ["joint", "hold", "solver", "tip", "animated_tip", "solved"])
def test_joint_without_a_curve(addon, arm6, api, checked, prefs, strips, case):
    """Only joints that live IK actually controls can change just by scrubbing."""
    import bpy

    builder = importlib.import_module(f"{addon.__name__}.rig.builder")
    prefs.job_as_strips = strips
    assert "FINISHED" in bpy.ops.kinema.add_ik()
    if case != "joint":
        arm6.kinema_motions[0].move = "LINEAR"
    assert api.generate(arm6).done
    joint = builder.joint_bones(arm6)[3]
    curve = _curve(addon, arm6, 3)
    action = curve.id_data
    bag = action.layers[0].strips[0].channelbags[0]
    bag.fcurves.remove(curve)
    if case == "hold":
        joint.kinema_ik_hold = True
        joint.keyframe_insert("kinema_ik_hold", frame=1)
    elif case == "solver":
        arm6.kinema_solver_mode = "OFF"
        arm6.keyframe_insert("kinema_solver_mode", frame=1)
    elif case == "tip":
        arm6.kinema_ik_tip = 1
    elif case in {"animated_tip", "solved"}:
        arm6.kinema_ik_tip = 1
        arm6.keyframe_insert("kinema_ik_tip", frame=1)
        arm6.kinema_ik_tip = 2 if case == "animated_tip" else -1
        arm6.keyframe_insert("kinema_ik_tip", frame=31)
    scene = bpy.context.scene
    scene.frame_set(10)
    assert "FINISHED" in bpy.ops.kinema.check_motion()
    angles = []
    for frame in (10, 40, 55, 20):
        scene.frame_set(frame)
        angles.append(joint.rotation_euler.y)
        assert not checked()
    if case == "solved":
        assert max(angles) - min(angles) > 1e-5
    else:
        assert max(angles) - min(angles) < 1e-5
        joint.rotation_euler.y += 0.1
        assert checked()


@pytest.mark.parametrize("edit", ["expression", "binding", "mute", "remove"])
def test_mimic_driver_is_an_input_but_its_value_is_not(addon, api, gripper, edit):
    import bpy

    panel = importlib.import_module(f"{addon.__name__}.ui.panel")
    api.add_waypoint(gripper, "a", [0.0, 0.0])
    api.add_waypoint(gripper, "b", [0.4, 0.03])
    api.add_motion(gripper, "a", "b", 1, 41)
    assert api.generate(gripper).done
    scene = bpy.context.scene
    for frame, value in ((1, 0.0), (41, -0.03), (1, 0.0)):
        scene.frame_set(frame)
        assert test_mimic._value(gripper, "grip_mirror") == pytest.approx(value)
        assert not panel.check_outdated(gripper, scene)
    drivers = gripper.animation_data.drivers
    curve = next(fc for fc in drivers if '"grip_mirror"' in fc.data_path)
    if edit == "expression":
        curve.driver.expression = "-q * 0.5"
    elif edit == "binding":
        target = curve.driver.variables[0].targets[0]
        if target.bone_target:
            target.bone_target = "lift"
        else:
            target.data_path = 'pose.bones["lift"].rotation_euler[1]'
    elif edit == "mute":
        curve.mute = True
    else:
        drivers.remove(curve)
    assert panel.check_outdated(gripper, scene)


@pytest.mark.parametrize("control", ["kinema_ik_hold", "kinema_ik_tip"])
def test_keyed_controls_follow_their_curves(addon, arm6, api, checked, control):
    import bpy

    builder = importlib.import_module(f"{addon.__name__}.rig.builder")
    assert "FINISHED" in bpy.ops.kinema.add_ik()
    assert api.generate(arm6).done
    hold = control == "kinema_ik_hold"
    owner = builder.joint_bones(arm6)[3] if hold else arm6
    owner.keyframe_insert(control, frame=1)
    setattr(owner, control, True if hold else 0)
    owner.keyframe_insert(control, frame=31)
    assert checked()
    assert "FINISHED" in bpy.ops.kinema.check_motion()
    for frame in (1, 45, 10):
        bpy.context.scene.frame_set(frame)
        assert not checked()
    setattr(owner, control, True if hold else 0)
    owner.keyframe_insert(control, frame=12)
    assert checked()


def test_seven_axis_swivel_and_strength(addon, fixture_dir, clean_scene):
    import bpy

    builder = importlib.import_module(f"{addon.__name__}.rig.builder")
    handlers = importlib.import_module(f"{addon.__name__}.handlers")
    playback = importlib.import_module(f"{addon.__name__}.ops.playback")
    rig = test_nullspace._rig_from(fixture_dir, builder, "arm7.urdf", mode="NUMPY")
    test_nullspace._with_swivel(builder, handlers, rig)
    handle = rig.pose.bones[rig[builder.PROP_SWIVEL_BONE]]
    scene = bpy.context.scene
    original = playback.signature(rig, scene)
    handle.rotation_euler.y += 0.25
    turned = playback.signature(rig, scene)
    assert turned != original
    rig.kinema_elbow_strength += 1.0
    assert playback.signature(rig, scene) != turned


@pytest.mark.parametrize("above", [False, True])
def test_graph_editor_tweak(addon, arm6, api, prefs, checked, above):
    import bpy

    strips = importlib.import_module(f"{addon.__name__}.ops.strips")
    prefs.job_as_strips = True
    assert api.generate(arm6).done
    anim = arm6.animation_data
    if above:
        track = anim.nla_tracks.new(prev=anim.nla_tracks[-1])
        track.strips.new("Overdub", 1, arm6.kinema_job_action.copy())
        assert "FINISHED" in bpy.ops.kinema.check_motion()
    assert not checked()
    try:
        strip = strips.tweak(arm6, 30)
        assert strip is not None
        assert bool(checked()) == above
        if not above:
            _curve(addon, arm6).keyframe_points[0].co.y += 0.2
            assert checked()
            assert "FINISHED" in bpy.ops.kinema.check_motion()
            assert strips.tweaking(arm6)
            assert not checked()
    finally:
        strips.leave_tweak(arm6)
    assert not checked()


def test_strip_control_smoothing(addon, arm6, api, prefs, checked):
    import bpy

    prefs.job_as_strips = True
    assert api.generate(arm6).done
    strip = arm6.animation_data.nla_tracks[-1].strips[0]
    strip.use_animated_influence = True
    assert "FINISHED" in bpy.ops.kinema.check_motion()
    assert not checked()
    curve = strip.fcurves[0]
    refs = importlib.import_module(f"{addon.__name__}.ops.references")
    seen = []

    def read(fc):
        seen.append(fc.data_path)
        return refs._curve(fc)

    refs._animation(arm6, set(), curve_signature=read)
    assert "influence" in seen
    curve.auto_smoothing = "NONE" if curve.auto_smoothing != "NONE" else "CONT_ACCEL"
    assert checked()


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
    handlers = importlib.import_module(f"{addon.__name__}.handlers")
    for callbacks in (bpy.app.handlers.undo_post, bpy.app.handlers.redo_post):
        assert handlers.on_undone in callbacks
        handlers.on_undone()
        assert not checked()
        assert reads
        reads.clear()
    # A script can change a key and start Optimize in the same call.
    optimize = importlib.import_module(f"{addon.__name__}.ops.optimize")
    saved = curve.keyframe_points[100].co.y
    curve.keyframe_points[100].co.y += 0.1
    assert optimize.prepare(bpy.context, arm6).flagged_before is None
    curve.keyframe_points[100].co.y = saved
    playback.forget()
    assert not checked()
    reads.clear()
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
    arm6.kinema_motion_check[0].solved = "incomplete"
    assert "Check Again" in checked()
    # An older writer replaces the rows but knows nothing of a playback marker.
    arm6.kinema_motion_check.clear()
    arm6.kinema_motion_check.add()
    assert "Check Again" in checked()
    assert "FINISHED" in bpy.ops.kinema.check_motion()
    assert not checked()


@pytest.mark.parametrize("edit", [False, True])
def test_dense_curve_cache_is_bounded(addon, api, arm6, checked, monkeypatch, edit):
    playback = importlib.import_module(f"{addon.__name__}.ops.playback")
    assert api.generate(arm6).done
    monkeypatch.setattr(playback, "_DENSE_KEYS", 1)
    monkeypatch.setattr(playback, "_MAX_DENSE_CURVES", 2)
    playback.forget()
    try:
        first = _curve(addon, arm6, 0)
        before = playback._curve_signature(first)
        playback._curve_signature(_curve(addon, arm6, 1))
        if edit:
            first.keyframe_points.insert(31, 0.1)
        after = playback._curve_signature(first)
        assert (after != before) == edit
        playback._curve_signature(_curve(addon, arm6, 2))
        assert {key[1] for key in playback._dense} == {
            _curve(addon, arm6, i).as_pointer() for i in (0, 2)
        }
    finally:
        playback.forget()
