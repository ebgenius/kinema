"""Teaching FK poses now and from an Action without changing its playback (#226)."""

import importlib
from types import SimpleNamespace

import pytest

from ..conftest import requires_bpy
from . import test_joint_keys
from .test_joint_keys import A, B

pytestmark = requires_bpy
arm6, api = test_joint_keys.arm6, test_joint_keys.api


@pytest.fixture
def teach(addon):
    return importlib.import_module(f"{addon.__name__}.ops.teach")


def _block(teach, rig):
    import bpy

    bones = teach.builder.joint_bones(rig)
    for frame, values in ((1, A), (21, B)):
        bpy.context.scene.frame_set(frame)
        teach.pose.apply_joint_values(rig, values)
        assert "FINISHED" in bpy.ops.kinema.key_joints()
    return bones


def _curves(teach, rig):
    anim = rig.animation_data
    return [fc for bag in teach.ik._active_containers(anim, anim.action) for fc in bag]


def _snapshot(teach, rig):
    import bpy

    scene = bpy.context.scene
    return (
        scene.frame_current, scene.frame_subframe, rig.kinema_ik_enabled,
        rig.animation_data.action, rig.animation_data.action_slot,
        tuple(
            (teach.references._curve(fc), tuple(k.select_control_point for k in fc.keyframe_points))
            for fc in _curves(teach, rig)
        ),
        tuple(teach.pose.joint_values(rig)),
    )


def _q(point):
    return tuple(point.q)[:point.dof]


def test_teach_key_and_import_the_same_poses(teach, arm6):
    import bpy

    scene = bpy.context.scene
    for frame, values in ((1, A), (21, B)):
        scene.frame_set(frame)
        teach.pose.apply_joint_values(arm6, values)
        assert "FINISHED" in bpy.ops.kinema.teach_waypoint(key=True, connect=frame > 1)
    assert len(arm6.kinema_motions) == 1
    motion = arm6.kinema_motions[0]
    assert (motion.frame_start, motion.frame_end, motion.move) == (1, 21, "JOINT")
    scene.frame_set(9, subframe=0.25)
    before = _snapshot(teach, arm6)
    assert "FINISHED" in bpy.ops.kinema.waypoints_from_selected_keys()
    points = arm6.kinema_waypoints
    assert len(points) == 4 and len({p.name for p in points}) == 4
    for i, values in enumerate((A, B)):
        assert _q(points[i]) == pytest.approx(values)
        assert _q(points[i + 2]) == pytest.approx(values)
        assert tuple(points[i + 2].pose) == pytest.approx(tuple(points[i].pose), abs=1e-5)
    assert before == _snapshot(teach, arm6)
    assert len(arm6.kinema_motions) == 1
    assert not arm6.kinema_generated_keys and not arm6.kinema_motion_check


def test_teach_alone_needs_no_animation_and_keeps_keys_optional(teach, arm6):
    import bpy

    scene = bpy.context.scene
    scene.frame_set(9)
    teach.pose.apply_joint_values(arm6, A)
    assert "FINISHED" in bpy.ops.kinema.teach_waypoint(name="home")
    assert _q(arm6.kinema_waypoints[0]) == pytest.approx(A)
    with pytest.raises(RuntimeError, match="after the last recording"):
        bpy.ops.kinema.teach_waypoint(connect=True, key=True)
    assert len(arm6.kinema_waypoints) == 1
    assert not arm6.animation_data or not arm6.animation_data.action
    assert not arm6.kinema_motions


def test_connected_poses_can_check_hand_keys_without_generating(teach, arm6):
    import bpy

    _block(teach, arm6)
    bpy.context.scene.frame_set(41)
    teach.pose.apply_joint_values(arm6, A)
    assert "FINISHED" in bpy.ops.kinema.key_joints()
    fc = _curves(teach, arm6)[0]
    key = fc.keyframe_points[0]
    key.handle_right_type = "FREE"
    key.handle_right = (5, 0.6)
    fc.update()
    before = _snapshot(teach, arm6)
    assert "FINISHED" in bpy.ops.kinema.waypoints_from_selected_keys(connect=True)
    assert _snapshot(teach, arm6) == before
    assert [(m.frame_start, m.frame_end, m.blend) for m in arm6.kinema_motions] == [
        (1, 21, 0), (21, 41, 0)
    ]
    assert "FINISHED" in bpy.ops.kinema.check_motion()
    assert len(arm6.kinema_motion_check) == 2
    assert not arm6.kinema_generated_keys
    assert _snapshot(teach, arm6) == before


def test_partial_selection_full_vector_and_repeated_pose(teach, arm6):
    import bpy

    _block(teach, arm6)
    curves = _curves(teach, arm6)
    for fc in curves:
        for k in fc.keyframe_points:
            k.select_control_point = False
    with pytest.raises(RuntimeError, match="Select joint keys"):
        bpy.ops.kinema.waypoints_from_selected_keys()
    curves[0].keyframe_points.insert(11, 0.4).select_control_point = True
    expected = [fc.evaluate(11) for fc in curves]
    before = _snapshot(teach, arm6)
    assert "FINISHED" in bpy.ops.kinema.waypoints_from_selected_keys()
    assert len(arm6.kinema_waypoints) == 1
    assert _q(arm6.kinema_waypoints[0]) == pytest.approx(expected)
    assert before == _snapshot(teach, arm6)
    assert "FINISHED" in bpy.ops.kinema.waypoints_from_selected_keys()
    assert _q(arm6.kinema_waypoints[1]) == pytest.approx(expected)
    assert arm6.kinema_waypoints[1].name != arm6.kinema_waypoints[0].name


@pytest.mark.parametrize("repeat", [1, 2])
def test_tweaked_strip_maps_scene_time_and_keeps_editing(teach, arm6, repeat):
    import bpy

    _block(teach, arm6)
    anim = arm6.animation_data
    action, slot = anim.action, anim.action_slot
    anim.action = None
    track = anim.nla_tracks.new()
    strip = track.strips.new("Test", 30, action)
    strip.action_slot = slot
    strip.scale = 2
    strip.repeat = repeat
    track.select = strip.select = True
    anim.nla_tracks.active = track
    anim.use_tweak_mode = True
    try:
        bpy.context.scene.frame_set(39, subframe=0.25)
        before = _snapshot(teach, arm6)
        if repeat > 1:
            with pytest.raises(RuntimeError, match="without repeats"):
                bpy.ops.kinema.waypoints_from_selected_keys(connect=True)
            assert _snapshot(teach, arm6) == before
            assert not arm6.kinema_waypoints
            return
        assert "FINISHED" in bpy.ops.kinema.waypoints_from_selected_keys(connect=True)
        assert anim.use_tweak_mode and _snapshot(teach, arm6) == before
        motion = arm6.kinema_motions[0]
        assert (motion.frame_start, motion.frame_end) == (30, 70)
        for point, expected in zip(arm6.kinema_waypoints, (A, B), strict=True):
            assert _q(point) == pytest.approx(expected)
    finally:
        anim.use_tweak_mode = False


def test_preview_cancel_and_overlap(teach, arm6, api):
    import bpy

    _block(teach, arm6)
    api.add_waypoint(arm6, "point3", A)
    api.add_waypoint(arm6, "b", B)
    api.add_motion(arm6, "point3", "b", 6, 20)
    before = _snapshot(teach, arm6)
    context = SimpleNamespace(
        scene=bpy.context.scene, object=arm6, view_layer=bpy.context.view_layer,
        window_manager=SimpleNamespace(invoke_props_dialog=lambda *a, **k: {"CANCELLED"}),
    )
    op = SimpleNamespace(connect=False)
    assert teach.KINEMA_OT_waypoints_from_selected_keys.invoke(op, context, None) == {"CANCELLED"}
    assert op._preview.points[0].name == "point3.001"
    assert op._preview.points[0].duplicate == "point3"
    assert "overlap" in op._preview.conflict
    with pytest.raises(RuntimeError, match="overlap"):
        bpy.ops.kinema.waypoints_from_selected_keys(connect=True)
    assert len(arm6.kinema_waypoints) == 2 and len(arm6.kinema_motions) == 1
    assert _snapshot(teach, arm6) == before


def test_update_at_existing_endpoint(teach, api, arm6):
    import bpy

    api.add_waypoint(arm6, "a", A)
    api.add_waypoint(arm6, "b", B)
    api.add_motion(arm6, "a", "b", 1, 21)
    assert api.generate(arm6).done
    bpy.context.scene.frame_set(21)
    teach.builder.joint_bones(arm6)[0].rotation_euler.y = 0.8
    assert "FINISHED" in bpy.ops.kinema.teach_waypoint(key=True, update=True)
    assert len(arm6.kinema_waypoints) == 2
    assert arm6.kinema_waypoints[1].q[0] == pytest.approx(0.8)
    assert teach.wp.replacement_range(arm6) == (1, 21)


def test_select_only_the_rigs_slot(teach, arm6):
    import bpy

    _block(teach, arm6)
    anim = arm6.animation_data
    slot = anim.action.slots.new(id_type="OBJECT", name="Other")
    bag = anim.action.layers[0].strips[0].channelbag(slot, ensure=True)
    fc = _curves(teach, arm6)[0]
    bag.fcurves.new(fc.data_path, index=fc.array_index).keyframe_points.insert(7, 0.1)
    assert "FINISHED" in bpy.ops.kinema.waypoints_from_selected_keys()
    assert len(arm6.kinema_waypoints) == 2


def test_subframes_and_dense_selection_require_a_decision(teach, arm6):
    import bpy

    _block(teach, arm6)
    curve = _curves(teach, arm6)[0]
    curve.keyframe_points.insert(7.5, 0.2).select_control_point = True
    with pytest.raises(RuntimeError, match="subframe"):
        bpy.ops.kinema.waypoints_from_selected_keys()
    for k in curve.keyframe_points:
        k.select_control_point = False
    for f in range(30, 65):
        curve.keyframe_points.insert(f, 0.2).select_control_point = True
    with pytest.raises(RuntimeError, match="Confirm"):
        bpy.ops.kinema.waypoints_from_selected_keys()
    assert not arm6.kinema_waypoints
    assert "FINISHED" in bpy.ops.kinema.waypoints_from_selected_keys(confirm_many=True)
    assert len(arm6.kinema_waypoints) == 37


def test_live_ik_does_not_replace_authored_fk(teach, arm6):
    import bpy

    _block(teach, arm6)
    assert "FINISHED" in bpy.ops.kinema.add_ik()
    assert arm6.kinema_ik_enabled
    assert teach.pose.live_ik_warning(arm6)
    bpy.context.scene.frame_set(5)
    before = _snapshot(teach, arm6)
    teach.ik._auto_switched.add(arm6.name)
    try:
        assert "FINISHED" in bpy.ops.kinema.waypoints_from_selected_keys()
        assert teach.ik.switched_since_recorded(arm6)
    finally:
        teach.ik.forget_switch(arm6.name)
    assert _snapshot(teach, arm6) == before
    assert _q(arm6.kinema_waypoints[0]) == pytest.approx(A)
    assert _q(arm6.kinema_waypoints[1]) == pytest.approx(B)


def test_prismatic_joint(teach, addon, fixture_dir, clean_scene):
    import bpy

    assert "FINISHED" in bpy.ops.kinema.build_robot(filepath=str(fixture_dir / "rail6.urdf"))
    rig = bpy.context.active_object
    bones = teach.builder.joint_bones(rig)
    index = next(i for i, b in enumerate(bones) if b.bone.get("kinema_joint_type") == "prismatic")
    other = (index + 1) % len(bones)
    teach.ik.set_joint_value(bones[other], 0.3)
    bones[index].location.y = 0.125
    bones[index].keyframe_insert("location", index=1, frame=10)
    assert "FINISHED" in bpy.ops.kinema.waypoints_from_selected_keys()
    assert rig.kinema_waypoints[0].q[index] == pytest.approx(0.125)
    assert rig.kinema_waypoints[0].q[other] == pytest.approx(0.3)
