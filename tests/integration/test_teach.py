"""Teaching FK poses now and from an Action without changing its playback (#226)."""

import importlib
import math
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
    teach.ik._auto_switched.add(arm6.session_uid)
    try:
        assert "FINISHED" in bpy.ops.kinema.waypoints_from_selected_keys()
        assert teach.ik.switched_since_recorded(arm6)
    finally:
        teach.ik.forget_switch(arm6)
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


def test_linked_even_when_editable(teach):
    with pytest.raises(ValueError, match="local"):
        teach._joints(SimpleNamespace(library=object(), is_editable=True))


def test_linked_library_refuses_both_operators(teach, arm6, tmp_path):
    import bpy

    _block(teach, arm6)
    library = tmp_path / "keyed.blend"
    bpy.data.libraries.write(str(library), {arm6})
    with bpy.data.libraries.load(str(library), link=True) as (_, linked):
        linked.objects = [arm6.name]
    rig = linked.objects[0]
    try:
        bpy.context.scene.collection.objects.link(rig)
        bpy.context.view_layer.objects.active = rig
        with pytest.raises(RuntimeError, match="local"):
            bpy.ops.kinema.teach_waypoint()
        with pytest.raises(RuntimeError, match="local"):
            bpy.ops.kinema.waypoints_from_selected_keys(connect=True)
        assert not rig.kinema_waypoints and not rig.kinema_motions
    finally:
        bpy.context.view_layer.objects.active = arm6
        bpy.data.libraries.remove(rig.library)


@pytest.mark.parametrize("start, conflict", [(1, False), (21, True), (40, True)])
def test_only_a_forward_move_can_end_at_connection(teach, start, conflict):
    motion = SimpleNamespace(frame_start=start, frame_end=21, end="home", name="first")
    assert bool(teach._conflict([motion], 21, 30, "home")) == conflict


def _legacy(api, rig):
    api.add_waypoint(rig, "a", A)
    api.add_waypoint(rig, "b", B)
    for p, frame in zip(rig.kinema_waypoints, (1, 21), strict=True):
        p.frame, p.move, p.uid = frame, "JOINT", ""
    rig.kinema_last_recorded = ""
    rig.kinema_job_version = 0


def test_preview_legacy_job_before_conversion(teach, arm6, api):
    import bpy

    for frame, values in ((5, A), (15, B)):
        bpy.context.scene.frame_set(frame)
        teach.pose.apply_joint_values(arm6, values)
        bpy.ops.kinema.key_joints()
    _legacy(api, arm6)
    before = _snapshot(teach, arm6)
    assert "overlap" in teach._selection(arm6).conflict
    with pytest.raises(RuntimeError, match="overlap"):
        bpy.ops.kinema.waypoints_from_selected_keys(connect=True)
    assert not arm6.kinema_motions and not arm6.kinema_job_version
    assert not any(p.uid for p in arm6.kinema_waypoints)
    assert _snapshot(teach, arm6) == before
    bpy.context.scene.frame_set(21)
    assert "FINISHED" in bpy.ops.kinema.teach_waypoint(update=True)
    assert len(arm6.kinema_motions) == 1
    assert arm6.kinema_motions[0].end == arm6.kinema_waypoints[1].uid


def test_connect_from_last_legacy_pose(teach, arm6, api):
    import bpy

    _legacy(api, arm6)
    bpy.context.scene.frame_set(50)
    assert "FINISHED" in bpy.ops.kinema.teach_waypoint(connect=True)
    assert [(m.frame_start, m.frame_end) for m in arm6.kinema_motions] == [(1, 21), (21, 50)]


@pytest.mark.parametrize("legacy", [False, True])
def test_failure_during_motion_creation_rolls_back(teach, arm6, api, monkeypatch, legacy):
    import bpy

    for frame, values in ((31, A), (51, B), (71, A)):
        bpy.context.scene.frame_set(frame)
        teach.pose.apply_joint_values(arm6, values)
        bpy.ops.kinema.key_joints()
    _legacy(api, arm6)
    if not legacy:
        teach.wp.convert_saved_before_motions(arm6)
    else:
        # A legacy file can predate today's unique-name callback.
        arm6.kinema_waypoints[1]["name"] = "a"
        arm6.kinema_waypoints[1].marker[teach.wp.PROP_WAYPOINT] = "a"
    arm6.kinema_active_waypoint = 0

    def snapshot():
        return (
            _snapshot(teach, arm6), arm6.kinema_job_version, arm6.kinema_last_recorded,
            arm6.kinema_last_recorded_frame, arm6.kinema_active_waypoint, arm6.kinema_active_motion,
            [(p.name, p.uid, p.marker.name, p.marker[teach.wp.PROP_WAYPOINT])
             for p in arm6.kinema_waypoints],
            [(m.start, m.end) for m in arm6.kinema_motions], set(bpy.data.objects.keys()),
        )

    before = snapshot()
    original = teach.wp.new_motion

    def fail(*args, **kwargs):
        motion = original(*args, **kwargs)
        if motion.frame_end == 71:
            if legacy:
                # Prove the snapshot comparison exercises a real rename.
                renamed = arm6.kinema_waypoints[0]
                assert renamed.name == renamed.marker[teach.wp.PROP_WAYPOINT] == "a.001"
            raise RuntimeError("refused motion")
        return motion

    monkeypatch.setattr(teach.wp, "new_motion", fail)
    with pytest.raises(RuntimeError, match="refused motion"):
        bpy.ops.kinema.waypoints_from_selected_keys(connect=True)
    assert snapshot() == before
    if not legacy:
        # A new recording can still connect to the original endpoint.
        endpoint = arm6.kinema_waypoints[1].uid
        assert endpoint and arm6.kinema_last_recorded == endpoint
        bpy.context.scene.frame_set(81)
        assert "FINISHED" in bpy.ops.kinema.teach_waypoint(connect=True)
        assert arm6.kinema_motions[-1].start == endpoint


@pytest.mark.parametrize("failure", ["marker gone", "cleanup error"])
def test_legacy_rollback_keeps_the_original_error(teach, arm6, api, monkeypatch, failure):
    import bpy

    _block(teach, arm6)
    _legacy(api, arm6)
    arm6.kinema_waypoints[1]["name"] = "a"
    arm6.kinema_waypoints[0].frame = -20
    arm6.kinema_waypoints[1].frame = -1

    def fail(*args, **kwargs):
        if failure == "marker gone":
            bpy.data.objects.remove(arm6.kinema_waypoints[0].marker, do_unlink=True)
        raise RuntimeError("motion failed")

    original = teach.wp.delete_waypoint

    def delete(rig, index):
        original(rig, index)
        if index == 2:
            raise RuntimeError("cleanup failed")

    monkeypatch.setattr(teach.wp, "new_motion", fail)
    if failure == "cleanup error":
        monkeypatch.setattr(teach.wp, "delete_waypoint", delete)
    with pytest.raises(RuntimeError, match="motion failed") as err:
        bpy.ops.kinema.waypoints_from_selected_keys(connect=True)
    assert ("cleanup failed" in str(err.value)) == (failure == "cleanup error")
    assert not arm6.kinema_job_version and not arm6.kinema_last_recorded
    assert len(arm6.kinema_waypoints) == 2 and not arm6.kinema_motions
    assert [(p.name, p.uid) for p in arm6.kinema_waypoints] == [("a", ""), ("a", "")]


def test_mimic_follows_the_sampled_shoulder(teach, fixture_dir, clean_scene):
    import bpy

    bpy.ops.kinema.build_robot(filepath=str(fixture_dir / "palletizer_mimic.urdf"))
    rig = bpy.context.active_object
    scene = bpy.context.scene
    scene.frame_set(1)
    bpy.ops.kinema.key_joints()
    scene.frame_set(21)
    teach.pose.apply_joint_values(rig, [0.2, 0.6, 0.1, 0.3])
    bpy.ops.kinema.key_joints()
    scene.frame_set(21)
    expected = teach.wp._flatten(teach.wp._tool_matrix(rig))
    scene.frame_set(1)
    before = _snapshot(teach, rig)
    assert "FINISHED" in bpy.ops.kinema.waypoints_from_selected_keys()
    assert _snapshot(teach, rig) == before
    point = rig.kinema_waypoints[1]
    assert tuple(point.pose) == pytest.approx(expected, abs=1e-5)
    assert teach.wp._flatten(point.marker.matrix_basis) == pytest.approx(expected, abs=1e-5)


@pytest.mark.parametrize("enforce", [True, False])
def test_selected_and_unkeyed_limits(teach, fixture_dir, clean_scene, enforce):
    import bpy

    bpy.ops.kinema.build_robot(
        filepath=str(fixture_dir / "palletizer_mimic.urdf"), enforce_limits=enforce
    )
    rig = bpy.context.active_object
    bones = teach.builder.joint_bones(rig)
    teach.pose.apply_joint_values(rig, [0, 0.5, 0.8, 3.2])
    bones[3].keyframe_insert("rotation_euler", index=1, frame=1)
    bpy.context.scene.frame_set(1)
    before = _snapshot(teach, rig)
    expected = teach.wp._flatten(teach.wp._tool_matrix(rig))
    assert "FINISHED" in bpy.ops.kinema.waypoints_from_selected_keys()
    assert _snapshot(teach, rig) == before
    point = rig.kinema_waypoints[0]
    assert _q(point)[2:] == pytest.approx((0.5, -3.0) if enforce else (0.8, 3.2))
    assert tuple(point.pose) == pytest.approx(expected, abs=1e-5)
    assert teach._selection(rig).limited == int(enforce)


def test_partially_enabled_stop_requires_a_choice(teach, arm6):
    import bpy

    bone = teach.builder.joint_bones(arm6)[1]
    stop = bone.constraints[teach.builder.LIMIT_CONSTRAINT]
    stop.influence = 0.5
    bone.rotation_euler.y = 2.8
    bone.keyframe_insert("rotation_euler", index=1, frame=1)
    with pytest.raises(RuntimeError, match="influence"):
        bpy.ops.kinema.waypoints_from_selected_keys()
    assert not arm6.kinema_waypoints
    stop.mute = True
    assert "FINISHED" in bpy.ops.kinema.waypoints_from_selected_keys()
    assert _q(arm6.kinema_waypoints[0])[1] == pytest.approx(2.8)


@pytest.mark.parametrize("kind", ["GRAPH_EDITOR", "DOPESHEET_EDITOR"])
@pytest.mark.parametrize("filtered", [True, False])
def test_hidden_selected_keys_do_not_add_frames(teach, arm6, kind, filtered):
    import bpy

    bones = _block(teach, arm6)
    curves = _curves(teach, arm6)
    curves[0].keyframe_points.insert(11, 0.3)
    bpy.ops.object.mode_set(mode="POSE")
    ctx = bpy.context
    area = next(a for a in ctx.screen.areas if a.type == "VIEW_3D")
    try:
        for pb in arm6.pose.bones:
            pb.select = pb == bones[0]
        area.type = kind
        if kind == "DOPESHEET_EDITOR":
            area.spaces.active.mode = "DOPESHEET"
        area.spaces.active.dopesheet.show_only_selected = filtered
        region = next(r for r in area.regions if r.type == "WINDOW")
        with ctx.temp_override(area=area, region=region):
            visible = list(ctx.visible_fcurves)
            assert len(visible) == (1 if filtered else 6)
            ops = bpy.ops.graph if kind == "GRAPH_EDITOR" else bpy.ops.action
            ops.select_all(action="DESELECT")
            curves[0].keyframe_points[1].select_control_point = True
            assert curves[1].keyframe_points[0].select_control_point == filtered
            assert [p.frame for p in teach._selection(arm6, ctx).points] == [11]
        before = _snapshot(teach, arm6)
        assert "FINISHED" in bpy.ops.kinema.waypoints_from_selected_keys()
        assert _snapshot(teach, arm6) == before
        assert len(arm6.kinema_waypoints) == 1
        assert _q(arm6.kinema_waypoints[0]) == pytest.approx([fc.evaluate(11) for fc in curves])
    finally:
        area.type = "VIEW_3D"
        bpy.ops.object.mode_set(mode="OBJECT")


@pytest.mark.parametrize("update", [False, True])
def test_refused_teach_reports_reason_without_traceback(teach, arm6, api, update):
    import bpy

    api.add_waypoint(arm6, "a", A)
    api.add_waypoint(arm6, "b", B)
    api.add_motion(arm6, "a", "b", 1, 21)
    bpy.context.scene.frame_set(21)
    arm6.kinema_active_waypoint = 1
    marker = arm6.kinema_waypoints[1].marker
    marker.parent_type = "BONE"
    marker.parent_bone = teach.builder.joint_bones(arm6)[2].name
    with pytest.raises(RuntimeError, match="parented to the robot's bone") as err:
        bpy.ops.kinema.teach_waypoint(key=True, update=update)
    assert "Traceback" not in str(err.value)
    assert len(arm6.kinema_waypoints) == 2
    assert not arm6.animation_data or not arm6.animation_data.action


def test_record_continues_from_connected_import(teach, arm6):
    import bpy

    bpy.context.scene.frame_set(1)
    bpy.ops.kinema.teach_waypoint(name="home")
    for frame, values in ((11, A), (31, B)):
        bpy.context.scene.frame_set(frame)
        teach.pose.apply_joint_values(arm6, values)
        bpy.ops.kinema.key_joints()
    bpy.ops.kinema.waypoints_from_selected_keys()
    assert arm6.kinema_last_recorded == arm6.kinema_waypoints[0].uid
    bpy.ops.kinema.waypoints_from_selected_keys(connect=True)
    assert arm6.kinema_last_recorded == arm6.kinema_waypoints[-1].uid
    bpy.context.scene.frame_set(51)
    bpy.ops.kinema.add_waypoint()
    assert [(m.frame_start, m.frame_end) for m in arm6.kinema_motions] == [(11, 31), (31, 51)]


def test_nearly_coincident_keys_count_once(teach, arm6):
    import bpy

    _block(teach, arm6)
    curves = _curves(teach, arm6)
    curves[1].keyframe_points[-1].co.x = 21.00002
    assert "FINISHED" in bpy.ops.kinema.waypoints_from_selected_keys(connect=True)
    assert len(arm6.kinema_waypoints) == 2
    assert arm6.kinema_motions[0].frame_end == 21


@pytest.mark.parametrize("influence, muted", [
    (0, False), (0.25, False), (0.5, False), (1, False), (1, True),
])
def test_mimic_uses_edited_stop(teach, fixture_dir, clean_scene, influence, muted):
    import bpy

    bpy.ops.kinema.build_robot(filepath=str(fixture_dir / "palletizer_mimic.urdf"))
    rig = bpy.context.active_object
    mimic, = teach.builder.mimic_bones(rig)
    stop = mimic.constraints[teach.builder.LIMIT_CONSTRAINT]
    mimic.bone[teach.builder.PROP_LOWER] = -0.5
    mimic.bone[teach.builder.PROP_UPPER] = 0.5
    stop.min_y, stop.max_y = -0.2, 0.2
    stop.influence, stop.mute = influence, muted
    scene = bpy.context.scene
    scene.frame_set(1)
    bpy.ops.kinema.key_joints()
    scene.frame_set(21)
    teach.pose.apply_joint_values(rig, [0.2, 0.9, 0.1, 0.3])
    bpy.ops.kinema.key_joints()
    scene.frame_set(21)
    expected = teach.wp._flatten(teach.wp._tool_matrix(rig))
    scene.frame_set(1)
    before = _snapshot(teach, rig)
    bpy.ops.kinema.waypoints_from_selected_keys()
    assert _snapshot(teach, rig) == before
    assert tuple(rig.kinema_waypoints[1].pose) == pytest.approx(expected, abs=1e-5)
    assert teach._selection(rig).limited == int(bool(influence) and not muted)
    # Hold the actuated slide on the same frame as the mimic. Count that pose once.
    _curves(teach, rig)[2].keyframe_points[-1].co.y = 0.8
    assert teach._selection(rig).limited == 1


def test_joint_selection_scopes_frames_without_an_editor(teach, arm6):
    bones = _block(teach, arm6)
    curves = _curves(teach, arm6)
    for pb in arm6.pose.bones:
        pb.select = pb == bones[1]
    curves[1].keyframe_points[0].select_control_point = False
    selected = teach._selection(arm6, SimpleNamespace())
    assert selected.sources == (bones[1].name,)
    assert [p.frame for p in selected.points] == [21]
    assert selected.points[0].values == pytest.approx(B)


def test_different_editor_filters_require_an_explicit_source(teach, arm6):
    import bpy

    ctx = bpy.context
    bones = _block(teach, arm6)
    for pb in arm6.pose.bones:
        pb.select = pb == bones[0]
    graph = next(a for a in ctx.screen.areas if a.type == "PROPERTIES")
    sheet = next(a for a in ctx.screen.areas if a.type == "OUTLINER")
    try:
        graph.type = "GRAPH_EDITOR"
        graph.spaces.active.dopesheet.show_only_selected = True
        sheet.type = "DOPESHEET_EDITOR"
        sheet.spaces.active.mode = "DOPESHEET"
        sheet.spaces.active.dopesheet.show_only_selected = False
        with pytest.raises(RuntimeError, match="different joints"):
            bpy.ops.kinema.waypoints_from_selected_keys()
        assert not arm6.kinema_waypoints
        with ctx.temp_override(area=graph):
            assert teach._selection(arm6, ctx).sources == (bones[0].name,)
        with ctx.temp_override(area=sheet):
            assert len(teach._selection(arm6, ctx).sources) == len(bones)
    finally:
        graph.type, sheet.type = "PROPERTIES", "OUTLINER"


@pytest.fixture
def wide_leader(teach, fixture_dir, clean_scene, tmp_path):
    import bpy

    # As in palletizer_mimic, but a wide leader makes Blender read its channel
    # and the half-speed follower distinguishes turns of that channel.
    xml = (fixture_dir / "palletizer_mimic.urdf").read_text(encoding="utf-8")
    xml = xml.replace('lower="-1.5" upper="1.5"', 'lower="0" upper="4"', 1)
    xml = xml.replace('lower="-1.5" upper="1.5"', 'lower="-10" upper="10"')
    xml = xml.replace('multiplier="-1.0"', 'multiplier="0.5"')
    path = tmp_path / "wide.urdf"
    path.write_text(xml, encoding="utf-8")
    bpy.ops.kinema.build_robot(filepath=str(path), enforce_limits=True)
    return bpy.context.active_object


@pytest.mark.parametrize("edit", ["mute", "change", "multiplier", "offset"])
def test_changed_channel_driver_limits_refuse_import(teach, wide_leader, edit):
    import bpy

    rig = wide_leader
    leader = teach.builder.joint_bones(rig)[1]
    stop = leader.constraints[teach.builder.LIMIT_CONSTRAINT]
    if edit == "mute":
        stop.mute = True
    elif edit == "change":
        stop.max_y = 5.0
    else:
        follower, = teach.builder.mimic_bones(rig)
        path, index = teach.ik.joint_channel(follower)
        driver = rig.animation_data.drivers.find(path, index=index).driver
        if edit == "multiplier":
            driver.expression = driver.expression.replace("0.5 *", "0.25 *")
        else:
            driver.expression += " + 0.25"
    teach.pose.apply_joint_values(rig, [0.2, -2.0, 0.1, 0.3])
    bpy.ops.kinema.key_joints()
    bpy.context.scene.frame_set(bpy.context.scene.frame_current)
    follower, = teach.builder.mimic_bones(rig)
    expected = (4 - math.tau) * (0.25 if edit == "multiplier" else 0.5)
    assert follower.rotation_euler.y == pytest.approx(
        expected + (0.25 if edit == "offset" else 0), abs=1e-5
    )
    before = _snapshot(teach, rig)
    with pytest.raises(RuntimeError, match="Restore the original limits"):
        bpy.ops.kinema.waypoints_from_selected_keys()
    assert _snapshot(teach, rig) == before
    assert not rig.kinema_waypoints


@pytest.mark.parametrize("angle, held", [(-3.0, -3.0), (-2.0, 4.0 - 2 * math.pi), (-0.4, 0.0)])
def test_channel_driven_mimic_keeps_leader_winding(teach, wide_leader, angle, held):
    import bpy

    rig = wide_leader
    scene = bpy.context.scene
    scene.frame_set(21)
    teach.pose.apply_joint_values(rig, [0.2, angle, 0.1, 0.3])
    bpy.ops.kinema.key_joints()
    scene.frame_set(21)
    follower, = teach.builder.mimic_bones(rig)
    assert follower.rotation_euler.y == pytest.approx(held * 0.5, abs=1e-5)
    expected = teach.wp._flatten(teach.wp._tool_matrix(rig))
    before = _snapshot(teach, rig)
    assert "FINISHED" in bpy.ops.kinema.waypoints_from_selected_keys()
    assert before == _snapshot(teach, rig)
    point = rig.kinema_waypoints[0]
    assert point.q[1] == pytest.approx(held, abs=1e-5)
    assert tuple(point.pose) == pytest.approx(expected, abs=1e-5)
    assert teach.wp._flatten(point.marker.matrix_basis) == pytest.approx(expected, abs=1e-5)
    assert "FINISHED" in bpy.ops.kinema.goto_waypoint(index=0)
    assert teach.wp._flatten(teach.wp._tool_matrix(rig)) == pytest.approx(expected, abs=1e-5)


@pytest.mark.parametrize("update", [False, True])
@pytest.mark.parametrize("singular", [False, True])
def test_legacy_refusal_does_not_convert(teach, arm6, api, update, singular):
    import bpy

    _legacy(api, arm6)
    bpy.context.scene.frame_set(21)
    arm6.kinema_active_waypoint = 1
    marker = arm6.kinema_waypoints[1].marker
    if singular:
        fixture = bpy.data.objects.new("fixture", None)
        bpy.context.scene.collection.objects.link(fixture)
        fixture.scale.x = 0
        marker.parent = fixture
        error = "scaled to nothing"
    else:
        marker.parent_type = "BONE"
        marker.parent_bone = teach.builder.joint_bones(arm6)[2].name
        error = "parented to the robot's bone"
    with pytest.raises(RuntimeError, match=error):
        bpy.ops.kinema.teach_waypoint(key=True, update=update)
    assert not arm6.kinema_motions and not arm6.kinema_job_version
    assert not arm6.kinema_last_recorded and arm6.kinema_last_recorded_frame == 0
    assert [p.uid for p in arm6.kinema_waypoints] == ["", ""]
    assert all(p.pose_space is None for p in arm6.kinema_waypoints)
    assert not arm6.animation_data or not arm6.animation_data.action
