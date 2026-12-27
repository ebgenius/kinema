"""Playback and edit isolation on arm6, including both reports in #227."""

import pytest

from ..conftest import requires_bpy
from . import test_joint_keys, test_optimize, test_strips
from .test_before_optimize import _keys, _keys_by_slot
from .test_joint_keys import A, B, C, _curve

pytestmark = requires_bpy
api, prefs = test_joint_keys.api, test_strips.prefs
arm6, builder, modules = test_optimize.arm6, test_optimize.builder, test_optimize.modules


@pytest.fixture
def planned(arm6, api):
    for name, values in zip("abc", (A, B, C), strict=True):
        api.add_waypoint(arm6, name, values)
    api.add_motion(arm6, "a", "b", 1, 61)
    api.add_motion(arm6, "b", "c", 61, 121)
    return arm6


@pytest.fixture(params=[False, True], ids=["action", "strips"])
def job(planned, prefs, request):
    prefs.job_as_strips = request.param
    return planned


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
    for frame, values_at_key in [(31, [0.3, -1.2]), (41, [0.45, -0.8])]:
        _key(job, modules, frame, [*values_at_key, *A[2:]])
        assert job.animation_data.action == (None if prefs.job_as_strips else action)
        for t, values in ((1, A), (61, B), (121, C)):
            assert _at(job, modules, t) == pytest.approx(values)
        assert _at(job, modules, frame)[:2] == pytest.approx(values_at_key)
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
    _key(job, modules, 41, B)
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
    extra = action.slots.new(id_type="OBJECT", name="Other")
    bag = action.layers[0].strips[0].channelbag(extra, ensure=True)
    path, index = next(iter(_keys(action)))
    bag.fcurves.new(path, index=index).keyframe_points.insert(11, 0.7)
    keys = _keys_by_slot(action)
    _switch(-2)
    copy = job.animation_data.action
    assert copy != action and _keys_by_slot(copy) == keys
    _key(job, modules, 61, C)
    _switch()
    assert _at(job, modules, 61) == pytest.approx(B)
    assert _keys_by_slot(action) == keys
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
    tracks.append(baked)
    timing = [(s.frame_start, s.frame_end) for t in tracks for s in t.strips]
    _switch(-2)
    assert anim.action_influence == 1 and anim.action_blend_type == "REPLACE"
    tracks[1].name = "Edited name"
    assert baked.mute and all(t.mute for t in tracks)
    assert not other.mute
    _switch()
    assert not baked.mute and not other.mute
    assert tracks[0].mute and not tracks[1].mute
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


@pytest.mark.parametrize("muted", [1, 2])
def test_same_name_tracks(planned, modules, prefs, api, muted):
    job = planned
    prefs.job_as_strips = True
    assert api.generate(job).done
    tracks = modules("ops.strips")._job_tracks(job)
    assert tracks[1].name == tracks[2].name
    tracks[muted].mute = True
    expected = [t.mute for t in tracks]
    played = _at(job, modules, 31)
    _switch(-2)
    _switch()
    assert [t.mute for t in tracks] == expected
    assert _at(job, modules, 31) == pytest.approx(played)


def test_clear_animation_data(job, modules, api, prefs):
    import bpy

    assert api.generate(job).done
    takes = modules("ops.takes")
    _switch(-2)
    job.animation_data_clear()
    assert takes.source(job)
    assert "CANCELLED" in bpy.ops.kinema.key_joints()
    _switch()
    assert not takes.editing(job)
    job.animation_data_clear()
    assert takes.source(job)
    if prefs.job_as_strips:
        assert "CANCELLED" in bpy.ops.kinema.key_joints()
    assert api.generate(job).done


def test_deleted_job(arm6, modules, prefs):
    import bpy

    prefs.job_as_strips = False
    _key(arm6, modules, 1, A)
    original = arm6.animation_data.action
    _switch(-2)
    bpy.data.actions.remove(original)
    _switch()
    assert not modules("ops.takes").editing(arm6)
    assert arm6.animation_data.action is None


def test_first_slot_and_manual_action_change(arm6, modules):
    import bpy

    anim = arm6.animation_data_create()
    anim.action = original = bpy.data.actions.new("Empty")
    _switch(-2)
    copy = anim.action
    _key(arm6, modules, 21, B)
    _key(arm6, modules, 41, C)
    assert anim.action == copy
    anim.action = original
    assert "CANCELLED" in bpy.ops.kinema.switch_take(index=0)
    assert arm6.kinema_takes.items_saved[0].action == copy
    anim.action = None
    _switch()
    _switch(0)
    assert _at(arm6, modules, 21) == pytest.approx(B)
    _switch()


def test_external_axis_after_recording(job, modules, api):
    _key(job, modules, 31, B)
    assert api.generate(job).done
    axes = modules("ops.external_axes")
    axes.add_axis(job, modules("rig.external_axes").AxisSpec(name="track"))
    rail = modules("rig.builder").joint_bones(job)[0]
    rail.location.y = 0.25
    _switch(0)
    assert rail.location.y == pytest.approx(0.25)
    _switch()


def _other_strip(rig, builder):
    bone = builder.joint_bones(rig)[0]
    for frame in (1, 121):
        bone.rotation_euler.y = 0.7
        assert bone.keyframe_insert("rotation_euler", index=1, frame=frame)
    anim = rig.animation_data
    track = anim.nla_tracks.new()
    strip = track.strips.new("Other", 1, anim.action)
    anim.action = None
    anim.nla_tracks.active = track
    track.select = strip.select = True
    return strip


@pytest.mark.parametrize("operation", ["generate", "bake"])
def test_tweaked_destination(planned, prefs, builder, api, operation):
    import bpy

    job = planned
    prefs.job_as_strips = True
    assert api.generate(job).done
    strip = _other_strip(job, builder)
    anim = job.animation_data
    original = _keys_by_slot(strip.action)
    bpy.context.scene.frame_set(31)
    assert "CANCELLED" in bpy.ops.kinema.key_joints()
    anim.use_tweak_mode = True
    try:
        assert anim.action == strip.action
        if operation == "generate":
            assert api.generate(job).done
        else:
            assert "FINISHED" in bpy.ops.kinema.bake_ik(frame_start=1, frame_end=61)
        assert _keys_by_slot(strip.action) != original
        assert _keys_by_slot(job.kinema_takes.items_saved[-1].action) == original
    finally:
        anim.use_tweak_mode = False


def test_active_playback_settings(planned, prefs, api, modules, builder):
    job = planned
    prefs.job_as_strips = False
    assert api.generate(job).done
    anim = job.animation_data
    action, slot = anim.action, anim.action_slot
    anim.action = None
    _other_strip(job, builder)
    anim.action, anim.action_slot = action, slot
    anim.action_blend_type = "ADD"
    anim.action_influence = 0.5
    anim.action_extrapolation = "NOTHING"
    expected = _at(job, modules, 121)
    _switch(-2)
    assert _at(job, modules, 121) == pytest.approx(expected)
    assert anim.action_extrapolation == "NOTHING"
    _switch()
    _key(job, modules, 31, B)
    assert api.generate(job).done
    _switch(job.kinema_takes.items_saved.find("Before Generate"))
    assert anim.action_blend_type == "ADD" and anim.action_influence == 0.5
    _switch()


def test_reassigned_action(job, api, modules):
    assert api.generate(job).done
    anim = job.animation_data
    anim.action = None
    bone = modules("rig.builder").joint_bones(job)[0]
    bone.rotation_euler.y = 0.7
    assert bone.keyframe_insert("rotation_euler", index=1, frame=31)
    replacement = anim.action
    keys = _keys_by_slot(replacement)
    assert api.generate(job).done
    assert _keys_by_slot(replacement) == keys
    assert job.kinema_takes.items_saved.get("Authored").action == replacement


def test_successful_bake_retains_overlay_settings(planned, prefs, api, builder, modules):
    import bpy

    prefs.job_as_strips = True
    assert api.generate(planned).done
    anim = planned.animation_data
    bone = builder.joint_bones(planned)[0]
    assert bone.keyframe_insert("rotation_euler", index=1, frame=31)
    hand = anim.action
    # Leave the switch unkeyed. Otherwise Blender evaluates the job's
    # switch-off curve before the Bake operator even runs.
    strips = modules("ops.strips")
    for bag in strips._curves(planned.kinema_job_action, strips._slot(planned)):
        for curve in list(bag):
            if curve.data_path == builder.PROP_IK_ENABLED:
                bag.remove(curve)
    planned.kinema_ik_enabled = True
    anim.action_blend_type = "ADD"
    anim.action_influence = 0.5
    anim.action_extrapolation = "NOTHING"
    bpy.context.view_layer.update()
    assert planned.kinema_ik_enabled
    assert "FINISHED" in bpy.ops.kinema.bake_ik(frame_start=10, frame_end=40)
    take = planned.kinema_takes.items_saved.get("Authored")
    assert take.action == hand and take.ik
    assert (take.blend, take.influence, take.extrapolation) == ("ADD", 0.5, "NOTHING")


def test_comparison_settings_before_drop(planned, prefs, modules, api):
    prefs.job_as_strips = False
    assert api.generate(planned).done
    anim = planned.animation_data
    _key(planned, modules, 31, B)
    anim.action_blend_type = "ADD"
    anim.action_influence = 0.5
    anim.action_extrapolation = "NOTHING"
    before = modules("ops.before_optimize")
    before.keep(planned, 1, 121, [])
    anim.action_blend_type = "REPLACE"
    anim.action_influence = 1.0
    anim.action_extrapolation = "HOLD"
    before.drop(planned)
    _switch(0)
    assert anim.action_blend_type == "ADD" and anim.action_influence == 0.5
    assert anim.action_extrapolation == "NOTHING"
    _switch()
    assert anim.action_blend_type == "REPLACE" and anim.action_influence == 1


def test_key_refusal_leaves_comparison_for_the_next_job_operation(planned, prefs, modules, api):
    import bpy

    prefs.job_as_strips = False
    assert api.generate(planned).done
    before = modules("ops.before_optimize")
    before.keep(planned, 1, 121, [])
    try:
        assert before.play_before(planned).done
        assert "CANCELLED" in bpy.ops.kinema.key_joints()
        assert "CANCELLED" in bpy.ops.kinema.teach_waypoint(key=True)
        assert "CANCELLED" in bpy.ops.kinema.switch_take(index=-2)
        assert before.playing_before(planned)
        assert "FINISHED" in bpy.ops.kinema.bake_ik(frame_start=10, frame_end=40)
        assert not before.playing_before(planned)
    finally:
        before.drop(planned)


def test_clean_revert_does_not_accumulate_takes(job, api):
    import bpy

    assert api.generate(job).done
    assert "FINISHED" in bpy.ops.kinema.optimize_motion()
    assert "FINISHED" in bpy.ops.kinema.revert_optimize()
    assert not job.kinema_takes.items_saved


def test_undo_redo_copy(job, modules, api):
    import bpy

    assert api.generate(job).done
    name = job.name
    bpy.ops.ed.undo_push(message="Generated job")
    assert "FINISHED" in bpy.ops.kinema.switch_take("EXEC_DEFAULT", True, index=-2)
    assert "FINISHED" in bpy.ops.ed.undo()
    rig = bpy.data.objects[name]
    assert not rig.kinema_takes.items_saved and rig.kinema_takes.current == -1
    assert _at(rig, modules, 61) == pytest.approx(B)
    assert "FINISHED" in bpy.ops.ed.redo()
    rig = bpy.data.objects[name]
    assert rig.kinema_takes.current == 0
    assert rig.animation_data.action == rig.kinema_takes.items_saved[0].action
    _switch()


def test_reload_while_editing(job, modules, api, tmp_path):
    import bpy

    assert api.generate(job).done
    name = job.name
    _switch(-2)
    _key(job, modules, 61, C)
    path = str(tmp_path / "take.blend")
    assert "FINISHED" in bpy.ops.wm.save_as_mainfile(filepath=path, copy=True)
    assert "FINISHED" in bpy.ops.wm.open_mainfile(filepath=path, load_ui=False)
    rig = bpy.data.objects[name]
    assert _at(rig, modules, 61) == pytest.approx(C)
    _switch()
    assert _at(rig, modules, 61) == pytest.approx(B)
    _switch(0)
    assert _at(rig, modules, 61) == pytest.approx(C)


@pytest.fixture
def tiled(planned, prefs, api):
    prefs.job_as_strips = True
    assert api.generate(planned).done
    return planned


def _edit_with_muted_first_motion(tiled, strips, same_source):
    _switch(-2)
    _switch()
    _, first, last = strips._job_tracks(tiled)
    if same_source:
        # Two uses of the same frames, at different times in the scene.
        a, b = first.strips[0], last.strips[0]
        b.action_frame_start = a.action_frame_start
        b.action_frame_end = a.action_frame_end
        assert strips._strip_source(a, None) == strips._strip_source(b, None)
        assert a.frame_start != b.frame_start
    first.mute = True
    _switch(0)
    return first, last


def test_repeated_strips_swap_scene_ranges(tiled, modules):
    strips = modules("ops.strips")
    first, last = _edit_with_muted_first_motion(tiled, strips, same_source=True)
    a, b = first.strips[0], last.strips[0]
    original = [(s.frame_start, s.frame_end) for s in (a, b)]
    a.frame_start_ui, b.frame_start_ui = b.frame_start, a.frame_start
    assert [(s.frame_start, s.frame_end) for s in (a, b)] == original[::-1]
    _switch()
    assert first.mute and not last.mute


@pytest.mark.parametrize("same_source", [False, True])
def test_delete_track_during_take(tiled, modules, tmp_path, same_source):
    import bpy

    strips = modules("ops.strips")
    name = tiled.name
    first, last = _edit_with_muted_first_motion(tiled, strips, same_source)
    tiled.animation_data.nla_tracks.remove(first)
    last.strips[0].name = "Renamed during editing"
    tiled.kinema_job_action.name = "Renamed job"
    path = str(tmp_path / "deleted.blend")
    assert "FINISHED" in bpy.ops.wm.save_as_mainfile(filepath=path, copy=True)
    assert "FINISHED" in bpy.ops.wm.open_mainfile(filepath=path, load_ui=False)
    _switch()
    base, last = strips._job_tracks(bpy.data.objects[name])
    assert not base.mute and not last.mute


def test_replacement_strip_reuses_name_and_slot(tiled, modules):
    strips = modules("ops.strips")
    _, first, last = strips._job_tracks(tiled)
    _switch(-2)
    old = last.strips[0]
    name, action, slot = old.name, old.action, old.action_slot
    last.strips.remove(old)
    replacement = strips._new_strip(last, name, 61, 121, action, slot, action_start=11)
    assert replacement.name == name and replacement.action_slot == slot
    _switch()
    assert last.mute and not first.mute


def test_track_order_changes_during_take(tiled, modules):
    import bpy

    strips = modules("ops.strips")
    base, first, last = strips._job_tracks(tiled)
    first.name, last.name = "First", "Last"
    first.mute = True
    _switch(-2)
    first.strips[0].name = "Renamed first"
    last.strips[0].name = "Renamed last"
    for track in tiled.animation_data.nla_tracks:
        track.select = track == first
    # Deleting a tweaked rig in an earlier test can leave the scene editor
    # locked even though this job has no strip in tweak mode.
    strips._scene_flag(tiled, False)
    window = bpy.context.window or bpy.context.window_manager.windows[0]
    area = next(a for a in window.screen.areas if a.type == "VIEW_3D")
    try:
        area.type = "NLA_EDITOR"
        region = next(r for r in area.regions if r.type == "WINDOW")
        with bpy.context.temp_override(window=window, area=area, region=region):
            assert "FINISHED" in bpy.ops.anim.channels_move(direction="UP")
    finally:
        area.type = "VIEW_3D"
    assert strips._job_tracks(tiled) == [base, last, first]
    _switch()
    assert not base.mute and first.mute and not last.mute


def test_bake_after_removing_job_tracks(tiled, modules):
    import bpy

    anim = tiled.animation_data
    for track in list(anim.nla_tracks):
        anim.nla_tracks.remove(track)
    bone = modules("rig.builder").joint_bones(tiled)[0]
    for frame in (1, 21, 41):
        bone.rotation_euler.y = 0.8
        assert bone.keyframe_insert("rotation_euler", index=1, frame=frame)
    action = anim.action
    original = _keys_by_slot(action)
    assert action != tiled.kinema_job_action
    assert "FINISHED" in bpy.ops.kinema.bake_ik(frame_start=10, frame_end=40)
    assert _keys_by_slot(action) != original
    assert _keys_by_slot(tiled.kinema_takes.items_saved["Before Bake"].action) == original


@pytest.mark.parametrize("operation", ["generate", "bake"])
def test_authored_slot_of_job_action(tiled, modules, api, operation):
    import bpy

    anim = tiled.animation_data
    action = tiled.kinema_job_action
    authored = action.slots.new(id_type="OBJECT", name="Authored")
    anim.action, anim.action_slot = action, authored
    bone = modules("rig.builder").joint_bones(tiled)[0]
    bone.rotation_euler.y = 0.75
    assert bone.keyframe_insert("rotation_euler", index=1, frame=151)
    anim.action_blend_type = "ADD"
    anim.action_influence = 0.5
    if operation == "generate":
        assert api.generate(tiled).done
    else:
        assert "FINISHED" in bpy.ops.kinema.bake_ik(frame_start=1, frame_end=21)
    take = tiled.kinema_takes.items_saved.get("Authored")
    assert take and take.slot == authored.handle and take.action == action
    assert take.blend == "ADD" and take.influence == 0.5
    _switch(tiled.kinema_takes.items_saved.find("Authored"))
    assert anim.action_slot == authored
    assert _at(tiled, modules, 151)[0] == pytest.approx(0.75)
    _switch()


@pytest.mark.parametrize("replace", [False, True])
def test_legacy_generated_job(planned, prefs, api, replace):
    prefs.job_as_strips = False
    assert api.generate(planned).done
    planned.property_unset("kinema_takes")
    assert planned.kinema_takes.working is None
    anim = planned.animation_data
    if replace:
        anim.action = anim.action.copy()
    action = anim.action
    original = _keys_by_slot(action)
    planned.kinema_waypoints["b"].q[0] += 0.1
    assert api.generate(planned).done
    assert planned.kinema_takes.items_saved["Authored"].action == action
    assert _keys_by_slot(action) == original
    assert _keys_by_slot(anim.action) != original
    assert planned.kinema_takes.working == anim.action
    assert api.generate(planned).done
    assert len(planned.kinema_takes.items_saved) == 1


def test_legacy_copy_after_clear(planned, modules, api, prefs):
    prefs.job_as_strips = False
    assert api.generate(planned).done
    _key(planned, modules, 31, B)
    before = modules("ops.before_optimize")
    before.keep(planned, 1, 121, [])
    copy = before.kept(planned)
    del copy["kinema_kept_settings"]
    planned.animation_data_clear()
    before.drop(planned)
    assert planned.kinema_takes.items_saved["Before Optimize"].action == copy


def test_unassigned_slots(arm6):
    import bpy

    anim = arm6.animation_data_create()
    action = bpy.data.actions.new("Empty")
    anim.action = action
    _switch(-2)
    copy = anim.action
    for a in (copy, action):
        for name in (arm6.name, "Other"):
            a.slots.new(id_type="OBJECT", name=name)
    anim.action_slot = None
    assert "CANCELLED" in bpy.ops.kinema.key_joints()
    _switch()
    assert anim.action == action and anim.action_slot is None
    assert "CANCELLED" in bpy.ops.kinema.switch_take(index=0)
    assert "CANCELLED" in bpy.ops.kinema.switch_take(index=-2)
    assert anim.action_slot is None


def test_removed_comparison_track_then_take(tiled, modules):
    import bpy

    strips = modules("ops.strips")
    before = modules("ops.before_optimize")
    anim = tiled.animation_data
    with strips.editing(tiled, bpy.context):
        before.keep(tiled, 1, 121, [])
        anim.action = None
    try:
        assert before.play_before(tiled).done
        anim.nla_tracks.remove(before._track(tiled))
        _switch(-2)
        assert not before.play_before(tiled).done
        assert not before.revert(bpy.context, tiled).done
        assert all(t.mute for t in strips._job_tracks(tiled))
        _switch()
        assert "FINISHED" in bpy.ops.kinema.check_motion()
        assert not any(t.mute for t in strips._job_tracks(tiled))
    finally:
        before.drop(tiled)


def test_solo_while_editing(tiled, modules):
    import bpy

    _switch(-2)
    track = modules("ops.strips")._job_tracks(tiled)[-1]
    track.is_solo = True
    original = _keys_by_slot(tiled.animation_data.action)
    bpy.context.scene.frame_set(31)
    assert "CANCELLED" in bpy.ops.kinema.key_joints()
    assert "CANCELLED" in bpy.ops.kinema.teach_waypoint(key=True)
    assert _keys_by_slot(tiled.animation_data.action) == original
    track.is_solo = False
    _switch()


@pytest.mark.parametrize("mode", ["ADD", "influence", "fade_in", "fade_out"])
def test_blended_strip_refuses_composite_pose(tiled, modules, mode):
    import bpy

    anim = tiled.animation_data
    base, first, _ = modules("ops.strips")._job_tracks(tiled)
    bone = modules("rig.builder").joint_bones(tiled)[0]
    for frame in (1, 121):
        bone.rotation_euler.y = 0.7
        assert bone.keyframe_insert("rotation_euler", index=1, frame=frame)
    anim.nla_tracks.new(prev=base).strips.new("Lower", 1, anim.action)
    anim.action = None
    strip = first.strips[0]
    if mode == "ADD":
        strip.blend_type = "ADD"
    elif mode == "influence":
        strip.use_animated_influence = True
        strip.influence = 0.5
    elif mode == "fade_in":
        strip.blend_in = 40
    else:
        strip.blend_out = 40
    bpy.context.scene.frame_set(31)
    bone.rotation_euler.y = 0.3
    keys = _keys_by_slot(tiled.kinema_job_action)
    assert "CANCELLED" in bpy.ops.kinema.key_joints()
    assert _keys_by_slot(tiled.kinema_job_action) == keys
    strip.blend_type = "REPLACE"
    strip.use_animated_influence = False
    strip.blend_in = strip.blend_out = 0
    _key(tiled, modules, 31, B)
    assert _at(tiled, modules, 31) == pytest.approx(B)


def test_refused_bake_preserves_comparison(job, modules, api):
    import bpy

    assert api.generate(job).done
    strips = modules("ops.strips")
    before = modules("ops.before_optimize")
    with strips.editing(job, bpy.context) as laid_out:
        before.keep(job, 1, 121, [])
        if laid_out:
            job.animation_data.action = None
    action = strips.job_action(job)
    curve = next(c for c in action.layers[0].strips[0].channelbags[0].fcurves
                 if "joint1" in c.data_path and c.array_index == 1)
    curve.lock = True
    assert before.play_before(job).done
    try:
        for first, last, message in [(30, 20, "before start"), (10, 40, "locked")]:
            with pytest.raises(RuntimeError, match=message):
                bpy.ops.kinema.bake_ik(frame_start=first, frame_end=last)
            assert before.playing_before(job)
            assert all(t.mute for t in strips._job_tracks(job))
    finally:
        before.play_optimized(job)
        before.drop(job)
