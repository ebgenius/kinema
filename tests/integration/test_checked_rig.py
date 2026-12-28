"""The rig Motion Check measured, including constraints animated by the job (#234)."""

import importlib

import pytest

from ..conftest import requires_bpy
from . import test_checked_playback as playback
from . import test_strips

api, checked = playback.api, playback.checked
arm6, builder = test_strips.arm6, test_strips.builder
gripper, prefs = playback.gripper, playback.prefs
pytestmark = requires_bpy


@pytest.fixture(params=[False, True], ids=["action", "strips"])
def job(arm6, api, checked, prefs, request):
    import bpy

    prefs.job_as_strips = request.param
    arm6.kinema_solver_mode = "NUMPY"
    assert api.generate(arm6).done
    for frame in (1, 31, 61):
        bpy.context.scene.frame_set(frame)
        assert not checked()
    return arm6


def _recheck(checked):
    import bpy

    assert checked()
    assert "FINISHED" in bpy.ops.kinema.check_motion()
    assert not checked()


def test_load_limits_only_when_the_values_change(job, checked, tmp_path):
    import bpy

    path = tmp_path / "limits.yaml"
    path.write_text(
        "joint_limits:\n  joint1:\n    has_velocity_limits: true\n    max_velocity: 0.2\n",
        encoding="utf-8",
    )
    assert job.kinema_motion_check[0].speed_ratio < 1
    assert "FINISHED" in bpy.ops.kinema.load_joint_limits(filepath=str(path))
    _recheck(checked)
    assert job.kinema_motion_check[0].speed_ratio > 1
    assert "FINISHED" in bpy.ops.kinema.load_joint_limits(filepath=str(path))
    assert not checked()


@pytest.mark.parametrize("edit", ["offset", "parent", "rest"])
def test_tool_placement(job, checked, builder, edit):
    import bpy

    tool = builder.tool_bone_name(job)
    if edit == "offset":
        parent = job.data.bones[tool].parent.name
        assert "FINISHED" in bpy.ops.kinema.edit_tcp(parent=parent, offset=(0.05, 0, 0.15))
    else:
        # Isolate each change, without Edit Tool snapping the IK goal too.
        bpy.ops.object.mode_set(mode="EDIT")
        try:
            bone = job.data.edit_bones[tool]
            if edit == "parent":
                bone.parent = job.data.edit_bones["joint3"]
            else:
                bone.roll += 0.1
        finally:
            bpy.ops.object.mode_set(mode="OBJECT")
    _recheck(checked)


def test_ik_constraint(job, checked, builder, api):
    import bpy

    job.kinema_motions[0].move = "LINEAR"
    assert api.generate(job).done
    bpy.context.scene.frame_set(21)
    assert not checked()
    target = bpy.data.objects.new("Moving parent", None)
    bpy.context.scene.collection.objects.link(target)
    target.keyframe_insert("location", frame=1)
    target.location.x += 0.1
    target.keyframe_insert("location", frame=61)
    constraints = job.pose.bones[job[builder.PROP_IK_BONE]].constraints
    child = constraints.new("CHILD_OF")
    child.target = target
    _recheck(checked)
    bpy.context.scene.frame_set(12)
    child.show_expanded = not child.show_expanded
    assert not checked()
    child.use_location_x = False
    _recheck(checked)
    child.mute = True
    _recheck(checked)
    constraints.remove(child)
    _recheck(checked)


def test_joint_constraint(job, checked):
    constraint = job.pose.bones["joint1"].constraints[0]
    assert constraint.type == "LIMIT_ROTATION"
    constraint.max_y = 0.3
    _recheck(checked)


def test_keying_one_component_leaves_the_other_two_live(job, checked, addon):
    import bpy

    ik = importlib.import_module(f"{addon.__name__}.ops.ik")
    pivot = job.pose.bones["joint1"].constraints.new("PIVOT")
    curves = next(ik.own_fcurve_containers(job))
    curve = curves.new(pivot.path_from_id("offset"), index=0)
    curve.keyframe_points.insert(1, 0)
    curve.keyframe_points.insert(61, 0.1)
    _recheck(checked)
    bpy.context.scene.frame_set(1)
    assert not checked()
    pivot.offset.y += 0.1
    _recheck(checked)


@pytest.mark.parametrize("channel", ["influence", "enabled", "mute", "driver"])
def test_constraint_animation(job, checked, addon, channel):
    import bpy

    constraint = job.pose.bones["joint1"].constraints[0]
    driven = channel == "driver"
    if driven:
        driver = constraint.driver_add("influence").driver
        driver.expression = "frame / 100"
        channel = "influence"
    else:
        ik = importlib.import_module(f"{addon.__name__}.ops.ik")
        curves = next(ik.own_fcurve_containers(job))
        curve = curves.new(constraint.path_from_id(channel))
        curve.keyframe_points.insert(1, 0)
        curve.keyframe_points.insert(61, 1)
    _recheck(checked)
    seen = set()
    for frame in (1, 61, 31):
        bpy.context.scene.frame_set(frame)
        seen.add(getattr(constraint, channel))
        assert not checked()
    assert len(seen) > 1
    if driven:
        driver.expression = "frame / 200"
    else:
        curve.keyframe_points.insert(31, 0)
    _recheck(checked)


def test_reopen_checked_job(job, checked, addon, tmp_path):
    import bpy

    panel = importlib.import_module(f"{addon.__name__}.ui.panel")
    name = job.name
    assert "FINISHED" in bpy.ops.kinema.edit_tcp(
        parent="joint6", offset=(0.05, 0, 0.15), rotation=(0.1, 0.2, 0.3)
    )
    _recheck(checked)
    path = str(tmp_path / "checked.blend")
    assert "FINISHED" in bpy.ops.wm.save_as_mainfile(filepath=path, copy=True)
    assert "FINISHED" in bpy.ops.wm.open_mainfile(filepath=path, load_ui=False)
    rig = bpy.data.objects[name]
    assert not panel.check_outdated(rig, bpy.context.scene)


@pytest.mark.parametrize("limit", ["LOWER", "UPPER", "VELOCITY", "ACCELERATION"])
def test_mimic_limits(addon, api, gripper, builder, limit):
    import bpy

    panel = importlib.import_module(f"{addon.__name__}.ui.panel")
    api.add_waypoint(gripper, "a", [0.0, 0.0])
    api.add_waypoint(gripper, "b", [0.4, 0.03])
    api.add_motion(gripper, "a", "b", 1, 41)
    assert api.generate(gripper).done
    assert not panel.check_outdated(gripper, bpy.context.scene)
    bone = gripper.data.bones["grip_mirror"]
    bone[getattr(builder, f"PROP_{limit}")] = -0.02 if limit == "LOWER" else 0.02
    _recheck(lambda: panel.check_outdated(gripper, bpy.context.scene))
