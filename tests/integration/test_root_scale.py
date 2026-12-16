"""A Root scaled more along one axis than another is refused (#209).

Scaled unevenly, Root shears every rotation under it: the robot isn't rigid, so
neither a line nor a turn means what it says, and Generate Motion and Optimize
Motion both missed the waypoints' turns and lines by tens of millimetres and
degrees. Generate Motion, Check Again and Optimize Motion refuse it; scaled the
same on every axis, it is a robot of another size, which they take.
"""

from __future__ import annotations

import re

import pytest

from ..conftest import requires_bpy
from .test_optimize import ROOMY, _job, arm6, builder, modules  # noqa: F401

pytestmark = requires_bpy

UNEVEN = [(2.0, 1.0, 1.0), (1.0, 2.0, 1.0), (1.0, 1.0, 2.0)]


def _scale_root(rig, builder, scale):  # noqa: F811
    import bpy

    rig.pose.bones[builder.ROOT_BONE].scale = scale
    bpy.context.view_layer.update()


def _plain(struct) -> dict:
    """``struct``'s own values, by name: everything but pointers and collections."""
    return {
        prop.identifier: (
            tuple(getattr(struct, prop.identifier))
            if getattr(prop, "is_array", False)
            else getattr(struct, prop.identifier)
        )
        for prop in struct.bl_rna.properties
        if prop.type not in {"POINTER", "COLLECTION"} and prop.identifier != "rna_type"
    }


def _stored(rig, modules) -> dict:  # noqa: F811
    """Everything a refusal must leave as it was: the rig's Kinema settings and
    fingerprints, every row of the stored check, and every key of the rig's own."""
    keys = {
        (curve.data_path, curve.array_index): [
            (tuple(point.co), tuple(point.handle_left), tuple(point.handle_right))
            for point in curve.keyframe_points
        ]
        for container in modules("ops.ik").own_fcurve_containers(rig)
        for curve in container
    }
    settings = {
        name: value for name, value in _plain(rig).items() if name.startswith("kinema_")
    }
    return {
        "settings": settings,
        "check": [_plain(row) for row in rig.kinema_motion_check],
        "keys": keys,
    }


@pytest.mark.parametrize("scale", UNEVEN, ids=["x", "y", "z"])
def test_generate_check_and_optimize_refuse_a_root_scaled_unevenly(
    arm6, builder, modules, scale  # noqa: F811
):
    import bpy

    _job(builder, arm6, ROOMY)
    _scale_root(arm6, builder, scale)
    before = _stored(arm6, modules)
    assert before["keys"] and before["check"], "precondition: a job generated and checked"
    shown = ", ".join(f"{value:g}" for value in scale)
    says = rf"Root is scaled unevenly, \({shown}\): a robot is rigid"
    with pytest.raises(RuntimeError, match=says + r".*Nothing was generated or checked"):
        bpy.ops.kinema.generate_motion()
    with pytest.raises(RuntimeError, match=says + r".*Nothing was generated or checked"):
        bpy.ops.kinema.check_motion()
    with pytest.raises(RuntimeError, match=says + r".*Nothing was optimized"):
        bpy.ops.kinema.optimize_motion()
    assert _stored(arm6, modules) == before
    for report in (modules("api").generate(arm6), modules("api").check(arm6)):
        assert not report.done
        assert re.match(says, report.message)
        assert _stored(arm6, modules) == before


def test_a_script_is_refused_without_updating_the_scene_first(
    arm6, builder, modules  # noqa: F811
):
    """Root's scale set and the API called at once, no view layer update
    between: read as set, both ways."""
    import bpy

    _job(builder, arm6, ROOMY)
    api, root = modules("api"), arm6.pose.bones[builder.ROOT_BONE]
    root.scale = (2.0, 1.0, 1.0)
    report = api.check(arm6)
    assert not report.done and "Root is scaled unevenly, (2, 1, 1)" in report.message
    root.scale = (1.0, 1.0, 1.0)
    assert api.check(arm6).done
    assert "FINISHED" in bpy.ops.kinema.generate_motion()


def test_a_scale_just_past_the_tolerance_is_shown_as_it_is(
    arm6, builder, modules  # noqa: F811
):
    _scale_root(arm6, builder, (1.0002, 1.0, 1.0))
    assert "(1.0002, 1, 1)" in modules("ops.waypoints").uneven_root(arm6)
    _scale_root(arm6, builder, (1.00005, 1.0, 1.0))
    assert modules("ops.waypoints").uneven_root(arm6) is None


def test_the_panel_marks_a_check_outdated_once_root_is_uneven(
    arm6, builder, modules  # noqa: F811
):
    import bpy

    panel = modules("ui.panel")
    _job(builder, arm6, ROOMY)
    assert panel.check_outdated(arm6, bpy.context.scene) == "", "precondition: current"
    _scale_root(arm6, builder, (2.0, 1.0, 1.0))
    assert panel.check_outdated(arm6, bpy.context.scene).startswith(
        "Root is scaled unevenly, (2, 1, 1)"
    )


def _key_scale(action, slot, root, keys):
    """Key ``root``'s scale in ``action``, for ``slot``, at each (frame, scale)."""
    if not action.layers:
        action.layers.new("Layer").strips.new(type="KEYFRAME")
    bag = action.layers[0].strips[0].channelbag(slot, ensure=True)
    path = f'pose.bones["{root.name}"].scale'
    for axis in range(3):
        curve = bag.fcurves.find(path, index=axis) or bag.fcurves.new(path, index=axis)
        for frame, scale in keys:
            curve.keyframe_points.insert(frame, scale[axis])
    return bag


GROWING = [(ROOMY[0], (1.0, 1.0, 1.0)), (ROOMY[1], (2.0, 1.0, 1.0))]


def _keyed(where, rig, builder, modules, monkeypatch):  # noqa: F811
    """A job generated with Root even on its first frame and keyed, in
    ``where``, to (2, 1, 1) by B's frame; the action the keys are in."""
    import bpy

    if where.startswith("the job's strips"):
        monkeypatch.setattr(modules("prefs").get_prefs(), "job_as_strips", True)
    _job(builder, rig, ROOMY)
    root, anim = rig.pose.bones[builder.ROOT_BONE], rig.animation_data
    if where == "the active action":
        action, slot = anim.action, anim.action_slot
    elif where.startswith("the job's strips"):
        assert modules("ops.strips").laid_out(rig), "precondition: laid out as strips"
        action, slot = rig.kinema_job_action, modules("ops.strips")._slot(rig)
    else:
        action = bpy.data.actions.new("Grow")
        slot = action.slots.new("OBJECT", rig.name)
    _key_scale(action, slot, root, GROWING)
    if where == "another track":
        strip = anim.nla_tracks.new().strips.new("Grow", ROOMY[0], action)
        strip.action_slot = slot
    bpy.context.scene.frame_set(ROOMY[1])
    assert root.scale[0] > 1.99, "precondition: the keys play"
    if where == "the job's strips, muted":
        # As Play Before Optimize leaves them: Generate writes to them all the same.
        for track in modules("ops.strips")._job_tracks(rig):
            track.mute = True
        root.scale = (1.0, 1.0, 1.0)  # Nothing plays it back once they're muted.
    bpy.context.scene.frame_set(ROOMY[0])
    assert tuple(root.scale) == (1.0, 1.0, 1.0), "precondition: even where it starts"
    return action


@pytest.mark.parametrize(
    "where", ["the active action", "the job's strips", "the job's strips, muted", "another track"]
)
def test_a_root_keyed_to_change_is_refused(arm6, builder, modules, monkeypatch, where):  # noqa: F811
    """Even on the frame it's generated from, uneven on B's: refused wherever
    the keys are, before anything is keyed or stored."""
    import bpy

    action = _keyed(where, arm6, builder, modules, monkeypatch)
    before = _stored(arm6, modules)
    says = f'Root\'s scale is keyed in "{re.escape(action.name)}": a robot keeps one size'
    for run in (bpy.ops.kinema.generate_motion, bpy.ops.kinema.check_motion,
                bpy.ops.kinema.optimize_motion):
        with pytest.raises(RuntimeError, match=says):
            run()
    for report in (modules("api").generate(arm6), modules("api").check(arm6)):
        assert not report.done and re.match(says, report.message)
    assert _stored(arm6, modules) == before


def test_a_driven_root_scale_is_refused(arm6, builder, modules):  # noqa: F811
    import bpy

    _job(builder, arm6, ROOMY)
    root = arm6.pose.bones[builder.ROOT_BONE]
    root.driver_add("scale", 0).driver.expression = "1.0"
    with pytest.raises(RuntimeError, match=r"Root's scale is driven: a robot keeps one size"):
        bpy.ops.kinema.check_motion()


@pytest.mark.parametrize("how", ["muted curves", "a muted track", "one size kept"])
def test_keys_that_dont_change_roots_size_are_taken(
    arm6, builder, modules, monkeypatch, how  # noqa: F811
):
    """Muted, they play nothing; holding Root at one size on every axis, as a
    whole keying set does, they change nothing."""
    import bpy

    if how == "one size kept":
        _job(builder, arm6, ROOMY)
        root, anim = arm6.pose.bones[builder.ROOT_BONE], arm6.animation_data
        _key_scale(anim.action, anim.action_slot, root,
                   [(ROOMY[0], (1.0,) * 3), (ROOMY[1], (1.0,) * 3)])
    else:
        action = _keyed(
            "the active action" if how == "muted curves" else "another track",
            arm6, builder, modules, monkeypatch,
        )
        if how == "muted curves":
            for curve in action.layers[0].strips[0].channelbags[0].fcurves:
                if curve.data_path.endswith(".scale"):
                    curve.mute = True
        else:
            arm6.animation_data.nla_tracks[-1].mute = True
    assert modules("ops.waypoints").uneven_root(arm6) is None
    assert "FINISHED" in bpy.ops.kinema.check_motion()
