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


def test_a_root_keyed_uneven_during_the_job_is_refused(arm6, builder, modules):  # noqa: F811
    """Even on the frame it's generated from, and keyed to (2, 1, 1) by B's
    frame: refused, naming the frame it is most uneven on."""
    import bpy

    _job(builder, arm6, ROOMY)
    root = arm6.pose.bones[builder.ROOT_BONE]
    root.keyframe_insert("scale", frame=ROOMY[0])
    root.scale = (2.0, 1.0, 1.0)
    root.keyframe_insert("scale", frame=ROOMY[1])
    bpy.context.scene.frame_set(ROOMY[0])
    assert tuple(root.scale) == (1.0, 1.0, 1.0), "precondition: even where it starts"
    before = _stored(arm6, modules)
    says = rf"Root is scaled unevenly on frame {ROOMY[1]}, \(2, 1, 1\)"
    for run in (bpy.ops.kinema.generate_motion, bpy.ops.kinema.check_motion,
                bpy.ops.kinema.optimize_motion):
        with pytest.raises(RuntimeError, match=says):
            run()
    assert _stored(arm6, modules) == before


def test_a_root_scaled_the_same_on_every_axis_is_taken(arm6, builder, modules):  # noqa: F811
    import bpy

    _scale_root(arm6, builder, (2.0, 2.0, 2.0))
    _job(builder, arm6, ROOMY)
    assert "FINISHED" in bpy.ops.kinema.check_motion()
    assert "FINISHED" in bpy.ops.kinema.optimize_motion()
