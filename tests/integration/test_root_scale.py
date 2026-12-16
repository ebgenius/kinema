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


@pytest.mark.parametrize("scale", UNEVEN, ids=["x", "y", "z"])
def test_generate_check_and_optimize_refuse_a_root_scaled_unevenly(
    arm6, builder, modules, scale  # noqa: F811
):
    import bpy

    _job(builder, arm6, ROOMY)
    generated = arm6.kinema_generated_job
    checked = [(row.name, row.line_error) for row in arm6.kinema_motion_check]
    _scale_root(arm6, builder, scale)
    shown = ", ".join(f"{value:g}" for value in scale)
    says = rf"Root is scaled unevenly, \({shown}\): a robot is rigid"
    with pytest.raises(RuntimeError, match=says + r".*Nothing was generated or checked"):
        bpy.ops.kinema.generate_motion()
    with pytest.raises(RuntimeError, match=says + r".*Nothing was generated or checked"):
        bpy.ops.kinema.check_motion()
    with pytest.raises(RuntimeError, match=says + r".*Nothing was optimized"):
        bpy.ops.kinema.optimize_motion()
    assert arm6.kinema_generated_job == generated
    assert [(row.name, row.line_error) for row in arm6.kinema_motion_check] == checked
    for report in (modules("api").generate(arm6), modules("api").check(arm6)):
        assert not report.done
        assert re.match(says, report.message)


def test_a_root_scaled_the_same_on_every_axis_is_taken(arm6, builder, modules):  # noqa: F811
    import bpy

    _scale_root(arm6, builder, (2.0, 2.0, 2.0))
    _job(builder, arm6, ROOMY)
    assert "FINISHED" in bpy.ops.kinema.check_motion()
    assert "FINISHED" in bpy.ops.kinema.optimize_motion()
