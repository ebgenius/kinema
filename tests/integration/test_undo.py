"""Live IK after undo and redo. Needs a real ``bpy``.

Undo puts a rig's bones back without running any of the operators that drop what
the solver was built from, so each test drives a real undo step and then drags the
IK target, which is where a solver left over from before shows.
"""

from __future__ import annotations

import importlib

import numpy as np
import pytest

from ..conftest import requires_bpy

pytestmark = requires_bpy

#: Metres. A solver for another robot is centimetres off, or doesn't solve at all.
REACHED = 5e-4


@pytest.fixture
def builder(addon):
    return importlib.import_module(f"{addon.__name__}.rig.builder")


@pytest.fixture
def manager(addon):
    return importlib.import_module(f"{addon.__name__}.solver.manager")


@pytest.fixture
def handlers(addon):
    return importlib.import_module(f"{addon.__name__}.handlers")


@pytest.fixture(autouse=True)
def _free_compiled_solvers(manager):
    yield
    manager.invalidate()


def _rig():
    """The rig as it is now: undo replaces the object a test held on to."""
    import bpy

    return next(o for o in bpy.data.objects if o.type == "ARMATURE" and o.get("kinema_rig"))


@pytest.fixture
def arm6(addon, fixture_dir, clean_scene, builder):
    """arm6 in a working pose with live IK, as the undo step to come back to."""
    import bpy

    bpy.ops.kinema.build_robot(filepath=str(fixture_dir / "arm6.urdf"))
    rig = _rig()
    bpy.context.view_layer.objects.active = rig
    rig.select_set(True)
    for name, value in {"joint2": -0.6, "joint3": 1.0, "joint5": 0.4}.items():
        rig.pose.bones[name].rotation_euler[1] = value
    bpy.context.view_layer.update()
    rig.kinema_solver_mode = "NUMPY"
    assert "FINISHED" in bpy.ops.kinema.add_ik()
    rig.kinema_ik_enabled = True
    bpy.context.view_layer.update()


def _push(message: str) -> None:
    import bpy

    bpy.ops.ed.undo_push(message=message)


def _click(operator, **settings) -> None:
    """Run as a click runs it, for the undo step."""
    assert operator("EXEC_DEFAULT", True, **settings) == {"FINISHED"}


@pytest.fixture
def drag(builder, handlers):
    """Move the IK target along X; how far from it the tool then stands, in metres."""
    return lambda by=0.02: _drag(builder, handlers, by)


def _drag(builder, handlers, by: float) -> float:
    import bpy

    rig = _rig()
    # A solve that compiled counts as slow, and the next update would be skipped.
    handlers._last_duration.clear()
    target = rig.pose.bones[rig[builder.PROP_IK_BONE]]
    matrix = target.matrix.copy()
    matrix.translation.x += by
    target.matrix = matrix
    bpy.context.view_layer.update()
    bpy.context.view_layer.update()
    tool = rig.pose.bones[builder.tool_bone_name(rig)]
    return (tool.matrix.translation - target.matrix.translation).length


def _set_tool() -> None:
    import bpy

    rig = _rig()
    rig.kinema_tcp_offset = (0.0, 0.0, 0.2)
    _click(bpy.ops.kinema.set_tcp, bone="joint6")


@pytest.mark.parametrize("mode", ["NUMPY", "PYROKI"])
def test_set_tool_undone_and_redone(arm6, drag, mode):
    import bpy

    _rig().kinema_solver_mode = mode
    assert drag() < REACHED, "precondition: live IK follows"
    _push("before the tool")
    _set_tool()
    assert drag() < REACHED

    bpy.ops.ed.undo()
    assert drag() < REACHED
    bpy.ops.ed.redo()
    assert drag() < REACHED


def test_an_external_axis_undone_and_redone(arm6, drag, builder, manager):
    import bpy

    assert drag() < REACHED
    _push("before the axis")
    _click(bpy.ops.kinema.add_external_axis)
    assert drag() < REACHED
    assert len(manager.get_solver(_rig()).chain.bone_names) == 7, "precondition: a new axis"

    bpy.ops.ed.undo()
    assert drag() < REACHED
    assert len(manager.get_solver(_rig()).chain.bone_names) == 6

    bpy.ops.ed.redo()
    assert drag() < REACHED
    assert len(manager.get_solver(_rig()).chain.bone_names) == 7


def test_removing_an_external_axis_undone(arm6, drag, builder):
    """The arm alone still reaches with the rail where it was; once the rail is
    held somewhere else, a solver that doesn't know it misses by that much."""
    import bpy

    _click(bpy.ops.kinema.add_external_axis)
    axis = next(b.name for b in _rig().data.bones if builder.PROP_EXTERNAL in b)
    assert drag() < REACHED
    _push("before the removal")
    _click(bpy.ops.kinema.remove_external_axis, bone=axis)
    assert drag() < REACHED

    bpy.ops.ed.undo()
    rail = _rig().pose.bones[axis]
    rail.kinema_ik_hold = True
    rail.location[1] += 0.1
    bpy.context.view_layer.update()
    assert drag() < REACHED


def test_a_rail_put_back_along_another_axis(arm6, drag, builder, manager):
    """The same joints on the same links, so only the model itself says that the
    compiled solver is for the other rail."""
    import bpy

    def held_out(by: float) -> None:
        rail = _rig().pose.bones["rail"]
        rail.kinema_ik_hold = True
        rail.location[1] = by
        bpy.context.view_layer.update()

    def add(direction: str) -> None:
        bpy.ops.kinema.add_external_axis(axis_name="rail", direction=direction)
        manager.release(manager.rig_identity(_rig()))  # as once the edit has settled
        held_out(0.1)

    _rig().kinema_solver_mode = "PYROKI"
    add("X")
    assert drag() < REACHED
    _push("a rail along X")
    bpy.ops.kinema.remove_external_axis(bone="rail")
    add("Y")
    assert drag() < REACHED
    _push("a rail along Y")  # one step for both, so nothing solves between them
    assert manager.get_solver(_rig()).last_result.backend == "PyRoki", "precondition"

    bpy.ops.ed.undo()
    along = _rig().data.bones["rail"].matrix_local.col[1]
    np.testing.assert_allclose(along[:3], [1, 0, 0], atol=1e-6, err_msg="precondition: undone")
    held_out(0.15)
    assert drag() < REACHED
    assert manager.get_solver(_rig()).last_result.backend == "PyRoki"


def test_an_unrelated_undo_keeps_the_solvers(arm6, drag, builder, manager):
    """Nothing is built again for it: PyRoki would load the description and compile."""
    import bpy

    _rig().kinema_solver_mode = "PYROKI"
    assert drag() < REACHED
    _push("before the edit")
    bpy.context.scene["kinema_test_edit"] = 1
    _push("an edit")
    solver = manager.get_solver(_rig())
    compiled = [entry[0] for entry in manager._pyroki_cache.values()]
    assert compiled, "precondition: PyRoki solves"

    bpy.ops.ed.undo()
    assert "kinema_test_edit" not in bpy.context.scene, "precondition: undone"
    assert drag() < REACHED
    assert manager.get_solver(_rig()) is solver
    assert [entry[0] for entry in manager._pyroki_cache.values()] == compiled


def test_limits_undone_reach_the_compiled_solver(arm6, drag, builder, manager):
    """A speed is no part of the chain, so only the PyRoki model holds the old one."""
    import bpy

    _rig().kinema_solver_mode = "PYROKI"
    drag()
    solver = manager.get_solver(_rig()).pyroki(_rig())
    was = np.array(solver.robot.joints.velocity_limits)
    _push("before the speed")
    _rig().data.bones["joint1"][builder.PROP_VELOCITY] = 0.123
    manager.refresh_limits(_rig())
    assert not np.allclose(solver.robot.joints.velocity_limits, was), "precondition"
    _push("the speed")

    bpy.ops.ed.undo()
    np.testing.assert_allclose(solver.robot.joints.velocity_limits, was)


def test_a_description_undone_back_to_one_that_loads(arm6, drag, builder, manager):
    """PyRoki gave up on the description set by the step undone. The chain is the
    same either way, so only the source says it is worth another try."""
    import bpy

    _rig().kinema_solver_mode = "PYROKI"
    _push("before the source")
    _rig()[builder.PROP_SOURCE] = "C:/nowhere/none.urdf"
    _push("the source")
    manager.invalidate()
    drag()
    assert manager.get_solver(_rig()).pyroki_error, "precondition: it can't be built"

    bpy.ops.ed.undo()
    drag()
    assert manager.get_solver(_rig()).pyroki_error is None
    assert manager.get_solver(_rig()).last_result.backend == "PyRoki"
