"""What Kinema keeps for a robot survives renaming it. Needs a real ``bpy``."""

from __future__ import annotations

import importlib

import pytest

from ..conftest import requires_bpy

pytestmark = requires_bpy

#: Metres. A solver for another robot is centimetres off.
REACHED = 5e-4


@pytest.fixture
def modules(addon):
    return lambda name: importlib.import_module(f"{addon.__name__}.{name}")


@pytest.fixture
def builder(modules):
    return modules("rig.builder")


@pytest.fixture
def manager(modules):
    return modules("solver.manager")


@pytest.fixture(autouse=True)
def _forget(manager, modules):
    yield
    manager.invalidate()
    modules("ops.deferral").forget()
    modules("ops.ik").forget_auto_search()


@pytest.fixture
def arm6(addon, fixture_dir, clean_scene, builder):
    """arm6 in a working pose with live IK, solving on NumPy."""
    import bpy

    bpy.ops.kinema.build_robot(filepath=str(fixture_dir / "arm6.urdf"))
    rig = next(o for o in bpy.data.objects if builder.is_kinema_rig(o))
    bpy.context.view_layer.objects.active = rig
    rig.select_set(True)
    for name, value in {"joint2": -0.6, "joint3": 1.0, "joint5": 0.4}.items():
        rig.pose.bones[name].rotation_euler[1] = value
    bpy.context.view_layer.update()
    rig.kinema_solver_mode = "NUMPY"
    assert "FINISHED" in bpy.ops.kinema.add_ik()
    rig.kinema_ik_enabled = True
    bpy.context.view_layer.update()
    return rig


def _drag(builder, rig, by: float = 0.02) -> float:
    """Move the IK target along X; how far from it the tool then stands, in metres."""
    import bpy

    target = rig.pose.bones[rig[builder.PROP_IK_BONE]]
    matrix = target.matrix.copy()
    matrix.translation.x += by
    target.matrix = matrix
    bpy.context.view_layer.update()
    tool = rig.pose.bones[builder.tool_bone_name(rig)]
    return (tool.matrix.translation - target.matrix.translation).length


@pytest.mark.parametrize("renamed", [False, True])
def test_a_rail_replaced_after_a_rename(arm6, builder, manager, modules, renamed):
    """The new rail has the old one's joints and links, so nothing but dropping the
    compiled solver keeps it from answering for the rail that is gone."""
    import bpy

    def add(direction: str) -> None:
        bpy.ops.kinema.add_external_axis(axis_name="rail", direction=direction)
        manager.release(manager.rig_identity(arm6))  # as once the edit has settled
        rail = arm6.pose.bones["rail"]
        rail.kinema_ik_hold = True
        rail.location[1] = 0.1
        bpy.context.view_layer.update()
        modules("handlers")._last_duration.clear()  # what compiled isn't slow
        assert _drag(builder, arm6) < REACHED
        assert manager.get_solver(arm6).last_result.backend == "PyRoki", "precondition"

    arm6.kinema_solver_mode = "PYROKI"
    add("X")
    if renamed:
        arm6.name = "Renamed"
    bpy.ops.kinema.remove_external_axis(bone="rail")
    assert not any(key[0] == manager.rig_identity(arm6) for key in manager._pyroki_cache)
    add("Y")


def test_a_rename_doesnt_pull_a_hand_posed_arm_back(arm6, builder):
    """Live IK leaves an arm posed by hand alone until its target moves."""
    import bpy

    assert _drag(builder, arm6) < REACHED
    joint = arm6.pose.bones["joint1"]
    joint.rotation_euler[1] += 0.3
    bpy.context.view_layer.update()
    posed = joint.rotation_euler[1]
    arm6.name = "Renamed"
    arm6.update_tag()
    bpy.context.view_layer.update()
    assert joint.rotation_euler[1] == posed


def test_a_compile_put_off_waits_for_the_renamed_rig(arm6, manager, modules, monkeypatch):
    deferral = modules("ops.deferral")
    compiled = []
    monkeypatch.setattr(deferral, "compile_now", compiled.append)
    monkeypatch.setattr(deferral, "settled", lambda: True)
    deferral.defer(arm6)
    arm6.name = "Renamed"
    assert manager.deferred(arm6)
    assert deferral.compile_when_settled() is None
    assert compiled == [arm6]
    assert not manager.deferred(arm6)


def test_a_deleted_rig_isnt_put_off_for_good(arm6, manager, modules, monkeypatch):
    """Undoing the deletion brings back the same rig, by identity."""
    import bpy

    deferral = modules("ops.deferral")
    monkeypatch.setattr(deferral, "settled", lambda: True)
    deferral.defer(arm6)
    bpy.data.objects.remove(arm6, do_unlink=True)
    deferral.compile_when_settled()
    assert not manager._deferred and not deferral._waiting


def test_auto_configuration_still_knows_the_rig(arm6, builder, modules, monkeypatch):
    ik, handlers = modules("ops.ik"), modules("handlers")
    monkeypatch.setattr(ik, "_playing_or_rendering", lambda: False)
    solved = []
    monkeypatch.setattr(handlers, "solve_rig", lambda rig, **_: solved.append(rig))
    arm6.kinema_auto_configuration = True
    ik._auto_switched.add(modules("solver.manager").rig_identity(arm6))
    ik._search_later(modules("solver.manager").rig_identity(arm6), 60.0)
    arm6.name = "Renamed"
    assert ik.switched_since_recorded(arm6)
    (retry,) = ik._auto_retry.values()
    import bpy

    bpy.app.timers.unregister(retry)
    retry()
    assert solved == [arm6]
