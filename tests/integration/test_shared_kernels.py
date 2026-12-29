"""The IK kernel is one for every rig, not one per rig. Needs a real ``bpy`` and JAX.

The claims:

* a robot built again -- a second rig from the same description, or the same
  rig rebuilt -- is the same robot to JAX: it shares the joint variable class
  PyRoki makes per robot, and a jitted function it goes through traces nothing
  new;
* the IK kernel is shared, so the second rig's first solve traces nothing;
* opening a file keeps the functions warm but replaces all rig state.
  Unregistering drops Kinema's references to the functions too.

Each new trace used to be kept by JAX for the rest of the session, several
hundred MB a rig; the in-Blender suite, which builds a rig per test, grew to
about 20 GB a process.
"""

from __future__ import annotations

import importlib

import pytest

from ..conftest import requires_bpy

pytestmark = requires_bpy


@pytest.fixture
def manager(addon):
    return importlib.import_module(f"{addon.__name__}.solver.manager")


@pytest.fixture
def backend(addon):
    return importlib.import_module(f"{addon.__name__}.solver.pyroki_backend")


def _arm6_with_ik(fixture_dir, manager, description="arm6.urdf"):
    """A new arm6 rig with PyRoki IK, warmed up: its first solve done."""
    import bpy

    before = set(bpy.data.objects)
    assert "FINISHED" in bpy.ops.kinema.build_robot(filepath=str(fixture_dir / description))
    (rig,) = [o for o in bpy.data.objects if o not in before and o.get("kinema_rig")]
    bpy.context.view_layer.objects.active = rig
    rig.kinema_solver_mode = "PYROKI"
    assert "FINISHED" in bpy.ops.kinema.add_ik()  # warms the solver up
    solver = manager.get_solver(rig).pyroki(rig, build=False)
    assert solver is not None, "PyRoki did not build"
    return solver


def test_a_robot_built_again_is_the_same_robot(addon, fixture_dir, clean_scene, manager):
    first = _arm6_with_ik(fixture_dir, manager)
    forward = type(first.robot).forward_kinematics
    first.forward_kinematics(first.robot.joints.lower_limits)
    traced = forward._cache_size()
    assert traced >= 1, "precondition: forward kinematics traced for the first rig"

    second = _arm6_with_ik(fixture_dir, manager)
    assert second.robot is not first.robot, "precondition: two robots, one per rig"
    assert second.robot.joint_var_cls is first.robot.joint_var_cls
    second.forward_kinematics(second.robot.joints.lower_limits)
    assert forward._cache_size() == traced, "the second robot traced forward kinematics again"


def test_a_second_rig_traces_no_ik_kernel(addon, fixture_dir, clean_scene, manager):
    first = _arm6_with_ik(fixture_dir, manager)
    (kernel, _) = first._solver(avoid_singularities=True)
    traced = kernel._cache_size()
    assert traced >= 1, "precondition: the first rig's warm-up traced the kernel"

    second = _arm6_with_ik(fixture_dir, manager)
    assert second is not first, "precondition: a solver of its own for the second rig"
    assert second._solver(avoid_singularities=True)[0] is kernel
    assert kernel._cache_size() == traced, "the second rig traced the IK kernel again"


def test_opening_files_reuses_the_function_but_reads_each_robot(
    fixture_dir, clean_scene, manager, tmp_path
):
    import bpy

    # Same names and joint count, different wrist limits.
    paths = []
    for model in ("arm6", "arm6_wide"):
        # Start each file without the other robot's meshes, IK target or collections.
        assert "FINISHED" in bpy.ops.wm.read_homefile(use_empty=True)
        assert not bpy.data.objects
        _arm6_with_ik(fixture_dir, manager, model + ".urdf")
        rig = bpy.context.view_layer.objects.active
        rig.name = "Robot"
        rig.kinema_ik_enabled = False
        path = str(tmp_path / (model + ".blend"))
        assert "FINISHED" in bpy.ops.wm.save_as_mainfile(filepath=path, copy=True)
        paths.append(path)

    def reopen(path):
        assert "FINISHED" in bpy.ops.wm.open_mainfile(filepath=path, load_ui=False)
        rig = bpy.data.objects["Robot"]
        solver = manager.get_solver(rig)
        assert solver.pyroki(rig, build=False) is None
        assert solver.solve(rig).backend == "PyRoki"
        return solver.pyroki(rig)

    first = reopen(paths[0])
    kernel = first._solver(avoid_singularities=True)[0]
    traced = kernel._cache_size()
    same = reopen(paths[0])
    assert same is not first
    assert same._solver(avoid_singularities=True)[0] is kernel
    assert kernel._cache_size() == traced
    wide = reopen(paths[1])
    assert first.robot.joints.upper_limits[-1] == pytest.approx(3.14)
    assert wide.robot.joints.upper_limits[-1] == pytest.approx(6.1087)


def test_invalidating_every_solver_drops_the_shared_kernels(
    addon, fixture_dir, clean_scene, manager, backend
):
    first = _arm6_with_ik(fixture_dir, manager)
    (kernel, _) = first._solver(avoid_singularities=True)

    manager.invalidate()
    second = _arm6_with_ik(fixture_dir, manager)
    assert second._solver(avoid_singularities=True)[0] is not kernel
    assert second.robot.joint_var_cls is not first.robot.joint_var_cls
