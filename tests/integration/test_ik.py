"""IK operators, live solving and baking. Run via ``dev.py test``."""

from __future__ import annotations

import dataclasses
import importlib

import numpy as np
import pytest

from ..conftest import requires_bpy

pytestmark = requires_bpy


@pytest.fixture
def builder(addon):
    return importlib.import_module(f"{addon.__name__}.rig.builder")


@pytest.fixture
def handlers(addon):
    return importlib.import_module(f"{addon.__name__}.handlers")


@pytest.fixture
def manager(addon):
    return importlib.import_module(f"{addon.__name__}.solver.manager")


@pytest.fixture
def rig(addon, builder, fixture_dir, clean_scene):
    """A 6-DoF rig imported through the real operator, posed off its rest pose.

    Six joints are the minimum for an arbitrary position *and* orientation, so
    a full pose goal is actually achievable here -- on the 3-DoF arm3 fixture
    the solver can only ever trade position against orientation.
    """
    import bpy

    bpy.ops.kinema.import_urdf(filepath=str(fixture_dir / "arm6.urdf"))
    armature = next(o for o in bpy.data.objects if builder.is_kinema_rig(o))
    bpy.context.view_layer.objects.active = armature
    # Fold the arm off its rest pose: it starts stretched out at full reach,
    # where almost any target is unreachable, and "did adding IK disturb the
    # pose?" is only meaningful if there is a pose to disturb.
    armature.pose.bones["joint2"].rotation_euler[1] = -0.8
    armature.pose.bones["joint3"].rotation_euler[1] = 1.2
    armature.pose.bones["joint5"].rotation_euler[1] = 0.5
    bpy.context.view_layer.update()
    return armature


def _np4(matrix) -> np.ndarray:
    return np.array([[matrix[r][c] for c in range(4)] for r in range(4)])


def _tcp(rig, builder) -> np.ndarray:
    return _np4(rig.pose.bones[builder.TCP_BONE].matrix)


class TestAddIkTarget:
    def test_creates_a_control_bone(self, rig, builder):
        import bpy

        assert bpy.ops.kinema.add_ik() == {"FINISHED"}
        ik_name = rig.get(builder.PROP_IK_BONE)
        assert ik_name and ik_name in rig.pose.bones
        assert rig.kinema_ik_enabled

    def test_does_not_disturb_the_current_pose(self, rig, builder):
        """Regression: a new bone starts at its *rest* position, so enabling the
        solver before snapping the goal onto the tool dragged the whole arm back
        to the URDF rest pose and destroyed whatever the user had posed."""
        import bpy

        before = _tcp(rig, builder)
        bpy.ops.kinema.add_ik()
        bpy.context.view_layer.update()
        assert np.allclose(_tcp(rig, builder), before, atol=1e-6)

    def test_control_is_not_parented_into_the_chain(self, rig, builder):
        """An IK goal that moved with the arm it drives would chase its own tail."""
        import bpy

        bpy.ops.kinema.add_ik()
        ik_bone = rig.data.bones[rig.get(builder.PROP_IK_BONE)]
        assert ik_bone.parent is None or ik_bone.parent.name == builder.ROOT_BONE

    def test_control_lands_in_the_ik_collection(self, rig, builder):
        import bpy

        bpy.ops.kinema.add_ik()
        ik_name = rig.get(builder.PROP_IK_BONE)
        collections = [c.name for c in rig.data.bones[ik_name].collections]
        assert builder.COLLECTION_IK in collections


class TestLiveSolving:
    def test_moving_the_target_moves_the_tool(self, rig, builder, handlers):
        import bpy
        from mathutils import Vector

        bpy.ops.kinema.add_ik()
        ik_name = rig.get(builder.PROP_IK_BONE)

        matrix = rig.pose.bones[ik_name].matrix.copy()
        matrix.translation += Vector((0.0, 0.0, -0.08))
        rig.pose.bones[ik_name].matrix = matrix
        bpy.context.view_layer.update()
        handlers.solve_rig(rig, force=True)
        bpy.context.view_layer.update()

        goal = _np4(rig.pose.bones[ik_name].matrix)[:3, 3]
        reached = _tcp(rig, builder)[:3, 3]
        assert np.linalg.norm(goal - reached) < 5e-3

    @pytest.mark.parametrize("tip", ["Tool", "bend3"])
    def test_a_short_chain_follows_a_reachable_pose(
        self, addon, builder, fixture_dir, clean_scene, manager, handlers, tip
    ):
        """A three-joint leg and a four-joint finger on the same rig (#268)."""
        import bpy

        assert "FINISHED" in bpy.ops.kinema.build_robot(filepath=str(fixture_dir / "limbs.urdf"))
        arm = bpy.context.view_layer.objects.active
        bones = arm.pose.bones
        start = {
            "hip_roll": 0.47, "hip_pitch": 0.19, "knee": -1.29,
            "spread": 0.05, "bend1": 0.4, "bend2": 0.35, "bend3": 0.2,
        }
        for name, value in start.items():
            bones[name].rotation_euler.y = value
        # Get the entire target pose from FK. Translating a foot with its
        # orientation fixed can ask for a pose its three joints cannot reach.
        joint = "hip_roll" if tip == "Tool" else "spread"
        bones[joint].rotation_euler.y += np.deg2rad(1.0)
        bpy.context.view_layer.update()
        goal = bones[tip].matrix.copy()
        bones[joint].rotation_euler.y = start[joint]
        bpy.context.view_layer.update()
        assert (goal.translation - bones[tip].matrix.translation).length > 0.0008

        arm.kinema_solver_mode = "PYROKI"
        assert "FINISHED" in bpy.ops.kinema.add_ik()
        if tip != "Tool":
            names = [b.name for b in builder.joint_bones(arm)]
            assert "FINISHED" in bpy.ops.kinema.set_ik_tip(index=names.index(tip))
        target = bones[arm[builder.PROP_IK_BONE]]
        target.matrix = goal
        bpy.context.view_layer.update()
        handlers.solve_rig(arm, force=True, live=True)
        bpy.context.view_layer.update()
        solver = manager.get_solver(arm)
        assert solver.last_result.backend == "PyRoki", solver.pyroki_error
        assert solver.last_result.converged, solver.last_result
        np.testing.assert_allclose(_np4(bones[tip].matrix), _np4(goal), atol=1e-4)
        for name in start.keys() - set(solver.chain.bone_names):
            assert bones[name].rotation_euler.y == pytest.approx(start[name], abs=1e-6)

        quick_bar = importlib.import_module(f"{addon.__name__}.ui.quick_bar")
        assert quick_bar.status(bpy.context, arm)[1] == "CHECKMARK"
        # Find Solutions must use the same kernel that Live IK warmed up.
        backend = solver.pyroki(arm)
        assert manager.find_solutions(arm, solver, seeds=3)
        assert solver.pyroki_error is None
        assert set(backend._compiled) == {(False, False)}

        if tip == "Tool":
            # A pure sideways shift would also require the hip to turn.
            moved = goal.copy()
            moved.translation.y += 0.04
            target.matrix = moved
            bpy.context.view_layer.update()
            handlers.solve_rig(arm, force=True, live=True)
            bpy.context.view_layer.update()
            assert not solver.last_result.converged
            assert quick_bar.status(bpy.context, arm)[1] == "ERROR"

    def test_idle_updates_do_not_drift_or_loop(self, rig, builder, handlers):
        """The re-entrancy guard plus the cached target must make this a no-op."""
        import bpy

        bpy.ops.kinema.add_ik()
        before = _tcp(rig, builder)
        for _ in range(5):
            bpy.context.view_layer.update()
        assert np.allclose(_tcp(rig, builder), before, atol=1e-9)

    def test_solver_mode_off_stops_solving(self, rig, builder, handlers):
        import bpy
        from mathutils import Vector

        bpy.ops.kinema.add_ik()
        ik_name = rig.get(builder.PROP_IK_BONE)
        rig.kinema_solver_mode = "OFF"

        before = [b.rotation_euler[1] for b in builder.joint_bones(rig)]
        matrix = rig.pose.bones[ik_name].matrix.copy()
        matrix.translation += Vector((0.05, 0, 0))
        rig.pose.bones[ik_name].matrix = matrix
        bpy.context.view_layer.update()

        after = [b.rotation_euler[1] for b in builder.joint_bones(rig)]
        assert np.allclose(before, after)

    def test_numpy_backend_solves_too(self, rig, builder, handlers, manager):
        import bpy
        from mathutils import Vector

        bpy.ops.kinema.add_ik()
        ik_name = rig.get(builder.PROP_IK_BONE)
        rig.kinema_solver_mode = "NUMPY"

        matrix = rig.pose.bones[ik_name].matrix.copy()
        matrix.translation += Vector((0.0, 0.0, -0.05))
        rig.pose.bones[ik_name].matrix = matrix
        bpy.context.view_layer.update()
        handlers.solve_rig(rig, force=True)

        result = manager.get_solver(rig, ik_name).last_result
        assert result is not None
        assert result.backend == "NumPy"


    def test_pyroki_backend_is_used_by_default(self, rig, builder, handlers, manager):
        """Regression: loading the URDF with build_scene_graph=False left PyRoki
        unable to find the base link, so every rig silently fell back to NumPy
        while still reporting success."""
        import bpy

        bpy.ops.kinema.add_ik()
        ik_name = rig.get(builder.PROP_IK_BONE)
        solver = manager.get_solver(rig, ik_name)

        assert solver.avoid_singularities
        handlers.solve_rig(rig, force=True)
        assert solver.pyroki_error is None, (
            f"PyRoki unavailable for a local URDF rig: {solver.pyroki_error}"
        )
        assert solver.last_result.backend == "PyRoki"


def test_transient_pyroki_failure_only_affects_one_solve(rig, manager, monkeypatch):
    import bpy

    bpy.ops.kinema.add_ik()
    solver = manager.get_solver(rig)
    backend = solver.pyroki(rig)
    original = backend.solve
    calls = 0

    def flaky(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise RuntimeError("temporary failure")
        return original(*args, **kwargs)

    monkeypatch.setattr(backend, "solve", flaky)
    assert solver.solve(rig).backend == "NumPy"
    assert solver.pyroki_error == "temporary failure"
    assert solver.solve(rig).backend == "PyRoki"
    assert solver.pyroki_error is None


class TestAPosedRoot:
    """Root carries the whole robot, and the IK target with it. Posing it must not
    throw the tool off its target: the solvers work with Root at rest, so the goal
    they are given has Root's pose taken out."""

    ROOT_POSES = {
        "moved": ((0.0, 0.2, 0.0), (1.0, 0.0, 0.0, 0.0)),
        "tilted 30 about X": ((0.0, 0.0, 0.0), (0.9659258, 0.2588190, 0.0, 0.0)),
        "upside down about X": ((0.0, 0.0, 0.0), (0.0, 1.0, 0.0, 0.0)),
        "upside down about Y": ((0.1, 0.0, 0.3), (0.0, 0.0, 1.0, 0.0)),
    }

    def _miss_after_a_nudge(
        self, rig, builder, handlers, location, rotation, snap: bool = False
    ) -> float:
        """Pose Root, nudge the target, solve: how far the tool ends from it.

        ``snap`` first puts the target back on the tool, for a control that did not
        move with Root and would otherwise be left out of the arm's reach.
        """
        import bpy
        from mathutils import Matrix

        root = rig.pose.bones[builder.ROOT_BONE]
        ik = rig.pose.bones[rig[builder.PROP_IK_BONE]]
        with handlers.suspended():
            root.location = location
            root.rotation_quaternion = rotation
            bpy.context.view_layer.update()
            if snap:
                ik.matrix = rig.pose.bones[builder.TCP_BONE].matrix.copy()
                bpy.context.view_layer.update()
        goal = _np4(ik.matrix)
        goal[:3, 3] += (0.03, -0.02, 0.02)
        ik.matrix = Matrix(goal.tolist())
        bpy.context.view_layer.update()
        for _ in range(4):
            handlers.solve_rig(rig, force=True)
            bpy.context.view_layer.update()
        return float(np.linalg.norm(_tcp(rig, builder)[:3, 3] - _np4(ik.matrix)[:3, 3]))

    @pytest.mark.parametrize("pose", list(ROOT_POSES))
    def test_numpy_follows_the_target(self, rig, builder, handlers, pose):
        import bpy

        rig.kinema_solver_mode = "NUMPY"
        bpy.ops.kinema.add_ik()
        miss = self._miss_after_a_nudge(rig, builder, handlers, *self.ROOT_POSES[pose])
        assert miss < 1e-3, f"{miss * 1000:.1f} mm off with Root {pose}"

    def test_pyroki_follows_the_target_upside_down(self, rig, builder, handlers, manager):
        import bpy

        bpy.ops.kinema.add_ik()
        location, rotation = self.ROOT_POSES["upside down about Y"]
        miss = self._miss_after_a_nudge(rig, builder, handlers, location, rotation)
        solver = manager.get_solver(rig)
        assert solver.pyroki_error is None, solver.pyroki_error
        assert miss < 1e-3, f"{miss * 1000:.1f} mm off with Root upside down"

    @pytest.mark.parametrize("pose", ["moved", "upside down about Y"])
    def test_a_control_off_root_follows_too(self, rig, builder, handlers, pose):
        """Root's pose comes out whatever the control hangs from.

        The tool is shown under Root, so it stands at Root's pose times the chain.
        For it to land on the control's matrix -- armature space either way -- the
        chain has to reach that matrix with Root's pose taken out. The control's
        parent only decides whether it moves along when Root does.
        """
        import bpy

        rig.kinema_solver_mode = "NUMPY"
        bpy.ops.kinema.add_ik()
        ik_name = rig[builder.PROP_IK_BONE]
        bpy.ops.object.mode_set(mode="EDIT")
        rig.data.edit_bones[ik_name].parent = None
        bpy.ops.object.mode_set(mode="OBJECT")
        assert rig.data.bones[ik_name].parent is None

        miss = self._miss_after_a_nudge(
            rig, builder, handlers, *self.ROOT_POSES[pose], snap=True
        )
        assert miss < 1e-3, f"{miss * 1000:.1f} mm off with Root {pose}, control unparented"

    def test_a_robot_on_a_track_follows_with_root_upside_down(
        self, addon, rig, builder, handlers
    ):
        """The same with an external axis under the robot, the arm free to use it."""
        import bpy

        axes = importlib.import_module(f"{addon.__name__}.ops.external_axes")
        spec = importlib.import_module(f"{addon.__name__}.rig.external_axes")
        rig.kinema_solver_mode = "NUMPY"
        axes.add_axis(rig, spec.AxisSpec("track", lower=-1.5, upper=1.5, hold=False))
        bpy.ops.kinema.add_ik()
        miss = self._miss_after_a_nudge(
            rig, builder, handlers, *self.ROOT_POSES["upside down about Y"]
        )
        assert miss < 1e-3, f"{miss * 1000:.1f} mm off on a track with Root upside down"

    def test_the_warm_up_compiles_for_where_the_tool_stands(
        self, rig, builder, handlers, manager, monkeypatch
    ):
        """RigSolver.compile solves for the tool in the solvers' frame, Root at rest.

        Its result is thrown away, so a goal left in the posed frame would show only
        as a wasted solve from a bad start -- checked here against the chain's own
        forward kinematics, with nothing compiled.
        """
        import bpy
        from mathutils import Quaternion

        chain_mod = importlib.import_module(f"{manager.__package__}.chain")
        rig.kinema_solver_mode = "NUMPY"
        bpy.ops.kinema.add_ik()
        root = rig.pose.bones[builder.ROOT_BONE]
        with handlers.suspended():
            root.location = (0.1, 0.0, 0.3)
            root.rotation_quaternion = Quaternion((0.0, 1.0, 0.0), np.pi)
            bpy.context.view_layer.update()

        solver = manager.get_solver(rig)
        asked = []
        monkeypatch.setattr(solver, "pyroki", lambda _rig: object())
        monkeypatch.setattr(
            solver, "_solve_pyroki", lambda _s, seed, goal, **_: asked.append(goal) or seed
        )
        assert solver.compile(rig)
        q = chain_mod.read_configuration(rig, solver.chain)
        np.testing.assert_allclose(asked[0], solver.chain.forward(q), atol=1e-5)

    def test_root_at_rest_takes_nothing_out(self, rig, builder, manager):
        np.testing.assert_allclose(manager.root_pose(rig), np.eye(4), atol=1e-9)


class TestSolveBudget:
    @pytest.fixture
    def slow_drag(self, rig, builder, handlers, manager):
        """One depsgraph notification per movement, independent of viewport timing."""
        import bpy

        handlers.reset()
        _add_ik_uncompiled(rig)
        handlers.solve_rig(rig, force=True)
        bpy.context.view_layer.update()
        goal = rig.pose.bones[rig[builder.PROP_IK_BONE]]
        identity = manager.rig_identity(rig)

        def drag(distance=0.03):
            with handlers.suspended():
                matrix = goal.matrix.copy()
                matrix.translation.z -= distance
                goal.matrix = matrix
                bpy.context.view_layer.update()
            handlers._last_duration[identity] = 1.0
            handlers.on_depsgraph_update(bpy.context.scene)

        yield drag
        handlers.reset()

    def test_tool_reaches_the_last_skipped_target(
        self, slow_drag, rig, builder, handlers, manager, monkeypatch
    ):
        import bpy

        solver = manager.get_solver(rig)
        before = solver.solve_count
        # The background test runner has no event loop. Advance the timer by hand.
        now = 0.0
        monkeypatch.setattr(handlers, "monotonic", lambda: now)
        slow_drag()
        assert bpy.app.timers.is_registered(handlers._retry_skipped)
        now += handlers._DRAG_QUIET * 0.75
        slow_drag(0.01)
        now += handlers._DRAG_QUIET * 0.25
        assert handlers._retry_skipped() > 0, "still dragging"
        assert solver.solve_count == before

        rig.name = "Renamed during the wait"
        now += handlers._DRAG_QUIET
        with handlers.suspended():
            assert handlers._retry_skipped() > 0
        assert solver.solve_count == before
        assert handlers._retry_skipped() is None
        bpy.context.view_layer.update()
        goal = rig.pose.bones[rig[builder.PROP_IK_BONE]].matrix.translation
        tool = rig.pose.bones[builder.TCP_BONE].matrix.translation
        assert (goal - tool).length < 1e-3
        assert solver.solve_count == before + 1
        assert not handlers._pending, "the solver's own update queued another solve"

    def test_failed_retry_leaves_other_rigs_scheduled(
        self, slow_drag, rig, builder, handlers, manager, monkeypatch, caplog
    ):
        import bpy

        # A singular Root makes the first solve fail. One other rig is due
        # on that same tick, and a third is still being dragged.
        now = 0.0
        monkeypatch.setattr(handlers, "monotonic", lambda: now)
        slow_drag()
        ready, later = rig.copy(), rig.copy()
        with handlers.suspended():
            for other in (ready, later):
                bpy.context.scene.collection.objects.link(other)
            rig.pose.bones[builder.ROOT_BONE].scale = (0, 0, 0)
            bpy.context.view_layer.update()

        for robot in (ready, later):
            if robot == later:
                now += handlers._DRAG_QUIET / 2
            handlers._last_duration[manager.rig_identity(robot)] = 1.0
            assert not handlers.solve_rig(robot, live=True, budget=0.033)

        now = handlers._DRAG_QUIET
        assert handlers._retry_skipped() == pytest.approx(handlers._DRAG_QUIET / 2)
        assert rig.name in caplog.text and "LinAlgError" in caplog.text
        assert manager.get_solver(ready).solve_count == 1
        assert manager.get_solver(later).solve_count == 0
        now += handlers._DRAG_QUIET
        assert handlers._retry_skipped() is None
        assert manager.get_solver(ready).solve_count == manager.get_solver(later).solve_count == 1

    def test_continuous_drag_still_throttles(self, slow_drag, rig, handlers, manager):
        solver = manager.get_solver(rig)
        before = solver.solve_count
        for _ in range(2):
            for _ in range(handlers._MAX_SKIPS):
                slow_drag(0.003)
                assert solver.solve_count == before
            slow_drag(0.003)
            before += 1
            assert solver.solve_count == before
            assert handlers._retry_skipped() is None
            assert solver.solve_count == before

    @pytest.mark.parametrize("stop", ["off", "disabled", "removed", "reset", "frame", "return"])
    def test_no_late_write(self, slow_drag, rig, handlers, manager, monkeypatch, stop):
        import bpy

        solver = manager.get_solver(rig)
        before = solver.solve_count
        monkeypatch.setattr(handlers, "_DRAG_QUIET", 0.0)
        slow_drag()
        assert solver.solve_count == before
        if stop == "off":
            rig.kinema_solver_mode = "OFF"
        elif stop == "disabled":
            rig.kinema_ik_enabled = False
        elif stop == "removed":
            bpy.data.objects.remove(rig, do_unlink=True)
        elif stop == "reset":
            handlers.reset(rig)
        elif stop == "return":
            slow_drag(-0.03)
            assert not handlers._pending
        else:
            handlers.on_frame_change(bpy.context.scene)
            before += 1
        assert handlers._retry_skipped() is None
        assert solver.solve_count == before

    def test_first_solve_is_not_timed(self, rig, builder, handlers, manager):
        """Regression: the first PyRoki solve includes JAX's JIT compile -- tens
        of seconds. Recording that as the solve time convinced the budget check
        the rig was hopelessly slow and throttled every later update."""
        import bpy

        bpy.ops.kinema.add_ik()
        handlers.reset(rig)
        manager.invalidate(rig)

        handlers.solve_rig(rig, force=True)
        assert handlers.last_solve_ms(rig) is None, "first solve must not be timed"

        handlers.solve_rig(rig, force=True)
        assert handlers.last_solve_ms(rig) is not None

    def test_throttling_recovers_instead_of_latching(self, handlers):
        """A slow rig must still solve one update in every _MAX_SKIPS + 1."""
        handlers.reset()
        handlers._last_duration["slowbot"] = 10.0  # way over any budget
        skipped = sum(handlers._over_budget("slowbot", 0.033) for _ in range(20))
        assert skipped < 20, "throttling latched off permanently"
        assert skipped == 20 - (20 // (handlers._MAX_SKIPS + 1))
        handlers.reset()


class TestBake:
    def test_bake_writes_joint_keyframes(self, rig, builder, handlers):
        import bpy
        from mathutils import Vector

        bpy.ops.kinema.add_ik()
        ik_name = rig.get(builder.PROP_IK_BONE)
        scene = bpy.context.scene

        base = rig.pose.bones[ik_name].matrix.copy()
        for frame, offset in ((1, (0, 0, 0)), (10, (0.0, 0.0, -0.08))):
            scene.frame_set(frame)
            matrix = base.copy()
            matrix.translation += Vector(offset)
            rig.pose.bones[ik_name].matrix = matrix
            rig.pose.bones[ik_name].keyframe_insert("location", frame=frame)

        assert bpy.ops.kinema.bake_ik(frame_start=1, frame_end=10, step=1) == {"FINISHED"}

        action = rig.animation_data.action
        paths = {c.data_path for c in _all_fcurves(action)}
        assert any("joint1" in p for p in paths)
        assert not rig.kinema_ik_enabled, "live IK should be off after baking"

    def test_clearing_keeps_the_keys_outside_the_baked_range(self, rig, builder):
        """#74: joint6 keyed by hand at 1, 16, 30 and 40, then IK baked over
        frames 11-19 at Step 2. The keys at 1, 30 and 40 are someone else's
        animation and stay; the one at 16, between two baked frames, is in the
        range and goes."""
        import bpy
        from mathutils import Vector

        bpy.ops.kinema.add_ik()
        ik_name = rig.get(builder.PROP_IK_BONE)
        wrist = builder.joint_bones(rig)[-1]
        for frame, value in ((1, 0.2), (16, 0.7), (30, 0.5), (40, 1.0)):
            wrist.rotation_euler[1] = value
            wrist.keyframe_insert("rotation_euler", index=1, frame=frame)
        scene = bpy.context.scene
        goal = rig.pose.bones[ik_name]
        base = goal.matrix.copy()
        for frame, offset in ((11, (0, 0, 0)), (19, (0.0, 0.0, -0.08))):
            scene.frame_set(frame)
            matrix = base.copy()
            matrix.translation += Vector(offset)
            goal.matrix = matrix
            goal.keyframe_insert("location", frame=frame)

        assert bpy.ops.kinema.bake_ik(
            frame_start=11, frame_end=19, step=2, clear_existing=True
        ) == {"FINISHED"}

        path = wrist.path_from_id("rotation_euler")
        curve = next(
            c for c in _all_fcurves(rig.animation_data.action)
            if c.data_path == path and c.array_index == 1
        )
        keys = {round(p.co[0]): p.co[1] for p in curve.keyframe_points}
        assert sorted(keys) == [1, 11, 13, 15, 17, 19, 30, 40]
        for frame, value in ((1, 0.2), (30, 0.5), (40, 1.0)):
            assert keys[frame] == pytest.approx(value), f"frame {frame}"

    def _wrist_curve(self, builder, rig):
        wrist = builder.joint_bones(rig)[-1]
        path = wrist.path_from_id("rotation_euler")
        return next(
            c for c in _all_fcurves(rig.animation_data.action)
            if c.data_path == path and c.array_index == 1
        )

    def _key_wrist(self, builder, rig, keys):
        wrist = builder.joint_bones(rig)[-1]
        for frame, value in keys:
            wrist.rotation_euler[1] = value
            wrist.keyframe_insert("rotation_euler", index=1, frame=frame)

    @staticmethod
    def _state(curve) -> tuple:
        """Everything the refusal promises not to change about ``curve``."""
        return (
            [tuple(p.co) for p in curve.keyframe_points],
            [tuple(p.co) for p in curve.sampled_points],
            curve.mute, curve.lock, len(curve.modifiers),
        )

    @pytest.mark.parametrize(
        "spoil", ["muted", "with modifiers", "baked to samples", "locked", "in a locked group"]
    )
    def test_a_curve_the_bake_keeps_that_would_not_play_is_refused(
        self, rig, builder, spoil
    ):
        """joint6 keyed at 1 and 40, outside a bake of 11-19, so its curve is kept,
        and its settings with it. Muted, modified or sampled, the baked keys would
        not play as solved; locked, they wouldn't even be written, with nothing
        said. Refused, with nothing changed."""
        import bpy

        bpy.ops.kinema.add_ik()
        self._key_wrist(builder, rig, ((1, 0.2), (40, 1.0)))
        curve = self._wrist_curve(builder, rig)
        if spoil == "muted":
            curve.mute = True
        elif spoil == "with modifiers":
            curve.modifiers.new("NOISE")
        elif spoil == "baked to samples":
            curve.convert_to_samples(1, 40)
        elif spoil == "locked":
            curve.lock = True
        else:
            curve.group.lock = True
        before = self._state(curve)

        with pytest.raises(RuntimeError, match=f"'joint6' \\({spoil}\\)"):
            bpy.ops.kinema.bake_ik(frame_start=11, frame_end=19, step=1)
        assert self._state(self._wrist_curve(builder, rig)) == before

    def test_a_muted_curve_the_clear_removes_whole_is_baked(self, rig, builder):
        """Every key inside the range: the curve goes, settings and all, and the
        bake writes a fresh one."""
        import bpy

        bpy.ops.kinema.add_ik()
        self._key_wrist(builder, rig, ((12, 0.2), (18, 1.0)))
        self._wrist_curve(builder, rig).mute = True

        assert bpy.ops.kinema.bake_ik(frame_start=11, frame_end=19, step=1) == {"FINISHED"}
        curve = self._wrist_curve(builder, rig)
        assert not curve.mute
        assert sorted(round(p.co[0]) for p in curve.keyframe_points) == list(range(11, 20))

    def test_a_joint_with_no_curve_yet_in_a_locked_group_is_refused(self, rig, builder):
        """joint6's channel has no curve yet, but its location does, in the group
        named after the bone, locked. The bake's first key on the channel would go
        into that group, and be refused there without a word."""
        import bpy

        bpy.ops.kinema.add_ik()
        wrist = builder.joint_bones(rig)[-1]
        wrist.keyframe_insert("location", index=0, frame=1)
        sibling = next(
            c for c in _all_fcurves(rig.animation_data.action)
            if c.data_path == wrist.path_from_id("location")
        )
        assert sibling.group is not None and sibling.group.name == wrist.name
        sibling.group.lock = True

        with pytest.raises(RuntimeError, match="'joint6' \\(in a locked group\\)"):
            bpy.ops.kinema.bake_ik(frame_start=11, frame_end=19, step=1)

    @pytest.mark.parametrize("reverse", [False, True], ids=["forward", "reversed"])
    @pytest.mark.parametrize("keyed", ["either side", "inside only"])
    def test_live_ik_is_off_over_the_baked_frames_and_as_it_was_around_them(
        self, rig, builder, reverse, keyed
    ):
        """A tweaked strip, played forwards or backwards, with live IK keyed on
        either side of the bake, or only by a key inside it. Off on every baked
        scene frame, 111 to 119, and on at 110 and 120 as before: the switch
        steps from key to key, so an off key left first or last on its curve held
        beyond the range."""
        import bpy

        bpy.ops.kinema.add_ik()
        # The action spans frames 1-150 whatever the switch's keys.
        self._key_wrist(builder, rig, ((1, 0.0), (150, 0.0)))
        anim = rig.animation_data
        track = anim.nla_tracks.new()
        strip = track.strips.new("job", 101, anim.action)
        strip.use_reverse = reverse
        anim.action = None
        anim.nla_tracks.active = track
        track.select = strip.select = True
        anim.use_tweak_mode = True
        rig.kinema_ik_enabled = True
        # Keyed in tweak mode, at scene frames: Blender maps them into the strip.
        for frame in ((105, 125) if keyed == "either side" else (115,)):
            rig.keyframe_insert("kinema_ik_enabled", frame=frame)
        to_action = lambda f: anim.nla_tweak_strip_time_to_scene(float(f), invert=True)  # noqa: E731
        assert (to_action(111) > to_action(119)) == reverse, "precondition: its direction"

        assert bpy.ops.kinema.bake_ik(frame_start=111, frame_end=119, step=1) == {"FINISHED"}
        switch = next(
            c for c in _all_fcurves(rig.animation_data.action)
            if c.data_path == "kinema_ik_enabled"
        )
        played = {f: switch.evaluate(to_action(f)) for f in range(110, 121)}
        assert all(played[f] == pytest.approx(0.0) for f in range(111, 120)), played
        assert played[110] == pytest.approx(1.0) and played[120] == pytest.approx(1.0), played

    def test_switch_keys_on_subframes_outside_the_range_stay(self, rig, builder):
        """Live IK keyed on subframes 110.5 and 119.5, just outside a bake of
        111-119: they are the job's, not the bake's, and stay."""
        import bpy

        bpy.ops.kinema.add_ik()
        rig.kinema_ik_enabled = True
        for frame in (1, 110.5, 119.5, 150):
            rig.keyframe_insert("kinema_ik_enabled", frame=frame)

        assert bpy.ops.kinema.bake_ik(frame_start=111, frame_end=119, step=1) == {"FINISHED"}
        switch = next(
            c for c in _all_fcurves(rig.animation_data.action)
            if c.data_path == "kinema_ik_enabled"
        )
        frames = [p.co[0] for p in switch.keyframe_points]
        assert 110.5 in frames and 119.5 in frames, frames
        assert all(switch.evaluate(f) == pytest.approx(0.0) for f in range(111, 120))
        assert switch.evaluate(110) == pytest.approx(1.0)
        assert switch.evaluate(120) == pytest.approx(1.0)

    def test_a_joint_locked_on_the_bone_is_baked(self, rig, builder):
        """A pose bone's own channel lock stops the transform tools, not a key:
        keyframe_insert still writes, so the bake goes through."""
        import bpy

        bpy.ops.kinema.add_ik()
        wrist = builder.joint_bones(rig)[-1]
        wrist.lock_rotation[1] = True

        assert bpy.ops.kinema.bake_ik(frame_start=11, frame_end=19, step=1) == {"FINISHED"}
        curve = self._wrist_curve(builder, rig)
        assert sorted(round(p.co[0]) for p in curve.keyframe_points) == list(range(11, 20))

    def test_a_locked_curve_the_clear_removes_whole_is_baked(self, rig, builder):
        import bpy

        bpy.ops.kinema.add_ik()
        self._key_wrist(builder, rig, ((12, 0.2), (18, 1.0)))
        self._wrist_curve(builder, rig).lock = True

        assert bpy.ops.kinema.bake_ik(frame_start=11, frame_end=19, step=1) == {"FINISHED"}
        curve = self._wrist_curve(builder, rig)
        assert sorted(round(p.co[0]) for p in curve.keyframe_points) == list(range(11, 20))

    def test_in_tweak_mode_the_range_is_cleared_in_the_strips_time(self, rig, builder):
        """The action in an NLA strip 100 frames on, tweaked: its keys at action
        frames 16 and 116 play at scene frames 116 and 216. Baking scene frames
        111-119 at Step 2 clears the one at 116 and keeps the one at 216, as the
        keys it writes land at action frames 11-19."""
        import bpy

        bpy.ops.kinema.add_ik()
        self._key_wrist(builder, rig, ((16, 0.7), (116, 0.5)))
        # Live IK keyed on across the action, as a generated job keys it.
        rig.kinema_ik_enabled = True
        for frame in (1, 150):
            rig.keyframe_insert("kinema_ik_enabled", frame=frame)
        anim = rig.animation_data
        track = anim.nla_tracks.new()
        # The action starts at frame 1, the switch's first key: 100 frames on.
        strip = track.strips.new("job", 101, anim.action)
        anim.action = None
        anim.nla_tracks.active = track
        track.select = strip.select = True
        anim.use_tweak_mode = True
        assert anim.use_tweak_mode and anim.nla_tweak_strip_time_to_scene(16) == 116

        assert bpy.ops.kinema.bake_ik(
            frame_start=111, frame_end=119, step=2, clear_existing=True
        ) == {"FINISHED"}
        keys = {round(p.co[0]): p.co[1] for p in self._wrist_curve(builder, rig).keyframe_points}
        assert sorted(keys) == [11, 13, 15, 17, 19, 116]
        assert keys[116] == pytest.approx(0.5)
        # Live IK keyed off over the baked frames and back on after, in the
        # strip's time too: action frames 11 and 20, not 111 and 120.
        switch = next(
            c for c in _all_fcurves(rig.animation_data.action)
            if c.data_path == "kinema_ik_enabled"
        )
        keyed = {round(p.co[0]): p.co[1] for p in switch.keyframe_points}
        assert keyed.get(11) == pytest.approx(0.0), keyed
        assert keyed.get(20) == pytest.approx(1.0), keyed
        assert 111 not in keyed and 120 not in keyed

        # A range given end first is refused before anything changes: the
        # switch included, which keying off over it would rewrite.
        wrist_before = sorted(keys)
        switch_before = sorted(keyed.items())
        with pytest.raises(RuntimeError, match="End frame 111 is before start frame 119"):
            bpy.ops.kinema.bake_ik(frame_start=119, frame_end=111, step=1, clear_existing=True)
        after = sorted(round(p.co[0]) for p in self._wrist_curve(builder, rig).keyframe_points)
        assert after == wrist_before
        assert sorted((round(p.co[0]), p.co[1]) for p in switch.keyframe_points) == [
            (frame, pytest.approx(value)) for frame, value in switch_before
        ]

    def test_baked_animation_plays_without_the_solver(self, rig, builder):
        """The whole point: a delivered .blend must not need Kinema to animate."""
        import bpy
        from mathutils import Vector

        bpy.ops.kinema.add_ik()
        ik_name = rig.get(builder.PROP_IK_BONE)
        scene = bpy.context.scene

        base = rig.pose.bones[ik_name].matrix.copy()
        for frame, offset in ((1, (0, 0, 0)), (10, (0.0, 0.0, -0.08))):
            scene.frame_set(frame)
            matrix = base.copy()
            matrix.translation += Vector(offset)
            rig.pose.bones[ik_name].matrix = matrix
            rig.pose.bones[ik_name].keyframe_insert("location", frame=frame)
        bpy.ops.kinema.bake_ik(frame_start=1, frame_end=10, step=1)

        rig.kinema_solver_mode = "OFF"
        scene.frame_set(1)
        first = _tcp(rig, builder)[:3, 3].copy()
        scene.frame_set(10)
        last = _tcp(rig, builder)[:3, 3].copy()
        assert np.linalg.norm(last - first) > 1e-3, "baked keys did not move the tool"


def ik_module():
    import importlib

    from ..conftest import EXTENSION_ID

    return importlib.import_module(f"{EXTENSION_ID}.ops.ik")


def manager_of(rig):
    import importlib

    from ..conftest import EXTENSION_ID

    manager = importlib.import_module(f"{EXTENSION_ID}.solver.manager")
    return manager.get_solver(rig)


def _tip_curves(rig) -> list:
    """Every F-curve animating the rig's IK tip."""
    action = rig.animation_data.action if rig.animation_data else None
    if action is None:
        return []
    return [c for c in _all_fcurves(action) if c.data_path == "kinema_ik_tip"]


def _add_ik_uncompiled(rig) -> None:
    """Add an IK target without paying JAX's ~10 s JIT compile.

    ``add_ik`` warms the solver up in whichever backend the rig is set to, so a
    test that only cares which *chain* got built asks for NumPy and skips the
    compile entirely. Twenty of those add up to minutes of wall clock and a lot
    of resident memory, for a code path the test never inspects.
    """
    import bpy

    rig.kinema_solver_mode = "NUMPY"
    bpy.ops.kinema.add_ik()


class TestIkTip:
    """Aiming the solver at a bone other than the TCP, and keyframing which one."""

    def test_default_targets_the_tcp(self, rig, builder, manager):
        _add_ik_uncompiled(rig)
        solver = manager.get_solver(rig)

        assert rig.kinema_ik_tip == -1
        assert solver.tip_bone == builder.TCP_BONE
        assert solver.chain.dof == len(builder.joint_bones(rig))

    def test_a_mid_chain_tip_shortens_the_chain(self, rig, builder, manager):
        """The Panda case from the demos: cut the gripper joints out of the chain."""
        _add_ik_uncompiled(rig)
        full = manager.get_solver(rig).chain.dof

        rig.kinema_ik_tip = 2  # joint3
        solver = manager.get_solver(rig)

        assert solver.tip_bone == "joint3"
        assert solver.chain.dof == 3
        assert solver.chain.dof < full
        assert solver.chain.bone_names == ["joint1", "joint2", "joint3"]

    def test_the_new_tip_is_what_reaches_the_goal(self, rig, builder, handlers):
        """joint6, not the TCP, must be what lands on the goal.

        Deliberately the last joint rather than a mid-chain one: its chain is
        still the full six joints, so an arbitrary position *and* orientation
        is actually achievable and the tolerance can be tight. A shorter chain
        would trade position against orientation and prove nothing about which
        frame the solver aimed at.
        """
        import bpy
        from mathutils import Vector

        bpy.ops.kinema.add_ik()
        bpy.ops.kinema.set_ik_tip(index=5)  # joint6

        ik_name = rig.get(builder.PROP_IK_BONE)
        tcp_name = rig.get(builder.PROP_TCP_BONE)
        separation = np.linalg.norm(
            _np4(rig.pose.bones["joint6"].matrix)[:3, 3]
            - _np4(rig.pose.bones[tcp_name].matrix)[:3, 3]
        )
        assert separation > 1e-2, "tip and TCP coincide, so this proves nothing"

        matrix = rig.pose.bones[ik_name].matrix.copy()
        matrix.translation += Vector((0.0, 0.0, -0.05))
        rig.pose.bones[ik_name].matrix = matrix
        bpy.context.view_layer.update()
        handlers.solve_rig(rig, force=True)
        bpy.context.view_layer.update()

        goal = _np4(rig.pose.bones[ik_name].matrix)[:3, 3]
        assert np.linalg.norm(goal - _np4(rig.pose.bones["joint6"].matrix)[:3, 3]) < 5e-3
        assert np.linalg.norm(goal - _np4(rig.pose.bones[tcp_name].matrix)[:3, 3]) > 1e-2

    def test_a_short_chain_still_drives_its_own_tip(self, rig, builder, handlers):
        """A 4-DoF chain cannot hit a full pose goal, but it must still try.

        The claim here is only that the solver moved the *new* tip toward the
        goal rather than the TCP -- position and orientation are being traded
        off against each other, so no tight tolerance is meaningful.
        """
        import bpy
        from mathutils import Vector

        _add_ik_uncompiled(rig)
        bpy.ops.kinema.set_ik_tip(index=3)  # joint4
        # Off, so the only solve is the one this test asks for. Left on, the
        # depsgraph handler solves inside view_layer.update() and "before" is
        # measured after the fact -- the same trap tools/demo/README.md records.
        rig.kinema_ik_enabled = False

        ik_name = rig.get(builder.PROP_IK_BONE)
        tcp_name = rig.get(builder.PROP_TCP_BONE)
        matrix = rig.pose.bones[ik_name].matrix.copy()
        matrix.translation += Vector((0.0, 0.0, -0.05))
        rig.pose.bones[ik_name].matrix = matrix
        bpy.context.view_layer.update()

        def error(bone_name):
            goal = _np4(rig.pose.bones[ik_name].matrix)[:3, 3]
            return np.linalg.norm(goal - _np4(rig.pose.bones[bone_name].matrix)[:3, 3])

        before = error("joint4")
        handlers.solve_rig(rig, force=True)
        bpy.context.view_layer.update()

        # No absolute tolerance: four joints against a six-dimensional goal are
        # trading position off against orientation, so what "close enough"
        # means is a property of the residual weights, not of this feature.
        assert error("joint4") < before, "the solver did not move the tip toward the goal"
        assert error("joint4") < error(tcp_name), "the solver was still chasing the TCP"

    def test_out_of_range_falls_back_to_the_tcp(self, rig, builder, manager):
        """A rig rebuilt with fewer joints must not leave the solver aimed at nothing."""
        rig.kinema_ik_tip = 99
        assert manager.tip_bone(rig) == builder.TCP_BONE

    def test_the_tip_is_keyframable(self, rig, builder, manager):
        """The whole reason the tip is an index and not a bone name.

        Blender animates integers and does not animate strings, so this is what
        lets a shot hand the goal from the wrist to the elbow part-way through.
        """
        import bpy

        _add_ik_uncompiled(rig)
        scene = bpy.context.scene

        scene.frame_set(1)
        rig.kinema_ik_tip = -1
        rig.keyframe_insert(data_path="kinema_ik_tip", frame=1)
        scene.frame_set(10)
        rig.kinema_ik_tip = 2
        rig.keyframe_insert(data_path="kinema_ik_tip", frame=10)

        scene.frame_set(1)
        assert rig.kinema_ik_tip == -1
        assert manager.get_solver(rig).tip_bone == builder.TCP_BONE

        scene.frame_set(10)
        assert rig.kinema_ik_tip == 2
        assert manager.get_solver(rig).tip_bone == "joint3"

    def test_changing_the_tip_alone_re_solves(self, rig, builder, handlers, manager):
        """Regression: the handler skips when the goal matrix has not moved.

        Moving the tip leaves the goal exactly where it was, so comparing the
        matrix alone would call that "nothing happened" and go on driving the
        old chain.
        """
        _add_ik_uncompiled(rig)
        handlers.solve_rig(rig, force=True)

        rig.kinema_ik_tip = 2
        assert handlers.solve_rig(rig) is True, "a tip change did not re-solve"

    def test_set_ik_tip_snaps_the_control(self, rig, builder):
        """Switching the tip must not jerk the arm, same rule as snap_ik."""
        import bpy

        _add_ik_uncompiled(rig)
        ik_name = rig.get(builder.PROP_IK_BONE)

        assert bpy.ops.kinema.set_ik_tip(index=2) == {"FINISHED"}
        bpy.context.view_layer.update()

        goal = _np4(rig.pose.bones[ik_name].matrix)[:3, 3]
        tip = _np4(rig.pose.bones["joint3"].matrix)[:3, 3]
        assert np.linalg.norm(goal - tip) < 1e-6

    def test_set_ik_tip_snaps_with_live_ik_running(self, rig, builder):
        """Regression: the snapshot was taken after the handler had moved the arm.

        Writing kinema_ik_tip drops the cached goal, so the next depsgraph
        update solves the *new* chain against the *old* goal and swings the
        arm. Reading the tip's pose after that captured the disturbed pose and
        baked the jerk in -- the opposite of what this operator promises.
        """
        import bpy

        _add_ik_uncompiled(rig)
        assert rig.kinema_ik_enabled, "this test is only meaningful with live IK on"

        bpy.context.view_layer.update()
        before = _np4(rig.pose.bones["joint3"].matrix)[:3, 3].copy()

        assert bpy.ops.kinema.set_ik_tip(index=2) == {"FINISHED"}
        bpy.context.view_layer.update()

        ik_name = rig.get(builder.PROP_IK_BONE)
        goal = _np4(rig.pose.bones[ik_name].matrix)[:3, 3]
        assert np.linalg.norm(goal - before) < 1e-6, (
            "the control snapped to a pose the solver had already disturbed"
        )

    def test_keyed_tips_step_rather_than_ramp(self, rig, builder, manager):
        """Regression: an interpolated index is a chain nobody asked for.

        Keyed with the default Bezier interpolation, a hand-off from the TCP
        (-1) to joint3 (2) passes through 0 and 1 on the frames between, so the
        solver drives two other chains on the way -- and each unseen link pays
        its own JAX compile.
        """
        import bpy

        _add_ik_uncompiled(rig)
        scene = bpy.context.scene
        bpy.context.view_layer.objects.active = rig

        scene.frame_set(1)
        rig.kinema_ik_tip = -1
        assert bpy.ops.kinema.key_ik_tip() == {"FINISHED"}
        scene.frame_set(40)
        rig.kinema_ik_tip = 2
        assert bpy.ops.kinema.key_ik_tip() == {"FINISHED"}

        seen = set()
        for frame in range(1, 41):
            scene.frame_set(frame)
            seen.add(rig.kinema_ik_tip)

        assert seen == {-1, 2}, f"the tip ramped through intermediate chains: {sorted(seen)}"

    def test_keying_forces_constant_interpolation(self, rig):
        import bpy

        _add_ik_uncompiled(rig)
        bpy.context.view_layer.objects.active = rig
        assert bpy.ops.kinema.key_ik_tip() == {"FINISHED"}

        curves = _tip_curves(rig)
        assert curves, "no F-curve was created for the tip"
        assert all(
            point.interpolation == "CONSTANT"
            for curve in curves
            for point in curve.keyframe_points
        )

    def test_set_ik_tip_normalises_a_hand_keyed_curve(self, rig):
        """A key made with the decorator dot gets fixed the next time we touch it."""
        import bpy

        _add_ik_uncompiled(rig)
        bpy.context.view_layer.objects.active = rig

        bpy.context.scene.frame_set(1)
        rig.keyframe_insert(data_path="kinema_ik_tip", frame=1)
        curve = _tip_curves(rig)[0]
        for point in curve.keyframe_points:
            point.interpolation = "BEZIER"

        bpy.ops.kinema.set_ik_tip(index=2)
        assert all(p.interpolation == "CONSTANT" for p in curve.keyframe_points)

    def test_set_ik_tip_keys_a_change_on_an_animated_tip(self, rig):
        """Regression: on an animated tip, a plain write does not survive.

        The operator ends with a view_layer.update(), which re-evaluates the
        animation and puts the curve's value straight back -- so the radio
        button in the Bones list appeared to do nothing at all once the tip had
        been keyed even once. Changing the target on a keyed channel has to key
        it there.
        """
        import bpy

        _add_ik_uncompiled(rig)
        scene = bpy.context.scene
        bpy.context.view_layer.objects.active = rig

        scene.frame_set(1)
        bpy.ops.kinema.set_ik_tip(index=2)
        bpy.ops.kinema.key_ik_tip()

        scene.frame_set(6)
        assert bpy.ops.kinema.set_ik_tip(index=-1) == {"FINISHED"}
        assert rig.kinema_ik_tip == -1, "the animation reverted the change"

        # And it stuck, rather than merely surviving until the next evaluation.
        scene.frame_set(1)
        assert rig.kinema_ik_tip == 2
        scene.frame_set(6)
        assert rig.kinema_ik_tip == -1

    def test_set_ik_tip_does_not_start_animating_an_unkeyed_tip(self, rig):
        """Only a channel that is *already* animated gets keyed."""
        import bpy

        _add_ik_uncompiled(rig)
        bpy.context.view_layer.objects.active = rig

        bpy.ops.kinema.set_ik_tip(index=2)
        assert _tip_curves(rig) == [], "changing the tip created animation unasked"
        assert rig.kinema_ik_tip == 2

    def test_set_ik_tip_rejects_a_bone_outside_the_chain(self, rig):
        """An ERROR report from bpy.ops surfaces in Python as a RuntimeError."""
        import bpy

        _add_ik_uncompiled(rig)
        with pytest.raises(RuntimeError, match="not part of this rig's chain"):
            bpy.ops.kinema.set_ik_tip(index=99)
        assert rig.kinema_ik_tip == -1, "a rejected tip must not be written"


class TestSetTcpInvalidates:
    def test_moving_the_tcp_rebuilds_the_chain(self, rig, builder, manager):
        """Regression: set_tcp re-roots the chain but the bone keeps its name,
        so get_solver's staleness check saw nothing wrong and kept driving the
        old chain. The demos only escaped it by calling set_tcp before add_ik."""
        import bpy

        _add_ik_uncompiled(rig)
        before = manager.get_solver(rig).chain.dof

        bpy.context.view_layer.objects.active = rig
        bpy.ops.object.mode_set(mode="POSE")
        rig.data.bones.active = rig.data.bones["joint3"]
        bpy.ops.kinema.set_tcp()
        bpy.ops.object.mode_set(mode="OBJECT")

        after = manager.get_solver(rig).chain.dof
        assert after == 3
        assert after < before


class TestBakeWithAKeyedTip:
    """Baking has to follow the tip, not the chain that was live when it started."""

    def _bake_with_tip_handoff(self, rig, builder):
        """Key the tip from joint3 (frames 1-5) to the TCP (frames 6-10), then bake."""
        import bpy
        from mathutils import Vector

        _add_ik_uncompiled(rig)
        scene = bpy.context.scene
        bpy.context.view_layer.objects.active = rig
        ik_name = rig.get(builder.PROP_IK_BONE)

        scene.frame_set(1)
        # Through the operator, so the control snaps onto each new tip and the
        # goal stays something the live chain can actually be asked for.
        bpy.ops.kinema.set_ik_tip(index=2)  # joint3
        bpy.ops.kinema.key_ik_tip()
        rig.pose.bones[ik_name].keyframe_insert("location", frame=1)

        scene.frame_set(6)
        bpy.ops.kinema.set_ik_tip(index=-1)  # back to the TCP
        bpy.ops.kinema.key_ik_tip()
        matrix = rig.pose.bones[ik_name].matrix.copy()
        matrix.translation += Vector((0.0, 0.0, -0.04))
        rig.pose.bones[ik_name].matrix = matrix
        rig.pose.bones[ik_name].keyframe_insert("location", frame=6)

        # A third key, so the goal keeps moving through the TCP window too.
        # Without it the goal is constant after frame 6 and every joint holds
        # still there, which would make "did the chain change?" unfalsifiable.
        scene.frame_set(10)
        matrix = rig.pose.bones[ik_name].matrix.copy()
        matrix.translation += Vector((0.0, -0.05, -0.02))
        rig.pose.bones[ik_name].matrix = matrix
        rig.pose.bones[ik_name].keyframe_insert("location", frame=10)

        assert bpy.ops.kinema.bake_ik(frame_start=1, frame_end=10, step=1) == {"FINISHED"}
        return {c.data_path for c in _all_fcurves(rig.animation_data.action)}

    def test_bakes_the_union_of_every_chain_in_the_range(self, rig, builder):
        """Regression: the bake captured one solver and one joint list up front.

        With a keyed tip the chain changes mid-bake, so joints that only become
        active later were never keyed -- and the stale solver overwrote the
        frame-change handler's correct solve on the way past.
        """
        paths = self._bake_with_tip_handoff(rig, builder)

        # joint3's chain is joints 1-3; the TCP's is all six. Every one of them
        # has to come out of the bake with a curve.
        for name in ("joint1", "joint2", "joint3", "joint4", "joint5", "joint6"):
            assert any(f'"{name}"' in path for path in paths), f"{name} was never keyed"

    def test_joints_beyond_the_tip_are_not_driven(self, rig, builder):
        """While the tip is joint3, the solver owns joints 1-3 and nothing else.

        This is the signature of the bug: the stale solver held the TCP's
        six-joint chain, so it drove joint4-6 through the joint3 window too.
        Checked by playing the baked curves back with the solver off, which is
        what a delivered .blend does.
        """
        import bpy

        self._bake_with_tip_handoff(rig, builder)
        scene = bpy.context.scene
        rig.kinema_solver_mode = "OFF"
        rig.kinema_ik_enabled = False

        def spread(bone_name, frames):
            values = []
            for frame in frames:
                scene.frame_set(frame)
                values.append(rig.pose.bones[bone_name].rotation_euler[1])
            return max(values) - min(values)

        # Frames 1-5 are the joint3 window; 6-10 are the TCP's.
        assert spread("joint5", range(1, 6)) < 1e-6, "a joint beyond the tip was driven"
        assert spread("joint5", range(6, 11)) > 1e-4, (
            "joint5 never moves at all, so the check above proves nothing"
        )

    def test_a_static_tip_still_bakes_its_own_chain(self, rig, builder):
        """The scan is skipped when the tip is not animated; that path still works."""
        import bpy
        from mathutils import Vector

        _add_ik_uncompiled(rig)
        bpy.ops.kinema.set_ik_tip(index=2)  # joint3, never keyed
        ik_name = rig.get(builder.PROP_IK_BONE)
        scene = bpy.context.scene

        base = rig.pose.bones[ik_name].matrix.copy()
        for frame, offset in ((1, (0, 0, 0)), (10, (0.0, 0.0, -0.03))):
            scene.frame_set(frame)
            matrix = base.copy()
            matrix.translation += Vector(offset)
            rig.pose.bones[ik_name].matrix = matrix
            rig.pose.bones[ik_name].keyframe_insert("location", frame=frame)

        assert bpy.ops.kinema.bake_ik(frame_start=1, frame_end=10, step=1) == {"FINISHED"}
        paths = {c.data_path for c in _all_fcurves(rig.animation_data.action)}
        assert any('"joint3"' in path for path in paths)

    def test_the_union_ignores_the_frame_the_user_is_sitting_on(self, rig, builder):
        """Regression: the union was seeded from scene.frame_current.

        That frame need not be inside the bake range. Sitting on a frame whose
        tip is the TCP and baking a range that only ever targets joint3 pulled
        joints 4-6 into the union, cleared their existing curves, and wrote keys
        for joints never active in the range.
        """
        import bpy

        _add_ik_uncompiled(rig)
        scene = bpy.context.scene
        bpy.context.view_layer.objects.active = rig

        # joint3 for frames 1-10; the TCP only from frame 50 on.
        scene.frame_set(1)
        bpy.ops.kinema.set_ik_tip(index=2)
        bpy.ops.kinema.key_ik_tip()
        scene.frame_set(50)
        bpy.ops.kinema.set_ik_tip(index=-1)
        bpy.ops.kinema.key_ik_tip()

        # Park on frame 50, outside the range about to be baked.
        scene.frame_set(50)
        assert manager_of(rig).tip_bone == builder.TCP_BONE

        bones = ik_module().KINEMA_OT_bake_ik._bones_over_range(
            rig, scene, range(1, 11), rig.get(builder.PROP_IK_BONE)
        )
        assert bones == ["joint1", "joint2", "joint3"], (
            f"the current frame leaked into the union: {bones}"
        )

    def test_a_shared_action_does_not_cross_contaminate(self, rig, builder, fixture_dir):
        """One Action can hold several slots, one per rig.

        Matching on data path alone would find the *other* rig's tip curve --
        enough to auto-key this rig off someone else's animation and rewrite
        the other slot's interpolation.
        """
        import bpy

        _add_ik_uncompiled(rig)
        bpy.context.view_layer.objects.active = rig
        bpy.ops.kinema.set_ik_tip(index=2)
        bpy.ops.kinema.key_ik_tip()
        action = rig.animation_data.action
        if not hasattr(action, "layers"):
            pytest.skip("this Blender stores actions without slots")

        # A second rig sharing the very same action, in a slot of its own.
        bpy.ops.kinema.import_urdf(filepath=str(fixture_dir / "arm6.urdf"))
        other = next(
            o for o in bpy.data.objects if builder.is_kinema_rig(o) and o is not rig
        )
        other.animation_data_create()
        other.animation_data.action = action
        other.animation_data.action_slot = action.slots.new("OBJECT", "other")
        assert (
            other.animation_data.action_slot.handle
            != rig.animation_data.action_slot.handle
        ), "both rigs ended up in one slot, so this proves nothing"

        # The add-on's own lookup, not this file's helper: slot isolation is
        # exactly the thing under test.
        tip_curves = ik_module()._tip_curves
        assert tip_curves(other) == [], (
            "the other rig's slot picked up this rig's tip curve"
        )
        assert tip_curves(rig), "this rig lost sight of its own tip curve"

    def test_bake_restores_live_ik_it_turned_off(self, rig, builder):
        import bpy

        _add_ik_uncompiled(rig)
        assert rig.kinema_ik_enabled
        bpy.ops.kinema.bake_ik(
            frame_start=1, frame_end=3, step=1, disable_live_ik=False
        )
        assert rig.kinema_ik_enabled, "the bake left live IK switched off"


class TestSolverIdentity:
    """Blender reuses a deleted object's name for the next one to claim it."""

    def test_a_new_rig_reusing_the_name_gets_its_own_solver(
        self, addon, builder, manager, fixture_dir, clean_scene
    ):
        """Regression: the caches were keyed on the object name alone.

        Delete a rig and import another, and Blender hands the new object the
        old name -- which handed it the old robot's cached chain and, if the
        link name and joint count matched, its compiled JAX solver too.
        """
        import bpy

        bpy.ops.kinema.import_urdf(filepath=str(fixture_dir / "arm6.urdf"))
        first = next(o for o in bpy.data.objects if builder.is_kinema_rig(o))
        bpy.context.view_layer.objects.active = first
        _add_ik_uncompiled(first)
        name, first_identity = first.name, manager.rig_identity(first)
        first_solver = manager.get_solver(first)
        assert first_solver.chain.dof == 6

        for obj in list(bpy.data.objects):
            bpy.data.objects.remove(obj, do_unlink=True)

        # A different robot, set up under its *own* name first. Were solvers kept by
        # name, renaming it before add_ik would clear the dead rig's entry, and the
        # test would pass without the fix.
        bpy.ops.kinema.import_urdf(filepath=str(fixture_dir / "arm3.urdf"))
        second = next(o for o in bpy.data.objects if builder.is_kinema_rig(o))
        bpy.context.view_layer.objects.active = second
        assert second.name != name
        _add_ik_uncompiled(second)

        second.name = name  # now claims the dead rig's name
        assert manager._cache.get(first_identity) is first_solver, (
            "the stale entry was already gone, so this test proves nothing"
        )
        assert manager.rig_identity(second) != first_identity, (
            "session_uid was reused, so this test cannot detect the bug"
        )

        solver = manager.get_solver(second)
        assert solver.identity == manager.rig_identity(second)
        assert solver.chain.dof == 3, "inherited the deleted rig's six-joint chain"


class TestCompiledSolverOwnership:
    """The LRU limit only bounds memory if nothing else pins a kernel."""

    def test_a_rig_solver_holds_no_compiled_solver(self, rig, manager):
        """Regression: RigSolver kept its own _pyroki reference.

        _cache holds one RigSolver per rig name indefinitely, so a reference
        there kept a JAX kernel strongly reachable long after its LRU entry had
        been evicted -- and deleting a handful of differently named rigs left
        exactly as many kernels alive as before the limit existed.
        """
        _add_ik_uncompiled(rig)
        solver = manager.get_solver(rig)

        assert not hasattr(solver, "_pyroki"), (
            "RigSolver pins a compiled solver, so the cache limit bounds nothing"
        )
        assert "_pyroki" not in {f.name for f in dataclasses.fields(solver)}

    def test_the_cache_is_the_only_owner(self, rig, manager):
        """Nothing on the RigSolver may reference the compiled solver."""
        _add_ik_uncompiled(rig)
        rig.kinema_solver_mode = "PYROKI"
        solver = manager.get_solver(rig)
        compiled = solver.pyroki(rig)
        if compiled is None:
            pytest.skip(f"PyRoki unavailable here: {solver.pyroki_error}")

        # `is not`, not `not in`: one of these values is a NumPy array, and `in`
        # would compare elementwise and raise on the ambiguous truth value.
        assert all(value is not compiled for value in vars(solver).values()), (
            "the RigSolver pins the compiled solver, so eviction frees nothing"
        )
        manager.invalidate(rig)
        assert not any(key[0] == manager.rig_identity(rig) for key in manager._pyroki_cache)

    def test_the_limit_evicts_the_least_recently_used(self, manager):
        """Through the real put(), so it is the shipped policy under test."""
        manager.invalidate()
        limit = manager._PYROKI_CACHE_LIMIT
        try:
            for index in range(limit + 2):
                manager._pyroki_cache_put(
                    index, ("link", None), "solver", [0], ()
                )
            assert len(manager._pyroki_cache) == limit
            assert (0, "link") not in manager._pyroki_cache, "the oldest survived"
            assert (limit + 1, "link") in manager._pyroki_cache
        finally:
            manager.invalidate()


class TestHandlerSuspension:
    def test_suspended_stops_the_live_solve(self, rig, builder, handlers):
        """kinema_ik_enabled cannot do this job: it is animatable itself, so a
        curve on it puts live IK back on at every frame_set."""
        import bpy
        from mathutils import Vector

        _add_ik_uncompiled(rig)
        ik_name = rig.get(builder.PROP_IK_BONE)
        before = [b.rotation_euler[1] for b in builder.joint_bones(rig)]

        with handlers.suspended():
            matrix = rig.pose.bones[ik_name].matrix.copy()
            matrix.translation += Vector((0.0, 0.0, -0.05))
            rig.pose.bones[ik_name].matrix = matrix
            bpy.context.view_layer.update()
            after = [b.rotation_euler[1] for b in builder.joint_bones(rig)]

        assert np.allclose(before, after), "the handler solved while suspended"
        assert handlers._solving is False, "suspension leaked past the block"

        # ...and live IK works again: a fresh move of the target, not a bare
        # update(), because an unchanged depsgraph fires no handler at all.
        matrix = rig.pose.bones[ik_name].matrix.copy()
        matrix.translation += Vector((0.0, 0.0, -0.03))
        rig.pose.bones[ik_name].matrix = matrix
        bpy.context.view_layer.update()
        assert not np.allclose(
            before, [b.rotation_euler[1] for b in builder.joint_bones(rig)]
        ), "the handler stayed suspended after the block"

    def test_bake_survives_an_animated_live_ik_flag(self, rig, builder, handlers):
        """The property being keyed on must not reintroduce the double solve.

        Observed rather than inferred: the old behaviour also returned FINISHED,
        so the bake is instrumented to count handler solves. Any call at all
        during the bake means a frame_set got through to the handler.
        """
        import bpy

        _add_ik_uncompiled(rig)
        scene = bpy.context.scene
        bpy.context.view_layer.objects.active = rig
        rig.kinema_ik_enabled = True
        rig.keyframe_insert(data_path="kinema_ik_enabled", frame=1)

        calls = []
        original = handlers.solve_rig

        def counting(target, **kwargs):
            calls.append(target.name)
            return original(target, **kwargs)

        handlers.solve_rig = counting
        try:
            # Positive control: with the handlers live, a frame change does
            # reach solve_rig -- so an empty list below means suspension, not
            # broken instrumentation.
            scene.frame_set(3)
            assert calls, "the handler never fires, so this test cannot detect the bug"

            calls.clear()
            assert bpy.ops.kinema.bake_ik(
                frame_start=1, frame_end=5, step=1, disable_live_ik=False
            ) == {"FINISHED"}
            assert calls == [], f"the handler solved during the bake: {calls}"
        finally:
            handlers.solve_rig = original


class TestRemoveIk:
    def test_removes_the_bone_and_flags(self, rig, builder):
        import bpy

        bpy.ops.kinema.add_ik()
        ik_name = rig.get(builder.PROP_IK_BONE)
        assert bpy.ops.kinema.remove_ik() == {"FINISHED"}
        assert ik_name not in rig.data.bones
        assert not rig.kinema_ik_enabled


def _all_fcurves(action):
    legacy = getattr(action, "fcurves", None)
    if legacy is not None:
        return list(legacy)
    curves = []
    for layer in getattr(action, "layers", ()):
        for strip in getattr(layer, "strips", ()):
            for channelbag in getattr(strip, "channelbags", ()):
                curves.extend(channelbag.fcurves)
    return curves


def test_retry_build_after_temporary_failure(rig, manager, monkeypatch):
    import bpy

    rig.kinema_solver_mode = manager.MODE_NUMPY
    bpy.ops.kinema.add_ik()
    solver = manager.get_solver(rig)
    now = 10.0
    monkeypatch.setattr(manager, "monotonic", lambda: now)
    calls = []

    def build(robot):
        calls.append(robot)
        if len(calls) == 1:
            raise RuntimeError("offline")
        solver._chain_to_full = np.arange(solver.chain.dof)
        return object()

    monkeypatch.setattr(solver, "_build_pyroki", build)
    try:
        assert solver.pyroki(rig) is None
        assert solver.pyroki_error == "offline"
        assert solver.pyroki(rig) is None
        assert len(calls) == 1
        now += 10
        assert solver.pyroki(rig) is not None
        assert solver.pyroki_error is None
    finally:
        manager.invalidate(rig)


def test_clear_dense_bake_keys(addon, rig):
    ik = importlib.import_module(f"{addon.__name__}.ops.ik")
    rig.keyframe_insert("location", index=0, frame=0)
    curve = next(ik.own_fcurve_containers(rig))[0]
    points = curve.keyframe_points
    points.add(7999)
    points.foreach_set("co", np.repeat(np.arange(8000, dtype=np.float32), 2))
    curve.update()
    ik._remove_keys(points, 0, 7999)
    assert len(points) == 0
    for frame in (0.5, 1, 2, 2.5):
        points.insert(frame, frame)
    ik._remove_keys(points, 1, 2)
    curve.update()
    assert [point.co.x for point in points] == [0.5, 2.5]


def _following_pair(rig, builder):
    """Put the follower first in scene order. A workpiece rides the other tool."""
    import bpy
    from mathutils import Matrix, Vector

    assert bpy.ops.kinema.add_ik() == {"FINISHED"}
    leader = rig.copy()
    leader.data = rig.data.copy()
    bpy.context.scene.collection.objects.link(leader)
    leader.name = "Leader"
    rig.name = "Follower"
    target = leader.pose.bones[leader[builder.PROP_IK_BONE]]
    target.keyframe_insert("location", frame=1)
    matrix = target.matrix.copy()
    matrix.translation += Vector((0, 0, -0.08))
    target.matrix = matrix
    target.keyframe_insert("location", frame=21)

    def empty(name):
        obj = bpy.data.objects.new(name, None)
        bpy.context.scene.collection.objects.link(obj)
        return obj

    part = empty("Workpiece")
    mount = part.constraints.new("CHILD_OF")
    mount.target = leader
    mount.subtarget = builder.TCP_BONE
    mount.inverse_matrix = Matrix.Identity(4)
    grip = empty("Grip")
    grip.parent = part
    follow = rig.pose.bones[rig[builder.PROP_IK_BONE]].constraints.new("COPY_TRANSFORMS")
    follow.target = grip
    bpy.context.scene.frame_set(1)
    return leader, grip


class TestFollowing:
    def test_one_evaluation_per_frame(self, rig, builder):
        import bpy

        leader, grip = _following_pair(rig, builder)
        scene = bpy.context.scene
        for frames in (range(1, 22), (2, 20, 4, 17), (3, 3, 19, 19)):
            errors = []
            for frame in frames:
                scene.frame_set(frame)
                tool = rig.pose.bones[builder.TCP_BONE].matrix.translation
                errors.append((tool - grip.matrix_world.translation).length * 1000)
            print(f"Worst following error: {max(errors):.5f} mm")
            assert max(errors) < 0.005
        assert _tcp(leader, builder)[2, 3] < 0.19

    def test_independent_rigs_need_no_graph_refresh(self, rig, builder, handlers):
        from types import SimpleNamespace

        import bpy

        leader, grip = _following_pair(rig, builder)
        mount = grip.parent.constraints[0]
        mount.mute = True
        graph = SimpleNamespace(mode="VIEWPORT", update=pytest.fail)
        handlers.on_frame_change(bpy.context.scene, graph)
        # Reparent to a bone instead of constraining the workpiece.
        grip.parent.parent = leader
        grip.parent.parent_type = "BONE"
        grip.parent.parent_bone = builder.TCP_BONE
        batches, blocked = handlers.following.plan([rig, leader])
        assert not blocked and batches == [[leader], [rig]]

    def test_drag_through_a_second_follower(self, rig, builder, handlers, monkeypatch):
        import bpy

        leader, _ = _following_pair(rig, builder)
        last = rig.copy()
        bpy.context.scene.collection.objects.link(last)
        follow = last.pose.bones[last[builder.PROP_IK_BONE]].constraints[-1]
        follow.target = rig
        follow.subtarget = builder.TCP_BONE
        monkeypatch.setattr(handlers, "_budget_seconds", lambda: 10.0)
        bpy.context.view_layer.update()
        before = _tcp(last, builder)
        goal = leader.pose.bones[leader[builder.PROP_IK_BONE]]
        moved = goal.matrix.copy()
        moved.translation.z -= 0.06
        goal.matrix = moved
        bpy.context.view_layer.update()
        assert abs(before[2, 3] - _tcp(last, builder)[2, 3]) > 0.05
        np.testing.assert_allclose(_tcp(last, builder), _tcp(leader, builder), atol=1e-5)

    def test_bake_restores_the_leaders_pose(self, rig, builder):
        import bpy

        leader, grip = _following_pair(rig, builder)
        scene = bpy.context.scene
        scene.frame_set(9)
        before = _tcp(leader, builder)
        assert "FINISHED" in bpy.ops.kinema.bake_ik(frame_start=1, frame_end=21, step=1)
        assert scene.frame_current == 9
        np.testing.assert_allclose(_tcp(leader, builder), before, atol=1e-5)
        for frame in (2, 20, 4, 17):
            scene.frame_set(frame)
            assert not rig.kinema_ik_enabled
            np.testing.assert_allclose(_tcp(rig, builder), _np4(grip.matrix_world), atol=1e-5)

    def test_cycle_names_both_robots_before_baking(self, rig, builder, handlers):
        import bpy

        leader, _ = _following_pair(rig, builder)
        target = leader.pose.bones[leader[builder.PROP_IK_BONE]]
        back = target.constraints.new("COPY_TRANSFORMS")
        back.target = rig
        back.subtarget = builder.TCP_BONE
        back.influence = 0.0
        back.keyframe_insert("influence", frame=3)
        back.influence = 1.0
        back.keyframe_insert("influence", frame=4)
        scene = bpy.context.scene
        scene.frame_set(4)
        for obj in (rig, leader):
            reason = handlers.cycle_message(obj)
            assert rig.name in reason and leader.name in reason
        scene.frame_set(2)
        with pytest.raises(RuntimeError, match="IK cycle.*frame 4"):
            bpy.ops.kinema.bake_ik(frame_start=1, frame_end=10)
        assert scene.frame_current == 2
        assert not rig.animation_data or not rig.animation_data.action
        back.mute = True
        scene.frame_set(20)
        assert not handlers.cycle_message(rig)
        np.testing.assert_allclose(_tcp(rig, builder), _tcp(leader, builder), atol=1e-5)

    def test_render_uses_the_render_frame(self, rig, builder, tmp_path, monkeypatch):
        """Read the exact graph Blender hands a render engine, before viewport restore."""
        import bpy

        leader, _ = _following_pair(rig, builder)
        scene = bpy.context.scene
        scene.frame_set(21)
        expected = _tcp(leader, builder)
        scene.frame_set(1)
        scene.frame_set(1)  # Start the render with both tools at the opposite end.
        assert abs(_tcp(rig, builder)[2, 3] - expected[2, 3]) > 0.07
        rendered = []

        class InspectPose(bpy.types.RenderEngine):
            bl_idname = "KINEMA_TEST_POSE"
            bl_label = "Inspect pose"

            def render(self, depsgraph):
                rendered.append(_tcp(rig.evaluated_get(depsgraph), builder))
                self.end_result(self.begin_result(0, 0, 16, 16))

        bpy.ops.object.camera_add()
        monkeypatch.setattr(scene, "camera", bpy.context.object)
        old = scene.render.engine
        bpy.utils.register_class(InspectPose)
        try:
            scene.render.engine = InspectPose.bl_idname
            monkeypatch.setattr(scene.render, "filepath", str(tmp_path / "frame"))
            monkeypatch.setattr(scene.render, "resolution_x", 16)
            monkeypatch.setattr(scene.render, "resolution_y", 16)
            monkeypatch.setattr(scene, "frame_start", 21)
            monkeypatch.setattr(scene, "frame_end", 21)
            bpy.ops.render.render(animation=True)
        finally:
            scene.render.engine = old
            bpy.utils.unregister_class(InspectPose)
        assert rendered
        np.testing.assert_allclose(rendered[0], expected, atol=1e-5)
