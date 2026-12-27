"""The Flange bone, between the last joint and the Tool bone (#162). Run via ``dev.py test``.

flange6 has a ``tool0`` on the last link's face; arm6 has none. The claims:

* an import puts a Flange bone on ``tool0``, Z out of the face, on the last
  joint, and the Tool bone on the Flange; without a ``tool0``, on the last link's
  frame, the Tool's offset from it as before;
* an offset of zero puts the Tool exactly on the Flange, through Set TCP and
  Edit Tool alike, and the panel says the offset is from it;
* it is not a joint: not in the joints, the IK chain or a waypoint, and IK
  through it solves as it does without it;
* an axis on the tool mounts on it, and coming off puts the Tool back on it;
* it is drawn as a disc, fixed, shown and hidden with the Tool, and has a row in
  the Bones list.
"""

from __future__ import annotations

import importlib
import math

import numpy as np
import pytest

from ..conftest import requires_bpy

pytestmark = requires_bpy

#: tool0 from the last link, as flange6 defines it.
TOOL0_XYZ, TOOL0_RPY = (0.0, 0.0, -0.0285), (math.pi, 0.0, math.pi)


@pytest.fixture
def builder(addon):
    return importlib.import_module(f"{addon.__name__}.rig.builder")


@pytest.fixture
def kinematics(addon):
    return importlib.import_module(f"{addon.__name__}.rig.kinematics")


@pytest.fixture
def manager(addon):
    return importlib.import_module(f"{addon.__name__}.solver.manager")


@pytest.fixture(autouse=True)
def _free_compiled_solvers(addon, manager):
    yield
    manager.invalidate()


def _np4(matrix) -> np.ndarray:
    return np.array([[matrix[r][c] for c in range(4)] for r in range(4)])


def _import(fixture_dir, builder, name: str):
    import bpy

    existing = {o.name for o in bpy.data.objects}
    assert "FINISHED" in bpy.ops.kinema.build_robot(
        filepath=str(fixture_dir / name), enforce_limits=True
    )
    rig = next(o for o in bpy.data.objects if builder.is_kinema_rig(o) and o.name not in existing)
    for other in bpy.context.view_layer.objects:
        other.select_set(False)
    rig.select_set(True)
    bpy.context.view_layer.objects.active = rig
    return rig


@pytest.fixture
def flange6(addon, fixture_dir, clean_scene, builder):
    return _import(fixture_dir, builder, "flange6.urdf")


def _frame(builder, rig, bone: str) -> np.ndarray:
    """``bone``'s frame at rest, as a tool frame: Z along the bone, in armature space."""
    return _np4(rig.data.bones[bone].matrix_local @ builder.BONE_TO_TOOL)


def _link(builder, rig, bone="joint6") -> np.ndarray:
    return _np4(builder.link_frame_of(rig.data.bones[bone]))


class TestTheImport:
    def test_the_flange_is_on_tool0_and_carries_the_tool(self, flange6, builder, kinematics):
        bones = flange6.data.bones
        assert builder.is_flange(flange6.data.bones[builder.FLANGE_BONE])
        flange = bones[builder.FLANGE_BONE]
        assert flange.parent.name == "joint6"
        assert bones[builder.TCP_BONE].parent.name == builder.FLANGE_BONE
        assert flange6.kinema_tcp_parent == builder.FLANGE_BONE
        assert flange[builder.PROP_MOUNT_LINK] == "tool0"
        np.testing.assert_allclose(
            np.linalg.inv(_link(builder, flange6)) @ _frame(builder, flange6, "Flange"),
            kinematics.make_transform(TOOL0_XYZ, TOOL0_RPY), atol=1e-6,
        )
        # The Tool sits on it, its offset zero, as on tool0 before.
        np.testing.assert_allclose(
            _frame(builder, flange6, builder.TCP_BONE), _frame(builder, flange6, "Flange"),
            atol=1e-6,
        )
        assert tuple(flange6.kinema_tcp_offset) == pytest.approx((0.0, 0.0, 0.0), abs=1e-6)
        assert flange6[builder.PROP_TCP_LINK] == "tool0"

    def test_without_a_tool0_it_is_on_the_last_link(
        self, addon, fixture_dir, clean_scene, builder
    ):
        """arm6's tool is a plain fixed link past the last joint: the Flange is on
        that joint's link frame, and the Tool's offset from it is the one seeded
        from that link before."""
        arm6 = _import(fixture_dir, builder, "arm6.urdf")
        flange = arm6.data.bones[builder.FLANGE_BONE]
        assert flange.parent.name == "joint6"
        assert flange[builder.PROP_MOUNT_LINK] == "wrist_3"
        np.testing.assert_allclose(
            _frame(builder, arm6, "Flange"), _link(builder, arm6), atol=1e-6
        )
        assert arm6.data.bones[builder.TCP_BONE].parent.name == builder.FLANGE_BONE
        assert tuple(arm6.kinema_tcp_offset) == pytest.approx((0.05, 0.0, 0.0), abs=1e-6)

    def test_without_a_tool_bone_it_is_there_for_one_added_later(
        self, addon, fixture_dir, clean_scene, builder
    ):
        """Create Tool Bone off: the Flange marks the robot all the same, the panel's
        parent field is on it, and Update Tool puts a new tool bone there."""
        import bpy

        assert "FINISHED" in bpy.ops.kinema.build_robot(
            filepath=str(fixture_dir / "flange6.urdf"), create_tcp=False
        )
        rig = next(o for o in bpy.data.objects if builder.is_kinema_rig(o))
        bpy.context.view_layer.objects.active = rig
        assert builder.TCP_BONE not in rig.data.bones, "precondition: no tool bone"
        assert rig.data.bones[builder.FLANGE_BONE].parent.name == "joint6"
        assert rig.kinema_tcp_parent == builder.FLANGE_BONE
        assert "FINISHED" in bpy.ops.kinema.set_tcp(bone=rig.kinema_tcp_parent)
        assert rig.data.bones[builder.TCP_BONE].parent.name == builder.FLANGE_BONE
        np.testing.assert_allclose(
            _frame(builder, rig, builder.TCP_BONE), _frame(builder, rig, "Flange"), atol=1e-6
        )

    def test_it_is_a_fixed_disc_with_the_tool(self, flange6, builder):
        pose_bone = flange6.pose.bones[builder.FLANGE_BONE]
        assert pose_bone.custom_shape is not None
        assert pose_bone.custom_shape.name.endswith("-flange")
        assert all(pose_bone.lock_location) and all(pose_bone.lock_rotation)
        assert pose_bone.lock_rotation_w and all(pose_bone.lock_scale)
        tool = builder.tool_collection(flange6.data)
        assert [c.name for c in pose_bone.bone.collections] == [tool.name]


class TestAZeroOffset:
    def test_set_tcp_puts_the_tool_on_the_flange(self, addon, fixture_dir, clean_scene, builder):
        """arm6, whose Tool starts 50 mm off the Flange: zeroed, it is on it."""
        import bpy

        arm6 = _import(fixture_dir, builder, "arm6.urdf")
        arm6.kinema_tcp_offset, arm6.kinema_tcp_rpy = (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)
        assert "FINISHED" in bpy.ops.kinema.set_tcp(bone=builder.FLANGE_BONE)
        np.testing.assert_allclose(
            _frame(builder, arm6, builder.TCP_BONE), _frame(builder, arm6, "Flange"),
            atol=1e-6,
        )
        assert arm6.data.bones[builder.TCP_BONE].parent.name == builder.FLANGE_BONE
        assert arm6[builder.PROP_TCP_LINK] == "wrist_3"

    def test_edit_tool_reads_the_cursor_from_the_flange(self, flange6, builder):
        """On a posed robot: the cursor a known amount off the Flange reads back as it."""
        import bpy
        from mathutils import Matrix

        for name, value in {"joint2": -0.5, "joint3": 0.9, "joint6": 0.7}.items():
            flange6.pose.bones[name].rotation_euler[1] = value
        bpy.context.view_layer.update()
        posed = flange6.pose.bones[builder.FLANGE_BONE].matrix @ builder.BONE_TO_TOOL
        bpy.context.scene.cursor.matrix = (
            flange6.matrix_world @ posed @ Matrix.Translation((0.0, 0.02, 0.12))
        )
        assert "FINISHED" in bpy.ops.kinema.edit_tcp(
            parent=builder.FLANGE_BONE, source="CURSOR", use_rotation=True,
        )
        assert tuple(flange6.kinema_tcp_offset) == pytest.approx((0.0, 0.02, 0.12), abs=1e-6)
        assert tuple(flange6.kinema_tcp_rpy) == pytest.approx((0.0, 0.0, 0.0), abs=1e-6)
        assert flange6.data.bones[builder.TCP_BONE].parent.name == builder.FLANGE_BONE

    def test_the_panel_offers_it_and_says_what_zero_is(self, addon, flange6, builder):
        panel = importlib.import_module(f"{addon.__name__}.ui.panel")
        assert panel._offset_zero(flange6) == "From the Flange (tool0)"
        bones = flange6.data.bones
        assert builder.carries_tool(bones[builder.FLANGE_BONE])
        assert builder.carries_tool(bones["joint6"])
        assert not builder.carries_tool(bones[builder.ROOT_BONE])
        assert not builder.carries_tool(bones[builder.TCP_BONE])

    def test_the_bones_list_has_a_row_for_it(self, addon, flange6, builder):
        """So tool geometry can be hung off it."""
        from types import SimpleNamespace

        panel = importlib.import_module(f"{addon.__name__}.ui.panel")
        shown = SimpleNamespace(bitflag_filter_item=1 << 30, filter_name="")
        flags, _ = panel.KINEMA_UL_bones.filter_items(shown, None, flange6.pose, "bones")
        rows = [b.name for b, flag in zip(flange6.pose.bones, flags, strict=True) if flag]
        assert builder.FLANGE_BONE in rows


class TestNotAJoint:
    def test_it_is_in_no_joint_list_and_no_chain(self, flange6, builder, manager, addon):
        import bpy

        panel = importlib.import_module(f"{addon.__name__}.ui.panel")
        names = [b.name for b in builder.joint_bones(flange6)]
        assert names == [f"joint{i}" for i in range(1, 7)]
        assert panel.tip_index_of(flange6, flange6.pose.bones[builder.FLANGE_BONE]) is None
        bpy.ops.kinema.add_ik()
        solver = manager.get_solver(flange6)
        assert solver.chain.dof == 6
        assert solver.link_target[0] == "wrist_3"
        assert "FINISHED" in bpy.ops.kinema.add_waypoint()
        assert flange6.kinema_waypoints[0].dof == 6

    def test_ik_through_it_solves_as_without_it(
        self, addon, fixture_dir, clean_scene, builder, manager
    ):
        """The Tool on the Flange, and the same Tool on joint6 with no Flange in
        between: the same goal, the same joints."""
        import bpy
        from mathutils import Matrix

        with_flange = _import(fixture_dir, builder, "flange6.urdf")
        without = _import(fixture_dir, builder, "flange6.urdf")
        without.kinema_tcp_offset, without.kinema_tcp_rpy = (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)
        bpy.context.view_layer.objects.active = without
        assert "FINISHED" in bpy.ops.kinema.set_tcp(bone="joint6")
        bpy.ops.object.mode_set(mode="EDIT")
        without.data.edit_bones.remove(without.data.edit_bones[builder.FLANGE_BONE])
        bpy.ops.object.mode_set(mode="OBJECT")
        assert not any(map(builder.is_flange, without.data.bones)), "precondition: no Flange"
        np.testing.assert_allclose(
            _frame(builder, without, builder.TCP_BONE),
            _frame(builder, with_flange, builder.TCP_BONE), atol=1e-6,
        )

        answers = []
        for rig in (with_flange, without):
            rig.kinema_solver_mode = "NUMPY"
            for name, value in {"joint2": -0.6, "joint3": 1.0, "joint5": 0.4}.items():
                rig.pose.bones[name].rotation_euler[1] = value
            bpy.context.view_layer.objects.active = rig
            bpy.ops.kinema.add_ik()
            ik = rig.pose.bones[rig[builder.PROP_IK_BONE]]
            goal = _np4(ik.matrix)
            goal[:3, 3] += (0.03, -0.02, 0.02)
            ik.matrix = Matrix(goal.tolist())
            bpy.context.view_layer.update()
            manager.get_solver(rig).solve(rig, "NUMPY")
            answers.append([pb.rotation_euler[1] for pb in builder.joint_bones(rig)])
        np.testing.assert_allclose(answers[0], answers[1], atol=1e-6)
        assert not np.allclose(answers[0], [0.0, -0.6, 1.0, 0.0, 0.4, 0.0], atol=1e-3), (
            "precondition: the goal moved the robot"
        )


class TestAnAxisOnTheTool:
    def test_it_mounts_on_the_flange_and_comes_off_onto_it(self, addon, flange6, builder):
        axes = importlib.import_module(f"{addon.__name__}.ops.external_axes")
        spec = importlib.import_module(f"{addon.__name__}.rig.external_axes")
        before = _frame(builder, flange6, builder.TCP_BONE)
        axes.add_axis(flange6, spec.AxisSpec(
            "spindle", mount="AFTER", kind="ROTARY", direction="Z", continuous=True,
            offset_location=(0.0, 0.0, 0.05),
        ))
        bones = flange6.data.bones
        assert bones["spindle"].parent.name == builder.FLANGE_BONE
        assert bones[builder.TCP_BONE].parent.name == "spindle"
        axes.remove_axis(flange6, "spindle")
        assert bones[builder.TCP_BONE].parent.name == builder.FLANGE_BONE
        np.testing.assert_allclose(_frame(builder, flange6, builder.TCP_BONE), before, atol=1e-6)
