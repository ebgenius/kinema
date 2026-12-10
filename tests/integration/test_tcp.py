"""Placing and reading the tool centre point. Run via ``dev.py test``."""

from __future__ import annotations

import importlib
import math

import numpy as np
import pytest

from ..conftest import requires_bpy

pytestmark = requires_bpy


@pytest.fixture
def builder(addon):
    return importlib.import_module(f"{addon.__name__}.rig.builder")


@pytest.fixture
def manager(addon):
    return importlib.import_module(f"{addon.__name__}.solver.manager")


@pytest.fixture
def handlers(addon):
    return importlib.import_module(f"{addon.__name__}.handlers")


@pytest.fixture
def rig(addon, builder, fixture_dir, clean_scene):
    """A 6-DoF rig straight from the importer, untouched and in Object mode.

    Deliberately not posed and nothing selected: that is the state issue #16
    was reported from, and the state the panel is first seen in.
    """
    import bpy

    bpy.ops.kinema.import_urdf(filepath=str(fixture_dir / "arm6.urdf"))
    armature = next(o for o in bpy.data.objects if builder.is_kinema_rig(o))
    bpy.context.view_layer.objects.active = armature
    return armature


def _flange(rig, builder):
    """The bone the TCP rides on a freshly imported rig: the Flange (#162), whose
    zero, ``tool_zero_frame``, is the last joint's link frame on arm6."""
    return rig.data.bones[builder.TCP_BONE].parent.name


def _tool_frame(rig, builder):
    """The TCP's rest tool frame, in armature space."""
    return rig.data.bones[builder.TCP_BONE].matrix_local @ builder.BONE_TO_TOOL


def _close(a, b, tol=1e-6):
    return all(abs(a[r][c] - b[r][c]) < tol for r in range(4) for c in range(4))


class TestIssue16:
    def test_no_bone_anywhere_reports_instead_of_raising(self, rig):
        """The crash: Bone has no `select` in Blender 5.x, and the fallback read it.

        Straight after import there is no active pose bone, so the operator went
        to a selection scan that raised AttributeError on the first bone. It
        must decline politely instead.
        """
        import bpy

        assert bpy.context.object.mode == "OBJECT"
        assert bpy.context.active_pose_bone is None
        rig.data.bones.active = None

        # Not pytest.raises: the point is that nothing is raised at all.
        assert bpy.ops.kinema.set_tcp() == {"CANCELLED"}

    def test_bone_type_really_has_no_select(self, rig):
        """Lock in the API fact the fix rests on, so a revert is loud."""
        assert not hasattr(rig.data.bones[0], "select")
        assert hasattr(rig.pose.bones[0], "select")


class TestSourceResolution:
    def test_an_explicit_bone_needs_no_mode_or_selection(self, rig, builder):
        import bpy

        assert bpy.context.object.mode == "OBJECT"
        assert bpy.ops.kinema.set_tcp(bone="joint4") == {"FINISHED"}
        assert rig.data.bones[builder.TCP_BONE].parent.name == "joint4"

    def test_the_armature_active_bone_is_enough(self, rig, builder):
        """Object mode, no selection -- just an active bone."""
        import bpy

        rig.data.bones.active = rig.data.bones["joint3"]
        assert bpy.ops.kinema.set_tcp() == {"FINISHED"}
        assert rig.data.bones[builder.TCP_BONE].parent.name == "joint3"

    def test_the_pose_mode_path_still_works(self, rig, builder):
        """The demo scripts drive it this way; they must keep working."""
        import bpy

        bpy.ops.object.mode_set(mode="POSE")
        rig.data.bones.active = rig.data.bones["joint5"]
        assert bpy.ops.kinema.set_tcp() == {"FINISHED"}
        bpy.ops.object.mode_set(mode="OBJECT")
        assert rig.data.bones[builder.TCP_BONE].parent.name == "joint5"

    def test_another_armatures_active_bone_is_ignored(
        self, rig, builder, fixture_dir, addon
    ):
        """Two robots in a scene very often have a "joint3" each.

        active_rig() returns a *selected* rig even when a different armature is
        the active object, so resolving the active bone by name alone could
        move the TCP on the rig the user is not looking at.
        """
        import bpy

        bpy.ops.kinema.import_urdf(filepath=str(fixture_dir / "arm6.urdf"))
        other = next(
            o for o in bpy.data.objects if builder.is_kinema_rig(o) and o is not rig
        )
        assert "joint3" in other.pose.bones, "fixtures share no bone name"

        # `other` is active with joint3 active on it; `rig` is merely selected.
        bpy.context.view_layer.objects.active = other
        other.data.bones.active = other.data.bones["joint3"]
        rig.select_set(True)

        before = rig.data.bones[builder.TCP_BONE].parent.name
        module = importlib.import_module(f"{addon.__name__}.ops.pose")
        resolved = module.KINEMA_OT_set_tcp._source_bone(bpy.context, rig)

        assert resolved is None, "took a bone from the wrong armature"
        assert rig.data.bones[builder.TCP_BONE].parent.name == before

    def test_this_rigs_active_bone_is_still_taken(self, rig, builder, addon):
        """The guard must not reject the ordinary case."""
        import bpy

        rig.data.bones.active = rig.data.bones["joint3"]
        module = importlib.import_module(f"{addon.__name__}.ops.pose")
        resolved = module.KINEMA_OT_set_tcp._source_bone(bpy.context, rig)

        assert resolved is not None and resolved.name == "joint3"

    def test_non_joint_bones_are_refused(self, rig, builder):
        import bpy

        for name in (builder.ROOT_BONE, builder.TCP_BONE):
            assert bpy.ops.kinema.set_tcp(bone=name) == {"CANCELLED"}
        assert rig.data.bones[builder.TCP_BONE].parent.name == _flange(rig, builder)

    def test_the_ik_control_is_refused(self, rig, builder, manager):
        """Parenting the TCP to the goal it defines silently disables PyRoki.

        _link_target_for would walk TCP -> .ik -> Root, find no child link, and
        return None, after which the rig falls back to NumPy with the reason
        buried in a collapsed box.
        """
        import bpy

        rig.kinema_solver_mode = "NUMPY"
        bpy.ops.kinema.add_ik()
        ik_name = rig.get(builder.PROP_IK_BONE)

        assert bpy.ops.kinema.set_tcp(bone=ik_name) == {"CANCELLED"}
        assert manager.build_solver(rig, ik_name).link_target is not None


def _bone_where_frames_differ(rig, builder):
    """A joint bone whose own axes differ from its link's.

    The bug only shows on such a bone: where the two frames coincide, building
    from either one gives the same answer and proves nothing.
    """
    for bone in rig.data.bones:
        link = builder.link_frame_of(bone)
        if link is None:
            continue
        if (bone.matrix_local.col[2].xyz - link.col[2].xyz).length > 1e-3:
            return bone.name
    return None


class TestCancellationLeavesNoTrace:
    """A refused placement must not change what you were doing (#19)."""

    def test_a_refused_bone_restores_the_mode_and_active_object(self, rig, builder):
        """Regression: the guards run after the rig is made active and forced
        into Object mode, so cancelling left the user somewhere else."""
        import bpy

        cube = bpy.data.objects.new("bystander", bpy.data.meshes.new("bystander_mesh"))
        bpy.context.scene.collection.objects.link(cube)
        bpy.context.view_layer.objects.active = cube
        bpy.ops.object.mode_set(mode="EDIT")
        assert bpy.context.object.mode == "EDIT"

        # Root is not a joint bone, so this is refused -- after the operator
        # has already made the rig active and dropped to Object mode.
        assert bpy.ops.kinema.set_tcp(bone=builder.ROOT_BONE) == {"CANCELLED"}

        assert bpy.context.view_layer.objects.active is cube, "active object changed"
        assert bpy.context.object.mode == "EDIT", "mode was not restored"
        bpy.ops.object.mode_set(mode="OBJECT")

    def test_a_successful_placement_also_restores_them(self, rig, builder):
        """The successful path had this already; keep it that way."""
        import bpy

        bpy.context.view_layer.objects.active = rig
        bpy.ops.object.mode_set(mode="POSE")

        assert bpy.ops.kinema.set_tcp(bone="joint3") == {"FINISHED"}

        assert bpy.context.view_layer.objects.active is rig
        assert bpy.context.object.mode == "POSE"
        bpy.ops.object.mode_set(mode="OBJECT")


class TestStaleTcpProperty:
    def test_a_deleted_tcp_bone_offers_create_not_update(self, rig, builder, addon):
        """The property outlives the bone, and the panel used only its
        truthiness -- so it said "No TCP on this rig" and offered "Update TCP"
        in the same breath."""
        import bpy

        panel = importlib.import_module(f"{addon.__name__}.ui.panel")
        tcp_name = rig.get(builder.PROP_TCP_BONE)
        assert tcp_name

        bpy.context.view_layer.objects.active = rig
        bpy.ops.object.mode_set(mode="EDIT")
        rig.data.edit_bones.remove(rig.data.edit_bones[tcp_name])
        bpy.ops.object.mode_set(mode="OBJECT")

        # The property is still there, but the bone is not.
        assert rig.get(builder.PROP_TCP_BONE) == tcp_name
        assert tcp_name not in rig.pose.bones
        assert not panel.tcp_exists(rig), "a stale property still reads as a TCP"


class TestOrientation:
    def test_the_importer_orients_the_tool_from_the_link_frame(self, rig, builder):
        """The invariant everything else is measured against.

        Only the rotation: the tool frame is the *deepest* link, which usually
        sits behind fixed joints from the last actuated one, so its origin is
        offset from the flange -- that distance is what the tool offset holds.
        """
        link = builder.tool_zero_frame(rig.data.bones[_flange(rig, builder)])
        assert link is not None
        tool = _tool_frame(rig, builder)
        for column in range(3):
            assert (tool.col[column].xyz - link.col[column].xyz).length < 1e-6

    def test_the_seeded_offset_reproduces_the_import(self, rig, builder):
        """Update TCP with the offset the importer recorded is a no-op."""
        import bpy

        before = _tool_frame(rig, builder).copy()
        assert bpy.ops.kinema.set_tcp(bone=_flange(rig, builder)) == {"FINISHED"}
        assert _close(_tool_frame(rig, builder), before, tol=1e-5)

    def test_resetting_onto_the_same_bone_does_not_flip_it(self, rig, builder):
        """Regression: set_tcp built from the *bone's* frame, not the link's.

        Kinema aligns every joint bone's local Y to the joint axis, so the
        bone's Z need not be anywhere near the link's Z -- re-setting the TCP
        left it rolled onto the bone's axes, recoverable only by hand in Edit
        mode.
        """
        import bpy

        name = _bone_where_frames_differ(rig, builder)
        if name is None:
            pytest.skip("no bone on this fixture whose frames differ")

        rig.kinema_tcp_offset = (0.0, 0.0, 0.0)
        rig.kinema_tcp_rpy = (0.0, 0.0, 0.0)
        assert bpy.ops.kinema.set_tcp(bone=name) == {"FINISHED"}

        link = builder.link_frame_of(rig.data.bones[name])
        tool = _tool_frame(rig, builder)
        assert _close(tool, link, tol=1e-5), "the TCP took the bone's axes, not the link's"

        bone_local = rig.data.bones[name].matrix_local
        assert not _close(tool, bone_local, tol=1e-3), (
            "the two frames coincide here, so this proves nothing"
        )

    def test_a_second_pass_is_idempotent(self, rig, builder):
        """Setting the same bone twice must not drift."""
        import bpy

        bpy.ops.kinema.set_tcp(bone="joint3")
        once = _tool_frame(rig, builder).copy()
        bpy.ops.kinema.set_tcp(bone="joint3")
        assert _close(_tool_frame(rig, builder), once, tol=1e-6)


class TestToolOffset:
    def test_a_z_offset_runs_along_the_flange_z(self, rig, builder):
        import bpy
        from mathutils import Vector

        flange = _flange(rig, builder)
        link = builder.tool_zero_frame(rig.data.bones[flange]).copy()

        rig.kinema_tcp_offset = (0.0, 0.0, 0.15)
        assert bpy.ops.kinema.set_tcp(bone=flange) == {"FINISHED"}

        expected = link @ Vector((0.0, 0.0, 0.15))
        assert (_tool_frame(rig, builder).translation - expected).length < 1e-6

    def test_rotation_follows_the_urdf_rpy_convention(self, rig, builder):
        """Euler((r, p, y), "XYZ") composes as Rz(y) @ Ry(p) @ Rx(r), which is
        what <origin rpy="r p y"> means -- so a tool offset copied out of a
        description can be typed in unchanged."""
        import bpy
        from mathutils import Euler

        flange = _flange(rig, builder)
        link = builder.tool_zero_frame(rig.data.bones[flange]).copy()

        rpy = (0.0, math.pi / 2.0, 0.0)
        # Translation zeroed, so this is about the rotation alone -- the rig
        # arrives with the flange-to-tool distance already seeded in.
        rig.kinema_tcp_offset = (0.0, 0.0, 0.0)
        rig.kinema_tcp_rpy = rpy
        assert bpy.ops.kinema.set_tcp(bone=flange) == {"FINISHED"}

        expected = link @ Euler(rpy, "XYZ").to_matrix().to_4x4()
        assert _close(_tool_frame(rig, builder), expected, tol=1e-5)

    def test_zero_offset_lands_exactly_on_the_link_frame(self, rig, builder):
        import bpy

        flange = _flange(rig, builder)
        rig.kinema_tcp_offset = (0.0, 0.0, 0.0)
        rig.kinema_tcp_rpy = (0.0, 0.0, 0.0)
        bpy.ops.kinema.set_tcp(bone=flange)

        link = builder.tool_zero_frame(rig.data.bones[flange])
        assert _close(_tool_frame(rig, builder), link, tol=1e-5)

    def test_the_importer_records_the_fixed_joint_distance(self, rig, builder):
        """The tool link sits behind fixed joints from the last actuated one.

        Fixed joints get no bone, so that distance is invisible on the rig. The
        seeded offset is what puts it in front of the user.
        """
        flange = builder.tool_zero_frame(rig.data.bones[_flange(rig, builder)])
        expected = flange.inverted_safe() @ _tool_frame(rig, builder)

        assert (
            rig.kinema_tcp_offset - expected.translation
        ).length < 1e-6
        assert rig.kinema_tcp_offset.length > 1e-4, (
            "this fixture has no fixed joint below the last one, so the seeding "
            "is untested here"
        )

    def test_reset_zeroes_the_fields_and_moves_the_marker(self, rig, builder):
        import bpy

        flange = _flange(rig, builder)
        rig.kinema_tcp_offset = (0.0, 0.0, 0.2)
        bpy.ops.kinema.set_tcp(bone=flange)

        assert bpy.ops.kinema.reset_tcp_offset() == {"FINISHED"}
        assert tuple(rig.kinema_tcp_offset) == (0.0, 0.0, 0.0)
        assert tuple(rig.kinema_tcp_rpy) == (0.0, 0.0, 0.0)

        link = builder.tool_zero_frame(rig.data.bones[flange])
        assert _close(_tool_frame(rig, builder), link, tol=1e-5)

    def test_ik_still_reaches_an_offset_tcp(self, rig, builder, handlers):
        """The chain's tool_offset has to follow the marker."""
        import bpy
        from mathutils import Vector

        rig.kinema_solver_mode = "NUMPY"
        rig.kinema_tcp_offset = (0.0, 0.0, 0.12)
        bpy.ops.kinema.set_tcp(bone=_flange(rig, builder))
        bpy.ops.kinema.add_ik()

        ik_name = rig.get(builder.PROP_IK_BONE)
        matrix = rig.pose.bones[ik_name].matrix.copy()
        matrix.translation += Vector((0.0, 0.0, -0.05))
        rig.pose.bones[ik_name].matrix = matrix
        bpy.context.view_layer.update()
        handlers.solve_rig(rig, force=True)
        bpy.context.view_layer.update()

        goal = rig.pose.bones[ik_name].matrix.translation
        reached = rig.pose.bones[builder.TCP_BONE].matrix.translation
        assert (goal - reached).length < 5e-3


class TestBookkeeping:
    def test_the_link_property_holds_a_urdf_link(self, rig, builder):
        """The panel labels it "Link:", and the importer writes a link there.

        set_tcp used to write the *bone* name, so the label showed a bone as
        soon as the button had been used once.
        """
        import bpy

        bone_names = {b.name for b in rig.data.bones}
        imported = rig.get(builder.PROP_TCP_LINK)
        # The importer records the deepest link, which is behind a fixed joint
        # and so is not any bone's child link -- but it is never a bone name.
        assert imported not in bone_names

        bpy.ops.kinema.set_tcp(bone="joint3")
        after = rig.get(builder.PROP_TCP_LINK)
        assert after == rig.data.bones["joint3"][builder.PROP_CHILD_LINK]
        assert after not in bone_names, "the bone name leaked into the link property"

    def test_the_parent_field_is_seeded_and_maintained(self, rig, builder):
        import bpy

        assert rig.kinema_tcp_parent == _flange(rig, builder)
        bpy.ops.kinema.set_tcp(bone="joint2")
        assert rig.kinema_tcp_parent == "joint2"

    def test_the_marker_keeps_its_widget_and_locks(self, rig, builder):
        import bpy

        bpy.ops.kinema.set_tcp(bone="joint4")
        tcp = rig.pose.bones[builder.TCP_BONE]
        assert tcp.custom_shape is not None
        assert tuple(tcp.lock_location) == (True, True, True)


class TestWidget:
    def test_the_transverse_axes_differ_in_length(self, addon):
        """Equal transverse arms leave the marker's roll ambiguous.

        The approach axis was always the longest -- it runs head to tail -- but
        the other two matched each other, so the widget said which *line* the
        tool lay on without saying which way up it was.
        """
        widgets = importlib.import_module(f"{addon.__name__}.rig.widgets")
        shape = widgets.ensure_widgets()["tcp"]

        vertices = [v.co for v in shape.data.vertices]
        along_bone = max(v.y for v in vertices)
        tool_x = max(v.z for v in vertices)
        tool_y = max(v.x for v in vertices)

        assert along_bone > tool_x > tool_y > 0.0

    def test_the_approach_axis_is_arrowed(self, addon):
        """Counting edges proves nothing: the old arrowless widget had seven
        too -- three axes plus the four-edge square. What an arrowhead means is
        that the tip is a junction, so count the edges meeting at it."""
        widgets = importlib.import_module(f"{addon.__name__}.rig.widgets")
        shape = widgets.ensure_widgets()["tcp"]

        vertices = shape.data.vertices
        tip = max(range(len(vertices)), key=lambda i: vertices[i].co.y)
        incident = sum(1 for edge in shape.data.edges if tip in tuple(edge.vertices))

        assert incident > 1, "the approach axis ends in a bare point, not an arrow"


class TestPanelWiring:
    """Headless runs never call draw(), so check what draw() reaches for."""

    def test_the_operators_the_panel_calls_are_registered(self, addon):
        import bpy

        for name in ("set_tcp", "reset_tcp_offset", "edit_tcp"):
            assert hasattr(bpy.ops.kinema, name), f"kinema.{name} is not registered"

    def test_the_properties_the_panel_draws_exist(self, rig):
        assert isinstance(rig.kinema_tcp_parent, str)
        assert len(rig.kinema_tcp_offset) == 3
        assert len(rig.kinema_tcp_rpy) == 3

    def test_prop_search_targets_a_real_collection(self, rig):
        """The parent field is prop_search(rig, ..., rig.pose, "bones")."""
        assert rig.kinema_tcp_parent in rig.pose.bones

    def test_the_button_is_only_enabled_for_bones_the_operator_accepts(
        self, rig, builder
    ):
        """The search offers every bone, but most of them are refused.

        Whatever the panel enables the button for, set_tcp has to accept --
        otherwise picking Root leaves a live button guaranteed to cancel.
        """
        import bpy

        def panel_would_enable(name: str) -> bool:
            chosen = rig.pose.bones.get(name)
            return chosen is not None and builder.PROP_JOINT_NAME in chosen.bone

        bpy.context.view_layer.objects.active = rig
        for name in ("joint3", builder.ROOT_BONE, builder.TCP_BONE, "nope"):
            enabled = panel_would_enable(name)
            if not enabled:
                continue
            assert bpy.ops.kinema.set_tcp(bone=name) == {"FINISHED"}, (
                f"the panel would enable '{name}' but the operator refuses it"
            )

        assert panel_would_enable("joint3")
        assert not panel_would_enable(builder.ROOT_BONE)
        assert not panel_would_enable(builder.TCP_BONE)
        assert not panel_would_enable("nope")

    def test_the_offset_fields_read_as_angles_and_distances(self, addon):
        """subtype drives the units Blender shows -- degrees, and metres."""
        import bpy

        properties = bpy.types.Object.bl_rna.properties
        assert properties["kinema_tcp_rpy"].subtype == "EULER"
        assert properties["kinema_tcp_rpy"].unit == "ROTATION"
        assert properties["kinema_tcp_offset"].subtype in {"TRANSLATION", "XYZ"}
        assert properties["kinema_tcp_offset"].unit == "LENGTH"


class TestPanelReadout:
    def test_the_reported_frame_is_the_tool_frame(self, rig, builder):
        """Not the bone's own matrix: a bone's Y is always head-to-tail, so its
        raw matrix describes the marker rather than the tool."""
        import bpy

        bpy.context.view_layer.update()
        tcp = rig.pose.bones[builder.TCP_BONE]
        tool = rig.matrix_world @ tcp.matrix @ builder.BONE_TO_TOOL

        # The tool's Z is the bone's Y, which is what "Z out of the flange"
        # means for a marker that is itself a bone.
        assert (tool.col[2].xyz - tcp.matrix.col[1].xyz).length < 1e-6
        assert (tool.col[0].xyz - tcp.matrix.col[2].xyz).length < 1e-6

    def test_bone_to_tool_is_a_proper_rotation(self, builder):
        assert abs(builder.BONE_TO_TOOL.to_3x3().determinant() - 1.0) < 1e-9
        assert np.allclose(
            np.array(builder.BONE_TO_TOOL.to_3x3()) @ np.array([0.0, 0.0, 1.0]),
            [0.0, 1.0, 0.0],
        )


class TestToolBoneName:
    """The tool bone is Tool on a rig imported now, and TCP on one from before 0.7."""

    def test_a_new_rig_names_it_tool(self, rig, builder):
        assert builder.TCP_BONE == "Tool"
        assert rig[builder.PROP_TCP_BONE] == "Tool" and "Tool" in rig.data.bones
        assert builder.tool_bone_name(rig) == "Tool"
        assert builder.tool_collection(rig.data).name == "Tool"

    def _as_before(self, rig, builder):
        """The rig as Kinema 0.6 built it: bone and collection called TCP."""
        import bpy

        bpy.ops.object.mode_set(mode="EDIT")
        rig.data.edit_bones["Tool"].name = "TCP"
        bpy.ops.object.mode_set(mode="OBJECT")
        builder.tool_collection(rig.data).name = "TCP"
        rig[builder.PROP_TCP_BONE] = "TCP"

    def test_a_rig_from_before_keeps_its_tcp_bone(self, rig, builder):
        import bpy

        self._as_before(rig, builder)
        assert builder.tool_bone_name(rig) == "TCP"
        del rig[builder.PROP_TCP_BONE]
        assert builder.tool_bone_name(rig) == "TCP", "found by name where none is recorded"
        assert bpy.ops.kinema.set_tcp(bone="joint5") == {"FINISHED"}
        assert "Tool" not in rig.data.bones, "Set Tool re-placed the bone it has"
        assert rig.data.bones["TCP"].parent.name == "joint5"
        assert rig[builder.PROP_TCP_BONE] == "TCP"
        assert rig.data.bones["TCP"].collections[0].name == "TCP"

    def test_live_ik_aims_at_the_tcp_bone_of_a_rig_from_before(self, rig, builder, manager):
        import bpy

        self._as_before(rig, builder)
        assert manager.tip_bone(rig) == "TCP"
        rig.kinema_solver_mode = "NUMPY"
        assert "FINISHED" in bpy.ops.kinema.add_ik()
        assert rig[builder.PROP_IK_BONE] == "TCP.ik"
