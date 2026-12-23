"""Pose-level operators: rest pose, keying, and moving the TCP."""

from __future__ import annotations

import math

import bpy
from bpy.props import BoolProperty, StringProperty
from bpy.types import Operator
from mathutils import Euler, Matrix, Vector

from .. import handlers
from ..rig import builder
from ..solver import manager
from ..ui.panel import active_rig
from . import deferral


def joint_values(rig) -> list[float]:
    """The rig's current joint vector, read off the driving channels."""
    values = []
    for pose_bone in builder.joint_bones(rig):
        is_prismatic = pose_bone.bone.get(builder.PROP_JOINT_TYPE, "revolute") == "prismatic"
        values.append(pose_bone.location[1] if is_prismatic else pose_bone.rotation_euler[1])
    return values


def apply_joint_values(rig, values) -> None:
    """Write ``values`` to the rig's driving channels, one per joint bone."""
    for pose_bone, value in zip(builder.joint_bones(rig), values, strict=False):
        is_prismatic = pose_bone.bone.get(builder.PROP_JOINT_TYPE, "revolute") == "prismatic"
        if is_prismatic:
            pose_bone.location[1] = float(value)
        else:
            pose_bone.rotation_euler[1] = float(value)


def joint_stop(bone):
    """Bounds and influence of the local Y limit as configured in Blender."""
    constraint = bone.constraints.get(builder.LIMIT_CONSTRAINT)
    if not constraint or not constraint.enabled or constraint.mute or not constraint.influence:
        return -math.inf, math.inf, 0.0
    if constraint.type == "LIMIT_ROTATION":
        if not constraint.use_limit_y:
            return -math.inf, math.inf, 0.0
        return constraint.min_y, constraint.max_y, constraint.influence
    return (
        constraint.min_y if constraint.use_min_y else -math.inf,
        constraint.max_y if constraint.use_max_y else math.inf,
        constraint.influence,
    )


def bone_matrices(rig, values) -> dict:
    """Every pose bone's matrix with the joints at ``values`` and their mimics
    following them. Other bones retain their current pose without moving the rig.

    Each joint bone turns about, or slides along, its own Y, as its channel does.
    The actuated values are taken as given, as a solve gives them.
    """
    import numpy as np

    from ..solver.chain import mimic_rules, rotation_about_y, translation_along_y

    joints = {
        bone.name: float(value)
        for bone, value in zip(builder.joint_bones(rig), values, strict=False)
    }
    steps_to = mimic_rules(rig, pose_limits=joint_stop)
    for bone in rig.data.bones:
        if builder.PROP_MIMIC_JOINT in bone:
            leader, steps = steps_to(bone)
            if leader in joints:
                value = joints[leader]
                for step in steps:
                    value = step(value)
                joints[bone.name] = value
    found = {}
    # Pose bones come parents first: each parent is found before its children.
    for pose_bone in rig.pose.bones:
        bone = pose_bone.bone
        rest = np.array(bone.matrix_local)
        parent_rest = np.array(bone.parent.matrix_local) if bone.parent is not None else None
        local = rest if parent_rest is None else np.linalg.inv(parent_rest) @ rest
        if pose_bone.name in joints:
            value = joints[pose_bone.name]
            prismatic = bone.get(builder.PROP_JOINT_TYPE, "revolute") == "prismatic"
            motion = translation_along_y(value) if prismatic else rotation_about_y(value)
        else:
            motion = np.array(pose_bone.matrix_basis)
        parent = found[bone.parent.name] if bone.parent is not None else np.eye(4)
        found[pose_bone.name] = parent @ local @ motion
    return found


def set_joint_values(rig, values) -> None:
    """Stand the rig's joints at ``values``, and put its IK goal on the bone IK aims
    with, so live IK leaves them there rather than dragging the arm back to the
    goal it had.

    Live IK is held off until the goal has moved: an update in between solves
    for the old goal -- on a rig it hasn't solved yet, or one whose held joints
    were just set -- and puts the joints back where that goal wants them.
    """
    with handlers.suspended():
        apply_joint_values(rig, values)
        bpy.context.view_layer.update()
        ik_name, tip = rig.get(builder.PROP_IK_BONE), manager.tip_bone(rig)
        if ik_name and ik_name in rig.pose.bones and tip in rig.pose.bones:
            rig.pose.bones[ik_name].matrix = rig.pose.bones[tip].matrix.copy()
            bpy.context.view_layer.update()


class KinemaRigOperator(Operator):
    """Base for operators that need a Kinema rig in the context."""

    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        return active_rig(context) is not None


class KINEMA_OT_reset_pose(KinemaRigOperator):
    bl_idname = "kinema.reset_pose"
    bl_label = "Rest Pose"
    bl_description = "Return every joint to zero, the robot's URDF rest configuration"

    def execute(self, context: bpy.types.Context) -> set[str]:
        rig = active_rig(context)
        for pose_bone in builder.joint_bones(rig):
            pose_bone.rotation_euler = (0.0, 0.0, 0.0)
            pose_bone.location = (0.0, 0.0, 0.0)
        context.view_layer.update()
        self.report({"INFO"}, "Joints reset to rest pose")
        return {"FINISHED"}


def live_ik_warning(rig):
    """Key All writes FK channels only, even when the target drives playback."""
    target = rig.get(builder.PROP_IK_BONE)
    if (
        target and target in rig.pose.bones and rig.kinema_ik_enabled
        and rig.kinema_solver_mode != manager.MODE_OFF
    ):
        return "Live IK can override FK keys. Key the IK target or turn Live IK off"
    return ""


class KINEMA_OT_key_joints(KinemaRigOperator):
    bl_idname = "kinema.key_joints"
    bl_label = "Key All Joints"
    bl_description = "Insert a keyframe on every joint channel at the current frame"

    def execute(self, context: bpy.types.Context) -> set[str]:
        from . import playback, takes

        rig = active_rig(context)
        frame = context.scene.frame_current
        reason = takes.key_refusal(rig, frame)
        if reason:
            self.report({"WARNING"}, reason)
            return {"CANCELLED"}
        with takes.key_destination(rig):
            keyed = self._insert(rig, frame)
        playback.forget()
        message = f"Keyed {keyed} joint{'s' if keyed != 1 else ''} at frame {frame}"
        warning = live_ik_warning(rig)
        if warning:
            self.report({"WARNING"}, f"{message}. {warning}")
        else:
            self.report({"INFO"}, message)
        return {"FINISHED"}

    @staticmethod
    def _insert(rig, frame):
        keyed = 0
        for pose_bone in builder.joint_bones(rig):
            is_prismatic = (
                pose_bone.bone.get(builder.PROP_JOINT_TYPE, "revolute") == "prismatic"
            )
            # Key only the channel the joint actually uses; keying all nine
            # would fill the dope sheet with channels that can never move.
            path, index = (
                ("location", 1) if is_prismatic else ("rotation_euler", 1)
            )
            if pose_bone.keyframe_insert(data_path=path, index=index, frame=frame):
                keyed += 1
        return keyed


class KINEMA_OT_reset_link_meshes(KinemaRigOperator):
    bl_idname = "kinema.reset_link_meshes"
    bl_label = "Reset Meshes"
    bl_description = (
        "Put every link mesh back where the importer placed it, undoing a "
        "stray grab. Objects you attached yourself are left alone"
    )

    def execute(self, context: bpy.types.Context) -> set[str]:
        rig = active_rig(context)
        meshes = builder.link_meshes(rig)
        if not meshes:
            # Two very different situations, and telling someone to re-import a
            # rig they deliberately imported without visuals is bad advice. A
            # bone-parented child that is not an attachment is a link mesh from
            # before the placement was recorded -- and it cannot be restored,
            # because the visual origin and scale that produced it are kept
            # nowhere else.
            unmarked = [
                child
                for child in rig.children
                if child.parent_type == "BONE"
                and builder.PROP_ATTACHMENT not in child
            ]
            if unmarked:
                self.report(
                    {"WARNING"},
                    "This rig's meshes were imported before Kinema recorded "
                    "where they belong; re-import it to be able to reset them",
                )
            else:
                self.report({"INFO"}, "This rig has no link meshes")
            return {"CANCELLED"}

        skewed = [obj for obj in _editing(rig) if PROP_FILE_ORIGIN_SKEW in obj]
        if skewed:
            self.report(
                {"WARNING"},
                f"Leave Edit Mode on '{skewed[0].name}' first: resetting it "
                f"changes its geometry, which Edit Mode would write over",
            )
            return {"CANCELLED"}

        moved = 0
        damaged = []
        for obj in meshes:
            rest = builder.link_rest_matrix(obj)
            if rest is None:
                continue
            if _skew_damaged(obj):
                damaged.append(obj)
                continue
            # Its geometry back as built too, if File Origin skewed it.
            unskewed = _unskew(obj)
            if _restore_basis(obj, rest) or unskewed:
                moved += 1

        context.view_layer.update()
        if damaged:
            self.report({"WARNING"}, _damaged_message(damaged))
            return {"FINISHED"} if moved else {"CANCELLED"}
        if not moved:
            self.report({"INFO"}, "Link meshes were already in place")
            return {"FINISHED"}
        self.report({"INFO"}, f"Reset {moved} link mesh{'es' if moved != 1 else ''}")
        return {"FINISHED"}


def set_meshes_at_file_origin(rig, enabled: bool) -> tuple[int, int]:
    """Send this rig's link meshes to their file's coordinates, or back.

    A robot description points at mesh files, and improving one means editing
    the geometry and writing it back in the coordinates that file uses --
    exporters write world space, so the mesh has to actually *be* there. On the
    rig it never is: the link frame, the visual origin, the mesh scale and the
    file's own units all stand between the two. Their product is
    recorded on each object at import, so its inverse is the whole journey
    back, and the rest basis is the way home.

    The meshes stay parented, so posing the rig while this is on drags them --
    which is why it is a mode to export from and then leave, not one to
    animate in. Returns ``(moved, skipped)``; skipped counts rigs imported
    before the bake was recorded, for which the file's coordinates are gone.

    An object's transform is a location, a rotation and a scale, and can't
    skew. The inverse of the bake skews where a ``<mesh scale>`` that differs
    per axis sits under a turned ``<visual><origin>``; whatever of it the
    transform can't hold goes into the mesh, and is recorded so that turning
    this off takes it back out. A mesh whose record of that is damaged is
    left where it is, and counted as skipped.
    """
    # The parents' placement is read below, and the depsgraph only updates it
    # when it runs: a script that moved or posed the rig just now would
    # otherwise send the meshes where the rig was.
    bpy.context.view_layer.update()
    moved = skipped = 0
    for obj in builder.link_meshes(rig):
        target = (
            builder.mesh_bake_matrix(obj) if enabled else builder.link_rest_matrix(obj)
        )
        if target is None or _skew_damaged(obj):
            skipped += 1
            continue
        _unskew(obj)
        if enabled:
            # Where the vertices land in the scene is the point, because that
            # is what an exporter writes: the world matrix is the bake undone.
            wanted = _parent_matrix(obj).inverted_safe() @ target.inverted_safe()
            _clear_deltas(obj)
            obj.matrix_basis = wanted
            # Read back what the channels kept; the rest goes into the mesh.
            _skew(obj, obj.matrix_basis.inverted_safe() @ wanted)
        else:
            _clear_deltas(obj)
            obj.matrix_basis = target
        moved += 1
    return moved, skipped


def _parent_matrix(obj) -> Matrix:
    """What ``obj.matrix_basis`` is multiplied by to place it in the world.

    From the parent as posed, not from ``obj.matrix_world``: setting the
    object's channels leaves that stale until the depsgraph next runs. A bone
    parent places its children at the bone's tail.
    """
    parent = obj.parent
    if parent is None:
        return Matrix.Identity(4)
    if obj.parent_type == "BONE" and parent.pose and obj.parent_bone in parent.pose.bones:
        bone = parent.pose.bones[obj.parent_bone]
        tail = Matrix.Translation((0.0, bone.bone.length, 0.0))
        return parent.matrix_world @ bone.matrix @ tail @ obj.matrix_parent_inverse
    return parent.matrix_world @ obj.matrix_parent_inverse


#: What Meshes at File Origin put into a link mesh's geometry because its
#: transform couldn't hold it, as 16 floats, row by row. Absent when nothing was.
PROP_FILE_ORIGIN_SKEW = "kinema_file_origin_skew"


def _skew(obj, skew: Matrix) -> None:
    """Put ``skew`` into the mesh, shape keys and all, and record it. Nothing
    when it is no change."""
    if _matrices_match(skew, Matrix.Identity(4), tolerance=1e-5):
        return
    _transform_own(obj, skew)
    obj[PROP_FILE_ORIGIN_SKEW] = [skew[row][col] for row in range(4) for col in range(4)]


def _unskew(obj) -> bool:
    """Take back out of the mesh what :func:`_skew` put in. True if there was any.

    A damaged record is left as it is, and so is the mesh: what went in can't
    be taken out without it. Callers leave such a mesh alone, see
    :func:`_skew_damaged`.
    """
    skew = _recorded_skew(obj)
    if skew is None:
        return False
    _transform_own(obj, skew.inverted_safe())
    del obj[PROP_FILE_ORIGIN_SKEW]
    return True


def _recorded_skew(obj) -> Matrix | None:
    """The skew recorded on ``obj``, or None if there is none or it is damaged."""
    stored = obj.get(PROP_FILE_ORIGIN_SKEW)
    if stored is None:
        return None
    try:
        values = [float(value) for value in stored]
    except (TypeError, ValueError):
        return None
    if len(values) != 16 or not all(math.isfinite(value) for value in values):
        return None
    skew = Matrix([values[row * 4 : row * 4 + 4] for row in range(4)])
    # Taking it out inverts it: a matrix with no inverse can't have been put in.
    if abs(skew.determinant()) < 1e-9:
        return None
    return skew


def _skew_damaged(obj) -> bool:
    """Whether ``obj`` has a skew record that can't be read."""
    return PROP_FILE_ORIGIN_SKEW in obj and _recorded_skew(obj) is None


def _transform_own(obj, matrix: Matrix) -> None:
    """Transform ``obj``'s mesh, shape keys and all, giving it a mesh of its own
    first if another object shares it: a linked duplicate, which would be
    transformed twice, or anything else using that mesh, which would change shape."""
    if obj.data.users > 1:
        obj.data = obj.data.copy()
    obj.data.transform(matrix, shape_keys=True)
    if matrix.to_3x3().determinant() < 0.0:
        obj.data.flip_normals()


def _damaged_message(damaged) -> str:
    others = f" and {len(damaged) - 1} more" if len(damaged) > 1 else ""
    return (
        f"Left '{damaged[0].name}'{others} where it is: its record of what Meshes at "
        f"File Origin put into its geometry is damaged; re-import the rig to restore it"
    )


def _editing(rig) -> list:
    """The rig's link meshes in Edit Mode, which keeps its own copy of the
    geometry and writes it back over any change made to the mesh meanwhile."""
    return [obj for obj in builder.link_meshes(rig) if obj.mode == "EDIT"]


class KINEMA_OT_meshes_to_file_origin(Operator):
    """Backs the "Meshes at File Origin" checkbox, so the move is undoable.

    A property update callback is not an operator and does not push an undo
    step, which for something that moves every mesh in the scene is not a
    state to be stuck in.

    Not a :class:`KinemaRigOperator`: its poll would require a rig in the
    context, and the checkbox this runs from belongs to an armature that need
    be neither active nor selected. The rig is named in the call instead.
    """

    bl_options = {"REGISTER", "UNDO"}
    bl_idname = "kinema.meshes_to_file_origin"
    bl_label = "Meshes at File Origin"
    bl_description = (
        "Move every link mesh to the coordinates its file was authored in, for "
        "editing and re-export. Turn off to put them back on the rig"
    )

    enabled: BoolProperty(
        name="At File Origin",
        description="On sends the meshes to file coordinates; off returns them",
        default=True,
        options={"SKIP_SAVE"},
    )
    rig: StringProperty(
        name="Rig",
        description="Rig to move. Empty uses the active one",
        default="",
        options={"SKIP_SAVE"},
    )

    def execute(self, context: bpy.types.Context) -> set[str]:
        # Named rather than assumed: the checkbox belongs to a particular
        # armature, and a scene with two robots in it would otherwise move
        # whichever happened to be active. A name that does not resolve is
        # refused rather than fallen back on -- falling back is how a stale
        # name reaches a real robot, which is the failure the name exists to
        # prevent.
        if self.rig:
            rig = bpy.data.objects.get(self.rig)
            if not builder.is_kinema_rig(rig):
                self.report({"WARNING"}, f"'{self.rig}' is not a Kinema rig")
                return {"CANCELLED"}
        else:
            rig = active_rig(context)
            if rig is None:
                self.report({"WARNING"}, "No Kinema rig to move")
                return {"CANCELLED"}
        editing = _editing(rig)
        if editing:
            self.report(
                {"WARNING"},
                f"Leave Edit Mode on '{editing[0].name}' first: this can change "
                f"the meshes' geometry, which Edit Mode would write over",
            )
            return {"CANCELLED"}
        damaged = [obj for obj in builder.link_meshes(rig) if _skew_damaged(obj)]
        moved, skipped = set_meshes_at_file_origin(rig, self.enabled)
        context.view_layer.update()

        if damaged:
            self.report({"WARNING"}, _damaged_message(damaged))
            return {"FINISHED"} if moved else {"CANCELLED"}
        if skipped and not moved:
            self.report(
                {"WARNING"},
                "This rig was imported before Kinema recorded what it baked "
                "into each mesh; re-import it to be able to export its meshes",
            )
            return {"CANCELLED"}
        if self.enabled:
            self.report(
                {"INFO"},
                f"{moved} mesh{'es' if moved != 1 else ''} at file coordinates; "
                f"do not pose the rig until you turn this off",
            )
        else:
            self.report({"INFO"}, f"{moved} mesh{'es' if moved != 1 else ''} back on the rig")
        return {"FINISHED"}


def _clear_deltas(obj) -> None:
    """Zero every delta channel.

    ``matrix_basis`` reads deltas but writing it only touches the ordinary
    channels, so a delta left behind reappears immediately.
    """
    obj.delta_location = (0.0, 0.0, 0.0)
    obj.delta_rotation_euler = (0.0, 0.0, 0.0)
    obj.delta_rotation_quaternion = (1.0, 0.0, 0.0, 0.0)
    obj.delta_scale = (1.0, 1.0, 1.0)


def _restore_basis(obj, rest) -> bool:
    """Put ``obj`` back on ``rest``. Returns True if it actually moved.

    The delta channels are cleared first for the same reason attachments clear
    them: ``matrix_basis`` reads deltas, but writing it only touches the
    ordinary channels, so a delta left behind would reappear immediately.
    """
    if _matrices_match(obj.matrix_basis, rest) and _deltas_are_clear(obj):
        return False
    _clear_deltas(obj)
    obj.matrix_basis = rest
    return True


def _matrices_match(a, b, tolerance: float = 1e-6) -> bool:
    return all(
        abs(a[row][col] - b[row][col]) < tolerance
        for row in range(4)
        for col in range(4)
    )


def _deltas_are_clear(obj) -> bool:
    """Every delta channel, including the one only quaternion mode reads.

    All four have to be tested because _restore_basis clears all four: leaving
    delta_rotation_quaternion out meant an object could be reported as already
    in place while still carrying a delta that moves it.
    """
    return (
        tuple(obj.delta_location) == (0.0, 0.0, 0.0)
        and tuple(obj.delta_rotation_euler) == (0.0, 0.0, 0.0)
        and tuple(obj.delta_rotation_quaternion) == (1.0, 0.0, 0.0, 0.0)
        and tuple(obj.delta_scale) == (1.0, 1.0, 1.0)
    )


class KINEMA_OT_set_tcp(KinemaRigOperator):
    bl_idname = "kinema.set_tcp"
    bl_label = "Set Tool"
    bl_description = (
        "Place the tool-centre-point marker on a joint bone, offset by the rig's tool "
        "offset from that joint's mounting flange -- or its link frame where it has none"
    )

    bone: StringProperty(
        name="Bone",
        description="Joint bone to place the tool bone on. Empty uses the active bone",
        default="",
        options={"SKIP_SAVE"},
    )

    def execute(self, context: bpy.types.Context) -> set[str]:
        rig = active_rig(context)
        source = self._source_bone(context, rig, self.bone)
        if source is None:
            self.report(
                {"WARNING"},
                "Pick a bone in the Tool Centre Point panel, or make one active "
                "in Pose or Edit mode",
            )
            return {"CANCELLED"}
        # Joint bones and the Flange only. They are the ones a tool offset has a
        # zero on, so the only ones this can place a *tool frame* on -- and it
        # keeps the TCP off the IK control, which is the likeliest thing to be
        # selected in Pose mode once IK exists and which would leave the marker
        # riding the goal it is supposed to define.
        if not builder.carries_tool(source.bone):
            self.report({"WARNING"}, f"'{source.name}' is neither a joint bone nor the Flange")
            return {"CANCELLED"}

        previous_mode = context.object.mode if context.object else "OBJECT"
        previous_active = context.view_layer.objects.active
        context.view_layer.objects.active = rig
        if rig.mode != "OBJECT":
            bpy.ops.object.mode_set(mode="OBJECT")

        # Before the edit, not after: it ends on a depsgraph update. A TCP on a
        # link no compiled solver aims at yet needs one -- a JAX compile -- so live
        # IK solves on NumPy until the edit settles. On the same link, nothing:
        # the compiled solver does not depend on the tool offset.
        # The link it rides: the Flange's is its joint's.
        link = builder.ridden_link(source.bone)
        needs_compile = aims_at_tcp(rig) and not manager.has_compiled(rig, link)
        deferred_here = needs_compile and not manager.deferred(rig.name)
        if needs_compile:
            deferral.defer(rig)

        # Everything past this point runs with the rig made active and forced
        # into Object mode, so every exit has to put those back -- not just the
        # successful one. Cancelling used to leave the user in a different mode
        # on a different object, which is a worse outcome than the failure it
        # was reporting.
        #
        # Suspended: the mode switches update the depsgraph, and live IK would
        # solve half-way, dragging the arm to put the moved TCP on the old goal.
        result = {"CANCELLED"}
        try:
            with handlers.suspended():
                result = self._place(context, rig, source)
            return result
        finally:
            # A placement that did not happen has nothing to wait for. Only the
            # defer made here: one an earlier edit made is still that edit's.
            if deferred_here and "FINISHED" not in result:
                deferral.withdraw(rig)
            if previous_active is not None:
                context.view_layer.objects.active = previous_active
            if previous_mode != "OBJECT" and context.object is not None:
                try:
                    bpy.ops.object.mode_set(mode=previous_mode)
                except RuntimeError:
                    pass

    def _place(self, context: bpy.types.Context, rig, source) -> set[str]:
        # Computed before Edit mode, not inside it: Bone.matrix_local is not
        # live while the armature is open for editing, and the whole placement
        # hangs off it.
        target = self._tool_frame(rig, source)
        if target is None:
            self.report({"ERROR"}, f"'{source.name}' records no link frame")
            return {"CANCELLED"}
        length = source.bone.length or 0.05

        bpy.ops.object.mode_set(mode="EDIT")
        try:
            edit_bones = rig.data.edit_bones
            reference = edit_bones.get(source.name)
            if reference is None:
                self.report({"ERROR"}, f"'{source.name}' vanished from the armature")
                return {"CANCELLED"}

            # The rig's own tool bone, under the name it has: TCP on a rig from
            # before 0.7, rather than a second bone beside it.
            name = builder.tool_bone_name(rig)
            tcp = edit_bones.get(name) or edit_bones.new(name)
            # The same three lines the importer uses, against the same frame --
            # which is what makes re-setting the TCP land where it started
            # rather than rolling it onto the bone's own axes.
            origin = target.translation
            tcp.head = origin
            tcp.tail = origin + target.col[2].xyz.normalized() * length * 0.8
            tcp.align_roll(target.col[0].xyz)  # align_roll takes the desired Z
            tcp.parent = reference
            tcp.use_connect = False
        finally:
            bpy.ops.object.mode_set(mode="OBJECT")

        self._finish_tcp(rig, source)
        self.report({"INFO"}, f"Tool bone placed on '{source.name}'")
        return {"FINISHED"}

    @staticmethod
    def _tool_frame(rig, source):
        """Where the tool should sit: the link frame, then the rig's offset.

        The offset is read in the *link* frame rather than the bone's, so the
        numbers match a URDF ``<origin rpy="...">`` for the same tool.

        Zero means the mounting flange the description defines -- ``tool0``, Z
        out of the face -- so a TCP from a tool's CAD goes in as it is. On a joint
        with none, or on a rig built before it was recorded, zero is the joint's
        own link frame, and the importer seeds the distance to the deepest link
        into the offset instead. See ``builder.tool_zero_frame``.
        """
        link = builder.tool_zero_frame(source.bone)
        if link is None:
            return None
        offset = Matrix.Translation(
            Vector(getattr(rig, "kinema_tcp_offset", (0.0, 0.0, 0.0)))
        ) @ Euler(
            Vector(getattr(rig, "kinema_tcp_rpy", (0.0, 0.0, 0.0))), "XYZ"
        ).to_matrix().to_4x4()
        return link @ offset

    @staticmethod
    def _source_bone(context, rig, name: str = ""):
        """The bone to place the TCP on, in order of how explicit it is.

        No selection scan: ``Bone`` carries no selection flag at all in Blender
        5.x, and reading one is what made this operator raise an AttributeError
        every time it was used from Object mode.
        """
        if name:
            return rig.pose.bones.get(name)
        bone = context.active_pose_bone
        if bone is not None and bone.id_data is rig:
            return bone
        # In Edit mode this is an EditBone, which shares the bone's name.
        #
        # Checked against this rig's armature, not just resolved by name:
        # active_rig() will happily return a *selected* rig while a different
        # armature is the active object, and two robots in one scene very
        # often have a "joint3" each -- so a bare name lookup could move the
        # TCP on the rig the user is not looking at.
        active = getattr(context, "active_bone", None)
        if active is not None and active.id_data == rig.data:
            return rig.pose.bones.get(active.name)
        return None

    @staticmethod
    def _finish_tcp(rig, source) -> None:
        name = builder.tool_bone_name(rig)
        rig[builder.PROP_TCP_BONE] = name
        # The URDF link, not the bone name -- the panel labels this "Link:", and
        # the importer writes a link here, so writing a bone name made the two
        # disagree depending on how the TCP had last been placed. The mounting
        # flange where the joint has one, as the importer records it: the offset
        # is measured from there, not from the joint's own link.
        bone = source.bone
        rig[builder.PROP_TCP_LINK] = (
            bone.get(builder.PROP_MOUNT_LINK) or bone.get(builder.PROP_CHILD_LINK, source.name)
        )
        rig.kinema_tcp_parent = source.name

        armature = rig.data
        tcp_collection = builder.tool_collection(armature)
        bone = armature.bones.get(name)
        if tcp_collection is not None and bone is not None:
            tcp_collection.assign(bone)

        pose_bone = rig.pose.bones.get(name)
        if pose_bone is not None:
            from ..rig import widgets

            pose_bone.custom_shape = widgets.ensure_widgets()["tcp"]
            pose_bone.use_custom_shape_bone_size = True
            # A marker, not a control: M5 adds a separate movable IK target.
            pose_bone.lock_location = (True, True, True)
            pose_bone.lock_rotation = (True, True, True)
            pose_bone.lock_rotation_w = True
            pose_bone.lock_scale = (True, True, True)

        # Re-parenting the TCP re-roots the IK chain, but the bone keeps its
        # name, so get_solver's staleness check sees nothing wrong and would
        # happily go on driving the old chain. The demos only escaped this by
        # calling set_tcp before add_ik.
        #
        # Only the chain, though: the compiled solver depends on the model and the
        # link, not the tool offset, and throwing it away cost a compile per edit.
        manager.forget_chain(rig.name)
        handlers.reset(rig.name)
        # Redefining the tool does not move the robot: the goal comes to the TCP.
        snap_goal_to_tcp(rig)


def aims_at_tcp(rig) -> bool:
    """Whether ``rig`` has an IK target whose solver aims at the TCP."""
    ik_name = rig.get(builder.PROP_IK_BONE)
    tcp = builder.tool_bone_name(rig)
    return bool(ik_name) and ik_name in rig.pose.bones and manager.tip_bone(rig) == tcp


def snap_goal_to_tcp(rig) -> None:
    """Put the IK target on the TCP, which has just moved, if IK aims at it.

    Otherwise live IK would drag the arm to put the moved TCP back on the old goal.
    A keyed goal goes back to its keys on the next frame change: an animated path
    is the tool's path, and a new tool follows it.
    """
    if not aims_at_tcp(rig):
        return
    tip = manager.tip_bone(rig)
    if tip not in rig.pose.bones:
        return
    bpy.context.view_layer.update()
    rig.pose.bones[rig[builder.PROP_IK_BONE]].matrix = rig.pose.bones[tip].matrix.copy()
    bpy.context.view_layer.update()


# Its redo panel is an edit in progress: see ops/deferral.py.
deferral.adjustable("KINEMA_OT_set_tcp")


class KINEMA_OT_reset_tcp_offset(KinemaRigOperator):
    bl_idname = "kinema.reset_tcp_offset"
    bl_label = "Reset Tool Offset"
    bl_description = (
        "Zero the tool offset, putting the tool bone exactly on the selected joint's "
        "mounting flange -- or its link frame where it has none"
    )

    apply: BoolProperty(
        name="Re-place the Tool Bone",
        description="Move the marker straight away, rather than only clearing the fields",
        default=True,
        options={"SKIP_SAVE"},
    )

    def execute(self, context: bpy.types.Context) -> set[str]:
        rig = active_rig(context)
        rig.kinema_tcp_offset = (0.0, 0.0, 0.0)
        rig.kinema_tcp_rpy = (0.0, 0.0, 0.0)

        parent = rig.kinema_tcp_parent
        if self.apply and parent and parent in rig.pose.bones:
            return bpy.ops.kinema.set_tcp(bone=parent)

        self.report({"INFO"}, "Tool offset cleared")
        return {"FINISHED"}


classes = (
    KINEMA_OT_reset_pose,
    KINEMA_OT_key_joints,
    KINEMA_OT_reset_link_meshes,
    KINEMA_OT_meshes_to_file_origin,
    KINEMA_OT_set_tcp,
    KINEMA_OT_reset_tcp_offset,
)
