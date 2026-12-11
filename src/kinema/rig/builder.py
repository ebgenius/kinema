"""Build a Blender armature from a :class:`~.kinematics.RobotModel`.

The rig this produces is the whole point of Kinema, so the rules it follows are
worth stating plainly.

**One armature.** Not armatures parented to armatures. A robot is one rig.

**One bone per actuated joint, with local Y on the joint axis.** A Blender bone
rotates about its own Y, so aligning Y to the URDF axis makes a single rotation
channel *be* the joint value. Every other channel is locked. The bone therefore
cannot also point at its child link -- that is what a custom shape is for.
Because a bone's rest matrix composes with its parent exactly the way URDF
joint origins do, the resulting rest pose is URDF forward kinematics at q = 0,
to machine precision.

**Fixed joints get no bone.** They have no degree of freedom, so a bone for one
is inert clutter in an animator's channel box. Their transforms are folded into
whatever the fixed chain carries -- meshes and tool frames still land exactly
where the URDF says.

**Link meshes are parented rigidly to bones**, not skinned. Robot links are
rigid bodies: vertex weights and an armature modifier would be slower and would
invite deformation that no real robot does.

**Bones are sorted into collections** so an animator can hide the mechanism and
see only controls.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Vector

from ..io import meshes as mesh_io
from . import widgets
from .kinematics import JointSpec, RobotModel, mount_frames
from .materials import load_given_names, share_materials

#: Bone collection names, nested under a single "Kinema" parent.
COLLECTION_ROOT = "Kinema"
COLLECTION_FK = "FK"
COLLECTION_IK = "IK"
COLLECTION_TCP = "Tool"
COLLECTION_MECHANISM = "Mechanism"

#: Scene collections the link meshes go into, one per geometry kind, so either
#: can be hidden as a group. Prefixed with the robot's name when created:
#: Blender uniquifies collection names globally, so a bare "Visual" becomes
#: "Visual.001" the moment a second robot arrives.
COLLECTION_VISUAL = "Visual"
COLLECTION_COLLISION = "Collision"

ROOT_BONE = "Root"
TCP_BONE = "Tool"
#: The robot's mounting flange, between the joint the tool hangs off and the
#: Tool bone: where a tool is bolted on and its offset measured from. Rigs built
#: before it have none, and their Tool rides the joint bone.
FLANGE_BONE = "Flange"
#: What the tool bone, and its collection, were called before 0.7: a rig saved
#: then has them by this name.
LEGACY_TCP_NAME = "TCP"

#: Bone axes -> tool axes, as a change of basis.
#:
#: A bone's +Y is always head-to-tail, so a tool frame cannot sit in a bone's
#: own axes: it rides one permuted, with the tool's Z on the bone's Y. The
#: importer picks this permutation when it builds the TCP from a link frame
#: (tail along link Z, roll to link X); naming it here is what keeps every
#: other route to the same bone agreeing with that one.
#:
#: Columns are the tool axes expressed in bone coordinates, so
#: ``tool = bone_matrix @ BONE_TO_TOOL``.
BONE_TO_TOOL = Matrix(((0.0, 1.0, 0.0), (0.0, 0.0, 1.0), (1.0, 0.0, 0.0))).to_4x4()

#: Name of the constraint enforcing a joint's URDF limits.
LIMIT_CONSTRAINT = "Kinema Joint Limit"

#: Custom properties written onto each joint bone, so the rig is
#: self-describing: the solver and the FK panel read the URDF facts back off
#: the armature instead of needing the original file.
PROP_JOINT_NAME = "kinema_joint"
#: On a mimic joint's bone, in place of PROP_JOINT_NAME: its URDF joint name. Kept
#: apart so nothing that looks for joints -- IK chains, the Joints panel, Key All,
#: the API -- takes a bone a driver moves for one the user does.
PROP_MIMIC_JOINT = "kinema_mimic"
#: The joint a mimic bone follows, as its <mimic> names it, and how: value =
#: multiplier * its + offset. That joint may be a mimic itself.
PROP_MIMIC_OF = "kinema_mimic_of"
PROP_MIMIC_MULTIPLIER = "kinema_mimic_multiplier"
PROP_MIMIC_OFFSET = "kinema_mimic_offset"
PROP_JOINT_TYPE = "kinema_joint_type"
PROP_LOWER = "kinema_lower"
PROP_UPPER = "kinema_upper"
#: Fastest the joint may move, in rad/s or m/s. From the description's
#: <limit velocity>, or loaded later from a joint_limits.yaml. Absent when
#: neither gives one, and then the joint is never checked.
PROP_VELOCITY = "kinema_velocity"
#: How fast its speed may change, rad/s² or m/s². Only a joint_limits.yaml gives
#: one: URDF has no field for it. Checked like the velocity.
PROP_ACCELERATION = "kinema_acceleration"
#: How fast its acceleration may change, rad/s³ or m/s³, from a
#: joint_limits.yaml. Listed in the panel; not checked.
PROP_JERK = "kinema_jerk"
#: Most torque or force the joint's motor may exert, N·m or N. From <limit
#: effort>, MJCF's actuatorfrcrange, or a joint_limits.yaml. Shown, never
#: checked: that needs the robot's dynamics.
PROP_EFFORT = "kinema_effort"
#: Every per-joint motion limit, by the name joint_limits.yaml gives its kind.
LIMIT_PROPS = {
    "velocity": PROP_VELOCITY,
    "acceleration": PROP_ACCELERATION,
    "jerk": PROP_JERK,
    "effort": PROP_EFFORT,
}
PROP_AXIS = "kinema_axis"
#: The URDF link this joint moves, and the constant transform from the bone's
#: rest frame to that link's rest frame. PyRoki targets *links*, but Kinema's
#: bones are oriented on joint axes, so the two frames differ by a fixed
#: rotation. Storing it means IK still works after the .blend is reopened
#: somewhere the original URDF is not available.
PROP_CHILD_LINK = "kinema_child_link"
PROP_LINK_CORRECTION = "kinema_link_correction"
#: On a joint bone whose link carries a mounting flange (``tool0``, or ``flange``):
#: the 4x4 from the link frame to it, Z out of the face, and the link it is. A TCP
#: offset of zero is this frame -- see :func:`tool_zero_frame`. Rigs built before
#: it was recorded have neither, and keep measuring from the link frame.
PROP_MOUNT_FRAME = "kinema_mount_frame"
PROP_MOUNT_LINK = "kinema_mount_link"
#: On the Flange bone: marks it, whatever it is called. It also carries
#: ``PROP_MOUNT_LINK``, the link it marks: the flange's, or the joint's own where
#: the description has none.
PROP_FLANGE = "kinema_flange"

#: Marks the armature object itself as a Kinema rig.
PROP_IS_RIG = "kinema_rig"
PROP_ROBOT_NAME = "kinema_robot"
PROP_TCP_BONE = "kinema_tcp_bone"
PROP_TCP_LINK = "kinema_tcp_link"
#: Where this rig came from, so the solver can reload the description it needs.
#: ("file", <path to the URDF>) or ("mjcf", <path to the MJCF>). Rigs built by
#: 0.2.0 and earlier may also carry ("catalog", <key>); those can no longer be
#: reloaded -- see ``solver.manager._load_source_urdf``.
PROP_SOURCE_KIND = "kinema_source_kind"
PROP_SOURCE = "kinema_source"
#: The xacro arguments the description was rendered with, in `name:=value` form.
#: Stored because reloading needs them too: a rig built from a xacro that
#: requires an argument fails to reload without it, and the solver answers a
#: failed reload by dropping to the NumPy backend without saying so.
PROP_XACRO_ARGS = "kinema_xacro_args"
#: IK state, all stored on the rig so it survives save/reload.
PROP_IK_BONE = "kinema_ik_bone"
#: The swivel on a redundant arm: the bone an animator turns, the constrained
#: bone it rides on the shoulder-to-wrist line, and the three joint bones that
#: define that line and the elbow it swings. Only ever set on a chain with more
#: than six unheld joints -- see manager.RigSolver.elbow_goal.
PROP_SWIVEL_BONE = "kinema_swivel_bone"
PROP_SWIVEL_AXIS = "kinema_swivel_axis"
PROP_SWIVEL_SHOULDER = "kinema_swivel_shoulder"
PROP_ELBOW_JOINT = "kinema_elbow_joint"
PROP_SWIVEL_WRIST = "kinema_swivel_wrist"
SWIVEL_BONE = "Swivel"
SWIVEL_AXIS_BONE = "Swivel.axis"
#: External axes: a rail, turntable, positioner or tool spindle added after
#: import. Each is an ordinary joint bone, plus what it takes to remove it again.
#: How it is mounted: "BEFORE" (the robot rides it), "AFTER" (it rides the tool)
#: or "EXTERNAL" (it stands on its own).
PROP_EXTERNAL = "kinema_external"
#: 4x4, BEFORE only: how far the robot was moved to stand on the axis.
PROP_EXTERNAL_SHIFT = "kinema_external_shift"
#: 4x4, BEFORE only, in the axis's own frame: where the next axis added under the
#: robot stands -- just below this one's rail or base.
PROP_EXTERNAL_FOOTING = "kinema_external_footing"
#: AFTER only: the TCP's parent bone, offset and rotation before the axis took it.
PROP_EXTERNAL_TCP_PARENT = "kinema_external_tcp_parent"
PROP_EXTERNAL_TCP_OFFSET = "kinema_external_tcp_offset"
#: On a placeholder mesh: the axis bone it belongs to.
PROP_EXTERNAL_MESH = "kinema_external_mesh"
#: On the rig, 4x4: where the robot's base stands in armature space. Identity
#: until a BEFORE axis moves the robot.
PROP_ROBOT_BASE = "kinema_robot_base"
PROP_IK_ENABLED = "kinema_ik_enabled"
PROP_SOLVER_MODE = "kinema_solver_mode"

#: Written onto an attached object: the bone it rides, and what it was copied
#: from. Link visuals are bone-parented too, so without a marker there is no
#: way to tell a user's gripper from the robot's own casing.
PROP_ATTACHMENT = "kinema_attachment"
PROP_ATTACH_SOURCE = "kinema_attach_source"

#: Written onto each link mesh: the URDF link it draws, and the local matrix it
#: was built with. The matrix is what makes a stray grab undoable -- a link
#: mesh keeps its whole placement in its transform channels, so there is no
#: other copy of it anywhere. Doubles as the marker for "Kinema built this",
#: which the reset operator needs so it never touches a user's own object.
PROP_LINK_NAME = "kinema_link"
PROP_LINK_REST = "kinema_link_rest"
#: The transform baked into this mesh's *data* at import -- the visual origin,
#: the mesh scale and the file's own unit correction, multiplied. Its
#: inverse is the only route back to the coordinates the .dae or .stl was
#: authored in, which is what makes a link mesh editable and re-exportable as a
#: drop-in replacement for the file the URDF points at.
PROP_MESH_BAKE = "kinema_mesh_bake"
#: Which of a link's two geometries this object draws: "visual" or "collision".
#: They are built the same way and ride the same bones, so nothing else tells
#: them apart once they are in the scene.
PROP_GEOMETRY_KIND = "kinema_geometry"

KIND_VISUAL = "visual"
KIND_COLLISION = "collision"


@dataclass
class RigBuildOptions:
    #: Bone display length in metres. None picks one from the robot's size.
    bone_length: float | None = None
    enforce_limits: bool = True
    import_visuals: bool = True
    #: Load <collision> geometry too, into its own hidden collection. Off by
    #: default: it is a planner's view of the robot, not an animator's, and on
    #: a big cell it doubles the object count for something usually invisible.
    import_collisions: bool = False
    create_tcp: bool = True
    #: Link whose frame becomes the TCP. None picks the deepest link.
    tcp_link: str | None = None
    collection_name: str | None = None
    #: Which way up a .glb or .gltf mesh is written: "Z", as RViz on Jazzy and
    #: Gazebo read it and kinema_catalog writes it, or "Y", the glTF spec's.
    gltf_up_axis: str = "Z"


@dataclass
class RigBuildResult:
    armature_object: bpy.types.Object | None = None
    collection: bpy.types.Collection | None = None
    #: joint name -> bone name (identical today, but keep the indirection).
    joint_bones: dict[str, str] = field(default_factory=dict)
    #: mimic joint name -> bone name: bones a driver moves from the joint they follow.
    mimic_bones: dict[str, str] = field(default_factory=dict)
    #: Every mesh built, of either kind, so discard_rig can clean all of it up.
    mesh_objects: list[bpy.types.Object] = field(default_factory=list)
    visual_collection: bpy.types.Collection | None = None
    collision_collection: bpy.types.Collection | None = None
    tcp_link: str | None = None
    #: The Flange bone's name, and the link it marks; empty without one.
    flange_bone: str = ""
    flange_link: str = ""
    #: joint name -> its mounting flange, from kinematics.mount_frames.
    mounts: dict = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------
def _to_matrix(array: np.ndarray) -> Matrix:
    return Matrix([[float(v) for v in row] for row in array])


def _np4(matrix) -> np.ndarray:
    """mathutils.Matrix -> a plain 4x4 NumPy array."""
    return np.array([[matrix[r][c] for c in range(4)] for r in range(4)])


def _auto_bone_length(model: RobotModel) -> float:
    """Pick a display length proportional to the robot, clamped to sane bounds.

    Purely cosmetic -- bone length does not enter the kinematics, because every
    bone's head is placed absolutely and no bones are connected.
    """
    origins = np.array([frame[:3, 3] for frame in model.link_frames().values()])
    if len(origins) < 2:
        return 0.05
    extent = float(np.linalg.norm(origins.max(axis=0) - origins.min(axis=0)))
    return float(np.clip(extent * 0.09, 0.01, 0.20))


def _deepest_link(model: RobotModel) -> str:
    """The link furthest from the root by joint count -- a good default TCP."""
    depth = {model.root_link: 0}
    by_parent = model.joints_by_parent()
    stack = [model.root_link]
    while stack:
        parent = stack.pop()
        for joint in by_parent.get(parent, ()):
            depth[joint.child_link] = depth[parent] + 1
            stack.append(joint.child_link)
    return max(depth, key=lambda name: depth[name])


def _ensure_object_mode() -> None:
    if bpy.context.object is not None and bpy.context.object.mode != "OBJECT":
        bpy.ops.object.mode_set(mode="OBJECT")


def _activate(obj: bpy.types.Object) -> None:
    view_layer = bpy.context.view_layer
    for other in view_layer.objects:
        other.select_set(False)
    obj.select_set(True)
    view_layer.objects.active = obj


# --------------------------------------------------------------------------
# bone construction
# --------------------------------------------------------------------------
def _create_bones(
    armature_object: bpy.types.Object,
    model: RobotModel,
    options: RigBuildOptions,
    result: RigBuildResult,
) -> None:
    joint_frames = model.joint_frames()
    link_frames = model.link_frames()
    owner_of_link = model.nearest_actuated_ancestor(mimics=True)
    joint_by_name = {j.name: j for j in model.joints}
    mimics = model.mimic_sources()
    for name, leader in model.unresolved_mimics().items():
        result.warnings.append(
            f"{name}: its <mimic> follows '{leader}', which leads to no joint that "
            f"moves, so it has no bone and its link stays where it is"
        )
    length = options.bone_length or _auto_bone_length(model)

    _activate(armature_object)
    bpy.ops.object.mode_set(mode="EDIT")
    edit_bones = armature_object.data.edit_bones

    # Root control at the robot base.
    root = edit_bones.new(ROOT_BONE)
    root.head = Vector((0.0, 0.0, 0.0))
    root.tail = Vector((0.0, 0.0, length * 1.5))
    root.roll = 0.0

    boned = model.boned_joints
    for joint in boned:
        frame = joint_frames[joint.name]
        head = Vector(frame[:3, 3])
        # The joint axis, taken into world space. This becomes the bone's Y.
        axis_world = Vector(frame[:3, :3] @ joint.axis).normalized()

        bone = edit_bones.new(joint.name)
        bone.head = head
        bone.tail = head + axis_world * length
        # Roll only affects the bone's X/Z; point Z along the link's own Z so
        # the rig reads consistently with the URDF frames.
        bone.align_roll(Vector(frame[:3, 2]))
        (result.mimic_bones if joint.name in mimics else result.joint_bones)[
            joint.name
        ] = bone.name
    bones_of = {**result.joint_bones, **result.mimic_bones}

    # Parent each bone to the bone of its nearest actuated ancestor. Because
    # rest matrices are absolute, the relative offset Blender derives already
    # contains every intervening fixed joint.
    for joint in boned:
        bone = edit_bones[bones_of[joint.name]]
        owner = owner_of_link.get(joint.parent_link)
        parent_name = bones_of.get(owner) if owner else None
        bone.parent = edit_bones[parent_name] if parent_name else root
        # Never connect: a connected bone's head is pinned to its parent's
        # tail, which would drag every joint origin to the wrong place.
        bone.use_connect = False

    # TCP marker at the tool frame: on the mounting flange of the joint that
    # carries the deepest link, where it has one -- zero offset, Z out of the face
    # -- and otherwise on the deepest link itself. Not the deepest link by default
    # alone: a flange and a tool0 both hang off the last joint, at the same depth,
    # and whichever came first in the file won, axes and all.
    result.mounts = mount_frames(model)
    tcp_link = options.tcp_link or _deepest_link(model)
    # The flange is the actuated joints': a finger a mimic joint moves still hangs
    # off the arm's last joint, whose tool0 the tool goes on, as before mimics
    # had bones.
    actuated_owner = model.nearest_actuated_ancestor()
    mount = None if options.tcp_link else result.mounts.get(actuated_owner.get(tcp_link))
    if mount is not None:
        tcp_link = mount.link
    # On an actuated joint's bone, as before mimics had bones: IK chains are
    # made of joint bones, and one through a mimic's would solve as though its
    # finger never moved.
    owner = actuated_owner.get(tcp_link)
    parent_name = result.joint_bones.get(owner) if owner else None
    parent = edit_bones[parent_name] if parent_name else root
    if parent_name:
        # The Flange: that joint's mounting flange, Z out of the face, or its link
        # frame where the description has none -- where a tool offset of zero is,
        # as tool_zero_frame has it. Built with or without a tool bone: it marks
        # the robot, and a tool added later goes on it.
        carrier = joint_by_name[owner].child_link
        flange_mount = result.mounts.get(owner)
        at = link_frames[carrier]
        if flange_mount is not None:
            at = at @ flange_mount.transform
        flange = edit_bones.new(FLANGE_BONE)
        flange.head = Vector(at[:3, 3])
        # As the Tool bone is laid, so a frame reads the same off either.
        flange.tail = Vector(at[:3, 3]) + Vector(at[:3, 2]).normalized() * length * 0.5
        flange.align_roll(Vector(at[:3, 0]))
        flange.parent = parent
        flange.use_connect = False
        parent = flange
        result.flange_bone = flange.name
        result.flange_link = flange_mount.link if flange_mount is not None else carrier
    if options.create_tcp and tcp_link in link_frames:
        frame = link_frames[tcp_link]
        if mount is not None:
            carrier = joint_by_name[actuated_owner[tcp_link]].child_link
            frame = link_frames[carrier] @ mount.transform
        tcp = edit_bones.new(TCP_BONE)
        tcp.head = Vector(frame[:3, 3])
        # Tool frames point along their own +Z by ROS convention.
        tcp.tail = Vector(frame[:3, 3]) + Vector(frame[:3, 2]).normalized() * length * 0.8
        tcp.align_roll(Vector(frame[:3, 0]))
        tcp.parent = parent
        tcp.use_connect = False
        result.tcp_link = tcp_link

    bpy.ops.object.mode_set(mode="OBJECT")


def _setup_collections(armature: bpy.types.Armature, result: RigBuildResult) -> None:
    collections = armature.collections
    parent = collections.new(COLLECTION_ROOT)
    groups = {
        name: collections.new(name, parent=parent)
        for name in (COLLECTION_FK, COLLECTION_IK, COLLECTION_TCP, COLLECTION_MECHANISM)
    }

    for bone_name in result.joint_bones.values():
        groups[COLLECTION_FK].assign(armature.bones[bone_name])
    if ROOT_BONE in armature.bones:
        groups[COLLECTION_FK].assign(armature.bones[ROOT_BONE])
    # Not controls: a driver moves them. With the mechanism, out of the way.
    for bone_name in result.mimic_bones.values():
        groups[COLLECTION_MECHANISM].assign(armature.bones[bone_name])
    if TCP_BONE in armature.bones:
        groups[COLLECTION_TCP].assign(armature.bones[TCP_BONE])
    if result.flange_bone:
        groups[COLLECTION_TCP].assign(armature.bones[result.flange_bone])

    # IK starts empty and hidden; M5 populates it.
    groups[COLLECTION_IK].is_visible = False
    groups[COLLECTION_MECHANISM].is_visible = False


def _setup_pose_bones(
    armature_object: bpy.types.Object,
    model: RobotModel,
    options: RigBuildOptions,
    result: RigBuildResult,
) -> None:
    pose = armature_object.pose
    joint_by_name = {j.name: j for j in model.joints}
    link_frames = model.link_frames()
    shapes = widgets.ensure_widgets()

    for joint_name, bone_name in result.joint_bones.items():
        joint: JointSpec = joint_by_name[joint_name]
        pose_bone = pose.bones[bone_name]
        limits = (joint.lower, joint.upper) if joint.has_limits else None
        if options.enforce_limits and limits is not None:
            _warn_if_zero_is_forbidden(joint, result)
        configure_joint_bone(
            pose_bone, revolute=joint.is_revolute,
            limits=limits if options.enforce_limits else None,
        )
        write_joint_props(
            pose_bone.bone,
            joint_name=joint.name,
            joint_type=joint.joint_type,
            axis=joint.axis,
            limits=limits,
            velocity=joint.velocity,
            child_link=joint.child_link,
            link_frame=link_frames[joint.child_link],
            acceleration=joint.acceleration,
            jerk=joint.jerk,
            effort=joint.effort,
        )
        mount = result.mounts.get(joint.name)
        if mount is not None:
            pose_bone.bone[PROP_MOUNT_FRAME] = [float(v) for v in mount.transform.flatten()]
            pose_bone.bone[PROP_MOUNT_LINK] = mount.link

    bones_of = {**result.joint_bones, **result.mimic_bones}

    def rest_of(joint) -> float:
        """Where ``joint`` stands with every joint the user moves at zero, through
        the limits the rig enforces: a mimic at what its leader's rest gives."""
        value = 0.0
        if joint.mimic_joint is not None:
            leader = joint_by_name[joint.mimic_joint]
            read = rest_of(leader)
            if _read_as_a_turn(leader, options):
                # Its driver reads a turn off a matrix: wrapped, as drive_mimic says.
                read = (read + math.pi) % (2.0 * math.pi) - math.pi
            value = joint.mimic_multiplier * read + joint.mimic_offset
        if options.enforce_limits and joint.has_limits:
            value = min(max(value, joint.lower), joint.upper)
        return value

    for joint_name, bone_name in result.mimic_bones.items():
        joint = joint_by_name[joint_name]
        pose_bone = pose.bones[bone_name]
        limits = (joint.lower, joint.upper) if joint.has_limits else None
        # The joint its <mimic> names, a mimic or not: the driver reads it where it
        # stands, so a limit on the way is kept rather than folded away.
        leader = joint_by_name[joint.mimic_joint]
        if options.enforce_limits and limits is not None:
            leader_rest = rest_of(leader)
            _warn_if_zero_is_forbidden(
                joint, result, rest=joint.mimic_multiplier * leader_rest + joint.mimic_offset
            )
        configure_joint_bone(
            pose_bone, revolute=joint.is_revolute,
            limits=limits if options.enforce_limits else None,
        )
        write_joint_props(
            pose_bone.bone,
            joint_name=joint.name,
            joint_type=joint.joint_type,
            axis=joint.axis,
            limits=limits,
            velocity=joint.velocity,
            child_link=joint.child_link,
            link_frame=link_frames[joint.child_link],
            acceleration=joint.acceleration,
            jerk=joint.jerk,
            effort=joint.effort,
            mimic=(leader.name, joint.mimic_multiplier, joint.mimic_offset),
        )
        drive_mimic(
            armature_object, pose_bone,
            leader=bones_of[leader.name], leader_revolute=leader.is_revolute,
            revolute=joint.is_revolute, multiplier=joint.mimic_multiplier,
            offset=joint.mimic_offset,
            leader_limits=(
                (leader.lower, leader.upper)
                if options.enforce_limits and leader.has_limits else None
            ),
        )

    if ROOT_BONE in pose.bones:
        root = pose.bones[ROOT_BONE]
        root.rotation_mode = "QUATERNION"
        root.custom_shape = shapes["root"]
        root.use_custom_shape_bone_size = True

    if TCP_BONE in pose.bones:
        tcp = pose.bones[TCP_BONE]
        tcp.rotation_mode = "QUATERNION"
        tcp.custom_shape = shapes["tcp"]
        tcp.use_custom_shape_bone_size = True
        # The TCP marker reports where the tool *is*; it is not a control.
        # M5 adds a separate, movable IK target.
        tcp.lock_location = (True, True, True)
        tcp.lock_rotation = (True, True, True)
        tcp.lock_rotation_w = True
        tcp.lock_scale = (True, True, True)

    if result.flange_bone:
        flange = pose.bones[result.flange_bone]
        flange.bone[PROP_FLANGE] = True
        flange.bone[PROP_MOUNT_LINK] = result.flange_link
        flange.rotation_mode = "QUATERNION"
        flange.custom_shape = shapes["flange"]
        flange.use_custom_shape_bone_size = True
        # Fixed to its joint, as the flange is: nothing to pose.
        flange.lock_location = (True, True, True)
        flange.lock_rotation = (True, True, True)
        flange.lock_rotation_w = True
        flange.lock_scale = (True, True, True)


def configure_joint_bone(pose_bone, *, revolute: bool, limits) -> None:
    """Channels, locks, widget and limit constraint for one joint bone.

    Shared by the importer and by external axes, so an axis added later behaves
    exactly like an imported joint. ``limits`` is ``(lower, upper)``, or None for
    no constraint.
    """
    shapes = widgets.ensure_widgets()
    # Y first, so the meaningful channel is the one an animator reaches for.
    pose_bone.rotation_mode = "YXZ"
    if revolute:
        pose_bone.lock_location = (True, True, True)
        pose_bone.lock_rotation = (True, False, True)
        pose_bone.lock_scale = (True, True, True)
        pose_bone.custom_shape = shapes["revolute"]
    else:  # prismatic
        pose_bone.lock_location = (True, False, True)
        pose_bone.lock_rotation = (True, True, True)
        pose_bone.lock_scale = (True, True, True)
        pose_bone.custom_shape = shapes["prismatic"]
    pose_bone.use_custom_shape_bone_size = True

    if limits is None:
        return
    lower, upper = (float(v) for v in limits)
    if revolute:
        constraint = pose_bone.constraints.new("LIMIT_ROTATION")
        constraint.use_limit_y = True
    else:
        constraint = pose_bone.constraints.new("LIMIT_LOCATION")
        constraint.use_min_y = True
        constraint.use_max_y = True
    constraint.min_y = lower
    constraint.max_y = upper
    constraint.name = LIMIT_CONSTRAINT
    constraint.owner_space = "LOCAL"


def write_joint_props(
    bone, *, joint_name: str, joint_type: str, axis, limits, velocity, child_link: str,
    link_frame, acceleration=None, jerk=None, effort=None, mimic=None,
) -> None:
    """The facts a joint bone carries, so the rig describes itself.

    The FK panel and the solver read these back rather than requiring the
    original URDF alongside the .blend. ``link_frame`` is the joint's child link
    at rest, in armature space; what is stored is the constant bone -> link
    correction, which lets the solver turn a bone-space goal into the link-space
    goal PyRoki expects.

    ``mimic``, ``(joint, multiplier, offset)`` as its <mimic> gives them, makes it
    a mimic joint's bone: named by PROP_MIMIC_JOINT rather than PROP_JOINT_NAME,
    with what it follows.
    """
    if mimic is None:
        bone[PROP_JOINT_NAME] = joint_name
    else:
        leader, multiplier, offset = mimic
        bone[PROP_MIMIC_JOINT] = joint_name
        bone[PROP_MIMIC_OF] = leader
        bone[PROP_MIMIC_MULTIPLIER] = float(multiplier)
        bone[PROP_MIMIC_OFFSET] = float(offset)
    bone[PROP_JOINT_TYPE] = joint_type
    bone[PROP_AXIS] = [float(v) for v in axis]
    if limits is not None:
        bone[PROP_LOWER] = float(limits[0])
        bone[PROP_UPPER] = float(limits[1])
    # Independent of the range: a continuous joint has no range, but a motor
    # still has a top speed, and URDF gives it one. The same goes for the rest.
    for prop, value in (
        (PROP_VELOCITY, velocity),
        (PROP_ACCELERATION, acceleration),
        (PROP_JERK, jerk),
        (PROP_EFFORT, effort),
    ):
        if value is not None:
            bone[prop] = float(value)
    bone[PROP_CHILD_LINK] = child_link
    correction = np.linalg.inv(_np4(bone.matrix_local)) @ np.asarray(link_frame, dtype=float)
    bone[PROP_LINK_CORRECTION] = [float(v) for v in correction.flatten()]


def _warn_if_zero_is_forbidden(
    joint: JointSpec, result: RigBuildResult, rest: float = 0.0
) -> None:
    """Say so when the URDF's own zero configuration breaks a joint's limits.

    ``rest`` is where the joint stands in that configuration: zero for a joint
    the user moves, and for a mimic what its driver gives with its leader at rest.

    Real robots have axes that cannot reach zero -- a KUKA quantec's A2 is
    limited to [-140 deg, -5 deg] -- and a URDF records that faithfully. Kinema
    keeps the rest pose at URDF FK for q = 0 regardless, because the whole rig
    and the solver bridge are built on that identity, so the limit constraint
    moves the robot off its rest pose the moment the depsgraph runs. That is
    the honest result, but it is confusing to arrive at silently: the robot
    does not stand where the description says it does, and Rest Pose cannot
    make it.
    """
    if joint.lower <= rest <= joint.upper:
        return
    nearest = joint.lower if joint.lower > rest else joint.upper
    result.warnings.append(
        f"{joint.name}: the URDF's zero pose puts it at {rest:.4g}, outside its limits "
        f"[{joint.lower:.4g}, {joint.upper:.4g}], so the rig rests at "
        f"{nearest:.4g} instead. Import with \"Enforce Joint Limits\" off to "
        f"see the URDF's own zero pose."
    )


# --------------------------------------------------------------------------
# visual meshes
# --------------------------------------------------------------------------
def _geometry_of(link, kind: str) -> list:
    """A link's visuals or its collisions, whichever this pass is loading."""
    return link.visuals if kind == KIND_VISUAL else link.collisions


def _attach_visuals_iter(
    armature_object: bpy.types.Object,
    model: RobotModel,
    result: RigBuildResult,
    kinds: tuple[str, ...] = (KIND_VISUAL,),
    gltf_up_axis: str = "Z",
):
    """Load link geometry, yielding ``(done, total)`` per element loaded.

    This is the seam that lets an operator spread mesh loading over several
    modal ticks. Mesh import cannot leave the main thread -- ``bpy`` is not
    thread-safe -- so keeping Blender's event loop alive means returning to it
    periodically, and that means the work has to be resumable.

    ``kinds`` says which of a link's two geometries to load. Each goes into its
    own collection so an animator can hide the hulls and see the robot, or hide
    the robot and check the hulls. Both are counted into one ``total``, because
    a progress bar that restarts half way through is worse than no bar.
    """
    link_frames = model.link_frames()
    owner_of_link = model.nearest_actuated_ancestor(mimics=True)
    bones_of = {**result.joint_bones, **result.mimic_bones}

    #: (object, placement, owning bone, link it draws), filled as meshes load
    #: and drained by the two-pass parent-then-place block at the end.
    pending: list[tuple[bpy.types.Object, Matrix, str, str]] = []
    material_cache: dict[tuple, bpy.types.Material] = {}
    #: Each imported material's name -> the name its mesh file gave it.
    given: dict[str, str | None] = {}
    #: The material names each mesh file gives, read once per file.
    names_in: dict[str, Counter | None] = {}
    total = sum(
        len(_geometry_of(link, kind))
        for link in model.links.values()
        for kind in kinds
    )
    done = 0

    for kind in kinds:
        collection = _geometry_collection(kind, result)
        for link_name, link in model.links.items():
            geometry = _geometry_of(link, kind)
            if not geometry:
                continue
            owner_joint = owner_of_link.get(link_name)
            bone_name = bones_of.get(owner_joint) if owner_joint else ROOT_BONE

            for index, visual in enumerate(geometry):
                label = visual.name or (
                    link_name if index == 0 else f"{link_name}.{index:03d}"
                )
                done += 1
                try:
                    if visual.mesh_path:
                        path = str(visual.mesh_path)
                        unread = None
                        if path not in names_in:
                            names_in[path] = None
                            if Path(path).suffix.lower() in mesh_io.NAMING_SUFFIXES:
                                try:
                                    names_in[path] = mesh_io.material_names(path)
                                except mesh_io.UnreadableNames as exc:
                                    unread = (
                                        f"{Path(path).name}: its material names couldn't "
                                        f"be read ({exc}), so its materials may not be "
                                        "one per finish"
                                    )
                        objects, named_as = load_given_names(
                            partial(
                                mesh_io.load_mesh, path, collection=collection, name=label,
                                gltf_up_axis=gltf_up_axis,
                            ),
                            names_in[path],
                        )
                        given.update(named_as)
                        # Said only of a file that loads: one that doesn't has its own.
                        if unread:
                            result.warnings.append(unread)
                    else:
                        shape, params = visual.primitive
                        objects = mesh_io.make_primitive(
                            shape, params, collection=collection, name=label
                        )
                except mesh_io.MeshLoadError as exc:
                    result.warnings.append(str(exc))
                    # Yield before continuing: a robot whose meshes are all
                    # missing would otherwise run the whole loop in one tick.
                    yield done, total
                    continue

                # The object transform is the *link frame alone*. Everything
                # else -- the <visual origin>, the <mesh scale>, the file's own
                # correction -- goes into the geometry just below, which is what
                # puts the object's origin on the link frame rather than out in
                # space.
                world = _to_matrix(link_frames[link_name])
                origin = _to_matrix(visual.origin)
                for obj in objects:
                    if visual.material_color and not obj.data.materials:
                        obj.data.materials.append(
                            _link_material(visual.material_color, material_cache)
                        )
                    # Read now, while the object is still unparented: after
                    # parenting, matrix_world is the bone frame and the file's
                    # own correction is no longer recoverable from it.
                    baked = _bake_local_transform(
                        obj, origin, visual.scale, obj.matrix_world.copy()
                    )
                    obj[PROP_MESH_BAKE] = [float(v) for v in _np4(baked).flatten()]
                    obj[PROP_GEOMETRY_KIND] = kind
                    if kind == KIND_COLLISION:
                        # Wire, so a hull switched on over the robot reads as
                        # the coarse envelope it is rather than as more casing.
                        obj.display_type = "WIRE"
                    pending.append((obj, world, bone_name, link_name))
                    result.mesh_objects.append(obj)
                yield done, total

    share_materials(result.mesh_objects, given)

    # Placed against each bone's *rest* matrix, not by assigning matrix_world.
    #
    # That setter solves the local transform against the parent bone's
    # evaluated pose -- constraints included -- and the limit constraints are
    # already on by this point. For a URDF whose zero configuration its own
    # limits forbid, which every KUKA quantec is (joint_2 is limited to
    # [-140 deg, -5 deg]), the depsgraph has already moved the bones off the
    # rest pose, and matrix_world would derive a basis that cancels exactly
    # that: meshes left at q = 0 while their bones sat 5 deg up-chain, baked in
    # permanently and recorded as the rest placement.
    #
    # Blender parents to the bone's TAIL, which is the translation undone here
    # -- the same offset ops/attach.py cancels with matrix_parent_inverse.
    # Reading the rest length is safe because joint bones are scale-locked, so
    # the posed tail sits exactly bone.length from the head.
    #
    # Deliberately not yielded: it is arithmetic, and splitting a loop this
    # short across ticks costs more than it saves.
    for obj, _, bone_name, _ in pending:
        obj.parent = armature_object
        obj.parent_type = "BONE"
        obj.parent_bone = bone_name
    # Cached per bone, not per object: one .dae routinely yields a mesh per
    # material, so a KR120's seven links arrive as forty-two objects sharing
    # seven frames.
    into_rest_frame: dict[str, Matrix] = {}
    for obj, world, bone_name, link_name in pending:
        rest_frame = into_rest_frame.get(bone_name)
        if rest_frame is None:
            bone = armature_object.data.bones[bone_name]
            rest_frame = (
                armature_object.matrix_world
                @ bone.matrix_local
                @ Matrix.Translation((0.0, bone.length, 0.0))
            ).inverted_safe()
            into_rest_frame[bone_name] = rest_frame
        obj.matrix_parent_inverse = Matrix.Identity(4)
        obj.matrix_basis = rest_frame @ world
        _record_link_rest(obj, link_name)
    # Writing a basis leaves matrix_world stale until something evaluates the
    # depsgraph, and a caller reading it straight after a build would get the
    # identity. One update for the whole rig, which is what the old
    # assign-matrix_world path was already paying for.
    bpy.context.view_layer.update()


def _bake_local_transform(
    obj: bpy.types.Object, origin: Matrix, scale, correction: Matrix
) -> Matrix:
    """Move everything below the link frame into the geometry. Returns it.

    Three things describe the mesh relative to its link rather than where the
    link goes: the URDF's ``<visual><origin>`` and ``<mesh scale>``, and
    whatever correction the file itself called for -- a COLLADA's unit scale,
    which io/dae.py leaves in ``matrix_world`` because that is the only place
    it can. All three act before the link frame, so baking them into
    the vertices is exactly equivalent to multiplying them into the placement,
    and leaves the link frame alone as the object's transform.

    That last part is the point of including the origin. A URDF is free to
    author every mesh in one shared frame and correct with a large origin --
    the KUKA quantec descriptions do, and their link_3 through link_6 landed
    with object origins at (1.15, 0, -1.15), metres underground and nowhere
    near their geometry. Blender draws a parent relationship line from an
    object's origin, so the viewport filled with dashed lines converging on a
    point under the floor, and selecting a link put its origin gizmo somewhere
    unrelated to the part. With the origin baked in, the object sits on the
    link frame, which for an actuated link is the bone's own head.

    Baking also buys what it always did. The object comes out at a scale of
    1 -- scale parked in a transform channel is invisible until something works
    in object space, and then modifiers, physics and exporters that do not bake
    transforms all quietly use the unscaled mesh. And the file's correction
    stops being something the placement can overwrite, which is exactly how
    millimetre COLLADA meshes were arriving a thousand times too large.

    The returned matrix is recorded on the object: it is the only surviving
    record of the file's own coordinates, which is what "Meshes at File Origin"
    puts the geometry back into for editing and re-export.

    Safe against shared geometry: load_mesh runs once per <visual> and every
    importer path creates its own datablock.
    """
    factors = Vector(tuple(float(v) for v in scale))
    local = origin @ Matrix.Diagonal(factors).to_4x4() @ correction
    if local == Matrix.Identity(4):
        return local
    # Shape keys too: a glTF morph target comes in as them, and Blender draws
    # the mesh they make, which would otherwise stay where the file put it.
    obj.data.transform(local, shape_keys=True)
    # A negative determinant mirrors the mesh -- a negative <mesh scale>, which
    # symmetric robots use to reuse one file for a left and a right part.
    # Mirroring reverses winding, so the normals have to come back with it.
    if local.to_3x3().determinant() < 0.0:
        obj.data.flip_normals()
    return local


def _geometry_collection(kind: str, result: RigBuildResult) -> bpy.types.Collection:
    """The collection this kind of geometry goes in, made on first use.

    Lazily, so a robot with no ``<collision>`` -- or one imported without
    them -- does not get an empty Collision collection sitting in its outliner.
    """
    made = (
        result.visual_collection
        if kind == KIND_VISUAL
        else result.collision_collection
    )
    if made is not None:
        return made

    parent = result.collection
    label = COLLECTION_VISUAL if kind == KIND_VISUAL else COLLECTION_COLLISION
    # Prefixed with the robot's name: Blender uniquifies collection names
    # globally, so two robots would otherwise give "Visual" and "Visual.001".
    collection = bpy.data.collections.new(f"{parent.name} {label}")
    parent.children.link(collection)

    if kind == KIND_VISUAL:
        result.visual_collection = collection
    else:
        result.collision_collection = collection
        collection.hide_render = True
    return collection


def _hide_collision_collection(result: RigBuildResult) -> None:
    """Close the eye on the collision collection, if there is one.

    Blender offers three ways to hide a collection, and only one of them is
    the right one here. Measured on 5.2 by hiding a collection each way, then
    posing the rig and asking whether the hidden mesh followed its bone:

    ===================================  =========  ==============
    toggle                               follows?   in depsgraph?
    ===================================  =========  ==============
    ``LayerCollection.hide_viewport``    yes        yes
    ``Collection.hide_viewport``         no         no
    ``LayerCollection.exclude``          no         no
    ===================================  =========  ==============

    So the eye -- ``LayerCollection.hide_viewport`` -- is the one to use: it
    hides without dropping the objects from evaluation. The monitor icon
    beside it in the outliner is ``Collection.hide_viewport``, which lives on
    the datablock and disables the collection for every view layer at once,
    and the checkbox is ``LayerCollection.exclude``. Either of those would
    leave the hulls' world matrices stale and wrong the moment a user switched
    them on, which for geometry Kinema has just placed is a poor way to start.

    Called after the build's own ``view_layer.update()``, so the layer tree is
    in sync and this is a lookup rather than a race. Missing it costs the user
    one click, so a robot that somehow has no matching layer is left alone.
    """
    target = result.collision_collection
    if target is None:
        return
    stack = list(bpy.context.view_layer.layer_collection.children)
    while stack:
        layer = stack.pop()
        if layer.collection == target:
            layer.hide_viewport = True
            return
        stack.extend(layer.children)


def _record_link_rest(obj: bpy.types.Object, link_name: str) -> None:
    """Remember where this mesh belongs, so a stray grab can be undone.

    A link mesh's whole placement lives in its transform channels -- unlike an
    attachment, nothing is held in ``matrix_parent_inverse`` -- so G/R/S
    overwrites the only copy of it, and nothing on the rig is enough to
    recompute it. The basis is stored rather than the world matrix because the
    rig is at rest here: a basis stays correct at any pose.
    """
    obj[PROP_LINK_NAME] = link_name
    obj[PROP_LINK_REST] = [float(v) for v in _np4(obj.matrix_basis).flatten()]
    # Locked so the accident is harder to have in the first place. The reset
    # operator exists because a lock can be cleared, and because rigs built
    # before this was recorded are already disturbed.
    obj.lock_location = (True, True, True)
    obj.lock_rotation = (True, True, True)
    obj.lock_rotation_w = True
    obj.lock_scale = (True, True, True)


def _link_material(rgba, cache) -> bpy.types.Material:
    key = tuple(round(float(c), 4) for c in rgba)
    if key in cache:
        return cache[key]
    material = bpy.data.materials.new(name="kinema_link")
    if material.node_tree is None and hasattr(material, "use_nodes"):
        material.use_nodes = True
    bsdf = material.node_tree.nodes.get("Principled BSDF") if material.node_tree else None
    if bsdf is not None:
        bsdf.inputs["Base Color"].default_value = key
        if key[3] < 1.0:
            bsdf.inputs["Alpha"].default_value = key[3]
        material.roughness = bsdf.inputs["Roughness"].default_value
    # Solid view draws this, not the nodes.
    material.diffuse_color = key
    cache[key] = material
    return material


# --------------------------------------------------------------------------
# entry point
# --------------------------------------------------------------------------
def build_rig(
    model: RobotModel,
    options: RigBuildOptions | None = None,
) -> RigBuildResult:
    """Create the armature and geometry for ``model`` in the current scene."""
    steps = build_rig_iter(model, options)
    while True:
        try:
            next(steps)
        except StopIteration as stop:
            return stop.value


def build_rig_iter(
    model: RobotModel,
    options: RigBuildOptions | None = None,
    result: RigBuildResult | None = None,
):
    """Generator form of :func:`build_rig`, for building across modal ticks.

    Yields ``(done, total)`` visuals and returns the :class:`RigBuildResult`
    (via ``StopIteration.value``). Pass ``result`` to keep a handle on the
    partial rig while it is being built, so a cancelled build can delete what
    already exists.

    Only mesh loading is chunked. Bone construction is not: it toggles Edit
    Mode, and leaving the file in Edit Mode across a tick -- while the operator
    is passing events through and the user still has control -- is a real
    corruption path. It touches no files and is fast.
    """
    options = options or RigBuildOptions()
    result = result if result is not None else RigBuildResult()

    _ensure_object_mode()

    name = options.collection_name or model.name
    collection = bpy.data.collections.new(name)
    bpy.context.scene.collection.children.link(collection)
    result.collection = collection

    armature = bpy.data.armatures.new(f"{name}_armature")
    armature_object = bpy.data.objects.new(name, armature)
    collection.objects.link(armature_object)
    result.armature_object = armature_object

    armature_object[PROP_IS_RIG] = True
    armature_object[PROP_ROBOT_NAME] = model.name

    _create_bones(armature_object, model, options, result)
    _setup_collections(armature, result)
    _setup_pose_bones(armature_object, model, options, result)

    if result.flange_bone:
        # Where a tool bone goes when one is added: Set TCP's parent field.
        armature_object.kinema_tcp_parent = result.flange_bone
    if result.tcp_link:
        armature_object[PROP_TCP_BONE] = TCP_BONE
        armature_object[PROP_TCP_LINK] = result.tcp_link
        # Seed the panel's parent field and tool offset from what was actually
        # built, so a freshly imported rig arrives with them filled in.
        #
        # The offset is rarely zero, and that is the point: the tool frame is
        # the *deepest* link, which usually sits behind one or more fixed joints
        # from the last actuated one. Fixed joints get no bone, so that distance
        # is invisible on the rig -- recording it here is what puts it in front
        # of the user, and what lets "Update TCP" reproduce the import exactly
        # rather than snapping the marker back to the flange.
        tcp_bone = armature.bones.get(TCP_BONE)
        if tcp_bone is not None and tcp_bone.parent is not None:
            armature_object.kinema_tcp_parent = tcp_bone.parent.name
            flange = tool_zero_frame(tcp_bone.parent)
            if flange is not None:
                offset = flange.inverted_safe() @ tcp_bone.matrix_local @ BONE_TO_TOOL
                armature_object.kinema_tcp_offset = offset.translation
                armature_object.kinema_tcp_rpy = offset.to_euler("XYZ")

    kinds = tuple(
        kind
        for kind, wanted in (
            (KIND_VISUAL, options.import_visuals),
            (KIND_COLLISION, options.import_collisions),
        )
        if wanted
    )
    if kinds:
        yield from _attach_visuals_iter(
            armature_object, model, result, kinds, options.gltf_up_axis
        )
        _hide_collision_collection(result)

    # Bones in front of geometry, which is what you want when the controls are
    # small dials buried inside a robot's own casing.
    armature.display_type = "OCTAHEDRAL"
    armature_object.show_in_front = True

    _activate(armature_object)
    return result


def discard_rig(result: RigBuildResult) -> None:
    """Delete a partially built rig, for a cancelled or failed build.

    Meshes first, then the armature, then the collections: removing a
    collection that still owns objects orphans them in ``bpy.data`` rather than
    freeing them. Same reason the geometry collections go before their parent.
    """
    for obj in list(result.mesh_objects):
        if obj is not None and obj.name in bpy.data.objects:
            bpy.data.objects.remove(obj, do_unlink=True)
    armature_object = result.armature_object
    if armature_object is not None and armature_object.name in bpy.data.objects:
        armature = armature_object.data
        bpy.data.objects.remove(armature_object, do_unlink=True)
        if armature is not None and armature.users == 0:
            bpy.data.armatures.remove(armature)
    for collection in (
        result.visual_collection,
        result.collision_collection,
        result.collection,
    ):
        if collection is not None and collection.name in bpy.data.collections:
            bpy.data.collections.remove(collection)


def tool_bone_name(rig) -> str:
    """The name of ``rig``'s tool bone: the one it records, or, where it records
    none, the bone a new rig has -- or the one a rig from before 0.7 has, called
    TCP then."""
    recorded = rig.get(PROP_TCP_BONE)
    if recorded:
        return str(recorded)
    bones = rig.data.bones if getattr(rig, "data", None) is not None else ()
    if TCP_BONE not in bones and LEGACY_TCP_NAME in bones:
        return LEGACY_TCP_NAME
    return TCP_BONE


def tool_collection(armature):
    """``armature``'s bone collection for the tool bone, under either name, or None."""
    return next(
        (
            c for c in armature.collections_all
            if c.name in (COLLECTION_TCP, LEGACY_TCP_NAME)
        ),
        None,
    )


def is_kinema_rig(obj: bpy.types.Object | None) -> bool:
    return bool(
        obj is not None and obj.type == "ARMATURE" and obj.get(PROP_IS_RIG, False)
    )


def channel_of(revolute: bool) -> str:
    """The pose channel a joint bone moves on, at index 1: its Y, the joint axis."""
    return "rotation_euler" if revolute else "location"


def _read_as_a_turn(leader: JointSpec, options: RigBuildOptions) -> bool:
    """Whether a mimic's driver reads ``leader`` off its evaluated transform -- a
    turn wrapped to half a turn either way -- as :func:`drive_mimic` decides."""
    return (
        options.enforce_limits
        and leader.has_limits
        and leader.is_revolute
        and -math.pi <= leader.lower
        and leader.upper <= math.pi
    )


def drive_mimic(
    armature_object, pose_bone, *, leader: str, leader_revolute: bool, revolute: bool,
    multiplier: float, offset: float, leader_limits=None,
) -> None:
    """Move ``pose_bone``'s joint channel by a driver on the ``leader`` bone's:
    ``multiplier * value + offset``, as URDF's <mimic> says.

    The value is where the leader stands. One limited by ``leader_limits`` within
    half a turn either way -- every joint that slides, most that turn -- is read from
    its evaluated transform, in its own space, after its constraints: Blender's own
    limit, cyclic for a turn, and whatever has become of the constraint since,
    rather than a copy of it. A leader that is a mimic itself is read the same way,
    so a limit partway down a chain of mimics holds.

    A turn read off a matrix is wrapped to half a turn either way, though, so a
    leader whose limits reach past that -- a 350-degree wrist -- or that has none, a
    continuous joint, is read off its channel instead, keeping its turns. Limited to
    less than a whole turn, it is held there in the expression as Blender's Limit
    Rotation holds it, around the circle (``solver.chain.held_turn_expression``). A whole
    turn or more, Blender holds nothing.

    A driver, not Kinema code: Blender keeps it right in FK, IK, playback, a bake
    and a render, with nothing of Kinema's running. Its expression is one Blender
    evaluates without Python, so it runs where scripts may not. Every channel is
    locked, since a driver overwrites whatever is typed in.
    """
    pose_bone.lock_location = (True, True, True)
    pose_bone.lock_rotation = (True, True, True)
    pose_bone.lock_rotation_w = True
    pose_bone.lock_scale = (True, True, True)
    path = f'pose.bones["{bpy.utils.escape_identifier(pose_bone.name)}"].{channel_of(revolute)}'
    armature_object.driver_remove(path, 1)
    fcurve = armature_object.driver_add(path, 1)
    driver = fcurve.driver
    driver.type = "SCRIPTED"
    variable = driver.variables.new()
    variable.name = "q"
    value = "q"
    wide = False
    if leader_limits is not None and leader_revolute:
        lower, upper = (float(v) for v in leader_limits)
        wide = lower < -math.pi or upper > math.pi
        if wide and upper - lower < 2.0 * math.pi:
            from ..solver.chain import held_turn_expression

            value = held_turn_expression(lower, upper)
    if leader_limits is not None and not wide:
        variable.type = "TRANSFORMS"
        target = variable.targets[0]
        target.id = armature_object
        target.bone_target = leader
        target.transform_space = "LOCAL_SPACE"
        if leader_revolute:
            target.transform_type = "ROT_Y"
            # The turn about the joint axis alone, whatever else the matrix holds.
            target.rotation_mode = "SWING_TWIST_Y"
        else:
            target.transform_type = "LOC_Y"
    else:
        variable.type = "SINGLE_PROP"
        target = variable.targets[0]
        target.id_type = "OBJECT"
        target.id = armature_object
        target.data_path = (
            f'pose.bones["{bpy.utils.escape_identifier(leader)}"]'
            f".{channel_of(leader_revolute)}[1]"
        )
    from ..solver.chain import mimic_expression

    driver.expression = mimic_expression(multiplier, offset, value)


def mimic_bones(armature_object: bpy.types.Object) -> list[bpy.types.PoseBone]:
    """Pose bones for mimic joints: moved by a driver from the joint each follows."""
    if not is_kinema_rig(armature_object):
        return []
    return [
        pose_bone
        for pose_bone in armature_object.pose.bones
        if PROP_MIMIC_JOINT in pose_bone.bone
    ]


def moving_bones(armature_object: bpy.types.Object) -> list[bpy.types.PoseBone]:
    """Every bone a joint moves, the user's and the drivers': what a check of the
    joints' limits and speeds measures."""
    return joint_bones(armature_object) + mimic_bones(armature_object)


def joint_bones(armature_object: bpy.types.Object) -> list[bpy.types.PoseBone]:
    """Pose bones that correspond to actuated URDF joints, in rig order."""
    if not is_kinema_rig(armature_object):
        return []
    return [
        pose_bone
        for pose_bone in armature_object.pose.bones
        if PROP_JOINT_NAME in pose_bone.bone
    ]


def link_frame_of(bone) -> Matrix | None:
    """The rest frame of the URDF link a joint bone drives, in armature space.

    This is the frame a tool offset is meaningful in -- the flange, with its Z
    out of the face -- and it is not the bone's own frame, because the bone's
    axes are aligned to the joint axis instead. The constant transform between
    the two was recorded on the bone at build time, so this works on a .blend
    whose original description is long gone.

    Returns None for a bone that drives no link: Root, the TCP marker, the IK
    control.
    """
    stored = bone.get(PROP_LINK_CORRECTION) if bone is not None else None
    if stored is None or len(stored) != 16:
        return None
    correction = Matrix([[float(stored[row * 4 + col]) for col in range(4)] for row in range(4)])
    return bone.matrix_local @ correction


def is_flange(bone) -> bool:
    """Whether ``bone`` is a rig's Flange bone."""
    return bool(bone is not None and bone.get(PROP_FLANGE))


def flange_bone_name(rig) -> str | None:
    """The name of ``rig``'s Flange bone, or None: a rig built before it has none."""
    bones = rig.data.bones if getattr(rig, "data", None) is not None else ()
    return next((bone.name for bone in bones if is_flange(bone)), None)


def ridden_link(bone) -> str | None:
    """The URDF link ``bone`` moves with: its own, or, for a bone that drives none --
    the Flange, the Tool -- the nearest above it that does, as the solver finds it.
    None where no bone above drives one."""
    node = bone
    while node is not None and PROP_CHILD_LINK not in node:
        node = node.parent
    return str(node[PROP_CHILD_LINK]) if node is not None else None


def carries_tool(bone) -> bool:
    """Whether the Tool bone can ride ``bone``: a joint bone, or the Flange --
    the bones a tool offset has a zero on, :func:`tool_zero_frame`."""
    return bone is not None and (PROP_JOINT_NAME in bone or is_flange(bone))


def tool_zero_frame(bone) -> Matrix | None:
    """Where a TCP offset of zero puts the tool, at rest, in armature space.

    The mounting flange the description defines for this joint's link -- ``tool0``,
    or ``flange`` turned Z out -- so a TCP taken from a tool's CAD, measured from the
    flange it mounts on, goes in unchanged. The link frame itself where there is
    none, or on a rig built before the flange was recorded, so such a rig's offsets
    keep the meaning they were typed with. On the Flange bone, its own frame, which
    is that same flange.

    None for a bone that drives no link, as :func:`link_frame_of`.
    """
    if is_flange(bone):
        return bone.matrix_local @ BONE_TO_TOOL
    link = link_frame_of(bone)
    if link is None:
        return None
    stored = bone.get(PROP_MOUNT_FRAME)
    if stored is None or len(stored) != 16:
        return link
    mount = Matrix([[float(stored[row * 4 + col]) for col in range(4)] for row in range(4)])
    return link @ mount


def bone_attachment(
    armature_object: bpy.types.Object, bone_name: str
) -> bpy.types.Object | None:
    """The object attached to ``bone_name``, or None.

    Derived by scanning the rig's children rather than stored in a list, so it
    survives save/reload and cannot go stale: if the user deletes an attachment
    or unparents it by hand, it simply stops being found. Same reasoning as the
    rest of the rig being self-describing.
    """
    if armature_object is None:
        return None
    for child in armature_object.children:
        if (
            child.parent_type == "BONE"
            and child.parent_bone == bone_name
            and PROP_ATTACHMENT in child
        ):
            return child
    return None


def attachments(armature_object: bpy.types.Object) -> list[bpy.types.Object]:
    """Every object attached to this rig's bones, in child order."""
    if armature_object is None:
        return []
    return [
        child
        for child in armature_object.children
        if child.parent_type == "BONE" and PROP_ATTACHMENT in child
    ]


def link_meshes(armature_object: bpy.types.Object) -> list[bpy.types.Object]:
    """Every mesh Kinema built for this rig's links, in child order.

    Matched on a marker the builder writes, not on "bone-parented and not an
    attachment": that negative test would also sweep up anything the user
    parented to a bone by hand, and this list feeds an operator that overwrites
    transforms.
    """
    if armature_object is None:
        return []
    return [
        child
        for child in armature_object.children
        if child.parent_type == "BONE" and PROP_LINK_REST in child
    ]


def link_rest_matrix(obj: bpy.types.Object) -> Matrix | None:
    """The local matrix a link mesh was built with, or None if not recorded.

    Rigs imported before this was stored carry nothing, and the placement is
    genuinely unrecoverable from what is on the rig -- the visual origin and
    the mesh scale that produced it are not kept anywhere.
    """
    return _stored_matrix(obj, PROP_LINK_REST)


def mesh_bake_matrix(obj: bpy.types.Object) -> Matrix | None:
    """What was baked into this mesh's data, or None if not recorded.

    Its inverse takes the geometry back to the coordinates the file on disk was
    authored in. Rigs imported before 0.3.3 carry nothing -- the visual origin,
    the mesh scale and the file correction were multiplied into the vertices
    and then forgotten -- so there is no way to recover it for those.
    """
    return _stored_matrix(obj, PROP_MESH_BAKE)


def _stored_matrix(obj: bpy.types.Object, key: str) -> Matrix | None:
    """Read a 4x4 back off a custom property, or None if it is absent or short."""
    stored = obj.get(key) if obj is not None else None
    if stored is None or len(stored) != 16:
        return None
    return Matrix([[float(stored[row * 4 + col]) for col in range(4)] for row in range(4)])
