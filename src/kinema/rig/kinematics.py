"""Robot kinematics as a Blender-free intermediate representation.

Everything Blender-specific lives in ``builder.py``. This module turns a parsed
URDF into a plain tree of links and joints plus the zero-configuration forward
kinematics, so the maths that decides where every bone goes can be tested with
``uv run pytest`` and no Blender at all.

The central idea, and the reason Kinema's armatures differ from every other
URDF importer's:

    A URDF joint rotates about an arbitrary 3-vector ``axis``. A Blender bone
    rotates about its own local **Y**. So build each bone with its Y axis
    *aligned to the joint axis*, and a single rotation channel becomes exactly
    the joint value -- a true 1-DoF control with real limits.

The cost is that the bone can no longer also point at its child link, which is
what importers usually optimise for. That trade is made deliberately: bone
*direction* is cosmetic and recoverable with a custom shape, whereas a bone
whose rotation does not correspond to a joint value is not a rig an animator
can use.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

#: URDF joint types that contribute a degree of freedom.
ACTUATED_TYPES = frozenset({"revolute", "continuous", "prismatic"})
#: Types Kinema understands at all. floating/planar are rejected explicitly
#: rather than silently mis-rigged.
SUPPORTED_TYPES = ACTUATED_TYPES | {"fixed"}


@dataclass(frozen=True)
class MimicSource:
    """What a mimic joint follows: ``multiplier * value(joint) + offset``."""

    joint: str
    multiplier: float
    offset: float


class UnsupportedJointError(ValueError):
    """A URDF used a joint type Kinema cannot represent as a single bone."""


@dataclass
class JointSpec:
    """One URDF joint, with its origin already resolved to a 4x4 matrix."""

    name: str
    joint_type: str
    parent_link: str
    child_link: str
    #: Child frame relative to the parent link frame, at zero configuration.
    origin: np.ndarray
    #: Unit axis of motion, expressed in the joint's own frame.
    axis: np.ndarray
    lower: float | None = None
    upper: float | None = None
    #: Fastest the joint may move, in rad/s or m/s -- URDF <limit velocity>.
    #: None when the description gives none, or gives zero: a zero is how
    #: descriptions say "not specified", since no joint is limited to rest.
    velocity: float | None = None
    #: How fast its speed may change, rad/s² or m/s². URDF has no field for it;
    #: it comes from a joint_limits.yaml.
    acceleration: float | None = None
    #: How fast its acceleration may change, rad/s³ or m/s³. joint_limits.yaml only.
    jerk: float | None = None
    #: Most torque or force its motor may exert, N·m or N -- URDF <limit effort>,
    #: MJCF actuatorfrcrange. Shown, never checked: that needs the dynamics.
    effort: float | None = None
    #: URDF <mimic>: this joint follows another. Recorded so the rig can lock
    #: the bone and drive it, instead of exposing a control that does nothing.
    mimic_joint: str | None = None
    mimic_multiplier: float = 1.0
    mimic_offset: float = 0.0

    @property
    def is_actuated(self) -> bool:
        return self.joint_type in ACTUATED_TYPES and self.mimic_joint is None

    @property
    def is_revolute(self) -> bool:
        return self.joint_type in {"revolute", "continuous"}

    @property
    def has_limits(self) -> bool:
        # "continuous" joints are explicitly unbounded -- that is the whole
        # point of the type, and clamping them would break multi-turn spins.
        return (
            self.joint_type != "continuous"
            and self.lower is not None
            and self.upper is not None
            and self.upper > self.lower
        )


@dataclass
class LinkSpec:
    """One URDF link and the geometry attached to it.

    The two lists are kept apart rather than merged because they answer
    different questions -- what the robot looks like, and what it sweeps -- and
    an animator wants to see one without the other. The rig builder puts them
    in separate collections for exactly that reason.
    """

    name: str
    #: <visual> elements: what the robot looks like.
    visuals: list[VisualSpec] = field(default_factory=list)
    #: <collision> elements: the hulls a planner uses. Usually far coarser, and
    #: usually sitting inside the visual geometry rather than beside it.
    collisions: list[VisualSpec] = field(default_factory=list)


@dataclass
class VisualSpec:
    """One <visual> or <collision> resolved to absolute paths and matrices.

    The two elements have identical content in URDF, so one type serves both.
    A <collision> carries no <material>, so ``material_color`` is always None
    for one.
    """

    #: Absolute path to a mesh file, or None for a geometric primitive.
    mesh_path: str | None
    #: ("box"|"cylinder"|"sphere", params) when this is a primitive.
    primitive: tuple[str, dict] | None
    #: Placement relative to the owning link's frame.
    origin: np.ndarray
    #: URDF <mesh scale>. Doosan and many ROS packages ship millimetre meshes
    #: and correct for it here rather than in the file's own <unit> tag.
    scale: np.ndarray
    name: str | None = None
    material_color: tuple[float, float, float, float] | None = None


@dataclass
class RobotModel:
    name: str
    links: dict[str, LinkSpec]
    joints: list[JointSpec]
    root_link: str

    @property
    def actuated_joints(self) -> list[JointSpec]:
        return [j for j in self.joints if j.is_actuated]

    def mimic_sources(self) -> dict[str, MimicSource]:
        """Each mimic joint that moves, by name: the actuated joint at the end of
        its chain of mimics, and the one multiplier and offset that take that
        joint's value to its own.

        A mimic of a mimic is folded into one: what it means to PyRoki, which is
        handed the actuated joint. The rig's drivers follow each <mimic> as it is
        written instead, one mimic reading the next, so a limit on the way holds. A
        mimic whose
        chain ends at no actuated joint -- a joint that isn't there, or a loop --
        is left out: it gets no bone, as before mimic joints had any.
        """
        by_name = {j.name: j for j in self.joints}
        sources: dict[str, MimicSource] = {}
        for joint in self.joints:
            if joint.mimic_joint is None or joint.joint_type not in ACTUATED_TYPES:
                continue
            multiplier, offset = joint.mimic_multiplier, joint.mimic_offset
            seen = {joint.name}
            leader = by_name.get(joint.mimic_joint)
            while leader is not None and leader.mimic_joint is not None:
                if leader.name in seen:
                    leader = None
                    break
                seen.add(leader.name)
                # value = m * (m_leader * q + o_leader) + o
                offset = multiplier * leader.mimic_offset + offset
                multiplier = multiplier * leader.mimic_multiplier
                leader = by_name.get(leader.mimic_joint)
            if leader is None or not leader.is_actuated:
                continue
            sources[joint.name] = MimicSource(leader.name, multiplier, offset)
        return sources

    def unresolved_mimics(self) -> dict[str, str]:
        """Each moving mimic joint left without a bone, by name: what it follows,
        which ends at no actuated joint."""
        sources = self.mimic_sources()
        return {
            joint.name: str(joint.mimic_joint)
            for joint in self.joints
            if joint.mimic_joint is not None
            and joint.joint_type in ACTUATED_TYPES
            and joint.name not in sources
        }

    @property
    def boned_joints(self) -> list[JointSpec]:
        """The joints the rig has a bone for: the actuated ones, and the mimics
        that follow one."""
        mimics = self.mimic_sources()
        return [j for j in self.joints if j.is_actuated or j.name in mimics]

    def joints_by_parent(self) -> dict[str, list[JointSpec]]:
        table: dict[str, list[JointSpec]] = {}
        for joint in self.joints:
            table.setdefault(joint.parent_link, []).append(joint)
        return table

    def link_frames(self) -> dict[str, np.ndarray]:
        """World transform of every link at zero configuration.

        Zero configuration is the rig's rest pose. Because a Blender bone's
        rest matrix composes with its parent exactly the way URDF joint
        transforms do, building bones from these frames makes the armature's
        rest pose identical to URDF FK at q = 0.
        """
        frames = {self.root_link: np.eye(4)}
        by_parent = self.joints_by_parent()

        # Iterative walk: robot trees are shallow but recursion depth is not
        # worth risking on a 200-link humanoid.
        stack = [self.root_link]
        while stack:
            parent = stack.pop()
            for joint in by_parent.get(parent, ()):
                frames[joint.child_link] = frames[parent] @ joint.origin
                stack.append(joint.child_link)
        return frames

    def joint_frames(self) -> dict[str, np.ndarray]:
        """World transform of each joint's own frame at zero configuration.

        A joint's frame coincides with its child link's frame in URDF, so the
        bone head sits at the child link origin and the axis is expressed in
        that same frame.
        """
        link_frames = self.link_frames()
        return {j.name: link_frames[j.child_link] for j in self.joints}

    def nearest_actuated_ancestor(self, mimics: bool = False) -> dict[str, str | None]:
        """Map each link to the actuated joint that ultimately moves it.

        Fixed joints get no bone -- they would be inert clutter in an
        animator's rig. Their transform is instead folded into whatever the
        fixed chain carries (meshes, tool frames), so the link still lands in
        exactly the right place with fewer controls on screen.

        ``mimics`` counts a mimic joint that follows one as moving its links too,
        as the rig's bones do; without it, a description is compared joint for
        joint on what it actuates.
        """
        moving = {j.name for j in (self.boned_joints if mimics else self.actuated_joints)}
        owner: dict[str, str | None] = {self.root_link: None}
        by_parent = self.joints_by_parent()

        stack = [self.root_link]
        while stack:
            parent = stack.pop()
            for joint in by_parent.get(parent, ()):
                owner[joint.child_link] = (
                    joint.name if joint.name in moving else owner.get(parent)
                )
                stack.append(joint.child_link)
        return owner


# --------------------------------------------------------------------------
# The mounting flange
# --------------------------------------------------------------------------
#: What descriptions call the frame a tool mounts on, most preferred first. By the
#: ROS-Industrial convention (REP-199) both sit on the flange face: ``tool0`` with Z
#: out of it, the frame tools are modelled from, and ``flange`` with X out of it.
MOUNT_NAMES = ("tool0", "flange")


@dataclass(frozen=True)
class MountFrame:
    """Where a tool mounts on a joint's link: the zero a TCP offset is measured from."""

    #: The fixed link it was found on.
    link: str
    #: Which of :data:`MOUNT_NAMES` it matched.
    kind: str
    #: From the joint's child link frame to the mount, Z out of the flange face.
    transform: np.ndarray


def _named(link: str, kind: str, prefix: str) -> bool:
    """``tool0``, or ``tool0`` behind the robot's own prefix: ``kr10_tool0``.

    Only that prefix. A xacro macro prefixes every link of the robot, so its prefix
    is one the robot's links all start with -- ``prefix`` is what they share, which
    may run on past it (``iiwa_link_`` for ``iiwa_``). A structural ``wrist_flange``
    on an unprefixed robot is some bracket, not where the tool mounts.
    """
    name = link.lower()
    if name == kind:
        return True
    if not name.endswith(kind):
        return False
    before = name[: -len(kind)]
    return before.endswith(("_", "/")) and prefix.startswith(before)


def common_prefix(names) -> str:
    """What every name starts with, up to a ``_`` or ``/``: ``kr10_``, or nothing."""
    names = [name.lower() for name in names]
    common = names[0] if names else ""
    for name in names[1:]:
        while not name.startswith(common):
            common = common[:-1]
    cut = max(common.rfind("_"), common.rfind("/"))
    return common[: cut + 1] if cut >= 0 else ""


def chain_prefix(model: RobotModel, joint: JointSpec) -> str:
    """The robot's own prefix, as the links ``joint``'s arm moves share it.

    The links its actuated joints connect, from the root down to ``joint`` -- not
    every link in the file. A description wrapped as ``world -> kr10_base_link``
    keeps an unprefixed ``world`` behind a fixed joint, and a gripper on the flange
    may carry its own prefix; neither is on the arm's chain, so neither hides
    ``kr10_``.
    """
    parent_of = {j.child_link: j for j in model.joints}
    links = [joint.child_link]
    link = joint.child_link
    while link in parent_of:
        above = parent_of[link]
        if above.is_actuated:
            links += [above.parent_link, above.child_link]
        link = above.parent_link
    return common_prefix(links)


def flange_to_tool0() -> np.ndarray:
    """REP-199's ``flange`` (X out of the face) turned to Z out of it, as ``tool0`` is.

    A quarter turn about Y carries Z onto X. On a KUKA KR10 R1100-2, whose
    description has both, ``flange`` turned by this is exactly its ``tool0``.
    """
    return make_transform((0.0, 0.0, 0.0), (0.0, np.pi / 2.0, 0.0))


def mount_frames(model: RobotModel) -> dict[str, MountFrame]:
    """Actuated joint name -> the mounting flange its link carries, where it has one.

    Searched among the links fixed to the joint's own link -- through fixed joints
    only, so a gripper's flange behind a finger joint belongs to the finger, not the
    wrist. ``tool0`` wins over ``flange``; they often both exist, at the same depth,
    with different axes. A ``flange`` alone is turned so its Z, too, points out of
    the face. Joints with neither are left out: their offsets stay measured from the
    link frame, as before.
    """
    frames = model.link_frames()
    by_parent = model.joints_by_parent()
    found: dict[str, MountFrame] = {}
    for joint in model.actuated_joints:
        prefix = chain_prefix(model, joint)
        fixed_to_it: list[str] = []
        stack = [joint.child_link]
        while stack:
            for child in by_parent.get(stack.pop(), ()):
                if child.joint_type == "fixed":
                    fixed_to_it.append(child.child_link)
                    stack.append(child.child_link)
        for kind in MOUNT_NAMES:
            matches = sorted(link for link in fixed_to_it if _named(link, kind, prefix))
            if not matches:
                continue
            transform = np.linalg.inv(frames[joint.child_link]) @ frames[matches[0]]
            if kind == "flange":
                transform = transform @ flange_to_tool0()
            found[joint.name] = MountFrame(matches[0], kind, transform)
            break
    return found


# --------------------------------------------------------------------------
# Matrix helpers
# --------------------------------------------------------------------------
def rpy_to_matrix(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """URDF fixed-axis XYZ (roll-pitch-yaw) to a 3x3 rotation matrix."""
    cr, sr = np.cos(roll), np.sin(roll)
    cp, sp = np.cos(pitch), np.sin(pitch)
    cy, sy = np.cos(yaw), np.sin(yaw)
    # R = Rz(yaw) @ Ry(pitch) @ Rx(roll)
    return np.array(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ]
    )


def make_transform(xyz, rpy) -> np.ndarray:
    matrix = np.eye(4)
    matrix[:3, :3] = rpy_to_matrix(*(rpy if rpy is not None else (0.0, 0.0, 0.0)))
    matrix[:3, 3] = xyz if xyz is not None else (0.0, 0.0, 0.0)
    return matrix


def normalize(vector: np.ndarray, fallback=(0.0, 0.0, 1.0)) -> np.ndarray:
    vector = np.asarray(vector, dtype=float)
    norm = float(np.linalg.norm(vector))
    if norm < 1e-12:
        # A zero axis is malformed URDF; Z keeps the rig buildable.
        return np.asarray(fallback, dtype=float)
    return vector / norm


# --------------------------------------------------------------------------
# Building the model from yourdfpy
# --------------------------------------------------------------------------
def _origin_of(element) -> np.ndarray:
    origin = getattr(element, "origin", None)
    if origin is None:
        return np.eye(4)
    origin = np.asarray(origin, dtype=float)
    if origin.shape == (4, 4):
        return origin
    return np.eye(4)


def _positive(value) -> float | None:
    """A limit that means something, or None for absent, zero, negative or inf."""
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if number > 0.0 and np.isfinite(number) else None


def _build_material_map(urdf) -> dict[str, object]:
    """Name -> Material for robot-level ``<material>`` declarations.

    URDF lets a material be defined once at robot level and then referenced by
    name from a ``<visual>``. yourdfpy faithfully reproduces that: the visual's
    own material has ``color=None`` and only carries the name, so the colour
    has to be looked up or every such link imports untinted.
    """
    materials = getattr(getattr(urdf, "robot", None), "materials", None) or ()
    return {m.name: m for m in materials if getattr(m, "name", None)}


def _material_color(visual, material_map) -> tuple[float, float, float, float] | None:
    material = getattr(visual, "material", None)
    if material is None:
        return None
    color = getattr(material, "color", None)
    rgba = getattr(color, "rgba", None) if color is not None else None
    if rgba is None:
        target = material_map.get(getattr(material, "name", None))
        rgba = getattr(getattr(target, "color", None), "rgba", None)
    if rgba is None:
        return None
    values = [float(v) for v in rgba]
    while len(values) < 4:
        values.append(1.0)
    return tuple(values[:4])


def _scale_vector(scale) -> np.ndarray:
    """A URDF ``<mesh scale>`` as three floats, whatever shape it arrived in.

    ``scale="0.001"`` is common shorthand, and the URDF parser hands that back
    as a bare float -- which became a 0-d array and then a TypeError deep in
    the rig builder, aborting the whole import rather than the one visual. A
    two-value scale fails the same way. Both are broadcast here instead.
    """
    if scale is None:
        return np.ones(3, dtype=float)
    values = np.atleast_1d(np.asarray(scale, dtype=float)).ravel()
    if values.size == 0:
        return np.ones(3, dtype=float)
    if values.size == 1:
        return np.full(3, float(values[0]))
    if values.size < 3:
        return np.array([*values, *np.ones(3 - values.size)], dtype=float)
    return values[:3].astype(float)


def _geometry_specs(elements, material_map, mesh_resolver) -> list[VisualSpec]:
    """Resolve a link's <visual> or <collision> elements. Same shape for both."""
    specs: list[VisualSpec] = []
    for visual in elements or ():
        geometry = getattr(visual, "geometry", None)
        if geometry is None:
            continue
        origin = _origin_of(visual)
        color = _material_color(visual, material_map)
        name = getattr(visual, "name", None)

        mesh = getattr(geometry, "mesh", None)
        if mesh is not None and getattr(mesh, "filename", None):
            scale = _scale_vector(getattr(mesh, "scale", None))
            specs.append(
                VisualSpec(
                    mesh_path=mesh_resolver(mesh.filename),
                    primitive=None,
                    origin=origin,
                    scale=scale,
                    name=name,
                    material_color=color,
                )
            )
            continue

        for kind in ("box", "cylinder", "sphere"):
            shape = getattr(geometry, kind, None)
            if shape is None:
                continue
            params: dict[str, object] = {}
            if kind == "box":
                params["size"] = [float(v) for v in getattr(shape, "size", (1, 1, 1))]
            elif kind == "cylinder":
                params["radius"] = float(getattr(shape, "radius", 0.5))
                params["length"] = float(getattr(shape, "length", 1.0))
            else:
                params["radius"] = float(getattr(shape, "radius", 0.5))
            specs.append(
                VisualSpec(
                    mesh_path=None,
                    primitive=(kind, params),
                    origin=origin,
                    scale=np.ones(3),
                    name=name,
                    material_color=color,
                )
            )
            break
    return specs


def model_from_urdf(urdf, mesh_resolver=None) -> RobotModel:
    """Build a :class:`RobotModel` from a ``yourdfpy.URDF``.

    Args:
        urdf: a loaded ``yourdfpy.URDF``.
        mesh_resolver: maps a URDF mesh filename (often ``package://...``) to an
            absolute path. Defaults to identity, which is enough for URDFs whose
            meshes are already absolute or relative to the cwd.
    """
    resolver = mesh_resolver or (lambda name: name)

    joints: list[JointSpec] = []
    for joint in urdf.robot.joints:
        joint_type = str(joint.type)
        if joint_type not in SUPPORTED_TYPES:
            raise UnsupportedJointError(
                f"joint '{joint.name}' has unsupported type '{joint_type}'; "
                f"Kinema supports {sorted(SUPPORTED_TYPES)}"
            )

        limit = getattr(joint, "limit", None)
        mimic = getattr(joint, "mimic", None)
        axis = getattr(joint, "axis", None)

        joints.append(
            JointSpec(
                name=joint.name,
                joint_type=joint_type,
                parent_link=joint.parent,
                child_link=joint.child,
                origin=_origin_of(joint),
                # URDF defaults the axis to (1, 0, 0) when omitted.
                axis=normalize(axis if axis is not None else (1.0, 0.0, 0.0)),
                lower=float(limit.lower) if limit is not None and limit.lower is not None else None,
                upper=float(limit.upper) if limit is not None and limit.upper is not None else None,
                velocity=_positive(getattr(limit, "velocity", None)),
                effort=_positive(getattr(limit, "effort", None)),
                mimic_joint=getattr(mimic, "joint", None) if mimic is not None else None,
                mimic_multiplier=float(mimic.multiplier)
                if getattr(mimic, "multiplier", None) is not None else 1.0,
                mimic_offset=float(getattr(mimic, "offset", None) or 0.0)
                if mimic is not None else 0.0,
            )
        )

    material_map = _build_material_map(urdf)
    links = {
        link.name: LinkSpec(
            name=link.name,
            visuals=_geometry_specs(
                getattr(link, "visuals", ()), material_map, resolver
            ),
            collisions=_geometry_specs(
                getattr(link, "collisions", ()), material_map, resolver
            ),
        )
        for link in urdf.robot.links
    }

    children = {j.child_link for j in joints}
    roots = [name for name in links if name not in children]
    if not roots:
        raise ValueError("URDF has no root link (the joint graph contains a cycle)")
    # A well-formed URDF has exactly one root; extra roots mean disconnected
    # sub-trees, which we attach to the first so nothing is silently dropped.
    root = getattr(urdf, "base_link", None) or roots[0]
    if root not in links:
        root = roots[0]

    return RobotModel(
        name=str(getattr(urdf.robot, "name", None) or "robot"),
        links=links,
        joints=joints,
        root_link=root,
    )
