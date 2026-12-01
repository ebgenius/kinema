"""One material per finish across a robot's meshes.

Every mesh file brings its own materials, so a robot whose six link files all
use "URBlue" arrives with ``URBlue``, ``URBlue.001`` ... ``URBlue.005``, and
recolouring it means editing six materials. Materials whose names differ only
by Blender's numeric suffix, and whose settings and nodes are the same, are
one finish; this keeps the first and points every slot at it.

Only the materials on the meshes passed in are compared, so a second robot
imported into the same file keeps its own.
"""

from __future__ import annotations

import re

import bpy

_SUFFIX = re.compile(r"\.\d{3,}$")

#: Material settings outside the node tree that change how it looks.
_SETTINGS = (
    "diffuse_color",
    "roughness",
    "metallic",
    "specular_intensity",
    "blend_method",
    "surface_render_method",
    "use_backface_culling",
    "alpha_threshold",
)


def _base_name(material: bpy.types.Material) -> str:
    return _SUFFIX.sub("", material.name)


def _value(value):
    """A property value made comparable: floats rounded, data-blocks by file or name."""
    if isinstance(value, float):
        return round(value, 5)
    if isinstance(value, (str, int, bool)) or value is None:
        return value
    if isinstance(value, bpy.types.Image):
        return ("image", value.filepath or value.name)
    if isinstance(value, bpy.types.ID):
        return ("id", type(value).__name__, value.name)
    try:
        return tuple(_value(item) for item in value)
    except TypeError:
        return repr(type(value).__name__)


#: A node's own properties are compared; these come with every node and say
#: where it is drawn or how it is labelled, not what it does.
_NODE_BASE = frozenset(p.identifier for p in bpy.types.ShaderNode.bl_rna.properties)


def _node(node) -> tuple:
    settings = tuple(
        (p.identifier, _value(getattr(node, p.identifier)))
        for p in node.bl_rna.properties
        if p.identifier not in _NODE_BASE and p.type != "COLLECTION"
    )
    inputs = tuple(
        (socket.identifier, _value(socket.default_value))
        for socket in node.inputs
        if not socket.is_linked and hasattr(socket, "default_value")
    )
    return (node.name, node.bl_idname, settings, inputs)


def fingerprint(material: bpy.types.Material) -> tuple:
    """What a material looks like: its settings, nodes and links, not its name."""
    settings = tuple(_value(getattr(material, name, None)) for name in _SETTINGS)
    tree = material.node_tree
    if tree is None:
        return (settings, None)
    nodes = tuple(sorted(_node(node) for node in tree.nodes))
    links = tuple(
        sorted(
            (
                link.from_node.name,
                link.from_socket.identifier,
                link.to_node.name,
                link.to_socket.identifier,
            )
            for link in tree.links
        )
    )
    return (settings, nodes, links)


def share_materials(objects) -> int:
    """Point every slot at one material per finish. Returns how many were merged away.

    A material left with no users after that is removed.
    """
    kept: dict[tuple, bpy.types.Material] = {}
    replaced: dict[bpy.types.Material, bpy.types.Material] = {}
    seen: set[bpy.types.Material] = set()
    for obj in objects:
        for slot in obj.material_slots:
            material = slot.material
            if material is None or material in replaced or material in seen:
                continue
            seen.add(material)
            key = (_base_name(material), fingerprint(material))
            first = kept.setdefault(key, material)
            # Compared, not ``is``: bpy hands out a new wrapper per access.
            if first != material:
                replaced[material] = first
    if not replaced:
        return 0
    for obj in objects:
        for slot in obj.material_slots:
            if slot.material in replaced:
                slot.material = replaced[slot.material]
    for material in replaced:
        if material.users == 0:
            bpy.data.materials.remove(material)
    return len(replaced)
