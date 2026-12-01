"""One material per finish across a robot's meshes.

Every mesh file brings its own materials, so a robot whose six link files all
use "URBlue" arrives with ``URBlue``, ``URBlue.001`` ... ``URBlue.005``, and
recolouring it means editing six materials. Materials that are one finish are
merged: this keeps the first and points every slot at it.

Two materials are one finish when

- **their names match once Blender's numeric suffix is taken off**, and only a
  suffix Blender could have added is: ``Paint.001`` is ``Paint`` when there is a
  ``Paint`` for it to have been kept apart from. ``Paint.100`` and ``Paint.200``
  with no ``Paint`` are names the file gave, and stay two;
- **every setting matches**: the material's own, as Blender lists them, and
  its nodes' and their links. Images match when they hold the same picture:
  an image packed in the file by its bytes, an image on disk by its path, and
  one made or edited in memory by its pixels.

Only the materials on the meshes passed in are compared, so a second robot
imported into the same file keeps its own.
"""

from __future__ import annotations

import hashlib
import re

import bpy
import numpy as np

_SUFFIX = re.compile(r"\.\d{3,}$")

#: Every data-block has these: they say which one it is, not how it looks.
_ID_BASE = frozenset(p.identifier for p in bpy.types.ID.bl_rna.properties)
#: A material's settings that aren't compared: its nodes are, separately, and
#: the rest is painting and preview state, not how it renders.
_MATERIAL_SKIP = _ID_BASE | {
    "node_tree",
    "use_nodes",
    "texture_paint_images",
    "texture_paint_slots",
    "paint_active_slot",
    "paint_clone_slot",
    "preview_render_type",
    "use_preview_world",
}
#: A node's own properties are compared; these come with every node and say
#: where it is drawn or how it is labelled, not what it does. Its sockets are
#: compared, separately, by their values and links.
_NODE_SKIP = frozenset(
    p.identifier for p in bpy.types.ShaderNode.bl_rna.properties
) - {"mute"}
#: Skipped in every struct: what the UI has selected.
_ALWAYS_SKIP = frozenset({"rna_type", "select"})
#: How deep settings inside settings are followed, as a colour ramp's stops.
_DEPTH = 4


def _base_name(material: bpy.types.Material) -> str:
    """The name without a suffix Blender added to keep it apart from another."""
    base = _SUFFIX.sub("", material.name)
    if base != material.name and bpy.data.materials.get(base) is None:
        return material.name
    return base


def _image(image: bpy.types.Image) -> tuple:
    """An image made comparable by the picture it holds, not its name."""
    settings = (image.source, image.colorspace_settings.name, image.alpha_mode)
    if not image.is_dirty:
        if image.packed_file is not None:
            return ("packed", hashlib.sha1(image.packed_file.data).hexdigest(), *settings)
        if image.source == "FILE" and image.filepath:
            path = bpy.path.abspath(image.filepath, library=image.library)
            return ("file", path, *settings)
    # Made or edited in memory: what it holds now.
    pixels = np.empty(len(image.pixels), dtype=np.float32)
    if not len(pixels):
        return ("image", image.name, *settings)
    image.pixels.foreach_get(pixels)
    return ("pixels", tuple(image.size), hashlib.sha1(pixels.tobytes()).hexdigest(), *settings)


def _settings(struct, skip=frozenset(), depth=0) -> tuple:
    found = []
    for prop in struct.bl_rna.properties:
        name = prop.identifier
        if name in skip or name in _ALWAYS_SKIP:
            continue
        try:
            value = getattr(struct, name)
        except (AttributeError, RuntimeError):
            continue
        found.append((name, _value(value, depth)))
    return tuple(found)


def _value(value, depth=0):
    """A property value made comparable: floats rounded, images by what they
    hold, other data-blocks by name, settings inside settings by theirs."""
    if isinstance(value, float):
        return round(value, 5)
    if isinstance(value, (str, int, bool)) or value is None:
        return value
    if isinstance(value, bpy.types.Image):
        return _image(value)
    if isinstance(value, bpy.types.ID):
        return ("id", type(value).__name__, value.name)
    if isinstance(value, (set, frozenset)):
        return tuple(sorted(value))
    if isinstance(value, bpy.types.bpy_struct):
        if depth >= _DEPTH:
            return type(value).__name__
        return (type(value).__name__, _settings(value, depth=depth + 1))
    try:
        return tuple(_value(item, depth + 1) for item in value)
    except TypeError:
        return repr(value)


def _node(node) -> tuple:
    inputs = tuple(
        (socket.identifier, _value(socket.default_value))
        for socket in node.inputs
        if not socket.is_linked and hasattr(socket, "default_value")
    )
    return (node.name, node.bl_idname, _settings(node, _NODE_SKIP), inputs)


def fingerprint(material: bpy.types.Material) -> tuple:
    """What a material looks like: its settings, nodes and links, not its name."""
    settings = _settings(material, _MATERIAL_SKIP)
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
                link.is_muted,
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
