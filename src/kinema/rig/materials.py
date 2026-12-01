"""One material per finish across a robot's meshes.

Every mesh file brings its own materials, so a robot whose six link files all
use "URBlue" arrives with ``URBlue``, ``URBlue.001`` ... ``URBlue.005``, and
recolouring it means editing six materials. Materials that are one finish are
merged: this keeps the first and points every slot at it.

Two materials are one finish when

- **their files gave them the same name.** Blender renames a material whose
  name is taken, so ``Paint`` from a second file arrives as ``Paint.001``; the
  name each mesh file gives is read from the file, and a name it gave that
  ends in digits, as ``Paint.100``, is kept. A material no file named, as a
  URDF colour, falls back to its name without the suffix, when a material of
  that bare name exists;
- **every setting matches**: the material's own, as Blender lists them, and
  its nodes' and their links. Images match when they hold the same picture:
  an image packed in the file by its bytes, an image on disk by its path, and
  one made or edited in memory by its pixels. Node groups match when what
  they hold does, whatever they are called.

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
    """For a material no file named: the name without a suffix Blender could
    have added, when a material of the bare name exists for it to be kept
    apart from."""
    base = _SUFFIX.sub("", material.name)
    if base != material.name and bpy.data.materials.get(base) is None:
        return material.name
    return base


def given_name(name: str, named) -> str | None:
    """The name a file gave the material Blender called ``name``, from the
    names the file gives: ``name`` itself if the file has it, else the one
    Blender renamed it from, else None, as for a material the file left
    unnamed, which is then named as one no file named."""
    if name in named:
        return name
    base = _SUFFIX.sub("", name)
    if base in named:
        return base
    # Blender numbers a taken name that ends in digits from its base:
    # a second "Paint.100" is "Paint.001".
    renamed = [given for given in named if _SUFFIX.sub("", given) == base]
    return renamed[0] if len(renamed) == 1 else None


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
    if isinstance(value, bpy.types.NodeTree):
        return ("tree", _tree(value))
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
    # A Value or RGB node keeps what it gives on its output.
    outputs = tuple(
        (socket.identifier, _value(socket.default_value))
        for socket in node.outputs
        if hasattr(socket, "default_value")
    )
    return (node.name, node.bl_idname, _settings(node, _NODE_SKIP), inputs, outputs)


def _tree(tree) -> tuple:
    """A node tree's nodes and links: a material's, or a group's it uses."""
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
    return (nodes, links)


def fingerprint(material: bpy.types.Material) -> tuple:
    """What a material looks like: its settings, nodes and links, not its name."""
    settings = _settings(material, _MATERIAL_SKIP)
    tree = material.node_tree
    return (settings, None if tree is None else _tree(tree))


def share_materials(objects, given: dict[str, str] | None = None) -> int:
    """Point every slot at one material per finish. Returns how many were merged away.

    ``given`` maps a material's name to the name its file gave it; one not in
    it is named by ``_base_name``. A material left with no users after that is
    removed.
    """
    given = given or {}
    kept: dict[tuple, bpy.types.Material] = {}
    replaced: dict[bpy.types.Material, bpy.types.Material] = {}
    seen: set[bpy.types.Material] = set()
    for obj in objects:
        for slot in obj.material_slots:
            material = slot.material
            if material is None or material in replaced or material in seen:
                continue
            seen.add(material)
            name = given.get(material.name) or _base_name(material)
            key = (name, fingerprint(material))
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
