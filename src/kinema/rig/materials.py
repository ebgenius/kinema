"""One material per finish across a robot's meshes.

Every mesh file brings its own materials, so a robot whose six link files all
use "URBlue" arrives with ``URBlue``, ``URBlue.001`` ... ``URBlue.005``, and
recolouring it means editing six materials. Materials that are one finish are
merged: this keeps the first and points every slot at it.

Two materials are one finish when

- **their files gave them the same name.** Blender renames a material whose
  name is taken, so ``Paint`` from a second file arrives as ``Paint.001``.
  While a file loads, the materials holding a name it uses are renamed aside,
  so each of its materials is made under the name the file gave it, which is
  recorded; ``load_given_names`` says how. A name a file gave that ends in
  digits, as ``Paint.100``, is kept, unless a name the file repeats could
  have been numbered into it. A material no file named, as a URDF
  colour, falls back to its name without the suffix, when a material of that
  bare name exists;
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
from collections import Counter

import bpy
import numpy as np

_SUFFIX = re.compile(r"\.\d{3,}$")
_NUMBER = re.compile(r"\.(\d+)$")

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


#: In ``given``: a material never merged by name, as one of several a file
#: gave one name, whose names Blender's numbering leaves untellable apart.
APART = None


def _numbered(name: str) -> tuple[str, int]:
    """A name as Blender's numbering reads it: what comes before a last dot
    and digits, and their number, or the name and 0."""
    match = _NUMBER.search(name)
    return (name[: match.start()], int(match[1])) if match else (name, 0)


def _sure(named) -> set:
    """The names in ``named`` that only the file's material of that name can
    arrive under.

    Blender gives a name that's taken the lowest number from 1 not in use with
    its base: a repeat of ``Paint`` comes as ``Paint.001``, and so does one of
    ``Paint.100``, and it never takes the bare ``Paint``. So with every other
    material of the base renamed aside, only the file's make those numbers. A
    name given once, ``base.NNN``, is taken from its material only if numbers
    1 to NNN are, by the extra materials the base's repeats make and by the
    other numbered names of it the file gives; it can't be when NNN is at
    least as many as those."""
    extra, numbers = Counter(), Counter()
    for name, count in named.items():
        base, number = _numbered(name)
        extra[base] += count - 1
        numbers[base] += number > 0
    sure = set()
    for name, count in named.items():
        base, number = _numbered(name)
        if count == 1 and (
            not extra[base]
            or name != f"{base}.{number:03d}"  # bare, or written as Blender never numbers
            or number >= extra[base] + numbers[base]
        ):
            sure.add(name)
    return sure


def _free_names(taken: set):
    """Names to park materials under, none of them in ``taken``."""
    index = 0
    while True:
        index += 1
        name = f"kinema~parked~{index}"
        if name not in taken:
            taken.add(name)
            yield name


def load_given_names(load, named) -> tuple[list, dict[str, str | None]]:
    """Run ``load``, a mesh file's import, so that each material it makes is
    created under the name the file gives it. Returns what ``load`` returns,
    and each new material's name mapped to that, or to ``APART``.

    Blender renames a material whose name is taken, so ``Paint`` from a second
    file would arrive as ``Paint.001``, and so would a second ``Paint.100``;
    from the name alone, which the file gave can't be told. So while the file
    loads, the materials already holding one of the names it uses, ``named``
    (a name to how many of its materials have it), are renamed aside, and
    given their names back after: the new materials are then renamed as
    Blender would have, and the names the file gave them recorded.

    Every material of a base the file's names have is renamed aside, so that
    only the file's are numbered while it loads. A file that gives one name to
    several materials still has them numbered, among themselves, as the next
    of their base: they, and any of the base the numbers could have reached,
    are ``APART``.
    """
    if not named:
        return load(), {}
    bases = {_numbered(name)[0] for name in named}
    parked = {
        material: material.name
        for material in bpy.data.materials
        if _numbered(material.name)[0] in bases and material.library is None
    }
    free = _free_names(set(bpy.data.materials.keys()) | set(named))
    for material in parked:
        material.name = next(free)
    before = set(bpy.data.materials)
    try:
        result = load()
    finally:
        fresh = [material for material in bpy.data.materials if material not in before]
        given_as = {material: material.name for material in fresh}
        free = _free_names(set(bpy.data.materials.keys()) | set(named))
        for material in fresh:
            material.name = next(free)
        for material, name in parked.items():
            material.name = name
        for material in fresh:
            material.name = given_as[material]
    sure = _sure(named)
    repeated = {_numbered(name)[0] for name, count in named.items() if count > 1}
    given = {}
    for material in fresh:
        name = given_as[material]
        if name in sure:
            given[material.name] = name
        # A name the file gives, or its importer gives one it left unnamed, that
        # a repeat could have taken, or a repeat's own number.
        elif name in named or _numbered(name)[0] in repeated:
            given[material.name] = APART
    return result, given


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


#: Where Blender's glTF importer keeps, on a mesh, the materials of a file's
#: KHR_materials_variants: each slot's default, and each variant's.
_GLTF_VARIANTS = (
    ("gltf2_variant_default_materials", "default_material"),
    ("gltf2_variant_mesh_data", "material"),
)


def _repoint_gltf_variants(objects, replaced) -> None:
    """Point the glTF importer's variant records on these meshes at the kept
    materials, so its Reset to Original doesn't put a copy back. The records
    exist only while the importer's variants are shown."""
    meshes = {obj.data for obj in objects if obj.type == "MESH"}
    for mesh in meshes:
        for listing, pointer in _GLTF_VARIANTS:
            for item in getattr(mesh, listing, ()):
                if getattr(item, pointer) in replaced:
                    setattr(item, pointer, replaced[getattr(item, pointer)])


def share_materials(objects, given: dict[str, str | None] | None = None) -> int:
    """Point every slot at one material per finish. Returns how many were merged away.

    ``given`` maps a material's name to the name its file gave it, or to
    ``APART``, never merged; one not in it is named by ``_base_name``. A
    material left with no users after that is removed.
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
            if material.name in given and given[material.name] is APART:
                continue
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
    _repoint_gltf_variants(objects, replaced)
    for material in replaced:
        if material.users == 0:
            bpy.data.materials.remove(material)
    return len(replaced)
