"""Load a link's visual geometry, whatever format the URDF points at.

Robot descriptions reference a small set of mesh formats. Blender 5.2 still
ships importers for STL, OBJ and PLY, and glTF through its bundled add-on;
COLLADA is handled by Kinema's own importer because Blender 5.0 removed the
native one.

Every importer here is asked to leave the mesh in *file* coordinates. The URDF
already says where the geometry belongs via the link frame, the ``<visual>``
origin and the ``<mesh scale>`` attribute, so any extra "helpful" axis
conversion by an importer has to be switched off or it fights the URDF. That
includes a COLLADA file's ``<up_axis>``, which RViz and Gazebo ignore; its
``<unit meter>`` they apply, and so does Kinema.

glTF is the exception, because files disagree about which way is up. The
format says Y: Blender's exporter, left as it is, writes a Z-up mesh turned
to Y-up, and its importer turns it back -- as RViz does from Lyrical on. But
RViz on Jazzy and Kilted, and Gazebo on every release, read a GLB's
coordinates as they are, Z-up like an STL's; so a GLB written for them, and
kinema_catalog's, is exported with Blender's **+Y Up** off. Nothing in the
file says which it is, so the import asks: ``up_axis`` ``"Z"`` undoes the
importer's turn, and ``"Y"`` keeps it. Either way the mesh lands where the
same mesh as ``.stl`` does, if the file was written as the option says.
"""

from __future__ import annotations

import json
import struct
import xml.etree.ElementTree as ElementTree
from collections import Counter
from contextvars import ContextVar
from pathlib import Path
from uuid import uuid4

import bpy
import numpy as np
from mathutils import Matrix

from . import dae

#: Extensions we can load, lowercase, including the dot.
SUPPORTED_SUFFIXES = frozenset({".dae", ".stl", ".obj", ".ply", ".glb", ".gltf"})

#: Which way up a glTF file's coordinates are: ``"Z"``, as RViz on Jazzy and
#: Kilted and Gazebo read them and kinema_catalog writes them, or ``"Y"``, as
#: the glTF specification has them. The default is the first.
GLTF_UP_AXES = ("Z", "Y")


class MeshLoadError(RuntimeError):
    """A visual mesh could not be loaded."""


class UnreadableNames(ValueError):
    """A mesh file's material names could not be read; the file may still load."""


def _new_objects_from(before: set, collection) -> list[bpy.types.Object]:
    """Objects that appeared since ``before``, moved into ``collection``."""
    created = [obj for obj in bpy.data.objects if obj not in before]
    for obj in created:
        for existing in list(obj.users_collection):
            existing.objects.unlink(obj)
        collection.objects.link(obj)
    return created


def _import_via_operator(operator, filepath: Path, collection, **kwargs):
    before = set(bpy.data.objects)
    try:
        result = operator(filepath=str(filepath), **kwargs)
    except (RuntimeError, TypeError) as exc:
        raise MeshLoadError(f"{filepath.name}: {exc}") from exc
    if "CANCELLED" in result:
        raise MeshLoadError(f"{filepath.name}: importer cancelled")
    return _new_objects_from(before, collection)


def _world(obj) -> Matrix:
    """``obj``'s placement in the file, through its parents, without the depsgraph.

    Read from each object's own transform: the objects just imported are in a
    collection that need not be in the view layer, where ``matrix_world``
    would never be worked out.
    """
    local = obj.matrix_parent_inverse @ obj.matrix_basis if obj.parent else obj.matrix_basis
    return _world(obj.parent) @ local if obj.parent else local.copy()


#: The kinds of datablock a glTF import makes, in the order they let go of each other.
_GLTF_DATA = (
    "meshes", "armatures", "cameras", "lights", "actions", "materials", "node_groups",
    "images", "textures",
)


_normal_attribute = ContextVar("kinema_gltf_normal_attribute", default=None)


class GltfNormals:
    """Blender's glTF import hook, active only during Kinema's own import.

    Blender encodes normals relative to each smoothing fan. Two copies of the
    same normal across a UV seam can therefore decode to different floats.
    Ask the importer to carry the source vectors as a temporary point attribute
    too, using its own mapping from glTF indices to Blender vertices.
    """

    def gather_import_mesh_before_hook(self, mesh, gltf):
        name = _normal_attribute.get()
        if name is None:
            return
        for prim in mesh.primitives:
            index = prim.attributes.get("NORMAL")
            if (
                index is None
                or gltf.data.accessors[index].component_type != 5126  # FLOAT
                or gltf.data.accessors[index].type != "VEC3"
                or "KHR_draco_mesh_compression" in (prim.extensions or {})
            ):
                return
        for prim in mesh.primitives:
            prim.attributes[name] = prim.attributes["NORMAL"]


def _source_normals(mesh, attribute):
    """Take back the temporary point attribute, if the importer provided it."""
    layer = mesh.attributes.get(attribute)
    if layer is None:
        return None
    source = np.empty(len(mesh.vertices) * 3, dtype=np.float32)
    layer.data.foreach_get("vector", source)
    mesh.attributes.remove(layer)
    # Like the importer, take (x, y, z) to (x, -z, y).
    source = source.reshape(-1, 3)[:, [0, 2, 1]]
    source[:, 1] *= -1
    return source


def _keep_creases(bm, normals) -> None:
    """Blender averages nearly equal normals within a smooth fan. Keep the
    split even at a shallow crease, but allow a smooth UV seam."""
    for edge in bm.edges:
        if not edge.is_contiguous:
            continue
        # The two faces run along the edge in opposite directions.
        a, b = edge.link_loops
        # Compare components exactly. Even a small tolerance can erase a
        # shallow crease, and mathutils vector equality is approximate.
        if (
            tuple(a[normals]) != tuple(b.link_loop_next[normals])
            or tuple(b[normals]) != tuple(a.link_loop_next[normals])
        ):
            edge.smooth = False


def _weld_gltf(mesh: bpy.types.Mesh, source: np.ndarray | None = None) -> None:
    """Rejoin vertices split for glTF normals and UVs, keeping both per corner.

    Blender 5.2's Merge Vertices compares normals too, so it leaves sharp edges
    split. Weld exact positions only. A distance would erase small CAD features.
    Shape keys and other point attributes can need distinct values at one position.
    """
    import bmesh

    # Decoded custom normals alone cannot distinguish a smooth UV seam from
    # a shallow crease. Leave the imported topology intact in that case.
    if mesh.has_custom_normals and source is None:
        return
    if not mesh.polygons or mesh.shape_keys or any(
        a.domain == "POINT" and not a.is_internal and a.name != "position"
        for a in mesh.attributes
    ):
        return
    name = None
    bm = bmesh.new()
    try:
        # A weld can reorder faces. Carry the original normals on their corners
        # and encode them again against the new smoothing fans afterwards.
        if source is not None:
            indices = np.empty(len(mesh.loops), dtype=np.int32)
            mesh.loops.foreach_get("vertex_index", indices)
            normals = source[indices].ravel()
            layer = mesh.attributes.new(".kinema_normals", "FLOAT_VECTOR", "CORNER")
            name = layer.name
            layer.data.foreach_set("vector", normals)
        bm.from_mesh(mesh)
        # Even with dist=0, remove_doubles can round a squared gap to zero.
        # Group by the stored coordinates without computing a distance.
        first = {}
        targets = {}
        for vertex in bm.verts:
            if vertex.link_faces:
                target = first.setdefault(tuple(vertex.co), vertex)
                if vertex is not target:
                    targets[vertex] = target
        if not targets:
            return
        bmesh.ops.weld_verts(bm, targetmap=targets)
        # Leave coincident faces alone if joining them would drop a side.
        if len(bm.faces) != len(mesh.polygons):
            return
        if name is not None:
            _keep_creases(bm, bm.loops.layers.float_vector[name])
        bm.to_mesh(mesh)
        if name is not None:
            mesh.attributes[name].data.foreach_get("vector", normals)
            mesh.normals_split_custom_set(normals.reshape(-1, 3))
    finally:
        bm.free()
        if name is not None:
            mesh.attributes.remove(mesh.attributes[name])


def _import_gltf(path: Path, collection, up_axis: str = "Z") -> list[bpy.types.Object]:
    """A glTF file's meshes, each placed as its nodes place it, and nothing else.

    The importer always reads the file as Y-up, turning every point
    ``(x, y, z)`` to ``(x, -z, y)``: +90 degrees about X. With ``up_axis``
    ``"Z"`` each mesh's placement is turned back, before the caller bakes it,
    so the file's coordinates arrive as they are.

    The importer builds the file's node tree: empties, and meshes under them.
    Each mesh keeps its own placement through the tree, unparented, as the
    COLLADA path leaves its objects; the caller bakes it with the URDF's.
    Empties, cameras, lights and armatures go, with their data. A mesh the
    file uses twice is one datablock in Blender, so each object after the
    first gets a copy: baking moves the vertices, and the copies would move
    together. Before making copies, :func:`_weld_gltf` rejoins the vertices
    split for normals and UVs, keeping the file's shading and materials.

    The importer scales by the scene's unit scale, which the URDF already
    accounts for, so it imports at 1. It is kept from writing the file's scene
    extras onto the scene, and any scene it makes for a file with several is
    removed: their meshes are the file's all the same.

    An import that fails part-way has what it made removed, and whatever the
    importer raised becomes a :class:`MeshLoadError`, so one bad file fails
    one visual.

    A link's mesh rides its link rigidly, so two kinds of file are refused:
    - an animated one, before it is read: the importer puts the file's first
      animation on what it moves, and by the time the import returns that has
      moved them off the placement the file gives, which is lost;
    - a skinned one, with everything its import made removed: its meshes come
      parented to an armature and deformed by it.
    """
    if up_axis not in GLTF_UP_AXES:
        raise ValueError(f"glTF up axis {up_axis!r}, not one of {GLTF_UP_AXES}")
    if not hasattr(bpy.ops.import_scene, "gltf"):
        raise MeshLoadError(f"{path.name}: Blender's glTF importer isn't enabled")
    if _animated(path):
        raise MeshLoadError(
            f"{path.name}: an animated glTF file; a link's mesh moves only with its link"
        )
    objects, collections = set(bpy.data.objects), set(bpy.data.collections)
    before = {kind: set(getattr(bpy.data, kind)) for kind in _GLTF_DATA}
    before["scenes"] = set(bpy.data.scenes)
    units = bpy.context.scene.unit_settings
    scale_length = units.scale_length
    attribute = "_KINEMA_" + uuid4().hex
    token = _normal_attribute.set(attribute)
    try:
        units.scale_length = 1.0
        created = _import_via_operator(
            bpy.ops.import_scene.gltf, path, collection,
            # Keep the original normals for _weld_gltf. Blender's own merge
            # rounds them and leaves sharp edges split.
            import_shading="NORMALS", merge_vertices=False, import_scene_as_collection=False,
            # Left on, the file's scene extras overwrite the user's scene's own properties.
            import_scene_extras=False,
        )
        if any(
            obj.type == "ARMATURE"
            or any(modifier.type == "ARMATURE" for modifier in getattr(obj, "modifiers", ()))
            for obj in created
        ):
            raise MeshLoadError(
                f"{path.name}: a skinned glTF mesh, deformed by an armature; a link's mesh "
                "has to be rigid"
            )
        meshes = [obj for obj in created if obj.type == "MESH"]
        for mesh in {obj.data for obj in meshes}:
            _weld_gltf(mesh, _source_normals(mesh, attribute))
    except Exception as exc:  # noqa: BLE001 - whatever the add-on raises, one visual fails
        # Failed part-way, it leaves what it had made: take that out again.
        _remove(set(bpy.data.objects) - objects, collections, before)
        if isinstance(exc, MeshLoadError):
            raise
        raise MeshLoadError(f"{path.name}: {exc}") from exc
    finally:
        _normal_attribute.reset(token)
        units.scale_length = scale_length
    placed = {obj: _world(obj) for obj in meshes}
    # Match the importer's exact axis swap. A rounded cosine can turn two
    # distinct positions on a thin CAD feature into the same float.
    turn = Matrix(((1, 0, 0, 0), (0, 0, -1, 0), (0, 1, 0, 0), (0, 0, 0, 1)))
    if up_axis == "Z":
        # The importer turned the file from Y-up to Z-up: each vertex by
        # ``turn``, and each node's placement to ``turn @ placed @ turn⁻¹``.
        # Both are undone: the placement here, the vertices once each mesh is
        # its object's own, below. Undone in the mesh, not on the placement,
        # so the mesh *is* the file's: sent back to its file's coordinates
        # (Meshes at File Origin), it is where the file has it.
        placed = {obj: turn.inverted() @ matrix @ turn for obj, matrix in placed.items()}
    shared = set()
    for obj in meshes:
        obj.parent = None
        obj.matrix_world = placed[obj]
        if obj.data in shared:
            obj.data = obj.data.copy()
        shared.add(obj.data)
    if up_axis == "Z":
        for mesh in shared:
            # Its shape keys too: a morph target comes in as them, and the mesh
            # shown is what they make of it, not its vertices.
            mesh.transform(turn.inverted(), shape_keys=True)
    _remove([obj for obj in created if obj.type != "MESH"], collections, before)
    return meshes


def _animated(path: Path) -> bool:
    """Whether a ``.glb`` or ``.gltf`` file has animations, from its JSON alone.

    False where the JSON can't be read: the importer then says what's wrong.
    """
    import json
    import struct

    try:
        with path.open("rb") as handle:
            head = handle.read(12)
            if head[:4] == b"glTF":
                length, kind = struct.unpack("<II", handle.read(8))
                if kind != 0x4E4F534A:  # "JSON": the first chunk of every GLB
                    return False
                document = json.loads(handle.read(length))
            else:
                document = json.loads(head + handle.read())
    except (OSError, ValueError, struct.error):
        return False
    return bool(document.get("animations")) if isinstance(document, dict) else False


def _remove(objects, collections: set, before: dict) -> None:
    """Remove ``objects``, then whatever the import made that nothing uses now.

    Any scene made since ``before``: a file with several scenes gets one each,
    and their objects have been moved to the link's collection by then.
    Collections made since ``collections`` and left empty, and datablocks of
    :data:`_GLTF_DATA` made since ``before`` with no users left. The importer
    may keep its images and actions with a fake user; those it made are let go.
    """
    for obj in objects:
        bpy.data.objects.remove(obj)
    for scene in set(bpy.data.scenes) - before["scenes"]:
        bpy.data.scenes.remove(scene)
    for made in set(bpy.data.collections) - collections:
        if not made.objects and not made.children:
            bpy.data.collections.remove(made)
    for kind in _GLTF_DATA:
        store = getattr(bpy.data, kind)
        for block in set(store) - before[kind]:
            if kind in ("images", "actions"):
                block.use_fake_user = False
            if block.users == 0:
                store.remove(block)


def load_mesh(
    filepath: str | Path,
    *,
    collection: bpy.types.Collection,
    name: str = "",
    gltf_up_axis: str = "Z",
) -> list[bpy.types.Object]:
    """Import one mesh file and return the objects created.

    Objects are left at the origin in file coordinates; the caller positions
    them from the URDF. ``gltf_up_axis`` says which way up a ``.glb`` or
    ``.gltf`` is written (see :data:`GLTF_UP_AXES`); other formats ignore it.
    """
    path = Path(filepath)
    if not path.is_file():
        raise MeshLoadError(f"mesh not found: {path}")

    suffix = path.suffix.lower()
    if suffix not in SUPPORTED_SUFFIXES:
        raise MeshLoadError(f"unsupported mesh format '{suffix}': {path.name}")

    if suffix == ".dae":
        # The file's <unit meter> describes its own coordinates and is
        # honoured. Its <up_axis> is not: RViz and Gazebo ignore it, so a
        # URDF's meshes are placed for coordinates as written (see io/dae.py).
        result = dae.import_dae(
            path, collection=collection, name_prefix=name or path.stem,
            apply_up_axis=False,
        )
        if not result.objects:
            raise MeshLoadError(f"{path.name}: no geometry ({'; '.join(result.warnings)})")
        return result.objects

    if suffix == ".stl":
        # global_scale=1 and forward/up set to the identity mapping: the STL
        # importer otherwise rotates Y-up files, which URDF never wants.
        objects = _import_via_operator(
            bpy.ops.wm.stl_import, path, collection,
            global_scale=1.0, forward_axis="Y", up_axis="Z",
        )
    elif suffix in (".glb", ".gltf"):
        objects = _import_gltf(path, collection, gltf_up_axis)
    elif suffix == ".obj":
        objects = _import_via_operator(
            bpy.ops.wm.obj_import, path, collection,
            global_scale=1.0, forward_axis="Y", up_axis="Z",
        )
    else:  # .ply
        objects = _import_via_operator(
            bpy.ops.wm.ply_import, path, collection, global_scale=1.0,
        )

    if not objects:
        raise MeshLoadError(f"{path.name}: importer produced no objects")

    if name:
        for index, obj in enumerate(objects):
            obj.name = name if index == 0 else f"{name}.{index:03d}"
            if obj.data is not None:
                obj.data.name = obj.name
    return objects


def _local(tag: str) -> str:
    return tag.rpartition("}")[2]


_PRIMITIVES = ("triangles", "polylist", "polygons", "lines", "tristrips", "trifans")


def _dae_names_in(elements) -> Counter:
    names = set()
    for element in elements:
        if isinstance(element.tag, str):
            tag = _local(element.tag)
            if tag == "material":
                names.update(v for v in (element.get("id"), element.get("name")) if v)
            elif tag in _PRIMITIVES and element.get("material"):
                names.add(element.get("material"))
    return Counter(names)


def _streamed(path: Path):
    for _event, element in ElementTree.iterparse(path):
        yield element
        element.clear()


def _dae_names(path: Path) -> Counter:
    # Kinema's importer names a material by its id, else its name, else the
    # symbol a primitive binds; all are names the file gives. It makes one
    # material per name in a file, so none repeats.
    try:
        return _dae_names_in(_streamed(path))
    except ElementTree.ParseError:
        # What this parser refuses, pycollada can still read, as a zipped file:
        # read the names from the tree it parses, as the importer does.
        try:
            document = dae._load_collada(path)
        except dae.DaeImportError as exc:
            raise UnreadableNames(str(exc)) from exc
        return _dae_names_in(document.xmlnode.getroot().iter())


def _gltf_json(path: Path) -> dict:
    data = path.read_bytes()
    if path.suffix.lower() == ".gltf":
        return json.loads(data.decode("utf-8"))
    # A .glb: a 12-byte header, then chunks of (length, type, data); JSON first.
    length, kind = struct.unpack_from("<II", data, 12)
    if kind != 0x4E4F534A:
        raise ValueError("no JSON chunk")
    return json.loads(data[20:20 + length].decode("utf-8"))


def _objects(value, what: str) -> list[dict]:
    if not isinstance(value, list) or not all(isinstance(item, dict) for item in value):
        raise UnreadableNames(f"its {what} are not a list of objects")
    return value


def _get(value, key):
    return value.get(key) if isinstance(value, dict) else None


def _gltf_names(path: Path) -> Counter:
    # Each material Blender's importer makes, by the name it makes it under: an
    # entry's own, or, if it has none, "Material_<index>". It makes an entry's
    # material once for the primitives without vertex colours and once for
    # those with, and, in a file whose root doesn't declare its material
    # variants, once more for each variant a primitive names. A primitive with
    # vertex colours and no material gets a "DefaultMaterial" per instance of
    # its mesh. A name can repeat, and the file's own names can match those.
    document = _gltf_json(path)
    if not isinstance(document, dict):
        raise UnreadableNames("its JSON is not an object")
    materials = _objects(document.get("materials", []), "materials")
    root = document.get("extensions")
    declared = isinstance(root, dict) and "KHR_materials_variants" in root
    nodes = _objects(document.get("nodes", []), "nodes")
    made: dict[int, set] = {}
    names = Counter()
    for number, mesh in enumerate(_objects(document.get("meshes", []), "meshes")):
        primitives = _objects(mesh.get("primitives", []), "mesh primitives")
        defaults = False
        for primitive in primitives:
            attributes = primitive.get("attributes")
            coloured = isinstance(attributes, dict) and "COLOR_0" in attributes
            if primitive.get("material") is None:
                defaults |= coloured
            else:
                made.setdefault(primitive["material"], set()).add(coloured)
            mappings = _get(_get(primitive.get("extensions"), "KHR_materials_variants"), "mappings")
            for mapping in mappings if isinstance(mappings, list) else ():
                if _get(mapping, "material") is not None:
                    key = coloured if declared else object()  # made anew each time
                    made.setdefault(mapping["material"], set()).add(key)
        if defaults:
            # A mesh is made once unless its nodes skin or morph it differently:
            # then at most once per node.
            users = [node for node in nodes if node.get("mesh") == number]
            varied = any("targets" in primitive for primitive in primitives) or any(
                "skin" in node for node in users
            )
            names["DefaultMaterial"] += max(1, len(users)) if varied else 1
    for index, material in enumerate(materials):
        name = f"Material_{index}" if material.get("name") is None else material["name"]
        if isinstance(name, str) and name:
            names[name] += max(1, len(made.get(index, ())))
    return names


def _mtl_libraries(path: Path, line: str) -> list[Path]:
    # Blender reads the rest of the line as one file, a pair of quotes taken
    # off; a line can also name several, apart by spaces.
    rest = line[len("mtllib"):].strip()
    if len(rest) > 1 and rest[0] == rest[-1] == '"':
        rest = rest[1:-1]
    whole = path.parent / rest
    return [whole] if whole.is_file() else [path.parent / name for name in rest.split()]


def _obj_names(path: Path) -> Counter:
    names = set()
    with path.open(encoding="utf-8", errors="replace") as obj:
        libraries = [
            library
            for line in obj
            if line.startswith("mtllib ")
            for library in _mtl_libraries(path, line)
        ]
    for mtl in libraries:
        if mtl.is_file():
            with mtl.open(encoding="utf-8", errors="replace") as lines:
                names.update(
                    line.split(None, 1)[1].strip()
                    for line in lines
                    if line.startswith("newmtl ") and len(line.split(None, 1)) == 2
                )
    return Counter(names)


#: Formats whose files name their materials, as ``material_names`` reads them.
NAMING_SUFFIXES = frozenset({".dae", ".glb", ".gltf", ".obj"})


def material_names(filepath: str | Path) -> Counter | None:
    """The material names a mesh file gives, as written in it, each with how
    many of its materials have it; None if it names none or its format names
    no materials. Raises UnreadableNames if the file can't be read for them.

    Blender renames a material whose name is taken, so ``Paint`` from a second
    file arrives as ``Paint.001``; these are what the file meant.
    """
    path = Path(filepath)
    suffix = path.suffix.lower()
    try:
        if suffix == ".dae":
            names = _dae_names(path)
        elif suffix in (".glb", ".gltf"):
            names = _gltf_names(path)
        elif suffix == ".obj":
            names = _obj_names(path)
        else:
            return None
    except UnreadableNames:
        raise
    except (OSError, ValueError, struct.error, ElementTree.ParseError) as exc:
        raise UnreadableNames(str(exc)) from exc
    return names or None


def make_primitive(
    kind: str,
    params: dict,
    *,
    collection: bpy.types.Collection,
    name: str = "",
) -> list[bpy.types.Object]:
    """Build a URDF geometric primitive (box / cylinder / sphere).

    Created through ``bpy.data`` and mesh ops rather than ``bpy.ops.mesh.*``,
    which depend on an active object and a usable context -- neither of which
    exists when importing from a background process or a file browser.
    """
    import bmesh

    mesh = bpy.data.meshes.new(name or kind)
    bm = bmesh.new()
    try:
        if kind == "box":
            size = params.get("size", (1.0, 1.0, 1.0))
            bmesh.ops.create_cube(bm, size=1.0)
            bmesh.ops.scale(bm, vec=tuple(float(s) for s in size), verts=bm.verts)
        elif kind == "cylinder":
            radius = float(params.get("radius", 0.5))
            length = float(params.get("length", 1.0))
            bmesh.ops.create_cone(
                bm, cap_ends=True, cap_tris=False, segments=32,
                radius1=radius, radius2=radius, depth=length,
            )
        elif kind == "sphere":
            radius = float(params.get("radius", 0.5))
            bmesh.ops.create_uvsphere(
                bm, u_segments=32, v_segments=16, radius=radius,
            )
        else:
            raise MeshLoadError(f"unknown primitive '{kind}'")
        bm.to_mesh(mesh)
    finally:
        bm.free()

    mesh.update()
    obj = bpy.data.objects.new(name or kind, mesh)
    collection.objects.link(obj)
    return [obj]
