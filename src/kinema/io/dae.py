"""COLLADA (.dae) mesh import, built on pycollada.

Blender 5.0 removed its C++ COLLADA module outright (Blender 4.5 LTS was the
last release to ship it). That is a problem for robotics specifically, because
a large share of ROS and Gazebo robot descriptions still reference ``.dae``
meshes -- so on Blender 5 an otherwise-valid URDF imports as a robot with no
visible geometry.

This module reads the subset of COLLADA that robot meshes actually use:
triangles and polylists, per-vertex normals, UVs, and a material's diffuse: a
flat colour, or a texture whose image file is on disk.
It deliberately does not attempt animation, skinning, or controllers.

Two details cause most of the "imported robot is the wrong size / lying on its
side" bugs seen in other importers, and both are handled here:

* ``<unit meter="...">`` -- CAD exporters routinely emit millimetres. A file
  with ``meter="0.001"`` whose scale is ignored produces a robot 1000x too big.
* ``<up_axis>`` -- COLLADA defaults to Y_UP, Blender is Z_UP. A ``.dae``
  opened on its own is turned to match, as Blender's old importer did.

A mesh a robot description points at is read differently, because RViz and
Gazebo, which URDF authors place their meshes by, ignore ``<up_axis>``:

* RViz loads meshes through Assimp with
  ``AI_CONFIG_IMPORT_COLLADA_IGNORE_UP_DIRECTION`` set (``ros2/rviz``,
  ``rviz_rendering/src/rviz_rendering/mesh_loader_helpers/assimp_loader.cpp``,
  Jazzy and Rolling alike).
* Gazebo's ``gz-common`` (``graphics/src/ColladaLoader.cc``) reads
  ``<unit meter>`` and scales the mesh by it, and reads no up axis at all.

So the URDF path, ``io/meshes.py``, passes ``apply_up_axis=False``: the
file's units, and its own node transforms, but never a turn for its up axis.
A Y_UP-tagged mesh turned anyway lands 90 degrees about X off its link.
"""

from __future__ import annotations

import copy
import io
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import unquote, urlparse

import bpy
import numpy as np
from mathutils import Matrix

# Rotations that bring each COLLADA up-axis into Blender's Z-up world.
_UP_AXIS_TO_ZUP: dict[str, Matrix] = {
    "Y_UP": Matrix.Rotation(1.5707963267948966, 4, "X"),
    "Z_UP": Matrix.Identity(4),
    "X_UP": Matrix.Rotation(1.5707963267948966, 4, "Z"),
}


class DaeImportError(RuntimeError):
    """A COLLADA file could not be read."""


@dataclass
class DaeImportResult:
    objects: list[bpy.types.Object] = field(default_factory=list)
    unit_meter: float = 1.0
    up_axis: str = "Y_UP"
    warnings: list[str] = field(default_factory=list)

    @property
    def meshes(self) -> list[bpy.types.Mesh]:
        return [obj.data for obj in self.objects]


def _without_bindings(document) -> io.BytesIO:
    """The document's XML with every <bind_material> removed, however its tag is prefixed.

    It starts from the tree pycollada already parsed, not from the file: that
    covers a zipped COLLADA file, and needs no second, different XML parser to
    accept the file as pycollada's did.
    """
    from collada import xmlutil

    root = copy.deepcopy(document.xmlnode.getroot())
    for parent in list(root.iter()):
        for child in list(parent):
            if isinstance(child.tag, str) and child.tag.rpartition("}")[2] == "bind_material":
                parent.remove(child)
    return io.BytesIO(xmlutil.etree.tostring(root))


def _load_collada(filepath: Path, source=None):
    try:
        import collada
    except ImportError as exc:  # pragma: no cover - dependency is bundled
        raise DaeImportError(
            "pycollada is not available; Kinema cannot read .dae files"
        ) from exc

    if source is None:
        source = str(filepath)

    try:
        # ignore=... keeps a single malformed effect or unsupported controller
        # from aborting the whole file. Robot meshes are frequently exported by
        # CAD tools that emit slightly non-conformant COLLADA.
        return collada.Collada(
            source,
            ignore=[
                collada.common.DaeUnsupportedError,
                collada.common.DaeBrokenRefError,
            ],
        )
    except Exception as exc:  # noqa: BLE001
        raise DaeImportError(f"could not parse {filepath.name}: {exc}") from exc


def _correction_matrix(document, *, apply_unit: bool, apply_up_axis: bool) -> Matrix:
    """Build the file-level transform: unit scale, then up-axis rotation."""
    matrix = Matrix.Identity(4)

    if apply_up_axis:
        up_axis = str(getattr(document.assetInfo, "upaxis", "Y_UP") or "Y_UP")
        # pycollada may report either "Y_UP" or the enum's repr.
        up_axis = up_axis.rsplit(".", 1)[-1].upper()
        matrix = _UP_AXIS_TO_ZUP.get(up_axis, Matrix.Identity(4)) @ matrix

    if apply_unit:
        unit = getattr(document.assetInfo, "unitmeter", None)
        if unit and unit > 0 and abs(unit - 1.0) > 1e-9:
            matrix = matrix @ Matrix.Scale(unit, 4)

    return matrix


def _image_file(reference: str, folder: Path) -> Path:
    """The file an ``<image><init_from>`` names: a path or a ``file:`` URI,
    relative to the ``.dae``'s folder unless absolute, percent-escapes undone.
    A URI's host other than ``localhost`` is a network share: //host/share/x."""
    if reference.lower().startswith("file:"):
        parsed = urlparse(reference)
        reference = parsed.path
        if parsed.netloc and parsed.netloc.lower() != "localhost":
            reference = f"//{parsed.netloc}{reference}"
        # file:///C:/x parses to /C:/x.
        elif len(reference) > 2 and reference[0] == "/" and reference[2] == ":":
            reference = reference[1:]
    return folder / unquote(reference)


#: Pixels sampled for an image's mean colour: one in this many, at least
#: ``_MEAN_LEAST``, picked at random from a fixed seed. The mean of the sample
#: is the picture's to well under a percent, at a fraction of the cost of
#: converting every pixel; a regular stride could line up with a pattern in the
#: picture, as one-pixel stripes, and see only one of its colours.
_MEAN_STRIDE = 16
_MEAN_LEAST = 4096
#: Reading a picture's pixels takes 16 bytes each: 64 MB at 2048 x 2048, 1 GB
#: at 8192 x 8192. A bigger one is averaged from a copy scaled down to this.
_MEAN_PIXELS = 2048 * 2048
#: path, modification time and size -> the image's mean colour, so a picture
#: several files share is read once.
_MEANS: dict[tuple, tuple[float, float, float, float]] = {}


def _mean_colour(image: bpy.types.Image, path: Path) -> tuple[float, float, float, float]:
    """The picture's mean colour, scene-linear, as Solid view draws one.

    An 8-bit image's pixels hold its colour space's values, as stored; sRGB is
    undone pixel by pixel before averaging, since the mean of encoded values
    is darker than the picture looks."""
    stat = path.stat()
    key = (str(path), stat.st_mtime_ns, stat.st_size)
    if key not in _MEANS:
        width, height = image.size
        source = image
        if width * height > _MEAN_PIXELS:
            shrink = (_MEAN_PIXELS / (width * height)) ** 0.5
            source = image.copy()
            source.scale(max(1, int(width * shrink)), max(1, int(height * shrink)))
        try:
            pixels = np.empty(len(source.pixels), dtype=np.float32)
            source.pixels.foreach_get(pixels)
        finally:
            if source is not image:
                bpy.data.images.remove(source)
        every = pixels.reshape(-1, image.channels)
        count = max(len(every) // _MEAN_STRIDE, _MEAN_LEAST)
        if count < len(every):
            every = every[np.random.default_rng(0).integers(0, len(every), count)]
        sample = every[:, :3].astype(np.float64)
        if not image.is_float and image.colorspace_settings.name == "sRGB":
            sample = np.where(
                sample <= 0.04045, sample / 12.92, ((sample + 0.055) / 1.055) ** 2.4
            )
        rgb = sample.mean(axis=0) if len(sample) else np.full(3, 0.8)
        _MEANS[key] = (*(float(c) for c in rgb), 1.0)
    return _MEANS[key]


def _texture_image(diffuse, folder: Path, source: str, warnings: list[str]):
    """The image a texture diffuse names, loaded from beside the ``.dae``, not
    packed; one already loaded from that file is reused. None, with a warning,
    when it can't be."""
    surface = getattr(getattr(diffuse, "sampler", None), "surface", None)
    reference = getattr(getattr(surface, "image", None), "path", None)
    if not reference:
        warnings.append(f"{source}: a texture names no image file; its material is left grey")
        return None, None
    path = _image_file(reference, folder)
    if not path.is_file():
        warnings.append(
            f"{source}: texture image {reference} is not there; its material is left grey"
        )
        return None, None
    known = len(bpy.data.images)
    try:
        image = bpy.data.images.load(str(path), check_existing=True)
    except RuntimeError as exc:
        warnings.append(
            f"{source}: texture image {reference} can't be read ({exc}); "
            f"its material is left grey"
        )
        return None, None
    # Blender reads the file lazily: a picture it can't decode loads, sized 0.
    if 0 in tuple(image.size):
        if len(bpy.data.images) > known:
            # This load made it: left, a later one would reuse it, still empty,
            # after the file is mended.
            bpy.data.images.remove(image)
        warnings.append(
            f"{source}: texture image {reference} can't be read; its material is left grey"
        )
        return None, None
    return image, path


def _material_for(
    primitive,
    cache: dict[str, bpy.types.Material],
    folder: Path,
    source: str,
    warnings: list[str],
):
    """Create (or reuse) a Blender material from a COLLADA effect.

    A texture diffuse becomes an Image Texture node on the mesh's UV map,
    wired to Base Color, when its image is found from ``folder``; otherwise
    the material keeps Blender's default grey and ``warnings`` says why."""
    material = getattr(primitive, "material", None)
    if isinstance(material, str):
        # Unbound fallback path: `material` is the raw symbol from
        # <triangles material="..."> rather than a resolved Material object.
        effect, name = None, material
    else:
        effect = getattr(material, "effect", None)
        name = (
            getattr(material, "id", None)
            or getattr(material, "name", None)
            or "dae_material"
        )

    if name in cache:
        return cache[name]

    blender_material = bpy.data.materials.new(name=name)
    # Blender 5.x creates a node tree for new materials automatically, and
    # `use_nodes` is deprecated for removal in 6.0 -- only touch it on older
    # builds that still need the opt-in.
    if blender_material.node_tree is None and hasattr(blender_material, "use_nodes"):
        blender_material.use_nodes = True
    node_tree = blender_material.node_tree
    bsdf = node_tree.nodes.get("Principled BSDF") if node_tree else None

    viewport_colour = None
    if bsdf is not None and effect is not None:
        diffuse = getattr(effect, "diffuse", None)
        # diffuse is either an RGBA tuple or a Map (texture).
        if diffuse is not None and hasattr(diffuse, "sampler"):
            image, path = _texture_image(diffuse, folder, source, warnings)
            if image is not None:
                texture = node_tree.nodes.new("ShaderNodeTexImage")
                texture.image = image
                texture.location = (bsdf.location.x - 320.0, bsdf.location.y)
                node_tree.links.new(texture.outputs["Color"], bsdf.inputs["Base Color"])
                viewport_colour = _mean_colour(image, path)
        elif isinstance(diffuse, (tuple, list)) and len(diffuse) >= 3:
            rgba = tuple(diffuse[:3]) + (diffuse[3] if len(diffuse) > 3 else 1.0,)
            bsdf.inputs["Base Color"].default_value = rgba
            if len(diffuse) > 3 and diffuse[3] < 1.0:
                bsdf.inputs["Alpha"].default_value = diffuse[3]
        shininess = getattr(effect, "shininess", None)
        if isinstance(shininess, (int, float)) and shininess > 0:
            # COLLADA shininess is a Blinn exponent; map it into 0..1 roughness.
            bsdf.inputs["Roughness"].default_value = max(
                0.0, min(1.0, 1.0 - min(shininess, 128.0) / 128.0)
            )
    if bsdf is not None:
        # Solid view draws the material's viewport settings, not its nodes;
        # without these a coloured file shows grey there.
        blender_material.diffuse_color = (
            viewport_colour or bsdf.inputs["Base Color"].default_value
        )
        blender_material.roughness = bsdf.inputs["Roughness"].default_value
        blender_material.metallic = bsdf.inputs["Metallic"].default_value

    cache[name] = blender_material
    return blender_material


def _instance_key(bound_geometry) -> tuple:
    """Which geometry, placed where: one instance, whichever read found it."""
    return (
        getattr(bound_geometry.original, "id", None),
        tuple(round(float(v), 9) for v in bound_geometry.matrix.flat),
    )


def _iter_triangle_sets(bound_geometry):
    """Yield bound triangle sets, converting polylists as needed."""
    for primitive in bound_geometry.primitives():
        # BoundPolylist and BoundPolygons both expose triangleset().
        converter = getattr(primitive, "triangleset", None)
        if callable(converter):
            try:
                yield converter()
                continue
            except Exception:  # noqa: BLE001 - fall through to raw primitive
                pass
        yield primitive


def _node_transforms(document) -> dict[int, Matrix]:
    """Map geometry ``id()`` to the world matrix of the node instancing it.

    Only needed by the unbound fallback below; the normal path gets baked
    transforms from ``scene.objects()``.
    """
    transforms: dict[int, Matrix] = {}

    def walk(nodes, parent: Matrix) -> None:
        for node in nodes:
            matrix = parent
            raw = getattr(node, "matrix", None)
            if raw is not None:
                try:
                    matrix = parent @ Matrix([list(row) for row in raw])
                except Exception:  # noqa: BLE001
                    matrix = parent
            geometry = getattr(node, "geometry", None)
            if geometry is not None:
                transforms.setdefault(id(geometry), matrix)
            walk(getattr(node, "children", ()) or (), matrix)

    try:
        walk(getattr(document.scene, "nodes", ()) or (), Matrix.Identity(4))
    except Exception:  # noqa: BLE001
        pass
    return transforms


def _iter_unbound_geometries(document):
    """Last resort: read geometry straight from the library, ignoring materials.

    ``scene.objects('geometry')`` resolves each ``<instance_geometry>`` through
    its ``<bind_material>``. If an effect fails to load -- most often a
    ``<surface>`` pointing at a texture image the file never declares, which is
    common in exported robot meshes -- pycollada drops the material, the bind
    cannot resolve, and the traversal yields *nothing at all* even though the
    triangles are perfectly readable.

    Reading ``document.geometries`` directly bypasses material resolution
    entirely, so a missing texture costs the material rather than the mesh --
    but a geometry whose instance pycollada dropped also loses its node, and
    lands once, unplaced. So ``import_dae`` re-reads the file without
    bindings first, and only comes here when even that places nothing.
    """
    transforms = _node_transforms(document)
    for geometry in getattr(document, "geometries", ()) or ():
        matrix = transforms.get(id(geometry), Matrix.Identity(4))
        for primitive in getattr(geometry, "primitives", ()) or ():
            converter = getattr(primitive, "triangleset", None)
            if callable(converter):
                try:
                    yield converter(), matrix
                    continue
                except Exception:  # noqa: BLE001
                    pass
            yield primitive, matrix


def _kept_faces(faces):
    """Which of these (n, 3) faces a Blender mesh keeps, as a boolean mask.

    ``mesh.validate()`` removes a face that repeats a vertex, and all but one
    of the faces on the same three vertices, in any order or winding. This
    keeps the first of those.
    """
    ordered = np.sort(faces, axis=1)
    keep = np.zeros(len(faces), dtype=bool)
    keep[np.unique(ordered, axis=0, return_index=True)[1]] = True
    return keep & (ordered[:, 0] != ordered[:, 1]) & (ordered[:, 1] != ordered[:, 2])


def _build_mesh(name: str, triangle_set, material_for) -> bpy.types.Mesh | None:
    """Convert one bound triangle set into a Blender mesh."""
    vertices = getattr(triangle_set, "vertex", None)
    indices = getattr(triangle_set, "vertex_index", None)
    if vertices is None or indices is None or len(indices) == 0:
        return None
    if indices.ndim == 2 and indices.shape[1] != 3:
        # <lines>: two indices per element. Read three at a time below, they
        # would make triangles out of edge endpoints that the file never had.
        return None

    mesh = bpy.data.meshes.new(name)
    faces = indices.reshape(-1, 3)
    # CAD exports carry degenerate and duplicate faces, which validate() below
    # would remove. The UVs and normals are set after it, by position, so each
    # face after a removed one would take the next one's. Leave them out here,
    # and their corners with them.
    kept = _kept_faces(faces)
    faces = faces[kept]

    mesh.from_pydata(
        [tuple(v) for v in vertices],
        [],
        [tuple(int(i) for i in face) for face in faces],
    )
    mesh.update()
    if mesh.validate(verbose=False):
        # validate() returns True when it had to repair the mesh; the faces it
        # removes most often are already gone (_kept_faces).
        mesh.update()

    # UVs, if the file carries any.
    texcoords = getattr(triangle_set, "texcoordset", None)
    texcoord_indices = getattr(triangle_set, "texcoord_indexset", None)
    if texcoords is not None and len(texcoords) and texcoord_indices is not None:
        try:
            uv_layer = mesh.uv_layers.new(name="UVMap")
            uvs = texcoords[0]
            uv_index = texcoord_indices[0].reshape(-1, 3)[kept].reshape(-1)
            flat = [0.0] * (len(mesh.loops) * 2)
            for loop_index in range(min(len(mesh.loops), len(uv_index))):
                u, v = uvs[uv_index[loop_index]][:2]
                flat[loop_index * 2] = float(u)
                flat[loop_index * 2 + 1] = float(v)
            uv_layer.data.foreach_set("uv", flat)
        except Exception:  # noqa: BLE001 - UVs are cosmetic; never fail import
            pass

    # Normals: prefer the file's, otherwise smooth-shade nothing and let
    # Blender compute face normals.
    normals = getattr(triangle_set, "normal", None)
    normal_indices = getattr(triangle_set, "normal_index", None)
    if normals is not None and normal_indices is not None and len(normals):
        try:
            flat_indices = normal_indices.reshape(-1, 3)[kept].reshape(-1)
            loop_normals = [
                tuple(normals[flat_indices[i]]) for i in range(len(mesh.loops))
            ]
            # Smooth first: custom normals are stored relative to the smoothing
            # fans that exist when they are set. Marking faces smooth afterwards
            # merges those fans and Blender averages the normals across them.
            for polygon in mesh.polygons:
                polygon.use_smooth = True
            mesh.normals_split_custom_set(loop_normals)
        except Exception:  # noqa: BLE001 - bad normals should not fail import
            pass

    material = material_for(triangle_set)
    if material is not None:
        mesh.materials.append(material)

    return mesh


def import_dae(
    filepath: str | Path,
    *,
    collection: bpy.types.Collection | None = None,
    apply_unit_scale: bool = True,
    apply_up_axis: bool = True,
    name_prefix: str = "",
) -> DaeImportResult:
    """Import a COLLADA file and return the objects created.

    Args:
        filepath: the .dae file to read.
        collection: collection to link objects into; defaults to the scene's.
        apply_unit_scale: honour ``<unit meter="...">``. Disable only if the
            caller has already accounted for the file's units.
        apply_up_axis: honour ``<up_axis>``. Disable for files known to be
            authored Z-up despite declaring otherwise, which includes every
            mesh a robot description points at (see the module docstring).
        name_prefix: prepended to created object names, to keep link meshes
            from different robots distinguishable in the outliner.
    """
    path = Path(filepath)
    if not path.is_file():
        raise DaeImportError(f"no such file: {path}")

    document = _load_collada(path)
    result = DaeImportResult(
        unit_meter=float(getattr(document.assetInfo, "unitmeter", 1.0) or 1.0),
        up_axis=str(getattr(document.assetInfo, "upaxis", "Y_UP") or "Y_UP"),
    )

    if document.scene is None:
        raise DaeImportError(f"{path.name} contains no visual scene")

    correction = _correction_matrix(
        document, apply_unit=apply_unit_scale, apply_up_axis=apply_up_axis
    )
    target = collection or bpy.context.scene.collection
    material_cache: dict[str, bpy.types.Material] = {}

    def material_for(primitive):
        return _material_for(
            primitive, material_cache, path.parent, path.name, result.warnings
        )

    stem = name_prefix or path.stem

    def emit(triangle_set, extra: Matrix) -> None:
        name = f"{stem}" if not result.objects else f"{stem}.{len(result.objects):03d}"
        try:
            mesh = _build_mesh(name, triangle_set, material_for)
        except Exception as exc:  # noqa: BLE001
            result.warnings.append(f"skipped a primitive in {path.name}: {exc}")
            return
        if mesh is None:
            return
        obj = bpy.data.objects.new(name, mesh)
        obj.matrix_world = correction @ extra
        target.objects.link(obj)
        result.objects.append(obj)

    # Preferred path: scene traversal bakes each node's transform into the
    # vertices and resolves materials, so only the file-level correction remains.
    placed = []
    for bound_geometry in document.scene.objects("geometry"):
        placed.append(_instance_key(bound_geometry))
        for triangle_set in _iter_triangle_sets(bound_geometry):
            emit(triangle_set, Matrix.Identity(4))

    # pycollada drops each <instance_geometry> whose material fails to bind --
    # one node or all of them -- and the node placing it goes with it. The
    # failure is among document.errors, so when there are any, read the file
    # again without bindings and import what the first read lost, where its
    # node puts it, without material. With no <bind_material> left, no binding
    # can fail. The re-read only adds: if it fails, the import keeps what the
    # first read gave, as it did before the re-read existed.
    unbound = None
    if getattr(document, "errors", None):
        try:
            unbound = _load_collada(path, source=_without_bindings(document))
        except Exception as exc:  # noqa: BLE001
            result.warnings.append(
                f"{path.name}: could not re-read the file without material "
                f"bindings ({exc}); an instance whose material failed to bind "
                f"may be missing"
            )
    if unbound is not None:
        lost = 0
        for bound_geometry in unbound.scene.objects("geometry"):
            key = _instance_key(bound_geometry)
            if key in placed:
                placed.remove(key)
                continue
            lost += 1
            for triangle_set in _iter_triangle_sets(bound_geometry):
                emit(triangle_set, Matrix.Identity(4))
        if lost:
            result.warnings.append(
                f"{path.name}: material binding failed for {lost} instance(s) "
                f"(often a missing texture); imported them without materials"
            )

    if not result.objects and getattr(document, "geometries", None):
        result.warnings.append(
            f"{path.name}: no geometry instance could be read; imported the "
            f"library geometry without placement or materials"
        )
        for triangle_set, matrix in _iter_unbound_geometries(document):
            emit(triangle_set, matrix)

    if not result.objects:
        result.warnings.append(f"{path.name} produced no geometry")

    return result
