"""Materials on an imported robot: one per finish, and coloured in Solid view.

Require a real ``bpy``; run via ``dev.py test``.
"""

from __future__ import annotations

import base64
import importlib
import json
import struct
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest

from ..conftest import requires_bpy

pytestmark = requires_bpy

BLUE = (0.1, 0.3, 0.8, 1.0)
RED = (0.8, 0.1, 0.1, 1.0)


@pytest.fixture
def kin(addon):
    return importlib.import_module(f"{addon.__name__}.rig.kinematics")


@pytest.fixture
def builder(addon):
    return importlib.import_module(f"{addon.__name__}.rig.builder")


@pytest.fixture
def meshes(addon):
    return importlib.import_module(f"{addon.__name__}.io.meshes")


@pytest.fixture
def materials(addon):
    return importlib.import_module(f"{addon.__name__}.rig.materials")


@pytest.fixture
def images():
    """Images a test makes are removed after it."""
    import bpy

    before = set(bpy.data.images)
    yield
    for image in list(bpy.data.images):
        if image not in before:
            bpy.data.images.remove(image)


def _painted_dae(path, material, rgba, shininess=32.0):
    """One triangle in one material of a flat colour."""
    colour = " ".join(str(c) for c in rgba)
    path.write_text(f"""<?xml version="1.0" encoding="utf-8"?>
<COLLADA xmlns="http://www.collada.org/2005/11/COLLADASchema" version="1.4.1">
  <asset><unit name="meter" meter="1"/><up_axis>Z_UP</up_axis></asset>
  <library_effects><effect id="fx"><profile_COMMON><technique sid="common"><phong>
    <diffuse><color>{colour}</color></diffuse>
    <shininess><float>{shininess}</float></shininess>
  </phong></technique></profile_COMMON></effect></library_effects>
  <library_materials><material id="{material}" name="{material}">
    <instance_effect url="#fx"/></material></library_materials>
  <library_geometries><geometry id="tri"><mesh>
    <source id="pos"><float_array id="pos-a" count="9">0 0 0 0.1 0 0 0 0.1 0</float_array>
      <technique_common><accessor source="#pos-a" count="3" stride="3">
        <param name="X" type="float"/><param name="Y" type="float"/><param name="Z" type="float"/>
      </accessor></technique_common></source>
    <vertices id="vtx"><input semantic="POSITION" source="#pos"/></vertices>
    <triangles count="1" material="paint"><input semantic="VERTEX" source="#vtx" offset="0"/>
      <p>0 1 2</p></triangles>
  </mesh></geometry></library_geometries>
  <library_visual_scenes><visual_scene id="Scene"><node id="n">
    <instance_geometry url="#tri"><bind_material><technique_common>
      <instance_material symbol="paint" target="#{material}"/>
    </technique_common></bind_material></instance_geometry>
  </node></visual_scene></library_visual_scenes>
  <scene><instance_visual_scene url="#Scene"/></scene>
</COLLADA>
""", encoding="utf-8")


def _build(kin, builder, folder, links, *, warnings=False):
    """A chain of links joined by revolute joints, ``links`` mapping each to its
    visuals' mesh files (or to a URDF ``<color>`` rgba for a box). Unless
    ``warnings``, the build must give none."""
    yourdfpy = pytest.importorskip("yourdfpy")
    resolve = importlib.import_module(f"{builder.__package__.rpartition('.')[0]}.io.resolve")
    parts, previous = [], None
    for index, (name, visuals) in enumerate(links.items()):
        if isinstance(visuals, tuple):
            body = (
                '<visual><geometry><box size="0.1 0.1 0.1"/></geometry>'
                f'<material name="paint_{name}"><color rgba="{" ".join(map(str, visuals))}"/>'
                "</material></visual>"
            )
        else:
            body = "".join(
                f'<visual><geometry><mesh filename="{mesh}"/></geometry></visual>'
                for mesh in visuals
            )
        parts.append(f'<link name="{name}">{body}</link>')
        if previous is not None:
            parts.append(
                f'<joint name="j{index}" type="revolute"><parent link="{previous}"/>'
                f'<child link="{name}"/><origin xyz="0 0 0.2"/><axis xyz="0 0 1"/>'
                '<limit lower="-1" upper="1" effort="1" velocity="1"/></joint>'
            )
        previous = name
    path = folder / "painted.urdf"
    path.write_text(f'<robot name="painted">{"".join(parts)}</robot>', encoding="utf-8")
    model = kin.model_from_urdf(
        yourdfpy.URDF.load(str(path), build_scene_graph=True, load_meshes=False),
        resolve.make_mesh_resolver(path),
    )
    result = builder.build_rig(model, builder.RigBuildOptions())
    assert warnings or not result.warnings, result.warnings
    return result


def _used(result) -> set:
    """The materials on a robot's meshes."""
    return {slot.material for obj in result.mesh_objects for slot in obj.material_slots}


class TestSolidView:
    def test_a_dae_colour_shows_in_solid_view(self, addon, tmp_path, clean_scene):
        dae = importlib.import_module(f"{addon.__name__}.io.dae")
        _painted_dae(tmp_path / "blue.dae", "Paint", BLUE, shininess=64.0)
        material = dae.import_dae(tmp_path / "blue.dae").objects[0].material_slots[0].material
        bsdf = material.node_tree.nodes["Principled BSDF"]
        assert tuple(bsdf.inputs["Base Color"].default_value) == pytest.approx(BLUE)
        assert bsdf.inputs["Roughness"].default_value == pytest.approx(0.5)
        assert tuple(material.diffuse_color) == pytest.approx(BLUE)
        assert material.roughness == pytest.approx(0.5)

    def test_a_urdf_colour_shows_in_solid_view(self, kin, builder, tmp_path, clean_scene):
        result = _build(kin, builder, tmp_path, {"base": RED})
        (material,) = _used(result)
        assert tuple(material.node_tree.nodes["Principled BSDF"].inputs["Base Color"]
                     .default_value) == pytest.approx(RED)
        assert tuple(material.diffuse_color) == pytest.approx(RED)


class TestOneMaterialPerFinish:
    @pytest.fixture
    def painted(self, kin, builder, tmp_path, clean_scene):
        """Three links: two files in the same blue "Paint", and one whose "Paint" is red."""
        _painted_dae(tmp_path / "blue_a.dae", "Paint", BLUE)
        _painted_dae(tmp_path / "blue_b.dae", "Paint", BLUE)
        _painted_dae(tmp_path / "red.dae", "Paint", RED)
        _painted_dae(tmp_path / "rubber.dae", "Rubber", BLUE)
        return _build(kin, builder, tmp_path, {
            "base": ["blue_a.dae"],
            "upper": ["blue_b.dae", "rubber.dae"],
            "tool": ["red.dae"],
        })

    @staticmethod
    def _used(result) -> set:
        assert len(result.mesh_objects) == 4, "precondition: one object per file"
        return _used(result)

    def test_the_same_finish_in_two_files_is_one_material(self, painted):
        used = self._used(painted)
        blue_paint = [m for m in used if m.name.startswith("Paint")
                      and tuple(m.diffuse_color) == pytest.approx(BLUE)]
        assert len(blue_paint) == 1, sorted(m.name for m in used)
        assert blue_paint[0].users == 2

    def test_the_same_name_in_another_colour_stays_apart(self, painted):
        used = self._used(painted)
        paints = sorted(tuple(round(c, 3) for c in m.diffuse_color)
                        for m in used if m.name.startswith("Paint"))
        assert paints == sorted([tuple(round(c, 3) for c in BLUE),
                                 tuple(round(c, 3) for c in RED)])

    def test_another_name_in_the_same_colour_stays_apart(self, painted):
        used = self._used(painted)
        assert sorted(m.name.split(".")[0] for m in used) == ["Paint", "Paint", "Rubber"]

    def test_the_copies_are_removed(self, painted):
        import bpy

        assert len(bpy.data.materials) == 3, sorted(m.name for m in bpy.data.materials)

    def test_a_second_robot_keeps_its_own(self, kin, builder, painted, tmp_path):
        first = {m.name for m in _used(painted)}
        second_folder = tmp_path / "second"
        second_folder.mkdir()
        for name in ("blue_a", "blue_b", "red", "rubber"):
            (second_folder / f"{name}.dae").write_bytes((tmp_path / f"{name}.dae").read_bytes())
        again = _build(kin, builder, second_folder, {
            "base": ["blue_a.dae"], "upper": ["blue_b.dae", "rubber.dae"], "tool": ["red.dae"],
        })
        second = {m.name for m in _used(again)}
        assert len(first) == len(second) == 3
        assert not first & second

    def test_the_same_name_and_colour_in_another_shine_stays_apart(
        self, kin, builder, tmp_path, clean_scene
    ):
        _painted_dae(tmp_path / "glossy.dae", "Paint", BLUE, shininess=128.0)
        _painted_dae(tmp_path / "matt.dae", "Paint", BLUE, shininess=4.0)
        result = _build(kin, builder, tmp_path, {"base": ["glossy.dae"], "tool": ["matt.dae"]})
        assert sorted(round(m.roughness, 3) for m in _used(result)) == [0.0, 0.969]

    def test_a_number_the_file_gave_a_name_is_kept(self, kin, builder, tmp_path, clean_scene):
        """``Paint.100`` and ``Paint.200`` are two names, not one with Blender's suffix."""
        _painted_dae(tmp_path / "a.dae", "Paint.100", BLUE)
        _painted_dae(tmp_path / "b.dae", "Paint.200", BLUE)
        result = _build(kin, builder, tmp_path, {"base": ["a.dae"], "tool": ["b.dae"]})
        assert sorted(m.name for m in _used(result)) == ["Paint.100", "Paint.200"]

    def test_a_number_is_kept_next_to_the_bare_name(self, kin, builder, tmp_path, clean_scene):
        """One file's ``Paint`` and another's ``Paint.005`` are two names."""
        _painted_dae(tmp_path / "a.dae", "Paint", BLUE)
        _painted_dae(tmp_path / "b.dae", "Paint.005", BLUE)
        result = _build(kin, builder, tmp_path, {"base": ["a.dae"], "tool": ["b.dae"]})
        assert sorted(m.name for m in _used(result)) == ["Paint", "Paint.005"]

    def test_a_number_is_kept_after_another_robots_bare_name(
        self, kin, builder, tmp_path, clean_scene
    ):
        """A first robot's ``Paint`` doesn't make a second's ``Paint.100`` its ``Paint``."""
        first, second = tmp_path / "first", tmp_path / "second"
        first.mkdir()
        second.mkdir()
        _painted_dae(first / "p.dae", "Paint", BLUE)
        _build(kin, builder, first, {"base": ["p.dae"]})
        _painted_dae(second / "a.dae", "Paint.100", BLUE)
        _painted_dae(second / "b.dae", "Paint", BLUE)
        result = _build(kin, builder, second, {"base": ["a.dae"], "tool": ["b.dae"]})
        used = _used(result)
        assert len(used) == 2, sorted(m.name for m in used)
        assert "Paint.100" in {m.name for m in used}


def _textured_glb(path, material_name="Skin"):
    """A triangle whose material, "Skin" unless named, shows a 4x4 picture,
    written as a ``.glb``, which embeds the picture, then removed."""
    import bpy

    picture = bpy.data.images.new("tex", 4, 4)
    picture.pixels.foreach_set(np.tile([0.2, 0.6, 0.9, 1.0], 16).astype(np.float32))
    picture.filepath_raw = str(path.with_suffix(".png"))
    picture.file_format = "PNG"
    picture.save()
    material = bpy.data.materials.new(material_name)
    tree = material.node_tree
    node = tree.nodes.new("ShaderNodeTexImage")
    node.image = picture
    tree.links.new(node.outputs["Color"], tree.nodes["Principled BSDF"].inputs["Base Color"])
    mesh = bpy.data.meshes.new("skin")
    mesh.from_pydata([(0, 0, 0), (0.1, 0, 0), (0, 0.1, 0)], [], [(0, 1, 2)])
    mesh.uv_layers.new()
    mesh.materials.append(material)
    obj = bpy.data.objects.new("skin", mesh)
    scene = bpy.context.scene
    scene.collection.objects.link(obj)
    for other in scene.objects:
        other.select_set(other == obj)
    bpy.ops.export_scene.gltf(filepath=str(path), export_format="GLB", use_selection=True)
    bpy.data.objects.remove(obj)
    bpy.data.meshes.remove(mesh)
    bpy.data.materials.remove(material)
    bpy.data.images.remove(picture)


class TestPictures:
    def test_an_embedded_picture_is_one_material_across_files(
        self, kin, builder, tmp_path, clean_scene, images
    ):
        """Each import of a ``.glb`` unpacks its picture again, as another image
        with no file and a numbered name."""
        import bpy

        _textured_glb(tmp_path / "skin.glb")
        result = _build(kin, builder, tmp_path, {"base": ["skin.glb"], "tool": ["skin.glb"]})
        pictures = [image for image in bpy.data.images if image.packed_file is not None]
        assert len(pictures) == 2, "precondition: one picture per import"
        assert not any(image.filepath for image in pictures), "precondition: in no file"
        (skin,) = _used(result)
        assert skin.users == 2

    def test_a_glb_name_ending_in_digits_is_one_material_across_files(
        self, kin, builder, tmp_path, clean_scene, images
    ):
        """The second import's "Coat.100" arrives as "Coat.001": the file says
        what it was."""
        import bpy

        _textured_glb(tmp_path / "coat.glb", "Coat.100")
        result = _build(kin, builder, tmp_path, {"base": ["coat.glb"], "tool": ["coat.glb"]})
        (coat,) = _used(result)
        assert coat.name == "Coat.100" and coat.users == 2
        assert "Coat.001" not in bpy.data.materials, "the copy is removed"

    def test_a_picture_edited_in_memory_is_another(self, materials, tmp_path, clean_scene,
                                                   images):
        """Two images of one file are the same picture until one is edited."""
        import bpy

        picture = bpy.data.images.new("pic", 4, 4)
        picture.filepath_raw = str(tmp_path / "pic.png")
        picture.file_format = "PNG"
        picture.save()
        first, second = (
            _showing(bpy.data.images.load(str(tmp_path / "pic.png"), check_existing=False))
            for _ in range(2)
        )
        assert materials.fingerprint(first) == materials.fingerprint(second)
        edited = second.node_tree.nodes["Image Texture"].image
        edited.pixels.foreach_set(np.ones(len(edited.pixels), dtype=np.float32))
        assert edited.filepath == first.node_tree.nodes["Image Texture"].image.filepath
        assert materials.fingerprint(first) != materials.fingerprint(second)


_ON_WINDOWS = pytest.mark.skipif(sys.platform != "win32", reason="drive letters")

#: The picture ``_picture`` writes: its top half red, its bottom half grey at
#: 128 of 255, as an 8-bit sRGB PNG stores them.
_GREY = 128 / 255


def _linear(value):
    """An sRGB-encoded channel value, scene-linear."""
    return value / 12.92 if value <= 0.04045 else ((value + 0.055) / 1.055) ** 2.4


#: Its mean colour in scene-linear, which Solid view draws: each half's colour
#: undone from sRGB, then averaged.
PICTURE_MEAN = (
    (1.0 + _linear(_GREY)) / 2, _linear(_GREY) / 2, _linear(_GREY) / 2, 1.0
)


def _picture(path, size=64):
    """Write ``path`` as an 8-bit sRGB PNG, top half red, bottom half grey."""
    import bpy

    image = bpy.data.images.new("picture", size, size)
    pixels = np.empty((size, size, 4), dtype=np.float32)
    pixels[: size // 2] = (_GREY, _GREY, _GREY, 1.0)
    pixels[size // 2:] = (1.0, 0.0, 0.0, 1.0)
    image.pixels.foreach_set(pixels.reshape(-1))
    image.filepath_raw = str(path)
    image.file_format = "PNG"
    image.save()
    bpy.data.images.remove(image)


def _textured_dae(path, material, image):
    """One UV-mapped triangle whose material's diffuse is a texture of the
    file ``image`` names, as written in its ``<init_from>``."""
    path.write_text(f"""<?xml version="1.0" encoding="utf-8"?>
<COLLADA xmlns="http://www.collada.org/2005/11/COLLADASchema" version="1.4.1">
  <asset><unit name="meter" meter="1"/><up_axis>Z_UP</up_axis></asset>
  <library_images><image id="pic" name="pic"><init_from>{image}</init_from></image>
  </library_images>
  <library_effects><effect id="fx"><profile_COMMON>
    <newparam sid="pic-surface"><surface type="2D"><init_from>pic</init_from></surface>
    </newparam>
    <newparam sid="pic-sampler"><sampler2D><source>pic-surface</source></sampler2D>
    </newparam>
    <technique sid="common"><phong>
      <diffuse><texture texture="pic-sampler" texcoord="UVMap"/></diffuse>
    </phong></technique>
  </profile_COMMON></effect></library_effects>
  <library_materials><material id="{material}" name="{material}">
    <instance_effect url="#fx"/></material></library_materials>
  <library_geometries><geometry id="tri"><mesh>
    <source id="pos"><float_array id="pos-a" count="9">0 0 0 0.1 0 0 0 0.1 0</float_array>
      <technique_common><accessor source="#pos-a" count="3" stride="3">
        <param name="X" type="float"/><param name="Y" type="float"/><param name="Z" type="float"/>
      </accessor></technique_common></source>
    <source id="uv"><float_array id="uv-a" count="6">0 0 1 0 0 1</float_array>
      <technique_common><accessor source="#uv-a" count="3" stride="2">
        <param name="S" type="float"/><param name="T" type="float"/>
      </accessor></technique_common></source>
    <vertices id="vtx"><input semantic="POSITION" source="#pos"/></vertices>
    <triangles count="1" material="paint">
      <input semantic="VERTEX" source="#vtx" offset="0"/>
      <input semantic="TEXCOORD" source="#uv" offset="1" set="0"/>
      <p>0 0 1 1 2 2</p></triangles>
  </mesh></geometry></library_geometries>
  <library_visual_scenes><visual_scene id="Scene"><node id="n">
    <instance_geometry url="#tri"><bind_material><technique_common>
      <instance_material symbol="paint" target="#{material}"/>
    </technique_common></bind_material></instance_geometry>
  </node></visual_scene></library_visual_scenes>
  <scene><instance_visual_scene url="#Scene"/></scene>
</COLLADA>
""", encoding="utf-8")


def _base_colour_image(material):
    """The image wired to the material's Base Color, or None."""
    links = material.node_tree.nodes["Principled BSDF"].inputs["Base Color"].links
    if not links:
        return None
    node = links[0].from_node
    assert node.type == "TEX_IMAGE"
    return node.image


class TestDaeTextures:
    """A ``.dae`` whose diffuse is a texture: its picture, from beside the file."""

    @pytest.fixture
    def dae(self, addon):
        return importlib.import_module(f"{addon.__name__}.io.dae")

    def test_the_picture_is_wired_to_base_color(self, dae, tmp_path, clean_scene, images):
        _picture(tmp_path / "skin.png")
        _textured_dae(tmp_path / "skin.dae", "Skin", "skin.png")
        result = dae.import_dae(tmp_path / "skin.dae")

        assert not result.warnings, result.warnings
        obj = result.objects[0]
        assert [layer.name for layer in obj.data.uv_layers] == ["UVMap"]
        image = _base_colour_image(obj.material_slots[0].material)
        assert image is not None, "the texture was dropped"
        assert Path(image.filepath).resolve() == (tmp_path / "skin.png").resolve()
        assert image.packed_file is None, "loaded, not packed"

    def test_solid_view_shows_the_pictures_mean(self, dae, tmp_path, clean_scene, images):
        _picture(tmp_path / "skin.png")
        _textured_dae(tmp_path / "skin.dae", "Skin", "skin.png")
        material = dae.import_dae(tmp_path / "skin.dae").objects[0].material_slots[0].material
        assert tuple(material.diffuse_color) == pytest.approx(PICTURE_MEAN, abs=1e-3)

    def test_a_big_picture_is_averaged_from_a_smaller_copy(
        self, dae, tmp_path, clean_scene, images, monkeypatch
    ):
        """Its mean is still the picture's, and the copy doesn't stay behind."""
        import bpy

        monkeypatch.setattr(dae, "_MEAN_PIXELS", 16 * 16)
        _picture(tmp_path / "skin.png")
        _textured_dae(tmp_path / "skin.dae", "Skin", "skin.png")
        material = dae.import_dae(tmp_path / "skin.dae").objects[0].material_slots[0].material
        assert tuple(material.diffuse_color) == pytest.approx(PICTURE_MEAN, abs=0.03)
        assert [i.name for i in bpy.data.images if i.source == "FILE"] == ["skin.png"]

    def test_a_striped_picture_is_seen_whole(self, dae, tmp_path, clean_scene, images):
        """One-pixel stripes of red and blue average to half of each: a sample
        that fell in step with them would see one colour."""
        import bpy

        size = 256
        assert size * size // dae._MEAN_STRIDE >= dae._MEAN_LEAST, "precondition: sampled"
        image = bpy.data.images.new("stripes", size, size)
        pixels = np.zeros((size, size, 4), dtype=np.float32)
        pixels[:, 0::2] = (1.0, 0.0, 0.0, 1.0)
        pixels[:, 1::2] = (0.0, 0.0, 1.0, 1.0)
        image.pixels.foreach_set(pixels.reshape(-1))
        image.filepath_raw = str(tmp_path / "stripes.png")
        image.file_format = "PNG"
        image.save()
        bpy.data.images.remove(image)
        _textured_dae(tmp_path / "stripes.dae", "Stripes", "stripes.png")
        material = dae.import_dae(tmp_path / "stripes.dae").objects[0].material_slots[0].material
        assert tuple(material.diffuse_color) == pytest.approx((0.5, 0.0, 0.5, 1.0), abs=0.03)

    @pytest.mark.parametrize(
        ("reference", "expected"),
        [
            ("file://server/share/skin.png", "//server/share/skin.png"),
            # A drive letter is a drive only on Windows; elsewhere C: is a folder.
            pytest.param(
                "file://C:/pictures/skin.png", "C:/pictures/skin.png", marks=_ON_WINDOWS,
            ),
            pytest.param(
                "file://localhost/C:/pictures/skin.png", "C:/pictures/skin.png",
                marks=_ON_WINDOWS,
            ),
            pytest.param(
                "file:///C:/pictures/my%20skin.png", "C:/pictures/my skin.png",
                marks=_ON_WINDOWS,
            ),
        ],
    )
    def test_a_uri_names_its_file(self, dae, tmp_path, reference, expected):
        """A host other than localhost is a network share, not a local folder."""
        assert dae._image_file(reference, tmp_path) == Path(expected)

    def test_a_localhost_uri_names_a_local_file(self, dae, tmp_path):
        """``localhost`` is no host, on every platform."""
        uri = tmp_path.as_uri().replace("file://", "file://localhost", 1)
        assert dae._image_file(uri, tmp_path / "elsewhere") == tmp_path

    @pytest.mark.parametrize("written", ["pictures/my%20skin.png", "URI"])
    def test_the_file_is_found_as_written(
        self, dae, tmp_path, clean_scene, images, written
    ):
        """Relative to the ``.dae``, with escapes undone, or a ``file:`` URI."""
        (tmp_path / "pictures").mkdir()
        _picture(tmp_path / "pictures" / "my skin.png")
        if written == "URI":
            written = (tmp_path / "pictures" / "my skin.png").as_uri()
        _textured_dae(tmp_path / "skin.dae", "Skin", written)
        result = dae.import_dae(tmp_path / "skin.dae")
        assert not result.warnings, result.warnings
        assert _base_colour_image(result.objects[0].material_slots[0].material) is not None

    @pytest.mark.parametrize("problem", ["missing", "unreadable"])
    def test_a_picture_that_cant_be_had_leaves_it_grey_with_a_warning(
        self, dae, tmp_path, clean_scene, images, problem
    ):
        if problem == "unreadable":
            (tmp_path / "skin.png").write_bytes(b"not a picture")
        _textured_dae(tmp_path / "skin.dae", "Skin", "skin.png")
        result = dae.import_dae(tmp_path / "skin.dae")

        assert result.objects, "the geometry was lost with the picture"
        material = result.objects[0].material_slots[0].material
        assert _base_colour_image(material) is None
        bsdf = material.node_tree.nodes["Principled BSDF"]
        grey = tuple(bsdf.inputs["Base Color"].default_value)
        assert grey == pytest.approx((0.8, 0.8, 0.8, 1.0))
        assert tuple(material.diffuse_color) == pytest.approx(grey)
        expected = "is not there" if problem == "missing" else "can't be read"
        assert any("skin.png" in w and expected in w for w in result.warnings), result.warnings
        # Left, a later import would reuse the empty image after the file is mended.
        import bpy

        assert not [i.name for i in bpy.data.images if i.source == "FILE"]

    def test_one_picture_in_two_files_is_one_material(
        self, kin, builder, tmp_path, clean_scene, images
    ):
        """One finish (#106): the same name and picture, so one material and
        one image."""
        import bpy

        _picture(tmp_path / "skin.png")
        _textured_dae(tmp_path / "a.dae", "Skin", "skin.png")
        _textured_dae(tmp_path / "b.dae", "Skin", "skin.png")
        result = _build(kin, builder, tmp_path, {"base": ["a.dae"], "tool": ["b.dae"]})
        (skin,) = _used(result)
        assert skin.users == 2
        assert [i.name for i in bpy.data.images if i.source == "FILE"] == ["skin.png"]

    def test_the_same_name_on_another_picture_stays_apart(
        self, kin, builder, tmp_path, clean_scene, images
    ):
        (tmp_path / "other").mkdir()
        _picture(tmp_path / "skin.png")
        _picture(tmp_path / "other" / "skin.png", size=32)
        _textured_dae(tmp_path / "a.dae", "Skin", "skin.png")
        _textured_dae(tmp_path / "b.dae", "Skin", "other/skin.png")
        result = _build(kin, builder, tmp_path, {"base": ["a.dae"], "tool": ["b.dae"]})
        used = _used(result)
        assert len(used) == 2, sorted(m.name for m in used)
        assert {Path(_base_colour_image(m).filepath).parent.name for m in used} == {
            tmp_path.name, "other"
        }


def _showing(image):
    import bpy

    material = bpy.data.materials.new("Pic")
    tree = material.node_tree
    node = tree.nodes.new("ShaderNodeTexImage")
    node.image = image
    tree.links.new(node.outputs["Color"], tree.nodes["Principled BSDF"].inputs["Base Color"])
    return material


class TestEverySettingCounts:
    @pytest.fixture
    def pair(self, clean_scene):
        import bpy

        return bpy.data.materials.new("Paint"), bpy.data.materials.new("Paint")

    def test_a_setting_outside_the_nodes(self, materials, pair):
        first, second = pair
        assert materials.fingerprint(first) == materials.fingerprint(second)
        second.use_transparent_shadow = not first.use_transparent_shadow
        assert materials.fingerprint(first) != materials.fingerprint(second)

    def test_a_stop_on_a_colour_ramp(self, materials, pair):
        """A setting inside a node's settings: the ramp's stops."""
        for material in pair:
            material.node_tree.nodes.new("ShaderNodeValToRGB")
        first, second = pair
        assert materials.fingerprint(first) == materials.fingerprint(second)
        second.node_tree.nodes["Color Ramp"].color_ramp.elements[1].position = 0.7
        assert materials.fingerprint(first) != materials.fingerprint(second)

    def test_a_node_group_by_what_it_holds(self, materials, pair):
        """Two imports' copies of one group, ``Group`` and ``Group.001``, are one."""
        import bpy

        groups = []
        for material in pair:
            group = bpy.data.node_groups.new("Group", "ShaderNodeTree")
            group.nodes.new("ShaderNodeValue").outputs[0].default_value = 0.5
            material.node_tree.nodes.new("ShaderNodeGroup").node_tree = group
            groups.append(group)
        first, second = pair
        try:
            assert groups[0].name != groups[1].name, "precondition: two names"
            assert materials.fingerprint(first) == materials.fingerprint(second)
            groups[1].nodes["Value"].outputs[0].default_value = 0.8
            assert materials.fingerprint(first) != materials.fingerprint(second)
        finally:
            for group in groups:
                bpy.data.node_groups.remove(group)

    def test_a_value_node(self, materials, pair):
        """It keeps its value on its output, not an input."""
        for material in pair:
            material.node_tree.nodes.new("ShaderNodeValue").outputs[0].default_value = 0.5
        first, second = pair
        assert materials.fingerprint(first) == materials.fingerprint(second)
        second.node_tree.nodes["Value"].outputs[0].default_value = 0.8
        assert materials.fingerprint(first) != materials.fingerprint(second)

    def test_a_muted_node(self, materials, pair):
        first, second = pair
        second.node_tree.nodes["Principled BSDF"].mute = True
        assert materials.fingerprint(first) != materials.fingerprint(second)


def _two_material_gltf(path, names, colours=None, draws=None, extra=None):
    """A triangle drawn once in each of the materials ``names``, as a
    ``.gltf``; a material whose name is None has none in the file. ``draws``,
    if given, says which instead: a material's index, or None for none, and
    whether that triangle has vertex colours. ``extra`` adds to the document."""
    colours = colours or [(BLUE, RED)[index % 2] for index in range(len(names))]
    draws = draws or [(index, False) for index in range(len(names))]
    positions = struct.pack("<9f", 0, 0, 0, 0.1, 0, 0, 0, 0.1, 0)
    vertex_colours = struct.pack("<12f", *(0.2, 0.4, 0.8, 1.0) * 3)
    data = positions + vertex_colours
    uri = "data:application/octet-stream;base64," + base64.b64encode(data).decode()
    path.write_text(json.dumps({
        "asset": {"version": "2.0"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0}],
        "meshes": [{"primitives": [
            {"attributes": {"POSITION": 0} | ({"COLOR_0": 1} if coloured else {})}
            | ({} if index is None else {"material": index})
            for index, coloured in draws
        ]}],
        "materials": [
            {"pbrMetallicRoughness": {"baseColorFactor": list(rgba)}}
            | ({"name": name} if name else {})
            for name, rgba in zip(names, colours, strict=True)
        ],
        "accessors": [
            {
                "bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3",
                "min": [0, 0, 0], "max": [0.1, 0.1, 0],
            },
            {"bufferView": 1, "componentType": 5126, "count": 3, "type": "VEC4"},
        ],
        "bufferViews": [
            {"buffer": 0, "byteLength": len(positions)},
            {"buffer": 0, "byteOffset": len(positions), "byteLength": len(vertex_colours)},
        ],
        "buffers": [{"byteLength": len(data), "uri": uri}],
    } | (extra or {})), encoding="utf-8")


def _stl(path):
    path.write_text(
        "solid t\nfacet normal 0 0 1\nouter loop\n"
        "vertex 0 0 0\nvertex 0.1 0 0\nvertex 0 0.1 0\n"
        "endloop\nendfacet\nendsolid t\n",
        encoding="utf-8",
    )


class TestTheNamesFilesGive:
    def test_an_unnamed_material_is_one_across_files(self, kin, builder, tmp_path, clean_scene):
        """A file that names one material and not the other: the other is
        ``Material_1``, then ``Material_1.001``, and still one."""
        _two_material_gltf(tmp_path / "two.gltf", ("Paint", None))
        result = _build(kin, builder, tmp_path, {"base": ["two.gltf"], "tool": ["two.gltf"]})
        used = _used(result)
        assert len(used) == 2, sorted(m.name for m in used)
        assert all(m.users == 2 for m in used)

    def test_a_name_another_material_kept_isnt_taken_again(
        self, kin, builder, tmp_path, clean_scene
    ):
        """With a "Paint.100" in the file already, one file's "Paint" and
        "Paint.100", alike, arrive as "Paint" and "Paint.001": two finishes."""
        import bpy

        bpy.data.materials.new("Paint.100").use_fake_user = True
        _two_material_gltf(tmp_path / "two.gltf", ("Paint", "Paint.100"), (BLUE, BLUE))
        result = _build(kin, builder, tmp_path, {"base": ["two.gltf"]})
        names = sorted(m.name for m in _used(result))
        assert names == ["Paint", "Paint.001"], "two, and Blender renamed the second"

    def test_a_file_on_two_links_with_a_bare_and_a_numbered_name(
        self, kin, builder, tmp_path, clean_scene
    ):
        """One file's "Paint" and "Paint.100", alike, on two links: each is one
        material across the links, and the two stay two."""
        _two_material_gltf(tmp_path / "two.gltf", ("Paint", "Paint.100"), (BLUE, BLUE))
        result = _build(kin, builder, tmp_path, {"base": ["two.gltf"], "tool": ["two.gltf"]})
        slots = [[s.material for s in obj.material_slots] for obj in result.mesh_objects]
        assert len(slots) == 2 and slots[0] == slots[1], "the copies merged"
        assert slots[0][0] != slots[0][1], "Paint and Paint.100 stay two"
        assert [m.name for m in slots[0]] == ["Paint", "Paint.100"]

    def test_a_name_blender_would_give_another_isnt_confused(
        self, kin, builder, tmp_path, clean_scene
    ):
        """With a "Paint" in the file already, a file's "Paint" would arrive as
        "Paint.001" and its own "Paint.001" as "Paint.002"; another file's
        "Paint" is still one finish with the first's "Paint", not its "Paint.001"."""
        import bpy

        theirs = bpy.data.materials.new("Paint")
        theirs.use_fake_user = True
        _two_material_gltf(tmp_path / "two.gltf", ("Paint", "Paint.001"), (BLUE, BLUE))
        _two_material_gltf(tmp_path / "one.gltf", ("Paint", "Other"), (BLUE, RED))
        result = _build(kin, builder, tmp_path, {"base": ["two.gltf"], "tool": ["one.gltf"]})
        two, one = ([s.material for s in obj.material_slots] for obj in result.mesh_objects)
        assert two[0] == one[0], "the two files' Paint are one"
        assert two[1] not in (two[0], one[0]), "the first file's Paint.001 is another"
        assert theirs.name == "Paint", "the file's own material keeps its name"

    def test_a_zipped_dae_is_read_as_the_importer_reads_it(
        self, kin, builder, meshes, tmp_path, clean_scene
    ):
        """A zipped COLLADA file, which the XML parser refuses and pycollada
        reads: its "Paint.100" on two links is one material."""
        _painted_dae(tmp_path / "plain.dae", "Paint.100", BLUE)
        with zipfile.ZipFile(tmp_path / "zipped.dae", "w") as archive:
            archive.write(tmp_path / "plain.dae", "mesh.dae")
        assert set(meshes.material_names(tmp_path / "zipped.dae")) >= {"Paint.100"}
        result = _build(kin, builder, tmp_path, {"base": ["zipped.dae"], "tool": ["zipped.dae"]})
        (paint,) = _used(result)
        assert paint.name == "Paint.100" and paint.users == 2

    def test_names_that_cant_be_read_are_said(
        self, kin, builder, meshes, tmp_path, clean_scene, monkeypatch
    ):
        """The file still loads, and the build says its materials may not merge."""

        def unreadable(path):
            raise meshes.UnreadableNames("no reading it")

        _painted_dae(tmp_path / "p.dae", "Paint", BLUE)
        monkeypatch.setattr(meshes, "material_names", unreadable)
        result = _build(kin, builder, tmp_path, {"base": ["p.dae"]}, warnings=True)
        assert len(result.mesh_objects) == 1
        (warning,) = result.warnings
        assert "p.dae" in warning and "material names" in warning

    def test_a_malformed_gltf_is_one_meshs_warning(
        self, kin, builder, meshes, tmp_path, clean_scene
    ):
        """A ``.gltf`` whose JSON isn't an object: its names can't be read, the
        importer refuses it, and the build goes on to the next mesh."""
        (tmp_path / "bad.gltf").write_text("[]", encoding="utf-8")
        with pytest.raises(meshes.UnreadableNames):
            meshes.material_names(tmp_path / "bad.gltf")
        _painted_dae(tmp_path / "p.dae", "Paint", BLUE)
        result = _build(
            kin, builder, tmp_path, {"base": ["bad.gltf"], "tool": ["p.dae"]}, warnings=True
        )
        (warning,) = result.warnings
        assert "bad.gltf" in warning and "material names" not in warning
        assert len(result.mesh_objects) == 1, "the next mesh loaded"

    def test_a_quoted_library_with_a_space_is_read(self, meshes, tmp_path):
        (tmp_path / "robot finishes.mtl").write_text("newmtl Paint\n", encoding="utf-8")
        (tmp_path / "t.obj").write_text(
            'mtllib "robot finishes.mtl"\nv 0 0 0\nv 0.1 0 0\nv 0 0.1 0\nf 1 2 3\n',
            encoding="utf-8",
        )
        assert set(meshes.material_names(tmp_path / "t.obj")) == {"Paint"}

    def test_a_file_naming_a_parking_name_leaves_the_blends_alone(
        self, kin, builder, tmp_path, clean_scene
    ):
        import bpy

        theirs = bpy.data.materials.new("Paint")
        theirs.use_fake_user = True
        _two_material_gltf(tmp_path / "two.gltf", ("Paint", "kinema~parked~1"))
        result = _build(kin, builder, tmp_path, {"base": ["two.gltf"]})
        assert theirs.name == "Paint"
        assert "kinema~parked~1" in {m.name for m in _used(result)}, "the file's keeps its own"

    def test_a_name_a_file_repeats_is_never_merged_by(
        self, kin, builder, tmp_path, clean_scene
    ):
        """A file's "Paint", "Paint" and "Paint.001", alike: Blender numbers
        them among themselves, so which is which can't be told; none merge."""
        _two_material_gltf(
            tmp_path / "three.gltf", ("Paint", "Paint", "Paint.001"), (BLUE, BLUE, BLUE)
        )
        result = _build(kin, builder, tmp_path, {"base": ["three.gltf"]})
        assert len(_used(result)) == 3

    def test_a_name_given_once_beside_a_repeat_is_still_one_across_files(
        self, kin, builder, tmp_path, clean_scene
    ):
        """A file's "Paint", "Paint" and "Paint.100", alike, on two links: the
        repeat can only be numbered "Paint.001", so "Paint.100" is the file's,
        and is one across the links; the two "Paint"s of each stay apart."""
        _two_material_gltf(
            tmp_path / "three.gltf", ("Paint", "Paint", "Paint.100"), (BLUE, BLUE, BLUE)
        )
        result = _build(kin, builder, tmp_path, {"base": ["three.gltf"], "tool": ["three.gltf"]})
        used = _used(result)
        assert len(used) == 5, sorted(m.name for m in used)
        assert sum(m.users == 2 for m in used) == 1, "Paint.100 is shared"

    def test_a_name_a_repeat_could_be_numbered_into_isnt_trusted(
        self, kin, builder, tmp_path, clean_scene
    ):
        """One file's "Paint" (blue), "Paint" (red) and "Paint.001" (blue): the
        red arrives as "Paint.001". Another file's own "Paint.001" is red: the
        two reds are not one finish."""
        _two_material_gltf(
            tmp_path / "three.gltf", ("Paint", "Paint", "Paint.001"), (BLUE, RED, BLUE)
        )
        _two_material_gltf(tmp_path / "one.gltf", ("Paint.001",), (RED,))
        result = _build(kin, builder, tmp_path, {"base": ["three.gltf"], "tool": ["one.gltf"]})
        used = _used(result)
        assert len(used) == 4, sorted(m.name for m in used)

    def test_materials_numbered_already_dont_push_a_repeat_into_a_given_name(
        self, kin, builder, tmp_path, clean_scene
    ):
        """With "Paint.001" to "Paint.099" in the file already, a repeat of
        "Paint" would be numbered "Paint.100", the name another of the file's
        materials is given, were they not renamed aside while it loads."""
        import bpy

        for number in range(1, 100):
            bpy.data.materials.new(f"Paint.{number:03d}").use_fake_user = True
        _two_material_gltf(
            tmp_path / "three.gltf", ("Paint", "Paint", "Paint.100"), (BLUE, RED, BLUE)
        )
        _two_material_gltf(tmp_path / "one.gltf", ("Paint.100",), (RED,))
        result = _build(kin, builder, tmp_path, {"base": ["three.gltf"], "tool": ["one.gltf"]})
        used = _used(result)
        assert len(used) == 4, sorted(m.name for m in used)

    def test_a_finish_made_twice_for_vertex_colours_is_never_merged_by(
        self, kin, builder, tmp_path, clean_scene
    ):
        """The importer makes "Paint" once for a triangle without vertex
        colours and once for one with, numbering the second "Paint.001"; the
        file's own "Paint.001", alike, comes as "Paint.002". It is not "Paint"."""
        _two_material_gltf(
            tmp_path / "coloured.gltf", ("Paint", "Paint.001"), (BLUE, BLUE),
            draws=[(0, False), (0, True), (1, False)],
        )
        result = _build(kin, builder, tmp_path, {"base": ["coloured.gltf"]})
        used = _used(result)
        assert len(used) == 3, sorted(m.name for m in used)

    def test_gltf_names_count_each_material_the_importer_makes(self, meshes, tmp_path):
        """Once per entry and way it's drawn, with vertex colours or without;
        once per variant a primitive names, when the file doesn't declare its
        variants; and a "DefaultMaterial" for vertex colours with no material."""
        _two_material_gltf(
            tmp_path / "made.gltf", ("Paint", "Rubber", "Steel"),
            draws=[(0, False), (0, True), (1, True), (None, True), (2, False)],
        )
        made = json.loads((tmp_path / "made.gltf").read_text(encoding="utf-8"))
        made["meshes"][0]["primitives"][2]["extensions"] = {
            "KHR_materials_variants": {"mappings": [{"material": 1, "variants": [0]}]}
        }
        (tmp_path / "made.gltf").write_text(json.dumps(made), encoding="utf-8")
        assert meshes.material_names(tmp_path / "made.gltf") == {
            "Paint": 2, "Rubber": 2, "Steel": 1, "DefaultMaterial": 1
        }
        made["extensions"] = {"KHR_materials_variants": {"variants": [{"name": "v"}]}}
        (tmp_path / "made.gltf").write_text(json.dumps(made), encoding="utf-8")
        assert meshes.material_names(tmp_path / "made.gltf")["Rubber"] == 1, (
            "declared, the variant's is the one already made for that drawing"
        )

    def test_gltf_variant_records_follow_the_merge(self, materials, clean_scene):
        """The importer's record of a slot's default, and of a variant's, point
        at the material kept, not the copy, which is then removed."""
        import bpy

        gltf = bpy.context.preferences.addons.get("io_scene_gltf2")
        if gltf is None:
            pytest.skip("the glTF importer isn't enabled")
        shown = gltf.preferences.KHR_materials_variants_ui
        # Its records exist while its Material Variants are shown.
        gltf.preferences.KHR_materials_variants_ui = True
        try:
            self._variants_follow(materials)
        finally:
            gltf.preferences.KHR_materials_variants_ui = shown

    @staticmethod
    def _variants_follow(materials):
        import bpy

        objects = []
        for _ in range(2):
            mesh = bpy.data.meshes.new("tri")
            paint = bpy.data.materials.new("Paint")
            mesh.materials.append(paint)
            mesh.gltf2_variant_default_materials.add().default_material = paint
            mesh.gltf2_variant_mesh_data.add().material = paint
            objects.append(bpy.data.objects.new("tri", mesh))
        assert materials.share_materials(objects) == 1
        (kept,) = {obj.material_slots[0].material for obj in objects}
        for obj in objects:
            assert obj.data.gltf2_variant_default_materials[0].default_material == kept
            assert obj.data.gltf2_variant_mesh_data[0].material == kept
        assert [m.name for m in bpy.data.materials] == ["Paint"], "the copy is removed"

    def test_a_file_that_names_none_gives_none(self, meshes, tmp_path):
        (tmp_path / "none.gltf").write_text('{"asset": {"version": "2.0"}}', encoding="utf-8")
        assert meshes.material_names(tmp_path / "none.gltf") is None

    def test_an_unnamed_gltf_material_has_the_importers_name(self, meshes, tmp_path):
        _two_material_gltf(tmp_path / "unnamed.gltf", (None, None))
        assert set(meshes.material_names(tmp_path / "unnamed.gltf")) == {
            "Material_0", "Material_1"
        }
        _two_material_gltf(tmp_path / "some.gltf", ("Paint", None))
        assert set(meshes.material_names(tmp_path / "some.gltf")) == {"Paint", "Material_1"}

    def test_an_unnamed_material_named_as_another_is_never_merged_by(
        self, kin, builder, tmp_path, clean_scene
    ):
        """An unnamed material is "Material_0" to the importer, and the file
        names another so too: they are numbered among themselves; none merge."""
        _two_material_gltf(
            tmp_path / "three.gltf", (None, "Material_0", "Material_0.001"), (BLUE, BLUE, BLUE)
        )
        result = _build(kin, builder, tmp_path, {"base": ["three.gltf"]})
        assert len(_used(result)) == 3

    def test_every_library_an_obj_line_names_is_read(self, meshes, tmp_path):
        (tmp_path / "a.mtl").write_text("newmtl Paint\n", encoding="utf-8")
        (tmp_path / "b.mtl").write_text("newmtl Rubber\n", encoding="utf-8")
        (tmp_path / "t.obj").write_text(
            "mtllib a.mtl b.mtl\nv 0 0 0\nv 0.1 0 0\nv 0 0.1 0\nf 1 2 3\n",
            encoding="utf-8",
        )
        assert set(meshes.material_names(tmp_path / "t.obj")) == {"Paint", "Rubber"}

    def test_a_file_is_read_once_and_only_if_it_names_materials(
        self, kin, builder, meshes, tmp_path, clean_scene, monkeypatch
    ):
        """One ``.dae`` on two links is read once; an ``.stl``, whose format
        names no material, isn't read."""
        from pathlib import Path

        _painted_dae(tmp_path / "p.dae", "Paint", BLUE)
        _stl(tmp_path / "s.stl")
        read = []
        names = meshes.material_names
        monkeypatch.setattr(meshes, "material_names", lambda path: read.append(path)
                            or names(path))
        _build(kin, builder, tmp_path, {"base": ["p.dae"], "mid": ["p.dae"], "tool": ["s.stl"]})
        assert [Path(path).name for path in read] == ["p.dae"]
