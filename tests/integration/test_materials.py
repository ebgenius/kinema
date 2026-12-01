"""Materials on an imported robot: one per finish, and coloured in Solid view.

Require a real ``bpy``; run via ``dev.py test``.
"""

from __future__ import annotations

import importlib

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


def _build(kin, builder, folder, links):
    """A chain of links joined by revolute joints, ``links`` mapping each to its
    visuals' mesh files (or to a URDF ``<color>`` rgba for a box)."""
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
        yourdfpy.URDF.load(str(path)), resolve.make_mesh_resolver(path)
    )
    result = builder.build_rig(model, builder.RigBuildOptions())
    assert not result.warnings, result.warnings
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
