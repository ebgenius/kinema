"""Studio Look (#107). Require a real ``bpy``; run via ``dev.py test``."""

from __future__ import annotations

import importlib
from pathlib import Path
from types import SimpleNamespace

import pytest

from ..conftest import requires_bpy

pytestmark = requires_bpy


@pytest.fixture
def studio(addon):
    return importlib.import_module(f"{addon.__name__}.ops.studio")


@pytest.fixture
def scene(addon, fixture_dir, clean_scene):
    """arm3 on a scene with a world of its own, rendered in Workbench; what
    Studio Look makes is removed after."""
    import bpy

    assert "FINISHED" in bpy.ops.kinema.build_robot(filepath=str(fixture_dir / "arm3.urdf"))
    world = bpy.data.worlds.new("Mine")
    world.color = (0.2, 0.1, 0.0)
    clean_scene.world = world
    clean_scene.render.engine = "BLENDER_WORKBENCH"
    yield clean_scene
    for world in list(bpy.data.worlds):
        bpy.data.worlds.remove(world)


def _floors():
    import bpy

    return [obj for obj in bpy.data.objects if obj.get("kinema_studio")]


def _robot_meshes(scene):
    from mathutils import Vector

    return [
        obj.matrix_world @ Vector(corner)
        for obj in scene.objects
        if obj.type == "MESH" and obj.visible_get() and not obj.get("kinema_studio")
        for corner in obj.bound_box
    ]


class TestTheLook:
    def test_the_world_is_lit_by_blenders_studio_hdri(self, studio, scene):
        import bpy

        assert bpy.ops.kinema.studio_look() == {"FINISHED"}
        world = scene.world
        assert world.name == studio.WORLD_NAME
        (image,) = [n.image for n in world.node_tree.nodes if n.type == "TEX_ENVIRONMENT"]
        assert Path(image.filepath).name == "studio.exr"
        assert Path(image.filepath).parent.name == "world", "one Blender ships"
        assert world.use_sun_shadow and world.sun_angle == pytest.approx(studio.SUN_ANGLE)

    def test_eevee_ray_traces(self, studio, scene):
        import bpy

        bpy.ops.kinema.studio_look()
        assert scene.render.engine == "BLENDER_EEVEE"
        assert scene.eevee.use_raytracing and scene.eevee.use_shadows
        assert scene.eevee.shadow_ray_count == studio.SHADOW_RAYS

    def test_the_camera_sees_the_backdrop_and_the_scene_the_hdri(self, scene):
        import bpy

        bpy.ops.kinema.studio_look(backdrop=(0.3, 0.4, 0.5))
        tree = scene.world.node_tree
        output = next(n for n in tree.nodes if n.type == "OUTPUT_WORLD")
        mix = output.inputs["Surface"].links[0].from_node
        assert mix.type == "MIX_SHADER"
        assert mix.inputs["Fac"].links[0].from_socket.name == "Is Camera Ray"
        lit, seen = (mix.inputs[i].links[0].from_node for i in (1, 2))
        assert lit.inputs["Color"].links[0].from_node.type == "TEX_ENVIRONMENT"
        assert tuple(seen.inputs["Color"].default_value)[:3] == pytest.approx((0.3, 0.4, 0.5))

    def test_show_environment_shows_the_hdri(self, scene):
        import bpy

        bpy.ops.kinema.studio_look(show_environment=True)
        tree = scene.world.node_tree
        output = next(n for n in tree.nodes if n.type == "OUTPUT_WORLD")
        background = output.inputs["Surface"].links[0].from_node
        assert background.type == "BACKGROUND"
        assert background.inputs["Color"].links[0].from_node.type == "TEX_ENVIRONMENT"

    def test_another_hdri_can_be_picked(self, studio, scene):
        import bpy

        path, _name = next(item for item in studio.environments() if item[1] == "forest")
        bpy.ops.kinema.studio_look(environment=path)
        (image,) = [n.image for n in scene.world.node_tree.nodes if n.type == "TEX_ENVIRONMENT"]
        assert Path(image.filepath).name == "forest.exr"

    def test_the_viewports_switch_to_rendered(self, studio):
        shading = SimpleNamespace(type="SOLID")
        areas = [
            SimpleNamespace(type="VIEW_3D", spaces=SimpleNamespace(active=SimpleNamespace(
                shading=shading))),
            SimpleNamespace(type="OUTLINER"),
        ]
        assert studio.show_rendered(SimpleNamespace(screen=SimpleNamespace(areas=areas))) == 1
        assert shading.type == "RENDERED"


class TestTheFloor:
    def test_it_is_under_the_robot(self, studio, scene):
        import bpy

        bpy.ops.kinema.studio_look()
        (floor,) = _floors()
        corners = _robot_meshes(scene)
        low = min(c.z for c in corners)
        assert floor.location.z == pytest.approx(low, abs=1e-6)
        xs, ys = [c.x for c in corners], [c.y for c in corners]
        assert floor.location.x == pytest.approx((min(xs) + max(xs)) / 2, abs=1e-6)
        assert floor.location.y == pytest.approx((min(ys) + max(ys)) / 2, abs=1e-6)
        radius = max(v.co.length for v in floor.data.vertices)
        assert radius >= studio.FLOOR_MIN_RADIUS
        assert floor.hide_select, "a click in the viewport goes to the robot"

    def test_it_fades_to_its_edge(self, studio, scene):
        import bpy

        bpy.ops.kinema.studio_look()
        (floor,) = _floors()
        material = floor.data.materials[0]
        fade = material.node_tree.nodes["Fade"]
        radius = max(v.co.length for v in floor.data.vertices)
        assert fade.inputs["From Max"].default_value == pytest.approx(radius)
        bsdf = material.node_tree.nodes["Principled BSDF"]
        assert bsdf.inputs["Alpha"].links[0].from_node == fade

    def test_none_is_made_when_unwanted(self, scene):
        import bpy

        bpy.ops.kinema.studio_look(floor=False)
        assert not _floors()


class TestAgain:
    def test_a_second_click_rebuilds_rather_than_adds(self, studio, scene):
        import bpy

        bpy.ops.kinema.studio_look()
        (floor,) = _floors()
        floor.data.materials[0].diffuse_color = (1.0, 0.0, 0.0, 1.0)
        was = floor.location.x
        rig = next(obj for obj in scene.objects if obj.type == "ARMATURE")
        rig.location.x += 2.0
        bpy.context.view_layer.update()
        bpy.ops.kinema.studio_look(strength=1.5)
        assert [w.name for w in bpy.data.worlds if w.get("kinema_studio")] == [studio.WORLD_NAME]
        (again,) = _floors()
        assert again.location.x == pytest.approx(was + 2.0), "moved under the robot"
        assert again.data.name == studio.FLOOR_NAME
        assert [m.name for m in bpy.data.meshes if m.name.startswith(studio.FLOOR_NAME)] == [
            studio.FLOOR_NAME
        ]
        assert tuple(again.data.materials[0].diffuse_color) == (1.0, 0.0, 0.0, 1.0)
        background = next(n for n in scene.world.node_tree.nodes
                          if n.type == "BACKGROUND" and n.inputs["Color"].is_linked)
        assert background.inputs["Strength"].default_value == pytest.approx(1.5)

    def test_the_old_world_is_left_as_it_was(self, scene):
        import bpy

        mine = scene.world
        bpy.ops.kinema.studio_look()
        assert scene.world != mine
        assert tuple(bpy.data.worlds["Mine"].color) == pytest.approx((0.2, 0.1, 0.0))


class TestUndo:
    def test_one_step_puts_the_scene_back(self, scene):
        """Run as a click runs it, for the undo step, with an edit pushed just
        before: one Ctrl+Z takes the look and leaves the edit."""
        import bpy

        bpy.ops.ed.undo_push(message="start")
        bpy.context.scene["kinema_test_edit"] = 1
        bpy.ops.ed.undo_push(message="an edit")
        assert bpy.ops.kinema.studio_look("EXEC_DEFAULT", True) == {"FINISHED"}
        assert _floors(), "precondition: a floor"

        bpy.ops.ed.undo()
        scene = bpy.context.scene
        assert scene.world.name == "Mine"
        assert scene.render.engine == "BLENDER_WORKBENCH"
        assert not [o for o in scene.objects if o.get("kinema_studio")]
        assert scene.get("kinema_test_edit") == 1, "the edit before it undone too"
        del scene["kinema_test_edit"]
