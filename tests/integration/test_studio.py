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
def bare(addon, clean_scene):
    """An empty scene with a world of its own, rendered in Workbench; the worlds
    and scenes made while it is up are removed after."""
    import bpy

    # By name: an undo reloads the data, and with it every data-block's identity.
    worlds, scenes = set(bpy.data.worlds.keys()), set(bpy.data.scenes.keys())
    world = bpy.data.worlds.new("Mine")
    world.color = (0.2, 0.1, 0.0)
    clean_scene.world = world
    clean_scene.render.engine = "BLENDER_WORKBENCH"
    yield clean_scene
    for name in set(bpy.data.scenes.keys()) - scenes:
        bpy.data.scenes.remove(bpy.data.scenes[name])
    for name in set(bpy.data.worlds.keys()) - worlds:
        bpy.data.worlds.remove(bpy.data.worlds[name])


@pytest.fixture
def scene(bare, fixture_dir):
    """arm3 on ``bare``."""
    import bpy

    assert "FINISHED" in bpy.ops.kinema.build_robot(filepath=str(fixture_dir / "arm3.urdf"))
    return bare


def _floors(scene=None):
    """The floors in ``scene``, or in the file."""
    import bpy

    objects = bpy.data.objects if scene is None else scene.objects
    return [obj for obj in objects if obj.get("kinema_studio")]


def _in(scene, **settings):
    """Studio Look run in ``scene``."""
    import bpy

    with bpy.context.temp_override(scene=scene, view_layer=scene.view_layers[0]):
        assert bpy.context.scene == scene, "precondition: run in that scene"
        return bpy.ops.kinema.studio_look(**settings)


def _backdrop(world):
    flat = next(n for n in world.node_tree.nodes
                if n.type == "BACKGROUND" and not n.inputs["Color"].is_linked)
    return tuple(flat.inputs["Color"].default_value)[:3]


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

    def test_the_hdri_is_packed_into_the_file(self, scene):
        """So the file opens lit where Blender is installed somewhere else."""
        import bpy

        bpy.ops.kinema.studio_look()
        (image,) = [n.image for n in scene.world.node_tree.nodes if n.type == "TEX_ENVIRONMENT"]
        assert image.packed_file is not None

    def test_an_hdri_that_wont_load_leaves_the_look_as_it_was(
        self, studio, scene, tmp_path, monkeypatch
    ):
        """One Blender still lists, moved since."""
        import bpy

        bpy.ops.kinema.studio_look()
        before = sorted(n.bl_idname for n in scene.world.node_tree.nodes)
        moved = str(tmp_path / "moved.exr")
        monkeypatch.setattr(studio, "environments", lambda context=None: [(moved, "moved")])
        with pytest.raises(RuntimeError, match="Could not load"):
            bpy.ops.kinema.studio_look(environment=moved)
        assert scene.world.name == studio.WORLD_NAME
        assert sorted(n.bl_idname for n in scene.world.node_tree.nodes) == before
        (image,) = [n.image for n in scene.world.node_tree.nodes if n.type == "TEX_ENVIRONMENT"]
        assert Path(image.filepath).name == "studio.exr"

    def test_another_hdri_can_be_picked(self, studio, scene):
        import bpy

        path, _name = next(item for item in studio.environments() if item[1] == "forest")
        bpy.ops.kinema.studio_look(environment=path)
        (image,) = [n.image for n in scene.world.node_tree.nodes if n.type == "TEX_ENVIRONMENT"]
        assert Path(image.filepath).name == "forest.exr"

    def test_the_viewports_switch_to_rendered(self, studio):
        """In every window showing the scene; a background Blender has no
        screen, so these are stand-ins."""
        here, elsewhere = object(), object()
        windows = [_window(here), _window(here), _window(elsewhere)]
        context = SimpleNamespace(
            scene=here, screen=windows[0].screen,
            window_manager=SimpleNamespace(windows=windows),
        )
        assert studio.show_rendered(context) == 2
        assert [_shading(w) for w in windows] == ["RENDERED", "RENDERED", "SOLID"]
        assert [_shading(w, "use_scene_world_render") for w in windows] == [True, True, False]

    def test_with_no_window_the_contexts_screen_switches(self, studio):
        window = _window(None)
        context = SimpleNamespace(scene=object(), screen=window.screen, window_manager=None)
        assert studio.show_rendered(context) == 1
        assert _shading(window) == "RENDERED"

    def test_the_button_switches_them(self, studio, scene, monkeypatch):
        import bpy

        seen, switch = [], studio.show_rendered
        monkeypatch.setattr(
            studio, "show_rendered", lambda context: seen.append(context.scene) or switch(context)
        )
        bpy.ops.kinema.studio_look()
        assert seen == [scene], "called once, with the scene it lit"

    def test_no_window_on_the_scene_switches_none(self, studio):
        """The context's screen is a window's on another scene: left as it is."""
        elsewhere = _window(object())
        context = SimpleNamespace(
            scene=object(), screen=elsewhere.screen,
            window_manager=SimpleNamespace(windows=[elsewhere]),
        )
        assert studio.show_rendered(context) == 0
        assert _shading(elsewhere) == "SOLID"


def _window(scene):
    """A stand-in window on ``scene``: a 3D viewport, Solid, and an outliner."""
    shading = SimpleNamespace(type="SOLID", use_scene_world_render=False)
    viewport = SimpleNamespace(
        type="VIEW_3D", spaces=SimpleNamespace(active=SimpleNamespace(shading=shading))
    )
    return SimpleNamespace(
        scene=scene, screen=SimpleNamespace(areas=[viewport, SimpleNamespace(type="OUTLINER")])
    )


def _shading(window, setting="type"):
    return getattr(window.screen.areas[0].spaces.active.shading, setting)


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

    def test_with_nothing_to_sit_under_it_is_at_the_origin(self, studio, bare):
        import bpy

        bpy.ops.kinema.studio_look()
        (floor,) = _floors()
        assert tuple(floor.location) == pytest.approx((0.0, 0.0, 0.0))
        radius = max(v.co.length for v in floor.data.vertices)
        assert radius == pytest.approx(studio.FLOOR_SPAN, rel=1e-3)

    def test_its_fade_is_found_by_what_it_does(self, studio, scene):
        """Renamed, the fade still follows the floor's size."""
        import bpy

        bpy.ops.kinema.studio_look()
        (floor,) = _floors()
        fade = floor.data.materials[0].node_tree.nodes["Fade"]
        fade.name = "Edge"
        rig = next(obj for obj in scene.objects if obj.type == "ARMATURE")
        rig.scale = (3.0, 3.0, 3.0)
        bpy.context.view_layer.update()
        bpy.ops.kinema.studio_look()
        radius = max(v.co.length for v in floor.data.vertices)
        assert fade.inputs["From Max"].default_value == pytest.approx(radius)

    def test_a_material_with_no_fade_is_reported(self, studio, scene):
        import bpy

        bpy.ops.kinema.studio_look()
        (floor,) = _floors()
        floor.data.materials[0] = bpy.data.materials.new("Plain")
        assert studio.build_floor(scene, studio.robot_bounds(scene)) == studio.NO_FADE
        assert studio.build_floor(scene, None) == studio.NO_FADE

    def test_none_is_made_when_unwanted(self, scene):
        import bpy

        bpy.ops.kinema.studio_look(floor=False)
        assert not _floors()

    def test_turned_off_it_leaves_the_scene(self, scene):
        import bpy

        bpy.ops.kinema.studio_look()
        assert _floors(scene), "precondition: a floor"
        bpy.ops.kinema.studio_look(floor=False)
        assert not _floors(scene)

    def test_turned_off_it_stays_in_a_collection_no_scene_shows(self, scene):
        """As one saved as an asset: only the scene's collections let it go."""
        import bpy

        bpy.ops.kinema.studio_look()
        (floor,) = _floors(scene)
        kept = bpy.data.collections.new("Kept")
        kept.objects.link(floor)
        try:
            bpy.ops.kinema.studio_look(floor=False)
            assert floor.name not in scene.objects
            assert floor.name in kept.objects
        finally:
            bpy.data.collections.remove(kept)

    def test_its_own_coordinates_alone_measure_from_it(self, scene):
        """A Texture Coordinate the user added to the floor's material is left."""
        import bpy

        bpy.ops.kinema.studio_look()
        (floor,) = _floors()
        theirs = floor.data.materials[0].node_tree.nodes.new("ShaderNodeTexCoord")
        assert theirs.object is None
        bpy.ops.kinema.studio_look()
        assert theirs.object is None

    def test_turned_back_on_it_keeps_its_colour(self, scene):
        import bpy

        bpy.ops.kinema.studio_look()
        (floor,) = _floors()
        floor.data.materials[0].diffuse_color = (1.0, 0.0, 0.0, 1.0)
        bpy.ops.kinema.studio_look(floor=False)
        bpy.ops.kinema.studio_look()
        (again,) = _floors()
        assert again.name in scene.objects
        assert tuple(again.data.materials[0].diffuse_color) == (1.0, 0.0, 0.0, 1.0)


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

    def test_a_view_layer_that_overrides_the_world_shows_the_look(self, studio, scene):
        """Its own view layer overrides the world: the look shows there, and a
        second click reuses the same world."""
        import bpy

        theirs = bpy.data.worlds.new("Theirs")
        layer = scene.view_layers[0]
        layer.world_override = theirs
        assert _in(scene) == {"FINISHED"}
        assert layer.world_override == scene.world
        assert scene.world.get("kinema_studio")
        scene.world = theirs
        _in(scene)
        assert len([w for w in bpy.data.worlds if w.get("kinema_studio")]) == 1
        assert layer.world_override == scene.world

    def test_a_world_of_that_name_not_made_here_is_left_alone(self, studio, scene):
        import bpy

        theirs = bpy.data.worlds.new(studio.WORLD_NAME)
        theirs.color = (0.0, 0.3, 0.0)
        for _ in range(2):
            bpy.ops.kinema.studio_look()
        assert len([w for w in bpy.data.worlds if w.get("kinema_studio")]) == 1
        assert theirs.name == studio.WORLD_NAME and not theirs.get("kinema_studio")
        assert scene.world != theirs
        assert tuple(theirs.color) == pytest.approx((0.0, 0.3, 0.0))

    def test_the_old_world_is_left_as_it_was(self, scene):
        import bpy

        mine = scene.world
        bpy.ops.kinema.studio_look()
        assert scene.world != mine
        assert tuple(bpy.data.worlds["Mine"].color) == pytest.approx((0.2, 0.1, 0.0))


class TestScenes:
    @pytest.fixture
    def other(self, scene):
        """A second scene with a robot of its own, two metres along."""
        import bpy

        other = bpy.data.scenes.new("Other")
        copies = {obj: obj.copy() for obj in scene.objects}
        for original, copy in copies.items():
            if original.parent is not None:
                copy.parent = copies[original.parent]
            other.collection.objects.link(copy)
        for copy in copies.values():
            if copy.parent is None:
                copy.location.x += 2.0
        other.view_layers[0].update()
        return other

    def test_each_scene_gets_its_own_floor(self, scene, other):
        assert _in(scene) == {"FINISHED"}
        (floor,) = _floors(scene)
        where = tuple(floor.location)
        assert _in(other) == {"FINISHED"}
        (theirs,) = _floors(other)
        assert theirs != floor
        assert tuple(floor.location) == pytest.approx(where), "left where it was"
        assert theirs.location.x == pytest.approx(where[0] + 2.0)

    def test_floor_off_in_one_scene_leaves_the_others(self, scene, other):
        _in(scene)
        _in(other, floor=False)
        assert _floors(scene)

    def test_a_floor_turned_off_stays_its_scenes(self, scene, other):
        _in(scene)
        (floor,) = _floors(scene)
        floor.data.materials[0].diffuse_color = (1.0, 0.0, 0.0, 1.0)
        _in(scene, floor=False)
        assert not _floors(scene), "precondition: out of the scene"
        _in(other)
        (theirs,) = _floors(other)
        assert theirs != floor
        _in(scene)
        (again,) = _floors(scene)
        assert again == floor
        assert tuple(again.data.materials[0].diffuse_color) == (1.0, 0.0, 0.0, 1.0)

    def test_a_floor_another_scene_shows_too_is_left(self, studio, scene, other):
        """The user put it in a collection both scenes link."""
        import bpy

        _in(scene)
        (floor,) = _floors(scene)
        shared = bpy.data.collections.new("Shared")
        scene.collection.children.link(shared)
        other.collection.children.link(shared)
        shared.objects.link(floor)
        scene.collection.objects.unlink(floor)
        where = tuple(floor.location)
        try:
            assert studio.remove_floor(other) == studio.SHARED
            assert floor.name in scene.objects and floor.name in shared.objects
            assert studio.build_floor(other, studio.robot_bounds(other)) == studio.SHARED
            assert tuple(floor.location) == pytest.approx(where)
            assert _in(other, floor=False) == {"FINISHED"}
            assert floor.name in scene.objects
        finally:
            bpy.data.collections.remove(shared)

    def test_a_floor_material_two_scenes_share_is_split(self, studio, scene, other):
        """Given one material, a floor rebuilt for a bigger robot gets its own,
        and the other floor's fade is left fitted to it."""
        _in(scene)
        _in(other)
        (floor,), (theirs,) = _floors(scene), _floors(other)
        shared = floor.data.materials[0]
        shared.diffuse_color = (1.0, 0.0, 0.0, 1.0)
        theirs.data.materials[0] = shared
        fitted = shared.node_tree.nodes["Fade"].inputs["From Max"].default_value
        rig = next(obj for obj in other.objects if obj.type == "ARMATURE")
        rig.scale = (3.0, 3.0, 3.0)
        other.view_layers[0].update()
        _in(other)
        own = theirs.data.materials[0]
        assert own != shared
        assert tuple(own.diffuse_color) == (1.0, 0.0, 0.0, 1.0), "the colour carried over"
        assert shared.node_tree.nodes["Fade"].inputs["From Max"].default_value == fitted
        assert own.node_tree.nodes["Fade"].inputs["From Max"].default_value > fitted
        (coordinates,) = [n for n in own.node_tree.nodes if n.type == "TEX_COORD"]
        assert coordinates.object == theirs

    def test_a_world_another_scene_overrides_with_is_left(self, scene, other):
        """Another scene's view layer can show a world in place of its scene's."""
        _in(scene, backdrop=(0.1, 0.2, 0.3))
        lit = scene.world
        other.view_layers[0].world_override = lit
        _in(scene, backdrop=(0.6, 0.5, 0.4))
        assert scene.world != lit
        assert _backdrop(lit) == pytest.approx((0.1, 0.2, 0.3))
        assert _backdrop(scene.world) == pytest.approx((0.6, 0.5, 0.4))

    def test_a_scene_made_by_copy_settings_gets_its_own_floor(self, studio, scene):
        """Copy Settings copies the scene's settings, the floor it keeps among
        them, but not its objects."""
        import bpy

        _in(scene)
        (floor,) = _floors(scene)
        where = tuple(floor.location)
        names = set(bpy.data.scenes.keys())
        assert bpy.ops.scene.new(type="EMPTY") == {"FINISHED"}
        (copied,) = [bpy.data.scenes[n] for n in set(bpy.data.scenes.keys()) - names]
        assert copied.get(studio.FLOOR_KEY) == floor, "precondition: the key copied"
        assert _in(copied) == {"FINISHED"}
        (theirs,) = _floors(copied)
        assert theirs != floor
        assert tuple(floor.location) == pytest.approx(where)
        _in(scene, floor=False)
        _in(copied, floor=False)
        _in(copied)
        assert _floors(copied) == [theirs], "its own back, not the original's"

    def test_each_scene_gets_its_own_world(self, scene, other):
        _in(scene, backdrop=(0.1, 0.2, 0.3))
        _in(other, backdrop=(0.6, 0.5, 0.4))
        assert scene.world != other.world
        assert scene.world.get("kinema_studio") and other.world.get("kinema_studio")
        assert _backdrop(scene.world) == pytest.approx((0.1, 0.2, 0.3))
        assert _backdrop(other.world) == pytest.approx((0.6, 0.5, 0.4))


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
