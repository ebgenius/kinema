"""Studio Look: one click to a lit, ray-traced view of the robot (#107).

A robot in the Solid viewport looks flat next to the same robot in a viewer
that ray traces it under an environment light. Blender can do the same, but
it takes settings a new user doesn't know. **Studio Look** sets them:

- **A world lit by an HDRI that ships with Blender**, so nothing is
  downloaded. It is packed into the .blend, so the file opens lit on a machine
  whose Blender is somewhere else. It is the world's light and reflections
  only: the camera sees a plain backdrop, as a photo studio's paper sweep,
  unless *Show Environment* is on. The HDRI's sun is drawn as a soft light, 20 degrees across, so
  shadows fall off rather than cut out black, with four shadow rays so the
  softness isn't grainy.
- **EEVEE with ray tracing.**
- **A floor under the robots** that catches their shadows. It fades out
  towards its edge, so it meets the backdrop without a horizon. It is sized
  from the robots and can't be selected in the viewport, so a click goes to
  the robot.
- **The 3D viewports switched to Rendered**, in every window showing the scene.

**Again.** A second click rebuilds the same world and floor rather than
adding more: both are found by a tag, not by name, so a world the user named
Kinema Studio is left alone. The floor keeps its material, so a colour given
to it stays.

**Scenes.** Each scene gets a world and a floor of its own: a click in one
never relights or moves another's, nor a world another scene shows through a
view layer's world override. A view layer of its own that overrides the
world is pointed at the Kinema Studio world, so the look shows there. A scene
keeps its floor while *Floor* is off, so turning it on again brings back the
same one. A floor the user put in a collection another scene shows too is
left as it is, with a warning.

**An HDRI that won't load** leaves the scene as it was, with an error.

**Undo.** One step. Ctrl+Z puts back the world, the render engine and the
floor. Blender never undoes a viewport's shading, so the viewports stay
Rendered; Z switches them back.
"""

from __future__ import annotations

import math
from pathlib import Path

import bmesh
import bpy
from bpy.props import BoolProperty, EnumProperty, FloatProperty, FloatVectorProperty
from bpy.types import Operator
from mathutils import Vector

from ..rig import builder

WORLD_NAME = "Kinema Studio"
FLOOR_NAME = "Kinema Floor"
#: The custom property that tags the world and floor Studio Look made.
TAG = "kinema_studio"

#: Brighter than this, a part of the HDRI is drawn as a sun with a shadow.
SUN_THRESHOLD = 2.0
#: How wide the sun is: wider gives a softer shadow.
SUN_ANGLE = math.radians(20.0)
#: Shadow rays per light. One leaves a soft shadow grainy on a 64-sample render.
SHADOW_RAYS = 4
#: The floor's radius, in robot sizes, and where its fade starts, as a share of it.
FLOOR_SPAN = 3.0
FADE_FROM = 0.35
#: The smallest floor's radius, metres: a gripper alone still gets a floor.
FLOOR_MIN_RADIUS = 1.5
FLOOR_COLOUR = (0.5, 0.5, 0.5, 1.0)
FLOOR_ROUGHNESS = 0.35


def environments(context=None) -> list[tuple[str, str]]:
    """The world HDRIs Blender has: its own and any added in the preferences,
    as (path, name), Studio first."""
    context = context or bpy.context
    found = [
        (light.path, light.name.rpartition(".")[0] or light.name)
        for light in context.preferences.studio_lights
        if light.type == "WORLD" and light.path
    ]
    found.sort(key=lambda item: (item[1].lower() != "studio", item[1].lower()))
    return found


#: Blender keeps only a pointer to a dynamic enum's strings: they must outlive
#: the call that made them.
_ITEMS: list = []


def _environment_items(_self, context):
    found = environments(context)
    names = [name for _path, name in found]
    _ITEMS[:] = [
        (
            path,
            # A name two files share, as an .exr and an .hdr, keeps its extension.
            name.replace("_", " ").title() if names.count(name) == 1 else Path(path).name,
            f"Light the scene with {path}",
        )
        for path, name in found
    ] or [("", "None", "Blender has no world HDRIs")]
    return _ITEMS


def _tagged(collection, kind=None):
    return next(
        (item for item in collection if item.get(TAG) and (kind is None or item.type == kind)),
        None,
    )


def robot_bounds(scene) -> tuple[Vector, Vector] | None:
    """The lowest and highest corners of the robots' visible meshes, in world
    space; of every visible mesh if there is no robot; None if there is none."""
    rigs = [obj for obj in scene.objects if builder.is_kinema_rig(obj)]
    if rigs:
        meshes = [child for rig in rigs for child in rig.children_recursive]
    else:
        meshes = list(scene.objects)
    meshes = [
        obj for obj in meshes if obj.type == "MESH" and obj.visible_get() and not obj.get(TAG)
    ]
    if not meshes:
        return None
    corners = [obj.matrix_world @ Vector(corner) for obj in meshes for corner in obj.bound_box]
    low = Vector(tuple(min(c[i] for c in corners) for i in range(3)))
    high = Vector(tuple(max(c[i] for c in corners) for i in range(3)))
    return low, high


def _shown(world, scenes) -> bool:
    """Whether any of ``scenes`` shows ``world``: as its world, or through one
    of its view layers' world override."""
    return any(
        scene.world == world
        or any(layer.world_override == world for layer in scene.view_layers)
        for scene in scenes
    )


def _studio_world(scene):
    """The Kinema Studio world to rebuild for ``scene``: its own, unless another
    scene shows it too; else one no other scene shows, as one this scene's view
    layer overrides with; else None."""
    others = [other for other in bpy.data.scenes if other != scene]
    own = scene.world
    if own is not None and own.get(TAG) and not _shown(own, others):
        return own
    return next(
        (world for world in bpy.data.worlds
         if world.get(TAG) and not _shown(world, others)),
        None,
    )


def load_environment(path: str) -> bpy.types.Image:
    """The HDRI at ``path``, packed into the .blend. Raises RuntimeError if it
    can't be read."""
    image = bpy.data.images.load(path, check_existing=True)
    if image.packed_file is None:
        image.pack()
    return image


def build_world(scene, image, strength: float, backdrop, show_environment: bool):
    """The Kinema Studio world, made or rebuilt, and made the scene's."""
    world = _studio_world(scene)
    if world is None:
        world = bpy.data.worlds.new(WORLD_NAME)
        world[TAG] = True
    if world.node_tree is None and hasattr(world, "use_nodes"):
        world.use_nodes = True
    tree = world.node_tree
    tree.nodes.clear()
    output = tree.nodes.new("ShaderNodeOutputWorld")
    output.location = (600, 0)
    light = tree.nodes.new("ShaderNodeBackground")
    light.location = (200, 100)
    light.inputs["Strength"].default_value = strength
    if image is not None:
        texture = tree.nodes.new("ShaderNodeTexEnvironment")
        texture.location = (-150, 100)
        texture.image = image
        tree.links.new(texture.outputs["Color"], light.inputs["Color"])
    if show_environment:
        tree.links.new(light.outputs["Background"], output.inputs["Surface"])
    else:
        # The HDRI lights the scene and shows in reflections; the camera sees
        # the backdrop.
        flat = tree.nodes.new("ShaderNodeBackground")
        flat.location = (200, -100)
        flat.inputs["Color"].default_value = (*backdrop, 1.0)
        path = tree.nodes.new("ShaderNodeLightPath")
        path.location = (200, 350)
        mix = tree.nodes.new("ShaderNodeMixShader")
        mix.location = (400, 0)
        tree.links.new(path.outputs["Is Camera Ray"], mix.inputs["Fac"])
        tree.links.new(light.outputs["Background"], mix.inputs[1])
        tree.links.new(flat.outputs["Background"], mix.inputs[2])
        tree.links.new(mix.outputs["Shader"], output.inputs["Surface"])
    world.use_sun_shadow = True
    world.sun_threshold = SUN_THRESHOLD
    world.sun_angle = SUN_ANGLE
    scene.world = world
    return world


def _floor_material(floor) -> bpy.types.Material:
    material = bpy.data.materials.new(FLOOR_NAME)
    tree = material.node_tree
    bsdf = tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = FLOOR_COLOUR
    bsdf.inputs["Roughness"].default_value = FLOOR_ROUGHNESS
    material.diffuse_color = FLOOR_COLOUR
    material.roughness = FLOOR_ROUGHNESS
    # Opaque in the middle, clear at the edge: distance from the floor's centre.
    coordinates = tree.nodes.new("ShaderNodeTexCoord")
    coordinates.object = floor
    distance = tree.nodes.new("ShaderNodeVectorMath")
    distance.operation = "LENGTH"
    fade = tree.nodes.new("ShaderNodeMapRange")
    fade.name = "Fade"
    fade.inputs["To Min"].default_value = 1.0
    fade.inputs["To Max"].default_value = 0.0
    tree.links.new(coordinates.outputs["Object"], distance.inputs[0])
    tree.links.new(distance.outputs["Value"], fade.inputs["Value"])
    tree.links.new(fade.outputs["Result"], bsdf.inputs["Alpha"])
    # Dithered rather than blended: it keeps ray-traced reflections.
    material.surface_render_method = "DITHERED"
    return material


#: On a scene: its floor, kept there while *Floor* is off, so no other scene takes it.
FLOOR_KEY = "kinema_studio_floor"
#: On a floor: the scene it is for. A scene made by Copy Settings copies the
#: scene's FLOOR_KEY but not the floor, so the key alone doesn't say whose it is.
OWNER_KEY = "kinema_studio_scene"


def _scene_floor(scene):
    """The scene's floor: the one it keeps, if it is that scene's, or a tagged
    one among its objects."""
    kept = scene.get(FLOOR_KEY)
    if isinstance(kept, bpy.types.Object) and kept.get(TAG) and kept.get(OWNER_KEY) == scene:
        return kept
    return _tagged(scene.objects, "MESH")


def _keep(scene, floor) -> None:
    scene[FLOOR_KEY] = floor
    floor[OWNER_KEY] = scene


def _shown_elsewhere(obj, scene) -> bool:
    """Whether another scene shows ``obj``, as through a collection both link."""
    return any(other != scene and obj.name in other.objects for other in bpy.data.scenes)


def _fade(material):
    """The node that fades the floor out: the Map Range driving the BSDF's alpha."""
    tree = material.node_tree if material is not None else None
    for node in tree.nodes if tree else ():
        if node.type == "BSDF_PRINCIPLED" and node.inputs["Alpha"].is_linked:
            source = node.inputs["Alpha"].links[0].from_node
            if source.type == "MAP_RANGE":
                return source
    return None


#: Why ``build_floor`` or ``remove_floor`` left the floor as it was, or didn't fade it.
SHARED = (
    "The floor is in a collection another scene shows too, so it was left as it is"
)
NO_FADE = (
    "The floor's material has no Map Range into its alpha, so its fade wasn't fitted "
    "to the new size"
)


def _measure_from(material, floor) -> None:
    """Point the material's fade at ``floor``: it fades with the distance from
    a floor's centre, and a copy still measures from the floor it came from.

    Only the coordinates the fade measures by, through its distance node, are
    changed; any other in the material is the user's.
    """
    fade = _fade(material)
    for link in fade.inputs["Value"].links if fade else ():
        distance = link.from_node
        if distance.type != "VECT_MATH" or distance.operation != "LENGTH":
            continue
        for coordinate in distance.inputs[0].links:
            node = coordinate.from_node
            if node.type == "TEX_COORD" and (node.object is None or node.object.get(TAG)):
                node.object = floor


def build_floor(scene, bounds) -> str | None:
    """A round floor under ``bounds``, made or moved there; it fades out to its edge.

    The scene's own floor is rebuilt, also one *Floor* off left out; another
    scene's is never taken. Returns why it fell short, or None: ``SHARED`` when
    another scene shows the floor too, which is then left as it is, and
    ``NO_FADE`` when its material has no fade to fit.
    """
    floor = _scene_floor(scene)
    if floor is not None and _shown_elsewhere(floor, scene):
        return SHARED
    if bounds is None:
        # Nothing to sit under: a floor for a robot a metre across, at the origin.
        low = high = Vector((0.0, 0.0, 0.0))
        size = 1.0
    else:
        low, high = bounds
        size = max(high - low)
    radius = max(FLOOR_SPAN * size, FLOOR_MIN_RADIUS)

    mesh = bpy.data.meshes.new(FLOOR_NAME)
    shape = bmesh.new()
    bmesh.ops.create_circle(shape, cap_ends=True, segments=96, radius=radius)
    shape.to_mesh(mesh)
    shape.free()

    if floor is None:
        floor = bpy.data.objects.new(FLOOR_NAME, mesh)
        floor[TAG] = True
        floor.hide_select = True
        material = _floor_material(floor)
    else:
        old = floor.data
        material = old.materials[0] if len(old.materials) else _floor_material(floor)
        floor.data = mesh
        if old.users == 0:
            bpy.data.meshes.remove(old)
            mesh.name = FLOOR_NAME
    if material.users - material.use_fake_user > 0:
        # Used elsewhere too, as by another scene's floor: fitting its fade
        # here would refit theirs. This floor gets its own, colour and all.
        material = material.copy()
    _measure_from(material, floor)
    mesh.materials.append(material)
    if floor.name not in scene.objects:
        scene.collection.objects.link(floor)
    _keep(scene, floor)
    floor.location = ((low.x + high.x) / 2, (low.y + high.y) / 2, low.z)
    fade = _fade(material)
    if fade is None:
        return NO_FADE
    fade.inputs["From Min"].default_value = FADE_FROM * radius
    fade.inputs["From Max"].default_value = radius
    return None


def remove_floor(scene) -> str | None:
    """Take the scene's floor out of it, kept by the scene for *Floor* on again.

    Returns ``SHARED``, and leaves the floor, when another scene shows it too.
    """
    floor = _scene_floor(scene)
    if floor is None:
        return None
    if _shown_elsewhere(floor, scene):
        return SHARED
    _keep(scene, floor)
    # Only from this scene's collections: one in no scene, as an asset's, keeps it.
    here = {scene.collection, *scene.collection.children_recursive}
    for collection in list(floor.users_collection):
        if collection in here:
            collection.objects.unlink(floor)
    return None


def set_engine(scene) -> None:
    scene.render.engine = "BLENDER_EEVEE"
    scene.eevee.use_raytracing = True
    scene.eevee.use_shadows = True
    scene.eevee.shadow_ray_count = SHADOW_RAYS


def show_rendered(context) -> int:
    """Switch the 3D viewports of every window showing the scene to Rendered,
    or of the context's screen if there is no window. Returns how many."""
    manager = getattr(context, "window_manager", None)
    screens = [
        window.screen
        for window in (manager.windows if manager else ())
        if window.scene == context.scene
    ]
    # Only with no window at all: the context's screen can be a window's that
    # shows another scene.
    if not (manager and manager.windows) and getattr(context, "screen", None) is not None:
        screens = [context.screen]
    count = 0
    for screen in screens:
        for area in screen.areas:
            if area.type == "VIEW_3D":
                shading = area.spaces.active.shading
                shading.type = "RENDERED"
                # Off, Rendered shows the viewport's own studio light, not this world.
                shading.use_scene_world_render = True
                count += 1
    return count


class KINEMA_OT_studio_look(Operator):
    """Light the scene with an HDRI, ray trace it in EEVEE, put a floor under the robots,
    and show the viewport Rendered"""

    bl_idname = "kinema.studio_look"
    bl_label = "Studio Look"
    bl_options = {"REGISTER", "UNDO"}

    environment: EnumProperty(
        name="Light",
        description="The HDRI that lights the scene: those that ship with Blender, "
        "and any added in the preferences",
        items=_environment_items,
    )
    strength: FloatProperty(
        name="Strength", description="How bright the light is",
        default=0.7, min=0.0, soft_max=3.0,
    )
    show_environment: BoolProperty(
        name="Show Environment",
        description="Show the HDRI behind the robot, rather than a plain backdrop",
        default=False,
    )
    backdrop: FloatVectorProperty(
        name="Backdrop", description="The colour behind the robot",
        subtype="COLOR", size=3, min=0.0, max=1.0, default=(0.55, 0.55, 0.55),
    )
    floor: BoolProperty(
        name="Floor", description="Put a floor under the robots to catch their shadows",
        default=True,
    )

    def execute(self, context):
        scene = context.scene
        image = None
        if self.environment:
            # Before anything changes: an HDRI that won't load leaves the scene as it was.
            try:
                image = load_environment(self.environment)
            except RuntimeError as error:
                self.report({"ERROR"}, f"Could not load {self.environment}: {error}")
                return {"CANCELLED"}
        world = build_world(
            scene, image, self.strength, tuple(self.backdrop), self.show_environment
        )
        layer = context.view_layer
        if layer is not None and layer.world_override is not None:
            # The view layer shows its override, not the scene's world: point it
            # at this one, so the look shows where it was asked for.
            layer.world_override = world
        set_engine(scene)
        problem = build_floor(scene, robot_bounds(scene)) if self.floor else remove_floor(scene)
        if problem:
            self.report({"WARNING"}, problem)
        show_rendered(context)
        return {"FINISHED"}

    def draw(self, _context):
        layout = self.layout
        layout.use_property_split = True
        layout.prop(self, "environment")
        layout.prop(self, "strength")
        layout.prop(self, "show_environment")
        row = layout.row()
        row.enabled = not self.show_environment
        row.prop(self, "backdrop")
        layout.prop(self, "floor")


classes = (KINEMA_OT_studio_look,)
