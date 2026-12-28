"""Kinema -- animation-ready robot rigs in Blender.

Import a robot description from disk -- URDF, xacro or MJCF -- get a single
clean armature with one 1-DoF bone per joint, and drive it with PyRoki IK that
behaves like an ordinary Blender IK control. A local kinema_catalog, set as the
Catalog Folder, is searched and imported from; Kinema downloads nothing itself.

Extension metadata lives in ``blender_manifest.toml``; there is deliberately no
``bl_info`` here, since Blender 4.2+ extensions take their metadata from the
manifest and a stale ``bl_info`` would silently disagree with it.
"""

from __future__ import annotations

import bpy

from . import handlers, prefs, runtime
from .io.meshes import GltfNormals as glTF2ImportUserExtension  # noqa: F401
from .ops import (
    attach,
    before_optimize,
    collision,
    deferral,
    external_axes,
    graph_editor,
    ik,
    import_dae,
    import_robot,
    locate,
    optimize,
    pose,
    studio,
    takes,
    tcp,
    teach,
    trace,
    velocity,
    waypoints,
)
from .solver import trajectory
from .ui import axis_preview, collision_overlay, overlay, panel, tcp_preview

# panel first: ops/pose imports helpers from it, and registration order
# decides which classes exist when Blender resolves parent panels. waypoints
# after ik, which it borrows key_joint_value and own_fcurve_containers from;
# velocity after ik for the same reason. tcp after pose, whose Set TCP it runs.
# external_axes after the others: it builds on all of them. graph_editor,
# whose panel sits in the Graph Editor rather than under Kinema's, has no
# order to keep, and optimize only adds an operator to waypoints' panel, as
# trace adds one and its list, and before_optimize two.
_MODULES = (
    prefs, panel, import_dae, import_robot, locate, pose, tcp, ik, attach, collision, waypoints,
    teach, velocity, external_axes, graph_editor, optimize, before_optimize, takes, trace, studio,
)


def register() -> None:
    for module in _MODULES:
        for cls in module.classes:
            bpy.utils.register_class(cls)

    for module in _MODULES:
        if hasattr(module, "register_props"):
            module.register_props()

    handlers.register_handlers()
    overlay.register_draw()
    collision_overlay.register_draw()


def unregister() -> None:
    axis_preview.stop()
    tcp_preview.stop()
    velocity.forget()
    external_axes.forget()
    tcp.forget()
    deferral.forget()
    optimize.forget()
    # The compiled kernels hold JAX's memory, which unloading the stack is for.
    trajectory.forget()
    overlay.unregister_draw()
    collision_overlay.unregister_draw()
    handlers.unregister_handlers()

    for module in reversed(_MODULES):
        if hasattr(module, "unregister_props"):
            module.unregister_props()

    for module in reversed(_MODULES):
        for cls in reversed(module.classes):
            bpy.utils.unregister_class(cls)

    runtime.unload_solver_stack()
