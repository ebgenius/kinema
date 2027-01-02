"""IK operators: add a target, snap it, bake it down.

The IK control is an ordinary bone. It is not parented into the joint chain --
that would make its own position depend on the solve it drives -- so it hangs
off the Root bone and is keyframed like any other control.

Baking matters more than it sounds. A live handler is convenient but it is also
a dependency: a .blend that only animates correctly while Kinema is installed
and enabled is not a deliverable. Baking writes plain FK keyframes, after which
the file renders anywhere, on a farm, with the add-on absent.
"""

from __future__ import annotations

from contextlib import contextmanager

import bpy
import numpy as np
from bpy.props import BoolProperty, IntProperty, StringProperty
from bpy.types import Operator

from .. import following, handlers
from ..rig import builder, widgets
from ..solver import branches, chain, manager
from ..ui.panel import active_rig
from . import strips
from .outcome import Outcome, reported


def _np4(matrix) -> np.ndarray:
    return np.array([[matrix[r][c] for c in range(4)] for r in range(4)])

IK_SUFFIX = ".ik"


def _ik_bone_name(tcp_bone: str) -> str:
    return f"{tcp_bone}{IK_SUFFIX}"


class KinemaRigOperator(Operator):
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        return active_rig(context) is not None


class KINEMA_OT_add_ik(KinemaRigOperator):
    bl_idname = "kinema.add_ik"
    bl_label = "Add IK Target"
    bl_description = "Create a keyframable IK control at the tool centre point"

    def execute(self, context: bpy.types.Context) -> set[str]:
        return reported(self, add_ik_target(context, active_rig(context)))

    @staticmethod
    def _warm_up(context, rig, ik_name: str) -> float:
        return _warm_up(context, rig, ik_name)


def add_ik_target(context, rig) -> Outcome:
    """A keyframable IK control at ``rig``'s tool centre point, with live IK on:
    what Add IK Target does."""
    tcp_bone = builder.tool_bone_name(rig)
    if tcp_bone not in rig.data.bones:
        return Outcome(False, "ERROR", "This rig has no tool bone; create one first")

    ik_name = _ik_bone_name(tcp_bone)
    previous_active = context.view_layer.objects.active
    context.view_layer.objects.active = rig
    if rig.mode != "OBJECT":
        bpy.ops.object.mode_set(mode="OBJECT")

    bpy.ops.object.mode_set(mode="EDIT")
    try:
        edit_bones = rig.data.edit_bones
        tcp = edit_bones[tcp_bone]
        ik = edit_bones.get(ik_name) or edit_bones.new(ik_name)
        ik.head = tcp.head
        ik.tail = tcp.tail
        ik.roll = tcp.roll
        # Parented to Root, never into the chain: an IK goal that moved
        # with the arm it drives would chase its own tail.
        ik.parent = edit_bones.get(builder.ROOT_BONE)
        ik.use_connect = False
    finally:
        bpy.ops.object.mode_set(mode="OBJECT")

    pose_bone = rig.pose.bones[ik_name]
    pose_bone.rotation_mode = "QUATERNION"
    pose_bone.custom_shape = widgets.ensure_widgets()["ik_target"]
    pose_bone.use_custom_shape_bone_size = True

    armature = rig.data
    for collection in armature.collections_all:
        if collection.name == builder.COLLECTION_IK:
            collection.assign(armature.bones[ik_name])
            collection.is_visible = True

    rig[builder.PROP_IK_BONE] = ik_name

    # Snap the goal onto the tip's *current* pose before switching live IK
    # on. A new bone starts at its rest position, so enabling the solver
    # first would immediately drag the arm back to the URDF rest pose and
    # throw away whatever the user had posed. The tip is usually the TCP,
    # but the rig may already be aimed at a bone further up the chain.
    context.view_layer.update()
    pose_bone.matrix = rig.pose.bones[manager.tip_bone(rig)].matrix.copy()
    context.view_layer.update()

    held = hold_external_axes(rig)

    # The chain, not the compiled solver: the model has not changed, so one
    # compiled before -- say before Remove IK Target -- is still right, and the
    # warm-up below then costs nothing.
    manager.forget_chain(rig)
    handlers.reset(rig)
    handlers.register_handlers()

    # Pay JAX's one-off JIT compilation here, behind a wait cursor, rather
    # than letting it land on the user's first drag of the control.
    compile_seconds = KINEMA_OT_add_ik._warm_up(context, rig, ik_name)

    rig.kinema_ik_enabled = True
    if previous_active is not None:
        context.view_layer.objects.active = previous_active

    message = f"IK target '{ik_name}' created"
    if compile_seconds > 1.0:
        message += f" (solver compiled in {compile_seconds:.1f}s)"
    if held:
        message += f"; holding {', '.join(held)} by hand"
    return Outcome(True, "INFO", message)


def _warm_up(context, rig, ik_name: str) -> float:
    import time

    solver = manager.get_solver(rig, ik_name)
    if solver is None:
        return 0.0
    started = time.perf_counter()
    # A script may run with no window to show a cursor in.
    window = getattr(context, "window", None)
    if window is not None:
        window.cursor_set("WAIT")
    try:
        # Solving for where the tool already is: compiles the kernel without
        # moving the robot.
        solver.solve(rig, getattr(rig, "kinema_solver_mode", manager.MODE_PYROKI))
    except Exception:  # noqa: BLE001 - warmup is best-effort
        pass
    finally:
        if window is not None:
            window.cursor_set("DEFAULT")
    return time.perf_counter() - started


class KINEMA_OT_remove_ik(KinemaRigOperator):
    bl_idname = "kinema.remove_ik"
    bl_label = "Remove IK Target"
    bl_description = "Delete the IK control and return the rig to plain FK"

    def execute(self, context: bpy.types.Context) -> set[str]:
        rig = active_rig(context)
        ik_name = rig.get(builder.PROP_IK_BONE)
        if not ik_name:
            self.report({"WARNING"}, "This rig has no IK target")
            return {"CANCELLED"}

        context.view_layer.objects.active = rig
        if rig.mode != "OBJECT":
            bpy.ops.object.mode_set(mode="OBJECT")
        bpy.ops.object.mode_set(mode="EDIT")
        try:
            edit_bones = rig.data.edit_bones
            if ik_name in edit_bones:
                edit_bones.remove(edit_bones[ik_name])
        finally:
            bpy.ops.object.mode_set(mode="OBJECT")

        if builder.PROP_IK_BONE in rig:
            del rig[builder.PROP_IK_BONE]
        rig.kinema_ik_enabled = False
        # Kept compiled: adding the target back is the likeliest next step.
        manager.forget_chain(rig)
        handlers.reset(rig)
        self.report({"INFO"}, "IK target removed")
        return {"FINISHED"}


class KINEMA_OT_snap_ik(KinemaRigOperator):
    bl_idname = "kinema.snap_ik"
    bl_label = "Snap IK to Tool"
    bl_description = (
        "Move the IK control onto the tool's current position, so switching "
        "from FK posing to IK does not jerk the arm"
    )

    def execute(self, context: bpy.types.Context) -> set[str]:
        rig = active_rig(context)
        ik_name = rig.get(builder.PROP_IK_BONE)
        tip_name = manager.tip_bone(rig)
        if not ik_name or ik_name not in rig.pose.bones:
            self.report({"ERROR"}, "This rig has no IK target")
            return {"CANCELLED"}
        if tip_name not in rig.pose.bones:
            self.report({"ERROR"}, f"This rig has no bone named '{tip_name}'")
            return {"CANCELLED"}

        context.view_layer.update()
        rig.pose.bones[ik_name].matrix = rig.pose.bones[tip_name].matrix.copy()
        context.view_layer.update()
        handlers.reset(rig)
        self.report({"INFO"}, f"IK target snapped to '{tip_name}'")
        return {"FINISHED"}


#: How far the IK target may be from the tool, in metres and radians, and stand
#: on it: what the solvers call a solve done (POSITION_TOLERANCE x 10).
ON_TOOL_POSITION = 1e-3
ON_TOOL_ROTATION = 1e-3


def goal_off_tool(rig) -> bool:
    """Whether ``rig``'s IK target has been left off the bone it aims with: dragged
    out of reach, or the tool posed by hand while live IK was off. False with no
    IK target, where there is nothing to snap."""
    ik_name, tip = rig.get(builder.PROP_IK_BONE), manager.tip_bone(rig)
    bones = rig.pose.bones
    if not ik_name or ik_name not in bones or tip not in bones:
        return False
    goal, tool = _np4(bones[ik_name].matrix), _np4(bones[tip].matrix)
    if float(np.linalg.norm(goal[:3, 3] - tool[:3, 3])) > ON_TOOL_POSITION:
        return True
    return _turn_between(goal, tool) > ON_TOOL_ROTATION


def _turn_between(a: np.ndarray, b: np.ndarray) -> float:
    """The angle, in radians, between two pose matrices' rotations.

    Turned only: a Root scaled by 2 scales both, and a trace of 4 (1 + 2 cos)
    past 3 would read as no turn at all, so each column is made unit first.
    """
    a_turn = a[:3, :3] / np.linalg.norm(a[:3, :3], axis=0)
    b_turn = b[:3, :3] / np.linalg.norm(b[:3, :3], axis=0)
    turn = (float(np.trace(a_turn.T @ b_turn)) - 1.0) / 2.0
    return float(np.arccos(np.clip(turn, -1.0, 1.0)))


#: Use a smaller search during live dragging than in Find Solutions.
AUTO_SEEDS = 12
#: How far the target moves, and how long goes by, before a search that found
#: nothing is tried again: out of reach, each drag update would otherwise search.
AUTO_MOVE = 0.01
AUTO_TURN = np.radians(5.0)
AUTO_INTERVAL = 0.5
#: rig identity -> (the goal last searched for and found nothing at, when).
_auto_searched: dict[int | str, tuple[np.ndarray, float]] = {}
#: Rigs Auto Configuration has switched to another configuration since a
#: waypoint was last recorded on them: a linear move from that waypoint can't
#: cross the switch, so the quick bar says so until the next is recorded.
_auto_switched: set[int | str] = set()
#: rig identity -> the timer running a search the interval put off, once it is up.
_auto_retry: dict[int | str, object] = {}


def forget_auto_search(rig=None) -> None:
    """Search again on the next miss: tracking was regained, or a file opened."""
    if rig is None:
        _auto_searched.clear()
        _auto_switched.clear()
        # Their timers went with the file: Blender drops a timer that isn't persistent.
        _auto_retry.clear()
    else:
        _auto_searched.pop(manager.rig_identity(rig), None)


def auto_found_nothing(rig) -> bool:
    """Whether Auto Configuration's last search, for where the target is or near it,
    found no configuration that reaches it: the target is out of reach."""
    return manager.rig_identity(rig) in _auto_searched


def switched_since_recorded(rig) -> bool:
    """Whether Auto Configuration has switched ``rig``'s configuration since a
    waypoint was last recorded on it."""
    return manager.rig_identity(rig) in _auto_switched


def forget_switch(rig) -> None:
    """A waypoint was recorded: taught in the configuration the arm is in now."""
    _auto_switched.discard(manager.rig_identity(rig))


def _moved_on(last: np.ndarray, goal: np.ndarray) -> bool:
    if float(np.linalg.norm(goal[:3, 3] - last[:3, 3])) > AUTO_MOVE:
        return True
    return _turn_between(last, goal) > AUTO_TURN


def _search_later(identity: int | str, delay: float) -> None:
    """Solve the rig of ``identity`` live once more after ``delay`` seconds, which searches if
    it still misses. One timer per rig: a drag asks on every update."""
    if identity in _auto_retry:
        return

    def retry():
        _auto_retry.pop(identity, None)
        rig = manager.find_rig(identity)
        if (
            not _playing_or_rendering()
            and rig is not None
            and getattr(rig, "kinema_ik_enabled", False)
            and getattr(rig, "kinema_auto_configuration", False)
        ):
            handlers.solve_rig(rig, force=True, live=True)
        return None

    _auto_retry[identity] = retry
    bpy.app.timers.register(retry, first_interval=max(0.0, delay))


def _playing_or_rendering() -> bool:
    """Whether frames are playing in any window, or a render is running: Auto
    Configuration is for a drag, and a timer can fire in either."""
    if bpy.app.is_job_running("RENDER"):
        return True
    wm = bpy.context.window_manager
    windows = wm.windows if wm is not None else ()
    return any(window.screen and window.screen.is_animation_playing for window in windows)


def _would_compile(rig, solver) -> bool:
    """Whether a search now would build PyRoki for a rig whose live solves put the
    build off (``manager.defer``): a JAX compile in the middle of a drag, the pause
    deferring is there to spare. Searched once it is built."""
    mode = getattr(rig, "kinema_solver_mode", manager.MODE_PYROKI)
    if mode not in (manager.MODE_PYROKI, manager.MODE_OFF):
        return False
    return manager.deferred(rig) and solver.pyroki(rig, build=False) is None


def reconfigure(rig, solver) -> bool:
    """After a live solve that missed: find the configurations that reach the goal,
    and stand the arm in the one nearest where it is. Returns whether it did.

    A miss is either the goal out of reach, where no configuration reaches it and
    nothing changes, or the arm unable to get there from the configuration it is
    in -- the wrist would have to flip, a joint is at its limit -- where another
    configuration reaches it. Searching tells the two apart. One that found nothing
    is not tried again until the goal has moved on, and then no sooner than half a
    second after it: out of reach, every drag update would search.
    """
    import time

    if _would_compile(rig, solver):
        return False
    goal = _np4(rig.pose.bones[solver.ik_bone].matrix)
    last = _auto_searched.get(manager.rig_identity(rig))
    now = time.perf_counter()
    if last is not None and not _moved_on(last[0], goal):
        return False
    if last is not None and now - last[1] < AUTO_INTERVAL:
        # Moved on, but too soon after the last search. Searched once the interval
        # is up, so a target let go of here is still searched for: nothing else
        # would solve again until it moved.
        _search_later(manager.rig_identity(rig), AUTO_INTERVAL - (now - last[1]))
        return False
    found = manager.find_solutions(rig, solver, seeds=AUTO_SEEDS)
    if not found:
        _auto_searched[manager.rig_identity(rig)] = (goal, now)
        return False
    forget_auto_search(rig)
    current = chain.read_configuration(rig, solver.chain)
    held = manager.held_mask(rig, solver.chain)
    index = branches.nearest([s.q for s in found], current, held)
    chain.write_configuration(rig, solver.chain, np.asarray(found[index].q), skip=held)
    # The configurations found, as Find Solutions keeps them: the arrows step
    # among them, and the quick bar says which this is.
    _store_solutions(rig, solver, found)
    rig.kinema_active_solution = index
    _auto_switched.add(manager.rig_identity(rig))
    return True


class KINEMA_OT_set_ik_tip(KinemaRigOperator):
    bl_idname = "kinema.set_ik_tip"
    bl_label = "Set IK Target Bone"
    bl_description = (
        "Aim the solver at this bone. Everything above it in the chain stays "
        "free; everything below it stops being solved. If the target is already "
        "animated, this keys the change on the current frame"
    )

    #: Index into builder.joint_bones(rig); -1 restores the TCP marker.
    index: IntProperty(name="Bone", default=-1, options={"SKIP_SAVE"})
    snap: BoolProperty(
        name="Snap the Control",
        description="Move the IK control onto the new tip, so the arm does not jump",
        default=True,
        options={"SKIP_SAVE"},
    )

    def execute(self, context: bpy.types.Context) -> set[str]:
        rig = active_rig(context)
        joints = builder.joint_bones(rig)
        if self.index < -1 or self.index >= len(joints):
            self.report({"ERROR"}, "That bone is not part of this rig's chain")
            return {"CANCELLED"}

        tip_name = manager.tip_bone_for(rig, self.index)

        # Where the new tip is *now*, read before the tip changes. Writing
        # kinema_ik_tip drops the cached goal, so the very next depsgraph
        # update solves the new chain against the old goal and moves the arm --
        # and a snapshot taken after that would capture the disturbed pose and
        # bake the jerk in, which is exactly what this operator promises not to
        # do.
        context.view_layer.update()
        landing = (
            rig.pose.bones[tip_name].matrix.copy()
            if tip_name in rig.pose.bones
            else None
        )

        # No manager.invalidate() here: get_solver compares the tip and rebuilds
        # on its own, and invalidating would also throw away the compiled PyRoki
        # kernels this rig has already paid for -- the exact thing that makes
        # scrubbing a keyframed tip affordable.
        rig.kinema_ik_tip = self.index
        # On an already-animated tip a plain write does not survive: the next
        # animation evaluation puts the curve's value back, so the radio button
        # would appear to do nothing at all. Changing the target on a frame that
        # is already keyed means keying it there.
        if _tip_curves(rig):
            rig.keyframe_insert(data_path=TIP_PATH, frame=context.scene.frame_current)
        _force_constant_tip_keys(rig)

        ik_name = rig.get(builder.PROP_IK_BONE)
        if self.snap and landing is not None and ik_name and ik_name in rig.pose.bones:
            rig.pose.bones[ik_name].matrix = landing
        handlers.reset(rig)
        context.view_layer.update()

        self.report({"INFO"}, f"IK now targets '{tip_name}'")
        return {"FINISHED"}


class KINEMA_OT_key_ik_tip(KinemaRigOperator):
    bl_idname = "kinema.key_ik_tip"
    bl_label = "Key IK Target Bone"
    bl_description = (
        "Keyframe which bone IK aims at, so a shot can hand the goal from one "
        "bone to another part-way through"
    )

    def execute(self, context: bpy.types.Context) -> set[str]:
        rig = active_rig(context)
        frame = context.scene.frame_current
        if not rig.keyframe_insert(data_path=TIP_PATH, frame=frame):
            self.report({"WARNING"}, "Could not key the IK target bone")
            return {"CANCELLED"}

        # This, rather than the property's decorator dot, is the offered way to
        # key the tip -- because it is the only one that can guarantee the
        # channel steps rather than ramps.
        _force_constant_tip_keys(rig)
        self.report({"INFO"}, f"IK target bone keyed at frame {frame}")
        return {"FINISHED"}


class KINEMA_OT_find_solutions(KinemaRigOperator):
    """Search for the other configurations that reach the current goal.

    A six-axis arm can put its tool in one place up to eight different ways,
    and until now the rig offered whichever one the solver happened to land on.
    This finds the rest by seeding the solver from configurations scattered
    across the joint limits -- see solver/branches.py for why that is a search
    and not an enumeration.
    """

    bl_idname = "kinema.find_solutions"
    bl_label = "Find Solutions"
    bl_description = (
        "Search for other arm configurations that reach the same tool pose, "
        "so you can pick the one that reads best on camera. The robot stays where "
        "it stands"
    )

    seeds: IntProperty(
        name="Seeds",
        description="How many starting configurations to try. More finds more",
        default=0,
        min=0,
        max=400,
        options={"SKIP_SAVE"},
    )

    def execute(self, context: bpy.types.Context) -> set[str]:
        return reported(self, search_solutions(context, active_rig(context), self.seeds))


def search_solutions(context, rig, seeds: int = 0) -> Outcome:
    """Find the configurations that reach ``rig``'s goal, leaving the arm as it
    stands, and select the one it stands in: what Find Solutions does."""
    ik_name = rig.get(builder.PROP_IK_BONE)
    if not ik_name or ik_name not in rig.pose.bones:
        return Outcome(False, "ERROR", "This rig has no IK target to search around")

    solver = manager.get_solver(rig, ik_name)
    if solver is None:
        return Outcome(False, "ERROR", "Could not prepare a solver for this rig")

    # Live IK held off from the arm being read to its being put back, as a bake
    # holds it off: the search runs many solves, which the handler would
    # interleave with its own, and an update in between could solve a goal moved
    # before the search and move the arm it is to leave where it stands.
    with handlers.suspended():
        context.view_layer.update()
        before = chain.read_configuration(rig, solver.chain)
        window = getattr(context, "window", None)
        if window is not None:
            window.cursor_set("WAIT")
        try:
            found = manager.find_solutions(rig, solver, seeds=seeds)
        finally:
            if window is not None:
                window.cursor_set("DEFAULT")

        _store_solutions(rig, solver, found)
        if found:
            # The one the arm stands in: searching again is not a way to be moved
            # on to another, and the arrows step from where the arm is.
            rig.kinema_active_solution = branches.nearest(
                [s.q for s in found], before, manager.held_mask(rig, solver.chain)
            )
        # Put the arm back: searching is not a way to lose the pose you had.
        chain.write_configuration(rig, solver.chain, before)
        context.view_layer.update()

    if not found:
        return Outcome(
            False, "WARNING", "No configuration reached that pose. It may be out of reach"
        )
    return Outcome(
        True,
        "INFO",
        f"Found {len(found)} configuration{'s' if len(found) != 1 else ''} "
        f"(from {seeds or branches.DEFAULT_SEEDS} seeds; more seeds may find more)",
    )


class KINEMA_OT_apply_solution(KinemaRigOperator):
    bl_idname = "kinema.apply_solution"
    bl_label = "Apply Solution"
    bl_description = (
        "Pose the robot in the next or previous configuration. Where the target "
        "has moved since they were found, they are found again first, from where "
        "the arm stands"
    )

    #: Index into the stored solutions. -1 steps by ``step`` instead.
    index: IntProperty(name="Index", default=-1, options={"SKIP_SAVE"})
    step: IntProperty(name="Step", default=0, options={"SKIP_SAVE"})

    def execute(self, context: bpy.types.Context) -> set[str]:
        rig = active_rig(context)
        if self.index < 0 and (not solution_count(rig) or solutions_are_stale(rig)):
            # Found for a goal since moved, or not yet: found again for this one,
            # from where the arm stands, and the step taken from there.
            searched = search_solutions(context, rig)
            if not searched.done:
                return reported(self, searched)
        stored = _read_solutions(rig)
        if not stored:
            self.report({"ERROR"}, "No solutions found yet")
            return {"CANCELLED"}

        index = self.index
        if index < 0:
            # Wraps, so cycling with the arrows never dead-ends.
            index = (int(rig.kinema_active_solution) + self.step) % len(stored)
        elif index >= len(stored):
            # Only reachable by calling the operator directly -- the arrows
            # wrap and cannot get here -- but an out-of-range index used to
            # raise IndexError out of execute rather than report anything.
            self.report({"ERROR"}, f"There is no solution {index + 1}")
            return {"CANCELLED"}

        solver = manager.get_solver(rig, rig.get(builder.PROP_IK_BONE))
        if solver is None or len(stored[index]) != solver.chain.dof:
            self.report(
                {"ERROR"}, "These solutions were found for a different chain"
            )
            return {"CANCELLED"}

        rig.kinema_active_solution = index
        # Held joints left as they are, as a live solve leaves them. The search
        # stored them as the rig shows them, a rail dragged past its limit at
        # the limit; writing that over the channel would lose the drag.
        chain.write_configuration(
            rig, solver.chain, np.array(stored[index]),
            skip=manager.held_mask(rig, solver.chain),
        )
        # The goal has not moved, and PyRoki's rest cost biases toward the seed,
        # so the next live solve stays on the configuration just chosen rather
        # than sliding back to the one it came from.
        handlers.reset(rig)
        context.view_layer.update()
        self.report({"INFO"}, f"Solution {index + 1} of {len(stored)}")
        return {"FINISHED"}


class KINEMA_OT_add_swivel(KinemaRigOperator):
    """A swivel ring for a redundant arm: turn it and the elbow swings round.

    A seven-axis arm holding its tool still can still swing its elbow round the
    line from shoulder to wrist. Blender animators steer a character's elbow
    with a control that rides the arm, so this is one: a ring on that line that
    only turns about it. Its single rotation channel is the elbow's angle -- it
    keys as one curve, follows the arm wherever the tool goes, and cannot be put
    somewhere the elbow could never reach.
    """

    bl_idname = "kinema.add_swivel"
    bl_label = "Add Elbow Swivel"
    bl_description = (
        "Add a ring on the shoulder-to-wrist line that swings the elbow of a "
        "redundant arm while the tool stays put"
    )

    shoulder: StringProperty(name="Shoulder", default="", options={"SKIP_SAVE"})
    elbow: StringProperty(name="Elbow", default="", options={"SKIP_SAVE"})
    wrist: StringProperty(name="Wrist", default="", options={"SKIP_SAVE"})

    def execute(self, context: bpy.types.Context) -> set[str]:
        import numpy as np

        from ..solver import swivel as swivel_mod

        rig = active_rig(context)
        ik_name = rig.get(builder.PROP_IK_BONE)
        if not ik_name or ik_name not in rig.pose.bones:
            self.report({"ERROR"}, "Add an IK target first")
            return {"CANCELLED"}

        solver = manager.get_solver(rig, ik_name)
        if solver is None:
            self.report({"ERROR"}, "Could not prepare a solver for this rig")
            return {"CANCELLED"}
        held = manager.held_mask(rig, solver.chain)
        free = [n for n, h in zip(solver.chain.bone_names, held, strict=True) if not h]
        if len(free) <= 6:
            self.report(
                {"ERROR"},
                f"This arm has {len(free)} joints left to IK. A swivel needs "
                "freedom left over after the tool pose -- seven or more",
            )
            return {"CANCELLED"}

        # Defaults that are exact on a spherical shoulder and wrist: the second
        # joint sits on the first's axis, the second-to-last where the wrist
        # axes cross, and the elbow in the middle.
        shoulder = self.shoulder or free[1]
        elbow = self.elbow or _default_elbow_joint(free)
        wrist = self.wrist or free[-2]
        for name in (shoulder, elbow, wrist):
            if name not in rig.data.bones:
                self.report({"ERROR"}, f"'{name}' is not a bone on this rig")
                return {"CANCELLED"}

        context.view_layer.update()
        # Read before Edit mode: Bone.head_local is not live while it is open.
        bones = rig.data.bones
        rest_shoulder = bones[shoulder].head_local.copy()
        rest_wrist = bones[wrist].head_local.copy()
        span = rest_wrist - rest_shoulder
        if span.length < 1e-6:
            self.report({"ERROR"}, "The shoulder and wrist joints coincide")
            return {"CANCELLED"}

        pose = rig.pose.bones
        now = {
            n: np.array(pose[n].matrix.translation, dtype=float)
            for n in (shoulder, elbow, wrist)
        }
        axis_now = now[wrist] - now[shoulder]
        axis_length = float(np.linalg.norm(axis_now))
        # A non-zero rest span says nothing about the pose: an arm whose upper arm
        # and forearm are the same length can fold its wrist onto its shoulder,
        # and dividing by that would put NaN into the ring's size.
        if axis_length < 1e-6:
            self.report(
                {"ERROR"},
                "The shoulder and wrist coincide in the current pose; unfold the arm first",
            )
            return {"CANCELLED"}
        axis_now /= axis_length
        offset = now[elbow] - now[shoulder]
        # The ring is as wide as the elbow is far from the line, so its knob
        # starts beside the elbow -- with a floor, so a straight arm still gets
        # a ring you can see and grab.
        radius = float(np.linalg.norm(offset - np.dot(offset, axis_now) * axis_now))
        radius = max(radius, span.length * 0.15)

        previous_active = context.view_layer.objects.active
        context.view_layer.objects.active = rig
        if rig.mode != "OBJECT":
            bpy.ops.object.mode_set(mode="OBJECT")
        bpy.ops.object.mode_set(mode="EDIT")
        try:
            edit_bones = rig.data.edit_bones
            axis = edit_bones.get(builder.SWIVEL_AXIS_BONE) or edit_bones.new(
                builder.SWIVEL_AXIS_BONE
            )
            axis.head = rest_shoulder
            axis.tail = rest_wrist
            # Parented to Root, never into the chain. Its constraints put it on
            # the arm; parenting it into the arm would make it chase itself.
            axis.parent = edit_bones.get(builder.ROOT_BONE)
            axis.use_connect = False

            ring = edit_bones.get(builder.SWIVEL_BONE) or edit_bones.new(builder.SWIVEL_BONE)
            middle = rest_shoulder + span * 0.5
            ring.head = middle
            ring.tail = middle + span.normalized() * radius
            ring.parent = axis
            ring.use_connect = False
        finally:
            bpy.ops.object.mode_set(mode="OBJECT")

        # The axis follows the arm by Blender's own constraints, evaluated with
        # the rest of the rig -- so it tracks with IK off, during playback and
        # at render, and the handler never has to write it.
        axis_pose = pose[builder.SWIVEL_AXIS_BONE]
        # One at a time: a pose bone's constraint collection has no clear(),
        # unlike an object's, and re-adding a swivel must not stack a second
        # pair of constraints on the first.
        for constraint in list(axis_pose.constraints):
            axis_pose.constraints.remove(constraint)
        copy = axis_pose.constraints.new("COPY_LOCATION")
        copy.target, copy.subtarget = rig, shoulder
        track = axis_pose.constraints.new("DAMPED_TRACK")
        track.target, track.subtarget = rig, wrist
        track.track_axis = "TRACK_Y"
        _lock_all(axis_pose)

        ring_pose = pose[builder.SWIVEL_BONE]
        _lock_all(ring_pose)
        # One channel, like a joint bone's: rotation about the line.
        ring_pose.rotation_mode = "YXZ"
        ring_pose.lock_rotation = (True, False, True)
        ring_pose.rotation_euler = (0.0, 0.0, 0.0)
        ring_pose.custom_shape = widgets.ensure_widgets()["swivel"]
        ring_pose.use_custom_shape_bone_size = True

        _assign_only(rig, builder.SWIVEL_AXIS_BONE, builder.COLLECTION_MECHANISM)
        _assign_only(rig, builder.SWIVEL_BONE, builder.COLLECTION_IK)

        # Turn the knob onto the elbow before anything solves, so adding the
        # control changes nothing until it is turned.
        context.view_layer.update()
        matrix = ring_pose.matrix
        line = np.array(matrix.col[1][:3], dtype=float)
        knob = np.array(matrix.col[2][:3], dtype=float)
        toward = now[elbow] - now[shoulder]
        ring_pose.rotation_euler[1] = swivel_mod.signed_angle(line, knob, toward)

        rig[builder.PROP_SWIVEL_BONE] = builder.SWIVEL_BONE
        rig[builder.PROP_SWIVEL_AXIS] = builder.SWIVEL_AXIS_BONE
        rig[builder.PROP_SWIVEL_SHOULDER] = shoulder
        rig[builder.PROP_ELBOW_JOINT] = elbow
        rig[builder.PROP_SWIVEL_WRIST] = wrist
        # Control bones, not joints: the model is unchanged, so the compiled
        # solver stays and only the elbow kernel below is new.
        manager.forget_chain(rig)
        handlers.reset(rig)
        context.view_layer.update()

        # An elbow goal is a different problem for JAX, so it compiles again --
        # paid here behind a wait cursor rather than on the first turn.
        seconds = KINEMA_OT_add_ik._warm_up(context, rig, ik_name)
        if previous_active is not None:
            context.view_layer.objects.active = previous_active

        message = f"Swivel on {shoulder} - {elbow} - {wrist}"
        if seconds > 1.0:
            message += f" (solver compiled in {seconds:.1f}s)"
        self.report({"INFO"}, message)
        return {"FINISHED"}


class KINEMA_OT_remove_swivel(KinemaRigOperator):
    bl_idname = "kinema.remove_swivel"
    bl_label = "Remove Elbow Swivel"
    bl_description = "Delete the swivel; the arm solves on the tool alone"

    def execute(self, context: bpy.types.Context) -> set[str]:
        rig = active_rig(context)
        names = [rig.get(builder.PROP_SWIVEL_BONE), rig.get(builder.PROP_SWIVEL_AXIS)]
        if not any(names):
            self.report({"WARNING"}, "This rig has no swivel")
            return {"CANCELLED"}

        context.view_layer.objects.active = rig
        if rig.mode != "OBJECT":
            bpy.ops.object.mode_set(mode="OBJECT")
        bpy.ops.object.mode_set(mode="EDIT")
        try:
            edit_bones = rig.data.edit_bones
            for name in names:
                if name and name in edit_bones:
                    edit_bones.remove(edit_bones[name])
        finally:
            bpy.ops.object.mode_set(mode="OBJECT")

        for key in (
            builder.PROP_SWIVEL_BONE,
            builder.PROP_SWIVEL_AXIS,
            builder.PROP_SWIVEL_SHOULDER,
            builder.PROP_ELBOW_JOINT,
            builder.PROP_SWIVEL_WRIST,
        ):
            if key in rig:
                del rig[key]
        # The compiled solver, elbow kernel and all, is still right without it.
        manager.forget_chain(rig)
        handlers.reset(rig)
        self.report({"INFO"}, "Swivel removed")
        return {"FINISHED"}


def _lock_all(pose_bone) -> None:
    pose_bone.lock_location = (True, True, True)
    pose_bone.lock_rotation = (True, True, True)
    pose_bone.lock_rotation_w = True
    pose_bone.lock_scale = (True, True, True)


def _assign_only(rig, bone_name: str, collection_name: str) -> None:
    """Put a bone in exactly one bone collection.

    A new edit bone lands in whichever collection was active, which for the
    constrained axis would be a visible one -- and an animator who grabbed it
    would be fighting its constraints.
    """
    bone = rig.data.bones[bone_name]
    for collection in list(bone.collections):
        collection.unassign(bone)
    for collection in rig.data.collections_all:
        if collection.name == collection_name:
            collection.assign(bone)
            if collection_name == builder.COLLECTION_IK:
                collection.is_visible = True


#: Where the solutions live between finding and choosing: a flat list of joint
#: values on the rig, plus the goal they were found for so a moved target can be
#: reported as stale rather than silently offering configurations for a pose the
#: robot is no longer being asked to reach.
PROP_SOLUTIONS = "kinema_solutions"
PROP_SOLUTIONS_GOAL = "kinema_solutions_goal"
#: How wide each stored solution is. Kept so reading them back needs no solver:
#: the panel reads them on every redraw, and building a solver there would put
#: chain extraction on the UI thread every time the cache had been invalidated.
PROP_SOLUTIONS_DOF = "kinema_solutions_dof"


def hold_external_axes(rig) -> list[str]:
    """Hold the prismatic joints a chain has beyond six, base first.

    A six-axis arm on a rail or a gantry has more joints than a tool pose needs,
    but the spare ones are not an elbow to swing. They are axes an operator
    positions, and the arm reaches from wherever they stand -- so they are held
    by hand rather than handed to the solver to resolve however it likes.

    Only while the chain would otherwise stay redundant, and prismatic joints
    only. A three-axis arm with a slide has nothing to spare, and a seventh
    rotary joint is an elbow, which the swivel is for. Base first, because that
    is where external axes sit. Returns the joints it held.
    """
    from ..solver import chain as chain_mod

    chain = chain_mod.chain_from_rig(rig, manager.tip_bone(rig))
    if chain is None:
        return []
    # Start from what is already free. A joint held by hand -- a turntable, say --
    # is a spare joint already taken out, and counting it as free would hold the
    # rail as well and leave the arm fewer than six joints to reach with.
    already = manager.held_mask(rig, chain)
    free = chain.dof - int(already.sum())
    held = []
    for name, revolute, is_held in zip(
        chain.bone_names, chain.is_revolute, already, strict=True
    ):
        if free <= 6:
            break
        if not revolute and not is_held:
            rig.pose.bones[name].kinema_ik_hold = True
            held.append(name)
            free -= 1
    return held


def _default_elbow_joint(names: list[str]) -> str:
    """The middle of the chain, which is where an elbow is on an arm."""
    return names[len(names) // 2]


def _store_solutions(rig, solver, found) -> None:
    rig[PROP_SOLUTIONS] = [float(v) for s in found for v in s.q]
    rig[PROP_SOLUTIONS_DOF] = int(solver.chain.dof)
    rig[PROP_SOLUTIONS_GOAL] = [
        float(v)
        for v in _np4(rig.pose.bones[solver.ik_bone].matrix).flatten()
    ]
    rig.kinema_active_solution = 0


def _read_solutions(rig) -> list[list[float]]:
    """The stored solutions, reshaped by the width they were stored at.

    Recorded rather than re-derived, because the panel calls this on every
    redraw and asking the manager for a solver would build one on a cache miss
    -- chain extraction on the UI thread, on the first redraw after anything
    invalidated the cache.
    """
    flat = rig.get(PROP_SOLUTIONS)
    dof = int(rig.get(PROP_SOLUTIONS_DOF, 0))
    if not flat or dof <= 0 or len(flat) % dof:
        return []
    values = [float(v) for v in flat]
    return [values[i : i + dof] for i in range(0, len(values), dof)]


def solutions_are_stale(rig) -> bool:
    """True when the goal has moved since the solutions were found.

    They describe how to reach one pose. Move the target and they describe
    nothing, so the panel says so instead of offering them.
    """
    stored = rig.get(PROP_SOLUTIONS_GOAL)
    ik_name = rig.get(builder.PROP_IK_BONE)
    if not stored or len(stored) != 16 or not ik_name or ik_name not in rig.pose.bones:
        return False
    goal = _np4(rig.pose.bones[ik_name].matrix).flatten()
    return bool(np.max(np.abs(np.array([float(v) for v in stored]) - goal)) > 1e-5)


def solution_count(rig) -> int:
    return len(_read_solutions(rig))


@contextmanager
def _bake_destination(rig, first, last, context):
    """Check the actual job curves and resume a comparison on refusal."""
    from . import before_optimize

    comparing = before_optimize.playing_before(rig)
    before_optimize.play_optimized(rig)
    bake = None
    try:
        with strips.baking(rig, first, last, context) as bake:
            yield bake
    finally:
        # The temporary bake strip and overlay must be gone before replay.
        if comparing and (bake is None or not bake.keep):
            before_optimize.play_before(rig)


def _remove_keys(points, first, last):
    """Clear a covered curve in bulk. Recalculate handles once for partial clears."""
    if not points:
        return
    if first <= points[0].co[0] and points[-1].co[0] <= last:
        points.clear()
        return
    for index in range(len(points) - 1, -1, -1):
        point = points[index]
        if first <= point.co[0] <= last:
            points.remove(point, fast=True)


def _bake_leaders(rig, scene, frames, ik_name):
    """Check all dependencies before clearing keys. A cycle can start mid-bake."""
    target = rig.pose.bones[ik_name]
    if not (rig.parent or rig.constraints) and not any(
        bone.constraints for bone in (target, *target.parent_recursive)
    ):
        return {}, None

    plans = {}
    original = scene.frame_current
    switched = ik_switch_is_animated(rig)
    try:
        for frame in frames:
            scene.frame_set(frame)
            if switched and not rig.kinema_ik_enabled:
                continue
            batches, blocked = following.plan(handlers.live_rigs(scene), bake=rig)
            if rig in blocked:
                return {}, f"{blocked[rig]} at frame {frame}"
            if len(batches) > 1:
                plans[frame] = batches
    finally:
        scene.frame_set(original)
    return plans, None


class KINEMA_OT_bake_ik(KinemaRigOperator):
    bl_idname = "kinema.bake_ik"
    bl_label = "Bake IK to Keyframes"
    bl_description = (
        "Solve every frame and key the joints, so the animation plays back "
        "without Kinema installed"
    )

    frame_start: IntProperty(name="Start", default=1)
    frame_end: IntProperty(name="End", default=250)
    step: IntProperty(name="Step", default=1, min=1, max=10)
    disable_live_ik: BoolProperty(
        name="Disable Live IK",
        description="Turn the live solver off afterwards, so the baked keys are what plays",
        default=True,
    )
    clear_existing: BoolProperty(
        name="Clear Existing Keys",
        description="Remove existing joint keyframes in the range before baking",
        default=True,
    )

    def invoke(self, context: bpy.types.Context, event) -> set[str]:
        scene = context.scene
        self.frame_start = scene.frame_start
        self.frame_end = scene.frame_end
        return context.window_manager.invoke_props_dialog(self)

    def execute(self, context: bpy.types.Context) -> set[str]:
        rig = active_rig(context)
        from . import takes

        if not rig.is_editable:
            self.report({"ERROR"}, "Make the robot local to bake motion")
            return {"CANCELLED"}
        if takes.editing(rig):
            self.report({"WARNING"}, takes.RETURN)
            return {"CANCELLED"}
        ik_name = rig.get(builder.PROP_IK_BONE)
        if not ik_name or ik_name not in rig.pose.bones:
            self.report({"ERROR"}, "This rig has no IK target to bake")
            return {"CANCELLED"}
        if self.frame_end < self.frame_start:
            # Nothing to bake, and switching live IK off over it would still
            # rewrite the switch's keys between the two.
            self.report(
                {"ERROR"},
                f"End frame {self.frame_end} is before start frame {self.frame_start}",
            )
            return {"CANCELLED"}

        if manager.get_solver(rig, ik_name) is None:
            self.report({"ERROR"}, "Could not prepare a solver for this rig")
            return {"CANCELLED"}

        scene = context.scene
        original_frame = scene.frame_current
        mode = getattr(rig, "kinema_solver_mode", manager.MODE_PYROKI)
        if mode == manager.MODE_OFF:
            mode = manager.MODE_PYROKI

        frames = range(self.frame_start, self.frame_end + 1, self.step)
        failed = 0
        window = context.window_manager

        # Handlers suspended, not kinema_ik_enabled switched off: that property
        # is animatable, so a rig with a curve on it would have live IK restored
        # by every frame_set. frame_set fires the frame-change handler, which
        # solves and writes the pose -- and then this loop solves the same frame
        # again. With a keyed tip the two can disagree, and whichever ran last
        # wins.
        refused = strips.bake_refusal(rig, self.frame_start, self.frame_end)
        if refused:
            self.report({"ERROR"}, refused)
            return {"CANCELLED"}
        # With the job on the NLA, into a copy of its action shown on a track
        # above it over the baked range: see ops/strips.py. Refused inside it,
        # where the copy plays as what is baked, and a refusal there changes
        # nothing.
        with _bake_destination(rig, self.frame_start, self.frame_end, context) as bake:
            with handlers.suspended():
                leaders, refused = _bake_leaders(rig, scene, frames, ik_name)
                if refused:
                    self.report({"ERROR"}, refused)
                    return {"CANCELLED"}
                upstream = {obj for plan in leaders.values() for batch in plan for obj in batch}
                previous = [
                    (bone, read_joint_value(bone))
                    for obj in upstream for bone in builder.joint_bones(obj)
                ]
                bones = self._bones_over_range(rig, scene, frames, ik_name)
                if not bones:
                    self.report({"ERROR"}, "No joints to bake on this rig")
                    return {"CANCELLED"}
                unplayable = self._unplayable(rig, bones)
                if unplayable:
                    self.report(
                        {"ERROR"},
                        f"Not baked: the curves of {', '.join(unplayable)} wouldn't take or "
                        f"play the solved poses. Unlock or unmute them, remove their "
                        f"modifiers or convert their samples to keyframes, or clear them first",
                    )
                    return {"CANCELLED"}
                # Read before the curves are cleared, and only where live IK is
                # itself keyed -- a job from Generate Motion. There the joint curves
                # carry the joint moves, and they seed IK's solves where it is on.
                # Solving every frame regardless would replace each joint move
                # with IK chasing a target that stood still. See _played_values.
                played = (
                    self._played_values(rig, scene, bones, frames)
                    if ik_switch_is_animated(rig)
                    else None
                )
                if not bake.into_strip:
                    takes.snapshot(rig, "Before Bake", active=True)
                if self.clear_existing:
                    self._clear_keys(rig, bones, self.frame_start, self.frame_end)

                window.progress_begin(0, len(frames))
                try:
                    for index, frame in enumerate(frames):
                        scene.frame_set(frame)
                        if played is not None:
                            for name, value in played[frame].items():
                                set_joint_value(rig.pose.bones[name], value)
                        # A frame with live IK keyed off plays its curves, and
                        # those have just been put back. Anything else solves.
                        if played is None or rig.kinema_ik_enabled:
                            if frame in leaders:
                                handlers.solve_batches(leaders[frame], None)
                            # Per frame, not once: the tip is keyframable, so the
                            # chain can change mid-bake and a solver captured up
                            # front would go on driving the joints of a chain that
                            # is no longer live.
                            solver = manager.get_solver(rig, ik_name)
                            result = solver.solve(rig, mode) if solver is not None else None
                            if result is None or not result.converged:
                                failed += 1
                        # Every joint active anywhere in the range gets a key on every
                        # frame, not just the ones this frame's chain solved. A joint
                        # that drops out of the chain still has a value, and a channel
                        # that stopped being keyed half way through would hold its
                        # last key instead -- a different pose than the one baked.
                        for name in bones:
                            key_joint_value(rig.pose.bones[name], frame)
                        window.progress_update(index)
                finally:
                    window.progress_end()
                    # frame_set alone cannot restore unkeyed joints.
                    for bone, value in previous:
                        set_joint_value(bone, value)
                    for obj in upstream:
                        handlers.reset(obj)
                    scene.frame_set(original_frame)

            if self.disable_live_ik:
                _key_switch_off(rig, self.frame_start, self.frame_end)
                rig.kinema_ik_enabled = False
            bake.keep = True
        handlers.reset(rig)

        message = f"Baked {len(frames)} frames"
        if failed:
            message += f" ({failed} did not converge -- target may be out of reach)"
        self.report({"WARNING"} if failed else {"INFO"}, message)
        return {"FINISHED"}

    @staticmethod
    def _bones_over_range(rig, scene, frames, ik_name: str) -> list[str]:
        """Every joint that is on the IK chain at any frame in the range.

        With a static tip that is just the current chain. With a keyed one the
        chain changes part-way through, and both the channels to clear and the
        channels to key are the union over the range -- clearing only today's
        chain would leave a stale curve on a joint that becomes active later.

        Scanning costs a pass of frame_set, so it is skipped entirely when the
        tip is not animated, which is the common case.
        """
        if not _tip_curves(rig):
            solver = manager.get_solver(rig, ik_name)
            return list(solver.chain.bone_names) if solver is not None else []

        # Seeded empty, not from the current frame: the frame the user happens
        # to be sitting on need not be inside the bake range, and if it targets
        # a different tip its joints would have their existing curves cleared
        # and new keys written despite never being active in the range.
        seen: dict[str, None] = {}
        original = scene.frame_current
        try:
            for frame in frames:
                scene.frame_set(frame)
                # Chain extraction is pure matrix maths off the armature; it
                # does not build a PyRoki solver, so this pass stays cheap.
                solver = manager.get_solver(rig, ik_name)
                if solver is not None:
                    seen.update(dict.fromkeys(solver.chain.bone_names))
        finally:
            scene.frame_set(original)
        # Rig order, so the baked channels read the way the chain does.
        order = {bone.name: i for i, bone in enumerate(builder.joint_bones(rig))}
        return sorted(seen, key=lambda name: order.get(name, len(order)))

    @staticmethod
    def _played_values(rig, scene, bone_names: list[str], frames) -> dict[int, dict[str, float]]:
        """Frame -> where playback puts each animated baked joint on that frame.

        This is what playback starts every frame from. The animation system
        writes the channels first, and live IK then solves from them wherever
        it is on.

        Read off the channels frame by frame, with the handlers suspended by
        the caller, rather than off the curves. An NLA strip underneath, or
        the action's own blend and influence, change what plays, and
        ``keyframe_insert`` maps a channel's value back through that stack:
        it wants the played value, not the action's. A joint nothing animates
        holds whatever was written last, so it is left out and does the same
        here.
        """
        animated = animated_joints(rig)
        names = [name for name in bone_names if name in animated]
        played = {}
        for frame in frames:
            scene.frame_set(frame)
            played[frame] = {
                name: read_joint_value(rig.pose.bones[name]) for name in names
            }
        return played

    @staticmethod
    def _clear_keys(rig, bone_names: list[str], first: int, last: int) -> None:
        """Remove the baked joints' keys from ``first`` to ``last``, both inclusive.

        The range, not the curves: keys either side are animation the bake was
        never asked to touch -- an FK section after an IK one, the rest of a
        job baked in part. Keys between baked frames, with Step above 1, are in
        the range and go. A curve is removed only once nothing is left on it.
        """
        wanted = {f'pose.bones["{name}"]' for name in bone_names}
        first, last = _in_action_time(rig, first, last)
        # Blender 4.4+ stores curves in slotted layers/strips rather than
        # directly on the action, and only this rig's slot is ours to clear --
        # a rig sharing the action almost certainly has bones by the same names.
        for curves in own_fcurve_containers(rig):
            for curve in list(curves):
                if not any(curve.data_path.startswith(prefix) for prefix in wanted):
                    continue
                _remove_keys(curve.keyframe_points, first, last)
                if not len(curve.keyframe_points):
                    curves.remove(curve)
                else:
                    curve.update()


    def _unplayable(self, rig, bone_names: list[str]) -> list[str]:
        """The baked joints whose channel would not play what is keyed into it.

        A curve the bake keeps -- one with keys outside the range, or with Clear
        Existing Keys off -- keeps its own settings too. Locked, it takes no key,
        and ``keyframe_insert`` says so only by returning False; muted, it plays
        nothing; a modifier reshapes the solved values; samples outlast any key
        written over them. Found before anything is cleared or keyed, so a
        refusal changes nothing. A curve the clear removes whole is replaced,
        settings and all, and is no trouble -- unless its group is locked: a
        group the bone's other channels keep stays, and the new curve joins it.
        """
        first, last = _in_action_time(rig, self.frame_start, self.frame_end)
        channels = {joint_channel(rig.pose.bones[name]): name for name in bone_names}
        # A pose bone's first key on a channel goes into the group named after
        # the bone, so a locked one stops it there before any curve exists.
        locked = {
            curve.group.name
            for curves in own_fcurve_containers(rig)
            for curve in curves
            if curve.group is not None and curve.group.lock
        }
        found = [f"'{name}' (in a locked group)" for name in bone_names if name in locked]
        for curves in own_fcurve_containers(rig):
            for curve in curves:
                name = channels.get((curve.data_path, int(curve.array_index)))
                if name is None or name in locked:
                    continue
                if curve.group is not None and curve.group.lock:
                    found.append(f"'{name}' (in a locked group)")
                    continue
                kept = (
                    not self.clear_existing
                    or len(curve.sampled_points)
                    or any(not first <= p.co[0] <= last for p in curve.keyframe_points)
                )
                if not kept:
                    continue
                if curve.lock:
                    found.append(f"'{name}' (locked)")
                elif curve.mute:
                    found.append(f"'{name}' (muted)")
                elif len(curve.sampled_points):
                    found.append(f"'{name}' (baked to samples)")
                elif len(curve.modifiers):
                    found.append(f"'{name}' (with modifiers)")
        return found


def action_frame(rig, frame: float) -> float:
    """Scene ``frame`` in the time of the keys being edited: see :func:`_in_action_time`."""
    anim = rig.animation_data
    if anim is None or not anim.use_tweak_mode:
        return float(frame)
    return anim.nla_tweak_strip_time_to_scene(float(frame), invert=True)


def _in_action_time(rig, first: int, last: int) -> tuple[float, float]:
    """Scene frames ``first`` to ``last`` in the time of the keys being edited.

    The same, unless the rig is in NLA tweak mode: there the action's keys sit
    in the tweaked strip's own time, which an offset or scaled strip moves.
    ``keyframe_insert`` maps a scene frame through that already; clearing has
    to as well, or it clears another part of the action than the bake keys.
    """
    anim = rig.animation_data
    if anim is None or not anim.use_tweak_mode or first > last:
        # An empty range stays empty: sorted, a reversed one would not be.
        return first, last
    ends = sorted(action_frame(rig, f) for f in (first, last))
    return ends[0], ends[1]


#: Data path of the keyframable IK tip, on the rig object.
TIP_PATH = "kinema_ik_tip"


def key_joint_value(pose_bone, frame: int) -> None:
    """Key the one channel this joint actually uses.

    Read off the bone rather than a chain's ``is_revolute``, so it works for a
    joint that is not on the chain currently being solved. Keying all nine
    channels would fill the dope sheet with curves that can never move.

    Public because waypoint generation keys the same channels the same way, and
    reaching into another module's private for it would be worse.
    """
    is_prismatic = (
        pose_bone.bone.get(builder.PROP_JOINT_TYPE, "revolute") == "prismatic"
    )
    path, channel = ("location", 1) if is_prismatic else ("rotation_euler", 1)
    pose_bone.keyframe_insert(data_path=path, index=channel, frame=frame)


def joint_channel(pose_bone) -> tuple[str, int]:
    """``(data path, index)`` of the one curve :func:`key_joint_value` keys."""
    is_prismatic = (
        pose_bone.bone.get(builder.PROP_JOINT_TYPE, "revolute") == "prismatic"
    )
    name = "location" if is_prismatic else "rotation_euler"
    return pose_bone.path_from_id(name), 1


def set_joint_value(pose_bone, value: float) -> None:
    """Put a joint at ``value`` on that same one channel: the writing half."""
    if pose_bone.bone.get(builder.PROP_JOINT_TYPE, "revolute") == "prismatic":
        pose_bone.location[1] = float(value)
    else:
        pose_bone.rotation_euler[1] = float(value)


def read_joint_value(pose_bone) -> float:
    """That one channel's value, before any limit constraint: the reading half."""
    if pose_bone.bone.get(builder.PROP_JOINT_TYPE, "revolute") == "prismatic":
        return float(pose_bone.location[1])
    return float(pose_bone.rotation_euler[1])


def _joint_channels(rig) -> dict:
    """(data path, index) of each joint bone's one channel -> the bone's name."""
    wanted = {}
    for pose_bone in builder.joint_bones(rig):
        is_prismatic = (
            pose_bone.bone.get(builder.PROP_JOINT_TYPE, "revolute") == "prismatic"
        )
        channel = "location" if is_prismatic else "rotation_euler"
        wanted[(pose_bone.path_from_id(channel), 1)] = pose_bone.name
    return wanted


def joint_curves(rig) -> dict:
    """Bone name -> the curve animating its one joint channel, where there is one.

    Muted curves are left out: they animate nothing, and reading one would
    report a motion that never plays.
    """
    wanted = _joint_channels(rig)
    found = {}
    for container in own_fcurve_containers(rig):
        for curve in container:
            name = wanted.get((curve.data_path, curve.array_index))
            if name is not None and not curve.mute:
                found.setdefault(name, curve)
    return found


def animated_joints(rig) -> set[str]:
    """Joint bones whose channel something animates: the action or an NLA strip.

    Playback writes those channels on every frame, whatever was written to
    them before; a joint nothing animates keeps the last value written.
    """
    names = set(joint_curves(rig))
    anim = rig.animation_data
    if anim is None:
        return names
    wanted = _joint_channels(rig)
    for track in anim.nla_tracks:
        if track.mute:
            continue
        for strip in track.strips:
            if strip.mute or strip.action is None:
                continue
            slot = getattr(strip, "action_slot", None)
            handle = getattr(slot, "handle", None) if slot is not None else None
            for container in _iter_fcurve_containers(strip.action, handle):
                for curve in container:
                    name = wanted.get((curve.data_path, curve.array_index))
                    if name is not None and not curve.mute:
                        names.add(name)
    return names


def ik_switch_is_animated(rig) -> bool:
    """True if live IK is keyed on and off over time, as a generated job does."""
    return any(
        curve.data_path == builder.PROP_IK_ENABLED and not curve.mute
        for container in own_fcurve_containers(rig)
        for curve in container
    )


def _key_switch_off(rig, first: int, last: int) -> None:
    """Key live IK off from ``first`` to ``last``, and as it was either side.

    Setting the property is not enough where the switch is keyed: its curve
    puts its own value back on the next frame change, and live IK would run
    over the baked joints wherever the job had it on. Only the baked range is
    touched -- a job reaching past it keeps its switch there, on both sides:
    the switch steps from key to key, so an off key that ends up first or last
    on the curve would otherwise hold beyond the range. In NLA tweak mode the
    range is in the strip's time, as the baked keys are; a reversed strip plays
    its action backwards, so there it runs the other way.
    """
    low, high = sorted((action_frame(rig, first), action_frame(rig, last)))
    before, after = sorted((action_frame(rig, first - 1), action_frame(rig, last + 1)))
    for container in own_fcurve_containers(rig):
        for curve in container:
            if curve.data_path != builder.PROP_IK_ENABLED or curve.mute:
                continue
            kept = float(curve.evaluate(before)), float(curve.evaluate(after))
            # The range only: a key on a subframe just outside it is the job's,
            # and stays.
            _remove_keys(curve.keyframe_points, low, high)
            curve.keyframe_points.insert(before, kept[0])
            curve.keyframe_points.insert(low, 0.0)
            curve.keyframe_points.insert(after, kept[1])
            curve.update()


def _tip_curves(rig) -> list:
    """Every F-curve animating this rig's IK tip.

    A list, not a generator: both callers ask whether the tip is animated at
    all, and a generator object is truthy even when it yields nothing.
    """
    return [
        curve
        for container in own_fcurve_containers(rig)
        for curve in container
        if curve.data_path == TIP_PATH
    ]


def own_fcurve_containers(rig):
    """F-curve collections belonging to ``rig``, and to no other ID.

    One Action can hold channelbags for several slots, so two rigs may share
    it. Walking all of them and matching on data path alone would find another
    rig's ``kinema_ik_tip`` -- enough to auto-key this rig off someone else's
    animation and rewrite the other slot's interpolation -- and, worse for
    baking, another rig's identically named pose bones.

    A job laid out as NLA strips (ops/strips.py) is the rig's too, for the slot
    its strips show -- but not while Bake IK has a copy of it active, which is
    then the one being written, nor in NLA tweak mode, where the strip being
    tweaked is, and nor without a slot to tell this rig's curves from another's.

    Whichever plays a channel comes first, for a lookup that takes the first
    curve on it. The job's strips come first only where they play -- the NLA
    on, their track not muted, and no other track soloed -- and the active
    action doesn't replace them at full strength, as it does unless set
    otherwise. Blended in part, neither curve alone is what plays; the job's
    then comes first, as the motion the active action is laid over.
    """
    anim = rig.animation_data
    action = anim.action if anim else None
    job = _laid_out_job(rig, anim, action)
    if job is not None and _job_plays_first(rig, anim):
        yield from job
        job = None
    yield from _active_containers(anim, action)
    if job is not None:
        yield from job


def _job_plays_first(rig, anim) -> bool:
    """Whether the job's strips, rather than the active action, play its channels."""
    from . import strips

    soloed = any(t.is_solo for t in anim.nla_tracks)
    plays = strips.job_plays(rig)
    over = (
        not soloed and anim.action_blend_type == "REPLACE" and anim.action_influence >= 1.0
    )
    return plays and not over


def _laid_out_job(rig, anim, action):
    """The job's F-curve collections, where its strips are this rig's own
    animation besides the active action, as a list; None where they aren't."""
    job = getattr(rig, "kinema_job_action", None)
    if job is None or anim is None or anim.use_tweak_mode:
        return None
    from . import strips, takes

    if takes.editing(rig) or strips.active_is_job(rig):
        return None
    if (action is not None and strips.PROP_BAKED in action) or not strips.laid_out(rig):
        return None
    if getattr(job, "layers", None):
        handle = getattr(strips._slot(rig), "handle", None)
        return list(_iter_fcurve_containers(job, handle)) if handle is not None else []
    return list(_iter_fcurve_containers(job))


def _active_containers(anim, action):
    """The active action's F-curve collections for the slot ``anim`` plays."""
    if action is None:
        return
    if getattr(action, "layers", None):
        slot = getattr(anim, "action_slot", None)
        handle = getattr(slot, "handle", None)
        if handle is None:
            # A slotted action with no slot assigned animates nothing here.
            # Yielding the whole action instead would hand back every other
            # rig's curves, which is the failure this exists to prevent.
            return
        yield from _iter_fcurve_containers(action, handle)
        return
    # Pre-4.4 layout: an action belongs to one ID, so all of it is ours.
    yield from _iter_fcurve_containers(action)


def _force_constant_tip_keys(rig) -> None:
    """Make the tip channel step between values instead of ramping through them.

    The tip is an index, not a quantity. Interpolated at all, a hand-off from
    the TCP (-1) to joint3 (2) passes through 0 and 1 on the frames between the
    keys, so the solver drives two chains nobody asked for -- and each link it
    has not seen before pays its own JAX compile on the way past. Blender
    inserts keys with the user's default interpolation, Bezier out of the box,
    so the curve is normalised wherever Kinema touches it.
    """
    for curve in _tip_curves(rig):
        for point in curve.keyframe_points:
            point.interpolation = "CONSTANT"
        curve.update()


def _iter_fcurve_containers(action, slot_handle=None):
    """Yield every F-curve collection in an action, across Blender versions.

    ``slot_handle`` restricts the walk to one slot's channelbags, which is what
    keeps a shared action's other occupants out of the result.

    Layers are checked first, and that order is load-bearing. Blender 5.2 still
    exposes ``action.fcurves`` on a slotted action as a compatibility view, so
    testing for it first -- which this used to do -- takes the legacy path for
    every modern action and makes the slot filter below unreachable.
    """
    layers = getattr(action, "layers", None)
    if layers:
        for layer in layers:
            for strip in getattr(layer, "strips", ()):
                for channelbag in getattr(strip, "channelbags", ()):
                    if (
                        slot_handle is not None
                        and getattr(channelbag, "slot_handle", None) != slot_handle
                    ):
                        continue
                    yield channelbag.fcurves
        return
    legacy = getattr(action, "fcurves", None)
    if legacy is not None:
        yield legacy


class KINEMA_OT_dismiss_config_change(KinemaRigOperator):
    bl_idname = "kinema.dismiss_config_change"
    bl_label = "Dismiss"
    bl_description = (
        "Seen: stop warning that Auto Config changed the configuration. A linear "
        "move from the last waypoint still can't cross the change"
    )
    bl_options = {"INTERNAL"}

    def execute(self, context: bpy.types.Context) -> set[str]:
        forget_switch(active_rig(context))
        return {"FINISHED"}


classes = (
    KINEMA_OT_add_ik,
    KINEMA_OT_dismiss_config_change,
    KINEMA_OT_remove_ik,
    KINEMA_OT_snap_ik,
    KINEMA_OT_set_ik_tip,
    KINEMA_OT_key_ik_tip,
    KINEMA_OT_find_solutions,
    KINEMA_OT_apply_solution,
    KINEMA_OT_add_swivel,
    KINEMA_OT_remove_swivel,
    KINEMA_OT_bake_ik,
)
