"""Live IK: solve whenever the user moves an IK target.

This is what makes a Kinema rig feel like an ordinary Blender IK setup -- drag
the control, the arm follows -- while a nonlinear solver runs underneath.

Driving pose bones from ``depsgraph_update_post`` is a well-known way to hang
Blender, because writing to the scene from inside a depsgraph callback triggers
another depsgraph update, which calls the handler again. Two guards prevent
that, and both are needed:

1. A re-entrancy flag, so the write we cause cannot re-enter the solve.
2. A cached copy of the *problem* we last solved, so an update we did not cause
   still does nothing unless something the solver reads actually changed.
   Without this the handler would re-solve on every unrelated scene change, and
   the write from guard 1 would schedule one more pass every time.

Guard 2 is the one that needs care, because "the problem" is more than the IK
target: every input the solve reads has to be in it. An elbow target that was
left out compared equal on every drag, so the handler decided nothing had
moved and the control did nothing at all -- see :func:`_swivel_signature` and
:func:`_held_signature` for the inputs that are in it now.

There is also a time budget. A rig whose solves run over the user's configured
limit has some updates dropped, so a 30-DoF humanoid degrades to a laggy but
usable viewport rather than freezing it -- while still solving at least one
update in five, so it keeps tracking and its timing gets re-measured. A timer
catches the last movement if the drag ends on a skipped update.
"""

from __future__ import annotations

import logging
from contextlib import contextmanager
from time import monotonic, perf_counter

import bpy
import numpy as np
from bpy.app.handlers import persistent

from . import following
from .rig import builder
from .solver import manager

#: Guards against the handler re-entering itself via its own scene writes.
_solving = False
#: rig identity (``manager.rig_identity``: a name can change, or pass to another
#: rig) -> the problem we last solved: (tip bone, IK target matrix, elbow
#: signature, held-joint signature). The tip is part of it because it is
#: keyframable: handing the goal from the wrist to the elbow mid-shot changes the
#: chain while the goal matrix stays exactly where it was, and comparing the
#: matrix alone would call that "nothing moved". The swivel and the held joints
#: are part of it for the mirror-image reason -- see :func:`_swivel_signature`
#: and :func:`_held_signature`.
_last_target: dict[int | str, tuple[str, np.ndarray, np.ndarray | None, np.ndarray]] = {}
#: rig identity -> seconds the last solve took.
_last_duration: dict[int | str, float] = {}
#: rig identity -> consecutive live updates skipped for being over budget.
_skipped: dict[int | str, int] = {}
#: Solve at least one update in every _MAX_SKIPS + 1, so a slow rig still
#: tracks (laggily) and its timing is re-measured rather than assumed.
_MAX_SKIPS = 4
#: A quiet interval after the last skipped update, in seconds. A drag can
#: stop without Blender ever sending another depsgraph update.
_DRAG_QUIET = 0.1
#: Rig identity -> earliest retry time. Never hold Blender objects across undo.
_pending: dict[int | str, float] = {}


def _np4(matrix) -> np.ndarray:
    return np.array([[matrix[r][c] for c in range(4)] for r in range(4)])


def _live(rig) -> bool:
    return (
        builder.is_kinema_rig(rig)
        and getattr(rig, "kinema_ik_enabled", False)
        and getattr(rig, "kinema_solver_mode", manager.MODE_PYROKI) != manager.MODE_OFF
    )


def live_rigs(source: bpy.types.Scene | bpy.types.Depsgraph) -> list[bpy.types.Object]:
    """Rigs with live IK switched on in the scene or evaluated render graph."""
    return [obj for obj in source.objects if _live(obj)]


def _budget_seconds() -> float:
    from .prefs import get_prefs

    prefs = get_prefs()
    return (prefs.solve_timeout_ms / 1000.0) if prefs else 0.033


def _over_budget(identity: int | str, budget: float) -> bool:
    """Throttle a rig whose solves are too slow, without latching it off.

    Skipping purely on "the last solve was slow" is a trap: once skipped, the
    measurement never refreshes, so a single slow solve -- a JIT recompile, a
    frame where the machine was busy -- would disable live IK for the rest of
    the session. Instead, drop at most ``_MAX_SKIPS`` updates in a row and then
    solve anyway, which both keeps the viewport responsive and re-measures.
    """
    if _last_duration.get(identity, 0.0) <= budget:
        _skipped[identity] = 0
        return False
    if _skipped.get(identity, 0) >= _MAX_SKIPS:
        _skipped[identity] = 0
        return False
    _skipped[identity] = _skipped.get(identity, 0) + 1
    return True


def _swivel_signature(rig: bpy.types.Object) -> np.ndarray | None:
    """How far the swivel is turned and how hard it pulls, or None if it has none.

    The swivel is a second *input* to the same solve, so it belongs in what
    "has anything changed" means. Turning it leaves the IK target exactly where
    it was, and a comparison that looked only at that would decide nothing had
    moved and skip the solve -- which is precisely how the elbow target it
    replaced came to do nothing after the first solve of a session.

    Its local angle, not its world position. The swivel rides a bone
    constrained to the shoulder-to-wrist line, so its position moves whenever
    the arm does; comparing that would make every solve look like a change and,
    on an arm whose links are offset from that line, keep the handler solving.

    The strength is in here too: it scales the cost, so changing it changes the
    problem as much as turning the ring does.
    """
    name = rig.get(builder.PROP_SWIVEL_BONE)
    bone = rig.pose.bones.get(name) if name else None
    if bone is None:
        return None
    strength = float(getattr(rig, "kinema_elbow_strength", 0.0))
    return np.array([float(bone.rotation_euler[1]), strength])


def _held_signature(rig: bpy.types.Object) -> np.ndarray:
    """Which joints are held by hand, and where they stand.

    Part of the problem for the same reason the elbow is. Dragging a held rail
    moves nothing the IK target reports, so a comparison without this would see
    no change, and the rail would slide away with the arm left behind.

    Only held joints contribute a value. An unheld joint's value is the solver's
    own output, so comparing it would make every solve look like a change and
    the handler would never settle.
    """
    signature = []
    for pose_bone in builder.joint_bones(rig):
        if getattr(pose_bone, "kinema_ik_hold", False):
            prismatic = pose_bone.bone.get(builder.PROP_JOINT_TYPE) == "prismatic"
            value = pose_bone.location[1] if prismatic else pose_bone.rotation_euler[1]
            signature += [1.0, float(value)]
        else:
            signature += [0.0, 0.0]
    return np.array(signature)


def _same_problem(previous, tip: str, target: np.ndarray, elbow, held) -> bool:
    """True if this is the problem we already solved for this rig."""
    if previous is None or previous[0] != tip:
        return False
    if not np.allclose(target, previous[1], atol=1e-7):
        return False
    before = previous[2]
    # Gaining or losing an elbow target changes the problem even when nothing
    # moved, so a None on one side and an array on the other is a difference.
    if (before is None) != (elbow is None):
        return False
    if elbow is not None and not np.allclose(elbow, before, atol=1e-7):
        return False
    return previous[3].shape == held.shape and np.allclose(held, previous[3], atol=1e-7)


def _retry_skipped() -> float | None:
    """Solve the latest goal once the drag stops, even if the viewport is idle."""
    from .ops import deferral, ik

    if not _pending:
        return None
    if _solving or deferral.interface_locked() or ik._playing_or_rendering():
        return _DRAG_QUIET

    now = monotonic()
    for identity, due in list(_pending.items()):
        if due > now:
            continue
        del _pending[identity]
        _skipped.pop(identity, None)
        # An exception escaping this shared timer cancels every remaining retry.
        label = identity
        try:
            rig = manager.find_rig(identity)
            if _live(rig) and rig.users_scene:
                label = rig.name
                with suspended():
                    solve_rig(rig, live=True)
        except Exception:
            logging.getLogger(__name__).exception("Live IK retry failed for rig %r", label)
    if _pending:
        return max(0.0, min(_pending.values()) - monotonic())
    return None


def solve_rig(
    rig: bpy.types.Object, *, force: bool = False, live: bool = False, budget: float | None = None
) -> bool:
    """Solve one rig if its goal changed. Returns True if it wrote anything.

    ``live`` for a viewport update: see ``RigSolver.solve``. Only the depsgraph
    handler passes a budget. A timer retry has already waited its turn.
    """
    identity = manager.rig_identity(rig)
    # This request supersedes a pending one, even if the drag returned to
    # the last solved position or a frame change already caught it up.
    _pending.pop(identity, None)
    ik_bone = rig.get(builder.PROP_IK_BONE)
    if not ik_bone or ik_bone not in rig.pose.bones:
        return False

    target = _np4(rig.pose.bones[ik_bone].matrix)
    tip = manager.tip_bone(rig)
    elbow = _swivel_signature(rig)
    held = _held_signature(rig)
    if not force and _same_problem(_last_target.get(identity), tip, target, elbow, held):
        return False
    if budget is not None and _over_budget(identity, budget):
        _pending[identity] = monotonic() + _DRAG_QUIET
        if not bpy.app.timers.is_registered(_retry_skipped):
            bpy.app.timers.register(_retry_skipped, first_interval=_DRAG_QUIET)
        return False

    solver = manager.get_solver(rig, ik_bone)
    if solver is None:
        return False

    first_solve = solver.solve_count == 0
    started = perf_counter()
    result = solver.solve(
        rig, getattr(rig, "kinema_solver_mode", manager.MODE_PYROKI), live=live
    )
    elapsed = perf_counter() - started

    # The first PyRoki solve for a rig pays JAX's JIT compilation -- on the
    # order of ten seconds, once. Recording that as "the solve time" would
    # convince the budget check that this rig is hopelessly slow and throttle
    # every later update, when in fact warm solves run in ~10 ms.
    if not first_solve:
        _last_duration[identity] = elapsed

    if result is None:
        return False

    if live and getattr(rig, "kinema_auto_configuration", False):
        from .ops import ik as ik_ops

        previous = _last_target.get(identity)
        if previous is not None and not (
            previous[3].shape == held.shape and np.allclose(held, previous[3], atol=1e-7)
        ):
            # A held joint moved: a search that found nothing was for another
            # problem than this one. Holding or letting go resets, as below.
            ik_ops.forget_auto_search(rig)
        if result.converged:
            ik_ops.forget_auto_search(rig)
        elif ik_ops.reconfigure(rig, solver):
            # Solved once more from the configuration found, which reaches the
            # goal: what the panel reports is the solve the arm now stands in.
            solver.solve(rig, getattr(rig, "kinema_solver_mode", manager.MODE_PYROKI), live=live)

    # Record the goal we actually solved for, not the one we may have been
    # asked for a moment ago, so the next update compares against reality.
    _last_target[identity] = (tip, target, elbow, held)
    return True


# Store only stable identities across Blender updates and undo.
_cycles: dict[int | str, str] = {}


def cycle_message(rig):
    return _cycles.get(manager.rig_identity(rig))


def solve_batches(batches, depsgraph, *, budget=None):
    """Refresh after a layer writes, before any follower reads its goal.

    Blender finishes the last layer itself when the callback returns. During
    Bake the last layer is empty: the operator solves the chosen rig itself.
    Call only under the handler guard, since update can run callbacks again.
    """
    render = depsgraph is not None and depsgraph.mode == "RENDER"
    for index, batch in enumerate(batches):
        changed = False
        for rig in batch:
            # Render animation lives on the evaluated copy, not the viewport
            # object. Look it up afresh after every update.
            source = rig.evaluated_get(depsgraph) if render else rig
            live = budget is not None
            if solve_rig(source, force=not live, live=live, budget=budget):
                changed = True
        if changed and index + 1 < len(batches):
            if depsgraph is None:
                bpy.context.view_layer.update()
            else:
                depsgraph.update()


def _solve_scene(scene, depsgraph, *, live=False):
    global _solving
    if _solving:
        return
    render = depsgraph is not None and depsgraph.mode == "RENDER"
    rigs = live_rigs(depsgraph if render else scene)
    if not rigs:
        return
    _solving = True
    try:
        batches, blocked = following.plan(rigs)
        for rig in rigs:
            identity = manager.rig_identity(rig)
            reason = blocked.get(rig.original)
            if reason:
                if _cycles.get(identity) != reason:
                    logging.getLogger(__name__).warning(reason)
                _cycles[identity] = reason
                _pending.pop(identity, None)
                _last_target.pop(identity, None)
            else:
                _cycles.pop(identity, None)
        solve_batches(batches, depsgraph, budget=_budget_seconds() if live else None)
    finally:
        _solving = False


@persistent
def on_depsgraph_update(scene: bpy.types.Scene, depsgraph=None) -> None:
    # A render's frame handler already solved this pose. A second viewport
    # pass would read the unanimated original channels copied back on refresh.
    if depsgraph is None or depsgraph.mode != "RENDER":
        _solve_scene(scene, depsgraph, live=True)


@persistent
def on_frame_change(scene: bpy.types.Scene, depsgraph=None) -> None:
    """Frame changes, including renders, never skip solves on the time budget."""
    _solve_scene(scene, depsgraph)


@persistent
def on_pose_settled(scene: bpy.types.Scene, depsgraph=None) -> None:
    """Record where each rig stands, for the motion-limit check to measure against.

    Registered after the solving handlers in both lists, so on a frame change
    the pose it reads is the one live IK has just solved. Skipped while
    anything is writing the pose -- a solve, a bake -- since a half-written
    pose is not one the rig ever stood in.
    """
    if _solving:
        return
    from .ops import velocity

    velocity.observe(scene)


@persistent
def on_geometry_changed(scene: bpy.types.Scene, depsgraph=None) -> None:
    """Invalidate cached mesh and Action fingerprints after edits."""
    if depsgraph is None:
        return
    from .ops import collision, playback

    collision.note_updates(depsgraph)
    playback.note_updates(depsgraph)


@persistent
def on_scene_moved(*_args) -> None:
    """A frame set: what the panels worked out for the scene may not hold."""
    from .ops import collision

    collision.note_change()


@persistent
def on_undone(*_args) -> None:
    """An undo or a redo: a mesh may be back to a shape it had, or a robot to the
    bones it had, with nothing else to say so."""
    from .ops import collision, playback

    collision.note_undo()
    playback.forget()
    for rig in manager.recheck([obj for obj in bpy.data.objects if builder.is_kinema_rig(obj)]):
        reset(rig)


@persistent
def on_load_post(_dummy=None) -> None:
    """Drop the previous file's state while keeping reusable solver functions."""
    from .ops import (
        collision,
        deferral,
        external_axes,
        optimize,
        playback,
        tcp,
        velocity,
        waypoints,
    )
    from .ui import collision_overlay, panel

    reset()
    from .ops import ik as ik_ops

    ik_ops.forget_auto_search()
    # File-local identities can repeat. Only the functions that take a
    # fresh robot as an argument can be reused across files.
    manager.invalidate(keep_shared=True)
    velocity.forget()
    external_axes.forget()
    tcp.forget()
    deferral.forget()
    optimize.forget()
    playback.forget()
    collision.forget()
    collision_overlay.forget()
    panel.forget()
    # A file saved before motions gets the motions its waypoints made.
    waypoints.convert_all()


@persistent
def on_save_pre(filepath="", *_args) -> None:
    """Keep each rig's description path relative to the file being saved, too."""
    from .rig import description_path

    description_path.before_save(filepath)


@persistent
def on_save_post(*_args) -> None:
    """Back to the open file's own: a Save Copy saved them for the copy, and a save
    that failed for a file that isn't there."""
    from .rig import description_path

    description_path.after_save()


@contextmanager
def suspended():
    """Stop the live handlers solving for the duration of the block.

    Baking needs this and cannot get it by switching ``kinema_ik_enabled`` off:
    that property is animatable too, so a rig with a curve on it has the value
    restored by every ``frame_set`` before the frame-change handler runs, and
    the handler would solve each frame that the bake is about to solve itself.

    Reuses the re-entrancy flag rather than adding a second one, because it
    wants exactly what that flag already means: whatever is happening to the
    scene right now, it is not the handlers' business.

    On the way out, the motion-limit readings shared from before are dropped.
    The block changed poses or curves out of the handlers' sight, and the
    scene can come out of it already evaluated -- a bake ends with a
    ``frame_set`` -- with no update left to tell them.
    """
    global _solving
    previous = _solving
    _solving = True
    try:
        yield
    finally:
        _solving = previous
        from .ops import velocity

        velocity.discard_readings()


def last_solve_ms(rig: bpy.types.Object) -> float | None:
    duration = _last_duration.get(manager.rig_identity(rig))
    return duration * 1000.0 if duration is not None else None


def reset(rig: bpy.types.Object | None = None) -> None:
    """Forget cached targets, ``rig``'s or all, so the next update re-solves."""
    if rig is None:
        _cycles.clear()
        _last_target.clear()
        _last_duration.clear()
        _skipped.clear()
        _pending.clear()
        if bpy.app.timers.is_registered(_retry_skipped):
            bpy.app.timers.unregister(_retry_skipped)
    else:
        identity = manager.rig_identity(rig)
        _pending.pop(identity, None)
        _cycles.pop(identity, None)
        _last_target.pop(identity, None)
        _last_duration.pop(identity, None)
        _skipped.pop(identity, None)
        # A problem changed -- a joint held or let go, the tip moved -- so a search
        # that found nothing was for another one.
        from .ops import ik as ik_ops

        ik_ops.forget_auto_search(rig)


#: Order matters within each list: Blender calls handlers in list order, and
#: on_pose_settled has to read the pose after the solvers have written it.
_HANDLERS = (
    (bpy.app.handlers.depsgraph_update_post, on_depsgraph_update),
    (bpy.app.handlers.frame_change_post, on_frame_change),
    (bpy.app.handlers.load_post, on_load_post),
    (bpy.app.handlers.depsgraph_update_post, on_pose_settled),
    (bpy.app.handlers.frame_change_post, on_pose_settled),
    (bpy.app.handlers.depsgraph_update_post, on_geometry_changed),
    (bpy.app.handlers.frame_change_post, on_scene_moved),
    (bpy.app.handlers.undo_post, on_undone),
    (bpy.app.handlers.redo_post, on_undone),
    (bpy.app.handlers.save_pre, on_save_pre),
    (bpy.app.handlers.save_post, on_save_post),
    (bpy.app.handlers.save_post_fail, on_save_post),
)


def register_handlers() -> None:
    for collection, function in _HANDLERS:
        if function not in collection:
            collection.append(function)


def unregister_handlers() -> None:
    from .ops import playback

    playback.forget()
    for collection, function in _HANDLERS:
        if function in collection:
            collection.remove(function)
    reset()
    manager.invalidate()
