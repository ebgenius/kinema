"""Optimize Motion keeps the job as it was: Revert Optimize and Play Before Optimize (#197).

Optimize Motion replaces the job's keys, and Ctrl+Z brings them back only while
it is the latest step. So before it writes, it keeps a copy of the job's action,
named for the rig, e.g. ``arm6 Job (before Optimize)``, with a fake user so
that saving the file keeps it. Only the latest is kept: the next Optimize
replaces it, and Generate Motion drops it, since a job generated again is a new
job and the copy isn't its "before".

* **Revert Optimize** puts back what Optimize wrote, from the copy: the free
  joints' keys over the job's frames, and the live IK switch's over them and a
  frame either side. Every other key stays as it is, edited since or not: a
  gripper's, a held joint's, or any key outside the job. Then it checks the job
  again, and drops the copy.
* **Play Before Optimize**, a toggle, plays the copy in place of the optimised
  job, and back. It changes which action plays and nothing else. With the job
  in the rig's active action, the copy becomes the active action, and the one
  it replaced comes back when it is turned off; keys made by hand meanwhile go
  into the copy. With the job laid out as NLA strips, the copy plays on a
  track of its own above them, which turning it off removes.

Every operator that writes or checks the job turns Play Before Optimize off
first, so it always works on the optimised job: Generate, Check and Optimize
Motion, Bake IK to Keyframes and Revert Optimize. Trace Tool and Graph Editor
don't: they show what plays, the job before Optimize while it is on.
"""

from __future__ import annotations

import bpy
from bpy.props import PointerProperty
from bpy.types import Operator

from ..rig import builder
from ..ui.panel import active_rig
from . import strips
from .outcome import Outcome, reported

#: On the copy: the rig it is the job of, by name.
PROP_KEPT = "kinema_kept_job"
#: On the copy: the job's first and last frames, which Optimize wrote.
PROP_FRAMES = "kinema_kept_frames"
#: On the copy: the channels Optimize keyed, ``"<data path>|<index>"`` a line.
PROP_CHANNELS = "kinema_kept_channels"
#: On the copy: live IK's switch as it was set, for a rig whose switch nothing keys.
PROP_IK = "kinema_kept_ik_enabled"
#: On the copy: the slot of the job's it shows, by identifier.
PROP_SLOT = "kinema_kept_slot"
#: On the copy, while it is the active action in place of another: that one.
PROP_OVER = "kinema_kept_over"
#: The track the copy plays on, over a job laid out as strips.
TRACK = "Kinema Before Optimize"


def kept(rig):
    """The copy of ``rig``'s job as it was before the last Optimize, or None."""
    copy = getattr(rig, "kinema_before_optimize", None)
    return copy if copy is not None and copy.get(PROP_KEPT) == rig.name else None


def keep(rig, first: int, last: int, channels) -> None:
    """Keep the active action, the job about to be optimised, in place of the last
    copy. Called by Optimize Motion with the job active, before it writes
    ``channels`` -- ``(data path, index)`` -- over ``first``-``last``."""
    drop(rig)
    anim = rig.animation_data
    action = anim.action if anim is not None else None
    if action is None:
        return
    copy = action.copy()
    copy.name = f"{rig.name} Job (before Optimize)"
    copy.use_fake_user = True
    # Not the job, nor a bake: only the job's own action is marked as one.
    for mark in (strips.PROP_JOB, strips.PROP_BAKED):
        if mark in copy:
            del copy[mark]
    copy[PROP_KEPT] = rig.name
    copy[PROP_FRAMES] = (int(first), int(last))
    copy[PROP_CHANNELS] = "\n".join(f"{path}|{index}" for path, index in channels)
    copy[PROP_IK] = bool(rig.kinema_ik_enabled)
    slot = getattr(anim, "action_slot", None)
    if slot is not None:
        copy[PROP_SLOT] = slot.identifier
    rig.kinema_before_optimize = copy


def drop(rig) -> None:
    """Remove the kept copy, if there is one: turned off first, if it plays."""
    copy = kept(rig)
    if copy is None:
        return
    play_optimized(rig)
    rig.kinema_before_optimize = None
    bpy.data.actions.remove(copy)


def _slot_of(copy):
    """The copy's slot showing the job, or None for an action without slots."""
    identifier = copy.get(PROP_SLOT)
    slots = getattr(copy, "slots", None)
    if identifier is None or not slots:
        return None
    return next((s for s in slots if s.identifier == identifier), None)


def _track(rig):
    """The track playing the copy over the job's strips, or None."""
    copy, anim = kept(rig), rig.animation_data
    if copy is None or anim is None:
        return None
    return next(
        (t for t in anim.nla_tracks if len(t.strips) and all(s.action == copy for s in t.strips)),
        None,
    )


def playing_before(rig) -> bool:
    """Whether Play Before Optimize is on: the copy plays in place of the job."""
    copy, anim = kept(rig), rig.animation_data
    if copy is None or anim is None:
        return False
    return anim.action == copy or _track(rig) is not None


def play_before(rig) -> Outcome:
    """Play the copy in place of the optimised job."""
    copy, anim = kept(rig), rig.animation_data
    if copy is None or anim is None:
        return Outcome(False, "ERROR", "There's no job kept from before Optimize to play")
    if playing_before(rig):
        return Outcome(False, "INFO", "The job before Optimize is already playing")
    if anim.use_tweak_mode:
        return Outcome(
            False, "WARNING",
            "A strip is being tweaked in the NLA editor: Done Editing Keys first",
        )
    if strips.out_of_step(rig):
        return Outcome(
            False, "WARNING",
            "A strip of the job was moved or scaled in the NLA editor, so the job no "
            "longer plays at the frames it was optimized at: Generate Motion to lay it out",
        )
    slot = _slot_of(copy)
    if strips.laid_out(rig):
        track = anim.nla_tracks.new()
        track.name = TRACK
        low, high = (float(frame) for frame in copy.frame_range)
        strip = strips._new_strip(track, TRACK, low, high, copy, slot)
        # Out to either end, as the job's own strips are.
        strip.extrapolation = "HOLD"
    else:
        copy[PROP_OVER] = anim.action
        anim.action = copy
        if slot is not None and getattr(anim, "action_slot", None) != slot:
            anim.action_slot = slot
    return Outcome(True, "INFO", f"Playing '{copy.name}' in place of the optimized job")


def play_optimized(rig) -> bool:
    """Turn Play Before Optimize off, back to the optimised job. Returns whether it
    was on. Every operator that writes or checks the job calls this first."""
    copy, anim = kept(rig), rig.animation_data
    if copy is None or anim is None:
        return False
    was = False
    track = _track(rig)
    if track is not None:
        anim.nla_tracks.remove(track)
        was = True
    if anim.action == copy:
        over = copy.get(PROP_OVER)
        slot = copy.get(PROP_SLOT)
        anim.action = over
        if over is not None and slot is not None and getattr(over, "slots", None):
            same = next((s for s in over.slots if s.identifier == slot), None)
            if same is not None and getattr(anim, "action_slot", None) != same:
                anim.action_slot = same
        was = True
    if PROP_OVER in copy:
        del copy[PROP_OVER]
    return was


def _channels(copy) -> list[tuple[str, int]]:
    text = copy.get(PROP_CHANNELS, "")
    return [
        (path, int(index))
        for path, index in (line.rsplit("|", 1) for line in text.splitlines() if line)
    ]


def _copy_key(curve, point) -> None:
    """Key ``curve`` as ``point`` is keyed: its value, handles and interpolation."""
    added = curve.keyframe_points.insert(point.co[0], point.co[1], options={"FAST"})
    added.interpolation = point.interpolation
    added.easing = point.easing
    added.handle_left_type, added.handle_right_type = (
        point.handle_left_type, point.handle_right_type
    )
    added.handle_left, added.handle_right = point.handle_left, point.handle_right
    added.type = point.type


def _put_back(destinations, source, path: str, index: int, low: float, high: float) -> None:
    """``path[index]``'s keys from ``low`` to ``high`` in ``destinations`` as
    ``source`` has them there; outside that, as it is."""
    curve = destinations.find(path, index=index)
    if curve is not None:
        for point in reversed(list(curve.keyframe_points)):
            if low - 1e-4 <= point.co[0] <= high + 1e-4:
                curve.keyframe_points.remove(point)
    points = [] if source is None else [
        p for p in source.keyframe_points if low - 1e-4 <= p.co[0] <= high + 1e-4
    ]
    if points and curve is None:
        group = source.group.name if source.group is not None else ""
        curve = destinations.new(path, index=index, group_name=group)
    for point in points:
        _copy_key(curve, point)
    if curve is None:
        return
    if not len(curve.keyframe_points):
        # Optimize made it: nothing keyed it before.
        destinations.remove(curve)
        return
    curve.update()


def _containers(action, slot_identifier):
    """``action``'s curves for the slot named ``slot_identifier``: one collection,
    or None for a slotted action without that slot."""
    if getattr(action, "layers", None) is not None and getattr(action, "slots", None):
        slot = next((s for s in action.slots if s.identifier == slot_identifier), None)
        if slot is None or not action.layers:
            return None
        return action.layers[0].strips[0].channelbag(slot, ensure=True).fcurves
    return action.fcurves


def revert(context, rig) -> Outcome:
    """Put back what the last Optimize wrote, from the kept copy, and check the job:
    what Revert Optimize does."""
    from .. import handlers
    from . import waypoints as wp

    copy = kept(rig)
    if copy is None:
        return Outcome(False, "ERROR", "There's no job kept from before Optimize to revert to")
    play_optimized(rig)
    if strips.out_of_step(rig):
        return Outcome(
            False, "WARNING",
            "A strip of the job was moved or scaled in the NLA editor since: Generate "
            "Motion to lay the job out, which drops what Optimize kept",
        )
    first, last = (int(frame) for frame in copy[PROP_FRAMES])
    identifier = copy.get(PROP_SLOT)
    source = _containers(copy, identifier)
    try:
        plan = wp.job_plan(rig).spans
    except Exception:  # noqa: BLE001 - a job that no longer plans is still reverted
        plan = None
    original = context.scene.frame_current
    with handlers.suspended(), strips.editing(rig, context):
        anim = rig.animation_data
        job = anim.action
        if job is None:
            return Outcome(False, "ERROR", "The rig has no job to revert")
        slot = getattr(anim, "action_slot", None)
        destinations = _containers(job, slot.identifier if slot is not None else identifier)
        if destinations is None or source is None:
            return Outcome(False, "ERROR", "The job's keys can't be matched with those kept")
        for path, index in _channels(copy):
            _put_back(
                destinations, source.find(path, index=index), path, index, first, last
            )
        switch = builder.PROP_IK_ENABLED
        _put_back(destinations, source.find(switch), switch, 0, first - 1, last + 1)
        if destinations.find(switch) is None:
            # Nothing keys the switch: as it was set.
            rig.kinema_ik_enabled = bool(copy.get(PROP_IK, True))
        muted = strips.lay_out(rig, plan) if plan else 0
    context.scene.frame_set(original)
    rig.kinema_optimized_job = ""
    drop(rig)

    message = f"Reverted Optimize Motion over frames {first}-{last}"
    if plan:
        checks = wp.check_job(context, rig, plan)
        flagged = wp.store_check(rig, checks)
        message += f"; {flagged} flagged in the Motion Check" if flagged else "; within every limit"
    if muted:
        message += f". {strips.muted_text(muted)}"
    return Outcome(True, "INFO", message)


class KINEMA_OT_revert_optimize(Operator):
    bl_idname = "kinema.revert_optimize"
    bl_label = "Revert Optimize"
    bl_description = (
        "Put back the joints' keys the last Optimize Motion replaced, as they were "
        "before it, and check the job. Every other key stays as it is"
    )
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        from .optimize import optimizing

        rig = active_rig(context)
        return rig is not None and kept(rig) is not None and not optimizing(rig)

    def execute(self, context: bpy.types.Context) -> set[str]:
        return reported(self, revert(context, active_rig(context)))


class KINEMA_OT_play_before_optimize(Operator):
    bl_idname = "kinema.play_before_optimize"
    bl_label = "Play Before Optimize"
    bl_description = (
        "Play the job as it was before the last Optimize Motion in place of the "
        "optimized one, or back. Changes which keys play, and nothing else"
    )
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        from .optimize import optimizing

        rig = active_rig(context)
        return rig is not None and kept(rig) is not None and not optimizing(rig)

    def execute(self, context: bpy.types.Context) -> set[str]:
        rig = active_rig(context)
        if playing_before(rig):
            play_optimized(rig)
            self.report({"INFO"}, "Playing the optimized job")
            return {"FINISHED"}
        return reported(self, play_before(rig))


def draw(layout, rig) -> None:
    """Revert Optimize and Play Before Optimize, where a job is kept."""
    if kept(rig) is None:
        return
    row = layout.row(align=True)
    on = playing_before(rig)
    row.operator(
        "kinema.play_before_optimize", text="Play Before Optimize", icon="LOOP_BACK", depress=on
    )
    row.operator("kinema.revert_optimize", text="Revert Optimize", icon="RECOVER_LAST")


def register_props() -> None:
    bpy.types.Object.kinema_before_optimize = PointerProperty(
        type=bpy.types.Action,
        name="Before Optimize",
        description="The job as it was before the last Optimize Motion, kept to revert to",
    )


def unregister_props() -> None:
    del bpy.types.Object.kinema_before_optimize


classes = (KINEMA_OT_revert_optimize, KINEMA_OT_play_before_optimize)
