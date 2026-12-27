"""Optimize Motion keeps the job as it was: Revert Optimize and Play Before Optimize (#197).

Optimize Motion replaces the job's keys, and Ctrl+Z brings them back only while
it is the latest step. So before it writes, it keeps a copy of the job's action,
named for the rig, e.g. ``arm6 Job (before Optimize)``, with a fake user so
that saving the file keeps it. Only the latest is kept: the next Optimize
replaces it, and a Generate Motion that isn't refused drops it, since a job
generated again is a new job and the copy isn't its "before". The copy belongs
to the rig object, not its name, so renaming the rig keeps it, and a duplicate
of the rig doesn't share it.

* **Revert Optimize** puts back what Optimize wrote, from the copy: the free
  joints' keys over the job's frames, and the live IK switch's over them and on
  the frame either side, each key as it was, handles and easing included. Every
  other key stays as it is, edited since or not: a gripper's, a held joint's,
  or any key outside those frames. Then it checks the job again, and drops the
  copy. It writes only into the action and slot Optimize wrote into, so not
  into a strip of the user's being tweaked in the NLA editor, even one showing
  the job's action in a slot of its own.
* **Play Before Optimize**, a toggle, plays the copy in place of the optimised
  job, and back. It changes which action plays and nothing else. With the job
  in the rig's active action, the copy becomes the active action, and the one
  it replaced, in the slot it played, comes back when it is turned off; keys
  made by hand meanwhile go into the copy. With the job laid out as NLA strips,
  the copy plays on a track of its own above them, over the frames the job's
  strips cover, with the job's own tracks muted meanwhile, so that a joint the
  copy doesn't key doesn't play the optimised job's curve from underneath.
  Turning it off removes the track and unmutes them. Where nothing keys live IK's
  switch, the switch is set as it was before Optimize while the copy plays, and
  as Optimize left it afterwards.

Every operator that writes or checks the job turns Play Before Optimize off
first, so it always works on the optimised job: Generate, Check and Optimize
Motion, Bake IK to Keyframes and Revert Optimize. Trace Tool and Graph Editor
don't: they show what plays, the job before Optimize while it is on.
"""

from __future__ import annotations

import json

import bpy
from bpy.props import PointerProperty
from bpy.types import Operator

from ..rig import builder
from ..rig.waypoints import WaypointError
from ..ui.panel import active_rig
from . import strips
from .outcome import Outcome, reported

#: On the copy: the rig it is the job of, the object itself, so it survives a rename.
PROP_KEPT = "kinema_kept_job"
#: On the copy: the action Optimize wrote into, the only one Revert writes into.
PROP_FROM = "kinema_kept_from"
#: On the copy: the handle of the slot Optimize wrote into, the only one Revert
#: writes into: a strip can show the same action in another.
PROP_FROM_SLOT = "kinema_kept_from_slot"
#: On the copy: the job's first and last frames, which Optimize wrote.
PROP_FRAMES = "kinema_kept_frames"
#: The last Kinema write, before any hand edits captured in this copy.
PROP_KEYS = "kinema_kept_keys"
#: All animation on the copy when it was made, unless already hand edited.
PROP_SNAPSHOT = "kinema_kept_snapshot"
PROP_SETTINGS = "kinema_kept_settings"
PROP_OPTIMIZED = "kinema_kept_optimized_keys"
#: On the copy: the channels Optimize keyed, ``"<data path>|<index>"`` a line.
PROP_CHANNELS = "kinema_kept_channels"
#: On the copy: live IK's switch as it was set, for a rig whose switch nothing keys.
PROP_IK = "kinema_kept_ik_enabled"
#: On the copy: the handle of its slot showing the job.
PROP_SLOT = "kinema_kept_slot"
#: On the copy, while it is the active action in place of another: that one, and
#: the handle of the slot it played.
PROP_OVER = "kinema_kept_over"
PROP_OVER_SLOT = "kinema_kept_over_slot"
#: On the copy, while it plays with live IK's switch set as it was before: the
#: switch as Optimize left it, to set back.
PROP_IK_OVER = "kinema_kept_ik_over"
#: Keep unmuted positions readable by older versions. Use strip identity
#: for restoration here, since the user can reorder or remove tracks.
PROP_MUTED = "kinema_kept_muted"
PROP_MUTED_STRIPS = "kinema_kept_muted_strips"
#: The track the copy plays on, over a job laid out as strips.
TRACK = "Kinema Before Optimize"
#: How near a key must be to a boundary frame to be the one Optimize keyed there.
NEAR = 1e-4


def kept(rig):
    """The copy of ``rig``'s job as it was before the last Optimize, or None."""
    copy = getattr(rig, "kinema_before_optimize", None)
    return copy if copy is not None and copy.get(PROP_KEPT) == rig else None


def keep(rig, first: int, last: int, channels) -> None:
    """Keep the active action, the job about to be optimised, in place of the last
    copy. Called by Optimize Motion with the job active, before it writes
    ``channels`` -- ``(data path, index)`` -- over ``first``-``last``."""
    from . import takes
    from . import waypoints as wp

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
    copy[PROP_KEPT] = rig
    copy[PROP_FROM] = action
    copy[PROP_FRAMES] = (int(first), int(last))
    copy[PROP_KEYS] = rig.kinema_generated_keys
    if wp.PROP_SWITCHES in rig:
        copy[wp.PROP_SWITCHES] = dict(rig[wp.PROP_SWITCHES])
    # Compare in the original strip's time while it is still active.
    # An edit made before Optimize must survive as a reason to warn too.
    clean = wp.written_keys(rig, *rig.kinema_generated_range) == rig.kinema_generated_keys
    copy[PROP_SNAPSHOT] = _snapshot(copy) if clean else "edited"
    copy[PROP_CHANNELS] = "\n".join(f"{path}|{index}" for path, index in channels)
    copy[PROP_IK] = bool(rig.kinema_ik_enabled)
    copy[PROP_SETTINGS] = json.dumps(takes.capture(rig, action))
    # The copy's own slot, by handle: its identifier changes if it is renamed.
    written = getattr(anim, "action_slot", None)
    if written is not None:
        copy[PROP_FROM_SLOT] = written.handle
    same = strips._same_slot(copy, written)
    if same is not None:
        copy[PROP_SLOT] = same.handle
    rig.kinema_before_optimize = copy


def drop(rig) -> None:
    """End the comparison, retaining any edits or additional Action users."""
    copy = kept(rig)
    if copy is None:
        return
    play_optimized(rig)
    rig.kinema_before_optimize = None
    changed = copy_changed(copy)
    if changed or copy.users > int(copy.use_fake_user):
        # Promote this very Action so another Generate or Optimize cannot
        # erase the only copy of a hand edit.
        from . import takes

        if changed:
            take = takes.retain(
                rig, "Before Optimize", copy, _slot(copy, copy.get(PROP_SLOT)),
                settings=json.loads(copy.get(PROP_SETTINGS, "null")),
            )
            take.ik = bool(copy.get(PROP_IK, take.ik))
            copy.name = f"{rig.name} Hand edits (before Optimize)"
        copy.use_fake_user = False
        for key in list(copy.keys()):
            if key.startswith("kinema_kept_"):
                del copy[key]
    else:
        bpy.data.actions.remove(copy)


def _slot(action, handle):
    """``action``'s slot with ``handle``, or None."""
    if handle is None or not getattr(action, "slots", None):
        return None
    return next((s for s in action.slots if s.handle == handle), None)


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


def _keys_switch(action, slot) -> bool:
    """Whether ``action`` keys live IK's switch, in ``slot``'s curves."""
    return any(
        curve.data_path == builder.PROP_IK_ENABLED and not curve.mute
        for curve in _curves(action, slot) or ()
    )


def play_before(rig) -> Outcome:
    """Play the copy in place of the optimised job."""
    from . import takes

    if not rig.is_editable:
        return Outcome(False, "ERROR", "Make the robot local to switch playback")
    if takes.editing(rig):
        return Outcome(False, "WARNING", takes.RETURN)
    copy, anim = kept(rig), rig.animation_data
    if copy is None or anim is None:
        return Outcome(False, "ERROR", "There's no job kept from before Optimize to play")
    if playing_before(rig):
        return Outcome(False, "INFO", "The job before Optimize is already playing")
    # What an earlier playing, taken off by hand, left changed: set back first,
    # refused or not, or this one would record it as how things were.
    play_optimized(rig)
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
    slot = _slot(copy, copy.get(PROP_SLOT))
    if strips.laid_out(rig):
        # A track plays only with the NLA on, and alone if soloed, as Bake finds.
        if not anim.use_nla:
            return Outcome(
                False, "WARNING",
                "The robot's NLA is off, so a track can't play the job before Optimize: "
                "turn it on",
            )
        if any(track.is_solo for track in anim.nla_tracks):
            return Outcome(
                False, "WARNING",
                "An NLA track of the robot's is soloed, so the job before Optimize can't "
                "play over it: un-solo it",
            )
        track = anim.nla_tracks.new()
        track.name = TRACK
        # Over all the job's strips cover: a curve plays on past its keys.
        low, high = strips._reach(copy)
        strip = strips._new_strip(track, TRACK, low, high, copy, slot)
        strip.extrapolation = "HOLD"
        # Alone: a channel the copy doesn't key mustn't play the optimised job's.
        jobs = strips._job_tracks(rig)
        copy[PROP_MUTED] = ",".join(str(i) for i, job in enumerate(jobs) if not job.mute)
        copy[PROP_MUTED_STRIPS] = json.dumps(strips.mute_tracks(jobs, copy))
    else:
        copy[PROP_OVER] = anim.action
        playing = getattr(anim, "action_slot", None)
        if playing is not None:
            copy[PROP_OVER_SLOT] = playing.handle
        anim.action = copy
        if slot is not None and getattr(anim, "action_slot", None) != slot:
            anim.action_slot = slot
    if not _keys_switch(copy, slot):
        # Nothing in the copy keys the switch: set as it was before Optimize.
        copy[PROP_IK_OVER] = bool(rig.kinema_ik_enabled)
        rig.kinema_ik_enabled = bool(copy.get(PROP_IK, True))
    return Outcome(True, "INFO", f"Playing '{copy.name}' in place of the optimized job")


def _relink(anim) -> None:
    """Have Blender work out again what the rig's animation depends on.

    A rig played with every track muted isn't animated as far as Blender knows,
    and unmuting a track from Python, or tagging the rig, doesn't change that:
    it plays one pose on every frame. A change to the NLA's tracks does, so one
    is added and removed, the active track kept.
    """
    active = anim.nla_tracks.active
    anim.nla_tracks.remove(anim.nla_tracks.new())
    if active is not None:
        anim.nla_tracks.active = active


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
        anim.action = over
        same = _slot(over, copy.get(PROP_OVER_SLOT))
        if same is not None and getattr(anim, "action_slot", None) != same:
            anim.action_slot = same
        was = True
    # What it changed besides, set back even where the copy was taken off by hand.
    if PROP_IK_OVER in copy:
        rig.kinema_ik_enabled = bool(copy[PROP_IK_OVER])
    if PROP_MUTED in copy:
        jobs = strips._job_tracks(rig)
        saved = copy.get(PROP_MUTED_STRIPS, copy[PROP_MUTED])
        if saved.startswith("{"):
            strips.restore_tracks(jobs, json.loads(saved), copy)
        else:
            # Original comparisons stored the positions of unmuted tracks.
            for place in (int(text) for text in saved.split(",") if text):
                if place < len(jobs):
                    jobs[place].mute = False
        if track is None:
            # Its track taken off by hand, and the rig played since, with every
            # track of the job muted: see _relink.
            _relink(anim)
    for prop in (PROP_OVER, PROP_OVER_SLOT, PROP_IK_OVER, PROP_MUTED, PROP_MUTED_STRIPS):
        if prop in copy:
            del copy[prop]
    return was


def _channels(copy) -> list[tuple[str, int]]:
    text = copy.get(PROP_CHANNELS, "")
    return [
        (path, int(index))
        for path, index in (line.rsplit("|", 1) for line in text.splitlines() if line)
    ]


def _copy_key(added, point) -> None:
    """Make the new key ``added`` as ``point`` is: its frame, value, handles,
    interpolation and easing, with what a Back or Elastic easing is shaped by."""
    added.co = point.co
    added.interpolation = point.interpolation
    added.easing = point.easing
    added.back = point.back
    added.amplitude, added.period = point.amplitude, point.period
    added.handle_left_type, added.handle_right_type = (
        point.handle_left_type, point.handle_right_type
    )
    added.handle_left, added.handle_right = point.handle_left, point.handle_right
    added.type = point.type


def _owned(frame: float, first: int, last: int, edges) -> bool:
    """Whether a key at ``frame`` is one Optimize wrote: from ``first`` to ``last``
    exactly, as it clears them, or on one of ``edges``, where it keys."""
    return first <= frame <= last or any(abs(frame - edge) < NEAR for edge in edges)


def _put_back(destinations, source, path: str, index: int, first, last, edges=()) -> None:
    """``path[index]``'s keys that Optimize wrote, in ``destinations``, as ``source``
    has them there (see :func:`_owned`); every other key as it is."""
    curve = destinations.find(path, index=index)
    if curve is not None:
        for point in reversed(list(curve.keyframe_points)):
            if _owned(point.co[0], first, last, edges):
                curve.keyframe_points.remove(point)
    points = [] if source is None else [
        p for p in source.keyframe_points if _owned(p.co[0], first, last, edges)
    ]
    if points and curve is None:
        group = source.group.name if source.group is not None else ""
        curve = destinations.new(path, index=index, group_name=group)
    if points:
        # Added, not inserted: inserting reshapes the keys either side to keep the
        # curve's shape, free handles and all.
        start = len(curve.keyframe_points)
        curve.keyframe_points.add(len(points))
        for added, point in zip(list(curve.keyframe_points)[start:], points, strict=True):
            _copy_key(added, point)
    if curve is None:
        return
    if not len(curve.keyframe_points):
        # Optimize made it: nothing keyed it before.
        destinations.remove(curve)
        return
    curve.update()


def _curves(action, slot):
    """``action``'s curves for ``slot``, one collection; None for a slotted action
    without it."""
    if getattr(action, "slots", None) and getattr(action, "layers", None) is not None:
        if slot is None or not action.layers:
            return None
        return action.layers[0].strips[0].channelbag(slot, ensure=True).fcurves
    return action.fcurves


def _snapshot(copy):
    """Generate removes the entire Action. Cover every slot in action time."""
    from . import waypoints as wp
    from .ik import _iter_fcurve_containers

    return "|".join(
        wp._key_signature([curves]) for curves in _iter_fcurve_containers(copy)
    )


def copy_changed(copy):
    """Also warn for older copies with no known baseline."""
    return copy.get(PROP_SNAPSHOT) != _snapshot(copy)


def kept_containers(copy):
    """The kept slot, without creating any channel bags on a read."""
    return strips._curves(copy, _slot(copy, copy.get(PROP_SLOT)))


def write_containers(rig):
    """What play_optimized and strips.editing will write, without switching."""
    anim = rig.animation_data
    if anim is None:
        return
    action, slot = anim.action, getattr(anim, "action_slot", None)
    if action is not None and action == kept(rig):
        copy = action
        action = copy.get(PROP_OVER)
        slot = _slot(action, copy.get(PROP_OVER_SLOT))
    if action is not None:
        yield from strips._curves(action, slot)
    job = rig.kinema_job_action
    if job is not None and not anim.use_tweak_mode and (
        job != action or slot != strips._slot(rig)
    ):
        yield from strips._curves(job, strips._slot(rig))


def _target(rig):
    """The action and slot Revert would write into: what :func:`strips.editing`
    makes active. The slot is None where editing picks it, the job's own."""
    anim = rig.animation_data
    if anim is not None and anim.use_tweak_mode and not strips.tweaking(rig):
        return anim.action, getattr(anim, "action_slot", None)
    return strips.job_action(rig), strips._slot(rig)


def _wrote_into(copy, action, slot) -> bool:
    """Whether ``action``, in ``slot``, is where the Optimize ``copy`` was kept
    from wrote. A slot of None isn't known yet, so doesn't count against it."""
    if action is None or action != copy.get(PROP_FROM):
        return False
    if slot is None:
        return True
    handle = copy.get(PROP_FROM_SLOT)
    if handle is not None:
        return slot.handle == handle
    # A copy kept before the slot written into was recorded: its own slot is a
    # copy of that one, identifier and all. Without it, no slot is known to be.
    own = _slot(copy, copy.get(PROP_SLOT))
    return own is not None and slot.identifier == own.identifier


def revert(context, rig) -> Outcome:
    """Put back what the last Optimize wrote, from the kept copy, and check the job:
    what Revert Optimize does."""
    from .. import handlers
    from . import takes
    from . import waypoints as wp
    from .ik import ik_switch_is_animated

    if not rig.is_editable:
        return Outcome(False, "ERROR", "Make the robot local to revert optimization")
    if takes.editing(rig):
        return Outcome(False, "WARNING", takes.RETURN)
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
    written = copy.get(PROP_FROM)
    if not _wrote_into(copy, *_target(rig)):
        return Outcome(
            False, "WARNING",
            f"Optimize wrote into '{written.name if written else 'an action now gone'}', "
            "and that isn't what's being edited: Done Editing Keys in the NLA editor, or "
            "make it the robot's action again, then revert",
        )
    first, last = (int(frame) for frame in copy[PROP_FRAMES])
    source = _curves(copy, _slot(copy, copy.get(PROP_SLOT)))
    unplanned = ""
    try:
        plan = wp.job_plan(rig).spans
    except WaypointError as exc:  # a job that no longer plans is still reverted
        plan, unplanned = None, str(exc)
    original = context.scene.frame_current
    with handlers.suspended(), strips.editing(rig, context):
        anim = rig.animation_data
        slot = getattr(anim, "action_slot", None)
        destinations = _curves(anim.action, slot)
        # What editing made active, slot and all: a slot of None is a legacy action.
        if (
            not _wrote_into(copy, anim.action, slot)
            or (slot is None and copy.get(PROP_FROM_SLOT) is not None)
            or destinations is None or source is None
        ):
            return Outcome(False, "ERROR", "The job's keys can't be matched with those kept")
        if copy.get(PROP_OPTIMIZED) != _snapshot(anim.action):
            takes.snapshot(rig, "Before Revert", active=True)
        for path, index in _channels(copy):
            _put_back(destinations, source.find(path, index=index), path, index, first, last)
        # Optimize keys the switch over the job, and on the frame either side.
        switch = builder.PROP_IK_ENABLED
        _put_back(
            destinations, source.find(switch), switch, 0, first, last, (first - 1, last + 1)
        )
        if not ik_switch_is_animated(rig):
            # Nothing keys the switch: as it was set.
            rig.kinema_ik_enabled = bool(copy.get(PROP_IK, True))
        muted = strips.lay_out(rig, plan) if plan else 0
    context.scene.frame_set(original)
    rig.kinema_optimized_job = ""
    rig.kinema_generated_keys = copy.get(PROP_KEYS, "")
    if wp.PROP_SWITCHES in copy:
        rig[wp.PROP_SWITCHES] = dict(copy[wp.PROP_SWITCHES])
    elif wp.PROP_SWITCHES in rig:
        del rig[wp.PROP_SWITCHES]
    drop(rig)

    message = f"Reverted Optimize Motion over frames {first}-{last}"
    if plan:
        checks, _, solved = wp.measure_job(context, rig, plan)
        flagged = wp.store_check(rig, checks, solved)
        if checks is None:
            message += "; not checked: this rig has no tool bone to measure the job by"
        elif flagged:
            message += f"; {flagged} flagged in the Motion Check"
        else:
            message += "; within every limit"
    else:
        # What the Motion Check showed was about the optimized job.
        wp.store_check(rig, None, ())
        message += f"; not checked: {unplanned or 'the job has no motions'}"
    if muted:
        message += f". {strips.muted_text(muted)}"
    return Outcome(True, "INFO" if plan else "WARNING", message)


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
