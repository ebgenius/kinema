"""Named, persistent hand takes alongside the working job and Before Optimize.

Only the working job owns strips, plan fingerprints and solver state. A take
is an Action and a slot, plus the static pose for channels without curves.
Keep references on the object so Blender saves and remaps them with the rig.
"""

from __future__ import annotations

import json
from contextlib import contextmanager

import bpy
from bpy.props import (
    BoolProperty,
    CollectionProperty,
    FloatProperty,
    IntProperty,
    PointerProperty,
    StringProperty,
)
from bpy.types import PropertyGroup
from mathutils import Matrix

from .. import handlers
from ..rig import builder
from ..ui.panel import active_rig
from . import before_optimize, playback, pose, strips

RETURN = "Choose Return to Job in Motions first"


class KinemaTake(PropertyGroup):
    action: PointerProperty(type=bpy.types.Action)
    slot: IntProperty(default=-1)
    ik: BoolProperty(options=set())
    joints: StringProperty()
    target: StringProperty()
    blend: StringProperty(default="REPLACE")
    influence: FloatProperty(default=1.0, options=set())
    extrapolation: StringProperty(default="HOLD")


class KinemaTakes(PropertyGroup):
    items_saved: CollectionProperty(type=KinemaTake)
    current: IntProperty(default=-1, options=set())
    previous: PointerProperty(type=KinemaTake)
    muted: StringProperty()
    working: PointerProperty(type=bpy.types.Action)
    working_slot: IntProperty(default=-1)


def editing(rig):
    return rig.kinema_takes.current >= 0


def _target(rig):
    return rig.pose.bones.get(rig.get(builder.PROP_IK_BONE, ""))


def capture(rig, action):
    """Read the source before copying it, changing the pose or clearing the Action."""
    target = _target(rig)
    names = (b.name for b in builder.joint_bones(rig))
    values = dict(zip(names, pose.joint_values(rig), strict=True))
    settings = dict(
        ik=rig.kinema_ik_enabled,
        joints=json.dumps(values),
        target=json.dumps([list(row) for row in target.matrix_basis]) if target else "",
    )
    anim = rig.animation_data
    # A strip job temporarily made active for writing doesn't play through
    # the dormant Action settings. Its copy should play at full strength.
    if anim and anim.action == action and not (
        strips.active_is_job(rig) and strips.laid_out(rig)
    ):
        settings.update(
            blend=anim.action_blend_type,
            influence=anim.action_influence,
            extrapolation=anim.action_extrapolation,
        )
    return settings


def _remember(take, rig, action, slot, settings=None):
    take.action = action
    take.slot = slot.handle if slot else -1
    for prop, value in (settings or capture(rig, action)).items():
        setattr(take, prop, value)


def retain(rig, label, action, slot, *, settings=None):
    take = rig.kinema_takes.items_saved.add()
    take.name = label
    _remember(take, rig, action, slot, settings)
    return take


def _clone(action, slot, label):
    copy = action.copy()
    copy.name = f"{action.name} ({label})"
    copy.use_fake_user = False
    for mark in (strips.PROP_JOB, strips.PROP_BAKED):
        if mark in copy:
            del copy[mark]
    return copy, strips._same_slot(copy, slot)


def snapshot(rig, label, *, active=False):
    """Copy the write destination. Bake and Revert already made it active."""
    anim = rig.animation_data
    if anim is None:
        return
    if active or not rig.kinema_job_action or (anim.use_tweak_mode and not strips.tweaking(rig)):
        action, slot = anim.action, anim.action_slot
    else:
        action, slot = rig.kinema_job_action, strips._slot(rig)
    if action is None:
        return
    retain(rig, label, *_clone(action, slot, label), settings=capture(rig, action))


def record_job(rig):
    """Recognize the working Action even if the user later assigns another one."""
    state = rig.kinema_takes
    anim = rig.animation_data
    state.working = anim.action if not anim.use_tweak_mode else None
    state.working_slot = getattr(anim.action_slot, "handle", -1)


def before_generate(rig, plan):
    from . import waypoints as wp

    anim = rig.animation_data
    if anim is None:
        return
    action, slot = anim.action, anim.action_slot
    state = rig.kinema_takes
    same = action == state.working and getattr(slot, "handle", -1) == state.working_slot
    if (action and not state.is_property_set("working_slot") and state.working is None
            and rig.kinema_generated_job and rig.kinema_generated_keys
            and not rig.kinema_job_action and not anim.use_tweak_mode
            and action.is_editable and action.users - int(action.use_fake_user) == 1):
        # Older files have no working pointer. Recognize only an unchanged,
        # unshared result. A different or edited Action gets the safe copy.
        same = wp.written_keys(rig, *rig.kinema_generated_range) == rig.kinema_generated_keys
    if action and not anim.use_tweak_mode and not rig.kinema_job_action and not same:
        # Keep the original in place for every other user. Start with a
        # copy so unrelated channels and keys outside the job still play.
        retain(rig, "Authored", action, slot)
        strips._activate(rig, *_clone(action, slot, "Job"))
    elif wp.replacement_range(rig, plan):
        snapshot(rig, "Before Generate")


def keep_overlay(rig):
    """Preserve an active hand Action from older files before strips merge it."""
    anim = rig.animation_data
    if (rig.kinema_job_action and anim and not anim.use_tweak_mode and anim.action
            and not strips.active_is_job(rig)):
        retain(rig, "Authored", anim.action, anim.action_slot)


def _tracks(rig):
    return strips._job_tracks(rig) + strips._baked_tracks(rig)


def _switch(context, rig, index):
    state = rig.kinema_takes
    anim = rig.animation_data_create()
    if editing(rig) and not _mismatch(rig):
        _remember(state.items_saved[state.current], rig, anim.action, anim.action_slot)
    elif not editing(rig):
        _remember(state.previous, rig, anim.action, anim.action_slot)
        tracks = _tracks(rig)
        state.muted = json.dumps(strips.mute_tracks(tracks))
    if index < 0:
        take = state.previous
        prior = json.loads(state.muted or "[]")
        if isinstance(prior, dict):
            strips.restore_tracks(_tracks(rig), prior)
        else:
            # Earlier files recorded flags or [name, mute] pairs in order.
            for track, flag in zip(_tracks(rig), prior, strict=False):
                track.mute = flag[1] if isinstance(flag, list) else flag
        state.muted = ""
    else:
        take = state.items_saved[index]
    state.current = index
    slot = before_optimize._slot(take.action, take.slot)
    # Never substitute another slot for a deleted job slot on a shared Action.
    action = take.action if take.slot == -1 or slot is not None else None
    strips._activate(rig, action, slot)
    if action and take.slot == -1 and len(action.slots) > 1:
        # Returning to a job that had no slot must undo Blender's automatic
        # assignment by name. Never play another user's slot by accident.
        anim.action_slot = None
    anim.action_blend_type = take.blend
    anim.action_influence = take.influence
    anim.action_extrapolation = take.extrapolation
    if index < 0:
        state.previous.action = None
        if prior:
            before_optimize._relink(anim)
    with handlers.suspended():
        saved = json.loads(take.joints)
        if isinstance(saved, dict):
            values = pose.joint_values(rig)
            for i, bone in enumerate(builder.joint_bones(rig)):
                values[i] = saved.get(bone.name, values[i])
            pose.apply_joint_values(rig, values)
        elif len(saved) == len(builder.joint_bones(rig)):
            pose.apply_joint_values(rig, saved)
        target = _target(rig)
        if target and take.target:
            target.matrix_basis = Matrix(json.loads(take.target))
        rig.kinema_ik_enabled = take.ik
    playback.forget()
    scene = context.scene
    scene.frame_set(scene.frame_current, subframe=scene.frame_subframe)


def _mismatch(rig):
    state = rig.kinema_takes
    take = state.items_saved[state.current]
    anim = rig.animation_data
    if anim is None or anim.action != take.action:
        return True
    # Blender assigns an empty Action its first slot when the first key
    # lands. _remember will store that handle on leaving the take.
    if take.slot == -1 and anim.action_slot and len(anim.action.slots) == 1:
        return False
    return getattr(anim.action_slot, "handle", -1) != take.slot


def _refusal(rig, index):
    from . import optimize

    anim = rig.animation_data
    state = rig.kinema_takes
    if not rig.is_editable or (anim is None and (index != -1 or not editing(rig))):
        return "Choose an editable animated robot"
    if optimize.optimizing(rig):
        return "Wait for Optimize Motion to finish"
    if anim and anim.use_tweak_mode:
        return "Finish editing the NLA strip first"
    if before_optimize.playing_before(rig):
        return "Switch back to the optimized job first"
    if index >= len(state.items_saved) or (index == -1 and not editing(rig)):
        return "No such take"
    if editing(rig) and _mismatch(rig) and (index != -1 or (anim and anim.action)):
        return "Restore the take's Action and slot, or unlink the Action and Return to Job"
    if index == -1:
        return ""
    if any(t.is_solo for t in anim.nla_tracks):
        return "Unsolo the NLA track first"
    if index == -2:
        if not editing(rig) and strips.out_of_step(rig):
            return "Generate Motion to apply strip timing before copying the job"
        if not editing(rig) and rig.kinema_job_action and anim.action:
            return "An active Action covers the job. Stash it or regenerate first"
        action = anim.action or rig.kinema_job_action
        if not action:
            return "No Action to copy"
        slot = anim.action_slot if anim.action else strips._slot(rig)
        if slot is None and len(action.slots) > 1:
            return "Choose the Action slot to copy first"
    else:
        take = state.items_saved[index]
        if not take.action:
            return "The take's Action was removed"
        if take.slot == -1 and len(take.action.slots) > 1:
            return "This take has several Action slots and no recorded slot"
        if take.slot != -1 and before_optimize._slot(take.action, take.slot) is None:
            return "The take's Action slot was removed"
    return ""


class KINEMA_OT_switch_take(pose.KinemaRigOperator):
    bl_idname = "kinema.switch_take"
    bl_label = "Switch Animation Take"
    bl_description = "Play and key this Action, keeping the other takes and job intact"
    bl_options = {"UNDO"}

    index: IntProperty(default=-1, min=-2, options={"SKIP_SAVE"})

    def execute(self, context):
        rig = active_rig(context)
        index = self.index
        reason = _refusal(rig, index)
        if reason:
            self.report({"WARNING"}, reason)
            return {"CANCELLED"}
        if index == -2:
            anim = rig.animation_data
            action, slot = anim.action, anim.action_slot
            if action is None:
                action, slot = rig.kinema_job_action, strips._slot(rig)
            retain(
                rig, "Hand edit", *_clone(action, slot, "Hand edit"),
                settings=capture(rig, action),
            )
            index = len(rig.kinema_takes.items_saved) - 1
        _switch(context, rig, index)
        return {"FINISHED"}


class KINEMA_OT_forget_take(pose.KinemaRigOperator):
    bl_idname = "kinema.forget_take"
    bl_label = "Forget Take"
    bl_description = "Unlink this take. Blender may discard unused Actions on reload"
    bl_options = {"UNDO"}

    index: IntProperty(default=-1, options={"SKIP_SAVE"})

    def execute(self, context):
        rig = active_rig(context)
        state = rig.kinema_takes
        if not rig.is_editable or editing(rig) or not 0 <= self.index < len(state.items_saved):
            return {"CANCELLED"}
        state.items_saved.remove(self.index)
        return {"FINISHED"}


def _covering(track, frame):
    """The playing strip at frame, including strips held beyond their keys."""
    for strip in reversed(track.strips):
        if strip.frame_start <= frame:
            if frame <= strip.frame_end or strip.extrapolation != "NOTHING":
                return strip if not strip.mute else None
            return None
    if track.strips and track.strips[0].extrapolation == "HOLD" and not track.strips[0].mute:
        return track.strips[0]
    return None


def _strip_refusal(rig, frame):
    """Check user tracks above the job strip playing this frame, in stack order."""
    from . import ik, references

    anim = rig.animation_data
    jobs = strips._job_tracks(rig)
    channels = {ik.joint_channel(bone) for bone in builder.joint_bones(rig)}
    for track in reversed(anim.nla_tracks):
        if not strips._plays(anim, track):
            continue
        strip = _covering(track, frame)
        if strip is None:
            continue
        if track in jobs:
            # Blender ignores the stored influence unless it is animated.
            # A normal full-strength strip can report influence == 0.
            if (strip.blend_type != "REPLACE"
                    or (strip.use_animated_influence and strip.influence < 1.0)
                    or frame < strip.frame_start + strip.blend_in
                    or frame > strip.frame_end - strip.blend_out):
                return "Set the playing job strip to Replace at full influence without a fade"
            return ""
        if strip.action is None:
            # A transition or meta strip can hide joint keys as well.
            return "Another NLA strip covers the job. Mute it or use Edit Copy"
        if any((fc.data_path, fc.array_index) in channels and references._drives(fc)
               for bag in strips._curves(strip.action, strip.action_slot) for fc in bag):
            return "Another NLA strip drives a joint here. Mute it or use Edit Copy"
    return ""


def key_refusal(rig, frame):
    anim = rig.animation_data
    if not rig.is_editable:
        return "Make the robot local to key joints"
    if anim is None and (editing(rig) or rig.kinema_job_action):
        return RETURN if editing(rig) else "Generate Motion again to restore the job strips"
    if before_optimize.playing_before(rig):
        return "Switch back to the optimized job before keying"
    if anim and anim.use_nla and any(t.is_solo for t in anim.nla_tracks):
        return "Unsolo the NLA track before keying"
    if editing(rig):
        if _mismatch(rig):
            return "Restore the take's Action and slot before keying"
        if not anim.action or not anim.action.is_editable:
            return "Use Edit Copy for a local take"
        if anim.action_slot is None and len(anim.action.slots) > 1:
            return "Choose the take's Action slot before keying"
        return ""
    if anim and anim.action and not anim.action.is_editable:
        return "Use Edit Copy for a local take"
    if not rig.kinema_job_action:
        return ""
    if anim.use_tweak_mode:
        return "" if strips.tweaking(rig) else "Finish editing the other strip first"
    if anim.action:
        return "An active Action covers the job. Stash it or regenerate before keying"
    if strips.out_of_step(rig) or any(
        s.use_animated_time or s.use_reverse or s.repeat != 1
        for t in strips._job_tracks(rig) for s in t.strips
    ):
        return "Generate Motion to apply strip timing before keying"
    if any(strips._plays(anim, t) and not s.mute and s.frame_start <= frame <= s.frame_end
           for t in strips._baked_tracks(rig) for s in t.strips):
        return "A bake covers this frame. Mute the bake or use Edit Copy"
    if not any(strips._plays(anim, t) and not s.mute and s.frame_start <= frame <= s.frame_end
               for t in strips._job_tracks(rig) for s in t.strips):
        return "No job strip plays here. Use Edit Copy to key independently"
    return _strip_refusal(rig, frame)


@contextmanager
def key_destination(rig):
    """Key the slot shown in the strips without leaving an overriding Action."""
    anim = rig.animation_data
    if editing(rig):
        yield
        take = rig.kinema_takes.items_saved[rig.kinema_takes.current]
        if take.slot == -1 and anim.action_slot:
            take.slot = anim.action_slot.handle
        return
    if not rig.kinema_job_action or anim.use_tweak_mode:
        yield
        return
    nla = anim.use_nla
    try:
        anim.use_nla = False
        strips._activate(rig, rig.kinema_job_action, strips._slot(rig))
        yield
    finally:
        anim.action = None
        anim.use_nla = nla


def source(rig):
    if rig.animation_data is None and (editing(rig) or rig.kinema_job_action):
        return "Animation cleared"
    if editing(rig):
        if _mismatch(rig) or rig.animation_data.action is None:
            return "Take Action changed"
        return f"Take · {rig.animation_data.action.name}"
    if before_optimize.playing_before(rig):
        return "Before Optimize"
    if rig.kinema_job_action and rig.animation_data.action and not strips.tweaking(rig):
        return "Action over job"
    if rig.animation_data and any(
        strips._plays(rig.animation_data, t) and not s.mute
        and s.frame_start <= bpy.context.scene.frame_current <= s.frame_end
        for t in strips._baked_tracks(rig) for s in t.strips
    ):
        return "Baked strip · keys blocked"
    if rig.kinema_optimized_job:
        return "Optimized job"
    return "Generated job" if rig.kinema_generated_job else "Authored Action"


def draw(layout, rig):
    state = rig.kinema_takes
    if not strips.job_action(rig) and not state.items_saved:
        return
    box = layout.box()
    box.label(text=f"Playback and keys · {source(rig)}")
    box.operator("kinema.switch_take", text="Edit Copy", icon="DUPLICATE").index = -2
    if editing(rig):
        box.operator("kinema.switch_take", text="Return to Job", icon="LOOP_BACK").index = -1
    for i, take in enumerate(state.items_saved):
        row = box.row(align=True)
        name = take.action.name if take.action else "Missing"
        row.operator("kinema.switch_take", text=f"{take.name} · {name}",
                     depress=state.current == i).index = i
        if not editing(rig):
            row.operator("kinema.forget_take", text="", icon="X").index = i


classes = (KinemaTake, KinemaTakes, KINEMA_OT_switch_take, KINEMA_OT_forget_take)


def register_props():
    bpy.types.Object.kinema_takes = PointerProperty(type=KinemaTakes)


def unregister_props():
    del bpy.types.Object.kinema_takes
