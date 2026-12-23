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


def editing(rig):
    return rig.kinema_takes.current >= 0


def _target(rig):
    return rig.pose.bones.get(rig.get(builder.PROP_IK_BONE, ""))


def _remember(take, rig, action, slot):
    take.action = action
    take.slot = slot.handle if slot else -1
    take.ik = rig.kinema_ik_enabled
    take.joints = json.dumps(pose.joint_values(rig))
    target = _target(rig)
    take.target = json.dumps([list(row) for row in target.matrix_basis]) if target else ""
    anim = rig.animation_data
    if anim.action == action:
        take.blend = anim.action_blend_type
        take.influence = anim.action_influence
        take.extrapolation = anim.action_extrapolation


def retain(rig, label, action, slot):
    take = rig.kinema_takes.items_saved.add()
    take.name = label
    _remember(take, rig, action, slot)
    return take


def _clone(action, slot, label):
    copy = action.copy()
    copy.name = f"{action.name} ({label})"
    copy.use_fake_user = False
    for mark in (strips.PROP_JOB, strips.PROP_BAKED):
        if mark in copy:
            del copy[mark]
    return copy, strips._same_slot(copy, slot)


def snapshot(rig, label):
    """Retain a complete copy, including all handles and the IK target."""
    action = strips.job_action(rig)
    if action is None:
        return
    slot = strips._slot(rig) if rig.kinema_job_action else rig.animation_data.action_slot
    retain(rig, label, *_clone(action, slot, label))


def before_generate(rig, plan):
    from . import waypoints as wp

    anim = rig.animation_data
    if anim is None:
        return
    action, slot = anim.action, anim.action_slot
    if (action and not anim.use_tweak_mode and not rig.kinema_job_action
            and not rig.kinema_generated_job):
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
            and anim.action != rig.kinema_job_action):
        retain(rig, "Authored", anim.action, anim.action_slot)


def _tracks(rig):
    return strips._job_tracks(rig) + strips._baked_tracks(rig)


def _switch(context, rig, index):
    state = rig.kinema_takes
    anim = rig.animation_data
    if editing(rig) and not _mismatch(rig):
        _remember(state.items_saved[state.current], rig, anim.action, anim.action_slot)
    elif not editing(rig):
        _remember(state.previous, rig, anim.action, anim.action_slot)
        tracks = _tracks(rig)
        state.muted = json.dumps([(track.name, track.mute) for track in tracks])
        for track in tracks:
            track.mute = True
    if index < 0:
        take = state.previous
        prior = json.loads(state.muted)
        flags = dict(prior)
        tracks = _tracks(rig)
        for i, track in enumerate(tracks):
            # Names survive reordering. Order survives a rename.
            if track.name in flags:
                track.mute = flags[track.name]
            elif len(tracks) == len(prior):
                track.mute = prior[i][1]
        state.muted = ""
    else:
        take = state.items_saved[index]
    state.current = index
    slot = before_optimize._slot(take.action, take.slot)
    strips._activate(rig, take.action, slot)
    anim.action_blend_type = take.blend
    anim.action_influence = take.influence
    anim.action_extrapolation = take.extrapolation
    if index < 0:
        state.previous.action = None
        if prior:
            before_optimize._relink(anim)
    with handlers.suspended():
        pose.apply_joint_values(rig, json.loads(take.joints))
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
    return anim.action != take.action or getattr(anim.action_slot, "handle", -1) != take.slot


def _refusal(rig, index):
    from . import optimize

    anim = rig.animation_data
    state = rig.kinema_takes
    if not rig.is_editable or anim is None:
        return "Choose an editable animated robot"
    if optimize.optimizing(rig):
        return "Wait for Optimize Motion to finish"
    if anim.use_tweak_mode:
        return "Finish editing the NLA strip first"
    if before_optimize.playing_before(rig):
        return "Switch back to the optimized job first"
    if index >= len(state.items_saved) or (index == -1 and not editing(rig)):
        return "No such take"
    if editing(rig) and _mismatch(rig) and (index != -1 or anim.action is not None):
        return "Restore the take's Action and slot in the Action Editor first"
    if index != -1 and any(t.is_solo for t in anim.nla_tracks):
        return "Unsolo the NLA track first"
    if index == -2:
        if not editing(rig) and strips.out_of_step(rig):
            return "Generate Motion to apply strip timing before copying the job"
        if not editing(rig) and rig.kinema_job_action and anim.action:
            return "An active Action covers the job. Stash it or regenerate first"
        if not (anim.action or rig.kinema_job_action):
            return "No Action to copy"
    else:
        take = state.previous if index < 0 else state.items_saved[index]
        if index >= 0 and not take.action:
            return "The take's Action was removed"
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
            retain(rig, "Hand edit", *_clone(action, slot, "Hand edit"))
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


def key_refusal(rig, frame):
    anim = rig.animation_data
    if not rig.is_editable:
        return "Make the robot local to key joints"
    if before_optimize.playing_before(rig):
        return "Switch back to the optimized job before keying"
    if editing(rig):
        if _mismatch(rig):
            return "Restore the take's Action and slot before keying"
        if not anim.action or not anim.action.is_editable:
            return "Use Edit Copy for a local take"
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
    if any(t.is_solo for t in anim.nla_tracks):
        return "Unsolo the NLA track before keying"
    if any(strips._plays(anim, t) and not s.mute and s.frame_start <= frame <= s.frame_end
           for t in strips._baked_tracks(rig) for s in t.strips):
        return "A bake covers this frame. Mute the bake or use Edit Copy"
    if not any(strips._plays(anim, t) and not s.mute and s.frame_start <= frame <= s.frame_end
               for t in strips._job_tracks(rig) for s in t.strips):
        return "No job strip plays here. Use Edit Copy to key independently"
    return ""


@contextmanager
def key_destination(rig):
    """Key the slot shown in the strips without leaving an overriding Action."""
    anim = rig.animation_data
    if not rig.kinema_job_action or editing(rig) or anim.use_tweak_mode:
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
