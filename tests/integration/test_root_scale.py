"""A Root scaled more along one axis than another is refused (#209).

Scaled unevenly, Root shears every rotation under it: the robot isn't rigid, so
neither a line nor a turn means what it says, and Generate Motion and Optimize
Motion both missed the waypoints' turns and lines by tens of millimetres and
degrees. Generate Motion, Check Again and Optimize Motion refuse it; scaled the
same on every axis, it is a robot of another size, which they take.
"""

from __future__ import annotations

import re

import pytest

from ..conftest import requires_bpy
from .test_optimize import ROOMY, _job, arm6, builder, modules  # noqa: F401

pytestmark = requires_bpy

UNEVEN = [(2.0, 1.0, 1.0), (1.0, 2.0, 1.0), (1.0, 1.0, 2.0)]


def _scale_root(rig, builder, scale):  # noqa: F811
    import bpy

    rig.pose.bones[builder.ROOT_BONE].scale = scale
    bpy.context.view_layer.update()


def _plain(struct) -> dict:
    """``struct``'s own values, by name: everything but pointers and collections."""
    return {
        prop.identifier: (
            tuple(getattr(struct, prop.identifier))
            if getattr(prop, "is_array", False)
            else getattr(struct, prop.identifier)
        )
        for prop in struct.bl_rna.properties
        if prop.type not in {"POINTER", "COLLECTION"} and prop.identifier != "rna_type"
    }


def _stored(rig, modules) -> dict:  # noqa: F811
    """Everything a refusal must leave as it was: the rig's Kinema settings and
    fingerprints, every row of the stored check, and every key of the rig's own."""
    keys = {
        (curve.data_path, curve.array_index): [
            (tuple(point.co), tuple(point.handle_left), tuple(point.handle_right))
            for point in curve.keyframe_points
        ]
        for container in modules("ops.ik").own_fcurve_containers(rig)
        for curve in container
    }
    settings = {
        name: value for name, value in _plain(rig).items() if name.startswith("kinema_")
    }
    return {
        "settings": settings,
        "check": [_plain(row) for row in rig.kinema_motion_check],
        "keys": keys,
    }


@pytest.mark.parametrize("scale", UNEVEN, ids=["x", "y", "z"])
def test_generate_check_and_optimize_refuse_a_root_scaled_unevenly(
    arm6, builder, modules, scale  # noqa: F811
):
    import bpy

    _job(builder, arm6, ROOMY)
    _scale_root(arm6, builder, scale)
    before = _stored(arm6, modules)
    assert before["keys"] and before["check"], "precondition: a job generated and checked"
    shown = ", ".join(f"{value:g}" for value in scale)
    says = rf"Root is scaled unevenly, \({shown}\): a robot is rigid"
    with pytest.raises(RuntimeError, match=says + r".*Nothing was generated or checked"):
        bpy.ops.kinema.generate_motion()
    with pytest.raises(RuntimeError, match=says + r".*Nothing was generated or checked"):
        bpy.ops.kinema.check_motion()
    with pytest.raises(RuntimeError, match=says + r".*Nothing was optimized"):
        bpy.ops.kinema.optimize_motion()
    assert _stored(arm6, modules) == before
    for report in (modules("api").generate(arm6), modules("api").check(arm6)):
        assert not report.done
        assert re.match(says, report.message)
        assert _stored(arm6, modules) == before


def test_a_script_is_refused_without_updating_the_scene_first(
    arm6, builder, modules  # noqa: F811
):
    """Root's scale set and the API called at once, no view layer update
    between: read as set, both ways."""
    import bpy

    _job(builder, arm6, ROOMY)
    api, root = modules("api"), arm6.pose.bones[builder.ROOT_BONE]
    root.scale = (2.0, 1.0, 1.0)
    report = api.check(arm6)
    assert not report.done and "Root is scaled unevenly, (2, 1, 1)" in report.message
    root.scale = (1.0, 1.0, 1.0)
    assert api.check(arm6).done
    assert "FINISHED" in bpy.ops.kinema.generate_motion()


def test_a_scale_just_past_the_tolerance_is_shown_as_it_is(
    arm6, builder, modules  # noqa: F811
):
    _scale_root(arm6, builder, (1.0002, 1.0, 1.0))
    assert "(1.0002, 1, 1)" in modules("ops.waypoints").uneven_root(arm6)
    _scale_root(arm6, builder, (1.00005, 1.0, 1.0))
    assert modules("ops.waypoints").uneven_root(arm6) is None


def test_the_panel_marks_a_check_outdated_once_root_is_uneven(
    arm6, builder, modules  # noqa: F811
):
    import bpy

    panel = modules("ui.panel")
    _job(builder, arm6, ROOMY)
    assert panel.check_outdated(arm6, bpy.context.scene) == "", "precondition: current"
    _scale_root(arm6, builder, (2.0, 1.0, 1.0))
    assert panel.check_outdated(arm6, bpy.context.scene).startswith(
        "Root is scaled unevenly, (2, 1, 1)"
    )


def _key_scale(action, slot, root, keys):
    """Key ``root``'s scale in ``action``, for ``slot``, at each (frame, scale)."""
    if not action.layers:
        action.layers.new("Layer").strips.new(type="KEYFRAME")
    bag = action.layers[0].strips[0].channelbag(slot, ensure=True)
    path = f'pose.bones["{root.name}"].scale'
    for axis in range(3):
        curve = bag.fcurves.find(path, index=axis) or bag.fcurves.new(path, index=axis)
        for frame, scale in keys:
            curve.keyframe_points.insert(frame, scale[axis])
    return bag


GROWING = [(ROOMY[0], (1.0, 1.0, 1.0)), (ROOMY[1], (2.0, 1.0, 1.0))]
# Another size, held: the same on every axis, but not Root's.
BIGGER = [(ROOMY[1], (2.0, 2.0, 2.0)), (ROOMY[1] + 10, (2.0, 2.0, 2.0))]
# Root's size, mirrored: the robot turned inside out.
MIRRORED = [(ROOMY[1], (-1.0, -1.0, -1.0)), (ROOMY[1] + 10, (-1.0, -1.0, -1.0))]
# Held at 1, or at 0: Root's size, but added to it, 1 is not what it is.
ONE = [(ROOMY[1], (1.0, 1.0, 1.0)), (ROOMY[1] + 10, (1.0, 1.0, 1.0))]
NOUGHT = [(ROOMY[1], (0.0, 0.0, 0.0)), (ROOMY[1] + 10, (0.0, 0.0, 0.0))]
STRIPS = {
    "a strip of another size": BIGGER,
    "a strip mirroring Root": MIRRORED,
    "an ADD strip holding 1": ONE,
    "an ADD strip adding nothing": NOUGHT,
}
# Strips starting on B: before them nothing plays Root back, so it stays as left.
BEFORE_THEM = ("a strip of another size", "a strip mirroring Root", "an ADD strip holding 1")
# Root's x on B's frame, where it isn't the keys' own value.
ON_B = {"an ADD strip holding 1": 2.0, "an ADD strip adding nothing": 1.0, "elastic keys": 1.0}


def _keyed(where, rig, builder, modules, monkeypatch):  # noqa: F811
    """A job generated with Root at (1, 1, 1) on its first frame and keyed,
    as ``where`` says, to another size by B's frame; the action keyed."""
    import bpy

    if where.startswith("the job's strips"):
        monkeypatch.setattr(modules("prefs").get_prefs(), "job_as_strips", True)
    _job(builder, rig, ROOMY)
    root, anim = rig.pose.bones[builder.ROOT_BONE], rig.animation_data
    if where in ("the active action", "sampled keys", "elastic keys"):
        action, slot = anim.action, anim.action_slot
    elif where.startswith("the job's strips"):
        assert modules("ops.strips").laid_out(rig), "precondition: laid out as strips"
        action, slot = rig.kinema_job_action, modules("ops.strips")._slot(rig)
    else:
        action = bpy.data.actions.new("Grow")
        slot = action.slots.new("OBJECT", rig.name)
    keys = STRIPS.get(where, GROWING)
    if where == "elastic keys":
        keys = [(ROOMY[0], (1.0, 1.0, 1.0)), (ROOMY[1], (1.0, 1.0, 1.0))]
    bag = _key_scale(action, slot, root, keys)
    if where == "elastic keys":
        for curve in bag.fcurves:
            if curve.data_path.endswith(".scale") and curve.array_index == 0:
                point = curve.keyframe_points[0]
                point.interpolation, point.easing = "ELASTIC", "EASE_OUT"
                point.amplitude, point.period = 1.0, 0.0
        bpy.context.scene.frame_set((ROOMY[0] + ROOMY[1]) // 2)
        assert abs(root.scale[0] - 1.0) > 0.01, "precondition: it swings between its keys"
    if where == "sampled keys":
        for curve in bag.fcurves:
            if curve.data_path.endswith(".scale"):
                curve.convert_to_samples(ROOMY[0], ROOMY[1])
        scales = [c for c in bag.fcurves if c.data_path.endswith(".scale")]
        assert not any(len(c.keyframe_points) for c in scales), "precondition: samples only"
    if where in ("another track", "a muted track soloed", *STRIPS):
        track = anim.nla_tracks.new()
        start = ROOMY[1] if where in STRIPS else ROOMY[0]
        strip = track.strips.new("Grow", start, action)
        strip.action_slot = slot
        strip.extrapolation = "NOTHING"
        if where.startswith("an ADD strip"):
            strip.blend_type = "ADD"
        if where == "a muted track soloed":
            track.mute = True
            track.is_solo = True
    bpy.context.scene.frame_set(ROOMY[1])
    on_b = ON_B.get(where, dict(keys)[ROOMY[1]][0])
    assert root.scale[0] == pytest.approx(on_b, abs=0.01), "precondition: the keys play"
    if where == "the job's strips, muted":
        # As Play Before Optimize leaves them: Generate writes to them all the same.
        for track in modules("ops.strips")._job_tracks(rig):
            track.mute = True
    bpy.context.scene.frame_set(ROOMY[0])
    if where in ("the job's strips, muted", *BEFORE_THEM):
        root.scale = (1.0, 1.0, 1.0)  # Nothing plays it back here, so it stays as left.
    assert tuple(root.scale) == (1.0, 1.0, 1.0), "precondition: even where it starts"
    return action


REFUSED = [
    "the active action", "the job's strips", "the job's strips, muted", "another track",
    "a strip of another size", "a strip mirroring Root", "sampled keys", "a muted track soloed",
    "an ADD strip holding 1", "elastic keys",
]


@pytest.mark.parametrize("where", REFUSED)
def test_a_root_keyed_to_change_is_refused(arm6, builder, modules, monkeypatch, where):  # noqa: F811
    """Even on the frame it's generated from, another size by B's: refused
    wherever the keys are, before anything is keyed or stored."""
    import bpy

    action = _keyed(where, arm6, builder, modules, monkeypatch)
    before = _stored(arm6, modules)
    says = f'Root\'s scale is keyed in "{re.escape(action.name)}": a robot keeps one size'
    for run in (bpy.ops.kinema.generate_motion, bpy.ops.kinema.check_motion,
                bpy.ops.kinema.optimize_motion):
        with pytest.raises(RuntimeError, match=says):
            run()
    for report in (modules("api").generate(arm6), modules("api").check(arm6)):
        assert not report.done and re.match(says, report.message)
    assert _stored(arm6, modules) == before


def test_a_driven_root_scale_is_refused(arm6, builder, modules):  # noqa: F811
    import bpy

    _job(builder, arm6, ROOMY)
    root = arm6.pose.bones[builder.ROOT_BONE]
    root.driver_add("scale", 0).driver.expression = "1.0"
    with pytest.raises(RuntimeError, match=r"Root's scale is driven: a robot keeps one size"):
        bpy.ops.kinema.check_motion()


TAKEN = [
    "muted curves", "a muted track", "a muted strip", "the NLA off", "a muted driver",
    "one size kept", "an ADD strip adding nothing",
]


@pytest.mark.parametrize("how", TAKEN)
def test_keys_that_dont_change_roots_size_are_taken(
    arm6, builder, modules, monkeypatch, how  # noqa: F811
):
    """Muted, or the NLA off, they play nothing; holding Root at its size on
    every axis, as a whole keying set does, they change nothing."""
    import bpy

    root = arm6.pose.bones[builder.ROOT_BONE]
    if how in ("one size kept", "a muted driver"):
        _job(builder, arm6, ROOMY)
        anim = arm6.animation_data
        if how == "one size kept":
            _key_scale(anim.action, anim.action_slot, root,
                       [(ROOMY[0], (1.0,) * 3), (ROOMY[1], (1.0,) * 3)])
        else:
            curve = root.driver_add("scale", 0)
            curve.driver.expression = "2.0"
            curve.mute = True
    elif how in STRIPS:
        _keyed(how, arm6, builder, modules, monkeypatch)
    else:
        action = _keyed(
            "the active action" if how == "muted curves" else "another track",
            arm6, builder, modules, monkeypatch,
        )
        anim = arm6.animation_data
        if how == "muted curves":
            for curve in action.layers[0].strips[0].channelbags[0].fcurves:
                if curve.data_path.endswith(".scale"):
                    curve.mute = True
        elif how == "a muted track":
            anim.nla_tracks[-1].mute = True
        elif how == "a muted strip":
            anim.nla_tracks[-1].strips[0].mute = True
        else:
            anim.use_nla = False
    bpy.context.view_layer.update()
    assert tuple(root.scale) == (1.0, 1.0, 1.0), "precondition: Root even"
    assert modules("ops.waypoints").uneven_root(arm6) is None
    assert "FINISHED" in bpy.ops.kinema.check_motion()
    assert "FINISHED" in bpy.ops.kinema.optimize_motion()


def test_a_small_root_is_held_to_its_own_size(arm6, builder, modules):  # noqa: F811
    """Root at 0.01 keyed to 0.010005 on x: 0.05% of its size, past
    ROOT_SCALE_TOLERANCE of it and refused, though well within it of 1."""
    import bpy

    root, waypoints = arm6.pose.bones[builder.ROOT_BONE], modules("ops.waypoints")
    _scale_root(arm6, builder, (0.01, 0.01, 0.01))
    assert waypoints.uneven_root(arm6) is None, "precondition: a small Root is taken"
    root.keyframe_insert("scale", frame=1)
    root.scale = (0.010005, 0.01, 0.01)
    root.keyframe_insert("scale", frame=21)
    bpy.context.scene.frame_set(1)
    assert 0.000005 < waypoints.ROOT_SCALE_TOLERANCE * 1.0, "precondition: within it of 1"
    assert waypoints.uneven_root(arm6).startswith("Root's scale is keyed in")



def _strip_from(rig, root, held, blend, start=21, extrapolation="NOTHING"):
    """A strip, on a track of its own, holding Root's scale at ``held`` on
    every axis from frame ``start``, blended by ``blend``; nothing before."""
    import bpy

    action = bpy.data.actions.new("Held")
    slot = action.slots.new("OBJECT", rig.name)
    _key_scale(action, slot, root, [(1, (held,) * 3), (11, (held,) * 3)])
    anim = rig.animation_data or rig.animation_data_create()
    strip = anim.nla_tracks.new().strips.new("Held", start, action)
    strip.action_slot, strip.blend_type, strip.extrapolation = slot, blend, extrapolation
    return strip


def _played_on(root, frame, scale):
    import bpy

    bpy.context.scene.frame_set(frame)
    played = tuple(root.scale)
    root.scale = scale  # Nothing plays it back before the strip, so it stays as left.
    bpy.context.scene.frame_set(1)
    return played


@pytest.mark.parametrize(
    "size, blend, held",
    [(100.0, "MULTIPLY", 1.005), (0.01, "ADD", 0.00009)],
    ids=["a factor on a large Root", "an amount on a small Root"],
)
def test_what_a_strip_lays_over_root_is_held_to_its_measure(
    arm6, builder, modules, size, blend, held  # noqa: F811
):
    """A factor has no size, so it's held to 1 within ROOT_SCALE_TOLERANCE;
    an amount added is held to 0 within it of Root's size. Each here is
    within it of max(size, 1), and changes Root by 0.5% or 0.9%. Root's size
    comes from a strip below: the NLA owns the channel once a strip keys it."""
    root, waypoints = arm6.pose.bones[builder.ROOT_BONE], modules("ops.waypoints")
    _strip_from(arm6, root, size, "REPLACE", start=1, extrapolation="HOLD")
    strip = _strip_from(arm6, root, held, blend)
    played = _played_on(root, 21, (size,) * 3)
    assert abs(played[0] - size) / size > 0.004, "precondition: the strip changes Root"
    assert tuple(root.scale) == pytest.approx((size,) * 3), "precondition: Root where it starts"
    says = f'Root\'s scale is keyed in "{strip.action.name}"'
    assert waypoints.uneven_root(arm6).startswith(says)


def test_a_strip_with_modifiers_of_its_own_is_refused(
    arm6, builder, modules, monkeypatch  # noqa: F811
):
    """Adding 0 on its keys, and reshaped by a modifier of its own. Blender
    makes a strip's modifiers only from an NLA editor -- NlaStrip.modifiers
    has no new() -- so the strip is said to have one."""
    root, waypoints = arm6.pose.bones[builder.ROOT_BONE], modules("ops.waypoints")
    strip = _strip_from(arm6, root, 0.0, "ADD")
    assert waypoints.uneven_root(arm6) is None, "precondition: adding 0 is taken"
    monkeypatch.setattr(waypoints, "_strip_modified", lambda played: played == strip)
    says = f'Root\'s scale is keyed in "{strip.action.name}"'
    assert waypoints.uneven_root(arm6).startswith(says)


@pytest.mark.parametrize(
    "stack, plays, taken",
    [
        ("no NLA", 1.0, True),
        ("only a muted track", 1.0, True),
        ("a track soloed", 1.0, True),
        ("a track playing elsewhere", 2.0, False),
    ],
)
def test_an_active_action_is_judged_as_it_plays(
    arm6, builder, modules, stack, plays, taken  # noqa: F811
):
    """Keyed to hold Root at 1 and set to Add: played straight, whatever its
    blend, with no track playing; not at all while a track is soloed, Root
    then at its default; added to the stack once a track plays, even one
    with its strip elsewhere."""
    import bpy

    root = arm6.pose.bones[builder.ROOT_BONE]
    root.keyframe_insert("scale", frame=1)
    root.keyframe_insert("scale", frame=21)
    anim = arm6.animation_data
    anim.action_blend_type = "ADD"
    if stack != "no NLA":
        elsewhere = bpy.data.actions.new("Elsewhere")
        track = anim.nla_tracks.new()
        track.strips.new("Elsewhere", 200, elsewhere)
        track.mute = stack == "only a muted track"
        track.is_solo = stack == "a track soloed"
    bpy.context.scene.frame_set(5)
    bpy.context.scene.frame_set(11)
    assert tuple(root.scale) == (plays,) * 3, "precondition: it plays so"
    root.scale = (1.0, 1.0, 1.0)
    bpy.context.scene.frame_set(1)
    found = modules("ops.waypoints").uneven_root(arm6)
    assert (found is None) == taken, found
