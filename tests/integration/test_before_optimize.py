"""Optimize Motion keeps the job as it was: Revert Optimize and Play Before Optimize.

Needs a real ``bpy``, and JAX for the solve.

The claims worth holding onto:
- after Optimize there is one kept copy, holding the job's keys as they were
  just before it, and a second Optimize leaves one copy, of the job just
  before that one;
- Revert Optimize plays exactly as the job did before Optimize, frame by
  frame, with keys outside what Optimize wrote kept, edited since or not;
- Play Before Optimize plays the kept job, then the optimized one again
  exactly, with the job in the active action and on NLA strips, and changes no
  key either way;
- Generate Motion drops the copy, and a refused or abandoned Optimize leaves it
  as it was;
- Generate, Check and Optimize Motion, Bake and Revert turn Play Before
  Optimize off first.

The job is ``test_optimize``'s TIGHT one: arm6 at 30 fps over frames 1-166.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from ..conftest import requires_bpy
from . import test_optimize
from .test_optimize import TIGHT, _job, _operator, _retime

arm6, builder, modules = test_optimize.arm6, test_optimize.builder, test_optimize.modules

pytestmark = requires_bpy

FIRST, LAST = TIGHT[0], TIGHT[-1]
#: Frames compared: the job's, and some either side.
FRAMES = range(FIRST - 3, LAST + 4)


@pytest.fixture(params=["active action", "NLA strips"])
def layout(request, modules, monkeypatch):
    """The job in the rig's active action, or laid out as NLA strips."""
    strips = request.param == "NLA strips"
    monkeypatch.setattr(modules("prefs").get_prefs(), "job_as_strips", strips)
    return request.param


@pytest.fixture
def before(modules):
    """The module, with no copy left from another test: a fake user keeps one past
    a cleared scene, and its rig was called arm6 too."""
    import bpy

    module = modules("ops.before_optimize")
    for action in [a for a in bpy.data.actions if module.PROP_KEPT in a]:
        bpy.data.actions.remove(action)
    return module


def _played(modules, builder, rig, frames=FRAMES):
    """Every joint's value on each of ``frames``, as playback has it."""
    import bpy

    joint_value = modules("ops.velocity").joint_value
    scene = bpy.context.scene
    original = scene.frame_current
    played = {}
    for frame in frames:
        scene.frame_set(frame)
        played[frame] = [joint_value(bone) for bone in builder.joint_bones(rig)]
    scene.frame_set(original)
    return played


def _assert_same(a, b, frames=FRAMES):
    for frame in frames:
        assert a[frame] == pytest.approx(b[frame], abs=1e-6), frame


def _differs(a, b) -> float:
    return max(abs(x - y) for frame in a for x, y in zip(a[frame], b[frame], strict=True))


def _kept_containers(before, copy):
    return before.strips._curves(copy, before._slot(copy, copy.get(before.PROP_SLOT)))


def _keys(action):
    """Every key of ``action``, by channel: value, handles, interpolation."""
    from itertools import chain

    curves = (
        chain.from_iterable(bag.fcurves for layer in action.layers for strip in layer.strips
                            for bag in strip.channelbags)
        if action.layers else action.fcurves
    )
    return {
        (curve.data_path, curve.array_index): [
            (tuple(p.co), tuple(p.handle_left), tuple(p.handle_right), p.interpolation,
             p.handle_left_type, p.handle_right_type, p.easing, p.back, p.amplitude, p.period)
            for p in curve.keyframe_points
        ]
        for curve in curves
    }


def _keys_by_slot(action):
    """Every key of a slotted ``action``, by slot and channel."""
    return {
        (bag.slot_handle, curve.data_path, curve.array_index): [
            (tuple(p.co), tuple(p.handle_left), tuple(p.handle_right), p.interpolation)
            for p in curve.keyframe_points
        ]
        for layer in action.layers for strip in layer.strips for bag in strip.channelbags
        for curve in bag.fcurves
    }


def _job_action(modules, rig):
    return modules("ops.strips").job_action(rig)


def _copies(before):
    import bpy

    return [a for a in bpy.data.actions if before.PROP_KEPT in a]


def _optimize():
    import bpy

    assert "FINISHED" in bpy.ops.kinema.optimize_motion()


class TestKeeping:
    def test_generate_protects_both_takes(
        self, arm6, builder, modules, before, layout, monkeypatch
    ):
        import bpy

        wp = modules("ops.waypoints")
        _job(builder, arm6, TIGHT)
        generated_keys = arm6.kinema_generated_keys
        _optimize()
        assert arm6.kinema_generated_keys != generated_keys
        assert wp.replacement_range(arm6) is None
        copy = before.kept(arm6)
        assert copy[before.PROP_KEYS] == generated_keys
        assert before.play_before(arm6).done
        assert wp.replacement_range(arm6) is None
        path, index = wp.joint_channel(builder.joint_bones(arm6)[0])
        curve = next(
            c for bag in _kept_containers(before, copy) for c in bag
            if (c.data_path, c.array_index) == (path, index)
        )
        curve.keyframe_points.insert(11, 0.5)
        assert before.copy_changed(copy)
        assert wp.written_keys(arm6, FIRST, LAST) == arm6.kinema_generated_keys
        assert wp.replacement_range(arm6) == (FIRST, LAST)

        def state():
            anim = arm6.animation_data
            tracks = [(t.name, t.mute, t.is_solo, tuple(s.action for s in t.strips))
                      for t in anim.nla_tracks]
            return (anim.action, anim.action_slot, anim.use_nla, anim.use_tweak_mode,
                    tracks, _keys_by_slot(copy), _keys_by_slot(copy[before.PROP_FROM]))

        def cancel(operator, event, **options):
            assert "before Optimize" in options["message"]
            return {"CANCELLED"}

        original = state()
        context = SimpleNamespace(
            scene=bpy.context.scene, window_manager=SimpleNamespace(invoke_confirm=cancel)
        )
        monkeypatch.setattr(wp, "active_rig", lambda context: arm6)
        assert wp.KINEMA_OT_generate_motion.invoke(None, context, None) == {"CANCELLED"}
        assert state() == original
        assert before.playing_before(arm6) and before.kept(arm6) == copy
        assert "FINISHED" in bpy.ops.kinema.revert_optimize()
        assert arm6.kinema_generated_keys == generated_keys
        assert wp.replacement_range(arm6) == (FIRST, LAST)

    def test_optimize_keeps_the_job_as_it_was_once(self, arm6, builder, modules, before, layout):
        _job(builder, arm6, TIGHT)
        generated = _keys(_job_action(modules, arm6))
        _optimize()
        copy = before.kept(arm6)
        assert copy is not None and _copies(before) == [copy]
        assert copy.name == f"{arm6.name} Job (before Optimize)"
        assert copy.use_fake_user
        assert _keys(copy) == generated
        assert _keys(_job_action(modules, arm6)) != generated, "precondition: optimized"

        optimized = _keys(_job_action(modules, arm6))
        _optimize()
        again = before.kept(arm6)
        assert _copies(before) == [again]
        assert _keys(again) == optimized

    def test_generate_drops_it(self, arm6, builder, modules, before, layout):
        import bpy

        _job(builder, arm6, TIGHT)
        _optimize()
        assert before.kept(arm6) is not None
        assert "FINISHED" in bpy.ops.kinema.generate_motion()
        assert before.kept(arm6) is None
        assert _copies(before) == []

    @pytest.mark.parametrize("ends", ["refused", "abandoned"])
    def test_an_optimize_that_writes_nothing_leaves_it(
        self, arm6, builder, modules, before, ends
    ):
        import bpy

        optimize = modules("ops.optimize")
        _job(builder, arm6, TIGHT)
        _optimize()
        copy = before.kept(arm6)
        kept = _keys(copy)
        if ends == "refused":
            _retime(arm6, arm6.kinema_waypoints[1], 70)
            with pytest.raises(RuntimeError, match="Generate Motion again"):
                bpy.ops.kinema.optimize_motion()
        else:
            running = _operator(optimize, optimize.prepare(bpy.context, arm6), [])
            escape = type("Event", (), {"type": "ESC", "value": "PRESS"})()
            modal = optimize.KINEMA_OT_optimize_motion.modal
            assert modal(running, bpy.context, escape) == {"CANCELLED"}
        assert before.kept(arm6) == copy and _copies(before) == [copy]
        assert _keys(copy) == kept


class TestReverting:
    def test_it_plays_exactly_as_before_with_other_keys_kept(
        self, arm6, builder, modules, before, layout
    ):
        import bpy

        _job(builder, arm6, TIGHT)
        as_generated = _played(modules, builder, arm6)
        _optimize()
        assert _differs(_played(modules, builder, arm6), as_generated) > 1e-3, (
            "precondition: optimizing changed how it plays"
        )
        # Keys of the user's, after Optimize: on a channel it doesn't write, inside
        # the job, and on one it does, past the job's end.
        joint = builder.joint_bones(arm6)[0]
        joint.rotation_euler[0] = 0.0
        joint.keyframe_insert("rotation_euler", index=0, frame=80)
        joint.rotation_euler[1] = 0.25
        joint.keyframe_insert("rotation_euler", index=1, frame=LAST + 30)

        assert "FINISHED" in bpy.ops.kinema.revert_optimize()
        _assert_same(_played(modules, builder, arm6, range(FIRST, LAST + 1)), as_generated,
                     range(FIRST, LAST + 1))
        assert before.kept(arm6) is None and _copies(before) == []
        assert not arm6.kinema_optimized_job
        job = _keys(_job_action(modules, arm6))
        path = f'pose.bones["{joint.name}"].rotation_euler'
        assert [k[0] for k in job[(path, 0)]] == [(80.0, 0.0)]
        assert (LAST + 30.0, 0.25) in [k[0] for k in job[(path, 1)]]

    def test_it_puts_back_every_key_as_it_was(self, arm6, builder, modules, before, layout):
        """Not just how it plays: each key's handles and interpolation too."""
        import bpy

        _job(builder, arm6, TIGHT)
        generated = _keys(_job_action(modules, arm6))
        _optimize()
        assert "FINISHED" in bpy.ops.kinema.revert_optimize()
        assert _keys(_job_action(modules, arm6)) == generated


def _switch_curve(builder, action):
    """``action``'s curve on live IK's switch, or None."""
    curves = (
        [c for layer in action.layers for strip in layer.strips for bag in strip.channelbags
         for c in bag.fcurves]
        if action.layers else list(action.fcurves)
    )
    return next((c for c in curves if c.data_path == builder.PROP_IK_ENABLED), None)


class TestRevertingWhatsAround:
    """What Revert leaves alone, and where it refuses."""

    def test_back_and_elastic_keys_come_back_as_they_were(
        self, arm6, builder, modules, before, layout
    ):
        import bpy

        _job(builder, arm6, TIGHT)
        curve = modules("ops.ik").joint_curves(arm6)[builder.joint_bones(arm6)[1].name]
        back, elastic = curve.keyframe_points[0], curve.keyframe_points[1]
        assert FIRST <= back.co[0] < elastic.co[0] <= LAST, "precondition: inside the job"
        back.interpolation, back.easing, back.back = "BACK", "EASE_IN_OUT", 3.0
        elastic.interpolation, elastic.amplitude, elastic.period = "ELASTIC", 0.4, 2.5
        shaped = _keys(_job_action(modules, arm6))
        _optimize()
        assert "FINISHED" in bpy.ops.kinema.revert_optimize()
        assert _keys(_job_action(modules, arm6)) == shaped

    def test_a_renamed_robot_keeps_its_copy_and_a_duplicate_has_none(
        self, arm6, builder, modules, before
    ):
        import bpy

        _job(builder, arm6, TIGHT)
        generated = _keys(_job_action(modules, arm6))
        _optimize()
        arm6.name = "renamed"
        assert before.kept(arm6) is not None
        twin = arm6.copy()
        bpy.context.scene.collection.objects.link(twin)
        assert before.kept(twin) is None
        assert "FINISHED" in bpy.ops.kinema.revert_optimize()
        assert _keys(_job_action(modules, arm6)) == generated

    def test_switch_keys_beside_the_job_are_kept(self, arm6, builder, modules, before, layout):
        """Optimize keys the switch on the frame after the job, and nothing between."""
        import bpy

        _job(builder, arm6, TIGHT)
        _optimize()
        switch = _switch_curve(builder, _job_action(modules, arm6))
        assert switch is not None, "precondition: the job keys the switch"
        switch.keyframe_points.insert(LAST + 0.5, 1.0)
        assert "FINISHED" in bpy.ops.kinema.revert_optimize()
        switch = _switch_curve(builder, _job_action(modules, arm6))
        assert any(abs(p.co[0] - (LAST + 0.5)) < 1e-6 for p in switch.keyframe_points)

    def test_a_muted_switch_is_set_back_as_it_was(self, arm6, builder, modules, before):
        import bpy

        _job(builder, arm6, TIGHT)
        _switch_curve(builder, _job_action(modules, arm6)).mute = True
        arm6.kinema_ik_enabled = True
        _optimize()
        assert not arm6.kinema_ik_enabled, "precondition: Optimize set it off"
        assert "FINISHED" in bpy.ops.kinema.revert_optimize()
        assert arm6.kinema_ik_enabled

    def test_it_won_t_write_into_a_strip_of_yours_being_tweaked(
        self, arm6, builder, modules, before
    ):
        import bpy

        _job(builder, arm6, TIGHT)
        _optimize()
        copy = before.kept(arm6)
        anim = arm6.animation_data
        mine = bpy.data.actions.new("mine")
        joint = builder.joint_bones(arm6)[1]
        path = joint.path_from_id("rotation_euler")
        slot = mine.slots.new(id_type="OBJECT", name="mine")
        bag = mine.layers.new("Layer").strips.new(type="KEYFRAME").channelbag(slot, ensure=True)
        curve = bag.fcurves.new(path, index=1)
        curve.keyframe_points.insert(FIRST, 0.3)
        curve.keyframe_points.insert(LAST, 0.6)
        track = anim.nla_tracks.new()
        strip = track.strips.new("mine", FIRST, mine)
        strip.action_slot = slot
        anim.nla_tracks.active = track
        strip.select = True
        anim.use_tweak_mode = True
        assert anim.action == mine, "precondition: tweaking a strip of the user's"
        untouched = _keys(mine)

        assert bpy.ops.kinema.revert_optimize() == {"CANCELLED"}
        assert _keys(mine) == untouched
        assert before.kept(arm6) == copy
        anim.use_tweak_mode = False

    @pytest.mark.parametrize("kept", ["slot recorded", "kept before it was recorded"])
    def test_it_won_t_write_into_the_job_s_action_in_a_slot_of_yours(
        self, arm6, builder, modules, before, layout, kept
    ):
        """A strip of the user's showing the job's own action, in another slot."""
        import bpy

        _job(builder, arm6, TIGHT)
        _optimize()
        copy = before.kept(arm6)
        if kept != "slot recorded":
            del copy[before.PROP_FROM_SLOT]
        anim = arm6.animation_data
        job = _job_action(modules, arm6)
        joint = builder.joint_bones(arm6)[1]
        path = joint.path_from_id("rotation_euler")
        slot = job.slots.new(id_type="OBJECT", name="mine")
        curve = job.layers[0].strips[0].channelbag(slot, ensure=True).fcurves.new(path, index=1)
        curve.keyframe_points.insert(FIRST, 0.3)
        curve.keyframe_points.insert(LAST, 0.6)
        track = anim.nla_tracks.new()
        strip = track.strips.new("mine", FIRST, job)
        strip.action_slot = slot
        anim.nla_tracks.active = track
        strip.select = True
        anim.use_tweak_mode = True
        assert anim.action == job and anim.action_slot == slot, (
            "precondition: tweaking the job's action, in the user's slot"
        )
        untouched = _keys_by_slot(job)

        assert bpy.ops.kinema.revert_optimize() == {"CANCELLED"}
        assert _keys_by_slot(job) == untouched
        assert before.kept(arm6) == copy
        anim.use_tweak_mode = False

    def test_a_copy_kept_before_its_slot_was_recorded_still_reverts(
        self, arm6, builder, modules, before, layout
    ):
        import bpy

        _job(builder, arm6, TIGHT)
        generated = _keys(_job_action(modules, arm6))
        _optimize()
        del before.kept(arm6)[before.PROP_FROM_SLOT]
        assert "FINISHED" in bpy.ops.kinema.revert_optimize()
        assert _keys(_job_action(modules, arm6)) == generated

    def test_a_job_that_no_longer_plans_is_reverted_and_said_unchecked(
        self, arm6, builder, modules, before, monkeypatch
    ):
        import bpy

        wp = modules("ops.waypoints")
        _job(builder, arm6, TIGHT)
        generated = _keys(_job_action(modules, arm6))
        _optimize()
        assert len(arm6.kinema_motion_check), "precondition: Optimize checked the job"

        def unplanned(rig):
            raise modules("rig.waypoints").WaypointError("a waypoint is gone")

        monkeypatch.setattr(wp, "job_plan", unplanned)
        outcome = before.revert(bpy.context, arm6)
        assert outcome.done and outcome.level == "WARNING"
        assert "not checked: a waypoint is gone" in outcome.message
        assert not len(arm6.kinema_motion_check)
        assert _keys(_job_action(modules, arm6)) == generated

    def test_free_handles_of_keys_either_side_keep_their_shape(
        self, arm6, builder, modules, before, layout
    ):
        """Hand keys either side of the job, with free handles: putting keys back
        between them doesn't reshape theirs."""
        import bpy

        _job(builder, arm6, TIGHT)
        _optimize()
        bone = builder.joint_bones(arm6)[1]
        curve = modules("ops.ik").joint_curves(arm6)[bone.name]
        for frame, value in ((FIRST - 10, 0.1), (LAST + 10, -0.2)):
            point = curve.keyframe_points.insert(frame, value)
            point.interpolation = "BEZIER"
            point.handle_left_type = point.handle_right_type = "FREE"
            point.handle_left = (frame - 2, value + 0.5)
            point.handle_right = (frame + 2, value - 0.3)
        curve.update()
        outside = {
            p.co[0]: (*p.handle_left, *p.handle_right)
            for p in curve.keyframe_points if not FIRST <= p.co[0] <= LAST
        }
        assert len(outside) == 2, "precondition: one key either side"

        assert "FINISHED" in bpy.ops.kinema.revert_optimize()
        curve = modules("ops.ik").joint_curves(arm6)[bone.name]
        after = {
            p.co[0]: (*p.handle_left, *p.handle_right)
            for p in curve.keyframe_points if not FIRST <= p.co[0] <= LAST
        }
        assert after.keys() == outside.keys()
        for frame, handles in outside.items():
            assert after[frame] == pytest.approx(handles, abs=1e-6), frame

    def test_a_job_it_can_t_measure_isn_t_reported_within_every_limit(
        self, arm6, builder, modules, before, monkeypatch
    ):
        import bpy

        _job(builder, arm6, TIGHT)
        _optimize()
        monkeypatch.setattr(modules("ops.waypoints"), "check_job", lambda *a, **k: None)
        outcome = before.revert(bpy.context, arm6)
        assert outcome.done
        assert "not checked" in outcome.message
        assert "within every limit" not in outcome.message


class TestPlayingBefore:
    def test_it_plays_the_kept_job_then_the_optimized_one_exactly(
        self, arm6, builder, modules, before, layout
    ):
        import bpy

        _job(builder, arm6, TIGHT)
        as_generated = _played(modules, builder, arm6)
        _optimize()
        optimized = _played(modules, builder, arm6)
        assert _differs(optimized, as_generated) > 1e-3, "precondition: optimized"
        job = _keys(_job_action(modules, arm6))
        copy = _keys(before.kept(arm6))

        assert "FINISHED" in bpy.ops.kinema.play_before_optimize()
        assert before.playing_before(arm6)
        _assert_same(_played(modules, builder, arm6), as_generated)
        assert "FINISHED" in bpy.ops.kinema.play_before_optimize()
        assert not before.playing_before(arm6)
        _assert_same(_played(modules, builder, arm6), optimized)
        assert _keys(_job_action(modules, arm6)) == job
        assert _keys(before.kept(arm6)) == copy

    def test_an_unkeyed_switch_is_set_as_it_was_while_it_plays(
        self, arm6, builder, modules, before, layout
    ):
        """Optimize sets an unkeyed switch off; the job before it played with it on."""
        import bpy

        _job(builder, arm6, TIGHT)
        job = _job_action(modules, arm6)
        switch = _switch_curve(builder, job)
        for container in modules("ops.ik").own_fcurve_containers(arm6):
            if switch in list(container):
                container.remove(switch)
        arm6.kinema_ik_enabled = True
        as_generated = _played(modules, builder, arm6)
        _optimize()
        assert not arm6.kinema_ik_enabled, "precondition: Optimize set it off"
        optimized = _played(modules, builder, arm6)

        assert "FINISHED" in bpy.ops.kinema.play_before_optimize()
        assert arm6.kinema_ik_enabled
        _assert_same(_played(modules, builder, arm6), as_generated)
        assert "FINISHED" in bpy.ops.kinema.play_before_optimize()
        assert not arm6.kinema_ik_enabled
        _assert_same(_played(modules, builder, arm6), optimized)

    def test_a_joint_the_kept_job_doesn_t_key_doesn_t_follow_the_optimized_one(
        self, arm6, builder, modules, before, layout
    ):
        """Its curve removed after Generate, Optimize keys it: the job before
        Optimize didn't move it, so while that plays it mustn't move."""
        import bpy

        ik = modules("ops.ik")
        _job(builder, arm6, TIGHT)
        bone = builder.joint_bones(arm6)[2]
        # Live IK off, and nothing keying it: only curves move the joints.
        switch = _switch_curve(builder, _job_action(modules, arm6))
        curve = ik.joint_curves(arm6)[bone.name]
        for container in ik.own_fcurve_containers(arm6):
            for removed in (switch, curve):
                if removed in list(container):
                    container.remove(removed)
        arm6.kinema_ik_enabled = False
        assert bone.name not in ik.joint_curves(arm6), "precondition: nothing keys it"
        _optimize()
        assert bone.name in ik.joint_curves(arm6), "precondition: Optimize keyed it"
        assert len({round(v[2], 9) for v in _played(modules, builder, arm6).values()}) > 1, (
            "precondition: optimized, it moves"
        )

        assert "FINISHED" in bpy.ops.kinema.play_before_optimize()
        played = _played(modules, builder, arm6)
        assert len({round(v[2], 9) for v in played.values()}) == 1
        assert "FINISHED" in bpy.ops.kinema.play_before_optimize()

    @pytest.mark.parametrize("then", ["an operator", "Play Before again"])
    def test_an_unkeyed_switch_is_set_back_when_the_copy_is_stopped_by_hand(
        self, arm6, builder, modules, before, layout, then
    ):
        """The copy taken off by hand, not with the toggle: the next operator still
        sets the switch back as Optimize left it, and unmutes the job's strips; so
        does turning it off after playing it again."""
        import bpy

        _job(builder, arm6, TIGHT)
        switch = _switch_curve(builder, _job_action(modules, arm6))
        for container in modules("ops.ik").own_fcurve_containers(arm6):
            if switch in list(container):
                container.remove(switch)
        arm6.kinema_ik_enabled = True
        _optimize()
        assert not arm6.kinema_ik_enabled, "precondition: Optimize set it off"
        optimized = _played(modules, builder, arm6)
        assert "FINISHED" in bpy.ops.kinema.play_before_optimize()
        assert arm6.kinema_ik_enabled, "precondition: on while the copy plays"
        anim = arm6.animation_data
        if layout == "NLA strips":
            anim.nla_tracks.remove(before._track(arm6))
        else:
            anim.action = before.kept(arm6)[before.PROP_OVER]
        assert not before.playing_before(arm6), "precondition: stopped by hand"

        if then == "an operator":
            assert "FINISHED" in bpy.ops.kinema.check_motion()
        else:
            assert "FINISHED" in bpy.ops.kinema.play_before_optimize()
            assert before.playing_before(arm6), "precondition: playing again"
            assert "FINISHED" in bpy.ops.kinema.play_before_optimize()
        assert not arm6.kinema_ik_enabled
        _assert_same(_played(modules, builder, arm6), optimized)

    @pytest.mark.parametrize("refused", ["a strip tweaked", "a track soloed"])
    def test_a_refused_play_before_still_unmutes_what_a_copy_taken_off_left(
        self, arm6, builder, modules, before, monkeypatch, refused
    ):
        import bpy

        monkeypatch.setattr(modules("prefs").get_prefs(), "job_as_strips", True)
        strips = modules("ops.strips")
        _job(builder, arm6, TIGHT)
        _optimize()
        assert "FINISHED" in bpy.ops.kinema.play_before_optimize()
        anim = arm6.animation_data
        anim.nla_tracks.remove(before._track(arm6))
        jobs = strips._job_tracks(arm6)
        assert all(job.mute for job in jobs), "precondition: left muted"
        if refused == "a strip tweaked":
            anim.nla_tracks.active = jobs[0]
            jobs[0].strips[0].select = True
            anim.use_tweak_mode = True
            assert anim.use_tweak_mode, "precondition: tweaking"
        else:
            jobs[-1].is_solo = True
        try:
            assert bpy.ops.kinema.play_before_optimize() == {"CANCELLED"}
            assert not before.playing_before(arm6)
            assert not any(job.mute for job in strips._job_tracks(arm6))
        finally:
            anim.use_tweak_mode = False
            for track in anim.nla_tracks:
                track.is_solo = False

    def test_on_strips_job_tracks_renamed_meanwhile_are_unmuted(
        self, arm6, builder, modules, before, monkeypatch
    ):
        import bpy

        monkeypatch.setattr(modules("prefs").get_prefs(), "job_as_strips", True)
        _job(builder, arm6, TIGHT)
        _optimize()
        optimized = _played(modules, builder, arm6)
        assert "FINISHED" in bpy.ops.kinema.play_before_optimize()
        jobs = modules("ops.strips")._job_tracks(arm6)
        assert jobs and all(job.mute for job in jobs), "precondition: muted"
        positions = before.kept(arm6)[before.PROP_MUTED]
        assert list(map(int, positions.split(","))) == list(range(len(jobs)))
        arm6.kinema_job_action.name += " renamed"
        for job in jobs:
            job.name += " renamed"
            for strip in job.strips:
                strip.name += " renamed"
        assert "FINISHED" in bpy.ops.kinema.play_before_optimize()
        assert not any(job.mute for job in modules("ops.strips")._job_tracks(arm6))
        _assert_same(_played(modules, builder, arm6), optimized)

    def test_off_it_goes_back_to_the_slot_that_played(self, arm6, builder, modules, before):
        import bpy

        assert not modules("prefs").get_prefs().job_as_strips, "precondition: in the action"
        _job(builder, arm6, TIGHT)
        _optimize()
        anim = arm6.animation_data
        job = anim.action
        other = job.slots.new(id_type="OBJECT", name="Other")
        anim.action_slot = other
        assert "FINISHED" in bpy.ops.kinema.play_before_optimize()
        assert anim.action == before.kept(arm6)
        assert "FINISHED" in bpy.ops.kinema.play_before_optimize()
        assert anim.action == job and anim.action_slot == other

    @pytest.mark.parametrize("how", ["NLA off", "a track soloed"])
    def test_on_strips_it_refuses_where_its_track_wouldn_t_play(
        self, arm6, builder, modules, before, monkeypatch, how
    ):
        import bpy

        monkeypatch.setattr(modules("prefs").get_prefs(), "job_as_strips", True)
        _job(builder, arm6, TIGHT)
        _optimize()
        anim = arm6.animation_data
        if how == "NLA off":
            anim.use_nla = False
        else:
            anim.nla_tracks[0].is_solo = True
        assert bpy.ops.kinema.play_before_optimize() == {"CANCELLED"}
        assert not before.playing_before(arm6)

    def test_on_strips_it_plays_over_all_the_job_s_strips_cover(
        self, arm6, builder, modules, before, monkeypatch
    ):
        import bpy

        monkeypatch.setattr(modules("prefs").get_prefs(), "job_as_strips", True)
        _job(builder, arm6, TIGHT)
        _optimize()
        assert "FINISHED" in bpy.ops.kinema.play_before_optimize()
        track = next(t for t in arm6.animation_data.nla_tracks if t.name == before.TRACK)
        low, high = modules("ops.strips")._reach(before.kept(arm6))
        assert (track.strips[0].frame_start, track.strips[0].frame_end) == (low, high)
        scene = bpy.context.scene
        assert low <= scene.frame_start and high >= scene.frame_end

    @pytest.mark.parametrize("operator", ["generate", "check", "optimize", "bake", "revert"])
    def test_an_operator_on_the_job_turns_it_off_first(
        self, arm6, builder, modules, before, layout, operator
    ):
        import bpy

        optimize = modules("ops.optimize")
        _job(builder, arm6, TIGHT)
        generated = _keys(_job_action(modules, arm6))
        _optimize()
        optimized = _keys(_job_action(modules, arm6))
        if operator == "optimize":
            # Where the solve starts from: the job as optimized.
            reference = optimize.prepare(bpy.context, arm6).problem.q_init
        assert "FINISHED" in bpy.ops.kinema.play_before_optimize()
        assert before.playing_before(arm6), "precondition: on"

        if operator == "generate":
            assert "FINISHED" in bpy.ops.kinema.generate_motion()
        elif operator == "check":
            arm6.kinema_motion_check.clear()
            assert "FINISHED" in bpy.ops.kinema.check_motion()
            assert len(arm6.kinema_motion_check), "checked"
            # The optimized job's check, which says how many frames a move needs.
            assert arm6.kinema_optimized_job
        elif operator == "optimize":
            read = optimize.prepare(bpy.context, arm6).problem.q_init
            assert read == pytest.approx(reference, abs=1e-9)
            assert "FINISHED" in bpy.ops.kinema.play_before_optimize()
            _optimize()
            # What it kept is the job it optimized, not the copy that played.
            assert _keys(before.kept(arm6)) == optimized
        elif operator == "bake":
            assert "FINISHED" in bpy.ops.kinema.bake_ik(frame_start=FIRST, frame_end=LAST)
        else:
            assert "FINISHED" in bpy.ops.kinema.revert_optimize()
            # Reverted in the job, not in the copy that played.
            assert _keys(_job_action(modules, arm6)) == generated
        assert not before.playing_before(arm6)
        track = before.TRACK
        assert all(t.name != track for t in arm6.animation_data.nla_tracks)

    def test_a_refused_generate_turns_it_off_and_keeps_the_copy(
        self, arm6, builder, modules, before, layout
    ):
        import bpy

        _job(builder, arm6, TIGHT)
        _optimize()
        copy = before.kept(arm6)
        assert "FINISHED" in bpy.ops.kinema.play_before_optimize()
        # Into the motion before it: overlapping motions are refused.
        arm6.kinema_motions[1].frame_start = 30
        # A warning, which the user can fix: cancelled, not an error.
        assert bpy.ops.kinema.generate_motion() == {"CANCELLED"}
        assert not before.playing_before(arm6)
        assert before.kept(arm6) == copy

    def test_keys_made_by_hand_while_it_plays_go_into_the_copy(
        self, arm6, builder, modules, before, monkeypatch
    ):
        """With the job in the active action, the copy is the active action meanwhile."""
        import bpy

        monkeypatch.setattr(modules("prefs").get_prefs(), "job_as_strips", False)
        _job(builder, arm6, TIGHT)
        _optimize()
        job = _keys(_job_action(modules, arm6))
        assert "FINISHED" in bpy.ops.kinema.play_before_optimize()
        joint = builder.joint_bones(arm6)[0]
        joint.keyframe_insert("rotation_euler", index=0, frame=40)
        path = (f'pose.bones["{joint.name}"].rotation_euler', 0)
        assert path in _keys(before.kept(arm6))
        assert "FINISHED" in bpy.ops.kinema.play_before_optimize()
        assert _keys(_job_action(modules, arm6)) == job


def test_the_panel_offers_both_once_a_job_is_kept(arm6, builder, addon):
    import importlib

    import bpy

    from .test_sidebar import _drawn

    panel = importlib.import_module(f"{addon.__name__}.ui.panel")
    _job(builder, arm6, TIGHT)
    drawn = _drawn(panel.KINEMA_PT_motions, bpy.context)
    assert ("operator", "kinema.revert_optimize") not in drawn
    _optimize()
    drawn = _drawn(panel.KINEMA_PT_motions, bpy.context)
    assert ("operator", "kinema.revert_optimize") in drawn
    assert ("operator", "kinema.play_before_optimize") in drawn
