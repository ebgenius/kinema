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
             p.handle_left_type, p.handle_right_type)
            for p in curve.keyframe_points
        ]
        for curve in curves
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
            bpy.ops.kinema.check_motion()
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
