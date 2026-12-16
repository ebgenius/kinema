"""Trace Tool. Needs a real ``bpy``; the trace after Optimize Motion needs JAX too.

The claims worth holding onto:
- a trace is the tool as playback shows it, on every frame, in the tool's own
  frame: to 0.001 mm, before and after Optimize Motion;
- its rotation keys are quaternions that never change sign between frames;
- its speed and acceleration curves agree with its own positions;
- every joint's value is playback's on every frame, and its speed and
  acceleration agree with it, in radians or, for a prismatic joint, metres;
- it keeps its keys and its path when the job changes;
- each trace has its own colour, and removing one removes its empty and its keys;
- Optimize Motion, with Trace Before and After on, leaves one trace of the job as
  it played before and one as it plays after, and the next replaces them in
  place, their colours and places kept, with traces made by hand left alone;
- with it off, or with Optimize refused, abandoned or writing nothing because the
  job changed meanwhile, no trace is added or replaced.

The job is ``test_optimize``'s: arm6 at 30 fps, Joint, Joint, Linear, Joint over
frames 1, 61, 121 and 166, every joint at 1.5 rad/s and 6 rad/s².
"""

from __future__ import annotations

import importlib
import math

import numpy as np
import pytest

from ..conftest import requires_bpy
from . import test_optimize
from .test_optimize import TIGHT, _job, _operator, _retime
from .test_optimize import _keys as _joint_keys
from .test_sidebar import _drawn

# test_optimize's fixtures, under their own names: its arm6, limited as its jobs need.
arm6, builder, modules = test_optimize.arm6, test_optimize.builder, test_optimize.modules

pytestmark = requires_bpy

#: The linear move's frames: arrived at on its first, left on its last.
LINE = (TIGHT[1], TIGHT[2])


@pytest.fixture
def trace(addon):
    return importlib.import_module(f"{addon.__name__}.ops.trace")


@pytest.fixture
def job(arm6, builder):
    import bpy

    _job(builder, arm6, TIGHT)
    scene = bpy.context.scene
    scene.frame_start, scene.frame_end = TIGHT[0], TIGHT[-1]
    return arm6


@pytest.fixture
def rail6(addon, builder, fixture_dir, clean_scene):
    """rail6: a prismatic rail under six revolute joints, and no live IK to move them."""
    import bpy

    assert "FINISHED" in bpy.ops.kinema.build_robot(filepath=str(fixture_dir / "rail6.urdf"))
    rig = next(o for o in bpy.data.objects if builder.is_kinema_rig(o))
    bpy.context.view_layer.objects.active = rig
    rig.select_set(True)
    return rig


def _traced(trace, rig):
    import bpy

    before = set(bpy.data.objects)
    assert "FINISHED" in bpy.ops.kinema.trace_tool()
    (made,) = set(bpy.data.objects) - before
    assert made.kinema_trace_of == rig
    return made


def _played(builder, rig, frames):
    """The tool's world pose on each of ``frames`` as playback shows it."""
    import bpy

    poses = {}
    tool = rig.pose.bones[builder.tool_bone_name(rig)]
    for frame in frames:
        bpy.context.scene.frame_set(frame)
        poses[frame] = np.array(rig.matrix_world @ tool.matrix @ builder.BONE_TO_TOOL)
    return poses


def _trace_poses(empty, frames):
    import bpy

    poses = {}
    for frame in frames:
        bpy.context.scene.frame_set(frame)
        poses[frame] = np.array(empty.matrix_world)
    return poses


def _assert_matches_playback(builder, rig, empty):
    frames = range(TIGHT[0], TIGHT[-1] + 1)
    played, traced = _played(builder, rig, frames), _trace_poses(empty, frames)
    for frame in frames:
        a, b = played[frame], traced[frame]
        assert np.linalg.norm(a[:3, 3] - b[:3, 3]) < 1e-6, frame
        # The tool's axes, its Z out of the tool, not the bone's: each within
        # 1e-5 rad of playback's. Compared directly, since an acos of float32
        # matrices can't tell anything under about 5e-4 rad from none.
        assert np.abs(a[:3, :3] - b[:3, :3]).max() < 1e-5, frame


def _assert_rates_agree(empty, name, value, frames):
    """Joint ``name``'s traced speed and acceleration on ``frames``, against its own
    traced ``value`` keys: over the frame before, and from the frames either side.
    Returns its speed keys."""
    import bpy

    fps = bpy.context.scene.render.fps
    keyed = _keys(empty, f'["{name} {value}"]')
    speed = _keys(empty, f'["{name} Speed"]')
    acceleration = _keys(empty, f'["{name} Acceleration"]')
    # A key on every frame the value has, the first and last included.
    assert set(speed) == set(acceleration) == set(keyed), name
    assert {frames[0] - 1, frames[-1] + 1} <= set(keyed), name
    for frame in frames:
        moved = abs(keyed[frame] - keyed[frame - 1]) * fps
        assert speed[frame] == pytest.approx(moved, abs=1e-4), (name, frame)
        change = abs(keyed[frame + 1] - 2.0 * keyed[frame] + keyed[frame - 1]) * fps**2
        assert acceleration[frame] == pytest.approx(change, abs=1e-2), (name, frame)
    return speed


def _keys(empty, path, index=0):
    anim = empty.animation_data
    bag = anim.action.layers[0].strips[0].channelbag(anim.action_slot)
    curve = bag.fcurves.find(path, index=index)
    assert curve is not None, path
    return {int(p.co[0]): p.co[1] for p in curve.keyframe_points}


class TestTracing:
    def test_a_trace_is_the_tool_as_playback_shows_it(self, job, builder, trace):
        empty = _traced(trace, job)

        _assert_matches_playback(builder, job, empty)
        assert empty.rotation_mode == "QUATERNION"
        assert empty.parent is None
        frames = list(range(TIGHT[0], TIGHT[-1] + 1))
        path = empty.motion_path
        assert path is not None and len(path.points) == len(frames)
        assert path.use_custom_color
        assert tuple(path.color) == pytest.approx(tuple(path.color_post))
        shown = empty.animation_visualization.motion_path
        assert not (shown.show_keyframe_highlight or shown.show_keyframe_numbers)

    def test_its_quaternions_keep_their_sign_where_the_tools_would_flip(
        self, job, builder, trace
    ):
        """The robot turned 150° about Z: twice along the job, the quaternion of the
        tool's world pose changes sign between frames, though the tool barely turns."""
        import bpy
        from mathutils import Matrix

        job.rotation_euler[2] = math.radians(150.0)
        bpy.context.view_layer.update()
        frames = list(range(TIGHT[0], TIGHT[-1] + 1))
        played = _played(builder, job, frames)
        raw = [Matrix(played[f].tolist()).to_quaternion() for f in frames]
        assert any(a.dot(b) < 0.0 for a, b in zip(raw, raw[1:], strict=False)), (
            "precondition: the tool's quaternion flips sign somewhere"
        )

        empty = _traced(trace, job)
        keyed = np.array([
            [_keys(empty, "rotation_quaternion", i)[f] for i in range(4)] for f in frames
        ])
        assert (np.sum(keyed[1:] * keyed[:-1], axis=1) > 0.99).all(), (
            "a quaternion key changed sign between frames"
        )
        _assert_matches_playback(builder, job, empty)

    def test_its_speeds_agree_with_its_positions(self, job, trace):
        import bpy

        empty = _traced(trace, job)
        fps = bpy.context.scene.render.fps
        frames = range(TIGHT[0], TIGHT[-1] + 1)
        where = np.array([[_keys(empty, "location", i)[f] for i in range(3)] for f in frames])
        speed, acceleration = _keys(empty, '["Speed"]'), _keys(empty, '["Acceleration"]')
        assert sorted(speed) == list(frames) == sorted(acceleration)
        # From the frame before, and the frames either side: each frame inside.
        for row, frame in enumerate(frames[1:-1], 1):
            moved = np.linalg.norm(where[row] - where[row - 1]) * fps
            assert speed[frame] == pytest.approx(moved, abs=1e-5), frame
            change = np.linalg.norm(where[row + 1] - 2.0 * where[row] + where[row - 1]) * fps**2
            assert acceleration[frame] == pytest.approx(change, abs=1e-3), frame
        # The line's steady speed, and the hard change entering it.
        along = [speed[f] for f in range(LINE[0] + 1, LINE[1] + 1)]
        # Steady to live IK's tolerance on the line, a few microns a frame.
        assert max(along) - min(along) < 1e-3
        assert along[0] == pytest.approx(0.129, abs=1e-3)
        assert acceleration[LINE[0]] > 5.0
        turning = _keys(empty, '["Angular Speed"]')
        assert max(turning.values()) > 0.1, "precondition: the tool turns on the joint moves"

    def test_it_records_every_joint_as_playback_has_it(self, job, builder, modules, trace):
        """Each joint's value on every frame, as it plays: on the linear move too,
        which live IK drives and no joint's keys cover."""
        import bpy

        ik, velocity = modules("ops.ik"), modules("ops.velocity")
        inside = range(LINE[0] + 1, LINE[1])
        for curve in ik.joint_curves(job).values():
            keyed = {int(point.co[0]) for point in curve.keyframe_points}
            assert not keyed & set(inside), "precondition: nothing keys the line"
        empty = _traced(trace, job)
        bones = builder.joint_bones(job)
        names = [bone.bone[builder.PROP_JOINT_NAME] for bone in bones]
        frames = range(TIGHT[0], TIGHT[-1] + 1)
        recorded = {name: _keys(empty, f'["{name} Angle"]') for name in names}
        moved = 0.0
        for frame in frames:
            bpy.context.scene.frame_set(frame)
            for name, bone in zip(names, bones, strict=True):
                assert recorded[name][frame] == pytest.approx(
                    velocity.joint_value(bone), abs=1e-6
                ), (name, frame)
        for name in names:
            assert sorted(recorded[name]) == list(frames), name
            moved = max(moved, abs(recorded[name][LINE[1]] - recorded[name][LINE[0]]))
        assert moved > 0.1, "precondition: the line moves the joints"
        ui = empty.id_properties_ui(f"{names[1]} Angle").as_dict()
        assert ui["subtype"] == "ANGLE" and "in rad" in ui["description"]
        assert "in rad/s²" in empty.id_properties_ui(f"{names[1]} Acceleration").as_dict()[
            "description"
        ]

    def test_its_joint_rates_agree_with_its_joint_values(self, job, builder, trace):
        empty = _traced(trace, job)
        fastest = 0.0
        for bone in builder.joint_bones(job):
            name = bone.bone[builder.PROP_JOINT_NAME]
            speed = _assert_rates_agree(empty, name, "Angle", range(TIGHT[0] + 1, TIGHT[-1]))
            assert max(speed.values()) > 0.05, f"precondition: {name} moves"
            fastest = max(fastest, *speed.values())
        assert fastest > 0.2, "precondition: a joint moves fast enough to tell"

    def test_its_property_curves_take_its_colour(self, job, trace):
        """The tool's rates and the joints' take the trace's colour, so two traces'
        tell apart; its location and rotation keep Blender's colour an axis."""
        empty = _traced(trace, job)
        empty.kinema_trace_colour = (0.2, 0.3, 0.4)
        anim = empty.animation_data
        bag = anim.action.layers[0].strips[0].channelbag(anim.action_slot)
        properties = [c for c in bag.fcurves if c.data_path.startswith('["')]
        assert len(properties) == 4 + 3 * 6
        for curve in properties:
            assert curve.color_mode == "CUSTOM", curve.data_path
            assert tuple(curve.color) == pytest.approx((0.2, 0.3, 0.4)), curve.data_path
        located = bag.fcurves.find("location", index=0)
        assert located.color_mode != "CUSTOM"

    def test_a_new_trace_colours_its_curves_from_the_start(self, job, trace):
        empty = _traced(trace, job)
        second = _traced(trace, job)
        for made in (empty, second):
            anim = made.animation_data
            bag = anim.action.layers[0].strips[0].channelbag(anim.action_slot)
            properties = [c for c in bag.fcurves if c.data_path.startswith('["')]
            assert len(properties) == 4 + 3 * 6
            for curve in properties:
                assert curve.color_mode == "CUSTOM", (made.name, curve.data_path)
                assert tuple(curve.color) == pytest.approx(tuple(made.kinema_trace_colour)), (
                    made.name, curve.data_path
                )
        assert tuple(empty.kinema_trace_colour) != pytest.approx(tuple(second.kinema_trace_colour))

    def test_a_prismatic_joint_is_traced_in_metres(
        self, rail6, builder, modules, trace, monkeypatch
    ):
        """rail6's rail: its position, speed and acceleration in m, m/s and m/s², with
        Blender's units for them, and no Angle."""
        import bpy

        velocity = modules("ops.velocity")
        rail = next(
            b for b in builder.joint_bones(rail6) if b.bone[builder.PROP_JOINT_NAME] == "rail"
        )
        assert rail.bone[builder.PROP_JOINT_TYPE] == "prismatic", "precondition"
        rail.keyframe_insert("location", index=1, frame=1)
        rail.location[1] = 0.6
        rail.keyframe_insert("location", index=1, frame=21)
        scene = bpy.context.scene
        # Put back after: later tests measure from the scene's range.
        monkeypatch.setattr(scene, "frame_start", 1)
        monkeypatch.setattr(scene, "frame_end", 21)
        empty = _traced(trace, rail6)

        position = _keys(empty, '["rail Position"]')
        for frame in range(1, 22):
            scene.frame_set(frame)
            assert position[frame] == pytest.approx(velocity.joint_value(rail), abs=1e-6), frame
        assert position[21] - position[1] == pytest.approx(0.6, abs=1e-6), "precondition: it slides"
        speed = _assert_rates_agree(empty, "rail", "Position", range(2, 21))
        assert max(speed.values()) > 0.5, "precondition: the rail moves"
        assert "rail Angle" not in empty.keys()

        for kind, unit, subtype in (
            ("Position", "in m", "DISTANCE"),
            ("Speed", "in m/s", "VELOCITY"),
            ("Acceleration", "in m/s²", "ACCELERATION"),
        ):
            ui = empty.id_properties_ui(f"rail {kind}").as_dict()
            assert ui["subtype"] == subtype, kind
            assert ui["description"].endswith(unit), kind

    def test_any_joint_name_makes_properties_blender_takes(
        self, rail6, builder, modules, trace, monkeypatch
    ):
        """A joint named like a tool rate, one with a quote and a backslash, and two
        too long for Blender that start the same: each gets its own three
        properties, its curves reach them, and the tool's rates are its own."""
        import bpy

        velocity = modules("ops.velocity")
        bones = builder.joint_bones(rail6)
        long = "x" * 60
        renamed = {"joint1": "Angular", "joint2": 'a"b\\c', "joint3": long, "joint4": long + "y"}
        for bone in bones:
            joint = bone.bone[builder.PROP_JOINT_NAME]
            if joint in renamed:
                bone.bone[builder.PROP_JOINT_NAME] = renamed[joint]
        quoted = next(b for b in bones if b.bone[builder.PROP_JOINT_NAME] == 'a"b\\c')
        quoted.keyframe_insert("rotation_euler", index=1, frame=1)
        quoted.rotation_euler[1] = 0.5
        quoted.keyframe_insert("rotation_euler", index=1, frame=11)
        scene = bpy.context.scene
        monkeypatch.setattr(scene, "frame_start", 1)
        monkeypatch.setattr(scene, "frame_end", 11)
        empty = _traced(trace, rail6)

        names = [key for key in empty.keys() if isinstance(empty[key], float)]
        assert len(names) == len(set(names)) == 4 + 3 * len(bones)
        assert all(len(name.encode()) <= 63 for name in names)
        # The tool's rates keep their names and descriptions; the joint has its own.
        assert empty.id_properties_ui("Angular Speed").as_dict()["description"].startswith(
            "The traced tool's"
        )
        assert empty.id_properties_ui("Angular 2 Speed").as_dict()["description"].startswith(
            "Angular's"
        )
        longs = [n for n in names if n.startswith("x") and n.endswith(" Angle")]
        assert len(longs) == 2
        described = {empty.id_properties_ui(n).as_dict()["description"] for n in longs}
        assert described == {
            f"{long}'s angle as traced, in rad", f"{long}y's angle as traced, in rad"
        }

        anim = empty.animation_data
        bag = anim.action.layers[0].strips[0].channelbag(anim.action_slot)
        properties = [c for c in bag.fcurves if c.data_path.startswith('["')]
        assert len(properties) == len(names)
        for curve in properties:
            empty.path_resolve(curve.data_path)  # raises where the path is malformed
        path = f'["{bpy.utils.escape_identifier(quoted.bone[builder.PROP_JOINT_NAME])} Angle"]'
        angle = {int(p.co[0]): p.co[1] for p in bag.fcurves.find(path).keyframe_points}
        for frame in range(1, 12):
            scene.frame_set(frame)
            assert angle[frame] == pytest.approx(velocity.joint_value(quoted), abs=1e-6), frame
        assert angle[11] - angle[1] == pytest.approx(0.5, abs=1e-6), "precondition: it turns"

    def test_joint_speeds_and_accelerations_never_go_below_zero(self, job, builder, trace):
        """They are magnitudes; a joint's value can go either way."""
        empty = _traced(trace, job)
        name = builder.joint_bones(job)[0].bone[builder.PROP_JOINT_NAME]
        assert empty.id_properties_ui(f"{name} Speed").as_dict()["min"] == 0.0
        assert empty.id_properties_ui(f"{name} Acceleration").as_dict()["min"] == 0.0
        assert empty.id_properties_ui(f"{name} Angle").as_dict()["min"] < -1e30

    def test_it_keeps_its_keys_when_the_job_changes(self, job, builder, trace):
        import bpy

        empty = _traced(trace, job)
        kept = {i: _keys(empty, "location", i) for i in range(3)}
        job.kinema_motions[-1].move = "LINEAR"
        assert "FINISHED" in bpy.ops.kinema.generate_motion()
        played = _played(builder, job, [140])[140]
        assert np.linalg.norm(played[:3, 3] - _trace_poses(empty, [140])[140][:3, 3]) > 1e-3, (
            "precondition: the job changed where the tool is"
        )
        assert {i: _keys(empty, "location", i) for i in range(3)} == kept
        assert empty.motion_path is not None

    def test_each_trace_has_its_own_colour_and_removing_one_removes_it(self, job, trace):
        import bpy

        first, second = _traced(trace, job), _traced(trace, job)
        assert first.name != second.name
        assert tuple(first.motion_path.color) != tuple(second.motion_path.color)
        assert trace.traces_of(bpy.context.scene, job) == [first, second]

        name, action = first.name, first.animation_data.action.name
        assert "FINISHED" in bpy.ops.kinema.remove_trace(name=name)
        assert name not in bpy.data.objects
        assert action not in bpy.data.actions
        assert trace.traces_of(bpy.context.scene, job) == [second]
        third = _traced(trace, job)
        assert tuple(third.motion_path.color) != tuple(second.motion_path.color)

    def test_a_new_colour_is_the_whole_traces(self, job, trace):
        """Set from the panel's row: the path either side of the current frame, and the
        empty, all take it."""
        import bpy

        empty = _traced(trace, job)
        bpy.context.scene.frame_set(80)
        empty.kinema_trace_colour = (0.2, 0.3, 0.4)
        path = empty.motion_path
        for shown in (path.color, path.color_post, empty.color[:3]):
            assert tuple(shown) == pytest.approx((0.2, 0.3, 0.4))

    def test_tracing_leaves_the_scene_at_the_time_it_found_it(self, job, trace):
        import bpy

        scene = bpy.context.scene
        scene.frame_set(50, subframe=0.25)
        _traced(trace, job)
        assert (scene.frame_current, scene.frame_subframe) == (50, pytest.approx(0.25))

    def test_a_trace_goes_in_the_scene_it_was_made_in(self, job, trace):
        """The robot linked into a second scene through a collection of that scene's:
        traced there, the trace is in that scene and its list."""
        import bpy

        other = bpy.data.scenes.new("Other")
        there = bpy.data.collections.new("There")
        try:
            other.render.fps = bpy.context.scene.render.fps
            other.frame_start, other.frame_end = TIGHT[0], TIGHT[-1]
            other.collection.children.link(there)
            there.objects.link(job)
            assert job.users_collection[0] not in other.collection.children_recursive, (
                "precondition: the robot's first collection is in the first scene"
            )
            with bpy.context.temp_override(scene=other, view_layer=other.view_layers[0]):
                assert "FINISHED" in bpy.ops.kinema.trace_tool()
            (made,) = trace.traces_of(other, job)
            assert made.users_collection[0] == there
        finally:
            # clean_scene purges objects, not scenes or collections.
            bpy.data.scenes.remove(other)
            bpy.data.collections.remove(there)

    @pytest.mark.parametrize("how", ["excluded", "hidden", "disabled"])
    def test_a_trace_goes_in_a_collection_the_view_layer_shows(self, job, trace, how):
        """The robot's first collection excluded from the view layer, hidden in it, or
        disabled in viewports, the robot shown through another: the trace goes in that
        one, where it shows."""
        import bpy

        view_layer = bpy.context.view_layer
        first = job.users_collection[0]
        shown = bpy.data.collections.new("Shown")
        try:
            bpy.context.scene.collection.children.link(shown)
            shown.objects.link(job)
            layer = next(
                child for child in view_layer.layer_collection.children
                if child.collection == first
            )
            if how == "excluded":
                layer.exclude = True
            elif how == "hidden":
                layer.hide_viewport = True
            else:
                first.hide_viewport = True
            assert job.users_collection[0] == first, (
                "precondition: the excluded collection is the robot's first"
            )
            assert job.visible_get(), "precondition: the robot still shows"
            made = _traced(trace, job)
            assert made.users_collection[0] == shown
            assert made.visible_get()
        finally:
            for child in view_layer.layer_collection.children:
                child.exclude = child.hide_viewport = False
            first.hide_viewport = False
            for obj in list(shown.objects):
                shown.objects.unlink(obj)
            bpy.data.collections.remove(shown)

    def test_a_trace_whose_robot_is_gone_can_still_be_removed(self, job, trace):
        import bpy

        made = _traced(trace, job)
        name = made.name
        bpy.data.objects.remove(job)
        assert made.kinema_trace_of is None, "precondition: the trace's robot is gone"
        assert "FINISHED" in bpy.ops.kinema.remove_trace(name=name)
        assert name not in bpy.data.objects

    def test_remove_trace_refuses_an_object_that_isnt_one(self, job):
        import bpy

        assert "kinema_trace_index" not in job
        with pytest.raises(RuntimeError):
            bpy.ops.kinema.remove_trace(name=job.name)
        assert job.name in bpy.data.objects

    def test_a_trace_after_optimizing_matches_playback_and_eases_into_the_line(
        self, job, builder, trace
    ):
        before = _traced(trace, job)
        import bpy

        assert "FINISHED" in bpy.ops.kinema.optimize_motion()
        after = _traced(trace, job)

        _assert_matches_playback(builder, job, after)
        # The line paced by the solve (#170): eased in and out of it, so the tool
        # changes speed gently at both its ends.
        tool = {name: _keys(e, '["Acceleration"]') for name, e in (("b", before), ("a", after))}
        for end in LINE:
            assert tool["b"][end] > 5.0 and tool["a"][end] < 1.0, end
        entering = {}
        # The joints, smoothed: entering the line each changes speed far less hard,
        # and none is over its 6 rad/s² anywhere, where one was before.
        joints = [bone.bone[builder.PROP_JOINT_NAME] for bone in builder.joint_bones(job)]
        peak = {}
        for name, e in (("b", before), ("a", after)):
            rates = [_keys(e, f'["{joint} Acceleration"]') for joint in joints]
            peak[name] = max(max(r.values()) for r in rates)
            entering[name] = max(r[LINE[0]] for r in rates)
        # Paced by the solve, the line's ends are eased by the tool's acceleration
        # rather than the joints': 0.55 rad/s² where a steady pace left 0.38.
        assert entering["b"] > 5.0 and entering["a"] < 1.0, entering
        assert peak["b"] > 6.0 > peak["a"], peak



def _pair(trace, rig):
    """Optimize Motion's traces of ``rig``, by side; the test fails on two of a side."""
    import bpy

    found = {}
    for obj in trace.traces_of(bpy.context.scene, rig):
        side = obj.get(trace.PROP_OPTIMIZE)
        if side is not None:
            assert side not in found, f"two {side} traces"
            found[side] = obj
    return found


def _as_it_is(trace, rig):
    """Every trace of ``rig``: which empty, its name, number, colour and keys."""
    import bpy

    return [
        (obj.as_pointer(), obj.name, obj[trace.PROP_INDEX], tuple(obj.kinema_trace_colour),
         [_keys(obj, "location", i) for i in range(3)])
        for obj in trace.traces_of(bpy.context.scene, rig)
    ]


class TestOptimizeTraces:
    """Trace Before and After: Optimize Motion traces the job itself."""

    def test_it_leaves_one_pair_and_the_next_replaces_it_in_place(self, job, builder, trace):
        import bpy

        hand = _traced(trace, job)
        made_by_hand = _as_it_is(trace, job)
        assert job.kinema_optimize_traces, "on by default"
        assert "FINISHED" in bpy.ops.kinema.optimize_motion()
        pair = _pair(trace, job)
        assert set(pair) == {trace.BEFORE, trace.AFTER}
        assert pair[trace.BEFORE].name == f"{job.name}.Before Optimize"
        assert pair[trace.AFTER].name == f"{job.name}.After Optimize"
        assert len(trace.traces_of(bpy.context.scene, job)) == 3

        # Before is the job as it played before: as the trace made by hand then,
        # which covers the same frames, the job's.
        before, after = pair[trace.BEFORE], pair[trace.AFTER]
        for path, count in (("location", 3), ("rotation_quaternion", 4), ('["Speed"]', 1)):
            for i in range(count):
                assert _keys(before, path, i) == pytest.approx(_keys(hand, path, i)), path
        joint = builder.joint_bones(job)[1].bone[builder.PROP_JOINT_NAME]
        angle = f'["{joint} Angle"]'
        assert _keys(before, angle) == pytest.approx(_keys(hand, angle))
        assert min(_keys(after, '["Speed"]')) == TIGHT[0]
        assert max(_keys(after, '["Speed"]')) == TIGHT[-1]
        # After is the optimized job as it plays.
        _assert_matches_playback(builder, job, after)
        was, now = _keys(before, angle), _keys(after, angle)
        assert max(abs(was[f] - now[f]) for f in was) > 1e-3, "precondition: optimizing changed it"

        # Recoloured by hand, then optimized again: one pair still, where it was.
        before.kinema_trace_colour = (0.2, 0.3, 0.4)
        places = {side: obj[trace.PROP_INDEX] for side, obj in pair.items()}
        colours = {side: tuple(obj.kinema_trace_colour) for side, obj in pair.items()}
        assert colours[trace.BEFORE] != colours[trace.AFTER]
        # And copied with Duplicate, which copies what marks it as After.
        copy = after.copy()
        bpy.context.scene.collection.objects.link(copy)
        assert copy.get(trace.PROP_OPTIMIZE) == trace.AFTER
        assert len(trace.traces_of(bpy.context.scene, job)) == 4
        assert "FINISHED" in bpy.ops.kinema.generate_motion()
        assert "FINISHED" in bpy.ops.kinema.optimize_motion()
        again = _pair(trace, job)
        assert set(again) == {trace.BEFORE, trace.AFTER}
        assert len(trace.traces_of(bpy.context.scene, job)) == 3
        assert {side: obj[trace.PROP_INDEX] for side, obj in again.items()} == places
        assert {
            side: tuple(obj.kinema_trace_colour) for side, obj in again.items()
        } == pytest.approx(colours)
        assert again[trace.BEFORE].name == f"{job.name}.Before Optimize"
        assert tuple(again[trace.BEFORE].motion_path.color) == pytest.approx((0.2, 0.3, 0.4))
        # The trace made by hand is as it was.
        assert [entry for entry in _as_it_is(trace, job) if entry[0] == hand.as_pointer()] == (
            made_by_hand
        )

    def test_the_report_says_how_long_tracing_took(self, job, addon):
        import bpy

        optimize = importlib.import_module(f"{addon.__name__}.ops.optimize")
        solving = optimize.prepare(bpy.context, job)
        optimize.dispatch(solving)
        written, _, message = optimize.finish(bpy.context, solving)
        assert written
        assert "; traced before and after (" in message

    def test_off_it_traces_nothing(self, job, trace):
        import bpy

        assert "FINISHED" in bpy.ops.kinema.optimize_motion()
        kept = _as_it_is(trace, job)
        assert len(kept) == 2, "precondition: a pair to keep"
        job.kinema_optimize_traces = False
        assert "FINISHED" in bpy.ops.kinema.generate_motion()
        assert "FINISHED" in bpy.ops.kinema.optimize_motion()
        assert _as_it_is(trace, job) == kept

    @pytest.mark.parametrize("ends", ["refused", "abandoned", "stale"])
    def test_an_optimize_that_writes_nothing_traces_nothing(self, job, trace, addon, ends):
        import bpy

        optimize = importlib.import_module(f"{addon.__name__}.ops.optimize")
        assert "FINISHED" in bpy.ops.kinema.optimize_motion()
        assert "FINISHED" in bpy.ops.kinema.generate_motion()
        kept = _as_it_is(trace, job)
        assert len(kept) == 2, "precondition: a pair to keep"
        objects = set(bpy.data.objects)

        if ends == "refused":
            _retime(job, job.kinema_waypoints[1], 70)
            with pytest.raises(RuntimeError, match="Generate Motion again"):
                bpy.ops.kinema.optimize_motion()
        elif ends == "abandoned":
            running = _operator(optimize, optimize.prepare(bpy.context, job), [])
            assert running._job.before is not None, "precondition: traced before"
            escape = type("Event", (), {"type": "ESC", "value": "PRESS"})()
            modal = optimize.KINEMA_OT_optimize_motion.modal
            assert modal(running, bpy.context, escape) == {"CANCELLED"}
        else:
            solving = optimize.prepare(bpy.context, job)
            assert solving.before is not None, "precondition: traced before"
            optimize.dispatch(solving)
            bpy.context.scene.render.fps = 24
            assert not optimize.finish(bpy.context, solving)[0]

        assert set(bpy.data.objects) == objects
        assert _as_it_is(trace, job) == kept

    def test_an_error_tracing_before_is_reported_from_the_panel(
        self, job, trace, modules, monkeypatch
    ):
        """As from a script: reported as Optimize Motion failing, with nothing written."""
        import bpy

        optimize = modules("ops.optimize")
        keys = _joint_keys(modules, job)
        objects = set(bpy.data.objects)

        def broken(*args, **kwargs):
            raise ValueError("a frame that wouldn't play")

        monkeypatch.setattr(trace, "measure", broken)
        reports = []
        running = _operator(optimize, None, reports)
        invoke = optimize.KINEMA_OT_optimize_motion.invoke
        assert invoke(running, bpy.context, None) == {"CANCELLED"}
        assert reports == [({"ERROR"}, "Optimize Motion failed: a frame that wouldn't play")]
        assert not optimize.optimizing(job)
        assert set(bpy.data.objects) == objects
        assert _joint_keys(modules, job) == keys


def test_the_motions_panel_offers_the_button_and_lists_the_rigs_traces(job, trace, addon):
    import bpy

    panel = importlib.import_module(f"{addon.__name__}.ui.panel")
    assert ("operator", "kinema.trace_tool") in _drawn(panel.KINEMA_PT_motions, bpy.context)
    assert ("prop", "name") not in _drawn(panel.KINEMA_PT_motions, bpy.context)

    _traced(trace, job), _traced(trace, job)
    drawn = _drawn(panel.KINEMA_PT_motions, bpy.context)
    assert drawn.count(("prop", "name")) == 2
    assert drawn.count(("prop", "kinema_trace_colour")) == 2
    assert drawn.count(("operator", "kinema.remove_trace")) == 2
