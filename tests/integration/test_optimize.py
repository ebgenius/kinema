"""Optimize Motion. Needs a real ``bpy``, and JAX for the solve.

The claims worth holding onto:
- a job over its limits comes back within them, keyed on every frame with live
  IK off, its waypoints where they were and its linear move on its line;
- a move without the frames to keep within its limits says about how many it
  needs, and the move before it, with time to spare, doesn't;
- a long job eases into a linear move and out of it within its limits;
- a job generated before the waypoints changed, or never generated, is refused,
  with nothing written;
- Check Again on an optimized job still says how many frames a move needs;
- held joints keep their keys;
- a solve that lands after the robot changed (a hold, a limit, the TCP, a held
  joint, Root) or the frame rate did writes nothing, though scrubbing the timeline meanwhile doesn't
  count; one that fails in an unexpected way still ends, and once it has begun
  writing keys it ends in an undo step;
- Generate Motion afterwards replaces it, as it replaces its own keys;
- a second run compiles nothing.

Solving runs modal from the panel, which needs a window; these run the operator
as a script does, which waits for the result.
"""

from __future__ import annotations

import importlib
import itertools
import time

import numpy as np
import pytest

from ..conftest import requires_bpy
from .test_waypoints import (
    ACROSS_THE_STOP,
    BELOW_THE_SHOULDER,
    _held_across_the_stop,
    _retime,
    fer,  # noqa: F401 -- a fixture
)
from .test_waypoints import _teach as _teach_at

pytestmark = requires_bpy

HOME = np.array([0.0, -0.6, 1.0, 0.0, 0.6, 0.0])
OFFSETS = (
    [0.0] * 6,
    [0.9, 0.3, -0.3, 0.3, 0.2, 0.6],
    [1.2, 0.45, -0.45, 0.3, 0.0, 0.6],
    [-0.5, 0.1, 0.1, -0.2, 0.2, -0.4],
)
MOVES = ("JOINT", "JOINT", "LINEAR", "JOINT")
#: Every joint's top speed (rad/s) and acceleration limit (rad/s²).
SPEED, ACCELERATION = 1.5, 6.0
#: Time enough for every move, with the right profile.
ROOMY = (1, 61, 121, 181)
#: Time enough, but only just: the last move needs joint 1 near its top speed,
#: which smoothing alone takes it past.
TIGHT = (1, 61, 121, 166)
#: The last move, joint 1 turning 1.7 rad, in 30 frames: too few.
SHORT = (1, 61, 121, 151)
#: 150-frame moves at 24 fps, under acceleration limits of LONG_ACCELERATION:
#: the joints are only over where a joint move meets the line, which arrives
#: and leaves at full speed.
LONG = (1, 151, 301, 451)
LONG_ACCELERATION = 0.5
#: How far above the forearm's middle a post clips it, part-way into it.
CLIPPED = 0.06
#: Half the size of a crate on the arm's outermost capsule, 160 mm into it: big enough
#: that going round it takes the whole move.
CRATE = 0.12
SMALL_CRATE = 0.08
#: The most a joint may wind back before a move or overshoot its end, in radians.
LUG_BOUND = 0.02


@pytest.fixture
def builder(addon):
    return importlib.import_module(f"{addon.__name__}.rig.builder")


@pytest.fixture
def modules(addon):
    def module(name):
        return importlib.import_module(f"{addon.__name__}.{name}")

    return module


@pytest.fixture
def arm6(addon, fixture_dir, clean_scene, builder, modules):
    """arm6 with live IK on NumPy, and every joint limited as SPEED and ACCELERATION say."""
    import bpy

    scene = bpy.context.scene
    scene.render.fps, scene.render.fps_base = 30, 1.0
    return _build_arm6(fixture_dir, builder, modules)


def _build_arm6(fixture_dir, builder, modules):
    """A new arm6 rig, set up as :func:`arm6` has it: one more beside it, if called again."""
    import bpy

    before = set(bpy.data.objects)
    assert "FINISHED" in bpy.ops.kinema.build_robot(filepath=str(fixture_dir / "arm6.urdf"))
    (rig,) = [o for o in bpy.data.objects if o not in before and builder.is_kinema_rig(o)]
    bpy.context.view_layer.objects.active = rig
    rig.select_set(True)
    _set_q(builder, rig, HOME)
    rig.kinema_solver_mode = "NUMPY"
    assert "FINISHED" in bpy.ops.kinema.add_ik()
    rig.kinema_ik_enabled = False
    for pose_bone in builder.joint_bones(rig):
        pose_bone.bone[builder.PROP_VELOCITY] = SPEED
        pose_bone.bone[builder.PROP_ACCELERATION] = ACCELERATION
    modules("solver.manager").refresh_limits(rig)
    return rig


def _set_q(builder, rig, q):
    import bpy

    for pose_bone, value in zip(builder.joint_bones(rig), q, strict=True):
        pose_bone.rotation_euler[1] = float(value)
    bpy.context.view_layer.update()


def _teach(builder, rig, frames, moves=MOVES):
    """Four waypoints at ``frames``, the third arrived at in a line unless ``moves``
    says otherwise."""
    import bpy

    ik_name = rig[builder.PROP_IK_BONE]
    tcp = rig.get(builder.PROP_TCP_BONE) or builder.TCP_BONE
    for index, (frame, offset, move) in enumerate(zip(frames, OFFSETS, moves, strict=True)):
        bpy.context.scene.frame_set(frame)
        _set_q(builder, rig, HOME + np.array(offset))
        rig.pose.bones[ik_name].matrix = rig.pose.bones[tcp].matrix.copy()
        bpy.context.view_layer.update()
        assert "FINISHED" in bpy.ops.kinema.add_waypoint(name="ABCD"[index])
        if index:
            rig.kinema_motions[-1].move = move


def _job(builder, rig, frames, moves=MOVES):
    import bpy

    _teach(builder, rig, frames, moves)
    assert "FINISHED" in bpy.ops.kinema.generate_motion()


def _on_a_moving_workpiece(builder, rig, across=0.03):
    """The ROOMY job taught relative to an Empty that goes ``across`` metres out
    across C's line and back while it runs, frames 61-121, and generated."""
    import bpy
    from mathutils import Vector

    empty = bpy.data.objects.new("Workpiece", None)
    bpy.context.scene.collection.objects.link(empty)
    empty.matrix_world = rig.matrix_world.copy()
    bpy.context.view_layer.update()
    ik_name = rig[builder.PROP_IK_BONE]
    tcp = rig.get(builder.PROP_TCP_BONE) or builder.TCP_BONE
    for index, (frame, offset, move) in enumerate(zip(ROOMY, OFFSETS, MOVES, strict=True)):
        bpy.context.scene.frame_set(frame)
        _set_q(builder, rig, HOME + np.array(offset))
        rig.pose.bones[ik_name].matrix = rig.pose.bones[tcp].matrix.copy()
        bpy.context.view_layer.update()
        assert "FINISHED" in bpy.ops.kinema.add_waypoint(name="ABCD"[index])
        if index:
            rig.kinema_motions[-1].move = move
        else:
            rig.kinema_waypoints[0].reference = empty
    # Slid only after teaching, so what was taught is where the Empty stood.
    empty.keyframe_insert(data_path="location", frame=61)
    empty.location += Vector((0.0, across, 0.0))
    empty.keyframe_insert(data_path="location", frame=91)
    empty.location -= Vector((0.0, across, 0.0))
    # Eased, as Blender keys it: a workpiece that turned back at once would
    # take more than any joint's acceleration limit to follow.
    empty.keyframe_insert(data_path="location", frame=121)
    assert "FINISHED" in bpy.ops.kinema.generate_motion()
    return empty


def _problems(modules, rig):
    check = modules("rig.motion_check")
    return {row.name: check.problems(row) for row in rig.kinema_motion_check}


def _keys(modules, rig):
    """Joint name -> the frames its channel is keyed on."""
    ik = modules("ops.ik")
    return {
        name: sorted(int(point.co[0]) for point in curve.keyframe_points)
        for name, curve in ik.joint_curves(rig).items()
    }


def _waypoint_error_mm(modules, rig):
    """The worst distance of the tool from a waypoint's pose, on every frame a motion
    starts or ends there, as it plays."""
    import bpy

    wp = modules("ops.waypoints")
    worst = 0.0
    for motion in rig.kinema_motions:
        for uid, frame in ((motion.start, motion.frame_start), (motion.end, motion.frame_end)):
            waypoint = wp.waypoint_by_uid(rig, uid)
            bpy.context.scene.frame_set(int(frame))
            tool = np.array(rig.pose.bones[wp._tool_bone(rig)].matrix)
            goal = np.array(wp.pose_of(waypoint))
            worst = max(worst, 1000.0 * float(np.linalg.norm(tool[:3, 3] - goal[:3, 3])))
    return worst


def _held_at_b(rig, kind):
    """The taught ROOMY job with B held over frames 61-81: by a gap there, or by a
    pause, a motion from B to B. Returns the Motion Check's name for it."""
    for motion in list(rig.kinema_motions)[1:]:
        motion.frame_start += 20
        motion.frame_end += 20
    if kind == "pause":
        b = rig.kinema_waypoints["B"]
        wait = rig.kinema_motions.add()
        wait.name, wait.start, wait.end = "wait", b.uid, b.uid
        wait.frame_start, wait.frame_end = 61, 81
    return "hold at B" if kind == "gap" else "wait"


class TestOptimizing:
    def test_root_keyed_after_the_job_cannot_shift_its_targets(self, arm6, builder, modules):
        import bpy

        optimize = modules("ops.optimize")
        _job(builder, arm6, ROOMY)
        root = arm6.pose.bones[builder.ROOT_BONE]
        for frame, x in ((1, 0), (181, 0), (210, 0.02)):
            root.location.x = x
            root.keyframe_insert("location", frame=frame)
        scene = bpy.context.scene
        scene.frame_set(1)
        start = optimize.prepare(bpy.context, arm6).problem
        scene.frame_set(210)
        assert root.location.x == pytest.approx(0.02)
        later = optimize.prepare(bpy.context, arm6).problem
        assert scene.frame_current == 210
        np.testing.assert_allclose(later.targets, start.targets)
        np.testing.assert_allclose(later.lines.start, start.lines.start)
        np.testing.assert_allclose(later.lines.end, start.lines.end)

    def test_holding_a_moved_marker_as_root_moves_keeps_the_taught_joints(
        self, arm6, builder, modules
    ):
        import bpy

        wp = modules("ops.waypoints")
        _teach(builder, arm6, ROOMY)
        _held_at_b(arm6, "gap")
        b = arm6.kinema_waypoints["B"]
        taught = tuple(b.q)
        taught_pose = tuple(b.pose)
        b.marker.location.x += 0.005
        root = arm6.pose.bones[builder.ROOT_BONE]
        for frame, x in ((61, 0), (81, 0.012)):
            root.location.x = x
            root.keyframe_insert("location", frame=frame)
        scene = bpy.context.scene
        scene.frame_set(81)
        assert "FINISHED" in bpy.ops.kinema.generate_motion()
        assert tuple(b.q) == taught
        assert tuple(b.pose) == taught_pose
        assert wp.marker_has_moved(b)
        for frame in (61, 71, 81):
            scene.frame_set(frame)
            tool = arm6.pose.bones[wp._tool_bone(arm6)].matrix
            assert (tool.translation - wp.pose_of(b).translation).length < 0.0001
        scene.frame_set(61)
        for frame in (61, 81):
            root.keyframe_delete("location", frame=frame)
        assert "FINISHED" in bpy.ops.kinema.generate_motion()
        assert not wp.marker_has_moved(b)
        assert tuple(b.q) != taught

    def test_root_neighbors_are_kept_for_corner_acceleration(self, arm6, builder, modules):
        import bpy

        _job(builder, arm6, ROOMY)
        root = arm6.pose.bones[builder.ROOT_BONE]
        for frame, x in ((0, -0.01), (1, 0), (181, 0), (182, 0.01)):
            root.location.x = x
            root.keyframe_insert("location", frame=frame)
        job = modules("ops.optimize").prepare(bpy.context, arm6)
        padded, own = modules("solver.trajectory").at_rest(job.problem)
        root_x = padded.lines.root[1:-1, 0, 3]
        assert len(root_x) == padded.frames
        assert root_x[own.start - 1] == pytest.approx(-0.01)
        assert root_x[own.stop] == pytest.approx(0.01)
        np.testing.assert_allclose(root_x[own], 0, atol=1e-7)

    def test_zero_root_scale_after_the_job_does_not_block_generation(self, arm6, builder):
        import bpy

        _teach(builder, arm6, ROOMY)
        root = arm6.pose.bones[builder.ROOT_BONE]
        scene = bpy.context.scene
        target = bpy.data.objects.new("Scale", None)
        scene.collection.objects.link(target)
        root.constraints.new("COPY_SCALE").target = target
        for frame, size in ((182, 1.0), (210, 0.0)):
            target.scale = (size,) * 3
            target.keyframe_insert("scale", frame=frame)
        scene.frame_set(210)
        assert root.matrix.to_scale().length == 0
        assert "FINISHED" in bpy.ops.kinema.generate_motion()
        assert scene.frame_current == 210

    def test_root_cannot_copy_a_changing_scale(self, arm6, builder, modules):
        import bpy

        _job(builder, arm6, ROOMY)
        root = arm6.pose.bones[builder.ROOT_BONE]
        target = bpy.data.objects.new("Scale", None)
        bpy.context.scene.collection.objects.link(target)
        root.constraints.new("COPY_SCALE").target = target
        for frame, size in ((1, 1.0), (90, 1.1), (181, 1.0)):
            target.scale = (size,) * 3
            target.keyframe_insert("scale", frame=frame)
        bpy.context.scene.frame_set(1)
        before = _keys(modules, arm6)
        for op in (bpy.ops.kinema.generate_motion, bpy.ops.kinema.check_motion,
                   bpy.ops.kinema.optimize_motion):
            with pytest.raises(RuntimeError, match="a robot keeps one size"):
                op()
            assert _keys(modules, arm6) == before

    def test_line_and_joint_visits_follow_a_moving_root(self, arm6, builder, modules):
        import bpy

        optimize = modules("ops.optimize")
        _teach(builder, arm6, ROOMY)
        root = arm6.pose.bones[builder.ROOT_BONE]
        root.rotation_mode = "XYZ"
        for frame, x in ((1, 0), (91, 0.012), (181, -0.005)):
            root.location.x = x
            root.rotation_euler.z = x
            root.keyframe_insert("location", frame=frame)
            root.keyframe_insert("rotation_euler", frame=frame)
        scene = bpy.context.scene
        scene.frame_set(91)
        assert "FINISHED" in bpy.ops.kinema.generate_motion()
        assert _waypoint_error_mm(modules, arm6) < 0.05
        line = next(row for row in arm6.kinema_motion_check if row.move == "LINEAR")
        assert 0.0 <= line.line_error < modules("rig.motion_check").LINE_TOLERANCE
        # Check the goal itself more tightly than live IK's convergence tolerance.
        wp = modules("ops.waypoints")
        for frame in (61, 75, 91, 112, 121):
            scene.frame_set(frame)
            goal = arm6.pose.bones[wp.ik_bone_name(arm6)].matrix
            expected = wp._between(
                wp.pose_of(arm6.kinema_waypoints["B"]), wp.pose_of(arm6.kinema_waypoints["C"]),
                (frame - 61) / 60,
            )
            np.testing.assert_allclose(np.asarray(goal), np.asarray(expected), atol=1e-6)
        scene.frame_set(1)
        first = optimize.prepare(bpy.context, arm6).problem
        scene.frame_set(91)
        job = optimize.prepare(bpy.context, arm6)
        np.testing.assert_allclose(job.problem.targets, first.targets)
        assert job.problem.lines.root[91, 0, 3] == pytest.approx(0.012)
        optimize.dispatch(job)
        written, _, message = optimize.finish(bpy.context, job)
        assert written, message
        assert _waypoint_error_mm(modules, arm6) < 0.05
        assert _problems(modules, arm6) == {"B": [], "C": [], "D": []}

    def test_a_waypoint_two_motions_share_is_pinned_on_each_of_its_frames(
        self, arm6, builder, modules
    ):
        """A, B, then back to A on frame 121 and on to D: A's taught joints are what
        the solve keeps on frame 121, as on frame 1."""
        import bpy

        optimize, trajectory = modules("ops.optimize"), modules("solver.trajectory")
        _teach(builder, arm6, ROOMY)
        a = arm6.kinema_waypoints["A"]
        back, onward = arm6.kinema_motions[1], arm6.kinema_motions[2]
        back.end_name, back.move = "A", "JOINT"
        onward.start_name = "A"
        assert "FINISHED" in bpy.ops.kinema.generate_motion()

        job = optimize.prepare(bpy.context, arm6)
        row = ROOMY[2] - ROOMY[0]
        weight = job.problem.prior_weight[row]
        assert weight.min() == pytest.approx(trajectory.WAYPOINT_WEIGHT)
        moving = weight < trajectory.PIN_WEIGHT
        taught = np.array(list(a.q)[: a.dof])
        assert np.allclose(job.problem.prior[row][moving], taught[moving], atol=1e-9)

    @pytest.mark.parametrize("kind", ["gap", "pause"])
    def test_a_hold_is_kept_at_its_waypoint(self, arm6, builder, modules, kind):
        """B reached on frame 61 and left on 81, by a gap held there or a motion from B
        to B: on every frame between, the tool is aimed at B and its taught joints
        held, as at B itself."""
        import bpy

        optimize, trajectory = modules("ops.optimize"), modules("solver.trajectory")
        _teach(builder, arm6, ROOMY)
        name = _held_at_b(arm6, kind)
        assert "FINISHED" in bpy.ops.kinema.generate_motion()
        assert [row.name for row in arm6.kinema_motion_check][1] == name

        job = optimize.prepare(bpy.context, arm6)
        b = arm6.kinema_waypoints["B"]
        taught = np.array(list(b.q)[: b.dof])
        for frame in range(62, 81):
            row = frame - ROOMY[0]
            assert job.problem.position_weight[row] > 0.0, frame
            weight = job.problem.prior_weight[row]
            assert weight.min() == pytest.approx(trajectory.WAYPOINT_WEIGHT), frame
            moving = weight < trajectory.PIN_WEIGHT
            assert np.allclose(job.problem.prior[row][moving], taught[moving], atol=1e-9)

    @pytest.mark.parametrize("kind", ["gap", "pause"])
    def test_a_hold_stays_at_its_waypoint_with_a_post_pulling_on_it(
        self, arm6, builder, modules, kind
    ):
        """The hold at B, frames 61-81, a gap or a pause, with a post 30 mm into the
        arm there: solved, the tool stays within 0.01 mm of B on every frame of it.
        Without its target and joints, it strayed 12.6 mm."""
        import bpy

        wp = modules("ops.waypoints")
        _teach(builder, arm6, ROOMY)
        name = _held_at_b(arm6, kind)
        assert "FINISHED" in bpy.ops.kinema.generate_motion()
        _in_the_way(builder, modules, arm6, frame=61)
        assert "FINISHED" in bpy.ops.kinema.check_motion()
        hold = next(r for r in arm6.kinema_motion_check if r.name == name)
        assert hold.clearance < -0.02, "precondition: the post pulls on the hold"

        assert "FINISHED" in bpy.ops.kinema.optimize_motion()
        goal = np.array(wp.pose_of(arm6.kinema_waypoints["B"]))
        for frame in range(61, 82):
            bpy.context.scene.frame_set(frame)
            tool = np.array(arm6.pose.bones[wp._tool_bone(arm6)].matrix)
            assert 1000.0 * np.linalg.norm(tool[:3, 3] - goal[:3, 3]) < 0.01, frame

    @pytest.mark.parametrize(
        "moves", [MOVES, ("JOINT", "LINEAR", "LINEAR", "JOINT")], ids=["one line", "two lines"]
    )
    def test_the_tool_only_goes_forward_along_a_paced_line(self, arm6, builder, modules, moves):
        """TIGHT, its pace along each line the solve's own: the tool's place on the
        line never goes back by more than 0.01 mm, two lines sharing B included."""
        import bpy

        wp = modules("ops.waypoints")
        _job(builder, arm6, TIGHT, moves)
        assert "FINISHED" in bpy.ops.kinema.optimize_motion()
        at = {w.name: np.array(wp.pose_of(w))[:3, 3] for w in arm6.kinema_waypoints}
        lines = [index for index, move in enumerate(moves) if index and move == "LINEAR"]
        for index in lines:
            start, end = at["ABCD"[index - 1]], at["ABCD"[index]]
            line = end - start
            places = []
            for frame in range(TIGHT[index - 1], TIGHT[index] + 1):
                bpy.context.scene.frame_set(frame)
                tool = np.array(arm6.pose.bones[wp._tool_bone(arm6)].matrix)[:3, 3]
                places.append(float((tool - start) @ line / (line @ line)))
            steps = np.diff(places) * float(np.linalg.norm(line))
            assert 1000.0 * -steps.min() < 0.01, ("ABCD"[index], 1000.0 * -steps.min())
            assert places[0] == pytest.approx(0.0, abs=1e-4)
            assert places[-1] == pytest.approx(1.0, abs=1e-4)
        assert not any(_problems(modules, arm6).values()), _problems(modules, arm6)

    def test_a_line_before_a_move_without_the_frames_stays_on_its_segment(
        self, arm6, builder, modules
    ):
        """TIGHT with D, the joint move after the line, ending at 141: far too few
        frames, so the solve leaves D over its limits. The line is kept to anyway:
        the tool isn't aimed at the line beyond its end, where running on past it
        and coming back would cost nothing. Aimed there, it went 0.27 mm past
        and 0.32 mm back."""
        import bpy

        _job(builder, arm6, (1, 61, 121, 141))
        assert "FINISHED" in bpy.ops.kinema.optimize_motion()
        found = _problems(modules, arm6)
        assert any("needs about" in problem for problem in found["D"]), "precondition"
        assert not any(
            "off the line" in problem or "back along" in problem for problem in found["C"]
        ), found["C"]

    @pytest.mark.parametrize("move", [0.05, 0.1])
    def test_a_line_whose_end_moves_along_it_still_goes_forward(
        self, arm6, builder, modules, move
    ):
        """ROOMY with C alone on an Empty that goes ``move`` metres on along B-C and
        back while the line runs: the line grows and shrinks. Going back is
        measured as the Motion Check measures it, in distance from the start,
        which can shrink while the share of the line grows. Measured as a share,
        the tool went 0.16 and 0.33 mm back."""
        import bpy
        from mathutils import Vector

        wp = modules("ops.waypoints")
        _job(builder, arm6, ROOMY)
        names = {w.name: w for w in arm6.kinema_waypoints}
        start = np.array(wp.pose_of(names["B"]))[:3, 3]
        end = np.array(wp.pose_of(names["C"]))[:3, 3]
        along = Vector((end - start) / np.linalg.norm(end - start) * move)
        empty = bpy.data.objects.new("Workpiece", None)
        bpy.context.scene.collection.objects.link(empty)
        empty.matrix_world = arm6.matrix_world.copy()
        bpy.context.view_layer.update()
        names["C"].reference = empty
        empty.keyframe_insert(data_path="location", frame=ROOMY[1])
        empty.location += along
        empty.keyframe_insert(data_path="location", frame=(ROOMY[1] + ROOMY[2]) // 2)
        empty.location -= along
        empty.keyframe_insert(data_path="location", frame=ROOMY[2])
        assert "FINISHED" in bpy.ops.kinema.generate_motion()
        assert "FINISHED" in bpy.ops.kinema.optimize_motion()
        line = {row.name: row for row in arm6.kinema_motion_check}["C"]
        assert 1000.0 * line.went_back < 0.01, 1000.0 * line.went_back
        assert not any(_problems(modules, arm6).values()), _problems(modules, arm6)

    def test_a_turn_in_place_keeps_generate_motion_s_pace(self, arm6, builder, modules):
        """C taught where B is, the last joint turned 0.5 rad: a linear move with no
        line to read the tool's place off. It keeps the pace Generate Motion gave
        it, turned as it was on each frame."""
        import bpy

        wp = modules("ops.waypoints")
        trajectory = modules("solver.trajectory")
        ik_name = arm6[builder.PROP_IK_BONE]
        tcp = arm6.get(builder.PROP_TCP_BONE) or builder.TCP_BONE
        offsets = list(OFFSETS)
        offsets[2] = list(np.array(OFFSETS[1]) + [0.0, 0.0, 0.0, 0.0, 0.0, 0.5])
        for index, (frame, offset, move) in enumerate(zip(ROOMY, offsets, MOVES, strict=True)):
            bpy.context.scene.frame_set(frame)
            _set_q(builder, arm6, HOME + np.array(offset))
            arm6.pose.bones[ik_name].matrix = arm6.pose.bones[tcp].matrix.copy()
            bpy.context.view_layer.update()
            assert "FINISHED" in bpy.ops.kinema.add_waypoint(name="ABCD"[index])
            if index:
                arm6.kinema_motions[-1].move = move
        poses = [np.array(wp.pose_of(w)) for w in arm6.kinema_waypoints]
        apart = float(np.linalg.norm(poses[2][:3, 3] - poses[1][:3, 3]))
        assert apart < trajectory.SHORTEST_LINE, f"precondition: {1000 * apart:.3f} mm apart"
        assert "FINISHED" in bpy.ops.kinema.generate_motion()

        def turns():
            out = []
            for frame in range(ROOMY[1], ROOMY[2] + 1):
                bpy.context.scene.frame_set(frame)
                out.append(np.array(arm6.pose.bones[wp._tool_bone(arm6)].matrix)[:3, :3])
            return out

        before = turns()
        assert "FINISHED" in bpy.ops.kinema.optimize_motion()
        after = turns()
        off = max(
            float(np.degrees(np.arccos(np.clip((np.trace(a.T @ b) - 1.0) / 2.0, -1.0, 1.0))))
            for a, b in zip(before, after, strict=True)
        )
        # 0.1° by smoothing; read off a line with no length, 27°.
        assert off < 0.5, f"{off:.4f}° from Generate Motion's turn"
        assert not any(_problems(modules, arm6).values()), _problems(modules, arm6)

    def test_a_job_on_a_moving_workpiece_stays_on_it(self, arm6, builder, modules):
        """The ROOMY job taught relative to an Empty that goes 30 mm out across C's
        line and back while it runs, frames 61-121. Optimized, the tool keeps to the
        line where the Empty has it on each frame, and meets each waypoint where
        the Empty has it then. Its pace along the line is the solve's own (#170),
        but always forward."""
        import bpy

        wp = modules("ops.waypoints")
        empty = _on_a_moving_workpiece(builder, arm6)
        assert "FINISHED" in bpy.ops.kinema.optimize_motion()
        # Where the Empty has each waypoint, read off the Empty itself rather
        # than Kinema's placement of it.
        local = {w.name: np.array(w.marker.matrix_basis) for w in arm6.kinema_waypoints}

        def on_empty(name):
            to_rig = np.linalg.inv(np.array(arm6.matrix_world)) @ np.array(empty.matrix_world)
            return (to_rig @ local[name])[:3, 3]

        worst = 0.0
        places = []
        for frame in range(61, 122):
            bpy.context.scene.frame_set(frame)
            start, end = on_empty("B"), on_empty("C")
            tool = np.array(arm6.pose.bones[wp._tool_bone(arm6)].matrix)[:3, 3]
            line = end - start
            along = np.clip((tool - start) @ line / (line @ line), 0.0, 1.0)
            worst = max(worst, float(np.linalg.norm(tool - (start + along * line))))
            places.append(float(along) * float(np.linalg.norm(line)))
        assert 1000.0 * worst < 0.01, f"{1000.0 * worst:.4f} mm off the moving line"
        # Going forward along it, however fast: never back by more than 0.01 mm.
        back = max(before - after for before, after in itertools.pairwise(places))
        assert 1000.0 * back < 0.01, f"{1000.0 * back:.4f} mm back along the moving line"
        for name, frame in zip("ABCD", ROOMY, strict=True):
            bpy.context.scene.frame_set(frame)
            tool = np.array(arm6.pose.bones[wp._tool_bone(arm6)].matrix)[:3, 3]
            assert 1000.0 * np.linalg.norm(tool - on_empty(name)) < 0.01, name

    @pytest.mark.parametrize("frames", [TIGHT, ROOMY], ids=["tight", "roomy"])
    def test_warm_free_pace(self, arm6, builder, modules, frames):
        """Measure #207 without compilation or Blender key insertion.

        The elapsed time depends on the machine. Guard the iteration budget
        and check the actual playback on both sides of the line.
        """
        import bpy

        optimize = modules("ops.optimize")
        _job(builder, arm6, frames)
        job = optimize.prepare(bpy.context, arm6)
        job.optimizer.dispatch(job.robot, job.problem).result()
        assert job.optimizer.ready(job.robot, job.problem)
        start = time.perf_counter()
        optimize.dispatch(job)
        _, iterations = job.pending.result()
        seconds = time.perf_counter() - start
        written, _, message = optimize.finish(bpy.context, job)
        assert written, message
        line = next(row for row in arm6.kinema_motion_check if row.name == "C")
        print(
            f"arm6 {frames}: {iterations} iterations in {seconds:.3f} s warm, "
            f"line exit {line.tool_accel_end:.4f} m/s²"
        )
        assert iterations < 40, job.pending.passes()
        assert _problems(modules, arm6) == {"B": [], "C": [], "D": []}
        assert 0.0 <= line.tool_accel_start < 0.2
        assert 0.0 <= line.tool_accel_end < 0.2
        assert 0.0 <= line.line_error < 1e-5
        assert _waypoint_error_mm(modules, arm6) < 0.01

    def test_a_job_over_its_limits_comes_back_within_them(self, arm6, builder, modules):
        """Both joins are within limits. The last move still asks too much speed."""
        import bpy

        _job(builder, arm6, TIGHT)
        generated = _problems(modules, arm6)
        assert generated["B"] == generated["C"] == []
        assert generated["D"] == ["joint1 at 113% of its speed limit"]

        assert "FINISHED" in bpy.ops.kinema.optimize_motion()
        assert _problems(modules, arm6) == {"B": [], "C": [], "D": []}
        rows = {row.name: row for row in arm6.kinema_motion_check}
        assert 0.9 < rows["D"].speed_ratio <= 1.0, "precondition: near its top speed"
        for name, frames in _keys(modules, arm6).items():
            assert frames == list(range(TIGHT[0], TIGHT[-1] + 1)), name
        for frame in (TIGHT[0], 90, 140, TIGHT[-1]):
            bpy.context.scene.frame_set(frame)
            assert not arm6.kinema_ik_enabled, frame
        assert _waypoint_error_mm(modules, arm6) < 0.01
        line = next(row for row in arm6.kinema_motion_check if row.move == "LINEAR")
        assert 0.0 <= line.line_error < 1e-5

    def test_a_move_short_of_frames_says_how_many_it_needs(self, arm6, builder, modules):
        """The last move asks joint 1 for 1.7 rad in a second: too much at 1.5 rad/s."""
        import bpy

        _job(builder, arm6, SHORT)
        assert "FINISHED" in bpy.ops.kinema.optimize_motion()

        rows = {row.name: row for row in arm6.kinema_motion_check}
        assert rows["D"].frames_needed > SHORT[3] - SHORT[2]
        assert any("needs about" in found for found in _problems(modules, arm6)["D"])
        # The move before it meets it at a waypoint the check reports in both,
        # but has time to spare itself.
        assert rows["C"].frames_needed == 0
        assert rows["B"].frames_needed == 0
        assert _waypoint_error_mm(modules, arm6) < 0.05

    def test_a_long_job_eases_into_its_line_and_out_of_it(self, arm6, builder, modules):
        """Easing in is spread thinly over a move's 150 frames, which an inexact step never took."""
        import bpy

        bpy.context.scene.render.fps = 24
        for pose_bone in builder.joint_bones(arm6):
            pose_bone.bone[builder.PROP_ACCELERATION] = LONG_ACCELERATION
        modules("solver.manager").refresh_limits(arm6)
        _job(builder, arm6, LONG)
        assert _problems(modules, arm6)["B"], "precondition: over where B meets the line"

        assert "FINISHED" in bpy.ops.kinema.optimize_motion()
        problems = _problems(modules, arm6)
        assert problems == {"B": [], "C": [], "D": []}
        assert _waypoint_error_mm(modules, arm6) < 0.01

    def test_check_again_keeps_saying_how_many_frames_it_needs(self, arm6, builder, modules):
        """On the job Optimize Motion wrote; not on one generated afterwards."""
        import bpy

        _job(builder, arm6, SHORT)
        assert "FINISHED" in bpy.ops.kinema.optimize_motion()
        needed = {row.name: row.frames_needed for row in arm6.kinema_motion_check}
        assert needed["D"] > SHORT[3] - SHORT[2], "precondition: D short of frames"

        assert "FINISHED" in bpy.ops.kinema.check_motion()
        assert {row.name: row.frames_needed for row in arm6.kinema_motion_check} == needed
        assert any("needs about" in found for found in _problems(modules, arm6)["D"])

        assert "FINISHED" in bpy.ops.kinema.generate_motion()
        assert "FINISHED" in bpy.ops.kinema.check_motion()
        assert all(row.frames_needed == 0 for row in arm6.kinema_motion_check)

    def test_held_joints_keep_their_keys(self, arm6, builder, modules):
        import bpy

        _job(builder, arm6, ROOMY)
        held = builder.joint_bones(arm6)[0]
        held.kinema_ik_hold = True
        before = _keys(modules, arm6)

        assert "FINISHED" in bpy.ops.kinema.optimize_motion()
        after = _keys(modules, arm6)
        assert after[held.name] == before[held.name]
        assert after[builder.joint_bones(arm6)[1].name] != before[builder.joint_bones(arm6)[1].name]

    def test_generating_again_replaces_it(self, arm6, builder, modules):
        import bpy

        _job(builder, arm6, ROOMY)
        generated = _keys(modules, arm6)
        assert "FINISHED" in bpy.ops.kinema.optimize_motion()
        assert _keys(modules, arm6) != generated, "precondition: optimizing keyed every frame"

        assert "FINISHED" in bpy.ops.kinema.generate_motion()
        assert _keys(modules, arm6) == generated

    def test_a_second_run_compiles_nothing(self, arm6, builder, modules):
        import bpy

        trajectory = modules("solver.trajectory")
        _job(builder, arm6, ROOMY)
        assert "FINISHED" in bpy.ops.kinema.optimize_motion()
        assert len(trajectory._optimizers) == 1
        optimizer = next(iter(trajectory._optimizers.values()))
        solve = optimizer._fn[0]
        # Shared by every optimizer, the kernel may hold traces from before
        # this test: what counts is that the second run adds none.
        compiled = solve._cache_size()
        assert compiled >= 1

        assert "FINISHED" in bpy.ops.kinema.generate_motion()
        assert "FINISHED" in bpy.ops.kinema.optimize_motion()
        assert next(iter(trajectory._optimizers.values())) is optimizer
        assert solve._cache_size() == compiled

    def test_reopening_and_retiming_reuse_compiled_programs(self, arm6, modules, tmp_path):
        import bpy

        api = modules("api")
        optimize = modules("ops.optimize")
        trajectory = modules("solver.trajectory")
        api.add_waypoint(arm6, "a", HOME)
        api.add_waypoint(arm6, "b", HOME + OFFSETS[1])
        api.add_motion(arm6, "a", "b", 1, 21)
        assert api.generate(arm6).done
        path = str(tmp_path / "short.blend")
        name = arm6.name
        assert "FINISHED" in bpy.ops.wm.save_as_mainfile(filepath=path, copy=True)

        first = optimize.prepare(bpy.context, arm6)
        optimize.dispatch(first)
        first.pending.result()
        solve = first.optimizer._kernel()[0]
        compiled = solve._cache_size()
        assert compiled >= 1
        assert "FINISHED" in bpy.ops.wm.open_mainfile(filepath=path, load_ui=False)
        assert not trajectory._optimizers
        rig = bpy.data.objects[name]
        same = optimize.prepare(bpy.context, rig)
        assert same.optimizer is not first.optimizer
        assert same.optimizer.ready(same.robot)
        assert same.optimizer._kernel()[0] is solve
        optimize.dispatch(same)
        same.pending.result()
        assert solve._cache_size() == compiled

        rig.kinema_motions[0].frame_end = 41
        assert api.generate(rig).done
        longer = optimize.prepare(bpy.context, rig)
        assert longer.optimizer.size != same.optimizer.size
        optimize.dispatch(longer)
        longer.pending.result()
        assert longer.optimizer.ready(longer.robot)
        compiled = solve._cache_size()
        assert same.optimizer.ready(same.robot)
        optimize.dispatch(same)
        same.pending.result()
        assert solve._cache_size() == compiled

    def test_a_second_rig_compiles_nothing(self, arm6, builder, modules, fixture_dir):
        """A rig of the same robot -- or the same rig built again -- solves on the
        kernel already traced: one kernel for every optimizer, not one each."""
        import bpy

        trajectory = modules("solver.trajectory")
        _job(builder, arm6, ROOMY)
        assert "FINISHED" in bpy.ops.kinema.optimize_motion()
        (first,) = trajectory._optimizers.values()
        solve = first._fn[0]
        compiled = solve._cache_size()
        assert compiled >= 1

        arm6.select_set(False)
        second = _build_arm6(fixture_dir, builder, modules)
        _job(builder, second, ROOMY)
        optimize = modules("ops.optimize")
        job = optimize.prepare(bpy.context, second)
        # Not reported as compiling: the status says so before the solve, the result after.
        assert job.optimizer.ready(job.robot), "the second rig's solve was taken for a compile"
        optimize.dispatch(job)
        assert not job.compile_seconds
        written, _, message = optimize.finish(bpy.context, job)
        assert written, message
        # Only the latest optimizer is kept: the first rig's has gone, its kernel not.
        ((key, other),) = trajectory._optimizers.items()
        assert other is not first
        assert key[0] == second.session_uid, "precondition: the second rig's own"
        assert other._fn[0] is solve
        assert solve._cache_size() == compiled, "the second rig traced the kernel again"


class TestWhileSolving:
    """Blender stays live while a solve runs, so the rig can change before it lands."""

    def test_changing_a_root_constraint_target_prevents_writing(self, arm6, builder, modules):
        import bpy

        optimize = modules("ops.optimize")
        _job(builder, arm6, ROOMY)
        scene = bpy.context.scene
        root = arm6.pose.bones[builder.ROOT_BONE]
        target = bpy.data.objects.new("Base", None)
        scene.collection.objects.link(target)
        root.constraints.new("COPY_LOCATION").target = target
        for frame in (1, 91, 181):
            target.keyframe_insert("location", frame=frame)
        scene.frame_set(1)
        job = optimize.prepare(bpy.context, arm6)
        before = _keys(modules, arm6)
        assert not optimize._root_changed(scene, arm6, job)
        target.location.x = 0.01
        target.keyframe_insert("location", frame=91)
        scene.frame_set(1)
        assert root.matrix.translation.x == pytest.approx(0.0)
        written, kind, message = optimize.finish(bpy.context, job)
        assert (written, kind) == (False, "WARNING")
        assert "nothing was written" in message
        assert _keys(modules, arm6) == before
        assert scene.frame_current == 1

    @pytest.mark.parametrize("setup", ["plain", "on a workpiece", "among obstacles"])
    def test_a_robot_renamed_meanwhile_gets_its_keys(self, arm6, builder, modules, setup):
        """On a workpiece where the robot stands is in the job's fingerprint, and among
        obstacles in the model's."""
        import bpy

        optimize = modules("ops.optimize")
        if setup == "on a workpiece":
            _on_a_moving_workpiece(builder, arm6)
        else:
            _job(builder, arm6, ROOMY)
        if setup == "among obstacles":
            _in_the_way(builder, modules, arm6)
            assert optimize.steers_clear(arm6, bpy.context.scene), "precondition"
        job = optimize.prepare(bpy.context, arm6)
        optimize.dispatch(job)
        arm6.name = "Renamed"
        written, kind, message = optimize.finish(bpy.context, job)
        assert written and kind == "INFO", message

    @pytest.mark.parametrize(
        "change",
        [
            "hold",
            "limit",
            "tcp",
            "held joint dragged",
            "held joint's keys edited",
            "root posed",
            "frame rate",
            "tcp speed limit",
            "strip moved",
            "after strip moved",
        ],
    )
    def test_a_robot_changed_meanwhile_gets_nothing_written(
        self, arm6, builder, modules, change, monkeypatch
    ):
        import bpy

        optimize = modules("ops.optimize")
        if "strip" in change:
            # A strip to move: the job on the NLA, which is off by default.
            monkeypatch.setattr(modules("prefs").get_prefs(), "job_as_strips", True)
        _job(builder, arm6, ROOMY)
        held = builder.joint_bones(arm6)[0]
        if change.startswith("held"):
            held.kinema_ik_hold = True
        if change == "held joint dragged":
            # Placed by hand, as a rail often is: nothing keys it.
            ik = modules("ops.ik")
            curve = ik.joint_curves(arm6)[held.name]
            for container in ik.own_fcurve_containers(arm6):
                if curve in list(container):
                    container.remove(curve)
            assert held.name not in ik.joint_curves(arm6), "precondition: unkeyed"
        before = _keys(modules, arm6)
        job = optimize.prepare(bpy.context, arm6)
        optimize.dispatch(job)

        joint = builder.joint_bones(arm6)[2]
        if change == "hold":
            joint.kinema_ik_hold = True
        elif change == "limit":
            joint.bone[builder.PROP_VELOCITY] = 0.5
        elif change == "tcp":
            tcp = arm6.data.bones[arm6.get(builder.PROP_TCP_BONE) or builder.TCP_BONE]
            bpy.context.view_layer.objects.active = arm6
            bpy.ops.object.mode_set(mode="EDIT")
            arm6.data.edit_bones[tcp.name].head.z += 0.05
            bpy.ops.object.mode_set(mode="OBJECT")
        elif change == "tcp speed limit":
            arm6.kinema_tcp_speed_limit = 0.15
        elif change == "held joint dragged":
            held.rotation_euler[1] += 0.1
        elif change == "held joint's keys edited":
            modules("ops.ik").joint_curves(arm6)[held.name].keyframe_points[1].co.y += 0.1
        elif change == "root posed":
            arm6.pose.bones[builder.ROOT_BONE].location.x += 0.05
        elif change == "strip moved":
            # The last motion's strip, later in the NLA editor: nothing in the
            # Motions list has changed yet.
            strips = modules("ops.strips")
            last = arm6.kinema_motions[-1]
            strip = next(
                s for t in strips._job_tracks(arm6) for s in t.strips
                if (s.action_frame_start, s.action_frame_end) == (last.frame_start, last.frame_end)
            )
            strip.frame_start_ui += 10
        elif change == "after strip moved":
            # Not a motion's: it retimes nothing, but the job plays otherwise.
            strips = modules("ops.strips")
            strip = next(
                s for t in strips._job_tracks(arm6) for s in t.strips if s.name == strips.AFTER
            )
            strip.frame_start_ui += 10
        else:
            bpy.context.scene.render.fps = 24

        written, kind, message = optimize.finish(bpy.context, job)
        assert (written, kind) == (False, "WARNING")
        assert "nothing was written" in message
        assert _keys(modules, arm6) == before

    def test_scrubbing_meanwhile_still_gets_it_written(self, arm6, builder, modules):
        """A keyed held joint moves with the frame; the keys the solve read haven't changed."""
        import bpy

        optimize = modules("ops.optimize")
        _job(builder, arm6, ROOMY)
        builder.joint_bones(arm6)[0].kinema_ik_hold = True
        job = optimize.prepare(bpy.context, arm6)
        optimize.dispatch(job)
        bpy.context.scene.frame_set(90)

        written, _, message = optimize.finish(bpy.context, job)
        assert written, message

    @pytest.mark.parametrize("stage", ["dispatch", "poll"])
    def test_an_unexpected_error_ends_the_solve(self, arm6, builder, modules, monkeypatch, stage):
        """Not only a refusal: anything left running keeps the rig marked as optimizing."""
        import bpy

        optimize = modules("ops.optimize")
        _job(builder, arm6, ROOMY)
        reports = []
        running = _operator(optimize, optimize.prepare(bpy.context, arm6), reports)
        # Restored afterwards, so a failure here can't leave other tests' rig busy.
        monkeypatch.setattr(optimize, "_running", {arm6.session_uid})

        def broken(job):
            raise ValueError("a shape JAX didn't expect")

        if stage == "dispatch":
            monkeypatch.setattr(optimize, "dispatch", broken)
        else:
            running._job.pending = type("Pending", (), {"ready": broken})()
        timer = type("Event", (), {"type": "TIMER", "value": "NOTHING"})()
        operator = optimize.KINEMA_OT_optimize_motion
        assert operator.modal(running, bpy.context, timer) == {"CANCELLED"}
        assert not optimize.optimizing(arm6)
        assert running._job is None
        assert reports == [({"ERROR"}, "Optimize Motion failed: a shape JAX didn't expect")]

    def test_failed_modal_start_releases_the_job_and_timer(
        self, arm6, builder, modules, monkeypatch
    ):
        from types import SimpleNamespace

        import bpy

        optimize = modules("ops.optimize")
        _job(builder, arm6, ROOMY)
        job = optimize.prepare(bpy.context, arm6)
        monkeypatch.setattr(optimize, "active_rig", lambda context: arm6)
        monkeypatch.setattr(optimize, "prepare", lambda context, rig: job)
        monkeypatch.setattr(optimize, "_running", set())
        removed = []

        def fail(operator):
            raise RuntimeError("no window")

        manager = SimpleNamespace(
            windows=[],
            event_timer_add=lambda period, window: "timer",
            event_timer_remove=removed.append,
            modal_handler_add=fail,
        )
        reports = []
        running = _operator(optimize, None, reports)
        context = SimpleNamespace(window_manager=manager, window=None)
        operator = optimize.KINEMA_OT_optimize_motion
        assert operator.invoke(running, context, None) == {"CANCELLED"}
        assert removed == ["timer"]
        assert running._job is None
        assert not optimize.optimizing(arm6)
        assert reports == [({"ERROR"}, "Optimize Motion failed: no window")]

    def test_cancel_releases_the_job(self, arm6, builder, modules, monkeypatch):
        import weakref

        import bpy

        optimize = modules("ops.optimize")
        _job(builder, arm6, ROOMY)
        running = _operator(optimize, optimize.prepare(bpy.context, arm6), [])
        ref = weakref.ref(running._job)
        monkeypatch.setattr(optimize, "_running", {arm6.session_uid})
        optimize.KINEMA_OT_optimize_motion.cancel(running, bpy.context)
        assert not optimize.optimizing(arm6)
        assert ref() is None

    def test_an_unexpected_error_from_a_script_is_reported(
        self, arm6, builder, modules, monkeypatch
    ):
        """As from the panel: reported as Optimize Motion failing, with nothing written."""
        import bpy

        optimize = modules("ops.optimize")
        _job(builder, arm6, ROOMY)
        before = _keys(modules, arm6)

        def broken(job):
            raise ValueError("a shape JAX didn't expect")

        monkeypatch.setattr(optimize, "dispatch", broken)
        with pytest.raises(RuntimeError, match="Optimize Motion failed: a shape JAX didn't expect"):
            bpy.ops.kinema.optimize_motion()
        assert _keys(modules, arm6) == before

    @pytest.mark.parametrize("fails", ["before writing", "after writing began"])
    def test_a_failure_once_keys_are_written_still_finishes(
        self, arm6, builder, modules, monkeypatch, fails
    ):
        """Only a finished operator gets an undo step, which is what puts the job back."""
        import bpy

        optimize = modules("ops.optimize")
        _job(builder, arm6, ROOMY)
        before = _keys(modules, arm6)
        job = optimize.prepare(bpy.context, arm6)
        optimize.dispatch(job)
        reports = []
        running = _operator(optimize, job, reports)

        def broken(*args, **kwargs):
            raise ValueError("broken")

        if fails == "before writing":
            monkeypatch.setattr(optimize, "model_signature", broken)
        else:
            monkeypatch.setattr(modules("ops.waypoints"), "check_job", broken)
        result = optimize.KINEMA_OT_optimize_motion._finish(running, bpy.context, job)

        assert reports == [({"ERROR"}, "Optimize Motion failed: broken")]
        if fails == "before writing":
            assert result == {"CANCELLED"}
            assert _keys(modules, arm6) == before
        else:
            assert result == {"FINISHED"}
            assert _keys(modules, arm6) != before, "precondition: keys were written"


def _operator(optimize, job, reports):
    """A stand-in for the running operator: Blender makes the real one only in a window."""
    operator = optimize.KINEMA_OT_optimize_motion
    running = type(
        "Running",
        (),
        {
            "_timer": None,
            "_end": operator._end,
            "_finish": operator._finish,
            "report": lambda self, kind, message: reports.append((kind, message)),
        },
    )()
    running._job = job
    return running


class TestRefusing:
    def test_a_job_never_generated_is_refused(self, arm6, builder, modules):
        import bpy

        _teach(builder, arm6, ROOMY)
        before = _keys(modules, arm6)
        with pytest.raises(RuntimeError, match="Generate Motion first"):
            bpy.ops.kinema.optimize_motion()
        assert _keys(modules, arm6) == before

    def test_a_job_generated_before_the_waypoints_changed_is_refused(self, arm6, builder, modules):
        import bpy

        _job(builder, arm6, ROOMY)
        before = _keys(modules, arm6)
        _retime(arm6, arm6.kinema_waypoints[1], 70)
        with pytest.raises(RuntimeError, match="Generate Motion again"):
            bpy.ops.kinema.optimize_motion()
        assert _keys(modules, arm6) == before

    @pytest.mark.parametrize("case", ["line", "line, IK tip on joint6", "hold", "linear pause"])
    def test_a_move_into_a_joint_limit_is_refused_before_compiling(
        self, arm6, builder, modules, monkeypatch, case
    ):
        """The limits are kept, so no trajectory keeps to a line that runs a joint
        into one: said, naming the move, the joint and the frame, without the
        seconds a compile takes (#75). Walked to the tool, as the optimizer aims,
        with live IK's tip on another bone too. A hold on an object that turns the
        joint there is named as a hold."""
        import bpy

        optimize = modules("ops.optimize")
        if case in ("hold", "linear pause"):
            pause = "LINEAR" if case == "linear pause" else None
            label = _held_across_the_stop(builder, modules("ops.ik"), arm6, pause)
            expected = (
                rf"'{label}': following 'Turntable' runs joint6 into its limit near "
                r"frame \d+, so no motion within the limits keeps to it: 'Turntable' takes "
                r"the tool where the robot can't follow it"
            )
        else:
            _teach_at(builder, arm6, 1, ACROSS_THE_STOP[0], "JOINT", "a")
            _teach_at(builder, arm6, 21, ACROSS_THE_STOP[1], "LINEAR", "b")
            expected = (
                r"'b': the line runs joint6 into its limit near frame \d+, so no motion "
                r"within the limits keeps to it: a joint move can get there inside the limits"
            )
        assert "FINISHED" in bpy.ops.kinema.generate_motion()
        if case.endswith("joint6"):
            arm6.kinema_ik_tip = 5
            assert modules("solver.manager").tip_bone(arm6) == "joint6", "precondition"
        before = _keys(modules, arm6)
        compiled = []
        real = optimize.trajectory.optimizer
        monkeypatch.setattr(
            optimize.trajectory, "optimizer", lambda *a, **k: compiled.append(1) or real(*a, **k)
        )
        with pytest.raises(RuntimeError, match=expected):
            bpy.ops.kinema.optimize_motion()
        assert not compiled
        assert _keys(modules, arm6) == before

    def test_a_seven_axis_line_into_a_joint_limit_is_refused_before_compiling(
        self, fer, builder, modules, monkeypatch  # noqa: F811
    ):
        """As on a six-axis arm: a line on the Franka that no configuration follows
        inside the limits, which the spare joint can't help with (#166)."""
        import bpy

        optimize = modules("ops.optimize")
        _teach_at(builder, fer, 1, BELOW_THE_SHOULDER[0], "JOINT", "a")
        _teach_at(builder, fer, 41, BELOW_THE_SHOULDER[1], "LINEAR", "b")
        assert "FINISHED" in bpy.ops.kinema.generate_motion()
        before = _keys(modules, fer)
        compiled = []
        real = optimize.trajectory.optimizer
        monkeypatch.setattr(
            optimize.trajectory, "optimizer", lambda *a, **k: compiled.append(1) or real(*a, **k)
        )
        expected = (
            r"'b': the line runs fer_joint2 into its limit near frame \d+, so no motion "
            r"within the limits keeps to it: a joint move can get there inside the limits"
        )
        with pytest.raises(RuntimeError, match=expected):
            bpy.ops.kinema.optimize_motion()
        assert compiled == [], "compiled before refusing"
        assert _keys(modules, fer) == before

def _in_the_way(builder, modules, rig, frame=31, up=None, size=0.03, shape="BOX"):
    """An obstacle by the arm's outermost capsule on ``frame``, mid-way through move B.

    ``up`` above the capsule's middle: at :data:`CLIPPED`, the default, it
    reaches 33 mm into the arm; at 0 it is buried in it, 72 mm deep.
    """
    import bpy

    from .test_collision import _fit, _obstacle

    collision = modules("ops.collision")
    _fit(rig)
    bpy.context.scene.frame_set(frame)
    capsules = collision.capsules_of(rig)
    order = [pose_bone.name for pose_bone in builder.joint_bones(rig)]
    index = max(range(len(capsules)), key=lambda i: order.index(capsules[i].bone))
    a, b, _ = collision.capsule_ends(rig, capsules)
    rise = CLIPPED if up is None else up
    middle = (a[index] + b[index]) / 2.0 + np.array([0.0, 0.0, rise])
    obstacle = _obstacle("Post", tuple(middle), size=size, shape=shape)
    bpy.context.view_layer.objects.active = rig
    return obstacle


def _closest(rig):
    return min(
        (row for row in rig.kinema_motion_check if row.clearance_obstacle),
        key=lambda row: row.clearance,
    )


def _lug(builder, rig, radius=0.2, height=0.1, size=0.03):
    """A cube riding on joint 1, ``radius`` out from its axis and ``height`` up."""
    import bpy
    from mathutils import Matrix

    from .test_collision import CUBE_FACES

    mesh = bpy.data.meshes.new("Lug")
    side = (-size, size)
    mesh.from_pydata([(x, y, z) for x in side for y in side for z in side], [], CUBE_FACES)
    lug = bpy.data.objects.new("Lug", mesh)
    bpy.context.scene.collection.objects.link(lug)
    lug.parent, lug.parent_type = rig, "BONE"
    lug.parent_bone = builder.joint_bones(rig)[0].name
    bpy.context.view_layer.update()
    lug.matrix_world = Matrix.Translation((radius, 0.0, height))
    bpy.context.view_layer.update()
    return lug


def _joint_path(modules, builder, rig, frames):
    """(frames, joints): every joint's value on each frame, as it plays."""
    import bpy

    velocity = modules("ops.velocity")
    path = []
    for frame in frames:
        bpy.context.scene.frame_set(frame)
        path.append([velocity.joint_value(bone) for bone in builder.joint_bones(rig)])
    return np.array(path)


def _least_between_waypoints(modules, rig):
    """How close the robot comes to an obstacle on any frame but a waypoint's, in metres."""
    import bpy

    collision = modules("ops.collision")
    geometry = modules("rig.collision")
    obstacles = collision.obstacles(bpy.context)
    held = {
        frame for motion in rig.kinema_motions for frame in (motion.frame_start, motion.frame_end)
    }
    first, last = min(held), max(held)
    least = np.inf
    for frame in range(first, last + 1):
        if frame in held:
            continue
        bpy.context.scene.frame_set(frame)
        capsules = collision.capsules_of(rig)
        a, b, radii = collision.capsule_ends(rig, capsules)
        least = min(least, float(geometry.clearances(a, b, radii, obstacles).min()))
    return least


def _lug_through_a_post(builder, rig):
    """A lug on joint 1 and a post where it sweeps through on move B, and back on D."""
    import bpy

    from .test_collision import _fit, _obstacle

    lug = _lug(builder, rig)
    _job(builder, rig, ROOMY)
    _fit(rig)
    bpy.context.scene.frame_set(31)
    _obstacle("Post", tuple(lug.matrix_world.translation), size=0.03)
    bpy.context.view_layer.objects.active = rig
    assert "FINISHED" in bpy.ops.kinema.check_motion()
    assert _closest(rig).clearance_bone == builder.joint_bones(rig)[0].name
    assert _closest(rig).clearance < -0.05, "precondition: the lug goes through it"


class HurriedPast(AssertionError):
    """A joint hurried where a capsule can't be as far as asked: the one failure
    an expected-failure mark here expects.

    A test's own setup and preconditions fail as plain assertions, and so as failures.
    """


def _wind_back_and_overshoot(path):
    """How far a joint's ``path`` over one move goes back before it starts, and past its end."""
    sign = np.sign(path[-1] - path[0])
    return (
        max(0.0, float(-(sign * (path - path[0])).min())),
        max(0.0, float((sign * (path - path[-1])).max())),
    )


@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_wind_back_and_overshoot_are_measured_along_the_move(sign):
    """Either way the joint turns: back past its start, and on past its end."""
    path = sign * np.array([0.0, -0.2, 1.0, 2.3, 2.0])
    assert _wind_back_and_overshoot(path) == pytest.approx((0.2, 0.3))
    assert _wind_back_and_overshoot(sign * np.array([0.0, 1.0, 2.0])) == (0.0, 0.0)


class TestKeepingClear:
    @pytest.mark.parametrize(
        "robot", ["arm6", "arm6 with a tool", "arm6 on a track", "rail6", "mjcf_arm"]
    )
    def test_the_capsules_ride_the_solver_s_links(
        self, addon, fixture_dir, clean_scene, builder, modules, robot
    ):
        """Placed by the solver's own kinematics, each is where Blender shows it, in any pose."""
        import bpy

        from .test_collision import TestWhatALinkIs, _fit, _obstacle

        optimize, collision = modules("ops.optimize"), modules("ops.collision")
        name = robot.split()[0]
        path = fixture_dir / (f"{name}.xml" if name.startswith("mjcf") else f"{name}.urdf")
        assert "FINISHED" in bpy.ops.kinema.build_robot(filepath=str(path))
        rig = next(o for o in bpy.data.objects if builder.is_kinema_rig(o))
        bpy.context.view_layer.objects.active = rig
        rig.select_set(True)
        rig.kinema_solver_mode = "NUMPY"
        assert "FINISHED" in bpy.ops.kinema.add_ik()
        if robot.endswith("track"):
            assert "FINISHED" in bpy.ops.kinema.add_external_axis(axis_name="track")
        if robot.endswith("tool"):
            tcp = rig.get(builder.PROP_TCP_BONE) or builder.TCP_BONE
            TestWhatALinkIs._on_bone(rig, tcp, "Gripper", size=0.04, offset=(0.0, 0.0, 0.05))
        # Moved and turned, so the robot's own placement is in it too.
        rig.location, rig.rotation_euler = (0.3, -0.2, 0.1), (0.0, 0.0, 0.7)
        _fit(rig)
        _obstacle("FarAway", (5.0, 5.0, 5.0), size=0.1)
        bpy.context.view_layer.objects.active = rig

        solver, pyroki = optimize._model(rig)
        which, links, a, b = optimize.capsule_links(rig, pyroki)
        capsules = collision.capsules_of(rig)
        assert len(which) == len(capsules), "precondition: every capsule moves with a joint"
        if robot.endswith("tool"):
            assert any(capsules[i].bone == tcp for i in which), "precondition: one on the TCP"
        jax = pytest.importorskip("jax")
        import jaxlie

        column = {joint: index for index, joint in enumerate(pyroki.actuated_names)}
        manager = modules("solver.manager")
        random = np.random.default_rng(0)
        for _ in range(3):
            for pose_bone in builder.joint_bones(rig):
                low = pose_bone.bone.get(builder.PROP_LOWER, -1.0)
                high = pose_bone.bone.get(builder.PROP_UPPER, 1.0)
                prismatic = pose_bone.bone.get(builder.PROP_JOINT_TYPE) == "prismatic"
                value = float(random.uniform(max(low, -1.0), min(high, 1.0)))
                if prismatic:
                    pose_bone.location[1] = value
                else:
                    pose_bone.rotation_euler[1] = value
            bpy.context.view_layer.update()
            q = np.zeros(len(column))
            for pose_bone in builder.joint_bones(rig):
                if pose_bone.name in column:
                    q[column[pose_bone.name]] = modules("ops.velocity").joint_value(pose_bone)
            poses = jaxlie.SE3(pyroki.robot.forward_kinematics(jax.numpy.asarray(q))[links])
            placement = np.array(rig.matrix_world) @ manager.root_pose(rig)
            solved = [
                np.asarray(poses.apply(jax.numpy.asarray(ends))) @ placement[:3, :3].T
                + placement[:3, 3]
                for ends in (a, b)
            ]
            shown = collision.capsule_ends(rig, [capsules[i] for i in which])[:2]
            for got, expected in zip(solved, shown, strict=True):
                assert np.abs(got - expected).max() < 1e-4

    def test_a_job_through_an_obstacle_comes_back_clear_of_it(self, arm6, builder, modules):
        """The forearm swings through a post on move B; optimized, it goes round it."""
        import bpy

        optimize = modules("ops.optimize")
        _job(builder, arm6, ROOMY)
        _in_the_way(builder, modules, arm6)
        assert "FINISHED" in bpy.ops.kinema.check_motion()
        assert _closest(arm6).clearance < -0.02, "precondition: it hits the post"
        assert any("hits Post" in found for found in _problems(modules, arm6)["B"])

        job = optimize.prepare(bpy.context, arm6)
        assert job.problem.collision is not None
        optimize.dispatch(job)
        written, kind, message = optimize.finish(bpy.context, job)
        assert (written, kind) == (True, "INFO")
        assert "within every limit" in message and "mm clear at the closest" in message
        assert _problems(modules, arm6) == {"B": [], "C": [], "D": []}
        assert _closest(arm6).clearance >= arm6.kinema_keep_clear
        assert _waypoint_error_mm(modules, arm6) < 0.01
        line = next(row for row in arm6.kinema_motion_check if row.move == "LINEAR")
        assert 0.0 <= line.line_error < 1e-5

    def test_it_keeps_as_far_away_as_asked(self, arm6, builder, modules):
        import bpy

        _job(builder, arm6, ROOMY)
        _in_the_way(builder, modules, arm6)
        arm6.kinema_keep_clear = 0.04
        assert "FINISHED" in bpy.ops.kinema.optimize_motion()
        assert 0.04 <= _closest(arm6).clearance < 0.045

    def test_a_post_buried_in_the_arm_is_gone_round_within_the_limits(
        self, arm6, builder, modules
    ):
        """Deep in, a weak pull still takes the arm all the way out: nothing holds it."""
        import bpy

        _job(builder, arm6, ROOMY)
        _in_the_way(builder, modules, arm6, up=0.0)
        assert "FINISHED" in bpy.ops.kinema.check_motion()
        assert _closest(arm6).clearance < -0.07, "precondition: buried"

        assert "FINISHED" in bpy.ops.kinema.optimize_motion()
        assert _closest(arm6).clearance >= arm6.kinema_keep_clear
        assert _problems(modules, arm6) == {"B": [], "C": [], "D": []}
        assert _waypoint_error_mm(modules, arm6) < 0.01

    @pytest.mark.parametrize("frame", [1, 121])
    def test_where_it_can_t_keep_clear_the_job_stays_as_taught(
        self, arm6, builder, modules, frame
    ):
        """A post on the job's pinned first frame, or on waypoint C: no amount of pulling
        clears it there, and pulling hard would wreck the job round it instead."""
        import bpy

        _job(builder, arm6, ROOMY)
        _in_the_way(builder, modules, arm6, frame=frame, up=0.0)
        assert "FINISHED" in bpy.ops.kinema.check_motion()
        before = {row.name: row.clearance for row in arm6.kinema_motion_check}
        assert _closest(arm6).clearance_frame == frame, "precondition: hit there"
        if frame == 1:
            assert before["D"] < 0.0, "precondition: D clips it too, elsewhere"

        assert "FINISHED" in bpy.ops.kinema.optimize_motion()
        assert _waypoint_error_mm(modules, arm6) < 0.01
        closest = _closest(arm6)
        assert (closest.clearance_frame, closest.clearance_obstacle) == (frame, "Post")
        assert closest.clearance < -0.07
        for row in arm6.kinema_motion_check:
            assert row.speed_ratio < 1.05 and row.accel_ratio < 1.05, row.name
        if frame == 1:
            row = next(row for row in arm6.kinema_motion_check if row.name == "D")
            assert row.clearance >= arm6.kinema_keep_clear

    @pytest.mark.parametrize("keep", [0.01, 0.02, 0.03, 0.05])
    def test_a_sweep_of_keep_clear_by_never_ends_inside_the_crate(
        self, arm6, builder, modules, keep
    ):
        """A crate the arm swings 160 mm into, on move B and back on D.

        Every solve has to go round it. Before a stalled solve was solved again
        and the hinges rounded, it ended 63 mm in at 20 mm: jaxls gave up while
        the cost was still falling.

        Move D starts and ends far from the crate, so it keeps all that's asked,
        within the half millimetre the report allows. Move B starts on the job's
        pinned first frame, 7.5 mm from it, and can only be clear.
        """
        import bpy

        _job(builder, arm6, ROOMY)
        _in_the_way(builder, modules, arm6, up=0.0, size=CRATE)
        assert "FINISHED" in bpy.ops.kinema.check_motion()
        assert _closest(arm6).clearance < -0.15, "precondition: deep in"
        before = {row.name: row.clearance for row in arm6.kinema_motion_check}
        assert before["D"] < -0.1, "precondition: deep in on the way back too"

        arm6.kinema_keep_clear = keep
        assert "FINISHED" in bpy.ops.kinema.optimize_motion()
        assert _closest(arm6).clearance > 0.0
        rows = {row.name: row for row in arm6.kinema_motion_check}
        assert rows["D"].clearance >= keep - 0.0005
        assert _waypoint_error_mm(modules, arm6) < 0.01

    def test_a_solve_that_stops_short_is_solved_again(self, arm6, builder, modules):
        """A smaller crate, and a last move with barely the frames for its swing.

        jaxls's first pass ends after 10 iterations on the size of its last
        step, with the cost still falling and, left there, the arm 115 mm in.
        Solved again from there, with its damping reset, it goes round.
        """
        import bpy

        optimize = modules("ops.optimize")
        _job(builder, arm6, TIGHT)
        _in_the_way(builder, modules, arm6, up=0.0, size=SMALL_CRATE)
        arm6.kinema_keep_clear = 0.03
        job = optimize.prepare(bpy.context, arm6)
        optimize.dispatch(job)
        written, _, _ = optimize.finish(bpy.context, job)
        assert written
        # The start at the one saturation throughout: the restarts, unmixed.
        passes = job.pending.passes(start=0)
        assert not passes[0].settled, "precondition: the first pass stopped short"
        assert len(passes) > 1
        for before, after in itertools.pairwise(passes):
            assert after.before == min(before.before, before.after)
        assert _closest(arm6).clearance > 0.025

    def test_more_frames_past_this_crate_is_never_worse(self, arm6, builder, modules):
        """The same job past the same crate, its last move, D, given more frames each time.

        Room to spare should only help. Before, at 30 mm, 161 frames ended 3 mm
        clear and 166 ended 90 mm in. Now move D comes out 6.8 mm in at 161
        frames, then 26.9, 29.5, 30.4, 30.6 and 30.9 mm clear.

        This holds for this scene, not every scene: on the 80 mm crate with a
        short last move, at Keep Clear By 50 mm, 161 frames end 39.7 mm clear
        and 166 end 65.1 mm in. Steps 3 and 4 of #98 are for that.
        """
        import bpy

        _job(builder, arm6, ROOMY)
        _in_the_way(builder, modules, arm6, up=0.0, size=CRATE)
        arm6.kinema_keep_clear = 0.03
        last = max(arm6.kinema_motions, key=lambda motion: motion.frame_end)
        reached = []
        for end in (161, 166, 171, 176, 181, 211):
            last.frame_end = end
            assert "FINISHED" in bpy.ops.kinema.generate_motion()
            assert "FINISHED" in bpy.ops.kinema.optimize_motion()
            rows = {row.name: row for row in arm6.kinema_motion_check}
            reached.append(rows["D"].clearance)
        for fewer, more in itertools.pairwise(reached):
            assert more >= fewer - 0.001, [round(1000 * r, 1) for r in reached]

    @pytest.mark.parametrize("keep", [0.01, 0.02, 0.03])
    def test_where_one_solve_settles_inside_the_other_goes_round(
        self, arm6, builder, modules, keep
    ):
        """The crate 60 mm higher: move B can go round it, but a solve settles inside.

        Solved one way only, from the job as it plays, B ended 42 to 47 mm in
        at each of these, the same before and after the solve was solved two
        ways: no flip, but somewhere a solve stops, the pull having levelled
        off. The second start, its pull stronger for its first passes, goes
        round, and costs less, so it is kept.
        """
        import bpy

        _job(builder, arm6, ROOMY)
        _in_the_way(builder, modules, arm6, up=0.06, size=CRATE)
        assert "FINISHED" in bpy.ops.kinema.check_motion()
        assert _closest(arm6).clearance < -0.1, "precondition: deep in"

        arm6.kinema_keep_clear = keep
        assert "FINISHED" in bpy.ops.kinema.optimize_motion()
        assert _least_between_waypoints(modules, arm6) > 0.0
        assert _waypoint_error_mm(modules, arm6) < 0.01

    def test_the_second_start_doesn_t_end_settled_on_its_schedule(self, arm6, builder, modules):
        """TIGHT past the crate at 40 mm, where the second start's first pass, at
        the schedule's 0.2, ends on jaxls's cost or gradient rule.

        The starting motion matters. Before easing joint/line transitions
        (#219), this happened at 20 mm. That case now stops on step size.

        That settles the problem at 0.2, not the one each pass is judged by, so
        the start goes on, as it would after any pass that stopped short and
        gained. It used to end there. And the iterations reported are the kept
        start's alone, where they were both starts' together.
        """
        import bpy

        optimize = modules("ops.optimize")
        trajectory = modules("solver.trajectory")
        _job(builder, arm6, TIGHT)
        _in_the_way(builder, modules, arm6, up=0.0, size=CRATE)
        arm6.kinema_keep_clear = 0.04
        job = optimize.prepare(bpy.context, arm6)
        optimize.dispatch(job)
        written, _, _ = optimize.finish(bpy.context, job)
        assert written
        passes = job.pending.passes(start=1)
        assert passes[0].saturation > trajectory.SATURATION
        assert passes[0].settled, "precondition: the first scheduled pass settles"
        gained = passes[0].after < passes[0].before * (1.0 - trajectory.RESTART_GAIN)
        assert gained, "precondition: settling is the only reason to stop"
        assert len(passes) > 1

        _, iterations = job.pending.result()
        assert iterations == sum(each.iterations for each in job.pending.passes())
        assert len(job.pending.ended()) == 2

    @pytest.mark.parametrize("keep, change", [(0.01, "one frame more"), (0.03, "B 1 mm along x")])
    def test_a_small_change_to_the_job_doesn_t_flip_it(self, arm6, builder, modules, keep, change):
        """The crate again, move D ending at 171: a frame more, or waypoint B 1 mm over.

        Solved one way only, from the job as it plays, the job as it was came
        out 8.2 and 9.9 mm clear, and these 90.6 and 109.3 mm in: the solve
        settled inside the crate, where the pull levels off. Solved a second
        way too, a larger saturation first, and the cheaper kept, each comes
        out as clear as before.
        """
        import bpy
        from mathutils import Vector

        _job(builder, arm6, ROOMY)
        _in_the_way(builder, modules, arm6, up=0.0, size=CRATE)
        arm6.kinema_keep_clear = keep
        last = max(arm6.kinema_motions, key=lambda motion: motion.frame_end)
        last.frame_end = 171
        assert "FINISHED" in bpy.ops.kinema.generate_motion()
        assert "FINISHED" in bpy.ops.kinema.optimize_motion()
        before = _least_between_waypoints(modules, arm6)
        assert before > 0.0, "precondition: the job as it was comes out clear"

        if change == "one frame more":
            last.frame_end = 172
        else:
            marker = next(w for w in arm6.kinema_waypoints if w.name == "B").marker
            moved = marker.matrix_basis.copy()
            moved.translation = moved.translation + Vector((0.001, 0.0, 0.0))
            marker.matrix_basis = moved
            bpy.context.view_layer.update()
        assert "FINISHED" in bpy.ops.kinema.generate_motion()
        assert "FINISHED" in bpy.ops.kinema.optimize_motion()
        after = _least_between_waypoints(modules, arm6)
        assert after > 0.0 and abs(after - before) < 0.002, (before, after)

    def test_a_waypoint_taught_closer_than_asked_leaves_the_frames_round_it_alone(
        self, arm6, builder, modules
    ):
        """A post 8.7 mm from the arm at waypoint C, with Keep Clear By at 50 mm.

        The waypoint holds the arm there, so the frames either side can't be
        50 mm clear either. Asked to be, each costs, and leaving C faster is
        all that lowers it. Measured from C, 2, 5 and 10 frames into move D:
        0.015, 0.031 and 0.069 rad with obstacles off; solved once, asked for
        50 mm, 0.030, 0.111 and 0.241. Solved again with that pair asked on
        move D for no more than its 8.7 mm at C, the same as with obstacles off.
        """
        import bpy

        c = ROOMY[2] - ROOMY[0]
        frames = range(ROOMY[0], ROOMY[-1] + 1)
        _job(builder, arm6, ROOMY)
        _in_the_way(builder, modules, arm6, frame=ROOMY[2], up=0.10)
        assert "FINISHED" in bpy.ops.kinema.check_motion()
        row = next(row for row in arm6.kinema_motion_check if row.name == "D")
        assert row.clearance_frame == ROOMY[2], "precondition: closest at C"
        assert 0.0 < row.clearance < 0.02, "precondition: taught closer than asked"

        arm6.kinema_avoid_obstacles = False
        assert "FINISHED" in bpy.ops.kinema.optimize_motion()
        free = _joint_path(modules, builder, arm6, frames)
        arm6.kinema_avoid_obstacles = True
        arm6.kinema_keep_clear = 0.05
        assert "FINISHED" in bpy.ops.kinema.generate_motion()
        assert "FINISHED" in bpy.ops.kinema.optimize_motion()
        kept = _joint_path(modules, builder, arm6, frames)
        for k in (2, 5, 10):
            left_free = np.abs(free[c + k] - free[c]).max()
            left_kept = np.abs(kept[c + k] - kept[c]).max()
            if left_kept > 1.25 * left_free + 0.005:
                raise HurriedPast((k, left_kept, left_free))

    def test_the_base_does_not_rush_back_to_a_close_pin(self, arm6, builder, modules):
        """One base turn in 100 frames. The last pose holds joint3 58 mm from the box.

        On #192's first solve the arm gets farther out mid-move, so the pair
        is not conceded. At 100 and 250 mm the base overshot by 0.48 and
        0.92 rad, returning 0.13 and 0.17 rad in the last five frames alone.
        """
        import bpy

        api = modules("api")
        bpy.context.scene.render.fps = 24
        api.add_waypoint(arm6, "A", list(HOME))
        api.add_waypoint(arm6, "B", list(HOME + np.array([0.9, 0, 0, 0, 0, 0])))
        api.add_motion(arm6, "A", "B", 1, 101)
        assert api.generate(arm6).done
        _in_the_way(builder, modules, arm6, frame=65, up=0.09, size=0.03)
        frames = range(1, 102)

        arm6.kinema_avoid_obstacles = False
        assert "FINISHED" in bpy.ops.kinema.optimize_motion()
        free = _joint_path(modules, builder, arm6, frames)[:, 0]
        approach = abs(free[-1] - free[-6])
        arm6.kinema_avoid_obstacles = True
        for keep in (0.05, 0.10, 0.25):
            arm6.kinema_keep_clear = keep
            assert "FINISHED" in bpy.ops.kinema.generate_motion()
            assert "FINISHED" in bpy.ops.kinema.optimize_motion()
            base = _joint_path(modules, builder, arm6, frames)[:, 0]
            assert base[[0, -1]] == pytest.approx([0.0, 0.9], abs=1e-4)
            assert max(_wind_back_and_overshoot(base)) < 0.03, keep
            assert abs(base[-1] - base[-6]) <= 1.25 * approach + 0.005, keep
            row = _closest(arm6)
            assert row.speed_ratio <= 1.0 and row.accel_ratio <= 1.0
            if keep == 0.05:
                assert row.clearance >= keep
            else:
                assert row.clearance_frame == 101
                assert row.clearance == pytest.approx(0.058, abs=0.001)

    def test_a_retry_over_a_limit_is_discarded_before_keying(
        self, arm6, builder, modules, monkeypatch
    ):
        import bpy

        optimize = modules("ops.optimize")
        trajectory = modules("solver.trajectory")
        _job(builder, arm6, ROOMY)
        _in_the_way(builder, modules, arm6)
        arm6.kinema_keep_clear = 0.05
        job = optimize.prepare(bpy.context, arm6)
        problem = job.problem
        clear = np.full_like(trajectory.asked(problem.collision), 0.1)
        clear[0, 0, 0] = 0.01
        # Simulate both completed solves. The retry has a single huge jump.
        first = problem.q_init.copy()
        name, column = job.free[0]
        first[3, column] += 0.001  # Distinguish the first solve from the generated keys.
        retry = first.copy()
        retry[3, column] += 10.0
        results = iter([first, retry])

        def dispatch(robot, problem):
            return trajectory.Pending(
                q=next(results), iterations=7, own=slice(None),
                clear=(clear, clear), count=clear.shape[1:],
            )

        monkeypatch.setattr(job.optimizer, "dispatch", dispatch)
        optimize.dispatch(job)
        original = job.pending
        assert optimize.solve_again(job)
        assert not optimize.solve_again(job)
        written, _, message = optimize.finish(bpy.context, job)
        assert written and "kept the first solve" in message
        assert "14 iterations" in message
        assert job.pending is original and job.problem is problem
        assert not job.conceded
        curves = modules("ops.ik").joint_curves(arm6)
        for bone, index in job.free:
            keyed = [curves[bone].evaluate(frame) for frame in range(job.first, job.last + 1)]
            np.testing.assert_allclose(keyed, first[:, index], atol=1e-6)
        assert curves[name].evaluate(job.first + 3) != pytest.approx(retry[3, column])

    def test_a_lug_that_can_t_get_clear_doesn_t_hurry_past(self, arm6, builder, modules):
        """A lug on joint 1, swept through a post on move B and back through it on D.

        Only joint 1 moves the lug, and it can't turn the other way round, so
        the lug can't get clear. Each frame it spends in the post costs, and
        fewer such frames is all a solve can do about it. Solved once, at
        10 mm, it winds joint 1 back 0.28 rad and overshoots 0.07 on move B, at
        1.03 times the speed limit. The solve leaves the lug where it was in
        the post, so it is solved again asking that pair for no more than it
        had: no wind-back or overshoot on B, 0.006 rad back on D, and 0.43 and
        0.93 of the speed limit.
        """
        import bpy

        _lug_through_a_post(builder, arm6)
        assert "FINISHED" in bpy.ops.kinema.optimize_motion()
        path = _joint_path(modules, builder, arm6, range(ROOMY[0], ROOMY[-1] + 1))[:, 0]
        assert np.isfinite(path).all()
        for start, end in itertools.pairwise(ROOMY):
            wind, over = _wind_back_and_overshoot(path[start - 1 : end])
            if wind > LUG_BOUND or over > LUG_BOUND:
                raise HurriedPast((start, end, wind, over))
        for row in arm6.kinema_motion_check:
            if row.speed_ratio > 1.0:
                raise HurriedPast((row.name, row.speed_ratio))

    def test_a_close_pin_does_not_undo_a_conceded_crossing(self, arm6, builder, modules):
        """A second box approaches joint3 at C while the lug still has to cross the post."""
        import bpy

        optimize = modules("ops.optimize")
        trajectory = modules("solver.trajectory")
        _lug_through_a_post(builder, arm6)
        c = ROOMY[2]
        box = _in_the_way(builder, modules, arm6, frame=c, up=0.10)
        height = box.location.z
        for offset, rise in ((-2, 0.3), (-1, 0.008), (0, 0), (1, 0.008), (2, 0.3)):
            box.location.z = height + rise
            box.keyframe_insert("location", frame=c + offset)
        bpy.context.scene.frame_set(ROOMY[0])
        job = optimize.prepare(bpy.context, arm6)
        optimize.dispatch(job)
        reached = job.pending.clearances()
        conceded = trajectory.conceded(
            job.problem.collision, job.pending.clearances(taught=True), reached, job.stretches
        )
        assert conceded.allow.min() < -0.05, "precondition: the lug is conceded"
        assert trajectory.eased(conceded, job.segments, reached, job.stretches) is not None
        assert optimize.solve_again(job)
        assert not optimize.solve_again(job)
        written, _, message = optimize.finish(bpy.context, job)
        assert written and "solved again" in message
        path = _joint_path(modules, builder, arm6, range(1, ROOMY[-1] + 1))[:, 0]
        for start, end in itertools.pairwise(ROOMY):
            assert max(_wind_back_and_overshoot(path[start - 1 : end])) <= LUG_BOUND

    def test_from_the_panel_it_is_solved_again_too(self, arm6, builder, modules, monkeypatch):
        """The lug again, the operator run as the panel runs it: a solve, then one more."""
        import bpy

        optimize = modules("ops.optimize")
        _lug_through_a_post(builder, arm6)
        reports = []
        running = _operator(optimize, optimize.prepare(bpy.context, arm6), reports)
        monkeypatch.setattr(optimize, "_running", {arm6.session_uid})
        timer = type("Event", (), {"type": "TIMER", "value": "NOTHING"})()
        operator = optimize.KINEMA_OT_optimize_motion
        assert operator.modal(running, bpy.context, timer) == {"RUNNING_MODAL"}
        running._job.pending.result()
        assert operator.modal(running, bpy.context, timer) == {"RUNNING_MODAL"}
        assert running._job.solves == 2
        running._job.pending.result()
        assert operator.modal(running, bpy.context, timer) == {"FINISHED"}
        assert not optimize.optimizing(arm6)
        assert running._job is None
        kind, message = reports[-1]
        assert "solved again, asking less of what couldn't get clear" in message, message

    def test_unticked_it_goes_through_as_before(self, arm6, builder, modules):
        import bpy

        optimize = modules("ops.optimize")
        _job(builder, arm6, ROOMY)
        _in_the_way(builder, modules, arm6)
        arm6.kinema_avoid_obstacles = False
        job = optimize.prepare(bpy.context, arm6)
        assert job.problem.collision is None and job.optimizer.shape is None
        optimize.dispatch(job)
        written, _, message = optimize.finish(bpy.context, job)
        assert written and "clear" not in message
        assert _closest(arm6).clearance < -0.02

    def test_an_obstacle_that_moves_is_kept_clear_of_where_it_is(self, arm6, builder, modules):
        """Keyed far off on the job's first frame, and into the arm's way by frame 31."""
        import bpy

        _job(builder, arm6, ROOMY)
        post = _in_the_way(builder, modules, arm6)
        where = post.location.copy()
        post.keyframe_insert("location", frame=31)
        post.location = (where.x, where.y, where.z + 2.0)
        post.keyframe_insert("location", frame=1)
        post.keyframe_insert("location", frame=61)
        bpy.context.view_layer.objects.active = arm6
        assert "FINISHED" in bpy.ops.kinema.check_motion()
        assert _closest(arm6).clearance < -0.02, "precondition: it hits the post"

        assert "FINISHED" in bpy.ops.kinema.optimize_motion()
        assert _closest(arm6).clearance >= arm6.kinema_keep_clear

    def test_a_robot_carried_along_keeps_clear_where_it_is_carried(self, arm6, builder, modules):
        """The robot's object keyed to move: the obstacles are measured from where it is."""
        import bpy

        _job(builder, arm6, ROOMY)
        post = _in_the_way(builder, modules, arm6)
        post.location.y += 0.5
        arm6.keyframe_insert("location", frame=1)
        arm6.location.y += 0.5
        arm6.keyframe_insert("location", frame=31)
        arm6.keyframe_insert("location", frame=181)
        bpy.context.view_layer.objects.active = arm6
        assert "FINISHED" in bpy.ops.kinema.check_motion()
        assert _closest(arm6).clearance < -0.02, "precondition: it hits the post"

        assert "FINISHED" in bpy.ops.kinema.optimize_motion()
        assert _closest(arm6).clearance >= arm6.kinema_keep_clear

    def test_capsules_the_meshes_have_outgrown_are_refused(self, arm6, builder, modules):
        import bpy

        collision = modules("ops.collision")
        _job(builder, arm6, ROOMY)
        _in_the_way(builder, modules, arm6)
        next(iter(collision.link_meshes(arm6).values()))[0].location.x += 0.05
        bpy.context.view_layer.update()
        assert collision.capsules_stale(arm6), "precondition: stale"
        before = _keys(modules, arm6)
        with pytest.raises(RuntimeError, match="Fit Again, or untick Avoid Obstacles"):
            bpy.ops.kinema.optimize_motion()
        assert _keys(modules, arm6) == before
        arm6.kinema_avoid_obstacles = False
        assert "FINISHED" in bpy.ops.kinema.optimize_motion()

    def test_a_link_with_no_frame_to_place_its_capsules_by_is_refused(
        self, arm6, builder, modules
    ):
        """Left out of the solve instead, its capsules would go through the post."""
        import bpy

        collision = modules("ops.collision")
        _job(builder, arm6, ROOMY)
        _in_the_way(builder, modules, arm6)
        node = arm6.data.bones[collision.capsules_of(arm6)[-1].bone]
        while builder.PROP_CHILD_LINK not in node:
            node = node.parent
        del node[builder.PROP_LINK_CORRECTION]
        assert not collision.capsules_stale(arm6), "precondition: the capsules still fit"
        before = _keys(modules, arm6)
        with pytest.raises(RuntimeError, match=f"ride {node.name}, which records no link frame"):
            bpy.ops.kinema.optimize_motion()
        assert _keys(modules, arm6) == before
        arm6.kinema_avoid_obstacles = False
        assert "FINISHED" in bpy.ops.kinema.optimize_motion()

    @pytest.mark.parametrize(
        "change",
        [
            "obstacle moved", "keep clear", "unticked", "capsules cleared", "robot moved",
            "capsule changed", "meshes outgrew the capsules",
        ],
    )
    def test_a_cell_changed_meanwhile_gets_nothing_written(self, arm6, builder, modules, change):
        import bpy

        optimize = modules("ops.optimize")
        collision = modules("ops.collision")
        _job(builder, arm6, ROOMY)
        post = _in_the_way(builder, modules, arm6)
        before = _keys(modules, arm6)
        job = optimize.prepare(bpy.context, arm6)
        optimize.dispatch(job)
        source = arm6.kinema_capsules_source

        if change == "capsule changed":
            arm6.kinema_capsules[-1].radius += 0.01
        elif change == "meshes outgrew the capsules":
            next(iter(collision.link_meshes(arm6).values()))[0].location.x += 0.05
        elif change == "obstacle moved":
            post.location.x += 0.1
        elif change == "keep clear":
            arm6.kinema_keep_clear = 0.05
        elif change == "unticked":
            arm6.kinema_avoid_obstacles = False
        elif change == "capsules cleared":
            bpy.context.view_layer.objects.active = arm6
            assert "FINISHED" in bpy.ops.kinema.clear_capsules()
        else:
            arm6.location.x += 0.1
        bpy.context.view_layer.update()
        if change in ("capsule changed", "meshes outgrew the capsules"):
            # Neither refits: the meshes' fingerprint is the one the solve began with.
            assert arm6.kinema_capsules_source == source, "precondition: not fitted again"
            outgrown = change == "meshes outgrew the capsules"
            assert collision.capsules_stale(arm6) == outgrown, "precondition"

        written, kind, message = optimize.finish(bpy.context, job)
        assert (written, kind) == (False, "WARNING")
        assert "nothing was written" in message
        assert _keys(modules, arm6) == before

    def test_another_obstacle_compiles_nothing(self, arm6, builder, modules):
        """Obstacles are padded to a count, so a kernel serves a cell until it outgrows it."""
        import bpy

        from .test_collision import _obstacle

        trajectory = modules("solver.trajectory")
        _job(builder, arm6, ROOMY)
        _in_the_way(builder, modules, arm6)
        assert "FINISHED" in bpy.ops.kinema.optimize_motion()
        (optimizer,) = trajectory._optimizers.values()
        solve = optimizer._fn[0]
        # The kernel is shared by every optimizer, so it may hold traces from
        # before this test: what counts is that the second solve adds none.
        compiled = solve._cache_size()
        assert compiled >= 1

        _obstacle("Wall", (2.0, 0.0, 0.5), size=0.2)
        bpy.context.view_layer.objects.active = arm6
        assert "FINISHED" in bpy.ops.kinema.optimize_motion()
        assert next(iter(trajectory._optimizers.values())) is optimizer
        assert solve._cache_size() == compiled


    def test_the_collision_panel_offers_it(self, arm6, builder, modules):
        """Drawn into a layout that records it: real properties, greyed out when unticked."""
        import types

        import bpy

        panel = modules("ui.panel")
        log = []

        class Layout:
            use_property_split = enabled = alert = False
            alignment, scale_y = "", 1.0

            def __init__(self):
                self.active = True

            def row(self, **_):
                made = Layout()
                log.append(("layout", made))
                return made

            column = box = split = row

            def separator(self, **_):
                pass

            def label(self, *, text="", icon="NONE"):
                log.append(("label", text))

            def prop(self, data, name, **_):
                log.append(("prop", data, name, self))

            def operator(self, idname, **_):
                return types.SimpleNamespace()

        _job(builder, arm6, ROOMY)
        _in_the_way(builder, modules, arm6)
        for avoid in (True, False):
            arm6.kinema_avoid_obstacles = avoid
            log.clear()
            panel.KINEMA_PT_collision.draw(types.SimpleNamespace(layout=Layout()), bpy.context)
            drawn = {entry[2]: entry[3] for entry in log if entry[0] == "prop" and entry[1] == arm6}
            assert set(drawn) == {
                "kinema_optimize_traces", "kinema_avoid_obstacles", "kinema_keep_clear"
            }
            assert all(name in arm6.bl_rna.properties for name in drawn)
            assert drawn["kinema_optimize_traces"].active
            assert drawn["kinema_avoid_obstacles"].active
            assert drawn["kinema_keep_clear"].active is avoid
            assert ("label", "Optimize Motion") in log
