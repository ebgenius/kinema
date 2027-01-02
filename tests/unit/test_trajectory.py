"""Optimize Motion's problem, outside Blender: padding, and the limits it keeps to.

The claims checked here:
- a job is padded to its bucket with the robot at rest either side, pinned,
  and nothing asked of the tool there;
- the speed and acceleration costs measure exactly what the Motion Check
  measures, so a job the solve keeps within its limits is one the check passes;
- a move's frames-needed estimate counts only its own frames;
- the limit costs are made by the jaxls the problem is, and forgetting drops them;
- the collision cost measures what the Motion Check measures, box, sphere and
  floor, costs nothing where a capsule keeps far enough away, and has a
  gradient everywhere; capsules and obstacles are padded to a count, with the
  padding asking nothing, and the obstacles stand still with the robot either
  side of the job.
"""

from __future__ import annotations

import math
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from ..conftest import load_addon_module

trajectory = load_addon_module("solver.trajectory")
base = load_addon_module("solver.base")
velocity = load_addon_module("rig.velocity")
check = load_addon_module("rig.motion_check")
geometry = load_addon_module("rig.collision")


def _problem(frames=10, dof=2):
    q = np.linspace(0.0, 1.0, frames)[:, None] * np.arange(1, dof + 1)
    return trajectory.Problem(
        q_init=q,
        targets=np.repeat(np.eye(4)[None], frames, axis=0),
        position_weight=np.ones(frames),
        orientation_weight=np.ones(frames),
        prior=q.copy(),
        prior_weight=np.full((frames, dof), trajectory.JOB_WEIGHT),
        speed_limit=np.full(dof, 2.0),
        acceleration_limit=np.full(dof, 5.0),
        dt=1.0 / 30.0,
        link_index=3,
    )


class TestPadding:
    def test_a_job_is_padded_to_the_next_bucket(self):
        assert trajectory.bucket(1) == trajectory.BUCKETS[0]
        assert trajectory.bucket(32) == 32
        assert trajectory.bucket(33) == 64
        assert trajectory.bucket(trajectory.BUCKETS[-1]) == trajectory.BUCKETS[-1]

    def test_a_job_too_long_for_every_bucket_is_refused(self):
        """In the job's own frames: the rest frames either side are the solver's."""
        rest = 2 * trajectory.REST_FRAMES
        most = trajectory.BUCKETS[-1] - rest
        expected = f"a job of {most + 1} frames .* the most is {most}"
        with pytest.raises(base.SolverError, match=expected):
            trajectory.bucket(most + 1 + rest)

    def test_the_robot_rests_either_side_of_the_job(self):
        """Held at its first and last values, pinned, and nothing asked of the tool."""
        problem = _problem(frames=10)
        padded, own = trajectory.at_rest(problem)
        rest = trajectory.REST_FRAMES

        assert padded.frames == trajectory.bucket(10 + 2 * rest) == 32
        assert (own.start, own.stop) == (rest, rest + 10)
        np.testing.assert_array_equal(padded.q_init[own], problem.q_init)
        after = padded.frames - own.stop
        first, last = problem.q_init[:1], problem.q_init[-1:]
        np.testing.assert_array_equal(padded.q_init[:rest], first.repeat(rest, 0))
        np.testing.assert_array_equal(padded.q_init[own.stop:], last.repeat(after, 0))
        np.testing.assert_array_equal(padded.prior[own.stop:], problem.prior[-1:].repeat(after, 0))
        assert (padded.prior_weight[:rest] == trajectory.PIN_WEIGHT).all()
        assert (padded.prior_weight[own.stop:] == trajectory.PIN_WEIGHT).all()
        np.testing.assert_array_equal(padded.prior_weight[own], problem.prior_weight)
        assert not padded.position_weight[:rest].any()
        assert not padded.orientation_weight[own.stop:].any()
        assert padded.position_weight[own].all()


def _rounded(over, band=None):
    """What the limit costs make of ``over``: a hinge with its corner rounded."""
    band = trajectory.LIMIT_BAND if band is None else band
    over = np.asarray(over, dtype=float)
    return np.where(over < band, np.clip(over, 0.0, band) ** 2 / (2.0 * band), over - band / 2.0)


class TestTheHinge:
    """Nothing within, the excess past, and no corner for a step to fall off."""

    jnp = pytest.importorskip("jax.numpy")

    def test_nothing_within_and_the_excess_past_the_band(self):
        over = np.array([-1.0, -1e-3, 0.0, 0.3, 0.5])
        got = np.asarray(trajectory.hinge(self.jnp, self.jnp.asarray(over), 0.1))
        np.testing.assert_allclose(got, [0.0, 0.0, 0.0, 0.25, 0.45], atol=1e-7)

    def test_its_slope_rises_without_a_jump(self):
        """A plain hinge's slope jumps from 0 to 1 at its corner; this one's doesn't."""
        jax = pytest.importorskip("jax")
        band = 0.1
        slope = jax.vmap(jax.grad(lambda x: trajectory.hinge(self.jnp, x, band)))
        over = self.jnp.linspace(-0.05, 0.2, 251)
        slopes = np.asarray(slope(over))
        assert slopes.min() == 0.0 and slopes.max() == pytest.approx(1.0)
        assert np.abs(np.diff(slopes)).max() < 0.02, "no jump anywhere"
        np.testing.assert_allclose(slopes[over <= 0.0], 0.0)
        np.testing.assert_allclose(slopes[over >= band + 1e-6], 1.0, rtol=1e-6)


def test_line_settings_require_a_free_pace():
    lines = trajectory.Lines.none(10)
    assert not trajectory._use_line_settings(lines)
    lines.weight[2:5] = 1.0
    assert trajectory._use_line_settings(lines)
    assert not trajectory._use_line_settings(replace(lines, speed_limit=0.15))
    assert not trajectory._use_line_settings(replace(lines, measure=np.eye(3) * 2))
    radii = np.zeros(10)
    radii[5] = 0.02
    assert not trajectory._use_line_settings(replace(lines, zone_radius=radii))


class TestEasedStart:
    def test_only_a_line_on_an_enlarged_robot_gets_an_extra_start(self):
        lines = trajectory.Lines.none(10)
        enlarged = replace(lines, measure=np.diag([2., 2., 2.]))
        assert not trajectory._needs_eased_start(enlarged)
        lines.weight[2:5] = 1.0
        assert not trajectory._needs_eased_start(lines)
        assert not trajectory._needs_eased_start(replace(lines, measure=np.eye(3) * 1.000001))
        assert trajectory._needs_eased_start(enlarged)

    def test_only_free_joints_inside_each_line_are_retimed(self):
        problem = replace(_problem(11), lines=trajectory.Lines.none(11))
        lines = problem.lines
        # Two lines share row 5. The second joint is held throughout.
        lines.from_start[[2, 6]] = 1.0
        lines.to_end[[5, 9]] = 1.0
        lines.weight[2:5] = lines.weight[6:9] = 1.0
        problem.prior_weight[:, 1] = trajectory.PIN_WEIGHT
        played = problem.q_init.copy()
        seed = trajectory._eased_start(problem)
        np.testing.assert_array_equal(problem.q_init, played)
        np.testing.assert_array_equal(seed[:, 1], played[:, 1])
        fixed = [0, 1, 5, 9, 10]
        np.testing.assert_array_equal(seed[fixed], played[fixed])
        for start in (1, 5):
            assert seed[start + 1, 0] < played[start + 1, 0]
            assert seed[start + 3, 0] > played[start + 3, 0]
        assert np.all(np.diff(seed[:, 0]) > 0)


class TestPasses:
    def test_each_pass_is_read_from_the_kernel_s_account(self):
        """Only the passes taken, each starting from the best cost before it."""
        why = (
            np.int32(0), np.array([0.5]),
            np.array([10.0]), np.array([3]),
            np.array([[2.0, 0.5, 0.5, np.nan, np.nan]]),
            np.array([[[0, 0, 1], [0, 0, 0], [1, 0, 0], [0, 0, 0], [0, 0, 0]]], dtype=bool),
            np.array([[40, 17, 8, 0, 0]]),
        )
        pending = trajectory.Pending(q=np.zeros((4, 2)), iterations=65, own=slice(1, 3), why=why)
        passes = pending.passes()
        assert [(p.before, p.after) for p in passes] == [(10.0, 2.0), (2.0, 0.5), (0.5, 0.5)]
        assert [p.iterations for p in passes] == [40, 17, 8]
        assert [(p.settled, p.stopped_on_step) for p in passes] == [
            (False, True), (False, False), (True, False),
        ]

    def test_each_start_s_passes_are_read_and_the_kept_one_is_the_default(self):
        """Two starts, the second with a pass at a larger saturation first: it is kept."""
        why = (
            np.int32(1), np.array([0.9, 0.4]),
            np.array([10.0, 10.0]), np.array([1, 2]),
            np.array([[0.9, np.nan], [3.0, 0.4]]),
            np.zeros((2, 2, 3), dtype=bool),
            np.array([[30, 0], [20, 15]]),
        )
        pending = trajectory.Pending(
            q=np.zeros((4, 2)), iterations=65, own=slice(1, 3), why=why,
            saturation=np.array([[0.02, 0.02], [0.2, 0.02]]),
        )
        assert pending.kept() == 1 and pending.ended() == [0.9, 0.4]
        kept = pending.passes()
        assert [(p.before, p.after, p.saturation) for p in kept] == [
            (10.0, 3.0, 0.2), (3.0, 0.4, 0.02),
        ]
        assert [(p.before, p.after) for p in pending.passes(start=0)] == [(10.0, 0.9)]

    def test_with_obstacles_there_are_two_starts_and_without_one(self):
        rows, most = trajectory.saturations(True)
        schedule, restarts = trajectory.SATURATION_SCHEDULE, trajectory.RESTARTS
        assert rows.shape == (2, len(schedule) + restarts + 1)
        np.testing.assert_allclose(rows[0], trajectory.SATURATION)
        np.testing.assert_allclose(rows[1, : len(schedule)], schedule)
        np.testing.assert_allclose(rows[1, len(schedule) :], trajectory.SATURATION)
        # Each as many restarts past its schedule as a solve had before.
        assert most.tolist() == [restarts + 1, len(schedule) + restarts + 1]
        rows, most = trajectory.saturations(False)
        assert rows.shape == (1, restarts + 1) and most.tolist() == [restarts + 1]

    def test_a_pending_solve_without_an_account_has_no_passes(self):
        assert trajectory.Pending(q=np.zeros((2, 1)), iterations=0, own=slice(0, 2)).passes() == []


class TestLimitCosts:
    """The residuals against the Motion Check's own measures, on the same values."""

    jnp = pytest.importorskip("jax.numpy")

    def test_speed_is_measured_as_the_check_measures_it(self):
        fps, limit = 30.0, np.array([2.0, 4.0])
        before, now = np.array([0.0, 1.0]), np.array([0.1, 0.9])
        vals = {"now": self.jnp.asarray(now), "before": self.jnp.asarray(before)}
        over = np.asarray(trajectory.speed_over(vals, "now", "before", 1.0 / fps, limit, 1.0))
        measured = np.array(
            [velocity.speed(n, b, 1, fps) for n, b in zip(now, before, strict=True)]
        )
        np.testing.assert_allclose(over, _rounded(measured / limit - 1.0), rtol=1e-6)
        assert over[0] > 0.0 and over[1] == 0.0, "precondition: one over its limit, one within"

    def test_acceleration_is_measured_as_the_check_measures_it(self):
        fps, limit = 30.0, np.array([5.0, 50.0])
        q = np.array([[0.0, 0.0], [0.02, 0.01], [0.05, 0.02]])
        vals = {name: self.jnp.asarray(row) for name, row in zip("abc", q, strict=True)}
        over = np.asarray(
            trajectory.acceleration_over(vals, "a", "b", "c", 1.0 / fps, limit, 1.0)
        )
        measured = np.array(
            [velocity.acceleration([(f, q[f, j]) for f in range(3)], fps) for j in range(2)]
        )
        np.testing.assert_allclose(over, _rounded(measured / limit - 1.0), rtol=1e-5)
        assert over[0] > 0.0 and over[1] == 0.0, "precondition: one over its limit, one within"

    def test_each_is_weighted(self):
        vals = {"now": self.jnp.asarray([3.0]), "before": self.jnp.asarray([0.0])}
        once = np.asarray(trajectory.speed_over(vals, "now", "before", 1.0, np.array([2.0]), 1.0))
        thrice = np.asarray(trajectory.speed_over(vals, "now", "before", 1.0, np.array([2.0]), 3.0))
        np.testing.assert_allclose(thrice, 3.0 * once)


class TestBlends:
    """Where a move blends past a waypoint: the line let go of inside its sphere,
    and the speed kept there."""

    jnp = pytest.importorskip("jax.numpy")

    def _hold(self, distance, radius):
        offset = self.jnp.asarray([distance, 0.0, 0.0])
        return float(trajectory.sphere_hold(self.jnp, offset, radius))

    def test_a_line_lets_go_inside_its_sphere_and_holds_outside(self):
        edge = trajectory.ZONE_BAND * 0.02
        assert self._hold(0.05, 0.02) == 1.0
        assert self._hold(0.02 - 1.5 * edge, 0.02) == 0.0
        assert self._hold(0.02 - edge / 2, 0.02) == pytest.approx(0.5, abs=1e-6)
        assert self._hold(0.0, 0.0) == 1.0, "no sphere for a radius of 0"

    def test_inside_a_sphere_the_tool_has_got_to_its_edge(self):
        """On a 100 mm line blending 20 mm at either end: 82 mm in, inside the
        end's sphere, counts 80, so back out to 78 is 2 mm back; 5 mm in,
        inside the start's, counts 20; between them, where it is."""
        radii = (0.02, 0.02)

        def got(place, holds, radii=radii):
            return place * 0.1 + trajectory.blend_progress(place, 0.1, holds, radii)

        assert got(0.82, (1.0, 0.0)) == pytest.approx(0.08)
        assert got(0.78, (1.0, 1.0)) == pytest.approx(0.078)
        assert got(0.05, (0.0, 1.0)) == pytest.approx(0.02)
        assert trajectory.blend_progress(0.5, 0.1, (1.0, 1.0), (0.0, 0.0)) == 0.0

    def test_progress_through_the_pose_fade_never_goes_back(self):
        """On a metre-long line blending 200 mm at either end, where the line's
        hold fades in over the 20 mm inside each sphere's edge: 185 and 190 mm
        along both count as the start sphere's edge, 200, and 810 and 815 as
        the far one's, 800. Going back across an edge is
        :meth:`test_going_back_across_a_spheres_edge_costs_what_lies_outside_it`."""
        radius = 0.2
        positions = [0.185, 0.19, 0.21, 0.79, 0.81, 0.815]
        progress = []
        for x in positions:
            holds = (self._hold(x, radius), self._hold(1.0 - x, radius))
            correction = trajectory.blend_progress(x, 1.0, holds, (radius, radius))
            progress.append(float(x + correction))

        assert all(0.0 < self._hold(d, radius) < 1.0 for d in (0.185, 0.19)), (
            "precondition: inside the fade"
        )
        assert progress == pytest.approx([0.2, 0.2, 0.21, 0.79, 0.8, 0.8])

    def _tool_costs(self, monkeypatch):
        """The actual line costs on a single joint that slides along X."""
        jaxlie = pytest.importorskip("jaxlie")
        jnp = self.jnp

        class Cost:
            @staticmethod
            def factory(function):
                return function

        monkeypatch.setattr(trajectory, "_costs", {})
        _, stepped, corner = trajectory._line_costs(type("Jaxls", (), {"Cost": Cost})(), jaxlie)

        class Robot:
            """One joint: the tool ``q`` metres along x, unturned."""

            @staticmethod
            def forward_kinematics(q):
                return jnp.concatenate([jnp.asarray([1.0, 0.0, 0.0, 0.0]), q, jnp.zeros(2)])[None]

        return Robot(), stepped, corner

    def test_tool_rates_include_root_motion(self, monkeypatch):
        robot, step, corner = self._tool_costs(monkeypatch)
        jnp = self.jnp
        # A still joint rides Root 0.25 m in one second, then stops.
        vals = {name: jnp.zeros(1) for name in ("before", "now", "after")}
        start = jnp.asarray([1., 0., 0., 0., 0., 0., 0.])
        end = start.at[4].set(1.)
        base = jnp.eye(4)[:3]
        moved = base.at[0, 3].set(0.25)
        centres, radii = jnp.zeros((2, 3)), jnp.zeros(2)
        costs = step(
            vals, robot, "now", "before", start, end, start, end, start, 0, 0., 0., jnp.eye(3),
            1., 0.125, 0.1, 0., 1., radii, radii, centres, radii, centres, radii, base, moved,
        )
        assert float(costs[2]) == pytest.approx(_rounded(1., trajectory.LIMIT_BAND))
        acceleration = corner(
            vals, robot, "before", "now", "after", start, 0, jnp.eye(3), 1., 1.,
            base, moved, moved,
        )
        np.testing.assert_allclose(acceleration, [-0.25, 0., 0.])

    def _going_back(self, monkeypatch, before, now):
        """The two going-back residuals for a metre line blending 200 mm at either end."""
        robot, stepped, _ = self._tool_costs(monkeypatch)
        jnp = self.jnp
        start = jnp.asarray([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        end = jnp.asarray([1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0])
        centres = jnp.asarray([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
        radii = jnp.asarray([0.2, 0.2])
        residuals = stepped(
            {"now": jnp.asarray([now]), "before": jnp.asarray([before])}, robot,
            "now", "before", start, end, start, end, start, 0, 0.0, 0.0, jnp.eye(3),
            1.0 / 24.0, 10.0, 0.1, 1.0, 0.0, jnp.zeros(2), jnp.zeros(2),
            centres, radii, centres, radii, None, None,
        )
        back, back_edge = (float(r) for r in residuals[:2])
        return back, back_edge

    @pytest.mark.parametrize(("before", "now"), [
        (0.18, 0.19), (0.19, 0.21), (0.17, 0.12), (0.5, 0.55), (0.79, 0.81), (0.85, 0.9),
    ], ids=["through the fade", "out of the sphere", "about inside it", "between them",
            "into the far one", "inside the far one"])
    def test_going_forward_or_about_inside_a_sphere_costs_nothing(
        self, monkeypatch, before, now
    ):
        assert self._going_back(monkeypatch, before, now) == (0.0, 0.0)

    @pytest.mark.parametrize(("before", "now", "edge"), [
        (0.25, 0.19, False), (0.81, 0.75, False), (0.5, 0.45, True),
    ], ids=["back into the start's sphere", "back out of the far one", "between them"])
    def test_going_back_across_a_spheres_edge_costs_what_lies_outside_it(
        self, monkeypatch, before, now, edge
    ):
        """From 250 mm back to 190, inside the start's sphere where its pull
        fades, counts the 50 mm down to its edge at 200; back out of the far
        one, from its edge at 800 to 750, 50 mm; between them, as far as the
        tool went. Outside both spheres it is the plain residual, otherwise
        the edge one."""
        back, back_edge = self._going_back(monkeypatch, before, now)
        expected = float(_rounded(0.05, trajectory.ORDER_BAND))
        assert (back, back_edge) == (
            (pytest.approx(expected), 0.0) if edge else (0.0, pytest.approx(expected))
        )

    def test_each_blend_keeps_its_own_speed_inside_its_own_sphere(self):
        """Inside the sphere at the move's start only: that blend's 0.4 m/s is
        asked for, and the 0.1 m/s of the blend at its end isn't, though the
        tool is under both."""
        holds = [self._hold(0.0, 0.02), self._hold(0.5, 0.02)]
        start, end = trajectory.blend_floors(
            self.jnp, 0.05, self.jnp.asarray([0.4, 0.1]), self.jnp.asarray([1.0, 1.0]), holds
        )
        assert float(start) == pytest.approx(
            _rounded((0.4 - 0.05) / 0.4, trajectory.LIMIT_BAND)
        )
        assert float(end) == 0.0


FPS = 30.0
SPEEDY = check.Joint("j1", velocity=1.0, acceleration=10.0)


def _samples(values):
    tool = np.eye(4)
    return [
        check.Sample(frame=frame, q=np.array([value]), tool=tool)
        for frame, value in enumerate(values)
    ]


class TestCostsBelongToTheirJaxls:
    """A cost made by one jaxls module is foreign to a problem built by another."""

    @staticmethod
    def _jaxls(tag):
        class Cost:
            @staticmethod
            def factory(function):
                return (tag, function)

        return type("Jaxls", (), {"Cost": Cost})()

    def test_another_jaxls_gets_costs_of_its_own(self, monkeypatch):
        monkeypatch.setattr(trajectory, "_costs", {})
        old, new = self._jaxls("old"), self._jaxls("new")
        assert trajectory._limit_costs(old)[0][0] == "old"
        speed, acceleration = trajectory._limit_costs(new)
        assert (speed[0], acceleration[0]) == ("new", "new")

    def test_the_same_jaxls_keeps_them(self, monkeypatch):
        monkeypatch.setattr(trajectory, "_costs", {})
        jaxls = self._jaxls("one")
        assert trajectory._limit_costs(jaxls)[0] is trajectory._limit_costs(jaxls)[0]

    def test_the_collision_cost_is_made_by_its_jaxls_too(self, monkeypatch):
        monkeypatch.setattr(trajectory, "_costs", {})
        old = self._jaxls("old")
        assert trajectory._collision_cost(old) is trajectory._collision_cost(old)
        assert trajectory._collision_cost(self._jaxls("new"))[0] == "new"

    def test_forgetting_everything_drops_them(self, monkeypatch):
        monkeypatch.setattr(trajectory, "_costs", {})
        trajectory._limit_costs(self._jaxls("one"))
        trajectory.forget()
        assert trajectory._costs == {}


class TestFramesNeeded:
    def test_a_move_too_fast_needs_frames_in_proportion(self):
        """At 1.5 times its top speed, half as many frames again."""
        values = [0.0, 0.0] + [1.5 * k / FPS for k in range(21)] + [1.0, 1.0]
        samples = _samples(values)
        move = check.check_move("B", "JOINT", 2, 22, np.eye(4), np.eye(4), samples, [SPEEDY], FPS)
        assert move.speed_ratio == pytest.approx(1.5)
        # Between two moves: its sudden start and stop are its neighbours' too.
        assert check.frames_needed(move, samples, [SPEEDY], FPS, False, False) == 30

    def test_a_move_within_its_limits_needs_none(self):
        values = [0.5 * k / FPS for k in range(21)]
        samples = _samples(values)
        move = check.check_move("B", "JOINT", 0, 20, np.eye(4), np.eye(4), samples, [SPEEDY], FPS)
        assert check.frames_needed(move, samples, [SPEEDY], FPS, False, False) == 0

    def test_a_waypoint_shared_with_a_faster_move_asks_nothing_of_this_one(self):
        """The acceleration where the next move sets off is that move's to answer for.

        As on arm6, where a move with 60 frames to spare was asked for 75 for the
        acceleration at the waypoint the next, too short, move set off from.
        """
        # Still until frame 10, then off at 1.5 times the top speed at once.
        values = [0.0] * 11 + [1.5 * k / FPS for k in range(1, 11)]
        samples = _samples(values)
        joint = check.Joint("j1", velocity=1.0, acceleration=1.0)
        before = check.check_move("A", "JOINT", 0, 10, np.eye(4), np.eye(4), samples, [joint], FPS)
        assert before.accel_ratio > 1.0, "precondition: the check reports it in this move"
        assert check.frames_needed(before, samples, [joint], FPS, True, False) == 0
        after = check.check_move("B", "JOINT", 10, 20, np.eye(4), np.eye(4), samples, [joint], FPS)
        assert check.frames_needed(after, samples, [joint], FPS, False, False) == 15

    def test_the_check_says_so(self):
        move = check.MoveCheck("D", "JOINT", 0, 30, speed_ratio=1.6, frames_needed=48)
        assert "needs about 48 frames, has 30" in check.problems(move)
        move.frames_needed = 0
        assert not any("needs about" in found for found in check.problems(move))


def test_frames_needed_scales_with_the_square_root_of_acceleration():
    """Accelerations fall with the square of the time a move takes."""
    values = [0.5 * (k / FPS) ** 2 * 4.0 for k in range(31)]  # 4 rad/s², twice the limit
    samples = _samples(values)
    joint = check.Joint("j1", velocity=100.0, acceleration=2.0)
    move = check.check_move("B", "JOINT", 0, 30, np.eye(4), np.eye(4), samples, [joint], FPS)
    expected = math.ceil(30 * math.sqrt(2.0))
    assert check.frames_needed(move, samples, [joint], FPS, True, True) in (expected, expected + 1)


def _obstacles():
    """A box, a sphere and a floor, each turned, round the origin."""
    turned = np.array([[0.0, -0.6, 0.8], [1.0, 0.0, 0.0], [0.0, 0.8, 0.6]])
    made = []
    for index, (kind, size) in enumerate(
        (
            (geometry.KIND_BOX, np.array([0.2, 0.1, 0.3])),
            (geometry.KIND_SPHERE, np.array([0.25])),
            (geometry.KIND_FLOOR, np.zeros(3)),
        )
    ):
        matrix = np.eye(4)
        matrix[:3, :3] = turned if index != 1 else np.eye(3)
        matrix[:3, 3] = (0.1 * index, -0.2, 0.05 * index - 0.4 * (index == 2))
        made.append(geometry.Obstacle(f"o{index}", kind, matrix, size))
    return made


def _as_arrays(jnp, obstacles):
    kind = jnp.asarray([trajectory.SHAPES.index(o.kind) for o in obstacles])
    rotation = jnp.asarray(np.array([o.matrix[:3, :3] for o in obstacles]), dtype=jnp.float32)
    centre = jnp.asarray(np.array([o.matrix[:3, 3] for o in obstacles]), dtype=jnp.float32)
    size = jnp.asarray(
        np.array([np.resize(np.asarray(o.size, dtype=float), 3) for o in obstacles]),
        dtype=jnp.float32,
    )
    return kind, rotation, centre, size


def _collision(frames=10, capsules=3, obstacles=2):
    frame = np.repeat(np.eye(4)[None, None], frames, axis=0).repeat(obstacles, axis=1)
    frame[:, :, 0, 3] = np.arange(frames)[:, None]
    return trajectory.Collision(
        link=np.arange(capsules),
        a=np.zeros((capsules, 3)),
        b=np.ones((capsules, 3)),
        radius=np.full(capsules, 0.05),
        placement=np.repeat(np.eye(4)[None], frames, axis=0),
        kind=np.zeros(obstacles, dtype=int),
        frame=frame,
        size=np.full((frames, obstacles, 3), 0.1),
        # Not zero at the job's ends, so the rest frames' zero is padding's own.
        weight=np.ones(frames),
        keep_clear=0.01,
    )


class TestKeepingClear:
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")

    def test_each_shape_is_measured_as_the_check_measures_it(self):
        """Segments outside, touching and through each: the distance the check finds."""
        random = np.random.default_rng(3)
        a = random.uniform(-0.6, 0.6, (60, 3))
        b = a + random.uniform(-0.5, 0.5, (60, 3))
        obstacles = _obstacles()
        expected = geometry.clearances(a, b, np.zeros(len(a)), obstacles)
        got = trajectory.segment_clearance(
            self.jax, self.jnp, self.jnp.asarray(a, dtype=self.jnp.float32),
            self.jnp.asarray(b, dtype=self.jnp.float32), *_as_arrays(self.jnp, obstacles),
        )
        np.testing.assert_allclose(np.asarray(got), expected, atol=2e-5)
        assert (expected < 0.0).any() and (expected > 0.0).any(), "precondition: both"

    def test_it_has_a_gradient_everywhere(self):
        """At a sphere's centre and deep in a box: no square root of zero to make a NaN."""
        obstacles = _obstacles()
        points = self.jnp.asarray(
            [obstacles[0].matrix[:3, 3], obstacles[1].matrix[:3, 3]], dtype=self.jnp.float32
        )

        def total(a):
            return trajectory.segment_clearance(
                self.jax, self.jnp, a, a + 0.01, *_as_arrays(self.jnp, obstacles)
            ).sum()

        gradient = np.asarray(self.jax.grad(total)(points))
        assert np.isfinite(gradient).all()

    def test_its_gradient_is_the_distance_s_own(self):
        """The closest point found with the gradient stopped; the distance's own there."""
        from jax import config

        obstacles = _obstacles()
        a = np.array([[0.5, 0.3, 0.4], [-0.1, 0.6, 0.2], [0.3, -0.3, -0.5]])
        b = a + np.array([[-0.4, 0.1, 0.3], [0.5, -0.2, 0.1], [0.2, 0.3, 0.6]])
        config.update("jax_enable_x64", True)
        try:
            arrays = _as_arrays(self.jnp, obstacles)
            arrays = tuple(self.jnp.asarray(x, dtype=self.jnp.float64) if i else x
                           for i, x in enumerate(arrays))

            def total(flat):
                return trajectory.segment_clearance(
                    self.jax, self.jnp, flat.reshape(-1, 3), self.jnp.asarray(b), *arrays
                ).sum()

            flat = self.jnp.asarray(a.ravel())
            gradient = np.asarray(self.jax.grad(total)(flat))
            step = 1e-6
            numeric = np.array([
                (float(total(flat.at[i].add(step))) - float(total(flat.at[i].add(-step))))
                / (2 * step)
                for i in range(flat.size)
            ])
        finally:
            config.update("jax_enable_x64", False)
        np.testing.assert_allclose(gradient, numeric, atol=1e-4)

    def test_a_capsule_far_enough_away_costs_nothing(self):
        """Short of ``aim`` it costs about the shortfall, weighted; past it, nothing."""

        class Robot:
            @staticmethod
            def forward_kinematics(q):
                # Every link at the origin, unturned.
                return self.jnp.tile(self.jnp.asarray([1.0, 0, 0, 0, 0, 0, 0]), (2, 1))

        jnp = self.jnp
        sphere = geometry.Obstacle("ball", geometry.KIND_SPHERE, np.eye(4), np.array([0.1]))
        kind, rotation, centre, size = _as_arrays(jnp, [sphere])
        shared = {
            "link": jnp.asarray([0, 1, 0]),
            "a": jnp.asarray([[0.2, 0.0, 0.0], [0.135, 0.0, 0.0], [0.0, 0.0, 0.0]]),
            "b": jnp.asarray([[0.2, 0.0, 1.0], [0.135, 0.0, 1.0], [0.0, 0.0, 0.0]]),
            "radius": jnp.asarray([0.05, 0.03, 0.05]),
            "capsule_mask": jnp.asarray([1.0, 1.0, 0.0]),
            "kind": kind,
            "obstacle_mask": jnp.asarray([1.0]),
            "saturation": jnp.asarray(trajectory.SATURATION),
        }
        own = {
            "placement": jnp.eye(4),
            "rotation": rotation,
            "centre": centre,
            "size": size,
            "weight": jnp.asarray(7.0),
            "aim": jnp.full((3, 1), 0.01),
        }
        short = np.asarray(trajectory.clearance_short({"q": jnp.zeros(1)}, Robot, "q", shared, own))
        # 50 mm clear of the ball, 5 mm clear, and a padded capsule inside it.
        # 5 mm clear is 5 short of the 10 asked: past the rounded corner.
        level = trajectory.SATURATION
        rounded = 0.005 - trajectory.CLEARANCE_BAND / 2.0
        np.testing.assert_allclose(
            short, [0.0, 7.0 * level * np.log1p(rounded / level), 0.0], atol=1e-6
        )


class TestEasing:
    def test_only_the_close_pair_on_the_moves_beside_the_pin(self):
        collision = _collision()
        reached = np.full((10, 3, 2), 0.02)
        reached[3, 1, 0] = 0.002
        # The capsule rides with the box except for its far end.
        segments = np.zeros((10, 3, 2, 3))
        segments[..., 0] = np.arange(10)[:, None, None]
        segments[:, 1, 1, 1] = np.arange(10) * 0.008
        moves = [(0, 3), (3, 6), (6, 9)]
        eased = trajectory.eased(collision, segments, reached, moves)
        expected = trajectory.asked(collision)
        expected[[1, 2, 4, 5], 1, 0] = [0.006, 0.004, 0.004, 0.006]
        np.testing.assert_allclose(eased.allow, expected)
        assert collision.allow is None
        # A waypoint blended past is not pinned.
        blend = np.arange(10) == 3
        assert trajectory.eased(collision, segments, reached, moves, blend) is None

    def test_only_a_conceded_penetration_between_pins_takes_priority(self):
        collision = _collision(frames=7, capsules=2, obstacles=1)
        moves = [(0, 3), (3, 6)]
        allow = trajectory.asked(collision)
        allow[:, 0, 0] = -0.02
        concession = replace(collision, allow=allow)
        reached = np.full_like(allow, 0.02)
        reached[[0, 3, 6], 0, 0] = -0.01
        reached[2, 1, 0] = -0.01  # A different pair was not conceded.
        assert not trajectory.conceded_crossing(concession, reached, moves)
        reached[4, 0, 0] = -0.01
        assert trajectory.conceded_crossing(concession, reached, moves)

    def test_motion_shared_with_the_box_earns_no_gap(self):
        collision = _collision(frames=3, capsules=1, obstacles=1)
        collision.frame[1, 0, :2, :2] = [[0, -1], [1, 0]]
        segments = np.array([[1, 0, 0], [1, 1, 0], [3, 0, 0]])[:, None, None, :]
        segments = np.repeat(segments, 2, axis=2)
        reached = np.array([0.007, 0.015, 0.004])[:, None, None]
        eased = trajectory.eased(collision, segments, reached, [(0, 2)])
        assert eased.allow[1, 0, 0] == pytest.approx(0.004)
        assert trajectory.eased(eased, segments, reached, [(0, 2)]) is None
        assert trajectory.eased(collision, segments, reached, [(0, 1), (1, 2)]) is None


class TestKeepingTheRetry:
    def setup_method(self):
        self.problem = replace(_problem(), collision=_collision())
        self.first = np.full((10, 3, 2), 0.02)
        self.retry = self.first.copy()
        self.q = np.zeros_like(self.problem.q_init)
        self.robot = SimpleNamespace(joints=SimpleNamespace(lower_limits=-1, upper_limits=1))

    def keep(self):
        return trajectory.keep_retry(self.problem, self.robot, self.first, self.retry, self.q)

    def test_surplus_clearance_can_go_but_no_pair_can_fall_short(self):
        self.retry[3, 2, 1] = 0.01
        assert self.keep()
        self.retry[3, 2, 1] = 0.008
        assert not self.keep()
        self.first[3, 2, 1] = 0.009
        assert not self.keep()
        self.retry[3, 2, 1] = 0.009
        assert self.keep()

    @pytest.mark.parametrize("gap", [0.0001, -0.003])
    def test_no_new_or_deeper_collision_even_within_the_tolerance(self, gap):
        self.first[5, 1, 0] = gap
        self.retry[5, 1, 0] = gap - 0.0002
        assert not self.keep()

    def test_no_joint_limit_can_be_exceeded_even_braking_to_rest(self):
        self.q[:] = 1.1
        assert not self.keep()
        self.q[:] = 0.0
        self.q[-1, 1] = 0.01
        assert not self.keep()
        self.problem = replace(self.problem, acceleration_limit=np.full(2, 1000.0))
        assert self.keep()
        self.q[-1, 1] = 0.1
        assert not self.keep()
        self.q[-1, 1] = np.nan
        assert not self.keep()

    def test_tcp_speed_on_a_line_in_the_rig_frame(self):
        self.problem = replace(self.problem, lines=_lines())
        poses = np.zeros((10, 4, 7))
        poses[..., 0] = 1
        self.robot.forward_kinematics = lambda q: poses
        poses[1, 3, 4] = 0.1  # Before the line.
        assert self.keep()
        poses[4, 3, 4] = 0.01  # At twice the scale, 0.6 m/s on the line.
        assert not self.keep()
        root = np.repeat(np.eye(4)[None, :3], 12, axis=0)
        self.problem = replace(self.problem, lines=replace(self.problem.lines, root=root))
        assert self.keep()
        root[5, 0, 3] = 0.01
        assert not self.keep()


class TestConceding:
    """A pair a solve couldn't bring clear is asked for what it had, over its move."""

    ASKED = 0.05 + trajectory.CLEARANCE_MARGIN

    def _collision(self, frames=9):
        return replace(_collision(frames=frames, capsules=1, obstacles=1), keep_clear=0.05)

    def _clearances(self, *values):
        return np.asarray(values, dtype=float)[:, None, None]

    #: Two moves, pinned at rows 0, 4 and 8.
    STRETCHES = [(0, 4), (4, 8)]

    def test_a_pair_short_and_no_further_out_is_conceded_over_its_move(self):
        """Taught 80 mm in at worst on the first move; the solve got it 1 mm out there.

        Every frame of that move is asked for no more than its closest, less
        the slack; the second move is asked as before.
        """
        collision = self._collision()
        taught = self._clearances(0.06, 0.0, -0.08, -0.01, 0.06, 0.1, 0.1, 0.1, 0.1)
        reached = self._clearances(0.06, 0.02, -0.079, 0.03, 0.06, 0.1, 0.1, 0.1, 0.1)
        eased = trajectory.conceded(collision, taught, reached, self.STRETCHES)
        asked = trajectory.asked(eased)[:, 0, 0]
        np.testing.assert_allclose(asked[:5], -0.08 - trajectory.CONCEDE_SLACK)
        np.testing.assert_allclose(asked[5:], self.ASKED)

    def test_a_pair_the_solve_brought_closer_to_clear_is_left_asked(self):
        """80 mm in, lacking 132: a tenth of that is 13 mm, and it got 20 mm out."""
        collision = self._collision()
        taught = self._clearances(0.06, 0.0, -0.08, -0.01, 0.06, 0.1, 0.1, 0.1, 0.1)
        reached = self._clearances(0.06, 0.02, -0.06, 0.03, 0.06, 0.1, 0.1, 0.1, 0.1)
        assert trajectory.conceded(collision, taught, reached, self.STRETCHES) is None

    def test_a_pair_that_ends_clear_is_left_asked(self):
        collision = self._collision()
        taught = self._clearances(0.06, 0.06, 0.06, 0.06, 0.06, 0.1, 0.1, 0.1, 0.1)
        assert trajectory.conceded(collision, taught, taught.copy(), self.STRETCHES) is None

    def test_a_waypoint_taught_closer_than_asked_concedes_the_moves_either_side(self):
        """10 mm at the pin between the moves, which no solve can move: both moves are
        asked for 9, so leaving it faster gains nothing."""
        collision = self._collision()
        taught = self._clearances(0.06, 0.03, 0.02, 0.015, 0.01, 0.015, 0.02, 0.03, 0.06)
        reached = self._clearances(0.06, 0.04, 0.03, 0.02, 0.01, 0.02, 0.03, 0.04, 0.06)
        eased = trajectory.conceded(collision, taught, reached, self.STRETCHES)
        np.testing.assert_allclose(
            trajectory.asked(eased)[:, 0, 0], 0.01 - trajectory.CONCEDE_SLACK
        )

    def test_a_pinned_frame_doesn_t_hide_what_the_solve_gained_between(self):
        """Pinned at 5 mm, taught 3 mm at worst between, solved out to 40 mm there.

        The move's closest is the pin's 5 mm, 2 mm from the taught 3, but the
        solve took the frames it could move most of the way to clear.
        """
        collision = self._collision()
        taught = self._clearances(0.005, 0.02, 0.003, 0.02, 0.005, 0.1, 0.1, 0.1, 0.1)
        reached = self._clearances(0.005, 0.045, 0.04, 0.045, 0.005, 0.1, 0.1, 0.1, 0.1)
        assert trajectory.conceded(collision, taught, reached, self.STRETCHES) is None

    def test_a_quarter_of_the_way_between_the_pins_is_enough_to_be_left(self):
        """Asked 62.5 mm, taught 0 throughout, solved out to exactly a quarter of that."""
        collision = replace(
            self._collision(), keep_clear=0.1, allow=np.full((9, 1, 1), 0.0625)
        )
        quarter = trajectory.CONCEDE_BETWEEN * 0.0625
        taught = self._clearances(*[0.0] * 9)
        reached = self._clearances(0.0, 0.03, quarter, 0.03, 0.0, 0.0, 0.0, 0.0, 0.0)
        eased = trajectory.conceded(collision, taught, reached, [(0, 4)])
        assert eased is None
        just_under = self._clearances(0.0, 0.03, quarter - 1e-6, 0.03, 0.0, 0.0, 0.0, 0.0, 0.0)
        assert trajectory.conceded(collision, taught, just_under, [(0, 4)]) is not None

    def test_short_only_on_its_pinned_frames_a_move_concedes_nothing(self):
        """5 mm at the pin between the moves, 100 mm clear on every frame either side."""
        collision = self._collision()
        taught = self._clearances(0.1, 0.1, 0.1, 0.1, 0.005, 0.1, 0.1, 0.1, 0.1)
        assert trajectory.conceded(collision, taught, taught.copy(), self.STRETCHES) is None

    def test_a_little_way_short_it_needs_the_least_gain_to_be_left(self):
        """15 mm short: a tenth of that is under :data:`CONCEDE_LEAST`, 2 mm, which counts.

        1.5 mm further out is conceded; 2.5 mm, still short, is left asked.
        """
        collision = self._collision()
        near = self.ASKED - 0.015

        def at(gained):
            return self._clearances(0.06, near + gained, near + gained, near + gained, 0.06,
                                    0.1, 0.1, 0.1, 0.1)

        taught = at(0.0)
        assert trajectory.conceded(collision, taught, at(0.0015), self.STRETCHES) is not None
        assert trajectory.conceded(collision, taught, at(0.0025), self.STRETCHES) is None

    def test_what_is_asked_is_the_less_of_keep_clear_and_what_is_allowed(self):
        collision = _collision(frames=3, capsules=2, obstacles=1)
        full = 0.01 + trajectory.CLEARANCE_MARGIN
        np.testing.assert_allclose(trajectory.asked(collision), full)
        allow = np.array([[[0.0], [0.5]], [[0.005], [0.5]], [[0.5], [0.5]]])
        asked = trajectory.asked(replace(collision, allow=allow))
        np.testing.assert_allclose(asked[:, :, 0], [[0.0, full], [0.005, full], [full, full]])

    def test_what_is_allowed_is_held_on_the_rest_frames_and_padded(self):
        jnp = pytest.importorskip("jax.numpy")
        collision = _collision(frames=4, capsules=3, obstacles=2)
        allow = np.full((4, 3, 2), 0.001)
        problem = replace(_problem(frames=4), collision=replace(collision, allow=allow))
        padded, own = trajectory.at_rest(problem)
        np.testing.assert_array_equal(padded.collision.allow[own], allow)
        assert len(padded.collision.allow) == padded.frames
        aim = np.asarray(trajectory._collision_arrays(jnp, padded.collision)["aim"])
        assert aim.shape == (padded.frames, 8, 4)
        np.testing.assert_allclose(aim[:, :3, :2], 0.001)


class TestPaddingTheCell:
    def test_counts_are_padded_to_the_next_bucket(self):
        assert trajectory.padded(1, trajectory.CAPSULE_BUCKETS) == 8
        assert trajectory.padded(11, trajectory.CAPSULE_BUCKETS) == 16
        assert trajectory.padded(0, trajectory.OBSTACLE_BUCKETS) == 4
        assert _collision(capsules=9, obstacles=5).shape == (16, 8)

    def test_too_many_are_refused(self):
        most = trajectory.OBSTACLE_BUCKETS[-1]
        with pytest.raises(base.SolverError, match=f"{most + 1} is too many"):
            trajectory.padded(most + 1, trajectory.OBSTACLE_BUCKETS)

    def test_the_cell_stands_still_either_side_and_asks_nothing(self):
        problem = _problem(frames=10)
        collision = _collision(frames=10)
        padded, own = trajectory.at_rest(replace(problem, collision=collision))
        rest, after = trajectory.REST_FRAMES, padded.frames - own.stop
        cell = padded.collision
        np.testing.assert_array_equal(cell.frame[own], collision.frame)
        np.testing.assert_array_equal(cell.frame[:rest], collision.frame[:1].repeat(rest, 0))
        np.testing.assert_array_equal(cell.frame[own.stop:], collision.frame[-1:].repeat(after, 0))
        np.testing.assert_array_equal(cell.placement[own], collision.placement)
        np.testing.assert_array_equal(cell.size[own], collision.size)
        assert len(cell.placement) == len(cell.size) == padded.frames
        np.testing.assert_array_equal(cell.weight[own], collision.weight)
        assert not cell.weight[:rest].any() and not cell.weight[own.stop:].any()

    def test_padding_asks_nothing(self):
        jnp = pytest.importorskip("jax.numpy")
        collision = _collision(frames=4, capsules=3, obstacles=2)
        arrays = trajectory._collision_arrays(jnp, collision)
        assert arrays["a"].shape == (8, 3) and arrays["rotation"].shape == (4, 4, 3, 3)
        np.testing.assert_array_equal(np.asarray(arrays["capsule_mask"]), [1] * 3 + [0] * 5)
        np.testing.assert_array_equal(np.asarray(arrays["obstacle_mask"]), [1, 1, 0, 0])
        aim = np.asarray(arrays["aim"])
        assert aim.shape == (4, 8, 4)
        np.testing.assert_allclose(aim[:, :3, :2], 0.01 + trajectory.CLEARANCE_MARGIN)
        np.testing.assert_allclose(
            np.asarray(arrays["weight"]), collision.weight * trajectory.COLLISION_WEIGHT
        )

    def test_a_kernel_keeps_to_its_cell(self):
        optimizer = trajectory.Optimizer(32, (8, 4))
        with pytest.raises(base.SolverError, match="don't match this kernel"):
            optimizer.dispatch(None, _problem(frames=10))


def _lines(frames=10):
    """One line over frames 2-7: its start and end a step apart along x on each frame."""
    start = np.repeat(np.eye(4)[None], frames, axis=0)
    start[:, 1, 3] = 0.02 * np.arange(frames)
    end = start.copy()
    end[:, 0, 3] = 0.1 + 0.01 * np.arange(frames)
    inside = np.zeros(frames)
    inside[3:7] = 1.0
    step = np.zeros(frames)
    step[3:8] = 1.0
    from_start, to_end = np.zeros(frames), np.zeros(frames)
    from_start[3], to_end[7] = 1.0, 1.0
    corner = np.zeros(frames)
    corner[0:5] = corner[5:10] = 1.0
    return trajectory.Lines(
        start=start, end=end, weight=inside, step=step, from_start=from_start,
        to_end=to_end, pace=step * 0.2, corner=corner, correction=np.eye(4), speed_limit=0.5,
        measure=np.diag([2.0, 2.0, 2.0]),
    )


class TestLines:
    def test_lines_are_held_on_the_rest_frames_and_ask_nothing_there(self):
        lines = _lines(frames=10)
        padded, own = trajectory.at_rest(replace(_problem(frames=10), lines=lines))
        rest, after = trajectory.REST_FRAMES, padded.frames - own.stop
        got = padded.lines
        for name in ("start", "end"):
            pose, held = getattr(got, name), getattr(lines, name)
            np.testing.assert_array_equal(pose[own], held, err_msg=name)
            np.testing.assert_array_equal(pose[:rest], held[:1].repeat(rest, 0), err_msg=name)
            np.testing.assert_array_equal(
                pose[own.stop:], held[-1:].repeat(after, 0), err_msg=name
            )
        for name in ("weight", "step", "from_start", "to_end", "pace", "corner"):
            field = getattr(got, name)
            assert len(field) == padded.frames, name
            np.testing.assert_array_equal(field[own], getattr(lines, name), err_msg=name)
            assert not field[:rest].any() and not field[own.stop:].any(), name
        assert got.speed_limit == 0.5
        np.testing.assert_array_equal(got.measure, lines.measure)

    def test_a_job_without_lines_frees_no_frame(self):
        padded, _ = trajectory.at_rest(_problem(frames=10))
        lines = padded.lines
        assert len(lines.weight) == padded.frames
        for name in ("weight", "step", "corner"):
            assert not getattr(lines, name).any(), name

    def test_corner_rows_are_every_frame_with_one_either_side_weighing_the_corners(self):
        """The first and last frames have no frame either side, and are left out."""
        corner = np.zeros(12)
        corner[[0, 2, 3, 9, 11]] = 1.0
        rows = trajectory._corner_rows(np, corner)
        np.testing.assert_array_equal(rows["corner_rows"], np.arange(1, 11))
        np.testing.assert_array_equal(rows["corner_weight"], corner[1:11])

    def test_a_job_that_is_corners_throughout_is_eased_throughout(self):
        """Four-frame lines end to end: every frame is by a line's end."""
        rows = trajectory._corner_rows(np, np.ones(12))
        np.testing.assert_array_equal(rows["corner_weight"], np.ones(10))
