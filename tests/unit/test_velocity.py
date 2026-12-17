"""Joint speeds and accelerations against their limits: the part that needs no Blender."""

from __future__ import annotations

import math

import pytest

from ..conftest import load_addon_module

velocity = load_addon_module("rig.velocity")


class TestReading:
    def test_ratio_is_speed_over_limit(self):
        assert velocity.Reading("j", 2.0, 3.0).ratio == pytest.approx(1.5)

    def test_over_only_past_the_limit(self):
        assert velocity.Reading("j", 2.0, 2.5).over
        assert not velocity.Reading("j", 2.0, 1.5).over

    def test_exactly_at_the_limit_is_not_over(self):
        """Pose channels are float32; a move keyed at the limit reads back a hair over."""
        assert not velocity.Reading("j", 3.15, 3.15 * (1 + 1e-6)).over

    def test_an_unknown_speed_is_never_over(self):
        reading = velocity.Reading("j", 2.0, None)
        assert reading.ratio is None
        assert not reading.over

    def test_a_reading_is_a_speed_unless_it_says_otherwise(self):
        assert velocity.Reading("j", 2.0, 1.0).kind == velocity.SPEED

    def test_an_acceleration_is_judged_the_same_way(self):
        reading = velocity.Reading("j", 10.0, 12.0, kind=velocity.ACCELERATION)
        assert reading.over
        assert reading.ratio == pytest.approx(1.2)


class TestSpeed:
    def test_one_frame_is_the_change_times_the_frame_rate(self):
        assert velocity.speed(0.5, 0.0, 1, 24.0) == pytest.approx(12.0)

    def test_direction_does_not_matter(self):
        assert velocity.speed(0.0, 0.5, 1, 24.0) == pytest.approx(12.0)

    def test_a_gap_is_averaged(self):
        assert velocity.speed(0.6, 0.0, 3, 30.0) == pytest.approx(6.0)

    def test_stepping_back_measures_the_same_interval(self):
        assert velocity.speed(0.0, 0.5, -1, 24.0) == pytest.approx(12.0)


class TestAcceleration:
    def test_even_frames_give_the_second_difference(self):
        # (0.3 - 2 * 0.1 + 0.0) * 24 * 24
        points = [(10, 0.3), (9, 0.1), (8, 0.0)]
        assert velocity.acceleration(points, 24.0) == pytest.approx(57.6)

    def test_a_steady_speed_has_none(self):
        points = [(10, 0.3), (9, 0.2), (8, 0.1)]
        assert velocity.acceleration(points, 24.0) == pytest.approx(0.0, abs=1e-9)

    def test_slowing_down_reads_like_speeding_up(self):
        speeding = velocity.acceleration([(10, 0.3), (9, 0.1), (8, 0.0)], 24.0)
        slowing = velocity.acceleration([(10, 0.3), (9, 0.2), (8, 0.0)], 24.0)
        assert slowing == pytest.approx(speeding)

    def test_the_order_of_the_points_does_not_matter(self):
        points = [(10, 0.3), (9, 0.1), (8, 0.0)]
        assert velocity.acceleration(points[::-1], 24.0) == pytest.approx(
            velocity.acceleration(points, 24.0)
        )

    def test_a_dropped_frame_is_not_a_spike(self):
        """Uneven frames are fitted, not differenced as though they were even."""
        # Half of 3 rad/s² times t², seen at frames 10, 9 and 7.
        fps = 24.0
        points = [(frame, 0.5 * 3.0 * (frame / fps) ** 2) for frame in (10, 9, 7)]
        assert velocity.acceleration(points, fps) == pytest.approx(3.0)


class TestClamp:
    @pytest.mark.parametrize(
        ("value", "expected"), [(-3.0, -2.0), (0.5, 0.5), (3.0, 2.0)]
    )
    def test_clamps_into_range(self, value, expected):
        assert velocity.clamp(value, -2.0, 2.0) == expected

    def test_a_missing_bound_does_not_clamp(self):
        assert velocity.clamp(9.0, None, None) == 9.0
        assert velocity.clamp(-9.0, -1.0, None) == -1.0


class TestHistory:
    def test_nothing_seen_gives_nothing(self):
        assert velocity.History().before("rig", 10) is None

    def test_the_previous_frame_is_found(self):
        history = velocity.History()
        history.observe("rig", 10, {"j": 0.1})
        history.observe("rig", 11, {"j": 0.2})
        assert history.before("rig", 11) == (10, {"j": 0.1})

    def test_the_frame_not_yet_observed_uses_the_last_one(self):
        """A draw can run before the handler has seen the new frame."""
        history = velocity.History()
        history.observe("rig", 10, {"j": 0.1})
        assert history.before("rig", 11) == (10, {"j": 0.1})

    def test_seeing_the_same_frame_again_keeps_the_one_before(self):
        """Editing the pose on frame 11 is still measured against frame 10."""
        history = velocity.History()
        history.observe("rig", 10, {"j": 0.1})
        history.observe("rig", 11, {"j": 0.2})
        history.observe("rig", 11, {"j": 0.9})
        assert history.before("rig", 11) == (10, {"j": 0.1})

    def test_stepping_back_measures_against_the_frame_just_left(self):
        history = velocity.History()
        history.observe("rig", 9, {"j": 0.0})
        history.observe("rig", 10, {"j": 0.1})
        history.observe("rig", 11, {"j": 0.2})
        history.observe("rig", 10, {"j": 0.1})
        assert history.before("rig", 10) == (11, {"j": 0.2})

    def test_the_nearer_of_two_records_wins(self):
        """Asked about frame 12 before it is seen: frame 11, not an average back to 10."""
        history = velocity.History()
        history.observe("rig", 10, {"j": 0.1})
        history.observe("rig", 11, {"j": 0.2})
        assert history.before("rig", 12) == (11, {"j": 0.2})

    def test_a_small_gap_is_kept(self):
        history = velocity.History()
        history.observe("rig", 10, {"j": 0.1})
        assert history.before("rig", 10 + velocity.MAX_GAP) is not None

    def test_a_jump_is_forgotten(self):
        """An average over a long jump says nothing about any one frame."""
        history = velocity.History()
        history.observe("rig", 10, {"j": 0.1})
        assert history.before("rig", 11 + velocity.MAX_GAP) is None

    def test_rigs_do_not_share_a_history(self):
        history = velocity.History()
        history.observe("a", 10, {"j": 0.1})
        assert history.before("b", 11) is None

    def test_the_values_are_copied(self):
        values = {"j": 0.1}
        history = velocity.History()
        history.observe("rig", 10, values)
        values["j"] = 5.0
        assert history.before("rig", 11)[1] == {"j": 0.1}

    def test_an_acceleration_needs_two_other_frames(self):
        history = velocity.History()
        history.observe("rig", 10, {"j": 0.1})
        history.observe("rig", 11, {"j": 0.2})
        assert history.two_before("rig", 11) is None

    def test_the_two_frames_before_come_nearest_first(self):
        history = velocity.History()
        for frame, value in ((9, 0.0), (10, 0.1), (11, 0.3)):
            history.observe("rig", frame, {"j": value})
        assert history.two_before("rig", 11) == [(10, {"j": 0.1}), (9, {"j": 0.0})]

    def test_the_frame_not_yet_observed_uses_the_last_two(self):
        """A draw can run before the handler has seen the new frame."""
        history = velocity.History()
        history.observe("rig", 9, {"j": 0.0})
        history.observe("rig", 10, {"j": 0.1})
        assert [frame for frame, _ in history.two_before("rig", 11)] == [10, 9]

    def test_seeing_the_same_frame_again_keeps_the_two_before(self):
        """Editing the pose on frame 11 is still measured against frames 10 and 9."""
        history = velocity.History()
        for frame, value in ((9, 0.0), (10, 0.1), (11, 0.3), (11, 0.9)):
            history.observe("rig", frame, {"j": value})
        assert [frame for frame, _ in history.two_before("rig", 11)] == [10, 9]

    def test_a_jump_leaves_no_acceleration(self):
        history = velocity.History()
        history.observe("rig", 9, {"j": 0.0})
        history.observe("rig", 10, {"j": 0.1})
        assert history.two_before("rig", 11 + velocity.MAX_GAP) is None

    def test_forget_one_or_all(self):
        history = velocity.History()
        history.observe("a", 10, {"j": 0.1})
        history.observe("b", 10, {"j": 0.1})
        history.forget("a")
        assert history.before("a", 11) is None
        assert history.before("b", 11) is not None
        history.forget()
        assert history.before("b", 11) is None


class TestFormat:
    def test_unknown_is_a_dash(self):
        assert velocity.format_rate(None, prismatic=False, degrees=True) == "—"

    def test_degrees(self):
        text = velocity.format_rate(math.radians(180), prismatic=False, degrees=True)
        assert text == "180°/s"

    def test_slow_degrees_keep_a_decimal(self):
        text = velocity.format_rate(math.radians(2.5), prismatic=False, degrees=True)
        assert text == "2.5°/s"

    def test_radians(self):
        assert velocity.format_rate(3.15, prismatic=False, degrees=False) == "3.15 rad/s"

    def test_prismatic_is_metres(self):
        assert velocity.format_rate(0.25, prismatic=True, degrees=True) == "0.25 m/s"

    def test_an_acceleration_is_per_second_squared(self):
        text = velocity.format_rate(
            math.radians(180), prismatic=False, degrees=True, order=2
        )
        assert text == "180°/s²"

    def test_a_jerk_is_per_second_cubed(self):
        assert velocity.format_rate(7500.0, prismatic=False, degrees=False, order=3) == (
            "7500 rad/s³"
        )

    def test_a_large_figure_has_no_exponent(self):
        assert velocity.format_rate(1500.0, prismatic=True, degrees=True, order=3) == (
            "1500 m/s³"
        )

    def test_effort_is_a_torque_or_a_force(self):
        assert velocity.format_effort(87.0, prismatic=False) == "87 N·m"
        assert velocity.format_effort(1500.0, prismatic=True) == "1500 N"
        assert velocity.format_effort(None, prismatic=False) == "—"


class TestFramesToMove:
    """#133: a joint move left between two motions, sized to the joints' limits."""

    def test_speed_eased_peaks_half_as_much_again(self):
        # 1 rad at 1 rad/s peaks at 1.5 rad/s over 1 s, so it takes 1.5 s: 36 frames at 24 fps.
        assert velocity.frames_to_move([1.0], [1.0], [None], 24.0) == 36

    def test_the_slowest_joint_decides(self):
        assert velocity.frames_to_move([1.0, 0.2], [2.0, 0.1], [None, None], 24.0) == 72

    def test_acceleration_where_it_is_the_harder_limit(self):
        # sqrt(6 * 1 / 1) = 2.449 s: 59 frames, more than speed's 36.
        assert velocity.frames_to_move([1.0], [1.0], [1.0], 24.0) == 59

    def test_a_joint_with_no_limits_asks_nothing(self):
        assert velocity.frames_to_move([3.0], [None], [None], 24.0) == 1

    def test_a_move_that_fits_exactly_takes_no_extra_frame(self):
        assert velocity.frames_to_move([1.0], [1.5], [None], 24.0) == 24


class TestThroughSlope:
    """#180: how fast a joint keyed between two moves passes its waypoint."""

    def test_two_even_moves_the_same_way_meet_at_half_as_much_again(self):
        # 0.6 over 24 frames each side: 0.025 a frame on average, 0.0375 at the key.
        assert velocity.through_slope((1, 0.0), (25, 0.6), (49, 1.2)) == pytest.approx(0.0375)

    def test_the_slower_move_sets_it(self):
        # 0.1 over 8 frames into 1.1 over 40: the short move's 0.0125 a frame decides.
        assert velocity.through_slope((1, 0.0), (9, 0.1), (49, 1.2)) == pytest.approx(0.01875)

    def test_downhill_keeps_its_sign(self):
        assert velocity.through_slope((1, 1.2), (25, 0.6), (49, 0.0)) == pytest.approx(-0.0375)

    def test_blenders_own_slope_where_it_is_no_faster(self):
        # A run of even moves: Blender's 0.025 a frame is under the 0.0375 allowed.
        assert velocity.through_slope((1, 0.0), (25, 0.6), (49, 1.2), 0.025) == 0.025

    def test_blenders_own_slope_held_to_the_slower_move(self):
        assert velocity.through_slope((1, 0.0), (9, 0.1), (49, 1.2), 0.0225) == pytest.approx(
            0.01875
        )

    def test_blenders_own_slope_the_other_way_is_a_stop(self):
        assert velocity.through_slope((1, 0.0), (25, 0.6), (49, 1.2), -0.01) == 0.0

    @pytest.mark.parametrize(
        ("before", "after"),
        [
            ((1, 0.0), (49, 0.0)),  # turns back
            ((1, 0.6), (49, 1.2)),  # holds before
            ((1, 0.0), (49, 0.6)),  # holds after
            (None, (49, 1.2)),  # nothing before
            ((1, 0.0), None),  # nothing after
        ],
    )
    def test_a_stop_otherwise(self, before, after):
        assert velocity.through_slope(before, (25, 0.6), after) == 0.0

    @pytest.mark.parametrize("ratio", [0.1, 0.5, 1.0, 2.0, 10.0])
    def test_neither_move_passes_its_eased_timing(self, ratio):
        """Keyed with handles at thirds, each move is a cubic: never faster than
        1.5 times its average, never accelerating harder than 6 times its change
        over its duration squared, and never turning back."""
        keys = [(0.0, 0.0), (10.0, 1.0), (10.0 + 10.0 * ratio, 2.0), (40.0 + 10.0 * ratio, 2.5)]
        slopes = [
            velocity.through_slope(
                keys[i - 1] if i else None, keys[i], keys[i + 1] if i + 1 < len(keys) else None
            )
            for i in range(len(keys))
        ]
        for (x0, v0), (x1, v1), m0, m1 in zip(keys, keys[1:], slopes, slopes[1:], strict=False):
            span, change = x1 - x0, v1 - v0
            for step in range(1001):
                t = step / 1000
                speed = (
                    6 * t * (1 - t) * change
                    + m0 * span * (1 - 4 * t + 3 * t * t)
                    + m1 * span * (3 * t * t - 2 * t)
                ) / span
                bend = abs(
                    (6 - 12 * t) * change + m0 * span * (6 * t - 4) + m1 * span * (6 * t - 2)
                ) / span**2
                assert 0.0 <= speed <= 1.5 * change / span + 1e-12
                assert bend <= 6.0 * change / span**2 + 1e-12


class TestFramesAlong:
    """A joint move timed by following each joint along the eased curve."""

    def test_a_keyed_joint_takes_what_frames_to_move_gives(self):
        assert velocity.frames_along([(0.0, 1.2, None, 1.0)], [3.2], [None], 24.0) == (14, [])
        assert velocity.frames_along([(0.0, 1.0, None, 1.0)], [None], [1.0], 24.0) == (
            velocity.frames_to_move([1.0], [None], [1.0], 24.0), []
        )

    def test_a_mimic_at_twice_its_leader_counts_twice(self):
        doubled = (0.0, 0.5, lambda value: 2.0 * value, 2.0)
        assert velocity.frames_along([doubled], [1.0], [None], 24.0) == (
            velocity.frames_to_move([1.0], [1.0], [None], 24.0), []
        )

    def test_one_held_at_a_limit_part_way_counts_as_fast_as_it_goes(self):
        """grip 0 to 0.04, its mirror held at -0.02, the tip at twice the mirror:
        the tip moves 0.04 m, but all of it in the first half, where the eased
        curve is fastest -- as fast as 0.08 m over the whole move would go."""
        tip = (0.0, 0.04, lambda grip: 2.0 * max(-grip, -0.02) + 0.01, 2.0)
        assert velocity.frames_along([tip], [0.1], [None], 24.0) == (29, [])
        assert velocity.frames_to_move([0.04], [0.1], [None], 24.0) == 15, (
            "timed by where it ends, it would get half"
        )

    def test_a_jump_times_nothing_and_is_named(self):
        """A turn read wrapped flips from 1 to -1 at pi: a jump, whatever the frames."""
        flips = (3.13, 3.15, lambda a: 1.0 if a < math.pi else -1.0, 1.0)
        keyed = (0.0, 0.3, None, 1.0)
        assert velocity.frames_along([flips, keyed], [1.0, 1.0], [None, None], 24.0) == (
            velocity.frames_to_move([0.0, 0.3], [1.0, 1.0], [None, None], 24.0), [0]
        )

    def test_a_joint_that_doesnt_move_times_nothing(self):
        still = [None, (0.2, 0.2, None, 1.0)]
        assert velocity.frames_along(still, [1.0, 1.0], [None, None], 24.0) == (1, [])
