"""Default FANTASTIC features do not carry the R code's known bugs.

The bugs are reproduced only under ``fantastic_parity=True`` (see
"Reproducing the FANTASTIC R code" in the usage guide).
"""

import math

from melody_features.contour.interpolation_contour import InterpolationContour
from melody_features.feature_definitions.complexity import (
    duration_entropy,
    interval_entropy,
    pitch_entropy,
)
from melody_features.feature_definitions.timing import (
    dotted_duration_transitions,
    equal_duration_transitions,
    half_duration_transitions,
)


def _notes(beats):
    """Starts and ends in seconds at 120 BPM for durations in quarter notes."""
    starts, ends, t = [], [], 0.0
    for b in beats:
        starts.append(t)
        t += b * 0.5
        ends.append(t)
    return starts, ends


def test_dotted_note_then_plain_value_is_not_a_half_transition():
    starts, ends = _notes([1.5, 1.0])  # ratio 1.5
    assert half_duration_transitions(starts, ends) == 0.0
    assert dotted_duration_transitions(starts, ends) == 0.0


def test_half_and_double_are_half_transitions():
    starts, ends = _notes([1.0, 0.5, 1.0])
    assert half_duration_transitions(starts, ends) == 1.0


def test_one_to_three_and_three_to_one_are_dotted():
    starts, ends = _notes([0.25, 0.75, 0.25])  # 1:3 then 3:1
    assert dotted_duration_transitions(starts, ends) == 1.0
    starts, ends = _notes([1.0, 2.6])  # rounds to 3, but is not 3
    assert dotted_duration_transitions(starts, ends) == 0.0


def test_equal_transitions():
    starts, ends = _notes([0.5, 0.5, 1.0])
    assert equal_duration_transitions(starts, ends) == 0.5


def test_entropies_run_from_0_to_1():
    distinct = list(range(60, 90))  # 30 distinct pitches, more than 24
    assert math.isclose(pitch_entropy(distinct), 1.0)
    assert pitch_entropy([60] * 10) == 0.0
    assert math.isclose(interval_entropy([60, 62, 65, 69, 74]), 1.0)
    starts, ends = _notes([0.5, 1.0, 1.5, 2.0])
    assert math.isclose(duration_entropy(starts, ends), 1.0)
    assert pitch_entropy([60]) == 0.0


def test_a_lone_peak_is_a_turning_point():
    ic = InterpolationContour([60, 62, 64, 62, 60], [0, 1, 2, 3, 4], method="fantastic")
    assert ic.class_label == "ddbb"
    assert ic.direction_changes == 1.0
    parity = InterpolationContour(
        [60, 62, 64, 62, 60], [0, 1, 2, 3, 4], method="fantastic", parity=True
    )
    assert parity.class_label == "cccc"


def test_short_segments_are_not_dropped():
    # A 0.04 s segment rounds to 0 samples at 10 per second.
    times = [0.0, 1.0, 1.04, 2.0]
    pitches = [60, 64, 70, 66]
    ic = InterpolationContour(pitches, times, method="amads")
    # Weighted by duration, each |gradient| x duration is that segment's pitch change.
    assert math.isclose(ic.mean_gradient, (4 + 6 + 4) / 2.0)


def test_peak_on_second_or_second_to_last_note_counts_by_default():
    for pitches in ([60, 67, 60, 60, 60, 60], [60, 60, 60, 60, 67, 60]):
        times = list(range(len(pitches)))
        default = InterpolationContour(pitches, times, method="fantastic")
        assert default.mean_gradient > 0
        assert default.class_label != "cccc"
        parity = InterpolationContour(pitches, times, method="fantastic", parity=True)
        assert parity.mean_gradient == 0
        assert parity.class_label == "cccc"
