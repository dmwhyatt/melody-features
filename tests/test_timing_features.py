from types import SimpleNamespace

from melody_features.features import (
    amount_of_staccato,
    average_time_between_attacks,
    complete_rests_fraction,
    dotted_duration_transitions,
    duration_in_seconds,
    equal_duration_transitions,
    global_duration,
    half_duration_transitions,
    ioi_contour,
    ioi_mean,
    ioi_standard_deviation,
    length,
    note_density_per_quarter_note,
    prevalence_of_long_rhythmic_values,
    prevalence_of_medium_rhythmic_values,
    prevalence_of_short_rhythmic_values,
    short_note_fraction,
    total_number_of_notes,
    variability_of_time_between_attacks,
)


def test_note_density_per_quarter_note_handles_single_note():
    melody = SimpleNamespace(starts=[0.0], tempo=120.0, total_duration=0.5)
    assert note_density_per_quarter_note(melody) == 1.0


def test_aliases_point_to_same_implementations():
    assert length is total_number_of_notes
    assert global_duration is duration_in_seconds
    assert ioi_mean is average_time_between_attacks
    assert ioi_standard_deviation is variability_of_time_between_attacks
    assert amount_of_staccato is short_note_fraction


def test_ioi_contour_requires_three_onsets():
    assert ioi_contour([0.0, 0.5]) == []
    assert ioi_contour([0.0, 0.5, 1.0]) == [0]


def test_rhythmic_prevalence_bins_overlap():
    # Uniform half-note values occupy the shared medium/long boundary bin.
    starts = [0.0, 1.0, 2.0]
    ends = [1.0, 2.0, 3.0]
    total = (
        prevalence_of_short_rhythmic_values(starts, ends)
        + prevalence_of_medium_rhythmic_values(starts, ends)
        + prevalence_of_long_rhythmic_values(starts, ends)
    )
    assert total > 1.0


def test_complete_rests_fraction_uses_all_silent_runs():
    starts = [0.00, 0.30, 0.60]
    ends = [0.05, 0.35, 0.65]
    # Includes both short and long complete silent runs.
    assert complete_rests_fraction(starts, ends, tempo=120.0) > 0.5


def test_duration_transition_features_ignore_tempo_parameter():
    starts = [0.0, 0.5, 1.0, 1.5]
    ends = [0.25, 0.75, 1.25, 1.75]
    assert equal_duration_transitions(starts, ends, tempo=60.0) == equal_duration_transitions(
        starts, ends, tempo=180.0
    )
    assert half_duration_transitions(starts, ends, tempo=60.0) == half_duration_transitions(
        starts, ends, tempo=180.0
    )
    assert dotted_duration_transitions(starts, ends, tempo=60.0) == dotted_duration_transitions(
        starts, ends, tempo=180.0
    )


# --- P4a: tempo map, mean tempo, rests and the beat histogram ---------------

import math
from unittest.mock import patch

import numpy as np
import pytest

from melody_features import features as F
from melody_features.core.representations import Melody
from melody_features.feature_definitions import timing as T


def _call(name, melody):
    return F._invoke_feature(getattr(F, name), melody)


@pytest.mark.parametrize(
    "changes, expected",
    [
        ([(0, 120), (10, 60)], 120.0),  # change after the last offset (#27)
        ([(0, 120), (1.0, 60)], 120.0),  # change at the last offset
        ([(0, 60), (0.5, 120)], 90.0),  # 0.5 s at each tempo
    ],
)
def test_mean_tempo_weights_tempi_over_the_sounding_passage(changes, expected):
    melody = Melody.from_notes(
        [60, 62], [0, 0.5], [0.5, 1], tempo=changes[0][1], tempo_changes=changes
    )
    assert F.mean_tempo(melody) == pytest.approx(expected)


def test_mean_tempo_ignores_tempo_before_the_first_onset():
    melody = Melody.from_notes(
        [60, 62], [2.0, 2.5], [2.5, 3.0], tempo=60, tempo_changes=[(0, 60), (2.0, 120)]
    )
    assert F.mean_tempo(melody) == 120.0
    assert F.tempo_variability(melody) == 0.0


def test_note_spanning_a_tempo_change_is_measured_in_quarter_notes():
    # One quarter note at 120 BPM (0.5 s) then one at 60 BPM (1 s); the
    # second note starts 0.25 s before the change and lasts half a quarter
    # at each tempo.
    melody = Melody.from_notes(
        [60, 62], [0.0, 0.75], [0.5, 1.25], tempo=120, tempo_changes=[(0, 120), (1.0, 60)]
    )
    assert F._get_durations(melody.starts, melody.ends, 120, melody.tempo_changes) == [1.0, 0.75]


def test_rests_run_to_the_stored_total_duration():
    starts, ends = [0.0, 1.0], [0.5, 1.5]
    # Without a stored length the passage ends at the last offset (#38).
    assert F.complete_rests_fraction(starts, ends) == pytest.approx(1 / 3)
    assert F.longest_complete_rest(starts, ends) == 1.0
    # A file's stored length includes its trailing silence, as in jSymbolic.
    assert F.complete_rests_fraction(starts, ends, total_duration=2.0) == pytest.approx(0.5)
    assert F.mean_complete_rest_duration(starts, ends, total_duration=2.0) == 1.0


def test_rests_ignore_overlapping_and_zero_length_notes():
    # Overlapping spans leave no rest between them; a zero-length note is not sounding.
    starts, ends = [0.0, 0.25, 1.0, 1.5], [0.5, 0.75, 1.0, 2.0]
    runs = T._silent_run_lengths_qn(starts, ends, min_qn_threshold=0.0)
    assert runs == [pytest.approx(1.5)]


def test_beat_histogram_ties_do_not_depend_on_fft_rounding():
    # Onsets every quarter note give exact ties between 40, 60 and 120 BPM
    # in the histogram, which rounding noise in the FFT used to break
    # differently on different machines. The lowest tied BPM wins, as in
    # jSymbolic, whatever the noise.
    starts = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5]
    ends = [s + 0.5 for s in starts]
    expected = F.strongest_rhythmic_pulse(starts, ends)
    real_irfft = np.fft.irfft
    for sign in (1, -1):
        T._get_beat_histogram_values_from_ticks.cache_clear()
        noisy = lambda *a, **k: real_irfft(*a, **k) + sign * 1e-9 * np.arange(len(real_irfft(*a, **k)))
        with patch.object(np.fft, "irfft", noisy):
            assert F.strongest_rhythmic_pulse(starts, ends) == expected
    T._get_beat_histogram_values_from_ticks.cache_clear()


def test_beat_histogram_of_one_note_is_empty():
    for name in ("strongest_rhythmic_pulse", "strength_of_strongest_rhythmic_pulse",
                 "harmonicity_of_two_strongest_rhythmic_pulses", "rhythmic_variability",
                 "strength_ratio_of_two_strongest_rhythmic_pulses", "polyrhythms"):
        assert getattr(F, name)([0.0], [0.5]) == 0.0, name


# --- Review fixes -------------------------------------------------------------


def _quarters_with_tempo_change():
    # Four quarter notes at 120 BPM, then four at 90 BPM from 2 s.
    starts = [i * 0.5 for i in range(4)] + [2 + i * (2 / 3) for i in range(4)]
    ends = [s + (0.5 if s < 2 else 2 / 3) for s in starts]
    return starts, ends, [(0.0, 120.0), (2.0, 90.0)]


def test_equal_durations_stay_equal_through_a_tempo_change():
    from melody_features.feature_definitions import timing

    starts, ends, changes = _quarters_with_tempo_change()
    assert timing.number_of_unique_durations(starts, ends, 120, tempo_changes=changes) == 1
    assert timing.equal_duration_transitions(starts, ends, 120, tempo_changes=changes) == 1.0


def test_tempo_changes_at_the_same_time_keep_the_last():
    from melody_features.feature_utils import tempo_segments

    assert tempo_segments(120, [(0, 120), (4.0, 90), (4.0, 60)]) == [(0.0, 120.0), (4.0, 60.0)]
