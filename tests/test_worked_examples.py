"""Small melodies whose feature values can be worked out by hand (#35).

Each expected value comes with its calculation, so a failure can be checked
without the source of the reference toolbox.
"""

import pytest

from melody_features import features as F

C_D_C = [60, 62, 60]


def test_mean_absolute_interval():
    # Intervals +2 and -2 semitones; mean of |2| and |2| is 2.
    assert F.mean_absolute_interval(C_D_C) == 2.0


def test_mean_melodic_interval_is_unsigned():
    # jSymbolic's Mean_Melodic_Interval averages absolute intervals: (2 + 2) / 2.
    assert F.mean_melodic_interval(C_D_C) == 2.0


def test_absolute_interval_range():
    # Absolute intervals are 2 and 2, so their range is 0.
    assert F.absolute_interval_range(C_D_C) == 0


def test_interval_direction_mean():
    # Up then down: (+1 - 1) / 2 = 0. A rising scale: every sign is +1.
    assert F.interval_direction_mean(C_D_C) == 0.0
    assert F.interval_direction_mean([60, 62, 64, 65]) == 1.0


def test_mean_pitch():
    # (60 + 62 + 60) / 3 = 60.666...
    assert F.mean_pitch(C_D_C) == pytest.approx(182 / 3)


def test_pitch_range():
    # Highest minus lowest: 67 - 60.
    assert F.pitch_range([60, 67, 64]) == 7


def test_melodic_interval_histogram_and_mode():
    # C D C G: absolute intervals 2, 2, 7.
    assert F.melodic_interval_histogram([60, 62, 60, 67]) == {2: 2, 7: 1}
    # C D E D: absolute intervals 2, 2, 2.
    assert F.modal_interval([60, 62, 64, 62]) == 2


def test_inter_onset_intervals():
    # Onsets 0, 0.5, 1.5 s: IOIs 0.5 and 1.0 s.
    starts = [0, 0.5, 1.5]
    assert F.ioi_mean(starts) == 0.75  # (0.5 + 1.0) / 2
    assert F.ioi_range(starts) == 0.5  # 1.0 - 0.5
    assert F.ioi_ratio_mean(starts) == 2.0  # 1.0 / 0.5


def test_note_durations():
    # Durations 0.5 s and 1.0 s.
    assert F.average_note_duration([0, 1], [0.5, 2]) == 0.75
    assert F.maximum_note_duration([0, 1], [0.5, 2]) == 1


def test_mean_rhythmic_value_in_quarter_notes():
    # At 120 BPM a quarter note lasts 0.5 s. Durations 0.5, 0.5, 1.0 s are
    # 1, 1 and 2 quarter notes; their mean is 4/3.
    assert F.mean_rhythmic_value([0, 0.5, 1.0], [0.5, 1.0, 2.0], tempo=120) == pytest.approx(4 / 3)


def test_npvi():
    # nPVI = 100 / (m - 1) * sum |d_k - d_k+1| / ((d_k + d_k+1) / 2).
    # Equal durations give 0. Durations 1 and 2: 100 * 1 / 1.5 = 66.67.
    assert F.npvi([0, 1, 2], [1, 2, 3]) == 0.0
    assert F.npvi([0, 1, 3], [1, 3, 4]) == pytest.approx(200 / 3)


def test_pitch_class_distribution_of_a_triad():
    # C, E and G with equal durations: one third each.
    dist = F.pcdist1([60, 64, 67], [0, 1, 2], [1, 2, 3])
    assert dist == pytest.approx({0: 1 / 3, 4: 1 / 3, 7: 1 / 3})
