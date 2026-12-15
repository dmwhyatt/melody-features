"""Regression tests for the pitch and tonal feature fixes (P4b).

Covers #20 (signed interval-direction biases), #25 (histogram bins), #26
(register-aware scalar passages), the pitch and tonal parts of #38 (Narmour
summaries, mobility and tessitura, duration-weighted key-finding with
conventional spelling, inferred mode by default, deterministic Temperley
likelihood), tonality caching from #41, the #13 key-signature consumers and
empty melodies in the tonality features.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from melody_features import features as F
from melody_features.algorithms import (
    compute_tonality_vector,
    longest_conjunct_scalar_passage,
    longest_monotonic_conjunct_scalar_passage,
)
from melody_features.algorithms.narmour import narmour_vector
from melody_features.algorithms.tonal_tension import estimate_tonaltension
from melody_features.core.representations import Melody
from melody_features.feature_definitions.tonality import get_tonality_features
from melody_features.utils.distributional import histogram_bins

pytestmark = pytest.mark.filterwarnings("ignore:No pitch spelling information")


def mel(pitches, durations=None, **kwargs):
    durations = durations or [0.5] * len(pitches)
    starts = list(np.cumsum([0.0] + list(durations[:-1])))
    ends = [s + d for s, d in zip(starts, durations)]
    return Melody.from_notes(pitches, starts, ends, tempo=120, **kwargs)


def with_key_signature(melody, root, mode_name, fifths):
    melody.midi_data["key_signature_info"] = {
        "has_key_signature": True,
        "first_key_signature": (root, mode_name),
        "all_key_signatures": [(root, mode_name)],
        "fifths": fifths,
        "mode": 1 if mode_name == "major" else -1,
    }
    return melody


# --- #20 ivdirdist1 ----------------------------------------------------------


@pytest.mark.parametrize(
    "pitches, expected",
    [
        ([60, 62, 64], {2: 1.0}),  # only ascends
        ([64, 62, 60], {2: -1.0}),  # only descends
        ([60, 62, 60], {2: 0.0}),  # balanced
        ([60, 67, 60, 62], {2: 1.0, 7: 0.0}),
    ],
)
def test_ivdirdist1_keeps_signed_biases(pitches, expected):
    starts = [i * 0.5 for i in range(len(pitches))]
    ends = [s + 0.5 for s in starts]
    result = F.ivdirdist1(pitches, starts, ends)
    assert result.keys() == expected.keys()  # absent sizes are omitted
    for size, bias in expected.items():
        assert result[size] == pytest.approx(bias, abs=1e-9)
        assert -1.0 <= result[size] <= 1.0


# --- #25 histogram bins ------------------------------------------------------


@pytest.mark.parametrize(
    "values",
    [
        [0.5, 0.5001, 0.5002],
        [1.0, 1.0, 1.0],
        [0.1, 0.2, 5.0, 5.00001, 7.3],
        list(np.linspace(-1, 1, 24)),
    ],
)
def test_histogram_keeps_every_observation(values):
    bins = 4
    histogram = histogram_bins(values, bins)
    assert len(histogram) == bins
    assert sum(histogram.values()) == len(values)


def test_histogram_labels_keep_two_decimals_when_distinct():
    assert list(histogram_bins([0, 1, 2, 3], 2)) == ["0.00-1.50", "1.50-3.00"]


def test_histogram_of_nothing_is_empty():
    assert histogram_bins([], 5) == {}


# --- #26 scalar passages -----------------------------------------------------


C_MAJOR = [("C major", 1.0)]


@pytest.mark.parametrize(
    "pitches, conjunct, monotonic",
    [
        ([60, 74, 88], 0, 0),  # compound leaps: no passage, lone note is 0 (D14)
        ([60, 72, 84], 0, 0),  # octave leaps
        ([69, 71, 72, 74], 4, 4),  # across the octave boundary B -> C
        ([72, 71, 69, 67], 4, 4),  # descending
        ([60, 62, 60, 62], 4, 2),  # direction changes
        ([60, 60, 62, 62, 64], 3, 3),  # repeats are removed first
        ([60, 62, 76, 77], 2, 2),  # a leap breaks the passage
    ],
)
def test_scalar_passages_are_register_aware(pitches, conjunct, monotonic):
    assert longest_conjunct_scalar_passage(pitches, C_MAJOR) == conjunct
    assert longest_monotonic_conjunct_scalar_passage(pitches, C_MAJOR) == monotonic


def test_scalar_proportions_follow_passages():
    assert F.proportion_conjunct_scalar(with_key_signature(mel([60, 74, 88]), "C", "major", 0)) == 0.0


# --- #38 Narmour ---------------------------------------------------------------


def test_narmour_features_are_means_over_three_note_groups():
    pitches = [60, 60, 67, 67, 69, 69, 67, 65, 65, 64, 64, 62, 62, 60]
    for name, code in [
        ("narmour_proximity", "pr"),
        ("narmour_closure", "cl"),
        ("narmour_registral_direction", "rd"),
        ("narmour_registral_return", "rr"),
        ("narmour_intervallic_difference", "id"),
    ]:
        expected = np.mean(narmour_vector(pitches, code)[2:])
        assert getattr(F, name)(pitches) == pytest.approx(expected)


def test_narmour_needs_three_notes():
    assert F.narmour_proximity([60, 67]) == 0.0


# --- #38 mobility and tessitura -------------------------------------------------


def test_mobility_vector_keeps_undefined_values():
    values = F.mobility([60, 60, 62, 64, 62, 60])
    assert len(values) == 6
    assert any(math.isnan(v) for v in values)


def test_mobility_and_tessitura_summaries_skip_undefined_values():
    pitches = [60, 60, 62, 64, 62, 60, 59, 60]
    finite = [v for v in F.mobility(pitches) if math.isfinite(v)]
    assert F.mean_mobility(pitches) == pytest.approx(np.mean(finite))
    assert F.mobility_std(pitches) == pytest.approx(np.std(finite, ddof=1))
    tess = [v for v in F.tessitura(pitches) if math.isfinite(v)]
    assert any(math.isinf(v) for v in F.tessitura(pitches))
    assert F.mean_tessitura(pitches) == pytest.approx(np.mean(tess))
    assert math.isfinite(F.tessitura_std(pitches))


# --- #38 key-finding ------------------------------------------------------------


def test_key_finding_weights_pitch_classes_by_duration():
    pcs = [0, 2, 4, 5, 7]
    counted = compute_tonality_vector(pcs)
    weighted = compute_tonality_vector(pcs, [0.5, 0.5, 0.5, 0.5, 4.0])
    assert counted[0][0] == "C major"
    assert weighted[0][0] == "G major"


def test_equal_durations_match_counting():
    pcs = [0, 4, 7, 9, 2]
    assert compute_tonality_vector(pcs, [1.0] * 5) == compute_tonality_vector(pcs)


@pytest.mark.parametrize(
    "pitches, expected",
    [
        ([70, 72, 74, 75, 77, 79, 81, 82], "Bb major"),
        ([63, 65, 67, 68, 70, 72, 74, 75], "Eb major"),
        ([70, 72, 73, 75, 77, 78, 80, 82, 70], "bb minor"),
    ],
)
def test_inferred_keys_use_conventional_spelling(pitches, expected):
    assert compute_tonality_vector([p % 12 for p in pitches])[0][0] == expected


def test_feature_functions_use_durations_from_the_melody():
    melody = mel([60, 62, 64, 65, 67], [0.5, 0.5, 0.5, 0.5, 4.0])
    assert F.key(melody) == "G major"
    assert F._invoke_feature(F.tonalness, melody) == pytest.approx(
        abs(compute_tonality_vector([0, 2, 4, 5, 7], [0.5, 0.5, 0.5, 0.5, 4.0])[0][1])
    )


# --- #38 mode inferred by default (D12) -----------------------------------------


def test_mode_is_inferred_by_default():
    # A minor melody whose file says C major, as every bundled Essen file does.
    melody = with_key_signature(mel([57, 60, 64, 57, 59, 60, 62, 64, 57]), "C", "major", 0)
    assert F.mode(melody) == "minor"
    assert F.mode(melody, key_estimation="infer_if_necessary") == "major"
    assert get_tonality_features(melody)["mode"] == "minor"


def test_file_key_matches_inferred_spelling_for_scalar_features():
    melody = with_key_signature(mel([70, 72, 74, 75, 77, 79, 81, 82]), "Bb", "major", -2)
    assert F.longest_conjunct_scalar_passage(melody, key_estimation="always_read_from_file") == 8


# --- #38 Temperley likelihood ---------------------------------------------------


def test_temperley_likelihood_is_deterministic():
    pitches = [60, 62, 64, 65, 67, 69, 71, 72]
    values = {F.temperley_likelihood(pitches) for _ in range(3)}
    assert len(values) == 1
    (value,) = values
    assert 0 < value < 1
    assert F.temperley_likelihood(pitches, log=True) == pytest.approx(math.log(value))


def test_temperley_log_likelihood_does_not_underflow():
    pitches = [60, 62, 64, 65, 67, 69, 71, 72] * 40
    assert F.temperley_likelihood(pitches) == 0.0
    value = F.temperley_likelihood(pitches, log=True)
    assert math.isfinite(value) and value < 0


# --- #13 consumers, #41 caching, empty melodies ---------------------------------


def test_tonal_tension_uses_the_melody_key_signature():
    pitches = [57, 60, 64, 57, 59, 60, 62, 64, 57]
    a_minor = with_key_signature(mel(pitches), "A", "minor", 0)
    c_minor = with_key_signature(mel(pitches), "C", "minor", -3)
    strain = lambda m: estimate_tonaltension(m, key_estimation="always_read_from_file")[
        "tensile_strain"
    ]
    assert strain(a_minor) != strain(c_minor)


def test_tonal_tension_is_cached_without_sharing_lists():
    melody = mel([60, 62, 64, 65, 67, 65, 64, 62, 60])
    first = estimate_tonaltension(melody)
    first["tensile_strain"].append(99.0)
    second = estimate_tonaltension(melody)
    assert 99.0 not in second["tensile_strain"]
    assert second == estimate_tonaltension(mel([60, 62, 64, 65, 67, 65, 64, 62, 60]))


def test_tonality_features_of_an_empty_melody():
    features = get_tonality_features(Melody.from_notes([], [], []))
    assert features["key"] == "unknown"
    assert features["mean_tensile_strain"] == 0.0
    assert features["tonal_tension"]["tensile_strain"] == []


# --- Review fixes -------------------------------------------------------------


def test_chromatic_run_does_not_crash_tonality_features():
    from melody_features.features import get_tonality_features

    run = Melody.from_notes(
        list(range(60, 72)), [i * 0.5 for i in range(12)], [i * 0.5 + 0.5 for i in range(12)]
    )
    assert get_tonality_features(run)["tonalness"] == 0.0


def test_unknown_key_estimation_is_rejected():
    import pytest

    from melody_features.feature_definitions.tonality import _resolve_key_for_melody

    melody = Melody.from_notes([60, 62, 64], [0, 0.5, 1], [0.5, 1, 1.5])
    with pytest.raises(ValueError, match="key_estimation"):
        _resolve_key_for_melody(melody, key_estimation="infer_if_necesary")


@pytest.mark.parametrize("pitches", [[100, 121, 127], [0, 1, 0], [127, 126]])
def test_temperley_likelihood_handles_the_whole_midi_range(pitches):
    value = F.temperley_likelihood(pitches, log=True)
    assert math.isfinite(value)


@pytest.mark.parametrize("bad", [128, -1, 60.5])
def test_temperley_likelihood_rejects_pitches_outside_midi(bad):
    with pytest.raises(ValueError, match="0-127"):
        F.temperley_likelihood([60, bad])
