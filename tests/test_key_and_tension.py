"""Tests for the key and tonal-tension fixes (P8: #53, #56).

#53: tensile strain builds a minor key's centre on its own tonic, not on the
tonic of its relative major as Partitura 1.6.0 does; ``partitura_parity=True``
reproduces Partitura.

#56: ``temperley_likelihood`` and ``tonal_entropy`` weight key-finding by note
duration when durations are given, as ``key`` and ``mode`` do, and the
pipeline gives them the melody's durations.
"""

from __future__ import annotations

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings

from melody_features import features as F
from melody_features.algorithms.common import compute_tonality_vector
from melody_features.algorithms.tonal_tension import (
    NOTES_BY_FIFTHS,
    _key_tonic_idx,
    estimate_tonaltension,
)
from melody_features.core.representations import Melody
from melody_features.feature_definitions.tonality import get_tonality_features
from tests.strategies import melodies

pytestmark = pytest.mark.filterwarnings("ignore:No pitch spelling information")


def mel(pitches, durations):
    starts = list(np.cumsum([0.0] + list(durations[:-1])))
    ends = [s + d for s, d in zip(starts, durations)]
    return Melody.from_notes(pitches, starts, ends, tempo=120)


# An A minor arpeggio with long tonic notes: inferred key A minor.
A_MINOR = ([57, 60, 64, 69, 64, 60, 57], [2, 0.5, 0.5, 2, 0.5, 0.5, 2])
# Counted note by note this is C major (six short C, E, G); weighted by
# duration the two long As make it A minor.
COUNTS_DISAGREE = ([60, 64, 67, 60, 64, 67, 57, 57], [0.25] * 6 + [3, 3])


# --- #53 tensile strain key centre -------------------------------------------


@pytest.mark.parametrize(
    "fifths, tonic, parity_tonic",
    [
        (0, ("A", 0), ("C", 0)),  # A minor; Partitura uses C
        (-3, ("C", 0), ("E", -1)),  # C minor; Partitura uses E flat
        (1, ("E", 0), ("G", 0)),  # E minor; Partitura uses G
    ],
)
def test_minor_key_centre_is_on_the_minor_tonic(fifths, tonic, parity_tonic):
    assert NOTES_BY_FIFTHS[_key_tonic_idx(fifths, -1)] == tonic
    assert NOTES_BY_FIFTHS[_key_tonic_idx(fifths, -1, partitura_parity=True)] == parity_tonic


@pytest.mark.parametrize("parity", [False, True])
def test_major_key_centre_is_unchanged(parity):
    assert NOTES_BY_FIFTHS[_key_tonic_idx(0, 1, parity)] == ("C", 0)
    assert NOTES_BY_FIFTHS[_key_tonic_idx(2, 1, parity)] == ("D", 0)


def test_minor_arpeggio_is_closer_to_its_own_tonic():
    melody = mel(*A_MINOR)
    features = get_tonality_features(melody)
    parity = get_tonality_features(melody, partitura_parity=True)
    assert features["key"] == "A minor"
    # The A minor triad sits near the A minor centre; Partitura measures it
    # against C minor, which is further away.
    assert features["mean_tensile_strain"] < parity["mean_tensile_strain"]
    # Cloud diameter and momentum do not depend on the key.
    for name in ("mean_cloud_diameter", "mean_cloud_momentum"):
        assert features[name] == parity[name]


def test_parity_option_reaches_every_tensile_strain_feature():
    melody = mel(*A_MINOR)
    for name in ("mean_tensile_strain", "std_tensile_strain"):
        func = getattr(F, name)
        assert func(melody) != func(melody, partitura_parity=True)
    default = F.tonal_tension(melody)["tensile_strain"]
    parity = F.tonal_tension(melody, partitura_parity=True)["tensile_strain"]
    assert default != parity


def test_parity_results_are_cached_separately():
    melody = mel(*A_MINOR)
    first = estimate_tonaltension(melody)["tensile_strain"]
    parity = estimate_tonaltension(melody, partitura_parity=True)["tensile_strain"]
    again = estimate_tonaltension(melody)["tensile_strain"]
    assert first == again
    assert first != parity


def test_get_all_features_passes_partitura_parity():
    melody = mel(*A_MINOR)
    column = "tonality.mean_tensile_strain"
    default = F.get_all_features([melody], skip_idyom=True, n_jobs=1)
    parity = F.get_all_features([melody], skip_idyom=True, n_jobs=1, partitura_parity=True)
    assert default[column].iloc[0] == pytest.approx(
        get_tonality_features(melody)["mean_tensile_strain"]
    )
    assert parity[column].iloc[0] == pytest.approx(
        get_tonality_features(melody, partitura_parity=True)["mean_tensile_strain"]
    )
    assert default[column].iloc[0] != parity[column].iloc[0]


@settings(max_examples=40, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(melodies(min_notes=2, max_notes=20, min_pitch=36, max_pitch=96))
def test_parity_changes_only_minor_tensile_strain(melody_dict):
    melody = Melody.from_notes(**melody_dict)
    default = get_tonality_features(melody)
    parity = get_tonality_features(melody, partitura_parity=True)
    for name in ("mean_cloud_diameter", "std_cloud_diameter",
                 "mean_cloud_momentum", "std_cloud_momentum"):
        assert default[name] == parity[name]
    if default["mode"] == "major":
        assert default["mean_tensile_strain"] == parity["mean_tensile_strain"]
        assert default["std_tensile_strain"] == parity["std_tensile_strain"]


# --- #56 duration-weighted key in Temperley and tonal entropy -----------------


def test_counts_and_durations_choose_different_keys_for_the_example():
    pitches, durations = COUNTS_DISAGREE
    pcs = [p % 12 for p in pitches]
    assert "major" in compute_tonality_vector(pcs)[0][0]
    assert "minor" in compute_tonality_vector(pcs, durations)[0][0]
    assert get_tonality_features(mel(pitches, durations))["mode"] == "minor"


def test_temperley_likelihood_uses_durations_for_the_key_profile():
    pitches, durations = COUNTS_DISAGREE
    by_count = F.temperley_likelihood(pitches, log=True)
    by_duration = F.temperley_likelihood(pitches, log=True, durations=durations)
    assert by_count != by_duration
    # Equal durations give the note-count result.
    assert F.temperley_likelihood(
        pitches, log=True, durations=[1.0] * len(pitches)
    ) == pytest.approx(by_count)


def test_tonal_entropy_uses_durations():
    pitches, durations = COUNTS_DISAGREE
    assert F.tonal_entropy(pitches, durations) != F.tonal_entropy(pitches)
    assert F.tonal_entropy(pitches, [2.0] * len(pitches)) == pytest.approx(
        F.tonal_entropy(pitches)
    )


def test_pipeline_gives_durations_to_key_weighted_features():
    pitches, durations = COUNTS_DISAGREE
    melody = mel(pitches, durations)
    seconds = [e - s for s, e in zip(melody.starts, melody.ends)]
    assert F._invoke_feature(F.temperley_likelihood, melody) == pytest.approx(
        F.temperley_likelihood(pitches, durations=seconds)
    )
    assert F._invoke_feature(F.tonal_entropy, melody) == pytest.approx(
        F.tonal_entropy(pitches, seconds)
    )
    complexity = F.get_complexity_features(melody)
    assert complexity["tonal_entropy"] == pytest.approx(F.tonal_entropy(pitches, seconds))


@settings(max_examples=60, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(melodies(min_notes=2, max_notes=20))
def test_temperley_key_profile_agrees_with_mode(melody_dict):
    """The profile Temperley picks is the mode reported for the melody (#56)."""
    melody = Melody.from_notes(**melody_dict)
    durations = [e - s for s, e in zip(melody.starts, melody.ends)]
    pcs = [p % 12 for p in melody.pitches]
    temperley_mode = "major" if "major" in compute_tonality_vector(pcs, durations)[0][0] else "minor"
    assert get_tonality_features(melody)["mode"] == temperley_mode
    assert F._invoke_feature(F.temperley_likelihood, melody) == F.temperley_likelihood(
        melody.pitches, durations=durations
    )
