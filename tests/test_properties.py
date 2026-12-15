"""Properties that should hold for every melody (#35).

Each test states a rule and Hypothesis checks it on generated melodies; on a
failure it shrinks the input to a small counterexample. These complement the
worked examples in ``test_worked_examples.py``: a feature that always
returned zero would pass most of these, but not those.
"""

from __future__ import annotations

import math

import pytest
from hypothesis import assume, given
from hypothesis import strategies as st

from melody_features import features as F
from melody_features.core.representations import Melody
from tests.strategies import at_tempo, melodies, tempo_maps, with_tempo_map


def as_melody(m: dict) -> Melody:
    return Melody.from_notes(**m)


def call(name: str, m: dict):
    return F._invoke_feature(getattr(F, name), as_melody(m))


@given(melodies())
def test_mean_pitch_lies_within_the_pitch_range(m):
    assert min(m["pitches"]) <= F.mean_pitch(m["pitches"]) <= max(m["pitches"])


@given(melodies(min_notes=2, max_pitch=100), st.integers(1, 27))
def test_transposition_preserves_interval_features(m, shift):
    up = [p + shift for p in m["pitches"]]
    for name in ("mean_absolute_interval", "mean_melodic_interval", "absolute_interval_range", "interval_entropy"):
        fn = getattr(F, name)
        assert fn(up) == pytest.approx(fn(m["pitches"])), name
    assert F.pitch_range(up) == F.pitch_range(m["pitches"])


@given(melodies(min_notes=3), st.integers(2, 5))
def test_slowing_down_scales_inter_onset_intervals(m, factor):
    slower = [t * factor for t in m["starts"]]
    assert F.ioi_mean(slower) == pytest.approx(F.ioi_mean(m["starts"]) * factor)
    assert F.ioi_range(slower) == pytest.approx(F.ioi_range(m["starts"]) * factor)
    assert F.ioi_ratio_mean(slower) == pytest.approx(F.ioi_ratio_mean(m["starts"]))


QUARTER_NOTE_FEATURES = [
    "mean_rhythmic_value",
    "number_of_unique_durations",
    "number_of_different_rhythmic_values_present",
    "longest_rhythmic_value",
    "npvi",
    "duration_range",
    "modal_duration",
    "durdist1",
    "mean_rhythmic_value_run_length",
    "half_duration_transitions",
    "complete_rests_fraction",
    "longest_complete_rest",
    "mean_complete_rest_duration",
    "note_density_per_quarter_note",
    "syncopicity",
]


def _assert_same(a, b):
    if isinstance(a, dict):
        assert a.keys() == b.keys(), (a, b)
        a, b = list(a.values()), list(b.values())
    assert a == pytest.approx(b), (a, b)


@pytest.mark.parametrize("name", QUARTER_NOTE_FEATURES)
@given(m=melodies(min_notes=2), bpm=st.sampled_from([30, 120, 240]))
def test_quarter_note_features_do_not_depend_on_a_constant_tempo(name, m, bpm):
    # The same notation at a different constant tempo.
    _assert_same(call(name, m), call(name, at_tempo(m, bpm)))


@pytest.mark.parametrize("name", QUARTER_NOTE_FEATURES)
@given(m=melodies(min_notes=2), tempo_map=tempo_maps())
def test_quarter_note_features_follow_tempo_changes(name, m, tempo_map):
    # The same notation played with tempo changes, mid-note included (#36).
    _assert_same(call(name, m), call(name, with_tempo_map(m, tempo_map)))


@given(melodies())
def test_pitch_class_distribution_is_a_probability_distribution(m):
    dist = F.pcdist1(m["pitches"], m["starts"], m["ends"])
    assert all(0.0 <= v <= 1.0 for v in dist.values())
    assert sum(dist.values()) == pytest.approx(1.0)


@given(melodies(min_notes=2))
def test_reversing_pitch_order_negates_mean_interval_direction(m):
    forward = F.interval_direction_mean(m["pitches"])
    backward = F.interval_direction_mean(m["pitches"][::-1])
    assume(not math.isnan(forward))
    assert backward == pytest.approx(-forward)
