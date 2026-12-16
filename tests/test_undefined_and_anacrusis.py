"""Undefined feature values and the anacrusis option (P10: #39, #38).

#39: features with no result for a melody return their 1.3.4 sentinel
(-1, -1.0, 5.0) marked as undefined. ``get_all_features`` reports the plain
sentinel by default, so default output is unchanged, and NaN with
``nan_for_undefined=True``.

#38: ``anacrusis`` (quarter notes) moves the bar lines ``syncopicity`` uses.
"""

from __future__ import annotations

import logging
import math
import pickle

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from melody_features import features as F
from melody_features.core.representations import Melody
from melody_features.feature_utils import is_undefined, undefined
from melody_features.io.midi import import_midi, load_midi
from tests.strategies import melodies

ONE_NOTE = dict(pitches=[60], starts=[0.0], ends=[1.0], tempo=60)

# (feature, sentinel) for a one-note melody.
ONE_NOTE_SENTINELS = [
    ("compltrans", 5.0),
    ("complebm_pitch", 5.0),
    ("complebm_rhythm", 5.0),
    ("complebm_optimal", 5.0),
    ("melodic_large_intervals", -1.0),
    ("direction_of_melodic_motion", -1.0),
]


# --- the marker ---------------------------------------------------------------


@pytest.mark.parametrize("sentinel", [-1, -1.0, 5.0])
def test_marker_behaves_as_its_sentinel(sentinel):
    value = undefined(sentinel)
    assert is_undefined(value)
    assert value == sentinel
    assert repr(value) == repr(sentinel)
    assert type(value.plain()) is type(sentinel)
    restored = pickle.loads(pickle.dumps(value))
    assert is_undefined(restored) and restored == sentinel
    assert not is_undefined(sentinel)


def test_marker_rejects_non_numbers():
    for bad in (None, "x", True):
        with pytest.raises(TypeError):
            undefined(bad)


# --- standalone features --------------------------------------------------------


@pytest.mark.parametrize("name, sentinel", ONE_NOTE_SENTINELS)
def test_one_note_melody_gives_marked_sentinel(name, sentinel):
    value = F._invoke_feature(getattr(F, name), Melody.from_notes(**ONE_NOTE))
    assert is_undefined(value)
    assert value == sentinel


def test_empty_melody_sentinels_are_marked():
    empty = Melody.from_notes([], [], [])
    assert is_undefined(F.melodic_embellishment([], [], [])) and F.melodic_embellishment([], [], []) == -1.0
    assert is_undefined(F.referent(empty)) and F.referent(empty) == -1
    assert is_undefined(F.proportion_inscale(empty)) and F.proportion_inscale(empty) == -1.0
    assert F.variable_melodic_intervals([60], 7) == -1.0
    assert is_undefined(F.variable_melodic_intervals([60], 7))


def test_defined_values_are_not_marked():
    melody = Melody.from_notes([60, 62, 64, 67], [0, 1, 2, 3], [1, 2, 3, 4], tempo=60)
    for name, _ in ONE_NOTE_SENTINELS:
        assert not is_undefined(F._invoke_feature(getattr(F, name), melody))


# --- get_all_features --------------------------------------------------------------


def _columns(df, names):
    out = {}
    for name in names:
        matches = [c for c in df.columns if c.split(".", 1)[-1] == name]
        assert len(matches) == 1, (name, matches)
        out[name] = df[matches[0]].iloc[0]
    return out


@pytest.mark.parametrize("n_jobs", [1, 2])
def test_pipeline_reports_sentinels_by_default_and_nan_when_asked(n_jobs):
    melodies_ = [Melody.from_notes(**ONE_NOTE), Melody.from_notes([60, 64], [0, 1], [1, 2], tempo=60)]
    names = [name for name, _ in ONE_NOTE_SENTINELS]
    with pytest.warns(FutureWarning, match="nan_for_undefined"):
        default = F.get_all_features(
            melodies_, skip_idyom=True, n_jobs=n_jobs, log_level=logging.CRITICAL
        )
    values = _columns(default, names)
    for name, sentinel in ONE_NOTE_SENTINELS:
        assert values[name] == sentinel
        assert type(values[name]) is not type(undefined(sentinel))  # plain in the frame

    nan = F.get_all_features(
        melodies_, skip_idyom=True, n_jobs=n_jobs, nan_for_undefined=True,
        log_level=logging.CRITICAL,
    )
    for name, value in _columns(nan, names).items():
        assert math.isnan(value), name


# --- anacrusis ------------------------------------------------------------------------


def test_anacrusis_moves_the_bar_lines():
    # 4/4 at 60 BPM. A half note at 2.0: on beat 3 counted from 0, but on
    # beat 2 (a syncopation) when a one-beat pickup puts the downbeat at 1.0.
    pitches = [60, 62, 64, 65, 67, 65, 64, 62, 60]
    starts = [0, 1, 2, 4, 5, 6, 7, 8, 9]
    ends = [1, 2, 4, 5, 6, 7, 8, 9, 10]
    plain = Melody.from_notes(pitches, starts, ends, tempo=60)
    pickup = Melody.from_notes(pitches, starts, ends, tempo=60, anacrusis=1)
    assert plain.anacrusis == 0.0 and pickup.anacrusis == 1.0
    assert F.syncopicity(plain) == 0.0
    assert F.syncopicity(pickup) == pytest.approx(1 / 9)


@settings(max_examples=60, deadline=None)
@given(melodies(min_notes=2, max_notes=20), st.sampled_from([0.5, 1.0, 1.5, 3.0]))
def test_shifting_by_the_anacrusis_gives_the_same_syncopicity(melody, pickup):
    """A melody delayed by `pickup` with that anacrusis has the same bar lines."""
    shifted = dict(
        melody,
        starts=[s + pickup for s in melody["starts"]],
        ends=[e + pickup for e in melody["ends"]],
    )
    original = Melody.from_notes(**melody)
    delayed = Melody.from_notes(**shifted, anacrusis=pickup)
    assert F.syncopicity(delayed) == pytest.approx(F.syncopicity(original))


def test_anacrusis_survives_rebuilding_the_melody():
    melody = Melody.from_notes([60, 62, 64], [0, 1, 2], [1, 2, 3], tempo=60, anacrusis=1.5)
    assert Melody(melody._midi_data).anacrusis == 1.5
    assert Melody(melody._midi_data, tempo=90).anacrusis == 1.5


@pytest.mark.parametrize("bad", [-1, float("nan"), float("inf"), "x"])
def test_invalid_anacrusis_is_rejected(bad):
    with pytest.raises(ValueError):
        Melody.from_notes([60], [0], [1], anacrusis=bad)


def test_load_midi_anacrusis():
    import melody_features
    from pathlib import Path

    path = str(Path(melody_features.__file__).parent / "corpora" / "essen_folksong_collection" / "appenzel.mid")
    assert load_midi(path).anacrusis == 0.0
    assert load_midi(path, anacrusis=1).anacrusis == 1.0
    assert import_midi(path, anacrusis=0.5)["anacrusis"] == 0.5
    with pytest.raises(ValueError):
        import_midi(path, anacrusis=-1)
