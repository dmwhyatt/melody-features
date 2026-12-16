"""The conventions recorded in the feature metadata (P9: #38, #39, #42).

- ``sd_convention`` (#38, D11): every standard-deviation feature is listed,
  and the listed convention is the one the code uses.
- ``same_quantity_as`` (#39): pairs are symmetric and name real columns.
- ``fidelity`` (#42): the packaged table equals what the reference tests
  check, so it cannot drift from them.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pytest

import melody_features
from melody_features import features as F
from melody_features.core.representations import Melody
from melody_features.corpus import compute_corpus_ngrams
from melody_features.feature_conventions import (
    FIDELITY,
    POPULATION,
    SAME_QUANTITY_AS,
    SAMPLE,
    SD_CONVENTIONS,
    UNVALIDATED,
)
from melody_features.feature_definitions.contour import (
    get_interpolation_contour_features,
    get_step_contour_features,
)
from melody_features.feature_definitions.corpus import get_corpus_features
from melody_features.feature_definitions.pitch_interval import interval_direction
from melody_features.feature_metadata import get_feature_metadata
from melody_features.io.midi import load_midi
from tests.helpers.fidelity import expected_fidelity

ESSEN = Path(melody_features.__file__).parent / "corpora" / "essen_folksong_collection"
SD_NAME = re.compile(r"std|standard_deviation|variability")

# Columns whose SD is computed without np.std, checked by recomputing below.
COMPUTED_BY_HAND = {
    "pitch_interval.interval_direction_std",
    "timing.tempo_variability",
    "contour.interpolation_contour_gradient_std",
}


@pytest.fixture(scope="module")
def metadata():
    return get_feature_metadata()


@pytest.fixture(scope="module")
def melody():
    return load_midi(str(ESSEN / "appenzel.mid"))


@pytest.fixture
def ddofs(monkeypatch):
    """Record the ddof of every np.std call."""
    seen: list[int] = []
    std = np.std

    def spy(*args, **kwargs):
        seen.append(kwargs.get("ddof", 0))
        return std(*args, **kwargs)

    monkeypatch.setattr(np, "std", spy)
    return seen


# --- sd_convention -----------------------------------------------------------


def test_metadata_has_the_new_columns(metadata):
    for column in ("sd_convention", "same_quantity_as", "fidelity", "fidelity_reference"):
        assert column in metadata.columns


def test_every_standard_deviation_feature_has_a_convention(metadata):
    names = set(metadata["feature_name"])
    sd_like = {n for n in names if SD_NAME.search(n)}
    assert sd_like <= set(SD_CONVENTIONS), sorted(sd_like - set(SD_CONVENTIONS))
    assert set(SD_CONVENTIONS) <= names
    assert set(SD_CONVENTIONS.values()) <= {SAMPLE, POPULATION}
    row = metadata.set_index("feature_name")
    for name, convention in SD_CONVENTIONS.items():
        assert row.loc[name, "sd_convention"] == convention
    others = metadata[~metadata["feature_name"].isin(SD_CONVENTIONS)]
    assert (others["sd_convention"] == "").all()


@pytest.mark.parametrize(
    "column",
    sorted(
        name
        for name in SD_CONVENTIONS
        if name not in COMPUTED_BY_HAND
        and not name.startswith(("corpus.", "contour."))
    ),
)
def test_sd_convention_matches_the_code(column, melody, ddofs):
    """The last np.std call made by the feature is its summary SD."""
    feature = getattr(F, column.split(".", 1)[1])
    F._invoke_feature(feature, melody)
    assert ddofs, f"{column} made no np.std call"
    expected = 1 if SD_CONVENTIONS[column] == SAMPLE else 0
    assert ddofs[-1] == expected


def test_contour_sd_conventions_match_the_code(ddofs):
    # A melody of its own, so no cached contour from another test is reused.
    melody = Melody.from_notes(
        [60, 62, 64, 65, 67, 64, 62, 72, 60],
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 3.5, 4.0, 5.0],
        [0.5, 1.0, 1.5, 2.0, 3.0, 3.5, 4.0, 5.0, 6.0],
        tempo=97,
    )
    get_step_contour_features(melody.pitches, melody.starts, melody.ends, melody.tempo)
    assert ddofs == [1]
    assert SD_CONVENTIONS["contour.step_contour_global_variation"] == SAMPLE


def test_interpolation_gradient_sd_is_duration_weighted_population():
    # Gradients +4, -4, +4, -4, each lasting one second: the population SD is
    # 4 (the sample SD would be 4.62).
    _, _, gradient_std, _, _ = get_interpolation_contour_features(
        [60, 64, 60, 64, 60], [0.0, 1.0, 2.0, 3.0, 4.0]
    )
    assert gradient_std == pytest.approx(4.0)
    assert SD_CONVENTIONS["contour.interpolation_contour_gradient_std"] == POPULATION


def test_corpus_sd_conventions_match_the_code(melody, ddofs):
    corpus = [load_midi(str(ESSEN / name)) for name in ("arabic01.mid", "ashsham1.mid", "belgium1.mid")]
    stats = compute_corpus_ngrams(corpus + [melody], n_range=(1, 3), njobs=1)
    ddofs.clear()
    features = get_corpus_features(melody, stats, phrase_gap=1.5, max_ngram_order=3)
    assert features["std_global_weight"] > 0
    assert ddofs and set(ddofs) == {1}
    assert SD_CONVENTIONS["corpus.std_global_weight"] == SAMPLE
    assert SD_CONVENTIONS["corpus.std_global_local_weight"] == SAMPLE


def test_hand_computed_population_sds(melody):
    directions = interval_direction(melody.pitches)
    assert F.interval_direction_std(melody.pitches) == pytest.approx(np.std(directions, ddof=0))
    assert SD_CONVENTIONS["pitch_interval.interval_direction_std"] == POPULATION

    # 60 BPM for two seconds, then 120 BPM for one: weights 2/3 and 1/3, so
    # the population SD is 60 * sqrt(2/9) (the sample SD would be larger).
    notes = Melody.from_notes(
        [60, 62, 64, 65], [0.0, 1.0, 2.0, 2.5], [1.0, 2.0, 2.5, 3.0],
        tempo=60, tempo_changes=[(0.0, 60.0), (2.0, 120.0)],
    )
    assert F.tempo_variability(notes) == pytest.approx(60 * np.sqrt(2 / 9))
    assert SD_CONVENTIONS["timing.tempo_variability"] == POPULATION


# --- same_quantity_as ----------------------------------------------------------


def test_same_quantity_pairs_are_symmetric_real_columns(metadata):
    names = set(metadata["feature_name"])
    for a, b in SAME_QUANTITY_AS.items():
        assert a in names and b in names
        assert SAME_QUANTITY_AS[b] == a
        assert a != b
    row = metadata.set_index("feature_name")
    for name, other in SAME_QUANTITY_AS.items():
        assert row.loc[name, "same_quantity_as"] == other


# --- fidelity --------------------------------------------------------------------


def test_fidelity_table_matches_the_reference_tests():
    assert FIDELITY == expected_fidelity(), (
        "melody_features.feature_conventions.FIDELITY is out of date: "
        "run `python -m tests.helpers.fidelity` and paste its output"
    )


def test_fidelity_column(metadata):
    row = metadata.set_index("feature_name")
    assert set(metadata["fidelity"]) <= {"matches reference", "known deviation", UNVALIDATED}
    for name, (status, reference) in FIDELITY.items():
        assert row.loc[name, "fidelity"] == status
        assert row.loc[name, "fidelity_reference"] == reference
    unlisted = metadata[~metadata["feature_name"].isin(FIDELITY) & (metadata["family"] != "idyom")]
    assert (unlisted["fidelity"] == UNVALIDATED).all()
    assert (unlisted["fidelity_reference"] == "").all()


def test_known_deviations_include_the_documented_ones():
    for name in (
        "expectation.narmour_proximity",  # mean over triples (D13)
        "timing.note_density_variability",  # differs from jSymbolic on every file
        "pitch_interval.ivdirdist1",  # keeps negative biases (#20)
    ):
        assert FIDELITY[name][0] == "known deviation"
