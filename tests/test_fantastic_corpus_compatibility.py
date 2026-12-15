"""Prevent old integer token codes from being matched to the new vocabulary."""

import math
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from melody_features.core.representations import Melody
from melody_features.corpus import (
    CORPUS_STATS_FORMAT_VERSION,
    corpus_stats_from_counts,
    load_corpus_stats,
    save_corpus_stats,
)
from melody_features.features import get_fantastic_features
from melody_features.feature_definitions.corpus import (
    InverseEntropyWeighting,
    _setup_corpus_statistics,
    get_corpus_features,
    get_ngram_document_frequency,
    max_log_df,
)
from melody_features.melody_tokenizer import FANTASTIC_TOKENIZER_VERSION, MType


def second_corpus():
    # Eight documents, each holding the two ascending-second m-types of
    # `melody()` and their bigram once.
    up = (MType(1, 2),)
    return corpus_stats_from_counts([{up: 2, up + up: 1}] * 8, n_range=(1, 5))


def melody(pitches=(60, 62, 64)):
    return Melody.from_notes(list(pitches), [0, .5, 1], [.4, .9, 1.5], tempo=120)


@pytest.mark.parametrize("version", [None, 1, 999])
@pytest.mark.parametrize("consumer", [get_corpus_features, max_log_df, get_fantastic_features])
def test_legacy_or_unknown_versions_fail_at_public_feature_entry_points(version, consumer):
    stats = second_corpus()
    if version is None:
        stats.pop("tokenizer_version")
    else:
        stats["tokenizer_version"] = version
    with pytest.raises(ValueError, match="Regenerate with make_corpus_stats"):
        consumer(melody((60, 64, 68)), corpus_stats=stats, phrase_gap=1.5, max_ngram_order=2)


@pytest.mark.parametrize("key,value", [
    ("phrase_gap", None), ("phrase_gap", 2.0), ("phrase_gap", float("nan")),
    ("n_range", None), ("n_range", [1, 1]), ("n_range", [2, 5]),
    ("parity", None), ("parity", True), ("format_version", 1),
])
def test_missing_or_incompatible_settings_are_rejected(key, value):
    stats = second_corpus()
    if value is None:
        stats.pop(key)
    else:
        stats[key] = value
    with pytest.raises(ValueError, match=key):
        get_corpus_features(melody(), stats, 1.5, 2)


def test_compatible_roundtrip_and_larger_ngram_range_are_accepted(tmp_path):
    path = str(tmp_path / "current")
    save_corpus_stats(second_corpus(), path)
    stats = load_corpus_stats(path)
    assert stats["n_range"] == [1, 5]
    assert get_corpus_features(melody(), stats, 1.5, 2)["max_log_df"] == 3
    assert max_log_df(melody(), stats, 1.5, 2) == 3
    # No m-type in the corpus: 0.0 by default, NaN when asked for (#39).
    assert get_corpus_features(melody((60, 64, 68)), stats, 1.5, 2)["max_log_df"] == 0
    assert math.isnan(get_corpus_features(
        melody((60, 64, 68)), stats, 1.5, 2, nan_for_undefined=True)["max_log_df"])
    assert get_ngram_document_frequency((MType(1, 2),), stats) == 8
    assert len(InverseEntropyWeighting({(MType(1, 2),): 1}, stats).combined_weights) == 1


def test_legacy_json_is_inspectable_but_cannot_be_used(tmp_path):
    stats = second_corpus()
    stats.pop("tokenizer_version")
    path = str(tmp_path / "legacy")
    save_corpus_stats(stats, path)
    loaded = load_corpus_stats(path)
    assert loaded["document_frequencies"] == stats["document_frequencies"]
    with pytest.raises(ValueError, match="tokenizer_version"):
        get_corpus_features(melody(), loaded, 1.5, 2)
    with pytest.raises(ValueError, match="tokenizer_version"):
        get_ngram_document_frequency((MType(1, 2),), loaded)
    with pytest.raises(ValueError, match="tokenizer_version"):
        InverseEntropyWeighting({(MType(1, 2),): 1}, loaded)


def test_stale_cache_is_regenerated_not_reused(tmp_path):
    from melody_features.feature_definitions import corpus as corpus_module

    corpus_dir = tmp_path / "corpus"
    corpus_dir.mkdir()
    config = SimpleNamespace(corpus=None, fantastic=SimpleNamespace(
        corpus=corpus_dir, phrase_gap=1.5, max_ngram_order=2,
    ))
    calls = []

    def generate(directory, output, **kwargs):
        calls.append(directory)
        stats = second_corpus()
        stats["source"] = {"path": str(directory), "fingerprint": "current"}
        save_corpus_stats(stats, output)

    output = str(tmp_path / "features.csv")
    with patch.object(corpus_module, "make_corpus_stats", side_effect=generate), \
            patch.object(corpus_module, "corpus_fingerprint", return_value="current"):
        corpus_module._setup_corpus_statistics(config, output)
        corpus_module._setup_corpus_statistics(config, output)
        assert len(calls) == 1  # reused while the corpus is unchanged
    with patch.object(corpus_module, "make_corpus_stats", side_effect=generate), \
            patch.object(corpus_module, "corpus_fingerprint", return_value="edited"):
        corpus_module._setup_corpus_statistics(config, output)
    assert len(calls) == 2  # an edited corpus is analysed again


def test_old_cache_files_are_not_read(tmp_path):
    corpus_dir = tmp_path / "corpus"
    corpus_dir.mkdir()
    config = SimpleNamespace(corpus=None, fantastic=SimpleNamespace(
        corpus=corpus_dir, phrase_gap=1.5, max_ngram_order=2,
    ))
    # A file under the 1.3.x cache name is ignored; the new name includes the
    # corpus path, the format and tokenizer versions and every setting.
    stats = second_corpus()
    stats["format_version"] = 1
    save_corpus_stats(stats, str(tmp_path / "corpus_corpus_stats_v2_pg1p5_n2.json"))
    with patch("melody_features.feature_definitions.corpus.make_corpus_stats") as make:
        make.side_effect = lambda d, out, **kw: save_corpus_stats(second_corpus(), out)
        result = _setup_corpus_statistics(config, str(tmp_path / "features.csv"))
    assert make.called
    assert result["format_version"] == CORPUS_STATS_FORMAT_VERSION
