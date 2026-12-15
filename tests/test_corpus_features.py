"""
Test suite for features.py with corpus functionality.

Tests the corpus-dependent code paths in features.py that aren't covered
by main tests, including corpus feature generation and IDyOM integration.
"""

import pytest
import tempfile
import os
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

from melody_features.features import (
    DEFAULT_MAX_NGRAM_ORDER,
    _fantastic_log_normalized_tf_df,
    _fantastic_min_tie_ranks,
    _fantastic_melody_ngram_counts,
    _fantastic_melody_tf_df,
    get_all_features,
    get_corpus_features,
    mean_log_tfdf,
    norm_log_dist,
    tfdf_kendall,
    tfdf_spearman,
    mean_global_local_weight,
    std_global_local_weight,
    mean_global_weight,
    std_global_weight,
    _setup_corpus_statistics,
    _load_melody_data,
    Config,
    IDyOMConfig,
    FantasticConfig,
)
from melody_features.import_mid import import_midi
from melody_features.ngram_counter import NGramCounter
from melody_features.core.representations import Melody
from tests.helpers.midi import create_test_midi_file
from melody_features.corpus import corpus_stats_from_counts
from melody_features.melody_tokenizer import FANTASTIC_TOKENIZER_VERSION


def stats_with_dfs(dfs, n_documents):
    """Corpus statistics in which each n-gram occurs once in `dfs[ngram]` documents."""
    documents = [{} for _ in range(n_documents)]
    for ngram, df in dfs.items():
        for document in documents[:df]:
            document[ngram] = 1
    return corpus_stats_from_counts(documents, n_range=(1, 5))



def create_test_corpus(temp_dir, num_melodies=3):
    """Create a small test corpus with MIDI files."""
    melodies_data = [
        ([60, 62, 64, 65], [0.0, 0.5, 1.0, 1.5], [0.4, 0.9, 1.4, 1.9]),
        ([67, 69, 71, 72], [0.0, 0.5, 1.0, 1.5], [0.4, 0.9, 1.4, 1.9]),
        ([60, 64, 67, 60], [0.0, 0.5, 1.0, 1.5], [0.4, 0.9, 1.4, 1.9]),
    ]

    corpus_dir = os.path.join(temp_dir, "test_corpus")
    os.makedirs(corpus_dir)

    created_files = []
    for i in range(min(num_melodies, len(melodies_data))):
        pitches, starts, ends = melodies_data[i]
        midi_path = os.path.join(corpus_dir, f"melody_{i:03d}.mid")
        create_test_midi_file(pitches, starts, ends, filepath=midi_path)
        created_files.append(midi_path)

    return corpus_dir, created_files


class TestFantasticCorpusFeatures:
    """FANTASTIC-aligned n-gram order and log TF/DF corpus features."""

    def test_default_max_ngram_order_is_five(self):
        assert DEFAULT_MAX_NGRAM_ORDER == 5

    def test_ngram_counter_includes_max_order(self):
        tokens = ["a", "b", "c", "d", "e"]
        counter = NGramCounter()
        counter.count_ngrams(tokens, max_order=3)
        assert {len(k) for k in counter.ngram_counts} == {1, 2, 3}
        assert any(len(k) == 3 for k in counter.ngram_counts)

    def test_fantastic_melody_ngram_counts_includes_max_order(self):
        tokens = ["a", "b", "c", "d", "e"]
        counts = _fantastic_melody_ngram_counts(tokens, max_ngram_order=3)
        assert {len(k) for k in counts} == {1, 2, 3}

    def test_fantastic_melody_tf_df_includes_max_order(self):
        tokens = ["a", "b", "c", "d", "e"]
        trigram = ("a", "b", "c")
        doc_freqs = {str(trigram): {"count": 2}}
        tf, df = _fantastic_melody_tf_df(tokens, doc_freqs, max_ngram_order=5)
        assert tf.size == 1
        assert df[0] == 2
        counts = _fantastic_melody_ngram_counts(tokens, max_ngram_order=5)
        assert trigram in counts
        assert any(len(k) == 5 for k in counts)

    def test_fantastic_log_normalized_tf_df_matches_r_formula(self):
        tf = np.array([2.0, 1.0])
        df = np.array([4.0, 2.0])
        norm_tf, norm_df = _fantastic_log_normalized_tf_df(tf, df)
        assert np.isclose(norm_tf[0], 1.0)
        assert np.isclose(norm_tf[1], 0.0)
        assert np.isclose(norm_df[0], 2.0 / 3.0)
        assert np.isclose(norm_df[1], 1.0 / 3.0)
        assert np.isclose(np.mean(norm_tf * norm_df), 1.0 / 3.0)
        norm_log_dist = np.sum(np.abs(norm_tf - norm_df)) / len(tf)
        assert np.isclose(norm_log_dist, 1.0 / 3.0)

    def test_mean_log_tfdf_is_mean_of_products_not_dot(self):
        tf = np.array([2.0, 1.0])
        df = np.array([4.0, 2.0])
        norm_tf, norm_df = _fantastic_log_normalized_tf_df(tf, df)
        fantastic = float(np.mean(norm_tf * norm_df))
        dot_wrong = float(np.dot(tf / tf.sum(), df / df.sum()))
        assert np.isclose(fantastic, 1.0 / 3.0)
        assert not np.isclose(dot_wrong, fantastic)

    def test_mean_log_tfdf_and_norm_log_dist_agree_with_get_corpus_features(self):
        melody = Melody(
            import_midi("src/melody_features/corpora/essen_folksong_collection/appenzel.mid")
        )
        corpus_stats = stats_with_dfs({("p1",): 5, ("p2",): 3}, 10)
        phrase_gap = 1.5
        max_order = 2

        batch = get_corpus_features(melody, corpus_stats, phrase_gap, max_order)
        assert batch["mean_log_tfdf"] == mean_log_tfdf(
            melody, corpus_stats, phrase_gap, max_order
        )
        assert batch["norm_log_dist"] == norm_log_dist(
            melody, corpus_stats, phrase_gap, max_order
        )

    def test_all_runtime_corpus_weights_match_batch_output(self):
        melody = Melody(
            import_midi("src/melody_features/corpora/essen_folksong_collection/appenzel.mid")
        )
        corpus_stats = stats_with_dfs(
            {("a",): 3, ("b",): 2, ("a", "b"): 2, ("b", "a"): 1}, 10
        )
        phrase_gap = 1.5
        max_order = 2
        batch = get_corpus_features(melody, corpus_stats, phrase_gap, max_order)
        assert batch["mean_global_local_weight"] == mean_global_local_weight(
            melody, corpus_stats, phrase_gap, max_order
        )
        assert batch["std_global_local_weight"] == std_global_local_weight(
            melody, corpus_stats, phrase_gap, max_order
        )
        assert batch["mean_global_weight"] == mean_global_weight(
            melody, corpus_stats, phrase_gap, max_order
        )
        assert batch["std_global_weight"] == std_global_weight(
            melody, corpus_stats, phrase_gap, max_order
        )

    def test_tfdf_rank_correlations_use_min_tie_policy(self):
        ranks = _fantastic_min_tie_ranks(np.array([10.0, 10.0, 20.0, 30.0]))
        assert np.array_equal(ranks, np.array([1.0, 1.0, 3.0, 4.0]))

    def test_tfdf_correlations_match_batch_output(self):
        melody = Melody(
            import_midi("src/melody_features/corpora/essen_folksong_collection/appenzel.mid")
        )
        corpus_stats = stats_with_dfs({("x",): 4, ("y",): 4, ("z",): 2}, 10)
        phrase_gap = 1.5
        max_order = 2
        batch = get_corpus_features(melody, corpus_stats, phrase_gap, max_order)
        assert batch["tfdf_spearman"] == tfdf_spearman(
            melody, corpus_stats, phrase_gap, max_order
        )
        assert batch["tfdf_kendall"] == tfdf_kendall(
            melody, corpus_stats, phrase_gap, max_order
        )


class TestCorpusFeatures:
    """Test corpus-dependent features in features.py."""

    def test_get_corpus_features(self):
        """Test get_corpus_features function directly."""
        # Create test melody
        pitches = [60, 62, 64, 65, 67]
        starts = [0.0, 0.5, 1.0, 1.5, 2.0]
        ends = [0.4, 0.9, 1.4, 1.9, 2.4]

        with tempfile.NamedTemporaryFile(suffix='.mid', delete=False) as temp_file:
            create_test_midi_file(pitches, starts, ends, filepath=temp_file.name)
            temp_path = temp_file.name

        try:
            melody_data = import_midi(temp_path)
            melody = Melody(melody_data)
            
            # Create mock corpus stats
            corpus_stats = stats_with_dfs(
                {("C",): 10, ("D",): 8, ("C", "D"): 5, ("D", "E"): 3}, 100
            )
            
            features = get_corpus_features(
                melody=melody,
                corpus_stats=corpus_stats,
                phrase_gap=1.5,
                max_ngram_order=5
            )

            assert isinstance(features, dict), "Should return dictionary"
            assert len(features) > 0, "Should have some features"

            expected_features = [
                "mean_log_tfdf",
                "norm_log_dist",
                "mean_global_weight",
                "std_global_weight",
            ]

            for feature in expected_features:
                if feature in features:
                    value = features[feature]
                    assert isinstance(value, (int, float)), f"{feature} should be numeric"
                    assert not (value < 0), f"{feature} should be non-negative"

        finally:
            if os.path.exists(temp_path):
                os.unlink(temp_path)

    def test_setup_corpus_statistics(self):
        """Test _setup_corpus_statistics function."""
        with tempfile.TemporaryDirectory() as temp_dir:
            corpus_dir, _ = create_test_corpus(temp_dir)

            config = Config(
                idyom={
                    "test": IDyOMConfig(
                        target_viewpoints=["cpitch"],
                        source_viewpoints=["cpint"],
                        ppm_order=1,
                        models=":both"
                    )
                },
                fantastic=FantasticConfig(
                    max_ngram_order=5,
                    phrase_gap=1.5,
                ),
                corpus=corpus_dir
            )

            output_file = os.path.join(temp_dir, "test_output.csv")
            corpus_stats = _setup_corpus_statistics(config, output_file)

            assert isinstance(corpus_stats, dict), "Should return corpus stats dict"
            assert "document_frequencies" in corpus_stats, "Should have document frequencies"
            assert "corpus_size" in corpus_stats, "Should have corpus size"
            assert corpus_stats["corpus_size"] == 3, "Should have 3 melodies"

    def test_setup_corpus_statistics_no_corpus(self):
        """Test _setup_corpus_statistics with no corpus."""
        config = Config(
            idyom={
                "test": IDyOMConfig(
                    target_viewpoints=["cpitch"],
                    source_viewpoints=["cpint"],
                    ppm_order=1,
                    models=":both"
                )
            },
            fantastic=FantasticConfig(max_ngram_order=5, phrase_gap=1.5),
            corpus=None
        )

        with tempfile.TemporaryDirectory() as temp_dir:
            output_file = os.path.join(temp_dir, "test_output.csv")
            corpus_stats = _setup_corpus_statistics(config, output_file)

            assert corpus_stats is None, "Should return None when no corpus"


class TestFeaturesWithCorpus:
    """Test features.py with corpus functionality enabled."""

    def test_get_all_features_with_corpus(self):
        """Test get_all_features with corpus statistics."""
        with tempfile.TemporaryDirectory() as temp_dir:

            corpus_dir, _ = create_test_corpus(temp_dir)
            
            test_pitches = [60, 62, 64, 65]
            test_starts = [0.0, 0.5, 1.0, 1.5]
            test_ends = [0.4, 0.9, 1.4, 1.9]

            test_midi = os.path.join(temp_dir, "test_melody.mid")
            create_test_midi_file(test_pitches, test_starts, test_ends, filepath=test_midi)

            config = Config(
                idyom={
                    "test": IDyOMConfig(
                        target_viewpoints=["cpitch"],
                        source_viewpoints=["cpint"],
                        ppm_order=1,
                        models=":stm"
                    )
                },
                fantastic=FantasticConfig(
                    max_ngram_order=5,
                    phrase_gap=1.5,
                    corpus=corpus_dir
                ),
                corpus=corpus_dir
            )

            df = get_all_features(test_midi, config=config, skip_idyom=True)

            assert len(df) == 1, "Should have one row"
            row = df.iloc[0]

            corpus_feature_cols = [col for col in df.columns if col.startswith('corpus.')]
            assert len(corpus_feature_cols) > 0, "Should have corpus features"
            
            # Check some corpus features exist and have valid types
            if 'corpus.mean_log_df' in row.index:
                assert isinstance(row['corpus.mean_log_df'], (int, float)), "Should be numeric"
            
            if 'corpus.mean_global_weight' in row.index:
                assert isinstance(row['corpus.mean_global_weight'], (int, float)), "Should be numeric"
    
    def test_get_all_features_corpus_precedence(self):
        """Test that fantastic.corpus takes precedence over config.corpus."""
        with tempfile.TemporaryDirectory() as temp_dir:
            corpus1_dir, _ = create_test_corpus(os.path.join(temp_dir, "corpus1"))
            corpus2_dir, _ = create_test_corpus(os.path.join(temp_dir, "corpus2"))

            test_midi = os.path.join(temp_dir, "test.mid")
            create_test_midi_file([60, 62, 64], [0.0, 0.5, 1.0], [0.4, 0.9, 1.4], filepath=test_midi)

            # Config where fantastic.corpus should take precedence
            config = Config(
                idyom={
                    "test": IDyOMConfig(
                        target_viewpoints=["cpitch"],
                        source_viewpoints=["cpint"],
                        ppm_order=1,
                        models=":stm"
                    )
                },
                fantastic=FantasticConfig(
                    max_ngram_order=3,
                    phrase_gap=1.5,
                    corpus=corpus1_dir  # This should take precedence
                ),
                corpus=corpus2_dir  # override by fantastic
            )

            df = get_all_features(test_midi, config=config, skip_idyom=True)
            # not sure right now what the best way to check which corpus it used here is
            assert len(df) == 1, "Should process successfully"
            corpus_cols = [col for col in df.columns if col.startswith('corpus.')]
            assert len(corpus_cols) > 0, "Should have corpus features"


class TestMelodyDataLoading:
    """Test melody data loading functionality."""

    def test_load_melody_data_single_file(self):
        """Test _load_melody_data with single MIDI file."""
        pitches = [60, 62, 64, 65]
        starts = [0.0, 0.5, 1.0, 1.5]
        ends = [0.4, 0.9, 1.4, 1.9]

        with tempfile.NamedTemporaryFile(suffix='.mid', delete=False) as temp_file:
            create_test_midi_file(pitches, starts, ends, filepath=temp_file.name)
            temp_path = temp_file.name

        try:
            melody_data_list = _load_melody_data(temp_path)

            assert isinstance(melody_data_list, list), "Should return list"
            assert len(melody_data_list) == 1, "Should have one melody"

            melody_data = melody_data_list[0]
            assert isinstance(melody_data, dict), "Melody data should be dict"
            assert "pitches" in melody_data, "Should have pitches"
            assert "starts" in melody_data, "Should have starts"
            assert "ends" in melody_data, "Should have ends"

        finally:
            if os.path.exists(temp_path):
                os.unlink(temp_path)

    def test_load_melody_data_file_list(self):
        """Test _load_melody_data with list of MIDI files."""
        melodies_data = [
            ([60, 62, 64], [0.0, 0.5, 1.0], [0.4, 0.9, 1.4]),
            ([67, 69, 71], [0.0, 0.5, 1.0], [0.4, 0.9, 1.4])
        ]
    
        temp_files = []
        try:
            for i, (pitches, starts, ends) in enumerate(melodies_data):
                temp_file = tempfile.NamedTemporaryFile(suffix=f'_test_{i}.mid', delete=False)
                create_test_midi_file(pitches, starts, ends, filepath=temp_file.name)
                temp_files.append(temp_file.name)

            # Load with from a list of file names
            melody_data_list = _load_melody_data(temp_files)

            assert len(melody_data_list) == 2, "Should load 2 melodies"

            for melody_data in melody_data_list:
                assert isinstance(melody_data, dict), "Each should be dict"
                assert len(melody_data["pitches"]) == 3, "Each should have 3 notes"

        finally:
            for temp_file in temp_files:
                if os.path.exists(temp_file):
                    os.unlink(temp_file)

    def test_load_melody_data_directory(self):
        """Test _load_melody_data with directory path."""
        with tempfile.TemporaryDirectory() as temp_dir:
            melodies_data = [
                ([60, 62, 64], [0.0, 0.5, 1.0], [0.4, 0.9, 1.4]),
                ([67, 69, 71], [0.0, 0.5, 1.0], [0.4, 0.9, 1.4])
            ]
            
            for i, (pitches, starts, ends) in enumerate(melodies_data):
                midi_path = os.path.join(temp_dir, f"song_{i}.mid")
                create_test_midi_file(pitches, starts, ends, filepath=midi_path)
            
            # Load from directory
            melody_data_list = _load_melody_data(temp_dir)
            
            assert len(melody_data_list) == 2, "Should find 2 melodies in directory"
            
            for melody_data in melody_data_list:
                assert isinstance(melody_data, dict), "Each should be dict"
                assert "ID" in melody_data, "Should have ID"
                assert "melody_num" in melody_data, "Should have melody_num"

    def test_load_melody_data_melody_list(self):
        """Test _load_melody_data with a list of Melody objects."""
        melodies = [
            Melody.from_notes([60, 62, 64], [0.0, 0.5, 1.0], [0.4, 0.9, 1.4], melody_id="a"),
            Melody.from_notes([67, 69, 71], [0.0, 0.5, 1.0], [0.4, 0.9, 1.4], melody_id="b"),
        ]

        melody_data_list = _load_melody_data(melodies)

        assert len(melody_data_list) == 2
        assert melody_data_list[0]["ID"] == "a"
        assert melody_data_list[1]["ID"] == "b"
        assert melody_data_list[0]["melody_num"] == 1
        assert melody_data_list[1]["melody_num"] == 2

    def test_load_melody_data_rejects_mixed_input_list(self):
        with tempfile.NamedTemporaryFile(suffix=".mid", delete=False) as temp_file:
            create_test_midi_file([60], [0.0], [0.5], filepath=temp_file.name)
            temp_path = temp_file.name

        try:
            with pytest.raises(ValueError, match="not a mix"):
                _load_melody_data([Melody.from_notes([60], [0.0], [0.5]), temp_path])
        finally:
            if os.path.exists(temp_path):
                os.unlink(temp_path)

    def test_get_all_features_from_melody_list(self):
        """Test get_all_features with in-memory Melody objects."""
        melodies = [
            Melody.from_notes([60, 62, 64, 65], [0.0, 0.5, 1.0, 1.5], [0.4, 0.9, 1.4, 1.9]),
            Melody.from_notes([67, 69, 71, 72], [0.0, 0.5, 1.0, 1.5], [0.4, 0.9, 1.4, 1.9]),
        ]
        config = Config(
            idyom={
                "test": IDyOMConfig(
                    target_viewpoints=["cpitch"],
                    source_viewpoints=["cpint"],
                    ppm_order=1,
                    models=":stm",
                )
            },
            fantastic=FantasticConfig(max_ngram_order=2, phrase_gap=1.5),
        )

        df = get_all_features(melodies, config=config, skip_idyom=True)

        assert len(df) == 2
        assert "melody_num" in df.columns
        assert "melody_id" in df.columns


class TestCorpusStatisticsIntegration:
    """Test integration of corpus statistics with feature extraction."""
    
    def test_corpus_statistics_caching(self):
        """Test that corpus statistics are cached and reused."""
        with tempfile.TemporaryDirectory() as temp_dir:
            corpus_dir, _ = create_test_corpus(temp_dir)

            config = Config(
                idyom={
                    "test": IDyOMConfig(
                        target_viewpoints=["cpitch"],
                        source_viewpoints=["cpint"],
                        ppm_order=1,
                        models=":both"
                    )
                },
                fantastic=FantasticConfig(
                    max_ngram_order=5,
                    phrase_gap=1.5,
                    corpus=corpus_dir
                ),
                corpus=corpus_dir
            )

            output_file1 = os.path.join(temp_dir, "output1.csv")
            # Pre-fix counts have incompatible token identities and boundaries.
            legacy = Path(temp_dir) / "test_corpus_corpus_stats_pg1p5_n5.json"
            legacy.write_text('{"document_frequencies": {}, "legacy": true}')
            stats1 = _setup_corpus_statistics(config, output_file1)
            assert stats1["tokenizer_version"] == FANTASTIC_TOKENIZER_VERSION
            assert "legacy" not in stats1
            # checking whether we correctly check for corpus stats and generate
            # only if not found
            corpus_name = Path(corpus_dir).name
            created = list(Path(output_file1).parent.glob(
                f"{corpus_name}_*_corpus_stats_f2_v{FANTASTIC_TOKENIZER_VERSION}_pg1p5_n5.json"
            ))
            assert len(created) == 1, "Corpus stats file should be created"

            output_file2 = os.path.join(temp_dir, "output2.csv")
            stats2 = _setup_corpus_statistics(config, output_file2)

            assert stats1 == stats2, "Should reuse cached corpus statistics"

    def test_corpus_statistics_cache_key_includes_phrase_gap_and_max_order(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            corpus_dir, _ = create_test_corpus(temp_dir)
            output_file = os.path.join(temp_dir, "output.csv")

            config_a = Config(
                idyom={"test": IDyOMConfig(target_viewpoints=["cpitch"], source_viewpoints=["cpint"], ppm_order=1, models=":both")},
                fantastic=FantasticConfig(max_ngram_order=5, phrase_gap=1.5, corpus=corpus_dir),
                corpus=corpus_dir,
            )
            config_b = Config(
                idyom={"test": IDyOMConfig(target_viewpoints=["cpitch"], source_viewpoints=["cpint"], ppm_order=1, models=":both")},
                fantastic=FantasticConfig(max_ngram_order=4, phrase_gap=2.0, corpus=corpus_dir),
                corpus=corpus_dir,
            )

            _setup_corpus_statistics(config_a, output_file)
            _setup_corpus_statistics(config_b, output_file)

            corpus_name = Path(corpus_dir).name
            parent = Path(output_file).parent
            v = FANTASTIC_TOKENIZER_VERSION
            assert list(parent.glob(f"{corpus_name}_*_corpus_stats_f2_v{v}_pg1p5_n5.json"))
            assert list(parent.glob(f"{corpus_name}_*_corpus_stats_f2_v{v}_pg2p0_n4.json"))

    def test_features_with_empty_corpus_stats(self):
        """Test feature extraction when corpus has no valid melodies."""
        with tempfile.TemporaryDirectory() as temp_dir:
            corpus_dir = os.path.join(temp_dir, "empty_corpus")
            os.makedirs(corpus_dir)

            test_midi = os.path.join(temp_dir, "test.mid")
            create_test_midi_file([60, 62, 64], [0.0, 0.5, 1.0], [0.4, 0.9, 1.4], filepath=test_midi)

            config = Config(
                idyom={
                    "test": IDyOMConfig(
                        target_viewpoints=["cpitch"],
                        source_viewpoints=["cpint"],
                        ppm_order=1,
                        models=":both"
                    )
                },
                fantastic=FantasticConfig(
                    max_ngram_order=5,
                    phrase_gap=1.5,
                    corpus=corpus_dir
                ),
                corpus=corpus_dir
            )

            with pytest.raises(FileNotFoundError, match="No MIDI files found"):
                get_all_features(test_midi, config=config, skip_idyom=True)


class TestCorpusErrorHandling:
    """Test error handling in corpus-related functionality."""

    def test_setup_corpus_statistics_invalid_path(self):
        """Test corpus statistics setup with invalid corpus path."""
        config = Config(
            idyom={
                "test": IDyOMConfig(
                    target_viewpoints=["cpitch"],
                    source_viewpoints=["cpint"],
                    ppm_order=1,
                    models=":both"
                )
            },
            fantastic=FantasticConfig(
                max_ngram_order=5,
                phrase_gap=1.5,
                corpus=None
            ),
            corpus=None
        )

        with tempfile.TemporaryDirectory() as temp_dir:
            output_file = os.path.join(temp_dir, "output.csv")

            # Manually set invalid corpus after config creation to bypass validation
            config.fantastic.corpus = "/nonexistent/path"
            config.corpus = "/nonexistent/path"

            with pytest.raises(FileNotFoundError, match="Corpus path is not a valid directory"):
                _setup_corpus_statistics(config, output_file)

    def test_get_all_features_no_valid_melodies(self):
        """Test get_all_features when no valid melodies are found."""
        with tempfile.TemporaryDirectory() as temp_dir:
            text_file = os.path.join(temp_dir, "not_midi.txt")
            Path(text_file).write_text("This is not a MIDI file", encoding="utf-8")

            config = Config(
                idyom={
                    "test": IDyOMConfig(
                        target_viewpoints=["cpitch"],
                        source_viewpoints=["cpint"],
                        ppm_order=1,
                        models=":stm"
                    )
                },
                fantastic=FantasticConfig(max_ngram_order=3, phrase_gap=1.5),
                corpus=None
            )

            with pytest.raises(FileNotFoundError, match="No MIDI files found"):
                get_all_features(temp_dir, config=config, skip_idyom=True)


class TestIDyOMIntegrationPaths:
    """Test IDyOM integration code paths in features.py."""

    def test_get_all_features_idyom_retry_logic(self):
        """Test IDyOM retry logic for database locking."""
        with tempfile.TemporaryDirectory() as temp_dir:
            test_midi = os.path.join(temp_dir, "test.mid")
            create_test_midi_file([60, 62, 64], [0.0, 0.5, 1.0], [0.4, 0.9, 1.4], filepath=test_midi)

            config = Config(
                idyom={
                    "test": IDyOMConfig(
                        target_viewpoints=["cpitch"],
                        source_viewpoints=["cpint"],
                        ppm_order=1,
                        models=":both"
                    )
                },
                fantastic=FantasticConfig(max_ngram_order=3, phrase_gap=1.5),
                corpus=None
            )
            
            # Mock IDyOM to simulate database locking
            def mock_run_idyom_analysis(*args, **kwargs):
                raise Exception("database is locked")

            with patch('melody_features.features._run_idyom_analysis', side_effect=mock_run_idyom_analysis):
                df = get_all_features(test_midi, config=config, skip_idyom=False)

                assert len(df) == 1, "Should still process melody"

                # Should have IDyOM fail flag (val = -1)
                row = df.iloc[0]
                idyom_cols = [col for col in df.columns if col.startswith('idyom_features.')]
                if idyom_cols:
                    assert 'idyom_features.mean_information_content' in df.columns, "Should have failed IDyOM feature value"
                    assert row['idyom_features.mean_information_content'] == -1, "Should have failed value"

if __name__ == "__main__":
    pytest.main([__file__, "-v"])


def test_fantastic_melody_ngram_counts_stay_within_phrases():
    phrases = [["a", "b"], ["c", "d"]]
    counts = _fantastic_melody_ngram_counts(phrases, max_ngram_order=3)
    assert ("b", "c") not in counts
    assert counts[("a", "b")] == 1 and counts[("c", "d")] == 1
    assert not any(len(k) == 3 for k in counts)


def test_fantastic_tonality_without_weights_has_no_mode():
    from melody_features.algorithms.fantastic import _tonality

    result = _tonality(np.array([60, 72, 60]), np.array([0, 0, 0]))
    assert result["mode"] is None
    assert np.isnan(result["tonalness"])
