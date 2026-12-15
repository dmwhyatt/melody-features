"""
Test suite for melsim_wrapper functionality.

Tests the melody similarity calculation wrapper that interfaces with the R melsim package.
"""
# I wrote this for AMADS a while back, so have brought these tests over from there.
# they're slightly different to the AMADS tests but the functionality is roughly the same.

import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from unittest.mock import patch, MagicMock
import pytest
import numpy as np

from melody_features.melsim_wrapper import melsim as melsim_module
from melody_features.melsim_wrapper.melsim import (
    MelsimError,
    _compute_batch_similarities,
    _convert_strings_to_tuples,
    check_python_package_installed,
    check_r_packages_installed,
    get_similarity,
    get_similarity_from_midi,
    install_r_package,
    load_midi_file,
    _compute_similarity,
    _batch_compute_similarities,
)
from tests.helpers.midi import create_test_midi_file


class TestMelsimDependencies:
    """Test dependency checking and installation."""

    @patch('subprocess.run')
    def test_check_r_packages_installed_all_present(self, mock_subprocess):
        """Test R package checking when all packages are installed."""
        # Mock R script returning empty (no missing packages)
        mock_subprocess.return_value = MagicMock(returncode=0, stdout='')
        check_r_packages_installed(install_missing=False)

        mock_subprocess.assert_called_once()
        args = mock_subprocess.call_args[0][0]
        assert args[0] == "Rscript"
        assert args[3:] == melsim_module.r_cran_packages + melsim_module.r_github_packages

    @patch('subprocess.run')
    def test_check_r_packages_installed_missing_packages(self, mock_subprocess):
        """Test R package checking when packages are missing."""
        mock_subprocess.return_value = MagicMock(returncode=0, stdout='melsim\ntibble\n')

        with pytest.raises(ImportError, match="Packages.*are required but not installed"):
            check_r_packages_installed(install_missing=False)
    
    def test_check_python_package_installed_valid(self):
        """Test Python package checking with valid package."""
        check_python_package_installed("os")
        check_python_package_installed("sys")

    def test_check_python_package_installed_invalid(self):
        """Test Python package checking with invalid package."""
        with pytest.raises(ImportError, match="Package 'nonexistent_package' is required"):
            check_python_package_installed("nonexistent_package")

    @patch('subprocess.run')
    def test_install_r_package_cran(self, mock_subprocess):
        """Test CRAN package installation."""
        mock_subprocess.return_value = MagicMock(returncode=0)

        install_r_package("tibble")

        mock_subprocess.assert_called_once()
        args = mock_subprocess.call_args[0][0]
        assert args[0] == "Rscript"
        assert "install.packages" in args[2]
        # The package name is an argument, not part of the R source.
        assert args[3:] == ["tibble"]
        assert "tibble" not in args[2]

    @patch('subprocess.run')
    def test_install_r_package_github(self, mock_subprocess):
        """Test GitHub package installation."""
        mock_subprocess.return_value = MagicMock(returncode=0)

        install_r_package("melsim")

        mock_subprocess.assert_called_once()
        args = mock_subprocess.call_args[0][0]
        assert args[0] == "Rscript"
        assert "install_github" in args[2]
        assert args[3:] == ["sebsilas/melsim"]

    def test_install_r_package_invalid(self):
        """Test installation of unknown package."""
        with pytest.raises(ValueError, match="Unknown package type"):
            install_r_package("unknown_package")


class TestMidiFileLoading:
    """Test MIDI file loading functionality."""

    def test_load_midi_file_valid(self):
        """Test loading a valid MIDI file."""
        pitches = [60, 62, 64, 65]
        starts = [0.0, 0.5, 1.0, 1.5]
        ends = [0.4, 0.9, 1.4, 1.9]

        with tempfile.NamedTemporaryFile(suffix='.mid', delete=False) as temp_file:
            create_test_midi_file(pitches, starts, ends, filepath=temp_file.name)
            temp_path = temp_file.name

        try:
            loaded_pitches, loaded_starts, loaded_ends = load_midi_file(temp_path)

            assert loaded_pitches == pitches, "Should preserve pitches"
            assert len(loaded_starts) == 4, "Should have 4 start times"
            assert len(loaded_ends) == 4, "Should have 4 end times"
            assert all(isinstance(p, int) for p in loaded_pitches), "Pitches should be integers"
            assert all(isinstance(s, float) for s in loaded_starts), "Starts should be floats"
            assert all(isinstance(e, float) for e in loaded_ends), "Ends should be floats"

        finally:
            if os.path.exists(temp_path):
                os.unlink(temp_path)

    def test_load_midi_file_invalid(self):
        """Test loading an invalid MIDI file."""
        with tempfile.NamedTemporaryFile(suffix='.mid', delete=False) as temp_file:
            temp_file.write(b"not a midi file")
            temp_path = temp_file.name

        try:
            with pytest.raises(ValueError, match="Could not import MIDI file"):
                load_midi_file(temp_path)

        finally:
            if os.path.exists(temp_path):
                os.unlink(temp_path)


def _fake_r(entries=None, *, raw=None, record=None):
    """A stand-in for ``subprocess.run`` that plays melsim_batch.R.

    It reads the request the wrapper wrote, records it, and writes
    ``entries`` (or a score of 0.5 per comparison) as the response.
    ``raw`` writes that exact text instead.
    """
    def run(argv, **kwargs):
        assert argv[:2] == ["Rscript", "--vanilla"]
        script, request_path, response_path = argv[2:]
        assert Path(script) == melsim_module._BATCH_SCRIPT
        request = json.loads(Path(request_path).read_text(encoding="utf-8"))
        if record is not None:
            record.append({"argv": argv, "request": request})
        if raw is not None:
            Path(response_path).write_text(raw, encoding="utf-8")
        else:
            out = entries if entries is not None else [
                {"status": "ok", "score": 0.5, "error": None} for _ in request["comparisons"]
            ]
            Path(response_path).write_text(json.dumps(out), encoding="utf-8")
        return MagicMock(returncode=0, stdout="", stderr="")
    return run


OK = lambda score: {"status": "ok", "score": score, "error": None}  # noqa: E731
FAILED = {"status": "failed", "score": None, "error": "file not found"}
UNDEFINED = {"status": "undefined", "score": None, "error": "melsim returned NA"}
MELODY_A = ([60, 62, 64, 65], [0.0, 0.5, 1.0, 1.5], [0.4, 0.9, 1.4, 1.9])
MELODY_B = ([60, 62, 64, 67], [0.0, 0.5, 1.0, 1.5], [0.4, 0.9, 1.4, 1.9])


def _arrays(*melodies):
    return [np.array(x) for melody in melodies for x in melody]


class TestRBoundary:
    """What crosses from Python to R, and how the answer is checked (#31, #32)."""

    def test_batch_script_takes_all_data_from_its_arguments(self):
        source = melsim_module._BATCH_SCRIPT.read_text(encoding="utf-8")
        assert "commandArgs(trailingOnly = TRUE)" in source
        # No Python format fields: nothing is substituted into the script.
        assert "{" + "file" not in source and "{method}" not in source

    @pytest.mark.parametrize("name", [
        'quote"name.mid', "back\\slash.mid", "single'quote.mid", "with space.mid",
        "ünïcödé.mid", "new\nline.mid", "dollar$(x).mid", "brace{0}.mid",
    ])
    def test_file_names_travel_as_data(self, tmp_path, name):
        a, b = tmp_path / "a.mid", tmp_path / name
        for path in (a, b):
            create_test_midi_file(*MELODY_A, filepath=str(path))
        record = []
        with patch("subprocess.run", side_effect=_fake_r(record=record)):
            result = _compute_batch_similarities([(a, b, "Jaccard", "pitch")])
        assert result == {("a.mid", name, "Jaccard", "pitch"): 0.5}
        [call] = record
        assert [m["path"] for m in call["request"]["melodies"]] == [
            str(a.resolve()), str(b.resolve())
        ]
        # Only the script and the two JSON files are passed to R.
        assert len(call["argv"]) == 5

    def test_method_and_transformation_travel_as_data(self, tmp_path):
        record = []
        with patch("subprocess.run", side_effect=_fake_r(record=record)):
            get_similarity(*_arrays(MELODY_A, MELODY_B), 'Jac"card', "pi\\tch")
        [comparison] = record[0]["request"]["comparisons"]
        assert comparison == {"i1": 0, "i2": 1, "method": 'Jac"card', "transformation": "pi\\tch"}

    def test_note_data_travels_as_data(self):
        record = []
        with patch("subprocess.run", side_effect=_fake_r(record=record)):
            assert get_similarity(*_arrays(MELODY_A, MELODY_B), "Jaccard") == 0.5
        first = record[0]["request"]["melodies"][0]
        assert first["pitch"] == [60, 62, 64, 65]
        assert first["onset"] == [0.0, 0.5, 1.0, 1.5]
        assert first["duration"] == pytest.approx([0.4] * 4)

    @pytest.mark.parametrize("bad", [
        dict(melody1_pitches=np.array([60, 62])),
        dict(melody1_starts=np.array([0.0, np.nan, 1.0, 1.5])),
        dict(melody1_ends=np.array([0.4, 0.9, np.inf, 1.9])),
    ])
    def test_note_data_is_validated_before_r_runs(self, bad):
        kwargs = dict(zip(
            ["melody1_pitches", "melody1_starts", "melody1_ends",
             "melody2_pitches", "melody2_starts", "melody2_ends"],
            _arrays(MELODY_A, MELODY_B),
        ))
        kwargs.update(bad)
        with patch("subprocess.run") as run, pytest.raises(ValueError):
            get_similarity(method="Jaccard", **kwargs)
        run.assert_not_called()

    @pytest.mark.parametrize("position", [0, 1, 2])
    def test_failed_slot_keeps_the_others_aligned(self, tmp_path, position):
        files = [tmp_path / f"m{i}.mid" for i in range(4)]
        for path in files:
            create_test_midi_file(*MELODY_A, filepath=str(path))
        comparisons = [(files[0], files[i + 1], "Jaccard", "pitch") for i in range(3)]
        entries = [OK(0.1), OK(0.2), OK(0.3)]
        entries[position] = FAILED
        with patch("subprocess.run", side_effect=_fake_r(entries)):
            result = _compute_batch_similarities(comparisons)
        expected = {
            ("m0.mid", f"m{i + 1}.mid", "Jaccard", "pitch"): (i + 1) / 10
            for i in range(3) if i != position
        }
        assert result == expected

    def test_undefined_scores_are_left_out_of_a_batch(self, tmp_path, caplog):
        a, b = tmp_path / "a.mid", tmp_path / "b.mid"
        for path in (a, b):
            create_test_midi_file(*MELODY_A, filepath=str(path))
        with patch("subprocess.run", side_effect=_fake_r([UNDEFINED, OK(1.0)])), \
                caplog.at_level("WARNING", logger="melody_features"):
            result = _compute_batch_similarities(
                [(a, b, "correlation", "pitch"), (a, b, "Jaccard", "pitch")]
            )
        assert result == {("a.mid", "b.mid", "Jaccard", "pitch"): 1.0}
        assert "1 of 2 melsim comparisons gave no score" in caplog.text
        assert "melsim returned NA" in caplog.text

    def test_single_undefined_score_is_nan(self):
        with patch("subprocess.run", side_effect=_fake_r([UNDEFINED])):
            assert np.isnan(get_similarity(*_arrays(MELODY_A, MELODY_B), "correlation"))

    def test_single_failure_raises_with_rs_reason(self):
        with patch("subprocess.run", side_effect=_fake_r([FAILED])), \
                pytest.raises(RuntimeError, match="file not found"):
            get_similarity(*_arrays(MELODY_A, MELODY_B), "Jaccard")

    @pytest.mark.parametrize("entry", [
        {"status": "ok", "score": "NA", "error": None},
        {"status": "ok", "score": None, "error": None},
        {"status": "ok", "score": True, "error": None},
        {"status": "ok", "score": float("nan"), "error": None},
        {"status": "ok", "score": float("inf"), "error": None},
        {"status": "failed", "score": 0.3, "error": "x"},
        {"status": "maybe", "score": None, "error": None},
        0.5,
    ])
    def test_invalid_scores_are_rejected(self, entry):
        raw = json.dumps([entry])  # Python's json writes NaN/Infinity literals
        with patch("subprocess.run", side_effect=_fake_r(raw=raw)), \
                pytest.raises(MelsimError):
            get_similarity(*_arrays(MELODY_A, MELODY_B), "Jaccard")

    @pytest.mark.parametrize("raw", ["[]", json.dumps([OK(0.1), OK(0.2)]), "{}"])
    def test_wrong_number_of_results_is_an_error(self, raw):
        with patch("subprocess.run", side_effect=_fake_r(raw=raw)), \
                pytest.raises(MelsimError, match="cannot be matched"):
            get_similarity(*_arrays(MELODY_A, MELODY_B), "Jaccard")

    def test_unparseable_response_is_an_error(self):
        with patch("subprocess.run", side_effect=_fake_r(raw="[0.5, NA]")), \
                pytest.raises(RuntimeError, match="Error parsing R JSON output"):
            get_similarity(*_arrays(MELODY_A, MELODY_B), "Jaccard")

    def test_r_errors_surface_stderr(self):
        error = subprocess.CalledProcessError(1, "Rscript", stderr="there is no package called 'melsim'")
        with patch("subprocess.run", side_effect=error), \
                pytest.raises(RuntimeError, match="no package called"):
            get_similarity(*_arrays(MELODY_A, MELODY_B), "Jaccard")

    def test_r_timeout_is_reported(self):
        with patch("subprocess.run", side_effect=subprocess.TimeoutExpired("Rscript", 1)), \
                pytest.raises(RuntimeError, match="timed out"):
            get_similarity(*_arrays(MELODY_A, MELODY_B), "Jaccard", r_timeout=1)

    def test_no_temporary_files_are_left_in_the_package(self, tmp_path):
        before = set(melsim_module._BATCH_SCRIPT.parent.iterdir())
        with patch("subprocess.run", side_effect=_fake_r()):
            get_similarity(*_arrays(MELODY_A, MELODY_B), "Jaccard")
        assert set(melsim_module._BATCH_SCRIPT.parent.iterdir()) == before

    def test_legacy_helpers_use_the_same_boundary(self):
        record = []
        with patch("subprocess.run", side_effect=_fake_r(record=record)):
            assert _compute_similarity((MELODY_A, MELODY_B, "Dice", "int")) == 0.5
            assert _batch_compute_similarities(
                [(MELODY_A, MELODY_B, "Jaccard", "pitch")] * 3
            ) == [0.5] * 3
        assert len(record) == 4

    def test_two_files_use_one_r_call(self, tmp_path):
        a, b = tmp_path / "a.mid", tmp_path / "b.mid"
        for path in (a, b):
            create_test_midi_file(*MELODY_A, filepath=str(path))
        record = []
        with patch("subprocess.run", side_effect=_fake_r([OK(0.8)], record=record)):
            assert get_similarity_from_midi(a, b, method="Jaccard", transformation="pitch") == 0.8
        assert len(record) == 1

class TestUtilityFunctions:
    """Test utility functions."""

    def test_convert_strings_to_tuples_simple(self):
        """Test string to tuple conversion utility."""
        input_dict = {"key1": "value1", "key2": "value2"}
        result = _convert_strings_to_tuples(input_dict)
        assert result == input_dict

    def test_convert_strings_to_tuples_nested(self):
        """Test string to tuple conversion with nested dict."""
        input_dict = {"outer": {"inner": "value"}}
        result = _convert_strings_to_tuples(input_dict)
        assert result == {"outer": {"inner": "value"}}

    def test_convert_strings_to_tuples_preserves_structure(self):
        """Test that the function preserves dictionary structure."""
        input_dict = {
            "level1": {
                "level2": {
                    "level3": "value"
                }
            },
            "simple": "value"
        }
        result = _convert_strings_to_tuples(input_dict)
        assert result == input_dict, "Should preserve nested structure"


class TestMelsimBatchProcessing:
    """Test batch similarity processing functionality."""

    def setup_method(self):
        """Set up test data for batch processing."""
        # Skip if Rscript is not available
        if shutil.which("Rscript") is None:
            pytest.skip("Rscript not available, skipping melsim tests")
        
        self.test_melodies = {
            "melody1": ([60, 62, 64, 65], [0.0, 0.5, 1.0, 1.5], [0.4, 0.9, 1.4, 1.9]),
            "melody2": ([60, 62, 64, 67], [0.0, 0.5, 1.0, 1.5], [0.4, 0.9, 1.4, 1.9]),
            "melody3": ([67, 69, 71, 72], [0.0, 0.5, 1.0, 1.5], [0.4, 0.9, 1.4, 1.9])
        }

    @patch('multiprocessing.Pool')
    @patch('melody_features.melsim_wrapper.melsim._batch_compute_similarities')
    def test_directory_pairwise_comparisons(self, mock_batch_compute, mock_pool):
        """Test pairwise comparisons for directory of MIDI files."""
        mock_pool_instance = MagicMock()
        mock_pool.return_value.__enter__.return_value = mock_pool_instance

        mock_pool_instance.imap.return_value = [
            ("melody1.mid", self.test_melodies["melody1"]),
            ("melody2.mid", self.test_melodies["melody2"]),
            ("melody3.mid", self.test_melodies["melody3"])
        ]

        mock_batch_compute.return_value = [0.8, 0.6, 0.4]

        with tempfile.TemporaryDirectory() as temp_dir:
            for name, (pitches, starts, ends) in self.test_melodies.items():
                midi_path = os.path.join(temp_dir, f"{name}.mid")
                create_test_midi_file(pitches, starts, ends, filepath=midi_path)

            similarities = get_similarity_from_midi(
                temp_dir,
                method="Jaccard",
                transformation="pitch"
            )

            assert isinstance(similarities, dict), "Should return similarity dictionary"
            assert len(similarities) == 3, "Should have 3 pairwise comparisons"

    @patch('multiprocessing.Pool')
    @patch('melody_features.melsim_wrapper.melsim._batch_compute_similarities')
    def test_multiple_methods_and_transformations(self, mock_batch_compute, mock_pool):
        """Test multiple methods and transformations simultaneously."""
        mock_pool_instance = MagicMock()
        mock_pool.return_value.__enter__.return_value = mock_pool_instance

        mock_pool_instance.imap.return_value = [
            ("melody1.mid", self.test_melodies["melody1"]),
            ("melody2.mid", self.test_melodies["melody2"])
        ]

        mock_batch_compute.return_value = [0.8, 0.7, 0.6, 0.5]

        with tempfile.TemporaryDirectory() as temp_dir:
            for name in ["melody1", "melody2"]:
                pitches, starts, ends = self.test_melodies[name]
                midi_path = os.path.join(temp_dir, f"{name}.mid")
                create_test_midi_file(pitches, starts, ends, filepath=midi_path)

            similarities = get_similarity_from_midi(
                temp_dir,
                method=["Jaccard", "Dice"],
                transformation=["pitch", "int"]
            )

            assert isinstance(similarities, dict), "Should return similarity dictionary"
            assert len(similarities) == 4, "Should have 4 method/transformation combinations"

            for key, similarity in similarities.items():
                assert isinstance(similarity, (int, float)), f"Similarity for {key} should be numeric"
                assert 0.0 <= similarity <= 1.0, f"Similarity for {key} should be in [0,1]: {similarity}"


class TestMelsimFileHandling:
    """Test file handling and batch processing."""

    def setup_method(self):
        """Set up test - skip if Rscript is not available."""
        if shutil.which("Rscript") is None:
            pytest.skip("Rscript not available, skipping melsim tests")

    @patch('multiprocessing.Pool')
    @patch('melody_features.melsim_wrapper.melsim._batch_compute_similarities')
    def test_get_similarity_from_midi_batch_size_parameter(self, mock_batch_compute, mock_pool):
        """Test that batch_size parameter is respected."""
        mock_pool_instance = MagicMock()
        mock_pool.return_value.__enter__.return_value = mock_pool_instance

        melodies_data = [
            ([60, 62, 64], [0.0, 0.5, 1.0], [0.4, 0.9, 1.4]),
            ([67, 69, 71], [0.0, 0.5, 1.0], [0.4, 0.9, 1.4]),
            ([72, 74, 76], [0.0, 0.5, 1.0], [0.4, 0.9, 1.4])
        ]

        mock_pool_instance.imap.return_value = [
            (f"melody_{i}.mid", melodies_data[i]) for i in range(3)
        ]

        mock_batch_compute.return_value = [0.5, 0.7, 0.4]

        with tempfile.TemporaryDirectory() as temp_dir:
            for i, (pitches, starts, ends) in enumerate(melodies_data):
                midi_path = os.path.join(temp_dir, f"melody_{i}.mid")
                create_test_midi_file(pitches, starts, ends, filepath=midi_path)

            similarities1 = get_similarity_from_midi(
                temp_dir, method="Jaccard", transformation="pitch", batch_size=1
            )

            similarities2 = get_similarity_from_midi(
                temp_dir, method="Jaccard", transformation="pitch", batch_size=10
            )

            assert len(similarities1) == len(similarities2), "Batch size shouldn't affect number of results"

    @patch('multiprocessing.Pool')
    @patch('melody_features.melsim_wrapper.melsim._batch_compute_similarities')
    @patch('pandas.DataFrame.to_json')
    def test_output_file_json_extension(self, mock_to_json, mock_batch_compute, mock_pool):
        """Test that output files get .json extension automatically."""
        mock_pool_instance = MagicMock()
        mock_pool.return_value.__enter__.return_value = mock_pool_instance

        mock_pool_instance.imap.return_value = [
            ("melody_0.mid", ([60, 62, 64], [0.0, 0.5, 1.0], [0.4, 0.9, 1.4])),
            ("melody_1.mid", ([61, 63, 65], [0.0, 0.5, 1.0], [0.4, 0.9, 1.4]))
        ]

        mock_batch_compute.return_value = [0.5]

        with tempfile.TemporaryDirectory() as temp_dir:
            for i in range(2):
                pitches, starts, ends = ([60+i, 62+i, 64+i], [0.0, 0.5, 1.0], [0.4, 0.9, 1.4])
                midi_path = os.path.join(temp_dir, f"melody_{i}.mid")
                create_test_midi_file(pitches, starts, ends, filepath=midi_path)

            output_file = os.path.join(temp_dir, "results")

            get_similarity_from_midi(
                temp_dir,
                method="Jaccard", 
                transformation="pitch",
                output_file=output_file
            )

            mock_to_json.assert_called_once()
            call_args = mock_to_json.call_args[0][0]
            assert str(call_args).endswith('.json'), "Should add .json extension"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])


@pytest.mark.parametrize(
    "environ, expected",
    [
        ({"LANG": "en_US.UTF-8"}, None),
        ({"LANG": "en_US.utf8"}, None),
        ({"LC_CTYPE": "de_DE.UTF-8", "LANG": "C"}, None),
        ({"LC_ALL": "C", "LANG": "en_US.UTF-8"}, "set"),
        ({}, "set"),
    ],
)
def test_utf8_environment_uses_the_effective_locale(environ, expected):
    env = melsim_module._utf8_environment(environ)
    if expected is None:
        assert env == environ
    else:
        assert melsim_module._UTF8_LOCALE.search(env["LC_ALL"])


def test_missing_r_packages_reads_one_name_per_line():
    result = MagicMock(stdout="jsonlite\nmelsim\n")
    with patch.object(melsim_module.subprocess, "run", return_value=result):
        assert melsim_module._missing_r_packages(["jsonlite", "melsim", "dtw"]) == [
            "jsonlite",
            "melsim",
        ]
    with patch.object(melsim_module.subprocess, "run", return_value=MagicMock(stdout="")):
        assert melsim_module._missing_r_packages(["dtw"]) == []


def test_non_utf8_file_name_raises_a_clear_error():
    melodies = [{"path": "caf\udce9.mid"}]
    with pytest.raises(ValueError, match="valid UTF-8"):
        melsim_module._run_melsim(melodies, [{"i1": 0, "i2": 0, "method": "opti3"}])
