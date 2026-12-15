"""Open bugs, written as tests that state the correct behaviour.

Each test is marked ``known_issue``: a strict ``xfail`` that expects the
failure the bug produces today. When a change fixes a bug, its test starts
passing, ``strict=True`` turns that into a failure, and the fix must remove
the marker. A bug fixed as a side effect of other work therefore shows up
too.

``raises`` names the failure each bug causes now, so an unrelated error
(a renamed function, a broken import) fails the test instead of being
counted as the expected failure.

Most tests are the reproductions from the GitHub issues, with the issue
number in the test name. Behaviour that depends on a decision not yet made
(FANTASTIC parity, output conventions that will be opt-in in 1.4.0) is left
to the pass that makes the decision.
"""

from __future__ import annotations

import glob
import json
import logging
import os
import shutil
import tempfile
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

import mido
import pretty_midi
import pytest

from melody_features import features as F
from melody_features.core.representations import Melody
from melody_features.io.midi import extract_key_signatures_from_midi, list_midi_files, load_midi

FIXTURES = Path(__file__).parent / "fixtures" / "midi"
SCALE = [60, 62, 64, 65, 67, 69, 71, 72]
TWINKLE = [60, 60, 67, 67, 69, 69, 67, 65, 65, 64, 64, 62, 62, 60]
DID_NOT_RAISE = pytest.fail.Exception


def known_issue(number: int, raises=AssertionError):
    return pytest.mark.xfail(strict=True, raises=raises, reason=f"Known issue #{number}")


def mel(pitches, dur=0.5, tempo=120, **kwargs):
    starts = [i * dur for i in range(len(pitches))]
    return Melody.from_notes(pitches, starts, [s + dur for s in starts], tempo=tempo, **kwargs)


def call(name, melody):
    return F._invoke_feature(getattr(F, name), melody)


def write_midi(path, pitches, *, extra_note=None):
    midi = pretty_midi.PrettyMIDI()
    instrument = pretty_midi.Instrument(0)
    instrument.notes = [pretty_midi.Note(80, p, i, i + 1) for i, p in enumerate(pitches)]
    if extra_note is not None:
        instrument.notes.append(extra_note)
    midi.instruments = [instrument]
    midi.write(str(path))


IDYOM_CONFIG = NS(
    corpus=None,
    key_estimation="infer_if_necessary",
    idyom={
        "test": NS(
            corpus=None,
            target_viewpoints=["cpitch"],
            source_viewpoints=["cpitch"],
            models=":stm",
            ppm_order=2,
        )
    },
)
IC = "idyom_test_features.mean_information_content"


def _idyom_rows(input_, run_patch):
    """Rows as the pipeline builds them, with the Lisp model stubbed."""
    from melody_features.idyom.runners import _run_idyom_analysis
    from melody_features.pipeline.loading import _load_melody_data
    from melody_features.pipeline.processing import _build_feature_row

    loaded = _load_melody_data(input_)
    with run_patch:
        results = _run_idyom_analysis(input_, IDYOM_CONFIG)
    headers = ["melody_num", "melody_id", IC]
    rows = [_build_feature_row(m["melody_num"], m["ID"], {}, headers, results) for m in loaded]
    return [(Path(r[1]).name, r[2]) for r in rows]


# --- Input: MIDI import and the Melody representation -----------------------


@pytest.mark.parametrize("name", ["tempo_change_tpb480.mid", "tempo_change_tpb96.mid"])
def test_11_imported_tempo_changes_are_in_seconds(name):
    changes = [(float(t), float(bpm)) for t, bpm in load_midi(FIXTURES / name).tempo_changes]
    assert changes == [(0.0, 120.0), (1.0, 60.0)]


@pytest.mark.parametrize("name, fifths", [("minor_key_a.mid", 0), ("minor_key_c.mid", -3)])
def test_13_minor_key_signatures_use_minor_fifths(name, fifths):
    assert extract_key_signatures_from_midi(str(FIXTURES / name))["fifths"] == fifths


def test_14_imported_meter_proportion():
    melody = load_midi(FIXTURES / "meter_3_4.mid")
    assert F.proportion_of_time_in_first_meter(melody) == 1.0


def test_15_constructor_time_signature():
    assert mel([60, 62], time_signature="6/8").meter == (6, 8)


def test_30_batch_loading_keeps_tempo_override():
    from melody_features.pipeline.loading import _load_melody_data

    overridden = Melody(mel([60, 62]).midi_data, tempo=60)
    assert Melody(_load_melody_data([overridden])[0]).tempo == 60


def test_33_explicit_uppercase_path_loads():
    """Explicit paths already accept any case; #33 is about discovery."""
    assert load_midi(FIXTURES / "upper_case.MIDI") is not None


def test_33_directory_discovery_is_case_insensitive(tmp_path):
    shutil.copy(FIXTURES / "upper_case.MIDI", tmp_path)
    assert [Path(p).name for p in list_midi_files(str(tmp_path))] == ["upper_case.MIDI"]


def test_36_quarter_note_features_follow_the_tempo_map():
    # Sixteen notated quarter notes: eight at 120 BPM, eight at 60 BPM.
    melody = load_midi(FIXTURES / "tempo_change.mid")
    assert call("number_of_different_rhythmic_values_present", melody) == 1
    assert call("mean_rhythmic_value", melody) == pytest.approx(1.0)
    assert call("npvi", melody) == pytest.approx(0.0)


def test_37_drum_track_is_skipped():
    assert load_midi(FIXTURES / "multitrack_drums_first.mid").pitches == SCALE


def test_37_first_pitched_track_is_used_with_a_warning(caplog):
    # D3: the first pitched, non-drum track; a warning names it and track=
    # chooses another.
    with caplog.at_level(logging.WARNING, logger="melody_features"):
        melody = load_midi(FIXTURES / "multitrack_bass_first.mid")
    assert melody.pitches == [36] * 4
    assert "2 pitched tracks" in caplog.text


def test_37_small_legato_overlaps_are_accepted():
    from melody_features.utils.validation import _check_is_monophonic

    assert _check_is_monophonic(load_midi(FIXTURES / "legato_overlap.mid"))


def test_37_real_polyphony_is_still_rejected():
    from melody_features.utils.validation import _check_is_monophonic

    assert not _check_is_monophonic(load_midi(FIXTURES / "polyphonic.mid"))


@pytest.mark.parametrize(
    "pitches, starts, ends, tempo",
    [
        ([200, -5], [0, 0.5], [0.5, 1.0], 120),  # pitch outside 0-127
        ([60, 62], [0, 0.5], [0.5, 0.25], 120),  # negative duration
        ([60, 62], [0, 0.5], [0.5, 1.0], 0),  # zero tempo
    ],
)
def test_37_invalid_melodies_are_rejected(pitches, starts, ends, tempo):
    with pytest.raises(ValueError):
        Melody.from_notes(pitches, starts, ends, tempo=tempo)


def test_38_one_default_tempo():
    # 100 BPM in Melody, 120 BPM in _get_durations and time_to_ticks.
    assert Melody.from_notes([60, 62], [0, 0.5], [0.5, 1.0]).tempo == 120


# --- Pipeline: row identity and batch handling ------------------------------


def test_12_idyom_scores_follow_caller_order(tmp_path):
    a, b = tmp_path / "a.mid", tmp_path / "b.mid"
    write_midi(a, [60])
    write_midi(b, [72])

    def scores(directory, *args):
        # Stand-in for IDyOM: each temporary file's pitch as its score.
        return {
            str(i): {"mean_information_content": load_midi(p).pitches[0]}
            for i, p in enumerate(sorted(Path(directory).glob("*.mid")), 1)
        }

    rows = _idyom_rows([str(b), str(a)], patch.object(F, "get_idyom_results", side_effect=scores))
    assert sorted(rows) == [("a.mid", 60), ("b.mid", 72)]


def test_12_skipped_file_does_not_shift_idyom_scores(tmp_path):
    # A polyphonic file in the middle of a directory is skipped by the
    # feature pipeline but still sent to IDyOM.
    write_midi(tmp_path / "a.mid", [60])
    write_midi(tmp_path / "b.mid", [66], extra_note=pretty_midi.Note(80, 70, 0.5, 1.5))
    write_midi(tmp_path / "c.mid", [72])

    def fake_run_idyom(input_directory, **kwargs):
        out = Path(tempfile.mkdtemp()) / "out.dat"
        lines = ["melody.id melody.name mean.information.content"]
        for i, p in enumerate(sorted(glob.glob(os.path.join(input_directory, "*.mid"))), 1):
            lines.append(f'{i} "{Path(p).stem}" {load_midi(p).pitches[0]}')
        out.write_text("\n".join(lines) + "\n")
        return str(out)

    rows = _idyom_rows(str(tmp_path), patch.object(F, "run_idyom", side_effect=fake_run_idyom))
    assert rows == [("a.mid", 60), ("c.mid", 72)]


def test_16_key_signature_rewrite_keeps_note_timing(tmp_path):
    from melody_features.idyom.runners import create_temp_midi_with_key_signature

    source, dest = tmp_path / "source", tmp_path / "dest"
    source.mkdir()
    shutil.copy(FIXTURES / "key_signature_delayed.mid", source / "a.mid")
    before = load_midi(source / "a.mid").starts
    with patch(
        "melody_features.idyom.runners.infer_key_from_pitches", return_value=("C", "major")
    ):
        create_temp_midi_with_key_signature(str(source), str(dest), "always_infer")
    assert load_midi(dest / "a.mid").starts == before


def test_17_parallel_fallback_does_not_duplicate_rows():
    from melody_features.pipeline.processing import _process_melodies

    a = ("a", {"pitch_features": {"x": 1}}, {"total": 0.1})
    b = ("b", {"pitch_features": {"x": 2}}, {"total": 0.1})
    calls = []

    def process(args):
        calls.append(args)
        return {"a": a, "b": b}[args]

    def partial_failure(func, items, **kwargs):
        yield func(items[0])
        raise RuntimeError("worker failed after first result")

    # One melody raising in a worker was enough to trigger this in real use
    # (one_note.mid did, via #21), but how many rows were duplicated then
    # depended on timing, so the pool failure is injected here.
    with patch("melody_features.pipeline.processing._make_pool") as pool, patch(
        "melody_features.pipeline.processing.process_melody", side_effect=process
    ):
        pool.return_value.__enter__.return_value.imap_unordered.side_effect = partial_failure
        results, errors = _process_melodies([(1, "a"), (2, "b")], n_jobs=2)
    assert results == {1: a, 2: b} and errors == {}
    assert calls == ["a", "b"]  # the finished melody is not processed again


def test_18_collectors_pass_options_through():
    melody = mel([60, 62, 64])
    assert isinstance(F.get_mtype_features(melody, phrase_gap=1.5, max_ngram_order=5), dict)
    collected = F.get_fantastic_features(melody, phrase_gap=1.5, max_ngram_order=5)
    assert "get_mtype_features" in collected


def test_21_one_note_melody_does_not_abort_batch():
    from melody_features.pipeline.config import _setup_default_config

    cfg = _setup_default_config(None)
    cfg.corpus = cfg.fantastic.corpus = None
    one = Melody.from_notes([60], [0], [0.5], melody_id="one")
    three = Melody.from_notes([60, 62, 64], [0, 0.5, 1], [0.5, 1, 1.5], melody_id="three")
    result = F.get_all_features([one, three], config=cfg, skip_idyom=True, log_level=logging.CRITICAL)
    assert set(result["melody_id"]) == {"one", "three"}


def test_39_empty_first_melody_does_not_abort_batch():
    empty = Melody.from_notes([], [], [], melody_id="e")
    ok = Melody.from_notes([60, 62, 64], [0, 0.5, 1], [0.5, 1, 1.5], melody_id="ok")
    result = F.get_all_features([empty, ok], skip_idyom=True, log_level=logging.CRITICAL)
    assert "ok" in set(result["melody_id"])


def test_22_duplicate_ids_keep_distinct_rows():
    melodies = [
        Melody.from_notes([pitch, pitch + 2, pitch + 4], [0, 0.5, 1], [0.5, 1, 1.5], melody_id="same")
        for pitch in (60, 72)
    ]
    result = F.get_all_features(melodies, skip_idyom=True, log_level=logging.CRITICAL, n_jobs=1)
    assert result["melody_num"].tolist() == [1, 2]
    assert result["absolute_pitch.mean_pitch"].tolist() == [62, 74]


def test_29_custom_metadata_without_family():
    import pandas as pd

    from melody_features.reshape import to_long_format

    wide = pd.DataFrame(
        {"melody_num": [1], "melody_id": ["a"], "absolute_pitch.mean_pitch": [60.0]}
    )
    metadata = pd.DataFrame(
        {"feature_name": ["absolute_pitch.mean_pitch"], "description": ["Mean pitch"]}
    )
    assert to_long_format(wide, metadata=metadata)["value"].tolist() == [60.0]


# --- Corpus statistics -------------------------------------------------------


def test_19_corpus_cache_is_keyed_by_corpus(tmp_path):
    from melody_features.corpus import corpus_stats_from_counts
    from melody_features.feature_definitions.corpus import _setup_corpus_statistics

    def generate(directory, output, **kwargs):
        stats = corpus_stats_from_counts([{("a",): 1}], n_range=(1, 5), phrase_gap=1.5)
        stats["origin"] = str(directory)
        Path(output).write_text(json.dumps(stats))

    first, second = tmp_path / "one/corpus", tmp_path / "two/corpus"
    first.mkdir(parents=True)
    second.mkdir(parents=True)
    cfg = NS(corpus=None, fantastic=NS(corpus=first, phrase_gap=1.5, max_ngram_order=5))
    output = str(tmp_path / "cache/output.csv")
    with patch(
        "melody_features.feature_definitions.corpus.make_corpus_stats", side_effect=generate
    ):
        _setup_corpus_statistics(cfg, output)
        cfg.fantastic.corpus = second
        result = _setup_corpus_statistics(cfg, output)
    assert Path(result["origin"]).parent.name == "two"


def test_23_global_weights_are_a_corpus_property():
    from melody_features.corpus import corpus_stats_from_counts
    from melody_features.feature_definitions.corpus import InverseEntropyWeighting

    # Two documents, each containing 'a' and 'b' once: every global weight is 0.
    corpus = corpus_stats_from_counts([{("a",): 1, ("b",): 1}] * 2, n_range=(1, 5))
    weights = [
        float(InverseEntropyWeighting({("a",): tf}, corpus).global_weights[0]) for tf in (1, 4)
    ]
    assert weights == [0.0, 0.0]


def test_24_simpsons_d_is_a_probability():
    from melody_features.ngram_counter import NGramCounter

    counter = NGramCounter()
    counter.count_ngrams(["a"] * 10, max_order=5)
    assert 0.0 <= counter.simpsons_d <= 1.0


# --- Feature definitions -----------------------------------------------------


def test_20_ivdirdist1_keeps_descending_biases():
    assert F.ivdirdist1([64, 62, 60], [0, 0.5, 1], [0.5, 1, 1.5]) == {2: -1.0}


def test_25_histogram_keeps_every_observation():
    histogram = F.ioi_histogram([0, 0.5, 1.0001, 1.5003])
    assert sum(histogram.values()) == 3


def test_26_compound_leaps_are_not_conjunct():
    melody = Melody.from_notes([60, 74, 88], [0, 0.5, 1], [0.5, 1, 1.5])
    melody.midi_data["key_signature_info"] = {
        "has_key_signature": True,
        "first_key_signature": ("C", "major"),
    }
    # Both steps are 14-semitone leaps, so there is no multi-note passage.
    # A lone note is not a passage: both functions report 0 (D14).
    assert F.longest_conjunct_scalar_passage(melody) == 0
    assert F.longest_monotonic_conjunct_scalar_passage(melody) == 0


def test_27_mean_tempo_stays_within_the_tempi_present():
    melody = Melody.from_notes(
        [60, 62], [0, 0.5], [0.5, 1], tempo=120, tempo_changes=[(0, 120), (10, 60)]
    )
    assert 60 <= F.mean_tempo(melody) <= 120


def test_28_syncopation_weights_decrease_from_strong_to_weak():
    melody = Melody.from_notes([60, 62], [0, 0.25], [0.125, 0.375], tempo=120)
    assert F.metric_hierarchy(melody) == [5, 3]
    assert F.syncopation(melody) == 0.0


def test_38_no_phantom_rest_at_the_end():
    melody = mel(SCALE)
    assert call("complete_rests_fraction", melody) == 0
    assert call("longest_complete_rest", melody) == 0


def test_38_syncopicity_of_on_beat_notes_is_zero():
    assert call("syncopicity", mel(SCALE)) == 0


def test_38_narmour_features_summarise_the_whole_melody():
    # The two melodies differ only in their first three notes.
    a = call("narmour_proximity", mel(TWINKLE))
    b = call("narmour_proximity", mel([72, 60, 79] + TWINKLE[3:]))
    assert a != b


def test_38_mobility_with_repeated_opening_pitch():
    assert len(call("mobility", mel([60, 60, 62, 64]))) > 0


@pytest.mark.parametrize(
    "pitches", [[60, 62, 62], [60, 62, 60], [60, 62, 62, 60], [62, 60, 64, 62]]
)
def test_44_fantastic_interpolation_contour_handles_three_and_four_notes(pitches):
    from melody_features.contour.interpolation_contour import InterpolationContour

    times = [i * 0.5 for i in range(len(pitches))]
    contour = InterpolationContour(pitches, times, method="fantastic")
    assert len(contour.contour) > 0


def test_44_interpolation_direction_does_not_depend_on_rounding():
    from melody_features.contour.interpolation_contour import InterpolationContour

    # Twinkle is arch-shaped and ends where it starts: its exact direction is
    # 0 at any note length. Summing samples rounded to 0.1 s gave 0 at 0.5 s
    # per note and 1 at 0.25 s per note.
    for dur in (0.5, 0.25, 0.3):
        times = [i * dur for i in range(len(TWINKLE))]
        for method in ("fantastic", "amads"):
            assert InterpolationContour(TWINKLE, times, method=method).global_direction == 0


def test_44_step_contour_rest_extends_previous_note():
    # C (1 s), rest (3 s), G (1 s) is not the same as C (1 s), G (1 s) (D16).
    with_rest = F.get_step_contour_features([60, 67], [0, 4], [1, 5])
    without_rest = F.get_step_contour_features([60, 67, 67], [0, 1, 2], [1, 2, 3])
    legato = F.get_step_contour_features([60, 67], [0, 1], [1, 2])
    assert with_rest != legato
    # Four seconds of C then one of G: the same as C, C, C, C, G.
    assert with_rest == F.get_step_contour_features(
        [60, 60, 60, 60, 67], [0, 1, 2, 3, 4], [1, 2, 3, 4, 5]
    )
    assert without_rest != with_rest


# --- R boundary (melsim); needs R and the melsim package --------------------


def _have_melsim() -> bool:
    if shutil.which("Rscript") is None:
        return False
    import subprocess

    check = subprocess.run(
        ["Rscript", "-e", "quit(status = !requireNamespace('melsim', quietly = TRUE))"],
        capture_output=True,
    )
    return check.returncode == 0


_HAVE_MELSIM = _have_melsim()
if not _HAVE_MELSIM and os.environ.get("MELODY_FEATURES_REQUIRE_MELSIM"):
    raise RuntimeError("MELODY_FEATURES_REQUIRE_MELSIM is set but Rscript or melsim is missing")
needs_melsim = pytest.mark.skipif(not _HAVE_MELSIM, reason="needs Rscript and R package melsim")


@needs_melsim
def test_31_missing_file_does_not_discard_valid_scores(tmp_path):
    from melody_features.melsim_wrapper.melsim import _compute_batch_similarities

    a, b = tmp_path / "a.mid", tmp_path / "b.mid"
    for path in (a, b):
        write_midi(path, [60, 62, 64, 65])
    result = _compute_batch_similarities(
        [(a, tmp_path / "missing.mid", "Jaccard", "pitch"), (a, b, "Jaccard", "pitch")],
        r_timeout=45,
    )
    assert result[("a.mid", "b.mid", "Jaccard", "pitch")] == 1.0


@needs_melsim
def test_32_quoted_filenames_reach_r_intact(tmp_path):
    from melody_features.melsim_wrapper.melsim import _compute_batch_similarities

    a, b = tmp_path / "a.mid", tmp_path / 'quote"name.mid'
    for path in (a, b):
        write_midi(path, [60, 62, 64, 65])
    result = _compute_batch_similarities([(a, b, "Jaccard", "pitch")], r_timeout=45)
    assert result[(a.name, b.name, "Jaccard", "pitch")] == 1.0
