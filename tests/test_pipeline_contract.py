"""The output contract of ``get_all_features``: rows, columns, options (#17, #21, #39, #41).

Covers the 1.3.4 defaults, which stay until 2.0.0, and the 1.4.0 opt-in
options: ``n_jobs``, ``nan_for_undefined``, ``one_row_per_input``,
``return_empty_dataframe`` and ``scalars_only``.
"""

from __future__ import annotations

import logging
import math
import shutil
import warnings
from pathlib import Path
from unittest.mock import patch

import mido
import pandas as pd
import pretty_midi
import pytest

from melody_features import features as F
from melody_features.core.representations import Melody
from melody_features.io.midi import load_midi
from tests.test_known_issues import FIXTURES, write_midi

QUIET = logging.CRITICAL


def melody(pitches, melody_id=None):
    starts = [i * 0.5 for i in range(len(pitches))]
    return Melody.from_notes(pitches, starts, [s + 0.5 for s in starts], melody_id=melody_id)


def run(input_, **kwargs):
    kwargs.setdefault("n_jobs", 1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        return F.get_all_features(input_, skip_idyom=True, log_level=QUIET, **kwargs)


@pytest.fixture
def paths(tmp_path):
    """b.mid, a.mid (polyphonic), c.mid, notes.txt, in that order."""
    write_midi(tmp_path / "b.mid", [62, 64, 65])
    write_midi(tmp_path / "a.mid", [60], extra_note=pretty_midi.Note(80, 67, 0.5, 1.5))
    write_midi(tmp_path / "c.mid", [72, 74, 76])
    (tmp_path / "notes.txt").write_text("not midi")
    return [str(tmp_path / n) for n in ("b.mid", "a.mid", "c.mid", "notes.txt")]


# --- Rows ---------------------------------------------------------------------


def test_default_rows_are_sorted_and_skip_inputs(paths):
    df = run(paths)
    assert [Path(p).name for p in df["melody_id"]] == ["b.mid", "c.mid"]
    assert df["melody_num"].tolist() == [1, 2]
    assert "status" not in df.columns


def test_default_rows_warn_about_the_2_0_change(paths):
    with pytest.warns(FutureWarning, match="one_row_per_input=True"):
        F.get_all_features(paths, skip_idyom=True, log_level=QUIET, n_jobs=1)


def test_one_row_per_input_keeps_order_and_reports_status(paths):
    df = run(paths, one_row_per_input=True)
    assert [Path(p).name for p in df["melody_id"]] == ["b.mid", "a.mid", "c.mid", "notes.txt"]
    assert df["melody_num"].tolist() == [1, 2, 3, 4]
    assert df["status"].tolist() == ["ok", "skipped_polyphonic", "ok", "skipped_not_midi"]
    assert df.loc[0, "absolute_pitch.mean_pitch"] == pytest.approx(191 / 3)
    assert math.isnan(df.loc[1, "absolute_pitch.mean_pitch"])
    assert df.loc[2, "absolute_pitch.mean_pitch"] == 74


def test_one_row_per_input_reports_load_and_extraction_failures(tmp_path):
    write_midi(tmp_path / "a.mid", [60, 62, 64])
    (tmp_path / "b.mid").write_bytes(b"not a midi file")
    paths = [str(tmp_path / "a.mid"), str(tmp_path / "b.mid")]
    df = run(paths, one_row_per_input=True)
    assert df["status"].tolist() == ["ok", "load_failed"]

    def fail_on_second(args):
        if args[0]["melody_num"] == 2:
            raise RuntimeError("boom")
        return real(args)

    real = F.process_melody
    melodies = [melody([60, 62, 64], "x"), melody([65, 67, 69], "y")]
    with patch("melody_features.pipeline.processing.process_melody", side_effect=fail_on_second):
        df = run(melodies, one_row_per_input=True)
    assert df["status"].tolist() == ["ok", "extraction_failed"]
    assert df["melody_id"].tolist() == ["x", "y"]


def test_directory_is_naturally_sorted_with_one_row_per_input(tmp_path):
    for name, pitch in [("m10", 70), ("m2", 62), ("m1", 60)]:
        write_midi(tmp_path / f"{name}.mid", [pitch, pitch + 2])
    df = run(str(tmp_path), one_row_per_input=True)
    assert [Path(p).stem for p in df["melody_id"]] == ["m1", "m2", "m10"]


@pytest.mark.parametrize("position", [0, 1, 2])
@pytest.mark.parametrize("short", [[], [60], [60, 64], [60, 60, 60]])
def test_short_melodies_do_not_abort_the_batch(short, position):
    melodies = [melody([60, 62, 64, 65], "a"), melody([67, 65, 64, 62], "b")]
    melodies.insert(position, melody(short, "short"))
    df = run(melodies, one_row_per_input=True)
    assert df["melody_id"].tolist()[position] == "short"
    assert df.loc[df["melody_id"] != "short", "status"].eq("ok").all()


def test_one_note_melody_contour_is_nan():
    df = run([melody([60], "one")])
    assert math.isnan(df.loc[0, "contour.interpolation_contour_mean_gradient"])


# --- Columns ------------------------------------------------------------------


def test_columns_do_not_depend_on_the_first_melody():
    full = [melody([60, 62, 64, 65], "a")]
    with_one_note_first = [melody([60], "one")] + full
    assert list(run(with_one_note_first).columns) == list(run(full).columns)


def test_scalars_only_keeps_numbers_and_strings():
    df = run([melody([60, 62, 64, 65], "a")], scalars_only=True)
    containers = (dict, list, tuple, set)
    assert not any(isinstance(v, containers) for v in df.iloc[0])
    assert "absolute_pitch.mean_pitch" in df.columns
    assert "tonality.key" in df.columns
    assert "contour.comb_contour_matrix" not in df.columns
    assert len(df.columns) < len(run([melody([60, 62, 64, 65], "a")]).columns)


def test_long_format_keeps_status_as_an_identifier(paths):
    df = run(paths, one_row_per_input=True, long_format=True, join_metadata=False)
    assert "status" in df.columns
    assert "status" not in set(df["feature_name"])


# --- Undefined values and empty results ---------------------------------------


def test_nan_for_undefined_replaces_none_and_missing_values():
    melodies = [melody([60, 62, 64, 65], "a")]
    original = F._collect_feature_values

    def failing(functions, mel, **kwargs):
        values = original(functions, mel, **kwargs)
        return {name: (None if name == "mean_pitch" else v) for name, v in values.items()}

    with patch.object(F, "_collect_feature_values", side_effect=failing):
        legacy = run(melodies)
        nan = run(melodies, nan_for_undefined=True)
    assert legacy.loc[0, "absolute_pitch.mean_pitch"] is None
    assert math.isnan(nan.loc[0, "absolute_pitch.mean_pitch"])


def test_missing_idyom_score_is_zero_by_default_and_nan_on_request():
    from melody_features.pipeline.processing import _build_feature_row

    headers = ["melody_num", "melody_id", "idyom_x_features.mean_information_content"]
    assert _build_feature_row(1, "a", {}, headers, {"x": {}})[2] == 0.0
    assert math.isnan(_build_feature_row(1, "a", {}, headers, {"x": {}}, fill=float("nan"))[2])


def test_no_loadable_input_returns_none_with_a_warning(tmp_path):
    (tmp_path / "a.mid").write_bytes(b"not a midi file")
    with pytest.warns(FutureWarning, match="return_empty_dataframe=True"):
        assert F.get_all_features(str(tmp_path), skip_idyom=True, log_level=QUIET) is None


def test_return_empty_dataframe(tmp_path):
    (tmp_path / "a.mid").write_bytes(b"not a midi file")
    df = run(str(tmp_path), return_empty_dataframe=True)
    assert isinstance(df, pd.DataFrame) and df.empty


# --- Processing ---------------------------------------------------------------


def test_parallel_and_sequential_results_match():
    melodies = [melody([60 + i, 62 + i, 64 + i, 65 + i], f"m{i}") for i in range(4)]
    sequential = run(melodies, n_jobs=1)
    parallel = run(melodies, n_jobs=2)
    pd.testing.assert_frame_equal(
        sequential.drop(columns="expectation_features.temperley_likelihood", errors="ignore"),
        parallel.drop(columns="expectation_features.temperley_likelihood", errors="ignore"),
    )


@pytest.mark.parametrize("n_jobs", [0, 1.5, True])
def test_invalid_n_jobs(n_jobs):
    with pytest.raises(ValueError, match="n_jobs"):
        run([melody([60, 62], "a"), melody([62, 64], "b")], n_jobs=n_jobs)


def test_no_pool_for_one_worker_or_one_melody():
    from melody_features.pipeline import processing

    with patch.object(processing, "_make_pool") as pool:
        run([melody([60, 62, 64], "a")], n_jobs=4)
        run([melody([60, 62, 64], "a"), melody([62, 64, 65], "b")], n_jobs=1)
    pool.assert_not_called()


def test_global_start_method_is_left_alone():
    with patch("multiprocessing.set_start_method") as set_start_method:
        run([melody([60, 62, 64], "a"), melody([62, 64, 65], "b")], n_jobs=2)
    set_start_method.assert_not_called()


@pytest.mark.parametrize("fail_after", [0, 1, 2])
def test_pool_failure_processes_only_unfinished_melodies(fail_after):
    from melody_features.pipeline import processing

    calls = []

    def process(args):
        calls.append(args)
        return (args, {"pitch_features": {"x": args}}, {"total": 0.1})

    def failing(func, items, **kwargs):
        for item in items[:fail_after]:
            yield func(item)
        raise RuntimeError("pool failed")

    items = [(1, "a"), (2, "b"), (3, "c")]
    with patch.object(processing, "_make_pool") as pool, patch.object(
        processing, "process_melody", side_effect=process
    ):
        pool.return_value.__enter__.return_value.imap_unordered.side_effect = failing
        results, errors = processing._process_melodies(items, n_jobs=2)
    assert sorted(results) == [1, 2, 3] and not errors
    assert sorted(calls) == ["a", "b", "c"]


def test_a_failing_melody_does_not_stop_the_pool():
    from melody_features.pipeline import processing

    def process(args):
        if args == "b":
            raise ZeroDivisionError("bad melody")
        return (args, {}, {"total": 0.0})

    with patch.object(processing, "process_melody", side_effect=process):
        outcomes = [processing._process_numbered(item) for item in [(1, "a"), (2, "b")]]
    assert outcomes[0] == (1, ("a", {}, {"total": 0.0}), None)
    assert outcomes[1][:2] == (2, None) and "ZeroDivisionError" in outcomes[1][2]


# --- Option pass-through (#18) ------------------------------------------------


def test_collectors_pass_corpus_stats_and_options_through():
    from melody_features.feature_dispatch import invoke_feature

    seen = {}

    def feature(melody, corpus_stats, phrase_gap, max_ngram_order=3):
        seen.update(corpus_stats=corpus_stats, phrase_gap=phrase_gap, max_ngram_order=max_ngram_order)

    invoke_feature(feature, melody([60, 62]), default_max_ngram_order=5, corpus_stats={"x": 1}, phrase_gap=2.0)
    assert seen == {"corpus_stats": {"x": 1}, "phrase_gap": 2.0, "max_ngram_order": 3}
    invoke_feature(feature, melody([60, 62]), default_max_ngram_order=5, max_ngram_order=4)
    assert seen == {"corpus_stats": None, "phrase_gap": 1.5, "max_ngram_order": 4}


def test_mtype_features_follow_max_ngram_order():
    mel = melody([60, 62, 64, 65, 67, 65, 64, 62, 60, 62, 64, 62])
    direct = F.get_mtype_features(mel, phrase_gap=1.5, max_ngram_order=2)
    collected = F.get_fantastic_features(mel, phrase_gap=1.5, max_ngram_order=2)
    assert collected["get_mtype_features"] == direct


# --- Custom metadata (#29) ----------------------------------------------------


WIDE = pd.DataFrame({"melody_num": [1], "melody_id": ["a"], "absolute_pitch.mean_pitch": [60.0]})


@pytest.mark.parametrize(
    "metadata",
    [
        pd.DataFrame({"feature_name": ["absolute_pitch.mean_pitch"]}),
        pd.DataFrame({"feature_name": ["absolute_pitch.mean_pitch"], "description": ["Mean"], "mine": [1]}),
        pd.DataFrame({"feature_name": ["something_else"], "description": ["Other"]}),
    ],
)
def test_custom_metadata_without_family(metadata):
    from melody_features.reshape import to_long_format

    long = to_long_format(WIDE, metadata=metadata)
    assert long["value"].tolist() == [60.0]
    assert long["family"].tolist() == ["absolute_pitch"]


# --- Key-signature rewrite keeps timing (#16) -----------------------------------


def _absolute_times(path):
    out = []
    for track in mido.MidiFile(path).tracks:
        now = 0
        events = []
        for msg in track:
            now += msg.time
            if msg.type != "key_signature":
                events.append((now, msg.type, getattr(msg, "note", None)))
        out.append(events)
    return out


def test_key_signature_rewrite_keeps_all_event_times(tmp_path):
    from melody_features.idyom.runners import create_temp_midi_with_key_signature

    mid = mido.MidiFile(ticks_per_beat=480)
    mid.tracks.append(mido.MidiTrack([
        mido.MetaMessage("set_tempo", tempo=500000, time=0),
        mido.MetaMessage("key_signature", key="G", time=240),
        mido.MetaMessage("key_signature", key="D", time=120),
        mido.MetaMessage("end_of_track", time=960),
    ]))
    mid.tracks.append(mido.MidiTrack([
        mido.Message("note_on", note=60, velocity=80, time=480),
        mido.MetaMessage("key_signature", key="F", time=240),  # mid-note
        mido.Message("note_off", note=60, time=240),
        mido.Message("note_on", note=62, velocity=80, time=0),
        mido.Message("note_off", note=62, time=480),
        mido.MetaMessage("key_signature", key="C", time=120),  # trailing
        mido.MetaMessage("end_of_track", time=0),
    ]))
    source, dest = tmp_path / "source", tmp_path / "dest"
    source.mkdir()
    mid.save(source / "a.mid")
    with patch("melody_features.idyom.runners.infer_key_from_pitches", return_value=("C", "major")):
        create_temp_midi_with_key_signature(str(source), str(dest), "always_infer")
    assert _absolute_times(dest / "a.mid") == _absolute_times(source / "a.mid")
    keys = [m.key for t in mido.MidiFile(dest / "a.mid").tracks for m in t if m.type == "key_signature"]
    assert keys == ["C"]


# --- Review fixes -------------------------------------------------------------


def test_unnamed_melodies_get_distinct_ids_with_one_row_per_input():
    chord = Melody({"pitches": [60, 64], "starts": [0.0, 0.0], "ends": [0.5, 0.5], "tempo": 120})
    df = run([chord, melody([60, 62, 64])], one_row_per_input=True)
    assert df["melody_id"].tolist() == ["melody_1", "melody_2"]
    assert df["status"].tolist() == ["skipped_polyphonic", "ok"]


def test_json_melody_without_an_id_is_analysed(tmp_path):
    import json

    path = tmp_path / "melodies.json"
    path.write_text(
        json.dumps([{"pitches": [60, 62, 64], "starts": [0, 0.5, 1], "ends": [0.5, 1, 1.5]}])
    )
    df = run(str(path), one_row_per_input=True)
    assert df["status"].tolist() == ["ok"]
    assert df["melody_id"].tolist() == ["melody_1"]


def test_bad_n_jobs_fails_before_any_work():
    with patch.object(F, "_load_all_records") as load:
        with pytest.raises(ValueError, match="n_jobs"):
            run([melody([60, 62])], n_jobs=0)
    load.assert_not_called()


def test_directory_named_like_json_is_a_directory(tmp_path):
    corpus = tmp_path / "corpus.json"
    corpus.mkdir()
    write_midi(corpus / "a.mid", [60, 62, 64])
    df = run(str(corpus))
    assert len(df) == 1


def test_one_note_contour_label_and_direction_are_undefined():
    from melody_features.contour.interpolation_contour import InterpolationContour

    contour = InterpolationContour([60], [0.0])
    assert contour.class_label is None
    assert contour.global_direction is None
    assert math.isnan(contour.mean_gradient)
