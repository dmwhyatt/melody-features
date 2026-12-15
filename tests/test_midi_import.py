"""Input: MIDI import and the Melody representation (P2: #11, #13-#15, #30, #33, #36, #37, #38)."""

from __future__ import annotations

import logging
from pathlib import Path

import mido
import pytest

from melody_features import features as F
from melody_features.core.representations import Melody
from melody_features.io.midi import (
    TrackSelectionError,
    extract_key_signatures_from_midi,
    import_midi,
    list_midi_files,
    load_midi,
)
from melody_features.utils.validation import _check_is_monophonic

FIXTURES = Path(__file__).parent / "fixtures" / "midi"
SCALE = [60, 62, 64, 65, 67, 69, 71, 72]


def _tempo_change_file(path, ticks_per_beat, tempi, notes_per_tempo=2):
    """One quarter note per note, with a tempo change after each group."""
    mid = mido.MidiFile(ticks_per_beat=ticks_per_beat)
    track = mido.MidiTrack()
    mid.tracks.append(track)
    pitch = 60
    for tempo in tempi:
        track.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(tempo)))
        for _ in range(notes_per_tempo):
            track.append(mido.Message("note_on", note=pitch, velocity=80))
            track.append(mido.Message("note_off", note=pitch, time=ticks_per_beat))
            pitch += 1
    mid.save(str(path))


@pytest.mark.parametrize("ticks_per_beat", [96, 480, 960])
def test_successive_tempo_changes_are_in_seconds(tmp_path, ticks_per_beat):
    path = tmp_path / "tempi.mid"
    _tempo_change_file(path, ticks_per_beat, [120, 60, 90])
    melody = load_midi(path)
    # Two quarter notes at 120 BPM take 1 s, then two at 60 BPM take 2 s.
    # 90 BPM is stored as a whole number of microseconds per beat.
    times = [float(t) for t, _ in melody.tempo_changes]
    bpms = [float(b) for _, b in melody.tempo_changes]
    assert times == pytest.approx([0.0, 1.0, 3.0])
    assert bpms == pytest.approx([120.0, 60.0, 90.0], rel=1e-6)
    assert melody.starts == pytest.approx([0.0, 0.5, 1.0, 2.0, 3.0, 3.0 + 2 / 3])


def test_imported_tempo_map_matches_hand_built_melody(tmp_path):
    path = tmp_path / "tempi.mid"
    _tempo_change_file(path, 480, [120, 60], notes_per_tempo=4)
    imported = load_midi(path)
    built = Melody.from_notes(
        imported.pitches,
        imported.starts,
        imported.ends,
        tempo=120,
        tempo_changes=[(0.0, 120.0), (2.0, 60.0)],
    )
    for name in ("tempo_variability", "mean_tempo"):
        a = F._invoke_feature(getattr(F, name), imported)
        b = F._invoke_feature(getattr(F, name), built)
        assert a == pytest.approx(b), name


def test_beat_positions_follow_the_tempo_map():
    # Sixteen quarter notes: eight at 120 BPM, then eight at 60 BPM (#36).
    melody = load_midi(FIXTURES / "tempo_change.mid")
    assert melody.beat_starts == pytest.approx(list(range(16)))
    assert melody.beat_ends == pytest.approx(list(range(1, 17)))


def test_beat_positions_at_a_constant_tempo():
    melody = Melody.from_notes([60, 62], [0.0, 0.75], [0.5, 1.5], tempo=90)
    assert melody.beat_starts == pytest.approx([0.0, 1.125])
    assert melody.beat_ends == pytest.approx([0.75, 2.25])


def test_drum_track_is_skipped_without_warning(caplog):
    with caplog.at_level(logging.WARNING, logger="melody_features"):
        melody = load_midi(FIXTURES / "multitrack_drums_first.mid")
    assert melody.pitches == SCALE
    assert "pitched tracks" not in caplog.text


def test_track_can_be_chosen_by_index():
    assert load_midi(FIXTURES / "multitrack_bass_first.mid", track=0).pitches == [36] * 4
    assert load_midi(FIXTURES / "multitrack_bass_first.mid", track=1).pitches == SCALE


def test_track_can_be_chosen_by_name(tmp_path):
    import pretty_midi

    midi = pretty_midi.PrettyMIDI()
    for name, pitch in [("Lead", 72), ("Counter", 60)]:
        inst = pretty_midi.Instrument(0, name=name)
        inst.notes = [pretty_midi.Note(80, pitch, i, i + 1) for i in range(2)]
        midi.instruments.append(inst)
    midi.write(str(tmp_path / "named.mid"))
    assert load_midi(tmp_path / "named.mid", track="Counter").pitches == [60, 60]


@pytest.mark.parametrize("track", [5, "Missing"])
def test_unknown_track_raises(track):
    with pytest.raises(TrackSelectionError):
        load_midi(FIXTURES / "multitrack_bass_first.mid", track=track)


# --- #37: note order, legato overlaps and validation ------------------------


def _write_notes(path, notes, ticks_per_beat=480):
    """Write (pitch, start_tick, end_tick) notes to one track at 120 BPM."""
    events = []
    for pitch, start, end in notes:
        events.append((start, 1, mido.Message("note_on", note=pitch, velocity=80)))
        events.append((end, 0, mido.Message("note_off", note=pitch)))
    track = mido.MidiTrack()
    now = 0
    for tick, _, message in sorted(events, key=lambda e: (e[0], e[1])):
        track.append(message.copy(time=tick - now))
        now = tick
    mid = mido.MidiFile(ticks_per_beat=ticks_per_beat)
    mid.tracks.append(track)
    mid.save(str(path))


def test_notes_are_sorted_by_onset(tmp_path):
    # A long first note ends after the short second one, so pretty_midi
    # (which orders by note-off) would list the second note first.
    _write_notes(tmp_path / "a.mid", [(60, 0, 960), (62, 480, 600), (64, 960, 1440)])
    melody = load_midi(tmp_path / "a.mid", max_legato_overlap=0)
    assert melody.pitches == [60, 62, 64]
    assert melody.starts == sorted(melody.starts)


def test_legato_overlaps_are_trimmed_on_import():
    melody = load_midi(FIXTURES / "legato_overlap.mid")
    assert melody.pitches == SCALE
    assert all(end == start for end, start in zip(melody.ends, melody.starts[1:]))
    assert _check_is_monophonic(melody)


def test_legato_trimming_can_be_turned_off():
    melody = load_midi(FIXTURES / "legato_overlap.mid", max_legato_overlap=0)
    assert any(end > start for end, start in zip(melody.ends, melody.starts[1:]))
    assert _check_is_monophonic(melody) is False


def test_overlaps_longer_than_the_threshold_are_kept(tmp_path):
    # Each note runs a quarter note into the next: real polyphony.
    _write_notes(tmp_path / "a.mid", [(60, 0, 960), (62, 480, 1440), (64, 960, 1920)])
    melody = load_midi(tmp_path / "a.mid")
    assert not _check_is_monophonic(melody)


def test_small_overlap_in_a_hand_built_melody_is_monophonic():
    # 0.02 s at 120 BPM is 0.04 quarter notes.
    melody = Melody.from_notes([60, 62], [0.0, 0.5], [0.52, 1.0], tempo=120)
    assert _check_is_monophonic(melody)
    # The overlap is trimmed, not just tolerated, so features never see it.
    assert melody.ends == [0.5, 1.0]


def test_unsorted_dict_melody_is_sorted_and_trimmed():
    melody = Melody(
        {"pitches": [62, 60], "starts": [0.5, 0.0], "ends": [1.0, 0.53], "tempo": 120}
    )
    assert melody.pitches == [60, 62]
    assert melody.starts == [0.0, 0.5]
    assert melody.ends == [0.5, 1.0]
    assert _check_is_monophonic(melody)


def test_dict_melody_with_trimming_off_keeps_the_overlap():
    melody = Melody(
        {
            "pitches": [60, 62],
            "starts": [0.0, 0.5],
            "ends": [0.53, 1.0],
            "tempo": 120,
            "max_legato_overlap": 0,
        }
    )
    assert melody.ends == [0.53, 1.0]
    assert not _check_is_monophonic(melody)


def test_tempo_changes_at_the_same_time_use_the_last():
    from melody_features.core.representations import seconds_to_quarter_notes

    assert seconds_to_quarter_notes([3.0], [(0.0, 120), (2.0, 90), (2.0, 60)]) == [5.0]


@pytest.mark.parametrize("track", [1.0, True, [0]])
def test_track_must_be_an_int_or_a_name(track):
    with pytest.raises(TrackSelectionError):
        import_midi(str(FIXTURES / "legato_overlap.mid"), track=track)


def test_unreadable_time_signature_string_falls_back_to_four_four():
    melody = Melody({"pitches": [60], "starts": [0.0], "ends": [0.5], "time_signature": "C"})
    assert melody.meter == (4, 4)


def test_notes_starting_together_are_polyphonic():
    melody = Melody(
        {"pitches": [60, 64], "starts": [0.0, 0.0], "ends": [0.05, 0.05], "tempo": 120}
    )
    assert not _check_is_monophonic(melody)


@pytest.mark.parametrize(
    "pitches, starts, ends, kwargs",
    [
        ([60, 62], [0.5, 0.0], [1.0, 0.5], {}),  # onsets out of order
        ([60, 62], [0.0, 0.5], [0.5, 0.5], {}),  # zero duration
        ([60], [-0.5], [0.5], {}),  # starts before 0
        ([60, 128], [0.0, 0.5], [0.5, 1.0], {}),  # pitch above 127
        ([60, 62], [0.0, 0.5], [0.5, 1.0], {"tempo": -60}),
        ([60, 62], [0.0, 0.5], [0.5, 1.0], {"tempo_changes": [(0.0, 120), (0.5, 0)]}),
        ([60, 62], [0.0, 0.5], [0.5, 1.0], {"time_signature": "3-4"}),
        ([60, 62], [0.0, 0.5], [0.5, 1.0], {"time_signature": "3/5"}),
        ([60, 62], [0.0, 0.5], [0.5, 1.0], {"time_signature": "0/4"}),
    ],
)
def test_invalid_note_data_is_rejected(pitches, starts, ends, kwargs):
    with pytest.raises(ValueError):
        Melody.from_notes(pitches, starts, ends, **kwargs)


# --- #13: key signatures ----------------------------------------------------

MAJOR = {"Cb": -7, "Gb": -6, "Db": -5, "Ab": -4, "Eb": -3, "Bb": -2, "F": -1, "C": 0,
         "G": 1, "D": 2, "A": 3, "E": 4, "B": 5, "F#": 6, "C#": 7}
MINOR = {"Abm": -7, "Ebm": -6, "Bbm": -5, "Fm": -4, "Cm": -3, "Gm": -2, "Dm": -1, "Am": 0,
         "Em": 1, "Bm": 2, "F#m": 3, "C#m": 4, "G#m": 5, "D#m": 6, "A#m": 7}


@pytest.mark.parametrize("key, fifths", [*MAJOR.items(), *MINOR.items()])
def test_every_key_signature_has_its_own_fifths(tmp_path, key, fifths):
    mid = mido.MidiFile()
    mid.tracks.append(mido.MidiTrack([mido.MetaMessage("key_signature", key=key)]))
    mid.save(str(tmp_path / "k.mid"))
    info = extract_key_signatures_from_midi(str(tmp_path / "k.mid"))
    assert info["fifths"] == fifths
    assert info["mode"] == (-1 if key.endswith("m") else 1)


# --- #14 and #15: meter -----------------------------------------------------


def test_changing_meter_proportion_is_read_from_import():
    melody = load_midi(FIXTURES / "meter_change.mid")
    assert 0.0 < melody.proportion_of_time_in_first_meter < 1.0


def test_legacy_metric_stability_key_is_still_read():
    melody = Melody(
        {
            "pitches": [60],
            "starts": [0.0],
            "ends": [1.0],
            "time_signature_info": {"first_time_signature": (3, 4), "metric_stability": 0.5},
        }
    )
    assert melody.proportion_of_time_in_first_meter == 0.5


@pytest.mark.parametrize("signature, meter", [("3/4", (3, 4)), ("6/8", (6, 8)), ("4/4", (4, 4))])
def test_constructor_time_signature_matches_an_import(signature, meter):
    melody = Melody.from_notes([60, 62], [0, 0.5], [0.5, 1.0], time_signature=signature)
    assert melody.meter == meter
    assert melody.time_signatures == [(0.0, *meter)]
    assert melody.proportion_of_time_in_first_meter == 1.0


def test_constructor_meter_matches_the_imported_file():
    imported = load_midi(FIXTURES / "meter_3_4.mid")
    built = Melody.from_notes(
        imported.pitches, imported.starts, imported.ends, tempo=imported.tempo, time_signature="3/4"
    )
    assert built.meter == imported.meter
    assert built.proportion_of_time_in_first_meter == imported.proportion_of_time_in_first_meter


def test_legacy_time_signature_string_is_read():
    melody = Melody({"pitches": [60], "starts": [0.0], "ends": [1.0], "time_signature": "6/8"})
    assert melody.meter == (6, 8)


# --- #30 and #38: tempo -----------------------------------------------------


def test_default_tempo_is_120_everywhere():
    assert Melody.from_notes([60], [0.0], [0.5]).tempo == 120
    assert Melody({"pitches": [60], "starts": [0.0], "ends": [0.5]}).tempo == 120


def test_tempo_override_replaces_the_tempo_map_and_survives_a_rebuild():
    original = load_midi(FIXTURES / "tempo_change.mid")
    overridden = Melody(original.midi_data, tempo=90)
    assert overridden.tempo_changes == [(0.0, 90)]
    rebuilt = Melody(overridden.midi_data)
    assert (rebuilt.tempo, rebuilt.tempo_changes) == (90, [(0.0, 90)])
    # The original is untouched.
    assert len(original.tempo_changes) == 2


def test_passing_the_same_tempo_keeps_the_tempo_map():
    original = load_midi(FIXTURES / "tempo_change.mid")
    assert Melody(original.midi_data, tempo=original.tempo).tempo_changes == original.tempo_changes


# --- #33: file discovery ----------------------------------------------------


def _one_note_file(path):
    _write_notes(path, [(60, 0, 480)])


def test_discovery_matches_extensions_in_any_case(tmp_path):
    for name in ["a.mid", "b.MID", "c.Midi", "d.MIDI", "notes.txt", "e.mid.bak"]:
        _one_note_file(tmp_path / name)
    names = [Path(p).name for p in list_midi_files(tmp_path)]
    assert names == ["a.mid", "b.MID", "c.Midi", "d.MIDI"]


def test_recursive_discovery_matches_extensions_in_any_case(tmp_path):
    (tmp_path / "sub").mkdir()
    _one_note_file(tmp_path / "top.MID")
    _one_note_file(tmp_path / "sub" / "deep.MIDI")
    assert [Path(p).name for p in list_midi_files(tmp_path)] == ["top.MID"]
    assert sorted(Path(p).name for p in list_midi_files(tmp_path, recursive=True)) == [
        "deep.MIDI",
        "top.MID",
    ]


def test_idyom_input_is_the_analysed_track_not_the_source_file():
    import glob

    from melody_features.idyom.runners import _melody_idyom_input_directory

    melody = load_midi(FIXTURES / "multitrack_bass_first.mid", track=1)
    directory, cleanup = _melody_idyom_input_directory(melody)
    try:
        (written,) = glob.glob(f"{directory}/*")
        assert len(mido.MidiFile(written).tracks) == 1
        rebuilt = Melody(import_midi(written))
        assert rebuilt.pitches == melody.pitches
        assert rebuilt.meter == melody.meter
        assert rebuilt.key_signature == melody.key_signature
    finally:
        import shutil

        for path in cleanup:
            shutil.rmtree(path, ignore_errors=True)


def test_empty_tempo_map_uses_the_melody_tempo():
    melody = Melody(
        {"pitches": [60, 62], "starts": [0.0, 1.0], "ends": [1.0, 2.0], "tempo": 60, "tempo_changes": []}
    )
    assert melody.beat_starts == [0.0, 1.0]
