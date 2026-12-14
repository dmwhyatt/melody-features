"""MIDI import: tempo maps (#11, #36) and track selection (#37)."""

from __future__ import annotations

import logging
from pathlib import Path

import mido
import pytest

from melody_features import features as F
from melody_features.io.midi import TrackSelectionError, load_midi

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
    from melody_features.core.representations import Melody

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
    for name in ("tempo_variability", "mean_tempo", "mean_rhythmic_value", "npvi"):
        a = F._invoke_feature(getattr(F, name), imported)
        b = F._invoke_feature(getattr(F, name), built)
        assert a == pytest.approx(b), name


def test_nominal_times_follow_the_tempo_map():
    melody = load_midi(FIXTURES / "tempo_change.mid")
    beats = [t * melody.tempo / 60 for t in melody.nominal_starts]
    assert beats == pytest.approx(list(range(16)))
    assert melody.has_tempo_changes


def test_nominal_times_are_unchanged_without_tempo_changes():
    melody = load_midi(FIXTURES / "twinkle.mid")
    assert not melody.has_tempo_changes
    assert melody.nominal_starts is melody.starts


def test_several_pitched_tracks_warn(caplog):
    with caplog.at_level(logging.WARNING, logger="melody_features"):
        load_midi(FIXTURES / "multitrack_bass_first.mid")
    assert "2 pitched tracks" in caplog.text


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
