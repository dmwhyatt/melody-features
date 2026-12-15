"""Generate the MIDI files in ``tests/fixtures/midi``.

The files are committed, so tests do not need to run this script. Run it
again only to change or add a fixture:

    python tests/fixtures/make_fixtures.py

Each fixture isolates one input property that the package has handled
incorrectly (see the issue numbers in ``FIXTURES``). All files are written
with ``mido`` so that every byte is under the script's control.
"""

from __future__ import annotations

from pathlib import Path

import mido

OUT = Path(__file__).parent / "midi"
TPB = 480  # ticks per quarter note


def _track(*events):
    track = mido.MidiTrack()
    track.extend(events)
    return track


def _notes(pitches, durations, channel=0, gap=0, first_delay=0):
    """note_on/note_off pairs for a monophonic line.

    ``durations`` are in ticks. ``gap`` ticks of silence follow each note,
    and ``first_delay`` ticks precede the first.
    """
    events = []
    delay = first_delay
    for pitch, dur in zip(pitches, durations):
        events.append(mido.Message("note_on", note=pitch, velocity=80, channel=channel, time=delay))
        events.append(mido.Message("note_off", note=pitch, velocity=0, channel=channel, time=dur))
        delay = gap
    return events


def _legato(pitches, dur, overlap):
    """A line in which each note overlaps the next by ``overlap`` ticks."""
    events = []
    t = 0
    timeline = []
    for i, pitch in enumerate(pitches):
        start = i * dur
        timeline.append((start, "note_on", pitch))
        timeline.append((start + dur + overlap, "note_off", pitch))
    timeline.sort(key=lambda e: (e[0], e[1] == "note_on"))
    for time, kind, pitch in timeline:
        events.append(mido.Message(kind, note=pitch, velocity=80 if kind == "note_on" else 0, time=time - t))
        t = time
    return events


def _save(name, *tracks, tpb=TPB, type_=None):
    mid = mido.MidiFile(ticks_per_beat=tpb, type=type_ if type_ is not None else (1 if len(tracks) > 1 else 0))
    mid.tracks.extend(tracks)
    mid.save(OUT / name)


TWINKLE = [60, 60, 67, 67, 69, 69, 67, 65, 65, 64, 64, 62, 62, 60]
SCALE = [60, 62, 64, 65, 67, 69, 71, 72]
Q = TPB  # quarter note


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for old in OUT.iterdir():
        old.unlink()

    meta = lambda bpm=120, num=4, den=4: [
        mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(bpm)),
        mido.MetaMessage("time_signature", numerator=num, denominator=den),
    ]

    # Plain reference melody: constant tempo, 4/4, no rests.
    _save("twinkle.mid", _track(*meta(), *_notes(TWINKLE, [Q] * 13 + [2 * Q])))

    # #36: 8 quarter notes at 120 BPM, then 8 at 60 BPM. Every note is a
    # notated quarter note.
    events = [mido.MetaMessage("time_signature", numerator=4, denominator=4)]
    for bpm, pitches in ((120, SCALE), (60, SCALE[::-1])):
        events.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(bpm)))
        events.extend(_notes(pitches, [Q] * 8))
    _save("tempo_change.mid", _track(*events))

    # #11: 120 -> 60 BPM after one second, at two tick resolutions.
    for tpb in (480, 96):
        _save(
            f"tempo_change_tpb{tpb}.mid",
            _track(
                mido.MetaMessage("set_tempo", tempo=500000),
                mido.Message("note_on", note=60, velocity=80, time=0),
                mido.Message("note_off", note=60, velocity=0, time=2 * tpb),
                mido.MetaMessage("set_tempo", tempo=1000000),
                mido.Message("note_on", note=62, velocity=80, time=0),
                mido.Message("note_off", note=62, velocity=0, time=tpb),
            ),
            tpb=tpb,
        )

    # #27: a tempo change at ten seconds, nine seconds after the last note ends.
    _save(
        "trailing_tempo_change.mid",
        _track(
            *meta(120),
            *_notes([60, 62], [Q, Q]),
            mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(60), time=18 * Q),
        ),
    )

    # #37: a bass line in the first track, the melody in the second.
    _save(
        "multitrack_bass_first.mid",
        _track(*meta()),
        _track(*_notes([36] * 4, [2 * Q] * 4, channel=1)),
        _track(*_notes(SCALE, [Q] * 8, channel=0)),
    )

    # #37: a drum track (channel 10, index 9) before the melody.
    _save(
        "multitrack_drums_first.mid",
        _track(*meta()),
        _track(*_notes([36, 38, 36, 38] * 2, [Q] * 8, channel=9)),
        _track(*_notes(SCALE, [Q] * 8, channel=0)),
    )

    # #37: legato line, each note overlapping the next by 5 ticks.
    _save("legato_overlap.mid", _track(*meta(), *_legato(SCALE, Q, 5)))

    # A genuinely polyphonic file (two-note chords), which should be rejected.
    chords = []
    for root in (60, 65, 67, 60):
        chords += [
            mido.Message("note_on", note=root, velocity=80, time=0),
            mido.Message("note_on", note=root + 4, velocity=80, time=0),
            mido.Message("note_off", note=root, velocity=0, time=2 * Q),
            mido.Message("note_off", note=root + 4, velocity=0, time=0),
        ]
    _save("polyphonic.mid", _track(*meta(), *chords))

    # #13 / #38: an A natural minor tune with an "Am" key signature.
    a_minor = [69, 71, 72, 74, 76, 74, 72, 71, 69, 67, 69]
    _save(
        "minor_key_a.mid",
        _track(*meta(), mido.MetaMessage("key_signature", key="Am"), *_notes(a_minor, [Q] * 10 + [2 * Q])),
    )

    # #13: C minor signature (three flats).
    c_minor = [60, 62, 63, 65, 67, 68, 70, 72, 67, 63, 60]
    _save(
        "minor_key_c.mid",
        _track(*meta(), mido.MetaMessage("key_signature", key="Cm"), *_notes(c_minor, [Q] * 10 + [2 * Q])),
    )

    # #38: flat major key (B-flat major) for key spelling.
    b_flat = [58, 60, 62, 63, 65, 67, 69, 70]
    _save(
        "flat_key_bb_major.mid",
        _track(*meta(), mido.MetaMessage("key_signature", key="Bb"), *_notes(b_flat, [Q] * 8)),
    )

    # #14 / #15: 3/4 and 6/8 meters.
    waltz = [67, 72, 72, 76, 74, 72, 71, 72, 74, 72]
    _save("meter_3_4.mid", _track(*meta(num=3), *_notes(waltz, [Q, Q, Q, 2 * Q, Q, Q, Q, Q, Q, 3 * Q])))
    e = Q // 2
    jig = [67, 69, 71, 72, 71, 69, 67, 64, 62, 60, 62, 64]
    _save("meter_6_8.mid", _track(*meta(num=6, den=8), *_notes(jig, [e] * 11 + [3 * e])))

    # #14: a change of meter half way through (4/4 then 3/4).
    _save(
        "meter_change.mid",
        _track(
            *meta(),
            *_notes(SCALE[:4], [Q] * 4),
            mido.MetaMessage("time_signature", numerator=3, denominator=4),
            *_notes(SCALE[4:7], [Q] * 3),
        ),
    )

    # #38 (syncopicity, anacrusis): three beats of silence, then a one-beat
    # pickup into the first downbeat of bar 2.
    _save("anacrusis.mid", _track(*meta(), *_notes([67] + SCALE, [Q] * 9, first_delay=3 * Q)))

    # #38 (rest features): quarter-note rests between the first four notes and
    # half-note rests between the last four, with no rest where the groups meet.
    _save("rests.mid", _track(*meta(), *_notes(SCALE[:4], [Q] * 4, gap=Q), *_notes(SCALE[4:], [Q] * 4, gap=2 * Q)))

    # #16: a key signature that arrives one beat after the start.
    _save(
        "key_signature_delayed.mid",
        _track(
            mido.MetaMessage("set_tempo", tempo=500000),
            mido.MetaMessage("key_signature", key="C", time=Q),
            *_notes(SCALE[:3], [Q] * 3),
        ),
    )

    # #21: a melody with a single note.
    _save("one_note.mid", _track(*meta(), *_notes([60], [Q])))

    # #33: upper-case extension.
    _save("upper_case.MIDI", _track(*meta(), *_notes(SCALE, [Q] * 8)))


if __name__ == "__main__":
    main()
