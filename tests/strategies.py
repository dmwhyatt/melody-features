"""Hypothesis strategies shared by the property tests."""

from __future__ import annotations

from hypothesis import strategies as st


@st.composite
def melodies(draw, min_notes=1, max_notes=30, min_pitch=0, max_pitch=127):
    """Simple monophonic melodies on an eighth-note grid, rests included.

    Returns a dict that ``Melody.from_notes(**melody)`` accepts. Times are in
    quarter notes at 60 BPM, so seconds and quarter notes coincide; use
    ``at_tempo`` to render the same notation at another tempo. Every note
    has a positive duration and no two notes overlap.
    """
    notes = draw(
        st.lists(
            st.tuples(
                st.integers(min_pitch, max_pitch),  # MIDI pitch
                st.integers(1, 8),  # duration, in eighth notes
                st.integers(0, 4),  # following rest, in eighth notes
            ),
            min_size=min_notes,
            max_size=max_notes,
        )
    )
    pitches, starts, ends = [], [], []
    time = 0
    for pitch, duration, rest in notes:
        pitches.append(pitch)
        starts.append(time / 2)
        ends.append((time + duration) / 2)
        time += duration + rest
    return dict(pitches=pitches, starts=starts, ends=ends, tempo=60.0)


def at_tempo(melody: dict, bpm: float) -> dict:
    """The same notated melody played at ``bpm`` (input must be at 60 BPM)."""
    scale = 60.0 / bpm
    return dict(
        melody,
        starts=[t * scale for t in melody["starts"]],
        ends=[t * scale for t in melody["ends"]],
        tempo=float(bpm),
    )


@st.composite
def tempo_maps(draw, max_changes=4):
    """A tempo map in notation: ``[(quarter_note_position, bpm), ...]`` from 0.

    Changes fall on the eighth-note grid of ``melodies``. Tempi are powers of
    two times 60 BPM, so that note times in seconds are exact: with other
    tempi, rounding moves a duration that sits exactly on a rhythmic-value bin
    edge (2.5 quarter notes, say) to either side, which is not what is tested.
    """
    bpms = st.sampled_from([30.0, 60.0, 120.0, 240.0])
    positions = draw(st.lists(st.integers(1, 120), max_size=max_changes, unique=True))
    return [(0.0, draw(bpms))] + [(p / 2, draw(bpms)) for p in sorted(positions)]


def with_tempo_map(melody: dict, tempo_map: list[tuple[float, float]]) -> dict:
    """The same notated melody played with a tempo map (input must be at 60 BPM).

    ``tempo_map`` gives ``(quarter_note_position, bpm)`` pairs, as from
    ``tempo_maps``. Returns note times in seconds and the map in seconds.
    """
    changes_in_seconds = [(0.0, tempo_map[0][1])]
    for (q0, bpm), (q1, _) in zip(tempo_map, tempo_map[1:]):
        changes_in_seconds.append((changes_in_seconds[-1][0] + (q1 - q0) * 60.0 / bpm, tempo_map[len(changes_in_seconds)][1]))

    def to_seconds(q: float) -> float:
        i = max(j for j, (q0, _) in enumerate(tempo_map) if q0 <= q)
        return changes_in_seconds[i][0] + (q - tempo_map[i][0]) * 60.0 / tempo_map[i][1]

    return dict(
        melody,
        starts=[to_seconds(t) for t in melody["starts"]],
        ends=[to_seconds(t) for t in melody["ends"]],
        tempo=tempo_map[0][1],
        tempo_changes=changes_in_seconds,
    )
