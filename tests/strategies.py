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
