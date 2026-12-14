"""Validation helpers shared by pipeline modules."""

from ..core.representations import Melody, seconds_to_quarter_notes

MAX_LEGATO_OVERLAP = 0.125
"""Largest overlap, in quarter notes (a 1/32 note), treated as legato rather
than polyphony (#37)."""


def trim_legato_overlaps(
    starts: list[float],
    ends: list[float],
    tempo_changes: list[tuple[float, float]],
    max_overlap: float = MAX_LEGATO_OVERLAP,
) -> list[float]:
    """Return `ends` with small overlaps into the next note cut back.

    Notes must be sorted by onset. A note that runs past the next onset by at
    most `max_overlap` quarter notes ends at that onset instead. Larger
    overlaps, and notes that start together, are left alone so that
    `_check_is_monophonic` still rejects them.
    """
    beat_starts = seconds_to_quarter_notes(starts, tempo_changes)
    beat_ends = seconds_to_quarter_notes(ends, tempo_changes)
    trimmed = list(ends)
    for i in range(1, len(starts)):
        overlap = beat_ends[i - 1] - beat_starts[i]
        if 0 < overlap <= max_overlap and starts[i] > starts[i - 1]:
            trimmed[i - 1] = starts[i]
    return trimmed


def _check_is_monophonic(melody: Melody, max_overlap: float = MAX_LEGATO_OVERLAP) -> bool:
    """Return whether no two notes sound together.

    Notes are compared in onset order. An overlap of up to `max_overlap`
    quarter notes (legato playing) is allowed; notes that start together are
    not.
    """
    if len(melody.starts) < 2:
        return True

    notes = sorted(zip(melody.starts, melody.beat_starts, melody.beat_ends))
    for (start_a, _, end_a), (start_b, beat_b, _) in zip(notes, notes[1:]):
        if start_b == start_a or end_a - beat_b > max_overlap:
            return False

    return True
