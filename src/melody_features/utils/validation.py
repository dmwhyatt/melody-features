"""Validation helpers shared by pipeline modules."""

from ..core.representations import (
    MAX_LEGATO_OVERLAP,
    Melody,
    trim_legato_overlaps,
)

__all__ = ["MAX_LEGATO_OVERLAP", "trim_legato_overlaps", "_check_is_monophonic"]


def _check_is_monophonic(melody: Melody) -> bool:
    """Return whether no two notes sound together.

    `Melody` keeps its notes in onset order with legato overlaps (up to
    `melody.max_legato_overlap` quarter notes) already trimmed, so any
    remaining overlap, or two notes that start together, is polyphony.
    """
    starts, beat_starts, beat_ends = melody.starts, melody.beat_starts, melody.beat_ends
    for i in range(1, len(starts)):
        if starts[i] <= starts[i - 1] or beat_ends[i - 1] > beat_starts[i]:
            return False
    return True
