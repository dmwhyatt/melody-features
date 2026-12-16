"""Shared helpers for feature definitions."""

import math
from bisect import bisect_right
from collections import Counter
from typing import Optional, Sequence

import numpy as np


class _Undefined:
    """Marks a feature value that is undefined for the melody (#39).

    Features that have no result for a melody (an empty melody, one note, no
    intervals) return their 1.3.4 sentinel (-1, -1.0 or 5.0) wrapped in this
    marker. It is an ``int`` or ``float`` subclass, so it compares, prints and
    computes as the sentinel; ``get_all_features`` reports it as the plain
    sentinel by default and as NaN with ``nan_for_undefined=True``.
    """

    __slots__ = ()

    def __repr__(self) -> str:
        return repr(self.plain())

    def plain(self):
        """The sentinel as a plain int or float."""
        return self._base(self)

    def __reduce__(self):
        return (undefined, (self.plain(),))


class _UndefinedFloat(_Undefined, float):
    __slots__ = ()
    _base = float


class _UndefinedInt(_Undefined, int):
    __slots__ = ()
    _base = int


def undefined(sentinel):
    """``sentinel`` marked as an undefined feature value (see :class:`_Undefined`)."""
    if isinstance(sentinel, bool) or not isinstance(sentinel, (int, float)):
        raise TypeError(f"sentinel must be an int or float, got {sentinel!r}")
    if isinstance(sentinel, int):
        return _UndefinedInt(sentinel)
    return _UndefinedFloat(sentinel)


def is_undefined(value) -> bool:
    """Whether a feature value is an undefined marker from :func:`undefined`."""
    return isinstance(value, _Undefined)


def ioi_from_starts(starts: list[float]) -> list[float]:
    """Inter-onset intervals from consecutive onset times."""
    if len(starts) < 2:
        return []
    return [float(starts[i] - starts[i - 1]) for i in range(1, len(starts))]


def mean_and_std(values: list[float]) -> tuple[float, float]:
    """Sample mean and standard deviation (ddof=1) for a numeric series."""
    if not values:
        return 0.0, 0.0
    mean = float(np.mean(values))
    if len(values) < 2:
        return mean, 0.0
    return mean, float(np.std(values, ddof=1))


def population_mean_and_std(values: list[float]) -> tuple[float, float]:
    """Population mean and standard deviation (MIDI Toolbox `std(x,0)`)."""
    if not values:
        return 0.0, 0.0
    mean = float(np.mean(values))
    if len(values) < 2:
        return mean, 0.0
    return mean, float(np.std(values, ddof=0))


def prevalence_of_mode(values: list) -> float:
    """Proportion of elements equal to the most common value."""
    if not values:
        return 0.0
    _, count = Counter(values).most_common(1)[0]
    return float(count / len(values))


def relative_prevalence_top_two(values: list) -> float:
    """Ratio of second-most-common to most-common relative frequencies."""
    if len(values) < 2:
        return 0.0
    counts = Counter(values)
    if len(counts) < 2:
        return 0.0
    first_freq, second_freq = (
        freq / len(values)
        for _, freq in counts.most_common(2)
    )
    if first_freq == 0.0:
        return 0.0
    return float(second_freq / first_freq)


TempoChanges = Optional[Sequence[tuple[float, float]]]


def tempo_segments(tempo: float = 120.0, tempo_changes: TempoChanges = None) -> list[tuple[float, float]]:
    """The tempo map as sorted ``(time_in_seconds, bpm)`` segments starting at 0.

    Without ``tempo_changes`` the single ``tempo`` applies throughout. The first
    tempo also applies before the first change, as in
    :func:`~melody_features.core.representations.seconds_to_quarter_notes`.
    Changes at the same time keep the last one, and a change to the tempo
    already in force is dropped, so a file that restates its tempo counts as
    having one tempo.
    """
    if not tempo_changes:
        return [(0.0, float(tempo))]
    changes = sorted(((float(t), float(bpm)) for t, bpm in tempo_changes), key=lambda c: c[0])
    if changes[0][0] > 0.0:
        changes.insert(0, (0.0, changes[0][1]))
    segments: list[tuple[float, float]] = []
    for time, bpm in changes:
        if segments and segments[-1][0] == time:
            segments[-1] = (time, bpm)
            if len(segments) > 1 and segments[-2][1] == bpm:
                segments.pop()
        elif not segments or segments[-1][1] != bpm:
            segments.append((time, bpm))
    return segments


def quarter_note_positions(
    times: Sequence[float], tempo: float = 120.0, tempo_changes: TempoChanges = None
) -> list[float]:
    """Times in seconds as quarter notes from 0, following the tempo map (#36).

    This is the conversion that :attr:`Melody.beat_starts` and
    :attr:`Melody.beat_ends` store, for features that take seconds.
    """
    from .core.representations import seconds_to_quarter_notes

    segments = tempo_segments(tempo, tempo_changes)
    if len(segments) == 1:
        quarters_per_second = segments[0][1] / 60.0
        return [float(t) * quarters_per_second for t in times]
    return seconds_to_quarter_notes(list(times), segments)


def quarter_note_ticks(
    times: Sequence[float],
    tempo: float = 120.0,
    ppqn: int = 480,
    tempo_changes: TempoChanges = None,
) -> list[int]:
    """Times in seconds as MIDI ticks (``ppqn`` per quarter note) under the tempo map."""
    segments = tempo_segments(tempo, tempo_changes)
    if len(segments) == 1:
        seconds_per_tick = (60.0 / segments[0][1]) / float(ppqn)
        return [int(round(float(t) / seconds_per_tick)) for t in times]
    return [int(round(q * ppqn)) for q in quarter_note_positions(times, tempo, segments)]


def _get_durations(
    starts: list[float],
    ends: list[float],
    tempo: float = 120.0,
    tempo_changes: TempoChanges = None,
) -> list[float]:
    """Note durations in quarter notes, following the tempo map (#36).

    Parameters
    ----------
    starts : list[float]
        List of note start times (in seconds)
    ends : list[float]
        List of note end times (in seconds)
    tempo : float
        Tempo in BPM, used when ``tempo_changes`` is not given. Default 120.0
    tempo_changes : list[tuple[float, float]], optional
        ``(time_in_seconds, bpm)`` pairs. A note that lies within one tempo
        segment is converted with that segment's tempo; a note that spans a
        change is measured between its quarter-note positions.

    Returns
    -------
    list[float]
        List of durations in quarter notes, or empty list if calculation fails
    """
    if not starts or not ends or len(starts) != len(ends):
        return []
    try:
        segments = tempo_segments(tempo, tempo_changes)
        if len(segments) == 1:
            bpm = segments[0][1]
            return [float(end - start) * (bpm / 60.0) for start, end in zip(starts, ends)]
        change_times = [t for t, _ in segments]
        beat_starts = quarter_note_positions(starts, tempo, segments)
        beat_ends = quarter_note_positions(ends, tempo, segments)
        durations = []
        for start, end, beat_start, beat_end in zip(starts, ends, beat_starts, beat_ends):
            segment = max(bisect_right(change_times, float(start)) - 1, 0)
            next_change = change_times[segment + 1] if segment + 1 < len(segments) else math.inf
            if float(end) <= next_change:
                durations.append(float(end - start) * (segments[segment][1] / 60.0))
            else:
                durations.append(beat_end - beat_start)
        # Converting through the tempo map leaves equal durations a few ulps
        # apart; round so that set(), mode and ratio == 1.0 see them as equal.
        return [round(d, 9) for d in durations]
    except (TypeError, ValueError):
        return []
