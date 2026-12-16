"""Metre feature definitions."""

import numpy as np

from ..feature_decorators import jsymbolic, metre, midi_toolbox, novel, rhythm, simile
from ..algorithms.meter_estimation import (
    _beat_onsets_and_durations,
    _onset_mod_meter,
    duration_accent as _duration_accent,
    estimate_meter as _estimate_meter,
    melodic_accent as _melodic_accent,
    metric_hierarchy as _metric_hierarchy,
)
from ..core.representations import Melody


__all__ = [
    "metric_hierarchy",
    "meter_accent",
    "meter_numerator",
    "meter_denominator",
    "proportion_of_time_in_first_meter",
    "number_of_unique_time_signatures",
    "syncopation",
    "syncopicity",
]


@rhythm
@metre
@midi_toolbox
def metric_hierarchy(melody: Melody) -> list[int]:
    """Metric hierarchy values for each note, indicating the strength of each note
    position within the known or estimated meter. Higher values indicate stronger
    metric positions (e.g., downbeat = 5, beat = 4, half-beat = 3, etc.).

    Implementation based on MIDI toolbox metrichierarchy.m.
    """
    return _metric_hierarchy(
        melody.starts,
        melody.ends,
        tempo=melody.tempo,
        pitches=melody.pitches,
        tempo_changes=melody.tempo_changes,
    )

def _meter_accent_mean(melody: Melody) -> float:
    """`meteraccent.m` synchrony (float, unrounded)."""
    hierarchy_values = metric_hierarchy(melody)
    if not hierarchy_values:
        return 0.0
    melodic_accents = _melodic_accent(melody.pitches)
    durational_accents = _duration_accent(melody.starts, melody.ends)
    n = min(len(hierarchy_values), len(melodic_accents), len(durational_accents))
    if n == 0:
        return 0.0
    products = [
        h * m * d
        for h, m, d in zip(
            hierarchy_values[:n], melodic_accents[:n], durational_accents[:n]
        )
    ]
    return float(-1.0 * np.mean(products))

@rhythm
@metre
@midi_toolbox
def meter_accent(melody: Melody) -> float:
    """Phenomenal accent synchrony measure, calculated as the negative mean of
    the product of metric hierarchy, melodic accent, and durational accent
    for each note. Higher values indicate stronger accent synchrony.

    Implementation based on MIDI toolbox meteraccent.m.
    """
    return _meter_accent_mean(melody)

@jsymbolic
@rhythm
@metre
def meter_numerator(melody: Melody) -> int:
    """The numerator of the melody's active time signature.

    For a time signature written as `numerator/denominator`, the numerator is
    the number of beats in each notated bar. If a melody contains meter changes,
    this returns the meter stored on the melody object as its primary meter.

    Returns
    -------
    int
        The numerator of the notated meter.
    """
    return melody.meter[0]

@jsymbolic
@rhythm
@metre
def meter_denominator(melody: Melody) -> int:
    """The denominator of the melody's active time signature.

    For a time signature written as `numerator/denominator`, the denominator
    gives the note value that represents one beat: for example, `4` means a
    quarter-note beat and `8` means an eighth-note beat.

    Returns
    -------
    int
        The denominator of the notated meter.
    """
    return melody.meter[1]

@novel
@rhythm
@metre
def proportion_of_time_in_first_meter(melody: Melody) -> float:
    """The proportion of the melody's duration spent in its first time signature.

    The numerator and denominator of the first encountered time signature define
    the initial meter. This feature reports the fraction of total melody duration
    before any subsequent meter change. Melodies with no meter change therefore
    return `1.0`.

    Parameters
    ----------
    melody : Melody
        The melody to analyze

    Returns
    -------
    float
        The proportion of time spent in the first time signature.
    """
    return melody.proportion_of_time_in_first_meter

@jsymbolic
@rhythm
@metre
def number_of_unique_time_signatures(melody: Melody) -> int:
    """
    The number of unique time signatures in the melody.
    
    Parameters
    ----------
    melody : Melody
        The melody to analyze
        
    Returns
    -------
    int
        The number of unique time signatures in the melody.
    
    Note
    -----
    This feature is named `Metrical Diversity` in jSymbolic.
    """
    return len({(numerator, denominator) for _, numerator, denominator in melody.time_signatures})

def _grid_level(k: int, meter_length: int) -> int:
    """Metric hierarchy of the ``k``-th 32nd-note grid point after a downbeat.

    The same levels as ``metrichierarchy.m``: 5 on the downbeat, 4 on a beat,
    3 on an eighth, 2 on a sixteenth, 1 on a thirty-second.
    """
    return (
        1
        + (k % 2 == 0)
        + (k % 4 == 0)
        + (k % 8 == 0)
        + (k % (8 * meter_length) == 0)
    )


@novel
@rhythm
@metre
def syncopation(melody: Melody) -> float:
    """
    Calculate the mean `syncopation` value based on the Longuet-Higgins and Lee (1984) model.

    Each metrical position has a weight: 0 on the downbeat, -1 on a beat, -2
    on an eighth, -3 on a sixteenth and -4 on a thirty-second, taken from
    :func:`metric_hierarchy` (weight = hierarchy - 5). A syncopation is a
    sounded note followed, before the next onset, by a rest or by the note's
    own continuation (a tied note) on a position with a higher weight than the
    note's. Its value is that weight minus the note's weight, using the
    strongest such position. For the last note, the positions it sounds
    through count.

    Parameters
    ----------
    melody : Melody
        The melody to analyze

    Returns
    -------
    float
        The mean syncopation value across all syncopation events (0.0 if no syncopation)

    Citation
    --------
    Longuet-Higgins & Lee (1984)
    """
    n_notes = len(melody.starts)
    if n_notes < 2:
        return 0.0

    timing = dict(
        tempo=melody.tempo, pitches=melody.pitches, tempo_changes=melody.tempo_changes
    )
    hierarchy_values = _metric_hierarchy(melody.starts, melody.ends, **timing)
    if not hierarchy_values or len(hierarchy_values) != n_notes:
        return 0.0

    # Each onset's position within the bar, in quarter notes, as
    # `metric_hierarchy` places it, and the meter it uses.
    positions = _onset_mod_meter(melody.starts, melody.ends, **timing)
    meter_length = int(_estimate_meter(melody.starts, melody.ends, use_optimal=False, **timing))
    onsets, durations, _ = _beat_onsets_and_durations(
        melody.starts, melody.ends, tempo=melody.tempo, tempo_changes=melody.tempo_changes
    )

    syncopation_values = []
    for i in range(n_notes):
        if hierarchy_values[i] <= 0:
            # Off the 32nd-note grid (triplets, unquantised timing): the note
            # has no place in the hierarchy, so it cannot be syncopated against it.
            continue
        if i + 1 < n_notes:
            span = float(onsets[i + 1] - onsets[i])
        else:
            span = float(durations[i])
        start = float(positions[i])
        # 32nd-note grid points strictly after the onset and before the next one.
        first = int(np.floor(start * 8 + 1e-6)) + 1
        last = int(np.ceil((start + span) * 8 - 1e-6)) - 1
        if last < first:
            continue
        strongest = max(_grid_level(k, meter_length) for k in range(first, last + 1))
        # Weights are hierarchy - 5, so their difference is the hierarchy difference.
        syncopation_value = strongest - hierarchy_values[i]
        if syncopation_value > 0:
            syncopation_values.append(syncopation_value)

    if not syncopation_values:
        return 0.0

    return float(np.mean(syncopation_values))

@simile
@rhythm
@metre
def syncopicity(melody: Melody) -> float:
    """
    Calculates the sum `syncopicity` of a melody across metric levels.
    Syncopicity measures the degree to which notes occur off the main metrical grid
    but are long enough to span across metric boundaries. This calculates syncopations at 
    four metric levels:

    1) Half bar level
    2) Beat level  
    3) First subdivision (half-beat)
    4) Second subdivision (quarter-beat)
    
    An event is considered syncopated at a given level if:

    1) It does not fall on a grid point of this level
    2) It falls on a grid point of the next lower level
    3) It lasts beyond the next lower level's time unit: its inter-onset
       interval does, or for the last note, its sounding duration (#38)

    Positions are measured in quarter notes under the tempo map (#36), from
    the first downbeat: time 0, or the end of the pickup when the melody has
    an ``anacrusis`` (#38). MIDI files do not record an anacrusis, so pass it
    to ``load_midi`` or ``Melody.from_notes``.

    Parameters
    ----------
    melody : Melody
        The melody to analyze

    Returns
    -------
    float
        Sum of per-level syncopation proportions across tested levels (half-bar,
        beat, and first subdivision). Each level contributes
        `syncopation_count / number_of_notes`, so this is not a raw event count.

    Note
    ----
    Grid durations are derived from the melody's initial meter and therefore
    assume a constant meter over the analyzed passage.
    """
    if not melody.starts or len(melody.starts) < 2:
        return 0.0

    numerator, denominator = melody.meter
    beat_duration = 4.0 / denominator  # quarter notes
    measure_duration = numerator * beat_duration

    levels = [
        measure_duration / 2.0,  # Half bar
        beat_duration,           # Beat
        beat_duration / 2.0,     # First subdivision
        beat_duration / 4.0      # Second subdivision
    ]

    # Measured from the first downbeat, so a pickup sits before 0 and wraps
    # to the end of the previous bar.
    downbeat = melody.anacrusis
    starts = [start - downbeat for start in melody.beat_starts]
    ends = [end - downbeat for end in melody.beat_ends]
    n_notes = len(starts)
    # How long each note lasts before the next onset; the last note has no
    # next onset, so its own duration is used.
    spans = [starts[i + 1] - starts[i] for i in range(n_notes - 1)]
    spans.append(ends[-1] - starts[-1])

    # 0.01 s at 120 BPM, the tolerance this feature has always used.
    tolerance = 0.02
    total_syncopicity = 0.0
    for level_idx in range(len(levels) - 1):
        level_duration = levels[level_idx]
        next_lower_duration = levels[level_idx + 1]

        syncopation_count = 0
        for note_idx, start in enumerate(starts):
            position_in_level = start % level_duration
            if position_in_level < tolerance or position_in_level > (level_duration - tolerance):
                continue

            position_in_lower = start % next_lower_duration
            on_lower_grid = position_in_lower < tolerance or position_in_lower > (next_lower_duration - tolerance)
            if not on_lower_grid:
                continue

            if spans[note_idx] > (next_lower_duration + tolerance):
                syncopation_count += 1

        total_syncopicity += syncopation_count / n_notes

    return float(total_syncopicity)
