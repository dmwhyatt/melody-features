"""
This module contains a series of algorithms that may be called on different input types
to calculate features. These algorithms are rather more specific than the others implemented
in the rest of the repository, and are placed here for clarity and organization,
since they do not group well with the others.
"""

__author__ = "David Whyatt"

from functools import lru_cache
from typing import Optional

import numpy as np

from ..feature_utils import undefined



def rank_values(values: list[float], descending: bool = False) -> list[float]:
    """Ranks the input values from 1 to n. Ties get the same rank.

    Parameters
    ----------
    values : list[float]
        List of numeric values to rank
    descending : bool, optional
        If True, highest value gets rank 1.
        If False, lowest value gets rank 1.

    Returns
    -------
    list[float]
        List of ranks corresponding to the input values.
        Returns empty list for empty input.

    Raises
    ------
    TypeError
        If any element cannot be converted to float

    Examples
    --------
    >>> rank_values([3, 1, 4, 1, 5])  # Ascending order
    [2.0, 1.0, 3.0, 1.0, 4.0]
    >>> rank_values([3, 1, 4, 1, 5], descending=True)  # Descending order
    [3.0, 4.0, 2.0, 4.0, 1.0]
    >>> rank_values([])  # Empty input
    []
    """
    if not values:
        return []
    try:
        values_array = np.array(values, dtype=float)
    except (TypeError, ValueError) as exc:
        raise TypeError("All elements must be numbers") from exc

    # Get sorting order based on descending flag
    order = -1 if descending else 1

    # Sort values and get unique values
    sorted_vals = np.sort(order * values_array)
    unique_vals = np.unique(sorted_vals)

    # Create rank mapping for each unique value
    rank_map = {}
    for i, val in enumerate(unique_vals, 1):
        rank_map[val] = float(i)

    # Map each value to its rank
    ranks = [rank_map[order * val] for val in values_array]

    return ranks

def n_percent_significant_values(
    values: list[float], threshold: float = 0.09
) -> list[float]:
    """Returns values that appear more than a given proportion of times in the input list.

    Parameters
    ----------
    values : list[float]
        List of numeric values to analyze
    threshold : float, optional
        Minimum proportion (between 0 and 1) required for a value to be considered significant.
        Default is 0.09 (9%)

    Returns
    -------
    list[float]
        List of values that appear more than the threshold proportion of times.
        Returns empty list for empty input.

    Raises
    ------
    TypeError
        If any element cannot be converted to float

    Examples
    --------
    >>> n_percent_significant_values([1, 1, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10])  # >9% threshold
    [1.0]
    >>> n_percent_significant_values([1, 1, 2, 2, 3, 3], threshold=0.3)  # 30% threshold
    [1.0, 2.0, 3.0]
    >>> n_percent_significant_values([])  # Empty input
    []
    """
    if not values:
        return []

    try:
        values_array = np.array(values, dtype=float)
    except (TypeError, ValueError) as exc:
        raise TypeError("All elements must be numbers") from exc

    # Get counts of unique values
    unique, counts = np.unique(values_array, return_counts=True)

    # Calculate proportions
    proportions = counts / len(values_array)

    # Get values that exceed threshold
    significant = [
        float(val) for val, prop in zip(unique, proportions) if prop >= threshold
    ]

    return significant


def circle_of_fifths(pitches: list[float], counts: list[float]) -> dict[int, float]:
    """Reorganizes two lists of pitches and counts according to the circle of fifths pattern.

    Parameters
    ----------
    pitches : list[float]
        List of pitch classes (0-12)
    counts : list[float]
        List of counts corresponding to each pitch class

    Returns
    -------
    dict[int, float]
        Dictionary with counts mapped to pitches reordered according to circle of fifths pattern
        (0,7,2,9,4,11,6,1,8,3,10,5). Empty input returns empty dictionary.

    Raises
    ------
    ValueError
        If any pitch class is not between 0 and 12
        If input lists have different lengths

    Examples
    --------
    >>> circle_of_fifths([0, 4, 7, 9], [1, 2, 3, 2])  # Subset of pitches
    {0: 1.0, 7: 3.0, 9: 2.0, 4: 2.0}
    >>> circle_of_fifths([], [])  # Empty input
    {}
    """
    if not pitches or not counts:
        return {}

    if len(pitches) != len(counts):
        raise ValueError("Input lists must have same length")

    # Validate pitch values
    for pitch in pitches:
        if pitch < 0 or pitch > 12:
            raise ValueError("Pitch classes must be between 0 and 12")

    # Create initial dictionary from inputs
    pitch_counts = {int(p): float(c) for p, c in zip(pitches, counts)}

    # Define circle of fifths order
    fifths_order = [0, 7, 2, 9, 4, 11, 6, 1, 8, 3, 10, 5]

    # Create new dictionary with circle of fifths ordering
    result = {}
    for pitch in fifths_order:
        if pitch in pitch_counts:
            result[pitch] = pitch_counts[pitch]

    return result


_KEY_ROOT_TO_PC = {
    "C": 0,
    "C#": 1,
    "Db": 1,
    "D": 2,
    "D#": 3,
    "Eb": 3,
    "E": 4,
    "Fb": 4,
    "F": 5,
    "E#": 5,
    "F#": 6,
    "Gb": 6,
    "G": 7,
    "G#": 8,
    "Ab": 8,
    "A": 9,
    "A#": 10,
    "Bb": 10,
    "B": 11,
    "Cb": 11,
    "c": 0,
    "c#": 1,
    "db": 1,
    "d": 2,
    "d#": 3,
    "eb": 3,
    "e": 4,
    "fb": 4,
    "f": 5,
    "e#": 5,
    "f#": 6,
    "gb": 6,
    "g": 7,
    "g#": 8,
    "ab": 8,
    "a": 9,
    "a#": 10,
    "bb": 10,
    "b": 11,
    "cb": 11,
}


def _key_root_to_pitch_class(key_root: str) -> int:
    """Map a key root name (e.g. 'Bb', 'F#', 'c') to pitch class 0-11."""
    if key_root in _KEY_ROOT_TO_PC:
        return _KEY_ROOT_TO_PC[key_root]
    lowered = key_root.lower()
    if lowered in _KEY_ROOT_TO_PC:
        return _KEY_ROOT_TO_PC[lowered]
    raise KeyError(key_root)


def _scale_pitch_classes_from_key_string(key_string: str) -> list[int]:
    """Return diatonic pitch classes for a key string like 'Bb major' or 'c minor'."""
    root = _key_root_to_pitch_class(key_string.split()[0])
    if "minor" in key_string.lower():
        return [(root + i) % 12 for i in (0, 2, 3, 5, 7, 8, 10)]
    return [(root + i) % 12 for i in (0, 2, 4, 5, 7, 9, 11)]


# Conventional key spellings: flats for Db, Eb, Ab and Bb major and for
# eb and bb minor, sharps otherwise (#38). Minor keys are lower case.
_MAJOR_KEY_NAMES = ["C", "Db", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]
_MINOR_KEY_NAMES = ["c", "c#", "d", "eb", "e", "f", "f#", "g", "g#", "a", "bb", "b"]

# Krumhansl & Kessler (1982) probe-tone profiles, normalised to sum to 1.
_MAJOR_PROFILE = np.array(
    [6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88]
)
_MINOR_PROFILE = np.array(
    [6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17]
)
_MAJOR_PROFILE = _MAJOR_PROFILE / _MAJOR_PROFILE.sum()
_MINOR_PROFILE = _MINOR_PROFILE / _MINOR_PROFILE.sum()
_ROTATED_MAJOR = np.array([np.roll(_MAJOR_PROFILE, i) for i in range(12)])
_ROTATED_MINOR = np.array([np.roll(_MINOR_PROFILE, i) for i in range(12)])


def pitch_class_distribution(pitch_classes, weights=None) -> np.ndarray:
    """Pitch-class distribution, weighted by `weights` (e.g. durations) if given.

    Without weights each note counts once. Returns 12 zeros for empty input or
    when every weight is zero.
    """
    pitch_classes = np.asarray(pitch_classes, dtype=int).reshape(-1)
    if pitch_classes.size == 0:
        return np.zeros(12)
    if weights is None:
        weights = np.ones(pitch_classes.size)
    weights = np.asarray(weights, dtype=float).reshape(-1)
    if weights.size != pitch_classes.size:
        raise ValueError("weights must have one value per pitch class")
    weights = np.clip(weights, 0.0, None)
    dist = np.bincount(pitch_classes % 12, weights=weights, minlength=12)
    total = dist.sum()
    return dist / total if total > 0 else np.zeros(12)


@lru_cache(maxsize=512)
def _tonality_vector_from_distribution(distribution: tuple) -> tuple:
    """Key correlations for a 12-value pitch-class distribution (cached, #41)."""
    dist = np.asarray(distribution, dtype=float)
    # No notes, or every pitch class equally weighted (e.g. a chromatic run):
    # the correlation is undefined, so every key scores 0.
    if not dist.any() or np.ptp(dist) == 0:
        return tuple(
            [(name + " major", 0.0) for name in _MAJOR_KEY_NAMES]
            + [(name + " minor", 0.0) for name in _MINOR_KEY_NAMES]
        )
    with np.errstate(invalid="ignore", divide="ignore"):
        major = [np.corrcoef(dist, profile)[0, 1] for profile in _ROTATED_MAJOR]
        minor = [np.corrcoef(dist, profile)[0, 1] for profile in _ROTATED_MINOR]
    keys = []
    for i in range(12):
        keys.append((_MAJOR_KEY_NAMES[i] + " major", float(major[i])))
        keys.append((_MINOR_KEY_NAMES[i] + " minor", float(minor[i])))
    return tuple(sorted(keys, key=lambda x: x[1], reverse=True))


def compute_tonality_vector(pitch_classes, weights=None) -> list[tuple[str, float]]:
    """Krumhansl-Schmuckler key correlations for a sequence of pitch classes.

    Parameters
    ----------
    pitch_classes : list or numpy.ndarray
        List or array of pitch classes (0-11)
    weights : list or numpy.ndarray, optional
        One weight per note. Krumhansl (1990) and MIDI Toolbox's `kkkey`
        weight each pitch class by its total duration, so pass note durations
        here. Without weights every note counts once.

    Returns
    -------
    list[tuple[str, float]]
        List of (key, correlation) tuples sorted by correlation value. Major
        keys are capitalised (``"Eb major"``), minor keys are lower case
        (``"f# minor"``). Results are cached per distribution.
    """
    distribution = pitch_class_distribution(pitch_classes, weights)
    return list(_tonality_vector_from_distribution(tuple(distribution.tolist())))


def arpeggiation_proportion(pitch_values: list[float]) -> float:
    """Calculate the proportion of notes in the melody that constitute triadic movement.

    Examines consecutive pitch intervals and counts what proportion match common
    arpeggio intervals like thirds, fifths, octaves etc.

    Parameters
    ----------
    pitch_values : list[float]
        List of pitch values to analyze

    Returns
    -------
    float
        Proportion of intervals that match arpeggio patterns (0.0-1.0).
        Returns -1.0 if input is None, 0.0 if input is empty or has only one value.

    Examples
    --------
    >>> arpeggiation_proportion([60, 64, 67])  # C major triad
    1.0
    >>> arpeggiation_proportion([60, 62, 64])  # Stepwise motion
    0.0
    >>> arpeggiation_proportion([60])  # Single note
    0.0
    >>> arpeggiation_proportion(None)  # Invalid input
    -1.0
    """
    if pitch_values is None:
        return undefined(-1.0)

    # Calculate differences between consecutive pitches
    intervals = []
    for i in range(len(pitch_values) - 1):
        interval = abs(pitch_values[i + 1] - pitch_values[i])
        intervals.append(interval)

    if not intervals:
        return 0.0

    # Count occurrences of specific intervals
    target_intervals = [
        0,  # repeated notes
        3,  # minor thirds
        4,  # major thirds
        7,  # perfect fifths
        10,  # minor sevenths
        11,  # major sevenths
        12,  # octaves
        15,  # minor tenths
        16,  # major tenths
    ]
    # Count how many intervals match our target arpeggio intervals
    matching_intervals = sum(
        1 for interval in intervals if interval in target_intervals
    )
    return float(matching_intervals) / len(intervals)


def chromatic_motion_proportion(pitch_values: list[float]) -> float:
    """Calculate the proportion of melodic intervals that are chromatic.

    Parameters
    ----------
    pitch_values : list[float]
        List of pitch values to analyze

    Returns
    -------
    float
        Proportion of adjacent-note intervals that are chromatic (0.0-1.0).
        Returns -1.0 if input is None, 0.0 if input is empty or has only one value.

    Examples
    --------
    >>> chromatic_motion_proportion([60, 61, 62, 63, 64])  # All semitones
    1.0
    >>> chromatic_motion_proportion([60, 62, 64])  # Stepwise motion
    0.0
    >>> chromatic_motion_proportion([60, 61, 63, 64])  # Mix which includes chromatic motion
    0.666...
    >>> chromatic_motion_proportion([60])  # Single note
    0.0
    >>> chromatic_motion_proportion(None)  # Invalid input
    -1.0
    """
    if pitch_values is None:
        return undefined(-1.0)

    # Calculate differences between consecutive pitches
    intervals = []
    for i in range(len(pitch_values) - 1):
        interval = abs(pitch_values[i + 1] - pitch_values[i])
        intervals.append(interval)

    if not intervals:
        return 0.0

    # Count how many intervals match our target chromatic intervals
    chromatic = sum(1 for interval in intervals if interval == 1)
    return float(chromatic) / len(intervals)


def stepwise_motion_proportion(pitch_values: list[float]) -> float:
    """Calculate the proportion of melodic intervals that are stepwise.

    Parameters
    ----------
    pitch_values : list[float]
        List of pitch values to analyze

    Returns
    -------
    float
        Proportion of adjacent-note intervals that are stepwise (0.0-1.0).
        Returns -1.0 if input is None, 0.0 if input is empty or has only one value.

    Examples
    --------
    >>> stepwise_motion_proportion([60, 61, 62, 63, 64])  # All stepwise
    1.0
    >>> stepwise_motion_proportion([60, 63, 66])  # No stepwise motion
    0.0
    >>> stepwise_motion_proportion([60, 61, 64, 65])  # Mix which includes stepwise motion
    0.666...
    >>> stepwise_motion_proportion([60])  # Single note
    0.0
    >>> stepwise_motion_proportion(None)  # Invalid input
    -1.0
    """
    if pitch_values is None:
        return undefined(-1.0)

    # Calculate differences between consecutive pitches
    intervals = []
    for i in range(len(pitch_values) - 1):
        interval = abs(pitch_values[i + 1] - pitch_values[i])
        intervals.append(interval)

    if not intervals:
        return 0.0

    # Count how many intervals match our target stepwise intervals
    stepwise = sum(1 for interval in intervals if interval in [1, 2])
    return float(stepwise) / len(intervals)


def repeated_notes_proportion(pitch_values: list[float]) -> float:
    """Calculate the proportion of melodic intervals that are repeated notes.

    Parameters
    ----------
    pitch_values : list[float]
        List of pitch values to analyze

    Returns
    -------
    float
        Proportion of adjacent-note intervals equal to unison (0.0-1.0).
        Returns -1.0 if input is None, 0.0 if input is empty or has only one value.

    Examples
    --------
    >>> repeated_notes_proportion([60, 60, 62, 64])  # One note repeated
    0.333...
    >>> repeated_notes_proportion([60, 60, 60, 60])  # All notes repeated
    1.0
    >>> repeated_notes_proportion([60, 62, 64])  # No repeated notes
    0.0
    >>> repeated_notes_proportion([60])  # Single note
    0.0
    >>> repeated_notes_proportion(None)  # Invalid input
    -1.0
    """
    value = -1.0
    if pitch_values is not None:
        intervals = [
            abs(pitch_values[i + 1] - pitch_values[i])
            for i in range(len(pitch_values) - 1)
        ]
        if intervals:
            repeated = sum(1 for interval in intervals if interval == 0)
            value = float(repeated) / len(intervals)
        else:
            value = 0.0

    return value





def get_duration_ratios(starts: list[float], ends: list[float]) -> list[float]:
    """Calculate duration ratios between subsequent notes.
    
    Based on Steinbeck (1982) as implemented in FANTASTIC toolbox.
    Computes ri = ΔTi / ΔTi+1 where ΔTi is the duration of note i.
    
    Parameters
    ----------
    starts : list[float]
        List of note start times
    ends : list[float]
        List of note end times
        
    Returns
    -------
    list[float]
        List of duration ratios between subsequent notes.
        Returns empty list for melodies with fewer than 2 notes.
        
    Raises
    ------
    TypeError
        If any element cannot be converted to float
        
    Examples
    --------
    >>> get_duration_ratios([0, 1, 2, 3], [1, 2, 3, 4])  # Equal durations
    [1.0, 1.0, 1.0]
    >>> get_duration_ratios([0, 1, 3], [1, 3, 4])  # Varying durations
    [0.5, 2.0]
    >>> get_duration_ratios([0], [1])  # Single note
    []
    """
    if len(starts) < 2 or len(ends) < 2 or len(starts) != len(ends):
        return []
    
    # Calculate durations directly
    try:
        durations = [end - start for start, end in zip(starts, ends)]
    except (TypeError, ValueError):
        return []
    
    if len(durations) < 2:
        return []
    
    # Calculate ratios ri = duration[i] / duration[i+1]
    ratios = []
    for i in range(len(durations) - 1):
        if durations[i + 1] != 0:  # Avoid division by zero
            ratios.append(durations[i] / durations[i + 1])
    
    return ratios


def melodic_embellishment_proportion(
    pitch_values: list[float], note_starts: list[float], note_ends: list[float]
) -> float:
    """Calculate the proportion of notes in the melody that are embellished.

    Identifies embellished notes by checking if they are surrounded by notes that are
    at least a third of their duration.

    Parameters
    ----------
    pitch_values : list[float]
        List of pitch values to analyze
    note_starts : list[float]
        List of note start times
    note_ends : list[float]
        List of note end times

    Returns
    -------
    float
        Proportion of notes that are embellished (0.0-1.0).
        Returns -1.0 if any input is None, 0.0 if fewer than 3 notes.

    Examples
    --------
    >>> melodic_embellishment_proportion([60, 62, 64], [0, 1, 2], [1, 2, 3])  # No embellishment
    0.0
    >>> melodic_embellishment_proportion([60, 62, 64, 66], [0, 0.25, 2, 3], [0.25, 2, 2.25, 4])  # Some embellishment
    0.25
    """
    if any([pitch_values is None, note_starts is None, note_ends is None]):
        return undefined(-1.0)

    # Calculate the duration of each note
    if len(note_starts) != len(note_ends):
        return undefined(-1.0)
    try:
        note_durations = [end - start for start, end in zip(note_starts, note_ends)]
    except (TypeError, ValueError):
        return undefined(-1.0)
    # Count embellished notes (notes surrounded by shorter notes)
    embellished = 0
    for i in range(1, len(note_durations) - 1):
        if (
            note_durations[i - 1] < note_durations[i] / 3
            and note_durations[i + 1] < note_durations[i] / 3
        ):
            embellished += 1

    # Calculate proportion of embellished notes
    if len(note_durations) > 2:  # Need at least 3 notes to have embellishment
        return float(embellished) / len(note_durations)
    return 0.0


def _scale_step(previous: int, current: int, scale: list[int]) -> int:
    """Direction of a step between adjacent scale degrees, or 0 if not a step.

    Both pitches must be in `scale`, be adjacent degrees, and lie in adjacent
    positions in the same register: the actual interval must equal the distance
    between the two degrees, so 60 -> 74 (C to D an octave up) is a leap, not a
    step (#26). Steps across the octave boundary (B -> C) are recognised.
    """
    prev_pc = previous % 12
    curr_pc = current % 12
    if prev_pc not in scale or curr_pc not in scale:
        return 0
    degree_change = (scale.index(curr_pc) - scale.index(prev_pc)) % len(scale)
    interval = current - previous
    if degree_change == 1 and interval == (curr_pc - prev_pc) % 12:
        return 1
    if degree_change == len(scale) - 1 and interval == -((prev_pc - curr_pc) % 12):
        return -1
    return 0


def longest_monotonic_conjunct_scalar_passage(
    pitches: list[int], key_correlations: Optional[list] = None
) -> int:
    """Find the longest sequence of consecutive notes that follow a scale pattern,
    moving in the same direction.

    Parameters
    ----------
    pitches : list[int]
        List of MIDI pitch values
    key_correlations : Optional[list]
        Pre-computed key correlations from compute_tonality_vector.
        If None, will compute them.

    Returns
    -------
    int
        Length of longest monotonic scalar sequence found

    Examples
    --------
    Twinkle Twinkle Little Star is in C major, with a total of 14 notes.
    However, many are repeated notes, which are omitted from the calculation.
    There are 8 notes once the repetitions are removed, 6 of which form a scalic sequence.
    >>> longest_monotonic_conjunct_scalar_passage([60, 60, 67, 67, 69, 69, 67, 65, 65, 64, 64, 62, 62, 60])
    6

    The lick is in D minor, with 4 of 7 notes as conjunct motions
    >>> longest_monotonic_conjunct_scalar_passage([62, 64, 65, 67, 64, 60, 62])
    4

    C major scale (one octave) scores 8
    >>> longest_monotonic_conjunct_scalar_passage([60, 62, 64, 65, 67, 69, 71, 72])
    8

    >>> # Test case with melody containing a descending scalar passage of length 5
    >>> pitches = [62, 67, 67, 69, 74, 72, 71, 69, 67, 71, 69, 66, 67, 69, 67, 66, 64, 62, 62, 67, 67, 69, 69, 74, 74, 74, 72, 71, 69, 67, 69, 71, 69, 67]
    >>> longest_monotonic_conjunct_scalar_passage(pitches)
    5
    """
    # Remove repeated notes
    deduped = []
    for pitch in pitches:
        if not deduped or pitch != deduped[-1]:
            deduped.append(pitch)

    if key_correlations is None:
        # Get key using KS algorithm
        pitch_classes = [p % 12 for p in deduped]
        key_correlations = compute_tonality_vector(pitch_classes)

    scale = _scale_pitch_classes_from_key_string(key_correlations[0][0])

    if len(pitches) < 3:
        return 0

    if len(deduped) < 3:
        return 0

    # Find longest monotonic scalar sequence
    longest_sequence = 1
    current_sequence = 1
    direction = None

    for i in range(1, len(deduped)):
        step = _scale_step(deduped[i - 1], deduped[i], scale)
        if step == 0:
            current_sequence = 1
            direction = None
            continue
        if direction == step:
            current_sequence += 1
        else:
            current_sequence = 2
            direction = step
        longest_sequence = max(longest_sequence, current_sequence)

    # A lone note is not a passage: report 0, as longest_conjunct_scalar_passage does.
    return longest_sequence if longest_sequence >= 2 else 0


def longest_conjunct_scalar_passage(
    pitches: list[int], key_correlations: Optional[list] = None
) -> int:
    """Find the longest sequence of consecutive notes that follow a scale pattern,
    allowing for changes in direction.

    Parameters
    ----------
    pitches : list[int]
        List of MIDI pitch values
    key_correlations : Optional[list]
        Pre-computed key correlations from compute_tonality_vector.
        If None, will compute them.

    Returns
    -------
    int
        Length of longest scalar sequence found

    Examples
    --------
    >>> longest_conjunct_scalar_passage([60, 60, 67, 67, 69, 69, 67, 65, 65, 64, 64, 62, 62, 60])
    7

    >>> longest_conjunct_scalar_passage([62, 64, 65, 67, 64, 60, 62])
    4
    """
    if len(pitches) < 3:
        return 0

    # Remove repeated notes
    deduped = []
    for pitch in pitches:
        if not deduped or pitch != deduped[-1]:
            deduped.append(pitch)

    if len(deduped) < 3:
        return 0

    if key_correlations is None:
        pitch_classes = [p % 12 for p in deduped]
        key_correlations = compute_tonality_vector(pitch_classes)
    scale = _scale_pitch_classes_from_key_string(key_correlations[0][0])

    # Find longest scalar sequence
    longest_sequence = 1
    current_sequence = 1

    for i in range(1, len(deduped)):
        if _scale_step(deduped[i - 1], deduped[i], scale):
            current_sequence += 1
        else:
            current_sequence = 1
        longest_sequence = max(longest_sequence, current_sequence)

    # A lone note is not a passage: report 0, as the monotonic variant does.
    return longest_sequence if longest_sequence >= 2 else 0


def proportion_conjunct_scalar(
    pitches: list[int], key_correlations: Optional[list] = None
) -> float:
    """Calculate the proportion of notes that form conjunct scalar sequences.

    Parameters
    ----------
    pitches : list[int]
        List of MIDI pitch values
    key_correlations : Optional[list]
        Pre-computed key correlations from compute_tonality_vector.
        If None, will compute them.

    Returns
    -------
    float
        Proportion of notes in conjunct scalar sequences (0.0-1.0)

    Examples
    --------
    >>> proportion_conjunct_scalar([60, 60, 67, 67, 69, 69, 67, 65, 65, 64, 64, 62, 62, 60])
    0.5

    >>> proportion_conjunct_scalar([62, 64, 65, 67, 64, 60, 62])
    0.571...
    """
    if len(pitches) < 3:
        return 0.0

    scalar_length = longest_conjunct_scalar_passage(pitches, key_correlations)
    return scalar_length / len(pitches)


def proportion_scalar(
    pitches: list[int], key_correlations: Optional[list] = None
) -> float:
    """Calculate the proportion of notes that form scalar sequences.

    Parameters
    ----------
    pitches : list[int]
        List of MIDI pitch values
    key_correlations : Optional[list]
        Pre-computed key correlations from compute_tonality_vector.
        If None, will compute them.

    Returns
    -------
    float
        Proportion of notes in scalar sequences (0.0-1.0)

    Examples
    --------
    >>> proportion_scalar([60, 62, 64, 65, 67, 69, 71, 72])
    1.0

    >>> proportion_scalar([62, 64, 65, 67, 64, 60, 62])
    0.571...

    >>> proportion_scalar([60, 62, 64, 65, 67, 68, 71, 72])
    0.625
    """
    if len(pitches) < 3:
        return 0.0

    scalar_length = longest_monotonic_conjunct_scalar_passage(pitches, key_correlations)
    return scalar_length / len(pitches)
