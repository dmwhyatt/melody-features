"""Expectation feature definitions."""

from typing import Dict

import numpy as np

from ..algorithms import compute_tonality_vector
from ..feature_decorators import expectation, idyom, jsymbolic, midi_toolbox, pitch, rhythm
from ..algorithms.meter_estimation import melodic_accent as _melodic_accent
from ..algorithms.narmour import (
    closure,
    intervallic_difference,
    narmour_mean,
    proximity,
    registral_direction,
    registral_return,
)
from ..core.representations import Melody
from ..feature_utils import mean_and_std, population_mean_and_std
from ..algorithms.melodic_attraction import melodic_attraction_vector
from ..algorithms.mobility import mobility_vector
from ..utils.stats import finite_values
from ..feature_utils import undefined


__all__ = [
    "narmour_registral_direction",
    "narmour_proximity",
    "narmour_closure",
    "narmour_registral_return",
    "narmour_intervallic_difference",
    "melodic_embellishment",
    "mobility",
    "mean_mobility",
    "mobility_std",
    "melodic_attraction",
    "mean_melodic_attraction",
    "melodic_attraction_std",
    "melodic_accent",
    "mean_melodic_accent",
    "melodic_accent_std",
    "compltrans",
    "pitch_stm_mean_information_content",
    "pitch_ltm_mean_information_content",
    "rhythm_stm_mean_information_content",
    "rhythm_ltm_mean_information_content",
    "get_narmour_features",
]


def _idyom_mean_information_content(melody: Melody, config_key: str) -> float:
    """Delegate to the facade IDyOM infrastructure without an import-time cycle."""
    from melody_features import features as features_module

    return features_module._idyom_mean_information_content(melody, config_key)


def _get_key_distances() -> dict[str, int]:
    """Returns a dictionary mapping key names to their semitone distances from C.
    
    Includes both sharp and flat enharmonic equivalents.

    Returns
    -------
    dict[str, int]
        Dictionary mapping key names (both major and minor) to semitone distances from C.
    """
    return {
        "C": 0,
        "C#": 1, "Db": 1,
        "D": 2,
        "D#": 3, "Eb": 3,
        "E": 4, "Fb": 4,
        "F": 5, "E#": 5,
        "F#": 6, "Gb": 6,
        "G": 7,
        "G#": 8, "Ab": 8,
        "A": 9,
        "A#": 10, "Bb": 10,
        "B": 11, "Cb": 11,
        # Minor keys (lowercase)
        "c": 0,
        "c#": 1, "db": 1,
        "d": 2,
        "d#": 3, "eb": 3,
        "e": 4, "fb": 4,
        "f": 5, "e#": 5,
        "f#": 6, "gb": 6,
        "g": 7,
        "g#": 8, "ab": 8,
        "a": 9,
        "a#": 10, "bb": 10,
        "b": 11, "cb": 11,
    }

@midi_toolbox
@pitch
@expectation
def narmour_registral_direction(pitches: list[int]) -> float:
    """Mean Narmour registral-direction score over the melody.

    Each group of three notes is scored as in MIDI Toolbox's `narmour.m`: an
    implicative interval larger than a tritone scores `1` when the next
    interval changes direction and `-1` when it continues, and `0` otherwise.
    MIDI Toolbox compares the signed interval, so only ascending leaps score.
    The feature is the mean of these scores over every three-note group.

    Melodies with fewer than three notes score `0.0`. Before 1.4.0 this
    feature reported only the final three notes.

    Parameters
    ----------
    pitches : list[int]
        List of MIDI pitch values

    Returns
    -------
    float
        Mean score over all three-note groups

    Citation
    --------
    Narmour (1990); Eerola & Toiviainen (2004), MIDI Toolbox `narmour.m`
    """
    return narmour_mean(pitches, "rd")

@midi_toolbox
@pitch
@expectation
def narmour_proximity(pitches: list[int]) -> float:
    """Mean Narmour proximity over the melody.

    Each group of three notes is scored as in MIDI Toolbox's `narmour.m`,
    which reports the size in semitones of the realised (second) interval:
    smaller values mean more proximate continuations. The feature is the
    mean over every three-note group.

    Melodies with fewer than three notes score `0.0`. Before 1.4.0 this
    feature reported only the final three notes.

    Parameters
    ----------
    pitches : list[int]
        List of MIDI pitch values

    Returns
    -------
    float
        Mean score over all three-note groups

    Citation
    --------
    Narmour (1990); Eerola & Toiviainen (2004), MIDI Toolbox `narmour.m`
    """
    return narmour_mean(pitches, "pr")

@midi_toolbox
@pitch
@expectation
def narmour_closure(pitches: list[int]) -> float:
    """Mean Narmour closure score over the melody.

    Each group of three notes is scored as in MIDI Toolbox's `narmour.m`:
    closure is signalled by a change of direction and by the second interval
    being smaller than the first, giving a score from `0` to `2`. The feature
    is the mean over every three-note group.

    Melodies with fewer than three notes score `0.0`. Before 1.4.0 this
    feature reported only the final three notes.

    Parameters
    ----------
    pitches : list[int]
        List of MIDI pitch values

    Returns
    -------
    float
        Mean score over all three-note groups

    Citation
    --------
    Narmour (1990); Eerola & Toiviainen (2004), MIDI Toolbox `narmour.m`
    """
    return narmour_mean(pitches, "cl")

@midi_toolbox
@pitch
@expectation
def narmour_registral_return(pitches: list[int]) -> float:
    """Mean Narmour registral-return score over the melody.

    Each group of three notes is scored as in MIDI Toolbox's `narmour.m`:
    `1.5` when the third note returns to within two semitones of the first,
    `0` otherwise. The feature is the mean over every three-note group.

    Melodies with fewer than three notes score `0.0`. Before 1.4.0 this
    feature reported only the final three notes.

    Parameters
    ----------
    pitches : list[int]
        List of MIDI pitch values

    Returns
    -------
    float
        Mean score over all three-note groups

    Citation
    --------
    Narmour (1990); Eerola & Toiviainen (2004), MIDI Toolbox `narmour.m`
    """
    return narmour_mean(pitches, "rr")

@midi_toolbox
@pitch
@expectation
def narmour_intervallic_difference(pitches: list[int]) -> float:
    """Mean Narmour intervallic-difference score over the melody.

    Each group of three notes is scored as in MIDI Toolbox's `narmour.m`:
    `1` when a small implicative interval (under a tritone) is followed by
    one of similar size, or a large one by a smaller one, and `0` otherwise.
    MIDI Toolbox compares the signed interval, so every descending
    implicative interval counts as small: [72, 60, 61] scores `0`.
    The feature is the mean over every three-note group.

    Melodies with fewer than three notes score `0.0`. Before 1.4.0 this
    feature reported only the final three notes.

    Parameters
    ----------
    pitches : list[int]
        List of MIDI pitch values

    Returns
    -------
    float
        Mean score over all three-note groups

    Citation
    --------
    Narmour (1990); Eerola & Toiviainen (2004), MIDI Toolbox `narmour.m`
    """
    return narmour_mean(pitches, "id")

def get_narmour_features(melody: Melody) -> Dict:
    """Calculate Narmour's implication-realization features.

    Parameters
    ----------
    melody : Melody
        The melody to analyze as a Melody object

    Returns
    -------
    Dict
        Dictionary containing scores for:
        - Registral direction (0 or 1)
        - Proximity (0-6)
        - Closure (0-2)
        - Registral return (0-3)
        - Intervallic difference (0 or 1)

    Notes
    -----
    Features represent:
    - Registral direction: Large intervals followed by direction change
    - Proximity: Closeness of consecutive pitches
    - Closure: Direction changes and interval size changes
    - Registral return: Return to previous pitch level
    - Intervallic difference: Relationship between consecutive intervals
    """
    pitches = melody.pitches
    return {
        "registral_direction": narmour_registral_direction(pitches),
        "proximity": narmour_proximity(pitches),
        "closure": narmour_closure(pitches),
        "registral_return": narmour_registral_return(pitches),
        "intervallic_difference": narmour_intervallic_difference(pitches),
    }

@jsymbolic
@pitch
@expectation
def melodic_embellishment(
    pitches: list[int], starts: list[float], ends: list[float]
) -> float:
    """The proportion of melodic embellishments in the melody. Melodic embellishments are identified by notes 
    that are surrounded on both sides by notes with durations at least 3 times longer than the central 
    note.

    Parameters
    ----------
    pitches : list[int]
        List of MIDI pitch values
    starts : list[float]
        List of note start times
    ends : list[float]
        List of note end times

    Returns
    -------
    float
        Proportion of notes that are embellishments (0.0-1.0).
        Returns -1.0 if input is None, 0.0 if input is empty.
    """
    if not pitches or not starts or not ends:
        return undefined(-1.0)
    if len(pitches) != len(starts) or len(starts) != len(ends):
        return undefined(-1.0)
    if len(pitches) == 0:
        return 0.0

    durations = [end - start for start, end in zip(starts, ends)]

    embellishment_count = 0
    for i in range(1, len(pitches) - 1):
        # Check if surrounded by notes with duration >= 3x this note
        if (durations[i-1] >= 3 * durations[i] and 
            durations[i+1] >= 3 * durations[i]):
            embellishment_count += 1

    return float(embellishment_count) / len(pitches)

@midi_toolbox
@pitch
@expectation
def mobility(pitches: list[int]) -> list[float]:
    """
    The melodic `mobility` for each note based on von Hippel (2000).
    Mobility describes why melodies change direction after large skips by 
    observing that they would otherwise run out of the comfortable melodic range.
    It uses lag-one autocorrelation between successive pitch heights.
    
    Parameters
    ----------
    pitches : list[int]
        List of MIDI pitch values
    
    Returns
    -------
    list[float]
        One mobility value per input pitch (length matches `pitches`).
    
    Citation
    --------
    von Hippel (2000)
    """
    return mobility_vector(pitches)

@midi_toolbox
@pitch
@expectation
def mean_mobility(pitches: list[int]) -> float:
    """
    The arithmetic mean of the finite `mobility` values across all notes.
    Notes where mobility is undefined (NaN, as after a repeated opening
    pitch) are left out; NaN only when no note has a finite value.
    
    Parameters
    ----------
    pitches : list[int]
        List of MIDI pitch values
        
    Returns
    -------
    float
        Mean mobility value
    """
    values = finite_values(mobility(pitches))
    if not values:
        return float("nan")
    mean, _ = mean_and_std(values)
    return mean

@midi_toolbox
@pitch
@expectation
def mobility_std(pitches: list[int]) -> float:
    """
    The sample standard deviation of the finite `mobility` values across
    all notes. Undefined (NaN) values are left out, as in `mean_mobility`.
    
    Parameters
    ----------
    pitches : list[int]
        List of MIDI pitch values
        
    Returns
    -------
    float
        Standard deviation of mobility values
    """
    values = finite_values(mobility(pitches))
    if not values:
        return float("nan")
    _, std = mean_and_std(values)
    return std

def _stability_distance(weight1: float, weight2: float, proximity: float) -> float:
    """Calculate stability distance for melodic attraction.
    
    Helper function implementing the stabilitydistance subfunction from melattraction.m
    
    Parameters
    ----------
    weight1 : float
        Anchoring weight of first note
    weight2 : float  
        Anchoring weight of second note
    proximity : float
        Distance in semitones between notes
        
    Returns
    -------
    float
        Stability distance value
    """
    if weight1 == 0 or proximity == 0:
        return 0.0

    return (weight2 / weight1) * (1.0 / (proximity ** 2))

@midi_toolbox
@pitch
@expectation
def melodic_attraction(
    pitches: list[int], starts: list[float], ends: list[float]
) -> list[float]:
    """Melodic attraction values following Lerdahl's tonal-attraction model."""
    if len(pitches) < 2:
        return [0.0] if len(pitches) == 1 else []
    return melodic_attraction_vector(pitches, starts, ends)

@midi_toolbox
@pitch
@expectation
def mean_melodic_attraction(
    pitches: list[int], starts: list[float], ends: list[float]
) -> float:
    """The arithmetic mean of Lerdahl melodic-attraction values."""
    mean, _ = mean_and_std(melodic_attraction(pitches, starts, ends))
    return mean

@midi_toolbox
@pitch
@expectation
def melodic_attraction_std(
    pitches: list[int], starts: list[float], ends: list[float]
) -> float:
    """The sample standard deviation (n - 1) of Lerdahl melodic-attraction values."""
    _, std = mean_and_std(melodic_attraction(pitches, starts, ends))
    return std

@midi_toolbox
@pitch
@expectation
def melodic_accent(pitches: list[int]) -> list[float]:
    """Melodic accent salience for each note using Thomassen's contour model.

    Thomassen's model assigns accent strength from the melodic contour formed by
    three-note pitch windows. Notes at locally salient contour positions receive
    higher values. The implementation follows the MIDI Toolbox `melaccent.m`
    convention and returns values from `0` (no salience) to `1` (maximum
    salience).
    
    Parameters
    ----------
    pitches : list[int]
        List of MIDI pitch values
        
    Returns
    -------
    list[float]
        List of melodic accent values for each note

    Citation
    --------
    Thomassen (1982)
    """
    return _melodic_accent(pitches)

@midi_toolbox
@pitch
@expectation
def mean_melodic_accent(pitches: list[int]) -> float:
    """The arithmetic mean of Thomassen melodic-accent values.

    Melodic accent values estimate local contour salience from three-note pitch
    windows. This feature averages those note-level salience values across the
    melody.
    
    Parameters
    ----------
    pitches : list[int]
        List of MIDI pitch values
        
    Returns
    -------
    float
        Mean melodic accent value

    Citation
    --------
    Thomassen (1982)
    """
    mean, _ = mean_and_std(melodic_accent(pitches))
    return mean

@midi_toolbox
@pitch
@expectation
def melodic_accent_std(pitches: list[int]) -> float:
    """The sample standard deviation of Thomassen melodic-accent values.

    Melodic accent values estimate local contour salience from three-note pitch
    windows. This feature summarizes how unevenly that salience is distributed
    across the melody.
    
    Parameters
    ----------
    pitches : list[int]
        List of MIDI pitch values
        
    Returns
    -------
    float
        Standard deviation of melodic accent values

    Citation
    --------
    Thomassen (1982)
    """
    _, std = mean_and_std(melodic_accent(pitches))
    return std

def _get_simonton_transition_matrix() -> np.ndarray:
    """Get Simonton's pitch class transition probabilities from 15,618 classical themes.
    
    This is basically just refstat('pcdist2classical1') from MIDI toolbox.
    Matrix indices correspond to an enumeration of the 12 pitch classes.
    
    Returns
    -------
    np.ndarray
        12x12 matrix of transition probabilities
    """
    transition_matrix = np.zeros((12, 12))

    for matlab_row in (4, 9, 11):
        transition_matrix[matlab_row - 1, :] = 0.005
        transition_matrix[:, matlab_row - 1] = 0.005
    transition_matrix[6, 7] = 0.005
    transition_matrix[7, 6] = 0.005
    
    common_transitions = [
        (8, 8, 0.067),  
        (1, 1, 0.053),  
        (8, 1, 0.049),  
        (1, 3, 0.044),  
        (1, 12, 0.032), 
        (1, 8, 0.032),  
        (8, 6, 0.031),  
        (5, 5, 0.030),  
        (5, 3, 0.030),  
        (3, 1, 0.030),  
        (8, 5, 0.029),  
        (8, 10, 0.029), 
        (5, 6, 0.028),  
        (5, 8, 0.026),  
        (3, 5, 0.024),  
        (12, 1, 0.023), 
        (1, 5, 0.022),  
        (6, 8, 0.021),  
        (6, 5, 0.021),  
        (10, 8, 0.020), 
        (4, 3, 0.018),  
        (5, 1, 0.016),  
        (3, 4, 0.014),  
        (10, 12, 0.012),
        (12, 10, 0.011),
        (3, 3, 0.011),  
        (9, 8, 0.011),  
    ]
    
    # convert from 1-indexed MATLAB to 0-indexed Python and set probabilities
    for from_pc_matlab, to_pc_matlab, prob in common_transitions:
        from_pc = (from_pc_matlab - 1) % 12
        to_pc = (to_pc_matlab - 1) % 12
        transition_matrix[from_pc, to_pc] = prob
    
    return transition_matrix

@midi_toolbox
@pitch
@expectation
def compltrans(melody: Melody) -> float:
    """The melodic originality measure, according to Simonton (1984).
    Calculated based on 2nd order pitch-class distribution derived from 15,618 classical music themes.
    Higher values indicate higher melodic originality (less predictable transitions).

    The value matches MIDI Toolbox's `compltrans.m` exactly and, like it, is
    not transposition-invariant: Simonton's table was built from themes
    transposed to C, so a C major scale scores 5.12 and an F major scale 5.80.
    For comparisons across keys, transpose melodies to C (major) or C minor
    first, for example by subtracting the `referent` from every pitch.
    
    Parameters
    ----------
    melody : Melody
        The melody to analyze
        
    Returns
    -------
    float
        Originality score scaled 0-10 (higher = more original/unexpected)

    Citation
    --------
    Simonton (1984)
    """
    if not melody.pitches or len(melody.pitches) < 2:
        return undefined(5.0)  # Return neutral originality for edge cases
    
    melody_pitch_classes = [pitch % 12 for pitch in melody.pitches]
    
    melody_transition_matrix = np.zeros((12, 12))
    for i in range(len(melody_pitch_classes) - 1):
        from_pitch_class = melody_pitch_classes[i]
        to_pitch_class = melody_pitch_classes[i + 1]
        melody_transition_matrix[from_pitch_class, to_pitch_class] += 1

    classical_transition_probabilities = _get_simonton_transition_matrix()

    transition_probability_products = melody_transition_matrix * classical_transition_probabilities
    total_weighted_probability = np.sum(transition_probability_products)
    total_melody_transitions = len(melody_pitch_classes) - 1
    
    if total_melody_transitions == 0:
        return undefined(5.0)
    
    average_transition_probability = total_weighted_probability / total_melody_transitions
    inverted_probability = average_transition_probability * -1.0
    
    # Apply Simonton's scaling formula (0-10 scale, 10 = most original)
    simonton_originality_score = (inverted_probability + 0.0530) * 188.68
    
    return float(simonton_originality_score)

@idyom
@expectation
@pitch
def pitch_stm_mean_information_content(melody: Melody) -> float:
    """The average information content across all notes in a melody,
    calculated using IDyOM's prediction-by-partial-matching (PPM) algorithm.
    Information content is perceptually related to surprise, and can be calculated
    for pitches or rhythms.

    Citation
    --------
    Pearce, M. (2005)
    """
    return _idyom_mean_information_content(melody, "pitch_stm")

@idyom
@expectation
@pitch
def pitch_ltm_mean_information_content(melody: Melody) -> float:
    """The average information content across all notes in a melody,
    calculated using IDyOM's long-term model (LTM). Information content is
    perceptually related to surprise, and can be calculated for pitches or rhythms.

    Citation
    --------
    Pearce, M. (2005)
    """
    return _idyom_mean_information_content(melody, "pitch_ltm")

@idyom
@expectation
@rhythm
def rhythm_stm_mean_information_content(melody: Melody) -> float:
    """The average rhythmic information content across all notes in a melody,
    calculated using IDyOM's short-term model (STM). Information content is
    perceptually related to surprise, and can be calculated for pitches or rhythms.

    Citation
    --------
    Pearce, M. (2005)
    """
    return _idyom_mean_information_content(melody, "rhythm_stm")

@idyom
@expectation
@rhythm
def rhythm_ltm_mean_information_content(melody: Melody) -> float:
    """The average rhythmic information content across all notes in a melody,
    calculated using IDyOM's long-term model (LTM). Information content is
    perceptually related to surprise, and can be calculated for pitches or rhythms.

    Citation
    --------
    Pearce, M. (2005)
    """
    return _idyom_mean_information_content(melody, "rhythm_ltm")
