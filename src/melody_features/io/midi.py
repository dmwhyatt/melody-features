import logging
import os
from pathlib import Path
from typing import List, Optional, Union

import pretty_midi
import mido
from mido.midifiles.meta import KeySignatureError
from natsort import natsorted

from ..algorithms.meter_estimation import estimate_meter, meter_to_time_signature
from ..core.representations import (
    DEFAULT_TEMPO,
    Melody,
    build_midi_sequence_string,
    validate_anacrusis,
)
from ..utils.validation import MAX_LEGATO_OVERLAP, trim_legato_overlaps
from ..utils.warnings import suppress_common_melody_warnings

suppress_common_melody_warnings()


class TrackSelectionError(ValueError):
    """The ``track`` requested from a MIDI file does not exist."""


def _select_melody_track(
    instruments: list[pretty_midi.Instrument],
    track: Optional[Union[int, str]],
    midi_file: str,
) -> Optional[pretty_midi.Instrument]:
    """Choose the instrument to analyse.

    With ``track`` given, return that instrument (by index into
    ``instruments`` or by name). Otherwise skip drum instruments and return
    the first pitched instrument with notes, warning when other pitched
    instruments with notes are discarded.
    """
    logger = logging.getLogger("melody_features")

    if track is not None:
        if isinstance(track, bool) or not isinstance(track, (int, str)):
            raise TrackSelectionError(
                f"track must be an instrument index (int) or name (str), got {track!r}"
            )
        if isinstance(track, str):
            named = [inst for inst in instruments if inst.name == track]
            if not named:
                names = [inst.name for inst in instruments]
                raise TrackSelectionError(f"No track named {track!r} in {midi_file} (tracks: {names})")
            return named[0]
        if not -len(instruments) <= track < len(instruments):
            raise TrackSelectionError(
                f"Track index {track} out of range for {midi_file} "
                f"({len(instruments)} instruments)"
            )
        return instruments[track]

    pitched = [inst for inst in instruments if inst.notes and not inst.is_drum]
    if not pitched:
        return None
    if len(pitched) == 1:
        return pitched[0]

    chosen = pitched[0]
    logger.warning(
        "%s has %d pitched tracks with notes; analysing track %d%s (the first) "
        "and ignoring the others. Pass track= to choose another.",
        midi_file,
        len(pitched),
        instruments.index(chosen),
        f" ({chosen.name!r})" if chosen.name else "",
    )
    return chosen


def import_midi(
    midi_file: str,
    track: Optional[Union[int, str]] = None,
    max_legato_overlap: float = MAX_LEGATO_OVERLAP,
    anacrusis: float = 0.0,
) -> dict:
    """Import a MIDI file and return a dictionary with melody data.

    Parameters
    ----------
    midi_file : str
        Path to the MIDI file
    track : int or str, optional
        Which track to analyse: an index into the file's
        ``pretty_midi.PrettyMIDI(midi_file).instruments``, or an instrument
        name. By default drum tracks are skipped and, if several pitched
        tracks have notes, the first is used (with a warning).
    max_legato_overlap : float, optional
        Notes are sorted by onset, and a note that overlaps the next one by at
        most this many quarter notes (default 0.125, a 1/32 note) is cut back
        to end where the next begins. Larger overlaps are kept, so the melody
        is still treated as polyphonic. Pass 0 to keep every overlap (#37).
    anacrusis : float, optional
        Length of the pickup before the first full bar, in quarter notes
        (default 0). MIDI files do not record it; it sets where
        ``syncopicity`` places the bar lines (#38).

    Returns
    -------
    dict or None
        Dictionary containing:
        - ID: Filename of the MIDI file
        - MIDI Sequence: String representation of the melody
        - pitches: List of MIDI pitch values
        - starts: List of note start times
        - ends: List of note end times
        Returns None if the file cannot be imported

    Raises
    ------
    TrackSelectionError
        If ``track`` names a track the file does not have.
    ValueError
        If ``anacrusis`` is negative or not a finite number.
    """
    logger = logging.getLogger("melody_features")
    anacrusis = validate_anacrusis(anacrusis)

    try:
        # Parse the MIDI file
        midi_data = pretty_midi.PrettyMIDI(midi_file)

        melody_track = _select_melody_track(midi_data.instruments, track, midi_file)

        if melody_track is None or not melody_track.notes:
            logger.warning(f"No melody track found in {midi_file}")
            return None

        # pretty_midi orders notes by note-off; order them by onset (#37).
        notes = sorted(melody_track.notes, key=lambda note: (note.start, note.pitch))
        pitches = [note.pitch for note in notes]
        starts = [note.start for note in notes]
        ends = [note.end for note in notes]

        tempo = extract_tempo_from_midi(midi_data)
        tempo_changes = extract_tempo_changes_from_midi(midi_data)

        if max_legato_overlap > 0:
            ends = trim_legato_overlaps(starts, ends, tempo_changes, max_legato_overlap)

        midi_sequence = build_midi_sequence_string(pitches, starts, ends)
        
        time_sig_info = extract_time_signatures_from_midi(midi_data, starts, ends, pitches)
        
        # Extract key signature information
        key_sig_info = extract_key_signatures_from_midi(midi_file)

        mid = mido.MidiFile(midi_file)
        total_duration = mid.length

        return {
            "ID": midi_file,
            "MIDI Sequence": midi_sequence,
            "pitches": pitches,
            "starts": starts,
            "ends": ends,
            "channels": [1] * len(pitches),
            "tempo": tempo,
            "tempo_changes": tempo_changes,
            "time_signature_info": time_sig_info,
            "key_signature_info": key_sig_info,
            "total_duration": total_duration,
            "max_legato_overlap": max_legato_overlap,
            "anacrusis": anacrusis,
        }

    except TrackSelectionError:
        raise
    except (KeySignatureError, ValueError, IOError) as e:
        logger.warning(f"Could not import {midi_file}: {str(e)}")
        return None
    except Exception as e:
        logger.warning(f"Unexpected error importing {midi_file}: {str(e)}")
        return None


def load_midi(
    midi_file: Union[str, os.PathLike],
    track: Optional[Union[int, str]] = None,
    max_legato_overlap: float = MAX_LEGATO_OVERLAP,
    anacrusis: float = 0.0,
) -> Optional[Melody]:
    """Load a single MIDI file as a :class:`~melody_features.core.representations.Melody`.

    Parameters
    ----------
    midi_file : str or os.PathLike
        Path to the MIDI file
    track : int or str, optional
        Which track to analyse; see :func:`import_midi`.
    max_legato_overlap : float, optional
        Overlaps to trim, in quarter notes; see :func:`import_midi`.
    anacrusis : float, optional
        Pickup length in quarter notes; see :func:`import_midi`.

    Returns
    -------
    Melody or None
        Loaded melody, or None if import failed
    """
    melody_data = import_midi(
        str(midi_file), track=track, max_legato_overlap=max_legato_overlap,
        anacrusis=anacrusis,
    )
    if melody_data is None:
        return None
    try:
        return Melody(melody_data)
    except Exception as e:
        logging.getLogger("melody_features").warning(
            f"Error creating Melody from {midi_file}: {e}"
        )
        return None


def list_midi_files(
    directory: Union[str, os.PathLike],
    *,
    recursive: bool = False,
    resolve: bool = True,
) -> List[str]:
    """Return sorted paths to `.mid` / `.midi` files in a directory.

    Extensions match in any case (`.MID`, `.Midi`, ...) (#33).

    Parameters
    ----------
    directory : str or os.PathLike
        Folder to scan for MIDI files
    recursive : bool, optional
        If True, search subdirectories as well (default False)
    resolve : bool, optional
        If True (default), return absolute paths with links resolved. If
        False, return each path as found under `directory`.

    Returns
    -------
    list[str]
        Naturally sorted paths to MIDI files

    Raises
    ------
    FileNotFoundError
        If `directory` does not exist or contains no MIDI files
    """
    path = Path(directory)
    if not path.is_dir():
        raise FileNotFoundError(f"Directory not found: {directory}")

    candidates = path.rglob("*") if recursive else path.glob("*")
    midi_paths = [
        p for p in candidates if p.suffix.lower() in (".mid", ".midi") and p.is_file()
    ]

    if not midi_paths:
        raise FileNotFoundError(f"No MIDI files found in {directory}")

    return natsorted(str(p.resolve() if resolve else p) for p in midi_paths)


def import_midi_from_directory(
    directory: Union[str, os.PathLike],
    *,
    recursive: bool = False,
) -> List[Melody]:
    """Load all MIDI files in a directory as :class:`~melody_features.core.representations.Melody` objects.

    Parameters
    ----------
    directory : str or os.PathLike
        Folder containing MIDI files
    recursive : bool, optional
        If True, include MIDI files in subdirectories (default False)

    Returns
    -------
    list[Melody]
        Successfully loaded melodies, in natural sort order.
        Files that fail to import are skipped (warnings are logged per file).
    """
    logger = logging.getLogger("melody_features")
    midi_paths = list_midi_files(directory, recursive=recursive)
    melodies: List[Melody] = []

    for midi_path in midi_paths:
        melody = load_midi(midi_path)
        if melody is not None:
            melodies.append(melody)
        else:
            logger.debug(f"Skipped failed import: {midi_path}")

    logger.info(f"Loaded {len(melodies)} of {len(midi_paths)} MIDI files from {directory}")
    return melodies


def extract_time_signatures_from_midi(midi_data: pretty_midi.PrettyMIDI, starts: list[float] = None, 
                                     ends: list[float] = None, pitches: list[int] = None) -> dict:
    """Extract time signature information from MIDI data with meter estimation fallback.
    
    Parameters
    ----------
    midi_data : pretty_midi.PrettyMIDI
        The MIDI data object
    starts : list[float], optional
        Note start times for meter estimation fallback
    ends : list[float], optional  
        Note end times for meter estimation fallback
    pitches : list[int], optional
        MIDI pitch values for optimal meter estimation
        
    Returns
    -------
    dict
        Dictionary containing:
        - 'first_time_signature': tuple of (numerator, denominator) for first time sig
        - 'all_time_signatures': list of (time, numerator, denominator) for all time sigs
        - 'proportion_of_time_in_first_meter': proportion (0.0-1.0) of the
          total duration in the first time signature (called
          'metric_stability' before 1.4.0, #14)
        - 'is_estimated': bool indicating if meter was estimated vs read from file
    """
    time_signatures = midi_data.time_signature_changes
    
    if not time_signatures:
        # use meter estimation as fallback
        if starts and ends:
            estimated_meter = estimate_meter(starts, ends, pitches, use_optimal=True)
            estimated_time_sig = meter_to_time_signature(estimated_meter)
        else:
            raise ValueError("Cannot estimate meter: no note timing data (starts/ends) provided and no time signature found in MIDI file")
            
        return {
            'first_time_signature': estimated_time_sig,
            'all_time_signatures': [(0.0, estimated_time_sig[0], estimated_time_sig[1])],
            'proportion_of_time_in_first_meter': 0.0,  # No stability when meter is estimated
            'is_estimated': True
        }
    
    # Time signatures found in MIDI file
    first_ts = time_signatures[0]
    first_time_sig = (first_ts.numerator, first_ts.denominator)
    
    # Get all time signatures with their times
    all_time_sigs = []
    for ts in time_signatures:
        all_time_sigs.append((ts.time, ts.numerator, ts.denominator))
    
    # Calculate metric stability
    if len(time_signatures) == 1:
        # Only one time signature = perfectly stable
        metric_stability = 1.0
    else:
        # Calculate proportion of time spent in first time signature
        total_duration = midi_data.get_end_time()
        if total_duration == 0:
            metric_stability = 1.0
        else:
            # Find when first time signature ends (when next one begins)
            if len(time_signatures) > 1:
                first_ts_duration = time_signatures[1].time - time_signatures[0].time
            else:
                first_ts_duration = total_duration
            
            # Calculate what proportion of total time is in first time signature
            metric_stability = min(1.0, first_ts_duration / total_duration)
    
    return {
        'first_time_signature': first_time_sig,
        'all_time_signatures': all_time_sigs,
        'proportion_of_time_in_first_meter': metric_stability,
        'is_estimated': False
    }


def extract_tempo_from_midi(midi_data: pretty_midi.PrettyMIDI) -> float:
    """Extract tempo information from a MIDI file.

    Parameters
    ----------
    midi_data : pretty_midi.PrettyMIDI
        Parsed MIDI data object

    Returns
    -------
    float
        Tempo in beats per minute (BPM). Returns 120.0 as fallback if no tempo found.
    """
    logger = logging.getLogger("melody_features")

    try:
        # Try to get tempo changes from the MIDI file
        tempo_changes = midi_data.get_tempo_changes()

        if len(tempo_changes[0]) > 0:
            # Use the first tempo change as the main tempo
            tempo = tempo_changes[1][0]
            logger.debug(f"Extracted tempo from MIDI: {tempo} BPM")
            return tempo
        else:
            # If no tempo changes found, try using the estimate_tempo method
            try:
                estimated_tempo = midi_data.estimate_tempo()
                if estimated_tempo > 0:
                    logger.debug(f"Estimated tempo from MIDI: {estimated_tempo} BPM")
                    return estimated_tempo
            except:
                pass

            # If all else fails, check for a single tempo in the first track
            for instrument in midi_data.instruments:
                if hasattr(instrument, 'control_changes'):
                    for control in instrument.control_changes:
                        if control.number == 0x51:  # Tempo change control
                            # Convert from microseconds per quarter note to BPM
                            # MIDI tempo is stored in microseconds per quarter note
                            if hasattr(control, 'value') and control.value > 0:
                                tempo_bpm = 60000000 / control.value
                                logger.debug(f"Found tempo in control changes: {tempo_bpm} BPM")
                                return tempo_bpm

    except Exception as e:
        logger.warning(f"Could not extract tempo from MIDI, using default: {str(e)}")

    # Default fallback tempo
    logger.debug("Using default tempo: %s BPM", DEFAULT_TEMPO)
    return DEFAULT_TEMPO


def extract_tempo_changes_from_midi(midi_data: pretty_midi.PrettyMIDI) -> list[tuple[float, float]]:
    """Extract all tempo changes from a MIDI file.

    Parameters
    ----------
    midi_data : pretty_midi.PrettyMIDI
        Parsed MIDI data object

    Returns
    -------
    list[tuple[float, float]]
        List of (time_in_seconds, tempo_in_bpm) tuples representing tempo changes
    """
    logger = logging.getLogger("melody_features")
    
    try:
        tempo_changes = midi_data.get_tempo_changes()
        
        if len(tempo_changes[0]) > 0:
            # get_tempo_changes() already returns times in seconds.
            tempo_times_seconds = [float(t) for t in tempo_changes[0]]
            tempo_values_bpm = [float(b) for b in tempo_changes[1]]

            tempo_changes_list = list(zip(tempo_times_seconds, tempo_values_bpm))
            logger.debug(f"Extracted {len(tempo_changes_list)} tempo changes from MIDI")
            return tempo_changes_list
        else:
            single_tempo = extract_tempo_from_midi(midi_data)
            return [(0.0, single_tempo)]
            
    except Exception as e:
        logger.warning(f"Could not extract tempo changes from MIDI: {str(e)}")
        # Fallback to single tempo
        single_tempo = extract_tempo_from_midi(midi_data)
        return [(0.0, single_tempo)]


def extract_key_signatures_from_midi(midi_path: str) -> dict:
    """Extract key signature information from MIDI file using mido.
    
    Parameters
    ----------
    midi_path : str
        Path to the MIDI file
        
    Returns
    -------
    dict
        Dictionary with these keys:

        * ``first_key_signature``: tuple of ``(key_name, mode)`` for the first
          key signature, where mode is ``'major'`` or ``'minor'``
        * ``all_key_signatures``: list of ``(key_name, mode)`` for all key signatures
        * ``has_key_signature``: bool indicating if any key signature was found
        * ``fifths``: int representing position on circle of fifths (-7 to 7)
        * ``mode``: int (1 for major, -1 for minor)
        
    Notes
    -----
    Uses mido library to read key signature meta messages.
    """
    logger = logging.getLogger("melody_features")
    
    if not os.path.exists(midi_path):
        logger.warning(f"MIDI file not found: {midi_path}")
        return {
            'first_key_signature': None,
            'all_key_signatures': [],
            'has_key_signature': False,
            'fifths': None,
            'mode': None
        }
    
    try:
        mid = mido.MidiFile(midi_path)
        
        # Sharps (+) or flats (-) in the signature, by tonic, for each mode.
        # These are the 15 major and 15 minor keys a MIDI key signature can
        # express (#13).
        fifths_maps = {
            'major': {
                'Cb': -7, 'Gb': -6, 'Db': -5, 'Ab': -4, 'Eb': -3, 'Bb': -2, 'F': -1,
                'C': 0, 'G': 1, 'D': 2, 'A': 3, 'E': 4, 'B': 5, 'F#': 6, 'C#': 7,
            },
            'minor': {
                'Ab': -7, 'Eb': -6, 'Bb': -5, 'F': -4, 'C': -3, 'G': -2, 'D': -1,
                'A': 0, 'E': 1, 'B': 2, 'F#': 3, 'C#': 4, 'G#': 5, 'D#': 6, 'A#': 7,
            },
        }
        
        key_signatures = []
        first_key_name = None
        first_mode_str = None
        first_fifths = None
        first_mode = None
        
        for track in mid.tracks:
            for msg in track:
                if msg.type == 'key_signature':
                    key_str = msg.key
                    
                    # Validate that we have a non-empty key string
                    if not key_str:
                        logger.warning(f"Empty key signature found in {midi_path}, skipping")
                        continue
                    
                    is_minor = key_str.endswith('m')
                    mode_str = 'minor' if is_minor else 'major'
                    mode = -1 if is_minor else 1
                    root = key_str[:-1] if is_minor else key_str
                    
                    fifths_map = fifths_maps[mode_str]
                    if root not in fifths_map:
                        logger.warning(f"Unknown {mode_str} key '{key_str}' in {midi_path}, skipping")
                        continue

                    fifths = fifths_map[root]

                    if first_key_name is None:
                        first_key_name = key_str
                        first_mode_str = mode_str
                        first_fifths = fifths
                        first_mode = mode

                    key_signatures.append((key_str, mode_str))

        if not key_signatures:
            logger.debug(f"No key signature found in MIDI file: {midi_path}")
            return {
                'first_key_signature': None,
                'all_key_signatures': [],
                'has_key_signature': False,
                'fifths': None,
                'mode': None
            }

        return {
            'first_key_signature': (first_key_name, first_mode_str),
            'all_key_signatures': key_signatures,
            'has_key_signature': True,
            'fifths': first_fifths,
            'mode': first_mode
        }

    except Exception as e:
        logger.warning(f"Error extracting key signatures from {midi_path}: {str(e)}")
        return {
            'first_key_signature': None,
            'all_key_signatures': [],
            'has_key_signature': False,
            'fifths': None,
            'mode': None
        }
