"""
This module contains classes and functions to represent melodies and extract information
from MIDI sequence data.
"""

__author__ = "David Whyatt"
import json
import logging
import math
from bisect import bisect_right
from typing import Optional

DEFAULT_TEMPO = 120.0
"""Tempo in BPM used wherever none is given (#38)."""

MAX_LEGATO_OVERLAP = 0.125
"""Largest overlap, in quarter notes (a 1/32 note), treated as legato rather
than polyphony (#37)."""


def seconds_to_quarter_notes(
    times: list[float], tempo_changes: list[tuple[float, float]]
) -> list[float]:
    """Convert times in seconds to quarter notes from 0 under a tempo map.

    ``tempo_changes`` is a list of ``(time_in_seconds, bpm)``. The first tempo
    also applies before the first change.
    """
    # Sort by time only: the sort is stable, so of several changes at the same
    # time the last one in the file applies, as in a MIDI player.
    changes = sorted(((float(t), float(bpm)) for t, bpm in tempo_changes), key=lambda c: c[0])
    changes = changes or [(0.0, DEFAULT_TEMPO)]
    if changes[0][0] > 0.0:
        changes.insert(0, (0.0, changes[0][1]))
    change_times = [t for t, _ in changes]
    quarters_at_change = [0.0]
    for (t0, bpm), (t1, _) in zip(changes, changes[1:]):
        quarters_at_change.append(quarters_at_change[-1] + (t1 - t0) * bpm / 60.0)

    result = []
    for time in times:
        i = max(bisect_right(change_times, float(time)) - 1, 0)
        result.append(quarters_at_change[i] + (float(time) - change_times[i]) * changes[i][1] / 60.0)
    return result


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


def parse_time_signature(time_signature: str) -> tuple[int, int]:
    """Parse ``"N/D"`` into ``(N, D)``, rejecting anything that is not a meter."""
    try:
        numerator_text, denominator_text = str(time_signature).split("/")
        numerator, denominator = int(numerator_text), int(denominator_text)
    except ValueError:
        raise ValueError(f"Time signature must look like '3/4', got {time_signature!r}") from None
    if numerator < 1 or denominator < 1 or denominator & (denominator - 1):
        raise ValueError(
            f"Invalid time signature {time_signature!r}: the numerator must be positive "
            "and the denominator a power of two"
        )
    return numerator, denominator


def time_signature_info(numerator: int, denominator: int) -> dict:
    """The `time_signature_info` structure for one meter throughout."""
    return {
        "first_time_signature": (numerator, denominator),
        "all_time_signatures": [(0.0, numerator, denominator)],
        "proportion_of_time_in_first_meter": 1.0,
        "is_estimated": False,
    }


def _validate_notes(pitches, starts, ends, tempo, tempo_changes) -> None:
    """Reject note data that cannot describe a melody (#37)."""
    for pitch in pitches:
        if not 0 <= pitch <= 127:
            raise ValueError(f"Pitches must be MIDI note numbers 0-127, got {pitch}")
    for i, (start, end) in enumerate(zip(starts, ends)):
        if not (math.isfinite(start) and math.isfinite(end)):
            raise ValueError(f"Note {i} has a non-finite time ({start}, {end})")
        if start < 0:
            raise ValueError(f"Note {i} starts before 0 ({start})")
        if end <= start:
            raise ValueError(f"Note {i} has a duration of {end - start}; durations must be positive")
    for i in range(1, len(starts)):
        if starts[i] < starts[i - 1]:
            raise ValueError(
                f"Onsets must be in order: note {i} starts at {starts[i]}, "
                f"before note {i - 1} at {starts[i - 1]}"
            )
    for time, bpm in [(0.0, tempo), *tempo_changes]:
        if not (math.isfinite(float(bpm)) and float(bpm) > 0):
            raise ValueError(f"Tempo must be positive, got {bpm}")
        if not (math.isfinite(float(time)) and float(time) >= 0):
            raise ValueError(f"Tempo change times must be finite and not negative, got {time}")


def build_midi_sequence_string(
    pitches: list[int],
    starts: list[float],
    ends: list[float],
) -> str:
    """Build the legacy `MIDI Sequence` string from parallel note lists."""
    return "Note(" + "Note(".join(
        f"pitch={p}, start={s}, end={e})"
        for p, s, e in zip(pitches, starts, ends)
    )


def build_midi_data(
    pitches: list[int],
    starts: list[float],
    ends: list[float],
    *,
    melody_id: str = "",
    tempo: float = DEFAULT_TEMPO,
    time_signature: str = "4/4",
    tempo_changes: Optional[list[tuple[float, float]]] = None,
) -> dict:
    """Build a `midi_data` dict from parallel note lists.

    This is the structured input expected by :class:`Melody` and matches the
    shape returned by :func:`melody_features.io.midi.import_midi`.

    Raises
    ------
    ValueError
        If the lists differ in length, a pitch is outside 0-127, a duration
        is not positive, onsets are out of order, a tempo is not positive or
        the time signature is malformed.
    """
    pitch_list = [int(p) for p in pitches]
    start_list = [float(s) for s in starts]
    end_list = [float(e) for e in ends]
    note_count = len(pitch_list)
    if len(start_list) != note_count or len(end_list) != note_count:
        raise ValueError(
            "pitches, starts, and ends must have the same length "
            f"(got {note_count}, {len(start_list)}, {len(end_list)})"
        )

    if tempo_changes is None:
        tempo_changes = [(0.0, tempo)]
    _validate_notes(pitch_list, start_list, end_list, tempo, tempo_changes)
    numerator, denominator = parse_time_signature(time_signature)

    return {
        "ID": melody_id,
        "pitches": pitch_list,
        "starts": start_list,
        "ends": end_list,
        "MIDI Sequence": build_midi_sequence_string(
            pitch_list, start_list, end_list
        ),
        "tempo": tempo,
        "tempo_changes": tempo_changes,
        "time_signature": time_signature,
        "time_signature_info": time_signature_info(numerator, denominator),
        "total_duration": max(end_list) if end_list else 0.0,
    }


def validate_anacrusis(anacrusis) -> float:
    """Check an anacrusis length (quarter notes): a finite number, 0 or more."""
    try:
        value = float(anacrusis)
    except (TypeError, ValueError):
        raise ValueError(f"anacrusis must be a number of quarter notes, got {anacrusis!r}") from None
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"anacrusis must be finite and not negative, got {anacrusis!r}")
    return value


class Melody:
    """Melody representation backed by parallel note lists.

    Construct directly with :meth:`from_notes`, or pass a `midi_data` dict
    with `pitches`, `starts`, and `ends` (as produced by
    :func:`melody_features.io.midi.import_midi`). Legacy dicts that only
    provide `MIDI Sequence` are still supported via string parsing.
    """

    @classmethod
    def from_notes(
        cls,
        pitches: list[int],
        starts: list[float],
        ends: list[float],
        *,
        tempo: float = DEFAULT_TEMPO,
        melody_id: str = "",
        time_signature: str = "4/4",
        tempo_changes: Optional[list[tuple[float, float]]] = None,
        anacrusis: float = 0.0,
    ) -> "Melody":
        """Construct a melody from parallel note lists without reading MIDI.

        ``anacrusis`` is the length of the pickup before the first full bar, in
        quarter notes (default 0): the first downbeat is that far from time 0.
        It sets where ``syncopicity`` places the bar lines (#38).
        """
        midi_data = build_midi_data(
            pitches,
            starts,
            ends,
            melody_id=melody_id,
            tempo=tempo,
            time_signature=time_signature,
            tempo_changes=tempo_changes,
        )
        midi_data["anacrusis"] = validate_anacrusis(anacrusis)
        return cls(midi_data)

    def __init__(self, midi_data: dict, tempo: float = None):
        """Initialize a Melody object from MIDI sequence data.

        Parameters
        ----------
        midi_data : dict
            Dictionary containing MIDI sequence data.
        tempo : float, optional
            Tempo in BPM. If None, uses tempo from midi_data if available,
            else 120. A tempo that differs from the one in midi_data overrides
            it and replaces any tempo map with that single tempo; `midi_data`
            then reflects the override, so the melody survives being rebuilt
            from it (#30).
        """
        if tempo is not None and tempo != midi_data.get("tempo"):
            midi_data = dict(midi_data, tempo=tempo, tempo_changes=[(0.0, tempo)])
        self._midi_data = midi_data
        midi_sequence = midi_data.get("MIDI Sequence", "")
        self._midi_sequence = (
            midi_sequence.split("Note(")[1:] if midi_sequence else []
        )

        if tempo is not None:
            self._tempo = tempo
        elif "tempo" in midi_data:
            self._tempo = midi_data["tempo"]
        else:
            self._tempo = DEFAULT_TEMPO

        # An empty tempo map means the one tempo throughout, as a missing one does.
        self._tempo_changes = midi_data.get("tempo_changes") or [(0.0, self._tempo)]

        self._pitches, self._starts, self._ends = self._load_note_lists(midi_data)
        channels = midi_data.get("channels")
        if isinstance(channels, list) and len(channels) == len(self._pitches):
            self._channels = [int(channel) for channel in channels]
        else:
            self._channels = [1] * len(self._pitches)
        self._normalise_notes()

    def _normalise_notes(self) -> None:
        """Sort notes by onset and trim legato overlaps, whatever the source (#37).

        `import_midi` already does both, so for MIDI input this changes
        nothing. Melodies built from a dict or JSON get the same treatment, so
        every feature sees notes in onset order with legato overlaps removed.
        The tolerance is `midi_data["max_legato_overlap"]` when given (as
        `import_midi` records it), else `MAX_LEGATO_OVERLAP`.
        """
        order = sorted(range(len(self._starts)), key=lambda i: (self._starts[i], self._pitches[i]))
        if order != list(range(len(order))):
            self._pitches = [self._pitches[i] for i in order]
            self._starts = [self._starts[i] for i in order]
            self._ends = [self._ends[i] for i in order]
            self._channels = [self._channels[i] for i in order]
        if self.max_legato_overlap > 0 and len(self._starts) > 1:
            self._ends = trim_legato_overlaps(
                self._starts, self._ends, self._tempo_changes, self.max_legato_overlap
            )

    @property
    def max_legato_overlap(self) -> float:
        """Largest overlap, in quarter notes, trimmed as legato rather than polyphony."""
        return float(self._midi_data.get("max_legato_overlap", MAX_LEGATO_OVERLAP))

    @staticmethod
    def _has_structured_note_lists(midi_data: dict) -> bool:
        """Return whether `midi_data` has aligned pitches/starts/ends lists."""
        for key in ("pitches", "starts", "ends"):
            values = midi_data.get(key)
            if not isinstance(values, list):
                return False
        note_count = len(midi_data["pitches"])
        return (
            len(midi_data["starts"]) == note_count
            and len(midi_data["ends"]) == note_count
        )

    @classmethod
    def _load_note_lists(
        cls, midi_data: dict
    ) -> tuple[list[int], list[float], list[float]]:
        """Load note lists from structured fields or legacy MIDI Sequence text."""
        if cls._has_structured_note_lists(midi_data):
            return (
                [int(p) for p in midi_data["pitches"]],
                [float(s) for s in midi_data["starts"]],
                [float(e) for e in midi_data["ends"]],
            )

        midi_sequence = midi_data.get("MIDI Sequence", "")
        if not midi_sequence:
            return [], [], []

        fragments = midi_sequence.split("Note(")[1:]
        return cls._parse_midi_sequence(fragments)

    @staticmethod
    def _parse_midi_sequence(
        midi_sequence: list[str],
    ) -> tuple[list[int], list[float], list[float]]:
        """Parse pitch, start, and end times from note string fragments."""
        pitches: list[int] = []
        starts: list[float] = []
        ends: list[float] = []
        for note_fragment in midi_sequence:
            pitch_text = Melody._read_note_field(note_fragment, "pitch")
            if pitch_text is not None:
                pitches.append(int(pitch_text))

            start_text = Melody._read_note_field(note_fragment, "start")
            if start_text is not None:
                starts.append(float(start_text))

            end_text = Melody._read_note_field(note_fragment, "end")
            if end_text is not None:
                ends.append(float(end_text))
        return pitches, starts, ends

    @staticmethod
    def _read_note_field(note_fragment: str, field_name: str) -> Optional[str]:
        """Return the raw text of one `Note(...)` field (e.g. pitch, start, end)."""
        marker = f"{field_name}="
        marker_at = note_fragment.find(marker)
        if marker_at == -1:
            return None

        value_begin = marker_at + len(marker)
        comma_at = note_fragment.find(",", value_begin)
        paren_at = note_fragment.find(")", value_begin)

        if field_name == "start":
            if comma_at == -1:
                return None
            value_stop = comma_at
        elif field_name == "pitch":
            if comma_at == -1:
                value_stop = paren_at
            elif (
                comma_at + 1 < len(note_fragment)
                and note_fragment[comma_at + 1] == ")"
            ):
                value_stop = paren_at
            else:
                value_stop = comma_at
        else:
            value_stop = comma_at if comma_at != -1 else paren_at

        if value_stop == -1:
            return None
        return note_fragment[value_begin:value_stop].rstrip(",)")

    @property
    def midi_data(self) -> dict:
        """Raw import dictionary backing this melody (e.g. from :func:`import_midi`)."""
        return self._midi_data

    @property
    def id(self) -> str:
        """Get the ID (file path) of the MIDI file.

        Returns:
            str: File path or ID of the MIDI file
        """
        return self._midi_data.get("ID", "")
    
    @property
    def pitches(self) -> list[int]:
        """List of MIDI note pitches in order of appearance."""
        return self._pitches

    @property
    def starts(self) -> list[float]:
        """List of MIDI note start times in order of appearance."""
        return self._starts

    @property
    def ends(self) -> list[float]:
        """List of MIDI note end times in order of appearance."""
        return self._ends

    @property
    def channels(self) -> list[int]:
        """MIDI channel numbers (MIDI Toolbox uses channels 1-16)."""
        return self._channels

    @property
    def tempo(self) -> float:
        """Extract tempo from Class input.

        Returns:
            float: Tempo of the melody in beats per minute
        """
        return self._tempo
    
    @property
    def tempo_changes(self) -> list[tuple[float, float]]:
        """Get tempo changes from the melody.

        Returns:
            list[tuple[float, float]]: List of (time_in_seconds, tempo_in_bpm) tuples
        """
        return self._tempo_changes

    @property
    def anacrusis(self) -> float:
        """Length of the pickup before the first full bar, in quarter notes.

        0 (the default) puts the first downbeat at time 0. Set it with
        ``Melody.from_notes(..., anacrusis=...)`` or
        ``load_midi(..., anacrusis=...)``; MIDI files do not record it (#38).
        """
        return float(self._midi_data.get("anacrusis", 0.0) or 0.0)

    @property
    def beat_starts(self) -> list[float]:
        """Note onsets in quarter notes from time 0, following the tempo map."""
        if not hasattr(self, "_beat_starts"):
            self._beat_starts = seconds_to_quarter_notes(self._starts, self._tempo_changes)
        return self._beat_starts

    @property
    def beat_ends(self) -> list[float]:
        """Note offsets in quarter notes from time 0, following the tempo map."""
        if not hasattr(self, "_beat_ends"):
            self._beat_ends = seconds_to_quarter_notes(self._ends, self._tempo_changes)
        return self._beat_ends
    

    @property
    def meter(self) -> tuple[int, int]:
        """Extract the first time signature from the melody.
        
        Returns:
            tuple[int, int]: First time signature as (numerator, denominator)
                           Defaults to (4, 4) if no time signature information available
        """
        time_sig_info = self._midi_data.get("time_signature_info")
        if time_sig_info and "first_time_signature" in time_sig_info:
            return tuple(time_sig_info["first_time_signature"])
        if self._midi_data.get("time_signature"):
            # Data built by `build_midi_data` before 1.4.0 kept only the string (#15).
            try:
                return parse_time_signature(self._midi_data["time_signature"])
            except ValueError:
                logging.getLogger("melody_features").warning(
                    "Could not read time signature %r; using 4/4",
                    self._midi_data["time_signature"],
                )
        return (4, 4)  # Default to 4/4 if no information available

    @property
    def time_signatures(self) -> list[tuple[float, int, int]]:
        """Get all time signatures present in the melody.
        
        Returns:
            list[tuple[float, int, int]]: List of tuples (time_in_seconds, numerator, denominator).
                If none are available, falls back to a single entry using the first meter at time 0.0.
        """
        time_sig_info = self._midi_data.get("time_signature_info")
        if time_sig_info and "all_time_signatures" in time_sig_info:
            return time_sig_info["all_time_signatures"]
        num, den = self.meter
        return [(0.0, num, den)]

    @property  
    def proportion_of_time_in_first_meter(self) -> float:
        """Calculate the proportion of time spent in the first time signature.
        
        Returns:
            float: Proportion (0.0 to 1.0) that the first time signature comprises 
                   of the total melody duration. 1.0 means the melody uses only 
                   one time signature throughout.
        """
        time_sig_info = self._midi_data.get("time_signature_info")
        if time_sig_info:
            # "metric_stability" is the name imports used before 1.4.0 (#14).
            for key in ("proportion_of_time_in_first_meter", "metric_stability"):
                if key in time_sig_info:
                    return time_sig_info[key]
        return 0.0

    @property
    def total_duration(self) -> float:
        """Get the total duration of the MIDI sequence in seconds.
        
        Returns:
            float: Total duration of the MIDI sequence in seconds, including any 
                   leading or trailing silence. This matches jSymbolic's 
                   DurationInSecondsFeature implementation.
        """
        return self._midi_data.get("total_duration", 0.0)
    
    @property
    def key_signature(self) -> tuple:
        """Get the first key signature in the melody.
        
        Returns:
            tuple or None: (key_name, mode) where key_name is a string like 'C', 'Am', 'F#'
                          and mode is either 'major' or 'minor'. Returns None if no key signature found.
        """
        key_sig_info = self._midi_data.get("key_signature_info")
        if key_sig_info:
            return key_sig_info.get("first_key_signature")
        return None
    
    @property
    def key_signatures(self) -> list:
        """Get all key signatures present in the melody.
        
        Returns:
            list[tuple]: List of tuples (key_name, mode) for all key signatures.
                        Empty list if no key signatures are found.
        """
        key_sig_info = self._midi_data.get("key_signature_info")
        if key_sig_info:
            return key_sig_info.get("all_key_signatures", [])
        return []
    
    @property
    def has_key_signature(self) -> bool:
        """Check if the MIDI file contains any key signature information.
        
        Returns:
            bool: True if at least one key signature was found, False otherwise.
        """
        key_sig_info = self._midi_data.get("key_signature_info")
        if key_sig_info:
            return key_sig_info.get("has_key_signature", False)
        return False
    
    @property
    def key_fifths(self) -> int:
        """Get the circle of fifths position of the first key signature.
        
        Returns:
            int or None: Position on circle of fifths (-7 to 7) where:
                        0 = C major / A minor
                        Positive = sharps (G=1, D=2, A=3, E=4, B=5, F#=6, C#=7)
                        Negative = flats (F=-1, Bb=-2, Eb=-3, Ab=-4, Db=-5, Gb=-6, Cb=-7)
                        Returns None if no key signature found.
        """
        key_sig_info = self._midi_data.get("key_signature_info")
        if key_sig_info:
            return key_sig_info.get("fifths")
        return None
    
    @property
    def key_mode(self) -> int:
        """Get the mode of the first key signature as an integer.
        
        Returns:
            int or None: 1 for major, -1 for minor. Returns None if no key signature found.
        """
        key_sig_info = self._midi_data.get("key_signature_info")
        if key_sig_info:
            return key_sig_info.get("mode")
        return None

    

def read_midijson(file_path: str) -> dict:
    with open(file_path, "r", encoding="utf-8") as file:
        return json.load(file)
