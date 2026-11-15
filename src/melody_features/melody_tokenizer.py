from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Dict, Hashable, List, Optional

import numpy as np

from melody_features.ngram_counter import NGramCounter
from melody_features.core.representations import Melody
from melody_features.feature_utils import _get_durations
from melody_features.algorithms.pitch_spelling import _seconds_to_beats


# Changes to token identity or phrase handling invalidate corpus statistics.
FANTASTIC_TOKENIZER_VERSION = 2

# In the requested gap units (seconds or quarter notes), below MIDI precision.
PHRASE_GAP_TOLERANCE = 1e-9


class MType:
    """A class representing a melody token based on pitch interval and IOI ratio classifications."""

    def __init__(self, pitch_interval: int, ioi_ratio: float):
        """Initialize an M-Type token.

        Parameters
        ----------
        pitch_interval : int
            The pitch interval classification
        ioi_ratio : float
            The IOI ratio classification
        """
        self.pitch_interval = pitch_interval
        self.ioi_ratio = ioi_ratio

    def __str__(self) -> str:
        """Return string representation of the M-Type token."""
        return f"({self.pitch_interval}, {self.ioi_ratio})"

    def __repr__(self) -> str:
        """Return string representation of the M-Type token."""
        return self.__str__()

    def __eq__(self, other) -> bool:
        """Check if two M-Type tokens are equal."""
        if not isinstance(other, MType):
            return False
        return (
            self.pitch_interval == other.pitch_interval
            and self.ioi_ratio == other.ioi_ratio
        )

    def __hash__(self) -> int:
        """Return hash value of the M-Type token."""
        return hash((self.pitch_interval, self.ioi_ratio))


class MelodyTokenizer:
    """Base class for melody tokenization strategies."""


class FantasticTokenizer(MelodyTokenizer):
    """FANTASTIC melody tokenization using classified interval and IOI-ratio m-types."""

    def __init__(self, scheme: str = "FANTASTIC"):
        """Initialize the tokenizer with a specific interval classification scheme.

        Parameters
        ----------
        scheme : str, optional
            The scheme to use for pitch interval classification, by default "FANTASTIC"
            Options: "FANTASTIC", "SIMILE"
        """
        super().__init__()
        self.scheme = scheme
        self.phrases: list[MType] = []
        self.ngram_counter = NGramCounter()

    def _calculate_iois(self, starts: List[float]) -> List[float]:
        """Calculate inter-onset intervals from start times."""
        return [starts[i] - starts[i - 1] for i in range(1, len(starts))]

    def _calculate_ioi_ratios(self, iois: List[float]) -> List[float]:
        """Calculate IOI ratios from inter-onset intervals."""
        ratios = [None]
        ratios.extend([iois[i] / iois[i - 1] for i in range(1, len(iois))])
        return ratios

    def _classify_pitch_interval(self, interval: int, scheme: Optional[str] = None) -> int:
        """Classify a pitch interval into a category."""
        scheme = scheme or self.scheme
        abs_interval = abs(interval)

        if scheme == "FANTASTIC":
            # Müllensiefen (2009), Table 1 and section 6.2.1: signed
            # diatonic classes, with separate tritone and compound classes.
            # Integer codes retain the existing MType API: 0 = unison;
            # +/-1..9 = second, third, fourth, tritone, fifth, sixth,
            # seventh, octave, larger than an octave.
            if interval == 0:
                return 0
            classes = {1: 1, 2: 1, 3: 2, 4: 2, 5: 3, 6: 4,
                       7: 5, 8: 6, 9: 6, 10: 7, 11: 7, 12: 8}
            magnitude = classes.get(abs_interval, 9)
            return magnitude if interval > 0 else -magnitude

        if scheme == "SIMILE":
            if interval == 0:
                return 0
            if 1 <= interval <= 2:
                return 1
            if 3 <= interval <= 4:
                return 2
            if 5 <= interval <= 7:
                return 3
            if interval > 7:
                return 4
            if -2 <= interval <= -1:
                return -1
            if -4 <= interval <= -3:
                return -2
            if -7 <= interval <= -5:
                return -3
            if interval < -7:
                return -4
            return None

        raise ValueError(f"Unknown interval classification scheme: {scheme}")

    def _classify_ioi_ratio(self, ratio: float) -> float:
        """Classify an IOI ratio into a category."""
        if ratio is None:
            return 0
        if ratio < 0.8118987:
            return 1
        if ratio < 1.4945858:
            return 2
        return 3

    def tokenize_melody(
        self, pitches: List[int], starts: List[float], ends: List[float]
    ) -> List[MType]:
        """Tokenize a melody into M-Type tokens."""
        if len(pitches) < 2:
            self.phrases = []
            self.ngram_counter.reset()
            return []

        pitch_intervals = [pitches[i] - pitches[i - 1] for i in range(1, len(pitches))]
        iois = self._calculate_iois(starts)
        ioi_ratios = self._calculate_ioi_ratios(iois)

        tokens = []
        for index in range(len(pitch_intervals)):
            pitch_class = self._classify_pitch_interval(pitch_intervals[index])
            ioi_class = self._classify_ioi_ratio(ioi_ratios[index])
            tokens.append(MType(pitch_class, ioi_class))

        self.phrases = tokens
        self.ngram_counter.count_ngrams(tokens)
        return tokens

    def ngram_counts(self, n: Optional[int] = None) -> Dict:
        """Get n-gram counts for the current melody."""
        return self.ngram_counter.get_counts(n)

    def tokenize_phrases(
        self, melody: Melody, phrase_gap: float = 1.5
    ) -> List[List[MType]]:
        """Tokenize phrases separately, preserving boundaries for n-gram counts.

        ``phrase_gap`` is an inter-onset threshold in quarter notes. The
        first interval of each phrase retains rhythm class 0 (no preceding
        IOI ratio); it must not be joined to the preceding phrase.
        ``ngram_counts()`` is replaced with the summed within-phrase counts.
        """
        phrases = [
            self.tokenize_melody(segment.pitches, segment.starts, segment.ends)
            for segment in self.segment_melody(melody, phrase_gap, units="quarters")
        ]
        self.phrases = [token for phrase in phrases for token in phrase]
        self.ngram_counter.count_sequences(phrases)
        return phrases

    def segment_melody(
        self, melody: Melody, phrase_gap: float = 1.5, units: str = "quarters"
    ) -> List[Melody]:
        """Split after an IOI gap exceeding the threshold in the requested units.

        Quarter-note gaps use the melody's tempo map; the notes returned by
        each segment retain seconds as their timing unit.
        A tolerance of 1e-9 in the requested units absorbs conversion roundoff.
        """
        assert units in ["seconds", "quarters"]

        phrases = []
        current_phrase_pitches = []
        current_phrase_starts = []
        current_phrase_ends = []

        onsets = (
            _seconds_to_beats(melody.starts, melody.tempo_changes)
            if units == "quarters" else melody.starts
        )
        # The gap belongs before the current note, not after it.
        iois = [None] + list(np.diff(onsets))

        for pitch, start, end, ioi in zip(melody.pitches, melody.starts, melody.ends, iois):
            need_new_phrase = (
                len(current_phrase_pitches) > 0 and ioi is not None
                and ioi > phrase_gap + PHRASE_GAP_TOLERANCE
            )

            if need_new_phrase:
                start_time = current_phrase_starts[0]
                adjusted_starts = [s - start_time for s in current_phrase_starts]
                adjusted_ends = [e - start_time for e in current_phrase_ends]

                phrase_pitches = current_phrase_pitches.copy()
                midi_data = {
                    "pitches": phrase_pitches,
                    "starts": adjusted_starts,
                    "ends": adjusted_ends,
                    "MIDI Sequence": ", ".join(
                        f"Note(start={s:.6f}, end={e:.6f}, pitch={p}, velocity=90)"
                        for p, s, e in zip(
                            phrase_pitches, adjusted_starts, adjusted_ends
                        )
                    ),
                }

                phrases.append(Melody(midi_data, tempo=melody.tempo))

                current_phrase_pitches = []
                current_phrase_starts = []
                current_phrase_ends = []

            current_phrase_pitches.append(pitch)
            current_phrase_starts.append(start)
            current_phrase_ends.append(end)

        if len(current_phrase_pitches) > 0:
            start_time = current_phrase_starts[0]
            adjusted_starts = [s - start_time for s in current_phrase_starts]
            adjusted_ends = [e - start_time for e in current_phrase_ends]

            midi_data = {
                "pitches": current_phrase_pitches,
                "starts": adjusted_starts,
                "ends": adjusted_ends,
                "MIDI Sequence": ", ".join(
                    f"Note(start={s:.6f}, end={e:.6f}, pitch={p}, velocity=90)"
                    for p, s, e in zip(
                        current_phrase_pitches, adjusted_starts, adjusted_ends
                    )
                ),
            }

            phrases.append(Melody(midi_data, tempo=melody.tempo))

        return phrases


def _must_distribution_key(value: Any) -> Hashable:
    """Convert a MUST distribution label to a hashable dict key."""
    if isinstance(value, np.ndarray):
        flat = value.ravel()
        if flat.size == 1:
            value = flat.item()
        else:
            return tuple(_must_distribution_key(item) for item in flat.tolist())
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return float(value)
    return value


@dataclass(frozen=True)
class MustDistribution:
    """Normalized MUST distribution weights with their category labels."""

    values: np.ndarray
    weights: np.ndarray

    def as_dict(self) -> dict[Hashable, float]:
        """Map each category label to its normalized weight."""
        result: dict[Hashable, float] = {}
        for value, weight in zip(self.values, self.weights):
            result[_must_distribution_key(value)] = float(weight)
        return result

    def entropy(self) -> float:
        """Shannon entropy (natural log) of the weight vector."""
        from melody_features.algorithms.must import must_shannon_entropy

        return must_shannon_entropy(self.weights)


_MUST_TOKENIZER_CACHE_SIZE = 256


@lru_cache(maxsize=_MUST_TOKENIZER_CACHE_SIZE)
def _pitch_tokens_from_tuple(pitches: tuple[int, ...]) -> np.ndarray:
    """Cached pitch-token array for a melody's pitch sequence.

    `get_all_features` invokes every `@must`/`complexity` feature function
    independently for the same melody (e.g. `pdist1`, `pdist2`, `idist1`,
    `p1_entropy`, `p2_entropy`, `i1_entropy` ...), and several of them need
    the exact same tokenized pitch sequence. Keying on the melody's pitch
    values (rather than rebuilding an array per call) means that work
    happens once and is reused by every feature that asks for it.
    """
    return np.asarray(pitches, dtype=int)


@lru_cache(maxsize=_MUST_TOKENIZER_CACHE_SIZE)
def _duration_tokens_from_tuple(
    starts: tuple[float, ...],
    ends: tuple[float, ...],
    tempo: float,
    tempo_changes: Optional[tuple[tuple[float, float], ...]] = None,
) -> tuple[float, ...]:
    """Cached beat-duration tokens (MUST `ddist*` convention) for a melody.

    Durations are in quarter notes under the tempo map (#36).
    """
    durations = np.asarray(
        _get_durations(list(starts), list(ends), tempo, tempo_changes),
        dtype=float,
    )
    if durations.size == 0:
        return ()
    return tuple(np.round(durations[:-1], 2).tolist())


@lru_cache(maxsize=_MUST_TOKENIZER_CACHE_SIZE)
def _pdist1_from_tuple(pitches: tuple[int, ...]) -> "MustDistribution":
    return MustTokenizer.pitch_distribution(_pitch_tokens_from_tuple(pitches))


@lru_cache(maxsize=_MUST_TOKENIZER_CACHE_SIZE)
def _pdist2_from_tuple(pitches: tuple[int, ...]) -> "MustDistribution":
    tokens = _pitch_tokens_from_tuple(pitches)
    if len(tokens) < 2:
        return MustDistribution(values=np.array([]), weights=np.array([]))
    pairs = np.column_stack([tokens[:-1], tokens[1:]])
    return MustTokenizer._tuple_distribution(pairs)


@lru_cache(maxsize=_MUST_TOKENIZER_CACHE_SIZE)
def _pdist3_from_tuple(pitches: tuple[int, ...]) -> "MustDistribution":
    tokens = _pitch_tokens_from_tuple(pitches)
    if len(tokens) < 3:
        return MustDistribution(values=np.array([]), weights=np.array([]))
    triples = np.column_stack([tokens[:-2], tokens[1:-1], tokens[2:]])
    return MustTokenizer._tuple_distribution(triples)


@lru_cache(maxsize=_MUST_TOKENIZER_CACHE_SIZE)
def _idist1_from_tuple(pitches: tuple[int, ...]) -> "MustDistribution":
    pitch_dist = _pdist2_from_tuple(pitches)
    if pitch_dist.values.size == 0:
        return MustDistribution(values=np.array([]), weights=np.array([]))
    return MustTokenizer._marginalize_intervals(pitch_dist.values, pitch_dist.weights)


@lru_cache(maxsize=_MUST_TOKENIZER_CACHE_SIZE)
def _idist2_from_tuple(pitches: tuple[int, ...]) -> "MustDistribution":
    pitch_dist = _pdist3_from_tuple(pitches)
    if pitch_dist.values.size == 0:
        return MustDistribution(values=np.array([]), weights=np.array([]))
    return MustTokenizer._marginalize_intervals(pitch_dist.values, pitch_dist.weights)


@lru_cache(maxsize=_MUST_TOKENIZER_CACHE_SIZE)
def _ddist1_from_tuple(durations: tuple[float, ...]) -> "MustDistribution":
    arr = np.asarray(durations, dtype=float)
    if arr.size == 0:
        return MustDistribution(values=np.array([]), weights=np.array([0.0]))
    values, counts = np.unique(arr, return_counts=True)
    weights = counts.astype(float) / counts.sum()
    return MustDistribution(values=values, weights=weights)


@lru_cache(maxsize=_MUST_TOKENIZER_CACHE_SIZE)
def _ddist2_from_tuple(durations: tuple[float, ...]) -> "MustDistribution":
    arr = np.asarray(durations, dtype=float)
    if len(arr) < 2:
        return MustDistribution(values=np.array([]), weights=np.array([]))
    pairs = np.column_stack([arr[:-1], arr[1:]])
    return MustTokenizer._tuple_distribution(pairs)


@lru_cache(maxsize=_MUST_TOKENIZER_CACHE_SIZE)
def _ddist3_from_tuple(durations: tuple[float, ...]) -> "MustDistribution":
    arr = np.asarray(durations, dtype=float)
    if len(arr) < 3:
        return MustDistribution(values=np.array([]), weights=np.array([1.0]))
    triples = np.column_stack([arr[:-2], arr[1:-1], arr[2:]])
    unique_triples = np.unique(triples, axis=0)
    weights = []
    for triple in unique_triples:
        weights.append(float(np.sum(triples == triple)))
    weights_arr = np.asarray(weights, dtype=float)
    return MustDistribution(values=unique_triples, weights=weights_arr / weights_arr.sum())


class MustTokenizer(MelodyTokenizer):
    """MUST distribution tokenization (Clemente et al., 2020).

    Implements `pdist*`, `idist*`, and `ddist*` on notematrix-style timing:
    onsets and durations in beats.

    Note
    ----
    `get_all_features` calls every `@must`/`complexity` feature function
    independently for a given melody, and several of those functions need
    the same underlying distribution (`idist1` and `i1_entropy` both need
    `pdist2`; `pdist2` is also requested directly as its own feature; and
    so on). Rather than re-tokenizing and re-counting the melody from
    scratch on every one of those calls, the methods below delegate to
    module-level `lru_cache`-backed functions keyed on the melody's
    hashable pitch/duration tokens -- the same memoization pattern already
    used for the jSymbolic beat-histogram features in
    `feature_definitions/timing.py`. A given melody's `pdist2` is then
    computed once and reused by every feature that needs it, regardless of
    which `MustTokenizer` instance (or module) asks for it.
    """

    def pitch_tokens(self, melody: Melody) -> np.ndarray:
        """Raw MIDI pitch values (MUST notematrix column 4)."""
        return _pitch_tokens_from_tuple(self._pitch_key(melody))

    def duration_tokens(self, melody: Melody) -> np.ndarray:
        """Beat durations for all notes except the last, rounded to 2 dp."""
        return np.asarray(self._duration_key(melody), dtype=float)

    @staticmethod
    def _pitch_key(melody: Melody) -> tuple[int, ...]:
        """Hashable pitch sequence used as the cache key for pitch distributions."""
        return tuple(int(p) for p in melody.pitches)

    @staticmethod
    def _duration_key(melody: Melody) -> tuple[float, ...]:
        """Hashable beat-duration sequence used as the cache key for duration distributions."""
        return _duration_tokens_from_tuple(
            tuple(float(s) for s in melody.starts),
            tuple(float(e) for e in melody.ends),
            float(melody.tempo),
            tuple((float(t), float(bpm)) for t, bpm in getattr(melody, "tempo_changes", None) or ()),
        )

    @staticmethod
    def pitch_distribution(pitches: np.ndarray) -> MustDistribution:
        """Marginal pitch distribution (`pdist1` on a pitch vector)."""
        pitches = np.asarray(pitches, dtype=int)
        if pitches.size == 0:
            return MustDistribution(values=np.array([]), weights=np.array([0.0]))
        values, counts = np.unique(pitches, return_counts=True)
        weights = counts.astype(float) / counts.sum()
        return MustDistribution(values=values, weights=weights)

    @staticmethod
    def _tuple_distribution(rows: np.ndarray) -> MustDistribution:
        if rows.size == 0:
            return MustDistribution(values=np.array([]), weights=np.array([]))
        _, inverse = np.unique(rows, axis=0, return_inverse=True)
        counts = np.bincount(inverse)
        values = np.unique(rows, axis=0)
        weights = counts.astype(float) / counts.sum()
        return MustDistribution(values=values, weights=weights)

    @staticmethod
    def _marginalize_intervals(
        pitch_rows: np.ndarray,
        pitch_weights: np.ndarray,
    ) -> MustDistribution:
        """Interval marginal from pitch n-tuple distribution (`idist*`)."""
        if pitch_rows.size == 0:
            return MustDistribution(values=np.array([]), weights=np.array([]))
        interval_diffs = np.diff(pitch_rows, axis=1)
        unique_intervals = np.unique(interval_diffs, axis=0)
        weights = []
        for interval in unique_intervals:
            mask = np.all(interval_diffs == interval, axis=1)
            weights.append(float(pitch_weights[mask].sum()))
        return MustDistribution(values=unique_intervals, weights=np.asarray(weights, dtype=float))

    def pdist1(self, melody: Melody) -> MustDistribution:
        """Pitch distribution (MUST `pdist1.m`)."""
        return _pdist1_from_tuple(self._pitch_key(melody))

    def pdist2(self, melody: Melody) -> MustDistribution:
        """2-tuple pitch distribution (MUST `pdist2.m`)."""
        return _pdist2_from_tuple(self._pitch_key(melody))

    def pdist3(self, melody: Melody) -> MustDistribution:
        """3-tuple pitch distribution (MUST `pdist3.m`)."""
        return _pdist3_from_tuple(self._pitch_key(melody))

    def idist1(self, melody: Melody) -> MustDistribution:
        """Interval distribution marginalized from `pdist2` (MUST `idist1.m`)."""
        return _idist1_from_tuple(self._pitch_key(melody))

    def idist2(self, melody: Melody) -> MustDistribution:
        """2-interval distribution marginalized from `pdist3` (MUST `idist2.m`)."""
        return _idist2_from_tuple(self._pitch_key(melody))

    def ddist1(self, melody: Melody) -> MustDistribution:
        """Duration distribution in beats (MUST `ddist1.m`)."""
        return _ddist1_from_tuple(self._duration_key(melody))

    def ddist2(self, melody: Melody) -> MustDistribution:
        """2-tuple duration distribution (MUST `ddist2.m`)."""
        return _ddist2_from_tuple(self._duration_key(melody))

    def ddist3(self, melody: Melody) -> MustDistribution:
        """3-tuple duration distribution (MUST `ddist3.m`)."""
        return _ddist3_from_tuple(self._duration_key(melody))


__all__ = [
    "MType",
    "MelodyTokenizer",
    "FantasticTokenizer",
    "MustDistribution",
    "MustTokenizer",
]
