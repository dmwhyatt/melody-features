"""FANTASTIC 1.0 summary features, phrase by phrase, as the R code computes them.

Used only when ``fantastic_parity=True``. By default melody-features computes
its FANTASTIC columns over the whole melody, following the definitions in the
FANTASTIC technical report (Müllensiefen, 2009). The R code instead
computes each summary feature on every phrase of 3 to 23 notes
(``summary.phr.features``) and gives the melody the mean over its phrases,
or the most frequent value for a label (``compute.features``). This module
reproduces that, bugs and quirks included (see "Reproducing the FANTASTIC
R code" in the usage guide):

- pitch, interval and duration entropies are divided by log2 of 24, 23 and
  24, the phrase length limit, whatever the alphabet;
- ``modal_interval`` and ``modal_duration`` are the position of the mode in
  the sorted table of values (``which(table(x) == max(table(x)))``), counted
  from 1, not the value itself; the last mode is taken when there is a tie;
- duration ratios are rounded to 2 decimal places before they are compared,
  so a ratio of 1/3 is never counted as dotted, and any ratio that rounds to
  2 (a dotted note followed by its undotted value, 1.5, included) counts as
  a half transition;
- the key profile correlations weight each pitch class by pitch number
  times duration in sixteenths;
- the interpolation contour keeps turning points only when there are at
  least 2 candidates, and weights each gradient by ``round(10 * duration)``;
- the polynomial contour is left undefined (NaN) for phrases longer than 30
  seconds.

The phrase summary was checked against FANTASTIC's R code on the reference
melodies in ``tests/fantastic_reference``.
"""

from __future__ import annotations

import math
from collections import Counter
from typing import Any, Optional

import numpy as np

__all__ = [
    "FANTASTIC_SUMMARY_FEATURES",
    "fantastic_phrase_summary",
    "fantastic_melody_summary",
]

# R label -> melody-features label for the Huron contour.
_HURON_LABELS = {
    "convex": "convex",
    "asc-horiz": "ascending-horizontal",
    "ascending": "ascending",
    "horizontal": "horizontal",
    "horiz-desc": "horizontal-descending",
    "horiz-asc": "horizontal-ascending",
    "desc-horiz": "descending-horizontal",
    "descending": "descending",
    "concave": "concave",
}

_MAJOR = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
_MINOR = np.array([6.33, 2.68, 3.52, 5.38, 2.6, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])
# Column k (0-11) is the major profile of tonic k, column 12+k the minor one.
_KEY_PROFILES = np.column_stack(
    [np.roll(_MAJOR, k) for k in range(12)] + [np.roll(_MINOR, k) for k in range(12)]
)

PHRASE_LENGTH_LIMIT = 24

# Package feature name -> the category of get_all_features output it belongs to.
FANTASTIC_SUMMARY_FEATURES: dict[str, str] = {
    "pitch_range": "pitch_features",
    "pitch_standard_deviation": "pitch_features",
    "pitch_entropy": "complexity_features",
    "interval_entropy": "complexity_features",
    "duration_entropy": "complexity_features",
    "absolute_interval_range": "interval_features",
    "mean_absolute_interval": "interval_features",
    "standard_deviation_absolute_interval": "interval_features",
    "modal_interval": "interval_features",
    "duration_range": "rhythm_features",
    "modal_duration": "rhythm_features",
    "equal_duration_transitions": "rhythm_features",
    "half_duration_transitions": "rhythm_features",
    "dotted_duration_transitions": "rhythm_features",
    "length": "rhythm_features",
    "global_duration": "rhythm_features",
    "note_density": "rhythm_features",
    "tonalness": "tonality_features",
    "tonal_clarity": "tonality_features",
    "tonal_spike": "tonality_features",
    "mode": "tonality_features",
    "huron_contour": "contour_features",
    "interpolation_contour_global_direction": "contour_features",
    "interpolation_contour_mean_gradient": "contour_features",
    "interpolation_contour_gradient_std": "contour_features",
    "interpolation_contour_direction_changes": "contour_features",
    "interpolation_contour_class_label": "contour_features",
    "step_contour_global_variation": "contour_features",
    "step_contour_global_direction": "contour_features",
    "step_contour_local_variation": "contour_features",
    "polynomial_contour_coefficients": "contour_features",
}

# Labels: the melody gets the most frequent value over its phrases.
_LABEL_FEATURES = {
    "mode",
    "huron_contour",
    "interpolation_contour_global_direction",
    "interpolation_contour_class_label",
}


def _sd(x: np.ndarray) -> float:
    """Sample standard deviation, as R's ``sqrt(var(x))``; NaN below 2 values."""
    return float(np.std(x, ddof=1)) if len(x) > 1 else float("nan")


def _entropy(values: np.ndarray, alphabet_size: int) -> float:
    _, counts = np.unique(values, return_counts=True)
    p = counts / counts.sum()
    return float(-(p * np.log2(p)).sum() / math.log2(alphabet_size))


def _mode_position(values: np.ndarray) -> int:
    """Position, from 1, of the last mode in the sorted table of values."""
    _, counts = np.unique(values, return_counts=True)
    return int(np.flatnonzero(counts == counts.max())[-1] + 1)


def _cor(x: np.ndarray, y: np.ndarray) -> float:
    if np.std(x) == 0 or np.std(y) == 0:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def _tonality(pitches: np.ndarray, dur16: np.ndarray) -> dict[str, Any]:
    weights = np.zeros(12)
    np.add.at(weights, pitches % 12, pitches * dur16)
    corrs = np.array([_cor(_KEY_PROFILES[:, k], weights) for k in range(24)])
    if np.isnan(corrs).all():
        # Every weight is 0 (all dur16 are 0, or every pitch is 0, since R
        # weights by pitch * dur16). R stops with an error here; the phrase
        # has no key, so its mode is left out of the melody's summary.
        nan = float("nan")
        return {"tonalness": nan, "tonal_clarity": nan, "tonal_spike": nan, "mode": None}
    ordered = np.sort(corrs)[::-1]
    a0, a1 = ordered[0], ordered[1]
    positive = corrs[corrs > 0]
    return {
        "tonalness": float(a0),
        "tonal_clarity": float(a0 / a1),
        "tonal_spike": float(a0 / positive.sum()) if positive.size else float("nan"),
        "mode": "minor" if int(np.argmax(corrs)) >= 12 else "major",
    }


def _huron(pitches: np.ndarray) -> str:
    first, last = pitches[0], pitches[-1]
    # R's round() rounds halves to even, as numpy does.
    average = float(np.round(np.mean(pitches[1:-1])))
    if average > first:
        label = "convex" if last < average else "asc-horiz" if last == average else "ascending"
    elif average == first:
        label = "horizontal" if last == average else "horiz-desc" if last < average else "horiz-asc"
    else:
        label = "desc-horiz" if last == average else "descending" if last < average else "concave"
    return _HURON_LABELS[label]


def _interpolation_gradients(onsets: np.ndarray, pitches: np.ndarray) -> np.ndarray:
    """FANTASTIC's ``line.contour``: gradients repeated by ``round(10 * duration)``."""
    n = len(pitches)
    p = pitches
    candidates = [0]
    if n in (3, 4):
        for i in range(1, n - 1):
            if (p[i] > p[i - 1] and p[i] > p[i + 1]) or (p[i] < p[i - 1] and p[i] < p[i + 1]):
                candidates.append(i)
    else:
        for i in range(2, n - 2):
            if (
                (p[i - 1] < p[i] > p[i + 1])
                or (p[i - 1] > p[i] < p[i + 1])
                or (p[i - 1] == p[i] and p[i - 2] < p[i] and p[i] > p[i + 1])
                or (p[i - 1] < p[i] and p[i] == p[i + 1] and p[i + 2] > p[i])
                or (p[i - 1] == p[i] and p[i - 2] > p[i] and p[i] < p[i + 1])
                or (p[i - 1] > p[i] and p[i] == p[i + 1] and p[i + 2] < p[i])
            ):
                candidates.append(i)

    turning = [0]
    # The R code counts the first note among the candidates, so a single
    # interior candidate is ignored.
    if len(candidates) > 2:
        candidate_onsets = {onsets[i] for i in candidates}
        for i in range(1, n - 1):
            if onsets[i] in candidate_onsets and p[i - 1] != p[i + 1]:
                turning.append(i)
    turning.append(n - 1)

    t_pitch = p[turning].astype(float)
    t_onset = onsets[turning]
    durations = np.diff(t_onset)
    with np.errstate(divide="ignore", invalid="ignore"):
        gradients = np.diff(t_pitch) / durations
    repeats = np.round(10 * durations).astype(int)
    return np.repeat(gradients, np.maximum(repeats, 0))


def _r_seq_out(n_points: int, length_out: int = 4) -> np.ndarray:
    """``seq.int(1, n_points, length.out = 4)``, as ``approx`` uses it."""
    if n_points == 1:
        return np.ones(length_out)
    by = (n_points - 1) / (length_out - 1)
    out = 1 + np.arange(length_out) * by
    out[-1] = n_points
    return out


def _r_sum(values: np.ndarray) -> float:
    """Sum as R's ``sum()`` does it: in order, in long double.

    The gradients of a contour that ends where it starts sum to 0 only up to
    rounding, so the sign of the sum depends on the order of the additions.
    """
    total = np.longdouble(0)
    for v in values:
        total += np.longdouble(v)
    return float(total)


def _interpolation_features(gradients: np.ndarray) -> dict[str, Any]:
    nan = float("nan")
    if gradients.size == 0:
        return {
            "interpolation_contour_global_direction": 0,
            "interpolation_contour_mean_gradient": nan,
            "interpolation_contour_gradient_std": nan,
            "interpolation_contour_direction_changes": 0.0,
            "interpolation_contour_class_label": None,
        }
    n_changes = np.sum(np.abs(np.sign(np.diff(gradients))))
    signs = np.sign(gradients[:-1] * gradients[1:])
    reversals = abs(np.sum(signs[signs == -1]))
    direction_changes = reversals / n_changes if n_changes else 0.0

    # approx(..., method = "constant", rule = 2, n = 4): the value at the
    # last point at or before each of 4 evenly spaced positions.
    positions = _r_seq_out(len(gradients))
    reduced = gradients[np.floor(positions).astype(int) - 1] / 4
    codes = np.select(
        [reduced >= 1.45, reduced >= 0.45, reduced > -0.45, reduced > -1.45],
        [2, 1, 0, -1],
        default=-2,
    )
    return {
        "interpolation_contour_global_direction": int(np.sign(_r_sum(gradients))),
        "interpolation_contour_mean_gradient": float(np.mean(np.abs(gradients))),
        "interpolation_contour_gradient_std": _sd(gradients),
        "interpolation_contour_direction_changes": float(direction_changes),
        "interpolation_contour_class_label": "".join("abcde"[c + 2] for c in codes),
    }


def _step_contour(pitches: np.ndarray, dur16: np.ndarray) -> np.ndarray:
    norm = dur16 / dur16.sum() * 64
    repeats = np.round(norm).astype(int)
    if np.count_nonzero(repeats > 0) < 2:
        repeats = repeats + 1
    return np.repeat(pitches, repeats)


def _step_features(vector: np.ndarray) -> dict[str, float]:
    local = float(np.mean(np.abs(np.diff(vector)))) if len(vector) > 1 else float("nan")
    direction = 0.0 if local == 0 else _cor(vector.astype(float), np.arange(1, len(vector) + 1))
    return {
        "step_contour_global_variation": _sd(vector.astype(float)),
        "step_contour_global_direction": direction,
        "step_contour_local_variation": local,
    }


def _polynomial(onsets: np.ndarray, pitches: np.ndarray, local_variation: float) -> list[float]:
    from melody_features.contour.polynomial_contour import PolynomialContour

    if local_variation == 0:
        return [0.0, 0.0, 0.0]
    if onsets[-1] - onsets[0] > 30:
        return [float("nan")] * 3
    centred = onsets - (onsets[0] + (onsets[-1] - onsets[0]) / 2)
    m = min(max(2, len(onsets) // 2), PolynomialContour.MAX_DEGREE)
    fitter = PolynomialContour.__new__(PolynomialContour)
    return fitter.select_model(list(centred), list(pitches), m)


def fantastic_phrase_summary(
    pitches, onsets, durations, dur16
) -> dict[str, Any]:
    """Summary features of one phrase, as FANTASTIC's ``summary.phr.features``.

    Parameters
    ----------
    pitches : sequence of int
        MIDI pitches
    onsets : sequence of float
        Onsets in seconds
    durations : sequence of float
        Sounding durations in seconds
    dur16 : sequence of float
        Sounding durations in sixteenth notes

    Returns
    -------
    dict
        Features keyed by melody-features names (see
        :data:`FANTASTIC_SUMMARY_FEATURES`)
    """
    p = np.asarray(pitches, dtype=int)
    t = np.asarray(onsets, dtype=float)
    d = np.asarray(durations, dtype=float)
    d16 = np.asarray(dur16, dtype=float)
    intervals = np.diff(p)
    abs_int = np.abs(intervals)

    with np.errstate(divide="ignore", invalid="ignore"):
        ratios = np.round(d16[:-1] / d16[1:], 2)
    n_ratios = len(ratios)
    equal = np.sum(ratios == 1) / n_ratios
    half = (np.sum(ratios == 0.5) + np.sum(np.round(ratios) == 2)) / n_ratios
    dotted = (np.sum(ratios == 1 / 3) + np.sum(np.round(ratios) == 3)) / n_ratios

    global_duration = float(t[-1] - t[0])
    features: dict[str, Any] = {
        "pitch_range": int(p.max() - p.min()),
        "pitch_standard_deviation": _sd(p.astype(float)),
        "pitch_entropy": _entropy(p, PHRASE_LENGTH_LIMIT),
        "absolute_interval_range": int(abs_int.max() - abs_int.min()),
        "mean_absolute_interval": float(abs_int.mean()),
        "standard_deviation_absolute_interval": _sd(abs_int.astype(float)),
        "modal_interval": _mode_position(intervals),
        "interval_entropy": _entropy(intervals, PHRASE_LENGTH_LIMIT - 1),
        "duration_range": float(d.max() - d.min()),
        "modal_duration": _mode_position(d16),
        "duration_entropy": _entropy(d16, PHRASE_LENGTH_LIMIT),
        "equal_duration_transitions": float(equal),
        "half_duration_transitions": float(half),
        "dotted_duration_transitions": float(dotted),
        "length": len(p),
        "global_duration": global_duration,
        "note_density": len(p) / global_duration if global_duration else float("nan"),
    }
    features.update(_tonality(p, d16))
    features["huron_contour"] = _huron(p)
    features.update(_interpolation_features(_interpolation_gradients(t, p)))
    step = _step_features(_step_contour(p, d16))
    features.update(step)
    features["polynomial_contour_coefficients"] = _polynomial(
        t, p, step["step_contour_local_variation"]
    )
    return features


def _most_frequent(values: list) -> Any:
    """R's ``names(which(table(x) == max(table(x))))[1]``: ties go to the first in sorted order."""
    present = [v for v in values if v is not None]
    if not present:
        return None
    counts = Counter(present)
    top = max(counts.values())
    return sorted((v for v, c in counts.items() if c == top), key=lambda v: (str(type(v)), v))[0]


def fantastic_melody_summary(melody, phrase_gap: float = 1.5) -> dict[str, Any]:
    """FANTASTIC's melody-level summary features, averaged over phrases.

    The melody is cut into phrases at gaps longer than ``phrase_gap``
    quarter notes. Phrases of 3 to 23 notes are analysed; the melody gets the
    mean of each numeric feature over them (NaN values left out), and the
    most frequent value of each label. A melody with no such phrase gets NaN
    (None for labels).
    """
    from melody_features.algorithms.pitch_spelling import _seconds_to_beats
    from melody_features.melody_tokenizer import phrase_bounds, phrase_is_analysed

    pitches = np.asarray(melody.pitches, dtype=int)
    starts = np.asarray(melody.starts, dtype=float)
    ends = np.asarray(melody.ends, dtype=float)
    tempo_map = getattr(melody, "tempo_changes", None) or [(0.0, melody.tempo)]
    dur16 = 4.0 * (
        np.asarray(_seconds_to_beats(list(ends), tempo_map))
        - np.asarray(_seconds_to_beats(list(starts), tempo_map))
    )

    rows = []
    if len(pitches):
        for start, stop in phrase_bounds(melody, phrase_gap):
            if not phrase_is_analysed(stop - start):
                continue
            s = slice(start, stop)
            rows.append(
                fantastic_phrase_summary(pitches[s], starts[s], ends[s] - starts[s], dur16[s])
            )

    result: dict[str, Any] = {}
    for name in FANTASTIC_SUMMARY_FEATURES:
        values = [row[name] for row in rows]
        if name in _LABEL_FEATURES:
            result[name] = _most_frequent(values)
        elif name == "polynomial_contour_coefficients":
            if values:
                with np.errstate(invalid="ignore"), _quiet():
                    result[name] = [float(x) for x in np.nanmean(np.array(values, dtype=float), axis=0)]
            else:
                result[name] = [float("nan")] * 3
        else:
            result[name] = _nanmean(values)
    return result


def _nanmean(values: list) -> float:
    arr = np.array(values, dtype=float)
    arr = arr[~np.isnan(arr)]
    return float(arr.mean()) if arr.size else float("nan")


class _quiet:
    def __enter__(self):
        import warnings

        self._ctx = warnings.catch_warnings()
        self._ctx.__enter__()
        warnings.simplefilter("ignore", RuntimeWarning)

    def __exit__(self, *exc):
        return self._ctx.__exit__(*exc)


def apply_fantastic_summary(
    features: dict, summary: dict, category: Optional[str] = None
) -> None:
    """Overwrite the summary features in ``features`` with ``summary``, in place.

    With ``category``, ``features`` is the dict of that category of
    :func:`~melody_features.features.get_all_features` output; otherwise it is
    a flat dict of feature names.
    """
    for name, value in summary.items():
        if category is not None and FANTASTIC_SUMMARY_FEATURES[name] != category:
            continue
        if name in features:
            features[name] = value
