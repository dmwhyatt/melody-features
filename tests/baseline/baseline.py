"""Record and compare complete feature tables against a stored baseline.

The baseline is the output of ``get_all_features`` (IDyOM skipped) for a
fixed, seeded sample of the bundled Essen collection and for every MIDI file
in ``tests/fixtures/midi``. ``test_baseline.py`` fails when any value changes,
so a change to feature values is always deliberate and visible:

    python tests/baseline/baseline.py report   # list what differs
    python tests/baseline/baseline.py update   # accept the current values

A pull request that runs ``update`` should paste the ``report`` output into
its description; that is the source for the changelog's list of changed
features.
"""

from __future__ import annotations

import gzip
import json
import logging
import math
import random
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
BASELINE_FILE = HERE / "feature_baseline.json.gz"
FIXTURE_DIR = HERE.parent / "fixtures" / "midi"

ESSEN_SAMPLE_SIZE = 60
ESSEN_SEED = 20261214

# Columns whose values are not reproducible between runs. Listed here rather
# than compared, with the issue that tracks each one.
NONDETERMINISTIC = {
    "expectation.temperley_likelihood",  # random.choices, #38
}

RTOL = 1e-6
ATOL = 1e-9

# Some columns turn a float into a discrete result: an argmax over bins, the
# sign of a sum, or a histogram bin. When the float is at a tie (or at zero) to within rounding
# noise, the result depends on summation order, which differs between CPUs and
# numpy versions. For these columns the tolerance is applied to the underlying
# float instead: a differing value is accepted only when that row's float is at
# a tie within RTOL/ATOL. See ``_ambiguous``.

# Pick a beat-histogram bin by argmax (also ``*_tempo_standardized``).
PULSE_COLUMNS = {
    "timing.strongest_rhythmic_pulse",
    "timing.second_strongest_rhythmic_pulse",
    "timing.harmonicity_of_two_strongest_rhythmic_pulses",
    "timing.strength_ratio_of_two_strongest_rhythmic_pulses",
}
# Every value read from the beat histogram. A melody with fewer than two
# notes has no inter-onset structure, so its histogram is rounding noise
# normalised by a near-zero total and every one of these differs by platform
# (one_note.mid on macOS). Such rows are listed, not compared; P4a makes them
# NaN.
BEAT_HISTOGRAM_COLUMNS = PULSE_COLUMNS | {
    "timing.combined_strength_of_two_strongest_rhythmic_pulses",
    "timing.number_of_moderate_rhythmic_pulses",
    "timing.number_of_relatively_strong_rhythmic_pulses",
    "timing.number_of_strong_rhythmic_pulses",
    "timing.polyrhythms",
    "timing.rhythmic_variability",
    "timing.strength_of_second_strongest_rhythmic_pulse",
    "timing.strength_of_strongest_rhythmic_pulse",
}
# Sign of the summed interpolation-contour gradients.
SIGN_OF_SUM_COLUMNS = {"contour.interpolation_contour_global_direction"}
# Equal-width histogram (``histogram_bins``) of the 24 key correlations.
KEY_CORRELATION_HISTOGRAM_COLUMNS = {"tonality.tonalness_histogram"}


def essen_sample() -> list[str]:
    import melody_features as mf

    files = sorted(mf.get_corpus_files("essen"), key=lambda p: Path(p).name)
    return random.Random(ESSEN_SEED).sample(files, ESSEN_SAMPLE_SIZE)


def fixture_files() -> list[str]:
    return sorted(str(p) for p in FIXTURE_DIR.iterdir() if p.suffix.lower() in {".mid", ".midi"})


def _plain(value):
    """Convert a feature value to JSON-compatible data, keeping NaN and inf."""
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [_plain(v) for v in value]
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        value = float(value)
        if math.isnan(value):
            return "NaN"
        if math.isinf(value):
            return "Infinity" if value > 0 else "-Infinity"
        return value
    if value is None:
        return None
    return str(value)


def _table(inputs: list[str]) -> dict:
    import melody_features as mf

    df = mf.get_all_features(inputs, skip_idyom=True, log_level=logging.CRITICAL)
    # Rows are kept as an ordered list, duplicates included: row order and
    # row count are part of the output being protected (#17, #39).
    rows = []
    if df is not None:
        for record in df.to_dict(orient="records"):
            name = Path(str(record.pop("melody_id"))).name
            record.pop("melody_num", None)
            values = {col: _plain(val) for col, val in record.items() if col not in NONDETERMINISTIC}
            rows.append([name, values])
    return {"inputs": [Path(p).name for p in inputs], "rows": rows}


def _per_file_table(inputs: list[str]) -> dict:
    """One ``get_all_features`` call per file.

    The fixtures include files that make a batch fail part-way, and on
    1.3.4 that duplicates a run-dependent number of rows (#17, #21). One
    call per file keeps each fixture's values independent of the others;
    batch behaviour is covered by ``tests/test_known_issues.py``.
    """
    rows = []
    for path in inputs:
        try:
            rows.extend(_table([path])["rows"])
        except Exception as error:  # recorded, so a fix shows up as a change
            rows.append([Path(path).name, {"<error>": type(error).__name__}])
    return {"inputs": [Path(p).name for p in inputs], "rows": rows}


def compute() -> dict:
    import melody_features as mf
    from importlib.metadata import version

    return {
        "package_version": version("melody-features"),
        "essen": _table(essen_sample()),
        "fixtures": _per_file_table(fixture_files()),
    }


def load() -> dict:
    with gzip.open(BASELINE_FILE, "rt", encoding="utf-8") as f:
        return json.load(f)


def save(data: dict) -> None:
    payload = json.dumps(data, sort_keys=True, separators=(",", ":"))
    # mtime=0 keeps the file byte-identical when nothing has changed.
    with open(BASELINE_FILE, "wb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as f:
        f.write(payload.encode("utf-8"))


def _input_path(part: str, name: str) -> str:
    if part == "fixtures":
        return str(FIXTURE_DIR / name)
    import melody_features as mf

    return next(p for p in mf.get_corpus_files("essen") if Path(p).name == name)


def _melody(part: str, name: str):
    from melody_features.core.representations import Melody
    from melody_features.io.midi import import_midi

    return Melody(import_midi(_input_path(part, name)))


def _histogram_has_tie(part: str, name: str, standardized: bool) -> bool:
    """Whether the row's beat histogram has near-equal values among its top three bins."""
    from melody_features.feature_definitions.timing import _precompute_beat_histogram_data

    normal, std, *_ = _precompute_beat_histogram_data(_melody(part, name))
    top = sorted(std if standardized else normal, reverse=True)[:3]
    return any(math.isclose(a, b, rel_tol=RTOL, abs_tol=ATOL) for a, b in zip(top, top[1:]))


def _gradient_sum_is_zero(part: str, name: str) -> bool:
    """Whether the row's interpolation-contour gradients sum to zero within tolerance."""
    from melody_features.contour.interpolation_contour import InterpolationContour

    melody = _melody(part, name)
    gradients = InterpolationContour(melody.pitches, melody.starts).contour
    scale = max(1.0, sum(abs(g) for g in gradients))
    return abs(sum(gradients)) <= ATOL * scale


def _value_on_bin_edge(part: str, name: str) -> bool:
    """Whether a key correlation lies on an interior histogram bin edge within tolerance."""
    from melody_features.feature_definitions.tonality import compute_tonality_vector

    melody = _melody(part, name)
    values = np.array([v for _, v in compute_tonality_vector([p % 12 for p in melody.pitches])])
    num_bins = 24
    _, edges = np.histogram(values, bins=num_bins)
    width = edges[1] - edges[0]
    if width <= 0:
        return False
    positions = (values - edges[0]) / width
    nearest = np.round(positions)
    interior = (nearest > 0) & (nearest < num_bins)
    return bool(np.any(interior & (np.abs(positions - nearest) <= RTOL)))


def _ambiguous(part: str, name: str, col: str) -> bool:
    """Whether a difference in this row and column is rounding noise at a tie."""
    try:
        if col in SIGN_OF_SUM_COLUMNS:
            return _gradient_sum_is_zero(part, name)
        if col in KEY_CORRELATION_HISTOGRAM_COLUMNS:
            return _value_on_bin_edge(part, name)
        base = col.removesuffix("_tempo_standardized")
        if base in BEAT_HISTOGRAM_COLUMNS and len(_melody(part, name).pitches) < 2:
            return True
        if base in PULSE_COLUMNS:
            return _histogram_has_tie(part, name, standardized=base != col)
    except Exception:
        pass
    return False


def _num(x):
    if isinstance(x, str) and x in {"NaN", "Infinity", "-Infinity"}:
        return float(x.replace("Infinity", "inf"))
    return x


def _equal(a, b) -> bool:
    a, b = _num(a), _num(b)
    if isinstance(a, bool) or isinstance(b, bool):
        return a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        if math.isnan(a) or math.isnan(b):
            return math.isnan(a) and math.isnan(b)
        if math.isinf(a) or math.isinf(b):
            return a == b
        return math.isclose(a, b, rel_tol=RTOL, abs_tol=ATOL)
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_equal(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_equal(x, y) for x, y in zip(a, b))
    return a == b


def _histogram_labels_close(a, b) -> bool:
    """Whether two histograms have the same counts in order and labels within rounding.

    The labels are bin edges printed with two decimals. An edge that sits on a
    rounding boundary can print differently on another platform although the
    histogram is the same, so labels are compared as numbers to within one
    printed step and counts are compared in order.
    """
    if not (isinstance(a, dict) and isinstance(b, dict)) or len(a) != len(b):
        return False
    try:
        labels = [(float(x), float(y)) for x, y in zip(a, b)]
    except (TypeError, ValueError):
        return False
    return all(abs(x - y) <= 0.011 for x, y in labels) and _equal(list(a.values()), list(b.values()))


def _column_equal(col: str, a, b) -> bool:
    if _equal(a, b):
        return True
    if col in KEY_CORRELATION_HISTOGRAM_COLUMNS:
        return _histogram_labels_close(a, b)
    return False


def differences(old: dict, new: dict) -> list[str]:
    """Human-readable differences between two baselines, one line each."""
    lines = []
    for part in ("essen", "fixtures"):
        o, n = old[part], new[part]
        if o["inputs"] != n["inputs"]:
            lines.append(f"[{part}] input list changed")
        o_names = [name for name, _ in o["rows"]]
        n_names = [name for name, _ in n["rows"]]
        if o_names != n_names:
            lines.append(f"[{part}] rows changed: {_short(o_names, 200)} -> {_short(n_names, 200)}")
        # Compare values by name, using the first row for each name.
        o_rows, n_rows = {}, {}
        for name, values in o["rows"]:
            o_rows.setdefault(name, values)
        for name, values in n["rows"]:
            n_rows.setdefault(name, values)
        shared = [k for k in o_rows if k in n_rows]
        columns = sorted({c for k in shared for c in (*o_rows[k], *n_rows[k])})
        for col in columns:
            changed = [
                k
                for k in shared
                if not _column_equal(col, o_rows[k].get(col, "<absent>"), n_rows[k].get(col, "<absent>"))
                and not _ambiguous(part, k, col)
            ]
            if changed:
                k = changed[0]
                old_v, new_v = o_rows[k].get(col, "<absent>"), n_rows[k].get(col, "<absent>")
                lines.append(
                    f"[{part}] {col}: {len(changed)}/{len(shared)} rows differ "
                    f"(e.g. {k}: {_short(old_v)} -> {_short(new_v)})"
                )
    return lines


def _short(v, width=60):
    text = json.dumps(v) if not isinstance(v, str) else v
    return text if len(text) <= width else text[: width - 3] + "..."


def main(argv: list[str]) -> int:
    command = argv[1] if len(argv) > 1 else "report"
    current = compute()
    if command == "update":
        save(current)
        print(f"Baseline written to {BASELINE_FILE}")
        return 0
    lines = differences(load(), current)
    print("\n".join(lines) if lines else "No differences from the baseline.")
    return 1 if lines else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
