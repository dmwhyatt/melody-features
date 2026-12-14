"""`fantastic_parity=True` against FANTASTIC 1.0, the R code.

The reference output in tests/fantastic_reference/r_output was written by
FANTASTIC's own R code (see the README there). These tests need no R.
"""

from __future__ import annotations

import csv
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from melody_features.algorithms.fantastic import (
    _interpolation_gradients,
    fantastic_melody_summary,
    fantastic_phrase_summary,
)
from melody_features.corpus import compute_corpus_ngrams
from melody_features.feature_definitions.corpus import get_corpus_features
from melody_features.feature_definitions.lexical_diversity import get_mtype_features
from melody_features.io.midi import load_midi

REFERENCE = Path(__file__).parent / "fantastic_reference"
R_OUTPUT = REFERENCE / "r_output"
RTOL = 1e-7
ATOL = 1e-9

sys.path.insert(0, str(REFERENCE))
from make_mcsv import reference_files  # noqa: E402

SUMMARY_NAMES = {
    "p.range": "pitch_range",
    "p.entropy": "pitch_entropy",
    "p.std": "pitch_standard_deviation",
    "i.abs.range": "absolute_interval_range",
    "i.abs.mean": "mean_absolute_interval",
    "i.abs.std": "standard_deviation_absolute_interval",
    "i.mode": "modal_interval",
    "i.entropy": "interval_entropy",
    "d.range": "duration_range",
    "d.mode": "modal_duration",
    "d.entropy": "duration_entropy",
    "d.eq.trans": "equal_duration_transitions",
    "d.half.trans": "half_duration_transitions",
    "d.dotted.trans": "dotted_duration_transitions",
    "len": "length",
    "glob.duration": "global_duration",
    "note.dens": "note_density",
    "tonalness": "tonalness",
    "tonal.clarity": "tonal_clarity",
    "tonal.spike": "tonal_spike",
    "mode": "mode",
    "int.cont.glob.dir": "interpolation_contour_global_direction",
    "int.cont.grad.mean": "interpolation_contour_mean_gradient",
    "int.cont.grad.std": "interpolation_contour_gradient_std",
    "int.cont.dir.change": "interpolation_contour_direction_changes",
    "int.contour.class": "interpolation_contour_class_label",
    "step.cont.glob.var": "step_contour_global_variation",
    "step.cont.glob.dir": "step_contour_global_direction",
    "step.cont.loc.var": "step_contour_local_variation",
}
HURON_NAMES = {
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
MTYPE_NAMES = {
    "mean.entropy": "mean_entropy",
    "mean.productivity": "mean_productivity",
    "mean.Simpsons.D": "simpsons_d",
    "mean.Yules.K": "yules_k",
    "mean.Sichels.S": "sichels_s",
    "mean.Honores.H": "honores_h",
}
CORPUS_NAMES = {
    "TFDF.spearman": "tfdf_spearman",
    "TFDF.kendall": "tfdf_kendall",
    "mean.log.TFDF": "mean_log_tfdf",
    "norm.log.dist": "norm_log_dist",
    "log.max.DF": "max_log_df",
    "log.min.DF": "min_log_df",
    "mean.log.DF": "mean_log_df",
    "mean.g.weight": "mean_global_weight",
    "std.g.weight": "std_global_weight",
    "mean.gl.weight": "mean_global_local_weight",
    "std.gl.weight": "std_global_local_weight",
    "mean.entropy": "df_mean_entropy",
    "mean.productivity": "df_mean_productivity",
    "mean.Simpsons.D": "df_simpsons_d",
    "mean.Yules.K": "df_yules_k",
    "mean.Sichels.S": "df_sichels_s",
    "mean.Honores.H": "df_honores_h",
    "TFIDF.m.entropy": "tfidf_mean_entropy",
    "TFIDF.m.K": "tfidf_yules_k",
    "TFIDF.m.D": "tfidf_simpsons_d",
}


def _r_value(text):
    return float("nan") if text in ("NA", "") else float(text)


def _same(expected, actual) -> bool:
    if isinstance(expected, str) or isinstance(actual, str):
        return str(expected) == str(actual)
    if math.isnan(expected):
        return actual is None or math.isnan(actual)
    return actual is not None and math.isclose(expected, float(actual), rel_tol=RTOL, abs_tol=ATOL)


def _phrases(file_id: str) -> dict[int, pd.DataFrame]:
    mcsv = pd.read_csv(REFERENCE / "mcsv" / f"{file_id}.csv", sep=";", decimal=",", skiprows=1)
    phrases, start = {}, 0
    for number, end in enumerate(np.flatnonzero(mcsv["temperley"] == 1), start=1):
        phrases[number] = mcsv.iloc[start : end + 1]
        start = end + 1
    return phrases


PHRASE_ROWS = list(csv.DictReader(open(R_OUTPUT / "fantastic_phrase_summary.csv")))


@pytest.mark.parametrize(
    "row", PHRASE_ROWS, ids=[f"{r['file.id']}-{r['phrase']}" for r in PHRASE_ROWS]
)
def test_phrase_summary_matches_fantastic(row):
    phrase = _phrases(row["file.id"])[int(row["phrase"])]
    ours = fantastic_phrase_summary(
        phrase["pitch"].values, phrase["onset"].values, phrase["durs"].values, phrase["dur16"].values
    )
    expected = {}
    for r_name, name in SUMMARY_NAMES.items():
        text = row[r_name]
        expected[name] = text if name in ("mode", "interpolation_contour_class_label") else _r_value(text)
    expected["huron_contour"] = HURON_NAMES[row["h.contour"]]
    for i in range(3):
        coefficient = _r_value(row[f"poly.coeff{i + 1}"])
        # NA where stepAIC failed on an exact fit; nothing to compare.
        if not math.isnan(coefficient):
            assert _same(coefficient, ours["polynomial_contour_coefficients"][i]), f"poly.coeff{i + 1}"
    mismatches = {k: (v, ours[k]) for k, v in expected.items() if not _same(v, ours[k])}
    # The global direction is the sign of a sum of gradients. Where the exact
    # sum is 0, R's sum (in long double, which is plain double on Apple
    # silicon) leaves a rounding residue whose sign depends on the platform.
    if "interpolation_contour_global_direction" in mismatches:
        gradients = _interpolation_gradients(phrase["onset"].values, phrase["pitch"].values)
        if abs(math.fsum(gradients)) <= ATOL:
            del mismatches["interpolation_contour_global_direction"]
    assert not mismatches


@pytest.fixture(scope="module")
def reference_melodies():
    return {path.stem: load_midi(str(path)) for path in reference_files()}


def test_mtype_statistics_match_fantastic(reference_melodies):
    rows = list(csv.DictReader(open(R_OUTPUT / "fantastic_mtype.csv")))
    assert len(rows) == 21
    mismatches = []
    for row in rows:
        ours = get_mtype_features(reference_melodies[row["file.id"]], 1.5, 5, fantastic_parity=True)
        for r_name, name in MTYPE_NAMES.items():
            if not _same(_r_value(row[r_name]), ours[name]):
                mismatches.append((row["file.id"], name, row[r_name], ours[name]))
    assert not mismatches


def test_corpus_features_match_fantastic(reference_melodies):
    stats = compute_corpus_ngrams(
        list(reference_melodies.values()), (1, 5), 1.5, njobs=1, parity=True
    )
    rows = list(csv.DictReader(open(R_OUTPUT / "fantastic_mtype_corpus.csv")))
    assert stats["corpus_size"] == len(rows) == 21
    mismatches = []
    for row in rows:
        ours = get_corpus_features(
            reference_melodies[row["file.id"]], stats, 1.5, 5,
            fantastic_parity=True, nan_for_undefined=True,
        )
        for r_name, name in CORPUS_NAMES.items():
            if not _same(_r_value(row["mtcf." + r_name]), ours[name]):
                mismatches.append((row["file.id"], name, row["mtcf." + r_name], ours[name]))
    assert not mismatches


def test_melody_summary_averages_phrases(reference_melodies):
    """Numeric features are the mean over phrases, labels the most frequent value."""
    by_file: dict[str, list[dict]] = {}
    for row in PHRASE_ROWS:
        by_file.setdefault(row["file.id"], []).append(row)
    for file_id, rows in by_file.items():
        ours = fantastic_melody_summary(reference_melodies[file_id])
        assert math.isclose(
            ours["pitch_range"], np.mean([float(r["p.range"]) for r in rows]), rel_tol=RTOL
        )
        assert math.isclose(
            ours["tonalness"], np.mean([float(r["tonalness"]) for r in rows]), rel_tol=RTOL
        )
        modes = [r["mode"] for r in rows]
        top = max(modes.count(m) for m in set(modes))
        assert ours["mode"] == sorted(m for m in set(modes) if modes.count(m) == top)[0]


def test_melody_without_analysable_phrase_is_nan():
    from melody_features.core.representations import Melody

    melody = Melody({"ID": "short", "MIDI Sequence": "Note(start=0.0, end=0.5, pitch=60, velocity=100)Note(start=0.5, end=1.0, pitch=62, velocity=100)"}, tempo=120)
    summary = fantastic_melody_summary(melody)
    assert math.isnan(summary["pitch_range"])
    assert summary["mode"] is None
