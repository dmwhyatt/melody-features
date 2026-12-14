"""melsim through real R (#31, #32).

These tests need ``Rscript`` and the R package melsim, and skip without
them, unless ``MELODY_FEATURES_REQUIRE_MELSIM`` is set. CI runs them in
``.github/workflows/melsim.yml``.
"""

from __future__ import annotations

import math
import os
import shutil
import subprocess
import sys

import numpy as np
import pytest

from melody_features.melsim_wrapper.melsim import (
    _compute_batch_similarities,
    get_similarity,
    get_similarity_from_midi,
)
from tests.helpers.midi import create_test_midi_file


def _have_melsim() -> bool:
    if shutil.which("Rscript") is None:
        return False
    check = subprocess.run(
        ["Rscript", "-e", "quit(status = !requireNamespace('melsim', quietly = TRUE))"],
        capture_output=True,
    )
    return check.returncode == 0


HAVE_MELSIM = _have_melsim()
if not HAVE_MELSIM and os.environ.get("MELODY_FEATURES_REQUIRE_MELSIM"):
    raise RuntimeError("MELODY_FEATURES_REQUIRE_MELSIM is set but Rscript or melsim is missing")
pytestmark = pytest.mark.skipif(not HAVE_MELSIM, reason="needs Rscript and R package melsim")

SCALE = [60, 62, 64, 65]
OTHER = [60, 62, 64, 67]


def _write(path, pitches=SCALE):
    starts = [float(i) for i in range(len(pitches))]
    create_test_midi_file(pitches, starts, [s + 0.9 for s in starts], filepath=str(path))
    return path


NAMES = [
    'quote"name.mid',
    "back\\slash.mid",
    "single'quote.mid",
    "with  spaces .mid",
    "ünïcödé ♪.mid",
    "dollar$(x)`y`.mid",
]
if sys.platform != "win32":
    NAMES.append("new\nline.mid")


@pytest.mark.parametrize("name", NAMES)
def test_any_valid_file_name_works(tmp_path, name):
    a, b = _write(tmp_path / "a.mid"), _write(tmp_path / name)
    result = _compute_batch_similarities([(a, b, "Jaccard", "pitch")], r_timeout=120)
    assert result == {("a.mid", name, "Jaccard", "pitch"): 1.0}
    assert get_similarity_from_midi(a, b, method="Jaccard", transformation="pitch", r_timeout=120) == 1.0


@pytest.mark.parametrize("position", ["first", "middle", "last"])
def test_missing_file_keeps_the_other_scores(tmp_path, position):
    a, b, c = (_write(tmp_path / n) for n in ("a.mid", "b.mid", "c.mid"))
    _write(tmp_path / "d.mid", OTHER)
    missing = tmp_path / "missing.mid"
    comparisons = [
        (a, b, "Jaccard", "pitch"),
        (a, c, "Jaccard", "pitch"),
        (a, tmp_path / "d.mid", "Jaccard", "pitch"),
    ]
    index = {"first": 0, "middle": 1, "last": 2}[position]
    comparisons.insert(index, (missing, a, "Jaccard", "pitch"))
    result = _compute_batch_similarities(comparisons, r_timeout=120)
    assert result[("a.mid", "b.mid", "Jaccard", "pitch")] == 1.0
    assert result[("a.mid", "c.mid", "Jaccard", "pitch")] == 1.0
    assert result[("a.mid", "d.mid", "Jaccard", "pitch")] < 1.0
    assert ("missing.mid", "a.mid", "Jaccard", "pitch") not in result


def test_invalid_measure_and_unreadable_file_do_not_spill_over(tmp_path):
    a, b = _write(tmp_path / "a.mid"), _write(tmp_path / "b.mid", OTHER)
    junk = tmp_path / "junk.mid"
    junk.write_bytes(b"not a midi file")
    alone = _compute_batch_similarities([(a, b, "Jaccard", "int")], r_timeout=120)
    mixed = _compute_batch_similarities(
        [
            (a, b, "NoSuchMeasure", "pitch"),
            (a, junk, "Jaccard", "pitch"),
            (a, b, "Jaccard", "int"),
            (a, b, "Jaccard", "no_such_transformation"),
        ],
        r_timeout=120,
    )
    assert mixed == alone


def test_single_pair_failure_raises(tmp_path):
    a = _write(tmp_path / "a.mid")
    with pytest.raises(RuntimeError, match="file not found"):
        get_similarity_from_midi(a, tmp_path / "missing.mid", method="Jaccard", r_timeout=120)


def test_scores_keep_full_precision(tmp_path):
    a, b = _write(tmp_path / "a.mid"), _write(tmp_path / "b.mid", [60, 61, 64, 66, 67, 69, 70])
    [score] = _compute_batch_similarities([(a, b, "Jaccard", "pitch")], r_timeout=120).values()
    single = get_similarity_from_midi(a, b, method="Jaccard", transformation="pitch", r_timeout=120)
    assert 0 < score < 1
    assert score == single
    assert math.isclose(score, 2 / 9)  # |A ∩ B| / |A ∪ B| = {60, 64} / 9 pitches


def test_note_arrays(tmp_path):
    starts = np.arange(4.0)
    score = get_similarity(
        np.array(SCALE), starts, starts + 0.9,
        np.array(OTHER), starts, starts + 0.9,
        "Jaccard", "pitch", r_timeout=120,
    )
    assert score == pytest.approx(3 / 5)


def test_opti3(tmp_path):
    a, b = _write(tmp_path / "a.mid"), _write(tmp_path / "b.mid")
    assert get_similarity_from_midi(a, b, method="opti3", r_timeout=120) == pytest.approx(1.0)
