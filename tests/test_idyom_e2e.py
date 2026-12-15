"""IDyOM end to end (#42).

Runs the real IDyOM through ``get_all_features``. It needs SBCL and an
IDyOM installation (``install_idyom.sh``) and skips without them, unless
``MELODY_FEATURES_REQUIRE_IDYOM`` is set. CI runs
it weekly, and on changes to the IDyOM code, in the Docker image built from
the repository's ``Dockerfile`` (``.github/workflows/idyom.yml``).
"""

from __future__ import annotations

import math
import os
import shutil

import pytest

import melody_features as mf
from melody_features.idyom.interface import is_idyom_installed

HAVE_IDYOM = is_idyom_installed()
if not HAVE_IDYOM and os.environ.get("MELODY_FEATURES_REQUIRE_IDYOM"):
    raise RuntimeError("MELODY_FEATURES_REQUIRE_IDYOM is set but IDyOM is not installed")
pytestmark = pytest.mark.skipif(not HAVE_IDYOM, reason="needs SBCL and an IDyOM installation")

ESSEN = ["appenzel.mid", "arabic01.mid", "ashsham1.mid", "belgium1.mid", "brabant1.mid"]


def _essen(tmp_path, names):
    source = mf.get_corpus_path("essen")
    for name in names:
        shutil.copy(source / name, tmp_path / name)
    return tmp_path


def _ic_column(df, label):
    columns = [c for c in df.columns if label in c and "mean_information_content" in c]
    assert len(columns) == 1, f"expected one {label} IC column, got {columns}"
    return columns[0]


def test_short_term_model_gives_a_finite_ic_per_melody(tmp_path):
    config = mf.Config(
        fantastic=mf.FantasticConfig(max_ngram_order=5, phrase_gap=1.5),
        idyom={
            "pitch_stm": mf.IDyOMConfig(
                target_viewpoints=["cpitch"],
                source_viewpoints=["cpitch"],
                ppm_order=2,
                models=":stm",
            )
        },
    )
    df = mf.get_all_features(str(_essen(tmp_path, ESSEN)), config=config)
    assert df is not None and len(df) == len(ESSEN)
    ics = df[_ic_column(df, "pitch_stm")].tolist()
    assert all(isinstance(v, float) and math.isfinite(v) and v > 0 for v in ics), ics
    # A short-term model sees one melody at a time, so different melodies
    # should not all get the same value.
    assert len(set(ics)) > 1
