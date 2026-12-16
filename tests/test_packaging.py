"""Packaging checks for 1.4.0 (#42): version, dependencies, warning filters."""

import sys
import warnings
from importlib import metadata
from pathlib import Path

import numpy as np
import pytest

import melody_features as mf
from melody_features.utils.warnings import quiet_melody_warnings

if sys.version_info >= (3, 11):
    import tomllib
else:  # pragma: no cover - Python 3.10
    tomllib = pytest.importorskip("tomli")

PYPROJECT = Path(__file__).resolve().parents[1] / "pyproject.toml"


def _pyproject():
    with PYPROJECT.open("rb") as f:
        return tomllib.load(f)


def test_version_matches_installed_metadata_and_pyproject():
    assert mf.__version__ == metadata.version("melody-features")
    assert mf.__version__ == _pyproject()["project"]["version"]


def test_dev_and_notebook_tools_are_not_runtime_dependencies():
    deps = " ".join(_pyproject()["project"]["dependencies"]).lower()
    for tool in ("pytest", "jupyter", "matplotlib", "setuptools", "hypothesis", "ruff"):
        assert tool not in deps, tool


def test_quiet_melody_warnings_restores_the_callers_filters():
    @quiet_melody_warnings
    def work():
        np.mean([])  # NumPy: "Mean of empty slice"
        return 1

    before = list(warnings.filters)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        inside = list(warnings.filters)
        assert work() == 1
        assert warnings.filters == inside
    assert warnings.filters == before
    assert not caught


def test_get_all_features_leaves_warning_filters_unchanged(tmp_path):
    from melody_features.core.representations import Melody

    melody = Melody.from_notes([60, 62, 64, 65, 67], [0, 0.5, 1, 1.5, 2], [0.5, 1, 1.5, 2, 3])
    before = list(warnings.filters)
    mf.get_all_features([melody], skip_idyom=True, n_jobs=1)
    assert warnings.filters == before
