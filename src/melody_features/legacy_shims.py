"""Register legacy top-level import paths without shadowing root feature names."""

from __future__ import annotations

import importlib
import sys
import types
from typing import Any, Dict, List

from .utils.warnings import warn_legacy_import_shim

# Old module path -> canonical replacement (removed in 2.0.0).
LEGACY_SHIM_TARGETS: Dict[str, str] = {
    "melody_features.import_mid": "melody_features.io.midi",
    "melody_features.representations": "melody_features.core.representations",
    "melody_features.step_contour": "melody_features.contour.step_contour",
    "melody_features.huron_contour": "melody_features.contour.huron_contour",
    "melody_features.interpolation_contour": "melody_features.contour.interpolation_contour",
    "melody_features.polynomial_contour": "melody_features.contour.polynomial_contour",
    "melody_features.meter_estimation": "melody_features.algorithms.meter_estimation",
    "melody_features.narmour": "melody_features.algorithms.narmour",
    "melody_features.pitch_spelling": "melody_features.algorithms.pitch_spelling",
    "melody_features.tonal_tension": "melody_features.algorithms.tonal_tension",
    "melody_features.distributional": "melody_features.utils.distributional",
}

# Root feature names that must not be shadowed by a compat submodule file.
FEATURE_NAMES_PROTECTED_FROM_SHIM_FILES = frozenset(
    {"pitch_spelling", "tonal_tension"}
)


class _LegacyShimModule(types.ModuleType):
    """Stand-in for an old module path that forwards to its replacement.

    The deprecation warning is raised when user code first reads a name from
    the old path (``from melody_features.narmour import closure``), not when
    ``melody_features`` itself is imported, so importing the package emits no
    warnings.
    """

    def __init__(self, old_module: str, new_module: str) -> None:
        super().__init__(old_module)
        self.__dict__["_shim_target"] = new_module

    def _target(self) -> types.ModuleType:
        return importlib.import_module(self.__dict__["_shim_target"])

    def __getattr__(self, name: str) -> Any:
        if name == "__all__":
            # `from <old path> import *` copies the target's public names.
            warn_legacy_import_shim(self.__name__, self.__dict__["_shim_target"], stacklevel=3)
            target = self._target()
            return list(
                getattr(target, "__all__", None)
                or [key for key in vars(target) if not key.startswith("_")]
            )
        if name == "__file__":
            return getattr(self._target(), name)
        if name.startswith("__") and name.endswith("__"):
            raise AttributeError(name)
        warn_legacy_import_shim(self.__name__, self.__dict__["_shim_target"], stacklevel=3)
        return getattr(self._target(), name)

    # Writes go to the real module, as when the old path was an alias of it,
    # so `mock.patch("melody_features.narmour.closure")` patches the function
    # the package actually calls.
    def __setattr__(self, name: str, value: Any) -> None:
        setattr(self._target(), name, value)

    def __delattr__(self, name: str) -> None:
        delattr(self._target(), name)

    def __dir__(self) -> List[str]:
        return dir(self._target())


def register_legacy_shim(old_module: str, new_module: str) -> None:
    """Make `old_module` an importable alias of `new_module`.

    The alias warns (once per old path) when a name is first read from it.
    """
    importlib.import_module(new_module)
    sys.modules[old_module] = _LegacyShimModule(old_module, new_module)


def install_legacy_shims() -> None:
    """Install all legacy import aliases (idempotent)."""
    for old_module, new_module in LEGACY_SHIM_TARGETS.items():
        if old_module not in sys.modules:
            register_legacy_shim(old_module, new_module)
