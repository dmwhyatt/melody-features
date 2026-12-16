"""Central warning filters for MIDI import and legacy dependencies."""

from __future__ import annotations

import functools
import warnings

_LEGACY_SHIM_WARNED: set[str] = set()


def reset_legacy_shim_warnings_for_tests() -> None:
    """Clear one-time shim warning state (tests only)."""
    _LEGACY_SHIM_WARNED.clear()


def warn_legacy_import_shim(
    old_module: str,
    new_module: str,
    *,
    remove_in: str = "2.0.0",
    stacklevel: int = 2,
) -> None:
    """Emit a one-time deprecation warning for a top-level compatibility shim."""
    if old_module in _LEGACY_SHIM_WARNED:
        return
    _LEGACY_SHIM_WARNED.add(old_module)
    warnings.warn(
        (
            f"{old_module} is deprecated; use {new_module} instead. "
            f"This shim will be removed in melody-features {remove_in}."
        ),
        DeprecationWarning,
        stacklevel=stacklevel,
    )


def suppress_common_melody_warnings() -> None:
    """Install, process-wide, the filters :func:`quiet_melody_warnings` scopes.

    The package no longer calls this (#42): importing melody_features leaves
    the warning filters alone, and its batch entry points silence these
    warnings only while they run. It is kept for callers who want the old
    process-wide behaviour.

    Suppress noisy warnings from pretty_midi, deprecated pkg_resources, and
    benign NumPy floating-point warnings triggered by expected degenerate
    inputs (e.g. single-note melodies, zero-variance intervals).

    Many features take a sample standard deviation (`ddof=1`) or similar
    statistic over very short sequences (e.g. a melody with 0 or 1 notes),
    which is a legitimate, already-handled edge case but makes NumPy emit
    RuntimeWarnings such as "Degrees of freedom <= 0 for slice" or "invalid
    value encountered in divide". These are silenced here (scoped to
    NumPy's own internal modules) so end users of this package don't see
    them by default; the resulting `nan`/`0.0` feature values are handled
    explicitly wherever they occur.
    """
    warnings.filterwarnings("ignore", category=UserWarning, module="pretty_midi")
    warnings.filterwarnings("ignore", category=RuntimeWarning, module="pretty_midi")
    warnings.filterwarnings("ignore", category=DeprecationWarning, module="pkg_resources")
    warnings.filterwarnings(
        "ignore",
        category=UserWarning,
        message=".*pkg_resources is deprecated.*",
    )
    for message in (
        r".*invalid value encountered.*",
        r".*divide by zero encountered.*",
        r"Degrees of freedom <= 0 for slice.*",
        r"Mean of empty slice.*",
    ):
        warnings.filterwarnings(
            "ignore",
            category=RuntimeWarning,
            message=message,
            module=r"numpy(\..*)?",
        )


def quiet_melody_warnings(func):
    """Run ``func`` with the filters of :func:`suppress_common_melody_warnings`.

    The filters are installed inside ``warnings.catch_warnings()``, so the
    caller's filters are restored when ``func`` returns (#42).

    Before Python 3.14, ``catch_warnings`` saves and restores the single
    process-wide filter list, so it is not thread-safe: if these functions
    run at the same time in several threads, one thread's exit can restore
    filters while another is still running. Warning output may then be
    noisier or quieter than expected; feature values are unaffected. Use
    processes (``get_all_features(n_jobs=...)``) rather than threads, or call
    :func:`suppress_common_melody_warnings` once before starting threads.
    """

    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        with warnings.catch_warnings():
            suppress_common_melody_warnings()
            return func(*args, **kwargs)

    return wrapper
