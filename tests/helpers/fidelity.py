"""Build the per-feature fidelity table from the reference tests (#42).

``melody_features.feature_conventions.FIDELITY`` must equal
``expected_fidelity()``: the reference tests below decide which features are
compared with which toolbox, and which comparisons are known to differ. To
update the packaged table after changing a reference test, run::

    python -m tests.helpers.fidelity

and paste the output over ``FIDELITY``.
"""

from __future__ import annotations

import pprint

JSYMBOLIC = "jSymbolic 2.2"
MIDI_TOOLBOX = "MIDI Toolbox 1.1"
MUST = "MUST (MATLAB)"
FANTASTIC = "FANTASTIC 1.0 R code, with fantastic_parity=True"

MATCHES = "matches reference"
DEVIATION = "known deviation"


def _suffix_index() -> dict[str, list[str]]:
    """Map a feature's function name to its wide-format column name(s)."""
    from melody_features.feature_metadata import get_feature_metadata

    index: dict[str, list[str]] = {}
    for name in get_feature_metadata()["feature_name"]:
        if "." not in name:  # the IDyOM row
            continue
        index.setdefault(name.split(".", 1)[1], []).append(name)
    return index


def _comparisons() -> list[tuple[str, str, bool]]:
    """(function name, reference, deviates) for every reference comparison."""
    from tests import test_fantastic_reference as fantastic
    from tests import test_jsymbolic_validation as jsymbolic
    from tests import test_miditoolbox_validation as miditoolbox
    from tests import test_must_validation as must

    out: list[tuple[str, str, bool]] = []

    deviating_csv = {feature for _, feature in jsymbolic.KNOWN_DEVIATIONS}
    for csv_name, func in jsymbolic.FEATURE_MAPPING.items():
        if csv_name in jsymbolic.EXCLUDED_FEATURES:
            continue
        out.append((func, JSYMBOLIC, csv_name in deviating_csv))

    # Deliberate deviations listed at the top of the MIDI Toolbox test.
    mt_deviating = (
        set(miditoolbox.NARMOUR_FINAL_TONE)
        | set(miditoolbox.FINITE_SUMMARIES)
        | {"ivdirdist1"}
    )
    for func in (
        *miditoolbox.SCALAR_FEATURES,
        *miditoolbox.DISTRIBUTION_FEATURES,
        *miditoolbox.SEQUENCE_FEATURES,
    ):
        out.append((func, MIDI_TOOLBOX, func in mt_deviating))

    for func in (*must.MUST_FEATURE_MAPPING.values(), *must.MUST_DISTRIBUTION_FEATURES):
        out.append((func, MUST, False))

    for names in (fantastic.SUMMARY_NAMES, fantastic.MTYPE_NAMES, fantastic.CORPUS_NAMES):
        for func in names.values():
            out.append((func, FANTASTIC, False))
    out.append(("huron_contour", FANTASTIC, False))
    return out


def expected_fidelity() -> dict[str, tuple[str, str]]:
    """{column: (status, references)}; columns not listed are unvalidated."""
    from melody_features.feature_metadata import FEATURE_ALIAS_EXPORTS

    index = _suffix_index()
    references: dict[str, set[str]] = {}
    deviates: dict[str, bool] = {}
    for func, reference, deviation in _comparisons():
        func = FEATURE_ALIAS_EXPORTS.get(func, (func,))[0]  # e.g. pitch_variability
        columns = index.get(func, [])
        assert columns, f"{func} ({reference}) has no column in get_feature_metadata()"
        for column in columns:
            references.setdefault(column, set()).add(reference)
            deviates[column] = deviates.get(column, False) or deviation
    return {
        column: (DEVIATION if deviates[column] else MATCHES, "; ".join(sorted(refs)))
        for column, refs in sorted(references.items())
    }


if __name__ == "__main__":
    print("FIDELITY: dict[str, tuple[str, str]] = " + pprint.pformat(expected_fidelity(), width=100))
