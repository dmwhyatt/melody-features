"""Every feature value must match the stored baseline.

The baseline was recorded from release 1.3.4. When a change is meant to alter
feature values, run ``python tests/baseline/baseline.py report`` to list the
differences, check them, then ``python tests/baseline/baseline.py update`` and
include the report in the pull request.
"""

from tests.baseline import baseline


def test_feature_values_match_baseline():
    differences = baseline.differences(baseline.load(), baseline.compute())
    assert not differences, (
        "Feature values differ from tests/baseline/feature_baseline.json.gz:\n"
        + "\n".join(differences)
        + "\n\nIf intended, run `python tests/baseline/baseline.py update`."
    )
