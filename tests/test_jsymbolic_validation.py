"""
Test jSymbolic feature validation against reference values.
These values were produced using the jSymbolic feature extraction tool for the
first 5 melodies in the Essen Corpus.
"""

import csv
import math
import numbers

import pytest
from melody_features.features import get_jsymbolic_features
from melody_features.core.representations import Melody
from melody_features.import_mid import import_midi

EXCLUDED_FEATURES = [
    'Average_Range_of_Glissandos', # we don't support pitch bend messages so no glissando features
    'Average_Time_Between_Attacks_for_Each_Voice', # monophonic melodies have only one voice, redundant
    'Major_or_Minor', # covered by tonality features "mode", takes value "major" or "minor"
    'Glissando_Prevalence',
    'Average_Range_of_Glissandos',
    'Vibrato_Prevalence', # we don't have vibrato encoding
    'Microtone_Prevalence', # or microtones
    'Metrical_Diversity', # covered by metric stability feature
    'Average_Variability_of_Time_Between_Attacks_for_Each_Voice',
    'Initial_Time_Signature_0', # we have this, but this is read from the Melody object so not a function
    'Initial_Time_Signature_1', # ditto,
    'Partial_Rests_Fraction', # package only handles monophonic so no such thing as partial rest
    'Longest_Partial_Rest',
    'Mean_Partial_Rest_Duration',
    'Median_Partial_Rest_Duration',
    'Variability_of_Partial_Rest_Durations',
    'Variability_Across_Voices_of_Combined_Rests',
    'Average_Rest_Fraction_Across_Voices',
]




def load_reference_values():
    """Load reference jSymbolic values from CSV."""
    reference_data = {}

    with open('tests/jsymbolic_test_values.csv', 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            path = row['Path']
            # An empty cell is a missing reference value, not zero.
            reference_data[path] = {k: float(v) for k, v in row.items() if k != 'Path' and v != ''}

    return reference_data


def create_melody_from_file(file_path: str) -> Melody:
    """Create a melody from a MIDI file."""
    midi_data = import_midi(file_path)
    melody = Melody(midi_data)
    return melody


def get_feature_mapping():
    """Create mapping from CSV feature names to our function names."""
    from melody_features.features import _get_features_by_source
    from difflib import get_close_matches

    # Get all jSymbolic features
    jsymbolic_features = _get_features_by_source('jsymbolic')

    # Load reference CSV to get actual column names
    reference_data = load_reference_values()
    csv_columns = set(list(reference_data.values())[0].keys())

    mapping = {}

    for func_name in jsymbolic_features.keys():
        # Try multiple naming convention conversions
        candidates = [
            # Direct snake_case to Title_Case
            func_name.replace('_', ' ').title().replace(' ', '_'),
            # Handle special cases
            func_name.replace('number_of_unique_', 'Number_of_').replace('_', ' ').title().replace(' ', '_'),
            func_name.replace('number_of_common_', 'Number_of_Common_').replace('_', ' ').title().replace(' ', '_'),
            func_name.replace('most_common_', 'Most_Common_').replace('_', ' ').title().replace(' ', '_'),
            func_name.replace('mean_', 'Mean_').replace('_', ' ').title().replace(' ', '_'),
            func_name.replace('prevalence_of_', 'Prevalence_of_').replace('_', ' ').title().replace(' ', '_'),
            # Handle aliases
            'Most_Common_Melodic_Interval' if func_name == 'most_common_interval' else None,
            'Mean_Melodic_Interval' if func_name == 'mean_melodic_interval' else None,
            'Range' if func_name == 'pitch_range' else None,
            'Mean_Rhythmic_Value' if func_name == 'mean_duration' else None,
            'Most_Common_Rhythmic_Value' if func_name == 'modal_duration' else None,
        ]

        # Remove None values
        candidates = [c for c in candidates if c is not None]

        # Find the best match in CSV columns
        best_match = None
        for candidate in candidates:
            if candidate in csv_columns:
                best_match = candidate
                break

        # If no exact match, try fuzzy matching
        if not best_match:
            for candidate in candidates:
                matches = get_close_matches(candidate, csv_columns, n=1, cutoff=0.8)
                if matches:
                    best_match = matches[0]
                    break

        if best_match:
            mapping[best_match] = func_name

    return mapping


# Generate the mapping dynamically
FEATURE_MAPPING = get_feature_mapping()


def test_all_csv_features_have_mappings():
    """Test that all features found in the CSV have an equivalent in our package that are mapped."""
    reference_data = load_reference_values()
    all_csv_features = set(list(reference_data.values())[0].keys())
    excluded_features = set(EXCLUDED_FEATURES)
    testable_features = all_csv_features - excluded_features
    
    # Get our mapped features
    mapped_features = set(FEATURE_MAPPING.keys())
    
    # Find features that are in CSV but not mapped
    unmapped_features = testable_features - mapped_features
    
    print(f"\n=== Feature Mapping Coverage ===")
    print(f"Total CSV features: {len(all_csv_features)}")
    print(f"Excluded features: {len(excluded_features)}")
    print(f"Testable features: {len(testable_features)}")
    print(f"Mapped features: {len(mapped_features)}")
    print(f"Unmapped features: {len(unmapped_features)}")
    
    if unmapped_features:
        print(f"\nUnmapped features ({len(unmapped_features)}):")
        for feature in sorted(unmapped_features):
            print(f"  - {feature}")
    
    # Calculate coverage percentage
    coverage_percentage = (len(mapped_features) / len(testable_features) * 100) if testable_features else 0
    print(f"\nCoverage: {coverage_percentage:.1f}%")
    
    # Assert minimum coverage threshold
    assert coverage_percentage >= 95.0, f"Feature coverage too low: {coverage_percentage:.1f}% (minimum 95%)"
    assert len(mapped_features) > 0, "No features are mapped for validation"


REFERENCE_MELODIES = ["appenzel", "arabic01", "ashsham1", "belgium1", "brabant1"]

# Comparisons that are known to fail, with the reason. The test fails if any
# other comparison fails, and also if one of these starts to match, so the
# list stays exact. Tolerance is 1% of the reference value.
_DENSITY_VARIABILITY = "variability of note density differs on every reference file (#42)"
KNOWN_DEVIATIONS = {
    ("appenzel", "Mean_Pitch"): "71.0 expected, 71.76 computed (#42)",
    ("brabant1", "Minor_Major_Melodic_Third_Ratio"): "NaN computed, jSymbolic gives 0.0 (#34)",
    **{
        (melody, feature): _DENSITY_VARIABILITY
        for melody in REFERENCE_MELODIES
        for feature in ("Note_Density_Variability", "Note_Density_per_Quarter_Note_Variability")
    },
}


def _matches(expected, actual) -> bool:
    if isinstance(actual, bool) or not isinstance(actual, numbers.Real):
        return False  # histograms and other containers cannot match a scalar column
    if math.isnan(actual) or math.isnan(expected):
        return math.isnan(actual) and math.isnan(expected)
    return math.isclose(actual, expected, rel_tol=0.01, abs_tol=1e-10)


def test_all_mapped_features_match_csv_values():
    """Every mapped feature matches jSymbolic, apart from the listed deviations."""
    reference_data = load_reference_values()
    failures = {}

    for name in REFERENCE_MELODIES:
        csv_path = f"corpora/essen_folksong_collection/{name}.mid"
        assert csv_path in reference_data, f"No reference values for {csv_path}"
        reference_row = reference_data[csv_path]
        our_features = get_jsymbolic_features(create_melody_from_file(f"src/melody_features/{csv_path}"))

        for csv_name, our_name in FEATURE_MAPPING.items():
            if csv_name in EXCLUDED_FEATURES:
                continue
            assert csv_name in reference_row, f"{csv_name} missing from the reference CSV"
            assert our_name in our_features, f"{our_name} not returned by get_jsymbolic_features"
            expected, actual = reference_row[csv_name], our_features[our_name]
            if not _matches(expected, actual):
                failures[(name, csv_name)] = (expected, actual)

    unexpected = {k: v for k, v in failures.items() if k not in KNOWN_DEVIATIONS}
    resolved = sorted(set(KNOWN_DEVIATIONS) - set(failures))
    message = []
    for (name, feature), (expected, actual) in sorted(unexpected.items()):
        message.append(f"{name} {feature}: expected {expected}, got {actual}")
    for name, feature in resolved:
        message.append(f"{name} {feature} now matches; remove it from KNOWN_DEVIATIONS")
    assert not message, "\n".join(message)


if __name__ == "__main__":
    test_all_csv_features_have_mappings()
    test_all_mapped_features_match_csv_values()
    pytest.main([__file__, "-v"])
