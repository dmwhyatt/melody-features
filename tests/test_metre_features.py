import math
from typing import Optional

from melody_features.features import (
    number_of_unique_time_signatures,
    syncopicity,
    tempo_variability,
)
from melody_features.core.representations import Melody
from tests.helpers.melody import make_melody


def _build_melody(
    starts: list[float],
    ends: list[float],
    pitches: list[int],
    *,
    tempo: float = 120.0,
    tempo_changes: Optional[list[tuple[float, float]]] = None,
    all_time_signatures: Optional[list[tuple[float, int, int]]] = None,
) -> Melody:
    midi_data = make_melody(pitches, starts, ends, tempo=tempo)
    if tempo_changes is not None:
        midi_data["tempo_changes"] = tempo_changes
    if all_time_signatures is not None:
        midi_data["time_signature_info"] = {
            "first_time_signature": (
                all_time_signatures[0][1],
                all_time_signatures[0][2],
            ),
            "all_time_signatures": all_time_signatures,
        }
    return Melody(midi_data)


def test_number_of_unique_time_signatures_counts_meter_pairs_only():
    melody = _build_melody(
        starts=[0.0, 1.0, 2.0],
        ends=[0.5, 1.5, 2.5],
        pitches=[60, 62, 64],
        all_time_signatures=[
            (0.0, 4, 4),
            (8.0, 4, 4),
            (16.0, 3, 4),
        ],
    )

    assert number_of_unique_time_signatures(melody) == 2


def test_tempo_variability_uses_duration_weighted_segments():
    melody = _build_melody(
        starts=[0.0, 1.0, 2.0],
        ends=[1.0, 2.0, 3.0],
        pitches=[60, 62, 64],
        tempo=120.0,
        tempo_changes=[(0.0, 120.0), (1.0, 240.0)],
    )

    # Segments: 1s at 120 BPM and 2s at 240 BPM.
    expected_std = math.sqrt(3200.0)
    assert math.isclose(tempo_variability(melody), expected_std, rel_tol=1e-9)


def test_syncopicity_returns_sum_of_level_proportions():
    melody = _build_melody(
        starts=[0.0, 0.75, 1.0, 1.75],
        ends=[0.5, 0.95, 1.5, 2.25],
        pitches=[60, 62, 64, 65],
    )

    value = syncopicity(melody)
    assert value >= 0.0
    # Three tested levels each contribute count / n_notes.
    assert value <= 3.0


# --- #28: syncopation weights, rests and tied notes --------------------------

from melody_features.core.representations import Melody as _Melody


def _quarters(onsets, offsets, pitches=None):
    """A melody given in quarter notes at 60 BPM."""
    pitches = pitches or [60 + i for i in range(len(onsets))]
    return _Melody.from_notes(pitches, list(onsets), list(offsets), tempo=60)


def test_syncopation_rest_on_a_weaker_position_is_not_syncopated():
    # Downbeat, rest on the following sixteenth, then an eighth: weak rests only.
    from melody_features.features import syncopation

    melody = _quarters([0, 0.5], [0.25, 0.75])
    assert syncopation(melody) == 0.0


def test_syncopation_note_tied_over_a_stronger_beat():
    # An off-beat eighth (hierarchy 3) held through beat 2 (hierarchy 4).
    from melody_features.features import metric_hierarchy, syncopation

    melody = _quarters([0, 0.5, 1.5, 2.0], [0.5, 1.5, 2.0, 3.0])
    assert metric_hierarchy(melody)[:3] == [5, 3, 3]
    assert syncopation(melody) == 1.0


def test_syncopation_rest_on_a_stronger_beat():
    # An off-beat eighth followed by a rest over beat 2.
    from melody_features.features import syncopation

    melody = _quarters([0, 0.5, 1.5, 2.0], [0.5, 1.0, 2.0, 3.0])
    assert syncopation(melody) == 1.0


def test_syncopicity_counts_a_long_final_note_off_the_grid():
    from melody_features.features import syncopicity

    on_beat = _quarters([0, 1, 2, 3], [1, 2, 3, 4])
    assert syncopicity(on_beat) == 0.0
    # The last note starts on beat 2 and is held for a half note.
    held = _quarters([0, 1], [1, 3])
    assert syncopicity(held) > 0.0


def test_off_grid_notes_are_not_counted_as_syncopated():
    from melody_features.feature_definitions import metre

    triplets = Melody.from_notes(
        [60] * 12, [i / 6 for i in range(12)], [(i + 1) / 6 for i in range(12)], tempo=120
    )
    hierarchy = metre._metric_hierarchy(
        triplets.starts, triplets.ends, tempo=120, pitches=triplets.pitches,
        tempo_changes=triplets.tempo_changes,
    )
    # Only the on-grid notes (every third) can contribute, each at most once.
    assert hierarchy.count(0) == 8
    assert metre.syncopation(triplets) <= 1.0
