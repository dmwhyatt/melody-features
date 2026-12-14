"""IDyOM scores join to the melody they were computed for (#12).

The Lisp model is stubbed: each temporary file IDyOM is given scores as its
first pitch, so a score in the wrong row shows up as the wrong pitch.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

from melody_features import features as F
from melody_features.io.midi import load_midi
from tests.test_known_issues import IC, IDYOM_CONFIG, write_midi


def _scores(directory, *args):
    from natsort import natsorted

    return {
        str(i): {"mean_information_content": load_midi(p).pitches[0]}
        for i, p in enumerate(natsorted(Path(directory).glob("*.mid")), 1)
    }


def _rows(input_):
    from melody_features.idyom.runners import _run_idyom_analysis
    from melody_features.pipeline.loading import _load_melody_data
    from melody_features.pipeline.processing import _build_feature_row

    loaded = _load_melody_data(input_)
    with patch.object(F, "get_idyom_results", side_effect=_scores):
        results = _run_idyom_analysis(input_, IDYOM_CONFIG, loaded)
    headers = ["melody_num", "melody_id", IC]
    return [tuple(_build_feature_row(m["melody_num"], m["ID"], {}, headers, results)[1:]) for m in loaded]


def test_every_permutation_keeps_scores_with_their_melody(tmp_path):
    import itertools

    paths = []
    for name, pitch in [("a", 60), ("b", 62), ("c", 64)]:
        write_midi(tmp_path / f"{name}.mid", [pitch])
        paths.append((str(tmp_path / f"{name}.mid"), pitch))
    for order in itertools.permutations(paths):
        rows = _rows([p for p, _ in order])
        assert sorted(rows) == sorted(order)


def test_duplicate_basenames_keep_their_own_scores(tmp_path):
    (tmp_path / "x").mkdir()
    (tmp_path / "y").mkdir()
    write_midi(tmp_path / "y" / "tune.mid", [72])
    write_midi(tmp_path / "x" / "tune.mid", [60])
    rows = _rows([str(tmp_path / "y" / "tune.mid"), str(tmp_path / "x" / "tune.mid")])
    assert sorted(rows) == [(str(tmp_path / "x" / "tune.mid"), 60), (str(tmp_path / "y" / "tune.mid"), 72)]


def test_skipped_melody_objects_do_not_shift_scores():
    from melody_features.core.representations import Melody

    melodies = [
        Melody.from_notes([60, 62], [0, 1], [1, 2], melody_id="first"),
        Melody.from_notes([66, 70], [0, 0.5], [1, 1.5], melody_id="polyphonic"),
        Melody.from_notes([72, 74], [0, 1], [1, 2], melody_id="last"),
    ]
    assert _rows(melodies) == [("first", 60), ("last", 72)]


def test_unloadable_file_is_not_sent_to_idyom(tmp_path):
    write_midi(tmp_path / "a.mid", [60])
    (tmp_path / "b.mid").write_bytes(b"not a midi file")
    write_midi(tmp_path / "c.mid", [72])
    rows = [(Path(p).name, v) for p, v in _rows(str(tmp_path))]
    assert rows == [("a.mid", 60), ("c.mid", 72)]
