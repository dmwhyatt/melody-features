"""Write MCSV files for the FANTASTIC reference run.

FANTASTIC 1.0 (Müllensiefen, 2009) reads MCSV files, the CSV format written
by MelConv, not MIDI. This script writes one MCSV file per reference melody,
with the columns FANTASTIC reads:

- ``onset`` and ``durs``: onset and sounding duration in seconds;
- ``dur16``: sounding duration in sixteenth notes, under the tempo map;
- ``pitch``: MIDI pitch;
- ``temperley``: 1 on the last note of each phrase. FANTASTIC takes phrases
  from this column (Grouper's segmentation in MelConv output); here it holds
  melody-features' own IOI-gap segmentation, so both programs analyse the
  same phrases.

The other columns are filled with values derived from the same data. Numbers
use a decimal comma, as FANTASTIC reads them with ``dec=","``.

Usage::

    python tests/fantastic_reference/make_mcsv.py OUTPUT_DIR
"""

from __future__ import annotations

import logging
import random
import sys
import warnings
from pathlib import Path

HERE = Path(__file__).parent
REPO = HERE.parent.parent
FIXTURES = REPO / "tests" / "fixtures" / "midi"

PHRASE_GAP = 1.5
SEED = 20261214
N_ESSEN = 24
FIXTURE_NAMES = ["twinkle.mid", "rests.mid", "meter_6_8.mid", "minor_key_a.mid", "tempo_change.mid"]

COLUMNS = [
    "onset", "onsetics", "takt", "beat", "ticks", "pitch", "durs", "durtic", "dur16",
    "tempo", "bpm", "numerator", "denominator", "phrase", "temperley",
]


def reference_files() -> list[Path]:
    import melody_features as mf

    essen = sorted(mf.get_corpus_files("essen"), key=lambda p: Path(p).name)
    sample = random.Random(SEED).sample(essen, N_ESSEN)
    return [Path(p) for p in sample] + [FIXTURES / name for name in FIXTURE_NAMES]


def _num(value: float) -> str:
    text = repr(float(value)) if isinstance(value, float) else str(value)
    return text.replace(".", ",")


def mcsv_rows(melody) -> list[list]:
    from melody_features.algorithms.pitch_spelling import _seconds_to_beats
    from melody_features.melody_tokenizer import phrase_bounds

    tempo_map = getattr(melody, "tempo_changes", None) or [(0.0, melody.tempo)]
    beat_starts = _seconds_to_beats(list(melody.starts), tempo_map)
    beat_ends = _seconds_to_beats(list(melody.ends), tempo_map)
    phrase_end = {stop - 1 for _, stop in phrase_bounds(melody, PHRASE_GAP)}
    phrase_of = {}
    for number, (start, stop) in enumerate(phrase_bounds(melody, PHRASE_GAP), start=1):
        for i in range(start, stop):
            phrase_of[i] = number

    rows = []
    for i, pitch in enumerate(melody.pitches):
        onset = float(melody.starts[i])
        durs = float(melody.ends[i]) - onset
        dur16 = 4.0 * (beat_ends[i] - beat_starts[i])
        beat = beat_starts[i]
        rows.append([
            onset, round(beat * 480), int(beat // 4) + 1, int(beat % 4) + 1,
            round((beat % 1) * 480), int(pitch), durs, round(dur16 * 120), dur16,
            float(melody.tempo), float(melody.tempo), 4, 4, phrase_of[i],
            1 if i in phrase_end else 0,
        ])
    return rows


def write_mcsv(melody, path: Path) -> None:
    lines = ["MCSV;melody-features reference export"]
    lines.append(";".join(COLUMNS))
    for row in mcsv_rows(melody):
        lines.append(";".join(_num(v) for v in row))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(out_dir: str) -> None:
    warnings.simplefilter("ignore")
    logging.disable(logging.CRITICAL)
    from melody_features.io.midi import load_midi

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for path in reference_files():
        melody = load_midi(str(path))
        if melody is None or len(melody.pitches) < 3:
            continue
        write_mcsv(melody, out / (path.stem + ".csv"))
        print(path.name)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else str(HERE / "mcsv"))
