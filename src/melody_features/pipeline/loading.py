"""Input loading helpers for the feature extraction pipeline.

Every input passes through one intake step, :func:`_load_melody_records`,
which gives it a `melody_num`. That number is the row's identity from then
on: feature workers, IDyOM temporary files and the output rows are all
joined by it, never by position or by `melody_id` (#12, #22).
"""

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass
from typing import List, Optional, Union

from natsort import natsorted

from ..io.midi import list_midi_files, load_midi
from ..core.representations import Melody
from ..utils.validation import _check_is_monophonic

FeatureInput = Union[os.PathLike, List[os.PathLike], List[Melody]]

STATUS_OK = "ok"
STATUS_POLYPHONIC = "skipped_polyphonic"
STATUS_NOT_MIDI = "skipped_not_midi"
STATUS_LOAD_FAILED = "load_failed"
STATUS_EXTRACTION_FAILED = "extraction_failed"


@dataclass
class MelodyRecord:
    """One input to the pipeline, whether or not it could be analysed.

    `data` is the melody's data dictionary (with `ID` and `melody_num` set)
    when the input loaded and passed validation, and None otherwise; `status`
    says which.
    """

    melody_num: Optional[int]
    melody_id: str
    status: str
    data: Optional[dict] = None


def _is_melody_list(input: object) -> bool:
    """Return whether `input` is a non-empty list of :class:`Melody` objects."""
    return isinstance(input, list) and bool(input) and all(
        isinstance(item, Melody) for item in input
    )


def _melody_paths(input: FeatureInput, keep_input_order: bool) -> List[object]:
    """Return the MIDI inputs named by a path, directory or list of paths.

    A list keeps the caller's order when `keep_input_order` is True and is
    naturally sorted otherwise (the 1.3.4 behaviour). A directory is always
    naturally sorted.
    """
    if isinstance(input, list):
        if any(isinstance(item, Melody) for item in input):
            raise ValueError(
                "Input list must contain only Melody objects or only file paths, not a mix"
            )
        return list(input) if keep_input_order else natsorted(input, key=str)
    if os.path.isdir(input):
        return list_midi_files(input)
    if isinstance(input, (str, os.PathLike)) and str(input).lower().endswith((".mid", ".midi")):
        return [str(input)]
    raise ValueError(
        "Input must be a directory containing MIDI files, a JSON file, a list "
        "of MIDI file paths, a list of Melody objects, or a single MIDI file path. "
        f"Got: {input}"
    )


def _load_all_records(
    input: FeatureInput, *, keep_input_order: bool = False
) -> List[MelodyRecord]:
    """Load, validate and number every input.

    Parameters
    ----------
    input : FeatureInput
        Path to input directory, JSON file, single MIDI file path, list of MIDI
        file paths, or list of :class:`Melody` objects
    keep_input_order : bool
        False (the 1.3.4 behaviour): a list of paths is naturally sorted, and
        only melodies that load and pass validation are numbered, 1, 2, ...
        True: inputs keep the caller's order and every input is numbered by
        its position, 1, 2, ..., including those that are skipped, so each
        input can be given its own output row (#39).

    Returns
    -------
    list of MelodyRecord
        One record per input, in output order. With `keep_input_order=False`,
        records of skipped inputs have `melody_num` None.

    Raises
    ------
    FileNotFoundError
        If a list of paths contains no MIDI files
    ValueError
        If input is not a valid type
    """
    logger = logging.getLogger("melody_features")
    # (melody_id, status, data) for every input, in output order.
    loaded: List[tuple] = []

    if _is_melody_list(input):
        for position, melody in enumerate(input, 1):
            if _check_is_monophonic(melody):
                loaded.append((melody.id, STATUS_OK, dict(melody.midi_data)))
            else:
                logger.warning("Skipping detected polyphonic melody: %s", melody.id or "Unknown")
                loaded.append((melody.id or f"melody_{position}", STATUS_POLYPHONIC, None))

        # Melodies without an ID are named by their position: with
        # `keep_input_order`, their position among all inputs, so that kept
        # and skipped melodies cannot share a name (#22); otherwise their
        # position among the retained melodies, as in 1.3.4.
        retained = 0
        for i, (melody_id, status, data) in enumerate(loaded):
            if status == STATUS_OK:
                retained += 1
                if not data.get("ID"):
                    data["ID"] = f"melody_{i + 1 if keep_input_order else retained}"
                loaded[i] = (data["ID"], status, data)

    elif (
        isinstance(input, (str, os.PathLike))
        and str(input).endswith(".json")
        and not os.path.isdir(input)
    ):
        with open(input, encoding="utf-8") as f:
            all_data = json.load(f)

        for position, melody_data in enumerate(all_data, 1):
            if not melody_data:
                loaded.append((f"melody_{position}", STATUS_LOAD_FAILED, None))
                continue
            melody_id = melody_data.get("ID") or f"melody_{position}"
            # The ID is written into the data so feature extraction can name the row.
            melody_data = dict(melody_data, ID=melody_id)
            if _check_is_monophonic(Melody(melody_data)):
                loaded.append((melody_id, STATUS_OK, melody_data))
            else:
                logger.warning(f"Skipping polyphonic melody from JSON: {melody_id}")
                loaded.append((melody_id, STATUS_POLYPHONIC, None))

    else:
        paths = _melody_paths(input, keep_input_order)
        if isinstance(input, list) and not any(
            isinstance(p, (str, os.PathLike)) and str(p).lower().endswith((".mid", ".midi"))
            for p in paths
        ):
            raise FileNotFoundError("No valid MIDI files found in the provided list")

        for path in paths:
            if not isinstance(path, (str, os.PathLike)):
                logger.warning(f"Skipping invalid file path: {path}")
                loaded.append((str(path), STATUS_NOT_MIDI, None))
                continue
            path = str(path)
            if not path.lower().endswith((".mid", ".midi")):
                logger.warning(f"Skipping non-MIDI file: {path}")
                loaded.append((path, STATUS_NOT_MIDI, None))
                continue
            try:
                melody = load_midi(path)
            except Exception as e:
                logger.error(f"Error importing {path}: {str(e)}")
                melody = None
            if melody is None:
                loaded.append((path, STATUS_LOAD_FAILED, None))
            elif _check_is_monophonic(melody):
                loaded.append((path, STATUS_OK, melody.midi_data))
            else:
                logger.warning(f"Skipping polyphonic file: {path}")
                loaded.append((path, STATUS_POLYPHONIC, None))

    records = []
    next_num = 1
    for melody_id, status, data in loaded:
        if keep_input_order or status == STATUS_OK:
            melody_num, next_num = next_num, next_num + 1
        else:
            melody_num = None  # skipped, and given no row
        if data is not None:
            data["melody_num"] = melody_num
        records.append(MelodyRecord(melody_num, melody_id, status, data))

    logger.info(
        "Processing %s melodies", sum(1 for r in records if r.status == STATUS_OK)
    )
    return records


def _load_melody_records(
    input: FeatureInput, *, keep_input_order: bool = False
) -> List[MelodyRecord]:
    """Load, validate and number every input.

    See :func:`_load_all_records`; records of skipped inputs are left out
    unless `keep_input_order` is True.
    """
    records = _load_all_records(input, keep_input_order=keep_input_order)
    return [r for r in records if r.melody_num is not None]


def _load_melody_data(input: FeatureInput) -> List[dict]:
    """Load and validate melody data from MIDI files, JSON, or Melody objects.

    Returns the data of every melody that loaded and passed validation, each
    with a unique `melody_num`, in `melody_num` order. See
    :func:`_load_melody_records`.
    """
    return [record.data for record in _load_melody_records(input)]
