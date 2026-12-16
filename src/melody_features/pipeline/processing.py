"""Per-melody and parallel processing helpers."""

from __future__ import annotations

import logging
import time
from typing import Dict, Iterable, List, Optional, Tuple

from tqdm import tqdm

from ..core.representations import Melody
from ..utils.warnings import suppress_common_melody_warnings
from .config import Config
from .timing import TIMING_STAT_CATEGORIES, _init_timing_stats


def _features_module():
    from melody_features import features as features_module

    return features_module


FEATURE_CATEGORIES = (
    "pitch_features",
    "pitch_class_features",
    "interval_features",
    "contour_features",
    "rhythm_features",
    "tonality_features",
    "metre_features",
    "expectation_features",
    "complexity_features",
    "corpus_features",
)
"""Output column groups, in column order. IDyOM columns follow them."""


def _idyom_value(idyom_results_dict, header, melody_num, fill):
    prefix, feature_name = header.split(".", 1)
    idyom_name = prefix[len("idyom_") : -len("_features")]
    return (
        idyom_results_dict.get(idyom_name, {})
        .get(str(melody_num), {})
        .get(feature_name, fill)
    )


def _build_feature_row(
    melody_num: object,
    melody_id: object,
    melody_features: Dict,
    headers: List[str],
    idyom_results_dict: Dict[str, dict],
    fill: object = 0.0,
) -> List:
    """Build one output row from computed features and IDyOM batch results.

    IDyOM results are keyed by `str(melody_num)`. `fill` is used for a
    feature the melody has no value for (0.0 in 1.3.4; NaN with
    ``nan_for_undefined=True``).
    """
    row = [melody_num, melody_id]
    for header in headers[2:]:
        if header.startswith("idyom_"):
            row.append(_idyom_value(idyom_results_dict, header, melody_num, fill))
        else:
            category, feature_name = header.split(".", 1)
            row.append(melody_features.get(category, {}).get(feature_name, fill))
    return row


def _build_headers(
    feature_results: Iterable[Dict],
    idyom_results_dict: Dict[str, dict],
) -> List[str]:
    """Return the output columns for a batch.

    Columns are grouped by feature category in a fixed order. Within a
    category they are the union of the features any melody returned, in the
    order the features were first seen, so a melody that fails (or returns
    fewer values) does not decide the columns for the batch (#21, #39), and
    no melody is computed twice to find them (#41).
    """
    seen: Dict[str, Dict[str, None]] = {}
    for melody_features in feature_results:
        for category, features in melody_features.items():
            if isinstance(features, dict):
                seen.setdefault(category, {}).update(dict.fromkeys(features))

    headers = ["melody_num", "melody_id"]
    categories = [c for c in FEATURE_CATEGORIES if c in seen]
    categories += [c for c in seen if c not in FEATURE_CATEGORIES]
    for category in categories:
        headers.extend(f"{category}.{name}" for name in seen[category])

    for idyom_name, idyom_results in idyom_results_dict.items():
        names: Dict[str, None] = {}
        for melody_result in (idyom_results or {}).values():
            names.update(dict.fromkeys(melody_result))
        if not names:
            names = {"mean_information_content": None}
        headers.extend(f"idyom_{idyom_name}_features.{name}" for name in names)

    return headers


def process_melody(args):
    """Process a single melody and return its features.

    Parameters
    ----------
    args : tuple
        Tuple containing (melody_data, corpus_stats, idyom_features, phrase_gap,
        max_ngram_order, key_estimation[, fantastic_parity[, nan_for_undefined
        [, partitura_parity]]])

    Returns
    -------
    tuple
        Tuple containing (melody_id, feature_dict, timings)
    """
    suppress_common_melody_warnings()

    features_module = _features_module()
    start_total = time.time()

    (
        melody_data, corpus_stats, _idyom_results_dict, phrase_gap, max_ngram_order,
        key_estimation, *options,
    ) = args
    fantastic_parity, nan_for_undefined, partitura_parity = (
        tuple(options) + (False, False, False)[len(options):]
    )
    mel = Melody(melody_data)

    timings: Dict[str, float] = {category: 0.0 for category in TIMING_STAT_CATEGORIES}

    start = time.time()
    pitch_features = features_module.get_pitch_features(mel)
    timings["absolute_pitch"] = time.time() - start

    start = time.time()
    pitch_class_features = features_module.get_pitch_class_features(mel)
    timings["pitch_class"] = time.time() - start

    start = time.time()
    interval_features = features_module.get_interval_features(mel)
    timings["pitch_interval"] = time.time() - start

    start = time.time()
    contour_features = features_module.get_contour_features(mel)
    timings["contour"] = time.time() - start

    rhythm_features, rhythm_timings = features_module.collect_rhythm_for_pipeline(mel)
    timings["timing"] = rhythm_timings["timing"]
    timings["inter_onset_interval"] = rhythm_timings["inter_onset_interval"]

    start = time.time()
    tonality_features = features_module.get_tonality_features(
        mel, key_estimation=key_estimation, partitura_parity=partitura_parity
    )
    timings["tonality"] = time.time() - start

    start = time.time()
    metre_features = features_module.get_metre_features(mel)
    timings["metre"] = time.time() - start

    start = time.time()
    expectation_features = features_module.get_expectation_features(mel)
    timings["expectation"] = time.time() - start

    start = time.time()
    complexity_features = features_module.get_complexity_features(
        mel, phrase_gap=phrase_gap, max_ngram_order=max_ngram_order
    )
    timings["complexity"] = time.time() - start

    start = time.time()
    lexical_diversity_features = features_module.get_lexical_diversity_features(
        mel,
        phrase_gap=phrase_gap,
        max_ngram_order=max_ngram_order,
        fantastic_parity=fantastic_parity,
    )
    timings["lexical_diversity"] = time.time() - start

    melody_features = {
        "pitch_features": pitch_features,
        "pitch_class_features": pitch_class_features,
        "interval_features": interval_features,
        "contour_features": contour_features,
        "rhythm_features": rhythm_features,
        "tonality_features": tonality_features,
        "metre_features": metre_features,
        "expectation_features": expectation_features,
        "complexity_features": {**complexity_features, **lexical_diversity_features},
    }

    if fantastic_parity:
        # FANTASTIC's R code averages these features over phrases (D15).
        from melody_features.algorithms.fantastic import (
            apply_fantastic_summary,
            fantastic_melody_summary,
        )

        summary = fantastic_melody_summary(mel, phrase_gap=phrase_gap)
        for category, category_features in melody_features.items():
            apply_fantastic_summary(category_features, summary, category)

    if corpus_stats:
        start = time.time()
        melody_features["corpus_features"] = features_module.get_corpus_features(
            mel,
            corpus_stats,
            phrase_gap=phrase_gap,
            max_ngram_order=max_ngram_order,
            fantastic_parity=fantastic_parity,
            nan_for_undefined=nan_for_undefined,
        )
        timings["corpus"] = time.time() - start

    timings["total"] = time.time() - start_total

    return melody_data["ID"], melody_features, timings


def _melody_args(
    melody_data: dict,
    corpus_stats: Optional[dict],
    config: Config,
    fantastic_parity: bool = False,
    nan_for_undefined: bool = False,
    partitura_parity: bool = False,
) -> tuple:
    """Arguments for :func:`process_melody` for one melody."""
    return (
        melody_data,
        corpus_stats,
        None,  # unused; IDyOM results are joined after processing
        config.fantastic.phrase_gap,
        config.fantastic.max_ngram_order,
        config.key_estimation,
        fantastic_parity,
        nan_for_undefined,
        partitura_parity,
    )


def _process_numbered(item: Tuple[int, tuple]) -> Tuple[int, Optional[tuple], Optional[str]]:
    """Worker entry point: process one melody, keeping its `melody_num`.

    Errors are returned rather than raised, so that one melody that fails
    does not stop the pool (#17, #21).
    """
    melody_num, args = item
    try:
        return melody_num, process_melody(args), None
    except Exception as e:  # reported per melody by the caller
        return melody_num, None, f"{type(e).__name__}: {e}"


def _resolve_n_jobs(n_jobs: Optional[int], n_melodies: int) -> int:
    """Number of worker processes to use: `n_jobs`, capped at `n_melodies`.

    None or -1 means one per CPU core; other negative values count back from
    that, as in joblib (-2 is all cores but one).
    """
    from multiprocessing import cpu_count

    if n_jobs is None:
        n_jobs = -1
    if not isinstance(n_jobs, int) or isinstance(n_jobs, bool) or n_jobs == 0:
        raise ValueError(f"n_jobs must be a non-zero integer or None, got {n_jobs!r}")
    if n_jobs < 0:
        n_jobs = max(1, cpu_count() + 1 + n_jobs)
    return max(1, min(n_jobs, n_melodies))


def _make_pool(n_workers: int):
    """Create a worker pool without changing the global start method (#41).

    Uses the ``fork`` start method where the platform has it, as 1.3.4 did,
    so that scripts without an ``if __name__ == "__main__"`` guard keep
    working; otherwise the platform default.
    """
    import multiprocessing as mp

    if "fork" in mp.get_all_start_methods():
        context = mp.get_context("fork")
    else:
        context = mp.get_context()
    return context.Pool(n_workers)


def _process_melodies(
    melody_args: List[Tuple[int, tuple]],
    n_jobs: Optional[int] = None,
) -> Tuple[Dict[int, tuple], Dict[int, str]]:
    """Process melodies, in parallel where worthwhile.

    Parameters
    ----------
    melody_args : list of (melody_num, args)
        One work item per melody; `args` is passed to :func:`process_melody`.
    n_jobs : int, optional
        Worker processes; see :func:`_resolve_n_jobs`. With one worker, or
        one melody, no pool is started.

    Returns
    -------
    results : dict
        `melody_num` -> :func:`process_melody` result, for melodies that
        succeeded.
    errors : dict
        `melody_num` -> error message, for melodies that raised.

    If the pool itself fails, the melodies that have not finished are
    processed sequentially; finished melodies are kept and not repeated (#17).
    """
    logger = logging.getLogger("melody_features")
    results: Dict[int, tuple] = {}
    errors: Dict[int, str] = {}
    n_melodies = len(melody_args)
    tqdm_kwargs = {
        "unit": "melody",
        "dynamic_ncols": True,
        "mininterval": 0.1,
        "maxinterval": 0.5,
        "smoothing": 0.3,
        "bar_format": "{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}]",
    }

    def record(outcome):
        melody_num, result, error = outcome
        if error is None:
            results[melody_num] = result
        else:
            logger.error("Error processing melody %s: %s", melody_num, error)
            errors[melody_num] = error

    n_workers = _resolve_n_jobs(n_jobs, n_melodies) if n_melodies else 1
    if n_workers > 1:
        # Small chunks keep the progress bar moving; imap_unordered avoids
        # waiting on one slow chunk. Rows are put in melody_num order later.
        chunk_size = max(1, min(4, n_melodies // (n_workers * 16)))
        logger.info("Processing melodies in parallel with %s workers", n_workers)
        try:
            with _make_pool(n_workers) as pool:
                outcomes = pool.imap_unordered(_process_numbered, melody_args, chunksize=chunk_size)
                for outcome in tqdm(
                    outcomes, desc="Processing melodies", total=n_melodies, **tqdm_kwargs
                ):
                    record(outcome)
        except Exception as e:
            logger.warning(
                "Parallel processing failed (%s); processing the %s unfinished melodies sequentially",
                e,
                n_melodies - len(results) - len(errors),
            )

    pending = [item for item in melody_args if item[0] not in results and item[0] not in errors]
    if pending:
        desc = "Processing melodies" if n_workers == 1 else "Processing melodies (sequential)"
        for item in tqdm(pending, desc=desc, total=len(pending), **tqdm_kwargs):
            record(_process_numbered(item))

    return results, errors
