"""
This module contains functions to compute features from melodies.
Features are the product of an input list and at least one algorithm.
"""

__author__ = "David Whyatt"

import warnings
from importlib import resources

from .feature_decorators import (
    fantastic, idyom, midi_toolbox, melsim, jsymbolic, novel, simile, partitura, must,
    FeatureType, feature_type, interval, pitch_class, contour, tonality, metre, absolute, timing,
    lexical_diversity, expectation, complexity,
    pitch, rhythm, both
)
from .feature_dispatch import collect_feature_values as _dispatch_collect_feature_values
from .feature_dispatch import invoke_feature as _dispatch_invoke_feature
from .feature_registry import get_features_by_domain as _registry_get_features_by_domain
from .feature_registry import (
    get_features_by_domain_and_types as _registry_get_features_by_domain_and_types,
)
from .feature_registry import get_features_by_source as _registry_get_features_by_source
from .feature_registry import get_features_by_type as _registry_get_features_by_type
from .feature_registry import list_available_features
from .feature_definitions.absolute_pitch import (
    pitch_range,
    ambitus,
    pitch_standard_deviation,
    pitch_variability,
    first_pitch,
    last_pitch,
    basic_pitch_histogram,
    melodic_pitch_variety,
    mean_pitch,
    most_common_pitch,
    number_of_unique_pitches,
    number_of_common_pitches,
    tessitura,
    mean_tessitura,
    tessitura_std,
    prevalence_of_most_common_pitch,
    relative_prevalence_of_top_pitches,
    interval_between_most_prevalent_pitches,
    pitch_skewness,
    pitch_kurtosis,
    importance_of_bass_register,
    importance_of_middle_register,
    importance_of_high_register,
    pitch_spelling,
    repeated_notes,
    stepwise_motion,
)
from .feature_definitions.pitch_class import (
    _pcdist1_vector,
    _consecutive_fifths,
    pitch_class_variability,
    pitch_class_variability_after_folding,
    pcdist1,
    pcdist2,
    first_pitch_class,
    last_pitch_class,
    dominant_spread,
    mean_pitch_class,
    most_common_pitch_class,
    number_of_unique_pitch_classes,
    number_of_common_pitch_classes,
    number_of_common_pitches_classes,
    prevalence_of_most_common_pitch_class,
    relative_prevalence_of_top_pitch_classes,
    interval_between_most_prevalent_pitch_classes,
    folded_fifths_pitch_class_histogram,
    pitch_class_skewness,
    pitch_class_kurtosis,
    pitch_class_skewness_after_folding,
    pitch_class_kurtosis_after_folding,
    strong_tonal_centres,
)
from .feature_definitions.pitch_interval import (
    _ivdist1_vector,
    pitch_interval,
    absolute_interval_range,
    mean_absolute_interval,
    mean_melodic_interval,
    standard_deviation_absolute_interval,
    modal_interval,
    most_common_interval,
    ivdist1,
    ivdist2,
    ivdirdist1,
    ivsizedist1,
    interval_direction,
    interval_direction_mean,
    interval_direction_std,
    average_length_of_melodic_arcs,
    average_interval_span_by_melodic_arcs,
    distance_between_most_prevalent_melodic_intervals,
    melodic_interval_histogram,
    melodic_large_intervals,
    variable_melodic_intervals,
    melodic_thirds,
    melodic_perfect_fourths,
    melodic_tritones,
    melodic_perfect_fifths,
    melodic_sixths,
    melodic_sevenths,
    melodic_octaves,
    minor_major_third_ratio,
    direction_of_melodic_motion,
    number_of_common_melodic_intervals,
    prevalence_of_most_common_melodic_interval,
    relative_prevalence_of_most_common_melodic_intervals,
    amount_of_arpeggiation,
    chromatic_motion,
)
from .feature_definitions.expectation import (
    _get_key_distances,
    get_narmour_features,
    _stability_distance,
    _get_simonton_transition_matrix,
    narmour_registral_direction,
    narmour_proximity,
    narmour_closure,
    narmour_registral_return,
    narmour_intervallic_difference,
    melodic_embellishment,
    mobility,
    mean_mobility,
    mobility_std,
    melodic_attraction,
    mean_melodic_attraction,
    melodic_attraction_std,
    melodic_accent,
    mean_melodic_accent,
    melodic_accent_std,
    compltrans,
    pitch_stm_mean_information_content,
    pitch_ltm_mean_information_content,
    rhythm_stm_mean_information_content,
    rhythm_ltm_mean_information_content,
)
from .feature_definitions.metre import (
    _meter_accent_mean,
    metric_hierarchy,
    meter_accent,
    meter_numerator,
    meter_denominator,
    proportion_of_time_in_first_meter,
    number_of_unique_time_signatures,
    syncopation,
    syncopicity,
)
from .feature_definitions.corpus import (
    _fantastic_melody_tokens,
    _fantastic_melody_tf_df,
    _fantastic_log_normalized_tf_df,
    _fantastic_melody_ngram_counts,
    _fantastic_min_tie_ranks,
    _compute_corpus_feature_bundle,
    _setup_corpus_statistics,
    get_ngram_document_frequency,
    InverseEntropyWeighting,
    tfdf_spearman,
    tfdf_kendall,
    mean_log_tfdf,
    norm_log_dist,
    max_log_df,
    min_log_df,
    mean_log_df,
    mean_global_local_weight,
    std_global_local_weight,
    mean_global_weight,
    df_mean_entropy,
    df_mean_productivity,
    df_simpsons_d,
    df_yules_k,
    df_sichels_s,
    df_honores_h,
    tfidf_mean_entropy,
    tfidf_yules_k,
    tfidf_simpsons_d,
    std_global_weight,
    get_corpus_features,
)
from .feature_utils import _get_durations
from .utils.warnings import suppress_common_melody_warnings
from .feature_definitions.contour import (
    get_step_contour_features,
    get_interpolation_contour_features,
    comb_contour_matrix,
    get_comb_contour_matrix,
    get_polynomial_contour_features,
    get_huron_contour_features,
    get_contour_features,
)
from .feature_definitions.tonality import (
    _normalize_key_root,
    _canonical_key_string,
    _resolve_key_for_melody,
    _tonality_correlations_for_key,
    infer_key_from_pitches,
    key,
    keyname,
    tonalness,
    tonal_clarity,
    tonal_spike,
    referent,
    tonal_tension,
    mean_cloud_diameter,
    std_cloud_diameter,
    mean_cloud_momentum,
    std_cloud_momentum,
    mean_tensile_strain,
    std_tensile_strain,
    tonalness_histogram,
    inscale,
    proportion_inscale,
    longest_monotonic_conjunct_scalar_passage,
    longest_conjunct_scalar_passage,
    proportion_conjunct_scalar,
    proportion_scalar,
    mode,
    get_tonality_features,
)
from .feature_definitions.timing import (
    _durdist1_vector,
    _get_tempo,
    _rhythmic_run_lengths,
    _rhythmic_value_offsets,
    _silent_run_lengths_qn,
    _calculate_thresholded_peak_table,
    _get_beat_histogram_values_from_ticks,
    _compute_beat_histogram_tables,
    _count_strong_pulses,
    _is_factor_or_multiple,
    durdist1,
    durdist2,
    initial_tempo,
    mean_tempo,
    tempo_variability,
    duration_range,
    mean_duration,
    average_note_duration,
    duration_standard_deviation,
    variability_of_note_durations,
    modal_duration,
    length,
    total_number_of_notes,
    number_of_unique_durations,
    global_duration,
    duration_in_seconds,
    note_density,
    note_density_variability,
    note_density_per_quarter_note,
    note_density_per_quarter_note_variability,
    duration_histogram,
    range_of_rhythmic_values,
    number_of_different_rhythmic_values_present,
    number_of_common_rhythmic_values_present,
    prevalence_of_very_short_rhythmic_values,
    prevalence_of_short_rhythmic_values,
    prevalence_of_medium_rhythmic_values,
    prevalence_of_long_rhythmic_values,
    prevalence_of_very_long_rhythmic_values,
    prevalence_of_dotted_notes,
    shortest_rhythmic_value,
    longest_rhythmic_value,
    mean_rhythmic_value,
    most_common_rhythmic_value,
    prevalence_of_most_common_rhythmic_value,
    relative_prevalence_of_most_common_rhythmic_values,
    difference_between_most_common_rhythmic_values,
    mean_rhythmic_value_run_length,
    median_rhythmic_value_run_length,
    variability_in_rhythmic_value_run_lengths,
    mean_rhythmic_value_offset,
    median_rhythmic_value_offset,
    variability_of_rhythmic_value_offsets,
    complete_rests_fraction,
    longest_complete_rest,
    mean_complete_rest_duration,
    median_complete_rest_duration,
    variability_of_complete_rest_durations,
    strongest_rhythmic_pulse,
    strongest_rhythmic_pulse_tempo_standardized,
    second_strongest_rhythmic_pulse,
    second_strongest_rhythmic_pulse_tempo_standardized,
    harmonicity_of_two_strongest_rhythmic_pulses,
    harmonicity_of_two_strongest_rhythmic_pulses_tempo_standardized,
    strength_of_strongest_rhythmic_pulse,
    strength_of_strongest_rhythmic_pulse_tempo_standardized,
    strength_of_second_strongest_rhythmic_pulse,
    strength_of_second_strongest_rhythmic_pulse_tempo_standardized,
    strength_ratio_of_two_strongest_rhythmic_pulses,
    strength_ratio_of_two_strongest_rhythmic_pulses_tempo_standardized,
    combined_strength_of_two_strongest_rhythmic_pulses,
    combined_strength_of_two_strongest_rhythmic_pulses_tempo_standardized,
    rhythmic_variability,
    rhythmic_variability_tempo_standardized,
    rhythmic_looseness,
    rhythmic_looseness_tempo_standardized,
    polyrhythms,
    polyrhythms_tempo_standardized,
    number_of_strong_rhythmic_pulses,
    number_of_strong_rhythmic_pulses_tempo_standardized,
    number_of_moderate_rhythmic_pulses,
    number_of_moderate_rhythmic_pulses_tempo_standardized,
    number_of_relatively_strong_rhythmic_pulses,
    number_of_relatively_strong_rhythmic_pulses_tempo_standardized,
    minimum_note_duration,
    maximum_note_duration,
    equal_duration_transitions,
    half_duration_transitions,
    dotted_duration_transitions,
    amount_of_staccato,
    short_note_fraction,
    npvi,
    onset_autocorrelation,
    onset_autocorr_peak,
)
from .feature_definitions.inter_onset_interval import (
    ioi,
    ioi_mean,
    average_time_between_attacks,
    ioi_standard_deviation,
    variability_of_time_between_attacks,
    ioi_ratio,
    ioi_ratio_mean,
    ioi_ratio_standard_deviation,
    ioi_range,
    ioi_contour,
    ioi_contour_mean,
    ioi_contour_standard_deviation,
    ioi_histogram,
)
from .feature_definitions.complexity import (
    _KK_MAJ_PROFILE,
    _KK_MIN_PROFILE,
    _kkcc_from_pcd,
    _keymode_from_pcd,
    _tonality_midi_toolbox,
    _notedensity_seconds,
    _complebm,
    pitch_entropy,
    interval_entropy,
    duration_entropy,
    duration_accent,
    mean_duration_accent,
    duration_accent_std,
    tonal_entropy,
    gradus,
    complebm_pitch,
    complebm_rhythm,
    complebm_optimal,
    bisect_unbalance,
    center_mass_offset,
    event_heterogeneity,
    av_abs_interval,
    mel_abruptness,
    dur_abruptness,
    rhythm_abruptness,
    asym_total,
    asym_index,
    event_density,
    av_local_p1_entropy,
    p1_entropy,
    p2_entropy,
    p3_entropy,
    i1_entropy,
    i2_entropy,
    d1_entropy,
    d2_entropy,
    d3_entropy,
    wp_entropy,
    pdist1,
    pdist2,
    pdist3,
    idist1,
    idist2,
    ddist1,
    ddist2,
    ddist3,
)
from .feature_definitions.lexical_diversity import (
    get_mtype_features,
    get_lexical_diversity_features,
)
from .idyom.config import (
    VALID_VIEWPOINTS,
    IDyOMConfig,
    _DEFAULT_CORPUS,
    _DEFAULT_IDYOM_CONFIGS,
    _default_idyom_configs,
    _IDYOM_MEAN_INFORMATION_CONTENT_EXPORTS,
    _resolve_idyom_corpus,
    _validate_viewpoints,
)
from .idyom.interface import run_idyom
from .idyom.runners import (
    _cleanup_idyom_temp_output,
    _idyom_mean_information_content,
    _melody_idyom_input_directory,
    _run_idyom_analysis,
    create_temp_midi_with_key_signature,
    get_idyom_results,
    to_mido_key_string,
)
from .pipeline.config import (
    Config,
    DEFAULT_MAX_NGRAM_ORDER,
    FantasticConfig,
    _setup_default_config,
    _validate_config,
)
from .pipeline.loading import (
    _load_all_records,
    STATUS_EXTRACTION_FAILED,
    STATUS_OK,
    FeatureInput,
    _load_melody_data,
    _load_melody_records,
)
from .pipeline.output import (
    _get_category_display_name,
    log_timing_statistics,
    rename_feature_columns,
)
from .pipeline.processing import (
    _build_feature_row,
    _build_headers,
    _melody_args,
    _process_melodies,
    _resolve_n_jobs,
    process_melody,
)
from .pipeline.timing import TIMING_STAT_CATEGORIES, _init_timing_stats
from .utils.logging import _setup_logger
from .utils.validation import _check_is_monophonic

suppress_common_melody_warnings()

import csv
import inspect
import json
import math
import os
import shutil
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

import glob
import logging
import time
from typing import Dict, List, Optional, Tuple, Union, Literal, Any

from .feature_utils import is_undefined

import mido
import numpy as np
import pandas as pd
import scipy
import scipy.special
import scipy.stats
from functools import lru_cache
from natsort import natsorted
from tqdm import tqdm

from melody_features.algorithms import (
    arpeggiation_proportion,
    chromatic_motion_proportion,
    circle_of_fifths,
    compute_tonality_vector,
    get_duration_ratios,
    melodic_embellishment_proportion,
    n_percent_significant_values,
    rank_values,
    repeated_notes_proportion,
    stepwise_motion_proportion,
)
from melody_features.corpus import load_corpus_stats, make_corpus_stats, validate_corpus_stats
from melody_features.utils.distributional import (
    distribution_proportions,
    histogram_bins,
    kurtosis,
    skew,
)
from melody_features.io.midi import import_midi
from melody_features.melody_tokenizer import FantasticTokenizer
from melody_features.algorithms.narmour import (
    closure,
    intervallic_difference,
    proximity,
    registral_direction,
    registral_return,
)
from melody_features.ngram_counter import NGramCounter
from melody_features.core.representations import Melody
from melody_features.feature_histogram import (
    PitchHistogram,
    PitchClassHistogram,
    DurationHistogram,
    RhythmicValueHistogram,
    create_rhythmic_value_histogram,
    create_beat_histogram,
    create_melodic_interval_histogram,
)
from melody_features.utils.stats import (
    distribution_entropy,
    get_mode,
    midi_toolbox_entropy,
    range_func,
    shannon_entropy,
    standard_deviation,
)
from melody_features.algorithms.meter_estimation import (
    compute_onset_autocorrelation,
    duration_accent as _duration_accent,
    melodic_accent as _melodic_accent,
    metric_hierarchy as _metric_hierarchy,
)
from melody_features.algorithms.pitch_spelling import (
    estimate_spelling_from_melody as _estimate_spelling_from_melody,
)
from melody_features.algorithms.tonal_tension import (
    estimate_tonaltension,
    SCALE_FACTOR,
    DEFAULT_WEIGHTS,
    ALPHA,
    BETA
)

def _get_features_by_type(feature_type: str) -> dict:
    """Get all features of a specific type.

    Parameters
    ----------
    feature_type : str
        The type of features to collect (e.g., 'absolute', 'contour', 'tonality', etc.)

    Returns
    -------
    dict
        Dictionary mapping feature names to functions
    """
    current_module = sys.modules[__name__]
    return _registry_get_features_by_type(current_module, feature_type)

def _get_features_by_domain(domain: str) -> dict:
    """Get all features of a specific domain.

    Parameters
    ----------
    domain : str
        The domain of features to collect ('pitch', 'rhythm', or 'both')

    Returns
    -------
    dict
        Dictionary mapping feature names to functions
    """
    current_module = sys.modules[__name__]
    return _registry_get_features_by_domain(current_module, domain)

def _get_features_by_domain_and_types(domain: str, allowed_types: list[str]) -> dict:
    """Get all features of a specific domain that match any of the allowed types.

    Parameters
    ----------
    domain : str
        The domain of features to collect ('pitch', 'rhythm', or 'both')
    allowed_types : list[str]
        List of allowed feature types (e.g., ['absolute', 'interval'])

    Returns
    -------
    dict
        Dictionary mapping feature names to functions
    """
    current_module = sys.modules[__name__]
    return _registry_get_features_by_domain_and_types(
        current_module,
        domain,
        allowed_types,
    )

def _invoke_feature(func, melody: Melody, **extra):
    """Call a feature function, binding `melody` fields and extras by parameter name."""
    return _dispatch_invoke_feature(
        func,
        melody,
        default_max_ngram_order=DEFAULT_MAX_NGRAM_ORDER,
        **extra,
    )

def _collect_feature_values(
    feature_functions: Dict[str, callable],
    melody: Melody,
    *,
    tuple_suffix: Optional[str] = None,
    **extra,
) -> Dict[str, Any]:
    """Compute feature functions with shared melody argument dispatch."""
    return _dispatch_collect_feature_values(
        feature_functions,
        melody,
        default_max_ngram_order=DEFAULT_MAX_NGRAM_ORDER,
        tuple_suffix=tuple_suffix,
        **extra,
    )

def get_pitch_features(melody: Melody) -> Dict:
    """Dynamically collect all pitch features for a melody.

    Collects features decorated with @pitch domain and @absolute type.

    Parameters
    ----------
    melody : Melody
        The melody to analyze

    Returns
    -------
    Dict
        Dictionary of pitch feature values
    """
    pitch_functions = _get_features_by_domain_and_types("pitch", ["absolute"])
    return _collect_feature_values(pitch_functions, melody)

def get_pitch_class_features(melody: Melody) -> Dict:
    """Dynamically collect all pitch class features for a melody.

    Collects features decorated with @pitch domain and @pitch_class type.

    Parameters
    ----------
    melody : Melody
        The melody to analyze

    Returns
    -------
    Dict
        Dictionary of pitch class feature values
    """
    pitch_class_functions = _get_features_by_domain_and_types("pitch", ["pitch_class"])
    return _collect_feature_values(pitch_class_functions, melody)

# I still think this is cool and I like it a lot, but it's not included in any of the software
# since this feature set is the result of a systematic review of toolboxes, we can't return it right now
# but it's here and it works
@novel
def temperley_likelihood(
    pitches: list[int], log: bool = False, durations: Optional[list[float]] = None
) -> float:
    """
    The likelihood of a melody under David Temperley's Bayesian pitch model
    (http://davidtemperley.com/wp-content/uploads/2015/11/temperley-cs08.pdf).

    Each note after the first is scored by a range profile centred on the
    melody's central pitch, a proximity profile centred on the previous note
    and a major or minor key profile. The central pitch is integrated out
    over its prior rather than sampled, so the result is deterministic, and
    probabilities are combined in log space, so long melodies do not
    underflow to 0 (#38).

    Parameters
    ----------
    pitches : list[int]
        List of MIDI pitch values
    log : bool, optional
        If True, return the natural-log likelihood, which stays usable for
        long melodies. If False (default), return the probability itself,
        which underflows to 0.0 for long melodies.
    durations : list[float], optional
        Note durations, used to choose between the major and minor key
        profile. Each pitch class is weighted by its total duration, as for
        ``key`` and ``mode``, so the choice agrees with the ``mode`` column
        (#56). Without durations every note counts once. The pipeline passes
        them.

    Returns
    -------
    float
        Probability of the melody, or its natural log with ``log=True``.
        Melodies with fewer than two notes give 1.0 (0.0 with ``log=True``):
        no note is predicted. Before 1.4.0 the result came from one random
        draw of the central pitch.

    Raises
    ------
    ValueError
        If a pitch is not a whole MIDI note number from 0 to 127.
    """
    for pitch in pitches:
        if not (float(pitch).is_integer() and 0 <= pitch <= 127):
            raise ValueError(f"Pitches must be MIDI note numbers 0-127, got {pitch}")
    if len(pitches) < 2:
        return 0.0 if log else 1.0

    # Every MIDI pitch, so any note can be looked up and the profiles are
    # normalised over the whole MIDI range.
    notes_ints = np.arange(0, 128, 1)
    key_profile = np.array(
        [0.184, 0.001, 0.155, 0.003, 0.191, 0.109, 0.005, 0.214, 0.001, 0.078, 0.004, 0.055]
        if "major" in compute_tonality_vector([p % 12 for p in pitches], durations)[0][0]
        else [0.192, 0.005, 0.149, 0.179, 0.002, 0.144, 0.002, 0.201, 0.038, 0.012, 0.053, 0.022]
    )
    key_profile = np.resize(key_profile, len(notes_ints))  # repeat by pitch class

    central_prior = scipy.stats.norm.pdf(notes_ints, loc=68, scale=np.sqrt(5.0))
    central_prior = central_prior / central_prior.sum()
    keep = central_prior > 0
    centrals = notes_ints[keep]

    # range_profiles[c, x]: range profile for central pitch c at pitch x.
    range_profiles = scipy.stats.norm.pdf(
        notes_ints[None, :], loc=centrals[:, None], scale=np.sqrt(23.0)
    )
    previous = np.asarray(pitches[:-1], dtype=float)
    current = np.asarray(pitches[1:], dtype=int)
    # prox_key[i, x]: proximity to note i times the key profile, at pitch x.
    prox_key = scipy.stats.norm.pdf(
        notes_ints[None, :], loc=previous[:, None], scale=np.sqrt(10)
    ) * key_profile[None, :]

    # log P(note i+1 | central c) = log(range * prox * key at the note) - log(normaliser)
    numerators = range_profiles[:, current] * prox_key[np.arange(len(current)), current][None, :]
    normalisers = range_profiles @ prox_key.T
    with np.errstate(divide="ignore"):
        log_given_central = np.log(numerators).sum(axis=1) - np.log(normalisers).sum(axis=1)
    log_likelihood = float(
        scipy.special.logsumexp(log_given_central + np.log(central_prior[keep]))
    )
    return log_likelihood if log else float(np.exp(log_likelihood))

def get_complexity_features(
    melody: Melody, phrase_gap: float = 1.5, max_ngram_order: int = DEFAULT_MAX_NGRAM_ORDER
) -> Dict:
    """Dynamically collect all complexity features for a melody."""
    complexity_functions = _get_features_by_type(FeatureType.COMPLEXITY)
    skip = frozenset({"InverseEntropyWeighting", "get_mtype_features"})
    filtered = {
        name: func for name, func in complexity_functions.items() if name not in skip
    }
    return _collect_feature_values(
        filtered,
        melody,
        phrase_gap=phrase_gap,
        max_ngram_order=max_ngram_order,
    )

def get_complexity_feature_bundle(
    melody: Melody,
    phrase_gap: float = 1.5,
    max_ngram_order: int = DEFAULT_MAX_NGRAM_ORDER,
) -> Dict:
    """Return complexity and lexical-diversity features for export."""
    return {
        **get_complexity_features(
            melody, phrase_gap=phrase_gap, max_ngram_order=max_ngram_order
        ),
        **get_lexical_diversity_features(
            melody, phrase_gap=phrase_gap, max_ngram_order=max_ngram_order
        ),
    }

def get_interval_features(melody: Melody) -> Dict:
    """Dynamically collect all interval features for a melody.
    Collects features decorated with @pitch domain and @interval type.

    Parameters
    ----------
    melody : Melody
        The melody to analyze

    Returns
    -------
    Dict
        Dictionary of interval feature values
    """
    interval_functions = _get_features_by_domain_and_types("pitch", ["interval"])
    return _collect_feature_values(interval_functions, melody, tuple_suffix="sd")

def _collect_rhythm_domain_features(melody: Melody, allowed_types: list[str]) -> Dict:
    """Collect @rhythm-domain features whose types intersect `allowed_types`."""
    rhythm_functions = _get_features_by_domain_and_types("rhythm", allowed_types)
    return _collect_feature_values(rhythm_functions, melody, tuple_suffix="std")

def get_timing_features(melody: Melody) -> Dict:
    """Collect @rhythm-domain features decorated with @timing."""
    return _collect_rhythm_domain_features(melody, ["timing"])

def get_inter_onset_interval_features(melody: Melody) -> Dict:
    """Collect @rhythm-domain features decorated with @interval (IOI family)."""
    return _collect_rhythm_domain_features(melody, ["interval"])

def get_rhythm_features(melody: Melody) -> Dict:
    """Dynamically collect all rhythm features for a melody.

    Combines timing and inter-onset interval features for backward-compatible
    `rhythm_features` export. `metric_hierarchy` and `meter_accent` are
    excluded here since they are already reported under `metre_features`
    (via `get_metre_features`); including them in both would duplicate the
    same values under two column prefixes (`timing.*` and `metre.*`).
    """
    features: Dict[str, Any] = {}
    features.update(get_timing_features(melody))
    features.update(get_inter_onset_interval_features(melody))
    return features


def collect_rhythm_for_pipeline(melody: Melody) -> tuple[Dict[str, Any], Dict[str, float]]:
    """Collect rhythm features and per-subcategory timings for pipeline workers.

    `timing` and `inter_onset_interval` are timed separately so pipeline
    statistics keep them as discrete taxonomy categories. `metric_hierarchy`
    and `meter_accent` are intentionally omitted here; they are collected
    once, under `metre_features`, to avoid duplicating them under both
    `timing.*` and `metre.*` column prefixes.
    """
    rhythm_timings: Dict[str, float] = {}

    start = time.time()
    timing_features = get_timing_features(melody)
    rhythm_timings["timing"] = time.time() - start

    start = time.time()
    ioi_features = get_inter_onset_interval_features(melody)
    rhythm_timings["inter_onset_interval"] = time.time() - start

    rhythm_features = {
        **timing_features,
        **ioi_features,
    }
    return rhythm_features, rhythm_timings

def get_expectation_features(melody: Melody) -> Dict:
    """Dynamically collect all expectation features for a melody."""
    expectation_functions = _get_features_by_type(FeatureType.EXPECTATION)
    filtered = {
        name: func
        for name, func in expectation_functions.items()
        if name not in _IDYOM_MEAN_INFORMATION_CONTENT_EXPORTS
    }
    return _collect_feature_values(
        filtered, melody, tuple_suffix="std", numeric_tuple_only=True
    )

def get_metre_features(melody: Melody) -> Dict:
    """Dynamically collect all metre features for a melody."""
    metre_functions = _get_features_by_type(FeatureType.METRE)
    return _collect_feature_values(metre_functions, melody)


def _get_features_by_source(source: str) -> Dict[str, callable]:
    """Get all functions/classes decorated with a specific source."""
    return _registry_get_features_by_source(sys.modules[__name__], source)

def get_fantastic_features(
    melody: Melody,
    corpus_stats: Optional[dict] = None,
    phrase_gap: float = 1.5,
    max_ngram_order: int = DEFAULT_MAX_NGRAM_ORDER,
    fantastic_parity: bool = False,
) -> Dict:
    """Get all FANTASTIC features for a melody.

    Parameters
    ----------
    melody : Melody
        The melody to analyze
    corpus_stats : Optional[dict], optional
        Corpus statistics for distributional features (default: None)
    phrase_gap : float, optional
        Gap threshold for phrase segmentation (default: 1.5)
    max_ngram_order : int, optional
        Maximum inclusive n-gram length (default: 5)
    fantastic_parity : bool, optional
        Reproduce the FANTASTIC 1.0 R code, bugs included; some values then
        do not mean what their names say (see "Reproducing the FANTASTIC R
        code" in the usage guide) (default: False)

    Returns
    -------
    Dict
        Dictionary containing all FANTASTIC features
    """
    return _compute_features_by_source(
        melody,
        "fantastic",
        corpus_stats=corpus_stats,
        phrase_gap=phrase_gap,
        max_ngram_order=max_ngram_order,
        fantastic_parity=fantastic_parity,
    )

def get_jsymbolic_features(melody: Melody) -> Dict:
    """Get all jSymbolic features for a melody.

    Parameters
    ----------
    melody : Melody
        The melody to extract features from

    Returns
    -------
    Dict
        Dictionary containing all jSymbolic features
    """
    return _compute_features_by_source(melody, "jsymbolic")

def get_must_features(melody: Melody) -> Dict:
    """Get all MUST features for a melody.

    Parameters
    ----------
    melody : Melody
        The melody to extract features from

    Returns
    -------
    Dict
        Dictionary containing all MUST features
    """
    return _compute_features_by_source(melody, "must")

def get_midi_toolbox_features(melody: Melody) -> Dict:
    """Get all MIDI Toolbox features for a melody.

    Parameters
    ----------
    melody : Melody
        The melody to extract features from

    Returns
    -------
    Dict
        Dictionary containing all MIDI Toolbox features
    """
    return _compute_features_by_source(melody, "midi_toolbox")

def get_idyom_features(melody: Melody) -> Dict:
    """Get all IDyOM features for a melody.

    Parameters
    ----------
    melody : Melody
        The melody to extract features from

    Returns
    -------
    Dict
        Dictionary containing all IDyOM features
    """
    return _compute_features_by_source(melody, "idyom")

def get_simile_features(melody: Melody) -> Dict:
    """Get all SIMILE features for a melody.

    Parameters
    ----------
    melody : Melody
        The melody to extract features from

    Returns
    -------
    Dict
        Dictionary containing all SIMILE features
    """
    return _compute_features_by_source(melody, "simile")

def get_novel_features(melody: Melody) -> Dict:
    """Get all novel/custom features for a melody.

    Parameters
    ----------
    melody : Melody
        The melody to extract features from

    Returns
    -------
    Dict
        Dictionary containing all novel features
    """
    return _compute_features_by_source(melody, "novel")

def _compute_features_by_source(
    melody: Melody,
    source: str,
    corpus_stats: Optional[dict] = None,
    phrase_gap: float = 1.5,
    max_ngram_order: int = DEFAULT_MAX_NGRAM_ORDER,
    fantastic_parity: bool = False,
) -> Dict:
    """Compute all features for a melody that are decorated with a specific source.

    Parameters
    ----------
    melody : Melody
        The melody to extract features from
    source : str
        The source label to filter by
    corpus_stats : Optional[dict], optional
        Corpus statistics for FANTASTIC features (default: None)
    phrase_gap : float, optional
        Gap threshold for phrase segmentation (default: 1.5)
    max_ngram_order : int, optional
        Maximum n-gram order for FANTASTIC features (default: 6)

    Returns
    -------
    Dict
        Dictionary containing all features from the specified source
    """
    import inspect

    # Fail before the per-feature exception handler can hide an incompatible corpus.
    if source == "fantastic" and corpus_stats is not None:
        validate_corpus_stats(
            corpus_stats,
            phrase_gap=phrase_gap,
            max_ngram_order=max_ngram_order,
            parity=fantastic_parity,
        )

    source_features = _get_features_by_source(source)
    computed_features = {}

    for name, func in source_features.items():
        try:
            result = _invoke_feature(
                func,
                melody,
                corpus_stats=corpus_stats,
                phrase_gap=phrase_gap,
                max_ngram_order=max_ngram_order,
                fantastic_parity=fantastic_parity,
            )

            if hasattr(result, '__dict__') and not isinstance(result, (str, int, float, list, dict)):
                computed_features.update(result.__dict__)
            else:
                computed_features[name] = result

        except Exception as e:
            logger = logging.getLogger("melody_features")
            logger.warning(f"Could not compute {name}: {e}")
            continue

    if source == "fantastic" and fantastic_parity:
        from melody_features.algorithms.fantastic import (
            apply_fantastic_summary,
            fantastic_melody_summary,
        )

        summary = fantastic_melody_summary(melody, phrase_gap=phrase_gap)
        apply_fantastic_summary(computed_features, summary)
        _apply_contour_summary(computed_features, summary)

    return computed_features


# Contour features are returned under the name of the function that computes
# them, as one value or a tuple; these are the summary names in tuple order.
_CONTOUR_SUMMARY_ENTRIES = {
    "get_huron_contour_features": "huron_contour",
    "get_polynomial_contour_features": "polynomial_contour_coefficients",
    "get_interpolation_contour_features": (
        "interpolation_contour_global_direction",
        "interpolation_contour_mean_gradient",
        "interpolation_contour_gradient_std",
        "interpolation_contour_direction_changes",
        "interpolation_contour_class_label",
    ),
    "get_step_contour_features": (
        "step_contour_global_variation",
        "step_contour_global_direction",
        "step_contour_local_variation",
    ),
}


def _apply_contour_summary(features: dict, summary: dict) -> None:
    """Put phrase-summary contour values into the function-named entries, in place."""
    for entry, names in _CONTOUR_SUMMARY_ENTRIES.items():
        if entry not in features:
            continue
        if isinstance(names, str):
            if names in summary:
                features[entry] = summary[names]
        elif all(name in summary for name in names):
            features[entry] = tuple(summary[name] for name in names)

def get_all_features(
    input: FeatureInput,
    config: Optional[Config] = None,
    log_level: int = logging.INFO,
    skip_idyom: bool = False,
    long_format: bool = False,
    join_metadata: bool = True,
    *,
    n_jobs: Optional[int] = None,
    nan_for_undefined: bool = False,
    one_row_per_input: bool = False,
    return_empty_dataframe: bool = False,
    scalars_only: bool = False,
    fantastic_parity: bool = False,
    partitura_parity: bool = False,
) -> Optional["pd.DataFrame"]:
    """Calculate a multitude of features from across the computational melody analysis field.
    This function returns a pandas DataFrame with a row for every melody in the supplied input.

    The input can be:
    - A directory path containing MIDI files
    - A list of MIDI file paths
    - A single MIDI file path
    - A list of :class:`~melody_features.core.representations.Melody` objects

    If a path to a corpus of MIDI files is provided in the Config,
    corpus statistics will be computed following FANTASTIC's n-gram document frequency
    model (Müllensiefen, 2009). If not, this will be skipped.
    This function will also run IDyOM (Pearce, 2005) on the input MIDI files.
    If a corpus of MIDI files is provided in the Config, IDyOM will be run with
    pretraining on the corpus. If not, it will be run without pretraining.

    Parameters
    ----------
    input : FeatureInput
        Path to input MIDI directory, list of MIDI file paths, single MIDI file
        path, or list of in-memory :class:`~melody_features.core.representations.Melody`
        objects
    config : Config
        Configuration object containing corpus path, IDyOM configurations (as a dict), and FANTASTIC configuration.
        If idyom.corpus or fantastic.corpus is set, those take precedence over config.corpus for their respective methods.
        If multiple IDyOM configs are provided, IDyOM will run for each config and features for each
        will be included with an identifier in the output.
    log_level : int
        Logging level (default: logging.INFO)
    skip_idyom : bool
        If True, skip IDyOM feature calculation (default: False)
    long_format : bool
        If True, return a tidy long-format DataFrame (one row per
        melody/feature combination, with `feature_name` and `value` columns)
        instead of the default wide format. See
        :func:`melody_features.to_long_format`, which can also be applied to
        an existing wide DataFrame (default: False)
    join_metadata : bool
        Only used when `long_format=True`. If True, join feature metadata
        (family, source, domain, type, description, notes, references) onto
        the long DataFrame by `feature_name`, so features can be filtered or
        grouped by source/family without a separate join step. See
        :func:`melody_features.get_feature_metadata` (default: True)
    n_jobs : int, optional
        Number of worker processes. None or -1 (the default) uses one per
        CPU core, -2 all cores but one, and so on. With 1, or with a single
        melody, no worker pool is started.
    nan_for_undefined : bool
        If True, a feature that has no value for a melody (it raised,
        returned nothing, or has no result for the melody, e.g.
        ``direction_of_melodic_motion`` of a one-note melody) is NaN. If False
        (the 1.3.4 behaviour, and the default until 2.0.0), a missing value
        is 0.0, a feature that raised is None, and a feature with no result
        gives its own sentinel value (-1, -1.0 for ``referent``,
        ``proportion_inscale``, the interval proportions and
        ``melodic_embellishment``; 5.0 for ``compltrans`` and the
        ``complebm`` features) (default: False)
    one_row_per_input : bool
        If True, the output has one row per input, in the caller's order for
        a list (a directory is naturally sorted), with a `status` column:
        ``"ok"``, ``"skipped_polyphonic"``, ``"skipped_not_midi"``,
        ``"load_failed"`` or ``"extraction_failed"``. Rows that are not
        ``"ok"`` have NaN features. `melody_num` is then the input's
        position. If False (the 1.3.4 behaviour, and the default until
        2.0.0), a list of paths is naturally sorted and inputs that are
        skipped or fail have no row (default: False)
    return_empty_dataframe : bool
        If True, return an empty DataFrame when no melody can be analysed.
        If False (the 1.3.4 behaviour, and the default until 2.0.0), return
        None when no input loads (default: False)
    scalars_only : bool
        If True, leave out columns holding dicts, lists or arrays (such as
        histograms), keeping numbers and strings, so the table can be saved
        to CSV and read back unchanged (default: False)
    fantastic_parity : bool
        If True, FANTASTIC features reproduce the FANTASTIC 1.0 R code,
        bugs included, for comparison with published FANTASTIC results:
        phrases of 3 to 23 notes only, sounding durations for m-types,
        summary features averaged over phrases, and the R formulas for the
        m-type statistics. Several values then do not mean what their names
        say: ``modal_interval`` and ``modal_duration`` are positions in a
        sorted table, not an interval or a duration; the duration-transition
        features misclassify some ratios; key correlations weight notes by
        pitch number; Simpson's D, Yule's K and Honoré's H use the R code's
        formulas. See "Reproducing the FANTASTIC R code" in the usage guide
        for the full list. Corpus statistics are cached separately for this
        setting. If False (the default), FANTASTIC features follow the
        published definitions and none of this applies (default: False)
    partitura_parity : bool
        If True, tensile strain (``mean_tensile_strain``,
        ``std_tensile_strain`` and ``tonal_tension``) reproduces Partitura
        1.6.0, which builds a minor key's centre on the tonic of its relative
        major. If False (the default), the centre is on the minor key's own
        tonic (#53). Major keys are unaffected (default: False)

    Returns
    -------
    pd.DataFrame or None
        A pandas DataFrame with a row for every melody in the input, containing all extracted features.
        You can save this to CSV using df.to_csv('filename.csv') if needed.
        If `long_format=True`, one row per melody/feature combination instead.
        Returns ``None`` if no valid melodies are loaded (an empty DataFrame
        with `return_empty_dataframe=True`). If melodies load but no features
        are extracted, an empty DataFrame is returned.

    Notes
    -----
    Every melody is given a `melody_num` when the input is read. Features,
    IDyOM scores and output rows are joined by that number, so a score cannot
    be attached to the wrong melody when inputs are reordered or skipped.

    """
    suppress_common_melody_warnings()

    # Set up logger
    logger = _setup_logger(log_level)

    # Clean up any existing IDyOM temporary output directory
    _cleanup_idyom_temp_output()

    config = _setup_default_config(config)
    _validate_config(config)
    # Check n_jobs before loading and IDyOM, which can take minutes.
    _resolve_n_jobs(n_jobs, 1)

    logger.info("Starting feature extraction job...")

    # Log configuration parameters
    logger.info("Configuration Parameters:")
    logger.info(f"  Key Estimation Strategy: {config.key_estimation}")
    logger.info(f"  Key Finding Algorithm: {config.key_finding_algorithm}")
    logger.info(f"  Corpus Path: {config.corpus if config.corpus else 'None (corpus features disabled)'}")

    logger.info(f"  IDyOM Configurations: {len(config.idyom)} config(s)")
    for idyom_name, idyom_cfg in config.idyom.items():
        logger.info(f"    [{idyom_name}]:")
        logger.info(f"      Models: {idyom_cfg.models}")
        logger.info(f"      Corpus: {idyom_cfg.corpus if idyom_cfg.corpus else 'Using Corpus Path from Config'}")
        logger.info(f"      Target Viewpoints: {idyom_cfg.target_viewpoints}")
        logger.info(f"      Source Viewpoints: {idyom_cfg.source_viewpoints}")
        logger.info(f"      PPM Order: {idyom_cfg.ppm_order}")

    logger.info(f"  FANTASTIC Configuration:")
    logger.info(f"    Max N-gram Order: {config.fantastic.max_ngram_order}")
    logger.info(f"    Corpus: {config.fantastic.corpus if config.fantastic.corpus else 'Using Corpus Path from Config'}")

    # Keep internal corpus-stat caches out of the caller's working tree.
    corpus_cache_dir = Path(tempfile.gettempdir()) / "melody_features" / "corpus_stats"
    corpus_cache_dir.mkdir(parents=True, exist_ok=True)
    temp_output_file = str(corpus_cache_dir / "temp_corpus_stats.csv")
    corpus_stats = _setup_corpus_statistics(
        config, temp_output_file, parity=fantastic_parity
    )

    records = _load_all_records(input, keep_input_order=one_row_per_input)
    melody_data_list = [r.data for r in records if r.status == STATUS_OK]

    if not melody_data_list and not (one_row_per_input and records):
        logger.warning("No valid monophonic melodies found to process.")
        if return_empty_dataframe:
            return pd.DataFrame()
        _warn_future_default(
            "get_all_features returns None when no melody can be analysed",
            "return an empty DataFrame",
            "return_empty_dataframe=True",
        )
        return None

    if skip_idyom or not melody_data_list:
        logger.info("Skipping IDyOM analysis...")
        idyom_results_dict = {}
    else:
        # Add retry logic for IDyOM to handle database locking issues
        max_retries = 3
        retry_delay = 2

        for attempt in range(max_retries):
            try:
                idyom_results_dict = _run_idyom_analysis(input, config, melody_data_list)
                break
            except Exception as e:
                if "database is locked" in str(e).lower() or "sqlite" in str(e).lower():
                    if attempt < max_retries - 1:
                        logger.warning(f"IDyOM database locked (attempt {attempt + 1}/{max_retries}). Retrying in {retry_delay} seconds...")
                        time.sleep(retry_delay)
                        retry_delay *= 2
                    else:
                        logger.error(f"IDyOM failed after {max_retries} attempts due to database locking. Skipping IDyOM analysis.")
                        idyom_results_dict = {}
                else:
                    raise

    start_time = time.time()

    results, errors = _process_melodies(
        [
            (m["melody_num"], _melody_args(
                m, corpus_stats, config, fantastic_parity, nan_for_undefined,
                partitura_parity,
            ))
            for m in melody_data_list
        ],
        n_jobs=n_jobs,
    )

    _warn_future_rows(input, records, one_row_per_input, n_failed=len(errors))

    timing_stats = _init_timing_stats()
    for _, _, timings in results.values():
        for category, duration in timings.items():
            timing_stats[category].append(duration)

    if not results and not one_row_per_input:
        logger.warning("No features were successfully extracted from any melodies")
        return pd.DataFrame()

    headers = _build_headers(
        (results[num][1] for num in sorted(results)), idyom_results_dict
    )
    fill = float("nan") if nan_for_undefined else 0.0
    nan = float("nan")
    rows = []
    statuses = []
    n_undefined = 0
    for record in records:
        if record.melody_num is None:
            continue
        status = record.status
        if record.melody_num in results:
            _, melody_features, _ = results[record.melody_num]
            row = _build_feature_row(
                record.melody_num, record.melody_id, melody_features, headers,
                idyom_results_dict, fill=_MISSING,
            )
            for i, value in enumerate(row[2:], 2):
                if value is _MISSING:
                    n_undefined += 1
                    row[i] = fill
                elif value is None:
                    n_undefined += 1
                    if nan_for_undefined:
                        row[i] = nan
                elif is_undefined(value):
                    # A feature's own sentinel for "no result" (-1, -1.0, 5.0).
                    n_undefined += 1
                    row[i] = nan if nan_for_undefined else value.plain()
        elif one_row_per_input:
            if status == STATUS_OK:
                status = STATUS_EXTRACTION_FAILED
            row = [record.melody_num, record.melody_id] + [nan] * (len(headers) - 2)
        else:
            continue
        rows.append(row)
        statuses.append(status)

    if n_undefined and not nan_for_undefined:
        _warn_future_default(
            f"{n_undefined} feature values are undefined for their melody and are "
            "reported as 0.0, None or a sentinel value such as -1",
            "report them as NaN",
            "nan_for_undefined=True",
        )

    df = pd.DataFrame(rows, columns=headers)
    if one_row_per_input:
        df.insert(2, "status", statuses)

    # Rename columns to use display names
    df = rename_feature_columns(df)

    if scalars_only:
        df = df[[col for col in df.columns if not _has_container_values(df[col])]]

    # Log timing statistics
    end_time = time.time()
    log_timing_statistics(logger, timing_stats, end_time - start_time)

    logger.info(f"Successfully extracted features for {len(results)} melodies")

    if long_format:
        from .reshape import to_long_format

        df = to_long_format(df, join_metadata=join_metadata)

    return df


_MISSING = object()


def _has_container_values(column: "pd.Series") -> bool:
    """Whether any cell in `column` holds a dict, list, tuple, set or array."""
    return any(isinstance(v, (dict, list, tuple, set, np.ndarray)) for v in column)


def _warn_future_default(
    behaviour: str, new_behaviour: str, option: str, stacklevel: int = 3
) -> None:
    """Warn that a 1.3.4 default that affected this result changes in 2.0.0."""
    warnings.warn(
        f"{behaviour}. In melody-features 2.0.0 the default will {new_behaviour}; "
        f"pass {option} to opt in now.",
        FutureWarning,
        stacklevel=stacklevel,
    )


def _warn_future_rows(input, records, one_row_per_input: bool, n_failed: int = 0) -> None:
    """Warn when the 1.3.4 row rules dropped or reordered inputs."""
    if one_row_per_input:
        return
    skipped = sum(1 for r in records if r.melody_num is None) + n_failed
    reordered = isinstance(input, list) and [r.melody_id for r in records] != [
        str(p) for p in input
    ] and not _is_melody_list_input(input)
    if skipped or reordered:
        what = []
        if skipped:
            what.append(f"{skipped} inputs were skipped and have no row")
        if reordered:
            what.append("the list of paths was sorted, so rows are not in the order given")
        _warn_future_default(
            "; ".join(what).capitalize(),
            "give one row per input, in the order given, with a status column",
            "one_row_per_input=True",
            stacklevel=4,
        )


def _is_melody_list_input(input) -> bool:
    return isinstance(input, list) and bool(input) and all(isinstance(m, Melody) for m in input)
