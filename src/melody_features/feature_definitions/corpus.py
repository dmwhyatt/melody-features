"""Corpus-dependent FANTASTIC feature definitions."""

import hashlib
import logging
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import scipy

from ..corpus import (
    CORPUS_STATS_FORMAT_VERSION,
    corpus_fingerprint,
    load_corpus_stats,
    make_corpus_stats,
    validate_corpus_stats,
)
from ..feature_decorators import both, corpus, fantastic
from ..melody_tokenizer import FantasticTokenizer, FANTASTIC_TOKENIZER_VERSION
from ..ngram_counter import NGramCounter, lexical_statistics
from ..core.representations import Melody


__all__ = [
    "get_ngram_document_frequency",
    "InverseEntropyWeighting",
    "tfdf_spearman",
    "tfdf_kendall",
    "mean_log_tfdf",
    "norm_log_dist",
    "max_log_df",
    "min_log_df",
    "mean_log_df",
    "mean_global_local_weight",
    "std_global_local_weight",
    "mean_global_weight",
    "std_global_weight",
    "df_mean_entropy",
    "df_mean_productivity",
    "df_simpsons_d",
    "df_yules_k",
    "df_sichels_s",
    "df_honores_h",
    "tfidf_mean_entropy",
    "tfidf_yules_k",
    "tfidf_simpsons_d",
    "get_corpus_features",
    "_fantastic_melody_tokens",
    "_fantastic_melody_tf_df",
    "_fantastic_log_normalized_tf_df",
    "_fantastic_melody_ngram_counts",
    "_fantastic_min_tie_ranks",
    "_compute_corpus_feature_bundle",
    "_setup_corpus_statistics",
]


@fantastic
def get_ngram_document_frequency(ngram: tuple, corpus_stats: dict) -> int:
    """Retrieve the document frequency for a given n-gram from the corpus statistics.

    Parameters
    ----------
    ngram : tuple
        The n-gram to look up
    corpus_stats : dict
        Dictionary containing corpus statistics

    Returns
    -------
    int
        Document frequency count for the n-gram
    """
    validate_corpus_stats(corpus_stats)
    # Get document frequencies dictionary once
    doc_freqs = corpus_stats.get("document_frequencies", {})

    # Convert ngram to string only once
    ngram_str = str(ngram)

    # Look up the count directly
    return doc_freqs.get(ngram_str, {}).get("count", 0)

@fantastic
@both
@corpus
class InverseEntropyWeighting:
    """Calculate local weights for n-grams using an inverse-entropy measure.

    Inverse-entropy weighting is implemented following the specification in
    FANTASTIC and the Handbook of Latent Semantic Analysis (Landauer et al., 2007).
    It provides several quantifiers of the importance of an n-gram (here: m-type)
    based on its relative frequency in a given passage (here: melody)
    and its relative frequency in that passage as compared to the reference corpus.

    This class contains functions to compute the local weight of an m-type,
    the global weight of an m-type, and the combined weight of an m-type.
    """
    def __init__(self, ngram_counts: dict, corpus_stats: dict):
        validate_corpus_stats(corpus_stats)
        self.ngram_counts = ngram_counts
        self.corpus_stats = corpus_stats

    @property
    def local_weights(self) -> list[float]:
        """Calculate local weights for n-grams using an inverse-entropy measure.
        The local weight of an m-type is defined as
        `loc.w(τ) = log2(f(τ) + 1)` where `f(τ)` is the frequency of a
        given m-type in the melody. As such, the local weight can take any real value
        greater than zero. High values mean that the m-type provides a lot of information
        about the melody, while low values mean that the m-type provides little information.

        Parameters
        ----------
        ngram_counts : dict
            Dictionary containing n-gram counts

        Returns
        -------
        list[float]
            List of local weights, x >= 0 for all x in list
        """
        if not self.ngram_counts:
            return []

        local_weights = []
        for tf in self.ngram_counts.values():
            local_weight = np.log2(tf + 1)
            local_weights.append(local_weight)

        return local_weights

    @property
    def global_weights(self) -> list[float]:
        """Calculate global weights for n-grams using an inverse-entropy measure.

        For an m-type ``τ`` that occurs in corpus documents ``d``, let
        ``p_d(τ) = tf_d(τ) / gf(τ)``, its frequency in document ``d`` divided by
        its total frequency in the corpus. Then
        ``glob.w(τ) = 1 + Σ_d p_d(τ) · log2(p_d(τ)) / log2(|C|)``, where ``|C|``
        is the number of documents in the corpus (Quesada, 2007; FANTASTIC
        ``compute.glob.weights``). The weight is a property of the corpus: it
        does not depend on the melody's own frequency of the m-type.

        Global weights lie in [0, 1]. A term spread evenly over all documents
        gets 0 (uninformative) and a term concentrated in one document gets 1.
        An m-type that is not in the corpus gets 1, as in FANTASTIC. With a
        one-document corpus the weight is undefined (NaN).

        Returns
        -------
        list[float]
            One global weight per m-type, in the order of ``ngram_counts``
        """
        if not self.ngram_counts or not self.corpus_stats:
            return []

        doc_freqs = self.corpus_stats.get("document_frequencies", {})
        n_docs = self.corpus_stats.get("corpus_size", 0)
        log_docs = np.log2(n_docs) if n_docs > 0 else 0.0

        global_weights = []
        for ngram in self.ngram_counts:
            entry = doc_freqs.get(str(ngram))
            if not entry or entry.get("count", 0) <= 0:
                global_weights.append(1.0)
                continue
            total = float(entry["total"])
            # Σ p log2 p with p = tf / total, from Σ tf log2 tf.
            plogp = entry["tf_log_tf"] / total - np.log2(total)
            if log_docs == 0:
                global_weights.append(float("nan"))
            else:
                global_weights.append(float(1 + plogp / log_docs))

        return global_weights

    @property
    def combined_weights(self) -> list[float]:
        """Calculate combined local-global weights for n-grams.
        The combined weight of an m-type is the product of the local and global weights.
        It summarises the relationship between distinctiveness of an m-type compared to the corpus
        and its frequency in the melody. A high combined weight indicates that the m-type is both
        distinctive and frequent in the melody, while a low combined weight indicates that the m-type
        is either not distinctive or not frequent in the melody.

        Parameters
        ----------
        ngram_counts : dict
            Dictionary containing n-gram counts
        corpus_stats : dict
            Dictionary containing corpus statistics

        Returns
        -------
        list[float]
            List of combined weights, x >= 0 for all x in list
        """
        if not self.ngram_counts or not self.corpus_stats:
            return []

        if len(self.local_weights) != len(self.global_weights):
            return []

        return [l * g for l, g in zip(self.local_weights, self.global_weights)]

def _fantastic_melody_tokens(melody: Melody, phrase_gap: float) -> list:
    """Return the melody's m-type tokens as one list per phrase.

    Pass the result to :func:`_fantastic_melody_ngram_counts` or
    :func:`_fantastic_melody_tf_df`, which count n-grams within each phrase.
    """
    tokenizer = FantasticTokenizer()
    return [list(phrase) for phrase in tokenizer.tokenize_phrases(melody, phrase_gap)]

def _fantastic_melody_tf_df(
    melody_tokens: list,
    doc_freqs: dict,
    max_ngram_order: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Melody TF and corpus DF for m-types with df > 0 (FANTASTIC `TFDF.tab` rows)."""
    counts = _fantastic_melody_ngram_counts(melody_tokens, max_ngram_order)
    return _fantastic_counts_tf_df(counts, doc_freqs)


def _fantastic_counts_tf_df(counts: dict, doc_freqs: dict) -> tuple[np.ndarray, np.ndarray]:
    """Match already-counted within-phrase m-types to reference document counts."""
    tf_values: list[float] = []
    df_values: list[float] = []
    for ngram, tf in counts.items():
        df = doc_freqs.get(str(ngram), {}).get("count", 0)
        if df > 0:
            tf_values.append(float(tf))
            df_values.append(float(df))

    return np.array(tf_values, dtype=float), np.array(df_values, dtype=float)

def _fantastic_log_normalized_tf_df(
    tf: np.ndarray, df: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """log2-normalized TF and DF vectors as in FANTASTIC `M-Type_Corpus_Features.R`."""
    log_tf = np.log2(tf)
    log_df = np.log2(df)
    # log_tf/log_df sum to 0 when every m-type has tf/df == 1 (log2(1) == 0);
    # the resulting 0/0 -> nan is an expected, already-handled degenerate case.
    with np.errstate(invalid="ignore"):
        return log_tf / log_tf.sum(), log_df / log_df.sum()

def _fantastic_melody_ngram_counts(
    melody_tokens: list,
    max_ngram_order: int,
) -> dict[tuple, int]:
    """Collapsed melody m-type counts for orders 1 through `max_ngram_order` (inclusive).

    `melody_tokens` is a list of phrases (each a list of tokens), as
    :func:`_fantastic_melody_tokens` returns; n-grams never cross a phrase
    boundary. A flat list of tokens is counted as a single phrase.
    """
    if melody_tokens and all(isinstance(phrase, list) for phrase in melody_tokens):
        phrases = melody_tokens
    else:
        phrases = [list(melody_tokens)]
    counter = NGramCounter()
    counter.count_sequences(phrases, max_order=max_ngram_order)
    return counter.get_counts()

def _fantastic_min_tie_ranks(values: np.ndarray) -> np.ndarray:
    """Return 1-based ranks with FANTASTIC-compatible minimum tie policy."""
    if values.size == 0:
        return np.array([], dtype=float)
    order = np.argsort(values, kind="mergesort")
    sorted_vals = values[order]
    ranks = np.empty(values.size, dtype=float)
    i = 0
    while i < values.size:
        j = i
        while j < values.size and sorted_vals[j] == sorted_vals[i]:
            j += 1
        min_rank = float(i + 1)
        ranks[order[i:j]] = min_rank
        i = j
    return ranks

CORPUS_FEATURE_NAMES = (
    "tfdf_spearman",
    "tfdf_kendall",
    "mean_log_tfdf",
    "norm_log_dist",
    "max_log_df",
    "min_log_df",
    "mean_log_df",
    "mean_global_local_weight",
    "std_global_local_weight",
    "mean_global_weight",
    "std_global_weight",
    "df_mean_entropy",
    "df_mean_productivity",
    "df_simpsons_d",
    "df_yules_k",
    "df_sichels_s",
    "df_honores_h",
    "tfidf_mean_entropy",
    "tfidf_yules_k",
    "tfidf_simpsons_d",
)


def _compute_corpus_feature_bundle(
    melody: Melody,
    corpus_stats: dict,
    phrase_gap: float,
    max_ngram_order: int,
    fantastic_parity: bool = False,
    nan_for_undefined: bool = False,
) -> Dict[str, float]:
    """Compute all corpus features from one shared TF/DF + weighting pipeline.

    Follows FANTASTIC's ``compute.stat.ngram.feat.from.melody``: the TF/DF
    features use the melody's m-types that occur in the corpus; the weights
    use all of them. A feature with no value for the melody (no m-type in the
    corpus, fewer than two to correlate, a single weight to take the standard
    deviation of) is 0.0, or NaN with ``nan_for_undefined=True`` (#39).
    """
    validate_corpus_stats(
        corpus_stats,
        phrase_gap=phrase_gap,
        max_ngram_order=max_ngram_order,
        parity=fantastic_parity,
    )
    doc_freqs = corpus_stats.get("document_frequencies", {})
    n_docs = corpus_stats.get("corpus_size", 0)
    counter = NGramCounter()
    counter.count_sequences(
        FantasticTokenizer(parity=fantastic_parity).tokenize_phrases(melody, phrase_gap),
        max_order=max_ngram_order,
    )
    all_ngram_counts = counter.get_counts()
    matched = {
        ngram: (float(tf), float(doc_freqs[str(ngram)]["count"]))
        for ngram, tf in all_ngram_counts.items()
        if doc_freqs.get(str(ngram), {}).get("count", 0) > 0
    }
    tf = np.array([v[0] for v in matched.values()], dtype=float)
    df = np.array([v[1] for v in matched.values()], dtype=float)

    undefined = float("nan") if nan_for_undefined else 0.0
    features: dict[str, float] = {name: undefined for name in CORPUS_FEATURE_NAMES}

    if tf.size >= 2 and np.var(tf) > 0 and np.var(df) > 0:
        # FANTASTIC ranks with ties.method="min" before correlating.
        tf_ranks = _fantastic_min_tie_ranks(tf)
        df_ranks = _fantastic_min_tie_ranks(df)
        spearman = scipy.stats.spearmanr(tf_ranks, df_ranks)[0]
        kendall = scipy.stats.kendalltau(tf_ranks, df_ranks)[0]
        if not np.isnan(spearman):
            features["tfdf_spearman"] = float(spearman)
        if not np.isnan(kendall):
            features["tfdf_kendall"] = float(kendall)

    if tf.size > 0:
        norm_tf, norm_df = _fantastic_log_normalized_tf_df(tf, df)
        features["mean_log_tfdf"] = float(np.mean(norm_tf * norm_df))
        features["norm_log_dist"] = float(np.sum(np.abs(norm_tf - norm_df)) / tf.size)
        features["max_log_df"] = float(np.log2(df.max()))
        features["min_log_df"] = float(np.log2(df.min()))
        features["mean_log_df"] = float(np.mean(np.log2(df)))

        # The m-type statistics of the DF table and of the TF-IDF table, with
        # FANTASTIC's IDF = |C| / DF (not a logarithm), rounded.
        df_table = {ngram: v[1] for ngram, v in matched.items()}
        tfidf_table = {
            ngram: float(np.round(n_docs / v[1])) * v[0] for ngram, v in matched.items()
        }
        df_stats = lexical_statistics(df_table, parity=fantastic_parity)
        tfidf_stats = lexical_statistics(tfidf_table, parity=fantastic_parity)
        for name in ("mean_entropy", "mean_productivity", "simpsons_d",
                     "yules_k", "sichels_s", "honores_h"):
            features[f"df_{name}"] = df_stats[name]
        for name in ("mean_entropy", "yules_k", "simpsons_d"):
            features[f"tfidf_{name}"] = tfidf_stats[name]

    if all_ngram_counts:
        weights = InverseEntropyWeighting(all_ngram_counts, corpus_stats)
        combined = weights.combined_weights
        global_weights = weights.global_weights
        features["mean_global_local_weight"] = float(np.mean(combined))
        features["mean_global_weight"] = float(np.mean(global_weights))
        if len(combined) > 1:
            features["std_global_local_weight"] = float(np.std(combined, ddof=1))
            features["std_global_weight"] = float(np.std(global_weights, ddof=1))

    return features

@fantastic
@corpus
@both
def tfdf_spearman(
    melody: Melody,
    corpus_stats: dict,
    phrase_gap: float,
    max_ngram_order: int,
    fantastic_parity: bool = False,
) -> float:
    """Spearman rank correlation between TF and DF over m-types. Positive values mean
    higher within-melody usage tends to coincide with higher corpus-wide prevalence across m-types;
    negative values mean the opposite; near zero means little monotonic rank association.

    Notes
    -----
    Ties are ranked with the minimum-rank policy (`ties.method="min"`),
    then Spearman correlation is computed over those ranks.

    Parameters
    ----------
    melody : Melody
        The melody to analyze
    corpus_stats : dict
        Dictionary containing corpus statistics
    phrase_gap : float
        Gap threshold for phrase segmentation
    max_ngram_order : int
        Maximum n-gram order to consider

    Returns
    -------
    float
        Spearman correlation coefficient between TF and DF
    """
    return _compute_corpus_feature_bundle(
        melody, corpus_stats, phrase_gap, max_ngram_order, fantastic_parity
    )["tfdf_spearman"]

@fantastic
@corpus
@both
def tfdf_kendall(
    melody: Melody,
    corpus_stats: dict,
    phrase_gap: float,
    max_ngram_order: int,
    fantastic_parity: bool = False,
) -> float:
    """Kendall's tau rank correlation between melody TF and corpus DF for each m-type.

    Similar to `tfdf_spearman`, but ordinal association is measured
    with Kendall's tau instead of Spearman's rho. Positive values mean
    higher within-melody usage tends to coincide with higher corpus-wide prevalence across m-types;
    negative values mean the opposite; near zero means little monotonic rank association.

    Parameters
    ----------
    melody : Melody
        The melody to analyze
    corpus_stats : dict
        Dictionary containing corpus statistics
    phrase_gap : float
        Gap threshold for phrase segmentation
    max_ngram_order : int
        Maximum n-gram order to consider

    Returns
    -------
    float
        Kendall's tau correlation coefficient between TF and DF

    Notes
    -----
    Ties are first converted to minimum ranks, then Kendall's
    tau is computed over the resulting rank vectors.
    """
    return _compute_corpus_feature_bundle(
        melody, corpus_stats, phrase_gap, max_ngram_order, fantastic_parity
    )["tfdf_kendall"]

@fantastic
@corpus
@both
def mean_log_tfdf(
    melody: Melody,
    corpus_stats: dict,
    phrase_gap: float,
    max_ngram_order: int,
    fantastic_parity: bool = False,
) -> float:
    """Mean of log2-normalized TF × DF products over m-types.

    Higher values mean stronger alignment between within-melody usage and corpus
    document-frequency on the same m-types.

    Parameters
    ----------
    melody : Melody
        The melody to analyze
    corpus_stats : dict
        Dictionary containing corpus statistics
    phrase_gap : float
        Gap threshold for phrase segmentation
    max_ngram_order : int
        Maximum n-gram order to consider

    Returns
    -------
    float
        Mean log2 TF-DF score
    """
    return _compute_corpus_feature_bundle(
        melody, corpus_stats, phrase_gap, max_ngram_order, fantastic_parity
    )["mean_log_tfdf"]

@fantastic
@corpus
@both
def norm_log_dist(
    melody: Melody,
    corpus_stats: dict,
    phrase_gap: float,
    max_ngram_order: int,
    fantastic_parity: bool = False,
) -> float:
    """Mean absolute difference between log2-normalized TF and DF.

    Larger values mean the melody emphasizes different m-types than corpus prevalence;
    smaller values mean closer distributional match.

    Parameters
    ----------
    melody : Melody
        The melody to analyze
    corpus_stats : dict
        Dictionary containing corpus statistics
    phrase_gap : float
        Gap threshold for phrase segmentation
    max_ngram_order : int
        Maximum n-gram order to consider

    Returns
    -------
    float
        Mean absolute deviation between log2-normalized TF and DF vectors
    """
    return _compute_corpus_feature_bundle(
        melody, corpus_stats, phrase_gap, max_ngram_order, fantastic_parity
    )["norm_log_dist"]

@fantastic
@corpus
@both
def max_log_df(
    melody: Melody,
    corpus_stats: dict,
    phrase_gap: float,
    max_ngram_order: int,
    fantastic_parity: bool = False,
) -> float:
    """log2 of the largest corpus document frequency among melody m-types. Highlights how
    frequent the most common pattern in the melody is relative to the corpus. Large values indicate that the melody
    contains at least one pattern that is very frequent in the corpus.

    Parameters
    ----------
    melody : Melody
        The melody to analyze
    corpus_stats : dict
        Dictionary containing corpus statistics
    phrase_gap : float
        Gap threshold for phrase segmentation
    max_ngram_order : int
        Maximum n-gram order to consider

    Returns
    -------
    float
        Maximum log2 document frequency
    """
    return _compute_corpus_feature_bundle(
        melody, corpus_stats, phrase_gap, max_ngram_order, fantastic_parity
    )["max_log_df"]

@fantastic
@corpus
@both
def min_log_df(
    melody: Melody,
    corpus_stats: dict,
    phrase_gap: float,
    max_ngram_order: int,
    fantastic_parity: bool = False,
) -> float:
    """log2 of the smallest corpus DF among melody m-types. Highlights how
    frequent the least common pattern in the melody is relative to the corpus. Small values indicate that the melody
    contains at least one pattern that is very rare in the corpus.

    Parameters
    ----------
    melody : Melody
        The melody to analyze
    corpus_stats : dict
        Dictionary containing corpus statistics
    phrase_gap : float
        Gap threshold for phrase segmentation
    max_ngram_order : int
        Maximum n-gram order to consider

    Returns
    -------
    float
        Minimum log2 document frequency
    """
    return _compute_corpus_feature_bundle(
        melody, corpus_stats, phrase_gap, max_ngram_order, fantastic_parity
    )["min_log_df"]

@fantastic
@corpus
@both
def mean_log_df(
    melody: Melody,
    corpus_stats: dict,
    phrase_gap: float,
    max_ngram_order: int,
    fantastic_parity: bool = False,
) -> float:
    """Mean log2 corpus DF over melody m-types.
    Highlights how frequent the average pattern in the melody is relative to the corpus.
    Large values indicate that the melody contains patterns that are relatively frequent in the corpus.
    Small values indicate that the melody contains patterns that are relatively rare in the corpus.

    Parameters
    ----------
    melody : Melody
        The melody to analyze
    corpus_stats : dict
        Dictionary containing corpus statistics
    phrase_gap : float
        Gap threshold for phrase segmentation
    max_ngram_order : int
        Maximum n-gram order to consider

    Returns
    -------
    float
        Mean log2 document frequency
    """
    return _compute_corpus_feature_bundle(
        melody, corpus_stats, phrase_gap, max_ngram_order, fantastic_parity
    )["mean_log_df"]

@fantastic
@corpus
@both
def mean_global_local_weight(
    melody: Melody,
    corpus_stats: dict,
    phrase_gap: float,
    max_ngram_order: int,
    fantastic_parity: bool = False,
) -> float:
    """Mean combined local-global weights for n-grams.
    The combined weight of an m-type is the product of local and global weights.
    In this implementation, unseen m-types (DF=0) receive a neutral global weight of 1.0.
    Higher values therefore indicate either high local frequency, higher global weight,
    or both. This relates to the percept of distinctiveness.

    Parameters
    ----------
    melody : Melody
        The melody to analyze
    corpus_stats : dict
        Dictionary containing corpus statistics
    phrase_gap : float
        Gap threshold for phrase segmentation
    max_ngram_order : int
        Maximum n-gram order to consider

    Returns
    -------
    float
        Mean global-local weight
    """
    return _compute_corpus_feature_bundle(
        melody, corpus_stats, phrase_gap, max_ngram_order, fantastic_parity
    )["mean_global_local_weight"]

@fantastic
@corpus
@both
def std_global_local_weight(
    melody: Melody,
    corpus_stats: dict,
    phrase_gap: float,
    max_ngram_order: int,
    fantastic_parity: bool = False,
) -> float:
    """Sample standard deviation of combined local-global weights for n-grams.

    Parameters
    ----------
    melody : Melody
        The melody to analyze
    corpus_stats : dict
        Dictionary containing corpus statistics
    phrase_gap : float
        Gap threshold for phrase segmentation
    max_ngram_order : int
        Maximum n-gram order to consider

    Returns
    -------
    float
        Standard deviation of global-local weight
    """
    return _compute_corpus_feature_bundle(
        melody, corpus_stats, phrase_gap, max_ngram_order, fantastic_parity
    )["std_global_local_weight"]

@fantastic
@corpus
@both
def mean_global_weight(
    melody: Melody,
    corpus_stats: dict,
    phrase_gap: float,
    max_ngram_order: int,
    fantastic_parity: bool = False,
) -> float:
    """Mean global weight across m-types.

    Higher values mean the m-types are less globally informative (more expected);
    lower values mean they are more globally informative (more distinctive).

    Parameters
    ----------
    melody : Melody
        The melody to analyze
    corpus_stats : dict
        Dictionary containing corpus statistics
    phrase_gap : float
        Gap threshold for phrase segmentation
    max_ngram_order : int
        Maximum n-gram order to consider

    Returns
    -------
    float
        Mean global weight
    """
    return _compute_corpus_feature_bundle(
        melody, corpus_stats, phrase_gap, max_ngram_order, fantastic_parity
    )["mean_global_weight"]

@fantastic
@corpus
@both
def std_global_weight(
    melody: Melody,
    corpus_stats: dict,
    phrase_gap: float,
    max_ngram_order: int,
    fantastic_parity: bool = False,
) -> float:
    """Sample standard deviation of global weights for m-types.

    Parameters
    ----------
    melody : Melody
        The melody to analyze
    corpus_stats : dict
        Dictionary containing corpus statistics
    phrase_gap : float
        Gap threshold for phrase segmentation
    max_ngram_order : int
        Maximum n-gram order to consider

    Returns
    -------
    float
        Standard deviation of global weight
    """
    return _compute_corpus_feature_bundle(
        melody, corpus_stats, phrase_gap, max_ngram_order, fantastic_parity
    )["std_global_weight"]

@fantastic
@corpus
@both
def df_mean_entropy(
    melody: Melody,
    corpus_stats: dict,
    phrase_gap: float,
    max_ngram_order: int,
    fantastic_parity: bool = False,
) -> float:
    """Mean normalised entropy of the corpus document frequencies of the melody's m-types.

    The m-type statistics of :func:`~melody_features.ngram_counter.lexical_statistics`, applied to the
    table of corpus document frequencies (DF) of the melody's m-types that occur in the corpus
    (FANTASTIC ``mtcf.mean.entropy``).

    Parameters
    ----------
    melody : Melody
        The melody to analyze
    corpus_stats : dict
        Dictionary containing corpus statistics
    phrase_gap : float
        Gap threshold for phrase segmentation
    max_ngram_order : int
        Maximum n-gram order to consider

    Returns
    -------
    float
        The statistic; 0.0 when no m-type of the melody occurs in the corpus
    """
    return _compute_corpus_feature_bundle(
        melody, corpus_stats, phrase_gap, max_ngram_order, fantastic_parity
    )["df_mean_entropy"]

@fantastic
@corpus
@both
def df_mean_productivity(
    melody: Melody,
    corpus_stats: dict,
    phrase_gap: float,
    max_ngram_order: int,
    fantastic_parity: bool = False,
) -> float:
    """Mean productivity of the corpus document frequencies of the melody's m-types.

    Over the DF table of the melody's m-types that occur in the corpus: per n-gram order, the number of
    m-types with DF 1 divided by the sum of the DFs, averaged over orders (FANTASTIC ``mtcf.mean.productivity``).

    Parameters
    ----------
    melody : Melody
        The melody to analyze
    corpus_stats : dict
        Dictionary containing corpus statistics
    phrase_gap : float
        Gap threshold for phrase segmentation
    max_ngram_order : int
        Maximum n-gram order to consider

    Returns
    -------
    float
        The statistic; 0.0 when no m-type of the melody occurs in the corpus
    """
    return _compute_corpus_feature_bundle(
        melody, corpus_stats, phrase_gap, max_ngram_order, fantastic_parity
    )["df_mean_productivity"]

@fantastic
@corpus
@both
def df_simpsons_d(
    melody: Melody,
    corpus_stats: dict,
    phrase_gap: float,
    max_ngram_order: int,
    fantastic_parity: bool = False,
) -> float:
    """Simpson's D of the corpus document frequencies of the melody's m-types.

    Simpson's D computed over the DF table of the melody's m-types that occur in the corpus, per n-gram
    order and averaged (FANTASTIC ``mtcf.mean.Simpsons.D``).

    Parameters
    ----------
    melody : Melody
        The melody to analyze
    corpus_stats : dict
        Dictionary containing corpus statistics
    phrase_gap : float
        Gap threshold for phrase segmentation
    max_ngram_order : int
        Maximum n-gram order to consider

    Returns
    -------
    float
        The statistic; 0.0 when no m-type of the melody occurs in the corpus
    """
    return _compute_corpus_feature_bundle(
        melody, corpus_stats, phrase_gap, max_ngram_order, fantastic_parity
    )["df_simpsons_d"]

@fantastic
@corpus
@both
def df_yules_k(
    melody: Melody,
    corpus_stats: dict,
    phrase_gap: float,
    max_ngram_order: int,
    fantastic_parity: bool = False,
) -> float:
    """Yule's K of the corpus document frequencies of the melody's m-types.

    Yule's K computed over the DF table of the melody's m-types that occur in the corpus, per n-gram
    order and averaged (FANTASTIC ``mtcf.mean.Yules.K``).

    Parameters
    ----------
    melody : Melody
        The melody to analyze
    corpus_stats : dict
        Dictionary containing corpus statistics
    phrase_gap : float
        Gap threshold for phrase segmentation
    max_ngram_order : int
        Maximum n-gram order to consider

    Returns
    -------
    float
        The statistic; 0.0 when no m-type of the melody occurs in the corpus
    """
    return _compute_corpus_feature_bundle(
        melody, corpus_stats, phrase_gap, max_ngram_order, fantastic_parity
    )["df_yules_k"]

@fantastic
@corpus
@both
def df_sichels_s(
    melody: Melody,
    corpus_stats: dict,
    phrase_gap: float,
    max_ngram_order: int,
    fantastic_parity: bool = False,
) -> float:
    """Sichel's S of the corpus document frequencies of the melody's m-types.

    Sichel's S computed over the DF table of the melody's m-types that occur in the corpus, per n-gram
    order and averaged (FANTASTIC ``mtcf.mean.Sichels.S``).

    Parameters
    ----------
    melody : Melody
        The melody to analyze
    corpus_stats : dict
        Dictionary containing corpus statistics
    phrase_gap : float
        Gap threshold for phrase segmentation
    max_ngram_order : int
        Maximum n-gram order to consider

    Returns
    -------
    float
        The statistic; 0.0 when no m-type of the melody occurs in the corpus
    """
    return _compute_corpus_feature_bundle(
        melody, corpus_stats, phrase_gap, max_ngram_order, fantastic_parity
    )["df_sichels_s"]

@fantastic
@corpus
@both
def df_honores_h(
    melody: Melody,
    corpus_stats: dict,
    phrase_gap: float,
    max_ngram_order: int,
    fantastic_parity: bool = False,
) -> float:
    """Honoré's H of the corpus document frequencies of the melody's m-types.

    Honoré's H computed over the DF table of the melody's m-types that occur in the corpus, per n-gram
    order and averaged (FANTASTIC ``mtcf.mean.Honores.H``).

    Parameters
    ----------
    melody : Melody
        The melody to analyze
    corpus_stats : dict
        Dictionary containing corpus statistics
    phrase_gap : float
        Gap threshold for phrase segmentation
    max_ngram_order : int
        Maximum n-gram order to consider

    Returns
    -------
    float
        The statistic; 0.0 when no m-type of the melody occurs in the corpus
    """
    return _compute_corpus_feature_bundle(
        melody, corpus_stats, phrase_gap, max_ngram_order, fantastic_parity
    )["df_honores_h"]

@fantastic
@corpus
@both
def tfidf_mean_entropy(
    melody: Melody,
    corpus_stats: dict,
    phrase_gap: float,
    max_ngram_order: int,
    fantastic_parity: bool = False,
) -> float:
    """Mean normalised entropy of the TF-IDF values of the melody's m-types.

    For each of the melody's m-types that occur in the corpus, TF-IDF is its frequency in the melody
    times ``round(|C| / DF)``, where ``|C|`` is the number of corpus documents (FANTASTIC uses this
    ratio, not its logarithm). This is the mean normalised entropy of that table, per n-gram order and
    averaged (FANTASTIC ``mtcf.TFIDF.m.entropy``).

    Parameters
    ----------
    melody : Melody
        The melody to analyze
    corpus_stats : dict
        Dictionary containing corpus statistics
    phrase_gap : float
        Gap threshold for phrase segmentation
    max_ngram_order : int
        Maximum n-gram order to consider

    Returns
    -------
    float
        The statistic; 0.0 when no m-type of the melody occurs in the corpus
    """
    return _compute_corpus_feature_bundle(
        melody, corpus_stats, phrase_gap, max_ngram_order, fantastic_parity
    )["tfidf_mean_entropy"]

@fantastic
@corpus
@both
def tfidf_yules_k(
    melody: Melody,
    corpus_stats: dict,
    phrase_gap: float,
    max_ngram_order: int,
    fantastic_parity: bool = False,
) -> float:
    """Yule's K of the TF-IDF values of the melody's m-types.

    Yule's K computed over the TF-IDF table described in :func:`tfidf_mean_entropy`
    (FANTASTIC ``mtcf.TFIDF.m.K``).

    Parameters
    ----------
    melody : Melody
        The melody to analyze
    corpus_stats : dict
        Dictionary containing corpus statistics
    phrase_gap : float
        Gap threshold for phrase segmentation
    max_ngram_order : int
        Maximum n-gram order to consider

    Returns
    -------
    float
        The statistic; 0.0 when no m-type of the melody occurs in the corpus
    """
    return _compute_corpus_feature_bundle(
        melody, corpus_stats, phrase_gap, max_ngram_order, fantastic_parity
    )["tfidf_yules_k"]

@fantastic
@corpus
@both
def tfidf_simpsons_d(
    melody: Melody,
    corpus_stats: dict,
    phrase_gap: float,
    max_ngram_order: int,
    fantastic_parity: bool = False,
) -> float:
    """Simpson's D of the TF-IDF values of the melody's m-types.

    Simpson's D computed over the TF-IDF table described in :func:`tfidf_mean_entropy`
    (FANTASTIC ``mtcf.TFIDF.m.D``).

    Parameters
    ----------
    melody : Melody
        The melody to analyze
    corpus_stats : dict
        Dictionary containing corpus statistics
    phrase_gap : float
        Gap threshold for phrase segmentation
    max_ngram_order : int
        Maximum n-gram order to consider

    Returns
    -------
    float
        The statistic; 0.0 when no m-type of the melody occurs in the corpus
    """
    return _compute_corpus_feature_bundle(
        melody, corpus_stats, phrase_gap, max_ngram_order, fantastic_parity
    )["tfidf_simpsons_d"]

def get_corpus_features(
    melody: Melody,
    corpus_stats: dict,
    phrase_gap: float,
    max_ngram_order: int,
    fantastic_parity: bool = False,
    nan_for_undefined: bool = False,
) -> Dict:
    """Compute all corpus-based features for a melody.

    Parameters
    ----------
    melody : Melody
        The melody to analyze
    corpus_stats : dict
        Dictionary containing corpus statistics
    phrase_gap : float
        Gap threshold for phrase segmentation
    max_ngram_order : int
        Maximum n-gram order to consider
    fantastic_parity : bool
        Reproduce the FANTASTIC R code, quirks included
    nan_for_undefined : bool
        Report a feature with no value for the melody as NaN instead of 0.0

    Returns
    -------
    Dict
        Dictionary of corpus-based feature values
    """
    return _compute_corpus_feature_bundle(
        melody, corpus_stats, phrase_gap, max_ngram_order,
        fantastic_parity=fantastic_parity, nan_for_undefined=nan_for_undefined,
    )

def _setup_corpus_statistics(
    config, output_file: str, parity: bool = False
) -> Optional[dict]:
    """Set up corpus statistics for FANTASTIC features.

    Parameters
    ----------
    config : Config
        Configuration object containing corpus information
    output_file : str
        Path to output file for determining corpus stats location

    Returns
    -------
    Optional[dict]
        Corpus statistics dictionary or None if no corpus provided

    Raises
    ------
    FileNotFoundError
        If corpus path is not a valid directory
    """
    logger = logging.getLogger("melody_features")

    # Determine which corpus to use for FANTASTIC
    fantastic_corpus = (
        config.fantastic.corpus
        if config.fantastic.corpus is not None
        else config.corpus
    )

    if not fantastic_corpus:
        logger.info(
            "No corpus path provided, corpus-dependent features will not be computed."
        )
        return None

    if not Path(fantastic_corpus).is_dir():
        raise FileNotFoundError(
            f"Corpus path is not a valid directory: {fantastic_corpus}"
        )

    logger.info(f"Generating corpus statistics from: {fantastic_corpus}")

    # The cache file is named by the corpus's resolved path and every setting
    # that changes the statistics, and is reused only while the fingerprint of
    # the corpus files still matches (#19). Older files have other names or
    # fail validation, so they are regenerated (D17).
    resolved = Path(fantastic_corpus).resolve()
    corpus_key = hashlib.sha256(str(resolved).encode("utf-8")).hexdigest()[:16]
    phrase_gap_slug = str(config.fantastic.phrase_gap).replace(".", "p")
    max_order = config.fantastic.max_ngram_order
    parity = bool(parity)
    corpus_stats_path = Path(output_file).parent / (
        f"{resolved.name}_{corpus_key}_corpus_stats"
        f"_f{CORPUS_STATS_FORMAT_VERSION}_v{FANTASTIC_TOKENIZER_VERSION}"
        f"_pg{phrase_gap_slug}_n{max_order}{'_parity' if parity else ''}.json"
    )
    logger.info(f"Corpus statistics file will be at: {corpus_stats_path}")
    corpus_stats_path.parent.mkdir(parents=True, exist_ok=True)

    regenerate = not corpus_stats_path.exists()
    if not regenerate:
        cached = load_corpus_stats(str(corpus_stats_path))
        source = cached.get("source") if isinstance(cached, dict) else None
        if not isinstance(source, dict) or source.get("fingerprint") != corpus_fingerprint(resolved):
            logger.info("Corpus files changed since the statistics were cached; regenerating.")
            regenerate = True
        else:
            logger.info("Existing corpus statistics file found.")

    if regenerate:
        logger.info("Corpus statistics file not found. Generating a new one...")
        make_corpus_stats(
            fantastic_corpus,
            str(corpus_stats_path),
            n_range=(1, max_order),
            phrase_gap=config.fantastic.phrase_gap,
            parity=parity,
        )
        logger.info("Corpus statistics generated.")

    corpus_stats = load_corpus_stats(str(corpus_stats_path))
    validate_corpus_stats(
        corpus_stats,
        phrase_gap=config.fantastic.phrase_gap,
        max_ngram_order=max_order,
        parity=parity,
    )
    logger.info("Corpus statistics loaded successfully.")

    return corpus_stats
