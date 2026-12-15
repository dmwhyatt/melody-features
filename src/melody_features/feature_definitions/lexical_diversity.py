"""Melody-only lexical diversity feature definitions."""

from typing import Dict

from ..feature_decorators import both, fantastic, lexical_diversity
from ..melody_tokenizer import FantasticTokenizer
from ..ngram_counter import NGramCounter
from ..core.representations import Melody

DEFAULT_MAX_NGRAM_ORDER = 5


__all__ = [
    "get_mtype_features",
    "get_lexical_diversity_features",
]


@fantastic
@both
@lexical_diversity
def get_mtype_features(
    melody: Melody,
    phrase_gap: float,
    max_ngram_order: int,
    fantastic_parity: bool = False,
) -> dict:
    """FANTASTIC m-type statistics for the melody.

    M-types are counted within phrases for orders 1 to ``max_ngram_order``.
    Each statistic is computed for every order separately and then averaged
    (see :func:`melody_features.ngram_counter.lexical_statistics`).

    Parameters
    ----------
    melody : Melody
        The melody to analyze as a Melody object
    phrase_gap : float
        Inter-onset gap, in quarter notes, that starts a new phrase
    max_ngram_order : int
        Longest m-type n-gram counted
    fantastic_parity : bool
        Reproduce the FANTASTIC R code, quirks included

    Returns
    -------
    dict
        ``yules_k``, ``simpsons_d``, ``sichels_s``, ``honores_h``,
        ``mean_entropy`` and ``mean_productivity``; NaN when the melody has
        no m-types
    """
    tokenizer = FantasticTokenizer(parity=fantastic_parity)
    counter = NGramCounter(parity=fantastic_parity)
    counter.count_sequences(
        tokenizer.tokenize_phrases(melody, phrase_gap), max_order=max_ngram_order
    )
    stats = counter.order_statistics()
    return {
        name: stats[name]
        for name in (
            "yules_k",
            "simpsons_d",
            "sichels_s",
            "honores_h",
            "mean_entropy",
            "mean_productivity",
        )
    }


def get_lexical_diversity_features(
    melody: Melody,
    phrase_gap: float = 1.5,
    max_ngram_order: int = DEFAULT_MAX_NGRAM_ORDER,
    fantastic_parity: bool = False,
) -> Dict:
    """Collect lexical-diversity (m-type) features for a melody.

    Corpus-dependent lexical-diversity features (e.g. TF/DF correlations) are
    computed in :func:`get_corpus_features` instead.
    """
    return get_mtype_features(
        melody,
        phrase_gap=phrase_gap,
        max_ngram_order=max_ngram_order,
        fantastic_parity=fantastic_parity,
    )
