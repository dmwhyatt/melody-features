import math
from collections import Counter
from typing import Dict, Optional

from .feature_decorators import FeatureType, FeatureDomain


class NGramCounter:
    """Count n-grams within one sequence or separately within multiple phrases."""

    def __init__(self, parity: bool = False):
        """Initialize an empty n-gram counter.

        ``parity=True`` makes the m-type statistics reproduce the FANTASTIC
        R code (see :func:`lexical_statistics`).
        """
        self.ngram_counts = {}
        self.ngram_counts_by_order = {}
        self._total_tokens = None
        self._freq_spec = None
        self._count_values = None
        self.parity = parity

    def count_ngrams(self, tokens: list, max_order: int = 5) -> None:
        """Count n-grams in the token sequence up to max_order length.

        Parameters
        ----------
        tokens : list
            List of tokens to count n-grams from
        max_order : int, optional
            Maximum n-gram length to count (default: 5)
        """
        self.count_sequences([tokens], max_order=max_order)

    def count_sequences(self, sequences, max_order: int = 5) -> None:
        """Replace counts with their sum across sequences, never crossing a boundary."""
        self.reset()
        for tokens in sequences:
            max_length = min(max_order, len(tokens))
            for length in range(1, max_length + 1):
                counts_for_length = self.ngram_counts_by_order.setdefault(length, {})
                for i in range(len(tokens) - length + 1):
                    ngram = tuple(tokens[i : i + length])
                    self.ngram_counts[ngram] = self.ngram_counts.get(ngram, 0) + 1
                    counts_for_length[ngram] = counts_for_length.get(ngram, 0) + 1

    def reset(self) -> None:
        """Reset the n-gram counter to empty."""
        self.ngram_counts = {}
        self.ngram_counts_by_order = {}
        self._total_tokens = None
        self._freq_spec = None
        self._count_values = None

    def get_counts(self, n: Optional[int] = None) -> Dict:
        """Get the current n-gram counts.

        Parameters
        ----------
        n : int, optional
            If provided, only return counts for n-grams of this length.
            If None, return counts for all n-gram lengths.

        Returns
        -------
        dict
            Dictionary mapping each n-gram to its count
        """
        if n is None:
            return self.ngram_counts.copy()
        return {k: v for k, v in self.ngram_counts.items() if len(k) == n}

    @property
    def total_tokens(self) -> int:
        """Underlying unigram token count of the sequence."""
        if self._total_tokens is None:
            unigram_counts = self.ngram_counts_by_order.get(1, {})
            self._total_tokens = sum(unigram_counts.values())
        return self._total_tokens

    @property
    def freq_spec(self) -> dict:
        """Frequency spectrum of n-gram counts."""
        if self._freq_spec is None:
            self._freq_spec = Counter(self.ngram_counts.values())
        return self._freq_spec

    @property
    def count_values(self) -> list:
        """List of all n-gram counts."""
        if self._count_values is None:
            self._count_values = list(self.ngram_counts.values())
        return self._count_values

    def order_statistics(self, parity: Optional[bool] = None) -> Dict[str, float]:
        """All six m-type statistics, each the mean of its per-order values.

        See :func:`lexical_statistics`. ``parity`` defaults to the counter's
        own ``parity`` attribute.
        """
        if parity is None:
            parity = self.parity
        return lexical_statistics(self.ngram_counts, parity=parity)

    @property
    def yules_k(self) -> float:
        """Yule's K measure of m-type repetitiveness, averaged over n-gram orders.

        For each order, ``K = 10000 * (sum(f**2) - N) / N**2``, where ``f`` are
        the m-type frequencies and ``N`` their total (Müllensiefen, 2009,
        section 6.2.3). Higher values indicate that a smaller set of m-types is
        repeated more often.

        Citation
        --------
        Yule (1944)
        """
        return self.order_statistics()["yules_k"]

    @property
    def simpsons_d(self) -> float:
        """Simpson's D measure of m-type concentration, averaged over n-gram orders.

        For each order, ``D = sum(f * (f - 1)) / (N * (N - 1))``: the
        probability that two tokens drawn without replacement are the same
        m-type, so it lies in [0, 1]. Orders with a single token are left out
        of the mean.

        Citation
        --------
        Simpson (1949)
        """
        return self.order_statistics()["simpsons_d"]

    @property
    def sichels_s(self) -> float:
        """The proportion of m-types that occur exactly twice, averaged over n-gram orders.

        For each order, ``S = V2 / V``: the number of distinct m-types with
        frequency two divided by the number of distinct m-types.

        Citation
        --------
        Sichel (1975)
        """
        return self.order_statistics()["sichels_s"]

    @property
    def honores_h(self) -> float:
        """Honoré's H measure of m-type lexical richness, averaged over n-gram orders.

        For each order, ``H = 100 * ln(N) / (1 - V1 / V)``, where ``V1`` is the
        number of m-types that occur once. H is undefined when every m-type
        occurs once; such orders are left out of the mean.

        Citation
        --------
        Honoré (1979)
        """
        return self.order_statistics()["honores_h"]

    @property
    def mean_entropy(self) -> float:
        """Mean normalised m-type entropy across n-gram orders.

        For each order, the Shannon entropy (bits) of the m-type distribution
        is divided by ``log2(N)``, its maximum for ``N`` tokens, so each value
        lies in [0, 1]; an order with a single token has entropy 0. Higher
        values indicate more even m-type distributions."""
        return self.order_statistics()["mean_entropy"]

    @property
    def mean_productivity(self) -> float:
        """Mean over n-gram orders of the number of m-types that occur once divided by the number of tokens.

        M-types that occur only once are hapax legomena. Higher values indicate
        that more of the melody's m-type tokens are used only once.
        """
        return self.order_statistics()["mean_productivity"]


LEXICAL_STATISTICS = (
    "mean_entropy",
    "mean_productivity",
    "simpsons_d",
    "yules_k",
    "sichels_s",
    "honores_h",
)


def _nanmean(values) -> float:
    finite = [v for v in values if not math.isnan(v)]
    return float(sum(finite) / len(finite)) if finite else float("nan")


def lexical_statistics(counts: Dict[tuple, float], parity: bool = False) -> Dict[str, float]:
    """FANTASTIC's six m-type statistics for a table of n-gram counts.

    ``counts`` maps n-gram tuples to frequencies; the n-gram order is the
    tuple's length. Each statistic is computed separately for every order
    present and then averaged over the orders, as in FANTASTIC's
    ``M-Type_Summary_Statistics.R``:

    - ``mean_entropy``: Shannon entropy divided by ``log2(N)`` (0 when N = 1).
    - ``mean_productivity``: ``V1 / N``.
    - ``simpsons_d``: ``sum(f (f - 1)) / (N (N - 1))``, for orders with N > 1.
    - ``yules_k``: ``10000 (sum(f**2) - N) / N**2``.
    - ``sichels_s``: ``V2 / V``.
    - ``honores_h``: ``100 ln(N) / (1 - V1 / V)``, for orders where not every
      type occurs once.

    N is the number of tokens of an order, V the number of distinct types, and
    Vm the number of types that occur m times. All values are NaN when there
    are no n-grams.

    With ``parity=True`` the FANTASTIC 1.0 R code is reproduced, including
    its quirks: Simpson's D and Yule's K use the position in the frequency
    spectrum instead of the frequency, one single-token order sets every
    order's D to 0, Honoré's H is ``100 (ln N - V1 / V)`` (operator
    precedence) and 0 when no type occurs once, and every order counts in
    every mean.
    """
    by_order: Dict[int, list] = {}
    for ngram, count in counts.items():
        if count > 0:
            by_order.setdefault(len(ngram), []).append(count)
    if not by_order:
        return {name: float("nan") for name in LEXICAL_STATISTICS}

    stats: Dict[str, list] = {name: [] for name in LEXICAL_STATISTICS}
    simpson_reset = False
    for order in sorted(by_order):
        freqs = by_order[order]
        n = float(sum(freqs))
        v = len(freqs)
        spectrum = sorted(Counter(freqs).items())  # (m, Vm), ascending m
        v1 = sum(vm for m, vm in spectrum if m == 1)
        v2 = sum(vm for m, vm in spectrum if m == 2)

        if n == 1:
            entropy = 0.0
        else:
            entropy = -sum((f / n) * math.log2(f / n) for f in freqs) / math.log2(n)
        stats["mean_entropy"].append(entropy)
        stats["mean_productivity"].append(v1 / n)
        stats["sichels_s"].append(v2 / v)

        if parity:
            # j is the 1-based position in the spectrum, not the frequency m.
            if n == 1:
                simpson_reset = True
                stats["simpsons_d"].append(0.0)
            else:
                stats["simpsons_d"].append(sum(
                    vm * (j / n) * ((j - 1) / (n - 1))
                    for j, (_, vm) in enumerate(spectrum, start=1)
                ))
            stats["yules_k"].append(10000 * (
                sum(vm * j ** 2 for j, (_, vm) in enumerate(spectrum, start=1)) - n
            ) / n ** 2)
            stats["honores_h"].append(100 * (math.log(n) - v1 / v) if v1 > 0 else 0.0)
        else:
            stats["simpsons_d"].append(
                sum(f * (f - 1) for f in freqs) / (n * (n - 1)) if n > 1 else float("nan")
            )
            stats["yules_k"].append(10000 * (sum(f * f for f in freqs) - n) / n ** 2)
            stats["honores_h"].append(
                100 * math.log(n) / (1 - v1 / v) if v1 < v else float("nan")
            )

    if simpson_reset:
        # `sum.D <- 0` in compute.simpsons.d replaces the whole vector.
        stats["simpsons_d"] = [0.0]
    return {name: _nanmean(values) for name, values in stats.items()}

# add decorator attributes here
mtype_properties = [
    NGramCounter.yules_k,
    NGramCounter.simpsons_d,
    NGramCounter.sichels_s,
    NGramCounter.honores_h,
    NGramCounter.mean_entropy,
    NGramCounter.mean_productivity,
]

for prop in mtype_properties:
    fget = prop.fget
    if fget is not None:
        if not hasattr(fget, '_feature_types'):
            fget._feature_types = []
        if FeatureType.COMPLEXITY not in fget._feature_types:
            fget._feature_types.append(FeatureType.COMPLEXITY)

        fget._feature_domain = FeatureDomain.BOTH
