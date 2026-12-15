import math

import numpy as np
import pytest

from melody_features.ngram_counter import NGramCounter


def test_ngram_counter_total_tokens_uses_unigram_count():
    counter = NGramCounter()
    counter.count_ngrams(["a", "b", "a", "b"], max_order=2)
    assert counter.total_tokens == 4


def test_ngram_counter_mean_entropy_is_orderwise_mean():
    counter = NGramCounter()
    counter.count_ngrams(["a", "b", "a", "b"], max_order=2)

    # Each order's entropy is divided by log2(N), its maximum for N tokens.
    unigram_entropy = 1.0 / math.log2(4)
    bigram_entropy = -((2 / 3) * math.log2(2 / 3) + (1 / 3) * math.log2(1 / 3)) / math.log2(3)
    expected = (unigram_entropy + bigram_entropy) / 2

    assert np.isclose(counter.mean_entropy, expected)


def test_ngram_counter_mean_productivity_uses_v1_over_n_per_order():
    counter = NGramCounter()
    counter.count_ngrams(["a", "b", "a", "b"], max_order=2)

    # Order 1: v1=0, n=4. Order 2: v1=1, n=3.
    expected = ((0 / 4) + (1 / 3)) / 2
    assert np.isclose(counter.mean_productivity, expected)


def test_single_token_statistics_are_defined_where_the_formulas_are():
    counter = NGramCounter()
    counter.count_ngrams(["a"], max_order=3)
    assert counter.mean_entropy == 0
    assert counter.yules_k == 0
    assert counter.sichels_s == 0
    assert counter.mean_productivity == 1
    # One token cannot be drawn twice, and H divides by 1 - V1/V = 0.
    assert math.isnan(counter.simpsons_d)
    assert math.isnan(counter.honores_h)


def test_statistics_are_per_order_means():
    # Order 1: a, a, b (N=3, f=2,1). Order 2: aa, ab (N=2, f=1,1).
    counter = NGramCounter()
    counter.count_ngrams(["a", "a", "b"], max_order=2)
    assert counter.simpsons_d == pytest.approx(((2 * 1) / (3 * 2) + 0.0) / 2)
    assert counter.yules_k == pytest.approx(
        (10000 * (5 - 3) / 9 + 10000 * (2 - 2) / 4) / 2
    )
    assert counter.sichels_s == pytest.approx((1 / 2 + 0) / 2)
    # Order 2 has only hapaxes, so H is defined for order 1 alone.
    assert counter.honores_h == pytest.approx(100 * math.log(3) / (1 - 1 / 2))


def test_constant_sequence_is_fully_concentrated():
    counter = NGramCounter()
    counter.count_ngrams(["a"] * 10, max_order=5)
    assert counter.simpsons_d == 1.0
    assert counter.mean_entropy == 0.0


def test_parity_reproduces_the_r_formulas():
    # FANTASTIC 1.0 uses the position j in the frequency spectrum, not the
    # frequency m. Order 1 below has spectrum m = (1, 3): V1 = 1, V3 = 1.
    counter = NGramCounter(parity=True)
    counter.count_ngrams(["a", "b", "a", "a"], max_order=1)
    n = 4
    assert counter.simpsons_d == pytest.approx(1 * (1 / n) * 0 + 1 * (2 / n) * (1 / (n - 1)))
    assert counter.yules_k == pytest.approx(10000 * ((1 * 1 + 1 * 4) - n) / n**2)
    assert counter.honores_h == pytest.approx(100 * (math.log(n) - 1 / 2))
    documented = NGramCounter()
    documented.count_ngrams(["a", "b", "a", "a"], max_order=1)
    assert documented.simpsons_d == pytest.approx(3 * 2 / (4 * 3))
    assert documented.yules_k == pytest.approx(10000 * (10 - 4) / 16)
