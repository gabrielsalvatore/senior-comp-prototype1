"""Benchmark helpers: the algorithms agree and the cost model is consistent."""

import numpy as np
import pandas as pd
import pytest

from pie.benchmark import (
    crossover_columns,
    expand_category_shares,
    item_category,
    loglog_slope,
    matrix_product,
    measured_crossover,
    naive_loops,
    predicted_ops,
    price_columns,
    take_items,
    time_fn,
)
from pie.config import CATEGORIES


def test_loops_and_blas_agree():
    rng = np.random.default_rng(0)
    W, R = rng.dirichlet(np.ones(6), size=5), rng.uniform(0.9, 1.3, (6, 4))
    np.testing.assert_allclose(np.array(naive_loops(W, R)), matrix_product(W, R), atol=1e-12)


def test_item_category_longest_prefix():
    assert item_category("SEFV01") == "Food away from home"
    assert item_category("SEFJ01") == "Food at home"
    assert item_category("SETB01") == "Gasoline"
    assert item_category("SEEB01") == "Education"
    assert item_category("SEEE03") == "Other goods/services"


def test_expand_category_shares_preserves_category_totals():
    rng = np.random.default_rng(0)
    W16 = rng.dirichlet(np.ones(16), size=4)
    codes = ["SEFA01", "SEFB01", "SEFV01", "SEFW01", "SEHA", "SEHF01", "SEHJ01", "SEAA01", "SETA01",
             "SETB01", "SETD01", "SEMC01", "SERA01", "SEEB01", "SEGB01", "SEGA01", "SEGD01"]
    W = expand_category_shares(W16, codes, rng)
    np.testing.assert_allclose(W.sum(axis=1), 1.0)
    food = [i for i, c in enumerate(codes) if item_category(c) == "Food at home"]
    np.testing.assert_allclose(W[:, food].sum(axis=1), W16[:, CATEGORIES.index("Food at home")])


def test_take_items_resamples_beyond_real_count():
    R = np.arange(12.0).reshape(3, 4)
    out = take_items(R, 5, 2, np.random.default_rng(0))
    assert out.shape == (5, 2)
    np.testing.assert_array_equal(out[:3], R[:, :2])
    with pytest.raises(ValueError):
        take_items(R, 2, 9, np.random.default_rng(0))


def test_price_columns_stack_transforms():
    R = np.array([[1.0, 2.0]])
    np.testing.assert_allclose(price_columns(R), [[1.0, 2.0, 1.0, 0.5, 0.0, np.log(2.0)]])


def test_crossover_is_where_operation_counts_meet():
    nnz, rows, H, I = 4_500_000, 1620, 10_000, 169
    C = crossover_columns(nnz, rows, H, I, 1.0, 1.0)
    left = nnz * I + rows * I * C
    right = H * I * C + nnz * C
    assert left == pytest.approx(right)
    assert predicted_ops("left", rows, nnz, H, I, 10) > predicted_ops("right", rows, nnz, H, I, 10)


def test_measured_crossover_interpolates():
    df = pd.DataFrame({"C": [1, 1, 100, 100], "order": ["left", "right"] * 2,
                       "min_s": [10.0, 1.0, 1.0, 10.0]})
    assert measured_crossover(df) == pytest.approx(10.0)


def test_loglog_slope_and_timing():
    n = np.array([1, 10, 100])
    assert loglog_slope(n, 3 * n**2) == pytest.approx(2.0)
    res, t = time_fn(lambda: 1 + 1, repeats=3)
    assert res == 2 and t.n == 3 and t.min <= t.mean
