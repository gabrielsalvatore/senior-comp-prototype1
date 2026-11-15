"""Household index formulas: hand-computed cases and structural properties."""

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from pie.indexes import (
    LASPEYRES,
    PAASCHE,
    TORNQVIST,
    ces_current_shares,
    generalized_index,
    household_indexes,
    laspeyres_inflation,
    weighted_quantile,
)
from tests.strategies import shares_and_relatives

# Two items, equal shares, prices up 10% and 30%.
S = np.array([[0.5, 0.5]])
REL = np.array([1.1, 1.3])


def test_laspeyres_by_hand():
    # 0.5 * 1.1 + 0.5 * 1.3 = 1.2
    assert laspeyres_inflation(S, REL)[0] == pytest.approx(0.2)


def test_all_formulas_by_hand_cobb_douglas():
    out = household_indexes(S, REL, sigma=1.0)
    assert out["Laspeyres"][0] == pytest.approx(1.2)
    # Harmonic mean: 1 / (0.5/1.1 + 0.5/1.3) = 1.43 / 1.2
    assert out["Paasche"][0] == pytest.approx(1.43 / 1.2)
    # Geometric mean: sqrt(1.1 * 1.3)
    assert out["Törnqvist"][0] == pytest.approx(np.sqrt(1.43))
    # With equal shares, L * P = 1.43, so Fisher = Törnqvist here.
    assert out["Fisher"][0] == pytest.approx(np.sqrt(1.43))


def test_ces_shares_by_hand():
    # sigma = 0: shares rise with price (fixed quantities): 0.5*1.1 / 1.2, 0.5*1.3 / 1.2
    np.testing.assert_allclose(ces_current_shares(S, REL, 0.0), [[1.1 / 2.4, 1.3 / 2.4]])
    np.testing.assert_allclose(ces_current_shares(S, REL, 1.0), S)


def test_ces_shares_reject_matrix_of_relatives():
    with pytest.raises(ValueError):
        ces_current_shares(S, np.ones((2, 3)), 1.0)


def test_generalized_index_handles_many_periods():
    R = np.column_stack([REL, np.ones(2)])  # second period: no price change
    np.testing.assert_allclose(generalized_index(S, R, TORNQVIST), [[np.sqrt(1.43), 1.0]])


@given(shares_and_relatives(), st.floats(min_value=0.0, max_value=3.0))
def test_ces_shares_are_shares(data, sigma):
    S, rel, _ = data
    S1 = ces_current_shares(S, rel, sigma)
    np.testing.assert_allclose(S1.sum(axis=1), 1.0)
    assert (S1 >= 0).all()


@given(shares_and_relatives())
def test_leontief_paasche_equals_laspeyres(data):
    """With fixed quantities (sigma = 0) the Paasche and Laspeyres baskets coincide."""
    S, rel, _ = data
    out = household_indexes(S, rel, sigma=0.0)
    np.testing.assert_allclose(out["Paasche"], out["Laspeyres"], rtol=1e-10)


@given(shares_and_relatives())
def test_cobb_douglas_mean_inequality(data):
    """With base-period shares: harmonic <= geometric <= arithmetic (Paasche <= Törnqvist <= Laspeyres)."""
    S, rel, _ = data
    out = household_indexes(S, rel, sigma=1.0)
    assert (out["Paasche"] <= out["Törnqvist"] * (1 + 1e-12)).all()
    assert (out["Törnqvist"] <= out["Laspeyres"] * (1 + 1e-12)).all()


@given(shares_and_relatives(), st.floats(min_value=0.0, max_value=3.0))
def test_fisher_between_laspeyres_and_paasche(data, sigma):
    S, rel, _ = data
    out = household_indexes(S, rel, sigma)
    lo = np.minimum(out["Laspeyres"], out["Paasche"]) * (1 - 1e-12)
    hi = np.maximum(out["Laspeyres"], out["Paasche"]) * (1 + 1e-12)
    assert ((lo <= out["Fisher"]) & (out["Fisher"] <= hi)).all()


@given(shares_and_relatives())
def test_identity_no_price_change_gives_one(data):
    S, rel, _ = data
    ones = np.ones_like(rel)
    for form in (LASPEYRES, PAASCHE, TORNQVIST):
        np.testing.assert_allclose(generalized_index(S, ones, form), 1.0)


def test_weighted_quantile_by_hand():
    x = np.array([3.0, 1.0, 2.0, 4.0])
    w = np.array([1.0, 1.0, 1.0, 1.0])
    assert weighted_quantile(x, w, 0.5) == 2.0
    # Putting almost all weight on 4.0 moves the median there.
    assert weighted_quantile(x, np.array([1.0, 1.0, 1.0, 100.0]), 0.5) == 4.0
