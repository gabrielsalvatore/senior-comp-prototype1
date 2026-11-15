"""Index-number axioms (Fisher's tests) as property-based tests."""

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from pie.formulas import FORMULAS, fisher, laspeyres, paasche, time_reversal_product, tornqvist
from pie.indexes import LASPEYRES, PAASCHE, TORNQVIST, generalized_index
from tests.strategies import positive, price_quantity


def test_laspeyres_fails_time_reversal_by_hand():
    # Two goods; good 2 doubles in price and its quantity falls.
    p0, p1 = np.array([1.0, 1.0]), np.array([1.0, 2.0])
    q0, q1 = np.array([1.0, 1.0]), np.array([1.0, 0.5])
    # L(0->1) = 3/2; L(1->0) = (1*1 + 1*0.5) / (1*1 + 2*0.5) = 3/4; product 9/8.
    assert laspeyres(p0, p1, q0, q1) == pytest.approx(1.5)
    assert time_reversal_product(laspeyres, p0, p1, q0, q1) == pytest.approx(9 / 8)
    assert time_reversal_product(paasche, p0, p1, q0, q1) == pytest.approx(8 / 9)
    assert time_reversal_product(fisher, p0, p1, q0, q1) == pytest.approx(1.0)


@given(price_quantity())
def test_fisher_passes_time_reversal(pq):
    assert time_reversal_product(fisher, *pq) == pytest.approx(1.0, rel=1e-9)


@given(price_quantity())
def test_tornqvist_passes_time_reversal(pq):
    assert time_reversal_product(tornqvist, *pq) == pytest.approx(1.0, rel=1e-9)


@given(price_quantity())
def test_laspeyres_time_reversal_product_is_laspeyres_over_paasche(pq):
    """L(0->1) L(1->0) = L / P, so Laspeyres passes only when L = P (no substitution signal)."""
    assert time_reversal_product(laspeyres, *pq) == pytest.approx(laspeyres(*pq) / paasche(*pq), rel=1e-9)


@given(price_quantity(max_items=6))
def test_laspeyres_fails_time_reversal_when_baskets_differ(pq):
    p0, p1, q0, _ = pq
    # Make the current basket buy relatively less of the good whose price rose most.
    q1 = q0 * (p0 / p1) ** 2
    if np.ptp(p1 / p0) > 0.05:
        assert time_reversal_product(laspeyres, p0, p1, q0, q1) > 1 + 1e-9


@given(price_quantity())
def test_identity(pq):
    p0, _, q0, q1 = pq
    for f in FORMULAS.values():
        assert f(p0, p0, q0, q1) == pytest.approx(1.0)


@given(price_quantity(), positive)
def test_proportionality(pq, lam):
    p0, _, q0, q1 = pq
    for name, f in FORMULAS.items():
        assert f(p0, lam * p0, q0, q1) == pytest.approx(lam, rel=1e-9), name


@given(price_quantity(), positive)
def test_invariance_to_units_of_quantity(pq, k):
    """Rescaling every quantity by k does not change any index."""
    p0, p1, q0, q1 = pq
    for f in FORMULAS.values():
        assert f(p0, p1, k * q0, k * q1) == pytest.approx(f(p0, p1, q0, q1), rel=1e-9)


@given(price_quantity())
def test_share_form_matches_price_quantity_form(pq):
    """The generalized-mean form in pie.indexes is the same index as the textbook formula."""
    p0, p1, q0, q1 = pq
    s0 = (p0 * q0 / (p0 @ q0))[None, :]
    s1 = (p1 * q1 / (p1 @ q1))[None, :]
    rel = p1 / p0
    assert generalized_index(s0, rel, LASPEYRES)[0] == pytest.approx(laspeyres(*pq))
    assert generalized_index(s1, rel, PAASCHE)[0] == pytest.approx(paasche(*pq))
    assert generalized_index((s0 + s1) / 2, rel, TORNQVIST)[0] == pytest.approx(tornqvist(*pq))


@given(st.data())
def test_fisher_is_geometric_mean(data):
    pq = data.draw(price_quantity())
    assert fisher(*pq) == pytest.approx(np.sqrt(laspeyres(*pq) * paasche(*pq)))
