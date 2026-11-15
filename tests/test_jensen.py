"""The Jensen bound on the aggregation gap (Theorem 3 in docs/theory.md)."""

import numpy as np
import pandas as pd
import pytest
from hypothesis import given

from pie.indexes import GENERALIZED_MEANS, LASPEYRES, PAASCHE, TORNQVIST
from pie.jensen import gap_table, jensen_gap
from tests.strategies import shares_and_relatives


def test_tornqvist_gap_by_hand():
    # D = (1 + 1.21) / 2 = 1.105; Q = exp(mean(ln 1, ln 1.21)) = 1.1
    r = jensen_gap(np.eye(2), np.array([1.0, 1.21]), np.ones(2), TORNQVIST)
    assert r.democratic == pytest.approx(1.105)
    assert r.aggregate_first == pytest.approx(1.1)
    assert r.gap == pytest.approx(0.005)
    # Var(x) = (ln 1.21 / 2)^2; bounds use exp'' = exp at the two endpoints, 1 and 1.21.
    v = (np.log(1.21) / 2) ** 2
    assert r.var_x == pytest.approx(v)
    assert r.lower == pytest.approx(0.5 * 1.0 * v)
    assert r.upper == pytest.approx(0.5 * 1.21 * v)


@given(shares_and_relatives())
def test_laspeyres_gap_is_exactly_zero(data):
    S, rel, mu = data
    r = jensen_gap(S, rel, mu, LASPEYRES)
    assert r.gap == pytest.approx(0.0, abs=1e-12)
    assert r.lower == r.upper == 0.0


@given(shares_and_relatives())
def test_gap_lies_within_jensen_bounds(data):
    S, rel, mu = data
    for form in GENERALIZED_MEANS:
        r = jensen_gap(S, rel, mu, form)
        tol = 1e-12 * max(1.0, abs(r.upper))
        assert r.lower - tol <= r.gap <= r.upper + tol, form.name


@given(shares_and_relatives())
def test_paasche_gap_nonnegative(data):
    S, rel, mu = data
    assert jensen_gap(S, rel, mu, PAASCHE).gap >= -1e-12


def test_gap_table_columns_and_laspeyres_zero():
    rng = np.random.default_rng(0)
    H = 200
    W = rng.dirichlet(np.ones(5), size=H)
    groups = pd.DataFrame({"Area": rng.choice(["Urban", "Rural"], H)})
    t = gap_table(W, rng.uniform(1.0, 1.4, 5), groups, rng.uniform(1, 2, H))
    assert set(t["formula"]) == {"Laspeyres", "Paasche", "Törnqvist", "Fisher"}
    assert len(t) == 2 * 4
    np.testing.assert_allclose(t.loc[t.formula == "Laspeyres", "gap_pp"], 0.0, atol=1e-10)
    bounded = t[t.formula.isin(["Paasche", "Törnqvist"])]
    assert (bounded.bound_lower_pp <= bounded.gap_pp + 1e-12).all()
    assert (bounded.gap_pp <= bounded.bound_upper_pp + 1e-12).all()


def test_gap_table_skips_small_groups():
    W = np.full((40, 2), 0.5)
    groups = pd.DataFrame({"g": ["big"] * 35 + ["small"] * 5})
    t = gap_table(W, np.array([1.1, 1.2]), groups, np.ones(40), min_size=30)
    assert set(t["group"]) == {"big"}
