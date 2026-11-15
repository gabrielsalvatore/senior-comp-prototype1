"""BRR variance, spending shares and group labels."""

import numpy as np
import pandas as pd
import pytest

from pie.config import N_REP, REP_COLS
from pie.groups import income_quintile, label_groups
from pie.variance import brr_mean, brr_se, replicate_weights
from pie.weights import group_mean_shares, plutocratic_weights, spending_shares


def households(n: int = 10) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    hh = pd.DataFrame({"FINLWT21": rng.uniform(1, 2, n), "FINCBTXM": rng.uniform(1e4, 1e5, n),
                       "FAM_SIZE": rng.integers(1, 5, n), "FAM_TYPE": rng.integers(1, 9, n),
                       "SEX_REF": rng.integers(1, 3, n), "AGE_REF": rng.integers(20, 90, n),
                       "BLS_URBN": rng.integers(1, 3, n), "CUTENURE": rng.choice([1, 2, 4], n)})
    for c in REP_COLS:
        hh[c] = hh["FINLWT21"]
    return hh


def test_brr_se_zero_when_replicates_equal_full_weight():
    hh = households()
    est, se = brr_mean(np.arange(10.0), hh, np.ones(10, dtype=bool))
    assert est == pytest.approx(np.average(np.arange(10.0), weights=hh["FINLWT21"]))
    assert se == pytest.approx(0.0, abs=1e-9)


def test_brr_se_by_hand():
    reps = np.full(N_REP, 2.0)
    reps[0] = 2.0 + np.sqrt(N_REP)  # one replicate off by sqrt(44): var = 44 / 44 = 1
    assert brr_se(np.array(2.0), reps) == pytest.approx(1.0)


def test_replicate_weights_shape_and_clipping():
    hh = households(4)
    hh["WTREP01"] = -5.0
    R = replicate_weights(hh)
    assert R.shape == (4, N_REP + 1)
    np.testing.assert_allclose(R[:, 0], hh["FINLWT21"])
    assert (R[:, 1] == 0).all()


def test_spending_shares_drop_zero_spenders():
    hh = households(3)
    spend = pd.DataFrame({"a": [1.0, 0.0, 3.0], "b": [3.0, 0.0, 1.0]}, index=hh.index)
    hh2, shares = spending_shares(hh, spend)
    assert list(shares.index) == [0, 2]
    np.testing.assert_allclose(shares.sum(axis=1), 1.0)
    assert hh2["TOTAL_SPEND"].tolist() == [4.0, 4.0]


def test_plutocratic_weights_by_hand():
    W = np.array([[1.0, 0.0], [0.0, 1.0]])
    # Household 2 spends three times as much, so it gets 3/4 of the aggregate weight.
    np.testing.assert_allclose(plutocratic_weights(W, np.ones(2), np.array([1.0, 3.0])), [0.25, 0.75])
    np.testing.assert_allclose(group_mean_shares(W, np.array([True, True]), np.ones(2)), [0.5, 0.5])


def test_income_quintiles_cover_one_to_five():
    hh = households(200)
    q = income_quintile(hh)
    assert set(q.unique()) == {1, 2, 3, 4, 5}


def test_label_groups_columns():
    g = label_groups(households(50))
    assert list(g.columns) == ["Area", "Income quintile", "Household type",
                               "Age of reference person", "Housing tenure"]
    assert set(g["Area"].dropna()) <= {"Urban", "Rural"}
