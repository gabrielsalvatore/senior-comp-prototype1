"""Aggregation: averaging matrices and Theorems 1 and 2 of docs/theory.md."""

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st
from scipy import sparse

from pie.aggregate import (
    aggregate_first,
    averaging_matrix,
    basket_effect,
    democratic_mean,
    group_index,
    household_first,
    stacked_averaging_matrix,
)
from pie.indexes import GENERALIZED_MEANS, LASPEYRES, PAASCHE, TORNQVIST, generalized_index
from tests.strategies import shares_and_relatives


def test_averaging_matrix_by_hand():
    labels = np.array(["a", "b", "a", None], dtype=object)
    w = np.array([1.0, 2.0, 3.0, 4.0])
    levels, A = averaging_matrix(labels, w)
    assert levels == ["a", "b"]
    assert sparse.issparse(A)
    np.testing.assert_allclose(A.toarray(), [[0.25, 0, 0.75, 0], [0, 1, 0, 0]])
    _, D = averaging_matrix(labels, w, dense=True)
    np.testing.assert_allclose(D, A.toarray())


def test_averaging_matrix_skips_string_none_and_nan():
    labels = np.array(["x", "None", "nan", np.nan], dtype=object)
    levels, A = averaging_matrix(labels, np.ones(4))
    assert levels == ["x"]
    assert A.nnz == 1


@pytest.mark.parametrize("dense", [False, True])
def test_averaging_matrix_rejects_zero_weight_group(dense):
    """Group "b" has weights 0 + 0 = 0, so its average would be 0/0. Raise, don't return NaN."""
    labels = np.array(["a", "b", "b"], dtype=object)
    w = np.array([1.0, 0.0, 0.0])
    with pytest.raises(ValueError, match=r"\['b'\]"):
        averaging_matrix(labels, w, dense=dense)


@pytest.mark.parametrize("bad_weight", [-1.0, np.nan])
def test_averaging_matrix_rejects_negative_or_nan_total(bad_weight):
    labels = np.array(["a", "b"], dtype=object)
    with pytest.raises(ValueError, match="non-positive total weight"):
        averaging_matrix(labels, np.array([1.0, bad_weight]))


def test_averaging_matrix_allows_some_zero_weights_in_a_group():
    """One zero-weight household is fine as long as the group's total is positive."""
    labels = np.array(["a", "a"], dtype=object)
    _, A = averaging_matrix(labels, np.array([0.0, 2.0]))
    np.testing.assert_allclose(A.toarray(), [[0.0, 1.0]])
    assert np.isfinite(A.data).all()


def test_stacked_matrix_matches_blocks():
    rng = np.random.default_rng(1)
    dims = [rng.integers(0, 3, 20), rng.integers(0, 2, 20)]
    W = rng.uniform(1, 2, size=(20, 4))
    keys, A = stacked_averaging_matrix(dims, W)
    assert A.shape == (4 * (3 + 2), 20)
    assert A.nnz == 4 * 2 * 20
    assert keys[0] == (0, 0, 0) and keys[3] == (0, 1, 0) and keys[5] == (1, 0, 0)
    _, A_k1_d1 = averaging_matrix(dims[1], W[:, 1])
    np.testing.assert_allclose(A[8:10].toarray(), A_k1_d1.toarray())
    np.testing.assert_allclose(np.asarray(A.sum(axis=1)).ravel(), 1.0)


@st.composite
def grouped(draw):
    S, rel, mu = draw(shares_and_relatives())
    labels = np.array(draw(st.lists(st.integers(0, 2), min_size=len(S), max_size=len(S))))
    return S, rel, mu, labels


@given(grouped())
def test_associativity_aggregate_first_equals_household_first(data):
    S, rel, mu, labels = data
    for dense in (False, True):
        _, A = averaging_matrix(labels, mu, dense=dense)
        np.testing.assert_allclose(aggregate_first(A, S, rel), household_first(A, S, rel), rtol=1e-12)


@given(grouped())
def test_theorem1_aggregate_share_index_is_g_mean_of_household_indexes(data):
    """φ((A S) g(r)) = φ(A g(P_h)) for every generalized-mean formula."""
    S, rel, mu, labels = data
    _, A = averaging_matrix(labels, mu)
    for form in GENERALIZED_MEANS:
        P_h = generalized_index(S, rel, form)
        np.testing.assert_allclose(group_index(A, S, rel, form), form.phi(A @ form.g(P_h)), rtol=1e-10)


@given(grouped())
def test_theorem2_laspeyres_democratic_mean_commutes(data):
    S, rel, mu, labels = data
    _, A = averaging_matrix(labels, mu)
    np.testing.assert_allclose(democratic_mean(A, S, rel, LASPEYRES), group_index(A, S, rel, LASPEYRES))


@given(grouped())
def test_theorem3_convex_phi_democratic_mean_is_larger(data):
    """Paasche (φ = 1/x) and Törnqvist (φ = exp) have convex φ, so D >= Q by Jensen."""
    S, rel, mu, labels = data
    _, A = averaging_matrix(labels, mu)
    for form in (PAASCHE, TORNQVIST):
        assert (democratic_mean(A, S, rel, form) >= group_index(A, S, rel, form) * (1 - 1e-12)).all()


def test_theorem2_counterexample_tornqvist():
    """Two households that each buy one good: the democratic mean is arithmetic, the
    aggregate-first Törnqvist is geometric, so they differ."""
    S = np.eye(2)
    rel = np.array([1.0, 1.21])
    _, A = averaging_matrix(np.zeros(2), np.ones(2))
    assert democratic_mean(A, S, rel, TORNQVIST)[0] == pytest.approx(1.105)
    assert group_index(A, S, rel, TORNQVIST)[0] == pytest.approx(1.1)


def test_basket_effect_sums_to_gap():
    wa, wb = np.array([0.6, 0.4]), np.array([0.3, 0.7])
    rel = np.array([1.5, 1.0])
    c = basket_effect(wa, wb, rel)
    assert c.sum() == pytest.approx((wa @ rel) - (wb @ rel))
