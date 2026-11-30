"""Group-level aggregation: averaging matrices, aggregate-first indexes, basket effect.

A group average is a matrix product A @ X, where row g of the G x H averaging
matrix A holds group g's normalized household weights. Each household belongs
to at most one group per grouping dimension, so A has at most H non-zeros.
Storing A densely costs G·H memory and makes every product with it G times
more expensive than necessary; the sparse (CSR) form keeps it at O(H).
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
from scipy import sparse

from pie.indexes import GeneralizedMean

Array = np.ndarray


def _group_codes(labels: Sequence | Array) -> tuple[list, Array]:
    """Integer code per household (-1 = no group) and the sorted list of group levels."""
    lab = pd.Series(np.asarray(labels, dtype=object))
    valid = lab.notna() & ~lab.isin(["None", "nan"])
    levels = sorted(lab[valid].unique(), key=str)
    lookup = {level: k for k, level in enumerate(levels)}
    codes = np.array([lookup[v] if ok else -1 for v, ok in zip(lab, valid, strict=False)], dtype=np.int64)
    return levels, codes


def averaging_matrix(
    labels: Sequence | Array, weight: Array, *, dense: bool = False
) -> tuple[list, sparse.csr_matrix | Array]:
    """G x H matrix whose row g holds the normalized weights of group g's households.

    Households whose label is missing belong to no row. Sparse CSR by default;
    dense=True builds the G x H array (only for benchmarking the difference).

    Raises ValueError if any group's total weight is zero, negative or NaN: its
    average would be 0/0, so it is undefined rather than silently NaN.
    """
    # DEMO: A is G x H (groups x households). Row g = group g's weights, summing to 1.
    #       A @ (household data) = every group's weighted average in ONE multiply.
    # 1) labels -> integers (e.g. Rural=0, Urban=1); missing label -> -1 (no group)
    levels, codes = _group_codes(labels)
    weight = np.asarray(weight, dtype=float)
    # 2) drop households with no group
    keep = codes >= 0
    # 3) the 3 arrays a sparse matrix needs: row = group, col = household, val = survey weight
    rows, cols, vals = codes[keep], np.flatnonzero(keep), weight[keep]
    # 4) total weight per group in one O(H) pass
    totals = np.bincount(rows, weights=vals, minlength=len(levels))
    # 5) guard: a group whose weights sum to 0 would give 0/0 = NaN in step 6.
    #    "not > 0" also catches negative and NaN totals. Fail loudly instead.
    bad = ~(totals > 0)
    if bad.any():
        names = [levels[g] for g in np.flatnonzero(bad)]
        raise ValueError(f"group(s) with non-positive total weight, average is undefined: {names}")
    # 6) vals / totals[rows]: normalize so each group's row sums to 1
    # 7) CSR = store only nonzeros. Each household is in 1 group -> at most H nonzeros
    #    -> O(H) memory instead of O(G*H) for a dense matrix
    A = sparse.csr_matrix((vals / totals[rows], (rows, cols)), shape=(len(levels), len(codes)))
    # 8) dense=True only exists so the benchmark can compare dense vs sparse
    return levels, (A.toarray() if dense else A)


def stacked_averaging_matrix(
    label_columns: Sequence[Sequence | Array], weights: Array, *, dense: bool = False
) -> tuple[list[tuple[int, int, object]], sparse.csr_matrix | Array]:
    """One averaging matrix for every (weight vector, grouping dimension, group) at once.

    weights is H x K (e.g. K = 45: the full-sample weight plus 44 replicates, or
    those times two for democratic and plutocratic weighting). Rows are ordered
    weight-major. Returns the row keys (k, dimension, level) and the
    (K · Σ_d G_d) x H matrix, whose number of non-zeros is at most K · D · H.
    """
    weights = np.asarray(weights, dtype=float)
    if weights.ndim == 1:
        weights = weights[:, None]
    blocks: list[sparse.csr_matrix] = []
    keys: list[tuple[int, int, object]] = []
    for k in range(weights.shape[1]):
        for d, labels in enumerate(label_columns):
            levels, A = averaging_matrix(labels, weights[:, k])
            blocks.append(A)
            keys.extend((k, d, level) for level in levels)
    stacked = sparse.vstack(blocks, format="csr")
    return keys, (stacked.toarray() if dense else stacked)


def aggregate_first(A: sparse.csr_matrix | Array, S: Array, X: Array) -> Array:
    """(A @ S) @ X: collapse households to groups, then price the group baskets."""
    # DEMO: average the baskets first (G x I), then price only G baskets: O(H*I + G*I*T)
    return np.asarray((A @ S) @ X)


def household_first(A: sparse.csr_matrix | Array, S: Array, X: Array) -> Array:
    """A @ (S @ X): price every household, then average. Same result, different cost."""
    return np.asarray(A @ (S @ X))


def group_index(A: sparse.csr_matrix | Array, S: Array, rel: Array, form: GeneralizedMean) -> Array:
    """φ((A S) g(r)): the index of each group's aggregate basket (Theorem 1 in docs/theory.md).

    Equals φ(Σ_h a_gh g(P_h)), the g-mean of the household indexes, for every formula.
    """
    return form.phi(aggregate_first(A, S, form.g(rel)))


def democratic_mean(A: sparse.csr_matrix | Array, S: Array, rel: Array, form: GeneralizedMean) -> Array:
    """Σ_h a_gh P_h: the arithmetic mean of household indexes (household-first only).

    Equals group_index only when φ is affine, i.e. for Laspeyres (Theorem 2).
    """
    return np.asarray(A @ form.phi(S @ form.g(rel)))


def basket_effect(w_a: Array, w_b: Array, rel: Array) -> Array:
    """Per-category contribution to the inflation gap caused by different baskets.

    (w_a - w_b) * (r - 1); the contributions sum to the total basket effect.
    """
    return (w_a - w_b) * (rel - 1)
