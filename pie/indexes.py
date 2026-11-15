"""Household price indexes written as generalized means, and summary statistics.

Laspeyres, Paasche and Törnqvist all have the form

    P = φ( Σ_i s_i · g(r_i) ),   φ = g⁻¹,

where r_i = p_i,t / p_i,0 is a price relative and s_i is a share vector:

    Laspeyres   g(r) = r      φ(x) = x       s = base-period shares s⁰
    Paasche     g(r) = 1/r    φ(x) = 1/x     s = current-period shares s¹
    Törnqvist   g(r) = ln r   φ(x) = eˣ      s = average shares (s⁰ + s¹)/2

Fisher is the geometric mean of Laspeyres and Paasche. See docs/theory.md for
why this form decides which group indexes can be computed "aggregate first".
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

Array = np.ndarray
ElementwiseFn = Callable[[Array], Array]


def _identity(x: Array) -> Array:
    return np.asarray(x, dtype=float)


def _reciprocal(x: Array) -> Array:
    return 1.0 / np.asarray(x, dtype=float)


def _zero(x: Array) -> Array:
    return np.zeros_like(np.asarray(x, dtype=float))


@dataclass(frozen=True)
class GeneralizedMean:
    """An index of the form φ(Σ s_i g(r_i)), with φ'' kept for the Jensen bound."""

    name: str
    g: ElementwiseFn
    phi: ElementwiseFn
    phi_second: ElementwiseFn  # φ''(x), used by pie.jensen
    shares: str  # which shares the formula uses: "base", "current" or "average"

    @property
    def phi_is_affine(self) -> bool:
        return self.name == "Laspeyres"


LASPEYRES = GeneralizedMean("Laspeyres", _identity, _identity, _zero, "base")
PAASCHE = GeneralizedMean("Paasche", _reciprocal, _reciprocal, lambda x: 2.0 / np.asarray(x) ** 3, "current")
TORNQVIST = GeneralizedMean("Törnqvist", np.log, np.exp, np.exp, "average")
GENERALIZED_MEANS = (LASPEYRES, PAASCHE, TORNQVIST)


def laspeyres_inflation(W: Array, rel: Array) -> Array:
    """Each household's Laspeyres inflation: sum_i w_hi * r_i - 1 (W is H x I, rel is I)."""
    return W @ rel - 1


def ces_current_shares(S0: Array, rel: Array, sigma: float = 1.0) -> Array:
    """Current-period shares implied by CES preferences with elasticity of substitution sigma.

    s¹_i ∝ s⁰_i · r_i^(1-σ). σ = 1 (Cobb-Douglas) keeps shares fixed; σ = 0
    (Leontief, fixed quantities) makes Paasche equal Laspeyres. The CE does not
    observe a household in both periods, so current shares have to be modelled.
    rel must be a vector (one comparison period).
    """
    rel = np.asarray(rel, dtype=float)
    if rel.ndim != 1:
        raise ValueError("ces_current_shares needs one period of price relatives (a vector)")
    S1 = np.asarray(S0, dtype=float) * rel ** (1.0 - sigma)
    return S1 / S1.sum(axis=-1, keepdims=True)


def formula_shares(form: GeneralizedMean, S0: Array, S1: Array) -> Array:
    """The share matrix a formula uses: base, current or their average."""
    if form.shares == "base":
        return S0
    if form.shares == "current":
        return S1
    return (S0 + S1) / 2


def generalized_index(S: Array, rel: Array, form: GeneralizedMean) -> Array:
    """φ(S @ g(rel)): one price index (level, not rate) per row of S, per column of rel."""
    return form.phi(S @ form.g(rel))


def household_indexes(S0: Array, rel: Array, sigma: float = 1.0) -> dict[str, Array]:
    """Laspeyres, Paasche, Fisher and Törnqvist index levels for every household (one period)."""
    S1 = ces_current_shares(S0, rel, sigma)
    out = {f.name: generalized_index(formula_shares(f, S0, S1), rel, f) for f in GENERALIZED_MEANS}
    out["Fisher"] = np.sqrt(out["Laspeyres"] * out["Paasche"])
    return out


def weighted_quantile(x: Array, weights: Array, p: float) -> float:
    """Value below which a share p of the total weight lies."""
    order = np.argsort(x)
    cum = np.cumsum(weights[order]) / weights.sum()
    return float(x[order][np.searchsorted(cum, p)])
