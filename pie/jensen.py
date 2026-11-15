"""The aggregation gap for nonlinear indexes, and its Jensen bound.

For a group with household weights μ (summing to 1) and x_h = Σ_i s_hi g(r_i):

    D = Σ_h μ_h φ(x_h)          democratic mean of household indexes
    Q = φ(Σ_h μ_h x_h)          index of the group's average basket (aggregate first)

If φ'' lies in [m, M] on the range of the x_h, then

    (m/2) · Var_μ(x)  ≤  D − Q  ≤  (M/2) · Var_μ(x).

Laspeyres has φ'' = 0, so D = Q exactly. Proof in docs/theory.md, Theorem 3.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from pie.indexes import GENERALIZED_MEANS, GeneralizedMean, ces_current_shares, formula_shares

Array = np.ndarray


@dataclass(frozen=True)
class GapResult:
    democratic: float  # D, index level
    aggregate_first: float  # Q, index level
    lower: float  # Jensen lower bound on D - Q
    upper: float  # Jensen upper bound on D - Q
    var_x: float  # Var_μ of x_h = g(P_h)

    @property
    def gap(self) -> float:
        return self.democratic - self.aggregate_first


def jensen_gap(S: Array, rel: Array, mu: Array, form: GeneralizedMean) -> GapResult:
    """D, Q and the Jensen bounds for one group (S: H x I shares, rel: I, mu: H weights)."""
    mu = np.asarray(mu, dtype=float) / np.sum(mu)
    x = S @ form.g(rel)
    xbar = float(mu @ x)
    var = float(mu @ (x - xbar) ** 2)
    curvature = form.phi_second(x)
    return GapResult(
        democratic=float(mu @ form.phi(x)),
        aggregate_first=float(form.phi(np.asarray(xbar))),
        lower=0.5 * float(curvature.min()) * var,
        upper=0.5 * float(curvature.max()) * var,
        var_x=var,
    )


def gap_table(
    W: Array,
    rel: Array,
    groups: pd.DataFrame,
    weight: Array,
    sigma: float = 1.0,
    min_size: int = 30,
) -> pd.DataFrame:
    """Aggregation gap D - Q, in percentage points of inflation, for every group and formula.

    W holds base-period shares; current shares come from a CES model with
    elasticity sigma (see pie.indexes.ces_current_shares). Fisher is included
    with no Jensen bound, since it is not a single generalized mean.
    """
    S1 = ces_current_shares(W, rel, sigma)
    rows = []
    for dim in groups.columns:
        for level in sorted(groups[dim].dropna().unique(), key=str):
            if level in ("None", "nan"):
                continue
            mask = (groups[dim] == level).to_numpy()
            if mask.sum() < min_size:
                continue
            mu = weight[mask]
            res = {
                f.name: jensen_gap(formula_shares(f, W, S1)[mask], rel, mu, f) for f in GENERALIZED_MEANS
            }
            for name, r in res.items():
                rows.append(
                    _row(dim, level, mask.sum(), name, r.democratic, r.aggregate_first, r.lower, r.upper)
                )
            mu_n = mu / mu.sum()
            L_h = W[mask] @ rel
            P_h = 1.0 / (S1[mask] @ (1.0 / rel))
            d_f = float(mu_n @ np.sqrt(L_h * P_h))
            q_f = float(np.sqrt(res["Laspeyres"].aggregate_first * res["Paasche"].aggregate_first))
            rows.append(_row(dim, level, mask.sum(), "Fisher", d_f, q_f, np.nan, np.nan))
    return pd.DataFrame(rows)


def _row(dim: str, level: object, n: int, formula: str, d: float, q: float, lo: float, hi: float) -> dict:
    return {
        "dimension": dim,
        "group": level,
        "n": int(n),
        "formula": formula,
        "democratic_pct": 100 * (d - 1),
        "aggregate_first_pct": 100 * (q - 1),
        "gap_pp": 100 * (d - q),
        "bound_lower_pp": 100 * lo,
        "bound_upper_pp": 100 * hi,
    }
