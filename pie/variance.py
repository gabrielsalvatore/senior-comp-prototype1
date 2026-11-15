"""Standard errors from the BLS balanced repeated replication (BRR) weights."""

from __future__ import annotations

import numpy as np
import pandas as pd

from pie.config import N_REP, REP_COLS


def brr_mean(values: np.ndarray, hh: pd.DataFrame, mask: np.ndarray) -> tuple[float, float]:
    """Weighted mean and BRR standard error.

    BLS formula: var = sum_r (t_r - t)^2 / 44, where t_r is the estimate
    recomputed with replicate weight r.
    """
    v = values[mask]
    est = float(np.average(v, weights=hh.loc[mask, "FINLWT21"]))
    reps = np.array([
        np.average(v, weights=hh.loc[mask, col].clip(lower=0) + 1e-12) for col in REP_COLS
    ])
    se = float(np.sqrt(((reps - est) ** 2).sum() / N_REP))
    return est, se


def replicate_weights(hh: pd.DataFrame) -> np.ndarray:
    """H x 45 matrix: the full-sample weight FINLWT21 followed by the 44 BRR replicates.

    Negative replicate weights are clipped to 0, as in brr_mean.
    """
    return np.column_stack([hh["FINLWT21"].to_numpy(), hh[REP_COLS].clip(lower=0).to_numpy()]).astype(float)


def brr_se(full: np.ndarray, reps: np.ndarray) -> np.ndarray:
    """BRR standard error from a full-sample estimate and its 44 replicate estimates.

    full has any shape; reps has an extra leading axis of length 44.
    """
    return np.sqrt(((reps - full) ** 2).sum(axis=0) / N_REP)
