"""Bilateral index formulas from prices and quantities, for checking index-number axioms.

Each function takes base and current prices (p0, p1) and quantities (q0, q1),
all 1-D arrays over the same items, and returns the price index P(p0, p1, q0, q1).
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

Array = np.ndarray
IndexFormula = Callable[[Array, Array, Array, Array], float]


def laspeyres(p0: Array, p1: Array, q0: Array, q1: Array) -> float:
    return float(p1 @ q0 / (p0 @ q0))


def paasche(p0: Array, p1: Array, q0: Array, q1: Array) -> float:
    return float(p1 @ q1 / (p0 @ q1))


def fisher(p0: Array, p1: Array, q0: Array, q1: Array) -> float:
    return float(np.sqrt(laspeyres(p0, p1, q0, q1) * paasche(p0, p1, q0, q1)))


def tornqvist(p0: Array, p1: Array, q0: Array, q1: Array) -> float:
    s0 = p0 * q0 / (p0 @ q0)
    s1 = p1 * q1 / (p1 @ q1)
    return float(np.exp(((s0 + s1) / 2) @ np.log(p1 / p0)))


FORMULAS: dict[str, IndexFormula] = {
    "Laspeyres": laspeyres,
    "Paasche": paasche,
    "Fisher": fisher,
    "Törnqvist": tornqvist,
}


def time_reversal_product(f: IndexFormula, p0: Array, p1: Array, q0: Array, q1: Array) -> float:
    """P(0→1) · P(1→0). The time-reversal test requires this to equal 1."""
    return f(p0, p1, q0, q1) * f(p1, p0, q1, q0)
