"""Shared Hypothesis strategies: positive prices, quantities and share matrices."""

from __future__ import annotations

import numpy as np
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays

positive = st.floats(min_value=0.05, max_value=20.0, allow_nan=False, allow_infinity=False)
relative = st.floats(min_value=0.5, max_value=2.0, allow_nan=False, allow_infinity=False)
weight = st.floats(min_value=0.1, max_value=10.0, allow_nan=False, allow_infinity=False)


@st.composite
def price_quantity(draw: st.DrawFn, max_items: int = 8) -> tuple[np.ndarray, ...]:
    """(p0, p1, q0, q1) over the same n items."""
    n = draw(st.integers(min_value=1, max_value=max_items))
    vec = arrays(np.float64, n, elements=positive)
    return draw(vec), draw(vec), draw(vec), draw(vec)


@st.composite
def shares_and_relatives(draw: st.DrawFn, max_h: int = 12, max_i: int = 8) -> tuple[np.ndarray, ...]:
    """(S, rel, mu): H x I row-stochastic shares, I price relatives, H household weights."""
    h = draw(st.integers(min_value=1, max_value=max_h))
    i = draw(st.integers(min_value=1, max_value=max_i))
    raw = draw(arrays(np.float64, (h, i), elements=weight))
    rel = draw(arrays(np.float64, i, elements=relative))
    mu = draw(arrays(np.float64, h, elements=weight))
    return raw / raw.sum(axis=1, keepdims=True), rel, mu
