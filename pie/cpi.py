"""Load CPI price levels from a file and turn them into price relatives."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from pie.config import DEFAULT_CPI_FILE, DEFAULT_CPI_ITEMS_FILE


def load_cpi(path: str | Path = DEFAULT_CPI_FILE) -> pd.DataFrame:
    """Read a CPI table: one row per category, one column per date (YYYY-MM).

    Raises ValueError if the file has no category column or no date columns.
    """
    cpi = pd.read_csv(path)
    if "category" not in cpi.columns:
        raise ValueError(f"{path}: missing required 'category' column")
    cpi = cpi.set_index("category")
    if not date_columns(cpi):
        raise ValueError(f"{path}: no date columns (expected names like 2021-06)")
    return cpi


def date_columns(cpi: pd.DataFrame) -> list[str]:
    """Columns that look like YYYY-MM dates."""
    return [c for c in cpi.columns if len(c) == 7 and c[4] == "-" and c.replace("-", "").isdigit()]


def relatives(cpi: pd.DataFrame, categories: list[str], start: str, end: str) -> np.ndarray:
    """Price relative p_end / p_start for each category, in the given order.

    Raises KeyError naming any category or date not in the CPI table.
    """
    missing_cats = [c for c in categories if c not in cpi.index]
    if missing_cats:
        raise KeyError(f"CPI table has no rows for: {missing_cats}")
    for d in (start, end):
        if d not in cpi.columns:
            raise KeyError(f"CPI table has no column for date {d}")
    sub = cpi.loc[categories]
    return sub[end].to_numpy(dtype=float) / sub[start].to_numpy(dtype=float)


def headline_inflation(cpi: pd.DataFrame, start: str, end: str, row: str = "All items") -> float:
    """Official inflation over the window, from the all-items row."""
    p0, p1 = cpi.loc[row, [start, end]].to_numpy(dtype=float)
    return float(p1 / p0 - 1)


def load_item_relatives(
    path: str | Path = DEFAULT_CPI_ITEMS_FILE,
    end: str = "2025-09",
    leaves_only: bool = True,
) -> tuple[list[str], list[str], np.ndarray]:
    """Monthly item-level CPI as an I x T matrix of price relatives P_t / P_first.

    Reads data/cpi_items.csv (written by scripts/fetch_cpi_items.py). Keeps leaf
    series (no child item in the file, so nothing is counted twice) observed in
    every month up to `end`. The default end stops before October 2025, when the
    federal shutdown halted CPI collection. Returns (item codes, months, R).
    """
    df = pd.read_csv(path)
    for col in ("item_code", "leaf"):
        if col not in df.columns:
            raise ValueError(f"{path}: missing required '{col}' column")
    months = [c for c in date_columns(df.set_index("item_code")) if c <= end]
    if leaves_only:
        df = df[df["leaf"] == 1]
    df = df[df[months].notna().all(axis=1)]
    levels = df[months].to_numpy(dtype=float)
    return df["item_code"].tolist(), months, levels / levels[:, :1]
