"""CPI file loading and price relatives."""

import numpy as np
import pandas as pd
import pytest

from pie.config import CATEGORIES
from pie.cpi import headline_inflation, load_cpi, load_item_relatives, relatives


@pytest.fixture
def cpi_file(tmp_path):
    p = tmp_path / "cpi.csv"
    pd.DataFrame({
        "category": ["All items", "Food"], "series_id": ["A", "F"],
        "2020-01": [100.0, 200.0], "2021-01": [110.0, 250.0],
    }).to_csv(p, index=False)
    return p


def test_relatives_by_hand(cpi_file):
    cpi = load_cpi(cpi_file)
    np.testing.assert_allclose(relatives(cpi, ["Food"], "2020-01", "2021-01"), [1.25])
    assert headline_inflation(cpi, "2020-01", "2021-01") == pytest.approx(0.10)


def test_missing_category_column(tmp_path):
    p = tmp_path / "bad.csv"
    pd.DataFrame({"name": ["x"], "2020-01": [1.0]}).to_csv(p, index=False)
    with pytest.raises(ValueError, match="category"):
        load_cpi(p)


def test_no_date_columns(tmp_path):
    p = tmp_path / "bad.csv"
    pd.DataFrame({"category": ["x"], "value": [1.0]}).to_csv(p, index=False)
    with pytest.raises(ValueError, match="date"):
        load_cpi(p)


def test_unknown_category_or_date(cpi_file):
    cpi = load_cpi(cpi_file)
    with pytest.raises(KeyError, match="Rent"):
        relatives(cpi, ["Rent"], "2020-01", "2021-01")
    with pytest.raises(KeyError, match="2019-01"):
        relatives(cpi, ["Food"], "2019-01", "2021-01")


def test_shipped_cpi_file_covers_every_category():
    cpi = load_cpi()
    rel = relatives(cpi, CATEGORIES, "2021-06", "2022-06")
    assert rel.shape == (len(CATEGORIES),)
    assert (rel > 0.8).all() and (rel < 1.6).all()


def test_item_relatives_keep_complete_leaves(tmp_path):
    p = tmp_path / "items.csv"
    pd.DataFrame({
        "series_id": ["CUUR0000SEFA", "CUUR0000SEFA01", "CUUR0000SEFB01", "CUUR0000SEFC01"],
        "item_code": ["SEFA", "SEFA01", "SEFB01", "SEFC01"],
        "expenditure_class": ["SEFA", "SEFA", "SEFB", "SEFC"],
        "leaf": [0, 1, 1, 1],
        "2020-01": [100.0, 50.0, 10.0, 7.0],
        "2020-02": [110.0, 55.0, 12.0, None],
        "2020-03": [120.0, 60.0, 15.0, 9.0],
    }).to_csv(p, index=False)
    codes, months, R = load_item_relatives(p, end="2020-03")
    assert codes == ["SEFA01", "SEFB01"]  # SEFA is not a leaf; SEFC01 has a gap
    assert months == ["2020-01", "2020-02", "2020-03"]
    np.testing.assert_allclose(R, [[1.0, 1.1, 1.2], [1.0, 1.2, 1.5]])
    codes, _, _ = load_item_relatives(p, end="2020-01")
    assert "SEFC01" in codes  # complete if we stop before the gap


def test_shipped_item_file():
    codes, months, R = load_item_relatives()
    assert len(codes) >= 150 and len(months) >= 100
    np.testing.assert_allclose(R[:, 0], 1.0)
