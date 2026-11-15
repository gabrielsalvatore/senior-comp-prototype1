"""CE loading: missing variables raise; spending is built as documented."""

import numpy as np
import pandas as pd
import pytest

from pie.config import CATEGORIES, CE_VARS
from pie.load import (
    MissingCEVariableError,
    category_spending,
    check_columns,
    household_table,
    read_fmli,
    required_columns,
    shelter_spending,
)


def fmli(n: int = 2, **overrides) -> pd.DataFrame:
    """A minimal FMLI frame with every required column set to 0."""
    df = pd.DataFrame(0.0, index=range(n), columns=required_columns())
    df["NEWID"] = [10 * (k + 1) + 1 for k in range(n)]
    df["CUTENURE"] = 4
    for k, v in overrides.items():
        df[k] = v
    return df


def test_missing_variable_raises_and_lists_it():
    df = fmli().drop(columns=["FDHOMECQ", "WTREP07"])
    with pytest.raises(MissingCEVariableError) as e:
        check_columns(df)
    assert "FDHOMECQ" in str(e.value) and "WTREP07" in str(e.value)
    with pytest.raises(MissingCEVariableError):
        category_spending(df)


def test_complete_frame_passes():
    check_columns(fmli())


def test_spending_sums_quarters_and_clips_refunds():
    df = fmli(FDHOMECQ=[100.0, np.nan], FDHOMEPQ=[50.0, -20.0], GASMOCQ=[10.0, 5.0])
    s = category_spending(df)
    assert list(s.columns) == CATEGORIES
    assert s.loc[0, "Food at home"] == 150.0
    assert s.loc[1, "Food at home"] == 0.0  # blank -> 0, refund clipped to 0
    assert s.loc[0, "Gasoline"] == 10.0


def test_shelter_owner_uses_rental_equivalence():
    df = fmli(3, CUTENURE=[1, 1, 4], RENTEQVX=[1000.0, 0.0, 999.0], OWNDWECQ=[0.0, 700.0, 0.0],
              RENDWECQ=[0.0, 0.0, 2400.0], OTHLODCQ=[10.0, 0.0, 0.0])
    np.testing.assert_allclose(shelter_spending(df), [3000.0 + 10.0, 700.0, 2400.0])


def test_household_table_collapses_interviews():
    df = fmli(2, NEWID=[1231, 1232], FINLWT21=[100.0, 200.0], AGE_REF=[40, 41])
    spend = category_spending(df.assign(FDHOMECQ=[10.0, 20.0]))
    hh, hh_spend = household_table(df, spend)
    assert list(hh.index) == [123]
    assert hh.loc[123, "FINLWT21"] == 150.0
    assert hh.loc[123, "AGE_REF"] == 41
    assert hh_spend.loc[123, "Food at home"] == 30.0


def test_read_fmli_missing_folder(tmp_path):
    with pytest.raises(FileNotFoundError):
        read_fmli(tmp_path)


def test_every_category_has_ce_variables():
    assert set(CE_VARS) | {"Shelter"} == set(CATEGORIES)
