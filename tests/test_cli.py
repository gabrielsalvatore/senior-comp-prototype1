"""End-to-end: the report runs on a small synthetic CE folder."""

import numpy as np

from pie.cli import main
from pie.load import required_columns


def test_report_runs_on_synthetic_ce(tmp_path, capsys):
    rng = np.random.default_rng(0)
    n = 400
    cols = required_columns()
    data = {c: rng.uniform(0, 500, n) for c in cols}
    data.update(
        NEWID=np.arange(n) * 10 + 1, FINLWT21=rng.uniform(1e3, 3e4, n), FINCBTXM=rng.uniform(5e3, 2e5, n),
        FAM_SIZE=rng.integers(1, 6, n), AGE_REF=rng.integers(20, 90, n), SEX_REF=rng.integers(1, 3, n),
        FAM_TYPE=rng.integers(1, 9, n), BLS_URBN=rng.choice([1, 2], n), CUTENURE=rng.choice([1, 2, 4], n),
        REGION=rng.integers(1, 5, n),
    )
    for c in cols:
        if c.startswith("WTREP"):
            data[c] = data["FINLWT21"] * rng.uniform(0.5, 1.5, n)
    import pandas as pd

    (tmp_path / "intrvw").mkdir()
    pd.DataFrame(data).to_csv(tmp_path / "intrvw" / "fmli232.csv", index=False)
    main([str(tmp_path / "intrvw"), "--quick"])
    out = capsys.readouterr().out
    assert "Official CPI-U" in out
    assert "Jensen gap" in out
    assert "Rural" in out
