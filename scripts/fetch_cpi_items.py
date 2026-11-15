"""Download monthly CPI-U item indexes from the BLS Public Data API.

Writes data/cpi_items.csv: one row per CPI series, one column per month (YYYY-MM).

    python3 scripts/fetch_cpi_items.py            # 2016-2025, no key (API v1 limits)
    BLS_API_KEY=... python3 scripts/fetch_cpi_items.py --start 2006 --end 2025

The BLS flat files (download.bls.gov) refuse scripted downloads, so this uses the
official API instead. Without a key the API allows 25 series per request, 10 years
per request and 25 requests per day, so the candidate list below fits in one run.

Candidate series are CPI-U, U.S. city average, not seasonally adjusted
(prefix CUUR0000), for every expenditure class (SExx) and the item strata under
it (SExx01, SExx02, ...). Codes that do not exist are simply not returned; the
script keeps whatever BLS confirms. `leaf` marks series with no child item in
the file, so a benchmark can use leaves only and avoid double counting.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
import urllib.request
from pathlib import Path

API_V1 = "https://api.bls.gov/publicAPI/v1/timeseries/data/"
API_V2 = "https://api.bls.gov/publicAPI/v2/timeseries/data/"
PREFIX = "CUUR0000"

# Expenditure class -> highest item-stratum number to try (0 = class only).
# Numbers are padded by one beyond what we expect, since missing codes are harmless.
CLASSES: dict[str, int] = {
    # Food at home, food away, alcohol
    "SEFA": 4, "SEFB": 5, "SEFC": 5, "SEFD": 5, "SEFE": 2, "SEFF": 3, "SEFG": 3,
    "SEFH": 2, "SEFJ": 5, "SEFK": 5, "SEFL": 5, "SEFM": 4, "SEFN": 4, "SEFP": 3,
    "SEFR": 4, "SEFS": 4, "SEFT": 7, "SEFV": 6, "SEFW": 4, "SEFX": 2,
    # Housing
    "SEHA": 1, "SEHB": 3, "SEHC": 2, "SEHD": 1, "SEHE": 3, "SEHF": 3, "SEHG": 3,
    "SEHH": 4, "SEHJ": 4, "SEHK": 3, "SEHL": 5, "SEHM": 3, "SEHN": 4, "SEHP": 5,
    # Apparel
    "SEAA": 5, "SEAB": 2, "SEAC": 5, "SEAD": 2, "SEAE": 4, "SEAF": 2, "SEAG": 3,
    # Transportation
    "SETA": 5, "SETB": 3, "SETC": 3, "SETD": 4, "SETE": 1, "SETF": 4, "SETG": 3,
    # Medical care
    "SEMC": 5, "SEMD": 4, "SEME": 1, "SEMF": 3, "SEMG": 1,
    # Recreation
    "SERA": 7, "SERB": 3, "SERC": 3, "SERD": 3, "SERE": 4, "SERF": 4, "SERG": 3,
    # Education and communication
    "SEEA": 1, "SEEB": 5, "SEEC": 3, "SEED": 5, "SEEE": 5,
    # Other goods and services
    "SEGA": 3, "SEGB": 4, "SEGC": 3, "SEGD": 6, "SEGE": 5,
}


def candidate_codes() -> list[str]:
    codes = []
    for cls, n in CLASSES.items():
        codes.append(cls)
        codes.extend(f"{cls}{k:02d}" for k in range(1, n + 1))
    return codes


def fetch(series: list[str], start: int, end: int, key: str | None) -> dict[str, dict[str, float]]:
    body: dict[str, object] = {"seriesid": series, "startyear": str(start), "endyear": str(end)}
    url = API_V1
    if key:
        body["registrationkey"] = key
        url = API_V2
    req = urllib.request.Request(
        url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        payload = json.load(resp)
    if payload.get("status") != "REQUEST_SUCCEEDED":
        raise RuntimeError(f"BLS API error: {payload.get('message')}")
    out: dict[str, dict[str, float]] = {}
    for s in payload["Results"]["series"]:
        values = {
            f"{d['year']}-{d['period'][1:]}": float(d["value"])
            for d in s["data"]
            if d["period"].startswith("M") and d["period"] != "M13" and d["value"] not in ("-", "")
        }
        if values:
            out[s["seriesID"]] = values
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--start", type=int, default=2016)
    p.add_argument("--end", type=int, default=2025)
    p.add_argument("--out", default=Path(__file__).resolve().parent.parent / "data" / "cpi_items.csv")
    args = p.parse_args()

    key = os.environ.get("BLS_API_KEY")
    per_request, years_per_request = (50, 20) if key else (25, 10)
    if args.end - args.start + 1 > years_per_request:
        sys.exit(f"At most {years_per_request} years per run without changes to this script.")

    ids = [PREFIX + c for c in candidate_codes()]
    data: dict[str, dict[str, float]] = {}
    for i in range(0, len(ids), per_request):
        batch = ids[i : i + per_request]
        data.update(fetch(batch, args.start, args.end, key))
        print(f"  {i + len(batch):4d}/{len(ids)} requested, {len(data)} found", file=sys.stderr)
        time.sleep(1)

    months = sorted({m for v in data.values() for m in v})
    codes = sorted(data)
    item_codes = {c[len(PREFIX):] for c in codes}
    with open(args.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["series_id", "item_code", "expenditure_class", "leaf", *months])
        for sid in codes:
            code = sid[len(PREFIX):]
            cls = code[:4]
            is_class = len(code) == 4
            leaf = not (is_class and any(c.startswith(cls) and len(c) > 4 for c in item_codes))
            w.writerow([sid, code, cls, int(leaf), *(data[sid].get(m, "") for m in months)])
    print(f"Wrote {len(codes)} series x {len(months)} months to {args.out}", file=sys.stderr)


if __name__ == "__main__":
    main()
