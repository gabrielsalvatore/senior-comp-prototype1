"""Command-line report: python -m pie path/to/intrvw23 [--quick] [--cpi FILE]."""

from __future__ import annotations

import argparse
import time
import warnings
from functools import partial

import numpy as np

from pie import benchmark
from pie.aggregate import aggregate_first, averaging_matrix, basket_effect, household_first
from pie.config import CATEGORIES, DEFAULT_CPI_FILE, N_REP
from pie.cpi import headline_inflation, load_cpi, load_item_relatives, relatives
from pie.groups import label_groups
from pie.indexes import laspeyres_inflation, weighted_quantile
from pie.jensen import gap_table
from pie.load import load_households
from pie.variance import brr_mean
from pie.weights import group_mean_shares, plutocratic_weights, spending_shares

# Apple's Accelerate BLAS raises spurious matmul warnings on M-series Macs.
warnings.filterwarnings("ignore", message=".*encountered in matmul")

PEAK = ("2021-06", "2022-06")        # peak inflation year
CUMULATIVE = ("2019-12", "2023-12")  # whole surge
MIN_GROUP_SIZE = 30


def hr(title: str = "") -> None:
    print("\n" + "=" * 72)
    if title:
        print(title)
        print("=" * 72)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Household inflation from CE Interview microdata.")
    p.add_argument("ce_dir", help="folder with the CE Interview files (e.g. intrvw23)")
    p.add_argument("--quick", action="store_true", help="skip the timing section")
    p.add_argument("--cpi", default=DEFAULT_CPI_FILE, help="CPI price-level CSV")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    # DEMO 1) read data/cpi_u.csv: one row per category, one column per date
    cpi = load_cpi(args.cpi)

    hr("PIE: household inflation from Consumer Expenditure Survey microdata")
    t0 = time.perf_counter()
    # DEMO 2) read all fmli*.csv: 18,871 interviews -> 10,344 households (CUID = NEWID // 10)
    df, hh, hh_spend = load_households(args.ce_dir)
    # DEMO 3) spending / total -> shares, each row sums to 1 (zero-spending households dropped)
    hh, shares = spending_shares(hh, hh_spend)
    # DEMO 4) W = H x I matrix: 10,344 households x 16 categories
    W = shares.to_numpy()                                    # H x I weight matrix
    print(f"  Loaded {len(df):,} household-quarter interviews -> {len(hh):,} households")
    print(f"  Spending weights: {W.shape[0]:,} households x {W.shape[1]} CPI categories "
          f"({time.perf_counter() - t0:.2f}s)")

    # DEMO 5) price change per category = price_end / price_start (gas: 430.142 / 268.979 = 1.599)
    rel_peak = relatives(cpi, CATEGORIES, *PEAK)
    rel_cum = relatives(cpi, CATEGORIES, *CUMULATIVE)
    cpi_peak = headline_inflation(cpi, *PEAK)
    cpi_cum = headline_inflation(cpi, *CUMULATIVE)
    # DEMO 6) W @ rel - 1: (H x 16) @ (16) -> every household's inflation in ONE multiply
    pi_peak = laspeyres_inflation(W, rel_peak)
    pi_cum = laspeyres_inflation(W, rel_cum)
    w = hh["FINLWT21"].to_numpy()

    hr("1. Every household gets its own inflation rate (peak year, Jun 2021 -> Jun 2022)")
    print(f"  Official CPI-U:                        {cpi_peak:6.1%}")
    print(f"  Households, 10th percentile:           {weighted_quantile(pi_peak, w, .10):6.1%}")
    print(f"  Households, median:                    {weighted_quantile(pi_peak, w, .50):6.1%}")
    print(f"  Households, 90th percentile:           {weighted_quantile(pi_peak, w, .90):6.1%}")
    agg_w = plutocratic_weights(W, w, hh["TOTAL_SPEND"].to_numpy())
    print(f"  Rebuilt aggregate (CPI-style weights): {agg_w @ rel_peak - 1:6.1%}   <- sanity check vs CPI-U")

    hr(f"2. Group comparison: mean household inflation, 95% CI from {N_REP} replicate weights")
    groups = label_groups(hh)
    print(f"  {'Group':<26}{'n':>6}{'Jun21-Jun22':>17}{'Dec19-Dec23':>18}")
    print(f"  {'Official CPI-U':<26}{'':>6}  {cpi_peak:6.2%}{'':>11}{cpi_cum:6.2%}")
    for dim in groups.columns:
        print(f"  -- {dim}")
        for level in sorted(groups[dim].dropna().unique(), key=str):
            if level in ("None", "nan"):
                continue
            mask = (groups[dim] == level).to_numpy()
            if mask.sum() < MIN_GROUP_SIZE:
                continue
            # DEMO 7) weighted group mean + SE from 44 replicate weights (simple loop) -> 95% CI
            e1, s1 = brr_mean(pi_peak, hh, mask)
            e2, s2 = brr_mean(pi_cum, hh, mask)
            print(f"  {level:<26}{mask.sum():>6,}  {e1:6.2%} ±{196*s1:4.2f}pp   {e2:6.2%} ±{196*s2:4.2f}pp")

    hr("3. What drives the rural-urban gap? (basket effect by category, peak year)")
    area = groups["Area"]
    if area.notna().any():
        rural, urban = (area == "Rural").to_numpy(), (area == "Urban").to_numpy()
        wr, wu = group_mean_shares(W, rural, w), group_mean_shares(W, urban, w)
        contrib = basket_effect(wr, wu, rel_peak)
        print(f"  Rural minus urban (basket effect): {contrib.sum()*100:+.2f} pp. Largest contributions:")
        for i in np.argsort(-np.abs(contrib))[:5]:
            print(f"    {CATEGORIES[i]:<24} share {wr[i]:5.1%} vs {wu[i]:5.1%}   "
                  f"price {rel_peak[i]-1:+6.1%}   -> {contrib[i]*100:+.2f} pp")

    hr("4. Aggregate first vs household first: the Jensen gap (peak year)")
    print("  D = mean of household indexes; Q = index of the group's average basket (aggregate first).")
    print("  Laspeyres: D = Q exactly. Paasche/Törnqvist: 0 <= D - Q, inside the Jensen bound.")
    print("  Current-period shares from Cobb-Douglas (sigma = 1). Gaps in percentage points.\n")
    gaps = gap_table(W, rel_peak, groups, w, sigma=1.0, min_size=MIN_GROUP_SIZE)
    wide = gaps.pivot_table(index=["dimension", "group"], columns="formula", sort=False,
                            values=["gap_pp", "bound_lower_pp", "bound_upper_pp"])
    print(f"  {'Group':<26}{'Törnqvist gap':>14}{'bound':>18}{'Paasche gap':>13}{'bound':>18}")
    for (_dim, level), r in wide.iterrows():
        tq = f"[{r['bound_lower_pp', 'Törnqvist']:.3f}, {r['bound_upper_pp', 'Törnqvist']:.3f}]"
        pa = f"[{r['bound_lower_pp', 'Paasche']:.3f}, {r['bound_upper_pp', 'Paasche']:.3f}]"
        tg, pg = r["gap_pp", "Törnqvist"], r["gap_pp", "Paasche"]
        print(f"  {level!s:<26}{tg:>14.3f}{tq:>18}{pg:>13.3f}{pa:>18}")
    worst = gaps.loc[gaps.formula != "Laspeyres", "gap_pp"].abs().max()
    print(f"\n  Largest gap: {worst:.3f} pp. Compare the 95% CI half-widths in section 2.")

    if not args.quick:
        hr("5. Same numbers, different algorithms (real item-level CPI prices)")
        codes, _, R_items = load_item_relatives()
        rng = np.random.default_rng(0)
        W_items = benchmark.expand_category_shares(W, codes, rng)
        R12 = R_items[:, :12]
        sub_h = 500
        _, t1 = benchmark.time_fn(partial(benchmark.naive_loops, W_items[:sub_h], R12), repeats=1, warmup=0)
        _, t2 = benchmark.time_fn(partial(benchmark.matrix_product, W_items, R12))
        per_h1, per_h2 = t1.min / sub_h, t2.min / len(W_items)
        print(f"  {len(W_items):,} households x {len(codes)} CPI items x 12 months")
        print(f"  A1 Python loops   {per_h1 * 1e6:9.1f} µs per household")
        print(f"  A2 BLAS product   {per_h2 * 1e6:9.3f} µs per household   "
              f"({per_h1 / per_h2:,.0f}x faster, same O(H·I·T))")
        _, A_sp = averaging_matrix(groups["Income quintile"].to_numpy(dtype=object), w)
        _, A_de = averaging_matrix(groups["Income quintile"].to_numpy(dtype=object), w, dense=True)
        for name, A in (("sparse A", A_sp), ("dense A", A_de)):
            _, tl = benchmark.time_fn(partial(aggregate_first, A, W_items, R12))
            _, tr = benchmark.time_fn(partial(household_first, A, W_items, R12))
            print(f"  {name:<9} (A W) R {tl.min * 1e3:7.2f} ms    A (W R) {tr.min * 1e3:7.2f} ms")
        print("  Full study (scaling, replicate weights, crossover): python3 -m pie.benchmark --ce DIR")

    hr()
    print("  Prototype: 2023 spending shares, 16 categories, national prices.")
    print("  Theory and proofs: docs/theory.md. Benchmarks: results/benchmark/.")
    print("  Next: 2016/2019 base years, ~250 CPI items via the BLS concordance,")
    print("  regional prices, regression with replicate-weight standard errors.")


if __name__ == "__main__":
    main()
