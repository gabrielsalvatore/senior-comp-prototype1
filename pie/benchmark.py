"""Benchmarks: equivalent ways to compute household and group price indexes.

    python3 -m pie.benchmark                       # real CPI items, synthetic households
    python3 -m pie.benchmark --ce intrvw23         # real CE households, groups, replicate weights
    python3 -m pie.benchmark --quick               # fewer sizes and repeats

Four experiments, each written to results/benchmark/<name>.csv:

1. constant_factor  A1 (Python loops) vs A2 (one BLAS matrix product). Same
                    O(H·I·T) algorithm; the speedup is a constant factor.
2. scaling          A2 as H, I and T grow one at a time, with log-log slopes
                    compared to the predicted exponent 1 in each dimension.
3. group_order      (A W) R vs A (W R), with A dense and sparse. Dense A turns
                    "aggregate first" into O(G·H·I); sparse A gives O(H·I + G·I·T).
4. density          Dense vs sparse A as the number of groups G (1/density) grows:
                    operation counts favour sparse always, BLAS speed favours dense
                    until A is sparse enough.
5. replicates       The real workload: 45 weight vectors (full + 44 BRR) x
                    democratic/plutocratic x every group, against 3 formulas x
                    T months. Which multiplication order wins depends on T; the
                    crossover is predicted from operation counts and then measured.

Prices are real: item-level CPI-U relatives from data/cpi_items.csv (169 leaf
items, 117 months). Item-level household shares are simulated, because the
CE-to-CPI item concordance is not built yet: with --ce, each household's real
16-category shares are split across that category's items at random. Timing
depends only on the matrix shapes and sparsity, not on the share values.
"""

from __future__ import annotations

import argparse
import gc
import json
import platform
import time
import warnings
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any, TypeVar

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike
from scipy import sparse

from pie.aggregate import aggregate_first, averaging_matrix, household_first, stacked_averaging_matrix
from pie.config import CATEGORIES, CLASS_TO_CATEGORY, DEFAULT_CPI_ITEMS_FILE

warnings.filterwarnings("ignore", message=".*encountered in matmul")

T_ = TypeVar("T_")
Array = np.ndarray
RESULTS_DIR = Path(__file__).resolve().parent.parent / "results" / "benchmark"


# --------------------------------------------------------------------------- timing


@dataclass(frozen=True)
class Timing:
    mean: float
    sd: float
    min: float
    n: int


def time_fn(fn: Callable[[], T_], repeats: int = 7, warmup: int = 1) -> tuple[T_, Timing]:
    """Run fn `warmup` times untimed, then `repeats` times; return the last result and timings."""
    for _ in range(warmup):
        fn()
    times = []
    res: Any = None
    gc_was_enabled = gc.isenabled()
    gc.disable()
    try:
        for _ in range(repeats):
            t = time.perf_counter()
            res = fn()
            times.append(time.perf_counter() - t)
    finally:
        if gc_was_enabled:
            gc.enable()
    a = np.array(times)
    return res, Timing(float(a.mean()), float(a.std(ddof=1)) if len(a) > 1 else 0.0, float(a.min()), len(a))


def loglog_slope(sizes: ArrayLike, times: ArrayLike) -> float:
    """Least-squares slope of log(time) on log(size): the empirical exponent."""
    x, y = np.log(np.asarray(sizes, dtype=float)), np.log(np.asarray(times, dtype=float))
    return float(np.polyfit(x, y, 1)[0])


# --------------------------------------------------------------------------- inputs


def item_category(code: str) -> str:
    """The 16-category bucket of a CPI item code (longest matching class prefix)."""
    prefix = max((p for p in CLASS_TO_CATEGORY if code.startswith(p)), key=len)
    return CLASS_TO_CATEGORY[prefix]


def take_items(R: Array, n_items: int, n_months: int, rng: np.random.Generator) -> Array:
    """n_items x n_months slice of the real relatives; items beyond the real count are resampled rows."""
    if n_months > R.shape[1]:
        raise ValueError(f"only {R.shape[1]} months of CPI data")
    if n_items <= R.shape[0]:
        rows = np.arange(n_items)
    else:
        rows = np.concatenate([np.arange(R.shape[0]), rng.integers(0, R.shape[0], n_items - R.shape[0])])
    return np.ascontiguousarray(R[rows, :n_months])


def random_shares(n_households: int, n_items: int, rng: np.random.Generator) -> Array:
    """Dirichlet(1) spending shares, one row per household."""
    S = rng.gamma(1.0, size=(n_households, n_items))
    return S / S.sum(axis=1, keepdims=True)


def expand_category_shares(W16: Array, item_codes: Sequence[str], rng: np.random.Generator) -> Array:
    """Split each household's 16-category shares across that category's CPI items at random."""
    cats = np.array([CATEGORIES.index(item_category(c)) for c in item_codes])
    split = rng.gamma(1.0, size=(W16.shape[0], len(item_codes)))
    totals = np.zeros((W16.shape[0], len(CATEGORIES)))
    np.add.at(totals.T, cats, split.T)
    return W16[:, cats] * split / totals[:, cats]


def resample_rows(X: Array, n: int, rng: np.random.Generator) -> Array:
    return X[:n] if n <= len(X) else X[rng.integers(0, len(X), n)]


def price_columns(R: Array) -> Array:
    """[R, 1/R, ln R]: the g(r) transforms for Laspeyres, Paasche and Törnqvist, side by side."""
    return np.hstack([R, 1.0 / R, np.log(R)])


# --------------------------------------------------------------------------- algorithms


def naive_loops(W: Array, R: Array) -> list[list[float]]:
    """A1: pure Python triple loop."""
    Wl, Rl = W.tolist(), R.tolist()
    n_items, n_months = len(Rl), len(Rl[0])
    return [
        [sum(Wl[h][i] * Rl[i][m] for i in range(n_items)) - 1 for m in range(n_months)]
        for h in range(len(Wl))
    ]


def matrix_product(W: Array, R: Array) -> Array:
    """A2: one dense BLAS product."""
    return W @ R - 1


def nnz(A: Any) -> int:
    return int(A.nnz) if sparse.issparse(A) else int(A.size)


def matrix_bytes(A: Any) -> int:
    if sparse.issparse(A):
        return int(A.data.nbytes + A.indices.nbytes + A.indptr.nbytes)
    return int(A.nbytes)


def predicted_ops(order: str, n_rows: int, n_nonzero: int, H: int, I: int, C: int) -> int:
    """Multiply-adds for (A W) X ("left") or A (W X) ("right"); A has n_rows rows and n_nonzero entries."""
    if order == "left":
        return n_nonzero * I + n_rows * I * C
    return H * I * C + n_nonzero * C


# --------------------------------------------------------------------------- experiments


def exp_constant_factor(R: Array, rng: np.random.Generator, quick: bool) -> pd.DataFrame:
    I, T = R.shape[0], 12
    sizes = [100, 200, 400] if quick else [100, 200, 400, 800, 1600]
    rows = []
    for H in sizes:
        W, X = random_shares(H, I, rng), take_items(R, I, T, rng)
        out1, t1 = time_fn(partial(naive_loops, W, X), repeats=3, warmup=0)
        out2, t2 = time_fn(partial(matrix_product, W, X), repeats=7)
        err = float(np.abs(np.asarray(out1) - out2).max())
        for alg, t in (("A1 loops", t1), ("A2 BLAS", t2)):
            rows.append(dict(algorithm=alg, H=H, I=I, T=T, mean_s=t.mean, sd_s=t.sd, min_s=t.min,
                             n=t.n, max_abs_diff=err))
    return pd.DataFrame(rows)


def exp_scaling(R: Array, rng: np.random.Generator, quick: bool) -> pd.DataFrame:
    base = dict(H=10_000, I=R.shape[0], T=60)
    grid = {
        "H": [2_500, 5_000, 10_000, 20_000, 40_000]
        if quick
        else [2_500, 5_000, 10_000, 20_000, 40_000, 80_000, 160_000],
        "I": [42, 84, 169, 338] if quick else [21, 42, 84, 169, 338, 676, 1352],
        "T": [12, 24, 48, 96] if quick else [6, 12, 24, 48, 96, 117],
    }
    W_full = random_shares(max(grid["H"]), max(grid["I"]), rng)
    rows = []
    for dim, values in grid.items():
        for v in values:
            size = {**base, dim: v}
            W = np.ascontiguousarray(W_full[: size["H"], : size["I"]])
            X = take_items(R, size["I"], size["T"], rng)
            _, t = time_fn(partial(matrix_product, W, X), repeats=5 if quick else 9)
            ops = size["H"] * size["I"] * size["T"]
            rows.append(dict(varied=dim, **size, ops=ops, mean_s=t.mean, sd_s=t.sd, min_s=t.min, n=t.n,
                             gflops=2 * ops / t.min / 1e9))
    return pd.DataFrame(rows)


def exp_group_order(
    R: Array, W: Array, labels: Array, weight: Array, rng: np.random.Generator, quick: bool
) -> pd.DataFrame:
    """(A W) R vs A (W R), dense vs sparse A, as H grows (G fixed by the labels)."""
    I, T = W.shape[1], 12
    X = take_items(R, I, T, rng)
    sizes = [2_500, 10_000, 40_000] if quick else [2_500, 5_000, 10_000, 20_000, 40_000, 80_000]
    rows = []
    for H in sizes:
        idx = np.arange(H) if len(W) >= H else rng.integers(0, len(W), H)
        Wh, lab, wt = np.ascontiguousarray(W[idx]), labels[idx], weight[idx]
        ref = None
        for storage in ("sparse", "dense"):
            _, A = averaging_matrix(lab, wt, dense=(storage == "dense"))
            for order, fn in (("left", aggregate_first), ("right", household_first)):
                out, t = time_fn(partial(fn, A, Wh, X), repeats=5 if quick else 9)
                ref = out if ref is None else ref
                rows.append(dict(
                    storage=storage, order=order, H=H, I=I, T=T, G=A.shape[0],
                    nnz=nnz(A), A_bytes=matrix_bytes(A),
                    predicted_ops=predicted_ops(order, A.shape[0], nnz(A), H, I, T),
                    mean_s=t.mean, sd_s=t.sd, min_s=t.min, n=t.n,
                    max_abs_diff=float(np.abs(out - ref).max()),
                ))
    return pd.DataFrame(rows)


def exp_density(R: Array, rng: np.random.Generator, quick: bool) -> pd.DataFrame:
    """Dense vs sparse A as the number of groups G grows (density of A is 1/G), H fixed."""
    H, I, T = 10_000, R.shape[0], 12
    W, X = random_shares(H, I, rng), take_items(R, I, T, rng)
    weight = rng.lognormal(8, 0.5, H)
    groups = [2, 5, 20, 80, 320] if quick else [2, 5, 10, 20, 40, 80, 160, 320, 640, 1280]
    rows = []
    for G in groups:
        labels = rng.integers(0, G, H)
        for storage in ("sparse", "dense"):
            _, A = averaging_matrix(labels, weight, dense=(storage == "dense"))
            for order, fn in (("left", aggregate_first), ("right", household_first)):
                _, t = time_fn(partial(fn, A, W, X), repeats=5 if quick else 9)
                rows.append(dict(
                    storage=storage, order=order, G=A.shape[0], H=H, I=I, T=T, nnz=nnz(A),
                    A_bytes=matrix_bytes(A), predicted_ops=predicted_ops(order, A.shape[0], nnz(A), H, I, T),
                    mean_s=t.mean, sd_s=t.sd, min_s=t.min, n=t.n,
                ))
    return pd.DataFrame(rows)


def exp_replicates(
    R: Array, W: Array, label_columns: list[Array], weights: Array, rng: np.random.Generator, quick: bool
) -> tuple[pd.DataFrame, dict]:
    """The replicate-weight x sensitivity-grid workload, as the number of months T grows."""
    H, I = W.shape
    _, A = stacked_averaging_matrix(label_columns, weights)
    _, A_dense = stacked_averaging_matrix(label_columns, weights, dense=True)
    months = [1, 3, 6, 12, 24, 48, 96] if quick else [1, 2, 3, 6, 12, 18, 24, 36, 48, 60, 72, 96, 117]
    rows = []
    for T in months:
        X = price_columns(take_items(R, I, T, rng))  # I x 3T
        C = X.shape[1]
        ref = None
        for storage, AA in (("sparse", A), ("dense", A_dense)):
            for order, fn in (("left", aggregate_first), ("right", household_first)):
                out, t = time_fn(partial(fn, AA, W, X), repeats=3 if quick else 7)
                ref = out if ref is None else ref
                rows.append(dict(
                    storage=storage, order=order, T=T, C=C, H=H, I=I, rows=A.shape[0], nnz=nnz(AA),
                    predicted_ops=predicted_ops(order, A.shape[0], nnz(AA), H, I, C),
                    mean_s=t.mean, sd_s=t.sd, min_s=t.min, n=t.n,
                    max_abs_diff=float(np.abs(out - ref).max()),
                ))
    df = pd.DataFrame(rows)

    # Calibrate a per-operation cost for the dense (BLAS) and sparse kernels separately.
    X = price_columns(take_items(R, I, 48, rng))
    Y = W @ X
    _, t_dense = time_fn(lambda: W @ X, repeats=7)
    _, t_sparse = time_fn(lambda: A @ Y, repeats=7)
    c_dense = t_dense.min / (H * I * X.shape[1])
    c_sparse = t_sparse.min / (nnz(A) * X.shape[1])
    info = dict(
        H=H, I=I, weight_vectors=weights.shape[1], dimensions=len(label_columns), rows=A.shape[0],
        nnz=nnz(A), sec_per_dense_op=c_dense, sec_per_sparse_op=c_sparse,
        crossover_C_ops=crossover_columns(nnz(A), A.shape[0], H, I, 1.0, 1.0),
        crossover_C_calibrated=crossover_columns(nnz(A), A.shape[0], H, I, c_dense, c_sparse),
        crossover_C_measured=measured_crossover(df[df.storage == "sparse"]),
        dense_crossover_C_ops=crossover_columns(A.shape[0] * H, A.shape[0], H, I, 1.0, 1.0),
        dense_crossover_C_measured=measured_crossover(df[df.storage == "dense"]),
        dense_over_sparse_density_breakeven=c_sparse / c_dense,
    )
    return df, info


def crossover_columns(n_nonzero: int, n_rows: int, H: int, I: int, c_dense: float, c_sparse: float) -> float:
    """Number of price columns C above which (A W) X beats A (W X), sparse A.

    left  = c_s·nnz·I + c_d·rows·I·C
    right = c_d·H·I·C + c_s·nnz·C
    With c_d = c_s = 1 this is the pure operation count: C* = nnz·I / (H·I + nnz − rows·I).
    """
    denom = c_dense * H * I + c_sparse * n_nonzero - c_dense * n_rows * I
    return float("inf") if denom <= 0 else c_sparse * n_nonzero * I / denom


def measured_crossover(df: pd.DataFrame) -> float:
    """C where left/right timing ratio crosses 1 (log-linear interpolation), or nan."""
    piv = df.pivot_table(index="C", columns="order", values="min_s")
    ratio = np.log(piv["left"] / piv["right"])
    C = piv.index.to_numpy(dtype=float)
    for k in range(len(C) - 1):
        if ratio.iloc[k] > 0 >= ratio.iloc[k + 1]:
            f = ratio.iloc[k] / (ratio.iloc[k] - ratio.iloc[k + 1])
            return float(np.exp(np.log(C[k]) + f * (np.log(C[k + 1]) - np.log(C[k]))))
    return float("nan")


# --------------------------------------------------------------------------- driver


def households(ce_dir: str | None, item_codes: Sequence[str], rng: np.random.Generator) -> dict:
    """Item-level shares, group labels and weight matrix: from the CE if given, else synthetic."""
    if ce_dir:
        from pie.groups import label_groups
        from pie.load import load_households
        from pie.variance import replicate_weights
        from pie.weights import spending_shares

        _, hh, spend = load_households(ce_dir)
        hh, shares = spending_shares(hh, spend)
        groups = label_groups(hh)
        reps = replicate_weights(hh)  # H x 45
        plutocratic = reps * hh["TOTAL_SPEND"].to_numpy()[:, None]
        return dict(
            source=f"CE Interview files ({Path(ce_dir).name})",
            W=expand_category_shares(shares.to_numpy(), item_codes, rng),
            labels={c: groups[c].to_numpy(dtype=object) for c in groups.columns},
            weights=np.hstack([reps, plutocratic]),
        )
    H = 10_000
    sizes = {"Area": 2, "Income quintile": 5, "Household type": 5, "Age of reference person": 3,
             "Housing tenure": 3}
    w = rng.lognormal(8, 0.5, size=(H, 45))
    return dict(
        source="synthetic (10,000 households; pass --ce for the real survey)",
        W=random_shares(H, len(item_codes), rng),
        labels={k: rng.integers(0, g, H).astype(object) for k, g in sizes.items()},
        weights=np.hstack([w, w * rng.lognormal(10, 0.7, size=(H, 1))]),
    )


def machine_info() -> dict:
    return dict(
        platform=platform.platform(),
        processor=platform.processor(),
        python=platform.python_version(),
        numpy=np.__version__,
    )


def main(argv: list[str] | None = None) -> None:
    from pie.cpi import load_item_relatives

    p = argparse.ArgumentParser(description="Benchmark household and group index algorithms.")
    p.add_argument("--ce", help="CE Interview folder (e.g. intrvw23); synthetic households if omitted")
    p.add_argument("--cpi-items", default=DEFAULT_CPI_ITEMS_FILE, help="item-level CPI file")
    p.add_argument("--out", default=RESULTS_DIR, type=Path, help="output folder")
    p.add_argument("--quick", action="store_true", help="fewer sizes and repeats")
    p.add_argument("--only", nargs="*", help="run only these experiments")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)

    rng = np.random.default_rng(args.seed)
    codes, months, R = load_item_relatives(args.cpi_items)
    print(f"CPI: {len(codes)} items x {len(months)} months ({months[0]} to {months[-1]})")
    hh = households(args.ce, codes, rng)
    print(f"Households: {hh['W'].shape[0]:,} from {hh['source']}")
    args.out.mkdir(parents=True, exist_ok=True)
    def run(name):
        return (not args.only or name in args.only)
    info: dict[str, Any] = dict(machine=machine_info(), cpi_items=len(codes), months=len(months),
                                households=hh["source"], quick=args.quick, seed=args.seed)

    if run("constant_factor"):
        df = exp_constant_factor(R, rng, args.quick)
        df.to_csv(args.out / "constant_factor.csv", index=False)
        piv = df.pivot_table(index="H", columns="algorithm", values="min_s")
        info["constant_factor"] = dict(
            slope_A1=loglog_slope(piv.index, piv["A1 loops"]),
            slope_A2=loglog_slope(piv.index, piv["A2 BLAS"]),
            speedup=(piv["A1 loops"] / piv["A2 BLAS"]).round(0).to_dict(),
        )
        print("1. constant_factor", info["constant_factor"])

    if run("scaling"):
        df = exp_scaling(R, rng, args.quick)
        df.to_csv(args.out / "scaling.csv", index=False)
        info["scaling"] = {
            dim: dict(slope=loglog_slope(g[dim], g["min_s"]), slope_upper_half=loglog_slope(
                g[dim].iloc[len(g) // 2:], g["min_s"].iloc[len(g) // 2:]))
            for dim, g in df.groupby("varied")
        }
        print("2. scaling", info["scaling"])

    if run("group_order"):
        lab = hh["labels"]["Income quintile"]
        df = exp_group_order(R, hh["W"], lab, hh["weights"][:, 0], rng, args.quick)
        df.to_csv(args.out / "group_order.csv", index=False)
        info["group_order"] = {
            f"{s} {o}": loglog_slope(g["H"], g["min_s"]) for (s, o), g in df.groupby(["storage", "order"])
        }
        print("3. group_order slopes in H", info["group_order"])

    if run("density"):
        df = exp_density(R, rng, args.quick)
        df.to_csv(args.out / "density.csv", index=False)
        piv = df.pivot_table(index="G", columns=["storage", "order"], values="min_s")
        info["density"] = dict(
            fastest=[f"G={g}: {piv.loc[g].idxmin()[0]} {piv.loc[g].idxmin()[1]}" for g in piv.index],
            dense_over_sparse_left={
                int(g): float(v) for g, v in (piv["dense", "left"] / piv["sparse", "left"]).items()
            },
        )
        print("density", info["density"])

    if run("replicates"):
        df, rep = exp_replicates(R, hh["W"], list(hh["labels"].values()), hh["weights"], rng, args.quick)
        df.to_csv(args.out / "replicates.csv", index=False)
        info["replicates"] = rep
        print("4. replicates", rep)

    (args.out / "summary.json").write_text(json.dumps(info, indent=2, default=float))
    print(f"Results in {args.out}")


if __name__ == "__main__":
    main()
