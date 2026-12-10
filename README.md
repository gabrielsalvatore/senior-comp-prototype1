# Who Bore the Inflation Surge? — Senior Comp Prototype

Computational artifact for Gabriel Saccoccio's combined Computer Science and Economics senior comprehensive project at Allegheny College (CMPSC 600, Fall 2026).

The prototype calculates a personal inflation rate for every household in the U.S. Bureau of Labor Statistics Consumer Expenditure Survey (CE). It then compares groups of households, with confidence intervals from the survey's replicate weights, and benchmarks three algorithms that compute the same numbers.

## Research question

How did the inflation experienced by U.S. households differ across socioeconomic characteristics, and did those differences change from before COVID-19 to after it?

## What `pie_demo.py` does

1. Loads the CE Interview household files (`fmli*.csv`) for one survey year.
2. Builds each household's spending shares over 16 CPI categories. Owner housing is valued as rental equivalence, as the CPI does.
3. Applies official CPI-U category price changes to get each household's own inflation rate, using the Laspeyres form:

   π_h = Σ_i w_{h,i} · (P_{i,t} / P_{i,0}) − 1

4. Compares groups (urban/rural, income quintile, household type, age, housing tenure). It reports 95% confidence intervals from the 44 BLS replicate weights (balanced repeated replication).
5. Breaks the rural–urban gap into contributions by category.
6. Measures the *aggregation gap*: how far the mean of household Paasche, Fisher
   and Törnqvist indexes is from the index of the group's average basket. It checks
   each gap against the Jensen bound proved in [docs/theory.md](docs/theory.md).
7. Times equivalent algorithms on real item-level CPI prices:

| Algorithm | Idea | Time complexity |
| --- | --- | --- |
| A1 | Naive Python loops | O(H · I · T) |
| A2 | Dense matrix product `W @ R` (BLAS) | O(H · I · T), ~2,000× lower constant |
| A4 | Aggregate first: `(A @ W) @ R` with sparse A | O(H · I + G · I · T) |
| A4, dense A | the same, with A stored as a dense G × H array | O(G · H · I + G · I · T) |

Here H is households, I is items, T is months and G is groups.

## Theory and computational results

[docs/theory.md](docs/theory.md) states and proves when a group index can be computed
aggregate first. In short:

- Laspeyres, Paasche and Törnqvist are all generalized means `P = φ(Σ sᵢ g(rᵢ))`.
- **Theorem 1.** The index of a group's aggregate basket always commutes with
  aggregation, for every formula (and so does Fisher, built from two of them).
- **Theorem 2.** The plain mean of household indexes commutes only when φ is affine,
  which means only Laspeyres.
- **Theorem 3.** For Paasche and Törnqvist, the gap lies between `(m/2)·Var(g(P))`
  and `(M/2)·Var(g(P))`, where m ≤ φ'' ≤ M. In the 2023 CE every group's gap is
  inside the bound and below 0.07 pp, while the confidence intervals are ±0.08 to ±0.35 pp.
- **Scale.** The real workload is 45 replicate weights × 2 weighting schemes × 18
  groups × 3 formulas × T months. Which multiplication order is faster depends on T.
  The measured crossover (192 price columns) is within 13% of a cost model calibrated
  on this machine. Dense BLAS beats sparse storage until there are about 20 groups
  per dimension.

## Setup

Requires Python 3.10+ (CI tests 3.10, 3.11 and 3.12).

```bash
pip install -r requirements.txt        # to run the pipeline
pip install -r requirements-dev.txt    # plus tests, linting, type checking, plots
```

### Get the data

The survey files are public but large (about 60 MB per year), so they are not in this repository.

1. Go to the [CE Public-Use Microdata page](https://www.bls.gov/cex/pumd_data.htm).
2. In the **2023** row, download **Interview** in the **CSV** column (`intrvw23.zip`).
3. Unzip it into this folder, so that `intrvw23/fmli232.csv` exists.

## Run

```bash
python3 -m pie intrvw23                          # full demo
python3 -m pie intrvw23 --quick                  # skip the timing section
python3 -m pie intrvw23 --cpi data/cpi_u.csv     # use a different CPI file
python3 feasibility_check.py intrvw23            # check that every needed variable exists
python3 -m pie.benchmark --ce intrvw23           # full benchmark -> results/benchmark/
python3 -m pie.benchmark --quick                 # quick benchmark, synthetic households
python3 scripts/plot_results.py --ce intrvw23    # figures + Jensen-gap table -> results/
python3 scripts/fetch_cpi_items.py               # re-download item-level CPI from the BLS API
```

## Development

```bash
pytest           # unit, property-based (Hypothesis) and end-to-end tests
ruff check .     # lint
mypy             # type check
```

GitHub Actions runs these on every push and pull request, plus a benchmark smoke
test (`.github/workflows/ci.yml`). The tests include hand-computed cases and
property-based checks of the index-number axioms: Laspeyres fails time reversal,
while Fisher and Törnqvist pass. They also check Theorems 1–3 on random inputs.

`python3 pie_demo.py intrvw23` still works and runs the same report.

If a CE variable the pipeline needs is missing from the files, the program stops
and lists the missing variables instead of treating them as zero.

## CPI data

- `data/cpi_u.csv`: category price levels, with one row per CPI category (and its BLS
  series ID) and one column per date (`YYYY-MM`). To change the time windows or add
  categories, edit that file instead of the code.
- `data/cpi_items.csv`: monthly CPI-U item indexes, 239 series × 120 months
  (2016–2025), downloaded from the BLS Public Data API by `scripts/fetch_cpi_items.py`.
  The benchmark uses the 169 leaf items with no missing month through September 2025.
  No CPI was collected in October 2025 because of the federal shutdown.

## Example results (2023 CE, June 2021 → June 2022)

| Group | Mean household inflation | 95% CI |
| --- | --- | --- |
| Official CPI-U | 9.06% | — |
| Rural | 11.01% | ±0.35 pp |
| Urban | 10.00% | ±0.08 pp |
| Single mothers | 11.04% | ±0.32 pp |
| Single women | 9.22% | ±0.13 pp |
| Lowest income quintile | 10.26% | ±0.16 pp |
| Highest income quintile | 9.24% | ±0.11 pp |

Over December 2019 → December 2023 the rural–urban gap disappears (20.93% vs 21.01%), because gasoline prices fell back.

## Known limitations of the prototype

- Spending shares come from 2023, after the surge. The thesis uses 2016 and 2019 base years. This is the main reason the rebuilt aggregate (9.7%) runs above the official CPI-U (9.1%).
- 16 broad categories built from CE summary variables. The thesis maps detailed UCC codes to a few hundred CPI items using the [BLS CE–CPI concordance](https://www.bls.gov/cpi/additional-resources/ce-cpi-concordance.htm).
- National prices for every household; regional price indexes come later.
- The group comparisons are descriptive. The thesis adds a survey-weighted regression with replicate-weight standard errors.

## Data sources

- U.S. Bureau of Labor Statistics, [Consumer Expenditure Surveys Public-Use Microdata](https://www.bls.gov/cex/pumd_data.htm).
- U.S. Bureau of Labor Statistics, CPI-U category indexes (U.S. city average, not seasonally adjusted), retrieved via [FRED](https://fred.stlouisfed.org/).

## Repository contents

- `pie/`: the prototype, split into modules:
  - `config.py`: categories, CE variable names, survey constants
  - `cpi.py`: loads `data/cpi_u.csv` and computes price relatives
  - `load.py`: reads the CE Interview files, builds spending by category, and raises an error on missing variables
  - `weights.py`: household spending shares and CPI-style aggregate weights
  - `indexes.py`: household inflation (Laspeyres) and weighted quantiles
  - `groups.py`: income quintile, area, household type, age and tenure groups
  - `variance.py`: standard errors from the 44 BRR replicate weights
  - `indexes.py` also holds Paasche, Törnqvist and Fisher as generalized means
  - `formulas.py`: price-and-quantity index formulas, for the axiom tests
  - `aggregate.py`: sparse averaging matrices, aggregate-first and household-first group indexes, basket effect
  - `jensen.py`: the aggregation gap and its Jensen bound
  - `benchmark.py`: the five timing experiments (`python3 -m pie.benchmark`)
  - `cli.py`: the command-line report (`python3 -m pie`)
- `data/cpi_u.csv`, `data/cpi_items.csv`: CPI-U category and item price levels.
- `docs/theory.md`: theorems, proofs and the computational analysis.
- `results/`: benchmark CSVs and `summary.json`, the Jensen-gap table, figures.
- `scripts/`: CPI download and figure generation.
- `tests/`: pytest suite.
- `pie_demo.py`: backward-compatible entry point that runs `pie.cli`.
- `feasibility_check.py`: confirms the CE files contain every variable the project needs.
- `docs/proposal.md`: the project proposal.

## AI use

Claude Code was used to help write the code.
