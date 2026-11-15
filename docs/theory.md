# When can a group index be computed "aggregate first"?

Theory note for the computational chapter. It replaces the proposal's claim that
aggregate-first works for Laspeyres and Paasche but not for Fisher or Törnqvist.
That claim was imprecise: Paasche is linear only in its reciprocal, Törnqvist is
linear in logs, and what decides the question is which group index you want.
The code that implements each result is named next to it, and each result has a
test in `tests/`.

## 1. Notation

- Households $h = 1,\dots,H$, items $i = 1,\dots,I$, comparison periods $t = 1,\dots,T$.
- $r_{it} = p_{it}/p_{i0} > 0$ is the price relative of item $i$. Every household faces the same price (proposal §4, assumption 1).
- $s^0_{hi}$ and $s^1_{hi}$ are household $h$'s base-period and current-period expenditure shares, so $s_{hi} \ge 0$ and $\sum_i s_{hi} = 1$.
- A group's household weights $a_{gh} \ge 0$ satisfy $\sum_h a_{gh} = 1$. *Democratic* weights are normalized survey weights, $a_{gh} \propto \omega_h$. *Plutocratic* weights are survey weight times spending, $a_{gh} \propto \omega_h e_h$. Stacked over groups, they form the averaging matrix $A$ ($G \times H$).

## 2. Three indexes, one form

**Lemma 1.** Laspeyres, Paasche and Törnqvist are all *generalized (quasi-arithmetic) means* of price relatives:

$$
P_h = \varphi\Big(\sum_i \sigma_{hi}\, g(r_i)\Big), \qquad \varphi = g^{-1},
$$

| Index | $g(r)$ | $\varphi(x)$ | shares $\sigma_h$ | linear in |
| --- | --- | --- | --- | --- |
| Laspeyres | $r$ | $x$ | $s^0_h$ | $P$ |
| Paasche | $1/r$ | $1/x$ | $s^1_h$ | $1/P$ |
| Törnqvist | $\ln r$ | $e^x$ | $\tfrac12(s^0_h + s^1_h)$ | $\ln P$ |

*Proof.* Laspeyres: $\sum_i p_{i1} q_{i0} / \sum_i p_{i0} q_{i0} = \sum_i s^0_i r_i$. Paasche: $\sum_i p_{i0} q_{i1} / \sum_i p_{i1} q_{i1} = \sum_i s^1_i / r_i$, which is $1/P$. Törnqvist: by definition, $\ln P = \sum_i \bar s_i \ln r_i$. $\square$

Fisher, $F = \sqrt{L \cdot P}$, is not a single generalized mean. It is the geometric mean of two of them.

Code: `pie.indexes.GeneralizedMean`, `LASPEYRES`, `PAASCHE`, `TORNQVIST`. Test: `tests/test_formulas.py::test_share_form_matches_price_quantity_form` checks the share form against the textbook price-and-quantity formula on random inputs.

In matrix form, with $\Sigma$ the $H \times I$ share matrix and $g$ applied elementwise to the $I \times T$ matrix $R$, every household's index in every period is

$$
\Pi = \varphi\big(\Sigma \, g(R)\big).
$$

## 3. Two different "group indexes"

A group's inflation can mean two different things (proposal §4):

- **Aggregate-share index** $Q_g$: the index of the group's *aggregate basket*, whose shares are $\bar\sigma_g = \sum_h a_{gh} \sigma_h$, so $Q_g = \varphi(\bar\sigma_g \cdot g(r))$. With plutocratic $a$ this is how the CPI and the BLS R-CPI-I are built. In matrix form, $Q = \varphi\big((A\Sigma)\,g(R)\big)$.
- **Mean of household indexes** $D_g = \sum_h a_{gh} P_h$. With democratic $a$, each household counts once. In matrix form, $D = A\,\varphi\big(\Sigma\, g(R)\big)$.

"Aggregate first" means computing $A\Sigma$ ($G \times I$) before touching $R$. That is cheap because $G \ll H$ (§6). The question is which group index that order gives you.

## 4. Theorems

### Theorem 1 (aggregate-share indexes always commute with aggregation)

For any generalized-mean index and any group weights $a_g$,

$$
Q_g \;=\; \varphi\Big(\sum_i \bar\sigma_{gi}\, g(r_i)\Big) \;=\; \varphi\Big(\sum_h a_{gh}\, g(P_h)\Big).
$$

So the aggregate-share index is the $g$-mean of the household indexes. It can be computed in either order, $\varphi((A\Sigma)g(R)) = \varphi(A(\Sigma g(R)))$, for Laspeyres, Paasche and Törnqvist alike.

*Proof.* $\sum_i \bar\sigma_{gi}\, g(r_i) = \sum_i \sum_h a_{gh}\sigma_{hi}\, g(r_i) = \sum_h a_{gh} \sum_i \sigma_{hi}\, g(r_i) = \sum_h a_{gh}\, g(P_h)$, because $g(P_h) = \sum_i \sigma_{hi} g(r_i)$ by Lemma 1. Apply $\varphi$ to both sides. The matrix statement is associativity of matrix multiplication, $(A\Sigma)X = A(\Sigma X)$ with $X = g(R)$, followed by the elementwise map $\varphi$. $\square$

**Corollary 1.1 (Fisher).** The group's aggregate-share Fisher index $\sqrt{L_g P_g}$ can also be computed aggregate first: compute $L_g$ and $P_g$ by Theorem 1, then take the geometric mean. The proposal's claim that aggregate-first "does not work for Fisher" is therefore false for the aggregate-share definition.

**Remark (Törnqvist with plutocratic weights).** The theorem needs one weight vector $a_g$ shared by every share vector the formula uses. Plutocratic Törnqvist weights base shares by base spending and current shares by current spending: $\bar\sigma_g = \tfrac12(\sum_h \lambda^0_{gh}s^0_h + \sum_h \lambda^1_{gh} s^1_h)$, with $\lambda^0 \ne \lambda^1$. Aggregate-first still computes this group index exactly, by aggregating the two share matrices separately. But the result is no longer a mean of household Törnqvist indexes. This is the known result that Törnqvist is not consistent in aggregation (Diewert 1978).

Code: `pie.aggregate.group_index`, `aggregate_first`, `household_first`. Tests: `test_theorem1_aggregate_share_index_is_g_mean_of_household_indexes` and `test_associativity_aggregate_first_equals_household_first` (property-based, sparse and dense $A$).

### Theorem 2 (the democratic mean commutes only when φ is affine)

Let $\varphi$ be continuous and strictly monotone on an interval $J$. Suppose
$D_g = \sum_h a_{gh}P_h$ equals $Q_g = \varphi(\sum_h a_{gh}\, g(P_h))$ for every group, every set of weights and every household share profile. Then $\varphi$ is affine on $J$. Conversely, if $\varphi$ is affine then $D_g = Q_g$ always. Among the three indexes, only Laspeyres has affine $\varphi$.

*Proof.* ($\Leftarrow$) If $\varphi(x) = \alpha + \beta x$, then $\varphi(\sum_h a_h x_h) = \sum_h a_h \varphi(x_h)$ because $\sum_h a_h = 1$.

($\Rightarrow$) Take two households with $a = (\tfrac12, \tfrac12)$, each buying one good: $\sigma_1 = e_1$ and $\sigma_2 = e_2$. Then $g(P_1) = g(r_1) =: x$ and $g(P_2) = g(r_2) =: y$, and because $r_1, r_2$ are arbitrary, $x$ and $y$ range over all of $J$. Equality of $D$ and $Q$ says

$$
\varphi\Big(\frac{x+y}{2}\Big) = \frac{\varphi(x) + \varphi(y)}{2} \quad \text{for all } x, y \in J.
$$

This is Jensen's functional equation. Its continuous solutions are exactly the affine functions. (Sketch: the equation makes $\varphi$ agree with the chord between any two points at every dyadic rational point of the segment. Dyadic rationals are dense, so continuity gives agreement on the whole segment.) $\square$

**Counterexample for the other three.** Two households, each buying one good, with $r = (1, 1.21)$ and $a = (\tfrac12,\tfrac12)$. With fixed shares, each household's Paasche, Törnqvist and Fisher index all equal its own $r$, so every democratic mean is $D = 1.105$. The aggregate basket is $(\tfrac12, \tfrac12)$, which gives Törnqvist $Q = \sqrt{1.21} = 1.1$, Paasche $Q = 1/(\tfrac12 + \tfrac12/1.21) \approx 1.0950$, and Fisher $Q = \sqrt{1.105 \times 1.0950} = 1.1$. Tests: `test_theorem2_counterexample_tornqvist`, `test_tornqvist_gap_by_hand`.

### Theorem 3 (Jensen bound on the aggregation gap)

Let $x_h = g(P_h)$, $\bar x = \sum_h a_h x_h$ and $\mathrm{Var}_a(x) = \sum_h a_h (x_h - \bar x)^2$. Suppose $\varphi$ is twice differentiable on an interval containing every $x_h$, with $m \le \varphi'' \le M$ there. Then

$$
\tfrac{m}{2}\,\mathrm{Var}_a(x) \;\le\; D - Q \;\le\; \tfrac{M}{2}\,\mathrm{Var}_a(x).
$$

*Proof.* Taylor's theorem with Lagrange remainder about $\bar x$ gives $\varphi(x_h) = \varphi(\bar x) + \varphi'(\bar x)(x_h - \bar x) + \tfrac12 \varphi''(\xi_h)(x_h - \bar x)^2$ for some $\xi_h$ between $x_h$ and $\bar x$. Multiply by $a_h$ and sum. The linear term vanishes because $\sum_h a_h (x_h - \bar x) = 0$. What remains is $D - Q = \tfrac12 \sum_h a_h \varphi''(\xi_h)(x_h - \bar x)^2$. Bound $\varphi''(\xi_h)$ by $m$ and $M$. $\square$

The bound specializes as follows:

| Index | $\varphi''$ | Bound on $D - Q$ | Sign |
| --- | --- | --- | --- |
| Laspeyres | $0$ | $D - Q = 0$ exactly | — |
| Törnqvist | $e^x = P$ | $\tfrac12 \min_h P_h \,\mathrm{Var}(\ln P) \le D-Q \le \tfrac12 \max_h P_h\, \mathrm{Var}(\ln P)$ | $D \ge Q$ (AM ≥ GM) |
| Paasche | $2/x^3 = 2P^3$ | $\min_h P_h^3\, \mathrm{Var}(1/P) \le D-Q \le \max_h P_h^3\, \mathrm{Var}(1/P)$ | $D \ge Q$ (AM ≥ HM) |

For Törnqvist the bound reads $D/Q - 1 \approx \tfrac12 \mathrm{Var}(\ln P)$. The relative error of aggregating first is half the cross-household variance of log inflation.

**Fisher.** Fisher is not a single generalized mean, so Theorem 3 does not apply, and the sign of $D - Q$ is not determined in general. An upper bound follows from Cauchy–Schwarz and Theorem 2 for Laspeyres:

$$
D_F = \sum_h a_h \sqrt{L_h P_h} \le \sqrt{\textstyle\sum_h a_h L_h}\,\sqrt{\textstyle\sum_h a_h P_h} = \sqrt{L_g\, D_P},
\qquad\text{so}\qquad
D_F - Q_F \le \sqrt{L_g}\,\big(\sqrt{D_P} - \sqrt{P_g}\big).
$$

Code: `pie.jensen.jensen_gap`, `gap_table`. Tests: `test_gap_lies_within_jensen_bounds` (property-based, all three formulas), `test_laspeyres_gap_is_exactly_zero`.

## 5. The gap in the CE data

Data: 2023 CE Interview, 10,344 households and 16 categories, with CPI-U category relatives. The CE never observes a household in both periods, so current shares are modelled as CES: $s^1_{hi} \propto s^0_{hi} r_i^{1-\sigma}$, for $\sigma \in \{0, 0.5, 1, 2\}$ (`pie.indexes.ces_current_shares`). The table covers 18 groups × 2 windows × 4 elasticities.
Full output: `results/jensen_gap.csv`; figure: `results/figures/jensen_gap.png`.

| Window | Formula | Gap $D-Q$ across groups and σ (pp) |
| --- | --- | --- |
| Jun 2021 → Jun 2022 | Törnqvist | 0.009 – 0.033 |
| | Paasche | 0.011 – 0.065 |
| | Fisher | 0.005 – 0.033 |
| Dec 2019 → Dec 2023 | Törnqvist | 0.009 – 0.019 |
| | Paasche | 0.018 – 0.042 |
| | Fisher | 0.009 – 0.021 |

Findings:

1. All 288 bounded cases (Paasche and Törnqvist) fall inside the Theorem 3 interval, as the theorem requires. Every gap is positive, as convexity of $\varphi$ requires.
2. The gaps are small next to everything else in the analysis. The largest is 0.065 pp. Group 95% confidence intervals from the BRR replicate weights are ±0.08 to ±0.35 pp. The Laspeyres–Törnqvist difference (substitution bias, σ = 1) is about 0.4 pp in the peak year.
3. The gap ranks groups by within-group dispersion of household inflation. It is largest for the lowest income quintile, renters and households under 35, and smallest for the top quintile, owners with a mortgage and households 65+. This matches the bound: the gap is proportional to $\mathrm{Var}(\ln P)$.
4. Practical rule for the thesis: report aggregate-share (plutocratic or democratic-basket) Fisher and Törnqvist indexes computed aggregate first. They are exact by Theorem 1. When a democratic *mean* of household superlative indexes is wanted, it must be computed household first. The aggregate-first shortcut would misstate it by less than 0.07 pp in every case measured here.

## 6. The computational question: order and storage at realistic scale

### Cost model

Group results for every weight vector and every price column form a three-matrix chain:

$$
\underbrace{\mathcal{A}}_{R \times H}\;\underbrace{\Sigma}_{H \times I}\;\underbrace{X}_{I \times C}.
$$

- $\mathcal{A}$ stacks one averaging matrix per weight vector and grouping dimension. The real workload has 45 weight vectors (full sample + 44 BRR replicates) × 2 schemes (democratic and plutocratic) = 90 weight vectors, and 5 dimensions with 18 groups in all, so $R = 1{,}620$ rows. Each household sits in at most one group per dimension, so $\mathrm{nnz}(\mathcal{A}) \le 90 \cdot 5 \cdot H \approx 4.5$ million, against $R \cdot H = 16.8$ million entries stored densely.
- $X = [\,R,\; 1/R,\; \ln R\,]$ stacks the $g$-transforms of the three generalized means over $T$ months, so $C = 3T$ (`pie.benchmark.price_columns`).

The two parenthesizations cost (multiply-adds):

| Order | Sparse $\mathcal{A}$ | Dense $\mathcal{A}$ |
| --- | --- | --- |
| left, $(\mathcal{A}\Sigma)X$, aggregate first | $\mathrm{nnz}\cdot I + R\, I\, C$ | $R H I + R I C$ |
| right, $\mathcal{A}(\Sigma X)$, household first | $H I C + \mathrm{nnz}\cdot C$ | $H I C + R H C$ |

Aggregate first wins when there are many price columns:

$$
C^\* = \frac{c_s\,\mathrm{nnz}\, I}{c_d\, H I + c_s\,\mathrm{nnz} - c_d\, R\, I},
$$

where $c_d$ and $c_s$ are the time per dense (BLAS) and per sparse operation (`pie.benchmark.crossover_columns`). With $c_d = c_s$ this is the pure operation count. When $H \gg R$, $C^\* \approx I\rho/(I+\rho)$, with $\rho = \mathrm{nnz}/H$ the number of (weight vector, group) memberships per household. So the textbook "aggregate first" advice is wrong once there are many replicate weights and few periods. Theorem 2 restricts the choice further: the democratic mean of a nonlinear index exists only in the right-hand order.

### Results

Setup: one Apple-silicon Mac (Accelerate BLAS), Python 3.12, NumPy 2.5, SciPy 1.18. Prices are 169 real leaf CPI-U items × 117 months (2016-01 to 2025-09) from the BLS API (`scripts/fetch_cpi_items.py`). Households are the 10,344 real CE households with their real group labels and replicate weights. Their item-level shares are simulated by splitting each household's real 16-category shares across that category's items at random, because the CE-to-CPI concordance is not built yet. Timing depends on shapes and sparsity, not on share values. Each configuration has 1 warm-up and 7–9 timed runs. Figures report mean ± sd; slopes and crossovers use the minimum. Run `python3 -m pie.benchmark --ce intrvw23`, then `python3 scripts/plot_results.py`.

**A1 vs A2 is a constant factor** (`results/figures/constant_factor.png`). The Python loops scale with log-log slope 1.01 in H, as predicted. The BLAS product is 1,300× to 2,600× faster. Its slope at these small sizes is 0.75, because call overhead still dominates. Both are $O(HIT)$.

**Scaling of A2** (`results/figures/scaling.png`). Upper-half log-log slopes are 1.03 in H and 0.97 in I, matching the predicted exponent of 1. The slope in T is only 0.65. When $\Sigma X$ has few columns, the product is memory-bound: the time is mostly spent reading $\Sigma$ ($H \cdot I$ values), and arithmetic per value read grows with T. Operation counts predict asymptotic exponents, but at realistic T the roofline model, not the operation count, sets the cost.

**Order and storage of A for one dimension** (G = 5 income quintiles, T = 12; `group_order.png`). Dense left is fastest at every H (0.13 ms at the real H), against 0.27 ms for sparse left. The predicted operation counts say the opposite. The density experiment (`density.png`) explains why: each sparse operation costs about 40× a BLAS operation ($c_s/c_d = 39.8$), so dense wins until $A$ is very sparse. Measured break-even: sparse left beats dense left from about G = 20 groups per dimension (density 5%). That is earlier than the 1/40 the per-operation ratio suggests, because a GEMM with only G rows runs well below peak BLAS speed.

**The replicate workload** (`replicates.png`), times in ms:

| C (= 3T) | dense left | dense right | sparse left | sparse right |
| --- | --- | --- | --- | --- |
| 3 | 12.4 | **3.1** | 121.2 | 9.1 |
| 36 | 12.5 | **4.7** | 121.7 | 30.4 |
| 144 | 12.6 | **11.3** | 122.7 | 91.0 |
| 180 | **12.6** | 13.9 | 123.9 | 114.7 |
| 351 | **12.4** | 25.1 | 121.9 | 342.8 |

| Crossover $C^\*$ | Operation count | Calibrated ($c_d, c_s$ measured) | Measured |
| --- | --- | --- | --- |
| sparse $\mathcal{A}$ | 127 | 168 | 192 |
| dense $\mathcal{A}$ | 155 | — | 161 |

- Order matters by up to 13× (sparse, C = 3: 121 ms vs 9 ms) and in both directions. Household first wins below about 160 price columns (about 53 months × 3 formulas); aggregate first wins above.
- Calibrating per-operation costs moves the sparse prediction from 127 to 168, within 13% of the measured 192. The dense prediction (155) is within 4% of the measured 161.
- Storage matters by up to 14× (household first, C = 351: 343 ms sparse vs 25 ms dense), and dense wins at this density (27% non-zero). The fastest plan for the thesis workload is dense $\mathcal{A}$, household first for short windows and aggregate first for long monthly panels. Sparse storage only pays off for fine cross-classified groups (G ≳ 20 per dimension, e.g. region × income × household type).

### Threats to validity

- Results come from one machine and one BLAS. On a machine with a slower dense kernel, $c_s/c_d$ shrinks and sparse storage wins sooner. The code records machine information in `results/benchmark/summary.json`, so the study can be rerun elsewhere.
- BLAS is multithreaded and the sparse kernel is not. That asymmetry is part of what the calibrated model captures, and the reason the operation count alone is not enough.
- Item-level shares are simulated (see above). The Jensen-gap measurements in §5 use only real 16-category shares.

## References

- Diewert, W. E. (1978). Superlative index numbers and consistency in aggregation. *Econometrica*, 46(4), 883–900.
- Hardy, G. H., Littlewood, J. E., & Pólya, G. (1952). *Inequalities* (2nd ed.), ch. 3 (quasi-arithmetic means). Cambridge University Press.
- Balk, B. M. (2008). *Price and Quantity Index Numbers*. Cambridge University Press.
- Cormen, T. H., Leiserson, C. E., Rivest, R. L., & Stein, C. (2009). *Introduction to Algorithms* (3rd ed.), §15.2 (matrix-chain multiplication). MIT Press.
- Williams, S., Waterman, A., & Patterson, D. (2009). Roofline: an insightful visual performance model for multicore architectures. *Communications of the ACM*, 52(4), 65–76.
