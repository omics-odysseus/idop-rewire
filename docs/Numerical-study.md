# Numerical study of source attribution and persistent paths

**Jiaqi Tang · idop-rewire 0.3.0**

## 1. Experimental design

The synthetic experiments evaluate recovery of the dominant component under controlled changes in source-resolved contribution curves. The single-cell analyses quantify sensitivity to the release criterion and estimate joint effects for representatives of persistent path homology classes. All comparisons use the [integrated functional discrepancy](Mathematical-appendix.md).

### 1.1 Mechanism recovery

`replay.py` uses a two-dimensional function basis on the unit interval. With the normalized $L^2$ inner product its two orthonormal functions are

$$
b_1(x)=\sqrt3 x,\qquad b_2(x)=\sqrt5[4x(1-x)-x].
$$

The code evaluates these functions by 40-point Gauss–Legendre quadrature. To generate a reference profile at amplitude $v$, define $\rho=\sqrt{1-3v^2/4}$ and $\varphi\sim\mathcal U(0.32,\pi/4)$. The five row norms are $(\rho\cos\varphi,\rho\sin\varphi,v/\sqrt2,v/2,0)$. Each nonzero row has a random orientation in the basis plane. The paired alternative modifies one of five properties: common scale, relative row norms, within-row orientation, source identity by exchange with a zero row, or polarity by sign reversal. Before noise, each mechanism gives $\|X-Y\|_F=v$.

For each $v\in\{0.1,0.2,0.3\}$, 500 reference draws are crossed with five mechanisms and four perturbation norms $\{0,0.02,0.05,0.1\}$. The 30,000 pairs share 1,500 reference backgrounds. Gaussian perturbations in coefficient space are normalized and preserve zero rows. The generator seed is 20261222. A hit requires a unique largest component share within a tie tolerance of $10^{-12}$ and agreement with the generating mechanism.

| Generating mechanism | Correct / 6,000 | Recovery |
|---|---:|---:|
| Strength | 5,665 | 94.42% |
| Balance | 5,819 | 96.98% |
| Shape | 5,915 | 98.58% |
| Source replacement | 5,675 | 94.58% |
| Polarity | 5,588 | 93.13% |
| **Total** | **28,662 / 30,000** | **95.54%** |

Strict identity locking (`locked`) and calibrated contrast (`contrast`) assigned identical dominant components to all 30,000 pairs. We therefore examined the effect of perturbing the zero entries that distinguish a source exchange from a change in relative amplitude.

### 1.2 Residual support

For the 6,000 source-exchange pairs, we replaced each designated zero profile with $10^{-6}$ times its counterpart, first in one population and then in both. The table reports the number of pairs correctly classified as source replacement.

| Release rule | Original | Residual on one side | Residual on both sides |
|---|---:|---:|---:|
| Strict identity locking | 5,675 | 0 | 0 |
| Calibrated contrast | 5,675 | 5,675 | 5,675 |

Strict locking excludes a source from cross-source matching as soon as its counterpart has positive amplitude. The calibrated rule approaches full unilateral release continuously as the residual tends to zero. It retained 5,675 correct assignments under both perturbations.

## 2. Sensitivity to the activation boundary

We evaluated 14 settings of $r_\lambda=s[d^2-\lambda c^2]_+$ with $\lambda=(T-1)^2/(4T)$ and $T\ge1$. This parameterization couples the activation ratio to the slope of the active segment. The contribution curves, quadrature and assignment objective were fixed across settings. The `contrast` and `triangular` rules correspond to $\lambda=1$ and $\lambda=0$, respectively.

For each comparison $g$, source replacement accounts for the following percentage of the total integrated squared discrepancy:

$$
\eta_g=100\,\frac{\sum_j F_{{\rm source},j}}{\sum_j D_j^2}.
$$

| Amplitude ratio boundary | Synthetic hits / 30,000 | GSE181919 | GSE103322 | GSE172577 |
|---|---:|---:|---:|---:|
| 1 | 28,680 | 39.76% | 36.52% | 21.32% |
| 3 | 28,663 | 37.12% | 33.42% | 11.00% |
| $3+2\sqrt2$ | 28,662 | 35.92% | 31.82% | 8.52% |
| 10 | 28,662 | 35.16% | 31.45% | 8.09% |
| 100 | 28,662 | 34.79% | 30.62% | 7.02% |

The highest recovery count was 28,680 at $T=1$, exceeding the count at the Hellinger bisector by 18 pairs (0.06 percentage points). In 203 of 30,000 pairs, at least one input had positive amplitude in both populations and exceeded the default ratio. When an input disappears completely, every member of the family releases its full unilateral amplitude.

Under the default rule, the numbers of shared inputs exceeding the boundary were 14/139, 28/221 and 22/314 for GSE181919, GSE103322 and GSE172577, respectively. The dominant component of each of the 39 targets in GSE181919 was invariant at 3, $3+2\sqrt2$ and 10. In GSE103322, relative to the default, KRT14 switched to polarity at 3 and P4HA1 to balance at 10. In GSE172577 the corresponding changes were EGLN3 to polarity and ITGB4 to balance.

## 3. Single-cell contrasts

All comparisons used the same 39-gene panel, with one fit per population. Target identifiers in [targets.csv](../results/targets.csv) specify the panel in the fitted order. The GEO accessions identify the source studies. Counts below refer to the analyzed subsets.

| Series | Reference | Comparison | Cells |
|---|---|---|---:|
| [GSE181919](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE181919) | Adjacent epithelial cells | Primary tumor malignant cells | 810 / 4,829 |
| [GSE103322](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE103322) | Malignant cells from non-nodal tissue | Malignant cells from lymph nodes | 1,427 / 788 |
| [GSE172577](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE172577) | Random half A | Random half B of the same public sample | 5,415 / 5,414 |

GSE172577 is a technical contrast from one random split (seed 20261222). The analysis used calibrated contrast, endpoint KKT screening, a common integration interval within each comparison, and `max_paths=120_000` for six GLMY layers over $\mathbb F_2$. The total-discrepancy layer gave the following counts.

| Series | Directed edges | $H_1$ intervals | $H_2$ intervals | Peak $\beta_1$ | Peak $\beta_2$ |
|---|---:|---:|---:|---:|---:|
| GSE181919 | 532 | 37 | 34 | 25 | 18 |
| GSE103322 | 522 | 34 | 19 | 21 | 7 |
| GSE172577 | 382 | 28 | 16 | 15 | 6 |

The interval count measures the number of classes born across the filtration. The peak Betti number measures the largest number of coexisting classes. The random split of GSE172577 yielded 28 degree-one and 16 degree-two intervals. To resolve the inputs underlying an individual class, we next examine the source-replacement layer in GSE181919.

### 3.1 Joint attribution of a representative

In the GSE181919 source-replacement layer, interval 18 in degree one spans $[0.088083,0.765852)$. Its representative over $\mathbb F_2$ is the sum of the directed edges of two routes from KRT19 to CDH1:

$$
\begin{aligned}
\mathrm{KRT19}&\to\mathrm{KRT8}\to\mathrm{CDH1},\\
\mathrm{KRT19}&\to\mathrm{EGLN3}\to\mathrm{BNIP3}\to\mathrm{CDH1}.
\end{aligned}
$$

The two routes have identical boundaries, which cancel over $\mathbb F_2$. Joint masking of the five directed steps yielded a source sensitivity of 0.107281, compared with 0.143450 for the sum of individual sensitivities. Each mask changes the normalization of incoming amplitudes and the resulting assignment problem.

## 4. Data dictionary and reproduction

The five tables report gene-level decompositions, directed-edge sensitivities, layer statistics, persistence intervals and calibration results.

| Table | Unit and variables |
|---|---|
| [targets.csv](../results/targets.csv) | One target per series. `n_ref`, `n_case` and `n_shared` count nonzero input profiles. Amplitudes are $a,b$; the five terms sum to `total`. |
| [edges.csv](../results/edges.csv) | One ordered source–target pair. `total` is its integrated squared change. Each `d_` variable is a signed single-edge sensitivity. |
| [layers.csv](../results/layers.csv) | One series and layer. Counts of positive edges, distinct positive weights, intervals, peak and terminal Betti numbers. |
| [intervals.csv](../results/intervals.csv) | One interval keyed by `GSE, layer, dimension, number`. `inf` means survival to the final filtration. For positive degrees, `paths` lists elementary paths separated by a vertical bar. `steps` counts distinct consecutive edges, `energy` sums their total discrepancies, and `d_` columns report joint sensitivities. |
| [thresholds.csv](../results/thresholds.csv) | Fourteen settings. `hits` counts correct synthetic labels; `changed_dominant` compares labels to the default. `eligible_pairs` counts pairs containing an eligible shared source. `changed_source` counts changes in the source term exceeding $10^{-12}$ in absolute value. The final three columns give $\eta_g$ in percent. |

Reproduce the mechanism and residual-support experiments from the source root with `python replay.py`. The following example reconstructs the representative-level comparison directly from the distributed tables.

```python
import pandas as pd

bars = pd.read_csv("results/intervals.csv")
edges = pd.read_csv("results/edges.csv")
bar = bars.query("GSE == 'GSE181919' and layer == 'source' and dimension == 1 and number == 18").iloc[0]
steps = {tuple(p.split(" → ")) for p in bar.paths.split(" | ")}
table = edges.query("GSE == 'GSE181919'").set_index(["source", "target"])
print(bar.d_source, table.loc[sorted(steps), "d_source"].sum())
```

Numerical environment: Python 3.12.14, NumPy 2.3.5, pandas 3.0.1, SciPy 1.16.3, scikit-learn 1.7.2 and CVXPY 1.7.5.
