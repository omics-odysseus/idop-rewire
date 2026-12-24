# Solver benchmarks

In three single-cell comparisons, spectral regularization increased split-half curve agreement, while balanced regularization gave the shortest combined runtime and the highest mean recovery rate across five simulated mechanisms. The reference is the v0.3.0 solver (`raw`).

Both options use the existing EI coordinate, LASSO support, basis integration, coefficient constraints and endpoint verification. The [derivations](Solver-derivations.md) describe how the conditional variance estimate sets the penalties. The target-level `diagnostics` table reports the group, target, selected degree, variance estimate, effective dimension and solver branch used.

## Runtime and memory

Each call starts from two in-memory matrices and ends with six GLMY layers through dimension two, including representatives. Each solver–dataset pair used its own process, with three sequential trials per solver in rotating order and one BLAS/OpenMP thread. The table gives median elapsed seconds and the maximum peak process working set in MiB. The total is the sum of the three unrounded medians. Import time and data loading are excluded.

| Dataset | Raw (s) | Spectral (s) | Balanced (s) |
|---|---:|---:|---:|
| GSE181919 | 13.400 | 13.862 | 11.245 |
| GSE103322 | 6.415 | 4.902 | 5.684 |
| GSE172577 | 2.747 | 2.033 | 2.239 |
| Total | 22.561 | 20.797 | 19.168 |
| Peak working set (MiB) | 230.34 | 229.84 | 230.01 |

Relative to raw, the summed time fell by 7.82% with spectral and 15.04% with balanced. Graphs and hence GLMY workloads varied by solver. For fitting plus KKT verification alone, the sums were 7.42, 7.44 and 3.02 seconds. [All 27 measurements](../results/solver_timing.csv) include component timings. Environment: Windows, Python 3.12.14, NumPy 2.3.5, SciPy 1.16.3, pandas 3.0.1, scikit-learn 1.7.2.

## Reproducibility across cell splits

We used the 39-gene panel and [three contrasts](Numerical-study.md) from v0.3.0. For GSE181919 and GSE103322 we split cells within the available sample labels and tissue groups. The third comparison splits a single sample in GSE172577. With seed 240731, all three solvers received the same 20 partitions per series.

For fitted source curves $C^A,C^B$ on the shared EI interval, the directed error is $100\sum_e\lVert C^A_e-C^B_e\rVert_w^2/\sum_e\lVert C^B_e\rVert_w^2$. Absent edges contribute zero. We averaged directions, groups within a dataset, splits and datasets with equal weights at each step. Lower scores indicate better reproducibility; predicting zero scores 100.

| Dataset | Raw | Spectral | Balanced |
|---|---:|---:|---:|
| GSE181919, adjacent epithelium | 169.50 | 172.71 | 165.75 |
| GSE181919, malignant cells | 66.93 | 53.15 | 86.21 |
| GSE181919, mean | 118.22 | 112.93 | 125.98 |
| GSE103322, non-nodal | 132.81 | 76.94 | 109.76 |
| GSE103322, nodal | 143.17 | 93.62 | 150.28 |
| GSE103322, mean | 137.99 | 85.28 | 130.02 |
| GSE172577, technical split | 42.76 | 32.86 | 29.79 |
| Equal-weight mean | 99.65 | 77.02 | 95.26 |
| Splits scoring below 100 | 22/60 | 43/60 | 32/60 |

Spectral reduced the mean error by 22.71% and improved on raw in 54/60 paired splits, including 35/40 for the first two series. The mean cosine between the weighted curve arrays rose from 0.528 to 0.686, while their mean norm ratio to raw was 0.105. With raw held fixed as the opposite-half reference, the three scores were 99.65, 95.60 and 95.36. Each split reuses the same underlying cohort.

[Split-level results](../results/solver_splits.csv) report bidirectional means. The sum score first adds all inputs for each target. Unresolved KKT counts are summed across halves. To reproduce the main scores and win counts from the source directory:

```python
import pandas as pd

a = pd.read_csv("results/solver_splits.csv")
scores = a.groupby(["dataset", "split", "solver"]).score.mean().unstack()
print(scores.mean())
print(scores.lt(scores.raw, axis=0).sum())
```

## Recovery of the five generating mechanisms

Run `python benchmark_solvers.py` from the source directory. The [simulation](../benchmark_solvers.py) supplies the EI coordinate and two source states, perturbs the observations, screens the inputs, fits the constrained target equation and partitions the recovered curves. In contrast, the [original attribution benchmark](Numerical-study.md) starts from supplied contributions.

Each pair has one prescribed change. The two input curves have cosine 0.9, 0.99 or 0.9999 and 30 EI knots with six replicates each. Total amplitude is 0.015 or 0.035 in the simulation norm (sum of both squared Gauss-node values per interval, averaged over intervals, then square-rooted). Both overall signs are represented. The design uses three noise standard deviations (0.005, 0.02, 0.05), 20 replicates per condition and seed 636271. The largest recovered term determines the label; ties count as misses.

| True change (720 noisy pairs each) | Raw | Spectral | Balanced |
|---|---:|---:|---:|
| Strength | 61.94% | 73.33% | 73.61% |
| Balance | 36.94% | 57.36% | 64.17% |
| Shape | 17.36% | 16.11% | 24.17% |
| Source replacement | 16.67% | 11.53% | 14.58% |
| Polarity | 71.53% | 93.33% | 92.78% |
| Overall | 40.89% | 50.33% | 53.86% |

The share of pairs with lower absolute five-term error than a zero-change estimate was 29.22%, 45.25% and 49.53%, respectively. In 720 additional pairs with identical underlying contributions, the median apparent change relative to combined input energy was 40.22%, 5.35% and 5.44%.

### Separating simultaneous inputs

The polarity experiment reverses both inputs **between** states. A second experiment tests whether the estimator can recover the signs of two sources acting **within** a state. The table reports the fraction with both endpoint signs correct after LASSO screening across 18,000 noisy two-source simulations. A missing source counts as a miss.

| Input signs | Raw | Spectral | Balanced |
|---|---:|---:|---:|
| Same | 18.21% | 63.87% | 63.48% |
| Opposing | 21.61% | 2.50% | 3.69% |
| All pairs | 19.57% | 39.32% | 39.57% |

The source profiles had cosines of 0.90, 0.99 or 0.9999. Equal-amplitude opposing pairs were evaluated separately from these 18,000 cases. Same-sign inputs reinforce the total trajectory; opposing inputs can partially cancel. The largest gains in joint sign recovery occurred for reinforcing inputs.
