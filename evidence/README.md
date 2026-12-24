# When two genes trace the same trajectory

**Jiaqi Tang · idop-rewire 0.4.0** · [Equations](../docs/Solver-derivations.md) · [Results by condition](../docs/Solver-benchmark.md) · [Reproduce](#reproduce)

Two genes may explain a target's expression equally well in combination, yet exchange most of their fitted contributions when the cells are resampled. A comparison of cell populations can then report extensive rewiring even if the underlying inputs have stayed constant.

We asked three questions. How much information separates the two sources? Can an estimator suppress apparent change while preserving a known change? Which findings recur when we split the cells in a population?

## 1. Information about individual sources

Let $x_1$ and $x_2$ be unit-length integrated source profiles after removing drift. Set $X=[x_1,x_2]$ and $\rho=x_1^\top x_2$. With the other terms fixed, write $y=Xb+\varepsilon$ and $\operatorname{Cov}(\varepsilon)=vI$ for fixed $X$. The two eigenvectors of $X^\top X$ are the sum and contrast directions, with eigenvalues $1+\rho$ and $1-\rho$. For $|\rho|<1$, unconstrained least squares gives

$$
\operatorname{Var}(\widehat b_1\pm\widehat b_2)=\frac{2v}{1\pm\rho},
\qquad
\frac{\operatorname{Var}(\widehat b_1-\widehat b_2)}
     {\operatorname{Var}(\widehat b_1+\widehat b_2)}
=\frac{1+\rho}{1-\rho}.
$$

At $\rho=0.99$, the variance ratio is **199**. Across 50,000 independent Gaussian draws it was **199.25**. Similarity makes the division of a total much more sensitive to noise than the total itself.

Version 0.4.0 estimates noise from cells at identical or neighboring expression-index (EI) coordinates. The two optional estimators use this information differently.

| Estimator | What changes | Numerical check |
|---|---|---|
| `spectral` | A small singular value receives a larger penalty. | At $\rho=0.99$, the unconstrained model retained 99.36% of the sum and 5.98% of the contrast in a fixed-design example. |
| `balanced` | Mean and contrast of the endpoint contributions have separate penalties. | The ratio of contrast to mean penalties peaks at 3 when the estimated signal is twice the noise variance. |
| `raw` | The v0.3.0 estimator retains its fixed ridge penalty. | Reference for every comparison below. |

The spectral example fixes the variance at 0.1 and estimated signal at 1.7. In the constrained fit, both penalties enter as additional rows of the least-squares system. Comparing direct and augmented objectives across 100 designs per estimator gave a maximum relative difference below $6\times10^{-16}$.

[Mathematical controls](mechanics.py) · [40 measurements](mechanics.csv) · Seed 409271. The controls also cover repeated, mixed and unique EI coordinates, with 12,000 draws per design under affine and quadratic means.

## 2. Distinguishing change from noise

In the first simulation, **720 pairs shared the same underlying contributions**. We measured the median apparent change as a percentage of combined input energy. In a further **3,600 pairs**, exactly one of five components changed. We counted a hit when that component had the unique largest estimated contribution.

| Outcome | Raw | Spectral | Balanced |
|---|---:|---:|---:|
| Apparent change in unchanged pairs, lower is better | 40.22% | **5.35%** | 5.44% |
| Correct component across all changes | 40.89% | 50.33% | **53.86%** |
| Strength | 61.94% | 73.33% | 73.61% |
| Relative allocation | 36.94% | 57.36% | 64.17% |
| Curve shape | 17.36% | 16.11% | 24.17% |
| Source replacement | 16.67% | 11.53% | 14.58% |
| Polarity reversal | 71.53% | 93.33% | 92.78% |

Balanced regularization improved overall recovery by **12.97 percentage points**. Most of the gain came from allocation and polarity. Source replacement remained the hardest category for both regularized estimators.

[Simulation](../benchmark_solvers.py) · [864 condition summaries](mechanism_groups.csv) · Seed 636271. Each estimator received the same noisy pairs and 72 clean controls. The program computes the pooled unchanged-pair median directly from the replicate errors.

### Reinforcement and cancellation

A reversal between populations differs from cancellation within a population. A separate experiment asked whether **both** endpoint signs were correct in one population. Missing inputs counted as misses.

| Simultaneous inputs | Raw | Spectral | Balanced |
|---|---:|---:|---:|
| Same sign, 10,800 cases | 18.21% | 63.87% | 63.48% |
| Opposing signs, 7,200 cases | 21.61% | 2.50% | 3.69% |
| All 18,000 cases | 19.57% | 39.32% | 39.57% |

Reinforcing inputs contribute to the well-resolved common direction. Opposing inputs can cancel there, leaving the contrast as the principal evidence for their signs. The contrast is precisely the direction that regularization attenuates in this setting.

[Sign experiment](signs.py) · [Condition counts](signs.csv) · Seed 7301611. Each estimator received 360 conditions with 50 draws each. The [earlier 30,000-pair study](../docs/Numerical-study.md) instead evaluated the five-component partition starting from supplied curves.

## 3. Reproducibility in single cells

Three 39-gene panels supplied 20 paired cell splits each. For every split, we compared contribution curves fitted to one half with those fitted to the other, averaging the two prediction directions. Within a dataset, each group received equal weight. Each dataset then contributed one third of the mean.

| Dataset | Median effective source dimension | Raw error | Spectral error | Balanced error |
|---|---:|---:|---:|---:|
| GSE181919 | 1.00664 | 118.22 | 112.93 | 125.98 |
| GSE103322 | 1.00356 | 137.99 | 85.28 | 130.02 |
| GSE172577, technical split | 1.00211 | 42.76 | 32.86 | 29.79 |
| Equal-weight mean | | 99.65 | **77.02** | 95.26 |

The effective dimension counts each multi-source target and population once. Values close to one indicate nearly parallel integrated profiles. A zero prediction scores 100. Spectral regularization lowered error by **22.71%**, winning **54 of 60** paired splits. The mean cosine between fitted curves increased from 0.528 to 0.686, while their mean norm relative to raw fell to 0.105. With the raw opposite-half fit held fixed as the reference, the mean error fell from 99.65 to 95.60.

[300 group-level measurements](../results/solver_splits.csv) · [Paired replay](panels_replay.py) · Seed 240731.

### A target-level example

For **KRT6A** in GSE181919, all three fits identified four active inputs in adjacent epithelium and nine in malignant cells, including three shared inputs. What changed was the allocation of the fitted curves. The raw model ranked KRT19 first by total discrepancy. Both regularized models ranked KRT6A first, with source replacement accounting for 61.48% of its squared discrepancy under spectral regularization and 44.51% under balanced regularization. The two fits agree on which gene to examine. Given the low source-replacement recovery in simulation, the next question is which inputs account for that shift.

The network analysis traces one total discrepancy layer and five component-specific layers through persistent GLMY path homology. Each row of the network table reports component percentages; each target row reports absolute contributions.

[351 target profiles](target_profiles.csv) · [9 network comparisons](network_changes.csv) · [54 path-homology layers](path_layers.csv)

### From expression matrices to persistent paths

Across three datasets, summed median runtime was **22.56 s** for raw, **20.80 s** for spectral and **19.17 s** for balanced. These measurements include fitting, five-component attribution and path homology on the six resulting graphs. Each method produced its own graphs. Peak working sets were approximately 230 MiB.

[27 timing measurements](../results/solver_timing.csv) · [Timing design](../docs/Solver-benchmark.md#runtime-and-memory)

## Reproduce

From the source root with the package dependencies installed:

~~~sh
python -m evidence.summary
python -m evidence.mechanics
python benchmark_solvers.py
python -m evidence.signs
python -m unittest test_regularize
~~~

The first command reads the stored tables. The next three regenerate the mathematical controls and simulations. The last command tests the solver interface and mathematical identities.

To replay cell splits, pass the prepared nonnegative cell-by-gene arrays in the [original panel and row order](../docs/Numerical-study.md) to:

~~~python
from evidence.panels_replay import replay
table = replay(dataset, groups, tags, genes)
~~~

For GSE181919 use adjacent and malignant groups; for GSE103322 use non-nodal and nodal malignant groups. Supply group-specific sample labels as `tags`. For GSE172577 pass the single group specified in the numerical study and set `tags=None`. The published tables contain aggregate measurements.
