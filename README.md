# idop-rewire

**Five-term decomposition of qdODE network rewiring and persistent GLMY path homology**

Jiaqi Tang · Version 0.4.0 · [Software series](https://doi.org/10.5281/zenodo.25317578) · [Mathematical appendix](docs/Mathematical-appendix.md) · [Numerical study](docs/Numerical-study.md)

Two cell populations can receive similar total input to a target gene even when different upstream genes supply it. **idop-rewire** estimates signed contributions along the expression index (EI), partitions the change between cell populations into five components, and locates the affected paths in a directed network using persistent GLMY homology.

## Estimating contributions from similar gene trajectories

Consider two upstream genes with unit-length, drift-adjusted source profiles and inner product $\rho$. Holding the other terms fixed, the two-source least-squares model with isotropic residuals gives

$$
\frac{\operatorname{Var}(\widehat b_1-\widehat b_2)}
     {\operatorname{Var}(\widehat b_1+\widehat b_2)}
=\frac{1+\rho}{1-\rho}.
$$

At $\rho=0.99$, the estimated difference has **199 times the variance** of the estimated sum. Version 0.4.0 uses expression variation at identical or neighboring EI values to regularize this allocation in two ways.

| Solver | Estimation principle | Measured outcome |
|---|---|---|
| `spectral` | Shrink weakly supported singular directions more strongly | **22.71% lower mean split-half error** than v0.3.0; lower error in 54 of 60 paired splits |
| `balanced` | Separate common and contrasting source contributions | **53.86% vs 40.89%** dominant-component recovery in 3,600 noisy simulated pairs |
| `raw` | Fixed regularization | Default v0.3.0 estimator |

**Runtime.** Across three single-cell comparisons, the summed median time from expression matrices through six GLMY layers fell from 22.56 s to 20.80 s with `spectral` and 19.17 s with `balanced`. Peak working sets were approximately 230 MiB.

[Mathematical derivations](docs/Solver-derivations.md) · [Results by dataset and mechanism](docs/Solver-benchmark.md) · [Simulation code](benchmark_solvers.py)

## Functional decomposition

For target $j$, let $X_j,Y_j$ denote the two source-by-coordinate matrices of signed input contributions on the common expression-index interval, with columns weighted by the square roots of normalized quadrature weights. The target discrepancy admits the nonnegative partition

$$
D_j^2=\|X_j-Y_j\|_F^2
=F_{\rm strength}+F_{\rm balance}+F_{\rm shape}
+F_{\rm source}+F_{\rm polarity}.
$$

| Component | Estimand |
|---|---|
| Strength | Squared difference in total incoming amplitude |
| Balance | Residual redistribution of relative amplitudes after accounting for eligible cross-source overlap |
| Shape | Discrepancy between amplitude-based overlap and realized profile alignment |
| Source | Twice the maximum absolute inner-product gain under one-to-one assignment of released inputs |
| Polarity | Signed-to-absolute overlap discrepancy for identity-aligned inputs, multiplied by two |

For a given source, let $u$ and $v$ denote its row norms normalized by the respective target Frobenius norms. The default `contrast` rule assigns the following amplitude from the larger side to the pool eligible for cross-source matching:

$$
r(u,v)=\frac{[(u-v)^2-4uv]_+}{u+v},\qquad r(0,0)=0.
$$

For $u,v>0$, a source becomes eligible for matching when $\max(u,v)/\min(u,v)>3+2\sqrt2$. This ratio corresponds to the Hellinger bisector between equal relative amplitude and unilateral support. The [mathematical appendix](docs/Mathematical-appendix.md) derives the unique release law under this prototype criterion and affine calibration in squared contrast.

## Directed path attribution

For a directed input $e$, mask its contribution in both fitted populations and recompute the affected target's decomposition. For each component $k$, let $\Delta_k(e)$ denote the full score minus the masked score. Then

$$
\sum_k\Delta_k(e)=\|X_{j,e}-Y_{j,e}\|_2^2 .
$$

The total layer uses the integrated squared discrepancy of each edge. The five component layers use $|\Delta_k(e)|$, with signed sensitivities retained in the edge table. Positive weights enter in ascending order, with ties entering together. Regular path homology over $\mathbb F_2$ yields intervals and representative cycles through degree two.

In the default GSE181919 fit, two routes from KRT19 to CDH1 form a degree-one representative in the source-replacement layer. Masking all five steps jointly yields a source sensitivity of 0.107281. Summing the single-edge sensitivities yields 0.143450, illustrating the nonadditivity of source replacement. The [numerical study](docs/Numerical-study.md) reconstructs this comparison from the [interval](results/intervals.csv) and [edge](results/edges.csv) tables.

## Installation and analysis

Python 3.11 or later. From the source directory:

```sh
python -m pip install .
python -m idop_rewire
```

The command-line example uses the default solver on two synthetic populations of 80 cells each. To inspect the spectral fit and its target-level diagnostics:

```python
from idop_rewire import PARTS, run, trace
from idop_rewire.__main__ import counts

genes = ["A", "B", "C", "D"]
fit = run([counts(8), counts(58)], genes, solver="spectral")
print(fit.diagnostics)
print(fit.scores[[*PARTS, "total"]])

result = trace(fit, max_paths=120_000)
print(result.betti.groupby("layer")[["b0", "b1", "b2"]].max())
print(result.profile().tail())

for rep in result.representatives:
    if rep.layer == "source" and rep.dimension == 1:
        print(rep.paths, result.edges_for(rep), result.effect(rep))
        print(result.curve(*rep.steps()[0]))
        break
```

For empirical analyses, replace the two generated matrices with nonnegative cell-by-gene arrays for a common panel. NumPy arrays and SciPy sparse matrices follow the supplied gene order; labelled pandas frames are aligned by column name. The populations may differ in size and must overlap in expression-index range.

- `run` estimates both networks, screens endpoint constraints for KKT verification, aligns the curves and returns target-level attributions. Set `mode="full"` to bypass endpoint screening.
- `trace` computes the selected filtrations without refitting. Use `layers=("total", "source")` for a subset or `representatives=False` for intervals and Betti curves alone. The default `max_paths=100_000` bounds the number of elementary paths through degree `max_dim + 1` before branch reduction.
- `analyze` combines the two operations and accepts the same `solver` argument as `run`. `split(X, Y)` accepts a single pair of preweighted source-by-coordinate matrices.

The [v0.2.0 interfaces](https://github.com/omics-odysseus/idop-rewire/tree/v0.2.0#setup) retain their pointwise normalized statistic and original dependencies.

## Attribution from supplied contribution curves

```sh
python -m unittest test_rewire test_threshold test_regularize
python replay.py
```

With the contribution curves supplied directly, calibrated contrast and strict identity locking each recovered the generating mechanism in 28,662 of 30,000 simulated pairs (95.54%). In the 6,000 source-exchange pairs, adding bilateral residuals of relative amplitude $10^{-6}$ left the recovery count at 5,675 under calibrated contrast. Strict locking yielded zero correct assignments after perturbation.

The [calibration study](results/thresholds.csv) compares 14 settings. The default-solver single-cell analyses report [target-level decompositions](results/targets.csv) and [filtration summaries](results/layers.csv) for three contrasts.

## Attribution and licensing

The estimator adapts [Yu Wang's idopNetworkAPP](https://github.com/Yu-Wang-0923/idopNetworkAPP) and [idop-fast](https://github.com/omics-odysseus/idop-fast). Persistent path computation builds on [idop-glmy](https://github.com/omics-odysseus/idop-glmy) and idopNetworkAPP. The SciPy 1.16.3 SLSQP adapter incorporates BSD-licensed code. The [license file](LICENSE) reproduces the MIT and BSD-3-Clause notices.

## Formal results

[Rewiring.lean](proofs/Rewiring.lean) comprises 25 declarations covering endpoint complementarity, geometric calibration, the five-term partition, joint masking, nonnegativity and cycle–boundary intersection. The [proof index](docs/Mathematical-appendix.md#6-formal-correspondence) relates each declaration to its mathematical hypotheses.

Run the complete module with the Lean 4.24.0 standard library:

```sh
lean -j 1 proofs/Rewiring.lean
```
