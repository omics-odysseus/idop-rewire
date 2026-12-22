# idop-rewire

**Five-term decomposition of qdODE network rewiring and persistent GLMY path homology**

Jiaqi Tang · Version 0.3.0 · [Software series](https://doi.org/10.5281/zenodo.25317578) · [Mathematical appendix](docs/Mathematical-appendix.md) · [Numerical study](docs/Numerical-study.md)

Compensating changes in upstream inputs can leave the net contribution to a target gene unchanged. **idop-rewire** compares the contribution of each source across two cell populations using quasi-dynamic ordinary differential equations (qdODEs). It partitions the integrated change at each target and traces each component through a directed network by persistent path homology.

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

In GSE181919, two routes from KRT19 to CDH1 form a degree-one representative in the source-replacement layer. Masking all five steps jointly yields a source sensitivity of 0.107281. Summing the single-edge sensitivities yields 0.143450, illustrating the nonadditivity of source replacement. The [numerical study](docs/Numerical-study.md) reconstructs this comparison from the [interval](results/intervals.csv) and [edge](results/edges.csv) tables.

## Installation and analysis

Python 3.11 or later. From the source directory:

```sh
python -m pip install .
python -m idop_rewire
```

The executable example fits two synthetic populations of 80 cells each. Source replacement accounts for approximately 76.96% of the squared discrepancy at target B in the reference environment.

```python
from idop_rewire import PARTS, run, trace
from idop_rewire.__main__ import counts

genes = ["A", "B", "C", "D"]
fit = run([counts(8), counts(58)], genes)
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
- `analyze` combines the two operations. `split(X, Y)` accepts a single pair of preweighted source-by-coordinate matrices.

The [v0.2.0 interfaces](https://github.com/omics-odysseus/idop-rewire/tree/v0.2.0#setup) retain their pointwise normalized statistic and original dependencies.

## Numerical evaluation

```sh
python -m unittest test_rewire test_threshold
python replay.py
```

Calibrated contrast and strict identity locking each recovered the generating mechanism in 28,662 of 30,000 simulated pairs (95.54%). In the 6,000 source-exchange pairs, adding bilateral residuals of relative amplitude $10^{-6}$ left the recovery count at 5,675 under calibrated contrast. Strict locking yielded zero correct assignments after perturbation.

The [calibration study](results/thresholds.csv) compares 14 settings. The single-cell analyses report [target-level decompositions](results/targets.csv) and [filtration summaries](results/layers.csv) for three contrasts.

## Attribution and licensing

The estimator adapts [Yu Wang's idopNetworkAPP](https://github.com/Yu-Wang-0923/idopNetworkAPP) and [idop-fast](https://github.com/omics-odysseus/idop-fast). Persistent path computation builds on [idop-glmy](https://github.com/omics-odysseus/idop-glmy) and idopNetworkAPP. The SciPy 1.16.3 SLSQP adapter incorporates BSD-licensed code. The [license file](LICENSE) reproduces the MIT and BSD-3-Clause notices.

## Formal results

[Rewiring.lean](proofs/Rewiring.lean) comprises 25 declarations covering endpoint complementarity, geometric calibration, the five-term partition, joint masking, nonnegativity and cycle–boundary intersection. The [proof index](docs/Mathematical-appendix.md#6-formal-correspondence) relates each declaration to its mathematical hypotheses.

Run the complete module with the Lean 4.24.0 standard library:

```sh
lean -j 1 proofs/Rewiring.lean
```
