# idop-rewire

**Which gene pairs jointly sustain a network structure that survives either single deletion?**

Jiaqi Tang · v0.5.0 · [Software series](https://doi.org/10.5281/zenodo.25317578) · [SSCR derivation](docs/SSCR.md) · [Computational reductions](docs/Reduction.md)

In the GSE181919 source-replacement network, removing **EGLN3** or **VEGFA** individually preserves all 14 independent dimensions of the original first path homology at threshold 0.33. Removing both preserves only 13 of them. The Betti number is still 14: a new class offsets the loss. **Shared-Support Cycle Reduction (SSCR)** detects this change by comparing the classes inherited from the original network.

**idop-rewire** fits signed gene contributions along the expression index (EI) with qdODE, separates five mechanisms of rewiring and locates the changes in directed paths using regular GLMY path homology. SSCR scans every unordered gene pair at every filtration level on a selected layer.

## From expression to gene pairs

For each target $j$, $X_j$ and $Y_j$ contain signed source contributions on the shared EI interval, weighted by the square roots of the quadrature weights.

$$
\|X_j-Y_j\|_F^2 =
F_{\rm strength}+F_{\rm balance}+F_{\rm shape}+F_{\rm source}+F_{\rm polarity}.
$$

| Component | What changes? |
|---|---|
| Strength | Overall input amplitude |
| Balance | Relative shares among inputs after accounting for source replacement |
| Shape | Contribution profiles along EI |
| Source | Matching input profiles supplied by different genes |
| Polarity | Signed orientation of contributions from the same gene |

Masking an edge in both populations gives its signed effect on each component. Magnitudes define five filtrations alongside the total edge discrepancy. Positive weights enter in ascending order, with ties entering together. Each representative can be mapped back to its genes, edges and EI curves.

At a fixed threshold, write $U_A=\operatorname{im}[H_1(G-A)\to H_1(G)]$ over $\mathbb F_2$. For $T=\{i,j\}$, the joint-loss dimension counts independent classes that survive each single deletion but are lost under simultaneous deletion:

$$
q_{ij}=\dim\frac{U_i\cap U_j}{U_T}
      =\dim(\operatorname{im} b_T\cap\ker\rho).
$$

Here $b_T$ maps global classes to local homology at the pair, and $\rho$ compares the pair with the two individual vertices. The [proof and rank algorithm](docs/SSCR.md) use the local comparison maps of [Jian Liu and Kefeng Liu (2026), §§9–10](https://arxiv.org/abs/2611.41724). SSCR builds local cycle equations once and restricts them to boundary generators shared by the two genes. A positive score identifies a topological dependency in the inferred network, a candidate for paired perturbation experiments.

## Getting started

Python 3.11 or later. The Windows x64 native wheel includes both the GLMY and SSCR kernels. The portable wheel uses Python; native builds from source require C++17.

**Start with a network.** From the source archive, reproduce the gene-pair example without refitting:

```python
import pandas as pd
from idop_rewire import joint

edges = pd.read_csv("results/edges.csv", float_precision="round_trip")
pairs = joint(edges[edges.GSE == "GSE181919"], "source")
print(pairs.query("gene_i == 'EGLN3' and gene_j == 'VEGFA'"))
```

| gene_i | gene_j | start | stop | q |
|---|---|---:|---:|---:|
| EGLN3 | VEGFA | 0.094202 | 0.423796 | 1 |

Each row reports a maximal interval `[start, stop)` with constant positive dimension. Omitted entries have zero loss. These intervals summarize dimensions; GLMY barcodes track individual classes. For a custom table with columns `source`, `target` and `weight`, call `joint(edges, "weight")` with one row per directed edge. Zero weights denote absent edges.

**Start with expression.** Supply two nonnegative cell-by-gene matrices with the same panel and overlapping EI ranges. The following example includes the optional joint scan:

```python
from idop_rewire import PARTS, analyze
from idop_rewire.__main__ import counts

xs = [counts(8), counts(58)]
genes = ["A", "B", "C", "D"]
result = analyze(xs, genes, max_paths=120_000)
print(result.network.scores[[*PARTS, "total"]])
print(result.betti.groupby("layer")[["b0", "b1", "b2"]].max())
print(result.joint("source"))
```

Use `run` for fitting and `trace` for an existing fit. `result.joint` reads the computed edge table. It accepts `total` or any of the five component names in lower case.

- `compression="auto"` accelerates `raw`. The `spectral` and `balanced` estimators use their original fitting paths unless `compression="qr"` is requested.
- `backend="auto"` in `analyze` selects native degree-two GLMY for up to 128 vertices when available. SSCR selects its backend independently; `pairs.attrs["backend"]` reports it.
- `analyze(xs, genes, compression="off", backend="python")` selects the v0.4.0 computational path.

## Performance

**Pair analysis.** Across 248 benchmark graphs, the SSCR kernel agreed with incremental direct deletion and the preceding local-rank algorithm on **1,203,970,944 pair-by-level entries**. Median speedups were **65.56×** over direct deletion and **6.07×** over local rank. For the 56 graphs with 1,000 vertices, median peak working set fell by 49.92% relative to direct deletion. [Experiment design](docs/SSCR.md#interface-and-validation) · [Paired measurements](results/sscr_benchmarks.csv)

**Expression to representative paths.** In a separate comparison on three 39-gene single-cell panels, qdODE fitting and six-layer GLMY together ran **3.47× faster** than v0.4.0, with **30.16% lower peak working set**. All 18 paired runs were faster. This comparison ends before the optional pair scan.

| Stage | v0.4.0 | v0.5.0 | Speedup |
|---|---:|---:|---:|
| Network fitting | 4.187 s | 2.803 s | 1.49× |
| Six GLMY layers | 9.570 s | 0.921 s | 10.39× |
| Expression matrices to representative chains | 14.067 s | 4.049 s | 3.47× |

Times are sums of per-panel medians over six paired rounds on Windows x64 with one numerical thread, the default `raw` estimator and the native kernel. The complete analysis includes KKT checks and attribution. Peak working set fell from 230.18 to 160.75 MiB. GSE181919 and GSE103322 compare cell populations; GSE172577 is a technical split of one sample.

**Integral-space QR.** A shared factorization of the integrated basis represents all observations in at most 31 data rows per target. The compact objective retains the residual energy orthogonal to the basis. A quadratic lower bound screens the competing sign of the total external rate. Ambiguous fits return to the original observation design.

**GLMY reduction.** The native kernel streams three-step paths in filtration order. It compresses cycle coordinates and uses previously established relations to identify boundaries that reduce to zero. Birth tags reconstruct the representative paths in their original order.

With the fitted networks fixed, all **6,523 threshold positions, 1,410 intervals and 1,410 ordered representative chains** agreed exactly. Refitting from expression matrices preserved all 2,110 retained edges and their signs. Maximum absolute differences were $7.01\times10^{-12}$ for endpoint weights and $6.60\times10^{-12}$ for aligned curves. Betti curves agreed in all 18 layers at matched edge counts and in 2 of 18 at every numerical threshold. The largest fraction of a layer's threshold range affected by a shift was $5.69\times10^{-12}$.

[Derivations and ablation](docs/Reduction.md) · [Paired timings](results/reduction_timing.csv) · [Network checks](results/reduction_metrics.csv) · [Layer checks](results/reduction_layers.csv)

## Reproduction and attribution

Run `python -m unittest test_rewire test_threshold test_regularize test_acceleration test_sscr`, `python replay.py` and `python -m evidence.reduction` from the source directory. Native tests require both compiled modules in the imported package. The [v0.2.0 scripts](https://github.com/omics-odysseus/idop-rewire/tree/v0.2.0#setup) retain their original dependencies.

[Five-term derivation](docs/Mathematical-appendix.md) · [25 Lean declarations](proofs/Rewiring.lean) · [Solver theory](docs/Solver-derivations.md) · [Solver experiments](evidence/README.md)

The implementation builds on [idopNetworkAPP](https://github.com/Yu-Wang-0923/idopNetworkAPP), [idop-fast](https://github.com/omics-odysseus/idop-fast) and [idop-glmy](https://github.com/omics-odysseus/idop-glmy). Cycle-coordinate reduction follows [Chowdhury and Mémoli, Algorithm 2](https://samirchowdhury.github.io/assets/2018-pph.pdf#page=18). The [license](LICENSE) retains the MIT notices and the SciPy SLSQP adapter's BSD terms.
