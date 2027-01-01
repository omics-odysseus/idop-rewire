# idop-rewire

**Which structures survive every single and paired deletion but disappear when three genes are removed together?**

Jiaqi Tang · v0.6.0 · [Software series](https://doi.org/10.5281/zenodo.25317578) · [SSCR derivation](docs/SSCR.md) · [Computational reductions](docs/Reduction.md)

In a 200-gene GSE181919 source-replacement network, deleting any one or two of **KRT5, S100A14 and DSP** at filtration level 1068 preserves all 87 dimensions of the original first path homology. Deleting all three preserves 86. The remaining graph has Betti number 88: new classes mask the loss of an original class. Neither the Betti number alone nor a scan of all pairs detects this dependency.

**idop-rewire** fits signed gene contributions along the expression index (EI) with qdODE, separates five mechanisms of rewiring and locates the changes in directed paths using regular GLMY path homology. Version 0.6.0 extends **Shared-Support Cycle Reduction (SSCR)** from pairs to triples and quadruples. [Conditional SSCR](docs/Higher.md) tests a pair in different deletion backgrounds. [Fixed queries](docs/Point-queries.md) measure how often a discovery recurs in perturbed networks. A complementary [recovery analysis](docs/Cooperation.md) reconstructs alternative source teams for pair events.

## Quick start

Python 3.11 or later. From the directory containing the downloaded wheel:

```sh
python -m pip install ./idop_rewire-0.6.0-py3-none-any.whl
python -m idop_rewire --sscr
```

On 64-bit Windows with CPython, install `idop_rewire-0.6.0-cp311-abi3-win_amd64.whl` instead for native GLMY and SSCR. Use the native wheel for panel-wide discovery. The portable implementation is suited to examples and targeted checks. Native builds from source require C++17.

To test the installed wheel, run the demos outside the extracted source directory. From the source directory, use `python -I -m idop_rewire --sscr` to load the installed package.

The example has three parallel routes from x through A, B or C to y. At threshold 2 a return edge closes the cycle. **No pair has positive joint loss.** The triple has **q = loss = 1**: every proper subset can be removed without losing the original class. Run `python -m idop_rewire` for the two-population expression example. Neither command needs input files.

| Question | Entry point | Readout |
|---|---|---|
| Which pairs, triples or quadruples cause joint loss? | `study(xs, genes, orders=(3, 4))` or `follow(graph, orders=(3, 4))` | `joint`, `higher.intervals` |
| Does the pair depend on its background? | `conditional_joint(graph, pair, given)` | `q_base`, `q_given`, `delta` |
| Does the finding recur after perturbing edges? | `stability(graph, higher)` | `hits`, `draws`, `frequency` |
| Which sources can restore a class in a pair event? | `follow(graph)` | `cooperation`, `participation`, `plasticity`, `release` |

The default layer is `source` (column `d_source`). For a directed table with `source`, `target` and `weight`, specify `layer="weight"`. Team size counts deleted genes; the homology degree remains one.

## Worked examples

Run the Python blocks in order from the extracted source archive. The bundled `results/edges.csv` contains three 39-gene panels. The [200-gene case above](docs/Higher.md#panel-analysis) comes from the larger benchmark.

**Start with a network.** Reproduce the gene-pair example without refitting:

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

Each row reports a maximal interval `[start, stop)` with constant positive dimension. Unlisted pairs have zero joint score; their total loss can be positive. These intervals summarize dimensions; GLMY barcodes track individual classes. For a custom table with columns `source`, `target` and `weight`, call `joint(edges, "weight")` with one row per directed edge. Zero weights denote absent edges.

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

- `compression="auto"` accelerates `raw` with shared LASSO cross-products and integral-space QR. The `spectral` and `balanced` estimators use their original fitting paths unless `compression="qr"` is requested.
- `backend="auto"` in `analyze` selects native degree-two GLMY for up to 128 vertices when available. SSCR selects its backend independently; `pairs.attrs["backend"]` reports it.
- `analyze(xs, genes, compression="off", backend="python")` uses observation-space screening and fitting with Python path reduction.

## Higher-order and conditional SSCR

In GSE103322 at level 43, removing ITGB4 leaves the CD44–DSG3 joint score at one; removing TGFBI reduces it to zero. Neither triple has positive joint loss at that level. At levels 70–89 the pair scores zero on its own, but CD44, DSG3 and ITGB4 form a strict triple. A background effect and a three-gene dependency are different observations.

```python
from idop_rewire import higher_joint

g = edges[edges.GSE == "GSE103322"]
panel = higher_joint(g, orders=(), teams=[
    ("CD44", "DSG3", "ITGB4"), ("CD44", "DSG3", "TGFBI")
])
for row in panel.conditions.itertuples():
    if (row.gene_i, row.gene_j) == ("CD44", "DSG3") and row.first <= 43 <= row.last:
        print(row.given, row.q_base, row.q_given, row.q_team)
print(panel.intervals.query("q == loss")[["genes", "first", "last", "q", "loss"]])
```

For a gene panel, `follow(g, orders=(3, 4)).higher` or `study(xs, genes, orders=(3, 4)).higher` returns positive triples and quadruples in `intervals` and contrasts in `conditions`. Discovery selects teams with positive joint dimension at any level. Within each selected team, every focal pair is evaluated across **all** levels, including those with zero team score. Add `teams=` to include prespecified sets independent of discovery, or call `conditional_joint(g, ("CD44", "DSG3"), "TGFBI")` directly. The [rank formulas and interval conventions](docs/Higher.md) distinguish loss of a class from loss of its alternative representations.

## Rechecking a discovery

Three parallel arms illustrate strict joint dependence. The return edge closes a cycle at threshold 2. Removing any two arms leaves the third available.

```python
from idop_rewire import PointPlan, stability

arcs = {(i, j): 1.0 for z in "ABC" for i, j in [("x", z), (z, "y")]}
arcs["y", "x"] = 2.0
toy = pd.DataFrame([(i, j, w) for (i, j), w in arcs.items()],
                   columns=["source", "target", "weight"])
plan = PointPlan("ABCxy", [("A", "B", "C")], [2.0], reference=arcs)
q, loss, status = plan.scores(arcs)[0]
assert (q, loss) == (1, 1)
found = higher_joint(toy, "weight", orders=(3,))
print(stability(toy, found, "weight", draws=20, mixed=True, seed=17))
```

**Nine Source networks.** Across three series at 100, 200 and 500 genes, 3,535 triple and 4,740 quadruple records scored positively. Of these, 425 met the strict criterion at one or more levels. Counts are per network; GSE172577 uses a technical split. [Panel results](docs/Higher.md#panel-analysis)

**Perturbation analysis.** On 600 perturbed graphs, the fixed-query engine reproduced all 415,600 joint scores from interval recomputation. The median time for this step fell from 130.68 s to 1.70 s in paired workload benchmarks. [Derivation, Lean proofs and timings](docs/Point-queries.md)

## Source cooperation

Which sources can jointly restore a lost class when two directed edges are unavailable? A minimum-size team may not be the only solution. A larger, irreducible team can support the same class through different edges. The new [cooperation analysis](docs/Cooperation.md) reconstructs these alternatives and tracks when the logic changes across thresholds.

```python
from idop_rewire import cooperate

rules = cooperate(edges[edges.GSE == "GSE181919"], layer="source")
print(rules.events, len(rules.pairs), len(rules.conflicts))
```

The same entry point accepts a fitted Network or a Trace. Use `rules.effects` for individual edge dependencies, `rules.first` for deletion controls, and `rules.segments` for interval-specific AND/OR rules.

## From cooperation to private freedom

In one source-replacement graph, ETS2 and MYC form a minimal rescue team both before and after TUBB4B → ATF4 enters the filtration. The team stays the same. With MYC fixed, the number of target-relevant ETS2 configurations rises from 1 to 16. Three binary choices come from existing redundancy and one from a newly relaxed relation. The same gain occurs later without this edge when CSNK2B → ATF4 enters. [Mechanism and scope](docs/Plasticity.md)

```python
from idop_rewire import follow

analysis = follow(result, layer="source")
print(analysis.participation.genes)
print(analysis.plasticity.intervals)
print(analysis.release.attribution)
print(analysis.release.switches)
```

`study(xs, genes, layer="source")` fits the two matrices once and uses one rewiring layer for persistence, joint loss, minimal teams, participation, private and shared freedom, and release. It computes H0 and H1 by default. Set `max_dim=2` for H2 and choose `max_paths` for the panel size. A graph with no cooperative recovery returns empty event tables. `follow(result)` reuses an existing trace; `follow(edges)` starts at joint loss on one directed network.

## How joint loss is measured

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

For three or four genes, intersect the spaces that survive deletion of all but one team member. The surviving dimension lost only on deletion of the entire team is

$$
q_T=\dim\left(\bigcap_{i\in T}U_{T\setminus\{i\}}\right)-\dim U_T,
\qquad \ell_T=\dim H_1(G)-\dim U_T.
$$

The output column `loss` is $\ell_T$. A **strict** dependency has $q_T=\ell_T>0$. When $0 < q_T < \ell_T$, part of the loss already occurs with smaller subsets. [Derivation](docs/Higher.md) · [Formal results](proofs/HigherSSCR.lean)

## Computational reuse in v0.6.0

For panels with more observations than genes, the raw estimator shares standardized cross-products across target genes and repeats boundary-sensitive selection in observation space. In degree-one path homology, a permanently missing shortcut requires only the two edge indices of its first path. The cooperation analysis reuses the graph and filtered boundary index, then solves each withdrawal configuration in coordinates shared by its affected teams. [Derivations and numerical decisions](docs/Reduction.md)

<details>
<summary>Earlier benchmarks: v0.5.0 pair SSCR, qdODE and GLMY</summary>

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

</details>

## Reproduction and attribution

Run `python -m unittest test_rewire test_threshold test_regularize test_acceleration test_sscr test_cooperation test_restriction test_participation test_study test_higher test_points`, `python replay.py` and `python -m evidence.reduction` from the source directory. Native tests require all four compiled modules in the imported package. The [v0.2.0 scripts](https://github.com/omics-odysseus/idop-rewire/tree/v0.2.0#setup) retain their original dependencies.

[Five-term derivation](docs/Mathematical-appendix.md) · [Rewiring proofs](proofs/Rewiring.lean) · [Higher SSCR proofs](proofs/HigherSSCR.lean) · [Solver theory](docs/Solver-derivations.md) · [Solver experiments](evidence/README.md)

The implementation builds on [idopNetworkAPP](https://github.com/Yu-Wang-0923/idopNetworkAPP), [idop-fast](https://github.com/omics-odysseus/idop-fast) and [idop-glmy](https://github.com/omics-odysseus/idop-glmy). Cycle-coordinate reduction follows [Chowdhury and Mémoli, Algorithm 2](https://samirchowdhury.github.io/assets/2018-pph.pdf#page=18). The [license](LICENSE) retains the MIT notices and the SciPy SLSQP adapter's BSD terms.
