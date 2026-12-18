# idop-rewire

**How different are two networks, and where do they differ?** A gene can keep the same partners and total outgoing weight while shifting its influence between targets. idop-rewire measures that redistribution, follows it along a shared expression index (EI) and links individual paths to the fitted contributions on each edge.

In the [Boechera leaf and root example](https://github.com/Yu-Wang-0923/idopNetworkAPP/tree/4b75602e3c5f9831fd9e59c9adea1323ec904936/examples/bioinformatics_2026), **M4 → M5** contributes most to the distance at log(1 + EI) ≈ 4.319. A one-dimensional barcode interval there is represented by five other edges on two routes:

- **M3 → M5 → M4**
- **M3 → M1 → M6 → M4**

The interval opens when M5 → M4 enters and closes when M1 → M4 enters. Exchanging the complete profiles of these two incoming edges in both groups leaves the distance (0.5462) and the top edge unchanged at that position, but the interval disappears.

## Start with two networks

A gene can keep the same partners and total outgoing weight while shifting its influence from one target to another. In this simulated example, A shifts from 3:1 to 1:3 and B shifts in the opposite direction. Every gene keeps its in-degree, out-degree and total incoming and outgoing weights.

For edge tables, use [network_score.py](network_score.py) with NumPy and pandas.

```python
import pandas as pd
from network_score import score_networks

edges = pd.DataFrame([
    ("A", "C", 3, 1),
    ("A", "D", 1, 3),
    ("B", "C", 1, 3),
    ("B", "D", 3, 1),
    ("E", "F", 2, 2),
], columns=["source", "target", "ref", "case"])

s = score_networks(edges, genes=list("ABCDEF"))
print(round(s.D, 3))  # 0.4
print(s.genes[["in", "out", "total"]])
print(s.edges[["source", "target", "delta", "share"]])
```

A and B account for the outgoing shift, C and D for the incoming shift. Averaging the two perspectives assigns 25% of the change to each of these four genes.

Use the same genes and weight definition in both networks. Include isolated genes in the gene list. Supply one row per directed pair, using zero for a missing edge. Each network needs a nonzero total absolute weight after removing self-loops.

## Start with single cells

After [setup](#setup), pass two cell-by-gene count matrices with the same gene panel. Dense arrays, pandas DataFrames and SciPy sparse matrices are supported. These counts are simulated.

```python
import numpy as np
from shared_static import fit_static
from pipeline import compare, ei_profile, profile_table

rng = np.random.default_rng(34)
genes = list("ABCDEFGH")
x, y = rng.poisson(0.6, size=(2, 512, len(genes)))

ref = fit_static(x, genes, lasso_alpha=0.05)
case = fit_static(y, genes, lasso_alpha=0.05)
out = compare(ref, case)
print(round(out.score.D, 4))
print(out.score.genes.head())
print(ei_profile(out).head())
print(profile_table(out).head())
```

[SharedStatic](shared_static.py) reuses one integrated basis across targets in a first-order monotone fit. Each retained observation enters the loss at its own EI coordinate. Higher orders and pruning use the upstream solver. For precomputed inputs, `shared_static.compare_static(ref, case, **fit_options)` accepts a tuple of (sampled curves, observations, power parameters) for each group.

The original idop-fast route remains available as `pipeline.fit_panel`. Its optional variant `fit_tie_mean` retains all cells in the power-law fit, then averages each gene's transformed responses at identical EI positions before interpolation. Reversing and shuffling 16 simulated count matrices gave D = 0 in all 32 comparisons with this option.

```python
import numpy as np
from pipeline import fit_tie_mean, compare

rng = np.random.default_rng(34)
genes = list("ABCDEFGH")
x = rng.poisson(0.6, size=(512, len(genes)))
a = fit_tie_mean(x, genes)
b = fit_tie_mean(x[rng.permutation(len(x))], genes)
print(compare(a, b).score.D)  # 0.0
```

## Start with fitted curves

This small synthetic example has the same normalized mean weights in both networks, but opposite signs at the middle position. Each key is a directed pair and each value is a signed contribution curve.

```python
from pipeline import Panel, compare, at_positions

genes = list("ABCDE")
axis = [0., 1., 2.]  # log(1 + EI)
pairs = ["AB", "BC", "AD", "DE", "EC", "DC"]

def make_panel(sign):
    curves = {tuple(edge): [0, sign * i, 2 * i] for i, edge in enumerate(pairs, 1)}
    return Panel.from_curves(genes, axis, curves)

out = compare(make_panel(1), make_panel(-1))
print(out.score.D)  # 0.0
for k, t, point in at_positions(out):
    if point is None:
        continue
    print(t, round(point.score.D, 3))
    for rep in point.representatives:
        if rep.dimension == 1:
            steps = point.edges_for(rep)
            print(steps[["source", "target", "D_part"]])
            edge = steps.iloc[0]
            print(out.curve(edge.source, edge.target))
```

Use the same ordered nodes and grid length in both groups. For different grid ranges, `compare` interpolates onto their overlap and subtracts each contribution at the new starting point. Reuse a fitted panel across comparisons.

## Reading the results

1. **Overall D.** Compare signed edge weights averaged on the shared grid. Divide each network's weights by their total absolute mass. Half the sum of absolute differences between normalized weights gives D, between 0 and 1.
2. **Edges and nodes.** In `out.score.edges`, `delta` is the raw case-minus-reference difference and `D_part` is the contribution to D. Contributions sum to D. Nodes are ranked by the mean of their incoming and outgoing contribution percentages.
3. **Position-specific D(EI).** `ei_profile(out)` applies the distance to each position before averaging, without refitting or computing new barcodes. A position with zero non-self mass in either network has no score. Overall D and the mean of D(EI) are different quantities.
4. **Paths and barcodes.** At each position, `at_positions(out)` adds edges by increasing positive `D_part`, with ties entering together. Intervals span thresholds within one position. `profile_table(out)` summarizes the intervals and final Betti numbers. A finite interval can occur even when the final Betti number is zero.

## Benchmark

With 88 paired plants, the average rewiring graph had no one-dimensional interval. Four of the 29 scorable positions did. Among 26 within-target exchanges preserving overall and position-specific distance and the leading edges, 14 changed the one-dimensional interval count at one or more positions.

On the same upstream data, shared integration plus idop-glmy was faster in 38 of 40 matched single-threaded runs. Median runtime fell from 4.138 to 3.091 s for the 84-OTU leaf network and from 1.934 to 1.743 s for the paired six-module workflow. Both implementations used the same comparison code in the paired task. Checked weights, contribution curves, interval endpoints and representatives matched exactly.

## Setup

For edge tables alone, use NumPy and pandas. For all examples use Python 3.10+ and the [idop-fast v0.1.1](https://github.com/omics-odysseus/idop-fast/tree/v0.1.1), [idop-glmy v0.1.0](https://github.com/omics-odysseus/idop-glmy/tree/v0.1.0) and [idopNetworkAPP 4b75602e](https://github.com/Yu-Wang-0923/idopNetworkAPP/tree/4b75602e3c5f9831fd9e59c9adea1323ec904936) numerical sources. From a fresh copy of this directory in a Python environment:

```sh
python -m pip install "numpy>=1.26" "pandas>=2" "scipy>=1.13" "scikit-learn>=1.7" "cvxpy>=1.6"
git clone --branch v0.1.1 --depth 1 https://github.com/omics-odysseus/idop-fast.git
git clone --branch v0.1.0 --depth 1 https://github.com/omics-odysseus/idop-glmy.git
git clone --filter=blob:none --no-checkout https://github.com/Yu-Wang-0923/idopNetworkAPP.git
git -C idopNetworkAPP checkout 4b75602e3c5f9831fd9e59c9adea1323ec904936 -- packages/idopnetwork/src/idopnetwork/__init__.py packages/idopnetwork/src/idopnetwork/curve_fitting packages/idopnetwork/src/idopnetwork/network/construction.py packages/idopnetwork/src/idopnetwork/network/static_idop.py packages/idopnetwork/src/idopnetwork/network/_monotone_solver.py
```

On Linux or macOS:

```sh
src="$PWD/idopNetworkAPP/packages/idopnetwork/src"
export PYTHONPATH="$PWD/idop-fast:$PWD/idop-glmy:$src:$src/idopnetwork/network"
python -m unittest test_network_score test_pipeline
```

On Windows PowerShell:

```powershell
$src = "$PWD/idopNetworkAPP/packages/idopnetwork/src"
$env:PYTHONPATH = "$PWD/idop-fast;$PWD/idop-glmy;$src;$src/idopnetwork/network"
python -m unittest test_network_score test_pipeline
```

Shared integration adapts code from Yu Wang's idopNetworkAPP. The upstream copyright and MIT permission notice are retained in [LICENSE](LICENSE).

Jiaqi Tang · [Cite the software](https://doi.org/10.5281/zenodo.25317578)
