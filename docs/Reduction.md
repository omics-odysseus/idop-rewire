# Accelerating qdODE estimation and persistent path reduction

## 1. Integrated coordinates

### Shared LASSO products

For standardized observations $Z$, define $C=Z^\top Z$. For response $j$ and ordered predictors $I=\{1,\ldots,p\}\setminus\{j\}$, the quadratic loss is

$$
\frac{C_{jj}-2b^\top C_{Ij}+b^\top C_{II}b}{2n}.
$$

The raw solver reuses these products when $n>p$ and compression is enabled. Moving to the next response replaces a single row and column of the predictor Gram matrix. The fitting penalty remains $0.1\lVert b\rVert_1$. Near-duplicate predictors or an active coefficient or inactive dual margin within solver tolerance trigger direct observation-space screening. The two implementations have the same objective, with different floating-point evaluation orders.

### Integrated basis

For each population, let $t_i=\log(1+\mathrm{EI}_i)$, with one row per observation, including tied values. The original fitter interpolates normalized rates linearly between $K=30$ knots. Let $\phi_k$ be the corresponding hat functions and define

$$
H_{ik}=\int_{t_{\min}}^{t_i}\phi_k(u)\,du.
$$

On a segment of width $w$, traversing a distance $d$ from the left endpoint adds $d-d^2/(2w)$ and $d^2/(2w)$ to the two local coordinates. The drift column is $H\mathbf 1$. Combining knot rates, target-specific selection and column scaling into $B$ gives the data design $X=HB$ in exact arithmetic.

Take the thin factorization $H=QR$ once per population. For the scaled response $y$ and coefficient vector $x$,

$$
\|Xx-y\|_2^2=\|RBx-Q^\top y\|_2^2+\|y-QQ^\top y\|_2^2.
$$

The second term is retained as one constant residual row. The optimizer receives at most 31 data rows, followed by any explicit penalty rows. Every observed EI contributes to the projection. The original observation design remains available for evaluation, constraints and refitting. Basis integration by cumulative trapezoids and by integrated hats can round differently.

## 2. Numerical decisions

The default `compression="auto"` uses the compact path for `raw` when there are more than 31 observations. `spectral` and `balanced` retain their original fits by default; `compression="qr"` also enables compact trials for those estimators. `compression="off"` uses the original fit for every target. In `fit.reductions` the key is (group index, target label).

| Route | Calculation |
|---|---|
| `qr` | Compact solve, with branch comparison on the observation design |
| `face_qr` | Compact solution checked against a separate QR of the original augmented data |
| `one_sign` | Solve one sign on the original observations after assessing the opposite branch |
| `original` | Original fit, including automatic retries and small or exact fits |

Unresolved curvature, ambiguous branch comparisons and infeasible or failed compact solves lead back to the observation design. For the rank-deficient raw branch, a candidate active face with null-space basis $Z$ must satisfy $\epsilon_{\rm mach}\|A\|_F^2 \leq 10^{-11}\sigma_{\min}^2(AZ)$ for compact design $A$ when free directions exist. The compact endpoint and the independent augmented-QR endpoint must agree within $5\times10^{-12}$. The corresponding loss spacing must resolve the strict stopping tolerance. These are numerical screening parameters calibrated during development, not a bound on the statistical error.

### Screening one sign of the total external rate

Let $f(x)=\tfrac12\|Xx-y\|^2+\tfrac\lambda2\|x_{1:}\|^2$ with unpenalized first coefficient, Hessian $K$ and constraints $Cx\ge h$. For a trial $z$, nonnegative multipliers $\mu$ and $r=\nabla f(z)-C^\top\mu$, minimizing the quadratic Lagrangian gives the lower bound

$$
f^\star \ge f(z)-\mu^\top(Cz-h)-\tfrac12 r^\top K^{-1}r .
$$

Writing $X=[t,W]$, $a=t^\top t$, the Schur complement is bounded below by $\lambda I$. Hence

$$
r^\top K^{-1}r \leq r_0^2/a+
\|r_{1:}-W^\top t\,r_0/a\|_2^2/\lambda .
$$

An auxiliary nonnegative least-squares problem proposes both branches. The code evaluates the bound using the observation design, with feasibility slack and floating-point margins. A proposed winner is accepted only after its original objective clears the opposite lower bound. Otherwise the original solver evaluates the branches. Endpoint KKT verification can separately request a missing sign. The screen concerns the **total external rate** of a target, not the sign assigned to every source.

## 3. Terminal regular path boundary

For terminal $H_1$ reduction a two-step path has at most one permanently missing face. Its first occurrence fixes the pivot above all allowed edges. Subsequent paths with the same missing shortcut cancel that pivot by adding the first path's two edge coordinates over $\mathbb F_2$. A shortcut appearing later in the filtration retains its actual row. This preserves the original order of columns and representatives.

The cooperation pipeline reuses one filtered graph and one boundary index across source assignments, participation, changes in freedom and withdrawal experiments. Within a release event, an identical set of withheld arrows and filtration endpoints defines a single coordinate system. Team restrictions are applied to its columns before solving for local freedoms.

For a network with persistent homology requested through degree two, the terminal operation is reduction of $\partial_3$. The C++17 kernel enumerates regular three-paths in insertion order, represents the active column by 64-bit words, and stores sparse tails for pivot columns.

### Ordered cycle coordinates

Fix the reference filtration and tie order. Split the final allowed two-paths into indices $I$ and $J$ according as the corresponding column of $\partial_2$ reduces to a nonzero column or to zero. Keep every additional regular face $M$ that never enters the filtration, in order of first occurrence after the allowed faces. Let $\pi$ retain $J\cup M$.

For $v\in\operatorname{im}\partial_3$, the identity $\partial_2 v=0$ in the ambient regular path complex implies that $\pi v=0$ only if $v=0$: the columns at $I$ are independent. Moreover, a nonzero $v$ with a missing face has its leading index in $M$. Without a missing face, a leading index in $I$ would express an independent column through its predecessors. Thus projection preserves the leading index under the retained ordering, and each elimination step commutes with $\pi$.

Each stored birth tag $z_j$ contains $j$ and earlier indices from $I$. For a reduced boundary $v$ paired with an allowed birth, all missing coordinates have cancelled. Its exact lift is

$$v=\bigoplus_{j\in J:\,(\pi v)_j=1}z_j.$$

Both sides are cycles with the same retained coordinates. Essential representatives use their original tags. Paths are emitted in reference order.

### Quotient-space zero certificates

Let $W_t$ be the span of projected columns preceding column $t$, and let $e_i$ denote a retained coordinate vector. A disjoint-set structure with a zero element stores implications of short reduced relations:

$$ e_i\in W_t\ \Rightarrow\ i\sim0,\qquad e_i+e_j\in W_t\ \Rightarrow\ i\sim j.$$

Every merge remains valid as the span grows. A new boundary has at most four terms. If each nonzero component occurs an even number of times, the projected boundary belongs to $W_t$. Its reduced column is zero. All other columns follow the ordered reducer. The disjoint-set roots never replace the pivot rows or representative coefficients.

For a graph with directed edges entering in the order `21 31 30 23 10 02 13 32 03 01 20 12` (`21` means 2 → 1), the 33rd path `0310` retains the four coordinates `310`, `031`, `030` and `010`. Earlier reduced columns certify that the first two are zero in the quotient and that the last two are equal. This four-term boundary vanishes before pivot elimination. This is checked in [the four-vertex tests](../test_acceleration.py). The test only skips columns of the terminal boundary, where no higher-degree birth tags are required.

## 4. Integrated benchmark

Six paired rounds per panel compared the v0.4.0 implementation with the integrated native candidate. Each run started in a separate process; execution order alternated, with three first positions per version and panel. Computation was serial with a single numerical thread. Both versions used the same 39 genes, `solver="raw"`, `mode="quick"`, `matching="contrast"`, six layers, `max_dim=2`, `max_paths=120000` and representative recovery. The timed path starts with the expression matrices in memory and ends with the full trace. Reading counts, importing modules, compilation and interprocess transfer are outside that interval. The peak is the highest Windows process working set, including the numerical runtime.

| Panel | Population sizes | v0.4.0 wall (s) | v0.5.0 wall (s) | Relative speed |
|---|---:|---:|---:|---:|
| GSE181919 | 810 / 4,829 | 6.489 | 1.534 | 4.23× |
| GSE103322 | 1,427 / 788 | 5.507 | 1.496 | 3.68× |
| GSE172577 | 5,415 / 5,414 | 2.071 | 1.019 | 2.03× |

GSE181919 compares adjacent epithelial and malignant populations. GSE103322 contrasts non-nodal and nodal malignant populations. GSE172577 is a technical control: the cells of GSM5258385 were permuted using NumPy default_rng with seed 20261222 and split in half. See the [panel definitions](Numerical-study.md). Data and counts are represented here by aggregate measurements.

| Stage | v0.4.0 (s) | v0.5.0 (s) | Faster pairs |
|---|---:|---:|---:|
| Fitting, excluding KKT | 4.1873 | 2.8028 | 16/18 |
| Fitting through attribution, including KKT | 4.4952 | 3.1092 | 15/18 |
| GLMY trace, including masking | 9.5697 | 0.9214 | 18/18 |
| Complete analysis | 14.0670 | 4.0485 | 18/18 |

Each row sums three per-panel medians. Medians of separate stages need not add up to the median wall time. The maximum working set decreased from 230.18 to 160.75 MiB. Benchmark environment: Windows x64, CPython 3.12.14, NumPy 2.3.5, SciPy 1.16.3, pandas 3.0.1, scikit-learn 1.7.2 and MSVC 19.50. Performance comparisons refer to the raw estimator with the native kernel.

### Output comparisons

Of 234 population–target pairs, 29 used the full-rank compact route, 19 passed the reduced-face check, 183 used one original-design sign branch and three used the original two-branch route. The number of fitted targets using each route is distinct from the number of optimizer calls.

- **Refitting from counts.** The LASSO masks, KKT zero masks, 2,110 retained population-specific directed edges and their endpoint signs agreed. Of these edges, 215 endpoints differed numerically. Maximum absolute differences were $7.01\times10^{-12}$ for endpoint weights, $6.60\times10^{-12}$ for aligned curves, $2.55\times10^{-12}$ for integrated edge discrepancies, and $6.20\times10^{-12}$ for the five target terms.
- **Two filtration comparisons.** At matched cumulative edge counts with ties grouped, all 18 layers agreed in Betti curves, interval multisets and ordered representative paths. At the union of the two sets of numerical thresholds, the Betti functions agreed everywhere for 2 of 18 layers. The largest sum of disagreement interval widths divided by the maximum threshold within a layer was $5.69\times10^{-12}$.
- **Holding the network fixed.** Passing the same v0.4.0 fit to both trace implementations produced identical edge tables, Betti tables at 6,523 threshold positions, 1,410 intervals and 1,410 ordered representatives with 10,153 individual paths.

The [36 timings](../results/reduction_timing.csv) cover all rounds. The [network comparisons](../results/reduction_metrics.csv) and [layer comparisons](../results/reduction_layers.csv) report one copy of the per-panel checks, which agreed across rounds. Fixed-input comparisons were performed once per panel. Run `python -m evidence.reduction` from the source root to summarize the timings. With the native wheel loaded, `evidence.reduction.compare(xs, genes)` contrasts reference and fast paths on supplied matrices.

### Isolating the terminal algorithm

A separate four-way experiment on the same panels used the development C++ kernel, rotating the four methods over four rounds while reusing each degree-two state. The integrated native module uses the same ordered reduction with a CPython interface. These are terminal timings from that ablation, separate from the complete stage timings above.

| Terminal reduction | Seconds | Pivot additions |
|---|---:|---:|
| Python reference | 12.470 | 36,912,375 |
| Ordered sparse C++ | 1.127 | 36,912,375 |
| + Cycle coordinates | 0.900 | 36,912,375 |
| + Quotient test | 0.647 | 29,632,178 |

The zero test bypassed 301,463 of 983,898 columns including empty projections. Relative to compression alone, it removed 7,280,197 pivot additions and reduced terminal time by 28.12%. Both optimizations together reduced terminal time by 42.54% relative to the ordered C++ reducer. The [ablation timings](../evidence/terminal_times.csv) give the run order and individual measurements.

The core tests compare the reference and native outputs for all 4,096 four-vertex loop-free edge subsets with a fixed tied weighting, 240 seeded weighted digraphs and three complete digraphs with equal weights. Detailed tests also cover objective values, gradients, retry paths and sparse inputs.

## Related algorithms

- [Chowdhury and Mémoli, SODA 2018, Algorithm 2](https://samirchowdhury.github.io/assets/2018-pph.pdf#page=18) removes unmarked coordinates before path-boundary reduction. [Bauer, Kerber and Reininghaus](https://arxiv.org/abs/1303.0477) give the related negative-row compression principle for persistent homology.
- [PathHomFast](https://github.com/WeilabMSU/PathHom/blob/0184cfa8b5f2fd44d4132853871467a9d6d08e4d/pathhomfast/low_dimensional.py#L462-L481) uses fundamental-cycle coordinates in degree one.
- [Compressed annotation matrices](https://arxiv.org/abs/1304.6813) group equal annotations in persistent cohomology. [phlite](https://github.com/tomchaplin/phlite/blob/0298619eaaecfa3c7ea93bf68a8b30d2cb5966b0/phlite/src/union_find.rs#L1-L36) provides incidence reduction for matrices with at most two entries per column. The present reducer uses short relations to certify individual zero columns within a mixed-support terminal matrix, retaining the ordered reduction for reconstruction.

The extension uses the v0.4.0 path ordering and lower-degree implementation. See [LICENSE](../LICENSE) for attribution and license terms.
