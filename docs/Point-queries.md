# Fixed queries and perturbation stability

Use `higher_joint` for discovery across a filtration and `stability` for a second question: **does this deletion still have the same joint property at a fixed threshold when the graph changes?** The score and the total loss remain separate. In particular a single gene can account for a loss even when the joint score of a triple is zero.

## Selection and estimand

For each discovered team form the union of consecutive intervals satisfying $q_T>0$. Separately, do the same for $q_T=\ell_T>0$. Choose the widest run in log weight for each predicate (earliest in a tie), clipping its right endpoint to the largest observed nonzero magnitude. The probe is the geometric midpoint. A terminal run limited to the final observed level has zero observed width and is probed at that level. The return column `strict` identifies which predicate was used for both selection and scoring.

Each draw multiplies nonzero magnitudes by $\exp(\sigma Z)$ with independent standard normal $Z$. The paired mixed arm additionally removes each original arc with probability $\sigma$. For $m$ original arcs and $r$ available non-loop nonedges, sample $\min(m,r)$ nonedges without replacement, insert each independently with probability $\sigma$, and assign a resampled original magnitude with the same log perturbation. The fixed node universe consists of endpoints of the original nonzero layer. `frequency` is the fraction of perturbed graphs satisfying the specified predicate, conditional on that original query. It measures perturbation stability rather than sampling uncertainty across donors.

## A certificate for reusing a score

At a fixed cutoff, two graphs share a team $T$ with the same active incident arcs. Identify the incident arc coordinates by ordered endpoints. Write $\pi$ for projection onto these coordinates, $Z$ for cycles and $D$ for regular path boundaries. Three spaces determine the two scores:

$$
B=\pi D,\qquad C=\pi Z,\qquad
W_i=B+\pi Z_{-(T\setminus\{i\})}.
$$

The [projected-rank identities](Higher.md#projected-ranks) give
$q_T=\dim\bigcap_i W_i-\dim B$ and $\ell_T=\dim C-\dim B$.

**Proposition.** Suppose the projected generators of each graph lie in the boundary span of the other, and the weak components of the exterior graph induce the same partition of the exterior endpoints of incident arcs. Then both graphs give identical $(q_T,\ell_T)$.

**Proof.** Mutual inclusion identifies $B$. A vector on the marked arcs lifts to a cycle exactly when every marked vertex and every exterior block has even incidence: necessity follows by summation, and sufficiency by joining the remaining odd endpoints in pairs within each block. Thus $C$ is unchanged. Restoring only vertex $i$ allows precisely the span of pairs of its exterior arcs in the same block. The partition and $B$ therefore determine every $W_i$, proving the result. A remote bridge can change the partition, and a shortcut can change $B$ even if it touches no marked vertex. Both effects are tested in [test_points.py](../test_points.py).

`PointPlan(nodes, teams, thresholds, reference=weights)` prepares a query list. `scores(weights)` takes a mapping from directed endpoint pairs to signed weights and returns one row per query: joint dimension, total loss, and evaluation code. Code 2 denotes identical active graphs, 1 a sufficient local certificate, and 0 recomputation. The native engine checks incidence, surviving boundary witnesses in both directions and the terminal partition. An inconclusive check leads to recomputation. The portable engine recomputes directly in dual coordinates. Zero weights are absent and equal magnitudes enter together. For batched inputs use `arrays(endpoints, weights)` with zero-based indices in the supplied node order.

## Formal results

[HigherSSCR.lean](../proofs/HigherSSCR.lean) uses the Lean 4.24 standard library. Its hypotheses expose the finite binary dimension counts and the projected representation above. `faces_iff_proper` proves that the maximal proper deletions suffice. `positive_iff` characterizes a nonzero defect by a surviving class with no representative after the full deletion. `strict_iff` characterizes $q_T=\ell_T>0$, and `conditional_bounds` gives $0\le q_T\le q_{ij\mid B}\le\ell_T$. `mutual_cover` and `certified_reuse` establish the span and score equalities used for reuse. These statements concern the mathematics; the native and Python implementations are checked against direct deletions.

## Matched workload

The three 200-gene Source networks provided 1,957 general and 121 strict probes. For each network we generated 100 pairs of weight and mixed perturbations at $\sigma=0.05$, with NumPy seed components `[721037, numeric_series_id, draw, 0]` starting at draw zero. For the public interface pass `seed=(721037, numeric_series_id)` and `mixed=True`, preserving input arc order. The resulting 600 graphs yielded 415,600 comparisons.

| Implementation | Median time (s) | Median peak working set (MiB) |
|---|---:|---:|
| Full targeted interval and conditional tables (legacy) | 130.682 | 164.48 |
| Fixed queries, original perturbation generator (direct) | 9.733 | 148.26 |
| Batched generator, no reuse (vector) | 1.785 | 147.98 |
| Batched generator, reuse in both arms (reuse) | 1.718 | 148.27 |
| Batched generator, reuse in weight arm only (hybrid) | 1.704 | 147.47 |

[Kernel timings](../results/point_timings.csv) are from three interleaved single-thread runs per method on Windows x64 before packaging. Sum the three network times within a run and count the process peak once. Timing includes plan preparation, baseline checks, perturbation generation and scoring of the fixed queries, with the graphs and query lists in memory. The comparison is **within v0.6.0**, between computing full interval tables to extract point answers and computing only the requested answers. It excludes qdODE fitting and discovery.

[All joint scores](../results/point_validation.csv) agreed. This validation table attempts reuse in both arms. The interval API reports loss only for positive joint scores; an [independent full-edge check](../results/point_loss.csv) verified total loss at every query. Among 180,339 queries with zero joint score, 171,267 had positive total loss.
