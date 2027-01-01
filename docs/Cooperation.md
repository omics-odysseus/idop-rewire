# Source cooperation across a directed filtration

For a jointly supported GLMY class, which new directed edges can represent that class while avoiding a third vertex? Which solutions survive the deletion of two edges? Which larger groups can substitute when a shorter route fails?

## Inputs

Use `cooperate(network)` on one fitted Network, its Trace, or its directed edge table. The default layer is source replacement. Choose a component name for its `d_` column, `total` for total energy or `weight` for a custom column. Provide distinct labels without the field separators > + ; |. Use one row per directed non-loop edge. The direction follows source → target. Nonzero absolute weights enter in ascending order, with tied edges added together. A level interval [a,b] includes both indices (starting at 1); its weight interval is [w_a,w_{b+1}). The last open interval has no finite width fraction.

## 1. Allocation

The target is a one-dimensional joint-loss event indexed by a pair of vertices and its birth level. Events with multiple target dimensions at the same index require a separate class selection. For each admissible omission, work over $\mathbb F_2$ in the quotient by the fixed background and available path boundaries. The original target has coordinate $q$. Let $U_A,U_B$ be the spans of eligible post-birth arrows grouped by source.

If $q=u+v$ with $u\in U_A$, $v\in U_B$, then all such pairs are $(u+z,v+z)$ with $z\in U_A\cap U_B$. Thus the number of distinct divisions is $2^h$, where $h=\dim(U_A\cap U_B)$. The raw count and exponent appear in `pairs`. In `divisions`, the target's fundamental-circuit component removes unrelated degrees of freedom. Private changes of representatives do not create new allocations. The strict window ends when a single source first suffices.

## 2. Edge dependence

For a specific allocation, distinguish disallowing an arrow in a representative from removing the arrow and the two-paths using it. In `effects`, direct means no allocation remains under the former restriction. Hidden means the former restriction admits a solution but deletion leaves none. Plastic means deletion reduces the choices without exhausting them.

For two arrows, let $I$ count allocations feasible under each single deletion and $J$ those still feasible under simultaneous deletion. `conflicts` records intervals with $I>J$, with loss fraction $1-J/I$. This tests compatibility of the witnesses, not just the number of surviving classes.

## 3. Restoration

For fixed forbidden arrows the required class is attainable by a set of sources $T$ exactly when
$$
 q\in\sum_{u\in T} U_u
 \quad\Longleftrightarrow\quad
 \forall y:\ y^\top q=1,\quad
 \exists u\in T:\ y^\top U_u\ne 0.
$$
Here the last condition means that a column in $U_u$ has nonzero pairing with $y$. The converse follows by separating a vector outside a subspace with a linear functional. Each witness defines a disjunction of sources; the conjunction of those clauses describes feasibility. Minimal hitting sets give all inclusion-minimal teams. For example, A AND (B OR (C AND D)) has teams A+B and A+C+D. Only the first has minimum cardinality.

`recovery` reports the minimum-size solutions and obligatory vertices over each merged conflict window. `first` compares original, both single deletions and double deletion at the first level. `alternate` asks for the next best option when a unique single rescuer is also excluded. Full logic is traced for first windows with at least one original pair lost completely and a minimum of at least two rescuers. `contexts` summarizes these cases, `teams` includes witness arrows at entry and `controls` tests the larger teams against the undeleted and singly deleted graphs. Join tables by case within the same analysis.

## 4. Persistence

As the fixed-deletion graph grows, feasible teams remain feasible. A previously minimal team can become redundant. A blocking clause expires at the first level where a solution exists without its members. Recompute only at the earliest expiry. `segments` gives the exact rule by interval, `lifetimes` records minimal teams and blocking clauses, and `switches` checks whether new teams can use only older selectable arrows at the new level. Filtration is by edge magnitude, not elapsed biological time.

## Implementation

Boundary restriction retains unaffected basis rows and solves only for rows touching removed edges. It imposes zero coefficients both on removed edges and on two-paths traversing them. Dependent rows keep their original filtration dates; earlier unaffected terms can be subtracted without changing the filtered span. Background and single-deletion controls are reused only within the same event, omission and level. Dual elimination absorbs clauses implied by known witnesses before expanding products. Enumeration is output-sensitive: the number of irreducible teams can grow exponentially.

From the source tree, run `python -m unittest test_cooperation test_restriction` to check the logic against exhaustive tiny examples and filtered boundary spans against direct reconstruction.
