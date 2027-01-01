# Higher-order and conditional shared support

One graph, one edge layer, one completed threshold. All ranks below are over $\mathbb F_2$ for regular path homology. For $Z=\ker\partial_1$, $D=\operatorname{im}\partial_2$, set $H=Z/D$. Write $Z_{-A}$ for the cycles avoiding vertices in $A$. The subspace

$$
U_A=(Z_{-A}+D)/D=\operatorname{im}(H_1(G-A)\longrightarrow H)
$$

retains the original classes represented after deleting $A$. Thus $A\subseteq B$ implies $U_B\subseteq U_A$. The [pair construction](SSCR.md) is the order-two case.

## Two questions

For a set $T$ of $k$ genes and $F_i=T\setminus\{i\}$, define

$$
q_T=\dim\left(\bigcap_{i\in T} U_{F_i}\right)-\dim U_T,\qquad
\ell_T=\dim H-\dim U_T.
$$

Each proper subset lies in a face $F_i$. Hence the intersection retains exactly the classes that survive **every proper deletion**, possibly via different chains. Modulo $U_T$ these are the dimensions lost only when the whole set is removed. When $q_T=\ell_T>0$, every proper deletion preserves the entire original space.

For focal genes $i,j$ and fixed background $B=T\setminus\{i,j\}$,

$$
q_{ij\mid B}=\dim(U_{B\cup\{i\}}\cap U_{B\cup\{j\}})-\dim U_T.
$$

The conditional calculation keeps the ambient space $H_1(G)$ fixed. Computing the ordinary pair score on $G-B$ instead can count new classes that map to zero in $H_1(G)$. The inclusions give $0\le q_T\le q_{ij\mid B}\le\ell_T$. In contrast, $q_{ij\mid B}-q_{ij}$ can have either sign because both numerator and denominator change. A zero contrast denotes equal dimensions, not necessarily equality of representatives.

## Projected ranks

Let $\pi$ retain only arcs incident to $T$. On $Z$, $\ker\pi=Z_{-T}$. Put $D_T=\pi D$ and $W_i=D_T+\pi Z_{-F_i}$. The first isomorphism theorem gives $H/U_T\simeq\pi Z/D_T$ and $U_{F_i}/U_T\simeq W_i/D_T$. For fixed $i,j$,

$$
q_{ij\mid B}=\dim W_i+\dim W_j-\dim(W_i+W_j)-\dim D_T.
$$

For all $k$ vertices define $L:\bigoplus_i W_i\to(\pi Z)^{k-1}$ by
$L(w_1,\ldots,w_k)=(w_1+w_2,\ldots,w_1+w_k)$. Its kernel consists of identical copies of a common vector, so

$$
q_T=\sum_i\dim W_i-\operatorname{rank}L-\dim D_T,
\qquad
\ell_T=\dim Z-\dim Z_{-T}-\dim D_T.
$$

To generate $\pi Z_{-F_i}$, restore just $i$ to the exterior graph $G-T$. The incident arcs selected by a cycle must occur in pairs in each weak exterior component. Conversely such a pair closes along an exterior chain over $\mathbb F_2$. A single anchor arc per component and restored vertex generates these pairs. Component mergers add one relation for every pair of existing anchors. Project boundaries of regular two-paths in the original graph into all the ranks. Arcs tied in absolute weight enter as one batch.

## Search and independent calculation

The native search extends the [local cycle equations](SSCR.md) to marked sets of size three and four. A boundary touching several marked stars identifies their local assignments subject to a zero sum. An independent equation supported on just one star contributes no shared coordinate. Enumerate connected sets in the resulting contact graph, apply the local leaf test, and correct the remaining intersections for exterior component potentials. The projected ranks above then evaluate every selected team at all levels.

The portable implementation uses the dual subspaces $C_A=U_A^\perp\subset H^*$. In a basis of cycles ending with boundary vectors, restrict arc coordinates to the stars of $A$, take their row span, and retain the combinations vanishing on boundaries. These are exactly $C_A$: annihilating the cycles avoiding $A$ is equivalent to a functional factoring through the marked coordinates. Thus

$$
q_T=\dim C_T-\dim\sum_i C_{F_i},\qquad
q_{ij\mid B}=\dim C_T-\dim(C_{F_i}+C_{F_j}).
$$

Use the native wheel for panel-wide searches. The Python implementation enumerates teams for small graphs and verification. Targeted queries avoid combinatorial discovery on both backends.

## Output

- **orders** controls discovery. The standalone function defaults to triples; the integrated study keeps higher orders opt-in. **teams** adds fixed sets, even if they never score positively. Discovery does not test the conditional score of every possible background outside the selected teams.
- **levels** contains sorted nonzero absolute weights. **first**, **last** are one-based inclusive indices. **start**, **stop** are weights on a half-open interval with an infinite terminal stop.
- **intervals** records positive team dimensions with constant **q** and **loss**. **conditions** records **q_base**, **q_given**, **delta** (given minus base) and **q_team**. Both-zero pair intervals are implicit for evaluated teams. Each background is the remainder of the team.
- Conditional comparisons measure changes in the dimension of alternative support. Tracing a particular class across contexts requires following the images themselves; a count is insufficient. Thresholds index network inclusion, not time.

## Panel analysis

The [panel summary](../results/higher_panels.csv) covers nine precomputed Source networks: GSE181919 and GSE103322 compare cell populations, while GSE172577 is a split of a single sample. Each comparison uses nested 100-, 200- and 500-gene panels. Counts refer to a panel and a network, so repeated genes, panels and thresholds do not constitute independent replications.

Across 72,072 completed levels the search identified 3,535 triples and 4,740 quadruples with positive joint dimension at least once (columns **q3** and **q4**). Of these, 245 triples and 180 quadruples met the strict criterion of positive joint loss equal to total loss at one or more levels. **positive_team_levels** counts all positive team-by-level occurrences. The 39,045 within-team pair/background queries included 1,444 with a positive pair score and zero conditional score at some level. These counts describe the screened teams. **follow_s** times one native call on the saved network, including the earlier pair and recovery analyses, excluding fitting and validation.

In the 200-gene GSE181919 panel, at level 1068 each of the three single and three double deletions of KRT5, S100A14 and DSP preserved the full original first homology. Removing all three lost one dimension. At an earlier threshold (level 457), the unconditioned KRT5–S100A14 pair scored one, the pair conditioned on DSP scored zero, and the triple scored zero. The distinction between dependence on a background and loss specific to joint removal is thus observable within a single network.
