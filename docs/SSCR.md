# Pairwise loss of inherited path-homology classes

Fix a threshold and let $G$ be the resulting loopless simple digraph. All spaces use $\mathbb F_2$ and regular paths. Let $Z$ and $D$ be the spaces of 1-cycles and 1-boundaries in $G$. The columns of $B$ generate $D$. Write $Z_{-A}$ for cycles avoiding vertices in $A$ and $P_A$ for projection onto all directed edges incident to $A$. With $U_A=\operatorname{im}(H_1(G-A)\to H_1(G))=(Z_{-A}+D)/D$, the score is

$$
q_{ij}=\dim\frac{U_i\cap U_j}{U_{\{i,j\}}}.
$$

The three images lie in the same ambient space. The intersection is taken before dimensions are compared. The direct implementation uses $\dim U_i+\dim U_j-\dim(U_i+U_j)-\dim U_{\{i,j\}}$.

## Local homology and the deletion square

For $T=\{i,j\}$ put $H=H_1(G)$, $U_i=U_{\{i\}}$ and $U_j=U_{\{j\}}$. Following Jian Liu and Kefeng Liu, [*On the local homology of path complexes*](https://arxiv.org/abs/2611.41724), arXiv:2611.41724 (2026), use the regular path chain complex $\Omega_*$ and the quotient

$$
Q_*(G,A)=\Omega_*(G)/\Omega_*(G-A),\qquad
LH_1(G,A)=H_1(Q_*(G,A)).
$$

Let $b_A:H\to LH_1(G,A)$ be induced by the quotient. The inclusions $G-T\subseteq G-i,G-j$ give a comparison

$$
\rho:LH_1(G,T)\longrightarrow LH_1(G,i)\oplus LH_1(G,j).
$$

Liu and Liu study this comparison through the interaction complex in [§9, Definition 9.2 and Proposition 9.3](https://arxiv.org/pdf/2611.41724#page=62). Their [Theorem 10.9](https://arxiv.org/pdf/2611.41724#page=73) treats parallel deletion when each single deletion induces isomorphisms in all degrees. The following consequence of the quotient exact sequence isolates the part of the obstruction represented by **original global classes**, for arbitrary single deletions.

**Proposition 1 (image–kernel identification).** At each completed threshold there is a canonical isomorphism

$$
\boxed{\quad
\frac{U_i\cap U_j}{U_T}
\xrightarrow{\ \simeq\ }
\operatorname{im} b_T\cap\ker\rho,
\qquad x+U_T\longmapsto b_T(x).
\quad}
$$

**Proof.** The long exact sequence of the quotient contains

$$
H_1(G-A)\longrightarrow H\xrightarrow{b_A}LH_1(G,A).
$$

Thus $\ker b_A=U_A$. Since $U_T\subseteq U_i\cap U_j$, the map is well defined. The quotient maps commute, so $\rho b_T=(b_i,b_j)$. For $x\in U_i\cap U_j$, both entries vanish, giving $b_T(x)\in\operatorname{im}b_T\cap\ker\rho$. Conversely, if $y=b_T(x)$ and $\rho y=0$, then $b_i(x)=b_j(x)=0$ and $x\in U_i\cap U_j$. The restriction of $b_T$ to this intersection has kernel exactly $U_T$. The first isomorphism theorem proves the claim. $\square$

The dimension of the right-hand side is $q_{ij}$. Intersecting with $\operatorname{im}b_T$ excludes local classes without a global lift. If both single-deletion maps are surjective in degree one, $U_i=U_j=H$ and $q_{ij}$ is the dimension of the cokernel of $H_1(G-T)\to H$.

In the inclusion square of the double deletion, the two single deletions and the original graph, $q_{ij}$ measures the defect in the **image** equality of [Botnan, Lebovici and Oudot, Definition 11](https://drops.dagstuhl.de/storage/00lipics/lipics-vol164-socg2020/LIPIcs.SoCG.2020.22/LIPIcs.SoCG.2020.22.pdf#page=9). Weak exactness additionally imposes a kernel equality.

| Construction from Liu and Liu | Original β₁ | Single i | Single j | Double | q |
|:--|--:|--:|--:|--:|--:|
| Example 9.4, diamond | 0 | 0 | 0 | 0 | 0 |
| Theorem 10.17, r = 1 | 1 | 1 | 1 | 0 | 1 |
| Theorem 10.18, r = 1, D = 4 | 2 | 2 | 2 | 3 | 0 |

The final column is our evaluation. In the third example the extra direction maps to zero in the original graph. The examples and an independent edge-coordinate calculation are in [test_sscr.py](../test_sscr.py).


### Gene-pair example

At threshold 0.33, the GSE181919 source-replacement layer in [the edge table](../results/edges.csv) contains 129 directed edges. Computing cycles on each subgraph and reducing them modulo the **original** boundary space gives:

| Vertices removed | Subgraph $\beta_1$ | Rank of the image in $H$ |
|:--|--:|--:|
| None | 14 | 14 |
| EGLN3 | 14 | 14 |
| VEGFA | 15 | 14 |
| Both | 14 | 13 |

Both single images equal $H$, while the joint image has codimension one. Thus $q=1$. The extra dimension in the doubly deleted graph relative to its image lies in the kernel of the inclusion map. A difference of Betti numbers alone would give zero.

## Reduction to a local rank

**Proposition 2 (local coordinates).** The quotient in Proposition 1 admits a computation using projections at the two marked vertices.

Put $A_i=P_iB$. In the projected coordinates at $i$, define $L$ to retain each direct arc between $i$ and $j$ separately and to sum the remaining coordinates by the weak component of their other endpoint in $G-\{i,j\}$. Then $P_iZ_{-j}=\ker L$: within each component the remaining endpoints can be paired by undirected paths using available directed edges with coefficients in $\mathbb F_2$.

A class in $U_i\cap U_j$ has a representative $z$ avoiding $j$ with $P_i z\in\operatorname{im} A_i$. Conversely, such a representative yields a class in both images. Changing the representative while still avoiding $j$ changes the projection by an element of $P_i(D\cap\ker P_j)$. The kernel of this construction consists exactly of the classes admitting a representative avoiding both vertices. Thus

$$
(U_i\cap U_j)/U_{\{i,j\}}\cong
\frac{\operatorname{im}A_i\cap\ker L}{P_i(D\cap\ker P_j)}.
$$

The numerator has dimension $\operatorname{rank}A_i-c_{ij}$, with $c_{ij}=\operatorname{rank}(LA_i)$. The denominator has dimension $\operatorname{rank}[A_i;A_j]-\operatorname{rank}A_j$ by projecting the stacked image onto its second block. Consequently,

$$
q_{ij}=\dim(\operatorname{row}A_i\cap\operatorname{row}A_j)-c_{ij}.
$$

## Shared-support cycle reduction (SSCR)

Use boundary generators from bidirected pairs, triangles and quadrangles as in the low-dimensional path-homology setting of [Dey, Li and Wang](https://arxiv.org/abs/2001.09549). Each nonzero projected column contains two ones. Treat the incident arcs at $i$ as auxiliary vertices and these projected columns as auxiliary multigraph edges.

Let $C$ be the indices of generators nonzero at **both** vertices. Vectors in the row-space intersection vanish outside $C$. For each vertex, let $F_i$ have the fundamental cycles of the auxiliary multigraph as rows, indexed in the original generator coordinates. By [cycle-space and cut-space duality](https://m-sp.org/downloads/cse203a_lecture.pdf#page=2), a vector supported on $C$ lies in $\operatorname{row}A_i$ precisely when it annihilates every such cycle. The equations for zero columns hold automatically. Therefore,

$$
\boxed{q_{ij}=|C|-\operatorname{rank}
\begin{bmatrix}F_i[:,C]\\F_j[:,C]\end{bmatrix}-c_{ij}.}
$$

### Filtration algorithm

Build the full cycle equations **before** restricting their coordinates. A cycle using private edges can still constrain a shared coordinate. Although the choice of generators changes $C$ and the auxiliary equations, the expression is invariant by the quotient identity above. $\square$

Process edges in filtration order. A nonforest edge closes a unique tree path already present when it enters. The resulting [fundamental cycles](https://people.mpi-inf.mpg.de/~mehlhorn/ftp/SurveyCycleBases.pdf#page=10) form a basis for every completed prefix. Index each occurrence by the cycles containing it, activate a restricted equation at the birth of its full cycle, then reduce all rows of a tied level together.

The correction is evaluated by component unions. If the original weak minimum spanning forest already connects all external endpoint colors without visiting either deleted vertex, the indicated paths are available at this threshold: all active external endpoints were connected through the marked vertex in the original graph. The correction then reduces to the rank on direct arcs. Otherwise explicit component unions compute the correction. The sparse reduction uses single words for at most 64 common coordinates and a multiword pivot pool for larger supports.

This computation shares the local-compression rationale of [Clear and Compress](https://arxiv.org/abs/1303.0477) and the memory-locality considerations of [binary matrix elimination](https://arxiv.org/abs/1111.6549). Its output is a dimension at each completed threshold. Multiplicities across an interval of thresholds would additionally require maps between the quotient spaces.

## Interface and validation

Use `trace_result.joint("source")` after fitting, or `joint(edges, "source")` for a single edge table. The five components use `d_strength`, `d_balance`, `d_shape`, `d_source` and `d_polarity`. The total layer uses `total`; for a standalone score column named `weight` call `joint(edges, "weight")`. Each ordered pair has one finite weight. Zero denotes absence. Edges of equal absolute weight enter together, with their original directions.

Each output row `(gene_i, gene_j, start, stop, q)` describes a maximal half-open interval of constant positive dimension. A stop of infinity includes the last observed level. Unlisted entries are zero. The native kernel uses a precomputed forest and word-level elimination. The Python backend evaluates the same equations using integer bitsets and incremental component unions. The pair calculation operates directly on the edge table, independently of degree-two representative extraction.

The [paired kernel measurements](../results/sscr_benchmarks.csv) cover 7 network models × 4 sizes × 8 seeds, with 32 entry levels plus the empty graph, and 24 directed degree-preserving rewires of three 39-gene graphs. All three methods agreed on 1,203,970,944 pair-by-level entries, of which 554,104 were nonzero.

| 1,000 vertices and 4,000 arcs | Speedup over local rank | Speedup over incremental direct deletion |
|:--|--:|--:|
| Four outgoing hubs | 16.86× | 145.49× |
| Four incoming hubs | 18.66× | 167.21× |
| Hubs with shared targets | 22.32× | 192.79× |
| Modular feed-forward network | 8.63× | 182.83× |
| Layered regulatory network | 35.55× | 177.71× |

Across the 248 graphs, median paired speedups were 6.07× over the prior local-rank solver and 65.56× over incremental direct deletion. The SSCR index added a median 188 KiB to the local solver's peak working set. On the 56 graphs with 1,000 vertices the median relative decrease versus direct deletion was 49.92%.

The measurements cover the standalone C++17 kernels on Windows x64 (MSVC /O2, one thread), including index construction and lossless run encoding, excluding file I/O, network fitting and the Python interface. Each local method ran three rounds per graph; direct deletion ran once. Columns `hub`, `local` and `direct` refer to SSCR, the earlier local-rank solver and incremental direct deletion, respectively. Runtimes are in milliseconds, peak working sets in bytes, and `ws_save_vs_direct` in percent.
