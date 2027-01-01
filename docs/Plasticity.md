# Source freedom and its release

## Input and conditioning

The input to `follow` is one directed rewiring layer. Positive absolute weights enter together at ties. Level numbers are one-based; run endpoints are inclusive. A window fixes a joint event, a vertex to avoid and two removed arrows. The case key joins the tables within one analysis. The two populations determine the edge scores before the filtration starts.

`study` fits expression first. The trace contains the network, component scores, signed edge effects, barcode, Betti curves and representative paths. The joint-loss table and [cooperation](Cooperation.md) use the selected layer's edge table. Degree-one path homology defines the recovery target.

## Participation

ZDD path counts give each gene's inclusion frequency among all inclusion-minimal teams. P gives each member full credit for the team's occurrence; DP splits that credit over its members. Integrate these fractions across the observed edge-weight interval, average contexts within each parent event and then average parent events. Report centrality separately. Blank participation means no qualifying context.

## Freedom

On a fixed layer the allowed arrows satisfy $Ax=q$ over the binary field. Keep the component containing the target in the column matroid of $[A\mid q]$, with each original arrow a distinct variable. For each source $i$ write $V_i$ for its coordinates, $C=\ker A$, $L_i=C\cap V_i$ and $B_i=\pi_i C$.

$$
p_i=\dim L_i=n_i-\mathrm{rank}(A_i),\qquad
h_i=\dim B_i-p_i=\mathrm{rank}(A_i)+\mathrm{rank}(A_{-i})-\mathrm{rank}(A).
$$

A feasible choice of all other sources leaves $2^{p_i}$ alternatives for source $i$. With the partners free, $2^{h_i}$ disjoint compatibility blocks each contain $2^{p_i}$ local configurations. Private and shared choices coexist precisely when both dimensions are positive.

The Gaussian cut formula and projection-order formula for abelian codes in [Arithmetic Tensor Geometry](https://github.com/openai/math/blob/main/preprints/Arithmetic-tensor-geometry-December-11-2026/build/main.tex) give a geometric interpretation. Place the other sources at 0 and source $i$ at 1, duplicating the same symbol at $u\in[0,1]$. The first cut has log-rank $h_i$; placing the copy opposite the original gives log-rank $p_i+h_i$. Thus $H_i(u)=h_i+(1-u)p_i$. The code is the full affine solution family after fixing the context or team. See also [Forney and Trott](https://arxiv.org/abs/cs/0408038).

An empty team in the intervals denotes a source required in every feasible solution. A named team restricts the columns before computing the target component. Intervals are split at changes of dimension. A gene that ceases to be necessary leaves the required track. When both spaces nest, the shared dimension retained across layers is $\dim(B_{\rm old}+L_{\rm new})-\dim L_{\rm new}$. The transitions table separately flags nesting of the affine choices.

## Release

Read a new private change $z\in L^+$ in old quotient coordinates $E^-(z)$, with a separate bit for each incoming variable. The two-coordinate graph code $(z,E^-(z))$ has cut log-rank $n=\mathrm{rank}(E^-|_{L^+})$. For nested private spaces, $\Delta p=(\Delta p-n)+(n-f)+f$, where $f$ is the rank on the new arrow coordinates. The three outputs are recruited redundancy, relaxed old constraints and new-column freedom. Non-nested gains have blank components. The implementation uses binary elimination.

For a single external arrival the mechanism table records minimal sets of elementary regular path boundaries sufficient to reach the observed private dimension. The default explicit subset search covers up to 12 faces; larger families leave the subset fields blank. Tied arrivals are attributed jointly. Withhold the triggering edge through the post-gain interval, then successively withhold the earliest backups, up to three arrival batches by default. Switch rows give candidates in entry order separated by a vertical bar. Each binary digit of enabled marks one available batch as included (1) or withheld (0); semicolons join tied arrows. Set max_switches to zero for attribution without withdrawal.

## Example

In the 500-gene GSE181919 Source graph, the ATF4/NFE2L2 event at level 1362, avoiding GADD45B and removing CCND1 → ITGA6 and PHLDA2 → ITGA6, admits ETS2+MYC. ETS2 changes from $(0,1)$ to $(4,1)$ at 4517. The two MYC choices remain distinct. Conditional on the other background edges, TUBB4B → ATF4 suffices at 4517, CSNK2B → ATF4 at 4569 and SOD2 → ETS2 at 4655. The 32 target-component configurations at 4517 contain six arrow-minimal solutions. Filtration order describes a network calculation, not biological time.
