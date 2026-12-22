# Axiomatic characterization of source release in functional network rewiring

**Jiaqi Tang · idop-rewire 0.3.0**

## 1. Functional estimand

Let $\mathcal G$ denote a common gene panel and $g\in\{0,1\}$ index two cell populations. For a fixed target $j$ and source $i\ne j$, let $f^{(g)}_{ij}$ be the cumulative contribution estimated along the expression-index coordinate. The discrepancy between the two systems of source-indexed functions retains changes that cancel under superposition. We suppress $j$ below.

### 1.1 Estimation and alignment

For cell $k$, gene $i$ and nonnegative measurement $n_{ki}$ within one population, the implementation uses

$$
z_{ki}=\log_{10}(n_{ki}-\min_\ell n_{\ell i}+2),\qquad
t_k=\log\left(1+\sum_{i\in\mathcal G}z_{ki}\right).
$$

The minimum and the regression are population-specific. Each log–log regression fits $\log z_{ki}=\alpha_i+\beta_i\log t_k+\epsilon_{ki}$ using individual cells. A target-wise LASSO on standardized columns of $z$ selects $\mathcal S_j$ at penalty 0.1 under the $1/(2n)$ squared-error convention. The fitted power functions are evaluated at 30 equally spaced knots, interpolated linearly and rescaled to $[0,1]$; constant profiles map to zero. Write $h_i(t)$ for the resulting first-order basis and $B_i(t)=\int_{t_0}^{t}h_i(\xi)\,d\xi$ for its primitive. For a target with candidate inputs, the integrated regression has the form

$$
\widehat z_j(t)-\widehat z_j(t_0)
=\theta_{j0}(t-t_0)+\theta_{jj}B_j(t)
+\sum_{i\in\mathcal S_j}\theta_{ji}B_i(t).
$$

The first two terms represent the intrinsic contribution. The last sum defines the source functions used below. The monotone fit compares two sign-constrained quadratic programs for the aggregate extrinsic rate. The standardized design uses a ridge coefficient of $10^{-6}$ on all but its first column. Endpoint screening selects candidate zeros for rational verification of the Karush–Kuhn–Tucker (KKT) conditions using the fitted quadratic program on the full grid. For example, complementarity at an isolated active input gives $\lambda(cw)=0$; if $\lambda c\ne0$, then $w=0$. The unreduced fit remains accessible in `Network.raw`.

On the shared interval $J=[\ell,h]$, $h>\ell$, linearly interpolate the stored cumulative contributions and subtract each value at $\ell$. Denote the resulting functions by $x_i,y_i$, using zero for an absent or certified-zero input. For normalized quadrature weights $w_k$ and nodes $\xi_k$, define row vectors

$$
X_{ik}=\sqrt{w_k}\,x_i(\xi_k),\qquad
Y_{ik}=\sqrt{w_k}\,y_i(\xi_k).
$$

Two-point Gauss–Legendre quadrature on each interval of the merged knot grid integrates products of these piecewise-linear interpolants exactly in real arithmetic. Consequently,

$$
D_j^2=\|X-Y\|_F^2
=\frac{1}{h-\ell}\sum_i\int_\ell^h(x_i(t)-y_i(t))^2\,dt.
$$

### 1.2 Local release and global assignment

Put $p_i=\|X_i\|_2$, $q_i=\|Y_i\|_2$, $a=\|p\|_2$, $b=\|q\|_2$, $u_i=p_i/a$ and $v_i=q_i/b$. A quotient with zero denominator in an amplitude normalization is assigned zero. For $a,b>0$, $\|u\|_2=\|v\|_2=1$. The pair $(u_i,v_i)$ compares the same input relative to the complete incoming profile of its target in each population.

A local function $r_i=r(u_i,v_i)$ determines the amplitude eligible for cross-source assignment. Define

$$
L_i=r_i\mathbf 1_{\{u_i>v_i\}},\qquad
R_i=r_i\mathbf 1_{\{v_i>u_i\}},\qquad
\widetilde X_i=(L_i/u_i)X_i,\qquad
\widetilde Y_i=(R_i/v_i)Y_i .
$$

Let $\mathfrak M$ be the finite set of partial one-to-one matchings between the two released supports. Define

$$
M=\max_{\pi\in\mathfrak M}\sum_{(i,k)\in\pi}
\left|\langle\widetilde X_i,\widetilde Y_k\rangle\right|,
\qquad
U=ab\langle L^\downarrow,R^\downarrow\rangle ,
$$

where $\downarrow$ denotes decreasing rearrangement with zero padding. $M$ is the optimum for the observed profiles; $U$ is the amplitude ceiling. The identity-aligned terms are
$S=\sum_i\langle X_i,Y_i\rangle$, $I=\sum_i|\langle X_i,Y_i\rangle|$ and $C=\sum_i p_iq_i$.

The five-term attribution is

$$
\begin{aligned}
F_{\rm strength}&=(a-b)^2,\\
F_{\rm balance}&=2(ab-C-U),\\
F_{\rm shape}&=2(C+U-I-M),\\
F_{\rm source}&=2M,\\
F_{\rm polarity}&=2(I-S).
\end{aligned}
$$

## 2. Admissibility

For the assignment objective and five-term partition in Section 1.2, consider a pair-local release law $r:\mathbb R_+^2\to\mathbb R_+$. We impose six requirements.

| Property | Mathematical specification |
|---|---|
| A1. Identity priority | Release only on the larger side; $0\le r(u,v)\le\lvert u-v\rvert$. |
| A2. Continuity | $r$ is continuous, including the axes and the origin. |
| A3. Population symmetry | $r(u,v)=r(v,u)$. |
| A4. Scale equivariance | $r(ku,kv)=k r(u,v)$ for every $k>0$. |
| A5. Unilateral saturation | $r(u,0)=u$ and $r(0,v)=v$. |
| A6. Nonnegative partition | Each component is nonnegative and their sum equals $D_j^2$ for every finite pair of profiles. |

A4 specifies local homogeneity, a stronger requirement than invariance to a change of measurement units before normalization. A1 protects the common amplitude. The alternative restriction $r(u,v)=0$ for every $uv>0$ is incompatible with A2 and A5 as $v\downarrow0$ at fixed $u>0$.

**Proposition 1 (admissible family).** Write $s=u+v$ and $d=|u-v|/s$ for $s>0$. The admissible functions are precisely

$$
r(0,0)=0,\qquad r(u,v)=sF(d),\qquad
F\in C([0,1]),\quad 0\le F(d)\le d,\quad F(1)=1.
$$

**Proof.** By A3 and A4 the restriction $F(d)=r((1+d)/2,(1-d)/2)$ determines $r$. A1, A2 and A5 give the stated conditions. Conversely, the representation implies A1–A5, with continuity at the origin following from $r\le s$. Cauchy–Schwarz and the rearrangement inequality imply $S\le I\le C$ and $0\le M\le U$. For $ab>0$,

$$
2\langle L^\downarrow,R^\downarrow\rangle
\le \|L\|_2^2+\|R\|_2^2
=\sum_i r_i^2
\le\|u-v\|_2^2=2-2\langle u,v\rangle .
$$

Thus $C+U\le ab$, so $S\le I\le I+M\le C+U\le ab$. If $ab=0$, all five intermediate quantities $S,I,C,M,U$ vanish. The five terms are nonnegative and telescope to $a^2+b^2-2S=D_j^2$. This proves A6. For fixed dimensions the optimum is the maximum of finitely many continuous scores, allowing zero-weight pairs. At a vanishing row the released norm tends to zero; at a vanishing population amplitude $M\le U\le ab$ suffices. Hence the score is continuous even if the optimizing correspondence is nonunique. $\square$

**Sharpness.** In the symmetric two-source configuration $X=(Rf,f)$, $Y=(f,Rf)$ with $\|f\|_2=1$, $R\ge1$, one obtains

$$
F_{\rm balance}=2\big[(R-1)^2-(R+1)^2F(d)^2\big],
\qquad d=(R-1)/(R+1).
$$

Nonnegativity for every $R$ implies $F(d)\le d$ for $d<1$. Unilateral saturation gives $F(1)=1$. Thus A6 implies the cap in A1 for symmetric, positively homogeneous release laws.

## 3. Non-identification of the activation boundary

Let $c=2\sqrt{uv}/s$. Then $d^2+c^2=1$. More specifically, $d$ and $c$ are the total variation distance and the Bhattacharyya coefficient of the swapped binary distributions $(u/s,v/s)$ and $(v/s,u/s)$, respectively. This is the equality case of the upper bound in [Sason, Proposition 1](https://arxiv.org/pdf/1403.7164#page=3).

For any $\lambda\ge0$, the function $r_\lambda=s[d^2-\lambda c^2]_+$ satisfies Proposition 1, since $[d^2-\lambda c^2]_+\le d^2\le d$. For $u\ge v>0$,

$$
r_\lambda>0\quad\Longleftrightarrow\quad
\frac{u}{v}>T_\lambda=(\sqrt{1+\lambda}+\sqrt{\lambda})^2,
\qquad
\lambda=\frac{(T_\lambda-1)^2}{4T_\lambda}.
$$

Indeed, $T[(u-v)^2-4\lambda uv]=(u-Tv)(Tu-v)$ when $4\lambda T=(T-1)^2$. The case $T=1$ follows directly. A1–A6 therefore permit **every** boundary $T\ge1$. Even at fixed $T=3+2\sqrt2$, the functions $s[2d^2-1]_+$ and $s([2d^2-1]_+)^2$ differ on the active interior.

## 4. Conditional uniqueness of the contrast rule

### 4.1 Equidistance of two prototypes

For $u\ge v$ and $s>0$, define the amplitude shares $P=(u/s,v/s)$. Let $P_0=(1/2,1/2)$ denote equal relative amplitude and $P_1=(1,0)$ unilateral support. Equip the simplex with the [Hellinger metric](https://people.eecs.berkeley.edu/~jswright/quantumlearningtheory24/scribe%20notes/lecture05.pdf#page=2),

$$
H(P,Q)=2^{-1/2}\|\sqrt P-\sqrt Q\|_2.
$$

One justification for the square-root embedding is refinement invariance. If a nonnegative coordinate map $h$ satisfies $h(1)=1$ and preserves squared length under category splitting, then $h(x+y)^2=h(x)^2+h(y)^2$ for $x,y\ge0$ with $x+y\le1$. Nonnegative additivity makes $h^2$ monotone, normalization fixes it on the rationals, and rational approximation gives $h(x)=\sqrt x$.

**G. Prototype criterion.** Release is positive precisely when $H(P,P_1)<H(P,P_0)$, with equality assigned to the identity-preserving state.

**Proposition 2 (activation).** For two positive relative amplitudes the criterion is equivalent to

$$
\frac{\max(u,v)}{\min(u,v)}>3+2\sqrt2.
$$

**Proof.** In the unit-sphere embedding the nearer prototype has the larger inner product. With $u\ge v>0$, the comparison reduces to

$$
\sqrt2\,\sqrt u>\sqrt u+\sqrt v
\quad\Longleftrightarrow\quad
\sqrt u>(1+\sqrt2)\sqrt v.
$$

The angular bisector of the prototype directions $0$ and $\pi/4$ lies at $\pi/8$. Its amplitude ratio is $\cot^2(\pi/8)=3+2\sqrt2$. Equivalently the larger share is $(2+\sqrt2)/4$. At equality the release is zero. $\square$

The choice of coordinates determines the bisector. Euclidean distance on untransformed amplitude shares yields a ratio of $3$, whereas Hellinger distance on squared-amplitude shares yields $1+\sqrt2$ on the original amplitude scale. Criterion G uses the Hellinger metric on amplitude shares to calibrate `contrast`.

### 4.2 Calibration on the active interval

Let $t=d^2$. For $\sqrt P=(\cos\theta,\sin\theta)$ with $0\le\theta\le\pi/4$, $d=\cos(2\theta)$ and $c=\sin(2\theta)$. Hence G is equivalent to $t>1/2$.

**L. Affine calibration.** The normalized release $\phi(t)=r/s$ is affine in squared contrast $t$ on $[1/2,1]$.

**Theorem 3 (conditional uniqueness).** Under A1–A6, G and L there is exactly one pair-local release function:

$$
\boxed{
r(u,v)=
\begin{cases}
\displaystyle\frac{[(u-v)^2-4uv]_+}{u+v}, & u+v>0,\\
0, & u=v=0 .
\end{cases}}
$$

**Proof.** Criterion G and A1 give $\phi(t)=0$ on $[0,1/2]$. A5 gives $\phi(1)=1$. The unique affine interpolant through $(1/2,0)$ and $(1,1)$ is $2t-1$. Consequently $r=s[2d^2-1]_+=s[d^2-c^2]_+$. Proposition 1 verifies admissibility and Proposition 2 verifies activation. $\square$

### 4.3 Quadratic interpretations

For $Z\in\{1,-1\}$ with probabilities $u/s,v/s$, respectively, the identity $\mathbb E[Z^2]=(\mathbb E Z)^2+\operatorname{Var}(Z)$ gives $(\mathbb E Z)^2=d^2$ and $\operatorname{Var}(Z)=c^2$. The normalized release is $[(\mathbb E Z)^2-\operatorname{Var}(Z)]_+$.

Equivalently, set $x=\sqrt P$ and $K=xx^\top-I_2/2$. Orthogonal projection onto diagonal and off-diagonal subspaces yields

$$
K=\frac12\begin{pmatrix}(u-v)/s&c\\ c&-(u-v)/s\end{pmatrix},
\qquad
\|\operatorname{diag}K\|_F^2=\frac{d^2}{2},\qquad
\|K-\operatorname{diag}K\|_F^2=\frac{c^2}{2},
$$

where $\operatorname{diag}K$ denotes the diagonal matrix retaining the diagonal entries of $K$. The two prototype directions in these centered coordinates are off-diagonal and diagonal, respectively. The positive reduction in squared projection residual, normalized by $\|K\|_F^2=1/2$, equals $r/s$.

**Example.** In the two-source configuration of Section 2, for $R>1$,

$$
\frac{F_{\rm source}}{D_j^2}
=\left(\frac{[R^2-6R+1]_+}{R^2-1}\right)^2.
$$

At $R=10$, source replacement accounts for $1681/9801\approx17.15\%$ of the discrepancy.

## 5. Edge attribution and persistent path homology

For an input set $A$, let $\mathcal M_A$ zero its source rows in both groups and recompute the attribution without refitting. For a component $k$ define the signed sensitivity $\Delta_k(A)=F_k(X,Y)-F_k(\mathcal M_A X,\mathcal M_A Y)$. Summing over the five terms gives

$$
\sum_k\Delta_k(A)=\sum_{i\in A}\|X_i-Y_i\|_2^2 .
$$

The equality extends to multiple targets by summation. For disjoint $A,B$, define the interaction residual $\Gamma_k(A,B)=\Delta_k(A\cup B)-\Delta_k(A)-\Delta_k(B)$. Then $\sum_k\Gamma_k(A,B)=0$, although individual residuals may be nonzero. For a representative cycle $z$, we evaluate $\Delta_k$ on the union of its distinct directed steps. This quantity can vary among representatives of the same homology class.

The total filtration uses $w_e=\|X_i-Y_i\|_2^2$ at $e=(i,j)$, and component $k$ uses $w_e=|\Delta_k(\{e\})|$. The fixed vertex set is $\mathcal G$ and the edge set at level $\tau$ is $\{e:0<w_e\le\tau\}$. The sign of $\Delta_k$ remains in the attribution table. Ties enter simultaneously.

For the space $A_q(\tau)$ spanned by allowed elementary regular paths over $\mathbb F_2$, write $\Omega_q(\tau)=A_q(\tau)\cap\partial^{-1} A_{q-1}(\tau)$ in positive degrees, with the ordinary unaugmented convention at degree zero. Use the regular boundary, setting faces with adjacent repeated vertices to zero. If $\sigma\le\tau$, nesting and $\partial^2=0$ imply

$$
Z_q(\sigma)\cap B_q(\tau)
=A_q(\sigma)\cap\partial A_{q+1}(\tau).
$$

Indeed, every early allowed boundary on the right is a cycle and is allowed at the later level, so its preimage is in $\Omega_{q+1}(\tau)$. The reverse inclusion is immediate. The persistent rank is $\dim Z_q(\sigma)-\dim(Z_q(\sigma)\cap B_q(\tau))$. At a single level, $\beta_q(\tau)$ counts the intervals $[b,d)$ containing $\tau$. The implementation reports degrees 0 through 2.

## 6. Formal correspondence

[Rewiring.lean](../proofs/Rewiring.lean) contains 25 declarations. The index follows the proof dependencies. `MatchingAxioms.squared_parts` invokes the identity proved in `IdopRewire.overlap`.

| Section | Namespace | Declarations | Statement |
|---|---|---|---|
| 1 | `IdopRewire` | `isolated_zero` | Complementarity at an isolated input |
| 1 | `IdopRewire` | `overlap`, `release_bound` | Quadratic identity and cap on eligible amplitude |
| 2 | `MatchingAxioms` | `squared_parts`, `sign_energy` | Complementarity of the squared coordinates and the binary signed margin |
| 2 | `MatchingAxioms` | `factor`, `cutoff` | Factorization for arbitrary cost and strict activation for a boundary greater than one |
| 2 | `MatchingAxioms` | `unit_cost`, `equal_cost_cutoff` | Equal-cost specialization with $c^2=2$, $c>1$ in the cutoff theorem |
| 2 | `MatchingAxioms` | `root_bisector`, `closer_one` | Equality and strict comparison in square-root coordinates |
| 2 | `MatchingAxioms` | `normalized_margin`, `unique_release` | Signed affine interpolation and conditional uniqueness on the active interval |
| 3 | `IdopRewire` | `five_total`, `change_total`, `row_energy` | Functional discrepancy and differences of attributions |
| 3 | `IdopRewire` | `partition`, `joint_mask`, `zero_sum_residual`, `transfer_example` | Joint masking, the interaction residual and a rational counterexample to component additivity |
| 4 | `IdopRewire` | `pair_bound`, `five_nonnegative`, `release_budget`, `attributed_nonnegative` | Pair-product and quadratic budget bounds, and nonnegativity under the stated inequalities |
| 5 | `IdopRewire` | `regular_intersection` | Cycle–boundary intersection under nesting and a square-zero differential |

The analytic arguments in Sections 2–4 supply the geometric and inner-product inequalities used in the formal statements. The [numerical study](Numerical-study.md) reports the corresponding computational experiments.

## References

1. [The genomic physics of tumor–microenvironment crosstalk](https://doi.org/10.1016/j.physrep.2023.07.006). *Physics Reports* (2023). Quasi-dynamic gene-network framework.
2. Wright J, Tang Y-L. [Quantum fidelity, Definitions 1.1–1.2](https://people.eecs.berkeley.edu/~jswright/quantumlearningtheory24/scribe%20notes/lecture05.pdf#page=2). UC Berkeley, CS294, 2024. Square-root embedding of probability distributions.
3. Sason I. [Tight bounds for symmetric divergence measures and a refined bound for lossless source coding](https://arxiv.org/abs/1403.7164). *IEEE Transactions on Information Theory* (2015). Proposition 1.
4. Chowdhury S, Mémoli F. [Persistent path homology of directed networks](https://arxiv.org/abs/1701.00565). Directed path filtrations.
