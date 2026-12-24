# Estimating upstream contributions from nearly collinear trajectories

**Jiaqi Tang · idop-rewire 0.4.0**

The [integrated qdODE model](Mathematical-appendix.md#11-estimation-and-alignment) associates each upstream gene with a column of cumulative basis values. Similar columns carry information about the sum of two contributions even when their allocation is poorly determined. The following derivations connect this asymmetry to the two penalties implemented in [the solver module](../idop_rewire/_regularize.py).

## 1. Two sources: how much information separates them?

Hold the remaining terms fixed and let $x_1,x_2$ be unit-length source columns after removing drift. For $X=[x_1,x_2]$, set $\rho=x_1^\top x_2$. In the linear model $y=Xb+\varepsilon$ with fixed design, zero-mean errors and $\operatorname{Cov}(\varepsilon)=vI$, the information geometry is determined by

$$
G=X^\top X=
\begin{pmatrix}1&\rho\\\rho&1\end{pmatrix},\qquad
e_\pm=\frac{1}{\sqrt{2}}(1,\pm1)^\top,\qquad
Ge_\pm=(1\pm\rho)e_\pm .
$$

For $|\rho|<1$, the unconstrained least-squares estimator has covariance $vG^{-1}$. The variance along each unit eigenvector is therefore $v/(1\pm\rho)$. In the original coordinates,

$$
\operatorname{Var}(\widehat b_1+\widehat b_2)=\frac{2v}{1+\rho},
\qquad
\operatorname{Var}(\widehat b_1-\widehat b_2)=\frac{2v}{1-\rho}.
$$

At $\rho=0.99$, the contrast-to-sum variance ratio is 199. This is a property of the two-column reference model. The constrained solver uses the geometry to weight different directions.

For $p$ drift-adjusted, unit-length source columns with Gram matrix $G$ and eigenvalues $\mu_i$, the effective dimension is

$$
d_{\mathrm{eff}}=\frac{(\sum_i\mu_i)^2}{\sum_i\mu_i^2}
=\frac{\operatorname{tr}(G)^2}{\operatorname{tr}(G^2)}.
$$

Nonnegativity of the eigenvalues and Cauchy–Schwarz give $1\le d_{\mathrm{eff}}\le\operatorname{rank}(G)$ for a nonempty design. With two columns, $d_{\mathrm{eff}}=2/(1+\rho^2)$, or approximately 1.010 at $\rho=0.99$. The diagnostic excludes vanishing columns and returns zero when none remain.

## 2. Estimating residual variance along EI

Let $t_1<\cdots<t_m$ denote distinct log-transformed EI coordinates. At $t_i$, let $n_i$ be the replicate count and $\bar z_i$ the mean transformed expression of the target. For a replicated design the within-coordinate estimator is

$$
\widehat{\sigma}^2_{\mathrm{rep}}=
\frac{\sum_i\sum_{k=1}^{n_i}(z_{ik}-\bar z_i)^2}{\sum_i(n_i-1)}.
$$

For mixed or unreplicated designs with at least three coordinates, use a contrast that removes a local affine trend. Define

$$
a_i=\frac{t_{i+1}-t_i}{t_{i+1}-t_{i-1}},\qquad
r_i=\bar z_i-a_i\bar z_{i-1}-(1-a_i)\bar z_{i+1}.
$$

Since $t_i=a_it_{i-1}+(1-a_i)t_{i+1}$, the intercept and slope cancel. Under independent observations with conditional variance $\sigma^2$ and an affine local mean,

$$
\mathbb E(r_i^2)=\sigma^2 h_i,\qquad
h_i=\frac1{n_i}+\frac{a_i^2}{n_{i-1}}+\frac{(1-a_i)^2}{n_{i+1}}.
$$

Averaging $r_i^2/h_i$ over the $m-2$ interior coordinates gives the local estimator. With curvature, the squared mean contrast contributes an additional term. The implementation uses within-coordinate variation when every coordinate is replicated, or when only two coordinates are available and at least one has replicates. It reports $\widehat{\sigma}^2$ and uses $v=\widehat{\sigma}^2/s_y^2$ internally, where $s_y$ is the target response scale.

## 3. Spectral regularization

Let $d$ be the normalized drift column, $Z$ the normalized intrinsic and upstream integral columns, and $y$ the scaled target response. Set $M=I-dd^\top/(d^\top d)$ and take the thin singular value decomposition $MZ=U\operatorname{diag}(s_i)V^\top$. Let $U_r$ contain the numerically supported left singular vectors.

For a fixed design and isotropic errors of variance $v$, the expected squared length of the noise projected onto the supported space is $v\operatorname{tr}(U_rU_r^\top)=rv$. This motivates the positive-part signal estimate and the following choice of penalty scale:

$$
S=\max\bigl(0,\lVert U_r^\top My\rVert^2-rv\bigr),
\qquad
\lambda=\frac{v\sum_i s_i^2}{v+S}.
$$

For $v>0$ and $\lambda>0$, the spectral rule assigns $p_i=\lambda^2/(s_i^2+\lambda)$ to the coefficient in direction $V_i$. To see its effect, consider the unconstrained projected problem. Writing $a_i=V_i^\top b$ and $z_i=U_i^\top My$, each coordinate minimizes

$$
\frac12(z_i-s_i a_i)^2+\frac12 p_i a_i^2.
$$

Setting the derivative to zero gives $\widehat a_i=s_i z_i/(s_i^2+p_i)$. Relative to the unpenalized solution for $s_i>0$, the retained fraction at $u=s_i^2$ is

$$
g(u)=\frac{u(u+\lambda)}{u(u+\lambda)+\lambda^2},
\qquad
g'(u)=\frac{\lambda^2(2u+\lambda)}{[u(u+\lambda)+\lambda^2]^2}>0.
$$

Hence the retained fraction increases continuously from zero to one as the squared singular value grows at fixed $\lambda$. In the constrained fit the same penalty enters through $R=\operatorname{diag}(\sqrt{p_i})V^\top$.

## 4. Balanced endpoint regularization

Let $b_s$ contain the $p$ upstream coefficients, $F$ be diagonal with the corresponding positive endpoint design values and $a=Fb_s$ their scaled endpoint contributions. Define the orthogonal projections

$$
P=\frac{\mathbf 1\mathbf 1^\top}{p},\qquad Q=I-P,\qquad
a=Pa+Qa,\qquad
\lVert a\rVert^2=\lVert Pa\rVert^2+\lVert Qa\rVert^2 .
$$

The common direction $Pa$ carries the mean endpoint contribution, while $Qa$ carries deviations from that mean. Write $Z_s$ for the source columns of $Z$, $H=MZ_sF^{-1}$ and $c=H\mathbf 1/\sqrt{2p}$. The scalar projection $c^\top y/(c^\top c)$ has noise variance $v/(c^\top c)$ under the same fixed-design model. The balanced rule uses

$$
E=\max\left(0,\left(\frac{c^\top y}{c^\top c}\right)^2-\frac{v}{c^\top c}\right),
\qquad
\gamma_+=\frac{v}{4v+E},\qquad
\gamma_-=\frac{v}{\max(2v,E)}.
$$

The source penalty factor is $R_s=(\sqrt{2\gamma_+}P+\sqrt{2\gamma_-}Q)F$. Orthogonality eliminates the cross term:

$$
\frac12\lVert R_sb_s\rVert^2
=\gamma_+\lVert Pa\rVert^2+\gamma_-\lVert Qa\rVert^2 .
$$

For $p=2$ this is $\tfrac12\gamma_+(a_1+a_2)^2+\tfrac12\gamma_-(a_1-a_2)^2$. The relative penalty on source contrasts has a finite upper bound. With $x=E/v\ge0$,

$$
\frac{\gamma_-}{\gamma_+}=
\begin{cases}
2+x/2,&0\le x\le2,\\
1+4/x,&x>2.
\end{cases}
$$

The ratio peaks at **3** when $E=2v$ and approaches 1 at high projected signal. This bound concerns the penalty coefficients, not the ratio of fitted contributions.

For the intrinsic column $q=MZ_{\mathrm{own}}$, project out the source span: $u=(I-U_HU_H^\top)q$, where $U_H$ is an orthonormal basis for the columns of $H$. The intrinsic penalty factor is $\lVert q\rVert/\sqrt{\max(1,T)}$ with $T=(u^\top y)^2/(v\lVert u\rVert^2)$, taking $T=0$ when the residual direction is numerically negligible. The balanced branch uses the spectral rule if the source design has fewer than two independent directions or lacks a usable endpoint scaling or common direction.

## 5. The same constrained fit

Let $R$ be the penalty factor acting on the nondrift coefficients, combining the intrinsic and source blocks for the balanced rule. With drift coefficient $\alpha$, the objective is exactly

$$
\frac12\lVert y-d\alpha-Zb\rVert^2+\frac12\lVert Rb\rVert^2
=\frac12\left\lVert
\begin{pmatrix}y\\0\end{pmatrix}
-\begin{pmatrix}d&Z\\0&R\end{pmatrix}
\begin{pmatrix}\alpha\\b\end{pmatrix}
\right\rVert^2 .
$$

Appending these rows preserves the original feasible set and supplies the fitted quadratic form to endpoint KKT verification. With zero estimated variance the code uses a unique feasible exact fit when available; otherwise it retains the default quadratic regularization. The diagnostics identify the branch for each target. The downstream [five-component partition](Mathematical-appendix.md) and [path analysis](Solver-benchmark.md) operate on the recovered contributions.
