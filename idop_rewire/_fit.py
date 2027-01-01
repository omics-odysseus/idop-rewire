"""First-order monotone StaticIDOP, adapted from idopNetwork and idop-fast (MIT)."""
import numpy as np
from scipy.sparse import csc_matrix, issparse
from sklearn.linear_model import lasso_path

from ._optim import solve


def _power_sample(t, y, grid):
    # Standardize log EI before fitting each log-log regression.
    u = np.log(t)
    m, d = u.mean(), u.std(ddof=0)
    z = (u - m) / d
    # Every transformed value is positive; retain the original reduction order.
    positive = np.ones(y.shape, dtype=bool)
    n = len(y)
    log_y = np.log(y)
    sum_z = positive.T @ z
    sum_z2 = positive.T @ (z**2)
    sum_y = log_y.sum(axis=0)
    sum_zy = z @ log_y
    beta = (sum_zy - sum_z * sum_y / n) / (sum_z2 - sum_z**2 / n)
    alpha = sum_y / n - beta * (sum_z / n)
    return np.exp(alpha + ((np.log(grid) - m) / d)[:, None] * beta)


def trajectory(counts, n_genes):
    """Cell-level EI and sorted observations for the selected panel."""
    n, p = np.shape(counts)
    if n < 2 or p != n_genes:
        raise ValueError("Each matrix must have at least two cells and one column per gene.")
    sparse = issparse(counts)
    if sparse:
        x = csc_matrix(counts, dtype=np.float64, copy=True)
        x.sum_duplicates()
        x.eliminate_zeros()
        values = x.data
    else:
        values = np.array(counts, dtype=np.float64, order='F', copy=True)
    if not np.isfinite(values).all() or np.any(values < 0):
        raise ValueError("Expected finite, nonnegative expression.")
    if sparse:
        ptr = x.indptr
        for j in np.flatnonzero(np.diff(ptr) == n):
            col = values[ptr[j]:ptr[j+1]]
            col -= col.min()
    else:
        values -= values.min(axis=0)
    values += 1.
    values += 1.
    np.log10(values, out=values)
    ei = np.zeros(n)
    if sparse:
        background = np.log10(2.)
        for start,end in zip(ptr[:-1],ptr[1:]):
            row = x.indices[start:end]
            changed = ei[row] + values[start:end]
            ei += background
            ei[row] = changed
    else:
        for gene in values.T:
            ei += gene
    order = np.argsort(ei, kind='stable')
    t = np.log1p(ei[order])
    if not t[0] < t[-1]:
        raise ValueError("At least two distinct EI values per group are needed.")
    knots = np.linspace(t[0], t[-1], 30)
    if np.any(np.diff(knots) <= 0):
        raise ValueError("EI values are too close to form the fitting grid.")
    obs = np.empty((n,p),order='F')
    if sparse:
        dest = np.empty(n, dtype=np.intp)
        dest[order] = np.arange(n)
        obs.fill(background)
        for j, (start,end) in enumerate(zip(ptr[:-1],ptr[1:])):
            obs[dest[x.indices[start:end]],j] = values[start:end]
    else:
        for j in range(p):
            obs[:,j] = values[order,j]
    del values
    if sparse:
        del x
    grid = np.empty((len(knots), p), order='F')
    start = 0
    while start < p:
        end = p if p-start < 260 else start+256
        grid[:, start:end] = _power_sample(t, np.ascontiguousarray(obs[:, start:end]), knots)
        start = end
    if not np.isfinite(grid).all():
        raise ValueError("The fitted power curves contain nonfinite values.")
    return t, obs, knots, grid


def select_all(obs, *, gram=False):
    """Cyclic LASSO in original gene order, optionally sharing the cross-products."""
    n, p = obs.shape
    scale = obs.std(axis=0)
    scale[scale == 0] = 1.
    z = obs - obs.mean(axis=0)
    z /= scale
    # Same second centering as Lasso(fit_intercept=True) on the standardized columns.
    z -= z.mean(axis=0)
    z = np.asfortranarray(z)
    tol = 1e-5
    if gram and n > p:
        cross = z.T @ z
        # Exact or near-duplicate predictors can exchange their active status.
        off = np.triu(np.abs(cross), 1)
        gram = off.max() < n * (1 - np.sqrt(np.finfo(float).eps))
        del off
    else:
        gram = False
    if gram:
        ix = np.arange(1, p)
        G = cross[1:, 1:].copy(order='C')
    design = z[:, 1:].copy(order='F')
    keep = np.zeros((p, p), dtype=bool)
    for j in range(p):
        if j:
            design[:, j-1] = z[:, j-1]
        direct = not gram
        if gram:
            if j:
                ix[j-1] = j-1
                G[j-1, :] = cross[j-1, ix]
                G[:, j-1] = cross[ix, j-1]
            xy = cross[ix, j]
            if cross[j, j] == 0:
                continue
            _, betas, gaps, iterations = lasso_path(
                design, z[:, j], alphas=[.1], copy_X=False, precompute=G, Xy=xy,
                check_input=False, max_iter=100_000, tol=tol, return_n_iter=True)
            coef = betas[:, 0]
            # Near an active-set boundary, repeat the original observation-space solve.
            margin = .1 - np.abs(xy - G @ coef) / n
            direct = (iterations[0] == 100_000 or not np.isfinite(gaps[0])
                      or not np.isfinite(margin).all()
                      or np.any(np.where(coef == 0., margin, np.abs(coef)) <= tol))
        if direct:
            coef = lasso_path(design, z[:, j], alphas=[.1], copy_X=False, precompute=False,
                              max_iter=100_000, tol=tol)[1][:, 0]
        keep[j, :j] = coef[:j]*(scale[j]/scale[:j]) != 0.
        keep[j, j+1:] = coef[j:]*(scale[j]/scale[j+1:]) != 0.
    return keep


def basis_grid(t, knots, values):
    clock = np.union1d(t, knots)
    rows = clock.searchsorted(t)
    plot = clock.searchsorted(knots)
    states = np.column_stack([np.interp(clock, knots, col) for col in values.T])
    lo, hi = values.min(axis=0), values.max(axis=0)
    rates = states
    rates -= lo
    rates /= np.where(hi > lo, hi-lo, 1.)
    # Preserve the shifted first Legendre basis and its floating-point evaluation order.
    shifted = 2*rates
    shifted -= 1.
    shifted += 1.
    shifted *= .5
    basis = np.empty_like(shifted)
    basis[0] = 0.
    np.add(shifted[:-1], shifted[1:], out=basis[1:])
    basis[1:] *= np.diff(clock)[:, None]
    basis[1:] *= .5
    np.cumsum(basis[1:], axis=0, out=basis[1:])
    return clock, rows, plot, rates, basis


class Target:
    """Shared normalized design and constraints for fitting and exact verification."""
    ridge = 1.e-6

    def __init__(self, time, rows, plot, y, initial, direction, rates, knot_rates, joint, basis):
        self.plot = plot
        self.rates = rates
        self.joint = joint
        self.knot_rates = knot_rates[:, joint]
        self.trials = {}
        self.direction = direction
        self.basis = basis
        self.initial = initial
        self.span = np.ptp(y)
        self.time = time
        design = np.column_stack((self.time, basis[:, 0, None], basis[:, 1:]))
        self.peak = np.max(np.abs(design), axis=0)
        self.peak[self.peak == 0] = 1.
        design /= self.peak
        self.X = design[rows]
        self.norms = np.linalg.norm(self.X, axis=0)
        self.norms[self.norms == 0] = 1.
        self.X /= self.norms
        self.final = design[-1] / self.norms
        self.y = y-initial
        self.scale = max(float(np.max(np.abs(self.y))), abs(initial)) or 1.
        self.y /= self.scale
        self.cap = 2*float(np.ptp(self.y))
        self.limit = np.full(len(self.final), np.inf)
        if direction == 0:
            self.limit[:2] = 0.
        idx = np.flatnonzero(self.final[2:] > 0)+2
        self.limit[idx] = self.cap/self.final[idx]

    def constraints(self, condensed):
        rates = self.knot_rates if condensed else self.rates[:, self.joint]
        cross = np.column_stack((np.ones(len(rates)), rates)) / self.peak / self.norms
        own = np.zeros((4, len(self.final)))
        own[0, :2] = self.direction * cross[np.argmin(rates[:, 0]), :2]
        own[1, :2] = self.direction * cross[np.argmax(rates[:, 0]), :2]
        own[2, :2] = self.final[:2]
        own[3] = -own[2]
        cross[:, :2] = 0.
        G = np.vstack((own, cross))
        h = np.r_[0., 0., -min(self.initial/self.scale, self.cap), -self.cap, np.zeros(len(rates))]
        scale = np.max(np.abs(G), axis=1)
        keep = np.flatnonzero(scale > 0)
        return G[keep] / scale[keep, None], h[keep] / scale[keep], keep

    def score(self, w):
        resid = self.X @ w - self.y
        grad = self.X.T @ resid
        grad[1:] += self.ridge*w[1:]
        return (resid @ resid + self.ridge*(w[1:] @ w[1:]))/2, grad

    def _fallback(self, G, h):
        import cvxpy as cp

        w = cp.Variable(len(self.limit))
        obj = .5*cp.sum_squares(self.X @ w-self.y) + .5*self.ridge*cp.sum_squares(w[1:])
        cons = [G @ w >= h] if len(h) else []
        i = np.isfinite(self.limit)
        if i.any():
            cons.extend([w[i] >= -self.limit[i], w[i] <= self.limit[i]])
        qp = cp.Problem(cp.Minimize(obj), cons)
        for solver in (cp.CLARABEL, cp.OSQP, cp.SCS):
            try:
                qp.solve(solver=solver)
            except cp.error.SolverError:
                continue
            if w.value is not None and np.all(np.isfinite(w.value)) and np.all(G@w.value >= h-1e-7):
                return np.asarray(w.value, dtype=float)
        raise RuntimeError('Could not solve the constrained target fit.')

    def weights(self, condensed, *, optimize=solve):
        if self.cap == 0 or not self.limit.any():
            return np.zeros_like(self.limit)
        G, h, ids = self.constraints(condensed)
        best_value, best = np.inf, None
        first_cross = ids.searchsorted(4)
        for sign in (1, -1) if first_cross < len(ids) else (1,):
            if sign < 0:
                G[first_cross:] *= -1
            for relaxed in (False, True):
                fit = optimize(self, G, h, relaxed)
                if condensed and not relaxed:
                    self.trials[sign] = ids, fit
                if fit.success and np.all(G @ fit.x - h >= -1e-7):
                    w, value = fit.x, float(fit.fun)
                    break
            else:
                w = self._fallback(G, h)
                value = float(self.score(w)[0])
            if value < best_value:
                best_value, best = value, w
        return self.unscale(best)

    def unscale(self, best):
        wf, we = np.frexp(best / self.norms)
        yf, ye = np.frexp(self.scale)
        pf, pe = np.frexp(self.peak)
        return np.ldexp(wf * yf / pf, we + ye - pe)

    def effects(self, condensed, w=None):
        if w is None:
            w = self.weights(condensed)
        own = self.time*w[0] + self.basis[:, 0]*w[1]
        ext = self.basis[:, 1:]*w[2:]
        z = np.column_stack((own, ext))
        dz = np.diff(np.column_stack((z, ext.sum(axis=1))), axis=0)
        tol = 1e-7 * max(1., self.span)
        if (not np.isfinite(z).all() or (np.minimum(-dz.min(0), dz.max(0)) > tol).any()
                or self.initial + own.min() < -tol or np.max(abs(z)) > 2*self.span + tol):
            raise ArithmeticError('Invalid effect on the full grid.')
        return ext[self.plot].T

    def fit(self):
        # Affine rates only need endpoint constraints. Refit ambiguous cases on the full grid.
        try:
            curves = self.effects(True)
            if not np.any(abs(curves[:, -1]) <= np.spacing(max(1., 2*self.span))):
                return curves, False
        except (RuntimeError, ArithmeticError):
            pass
        return self.effects(False), True
