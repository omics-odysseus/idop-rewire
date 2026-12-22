"""Continuous, identity-aware attribution of aligned and quadrature-weighted curves."""
import numpy as np
from scipy.optimize import linear_sum_assignment

PARTS = ('strength', 'balance', 'shape', 'source', 'polarity')


def _divide(x, y):
    return np.divide(x, y, where=y != 0, out=np.zeros_like(x))


def _release(u, v, rule):
    """Portion of each normalized amplitude available for cross-source pairing."""
    s = u + v
    d = _divide(abs(u - v), s)
    if rule == 'contrast':
        # d² + c² = 1 for the two swapped binary distributions; c is their affinity.
        amount = s * np.maximum(2 * d**2 - 1, 0.)
    elif rule == 'locked':
        amount = np.where((u == 0) | (v == 0), s, 0.)
    elif rule == 'triangular':
        amount = s * d**2
    elif rule == 'hellinger':
        amount = (np.sqrt(u) - np.sqrt(v))**2
    else:
        raise ValueError(rule)
    amount = np.minimum(amount, abs(u - v))
    return np.where(u > v, amount, 0.), np.where(v > u, amount, 0.)


def _assignment(X, Y, l, r, index):
    """The common 1-by-1 match is a batched dot product."""
    result = np.zeros(len(l))
    nl, nr = np.count_nonzero(l, axis=1), np.count_nonzero(r, axis=1)
    one = (nl == 1) & (nr == 1)
    rows = np.flatnonzero(one)
    if len(rows):
        i, j = l[rows].argmax(1), r[rows].argmax(1)
        a = X[index[rows, i]] * l[rows, i, None]
        b = Y[index[rows, j]] * r[rows, j, None]
        result[rows] = abs(a[:, None, :] @ b[:, :, None]).ravel()
    for k in np.flatnonzero((nl > 0) & (nr > 0) & ~one):
        i, j = np.flatnonzero(l[k]), np.flatnonzero(r[k])
        left = X[index[k, i]] * l[k, i, None]
        right = Y[index[k, j]] * r[k, j, None]
        weight = abs(left @ right.T)
        if min(weight.shape) == 1:
            result[k] = weight.max()
        else:
            rows, cols = linear_sum_assignment(weight, maximize=True)
            result[k] = weight[rows, cols].sum()
    return result


def _parts(X, Y, index, active, rule):
    # Dense scalar tables preserve reduction order; curve rows can be packed.
    def scatter(values):
        if active is None:
            return values.reshape(index.shape)
        table = np.zeros(index.shape)
        table[active] = values
        return table

    px, qy = np.linalg.norm(X, axis=1), np.linalg.norm(Y, axis=1)
    p, q = scatter(px), scatter(qy)
    a, b = np.linalg.norm(p, axis=1), np.linalg.norm(q, axis=1)
    u, v = _divide(p, a[:, None]), _divide(q, b[:, None])
    L, R = _release(u, v, rule)
    ls, rs = np.sort(L, axis=1), np.sort(R, axis=1)
    ceiling = (a*b) * (ls*rs).sum(1)
    gain = _assignment(X, Y, _divide(L, u), _divide(R, v), index)

    dots = np.einsum('ij,ij->i', X, Y)
    dot = scatter(dots)
    aligned = np.abs(dot).sum(1)
    bound = (p*q).sum(1) + ceiling
    balance = a*b * (((u-v)**2 - (L+R)**2).sum(1) + ((ls-rs)**2).sum(1))
    common = (px > 0) & (qy > 0)
    if common.all():
        diff = X/px[:, None] - np.where(dots < 0, -1., 1.)[:, None]*(Y/qy[:, None])
        shape = np.einsum('ij,ij->i', diff, diff)
    else:
        shape = np.zeros(len(px))
        i = np.flatnonzero(common)
        diff = X[i]/px[i, None] - np.where(dots[i] < 0, -1., 1.)[:, None]*(Y[i]/qy[i, None])
        shape[i] = np.einsum('ij,ij->i', diff, diff)
    own_shape = (p*q * scatter(shape)).sum(1)
    cross_shape = 2*(ceiling - gain)
    cross_shape[(cross_shape < 0) & (cross_shape >= -2.e-14*(a*a+b*b))] = 0.
    if active is None:
        delta = (X-Y).reshape(*index.shape, X.shape[1])
        total = np.einsum('ijk,ijk->i', delta, delta)
    else:
        # Keep the dense sum order without materializing two full weighted networks.
        n, sources = active.shape
        width = max(1, 131072//max(1, sources*X.shape[1]))
        total = np.empty(n)
        start = 0
        for i in range(0, n, width):
            mask = active[i:i+width]
            end = start + np.count_nonzero(mask)
            delta = np.zeros((*mask.shape, X.shape[1]))
            delta[mask] = X[start:end]-Y[start:end]
            total[i:i+width] = np.einsum('ijk,ijk->i', delta, delta)
            start = end
    return dict(nN=(p > 0).sum(1), nT=(q > 0).sum(1), common=((p > 0) & (q > 0)).sum(1),
                ampN=a, ampT=b, strength=(a-b)**2, balance=balance, shape=own_shape + cross_shape,
                source=2*gain, polarity=4*np.maximum(-dot, 0.).sum(1),
                total=total,
                frac=np.maximum(0., 1-np.divide(aligned+gain, bound, where=bound>0,
                                                out=np.full_like(bound, np.nan))))


def weighted(curves, weights, active, rule):
    n, p = active.shape
    w = np.sqrt(weights)
    # Packing pays off when more than one quarter of source slots are empty.
    if np.count_nonzero(active)*4 >= 3*active.size:
        step = max(1, 262144//max(1, p*len(w)))
        if n <= step:
            return batch(*(curves*w), rule)
        blocks = [batch(*(curves[:, i:i+step]*w), rule) for i in range(0, n, step)]
        return {k: np.concatenate([z[k] for z in blocks]) for k in blocks[0]}
    index = np.zeros(active.shape, dtype=np.intp)
    index[active] = np.arange(np.count_nonzero(active))
    x, y = curves[0, active], curves[1, active]
    x *= w
    y *= w
    return _parts(x, y, index, active, rule)


def batch(X, Y, rule='contrast'):
    """Inputs: (target or pair, source, EI). Match source IDs before calling."""
    X, Y = np.asarray(X, dtype=float), np.asarray(Y, dtype=float)
    if X.ndim != 3 or X.shape != Y.shape:
        raise ValueError('Expected equal [pair, source, EI] arrays.')
    n, p, t = X.shape
    index = np.arange(n*p).reshape(n, p)
    return _parts(X.reshape(n*p,t), Y.reshape(n*p,t), index, None, rule)


def split(X, Y, rule='contrast'):
    """Single target. Missing sources remain aligned as zero rows."""
    return {k: v[0] for k, v in batch(np.asarray(X)[None], np.asarray(Y)[None], rule).items()}
