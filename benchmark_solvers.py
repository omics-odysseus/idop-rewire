"""Reproduce the paired five-component experiment in docs/Solver-benchmark.md."""
from functools import lru_cache
from itertools import product

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from threadpoolctl import threadpool_limits

from idop_rewire import PARTS, batch, split, _fit, _kkt
from idop_rewire._regularize import Regularized, variance

ARMS = ('raw', 'spectral', 'balanced')
KINDS = PARTS + ('unchanged',)
GRID = np.linspace(2., 2.5, 30)
ROWS = np.repeat(np.arange(len(GRID)), 6)
T = GRID[ROWS]


def gauss_nodes(c):
    mid = (c[..., 1:] + c[..., :-1]) * .5
    half = np.diff(c, axis=-1) / np.sqrt(12.)
    return np.concatenate([mid - half, mid + half], axis=-1)


def quad(c):
    # The simulation defines amplitude per interval with both quadrature nodes.
    return gauss_nodes(c) / np.sqrt(len(GRID) - 1)


def power(p):
    q = (GRID / GRID[0])**p
    y = .55 + .30 * (q - q[0]) / (q[-1] - q[0])
    h = _fit.basis_grid(T, GRID, y[:, None])[-1][:, 0]
    return y, h / h[-1]


@lru_cache(None)
def sources(rho):
    x, h = power(12.)
    u = gauss_nodes(h)

    def gap(p):
        v = gauss_nodes(power(p)[1])
        return (u @ v) / (np.linalg.norm(u) * np.linalg.norm(v)) - rho

    y, k = power(brentq(gap, 12., 100.))
    H = np.stack([h, k])
    return np.stack([x, y]), H / np.linalg.norm(quad(H), axis=-1)[:, None]


def pair(rho, size, sign, kind):
    base, h = sources(rho)
    swap = kind in ('shape', 'source')
    other, g = (base[::-1], h[::-1]) if swap else (base, h)
    a = b = np.array([.8, .6])
    if kind == 'strength':
        b = 1.6 * a
    elif kind == 'balance':
        a = np.array([4., 1.]) / np.sqrt(17)
        b = a[::-1]
    elif kind == 'source':
        a = np.array([1., 0.])
        b = a[::-1]
    elif kind == 'polarity':
        b = -a
    X = size * sign * a[:, None] * h
    Y = size * sign * b[:, None] * g
    energy = (quad(X)**2 + quad(Y)**2).sum()
    factors = (.36, 18/17, 2*(1-rho), 2., 4., 0.)
    expected = np.array([size**2 * factors[KINDS.index(kind)] * (k == kind) for k in PARTS])
    exact = split(quad(X), quad(Y))
    np.testing.assert_allclose([exact[k] for k in PARTS], expected, atol=2e-16, rtol=1e-9)
    return ((base, X), (other, Y)), expected, energy


def estimate(base, curves, order, noise):
    target = .7 + curves.sum(axis=0)
    obs = np.column_stack((base[order].T, target))[ROWS] + noise
    state = _fit._power_sample(T, obs[:, 2, None], GRID)[:, 0]
    state *= .7 / state[0]
    values = np.c_[base[order].T, state]
    src = np.flatnonzero(_fit.select_all(obs)[2])
    out = np.zeros((len(ARMS), 2, len(GRID)))
    if not len(src):
        return out
    time, rows, plot, rates, B = _fit.basis_grid(T, GRID, values)
    joint = np.r_[2, src]
    args = (time - time[0], rows, plot, obs[:, 2], float(state[0]), int(np.sign(state[-1] - state[0])),
            rates, rates[plot], joint, B[:, joint])
    var = variance(T, obs)[2]
    for i, arm in enumerate(ARMS):
        model = (_fit.Target(*args) if arm == 'raw' else
                 Regularized(*args, solver=arm, noise=var))
        out[i, src] = model.fit()[0]
        audit = _kkt.check(model, out[i], src, 0, 2, 'quick')
        out[i, audit['zeros']] = 0.
    return out[:, order]


def experiment(repeats=20):
    measures = []
    for i, j, k, m in product(range(3), range(2), range(2), range(len(KINDS))):
        kind = KINDS[m]
        groups, truth, energy = pair((.9, .99, .9999)[i], (.015, .035)[j], (-1, 1)[k], kind)
        for q, sigma in enumerate((0., .005, .02, .05)):
            rng = np.random.default_rng([636271, i, j, k, m, q])
            samples = []
            for _ in range(repeats if sigma else 1):
                order = rng.permutation(2)
                samples.append([estimate(base, f, order, rng.normal(0., sigma, (len(T), 3)))
                                for base, f in groups])
            c = quad(np.asarray(samples))
            for idx, arm in enumerate(ARMS):
                values = batch(c[:, 0, idx], c[:, 1, idx])
                f = np.column_stack([values[s] for s in PARTS])
                errors = np.abs(f - truth).sum(1)
                for row, err in zip(f, errors):
                    hit = row.argmax() == m and (row == row.max()).sum() == 1
                    measures.append((arm, kind, sigma, 100.*hit, 100.*(err < truth.sum()), 100.*err/energy))
    return pd.DataFrame(measures, columns=['solver', 'kind', 'sigma', 'hit', 'beats_zero', 'error'])


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        data = experiment()
    noisy = data[data.sigma > 0]
    changed = noisy[noisy.kind != 'unchanged']
    print('Dominant component recovered (%)')
    print(changed.groupby(['kind', 'solver']).hit.mean().unstack()[list(ARMS)].round(2))
    print(changed.groupby('solver')[['hit', 'beats_zero']].mean().round(2))
    print('Median apparent change in identical pairs (% of input energy)')
    print(noisy[noisy.kind == 'unchanged'].groupby('solver').error.median().round(2))
