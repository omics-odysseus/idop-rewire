"""Reproduce the simultaneous-input sign experiment from the v0.4.0 source root."""
from functools import lru_cache
from itertools import product
import numpy as np
import pandas as pd
from scipy.optimize import brentq
from threadpoolctl import threadpool_limits

from benchmark_solvers import ARMS, GRID, T, ROWS, gauss_nodes, power
from idop_rewire import _fit, _kkt
from idop_rewire._regularize import Regularized, variance


@lru_cache(None)
def profiles(rho):
    x, h = power(12.)
    u = gauss_nodes(h)

    def offset(p):
        v = gauss_nodes(power(p)[1])
        return u @ v / (np.linalg.norm(u)*np.linalg.norm(v)) - rho

    y, k = power(brentq(offset, 12., 100.))
    return np.stack([x, y]), np.stack([h, k])


def screened(obs, base):
    src = np.flatnonzero(_fit.select_all(obs)[2])
    result = np.zeros((len(ARMS), 2, len(GRID)))
    if not len(src):
        return result
    state = _fit._power_sample(T, obs[:, 2, None], GRID)[:, 0]
    state *= .7/state[0]
    values = np.c_[base.T, state]
    time, rows, plot, rates, B = _fit.basis_grid(T, GRID, values)
    joint = np.r_[2, src]
    args = (time-time[0], rows, plot, obs[:, 2], float(state[0]),
            int(np.sign(state[-1]-state[0])), rates, rates[plot], joint, B[:, joint])
    noise = variance(T, obs)[2]
    for i, solver in enumerate(ARMS):
        mod = (_fit.Target(*args) if solver == 'raw' else
               Regularized(*args, solver=solver, noise=noise))
        result[i, src] = mod.fit()[0]
        check = _kkt.check(mod, result[i], src, 0, 2, 'quick')
        result[i, check['zeros']] = 0.
    return result


def experiment(reps=50):
    rows = []
    for i, j, k, h, m, q in product(range(3), range(2), range(3), range(4), range(2), range(1, 4)):
        if k == 0 and h >= 2:
            continue
        rho, mag, ratio = (.9, .99, .9999)[i], (.04, .12)[j], (1, 4, 10)[k]
        labels, sigma = ('++', '--', '+-', '-+')[h], (0., .005, .02, .05)[q]
        signs = np.array([1 if ch == '+' else -1 for ch in labels])
        base, shape = profiles(rho)
        truth = shape*(signs*mag/np.array([1., ratio]))[:, None]
        slope = signs[0]*mag*.5 if m == 0 else .50
        target = .7 + slope*np.linspace(0, 1, len(GRID)) + truth.sum(0)
        clean = np.c_[base.T, target][ROWS]
        rng = np.random.default_rng([7301611, i, j, k, h, m, q])
        order = np.arange(2)[::-1] if rng.integers(2) else np.arange(2)
        obs = clean + rng.normal(size=(reps, len(T), 3))*sigma
        est = np.stack([screened(y[:, [*order, 2]], base[order])[:, order] for y in obs])
        hit = (np.sign(est[..., -1]) == signs).all(axis=-1)
        error = (gauss_nodes(est)-gauss_nodes(truth))**2
        rel = error.sum(axis=(-1,-2))/(gauss_nodes(truth)**2).sum()
        for a, arm in enumerate(ARMS):
            rows.append(dict(rho=rho, amplitude=mag, ratio=ratio, sign=labels,
                             drift=('aligned', 'positive')[m], noise=sigma, solver=arm,
                             trials=reps, hits=int(hit[:, a].sum()), relative_error=100*rel[:, a].mean()))
    return pd.DataFrame(rows)


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        data = experiment()
    data['polarity'] = np.where(data.sign.isin(['++', '--']), 'same', 'opposite')
    counts = data.groupby(['solver', 'polarity'])[['hits','trials']].sum()
    print(counts.assign(percent=100*counts.hits/counts.trials).round(3))
