"""Numerical counterparts to the five sections of Solver-derivations.md."""
from types import SimpleNamespace

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from idop_rewire._regularize import balance, dimension, spectral, variance


def check():
    rows = []

    def add(test, condition, theory, observed, n=1):
        rows.append(dict(test=test, condition=condition, theory=theory, observed=observed,
                         absolute_gap=abs(observed-theory), n=n))

    rng = np.random.default_rng(409271)
    d, own, a, h = np.eye(4)
    # Fixed-design Gaussian least squares; independent noise projected onto both axes.
    draws = 50000
    for rho in (0., .9, .99, .9999):
        B = np.c_[a, rho*a + np.sqrt(1-rho**2)*h]
        samples = rng.standard_normal((draws, 4)) @ np.linalg.pinv(B).T
        ratio = np.var(samples[:, 0]-samples[:, 1])/np.var(samples[:, 0]+samples[:, 1])
        label = f'rho={rho:g}'
        add('contrast_to_sum_variance', label, (1+rho)/(1-rho), ratio, draws)
        X = np.c_[d, own, B]
        add('effective_dimension', label, 2/(1+rho**2), dimension(X))

        # Fixed v and y. The two source eigenvalues are 1 +/- rho; the own column is orthogonal.
        v = .1
        m = SimpleNamespace(X=X, y=a+h)
        R = spectral(m, v)
        gram = X[:, 1:].T @ X[:, 1:]
        lam = 3*v/(v + 2 - 3*v)
        transfer = np.linalg.solve(gram + R.T@R, gram)
        for sign, name in ((1., 'sum'), (-1., 'contrast')):
            vec = np.array([0., 1., sign])
            u = 1+rho*sign
            g = u*(u+lam)/(u*(u+lam)+lam**2)
            add('spectral_'+name, label, g, vec @ transfer @ vec / (vec @ vec))

    coords = np.array([0., .06, .24, .70, .90, 1.])
    sigma, repeats = .02, 12000
    for label, sizes in [('replicated',[3]*6), ('mixed',[2,1,4,2,1,3]), ('unique',[1]*6)]:
        n = np.array(sizes)
        t = np.repeat(coords,n)
        err = rng.normal(0., sigma, (len(t),repeats))
        w = np.diff(coords)[1:]/(coords[2:]-coords[:-2])
        denom = 1/n[1:-1] + w*w/n[:-2] + (1-w)**2/n[2:]
        for name, curve in [('affine',0.), ('quadratic',.07)]:
            means = .4 + .1*coords + curve*coords**2
            residual = means[1:-1] - w*means[:-2] - (1-w)*means[2:]
            theory = sigma**2
            if not np.all(n>1):
                theory += np.mean(residual**2/denom)
            obs = np.repeat(means, n)[:,None] + err
            add('EI_variance_'+name, label, theory, variance(t, obs).mean(), repeats)

    # The two unequal endpoint scales exercise the conversion from coefficient to endpoint.
    F = np.array([1., 2.])
    X = np.c_[d, own, a, 2*h]
    c = (a+h)/2
    for ratio in (0., .5, 1., 2., 4., 10., 40., 100.):
        v = .5
        y = c*np.sqrt(v*ratio+v/(c@c))
        m = SimpleNamespace(X=X, final=np.r_[0., 0., F], y=y)
        R = balance(m, v)
        plus = R @ np.r_[0., 1/F]
        minus = R @ np.r_[0., 1., -.5]
        label = f'E/v={ratio:g}'
        add('balanced_penalty_ratio', label, (4+ratio)/max(2., ratio), (minus@minus)/(plus@plus))
        add('cross_term', label, 0., plus@minus)

    for arm in ['spectral', 'balanced']:
        residuals = []
        for _ in range(100):
            X = rng.normal(size=(32, 5))
            y = rng.normal(size=32)
            m = SimpleNamespace(X=X, y=y, final=np.r_[0.,0.,1.,2.,3.])
            R = (spectral if arm=='spectral' else balance)(m, .15)
            w = rng.normal(size=5)
            obj = np.linalg.norm(X@w-y)**2+np.linalg.norm(R@w[1:])**2
            augmented = np.vstack((X, np.pad(R, ((0,0),(1,0)))))
            stacked = np.linalg.norm(augmented@w-np.r_[y,np.zeros(len(R))])**2
            residuals.append(abs(obj-stacked)/obj)
        add('augmentation_max_relative_gap', arm, 0., max(residuals), len(residuals))
    return pd.DataFrame(rows)


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        print(check().to_csv(index=False, float_format='%.12g'), end='')
