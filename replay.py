"""Replay 30,000 synthetic pairs, plus weak residuals on the 6,000 source switches."""
from itertools import islice

import numpy as np
from threadpoolctl import threadpool_limits

from idop_rewire import PARTS, batch


def direction(theta):
    return np.stack([np.cos(theta), np.sin(theta)], axis=-1)


def basis():
    r, w = np.polynomial.legendre.leggauss(40)
    u = (r+1)/2
    transform = np.array([[np.sqrt(3.), 0.], [-np.sqrt(5.), np.sqrt(5.)]])
    return (transform @ np.stack([u, 4*u*(1-u)]))*np.sqrt(w/2)


def paired(rng, v):
    radial = np.sqrt(1.-.75*v*v)
    phi = rng.uniform(.32, np.pi/4)
    radii = np.array([radial*np.cos(phi), radial*np.sin(phi), v/np.sqrt(2), v/2, 0.])
    theta = rng.uniform(-.24, .65, 5)
    d = direction(theta)*rng.choice([-1., 1.])
    a = radii[:, None]*d
    b = np.repeat(a[None, :, :], 5, axis=0)
    b[0] *= 1.+rng.choice([-v, v])
    shift = 2*np.arcsin(v/(2*radial))
    b[1, :2] = radial*direction(phi+shift)[:, None]*d[:2]
    turn = 2*np.arcsin(v/(2*radii[0]))
    if theta[0]-turn < -.24:
        sign = 1.
    elif theta[0]+turn > .65:
        sign = -1.
    else:
        sign = rng.choice([-1., 1.])
    b[2, 0] = radii[0]*direction(theta[0]+sign*turn)*np.sign(d[0, 0])
    b[3, [2, 4]] = a[[4, 2]]
    b[4, 3] *= -1.
    idx = rng.permutation(len(a))
    return a[idx], b[:, idx]


def perturb(a, rng):
    e = rng.standard_normal(size=a.shape)
    e[~np.any(a != 0., axis=1)] = 0.
    return e/np.linalg.norm(e)


def generate():
    rng, z = np.random.default_rng(20261222), basis()
    for size in (.1, .2, .3):
        for _ in range(500):
            a, ys = paired(rng, size)
            en = perturb(a, rng)
            for lab, y in enumerate(ys):
                et = perturb(y, rng)
                for noise in (0., .02, .05, .1):
                    yield lab, (a + noise*en) @ z, (y + noise*et) @ z


def predict(x, y, rule):
    out = batch(x, y, rule)
    shares = np.column_stack([out[k] for k in PARTS])/out['total'][:, None]
    top = shares.argmax(axis=1)
    top[(abs(shares-shares.max(axis=1, keepdims=True)) < 1e-12).sum(axis=1) != 1] = -1
    return top


def replay():
    pairs = generate()
    hits = np.zeros((2, 5), dtype=int)
    residual = np.zeros((2, 2), dtype=int)
    changes = 0
    while chunk := list(islice(pairs, 300)):
        lab, a, b = zip(*chunk)
        truth = np.array(lab)
        x, y = np.stack(a), np.stack(b)
        left, right = x[truth == 3], y[truth == 3]
        dx = left+1e-6*right*(~left.any(axis=2))[:, :, None]
        dy = right+1e-6*left*(~right.any(axis=2))[:, :, None]
        answers = []
        for i, rule in enumerate(('locked', 'contrast')):
            top = predict(x, y, rule)
            answers.append(top)
            hits[i] += np.bincount(truth[top == truth], minlength=5)
            for j, z in enumerate((right, dy)):
                residual[i, j] += np.count_nonzero(predict(dx, z, rule) == 3)
        changes += np.count_nonzero(answers[0] != answers[1])
    return hits, changes, residual


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        hits, changes, residual = replay()
    print('Per class (6000 pairs each):', *PARTS)
    for name, counts, stress in zip(('locked', 'contrast'), hits, residual):
        print(name, counts, 'total', counts.sum(), 'weak residual (one side, both sides)', stress)
    print('Changed leading terms in the original pairs:', changes)
