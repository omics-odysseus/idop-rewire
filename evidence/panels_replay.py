"""Paired cell splits from the original matrices in the common 39-gene order."""
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from idop_rewire import run
from idop_rewire.pipeline import _align


SERIES = ('GSE181919', 'GSE103322', 'GSE172577')
LABELS = (('NL', 'CA'), ('non_nodal', 'nodal'), ('technical',))
ARMS = ('raw', 'spectral', 'balanced')


def partition(dataset, groups, tags, split):
    """Group and row order, including the original sample labels, determine the randomization."""
    k = SERIES.index(dataset)
    rng = np.random.default_rng([240731, k, split, 0])
    if k == 2:
        idx = np.array_split(rng.permutation(len(groups[0])), 2)
        return [(groups[0][u],) for u in idx]
    ids = np.concatenate(tags)
    first = np.arange(len(ids)) < len(groups[0])
    start = first if k == 0 else ~first
    mask = np.zeros(len(ids), bool)
    for code in np.unique(ids):
        for flag in (start, ~start):
            ids_here = np.flatnonzero((ids == code) & flag)
            n = len(ids_here)
            count = n//2 + (n%2)*rng.integers(2)
            mask[rng.permutation(ids_here)[:count]] = True
    masks = np.split(mask, [len(groups[0])])
    return [tuple(x[m if j == 0 else ~m] for x, m in zip(groups,masks)) for j in (0,1)]


def replay(dataset, groups, tags, genes, splits=range(1,21)):
    """Return a row per group, split and solver. Each row averages both prediction directions."""
    k = SERIES.index(dataset)
    rows = []
    with threadpool_limits(limits=1):
        for i in splits:
            halves = partition(dataset, groups, tags, i)
            batches = halves if k < 2 else [(halves[0][0], halves[1][0])]
            for arm in ARMS:
                fits = [run(pair, genes, solver=arm) for pair in batches]
                t = np.concatenate([f.grid for f in fits])
                c = np.concatenate([f.raw*(f.selected & ~f.zero)[..., None] for f in fits])
                z,w,_ = _align(t,c,c.any(-1))
                z = z.reshape(2,len(groups),*z.shape[1:])
                if arm == 'raw':
                    reference = z
                for g, label in enumerate(LABELS[k]):
                    x,y = z[:,g]
                    a,b = reference[:,g]

                    def norm2(v):
                        return ((v*v)@w).sum()

                    def score(u,v):
                        return 100*norm2(u-v)/norm2(v)

                    count = sum(q['stage']=='unresolved' for f in fits for q in f.audit
                                if k==2 or q['group']==g)
                    left,right = x.sum(1),y.sum(1)
                    rows.append(dict(dataset=dataset,split=i,group=label,solver=arm,
                         score=(score(x,y)+score(y,x))/2,
                         sum_score=(score(left,right)+score(right,left))/2,
                         fixed_score=(score(x,b)+score(y,a))/2,
                         cosine=((x*y)@w).sum()/np.sqrt(norm2(x)*norm2(y)),
                         norm_ratio=(np.sqrt(norm2(x)/norm2(a))+np.sqrt(norm2(y)/norm2(b)))/2,
                         unresolved=count))
    return pd.DataFrame(rows)
