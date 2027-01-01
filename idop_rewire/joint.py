"""All-pairs H1 image defects on a directed edge filtration over F2."""
from collections import defaultdict
from itertools import combinations

import numpy as np
import pandas as pd

from .matching import PARTS

try:
    from . import _sscr
except ImportError:
    _sscr = None


def _add(rows, x):
    while x:
        p = x.bit_length() - 1
        if p not in rows:
            rows[p] = x
            return
        x ^= rows[p]


def _relations(n, arcs):
    """Compare routes with the first available route at the same endpoints."""
    out = [[] for _ in range(n)]
    for k, (i, j, _) in enumerate(arcs):
        out[i].append(k)
    for i, starts in enumerate(out):
        by_end = defaultdict(list)
        for a in starts:
            j = arcs[a][1]
            by_end[j].append((a,))
            for b in out[j]:
                k = arcs[b][1]
                if k != i:
                    by_end[k].append((a, b))
                elif a < b:
                    yield (a, b)
        for routes in by_end.values():
            if len(routes) > 1:
                routes.sort(key=max)
                for route in routes[1:]:
                    yield routes[0] + route


def _cycles(local):
    """Index each occurrence by the fundamental circuits containing it."""
    at = defaultdict(list)
    for i, hits in enumerate(local):
        pivots = {}
        for k, (r, a, b) in enumerate(hits):
            edge, path = (1 << a) | (1 << b), 1 << k
            while edge:
                pivot = edge.bit_length() - 1
                if pivot not in pivots:
                    pivots[pivot] = edge, path
                    break
                x, y = pivots[pivot]
                edge ^= x
                path ^= y
            if not edge:
                while path:
                    p = path.bit_length() - 1
                    at[i, hits[p][0]].append((i, r))
                    path ^= 1 << p
    return at


def _join(parent, u, v):
    while parent[u] >= 0:
        u = parent[u]
    while parent[v] >= 0:
        v = parent[v]
    if u == v:
        return False
    if parent[u] > parent[v]:
        u, v = v, u
    parent[u] += parent[v]
    parent[v] = u
    return True


def _python(n, arcs):
    shared = defaultdict(list)
    local = [[] for _ in range(n)]
    times = []
    for r, rel in enumerate(sorted(_relations(n, arcs), key=max)):
        times.append(arcs[max(rel)][2])
        hits = defaultdict(list)
        for k in rel:
            u, v, _ = arcs[k]
            hits[u].append(k)
            hits[v].append(k)
        for i, (a, b) in hits.items():
            local[i].append((r, a, b))
        for i, j in combinations(sorted(hits), 2):
            colors = []
            for k in hits[i]:
                u, v, _ = arcs[k]
                other = v if u == i else u
                colors.append(n + int(u != i) if other == j else other)
            shared[i, j].append((r, *colors))
    cycles = _cycles(local)
    limit = arcs[-1][2] + 1 if arcs else 1
    for i, j in sorted(shared):
        cols = shared[i, j]
        # Restrict full circuits, including those that use private occurrences.
        equations = defaultdict(int)
        for k, (r, _, _) in enumerate(cols):
            for v in (i, j):
                for key in cycles.get((v, r), ()):
                    equations[key] |= 1 << k
        agenda = defaultdict(list)
        for (_, r), mask in equations.items():
            agenda[times[r]].append(mask)
        pivots, direct = {}, {}
        pos = count = corr = done = value = start = 0
        weak = None
        for t in range(times[cols[0][0]], limit):
            while count < len(cols) and times[cols[count][0]] <= t:
                _, x, y = cols[count]
                _add(direct, (1 << (x-n) if x >= n else 0) ^ (1 << (y-n) if y >= n else 0))
                count += 1
            for mask in agenda.get(t, ()):
                _add(pivots, mask)
            upper = count - len(pivots)
            q = 0
            if upper > len(direct):
                if weak is None:
                    weak, aug = [-1]*(n+2), [-1]*(n+2)
                while done < count:
                    _, x, y = cols[done]
                    corr += _join(aug, x, y)
                    done += 1
                while corr > len(direct) and pos < len(arcs) and arcs[pos][2] <= t:
                    u, v, _ = arcs[pos]
                    pos += 1
                    if i != u != j and i != v != j and _join(weak, u, v):
                        corr -= not _join(aug, u, v)
                q = upper - corr
            if value != q:
                if value:
                    yield i, j, start, t, value
                value, start = q, t
        if value:
            yield i, j, start, limit, value


def _runs(n, arcs, engine):
    if engine == 'native':
        raw = _sscr.joint(n, np.asarray(arcs, dtype=np.int32).tobytes())
        return np.frombuffer(raw, dtype=np.int32).reshape(-1, 5)
    return _python(n, arcs)


def _filtration(edges, layer, backend):
    if backend not in ('auto', 'native', 'python'):
        raise ValueError("backend must be auto, native or python")
    if layer not in ('total', 'weight', *PARTS):
        raise ValueError("Use 'total', a rewiring component, or 'weight'.")
    if 'GSE' in edges and edges.GSE.nunique(dropna=False) > 1:
        raise ValueError('Select one network before computing joint loss.')
    if backend == 'native' and _sscr is None:
        raise RuntimeError('Native joint loss requires the compiled SSCR module.')
    engine = 'native' if backend != 'python' and _sscr is not None else 'python'
    weight = layer if layer in ('total', 'weight') else 'd_' + layer
    scores = np.abs(edges[weight].to_numpy(dtype=float))
    if not np.isfinite(scores).all():
        raise ValueError('Edge scores must be finite.')
    uv = edges.loc[scores > 0, ['source', 'target']]
    if uv.isna().any().any() or uv.duplicated().any() or (uv.source == uv.target).any():
        raise ValueError('Use one edge per ordered pair of distinct, nonmissing vertices.')
    ids, genes = pd.factorize(pd.concat([uv.source, uv.target], ignore_index=True), sort=True)
    levels, codes = np.unique(scores[scores > 0], return_inverse=True)
    m = len(uv)
    arcs = [(int(ids[k]), int(ids[k+m]), int(codes[k])+1) for k in np.argsort(codes, kind='stable')]
    times = np.r_[0., levels, np.inf]
    return genes, arcs, times, engine


def _pairs(genes, arcs, times, engine, layer):
    items = _runs(len(genes), arcs, engine) if arcs else ()
    rows = [(genes[i], genes[j], times[a], times[b], int(q)) for i,j,a,b,q in items]
    result = pd.DataFrame(rows, columns=['gene_i','gene_j','start','stop','q'])
    result.attrs.update(backend=engine, layer=layer)
    return result


def joint(edges, layer='source', *, backend='auto'):
    """Positive H1 joint-loss dimensions on [start, stop), one network per call.

    Use a Trace edge table or layer='weight' for source/target/weight.
    Equal absolute scores enter together. Zero is absent; stop=inf denotes
    a run reaching the final level, not persistence of a particular class.
    """
    return _pairs(*_filtration(edges, layer, backend), layer)
