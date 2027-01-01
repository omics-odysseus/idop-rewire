"""High-order shared support and pair dependence in a fixed deletion background."""
from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
from io import StringIO
from itertools import combinations

import pandas as pd

from ._contacts import prepare
from ._routes import add, basis, bits, independent, kernel, ones
from .joint import _filtration, _pairs

try:
    from . import _higher
except ImportError:
    _higher = None


@dataclass
class Higher:
    """Positive teams, sparse conditional contrasts and the tested support."""
    intervals: pd.DataFrame
    conditions: pd.DataFrame
    teams: tuple
    levels: tuple
    backend: str


def _native(n, edges, dates, rows, orders, selected):
    packed = prepare(n, edges, dates, rows) if orders else None
    if packed:
        for k in sorted(orders):
            data = _higher.discover(k, packed)
            selected.update(tuple(map(int, x.split())) for x in data.splitlines())
    if not selected:
        return
    stream = StringIO()
    for (u, v), t in zip(edges, dates):
        stream.write(f"{u} {v} {t}\n")
    for t, indices in rows:
        stream.write(f"{t} {len(indices)} " + " ".join(map(str, indices)) + "\n")
    graph = stream.getvalue().encode()
    for k in (3, 4):
        groups = sorted(g for g in selected if len(g) == k)
        if not groups:
            continue
        header = f"{n} {len(edges)} {dates[-1]} {len(rows)} {len(groups)}\n"
        group_bytes = "".join(" ".join(map(str, g)) + "\n" for g in groups).encode()
        data = _higher.assess(k, header.encode() + graph + group_bytes)
        for line in data.splitlines():
            values = tuple(map(int, line.split()))
            yield values[:k], values[k:]


def _duals(n, edges, boundaries):
    """Annihilator of U_A: intersect the star span with H* in cycle coordinates."""
    space = basis(boundaries)
    complement = []
    for cycle in kernel(((1 << u) ^ (1 << v), 1 << j)
                        for j, (u, v) in enumerate(edges)):
        if add(space, cycle):
            complement.append(cycle)
    if not complement:
        return None
    forms = [0] * len(edges)
    for j, vec in enumerate(complement + boundaries):
        for e in ones(vec):
            forms[e] |= 1 << j
    stars = [[] for _ in range(n)]
    for (u, v), x in zip(edges, forms):
        stars[u].append(x)
        stars[v].append(x)
    h = len(complement)

    @lru_cache(maxsize=8192)
    def dual(team):
        b = basis(x for i in team for x in stars[i])
        return tuple(x for j, x in b.items() if j <= h)
    return dual


def _python(n, edges, dates, rows, orders, selected):
    """Independent small-graph implementation using the full dual space."""
    def snapshots():
        m = r = 0
        boundaries = []
        for t in range(1, dates[-1]+1):
            while m < len(edges) and dates[m] <= t:
                m += 1
            while r < len(rows) and rows[r][0] <= t:
                boundaries.append(bits(rows[r][1]))
                r += 1
            dual = _duals(n, edges[:m], boundaries)
            if dual is not None:
                yield t, dual

    if orders:
        for _, dual in snapshots():
            for k in orders:
                for team in combinations(range(n), k):
                    if team in selected:
                        continue
                    loss = len(dual(team))
                    if loss and loss > len(basis(z for f in combinations(team, k-1)
                                                 for z in dual(f))):
                        selected.add(team)
    if not selected:
        return
    ordered = sorted(selected)
    for t, dual in snapshots():
        for team in ordered:
            loss = len(dual(team))
            if not loss:
                continue
            faces = [dual(team[:i]+team[i+1:]) for i in range(len(team))]
            q = loss - len(basis(x for f in faces for x in f))
            cond = tuple(loss - len(basis(a+b)) for a, b in combinations(faces, 2))
            if any(cond):
                yield team, (t, t, q, loss, *cond)


def _append(records, first, last, values):
    if records and records[-1][1]+1 == first and records[-1][2:] == values:
        records[-1] = (records[-1][0], last, *values)
    else:
        records.append((first, last, *values))


def _contrasts(raw, background):
    changes = defaultdict(lambda: [0, 0, 0])
    for a, b, q in raw:
        changes[a][0] += q
        changes[b+1][0] -= q
    for a, b, q, group in background:
        changes[a][1] += q
        changes[b+1][1] -= q
        changes[a][2] += group
        changes[b+1][2] -= group
    result = []
    left = 1
    base = given = full = 0
    for level, (dx, dy, dz) in sorted(changes.items()):
        if (base or given) and level > left:
            _append(result, left, level-1, (base, given, given-base, full))
        base, given, full = base+dx, given+dy, full+dz
        left = level
    return result


def _from_graph(graph, pairs, orders, teams, backend):
    names, arcs, times, engine = graph
    if backend == 'native' and _higher is None:
        raise RuntimeError("The compiled higher-order extension is unavailable.")
    native = engine == 'native' and _higher is not None
    code = {g: i for i, g in enumerate(names)}
    orders = set(orders)
    if not orders <= {3, 4}:
        raise ValueError("Use orders=(3,), (4,) or (3,4); joint() covers pairs.")
    selected = set()
    for team in teams:
        if isinstance(team, str):
            raise ValueError("Pass a sequence of teams, not a gene string.")
        g = tuple(team)
        if len(g) not in (3, 4) or len(set(g)) != len(g):
            raise ValueError("Each team must contain three or four distinct genes.")
        if not set(g) <= code.keys():
            raise ValueError(f"Absent from the nonzero layer: {set(g)-code.keys()}")
        selected.add(tuple(sorted(code[x] for x in g)))
    by_team = defaultdict(list)
    if arcs and (orders or selected):
        edges = [(i, j) for i, j, _ in arcs]
        dates = [t for _, _, t in arcs]
        rows = [(dates[e], tuple(row)) for e, row in independent(edges, len(names))]
        compute = _native if native else _python
        for team, values in compute(len(names), edges, dates, rows, orders, selected):
            by_team[team].append(values)

    level = {x: i for i, x in enumerate(times)}
    marginal = defaultdict(list)
    for a, b, start, stop, q in pairs.itertuples(index=False, name=None):
        marginal[a, b].append((level[start], level[stop]-1, q))

    groups, high, cond = [], [], []
    for idx in sorted(selected, key=lambda g: (len(g), g)):
        genes = tuple(names[i] for i in idx)
        groups.append(genes)
        k = len(genes)
        runs = []
        for a, b, q, loss, *_ in by_team[idx]:
            if q:
                _append(runs, a, b, (q, loss))
        for a, b, q, loss in runs:
            high.append((genes, k, a, b, times[a], times[b+1], q, loss))
        for col, (i, j) in enumerate(combinations(genes, 2)):
            given = tuple(x for x in genes if x not in (i, j))
            data = ((r[0], r[1], r[4+col], r[2]) for r in by_team[idx] if r[4+col])
            for a, b, *values in _contrasts(marginal.get((i, j), ()), data):
                cond.append((i, j, given, a, b, times[a], times[b+1], *values))

    span = ['first', 'last', 'start', 'stop']
    high = pd.DataFrame(high, columns=['genes', 'order', *span, 'q', 'loss'])
    cond = pd.DataFrame(cond, columns=['gene_i', 'gene_j', 'given', *span,
                                       'q_base', 'q_given', 'delta', 'q_team'])
    return Higher(high, cond, tuple(groups), tuple(times[1:-1]),
                  'native' if native else 'python')


def higher_joint(edges, layer='source', *, orders=(3,), teams=(), backend='auto'):
    """Discover positive SSCR teams and evaluate every pair within them.

    Explicit teams are always evaluated, even if their full q never rises.
    Use orders=() for targeted analysis. Level indices are one-based, inclusive.
    Scores use [start, stop); both-zero conditional intervals are implicit.
    """
    graph = _filtration(edges, layer, backend)
    return _from_graph(graph, _pairs(*graph, layer), orders, teams, backend)


def conditional_joint(edges, pair, given, layer='source', *, backend='auto'):
    """Pair dimensions in the original H1, given one or two removed vertices."""
    pair = tuple(pair)
    if len(pair) != 2:
        raise ValueError("Specify exactly two focal genes.")
    team = pair + ((given,) if isinstance(given, str) else tuple(given))
    c = higher_joint(edges, layer, orders=(), teams=[team], backend=backend).conditions
    return c[c.gene_i.isin(pair) & c.gene_j.isin(pair)].reset_index(drop=True)
