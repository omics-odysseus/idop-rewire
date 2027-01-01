"""Private and shared freedom of source choices along a directed filtration."""
from bisect import bisect_right
from collections import defaultdict
from dataclasses import dataclass

import pandas as pd

from ._routes import Graph, scan, add, basis, red, insert, reduce_tag, ones
from ._recovery import Recovery
from .cooperation import _edges, KEYS


@dataclass
class Plasticity:
    """An empty team denotes a source required across all feasible solutions."""
    windows: pd.DataFrame
    intervals: pd.DataFrame
    transitions: pd.DataFrame


WINDOW = ['case', *KEYS, 'first', 'last']
INTERVAL = 'case team gene start end p h type layers threshold until_exclusive'.split()
CHANGE = ('case team gene layer p0 h0 p1 h1 before after nested affine '
          'retained absorbed new_shared').split()


def network(edges, layer='source'):
    g = Graph(_edges(edges, layer))
    return _index(g, scan(g)[2])


def _index(g, records):
    events = {(g.names[e[0]], g.names[e[1]], e[2]): e for e in records}
    ids = {g.label(a): a for a in range(len(g.edges))}
    # Stable local coordinates identify original arrows, even when their quotient columns coincide.
    deg = [0] * g.n
    bits = []
    for u, _ in g.edges:
        bits.append(1 << deg[u])
        deg[u] += 1
    return g, events, ids, bits


def rank(vs):
    return len(basis(vs))


def solve(q, cols):
    """One witness and the fundamental circuits in the target's matroid component."""
    P, deps = {}, []
    for j, (_, _, v) in enumerate(cols):
        z = insert(P, v, 1 << j)
        if z is not None:
            deps.append(z)
    rem, w = reduce_tag(P, q)
    if rem or not q:
        raise ValueError('The recovery target must be nonzero and attainable on this layer.')
    mask = w
    while True:
        prev = mask
        for z in deps:
            if z & mask:
                mask |= z
        if mask == prev:
            return w, mask, [z for z in deps if z & mask]


def spaces(q, cols, bits, team=None):
    """For each source, return bases of its private and projected kernels and a local witness."""
    w, mask, deps = solve(q, cols)
    groups = defaultdict(list)
    projected = defaultdict(dict)
    witness = defaultdict(int)
    for j in ones(mask):
        a, u, v = cols[j]
        groups[u].append((a, u, v))
        if (w >> j) & 1:
            witness[u] |= bits[a]
    for z in deps:
        pieces = {}
        for j in ones(z):
            a, u, _ = cols[j]
            pieces[u] = pieces.get(u, 0) | bits[a]
        for u, part in pieces.items():
            add(projected[u], part)
    must = frozenset(u for u, y in witness.items() if red(projected[u], y))
    states = {}
    for u, block in groups.items():
        P, private = {}, []
        for a, _, v in block:
            z = insert(P, v, bits[a])
            if z is not None:
                private.append(z)
        states[u] = tuple(private), tuple(projected[u].values()), witness[u]
    return must, states, {u: tuple(c) for u, c in groups.items()}


def _kind(p, h):
    return ('rigid', 'shared', 'private', 'mixed')[2 * (p > 0) + (h > 0)]


def _channels(old, new):
    L, B, x = old
    M, C, y = new
    if rank(B + C) != len(C) or rank(L + M) != len(M):
        return 0, 0, None, None, None
    affine = int(rank(C + (x ^ y,)) == len(C))
    # Dimension of the image of the old shared quotient B/L in C/M.
    keep = rank(B + M) - len(M)
    return 1, affine, keep, len(B) - len(L) - keep, len(C) - len(M) - keep


def _windows(result):
    main = {tuple(getattr(r, k) for k in KEYS) + (r.first,): r.case
            for r in result.contexts.itertuples()}
    if result.recovery.empty:
        return
    extra = 0
    for key, grp in result.recovery.groupby(KEYS, sort=True):
        rows = []
        for row in grp.sort_values('start').itertuples():
            if not rows or row.start > rows[-1][1] + 1:
                rows.append([row.start, row.end, bool(row.required_sources)])
            else:
                rows[-1][1] = row.end
                rows[-1][2] |= bool(row.required_sources)
        for lo, hi, mandatory in rows:
            case = main.get((*key, lo))
            if case is None:
                extra += 1
                case = f'A{extra:03d}'
            yield (case, *key, lo, hi), mandatory


def _trace(g, R, bits, labels, case, teams, intervals, transitions):
    last, cache = {}, {}

    def record(t, end, team, u, state):
        key = team, u
        L, B, _ = state
        p, h = len(L), len(B) - len(L)
        if key in last:
            row, prev = last[key]
            if row[4] + 1 == t:
                a, b = row[5:7]
                if prev != state:
                    flow = _channels(prev, state)
                    if (p, h) != (a, b) or not flow[1] or flow[3] or flow[4]:
                        transitions.append([case, team, g.names[u], t, a, b, p, h,
                                            _kind(a, b), _kind(p, h), *flow])
                if (a, b) == (p, h):
                    row[4] = end
                    last[key] = row, state
                    return
        row = [case, team, g.names[u], t, end, p, h, _kind(p, h)]
        intervals.append(row)
        last[key] = row, state

    # A constant AND/OR formula need not have constant freedoms. Include every
    # boundary pivot and every arrow arrival, as well as team membership changes.
    cuts = {R.first, R.stop, *R.times, *R.forced.values()}
    cuts.update(when for when, _, _ in R.cols if when > R.first)
    starts, stops = defaultdict(list), defaultdict(list)
    for row in teams:
        starts[row.start].append(row.members)
        stops[row.end + 1].append(row.members)
    cuts.update(starts)
    cuts.update(stops)
    active = {}
    forced_until = max(R.forced.values(), default=R.first)
    team_ids = {labels[u] for row in teams for u in row.members.split('+')}
    local = [(a, when, u, v) for a, (when, u, v) in zip(R.ids, R.cols) if u in team_ids]
    levels = sorted(cuts)
    for t, limit in zip(levels, levels[1:]):
        for name in stops[t]:
            active.pop(name)
            cache.pop(name, None)
        for name in starts[t]:
            active[name] = tuple(labels[gene] for gene in name.split('+'))
        if not active and t >= forced_until:
            continue
        keep = -(1 << bisect_right(R.times, t))
        q = R.target & keep
        if t < forced_until:
            cols = [(a, u, v & keep) for a, (when, u, v) in zip(R.ids, R.cols)
                    if when <= t and v & keep]
            must, states, groups = spaces(q, cols, bits)
            for u in sorted(must):
                record(t, limit - 1, '', u, states[u])
        else:
            # Restriction cannot connect a disjoint component to the target.
            # Once no source is mandatory, solve only the active teams.
            blocks = defaultdict(list)
            for a, when, u, v in local:
                if when <= t and (x := v & keep):
                    blocks[u].append((a, u, x))
            groups = {u: tuple(block) for u, block in blocks.items()}
        for name, team in active.items():
            # Restricting columns cannot add a circuit through q. Recompute the
            # component inside each fixed team only when its input columns change.
            sig = q, tuple(groups[u] for u in team)
            if name not in cache or cache[name][0] != sig:
                sub = [c for block in sig[1] for c in block]
                _, profile, _ = spaces(q, sub, bits)
                cache[name] = sig, profile
            profile = cache[name][1]
            for u in team:
                record(t, limit - 1, name, u, profile[u])


def plasticity(edges, result, layer='source'):
    """Trace local arrow choices on the same network and layer as cooperate().

    p counts independent changes with all partners held fixed. h counts additional
    changes possible when partners may adjust. Windows include every conflict;
    team rows cover the minimal teams in result.lifetimes. Endpoints are inclusive.
    """
    return _plasticity(result, lambda: network(edges, layer))


def _plasticity(result, get_index, boundary=None):
    windows, intervals, transitions = [], [], []
    teams = defaultdict(list)
    for r in result.lifetimes.itertuples():
        if r.role == 'team':
            teams[r.case].append(r)
    net = None
    for window, mandatory in _windows(result):
        windows.append(window)
        case, i, j, b, avoid, e, f, lo, hi = window
        if not mandatory and case not in teams:
            continue
        if net is None:
            net = get_index()
            g, events, ids, bits = net
            labels = {gene: u for u, gene in enumerate(g.names)}
        gone = (ids[e], ids[f])
        raw = boundary.restrict(gone, hi) if boundary is not None else None
        R = Recovery(g, events[i, j, b], labels[avoid], gone, lo, hi, raw=raw)
        _trace(g, R, bits, labels, case, teams[case], intervals, transitions)
    for row in intervals:
        a, b = row[3:5]
        row.extend((b - a + 1, g.levels[a], g.levels[b + 1] if b + 1 < len(g.levels) else ''))
    return Plasticity(pd.DataFrame(windows, columns=WINDOW),
                      pd.DataFrame(intervals, columns=INTERVAL),
                      pd.DataFrame(transitions, columns=CHANGE))
