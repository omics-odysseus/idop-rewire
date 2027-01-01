"""Minimal-team participation in persistent source recovery."""
from collections import Counter, defaultdict
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import ArpackError, eigs
from scipy.stats import rankdata

from .cooperation import KEYS, _edges
from ._routes import Graph
from ._zdd import Diagram, sort_family


@dataclass
class Participation:
    """Global gene scores, context-specific scores, and the entry rules."""
    genes: pd.DataFrame
    case_scores: pd.DataFrame
    rules: pd.DataFrame


_DETAILS = ['case', 'gene', *KEYS, 'first', 'last', 'entry_P', 'entry_required',
            'entry_ec_out_rank', 'entry_ec_in_rank', 'P', 'DP', 'required_fraction',
            'participates_fraction']
_RULES = ['case', *KEYS, 'start', 'last', 'eligible', 'required', 'n_teams', 'formula']


def _membership(clauses):
    """Count all minimal teams and visits to each gene via two ZDD passes."""
    family = [set(c) for c in clauses]
    labels = sorted(set().union(*family))
    codes = {v: 1 << i for i, v in enumerate(labels)}
    z = Diagram(sort_family(sum(codes[v] for v in c) for c in family))
    size = len(z.bits)
    count = [0, 1] + [0] * (size - 2)
    for i in range(2, size):
        count[i] = count[z.lo[i]] + count[z.hi[i]]
    # Each prefix selecting v combines with every suffix at its high child.
    prefix = [0] * size
    prefix[z.root] = 1
    visits = {v: 0 for v in labels}
    for i in range(size - 1, 1, -1):
        if prefix[i]:
            a, b = z.lo[i], z.hi[i]
            visits[labels[z.bits[i].bit_length() - 1]] += prefix[i] * count[b]
            prefix[a] += prefix[i]
            prefix[b] += prefix[i]
    return count[z.root], visits


def _eigen(a):
    """Max-normalized Perron scores; no directed cycle or a tied root gives NA."""
    n = a.shape[0]
    missing = np.full(n, np.nan)
    _, labels = connected_components(a, connection='strong')
    cyc = np.flatnonzero(np.bincount(labels) > 1)
    if not len(cyc):
        return missing
    try:
        if len(cyc) > 1:
            radii = []
            for i in cyc:
                ids = np.flatnonzero(labels == i)
                sub = a[ids, :][:, ids]
                if len(ids) < 8:
                    radii.append(max(np.linalg.eigvals(sub.toarray()).real))
                else:
                    radii.append(eigs(sub, k=1, which='LR', v0=np.ones(len(ids)),
                                      tol=1e-12, return_eigenvectors=False)[0].real)
            r, s = sorted(radii, reverse=True)[:2]
            if s >= r * (1 - 1e-9):
                return missing
        if n < 3:
            lam, vec = np.linalg.eig(a.toarray())
            j = np.argmax(lam.real)
        else:
            lam, vec = eigs(a, k=1, which='LR', v0=np.ones(n), tol=1e-12)
            j = 0
    except (ArpackError, np.linalg.LinAlgError):
        return missing
    x = vec[:, j].real
    x = x / x[np.argmax(abs(x))]
    x[abs(x) < 1e-12] = 0
    root = lam[j].real
    if root <= 0 or min(x) < -1e-10 or max(abs(a @ x - root * x)) >= 1e-8 * root:
        return missing
    return np.maximum(0, x)


def _central(g, limit, removed=()):
    ids = [a for a in range(limit) if a not in removed]
    uv = np.asarray(g.edges, dtype=int).reshape(-1, 2)[ids]
    w = np.asarray(g.levels)[np.asarray(g.ts, dtype=int)[ids]]
    a = csr_matrix((w, (uv[:, 0], uv[:, 1])), shape=(g.n, g.n))
    out, incoming = _eigen(a), _eigen(a.T)
    if removed:
        return out, incoming
    sym = _eigen(a + a.T)
    a.data[:] = 1.
    return {'out': out, 'sym': sym, 'in': incoming, 'binary': _eigen(a)}


def _rank(a):
    return rankdata(-np.round(a, 12), method='average')


def participation(edges, result, layer='source'):
    """Average team memberships over levels, then contexts, then parent events.

    Pass the same edges and layer to cooperate and participation. P counts a
    full visit for each member; DP divides a team's credit among its members.
    With no cooperative window, participation is undefined, not zero.
    """
    return _participation(Graph(_edges(edges, layer)), result)


def _participation(g, result):
    ids = {v: i for i, v in enumerate(g.names)}
    labels = {g.label(a): a for a in range(len(g.edges))}
    central = _central(g, len(g.edges))
    genes = pd.DataFrame({'gene': g.names, **central})
    for key, x in central.items():
        genes[key + '_rank'] = _rank(x)

    life, steps, parent = defaultdict(list), defaultdict(list), defaultdict(list)
    for x in result.lifetimes.itertuples():
        life[x.case].append(x)
    for x in result.segments.itertuples():
        steps[x.case].append(x)
    records, rules = [], []
    entry_counts, full_counts = Counter(), Counter()
    for context in result.contexts.to_dict('records'):
        key = {name: context[name] for name in KEYS}
        case, start, end = context['case'], context['first'], context['last']
        gone = (labels[key['e']], labels[key['f']])
        cut = {ids[key[name]] for name in ('i', 'j', 'avoid')}
        stop = g.start[start + 1]
        eligible = {u for a in range(g.start[key['birth'] + 1], stop) if a not in gone
                    for u, v in (g.edges[a],) if u not in cut and v not in cut}
        out, incoming = (_rank(x) for x in _central(g, stop, gone))
        totals = np.zeros((4, g.n))
        for seg in steps[case]:
            rows = [x for x in life[case] if x.start <= seg.start <= x.end]
            n, visits = _membership(x.members.split('|') for x in rows if x.role == 'clause')
            p = np.zeros(g.n)
            dp = np.zeros(g.n)
            for name, num in visits.items():
                p[ids[name]] = num / n
            for x in rows:
                if x.role == 'team':
                    team = x.members.split('+')
                    for name in team:
                        dp[ids[name]] += 1 / (len(team) * n)
            if seg.start == start:
                first = p
                must = {ids[v] for v, num in visits.items() if num == n}
                entry_counts.update(must)
            totals += seg.layers / context['layers'] * np.array([p, dp, p == 1, p > 0])
        parent[key['i'], key['j'], key['birth']].append(totals)
        full_counts.update(np.flatnonzero(totals[2] > 1 - 1e-12))
        for u in np.flatnonzero(totals[0]):
            records.append([case, g.names[u], *key.values(), start, end, first[u], int(u in must),
                            out[u], incoming[u], *totals[:, u]])
        rules.append([case, *key.values(), start, end, len(eligible),
                      ';'.join(sorted(g.names[u] for u in must)), context['total'], context['formula']])

    if parent:
        avg = np.mean([np.mean(group, axis=0) for group in parent.values()], axis=0)
        flat = np.mean([x for group in parent.values() for x in group], axis=0)
        for key, v in zip(('P', 'DP', 'mandatory', 'presence', 'case_average'), (*avg, flat[0])):
            genes[key] = v
            genes[key + '_rank'] = np.where(v > 0, _rank(v), np.nan)
        genes['entry_required'] = [entry_counts[u] for u in range(g.n)]
        genes['full_required'] = [full_counts[u] for u in range(g.n)]
        genes['parents_present'] = [sum(any(s[0, u] > 0 for s in group)
                                        for group in parent.values()) for u in range(g.n)]
    else:
        for key in ('P', 'DP', 'mandatory', 'presence', 'case_average'):
            genes[key] = genes[key + '_rank'] = np.nan
        genes[['entry_required', 'full_required', 'parents_present']] = np.nan
    return Participation(genes, pd.DataFrame(records, columns=_DETAILS),
                         pd.DataFrame(rules, columns=_RULES))
