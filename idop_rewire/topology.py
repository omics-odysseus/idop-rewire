"""Link five-term input changes to persistence and back to the signed EI curves."""
from dataclasses import dataclass
from time import perf_counter
from math import fsum

import numpy as np
import pandas as pd

from . import _glmy, _terminal
from scipy.optimize import linear_sum_assignment
from .matching import PARTS, _divide, _release
from .pipeline import Network, run
from .joint import joint


LAYERS = ('total', *PARTS)
DELTA = ['d_' + part for part in PARTS]


class _Inputs:
    """Cache physical norms and dot products for all masks of one target."""
    def __init__(self, fit, j):
        active = fit.curves[:, j].any(axis=-1).any(axis=0)
        self.ids = np.flatnonzero(active)
        self.rule = fit.matching
        x, y = fit.curves[:, j, active] * np.sqrt(fit.weights)
        self.p, self.q = np.linalg.norm(x, axis=1), np.linalg.norm(y, axis=1)
        self.sim = np.abs(x @ y.T)
        self.energy = np.einsum('ij,ij->i', x-y, x-y)
        dot = np.einsum('ij,ij->i', x, y)
        self.flip = 4*np.maximum(-dot, 0.)
        unit = _divide(x, self.p[:,None]) - np.where(dot < 0, -1., 1.)[:,None]*_divide(y, self.q[:,None])
        self.own = self.p*self.q*np.einsum('ij,ij->i', unit, unit)

    def terms(self, keep):
        p, q = keep*self.p, keep*self.q
        a, b = np.linalg.norm(p, axis=1), np.linalg.norm(q, axis=1)
        u, v = _divide(p, a[:,None]), _divide(q, b[:,None])
        L, R = _release(u, v, self.rule)
        bal = a*b*(((u-v)**2-(L+R)**2).sum(1)+((np.sort(L)-np.sort(R))**2).sum(1))
        left, right = _divide(L, u), _divide(R, v)
        # A one-sided source is released in full, independently of other masks.
        left[(p>0)&(q==0)] = 1.
        right[(q>0)&(p==0)] = 1.
        gain = np.zeros(len(keep))
        gap = np.zeros(len(keep))
        for k, (l,r) in enumerate(zip(left,right)):
            i, j = np.flatnonzero(l), np.flatnonzero(r)
            if not len(i) or not len(j):
                continue
            cost = self.sim[np.ix_(i,j)] * l[i,None] * r[j]
            matches = cost[linear_sum_assignment(cost, maximize=True)]
            # Physical units avoid a norm/divide/multiply round trip when an
            # unrelated source is omitted. Sum identical products identically.
            ceiling = np.sort(self.p*l)*np.sort(self.q*r)
            gain[k] = fsum(matches)
            gap[k] = max(0., fsum(ceiling) - gain[k])
        return np.column_stack(((a-b)**2, bal, 2*gap, 2*gain, np.zeros_like(gain)))

    def changes(self, omit):
        keep = np.ones((len(omit)+1, len(self.ids)), bool)
        keep[1:] = ~omit
        joint = self.terms(keep)
        delta = joint[0] - joint[1:]
        if not self.p.any() or not self.q.any():
            delta[:,0] = omit @ self.energy
        delta[:,2] += omit @ self.own
        delta[:,4] = omit @ self.flip
        return delta

    def scores(self, keep):
        out = self.terms(keep)
        out[:,2] += keep @ self.own
        out[:,4] = keep @ self.flip
        return out


def _edges(fit):
    names = fit.scores.index
    blocks = []
    for j in range(len(names)):
        target = _Inputs(fit, j)
        n = len(target.ids)
        if n:
            delta = target.changes(np.eye(n, dtype=bool))
            blocks.append(np.column_stack((target.ids, np.full(n,j), target.energy, delta)))
    table = np.vstack(blocks) if blocks else np.empty((0,3+len(PARTS)))
    s, t = table[:,0].astype(int), table[:,1].astype(int)
    edges = pd.DataFrame(dict(source=names.take(s), target=names.take(t), total=table[:,2]))
    edges[DELTA] = table[:,3:]
    return edges, s, t


def _betti(levels, intervals, max_dim):
    # Includes level zero; equal weights enter together, [birth, death).
    levels = np.sort(np.asarray(levels, dtype=float))
    t = np.unique(np.r_[0., levels])
    table = dict(threshold=t, edges=levels.searchsorted(t, side='right'))
    for k in range(max_dim+1):
        starts = np.sort([b for d,b,_,_ in intervals if d == k])
        ends = np.sort([e for d,_,e,_ in intervals if d == k])
        table[f'b{k}'] = starts.searchsorted(t, 'right') - ends.searchsorted(t, 'right')
    return pd.DataFrame(table)


@dataclass(frozen=True)
class Representative:
    layer: str
    dimension: int
    number: int
    birth: float
    death: float
    paths: tuple

    def steps(self):
        return tuple(dict.fromkeys(edge for p in self.paths for edge in zip(p, p[1:])))


@dataclass
class Trace:
    network: Network
    edges: pd.DataFrame
    bars: pd.DataFrame
    betti: pd.DataFrame
    representatives: list
    elapsed: dict
    backend: str = "python"

    def joint(self, layer="source", *, backend="auto"):
        """Return constant positive joint-loss runs in one edge layer."""
        return joint(self.edges, layer=layer, backend=backend)

    def curve(self, source, target):
        names = self.network.scores.index
        a, b = self.network.curves[:, names.get_loc(target), names.get_loc(source)]
        return pd.DataFrame(dict(log1p_ei=self.network.nodes, ref=a, case=b,
                                 weight=self.network.weights))

    def edges_for(self, rep):
        steps = list(rep.steps())
        if not steps:
            return self.edges.iloc[:0]
        return self.edges.set_index(['source', 'target']).loc[steps].reset_index()

    def effect(self, rep):
        """Full minus jointly masked scores for one representative's unique steps."""
        fit = self.network
        names = fit.scores.index
        by_target = {}
        for a, b in rep.steps():
            by_target.setdefault(names.get_loc(b), []).append(names.get_loc(a))
        change = np.zeros(len(PARTS))
        for j, group in by_target.items():
            target = _Inputs(fit, j)
            change += target.changes(np.isin(target.ids, group)[None])[0]
        return pd.Series(change, index=DELTA)

    def profile(self):
        """Track the five terms through the nested total graph. Keep unchanged inputs."""
        fit = self.network
        view = self.betti.loc[self.betti.layer == 'total'].reset_index(drop=True)
        levels = view.threshold.to_numpy()
        if not len(levels):
            raise ValueError("Include 'total' in layers for a cumulative profile.")
        changes = [[] for _ in levels]
        for j in range(len(fit.scores)):
            target = _Inputs(fit, j)
            steps = np.unique(target.energy[target.energy>0])
            if len(steps):
                values = target.scores(target.energy <= steps[:,None])
                for index, row in zip(levels.searchsorted(steps), values):
                    changes[index].append((j,row))
        profile = np.zeros((len(view),len(PARTS)))
        current = np.zeros((len(fit.scores),len(PARTS)))
        for k, updates in enumerate(changes):
            for j, row in updates:
                current[j] = row
            profile[k] = current.sum(axis=0)
        view[list(PARTS)] = profile
        energy = np.sort(self.edges.total.to_numpy())
        view['total'] = np.r_[0., np.cumsum(energy[energy>0])][view.edges]
        return view


def trace(fit, *, layers=LAYERS, max_dim=2, max_paths=100_000, representatives=True, backend="auto"):
    """Total change and signed leave-one-edge-out sensitivities; use magnitudes for GLMY."""
    if isinstance(layers, str):
        layers = (layers,)
    layers = tuple(dict.fromkeys(layers))
    if not layers or not set(layers).issubset(LAYERS):
        raise ValueError(f"Choose one or more of {LAYERS}.")
    start = perf_counter()
    backend = _terminal.resolve(backend, len(fit.scores), max_dim)
    barcode = _terminal.barcode if backend == "native" else _glmy.barcode
    edges, s, t = _edges(fit)
    labels = fit.scores.index.tolist()
    ablated = perf_counter()
    reps, intervals, curves = [], [], []
    elapsed = dict(mask=ablated-start)
    for layer in layers:
        begin = perf_counter()
        weights = edges['total' if layer == 'total' else 'd_'+layer].abs().to_numpy()
        graph = {(int(i), int(j)): float(w) for i,j,w in zip(s,t,weights) if w > 0}
        rows = barcode(labels, graph, max_dim, max_paths, representatives)
        numbers = [0]*(max_dim+1)
        for d,b,e,paths in reversed(rows):
            numbers[d] += 1
            key = (layer,d,numbers[d],b,e)
            intervals.append(key)
            if representatives:
                reps.append(Representative(*key, paths))
        curves.append(_betti(list(graph.values()), rows, max_dim).assign(layer=layer))
        elapsed[layer] = perf_counter()-begin
    bars = pd.DataFrame(intervals, columns=['layer','dimension','number','birth','death'])
    betti = pd.concat(curves, ignore_index=True)
    elapsed['trace'] = perf_counter()-start
    return Trace(fit, edges, bars, betti, reps, elapsed, backend)


def analyze(xs, names, *, mode='quick', matching='contrast', solver='raw',
            compression='auto', **options):
    """Two expression matrices -> qdODE -> five terms -> GLMY."""
    return trace(run(xs, names, mode=mode, matching=matching, solver=solver,
                     compression=compression), **options)
