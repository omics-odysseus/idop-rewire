"""Fixed-threshold higher SSCR and paired perturbation screens."""
from itertools import combinations
from math import exp, isfinite, log, nextafter, sqrt

import numpy as np
import pandas as pd

from ._routes import basis, bits, independent
from .higher import _duals
from .joint import _filtration

try:
    from . import _point_core
except ImportError:
    _point_core = None


class PointPlan:
    """Evaluate (q, total loss, reuse code) for fixed triples and quadruples.

    Queries retain input order. A reference maps (source, target) to signed
    weight. Codes: 0 recomputed, 1 local certificate, 2 identical active graph.
    The portable backend always recomputes.
    """

    def __init__(self, nodes, teams, thresholds, *, reference=None, backend="auto"):
        if backend not in ("auto", "native", "python"):
            raise ValueError("Choose auto, native or python")
        if backend == "native" and _point_core is None:
            raise RuntimeError("The fixed-query extension is unavailable")
        self.backend = "native" if _point_core is not None and backend != "python" else "python"
        nodes = tuple(nodes)
        self.ids = {g: i for i, g in enumerate(nodes)}
        if len(self.ids) != len(nodes):
            raise ValueError("Node labels must be unique")
        groups = []
        for g in teams:
            if isinstance(g, str):
                raise ValueError("Supply a tuple of gene labels per query")
            team = tuple(self.ids[v] for v in g)
            if len(team) not in (3, 4) or len(set(team)) != len(team):
                raise ValueError("Each team needs three or four distinct genes")
            groups.append(team)
        self._groups = tuple(groups)
        self._cuts = np.asarray(tuple(thresholds), dtype=float)
        if (self._cuts.shape != (len(groups),) or not np.isfinite(self._cuts).all()
                or (self._cuts < 0).any()):
            raise ValueError("Use one finite nonnegative threshold per query")
        if not groups:
            return
        if self.backend == "native":
            packed = np.full((len(groups), 4), -1, dtype=np.int32)
            for i, team in enumerate(groups):
                packed[i, :len(team)] = team
            a, b = (b"", b"")
            if reference is not None:
                arcs, weights = self.encode(reference)
                a, b = arcs.tobytes(), weights.tobytes()
            self._handle = _point_core.prepare(len(nodes), int(reference is not None),
                                                packed.tobytes(), self._cuts.tobytes(), a, b)

    def encode(self, w):
        """Return integer arc endpoints and the corresponding weight vector."""
        edges = np.asarray([(self.ids[i], self.ids[j]) for i, j in w],
                           dtype=np.int32).reshape(-1, 2)
        return edges, np.fromiter(w.values(), np.float64, len(w))

    def _python(self, edges, weights):
        active = np.flatnonzero((weights != 0) & (abs(weights) <= self._cuts.max()))
        order = active[np.argsort(abs(weights[active]), kind="stable")]
        arcs = [tuple(e) for e in edges[order].tolist()]
        values = abs(weights[order])
        n = len(self.ids)
        ends = np.searchsorted(values, self._cuts, side="right")
        rows = [(last, bits(row)) for last, row in independent(arcs, n)]
        output = np.zeros((len(ends), 3), dtype=np.int32)
        boundaries = []
        cursor = 0
        last = -1
        for i in np.argsort(ends):
            end = ends[i]
            if end != last:
                while cursor < len(rows) and rows[cursor][0] < end:
                    boundaries.append(rows[cursor][1])
                    cursor += 1
                dual = _duals(n, arcs[:end], boundaries)
                last = end
            if dual is not None:
                team = self._groups[i]
                loss = len(dual(team))
                faces = combinations(team, len(team)-1)
                q = loss - len(basis(x for face in faces for x in dual(face)))
                output[i, :2] = q, loss
        return output

    def arrays(self, edges, weights, reuse=True):
        """One row per query. Endpoints are zero-based indices in nodes."""
        e, w = np.asarray(edges), np.asarray(weights, dtype=np.float64)
        if e.ndim != 2 or e.shape[1] != 2 or w.shape != (len(e),):
            raise ValueError("Use an m by 2 integer arc array and m weights")
        if e.dtype.kind not in "iu" or (len(e) and (e.min() < 0 or e.max() >= len(self.ids))):
            raise ValueError("Arc endpoints must be integer node indices in range")
        if not self._groups:
            return np.empty((0, 3), dtype=np.int32)
        e = np.asarray(e, dtype=np.int32)
        if self.backend == "native":
            out = _point_core.scores(self._handle, int(reuse), e.tobytes(), w.tobytes())
            return np.frombuffer(out, np.int32).reshape(-1, 3)
        if not np.isfinite(w).all() or (e[:, 0] == e[:, 1]).any():
            raise ValueError("Use finite weights and no self loops")
        used = e[(w != 0) & (abs(w) <= self._cuts.max())]
        if len({tuple(a) for a in used}) != len(used):
            raise ValueError("Duplicate directed edge")
        return self._python(e, w)

    def scores(self, w, reuse=True):
        """Score the plan on a mapping of directed arcs to signed weights."""
        return self.arrays(*self.encode(w), reuse=reuse)


def _log_width(a, b):
    return log(b/a) if isfinite(b/a) else log(b) - log(a)


def _windows(intervals, upper):
    # A change of loss need not interrupt the positive joint predicate.
    bins = [{}, {}]
    for r in intervals.itertuples():
        if r.q <= 0:
            continue
        for strict in range(1 + int(r.q == r.loss)):
            runs = bins[strict].setdefault(tuple(r.genes), [])
            if runs and runs[-1][1] == r.start:
                runs[-1] = (runs[-1][0], r.stop)
            else:
                runs.append((r.start, r.stop))
    for strict, groups in enumerate(bins):
        for team, runs in groups.items():
            a, b = max(runs, key=lambda z: _log_width(z[0], min(z[1], upper)))
            upper_edge = min(b, upper)
            product = a * upper_edge
            mid = sqrt(product) if 0 < product < float("inf") else sqrt(a)*sqrt(upper_edge)
            mid = min(max(a, mid), upper_edge, nextafter(b, a))
            yield team, bool(strict), mid, _log_width(a, upper_edge)


def _nonedges(n, edges, rng):
    m = len(edges)
    count = min(n*(n-1)-m, m)
    if n*n > max(1048576, 64*m):
        taken = set(map(tuple, edges.tolist()))
        result = []
        while len(result) < count:
            for i,j in rng.integers(n, size=(count-len(result),2)).tolist():
                if i != j and (i,j) not in taken:
                    result.append((i,j))
                    taken.add((i,j))
        return np.asarray(result, dtype=np.int32).reshape(-1,2)
    first = np.full(n*n, m, dtype=np.int32)
    first[edges[:,0]*n + edges[:,1]] = -1
    first[::n+1] = -1
    if count < m:
        available = np.flatnonzero(first >= 0)
        rng.shuffle(available)
        return np.column_stack(divmod(available,n)).astype(np.int32)
    # Block sampling without replacement, in the order of first acceptance.
    rank = np.arange(m, dtype=np.int32)
    out = np.empty_like(edges)
    fill = 0
    while fill < count:
        uv = rng.integers(n, size=(count-fill, 2))
        key = uv[:,0]*n + uv[:,1]
        index = rank[:len(key)]
        np.minimum.at(first, key, index)
        accepted = uv[first[key] == index]
        first[key] = -1
        out[fill:fill+len(accepted)] = accepted
        fill += len(accepted)
    return out


def _draw(n, e, base, rng, p, mixed):
    w = base * np.exp(p*rng.normal(size=len(e)))
    yield e, w
    if mixed:
        keep = rng.random(len(e)) >= p
        pool = _nonedges(n, e, rng)
        use = rng.random(len(pool)) < p
        value = rng.choice(base, size=len(pool))
        z = rng.normal(size=len(pool))
        extra = np.fromiter((a*exp(p*b) for a,b in zip(value[use],z[use])), float)
        yield np.concatenate((e[keep], pool[use])), np.concatenate((w[keep], extra))


def stability(edges, higher, layer="source", *, draws=100, noise=0.05,
              mixed=False, seed=0, backend="auto"):
    """Recheck the widest joint and strict windows of a Higher result.

    Each draw perturbs log magnitudes with standard deviation noise. mixed=True
    also evaluates a paired deletion/insertion arm at the same probability.
    Frequencies refer to graph perturbations, not independent subjects.
    """
    if not isinstance(draws, (int, np.integer)) or draws <= 0 or not 0 <= noise <= 1:
        raise ValueError("Use positive integer draws and noise between zero and one")
    genes, _, levels, _ = _filtration(edges, layer, backend)
    if tuple(levels[1:-1]) != higher.levels:
        raise ValueError("Use the network and layer that generated the Higher result")
    columns = ["genes","strict","threshold","log_width","mode","hits","draws","frequency"]
    selected = list(_windows(higher.intervals, float(levels[-2])))
    if not selected:
        return pd.DataFrame(columns=columns)
    col = layer if layer in ("weight", "total") else "d_" + layer
    net = {(a,b):abs(float(x)) for a,b,x in
           edges[["source","target",col]].itertuples(index=False,name=None) if x != 0}
    teams, strict, cuts, _ = zip(*selected)
    plan = PointPlan(genes, teams, cuts, reference=net, backend=backend)
    e, base = plan.encode(net)
    general = ~np.asarray(strict)
    def hits(r):
        return (r[:,0] > 0) & (general | (r[:,0] == r[:,1]))
    if not hits(plan.arrays(e,base)).all():
        raise ValueError("A selected interval disagrees with the supplied graph")
    modes = ("weight","mix") if mixed else ("weight",)
    tally = np.zeros((len(modes),len(selected)), dtype=np.int64)
    if noise == 0:
        tally.fill(draws)
    else:
        entropy = [int(seed)] if isinstance(seed, (int,np.integer)) else list(seed)
        for rep in range(draws):
            rng = np.random.default_rng([*entropy, rep, 0])
            for j, (arcs, w) in enumerate(_draw(len(genes), e, base, rng, noise, mixed)):
                tally[j] += hits(plan.arrays(arcs, w, reuse=(j == 0)))
    data = [(*record, name, int(n), draws, n/draws)
            for name, counts in zip(modes,tally) for record,n in zip(selected,counts)]
    return pd.DataFrame(data,columns=columns)
