"""Single-cell counts -> qdODE contributions -> signed redistribution -> GLMY."""
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from glmy_core import compute_barcode
from network_score import NetworkScore, score_networks


@dataclass
class Panel:
    genes: pd.Index
    axis: np.ndarray
    order: int | None
    pairs: np.ndarray
    effects: np.ndarray
    means: np.ndarray

    @classmethod
    def from_curves(cls, genes, axis, curves, *, order=None):
        """Map (source, target) to a signed curve on increasing log1p(EI) coordinates."""
        names = pd.Index(genes)
        x = np.asarray(axis, dtype=float)
        if not names.is_unique or names.hasnans:
            raise ValueError("Node names must be unique and nonmissing.")
        if (x.ndim != 1 or len(x) < 2 or not np.isfinite(x).all()
                or not np.all(np.diff(x) > 0)):
            raise ValueError("Use at least two increasing, finite log1p(EI) positions.")
        traces = {}
        for (source, target), curve in curves.items():
            i, j = names.get_loc(source), names.get_loc(target)
            if i == j:
                continue
            v = np.asarray(curve, dtype=float)
            if v.shape != x.shape or not np.isfinite(v).all():
                raise ValueError(f"Expected one finite value per position for {source} -> {target}.")
            if np.any(v):
                traces[i * len(names) + j] = v
        pairs = np.array(sorted(traces), dtype=int)
        effects = (np.column_stack([traces[k] for k in pairs])
                   if len(pairs) else np.empty((len(x), 0)))
        means = np.array([effects[:, j].mean() for j in range(len(pairs))])
        return cls(names, x, order, pairs, effects, means)

    def _on(self, axis):
        """Interpolate fitted contributions, not the curves used to construct the basis."""
        v = self.effects
        j = np.searchsorted(self.axis, axis).clip(1, len(self.axis) - 1)
        t = ((axis - self.axis[j-1]) / (self.axis[j] - self.axis[j-1]))[:, None]
        left = v[j-1]
        out = left + t * (v[j] - left)
        out -= out[0].copy()
        # The dense reference adds rows in EI order even if just one edge survives.
        total = np.zeros(len(self.pairs))
        for row in out:
            total += row
        return Panel(self.genes, axis, self.order, self.pairs, out, total / len(axis))


@dataclass
class Analysis:
    score: NetworkScore
    bars: pd.DataFrame
    representatives: list
    ref: Panel
    case: Panel
    min_part: float = 0.
    with_representatives: bool = True

    @property
    def axis(self):
        return self.ref.axis

    def edges_for(self, representative):
        """Only consecutive directed steps belong to the representative."""
        steps = dict.fromkeys((a, b) for path in representative.paths
                              for a, b in zip(path, path[1:]))
        edges = self.score.edges
        if not steps:
            return edges.iloc[:0]
        return edges.set_index(["source", "target"]).loc[list(steps)].reset_index()

    def curve(self, source, target):
        """Aligned signed cross-effects, before averaging and network normalization."""
        if source == target:
            raise ValueError("Choose a directed edge between two different genes.")
        names = self.ref.genes
        pair = names.get_loc(source) * len(names) + names.get_loc(target)

        def trace(panel):
            j = panel.pairs.searchsorted(pair)
            if j == len(panel.pairs) or panel.pairs[j] != pair:
                return np.zeros(len(self.axis))
            return panel.effects[:, j]

        return pd.DataFrame({"log1p_ei": self.axis, "ref": trace(self.ref),
                             "case": trace(self.case)})


def _compact(model, grid):
    """Gather only active cross-effects from the selected integrated basis."""
    n, p = grid.shape
    k = model.max_order
    design = model._design(grid)
    if not (model.coef_.index.equals(design.columns)
            and model.coef_.columns.equals(grid.columns)):
        raise ValueError("Coefficient labels must match the fitted design.")
    basis = design.to_numpy()[:, 1:].reshape(n, p, k)
    theta = model.coef_.to_numpy()[1:]
    i, j = np.nonzero(theta)
    pairs = np.unique((i // k) * p + j)
    pairs = pairs[pairs // p != pairs % p]
    src, dst = divmod(pairs, p)
    coef = theta.reshape(p, k, p)[src, :, dst]
    effects = (basis[:, src, :] * coef).sum(axis=2)

    # On identical grids adjacency_matrix averages basis columns before weighting.
    mu = np.ascontiguousarray(basis.transpose(1, 2, 0)).mean(axis=2)
    means = np.zeros(len(src))
    for r in range(k):
        means += mu[src, r] * coef[:, r]
    return Panel(grid.columns, grid.index.to_numpy(float), k, pairs, effects, means)


def _count_tables(counts, genes, trim_percent, points):
    from sparse_counts import fit_counts

    if isinstance(counts, pd.DataFrame) and not counts.columns.equals(genes):
        if not counts.columns.is_unique or set(counts.columns) != set(genes):
            raise ValueError("Use the same gene panel in both groups.")
        counts = counts.loc[:, genes]
    return fit_counts(counts, genes, block=16, trim_percent=trim_percent, n_samples=points)


def _prepare(counts, genes, trim_percent, points):
    raw = _count_tables(counts, genes, trim_percent, points)
    q, grid = raw["quasi_dynamic"], raw["curve_sample"]
    # fit_counts sorts cells stably. All BIC orders use the same response grid.
    x = q.index.to_numpy()
    axis = grid.index.to_numpy()
    if not np.all(np.diff(axis) > 0):
        raise ValueError("The fitted EI grid must be strictly increasing.")
    y = np.empty(grid.shape)
    for j, column in enumerate(q.to_numpy().T):
        y[:, j] = np.interp(axis, x, column)
    return grid, pd.DataFrame(y, index=grid.index, columns=genes), raw["curve_params"]


def fit_panel(counts, genes, *, max_order=2, trim_percent=0, points=30):
    """Fit one cell-by-gene matrix. Reuse the panel for comparisons with other groups."""
    from qd_fast import FastIDOP

    grid, response, params = _prepare(counts, pd.Index(genes), trim_percent, points)
    model = FastIDOP(max_order=max_order).fit(grid, response, power_function_params=params)
    return _compact(model, grid)


def compare(ref, case, *, max_dim=2, representatives=True, min_part=0.):
    """Score the whole network, then filter the redistribution graph by D_part."""
    names = ref.genes
    if not names.equals(case.genes) or len(ref.axis) != len(case.axis):
        raise ValueError("Panels must use the same ordered genes and number of grid points.")
    lo = max(ref.axis[0], case.axis[0])
    hi = min(ref.axis[-1], case.axis[-1])
    if lo >= hi or not np.isfinite(min_part) or min_part < 0:
        raise ValueError("A shared EI interval and a nonnegative finite min_part are required.")
    if not np.array_equal(ref.axis, case.axis):
        axis = np.linspace(lo, hi, len(ref.axis))
        ref, case = ref._on(axis), case._on(axis)
    score = next(_scores(ref, case, pointwise=False))
    return _topology(score, ref, case, max_dim, representatives, min_part)


def _scores(ref, case, *, pointwise):
    names = ref.genes
    ids = np.union1d(ref.pairs, case.pairs)
    src, dst = divmod(ids, len(names))
    a, b = (np.searchsorted(ids, p.pairs) for p in (ref, case))
    x, y = np.zeros((2, len(ids)))
    left, right = (ref.effects, case.effects) if pointwise else ([ref.means], [case.means])
    for u, v in zip(left, right, strict=True):
        x[a], y[b] = u, v
        x[np.abs(x) <= 1e-12] = 0.
        y[np.abs(y) <= 1e-12] = 0.
        if pointwise and (not x.any() or not y.any()):
            yield None
            continue
        keep = (x != 0) | (y != 0)
        edges = pd.DataFrame({"source": names.take(src[keep]), "target": names.take(dst[keep]),
                              "ref": x[keep], "case": y[keep]})
        yield score_networks(edges, names)


def _topology(score, ref, case, max_dim, representatives, min_part):
    e = score.edges
    graph = e.loc[e.D_part > min_part, ["source", "target", "D_part"]]
    graph = graph.rename(columns={"D_part": "weight"})
    result = compute_barcode(graph, nodes=list(ref.genes), max_dim=max_dim,
                             return_representatives=representatives)
    bars, reps = result if representatives else (result, [])
    return Analysis(score, bars, reps, ref, case, min_part, representatives)


def analyze(reference, case, genes, *, max_order=2, trim_percent=0, points=30,
            max_dim=2, representatives=True, min_part=0.):
    """Fit two groups independently; compare only across their shared log1p(EI) range."""
    genes = pd.Index(genes)
    options = dict(max_order=max_order, trim_percent=trim_percent, points=points)
    return compare(fit_panel(reference, genes, **options), fit_panel(case, genes, **options),
                   max_dim=max_dim, representatives=representatives, min_part=min_part)


def _ordered_counts(counts, names):
    """Give summation a reproducible cell order even within exact EI ties."""
    from scipy.sparse import issparse

    if isinstance(counts, pd.DataFrame):
        if not counts.columns.is_unique or set(counts.columns) != set(names):
            raise ValueError("Use the same gene panel in both groups.")
        counts = counts.loc[:, names].to_numpy()
    if not issparse(counts):
        x = np.asarray(counts)
        return x[np.lexsort(x.T)]
    x = counts.tocsc()
    order = np.arange(x.shape[0])
    for j in range(x.shape[1]):
        column = x[:, j:j+1].toarray().ravel()
        order = order[np.argsort(column[order], kind="stable")]
    return x[order]


def _tie_grid(counts, names, points):
    raw = _count_tables(_ordered_counts(counts, names), names, 0, points)
    grid, params = raw["curve_sample"], raw["curve_params"]
    q = raw["quasi_dynamic"]
    t, first, size = np.unique(q.index, return_index=True, return_counts=True)
    y = np.empty(grid.shape)
    for j, values in enumerate(q.to_numpy().T):
        means = np.add.reduceat(values, first) / size
        y[:, j] = np.interp(grid.index, t, means)
    return grid, pd.DataFrame(y, index=grid.index, columns=names), params


def fit_tie_mean(counts, genes, *, max_order=2, points=30):
    """Fit power curves on all cells; interpolate each gene's mean at identical EI."""
    from qd_fast import FastIDOP

    grid, response, params = _tie_grid(counts, pd.Index(genes), points)
    model = FastIDOP(max_order=max_order).fit(grid, response, power_function_params=params)
    return _compact(model, grid)


def ei_profile(out):
    """Score the fitted curves along EI without computing additional barcodes."""
    rows = []
    for k, score in enumerate(_scores(out.ref, out.case, pointwise=True)):
        if score is None:
            a, b = (np.abs(p.effects[k]) for p in (out.ref, out.case))
            totals = a[a > 1e-12].sum(), b[b > 1e-12].sum()
        else:
            totals = score.T_ref, score.T_case
        row = dict(log1p_EI=out.axis[k], T_ref=totals[0], T_case=totals[1], D=np.nan,
                   source=None, target=None, edge_share_pct=np.nan)
        if score is not None:
            row["D"] = score.D
            if score.D > 0:
                edge = score.edges.iloc[0]
                row.update(source=edge.source, target=edge.target, edge_share_pct=edge.share)
        rows.append(row)
    return pd.DataFrame(rows)


def at_positions(out):
    """Yield (index, log1p(EI), analysis) one slice at a time. No mass gives None."""
    for k, score in enumerate(_scores(out.ref, out.case, pointwise=True)):
        point = None
        if score is not None:
            point = _topology(
                score, replace(out.ref, means=out.ref.effects[k]),
                replace(out.case, means=out.case.effects[k]), out.bars.attrs["max_dim"],
                out.with_representatives, out.min_part,
            )
        yield k, out.axis[k], point


def _arrow(edge):
    return f"{edge.source}->{edge.target}"


def _describe(k, t, point):
    row = dict(grid_index=k, log1p_EI=t, D=np.nan)
    if point is None:
        yield row
        return
    edges = point.score.edges
    edges = edges.loc[edges.D_part > point.min_part]
    bars = point.bars
    row.update(D=point.score.D, n_edges=len(edges),
               leading_edge=_arrow(edges.iloc[0]) if len(edges) else None)
    for d in range(bars.attrs["max_dim"] + 1):
        deaths = bars.loc[bars.dimension == d, "death"]
        row[f"intervals_H{d}"] = len(deaths)
        row[f"final_beta{d}"] = int(np.isinf(deaths).sum())

    def entering(value):
        return ";".join(_arrow(e) for e in edges.loc[edges.D_part == value].itertuples())

    if not point.with_representatives:
        yield row
        return
    reps = [r for r in point.representatives if r.dimension > 0]
    if not reps:
        yield row
    for r in reps:
        path = ";".join("->".join(map(str, p)) for p in r.paths)
        used = point.edges_for(r)
        yield dict(row, dim=r.dimension, birth=r.birth, death=r.death,
                   lifetime=r.death-r.birth, birth_entries=entering(r.birth),
                   death_entries=entering(r.death), representative=path,
                   leading_in_representative=any(
                       _arrow(e) == row["leading_edge"] for e in used.itertuples()))


def profile_table(out):
    """One row per positive-dimensional representative, or a summary row at that EI."""
    return pd.DataFrame(row for point in at_positions(out) for row in _describe(*point))
