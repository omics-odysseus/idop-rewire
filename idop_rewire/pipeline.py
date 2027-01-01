"""Build two networks, check candidate zeros, then compare sources on shared EI."""
from dataclasses import dataclass
from time import perf_counter

import numpy as np
import pandas as pd

from . import _fit, _kkt, _regularize, _qr
from .matching import weighted


@dataclass
class Network:
    grid: np.ndarray
    raw: np.ndarray
    selected: np.ndarray
    zero: np.ndarray
    curves: np.ndarray
    weights: np.ndarray
    scores: pd.DataFrame
    audit: list
    elapsed: dict
    replayed: list
    nodes: np.ndarray
    matching: str = "contrast"
    diagnostics: pd.DataFrame | None = None
    reductions: dict | None = None


def _group(counts, names, group, mode, audit, raw, selected, zeros, solver, info, compression, reductions):
    p = len(names)
    if isinstance(counts, pd.DataFrame):
        if not counts.columns.is_unique or len(counts.columns) != p or not counts.columns.isin(names).all():
            raise ValueError("The DataFrame columns must match the gene names.")
        if counts.columns.tolist() != names:
            counts = counts.loc[:, names]
        counts = counts.to_numpy()
    t, obs, grid, values = _fit.trajectory(counts, p)
    noise = None if solver == "raw" else _regularize.variance(t, obs)
    selected[:] = _fit.select_all(obs, gram=(compression != 'off' and solver == 'raw'))
    clock, rows, plot, rates, basis = _fit.basis_grid(t, grid, values)
    time = clock - clock[0]
    knot_rates = rates[plot]
    bank = None
    compact = compression == "qr" or (compression == "auto" and solver == "raw")
    if compact and len(t) > len(grid)+1 and selected.any():
        try:
            bank = _qr.Projector(t, grid, knot_rates)
        except (ArithmeticError, np.linalg.LinAlgError):
            pass
    repeats = []
    for j, gene in enumerate(names):
        src = np.flatnonzero(selected[j])
        model = None
        if len(src):
            joint = np.r_[j, src]
            direction = int(np.sign(values[-1, j]-values[0, j]))
            args = (time, rows, plot, obs[:, j], float(values[0, j]), direction,
                                rates, knot_rates, joint, basis[:, joint])
            if solver == "raw":
                model = _fit.Target(*args)
            else:
                model = _regularize.Regularized(*args, solver=solver, noise=noise[j])
                info.append((group, gene, len(src), noise[j], model.effective_dim, model.branch))
            if bank is None or getattr(model, "exact", None) is not None:
                effect, repeated = model.fit()
                path = "original"
            else:
                (effect, repeated), path = _qr.fit(model, bank, solver)
            reductions[group, gene] = path
            if repeated:
                repeats.append(gene)
            raw[j, src] = effect
        if mode != 'off':
            start = perf_counter()
            record = _kkt.check(model, raw[j], src, group, j, mode)
            zeros[j, record['zeros']] = True
            record['seconds'] = perf_counter()-start
            audit.append(record)
    return grid, repeats


def _align(t, raw, active):
    """Two-point Gauss quadrature on each interval of the common grid."""
    lo, hi = max(t[:, 0]), min(t[:, -1])
    if hi <= lo:
        raise ValueError('No shared EI interval.')
    knots = np.unique(np.r_[lo, t[(t > lo) & (t < hi)], hi])
    width = np.diff(knots)
    nodes = (knots[:-1, None] + width[:, None]*(.5 + np.array([-.5, .5])/np.sqrt(3))).ravel()
    weights = np.repeat(width/2, 2)/(hi-lo)
    curves = np.zeros((*raw.shape[:3], len(nodes)))
    for g, (z, values) in enumerate(zip(t, raw)):
        idx = np.nonzero(active[g])
        cols = values[idx]
        left = np.clip(z.searchsorted(nodes, side='right')-1, 0, len(z)-2)
        slope = np.diff(cols, axis=1)/np.diff(z)
        delta = nodes-z[left]
        j = max(0, min(z.searchsorted(lo, side='right')-1, len(z)-2))
        # Limit temporary interpolation arrays even on dense panels.
        step = max(1, 131072//len(nodes))
        for start in range(0, len(cols), step):
            rows = slice(start, start+step)
            initial = cols[rows, j]+slope[rows, j]*(lo-z[j])
            block = slope[rows, left]*delta
            block += cols[rows, left]
            block -= initial[:, None]
            curves[g, idx[0][rows], idx[1][rows]] = block
    return curves, weights, nodes


def attribute(curves, weights, names, matching='contrast'):
    """Compare two aligned networks, ordered as group × target × source × EI."""
    present = curves.any(axis=-1).any(axis=0)
    return pd.DataFrame(weighted(curves, weights, present, matching), index=names)


def run(xs, names, mode='quick', matching='contrast', *, solver='raw', compression='auto'):
    """Fit two cell-by-gene matrices. Auto compression accelerates raw fits.

    Use compression='off' for the original solver or 'qr' to try compression
    with any estimator. Mode 'full' requests KKT checks for every target.
    """
    if compression not in ("auto", "off", "qr"):
        raise ValueError("compression must be auto, off or qr")
    reductions = {}
    names = list(names)
    if len(names) < 2 or len(set(names)) != len(names):
        raise ValueError('Supply at least two distinct genes without duplicate names.')
    if mode not in ('off', 'quick', 'full'):
        raise ValueError(mode)
    if solver not in ("raw", "spectral", "balanced"):
        raise ValueError("solver must be raw, spectral or balanced")
    info = []
    first, second = xs
    start = perf_counter()
    audit = []
    p = len(names)
    raw = np.zeros((2, p, p, 30))
    selected = np.empty((2, p, p), bool)
    zero = np.zeros_like(selected)
    groups = [_group(x, names, i, mode, audit, raw[i], selected[i], zero[i], solver, info, compression, reductions)
              for i, x in enumerate((first, second))]
    grids, repeats = zip(*groups)
    grid = np.stack(grids)
    checked = sum(z['seconds'] for z in audit)
    built = perf_counter()
    active = selected & ~zero
    curves, weights, nodes = _align(grid, raw, active)
    scores = pd.DataFrame(weighted(curves, weights, active.any(axis=0), matching), index=names)
    columns = ["group", "target", "degree", "noise", "effective_dim", "solver"]
    diagnostics = pd.DataFrame(info, columns=columns) if solver != "raw" else None
    end = perf_counter()
    elapsed = dict(fit=built-start-checked, kkt=checked, attribution=end-built, total=end-start)
    return Network(grid, raw, selected, zero, curves, weights, scores, audit, elapsed,
                   list(repeats), nodes, matching, diagnostics, reductions)
