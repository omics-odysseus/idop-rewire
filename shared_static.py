"""Reuse first-order state integrals across targets in one idopNetworkAPP fit.

Adapted from static_idop.py and _monotone_solver.py at 4b75602e.
Copyright (c) 2026 Yu Wang. MIT license, see LICENSE.
"""
import numpy as np
import pandas as pd

from idopnetwork.network.static_idop import StaticIDOPRegressor
from idopnetwork.network._monotone_solver import (
    _matrix, _supports, integrated_basis, solve_target,
)
from pipeline import Panel, compare, _count_tables


def _shared_grid(curves, obs):
    knots = curves.index.to_numpy()
    if len(knots) < 2 or np.any(np.diff(knots) <= 0):
        raise ValueError("Power sample times must be strictly increasing")
    measured = obs.index.to_numpy()
    if (measured.min() < knots[0] - 4 * abs(np.spacing(knots[0]))
            or measured.max() > knots[-1] + 4 * abs(np.spacing(knots[-1]))):
        raise ValueError("Observation times outside the sampled power curve")
    measured = np.clip(measured, knots[0], knots[-1])
    if len(np.unique(measured)) < 2:
        raise ValueError("Need at least two distinct observation times")

    # Repeated observations share a coordinate but retain their own loss terms.
    time = np.union1d(knots, measured)
    states = np.column_stack([np.interp(time, knots, c) for c in curves.to_numpy().T])
    lo, hi = curves.min().to_numpy(), curves.max().to_numpy()
    basis = integrated_basis(
        time, states, 1, "S", state_min=lo, state_max=hi,
        time_min=float(time[0]), time_max=float(time[-1]), monotone_effects=True,
    )
    rates = (states - lo) / np.where(hi > lo, hi - lo, 1)
    return time, np.searchsorted(time, measured), np.searchsorted(time, knots), basis, rates


def _check_effects(initial, own, cross, y):
    tol = 1e-7 * max(1., np.ptp(y))
    for trace in [own, *cross.T, cross.sum(axis=1)]:
        delta = np.diff(trace)
        if (not np.isfinite(trace).all()
                or min(max(0., -delta.min()), max(0., delta.max())) > tol):
            raise ArithmeticError("Decomposition failed monotonicity check")
    if (np.min(initial + own) < -tol
            or np.abs(np.column_stack((own, cross))).max() > 2 * np.ptp(y) + tol):
        raise ArithmeticError("Decomposition violated level or amplitude bounds")


class SharedStatic(StaticIDOPRegressor):
    """Use a common first-order basis; delegate higher orders and pruning upstream."""

    def _solve_for_order(self, curve_sample_df, quasi_dynamic_df, support_map, order,
                         *, self_order=None, cross_order=None):
        degrees = (order, self_order, cross_order)
        if (any(d is not None and (isinstance(d, bool) or not isinstance(d, (int, np.integer))
                                    or d != 1) for d in degrees)
                or self.abs_floor != 0 or self.span_fraction != 0):
            return super()._solve_for_order(
                curve_sample_df, quasi_dynamic_df, support_map, order,
                self_order=self_order, cross_order=cross_order,
            )
        obs = _matrix(quasi_dynamic_df, "observations")
        curves = _matrix(curve_sample_df, "power_samples")
        names = curves.columns
        if set(obs.columns) != set(names) or not np.isfinite(self.ridge) or self.ridge < 0:
            raise ValueError("Invalid node names or ridge")
        support = _supports(support_map, names)
        time, rows, plot_rows, basis, rates = _shared_grid(curves, obs)
        index = curve_sample_df.index
        pred, intercepts, info, effects = {}, {}, {}, []
        rss, df = 0., 0
        lookup = {name: i for i, name in enumerate(names)}
        for target in obs.columns:
            retained = support[target]
            j = lookup[target]
            idx = [j] + [lookup[s] for s in retained]
            y = obs[target].to_numpy()
            initial = float(curves.iloc[0, j])
            if initial < 0:
                raise ValueError("Negative initial value incompatible with nonnegative self level")
            direction = int(np.sign(curves.iloc[-1, j] - initial))
            local = np.ascontiguousarray(basis[:, idx, :])
            w, _, _ = solve_target(
                time, y, initial, local[:, 0, :], local[:, 1:, :],
                ridge=self.ridge, observed_rows=rows,
                shape_rates=np.ascontiguousarray(rates[:, idx]), self_direction=direction,
            )
            own = (time - time[0]) * w[0] + local[:, 0, 0] * w[1]
            cross = local[:, 1:, 0] * w[2:]
            prediction = initial + own + cross.sum(axis=1)
            _check_effects(initial, own, cross, y)

            pred[target] = prediction[plot_rows]
            intercepts[target] = initial
            values = np.zeros((len(index), len(names)), order="F")
            values[:, j] = (initial + own[plot_rows]) - initial
            values[:, idx[1:]] = cross[plot_rows]
            effects.append(pd.DataFrame(values, index=index, columns=names, copy=False))
            rmse = float(np.sqrt(np.mean((prediction[rows] - y) ** 2)))
            info[target] = dict(
                target=target, self_order=1, cross_order=1, ridge=self.ridge, initial=initial,
                cutoff=0., retained=retained, pruned=[], n_observations=len(obs), rmse=rmse,
            )
            rss += rmse ** 2 * len(obs)
            df += 2 + len(retained)

        total = obs.size
        floor = 1e-12 * len(obs) * len(names)
        bic = total * float(np.log(max(rss, floor) / total)) + df * float(np.log(max(len(obs), 2)))
        return dict(order=1, predicted=pd.DataFrame(pred, index=index), effects=effects,
                    intercepts=intercepts, infos=info, rss=rss, df=df, bic=bic, mse=rss / total)


def static_panel(model, grid):
    """Read fitted effects from either static estimator, in source -> target order."""
    names = grid.columns.map(str)
    if list(names) != model._feature_names_:
        raise ValueError("Use the fitted grid's node order.")
    traces = {}
    for target, frame in zip(names, model.effect(grid), strict=True):
        for source in frame.columns[np.any(frame.to_numpy() != 0, axis=0)]:
            if source != target:
                traces[source, target] = frame[source].to_numpy()
    return Panel.from_curves(names, grid.index, traces, order=model.selected_order_)


def _fit(grid, observations, params, **options):
    model = SharedStatic(**options).fit(grid, observations, power_function_params=params)
    return static_panel(model, grid)


def fit_static(counts, genes, *, trim_percent=0, points=30, **options):
    """Fit the monotone model to all retained observations, including tied EI rows."""
    tables = _count_tables(counts, pd.Index(genes), trim_percent, points)
    return _fit(tables["curve_sample"], tables["quasi_dynamic"], tables["curve_params"], **options)


def compare_static(reference, case, **options):
    """Each input is a (sampled curves, observations, power parameters) tuple."""
    return compare(_fit(*reference, **options), _fit(*case, **options))
