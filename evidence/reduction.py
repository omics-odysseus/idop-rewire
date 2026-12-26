"""Summarize paired timings and compare both reduction paths on supplied matrices."""
from pathlib import Path
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from idop_rewire import PARTS, run, trace


def summary():
    results = Path(__file__).resolve().parents[1] / 'results'
    df = pd.read_csv(results / 'reduction_timing.csv')
    times = ['fit', 'pretrace', 'trace', 'wall']
    medians = df.groupby(['dataset', 'engine'])[times].median()
    totals = medians.groupby(level='engine').sum()
    print(medians.round(4))
    print(totals.round(4))
    print('Speedup:', (totals.loc['v040'] / totals.loc['v050']).round(3).to_dict())
    paired = df.pivot(index=['dataset', 'rep'], columns='engine', values='wall')
    print('Faster pairs:', int((paired.v050 < paired.v040).sum()), '/', len(paired))
    print('Peak process MiB:', df.groupby('engine').peak_mib.max().round(2).to_dict())


def compare(xs, genes, max_paths=120_000):
    """Compare uncompressed/Python and adaptive/native evaluation on one panel."""
    with threadpool_limits(limits=1):
        a = run(xs, genes, compression="off")
        b = run(xs, genes, compression="auto")
        ref = trace(a, backend="python", max_paths=max_paths)
        fixed = trace(a, backend="native", max_paths=max_paths)
        out = trace(b, backend="native", max_paths=max_paths)
    fixed_equal = (ref.betti.equals(fixed.betti) and ref.bars.equals(fixed.bars)
                   and ref.representatives == fixed.representatives)
    def signature(t):
        return [(r.layer, r.dimension, r.number, r.paths) for r in t.representatives]
    event_cols = ['layer', 'edges', 'b0', 'b1', 'b2']
    return dict(
        fixed_network_equal=fixed_equal,
        selected_equal=np.array_equal(a.selected, b.selected),
        kkt_zeros_equal=np.array_equal(a.zero, b.zero),
        curves_max=float(np.max(abs(a.curves-b.curves))),
        terms_max=float(np.max(abs(a.scores[list(PARTS)]-b.scores[list(PARTS)]).to_numpy())),
        events_equal=ref.betti[event_cols].equals(out.betti[event_cols]),
        ordered_chains_equal=signature(ref) == signature(out),
        thresholds_equal=ref.betti.equals(out.betti)
    )


if __name__ == "__main__":
    summary()
