"""Small example: two groups, 80 cells each, four genes."""
import numpy as np
from threadpoolctl import threadpool_limits

from . import PARTS, analyze


def counts(seed):
    u = np.linspace(-1., 1., 80)
    log_mean = np.column_stack((1.9+u, 1.7+1.4*u, 1.5-.75*u, 1.15-.45*u))
    return np.random.default_rng(seed).poisson(np.exp(log_mean))


def main():
    genes = ['A', 'B', 'C', 'D']
    with threadpool_limits(limits=1):
        linked = analyze([counts(8), counts(58)], genes)
    out = linked.network
    print("Synthetic data: 80 + 80 cells, 4 genes")
    print("Candidate edges:", out.selected.sum(), "| KKT zeros:", out.zero.sum())
    parts = out.scores[list(PARTS)]
    print("Shares of each target's change (%):")
    print((100*parts.div(out.scores.total, axis=0)).round(2).to_string())
    print("Peaks across GLMY thresholds:")
    print(linked.betti.groupby('layer', sort=False)[['b0','b1','b2']].max().to_string())


if __name__ == '__main__':
    main()
