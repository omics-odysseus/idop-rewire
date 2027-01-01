"""Self-contained examples for expression analysis and higher-order SSCR."""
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


def sscr_demo():
    import pandas as pd
    from . import higher_joint, joint

    arms = [(u, v, 1.) for g in "ABC" for u, v in (("x", g), (g, "y"))]
    edges = pd.DataFrame(arms + [("y", "x", 2.)], columns=["source", "target", "weight"])
    pairs = joint(edges, "weight")
    triples = higher_joint(edges, "weight", orders=(3,)).intervals
    print("Three parallel routes x -> {A, B, C} -> y; y -> x closes the cycle at 2.")
    print("Pairs with positive joint loss:", len(pairs[["gene_i", "gene_j"]].drop_duplicates()))
    print(triples[["genes", "start", "q", "loss"]].to_string(index=False))


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sscr", action="store_true", help="Run the three-route deletion example.")
    if parser.parse_args().sscr:
        sscr_demo()
    else:
        main()
