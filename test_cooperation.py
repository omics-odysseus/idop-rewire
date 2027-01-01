"""Small exact tests for source logic, filtration changes and the public API."""
import random
import unittest

import pandas as pd

from idop_rewire import cooperate
from idop_rewire._logic import changes, render, solve, tree


def reachable(columns):
    values = {0}
    for v in columns:
        values |= {x ^ v for x in values}
    return values


class TinyWindow:
    # A+B works throughout. D completes A+C+D at layer 3; at layer 4
    # the last coordinate becomes free and A+C alone suffices.
    first, hi = 1, 6
    target = 0b111
    times = [4]
    cols = [(1, 0, 4), (1, 1, 3), (1, 2, 2), (3, 3, 1)]
    outs = [1, 2, 4, 8]

    def earliest(self, mask):
        for t in range(self.first, self.hi + 1):
            available = [v for start, g, v in self.cols
                         if start <= t and not mask & self.outs[g]]
            if t >= 4:
                available.append(1)
            if self.target in reachable(available):
                return t, 0
        return self.hi + 1, 0


class CooperationTests(unittest.TestCase):
    def test_all_teams_and_blockers(self):
        rng = random.Random(1729)
        for _ in range(32):
            n = rng.randint(3, 7)
            groups = {
                u: {p: rng.randrange(1 << (p - 1), 1 << p)
                    for p in rng.sample(range(1, 6), rng.randint(1, 3))}
                for u in range(n)
            }
            full = (1 << n) - 1
            spans = [reachable(v for u, cols in groups.items() if s & (1 << u)
                               for v in cols.values()) for s in range(full + 1)]
            q = rng.choice(sorted(spans[full] - {0}))
            cuts, teams, *_ = solve(q, groups)
            feasible = {s for s, span in enumerate(spans) if q in span}
            blocked = {full ^ s for s, span in enumerate(spans) if q not in span}

            def minimal(family):
                return [s for s in family if not any(x != s and x & s == x for x in family)]

            self.assertCountEqual(teams, minimal(feasible))
            self.assertCountEqual(cuts, minimal(blocked))

    def test_short_lived_alternative(self):
        phases = list(changes(TinyWindow()))
        self.assertEqual([(a, b, set(h), set(t)) for a, b, h, t in phases], [
            (1, 2, {1, 2}, {3}),
            (3, 3, {1, 6, 10}, {3, 13}),
            (4, 6, {1, 6}, {3, 5}),
        ])
        _, _, cuts, teams = phases[1]
        self.assertEqual(render(tree(cuts, teams), list("ABCD")), "A AND (B OR (C AND D))")

    def test_empty_and_acyclic_inputs(self):
        edges = pd.DataFrame({"source": ["A", "B"], "target": ["B", "C"],
                              "d_source": [0.25, -0.25]})
        for data in (edges.iloc[:0], edges):
            result = cooperate(data)
            for table in (result.conflicts, result.segments, result.teams):
                self.assertEqual(len(table), 0)
