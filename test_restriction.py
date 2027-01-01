"""Check filtered spans after exact edge restriction against direct reconstruction."""
import random
import unittest

import pandas as pd

from idop_rewire import cooperate
from idop_rewire._routes import Graph, add, red
from idop_rewire._dependency import BoundaryIndex, Paths
from idop_rewire._recovery import boundaries


def contains(rows, other):
    space = {}
    pos = 0
    for t, x in other:
        while pos < len(rows) and rows[pos][0] <= t:
            add(space, rows[pos][1])
            pos += 1
        if red(space, x):
            return False
    return True


class RestrictionTests(unittest.TestCase):
    def test_restricted_spans(self):
        r = random.Random(20270101)
        for _ in range(50):
            graph = Graph({(str(i), str(j)): r.randint(1, 8)
                           for i in range(11) for j in range(11)
                           if i != j and r.random() < .38})
            end = len(graph.levels) - 1
            index = BoundaryIndex(graph, Paths(graph, end))
            for k in range(10):
                t = r.randint(2, end)
                pool = range(graph.start[t + 1])
                gone = r.sample(pool, min(1 + k % 2, len(pool)))
                a = index.restrict(gone, t)
                b = boundaries(graph, gone, t)
                self.assertEqual(len(a), len(b))
                self.assertTrue(contains(a, b) and contains(b, a))

    def test_ambiguous_identifiers(self):
        for a, b in [(1, "1"), ("A>B", "A")]:
            df = pd.DataFrame(dict(source=[a, b], target=["C","D"], weight=[1,2]))
            with self.assertRaises(ValueError):
                cooperate(df, "weight")

    def test_empty_columns(self):
        df = pd.DataFrame(columns=["source", "target", "weight"])
        result = cooperate(df, "weight")
        self.assertTrue(result.segments.formula.empty)
        self.assertTrue(result.teams.new_arrows.empty)
