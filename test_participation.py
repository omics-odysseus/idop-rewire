"""Counting and weighting of minimal source teams."""
from types import SimpleNamespace
import unittest

import pandas as pd

from idop_rewire.cooperation import cooperate
from idop_rewire.participation import _membership, participation


class TeamTests(unittest.TestCase):
    def test_nonuniform_team_size(self):
        # (A or B) and (A or C) and D gives AD or BCD.
        count, visits = _membership([['A', 'B'], ['A', 'C'], ['D']])
        self.assertEqual(count, 2)
        self.assertEqual(visits, dict(A=1, B=1, C=1, D=2))

    def test_no_conflict(self):
        edges = pd.DataFrame([('A', 'B', 1.)], columns=['source', 'target', 'd_source'])
        result = participation(edges, cooperate(edges))
        self.assertTrue(result.genes.P.isna().all())
        self.assertTrue(result.genes.out.isna().all())
        self.assertTrue(result.case_scores.empty)

    def test_interval_weights(self):
        # AB at layer 4; AB or AC at layers 5 and 6.
        edges = pd.DataFrame([('X', 'Y'), ('A', 'T'), ('B', 'T'), ('Y', 'Z'),
                              ('C', 'T'), ('Z', 'T')], columns=['source', 'target'])
        edges['weight'] = range(1, 7)
        context = dict(case=1, i='X', j='Y', avoid='Z', birth=1, e='X>Y', f='Y>Z',
                       first=4, last=6, layers=3, total=1, formula='A AND B')
        result = SimpleNamespace(
            contexts=pd.DataFrame([context]),
            lifetimes=pd.DataFrame([(1, 'team', 'A+B', 4, 6), (1, 'team', 'A+C', 5, 6),
                                    (1, 'clause', 'A', 4, 6), (1, 'clause', 'B', 4, 4),
                                    (1, 'clause', 'B|C', 5, 6)],
                                   columns=['case', 'role', 'members', 'start', 'end']),
            segments=pd.DataFrame([(1, 4, 1), (1, 5, 2)], columns=['case', 'start', 'layers']))
        scores = participation(edges, result, 'weight').genes.set_index('gene')
        self.assertAlmostEqual(scores.loc['B', 'P'], 2/3)
        self.assertAlmostEqual(scores.loc['B', 'DP'], 1/3)
        self.assertAlmostEqual(scores.loc['B', 'mandatory'], 1/3)
        self.assertAlmostEqual(scores.loc['C', 'presence'], 2/3)
        self.assertAlmostEqual(scores.DP.sum(), 1.)
        self.assertEqual(scores.loc['A', 'full_required'], 1)
