"""Independent checks in raw directed edge coordinates."""
from functools import lru_cache
from itertools import combinations, permutations
from pathlib import Path
from random import Random
import unittest

import pandas as pd

from idop_rewire import conditional_joint, follow, higher_joint, study
from idop_rewire.__main__ import counts
from idop_rewire.higher import _higher
from test_sscr import boundaries, closed, span

ENGINES = ('python', 'native') if _higher is not None else ('python',)


def table(rows):
    return pd.DataFrame(rows, columns=['source', 'target', 'weight'])


def arms(genes):
    return table([edge for g in genes for edge in [('x', g, 1), (g, 'z', -1)]]
                 + [('z', 'x', 2)])


def intersect(left, right):
    # Track the left coordinates of dependencies in the concatenated bases.
    pivots = {x.bit_length(): (x, 0) for x in right}
    for column in left:
        x = tag = column
        while x:
            i = x.bit_length()
            if i not in pivots:
                pivots[i] = x, tag
                break
            a, b = pivots[i]
            x ^= a
            tag ^= b
        else:
            if tag:
                yield tag


def oracle(edges, group):
    boundary = span(boundaries(edges))

    @lru_cache(None)
    def lift(omit):
        return span((*boundary, *closed(edges, omit)))

    def score(pair, given):
        a, b = pair
        x = lift(given + (a,))
        y = lift(given + (b,))
        return len(x) + len(y) - len(span(x + y)) - len(lift(given + pair))

    faces = [lift(f) for f in combinations(group, len(group)-1)]
    joint = faces[0]
    for f in faces[1:]:
        joint = span(intersect(joint, f))
    cond = {}
    for pair in combinations(group, 2):
        rest = tuple(x for x in group if x not in pair)
        cond[pair] = score(pair, ()), score(pair, rest)
    return len(joint)-len(lift(group)), len(lift(()))-len(lift(group)), cond


class HigherTests(unittest.TestCase):
    def test_strict_and_ties(self):
        for genes in ('ABC', 'ABCD'):
            for backend in ENGINES:
                s = higher_joint(arms(genes), 'weight', orders=(len(genes),), backend=backend)
                self.assertEqual(s.teams, (tuple(genes),))
                self.assertEqual(s.levels, (1., 2.))
                self.assertEqual(s.intervals[['first','last','q','loss']].values.tolist(),
                                 [[2,2,1,1]])
                self.assertEqual(s.intervals.stop.iloc[0], float('inf'))
                self.assertEqual(len(s.conditions), 3 if len(genes)==3 else 6)
                self.assertTrue((s.conditions.delta == 1).all())

    def test_target_outside_screen(self):
        for backend in ENGINES:
            g = arms('AB')
            s = higher_joint(g, 'weight', orders=(), teams=[('A','B','x')], backend=backend)
            self.assertTrue(s.intervals.empty)
            c = conditional_joint(g, ('B','A'), 'x', 'weight', backend=backend)
            self.assertEqual(c[['q_base','q_given','delta','q_team']].values.tolist(),
                             [[1,0,-1,0]])

    def test_archived_pair(self):
        df = pd.read_csv(Path(__file__).parent/'results'/'edges.csv', float_precision='round_trip')
        g = df[df.GSE=='GSE103322']
        for backend in ENGINES:
            for x, q in [('ITGB4',1),('TGFBI',0)]:
                a = conditional_joint(g, ('CD44','DSG3'), x, backend=backend)
                r = a.loc[(a['first']<=43)&(a['last']>=43)].iloc[0]
                self.assertEqual((r.q_base,r.q_given,r.q_team), (1,q,0))

    def test_direct_with_unseen_zeroes(self):
        rng = Random(172577)
        for trial in range(8):
            v = range(5 + trial%2)
            rows = [(a,b,rng.choice((1,-1,2,3))) for a,b in permutations(v,2)
                    if rng.random() < 0.36 or (a+1)%len(v)==b]
            rng.shuffle(rows)
            df = table(rows)
            groups = [s for k in (3,4) for s in combinations(v,k)]
            expected = {}
            contrasts = {}
            for t, w in enumerate(sorted({abs(row[2]) for row in rows}),1):
                edges = [(i,j) for i,j,z in rows if abs(z)<=w]
                for g in groups:
                    q, loss, c = oracle(edges,g)
                    if q:
                        expected[g,t] = q,loss
                    for (i,j), values in c.items():
                        if any(values):
                            contrasts[g,t,i,j] = (*values,q)
            for engine in ENGINES:
                h = higher_joint(df, 'weight', teams=groups, orders=(), backend=engine)
                got = {(r.genes,t):(r.q,r.loss) for r in h.intervals.itertuples()
                       for t in range(r.first,r.last+1)}
                found = {(tuple(sorted((*r.given,r.gene_i,r.gene_j))),t,r.gene_i,r.gene_j):
                         (r.q_base,r.q_given,r.q_team) for r in h.conditions.itertuples()
                         for t in range(r.first,r.last+1)}
                self.assertEqual(got,expected)
                self.assertEqual(found,contrasts)
                scan = higher_joint(df,'weight',orders=(3,4),backend=engine)
                self.assertEqual(set(scan.teams), {g for g,t in expected})

    def test_expression_and_edges(self):
        s = study([counts(8), counts(58)], list('ABCD'), orders=(3,4))
        self.assertIsNone(follow(s.trace).higher)
        table = higher_joint(s.trace.edges,orders=(3,4))
        pd.testing.assert_frame_equal(s.higher.intervals,table.intervals)
        pd.testing.assert_frame_equal(s.higher.conditions,table.conditions)

    def test_domain(self):
        self.assertTrue(higher_joint(arms('ABC').iloc[:0],'weight').conditions.empty)
        for g in [('A','A','B'),('A', 'B', 'missing')]:
            with self.assertRaises(ValueError):
                higher_joint(arms('ABC'),'weight',teams=[g])
        with self.assertRaises(ValueError):
            higher_joint(arms('ABC'),'weight',orders=(5,))
