"""Point queries compared with direct deletions in the original arc space."""
from itertools import combinations, permutations
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from idop_rewire import PointPlan, higher_joint, stability
from idop_rewire.points import _point_core, _nonedges
from test_higher import arms, oracle

BACKENDS = ("python", "native") if _point_core is not None else ("python",)


class PointTests(unittest.TestCase):
    def test_oracle_at_tied_and_unsorted_cuts(self):
        rng = np.random.default_rng(81219)
        v = range(6)
        groups = [g for k in (3,4) for g in combinations(v,k)]
        teams = groups * 4
        cuts = np.repeat([2,0,1,3],len(groups))
        base = {(0,1):1, (1,2):1, (2,0):1}
        for _ in range(7):
            w = {p:int(rng.integers(-3,4)) for p in permutations(v,2) if rng.random()<.43}
            expected = [oracle([p for p,a in w.items() if 0<abs(a)<=t],g)[:2]
                        for t,g in zip(cuts,teams)]
            for mode in BACKENDS:
                plan = PointPlan(v, teams, cuts, reference=base, backend=mode)
                for reuse in (False,True):
                    np.testing.assert_array_equal(plan.scores(w,reuse=reuse)[:,:2],expected)
            base = w

    def test_loss_without_joint_effect(self):
        for mode in BACKENDS:
            p = PointPlan(range(5),[(0,3,4)],[1], backend=mode)
            self.assertEqual(p.scores({(0,1):1,(1,2):-1,(2,0):1})[0,:2].tolist(),[0,1])
            self.assertEqual(p.scores({})[0,:2].tolist(),[0,0])

    def test_remote_change(self):
        w = {(0,j):1 for j in (2,3,4)}
        w.update({(j,1):1 for j in (2,3,4)})
        w.update({(0,5):1, (5,6):1, (6,1):1})
        for mode in BACKENDS:
            plan = PointPlan(range(9),[(2,3,4)],[1],reference=w,backend=mode)
            new = {k:a for k,a in w.items() if k!=(5,6)}
            self.assertEqual(plan.scores(new)[0].tolist(),[0,0,0])
            self.assertEqual(plan.scores(w)[0].tolist(),[1,1,2 if mode=="native" else 0])
            self.assertEqual(plan.scores({**w,(7,8):1})[0].tolist(),
                             [1,1,1 if mode=="native" else 0])
            self.assertEqual(plan.scores({**w,(0,1):1})[0,0],0)

    def test_recheck_and_fixed_seed(self):
        for genes in ("ABC","ABCD"):
            e = arms(genes)
            h = higher_joint(e,"weight",orders=(len(genes),))
            tables = []
            for mode in BACKENDS:
                s = stability(e,h,"weight",draws=3,noise=0,mixed=True,backend=mode)
                self.assertEqual(s.hits.tolist(),[3]*4)
                self.assertEqual(s.threshold.tolist(),[2.]*4)
                self.assertEqual(s.strict.tolist(),[False,True,False,True])
                tables.append(stability(e,h,"weight",draws=20,noise=.2,
                                        mixed=True,seed=(721037,3),backend=mode))
            pd.testing.assert_frame_equal(tables[0],tables[-1])
            other = stability(e,h,"weight",draws=20,noise=.2,seed=(721037,3))
            pd.testing.assert_frame_equal(tables[0].iloc[:2],other)

    def test_zero_noise_uses_the_reference(self):
        edges = arms("ABC")
        found = higher_joint(edges, "weight")
        for mode in BACKENDS:
            with patch("idop_rewire.points._draw") as draw:
                s = stability(edges, found, "weight", draws=99, noise=0,
                              mixed=True, backend=mode)
                draw.assert_not_called()
            self.assertEqual(s["mode"].tolist(), ["weight", "weight", "mix", "mix"])
            self.assertEqual(s.hits.tolist(), [99] * 4)
            self.assertEqual(s.frequency.tolist(), [1.] * 4)

    def test_sparse_and_dense_insertions(self):
        for n in (4,1200):
            e = np.asarray(list(permutations(range(4),2))[:10],dtype=np.int32)
            add = _nonedges(n,e,np.random.default_rng(21))
            pairs = set(map(tuple,add))
            self.assertEqual(len(pairs),min(10,n*(n-1)-10))
            self.assertFalse(pairs.intersection(map(tuple,e)))
            self.assertTrue(all(i!=j for i,j in pairs))

    def test_empty_and_invalid(self):
        g = arms("AB")
        h = higher_joint(g,"weight",orders=(),teams=[("A","B","x")])
        self.assertTrue(stability(g,h,"weight").empty)
        for mode in BACKENDS:
            self.assertEqual(PointPlan([],[],[],backend=mode).scores({}).shape,(0,3))
            p = PointPlan(range(3),[(0,1,2)],[1],backend=mode)
            with self.assertRaises(ValueError):
                p.arrays([[.7,1]],[1])
            with self.assertRaises(ValueError):
                p.arrays([[0,1],[0,1]],[1,-1])
            with self.assertRaises(ValueError):
                p.scores({(0,1):float("nan")})
            with self.assertRaises(ValueError):
                PointPlan(range(3),[(0,1,1)],[1],backend=mode)
