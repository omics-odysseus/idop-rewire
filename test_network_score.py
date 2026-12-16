"""Run with python -m unittest test_network_score.py."""
import unittest

import numpy as np
import pandas as pd
from numpy.testing import assert_allclose

from network_score import score_networks


def pairs(*rows):
    return pd.DataFrame(rows, columns=["source", "target", "ref", "case"])


class NetworkScoreTests(unittest.TestCase):
    def test_fixed_degrees_and_strengths(self):
        for step in (.005, 2.):
            edges = pairs(("A","C",3,3-step), ("A","D",1,1+step),
                          ("B","C",1,1+step), ("B","D",3,3-step), ("E","F",2,2))
            s = score_networks(edges, list("ABCDEFG"))
            self.assertAlmostEqual(s.D, step / 5)
            self.assertEqual((s.T_ref, s.T_case), (10., 10.))
            assert_allclose(s.genes.loc[list("ABCDEFG"), "total"], [25,25,25,25,0,0,0])
            self.assertTrue(s.genes.loc[["E","F","G"], "rank"].isna().all())
            for table in (s.genes, s.edges):
                self.assertAlmostEqual(table.D_part.sum(), s.D)
            assert_allclose(s.edges.delta_share, s.edges.delta / 10)

    def test_scale_and_self_loops(self):
        edges = pairs(("A","B",1,10), ("B","A",-2,-20), ("A","A",200,-300))
        s = score_networks(edges, ["A","B"])
        self.assertEqual((s.D, s.T_ref, s.T_case), (0.,3.,30.))
        self.assertEqual(len(s.edges), 2)
        self.assertTrue(s.genes["rank"].isna().all())
        self.assertEqual(s.genes.total.sum(), 0.)

    def test_sign_flip(self):
        edges = pairs(("A","B",3,-3), ("B","C",7,7))
        s = score_networks(edges, ["A","B","C"])
        self.assertAlmostEqual(s.D, .3)
        self.assertEqual(s.genes.at["A","out"], 100.)
        self.assertEqual(s.genes.at["B","in"], 100.)

    def test_reverse_edges_are_distinct(self):
        s = score_networks(pairs(("A","B",1,0), ("B","A",0,1)), ["A","B"])
        self.assertEqual(s.D, 1.)
        assert_allclose(s.genes.total, 50.)

    def test_invalid_inputs(self):
        e = pairs(("A","B",1,2), ("A","C",2,1))
        for bad, labels, message in [
            (pd.concat([e,e]), "ABC", "Duplicate"),
            (e.assign(ref=[np.nan,1]), "ABC", "finite"),
            (e.assign(case=[1,np.inf]), "ABC", "finite"),
            (e, "AB", "source and target"),
            (e, "ABBC", "unique"),
            (e.assign(ref=0.), "ABC", "ref: D is undefined"),
            (e.assign(case=0.), "ABC", "case: D is undefined"),
            (pairs(("A","A",1,1)), "ABC", "D is undefined")
        ]:
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                score_networks(bad, list(labels))


if __name__ == "__main__":
    unittest.main()
