"""Numerical examples for the optional qdODE–GLMY pipeline."""
import unittest

import numpy as np
import pandas as pd
from scipy.sparse import csc_matrix

from pipeline import Panel, analyze, compare, ei_profile, at_positions, profile_table


def panel(genes, pairs, effects, start=1.):
    axis = start + np.arange(len(effects))
    v = np.asarray(effects, dtype=float)
    return Panel(pd.Index(list(genes)), axis, 1, np.array(pairs), v, v.mean(axis=0))


class PipelineTests(unittest.TestCase):
    def test_tie_mean_is_row_order_invariant(self):
        from pipeline import fit_tie_mean

        rng = np.random.default_rng(34)
        genes = list("ABCDEFGH")
        a = rng.poisson(.6, size=(512, len(genes)))
        b = csc_matrix(a[rng.permutation(len(a))])
        left, right = fit_tie_mean(a, genes), fit_tie_mean(b, genes)
        np.testing.assert_array_equal(left.effects, right.effects)
        self.assertEqual(compare(left, right).score.D, 0.)

    def test_mean_at_tied_endpoint(self):
        from pipeline import _tie_grid

        # The two high-EI cells exchange A and B. Neither should dominate.
        x = np.array([[0, 0], [4, 0], [0, 4]])
        grid, y, params = _tie_grid(x, pd.Index(["A", "B"]), 3)
        self.assertTrue((params.n_positive == 3).all())
        np.testing.assert_allclose(y.iloc[-1], (np.log10(6.) + np.log10(2.)) / 2)

    def test_shared_interval(self):
        # A->B and A->C in reference, only A->C in case.
        a = panel("ABC", [1, 2], [[0, 0], [1, 3], [5, 7]])
        b = panel("ABC", [2], [[0], [2], [5]], start=2.)
        x = compare(a, b)
        self.assertEqual(x.score.D, .5)
        np.testing.assert_equal(x.axis, [2, 2.5, 3])
        np.testing.assert_equal(x.curve("A", "B").case.to_numpy(), [0, 0, 0])
        np.testing.assert_equal(x.curve("A", "C").ref.to_numpy(), [0, 2, 4])
        np.testing.assert_equal(x.curve("A", "C").case.to_numpy(), [0, 1, 2])
        with self.assertRaises(ValueError):
            compare(a, panel("ABC", [2], [[0], [1], [2]], start=3.))

    def test_scale_only(self):
        a = panel("ABC", [1, 3], [[0, 0], [1, -2]])
        b = panel("ABC", [1, 3], [[0, 0], [5, -10]])
        x = compare(a, b)
        self.assertEqual(x.score.D, 0.)
        self.assertEqual(x.bars.dimension.tolist(), [0, 0, 0])
        self.assertTrue(np.isinf(x.bars.death).all())

    def test_zero_mean_does_not_erase_a_curve(self):
        a = panel("ABC", [1, 2], [[0, 0], [1, 1], [-1, 2]])
        b = panel("ABC", [1], [[0], [1], [2]])
        x = compare(a, b)
        self.assertEqual(x.score.D, 1.)
        np.testing.assert_equal(x.curve("A", "B").ref.to_numpy(), [0, 1, -1])

    def test_tied_sign_flips_and_h2_steps(self):
        # {A,B} -> {C,D} -> {E,F}; G is isolated.
        steps = [(i, j) for i in range(4) for j in range(6) if j//2 == i//2+1]
        ids = [7*i+j for i, j in steps]
        v = np.array([[0]*8, [2]*8])
        a, b = (panel("ABCDEFG", ids, s*v) for s in (1, -1))
        x = compare(a, b)
        self.assertEqual(x.score.D, 1.)
        self.assertEqual(x.bars.query("dimension == 2").birth.tolist(), [.125])
        self.assertEqual(np.isinf(x.bars.query("dimension == 0").death).sum(), 2)
        r = next(r for r in x.representatives if r.dimension == 2)
        e = x.edges_for(r)
        self.assertEqual(set(zip(e.source, e.target)), {(a.genes[i], a.genes[j]) for i,j in steps})
        clipped = compare(a, b, min_part=.125)
        self.assertEqual(clipped.score.D, 1.)
        self.assertEqual(clipped.bars.dimension.tolist(), [0]*7)

    def test_counts_with_tied_ei(self):
        rng = np.random.default_rng(34)
        genes = list("ABCDEFGH")
        x = rng.poisson(.6, size=(512, len(genes)))
        same = pd.DataFrame(x, columns=genes).loc[:, genes[::-1]]
        out = analyze(csc_matrix(x), same, genes)
        self.assertEqual(out.score.D, 0.)
        self.assertEqual(len(out.bars), len(genes))


class PositionTests(unittest.TestCase):
    def setUp(self):
        # The two routes A->B->C and A->D->E->C close before the D->C shortcut.
        self.names = list("ABCDE")
        self.pairs = ["AB", "BC", "AD", "DE", "EC", "DC"]
        self.a, self.b = [Panel.from_curves(
            self.names, [0, 1, 2],
            {tuple(pair): [0, sign * i, 2 * i] for i, pair in enumerate(self.pairs, 1)},
        ) for sign in (1, -1)]

    def test_equal_means_can_hide_a_position(self):
        out = compare(self.a, self.b)
        self.assertEqual(out.score.D, 0.)
        p = ei_profile(out)
        np.testing.assert_allclose(p.D, [np.nan, 1, 0])
        self.assertEqual(p.T_ref.tolist(), [0, 21, 42])
        first, second, last = list(at_positions(out))
        self.assertIsNone(first[2])
        self.assertEqual(last[2].score.D, 0.)
        mid = second[2]
        self.assertAlmostEqual(mid.score.edges.D_part.sum(), mid.score.D)
        rep = next(r for r in mid.representatives if r.dimension == 1)
        edges = mid.edges_for(rep)
        self.assertEqual(set(edges.source + edges.target), set(self.pairs[:-1]))
        np.testing.assert_array_equal(mid.curve("B", "C").case, [0, -2, 4])
        row = profile_table(out).query("grid_index == 1").iloc[0]
        self.assertEqual((row.intervals_H1, row.final_beta1), (1, 0))
        self.assertEqual((row.birth_entries, row.death_entries), ("E->C", "D->C"))

    def test_filters_apply_to_each_slice(self):
        out = compare(self.a, self.b, min_part=.25, representatives=False, max_dim=1)
        table = profile_table(out)
        self.assertNotIn("intervals_H2", table)
        self.assertNotIn("representative", table)
        self.assertEqual(table.loc[1, "n_edges"], 1)
        self.assertAlmostEqual(table.loc[1, "D"], 1.)

    def test_cancelled_edge_is_still_scored(self):
        a = panel("ABC", [1, 2], [[0, 0], [1, 1], [-1, 2]])
        b = panel("ABC", [2], [[0], [0], [3]])
        out = compare(a, b)
        self.assertEqual(out.score.D, 0.)
        values = ei_profile(out)
        np.testing.assert_allclose(values.D, [np.nan, np.nan, 1/3])
        self.assertEqual(values.T_ref.tolist(), [0, 2, 3])
        points = list(at_positions(out))
        self.assertIsNone(points[1][2])
        self.assertAlmostEqual(points[2][2].score.D, 1/3)

    def test_axis_and_curve_length(self):
        with self.assertRaises(ValueError):
            Panel.from_curves(["A", "B"], [1, 1], {("A", "B"): [0, 1]})
        with self.assertRaises(ValueError):
            Panel.from_curves(["A", "B"], [1, 2], {("A", "B"): [0]})


class StaticTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from sparse_counts import fit_counts

        rng = np.random.default_rng(34)
        cls.names = list("ABCDEFGH")
        cls.x, cls.y = rng.poisson(.6, size=(2, 512, 8))
        cls.frames = []
        for data in (cls.x, cls.y):
            raw = fit_counts(data, cls.names, block=16, trim_percent=0)
            cls.frames.append((raw["curve_sample"], raw["quasi_dynamic"], raw["curve_params"]))

    def test_same_solution_one_integration(self):
        from unittest.mock import patch
        from shared_static import SharedStatic, StaticIDOPRegressor, integrated_basis

        grid, obs, _ = self.frames[0]
        self.assertTrue(obs.index.has_duplicates)
        original = StaticIDOPRegressor(lasso_alpha=.05).fit(grid, obs)
        with patch("shared_static.integrated_basis", wraps=integrated_basis) as integral:
            shared = SharedStatic(lasso_alpha=.05).fit(grid, obs)
        self.assertEqual(integral.call_count, 1)
        self.assertEqual(shared._support_names_, original._support_names_)
        self.assertEqual(shared.bic_, original.bic_)
        self.assertTrue(shared.predict(grid).equals(original.predict(grid)))
        self.assertTrue(shared.adjacency_matrix(grid).equals(original.adjacency_matrix(grid)))
        for a, b in zip(shared.effect(grid), original.effect(grid), strict=True):
            self.assertTrue(a.equals(b))

    def test_pruning_uses_upstream_solver(self):
        from shared_static import SharedStatic, StaticIDOPRegressor

        grid, obs, _ = self.frames[0]
        models = [cls(lasso_alpha=.05, abs_floor=.0001).fit(grid, obs)
                  for cls in (StaticIDOPRegressor, SharedStatic)]
        a, b = [model.adjacency_matrix(grid) for model in models]
        self.assertTrue(a.equals(b))

    def test_dense_sparse_and_prefit(self):
        from shared_static import fit_static, compare_static

        ref = fit_static(csc_matrix(self.x), self.names, lasso_alpha=.05)
        case = pd.DataFrame(self.y, columns=self.names).loc[:, self.names[::-1]]
        out = compare(ref, fit_static(case, self.names, lasso_alpha=.05))
        direct = compare_static(*self.frames, lasso_alpha=.05)
        self.assertTrue(out.score.edges.equals(direct.score.edges))
        self.assertTrue(out.bars.equals(direct.bars))
        self.assertTrue(ei_profile(out).equals(ei_profile(direct)))
        table = profile_table(out)
        np.testing.assert_allclose(table.groupby("grid_index").D.first(), ei_profile(out).D)


if __name__ == "__main__":
    unittest.main()
