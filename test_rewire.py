"""Synthetic tests; no files or network access."""
import unittest

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from threadpoolctl import threadpool_limits

from idop_rewire import PARTS, Network, analyze, attribute, batch, run, split, trace
from idop_rewire.__main__ import counts


class TestRewiring(unittest.TestCase):
    def test_two_endpoints(self):
        with threadpool_limits(limits=1):
            groups = [counts(8), counts(58)]
            genes = list('ABCD')
            fast = run(groups, genes)
            full = run(groups, genes, mode='full')
            plain = run(groups, genes, mode='off')
        np.testing.assert_array_equal(fast.zero, full.zero)
        np.testing.assert_array_equal(fast.raw, plain.raw)
        np.testing.assert_array_equal(fast.curves, full.curves)
        pd.testing.assert_frame_equal(fast.scores, full.scores)
        self.assertTrue(fast.zero[0, 1, 0])  # A -> B at the right endpoint.
        self.assertEqual({d['trigger'] for d in fast.audit if d['zeros']}, {'start', 'end'})
        self.assertEqual(fast.scores.loc['B', list(PARTS)].idxmax(), 'source')

    def test_end_only(self):
        u = np.linspace(-1., 1., 80)
        mean = np.exp(np.column_stack((1.9+u, 1.7+1.4*u, 1.5-u)))
        xs = [np.random.default_rng(s).poisson(mean) for s in (0, 50)]
        with threadpool_limits(limits=1):
            quick = run(xs, list('ABC'))
            full = run(xs, list('ABC'), mode='full')
        self.assertEqual(quick.zero.sum(), 3)
        np.testing.assert_array_equal(quick.zero, full.zero)

    def test_input_alignment(self):
        names = list('ABCD')
        x, y = counts(8), counts(58)
        with threadpool_limits(limits=1):
            dense = run([x, y], names)
            mixed = run([csr_matrix(x), pd.DataFrame(y, columns=names)[names[::-1]]], names)
        np.testing.assert_array_equal(dense.selected, mixed.selected)
        np.testing.assert_allclose(dense.raw, mixed.raw, atol=1e-12)
        pd.testing.assert_frame_equal(dense.scores, mixed.scores)

    def test_weak_source(self):
        x, y = [[1e-6], [1.]], [[1.], [0.]]
        soft = split(x, y)
        self.assertGreater(soft['source'] / soft['total'], .99999)
        self.assertEqual(split(x, y, 'locked')['source'], 0.)
        self.assertAlmostEqual(split([[3.], [1.]], [[1.], [3.]])['balance'], 8.)

    def test_decomposition(self):
        rng = np.random.default_rng(818)
        x, y = rng.normal(size=(2, 60, 5, 7))
        x[:, 0] = 0
        y[:, 1] = 0
        x[0] = y[0] = 0
        x[1] = 0
        y[2] = x[2]
        y[3] = -x[3]
        ab, ba = batch(x, y), batch(y, x)
        for part in PARTS:
            self.assertGreaterEqual(ab[part].min(), 0.)
            np.testing.assert_allclose(ab[part], ba[part], atol=1e-12)
        np.testing.assert_allclose(sum(ab[k] for k in PARTS), ab['total'], atol=1e-12)
        self.assertAlmostEqual(ab['strength'][1], ab['total'][1])
        self.assertAlmostEqual(ab['polarity'][3], ab['total'][3])

    def test_public_optimizer(self):
        from unittest.mock import patch
        from idop_rewire import _optim

        data = [counts(8), counts(58)]
        with threadpool_limits(limits=1):
            ref = run(data, list("ABCD"))
            with patch.object(_optim, "_slsqp", None):
                public = run(data, list("ABCD"))
        np.testing.assert_array_equal(public.zero, ref.zero)
        np.testing.assert_array_equal(public.raw, ref.raw)
        pd.testing.assert_frame_equal(public.scores, ref.scores, check_exact=True)

    def test_exact_products(self):
        from idop_rewire._kkt import _gram, _lift
        rng = np.random.default_rng(1405)
        for n in (30, 512, 4097):
            data = rng.normal(size=(n, 7))
            data[::2, 1] = 0.
            data[0, 2] = -3.e-16
            integer, shift = _lift(data, 27)
            actual, scale = _gram(data, 27)
            self.assertEqual(scale, shift)
            np.testing.assert_array_equal(actual, integer.T @ integer)

    def test_exact_face(self):
        from idop_rewire._kkt import _solve_face
        H = np.array([[2, 1], [1, 3]], object)
        c = np.array([-1, 2], object)
        B = np.array([[1, 0], [1, 0]], object)
        h = np.array([0, 0], object)
        x, dual, den = _solve_face(H, c, B, h, [0])
        self.assertEqual(x[0], 0)
        self.assertEqual(3*x[1], 2*den)
        self.assertEqual(3*dual[0], 5*den)
        self.assertIsNone(_solve_face(H, c, B, h, [0, 1]))

    def test_packed_matching(self):
        from idop_rewire.matching import weighted
        rng = np.random.default_rng(281)
        for density in (0., .03, .9):
            active = rng.random((2, 45, 45)) < density
            curves = np.zeros((2, 45, 45, 32))
            curves[active] = rng.normal(size=(active.sum(), 32))
            weights = rng.uniform(size=32)
            expected = batch(*(curves*np.sqrt(weights)))
            out = weighted(curves, weights, active.any(axis=0), 'contrast')
            for key in expected:
                np.testing.assert_array_equal(expected[key], out[key])


class TestTrace(unittest.TestCase):
    @staticmethod
    def example(n, edges):
        names = list('ABCDEFGH'[:n])
        curves = np.zeros((2, n, n, 1))
        for a,b,v in edges:
            curves[1,b,a,0] = v
        weights = np.ones(1)
        scores = attribute(curves, weights, names)
        return Network(None, None, None, None, curves, weights, scores, [], {}, [], np.zeros(1))

    def test_cycle_shortcut_and_tie(self):
        cycle = [(i,(i+1)%3,1.) for i in range(3)]
        result = trace(self.example(5,cycle + [(0,2,2.)]), layers="total")
        rep = next(r for r in result.representatives if r.dimension == 1)
        self.assertEqual((rep.birth, rep.death), (1.,4.))
        self.assertEqual(set(rep.steps()), {('ABCDE'[a],'ABCDE'[b]) for a,b,v in cycle})
        self.assertEqual(result.effect(rep)['d_strength'],3.)
        np.testing.assert_array_equal(result.betti.b0, [5,3,3])
        np.testing.assert_array_equal(result.betti.b1, [0,1,0])
        np.testing.assert_array_equal(result.profile().total, [0.,3.,7.])

    def test_filled_cone(self):
        lower = [(i,j,1.) for i in range(4) for j in range(2*(i//2+1),2*(i//2+2))]
        cone = [(i,6,2.) for i in range(6)]
        result = trace(self.example(8,lower + cone), layers='strength')
        rep = next(r for r in result.representatives if r.dimension==2)
        self.assertEqual((rep.birth,rep.death), (1.,4.))
        np.testing.assert_array_equal(result.betti.b2,[0,1,0])
        self.assertEqual(len(result.edges_for(rep)),8)
        self.assertAlmostEqual(result.effect(rep)['d_strength'],8.)

    def test_mask_and_profile(self):
        with threadpool_limits(limits=1):
            obj = analyze([counts(8),counts(58)],list('ABCD'))
        net = obj.network
        delta = ['d_'+k for k in PARTS]
        np.testing.assert_allclose(obj.edges[delta].sum(axis=1), obj.edges.total, atol=1e-13)
        self.assertLess(obj.edges.d_strength.min(),0.)
        for row in obj.edges.itertuples():
            before = net.scores.loc[row.target]
            X = net.curves[:, net.scores.index.get_loc(row.target)] * np.sqrt(net.weights)
            X[:,net.scores.index.get_loc(row.source)] = 0
            after = split(*X)
            for part in PARTS:
                self.assertAlmostEqual(before[part]-after[part], getattr(row,'d_'+part))
            curve = obj.curve(row.source, row.target)
            self.assertAlmostEqual(((curve.ref-curve.case)**2 @ curve.weight),row.total)
        profile = obj.profile()
        np.testing.assert_allclose(profile.total, np.r_[0.,np.sort(obj.edges.total).cumsum()])
        np.testing.assert_allclose(profile[list(PARTS)].iloc[-1],net.scores[list(PARTS)].sum(),atol=1e-13)

    def test_nonadditive_pair(self):
        net = self.example(5,[(1,2,1.),(0,3,1.),(3,4,1.),(4,1,1.)])
        net.curves[0,2,0] = 1.
        net.scores = attribute(net.curves, net.weights, net.scores.index)
        obj = trace(net)
        rep = next(r for r in obj.representatives if r.layer=='total' and r.dimension==1)
        self.assertAlmostEqual(obj.edges.d_source.sum(),4.)
        self.assertAlmostEqual(obj.effect(rep).d_source,2.)
        self.assertAlmostEqual(obj.effect(rep).sum(),5.)
        self.assertEqual(obj.edges.d_polarity.sum(),0.)

    def test_equal_inputs_and_empty_layers(self):
        obj = trace(self.example(3,[]))
        self.assertTrue(obj.edges.empty)
        self.assertEqual(len(obj.bars),18)
        self.assertTrue((obj.betti.b0==3).all())
        self.assertTrue((obj.betti[['b1','b2']]==0).all().all())
        fit = self.example(3,[(0,1,1.)])
        fit.curves[0]=fit.curves[1]
        fit.scores = attribute(fit.curves, fit.weights, fit.scores.index)
        same = trace(fit, representatives=False)
        self.assertTrue((same.betti.edges==0).all())
        self.assertEqual(same.representatives,[])

    def test_locked_and_memory_limit(self):
        with threadpool_limits(limits=1):
            net = run([counts(8),counts(58)],list('ABCD'),matching='locked')
        with self.assertRaisesRegex(ValueError, 'max_paths'):
            trace(net,max_paths=5)
        out = trace(net, layers=('total','source'))
        np.testing.assert_allclose(out.profile()[list(PARTS)].iloc[-1],
                                   net.scores[list(PARTS)].sum(),atol=1e-13)


if __name__ == '__main__':
    unittest.main()
