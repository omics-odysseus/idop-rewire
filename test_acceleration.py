"""Equivalence of the compressed objective, fallback, and ordered GLMY chains."""
import itertools
import random
import unittest
from unittest.mock import patch

import numpy as np
from threadpoolctl import threadpool_limits

from idop_rewire import _fit, _glmy, _qr, _regularize, _terminal, analyze, run, trace
from idop_rewire.__main__ import counts


class TestIntegralSpace(unittest.TestCase):
    def test_shared_lasso_support(self):
        rng = np.random.default_rng(725)
        for n, p in ((40, 50), (640, 30)):
            z = rng.normal(size=(n, p))
            z[:, 1:] += .5 * z[:, :1]
            for duplicate in (False, True):
                if duplicate:
                    z[:, -1] = -z[:, 1]
                np.testing.assert_array_equal(_fit.select_all(z), _fit.select_all(z, gram=True))

    def test_lasso_support_boundaries(self):
        rng = np.random.default_rng(512)
        Q = np.linalg.qr(np.column_stack((np.ones(256), rng.normal(size=(256, 4)))))[0]
        a, b, c, d = Q[:, 1:].T
        for rho in (.1 - 1e-12, .1, .1 + 1e-12):
            z = np.column_stack((a, rho*a + np.sqrt(1-rho**2)*b, c, d, c+d))
            expected = _fit.select_all(z)
            np.testing.assert_array_equal(_fit.select_all(z, gram=True), expected)
            const = _fit.select_all(np.column_stack((z, np.ones(256))), gram=True)
            self.assertFalse(const[-1].any() or const[:, -1].any())

    def test_integral_loss_and_gradient(self):
        rng = np.random.default_rng(260427)
        for n in (18, 280, 1500):
            t = np.sort(rng.uniform(2, 2.5, n).round(3))
            knots = np.linspace(t[0], t[-1], 30)
            values = rng.uniform(.1, 1., (30, 7))
            c, rows, k, s, b = _fit.basis_grid(t, knots, values)
            H = _qr.integrated_hats(t, knots)
            np.testing.assert_allclose(H @ s[k], b[rows], atol=1.e-13, rtol=0)
            bank = _qr.Projector(t, knots, s[k])
            args = (c-c[0], rows, k, rng.uniform(.31, .7, n), .35, 1, s, s[k], np.arange(7), b)
            for solver in ('raw', 'balanced', 'spectral'):
                m = (_fit.Target(*args) if solver == 'raw' else
                     _regularize.Regularized(*args, solver=solver, noise=.02))
                sm = bank.project(m)
                self.assertLessEqual(len(sm.y), 31 + len(m.y)-n)
                for x in rng.normal(size=(8, 8)):
                    a, d = m.X @ x - m.y, sm.X @ x - sm.y
                    np.testing.assert_allclose(a @ a, d @ d, rtol=0, atol=1.e-10)
                    np.testing.assert_allclose(m.X.T @ a, sm.X.T @ d, rtol=0, atol=1.e-10)

    def test_replay_when_projection_fails(self):
        xs = [counts(8), counts(58)]
        with threadpool_limits(limits=1):
            for solver in ('raw', 'spectral', 'balanced'):
                ref = run(xs, 'ABCD', solver=solver, compression='off')
                with patch.object(_qr.Projector, 'project', side_effect=_qr.Retry('test')):
                    out = run(xs, 'ABCD', solver=solver, compression='qr')
                self.assertEqual(set(out.reductions.values()), {'original'})
                np.testing.assert_array_equal(ref.raw, out.raw)
                np.testing.assert_array_equal(ref.zero, out.zero)
                np.testing.assert_array_equal(ref.curves, out.curves)

    def test_automatic_choice(self):
        xs = [counts(8), counts(58)]
        with threadpool_limits(limits=1):
            for solver in ('spectral', 'balanced'):
                a = run(xs, 'ABCD', solver=solver)
                b = run(xs, 'ABCD', solver=solver, compression='off')
                np.testing.assert_array_equal(a.raw, b.raw)
                self.assertEqual(set(a.reductions.values()), {'original'})
                q = run(xs, 'ABCD', solver=solver, compression='qr')
                np.testing.assert_array_equal(a.selected, q.selected)
                self.assertTrue(np.isfinite(q.curves).all())
            with patch.object(_qr, 'Projector', side_effect=np.linalg.LinAlgError('qr')):
                a = run(xs, 'ABCD')
            self.assertEqual(set(a.reductions.values()), {'original'})

    def test_api(self):
        with threadpool_limits(limits=1):
            z = analyze([counts(8), counts(58)], 'ABCD')
            self.assertEqual(z.backend, 'native' if _terminal._sweep else 'python')
            a = trace(z.network, backend='python')
            self.assertTrue(z.betti.equals(a.betti) and z.bars.equals(a.bars))
            self.assertEqual(z.representatives, a.representatives)
            self.assertEqual(trace(z.network, max_dim=1).backend, 'python')
            self.assertEqual(_terminal.resolve('auto', 129, 2), 'python')
            with self.assertRaises(ValueError):
                trace(z.network, backend='other')
            with self.assertRaises(ValueError):
                run([counts(8), counts(58)], 'ABCD', compression='other')
            if _terminal._sweep is None:
                with self.assertRaises(RuntimeError):
                    trace(z.network, backend='native')


class TestMissingShortcuts(unittest.TestCase):
    def test_ordered_chains(self):
        # A>C is either permanently absent, tied with a path, or present later.
        for date in (None, 2., 5.):
            graph = {(0, 1): 1., (1, 2): 2., (0, 3): 1., (3, 2): 2.,
                     (2, 1): 3., (2, 4): 3., (4, 0): 4.}
            if date is not None:
                graph[0, 2] = date
            for want in (False, True):
                short, long = [_glmy.barcode('ABCDE', graph, d, representatives=want)
                               for d in (1, 2)]
                self.assertEqual(short, [row for row in long if row[0] < 2])


@unittest.skipUnless(_terminal._sweep, 'native wheel required')
class TestTerminal(unittest.TestCase):
    def compare(self, n, edges, methods=('quotient',), want=True):
        labels = [f'v{n-i}' for i in range(n)]
        ref = _glmy.barcode(labels, edges, representatives=want)
        for method in methods:
            out = _terminal.barcode(labels, edges, representatives=want, method=method)
            self.assertEqual(ref, out)

    def test_four_vertices(self):
        pairs = list(itertools.permutations(range(4), 2))
        for mask in range(1 << len(pairs)):
            self.compare(4, {p: 1.+i%3 for i, p in enumerate(pairs) if mask>>i & 1})

    def test_ties_and_order(self):
        rng = random.Random(20261226)
        methods = ('direct', 'basis', 'quotient')
        for trial in range(240):
            n = rng.randint(3, 12)
            density = rng.uniform(.1, .91)
            pairs = list(itertools.permutations(range(n), 2))
            rng.shuffle(pairs)
            edges = {p: (rng.randint(1, 4) if trial%2 else 1.+rng.random())
                     for p in pairs if rng.random() < density}
            self.compare(n, edges, methods)
            self.compare(n, edges, want=False)
        for n in (5, 8, 11):
            self.compare(n, {p: 1. for p in itertools.permutations(range(n), 2)}, methods)

    def test_four_term_boundary(self):
        order = '21 31 30 23 10 02 13 32 03 01 20 12'.split()
        edges = {tuple(map(int, e)): float(k) for k, e in enumerate(order, 1)}
        stats = []
        out = _terminal.barcode(list('ABCD'), edges, stats=stats)
        self.assertEqual(out, _glmy.barcode(list('ABCD'), edges))
        self.assertEqual((stats[0]['columns'], stats[0]['skipped']), (108, 81))
        with self.assertRaises(ValueError):
            _terminal.barcode(list('ABCD'), edges, max_paths=8)


if __name__ == '__main__':
    unittest.main()
