import unittest
from types import SimpleNamespace

import numpy as np
from scipy.sparse import csr_matrix
from threadpoolctl import threadpool_limits

from idop_rewire import PARTS, analyze, run
from idop_rewire.__main__ import counts
from idop_rewire._regularize import balance, dimension, spectral, variance


class TestSolvers(unittest.TestCase):
    def test_conditional_variance(self):
        t = np.repeat([1., 2., 4.], 2)
        y = np.c_[t, t + np.tile([-1., 1.], 3)]
        np.testing.assert_allclose(variance(t, y), [0., 2.])
        x = np.array([1., 2., 4., 8.])
        np.testing.assert_allclose(variance(x, (1.+3*x)[:,None]), [0.], atol=1e-14)

    def test_dimension(self):
        t, a, b = np.eye(3)
        self.assertAlmostEqual(dimension(np.c_[t, t, a, 2*a+t]), 1.)
        self.assertAlmostEqual(dimension(np.c_[t, t, a, b]), 2.)

    def test_end_to_end(self):
        x, y = counts(8), counts(58)
        genes = list('ABCD')
        with threadpool_limits(limits=1):
            raw = run([x, y], genes)
            self.assertIsNone(raw.diagnostics)
            for arm in ('spectral', 'balanced'):
                result = analyze([x,y], genes, solver=arm)
                net = result.network
                full = run([x,y], genes, solver=arm, mode='full')
                mixed = run([csr_matrix(x),y], genes, solver=arm)
                np.testing.assert_array_equal(net.selected, raw.selected)
                np.testing.assert_array_equal(net.zero, full.zero)
                np.testing.assert_allclose(net.raw, mixed.raw, atol=1e-10)
                np.testing.assert_allclose(net.scores[list(PARTS)].sum(axis=1), net.scores.total, atol=1e-12)
                self.assertAlmostEqual(net.scores.total.sum(), result.edges.total.sum())
                self.assertEqual(set(result.betti.layer), set(PARTS) | {'total'})
                self.assertTrue(np.isfinite(net.diagnostics.noise).all())

    def test_solver_name(self):
        with self.assertRaises(ValueError):
            run([counts(8),counts(58)], list('ABCD'), solver='unknown')


class TestContributionGeometry(unittest.TestCase):
    def test_unequal_ei_spacing(self):
        t = np.array([0., 0., 1., 1., 1., 4.])
        z = 2. + 3.*t
        z[t == 1.] += 1.
        h = 1./3 + .75**2/2 + .25**2
        np.testing.assert_allclose(variance(t, z[:, None]), [1./h])

    def test_sum_and_contrast(self):
        drift, own, x, z = np.eye(4)
        rho = .99
        sources = np.c_[x, rho*x + np.sqrt(1 - rho**2)*z]
        covariance = np.linalg.inv(sources.T @ sources)
        plus, minus = np.array([1., 1.]), np.array([1., -1.])
        ratio = (minus @ covariance @ minus)/(plus @ covariance @ plus)
        self.assertAlmostEqual(ratio, 199.)
        self.assertAlmostEqual(dimension(np.c_[drift, own, sources]), 2/(1 + rho**2))

    def test_spectral_retention(self):
        d, x, z = np.eye(3)
        rho = .8
        Z = np.c_[x, rho*x + np.sqrt(1 - rho**2)*z]
        m = SimpleNamespace(X=np.c_[d, Z], y=x+z)
        v = .25
        R = spectral(m, v)
        gram = Z.T @ Z
        signal = 2. - 2.*v
        lam = np.trace(gram)*v/(v + signal)
        retention = np.linalg.solve(gram + R.T @ R, gram)
        u = np.array([1. - rho, 1. + rho])
        expected = u*(u+lam)/(u*(u+lam) + lam**2)
        np.testing.assert_allclose(np.linalg.eigvalsh(retention), expected)

    def test_balanced_endpoint_penalties(self):
        d, own, x, z = np.eye(4)
        m = SimpleNamespace(X=np.c_[d, own, x, 2*z], final=np.array([0., 0., 1., 2.]))
        c = (x+z)/2
        v = .5
        for ratio, expected in [(0., 2.), (1., 2.5), (2., 3.), (4., 2.), (40., 1.1)]:
            m.y = c*np.sqrt(ratio*v + v/(c @ c))
            R = balance(m, v)
            plus = R @ np.array([0., 1., .5])
            minus = R @ np.array([0., 1., -.5])
            self.assertAlmostEqual(float((minus @ minus)/(plus @ plus)), expected)
            self.assertAlmostEqual(float(plus @ minus), 0.)
