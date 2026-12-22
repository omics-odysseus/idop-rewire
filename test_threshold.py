"""Numerical correspondence with the exact source-release identities."""
import unittest

import numpy as np

from idop_rewire import split
from idop_rewire.matching import _release


class ContrastCalibration(unittest.TestCase):
    def test_sqrt_prototypes(self):
        p = np.linspace(0.5, 1.0, 501)
        x = np.column_stack((np.sqrt(p), np.sqrt(1-p)))
        shared = np.linalg.norm(x - np.sqrt([.5, .5]), axis=1)
        unilateral = np.linalg.norm(x - [1., 0.], axis=1)
        l, r = _release(p, 1-p, "contrast")
        np.testing.assert_array_equal(l > 0, unilateral < shared)
        np.testing.assert_array_equal(r, np.zeros_like(r))

    def test_active_affine_segment(self):
        t = np.array([.5, .625, .75, .875, 1.])
        s = np.array([1., .2, .8, 1., .75])
        u, v = s*(1+np.sqrt(t))/2, s*(1-np.sqrt(t))/2
        for left, right in ((u, v), (v, u)):
            l, r = _release(left, right, "contrast")
            np.testing.assert_allclose((l+r)/s, [0, .25, .5, .75, 1], atol=2e-15, rtol=0)
            np.testing.assert_array_equal(l*r, np.zeros_like(l))
        l, r = _release(np.zeros(1), np.zeros(1), "contrast")
        self.assertEqual(l[0]+r[0], 0.)

    def test_symmetric_swap(self):
        for ratio in (2., 3., 3+2*np.sqrt(2), 6., 10., 25.):
            scores = split([[ratio], [1.]], [[1.], [ratio]])
            expected = (max(0., ratio**2 - 6*ratio + 1)/(ratio**2 - 1))**2
            self.assertAlmostEqual(scores["source"]/scores["total"], expected, places=13)


if __name__ == "__main__":
    unittest.main()
