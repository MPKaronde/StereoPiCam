import unittest

import numpy as np

from stereo_vision import local_residuals


class CoverageTest(unittest.TestCase):
    def test_independent_support(self):
        xy = np.array([[100, 100], [90, 100], [110, 100], [100, 90], [100, 110]])
        disparity = np.full(5, 36.)
        dy = np.full(5, -12.)

        def corrected():
            return local_residuals(xy, disparity, dy, (480, 480), 3)[0]

        self.assertEqual(corrected(), 0)
        disparity[0] = 75
        self.assertEqual(corrected(), -12)
        disparity[0] = 36
        dy[1] = 10
        self.assertEqual(corrected(), -12)
        dy[1] = -12
        xy[:] = xy[0]
        self.assertEqual(corrected(), -12)
