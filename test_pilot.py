import unittest
import numpy as np
from pilot import swatches, scores, choose, calibrate, trial


class PilotTests(unittest.TestCase):
    def test_balance_and_type(self):
        x, y = swatches(5, 200, 1)
        self.assertEqual(x.shape, (200, 32, 32))
        self.assertEqual(y.sum(), 100)
        self.assertEqual(x.dtype, np.uint8)

    def test_contrast(self):
        x = np.full((2, 32, 32), 100, dtype=np.uint8)
        x[1, 9, 9] = 0
        np.testing.assert_equal(scores(x), [0, 100])

    def test_unique_queries(self):
        for method in ('random', 'margin'):
            ids = choose(method, np.arange(100), 40, 0)
            self.assertEqual(len(set(ids)), 5)
        self.assertEqual(set(ids), set(range(38, 43)))

    def test_retain_prior_if_optimal(self):
        self.assertEqual(calibrate(np.array([10, 20]), np.array([0, 1]), 12), 12)

    def test_repeatable(self):
        self.assertEqual(list(trial(1, 1)), list(trial(1, 1)))

    def test_split_separation(self):
        groups = [set(map(bytes, swatches(s, n, 0)[0]))
                  for s, n in [(0, 120), (1000, 100), (2000, 200)]]
        self.assertEqual(len(set.union(*groups)), 420)
