from pathlib import Path
import sys
import unittest
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'examples'))
from streaming_demo import CausalEMA, global_weighted_pearson


class DemoChecks(unittest.TestCase):
    def setUp(self):
        self.y = np.array([[-1, 2], [0.5, -1], [1, 0.3], [2, -0.7]], dtype=np.float32)
        self.mask = np.ones(4, dtype=bool)

    def test_identity_and_reversal(self):
        self.assertAlmostEqual(global_weighted_pearson(self.y, self.y, self.mask, self.mask), 1)
        self.assertAlmostEqual(global_weighted_pearson(self.y, -self.y, self.mask, self.mask), -1)

    def test_constant_and_zero_weights(self):
        self.assertEqual(global_weighted_pearson(self.y, np.ones_like(self.y), self.mask, self.mask), 0)
        self.assertEqual(global_weighted_pearson(np.zeros_like(self.y), self.y, self.mask, self.mask), 0)

    def test_clipping_and_mask(self):
        p = self.y.copy(); p[0] = [500, -500]
        scored = np.array([False, True, True, True])
        self.assertAlmostEqual(global_weighted_pearson(self.y, p, self.mask, scored), 1)
        y = self.y * 100
        self.assertEqual(global_weighted_pearson(y, y, self.mask, self.mask), 1)

    def test_invalid_required_unscored_prediction(self):
        p = self.y.copy(); p[0, 0] = np.nan
        with self.assertRaises(ValueError):
            global_weighted_pearson(self.y, p, self.mask, [False, True, True, True])

    def test_prefix_causality_and_reset(self):
        x = np.random.default_rng(42).normal(size=(50, 2))
        first, second = CausalEMA(), CausalEMA()
        all_outputs = np.array([first.update(row) for row in x])
        prefix = np.array([second.update(row) for row in x[:20]])
        np.testing.assert_array_equal(prefix, all_outputs[:20])
        first.reset()
        np.testing.assert_array_equal(first.update(x[0]), all_outputs[0])


if __name__ == '__main__':
    unittest.main()
