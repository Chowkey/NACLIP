"""Run with unittest, including on a CPU without the CLIP package dependencies."""
import importlib.util
from pathlib import Path
import unittest

import numpy as np

path = Path(__file__).resolve().parents[1] / 'clip/context_leakage.py'
spec = importlib.util.spec_from_file_location('context_leakage', path)
leakage = importlib.util.module_from_spec(spec)
spec.loader.exec_module(leakage)


class EstimatorTests(unittest.TestCase):
    def setUp(self):
        self.grid = np.broadcast_to(np.array([.6, .3, .1, .1], np.float32), (8, 8, 4)).copy()

    def test_recovers_signed_offsets_and_excludes_top_two(self):
        shift = np.array([0, 0, .04, -.04])
        windows = [(0, 0, self.grid + shift), (0, 4, self.grid), (0, 8, self.grid - shift)]
        actual = leakage.relative_biases(windows)
        np.testing.assert_allclose(actual, [shift, np.zeros(4), -shift], atol=1e-6)
        np.testing.assert_allclose(leakage.relative_biases(windows[::-1]), actual[::-1], atol=1e-6)

    def test_control_outliers_and_class_independent_shifts(self):
        flat = self.grid.reshape(-1, 4)
        altered = flat + .1
        altered[:5, 2] += .07
        shift, counts = leakage.control_differences(altered, flat)
        np.testing.assert_allclose(shift, 0, atol=1e-6)
        np.testing.assert_array_equal(counts, [0, 0, 64, 64])

    def test_disconnected_and_low_support_are_noops(self):
        a = self.grid
        b = a + [0, 0, .04, -.04]
        for windows in [[(0, 0, a)], [(0, 0, a), (16, 0, b)], [(0, 0, a), (7, 7, b)],
                        [(0, 0, a), (0, 0, b[..., [1, 0, 2, 3]])]]:
            np.testing.assert_array_equal(leakage.relative_biases(windows), 0)

@unittest.skipUnless(importlib.util.find_spec('torch'), 'Requires isolated model Python')
class InferenceTests(unittest.TestCase):
    def test_offset_application_on_irregular_last_crop_and_batch(self):
        import torch
        z = torch.zeros(2, 4, 128, 181)
        count = torch.ones(2, 1, 128, 181)
        count[:, :, :, 53:128] = 2
        scores = torch.tensor([.6, .3, .1, .1])[None, :, None, None].expand(2, 4, 8, 8)
        shifted = scores.clone()
        shifted[0, 2] += .04
        shifted[0, 3] -= .04
        windows = [(slice(0, 128), slice(0, 128), shifted), (slice(0, 128), slice(53, 181), scores)]
        out = leakage.correct_overlaps(z, count, windows, 1)
        self.assertAlmostEqual(out[0, 2, 0, 10].item(), -.02, places=6)
        self.assertAlmostEqual(out[0, 2, 0, 80].item(), -.01, places=6)
        self.assertAlmostEqual(out[0, 3, 0, 160].item(), -.02, places=6)
        self.assertEqual(out[1].count_nonzero(), 0)


if __name__ == '__main__':
    unittest.main()
