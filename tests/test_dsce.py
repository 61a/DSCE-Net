"""Data-free regression checks for the fixed DSCE operator and evaluation."""
import unittest

import numpy as np
import torch

from dsce import DSCENet
from dsce.data import indices
from dsce.metrics import counts, scores
from dsce.model import half_contrast, spatial
from dsce.sensors import labels, q25_grid
from dsce.training import objective, subregions
from report import report


class TestDSCE(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(17)
        torch.set_num_threads(1)

    def test_projection(self):
        r, l = torch.randn(2, 1, 4, 8, 6, 7, dtype=torch.float64)
        a, b = spatial(r, l).chunk(2, dim=1)
        c, d = spatial(l, r).chunk(2, dim=1)
        torch.testing.assert_close(a, d)
        torch.testing.assert_close(b, c)
        p = (r + l).sigmoid()
        target = (half_contrast(p) + half_contrast(p.mT).mT) / 3
        torch.testing.assert_close(a + b, target)
        torch.testing.assert_close(spatial(r, -r).sum(dim=1), torch.zeros_like(a[:, 0]))
        self.assertGreater(float(spatial(r, -r).abs().max()), 0.01)

    def test_overlapping_windows(self):
        x = torch.randn(3, 8)
        expected = torch.zeros_like(x)
        for start in range(x.shape[-1] - 2):
            v = x[:, start:start + 3]
            expected[:, start:start + 3] += 0.5 * (v - v.mean(-1, keepdim=True))
        torch.testing.assert_close(half_contrast(x), expected)

    def test_gradients(self):
        net = DSCENet()
        r, l = torch.randn(1, 384, 24, 40), torch.randn(1, 16, 24, 40)
        w = torch.ones(1, 96, 160)
        w[:, :6] = 0
        loss = objective(net, r, l, torch.rand_like(w) * w, w)
        loss.backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all()
                            for p in net.parameters()))
        self.assertEqual(tuple(net.predict(r, l).shape), (1, 90, 160))

    def test_quadrants(self):
        grid = torch.arange(16).reshape(1, 4, 4)
        first = subregions(grid)[0, 0, :, 0, 0]
        self.assertEqual(first.tolist(), [0, 1, 4, 5, 1, 9, 4, 6])

    def test_geometry_and_labels(self):
        xyz = np.array([[0, 7, z] for z in range(-1, 3)], dtype=np.float32)
        self.assertEqual(q25_grid(xyz)[10, 2], -0.25)
        mask = np.zeros((720, 1280), np.uint8)
        mask[:4, :8], mask[4:8, :8] = 255, 128
        y, w = labels(mask)
        self.assertEqual((y[6, 0], w[6, 0], w[:6].sum()), (0.5, 0.5, 0))

    def test_date_separation(self):
        dates = np.repeat(np.arange(12), 3)
        for fold in range(3):
            train = indices(len(dates), dates, fold, True)
            val = indices(len(dates), dates, fold, False)
            self.assertFalse(set(dates[train]) & set(dates[val]))
            self.assertEqual((len(train), len(val)), (24, 12))

    def test_boundaries(self):
        mask = torch.zeros(1, 6, 9, dtype=torch.bool)
        mask[:, :, :5] = True
        row = counts(mask, mask.float(), torch.ones_like(mask, dtype=torch.float32))
        self.assertEqual(row, (30, 24, 0, 12, 12))
        np.testing.assert_allclose(scores(row), [100, 100, 100])

    def test_reference_counts(self):
        results = report()
        self.assertEqual(len(results), 6)
        np.testing.assert_allclose(results["ORAD-3D"], [88.530, 91.555, 28.300], atol=0.0005)
        np.testing.assert_allclose(results["RELLIS-3D"], [32.187, 50.123, 8.609], atol=0.0005)


if __name__ == "__main__":
    unittest.main()
