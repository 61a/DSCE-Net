"""Data-free regression checks for the adaptive DSCE operator and evaluation."""
import unittest

import numpy as np
import torch

from dsce import DSCENet
from dsce.data import indices
from dsce.metrics import counts, scores
from dsce.model import AdaptiveProjection, axis_contrast, contrast, road_probability, spatial
from dsce.sensors import labels, q25_grid
from dsce.training import objective, stages_for, subregions
from report import report


class TestDSCE(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(17)
        torch.set_num_threads(1)

    def test_projection(self):
        r, l = torch.randn(2, 1, 4, 8, 6, 7, dtype=torch.float64)
        pair = AdaptiveProjection().double()
        x = spatial(r, l).flatten(1, 2)
        f, g = x.chunk(2, dim=1)
        torch.testing.assert_close(f, contrast((r+l).sigmoid()).flatten(1, 2))
        torch.testing.assert_close(g, contrast(r.sigmoid()-l.sigmoid()).flatten(1, 2))
        a, b = pair.project(x).chunk(2, dim=1)
        torch.testing.assert_close(a+b, f)
        torch.testing.assert_close(a-b, 0.9*g)
        # Opposing logits produce constant P but can have spatially varying D.
        a, b = pair.project(spatial(r, -r).flatten(1, 2)).chunk(2, dim=1)
        torch.testing.assert_close(a+b, torch.zeros_like(a))
        self.assertGreater(float((a-b).detach().abs().max()), 0.01)

    def test_learned_projection(self):
        pair = AdaptiveProjection().double()
        with torch.no_grad():
            pair.theta.normal_()
        f, g = torch.randn(2, 2, 32, 6, 7, dtype=torch.float64)
        x = torch.cat((f, g), dim=1)
        features = torch.stack([
            torch.ones_like(f), torch.log1p(32*f.abs()), torch.log1p(32*g.abs()),
            (g.abs()-f.abs()) / (g.abs()+f.abs()+1e-3),
            2*f*g / (f.square()+g.square()+1e-5),
        ])
        weights = pair.theta.repeat(1, 4)[:, None, :, None, None]
        h = g * torch.sigmoid(np.log(9.0) + (features*weights).sum(0))
        expected = torch.cat((f+h, f-h), dim=1) / 2
        torch.testing.assert_close(pair.project(x), expected)
        torch.testing.assert_close(pair(x), torch.nn.functional.group_norm(expected, 8))

    def test_threshold(self):
        logits = torch.tensor([-1e-9, 0., 1e-9])
        self.assertTrue(torch.equal(road_probability(logits) >= .5, logits >= 0))

    def test_schedule(self):
        for n, updates in ((1075, 2016), (1131, 2121), (1120, 2100), (1663, 3119)):
            self.assertEqual(sum(s for s, _, _ in stages_for(n)), updates)

    def test_overlapping_windows(self):
        x = torch.randn(3, 8)
        expected = torch.zeros_like(x)
        for start in range(x.shape[-1] - 2):
            v = x[:, start:start + 3]
            expected[:, start:start + 3] += (v - v.mean(-1, keepdim=True))
        torch.testing.assert_close(axis_contrast(x), expected)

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
        tables = [
            (report(3), [[88.276, 91.319, 28.895], [84.291, 87.186, 25.734]]),
            (report(), [[88.363, 91.386, 29.157], [83.245, 86.214, 24.932],
                        [86.314, 89.238, 32.930], [70.025, 80.373, 18.878],
                        [84.749, 89.938, 32.935]]),
        ]
        for rows, expected in tables:
            np.testing.assert_allclose(list(rows.values()), expected, atol=0.0005, rtol=0)


if __name__ == "__main__":
    unittest.main()
